"""Exercise periodic training checkpoints using temporary input and output files."""

import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading


_EXECUTABLE = None


def parse_ply_scene(data: bytes, *, decode: bool = True) -> tuple[dict, bytes]:
    if not data.startswith(b"ply\n"):
        raise AssertionError(f"Expected PLY header, got {data[:16]!r}")
    hdr, payload = data.split(b"end_header\n", 1)
    meta = {}
    for line in hdr.decode("ascii").splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "comment":
            meta[parts[1]] = int(parts[2])
        elif len(parts) == 3 and parts[0] == "element":
            meta[f"element_{parts[1]}"] = int(parts[2])
    if decode and _EXECUTABLE is not None and (meta.get("compressed") or meta.get("quantized")):
        with tempfile.TemporaryDirectory(prefix="blitz-ply-decode-") as tmp:
            src = Path(tmp) / "in.ply"
            dst = Path(tmp) / "out.ply"
            src.write_bytes(data)
            subprocess.run([_EXECUTABLE, "repack-scene", src, dst, "--sh", "fp16", "--compression", "none"],
                           check=True, capture_output=True, timeout=30)
            return parse_ply_scene(dst.read_bytes(), decode=False)
    return meta, payload


def parse_ckpt_header(data: bytes) -> dict:
    raw_hdr = data.split(b"\x00", 1)[0]
    return json.loads(raw_hdr.decode("utf-8"))


def wait_for_line(process, phrase, min_iteration=0):
    lines = queue.Queue()

    def read_output():
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    captured = []
    while True:
        line = lines.get(timeout=45)
        if line is None:
            raise RuntimeError("Training ended before checkpoint: " + "".join(captured))
        captured.append(line)
        if phrase in line and (not min_iteration or int(line.split()[-1]) >= min_iteration):
            return


def check_recovery(executable, packed, extent_scaled_rates=False, pruning=None, spectral_ramp=False, sh_degree=1):
    environment = dict(os.environ, BLITZ_PACKED_ADAM="1" if packed else "0")
    with tempfile.TemporaryDirectory(prefix="blitz-checkpoint-test-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(
            b"P6\n64 48\n255\n" + bytes((100, 110, 80)) * 64 * 48
        )
        dataset = root / "dataset.blitzdata"
        dataset.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 55 55 32 24 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 80 40 0 1\n',
            encoding="utf-8",
        )
        options = [
            "--projection", "legacy",  # Exercise the historical checkpoint encodings.
            "--steps", "5000", "--cap", "10", "--report", "100",
        ]
        if not packed:
            options += ["--bf16-sh", "0", "--sh-schedule", "legacy"]
        if not spectral_ramp:
            options += ["--resolution-divisor", "2"]
        if packed:
            rates = root / "learning-rates.txt"
            rates.write_text(
                "BLITZ_RATES 1 5000\n" + "".join(
                    f"{group} 0.001 0.0001\n"
                    for group in ("position", "velocity", "time", "temporal_width",
                                  "scale", "rotation", "opacity", "color_dc", "color_sh")
                ),
                encoding="ascii",
            )
            options += ["--bf16-sh", "1", "--learning-rates", rates, "--densify-from", "300",
                        "--densify-until", "1100", "--densify-growth", "0.001",
                        "--sh-schedule", "resolution-ramp", "--sh-start", "2"]
        if sh_degree != 1:
            options += ["--sh-degree", str(sh_degree)]
        mode_options = ["--rate-schedule", "extent-scaled"] if extent_scaled_rates else ["--rate-schedule", "legacy"]
        if spectral_ramp:
            mode_options += ["--spectral-resolution-ramp", "1"]
        mode_options += ["--post-growth-pruning", pruning or "off"]
        process = subprocess.Popen(
            [executable, "train", dataset, root / "interrupted", *options, *mode_options,
             "--write-checkpoint", "1", "--checkpoint-interval", ".03",
             "--offload-adam", "1" if packed else "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        try:
            wait_for_line(process, "Checkpoint saved at iteration ", min_iteration=10 if packed else 0)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
        checkpoint = root / "interrupted" / "training.ckpt"
        if not checkpoint.is_file():
            raise RuntimeError("Checkpoint was not published")
        ckpt_hdr = parse_ckpt_header(checkpoint.read_bytes())
        if (ckpt_hdr["packed_adam"] != bool(packed) or
            ckpt_hdr["extent_scaled_rates"] != bool(extent_scaled_rates) or
            ckpt_hdr["saved_ramp"] != bool(spectral_ramp)):
            raise RuntimeError(f"Checkpoint used the wrong optimizer encoding: {ckpt_hdr}")
        if pruning:
            assert ckpt_hdr["post_growth_pruning"] == {"sweep": 1, "online": 2}[pruning]
            mismatch = subprocess.run(
                [executable, "train", dataset, root / "pruning-mismatch", *options,
                 "--resume-checkpoint", checkpoint, "--post-growth-pruning", "off"],
                capture_output=True, text=True, timeout=30,
            )
            assert mismatch.returncode and "selected post-growth pruning mode" in mismatch.stderr
        resumed = subprocess.run(
            [executable, "train", dataset, root / "resumed", *options,
             "--resume-checkpoint", checkpoint, "--offload-adam", "0" if packed else "1"],
            capture_output=True, text=True, timeout=60,
        )
        if resumed.returncode:
            raise RuntimeError(resumed.stderr)
        metrics = json.loads((root / "resumed" / "metrics.json").read_text())
        assert metrics["learning_rate_schedule"] == ("extent-scaled" if extent_scaled_rates else ("custom" if packed else "legacy"))
        if spectral_ramp:
            assert metrics["resolution_schedule"] == "spectral"
            # Studio's FFT ramp for the spectral_ramp branch's constant RGB fixture.
            stages = [(1,6,11,8), (2,5,13,10), (3,4,16,12), (6,3,21,16), (12,2,32,24), (29,1,64,48)]
            assert [tuple(stage.values()) for stage in metrics["training_resolution_stages"]] == stages
            assert metrics["first_full_resolution_update"] == 29
        if sh_degree == 3:
            assert metrics["active_sh_degree"] == sh_degree
            decoded = root / "sh3.ply"
            subprocess.run([executable, "repack-scene", root / "resumed" / "scene.ply", decoded,
                            "--sh", "fp16", "--compression", "none"],
                           check=True, capture_output=True, timeout=30)
            meta, payload = parse_ply_scene(decoded.read_bytes())
            assert meta["sh_degree"] == 3 and meta["quantized"] == 0 and meta["antialiasing"] == 0
            count = meta["element_vertex"]
            rows = struct.iter_unpack("<3f61e", payload)
            assert count > 0 and any(any(value != 0 for value in row[43:]) for row in rows)
        if metrics["steps"] != 5000:
            raise RuntimeError("Resumed training did not finish")
        if bool(metrics["adam_host_bytes"]) == packed or bool(metrics["adam_device_bytes"]) != packed:
            raise RuntimeError(f"Checkpoint resumed with unexpected Adam placement: {metrics}")
        if metrics["training_sh_bits"] != (16 if packed else 32):
            raise RuntimeError(f"Checkpoint resumed with unexpected SH precision: {metrics}")
        if packed:
            assert metrics["ramped_sh_schedule"] and metrics["sh_start_step"] == 2
            mismatch = subprocess.run(
                [executable, "train", dataset, root / "precision-mismatch", *options,
                 "--resume-checkpoint", checkpoint, "--bf16-sh", "0"],
                capture_output=True,text=True,timeout=30,
            )
            if mismatch.returncode == 0 or "training settings" not in mismatch.stderr:
                raise RuntimeError("Checkpoint accepted a different training SH precision")
            original = rates.read_text(encoding="ascii")
            rates.write_text(original.replace("0.001", "0.002"), encoding="ascii")
            altered = subprocess.run(
                [executable, "train", dataset, root / "altered", *options,
                 "--resume-checkpoint", checkpoint],
                capture_output=True, text=True, timeout=60,
            )
            if altered.returncode == 0 or "training settings" not in altered.stderr:
                raise RuntimeError("Resuming with changed learning rates was not rejected")
            rates.write_text(original, encoding="ascii")
        damaged = bytearray(checkpoint.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        corrupt = root / "damaged.ckpt"
        corrupt.write_bytes(damaged)
        rejected = subprocess.run(
            [executable, "train", dataset, root / "rejected", *options,
             "--resume-checkpoint", corrupt],
            capture_output=True, text=True, timeout=60,
        )
        if rejected.returncode == 0 or "checksum" not in rejected.stderr:
            raise RuntimeError("Corrupted checkpoint was not rejected")


def check_offloaded_growth(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-adam-placement-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes((90, 120, 50)) * (16 * 16))
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\nview "rgb.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0.053 0 2 220 120 20 0 1\n', encoding="ascii",
        )
        for packed, bf16 in (("0","0"),("1","0"),("0","1"),("1","1")):
            scenes = []
            for host in ("0", "1"):
                output = root / f"train-{packed}-{bf16}-{host}"
                subprocess.run(
                    [executable, "train", manifest, output, "--steps", "110", "--cap", "3",
                     "--resolution-divisor", "1", "--offload-adam", host, "--bf16-sh", bf16,
                     "--report", "110", "--densify-from", "100", "--densify-until", "110"],
                    check=True, capture_output=True, timeout=30, env=dict(os.environ, BLITZ_PACKED_ADAM=packed),
                )
                metrics = json.loads((output / "metrics.json").read_text())
                if metrics["gaussians"] < 2 or metrics["densified_rows"] != metrics["gaussians"] - 1:
                    raise AssertionError(f"Expected a real population change: {metrics}")
                if metrics["training_sh_device_bytes"] != metrics["gaussians"]*12*(2 if bf16 == "1" else 4):
                    raise AssertionError(f"Unexpected SH storage: {metrics}")
                scenes.append((output / "scene.ply").read_bytes())
            if scenes[0] != scenes[1]:
                raise AssertionError(f"Adam placement changed the deterministic scene with packed={packed}, bf16={bf16}")


def check_paged_adam(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-adam-pages-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes((94, 120, 50)) * 256)
        manifest = root / "dataset.blitzdata"
        with manifest.open("w", encoding="ascii") as stream:
            stream.write("BLITZ_DATASET 1\n")
            for timestamp in (0, 1):
                stream.write(f'view "rgb.ppm" {timestamp} 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n')
            for timestamp in (0, 1):
                for i in range(10_240):
                    x = .05 if i == 0 else -.05 if i == 10_239 else 99
                    stream.write(f"seed {x} 0 2 220 120 20 {timestamp} 0.02\n")
        env = dict(os.environ, BLITZ_PACKED_ADAM="1")
        # Off-screen rows exercise page eviction without changing the render.
        # Fix their seed scales so adaptive neighbors cannot bring them into view.
        options = ["--steps", "12", "--cap", "21000", "--resolution-divisor", "1",
                   "--temporal-window", "1", "--ppisp-train", "0", "--adaptive-init", "0"]
        dense, cached, resumed = [root / name for name in ("device", "paged", "resumed")]
        subprocess.run([executable,"train",manifest,dense,*options], check=True, capture_output=True, timeout=30, env=env)
        subprocess.run([executable,"train",manifest,cached,*options,"--adam-cache-mib","1",
                        "--write-checkpoint","1","--checkpoint-interval",".000001"],
                       check=True,capture_output=True,timeout=30,env=env)
        subprocess.run([executable,"train",manifest,resumed,*options[:-2],
                        "--resume-checkpoint",cached/"training.ckpt"],
                       check=True,capture_output=True,timeout=30,env=env)
        baseline = (dense / "scene.ply").read_bytes()
        for path in (cached, resumed):
            if (path / "scene.ply").read_bytes() != baseline:
                raise AssertionError(f"{path.name} changed the deterministic scene")
        stats = json.loads((cached / "metrics.json").read_text())
        if not (0 < stats["adam_cache_bytes"] <= 1024**2 and
                stats["adam_page_uploads"] > 36 and stats["adam_page_writebacks"] > 36):
            raise AssertionError(f"Temporal eviction or cache budget missing: {stats}")


def check_periodic_retirement(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-periodic-prune-") as temporary:
        root = Path(temporary)
        (root/"rgb.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes((90,125,62))*256)
        dataset = root/"capture.blitzdata"
        dataset.write_text('BLITZ_DATASET 1\nview "rgb.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n',
                           encoding="ascii")
        initial = root/"initial.blitz"
        healthy = [0.]*25
        healthy[5:8] = [-2.]*3
        healthy[8] = 1.
        faded = healthy.copy()
        faded[12] = -15.
        initial.write_bytes(struct.pack("<8sI",b"BLITZ01\n",4101) +
                            struct.pack("<3f25e",0.,0.,2.,*healthy) +
                            struct.pack("<3f25e",0.,0.,2.,*faded)*4100)
        output = root/"output"
        args = [executable,"train",dataset,output,"--initial-model",initial,"--steps","6","--cap","5000",
                "--resolution-divisor","1","--densify-from","1","--densify-until","2","--opacity-prune-period","1",
                "--population-recycling","0","--gpu-split-selection","0",
                "--adam-cache-mib","1","--temporal-window","1"]
        subprocess.run(args,check=True,capture_output=True,timeout=30)
        metrics = json.loads((output/"metrics.json").read_text())
        assert metrics["opacity_periodic_pruned_rows"] + metrics["densified_rows"] == 4100, metrics
        assert metrics["opacity_periodic_pruning_compactions"] == 1, metrics
        assert metrics["training_gaussians"] == metrics["gaussians"] == 1 + metrics["densified_rows"], metrics


def check_exposure_windows(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-exposure-windows-") as temporary:
        root = Path(temporary)
        lines = ["BLITZ_DATASET 1"]
        for frame in range(2):
            for camera in range(2):
                image = f"cam{camera}_{frame:04d}.ppm"
                (root / image).write_bytes(b"P6\n16 16\n255\n"+bytes((91,125,62))*256)
                stamp = .95*frame + .01*camera
                lines.append(f'view "{image}" {stamp} 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0')
        lines.append("seed 0 0 2 90 120 60 0 1")
        manifest = root / "input.blitzdata"
        manifest.write_text("\n".join(lines)+"\n",encoding="ascii")
        base = [executable,"train",manifest,root/"grouped","--steps","6","--cap","4",
                "--temporal-window","1","--resolution-divisor","1"]
        grouping = ["--window-grouping","exposure"]
        subprocess.run(base+grouping+["--write-checkpoint","1","--checkpoint-interval",".000001"],
                       check=True,capture_output=True,timeout=30)
        stats = json.loads((root/"grouped"/"metrics.json").read_text())
        assert stats["temporal_window_count"] == 2 and stats["temporal_window_grouping"] == "exposure", stats
        checkpoint = root/"grouped"/"training.ckpt"
        base[3] = root/"resumed"
        resumed = subprocess.run(base+["--resume-checkpoint",checkpoint],capture_output=True,text=True,timeout=30)
        assert resumed.returncode and "training settings" in resumed.stderr, resumed.stderr
        subprocess.run(base+grouping+["--resume-checkpoint",checkpoint],check=True,capture_output=True,timeout=30)
        assert (root/"grouped"/"scene.ply").read_bytes() == (root/"resumed"/"scene.ply").read_bytes()


def check_bounded_ordering(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-bounded-order-") as temporary:
        root = Path(temporary)
        (root / "target.ppm").write_bytes(b"P6\n32 32\n255\n" + bytes((60, 80, 120)) * 1024)
        dataset = root / "ordering.blitzdata"
        initial = root / "initial.blitz"
        retried = set()
        for heavy_time in (0, 1):
            dataset.write_text("BLITZ_DATASET 1\nframe_interval .01\n" + "".join(
                f'view "target.ppm" {t} 0 20 20 16 16 1 0 0 0 0 1 0 0 0 0 1 0\n' for t in (0, 1)
            ), encoding="ascii")
            payload = bytearray(struct.pack("<8sI",b"BLITZ01\n",322))
            for t in (0, 1):
                for i in range(321 if t == heavy_time else 1):
                    x, y = (i % 19) / 40 - .2, (i // 19) / 40 - .2
                    state = [0.]*25
                    state[:9] = [.3,0.,0.,float(t),math.log(.02),math.log(.02),math.log(.04),math.log(.025),1.]
                    state[12:16] = [-2.2,(51+i%19)/255.-.5,91/255.-.5,156/255.-.5]
                    payload += struct.pack("<3f25e",x,y,2+i/2_000_000,*state)
            initial.write_bytes(payload)
            scenes = []
            for enabled in ("0", "1", "2"):
                output = root / f"ordering-{heavy_time}-{enabled}"
                result = subprocess.run(
                    [executable,"train",dataset,output,"--initial-model",initial,"--steps","12","--cap","500",
                     "--resolution-divisor","1","--temporal-window","1","--velocity-constraints","1",
                     "--post-growth-pruning","off","--sh-schedule","legacy","--bf16-sh","0","--ppisp-train","0",
                     "--population-recycling","0","--gpu-split-selection","0",
                     "--anisotropy-weight","0","--erank-weight","0",
                     "--depth-distortion-reg","0","--rgb-distortion-reg","0"],
                    env=dict(os.environ, BLITZ_BOUNDED_ORDER=enabled, BLITZ_RASTER_TIMING="1",BLITZ_WIDE_TILES="0"),
                    check=True,capture_output=True,text=True,timeout=30,
                )
                if "Bounded ordering retry:" in result.stderr:
                    retried.add(enabled)
                scenes.append((output / "scene.ply").read_bytes())
            if any(scene != scenes[0] for scene in scenes[1:]):
                raise AssertionError("Capacity scheduling changed depth order or modified a discarded step")
            if retried == {"1","2"}:
                break
        if retried != {"1","2"}:
            raise AssertionError(f"Expected overflow retries for both capacity modes, got {retried}")


def check_motion_track_initialization(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-motion-track-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes((120, 100, 80)) * 256)
        view_rows = [
            f'view "rgb.ppm" {at} 0 8 8 8 8 1 0 0 {offset} 0 1 0 0 0 0 1 0\n'
            for at in (0, .5) for offset in (0, -.25)
        ]
        manifest = root / "track.blitzdata"
        motion = "track 0 1 8 8 7 8 .1 2 3 10 8 9 8\n"
        manifest.write_text("BLITZ_DATASET 1\n" + "".join(view_rows) + motion, encoding="ascii")
        out = root / "initial"
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="ascii")
        subprocess.run(
            [executable,"train",manifest,out,"--control",control,"--steps","2","--resolution-divisor","1"],
            check=True,capture_output=True,timeout=30,
        )
        _, scene_payload = parse_ply_scene((out / "scene.ply").read_bytes())
        velocity = struct.unpack_from("<3e", scene_payload, 12)
        actual = json.loads((out / "metrics.json").read_text())
        if actual["verified_motion_tracks"] != 1 or velocity != (1,0,0):
            raise AssertionError(f"Triangulated velocity did not reach the exported Gaussian: {velocity}")
        invalid = root / "holdout.blitzdata"
        view_rows[3] = view_rows[3].replace('" 0.5 0 ', '" 0.5 1 ')
        invalid.write_text("BLITZ_DATASET 1\n" + "".join(view_rows) + motion, encoding="ascii")
        result = subprocess.run([executable,"export-seeds",invalid],capture_output=True,text=True,timeout=30)
        if result.returncode == 0 or "synchronized training cameras" not in result.stderr:
            raise AssertionError("Motion initialization accepted a held-out observation")


def check_subframe_motion(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-subframe-track-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n64 64\n255\n" + bytes((120, 100, 80)) * 4096)
        manifest = root / "subframe.blitzdata"
        observations = [(0, 0), (.1, -1), (.5, 0), (.6, -1)]
        with manifest.open("w", encoding="ascii") as out:
            out.write("BLITZ_DATASET 1\nframe_interval .5\n")
            for at, offset in observations:
                out.write(f'view "rgb.ppm" {at} 0 60 60 32 32 1 0 0 {offset} 0 1 0 0 0 0 1 0\n')
            out.write("track 0 1 32 32 20 32 .2 2 3 47 32 35 32\n")
        exported = subprocess.check_output([executable,"export-seeds",manifest,"--velocity"],text=True,timeout=30)
        values = list(map(float,exported.split()))
        if len(values) != 11 or abs(values[6]-.05) > 1e-6:
            raise AssertionError(f"Subframe track has the wrong reference time: {exported}")
        for index, expected in ((0,.1),(1,0),(2,4),(8,2),(9,0),(10,0)):
            if abs(values[index]-expected) > 1e-5:
                raise AssertionError(f"Subframe track has incorrect world coordinates or velocity: {exported}")


def check_trajectory_initialization(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-merged-trajectory-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n8 8\n255\n" + bytes((120,100,80))*64)
        manifest = root / "mixed.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\nview "rgb.ppm" .5 0 15 15 4 4 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'trajectory 0 0 3 120 100 80 .5 .9 0 0 0\n'
            'trajectory 0 .2 3 120 100 80 .5 .12 1 0 0\n',encoding="ascii")
        out = root / "trained"
        subprocess.run([executable,"train",manifest,out,"--steps","1","--resolution-divisor","1"],
                       check=True,capture_output=True,timeout=30)
        metrics = json.loads((out / "metrics.json").read_text())
        if metrics["initial_gaussians"] != 2:
            raise AssertionError("The short-lifetime reconstructed trajectory was deferred")


def check_multi_view_fusion(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-multi-view-fusion-") as temporary:
        root = Path(temporary)
        (root / "rgb.ppm").write_bytes(b"P6\n64 64\n255\n" + bytes((120, 100, 80)) * 4096)
        manifest = root / "fusion.blitzdata"
        starts = [(0,0), (.1,-1), (.05,1), (.07,-.5)]
        measurements = starts + [(t+.5,offset) for t,offset in starts]
        with manifest.open("w", encoding="ascii") as out:
            out.write("BLITZ_DATASET 1\nframe_interval .5\n")
            for at, offset in measurements:
                out.write(f'view "rgb.ppm" {at} 0 60 60 32 32 1 0 0 {offset} 0 1 0 0 0 0 1 0\n')
            pixels = []
            for i, (at, offset) in enumerate(measurements):
                x, y = (5,53) if i % 4 == 3 else (32 + 15*(2*at+offset), 32)
                pixels.append(f"{i} {x} {y}")
            out.write("fuse .2 4 4 " + " ".join(pixels) + "\n")
        exported = subprocess.check_output([executable,"export-seeds",manifest,"--velocity"],text=True,timeout=30)
        values = list(map(float,exported.split()))
        if len(values) != 11:
            raise AssertionError(f"Expected one fused seed: {exported}")
        for index, expected in ((0,.1),(1,0),(2,4),(6,.05),(8,2),(9,0),(10,0)):
            if abs(values[index]-expected) > 1e-5:
                raise AssertionError(f"Multi-view fit changed the known trajectory: {exported}")
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="ascii")
        output = root / "trained"
        subprocess.run([executable,"train",manifest,output,"--steps","2","--control",control,
                        "--resolution-divisor","1"],check=True,capture_output=True,timeout=30)
        metrics = json.loads((output / "metrics.json").read_text())
        if metrics["fused_seeds"] != 1 or metrics["fused_observations"] != 3 or metrics["verified_motion_tracks"] != 1:
            raise AssertionError(f"Outlying fourth view survived fusion: {metrics}")


def check_quantized_appearance(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-sh-quantization-") as temporary:
        root = Path(temporary)
        legacy_seed = root / "seed.blitz"
        scene, compact, decoded, edited = [root / f"{name}.ply" for name in
                                           ("original", "compact", "decoded", "edited")]
        count = 1027
        with legacy_seed.open("wb") as stream:
            stream.write(struct.pack("<8sI",b"BLITZ02\n",count))
            for i in range(count):
                geometry = [0.25,-0.125,0,0.5,-2,-3,-4,-5,1,0,0,0,-1]
                appearance = [((i+3*j)%21-10)*(.03 if i < 1024 else .7) for j in range(12)]
                stream.write(struct.pack("<3f25e",i+.125,1,4,*geometry,*appearance))
        subprocess.run([executable,"repack-scene",legacy_seed,scene,"--sh","fp16","--compression","none"],
                       check=True,capture_output=True,timeout=30)
        subprocess.run([executable,"repack-scene",scene,compact,"--sh","int8"],
                       check=True,capture_output=True,timeout=30)
        compressed = compact.read_bytes()
        c_meta, c_payload = parse_ply_scene(compressed, decode=False)
        if c_meta["antialiasing"] != 1 or c_meta["quantized"] != 1 or len(c_payload) != count*50+2*48:
            raise AssertionError("Unexpected compact SH size or missing antialiasing flag")
        subprocess.run([executable,"repack-scene",compact,decoded,"--sh","fp16"],
                       check=True,capture_output=True,timeout=30)
        o_meta, o_payload = parse_ply_scene(scene.read_bytes())
        r_meta, r_payload = parse_ply_scene(decoded.read_bytes())
        if o_meta != r_meta:
            raise AssertionError("Repacking changed scene count or antialiasing")
        for i in range(count):
            offset = i*62
            if o_payload[offset:offset+38] != r_payload[offset:offset+38]:
                raise AssertionError("SH quantization changed Gaussian geometry")
            a = struct.unpack_from("<12e",o_payload,offset+38)
            b = struct.unpack_from("<12e",r_payload,offset+38)
            tolerance = .0013 if i < 1024 else .034
            if max(abs(x-y) for x,y in zip(a,b)) > tolerance:
                raise AssertionError("Appearance error exceeded half the quantization step plus FP16 rounding")
        subprocess.run([executable,"edit",compact,edited,"--bounds","0","0","0","0.5","2","5",
                        "--translate","10","0","0"],check=True,capture_output=True,timeout=30)
        u_meta, u_payload = parse_ply_scene(edited.read_bytes(), decode=False)
        if u_meta != c_meta or struct.unpack_from("<f",u_payload,0)[0] != 10.125:
            raise AssertionError("Editing failed to preserve the compact encoding")
        damaged = bytearray(compressed)
        hdr_len = len(compressed) - len(c_payload)
        struct.pack_into("<f",damaged,hdr_len+count*50,float("nan"))
        corrupt = root / "corrupt.ply"
        corrupt.write_bytes(damaged)
        result = subprocess.run([executable,"repack-scene",corrupt,root/"invalid.ply"],
                                capture_output=True,text=True,timeout=30)
        if result.returncode == 0 or "appearance scale" not in result.stderr:
            raise AssertionError("A nonfinite appearance scale was accepted")


def check_lossless_scenes(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-lossless-scenes-") as temporary:
        root = Path(temporary)
        def run(*args):
            subprocess.run([executable,*args],check=True,capture_output=True,timeout=30)

        raw_seed = root/"raw_seed.blitz"
        raw = root/"raw.ply"
        count = 16384+17
        with raw_seed.open("wb") as out:
            out.write(struct.pack("<8sI",b"BLITZ02\n",count))
            for i in range(count):
                state = [.125,0.,0.,.25,-2.,-3.,-4.,-5.,1.,0.,0.,0.,-2.]
                state += [((i+3*j)%21-10)*(.03 if i < 16384 else .7) for j in range(12)]
                out.write(struct.pack("<3f25e",i/1000.+.125,1.,4.,*state))
        run("repack-scene",raw_seed,raw,"--sh","fp16","--compression","none")
        int8 = root/"int8.ply"
        run("repack-scene",raw,int8,"--sh","int8")
        cameras = root/"cameras.json"
        cameras.write_text("BLITZ_CAMERAS 1 1\n.25 31 25 24 24 15 12 1 0 0 0 0 1 0 0 0 0 1 0\n")
        for i,(source,quant_flag) in enumerate(((raw,0),(int8,1))):
            packed = root/f"packed-{i}.ply"
            decoded = root/f"decoded-{i}.ply"
            run("repack-scene",source,packed,"--compression","lossless")
            data = packed.read_bytes()
            p_meta, p_payload = parse_ply_scene(data, decode=False)
            assert p_meta["compressed"] == 1 and p_meta["quantized"] == quant_flag and len(data) < source.stat().st_size
            run("repack-scene",packed,decoded,"--compression","none")
            assert decoded.read_bytes() == source.read_bytes()

            before, after = root/f"before-{i}",root/f"after-{i}"
            run("render-sequence",cameras,source,before,"--float")
            run("render-sequence",cameras,packed,after,"--float")
            assert (before/"frame_000000.pfm").read_bytes() == (after/"frame_000000.pfm").read_bytes()
            streamed = subprocess.run([executable,"render-sequence",cameras,packed,"--float-stdout"],
                                      capture_output=True,check=True,timeout=30).stdout
            assert streamed == b"".join(frame.read_bytes() for frame in sorted(after.glob("*.pfm")))

            edited = root/f"edited-{i}.ply"
            run("edit",packed,edited,"--bounds","0","0","0","0.5","2","5","--translate","10","0","0")
            e_meta, _ = parse_ply_scene(edited.read_bytes(), decode=False)
            assert e_meta["compressed"] == 1 and e_meta["quantized"] == quant_flag
            edited_raw = root/f"edit-decoded-{i}.ply"
            run("repack-scene",edited,edited_raw,"--compression","none")
            _, er_payload = parse_ply_scene(edited_raw.read_bytes(), decode=False)
            assert struct.unpack_from("<f",er_payload,0)[0] == 10.125

            hdr_len = len(data) - len(p_payload)
            damaged = bytearray(data)
            damaged[hdr_len + 4] ^= 1
            oversized = data.replace(f"comment vertex_count {count}\n".encode(), b"comment vertex_count 999999999\n", 1)
            for n,bad in enumerate((bytes(damaged),oversized,data[:-1],data+b"extra")):
                broken = root/f"broken-{i}-{n}.ply"
                output = root/f"invalid-{i}-{n}.ply"
                broken.write_bytes(bad)
                result = subprocess.run([executable,"repack-scene",broken,output,"--compression","none"],
                                        capture_output=True,timeout=30)
                assert result.returncode != 0 and not output.exists() and not Path(str(output)+".tmp").exists()

        # A tiny frame is stored raw when its codec overhead exceeds any gain.
        tiny_seed = root/"tiny.blitz"
        _, raw_payload = parse_ply_scene(raw.read_bytes())
        tiny_seed.write_bytes(struct.pack("<8sI",b"BLITZ01\n",1)+raw_payload[:62])
        packed = root/"tiny-packed.ply"
        run("repack-scene",tiny_seed,packed,"--compression","lossless")
        _, tp_payload = parse_ply_scene(packed.read_bytes(), decode=False)
        assert struct.unpack_from("<I",tp_payload,0)[0] == 62
        merged = root/"merged.ply"
        run("merge",merged,packed,packed)
        m_meta, _ = parse_ply_scene(merged.read_bytes(), decode=False)
        assert m_meta["compressed"] == 1 and m_meta["vertex_count"] == 2

        # An existing .tmp can be another input or a concurrent writer's file.
        pending = root/"independent.ply.tmp"
        independent = root/"independent.ply"
        pending.write_bytes(tiny_seed.read_bytes())
        run("repack-scene",pending,independent,"--compression","lossless")
        assert pending.read_bytes() == tiny_seed.read_bytes()

        (root/"frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes([120,90,60])*256)
        manifest = root/"capture.blitzdata"
        manifest.write_text('BLITZ_DATASET 1\n'
                            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
                            'seed 0 0 2 120 90 60 0 1\n')
        output = root/"trained"
        run("train",manifest,output,"--steps","1","--compress-scene","1")
        tr_meta, _ = parse_ply_scene((output/"scene.ply").read_bytes(), decode=False)
        assert tr_meta["compressed"] == 1


def check_shape_regularization(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-shape-regularization-") as temporary:
        root = Path(temporary)
        (root/"frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes(3*256))
        manifest = root/"views.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n',encoding="ascii"
        )
        initial = root/"initial.blitz"
        state = [0.] * 25
        state[5:8] = [-8.,-3.,0.]
        state[8] = 1.
        initial.write_bytes(struct.pack("<8sI3f25e",b"BLITZ01\n",1,.05,.075,-2.,*state))
        plan = ["--sh-schedule","legacy","--bf16-sh","0","--ppisp-train","0","--steps","96","--cap","1","--resolution-divisor","1","--shape-warmup","0","--post-growth-pruning","off","--population-recycling","0","--gpu-split-selection","0","--spatial-nyquist","0"]
        initial_data = struct.unpack_from("<3f25e",initial.read_bytes(),12)
        for flag,weight in (("--anisotropy-weight",".005"),("--erank-weight",".002")):
            run = root/flag[2:]
            args = plan+[flag,weight]
            subprocess.run([executable,"train",manifest,run,*args,"--initial-model",initial,
                            "--write-checkpoint","1","--checkpoint-interval",".000001"],
                           check=True,capture_output=True,timeout=30)
            checkpoint = run/"training.ckpt"
            data = checkpoint.read_bytes()
            image_steps, scale_steps = struct.unpack_from("<II",data,len(data)-16)
            if image_steps != 0 or not 0 < scale_steps <= 11:
                raise AssertionError(f"Unexpected clocks for inactive Gaussian {(image_steps,scale_steps)}")
            scene = (run/"scene.ply").read_bytes()
            _, s_payload = parse_ply_scene(scene)
            updated = struct.unpack_from("<3f25e",s_payload,0)
            if updated[:8] != initial_data[:8] or updated[11:] != initial_data[11:]:
                raise AssertionError("Shape regularization updated motion, pose, or appearance")
            if updated[10]-updated[8] >= initial_data[10]-initial_data[8]:
                raise AssertionError(f"Shape regularization failed to reduce anisotropy with {flag}")
            resumed = root/("resumed-"+flag[2:])
            subprocess.run([executable,"train",manifest,resumed,*args,"--resume-checkpoint",checkpoint],
                           check=True,capture_output=True,timeout=30)
            if (resumed/"scene.ply").read_bytes() != scene:
                raise AssertionError("Shape regularization changed after checkpoint recovery")


def check_validity_mask(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-rgb-validity-") as temporary:
        root = Path(temporary)
        width = height = 24
        header = b"P6\n24 24\n255\n"
        mask = (bytes((255,255,255))*15+bytes(3*9))*height
        (root/"mask.ppm").write_bytes(header+mask)
        score = []
        for divisor in (1,2):
            for invalid in (0,255):
                (root/f"target-{invalid}.ppm").write_bytes(
                    header+(bytes((100,90,80))*15+bytes((invalid,))*3*9)*height)
                manifest = root/"scene.blitzdata"
                projection = "20 20 12 12 1 0 0 0 0 1 0 0 0 0 1 0"
                manifest.write_text(
                    "BLITZ_DATASET 1\n"
                    f'view "target-{invalid}.ppm" 0 0 {projection}\n'
                    f'view "target-{invalid}.ppm" 0 1 {projection}\n'
                    'mask 0 "mask.ppm"\nmask 1 "mask.ppm"\nseed 0 0 2 128 128 128 0 1\n',
                    encoding="ascii",
                )
                run = root/f"{divisor}-{invalid}"
                subprocess.run([executable,"train",manifest,run,"--steps","12","--cap","1",
                                "--resolution-divisor",str(divisor),"--ssim",".2"],
                               check=True,capture_output=True,timeout=30)
                result = json.loads((run/"metrics.json").read_text())
                if result["masked_training_views"] != 1:
                    raise AssertionError("Training mask not counted")
                score.append(result["held_out_psnr"])
            if abs(score[-1]-score[-2]) > 1e-5:
                raise AssertionError(f"Invalid pixels affected a held-out result at divisor {divisor}: {score}")


def check_observation_clock(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-observation-clock-") as temporary:
        root = Path(temporary)
        (root/"frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes((110,100,90))*256)
        manifest = root/"views.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n',
            encoding="ascii",
        )
        initial = root/"initial.blitz"
        state = [0.] * 25
        state[5:8] = [math.log(.15)] * 3
        state[8] = 1.
        initial.write_bytes(struct.pack("<8sI",b"BLITZ01\n",2) +
                            b"".join(struct.pack("<3f25e",.11,.09,z,*state) for z in (2.,-2.)))
        args = ["--sh-schedule","legacy","--bf16-sh","0","--ppisp-train","0","--steps","200","--cap","2","--resolution-divisor","1",
                "--densify-from","200","--densify-until","200","--observation-clock","1","--post-growth-pruning","off",
                "--population-recycling","0","--gpu-split-selection","0","--spatial-nyquist","0"]
        run = root/"clock"
        call = subprocess.run([executable,"train",manifest,run,*args,"--initial-model",initial,
                               "--write-checkpoint","1","--checkpoint-interval",".000001"],
                              check=True,capture_output=True,timeout=30)
        if b"Recycled 1 stale Gaussians" not in call.stdout:
            raise AssertionError(f"Stale row was not recycled: {call.stdout}")
        checkpoint = run/"training.ckpt"
        data = checkpoint.read_bytes()
        active_count, inactive_count, active_rate, active_at, inactive_rate, inactive_at = struct.unpack_from(
            "<IIfIfI",data,len(data)-32)
        if not 0 < active_count <= active_at < 200 or not 0.0 < active_rate < 1.0:
            raise AssertionError(f"Invalid active clock: {(active_count,active_rate,active_at)}")
        if (inactive_count,inactive_rate,inactive_at) != (0,0.,0):
            raise AssertionError("Unobserved Gaussian advanced its activity clock")
        resumed = root/"resumed"
        recovery = subprocess.run([executable,"train",manifest,resumed,*args,"--resume-checkpoint",checkpoint],
                                  check=True,capture_output=True,timeout=30)
        o_meta, original = parse_ply_scene((run/"scene.ply").read_bytes())
        r_meta, restored = parse_ply_scene((resumed/"scene.ply").read_bytes())
        if b"Recycled 1 stale Gaussians" not in recovery.stdout or len(original) != len(restored) or o_meta != r_meta:
            raise AssertionError("Observation-clock recycling changed after checkpoint recovery")
        # CUDA accumulation order can move float32/fp16 fields by a rounding bit.
        for offset in range(0,len(original),62):
            old = struct.unpack_from("<3f25e",original,offset)
            new = struct.unpack_from("<3f25e",restored,offset)
            if any(not math.isclose(a,b,rel_tol=2e-3,abs_tol=2e-3) for a,b in zip(old,new)):
                raise AssertionError("Observation-clock optimizer state changed after checkpoint recovery")


def check_export_pruning(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-export-pruning-") as temporary:
        root = Path(temporary)
        (root/"frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes((110,100,90))*256)
        manifest = root/"views.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "frame.ppm" 0 1 20 20 8 8 1 0 0 .4 0 1 0 0 0 0 1 0\n',
            encoding="ascii",
        )
        def write_initial(name, rows):
            initial = root/name
            data = bytearray(struct.pack("<8sI",b"BLITZ01\n",len(rows)))
            for depth,opacity in rows:
                state = [0.] * 25
                state[5:8] = [math.log(.06)] * 3
                state[8] = 1.
                state[12] = opacity
                data += struct.pack("<3f25e",0.,0.,depth,*state)
            initial.write_bytes(data)
            return initial
        initial = write_initial("initial.blitz",[(2.,0.),(.08,0.),(3.,-20.)])
        args = ["--steps","1","--cap","3","--resolution-divisor","1","--initial-model",initial]
        safe = root/"safe"
        subprocess.run([executable,"train",manifest,safe,*args],check=True,capture_output=True,timeout=30)
        m = json.loads((safe/"metrics.json").read_text())
        if (m["training_gaussians"],m["gaussians"],m["export_pruned_rows"],m["export_near_camera_rows"]) != (3,2,1,0):
            raise AssertionError(f"Default export did not remove only the invisible row: {m}")
        run = root/"pruned"
        subprocess.run([executable,"train",manifest,run,*args,"--aggressive-export-pruning","1"],
                       check=True,capture_output=True,timeout=30)
        m = json.loads((run/"metrics.json").read_text())
        if (m["training_gaussians"],m["gaussians"],m["export_pruned_rows"],m["export_near_camera_rows"]) != (3,1,2,1):
            raise AssertionError(f"Export did not compact the near and faint rows: {m}")
        _, scene = parse_ply_scene((run/"scene.ply").read_bytes())
        if abs(struct.unpack_from("<f",scene,8)[0]-2.) > .002:
            raise AssertionError("A valid export row was removed")
        stopped = root/"stopped"
        control = root/"control.txt"
        control.write_text("stop\n",encoding="ascii")
        subprocess.run([executable,"train",manifest,stopped,*args,"--aggressive-export-pruning","1",
                        "--write-checkpoint","1","--control",control],check=True,capture_output=True,timeout=30)
        m = json.loads((stopped/"metrics.json").read_text())
        if m["steps"] != 0 or m["gaussians"] != 3:
            raise AssertionError("A stop before training changed the initial population")
        resumed = root/"resumed"
        subprocess.run([executable,"train",manifest,resumed,"--steps","1","--cap","3","--resolution-divisor","1",
                        "--aggressive-export-pruning","1","--resume-checkpoint",stopped/"training.ckpt"],
                       check=True,capture_output=True,timeout=30)
        resumed_metrics = json.loads((resumed/"metrics.json").read_text())
        if (resumed_metrics["gaussians"],resumed_metrics["export_pruned_rows"],
            resumed_metrics["export_near_camera_rows"]) != (1,2,1):
            raise AssertionError("Final pruning differed after resume")
        _, resumed_payload = parse_ply_scene((resumed/"scene.ply").read_bytes())
        resumed_position = struct.unpack_from("<3f",resumed_payload,0)
        if any(abs(a-b) > 1.e-4 for a,b in zip(resumed_position,struct.unpack_from("<3f",scene,0))):
            raise AssertionError("Final pruning retained a different Gaussian after resume")
        cameras = root/"prune-probes.blitzcam"
        calibration = ["20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0",
                       "20 20 8 8 1 0 0 .02 0 1 0 0 0 0 1 0"]
        cameras.write_text("BLITZ_CAMERAS 1 2\n"+"".join(f"0 16 16 {row}\n" for row in calibration))
        rates = root/"prune-rates.txt"
        rates.write_text("BLITZ_RATES 1 1\n"+"".join(
            f"{group} 1e-9 1e-9\n" for group in ("position", "velocity", "time", "temporal_width",
                                               "scale", "rotation", "opacity", "color_dc", "color_sh")))
        mask = root/"prune-mask.ppm"
        mask.write_bytes(b"P6\n16 16\n255\n" + (bytes(12) + bytes([255])*36)*16)
        sweep_scene = write_initial("sweep.blitz",[(2.,0.),(-2.,0.),(-4.,0.)])
        sweep_manifest = root/"sweep.blitzdata"
        sweep_manifest.write_text("BLITZ_DATASET 1\n"+"".join(
            f'view "frame.ppm" 0 0 {row}\n' for row in calibration)+
            f'view "frame.ppm" 0 1 {calibration[0]}\n'+
            "seed 0 0 -2 110 100 90 0 1\n")
        sweep = root/"sweep"
        subprocess.run([executable,"train",sweep_manifest,sweep,"--steps","1","--cap","3",
                        "--resolution-divisor","1","--initial-model",sweep_scene,
                        "--sensitivity-export-pruning","0.1","--learning-rates",rates],
                       check=True,capture_output=True,timeout=30)
        sensitivity = json.loads((sweep/"metrics.json").read_text())
        assert (sensitivity["sensitivity_sweep_views"],sensitivity["sensitivity_supported_hidden"],
                sensitivity["sensitivity_unsupported_candidates"],
                sensitivity["export_validation_retired"],sensitivity["gaussians"]) == (2,1,1,1,2), sensitivity
        _, sweep_payload = parse_ply_scene((sweep/"scene.ply").read_bytes())
        assert struct.unpack_from("<f",sweep_payload,62+8)[0] == -2.

        # The projection variant is embedded in the model, including after packing.
        studio = root/"studio.ply"
        near_only = write_initial("close.blitz",[(.08,0.)])
        subprocess.run([executable,"repack-scene",near_only,studio,"--projection","clamped",
                        "--compression","lossless"],check=True,capture_output=True,timeout=30)
        st_meta, _ = parse_ply_scene(studio.read_bytes(), decode=False)
        assert st_meta["clamped_projection"] == 1 and st_meta["compressed"] == 1
        for name,model in (("studio",studio),("legacy",near_only)):
            subprocess.run([executable,"render-sequence",cameras,model,root/(name+"-projection")],
                           check=True,capture_output=True,timeout=30)
        studio_pixels=(root/"studio-projection/frame_000000.ppm").read_bytes().split(b"\n",3)[3]
        legacy_pixels=(root/"legacy-projection/frame_000000.ppm").read_bytes().split(b"\n",3)[3]
        assert not any(studio_pixels) and any(legacy_pixels)
        projected_initial = root/"projected.ply"
        subprocess.run([executable,"repack-scene",initial,projected_initial,"--projection","clamped"],
                       check=True,capture_output=True,timeout=30)
        pending = root/"studio-stop"
        study = ["--sh-schedule","legacy","--steps","1","--cap","3","--resolution-divisor","1","--post-growth-pruning","off"]
        subprocess.run([executable,"train",manifest,pending,*study,"--initial-model",projected_initial,
                        "--control",control,"--write-checkpoint","1"],
                       check=True,capture_output=True,timeout=30)
        projected_checkpoint = pending/"training.ckpt"
        p_ckpt_hdr = parse_ckpt_header(projected_checkpoint.read_bytes())
        assert p_ckpt_hdr["clamped_projection"] is True and p_ckpt_hdr["packed_adam"] is True
        recovered = root/"studio-resumed"
        subprocess.run([executable,"train",manifest,recovered,*study,"--resume-checkpoint",projected_checkpoint],
                       check=True,capture_output=True,timeout=30)
        rec_meta, _ = parse_ply_scene((recovered/"scene.ply").read_bytes())
        assert rec_meta["clamped_projection"] == 1
        wrong = subprocess.run([executable,"train",manifest,root/"projection-override",*study,
                                "--resume-checkpoint",projected_checkpoint,"--projection","legacy"],
                               capture_output=True,text=True,timeout=30)
        assert wrong.returncode and "selected projection mode" in wrong.stderr
        # Recover the activation step and the SH-specific optimizer state from the checkpoint.
        appearance_pending = root/"sh-stop"
        appearance = ["--steps","3","--cap","3","--resolution-divisor","1","--post-growth-pruning","off"]
        subprocess.run([executable,"train",manifest,appearance_pending,*appearance,
                        "--initial-model",projected_initial,"--control",control,
                        "--sh-schedule","resolution-ramp","--sh-start","2","--write-checkpoint","1"],
                       check=True,capture_output=True,timeout=30)
        scheduled_checkpoint = appearance_pending/"training.ckpt"
        s_ckpt_hdr = parse_ckpt_header(scheduled_checkpoint.read_bytes())
        assert s_ckpt_hdr["ramped_sh"] is True and s_ckpt_hdr["sh_start"] == 2
        appearance_resumed = root/"sh-resume"
        subprocess.run([executable,"train",manifest,appearance_resumed,*appearance,
                        "--resume-checkpoint",scheduled_checkpoint],
                       check=True,capture_output=True,timeout=30)
        appearance_metrics = json.loads((appearance_resumed/"metrics.json").read_text())
        assert appearance_metrics["clamped_projection"] and appearance_metrics["ramped_sh_schedule"]
        assert appearance_metrics["sh_start_step"] == 2 and appearance_metrics["active_sh_degree"] == 1
        wrong = subprocess.run([executable,"train",manifest,root/"sh-override",*appearance,
                                "--resume-checkpoint",scheduled_checkpoint,"--sh-start","3"],
                               capture_output=True,text=True,timeout=30)
        assert wrong.returncode and "selected SH schedule" in wrong.stderr

        for name, truth, expected in (
            ("accept",write_initial("truth.blitz",[(2.,0.)]),1), ("veto",initial,0)):
            frames = root/(name+"-source")
            subprocess.run([executable,"render-sequence",cameras,truth,frames],
                           check=True,capture_output=True,timeout=30)
            views = root/(name+".blitzdata")
            mask_rows = ""
            if name == "accept":
                for f in frames.glob("*.ppm"):
                    header = f.read_bytes().split(b"\n",3)
                    pixels = bytearray(header[3])
                    for y in range(16):
                        pixels[48*y:48*y+12] = bytes([255])*12
                    f.write_bytes(b"\n".join(header[:3])+b"\n"+pixels)
                mask_rows = 'mask 0 "prune-mask.ppm"\nmask 1 "prune-mask.ppm"\n'
            views.write_text("BLITZ_DATASET 1\n"+"".join(
                f'view "{frames.name}/frame_{i:06d}.ppm" 0 0 {row}\n' for i,row in enumerate(calibration))+
                f'view "frame.ppm" 0 1 {calibration[0]}\n'+mask_rows)
            output = root/name
            subprocess.run([executable,"train",views,output,*args,"--validated-export-pruning","1",
                            "--learning-rates",rates],check=True,capture_output=True,timeout=30)
            m = json.loads((output/"metrics.json").read_text())
            actual = (m["export_validation_candidates"],m["export_validation_views"],
                      m["export_validation_trials"],m["export_validation_retired"],m["gaussians"])
            assert actual == (1,2,1,expected,2-expected), (name,actual,m)

            training = root/(name+"-training")
            common = ["--steps","2","--cap","3","--resolution-divisor","1","--densify-from","1","--densify-until","2",
                      "--learning-rates",rates,"--validated-prune-interval","1",
                      "--population-recycling","0","--gpu-split-selection","0"]
            if name == "accept":
                common += ["--offload-adam","1","--adam-cache-mib","1","--temporal-window","1"]
            subprocess.run([executable,"train",views,training,*common,"--initial-model",initial,
                            "--write-checkpoint","1","--checkpoint-interval",".000001"],
                           check=True,capture_output=True,timeout=30)
            metrics = json.loads((training/"metrics.json").read_text())
            assert (metrics["training_pruning_events"],metrics["training_pruned_rows"]) == (2,expected), (name,metrics)
            if name == "accept":
                assert metrics["adam_host_bytes"] and metrics["adam_page_uploads"], metrics

            resumed = root/(name+"-training-resumed")
            subprocess.run([executable,"train",views,resumed,*common,"--resume-checkpoint",
                            training/"training.ckpt"],check=True,capture_output=True,timeout=30)
            restored = json.loads((resumed/"metrics.json").read_text())
            assert (restored["training_pruning_events"],restored["training_pruned_rows"],
                    restored["gaussians"]) == (1,0,metrics["gaussians"]), (name,restored)
            e_meta, expected_scene = parse_ply_scene((training/"scene.ply").read_bytes())
            a_meta, actual_scene = parse_ply_scene((resumed/"scene.ply").read_bytes())
            assert e_meta == a_meta and len(expected_scene) == len(actual_scene), name
            for before, after in zip(struct.iter_unpack("<3f25e",expected_scene),
                                     struct.iter_unpack("<3f25e",actual_scene)):
                assert all(abs(a-b) <= 1e-7 for a,b in zip(before,after)), (name,before,after)

            if name == "accept":
                grow = root/"retire-and-recycle"
                subprocess.run([executable,"train",views,grow,"--steps","100","--cap","3",
                                "--initial-model",initial,"--learning-rates",rates,"--resolution-divisor","1",
                                "--validated-prune-interval","1","--densify-from","100","--densify-until","100",
                                "--population-recycling","0","--gpu-split-selection","0"],
                               env=dict(os.environ,BLITZ_PACKED_ADAM="0"),
                               check=True,capture_output=True,timeout=30)
                m = json.loads((grow/"metrics.json").read_text())
                _, data = parse_ply_scene((grow/"scene.ply").read_bytes())
                assert (m["training_pruned_rows"],m["training_gaussians"],m["gaussians"]) == (1,3,2), m
                assert all(struct.unpack_from("<f",data,8+row*62)[0] > 1.5 for row in range(2))
        all_near = write_initial("all-near.blitz",[(.08,0.)])
        subprocess.run([executable,"train",manifest,root/"fallback","--steps","1","--cap","1",
                        "--resolution-divisor","1","--initial-model",all_near,"--aggressive-export-pruning","1"],
                       check=True,capture_output=True,timeout=30)
        m = json.loads((root/"fallback/metrics.json").read_text())
        if m["gaussians"] != 1 or m["export_pruned_rows"]:
            raise AssertionError("The trainer failed to preserve a nonempty scene")


def check_screen_densification(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-screen-densification-") as temporary:
        root = Path(temporary)
        (root/"frame.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes((180,110,90))*256)
        manifest = root/"views.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "frame.ppm" 1 0 20 20 8 8 1 0 0 .15 0 1 0 0 0 0 1 0\n',
            encoding="ascii",
        )
        initial = root/"initial.blitz"
        state = [0.] * 25
        state[3:12] = [.5, 0., math.log(.5), math.log(.15), math.log(.1),
                       math.sqrt(.5), 0., 0., math.sqrt(.5)]
        initial.write_bytes(struct.pack("<8sI3f25e", b"BLITZ01\n",1,.05,.075,2.,*state))
        profile = root/"rates.txt"
        profile.write_text(
            "BLITZ_RATES 1 100\n"+"".join(
                f"{group} 1e-9 1e-9\n" for group in
                ("position","velocity","time","temporal_width","scale","rotation","opacity","color_dc","color_sh")
            ), encoding="ascii",
        )
        args = ["--sh-schedule","legacy","--bf16-sh","0","--ppisp-train","0","--steps","100","--cap","2","--resolution-divisor","1","--densify-from","100",
                "--densify-until","100","--screen-densification","1","--learning-rates",profile,"--post-growth-pruning","off",
                "--population-recycling","0","--gpu-split-selection","0","--spatial-nyquist","0"]
        run = root/"trained"
        subprocess.run([executable,"train",manifest,run,*args,"--initial-model",initial,
                        "--write-checkpoint","1","--checkpoint-interval",".000001"],
                       check=True,capture_output=True,timeout=30)
        checkpoint = run/"training.ckpt"
        data = checkpoint.read_bytes()
        magnitude, views = struct.unpack_from("<fI",data,len(data)-16)
        if not (magnitude > 0 and views == 99):
            raise AssertionError(f"Expected accumulated screen gradients before splitting, got {(magnitude, views)}")
        metrics = json.loads((run/"metrics.json").read_text())
        if metrics["gaussians"] != 2 or metrics["densified_rows"] != 1:
            raise AssertionError(f"Expected one split, got {metrics}")
        scene = (run/"scene.ply").read_bytes()
        _, s_payload = parse_ply_scene(scene)
        a = struct.unpack_from("<3f25e",s_payload,0)
        b = struct.unpack_from("<3f25e",s_payload,62)
        if abs(a[0]-b[0]) > 1e-4 or abs((b[1]-a[1])-.5) > .002 or abs(a[8]-math.log(.25)) > .002:
            raise AssertionError("Expected the rotated major axis and halved scale")
        resumed = root/"resumed"
        subprocess.run([executable,"train",manifest,resumed,*args,"--resume-checkpoint",checkpoint],
                       check=True,capture_output=True,timeout=30)
        if (resumed/"scene.ply").read_bytes() != scene:
            raise AssertionError("Screen-space checkpoint recovery changed the split")


def check_ppisp_recovery(executable, dropout=False):
    with tempfile.TemporaryDirectory(prefix="blitz-ppisp-recovery-") as temporary:
        root = Path(temporary)
        for name, rgb in (("light",(130,120,110)),("dark",(65,60,55))):
            (root / f"{name}.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes(rgb)*256)
        manifest = root / "rig.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "light.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "light.ppm" 1 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "dark.ppm" 0 0 20 20 8 8 1 0 0 -.25 0 1 0 0 0 0 1 0\n'
            'view "dark.ppm" 0 1 20 20 8 8 1 0 0 .25 0 1 0 0 0 0 1 0\n'
            'seed .02 0 2 140 132 124 0 1\n', encoding="ascii",
        )
        args = ["--steps","220","--cap","1","--resolution-divisor","1","--ppisp-train","1","--post-growth-pruning","off"]
        if dropout:
            args += ["--gaussian-dropout",".2","--sh-dropout",".4","--dropout-steps","180"]
        run = root/"trained"
        subprocess.run([executable,"train",manifest,run,*args,"--write-checkpoint","1",
                        "--checkpoint-interval",".003"],check=True,capture_output=True,timeout=30)
        report = json.loads((run/"metrics.json").read_text())
        if report["ppisp_cameras"] != 2 or report["ppisp_frames"] != 3:
            raise AssertionError(f"Incorrect rig layout or held-out observation leaked: {report}")
        checkpoint = run/"training.ckpt"
        size = 3*9+2*27
        data = checkpoint.read_bytes()
        photometric = struct.unpack_from(f"<{size}f",data,len(data)-8-3*4*size)
        if not any(abs(value)>1e-7 for value in photometric[:27]):
            raise AssertionError("PPISP exposure and color did not receive updates")
        resume = root/"resumed"
        subprocess.run([executable,"train",manifest,resume,*args,"--resume-checkpoint",checkpoint],
                       check=True,capture_output=True,timeout=30)
        if (resume/"scene.ply").read_bytes() != (run/"scene.ply").read_bytes():
            raise AssertionError("PPISP checkpoint recovery changed the deterministic scene")


def check_temporal_export(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-temporal-test-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes(16*16*3))
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\nframe_interval 0.5\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 255 255 255 0 0.002\n', encoding="ascii",
        )
        cameras = root / "midpoint.blitzcam"
        cameras.write_text(
            "BLITZ_CAMERAS 1 1\n"
            "0.25 16 16 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n", encoding="ascii",
        )
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="ascii")
        for enabled in (False, True):
            exported = root / f"export-{enabled}"
            subprocess.run(
                [executable, "train", manifest, exported, "--control", control,
                 "--steps", "2", "--resolution-divisor", "1", "--write-checkpoint", "1",
                 "--compress-scene", "0", "--quantize-sh", "0", "--temporal-nyquist", str(int(enabled))],
                check=True, capture_output=True, timeout=30,
            )
            scene = exported / "scene.ply"
            _, s_payload = parse_ply_scene(scene.read_bytes())
            width = struct.unpack_from("<e", s_payload, 12+2*(7-3))[0]
            floor = math.log(.5 / math.sqrt(2 * math.log(255)))
            if (enabled and abs(width - floor) > .002) or (not enabled and width >= floor):
                raise AssertionError(f"Wrong exported temporal width with floor={enabled}: {width}")
            renders = root / f"renders-{enabled}"
            subprocess.run(
                [executable, "render-sequence", cameras, scene, renders],
                check=True, capture_output=True, timeout=30,
            )
            rgb = (renders / "frame_000000.ppm").read_bytes().split(b"\n",3)[3]
            if any(rgb) != enabled:
                raise AssertionError("Unexpected splat visibility between sampled frames")
            if enabled:
                checkpoint = exported / "training.ckpt"
                resume = [executable, "train", manifest, root / "resumed-temporal",
                          "--steps", "2", "--resolution-divisor", "1", "--resume-checkpoint", checkpoint]
                mismatch = subprocess.run(resume + ["--temporal-nyquist", "0"],
                                          capture_output=True, text=True, timeout=30)
                if mismatch.returncode == 0 or "training settings" not in mismatch.stderr:
                    raise AssertionError("Resume accepted a changed temporal Nyquist setting")
                resume[3] = root / "resumed-with-floor"
                subprocess.run(resume + ["--temporal-nyquist", "1"],
                               check=True, capture_output=True, timeout=30)

        original = manifest.read_text(encoding="ascii")
        view = next(line for line in original.splitlines() if line.startswith("view "))
        for case, gap in (("uneven", .6875), ("unknown-cadence", 1.0)):
            if case == "uneven":
                extra = [view.replace('" 0 0 ', f'" {time} 0 ', 1)
                         for time in (.75, 0, 1, .0625)]
                manifest.write_text(original + "\n".join(extra) + "\n", encoding="ascii")
            else:
                manifest.write_text(original.replace("frame_interval 0.5\n", ""), encoding="ascii")
            output = root / case
            subprocess.run([executable, "train", manifest, output, "--control", control,
                            "--steps", "2", "--resolution-divisor", "1", "--temporal-nyquist", "1",
                            "--compress-scene", "0", "--quantize-sh", "0", "--velocity-constraints", "0"],
                           check=True, capture_output=True, timeout=30)
            _, s_payload = parse_ply_scene((output / "scene.ply").read_bytes())
            width = struct.unpack_from("<e", s_payload, 20)[0]
            expected = math.log(gap / math.sqrt(2 * math.log(255)))
            if not expected <= width < expected + .002:
                raise AssertionError(f"{case}: expected log width {expected}, got {width}")


def check_velocity_constraints(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-studio-velocity-") as temporary:
        root = Path(temporary)
        pixels = (bytes(8*3) + bytes([255])*(8*3))*16
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n" + pixels)
        manifest = root / "views.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\nframe_interval 0.125\n'
            'view "frame.ppm" 0.125 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n', encoding="ascii",
        )
        initial = root / "initial.blitz"
        pad = struct.pack("<3f25e", 0., 0., -2., *([0.] * 8 + [1.] + [0.] * 16))
        scene = bytearray(struct.pack("<8sI", b"BLITZ01\n", 1028)) + pad * 1024
        for depth, speed, sigma, scale in (
            (-2., 100., .25, .02), (-2., 0., .001, .25), (2., 0., .25, .09), (-2., 1., .25, .02),
        ):
            state = [0.] * 25
            state[0], state[4], state[8] = speed, math.log(sigma), 1.
            state[5:8] = [math.log(scale)] * 3
            scene += struct.pack("<3f25e", 0., 0., depth, *state)
        initial.write_bytes(scene)
        rates = root / "learning-rates.txt"
        rates.write_text("BLITZ_RATES 1 1\n" + "".join(
            f"{group} {rate} {rate}\n" for group, rate in (
                ("position", .00016), ("velocity", .01), ("time", .00016), ("temporal_width", .00016),
                ("scale", .00016), ("rotation", .00016), ("opacity", .00016),
                ("color_dc", .00016), ("color_sh", .00016),
            )), encoding="ascii")

        def optimize(name, divisor, enabled):
            run = root / name
            subprocess.run(
                [executable, "train", manifest, run, "--initial-model", initial, "--steps", "1",
                 "--cap", "1028", "--resolution-divisor", str(divisor), "--velocity-constraints", str(int(enabled)),
                 "--temporal-nyquist", "0", "--anisotropy-weight", "0", "--erank-weight", "0",
                 "--learning-rates", rates],
                check=True, capture_output=True, timeout=30,
            )
            out_meta, out_payload = parse_ply_scene((run / "scene.ply").read_bytes())
            assert out_meta["element_vertex"] == 1028
            first, second, third, fourth = (struct.unpack_from("<3f25e", out_payload, (1024 + k) * 62) for k in range(4))
            return first[3], math.exp(second[7]), third[3], fourth[3]

        speed, width, original_update, undamped = optimize("disabled", 1, False)
        assert speed == 100 and math.isclose(width, .001, rel_tol=.01), (speed, width)
        speed, width, _, _ = optimize("reduced", 2, True)
        floor = .05625 * .125
        assert math.isclose(speed, 4., rel_tol=.003) and math.isclose(width, floor, rel_tol=.003), (speed, width)
        speed, width, velocity_update, damped = optimize("full", 1, True)
        expanded = floor*(1. + 8.*(.25/.12-1.)**2)
        assert math.isclose(speed, 4., rel_tol=.003) and math.isclose(width, expanded, rel_tol=.003), (speed, width)
        assert abs(original_update) > 5.e-5 and math.isclose(velocity_update/original_update, .4, rel_tol=.02), (
            original_update, velocity_update)
        assert undamped == 1. and math.isclose(damped, .976, abs_tol=.0005), (undamped, damped)


def check_spatial_scene(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-spatial-test-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes(16*16*3))
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8.5 8.5 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 255 255 255 0 1\n', encoding="ascii",
        )
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="ascii")
        for enabled in (False, True):
            output = root / f"export-{enabled}"
            subprocess.run(
                [executable, "train", manifest, output, "--control", control,
                 "--resolution-divisor", "1", "--spatial-antialiasing", str(int(enabled))],
                check=True, capture_output=True, timeout=30,
            )
            scene = output / "scene.ply"
            s_meta, s_payload = parse_ply_scene(scene.read_bytes())
            if s_meta["antialiasing"] != int(enabled) or len(s_payload) != 62:
                raise AssertionError("Spatial filter mode changed the saved row layout")
            edited = root / f"edited-{enabled}.ply"
            subprocess.run(
                [executable, "edit", scene, edited, "--bounds", "-1", "-1", "1", "1", "1", "3",
                 "--translate", "0", "0", "0"], check=True, capture_output=True, timeout=30,
            )
            rgb = root / f"render-{enabled}.ppm"
            subprocess.run([executable, "render", manifest, edited, rgb], check=True,
                           capture_output=True, timeout=30)
            center = rgb.read_bytes().split(b"\n",3)[3][3*(8*16+8)]
            variance = (10*math.exp(struct.unpack_from("<e", s_payload, 22)[0]))**2
            alpha = 1/(1+math.exp(-struct.unpack_from("<e", s_payload, 36)[0]))
            expected = 255*alpha*(variance/(variance+.3) if enabled else 1)
            if abs(center-expected) > 1:
                raise AssertionError(f"Rendered alpha {center} does not match {expected} for filter={enabled}")


def check_spatial_floor(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-footprint-test-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes(16*16*3))
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 8 8 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "frame.ppm" 0 1 80 80 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 255 255 255 0 1\n', encoding="ascii",
        )
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="ascii")
        options = ["--steps", "2", "--resolution-divisor", "1", "--spatial-nyquist", "1"]
        stopped = root / "stopped"
        subprocess.run([executable, "train", manifest, stopped, *options,
                        "--control", control, "--write-checkpoint", "1"],
                       check=True, capture_output=True, timeout=30)
        resumed = root / "resumed"
        subprocess.run([executable, "train", manifest, resumed, *options,
                        "--resume-checkpoint", stopped / "training.ckpt"],
                       check=True, capture_output=True, timeout=30)
        expected = math.log(.25 / math.sqrt(2*math.log(255)))
        for folder in (stopped, resumed):
            _, s_payload = parse_ply_scene((folder / "scene.ply").read_bytes())
            axes = struct.unpack_from("<3e", s_payload, 22)
            if any(scale < expected or scale > expected+.03 for scale in axes):
                raise AssertionError(f"Unexpected training-camera scale floor: {axes}")


def check_capture_color(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-color-test-") as temporary:
        root = Path(temporary)
        for name, value in (("ref", (160,140,120)), ("other", (145,160,110))):
            (root / f"{name}.ppm").write_bytes(b"P6\n32 24\n255\n"+bytes(value)*32*24)
        pose = "1 0 0 0 0 1 0 0 0 0 1 0"
        shifted = "1 0 0 -0.25 0 1 0 0 0 0 1 0"
        manifest = root / "dataset.blitzdata"
        rows = ["BLITZ_DATASET 1", "frame_interval 1"]
        for t in (0,1):
            rows += [f'view "ref.ppm" {t} 0 32 32 16 12 {pose}',
                     f'view "other.ppm" {t} 0 32 32 16 12 {shifted}']
        for t in (0,1):
            rows += [f"match {2*t+1} {2*t} {x-4+.5} {y+.5} {x+.5} {y+.5} 1"
                     for y in range(2,22) for x in range(6,30)]
        manifest.write_text("\n".join(rows)+"\n",encoding="ascii")
        control = root / "control"
        control.write_text("stop\n", encoding="ascii")
        out = root / "fit"
        subprocess.run([executable,"train",manifest,out,"--color-correction","1","--control",control,
                        "--resolution-divisor","1"],check=True,capture_output=True,timeout=30)
        fit = json.loads((out / "metrics.json").read_text())["color_correction"]
        if fit["fitted_samples"] != 480 or fit["validation_samples"] != 480:
            raise AssertionError("Unexpected capture color calibration split")
        ref, other = fit["gains"]
        ratio = [o / r for r, o in zip(ref, other)]
        if not (ratio[0] > 1.15 and ratio[1] < .85 and ratio[2] > 1.12):
            raise AssertionError(f"Camera gains did not follow the observed exposure: {fit}")
        if not all(after < before for before,after in zip(fit["before_mae"],fit["after_mae"])):
            raise AssertionError("Camera correction did not improve reserved observations")
        _, fit_payload = parse_ply_scene((out / "scene.ply").read_bytes())
        dc = struct.unpack_from("<3e", fit_payload, 38)
        seed_rgb = [(value*.2820948+.5)*255 for value in dc]
        expected_seed = [255.0 * (((c / 255.0) ** 2.2) * g) ** (1.0 / 2.2) for c, g in zip((160, 140, 120), ref)]
        if max(abs(a-b) for a,b in zip(seed_rgb, expected_seed)) > 6:
            raise AssertionError(f"Camera gains were not applied to match seed colors: {seed_rgb} vs {expected_seed}")
        saved = root / "saved.blitzdata"
        saved.write_text("\n".join(rows + [
            "camera_gain 0 " + " ".join(str(value) for value in ref),
            "camera_gain 1 " + " ".join(str(value) for value in other),
        ]) + "\n", encoding="ascii")
        saved_out = root / "saved-fit"
        subprocess.run([executable,"train",saved,saved_out,"--color-correction","1","--control",control,
                        "--resolution-divisor","1"],check=True,capture_output=True,timeout=30)
        _, saved_payload = parse_ply_scene((saved_out / "scene.ply").read_bytes())
        saved_dc = struct.unpack_from("<3e", saved_payload, 38)
        saved_seed_rgb = [(value*.2820948+.5)*255 for value in saved_dc]
        if max(abs(a-b) for a,b in zip(saved_seed_rgb, expected_seed)) > 6:
            raise AssertionError(f"Saved camera gains were not applied to match seed colors: {saved_seed_rgb} vs {expected_seed}")


def check_motion_spawning(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-spawning-test-") as temporary:
        root = Path(temporary)
        for name, rgb in (("motion",(220,80,50)), ("dark",(0,0,0))):
            (root / f"{name}.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes(rgb)*16*16)
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\nframe_interval 1\n'
            'view "motion.ppm" 0 0 16 16 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "motion.ppm" 0 0 16 16 8 8 1 0 0 -0.25 0 1 0 0 0 0 1 0\n'
            'view "dark.ppm" 1 0 16 16 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "dark.ppm" 1 0 16 16 8 8 1 0 0 -0.25 0 1 0 0 0 0 1 0\n'
            'seed 50 50 2 100 100 100 0 1\n'
            'match 0 1 8.5 8.5 6.5 8.5 0.15\n'
            'match 2 3 8.5 8.5 6.5 8.5 0.15\n', encoding="ascii",
        )
        # The evidence thresholds in this fixture assume fixed seed initialization.
        args = [executable,"train",manifest,root/"checkpointed","--steps","16","--cap","100",
                "--resolution-divisor","1","--motion-spawning","1","--adaptive-init","0"]
        subprocess.run(args+["--write-checkpoint","1","--checkpoint-interval",".000001"],
                       check=True,capture_output=True,timeout=30)
        saved = (root/"checkpointed"/"training.ckpt").read_bytes()
        completed = parse_ckpt_header(saved)["completed"]
        if not 12 <= completed < 16:
            raise AssertionError("Expected checkpoint after evidence-guided insertion")
        out = root / "resumed"
        args[3] = out
        subprocess.run(args+["--resume-checkpoint",root/"checkpointed"/"training.ckpt"],
                       check=True,capture_output=True,timeout=30)
        result = json.loads((out/"metrics.json").read_text())
        evidence = result["spawning_evidence"]
        if result["spawned_rows"] != 1 or result["gaussians"] != 2 or evidence != {
            "candidates": 2, "observed_endpoints": 4, "qualified_pairs": 1, "selection_step": 12,
        }:
            raise AssertionError(f"Unexpected motion-gated spawning: {result}")

        with manifest.open("a",encoding="ascii") as stream:
            stream.write("match 0 1 11.5 8.5 9.5 8.5 0.15\n")
        output = root/"two-rounds"
        plan = [executable,"train",manifest,output,"--steps","16","--cap","3","--resolution-divisor","1",
                "--motion-spawning","1","--adaptive-init","0","--spawning-rounds","2"]
        trained = subprocess.run(plan+["--write-checkpoint","1","--checkpoint-interval",".000001"],
                                 check=True,capture_output=True,timeout=30)
        for line in (b"Spawning round 1/2 at iteration 8 inserted 1", b"Spawning round 2/2 at iteration 12 inserted 1"):
            if line not in trained.stdout:
                raise AssertionError(trained.stdout.decode())
        metrics = json.loads((output/"metrics.json").read_text())
        audit = metrics["spawning_evidence"]
        if metrics["spawned_rows"] != 2 or audit["selection_steps"] != [8,12] or audit["observed_endpoints"] != 4:
            raise AssertionError(f"Expected fresh evidence for the distinct remaining seed: {metrics}")
        resumed = root/"two-rounds-resumed"
        plan[3] = resumed
        subprocess.run(plan+["--resume-checkpoint",output/"training.ckpt"],
                       check=True,capture_output=True,timeout=30)
        resumed_metrics = json.loads((resumed/"metrics.json").read_text())
        if ((resumed/"scene.ply").read_bytes() != (output/"scene.ply").read_bytes() or
            resumed_metrics["spawned_rows"] != metrics["spawned_rows"] or
            resumed_metrics["spawning_evidence"] != audit):
            raise AssertionError("Multi-round spawning changed after checkpoint recovery")


def check_neighbor_motion_score(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-studio-motion-test-") as temporary:
        root = Path(temporary)
        for name, color in (("center", (100,100,100)), ("adjacent", (82,100,100))):
            (root / f"{name}.ppm").write_bytes(b"P6\n16 16\n255\n"+bytes(color)*16*16)
        manifest = root / "dataset.blitzdata"
        lines = ["BLITZ_DATASET 1", "frame_interval .5"]
        for time, image in enumerate(("adjacent", "center", "adjacent")):
            for offset in (0, -.25):
                lines.append(f'view "{image}.ppm" {time/2} 0 16 16 8 8 1 0 0 {offset} 0 1 0 0 0 0 1 0')
        lines.extend(("seed 50 50 2 100 100 100 0 1", "match 2 3 8.5 8.5 6.5 8.5 0.15"))
        manifest.write_text("\n".join(lines)+"\n", encoding="ascii")
        options = ["--steps","16","--cap","100","--resolution-divisor","1","--motion-spawning","1","--adaptive-init","0"]
        nearest = ["--neighbor-motion-score","0"]
        for name, extra, inserted in (("nearest", nearest, 0), ("studio", [], 1)):
            output = root / name
            subprocess.run([executable,"train",manifest,output,*options,*extra,
                            "--write-checkpoint","1","--checkpoint-interval",".000001"],
                           check=True,capture_output=True,timeout=30)
            metrics = json.loads((output/"metrics.json").read_text())
            assert metrics["spawning_motion"] == ("neighbor-frames" if name == "studio" else name) and metrics["spawned_rows"] == inserted, metrics
        checkpoint = root/"studio"/"training.ckpt"
        restored = root/"restored"
        subprocess.run([executable,"train",manifest,restored,*options,"--resume-checkpoint",checkpoint],
                       check=True,capture_output=True,timeout=30)
        assert (restored/"scene.ply").read_bytes() == (root/"studio"/"scene.ply").read_bytes()
        mismatch = subprocess.run([executable,"train",manifest,root/"mismatch",*options,*nearest,"--resume-checkpoint",checkpoint],
                                  capture_output=True,text=True,timeout=30)
        assert mismatch.returncode and "training settings" in mismatch.stderr


def compare_recycled_scenes(reference, candidate):
    # CUDA gradient reductions may move a float center by a few ULPs between identical runs.
    e_meta, expected = parse_ply_scene(reference.read_bytes())
    a_meta, actual = parse_ply_scene(candidate.read_bytes())
    assert e_meta == a_meta
    count = e_meta["element_vertex"]
    row_bytes = struct.calcsize("<3f25e")
    assert len(expected) == len(actual) == count * row_bytes
    for offset in range(0, len(expected), row_bytes):
        a = struct.unpack_from("<3f", expected, offset)
        b = struct.unpack_from("<3f", actual, offset)
        assert all(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9) for x, y in zip(a, b)), (a, b)
        assert expected[offset+12:offset+row_bytes] == actual[offset+12:offset+row_bytes]


def check_population_recycling(executable, device=False):
    with tempfile.TemporaryDirectory(prefix="blitz-studio-growth-") as temporary:
        root = Path(temporary)
        pixels = bytes(channel for y in range(32) for x in range(32) for channel in (7*x, 6*y, 80))
        (root/"view.ppm").write_bytes(b"P6\n32 32\n255\n"+pixels)
        manifest = root/"dataset.blitzdata"
        manifest.write_text('BLITZ_DATASET 1\nview "view.ppm" 0 0 50 50 16 16 1 0 0 0 0 1 0 0 0 0 1 0\n')
        rates = root/"rates.txt"
        rates.write_text("BLITZ_RATES 1 103\n"+"".join(
            f"{group} 1e-9 1e-9\n" for group in ("position", "velocity", "time", "temporal_width",
                                                  "scale", "rotation", "opacity", "color_dc", "color_sh")))
        for dead, cap, inplace, remaining in ((0,42,0,42),(2,40,2,40),(5,40,0,37)):
            initial = root/f"initial-{dead}.blitz"
            contents = bytearray(struct.pack("<8sI",b"BLITZ01\n",40))
            for row in range(40):
                state = [0.] * 25
                state[5:8] = (math.log(.035),math.log(.05),math.log(.04))
                state[8] = 1.
                state[12] = -20. if row >= 40-dead else -1.2
                contents += struct.pack("<3f25e",.05*(row%8-3),.05*(row//8-2),2.,*state)
            initial.write_bytes(contents)
            mode = ["--population-recycling","1","--gpu-split-selection","1" if device else "0"]
            options = ["--steps","103","--cap",str(cap),"--resolution-divisor","1",
                       "--densify-from","100","--densify-until","100","--densify-growth","0.05",
                       "--learning-rates",rates,"--bf16-sh","1","--post-growth-pruning","off"]
            output = root/f"run-{dead}"
            subprocess.run([executable,"train",manifest,output,*options,*mode,"--initial-model",initial],
                           check=True,capture_output=True,timeout=30)
            metrics = json.loads((output/"metrics.json").read_text())
            assert metrics["gpu_split_selection"] == device
            assert (metrics["training_gaussians"],metrics["recycling_growth_recycled"],
                    metrics["recycling_growth_retired"],metrics["recycling_growth_inplace_splits"]) == (
                        remaining,min(dead,2),max(0,dead-2),inplace), metrics
            if dead!=2:
                offloaded = root/f"offloaded-{dead}"
                subprocess.run([executable,"train",manifest,offloaded,*options,*mode,"--initial-model",initial,
                                "--offload-adam","1"],check=True,capture_output=True,timeout=30)
                compare_recycled_scenes(output/"scene.ply", offloaded/"scene.ply")
            if dead==5:
                paused = root/"stopped"
                control = root/"control.txt"
                control.write_text("stop\n")
                subprocess.run([executable,"train",manifest,paused,*options,*mode,"--initial-model",initial,
                                "--control",control,"--write-checkpoint","1"],check=True,capture_output=True,timeout=30)
                resume = ["--resume-checkpoint",paused/"training.ckpt"]
                restored = root/"restored"
                subprocess.run([executable,"train",manifest,restored,*options,*mode,*resume],
                               check=True,capture_output=True,timeout=30)
                compare_recycled_scenes(output/"scene.ply", restored/"scene.ply")
                other = ["--population-recycling","1","--gpu-split-selection","0" if device else "1"]
                invalid = subprocess.run([executable,"train",manifest,root/"mismatch",*options,*other,*resume],
                                         capture_output=True,text=True,timeout=30)
                assert invalid.returncode and "training settings" in invalid.stderr


def check_progressive_sh(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-progressive-sh-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(b"P6\n64 48\n255\n" + bytes((100, 110, 80)) * 64 * 48)
        dataset = root / "dataset.blitzdata"
        dataset.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 55 55 32 24 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 80 40 0 1\n',
            encoding="utf-8",
        )

        def options(steps, renderer):
            return ["--steps", str(steps), "--cap", "10", "--report", "500",
                    "--resolution-divisor", "1", "--renderer", renderer, "--ssim", "0",
                    "--sh-degree", "3", "--post-growth-pruning", "off", "--quantize-sh", "0", "--compress-scene", "0"]

        def check(output, degree):
            metrics = json.loads((output / "metrics.json").read_text())
            assert metrics["training_sh_bits"] == 16
            assert metrics["ramped_sh_schedule"]
            assert metrics["sh_activation_steps"] == [1000, 2000, 3000]
            assert metrics["active_sh_degree"] == degree
            s_meta, s_payload = parse_ply_scene((output / "scene.ply").read_bytes())
            assert s_meta["sh_degree"] == 3 and s_meta["clamped_projection"] == 1
            rows = list(struct.iter_unpack("<3f61e", s_payload))
            assert rows, "Training must retain the fixture Gaussian"
            sh_dc = 16
            active_fields = sh_dc + 3*(degree+1)**2
            assert not any(any(row[active_fields:]) for row in rows)
            if degree:
                previous_fields = sh_dc + 3*degree**2
                assert any(any(row[previous_fields:active_fields]) for row in rows)

        for steps,degree,renderer in ((999,0,"splat"),(1200,1,"splat"),(2200,2,"ray-global")):
            output = root / str(steps)
            subprocess.run([executable,"train",dataset,output,*options(steps,renderer)],
                           check=True,capture_output=True,timeout=30)
            check(output,degree)

        override = root / "explicit-policy"
        subprocess.run([executable,"train",dataset,override,*options(2,"splat"),
                        "--sh-schedule","legacy","--bf16-sh","0"],
                       check=True,capture_output=True,timeout=30)
        metrics = json.loads((override / "metrics.json").read_text())
        assert metrics["sh_activation_steps"] == [1,1,1]
        assert metrics["active_sh_degree"] == 3 and metrics["training_sh_bits"] == 32

        interrupted = root / "interrupted"
        output = root / "resumed"
        args = options(3200,"splat")
        process = subprocess.Popen(
            [executable,"train",dataset,interrupted,*args,"--write-checkpoint","1","--checkpoint-interval",".02"],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,
        )
        try:
            wait_for_line(process,"Checkpoint saved at iteration ",min_iteration=1000)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)
        subprocess.run([executable,"train",dataset,output,*args,
                        "--resume-checkpoint",interrupted / "training.ckpt"],
                       check=True,capture_output=True,timeout=30)
        check(output,3)


if __name__ == "__main__":
    executable = Path(sys.argv[1])
    _EXECUTABLE = executable
    check_recovery(executable, packed=True)
    check_recovery(executable, packed=True, sh_degree=3)
    check_progressive_sh(executable)
    check_recovery(executable, packed=False)
    check_recovery(executable, packed=False, extent_scaled_rates=True)
    check_recovery(executable, packed=False, extent_scaled_rates=True, spectral_ramp=True)
    check_recovery(executable, packed=False, extent_scaled_rates=True, pruning="online")
    check_recovery(executable, packed=False, pruning="sweep")
    check_offloaded_growth(executable)
    check_paged_adam(executable)
    check_exposure_windows(executable)
    check_periodic_retirement(executable)
    check_motion_track_initialization(executable)
    check_subframe_motion(executable)
    check_trajectory_initialization(executable)
    check_multi_view_fusion(executable)
    check_quantized_appearance(executable)
    check_lossless_scenes(executable)
    check_shape_regularization(executable)
    check_observation_clock(executable)
    check_validity_mask(executable)
    check_export_pruning(executable)
    check_screen_densification(executable)
    check_population_recycling(executable)
    check_population_recycling(executable, device=True)
    check_ppisp_recovery(executable)
    check_ppisp_recovery(executable, dropout=True)
    check_bounded_ordering(executable)
    check_temporal_export(executable)
    check_velocity_constraints(executable)
    check_spatial_scene(executable)
    check_spatial_floor(executable)
    check_capture_color(executable)
    check_motion_spawning(executable)
    check_neighbor_motion_score(executable)
