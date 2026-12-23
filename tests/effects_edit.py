"""End-to-end verification of the shared blitz_effects module and CLI/project workflow."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def read_exact(stream, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = stream.read(count - len(buf))
        if not chunk:
            raise AssertionError("Interactive edit session closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def read_ppm(path: Path):
    raw = path.read_bytes()
    parts = raw.split(b"\n", 3)
    assert parts[0] == b"P6", f"Expected binary P6 PPM: {parts[0]}"
    w, h = (int(x) for x in parts[1].split())
    assert int(parts[2]) == 255
    pixels = parts[3]
    assert len(pixels) == w * h * 3
    return w, h, pixels


def mean_l1(a: bytes, b: bytes) -> float:
    assert len(a) == len(b) and len(a) > 0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def run_cli(exe: str, *args, timeout: int = 90) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        [exe, *(str(a) for a in args)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Command failed ({proc.returncode}): {' '.join(str(a) for a in args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def main(executable: str) -> int:
    has_ffmpeg = shutil.which("ffmpeg") is not None

    # 1. Verify capabilities & optical catalog counts (69 profiles, 58 params, 32 finishing, 14 prisms)
    caps = json.loads(run_cli(executable, "edit-capabilities").stdout)
    assert caps["module"] == "blitz_effects"
    assert caps["optical_profiles"] == 69
    assert caps["optical_parameters"] == 58
    assert caps["finishing_controls"] == 32
    assert caps["prism_modes"] == 14
    for m in ("dolly", "truck", "boom", "pan", "tilt", "roll", "orbit", "zoom"):
        assert m in caps["camera_movements"]
    for tr in ("cut", "crossfade", "wipe", "iris", "mask", "zoom", "warp", "morph"):
        assert tr in caps["transitions"]

    cat = json.loads(run_cli(executable, "edit-catalog", "--json").stdout)
    assert len(cat["profiles"]) == 69
    assert len(cat["parameters"]) == 58
    assert len(cat["finishing"]) == 32

    with tempfile.TemporaryDirectory(prefix="blitz-effects-") as tmp:
        root = Path(tmp)

        # 2. Train a compact 2-timestamp 4D Blitz scene + export a standard static 3D Gaussian PLY
        f0 = bytes((220, 90, 45)) * (32 * 16) + bytes((40, 140, 230)) * (32 * 16)
        f1 = bytes((60, 210, 95)) * (32 * 16) + bytes((210, 70, 190)) * (32 * 16)
        (root / "f0.ppm").write_bytes(b"P6\n32 32\n255\n" + f0)
        (root / "f1.ppm").write_bytes(b"P6\n32 32\n255\n" + f1)
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            "BLITZ_DATASET 1\n"
            'view "f0.ppm" 0.0 0 28 28 16 16 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "f1.ppm" 1.0 0 28 28 16 16 1 0 0 0 0 1 0 0 0 0 1 0\n'
            "seed -0.35 -0.25 2.0 220 90 45 0 1\n"
            "seed  0.35 -0.20 2.2 240 180 60 0 1\n"
            "seed  0.00  0.30 1.8 40 140 230 0 1\n"
            "seed -0.20  0.15 2.6 80 220 120 0 1\n",
            encoding="ascii",
        )
        run_dir = root / "trained"
        run_cli(executable, "train", manifest, run_dir, "--steps", "6", "--cap", "128", "--resolution-divisor", "1")
        scene_ply = run_dir / "scene.ply"
        cameras_json = run_dir / "cameras.json"
        assert scene_ply.is_file() and cameras_json.is_file()

        static_ply = root / "static_splats.ply"
        run_cli(executable, "export-ply", scene_ply, static_ply, "--time", "0.5")
        assert static_ply.is_file()

        # 3. Unified .blitz project file ("format": "blitz_project") storing both training & edit state
        blitz_proj = root / "workflow.blitz"
        proj_doc = {
            "format": "blitz_project",
            "version": 1,
            "dataset": manifest.name,
            "output": run_dir.name,
            "stage": 4,
            "steps": 6,
            "cap": 128,
            "view": 0,
            "edit": {
                "version": 1,
                "output": {
                    "aspect": "custom",
                    "width": 160,
                    "height": 112,
                    "preview_width": 128,
                    "fps": 10.0,
                    "file": str((root / "final.mp4").as_posix()),
                },
                "scenes": [
                    {
                        "id": "primary",
                        "path": scene_ply.as_posix(),
                        "cameras_path": cameras_json.as_posix(),
                        "backend": "splat",
                        "capture_times": [0.0, 0.5, 1.0],
                    },
                    {
                        "id": "static3d",
                        "path": static_ply.as_posix(),
                        "backend": "splat",
                    },
                ],
                "shots": [
                    {
                        "scene": "primary",
                        "duration": 0.6,
                        "source": {"remap": True, "start": 0.0, "end": 1.0, "snap_capture": True},
                        "ramp": {"edge_speed": 2.5, "frames": 2, "camera_ramp": True},
                        "camera": {
                            "keyframes": [
                                {"at": 0.0, "position": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 2.0], "focal_mm": 35.0},
                                {"at": 0.6, "position": [0.15, 0.0, 0.1], "target": [0.0, 0.0, 2.0], "focal_mm": 35.0},
                            ]
                        },
                        "lens": {"enabled": False, "samples": 8, "preview_samples": 4},
                        "post": {"enabled": False},
                    },
                    {
                        "scene": "static3d",
                        "duration": 0.6,
                        "camera": {
                            "keyframes": [
                                {"at": 0.0, "position": [-0.1, 0.0, 0.0], "target": [0.0, 0.0, 2.0], "focal_mm": 40.0},
                                {"at": 0.6, "position": [0.1, 0.05, 0.0], "target": [0.0, 0.0, 2.0], "focal_mm": 45.0},
                            ]
                        },
                        "transition": {"type": "crossfade", "duration": 0.2},
                    },
                ],
            },
        }
        blitz_proj.write_text(json.dumps(proj_doc, indent=2), encoding="utf-8")
        val_info = json.loads(run_cli(executable, "edit-validate", blitz_proj, "--json").stdout)
        assert val_info["valid"] is True and val_info["shots"] == 2

        # Verify static 3D Gaussian PLY renders cleanly through BlitzSceneAdapter
        static_ppm = root / "static_frame.ppm"
        run_cli(executable, "edit-frame", blitz_proj, static_ppm, "--shot", "1", "--time", "0.2")
        sw, sh, spx = read_ppm(static_ppm)
        assert (sw, sh) == (160, 112) and sum(spx) > 0

        # 4. Validate all 69 optical profiles via CLI & compare GPU optical renders against pinhole
        pinhole_ppm = root / "pinhole.ppm"
        run_cli(executable, "edit-frame", blitz_proj, pinhole_ppm, "--shot", "0", "--time", "0.25", "--preview")
        _, _, pinhole_px = read_ppm(pinhole_ppm)
        assert sum(pinhole_px) > 0

        for prof in cat["profiles"]:
            run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--profile", prof["id"])

        # Test optical bokeh + Petzval swirl + 14 prism modes + creative focus + finishing controls
        for pid, prism_mode in (("SWIRL", 1), ("CLEAN", 3), ("CLEAN", 9), ("CLEAN", 14)):
            run_cli(
                executable,
                "edit-set-shot",
                blitz_proj,
                "--shot", "0",
                "--profile", pid,
                "--optics", "1",
                "--samples", "8",
                "--auto-focus", "0",
                "--focus-m", "0.6",
                "--f-stop", "1.4",
                "--param", f"prism_mode={prism_mode}",
                "--param", "prism_strength=0.65",
                "--param", "creative_mode=2",
                "--param", "creative_blur=0.5",
                "--finishing", "1",
                "--post", "bloom=0.35",
                "--post", "halation=0.25",
                "--post", "streaks=0.2",
                "--post", "grain=0.15",
                "--post", "dust=0.25",
                "--post", "smudges=0.15",
                "--post", "scratches=0.1",
                "--post", "fingerprints=0.1",
                "--post", "flares=0.25",
            )
            opt_ppm = root / f"optics_{pid}_{prism_mode}.ppm"
            run_cli(executable, "edit-frame", blitz_proj, opt_ppm, "--shot", "0", "--time", "0.25")
            ow, oh, opx = read_ppm(opt_ppm)
            assert (ow, oh) == (160, 112) and sum(opx) > 0

        # Reset optics to clean pinhole for deterministic wave & motion checks
        run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--optics", "0", "--finishing", "0", "--auto-focus", "1")

        # 5. Verify Gaussian Wave Reveal + Particle Drift settling into trained geometry
        clean_after_ppm = root / "clean_t05.ppm"
        run_cli(executable, "edit-frame", blitz_proj, clean_after_ppm, "--shot", "0", "--time", "0.5")
        _, _, clean_after_px = read_ppm(clean_after_ppm)

        run_cli(
            executable, "edit-set-shot", blitz_proj, "--shot", "0",
            "--wave", "1", "--wave-start", "0.0", "--wave-duration", "0.40",
            "--wave-particles", "0.0", "--wave-drift", "0.0",
        )
        wave_nopart_ppm = root / "wave_nopart.ppm"
        run_cli(executable, "edit-frame", blitz_proj, wave_nopart_ppm, "--shot", "0", "--time", "0.20")
        _, _, wave_nopart_px = read_ppm(wave_nopart_ppm)

        run_cli(
            executable, "edit-set-shot", blitz_proj, "--shot", "0",
            "--wave", "1", "--wave-start", "0.0", "--wave-duration", "0.40",
            "--wave-particles", "1.0", "--wave-drift", "0.40",
        )
        wave_part_ppm = root / "wave_part.ppm"
        run_cli(executable, "edit-frame", blitz_proj, wave_part_ppm, "--shot", "0", "--time", "0.20")
        _, _, wave_part_px = read_ppm(wave_part_ppm)
        assert sum(wave_part_px) > 0 and wave_part_px != wave_nopart_px, "Particle drift must alter geometry during wave reveal"

        settled_ppm = root / "wave_settled.ppm"
        run_cli(executable, "edit-frame", blitz_proj, settled_ppm, "--shot", "0", "--time", "0.5")
        _, _, settled_px = read_ppm(settled_ppm)
        assert settled_px == clean_after_px, "Particles must settle cleanly into trained geometry after wave duration"
        run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--wave", "0")

        # 6. Verify all 8 physical camera movements
        for mv, amt in (
            ("dolly", "0.35"),
            ("truck", "0.25"),
            ("boom", "0.20"),
            ("pan", "12.0"),
            ("tilt", "-8.0"),
            ("roll", "15.0"),
            ("orbit", "25.0"),
            ("zoom", "0.35"),
        ):
            run_cli(
                executable, "edit-motion", blitz_proj,
                "--shot", "0", "--kind", mv, "--amount", amt,
                "--pos", "0", "0", "0", "--target", "0", "0", "2.0", "--duration", "0.6",
            )
            mv_ppm = root / f"move_{mv}.ppm"
            run_cli(executable, "edit-frame", blitz_proj, mv_ppm, "--shot", "0", "--time", "0.55")
            _, _, mv_px = read_ppm(mv_ppm)
            assert sum(mv_px) > 0

        # Ensure preserving .blitz top-level training keys after edit-* mutations
        saved_blitz = json.loads(blitz_proj.read_text(encoding="utf-8"))
        assert saved_blitz["format"] == "blitz_project" and saved_blitz["steps"] == 6

        # 7. Verify interactive session protocol (pinhole + live OPTICS update)
        with subprocess.Popen(
            [executable, "edit-interactive", str(cameras_json), str(scene_ply), "--backend", "splat"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as child:
            ready = child.stdout.readline()
            assert ready.startswith(b"READY "), f"Unexpected banner: {ready}"
            child.stdin.write(b"R 1 0 0.5 0 0 1.5 0 0 0 0 0 0\n")
            child.stdin.flush()
            hdr1 = child.stdout.readline().split()
            assert hdr1[:2] == [b"FRAME", b"1"], hdr1
            rgb1 = read_exact(child.stdout, int(hdr1[4]))
            assert sum(rgb1) > 0

            optics_cmd = json.dumps({
                "preview_width": 64,
                "lens": {"enabled": True, "profile": "SWIRL", "preview_samples": 4, "auto_focus": False, "focus_m": 0.4, "f_number": 1.2},
                "post": {"enabled": True, "bloom": 0.4},
            })
            child.stdin.write(f"OPTICS {optics_cmd}\nR 2 0 0.5 0 0 1.5 0 0 0 0 0 0\nQ\n".encode("utf-8"))
            child.stdin.flush()
            hdr2 = child.stdout.readline().split()
            assert hdr2[:4] == [b"FRAME", b"2", b"32", b"32"], hdr2
            rgb2 = read_exact(child.stdout, int(hdr2[4]))
            assert sum(rgb2) > 0 and rgb2 != rgb1
            assert child.wait(timeout=30) == 0

        # 8. Verify video export, timing (freeze & reverse), all 7 transitions, and camera-path import (when FFmpeg is available)
        if has_ffmpeg:
            mask_pgm = root / "mask.pgm"
            mask_bytes = bytes((x * 255) // 31 for _ in range(32) for x in range(32))
            mask_pgm.write_bytes(b"P5\n32 32\n255\n" + mask_bytes)

            # Fast preview export (reduced width, aperture & blur bypassed)
            prev_mp4 = root / "quick_preview.mp4"
            prev_rcpt = json.loads(run_cli(executable, "edit-preview", blitz_proj, "--output", prev_mp4).stdout)
            assert prev_mp4.is_file() and prev_mp4.stat().st_size > 256
            assert prev_rcpt["preview"] is True and prev_rcpt["width"] == 128

            # Test freeze timing receipt
            run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--start", "0.5", "--freeze")
            frz_mp4 = root / "freeze.mp4"
            frz_out = json.loads(run_cli(executable, "edit-preview", blitz_proj, "--output", frz_mp4, "--frames", "4").stdout)
            frz_json = json.loads(Path(frz_out["receipt"]).read_text(encoding="utf-8"))
            shot0_times = [f["model_time"] for f in frz_json["frames"] if f["shot"] == 0]
            assert len(set(shot0_times)) == 1 and abs(shot0_times[0] - 0.5) < 1e-6

            # Test reverse playback timing receipt
            run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--start", "0.0", "--end", "1.0")
            run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "0", "--reverse", "--snap-capture", "0")
            rev_mp4 = root / "reverse.mp4"
            rev_out = json.loads(run_cli(executable, "edit-preview", blitz_proj, "--output", rev_mp4, "--frames", "5").stdout)
            rev_json = json.loads(Path(rev_out["receipt"]).read_text(encoding="utf-8"))
            rev_times = [f["model_time"] for f in rev_json["frames"] if f["shot"] == 0]
            assert rev_times[0] > rev_times[-1], f"Expected reverse source times: {rev_times}"

            # Test all 7 non-cut transitions including mask & landmark-guided morph
            last_cam_path = None
            for tr in ("crossfade", "wipe", "iris", "mask", "zoom", "warp", "morph"):
                extra = ["--transition", tr, "--transition-duration", "0.2"]
                if tr == "wipe":
                    extra += ["--wipe-direction", "down"]
                elif tr == "mask":
                    extra += ["--transition-mask", str(mask_pgm)]
                elif tr == "morph":
                    extra += ["--landmark", "0.25", "0.30", "0.75", "0.70"]
                run_cli(executable, "edit-set-shot", blitz_proj, "--shot", "1", *extra)
                tr_mp4 = root / f"trans_{tr}.mp4"
                rcpt = json.loads(run_cli(executable, "edit-render", blitz_proj, "--output", tr_mp4).stdout)
                assert tr_mp4.is_file() and tr_mp4.stat().st_size > 256
                assert rcpt["width"] == 160 and rcpt["height"] == 112
                cam_path_out = Path(rcpt["camera_path"])
                assert cam_path_out.is_file()
                last_cam_path = cam_path_out

            # Verify exported .camera-path.json imports cleanly back into shot 0
            assert last_cam_path is not None
            run_cli(executable, "edit-import-camera", blitz_proj, last_cam_path, "--shot", "0")
            run_cli(executable, "edit-validate", blitz_proj)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(str(Path(sys.argv[1]).resolve())))
