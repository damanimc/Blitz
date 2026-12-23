"""Check resized capture frames and calibrated coordinates using temporary media."""

import json
import array
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def check_lens_capture(executable, ffmpeg, root):
    staged = root / "rectified"
    staged.mkdir()
    photos = staged / "images"
    photos.mkdir()
    original = root / "original"
    original.mkdir()
    cameras = ("1 PINHOLE 66 50 50 55 33 25\n"
               "2 PINHOLE 80 60 60 65 40 30\n")
    (staged / "cameras.txt").write_text(cameras)
    (original / "cameras.txt").write_text("1 SIMPLE_RADIAL 66 50 50 33 25 0.3\n" + cameras.splitlines(True)[1])
    images = ("2 1 0 0 0 -0.2 0 0 2 camera_001.png\n\n"
              "1 1 0 0 0 0 0 0 1 camera_000.png\n\n")
    (staged / "images.txt").write_text(images)
    (original / "images.txt").write_text(images)
    (staged / "points3D.txt").write_text("1 0 0 2 200 80 40 0\n")

    def run(*args):
        subprocess.run(args, check=True, timeout=30)

    for index, name in enumerate(("a", "b")):
        run(ffmpeg, "-v", "error", "-i", root / f"{name}.mp4", "-frames:v", "1",
            photos / f"camera_{index:03d}.png")
    calibrated = root / "calibrated.json"
    capture = root / "lenses.json"
    prepared = root / "warped.json"
    run(executable, "import-colmap", staged, calibrated)
    run(executable, "capture-from-colmap", calibrated, staged / "images.txt", capture,
        "--source-model", original, root / "a.mp4", root / "b.mp4")
    cap_doc = json.loads(capture.read_text(encoding="utf-8"))
    assert cap_doc["format"] == "capture" and cap_doc["version"] == 2
    run(executable, "prepare", capture, prepared, "--fps", "10", "--frame-format", "png")
    prep_doc = json.loads(prepared.read_text(encoding="utf-8"))
    views = prep_doc["views"]
    masks = [(str(i), v["mask"]) for i, v in enumerate(views) if v.get("mask")]
    assert [row[0] for row in masks] == ["0", "1"] and masks[0][1] == masks[1][1]
    assert [float(x) for x in views[0]["intrinsics"]] == [50, 55, 33, 25]
    assert [float(x) for x in views[2]["intrinsics"]] == [60, 65, 40, 30]

    def decode(path, mode):
        return subprocess.check_output(
            [ffmpeg, "-v", "error", "-i", path, "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", mode, "pipe:1"], timeout=30)

    source = decode(root / "a.mp4", "rgb24")
    warped = decode(root / views[0]["image"], "rgb24")
    validity = decode(root / masks[0][1], "gray")
    assert len(source) == len(warped) == 66 * 50 * 3 and len(validity) == 66 * 50
    assert any(validity) and not all(validity)
    assert decode(root / views[2]["image"], "rgb24") == decode(root / "b.mp4", "rgb24")
    for y in range(50):
        for x in range(66):
            ax, ay = (x + .5 - 33) / 50, (y + .5 - 25) / 55
            scale = 1 + .3 * (ax * ax + ay * ay)
            u, v = 50 * ax * scale + 32.5, 50 * ay * scale + 24.5
            i = y * 66 + x
            valid = -1e-7 <= u <= 65+1e-7 and -1e-7 <= v <= 49+1e-7
            assert validity[i] == (255 if valid else 0), (x, y, u, v, validity[i])
            if not valid:
                assert warped[3*i:3*i+3] == bytes(3)
                continue
            u, v = min(max(0., u), 65.), min(max(0., v), 49.)
            ix, iy = min(int(u), 64), min(int(v), 48)
            fx, fy = u - ix, v - iy
            for c in range(3):
                p = 3 * (iy * 66 + ix) + c
                a = source[p] * (1 - fx) + source[p + 3] * fx
                b = source[p + 198] * (1 - fx) + source[p + 201] * fx
                assert abs(warped[3*i+c] - round(a * (1 - fy) + b * fy)) <= 1

    scaled = root / "warped-scaled.json"
    run(executable, "prepare", capture, scaled, "--fps", "10", "--resolution-divisor", "2", "--frame-format", "ppm")
    scaled_views = json.loads(scaled.read_text(encoding="utf-8"))["views"]
    assert [float(x) for x in scaled_views[0]["intrinsics"]] == [25, 27.5, 16.5, 12.5]
    assert (root / scaled_views[0]["image"]).read_bytes().startswith(b"P6\n33 25\n255\n")
    jpeg = root / "jpeg.json"
    run(executable, "prepare", capture, jpeg, "--fps", "10")
    jpeg_doc = json.loads(jpeg.read_text(encoding="utf-8"))
    jpeg_views = jpeg_doc["views"]
    for index, size in ((0, 66*50*3), (2, 80*60*3)):
        frame = root / jpeg_views[index]["image"]
        assert frame.suffix == ".jpg" and frame.read_bytes().startswith(b"\xff\xd8")
        assert len(decode(frame,"rgb24")) == size
        for key in ("time", "held_out", "intrinsics", "world_to_camera"):
            assert jpeg_views[index][key] == views[index][key]
    jpeg_mask = next(v["mask"] for v in jpeg_views if v.get("mask"))
    assert (root/jpeg_mask).read_bytes() == (root/masks[0][1]).read_bytes()
    run(executable, "train", jpeg, root / "warped-run", "--steps", "2", "--cap", "100")
    assert json.loads((root/"warped-run/metrics.json").read_text())["post_growth_pruning"] == "online"

    # A failed camera must leave no manifest or frames, even if another decoder started.
    invalid = root / "invalid-lenses.json"
    bad_cap = json.loads(capture.read_text(encoding="utf-8"))
    bad_cap["videos"][1]["source_lens"]["cx"] = 10000
    invalid.write_text(json.dumps(bad_cap), encoding="utf-8")
    assert invalid.read_bytes() != capture.read_bytes()
    failed = root / "failed.json"
    result = subprocess.run([executable, "prepare", invalid, failed, "--fps", "10"],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode and "No valid source pixels" in result.stderr
    assert not failed.exists() and not failed.with_suffix(".frames").exists()


def check_capture_clock(executable, ffmpeg, root):
    support = subprocess.check_output([ffmpeg,"-hide_banner","-h","full"],stderr=subprocess.STDOUT,timeout=30)
    if b"-stats_enc_pre_fmt" not in support:
        return
    movie = root / "clock.mp4"
    subprocess.run([ffmpeg,"-v","error","-nostdin","-f","lavfi","-i","testsrc2=size=32x24:rate=10",
                    "-t","0.5","-c:v","mpeg4",movie],check=True,timeout=30)
    for version,image_format in ((1,"ppm"),(1,"jpeg"),(2,"png")):
        capture = root / f"clock{version}-{image_format}.blitzcapture"
        lens = "" if version == 1 else " 32 24 32 24 25 25 16 12 0 .3 0 0 0 0 0 0 0"
        capture.write_text(
            f'BLITZ_CAPTURE {version}\n'
            f'video "clock.mp4" 25 25 16 12 1 0 0 0 0 1 0 0 0 0 1 0{lens}\n'
            f'video "clock.mp4" 60 60 16 12 1 0 0 -0.2 0 1 0 0 0 0 1 0{lens}\n'
            'seed 0 0 2 200 80 40 0 1\n'
            'match 0 4 16 12 12 12 1\n',encoding="utf-8")
        output = root / f"clock{version}-{image_format}.json"
        subprocess.run([executable,"prepare",capture,output,"--sync","manual","--offsets","0,.027",
                        "--start",".05","--end",".45","--fps","10","--capture-clock","1",
                        "--frame-format",image_format],check=True,timeout=30)
        doc = json.loads(output.read_text(encoding="utf-8"))
        assert doc["capture_fps"] == 10
        frame_interval = float(doc["frame_interval"])
        times = [float(v["time"]) for v in doc["views"]]
        assert len(times) == 8
        assert all(math.isclose((times[i+4]-times[i])/(10*frame_interval),.027,abs_tol=1e-8)
                   for i in range(4)),times
        assert not list(output.with_suffix(".frames").glob("exposures-*.txt"))
        subprocess.run([executable,"export-seeds",output],check=True,timeout=30,capture_output=True)


def check_prepared_audio(executable, ffmpeg, ffprobe, root):
    first = root / "audible.mp4"
    second = root / "silent.mp4"
    subprocess.run([ffmpeg,"-v","error","-nostdin","-f","lavfi","-i",
                    "testsrc2=size=64x48:rate=10:duration=3","-f","lavfi","-i",
                    "sine=frequency=440:duration=2","-filter_complex",
                    "[1:a]adelay=1000[a]","-map","0:v:0","-map","[a]","-t","3",
                    "-c:v","mpeg4","-c:a","aac",first],check=True,timeout=30)
    subprocess.run([ffmpeg,"-v","error","-nostdin","-f","lavfi","-i",
                    "testsrc2=size=64x48:rate=10:duration=3","-an","-c:v","mpeg4",
                    second],check=True,timeout=30)
    capture = root / "audio.blitzcapture"
    capture.write_text('BLITZ_CAPTURE 1\n'
                       'video "audible.mp4" 50 50 32 24 1 0 0 0 0 1 0 0 0 0 1 0\n'
                       'video "silent.mp4" 50 50 32 24 1 0 0 -.2 0 1 0 0 0 0 1 0\n'
                       'seed 0 0 2 160 140 120 0 1\n', encoding="ascii")
    output = root / "audio.json"
    subprocess.run([executable,"prepare",capture,output,"--sync","aligned",
                    "--start","0.5","--end","2.5","--fps","10"],check=True,timeout=30)
    sidecar = root / "audio.frames" / "source_audio.m4a"
    assert sidecar.is_file()
    assert json.loads(output.read_text(encoding="utf-8"))["source_audio"] == "audio.frames/source_audio.m4a"
    duration = float(subprocess.check_output([ffprobe,"-v","error","-show_entries",
                                             "format=duration","-of","default=nw=1:nk=1",sidecar],timeout=30))
    assert abs(duration-2) < .08, duration
    def level(at):
        pcm = subprocess.check_output([ffmpeg,"-v","error","-ss",str(at),"-i",sidecar,
                                       "-t","0.2","-ac","1","-ar","8000","-f","s16le","-"],timeout=30)
        samples = array.array("h",pcm)
        return sum(abs(value) for value in samples)/max(1,len(samples))
    assert level(.2) < 30 and level(1.0) > 100


def main():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        print("FFmpeg and ffprobe are required for this test.")
        return 77
    executable = Path(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="blitz-prepare-test-") as temporary:
        root = Path(temporary)
        for name, size in (("a", "66x50"), ("b", "80x60")):
            subprocess.run(
                [ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                 f"testsrc2=size={size}:rate=10", "-t", "0.2", "-c:v", "mpeg4",
                 root / f"{name}.mp4"],
                check=True, timeout=30,
            )
        check_lens_capture(executable, ffmpeg, root)
        check_capture_clock(executable,ffmpeg,root)
        check_prepared_audio(executable,ffmpeg,shutil.which("ffprobe"),root)
        capture = root / "capture.blitzcapture"
        capture.write_text(
            'BLITZ_CAPTURE 1\n'
            'video "a.mp4" 50 55 33 25 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'video "b.mp4" 60 65 40 30 1 0 0 -0.2 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 80 40 0 1\n'
            'match 0 2 33 25 34 30 1\n',
            encoding="utf-8",
        )
        output = root / "scaled.json"
        subprocess.run(
            [executable, "prepare", capture, output, "--fps", "10",
             "--resolution-divisor", "4", "--frame-format", "ppm"],
            check=True, timeout=30,
        )
        scaled_doc = json.loads(output.read_text(encoding="utf-8"))
        assert scaled_doc["frame_interval"] == 1
        sviews = scaled_doc["views"]
        first_intr, second_intr = sviews[0]["intrinsics"], sviews[2]["intrinsics"]
        match = scaled_doc["records"][-1].split()
        expected = (
            (first_intr, 0, 50 * 16 / 66), (first_intr, 1, 55 * 12 / 50),
            (first_intr, 2, 8), (first_intr, 3, 6), (second_intr, 0, 15),
            (second_intr, 1, 16.25), (second_intr, 2, 10), (second_intr, 3, 7.5),
            (match, 3, 8), (match, 4, 6), (match, 5, 8.5), (match, 6, 7.5),
        )
        for row, index, value in expected:
            if not math.isclose(float(row[index]), value, rel_tol=1e-6):
                raise AssertionError(f"Incorrect scaled coordinate in {row}")
        frame = root / "scaled.frames" / "camera0_000000.ppm"
        if not frame.read_bytes().startswith(b"P6\n16 12\n255\n"):
            raise AssertionError("Unexpected prepared frame dimensions")
        compressed = root / "compressed.blitzdata"
        subprocess.run(
            [executable, "prepare", capture, compressed, "--fps", "10",
             "--resolution-divisor", "4", "--frame-format", "png"],
            check=True, timeout=30,
        )
        png = root / "compressed.frames" / "camera0_000000.png"
        if not png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            raise AssertionError("Expected a PNG frame")
        control = root / "stop.txt"
        control.write_text("stop\n", encoding="utf-8")
        subprocess.run(
            [executable, "train", output, root / "stopped", "--steps", "2",
             "--cap", "100", "--control", control, "--write-checkpoint", "1"],
            check=True, timeout=30,
        )
        subprocess.run(
            [executable, "train", compressed, root / "trained", "--steps", "2",
             "--cap", "100", "--resume-checkpoint",
             root / "stopped" / "training.ckpt"],
            check=True, timeout=30,
        )
        broken = root / "broken.png"
        broken.write_bytes(b"not a PNG")
        broken_dataset = root / "broken.blitzdata"
        broken_dataset.write_text(
            'BLITZ_DATASET 1\n'
            'view "broken.png" 0 0 50 55 8 6 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 80 40 0 1\n',
            encoding="utf-8",
        )
        result = subprocess.run(
            [executable, "train", broken_dataset, root / "broken-run", "--steps", "1"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            raise AssertionError("Invalid PNG frame was accepted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
