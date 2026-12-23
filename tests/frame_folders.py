"""Check camera-folder import and lossless, naturally ordered frame conversion."""

import json
from pathlib import Path
import shutil
import shlex
import struct
import subprocess
import sys
import tempfile
import zlib


def png(width, height, color):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\0" + bytes(color) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main():
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        print("FFmpeg and ffprobe are required for this test.")
        return 77
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="blitz-frame-folders-") as temp:
        root = Path(temp)
        source = root / "c\u00e1mara's frames"
        source.mkdir()
        colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
        for camera in ("camera2", "camera10"):
            folder = source / camera
            folder.mkdir()
            for name, color in zip(("frame1.png", "frame2.PNG", "frame10.png"), colors):
                (folder / name).write_bytes(png(8, 6, color))
        selected = []
        for parent, color in (("left", (255, 0, 0)), ("right", (0, 0, 255))):
            folder = root / parent / "images"
            folder.mkdir(parents=True)
            for index in (1, 2):
                (folder / f"frame{index}.png").write_bytes(png(8, 6, color))
            selected.append(folder)
        chosen_inventory = root / "selected-inventory.txt"
        chosen_args = ["--folder", selected[0], "--folder", selected[1]]
        subprocess.run([exe, "inspect-camera-folders", chosen_inventory, *chosen_args], check=True, timeout=30)
        chosen_rows = chosen_inventory.read_text(encoding="utf-8").splitlines()
        assert chosen_rows[0] == "BLITZ_FRAME_SCAN_3 2 1 2"
        assert [shlex.split(row)[0].replace("\\", "/") for row in chosen_rows[1:]] == ["left/images", "right/images"]
        selected_output = root / "selected-output"
        subprocess.run([exe, "import-camera-folders", selected_output, "--fps", "5", *chosen_args], check=True, timeout=60)
        videos = sorted(selected_output.glob("*.avi"))
        assert len(videos) == 2
        for video, color in zip(videos, ((255, 0, 0), (0, 0, 255))):
            decoded = subprocess.check_output([ffmpeg, "-v", "error", "-i", video, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
            assert decoded == bytes(color) * 48 * 2
        duplicate = root / "duplicate-output"
        refused = subprocess.run([exe, "import-camera-folders", duplicate, "--fps", "5", "--folder", selected[0], "--folder", selected[0]], capture_output=True, timeout=30)
        assert refused.returncode != 0 and not duplicate.exists()
        inventory = root / "inventory.txt"
        subprocess.run([exe, "inspect-frame-folders", source, inventory], check=True, timeout=30)
        rows = inventory.read_text(encoding="utf-8").splitlines()
        assert rows[0] == "BLITZ_FRAME_SCAN_3 2 1 2"
        assert [shlex.split(row) for row in rows[1:]] == [
            ["camera2", "3", "frame1.png", "frame10.png", "1", "1", "0"],
            ["camera10", "3", "frame1.png", "frame10.png", "1", "1", "0"],
        ]
        different = source / "camera10" / "frame10.png"
        changed = different.with_name("frame11.png")
        different.rename(changed)
        subprocess.run([exe, "inspect-frame-folders", source, inventory], check=True, timeout=30)
        assert shlex.split(inventory.read_text(encoding="utf-8").splitlines()[2])[-1] == "1"
        changed.rename(different)
        empty = source / "camera3"
        empty.mkdir()
        subprocess.run([exe, "inspect-frame-folders", source, inventory], check=True, timeout=30)
        empty_rows = inventory.read_text(encoding="utf-8").splitlines()
        assert shlex.split(empty_rows[2]) == ["camera3", "0", "", "", "0", "0", "0"]
        refused = subprocess.run([exe, "import-frame-folders", source, root / "empty-output", "--fps", "5"],
                                 capture_output=True, timeout=30)
        assert refused.returncode != 0 and not (root / "empty-output").exists()
        empty.rmdir()
        shared = root / "shared"
        shared.mkdir()
        for name, indices in (("cam1", (1, 2, 4, 5, 6)), ("cam2", (2, 3, 5, 6, 7))):
            folder = shared / name
            folder.mkdir()
            for index in indices:
                (folder / f"frame{index}.png").write_bytes(png(8, 6, (index * 20, 0, 0)))
        subprocess.run([exe, "inspect-frame-folders", shared, inventory], check=True, timeout=30)
        assert inventory.read_text(encoding="utf-8").splitlines()[0] == "BLITZ_FRAME_SCAN_3 2 5 2"
        shared_output = root / "shared-output"
        shared_args = [exe, "import-frame-folders", shared, shared_output, "--fps", "5",
                       "--number-start", "5", "--number-count", "2"]
        subprocess.run(shared_args, check=True, timeout=60)
        for video in sorted(shared_output.glob("*.avi")):
            decoded = subprocess.check_output([ffmpeg, "-v", "error", "-i", video, "-fps_mode",
                                               "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
            assert decoded == bytes((100, 0, 0)) * 48 + bytes((120, 0, 0)) * 48
        assert len(list((shared / "cam1").glob("*.png"))) == 5
        stale = shared / "cam2" / "frame5.png"
        saved = stale.read_bytes()
        stale.unlink()
        rejected = subprocess.run([exe, "import-frame-folders", shared, root / "stale-output", "--fps", "5",
                                   "--number-start", "5", "--number-count", "2"], capture_output=True, timeout=30)
        assert rejected.returncode != 0 and not (root / "stale-output").exists()
        stale.write_bytes(saved)
        edge = root / "number-edge-cases"
        edge.mkdir()
        for name in ("cam1", "cam2"):
            folder = edge / name
            folder.mkdir()
            for number in (1, 2, 4, 5):
                (folder / f"frame{number}.png").write_bytes(b"fixture")
        subprocess.run([exe, "inspect-frame-folders", edge, inventory], check=True, timeout=30)
        assert inventory.read_text(encoding="utf-8").splitlines()[0] == "BLITZ_FRAME_SCAN_3 2 1 2"
        (edge / "cam1" / "duplicate2.jpg").write_bytes(b"fixture")
        subprocess.run([exe, "inspect-frame-folders", edge, inventory], check=True, timeout=30)
        assert inventory.read_text(encoding="utf-8").splitlines()[0] == "BLITZ_FRAME_SCAN_3 2 0 0"
        (edge / "cam1" / "duplicate2.jpg").unlink()
        for folder in edge.iterdir():
            for frame in folder.iterdir():
                frame.unlink()
            for number in (18446744073709551614, 18446744073709551615):
                (folder / f"frame{number}.png").write_bytes(b"fixture")
        subprocess.run([exe, "inspect-frame-folders", edge, inventory], check=True, timeout=30)
        assert inventory.read_text(encoding="utf-8").splitlines()[0] == \
            "BLITZ_FRAME_SCAN_3 2 18446744073709551614 2"
        output = root / "project.camera-videos"
        subprocess.run([exe, "import-frame-folders", source, output, "--fps", "29.97"],
                       check=True, timeout=60)
        videos = sorted(output.glob("*.avi"))
        assert [p.name for p in videos] == ["camera_000_camera2.avi", "camera_001_camera10.avi"]
        expected = b"".join(bytes(color) * (8 * 6) for color in colors)
        for video in videos:
            decoded = subprocess.check_output([ffmpeg, "-v", "error", "-i", video, "-fps_mode",
                                               "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
            assert decoded == expected
            count = subprocess.check_output([ffprobe, "-v", "error", "-select_streams", "v:0",
                                             "-count_frames", "-show_entries", "stream=nb_read_frames",
                                             "-of", "csv=p=0", video], text=True, timeout=30).strip()
            assert count == "3"
        assert not list(output.glob("*.ffconcat"))
        calibration = root / "capture.blitzcapture"
        camera_line = ' 7 7 4 3 1 0 0 0 0 1 0 0 0 0 1 0\n'
        calibration.write_text('BLITZ_CAPTURE 1\n' + ''.join(
            f'video "{video.as_posix()}"' + camera_line for video in videos) +
            'seed 0 0 2 255 100 50 0 1\n', encoding="utf-8")
        prepared = root / "prepared.json"
        subprocess.run([exe, "prepare", calibration, prepared, "--frame-format", "png"],
                       check=True, timeout=60)
        assert len(json.loads(prepared.read_text(encoding="utf-8"))["views"]) == 6
        mixed = source / "camera2"
        subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", mixed / "frame2.PNG",
                        "-frames:v", "1", mixed / "frame2.jpg"], check=True, timeout=30)
        (mixed / "frame2.PNG").unlink()
        mixed_output = root / "mixed-output"
        subprocess.run([exe, "import-frame-folders", source, mixed_output, "--fps", "5"],
                       check=True, timeout=60)
        decoded = subprocess.check_output([ffmpeg, "-v", "error", "-i", mixed_output / "camera_000_camera2.avi",
                                           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], timeout=30)
        assert len(decoded) == 8 * 6 * 3 * 3
        assert decoded[:3] == bytes(colors[0]) and decoded[-3:] == bytes(colors[2])
        assert decoded[8 * 6 * 3 + 1] > 240
        marker = output / "keep.txt"
        marker.write_text("keep")
        duplicate = subprocess.run([exe, "import-frame-folders", source, output, "--fps", "30"],
                                   capture_output=True, timeout=30)
        assert duplicate.returncode != 0 and marker.read_text() == "keep"
        (source / "camera2" / "frame2.jpg").unlink()
        (source / "camera2" / "frame2.PNG").write_bytes(png(9, 6, colors[1]))
        invalid = root / "invalid"
        failure = subprocess.run([exe, "import-frame-folders", source, invalid, "--fps", "30"],
                                 capture_output=True, timeout=30)
        assert failure.returncode != 0 and not invalid.exists()
        cancel_root = root / "cancel-source"
        cancel_root.mkdir()
        frame_bytes = png(512, 512, (20, 40, 60))
        for camera in ("camera1", "camera2"):
            folder = cancel_root / camera
            folder.mkdir()
            for index in range(300):
                (folder / f"frame{index:04}.png").write_bytes(frame_bytes)
        control = root / "cancel-control.txt"
        control.write_text("")
        cancelled_output = root / "cancelled-output"
        process = subprocess.Popen([exe, "import-frame-folders", cancel_root, cancelled_output,
                                    "--fps", "30", "--control", control],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            line = process.stdout.readline()
            assert "Importing camera 1" in line, line
            control.write_text("stop\n")
            stdout, stderr = process.communicate(timeout=30)
            assert process.returncode != 0 and "Frame import cancelled" in stderr
            assert not cancelled_output.exists()
            assert (cancel_root / "camera1" / "frame0000.png").read_bytes() == frame_bytes
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        (source / "camera2" / "frame2.PNG").write_bytes(b"corrupt")
        failure = subprocess.run([exe, "import-frame-folders", source, invalid, "--fps", "30"],
                                 capture_output=True, timeout=30)
        assert failure.returncode != 0 and not invalid.exists()
    print("Camera folders imported losslessly in natural order; invalid input and existing outputs were preserved.")


if __name__ == "__main__":
    main()
