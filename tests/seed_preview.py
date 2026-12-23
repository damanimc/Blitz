"""Verify sparse point projection through the CLI without leaving fixtures behind."""

from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="blitz-seed-preview-") as temp:
        root = Path(temp)
        (root / "frame.ppm").write_bytes(b"P6\n8 6\n255\n" + bytes([30, 60, 90]) * (8 * 6))
        dataset = root / "scene.blitzdata"
        dataset.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 7 7 4 3 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "frame.ppm" 0 0 7 7 4 3 1 0 0 0.57142857 0 1 0 0 0 0 1 0\n'
            'seed 0 0 4 0 0 255 0 1\n'
            'seed 0 0 2 255 0 0 0 1\n'
            'seed 0 0 -2 0 255 0 0 1\n', encoding="utf-8")
        images = []
        for view in (0, 1):
            output = root / f"view-{view}.ppm"
            subprocess.run([exe, "preview-seeds", dataset, output, "--view", str(view)],
                           check=True, timeout=30)
            header, width_height, maximum, pixels = output.read_bytes().split(b"\n", 3)
            assert (header, width_height, maximum) == (b"P6", b"8 6", b"255")
            images.append(pixels)
        def pixel(data, x, y):
            i = (y * 8 + x) * 3
            return data[i:i + 3]
        assert pixel(images[0], 4, 3) == b"\xff\0\0"
        assert pixel(images[0], 0, 0) == bytes([18, 22, 28])
        assert images[0] != images[1]
        overlay = root / "overlay.ppm"
        subprocess.run([exe, "preview-seeds", dataset, overlay, "--view", "0", "--overlay", "1"],
                       check=True, timeout=30)
        pixels = overlay.read_bytes().split(b"\n", 3)[3]
        assert pixel(pixels, 0, 0) == bytes([30, 60, 90])
        assert pixel(pixels, 4, 3) == bytes([190, 140, 255])
        assert pixel(pixels, 2, 3) == bytes([0, 0, 0])
        moved = root / "moved.ppm"
        subprocess.run([exe, "preview-seeds", dataset, moved, "--view", "0", "--pan-x", "0.25"],
                       check=True, timeout=30)
        assert moved.read_bytes().split(b"\n", 3)[3] != images[0]
        rotated = root / "rotated.ppm"
        subprocess.run([exe, "preview-seeds", dataset, rotated, "--yaw", "20"], check=True, timeout=30)
        assert rotated.read_bytes().split(b"\n", 3)[3] != images[0]
        incompatible = subprocess.run(
            [exe, "preview-seeds", dataset, root / "invalid-overlay.ppm", "--overlay", "1", "--yaw", "20"],
            capture_output=True, timeout=30)
        assert incompatible.returncode != 0 and not (root / "invalid-overlay.ppm").exists()
        invalid_overlay = subprocess.run(
            [exe, "preview-seeds", dataset, root / "invalid.ppm", "--overlay", "2"],
            capture_output=True, timeout=30)
        assert invalid_overlay.returncode != 0 and not (root / "invalid.ppm").exists()
        result = subprocess.run([exe, "preview-seeds", dataset, root / "bad.ppm", "--view", "2"],
                                capture_output=True, timeout=30)
        assert result.returncode != 0 and not (root / "bad.ppm").exists()
    print("Sparse preview projects depth-tested seed colors and rejects invalid views.")


if __name__ == "__main__":
    main()
