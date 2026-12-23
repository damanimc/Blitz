"""Exercise calibrated image import with isolated, generated fixtures."""

import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib


def png(width, height):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + bytes([60 + y, 120, 180]) * width for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def main():
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="blitz-colmap-test-") as temp:
        root = Path(temp)
        images = root / "images"
        model = root / "sparse" / "1"
        images.mkdir()
        model.mkdir(parents=True)
        first = images / "first.PNG"
        first.write_bytes(png(8, 6))
        second = images / "second.png"
        second.write_bytes(png(8, 6))
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            second = images / "second.jpg"
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", first,
                            "-frames:v", "1", second], check=True, timeout=30)
        (model / "cameras.txt").write_text("1 PINHOLE 8 6 7 7 4 3\n")
        (model / "images.txt").write_text(
            f"1 1 0 0 0 0 0 0 1 {first.name}\n\n"
            f"2 1 0 0 0 -0.2 0 0 1 {second.name}\n\n", encoding="utf-8")
        (model / "points3D.txt").write_text("1 0 0 2 255 100 50 0\n")
        partial = model.with_name("0")
        partial.mkdir()
        shutil.copyfile(model/"cameras.txt", partial/"cameras.txt")
        (partial/"images.txt").write_text(f"1 1 0 0 0 0 0 0 1 {first.name}\n\n")
        shutil.copyfile(model/"points3D.txt", partial/"points3D.txt")
        env = os.environ.copy()
        env["PATH"] = str(Path(env.get("SystemRoot", env.get("SYSTEMROOT", ""))) / "System32")
        output = root / "scene.json"
        subprocess.run([exe, "import-colmap", root, output], env=env, check=True, timeout=30)
        views = [v["image"] for v in json.loads(output.read_text(encoding="utf-8"))["views"]]
        assert len(views) == 2
        assert (root / views[0]).read_bytes() == first.read_bytes()
        assert (root / views[1]).read_bytes() == second.read_bytes()
        assert (root / views[0]).suffix == ".png"
        assert (root / views[1]).suffix == second.suffix

        original = root/"original"
        original.mkdir()
        (original/"cameras.bin").write_bytes(struct.pack("<QIiQQ4d",1,7,2,8,6,7.,4.,3.,.55))
        with (original/"images.bin").open("wb") as stream:
            stream.write(struct.pack("<Q",2))
            for index,name in enumerate((first.name,second.name),1):
                stream.write(struct.pack("<I7dI",index,1.,0.,0.,0.,-.2*(index-1),0.,0.,7))
                stream.write(name.encode("utf-8")+b"\0"+struct.pack("<Q",0))
        masked = root/"masked.json"
        subprocess.run([exe,"import-colmap",root,masked,"--source-model",original],env=env,check=True,timeout=30)
        masked_views = json.loads(masked.read_text(encoding="utf-8"))["views"]
        masks = [(str(i), v["mask"]) for i, v in enumerate(masked_views) if v.get("mask")]
        assert [row[0] for row in masks] == ["0","1"]
        assert masks[0][1] == masks[1][1]
        content = (root/masks[0][1]).read_bytes()
        assert content.startswith(b"\x89PNG\r\n\x1a\n")
        assert struct.unpack_from(">IIBB",content,16) == (8,6,8,0)
        assert not (root/"masked.frames/source-calibration").exists()

        identity = root/"identity.json"
        subprocess.run([exe,"import-colmap",root,identity,"--source-model",model],env=env,check=True,timeout=30)
        assert not any(v.get("mask") for v in json.loads(identity.read_text(encoding="utf-8"))["views"])

        ply_header = ("ply\nformat {encoding} 1.0\nelement vertex 2\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property float nx\nproperty uchar red\nproperty uchar green\n"
                      "property uchar blue\nend_header\n")
        dense = root / "dense.ply"
        dense.write_bytes(ply_header.format(encoding="binary_little_endian").encode() +
                          struct.pack("<ffffBBB", 1, 2, 3, .5, 10, 20, 30) +
                          struct.pack("<ffffBBB", -1, -2, 4, -.5, 40, 50, 60))
        dense_output = root / "dense.json"
        subprocess.run([exe, "import-colmap", root, dense_output, "--dense-points", dense],
                       env=env, check=True, timeout=30)
        seeds = [line.split() for line in json.loads(dense_output.read_text(encoding="utf-8"))["records"] if line.startswith("seed ")]
        assert seeds == [["seed", "1", "2", "3", "10", "20", "30", "0", "1"],
                         ["seed", "-1", "-2", "4", "40", "50", "60", "0", "1"]]
        dense.write_text(ply_header.format(encoding="ascii") +
                         "1 2 3 .5 10 20 30\n-1 -2 4 -.5 40 50 60\n")
        ascii_output = root / "ascii.json"
        subprocess.run([exe, "import-colmap", root, ascii_output, "--dense-points", dense],
                       env=env, check=True, timeout=30)
        assert [line.split() for line in json.loads(ascii_output.read_text(encoding="utf-8"))["records"] if line.startswith("seed ")] == seeds
        dense.write_bytes(ply_header.format(encoding="binary_little_endian").encode() + b"\0")
        truncated = root / "truncated.blitzdata"
        result = subprocess.run([exe, "import-colmap", root, truncated, "--dense-points", dense],
                                env=env, capture_output=True, timeout=30)
        assert result.returncode != 0 and not truncated.exists() and not (root / "truncated.frames").exists()

        first.write_bytes(b"not a PNG")
        failed = root / "failed.blitzdata"
        result = subprocess.run([exe, "import-colmap", root, failed], env=env,
                                capture_output=True, timeout=30)
        assert result.returncode != 0
        assert not failed.exists() and not (root / "failed.frames").exists()
        first.write_bytes(png(9, 6))
        mismatch = root / "mismatch.blitzdata"
        result = subprocess.run([exe, "import-colmap", root, mismatch], env=env,
                                capture_output=True, timeout=30)
        assert result.returncode != 0
        assert not mismatch.exists() and not (root / "mismatch.frames").exists()
        if ffmpeg:
            first.write_bytes(png(8, 6))
            bitmap = images / "third.bmp"
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", first,
                            "-frames:v", "1", bitmap], check=True, timeout=30)
            (model / "images.txt").write_text(
                f"1 1 0 0 0 0 0 0 1 {first.name}\n\n"
                f"2 1 0 0 0 -0.2 0 0 1 {bitmap.name}\n\n", encoding="utf-8")
            fallback = root / "bitmap.blitzdata"
            subprocess.run([exe, "import-colmap", root, fallback], check=True, timeout=30)
            assert (root / "bitmap.frames" / "view-1.ppm").read_bytes().startswith(b"P6")
    print("COLMAP image import preserved compressed frames and rejected corrupt input.")


if __name__ == "__main__":
    main()
