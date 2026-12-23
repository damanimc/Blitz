"""Check partition training, remapped motion evidence, and ownership merging."""
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main(executable):
    def call(*args):
        result = subprocess.run([executable, *args], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise AssertionError(result.stderr + result.stdout)

    with TemporaryDirectory(prefix="blitz-partition-") as temp:
        root = Path(temp)
        header = b"P6\n320 128\n255\n"
        (root / "frame.ppm").write_bytes(header + bytes((90, 120, 40)) * (320 * 128))
        (root / "mask.ppm").write_bytes(header + bytes([255]) * (320 * 128 * 3 - 3) + bytes(3))
        rows = ["BLITZ_DATASET 1", "frame_interval 1"]
        for time in range(2):
            for camera, center in enumerate((-4, -3.75, 4, 4.25, 0)):
                rows.append(f'view "frame.ppm" {time} {int(camera == 4)} 32 32 160 64 '
                            f'1 0 0 {-center} 0 1 0 0 0 0 1 0')
            rows.append(f'mask {time * 5 + 4} "mask.ppm"')
            for camera in range(4):
                rows.append(f'depth {time * 5 + camera} "depth-{time}-{camera}.pfm"')
        rows.extend(("camera_gain 0 1.2 1 1", "camera_gain 2 .8 1 1"))
        rows.extend(("depth_seed 0 1 160 64 156 64 -4 0 2 .06 1 5 6 162 64 158 64 normal 0 0 1",
                     "depth_seed 2 3 160 64 156 64 4 0 2 .06 1 7 8 162 64 158 64"))
        dataset = root / "input.blitzdata"
        dataset.write_text("\n".join(rows) + "\n")
        folder = root / "parts"
        call("partition", dataset, folder, "--parts", "2", "--ring", "1", "--outside", "0", "--region-masks", "1")
        models = []
        for part in (1, 2):
            manifest = folder / f"part-{part}.json"
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            views = doc["views"]
            assert len(views) == 6, doc
            assert sum(v.get("mask", "").endswith("mask.ppm") for v in views) == 2, views
            assert len(list(folder.glob(f"part-{part}-mask-*.png"))) == 4, views
            depth_views = [i for i, v in enumerate(views) if v.get("depth")]
            assert depth_views == [0, 1, 3, 4], views
            assert {Path(views[i]["depth"]).name for i in depth_views} == {
                f"depth-{t}-{camera}.pfm" for t in range(2) for camera in (2*(part-1),2*(part-1)+1)
            }
            gains = doc.get("camera_gains", [])
            assert len(gains) == 1 and gains[0][0] == 0 and float(gains[0][1]) != 1, gains
            tracks = [row.split() for row in doc.get("records", []) if row.startswith("depth_seed ")]
            assert len(tracks) == 1 and tracks[0][1:3] == ["0", "1"] and tracks[0][12:14] == ["3", "4"], tracks
            call("preview-seeds", manifest, root / "preview.ppm")
            run = folder / f"run-{part}"
            call("train", manifest, run, "--steps", "1", "--cap", "4", "--resolution-divisor", "1",
                 "--color-correction", "1")
            report = json.loads((run / "metrics.json").read_text())
            assert report["verified_depth_seeds"] == 1 and report["verified_motion_tracks"] == 1, report
            assert len(report["color_correction"]["gains"]) == 1, report
            models.append(run / "scene.ply")
        merged = root / "merged.ply"
        call("merge-partitions", folder / "partitions.json", merged, *models)
        call("render", dataset, merged, root / "merged.ppm")
        ply = root / "sliced.ply"
        call("export-ply", merged, ply)
        assert b"element vertex 2\n" in ply.read_bytes()[:200], "Both owned Gaussians must survive the merge"

        transformed = root / "transformed.ply"
        call("edit", merged, transformed, "--bounds", "-6", "-1", "1", "-2", "1", "3",
             "--transform", "0", "5", "0", "0", "0", "1", "90", "2")
        for t in ("0", ".5"):
            call("export-ply", merged, ply, "--time", t)
            original = list(struct.iter_unpack("<26f", ply.read_bytes().split(b"end_header\n", 1)[1]))
            call("export-ply", transformed, ply, "--time", t)
            edited = list(struct.iter_unpack("<26f", ply.read_bytes().split(b"end_header\n", 1)[1]))
            i = min(range(2), key=lambda index: original[index][0])
            x, y, z = original[i][:3]
            expected = (-4-2*y, 5+2*(x+4), 2+2*(z-2))
            assert all(math.isclose(a,b,abs_tol=1e-5) for a,b in zip(edited[i][:3],expected)), edited
            assert edited[1-i] == original[1-i], "The edit touched a splat outside the selection"



if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
