"""Exercise automatic camera-color selection on a capture without color matches."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def aggregate_psnr(rows):
    pixels = sum(row["valid_pixels"] for row in rows)
    mse = sum(row["valid_pixels"] * 10 ** (-row["psnr"] / 10) for row in rows) / pixels
    return -10 * math.log10(mse)


def main(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-color-auto-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(
            b"P6\n32 24\n255\n" + bytes((90, 105, 120)) * 32 * 24
        )
        (root / "frame_alt.ppm").write_bytes(
            b"P6\n32 24\n255\n" + bytes((180, 30, 45)) * 32 * 24
        )
        pose = "1 0 0 0 0 1 0 0 0 0 1 0"
        training = [f'view "frame.ppm" {time} 0 28 28 16 12 {pose}' for time in (0, 1)]
        held_out = [f'view "{image}" {i / 19:.6f} 1 28 28 16 12 {pose}'
                    for i in range(20) for image in ("frame.ppm", "frame_alt.ppm")]
        dataset = root / "dataset.blitzdata"
        dataset.write_text("BLITZ_DATASET 1\n" + "\n".join(training + held_out) +
                           "\nseed 0 0 2 200 80 40 0 1\n", encoding="ascii")
        output = root / "auto"
        command = [str(executable), "train", str(dataset), str(output),
                   "--steps", "5", "--cap", "10", "--resolution-divisor", "1",
                   "--color-correction", "auto"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr + run.stdout
        report = json.loads((output / "color_selection.json").read_text())
        assert report["selected"] == "raw", report
        assert report["reason"] == "no_accepted_gains", report
        assert report["gain_validation_psnr"] is None, report
        assert report["raw_validation_psnr"] > 0, report
        assert "timestamp group" in report["method"]
        rows = json.loads((output / "metrics.json").read_text())["held_out_per_view"]
        times = sorted({row["time"] for row in rows})
        expected = aggregate_psnr([row for row in rows if row["time"] in set(times[::4])])
        assert abs(report["raw_validation_psnr"] - expected) < 1e-4
        view_sample = aggregate_psnr(rows[::4])
        assert abs(report["raw_validation_psnr"] - view_sample) > .01
        assert not (output / "gain").exists()
        for name in ("scene.ply", "cameras.json", "preview.ppm", "metrics.json"):
            assert digest(output / name) == digest(output / "raw" / name), name

        short = root / "short.blitzdata"
        short.write_text("BLITZ_DATASET 1\n" + "\n".join(training + held_out[:38]) +
                         "\nseed 0 0 2 200 80 40 0 1\n", encoding="ascii")
        refused = subprocess.run(command[:2] + [str(short), str(root / "refused")] + command[4:],
                                 capture_output=True, text=True, timeout=30)
        assert refused.returncode != 0
        assert "at least twenty held-out timestamps" in refused.stderr
        assert not (root / "refused").exists()


if __name__ == "__main__":
    main(sys.argv[1])
