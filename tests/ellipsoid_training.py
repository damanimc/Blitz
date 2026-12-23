"""Exercise Epanechnikov training and its core regularizers end to end."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-ellipsoid-training-") as temporary:
        root = Path(temporary)
        (root / "frame.ppm").write_bytes(
            b"P6\n32 24\n255\n" + bytes((110, 95, 75)) * (32 * 24)
        )
        dataset = root / "dataset.blitzdata"
        dataset.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 30 30 16 12 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0 0 2 200 80 40 0 1\n'
            'seed 0.08 0 2.1 40 80 200 0 1\n',
            encoding="ascii",
        )
        common = [executable, "train", dataset, None,
                  "--steps", "4", "--cap", "10", "--report", "1",
                  "--resolution-divisor", "1", "--renderer", "ellipsoid",
                  "--sh-degree", "3", "--ssim", "0",
                  "--post-growth-pruning", "off", "--densify-until", "10"]
        outputs = []
        regularized_checkpoint = None
        for name, regularizers in (
            ("plain", []),
            ("regularized", ["--core-distortion-reg", ".005",
                             "--core-color-variance-reg", ".002",
                             "--ellipsoid-opacity-reg", ".0001",
                             "--ellipsoid-scale-reg", ".0001"]),
        ):
            output = root / name
            checkpoint_options = ["--write-checkpoint", "1", "--checkpoint-interval", ".001"] if regularizers else []
            command = [str(value) for value in (common[:3] + [output] + common[4:] + regularizers + checkpoint_options)]
            run = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if run.returncode:
                raise AssertionError(f"{name} Epanechnikov training failed:\n{run.stdout}\n{run.stderr}")
            metrics = json.loads((output / "metrics.json").read_text())
            assert metrics["training_renderer"] == "ellipsoid"
            assert metrics["steps"] == 4
            assert metrics["gaussians"] >= 2
            assert (output / "scene.ply").is_file()
            assert b"comment epanechnikov 1\n" in (output / "scene.ply").read_bytes().split(b"end_header\n", 1)[0]
            assert metrics["core_distortion_weight"] == (.005 if regularizers else 0)
            assert metrics["core_color_variance_weight"] == (.002 if regularizers else 0)
            assert metrics["core_reg_interval"] == 16
            assert metrics["core_regularized_updates"] == (1 if regularizers else 0)
            outputs.append((output / "scene.ply").read_bytes())
            if regularizers:
                regularized_checkpoint = output / "training.ckpt"
                assert regularized_checkpoint.is_file()
        assert outputs[0] != outputs[1], "Regularizers did not affect the trained scene"
        scene = root / "plain" / "scene.ply"
        for name, extra in (("default", []), ("explicit", ["--renderer", "ellipsoid"])):
            subprocess.run([str(executable), "render", str(dataset), str(scene),
                            str(root / f"{name}.ppm"), *extra],
                           check=True, capture_output=True, timeout=30)
        assert (root / "default.ppm").read_bytes() == (root / "explicit.ppm").read_bytes()
        repacked = root / "repacked.ply"
        subprocess.run([str(executable), "repack-scene", str(scene), str(repacked)],
                       check=True, capture_output=True, timeout=30)
        assert b"comment epanechnikov 1\n" in repacked.read_bytes().split(b"end_header\n", 1)[0]
        gaussian = root / "same-fields-gaussian.ply"
        scene_bytes = scene.read_bytes()
        gaussian.write_bytes(scene_bytes.replace(b"comment epanechnikov 1\n", b"comment epanechnikov 0\n", 1))
        mismatch = subprocess.run([str(executable), "merge", str(root / "invalid-merge.ply"),
                                   str(scene), str(gaussian)], capture_output=True, text=True, timeout=30)
        assert mismatch.returncode and "same primitive" in mismatch.stderr
        mismatch = [str(value) for value in (common[:3] + [root / "mismatch"] + common[4:])]
        mismatch += ["--resume-checkpoint", str(regularized_checkpoint),
                     "--core-distortion-reg", ".004", "--core-color-variance-reg", ".002",
                     "--ellipsoid-opacity-reg", ".0001", "--ellipsoid-scale-reg", ".0001"]
        run = subprocess.run(mismatch, capture_output=True, text=True, timeout=30)
        assert run.returncode and "training settings" in run.stderr.lower()
        interval_mismatch = [str(value) for value in (common[:3] + [root / "interval-mismatch"] + common[4:])]
        interval_mismatch += ["--resume-checkpoint", str(regularized_checkpoint),
                              "--core-distortion-reg", ".005", "--core-color-variance-reg", ".002",
                              "--core-reg-interval", "1", "--ellipsoid-opacity-reg", ".0001",
                              "--ellipsoid-scale-reg", ".0001"]
        run = subprocess.run(interval_mismatch, capture_output=True, text=True, timeout=30)
        assert run.returncode and "training settings" in run.stderr.lower()

        # With interval 16, variance is first sampled again at update 17.
        # A final-third variance weight is inactive throughout a 16-step run.
        for steps in (16, 17):
            output = root / f"variance-{steps}"
            command = [str(value) for value in (common[:3] + [output] + common[4:])]
            command[command.index("--steps") + 1] = str(steps)
            command += ["--core-color-variance-reg", ".1"]
            run = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if run.returncode:
                raise AssertionError(f"Core variance schedule failed:\n{run.stdout}\n{run.stderr}")
            assert json.loads((output / "metrics.json").read_text())["core_regularized_updates"] == steps - 16


if __name__ == "__main__":
    main(Path(sys.argv[1]))
