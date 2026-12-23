"""Check Gaussian page-cache training, growth, and checkpoint portability."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np


def unpack_ply_vertices(executable, ply_path: Path):
    decoded = ply_path.with_name(ply_path.stem + "-decoded.ply")
    subprocess.run([executable, "repack-scene", str(ply_path), str(decoded),
                    "--sh", "fp16", "--compression", "none"],
                   check=True, capture_output=True, timeout=30)
    hdr, payload = decoded.read_bytes().split(b"end_header\n", 1)
    row_bytes = struct.calcsize("<3f25e")
    assert len(payload) % row_bytes == 0
    count = len(payload) // row_bytes
    rows = np.array([struct.unpack_from("<3f25e", payload, i * row_bytes) for i in range(count)], dtype=np.float64)
    return hdr, rows


def train(executable, manifest, output, renderer, host, *extra):
    command = [
        executable, "train", str(manifest), str(output),
        "--renderer", renderer, "--steps", "110", "--cap", "3",
        "--resolution-divisor", "1", "--report", "110",
        "--densify-from", "100", "--densify-until", "110", "--post-growth-pruning", "off",
        "--ppisp-train", "0", "--sh-degree", "1",
        "--bf16-sh", "1", "--temporal-window", "1",
        "--offload-gaussians", str(int(host)), "--gaussian-cache-mib", "1",
        *map(str, extra),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"{renderer}: {result.stdout[-2000:]}\n{result.stderr[-2000:]}")
    return json.loads((output / "metrics.json").read_text()), (output / "scene.ply").read_bytes()


def main(executable):
    with tempfile.TemporaryDirectory(prefix="blitz-gaussian-pages-") as directory:
        root = Path(directory)
        (root / "frame.ppm").write_bytes(b"P6\n16 16\n255\n" + bytes((90, 120, 50)) * 256)
        manifest = root / "dataset.blitzdata"
        manifest.write_text(
            'BLITZ_DATASET 1\n'
            'view "frame.ppm" 0 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'view "frame.ppm" 0.5 0 20 20 8 8 1 0 0 0 0 1 0 0 0 0 1 0\n'
            'seed 0.053 0 2 220 120 20 0 1\n', encoding="ascii")
        for renderer in ("splat", "ray-global", "ray-sorted", "ellipsoid"):
            gpu_dir = root / f"{renderer}-gpu"
            host_dir = root / f"{renderer}-host"
            baseline, expected = train(executable, manifest, gpu_dir, renderer, False)
            cached, actual = train(executable, manifest, host_dir, renderer, True,
                                   "--write-checkpoint", "1", "--checkpoint-interval", ".000001")
            assert baseline["clamped_projection"] and cached["clamped_projection"], renderer
            assert baseline["gaussians"] >= 2 and cached["gaussians"] == baseline["gaussians"], (renderer, baseline["gaussians"], cached["gaussians"])
            h_exp, v_exp = unpack_ply_vertices(executable, gpu_dir / "scene.ply")
            h_act, v_act = unpack_ply_vertices(executable, host_dir / "scene.ply")
            v_exp = v_exp[np.argsort(v_exp[:, 0])]
            v_act = v_act[np.argsort(v_act[:, 0])]
            assert h_exp == h_act and np.allclose(v_act, v_exp, atol=2e-3, rtol=2e-3), (renderer, np.max(np.abs(v_act - v_exp)))
            assert cached["gaussian_host_bytes"] > 0 and cached["gaussian_device_bytes"] == 0, renderer
            assert cached["gaussian_cache_bytes"] > 0 and cached["gaussian_page_uploads"] > 0, renderer
            if renderer == "splat":
                checkpoint = host_dir / "training.ckpt"
                assert checkpoint.is_file()
                restored, resumed = train(executable, manifest, root / "resumed", renderer, False,
                                          "--resume-checkpoint", checkpoint)
                assert resumed == expected
                assert restored["gaussians"] == baseline["gaussians"]


if __name__ == "__main__":
    main(sys.argv[1])
