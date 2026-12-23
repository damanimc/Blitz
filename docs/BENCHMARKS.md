# Benchmarks

All **Blitz** runs were measured on a single **NVIDIA GeForce RTX 3070 Ti (8 GB VRAM)** with an **AMD Ryzen 9 5900X**, using **RoMa v2 `fast` TensorRT** dense initialisation (`--spatial-neighbors 2 --stride 2`), 6DoF trajectory init, and 30,000-step training (`cap = 1,000,000`, `quadratic`, spectral resolution ramp, motion-error spawning on).

Baseline rows are **6-scene SelfCap averages on an RTX 4090 (24 GB)** copied from Table 1 of *4EVER* (`arXiv:2611.37956`). We did not re-run them; speed ratios compare different GPUs and are indicative only.

## SelfCap comparison vs. 4DGS baselines

| Method (GPU) | Time (incl. init) | PSNR ↑ | SSIM ↑ | LPIPS_VGG ↓ |
| --- | ---: | ---: | ---: | ---: |
| **Blitz 4DGS `splat` (RTX 3070 Ti, 8 GB)** \* | **7.01 min** (`2.15 min` train) | **27.50 dB** aligned (`26.08` raw) | **0.889** | 0.244 |
| **ST Gaussians** (RTX 4090, 24 GB) † | 34 min (`4.9×` slower) | 26.47 dB | 0.858 | 0.283 |
| **Ex4DGS** (RTX 4090, 24 GB) † | 1h 01m (`8.7×` slower) | 26.81 dB | 0.856 | 0.247 |
| **MoRel** (RTX 4090, 24 GB) † | 2h 23m (`20.4×` slower) | 26.94 dB | 0.883 | 0.225 |
| **4DGS** (Yang et al., RTX 4090, 24 GB) † | 2h 33m (`21.8×` slower) | 26.12 dB | 0.878 | 0.219 |
| **4D-Rotor GS** (RTX 4090, 24 GB) † | 5h 48m (`49.7×` slower) | 26.84 dB | **0.899** | **0.192** |

## Per-scene SelfCap breakdown (RoMa v2 `fast` TRT, `splat`, RTX 3070 Ti 8 GB)

| Scene | Res | Total (incl. init) | Train (30k) | PSNR (raw / aligned) ↑ | SSIM (raw / aligned) ↑ | LPIPS_VGG (raw / aligned) ↓ | LPIPS_Alex (aligned) ↓ | Primitives | `.ply` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `corgi1` | 1920×1080 | 7.23 min | 2.55 min | 27.73 / **28.11** | 0.851 / 0.851 | 0.294 / 0.294 | 0.241 | 828,079 | 31.48 MiB |
| `corgi2` | 1920×1080 | 6.95 min | 2.28 min | 27.69 / 27.87 | 0.846 / 0.846 | 0.306 / 0.306 | 0.248 | 662,486 | 25.30 MiB |
| `dance1` | 1920×1080 | 7.16 min | 2.36 min | 23.83 / 27.80 | 0.921 / **0.926** | 0.207 / **0.205** | **0.110** | 662,410 | 25.48 MiB |
| `dance2` | 1920×1080 | 7.89 min | 2.22 min | 23.49 / 26.96 | 0.913 / 0.919 | 0.218 / 0.216 | 0.128 | 662,426 | 25.42 MiB |
| `bike1` | 1080×1080 | 6.45 min | **1.70 min** | 26.85 / 26.98 | 0.896 / 0.896 | 0.219 / 0.221 | 0.146 | 662,570 | 25.25 MiB |
| `bike2` | 1080×1080 | **6.35 min** | 1.79 min | 26.87 / 27.26 | 0.896 / 0.896 | 0.223 / 0.224 | 0.153 | 662,530 | 25.33 MiB |
| **6-scene avg** | — | **7.01 min** | **2.15 min** | **26.08 / 27.50** | **0.887 / 0.889** | **0.245 / 0.244** | **0.171** | 690,084 | 26.38 MiB |

*\* 60 held-out frames per scene, colour calibration on. `hair-release` held-out camera `0015` (`dance1`/`dance2`) has a ~1.2× exposure/white-balance offset relative to training cameras, explaining the raw vs. colour-aligned PSNR gap.*

*† 6-scene averages on an RTX 4090 (24 GB) from Table 1 of `arXiv:2611.37956`.*

## Renderer modes comparison (SelfCap `corgi1`, RoMa v2 `fast` TRT, RTX 3070 Ti 8 GB)

All four modes trained from the same 60-frame init (`226.1 s` dense + `54.8 s` init = `4.68 min`), 30,000 steps, `cap = 1,000,000`, `quadratic`, motion-error spawning on, evaluated on held-out camera `0007` (60 views):

| Renderer (`--renderer`) | Train time (30k) | Total end-to-end | Held-out PSNR (raw) | Held-out PSNR (aligned) | Primitives | Exported `.ply` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`splat`** *(default)* | **2.55 min** (`152.9 s`) | **7.23 min** | 27.73 dB | 28.11 dB | 828,079 | 31.48 MiB |
| **`ray-global`** | 4.16 min (`249.7 s`) | 8.84 min | **27.78 dB** | **28.15 dB** | 827,986 | 31.50 MiB |
| **`ray-sorted`** | 5.85 min (`350.9 s`) | 10.53 min | 27.64 dB | 28.05 dB | 827,985 | 31.56 MiB |
| **`ellipsoid`** *(exact Epanechnikov)* | 5.28 min (`316.5 s`) | 9.96 min | 27.31 dB | 27.54 dB | 824,988 | 41.00 MiB |
