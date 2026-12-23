# Third-Party Notices

This document lists the third-party components vendored in the Blitz source tree and the external runtime dependencies Blitz uses.

## Vendored components

All copyright lines and licences below are taken from the `LICENSE*`, `NOTICE.md`, `README.md`, `SOURCE.txt` and source-file headers currently in the repository.

| Component | Path | Upstream | Licence | Copyright / attribution |
| --- | --- | --- | --- | --- |
| pocketfft | `src/core/vendor/pocketfft` | Max-Planck-Society pocketfft (header-only `pocketfft_hdronly.h`) | BSD-3-Clause | `Copyright (C) 2010-2018 Max-Planck-Society` (from `LICENSE.md`). `pocketfft_hdronly.h` also credits `Copyright (C) 2010-2024 Max-Planck-Society`, `Copyright (C) 2019-2020 Peter Bell`, `Copyright (C) 2003, 2007-14 Matteo Frigo`, `Copyright (C) 2003, 2007-14 Massachusetts Institute of Technology`, and `Copyright (C) 2024 Tan Ping Liang, Peter Bell`. |
| PPISP | `src/cuda/vendor/ppisp` | [https://github.com/nv-tlabs/ppisp](https://github.com/nv-tlabs/ppisp) | Apache-2.0 | `Copyright 2025-2026 NVIDIA CORPORATION & AFFILIATES` (from `LICENSE`; `ppisp_math.cuh` and `ppisp_constants.h` carry `SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`). |
| Dear ImGui (1.92.8) | `src/desktop/vendor/imgui` | [https://github.com/ocornut/imgui](https://github.com/ocornut/imgui) | MIT | `Copyright (c) 2014-2026 Omar Cornut` (from `LICENSE.txt`). |
| LoMa | `src/reconstruction/vendor/loma` | [https://github.com/davnords/LoMa](https://github.com/davnords/LoMa) (commit `ecc947d44ddc9d50387e887bbedc743d65ffac00`, per `SOURCE.txt`) | MIT | `Copyright (c) 2026 Johan Edstedt` (from `LICENSE`). |
| LightGlue (portions inside LoMa) | `src/reconstruction/vendor/loma` (`LICENSE-LightGlue`) | [https://github.com/cvg/LightGlue](https://github.com/cvg/LightGlue) | Apache-2.0 | `Copyright 2023 ETH Zurich` (from `LICENSE-LightGlue`). |
| Partition helpers (adapted) | `src/scene/partition` (`graph_cut.hpp`, `label_field.hpp`, `label_field.cpp`) | [https://github.com/harry7557558/spirula-studio](https://github.com/harry7557558/spirula-studio) | GPL-3.0-only | Adapted from `spirula-studio`; modified 2026 for Blitz (namespace renamed to `blitz` and integrated with Blitz's spatial partitioner). |

The corresponding licence texts are also installed into `<prefix>\licenses\` by `cmake --install`.

## External runtime dependencies

These dependencies are not vendored in the Blitz source tree and are obtained separately.

| Dependency | Used for | How to obtain | Typical licence |
| --- | --- | --- | --- |
| FFmpeg and ffprobe | Video import, frame extraction, audio sync, live audio preview and video encoding | **Set up tools** (`winget install --id Gyan.FFmpeg --exact`), or download a Windows build and put `ffmpeg.exe` / `ffprobe.exe` on `PATH`. | LGPL-2.1+ or GPL-2+/GPL-3+ depending on build flags |
| COLMAP | SIFT camera pose estimation, COLMAP import, and `pycolmap` camera models | [https://github.com/colmap/colmap/releases](https://github.com/colmap/colmap/releases) (place `colmap.exe` on `PATH` or pass `--colmap EXE`). | BSD-3-Clause |
| PyTorch (CUDA) | Python reconstruction workers (LoMa, UFM, RoMa v2, SAM, DINOv2) | Install a CUDA-enabled wheel into your Python 3.11 environment from [https://pytorch.org](https://pytorch.org). | BSD-3-Clause |
| TensorRT (10.x, optional) | Cached local GPU engines for faster UFM and LoMa inference | Install the `tensorrt` Python packages into your reconstruction Python environment from NVIDIA / PyPI. | Proprietary (NVIDIA TensorRT Software License Agreement) |
| OpenCV (`opencv-python`) | Image I/O, resizing and colour calibration in Python reconstruction workers | `pip install -r requirements-reconstruction.txt`. | Apache-2.0 |
| NumPy / SciPy | Array maths and KD-trees in Python reconstruction workers | `pip install -r requirements-reconstruction.txt`. | BSD-3-Clause |
| `pycolmap` | Camera models and SfM database handling in Python workers | `pip install -r requirements-reconstruction.txt`. | BSD-3-Clause |
| `uniflowmatch` (UFM) | Default dense correspondence matcher | Install from [https://github.com/UniFlowMatch/UFM](https://github.com/UniFlowMatch/UFM). | See upstream repository |
| `romav2` (optional) | Alternative dense correspondence matcher | Install from [https://github.com/Parskatt/RoMaV2](https://github.com/Parskatt/RoMaV2). | See upstream repository |
| ExifTool (optional) | Camera-specific metadata priors from source videos | Download from the ExifTool website and place `exiftool.exe` on `PATH`. | Artistic-1.0-Perl / GPL-1.0+ |

## Pretrained model weights

No pretrained model weights are bundled with Blitz. Each model is downloaded separately and governed by its own upstream licence. See [docs/MODELS.md](docs/MODELS.md).
