# Changelog

All notable changes to Blitz are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - Initial public release

### Added

- **Desktop application and CLI (`blitz.exe`, `engine/blitz-cli.exe`)** for end-to-end 4D scene reconstruction on Windows x64 with CUDA:
  - Import calibrated videos, per-camera frame folders, or photos.
  - Synchronisation by existing timing, timecode, audio, visual cues, or manual offsets.
  - Masking with SAM prompts, livewire (intelligent scissors), and cross-view mask propagation.
  - Camera pose estimation with LoMa (PyTorch or TensorRT) or COLMAP SIFT, with automatic photo EXIF and video-metadata focal priors (`database.camera-priors.json`).
  - Dense reconstruction and 6DoF trajectory initialisation using UFM (560/980 presets, PyTorch or cached TensorRT engines), RoMa v2, supplied seeds, or depth data, with optional per-camera colour calibration.
  - 4D training for Gaussian splats (`splat`, `ray-global`, `ray-sorted`) and Epanechnikov ellipsoids (`ellipsoid`), with a spectral resolution ramp, motion-error spawning, PPISP-style photometric compensation, checkpointing, spatial partitioning/merging, and out-of-core paging (`--offload-adam`, `--offload-gaussians`, `--temporal-window`).
  - Compressed `.ply` export (`repack-scene`), editing (`edit`, `merge`), and frame/video rendering (`render`, `render-sequence`, `encode`).
- **Render / Edit workspace and shared `blitz_effects` engine (`src/effects/`)**:
  - Unified `.blitz` project persistence for camera paths, timing, optics, finishing, and transitions.
  - Camera moves, PCHIP + SLERP keyframes, imported camera paths, and normalised retime curves.
  - 69 optical profiles, 58 camera parameters, 14 prism modes, and 32 finishing controls.
  - Radial Gaussian wave reveals, motion blur, and `crossfade`, `wipe`, `iris`, `mask`, `zoom`, `warp`, and landmark-guided `morph` transitions.
  - Matching CLI commands: `edit-capabilities`, `edit-catalog`, `edit-validate`, `edit-preview`, `edit-render`, `edit-frame`, `edit-set-shot`, `edit-motion`, `edit-import-camera`, and `edit-interactive`.
- **Home-screen Set up tools** dialog to check FFmpeg, COLMAP, and Python and link to official model pages.
- **Public release documentation**: rewritten `README.md`, `THIRD_PARTY_NOTICES.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`, plus `docs/MODELS.md` and `tools/download_models.py` (added in the same release-prep round).

### Performance

- **UFM TensorRT `info_sharing` fusion and batching**: fused FMHA TensorRT `info_sharing` execution at `B=3` pairs alongside cached TRT `encoder` and `head` engines.
- **Zero-copy dense archive finalisation**: `DenseReconstructionWriter.finish()` reserves a 4 MiB header prefix and writes compact JSON in place, eliminating the multi-gigabyte copy at the end of dense reconstruction.
- **Automatic static-rig pair reuse**: caches per-camera reference thumbnails and static pair flow/confidence maps when camera extrinsics are unchanged across frames, skipping redundant UFM inference on static pairs (with zero quality loss and automatic disablement for moving rigs).
- **End-to-end SelfCap `corgi1` 60-frame result** (RTX 3070 Ti 8 GB, single scene): Dense + Init reduced from 7.00 min to 4.88 min (colour calibration 23.0 s → 3.67 s, Dense 263.1 s → 228.84 s, Init 156.9 s → 63.71 s), total pipeline time 9.57 min → 7.59 min, 27.92 dB aligned PSNR, and −752 MiB peak VRAM.
