# Blitz Guide & Reference

Detailed setup, CLI, camera metadata, effects engine and troubleshooting reference for [Blitz](../README.md).

## Contents

- [Native runtime & model setup](#native-runtime--model-setup)
- [Pipeline stages](#pipeline-stages)
- [CLI usage](#cli-usage)
- [Camera model and metadata priors](#camera-model-and-metadata-priors)
- [Render / Edit and the shared effects engine](#render--edit-and-the-shared-effects-engine)
- [Troubleshooting](#troubleshooting)

## Native runtime & model setup

Blitz runs its full default pipeline natively in C++/CUDA with **zero Python, PyTorch, or FFmpeg required**:
- Video I/O uses **Windows Media Foundation**.
- Neural reconstruction (**SAM ViT-B** masking, **LoMa-B128** poses, and **RoMa v2** dense matching) runs via **ONNX Runtime GPU / TensorRT** (with direct native C++ `.pt` weight loading for `romav2.pt`).

Run `engine\blitz-cli.exe setup` (or **Set up tools** in the desktop app) to auto-fetch NVIDIA cuDNN 9 CUDA 12 runtime DLLs, COLMAP, `romav2.pt`, LoMa-B128 ONNX, and SAM ViT-B ONNX into `%LOCALAPPDATA%\Blitz\`.

## Pipeline stages

| Stage | What it does | Main CLI commands |
| --- | --- | --- |
| **Import** | Brings videos, per-camera frame folders or photos into a project. | `import-frame-folders`, `import-camera-folders`, `inspect-frame-folders`, `import-colmap` |
| **Sync** | Aligns cameras in time (`aligned`, `timecode`, `audio`, `manual`, `auto`, `visual`) and extracts frames. | `align-media`, `prepare`, `extract-stills` |
| **Mask** | Optional foreground and background masks, using SAM point/box prompts and propagation. | `segment-image`, `mask`, `propagate-mask` |
| **Poses** | Camera intrinsics and extrinsics from LoMa or SIFT/COLMAP. | `reconstruct-poses`, `capture-from-colmap` |
| **Dense** | Dense correspondences (UFM, RoMa v2 or depth), with optional colour calibration. | `reconstruct-dense` |
| **Init** | Builds 6DoF point trajectories and the initial model from the dense data (runs as part of `reconstruct-dense`). | `preview-initial`, `preview-seeds`, `export-seeds` |
| **Train** | Optimises the 4D model and writes `scene.ply`, `cameras.json`, `metrics.json` and `preview.ppm` to the output folder. | `train`, `partition`, `merge-partitions` |
| **Render / Edit** | Camera paths, optics, finishing and transitions, then still, sequence or video export. | `render`, `render-sequence`, `edit-*`, `encode`, `repack-scene`, `edit`, `merge` |

The desktop app takes a project through these stages in order and saves the state of each one in the `.blitz` project file.

## CLI usage

`blitz-cli.exe` (in `engine\`) runs the same pipeline as the desktop app. Run `blitz-cli --help` for full syntax.

**Prepare synchronised frames from a calibration file**, holding out camera 0 for evaluation:

```bat
blitz-cli prepare calibration.json dataset.json --sync audio --start 0 --end 2 --fps 30 --holdout 0
```

**Estimate camera poses** with LoMa and a `SIMPLE_RADIAL` camera model:

```bat
blitz-cli reconstruct-poses images poses --method loma-torch --camera-model SIMPLE_RADIAL --pairs exhaustive
```

**Dense reconstruction and initialisation** with RoMa v2 `fast` (or UFM-560) and cached TensorRT engines:

```bat
blitz-cli reconstruct-dense dataset.json dense.bin --method roma --roma-setting fast --subframe-fps 30 --calibrate-colors 1
blitz-cli reconstruct-dense dataset.json dense.bin --method ufm --preset 560 --subframe-fps auto --native-refine 1 --ufm-trt-cache trt-cache --calibrate-colors 1
```

**Train** a 4D Gaussian splat model with the settings used in the benchmarks:

```bat
blitz-cli train dense.bin run --renderer splat --steps 30000 --cap 1000000 --spectral-resolution-ramp 1 --motion-spawning 1
```

**Train an Epanechnikov-ellipsoid model with host paging** on an 8 GB GPU:

```bat
blitz-cli train dense.bin run-ellipsoid --renderer ellipsoid --steps 30000 --offload-adam 1 --offload-gaussians 1 --temporal-window 8
```

**Render a still** from a held-out camera at time 0.5:

```bat
blitz-cli render dataset.json run\scene.ply frame.png --view 0 --time 0.5
```

**Edit and export a shot** from a saved project:

```bat
blitz-cli edit-validate project.blitz
blitz-cli edit-set-shot project.blitz --shot 0 --duration 4 --optics 1 --profile <profile-id> --f-number 2.0 --focal-mm 50
blitz-cli edit-motion project.blitz orbit --amount 30 --shot 0
blitz-cli edit-render project.blitz --output final.mp4 --width 1920
```

`blitz-cli edit-catalog --json` lists the valid optical profile IDs and parameter keys.

**Repack a scene** with int8 spherical harmonics and lossless compression:

```bat
blitz-cli repack-scene run\scene.ply run\scene-small.ply --sh int8 --compression lossless
```

**Time the reconstruction stages** of a saved project:

```bat
python tools/bench_pipeline.py project.blitz bench_out --stages pose,prepare,dense
```

## Camera model and metadata priors

New reconstructions default to `SIMPLE_RADIAL`. Choose the model in the desktop under **Camera poses > Camera model**, or on the CLI with `--camera-model SIMPLE_RADIAL|PINHOLE|OPENCV`. Existing project choices are kept.

The LoMa PyTorch/TensorRT worker reads photo EXIF automatically via COLMAP. For video calibration, the desktop passes the original video paths to the worker, which probes container tags with ffprobe and camera-specific tags with ExifTool (if on `PATH`).

- Usable metadata sets the initial focal length and COLMAP's focal-prior flag (not a hard bound).
- Without an active sensor width or 35 mm-equivalent value, the worker falls back to the generic estimate.
- Each image's source, estimate and fallback reason are saved in `database.camera-priors.json`.

```bat
blitz-cli reconstruct-poses IMAGES NEW_OUTPUT --method loma-torch --camera-model SIMPLE_RADIAL --metadata auto --metadata-sources sources.json
```

`sources.json` maps image names (relative to the input folder) to original video paths, e.g. `{"camera_000.png":"videos/camera0.mp4"}`. `--metadata off` disables automatic priors. Fixed `PINHOLE` intrinsics (`--fixed-intrinsics`) take precedence over metadata.

## Render / Edit and the shared effects engine

The **Render / Edit** stage and `blitz-cli` share one GPU effects module (`blitz_effects_model` / `blitz_effects` in `src/effects/`).

- **Project persistence**: `.blitz` projects save models, camera keyframes/imported paths, timing, optical profiles, finishing, wave settings, transitions and export settings.
- **Camera & timing**: dolly, truck, boom/jib, pan, tilt, roll, orbit and focal-length zooms; PCHIP + SLERP keyframes; `.camera-path.json` / `cameras.json` import; normalised retime curves, reverse playback, freeze points and source trimming.
- **Optics, prisms & finishing**: **69 optical profiles, 58 camera parameters and 32 finishing controls** (aperture-sampled bokeh, shaped blades, anamorphic stretch, Petzval swirl, cat-eye, spherical/chromatic aberration, field curvature, fisheye, split focus, 14 prism modes, diffusion, bloom, halation, streaks, grain, flare, smudges and scratches).
- **Gaussian effects & transitions**: radial Gaussian wave reveals with drifting particles, motion blur, and `crossfade`, `wipe`, `iris`, `mask`, `zoom`, `warp` and landmark-guided `morph` transitions.
- **Supported models**: Blitz `splat`, `ray-global`, `ray-sorted`, `ellipsoid`, and static 3D `.ply`.
- **Shared CLI**: `edit-capabilities`, `edit-catalog`, `edit-validate`, `edit-preview`, `edit-render`, `edit-frame`, `edit-set-shot`, `edit-motion`, `edit-import-camera` and `edit-interactive`.

**Limits**:
- Landmark-guided morph transitions operate in 2D image space.
- Optical and finishing controls are native GPU approximations.
- Shared-export verification covers one primary 4D scene per render.
- Automatic music editing and cut-aligned sound effects are not built in.

## Troubleshooting

**TensorRT engine cache.** UFM, RoMa v2 and LoMa TensorRT engines are built locally for your GPU, driver and TensorRT version, then cached under `%LOCALAPPDATA%\Blitz\trt-cache` (or `--ufm-trt-cache` / `BLITZ_UFM_TRT_CACHE` / `--loma-trt-cache`). If your GPU, driver or TensorRT version changes, delete the `*.engine` files in the cache folder to rebuild. If an engine fails to load, UFM falls back to PyTorch.

**8 GB VRAM and WDDM paging.** On Windows, over-committed VRAM silently spills to system memory and slows runs sharply.
- Close other GPU-heavy apps and leave ~1 GB VRAM free.
- For dense reconstruction, use `--preset 560` (UFM) or `--roma-setting fast` (RoMa v2), and lower `--feature-cache-mib` (default 512).
- For training, lower `--cap`, or enable explicit host paging with `--offload-adam 1 --offload-gaussians 1 --temporal-window N` (or `BLITZ_AUTO_OFFLOAD=1`).

**Hugging Face cache corruption.** If an interrupted download leaves a 0-byte `config.json`, run `python tools/download_models.py` for the affected model to detect and repair it, or delete its folder under `%USERPROFILE%\.cache\huggingface\hub` (`HF_HOME`). See [MODELS.md](MODELS.md).

**Python / FFmpeg / COLMAP not found.** Standard MP4/H.264 probing, audio decoding, visual motion, still extraction, and video encoding run natively via **Windows Media Foundation** with no FFmpeg required. For reconstruction (Python 3.11, CUDA PyTorch, COLMAP, and non-gated models), click **Set up tools → Install Reconstruction Engine** in the desktop app or run `engine\blitz-cli.exe setup` (`--check` inspects current status). No PowerShell, `winget`, or admin rights are required.
