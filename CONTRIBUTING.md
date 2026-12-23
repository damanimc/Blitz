# Contributing to Blitz

Thank you for your interest in contributing. This document covers building, testing, style conventions and what to include in a pull request.

## Before you start

- Blitz targets **Windows 10/11 x64** with **CUDA**.
- Blitz is released under the [GNU General Public License v3.0](LICENSE). Do not add third-party code without recording its licence and copyright notice in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Building

Open an **x64 Native Tools Command Prompt for VS 2022** with CMake 3.24+, Ninja and CUDA Toolkit 12.8 on `PATH`:

```bat
cmake --preset windows-cuda
cmake --build --preset windows-cuda
```

- The default preset builds Release for compute capabilities **`75;86;89;120`** (RTX 20 / 30 / 40 / 50-series). Override with `-DCMAKE_CUDA_ARCHITECTURES=<cc>` for a faster single-GPU build.
- Pass `-DBLITZ_DESKTOP=OFF` for a CLI-only build.
- To test the packaged layout:

  ```bat
  cmake --install build/windows-cuda --prefix dist/Blitz
  ```

- If you edit Python files under `src/reconstruction/` (or other engine Python files), re-run the build or install step so `build/windows-cuda/engine/` stays in sync.

## Running tests

Run the full CTest suite with the preset:

```bat
ctest --preset windows-cuda
```

Useful targeted checks:

- **Repository privacy check (required for every PR)**:

  ```bat
  python tests/repository_privacy.py
  ```

  This fails if any machine-specific absolute path (such as a user folder, drive letter or UNC path) appears in shareable repository files.

- **Defaults sync check**:

  ```bat
  python tests/defaults_sync.py
  ```

- **Python syntax check** for any modified Python file:

  ```bat
  python -m py_compile path\to\file.py
  ```

- **Single CTest target**:

  ```bat
  ctest --preset windows-cuda -R <test-name>
  ```

Some tests require the built binaries, a CUDA GPU, or optional tools such as FFmpeg. Note in your PR description if a test could not run in your environment.

**Current test baseline:**
- `camera_metadata`, `loma_database`, and `colmap_cached_warp` skip automatically unless optional external tools/datasets (ExifTool, COLMAP, LoMa weights) are installed.
- **Known failure**: `checkpoint_recovery` (`check_paged_adam`) currently fails when `--ppisp-train 1` (the default) because resumed runs diverge slightly on `scene.ply` (`dense == cached`, while `resumed` differs). With `--ppisp-train 0`, `dense == cached == resumed` byte-for-byte. Do not weaken this test; it is tracked as a known issue.

**Python environment for reconstruction / masking tests:**
Install a CUDA-enabled PyTorch wheel, then run `pip install -r requirements-reconstruction.txt` in Python 3.11.

## Code style

- Match the style and structure of the surrounding file.
- Keep edits focused on the task: do not reformat unrelated code or mix refactors with bug fixes.
- **C++ / CUDA**: follow the existing formatting, `blitz` namespace, and RAII patterns. Avoid adding warnings and do not break Release builds under MSVC + `nvcc`.
- **Python**: keep modules compatible with Python 3.10+ (3.11 is the recommended reconstruction environment). Fail with clear, actionable error messages rather than bare tracebacks when optional dependencies or model weights are missing.
- **Docs**: keep every documented CLI command and flag in sync with `blitz-cli --help` and `src/cli/main.cpp`. Do not hard-code machine-specific paths.
- **Vendored code**: keep third-party code isolated under `src/**/vendor/<name>/` with its upstream `LICENSE*` file and update [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Pull request expectations

1. Keep PRs small and focused on one change.
2. Describe **what** changed, **why**, and **how you tested it** (include GPU model and VRAM if relevant to performance or memory changes).
3. For performance changes, report before/after numbers on the same scene and hardware, and note any quality impact (for example held-out PSNR).
4. Do not commit build outputs (`build/`, `dist/`), temporary files (`tmp/`), TensorRT engines (`*.engine`), ONNX exports, model weights, logs, or personal benchmark datasets.
5. Make sure `python tests/repository_privacy.py` and the relevant `ctest --preset windows-cuda` tests pass.
6. Update documentation (`README.md`, `CHANGELOG.md`, `docs/MODELS.md`, or `THIRD_PARTY_NOTICES.md`) when user-visible behaviour, CLI flags, models or dependencies change.
