<p align="center">
  <img src="docs/images/blitz-logo.svg" alt="Blitz logo" width="64" height="64" />
</p>

<h1 align="center">Blitz</h1>

<p align="center">
  Reconstruct, edit, and render dynamic <strong>4D scenes</strong> from multi-camera video on a single NVIDIA GPU.
</p>

<p align="center">
  <a href="../../releases/latest"><strong>Download Latest Release (Windows x64)</strong></a> ·
  <a href="docs/GUIDE.md">Guide</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/MODELS.md">Models</a>
</p>

<p align="center">
  <img src="docs/images/blitz-grid-v3.gif" alt="Blitz 4D scene and effects preview" width="500" />
</p>

- **Pipeline**: Sync → Dense Reconstruction (RoMa v2 / UFM TensorRT) → Initialisation → Training → Render / Edit.
- **Renderers**: `splat` (default), `ray-global`, `ray-sorted`, and `ellipsoid`.
- **Optics & editing**: Keyframed camera moves, retiming, 69 optical profiles, 32 finishing controls, wave reveals, and GPU transitions.

## Quick start

**Release:** Download `Blitz-<tag>-windows-x64.zip` from [Releases](../../releases/latest), extract it, and run `blitz.exe`. Video I/O uses **Windows Media Foundation** natively (no FFmpeg required), and neural reconstruction (**SAM** masking, **LoMa-B128** poses, and **RoMa v2** dense matching) runs natively in C++ via **ONNX Runtime GPU / TensorRT** (no Python or PyTorch required once ONNX models are fetched via **Set up tools** or `engine\blitz-cli.exe setup`).

**Build from source** (Windows 10/11 x64, CUDA 12.8, VS 2022, CMake 3.24+, Ninja):

```bat
cmake --preset windows-cuda
cmake --build --preset windows-cuda
build\windows-cuda\blitz.exe
```

Optional reconstruction models: `python tools/download_models.py --all` (see [docs/MODELS.md](docs/MODELS.md)).

## Docs

[Guide & CLI](docs/GUIDE.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md) · [Contributing](CONTRIBUTING.md) · [Notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md)

## License

[GPL-3.0](LICENSE). Third-party components and model weights keep their own licences. · [Sponsor](https://github.com/sponsors/DamaniMC)
