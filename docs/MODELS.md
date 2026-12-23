# Models & Weights

Blitz itself contains no pretrained weights. Every model listed below is either downloaded automatically by its upstream library on first use or fetched explicitly into a local folder/cache with [`tools/download_models.py`](../tools/download_models.py).

> **Review licenses before commercial use.** Several reconstruction models carry non-commercial or custom license terms (notably UFM checkpoints and Meta's DINOv3).

## Model Catalog

| Model | Stage & CLI / UI Flag | Vendor | Source URL / Repo ID | Weight License | Download | Default Cache / Location | Override Env Var / Flag | Approx. Size |
|---|---|---|---|---|---|---|---|---|
| **UFM-Refine (560)** | Dense matching (default timed `--method ufm --preset 560`) | UniFlowMatch / infinity1096 | [`infinity1096/UFM-Refine`](https://huggingface.co/infinity1096/UFM-Refine) | Non-commercial: **CC BY-NC 4.0** (HF card) / **CC BY-NC-SA 4.0** (upstream README) | Auto via Hugging Face Hub (or `tools/download_models.py ufm-refine-560`) | `%HF_HOME%/hub/models--infinity1096--UFM-Refine` | `--ufm-weights DIR`, `environment.json` `ufm_weights_560` | ~1.78 GiB (`model.safetensors`) |
| **UFM-Refine (980)** | Dense matching (`--method ufm --preset 980`) | UniFlowMatch / infinity1096 | [`infinity1096/UFM-Refine-980`](https://huggingface.co/infinity1096/UFM-Refine-980) | Non-commercial: **CC BY-NC 4.0** (HF card) / **CC BY-NC-SA 4.0** (upstream README) | Auto via Hugging Face Hub (or `tools/download_models.py ufm-refine-980`) | `%HF_HOME%/hub/models--infinity1096--UFM-Refine-980` | `--ufm-weights DIR`, `environment.json` `ufm_weights` | ~1.78 GiB (`model.safetensors`) |
| **UFM-Base (560)** | Optional upstream base checkpoint (not default in Blitz CLI) | UniFlowMatch / infinity1096 | [`infinity1096/UFM-Base`](https://huggingface.co/infinity1096/UFM-Base) | Non-commercial: **CC BY-NC 4.0** (HF card) / **CC BY-NC-SA 4.0** (upstream README) | Manual / `tools/download_models.py ufm-base` | `%HF_HOME%/hub/models--infinity1096--UFM-Base` | `--ufm-weights DIR` | ~1.60 GiB (`model.safetensors`) |
| **RoMa v2** | Dense matching / refinement (`--method roma`, `--roma-refine 1`) | Parskatt (Johan Edstedt) | [`Parskatt/RoMaV2` (`weights/romav2.pt`)](https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt) | **MIT** (RoMaV2 code); backbone **DINOv3** uses a custom Meta license (below) | User / `tools/download_models.py romav2` | `%LOCALAPPDATA%/Blitz/models/romav2.pt` | `BLITZ_ROMA_WEIGHTS`, `BLITZ_MODELS_DIR` | ~1.02 GiB |
| **DINOv3 ViT-L/16** | Optional RoMa v2 descriptor backbone (`dinov3_vitl16`) | Meta AI | [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | **Custom DINOv3 License** (gated, manual acceptance required) | **User must download manually** (accept license on HF) | Local folder passed to RoMa v2 config | RoMa v2 `descriptor.weights_path` | ~1.13 GiB |
| **LoMa-B128 (PyTorch)** | Camera poses (`--method loma-torch`, default pose matcher) | davnords (David Nordström) | [`davnords/storage` (`loma/loma_B128.pth`)](https://github.com/davnords/storage/releases/download/loma/loma_B128.pth) | **MIT** (LoMa code) + **Apache-2.0** (LightGlue matcher); upstream also offers commercial-only-dataset weights in the same release | User / `tools/download_models.py loma-b128` | `%LOCALAPPDATA%/Blitz/models/LoMa/loma_B128.pth` | `--loma-weights FILE`, `BLITZ_LOMA_WEIGHTS`, `BLITZ_MODELS_DIR` | ~122 MiB |
| **LoMa-B128 (ONNX)** | Camera poses (`--method loma`, requires ONNX-enabled COLMAP >= 4.2) | davnords | [`loma_detector.onnx`](https://github.com/davnords/storage/releases/download/loma/loma_detector.onnx), [`loma_descriptor_dedode_b.onnx`](https://github.com/davnords/storage/releases/download/loma/loma_descriptor_dedode_b.onnx), [`loma_matcher_B128.onnx`](https://github.com/davnords/storage/releases/download/loma/loma_matcher_B128.onnx) | **MIT** (LoMa) + **Apache-2.0** (LightGlue); verify dataset terms for non-`commercial_*` weights (`unverified` individually) | User / `tools/download_models.py loma-onnx` | `%LOCALAPPDATA%/Blitz/models/LoMa/` | `--loma-models DIR` | ~122 MiB total |
| **DaD detector** | Standalone LoMa detector fallback (skipped when loading full `loma_B128.pth`) | Parskatt | [`Parskatt/dad` (`v0.1.0/dad.pth`)](https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth) | **MIT** (repo LICENSE) | User / `tools/download_models.py dad` | `%LOCALAPPDATA%/Blitz/models/LoMa/dad.pth` | `BLITZ_MODELS_DIR` | ~25 MiB |
| **DeDoDe descriptor** | Standalone LoMa descriptor fallback (skipped when loading full `loma_B128.pth`) | Parskatt | [`Parskatt/DeDoDe` (`dedode_descriptor_B.pth`)](https://github.com/Parskatt/DeDoDe/releases/download/dedode_pretrained_models/dedode_descriptor_B.pth) | **MIT** (repo LICENSE) | Auto via `torch.hub` if invoked standalone | `%TORCH_HOME%/hub/checkpoints/` | `TORCH_HOME` | ~52 MiB |
| **DINOv2 ViT-L/14** | Backbone architecture/weights referenced by UFM, RoMa v2 (`dinov2_vitl14`), and LoMa/DeDoDe-G | Meta AI | [`facebookresearch/dinov2` (`dinov2_vitl14_pretrain.pth`)](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) | **Apache-2.0** (code and weights) | Auto via `torch.hub` (UFM local safetensors load skips downloading pretrained weights) | `%TORCH_HOME%/hub/checkpoints/` & `%TORCH_HOME%/hub/facebookresearch_dinov2_main` | `TORCH_HOME` | ~1.13 GiB |
| **SAM ViT-Base** | Masking (`remove_background.py --model sam_auto\|sam`, `sam_prompt.py`) | Meta AI | [`facebook/sam-vit-base`](https://huggingface.co/facebook/sam-vit-base) | **Apache-2.0** | Auto via Hugging Face Hub for `remove_background.py` (or `tools/download_models.py sam-vit-base`); `sam_prompt.py` requires local folder | `%HF_HOME%/hub/models--facebook--sam-vit-base` | `--sam-model DIR` (`remove_background.py`), positional `model` arg (`sam_prompt.py`) | ~358 MiB (`model.safetensors`) |
| **SAM 2.1 Hiera Large** | Optional external mask model (not wired as default CLI flag) | Meta AI | [`facebook/sam2.1-hiera-large`](https://huggingface.co/facebook/sam2.1-hiera-large) | **Apache-2.0** | User (manual HF download if used externally) | `%HF_HOME%/hub/models--facebook--sam2.1-hiera-large` | — | ~856 MiB (`model.safetensors`) |
| **DeepLabV3-ResNet101** | Masking (`remove_background.py --model deeplabv3\|sam_auto` guide & fallback) | PyTorch / torchvision | [`download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth`](https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth) | **BSD-3-Clause** (torchvision code); COCO pretrained weight license `unverified` | Auto via `torchvision` (or `tools/download_models.py deeplabv3-resnet101`) | `%TORCH_HOME%/hub/checkpoints/deeplabv3_resnet101_coco-586e9e4e.pth` | `TORCH_HOME` | ~233 MiB |
| **MediaPipe SelfieSegmentation** | Fast CPU masking (`remove_background.py --model mediapipe`) | Google AI Edge | Bundled with Python package `mediapipe` (`model_selection=1`) | **Apache-2.0** (MediaPipe repo LICENSE) | Auto with `pip install mediapipe` | Inside `mediapipe` package site-packages | — | bundled |

> **LightGlue**: LoMa's matcher is derived from [`cvg/LightGlue`](https://github.com/cvg/LightGlue) (**Apache-2.0**). Blitz does not download separate `cvg/LightGlue` `.pth` checkpoints; the weights live inside `loma_B128.pth` / `loma_matcher_B128.onnx`.

## Quick Prefetch

List all supported models, sizes, and licenses:

```powershell
python tools/download_models.py --list
```

Download the recommended reconstruction set (UFM-Refine 560, LoMa-B128 PyTorch, DeepLabV3, SAM ViT-Base):

```powershell
python tools/download_models.py ufm-refine-560 loma-b128 deeplabv3-resnet101 sam-vit-base
```

Download everything non-gated (verifies sizes and SHA-256 checksums where upstream provides them):

```powershell
python tools/download_models.py --all
```

Save into a custom directory (useful for offline/air-gapped transfer):

```powershell
python tools/download_models.py --all --dest <models-dir>
```

## Offline & Air-Gapped Installs

1. On an online machine, run:
   ```powershell
   python tools/download_models.py ufm-refine-560 ufm-refine-980 romav2 loma-b128 loma-onnx sam-vit-base deeplabv3-resnet101 --dest <portable-models-dir>
   ```
2. Copy `<portable-models-dir>` to the offline machine.
3. Point Blitz at the local folders using environment variables or CLI flags:
   - `BLITZ_MODELS_DIR=<portable-models-dir>` (searched for `romav2.pt` and `LoMa/*`)
   - `BLITZ_ROMA_WEIGHTS=<portable-models-dir>\romav2.pt`
   - `BLITZ_LOMA_WEIGHTS=<portable-models-dir>\LoMa\loma_B128.pth`
   - `--ufm-weights <portable-models-dir>\ufm-refine-560` (and/or `--ufm-weights <portable-models-dir>\ufm-refine-980`)
   - `--loma-weights <portable-models-dir>\LoMa\loma_B128.pth`
   - `--loma-models <portable-models-dir>\LoMa`
   - `--sam-model <portable-models-dir>\sam-vit-base`
   - `TORCH_HOME=<portable-models-dir>\torch` (so `deeplabv3_resnet101_coco-586e9e4e.pth` and `dinov2_vitl14_pretrain.pth` resolve offline)
   - `HF_HUB_OFFLINE=1` to prevent accidental network requests.
4. When a UFM folder contains both `config.json` and `model.safetensors`, `src/reconstruction/ufm_weights.py` loads directly onto meta tensors without initializing or downloading DINOv2 pretrained weights.

## Repairing Hugging Face Cache Corruption

Interrupted downloads can leave a 0-byte `config.json` (or partial `model.safetensors`) inside the Hugging Face Hub cache. Running `tools/download_models.py` for the affected model (for example `python tools/download_models.py ufm-refine-560`) automatically detects 0-byte `config.json` files or size/SHA-256 mismatches, removes the broken file, and re-downloads it cleanly.

## TensorRT Engine Cache

TensorRT `.engine` files are **compiled locally for your exact GPU architecture (e.g. `sm86`) and TensorRT version (e.g. `trt10.13.0.35`)**. They are **never downloaded** from the internet and are not portable across different GPU architectures or TensorRT versions.

- Default cache directory: `%LOCALAPPDATA%\Blitz\trt-cache` (overridable via `BLITZ_UFM_TRT_CACHE`, `--ufm-trt-cache`, `--loma-trt-cache`, or `environment.json` `trt_cache`).
- On first run with `tensorrt` + `onnx` installed, Blitz **automatically builds and caches all 4 UFM TensorRT engines** (`ufm-enc-dinov2l`, `ufm-unet`, `ufm-info`, `ufm-heads2`) for your exact GPU and TensorRT version into `%LOCALAPPDATA%\Blitz\trt-cache` (opt out with `BLITZ_UFM_TRT_AUTO_BUILD=0`). If `tensorrt`/`onnx` are unavailable or an engine build fails, Blitz falls back cleanly to PyTorch UFM.
- **RoMa v2** also auto-builds and caches local TensorRT FP16/BF16 engines (`roma-refiner-v1/` under `%LOCALAPPDATA%\Blitz\trt-cache`) for its `ConvRefiner` backbones, `FineFeatures`/VGG19 (with fused projection), matcher, and DINOv3 backbone via `src/reconstruction/roma_trt.py` (opt out with `BLITZ_ROMA_TRT=0`, override with `BLITZ_ROMA_TRT_CACHE`). If `tensorrt` or `onnx` is unavailable, RoMa v2 falls back cleanly to PyTorch CUDA.
- If a cached engine does not match your GPU/TRT version, Blitz safely falls back to PyTorch execution.
- Never commit or redistribute `.engine` or `.onnx` files generated in your cache.

## Restricted & Non-Commercial Licenses

Users must review and accept each upstream license before using the corresponding weights:

- **UFM-Base / UFM-Refine / UFM-Refine-980** (`infinity1096/UFM-*`): **Non-commercial only** — Hugging Face model cards declare `cc-by-nc-4.0`, while the upstream `UniFlowMatch/UFM` README notes `CC BY-NC-SA 4.0` inherited from training datasets. The UFM source code itself is BSD-3-Clause.
- **DINOv3 ViT-L/16** (`facebook/dinov3-vitl16-pretrain-lvd1689m`): **Gated custom license** (Meta DINOv3 License Agreement). You must request access and accept terms on Hugging Face before downloading.
- **LoMa weights** (`davnords/storage` release `loma`): The LoMa repository code is MIT and the LightGlue matcher is Apache-2.0. The upstream release provides both standard checkpoints (`loma_B128.pth`, ONNX files) and `commercial_*` checkpoints trained only on commercially licensed datasets — verify which checkpoint fits your use case.
- **RoMa v2** (`Parskatt/RoMaV2`): Code is MIT; using the `dinov3_vitl16` descriptor subjects that component to the DINOv3 License above.
