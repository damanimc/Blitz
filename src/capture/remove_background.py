"""Automatic multi-camera background removal producing native Blitz FNV-1a masks.

Supports four segmentation backends:
  - sam_auto  : Automatic subject detection (DeepLabV3) -> tight box/point prompts -> local/HF SAM
                (falls back gracefully to DeepLabV3 if SAM weights are unavailable).
  - sam       : Segment Anything (local Transformers folder or HuggingFace cache) with center/auto prompts.
  - deeplabv3 : Fast CUDA DeepLabV3-ResNet101 person segmentation (torchvision).
  - mediapipe : Ultra-fast CPU MediaPipe SelfieSegmentation.

Masks are saved as single-channel 8-bit PNGs (255 = keep foreground, 0 = remove background)
using the exact 64-bit FNV-1a path hash as blitz::frame_mask_path() so Dense, Init, Train,
and the interactive MaskEditor all share the exact same mask files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def fnv1a_frame_mask_path(mask_folder: Path, image_path: Path) -> Path:
    """Exact Python mirror of C++ blitz::frame_mask_path(folder, image)."""
    abs_img = Path(os.path.normpath(str(image_path.resolve())))
    abs_parent = Path(os.path.normpath(str(mask_folder.resolve().parent)))
    try:
        rel = abs_img.relative_to(abs_parent)
        identity = rel.as_posix()
    except ValueError:
        identity = abs_img.as_posix()

    key = 14695981039346656037
    mask64 = 0xFFFFFFFFFFFFFFFF
    for ch in identity.lower():
        key ^= ord(ch) & 0xFFFF
        key = (key * 1099511628211) & mask64
    return mask_folder / f"{key:016x}.png"


def collect_target_images(source: Path) -> list[Path]:
    """Collect image paths from either a Blitz dataset manifest/archive or an images/frames folder."""
    if source.is_dir():
        imgs = [p for p in sorted(source.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        return imgs

    # Dataset manifest (.json / .blitzdata / .bin)
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        from dense_archive import load_dataset_header
        doc, _, _ = load_dataset_header(source, include_records=False)
        base = source.parent
        paths = []
        seen = set()
        for v in doc.get("views", []):
            rel = v.get("image")
            if not rel:
                continue
            p = (base / rel).resolve()
            if p.is_file() and p not in seen:
                seen.add(p)
                paths.append(p)
        if paths:
            return paths
    except Exception:
        pass

    # Fallback: plain JSON with views[].image
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
        base = source.parent
        return [(base / v["image"]).resolve() for v in doc.get("views", []) if v.get("image")]
    except Exception as exc:
        raise RuntimeError(f"Unable to read source images from {source}: {exc}") from exc


def postprocess_mask(
    prob: np.ndarray,
    threshold: float,
    dilate_px: int,
    fill_holes: bool,
    keep_largest: bool,
    invert: bool,
) -> np.ndarray:
    """Convert [H, W] float probability map in [0, 1] to clean uint8 {0, 255} binary mask."""
    binary = (prob >= threshold).astype(np.uint8) * 255

    if fill_holes and binary.any():
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
        # Flood-fill exterior to seal interior holes
        h, w = binary.shape
        flood = binary.copy()
        ff_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        binary = cv2.bitwise_or(binary, holes)

    if keep_largest and binary.any():
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_id = 1 + int(np.argmax(areas))
            binary = np.where(labels == best_id, np.uint8(255), np.uint8(0))

    if dilate_px != 0:
        r = abs(int(dilate_px))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        if dilate_px > 0:
            binary = cv2.dilate(binary, k, iterations=1)
        else:
            binary = cv2.erode(binary, k, iterations=1)

    if invert:
        binary = 255 - binary

    # Never write an all-zero mask (Blitz requires >= 1 valid pixel per frame)
    if not binary.any():
        binary[:, :] = 255
    return binary


class Segmenter:
    def __init__(self, backend: str, sam_model: Path | None, device_arg: str):
        self.backend = backend
        self.sam_model_path = sam_model
        self.device = device_arg
        self._deeplab = None
        self._deeplab_tfm = None
        self._sam_model = None
        self._sam_proc = None
        self._mp_seg = None
        self._init_models()

    def _init_models(self):
        if self.backend == "mediapipe":
            try:
                import mediapipe as mp
                self._mp_seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to load MediaPipe SelfieSegmentation ({exc}).\n"
                    "Source: https://github.com/google-ai-edge/mediapipe (bundled with the `mediapipe` package)\n"
                    "License: Apache-2.0\n"
                    "Install command: pip install mediapipe"
                ) from exc
            print("Mask: Loaded MediaPipe SelfieSegmentation (CPU)", flush=True)
            return

        import torch
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if self.backend in ("deeplabv3", "sam_auto"):
            try:
                from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights
                weights = DeepLabV3_ResNet101_Weights.DEFAULT
                self._deeplab_tfm = weights.transforms()
                self._deeplab = deeplabv3_resnet101(weights=weights).eval().to(self.device)
            except Exception as exc:
                raise RuntimeError(
                    f"Unable to load DeepLabV3-ResNet101 weights ({exc}).\n"
                    "Source: https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth\n"
                    "License: BSD-3-Clause (torchvision code); COCO weights license unverified\n"
                    "Download command: python tools/download_models.py deeplabv3-resnet101"
                ) from exc
            print(f"Mask: Loaded DeepLabV3-ResNet101 on {self.device}", flush=True)

        if self.backend in ("sam", "sam_auto"):
            try:
                from transformers import SamModel, SamProcessor
                model_ref = str(self.sam_model_path) if (self.sam_model_path and self.sam_model_path.is_dir()) else "facebook/sam-vit-base"
                local_only = bool(self.sam_model_path and self.sam_model_path.is_dir())
                self._sam_proc = SamProcessor.from_pretrained(model_ref, local_files_only=local_only)
                self._sam_model = SamModel.from_pretrained(model_ref, local_files_only=local_only).to(self.device).eval()
                print(f"Mask: Loaded SAM ({model_ref}) on {self.device}", flush=True)
            except Exception as exc:
                if self.backend == "sam_auto" and self._deeplab is not None:
                    print(f"Mask: SAM weights unavailable ({exc}); falling back to DeepLabV3-ResNet101.", flush=True)
                    self.backend = "deeplabv3"
                else:
                    raise RuntimeError(
                        f"Unable to load SAM ViT-Base model ({exc}).\n"
                        "Source: https://huggingface.co/facebook/sam-vit-base\n"
                        "License: Apache-2.0\n"
                        "Download command: python tools/download_models.py sam-vit-base\n"
                        "Or pass --sam-model DIR, or switch to DeepLabV3-ResNet101 / MediaPipe."
                    ) from exc

    def _deeplab_prob(self, rgb_u8: np.ndarray) -> np.ndarray:
        import torch
        h, w = rgb_u8.shape[:2]
        inp = self._deeplab_tfm(Image.fromarray(rgb_u8)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self._deeplab(inp)["out"][0]
            probs = torch.softmax(logits, dim=0)[15].float().cpu().numpy()  # COCO class 15 = person
        if probs.shape != (h, w):
            probs = cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)
        return probs

    def _sam_prob(self, rgb_u8: np.ndarray, guide_prob: np.ndarray | None) -> np.ndarray:
        import torch
        h, w = rgb_u8.shape[:2]
        pil_img = Image.fromarray(rgb_u8)
        prompts: dict = {}

        if guide_prob is not None and (guide_prob >= 0.40).any():
            ys, xs = np.nonzero(guide_prob >= 0.40)
            pad_x = max(8, int(0.03 * w))
            pad_y = max(8, int(0.03 * h))
            x0, x1 = max(0, int(xs.min()) - pad_x), min(w - 1, int(xs.max()) + pad_x)
            y0, y1 = max(0, int(ys.min()) - pad_y), min(h - 1, int(ys.max()) + pad_y)
            prompts["input_boxes"] = [[[float(x0), float(y0), float(x1), float(y1)]]]
            # Add confident interior foreground point
            cy, cx = int(np.median(ys)), int(np.median(xs))
            prompts["input_points"] = [[[float(cx), float(cy)]]]
            prompts["input_labels"] = [[1]]
        else:
            # Pure SAM fallback prompt: centered foreground point
            prompts["input_points"] = [[[float(w) * 0.5, float(h) * 0.5]]]
            prompts["input_labels"] = [[1]]

        inputs = self._sam_proc(images=pil_img, **prompts, return_tensors="pt")
        orig_sizes = inputs.pop("original_sizes")
        reshaped_sizes = inputs.pop("reshaped_input_sizes", None)
        with torch.inference_mode():
            out = self._sam_model(**inputs.to(self.device))
            best = int(out.iou_scores[0, 0].argmax())
            low_res = out.pred_masks[:, :, best : best + 1].cpu()
            sizes = (orig_sizes,) if reshaped_sizes is None else (orig_sizes, reshaped_sizes)
            prob_t = torch.sigmoid(
                self._sam_proc.image_processor.post_process_masks(low_res, *sizes, binarize=False)[0][0, 0]
            )
            return prob_t.float().numpy()

    def predict(self, rgb_u8: np.ndarray) -> np.ndarray:
        if self.backend == "mediapipe":
            res = self._mp_seg.process(rgb_u8)
            if res.segmentation_mask is None:
                return np.ones(rgb_u8.shape[:2], dtype=np.float32)
            return res.segmentation_mask.astype(np.float32)

        if self.backend == "deeplabv3":
            return self._deeplab_prob(rgb_u8)

        if self.backend == "sam":
            return self._sam_prob(rgb_u8, guide_prob=None)

        # sam_auto: DeepLabV3 auto-box + SAM crisp silhouette
        guide = self._deeplab_prob(rgb_u8)
        if not (guide >= 0.35).any():
            return guide
        return self._sam_prob(rgb_u8, guide_prob=guide)


def write_mask_png(dst: Path, mask_u8: np.ndarray):
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", mask_u8)
    if not ok:
        raise RuntimeError(f"Failed to encode mask PNG {dst}")
    tmp = dst.with_suffix(".tmp.png")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dataset manifest (.json/.blitzdata/.bin) or frames directory")
    parser.add_argument("output_folder", type=Path, help="Destination Blitz mask folder (FNV-1a hashed PNGs)")
    parser.add_argument("--model", choices=("sam_auto", "sam", "deeplabv3", "mediapipe"), default="sam_auto")
    parser.add_argument("--sam-model", type=Path, default=None, help="Optional local Transformers SAM directory")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--dilate", type=int, default=4, help="Dilate (>0) or erode (<0) mask edge in pixels")
    parser.add_argument("--fill-holes", type=int, choices=(0, 1), default=1)
    parser.add_argument("--keep-largest", type=int, choices=(0, 1), default=0)
    parser.add_argument("--invert", type=int, choices=(0, 1), default=0)
    parser.add_argument("--stride", type=int, default=1, help="Run inference every Nth frame and reuse for in-betweens")
    parser.add_argument("--overwrite", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()

    started = time.perf_counter()
    images = collect_target_images(args.source)
    if not images:
        raise SystemExit(f"Mask: No images found in {args.source}")

    args.output_folder.mkdir(parents=True, exist_ok=True)
    seg = Segmenter(args.model, args.sam_model, args.device)
    stride = max(1, int(args.stride))
    total = len(images)
    fg_ratios: list[float] = []
    last_mask: np.ndarray | None = None
    last_shape: tuple[int, int] | None = None

    print(f"Mask: Segmenting {total} frame(s) with {seg.backend} -> {args.output_folder}", flush=True)
    for idx, img_path in enumerate(images):
        dst = fnv1a_frame_mask_path(args.output_folder, img_path)
        if not args.overwrite and dst.is_file():
            if (idx + 1) % 25 == 0 or idx + 1 == total:
                print(f"Mask frame {idx + 1}/{total}", flush=True)
            continue

        bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Cannot decode image {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        if stride > 1 and (idx % stride != 0) and last_mask is not None and last_shape == (h, w):
            mask_u8 = last_mask
        else:
            prob = seg.predict(rgb)
            mask_u8 = postprocess_mask(
                prob,
                threshold=float(args.threshold),
                dilate_px=int(args.dilate),
                fill_holes=bool(args.fill_holes),
                keep_largest=bool(args.keep_largest),
                invert=bool(args.invert),
            )
            last_mask = mask_u8
            last_shape = (h, w)

        write_mask_png(dst, mask_u8)
        fg_ratios.append(float(np.mean(mask_u8 > 0)))

        if idx == 0 or (idx + 1) % 10 == 0 or idx + 1 == total:
            print(f"Mask frame {idx + 1}/{total}", flush=True)

    avg_fg = 100.0 * float(np.mean(fg_ratios)) if fg_ratios else 100.0
    elapsed = time.perf_counter() - started
    print(
        f"Mask complete: {total} frame(s) in {elapsed:.1f}s | "
        f"avg foreground kept: {avg_fg:.1f}% (~{100.0 - avg_fg:.1f}% background removed)",
        flush=True,
    )


if __name__ == "__main__":
    main()
