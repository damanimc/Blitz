#!/usr/bin/env python3
"""Prefetch and verify pretrained model weights used by Blitz.

Examples:
    python tools/download_models.py --list
    python tools/download_models.py ufm-refine-560 loma-b128 sam-vit-base
    python tools/download_models.py --all --dest <models-dir>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request


@dataclass(frozen=True)
class Asset:
    filename: str
    url: str
    size: int | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "hf", "models_dir", "torch_hub", "manual"
    description: str
    vendor_url: str
    license: str
    hf_repo: str | None = None
    subdir: str = ""
    assets: tuple[Asset, ...] = ()
    default_group: bool = False


HF_BASE = "https://huggingface.co/{repo}/resolve/main/{filename}"


def _hf_asset(repo: str, filename: str, size: int | None = None, sha256: str | None = None) -> Asset:
    return Asset(filename=filename, url=HF_BASE.format(repo=repo, filename=filename), size=size, sha256=sha256)


MODELS: dict[str, ModelSpec] = {
    "ufm-refine-560": ModelSpec(
        name="ufm-refine-560",
        kind="hf",
        description="UFM-Refine 560x420 dense matcher (default timed dense stage)",
        vendor_url="https://huggingface.co/infinity1096/UFM-Refine",
        license="CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
        hf_repo="infinity1096/UFM-Refine",
        subdir="ufm-refine-560",
        assets=(
            _hf_asset("infinity1096/UFM-Refine", "config.json", size=3318),
            _hf_asset(
                "infinity1096/UFM-Refine",
                "model.safetensors",
                size=1911127408,
                sha256="ccddd553551a6dc8298bef0f2e9227a70d9ebd4b1d3537bc8b132dd673c625d5",
            ),
        ),
        default_group=True,
    ),
    "ufm-refine-980": ModelSpec(
        name="ufm-refine-980",
        kind="hf",
        description="UFM-Refine 980x644 high-resolution dense matcher",
        vendor_url="https://huggingface.co/infinity1096/UFM-Refine-980",
        license="CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
        hf_repo="infinity1096/UFM-Refine-980",
        subdir="ufm-refine-980",
        assets=(
            _hf_asset("infinity1096/UFM-Refine-980", "config.json", size=3353),
            _hf_asset(
                "infinity1096/UFM-Refine-980",
                "model.safetensors",
                size=1911126288,
                sha256="a85616fc4218cb19026702ec03fee0add4bc532a31ea7b5ebb5f2af756fb852e",
            ),
        ),
    ),
    "ufm-base": ModelSpec(
        name="ufm-base",
        kind="hf",
        description="UFM-Base 560 checkpoint (optional)",
        vendor_url="https://huggingface.co/infinity1096/UFM-Base",
        license="CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
        hf_repo="infinity1096/UFM-Base",
        subdir="ufm-base",
        assets=(
            _hf_asset("infinity1096/UFM-Base", "config.json", size=2926),
            _hf_asset(
                "infinity1096/UFM-Base",
                "model.safetensors",
                size=1713090876,
                sha256="b11d1c27bb39edd59b95df365f1754d1500af14fdf40940f4826436a4a55fce6",
            ),
        ),
    ),
    "romav2": ModelSpec(
        name="romav2",
        kind="models_dir",
        description="RoMa v2 dense matcher / ConvNet refiner",
        vendor_url="https://github.com/Parskatt/RoMaV2",
        license="MIT (RoMaV2 code); optional DINOv3 backbone has a custom Meta license",
        assets=(
            Asset(
                filename="romav2.pt",
                url="https://github.com/Parskatt/RoMaV2/releases/download/weights/romav2.pt",
                size=1095860824,
                sha256="3516ccdbbd8eb89d50dfc0bc4562ccdcc2c60b7908e1819d5aae0cbe1bf979bc",
            ),
        ),
    ),
    "loma-b128": ModelSpec(
        name="loma-b128",
        kind="models_dir",
        description="LoMa-B128 PyTorch pose matcher (default --method loma-torch)",
        vendor_url="https://github.com/davnords/LoMa",
        license="MIT (LoMa) + Apache-2.0 (LightGlue)",
        subdir="LoMa",
        assets=(
            Asset(
                filename="loma_B128.pth",
                url="https://github.com/davnords/storage/releases/download/loma/loma_B128.pth",
                size=127498077,
                sha256="b509cb295b543e6eae37dea76185e805c4e87ff7e35e0a84cad301be1b5984fc",
            ),
        ),
        default_group=True,
    ),
    "loma-onnx": ModelSpec(
        name="loma-onnx",
        kind="models_dir",
        description="LoMa-B128 ONNX models for COLMAP >= 4.2 (--method loma)",
        vendor_url="https://github.com/davnords/LoMa",
        license="MIT (LoMa) + Apache-2.0 (LightGlue)",
        subdir="LoMa",
        assets=(
            Asset(
                filename="loma_detector.onnx",
                url="https://github.com/davnords/storage/releases/download/loma/loma_detector.onnx",
                size=26187830,
                sha256="b6af99c5e730034ac9b675d1ebe05d0679af4569a3c26f10a6a50f91e02dc512",
            ),
            Asset(
                filename="loma_descriptor_dedode_b.onnx",
                url="https://github.com/davnords/storage/releases/download/loma/loma_descriptor_dedode_b.onnx",
                size=53782693,
                sha256="82660a364299013618fe649092ebc4f617559f6a77e1ab5a3412be62a47ddc2d",
            ),
            Asset(
                filename="loma_matcher_B128.onnx",
                url="https://github.com/davnords/storage/releases/download/loma/loma_matcher_B128.onnx",
                size=48430237,
                sha256="e71ad490d13713374433a7ef99a7b4f4877d09338e40f347b7e64cc90150ee16",
            ),
        ),
    ),
    "dad": ModelSpec(
        name="dad",
        kind="models_dir",
        description="DaD keypoint detector (standalone LoMa fallback)",
        vendor_url="https://github.com/Parskatt/dad",
        license="MIT",
        subdir="LoMa",
        assets=(
            Asset(
                filename="dad.pth",
                url="https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth",
                size=26075286,
            ),
        ),
    ),
    "dinov2-vitl14": ModelSpec(
        name="dinov2-vitl14",
        kind="torch_hub",
        description="DINOv2 ViT-L/14 backbone weights (torch hub cache)",
        vendor_url="https://github.com/facebookresearch/dinov2",
        license="Apache-2.0",
        assets=(
            Asset(
                filename="dinov2_vitl14_pretrain.pth",
                url="https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
                size=1217586395,
            ),
        ),
    ),
    "sam-vit-base": ModelSpec(
        name="sam-vit-base",
        kind="hf",
        description="Segment Anything ViT-Base (masking)",
        vendor_url="https://huggingface.co/facebook/sam-vit-base",
        license="Apache-2.0",
        hf_repo="facebook/sam-vit-base",
        subdir="sam-vit-base",
        assets=(
            _hf_asset("facebook/sam-vit-base", "config.json", size=6566),
            _hf_asset("facebook/sam-vit-base", "preprocessor_config.json", size=466),
            _hf_asset(
                "facebook/sam-vit-base",
                "model.safetensors",
                size=374979480,
                sha256="892c410e496344e527255ccdcb2cb7244a609acb5389c7c4fdba1288f861c579",
            ),
        ),
        default_group=True,
    ),
    "deeplabv3-resnet101": ModelSpec(
        name="deeplabv3-resnet101",
        kind="torch_hub",
        description="DeepLabV3-ResNet101 person segmentation (torchvision)",
        vendor_url="https://github.com/pytorch/vision",
        license="BSD-3-Clause (code); COCO weights license unverified",
        assets=(
            Asset(
                filename="deeplabv3_resnet101_coco-586e9e4e.pth",
                url="https://download.pytorch.org/models/deeplabv3_resnet101_coco-586e9e4e.pth",
                size=244545539,
            ),
        ),
        default_group=True,
    ),
    "dinov3-vitl16": ModelSpec(
        name="dinov3-vitl16",
        kind="manual",
        description="DINOv3 ViT-L/16 backbone (gated — manual download required)",
        vendor_url="https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m",
        license="Custom DINOv3 License (gated on Hugging Face)",
    ),
}


def default_blitz_models_dir() -> Path:
    env_dir = os.environ.get("BLITZ_MODELS_DIR")
    if env_dir:
        return Path(env_dir)
    appdata = os.environ.get("BLITZ_APPDATA")
    if appdata:
        return Path(appdata) / "models"
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "Blitz" / "models"
    return Path.home() / ".cache" / "blitz" / "models"


def default_torch_hub_checkpoints() -> Path:
    torch_home = os.environ.get("TORCH_HOME")
    base = Path(torch_home) if torch_home else (Path.home() / ".cache" / "torch")
    return base / "hub" / "checkpoints"


def default_hf_hub_cache() -> Path:
    hf_hub = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_hub:
        return Path(hf_hub)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_file(path: Path, asset: Asset, *, check_hash: bool) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    actual_size = path.stat().st_size
    if actual_size == 0:
        return False, "0-byte corrupt file"
    if asset.size is not None and actual_size != asset.size:
        return False, f"size mismatch ({actual_size} != {asset.size})"
    if check_hash and asset.sha256:
        digest = _sha256(path)
        if digest.lower() != asset.sha256.lower():
            return False, f"sha256 mismatch ({digest[:12]}... != {asset.sha256[:12]}...)"
    return True, "ok"


def repair_hf_zero_byte_configs(hf_repo: str) -> int:
    """Detect and remove corrupted 0-byte config.json files in the Hugging Face cache."""
    cache_root = default_hf_hub_cache()
    repo_dir = cache_root / f"models--{hf_repo.replace('/', '--')}"
    removed = 0
    if not repo_dir.is_dir():
        return 0
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir():
        for snap in snapshots.iterdir():
            cfg = snap / "config.json"
            if cfg.is_file() or cfg.is_symlink():
                try:
                    target = cfg.resolve(strict=False)
                    if not target.is_file() or target.stat().st_size == 0:
                        print(f"Repairing corrupted 0-byte HF cache entry: {cfg}", flush=True)
                        cfg.unlink(missing_ok=True)
                        if target != cfg and target.is_file() and target.stat().st_size == 0:
                            target.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    cfg.unlink(missing_ok=True)
                    removed += 1
    return removed


def _download_file(url: str, dst: Path, expected_size: int | None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "blitz-download-models/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = expected_size or int(resp.headers.get("Content-Length") or 0)
            written = 0
            last_pct = -1
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if total > 0:
                    pct = int(100 * written / total)
                    if pct >= last_pct + 10 or written == total:
                        print(f"  {dst.name}: {pct:3d}% ({written / 1024**2:.1f} MiB)", flush=True)
                        last_pct = pct
    except (urllib.error.URLError, OSError):
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)


def _fetch_hf_into_cache(spec: ModelSpec, *, check_hash: bool, force: bool) -> None:
    assert spec.hf_repo is not None
    repaired = repair_hf_zero_byte_configs(spec.hf_repo)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to populate the HF cache for '{spec.name}'. "
            "Install it (`pip install huggingface_hub`) or pass --dest DIR."
        ) from exc

    force_dl = force or (repaired > 0)
    for asset in spec.assets:
        path = Path(
            hf_hub_download(
                repo_id=spec.hf_repo,
                filename=asset.filename,
                force_download=force_dl,
            )
        )
        ok, reason = _verify_file(path, asset, check_hash=check_hash)
        if not ok:
            print(f"  Re-downloading {spec.hf_repo}/{asset.filename} ({reason})...", flush=True)
            path = Path(
                hf_hub_download(
                    repo_id=spec.hf_repo,
                    filename=asset.filename,
                    force_download=True,
                )
            )
            ok, reason = _verify_file(path, asset, check_hash=check_hash)
            if not ok:
                raise RuntimeError(f"Verification failed for {spec.hf_repo}/{asset.filename}: {reason}")
        print(f"  Verified {spec.hf_repo}/{asset.filename} -> {path}", flush=True)


def _fetch_direct(spec: ModelSpec, target_dir: Path, *, check_hash: bool, force: bool) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for asset in spec.assets:
        dst = target_dir / asset.filename
        if not force:
            ok, reason = _verify_file(dst, asset, check_hash=check_hash)
            if ok:
                print(f"  Up to date: {dst}", flush=True)
                continue
            if dst.exists():
                print(f"  Repairing {dst} ({reason})...", flush=True)
                dst.unlink(missing_ok=True)
        print(f"  Downloading {asset.url}", flush=True)
        _download_file(asset.url, dst, asset.size)
        ok, reason = _verify_file(dst, asset, check_hash=check_hash)
        if not ok:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"Verification failed for {dst}: {reason}")
        print(f"  Saved {dst}", flush=True)


def _fmt_size(spec: ModelSpec) -> str:
    total = sum(a.size for a in spec.assets if a.size is not None)
    if total == 0:
        return "manual"
    if total >= 1024**3:
        return f"{total / 1024**3:.2f} GiB"
    return f"{total / 1024**2:.0f} MiB"


def list_models() -> None:
    print(f"{'Name':20s} {'Size':10s} {'Cache/Kind':12s} {'License':40s} Description")
    print("-" * 112)
    for spec in MODELS.values():
        print(f"{spec.name:20s} {_fmt_size(spec):10s} {spec.kind:12s} {spec.license[:40]:40s} {spec.description}")


def download_one(spec: ModelSpec, dest: Path | None, *, check_hash: bool, force: bool) -> None:
    print(f"[{spec.name}] {spec.description}", flush=True)
    print(f"  Source : {spec.vendor_url}", flush=True)
    print(f"  License: {spec.license}", flush=True)
    if spec.kind == "manual":
        print(
            f"  Action : Manual download required (gated model). Accept terms at {spec.vendor_url}.",
            flush=True,
        )
        return
    if dest is not None:
        sub = dest / spec.subdir if spec.subdir else dest
        if spec.kind == "torch_hub":
            sub = dest / "torch" / "hub" / "checkpoints"
        _fetch_direct(spec, sub, check_hash=check_hash, force=force)
        return
    if spec.kind == "hf":
        _fetch_hf_into_cache(spec, check_hash=check_hash, force=force)
    elif spec.kind == "models_dir":
        base = default_blitz_models_dir()
        _fetch_direct(spec, base / spec.subdir if spec.subdir else base, check_hash=check_hash, force=force)
    elif spec.kind == "torch_hub":
        _fetch_direct(spec, default_torch_hub_checkpoints(), check_hash=check_hash, force=force)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="Model names to download (see --list)")
    parser.add_argument("--list", action="store_true", help="List available models, sizes, and licenses")
    parser.add_argument("--all", action="store_true", help="Download all non-gated models")
    parser.add_argument("--dest", type=Path, default=None, help="Save files into a custom directory (offline bundle)")
    parser.add_argument("--no-hash", action="store_true", help="Skip SHA-256 verification (still verifies size)")
    parser.add_argument("--force", action="store_true", help="Re-download even if present and valid")
    args = parser.parse_args(argv)

    if args.list:
        list_models()
        return 0

    if args.all:
        selected = [spec for spec in MODELS.values() if spec.kind != "manual"]
    elif args.models:
        unknown = [m for m in args.models if m not in MODELS]
        if unknown:
            parser.error(f"Unknown model(s): {', '.join(unknown)}. Run with --list to see valid names.")
        selected = [MODELS[m] for m in args.models]
    else:
        parser.print_help()
        return 1

    if args.dest is not None:
        args.dest.mkdir(parents=True, exist_ok=True)
    for spec in selected:
        try:
            download_one(spec, args.dest, check_hash=not args.no_hash, force=args.force)
        except Exception as exc:
            print(f"ERROR downloading '{spec.name}': {exc}", file=sys.stderr, flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
