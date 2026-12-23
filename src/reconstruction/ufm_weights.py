"""Load complete local UFM checkpoints without initializing disposable weights."""
import json
from pathlib import Path
from threading import Lock, get_ident
from unittest.mock import patch

import torch
from safetensors import safe_open


_hub_lock = Lock()


def _local_model(model_type, directory):
    config = json.loads((directory/"config.json").read_text(encoding="utf-8"))
    with _hub_lock:
        load_hub = torch.hub.load
        owner = get_ident()

        def load_backbone(repo, name, *args, **kwargs):
            if get_ident() == owner and repo == "facebookresearch/dinov2":
                kwargs["pretrained"] = False
            return load_hub(repo,name,*args,**kwargs)

        with torch.device("meta"), patch.object(torch.hub,"load",load_backbone):
            model = model_type(**config)

    expected = model.state_dict(keep_vars=True)
    with safe_open(directory/"model.safetensors",framework="pt",device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        if keys - expected.keys():
            raise ValueError("Unexpected weights in the local checkpoint")
        tensors = {name:checkpoint.get_tensor(name) for name in keys}
        aliases = checkpoint.metadata() or {}
        for name, parameter in expected.items():
            if name not in tensors:
                alias = aliases.get(name)
                if alias not in keys or parameter is not expected[alias]:
                    raise ValueError(f"Missing weight {name}")
                tensors[name] = tensors[alias]
            if parameter.dtype != tensors[name].dtype or parameter.shape != tensors[name].shape:
                raise ValueError(f"Incompatible weight {name}")
        model.load_state_dict(tensors,strict=True,assign=True)
    if any(value.is_meta for value in model.buffers()):
        raise ValueError("Model has runtime buffers outside its checkpoint")
    return model.eval()


def _ufm_hint(reference):
    ref = str(reference)
    if "980" in ref:
        return (
            "UFM-Refine (980)",
            "https://huggingface.co/infinity1096/UFM-Refine-980",
            "CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
            "python tools/download_models.py ufm-refine-980",
        )
    if "UFM-Base" in ref or "base" in ref.lower():
        return (
            "UFM-Base",
            "https://huggingface.co/infinity1096/UFM-Base",
            "CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
            "python tools/download_models.py ufm-base",
        )
    return (
        "UFM-Refine (560)",
        "https://huggingface.co/infinity1096/UFM-Refine",
        "CC BY-NC 4.0 (HF card) / CC BY-NC-SA 4.0 (upstream README); non-commercial",
        "python tools/download_models.py ufm-refine-560",
    )


def load_ufm(model_type, reference, *, local_files_only=False):
    directory = Path(reference)
    if not directory.is_dir():
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(str(reference),"config.json")
        if isinstance(cached,str):
            directory = Path(cached).parent

    cfg_path = directory / "config.json"
    weights_path = directory / "model.safetensors"
    if cfg_path.is_file() and cfg_path.stat().st_size == 0:
        name, url, lic, cmd = _ufm_hint(reference)
        raise FileNotFoundError(
            f"Corrupted 0-byte config.json found for {name} in '{directory}'. "
            f"Repair and re-download with: {cmd}\n"
            f"Source: {url}\nLicense: {lic}"
        )
    if cfg_path.is_file() and weights_path.is_file():
        try:
            model = _local_model(model_type,directory)
        except (TypeError, ValueError, NotImplementedError, RuntimeError) as error:
            reason = str(error).partition("\n")[0] or type(error).__name__
            print(f"Using standard UFM loader for {directory.name}: {reason}",flush=True)
        else:
            print("Loaded complete UFM safetensors without pretrained backbone initialization",flush=True)
            return model
    try:
        return model_type.from_pretrained(str(reference),local_files_only=local_files_only).eval()
    except Exception as error:
        name, url, lic, cmd = _ufm_hint(reference)
        raise RuntimeError(
            f"Unable to load {name} weights from '{reference}': {error}\n"
            f"Source: {url}\nLicense: {lic}\nDownload/repair command: {cmd}"
        ) from error

