"""Cached TensorRT FP16/BF16 execution for RoMa v2 ConvRefiners, FineFeatures, matcher, and DINOv3.

Self-contained Blitz port using local per-GPU TensorRT engine caching (never downloaded).
Disable with BLITZ_ROMA_TRT=0. Override cache dir with BLITZ_ROMA_TRT_CACHE or BLITZ_TRT_CACHE.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


_TRT = None
_TRT_CHECKED = False
_TRT_TO_TORCH = None
_STREAM_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def import_trt():
    global _TRT, _TRT_CHECKED
    if _TRT_CHECKED:
        return _TRT
    _TRT_CHECKED = True
    try:
        if hasattr(os, "add_dll_directory"):
            try:
                import tensorrt_libs

                libs_dir = Path(tensorrt_libs.__file__).resolve().parent
                if libs_dir.is_dir():
                    os.add_dll_directory(str(libs_dir))
            except Exception:
                pass
        try:
            import tensorrt as trt
        except ImportError:
            import tensorrt_bindings as trt
        _TRT = trt
    except Exception:
        _TRT = None
    return _TRT


def available() -> bool:
    return import_trt() is not None and torch.cuda.is_available()


def _cache_dir(subdir: str = "roma-refiner-v1") -> Path:
    custom = os.environ.get("BLITZ_ROMA_TRT_CACHE")
    if custom:
        return Path(custom)
    shared = os.environ.get("BLITZ_TRT_CACHE") or os.environ.get("BLITZ_UFM_TRT_CACHE")
    if shared:
        return Path(shared) / subdir
    appdata = os.environ.get("BLITZ_APPDATA") or (
        str(Path(os.environ["LOCALAPPDATA"]) / "Blitz") if os.environ.get("LOCALAPPDATA") else None
    )
    if appdata:
        return Path(appdata) / "trt-cache" / subdir
    return Path.home() / ".cache" / "blitz" / "trt-cache" / subdir


def _trt_dtype_to_torch(trt, dt):
    global _TRT_TO_TORCH
    if _TRT_TO_TORCH is None:
        _TRT_TO_TORCH = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.bool: torch.bool,
        }
        if hasattr(trt, "bfloat16"):
            _TRT_TO_TORCH[trt.bfloat16] = torch.bfloat16
    return _TRT_TO_TORCH[dt]


def _module_digest(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    params = list(module.parameters())
    if params:
        for p in (params[0], params[len(params) // 2], params[-1]):
            arr = p.detach().float().cpu().numpy()
            h.update(arr.ravel()[:4096].tobytes())
    return h.hexdigest()[:16]


def _weights_digest(refiner) -> str:
    h = hashlib.sha256()
    for param in (refiner.block1.conv_depthwise.weight, refiner.warp_head.weight, refiner.confidence_head.weight):
        h.update(param.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def _fold_bn(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d):
    w = conv.weight.detach().double().cpu().numpy()
    b = (
        conv.bias.detach().double().cpu().numpy()
        if conv.bias is not None
        else np.zeros(conv.out_channels, dtype=np.float64)
    )
    mean = bn.running_mean.detach().double().cpu().numpy()
    var = bn.running_var.detach().double().cpu().numpy()
    gamma = bn.weight.detach().double().cpu().numpy()
    beta = bn.bias.detach().double().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = (w * scale.reshape(-1, 1, 1, 1)).astype(np.float32)
    b_folded = ((b - mean) * scale + beta).astype(np.float32)
    return np.ascontiguousarray(w_folded), np.ascontiguousarray(b_folded)


class _SharedExecutionContext:
    def __init__(self, engine, trt):
        self.context = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        self.required_bytes = int(engine.device_memory_size_v2)
        self.workspace = None

    def __getattr__(self, name):
        return getattr(self.context, name)

    def execute_async_v3(self, stream):
        device = torch.cuda.current_device()
        key = (device, int(stream))
        workspace = _STREAM_WORKSPACES.get(key)
        if workspace is None or workspace.numel() < max(1, self.required_bytes):
            workspace = torch.empty(max(1, self.required_bytes), device=device, dtype=torch.uint8)
            _STREAM_WORKSPACES[key] = workspace
        self.workspace = workspace
        self.context.set_device_memory(workspace.data_ptr(), workspace.numel())
        return self.context.execute_async_v3(stream)


def _create_execution_context(engine):
    if os.environ.get("BLITZ_ROMA_SHARED_TRT_WORKSPACE", "1") == "0":
        return engine.create_execution_context()
    trt = import_trt()
    if hasattr(trt, "ExecutionContextAllocationStrategy") and hasattr(engine, "device_memory_size_v2"):
        return _SharedExecutionContext(engine, trt)
    return engine.create_execution_context()


class OnnxTrtEngine:
    """Export a PyTorch module via ONNX once, then build and cache a TensorRT FP16/BF16 engine."""

    def __init__(
        self,
        module: torch.nn.Module,
        sample_inputs: tuple[torch.Tensor, ...],
        input_names: Sequence[str],
        output_names: Sequence[str],
        cache_subdir: str,
        tag: str,
        *,
        precision: str = "fp16",
        dynamic_batch: tuple[int, int, int] | None = None,
        opset: int = 17,
        workspace_mb: int = 1024,
        fp32_outputs: bool = True,
    ):
        trt = import_trt()
        if trt is None:
            raise RuntimeError("TensorRT is not installed")
        self.trt = trt
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        self.dynamic_batch = dynamic_batch
        major, minor = torch.cuda.get_device_capability()
        if precision == "bf16" and (major < 8 or not hasattr(trt.BuilderFlag, "BF16")):
            precision = "fp16"
        self.precision = precision
        root = _cache_dir(cache_subdir)
        root.mkdir(parents=True, exist_ok=True)
        digest = _module_digest(module)
        batch_tag = f"b{dynamic_batch[0]}-{dynamic_batch[2]}" if dynamic_batch else f"b{sample_inputs[0].shape[0]}"
        self.engine_path = root / f"{tag}-{batch_tag}-{precision}-sm{major}{minor}-trt{trt.__version__}-{digest}.engine"
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        raw = self._load_or_build(module, sample_inputs, logger, opset, workspace_mb, fp32_outputs)
        torch.cuda.empty_cache()
        self.engine = runtime.deserialize_cuda_engine(raw)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self.context = _create_execution_context(self.engine)
        self.input_dtypes = {n: _trt_dtype_to_torch(trt, self.engine.get_tensor_dtype(n)) for n in self.input_names}
        self.output_dtypes = {n: _trt_dtype_to_torch(trt, self.engine.get_tensor_dtype(n)) for n in self.output_names}

    def _load_or_build(self, module, sample_inputs, logger, opset, workspace_mb, fp32_outputs) -> bytes:
        if self.engine_path.is_file():
            try:
                raw = self.engine_path.read_bytes()
                if raw:
                    return raw
            except OSError:
                pass
        if os.environ.get("BLITZ_ROMA_TRT_CACHE_ONLY", "0") == "1":
            raise FileNotFoundError(f"No readable cached TensorRT engine: {self.engine_path}")
        trt = self.trt
        with tempfile.TemporaryDirectory(prefix="blitz_roma_trt_") as tmpdir:
            onnx_path = Path(tmpdir) / "model.onnx"
            dynamic_axes = (
                {n: {0: "batch"} for n in (*self.input_names, *self.output_names)}
                if self.dynamic_batch is not None
                else None
            )
            with torch.inference_mode():
                torch.onnx.export(
                    module,
                    sample_inputs,
                    str(onnx_path),
                    input_names=self.input_names,
                    output_names=self.output_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=opset,
                    do_constant_folding=True,
                )
            torch.cuda.empty_cache()
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx_path)):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errors))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_mb) << 20)
            if self.precision == "bf16":
                config.set_flag(trt.BuilderFlag.BF16)
            elif self.precision == "fp16":
                config.set_flag(trt.BuilderFlag.FP16)
            if self.dynamic_batch is not None:
                min_b, opt_b, max_b = self.dynamic_batch
                profile = builder.create_optimization_profile()
                for name, tensor in zip(self.input_names, sample_inputs):
                    tail = tuple(int(s) for s in tensor.shape[1:])
                    profile.set_shape(name, (min_b, *tail), (opt_b, *tail), (max_b, *tail))
                config.add_optimization_profile(profile)
            if fp32_outputs:
                for i in range(network.num_outputs):
                    network.get_output(i).dtype = trt.float32
            print(f"Building cached RoMa TensorRT engine ({self.engine_path.name})...", flush=True)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError(f"TensorRT engine build returned None for {self.engine_path.name}")
            raw = bytes(serialized)
        tmp = self.engine_path.with_suffix(".tmp.engine")
        try:
            tmp.write_bytes(raw)
            tmp.replace(self.engine_path)
        except OSError:
            tmp.unlink(missing_ok=True)
        return raw

    @torch.inference_mode()
    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        device = inputs[0].device
        kept = []
        for name, tensor in zip(self.input_names, inputs):
            t = tensor.to(device=device, dtype=self.input_dtypes[name]).contiguous()
            kept.append(t)
            if self.dynamic_batch is not None:
                self.context.set_input_shape(name, tuple(t.shape))
            self.context.set_tensor_address(name, t.data_ptr())
        outputs = []
        for name in self.output_names:
            shape = tuple(int(d) for d in self.context.get_tensor_shape(name))
            out = torch.empty(shape, device=device, dtype=self.output_dtypes[name])
            outputs.append(out)
            self.context.set_tensor_address(name, out.data_ptr())
        stream = torch.cuda.current_stream(device).cuda_stream
        if not self.context.execute_async_v3(stream):
            raise RuntimeError(f"TensorRT execution failed for {self.engine_path.name}")
        return tuple(outputs)


class TrtRefinerEngine:
    def __init__(
        self,
        refiner,
        batch: int,
        height: int,
        width: int,
        precision: str = "fp16",
        dynamic_batch: tuple[int, int, int] | None = None,
    ):
        trt = import_trt()
        if trt is None:
            raise RuntimeError("TensorRT is not installed")
        self.trt = trt
        self.dynamic_batch = tuple(int(v) for v in dynamic_batch) if dynamic_batch is not None else None
        self.batch = int(batch)
        self.max_batch = self.dynamic_batch[2] if self.dynamic_batch is not None else self.batch
        self.channels = int(refiner.hidden_dim)
        self.height = int(height)
        self.width = int(width)
        major, minor = torch.cuda.get_device_capability()
        self.precision = "fp16" if (precision == "bf16" and major < 8) else precision
        cache_root = _cache_dir()
        cache_root.mkdir(parents=True, exist_ok=True)
        digest = _weights_digest(refiner)
        batch_tag = f"b{self.dynamic_batch[0]}-{self.dynamic_batch[2]}" if self.dynamic_batch is not None else f"b{self.batch}"
        self.engine_path = cache_root / (
            f"refiner-p{refiner.cfg.patch_size}-{batch_tag}-{self.height}x{self.width}"
            f"-{self.precision}-sm{major}{minor}-trt{trt.__version__}-{digest}.engine"
        )
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        engine_bytes = self._load_or_build(refiner, logger)
        torch.cuda.empty_cache()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT refiner engine: {self.engine_path}")
        self.context = _create_execution_context(self.engine)
        self.input_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.output = (
            None
            if self.dynamic_batch is not None
            else torch.empty((self.batch, 6, self.height, self.width), device="cuda", dtype=torch.float32)
        )
        self._batch_outputs: dict[int, torch.Tensor] = {}

    def _load_or_build(self, refiner, logger) -> bytes:
        if self.engine_path.is_file():
            try:
                raw = self.engine_path.read_bytes()
                if raw:
                    return raw
            except OSError:
                pass
        if os.environ.get("BLITZ_ROMA_TRT_CACHE_ONLY", "0") == "1":
            raise FileNotFoundError(f"No readable cached TensorRT engine: {self.engine_path}")
        trt = self.trt
        torch.cuda.empty_cache()
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
        if self.precision == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
            config.set_flag(trt.BuilderFlag.BF16)
            in_type = trt.bfloat16
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            in_type = trt.float16
        if self.dynamic_batch is not None:
            min_b, opt_b, max_b = self.dynamic_batch
            x = network.add_input("d", in_type, (-1, self.channels, self.height, self.width))
            profile = builder.create_optimization_profile()
            profile.set_shape(
                "d",
                (min_b, self.channels, self.height, self.width),
                (opt_b, self.channels, self.height, self.width),
                (max_b, self.channels, self.height, self.width),
            )
            config.add_optimization_profile(profile)
        else:
            x = network.add_input("d", in_type, (self.batch, self.channels, self.height, self.width))
        keep_weights = []
        for block in [refiner.block1, *list(refiner.hidden_blocks)]:
            dw = block.conv_depthwise
            w_dw, b_dw = _fold_bn(dw, block.norm)
            keep_weights.extend((w_dw, b_dw))
            layer_dw = network.add_convolution_nd(
                x, dw.out_channels, dw.kernel_size, trt.Weights(w_dw), trt.Weights(b_dw)
            )
            layer_dw.padding_nd = dw.padding
            layer_dw.num_groups = dw.groups
            act = network.add_activation(layer_dw.get_output(0), trt.ActivationType.RELU)
            pw = block.conv_pointwise
            w_pw = np.ascontiguousarray(pw.weight.detach().float().cpu().numpy())
            b_pw = np.ascontiguousarray(
                pw.bias.detach().float().cpu().numpy()
                if pw.bias is not None
                else np.zeros(pw.out_channels, dtype=np.float32)
            )
            keep_weights.extend((w_pw, b_pw))
            layer_pw = network.add_convolution_nd(
                act.get_output(0), pw.out_channels, pw.kernel_size, trt.Weights(w_pw), trt.Weights(b_pw)
            )
            x = layer_pw.get_output(0)
        w_head = np.ascontiguousarray(
            torch.cat((refiner.warp_head.weight, refiner.confidence_head.weight), dim=0).detach().float().cpu().numpy()
        )
        b_head = np.ascontiguousarray(
            torch.cat((refiner.warp_head.bias, refiner.confidence_head.bias), dim=0).detach().float().cpu().numpy()
        )
        keep_weights.extend((w_head, b_head))
        head = network.add_convolution_nd(x, 6, (1, 1), trt.Weights(w_head), trt.Weights(b_head))
        out = head.get_output(0)
        out.name = "prediction"
        out.dtype = trt.float32
        network.mark_output(out)
        print(f"Building cached RoMa refiner engine ({self.engine_path.name})...", flush=True)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT refiner engine build returned None")
        raw = bytes(serialized)
        tmp = self.engine_path.with_suffix(".tmp.engine")
        try:
            tmp.write_bytes(raw)
            tmp.replace(self.engine_path)
        except OSError:
            tmp.unlink(missing_ok=True)
        return raw

    @torch.inference_mode()
    def __call__(self, d: torch.Tensor) -> torch.Tensor:
        b = int(d.shape[0])
        inp_all = d if (d.dtype == self.input_dtype and d.is_contiguous()) else d.to(dtype=self.input_dtype).contiguous()
        stream = torch.cuda.current_stream(inp_all.device).cuda_stream
        if self.dynamic_batch is not None:
            if b <= self.max_batch:
                self.context.set_input_shape("d", (b, self.channels, self.height, self.width))
                out = self._batch_outputs.get(b)
                if out is None:
                    out = torch.empty((b, 6, self.height, self.width), device=inp_all.device, dtype=torch.float32)
                    self._batch_outputs[b] = out
                self.context.set_tensor_address("d", inp_all.data_ptr())
                self.context.set_tensor_address("prediction", out.data_ptr())
                if not self.context.execute_async_v3(stream):
                    raise RuntimeError("TensorRT dynamic-batch refiner execution failed")
                return out
            out = torch.empty((b, 6, self.height, self.width), device=inp_all.device, dtype=torch.float32)
            for start in range(0, b, self.max_batch):
                chunk = inp_all[start : start + self.max_batch]
                cb = int(chunk.shape[0])
                self.context.set_input_shape("d", (cb, self.channels, self.height, self.width))
                dst = out[start : start + cb]
                self.context.set_tensor_address("d", chunk.data_ptr())
                self.context.set_tensor_address("prediction", dst.data_ptr())
                if not self.context.execute_async_v3(stream):
                    raise RuntimeError("TensorRT dynamic-batch refiner execution failed")
            return out
        if b == self.batch:
            self.context.set_tensor_address("d", inp_all.data_ptr())
            self.context.set_tensor_address("prediction", self.output.data_ptr())
            if not self.context.execute_async_v3(stream):
                raise RuntimeError("TensorRT refiner execution failed")
            return self.output
        out = torch.empty((b, 6, self.height, self.width), device=inp_all.device, dtype=torch.float32)
        for i in range(b):
            self.context.set_tensor_address("d", inp_all[i : i + 1].data_ptr())
            self.context.set_tensor_address("prediction", out[i : i + 1].data_ptr())
            if not self.context.execute_async_v3(stream):
                raise RuntimeError("TensorRT refiner execution failed")
        return out


class TrtFineFeaturesEngine:
    def __init__(self, vgg, height: int, width: int, precision: str = "fp16", batch: int = 1, refiners=None):
        trt = import_trt()
        if trt is None:
            raise RuntimeError("TensorRT is not installed")
        self.trt = trt
        self.batch = int(batch)
        self.height = int(height)
        self.width = int(width)
        self.fused_proj = refiners is not None
        major, minor = torch.cuda.get_device_capability()
        self.precision = "fp16" if (precision == "bf16" and major < 8) else precision
        cache_root = _cache_dir()
        cache_root.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        for layer in vgg.layers:
            if isinstance(layer, torch.nn.Conv2d):
                h.update(layer.weight.detach().float().cpu().numpy().tobytes())
                break
        for layer in reversed(list(vgg.layers)):
            if isinstance(layer, torch.nn.Conv2d):
                h.update(layer.weight.detach().float().cpu().numpy().tobytes())
                break
        if self.fused_proj:
            for key in sorted(refiners.keys(), key=int):
                h.update(refiners[key].proj.weight.detach().float().cpu().numpy().tobytes())
                if refiners[key].proj.bias is not None:
                    h.update(refiners[key].proj.bias.detach().float().cpu().numpy().tobytes())
        digest = h.hexdigest()[:16]
        batch_tag = f"-b{self.batch}" if self.batch > 1 else ""
        prefix = "finefeat-proj" if self.fused_proj else "finefeat"
        self.engine_path = cache_root / (
            f"{prefix}{batch_tag}-{self.height}x{self.width}"
            f"-{self.precision}-sm{major}{minor}-trt{trt.__version__}-{digest}.engine"
        )
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        self.out_specs = []
        scale = 1
        out_ch = 3
        for layer in vgg.layers:
            if isinstance(layer, torch.nn.Conv2d):
                out_ch = layer.out_channels
            elif isinstance(layer, torch.nn.MaxPool2d):
                spec_ch = int(refiners[str(scale)].cfg.proj_dim) if (self.fused_proj and str(scale) in refiners) else out_ch
                self.out_specs.append((scale, spec_ch, self.height // scale, self.width // scale))
                scale *= 2
        self.out_prefix = "p" if self.fused_proj else "f"
        engine_bytes = self._load_or_build(vgg, logger, refiners=refiners)
        torch.cuda.empty_cache()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT FineFeatures engine: {self.engine_path}")
        self.context = _create_execution_context(self.engine)
        self.dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.outputs = None

    def _load_or_build(self, vgg, logger, *, refiners=None) -> bytes:
        if self.engine_path.is_file():
            try:
                raw = self.engine_path.read_bytes()
                if raw:
                    return raw
            except OSError:
                pass
        if os.environ.get("BLITZ_ROMA_TRT_CACHE_ONLY", "0") == "1":
            raise FileNotFoundError(f"No readable cached TensorRT engine: {self.engine_path}")
        trt = self.trt
        torch.cuda.empty_cache()
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
        if self.precision == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
            config.set_flag(trt.BuilderFlag.BF16)
            io_type = trt.bfloat16
        else:
            config.set_flag(trt.BuilderFlag.FP16)
            io_type = trt.float16
        x = network.add_input("image", io_type, (self.batch, 3, self.height, self.width))
        keep_weights = []
        layers = list(vgg.layers)
        idx = 0
        scale = 1
        max_scale = self.out_specs[-1][0]
        while idx < len(layers):
            layer = layers[idx]
            if isinstance(layer, torch.nn.Conv2d):
                if idx + 1 < len(layers) and isinstance(layers[idx + 1], torch.nn.BatchNorm2d):
                    w, b = _fold_bn(layer, layers[idx + 1])
                    idx += 2
                else:
                    w = np.ascontiguousarray(layer.weight.detach().float().cpu().numpy())
                    b = np.ascontiguousarray(
                        layer.bias.detach().float().cpu().numpy()
                        if layer.bias is not None
                        else np.zeros(layer.out_channels, dtype=np.float32)
                    )
                    idx += 1
                keep_weights.extend((w, b))
                conv = network.add_convolution_nd(
                    x, layer.out_channels, layer.kernel_size, trt.Weights(w), trt.Weights(b)
                )
                conv.padding_nd = layer.padding
                conv.stride_nd = layer.stride
                x = conv.get_output(0)
            elif isinstance(layer, torch.nn.ReLU):
                x = network.add_activation(x, trt.ActivationType.RELU).get_output(0)
                idx += 1
            elif isinstance(layer, torch.nn.MaxPool2d):
                if self.fused_proj and str(scale) in refiners:
                    proj = refiners[str(scale)].proj
                    w_p = np.ascontiguousarray(
                        proj.weight.detach().float().cpu().numpy().reshape(proj.out_features, proj.in_features, 1, 1)
                    )
                    b_p = np.ascontiguousarray(
                        proj.bias.detach().float().cpu().numpy()
                        if proj.bias is not None
                        else np.zeros(proj.out_features, dtype=np.float32)
                    )
                    keep_weights.extend((w_p, b_p))
                    out_t = network.add_convolution_nd(
                        x, proj.out_features, (1, 1), trt.Weights(w_p), trt.Weights(b_p)
                    ).get_output(0)
                else:
                    out_t = x
                out_t.name = f"{self.out_prefix}{scale}"
                out_t.dtype = io_type
                network.mark_output(out_t)
                if scale < max_scale:
                    ks = (layer.kernel_size, layer.kernel_size) if isinstance(layer.kernel_size, int) else layer.kernel_size
                    st = (layer.stride, layer.stride) if isinstance(layer.stride, int) else layer.stride
                    pool = network.add_pooling_nd(x, trt.PoolingType.MAX, ks)
                    pool.stride_nd = st
                    x = pool.get_output(0)
                scale *= 2
                idx += 1
            else:
                raise RuntimeError(f"Unsupported FineFeatures layer for TRT: {type(layer)}")
        print(f"Building cached RoMa fine-features engine ({self.engine_path.name})...", flush=True)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT FineFeatures engine build returned None")
        raw = bytes(serialized)
        tmp = self.engine_path.with_suffix(".tmp.engine")
        try:
            tmp.write_bytes(raw)
            tmp.replace(self.engine_path)
        except OSError:
            tmp.unlink(missing_ok=True)
        return raw

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> dict[int, torch.Tensor] | None:
        b = int(x.shape[0])
        inp_all = x if (x.dtype == self.dtype and x.is_contiguous()) else x.to(dtype=self.dtype).contiguous()
        stream = torch.cuda.current_stream(inp_all.device).cuda_stream
        if b == self.batch:
            if self.batch == 1:
                if self.outputs is None:
                    self.outputs = {
                        scale: torch.empty((1, ch, sh, sw), device=inp_all.device, dtype=self.dtype)
                        for scale, ch, sh, sw in self.out_specs
                    }
                self.context.set_tensor_address("image", inp_all.data_ptr())
                for scale, buf in self.outputs.items():
                    self.context.set_tensor_address(f"{self.out_prefix}{scale}", buf.data_ptr())
                if not self.context.execute_async_v3(stream):
                    raise RuntimeError("TensorRT FineFeatures execution failed")
                return {scale: buf.permute(0, 2, 3, 1).contiguous() for scale, buf in self.outputs.items()}
            outs = {
                scale: torch.empty((self.batch, ch, sh, sw), device=inp_all.device, dtype=self.dtype)
                for scale, ch, sh, sw in self.out_specs
            }
            self.context.set_tensor_address("image", inp_all.data_ptr())
            for scale, buf in outs.items():
                self.context.set_tensor_address(f"{self.out_prefix}{scale}", buf.data_ptr())
            if not self.context.execute_async_v3(stream):
                raise RuntimeError("TensorRT FineFeatures execution failed")
            return {scale: buf.permute(0, 2, 3, 1).contiguous() for scale, buf in outs.items()}
        if self.batch != 1:
            return None
        scratch = {
            scale: torch.empty((1, ch, sh, sw), device=inp_all.device, dtype=self.dtype)
            for scale, ch, sh, sw in self.out_specs
        }
        result = {
            scale: torch.empty((b, sh, sw, ch), device=inp_all.device, dtype=self.dtype)
            for scale, ch, sh, sw in self.out_specs
        }
        for i in range(b):
            self.context.set_tensor_address("image", inp_all[i : i + 1].data_ptr())
            for scale, buf in scratch.items():
                self.context.set_tensor_address(f"{self.out_prefix}{scale}", buf.data_ptr())
            if not self.context.execute_async_v3(stream):
                raise RuntimeError("TensorRT FineFeatures execution failed")
            for scale, buf in scratch.items():
                result[scale][i].copy_(buf[0].permute(1, 2, 0))
        return result


def get_tile_trt_runner(refiner, height: int, width: int, max_batch: int = 16, precision: str | None = None):
    if not available():
        return None
    if precision is None:
        precision = getattr(refiner, "_studio_trt_precision", os.environ.get("BLITZ_ROMA_TRT_PRECISION", "fp16"))
    cache = getattr(refiner, "_studio_trt_tile_cache", None)
    if cache is None:
        cache = {}
        refiner._studio_trt_tile_cache = cache
    key = (int(height), int(width), int(max_batch), precision)
    engine = cache.get(key, False)
    if engine is False:
        try:
            opt_b = max(1, min(8, int(max_batch)))
            engine = TrtRefinerEngine(
                refiner, 1, int(height), int(width), precision=precision,
                dynamic_batch=(1, opt_b, int(max_batch)),
            )
        except Exception as error:
            print(f"RoMa TRT tile fallback patch={refiner.cfg.patch_size} {key}: {error}", flush=True)
            engine = None
        cache[key] = engine
    return engine


def _make_matcher_export(matcher):
    class _MatcherExport(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, fA0: torch.Tensor, fA1: torch.Tensor, fB0: torch.Tensor, fB1: torch.Tensor):
            from romav2.geometry import get_normalized_grid
            from romav2.matcher import cosine_similarity
            from einops import einsum

            f_A = torch.cat([fA0, fA1], dim=-1)
            f_B = torch.cat([fB0, fB1], dim=-1)
            B, H_A, W_A, _ = f_A.shape
            x = get_normalized_grid(B, H_A, W_A, overload_device=f_A.device)
            x_emb = torch.nn.functional.linear(
                x.reshape(B, H_A * W_A, 2), self.inner.scale * self.inner.omega
            ).reshape(B, H_A, W_A, -1)
            pos_emb_grid = torch.cat((x_emb.sin(), x_emb.cos()), dim=-1)
            f_mv_AB = self.inner.mv_vit(torch.stack((f_A, f_B), dim=1))["x_norm_patchtokens"].reshape(
                B, 2, H_A, W_A, self.inner.cfg.dim
            )
            f_mv_A, f_mv_B = f_mv_AB[:, 0], f_mv_AB[:, 1]
            sim_AB = (1.0 / self.inner.temp * cosine_similarity(f_mv_A, f_mv_B)).reshape(
                B, H_A * W_A, H_A * W_A
            )
            attn_AB = torch.softmax(sim_AB, dim=2).reshape(B, H_A, W_A, H_A, W_A)
            match_emb_AB = einsum(attn_AB, pos_emb_grid, "B H_A W_A H_B W_B, B H_B W_B D -> B H_A W_A D")
            sim_BA = sim_AB.transpose(1, 2)
            attn_BA = torch.softmax(sim_BA, dim=2).reshape(B, H_A, W_A, H_A, W_A)
            match_emb_BA = einsum(attn_BA, pos_emb_grid, "B H_B W_B H_A W_A, B H_A W_A D -> B H_B W_B D")
            head_input = [
                torch.cat((fA0, fB0), dim=0),
                torch.cat((fA1 + f_mv_A + match_emb_AB, fB1 + f_mv_B + match_emb_BA), dim=0),
            ]
            prev_amp = self.inner.head.enable_amp
            self.inner.head.enable_amp = False
            try:
                wc = self.inner.head(head_input, img_A=None, img_B=None)
            finally:
                self.inner.head.enable_amp = prev_amp
            return wc[:B, :, :, :2], wc[:B, :, :, 2:], wc[B:, :, :, :2], wc[B:, :, :, 2:]

    return _MatcherExport(matcher).eval()


def _install_matcher(model, *, precision: str = "fp16") -> bool:
    mode = os.environ.get("BLITZ_ROMA_TRT_MATCHER", "auto")
    if mode == "0" or not available() or not hasattr(model, "matcher"):
        return False
    matcher = model.matcher
    cache: dict[tuple[int, int, int], OnnxTrtEngine | None] = {}

    def run_matcher(f_list_A, f_list_B):
        if len(f_list_A) != 2 or len(f_list_B) != 2 or not f_list_A[0].is_cuda:
            return None
        b, h, w, d = f_list_A[0].shape
        if tuple(f_list_B[0].shape) != (b, h, w, d):
            return None
        key = (b, h, w)
        engine = cache.get(key, False)
        if engine is False:
            dev = f_list_A[0].device
            prev_rope_dtype = None
            rope = getattr(getattr(matcher, "mv_vit", None), "rope_embed", None)
            try:
                matcher.float().cpu()
                if rope is not None:
                    prev_rope_dtype = rope.dtype
                    rope.dtype = torch.float32
                    rope.periods.data = rope.periods.data.float()
                wrapper = _make_matcher_export(matcher)
                sample = tuple(torch.zeros((b, h, w, d), dtype=torch.float32) for _ in range(4))
                engine = OnnxTrtEngine(
                    wrapper,
                    sample,
                    input_names=("fA0", "fA1", "fB0", "fB1"),
                    output_names=("warp_AB", "confidence_AB", "warp_BA", "confidence_BA"),
                    cache_subdir="roma-refiner-v1",
                    tag=f"matcher-bidir-{h}x{w}",
                    precision=precision,
                    dynamic_batch=None,
                    opset=17,
                    workspace_mb=512,
                    fp32_outputs=True,
                )
                matcher._studio_trt_offloaded = True
                torch.cuda.empty_cache()
            except Exception as error:
                if rope is not None and prev_rope_dtype is not None:
                    rope.dtype = prev_rope_dtype
                    rope.periods.data = rope.periods.data.to(prev_rope_dtype)
                matcher.to(dev)
                matcher._studio_trt_offloaded = False
                if mode == "1":
                    raise
                print(f"RoMa TRT matcher fallback {key}: {error}", flush=True)
                engine = None
            cache[key] = engine
        if engine is None:
            return None
        w_ab, c_ab, w_ba, c_ba = engine(f_list_A[0], f_list_A[1], f_list_B[0], f_list_B[1])
        return {
            "attn_AB_logits": None,
            "attn_AB": None,
            "warp_AB": w_ab,
            "confidence_AB": c_ab,
            "attn_BA_logits": None,
            "attn_BA": None,
            "warp_BA": w_ba,
            "confidence_BA": c_ba,
        }

    matcher._studio_trt_forward = run_matcher
    return True


def _make_dinov3_export(desc, layers):
    from romav2.normalizers import imagenet

    class _DinoV3Export(torch.nn.Module):
        def __init__(self, inner, layer_ids):
            super().__init__()
            self.inner = inner
            self.layer_ids = list(layer_ids)

        def forward(self, img: torch.Tensor):
            B, C, H, W = img.shape
            img_n = imagenet(img)
            outs = self.inner.get_intermediate_layers(img_n, n=self.layer_ids)
            ph, pw = H // 16, W // 16
            return tuple(x.reshape(B, ph, pw, -1) for x in outs)

    return _DinoV3Export(desc, layers).eval()


def _install_dinov3(model, *, precision: str = "fp16") -> bool:
    mode = os.environ.get("BLITZ_ROMA_TRT_DINOV3", "auto")
    if mode == "0" or not available() or not hasattr(model, "f"):
        return False
    cfg = getattr(getattr(model, "cfg", None), "descriptor", None)
    if cfg is None or getattr(cfg, "name", None) != "dinov3_vitl16" or getattr(cfg, "normalize_feats", False):
        return False
    desc = model.f
    layers = [b if b > 0 else len(desc.blocks) + b for b in cfg.layer_idx]
    cache: dict[tuple[int, int], OnnxTrtEngine | None] = {}

    def run_dinov3(img: torch.Tensor):
        if not img.is_cuda or img.ndim != 4 or img.shape[1] != 3:
            return None
        b, _, h, w = img.shape
        if b > 4 or h % 16 != 0 or w % 16 != 0:
            return None
        key = (h, w)
        engine = cache.get(key, False)
        if engine is False:
            dev = img.device
            prev_dtype = next(desc.parameters()).dtype
            rope = getattr(desc, "rope_embed", None)
            prev_rope_dtype = rope.dtype if rope is not None else None
            try:
                desc.float().cpu()
                if rope is not None:
                    rope.dtype = torch.float32
                    rope.periods.data = rope.periods.data.float()
                wrapper = _make_dinov3_export(desc, layers)
                sample = (torch.zeros((1, 3, h, w), dtype=torch.float32),)
                engine = OnnxTrtEngine(
                    wrapper,
                    sample,
                    input_names=("image",),
                    output_names=tuple(f"feat_{i}" for i in range(len(layers))),
                    cache_subdir="roma-refiner-v1",
                    tag=f"dinov3-vitl16-{h}x{w}",
                    precision=precision,
                    dynamic_batch=(1, 4, 4),
                    opset=17,
                    workspace_mb=512,
                    fp32_outputs=True,
                )
                desc._studio_trt_offloaded = True
                torch.cuda.empty_cache()
            except Exception as error:
                if rope is not None and prev_rope_dtype is not None:
                    rope.dtype = prev_rope_dtype
                    rope.periods.data = rope.periods.data.to(prev_rope_dtype)
                desc.to(device=dev, dtype=prev_dtype)
                desc._studio_trt_offloaded = False
                if mode == "1":
                    raise
                print(f"RoMa TRT DINOv3 fallback {key}: {error}", flush=True)
                engine = None
            cache[key] = engine
        if engine is None:
            return None
        return list(engine(img))

    desc._studio_trt_forward = run_dinov3
    return True


def install(model, mode: str = "auto") -> bool:
    """Attach lazy per-GPU TensorRT engine builders to a loaded RoMaV2 model."""
    if mode == "0" or not available():
        return False
    precision = os.environ.get("BLITZ_ROMA_TRT_PRECISION", "fp16")
    min_pixels = int(os.environ.get("BLITZ_ROMA_TRT_MIN_PIXELS", "16384"))
    for refiner in model.refiners.values():
        refiner._studio_trt_precision = precision
        refiner._studio_trt_min_pixels = min_pixels
        cache: dict[tuple, TrtRefinerEngine | None] = {}

        def _make_runner(ref, eng_cache):
            def run_body(d: torch.Tensor):
                b, c, h, w = d.shape
                if not d.is_cuda:
                    return None
                if b > 2 and h * w <= 262144 and h * w >= 4096 and os.environ.get("BLITZ_ROMA_TRT_TILE_BATCH", "1") == "1":
                    tile_engine = get_tile_trt_runner(ref, h, w, max_batch=16, precision=precision)
                    if tile_engine is not None:
                        return tile_engine(d)
                if h * w < min_pixels:
                    return None
                target_b = b if b <= 2 and b * h * w <= 540 * 960 else 1
                key = (target_b, h, w)
                engine = eng_cache.get(key, False)
                if engine is False:
                    try:
                        engine = TrtRefinerEngine(ref, target_b, h, w, precision=precision)
                    except Exception as error:
                        if target_b > 1:
                            eng_cache[key] = None
                            key = (1, h, w)
                            engine = eng_cache.get(key, False)
                            if engine is False:
                                try:
                                    engine = TrtRefinerEngine(ref, 1, h, w, precision=precision)
                                except Exception as inner:
                                    if mode == "1":
                                        raise
                                    print(f"RoMa TRT refiner fallback patch={ref.cfg.patch_size} {key}: {inner}", flush=True)
                                    engine = None
                                eng_cache[key] = engine
                        else:
                            if mode == "1":
                                raise
                            print(f"RoMa TRT refiner fallback patch={ref.cfg.patch_size} {key}: {error}", flush=True)
                            engine = None
                            eng_cache[key] = engine
                    else:
                        eng_cache[key] = engine
                if engine is None and target_b > 1:
                    engine = eng_cache.get((1, h, w))
                return None if engine is None else engine(d)

            return run_body

        refiner._studio_trt_body = _make_runner(refiner, cache)
    if hasattr(model, "refiner_features") and hasattr(model.refiner_features, "layers"):
        ff_cache: dict[tuple[int, int, int], TrtFineFeaturesEngine | None] = {}
        vgg = model.refiner_features

        def _make_ff(target_cache, refiners_arg):
            def run_ff(x: torch.Tensor):
                if not x.is_cuda:
                    return None
                b, c, h, w = x.shape
                if h * w < min_pixels:
                    return None
                target_b = b if b <= 4 and b * h * w <= 4 * 512 * 512 else 1
                key = (target_b, h, w)
                engine = target_cache.get(key, False)
                if engine is False:
                    try:
                        engine = TrtFineFeaturesEngine(vgg, h, w, precision=precision, batch=target_b, refiners=refiners_arg)
                    except Exception as error:
                        if target_b > 1:
                            target_cache[key] = None
                            key = (1, h, w)
                            engine = target_cache.get(key, False)
                            if engine is False:
                                try:
                                    engine = TrtFineFeaturesEngine(vgg, h, w, precision=precision, batch=1, refiners=refiners_arg)
                                except Exception as inner:
                                    if mode == "1":
                                        raise
                                    print(f"RoMa TRT fine-features fallback {key}: {inner}", flush=True)
                                    engine = None
                                target_cache[key] = engine
                        else:
                            if mode == "1":
                                raise
                            print(f"RoMa TRT fine-features fallback {key}: {error}", flush=True)
                            engine = None
                            target_cache[key] = engine
                    else:
                        target_cache[key] = engine
                if engine is None and target_b > 1:
                    engine = target_cache.get((1, h, w))
                return None if engine is None else engine(x)

            return run_ff

        vgg._studio_trt_forward = _make_ff(ff_cache, None)
        ff_proj_cache: dict[tuple[int, int, int], TrtFineFeaturesEngine | None] = {}
        vgg._studio_trt_projected_forward = _make_ff(ff_proj_cache, model.refiners)
    _install_matcher(model, precision=precision)
    # DINOv3 ViT-L/16 activations overflow FP16 (NaN); default it to BF16 on Ampere+.
    dino_precision = os.environ.get("BLITZ_ROMA_TRT_DINOV3_PRECISION", "bf16")
    _install_dinov3(model, precision=dino_precision)
    return True
