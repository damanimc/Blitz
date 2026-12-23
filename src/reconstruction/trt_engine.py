"""Validate and load fixed-shape, weight-specific TensorRT engines."""
from hashlib import sha256
import os
from pathlib import Path

import torch


class TensorRt:
    def __init__(self):
        try:
            import tensorrt_libs
            self.dll_path = os.add_dll_directory(str(Path(tensorrt_libs.__file__).resolve().parent))
        except (ImportError, OSError, AttributeError, TypeError):
            self.dll_path = None
        try:
            import tensorrt as trt
        except ImportError:
            import tensorrt_bindings as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        major,minor = torch.cuda.get_device_capability()
        self.tag = f"sm{major}{minor}-trt{trt.__version__}"

    def engine(self, path, inputs, outputs):
        return Engine(self.runtime,self.trt,path,inputs,outputs)


def engine_signature(parameters, fp16=False):
    params = list(parameters)
    digest = sha256()
    for tensor in (params[0], params[len(params) // 2], params[-1]):
        sample = tensor.detach().flatten()[:4096]
        if fp16:
            sample = sample.half()
        digest.update(sample.float().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


class Engine:
    def __init__(self, runtime, trt, path, inputs, outputs):
        self.path = path
        if not path.is_file():
            raise FileNotFoundError(f"No matching cached TensorRT engine: {path}")
        self.engine = runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not load {path}")
        self.context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        self.workspace_bytes = int(self.engine.device_memory_size_v2)
        self.inputs = inputs
        self.outputs = outputs
        types = {trt.float16: torch.float16, trt.float32: torch.float32, trt.bfloat16: torch.bfloat16}
        self.dtype = {name: types[self.engine.get_tensor_dtype(name)] for name in (*inputs, *outputs)}
        self.shape = {name: tuple(self.engine.get_tensor_shape(name)) for name in (*inputs, *outputs)}
        self._outputs = None
        self._last_inputs = None

    def set_workspace(self, workspace):
        self.context.set_device_memory(workspace.data_ptr(), workspace.numel())

    def release_buffers(self):
        self._last_inputs = None
        self._outputs = None

    def __call__(self, *tensors, reuse_outputs=False):
        device = tensors[0].device
        inputs = [
            tensor if (tensor.dtype == self.dtype[name] and tensor.is_contiguous())
            else tensor.to(self.dtype[name]).contiguous()
            for name, tensor in zip(self.inputs, tensors, strict=True)
        ]
        if reuse_outputs:
            if self._outputs is None or self._outputs[0].device != device:
                self._outputs = [torch.empty(self.shape[name], dtype=self.dtype[name], device=device) for name in self.outputs]
            outputs = self._outputs
        else:
            outputs = [torch.empty(self.shape[name], dtype=self.dtype[name], device=device) for name in self.outputs]
        for name, value in zip((*self.inputs, *self.outputs), (*inputs, *outputs), strict=True):
            if tuple(value.shape) != self.shape[name] or not self.context.set_tensor_address(name, value.data_ptr()):
                raise ValueError(f"Unexpected {name} layout for cached engine {self.path.name}")
        stream = torch.cuda.current_stream(device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError(f"TensorRT execution failed for {self.path.name}")
        for value in inputs:
            value.record_stream(stream)
        self._last_inputs = inputs
        return outputs


