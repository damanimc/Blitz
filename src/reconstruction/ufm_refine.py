"""Inference-only CUDA refinement for the UFM classification head."""

import ctypes as ct
from pathlib import Path

import torch


class UfmRefiner:
    def __init__(self, model):
        self.library = ct.CDLL(str(Path(__file__).resolve().with_name("blitz_ufm_refine.dll")))
        self.launch = self.library.blitz_ufm_refine
        self.launch.argtypes = [ct.c_void_p]*5+[ct.c_int]*4+[ct.c_float,ct.c_void_p]
        self.launch.restype = ct.c_int
        self.original = model.classification_refinement
        self.patch = int(model.refinement_range)
        self.temperature = float(model.temperature)
        self.bias = model.classification_bias.detach().float().contiguous()

    def __call__(self, flow, features):
        if (not torch.is_inference_mode_enabled() or not flow.is_cuda or features.ndim != 4
                or self.patch not in (5,7,9) or features.device != flow.device
                or features.shape != (2*len(flow),16,*flow.shape[2:])):
            return self.original(flow,features)
        first,second = features.chunk(2)
        # Upstream consumes only the resulting flow in inference.
        return self.refine_pair(flow,first,second)-flow,None

    def refine_pair(self, flow, first, second):
        height,width = flow.shape[2:]
        first = first.permute(0,2,3,1).to(torch.float16).contiguous()
        second = second.permute(0,2,3,1).to(torch.float16).contiguous()
        initial = flow.float().contiguous()
        refined = torch.empty_like(initial)
        stream = torch.cuda.current_stream(flow.device).cuda_stream
        with torch.cuda.device(flow.device):
            err = self.launch(first.data_ptr(),second.data_ptr(),initial.data_ptr(),
                              self.bias.data_ptr(),refined.data_ptr(),len(flow),height,width,
                              self.patch,self.temperature,stream)
        if err:
            raise RuntimeError(f"CUDA UFM refinement launch failed ({err})")
        return refined
