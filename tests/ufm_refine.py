"""Compare fused UFM refinement with tensor bicubic sampling and softmax."""

from pathlib import Path
import sys
from types import SimpleNamespace

try:
    import torch
except ImportError:
    raise SystemExit(77)
if not torch.cuda.is_available():
    raise SystemExit(77)
sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
from ufm_refine import UfmRefiner


def no_fallback(*args):
    raise AssertionError("The test did not use the native refinement kernel")


def reference(flow,features,bias,patch,temperature):
    _,_,height,width = flow.shape
    axis = torch.arange(-(patch//2),patch//2+1,device=flow.device)
    iy,ix = torch.meshgrid(axis,axis,indexing="ij")
    delta = torch.stack((ix,iy),dim=-1).reshape(patch*patch,2)
    yy,xx = torch.meshgrid(torch.arange(height,device=flow.device),
                           torch.arange(width,device=flow.device),indexing="ij")
    xy = torch.stack((xx,yy),dim=-1)+flow.movedim(1,-1)
    coords = (xy[...,None,:]+delta+.5)*flow.new_tensor([2./width,2./height])-1
    a,b = features.chunk(2)
    sampled = torch.nn.functional.grid_sample(
        b.float(),coords.flatten(2,3),mode="bicubic",padding_mode="zeros",align_corners=False)
    sampled = sampled.view(len(b),16,height,width,patch*patch)
    logits = (sampled*a.float()[...,None]).sum(dim=1)/temperature + bias.flatten()
    return (logits.softmax(dim=-1) @ delta.float()).movedim(-1,1)


@torch.inference_mode()
def main():
    torch.manual_seed(712)
    flow = torch.randn((2,2,9,12),device="cuda")*3
    features = (torch.randn((4,16,9,12),device="cuda")*.8).half()
    for patch in (5,7,9):
        bias = torch.randn((patch,patch),device="cuda")*.2
        refiner = UfmRefiner(SimpleNamespace(classification_refinement=no_fallback,
                                            refinement_range=patch,temperature=4.,
                                            classification_bias=bias))
        result,log_weights = refiner(flow,features)
        assert log_weights is None
        expected = reference(flow,features,bias,patch,4.)
        torch.testing.assert_close(result,expected,rtol=3e-4,atol=3e-4)


if __name__ == "__main__":
    main()
