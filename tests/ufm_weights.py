"""Validate complete shared weights and compatibility with partial UFM checkpoints."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

try:
    import torch
    from safetensors.torch import save_file, save_model
except ImportError:
    raise SystemExit(77)

sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
from ufm_weights import load_ufm


class Model(torch.nn.Module):
    def __init__(self, *, extra_buffer=False):
        super().__init__()
        self.head = torch.nn.Linear(2,2)
        self.alias = self.head
        if extra_buffer:
            self.register_buffer("grid",torch.zeros(1),persistent=False)

    @classmethod
    def from_pretrained(cls, reference, *, local_files_only):
        assert local_files_only
        model = cls()
        model.reference_load = True
        return model


with TemporaryDirectory(prefix="blitz-ufm-weights-") as directory:
    path = Path(directory)
    config,weights = path/"config.json",path/"model.safetensors"
    config.write_text("{}",encoding="utf-8")
    source = Model()
    save_model(source,weights)
    restored = load_ufm(Model,path,local_files_only=True)
    assert restored.head is restored.alias and not restored.training
    assert not getattr(restored,"reference_load",False)
    for left,right in zip(source.parameters(),restored.parameters(),strict=True):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
    del restored,right

    # An incomplete checkpoint and an unsaved runtime buffer require the upstream loader.
    config.write_text('{"extra_buffer": true}',encoding="utf-8")
    assert load_ufm(Model,path,local_files_only=True).reference_load
    config.write_text("{}",encoding="utf-8")
    save_file({"head.weight":torch.zeros(2,2)},weights)
    assert load_ufm(Model,path,local_files_only=True).reference_load

