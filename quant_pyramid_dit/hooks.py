import re, torch, contextlib
from collections import defaultdict


def find_modules_by_name(model, include_patterns, exclude_patterns=()):
    inc = [re.compile(p) for p in include_patterns]
    exc = [re.compile(p) for p in exclude_patterns]
    for name, m in model.named_modules():
        if any(e.search(name) for e in exc):
            continue
        if any(i.search(name) for i in inc):
            yield name, m


def register_act_hooks(model, names_kinds, buffer, stage_id):
    handles = []

    def mk_hook(key, where):
        def hook(mod, inp, out):
            x = (inp[0] if where == "in" else out).detach()
            stats = buffer[stage_id][key]
            stats["amax"].append(x.abs().amax().item())
            stats["p99"].append(torch.quantile(x.abs().flatten(), 0.99).item())
        return hook

    for name, mod, where in names_kinds:
        handles.append(mod.register_forward_hook(mk_hook(name, where)))
    return handles


@contextlib.contextmanager
def temp_handles(handles):
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class StageBoundaryWatcher:
    """Tracks stage transitions and timestep for quantization."""
    def __init__(self):
        self.stage_idx = 0
        self.prev_hw = None
        self.current_timestep = None
        self.current_timestep_ratio = None

    def hook(self, mod, inp, out):
        x = out if isinstance(out, torch.Tensor) else out[0]
        h, w = x.shape[-2:]
        if self.prev_hw is None:
            self.prev_hw = (h, w)
        elif (h, w) != self.prev_hw:
            self.stage_idx += 1
            self.prev_hw = (h, w)

    def set_timestep(self, timestep, timestep_ratio=None):
        self.current_timestep = timestep
        self.current_timestep_ratio = timestep_ratio
