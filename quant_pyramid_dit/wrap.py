from __future__ import annotations
import re, torch.nn as nn
from .quant_layers import QuantLinear, QuantAct
from .schedule import EXCLUDE_PATTERNS, SENSITIVE

_EXC = [re.compile(p) for p in EXCLUDE_PATTERNS]
_SEN = [re.compile(p) for p in SENSITIVE["patterns"]]


def _excluded(name):
    return any(p.search(name) for p in _EXC)


def _sensitive(name):
    return any(p.search(name) for p in _SEN)


def swap_linear_to_quant(model, w_bit_default=8):
    for name, m in list(model.named_modules()):
        if isinstance(m, nn.Linear):
            if _excluded(name):
                continue
            ql = QuantLinear(m.in_features, m.out_features, bias=(m.bias is not None), bit_w=w_bit_default)
            ql.pack_weight(m.weight.data)
            if m.bias is not None:
                ql.bias.data.copy_(m.bias.data)
            parent_name = name.rsplit(".", 1)[0] if "." in name else None
            attr_name = name.split(".")[-1]
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr_name, ql)


def attach_act_quant_hooks(model, a_bit_default=8, act_scale_table: dict | None = None):
    handles = []

    def mk_in_hook(name):
        qa = QuantAct(a_bit_default, act_scale_table.get(name, {}).get("scale") if act_scale_table else None)
        def _hook(mod, inp):
            return (qa(inp[0]),)
        return mod.register_forward_pre_hook(_hook, with_kwargs=False)

    for name, mod in model.named_modules():
        if _excluded(name):
            continue
        try:
            handles.append(mk_in_hook(name))
        except Exception:
            pass
    return handles


class StageBitController:
    def __init__(self, model):
        self.model = model
        self.qlinears = [m for m in model.modules() if isinstance(m, QuantLinear)]
        self.qacts = [m for m in model.modules() if isinstance(m, QuantAct)]
        self.named = dict(model.named_modules())

    def set_bits(self, w: int, a: int, sensitive_up: bool = False):
        for m in self.qlinears:
            m.set_bit(w)
        for m in self.qacts:
            m.set_bit(a)
        if sensitive_up:
            for name, m in self.named.items():
                if isinstance(m, QuantLinear) and _sensitive(name):
                    m.set_bit(SENSITIVE["bit_w"])
