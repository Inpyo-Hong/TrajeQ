"""TrajeQ utility functions."""
from __future__ import annotations
import os
import sys


def add_repo_root_to_sys_path(max_hops: int = 6):
    here = os.path.abspath(os.path.dirname(__file__))
    cur = here
    for _ in range(max_hops):
        if os.path.isdir(os.path.join(cur, "pyramid_dit")):
            if cur not in sys.path:
                sys.path.insert(0, cur)
            return
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt


def get_timestep_group(timestep_ratio: float, num_groups: int = 4) -> int:
    if timestep_ratio is None:
        return 0
    timestep_ratio = max(0.0, min(1.0, timestep_ratio))
    group_idx = int(timestep_ratio * num_groups)
    if group_idx == num_groups:
        group_idx = num_groups - 1
    return num_groups - 1 - group_idx


def get_layer_type(layer_name: str) -> str:
    name_lower = layer_name.lower()
    if 'temporal' in name_lower and ('attn' in name_lower or 'attention' in name_lower):
        return 'temporal_attn'
    if ('cross' in name_lower or 'txt' in name_lower) and ('attn' in name_lower or 'attention' in name_lower):
        return 'cross_attn'
    if 'ffn' in name_lower or 'mlp' in name_lower or 'fc' in name_lower:
        return 'ffn'
    return 'other'


def read_prompts_file(path: str):
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return [ln for ln in lines if ln]
