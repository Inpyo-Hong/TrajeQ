QUANT_SCHEDULE = {
    "early": {"w": 6, "a": 6},
    "final": {"w": 8, "a": 8},
}

SENSITIVE = {
    "enable": True,
    "patterns": ["proj_out", "attn.proj", "out_proj"],
    "bit_w": 10,
}

EXCLUDE_PATTERNS = [
    r"cross[_-]?attn", r"xattn", r"ca_attn"
]
