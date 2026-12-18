from __future__ import annotations
import torch
import torch.nn as nn

from helpers import get_layer_type
from quant_config import get_layer_precision
from quant_pyramid_dit.wrap import QuantLinear
from quant_pyramid_dit.hooks import StageBoundaryWatcher


dbp_protected_patterns = [
    'x_embedder',
    'timestep_embedder',
    't_embedder',
    'time_embed',
    'adaLN_modulation',
    'final_layer',
]


def is_critical_layer(layer_name: str) -> bool:
    """Return True for DBP-style protected bottleneck layers."""
    name_lower = layer_name.lower()
    for pattern in dbp_protected_patterns:
        if pattern.lower() in name_lower:
            return True
    return False


def apply_smoothing(weight: torch.Tensor, activation: torch.Tensor, alpha: float = 0.5) -> tuple:
    if alpha == 0.0:
        return weight, None
    with torch.no_grad():
        w_absmax = weight.abs().max(dim=0, keepdim=False)[0]
        a_absmax = activation.abs().amax(dim=tuple(range(activation.dim() - 1)), keepdim=False)
        s = torch.pow(a_absmax + 1e-5, alpha) / torch.pow(w_absmax + 1e-5, 1.0 - alpha)
        s = s.clamp(min=1e-5)
        smoothed_weight = weight * s.view(1, -1)
    return smoothed_weight, s


def compute_direction_change(current_act, prev_act, direction_threshold=0.3):
    """Compute cosine similarity-based direction change between activations."""
    if prev_act is None or current_act.shape != prev_act.shape:
        return 0.0, False

    try:
        curr_flat = current_act.detach().float().flatten()
        prev_flat = prev_act.detach().float().flatten()

        if curr_flat.numel() == 0 or prev_flat.numel() == 0:
            return 0.0, False

        dot_product = torch.sum(curr_flat * prev_flat)
        norm_curr = torch.norm(curr_flat)
        norm_prev = torch.norm(prev_flat)

        if norm_curr < 1e-8 or norm_prev < 1e-8:
            return 0.0, False

        cos_similarity = dot_product / (norm_curr * norm_prev + 1e-8)
        cos_similarity = torch.clamp(cos_similarity, -1.0, 1.0)
        direction_change = (1.0 - cos_similarity).item()

        return direction_change, direction_change > direction_threshold

    except Exception:
        return 0.0, False


def swap_linear_to_quant(dit_model, baseline_bits, use_mixed_precision=True, args=None):
    """Replace nn.Linear modules with QuantLinear and compute per-channel weight scales."""
    default_w_bits, default_a_bits = baseline_bits

    if args is not None:
        temporal_attn_bits = tuple(args.temporal_attn_bits) if hasattr(args, 'temporal_attn_bits') else (8, 8)
        cross_attn_bits = tuple(args.cross_attn_bits) if hasattr(args, 'cross_attn_bits') else (8, 8)
    else:
        temporal_attn_bits = (8, 8)
        cross_attn_bits = (8, 8)

    print(f"[Quant] Swapping nn.Linear to QuantLinear...")
    print(f"[Quant] Target W bits: {default_w_bits}, A bits: {default_a_bits}")
    print(f"[Quant] Mixed-precision: {'ENABLED' if use_mixed_precision else 'DISABLED'}")

    swapped_count = 0
    calibrated_count = 0
    layer_configs = {}
    module_list = list(dit_model.named_modules())

    for name, mod in module_list:
        if isinstance(mod, nn.Linear):
            if use_mixed_precision:
                layer_type = get_layer_type(name)
                if layer_type == 'temporal_attn':
                    layer_w_bits, layer_a_bits = temporal_attn_bits
                elif layer_type == 'cross_attn':
                    layer_w_bits, layer_a_bits = cross_attn_bits
                else:
                    layer_w_bits, layer_a_bits = get_layer_precision(name, default_w_bits, default_a_bits)
            else:
                layer_w_bits = default_w_bits
                layer_a_bits = default_a_bits

            layer_configs[name] = (layer_w_bits, layer_a_bits)
            if layer_w_bits >= 16 and name.endswith('norm1.linear') and '.0.' in name:
                print(f"[Critical Layer Protection] norm1.linear: W{layer_w_bits}A{layer_a_bits}")
            if layer_w_bits >= 16 and name.endswith('norm1_context.linear') and '.0.' in name:
                print(f"[Critical Layer Protection] norm1_context.linear: W{layer_w_bits}A{layer_a_bits}")

            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent_module = dit_model if not parent_name else dit_model.get_submodule(parent_name)

            try:
                if is_critical_layer(name):
                    layer_w_bits = 16
                    layer_a_bits = 16
                    layer_configs[name] = (16, 16)
                    print(f"[Critical Layer Protection] {name}: W16A16")

                new_mod = QuantLinear(mod.in_features, mod.out_features, mod.bias is not None, bit_w=layer_w_bits)
                new_mod.weight.data.copy_(mod.weight.data)
                if mod.bias is not None:
                    new_mod.bias.data.copy_(mod.bias.data)

                if layer_w_bits < 16 and mod.weight.numel() > 0:
                    w_fp32 = mod.weight.data.float()
                    per_channel_absmax = w_fp32.abs().max(dim=1, keepdim=False)[0]
                    q_max = 2 ** (layer_w_bits - 1) - 1
                    scale_w = per_channel_absmax / q_max
                    scale_w = torch.clamp(scale_w, min=1e-7)
                    new_mod.register_buffer('scale_w', scale_w.to(torch.float32))
                    calibrated_count += 1

                setattr(parent_module, child_name, new_mod.to(mod.weight.device, dtype=mod.weight.dtype))
                swapped_count += 1

            except Exception as e:
                print(f"[ERROR] Failed to swap module {name}: {e}")

    print(f"[Quant] Swapped {swapped_count} nn.Linear modules.")
    print(f"[Quant] Calibrated {calibrated_count} layers.")

    return layer_configs


def attach_activation_hooks(model, baseline_bits, dynamic_mode: str, layer_configs=None,
                            use_mixed_precision=True, direction_threshold=0.25,
                            caq_enabled=True, use_timestep_schedule=False):
    """Attach forward pre-hooks for dynamic activation quantization."""
    default_w_bits, default_a_bits = baseline_bits

    previous_activations = {}
    model._previous_activations = previous_activations

    all_module_bits = {}
    for name, mod in model.dit.named_modules():
        if isinstance(mod, (QuantLinear, nn.Conv2d, nn.Conv3d)):
            if use_mixed_precision:
                if layer_configs and name in layer_configs:
                    _, a_bits = layer_configs[name]
                else:
                    _, a_bits = get_layer_precision(name, default_w_bits, default_a_bits)
            else:
                a_bits = default_a_bits
            all_module_bits[name] = {"a": a_bits}

    hook_count = 0

    for name, mod in model.dit.named_modules():
        if isinstance(mod, (QuantLinear, nn.Conv2d, nn.Conv3d)):

            def make_pre_hook(module_name):

                def q_act(x, bit, dynamic_mode="amax", timestep_ratio=None, channel_wise=False,
                          prev_activation=None, direction_threshold=0.3):
                    if not bit or bit >= 16:
                        return x

                    # Direction-aware bit boost
                    if caq_enabled and prev_activation is not None and bit < 16:
                        _, should_boost = compute_direction_change(
                            x, prev_activation, direction_threshold
                        )
                        if should_boost:
                            bit = min(bit + 1, 16)

                    # Optional fixed timestep-ratio schedule for compatibility.
                    if use_timestep_schedule and timestep_ratio is not None and bit < 16:
                        if timestep_ratio < 0.2:
                            bit = min(bit + 4, 16)
                        elif timestep_ratio < 0.4:
                            bit = min(bit + 3, 16)
                        elif timestep_ratio < 0.6:
                            bit = min(bit + 2, 16)
                        elif timestep_ratio < 0.8:
                            bit = min(bit + 1, 16)

                    if bit >= 16:
                        return x

                    original_dtype = x.dtype

                    with torch.cuda.amp.autocast(enabled=False):
                        x_fp32 = x.float()
                        if x_fp32.numel() == 0:
                            return x

                        # Symmetric absmax bound over the last dimension (global for 1-D
                        # tensors), floored at 1e-5 and capped at 1e4 for stability.
                        if x_fp32.dim() >= 2:
                            absmax_val = x_fp32.abs().amax(dim=-1, keepdim=True)
                            clip_val = torch.clamp(absmax_val, min=1e-5, max=10000.0)
                        else:
                            absmax_val = x_fp32.abs().max()
                            clip_val = torch.clamp(absmax_val, min=1e-5, max=10000.0)

                        x_fp32_clipped = torch.clamp(x_fp32, -clip_val, clip_val)

                        # Channel-wise or per-token quantization
                        if channel_wise and x_fp32_clipped.dim() >= 2:
                            if x_fp32_clipped.shape[-1] > 64:
                                reduce_dims = tuple(range(x_fp32_clipped.dim() - 1))
                            else:
                                reduce_dims = tuple(i for i in range(x_fp32_clipped.dim()) if i != 1)

                            if dynamic_mode == "minmax":
                                x_min = x_fp32_clipped.amin(dim=reduce_dims, keepdim=True)
                                x_max = x_fp32_clipped.amax(dim=reduce_dims, keepdim=True)
                                bound = torch.maximum(x_max, -x_min)
                            else:
                                bound = x_fp32_clipped.abs().amax(dim=reduce_dims, keepdim=True)

                        elif x_fp32_clipped.dim() >= 2:
                            if dynamic_mode == "minmax":
                                x_min = x_fp32_clipped.amin(dim=-1, keepdim=True)
                                x_max = x_fp32_clipped.amax(dim=-1, keepdim=True)
                                bound = torch.maximum(x_max, -x_min)
                            else:
                                bound = x_fp32_clipped.abs().amax(dim=-1, keepdim=True)
                        else:
                            if dynamic_mode == "minmax":
                                x_min = x_fp32_clipped.min()
                                x_max = x_fp32_clipped.max()
                                bound = torch.maximum(x_max, -x_min)
                            else:
                                bound = x_fp32_clipped.abs().max()

                        q_min = -(2 ** (bit - 1))
                        q_max = 2 ** (bit - 1) - 1
                        scale = bound / (q_max + 1e-8)
                        scale = torch.clamp(scale, min=1e-7)

                        x_scaled = x_fp32_clipped / scale
                        x_int = torch.round(x_scaled)
                        x_quant = torch.clamp(x_int, q_min, q_max)
                        x_dequant = (x_quant * scale).to(original_dtype)

                    return x_dequant

                def pre_hook(m, inp):
                    if not inp or inp[0] is None:
                        return inp
                    x = inp[0]
                    if not isinstance(x, torch.Tensor):
                        return inp

                    timestep_ratio = None
                    if hasattr(m, '_watcher_ref') and m._watcher_ref is not None:
                        if hasattr(m._watcher_ref, 'current_timestep_ratio'):
                            timestep_ratio = m._watcher_ref.current_timestep_ratio

                    bits_config = all_module_bits.get(module_name, {})
                    a_bit = bits_config.get('a', baseline_bits[1])

                    channel_wise_flag = False
                    if hasattr(m, '_watcher_ref') and hasattr(m._watcher_ref, 'channel_wise_enabled'):
                        channel_wise_flag = m._watcher_ref.channel_wise_enabled

                    prev_act = previous_activations.get(module_name, None)

                    y = q_act(x, a_bit, dynamic_mode=dynamic_mode,
                              timestep_ratio=timestep_ratio, channel_wise=channel_wise_flag,
                              prev_activation=prev_act, direction_threshold=direction_threshold)

                    try:
                        previous_activations[module_name] = x.detach().half()
                    except Exception:
                        previous_activations[module_name] = x.detach()

                    return (y,)

                return pre_hook

            if not hasattr(mod, '_watcher_ref') or mod._watcher_ref is None:
                if hasattr(model, '_pipeline_watcher') and isinstance(model._pipeline_watcher, StageBoundaryWatcher):
                    mod._watcher_ref = model._pipeline_watcher
                else:
                    mod._watcher_ref = StageBoundaryWatcher()

            mod.register_forward_pre_hook(make_pre_hook(name))
            hook_count += 1
