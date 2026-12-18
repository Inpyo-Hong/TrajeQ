"""TrajeQ model loading, quantization, and generation."""
from __future__ import annotations
import torch

from pyramid_dit.pyramid_dit_for_video_gen_pipeline import PyramidDiTForVideoGeneration
from quant_pyramid_dit.hooks import StageBoundaryWatcher
from quant_utils import swap_linear_to_quant, attach_activation_hooks


def map_dtype(dtype_str: str):
    if dtype_str == "bf16":
        return torch.bfloat16, True
    if dtype_str == "fp16":
        return torch.float16, True
    if dtype_str == "fp32":
        return torch.float32, False
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def map_vae_dtype(dtype_str: str):
    if dtype_str == "fp32":
        return torch.float32
    if dtype_str == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported VAE precision: {dtype_str}")


def build_and_quantize_model(args, device: torch.device, torch_dtype):
    """Load the Pyramid-Flow model and apply TrajeQ quantization."""
    baseline_bits = args.baseline_bits

    print(f"[Quant] --- Quantization Policy ---")
    print(f"[Quant] Activation Quant:  Dynamic-{args.dynamic_act_mode}")
    print(f"[Quant] Baseline Bits (W,A): {baseline_bits}")
    print(f"[Quant] VAE Precision:       {args.vae_precision}")
    print(f"[Quant] -----------------------------")

    model = PyramidDiTForVideoGeneration(
        args.model_path, args.dtype,
        model_name=args.model_name, model_variant=args.variant
    )

    vae_dtype = map_vae_dtype(args.vae_precision)
    model.vae.to(device, dtype=vae_dtype)

    model.dit.to(device, dtype=torch_dtype)
    model.text_encoder.to(device, dtype=torch_dtype)

    if args.save_memory:
        model.vae.enable_tiling()

    pipeline_watcher = StageBoundaryWatcher()
    model._pipeline_watcher = pipeline_watcher
    pipeline_watcher.channel_wise_enabled = getattr(args, 'channel_wise', False)
    pipeline_watcher.use_timestep_schedule = getattr(args, 'use_timestep_schedule', False)

    # Wrap DiT forward to track timestep ratio
    original_dit_forward = model.dit.forward

    def timestep_aware_forward(sample, encoder_hidden_states=None, encoder_attention_mask=None,
                               pooled_projections=None, timestep_ratio=None, **kwargs):
        if timestep_ratio is not None and hasattr(timestep_ratio, 'item'):
            t_ratio = timestep_ratio.item() if timestep_ratio.numel() == 1 else timestep_ratio[0].item()
        elif timestep_ratio is not None and isinstance(timestep_ratio, (int, float)):
            t_ratio = timestep_ratio
        else:
            t_ratio = None

        pipeline_watcher.set_timestep(timestep=timestep_ratio, timestep_ratio=t_ratio)

        return original_dit_forward(
            sample=sample, encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            pooled_projections=pooled_projections,
            timestep_ratio=timestep_ratio, **kwargs
        )

    model.dit.forward = timestep_aware_forward

    use_mixed_precision = getattr(args, 'use_mixed_precision', True)
    layer_configs = swap_linear_to_quant(
        model.dit, baseline_bits, use_mixed_precision=use_mixed_precision, args=args
    )

    if baseline_bits[1] < 16:
        attach_activation_hooks(
            model, baseline_bits, args.dynamic_act_mode,
            layer_configs=layer_configs, use_mixed_precision=use_mixed_precision,
            direction_threshold=args.direction_threshold,
            caq_enabled=getattr(args, 'timestep_aware', True),
            use_timestep_schedule=getattr(args, 'use_timestep_schedule', False),
        )

    return model


@torch.no_grad()
def generate_frames(model, args, prompt: str, torch_dtype, use_amp: bool, generator=None):
    """Generate video frames for a given prompt."""
    with torch.cuda.amp.autocast(enabled=use_amp, dtype=torch_dtype):
        frames = model.generate(
            prompt=prompt,
            num_inference_steps=args.steps,
            video_num_inference_steps=args.video_steps,
            height=args.height, width=args.width, temp=args.temp,
            guidance_scale=args.guidance, video_guidance_scale=args.video_guidance,
            output_type="pil",
            save_memory=args.save_memory,
            callback_watcher=model._pipeline_watcher,
            generator=generator,
        )
    return frames
