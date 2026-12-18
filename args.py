"""TrajeQ command-line argument parsing."""
from __future__ import annotations
import argparse


def parse_args():
    ap = argparse.ArgumentParser(
        description="TrajeQ: Trajectory-Preserving Flow Matching Quantization for Low-bit Video Generation"
    )

    g_model = ap.add_argument_group("Model and Environment")
    g_model.add_argument("--model_path", type=str, required=True)
    g_model.add_argument("--model_name", type=str, default="pyramid_flux",
                         choices=["pyramid_flux", "pyramid_mmdit"])
    g_model.add_argument("--variant", type=str, default="diffusion_transformer_768p",
                         choices=["diffusion_transformer_384p", "diffusion_transformer_768p"])
    g_model.add_argument("--dtype", type=str, default="fp16", choices=["bf16", "fp16", "fp32"])
    g_model.add_argument("--save_memory", action="store_true", help="Enable VAE tiling")

    g_io = ap.add_argument_group("Input and Output")
    g_io.add_argument("--prompt", type=str, default=None)
    g_io.add_argument("--prompts_file", type=str, default=None)
    g_io.add_argument("--out", type=str, default="./output.mp4")
    g_io.add_argument("--out_dir", type=str, default="./samples")

    g_gen = ap.add_argument_group("Generation Hyperparameters")
    g_gen.add_argument("--width", type=int, default=1280)
    g_gen.add_argument("--height", type=int, default=768)
    g_gen.add_argument("--temp", type=int, default=16)
    g_gen.add_argument("--steps", type=int, nargs=3, default=[20, 20, 20])
    g_gen.add_argument("--video_steps", type=int, nargs=3, default=[10, 10, 10])
    g_gen.add_argument("--guidance", type=float, default=7.0)
    g_gen.add_argument("--video_guidance", type=float, default=5.0)
    g_gen.add_argument("--fps", type=int, default=24)
    g_gen.add_argument("--seed", type=int, default=42)

    g_quant = ap.add_argument_group("Quantization Parameters")
    g_quant.add_argument("--vae_precision", type=str, default="fp32", choices=["fp32", "bf16"])
    g_quant.add_argument("--baseline_bits", type=int, nargs=2, default=[6, 6],
                         help="[W, A] bits for quantization")
    g_quant.add_argument("--dynamic_act_mode", type=str, default="amax",
                         choices=["amax", "minmax"])
    g_quant.add_argument("--use_mixed_precision", action="store_true", default=True)
    g_quant.add_argument("--disable_mixed_precision", dest='use_mixed_precision',
                         action="store_false")

    g_trajeq = ap.add_argument_group("TrajeQ Parameters")
    g_trajeq.add_argument("--timestep_aware", dest="timestep_aware", action="store_true",
                          default=True, help="Enable CAQ direction-based bit boosting")
    g_trajeq.add_argument("--disable_timestep_aware", dest="timestep_aware",
                          action="store_false", help="Disable CAQ direction-based bit boosting")
    g_trajeq.add_argument("--channel_wise", dest="channel_wise", action="store_true",
                          default=True, help="Enable channel-wise activation quantization")
    g_trajeq.add_argument("--disable_channel_wise", dest="channel_wise",
                          action="store_false", help="Disable channel-wise activation quantization")
    g_trajeq.add_argument("--use_timestep_schedule", action="store_true", default=False,
                          help="Enable optional fixed timestep-ratio bit schedule")
    g_trajeq.add_argument("--temporal_attn_bits", type=int, nargs=2, default=[8, 8])
    g_trajeq.add_argument("--cross_attn_bits", type=int, nargs=2, default=[8, 8])
    g_trajeq.add_argument("--direction_threshold", type=float, default=0.25)

    return ap.parse_args()
