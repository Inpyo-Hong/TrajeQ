"""
TrajeQ: Trajectory-Preserving Flow Matching Quantization for Low-bit Video Generation

Usage:
    python inference.py \
        --model_path /path/to/model \
        --baseline_bits 6 6 \
        --prompt "Your prompt here"
"""
from __future__ import annotations
import os
import torch
from diffusers.utils import export_to_video

from helpers import add_repo_root_to_sys_path, read_prompts_file
add_repo_root_to_sys_path()

from args import parse_args
from model_builder import build_and_quantize_model, generate_frames, map_dtype


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.prompts_file is None and args.prompt is None:
        raise ValueError("Provide --prompt or --prompts_file.")
    if args.prompts_file is not None and not os.path.exists(args.prompts_file):
        raise FileNotFoundError(f"Prompts file not found: {args.prompts_file}")

    torch_dtype, use_amp = map_dtype(args.dtype)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    print(f"[TrajeQ] Using seed: {args.seed}")

    model = build_and_quantize_model(args, device, torch_dtype)

    # Single prompt
    if args.prompts_file is None:
        frames = generate_frames(model, args, args.prompt, torch_dtype, use_amp, generator)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        export_to_video(frames, args.out, fps=args.fps)
        print(f"[TrajeQ] Saved -> {args.out}")
        return

    # Multi-prompt
    prompts = read_prompts_file(args.prompts_file)
    if not prompts:
        raise ValueError(f"No prompts found in {args.prompts_file}")

    os.makedirs(args.out_dir, exist_ok=True)
    pad = max(4, len(str(len(prompts) - 1)))

    for i, p in enumerate(prompts):
        out_path = os.path.join(args.out_dir, f"sample_{i:0{pad}d}.mp4")
        print(f"[TrajeQ] ({i + 1}/{len(prompts)}) generating -> {out_path}")

        # Reset state between videos
        if hasattr(model, '_pipeline_watcher'):
            model._pipeline_watcher.stage_idx = 0
            if hasattr(model._pipeline_watcher, 'current_timestep'):
                model._pipeline_watcher.current_timestep = None
            if hasattr(model._pipeline_watcher, 'current_timestep_ratio'):
                model._pipeline_watcher.current_timestep_ratio = None

        if hasattr(model, '_previous_activations'):
            model._previous_activations.clear()

        frames = generate_frames(model, args, p, torch_dtype, use_amp, generator)
        export_to_video(frames, out_path, fps=args.fps)
        del frames
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[TrajeQ] All done -> {args.out_dir}")


if __name__ == "__main__":
    main()
