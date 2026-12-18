<h1 align="center">TrajeQ: Trajectory-Preserving Flow Matching Quantization for Low-Bit Video Generation</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=NQMitBFYEQ">
    <img src="https://img.shields.io/badge/ICLR-2027-111827?style=flat" alt="ICLR 2027">
  </a>
  <a href="https://inpyo-hong.github.io/TrajeQ_Project_Page/">
    <img src="https://img.shields.io/badge/Project_Page-Open-black?style=flat&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
</p>

<p align="center">
  <a href="https://sites.google.com/view/inpyohong/%ED%99%88">Inpyo Hong</a>,
  Hyojeong Lee,
  Jeongeun Kim,
  Youngwan Jo,
  Seungyeon Choi,
  <a href="https://delab.yonsei.ac.kr/sanghyun/">Sanghyun Park</a><sup>*</sup><br>
  <a href="https://cs.yonsei.ac.kr/csai/index.do">Yonsei University</a> &middot; <a href="https://delab.yonsei.ac.kr/">Data Engineering Lab</a><br>
  <sup>*</sup>Corresponding author
</p>

Official PyTorch implementation of **TrajeQ**, a post-training quantization (PTQ) framework for flow matching-based video generation.

## 🔥 News

- **[2026.12.17]** 🎉 TrajeQ was accepted to ICLR 2027.
- **[2026.12.18]** 🚀 We have released the official PyTorch implementation of TrajeQ.

## Overview

TrajeQ preserves the geometric integrity of flow matching trajectories under low-bit quantization. It combines:

| Component | Description |
|-----------|-------------|
| **CAQ** | Curvature-Adaptive Quantization adds one activation bit when the activation-direction change exceeds `--direction_threshold`. |
| **DBP** | Directional Bottleneck Preservation keeps selected embedding and normalization layers at their original precision to reduce trajectory drift. |

<p align="center">
  <a href="paper_assets/figures/Main_Figure.jpg">
    <img src="paper_assets/figures/Main_Figure.jpg" width="100%" alt="CAQ uses changes in activation direction to select timesteps for bit boosting. DBP ranks layers by directional sensitivity and keeps selected layers in FP16.">
  </a><br>
  <strong>Method overview (Figure 2).</strong> CAQ adapts precision across timesteps (left) and DBP across layers (right).
</p>

## Installation

These examples use an NVIDIA GPU with CUDA 11.8 or 12.1. From the TrajeQ repository root, run the following Bash commands to create a Conda environment and install the [dependencies](requirements.txt).

```bash
conda create -n trajeq python=3.8 -y
conda activate trajeq
python -m pip install -r requirements.txt
```

TrajeQ uses [Pyramid Flow](https://github.com/jy0205/Pyramid-Flow/tree/a012faa1dc4d71301a7a153c7f9554c081947ea2) (commit `a012faa`) with a [stage tracking patch](patches/pyramid-flow.patch).

## Base Model

Our primary experiments use [Pyramid Flow miniFLUX (768p)](https://huggingface.co/rain1011/pyramid-flow-miniflux). Download the 768p checkpoint, VAE, text encoders, and tokenizers with the Hugging Face CLI.

```bash
hf download rain1011/pyramid-flow-miniflux \
    --local-dir ./checkpoints/pyramid-flow-miniflux \
    --exclude "diffusion_transformer_384p/*" "diffusion_transformer_image/*"
```

## Usage

Both examples use the default W6A6 baseline (`--baseline_bits 6 6`).

### Single Video Generation

```bash
python inference.py \
    --model_path ./checkpoints/pyramid-flow-miniflux \
    --prompt "cliff" \
    --save_memory \
    --out output.mp4
```

### Batch Generation

Add one prompt per line to `prompts.txt`. Batch generation uses a single seeded `torch.Generator` and processes prompts in file order.

```bash
python inference.py \
    --model_path ./checkpoints/pyramid-flow-miniflux \
    --prompts_file prompts.txt \
    --out_dir ./samples \
    --save_memory
```

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--baseline_bits W A` | `6 6` | Base bit-widths for weights and activations. |
| `--direction_threshold` | `0.25` | Cosine distance threshold (τ) for CAQ bit boosting. |
| `--disable_timestep_aware` | `False` | Disable CAQ bit boosting. |
| `--save_memory` | `False` | Enable VAE tiling to reduce memory usage. |

For the full list of arguments, run `python inference.py --help` or see [`args.py`](args.py).

<!--
## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hong2027trajeq,
  title     = {{TrajeQ}: Trajectory-Preserving Flow Matching Quantization for Low-Bit Video Generation},
  author    = {Hong, Inpyo and Lee, Hyojeong and Kim, Jeongeun and Jo, Youngwan and Choi, Seungyeon and Park, Sanghyun},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
-->
