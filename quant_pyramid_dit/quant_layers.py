from __future__ import annotations
from typing import Optional
import torch, torch.nn as nn, torch.nn.functional as F

EPS = 1e-8


class QuantLinear(nn.Linear):
    """
    Linear layer with simulation-style per-channel weight quantization.
    Optional INT8 storage is available through pack_weight(), but the main
    TrajeQ path uses quantize-dequantize computation with FP weights retained.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True, bit_w: int = 8):
        super().__init__(in_features, out_features, bias)
        self.bit_w = bit_w

        if bit_w < 16:
            self.register_buffer('weight_int8', torch.zeros(out_features, in_features, dtype=torch.int8))
            self.register_buffer('weight_scale', torch.zeros(out_features, dtype=torch.float32))
            self._int8_packed = False
        else:
            self.weight_int8 = None
            self.weight_scale = None
            self._int8_packed = False

        self.register_buffer('scale_w', None)

    def set_bit(self, b: int) -> None:
        self.bit_w = b

    def pack_weight(self, weight_fp: torch.Tensor) -> None:
        """Pack FP weight to INT8 storage for memory compression."""
        if self.bit_w >= 16:
            self.weight.data.copy_(weight_fp)
            self._int8_packed = False
            return

        w_fp32 = weight_fp.float()
        w_absmax = w_fp32.abs().max(dim=1, keepdim=True)[0]

        q_max = 2 ** (self.bit_w - 1) - 1
        q_min = -(2 ** (self.bit_w - 1))

        scale = w_absmax / q_max
        scale = torch.clamp(scale, min=EPS)

        w_scaled = w_fp32 / scale
        w_quantized = torch.clamp(w_scaled.round(), q_min, q_max)
        w_int8 = w_quantized.to(torch.int8)

        self.weight_int8.copy_(w_int8)
        self.weight_scale.copy_(scale.squeeze())
        self._int8_packed = True

        if hasattr(self, '_parameters') and 'weight' in self._parameters:
            self._parameters.pop('weight')
        if hasattr(self, 'weight'):
            delattr(self, 'weight')

    def _qw(self) -> torch.Tensor:
        """Get dequantized weights for computation."""
        if self._int8_packed and self.weight_int8 is not None and self.weight_scale is not None:
            with torch.cuda.amp.autocast(enabled=False):
                w_int8_fp32 = self.weight_int8.float()
                scale = self.weight_scale.float().view(-1, 1)
                w_dequant = w_int8_fp32 * scale
            return w_dequant

        if self.bit_w >= 16:
            if hasattr(self, 'weight') and self.weight is not None:
                return self.weight
            else:
                raise RuntimeError("Weight parameter missing for bit_w >= 16")

        if not hasattr(self, 'weight') or self.weight is None:
            raise RuntimeError(f"Weight missing (bit_w={self.bit_w}, packed={self._int8_packed})")

        with torch.cuda.amp.autocast(enabled=False):
            weight_fp32 = self.weight.float()
            q_min = -(2 ** (self.bit_w - 1))
            q_max = 2 ** (self.bit_w - 1) - 1

            if self.scale_w is not None and self.scale_w.numel() > 0:
                scale = self.scale_w.float().view(-1, 1)
                scale = scale.clamp(min=EPS)
            else:
                amax = weight_fp32.detach().abs().max()
                scale = amax / (q_max + EPS)
                scale = torch.clamp(scale, min=EPS)

            w_scaled = weight_fp32 / scale
            w_quantized_int = torch.clamp(w_scaled.round(), q_min, q_max)
            w_dequant = w_quantized_int * scale

        return w_dequant

    def forward(self, x):
        w = self._qw()
        w_casted = w.to(x.dtype)
        bias_casted = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_casted, bias_casted)


class QuantAct(nn.Module):
    """Activation quantization module with symmetric signed quantization."""
    def __init__(self, bit_a: int = 8, fixed_scale: Optional[float] = None):
        super().__init__()
        self.bit_a = bit_a
        self.fixed_scale = fixed_scale

    def set_bit(self, b: int) -> None:
        self.bit_a = b

    def set_scale(self, s: Optional[float]) -> None:
        self.fixed_scale = s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bit_a >= 16:
            return x

        with torch.cuda.amp.autocast(enabled=False):
            x_fp32 = x.float()

            if self.fixed_scale is not None:
                s = torch.as_tensor(self.fixed_scale, device=x_fp32.device, dtype=torch.float32)
            else:
                amax = x_fp32.detach().abs().max()
                q_max = 2 ** (self.bit_a - 1) - 1
                s = amax / (q_max + EPS)

            s = torch.clamp(s, min=EPS)

            q_max = 2 ** (self.bit_a - 1) - 1
            q_min = -(2 ** (self.bit_a - 1))

            q = torch.clamp((x_fp32 / s).round(), q_min, q_max)
            y = q * s
            y = torch.nan_to_num(y)

        return y.to(dtype=x.dtype)
