# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms import current_platform
from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .base import Fp8LinearLayerConfig
from .flashinfer import FlashInferFp8LinearKernel

# Largest token count run as W8A16.
MAX_SKINNY_TOKENS = 16


class W8A16SkinnyFp8LinearKernel(FlashInferFp8LinearKernel):
    """Per-tensor FP8 linear for SM12x that runs up to 16 tokens as W8A16
    (BF16 activations, no activation quantization) and larger batches on
    FlashInfer's FP8 GEMM. Both read the same weight tensor."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_device_capability_family(120):
            return False, "requires an SM12x device."
        if not hasattr(torch.ops._C, "w8a16_fp8_skinny_mm"):
            return False, "w8a16_fp8_skinny_mm is not built."
        if envs.VLLM_BATCH_INVARIANT:
            return False, "not batch invariant."
        return super().is_supported(compute_capability)

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.input_dtype != torch.bfloat16 or c.out_dtype not in (
            None,
            torch.bfloat16,
        ):
            return False, "requires bfloat16 activations and output."
        n, k = c.weight_shape
        if n % 8 or k % 64:
            return False, "requires N % 8 == 0 and K % 64 == 0."
        return super().can_implement(c)

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        # Small batches skip the activation quantization.
        return None

    def input_quant_key(self) -> QuantKey | None:
        return None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w, w_s, x_s, _ = self._get_layer_params(layer)
        out = _w8a16_skinny_fp8_mm_op(x.reshape(-1, x.shape[-1]), w, w_s, x_s, bias)
        return out.view(*x.shape[:-1], w.shape[1])


def _w8a16_skinny_fp8_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    # weight is the [K, N] view of the [N, K] checkpoint tensor.
    if x.shape[0] <= MAX_SKINNY_TOKENS:
        return ops.w8a16_fp8_skinny_mm(x, weight.t(), weight_scale, bias)
    x_q, x_s = ops.scaled_fp8_quant(x, input_scale)
    return flashinfer_scaled_fp8_mm(
        x_q, weight, out_dtype=x.dtype, scale_a=x_s, scale_b=weight_scale, bias=bias
    )


def _w8a16_skinny_fp8_mm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[1])


direct_register_custom_op(
    "w8a16_skinny_fp8_mm",
    _w8a16_skinny_fp8_mm,
    fake_impl=_w8a16_skinny_fp8_mm_fake,
)
_w8a16_skinny_fp8_mm_op = eager_bypass_custom_op(
    "w8a16_skinny_fp8_mm", _w8a16_skinny_fp8_mm
)
