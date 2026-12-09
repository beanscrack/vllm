# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W8A16 FP8 skinny GEMM (SM12x): `x @ (w * w_scale).T + bias` for 1..16 rows."""

import pytest
import torch

import vllm._custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(120)
    or not hasattr(torch.ops._C, "w8a16_fp8_skinny_mm"),
    reason="w8a16_fp8_skinny_mm needs an SM12x device",
)

# N x K: tuned shapes and ones whose tile has to shrink (N % 16, K % 512).
SHAPES = [(12288, 2048), (2048, 4096), (9216, 2048), (1032, 2048), (2048, 576)]


def _reference(x, w, w_scale, bias):
    # The kernel rounds x to FP16 (E4M3 weights convert exactly) and
    # accumulates in FP32.
    out = x.half().float() @ (w.float() * w_scale).t()
    return out if bias is None else out + bias.float()


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16])
@pytest.mark.parametrize("with_bias", [False, True])
@torch.inference_mode()
def test_w8a16_fp8_skinny_mm(n, k, m, with_bias):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(n, k, device="cuda") * 64).to(torch.float8_e4m3fn)
    w_scale = torch.tensor([0.01], device="cuda")
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if with_bias else None

    out = ops.w8a16_fp8_skinny_mm(x, w, w_scale, bias)

    # Up to one BF16 ulp from rounding the FP32 result.
    ref = _reference(x, w, w_scale, bias)
    torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2**-7)


@torch.inference_mode()
def test_w8a16_fp8_skinny_mm_strided_rows():
    """A column slice of a wider activation reads the same rows as a copy."""
    torch.manual_seed(0)
    wide = torch.randn(5, 3072, device="cuda", dtype=torch.bfloat16)
    x = wide[:, :2048]
    w = (torch.randn(4096, 2048, device="cuda") * 64).to(torch.float8_e4m3fn)
    w_scale = torch.tensor([0.01], device="cuda")

    out = ops.w8a16_fp8_skinny_mm(x, w, w_scale)

    assert torch.equal(out, ops.w8a16_fp8_skinny_mm(x.contiguous(), w, w_scale))
