# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M FP8 linear on SM12x: W8A16 skinny kernel vs. FP8 GEMM paths.

Times ``ops.w8a16_fp8_skinny_mm`` (BF16 activations, per-tensor FP8 weight)
against the static per-tensor FP8 path it replaces for M <= 16
(``scaled_fp8_quant`` + ``flashinfer_scaled_fp8_mm``) and against
``cutlass_scaled_mm``. CUPTI timing, CUDA graph, cold L2.

    python benchmarks/kernels/benchmark_w8a16_fp8_skinny.py
    python benchmarks/kernels/benchmark_w8a16_fp8_skinny.py --shapes 4096x2048
"""

import argparse
import statistics

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm import _custom_ops as ops
from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

# (N, K) of the FP8 linears of Qwen4-35B-A3B (GDN in_proj_qkvz, attention qkv,
# o_proj / out_proj) and generic square-ish projections.
DEFAULT_SHAPES = [(12288, 2048), (9216, 2048), (2048, 4096), (4096, 2048), (2048, 2048)]
DEFAULT_M = [1, 2, 4, 8, 12, 16]


def time_us(fn, args: tuple, repeat: int) -> float:
    times = bench_gpu_time_with_cupti(
        fn,
        input_args=args,
        use_cuda_graph=True,
        cold_l2_cache=True,
        repeat_iters=repeat,
    )
    return statistics.median(times) * 1000


def skinny(x, w, w_scale, x_scale):
    return ops.w8a16_fp8_skinny_mm(x, w, w_scale)


def flashinfer(x, w, w_scale, x_scale):
    x_fp8 = ops.scaled_fp8_quant(x, x_scale)[0]
    return flashinfer_scaled_fp8_mm(x_fp8, w.t(), x_scale, w_scale, torch.bfloat16)


def cutlass(x, w, w_scale, x_scale):
    x_fp8 = ops.scaled_fp8_quant(x, x_scale)[0]
    return ops.cutlass_scaled_mm(x_fp8, w.t(), x_scale, w_scale, torch.bfloat16)


def bench_shape(n: int, k: int, m: int, repeat: int) -> dict[str, float]:
    torch.manual_seed(0)
    w = (torch.randn(n, k, device="cuda") * 3).to(torch.float8_e4m3fn)
    w_scale = torch.tensor([0.0123], device="cuda")
    x_scale = torch.tensor([0.05], device="cuda")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    args = (x, w, w_scale, x_scale)

    ref = x.float() @ (w.float() * w_scale).t()
    torch.testing.assert_close(skinny(*args).float(), ref, atol=1e-2, rtol=2**-7)
    return {
        fn.__name__: time_us(fn, args, repeat) for fn in (skinny, flashinfer, cutlass)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", help="NxK, e.g. 12288x2048")
    parser.add_argument("--m", type=int, nargs="+", default=DEFAULT_M)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()
    shapes = (
        [tuple(int(v) for v in s.split("x")) for s in args.shapes]
        if args.shapes
        else DEFAULT_SHAPES
    )
    print(f"{torch.cuda.get_device_name()}, latency in us, weight GB/s for skinny")
    cols = ("N", 6), ("K", 5), ("M", 3), ("skinny", 8), ("flashinfer", 10)
    print(" ".join(f"{c:>{w}}" for c, w in (*cols, ("cutlass", 8), ("GB/s", 6))))
    for n, k in shapes:
        for m in args.m:
            r = bench_shape(n, k, m, args.repeat)
            gbs = (n * k + 2 * m * (n + k)) / r["skinny"] / 1e3
            print(
                f"{n:>6} {k:>5} {m:>3} {r['skinny']:>8.2f} {r['flashinfer']:>10.2f} "
                f"{r['cutlass']:>8.2f} {gbs:>6.0f}"
            )


if __name__ == "__main__":
    main()
