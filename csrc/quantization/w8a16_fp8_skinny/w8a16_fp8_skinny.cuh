// W8A16 FP8 skinny GEMM: out[M, N] = x[M, K] @ (w[N, K] * w_scale)^T (+ bias)
// for M <= 16, with BF16 activations, FP8 E4M3 weights and one FP32 weight
// scale. The activation is not quantized.
//
// mma.sync m16n8k16 f16 x f16 -> f32: token rows are the A rows, eight weight
// rows are one n8 B tile. E4M3 -> f16 is exact; x is rounded to f16 with
// saturation. In each 64-wide K chunk, lane q of a row group owns K
// [16q, 16q + 16) and loads those 16 weight bytes with one 16-byte load; mma
// step s uses bytes 4s .. 4s + 3, and the x fragments are read with the same
// permutation. The dot product does not depend on the K order, so no shuffles
// or weight repacking are needed.
//
// One CTA per 8 * NT weight rows; its KS warps split K and are reduced through
// shared memory. RH is the number of 8-token row halves (1 or 2).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm::w8a16_fp8_skinny {

constexpr int kChunk = 64;  // K elements per chunk, 64 weight bytes per row

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v16) {
  uint32_t d;
  asm("{\n .reg .b16 t;\n cvt.u16.u32 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}"
      : "=r"(d)
      : "r"(v16));
  return d;
}

// Two BF16 values (one 32-bit word) to f16x2, saturating.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
  const float lo = __uint_as_float(v << 16);
  const float hi = __uint_as_float(v & 0xffff0000u);
  uint32_t d;
  asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1,
                                        uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KS, int NT, int NCW, int RH>
__global__ void __launch_bounds__(32 * KS)
    w8a16_fp8_skinny_kernel(const __nv_bfloat16* __restrict__ x,
                            const uint8_t* __restrict__ w,
                            const float* __restrict__ w_scale,
                            const __nv_bfloat16* __restrict__ bias,
                            __nv_bfloat16* __restrict__ out, int M, int N,
                            int K, int x_stride) {
  static_assert(RH == 1 || RH == 2);
  __shared__ float red[KS > 1 ? KS - 1 : 1][NT][4][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, q = lane % 4;
  const int n0 = blockIdx.x * 8 * NT;
  const int per_warp = K / kChunk / KS;  // chunks per warp
  const int kc0 = warp * per_warp;

  float acc[NT][4];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

  for (int base = 0; base < per_warp; base += NCW) {
    uint4 wq[NCW][NT];
#pragma unroll
    for (int c = 0; c < NCW; ++c)
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int row = n0 + t * 8 + g;
        wq[c][t] = __ldg(
            reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K +
                                           (kc0 + base + c) * kChunk + q * 16));
      }
    uint4 xv[RH][NCW][2];
#pragma unroll
    for (int h = 0; h < RH; ++h)
#pragma unroll
      for (int c = 0; c < NCW; ++c) {
        const int tok = g + 8 * h;
        const uint4* p = reinterpret_cast<const uint4*>(
            x + static_cast<size_t>(tok) * x_stride +
            (kc0 + base + c) * kChunk + q * 16);
        const uint4 zero = make_uint4(0, 0, 0, 0);
        xv[h][c][0] = tok < M ? p[0] : zero;
        xv[h][c][1] = tok < M ? p[1] : zero;
      }
#pragma unroll
    for (int c = 0; c < NCW; ++c) {
      uint32_t xa[2][8];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (h < RH) {
          const uint32_t r[8] = {xv[h][c][0].x, xv[h][c][0].y, xv[h][c][0].z,
                                 xv[h][c][0].w, xv[h][c][1].x, xv[h][c][1].y,
                                 xv[h][c][1].z, xv[h][c][1].w};
#pragma unroll
          for (int i = 0; i < 8; ++i) xa[h][i] = bf16x2_to_f16x2(r[i]);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) xa[h][i] = 0u;
        }
      }
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const uint32_t wd[4] = {wq[c][t].x, wq[c][t].y, wq[c][t].z, wq[c][t].w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t b0 = e4m3x2_to_f16x2(wd[s] & 0xffffu);
          const uint32_t b1 = e4m3x2_to_f16x2(wd[s] >> 16);
          mma_f16(acc[t], xa[0][2 * s], xa[1][2 * s], xa[0][2 * s + 1],
                  xa[1][2 * s + 1], b0, b1);
        }
      }
    }
  }

  if constexpr (KS > 1) {
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp - 1][t][i][lane] = acc[t][i];
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int v = 0; v < KS - 1; ++v)
#pragma unroll
      for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] += red[v][t][i][lane];
  }

  const float scale = __ldg(w_scale);
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int col = n0 + t * 8 + 2 * q;
    float b0 = 0.f, b1 = 0.f;
    if (bias != nullptr) {
      b0 = __bfloat162float(bias[col]);
      b1 = __bfloat162float(bias[col + 1]);
    }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int tok = 8 * hh + g;
      if (tok >= M) continue;
      __nv_bfloat162 o;
      o.x = __float2bfloat16_rn(acc[t][2 * hh] * scale + b0);
      o.y = __float2bfloat16_rn(acc[t][2 * hh + 1] * scale + b1);
      *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tok) * N +
                                         col) = o;
    }
  }
}

template <int KS, int NT, int NCW, int RH>
cudaError_t launch(const __nv_bfloat16* x, const uint8_t* w,
                   const float* w_scale, const __nv_bfloat16* bias,
                   __nv_bfloat16* out, int M, int N, int K, int x_stride,
                   cudaStream_t stream) {
  w8a16_fp8_skinny_kernel<KS, NT, NCW, RH>
      <<<N / (8 * NT), 32 * KS, 0, stream>>>(x, w, w_scale, bias, out, M, N, K,
                                             x_stride);
  return cudaGetLastError();
}

}  // namespace vllm::w8a16_fp8_skinny
