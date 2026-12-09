#include <torch/csrc/stable/tensor.h>

#include <optional>

#include "../../torch_utils.h"
#include "w8a16_fp8_skinny.cuh"

namespace vllm::w8a16_fp8_skinny {
namespace {

struct Config {
  int ks, nt, ncw;
};

// Tile per shape class, measured on RTX PRO 6000 Blackwell (SM120). A shape
// the tile does not divide runs one n8 tile and one chunk per warp step.
Config pick_config(int M, int N, int K) {
  Config c;
  if (K >= 4096)
    c = {8, 1, 4};
  else if (N >= 8192)
    c = M <= 8 ? Config{4, 1, 4} : Config{4, 2, 2};
  else if (N <= 1024)
    c = {16, 1, 1};
  else
    c = K <= 512 ? Config{8, 1, 1} : Config{8, 1, 4};
  if (N % (8 * c.nt) || K % (kChunk * c.ks * c.ncw)) {
    c = {8, 1, 1};
    while (K % (kChunk * c.ks)) c.ks /= 2;
  }
  return c;
}

template <int RH>
cudaError_t dispatch(Config c, const __nv_bfloat16* x, const uint8_t* w,
                     const float* w_scale, const __nv_bfloat16* bias,
                     __nv_bfloat16* out, int M, int N, int K, int x_stride,
                     cudaStream_t stream) {
#define W8A16_CASE(KS, NT, NCW)                                       \
  if (c.ks == KS && c.nt == NT && c.ncw == NCW)                       \
    return launch<KS, NT, NCW, RH>(x, w, w_scale, bias, out, M, N, K, \
                                   x_stride, stream);
  W8A16_CASE(16, 1, 1)
  W8A16_CASE(8, 1, 4)
  W8A16_CASE(8, 1, 1)
  W8A16_CASE(4, 2, 2)
  W8A16_CASE(4, 1, 4)
  W8A16_CASE(4, 1, 1)
  W8A16_CASE(2, 1, 1)
  W8A16_CASE(1, 1, 1)
#undef W8A16_CASE
  return cudaErrorInvalidConfiguration;
}

}  // namespace
}  // namespace vllm::w8a16_fp8_skinny

void w8a16_fp8_skinny_mm(torch::stable::Tensor& out,
                         torch::stable::Tensor const& x,
                         torch::stable::Tensor const& weight,
                         torch::stable::Tensor const& weight_scale,
                         std::optional<torch::stable::Tensor> const& bias) {
  using torch::headeronly::ScalarType;
  using namespace vllm::w8a16_fp8_skinny;
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16 &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "x and out must be bfloat16");
  STD_TORCH_CHECK(weight.scalar_type() == ScalarType::Float8_e4m3fn,
                  "weight must be float8_e4m3fn");
  STD_TORCH_CHECK(weight_scale.scalar_type() == ScalarType::Float &&
                      weight_scale.numel() == 1,
                  "weight_scale must be one float32 value");
  STD_TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
                  "x, weight and out must be 2D");
  const int M = x.size(0), K = x.size(1), N = weight.size(0);
  STD_TORCH_CHECK(M >= 1 && M <= 16, "w8a16_fp8_skinny_mm supports 1..16 rows");
  STD_TORCH_CHECK(weight.size(1) == K && weight.is_contiguous(),
                  "weight must be a contiguous [N, K] tensor");
  STD_TORCH_CHECK(N % 8 == 0 && K % kChunk == 0,
                  "N must be a multiple of 8 and K a multiple of 64");
  STD_TORCH_CHECK(x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                  "x rows must be contiguous and 16-byte aligned");
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.is_contiguous(),
                  "out must be a contiguous [M, N] tensor");
  if (bias.has_value())
    STD_TORCH_CHECK(bias->scalar_type() == ScalarType::BFloat16 &&
                        bias->numel() == N && bias->is_contiguous(),
                    "bias must be a contiguous bfloat16 [N] tensor");

  const Config c = pick_config(M, N, K);
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint8_t*>(weight.data_ptr());
  const auto* sp = reinterpret_cast<const float*>(weight_scale.data_ptr());
  const auto* bp =
      bias.has_value()
          ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
          : nullptr;
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  const int x_stride = x.stride(0);
  cudaError_t err;
  if (M <= 8)
    err = dispatch<1>(c, xp, wp, sp, bp, op, M, N, K, x_stride, stream);
  else
    err = dispatch<2>(c, xp, wp, sp, bp, op, M, N, K, x_stride, stream);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "w8a16_fp8_skinny_mm: ", cudaGetErrorString(err));
}
