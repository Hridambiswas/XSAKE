// The Python side of the kernel: checks the tensors, then calls the C++ or CUDA code.
#include <torch/extension.h>

#include "reference.h"
#ifdef XSAKE_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "block_sparse_attention.h"
#endif

namespace {

struct Sizes {
  int batch, heads, seq, dim;
};

Sizes check_inputs(const torch::Tensor& q, const torch::Tensor& k,
                   const torch::Tensor& v, int64_t block_size) {
  TORCH_CHECK(q.dim() == 4, "q must be [batch, heads, seq, dim]");
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(),
              "q, k and v must have the same shape");
  for (const auto& x : {q, k, v}) {
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kFloat16,
                "q, k and v must be float32 or float16");
    TORCH_CHECK(x.scalar_type() == q.scalar_type(), "q, k and v must have the same dtype");
    TORCH_CHECK(x.device() == q.device(), "q, k and v must be on the same device");
    TORCH_CHECK(x.is_contiguous(), "q, k and v must be contiguous");
  }
  TORCH_CHECK(block_size > 0 && q.size(2) % block_size == 0,
              "block_size must divide the sequence length");
  return {int(q.size(0)), int(q.size(1)), int(q.size(2)), int(q.size(3))};
}

torch::Tensor forward_cpu(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                          torch::Tensor mask, int64_t block_size, double scale,
                          bool causal) {
  const Sizes s = check_inputs(q, k, v, block_size);
  const int64_t blocks = s.seq / block_size;
  TORCH_CHECK(q.is_cpu() && mask.is_cpu(), "forward_cpu needs CPU tensors");
  TORCH_CHECK(q.scalar_type() == torch::kFloat32, "the CPU reference only takes float32");
  TORCH_CHECK(mask.scalar_type() == torch::kUInt8 && mask.is_contiguous() &&
                  mask.numel() == s.heads * blocks * blocks,
              "mask must be uint8 [heads, blocks, blocks]");
  torch::Tensor out = torch::empty_like(q);
  xsake::attention_reference(q.data_ptr<float>(), k.data_ptr<float>(),
                             v.data_ptr<float>(), mask.data_ptr<uint8_t>(), s.batch,
                             s.heads, s.seq, s.dim, int(block_size), float(scale), causal,
                             out.data_ptr<float>());
  return out;
}

#ifdef XSAKE_WITH_CUDA
// The float16 kernel loads 16 bytes at once, and the GPU can only do that from an
// address that is a multiple of 16. A slice of a larger tensor can start anywhere.
torch::Tensor aligned(const torch::Tensor& x) {
  return reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 ? x : x.clone();
}

torch::Tensor forward_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                           torch::Tensor row_start, torch::Tensor kv_index,
                           int64_t block_size, double scale, bool causal,
                           int64_t last_step) {
  const Sizes s = check_inputs(q, k, v, block_size);
  TORCH_CHECK(q.is_cuda(), "forward_cuda needs GPU tensors");
  TORCH_CHECK(s.dim == 32 || s.dim == 64, "dim must be 32 or 64 on the GPU");
  TORCH_CHECK(last_step >= xsake::kLoadStep && last_step <= xsake::kAllSteps,
              "last_step must be 0, 1, 2 or 3");
  TORCH_CHECK(block_size % 32 == 0, "block_size must be a multiple of 32 on the GPU");
  for (const auto& x : {row_start, kv_index}) {
    TORCH_CHECK(x.scalar_type() == torch::kInt32 && x.is_contiguous() &&
                    x.device() == q.device(),
                "the kept block lists must be int32 and on the same GPU as q");
  }
  TORCH_CHECK(row_start.numel() == s.heads * (s.seq / block_size) + 1,
              "row_start does not fit the heads and blocks of q");

  // Launch on the GPU of q, and in the queue PyTorch uses for it.
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(q.device().index());
  torch::Tensor out = torch::empty_like(q);
  const bool is_half = q.scalar_type() == torch::kFloat16;
  if (is_half) q = aligned(q), k = aligned(k), v = aligned(v);
  xsake::block_sparse_attention(
      is_half ? xsake::Number::kFloat16 : xsake::Number::kFloat32, q.data_ptr(),
      k.data_ptr(), v.data_ptr(), row_start.data_ptr<int>(), kv_index.data_ptr<int>(),
      s.batch, s.heads, s.seq, s.dim, int(block_size), float(scale), causal,
      out.data_ptr(), stream.stream(), int(last_step));
  return out;
}
#endif

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("forward_cpu", &forward_cpu);
#ifdef XSAKE_WITH_CUDA
  module.def("forward_cuda", &forward_cuda);
#endif
}
