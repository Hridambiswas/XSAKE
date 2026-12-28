// Block-sparse attention in CUDA.
//
// One CUDA block handles 32 queries of one head. It walks the list of key blocks
// that its head keeps. A skipped block is not in the list, so its keys and values
// are never loaded and never multiplied. The math is in tile_steps.h.

#include "block_sparse_attention.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "tile_steps.h"

namespace xsake {

template <int kDim>
__global__ void attention_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v,
                                 const int* __restrict__ row_start,
                                 const int* __restrict__ kv_index, int heads, int seq,
                                 int block_size, float scale, bool causal,
                                 float* __restrict__ out) {
  __shared__ TileMemory<kDim> m;
  const int t = threadIdx.x;

  // Which 32 queries, of which head? CUDA blocks are numbered tile by tile,
  // then head by head, then sequence by sequence.
  const int tiles = seq / kTile;
  const int first_query = int(blockIdx.x) % tiles * kTile;
  const int head = int(blockIdx.x) / tiles % heads;
  const size_t head_start = size_t(blockIdx.x / tiles) * seq * kDim;
  const size_t query_start = head_start + size_t(first_query) * kDim;

  // The row of the kept list that belongs to these queries.
  const int row = head * (seq / block_size) + first_query / block_size;
  const int row_end = row_start[row + 1];

  start_tile(t, q + query_start, m);
  // Every step needs the finished result of the step before it, from all threads.
  __syncthreads();

  for (int n = row_start[row]; n < row_end; ++n) {
    const int block_start = kv_index[n] * block_size;
    for (int first_key = block_start; first_key < block_start + block_size;
         first_key += kTile) {
      if (causal && first_key > first_query) break;  // only later keys from here on
      const size_t key_start = head_start + size_t(first_key) * kDim;

      load_tile(t, k + key_start, m);
      __syncthreads();
      score_tile(t, scale, causal, first_query, first_key, m);
      __syncthreads();
      load_tile(t, v + key_start, m);  // the keys are used up, reuse their memory
      weigh_tile(t, m);                // only touches the scores
      __syncthreads();
      add_tile(t, m);
      __syncthreads();
    }
  }
  finish_tile(t, m, out + query_start);
}

void block_sparse_attention(const float* q, const float* k, const float* v,
                            const int* row_start, const int* kv_index, int batch,
                            int heads, int seq, int dim, int block_size, float scale,
                            bool causal, float* out, void* cuda_stream) {
  const int cuda_blocks = batch * heads * (seq / kTile);
  const auto stream = static_cast<cudaStream_t>(cuda_stream);
  // The width is a template argument so the compiler can unroll the inner loops.
  if (dim == 32) {
    attention_kernel<32><<<cuda_blocks, kThreads, 0, stream>>>(
        q, k, v, row_start, kv_index, heads, seq, block_size, scale, causal, out);
  } else if (dim == 64) {
    attention_kernel<64><<<cuda_blocks, kThreads, 0, stream>>>(
        q, k, v, row_start, kv_index, heads, seq, block_size, scale, causal, out);
  } else {
    throw std::runtime_error("dim must be 32 or 64");
  }
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA launch failed: ") + cudaGetErrorString(error));
}

}  // namespace xsake
