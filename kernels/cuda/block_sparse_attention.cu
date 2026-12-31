// Block-sparse attention in CUDA.
//
// One CUDA block handles 64 queries of one head, or 32 if the mask is that fine.
// It walks the list of key blocks that its head keeps. A skipped block is not in
// the list, so its keys and values are never loaded and never multiplied. The math
// is in tile_steps.h, and in half_steps.h for float16.

#include "block_sparse_attention.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <type_traits>

#include "half_steps.h"
#include "tile_steps.h"

namespace xsake {

// kTimed is only for finding out where the time goes. Then every round stops after
// last_step, and the output is wrong. In the normal kernel, kTimed is false and
// the compiler removes these checks.
template <int kDim, int kQueries, bool kTimed>
__global__ void attention_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v,
                                 const int* __restrict__ row_start,
                                 const int* __restrict__ kv_index, int heads, int seq,
                                 int block_size, float scale, bool causal,
                                 int last_step, float* __restrict__ out) {
  __shared__ TileMemory<kDim, kQueries> m;
  ThreadSums<kDim> sums;
  const int t = threadIdx.x;

  // Which queries, of which head? CUDA blocks are numbered tile by tile,
  // then head by head, then sequence by sequence.
  const int tiles = seq / kQueries;
  const int first_query = int(blockIdx.x) % tiles * kQueries;
  const int head = int(blockIdx.x) / tiles % heads;
  const size_t head_start = size_t(blockIdx.x / tiles) * seq * kDim;
  const size_t query_start = head_start + size_t(first_query) * kDim;

  // The row of the kept list that belongs to these queries.
  const int row = head * (seq / block_size) + first_query / block_size;
  const int row_end = row_start[row + 1];

  const bool scores = !kTimed || last_step >= kScoreStep;
  const bool weighs = !kTimed || last_step >= kWeighStep;
  const bool adds = !kTimed || last_step >= kAllSteps;

  start_tile(t, q + query_start, m, sums);
  // Every step needs the finished result of the step before it, from all threads.
  __syncthreads();

  for (int n = row_start[row]; n < row_end; ++n) {
    const int block_start = kv_index[n] * block_size;
    for (int first_key = block_start; first_key < block_start + block_size;
         first_key += kKeys) {
      // only later keys from here on
      if (causal && first_key >= first_query + kQueries) break;
      const size_t key_start = head_start + size_t(first_key) * kDim;

      load_keys(t, k + key_start, m);
      __syncthreads();
      if (scores) score_tile(t, scale, causal, first_query, first_key, m);
      __syncthreads();
      load_values(t, v + key_start, m);  // the keys are used up, reuse their memory
      if (weighs) find_largest(t, m);    // only touches the scores
      __syncthreads();
      if (weighs) weigh_tile(t, m);
      __syncthreads();
      if (weighs) update_totals(t, m);
      if (adds) add_tile(t, m, sums);
      __syncthreads();
    }
  }
  finish_tile(t, m, sums, out + query_start);
}

// The same walk for float16 inputs, with the steps from half_steps.h.
template <int kDim, int kSize, bool kTimed>
__global__ void half_attention_kernel(
    const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
    const int* __restrict__ row_start, const int* __restrict__ kv_index, int heads, int seq,
    int block_size, float scale, bool causal, int last_step, half* __restrict__ out) {
  __shared__ HalfMemory<kDim, kSize> m;
  HalfSums sums;
  HalfScores<kSize> score_share;
  const int t = threadIdx.x;

  const int tiles = seq / kSize;
  const int first_query = int(blockIdx.x) % tiles * kSize;
  const int head = int(blockIdx.x) / tiles % heads;
  const size_t head_start = size_t(blockIdx.x / tiles) * seq * kDim;
  const size_t query_start = head_start + size_t(first_query) * kDim;

  const int row = head * (seq / block_size) + first_query / block_size;
  const int row_end = row_start[row + 1];

  const bool scores = !kTimed || last_step >= kScoreStep;
  const bool weighs = !kTimed || last_step >= kWeighStep;
  const bool adds = !kTimed || last_step >= kAllSteps;

  KeyTiles<kSize> tiles_left(kv_index, row_start[row], row_end, block_size, causal,
                             first_query);
  NextLoad next;
  const auto ask = [&] {
    if (!tiles_left.any_left()) return;
    const size_t key_start = head_start + size_t(tiles_left.first_key()) * kDim;
    ask_for_next<kDim, kSize>(t, k + key_start, v + key_start, next);
  };

  ask();
  start_half(t, q + query_start, m);
  __syncthreads();
  start_half_sums(t, m, sums);
  if (tiles_left.any_left()) store_keys(t, next, m);
  __syncthreads();

  while (tiles_left.any_left()) {
    const int first_key = tiles_left.first_key();
    store_values(t, next, m);  // the round before is done with its values
    tiles_left.next();
    ask();
    if (scores) score_half(t, m);
    __syncthreads();
    if (weighs) find_largest_half(t, scale, causal, first_query, first_key, m, score_share);
    __syncthreads();
    if (weighs) weigh_half(t, score_share, m);
    __syncthreads();
    if (weighs) update_half_totals(t, m);
    if (adds) add_half(t, m, sums);
    if (tiles_left.any_left()) store_keys(t, next, m);  // the scores are done with the keys
    __syncthreads();
  }
  divide_half(t, m, sums);
  __syncthreads();
  write_half(t, m, out + query_start);
}

// The sizes are template arguments so the compiler can unroll the inner loops.
template <int kDim, int kQueries>
void launch(Number number, const void* q, const void* k, const void* v,
            const int* row_start, const int* kv_index, int batch, int heads, int seq,
            int block_size, float scale, bool causal, void* out, cudaStream_t stream,
            int last_step) {
  const int cuda_blocks = batch * heads * (seq / kQueries);
  const auto start = [&](auto kernel, int threads, auto* typed_out) {
    using T = std::remove_pointer_t<decltype(typed_out)>;
    kernel<<<cuda_blocks, threads, 0, stream>>>(
        static_cast<const T*>(q), static_cast<const T*>(k), static_cast<const T*>(v),
        row_start, kv_index, heads, seq, block_size, scale, causal, last_step, typed_out);
  };
  const bool timed = last_step != kAllSteps;
  if (number == Number::kFloat16) {
    start(timed ? half_attention_kernel<kDim, kQueries, true>
                : half_attention_kernel<kDim, kQueries, false>,
          threads_per_half_tile(kQueries), static_cast<half*>(out));
  } else {
    start(timed ? attention_kernel<kDim, kQueries, true>
                : attention_kernel<kDim, kQueries, false>,
          threads_per_tile(kQueries), static_cast<float*>(out));
  }
}

void block_sparse_attention(Number number, const void* q, const void* k, const void* v,
                            const int* row_start, const int* kv_index, int batch,
                            int heads, int seq, int dim, int block_size, float scale,
                            bool causal, void* out, void* cuda_stream, int last_step) {
  if (dim != 32 && dim != 64) throw std::runtime_error("dim must be 32 or 64");
  const bool large = queries_per_tile(block_size) == 64;
  const auto start = dim == 32 ? (large ? launch<32, 64> : launch<32, 32>)
                               : (large ? launch<64, 64> : launch<64, 32>);
  start(number, q, k, v, row_start, kv_index, batch, heads, seq, block_size, scale, causal,
        out, static_cast<cudaStream_t>(cuda_stream), last_step);
  const cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("CUDA launch failed: ") + cudaGetErrorString(error));
}

}  // namespace xsake
