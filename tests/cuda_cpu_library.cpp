// Plain C functions around the C++ code, so the tests can call it with ctypes.
#include "../kernels/cuda/reference.h"
#include "../kernels/cuda/tile_steps.h"

extern "C" void xsake_reference(const float* q, const float* k, const float* v,
                                const uint8_t* mask, int batch, int heads, int seq,
                                int dim, int block_size, float scale, int causal,
                                float* out) {
  xsake::attention_reference(q, k, v, mask, batch, heads, seq, dim, block_size, scale,
                             causal != 0, out);
}

// Do what block_sparse_attention.cu does, with the threads one after the other.
// Finishing a loop over all threads takes the place of a barrier.
template <int kDim, int kQueries>
static void run_tiles(const float* q, const float* k, const float* v,
                      const int* row_start, const int* kv_index, int batch, int heads,
                      int seq, int block_size, float scale, bool causal, float* out) {
  using namespace xsake;
  constexpr int kThreads = threads_per_tile(kQueries);
  auto all_threads = [=](auto step) {
    for (int t = 0; t < kThreads; ++t) step(t);
  };
  const int blocks = seq / block_size;
  const int tiles = seq / kQueries;
  for (int cuda_block = 0; cuda_block < batch * heads * tiles; ++cuda_block) {
    const int first_query = cuda_block % tiles * kQueries;
    const int head = cuda_block / tiles % heads;
    const size_t head_start = size_t(cuda_block / tiles) * seq * kDim;
    const int row = head * blocks + first_query / block_size;

    TileMemory<kDim, kQueries> m;
    ThreadSums<kDim> sums[kThreads];  // the registers of each thread
    const size_t query_start = head_start + size_t(first_query) * kDim;
    all_threads([&](int t) { start_tile(t, q + query_start, m, sums[t]); });
    for (int n = row_start[row]; n < row_start[row + 1]; ++n) {
      const int block_start = kv_index[n] * block_size;
      for (int first_key = block_start; first_key < block_start + block_size;
           first_key += kKeys) {
        if (causal && first_key >= first_query + kQueries) break;
        const size_t key_start = head_start + size_t(first_key) * kDim;
        all_threads([&](int t) { load_keys(t, k + key_start, m); });
        all_threads([&](int t) { score_tile(t, scale, causal, first_query, first_key, m); });
        all_threads([&](int t) {
          load_values(t, v + key_start, m);
          find_largest(t, m);
        });
        all_threads([&](int t) { weigh_tile(t, m); });
        all_threads([&](int t) {
          update_totals(t, m);
          add_tile(t, m, sums[t]);
        });
      }
    }
    all_threads([&](int t) { finish_tile(t, m, sums[t], out + query_start); });
  }
}

extern "C" int xsake_tiles(const float* q, const float* k, const float* v,
                           const int* row_start, const int* kv_index, int batch,
                           int heads, int seq, int dim, int block_size, float scale,
                           int causal, float* out) {
  if (dim != 32 && dim != 64) return 1;
  const bool large = xsake::queries_per_tile(block_size) == 64;
  const auto run = dim == 32 ? (large ? run_tiles<32, 64> : run_tiles<32, 32>)
                             : (large ? run_tiles<64, 64> : run_tiles<64, 32>);
  run(q, k, v, row_start, kv_index, batch, heads, seq, block_size, scale, causal != 0, out);
  return 0;
}
