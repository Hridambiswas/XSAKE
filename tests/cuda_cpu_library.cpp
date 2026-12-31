// Plain C functions around the C++ code, so the tests can call it with ctypes.
#include "../kernels/cuda/half_steps.h"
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

// The same for the float16 steps.
template <int kDim, int kSize>
static void run_half_tiles(const xsake::half* q, const xsake::half* k,
                           const xsake::half* v, const int* row_start,
                           const int* kv_index, int batch, int heads, int seq,
                           int block_size, float scale, bool causal, xsake::half* out) {
  using namespace xsake;
  constexpr int kThreads = threads_per_half_tile(kSize);
  auto all_threads = [=](auto step) {
    for (int t = 0; t < kThreads; ++t) step(t);
  };
  const int blocks = seq / block_size;
  const int tiles = seq / kSize;
  for (int cuda_block = 0; cuda_block < batch * heads * tiles; ++cuda_block) {
    const int first_query = cuda_block % tiles * kSize;
    const int head = cuda_block / tiles % heads;
    const size_t head_start = size_t(cuda_block / tiles) * seq * kDim;
    const int row = head * blocks + first_query / block_size;

    HalfMemory<kDim, kSize> m;
    HalfSums sums[kThreads];
    HalfScores<kSize> shares[kThreads];
    const size_t query_start = head_start + size_t(first_query) * kDim;
    KeyTiles<kSize> tiles_left(kv_index, row_start[row], row_start[row + 1], block_size,
                               causal, first_query);
    NextLoad next[kThreads];
    auto ask = [&](int t) {
      if (!tiles_left.any_left()) return;
      const size_t key_start = head_start + size_t(tiles_left.first_key()) * kDim;
      ask_for_next<kDim, kSize>(t, k + key_start, v + key_start, next[t]);
    };
    all_threads([&](int t) {
      ask(t);
      start_half(t, q + query_start, m);
    });
    all_threads([&](int t) {
      start_half_sums(t, m, sums[t]);
      if (tiles_left.any_left()) store_keys(t, next[t], m);
    });
    while (tiles_left.any_left()) {
      const int first_key = tiles_left.first_key();
      tiles_left.next();
      all_threads([&](int t) {
        store_values(t, next[t], m);
        ask(t);
        score_half(t, m);
      });
      all_threads([&](int t) {
        find_largest_half(t, scale, causal, first_query, first_key, m, shares[t]);
      });
      all_threads([&](int t) { weigh_half(t, shares[t], m); });
      all_threads([&](int t) {
        update_half_totals(t, m);
        add_half(t, m, sums[t]);
        if (tiles_left.any_left()) store_keys(t, next[t], m);
      });
    }
    all_threads([&](int t) { divide_half(t, m, sums[t]); });
    all_threads([&](int t) { write_half(t, m, out + query_start); });
  }
}

extern "C" int xsake_half_tiles(const xsake::half* q, const xsake::half* k,
                                const xsake::half* v, const int* row_start,
                                const int* kv_index, int batch, int heads, int seq,
                                int dim, int block_size, float scale, int causal,
                                xsake::half* out) {
  if (dim != 32 && dim != 64) return 1;
  const bool large = xsake::queries_per_tile(block_size) == 64;
  const auto run = dim == 32 ? (large ? run_half_tiles<32, 64> : run_half_tiles<32, 32>)
                             : (large ? run_half_tiles<64, 64> : run_half_tiles<64, 32>);
  run(q, k, v, row_start, kv_index, batch, heads, seq, block_size, scale, causal != 0, out);
  return 0;
}
