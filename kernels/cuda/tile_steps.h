// The work of one CUDA block, split into the steps between its barriers.
//
// One CUDA block computes the output for one tile of kTile queries. It goes
// through the kept key blocks one tile of kTile keys at a time and keeps a
// running softmax, so it never stores a full row of attention scores.
//
// Each step takes a thread number and does that thread's share. The GPU runs
// all threads at once. The tests run the same functions on the CPU in a loop,
// which checks this logic without a GPU.
#pragma once

#include <cmath>

#ifdef __CUDACC__
#define XSAKE_HD __host__ __device__ __forceinline__
#else
#define XSAKE_HD inline
#endif

namespace xsake {

constexpr int kTile = 32;      // queries per CUDA block, and keys per step
constexpr int kThreads = 256;  // threads per CUDA block

// The memory that all threads of a CUDA block share. For dim = 64 it is about
// 28 KB, so two CUDA blocks fit into the 64 KB of one T4 processor at a time.
template <int kDim>
struct TileMemory {
  float query[kTile][kDim];
  float key_or_value[kTile][kDim];  // first the keys, later the values
  float score[kTile][kTile];        // scores, later softmax weights
  float sum[kTile][kDim];           // running weighted sum of the values
  float largest[kTile];             // largest score so far, per query
  float total[kTile];               // running sum of the weights, per query
  float rescale[kTile];             // factor for the older part of the sums
};

// Every step below shares out n items like this:
// thread t takes items t, t + kThreads, t + 2 * kThreads, ...

// Step 0: load the queries and start with empty sums.
template <int kDim>
XSAKE_HD void start_tile(int thread, const float* query, TileMemory<kDim>& m) {
  for (int e = thread; e < kTile * kDim; e += kThreads) {
    m.query[e / kDim][e % kDim] = query[e];
    m.sum[e / kDim][e % kDim] = 0.f;
  }
  if (thread < kTile) {
    m.largest[thread] = -INFINITY;
    m.total[thread] = 0.f;
  }
}

// Steps 1 and 3: load a tile of keys, or later the values that belong to them.
template <int kDim>
XSAKE_HD void load_tile(int thread, const float* source, TileMemory<kDim>& m) {
  for (int e = thread; e < kTile * kDim; e += kThreads)
    m.key_or_value[e / kDim][e % kDim] = source[e];
}

// Step 2: score = query . key * scale. This is a small matrix product.
// first_query and first_key are positions in the sequence.
template <int kDim>
XSAKE_HD void score_tile(int thread, float scale, bool causal, int first_query,
                         int first_key, TileMemory<kDim>& m) {
  for (int e = thread; e < kTile * kTile; e += kThreads) {
    const int i = e / kTile, j = e % kTile;
    float dot = 0.f;
    for (int c = 0; c < kDim; ++c) dot += m.query[i][c] * m.key_or_value[j][c];
    const bool in_the_future = causal && first_key + j > first_query + i;
    m.score[i][j] = in_the_future ? -INFINITY : dot * scale;
  }
}

// Step 3: turn the scores into weights. One thread per query.
//
// All weights are relative to the largest score so far. If this tile has a
// larger one, everything summed up before must shrink by exp(old - new).
template <int kDim>
XSAKE_HD void weigh_tile(int thread, TileMemory<kDim>& m) {
  if (thread >= kTile) return;
  const int i = thread;
  float largest = m.largest[i];
  for (int j = 0; j < kTile; ++j) largest = fmaxf(largest, m.score[i][j]);

  if (largest == -INFINITY) {  // no visible key yet
    m.rescale[i] = 1.f;
    for (int j = 0; j < kTile; ++j) m.score[i][j] = 0.f;
    return;
  }
  m.rescale[i] = expf(m.largest[i] - largest);
  float total = m.total[i] * m.rescale[i];
  for (int j = 0; j < kTile; ++j) {
    m.score[i][j] = expf(m.score[i][j] - largest);
    total += m.score[i][j];
  }
  m.total[i] = total;
  m.largest[i] = largest;
}

// Step 4: add weights x values to the running sums. The second matrix product.
template <int kDim>
XSAKE_HD void add_tile(int thread, TileMemory<kDim>& m) {
  for (int e = thread; e < kTile * kDim; e += kThreads) {
    const int i = e / kDim, c = e % kDim;
    float sum = m.sum[i][c] * m.rescale[i];
    for (int j = 0; j < kTile; ++j) sum += m.score[i][j] * m.key_or_value[j][c];
    m.sum[i][c] = sum;
  }
}

// Step 5, after the last tile: divide by the total weight and write the output.
template <int kDim>
XSAKE_HD void finish_tile(int thread, const TileMemory<kDim>& m, float* out) {
  for (int e = thread; e < kTile * kDim; e += kThreads) {
    const float total = m.total[e / kDim];
    out[e] = total > 0.f ? m.sum[e / kDim][e % kDim] / total : 0.f;
  }
}

}  // namespace xsake
