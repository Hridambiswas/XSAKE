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
#include <vector_types.h>  // float4
#define XSAKE_HD __host__ __device__ __forceinline__
#else
#define XSAKE_HD inline
struct alignas(16) float4 {
  float x, y, z, w;
};
#endif

namespace xsake {

constexpr int kTile = 32;      // queries per CUDA block, and keys per step
constexpr int kThreads = 256;  // threads per CUDA block

// The memory that all threads of a CUDA block share. For dim = 64 it is about
// 28 KB, so two CUDA blocks fit into the 64 KB of one T4 processor at a time.
template <int kDim>
struct TileMemory {
  float4 query[kTile][kDim / 4];
  float4 key_or_value[kTile][kDim / 4];  // first the keys, later the values
  float score[kTile][kTile];        // scores, later softmax weights
  float sum[kTile][kDim];           // running weighted sum of the values
  float largest[kTile];             // largest score so far, per query
  float total[kTile];               // running sum of the weights, per query
  float rescale[kTile];             // factor for the older part of the sums
};

// A table of float4 as plain numbers, one row after the other.
XSAKE_HD float* flat(float4* table) { return &table->x; }

// Every step below shares out n items like this:
// thread t takes items t, t + kThreads, t + 2 * kThreads, ...

// Step 0: load the queries and start with empty sums.
template <int kDim>
XSAKE_HD void start_tile(int thread, const float* query, TileMemory<kDim>& m) {
  for (int e = thread; e < kTile * kDim; e += kThreads) {
    flat(m.query[0])[e] = query[e];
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
    flat(m.key_or_value[0])[e] = source[e];
}

// Return sum + a . b, in an order that takes 4 fused multiply-adds and nothing else.
XSAKE_HD float add_dot(float sum, float4 a, float4 b) {
  sum += a.x * b.x;
  sum += a.y * b.y;
  sum += a.z * b.z;
  sum += a.w * b.w;
  return sum;
}

// Step 2: score = query . key * scale. This is a small matrix product.
// first_query and first_key are positions in the sequence.
//
// Each thread computes 2 x 2 scores at once: two queries with two keys. It loads
// 4 numbers for 4 multiplications. One score at a time needs 8 for the same work,
// and the shared memory can't deliver that as fast as the T4 multiplies.
template <int kDim>
XSAKE_HD void score_tile(int thread, float scale, bool causal, int first_query,
                         int first_key, TileMemory<kDim>& m) {
  static_assert(kThreads * 4 == kTile * kTile, "every thread has 2 x 2 scores");
  const int i = thread / (kTile / 2) * 2, j = thread % (kTile / 2) * 2;
  float dot[2][2] = {};
  for (int c = 0; c < kDim / 4; ++c) {
    const float4 q0 = m.query[i][c], q1 = m.query[i + 1][c];
    const float4 k0 = m.key_or_value[j][c], k1 = m.key_or_value[j + 1][c];
    dot[0][0] = add_dot(dot[0][0], q0, k0);
    dot[0][1] = add_dot(dot[0][1], q0, k1);
    dot[1][0] = add_dot(dot[1][0], q1, k0);
    dot[1][1] = add_dot(dot[1][1], q1, k1);
  }
  for (int a = 0; a < 2; ++a) {
    for (int b = 0; b < 2; ++b) {
      const bool in_the_future = causal && first_key + j + b > first_query + i + a;
      m.score[i + a][j + b] = in_the_future ? -INFINITY : dot[a][b] * scale;
    }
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
    for (int j = 0; j < kTile; ++j) sum += m.score[i][j] * flat(m.key_or_value[j])[c];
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
