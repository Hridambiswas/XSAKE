// The work of one CUDA block, split into the steps between its barriers.
//
// One CUDA block computes the output for one tile of kQueries queries. It goes
// through the kept key blocks kKeys keys at a time and keeps a running softmax,
// so it never stores a full row of attention scores.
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

constexpr int kKeys = 32;          // keys per round
constexpr int kParts = kKeys / 4;  // a row of scores in groups of 4, one per thread

// kQueries is 64, or 32 if the blocks of the mask are too small for that. All
// queries of a tile share the keys and values that were loaded for it, so a larger
// tile reads less from the main memory of the GPU.
XSAKE_HD constexpr int queries_per_tile(int block_size) {
  return block_size % 64 == 0 ? 64 : 32;
}
XSAKE_HD constexpr int threads_per_tile(int queries) { return queries * kParts; }

// The memory that all threads of a CUDA block share. For 64 queries and dim = 64
// it is about 38 KB of the 64 KB that one T4 processor has.
template <int kDim, int kQueries>
struct TileMemory {
  float4 query[kQueries][kDim / 4];
  float4 key_or_value[kKeys][kDim / 4];       // first the keys, later the values
  float4 score[kQueries][kParts];             // scores, later softmax weights
  float4 part_largest[kQueries][kParts / 4];  // largest score in each group of 4
  float4 part_total[kQueries][kParts / 4];    // sum of the weights in each group of 4
  float largest[kQueries];                    // largest score so far, per query
  float new_largest[kQueries];                // the same, including this round
  float total[kQueries];                      // running sum of the weights, per query
  float rescale[kQueries];                    // factor for the older part of the sums
};

// The part of the output that one thread keeps in its own registers: the running
// weighted sum of the values, for 4 neighbouring channels of one or two queries.
// The shared memory never holds these sums.
template <int kDim>
struct ThreadSums {
  static constexpr int kRows = kDim / 4 / kParts;
  float4 row[kRows];
};

template <int kDim>
XSAKE_HD int first_row_of(int thread) {
  return thread / (kDim / 4) * ThreadSums<kDim>::kRows;
}

template <int kDim>
XSAKE_HD int channels_of(int thread) {  // group c holds the channels 4c to 4c + 3
  return thread % (kDim / 4);
}

// A table of float4 as plain numbers, one row after the other.
XSAKE_HD float* flat(float4* table) { return &table->x; }

// Loading shares out n items like this:
// thread t takes items t, t + threads, t + 2 * threads, ...

// Step 0: load the queries and start with empty sums.
template <int kDim, int kQueries>
XSAKE_HD void start_tile(int thread, const float* query, TileMemory<kDim, kQueries>& m,
                         ThreadSums<kDim>& sums) {
  for (int e = thread; e < kQueries * kDim; e += threads_per_tile(kQueries))
    flat(m.query[0])[e] = query[e];
  for (float4& sum : sums.row) sum = {0.f, 0.f, 0.f, 0.f};
  if (thread < kQueries) {
    m.largest[thread] = -INFINITY;
    m.total[thread] = 0.f;
  }
}

// Steps 1 and 3: load a tile of keys, or later the values that belong to them.
template <int kDim, int kQueries>
XSAKE_HD void load_tile(int thread, const float* source, TileMemory<kDim, kQueries>& m) {
  for (int e = thread; e < kKeys * kDim; e += threads_per_tile(kQueries))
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
template <int kDim, int kQueries>
XSAKE_HD void score_tile(int thread, float scale, bool causal, int first_query,
                         int first_key, TileMemory<kDim, kQueries>& m) {
  const int i = thread / (kKeys / 2) * 2, j = thread % (kKeys / 2) * 2;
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
      flat(m.score[i + a])[j + b] = in_the_future ? -INFINITY : dot[a][b] * scale;
    }
  }
}

// Step 3a: the largest score of each group of 4. One thread per group.
template <int kDim, int kQueries>
XSAKE_HD void find_largest(int thread, TileMemory<kDim, kQueries>& m) {
  const int i = thread / kParts, part = thread % kParts;
  const float4 s = m.score[i][part];
  flat(m.part_largest[i])[part] = fmaxf(fmaxf(s.x, s.y), fmaxf(s.z, s.w));
}

// Step 3b: turn the scores into weights. One thread per group of 4 again.
//
// All weights are relative to the largest score so far. If this tile has a
// larger one, everything summed up before must shrink by exp(old - new).
template <int kDim, int kQueries>
XSAKE_HD void weigh_tile(int thread, TileMemory<kDim, kQueries>& m) {
  const int i = thread / kParts, part = thread % kParts;
  float largest = m.largest[i];
  for (int p = 0; p < kParts / 4; ++p) {
    const float4 l = m.part_largest[i][p];
    largest = fmaxf(largest, fmaxf(fmaxf(l.x, l.y), fmaxf(l.z, l.w)));
  }
  const bool nothing_visible = largest == -INFINITY;

  float4 w = {0.f, 0.f, 0.f, 0.f};
  if (!nothing_visible) {
    const float4 s = m.score[i][part];
    w = {expf(s.x - largest), expf(s.y - largest), expf(s.z - largest),
         expf(s.w - largest)};
  }
  m.score[i][part] = w;
  flat(m.part_total[i])[part] = w.x + w.y + w.z + w.w;
  if (part == 0) {
    m.rescale[i] = nothing_visible ? 1.f : expf(m.largest[i] - largest);
    m.new_largest[i] = largest;
  }
}

// Step 4, first half: bring the totals up to date. One thread per query.
template <int kDim, int kQueries>
XSAKE_HD void update_totals(int thread, TileMemory<kDim, kQueries>& m) {
  if (thread >= kQueries) return;
  float total = m.total[thread] * m.rescale[thread];
  for (int p = 0; p < kParts; ++p) total += flat(m.part_total[thread])[p];
  m.total[thread] = total;
  m.largest[thread] = m.new_largest[thread];
}

XSAKE_HD float4 add_scaled(float4 sum, float factor, float4 x) {
  return {sum.x + factor * x.x, sum.y + factor * x.y, sum.z + factor * x.z,
          sum.w + factor * x.w};
}

// Step 4, second half: add weights x values to the running sums. The second matrix product.
//
// A thread loads 4 channels of 4 values, and 4 weights for each of its queries.
// With two queries that is 24 numbers for 32 multiplications.
template <int kDim, int kQueries>
XSAKE_HD void add_tile(int thread, const TileMemory<kDim, kQueries>& m, ThreadSums<kDim>& sums) {
  constexpr int kRows = ThreadSums<kDim>::kRows;
  const int i = first_row_of<kDim>(thread), c = channels_of<kDim>(thread);
  float4 sum[kRows];
  for (int a = 0; a < kRows; ++a)
    sum[a] = add_scaled({0.f, 0.f, 0.f, 0.f}, m.rescale[i + a], sums.row[a]);

  for (int j = 0; j < kKeys; j += 4) {
    const float4 v0 = m.key_or_value[j][c], v1 = m.key_or_value[j + 1][c];
    const float4 v2 = m.key_or_value[j + 2][c], v3 = m.key_or_value[j + 3][c];
    for (int a = 0; a < kRows; ++a) {
      const float4 weight = m.score[i + a][j / 4];
      sum[a] = add_scaled(sum[a], weight.x, v0);
      sum[a] = add_scaled(sum[a], weight.y, v1);
      sum[a] = add_scaled(sum[a], weight.z, v2);
      sum[a] = add_scaled(sum[a], weight.w, v3);
    }
  }
  for (int a = 0; a < kRows; ++a) sums.row[a] = sum[a];
}

// Step 5, after the last tile: divide by the total weight and write the output.
template <int kDim, int kQueries>
XSAKE_HD void finish_tile(int thread, const TileMemory<kDim, kQueries>& m,
                          const ThreadSums<kDim>& sums, float* out) {
  const int i = first_row_of<kDim>(thread), c = channels_of<kDim>(thread);
  for (int a = 0; a < ThreadSums<kDim>::kRows; ++a) {
    const float total = m.total[i + a];
    const float4 sum = sums.row[a];
    float* target = out + (i + a) * kDim + c * 4;
    target[0] = total > 0.f ? sum.x / total : 0.f;
    target[1] = total > 0.f ? sum.y / total : 0.f;
    target[2] = total > 0.f ? sum.z / total : 0.f;
    target[3] = total > 0.f ? sum.w / total : 0.f;
  }
}

}  // namespace xsake
