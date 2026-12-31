// The steps of the kernel for float16 inputs. The plan is the same as in
// tile_steps.h, so read that file first. Two things are different:
//
// 1. The tensor cores do both matrix products. A tensor core is a part of the GPU
//    that can only do one thing: multiply small float16 matrices and add the result
//    to a float32 one. The 32 threads of a warp share one call, for a product of
//    16 x 16 by 16 x 16 numbers. See warp_matrix.h.
// 2. A round takes 64 keys instead of 32 if the blocks of the mask allow it, as
//    float16 needs only half the memory.
//
// Only the inputs, the weights and the output are float16. Scores and sums are
// float32, or long sequences would lose too much precision.
#pragma once

#include <climits>
#include <cmath>

#include "tile_steps.h"
#include "warp_matrix.h"

namespace xsake {

// Tiles of 64 queries and 64 keys, or 32 and 32 for masks with small blocks.
// Every thread turns the scores of 1 query with kSize / 8 keys into weights.
XSAKE_HD constexpr int threads_per_half_tile(int size) { return size * 8; }

// For kSize = 64 and dim = 64 it is 45 KB of the 64 KB that one T4 processor has.
template <int kDim, int kSize>
struct alignas(32) HalfMemory {   // the tensor cores need 32 byte alignment
  Tiled<half, kSize, kDim> query, key, value;
  union {
    Tiled<float, kSize, kSize> score;
    Tiled<half, kSize, kSize> weight;  // written when every score is in a register
    Tiled<float, kSize, kDim> table;   // only before the first round and after the last
  };
  float part_largest[kSize][8];  // largest score of each thread
  float part_total[kSize][8];    // sum of the weights of each thread
  float largest[kSize];          // largest score so far, per query
  float new_largest[kSize];      // the same, including this round
  float total[kSize];            // running sum of the weights, per query
  float rescale[kSize];          // factor for the older part of the sums
};

// The running sums of the output stay in registers. Each warp owns 16 queries and 16
// channels, and each of its threads holds 8 of these 256 numbers. Which 8 is up to
// the GPU, NVIDIA doesn't document it. But each sum has to be scaled by the factor of
// its own query. So a warp first loads a table that holds the number of the query in
// every place. After that, each thread knows the query of each of its 8 numbers.
struct HalfSums {
  WarpPart sum;
  WarpPart query;
};

// The scores that one thread turns into weights. They stay in its registers between
// step 3 and step 4, so the weights can take the memory of the scores.
template <int kSize>
struct HalfScores {
  float x[kSize / 8];
};

// The place of a warp's 16 x 16 part in a table of kSize rows and
// kColumns columns. Warps with a number of kParts or more have nothing to do.
template <int kSize, int kColumns>
struct Part {
  static constexpr int kParts = kSize / 16 * (kColumns / 16);
  int row, column;
  bool exists;
  XSAKE_DEVICE explicit Part(int thread)
      : row(thread / 32 / (kColumns / 16) * 16),
        column(thread / 32 % (kColumns / 16) * 16),
        exists(thread / 32 < kParts) {}
};

// Loading copies kSize x kDim numbers, 8 at a time. Every thread loads one group of 8,
// or none. The source must be 16 byte aligned.
template <int kDim, int kSize>
XSAKE_DEVICE bool loads(int thread) {
  static_assert(kSize * kDim / 8 <= threads_per_half_tile(kSize), "one group per thread");
  return thread < kSize * kDim / 8;
}

template <int kDim, int kSize>
XSAKE_DEVICE void load_queries(int thread, const half* query, HalfMemory<kDim, kSize>& m) {
  if (loads<kDim, kSize>(thread))
    write_8(&m.query.at(thread * 8 / kDim, thread * 8 % kDim), read_8(query + thread * 8));
}

// Step 1: load the keys and the values of the next round.
//
// The main memory of the GPU takes long to answer, but a thread can go on until it uses
// the answer. So each round first asks for the keys and values of the round after it,
// and then does its own work. They wait in registers until their place is free: the keys
// when this round has its sums, the values at the start of the next one.
struct NextLoad {
  Eight key, value;
};

template <int kDim, int kSize>
XSAKE_DEVICE void ask_for_next(int thread, const half* key, const half* value,
                               NextLoad& next) {
  if (!loads<kDim, kSize>(thread)) return;
  next.key = read_8(key + thread * 8);
  next.value = read_8(value + thread * 8);
}

template <int kDim, int kSize>
XSAKE_DEVICE void store_keys(int thread, const NextLoad& next, HalfMemory<kDim, kSize>& m) {
  if (loads<kDim, kSize>(thread))
    write_8(&m.key.at(thread * 8 / kDim, thread * 8 % kDim), next.key);
}

template <int kDim, int kSize>
XSAKE_DEVICE void store_values(int thread, const NextLoad& next,
                               HalfMemory<kDim, kSize>& m) {
  if (loads<kDim, kSize>(thread))
    write_8(&m.value.at(thread * 8 / kDim, thread * 8 % kDim), next.value);
}

// Walks through the kept key blocks of one row, kSize keys at a time. Tiles that only
// hold later keys are left out if attention is causal.
template <int kSize>
struct KeyTiles {
  const int* kv_index;
  int block, end;      // position in the kept list, and its end
  int block_size;
  int first_hidden;    // keys from here on lie in the future of every query
  int offset = 0;      // position in the block

  XSAKE_DEVICE KeyTiles(const int* kv_index, int start, int end, int block_size,
                        bool causal, int first_query)
      : kv_index(kv_index), block(start), end(end), block_size(block_size),
        first_hidden(causal ? first_query + kSize : INT_MAX) {
    skip_hidden();
  }
  XSAKE_DEVICE bool any_left() const { return block < end; }
  XSAKE_DEVICE int first_key() const { return kv_index[block] * block_size + offset; }
  XSAKE_DEVICE void next() {
    offset += kSize;
    if (offset == block_size) next_block();
    skip_hidden();
  }

 private:
  XSAKE_DEVICE void next_block() {
    ++block;
    offset = 0;
  }
  XSAKE_DEVICE void skip_hidden() {
    while (any_left() && first_key() >= first_hidden) next_block();
  }
};

// Step 0, first half: load the queries, and write the table with the query numbers.
template <int kDim, int kSize>
XSAKE_DEVICE void start_half(int thread, const half* query, HalfMemory<kDim, kSize>& m) {
  load_queries(thread, query, m);
  for (int e = thread; e < kSize * kDim; e += threads_per_half_tile(kSize))
    m.table.at(e / kDim, e % kDim) = float(e / kDim);
  if (thread < kSize) {
    m.largest[thread] = -INFINITY;
    m.total[thread] = 0.f;
  }
}

// Step 0, second half: read the table, and start with empty sums.
template <int kDim, int kSize>
XSAKE_DEVICE void start_half_sums(int thread, const HalfMemory<kDim, kSize>& m,
                              HalfSums& sums) {
  const Part<kSize, kDim> part(thread);
  if (!part.exists) return;
  for (float& x : sums.sum.x) x = 0.f;
  warp_load(thread % 32, &m.table.at(part.row, part.column), kStride, sums.query);
}

// Step 2: scores = queries x keys, without the scale.
template <int kDim, int kSize>
XSAKE_DEVICE void score_half(int thread, HalfMemory<kDim, kSize>& m) {
  const Part<kSize, kSize> part(thread);
  if (!part.exists) return;
  WarpPart dot;
  for (float& x : dot.x) x = 0.f;
  for (int c = 0; c < kDim; c += 16)
    warp_multiply_add<true>(thread % 32, &m.query.at(part.row, c), kStride,
                            &m.key.at(part.column, c), kStride, dot);
  warp_store(thread % 32, &m.score.at(part.row, part.column), kStride, dot);
}

// Step 3: scale the scores, hide the future and find the largest score.
//
// The GPU computes 2^x faster than e^x. As e^x = 2^(x log2(e)), the scale takes that
// factor along, and from here on every weight is a power of 2.
template <int kDim, int kSize>
XSAKE_DEVICE void find_largest_half(int thread, float scale, bool causal, int first_query,
                                int first_key, HalfMemory<kDim, kSize>& m,
                                HalfScores<kSize>& scores) {
  constexpr int kShare = kSize / 8;
  constexpr float kLog2OfE = 1.44269504f;
  const int i = thread / 8, part = thread % 8;
  const float factor = scale * kLog2OfE;
  float largest = -INFINITY;
  for (int group = 0; group < kShare; group += 4) {
    float4 four = read_4(&m.score.at(i, part * kShare + group));
    for (int n = 0; n < 4; ++n) {
      const int j = part * kShare + group + n;
      const bool in_the_future = causal && first_key + j > first_query + i;
      const float score = in_the_future ? -INFINITY : (&four.x)[n] * factor;
      scores.x[group + n] = score;
      largest = fmaxf(largest, score);
    }
  }
  m.part_largest[i][part] = largest;
}

// Step 4: turn the scores into weights, relative to the largest score so far.
//
// The total adds up the weights after rounding to float16, because those are the
// weights that get multiplied with the values.
template <int kDim, int kSize>
XSAKE_DEVICE void weigh_half(int thread, const HalfScores<kSize>& scores,
                             HalfMemory<kDim, kSize>& m) {
  constexpr int kShare = kSize / 8;
  const int i = thread / 8, part = thread % 8;
  float largest = m.largest[i];
  for (int p = 0; p < 8; ++p) largest = fmaxf(largest, m.part_largest[i][p]);
  const bool nothing_visible = largest == -INFINITY;

  float total = 0.f;
  for (int group = 0; group < kShare; group += 4) {
    alignas(8) half weights[4];
    for (int n = 0; n < 4; ++n) {
      const float score = scores.x[group + n];
      weights[n] = to_half(nothing_visible ? 0.f : exp2f(score - largest));
      total += to_float(weights[n]);
    }
    write_4(&m.weight.at(i, part * kShare + group), weights);
  }
  m.part_total[i][part] = total;
  if (part == 0) {
    m.rescale[i] = nothing_visible ? 1.f : exp2f(m.largest[i] - largest);
    m.new_largest[i] = largest;
  }
}

// Step 5, first half: bring the totals up to date. One thread per query.
template <int kDim, int kSize>
XSAKE_DEVICE void update_half_totals(int thread, HalfMemory<kDim, kSize>& m) {
  if (thread >= kSize) return;
  float total = m.total[thread] * m.rescale[thread];
  for (int p = 0; p < 8; ++p) total += m.part_total[thread][p];
  m.total[thread] = total;
  m.largest[thread] = m.new_largest[thread];
}

// Step 5, second half: sums = sums * rescale + weights x values.
template <int kDim, int kSize>
XSAKE_DEVICE void add_half(int thread, const HalfMemory<kDim, kSize>& m, HalfSums& sums) {
  const Part<kSize, kDim> part(thread);
  if (!part.exists) return;
  for (int n = 0; n < 8; ++n) sums.sum.x[n] *= m.rescale[int(sums.query.x[n])];
  for (int j = 0; j < kSize; j += 16)
    warp_multiply_add<false>(thread % 32, &m.weight.at(part.row, j), kStride,
                             &m.value.at(j, part.column), kStride, sums.sum);
}

// Step 6, first half: divide by the total weight and leave the registers.
template <int kDim, int kSize>
XSAKE_DEVICE void divide_half(int thread, HalfMemory<kDim, kSize>& m, HalfSums& sums) {
  const Part<kSize, kDim> part(thread);
  if (!part.exists) return;
  for (int n = 0; n < 8; ++n) {
    const float total = m.total[int(sums.query.x[n])];
    sums.sum.x[n] = total > 0.f ? sums.sum.x[n] / total : 0.f;
  }
  warp_store(thread % 32, &m.table.at(part.row, part.column), kStride, sums.sum);
}

// Step 6, second half: write the output.
template <int kDim, int kSize>
XSAKE_DEVICE void write_half(int thread, const HalfMemory<kDim, kSize>& m, half* out) {
  for (int e = thread; e < kSize * kDim; e += threads_per_half_tile(kSize))
    out[e] = to_half(m.table.at(e / kDim, e % kDim));
}

}  // namespace xsake
