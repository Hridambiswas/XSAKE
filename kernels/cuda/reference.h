// Block-sparse attention on the CPU, written to be easy to check, not fast.
//
// The CUDA kernel is tested against this file, and this file is tested against
// the JAX reference in kernels/pallas/sparse_attention.py.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace xsake {

// q, k, v, out: [batch, heads, seq, dim], row by row
// mask:         [heads, blocks, blocks], blocks = seq / block_size.
//               Not 0 means: queries in block i may look at keys in block j.
// causal:       a query also ignores every key that comes after it
//
// A query with nothing to look at gets zeros.
inline void attention_reference(const float* q, const float* k, const float* v,
                                const uint8_t* mask, int batch, int heads, int seq,
                                int dim, int block_size, float scale, bool causal,
                                float* out) {
  const int blocks = seq / block_size;
  std::vector<double> score(seq);
  std::vector<double> sum(dim);

  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      const size_t head_start = (size_t(b) * heads + h) * seq * dim;
      for (int i = 0; i < seq; ++i) {
        const uint8_t* keep = mask + (size_t(h) * blocks + i / block_size) * blocks;
        const float* qi = q + head_start + size_t(i) * dim;
        auto visible = [&](int j) {
          return keep[j / block_size] != 0 && !(causal && j > i);
        };

        // 1. Score every key this query may look at, and remember the largest.
        double largest = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < seq; ++j) {
          if (!visible(j)) continue;
          const float* kj = k + head_start + size_t(j) * dim;
          double dot = 0;
          for (int c = 0; c < dim; ++c) dot += double(qi[c]) * kj[c];
          score[j] = dot * scale;
          largest = std::max(largest, score[j]);
        }

        // 2. Softmax. Subtracting the largest score keeps exp() from overflowing
        //    and cancels out in the division below.
        double total = 0;
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int j = 0; j < seq; ++j) {
          if (!visible(j)) continue;
          const double weight = std::exp(score[j] - largest);
          const float* vj = v + head_start + size_t(j) * dim;
          total += weight;
          for (int c = 0; c < dim; ++c) sum[c] += weight * vj[c];
        }

        // 3. The output is the weighted average of the values.
        float* oi = out + head_start + size_t(i) * dim;
        for (int c = 0; c < dim; ++c) oi[c] = total > 0 ? float(sum[c] / total) : 0.f;
      }
    }
  }
}

}  // namespace xsake
