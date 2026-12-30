// Products of 16 x 16 matrices on the tensor cores.
//
// All 32 threads of a warp call these functions together, with the same pointers. On
// the GPU they use NVIDIA's wmma functions. For the tests there is a plain version
// for the CPU, where each call does the share of one thread.
#pragma once

#include "tile_steps.h"  // float4

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <mma.h>
#define XSAKE_DEVICE __device__ __forceinline__
#else
#define XSAKE_DEVICE inline
#endif

namespace xsake {

#ifdef __CUDACC__
using half = __half;
XSAKE_DEVICE half to_half(float x) { return __float2half(x); }
XSAKE_DEVICE float to_float(half x) { return __half2float(x); }

// 8 numbers, read or written in one go.
using Eight = float4;
XSAKE_DEVICE Eight read_8(const half* source) {
  return *reinterpret_cast<const float4*>(source);
}
XSAKE_DEVICE void write_8(half* target, Eight x) {
  *reinterpret_cast<float4*>(target) = x;
}

// 4 neighbours. The first must lie at a multiple of 4.
XSAKE_DEVICE float4 read_4(const float* source) {
  return *reinterpret_cast<const float4*>(source);
}
XSAKE_DEVICE void write_4(half* target, const half (&x)[4]) {
  *reinterpret_cast<uint2*>(target) = *reinterpret_cast<const uint2*>(x);
}

// One thread's 8 numbers of a 16 x 16 float32 matrix. NVIDIA doesn't say which 8
// they are, only that it is the same for every matrix of this type.
using WarpPart = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;

// Read or write a 16 x 16 part of a table. A row of the table has `stride` numbers.
XSAKE_DEVICE void warp_load(int, const float* source, int stride, WarpPart& x) {
  nvcuda::wmma::load_matrix_sync(x, source, stride, nvcuda::wmma::mem_row_major);
}
XSAKE_DEVICE void warp_store(int, float* target, int stride, const WarpPart& x) {
  nvcuda::wmma::store_matrix_sync(target, x, stride, nvcuda::wmma::mem_row_major);
}

// sum += a x b, or a x b transposed. a and b are 16 x 16 parts of float16 tables.
// The products are added up in float32.
template <bool kTransposed>
XSAKE_DEVICE void warp_multiply_add(int, const half* a, int a_stride, const half* b,
                                    int b_stride, WarpPart& sum) {
  using namespace nvcuda::wmma;
  fragment<matrix_a, 16, 16, 16, half, row_major> a_part;
  load_matrix_sync(a_part, a, a_stride);
  if constexpr (kTransposed) {  // a transposed matrix is one stored by column
    fragment<matrix_b, 16, 16, 16, half, col_major> b_part;
    load_matrix_sync(b_part, b, b_stride);
    mma_sync(sum, a_part, b_part, sum);
  } else {
    fragment<matrix_b, 16, 16, 16, half, row_major> b_part;
    load_matrix_sync(b_part, b, b_stride);
    mma_sync(sum, a_part, b_part, sum);
  }
}

#else

using half = _Float16;
inline half to_half(float x) { return half(x); }
inline float to_float(half x) { return float(x); }
inline float4 read_4(const float* source) {
  return {source[0], source[1], source[2], source[3]};
}
inline void write_4(half* target, const half (&x)[4]) {
  for (int n = 0; n < 4; ++n) target[n] = x[n];
}
struct Eight {
  half x[8];
};
inline Eight read_8(const half* source) {
  Eight result;
  for (int n = 0; n < 8; ++n) result.x[n] = source[n];
  return result;
}
inline void write_8(half* target, Eight x) {
  for (int n = 0; n < 8; ++n) target[n] = x.x[n];
}

// Here lane t holds the numbers t, t + 32, t + 64, ... The kernel must work with any
// layout, and this one is easy to get wrong by accident.
struct WarpPart {
  float x[8];
};
inline int row_of(int lane, int n) { return (lane + 32 * n) / 16; }
inline int column_of(int lane, int n) { return (lane + 32 * n) % 16; }

inline void warp_load(int lane, const float* source, int stride, WarpPart& part) {
  for (int n = 0; n < 8; ++n)
    part.x[n] = source[row_of(lane, n) * stride + column_of(lane, n)];
}
inline void warp_store(int lane, float* target, int stride, const WarpPart& part) {
  for (int n = 0; n < 8; ++n)
    target[row_of(lane, n) * stride + column_of(lane, n)] = part.x[n];
}
template <bool kTransposed>
inline void warp_multiply_add(int lane, const half* a, int a_stride, const half* b,
                              int b_stride, WarpPart& sum) {
  for (int n = 0; n < 8; ++n) {
    const int i = row_of(lane, n), j = column_of(lane, n);
    for (int k = 0; k < 16; ++k)
      sum.x[n] += float(a[i * a_stride + k]) *
                  float(kTransposed ? b[j * b_stride + k] : b[k * b_stride + j]);
  }
}
#endif

// A table that is stored in parts of 16 x 16, one part after the other. A warp reads
// or writes a whole part at once. In a normal table the 16 rows of a part can be 128
// bytes apart, and then they all lie in the same few of the 32 memory banks and have
// to be fetched one by one. Here they follow each other without a gap.
template <typename T, int kRows, int kColumns>
struct Tiled {
  T part[kRows / 16][kColumns / 16][16][16];

  XSAKE_DEVICE T& at(int i, int j) { return part[i / 16][j / 16][i % 16][j % 16]; }
  XSAKE_DEVICE const T& at(int i, int j) const {
    return part[i / 16][j / 16][i % 16][j % 16];
  }
};
constexpr int kStride = 16;  // the distance between two rows of a part

}  // namespace xsake
