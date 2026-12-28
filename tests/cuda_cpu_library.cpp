// Plain C functions around the C++ code, so the tests can call it with ctypes.
#include "../kernels/cuda/reference.h"

extern "C" void xsake_reference(const float* q, const float* k, const float* v,
                                const uint8_t* mask, int batch, int heads, int seq,
                                int dim, int block_size, float scale, int causal,
                                float* out) {
  xsake::attention_reference(q, k, v, mask, batch, heads, seq, dim, block_size, scale,
                             causal != 0, out);
}
