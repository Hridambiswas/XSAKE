#pragma once

namespace xsake {

enum class Number { kFloat32, kFloat16 };

// The steps of one round. A lower number than kAllSteps is only for timing: each
// round stops after that step, so the output is wrong.
enum Step { kLoadStep = 0, kScoreStep = 1, kWeighStep = 2, kAllSteps = 3 };

// Forward pass on the GPU. All pointers are GPU memory.
//
// q, k, v, out: [batch, heads, seq, dim]
// row_start, kv_index: the kept blocks, see kept_blocks.py
// dim must be 32 or 64, and block_size a multiple of 32 that divides seq.
//
// q, k, v and out are all float32, or all float16. The float16 kernel uses the tensor
// cores of the GPU, and needs q, k and v to be 16 byte aligned.
//
// Returns when the work is queued on the stream, not when it is done.
// Throws std::runtime_error if the launch fails.
void block_sparse_attention(Number number, const void* q, const void* k, const void* v,
                            const int* row_start, const int* kv_index, int batch,
                            int heads, int seq, int dim, int block_size, float scale,
                            bool causal, void* out, void* cuda_stream,
                            int last_step = kAllSteps);

}  // namespace xsake
