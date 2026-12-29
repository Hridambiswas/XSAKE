#pragma once

namespace xsake {

// The steps of one round. A lower number than kAllSteps is only for timing: each
// round stops after that step, so the output is wrong.
enum Step { kLoadStep = 0, kScoreStep = 1, kWeighStep = 2, kAllSteps = 3 };

// Forward pass on the GPU. All pointers are GPU memory.
//
// q, k, v, out: [batch, heads, seq, dim]
// row_start, kv_index: the kept blocks, see kept_blocks.py
// dim must be 32 or 64, and block_size a multiple of 32 that divides seq.
//
// Returns when the work is queued on the stream, not when it is done.
// Throws std::runtime_error if the launch fails.
void block_sparse_attention(const float* q, const float* k, const float* v,
                            const int* row_start, const int* kv_index, int batch,
                            int heads, int seq, int dim, int block_size, float scale,
                            bool causal, float* out, void* cuda_stream,
                            int last_step = kAllSteps);

}  // namespace xsake
