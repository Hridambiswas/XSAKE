# XSAKE

Sparse attention in JAX where **each head gets its own amount of sparsity**, plus the training code around it.

Most sparse attention patterns give every head the same mask. But heads behave differently: some focus on a few tokens, others look almost everywhere. XSAKE measures that and sets the sparsity of each head from it. I call the method HADS, for Head-Adaptive Dynamic Sparsity.

## Status

| | |
|---|---|
| Working | HADS mask construction, reference attention, GPT-style model, short CPU training test, CUDA kernel that skips the dropped blocks |
| Tested | 91 tests pass on a CPU. The 60 tests of the CUDA kernel also pass on a Tesla T4 |
| Speed | Measured for the CUDA kernel on a T4. For the same work it is 1.5 to 1.7 times slower than PyTorch. When it skips 43% of the blocks or more, it is faster from 4096 tokens on. [Numbers below](#gpu-numbers) |
| Not verified | Speed and memory of the JAX code |
| Known gap | The Pallas kernel still computes every block and then masks it, so it saves no compute yet |

Earlier versions of this page listed speed and memory gains. They are withdrawn until they can be measured with raw logs published next to them.

## How HADS works

1. Run a few calibration batches and measure the entropy of each head's attention.
2. Map entropy to sparsity. A focused head (low entropy) can skip up to 90% of its long range blocks. A diffuse head (high entropy) skips as little as 10%.
3. Build a block mask for each head. Nearby blocks are always kept, and long range blocks fill the remaining budget.
4. Recalibrate during training.

```
sparsity(h) = max − (H(h) − H_min) / (H_max − H_min) × (max − min)        min = 0.10, max = 0.90
```

The full derivation is in [`kernels/hads/hads_theory.md`](kernels/hads/hads_theory.md).

## The CUDA kernel, step by step

[`kernels/cuda/`](kernels/cuda) holds a kernel in CUDA C++ that only computes the blocks each head keeps. It is called from PyTorch.

1. **List the kept blocks.** A mask says yes or no for every block, so reading it means visiting every block. [`kept_blocks.py`](kernels/cuda/kept_blocks.py) turns it into a list: for each head and each row of query blocks, the key blocks to compute. This is the CSR layout known from sparse matrices.
2. **Split the work.** One group of 512 GPU threads takes 64 queries of one head. All groups are independent, so the GPU can run them in any order.
3. **Walk the list.** The group loads 32 keys at a time from the kept blocks. A skipped block is not in the list, so it is never loaded and never multiplied.
4. **Score.** Multiply the 64 queries with the 32 keys. This is a small matrix product in the fast memory that the threads of a group share. Each thread computes 2 x 2 scores, so it uses every number it loads twice.
5. **Keep a running softmax.** Softmax needs the largest score and the sum over all keys, but those are only known at the end. So the group keeps the largest score so far. When a larger one turns up, it scales down what it has summed up. The full table of scores is never stored.
6. **Add the values.** Multiply the weights with the 32 values and add them to the running sum. Each thread keeps its part of the sum in its own registers.
7. **Finish.** Divide by the total weight and write the 64 outputs.

The steps are in [`tile_steps.h`](kernels/cuda/tile_steps.h), which also compiles for the CPU. The tests run every thread in turn there and compare the result with a plain C++ version, which is checked against JAX.

```bash
python kernels/cuda/build.py          # needs PyTorch, and nvcc for the GPU version
pytest tests/test_cuda_torch.py
```

```python
from kernels.cuda.attention import BlockSparseAttention

attend = BlockSparseAttention(block_mask, heads=12, block_size=64)
out = attend(q, k, v)                 # float32 [batch, heads, tokens, 32 or 64]
```

It has no backward pass yet, so it can't train a model.

### GPU numbers

One Tesla T4, 12 heads of width 64, float32, median of 30 runs in milliseconds. "Medium" keeps 52 to 73% of the blocks and "heavy" 13 to 38%, less for longer inputs.

| Tokens | PyTorch, dense | PyTorch, heavy mask | CUDA kernel, nothing skipped | CUDA kernel, medium mask | CUDA kernel, heavy mask |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1.74 | 1.53 | 2.97 | 1.53 | 0.88 |
| 4096 | 19.16 | 25.73 | 30.07 | 17.17 | 5.53 |
| 8192 | 75.57 | 105.58 | 119.09 | 63.10 | 17.48 |
| 16384 | 304.73 | out of memory | 468.55 | 247.04 | 62.75 |

- **Where it loses:** for the same work it is 1.5 to 1.7 times slower than PyTorch's dense attention. With the light mask, which keeps 72 to 92%, it is also slower than dense. And PyTorch in float16, which this kernel doesn't support, is more than 4 times faster than in float32. That is faster than this kernel in every setting, except for the heavy mask at 8192 tokens, where it is a tie, and at 16384 tokens, with 69.74 ms against 62.75 ms.
- **Where it helps:** against PyTorch with the same mask, it is faster in all settings but one, the light mask at 1024 tokens. It also needs far less memory, 24 MB instead of 3864 MB at 8192 tokens.
- **HADS or one fixed mask for all heads:** no real difference in speed when both keep the same share.

The inputs are random and the masks come from a synthetic profile, so this says nothing about the quality of a real model. The [full table and the raw logs](benchmarks/results/cuda_t4_2026-12-29_run3) also show how far each output is from dense attention.

### What made it faster

The first version was about 5 times slower than this one. Each row adds one change to the row above. Times are for 8192 tokens, median of 40 runs in milliseconds.

| Change | Nothing skipped | Heavy mask | Did it help? |
| --- | --- | --- | --- |
| First version | 579.89 | 84.23 | |
| Each thread computes 2 x 2 scores and uses every loaded number twice | 339.37 | 50.04 | Yes |
| The running sums stay in registers | 280.31 | 41.06 | Yes |
| All threads share the softmax step, not only one per query | 267.56 | 39.42 | A little |
| 64 queries per group instead of 32, so keys and values are read half as often | 266.56 | 38.87 | Hardly. 3% at 16384 tokens with the heavy mask, and slower at 1024 |
| Queries and keys stored by channel | 116.62 | 17.25 | Yes, the most |

The last change came from timing the steps one by one (nothing skipped, 8192 tokens):

| Version | Load | Score | Softmax | Add |
| --- | --- | --- | --- | --- |
| First version | 22.71 | 416.60 | 57.50 | 83.07 |
| Before the last change | 16.01 | 214.53 | 2.41 | 34.65 |
| Now | 19.39 | 51.56 | 6.56 | 39.10 |

Scoring and adding do the same number of multiplications, but scoring took 6 times as long. The shared memory has 32 banks, and each bank serves one address at a time. Neighbouring threads read keys that were 512 bytes apart, which is always the same bank, so they waited for each other. Stored by channel, those keys lie next to each other.

The first five rows are from [run 2](benchmarks/results/cuda_t4_2026-12-29_run2) and the last one is from [run 3](benchmarks/results/cuda_t4_2026-12-29_run3), which also timed the version before it again: 267.60 and 39.20 ms. The step times are differences between two medians, so small ones are rough.

## Layout

| Folder | Contents |
|---|---|
| [`kernels/`](kernels) | HADS masks, Pallas attention, softmax and layer norm kernels, Triton baseline |
| [`model/`](model) | GPT-style transformer in Flax |
| [`training/`](training) | Training loop, optimizer, checkpoints, mixed precision |
| [`distributed/`](distributed) | Device mesh, sharding, multi-device training step |
| [`benchmarks/`](benchmarks) | Latency, memory and throughput scripts |
| [`observability/`](observability) | Metrics store, profiler, dashboard |
| [`failure_analysis/`](failure_analysis) | Notes on what broke and how it was fixed |
| [`docs/`](docs) | Design documents |

## Run it

```bash
git clone https://github.com/Hridambiswas/XSAKE.git
cd XSAKE
pip install -e ".[dev,observability]"
pytest tests
```

There is an interactive [visual demo](https://xsake-hridam.vercel.app/hads) of the per-head masks. Its figures are illustrative.

## Next

1. Support float16 in the CUDA kernel, where PyTorch is still far ahead.
2. Benchmark with masks measured on a real model instead of synthetic ones.
3. Make the Pallas kernel skip blocks too.

## License

[MIT](LICENSE)
