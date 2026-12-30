# XSAKE

Sparse attention in JAX where **each head gets its own amount of sparsity**, plus the training code around it.

Most sparse attention patterns give every head the same mask. But heads behave differently: some focus on a few tokens, others look almost everywhere. XSAKE measures that and sets the sparsity of each head from it. I call the method HADS, for Head-Adaptive Dynamic Sparsity.

## Status

| | |
|---|---|
| Working | HADS mask construction, reference attention, GPT-style model, short CPU training test, CUDA kernel that skips the dropped blocks |
| Tested | 123 tests pass on a CPU. The 109 tests of the CUDA kernel also pass on a Tesla T4 |
| Speed | Measured for the CUDA kernel on a T4. For the same work it is slower than PyTorch, 1.5 to 1.7 times in float32 and 3.7 to 3.8 times in float16. When it skips most blocks, it is faster from 4096 tokens on. [Numbers below](#gpu-numbers) |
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

**float16** takes the same steps with two differences, in [`half_steps.h`](kernels/cuda/half_steps.h). The tensor cores do both matrix products. These are parts of the GPU that can only multiply small float16 matrices, 16 x 16 numbers at a time, and add up the result in float32. And a group loads 64 keys at a time, as float16 needs half the memory. Scores and running sums stay in float32: a float16 sum can't count further than 2048.

```bash
python kernels/cuda/build.py          # needs PyTorch, and nvcc for the GPU version
pytest tests/test_cuda_torch.py
```

```python
from kernels.cuda.attention import BlockSparseAttention

attend = BlockSparseAttention(block_mask, heads=12, block_size=64)
out = attend(q, k, v)                 # float32 or float16 [batch, heads, tokens, 32 or 64]
```

It has no backward pass yet, so it can't train a model.

### GPU numbers

One Tesla T4, 12 heads of width 64, median of 30 runs in milliseconds. "Medium" keeps 52 to 73% of the blocks and "heavy" 13 to 38%, less for longer inputs.

**float16**

| Tokens | PyTorch, dense | PyTorch, heavy mask | CUDA kernel, nothing skipped | CUDA kernel, medium mask | CUDA kernel, heavy mask |
| --- | --- | --- | --- | --- | --- |
| 1024 | 0.44 | 0.80 | 1.70 | 1.01 | 0.62 |
| 2048 | 1.20 | 2.94 | 4.53 | 3.05 | 1.37 |
| 4096 | 4.78 | 11.63 | 17.82 | 10.25 | 3.40 |
| 8192 | 19.15 | 47.16 | 69.96 | 37.71 | 10.42 |
| 16384 | 75.33 | 192.58 | 276.62 | 143.84 | 35.94 |

**float32**

| Tokens | PyTorch, dense | PyTorch, heavy mask | CUDA kernel, nothing skipped | CUDA kernel, medium mask | CUDA kernel, heavy mask |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1.93 | 1.49 | 3.32 | 1.72 | 0.92 |
| 2048 | 5.18 | 7.01 | 7.80 | 5.18 | 2.11 |
| 4096 | 20.33 | 27.53 | 31.80 | 18.01 | 5.81 |
| 8192 | 80.54 | 115.19 | 125.55 | 67.64 | 18.90 |
| 16384 | 330.96 | out of memory | 496.49 | 262.80 | 67.10 |

- **Where it loses:** for the same work it is 3.7 to 3.8 times slower than PyTorch's dense attention in float16, and 1.5 to 1.7 times in float32. In float16 the light and the medium mask don't make up for that, at any length. The heavy mask does from 4096 tokens on: 1.4 times faster there, and 2.1 times at 16384 tokens.
- **PyTorch with the same mask:** in float16 this kernel is 3.4 to 5.4 times faster with the heavy mask from 4096 tokens on, and 1.1 to 1.4 times with the medium one. With the light mask it is slower. It needs 36 MB instead of 2316 MB at 8192 tokens.
- **float16 or float32:** float16 makes this kernel 1.5 to 2.0 times faster, but PyTorch 4.2 to 4.4 times.
- **HADS or one fixed mask for all heads:** no real difference in speed from 2048 tokens on, when both keep the same share.

The inputs are random and the masks come from a synthetic profile, so this says nothing about the quality of a real model. The [full table and the raw logs](benchmarks/results/cuda_t4_2026-12-30_run5) also show how far each output is from dense attention.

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

The same for float16, from [run 5](benchmarks/results/cuda_t4_2026-12-30_run5), nothing skipped:

| Change | 8192 tokens | 16384 tokens | Did it help? |
| --- | --- | --- | --- |
| First float16 version, on the tensor cores | 73.46 | 293.15 | |
| Scores stay in registers between two steps | 68.79 | 275.84 | Yes, 6% |
| Keys and values are loaded together | 68.99 | 273.59 | No real difference |

Loading takes only 6 of the 69 ms now. Scoring takes 27 and adding 23, so the tensor cores are still waiting for something.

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

1. Find out what the tensor cores wait for in float16, where PyTorch is still far ahead.
2. Benchmark with masks measured on a real model instead of synthetic ones.
3. Make the Pallas kernel skip blocks too.

## License

[MIT](LICENSE)
