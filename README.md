# XSAKE

Sparse attention in JAX where **each head gets its own amount of sparsity**, plus the training code around it.

Most sparse attention patterns give every head the same mask. But heads behave differently: some focus on a few tokens, others look almost everywhere. XSAKE measures that and sets the sparsity of each head from it. I call the method HADS, for Head-Adaptive Dynamic Sparsity.

## Status

| | |
|---|---|
| Working | HADS mask construction, reference attention, GPT-style model, short CPU training test, CUDA kernel that skips the dropped blocks |
| Tested | 142 tests pass on a CPU. The 109 tests of the CUDA kernel also pass on a Tesla T4 |
| Speed | Measured for the CUDA kernel on a T4. For the same work it is slower than PyTorch, 1.4 to 1.6 times in float32 and 1.6 to 1.9 times in float16. When it skips most blocks, it is up to 4 times faster than dense attention in float16. [Numbers below](#gpu-numbers) |
| Quality | Tested on one small language model. HADS breaks it, unless every head also keeps the first block. Even then one fixed mask is as good. [Losses below](#does-a-real-model-survive-the-masks) |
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

## Does a real model survive the masks?

HADS as described above does not work on the one model tested. It works once every head also keeps the first block, but then a simpler mask works just as well.

Tested on [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), a small language model with 30 layers of 9 heads. Four books set the sparsity of each head. Other books then measure how much the loss of the model grows compared with dense attention. The loss says how badly it predicts the next token. Dense attention has a loss of about 2.9. Lower is better, with 95% intervals over the books:

| Mask | Blocks kept, 4096 tokens | 1024 tokens | 2048 tokens | 4096 tokens |
| --- | --- | --- | --- | --- |
| HADS, medium | 55% | 2.095 (1.995 to 2.188) | 2.116 (2.038 to 2.188) | 2.053 (1.919 to 2.178) |
| One fixed mask, same share | 55% | 0.840 (0.792 to 0.890) | 1.461 (1.387 to 1.534) | 0.850 (0.781 to 0.914) |
| Only the nearby blocks | 9% | 1.628 (1.563 to 1.688) | 1.619 (1.566 to 1.671) | 1.656 (1.574 to 1.727) |
| HADS, medium, and the first block | 57% | 0.019 (0.014 to 0.023) | 0.035 (0.029 to 0.041) | 0.052 (0.044 to 0.060) |
| One fixed mask, same share, and the first block | 58% | 0.013 (0.009 to 0.018) | 0.025 (0.019 to 0.032) | 0.031 (0.025 to 0.037) |
| HADS, heavy, and the first block | 21% | 0.047 (0.036 to 0.059) | 0.076 (0.066 to 0.087) | 0.115 (0.092 to 0.136) |
| One fixed mask, same share, and the first block | 21% | 0.046 (0.035 to 0.057) | 0.073 (0.061 to 0.084) | 0.108 (0.087 to 0.129) |
| Only the nearby blocks and the first one | 12% | 0.063 (0.048 to 0.078) | 0.098 (0.086 to 0.112) | 0.149 (0.122 to 0.175) |

- **Without the first block the model breaks.** Many heads look at the first tokens when they have nothing else to do. The first block gets 38% of the attention of an average head at 2048 tokens, from the queries that have it outside of their window.
- **HADS makes this worse than a fixed mask does.** It cuts the most from heads with low entropy, and those are the ones that look at the first block the most: 48% for the head with the lowest entropy of a layer, 27% for the one with the highest.
- **With the first block it works.** The loss grows by 0.02 to 0.05 with the medium HADS mask and by 0.05 to 0.12 with the heavy one. `keep_first=True` turns it on. It is off by default for now.
- **But the entropy doesn't help here.** With the same share of blocks, one fixed mask for all heads is as good as HADS. It is even a little better than the medium HADS mask. Keeping only the nearby blocks and the first one loses a little more, but it needs about half the blocks of the heavy masks.

This is one small model, one kind of text and one random draw of each mask. The model was not trained with the masks. There were 16 books for 1024 and 2048 tokens, and 8 of them for 4096. The masked model ran with PyTorch's attention on a CPU, which gives the same output as the kernel below up to rounding.

```bash
pip install torch huggingface_hub tokenizers safetensors pyarrow
python -m benchmarks.real_model --out logs
python -m benchmarks.real_model_summary logs/quality.jsonl
```

The [losses of every book](benchmarks/results/real_model_2026-12-31) are in the repository.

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

**float16** takes the same steps with two differences, in [`half_steps.h`](kernels/cuda/half_steps.h). The tensor cores do both matrix products. These are parts of the GPU that can only multiply small float16 matrices, 16 x 16 numbers at a time, and add up the result in float32. And a group loads 64 keys at a time, as float16 needs half the memory. Scores and running sums stay in float32: a float16 sum can't count further than 2048. The tables lie in memory in parts of 16 x 16, the size that a tensor core takes. Each round also asks for the keys and values of the next one before it starts its own work.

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
| 1024 | 0.45 | 0.70 | 0.72 | 0.44 | 0.26 |
| 2048 | 1.08 | 2.61 | 2.04 | 1.35 | 0.58 |
| 4096 | 4.29 | 10.52 | 7.85 | 4.56 | 1.55 |
| 8192 | 16.69 | 42.58 | 30.92 | 16.56 | 4.70 |
| 16384 | 66.90 | 176.21 | 121.05 | 63.29 | 16.06 |

**float32**

| Tokens | PyTorch, dense | PyTorch, heavy mask | CUDA kernel, nothing skipped | CUDA kernel, medium mask | CUDA kernel, heavy mask |
| --- | --- | --- | --- | --- | --- |
| 1024 | 2.36 | 1.46 | 3.38 | 1.45 | 0.82 |
| 2048 | 4.66 | 6.23 | 7.19 | 4.69 | 1.94 |
| 4096 | 18.19 | 25.01 | 28.69 | 16.38 | 5.30 |
| 8192 | 72.32 | 103.59 | 114.59 | 60.65 | 16.86 |
| 16384 | 295.95 | out of memory | 450.62 | 237.75 | 60.51 |

- **Where it loses:** for the same work it is 1.6 to 1.9 times slower than PyTorch's dense attention in float16, and 1.4 to 1.6 times in float32. In float16 the light mask doesn't make up for that at any length, and the medium one is between 5% faster and 25% slower.
- **Where it helps:** with the heavy mask in float16 it is faster than dense attention at every length, 1.7 times at 1024 tokens and 4.2 times at 16384.
- **PyTorch with the same mask:** in float16 this kernel is faster in every setting, from 1.5 times (light, 1024 tokens) to 11 times (heavy, 16384 tokens). It needs 36 MB instead of 2316 MB at 8192 tokens.
- **HADS or one fixed mask for all heads:** no real difference in speed from 2048 tokens on, when both keep the same share.

The inputs are random and these masks come from a synthetic profile. The [full table and the raw logs](benchmarks/results/cuda_t4_2026-12-31_run8) also show how far each output is from dense attention.

### With the masks of a real model

The attention of all 30 layers of SmolLM2-135M in float16, each layer with its own measured mask. Attention is causal here: a token only looks back, and both PyTorch and the kernel make use of that. Milliseconds for the whole model, and in brackets how many times faster than PyTorch:

| Tokens | PyTorch, dense | Nothing skipped | HADS, medium, and the first block | HADS, heavy, and the first block | Only the nearby blocks and the first one |
| --- | --- | --- | --- | --- | --- |
| 1024 | 7.1 | 13.8 (0.5x) | 5.8 (1.2x) | 4.1 (1.7x) | 6.7 (1.1x) |
| 2048 | 12.5 | 27.1 (0.5x) | 17.0 (0.7x) | 8.9 (1.4x) | 7.2 (1.7x) |
| 4096 | 42.8 | 101.1 (0.4x) | 54.0 (0.8x) | 21.9 (2.0x) | 13.6 (3.2x) |
| 8192 | 200.8 | 358.4 (0.6x) | 191.7 (1.0x) | 62.6 (3.2x) | 26.1 (7.7x) |

The losses above say what each mask costs in quality. The heavy mask keeps 21% of the blocks at 4096 tokens and is 2 times faster there. Keeping only the nearby blocks and the first one is 3.2 times faster and loses slightly more. The times at 1024 tokens are rough, as each layer takes only a fraction of a millisecond.

### What made it faster

The first float32 version was about 5 times slower than this one. Each row adds one change to the row above. Times are for 8192 tokens, median of 40 runs in milliseconds.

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

The same for float16, nothing skipped:

| Change | 8192 tokens | 16384 tokens | Did it help? |
| --- | --- | --- | --- |
| First float16 version, on the tensor cores | 73.46 | 293.15 | |
| Scores stay in registers between two steps | 68.79 | 275.84 | Yes, 6% |
| Keys and values are loaded together | 68.99 | 273.59 | No real difference |
| The last version again, in another run | 63.63 | 251.77 | The same code, so compare the rows below with this one |
| Tables stored in parts of 16 x 16 | 37.11 | 149.10 | Yes, the most |
| Scores and weights are read and written four at a time | 32.93 | 133.21 | Yes, 11% |
| The last version again, in another run | 31.95 | 130.90 | The same code again |
| Weights are powers of 2 instead of e | 29.21 | 118.76 | Yes, 9% |
| Each round asks for the keys and values of the next one before it starts | 29.15 | 116.41 | Hardly, 0 to 3% from 4096 tokens on |

The first three rows are from [run 5](benchmarks/results/cuda_t4_2026-12-30_run5), the next three from [run 6](benchmarks/results/cuda_t4_2026-12-30_run6) and the last three from [run 8](benchmarks/results/cuda_t4_2026-12-31_run8). The GPU has an instruction for 2^x, while e^x needs more steps around it. Asking early was meant to hide the wait for the main memory. It gained little, so that wait was probably not what held the kernel up. The steps at 8192 tokens, in run 6:

| Version | Load | Score | Softmax | Add |
| --- | --- | --- | --- | --- |
| Before the parts of 16 x 16 | 5.38 | 25.53 | 10.93 | 21.78 |
| After run 6 | 6.47 | 9.63 | 9.50 | 7.33 |

It was the memory banks again. A warp loads 16 rows at once, and they were 128 bytes apart, so all of them wanted the same few banks.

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

1. Close the rest of the gap in float16, 1.6 to 1.9 times for the same work.
2. Find out if any way to give each head its own mask beats one fixed mask of the same size.
3. Make the Pallas kernel skip blocks too.

## License

[MIT](LICENSE)
