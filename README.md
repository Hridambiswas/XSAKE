# XSAKE

Sparse attention in JAX where **each head gets its own amount of sparsity**, plus the training code around it.

Most sparse attention patterns give every head the same mask. But heads behave differently: some focus on a few tokens, others look almost everywhere. XSAKE measures that and sets the sparsity of each head from it. I call the method HADS, for Head-Adaptive Dynamic Sparsity.

## Status

| | |
|---|---|
| Working | HADS mask construction, reference attention, GPT-style model, short CPU training test |
| Tested | 40 tests, all passing on CPU |
| Not verified | Speed and memory. No benchmark logs are published yet |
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
2. **Split the work.** One group of 256 GPU threads takes 32 queries of one head. All groups are independent, so the GPU can run them in any order.
3. **Walk the list.** The group loads 32 keys at a time from the kept blocks. A skipped block is not in the list, so it is never loaded and never multiplied.
4. **Score.** Multiply the 32 queries with the 32 keys. This is a small matrix product in the fast memory that the threads of a group share.
5. **Keep a running softmax.** Softmax needs the largest score and the sum over all keys, but those are only known at the end. So the group keeps the largest score so far. When a larger one turns up, it scales down what it has summed up. The full table of scores is never stored.
6. **Add the values.** Multiply the weights with the 32 values and add them to the running sum.
7. **Finish.** Divide by the total weight and write the 32 outputs.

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

1. Make the kernel skip masked blocks instead of computing them.
2. Benchmark on a GPU against dense attention and fixed sparse patterns, with raw logs committed.

## License

[MIT](LICENSE)
