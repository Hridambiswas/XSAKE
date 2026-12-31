Written by `benchmarks/real_model.py` at the commit in `commit.txt`:

- `entropies.json` and `quality.jsonl`: `--quality 1024 2048 4096` with 16 books, stopped before 4096 tokens because that would have taken hours
- `quality_4096.jsonl`: `--calibrate 4096 8192 --quality 4096 --books 8`, the first 8 of the same books
- `summary.md`: `benchmarks/real_model_summary.py` on both files together
- `first_block/`: `--calibrate 1024 2048 4096 --quality`, at the commit in its own `commit.txt`
