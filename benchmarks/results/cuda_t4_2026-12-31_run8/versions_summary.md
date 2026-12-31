| Median ms | 1024, nothing skipped | 4096, nothing skipped | 8192, nothing skipped | 16384, nothing skipped | 1024, heavy | 4096, heavy | 8192, heavy | 16384, heavy | torch dense, 16384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| before | 1.01 | 8.13 | 31.95 | 130.90 | 0.43 | 1.50 | 4.67 | 16.14 | 61.33 |
| powers of 2 | 1.07 | 7.65 | 29.21 | 118.76 | 0.49 | 1.44 | 4.43 | 15.50 | 61.30 |
| loading ahead | 0.98 | 7.43 | 29.15 | 116.41 | 0.44 | 1.42 | 4.42 | 15.49 | 62.88 |

| Added ms, 8192 tokens, nothing skipped | load | score | weigh | add | all |
| --- | --- | --- | --- | --- | --- |
| before | 6.41 | 9.24 | 9.27 | 7.03 | 31.95 |
| powers of 2 | 6.55 | 9.36 | 7.85 | 5.44 | 29.21 |
| loading ahead | 6.04 | 8.48 | 6.98 | 7.65 | 29.15 |
