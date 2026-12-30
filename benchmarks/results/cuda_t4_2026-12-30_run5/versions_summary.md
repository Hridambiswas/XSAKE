| Median ms | 1024, nothing skipped | 4096, nothing skipped | 8192, nothing skipped | 16384, nothing skipped | 1024, heavy | 4096, heavy | 8192, heavy | 16384, heavy | torch dense, 16384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tensor cores | 2.16 | 18.78 | 73.46 | 293.15 | 0.90 | 3.43 | 10.82 | 38.65 | 69.39 |
| scores in registers | 2.17 | 17.45 | 68.79 | 275.84 | 0.94 | 3.22 | 10.20 | 36.25 | 71.85 |
| keys and values together | 2.17 | 17.64 | 68.99 | 273.59 | 0.94 | 3.24 | 10.28 | 35.65 | 73.29 |

| Added ms, 8192 tokens, nothing skipped | load | score | weigh | add | all |
| --- | --- | --- | --- | --- | --- |
| tensor cores | 6.63 | 27.37 | 16.10 | 23.36 | 73.46 |
| scores in registers | 6.78 | 27.89 | 9.91 | 24.21 | 68.79 |
| keys and values together | 6.01 | 27.02 | 12.59 | 23.37 | 68.99 |
