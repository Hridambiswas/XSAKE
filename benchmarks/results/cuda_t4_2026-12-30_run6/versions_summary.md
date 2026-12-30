| Median ms | 1024, nothing skipped | 4096, nothing skipped | 8192, nothing skipped | 16384, nothing skipped | 1024, heavy | 4096, heavy | 8192, heavy | 16384, heavy | torch dense, 16384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| keys and values together | 2.23 | 16.38 | 63.63 | 251.77 | 0.96 | 3.02 | 9.44 | 32.54 | 61.70 |
| parts in one piece | 1.25 | 9.63 | 37.11 | 149.10 | 0.54 | 1.71 | 5.34 | 18.48 | 63.05 |
| four at a time | 1.13 | 8.42 | 32.93 | 133.21 | 0.50 | 1.53 | 4.80 | 16.47 | 63.36 |

| Added ms, 8192 tokens, nothing skipped | load | score | weigh | add | all |
| --- | --- | --- | --- | --- | --- |
| keys and values together | 5.38 | 25.53 | 10.93 | 21.78 | 63.63 |
| parts in one piece | 6.48 | 9.50 | 13.51 | 7.63 | 37.11 |
| four at a time | 6.47 | 9.63 | 9.50 | 7.33 | 32.93 |
