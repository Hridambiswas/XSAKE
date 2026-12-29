| Median ms | 1024, nothing skipped | 4096, nothing skipped | 8192, nothing skipped | 16384, nothing skipped | 1024, heavy | 4096, heavy | 8192, heavy | 16384, heavy | torch dense, 16384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 queries | 7.49 | 69.09 | 267.60 | 1074.29 | 1.81 | 12.21 | 39.20 | 139.18 | 295.57 |
| keys by channel | 2.98 | 29.73 | 116.62 | 472.24 | 1.23 | 5.39 | 17.25 | 63.36 | 303.85 |

| Added ms, 8192 tokens, nothing skipped | load | score | weigh | add | all |
| --- | --- | --- | --- | --- | --- |
| 64 queries | 16.01 | 214.53 | 2.41 | 34.65 | 267.60 |
| keys by channel | 19.39 | 51.56 | 6.56 | 39.10 | 116.62 |
