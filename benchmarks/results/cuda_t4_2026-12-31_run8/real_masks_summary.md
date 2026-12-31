| Tokens | Type | Method | Blocks kept | All layers, ms | Time vs torch dense | Extra memory, MB |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | float16 | torch dense | 100% | 7.1 | 1.00x | 3 |
| 1024 | float16 | ours, nothing skipped | 100% | 13.8 | 1.95x | 3 |
| 1024 | float16 | ours, window + first block | 43% | 6.7 | 0.95x | 4 |
| 1024 | float16 | torch, HADS + first block (light) | 99% | 24.7 | 3.50x | 29 |
| 1024 | float16 | ours, HADS + first block (light) | 95% | 11.4 | 1.62x | 3 |
| 1024 | float16 | torch, HADS + first block (medium) | 93% | 14.1 | 2.00x | 29 |
| 1024 | float16 | ours, HADS + first block (medium) | 78% | 5.8 | 0.82x | 3 |
| 1024 | float16 | torch, HADS + first block (heavy) | 55% | 14.0 | 1.98x | 28 |
| 1024 | float16 | ours, HADS + first block (heavy) | 51% | 4.1 | 0.58x | 3 |
| 1024 | float32 | torch dense | 100% | 15.3 | 1.00x | 2 |
| 1024 | float32 | ours, nothing skipped | 100% | 24.2 | 1.59x | 2 |
| 1024 | float32 | ours, window + first block | 43% | 11.1 | 0.73x | 2 |
| 1024 | float32 | torch, HADS + first block (light) | 99% | 30.5 | 2.00x | 47 |
| 1024 | float32 | ours, HADS + first block (light) | 95% | 23.7 | 1.55x | 2 |
| 1024 | float32 | torch, HADS + first block (medium) | 93% | 30.7 | 2.01x | 47 |
| 1024 | float32 | ours, HADS + first block (medium) | 78% | 19.5 | 1.28x | 2 |
| 1024 | float32 | torch, HADS + first block (heavy) | 55% | 30.5 | 2.00x | 47 |
| 1024 | float32 | ours, HADS + first block (heavy) | 51% | 12.9 | 0.85x | 2 |
| 2048 | float16 | torch dense | 100% | 12.5 | 1.00x | 7 |
| 2048 | float16 | ours, nothing skipped | 100% | 27.1 | 2.18x | 7 |
| 2048 | float16 | ours, window + first block | 23% | 7.2 | 0.57x | 7 |
| 2048 | float16 | torch, HADS + first block (light) | 95% | 47.2 | 3.79x | 110 |
| 2048 | float16 | ours, HADS + first block (light) | 85% | 21.4 | 1.72x | 7 |
| 2048 | float16 | torch, HADS + first block (medium) | 86% | 47.2 | 3.79x | 110 |
| 2048 | float16 | ours, HADS + first block (medium) | 65% | 17.0 | 1.36x | 7 |
| 2048 | float16 | torch, HADS + first block (heavy) | 36% | 47.3 | 3.79x | 110 |
| 2048 | float16 | ours, HADS + first block (heavy) | 32% | 8.9 | 0.71x | 7 |
| 2048 | float32 | torch dense | 100% | 50.4 | 1.00x | 4 |
| 2048 | float32 | ours, nothing skipped | 100% | 92.8 | 1.84x | 5 |
| 2048 | float32 | ours, window + first block | 23% | 20.8 | 0.41x | 5 |
| 2048 | float32 | torch, HADS + first block (light) | 95% | 146.1 | 2.90x | 184 |
| 2048 | float32 | ours, HADS + first block (light) | 85% | 74.9 | 1.48x | 5 |
| 2048 | float32 | torch, HADS + first block (medium) | 86% | 146.0 | 2.90x | 184 |
| 2048 | float32 | ours, HADS + first block (medium) | 65% | 57.8 | 1.15x | 5 |
| 2048 | float32 | torch, HADS + first block (heavy) | 36% | 145.7 | 2.89x | 184 |
| 2048 | float32 | ours, HADS + first block (heavy) | 32% | 28.9 | 0.57x | 5 |
| 4096 | float16 | torch dense | 100% | 42.8 | 1.00x | 14 |
| 4096 | float16 | ours, nothing skipped | 100% | 101.1 | 2.36x | 14 |
| 4096 | float16 | ours, window + first block | 12% | 13.6 | 0.32x | 14 |
| 4096 | float16 | torch, HADS + first block (light) | 88% | 238.5 | 5.57x | 436 |
| 4096 | float16 | ours, HADS + first block (light) | 78% | 72.2 | 1.69x | 14 |
| 4096 | float16 | torch, HADS + first block (medium) | 78% | 237.2 | 5.54x | 436 |
| 4096 | float16 | ours, HADS + first block (medium) | 57% | 54.0 | 1.26x | 14 |
| 4096 | float16 | torch, HADS + first block (heavy) | 26% | 235.5 | 5.50x | 436 |
| 4096 | float16 | ours, HADS + first block (heavy) | 21% | 21.9 | 0.51x | 14 |
| 4096 | float32 | torch dense | 100% | 214.9 | 1.00x | 9 |
| 4096 | float32 | ours, nothing skipped | 100% | 331.9 | 1.54x | 9 |
| 4096 | float32 | ours, window + first block | 12% | 41.7 | 0.19x | 9 |
| 4096 | float32 | torch, HADS + first block (light) | 88% | 562.3 | 2.62x | 729 |
| 4096 | float32 | ours, HADS + first block (light) | 78% | 257.6 | 1.20x | 9 |
| 4096 | float32 | torch, HADS + first block (medium) | 78% | 568.3 | 2.64x | 729 |
| 4096 | float32 | ours, HADS + first block (medium) | 57% | 192.4 | 0.90x | 9 |
| 4096 | float32 | torch, HADS + first block (heavy) | 26% | 563.0 | 2.62x | 729 |
| 4096 | float32 | ours, HADS + first block (heavy) | 21% | 74.6 | 0.35x | 9 |
| 8192 | float16 | torch dense | 100% | 200.8 | 1.00x | 27 |
| 8192 | float16 | ours, nothing skipped | 100% | 358.4 | 1.78x | 27 |
| 8192 | float16 | ours, window + first block | 6% | 26.1 | 0.13x | 27 |
| 8192 | float16 | torch, HADS + first block (light) | 84% | 958.8 | 4.77x | 1737 |
| 8192 | float16 | ours, HADS + first block (light) | 73% | 264.6 | 1.32x | 27 |
| 8192 | float16 | torch, HADS + first block (medium) | 73% | 970.7 | 4.83x | 1737 |
| 8192 | float16 | ours, HADS + first block (medium) | 52% | 191.7 | 0.95x | 27 |
| 8192 | float16 | torch, HADS + first block (heavy) | 21% | 972.7 | 4.84x | 1737 |
| 8192 | float16 | ours, HADS + first block (heavy) | 16% | 62.6 | 0.31x | 27 |
| 8192 | float32 | torch dense | 100% | 864.9 | 1.00x | 18 |
| 8192 | float32 | ours, nothing skipped | 100% | 1319.6 | 1.53x | 18 |
| 8192 | float32 | ours, window + first block | 6% | 86.6 | 0.10x | 18 |
| 8192 | float32 | torch, HADS + first block (light) | 84% | 2392.4 | 2.77x | 2898 |
| 8192 | float32 | ours, HADS + first block (light) | 73% | 956.4 | 1.11x | 18 |
| 8192 | float32 | torch, HADS + first block (medium) | 73% | 2330.3 | 2.69x | 2898 |
| 8192 | float32 | ours, HADS + first block (medium) | 52% | 675.2 | 0.78x | 18 |
| 8192 | float32 | torch, HADS + first block (heavy) | 21% | 2282.9 | 2.64x | 2898 |
| 8192 | float32 | ours, HADS + first block (heavy) | 16% | 212.8 | 0.25x | 18 |
