| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 1.78 | 1.78 to 1.78 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.41 | 0.41 to 0.41 | 0.23x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 2.27 | 2.27 to 2.30 | 1.27x | 3 | 3.9e-07 |
| 1024 | ours fp16, nothing skipped | 100% | 0.79 | 0.79 to 0.80 | 0.45x | 5 | 4.7e-04 |
| 1024 | torch with HADS mask (light) | 92% | 1.64 | 1.64 to 1.65 | 0.92x | 63 | 3.1e-01 |
| 1024 | torch fp16 with HADS mask (light) | 92% | 0.71 | 0.71 to 0.72 | 0.40x | 38 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 1.96 | 1.95 to 1.96 | 1.10x | 3 | 3.1e-01 |
| 1024 | ours fp16, HADS mask (light) | 92% | 0.68 | 0.60 to 0.69 | 0.38x | 5 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 1.68 | 1.67 to 1.74 | 0.95x | 3 | 1.6e-01 |
| 1024 | ours fp16, fixed mask (light) | 98% | 0.61 | 0.60 to 0.61 | 0.34x | 5 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.46 | 1.38 to 1.47 | 0.82x | 63 | 7.5e-01 |
| 1024 | torch fp16 with HADS mask (medium) | 73% | 0.68 | 0.67 to 0.69 | 0.38x | 38 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 1.43 | 1.42 to 1.50 | 0.80x | 3 | 7.5e-01 |
| 1024 | ours fp16, HADS mask (medium) | 73% | 0.47 | 0.46 to 0.48 | 0.26x | 5 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 1.40 | 1.38 to 1.40 | 0.79x | 3 | 5.2e-01 |
| 1024 | ours fp16, fixed mask (medium) | 79% | 0.50 | 0.50 to 0.51 | 0.28x | 5 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.44 | 1.38 to 1.49 | 0.81x | 63 | 1.3e+00 |
| 1024 | torch fp16 with HADS mask (heavy) | 38% | 0.69 | 0.69 to 0.71 | 0.39x | 38 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 0.80 | 0.79 to 0.83 | 0.45x | 3 | 1.3e+00 |
| 1024 | ours fp16, HADS mask (heavy) | 38% | 0.27 | 0.27 to 0.27 | 0.15x | 5 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 0.66 | 0.65 to 0.68 | 0.37x | 3 | 1.4e+00 |
| 1024 | ours fp16, fixed mask (heavy) | 35% | 0.24 | 0.24 to 0.24 | 0.13x | 5 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 4.55 | 4.53 to 4.63 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.04 | 1.03 to 1.08 | 0.23x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 7.10 | 7.08 to 7.17 | 1.56x | 6 | 5.0e-07 |
| 2048 | ours fp16, nothing skipped | 100% | 2.29 | 2.26 to 2.34 | 0.50x | 9 | 4.7e-04 |
| 2048 | torch with HADS mask (light) | 83% | 6.25 | 6.16 to 6.36 | 1.37x | 246 | 4.7e-01 |
| 2048 | torch fp16 with HADS mask (light) | 83% | 2.65 | 2.59 to 2.66 | 0.58x | 147 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 5.94 | 5.92 to 6.01 | 1.31x | 6 | 4.7e-01 |
| 2048 | ours fp16, HADS mask (light) | 83% | 1.85 | 1.82 to 1.88 | 0.41x | 9 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 5.98 | 5.97 to 5.99 | 1.32x | 6 | 4.4e-01 |
| 2048 | ours fp16, fixed mask (light) | 84% | 1.86 | 1.84 to 1.89 | 0.41x | 9 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 6.23 | 6.12 to 6.34 | 1.37x | 246 | 9.5e-01 |
| 2048 | torch fp16 with HADS mask (medium) | 63% | 2.65 | 2.64 to 2.66 | 0.58x | 147 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 4.60 | 4.57 to 4.61 | 1.01x | 6 | 9.5e-01 |
| 2048 | ours fp16, HADS mask (medium) | 63% | 1.45 | 1.43 to 1.48 | 0.32x | 9 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 4.65 | 4.62 to 4.66 | 1.02x | 6 | 7.3e-01 |
| 2048 | ours fp16, fixed mask (medium) | 65% | 1.49 | 1.46 to 1.51 | 0.33x | 9 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 6.10 | 6.09 to 6.12 | 1.34x | 246 | 1.8e+00 |
| 2048 | torch fp16 with HADS mask (heavy) | 25% | 2.64 | 2.50 to 2.68 | 0.58x | 147 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 1.86 | 1.85 to 1.90 | 0.41x | 6 | 1.8e+00 |
| 2048 | ours fp16, HADS mask (heavy) | 25% | 0.63 | 0.63 to 0.63 | 0.14x | 9 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 1.77 | 1.76 to 1.80 | 0.39x | 6 | 1.7e+00 |
| 2048 | ours fp16, fixed mask (heavy) | 24% | 0.62 | 0.61 to 0.63 | 0.14x | 9 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 17.83 | 17.71 to 17.95 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.20 | 4.17 to 4.27 | 0.24x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 28.41 | 28.23 to 28.45 | 1.59x | 12 | 6.5e-07 |
| 4096 | ours fp16, nothing skipped | 100% | 8.58 | 8.49 to 8.71 | 0.48x | 18 | 4.7e-04 |
| 4096 | torch with HADS mask (light) | 77% | 24.78 | 24.42 to 25.17 | 1.39x | 972 | 5.8e-01 |
| 4096 | torch fp16 with HADS mask (light) | 77% | 10.10 | 10.09 to 10.27 | 0.57x | 582 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 21.64 | 21.60 to 21.83 | 1.21x | 12 | 5.8e-01 |
| 4096 | ours fp16, HADS mask (light) | 77% | 6.37 | 6.31 to 6.46 | 0.36x | 18 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 21.48 | 21.42 to 21.71 | 1.20x | 12 | 5.5e-01 |
| 4096 | ours fp16, fixed mask (light) | 76% | 6.48 | 6.38 to 6.51 | 0.36x | 18 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 24.72 | 24.29 to 25.05 | 1.39x | 972 | 1.1e+00 |
| 4096 | torch fp16 with HADS mask (medium) | 57% | 10.11 | 10.09 to 10.27 | 0.57x | 582 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 16.15 | 16.04 to 16.22 | 0.91x | 12 | 1.1e+00 |
| 4096 | ours fp16, HADS mask (medium) | 57% | 4.85 | 4.82 to 4.88 | 0.27x | 18 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 16.41 | 16.27 to 16.49 | 0.92x | 12 | 8.5e-01 |
| 4096 | ours fp16, fixed mask (medium) | 58% | 4.86 | 4.83 to 4.90 | 0.27x | 18 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 24.40 | 23.97 to 24.58 | 1.37x | 972 | 2.3e+00 |
| 4096 | torch fp16 with HADS mask (heavy) | 18% | 10.09 | 10.07 to 10.10 | 0.57x | 582 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 5.23 | 5.20 to 5.24 | 0.29x | 12 | 2.3e+00 |
| 4096 | ours fp16, HADS mask (heavy) | 18% | 1.68 | 1.64 to 1.70 | 0.09x | 18 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 5.43 | 5.41 to 5.47 | 0.30x | 12 | 2.1e+00 |
| 4096 | ours fp16, fixed mask (heavy) | 19% | 1.71 | 1.68 to 1.75 | 0.10x | 18 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 71.19 | 71.13 to 71.77 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 16.61 | 16.59 to 16.63 | 0.23x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 112.92 | 112.78 to 113.27 | 1.59x | 25 | 8.7e-07 |
| 8192 | ours fp16, nothing skipped | 100% | 34.39 | 34.22 to 34.74 | 0.48x | 37 | 4.8e-04 |
| 8192 | torch with HADS mask (light) | 73% | 104.25 | 103.76 to 104.97 | 1.46x | 3864 | 6.4e-01 |
| 8192 | torch fp16 with HADS mask (light) | 73% | 42.05 | 41.82 to 42.24 | 0.59x | 2316 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 82.77 | 82.55 to 83.12 | 1.16x | 25 | 6.4e-01 |
| 8192 | ours fp16, HADS mask (light) | 73% | 24.13 | 23.99 to 24.30 | 0.34x | 37 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 82.91 | 82.73 to 83.23 | 1.16x | 25 | 6.1e-01 |
| 8192 | ours fp16, fixed mask (light) | 73% | 24.12 | 23.98 to 24.40 | 0.34x | 37 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 105.89 | 105.14 to 105.97 | 1.49x | 3864 | 1.3e+00 |
| 8192 | torch fp16 with HADS mask (medium) | 53% | 42.90 | 42.66 to 43.15 | 0.60x | 2316 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 61.00 | 60.89 to 61.30 | 0.86x | 24 | 1.3e+00 |
| 8192 | ours fp16, HADS mask (medium) | 53% | 17.85 | 17.73 to 18.01 | 0.25x | 36 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 61.72 | 61.40 to 61.92 | 0.87x | 24 | 9.3e-01 |
| 8192 | ours fp16, fixed mask (medium) | 54% | 17.85 | 17.70 to 17.99 | 0.25x | 36 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 105.26 | 104.83 to 105.76 | 1.48x | 3864 | 2.7e+00 |
| 8192 | torch fp16 with HADS mask (heavy) | 14% | 42.73 | 42.55 to 43.17 | 0.60x | 2316 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 17.15 | 17.08 to 17.28 | 0.24x | 24 | 2.7e+00 |
| 8192 | ours fp16, HADS mask (heavy) | 14% | 5.11 | 5.06 to 5.14 | 0.07x | 36 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 17.48 | 17.29 to 17.61 | 0.25x | 24 | 2.4e+00 |
| 8192 | ours fp16, fixed mask (heavy) | 15% | 5.22 | 5.20 to 5.24 | 0.07x | 36 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 307.30 | 305.29 to 308.50 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 69.69 | 69.34 to 69.73 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 462.59 | 459.88 to 463.50 | 1.51x | 51 | 1.2e-06 |
| 16384 | ours fp16, nothing skipped | 100% | 141.92 | 141.19 to 142.24 | 0.46x | 75 | 4.7e-04 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (light) | 72% | 179.05 | 178.52 to 179.63 | 0.58x | 9240 | 6.6e-01 |
| 16384 | ours, HADS mask (light) | 72% | 326.36 | 326.07 to 326.68 | 1.06x | 50 | 6.6e-01 |
| 16384 | ours fp16, HADS mask (light) | 72% | 93.50 | 93.23 to 93.79 | 0.30x | 74 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 326.30 | 325.87 to 326.52 | 1.06x | 50 | 6.2e-01 |
| 16384 | ours fp16, fixed mask (light) | 72% | 94.23 | 94.01 to 94.47 | 0.31x | 74 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (medium) | 52% | 178.84 | 178.30 to 179.66 | 0.58x | 9240 | 1.3e+00 |
| 16384 | ours, HADS mask (medium) | 52% | 240.43 | 240.00 to 240.70 | 0.78x | 50 | 1.3e+00 |
| 16384 | ours fp16, HADS mask (medium) | 52% | 68.15 | 67.88 to 68.52 | 0.22x | 74 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 234.43 | 234.40 to 234.48 | 0.76x | 50 | 9.6e-01 |
| 16384 | ours fp16, fixed mask (medium) | 52% | 68.28 | 68.13 to 68.65 | 0.22x | 74 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (heavy) | 13% | 179.44 | 178.87 to 179.78 | 0.58x | 9240 | 3.0e+00 |
| 16384 | ours, HADS mask (heavy) | 13% | 62.15 | 61.35 to 62.30 | 0.20x | 48 | 3.0e+00 |
| 16384 | ours fp16, HADS mask (heavy) | 13% | 17.42 | 17.32 to 17.46 | 0.06x | 72 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 59.74 | 59.73 to 59.75 | 0.19x | 48 | 2.6e+00 |
| 16384 | ours fp16, fixed mask (heavy) | 13% | 17.61 | 17.52 to 17.69 | 0.06x | 72 | 2.6e+00 |
