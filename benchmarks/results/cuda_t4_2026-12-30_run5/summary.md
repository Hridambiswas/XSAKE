| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 1.93 | 1.92 to 1.93 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.44 | 0.44 to 0.45 | 0.23x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 3.32 | 2.54 to 3.32 | 1.72x | 3 | 3.9e-07 |
| 1024 | ours fp16, nothing skipped | 100% | 1.70 | 1.70 to 1.70 | 0.88x | 5 | 4.7e-04 |
| 1024 | torch with HADS mask (light) | 92% | 1.76 | 1.76 to 1.77 | 0.91x | 63 | 3.1e-01 |
| 1024 | torch fp16 with HADS mask (light) | 92% | 0.77 | 0.76 to 0.78 | 0.40x | 38 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 2.12 | 2.12 to 2.12 | 1.10x | 3 | 3.1e-01 |
| 1024 | ours fp16, HADS mask (light) | 92% | 1.23 | 1.22 to 1.35 | 0.64x | 5 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 1.86 | 1.70 to 1.88 | 0.97x | 3 | 1.6e-01 |
| 1024 | ours fp16, fixed mask (light) | 98% | 1.30 | 1.28 to 1.41 | 0.68x | 5 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.41 | 1.39 to 1.63 | 0.73x | 63 | 7.5e-01 |
| 1024 | torch fp16 with HADS mask (medium) | 73% | 0.84 | 0.82 to 0.84 | 0.44x | 38 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 1.72 | 1.60 to 1.77 | 0.90x | 3 | 7.5e-01 |
| 1024 | ours fp16, HADS mask (medium) | 73% | 1.01 | 1.01 to 1.12 | 0.53x | 5 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 1.48 | 1.40 to 1.50 | 0.77x | 3 | 5.2e-01 |
| 1024 | ours fp16, fixed mask (medium) | 79% | 1.12 | 1.05 to 1.13 | 0.58x | 5 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.49 | 1.46 to 1.73 | 0.77x | 63 | 1.3e+00 |
| 1024 | torch fp16 with HADS mask (heavy) | 38% | 0.80 | 0.80 to 0.80 | 0.42x | 38 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 0.92 | 0.91 to 0.93 | 0.48x | 3 | 1.3e+00 |
| 1024 | ours fp16, HADS mask (heavy) | 38% | 0.62 | 0.62 to 0.63 | 0.32x | 5 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 0.72 | 0.71 to 0.73 | 0.38x | 3 | 1.4e+00 |
| 1024 | ours fp16, fixed mask (heavy) | 35% | 0.51 | 0.50 to 0.53 | 0.27x | 5 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 5.18 | 5.16 to 5.33 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.20 | 1.19 to 1.21 | 0.23x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 7.80 | 7.77 to 8.05 | 1.51x | 6 | 5.0e-07 |
| 2048 | ours fp16, nothing skipped | 100% | 4.53 | 4.48 to 4.69 | 0.87x | 9 | 4.7e-04 |
| 2048 | torch with HADS mask (light) | 83% | 7.07 | 7.04 to 7.28 | 1.36x | 246 | 4.7e-01 |
| 2048 | torch fp16 with HADS mask (light) | 83% | 2.96 | 2.96 to 2.96 | 0.57x | 147 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 6.73 | 6.71 to 6.75 | 1.30x | 6 | 4.7e-01 |
| 2048 | ours fp16, HADS mask (light) | 83% | 3.87 | 3.80 to 3.94 | 0.75x | 9 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 6.74 | 6.72 to 6.83 | 1.30x | 6 | 4.4e-01 |
| 2048 | ours fp16, fixed mask (light) | 84% | 3.81 | 3.77 to 4.01 | 0.74x | 9 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 7.04 | 7.02 to 7.32 | 1.36x | 246 | 9.5e-01 |
| 2048 | torch fp16 with HADS mask (medium) | 63% | 2.96 | 2.95 to 2.96 | 0.57x | 147 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 5.18 | 5.16 to 5.22 | 1.00x | 6 | 9.5e-01 |
| 2048 | ours fp16, HADS mask (medium) | 63% | 3.05 | 2.95 to 3.26 | 0.59x | 9 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 5.24 | 5.23 to 5.31 | 1.01x | 6 | 7.3e-01 |
| 2048 | ours fp16, fixed mask (medium) | 65% | 3.06 | 3.01 to 3.20 | 0.59x | 9 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 7.01 | 6.99 to 7.33 | 1.35x | 246 | 1.8e+00 |
| 2048 | torch fp16 with HADS mask (heavy) | 25% | 2.94 | 2.85 to 2.95 | 0.57x | 147 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 2.11 | 2.07 to 2.16 | 0.41x | 6 | 1.8e+00 |
| 2048 | ours fp16, HADS mask (heavy) | 25% | 1.37 | 1.31 to 1.40 | 0.26x | 9 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 1.81 | 1.79 to 2.02 | 0.35x | 6 | 1.7e+00 |
| 2048 | ours fp16, fixed mask (heavy) | 24% | 1.40 | 1.30 to 1.42 | 0.27x | 9 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 20.33 | 20.25 to 20.37 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.78 | 4.67 to 4.80 | 0.24x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 31.80 | 31.12 to 31.92 | 1.56x | 12 | 6.5e-07 |
| 4096 | ours fp16, nothing skipped | 100% | 17.82 | 17.70 to 17.87 | 0.88x | 18 | 4.7e-04 |
| 4096 | torch with HADS mask (light) | 77% | 28.08 | 27.89 to 28.31 | 1.38x | 972 | 5.8e-01 |
| 4096 | torch fp16 with HADS mask (light) | 77% | 11.67 | 11.62 to 11.88 | 0.57x | 582 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 24.12 | 24.02 to 24.25 | 1.19x | 12 | 5.8e-01 |
| 4096 | ours fp16, HADS mask (light) | 77% | 13.65 | 13.63 to 13.78 | 0.67x | 18 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 23.98 | 23.94 to 24.08 | 1.18x | 12 | 5.5e-01 |
| 4096 | ours fp16, fixed mask (light) | 76% | 13.55 | 13.54 to 13.65 | 0.67x | 18 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 27.95 | 27.67 to 28.21 | 1.37x | 972 | 1.1e+00 |
| 4096 | torch fp16 with HADS mask (medium) | 57% | 11.66 | 11.63 to 11.85 | 0.57x | 582 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 18.01 | 17.99 to 18.04 | 0.89x | 12 | 1.1e+00 |
| 4096 | ours fp16, HADS mask (medium) | 57% | 10.25 | 10.16 to 10.27 | 0.50x | 18 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 18.25 | 18.16 to 18.33 | 0.90x | 12 | 8.5e-01 |
| 4096 | ours fp16, fixed mask (medium) | 58% | 10.37 | 10.35 to 10.48 | 0.51x | 18 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 27.53 | 27.47 to 27.98 | 1.35x | 972 | 2.3e+00 |
| 4096 | torch fp16 with HADS mask (heavy) | 18% | 11.63 | 11.60 to 11.84 | 0.57x | 582 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 5.81 | 5.77 to 5.87 | 0.29x | 12 | 2.3e+00 |
| 4096 | ours fp16, HADS mask (heavy) | 18% | 3.40 | 3.34 to 3.58 | 0.17x | 18 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 6.17 | 6.14 to 6.21 | 0.30x | 12 | 2.1e+00 |
| 4096 | ours fp16, fixed mask (heavy) | 19% | 3.49 | 3.44 to 3.71 | 0.17x | 18 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 80.54 | 80.50 to 81.04 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 19.15 | 19.10 to 19.18 | 0.24x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 125.55 | 125.46 to 125.60 | 1.56x | 25 | 8.7e-07 |
| 8192 | ours fp16, nothing skipped | 100% | 69.96 | 69.95 to 69.96 | 0.87x | 37 | 4.8e-04 |
| 8192 | torch with HADS mask (light) | 73% | 117.90 | 117.51 to 118.27 | 1.46x | 3864 | 6.4e-01 |
| 8192 | torch fp16 with HADS mask (light) | 73% | 47.93 | 47.38 to 48.05 | 0.60x | 2316 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 92.28 | 92.22 to 92.32 | 1.15x | 25 | 6.4e-01 |
| 8192 | ours fp16, HADS mask (light) | 73% | 51.55 | 51.52 to 51.63 | 0.64x | 37 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 92.25 | 92.07 to 92.33 | 1.15x | 25 | 6.1e-01 |
| 8192 | ours fp16, fixed mask (light) | 73% | 51.69 | 51.44 to 51.96 | 0.64x | 37 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 117.44 | 117.12 to 117.54 | 1.46x | 3864 | 1.3e+00 |
| 8192 | torch fp16 with HADS mask (medium) | 53% | 47.87 | 47.26 to 48.15 | 0.59x | 2316 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 67.64 | 67.52 to 67.78 | 0.84x | 24 | 1.3e+00 |
| 8192 | ours fp16, HADS mask (medium) | 53% | 37.71 | 37.55 to 37.72 | 0.47x | 36 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 67.72 | 67.64 to 67.93 | 0.84x | 24 | 9.3e-01 |
| 8192 | ours fp16, fixed mask (medium) | 54% | 37.87 | 37.78 to 38.02 | 0.47x | 36 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 115.19 | 114.43 to 115.66 | 1.43x | 3864 | 2.7e+00 |
| 8192 | torch fp16 with HADS mask (heavy) | 14% | 47.16 | 46.81 to 47.87 | 0.59x | 2316 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 18.90 | 18.52 to 18.94 | 0.23x | 24 | 2.7e+00 |
| 8192 | ours fp16, HADS mask (heavy) | 14% | 10.42 | 10.38 to 10.51 | 0.13x | 36 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 19.24 | 19.20 to 19.26 | 0.24x | 24 | 2.4e+00 |
| 8192 | ours fp16, fixed mask (heavy) | 15% | 10.70 | 10.60 to 10.72 | 0.13x | 36 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 330.96 | 329.41 to 332.20 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 75.33 | 74.61 to 75.35 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 496.49 | 496.32 to 496.74 | 1.50x | 51 | 1.2e-06 |
| 16384 | ours fp16, nothing skipped | 100% | 276.62 | 276.59 to 276.64 | 0.84x | 75 | 4.7e-04 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (light) | 72% | 194.76 | 193.67 to 195.42 | 0.59x | 9240 | 6.6e-01 |
| 16384 | ours, HADS mask (light) | 72% | 358.55 | 358.32 to 358.82 | 1.08x | 50 | 6.6e-01 |
| 16384 | ours fp16, HADS mask (light) | 72% | 198.43 | 198.41 to 198.45 | 0.60x | 74 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 357.64 | 357.59 to 358.06 | 1.08x | 50 | 6.2e-01 |
| 16384 | ours fp16, fixed mask (light) | 72% | 198.28 | 198.27 to 198.29 | 0.60x | 74 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (medium) | 52% | 193.96 | 193.62 to 194.65 | 0.59x | 9240 | 1.3e+00 |
| 16384 | ours, HADS mask (medium) | 52% | 262.80 | 260.80 to 263.29 | 0.79x | 50 | 1.3e+00 |
| 16384 | ours fp16, HADS mask (medium) | 52% | 143.84 | 143.83 to 143.85 | 0.43x | 74 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 258.85 | 258.29 to 259.38 | 0.78x | 50 | 9.6e-01 |
| 16384 | ours fp16, fixed mask (medium) | 52% | 143.46 | 143.45 to 143.47 | 0.43x | 74 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (heavy) | 13% | 192.58 | 191.88 to 193.17 | 0.58x | 9240 | 3.0e+00 |
| 16384 | ours, HADS mask (heavy) | 13% | 67.10 | 66.75 to 67.57 | 0.20x | 48 | 3.0e+00 |
| 16384 | ours fp16, HADS mask (heavy) | 13% | 35.94 | 35.85 to 36.28 | 0.11x | 72 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 66.49 | 65.91 to 66.86 | 0.20x | 48 | 2.6e+00 |
| 16384 | ours fp16, fixed mask (heavy) | 13% | 36.18 | 36.17 to 36.19 | 0.11x | 72 | 2.6e+00 |
