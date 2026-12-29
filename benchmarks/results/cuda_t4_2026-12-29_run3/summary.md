| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 1.74 | 1.72 to 1.75 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.40 | 0.39 to 0.40 | 0.23x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 2.97 | 2.96 to 2.97 | 1.70x | 3 | 3.9e-07 |
| 1024 | torch with HADS mask (light) | 92% | 1.59 | 1.59 to 1.60 | 0.91x | 63 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 1.85 | 1.85 to 1.92 | 1.06x | 3 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 1.94 | 1.94 to 1.95 | 1.11x | 3 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.56 | 1.55 to 1.57 | 0.89x | 63 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 1.53 | 1.52 to 1.59 | 0.88x | 3 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 1.53 | 1.53 to 1.54 | 0.88x | 3 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.53 | 1.44 to 1.54 | 0.88x | 63 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 0.88 | 0.88 to 0.89 | 0.51x | 3 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 0.76 | 0.75 to 0.78 | 0.44x | 3 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 4.86 | 4.84 to 4.93 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.12 | 1.10 to 1.13 | 0.23x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 7.55 | 7.53 to 7.64 | 1.55x | 6 | 5.0e-07 |
| 2048 | torch with HADS mask (light) | 83% | 6.66 | 6.64 to 6.82 | 1.37x | 246 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 6.39 | 6.33 to 6.41 | 1.32x | 6 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 6.33 | 6.30 to 6.38 | 1.30x | 6 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 6.64 | 6.61 to 6.75 | 1.37x | 246 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 4.91 | 4.88 to 4.95 | 1.01x | 6 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 4.96 | 4.92 to 4.97 | 1.02x | 6 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 6.54 | 6.44 to 6.56 | 1.35x | 246 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 1.98 | 1.97 to 2.02 | 0.41x | 6 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 1.92 | 1.90 to 1.93 | 0.39x | 6 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 19.16 | 19.10 to 19.38 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.58 | 4.47 to 4.59 | 0.24x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 30.07 | 29.98 to 30.15 | 1.57x | 12 | 6.5e-07 |
| 4096 | torch with HADS mask (light) | 77% | 26.41 | 26.15 to 26.54 | 1.38x | 972 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 23.08 | 22.91 to 23.13 | 1.20x | 12 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 22.93 | 22.71 to 22.97 | 1.20x | 12 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 26.37 | 25.84 to 26.43 | 1.38x | 972 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 17.17 | 17.12 to 17.19 | 0.90x | 12 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 17.35 | 17.17 to 17.38 | 0.91x | 12 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 25.73 | 25.55 to 25.79 | 1.34x | 972 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 5.53 | 5.50 to 5.59 | 0.29x | 12 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 5.73 | 5.67 to 5.74 | 0.30x | 12 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 75.57 | 75.43 to 75.63 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 17.61 | 17.59 to 17.80 | 0.23x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 119.09 | 118.64 to 119.14 | 1.58x | 25 | 8.7e-07 |
| 8192 | torch with HADS mask (light) | 73% | 110.46 | 110.01 to 111.01 | 1.46x | 3864 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 86.93 | 86.66 to 87.40 | 1.15x | 25 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 86.55 | 86.26 to 86.81 | 1.15x | 25 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 109.37 | 108.34 to 109.88 | 1.45x | 3864 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 63.10 | 63.02 to 63.28 | 0.84x | 24 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 63.12 | 63.09 to 63.14 | 0.84x | 24 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 105.58 | 105.20 to 106.27 | 1.40x | 3864 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 17.48 | 17.43 to 17.68 | 0.23x | 24 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 17.77 | 17.73 to 17.95 | 0.24x | 24 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 304.73 | 304.44 to 305.93 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 69.74 | 69.51 to 69.88 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 468.55 | 468.15 to 468.62 | 1.54x | 51 | 1.2e-06 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | ours, HADS mask (light) | 72% | 335.59 | 335.38 to 335.91 | 1.10x | 50 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 335.17 | 334.97 to 335.41 | 1.10x | 50 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | ours, HADS mask (medium) | 52% | 247.04 | 246.31 to 247.90 | 0.81x | 50 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 243.96 | 242.97 to 244.44 | 0.80x | 50 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | ours, HADS mask (heavy) | 13% | 62.75 | 62.53 to 63.07 | 0.21x | 48 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 61.22 | 61.21 to 61.24 | 0.20x | 48 | 2.6e+00 |
