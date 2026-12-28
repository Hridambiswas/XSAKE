| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 1.82 | 1.82 to 1.82 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.46 | 0.46 to 0.46 | 0.25x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 12.10 | 9.52 to 12.29 | 6.65x | 3 | 5.7e-07 |
| 1024 | torch with HADS mask (light) | 92% | 1.34 | 1.33 to 1.39 | 0.74x | 63 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 8.91 | 8.85 to 8.95 | 4.90x | 3 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 9.27 | 9.24 to 9.28 | 5.10x | 3 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.45 | 1.33 to 1.51 | 0.80x | 63 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 7.22 | 7.15 to 7.26 | 3.97x | 3 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 7.51 | 7.49 to 7.51 | 4.13x | 3 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.47 | 1.31 to 1.48 | 0.81x | 63 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 3.79 | 3.75 to 3.94 | 2.08x | 3 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 3.40 | 3.38 to 3.42 | 1.87x | 3 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 3.37 | 3.36 to 3.37 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.33 | 1.32 to 1.34 | 0.40x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 36.75 | 36.73 to 36.77 | 10.92x | 6 | 7.6e-07 |
| 2048 | torch with HADS mask (light) | 83% | 6.44 | 6.36 to 6.62 | 1.91x | 246 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 31.19 | 31.14 to 31.22 | 9.27x | 6 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 30.82 | 30.79 to 31.25 | 9.16x | 6 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 6.46 | 6.43 to 6.59 | 1.92x | 246 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 23.64 | 23.57 to 23.68 | 7.02x | 6 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 24.23 | 23.94 to 24.26 | 7.20x | 6 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 6.35 | 6.29 to 6.60 | 1.89x | 246 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 9.29 | 9.25 to 9.37 | 2.76x | 6 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 9.04 | 9.01 to 9.07 | 2.69x | 6 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 18.62 | 18.58 to 18.81 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.37 | 4.32 to 4.38 | 0.23x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 147.56 | 147.20 to 147.59 | 7.92x | 12 | 1.0e-06 |
| 4096 | torch with HADS mask (light) | 77% | 26.38 | 25.99 to 26.57 | 1.42x | 972 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 114.52 | 114.35 to 114.74 | 6.15x | 12 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 114.76 | 114.65 to 115.03 | 6.16x | 12 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 26.96 | 26.69 to 27.17 | 1.45x | 972 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 86.64 | 86.39 to 87.08 | 4.65x | 12 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 87.75 | 87.70 to 88.06 | 4.71x | 12 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 27.07 | 26.82 to 27.34 | 1.45x | 972 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 27.50 | 27.44 to 27.69 | 1.48x | 12 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 28.55 | 28.51 to 28.76 | 1.53x | 12 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 80.27 | 79.80 to 80.81 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 18.64 | 18.62 to 18.67 | 0.23x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 608.68 | 600.88 to 610.24 | 7.58x | 25 | 1.4e-06 |
| 8192 | torch with HADS mask (light) | 73% | 110.34 | 109.81 to 110.76 | 1.37x | 3864 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 435.18 | 435.08 to 435.27 | 5.42x | 25 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 433.72 | 433.38 to 433.81 | 5.40x | 25 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 107.32 | 107.06 to 107.98 | 1.34x | 3864 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 318.11 | 317.81 to 319.25 | 3.96x | 24 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 322.68 | 319.90 to 322.95 | 4.02x | 24 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 109.03 | 108.71 to 109.27 | 1.36x | 3864 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 87.50 | 87.07 to 87.72 | 1.09x | 24 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 89.13 | 88.93 to 89.34 | 1.11x | 24 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 312.76 | 312.03 to 313.71 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 70.81 | 70.69 to 70.87 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 2395.29 | 2394.16 to 2399.26 | 7.66x | 51 | 2.0e-06 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | ours, HADS mask (light) | 72% | 1726.15 | 1724.22 to 1727.18 | 5.52x | 50 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 1722.27 | 1720.54 to 1723.76 | 5.51x | 50 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | ours, HADS mask (medium) | 52% | 1247.84 | 1247.19 to 1248.89 | 3.99x | 50 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 1245.03 | 1243.32 to 1245.81 | 3.98x | 50 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | ours, HADS mask (heavy) | 13% | 307.52 | 307.24 to 307.69 | 0.98x | 48 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 308.97 | 308.70 to 309.28 | 0.99x | 48 | 2.6e+00 |
