| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 2.36 | 1.97 to 2.36 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.45 | 0.45 to 0.45 | 0.19x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 3.38 | 2.41 to 3.39 | 1.44x | 3 | 3.9e-07 |
| 1024 | ours fp16, nothing skipped | 100% | 0.72 | 0.72 to 0.73 | 0.31x | 5 | 4.7e-04 |
| 1024 | torch with HADS mask (light) | 92% | 1.86 | 1.86 to 1.86 | 0.79x | 63 | 3.1e-01 |
| 1024 | torch fp16 with HADS mask (light) | 92% | 0.80 | 0.79 to 0.80 | 0.34x | 38 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 2.21 | 2.21 to 2.22 | 0.94x | 3 | 3.1e-01 |
| 1024 | ours fp16, HADS mask (light) | 92% | 0.51 | 0.51 to 0.52 | 0.22x | 5 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 1.70 | 1.69 to 1.76 | 0.72x | 3 | 1.6e-01 |
| 1024 | ours fp16, fixed mask (light) | 98% | 0.55 | 0.54 to 0.55 | 0.23x | 5 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.48 | 1.39 to 1.51 | 0.63x | 63 | 7.5e-01 |
| 1024 | torch fp16 with HADS mask (medium) | 73% | 0.71 | 0.71 to 0.72 | 0.30x | 38 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 1.45 | 1.44 to 1.49 | 0.61x | 3 | 7.5e-01 |
| 1024 | ours fp16, HADS mask (medium) | 73% | 0.44 | 0.43 to 0.45 | 0.19x | 5 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 1.44 | 1.43 to 1.44 | 0.61x | 3 | 5.2e-01 |
| 1024 | ours fp16, fixed mask (medium) | 79% | 0.45 | 0.45 to 0.46 | 0.19x | 5 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.46 | 1.45 to 1.57 | 0.62x | 63 | 1.3e+00 |
| 1024 | torch fp16 with HADS mask (heavy) | 38% | 0.70 | 0.70 to 0.71 | 0.30x | 38 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 0.82 | 0.81 to 0.86 | 0.35x | 3 | 1.3e+00 |
| 1024 | ours fp16, HADS mask (heavy) | 38% | 0.26 | 0.26 to 0.27 | 0.11x | 5 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 0.70 | 0.70 to 0.71 | 0.30x | 3 | 1.4e+00 |
| 1024 | ours fp16, fixed mask (heavy) | 35% | 0.23 | 0.23 to 0.24 | 0.10x | 5 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 4.66 | 4.63 to 4.70 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.08 | 1.05 to 1.09 | 0.23x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 7.19 | 7.15 to 7.26 | 1.54x | 6 | 5.0e-07 |
| 2048 | ours fp16, nothing skipped | 100% | 2.04 | 2.03 to 2.05 | 0.44x | 9 | 4.7e-04 |
| 2048 | torch with HADS mask (light) | 83% | 6.44 | 6.35 to 6.46 | 1.38x | 246 | 4.7e-01 |
| 2048 | torch fp16 with HADS mask (light) | 83% | 2.70 | 2.70 to 2.71 | 0.58x | 147 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 6.03 | 6.01 to 6.06 | 1.30x | 6 | 4.7e-01 |
| 2048 | ours fp16, HADS mask (light) | 83% | 1.73 | 1.71 to 1.75 | 0.37x | 9 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 6.07 | 6.02 to 6.09 | 1.30x | 6 | 4.4e-01 |
| 2048 | ours fp16, fixed mask (light) | 84% | 1.71 | 1.71 to 1.73 | 0.37x | 9 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 6.35 | 6.31 to 6.47 | 1.36x | 246 | 9.5e-01 |
| 2048 | torch fp16 with HADS mask (medium) | 63% | 2.67 | 2.64 to 2.70 | 0.57x | 147 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 4.69 | 4.64 to 4.73 | 1.01x | 6 | 9.5e-01 |
| 2048 | ours fp16, HADS mask (medium) | 63% | 1.35 | 1.33 to 1.35 | 0.29x | 9 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 4.73 | 4.71 to 4.74 | 1.02x | 6 | 7.3e-01 |
| 2048 | ours fp16, fixed mask (medium) | 65% | 1.37 | 1.36 to 1.38 | 0.29x | 9 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 6.23 | 6.22 to 6.38 | 1.34x | 246 | 1.8e+00 |
| 2048 | torch fp16 with HADS mask (heavy) | 25% | 2.61 | 2.59 to 2.64 | 0.56x | 147 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 1.94 | 1.91 to 2.01 | 0.42x | 6 | 1.8e+00 |
| 2048 | ours fp16, HADS mask (heavy) | 25% | 0.58 | 0.57 to 0.59 | 0.12x | 9 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 1.79 | 1.74 to 1.85 | 0.38x | 6 | 1.7e+00 |
| 2048 | ours fp16, fixed mask (heavy) | 24% | 0.59 | 0.59 to 0.59 | 0.13x | 9 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 18.19 | 18.14 to 18.40 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.29 | 4.29 to 4.31 | 0.24x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 28.69 | 28.63 to 28.94 | 1.58x | 12 | 6.5e-07 |
| 4096 | ours fp16, nothing skipped | 100% | 7.85 | 7.83 to 7.91 | 0.43x | 18 | 4.7e-04 |
| 4096 | torch with HADS mask (light) | 77% | 25.38 | 25.08 to 25.47 | 1.40x | 972 | 5.8e-01 |
| 4096 | torch fp16 with HADS mask (light) | 77% | 10.45 | 10.42 to 10.59 | 0.57x | 582 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 22.01 | 21.83 to 22.07 | 1.21x | 12 | 5.8e-01 |
| 4096 | ours fp16, HADS mask (light) | 77% | 6.09 | 6.04 to 6.11 | 0.33x | 18 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 21.92 | 21.72 to 22.09 | 1.20x | 12 | 5.5e-01 |
| 4096 | ours fp16, fixed mask (light) | 76% | 6.01 | 6.00 to 6.06 | 0.33x | 18 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 25.21 | 24.98 to 25.39 | 1.39x | 972 | 1.1e+00 |
| 4096 | torch fp16 with HADS mask (medium) | 57% | 10.66 | 10.52 to 10.81 | 0.59x | 582 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 16.38 | 16.27 to 16.49 | 0.90x | 12 | 1.1e+00 |
| 4096 | ours fp16, HADS mask (medium) | 57% | 4.56 | 4.54 to 4.58 | 0.25x | 18 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 16.59 | 16.56 to 16.74 | 0.91x | 12 | 8.5e-01 |
| 4096 | ours fp16, fixed mask (medium) | 58% | 4.60 | 4.58 to 4.61 | 0.25x | 18 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 25.01 | 24.62 to 25.15 | 1.37x | 972 | 2.3e+00 |
| 4096 | torch fp16 with HADS mask (heavy) | 18% | 10.52 | 10.41 to 10.65 | 0.58x | 582 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 5.30 | 5.25 to 5.34 | 0.29x | 12 | 2.3e+00 |
| 4096 | ours fp16, HADS mask (heavy) | 18% | 1.55 | 1.54 to 1.56 | 0.09x | 18 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 5.51 | 5.47 to 5.53 | 0.30x | 12 | 2.1e+00 |
| 4096 | ours fp16, fixed mask (heavy) | 19% | 1.62 | 1.60 to 1.64 | 0.09x | 18 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 72.32 | 72.13 to 72.52 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 16.69 | 16.67 to 16.70 | 0.23x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 114.59 | 114.31 to 114.79 | 1.58x | 25 | 8.7e-07 |
| 8192 | ours fp16, nothing skipped | 100% | 30.92 | 30.88 to 31.19 | 0.43x | 37 | 4.8e-04 |
| 8192 | torch with HADS mask (light) | 73% | 107.02 | 106.81 to 107.30 | 1.48x | 3864 | 6.4e-01 |
| 8192 | torch fp16 with HADS mask (light) | 73% | 43.76 | 43.34 to 43.87 | 0.61x | 2316 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 83.25 | 83.23 to 83.76 | 1.15x | 25 | 6.4e-01 |
| 8192 | ours fp16, HADS mask (light) | 73% | 22.84 | 22.80 to 23.06 | 0.32x | 37 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 82.99 | 82.96 to 83.50 | 1.15x | 25 | 6.1e-01 |
| 8192 | ours fp16, fixed mask (light) | 73% | 22.79 | 22.76 to 23.01 | 0.32x | 37 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 106.04 | 105.51 to 106.65 | 1.47x | 3864 | 1.3e+00 |
| 8192 | torch fp16 with HADS mask (medium) | 53% | 43.08 | 42.86 to 43.28 | 0.60x | 2316 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 60.65 | 60.60 to 60.72 | 0.84x | 24 | 1.3e+00 |
| 8192 | ours fp16, HADS mask (medium) | 53% | 16.56 | 16.55 to 16.59 | 0.23x | 36 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 61.00 | 60.85 to 61.08 | 0.84x | 24 | 9.3e-01 |
| 8192 | ours fp16, fixed mask (medium) | 54% | 16.62 | 16.60 to 16.63 | 0.23x | 36 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 103.59 | 102.93 to 104.20 | 1.43x | 3864 | 2.7e+00 |
| 8192 | torch fp16 with HADS mask (heavy) | 14% | 42.58 | 42.32 to 42.76 | 0.59x | 2316 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 16.86 | 16.79 to 17.10 | 0.23x | 24 | 2.7e+00 |
| 8192 | ours fp16, HADS mask (heavy) | 14% | 4.70 | 4.68 to 4.72 | 0.06x | 36 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 17.33 | 17.12 to 17.36 | 0.24x | 24 | 2.4e+00 |
| 8192 | ours fp16, fixed mask (heavy) | 15% | 4.78 | 4.75 to 4.82 | 0.07x | 36 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 295.95 | 295.11 to 296.42 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 66.90 | 66.76 to 67.48 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 450.62 | 450.17 to 451.40 | 1.52x | 51 | 1.2e-06 |
| 16384 | ours fp16, nothing skipped | 100% | 121.05 | 121.03 to 121.08 | 0.41x | 75 | 4.7e-04 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (light) | 72% | 176.90 | 176.62 to 177.22 | 0.60x | 9240 | 6.6e-01 |
| 16384 | ours, HADS mask (light) | 72% | 322.55 | 322.38 to 322.85 | 1.09x | 50 | 6.6e-01 |
| 16384 | ours fp16, HADS mask (light) | 72% | 87.26 | 87.24 to 87.28 | 0.29x | 74 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 322.82 | 322.78 to 323.03 | 1.09x | 50 | 6.2e-01 |
| 16384 | ours fp16, fixed mask (light) | 72% | 87.12 | 87.12 to 87.14 | 0.29x | 74 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (medium) | 52% | 177.18 | 176.74 to 177.60 | 0.60x | 9240 | 1.3e+00 |
| 16384 | ours, HADS mask (medium) | 52% | 237.75 | 237.45 to 238.80 | 0.80x | 50 | 1.3e+00 |
| 16384 | ours fp16, HADS mask (medium) | 52% | 63.29 | 63.27 to 63.33 | 0.21x | 74 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 235.29 | 234.47 to 235.43 | 0.80x | 50 | 9.6e-01 |
| 16384 | ours fp16, fixed mask (medium) | 52% | 63.72 | 63.58 to 64.21 | 0.22x | 74 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | torch fp16 with HADS mask (heavy) | 13% | 176.21 | 175.66 to 176.89 | 0.60x | 9240 | 3.0e+00 |
| 16384 | ours, HADS mask (heavy) | 13% | 60.51 | 60.45 to 60.65 | 0.20x | 48 | 3.0e+00 |
| 16384 | ours fp16, HADS mask (heavy) | 13% | 16.06 | 16.05 to 16.08 | 0.05x | 72 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 58.39 | 58.34 to 60.07 | 0.20x | 48 | 2.6e+00 |
| 16384 | ours fp16, fixed mask (heavy) | 13% | 16.32 | 16.29 to 16.48 | 0.06x | 72 | 2.6e+00 |
