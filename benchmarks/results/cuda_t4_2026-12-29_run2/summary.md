| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 | Extra memory, MB | Difference from dense |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1024 | torch dense fp32 | 100% | 2.01 | 2.01 to 2.01 | 1.00x | 3 | 0.0e+00 |
| 1024 | torch dense fp16 | 100% | 0.46 | 0.46 to 0.46 | 0.23x | 4 | 4.7e-04 |
| 1024 | ours, nothing skipped | 100% | 9.05 | 4.46 to 9.06 | 4.51x | 3 | 3.9e-07 |
| 1024 | torch with HADS mask (light) | 92% | 1.32 | 1.31 to 1.50 | 0.66x | 63 | 3.1e-01 |
| 1024 | ours, HADS mask (light) | 92% | 4.16 | 4.10 to 4.32 | 2.07x | 3 | 3.1e-01 |
| 1024 | ours, fixed mask (light) | 98% | 4.24 | 4.23 to 4.26 | 2.11x | 3 | 1.6e-01 |
| 1024 | torch with HADS mask (medium) | 73% | 1.43 | 1.32 to 1.43 | 0.71x | 63 | 7.5e-01 |
| 1024 | ours, HADS mask (medium) | 73% | 3.54 | 3.43 to 4.43 | 1.76x | 3 | 7.5e-01 |
| 1024 | ours, fixed mask (medium) | 79% | 3.46 | 3.44 to 3.47 | 1.72x | 3 | 5.2e-01 |
| 1024 | torch with HADS mask (heavy) | 38% | 1.43 | 1.34 to 1.46 | 0.71x | 63 | 1.3e+00 |
| 1024 | ours, HADS mask (heavy) | 38% | 2.00 | 1.92 to 2.10 | 1.00x | 3 | 1.3e+00 |
| 1024 | ours, fixed mask (heavy) | 35% | 1.62 | 1.60 to 1.62 | 0.80x | 3 | 1.4e+00 |
| 2048 | torch dense fp32 | 100% | 4.72 | 4.66 to 4.88 | 1.00x | 6 | 0.0e+00 |
| 2048 | torch dense fp16 | 100% | 1.06 | 1.06 to 1.06 | 0.22x | 9 | 4.7e-04 |
| 2048 | ours, nothing skipped | 100% | 17.03 | 17.01 to 17.11 | 3.61x | 6 | 5.0e-07 |
| 2048 | torch with HADS mask (light) | 83% | 6.41 | 6.38 to 6.57 | 1.36x | 246 | 4.7e-01 |
| 2048 | ours, HADS mask (light) | 83% | 14.25 | 14.21 to 14.34 | 3.02x | 6 | 4.7e-01 |
| 2048 | ours, fixed mask (light) | 84% | 14.20 | 14.19 to 14.21 | 3.01x | 6 | 4.4e-01 |
| 2048 | torch with HADS mask (medium) | 63% | 6.42 | 6.31 to 6.84 | 1.36x | 246 | 9.5e-01 |
| 2048 | ours, HADS mask (medium) | 63% | 11.07 | 11.00 to 11.16 | 2.34x | 6 | 9.5e-01 |
| 2048 | ours, fixed mask (medium) | 65% | 11.03 | 11.02 to 11.04 | 2.34x | 6 | 7.3e-01 |
| 2048 | torch with HADS mask (heavy) | 25% | 6.32 | 6.24 to 6.50 | 1.34x | 246 | 1.8e+00 |
| 2048 | ours, HADS mask (heavy) | 25% | 4.42 | 4.36 to 4.57 | 0.94x | 6 | 1.8e+00 |
| 2048 | ours, fixed mask (heavy) | 24% | 4.21 | 4.19 to 4.21 | 0.89x | 6 | 1.7e+00 |
| 4096 | torch dense fp32 | 100% | 18.36 | 18.31 to 18.51 | 1.00x | 12 | 0.0e+00 |
| 4096 | torch dense fp16 | 100% | 4.31 | 4.26 to 4.35 | 0.23x | 18 | 4.7e-04 |
| 4096 | ours, nothing skipped | 100% | 68.19 | 67.99 to 68.66 | 3.71x | 12 | 6.5e-07 |
| 4096 | torch with HADS mask (light) | 77% | 25.48 | 25.24 to 25.51 | 1.39x | 972 | 5.8e-01 |
| 4096 | ours, HADS mask (light) | 77% | 52.07 | 51.95 to 52.26 | 2.84x | 12 | 5.8e-01 |
| 4096 | ours, fixed mask (light) | 76% | 51.70 | 51.67 to 51.73 | 2.82x | 12 | 5.5e-01 |
| 4096 | torch with HADS mask (medium) | 57% | 25.33 | 25.12 to 25.47 | 1.38x | 972 | 1.1e+00 |
| 4096 | ours, HADS mask (medium) | 57% | 38.49 | 38.47 to 38.57 | 2.10x | 12 | 1.1e+00 |
| 4096 | ours, fixed mask (medium) | 58% | 39.36 | 39.17 to 39.50 | 2.14x | 12 | 8.5e-01 |
| 4096 | torch with HADS mask (heavy) | 18% | 25.35 | 24.98 to 25.43 | 1.38x | 972 | 2.3e+00 |
| 4096 | ours, HADS mask (heavy) | 18% | 12.25 | 12.16 to 12.35 | 0.67x | 12 | 2.3e+00 |
| 4096 | ours, fixed mask (heavy) | 19% | 12.73 | 12.64 to 12.78 | 0.69x | 12 | 2.1e+00 |
| 8192 | torch dense fp32 | 100% | 73.55 | 73.34 to 74.30 | 1.00x | 24 | 0.0e+00 |
| 8192 | torch dense fp16 | 100% | 16.98 | 16.95 to 17.21 | 0.23x | 36 | 4.8e-04 |
| 8192 | ours, nothing skipped | 100% | 270.10 | 269.19 to 272.27 | 3.67x | 25 | 8.7e-07 |
| 8192 | torch with HADS mask (light) | 73% | 105.51 | 104.67 to 105.98 | 1.43x | 3864 | 6.4e-01 |
| 8192 | ours, HADS mask (light) | 73% | 197.26 | 197.07 to 197.95 | 2.68x | 25 | 6.4e-01 |
| 8192 | ours, fixed mask (light) | 73% | 197.37 | 196.97 to 197.69 | 2.68x | 25 | 6.1e-01 |
| 8192 | torch with HADS mask (medium) | 53% | 103.91 | 103.69 to 104.34 | 1.41x | 3864 | 1.3e+00 |
| 8192 | ours, HADS mask (medium) | 53% | 143.94 | 143.33 to 144.12 | 1.96x | 24 | 1.3e+00 |
| 8192 | ours, fixed mask (medium) | 54% | 143.97 | 143.67 to 144.29 | 1.96x | 24 | 9.3e-01 |
| 8192 | torch with HADS mask (heavy) | 14% | 101.48 | 101.33 to 101.66 | 1.38x | 3864 | 2.7e+00 |
| 8192 | ours, HADS mask (heavy) | 14% | 38.92 | 38.90 to 38.98 | 0.53x | 24 | 2.7e+00 |
| 8192 | ours, fixed mask (heavy) | 15% | 39.98 | 39.74 to 40.30 | 0.54x | 24 | 2.4e+00 |
| 16384 | torch dense fp32 | 100% | 291.72 | 290.94 to 293.05 | 1.00x | 48 | 0.0e+00 |
| 16384 | torch dense fp16 | 100% | 65.78 | 65.77 to 65.82 | 0.23x | 72 | 4.7e-04 |
| 16384 | ours, nothing skipped | 100% | 1063.00 | 1061.66 to 1063.48 | 3.64x | 51 | 1.2e-06 |
| 16384 | torch with HADS mask (light) | 72% | out of memory | | | | |
| 16384 | ours, HADS mask (light) | 72% | 759.62 | 758.85 to 760.05 | 2.60x | 50 | 6.6e-01 |
| 16384 | ours, fixed mask (light) | 72% | 760.17 | 759.82 to 760.40 | 2.61x | 50 | 6.2e-01 |
| 16384 | torch with HADS mask (medium) | 52% | out of memory | | | | |
| 16384 | ours, HADS mask (medium) | 52% | 550.73 | 550.43 to 552.81 | 1.89x | 50 | 1.3e+00 |
| 16384 | ours, fixed mask (medium) | 52% | 548.54 | 548.34 to 548.73 | 1.88x | 50 | 9.6e-01 |
| 16384 | torch with HADS mask (heavy) | 13% | out of memory | | | | |
| 16384 | ours, HADS mask (heavy) | 13% | 138.04 | 137.95 to 138.12 | 0.47x | 48 | 3.0e+00 |
| 16384 | ours, fixed mask (heavy) | 13% | 137.24 | 137.01 to 137.41 | 0.47x | 48 | 2.6e+00 |
