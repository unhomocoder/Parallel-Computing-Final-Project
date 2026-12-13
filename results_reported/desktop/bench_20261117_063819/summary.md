# Benchmark summary

Median of the repeats. Render time excludes scene construction and, for the OpenMP
builds, writing the image file (the serial timer includes writing, which the upstream
code interleaves with rendering).

- Serial reference, median render seconds: 20.334
- OpenMP version at 1 thread, median render seconds: 20.995

## OpenMP version, thread sweep (schedule dynamic,1)

| Threads | Median render seconds | Fastest | Slowest | Speedup over serial reference | Speedup over OpenMP at 1 thread | Parallel efficiency | Load imbalance (max / mean thread busy time) |
|---|---|---|---|---|---|---|---|
| 1 | 20.995 | 20.993 | 21.036 | 0.97 | 1.00 | 100.0% | 1.000 |
| 2 | 10.962 | 10.770 | 11.112 | 1.85 | 1.92 | 95.8% | 1.000 |
| 4 | 5.753 | 5.719 | 5.900 | 3.53 | 3.65 | 91.2% | 1.002 |
| 8 | 3.177 | 3.014 | 3.217 | 6.40 | 6.61 | 82.6% | 1.005 |
| 12 | 2.300 | 2.286 | 2.332 | 8.84 | 9.13 | 76.1% | 1.010 |
| 16 | 1.938 | 1.910 | 1.964 | 10.49 | 10.84 | 67.7% | 1.019 |
| 20 | 1.687 | 1.685 | 1.703 | 12.05 | 12.45 | 62.2% | 1.018 |
| 24 | 1.642 | 1.636 | 1.658 | 12.38 | 12.79 | 53.3% | 1.021 |
| 28 | 1.641 | 1.640 | 1.656 | 12.39 | 12.79 | 45.7% | 1.020 |
| 32 | 1.662 | 1.653 | 1.669 | 12.23 | 12.63 | 39.5% | 1.019 |

## OpenMP version, schedules at 32 threads

| Schedule | Median render seconds | Speedup over OpenMP at 1 thread | Load imbalance (max / mean) |
|---|---|---|---|
| dynamic,1 | 1.662 | 12.63 | 1.019 |
| dynamic,4 | 1.716 | 12.23 | 1.071 |
| guided | 1.662 | 12.63 | 1.019 |
| static | 1.830 | 11.47 | 1.275 |
| static,1 | 1.673 | 12.55 | 1.027 |

## Comparison variants (schedule dynamic,1)

| Build | Threads | Median render seconds | Speedup over serial reference |
|---|---|---|---|
| openmp | 1 | 20.995 | 0.97 |
| openmp | 32 | 1.662 | 12.23 |
| openmp_naive | 1 | 21.689 | 0.94 |
| openmp_naive | 32 | 16.490 | 1.23 |
| openmp_sharedptr | 32 | 1.760 | 11.55 |
