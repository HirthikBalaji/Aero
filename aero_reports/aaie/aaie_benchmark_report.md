# AAIE & Layer-Streaming Reproducible Benchmark Report

- **Host:** `windows` / `amd64` | `16C / 22T` | RAM Free: `1765 MB`
- **Accelerator:** `Intel(R) Arc(TM) Graphics` (`xpu`, unified=`True`)
- **Storage:** Free `18099 MB` | Read `196.7 MB/s` | Write `149.9 MB/s` (measured=`True`)
- **Upstream `airllm` installed:** `False`

| Model Config | Weight (MB) | Mode | Prefetch | Cache | Latency (ms) | Tok/s | Peak RAM (MB) | Disk I/O (MB/s) | Overlap % |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `Compact-4L-H384` | 27.04 | `conventional_cpu` | `none` | `resident` | 32.88 | 2433.3 | 489.8 | 0.0 | 0.0% |
| `Compact-4L-H384` | 27.04 | `conventional_xpu` | `none` | `resident` | 944.11 | 84.7 | 855.8 | 0.0 | 0.0% |
| `Compact-4L-H384` | 27.04 | `layer_stream_no_prefetch` | `none` | `cold` | 151.48 | 528.1 | 871.5 | 315.4 | 0.0% |
| `Compact-4L-H384` | 27.04 | `layer_stream_sequential` | `sequential` | `warm` | 64.39 | 1242.4 | 898.7 | 1087.3 | 75.5% |
| `Compact-4L-H384` | 27.04 | `layer_stream_adaptive` | `adaptive` | `warm` | 63.02 | 1269.5 | 898.9 | 985.0 | 79.7% |
| `Medium-8L-H512` | 96.09 | `conventional_cpu` | `none` | `resident` | 53.38 | 2847.8 | 961.6 | 0.0 | 0.0% |
| `Medium-8L-H512` | 96.09 | `conventional_xpu` | `none` | `resident` | 500.79 | 303.5 | 938.3 | 0.0 | 0.0% |
| `Medium-8L-H512` | 96.09 | `layer_stream_no_prefetch` | `none` | `cold` | 291.54 | 521.4 | 1029.8 | 732.8 | 0.0% |
| `Medium-8L-H512` | 96.09 | `layer_stream_sequential` | `sequential` | `warm` | 228.86 | 664.1 | 1110.6 | 831.9 | 64.3% |
| `Medium-8L-H512` | 96.09 | `layer_stream_adaptive` | `adaptive` | `warm` | 182.39 | 833.4 | 1110.6 | 1533.3 | 89.5% |
| `Wide-12L-H768` | 324.18 | `conventional_cpu` | `none` | `resident` | 129.28 | 2165.9 | 1340.9 | 0.0 | 0.0% |
| `Wide-12L-H768` | 324.18 | `conventional_xpu` | `none` | `resident` | 1079.82 | 259.3 | 1349.3 | 0.0 | 0.0% |
| `Wide-12L-H768` | 324.18 | `layer_stream_no_prefetch` | `none` | `cold` | 867.24 | 322.9 | 1635.4 | 1190.2 | 0.0% |
| `Wide-12L-H768` | 324.18 | `layer_stream_sequential` | `sequential` | `warm` | 643.87 | 434.9 | 1897.5 | 1192.0 | 91.8% |
| `Wide-12L-H768` | 324.18 | `layer_stream_adaptive` | `adaptive` | `warm` | 632.50 | 442.7 | 1897.5 | 1185.8 | 91.9% |
