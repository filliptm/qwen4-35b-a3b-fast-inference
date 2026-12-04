## Speed Benchmark Comparison

| Metric | before_baseline | after_mtp_gpu_ple | after_dflash2_gpu_ple | Before -> Best |
|---|---|---|---|---|
| 1-Stream Decode (tok/s) | 91.91 | 211.18 | 240.51 | +161.7% (2.62x) |
| 1-Stream TPOT (ms) | 10.88 | 4.74 | 4.16 | -61.8% (2.62x faster) |
| Short Prompt TTFT (ms) | 49.69 | 54.53 | 52.62 | +5.9% (0.94x faster) |
| 8K Prefill (tok/s) | 4540.9 | 13691.5 | 11245.1 | +147.6% (2.48x) |
| 8K Context TTFT (ms) | 2770.39 | 918.82 | 1118.71 | -59.6% (2.48x faster) |
| 8K Context Decode (tok/s) | 88.73 | 180.06 | 165.03 | +86.0% (1.86x) |
| 4K Prefix Cache Warm TTFT (ms) | 993.81 | 359.03 | 347.13 | -65.1% (2.86x faster) |
| 4x Concurrent Aggregate (tok/s) | 230.52 | 440.37 | 485.86 | +110.8% (2.11x) |
| 8x Concurrent Aggregate (tok/s) | 412.18 | 860.97 | 835.17 | +102.6% (2.03x) |
| Peak VRAM (MiB) | 97052.0 | 92994.0 | 94240.0 | -2.9% (1.03x faster) |
| Host RAM Used (GB) | 78.56 | 60.43 | 62.12 | -20.9% (1.26x faster) |

## Quality & Capability Eval Comparison (temp=0, seed=42)

| Category | before_baseline | after_mtp_gpu_ple | after_dflash2_gpu_ple |
|---|---|---|---|
| math | 3/3 | 3/3 | 3/3 |
| coding | 3/3 | 2/3 | 2/3 |
| reasoning | 3/3 | 3/3 | 3/3 |
| instruction_following | 3/3 | 3/3 | 3/3 |
| long_context | 1/1 | 1/1 | 1/1 |
| tool_calling | 2/2 | 2/2 | 2/2 |
| **Total** | **15/15 (100.0%)** | **14/15 (93.3%)** | **14/15 (93.3%)** |
