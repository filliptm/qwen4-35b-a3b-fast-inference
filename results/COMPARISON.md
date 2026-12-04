## Speed Benchmark Comparison

| Metric | before_baseline | after_mtp_gpu_ple | after_dflash2_gpu_ple | fp8_dflash2_tuned_fp8kv | fp8_mtp_throughput_fp8kv | vllm_fp8_mtp | nvfp4_mtp_gpu_ple | nvfp4_dflash2_gpu_ple | Before -> Best |
|---|---|---|---|---|---|---|---|---|---|
| 1-Stream Decode (tok/s) | 91.91 | 211.18 | 240.51 | 199.62 | 218.72 | 188.36 | 227.37 | 305.78 | +232.7% (3.33x) |
| 1-Stream TPOT (ms) | 10.88 | 4.74 | 4.16 | 5.01 | 4.57 | 5.31 | 4.4 | 3.27 | -69.9% (3.33x faster) |
| Short Prompt TTFT (ms) | 49.69 | 54.53 | 52.62 | 55.4 | 53.83 | 40.28 | 53.38 | 49.62 | -0.1% (1.00x faster) |
| 8K Prefill (tok/s) | 4540.9 | 13691.5 | 11245.1 | 17616.1 | 10858.1 | 20731.3 | 12833.7 | 10452.6 | +130.2% (2.30x) |
| 8K Context TTFT (ms) | 2770.39 | 918.82 | 1118.71 | 714.12 | 1158.58 | 606.81 | 980.23 | 1203.52 | -56.6% (2.30x faster) |
| 8K Context Decode (tok/s) | 88.73 | 180.06 | 165.03 | 141.76 | 193.74 | 164.78 | 208.57 | 191.79 | +116.2% (2.16x) |
| 4K Prefix Cache Warm TTFT (ms) | 993.81 | 359.03 | 347.13 | 351.03 | 358.58 | 121.54 | 401.37 | 386.81 | -61.1% (2.57x faster) |
| 4x Concurrent Aggregate (tok/s) | 230.52 | 440.37 | 485.86 | 426.25 | 486.94 | 453.48 | 487.99 | 550.34 | +138.7% (2.39x) |
| 8x Concurrent Aggregate (tok/s) | 412.18 | 860.97 | 835.17 | 764.95 | 896.17 | 733.84 | 961.64 | 893.69 | +116.8% (2.17x) |
| Peak VRAM (MiB) | 97052.0 | 92994.0 | 94240.0 | 96675.0 | 94257.0 | 82379.0 | 94060.0 | 95097.0 | -2.0% (1.02x faster) |
| Host RAM Used (GB) | 78.56 | 60.43 | 62.12 | 80.21 | 81.57 | 81.64 | 78.32 | 78.31 | -0.3% (1.00x faster) |

## Quality & Capability Eval Comparison (temp=0, seed=42)

| Category | fp8_dflash2_tuned_fp8kv | fp8_mtp_throughput_fp8kv | vllm_fp8_mtp | nvfp4_dflash2_gpu_ple |
|---|---|---|---|---|
| math | 3/3 | 3/3 | 3/3 | 3/3 |
| coding | 4/4 | 4/4 | 3/4 | 4/4 |
| reasoning | 3/3 | 3/3 | 3/3 | 3/3 |
| instruction_following | 3/3 | 3/3 | 3/3 | 3/3 |
| long_context | 2/2 | 2/2 | 2/2 | 2/2 |
| tool_calling | 2/2 | 2/2 | 2/2 | 2/2 |
| **Total** | **17/17 (100.0%)** | **17/17 (100.0%)** | **16/17 (94.1%)** | **17/17 (100.0%)** |
