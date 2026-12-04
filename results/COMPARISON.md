## Speed Benchmark Comparison

| Metric | before_baseline | after_dflash2_gpu_ple | fp8_mtp_throughput_fp8kv | nvfp4_dflash2_gpu_ple | r3_07_vllm_nvfp4_mtp | r3_08_cutlass_dflash_d4 | r3_01_moe_fi_cutlass | r3_10_cutlass_dflash_d12 | Before -> Best |
|---|---|---|---|---|---|---|---|---|---|
| 1-Stream Decode (tok/s) | 91.91 | 240.51 | 218.72 | 305.78 | 203.39 | 267.41 | 334.74 | 343.21 | +273.4% (3.73x) |
| 1-Stream TPOT (ms) | 10.88 | 4.16 | 4.57 | 3.27 | 4.92 | 3.74 | 2.99 | 2.91 | -73.3% (3.74x faster) |
| Short Prompt TTFT (ms) | 49.69 | 52.62 | 53.83 | 49.62 | 35.04 | 50.87 | 56.59 | 50.84 | +2.3% (0.98x faster) |
| 8K Prefill (tok/s) | 4540.9 | 11245.1 | 10858.1 | 10452.6 | 21380.6 | 19342.9 | 16670.5 | 11066.3 | +143.7% (2.44x) |
| 8K Context TTFT (ms) | 2770.39 | 1118.71 | 1158.58 | 1203.52 | 588.38 | 650.37 | 754.63 | 1136.78 | -59.0% (2.44x faster) |
| 8K Context Decode (tok/s) | 88.73 | 165.03 | 193.74 | 191.79 | 186.17 | 204.09 | 196.39 | 193.29 | +117.8% (2.18x) |
| 4K Prefix Cache Warm TTFT (ms) | 993.81 | 347.13 | 358.58 | 386.81 | 113.77 | 308.54 | 98.56 | 309.93 | -68.8% (3.21x faster) |
| 4x Concurrent Aggregate (tok/s) | 230.52 | 485.86 | 486.94 | 550.34 | 586.76 | 692.79 | 605.54 | 527.09 | +128.7% (2.29x) |
| 8x Concurrent Aggregate (tok/s) | 412.18 | 835.17 | 896.17 | 893.69 | 1031.2 | 1203.76 | 1128.94 | 880.01 | +113.5% (2.14x) |
| Peak VRAM (MiB) | 97052.0 | 94240.0 | 94257.0 | 95097.0 | 76007.0 | 84798.0 | 92407.0 | 85238.0 | -12.2% (1.14x faster) |
| Host RAM Used (GB) | 78.56 | 62.12 | 81.57 | 78.31 | 73.82 | 73.98 | 71.6 | 74.21 | -5.5% (1.06x faster) |

## Quality & Capability Eval Comparison (temp=0, seed=42)

| Category | fp8_mtp_throughput_fp8kv | nvfp4_dflash2_gpu_ple | r3_05_cutlass_cp16k | r3_07_vllm_nvfp4_mtp | r3_10_cutlass_dflash_d12 |
|---|---|---|---|---|---|
| math | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| coding | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| reasoning | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| instruction_following | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| long_context | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| tool_calling | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| **Total** | **17/17 (100.0%)** | **17/17 (100.0%)** | **17/17 (100.0%)** | **17/17 (100.0%)** | **17/17 (100.0%)** |
