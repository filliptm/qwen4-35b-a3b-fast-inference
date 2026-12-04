# Qwen4-35B-A3B Fast Hardware-Agnostic Inference

Reproducible, **hardware-agnostic**, **quality-gated** inference setup, autotuner, cross-engine benchmark suite, and web chat frontend for **Qwen4-35B-A3B** (`qwen4_moe`: 35B total / ~3B active MoE + 20B Per-Layer N-gram Embedding table + 2B Multi-Token Prediction head, 3:1 Gated DeltaNet + Qwen Sparse Attention, native 1M context).

## Key Design Principles

1. **Quality-Gated Optimizations**: Every default configuration passes our deterministic 17-task capability eval (`temp=0, seed=42`: Math, executable Coding unit tests, Reasoning, strict JSON/Formatting, 8K + 32K Long-Context Triple-Needle, and Native Tool Calling).
2. **Hardware-Agnostic Auto-Detection**: `scripts/detect_hardware.py` probes GPU(s), free VRAM, CUDA compute capability (SM), host RAM, and available runtimes (`docker`, `llama-server`) at launch time — zero machine-specific hardcoding.
3. **Workload-Aware Routing (`--workload`)**:
   - `interactive`: DFlash2 block-diffusion speculative decoding (lowest 1x–4x latency & highest single-stream decode tok/s; auto-selects quality-gated NVFP4 on SM120).
   - `balanced`: Built-in 2B MTP (`NEXTN`) + `fp8_e5m2` KV cache (zero extra draft download, 100% eval pass rate on FP8 across SM89+).
   - `throughput`: Built-in MTP + 16K chunked prefill + 64-batch decode CUDA graphs + `fp8_e5m2` KV cache for peak 8x+ concurrency.
4. **Cross-Engine Support**: SGLang (`lmsysorg/sglang:qwen4`), vLLM (`vllm/vllm-openai:qwen4` with Rust frontend + NVFP4 KV cache + APC prefix caching), and native `llama.cpp` (`--lazy-mode auto` for 16–24 GB GPUs and non-Docker Windows/Mac users).
5. **Fast Windows Docker Startup (`--fast-cache`)**: Uses a Docker named ext4 volume (`qwen4-hf-cache`) + persistent JIT/FlashInfer autotune volumes (`qwen4-jit-cache`, `qwen4-flashinfer-cache`), cutting weight loading from **378.9 s** (NTFS→9P) to **63.3 s** (**6.0x faster**).

## Automatic Hardware Tiers

| Tier | Target Hardware | Default Checkpoint | PLE Placement | KV Cache | Engine |
|---|---|---|---|---|---|
| `vram_80gb_plus_fp8` | 80–96 GB (RTX PRO 6000, H100/H200, B200) | `Qwen/Qwen4-35B-A3B-FP8` (SM120 interactive: `RadixArk/...-NVFP4`) | GPU-resident | `fp8_e5m2` / `auto` | SGLang / vLLM |
| `vram_48gb_fp8_ple_host` | 48 GB (RTX 6000 Ada, L40S, A6000) | `Qwen/Qwen4-35B-A3B-FP8` | Host RAM (lossless) | `fp8_e5m2` | SGLang / vLLM |
| `vram_24_32gb_nvfp4_or_gguf` | 24–32 GB (RTX 5090, 4090, 3090) | `RadixArk/Qwen4-35B-A3B-NVFP4` / GGUF `Q4_K_M` | Host RAM / mmap | `fp8_e5m2` / `q8_0` | SGLang (SM120) / llama.cpp |
| `vram_16gb_paged_or_gguf` | 16 GB (RTX 4080, 5080, 4060 Ti 16G) | `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` | `--lazy-mode auto` | `q8_0` | llama.cpp |
| `unified_128gb` | Unified 128 GB (DGX Spark, Apple Silicon) | `Qwen/Qwen4-35B-A3B-FP8` | Shared pool (`0.60` cap) | `auto` | SGLang / llama.cpp |

## Quickstart

```bash
# 1. Inspect detected hardware and recommended profile
python scripts/detect_hardware.py --workload interactive

# 2. (Windows Docker, optional) Sync weights once to fast ext4 volume (6x faster weight loads)
python scripts/launch.py --sync-fast-cache

# 3. Launch with auto-detected hardware-agnostic optimizations
python scripts/launch.py --workload interactive --fast-cache --wait   # Peak 1x-4x decode (DFlash2)
python scripts/launch.py --workload throughput --fast-cache --wait    # Peak 8x concurrency (MTP + FP8 KV)
python scripts/launch.py --engine vllm --workload balanced --wait     # Peak prefill & prefix-cache TTFT (vLLM)
python scripts/launch.py --engine llamacpp --dry-run                  # Native llama.cpp (--lazy-mode auto)

# 4. Run the local hardware-agnostic autotuner (~5 min sweep -> results/autotuned_profile.json)
python scripts/autotune.py --fast-cache

# 5. Launch the zero-dependency dark-mode web chat UI (http://127.0.0.1:30080)
python ui/server.py --host 0.0.0.0 --port 30080

# 6. Run benchmarks & 17-task deterministic quality eval
python scripts/benchmark.py --label my_run --output results/my_run_bench.json
python scripts/eval_quality.py --label my_run --output results/my_run_eval.json
```

## Verified Benchmark & Quality Matrix

Measured on reference workstation (**NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB / SM120**, AMD Ryzen 9 9900X, 96 GB DDR5) with identical prompts, `temp=0`, `seed=42`.

### Speed Comparison Across Engines, Workloads, and Precision Tiers

| Run / Configuration | 1x Decode (tok/s) | 12.6K Prefill (tok/s) | 12.6K Decode (tok/s) | 4K Warm TTFT (ms) | 4x Agg (tok/s) | 8x Agg (tok/s) | Quality Eval |
|---|---:|---:|---:|---:|---:|---:|---|
| **BEFORE: SGLang FP8 Baseline** (Triton GDN, host PLE, no spec) | 91.91 | 4,540.9 | 88.73 | 993.81 | 230.52 | 412.18 | 15/15 (100%)* |
| **SGLang FP8 + MTP** (default FP4 KV, 8K cp) | 211.18 (2.30x) | 13,691.5 (3.02x) | 180.06 | 359.03 | 440.37 | 860.97 | 14/15* (15/15 w/ think) |
| **SGLang FP8 + DFlash2** (default FP4 KV, 8K cp) | 240.51 (2.62x) | 11,245.1 (2.48x) | 165.03 | 347.13 | 485.86 | 835.17 | 14/15* (15/15 w/ think) |
| **SGLang FP8 + DFlash2 Tuned** (`fp8_e5m2` KV, 16K cp) | 199.62 (2.17x) | **17,616.1 (3.88x)** | 141.76 | 351.03 | 426.25 | 764.95 | **17/17 (100.0%)** |
| **SGLang FP8 + MTP Throughput** (`fp8_e5m2` KV, 16K cp, cg=64) | 218.72 (2.38x) | 10,858.1 (2.39x) | 193.74 | 358.58 | 486.94 | **896.17 (2.17x)** | **17/17 (100.0%)** |
| **vLLM FP8 + MTP** (Rust frontend, NVFP4 KV, APC prefix cache) | 188.36 (2.05x) | **20,731.3 (4.57x)** | 164.78 | **121.54 (8.18x)** | 453.48 | 733.84 | 16/17 (94.1%) |
| **SGLang SM120 NVFP4 + MTP** (Marlin W4A16, GPU PLE) | 227.37 (2.47x) | 12,833.7 (2.83x) | **208.57 (2.35x)** | 401.37 | 487.99 | **961.64 (2.33x)** | 15/17† |
| **SGLang SM120 NVFP4 + DFlash2** (Marlin W4A16, GPU PLE) | **305.78 (3.33x)** *(peak 311.7)* | 10,452.6 (2.30x) | 191.79 | 386.81 | **550.34 (2.39x)** | 893.69 (2.17x) | **17/17 (100.0%)** |

\* Original 15-task suite before expanding to 17 tasks (adding `32k_triple_needle` and `lru_cache_thinking_low`).  
† `nvfp4_mtp` ran before fixing a code-fence clipping bug in `eval_quality.py`'s `lru_cache_thinking_low` harness (`max_tokens=1024 -> 2048`); all other categories including 32K triple-needle passed.

### Key Findings

- **FP8 KV Cache (`--kv-cache-dtype fp8_e5m2`) Eliminates the FP4-KV Thinking-Off Edge Case**: SGLang's Blackwell default (`fp4_e4m3_block16`) and vLLM's `--kv-cache-dtype nvfp4` both showed a single greedy tie-break miss on `coding/lru_cache` when thinking was forced off; switching SGLang FP8 runs to `fp8_e5m2` KV restored **17/17 (100.0%)** across Math, Coding (both thinking-off and thinking-low), Logic, Strict JSON, 8K + 32K Triple-Needle, and Tool Calling.
- **SM120 NVFP4 + DFlash2 Cleared the 17/17 Quality Gate**: Achieved **305.8 tok/s median / 311.7 tok/s peak** 1-stream decode (**3.33x baseline**) and **550.3 tok/s** at 4x concurrency with **17/17 (100.0%)** accuracy, unlocking it safely for SM120 interactive workloads.
- **vLLM Shines on Prefill & Prefix-Cache Reuse**: `vllm/vllm-openai:qwen4` hit **20,731 tok/s** 12.6K prefill (**4.57x**), **40.3 ms** short TTFT, and **121.5 ms** warm 4K prefix-cache TTFT (**8.18x faster** than baseline).
- **Fast Startup on Windows**: Switching from NTFS→9P bind mount to Docker ext4 volume (`qwen4-hf-cache`) cut FP8 weight loading from **378.9 s → 63.3 s** (**6.0x faster**), and persistent JIT/FlashInfer cache volumes eliminate repeat autotune overhead.
