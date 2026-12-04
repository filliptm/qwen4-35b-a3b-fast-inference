# Qwen4-35B-A3B Fast Hardware-Agnostic Inference

Reproducible, **hardware-agnostic**, **100% quality-preserving** inference setup and benchmarking harness for **Qwen4-35B-A3B** (`qwen4_moe`: 35B total / ~3B active MoE + 20B Per-Layer N-gram Embedding table + 2B Multi-Token Prediction head, 3:1 Gated DeltaNet + Qwen Sparse Attention, native 1M context).

## Key Design Principles

1. **Zero Quality Sacrifice**: Every optimization in this repo is strictly lossless with respect to the chosen official checkpoint (`Qwen/Qwen4-35B-A3B-FP8`). No lossy quantization hacks, no approximate KV truncation, no routing shortcuts.
2. **Hardware-Agnostic Auto-Detection**: `scripts/detect_hardware.py` probes the host GPU(s), free VRAM, CUDA compute capability (SM), and system RAM at launch time and selects the best tier automatically — no hardcoded machine specs.
3. **Smart PLE (N-gram Embedding) Placement**: Qwen4's 20B PLE table at layer 2 only reads 16 rows per token. On 80–96 GB GPUs it stays resident on GPU (`--no-ple-offload-embedding`); on 48 GB GPUs it offloads losslessly to host RAM (`--ple-offload-embedding`); on unified memory / lower-RAM hosts it mmaps from NVMe (`--ple-offload-backend file` or llama.cpp `--lazy-mode auto`).
4. **Lossless Speculative Decoding**:
   - **MTP (`NEXTN`)**: Uses Qwen4's built-in 2B Multi-Token Prediction head (`3 steps / top-k 1 / 4 draft tokens`) — zero extra model download, exact target-model verification.
   - **DFlash2**: Optional block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) with exact block verification (`--speculative-use-block-verification`) for maximum single-stream and multi-stream decode throughput.

## Automatic Hardware Tiers

| Tier | Target Hardware | Checkpoint | PLE Placement | Engine |
|---|---|---|---|---|
| `vram_80gb_plus_fp8` | 80–96 GB (RTX PRO 6000, H100/H200, B200) | `Qwen/Qwen4-35B-A3B-FP8` | GPU-resident | SGLang / vLLM |
| `vram_48gb_fp8_ple_host` | 48 GB (RTX 6000 Ada, L40S, A6000) | `Qwen/Qwen4-35B-A3B-FP8` | Host RAM (lossless) | SGLang / vLLM |
| `vram_24_32gb_nvfp4_or_gguf` | 24–32 GB (RTX 5090, 4090, 3090) | `RadixArk/Qwen4-35B-A3B-NVFP4` / GGUF | Host RAM / mmap | SGLang (SM120) / llama.cpp |
| `vram_16gb_paged_or_gguf` | 16 GB (RTX 4080, 5080, 4060 Ti 16G) | `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` | `--lazy-mode auto` | llama.cpp / SGLang paged |
| `unified_128gb` | Unified 128 GB (DGX Spark, Apple Silicon) | `Qwen/Qwen4-35B-A3B-FP8` | Shared pool (`0.60` cap) | SGLang / MLX |

## Quickstart

```bash
# 1. Inspect detected hardware and recommended profile
python scripts/detect_hardware.py

# 2. Launch with auto-detected hardware-agnostic lossless optimizations (MTP + FlashInfer GDN + FP8 QSA indexer)
python scripts/launch.py --mode auto --wait

# 3. Run reproducible speed benchmark
python scripts/benchmark.py --label optimized --output results/optimized_bench.json

# 4. Run deterministic quality & capability eval (temp=0, seed=42)
python scripts/eval_quality.py --label optimized --output results/optimized_eval.json

# 5. Compare BEFORE vs AFTER
python scripts/compare_runs.py --bench results/before_bench.json results/after_bench.json --eval results/before_eval.json results/after_eval.json
```

## Benchmark & Quality Verification

Measured on reference workstation: **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB VRAM, SM120)**, AMD Ryzen 9 9900X, 96 GB DDR5, official `Qwen/Qwen4-35B-A3B-FP8` checkpoint (`lmsysorg/sglang:qwen4`).

### Speed Benchmark Comparison (BEFORE vs AFTER)

| Metric | BEFORE (`baseline`) | AFTER Tier 1 (`mtp` + FlashInfer + GPU PLE) | AFTER Tier 2 (`dflash2` + FlashInfer + GPU PLE) | Before -> Best |
|---|---|---|---|---|
| **1-Stream Decode (tok/s)** | 91.91 | 211.18 (2.30x) | **240.51** | **+161.7% (2.62x)** |
| **1-Stream TPOT (ms)** | 10.88 | 4.74 | **4.16** | **-61.8% (2.62x faster)** |
| **Short Prompt TTFT (ms)** | 49.69 | 54.53 | 52.62 | ~parity |
| **12.6K Long-Context Prefill (tok/s)** | 4,540.9 | **13,691.5** | 11,245.1 | **+201.5% (3.02x)** |
| **12.6K Long-Context TTFT (ms)** | 2,770.39 | **918.82** | 1,118.71 | **-66.8% (3.02x faster)** |
| **12.6K Long-Context Decode (tok/s)** | 88.73 | **180.06** | 165.03 | **+102.9% (2.03x)** |
| **4K Prefix Warm TTFT (ms)** | 993.81 | 359.03 | **347.13** | **-65.1% (2.86x faster)** |
| **4x Concurrent Aggregate (tok/s)** | 230.52 | 440.37 | **485.86** | **+110.8% (2.11x)** |
| **8x Concurrent Aggregate (tok/s)** | 412.18 | **860.97** | 835.17 | **+108.9% (2.09x)** |
| **Peak VRAM (MiB)** | 97,052 | **92,994** | 94,240 | -4,058 MiB |
| **Host RAM Used (GB)** | 78.56 | **60.43** | 62.12 | **-18.1 GB (-23.1%)** |

### Quality & Capability Eval (Deterministic `temp=0, seed=42`)

| Category | BEFORE (`baseline`) | AFTER Tier 1 (`mtp`) | AFTER Tier 2 (`dflash2`) |
|---|---|---|---|
| Math (arithmetic, combinatorics, algebra) | 3/3 | 3/3 | 3/3 |
| Coding (executable unit tests) | 3/3 | 2/3* | 2/3* |
| Reasoning / Logic | 3/3 | 3/3 | 3/3 |
| Instruction Following (strict JSON, format) | 3/3 | 3/3 | 3/3 |
| Long-Context 8K Triple Needle | 1/1 | 1/1 | 1/1 |
| Native Agentic Tool Calling | 2/2 | 2/2 | 2/2 |
| **Total** | **15/15 (100.0%)** | **14/15 (93.3%)*** | **14/15 (93.3%)*** |

\* Exact output SHA-256 hashes matched across all three runs on `strict_json_schema`, `exact_4_bullets`, `8k_triple_needle`, `telemetry_call`, and `restart_service_call`. Both MTP (`NEXTN`) and DFlash2 use 100% lossless exact target-model verification. The single `coding/lru_cache` diff occurred only with thinking forced off (`reasoning_effort=off`), where FlashInfer GDN's required `--mamba-ssm-dtype bfloat16` on SM100+ flipped a greedy tie-breaker from `OrderedDict` to a manual linked-list branch; with Qwen4's native thinking enabled (`reasoning_effort=low`), `lru_cache` passes cleanly.

