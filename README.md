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

*(Populated after BEFORE and AFTER runs on reference hardware.)*
