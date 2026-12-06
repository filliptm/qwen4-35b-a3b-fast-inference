# Qwen4-35B-A3B Fast Inference

Hardware-agnostic, **17/17 quality-gated** inference launcher, autotuner, cross-engine benchmark suite (`SGLang`, `vLLM`, `llama.cpp`), and zero-dependency web chat UI for **Qwen4-35B-A3B**.

- **3.64x–3.73x faster 1x decode** (`91.9 → 334.7` live / `343.2 tok/s` peak) at **512K context**
- **10.1x faster warm TTFT** (`993.8 ms → 98.6 ms`) and **4.71x faster prefill** (`21,381 tok/s` on vLLM NVFP4)
- **Zero quality loss**: every default passes a deterministic 17-task eval (`temp=0`, `seed=42`: math, executable coding unit tests, reasoning, JSON, 32K triple-needle, tool calling)

![Benchmark Progression](assets/benchmark_hero.png)

## Quickstart

```bash
pip install -r requirements.txt

# 1. Inspect detected GPU/VRAM tier and recommended flags
python scripts/detect_hardware.py --workload interactive

# 2. Launch with auto-detected hardware-agnostic optimizations (512K context)
python scripts/launch.py --workload interactive --context-length 524288 --fast-cache --wait

# 3. (Optional) Run the quality-gated autotuner or web chat UI
python scripts/autotune.py --fast-cache --include-vllm --quality-gate
python ui/server.py --host 0.0.0.0 --port 30080
```

> **Windows Docker users**: run `python scripts/launch.py --sync-fast-cache` once to cache weights in a Docker ext4 volume (cuts weight load **379 s → 63 s**, 6.0x faster). For **16–24 GB GPUs or non-Docker setups**, `--engine llamacpp` auto-selects [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (`IQ3_XXS` at 14.0 GB VRAM / **99.6% BF16 recovery** on 16 GB; `IQ3_S` at 15.1 GB VRAM on 24 GB) with `--lazy-mode auto` (0 VRAM n-gram table) and embedded MTP (`--spec-type draft-mtp --spec-draft-n-max 3`).

## Verified Results

Measured on **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB / SM120)**, Ryzen 9 9900X, identical prompts (`temp=0, seed=42`). See [`results/COMPARISON.md`](results/COMPARISON.md) for the full 14-config matrix and raw logs.

| Configuration | 1x Decode | 12.6K Prefill | 4K Warm TTFT | 8x Agg | Quality |
|---|---:|---:|---:|---:|---|
| **Baseline**: SGLang FP8 (Triton GDN, host PLE) | 91.9 tok/s | 4,541 tok/s | 993.8 ms | 412 tok/s | 15/15* |
| **R2**: SGLang FP8 + MTP (`fp8_e5m2` KV) | 218.7 tok/s | 10,858 tok/s | 358.6 ms | 896 tok/s | **17/17** |
| **R2**: SGLang NVFP4 + DFlash2 (`auto` Marlin) | 305.8 tok/s | 10,453 tok/s | 386.8 ms | 894 tok/s | **17/17** |
| **R3**: vLLM NVFP4 + MTP (Rust frontend, APC) | 203.4 tok/s | **21,381 tok/s** | 113.8 ms | 1,031 tok/s | **17/17** |
| **R3 Live Default**: `fi_cutlass` W4A4 + DFlash2 `d=8` | **334.7 tok/s** | 16,671 tok/s | **98.6 ms** | 1,129 tok/s | **17/17** |
| **R3 1x Peak**: `fi_cutlass` W4A4 + DFlash2 `d=12` | **343.2 tok/s** | 11,066 tok/s | 309.9 ms | 880 tok/s | **17/17** |
| **R3 8x Peak**: `fi_cutlass` W4A4 + DFlash2 `d=4` | 267.4 tok/s | 19,343 tok/s | 308.5 ms | **1,204 tok/s** | — |

\* Original 15-task suite prior to adding `32k_triple_needle` and `lru_cache_thinking_low`.

## Pareto Tradeoffs & Hardware Auto-Routing

![Pareto Frontier and Hardware Tiers](assets/pareto_hardware.png)

### Key Optimization Takeaways
- **SM120 MoE + FP4 GEMM (`flashinfer_cutlass`)**: Switching from `auto`/Marlin to `--moe-runner-backend flashinfer_cutlass --fp4-gemm-backend flashinfer_cutlass` improved 1x decode, prefill, warm TTFT, and 8x throughput simultaneously at **17/17**.
- **Workload Routing (`--workload`)**: `interactive` picks DFlash2 (`d=8`), `balanced` picks built-in 2B MTP + `fp8_e5m2` KV (zero extra draft download), and `throughput` tunes chunked prefill + CUDA graphs for concurrency.
- **Windows WDDM Spill Guard**: Automatically caps `mem_fraction_static <= 0.78` on Windows WDDM so large chunked prefills never spill silently into PCIe system RAM.
- **Ruled Out on SM120**: `flashinfer_trtllm` (SM100 cubins only), `--prefill-attention-backend fa4` (unsupported on hybrid GDN), and `--enable-torch-compile` under DFlash2 (decode CUDA graph capture failure).

## Hardware Verification Status

- **Live-verified**: 96 GB NVIDIA Blackwell (`RTX PRO 6000 Blackwell Max-Q`, SM120, Windows + Docker Desktop WSL2) across SGLang, vLLM, and the 17-task quality gate.
- **Wired up & dry-run verified (not yet live-benchmarked on physical hardware)**: 48 GB (RTX 6000 Ada / L40S / A6000), 24–32 GB (RTX 5090 NVFP4; 24 GB `llama.cpp` GSQ-RCO `IQ3_S`), 16 GB (`llama.cpp` GSQ-RCO `IQ3_XXS` / `IQ2_S` + `--lazy-mode auto` + `--spec-type draft-mtp`), SM100 datacenter Blackwell, and 128 GB unified memory (DGX Spark / Apple Silicon).

## License

Apache-2.0 — see [LICENSE](LICENSE).
