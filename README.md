# Qwen4-35B-A3B Fast Hardware-Agnostic Inference

Reproducible, **hardware-agnostic**, **quality-gated** inference setup, autotuner, cross-engine benchmark suite, and web chat frontend for **Qwen4-35B-A3B** (`qwen4_moe`: 35B total / ~3B active MoE + 20B Per-Layer N-gram Embedding table + 2B Multi-Token Prediction head, 3:1 Gated DeltaNet + Qwen Sparse Attention, native 1M context).

## Key Design Principles

1. **17/17 Quality-Gated Optimizations**: Every default configuration passes our deterministic 17-task capability eval (`temp=0, seed=42`: Math, executable Coding unit tests with both thinking-off and thinking-low, Reasoning, strict JSON/Formatting, 8K + 32K Long-Context Triple-Needle, and Native Tool Calling).
2. **Hardware-Agnostic Auto-Detection**: `scripts/detect_hardware.py` probes GPU(s), free VRAM, CUDA compute capability (SM), OS (including a Windows WDDM VRAM-spill safety cap `<= 0.78`), host RAM, and runtimes (`docker`, `llama-server`) at launch time — zero machine-specific hardcoding.
3. **Workload-Aware Routing (`--workload`)**:
   - `interactive`: DFlash2 block-diffusion speculative decoding (auto-selects quality-gated SM120 NVFP4 + `flashinfer_cutlass` MoE/FP4 GEMM on SM120 for **334.7 tok/s 1x**, **98.6 ms warm TTFT**, and **1,128.9 tok/s 8x** at **17/17**).
   - `balanced`: Built-in 2B MTP (`NEXTN`) + `fp8_e5m2` KV cache (zero extra draft download, 100% eval pass rate on FP8 across SM89+).
   - `throughput`: Built-in MTP + 16K chunked prefill + 64-batch decode CUDA graphs + `fp8_e5m2` KV cache for peak concurrency.
4. **Cross-Engine Support**: SGLang (`lmsysorg/sglang:qwen4`), vLLM (`vllm/vllm-openai:qwen4` with Rust frontend + NVFP4 KV cache + APC prefix caching), and native `llama.cpp` (`--lazy-mode auto` for 16–24 GB GPUs and non-Docker Windows/Mac users).
5. **Fast Windows Docker Startup (`--fast-cache`)**: Mounts Docker named ext4 volumes (`qwen4-hf-cache`, `qwen4-jit-cache`, `qwen4-flashinfer-cache`), cutting weight loads from **378.9 s → 63.3 s (6.0x)** and full cold starts from **594 s → ~140–185 s**.

## Hardware Verification Status

- **Live-verified**: 96 GB NVIDIA Blackwell (`RTX PRO 6000 Blackwell Max-Q`, SM120, Windows + Docker Desktop WSL2) across all 3 optimization rounds, SGLang, vLLM, and the 17-task quality gate.
- **Wired up (community testing welcome)**: 48 GB (RTX 6000 Ada / L40S / A6000), 24–32 GB (RTX 5090 / 4090 / 3090), 16 GB (`llama.cpp --lazy-mode auto`), SM100 datacenter Blackwell (B200/B300), and 128 GB unified memory (DGX Spark / Apple Silicon). Run `python scripts/autotune.py --quality-gate` on your hardware to benchmark and verify your local tier.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Inspect detected hardware and recommended profile
python scripts/detect_hardware.py --workload interactive

# 2. (Windows Docker, optional) Sync Qwen4 weights once to fast ext4 volume
python scripts/launch.py --sync-fast-cache

# 3. Launch with auto-detected hardware-agnostic optimizations (supports up to 512K-1M context)
python scripts/launch.py --workload interactive --context-length 524288 --fast-cache --wait
python scripts/launch.py --workload throughput --fast-cache --wait
python scripts/launch.py --engine vllm --allow-nvfp4 --fast-cache --wait
python scripts/launch.py --engine llamacpp --dry-run

# 4. Run the hardware-agnostic autotuner (sweeps MoE/FP4 backends, draft length, draft KV, optional vLLM)
python scripts/autotune.py --fast-cache --include-vllm --quality-gate

# 5. Launch the zero-dependency web chat UI (http://127.0.0.1:30080)
python ui/server.py --host 0.0.0.0 --port 30080
```

## Complete Benchmark Matrix (Before → Round 1 → Round 2 → Round 3)

Measured on reference workstation (**NVIDIA RTX PRO 6000 Blackwell Max-Q 96 GB / SM120**, AMD Ryzen 9 9900X, 96 GB DDR5), identical prompts, `temp=0`, `seed=42`.

| Round / Configuration | 1x Decode (tok/s) | 12.6K Prefill (tok/s) | 12.6K Decode (tok/s) | 4K Warm TTFT (ms) | 4x Agg (tok/s) | 8x Agg (tok/s) | Quality Eval |
|---|---:|---:|---:|---:|---:|---:|---|
| **BEFORE: SGLang FP8 Baseline** (Triton GDN, host PLE, no spec) | 91.91 | 4,540.9 | 88.73 | 993.8 | 230.5 | 412.2 | 15/15 (100%)* |
| **R1: SGLang FP8 + MTP** (FlashInfer GDN, GPU PLE, default FP4 KV) | 211.18 (2.30x) | 13,691.5 (3.02x) | 180.1 | 359.0 | 440.4 | 861.0 | 14/15* |
| **R1: SGLang FP8 + DFlash2** (GPU PLE, default FP4 KV) | 240.51 (2.62x) | 11,245.1 (2.48x) | 165.0 | 347.1 | 485.9 | 835.2 | 14/15* |
| **R2: SGLang FP8 + DFlash2 Tuned** (`fp8_e5m2` KV, `cp=16K`) | 199.62 (2.17x) | 17,616.1 (3.88x) | 141.8 | 351.0 | 426.3 | 765.0 | **17/17 (100%)** |
| **R2: SGLang FP8 + MTP Throughput** (`fp8_e5m2` KV, `cp=16K, cg=64`) | 218.72 (2.38x) | 10,858.1 (2.39x) | 193.7 | 358.6 | 486.9 | 896.2 | **17/17 (100%)** |
| **R2: vLLM FP8 + MTP** (Rust frontend, NVFP4 KV, APC) | 188.36 (2.05x) | 20,731.3 (4.57x) | 164.8 | 121.5 | 453.5 | 733.8 | 16/17 (94.1%) |
| **R2: SGLang NVFP4 + DFlash2** (`auto` Marlin MoE, `d=8`) | 305.78 (3.33x) | 10,452.6 (2.30x) | 191.8 | 386.8 | 550.3 | 893.7 | **17/17 (100%)** |
| **R3: vLLM NVFP4 + MTP** (Rust frontend, NVFP4 KV, APC) | 203.39 (2.21x) | **21,380.6 (4.71x)** | 186.2 | 113.8 | 586.8 | 1,031.2 | **17/17 (100%)** |
| **R3: SGLang NVFP4 + DFlash2 (`marlin` + `fi_cutlass` FP4, `d=8`)** | 330.22 (3.59x) | 16,589.4 (3.65x) | 213.8 | 354.2 | 670.2 | 1,092.1 | — |
| **R3: SGLang NVFP4 + DFlash2 (`fi_cutlass` W4A4, `d=4`)** | 267.41 (2.91x) | 19,342.9 (4.26x) | 204.1 | 308.5 | **692.8 (3.01x)** | **1,203.8 (2.92x)** | — |
| **R3: SGLang NVFP4 + DFlash2 (`fi_cutlass` W4A4, `d=6`)** | 290.33 (3.16x) | 19,737.8 (4.35x) | 202.2 | 307.2 | 643.4 | 1,090.3 | — |
| **R3: SGLang NVFP4 + DFlash2 (`fi_cutlass` W4A4, `d=8`, Live Default)** | **334.74 (3.64x)** *(peak 338.5)* | 16,670.5 (3.67x) | 196.4 | **98.6 (10.1x)** | 605.5 | 1,128.9 (2.74x) | **17/17 (100%)** |
| **R3: SGLang NVFP4 + DFlash2 (`fi_cutlass` W4A4, `d=12`, 1x Peak)** | **343.21 (3.73x)** *(peak 347.0)* | 11,066.3 (2.44x) | 193.3 | 309.9 | 527.1 | 880.0 | **17/17 (100%)** |
| **R3: SGLang NVFP4 + DFlash2 (`fi_cutlass` W4A4, `d=8`, `fp8` draft KV)** | 279.90 *(peak 347.5)* | 19,577.6 (4.31x) | **230.7 (2.60x)** | 308.4 | 633.8 | 1,024.8 | — |

\* Original 15-task suite before expanding to 17 tasks (`32k_triple_needle` + `lru_cache_thinking_low`).

### Round 3 Lever Findings (What Won vs. What Didn't)

- **WIN — `--moe-runner-backend flashinfer_cutlass --fp4-gemm-backend flashinfer_cutlass`**: Biggest single Round 3 lever on SM120 — boosted 1x decode `305.8 → 334.7 tok/s` (`343.2` at `d=12`), 12.6K prefill `10.5K → 16.7K tok/s`, 4K warm TTFT `386.8 → 98.6 ms`, and 8x concurrency `894 → 1,129 tok/s` while passing **17/17 (100%)**.
- **WIN — `vllm/vllm-openai:qwen4` on NVFP4 + MTP**: Upgraded from 16/17 (FP8) to **17/17 (100%)** while setting the all-time prefill (**21,381 tok/s**, **4.71x**) and short-TTFT (**35.0 ms**) records and crossing **1,031 tok/s** at 8x.
- **WIN — DFlash2 Draft-Length Pareto Tuning**: `d=8` is the best balanced interactive default (`334.7` 1x / `98.6 ms` warm TTFT / `1,129` 8x), `d=12` peaks 1x at **343.2 tok/s** (`347.0` peak, **17/17**), and `d=4` peaks 4x/8x concurrency at **692.8 / 1,203.8 tok/s**. `fp8_e5m2` draft KV peaks 12.6K decode at **230.7 tok/s** but adds 1x variance vs `bf16`.
- **WIN — Windows WDDM VRAM Spill Guard**: Over-committing `mem_fraction_static=0.85` + `cp=32K` on Windows silently spilled into PCIe system RAM (`8.4 tok/s`); capping Windows `mem_fraction_static <= 0.78` eliminates WDDM spilling cleanly.
- **RULED OUT ON SM120**: `--moe-runner-backend flashinfer_trtllm` (SM100/103/107 cubins only), `--prefill-attention-backend fa4` (Blackwell hybrid GDN allows `{'trtllm_mha', 'flashinfer', 'triton'}`), and `--enable-torch-compile` under DFlash2 (fails during decode CUDA graph capture).
