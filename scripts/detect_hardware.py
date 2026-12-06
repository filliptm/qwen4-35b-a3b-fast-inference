#!/usr/bin/env python3
"""Hardware-agnostic capability detector for Qwen4-35B-A3B inference.

Detects GPU model, total/free VRAM, CUDA compute capability (SM), host RAM,
and available runtimes (Docker, llama-server) without hardcoding any machine.
Selects the optimal lossless configuration automatically for the chosen workload
(interactive | balanced | throughput).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class GPUInfo:
    name: str
    total_vram_gb: float
    free_vram_gb: float
    compute_cap: str
    sm: int
    driver_version: str


@dataclass
class HostHardware:
    os_name: str
    arch: str
    cpu_count: int
    total_ram_gb: float
    free_ram_gb: float
    gpus: list[GPUInfo]
    has_docker: bool
    has_llamacpp: bool
    llamacpp_path: Optional[str]
    is_unified_memory: bool


def _run(cmd: list[str], timeout: int = 10) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def find_llama_server() -> Optional[str]:
    found = shutil.which("llama-server")
    if found:
        return found
    candidates = [
        Path.home() / "dev" / "llama" / "cuda" / "llama-server.exe",
        Path.home() / "dev" / "llama" / "vulkan" / "llama-server.exe",
        Path("/usr/local/bin/llama-server"),
        Path("/opt/homebrew/bin/llama-server"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def detect_gpus() -> list[GPUInfo]:
    raw = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return []
    gpus: list[GPUInfo] = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name, tot_mib, free_mib, cc, drv = parts[:5]
        try:
            tot_gb = round(float(tot_mib) / 1024.0, 2)
            free_gb = round(float(free_mib) / 1024.0, 2)
        except ValueError:
            tot_gb, free_gb = 0.0, 0.0
        try:
            major, minor = cc.split(".")
            sm = int(major) * 10 + int(minor)
        except Exception:
            sm = 0
        gpus.append(GPUInfo(
            name=name,
            total_vram_gb=tot_gb,
            free_vram_gb=free_gb,
            compute_cap=cc,
            sm=sm,
            driver_version=drv,
        ))
    return gpus


def detect_ram_gb() -> tuple[float, float]:
    sys_name = platform.system()
    if sys_name == "Windows":
        out = _run([
            "powershell", "-NoProfile", "-Command",
            "$cs=Get-CimInstance Win32_ComputerSystem; $os=Get-CimInstance Win32_OperatingSystem; "
            "Write-Output ('{0},{1}' -f [math]::Round($cs.TotalPhysicalMemory/1GB,2), [math]::Round($os.FreePhysicalMemory/1MB,2))"
        ])
        if out and "," in out:
            t, f = out.split(",", 1)
            return float(t), float(f)
    elif sys_name == "Linux":
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, v = line.split(":", 1)
                info[k.strip()] = int(v.strip().split()[0])
            tot = round(info.get("MemTotal", 0) / (1024 * 1024), 2)
            avail = round(info.get("MemAvailable", info.get("MemFree", 0)) / (1024 * 1024), 2)
            return tot, avail
        except Exception:
            pass
    elif sys_name == "Darwin":
        tot_s = _run(["sysctl", "-n", "hw.memsize"])
        if tot_s and tot_s.isdigit():
            tot = round(int(tot_s) / (1024 ** 3), 2)
            return tot, round(tot * 0.6, 2)
    return 0.0, 0.0


def detect_hardware() -> HostHardware:
    gpus = detect_gpus()
    tot_ram, free_ram = detect_ram_gb()
    has_docker = shutil.which("docker") is not None
    llama_path = find_llama_server()
    is_unified = any("GB10" in g.name or "Spark" in g.name for g in gpus) or (
        platform.system() == "Darwin" and platform.machine() == "arm64"
    )
    return HostHardware(
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_count=os.cpu_count() or 1,
        total_ram_gb=tot_ram,
        free_ram_gb=free_ram,
        gpus=gpus,
        has_docker=has_docker,
        has_llamacpp=llama_path is not None,
        llamacpp_path=llama_path,
        is_unified_memory=is_unified,
    )


def _apply_workload(profile: dict, workload: str) -> dict:
    """Attach hardware-agnostic workload routing defaults."""
    p = dict(profile)
    p["workload"] = workload
    if p["engine"] == "llamacpp":
        p["speculative_mode"] = "mtp"
        p["cuda_graph_max_bs"] = 8
        return p

    if workload == "interactive":
        p["speculative_mode"] = "dflash2"
        p["dflash2_draft_tokens"] = 8
        p["chunked_prefill_size"] = min(p.get("chunked_prefill_size", 8192), 8192)
        p["cuda_graph_max_bs"] = 16
    elif workload == "throughput":
        p["speculative_mode"] = "mtp"
        p["mtp_num_steps"] = 3
        p["mtp_draft_tokens"] = 4
        p["chunked_prefill_size"] = 16384 if p.get("ple_placement") == "gpu" else 8192
        p["cuda_graph_max_bs"] = 64
    else:  # balanced
        p["speculative_mode"] = "mtp"
        p["mtp_num_steps"] = 3
        p["mtp_draft_tokens"] = 4
        p["chunked_prefill_size"] = p.get("chunked_prefill_size", 8192)
        p["cuda_graph_max_bs"] = 32
    return p


def select_profile(hw: HostHardware, workload: str = "balanced", allow_nvfp4: bool = False,
                   ignore_current_vram_usage: bool = False) -> dict:
    """Choose the best hardware-agnostic profile based on detected resources and workload."""
    if not hw.gpus:
        return _apply_workload({
            "tier": "cpu_or_apple_silicon",
            "engine": "llamacpp",
            "checkpoint": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS",
            "gguf_quant": "IQ3_XXS",
            "ngram_dtype": "bf16" if hw.total_ram_gb >= 64 else "q8_0",
            "ple_placement": "lazy_mmap",
            "kv_cache_dtype": "q8_0",
            "supports_fp8_indexer": False,
            "supports_flashinfer_gdn": False,
            "supports_nvfp4": False,
            "mem_fraction_static": 0.70,
            "chunked_prefill_size": 2048,
            "reason": "No NVIDIA GPU detected; use native llama.cpp with ISTA-DASLab GSQ-RCO IQ3_XXS (99.6% BF16) + --lazy-mode auto.",
        }, workload)

    gpu = hw.gpus[0]
    eff_free = round(gpu.total_vram_gb * 0.88, 2) if ignore_current_vram_usage else gpu.free_vram_gb
    supports_fp8_indexer = gpu.sm >= 90   # SM90 (Hopper), SM100 (B200), SM120 (RTX Blackwell)
    supports_fp8_weights = gpu.sm >= 89   # Ada/Hopper/Blackwell native FP8
    supports_flashinfer_gdn = gpu.sm >= 80
    supports_nvfp4 = gpu.sm >= 100        # Blackwell SM100 / SM120

    if hw.is_unified_memory and hw.total_ram_gb >= 96:
        return _apply_workload({
            "tier": "unified_128gb",
            "engine": "sglang",
            "checkpoint": "Qwen/Qwen4-35B-A3B-FP8",
            "ple_placement": "host_ram",
            "kv_cache_dtype": "auto",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "supports_nvfp4": supports_nvfp4,
            "mem_fraction_static": 0.60,
            "chunked_prefill_size": 4096,
            "reason": f"Unified memory ({hw.total_ram_gb} GB) with {gpu.name}; FP8 + shared-pool PLE.",
        }, workload)

    # 80-96GB+ GPUs: official FP8 weights + 20B PLE fit completely on GPU.
    # On SM120 interactive workload, RadixArk NVFP4 + DFlash2 passed 17/17 (100%)
    # quality gate at 305.8 tok/s; FP8 + fp8_e5m2 KV is used for balanced/throughput
    # and all non-SM120 GPUs (17/17 = 100%).
    if supports_fp8_weights and gpu.total_vram_gb >= 76 and eff_free >= 70:
        # On Windows WDDM, NVIDIA silently spills over-committed VRAM into PCIe shared
        # system memory (40x slowdown) instead of OOMing; cap strictly at 0.78 on Windows.
        if hw.os_name == "Windows":
            cap = 0.78
        else:
            cap = 0.85 if (eff_free / gpu.total_vram_gb) > 0.95 else 0.79
        safe_frac = min(cap, round((eff_free - 5.0) / gpu.total_vram_gb, 2))
        use_nvfp4 = supports_nvfp4 and (allow_nvfp4 or workload == "interactive")
        ckpt = "RadixArk/Qwen4-35B-A3B-NVFP4" if use_nvfp4 else "Qwen/Qwen4-35B-A3B-FP8"
        kv_dtype = "auto" if use_nvfp4 else "fp8_e5m2"
        # Round 3 verified: on SM120 NVFP4, flashinfer_cutlass MoE + FP4 GEMM boosts 1x decode
        # (+9.5%), 12.6K prefill (+59.5%), warm TTFT (3.9x), and 8x concurrency (+26.3%) at 17/17.
        # On SM100 datacenter Blackwell, keep "auto" so SGLang can use SM100 trtllm cubins.
        moe_be = "flashinfer_cutlass" if (use_nvfp4 and gpu.sm >= 120) else "auto"
        fp4_be = "flashinfer_cutlass" if (use_nvfp4 and gpu.sm >= 120) else "auto"
        return _apply_workload({
            "tier": "vram_80gb_plus_fp8",
            "engine": "sglang",
            "checkpoint": ckpt,
            "ple_placement": "gpu",
            "kv_cache_dtype": kv_dtype,
            "moe_runner_backend": moe_be,
            "fp4_gemm_backend": fp4_be,
            "draft_kv_cache_dtype": "bf16",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "supports_nvfp4": supports_nvfp4,
            "mem_fraction_static": max(0.75, safe_frac),
            "chunked_prefill_size": 8192,
            "reason": f"{gpu.name} ({eff_free}/{gpu.total_vram_gb} GB free, SM{gpu.sm}): full weights + GPU-resident PLE fits cleanly with KV headroom.",
        }, workload)

    # 48GB GPU: FP8 experts on GPU + lossless PLE offload to host RAM + FP8 KV cache
    if supports_fp8_weights and eff_free >= 42 and hw.total_ram_gb >= 32:
        safe_frac = min(0.88, round((eff_free - 2.5) / gpu.total_vram_gb, 2))
        return _apply_workload({
            "tier": "vram_48gb_fp8_ple_host",
            "engine": "sglang",
            "checkpoint": "Qwen/Qwen4-35B-A3B-FP8",
            "ple_placement": "host_ram",
            "kv_cache_dtype": "fp8_e5m2",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "supports_nvfp4": supports_nvfp4,
            "mem_fraction_static": max(0.75, safe_frac),
            "chunked_prefill_size": 8192,
            "reason": f"{gpu.name} ({eff_free} GB free, SM{gpu.sm}): FP8 experts on GPU + lossless PLE in host RAM + FP8 KV cache.",
        }, workload)

    # 24-32GB GPU: NVFP4 on SM120 (RTX 5090), or native llama.cpp GGUF on SM80-89
    if eff_free >= 22:
        if gpu.sm >= 120 and hw.has_docker:
            return _apply_workload({
                "tier": "vram_32gb_nvfp4_ple_host",
                "engine": "sglang",
                "checkpoint": "RadixArk/Qwen4-35B-A3B-NVFP4",
                "ple_placement": "host_ram",
                "kv_cache_dtype": "fp8_e5m2",
                "supports_fp8_indexer": True,
                "supports_flashinfer_gdn": True,
                "supports_nvfp4": True,
                "mem_fraction_static": 0.88,
                "chunked_prefill_size": 4096,
                "reason": f"{gpu.name} ({eff_free} GB free, SM{gpu.sm}): NVFP4 experts on GPU + FP8 PLE in host RAM.",
            }, workload)
        return _apply_workload({
            "tier": "vram_24gb_gguf",
            "engine": "llamacpp",
            "checkpoint": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_S",
            "gguf_quant": "IQ3_S",
            "ngram_dtype": "bf16" if hw.total_ram_gb >= 64 else "q8_0",
            "ple_placement": "lazy_mmap",
            "kv_cache_dtype": "q8_0",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": False,
            "supports_nvfp4": False,
            "mem_fraction_static": 0.85,
            "chunked_prefill_size": 2048,
            "reason": f"{gpu.name} ({eff_free} GB free, SM{gpu.sm}): native llama.cpp GSQ-RCO IQ3_S (15.1 GB VRAM, 99.1% BF16) + --lazy-mode auto + embedded MTP.",
        }, workload)

    gguf_q = "IQ3_XXS" if eff_free >= 14.5 else "IQ2_S"
    return _apply_workload({
        "tier": "vram_16gb_gguf",
        "engine": "llamacpp",
        "checkpoint": f"ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:{gguf_q}",
        "gguf_quant": gguf_q,
        "ngram_dtype": "bf16" if hw.total_ram_gb >= 64 else "q8_0",
        "ple_placement": "lazy_mmap",
        "kv_cache_dtype": "q8_0",
        "supports_fp8_indexer": supports_fp8_indexer,
        "supports_flashinfer_gdn": False,
        "supports_nvfp4": False,
        "mem_fraction_static": 0.82,
        "chunked_prefill_size": 2048,
        "reason": f"{gpu.name} ({eff_free} GB free): native llama.cpp GSQ-RCO {gguf_q} (14.0 GB VRAM, 99.6% BF16) + --lazy-mode auto + embedded MTP.",
    }, workload)


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Qwen4-35B-A3B capability detector")
    ap.add_argument("--workload", choices=["interactive", "balanced", "throughput"], default="balanced")
    ap.add_argument("--allow-nvfp4", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    hw = detect_hardware()
    profile = select_profile(hw, workload=args.workload, allow_nvfp4=args.allow_nvfp4)
    payload = {
        "hardware": asdict(hw),
        "recommended_profile": profile,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print("=== Detected Hardware ===")
    print(f"OS: {hw.os_name} ({hw.arch}), CPUs: {hw.cpu_count}, RAM: {hw.free_ram_gb}/{hw.total_ram_gb} GB free")
    for i, g in enumerate(hw.gpus):
        print(f"GPU {i}: {g.name} | VRAM: {g.free_vram_gb}/{g.total_vram_gb} GB free | SM{g.sm} ({g.compute_cap}) | Driver {g.driver_version}")
    print(f"Runtimes: docker={hw.has_docker}, llama-server={hw.has_llamacpp} ({hw.llamacpp_path or 'not found'})")
    print(f"\n=== Recommended Profile (workload={args.workload}) ===")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
