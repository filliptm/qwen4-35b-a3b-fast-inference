#!/usr/bin/env python3
"""Hardware-agnostic capability detector for Qwen4-35B-A3B inference.

Detects GPU model, total/free VRAM, CUDA compute capability (SM), host RAM,
and available runtimes (Docker, llama-server) without hardcoding any machine.
Selects the optimal lossless configuration automatically.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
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
    is_unified_memory: bool


def _run(cmd: list[str], timeout: int = 10) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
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
    has_llamacpp = shutil.which("llama-server") is not None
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
        has_llamacpp=has_llamacpp,
        is_unified_memory=is_unified,
    )


def select_profile(hw: HostHardware) -> dict:
    """Choose the best hardware-agnostic profile based on detected resources."""
    if not hw.gpus:
        return {
            "tier": "cpu_or_apple_silicon",
            "engine": "llamacpp",
            "checkpoint": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
            "ple_placement": "lazy_mmap",
            "supports_fp8_indexer": False,
            "supports_flashinfer_gdn": False,
            "mem_fraction_static": 0.70,
            "reason": "No NVIDIA GPU detected; use llama.cpp with --lazy-mode auto.",
        }

    gpu = hw.gpus[0]
    supports_fp8_indexer = gpu.sm >= 90  # SM90 (Hopper), SM100 (B200), SM120 (RTX Blackwell)
    supports_fp8_weights = gpu.sm >= 89  # Ada/Hopper/Blackwell native FP8
    supports_flashinfer_gdn = gpu.sm >= 80

    if hw.is_unified_memory and hw.total_ram_gb >= 96:
        return {
            "tier": "unified_128gb",
            "engine": "sglang",
            "checkpoint": "Qwen/Qwen4-35B-A3B-FP8",
            "ple_placement": "host_ram",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "mem_fraction_static": 0.60,
            "chunked_prefill_size": 4096,
            "reason": f"Unified memory ({hw.total_ram_gb} GB) with {gpu.name}; FP8 + shared-pool PLE.",
        }

    # FP8 weights = ~39.7 GB GPU + ~20.5 GB PLE = ~60.2 GB total.
    # If free VRAM >= 70 GB (e.g. 80-96GB GPU), keep PLE on GPU for max speed.
    if supports_fp8_weights and gpu.total_vram_gb >= 76 and gpu.free_vram_gb >= 70:
        # Leave 5 GB headroom for CUDA graphs/workspaces beyond already-used desktop VRAM
        cap = 0.85 if (gpu.free_vram_gb / gpu.total_vram_gb) > 0.95 else 0.79
        safe_frac = min(cap, round((gpu.free_vram_gb - 5.0) / gpu.total_vram_gb, 2))
        return {
            "tier": "vram_80gb_plus_fp8",
            "engine": "sglang",
            "checkpoint": "Qwen/Qwen4-35B-A3B-FP8",
            "ple_placement": "gpu",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "mem_fraction_static": max(0.75, safe_frac),
            "chunked_prefill_size": 8192,
            "reason": f"{gpu.name} ({gpu.free_vram_gb}/{gpu.total_vram_gb} GB free, SM{gpu.sm}): full FP8 + GPU-resident PLE fits cleanly with KV headroom.",
        }

    # 48GB GPU (or 80GB GPU with heavy desktop usage): FP8 experts on GPU + PLE on host RAM
    if supports_fp8_weights and gpu.free_vram_gb >= 42 and hw.total_ram_gb >= 32:
        safe_frac = min(0.88, round((gpu.free_vram_gb - 2.5) / gpu.total_vram_gb, 2))
        return {
            "tier": "vram_48gb_fp8_ple_host",
            "engine": "sglang",
            "checkpoint": "Qwen/Qwen4-35B-A3B-FP8",
            "ple_placement": "host_ram",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": supports_flashinfer_gdn,
            "mem_fraction_static": max(0.75, safe_frac),
            "chunked_prefill_size": 8192,
            "reason": f"{gpu.name} ({gpu.free_vram_gb} GB free, SM{gpu.sm}): FP8 experts on GPU + lossless PLE offload to host RAM.",
        }

    # 24-32GB GPU: NVFP4 on SM120 (RTX 5090), or llama.cpp GGUF on SM80-89
    if gpu.free_vram_gb >= 22:
        if gpu.sm >= 120:
            return {
                "tier": "vram_32gb_nvfp4_ple_host",
                "engine": "sglang",
                "checkpoint": "RadixArk/Qwen4-35B-A3B-NVFP4",
                "ple_placement": "host_ram",
                "supports_fp8_indexer": True,
                "supports_flashinfer_gdn": True,
                "mem_fraction_static": 0.88,
                "chunked_prefill_size": 4096,
                "reason": f"{gpu.name} ({gpu.free_vram_gb} GB free, SM{gpu.sm}): NVFP4 experts on GPU + FP8 PLE in host RAM.",
            }
        return {
            "tier": "vram_24gb_gguf",
            "engine": "llamacpp",
            "checkpoint": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
            "ple_placement": "lazy_mmap",
            "supports_fp8_indexer": supports_fp8_indexer,
            "supports_flashinfer_gdn": False,
            "mem_fraction_static": 0.85,
            "chunked_prefill_size": 2048,
            "reason": f"{gpu.name} ({gpu.free_vram_gb} GB free, SM{gpu.sm}): llama.cpp Q4_K_M + --lazy-mode auto + MTP drafter.",
        }

    return {
        "tier": "vram_16gb_gguf",
        "engine": "llamacpp",
        "checkpoint": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
        "ple_placement": "lazy_mmap",
        "supports_fp8_indexer": supports_fp8_indexer,
        "supports_flashinfer_gdn": False,
        "mem_fraction_static": 0.82,
        "chunked_prefill_size": 2048,
        "reason": f"{gpu.name} ({gpu.free_vram_gb} GB free): llama.cpp Q4_K_M + --lazy-mode auto + partial MoE offload.",
    }


def main() -> None:
    hw = detect_hardware()
    profile = select_profile(hw)
    payload = {
        "hardware": asdict(hw),
        "recommended_profile": profile,
    }
    if "--json" in sys.argv:
        print(json.dumps(payload, indent=2))
        return
    print("=== Detected Hardware ===")
    print(f"OS: {hw.os_name} ({hw.arch}), CPUs: {hw.cpu_count}, RAM: {hw.free_ram_gb}/{hw.total_ram_gb} GB free")
    for i, g in enumerate(hw.gpus):
        print(f"GPU {i}: {g.name} | VRAM: {g.free_vram_gb}/{g.total_vram_gb} GB free | SM{g.sm} ({g.compute_cap}) | Driver {g.driver_version}")
    print(f"Runtimes: docker={hw.has_docker}, llama-server={hw.has_llamacpp}")
    print("\n=== Recommended Hardware-Agnostic Profile ===")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
