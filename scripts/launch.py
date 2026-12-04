#!/usr/bin/env python3
"""Universal hardware-agnostic launcher for Qwen4-35B-A3B inference.

Automatically detects GPU VRAM, compute capability (SM), and host RAM via
detect_hardware.py, then launches the appropriate container with lossless
optimizations tuned to the host machine.

Modes:
  baseline      Stock SGLang defaults (no spec decode, default PLE offload, no FP8 indexer)
  fast-kernels  Auto-detected FlashInfer GDN + FP8 QSA indexer + smart PLE placement + Radix cache
  mtp           fast-kernels + 100% lossless in-checkpoint MTP speculative decoding (default for auto)
  dflash2       fast-kernels + 100% lossless DFlash2 block-diffusion speculative decoding
  auto          Alias for mtp with automatic hardware tier selection
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from detect_hardware import detect_hardware, select_profile

SGLANG_IMAGE = os.environ.get("QWEN4_SGLANG_IMAGE", "lmsysorg/sglang:qwen4")
VLLM_IMAGE = os.environ.get("QWEN4_VLLM_IMAGE", "vllm/vllm-openai:qwen4")
CONTAINER_NAME = os.environ.get("QWEN4_CONTAINER_NAME", "qwen4-server")


def default_hf_cache() -> str:
    env_cache = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return env_cache
    candidates = [
        Path(r"C:\AI\LLM Models\.hf-cache"),
        Path.home() / ".cache" / "huggingface",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(Path.home() / ".cache" / "huggingface")


def resolve_local_snapshot(hf_cache: str, repo_id: str) -> str | None:
    """Return container path to a complete local HF snapshot (with .safetensors) if present."""
    folder = "models--" + repo_id.replace("/", "--")
    snaps_dir = Path(hf_cache) / "hub" / folder / "snapshots"
    if not snaps_dir.exists():
        return None
    for snap in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if snap.is_dir() and any(snap.glob("*.safetensors")):
            return f"/root/.cache/huggingface/hub/{folder}/snapshots/{snap.name}"
    return None


def build_sglang_args(mode: str, profile: dict, model: str, port: int, context_len: int,
                      ple_override: str | None = None, mem_frac_override: float | None = None,
                      draft_model: str = "RadixArk/Qwen4-35B-A3B-Dflash2",
                      served_name: str | None = None) -> list[str]:
    eff_mode = "mtp" if mode == "auto" else mode
    mem_frac = mem_frac_override if mem_frac_override is not None else profile.get("mem_fraction_static", 0.80)
    ple = ple_override or profile.get("ple_placement", "host_ram")
    chunk_size = profile.get("chunked_prefill_size", 8192)

    args = [
        "python3", "-m", "sglang.launch_server",
        "--model-path", model,
        "--served-model-name", served_name or model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--trust-remote-code",
        "--reasoning-parser", "qwen4",
        "--tool-call-parser", "qwen4",
        "--context-length", str(context_len),
        "--mem-fraction-static", str(mem_frac),
    ]

    if eff_mode == "baseline":
        # Stock unoptimized baseline: host-RAM PLE offload, Triton GDN, BF16 QSA indexer, no spec decode
        args += [
            "--ple-offload-embedding",
            "--disable-radix-cache",
        ]
        return args

    # Lossless kernel & placement optimizations (hardware-capability gated)
    if profile.get("supports_flashinfer_gdn", False):
        args += [
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16",
        ]

    if profile.get("supports_fp8_indexer", False):
        args += ["--qsa-indexer-dtype", "fp8_e4m3"]

    if ple == "gpu":
        args += ["--no-ple-offload-embedding"]
    elif ple == "file":
        args += ["--ple-offload-embedding", "--ple-offload-backend", "file"]
    else:
        args += ["--ple-offload-embedding"]

    args += ["--chunked-prefill-size", str(chunk_size)]

    if eff_mode == "mtp":
        args += [
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
        ]
    elif eff_mode == "dflash2":
        args += [
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", draft_model,
            "--speculative-num-draft-tokens", "8",
            "--speculative-draft-kv-cache-dtype", "bf16",
            "--speculative-use-block-verification",
        ]

    return args


def build_vllm_args(mode: str, profile: dict, model: str, port: int, context_len: int,
                    mem_frac_override: float | None = None) -> list[str]:
    eff_mode = "mtp" if mode == "auto" else mode
    mem_frac = mem_frac_override if mem_frac_override is not None else profile.get("mem_fraction_static", 0.80)
    args = [
        "vllm", "serve", model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--trust-remote-code",
        "--tensor-parallel-size", "1",
        "--max-model-len", str(context_len),
        "--gpu-memory-utilization", str(mem_frac),
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen4",
        "--reasoning-parser", "qwen4",
    ]
    if eff_mode == "baseline":
        return args

    args += [
        "--enable-prefix-caching",
        "--kv-cache-dtype", "nvfp4",
    ]
    if profile.get("supports_fp8_indexer", False):
        args += ["--attention-config.indexer_kv_dtype", "fp8"]

    if eff_mode == "mtp":
        args += [
            "--speculative-config",
            '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}',
        ]
    return args


def stop_existing(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for_ready(port: int, timeout_s: int = 900) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        # Check if container died
        ps = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME],
            capture_output=True, text=True,
        )
        if ps.returncode != 0 or ps.stdout.strip() != "true":
            print("\n[ERROR] Container stopped unexpectedly. Last 40 log lines:", file=sys.stderr)
            subprocess.run(["docker", "logs", "--tail", "40", CONTAINER_NAME])
            return False
        time.sleep(3)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Qwen4-35B-A3B launcher")
    ap.add_argument("--engine", choices=["sglang", "vllm"], default="sglang")
    ap.add_argument("--mode", choices=["auto", "baseline", "fast-kernels", "mtp", "dflash2"], default="auto")
    ap.add_argument("--model", default=None, help="Override HF model ID (default: auto from hardware)")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--context-length", type=int, default=65536)
    ap.add_argument("--ple", choices=["gpu", "host_ram", "file"], default=None)
    ap.add_argument("--mem-fraction-static", type=float, default=None)
    ap.add_argument("--hf-cache", default=default_hf_cache())
    ap.add_argument("--dry-run", action="store_true", help="Print command without launching")
    ap.add_argument("--stop", action="store_true", help="Stop running container and exit")
    ap.add_argument("--wait", action="store_true", help="Block until /v1/models responds 200")
    args = ap.parse_args()

    if args.stop:
        stop_existing(CONTAINER_NAME)
        print(f"Stopped {CONTAINER_NAME}.")
        return

    hw = detect_hardware()
    profile = select_profile(hw)
    model = args.model or profile["checkpoint"]
    local_model = resolve_local_snapshot(args.hf_cache, model)
    effective_model = local_model or model
    draft_repo = "RadixArk/Qwen4-35B-A3B-Dflash2"
    effective_draft = resolve_local_snapshot(args.hf_cache, draft_repo) or draft_repo
    offline = "1" if local_model else "0"

    if args.engine == "vllm":
        image = VLLM_IMAGE
        inner_cmd = build_vllm_args(
            mode=args.mode,
            profile=profile,
            model=effective_model,
            port=args.port,
            context_len=args.context_length,
            mem_frac_override=args.mem_fraction_static,
        )
        extra_env = ["-e", "VLLM_USE_RUST_FRONTEND=1"] if args.mode != "baseline" else []
    else:
        image = SGLANG_IMAGE
        inner_cmd = build_sglang_args(
            mode=args.mode,
            profile=profile,
            model=effective_model,
            port=args.port,
            context_len=args.context_length,
            ple_override=args.ple,
            mem_frac_override=args.mem_fraction_static,
            draft_model=effective_draft,
            served_name=model,
        )
        extra_env = []

    docker_cmd = [
        "docker", "run", "-d",
        "--name", CONTAINER_NAME,
        "--gpus", "all",
        "--ipc=host",
        "--shm-size", "16g",
        "-p", f"{args.port}:{args.port}",
        "-v", f"{args.hf_cache}:/root/.cache/huggingface",
        "-e", "HF_HOME=/root/.cache/huggingface",
        "-e", f"HF_HUB_OFFLINE={offline}",
    ] + extra_env + [image] + inner_cmd

    print(f"[Profile] engine={args.engine} | tier={profile['tier']} | mode={args.mode} | model={model}")
    print(f"[Reason]  {profile['reason']}")
    print("[Command]", " ".join(docker_cmd))

    if args.dry_run:
        return

    stop_existing(CONTAINER_NAME)
    t0 = time.time()
    subprocess.check_call(docker_cmd)
    if args.wait:
        print(f"Waiting for server on http://127.0.0.1:{args.port}/v1/models ...", flush=True)
        if wait_for_ready(args.port):
            print(f"Server READY in {time.time() - t0:.1f}s!")
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
