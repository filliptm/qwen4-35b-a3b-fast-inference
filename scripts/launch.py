#!/usr/bin/env python3
"""Universal hardware-agnostic launcher for Qwen4-35B-A3B inference.

Automatically detects GPU VRAM, compute capability (SM), host RAM, and
available runtimes via detect_hardware.py, then launches SGLang, vLLM, or
native llama.cpp with lossless optimizations tuned to the host and workload.

Workloads (--workload):
  interactive  Lowest 1x-4x latency & highest decode tok/s (DFlash2 + tuned CUDA graphs)
  balanced     Zero-extra-download all-rounder (built-in MTP + 8K chunked prefill)
  throughput   Best 12K+ prefill & 8x-32x concurrency (MTP + 16K chunked prefill + larger batch graphs)

Fast Startup on Windows (--fast-cache):
  Mounts a Docker named ext4 volume (`qwen4-hf-cache`) instead of a Windows
  NTFS->WSL2 9P bind mount, cutting cold weight-load times from ~9 min to ~25s.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from detect_hardware import detect_hardware, find_llama_server, select_profile

SGLANG_IMAGE = os.environ.get("QWEN4_SGLANG_IMAGE", "lmsysorg/sglang:qwen4")
VLLM_IMAGE = os.environ.get("QWEN4_VLLM_IMAGE", "vllm/vllm-openai:qwen4")
CONTAINER_NAME = os.environ.get("QWEN4_CONTAINER_NAME", "qwen4-server")
FAST_CACHE_VOLUME = os.environ.get("QWEN4_FAST_CACHE_VOLUME", "qwen4-hf-cache")


def default_hf_cache() -> str:
    env_cache = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return env_cache
    return str(Path.home() / ".cache" / "huggingface")


def docker_volume_exists(vol: str) -> bool:
    p = subprocess.run(["docker", "volume", "inspect", vol], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return p.returncode == 0


def resolve_volume_snapshot(vol: str, repo_id: str) -> str | None:
    """Resolve a complete local HF snapshot inside a Docker named ext4 volume."""
    folder = "models--" + repo_id.replace("/", "--")
    cmd = [
        "docker", "run", "--rm", "-v", f"{vol}:/cache:ro", "alpine", "sh", "-c",
        f'for d in /cache/hub/{folder}/snapshots/*; do '
        f'  if [ -d "$d" ] && ls "$d"/*.safetensors >/dev/null 2>&1; then echo "/root/.cache/huggingface/hub/{folder}/snapshots/$(basename "$d")"; exit 0; fi; '
        f'done'
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout.strip()
    return out if out else None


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


def sync_fast_cache(hf_cache: str, vol: str) -> None:
    print(f"[FastCache] Syncing Qwen4 snapshots from {hf_cache} -> Docker ext4 volume '{vol}' ...", flush=True)
    subprocess.check_call(["docker", "volume", "create", vol], stdout=subprocess.DEVNULL)
    subprocess.check_call([
        "docker", "run", "--rm",
        "-v", f"{hf_cache}:/src:ro",
        "-v", f"{vol}:/dst",
        "alpine", "sh", "-c",
        "mkdir -p /dst/hub && for d in /src/hub/models--*Qwen4*; do [ -e \"$d\" ] && cp -ru \"$d\" /dst/hub/; done && du -sh /dst/hub/*",
    ])
    print("[FastCache] Sync complete.")


def build_sglang_args(
    mode: str,
    profile: dict,
    model: str,
    port: int,
    context_len: int,
    ple_override: str | None = None,
    mem_frac_override: float | None = None,
    draft_model: str = "RadixArk/Qwen4-35B-A3B-Dflash2",
    served_name: str | None = None,
    kv_cache_dtype: str | None = None,
    chunked_prefill_override: int | None = None,
    draft_tokens_override: int | None = None,
    mtp_steps_override: int | None = None,
    cuda_graph_max_bs: int | None = None,
    moe_runner_backend: str | None = None,
    fp4_gemm_backend: str | None = None,
    prefill_attention_backend: str | None = None,
    draft_kv_cache_dtype: str | None = None,
    enable_torch_compile: bool = False,
    torch_compile_max_bs: int | None = None,
) -> list[str]:
    eff_mode = profile.get("speculative_mode", "mtp") if mode == "auto" else mode
    mem_frac = mem_frac_override if mem_frac_override is not None else profile.get("mem_fraction_static", 0.80)
    ple = ple_override or profile.get("ple_placement", "host_ram")
    chunk_size = chunked_prefill_override or profile.get("chunked_prefill_size", 8192)
    kv_dtype = kv_cache_dtype or profile.get("kv_cache_dtype", "auto")
    cg_bs = cuda_graph_max_bs or profile.get("cuda_graph_max_bs")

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
        args += [
            "--ple-offload-embedding",
            "--disable-radix-cache",
        ]
        return args

    if profile.get("supports_flashinfer_gdn", False):
        args += [
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16",
        ]

    if profile.get("supports_fp8_indexer", False):
        args += ["--qsa-indexer-dtype", "fp8_e4m3"]

    if kv_dtype and kv_dtype != "auto":
        args += ["--kv-cache-dtype", kv_dtype]

    if ple == "gpu":
        args += ["--no-ple-offload-embedding"]
    elif ple == "file":
        args += ["--ple-offload-embedding", "--ple-offload-backend", "file"]
    else:
        args += ["--ple-offload-embedding"]

    args += ["--chunked-prefill-size", str(chunk_size)]
    if cg_bs:
        args += ["--cuda-graph-max-bs-decode", str(cg_bs)]

    moe_be = moe_runner_backend or profile.get("moe_runner_backend")
    fp4_be = fp4_gemm_backend or profile.get("fp4_gemm_backend")
    if moe_be and moe_be != "auto":
        args += ["--moe-runner-backend", moe_be]
    if fp4_be and fp4_be != "auto":
        args += ["--fp4-gemm-backend", fp4_be]
    if prefill_attention_backend and prefill_attention_backend != "auto":
        args += ["--prefill-attention-backend", prefill_attention_backend]
    if enable_torch_compile:
        args += ["--enable-torch-compile"]
        if torch_compile_max_bs:
            args += ["--torch-compile-max-bs", str(torch_compile_max_bs)]

    if eff_mode == "mtp":
        steps = mtp_steps_override or profile.get("mtp_num_steps", 3)
        dtok = draft_tokens_override or profile.get("mtp_draft_tokens", steps + 1)
        args += [
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", str(steps),
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", str(dtok),
        ]
    elif eff_mode == "dflash2":
        dtok = draft_tokens_override or profile.get("dflash2_draft_tokens", 8)
        dkv = draft_kv_cache_dtype or profile.get("draft_kv_cache_dtype", "bf16")
        args += [
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", draft_model,
            "--speculative-num-draft-tokens", str(dtok),
            "--speculative-draft-kv-cache-dtype", dkv,
            "--speculative-use-block-verification",
        ]

    return args


def build_vllm_args(
    mode: str,
    profile: dict,
    model: str,
    port: int,
    context_len: int,
    mem_frac_override: float | None = None,
    served_name: str | None = None,
    kv_cache_dtype: str | None = None,
    draft_tokens_override: int | None = None,
) -> list[str]:
    eff_mode = "mtp" if mode in ("auto", "dflash2") else mode
    mem_frac = mem_frac_override if mem_frac_override is not None else profile.get("mem_fraction_static", 0.80)
    kv_dtype = kv_cache_dtype if (kv_cache_dtype and kv_cache_dtype != "auto") else "nvfp4"

    args = [
        "--model", model,
        "--served-model-name", served_name or model,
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
        "--kv-cache-dtype", kv_dtype,
        "--disable-flashinfer-autotune",
    ]
    if profile.get("supports_fp8_indexer", False):
        args += ["--attention-config.indexer_kv_dtype", "fp8"]

    if eff_mode == "mtp":
        ntok = draft_tokens_override or 3
        args += [
            "--speculative-config",
            f'{{"method":"mtp","num_speculative_tokens":{ntok},"index_share_for_mtp_iteration":true}}',
        ]
    return args


GSQ_RCO_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
GSQ_RCO_QUANTS = ("IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S")


def prepare_gsq_rco_paths(hf_cache: str, quant: str, ngram_dtype: str = "bf16", dry_run: bool = False) -> tuple[Path, Path, Path]:
    """Resolve (and optionally download/link) ISTA-DASLab GSQ-RCO split GGUF + shared n-gram table.

    Layout required by llama.cpp Qwen4 support:
      - Qwen4-35B-A3B-GSQ-RCO-<QUANT>-00001-of-00002.gguf  (quantized weights + embedded Q4_K MTP)
      - Qwen4-35B-A3B-GSQ-RCO-<QUANT>-00002-of-00002.gguf  (link/copy of ngram/Qwen4-35B-A3B-ngram-<BF16|Q8_0>.gguf)
    """
    ngram_tag = "BF16" if ngram_dtype.lower() == "bf16" else "Q8_0"
    gguf_dir = Path(hf_cache) / "gsq-rco-gguf"
    shard1 = gguf_dir / f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00001-of-00002.gguf"
    ngram_file = gguf_dir / "ngram" / f"Qwen4-35B-A3B-ngram-{ngram_tag}.gguf"
    shard2 = gguf_dir / f"Qwen4-35B-A3B-GSQ-RCO-{quant}-00002-of-00002.gguf"

    if not dry_run:
        from huggingface_hub import hf_hub_download

        gguf_dir.mkdir(parents=True, exist_ok=True)
        if not shard1.exists():
            print(f"[GSQ-RCO] Downloading {shard1.name} from {GSQ_RCO_REPO} ...", flush=True)
            hf_hub_download(repo_id=GSQ_RCO_REPO, filename=shard1.name, local_dir=str(gguf_dir))
        if not ngram_file.exists():
            print(f"[GSQ-RCO] Downloading ngram/{ngram_file.name} from {GSQ_RCO_REPO} ...", flush=True)
            hf_hub_download(repo_id=GSQ_RCO_REPO, filename=f"ngram/{ngram_file.name}", local_dir=str(gguf_dir))
        if not shard2.exists():
            try:
                shard2.symlink_to(ngram_file)
            except OSError:
                os.link(ngram_file, shard2)
    return shard1, shard2, ngram_file


def build_llamacpp_args(
    profile: dict,
    model_hf_or_path: str,
    port: int,
    context_len: int,
    llama_bin: str,
    mtp_draft_n: int = 3,
    enable_mtp: bool = True,
) -> list[str]:
    args = [
        llama_bin,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--ctx-size", str(context_len),
        "--n-gpu-layers", "99",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--lazy-mode", "auto",
        "--jinja",
    ]
    if enable_mtp:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_draft_n)]

    if model_hf_or_path.endswith(".gguf") or Path(model_hf_or_path).exists():
        args += ["-m", model_hf_or_path]
    else:
        args += ["-hf", model_hf_or_path]
    return args


def stop_existing(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_for_ready(port: int, timeout_s: int = 900, is_docker: bool = True) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        if is_docker:
            ps = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER_NAME],
                capture_output=True, text=True,
            )
            if ps.returncode != 0 or ps.stdout.strip() != "true":
                print("\n[ERROR] Container stopped unexpectedly. Last 40 log lines:", file=sys.stderr)
                subprocess.run(["docker", "logs", "--tail", "40", CONTAINER_NAME])
                return False
        time.sleep(2)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Qwen4-35B-A3B launcher")
    ap.add_argument("--engine", choices=["auto", "sglang", "vllm", "llamacpp"], default="auto")
    ap.add_argument("--workload", choices=["interactive", "balanced", "throughput"], default="balanced")
    ap.add_argument("--mode", choices=["auto", "baseline", "fast-kernels", "mtp", "dflash2"], default="auto")
    ap.add_argument("--model", default=None, help="Override HF model ID or local GGUF path")
    ap.add_argument("--allow-nvfp4", action="store_true", help="Opt-in to NVFP4 on SM100/SM120 GPUs")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--context-length", type=int, default=65536)
    ap.add_argument("--ple", choices=["gpu", "host_ram", "file"], default=None)
    ap.add_argument("--kv-cache-dtype", default=None, help="e.g. auto, fp8_e5m2, fp4_e4m3_block16, bf16, nvfp4")
    ap.add_argument("--chunked-prefill-size", type=int, default=None)
    ap.add_argument("--draft-tokens", type=int, default=None)
    ap.add_argument("--mtp-steps", type=int, default=None)
    ap.add_argument("--cuda-graph-max-bs", type=int, default=None)
    ap.add_argument("--moe-runner-backend", default=None, help="e.g. auto, marlin, flashinfer_cutlass, flashinfer_cutedsl")
    ap.add_argument("--fp4-gemm-backend", default=None, help="e.g. auto, marlin, flashinfer_cutlass, flashinfer_cutedsl, flashinfer_cudnn")
    ap.add_argument("--prefill-attention-backend", default=None, help="e.g. auto, flashinfer, fa4, qsa")
    ap.add_argument("--draft-kv-cache-dtype", default=None, help="e.g. bf16, fp8_e5m2, fp8_e4m3")
    ap.add_argument("--enable-torch-compile", action="store_true", help="Enable torch.compile fusion for decode")
    ap.add_argument("--torch-compile-max-bs", type=int, default=None)
    ap.add_argument("--gguf-quant", choices=list(GSQ_RCO_QUANTS), default=None, help="GSQ-RCO GGUF quant for --engine llamacpp (IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S)")
    ap.add_argument("--ngram-dtype", choices=["bf16", "q8_0"], default=None, help="Shared 20B n-gram PLE table precision for GSQ-RCO GGUF (bf16=41GB, q8_0=22GB)")
    ap.add_argument("--mem-fraction-static", type=float, default=None)
    ap.add_argument("--hf-cache", default=default_hf_cache())
    ap.add_argument("--fast-cache", action="store_true", help="Use Docker ext4 volume (qwen4-hf-cache) for ~25s startup on Windows")
    ap.add_argument("--sync-fast-cache", action="store_true", help="Sync --hf-cache into Docker ext4 volume and exit")
    ap.add_argument("--dry-run", action="store_true", help="Print command without launching")
    ap.add_argument("--stop", action="store_true", help="Stop running container and exit")
    ap.add_argument("--wait", action="store_true", help="Block until /v1/models responds 200")
    args = ap.parse_args()

    if args.sync_fast_cache:
        sync_fast_cache(args.hf_cache, FAST_CACHE_VOLUME)
        return

    if args.stop:
        stop_existing(CONTAINER_NAME)
        print(f"Stopped {CONTAINER_NAME}.")
        return

    if not args.dry_run and args.engine != "llamacpp":
        # Stop any running qwen4-server BEFORE probing free VRAM so tier selection sees true free VRAM
        stop_existing(CONTAINER_NAME)
        time.sleep(2)

    hw = detect_hardware()
    profile = select_profile(
        hw,
        workload=args.workload,
        allow_nvfp4=args.allow_nvfp4,
        ignore_current_vram_usage=args.dry_run,
    )
    engine = profile["engine"] if args.engine == "auto" else args.engine
    model = args.model or profile["checkpoint"]

    if engine == "llamacpp":
        llama_bin = hw.llamacpp_path or find_llama_server() or "llama-server"
        gguf_spec = args.model or profile.get("checkpoint", f"{GSQ_RCO_REPO}:IQ3_XXS")
        ngram_dt = args.ngram_dtype or profile.get("ngram_dtype", "bf16")
        use_gsq = (args.gguf_quant is not None) or (GSQ_RCO_REPO in gguf_spec)

        if use_gsq:
            quant = args.gguf_quant or (gguf_spec.split(":", 1)[1] if ":" in gguf_spec else profile.get("gguf_quant", "IQ3_XXS"))
            shard1, shard2, ngram_file = prepare_gsq_rco_paths(args.hf_cache, quant, ngram_dt, dry_run=args.dry_run)
            model_arg = str(shard1)
            display_model = f"{GSQ_RCO_REPO}:{quant} (ngram={ngram_dt.upper()})"
        else:
            model_arg = gguf_spec
            display_model = gguf_spec

        mtp_n = args.draft_tokens or 3
        cmd = build_llamacpp_args(
            profile=profile,
            model_hf_or_path=model_arg,
            port=args.port,
            context_len=args.context_length,
            llama_bin=llama_bin,
            mtp_draft_n=mtp_n,
            enable_mtp=(args.mode != "baseline"),
        )
        print(f"[Profile] engine=llamacpp | tier={profile['tier']} | workload={args.workload} | model={display_model}")
        if use_gsq:
            print(f"[GSQ-RCO] shard1={shard1} | shard2->{ngram_file.name} (0 VRAM, mmap in RAM via --lazy-mode auto)")
        print("[Command]", " ".join(cmd))
        if args.dry_run:
            return
        subprocess.Popen(cmd)
        if args.wait:
            if not wait_for_ready(args.port, is_docker=False):
                sys.exit(1)
        return

    # Auto-enable fast ext4 volume on Windows if it already exists
    use_fast_vol = args.fast_cache or (platform.system() == "Windows" and docker_volume_exists(FAST_CACHE_VOLUME))
    draft_repo = "RadixArk/Qwen4-35B-A3B-Dflash2"

    if use_fast_vol:
        mount_spec = f"{FAST_CACHE_VOLUME}:/root/.cache/huggingface"
        local_model = resolve_volume_snapshot(FAST_CACHE_VOLUME, model)
        effective_draft = resolve_volume_snapshot(FAST_CACHE_VOLUME, draft_repo) or draft_repo
    else:
        mount_spec = f"{args.hf_cache}:/root/.cache/huggingface"
        local_model = resolve_local_snapshot(args.hf_cache, model)
        effective_draft = resolve_local_snapshot(args.hf_cache, draft_repo) or draft_repo

    effective_model = local_model or model
    offline = "1" if local_model else "0"

    if engine == "vllm":
        image = VLLM_IMAGE
        inner_cmd = build_vllm_args(
            mode=args.mode,
            profile=profile,
            model=effective_model,
            port=args.port,
            context_len=args.context_length,
            mem_frac_override=args.mem_fraction_static,
            served_name=model,
            kv_cache_dtype=args.kv_cache_dtype,
            draft_tokens_override=args.draft_tokens,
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
            kv_cache_dtype=args.kv_cache_dtype,
            chunked_prefill_override=args.chunked_prefill_size,
            draft_tokens_override=args.draft_tokens,
            mtp_steps_override=args.mtp_steps,
            cuda_graph_max_bs=args.cuda_graph_max_bs,
            moe_runner_backend=args.moe_runner_backend,
            fp4_gemm_backend=args.fp4_gemm_backend,
            prefill_attention_backend=args.prefill_attention_backend,
            draft_kv_cache_dtype=args.draft_kv_cache_dtype,
            enable_torch_compile=args.enable_torch_compile,
            torch_compile_max_bs=args.torch_compile_max_bs,
        )
        extra_env = []

    docker_cmd = [
        "docker", "run", "-d",
        "--name", CONTAINER_NAME,
        "--gpus", "all",
        "--ipc=host",
        "--shm-size", "16g",
        "-p", f"{args.port}:{args.port}",
        "-v", mount_spec,
        "-v", "qwen4-jit-cache:/root/.cache/sglang",
        "-v", "qwen4-flashinfer-cache:/root/.cache/flashinfer",
        "-v", "qwen4-torch-cache:/tmp/torchinductor_root",
        "-e", "HF_HOME=/root/.cache/huggingface",
        "-e", f"HF_HUB_OFFLINE={offline}",
    ] + extra_env + [image] + inner_cmd

    cache_label = f"ext4-volume:{FAST_CACHE_VOLUME}" if use_fast_vol else f"host-bind:{args.hf_cache}"
    print(f"[Profile] engine={engine} | tier={profile['tier']} | workload={args.workload} | mode={args.mode} | model={model} | cache={cache_label}")
    print(f"[Reason]  {profile['reason']}")
    print("[Command]", " ".join(docker_cmd))

    if args.dry_run:
        return

    stop_existing(CONTAINER_NAME)
    t0 = time.time()
    subprocess.check_call(docker_cmd)
    if args.wait:
        print(f"Waiting for server on http://127.0.0.1:{args.port}/v1/models ...", flush=True)
        if wait_for_ready(args.port, is_docker=True):
            print(f"Server READY in {time.time() - t0:.1f}s!")
        else:
            sys.exit(1)


if __name__ == "__main__":
    main()
