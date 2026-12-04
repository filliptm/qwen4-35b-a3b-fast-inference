#!/usr/bin/env python3
"""Hardware-agnostic autotuner for Qwen4-35B-A3B.

Probes valid MoE runner & FP4 GEMM backends, DFlash2 draft lengths, draft KV
dtypes, chunked prefill sizes, and cross-engine (SGLang vs vLLM) performance on
the host GPU without hardcoding any machine. Writes the winning local profile
to results/autotuned_profile.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from detect_hardware import detect_hardware, select_profile

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent


def default_candidates(hw, profile: dict, include_vllm: bool = False) -> list[dict]:
    """Generate hardware-appropriate candidate sweeps gated by GPU SM & VRAM."""
    ple = profile.get("ple_placement", "host_ram")
    sm = hw.gpus[0].sm if hw.gpus else 0
    supports_nvfp4 = profile.get("supports_nvfp4", False)
    cands: list[dict] = []

    if supports_nvfp4:
        # Blackwell SM100/SM120 NVFP4 candidates: sweep MoE/FP4 backends & DFlash2 draft lengths
        moe_pairs = [
            ("fi_cutlass", "flashinfer_cutlass", "flashinfer_cutlass"),
            ("marlin_cutlass", "marlin", "flashinfer_cutlass"),
        ]
        if 100 <= sm < 120:
            # SM100/103/107 datacenter Blackwell supports trtllm cubins
            moe_pairs.append(("fi_trtllm", "flashinfer_trtllm", "flashinfer_trtllm"))

        for tag, moe_be, fp4_be in moe_pairs:
            cands.append({
                "name": f"nvfp4_dflash2_{tag}_d8",
                "engine": "sglang",
                "workload": "interactive",
                "mode": "dflash2",
                "allow_nvfp4": True,
                "moe_runner_backend": moe_be,
                "fp4_gemm_backend": fp4_be,
                "draft_tokens": 8,
                "draft_kv_cache_dtype": "bf16",
                "chunked_prefill_size": 8192,
                "kv_cache_dtype": "auto",
                "cuda_graph_max_bs": 16,
            })

        # Sweep DFlash2 draft lengths & FP8 draft KV on flashinfer_cutlass
        for dtok, dkv in [(4, "bf16"), (12, "bf16"), (8, "fp8_e5m2")]:
            cands.append({
                "name": f"nvfp4_dflash2_fi_cutlass_d{dtok}_{dkv}",
                "engine": "sglang",
                "workload": "interactive",
                "mode": "dflash2",
                "allow_nvfp4": True,
                "moe_runner_backend": "flashinfer_cutlass",
                "fp4_gemm_backend": "flashinfer_cutlass",
                "draft_tokens": dtok,
                "draft_kv_cache_dtype": dkv,
                "chunked_prefill_size": 8192,
                "kv_cache_dtype": "auto",
                "cuda_graph_max_bs": 16,
            })

    # Universal FP8 candidates (SM89+: Ada, Hopper, Blackwell)
    cands.append({
        "name": "fp8_dflash2_d8_fp8kv",
        "engine": "sglang",
        "workload": "interactive",
        "mode": "dflash2",
        "allow_nvfp4": False,
        "draft_tokens": 8,
        "draft_kv_cache_dtype": "bf16",
        "chunked_prefill_size": 16384 if ple == "gpu" else 8192,
        "kv_cache_dtype": "fp8_e5m2",
        "cuda_graph_max_bs": 16,
    })
    cands.append({
        "name": "fp8_mtp_throughput_fp8kv",
        "engine": "sglang",
        "workload": "throughput",
        "mode": "mtp",
        "allow_nvfp4": False,
        "mtp_steps": 3,
        "draft_tokens": 4,
        "chunked_prefill_size": 16384 if ple == "gpu" else 8192,
        "kv_cache_dtype": "fp8_e5m2",
        "cuda_graph_max_bs": 64,
    })

    if include_vllm:
        cands.append({
            "name": "vllm_mtp_best",
            "engine": "vllm",
            "workload": "balanced",
            "mode": "mtp",
            "allow_nvfp4": supports_nvfp4,
            "chunked_prefill_size": 8192,
            "kv_cache_dtype": "nvfp4",
        })

    return cands


def run_candidate(cand: dict, out_dir: Path, port: int, fast_cache: bool, run_eval: bool) -> dict | None:
    name = cand["name"]
    launch_cmd = [
        sys.executable, str(SCRIPTS_DIR / "launch.py"),
        "--engine", cand.get("engine", "sglang"),
        "--workload", cand["workload"],
        "--mode", cand["mode"],
        "--port", str(port),
        "--chunked-prefill-size", str(cand.get("chunked_prefill_size", 8192)),
        "--kv-cache-dtype", cand.get("kv_cache_dtype", "auto"),
        "--wait",
    ]
    if cand.get("allow_nvfp4"):
        launch_cmd.append("--allow-nvfp4")
    if cand.get("cuda_graph_max_bs"):
        launch_cmd += ["--cuda-graph-max-bs", str(cand["cuda_graph_max_bs"])]
    if cand.get("moe_runner_backend"):
        launch_cmd += ["--moe-runner-backend", cand["moe_runner_backend"]]
    if cand.get("fp4_gemm_backend"):
        launch_cmd += ["--fp4-gemm-backend", cand["fp4_gemm_backend"]]
    if cand.get("draft_tokens"):
        launch_cmd += ["--draft-tokens", str(cand["draft_tokens"])]
    if cand.get("draft_kv_cache_dtype"):
        launch_cmd += ["--draft-kv-cache-dtype", cand["draft_kv_cache_dtype"]]
    if cand.get("mtp_steps"):
        launch_cmd += ["--mtp-steps", str(cand["mtp_steps"])]
    if fast_cache:
        launch_cmd.append("--fast-cache")

    print(f"\n=== [Autotune] Launching candidate: {name} ===", flush=True)
    t0 = time.time()
    p = subprocess.run(launch_cmd)
    startup_s = round(time.time() - t0, 1)
    if p.returncode != 0:
        print(f"[Autotune] Candidate {name} unsupported or failed to start (rc={p.returncode}); skipping.", flush=True)
        return None

    bench_path = out_dir / f"autotune_{name}_bench.json"
    b = subprocess.run([
        sys.executable, str(SCRIPTS_DIR / "benchmark.py"),
        "--base-url", f"http://127.0.0.1:{port}/v1",
        "--label", name,
        "--output", str(bench_path),
    ])
    if b.returncode != 0 or not bench_path.exists():
        print(f"[Autotune] Benchmark failed for {name}.", flush=True)
        return None

    report = json.loads(bench_path.read_text(encoding="utf-8"))
    eval_summary = None
    if run_eval:
        eval_path = out_dir / f"autotune_{name}_eval.json"
        e = subprocess.run([
            sys.executable, str(SCRIPTS_DIR / "eval_quality.py"),
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--label", name,
            "--output", str(eval_path),
        ])
        if e.returncode == 0 and eval_path.exists():
            er = json.loads(eval_path.read_text(encoding="utf-8"))
            eval_summary = {"passed": er["total_passed"], "total": er["total_tasks"], "pct": er["pass_rate_pct"]}

    return {
        "candidate": cand,
        "startup_s": startup_s,
        "summary": report["summary"],
        "eval": eval_summary,
        "bench_file": str(bench_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Qwen4-35B-A3B autotuner")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--fast-cache", action="store_true")
    ap.add_argument("--include-vllm", action="store_true")
    ap.add_argument("--quality-gate", action="store_true", help="Run 17-task eval on every candidate")
    ap.add_argument("--output", default=str(ROOT_DIR / "results" / "autotuned_profile.json"))
    args = ap.parse_args()

    hw = detect_hardware()
    profile = select_profile(hw)
    cands = default_candidates(hw, profile, include_vllm=args.include_vllm)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for cand in cands:
        res = run_candidate(cand, out_path.parent, args.port, args.fast_cache, args.quality_gate)
        if res:
            results.append(res)

    if not results:
        print("[Autotune] No candidates succeeded.", file=sys.stderr)
        sys.exit(1)

    eligible = [r for r in results if not args.quality_gate or (r["eval"] and r["eval"]["pct"] == 100.0)] or results
    best_interactive = max(eligible, key=lambda r: r["summary"]["single_decode_tok_s_median"])
    best_throughput = max(eligible, key=lambda r: r["summary"]["c8_aggregate_tok_s"])
    best_prefill = max(eligible, key=lambda r: r["summary"]["long_8k_prefill_tok_s"])
    best_warm_ttft = min(eligible, key=lambda r: r["summary"]["prefix_4k_warm_ttft_ms"])

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": hw.gpus[0].name if hw.gpus else "CPU",
        "sm": hw.gpus[0].sm if hw.gpus else 0,
        "tier": profile["tier"],
        "winners": {
            "interactive_1x": {
                "name": best_interactive["candidate"]["name"],
                "single_decode_tok_s": best_interactive["summary"]["single_decode_tok_s_median"],
                "candidate": best_interactive["candidate"],
            },
            "throughput_8x": {
                "name": best_throughput["candidate"]["name"],
                "c8_aggregate_tok_s": best_throughput["summary"]["c8_aggregate_tok_s"],
                "candidate": best_throughput["candidate"],
            },
            "prefill_12k": {
                "name": best_prefill["candidate"]["name"],
                "long_8k_prefill_tok_s": best_prefill["summary"]["long_8k_prefill_tok_s"],
                "candidate": best_prefill["candidate"],
            },
            "warm_ttft_4k": {
                "name": best_warm_ttft["candidate"]["name"],
                "prefix_4k_warm_ttft_ms": best_warm_ttft["summary"]["prefix_4k_warm_ttft_ms"],
                "candidate": best_warm_ttft["candidate"],
            },
        },
        "all_runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Autotune] Saved winning local profile -> {out_path}")
    print(json.dumps(payload["winners"], indent=2))


if __name__ == "__main__":
    main()
