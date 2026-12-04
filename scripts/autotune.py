#!/usr/bin/env python3
"""Hardware-agnostic autotuner for Qwen4-35B-A3B.

Sweeps lossless inference parameters (workload mode, draft length, chunked
prefill size, KV cache dtype, CUDA-graph batch buckets) on the current machine,
measures 1-stream decode, 12.6K prefill, and 8x concurrent throughput for each
candidate, and writes the winning local profile to results/autotuned_profile.json.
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


def default_candidates(profile: dict) -> list[dict]:
    """Generate hardware-appropriate candidate sweeps without hardcoding any GPU."""
    ple = profile.get("ple_placement", "host_ram")
    cands = [
        {
            "name": "interactive_dflash2_d8_auto_kv",
            "workload": "interactive",
            "mode": "dflash2",
            "draft_tokens": 8,
            "chunked_prefill_size": 8192,
            "kv_cache_dtype": "auto",
            "cuda_graph_max_bs": 16,
        },
        {
            "name": "interactive_dflash2_d12_fp8_kv",
            "workload": "interactive",
            "mode": "dflash2",
            "draft_tokens": 12,
            "chunked_prefill_size": 16384 if ple == "gpu" else 8192,
            "kv_cache_dtype": "fp8_e5m2",
            "cuda_graph_max_bs": 16,
        },
        {
            "name": "throughput_mtp_s3_cp16k_fp8_kv",
            "workload": "throughput",
            "mode": "mtp",
            "mtp_steps": 3,
            "draft_tokens": 4,
            "chunked_prefill_size": 16384 if ple == "gpu" else 8192,
            "kv_cache_dtype": "fp8_e5m2",
            "cuda_graph_max_bs": 64,
        },
    ]
    return cands


def run_candidate(cand: dict, out_dir: Path, port: int, fast_cache: bool) -> dict | None:
    name = cand["name"]
    launch_cmd = [
        sys.executable, str(SCRIPTS_DIR / "launch.py"),
        "--engine", "sglang",
        "--workload", cand["workload"],
        "--mode", cand["mode"],
        "--port", str(port),
        "--chunked-prefill-size", str(cand["chunked_prefill_size"]),
        "--kv-cache-dtype", cand["kv_cache_dtype"],
        "--cuda-graph-max-bs", str(cand["cuda_graph_max_bs"]),
        "--wait",
    ]
    if "draft_tokens" in cand:
        launch_cmd += ["--draft-tokens", str(cand["draft_tokens"])]
    if "mtp_steps" in cand:
        launch_cmd += ["--mtp-steps", str(cand["mtp_steps"])]
    if fast_cache:
        launch_cmd.append("--fast-cache")

    print(f"\n=== [Autotune] Launching candidate: {name} ===", flush=True)
    t0 = time.time()
    p = subprocess.run(launch_cmd)
    startup_s = round(time.time() - t0, 1)
    if p.returncode != 0:
        print(f"[Autotune] Candidate {name} failed to start (rc={p.returncode}); skipping.", flush=True)
        return None

    bench_path = out_dir / f"autotune_{name}_bench.json"
    bench_cmd = [
        sys.executable, str(SCRIPTS_DIR / "benchmark.py"),
        "--base-url", f"http://127.0.0.1:{port}/v1",
        "--label", name,
        "--output", str(bench_path),
    ]
    b = subprocess.run(bench_cmd)
    if b.returncode != 0 or not bench_path.exists():
        print(f"[Autotune] Benchmark failed for {name}.", flush=True)
        return None

    report = json.loads(bench_path.read_text(encoding="utf-8"))
    return {
        "candidate": cand,
        "startup_s": startup_s,
        "summary": report["summary"],
        "bench_file": str(bench_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Hardware-agnostic Qwen4-35B-A3B autotuner")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--fast-cache", action="store_true")
    ap.add_argument("--output", default=str(ROOT_DIR / "results" / "autotuned_profile.json"))
    args = ap.parse_args()

    hw = detect_hardware()
    profile = select_profile(hw)
    cands = default_candidates(profile)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for cand in cands:
        res = run_candidate(cand, out_path.parent, args.port, args.fast_cache)
        if res:
            results.append(res)

    if not results:
        print("[Autotune] No candidates succeeded.", file=sys.stderr)
        sys.exit(1)

    best_interactive = max(results, key=lambda r: r["summary"]["single_decode_tok_s_median"])
    best_throughput = max(results, key=lambda r: r["summary"]["c8_aggregate_tok_s"])
    best_prefill = max(results, key=lambda r: r["summary"]["long_8k_prefill_tok_s"])

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": hw.gpus[0].name if hw.gpus else "CPU",
        "tier": profile["tier"],
        "winners": {
            "interactive": {
                "name": best_interactive["candidate"]["name"],
                "single_decode_tok_s": best_interactive["summary"]["single_decode_tok_s_median"],
                "candidate": best_interactive["candidate"],
            },
            "throughput": {
                "name": best_throughput["candidate"]["name"],
                "c8_aggregate_tok_s": best_throughput["summary"]["c8_aggregate_tok_s"],
                "candidate": best_throughput["candidate"],
            },
            "prefill": {
                "name": best_prefill["candidate"]["name"],
                "long_8k_prefill_tok_s": best_prefill["summary"]["long_8k_prefill_tok_s"],
                "candidate": best_prefill["candidate"],
            },
        },
        "all_runs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Autotune] Saved winning local profile -> {out_path}")
    print(json.dumps(payload["winners"], indent=2))


if __name__ == "__main__":
    main()
