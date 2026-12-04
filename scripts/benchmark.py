#!/usr/bin/env python3
"""Reproducible inference speed benchmark for Qwen4-35B-A3B.

Measures:
  1. Single-stream decode throughput (tok/s), TTFT, and TPOT (short prompt, 3 runs)
  2. Long-context prefill throughput (tok/s) & TTFT (~8K input tokens)
  3. Prefix-cache hit TTFT (repeated 4K system prompt)
  4. Multi-stream concurrent throughput (4x and 8x simultaneous streams)
  5. Steady-state & peak GPU VRAM + host RAM usage

Outputs a structured JSON report for apples-to-apples before/after comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


def get_gpu_mem_mib() -> tuple[float, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip().splitlines()[0]
        u, t = [float(x.strip()) for x in out.split(",")]
        return u, t
    except Exception:
        return 0.0, 0.0


def get_ram_used_gb() -> float:
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "$cs=Get-CimInstance Win32_ComputerSystem; $os=Get-CimInstance Win32_OperatingSystem; "
             "Write-Output ([math]::Round(($cs.TotalPhysicalMemory/1GB)-($os.FreePhysicalMemory/1MB),2))"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip()
        return float(out)
    except Exception:
        return 0.0


def make_filler_text(target_tokens: int) -> str:
    # ~1.35 tokens per word; deterministic structured technical prose
    unit = (
        "In distributed GPU inference systems, key-value cache paging, linear-attention recurrent states, "
        "sparse block indexing, and asynchronous host-to-device embedding prefetches interact closely with "
        "memory bandwidth, PCIe latency, and SM occupancy across heterogeneous hardware tiers. "
    )
    # ~35 tokens per unit
    reps = max(1, target_tokens // 35)
    return "\n".join(f"[Section {i:04d}] {unit}" for i in range(reps))


async def stream_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str = "off",
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": reasoning_effort != "off"},
    }
    if reasoning_effort != "off":
        payload["reasoning_effort"] = reasoning_effort

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    text_parts: list[str] = []

    async with client.stream("POST", f"{base_url}/chat/completions", json=payload, timeout=300.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    text_parts.append(piece)

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    decode_s = max(1e-6, t_end - (first_tok_t or t0))
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", chunks)
    # Decode tok/s excludes TTFT (prefill + first token)
    decode_tok_s = max(0, completion_tokens - 1) / decode_s if completion_tokens > 1 else completion_tokens / decode_s
    e2e_tok_s = completion_tokens / max(1e-6, total_s)
    prefill_tok_s = prompt_tokens / max(1e-6, ttft_s) if prompt_tokens else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(total_s, 3),
        "decode_tok_s": round(decode_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "tpot_ms": round((decode_s / max(1, completion_tokens - 1)) * 1000.0, 2),
    }


async def run_concurrent(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    concurrency: int,
    max_tokens: int = 256,
) -> dict[str, Any]:
    prompts = [
        f"Write a concise, well-structured technical explanation of topic #{i}: "
        f"how lock-free ring buffers and memory barriers work in systems programming. Include a small C++ example."
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    tasks = [
        stream_request(
            client, base_url, model,
            [{"role": "user", "content": p}],
            max_tokens=max_tokens, temperature=0.0, reasoning_effort="off",
        )
        for p in prompts
    ]
    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    total_out = sum(r["completion_tokens"] for r in results)
    ttfts = [r["ttft_ms"] for r in results]
    decs = [r["decode_tok_s"] for r in results]
    return {
        "concurrency": concurrency,
        "wall_s": round(wall_s, 3),
        "total_output_tokens": total_out,
        "aggregate_tok_s": round(total_out / max(1e-6, wall_s), 2),
        "mean_per_stream_tok_s": round(statistics.mean(decs), 2),
        "median_ttft_ms": round(statistics.median(ttfts), 2),
        "max_ttft_ms": round(max(ttfts), 2),
    }


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    async with httpx.AsyncClient() as client:
        # Auto-discover model id
        r = await client.get(f"{base_url}/models", timeout=15.0)
        r.raise_for_status()
        model = args.model or r.json()["data"][0]["id"]
        print(f"[Bench] Target: {base_url} | Model: {model} | Run: {args.label}", flush=True)

        # Warmup (2 requests so CUDA graphs / JIT kernels are fully warm)
        print("[Bench] Warmup...", flush=True)
        for _ in range(2):
            await stream_request(
                client, base_url, model,
                [{"role": "user", "content": "Count from 1 to 20 separated by commas."}],
                max_tokens=64, temperature=0.0, reasoning_effort="off",
            )

        vram_start, vram_total = get_gpu_mem_mib()
        vram_peak = vram_start

        # 1. Single-stream decode (3 runs, 512 tokens)
        print("[Bench] 1-stream decode (512 tok x 3)...", flush=True)
        short_prompt = (
            "Explain the mathematical and systems-level differences between standard multi-head attention, "
            "grouped-query attention, Gated DeltaNet linear attention, and sparse block-indexed attention. "
            "Cover time complexity, KV-cache memory scaling, and hardware utilization in detail."
        )
        single_runs = []
        for i in range(3):
            res = await stream_request(
                client, base_url, model,
                [{"role": "user", "content": short_prompt}],
                max_tokens=512, temperature=0.0, reasoning_effort="off",
            )
            single_runs.append(res)
            u, _ = get_gpu_mem_mib()
            vram_peak = max(vram_peak, u)
            print(f"  run {i+1}: decode={res['decode_tok_s']} tok/s | TTFT={res['ttft_ms']} ms | out={res['completion_tokens']}", flush=True)

        # 2. Long-context prefill (~8K tokens)
        print("[Bench] Long-context prefill (~8K tokens)...", flush=True)
        long_doc = make_filler_text(8000)
        long_prompt = (
            f"Read the technical notes below and write a 150-word executive summary.\n\n{long_doc}"
        )
        long_res = await stream_request(
            client, base_url, model,
            [{"role": "user", "content": long_prompt}],
            max_tokens=256, temperature=0.0, reasoning_effort="off",
        )
        u, _ = get_gpu_mem_mib()
        vram_peak = max(vram_peak, u)
        print(f"  8K prefill: {long_res['prefill_tok_s']} tok/s | TTFT={long_res['ttft_ms']} ms | decode={long_res['decode_tok_s']} tok/s (prompt={long_res['prompt_tokens']})", flush=True)

        # 3. Prefix-cache hit test (4K shared system prompt, cold vs warm)
        print("[Bench] Prefix-cache cold vs warm (~4K shared prefix)...", flush=True)
        shared_sys = "You are a senior systems architect. Reference manual:\n" + make_filler_text(4000)
        pc_cold = await stream_request(
            client, base_url, model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": "List 3 key bottlenecks mentioned in the manual."}],
            max_tokens=128, temperature=0.0, reasoning_effort="off",
        )
        pc_warm = await stream_request(
            client, base_url, model,
            [{"role": "system", "content": shared_sys}, {"role": "user", "content": "What hardware properties are emphasized in the manual?"}],
            max_tokens=128, temperature=0.0, reasoning_effort="off",
        )
        print(f"  prefix cold TTFT={pc_cold['ttft_ms']} ms -> warm TTFT={pc_warm['ttft_ms']} ms", flush=True)

        # 4. Multi-stream concurrency (4x and 8x)
        print("[Bench] Concurrency 4x (256 tok each)...", flush=True)
        c4 = await run_concurrent(client, base_url, model, concurrency=4, max_tokens=256)
        u, _ = get_gpu_mem_mib()
        vram_peak = max(vram_peak, u)
        print(f"  c=4: agg={c4['aggregate_tok_s']} tok/s | per-stream={c4['mean_per_stream_tok_s']} tok/s | med TTFT={c4['median_ttft_ms']} ms", flush=True)

        print("[Bench] Concurrency 8x (256 tok each)...", flush=True)
        c8 = await run_concurrent(client, base_url, model, concurrency=8, max_tokens=256)
        u, _ = get_gpu_mem_mib()
        vram_peak = max(vram_peak, u)
        print(f"  c=8: agg={c8['aggregate_tok_s']} tok/s | per-stream={c8['mean_per_stream_tok_s']} tok/s | med TTFT={c8['median_ttft_ms']} ms", flush=True)

        ram_used = get_ram_used_gb()

    report = {
        "label": args.label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "base_url": base_url,
        "summary": {
            "single_decode_tok_s_median": round(statistics.median(r["decode_tok_s"] for r in single_runs), 2),
            "single_decode_tok_s_mean": round(statistics.mean(r["decode_tok_s"] for r in single_runs), 2),
            "single_tpot_ms_median": round(statistics.median(r["tpot_ms"] for r in single_runs), 2),
            "short_ttft_ms_median": round(statistics.median(r["ttft_ms"] for r in single_runs), 2),
            "long_8k_prompt_tokens": long_res["prompt_tokens"],
            "long_8k_prefill_tok_s": long_res["prefill_tok_s"],
            "long_8k_ttft_ms": long_res["ttft_ms"],
            "long_8k_decode_tok_s": long_res["decode_tok_s"],
            "prefix_4k_cold_ttft_ms": pc_cold["ttft_ms"],
            "prefix_4k_warm_ttft_ms": pc_warm["ttft_ms"],
            "c4_aggregate_tok_s": c4["aggregate_tok_s"],
            "c4_per_stream_tok_s": c4["mean_per_stream_tok_s"],
            "c8_aggregate_tok_s": c8["aggregate_tok_s"],
            "c8_per_stream_tok_s": c8["mean_per_stream_tok_s"],
            "vram_used_mib": round(vram_start, 1),
            "vram_peak_mib": round(vram_peak, 1),
            "vram_total_mib": round(vram_total, 1),
            "host_ram_used_gb": ram_used,
        },
        "details": {
            "single_runs": single_runs,
            "long_8k": long_res,
            "prefix_cache": {"cold": pc_cold, "warm": pc_warm},
            "concurrency_4": c4,
            "concurrency_8": c8,
        },
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Bench] Saved report -> {out_path}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B speed benchmark")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
