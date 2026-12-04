#!/usr/bin/env python3
"""Compare BEFORE vs AFTER benchmark & quality eval JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: str) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pct(a: float, b: float, lower_is_better: bool = False) -> str:
    if a == 0:
        return "n/a"
    if lower_is_better:
        ratio = a / b if b else 0
        diff = (b - a) / a * 100.0
        return f"{diff:+.1f}% ({ratio:.2f}x faster)"
    ratio = b / a
    diff = (b - a) / a * 100.0
    return f"{diff:+.1f}% ({ratio:.2f}x)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", required=True, help="Ordered list of bench JSONs (first = BEFORE)")
    ap.add_argument("--eval", nargs="*", default=[], help="Ordered list of eval JSONs (first = BEFORE)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    benches = [load(p) for p in args.bench]
    labels = [b["label"] for b in benches]

    lines = ["## Speed Benchmark Comparison\n"]
    header = "| Metric | " + " | ".join(labels) + " | Before -> Best |"
    sep = "|---|" + "|".join(["---"] * (len(labels) + 1)) + "|"
    lines += [header, sep]

    metrics = [
        ("1-Stream Decode (tok/s)", "single_decode_tok_s_median", False),
        ("1-Stream TPOT (ms)", "single_tpot_ms_median", True),
        ("Short Prompt TTFT (ms)", "short_ttft_ms_median", True),
        ("8K Prefill (tok/s)", "long_8k_prefill_tok_s", False),
        ("8K Context TTFT (ms)", "long_8k_ttft_ms", True),
        ("8K Context Decode (tok/s)", "long_8k_decode_tok_s", False),
        ("4K Prefix Cache Warm TTFT (ms)", "prefix_4k_warm_ttft_ms", True),
        ("4x Concurrent Aggregate (tok/s)", "c4_aggregate_tok_s", False),
        ("8x Concurrent Aggregate (tok/s)", "c8_aggregate_tok_s", False),
        ("Peak VRAM (MiB)", "vram_peak_mib", True),
        ("Host RAM Used (GB)", "host_ram_used_gb", True),
    ]

    for title, key, lower in metrics:
        vals = [b["summary"].get(key, 0) for b in benches]
        delta = pct(vals[0], vals[-1], lower_is_better=lower) if len(vals) > 1 else "-"
        lines.append(f"| {title} | " + " | ".join(str(v) for v in vals) + f" | {delta} |")

    if args.eval:
        evals = [load(p) for p in args.eval]
        elabels = [e["label"] for e in evals]
        lines += ["\n## Quality & Capability Eval Comparison (temp=0, seed=42)\n"]
        lines.append("| Category | " + " | ".join(elabels) + " |")
        lines.append("|---|" + "|".join(["---"] * len(elabels)) + "|")
        cats = list(evals[0]["by_category"].keys())
        for c in cats:
            row = [f"{e['by_category'][c]['passed']}/{e['by_category'][c]['total']}" for e in evals]
            lines.append(f"| {c} | " + " | ".join(row) + " |")
        tot = [f"**{e['total_passed']}/{e['total_tasks']} ({e['pass_rate_pct']}%)**" for e in evals]
        lines.append("| **Total** | " + " | ".join(tot) + " |")

    md = "\n".join(lines) + "\n"
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
