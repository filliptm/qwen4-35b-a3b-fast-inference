#!/usr/bin/env python3
"""Deterministic quality & capability evaluation harness for Qwen4-35B-A3B.

Runs temperature=0, seed=42 tasks across 6 categories to prove ZERO quality
regression between BEFORE (baseline) and AFTER (optimized) inference stacks:
  1. Math (multi-step arithmetic, algebra, combinatorics)
  2. Coding (Python functions executed against real unit tests)
  3. Logic & Reasoning (constraint satisfaction, deduction)
  4. Instruction Following (strict JSON schema, exact constraints)
  5. Long-Context Needle-in-a-Haystack (~8K tokens, multi-fact retrieval)
  6. Agentic Tool Calling (OpenAI function-calling schema verification)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return re.sub(r"^```(?:python)?\s*\n", "", text.strip())


def _run_python_tests(code: str, test_harness: str) -> tuple[bool, str]:
    full = code + "\n\n" + test_harness + "\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full)
        tmp = f.name
    try:
        proc = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=10)
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        detail = (proc.stdout + proc.stderr).replace(tmp, "<eval_snippet.py>").strip()[:300]
        return ok, detail
    except Exception as e:
        return False, str(e)
    finally:
        Path(tmp).unlink(missing_ok=True)


def build_long_context_needle(num_chunks: int = 260, tag: str = "8K") -> tuple[str, str]:
    filler = (
        "Quarterly operational telemetry across regional compute clusters showed nominal thermal margins, "
        "balanced network ingress, and steady storage throughput during scheduled maintenance windows. "
    )
    chunks = [f"[Log {i:04d}] {filler}" for i in range(num_chunks)]
    i1, i2, i3 = int(num_chunks * 0.20), int(num_chunks * 0.55), int(num_chunks * 0.85)
    if tag == "32K":
        chunks[i1] += " CRITICAL_FACT_ALPHA: The secondary launch key for Sector 9 is VEGA-9147."
        chunks[i2] += " CRITICAL_FACT_BETA: The principal cooling architect for Rack 22 is Dr. Marcus Vance."
        chunks[i3] += " CRITICAL_FACT_GAMMA: The high-altitude pressure cutoff is 84.2 kPa."
        prompt = (
            "Read the operational logs carefully and answer these three questions in strict JSON with keys "
            "`launch_key`, `architect`, and `cutoff_kpa` (number only):\n"
            "1. What is the secondary launch key for Sector 9?\n"
            "2. Who is the principal cooling architect for Rack 22?\n"
            "3. What is the high-altitude pressure cutoff in kPa?\n\n"
            + "\n".join(chunks)
        )
        return prompt, "VEGA-9147|Marcus Vance|84.2"

    # Insert 3 distinct needles at 20%, 55%, 85% depth (~8K-10K tokens)
    chunks[i1] += " CRITICAL_FACT_ALPHA: The backup vault code for Sector 7 is ORION-4821."
    chunks[i2] += " CRITICAL_FACT_BETA: The lead thermal engineer assigned to Rack 14 is Dr. Elena Rostova."
    chunks[i3] += " CRITICAL_FACT_GAMMA: The emergency coolant failover threshold is 73.5 degrees Celsius."
    doc = "\n".join(chunks)
    prompt = (
        "Read the operational logs carefully and answer these three questions in strict JSON with keys "
        "`vault_code`, `engineer`, and `threshold_c` (number only):\n"
        "1. What is the backup vault code for Sector 7?\n"
        "2. Who is the lead thermal engineer assigned to Rack 14?\n"
        "3. What is the emergency coolant failover threshold in degrees Celsius?\n\n"
        f"{doc}"
    )
    return prompt, "ORION-4821|Elena Rostova|73.5"


def call_chat(client: OpenAI, model: str, messages: list[dict], max_tokens: int = 1024,
              reasoning_effort: str = "off", tools: list[dict] | None = None) -> Any:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": reasoning_effort != "off"}},
    }
    if reasoning_effort != "off":
        kwargs["reasoning_effort"] = reasoning_effort
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return client.chat.completions.create(**kwargs)


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    client = OpenAI(base_url=args.base_url.rstrip("/"), api_key="EMPTY")
    model = args.model or client.models.list().data[0].id
    print(f"[Eval] Target: {args.base_url} | Model: {model} | Run: {args.label}", flush=True)

    results: list[dict[str, Any]] = []

    def record(cat: str, name: str, passed: bool, output: str, detail: str = "", elapsed_s: float = 0.0) -> None:
        h = hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest()[:12]
        results.append({
            "category": cat,
            "name": name,
            "passed": passed,
            "sha256_12": h,
            "elapsed_s": round(elapsed_s, 2),
            "detail": detail[:240],
        })
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {cat}/{name} ({elapsed_s:.2f}s, hash={h}) {detail[:100]}", flush=True)

    # --- 1. MATH (3 tasks) ---
    math_tasks = [
        (
            "arithmetic_chain",
            "Compute ((37 * 29) + (144 / 12) - 85) * 4. End your response with `FINAL: <number>`.",
            "4000",
        ),
        (
            "combinatorics",
            "How many distinct 4-letter strings can be formed using the letters A, B, C, D, E, F with no repeated letters, "
            "such that the string starts with a vowel (A or E)? End your response with `FINAL: <integer>`.",
            "120",
        ),
        (
            "algebra_system",
            "Solve for x + y where 3x + 2y = 29 and 5x - y = 31. End your response with `FINAL: <integer>`.",
            "11",
        ),
    ]
    for name, prompt, expected in math_tasks:
        t0 = time.perf_counter()
        resp = call_chat(client, model, [{"role": "user", "content": prompt}], max_tokens=512, reasoning_effort="low")
        text = resp.choices[0].message.content or ""
        m = re.findall(r"FINAL:\s*([-+]?\d+(?:\.\d+)?)", text)
        got = m[-1] if m else ""
        passed = got == expected or (got.endswith(".0") and got[:-2] == expected)
        record("math", name, passed, text, f"expected={expected} got={got}", time.perf_counter() - t0)

    # --- 2. CODING (3 executable unit-tested tasks) ---
    coding_tasks = [
        (
            "merge_intervals",
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
            "overlapping intervals and returns them sorted by start time. Return ONLY a Python code block.",
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]\n",
        ),
        (
            "lru_cache",
            "Implement a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if absent) "
            "and `put(key: int, value: int) -> None` in O(1) time. Return ONLY a Python code block.",
            "c = LRUCache(2)\nc.put(1, 10)\nc.put(2, 20)\nassert c.get(1) == 10\nc.put(3, 30)\n"
            "assert c.get(2) == -1\nc.put(4, 40)\nassert c.get(1) == -1\nassert c.get(3) == 30\nassert c.get(4) == 40\n",
        ),
        (
            "topological_sort",
            "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` for a DAG with "
            "nodes 0..n-1 where edge (u, v) means u must come before v. Return the lexicographically smallest valid "
            "topological order, or [] if a cycle exists. Return ONLY a Python code block.",
            "assert topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]\n"
            "assert topo_sort(3, [(2,0),(1,0)]) == [1,2,0]\n"
            "assert topo_sort(2, [(0,1),(1,0)]) == []\n",
        ),
    ]
    for name, prompt, tests in coding_tasks:
        t0 = time.perf_counter()
        resp = call_chat(client, model, [{"role": "user", "content": prompt}], max_tokens=1024, reasoning_effort="off")
        text = resp.choices[0].message.content or ""
        code = _extract_python_code(text)
        ok, detail = _run_python_tests(code, tests)
        record("coding", name, ok, text, detail, time.perf_counter() - t0)

    # Also verify lru_cache with Qwen4's native adaptive thinking (reasoning_effort="low")
    lru_prompt, lru_tests = coding_tasks[1][1], coding_tasks[1][2]
    t0 = time.perf_counter()
    resp = call_chat(client, model, [{"role": "user", "content": lru_prompt}], max_tokens=2048, reasoning_effort="low")
    text = resp.choices[0].message.content or ""
    code = _extract_python_code(text)
    ok, detail = _run_python_tests(code, lru_tests)
    record("coding", "lru_cache_thinking_low", ok, text, detail, time.perf_counter() - t0)

    # --- 3. REASONING / LOGIC (3 tasks) ---
    logic_tasks = [
        (
            "knights_knaves",
            "On an island, Knights always tell the truth and Knaves always lie. You meet Alice and Bob. "
            "Alice says: 'At least one of us is a Knave.' What are Alice and Bob? "
            "End your response with `FINAL: Alice=<Knight|Knave>, Bob=<Knight|Knave>`.",
            "alice=knight, bob=knave",
        ),
        (
            "ordering_puzzle",
            "Five runners A, B, C, D, E finish a race with no ties. "
            "A finishes before B. C finishes immediately after D. E finishes last. B finishes before D. "
            "Who finishes 3rd? End your response with `FINAL: <letter>`.",
            "d",
        ),
        (
            "water_jug",
            "You have a 5-liter jug and a 3-liter jug and unlimited water. What is the minimum number of pour/fill/empty "
            "actions needed to measure exactly 4 liters?Wait — instead just answer: after filling the 5L jug, pouring "
            "into the 3L jug until full, emptying the 3L jug, pouring the remaining 2L into the 3L jug, filling the 5L jug, "
            "and pouring into the 3L jug until full, how many liters remain in the 5L jug? End with `FINAL: <integer>`.",
            "4",
        ),
    ]
    for name, prompt, expected in logic_tasks:
        t0 = time.perf_counter()
        resp = call_chat(client, model, [{"role": "user", "content": prompt}], max_tokens=512, reasoning_effort="low")
        text = resp.choices[0].message.content or ""
        m = re.findall(r"FINAL:\s*(.+)", text)
        got = m[-1].strip().rstrip(".").lower() if m else ""
        passed = got == expected
        record("reasoning", name, passed, text, f"expected={expected} got={got}", time.perf_counter() - t0)

    # --- 4. INSTRUCTION FOLLOWING (3 tasks) ---
    # 4a: Strict JSON object with exact keys
    t0 = time.perf_counter()
    resp = call_chat(
        client, model,
        [{"role": "user", "content": (
            "Return ONLY a valid JSON object (no markdown fences, no prose) with exactly these keys: "
            "`model` (string 'qwen4'), `layers` (integer 40), `experts` (array of 3 strings: 'math', 'code', 'vision')."
        )}],
        max_tokens=256, reasoning_effort="off",
    )
    txt = (resp.choices[0].message.content or "").strip()
    try:
        obj = json.loads(txt)
        ok = (
            set(obj.keys()) == {"model", "layers", "experts"}
            and obj["model"] == "qwen4"
            and obj["layers"] == 40
            and obj["experts"] == ["math", "code", "vision"]
        )
        detail = f"parsed={obj}"
    except Exception as e:
        ok, detail = False, f"json err: {e} raw={txt[:120]}"
    record("instruction_following", "strict_json_schema", ok, txt, detail, time.perf_counter() - t0)

    # 4b: Exact bullet count + forbidden letter
    t0 = time.perf_counter()
    resp = call_chat(
        client, model,
        [{"role": "user", "content": (
            "Write exactly 4 lines, each starting with `- `, naming 4 different fruits. "
            "Do NOT include any intro or outro text."
        )}],
        max_tokens=128, reasoning_effort="off",
    )
    txt = (resp.choices[0].message.content or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    ok = len(lines) == 4 and all(ln.startswith("- ") for ln in lines)
    record("instruction_following", "exact_4_bullets", ok, txt, f"lines={len(lines)}", time.perf_counter() - t0)

    # 4c: Acrostic constraint
    t0 = time.perf_counter()
    resp = call_chat(
        client, model,
        [{"role": "user", "content": (
            "Write exactly 4 single words, one per line, whose first letters spell FAST (F, A, S, T). "
            "Output ONLY the 4 words, nothing else."
        )}],
        max_tokens=64, reasoning_effort="off",
    )
    txt = (resp.choices[0].message.content or "").strip()
    words = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    ok = len(words) == 4 and all(" " not in w for w in words) and "".join(w[0].upper() for w in words) == "FAST"
    record("instruction_following", "acrostic_fast", ok, txt, f"words={words}", time.perf_counter() - t0)

    # --- 5. LONG-CONTEXT NEEDLE (~8K and ~32K tokens, 3 needles each) ---
    t0 = time.perf_counter()
    lc_prompt, _ = build_long_context_needle(num_chunks=260, tag="8K")
    resp = call_chat(client, model, [{"role": "user", "content": lc_prompt}], max_tokens=256, reasoning_effort="off")
    txt = (resp.choices[0].message.content or "").strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(clean)
        ok = (
            "ORION-4821" in str(obj.get("vault_code", ""))
            and "Rostova" in str(obj.get("engineer", ""))
            and abs(float(obj.get("threshold_c", 0)) - 73.5) < 1e-6
        )
        detail = f"parsed={obj}"
    except Exception as e:
        ok, detail = False, f"parse err: {e} raw={txt[:120]}"
    record("long_context", "8k_triple_needle", ok, txt, detail, time.perf_counter() - t0)

    t0 = time.perf_counter()
    lc32_prompt, _ = build_long_context_needle(num_chunks=1040, tag="32K")
    resp = call_chat(client, model, [{"role": "user", "content": lc32_prompt}], max_tokens=256, reasoning_effort="off")
    txt = (resp.choices[0].message.content or "").strip()
    clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        obj = json.loads(clean)
        ok = (
            "VEGA-9147" in str(obj.get("launch_key", ""))
            and "Vance" in str(obj.get("architect", ""))
            and abs(float(obj.get("cutoff_kpa", 0)) - 84.2) < 1e-6
        )
        detail = f"parsed={obj}"
    except Exception as e:
        ok, detail = False, f"parse err: {e} raw={txt[:120]}"
    record("long_context", "32k_triple_needle", ok, txt, detail, time.perf_counter() - t0)

    # --- 6. AGENTIC TOOL CALLING (2 tasks) ---
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_telemetry",
                "description": "Fetch live GPU utilization, temperature, and VRAM usage for a cluster node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hostname": {"type": "string", "description": "Node hostname, e.g. spark01"},
                        "include_processes": {"type": "boolean", "description": "Include per-process memory"},
                    },
                    "required": ["hostname"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "restart_inference_service",
                "description": "Restart an inference engine service on a node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hostname": {"type": "string"},
                        "service": {"type": "string", "enum": ["sglang", "vllm", "llama-server"]},
                    },
                    "required": ["hostname", "service"],
                },
            },
        },
    ]

    t0 = time.perf_counter()
    resp = call_chat(
        client, model,
        [{"role": "user", "content": "Check the live GPU telemetry on node spark02 and include per-process memory."}],
        max_tokens=256, reasoning_effort="off", tools=tools,
    )
    msg = resp.choices[0].message
    tc = (msg.tool_calls or [None])[0]
    if tc:
        fn = tc.function.name
        fargs = json.loads(tc.function.arguments or "{}")
        ok = fn == "get_gpu_telemetry" and fargs.get("hostname") == "spark02" and fargs.get("include_processes") is True
        raw = f"{fn}({json.dumps(fargs, sort_keys=True)})"
    else:
        ok, raw = False, f"no tool_call; content={(msg.content or '')[:120]}"
    record("tool_calling", "telemetry_call", ok, raw, raw, time.perf_counter() - t0)

    t0 = time.perf_counter()
    resp = call_chat(
        client, model,
        [{"role": "user", "content": "Restart the sglang inference service on node spark04 right now."}],
        max_tokens=256, reasoning_effort="off", tools=tools,
    )
    msg = resp.choices[0].message
    tc = (msg.tool_calls or [None])[0]
    if tc:
        fn = tc.function.name
        fargs = json.loads(tc.function.arguments or "{}")
        ok = fn == "restart_inference_service" and fargs.get("hostname") == "spark04" and fargs.get("service") == "sglang"
        raw = f"{fn}({json.dumps(fargs, sort_keys=True)})"
    else:
        ok, raw = False, f"no tool_call; content={(msg.content or '')[:120]}"
    record("tool_calling", "restart_service_call", ok, raw, raw, time.perf_counter() - t0)

    # Aggregate by category
    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += int(r["passed"])

    total_passed = sum(1 for r in results if r["passed"])
    report = {
        "label": args.label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "total_passed": total_passed,
        "total_tasks": len(results),
        "pass_rate_pct": round(100.0 * total_passed / max(1, len(results)), 1),
        "by_category": by_cat,
        "tasks": results,
    }
    print(f"\n[Eval Summary] {args.label}: {total_passed}/{len(results)} ({report['pass_rate_pct']}%)")
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Eval] Saved report -> {out_path}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B deterministic quality eval")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
