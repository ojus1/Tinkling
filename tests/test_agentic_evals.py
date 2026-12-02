#!/usr/bin/env python3
"""
End-to-End Agentic & Reasoning Eval Suite for `inkling-tinker-server`:
  1. OpenAI (`/v1/models`, `/v1/chat/completions`) & Anthropic (`/v1/messages`) protocol compliance
  2. Grammar-constrained Structured Outputs (`json_schema`, `output_config`, `guided_regex`) & SSE streaming
  3. BFCL v4 Agentic Function-Calling Samples (Simple, Multiple, Multi-Turn Loop, Irrelevance/Abstention)
  4. Authentic AIME 2025 Competition Math Samples (2025 AIME I #1, 2025 AIME II #1 & #2)

Usage:
  python3 tests/test_agentic_evals.py --model-dir <path-to-TML-d24-varloop-research>
  python3 tests/test_agentic_evals.py --url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/"
    "snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
)
MODEL_NAME = "thinkingmachines/TML-d24-varloop-research"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_req(
    base_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 180.0,
) -> Tuple[int, str, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, ctype, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode("utf-8", errors="replace")


def wait_for_health(base_url: str, timeout_s: float = 90.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            code, _, body = http_req(base_url, "GET", "/api/v1/healthz", timeout=2.0)
            if code == 200 and '"ok"' in body:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s")


def extract_aime_int(text: str) -> Optional[int]:
    if not text:
        return None
    # 1. Try JSON `{"answer": N}` first
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "answer" in obj and isinstance(obj["answer"], int):
            return obj["answer"]
    except Exception:
        pass
    # 2. Try \boxed{N}
    m = re.findall(r"\\boxed\{\s*0*(\d{1,3})\s*\}", text)
    if m:
        return int(m[-1])
    # 3. Try "answer is N" / "Answer: N"
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*?\*?0*(\d{1,3})\b", text, re.IGNORECASE)
    if m:
        return int(m[-1])
    # 4. Fallback: last standalone integer in [0, 999]
    nums = re.findall(r"\b0*(\d{1,3})\b", text)
    return int(nums[-1]) if nums else None


def run_suite(base_url: str, quick: bool = False) -> bool:
    results: List[Tuple[str, bool, str]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:42s} | {detail}")
        results.append((name, ok, detail))

    print("\n=== 1. OpenAI & Anthropic Protocol + Grammar-Constrained Structured Outputs ===")

    # 1a. OpenAI GET /v1/models
    code, _, raw = http_req(base_url, "GET", "/v1/models")
    models_ok = code == 200 and MODEL_NAME in raw
    record("OpenAI GET /v1/models", models_ok, f"HTTP {code}")

    # 1b. OpenAI Structured Output (`response_format: json_schema`)
    t0 = time.monotonic()
    schema_country = {
        "type": "object",
        "properties": {
            "country": {"type": "string", "const": "France"},
            "capital": {"type": "string", "enum": ["Paris", "Lyon", "Marseille"]},
            "eu_member": {"type": "boolean"},
        },
        "required": ["country", "capital", "eu_member"],
        "additionalProperties": False,
    }
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Return JSON with country='France', its capital, and eu_member boolean."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "country_info", "schema": schema_country},
            },
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    dt = (time.monotonic() - t0) * 1000
    so_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        txt = d["choices"][0]["message"]["content"]
        try:
            obj = json.loads(txt)
            so_ok = (
                isinstance(obj, dict)
                and set(obj.keys()) == {"country", "capital", "eu_member"}
                and obj["country"] == "France"
                and obj["capital"] == "Paris"
                and obj["eu_member"] is True
            )
            detail = f"{dt:.0f}ms | {txt}"
        except Exception as e:
            detail = f"invalid JSON ({e}): {txt!r}"
    record("OpenAI json_schema structured output", so_ok, detail)

    # 1c. Anthropic Structured Output (`output_config.format.json_schema`)
    t0 = time.monotonic()
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/messages",
        {
            "model": MODEL_NAME,
            "max_tokens": 64,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Compute 17 * 23 and return JSON with key 'product' (integer)."}],
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"product": {"type": "integer"}},
                        "required": ["product"],
                        "additionalProperties": False,
                    },
                }
            },
        },
    )
    dt = (time.monotonic() - t0) * 1000
    anth_so_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        txt = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
        try:
            obj = json.loads(txt)
            anth_so_ok = isinstance(obj, dict) and isinstance(obj.get("product"), int) and obj["product"] == 391
            detail = f"{dt:.0f}ms | {txt}"
        except Exception as e:
            detail = f"invalid JSON ({e}): {txt!r}"
    record("Anthropic output_config json_schema", anth_so_ok, detail)

    # 1d. Guided Regex Grammar (`\d{1,3}`)
    t0 = time.monotonic()
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is 12 + 30? Reply with only the integer."}],
            "guided_regex": r"\d{1,3}",
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 8,
        },
    )
    dt = (time.monotonic() - t0) * 1000
    rx_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        txt = d["choices"][0]["message"]["content"].strip()
        rx_ok = bool(re.fullmatch(r"\d{1,3}", txt)) and int(txt) == 42
        detail = f"{dt:.0f}ms | out={txt!r}"
    record("OpenAI guided_regex grammar (\\d{1,3})", rx_ok, detail)

    # 1e. SSE Streaming check (Anthropic + OpenAI)
    code1, ct1, raw1 = http_req(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hi in one word."}],
            "reasoning_effort": "none",
            "max_tokens": 12,
            "stream": True,
        },
    )
    code2, ct2, raw2 = http_req(
        base_url,
        "POST",
        "/v1/messages",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Say hi in one word."}],
            "thinking": {"type": "disabled"},
            "max_tokens": 12,
            "stream": True,
        },
    )
    sse_ok = (
        code1 == 200
        and "text/event-stream" in ct1
        and "data: [DONE]" in raw1
        and code2 == 200
        and "text/event-stream" in ct2
        and "event: message_stop" in raw2
    )
    record("OpenAI + Anthropic SSE streaming", sse_ok, f"oai={code1}, anth={code2}")

    print("\n=== 2. BFCL v4 Agentic Function-Calling Samples ===")

    # 2a. BFCL v4 Simple Function Calling (OpenAI `/v1/chat/completions`)
    t0 = time.monotonic()
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Calculate the area of a triangle with base 12 and height 7 using the available tool."}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "calculate_triangle_area",
                        "description": "Calculate the area of a triangle given its base and height.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "base": {"type": "number", "description": "Base length of the triangle"},
                                "height": {"type": "number", "description": "Height of the triangle"},
                            },
                            "required": ["base", "height"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    dt = (time.monotonic() - t0) * 1000
    bfcl1_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        msg = d["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if tcs:
            fn = tcs[0]["function"]
            args = json.loads(fn["arguments"])
            bfcl1_ok = fn["name"] == "calculate_triangle_area" and args.get("base") == 12 and args.get("height") == 7
            detail = f"{dt:.0f}ms | {fn['name']}({args})"
        else:
            detail = f"{dt:.0f}ms | no tool_call; content={msg.get('content')!r}"
    record("BFCL-v4 Simple (OpenAI tool_calls)", bfcl1_ok, detail)

    # 2b. BFCL v4 Multiple Tool Selection (Anthropic `/v1/messages`)
    t0 = time.monotonic()
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/messages",
        {
            "model": MODEL_NAME,
            "max_tokens": 256,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Please convert 250 USD to EUR."}],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
                {
                    "name": "convert_currency",
                    "description": "Convert an amount from one currency to another.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "amount": {"type": "number"},
                            "from_currency": {"type": "string"},
                            "to_currency": {"type": "string"},
                        },
                        "required": ["amount", "from_currency", "to_currency"],
                    },
                },
                {
                    "name": "calculate_mortgage",
                    "description": "Calculate monthly mortgage payment.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "principal": {"type": "number"},
                            "annual_rate": {"type": "number"},
                            "years": {"type": "integer"},
                        },
                        "required": ["principal", "annual_rate", "years"],
                    },
                },
            ],
            "tool_choice": {"type": "auto"},
        },
    )
    dt = (time.monotonic() - t0) * 1000
    bfcl2_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        tus = [b for b in d.get("content", []) if b.get("type") == "tool_use"]
        if tus:
            tu = tus[0]
            inp = tu.get("input", {})
            bfcl2_ok = (
                d.get("stop_reason") == "tool_use"
                and tu.get("name") == "convert_currency"
                and inp.get("amount") == 250
                and str(inp.get("from_currency", "")).upper() == "USD"
                and str(inp.get("to_currency", "")).upper() == "EUR"
            )
            detail = f"{dt:.0f}ms | {tu.get('name')}({inp})"
        else:
            detail = f"{dt:.0f}ms | no tool_use; content={d.get('content')}"
    record("BFCL-v4 Multiple (Anthropic tool_use)", bfcl2_ok, detail)

    # 2c. BFCL v4 Multi-Turn Agentic Tool Execution Loop (Anthropic `/v1/messages`)
    t0 = time.monotonic()
    mt_tools = [
        {
            "name": "get_stock_price",
            "description": "Look up the current stock price in USD for a ticker symbol.",
            "input_schema": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
        {
            "name": "multiply",
            "description": "Multiply two numbers a and b and return the product.",
            "input_schema": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        },
    ]
    mt_msgs: List[Dict[str, Any]] = [
        {
            "role": "user",
            "content": "Look up the stock price of AAPL using the tool, then tell me the total cost of 15 shares.",
        }
    ]
    mt_tool_called = False
    mt_final_text = ""
    mt_turns = 0
    for turn in range(3):
        mt_turns = turn + 1
        code, _, raw = http_req(
            base_url,
            "POST",
            "/v1/messages",
            {
                "model": MODEL_NAME,
                "max_tokens": 256,
                "temperature": 0.0,
                "messages": mt_msgs,
                "tools": mt_tools,
            },
        )
        if code != 200:
            break
        d = json.loads(raw)
        blocks = d.get("content", [])
        mt_msgs.append({"role": "assistant", "content": blocks})
        tus = [b for b in blocks if b.get("type") == "tool_use"]
        if not tus:
            mt_final_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            break
        tool_results = []
        for tu in tus:
            mt_tool_called = True
            nm = tu["name"]
            inp = tu.get("input", {})
            if nm == "get_stock_price":
                res_obj = {"ticker": inp.get("ticker", "AAPL"), "price": 190.5}
            elif nm == "multiply":
                res_obj = {"product": float(inp.get("a", 0)) * float(inp.get("b", 0))}
            else:
                res_obj = {"error": f"unknown tool {nm}"}
            tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": json.dumps(res_obj)})
        mt_msgs.append({"role": "user", "content": tool_results})

    dt = (time.monotonic() - t0) * 1000
    norm_txt = mt_final_text.replace(",", "")
    mt_ok = mt_tool_called and ("2857.5" in norm_txt or "2857.50" in norm_txt)
    record("BFCL-v4 Multi-Turn Agentic Loop", mt_ok, f"{dt:.0f}ms | turns={mt_turns} | final={mt_final_text[:90]!r}")

    # 2d. BFCL v4 Irrelevance / Abstention (OpenAI `/v1/chat/completions`)
    t0 = time.monotonic()
    code, _, raw = http_req(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "book_flight",
                        "description": "Book an airline flight between two airports.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "origin": {"type": "string"},
                                "destination": {"type": "string"},
                                "date": {"type": "string"},
                            },
                            "required": ["origin", "destination", "date"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    dt = (time.monotonic() - t0) * 1000
    irr_ok = False
    detail = f"HTTP {code}"
    if code == 200:
        d = json.loads(raw)
        msg = d["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        txt = msg.get("content") or ""
        irr_ok = len(tcs) == 0 and "Paris" in txt
        detail = f"{dt:.0f}ms | tool_calls={len(tcs)} | content={txt[:70]!r}"
    record("BFCL-v4 Irrelevance Abstention", irr_ok, detail)

    print("\n=== 3. Authentic AIME 2025 Competition Math Samples ===")
    aime_problems = [
        (
            "AIME 2025 I #1 (OpenAI + thinking)",
            "openai",
            "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b. Put your final integer answer inside \\boxed{}.",
            70,
            False,
        ),
        (
            "AIME 2025 II #2 (Anthropic + thinking)",
            "anthropic",
            "Find the sum of all positive integers n such that n + 2 divides 3(n + 3)(n^2 + 9). Put your final integer answer inside \\boxed{}.",
            49,
            False,
        ),
        (
            "AIME 2025 II #1 (OpenAI think+JSON)",
            "openai",
            "Six points A, B, C, D, E, and F lie in a straight line in that order. Suppose that G is a point not on the line and that AC = 26, BD = 22, CE = 31, DF = 33, AF = 73, CG = 40, and DG = 30. Find the area of triangle BGE. Return JSON {\"answer\": <integer>}.",
            468,
            True,
        ),
    ]
    if quick:
        aime_problems = aime_problems[:2]

    aime_correct = 0
    for label, api_kind, prob, expected, use_json_schema in aime_problems:
        t0 = time.monotonic()
        if api_kind == "openai":
            req_body: Dict[str, Any] = {
                "model": MODEL_NAME,
                "messages": [{"role": "user", "content": prob}],
                "reasoning_effort": "medium",
                "temperature": 0.0,
                "max_tokens": 1536,
            }
            if use_json_schema:
                req_body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "aime_ans",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "integer"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                }
            code, _, raw = http_req(base_url, "POST", "/v1/chat/completions", req_body, timeout=300.0)
            dt = (time.monotonic() - t0) * 1000
            ans_txt = ""
            n_toks = 0
            if code == 200:
                d = json.loads(raw)
                msg = d["choices"][0]["message"]
                ans_txt = msg.get("content") or msg.get("reasoning_content") or ""
                n_toks = d.get("usage", {}).get("completion_tokens", 0)
        else:
            code, _, raw = http_req(
                base_url,
                "POST",
                "/v1/messages",
                {
                    "model": MODEL_NAME,
                    "max_tokens": 1536,
                    "temperature": 0.0,
                    "thinking": {"type": "enabled", "budget_tokens": 2048},
                    "messages": [{"role": "user", "content": prob}],
                },
                timeout=300.0,
            )
            dt = (time.monotonic() - t0) * 1000
            ans_txt = ""
            n_toks = 0
            if code == 200:
                d = json.loads(raw)
                text_blocks = [b.get("text", "") for b in d.get("content", []) if b.get("type") == "text"]
                think_blocks = [b.get("thinking", "") for b in d.get("content", []) if b.get("type") == "thinking"]
                ans_txt = "".join(text_blocks) or "".join(think_blocks)
                n_toks = d.get("usage", {}).get("output_tokens", 0)

        got = extract_aime_int(ans_txt)
        ok = (code == 200) and (got == expected)
        if ok:
            aime_correct += 1
        tps = n_toks / max(dt / 1000.0, 1e-3)
        record(label, ok, f"{dt/1000:.1f}s ({n_toks} tok, {tps:.1f} tok/s) | got={got} want={expected} | {ans_txt.strip()[-60:]!r}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== Summary: {passed}/{total} passed (AIME25: {aime_correct}/{len(aime_problems)}) ===")
    return passed == total


def main() -> int:
    ap = argparse.ArgumentParser(description="Run OpenAI/Anthropic + BFCL v4 + AIME 2025 eval suite")
    ap.add_argument("--url", default=None, help="Existing server base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Checkpoint dir when auto-booting server")
    ap.add_argument("--quick", action="store_true", help="Run 2 AIME25 problems instead of 3")
    args = ap.parse_args()

    proc: Optional[subprocess.Popen[str]] = None
    base_url = args.url
    try:
        if base_url is None:
            port = free_port()
            base_url = f"http://127.0.0.1:{port}"
            bin_path = os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "inkling-tinker-server")
            print(f"Booting {bin_path} on {base_url} with real weights...")
            proc = subprocess.Popen(
                [bin_path, "--host", "127.0.0.1", "--port", str(port), "--model-dir", args.model_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            wait_for_health(base_url, timeout_s=90.0)
            print("Server healthy!")

        ok = run_suite(base_url, quick=args.quick)
        return 0 if ok else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
