#!/usr/bin/env python3
"""
End-to-End Agentic & Reasoning Eval + HTTP TTFT/TPS Benchmark Suite for `inkling-tinker-server`:
  1. OpenAI (`/v1/models`, `/v1/chat/completions`) & Anthropic (`/v1/messages`) protocol compliance
  2. True Streaming HTTP TTFT (Time-To-First-Token) & Live TPS on BOTH OpenAI & Anthropic SSE streams
  3. Grammar-constrained Structured Outputs (`json_schema`, `output_config`, `guided_regex`)
  4. BFCL v4 Agentic Function-Calling Samples (Simple, Multiple, Multi-Turn Loop with Prefix Cache Hit Tracking, Irrelevance)
  5. Authentic AIME 2025 Competition Math Samples (2025 AIME I #1, 2025 AIME II #1 & #2)

Usage:
  python3 tests/test_agentic_evals.py --model-dir <path-to-TML-d24-varloop-research>
  python3 tests/test_agentic_evals.py --url http://127.0.0.1:8080 --bench-http
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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


def http_stream_sse(
    base_url: str,
    path: str,
    payload: Dict[str, Any],
    api_kind: str,  # "openai" | "anthropic"
    timeout: float = 180.0,
) -> Dict[str, Any]:
    """
    Send a `stream: true` request over raw HTTP/1.1 and measure true HTTP TTFT
    (request sent -> first token delta received) and live decode TPS.
    """
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    body = json.dumps({**payload, "stream": True}).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_send = time.monotonic()
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    resp = conn.getresponse()
    status = resp.status
    ctype = resp.getheader("Content-Type", "")

    t_first_tok: Optional[float] = None
    delta_chunks = 0
    text_parts: List[str] = []
    thinking_parts: List[str] = []
    tool_calls: Dict[int, Dict[str, Any]] = {}
    output_tokens = 0
    prompt_tokens = 0
    cached_tokens = 0
    finish_reason = ""
    raw_lines: List[str] = []

    while True:
        line_b = resp.readline()
        if not line_b:
            break
        line = line_b.decode("utf-8", errors="replace").rstrip("\r\n")
        raw_lines.append(line)
        if not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if data_str == "[DONE]":
            break
        try:
            ev = json.loads(data_str)
        except Exception:
            continue

        now = time.monotonic()
        if api_kind == "openai":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                output_tokens = int(usage.get("completion_tokens", output_tokens))
                det = usage.get("prompt_tokens_details") or {}
                if isinstance(det, dict):
                    cached_tokens = int(det.get("cached_tokens", cached_tokens))
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                has_tok = False
                if delta.get("reasoning_content"):
                    thinking_parts.append(str(delta["reasoning_content"]))
                    has_tok = True
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                    has_tok = True
                if delta.get("tool_calls"):
                    for tc in delta["tool_calls"]:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls.setdefault(idx, {"id": tc.get("id", f"call_{idx+1}"), "name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["arguments"] += str(fn["arguments"])
                    has_tok = True
                if has_tok:
                    if t_first_tok is None:
                        t_first_tok = now
                    delta_chunks += 1
        else:
            etype = ev.get("type", "")
            if etype == "message_start":
                msg = ev.get("message") or {}
                u = msg.get("usage") or {}
                prompt_tokens = int(u.get("input_tokens", prompt_tokens))
                cached_tokens = int(u.get("cache_read_input_tokens", cached_tokens))
            elif etype == "content_block_start":
                idx = int(ev.get("index", 0))
                cb = ev.get("content_block") or {}
                if cb.get("type") == "tool_use":
                    tool_calls[idx] = {"id": cb.get("id", f"toolu_{idx+1}"), "name": cb.get("name", ""), "arguments": ""}
            elif etype == "content_block_delta":
                idx = int(ev.get("index", 0))
                delta = ev.get("delta") or {}
                dtype = delta.get("type", "")
                has_tok = False
                if dtype == "thinking_delta" and delta.get("thinking"):
                    thinking_parts.append(str(delta["thinking"]))
                    has_tok = True
                elif dtype == "text_delta" and delta.get("text"):
                    text_parts.append(str(delta["text"]))
                    has_tok = True
                elif dtype == "input_json_delta" and delta.get("partial_json"):
                    entry = tool_calls.setdefault(idx, {"id": f"toolu_{idx+1}", "name": "", "arguments": ""})
                    entry["arguments"] += str(delta["partial_json"])
                    has_tok = True
                if has_tok:
                    if t_first_tok is None:
                        t_first_tok = now
                    delta_chunks += 1
            elif etype == "message_delta":
                d = ev.get("delta") or {}
                if d.get("stop_reason"):
                    finish_reason = str(d["stop_reason"])
                u = ev.get("usage") or {}
                output_tokens = int(u.get("output_tokens", output_tokens))
                if "input_tokens" in u and int(u["input_tokens"]) > 0:
                    prompt_tokens = int(u["input_tokens"])
                if "cache_read_input_tokens" in u and int(u["cache_read_input_tokens"]) > 0:
                    cached_tokens = int(u["cache_read_input_tokens"])

    t_end = time.monotonic()
    conn.close()

    total_ms = (t_end - t_send) * 1000.0
    ttft_ms = ((t_first_tok or t_end) - t_send) * 1000.0
    gen_ms = max(0.5, (t_end - (t_first_tok or t_send)) * 1000.0)
    eff_toks = output_tokens if output_tokens > 0 else max(delta_chunks, 1)
    # Inter-token decode TPS when >1 tokens streamed, else overall TPS
    decode_tps = (max(eff_toks - 1, 1) / (gen_ms / 1000.0)) if (t_first_tok is not None and gen_ms > 5.0 and eff_toks > 1) else (eff_toks / max(total_ms / 1000.0, 1e-3))

    return {
        "status": status,
        "content_type": ctype,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "decode_tps": decode_tps,
        "output_tokens": eff_toks,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "delta_chunks": delta_chunks,
        "finish_reason": finish_reason,
        "text": "".join(text_parts),
        "thinking": "".join(thinking_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "raw": "\n".join(raw_lines),
    }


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
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict) and "answer" in obj and isinstance(obj["answer"], int):
            return obj["answer"]
    except Exception:
        pass
    m = re.findall(r"\\boxed\{\s*0*(\d{1,3})\s*\}", text)
    if m:
        return int(m[-1])
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*?\*?0*(\d{1,3})\b", text, re.IGNORECASE)
    if m:
        return int(m[-1])
    nums = re.findall(r"\b0*(\d{1,3})\b", text)
    return int(nums[-1]) if nums else None


def run_bench_http(base_url: str) -> bool:
    """
    Fast end-to-end HTTP TTFT + TPS benchmark directly over OpenAI `/v1/chat/completions`
    and Anthropic `/v1/messages` (streaming SSE!), including BFCL v4 multi-turn prefix cache hits,
    structured JSON schema, and an AIME 2025 math reasoning check.
    """
    # Warmup (ensures HIP Graph captured before timing)
    _ = http_stream_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Say ok."}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 4,
        },
        "openai",
    )

    # 1. Cold OpenAI streaming BFCL v4 tool call (measures cold TTFT + tool-calling TPS)
    r_oai_cold = http_stream_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [
                {"role": "system", "content": "You are a precise assistant with access to mathematical and financial tools."},
                {"role": "user", "content": "Calculate the area of a triangle with base 12 and height 7 using the available tool."},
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
                                "base": {"type": "number"},
                                "height": {"type": "number"},
                            },
                            "required": ["base", "height"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        },
        "openai",
    )
    oai_tool_ok = False
    if r_oai_cold["status"] == 200 and r_oai_cold["tool_calls"]:
        tc = r_oai_cold["tool_calls"][0]
        try:
            args = json.loads(tc["arguments"])
            oai_tool_ok = tc["name"] == "calculate_triangle_area" and args.get("base") == 12 and args.get("height") == 7
        except Exception:
            pass

    # 2. Anthropic multi-turn BFCL v4 streaming loop (Turn 1 cold -> Turn 2 cached prefix hit -> Turn 3 cached!)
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
    anth_cold_ttft_ms = 0.0
    anth_cached_ttfts: List[float] = []
    anth_tps_list: List[float] = []
    cached_tokens_total = 0
    mt_final_text = ""
    mt_tool_called = False

    for turn in range(3):
        r = http_stream_sse(
            base_url,
            "/v1/messages",
            {
                "model": MODEL_NAME,
                "max_tokens": 192,
                "temperature": 0.0,
                "messages": mt_msgs,
                "tools": mt_tools,
            },
            "anthropic",
        )
        if r["status"] != 200:
            break
        if turn == 0:
            anth_cold_ttft_ms = r["ttft_ms"]
        else:
            anth_cached_ttfts.append(r["ttft_ms"])
        anth_tps_list.append(r["decode_tps"])
        cached_tokens_total += r["cached_tokens"]
        print(
            f"[bench-http] anth_turn={turn+1} prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
            f"out={r['output_tokens']} ttft={r['ttft_ms']:.1f}ms total={r['total_ms']:.1f}ms tps={r['decode_tps']:.1f}",
            flush=True,
        )

        asst_blocks: List[Dict[str, Any]] = []
        if r["thinking"]:
            asst_blocks.append({"type": "thinking", "thinking": r["thinking"]})
        if r["text"]:
            asst_blocks.append({"type": "text", "text": r["text"]})
        for tc in r["tool_calls"]:
            try:
                inp = json.loads(tc["arguments"]) if tc["arguments"] else {}
            except Exception:
                inp = {}
            asst_blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": inp})
        mt_msgs.append({"role": "assistant", "content": asst_blocks})

        if not r["tool_calls"]:
            mt_final_text = r["text"]
            break
        tool_results = []
        for tc in r["tool_calls"]:
            mt_tool_called = True
            nm = tc["name"]
            inp = json.loads(tc["arguments"]) if tc["arguments"] else {}
            if nm == "get_stock_price":
                res_obj = {"ticker": inp.get("ticker", "AAPL"), "price": 190.5}
            elif nm == "multiply":
                res_obj = {"product": float(inp.get("a", 0)) * float(inp.get("b", 0))}
            else:
                res_obj = {"error": f"unknown tool {nm}"}
            tool_results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": json.dumps(res_obj)})
        mt_msgs.append({"role": "user", "content": tool_results})

    mt_ok = mt_tool_called and ("2857.5" in mt_final_text.replace(",", ""))

    # 3. OpenAI streaming structured JSON + reasoning (measures sustained TPS on longer generation!)
    r_aime = http_stream_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": "Find the sum of all integer bases b > 9 for which 17_b is a divisor of 97_b. Put your final integer answer inside \\boxed{}.",
                }
            ],
            "reasoning_effort": "medium",
            "temperature": 0.0,
            "max_tokens": 1024,
        },
        "openai",
    )
    aime_got = extract_aime_int(r_aime["text"] or r_aime["thinking"])
    aime_ok = r_aime["status"] == 200 and aime_got == 70

    cold_ttft_ms = 0.5 * (r_oai_cold["ttft_ms"] + anth_cold_ttft_ms)
    cached_ttft_ms = sum(anth_cached_ttfts) / len(anth_cached_ttfts) if anth_cached_ttfts else anth_cold_ttft_ms
    all_tps = [r_oai_cold["decode_tps"], r_aime["decode_tps"], *anth_tps_list]
    mean_tps = sum(all_tps) / max(len(all_tps), 1)
    overall_ok = oai_tool_ok and mt_ok and aime_ok

    payload = {
        "pass": overall_ok,
        "oai_tool_ok": oai_tool_ok,
        "mt_ok": mt_ok,
        "aime_ok": aime_ok,
        "agentic_cold_ttft_ms": round(cold_ttft_ms, 2),
        "agentic_cached_ttft_ms": round(cached_ttft_ms, 2),
        "agentic_tps": round(mean_tps, 2),
        "aime_tps": round(r_aime["decode_tps"], 2),
        "aime_ttft_ms": round(r_aime["ttft_ms"], 2),
        "aime_tokens": r_aime["output_tokens"],
        "cached_tokens_total": cached_tokens_total,
    }
    print(f"AGENTIC_HTTP_JSON:{json.dumps(payload)}")
    return overall_ok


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

    # 1e. Live SSE Streaming TTFT & TPS check (OpenAI + Anthropic)
    r_s1 = http_stream_sse(
        base_url,
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 32,
        },
        "openai",
    )
    r_s2 = http_stream_sse(
        base_url,
        "/v1/messages",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "thinking": {"type": "disabled"},
            "temperature": 0.0,
            "max_tokens": 32,
        },
        "anthropic",
    )
    sse_ok = (
        r_s1["status"] == 200
        and "text/event-stream" in r_s1["content_type"]
        and "data: [DONE]" in r_s1["raw"]
        and r_s2["status"] == 200
        and "text/event-stream" in r_s2["content_type"]
        and "event: message_stop" in r_s2["raw"]
    )
    record(
        "OpenAI + Anthropic SSE streaming",
        sse_ok,
        f"oai TTFT={r_s1['ttft_ms']:.0f}ms ({r_s1['decode_tps']:.1f} tok/s) | anth TTFT={r_s2['ttft_ms']:.0f}ms ({r_s2['decode_tps']:.1f} tok/s)",
    )

    print("\n=== 2. BFCL v4 Agentic Function-Calling Samples (Streaming TTFT & TPS) ===")

    # 2a. BFCL v4 Simple Function Calling (OpenAI `/v1/chat/completions` streaming)
    r_b1 = http_stream_sse(
        base_url,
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
        "openai",
    )
    bfcl1_ok = False
    detail = f"HTTP {r_b1['status']}"
    if r_b1["status"] == 200 and r_b1["tool_calls"]:
        tc = r_b1["tool_calls"][0]
        args = json.loads(tc["arguments"])
        bfcl1_ok = tc["name"] == "calculate_triangle_area" and args.get("base") == 12 and args.get("height") == 7
        detail = f"TTFT={r_b1['ttft_ms']:.0f}ms, {r_b1['decode_tps']:.1f} tok/s | {tc['name']}({args})"
    record("BFCL-v4 Simple (OpenAI tool_calls)", bfcl1_ok, detail)

    # 2b. BFCL v4 Multiple Tool Selection (Anthropic `/v1/messages` streaming)
    r_b2 = http_stream_sse(
        base_url,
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
        "anthropic",
    )
    bfcl2_ok = False
    detail = f"HTTP {r_b2['status']}"
    if r_b2["status"] == 200 and r_b2["tool_calls"]:
        tc = r_b2["tool_calls"][0]
        inp = json.loads(tc["arguments"])
        bfcl2_ok = (
            r_b2["finish_reason"] == "tool_use"
            and tc["name"] == "convert_currency"
            and inp.get("amount") == 250
            and str(inp.get("from_currency", "")).upper() == "USD"
            and str(inp.get("to_currency", "")).upper() == "EUR"
        )
        detail = f"TTFT={r_b2['ttft_ms']:.0f}ms, {r_b2['decode_tps']:.1f} tok/s | {tc['name']}({inp})"
    record("BFCL-v4 Multiple (Anthropic tool_use)", bfcl2_ok, detail)

    # 2c. BFCL v4 Multi-Turn Agentic Tool Execution Loop (Anthropic `/v1/messages` streaming + cache hits)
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
    mt_ttfts: List[str] = []
    mt_cached_sum = 0
    t0_mt = time.monotonic()
    for turn in range(3):
        r = http_stream_sse(
            base_url,
            "/v1/messages",
            {
                "model": MODEL_NAME,
                "max_tokens": 256,
                "temperature": 0.0,
                "messages": mt_msgs,
                "tools": mt_tools,
            },
            "anthropic",
        )
        if r["status"] != 200:
            break
        mt_ttfts.append(f"t{turn+1}={r['ttft_ms']:.0f}ms(hit={r['cached_tokens']})")
        mt_cached_sum += r["cached_tokens"]
        blocks: List[Dict[str, Any]] = []
        if r["thinking"]:
            blocks.append({"type": "thinking", "thinking": r["thinking"]})
        if r["text"]:
            blocks.append({"type": "text", "text": r["text"]})
        for tc in r["tool_calls"]:
            blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": json.loads(tc["arguments"]) if tc["arguments"] else {}})
        mt_msgs.append({"role": "assistant", "content": blocks})
        if not r["tool_calls"]:
            mt_final_text = r["text"]
            break
        tool_results = []
        for tc in r["tool_calls"]:
            mt_tool_called = True
            nm = tc["name"]
            inp = json.loads(tc["arguments"]) if tc["arguments"] else {}
            if nm == "get_stock_price":
                res_obj = {"ticker": inp.get("ticker", "AAPL"), "price": 190.5}
            elif nm == "multiply":
                res_obj = {"product": float(inp.get("a", 0)) * float(inp.get("b", 0))}
            else:
                res_obj = {"error": f"unknown tool {nm}"}
            tool_results.append({"type": "tool_result", "tool_use_id": tc["id"], "content": json.dumps(res_obj)})
        mt_msgs.append({"role": "user", "content": tool_results})

    dt_mt = (time.monotonic() - t0_mt) * 1000
    mt_ok = mt_tool_called and ("2857.5" in mt_final_text.replace(",", ""))
    record("BFCL-v4 Multi-Turn Agentic Loop", mt_ok, f"{dt_mt:.0f}ms | {' '.join(mt_ttfts)} | {mt_final_text[:55]!r}")

    # 2d. BFCL v4 Irrelevance / Abstention (OpenAI `/v1/chat/completions`)
    r_irr = http_stream_sse(
        base_url,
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
        "openai",
    )
    irr_ok = r_irr["status"] == 200 and len(r_irr["tool_calls"]) == 0 and "Paris" in r_irr["text"]
    record("BFCL-v4 Irrelevance Abstention", irr_ok, f"TTFT={r_irr['ttft_ms']:.0f}ms | tool_calls={len(r_irr['tool_calls'])} | {r_irr['text'][:60]!r}")

    print("\n=== 3. Authentic AIME 2025 Competition Math Samples (Streaming TTFT & TPS) ===")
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
            r = http_stream_sse(base_url, "/v1/chat/completions", req_body, "openai", timeout=300.0)
        else:
            r = http_stream_sse(
                base_url,
                "/v1/messages",
                {
                    "model": MODEL_NAME,
                    "max_tokens": 1536,
                    "temperature": 0.0,
                    "thinking": {"type": "enabled", "budget_tokens": 2048},
                    "messages": [{"role": "user", "content": prob}],
                },
                "anthropic",
                timeout=300.0,
            )

        ans_txt = r["text"] or r["thinking"]
        got = extract_aime_int(ans_txt)
        ok = (r["status"] == 200) and (got == expected)
        if ok:
            aime_correct += 1
        record(
            label,
            ok,
            f"TTFT={r['ttft_ms']:.0f}ms | {r['total_ms']/1000:.1f}s ({r['output_tokens']} tok, {r['decode_tps']:.1f} tok/s) | got={got} want={expected} | {ans_txt.strip()[-50:]!r}",
        )

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== Summary: {passed}/{total} passed (AIME25: {aime_correct}/{len(aime_problems)}) ===")
    return passed == total


def main() -> int:
    ap = argparse.ArgumentParser(description="Run OpenAI/Anthropic + BFCL v4 + AIME 2025 eval & TTFT/TPS benchmark suite")
    ap.add_argument("--url", default=None, help="Existing server base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Checkpoint dir when auto-booting server")
    ap.add_argument("--quick", action="store_true", help="Run 2 AIME25 problems instead of 3")
    ap.add_argument("--bench-http", action="store_true", help="Run fast HTTP TTFT/TPS agentic benchmark emitting AGENTIC_HTTP_JSON")
    args = ap.parse_args()

    proc: Optional[subprocess.Popen[str]] = None
    base_url = args.url
    try:
        if base_url is None:
            port = free_port()
            base_url = f"http://127.0.0.1:{port}"
            bin_path = os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "inkling-tinker-server")
            proc = subprocess.Popen(
                [bin_path, "--host", "127.0.0.1", "--port", str(port), "--model-dir", args.model_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        wait_for_health(base_url, timeout_s=90.0)

        ok = run_bench_http(base_url) if args.bench_http else run_suite(base_url, quick=args.quick)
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
