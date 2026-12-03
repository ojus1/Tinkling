#!/usr/bin/env python3
"""
Long-Context End-to-End Inference (NIAH) + P=3 Tiled Training Verification Suite
for `inkling-tinker-server` on real `TML-d24-varloop-research` weights.

Modes:
  --mode swarm32k  (Swarm optimizer gate, wired into `.auto/checks.sh`):
    1. 1.5K Chunked Prefill + DSpark NIAH (crosses PREFILL_CHUNK=1024 + SWA wrap)
    2. 32K Exact NIAH via `/v1/chat/completions` (exact retrieval, zero looping, <22.5 GiB VRAM)
    3. Post-32K Multi-Turn Cached Agentic Recovery via `/v1/messages` (cached prefix hit + exact answer)
    4. 32K (T=32,768, P=3) Real-Weight Training (`forward_backward` -> `optim_step` -> Step-2 `forward` loss drop)

  --mode full128k  (Combination + Verification gate after swarm merges):
    1. 64K Exact NIAH (activates exact 8-slot Pinned-DDR4 `host_offload_global` double-buffered staging)
    2. 128K Exact NIAH (T ~ 131,060, needle buried >120K tokens deep, <22.5 GiB server VRAM)
    3. Post-128K Multi-Turn Cached Agentic Recovery (verifies clean recovery after `cached_kv` eviction)
    4. Full 128K (T=131,072, P=3) Real-Weight Training (`forward_backward` -> `optim_step` -> Step-2 `forward` loss drop)

Pure Python stdlib (zero external venv required).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--thinkingmachines--TML-d24-varloop-research/"
    "snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
)
MODEL_NAME = "thinkingmachines/TML-d24-varloop-research"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_vram_gib() -> float:
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        d = json.loads(out)
        for v in d.values():
            if isinstance(v, dict) and "VRAM Total Used Memory (B)" in v:
                return int(v["VRAM Total Used Memory (B)"]) / (1024.0**3)
    except Exception:
        pass
    return -1.0


def get_ram_used_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            info: Dict[str, int] = {}
            for line in f:
                p = line.split()
                if len(p) >= 2:
                    info[p[0].rstrip(":")] = int(p[1])
            return (info["MemTotal"] - info["MemAvailable"]) / (1024.0**2)
    except Exception:
        return -1.0


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 900.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def poll_tinker_future(base_url: str, request_id: str, timeout_s: float = 1200.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        code, body = http_json(base_url, "POST", "/api/v1/retrieve_future", {"request_id": request_id}, timeout=60.0)
        if code != 200:
            raise AssertionError(f"retrieve_future({request_id}) HTTP {code}: {body}")
        btype = body.get("type")
        if btype == "try_again":
            time.sleep(min(float(body.get("retry_after_ms", 200)) / 1000.0, 0.25))
            continue
        if btype == "request_failed":
            raise AssertionError(f"Future {request_id} failed: {body}")
        return body
    raise TimeoutError(f"Timed out waiting for Tinker future {request_id}")


class ResourceMonitor:
    def __init__(self, base_vram_gib: float) -> None:
        self.base_vram_gib = base_vram_gib
        self.peak_vram_gib = base_vram_gib
        self.peak_ram_gib = get_ram_used_gib()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def reset_peaks(self) -> None:
        self.peak_vram_gib = max(get_vram_gib(), self.base_vram_gib)
        self.peak_ram_gib = get_ram_used_gib()

    def server_peak_vram_gib(self) -> float:
        return max(0.0, self.peak_vram_gib - self.base_vram_gib)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = get_vram_gib()
            r = get_ram_used_gib()
            if v > self.peak_vram_gib:
                self.peak_vram_gib = v
            if r > self.peak_ram_gib:
                self.peak_ram_gib = r
            time.sleep(0.25)


def build_niah_prompt(target_tokens: int, code: str) -> str:
    """
    Build a deterministic long-context Needle-in-a-Haystack prompt with the needle
    buried near the start (~8% depth) so SWA-1024 CANNOT see it and ONLY exact
    Global attention over the full context can retrieve it.
    """
    filler = (
        "Archival log entry: routine atmospheric telemetry recorded steady pressure, "
        "nominal humidity, clear coastal visibility, and normal sensor calibration across all relay stations. "
    )
    # ~36 tokens per filler line on TML BPE tokenizer (calibrated on real checkpoint)
    est_lines = max(16, int(target_tokens / 36))
    needle_pos = max(4, est_lines // 12)
    lines: List[str] = []
    for i in range(est_lines):
        if i == needle_pos:
            lines.append(
                f"SPECIAL ARCHIVE RECORD: The catalog reference number for weather station Orion is {code}. "
                f"Record this exact 5-digit catalog reference number: {code}."
            )
        else:
            lines.append(f"[Log #{i:05d}] {filler}")
    doc = "\n".join(lines)
    return (
        f"{doc}\n\n"
        "Question: What is the exact 5-digit catalog reference number for weather station Orion mentioned in the archival logs? "
        "Reply with the 5-digit number only."
    )


def run_niah_check(
    base_url: str,
    mon: ResourceMonitor,
    label: str,
    target_tokens: int,
    needle: str,
    min_prefill_tps: float = 400.0,
    max_vram_gib: float = 22.5,
) -> Dict[str, Any]:
    prompt = build_niah_prompt(target_tokens, needle)
    mon.reset_peaks()
    t0 = time.monotonic()
    code, body = http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        },
        timeout=600.0,
    )
    wall_s = time.monotonic() - t0
    srv_vram = mon.server_peak_vram_gib()
    if code != 200:
        raise AssertionError(f"[{label}] HTTP {code}: {body}")

    choice = body["choices"][0]
    msg = choice["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    usage = body.get("usage") or {}
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", 0))
    eff_tps = ptok / max(wall_s, 1e-3)

    exact_ok = needle in content
    no_loop_ok = ctok < 240 or exact_ok
    vram_ok = srv_vram < max_vram_gib
    speed_ok = (target_tokens < 4000) or (eff_tps >= min_prefill_tps)
    ok = exact_ok and no_loop_ok and vram_ok and speed_ok

    print(
        f"  [{'PASS' if ok else 'FAIL'}] {label:28s} | ptok={ptok:6d} ctok={ctok:3d} "
        f"wall={wall_s:6.2f}s eff={eff_tps:6.1f} tok/s srv_VRAM={srv_vram:5.2f} GiB | "
        f"exact={exact_ok} content={content[:60]!r}",
        flush=True,
    )
    if not ok:
        raise AssertionError(
            f"[{label}] FAILED: exact={exact_ok} no_loop={no_loop_ok} vram={srv_vram:.2f}<{max_vram_gib} "
            f"eff_tps={eff_tps:.1f}>={min_prefill_tps} content={content!r} reasoning_tail={reasoning[-120:]!r}"
        )
    return {"prompt_tokens": ptok, "completion_tokens": ctok, "wall_s": round(wall_s, 2), "srv_vram_gib": round(srv_vram, 2)}


def run_post_long_multiturn_recovery(base_url: str, mon: ResourceMonitor, label: str) -> Dict[str, Any]:
    """
    Immediately run a 2-turn Anthropic `/v1/messages` tool-calling conversation on the SAME
    live server right after 32K or 128K to catch ANY stale `cached_kv`, HIP Graph,
    `sconv_descs_gpu`, or PrefixKvCache corruption!
    """
    tools = [
        {
            "name": "get_stock_price",
            "description": "Look up the current stock price in USD for a ticker symbol.",
            "input_schema": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        }
    ]
    msgs: List[Dict[str, Any]] = [
        {"role": "user", "content": "Look up the stock price of AAPL using the tool, then state the cost of 15 shares."}
    ]
    mon.reset_peaks()
    t0 = time.monotonic()
    cached_t2 = 0
    final_txt = ""
    called_tool = False

    for turn in range(2):
        code, body = http_json(
            base_url,
            "POST",
            "/v1/messages",
            {
                "model": MODEL_NAME,
                "max_tokens": 192,
                "temperature": 0.0,
                "messages": msgs,
                "tools": tools,
            },
            timeout=120.0,
        )
        if code != 200:
            raise AssertionError(f"[{label}] turn {turn+1} HTTP {code}: {body}")
        usage = body.get("usage") or {}
        if turn == 1:
            cached_t2 = int(usage.get("cache_read_input_tokens", 0))
        blocks = body.get("content") or []
        msgs.append({"role": "assistant", "content": blocks})
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        if not tool_uses:
            final_txt = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            break
        called_tool = True
        results = []
        for tu in tool_uses:
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": json.dumps({"ticker": "AAPL", "price": 190.5}),
                }
            )
        msgs.append({"role": "user", "content": results})

    wall_s = time.monotonic() - t0
    ok = called_tool and cached_t2 >= 100 and ("2857.5" in final_txt.replace(",", ""))
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {label:28s} | wall={wall_s:6.2f}s cached_t2={cached_t2} "
        f"tool={called_tool} text={final_txt[:60]!r}",
        flush=True,
    )
    if not ok:
        raise AssertionError(f"[{label}] FAILED: tool={called_tool} cached_t2={cached_t2} final_txt={final_txt!r}")
    return {"cached_t2": cached_t2, "wall_s": round(wall_s, 2)}


def run_long_p3_training_check(
    base_url: str,
    mon: ResourceMonitor,
    label: str,
    n_tok: int,
    max_vram_gib: float = 22.5,
    max_ram_gib: float = 58.0,
) -> Dict[str, Any]:
    """
    Real-weight long-sequence P=3 tiled training verification via Tinker API v1:
      1. `forward_backward` at `T = n_tok` (`> 12288`, exercises `long_seq_train.zig` + chunked FA2 bwd)
      2. `optim_step` (AdamW)
      3. Step-2 `forward` at `T = n_tok` confirming strict loss decrease (`loss2 < loss1`)!
    """
    code, sess = http_json(
        base_url,
        "POST",
        "/api/v1/create_session",
        {"tags": ["long-seq-verify"], "user_metadata": {"n_tok": n_tok}, "sdk_version": "0.5.0"},
    )
    assert code == 200 and sess.get("session_id"), f"create_session failed: {code} {sess}"
    session_id = sess["session_id"]

    code, cm = http_json(
        base_url,
        "POST",
        "/api/v1/create_model",
        {
            "session_id": session_id,
            "model_seq_id": 0,
            "base_model": MODEL_NAME,
            "lora_config": {"rank": 8},
            "user_metadata": {
                "adapter": "soft_prompt",
                "mode": "elm",
                "num_tokens": 8,
                "optimizer": "adamw",
                "pinned_prefix_swa": False,
                "num_passes": 3,
                "seed": 42,
            },
        },
    )
    assert code == 200 and cm.get("model_id"), f"create_model failed: {code} {cm}"
    model_id = cm["model_id"]

    # Diverse tokens across vocab so initial NLL has clear gradient signal
    inp = [((i * 131 + 503) % 30000) + 200 for i in range(n_tok)]
    tgt = [inp[(i + 1) % n_tok] for i in range(n_tok)]
    tail = 256
    wts = [0.0] * (n_tok - tail) + [1.0 / float(tail)] * tail

    datum = {
        "model_input": {"chunks": [{"tokens": inp, "type": "encoded_text"}]},
        "loss_fn_inputs": {
            "target_tokens": {"data": tgt, "dtype": "int64", "shape": [n_tok]},
            "weights": {"data": wts, "dtype": "float32", "shape": [n_tok]},
        },
    }

    # Step 1: forward_backward
    mon.reset_peaks()
    t0 = time.monotonic()
    code, fut1 = http_json(
        base_url,
        "POST",
        "/api/v1/forward_backward",
        {
            "model_id": model_id,
            "seq_id": 0,
            "forward_backward_input": {"loss_fn": "cross_entropy", "data": [datum]},
        },
        timeout=120.0,
    )
    assert code == 200 and "request_id" in fut1, f"forward_backward submit failed: {code} {fut1}"
    fb1 = poll_tinker_future(base_url, fut1["request_id"], timeout_s=1200.0)
    dt_fb = time.monotonic() - t0
    srv_vram_fb = mon.server_peak_vram_gib()
    peak_ram_fb = mon.peak_ram_gib
    el1 = fb1["loss_fn_outputs"][0]["elementwise_loss"]["data"]
    loss1 = float(sum(el1[-tail:]))

    # Optim step
    code, fut_opt = http_json(
        base_url,
        "POST",
        "/api/v1/optim_step",
        {
            "model_id": model_id,
            "seq_id": 0,
            "adam_params": {"learning_rate": 0.05, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8},
        },
        timeout=60.0,
    )
    assert code == 200 and "request_id" in fut_opt, f"optim_step submit failed: {code} {fut_opt}"
    opt1 = poll_tinker_future(base_url, fut_opt["request_id"], timeout_s=120.0)
    gnorm = float((opt1.get("metrics") or {}).get("grad_norm", 0.0))

    # Step 2: forward-only to verify strict loss decrease
    mon.reset_peaks()
    t1 = time.monotonic()
    code, fut2 = http_json(
        base_url,
        "POST",
        "/api/v1/forward",
        {
            "model_id": model_id,
            "seq_id": 1,
            "forward_input": {"loss_fn": "cross_entropy", "data": [datum]},
        },
        timeout=120.0,
    )
    assert code == 200 and "request_id" in fut2, f"forward submit failed: {code} {fut2}"
    fw2 = poll_tinker_future(base_url, fut2["request_id"], timeout_s=600.0)
    dt_fw = time.monotonic() - t1
    srv_vram_fw = mon.server_peak_vram_gib()
    el2 = fw2["loss_fn_outputs"][0]["elementwise_loss"]["data"]
    loss2 = float(sum(el2[-tail:]))

    ok = (
        math.isfinite(loss1)
        and math.isfinite(loss2)
        and math.isfinite(gnorm)
        and gnorm > 0.0
        and loss2 < loss1
        and srv_vram_fb < max_vram_gib
        and srv_vram_fw < max_vram_gib
        and (peak_ram_fb < 0.0 or peak_ram_fb < max_ram_gib)
    )
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {label:28s} | T={n_tok} loss={loss1:.4f}->{loss2:.4f} ({loss2-loss1:+.4f}) "
        f"gnorm={gnorm:.4f} | fb={dt_fb:.1f}s ({n_tok/dt_fb:.1f} tok/s) fw={dt_fw:.1f}s ({n_tok/dt_fw:.1f} tok/s) | "
        f"srv_VRAM={srv_vram_fb:.2f} GiB peak_RAM={peak_ram_fb:.1f} GiB",
        flush=True,
    )
    if not ok:
        raise AssertionError(
            f"[{label}] FAILED: loss={loss1}->{loss2} gnorm={gnorm} srv_VRAM={srv_vram_fb:.2f}/{srv_vram_fw:.2f} peak_RAM={peak_ram_fb:.1f}"
        )
    return {
        "n_tok": n_tok,
        "loss1": round(loss1, 4),
        "loss2": round(loss2, 4),
        "grad_norm": round(gnorm, 5),
        "fb_tok_s": round(n_tok / dt_fb, 1),
        "fw_tok_s": round(n_tok / dt_fw, 1),
        "srv_vram_gib": round(srv_vram_fb, 2),
        "peak_ram_gib": round(peak_ram_fb, 1),
    }


def wait_for_health(base_url: str, srv: Optional[subprocess.Popen[str]], log_path: str, timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if srv is not None and srv.poll() is not None:
            tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-2000:] if Path(log_path).exists() else ""
            raise RuntimeError(f"Server exited early (rc={srv.returncode}):\n{tail}")
        try:
            code, _ = http_json(base_url, "GET", "/healthz", timeout=2.0)
            if code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server did not become healthy at {base_url}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-Context NIAH + P=3 Tiled Training Verification Suite")
    ap.add_argument("--mode", choices=["swarm32k", "full128k"], required=True)
    ap.add_argument("--model-dir", default=os.environ.get("INKLING_MODEL_DIR", DEFAULT_MODEL_DIR))
    ap.add_argument("--url", default=None, help="Optional already-running server URL")
    args = ap.parse_args()

    if not Path(args.model_dir).exists():
        print(f"ERROR: model_dir not found: {args.model_dir}", file=sys.stderr)
        return 1

    base_vram = get_vram_gib()
    mon = ResourceMonitor(base_vram)
    srv: Optional[subprocess.Popen[str]] = None
    log_path = f"/tmp/inkling_long_ctx_{args.mode}_{os.getpid()}.log"
    log_f = None

    try:
        if args.url:
            base_url = args.url.rstrip("/")
        else:
            port = free_port()
            base_url = f"http://127.0.0.1:{port}"
            bin_path = str(ROOT / "zig-out" / "bin" / "inkling-tinker-server")
            log_f = open(log_path, "w", encoding="utf-8")
            srv = subprocess.Popen(
                [bin_path, "--host", "127.0.0.1", "--port", str(port), "--model-dir", args.model_dir],
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
            )
            wait_for_health(base_url, srv, log_path, timeout_s=120.0)

        mon.start()
        print(f"=== Long-Context Verification ({args.mode}) | desktop_VRAM={base_vram:.2f} GiB ===", flush=True)
        summary: Dict[str, Any] = {"mode": args.mode, "pass": True}

        if args.mode == "swarm32k":
            summary["niah_1.5k"] = run_niah_check(base_url, mon, "1.5K Chunked+DSpark NIAH", 1500, "31415", min_prefill_tps=200.0)
            summary["niah_32k"] = run_niah_check(base_url, mon, "32K Exact NIAH", 32000, "91537", min_prefill_tps=500.0)
            summary["post_32k_mt"] = run_post_long_multiturn_recovery(base_url, mon, "Post-32K Multi-Turn Cache")
            summary["train_32k_p3"] = run_long_p3_training_check(base_url, mon, "32K P=3 Tiled Training", 32768)
        else:
            summary["niah_64k"] = run_niah_check(base_url, mon, "64K HostOffload NIAH", 65000, "58319", min_prefill_tps=500.0)
            summary["niah_128k"] = run_niah_check(base_url, mon, "128K Exact NIAH", 130500, "73942", min_prefill_tps=500.0)
            summary["post_128k_mt"] = run_post_long_multiturn_recovery(base_url, mon, "Post-128K Multi-Turn Cache")
            summary["train_128k_p3"] = run_long_p3_training_check(base_url, mon, "128K P=3 Tiled Training", 131072)

        print(f"LONG_CTX_JSON:{json.dumps(summary)}", flush=True)
        return 0
    finally:
        mon.stop()
        if srv is not None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
        if log_f is not None:
            log_f.close()


if __name__ == "__main__":
    sys.exit(main())
