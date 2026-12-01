#!/usr/bin/env python3
"""
End-to-End Integration Test for inkling-tinker-zig (Tinker API v1 Server on RX 7900 XTX).

Starts `zig-out/bin/inkling-tinker-server --synthetic-test --port 18080` and exercises:
  1. Health, server capabilities, client config, telemetry
  2. Async Tinker SFT loop with CSPD (K=256) + Muon + pinned-prefix SWA
  3. Checkpoint save/list/copy/load & save_weights_for_sampler + join_sampling_session
  4. Async Tinker GRPO/DR-GRPO & PPO loop with ELM (K=20) + AdamW + varloop
  5. Async `asample` with LoopCD contrastive decoding + `retrieve_futures` cursor polling
  6. Concurrent non-blocking future submission + `TryAgainResponse` polling
  7. ELM/CSPD `/api/v1/memories/retrieve` and `/api/v1/memories/compose`
"""

import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "zig-out" / "bin" / "inkling-tinker-server"
HOST = "127.0.0.1"
PORT = int(os.environ.get("TINKER_TEST_PORT", "18080"))
BASE_URL = f"http://{HOST}:{PORT}"


def http_json(method: str, path: str, payload=None, timeout: float = 15.0):
    url = BASE_URL + path
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def poll_future(request_id: str, timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    try_again_count = 0
    while time.monotonic() < deadline:
        status, body = http_json("POST", "/api/v1/retrieve_future", {"request_id": request_id})
        assert status == 200, f"retrieve_future({request_id}) HTTP {status}: {body}"
        if body.get("type") == "try_again":
            try_again_count += 1
            retry_ms = body.get("retry_after_ms", 50)
            time.sleep(min(retry_ms / 1000.0, 0.05))
            continue
        if body.get("type") == "request_failed":
            raise AssertionError(f"Future {request_id} failed: {body}")
        return body, try_again_count
    raise TimeoutError(f"Timed out waiting for future {request_id}")


def wait_for_server(timeout_s: float = 20.0):
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        try:
            status, body = http_json("GET", "/api/v1/healthz", timeout=1.0)
            if status == 200 and body.get("status") == "ok":
                return
        except Exception as e:
            last_err = e
        time.sleep(0.1)
    raise RuntimeError(f"Server did not become healthy on {BASE_URL}: {last_err}")


def run_tests():
    print("[1/7] Health, capabilities, client configs, telemetry...")
    status, health = http_json("GET", "/api/v1/healthz")
    assert status == 200 and health["status"] == "ok", health

    status, caps = http_json("GET", "/api/v1/get_server_capabilities")
    assert status == 200, caps
    names = [m["model_name"] for m in caps["supported_models"]]
    assert "thinkingmachines/Inkling-2-Mini" in names, names
    assert "thinkingmachines/TML-d24-varloop-research" in names, names

    status, cfg = http_json("GET", "/api/v1/client/config")
    assert status == 200 and "fwdbwd_max_chunk_len" in cfg, cfg

    status, dcfg = http_json("GET", "/api/v1/client/dynamic_config")
    assert status == 200 and "refresh_interval_sec" in dcfg, dcfg

    status, tel = http_json("POST", "/api/v1/telemetry", {"events": [], "session_id": "test"})
    assert status == 200 and tel["status"] == "accepted", tel

    print("[2/7] Session creation, heartbeat, and CSPD + Muon SFT loop...")
    status, sess = http_json(
        "POST",
        "/api/v1/create_session",
        {"tags": ["e2e", "cspd"], "user_metadata": {"suite": "e2e"}, "sdk_version": "0.5.0"},
    )
    assert status == 200 and sess["session_id"], sess
    session_id = sess["session_id"]

    status, hb = http_json("POST", "/api/v1/session_heartbeat", {"session_id": session_id})
    assert status == 200 and hb["type"] == "session_heartbeat", hb

    status, cm = http_json(
        "POST",
        "/api/v1/create_model",
        {
            "session_id": session_id,
            "model_seq_id": 0,
            "base_model": "thinkingmachines/Inkling-2-Mini",
            "lora_config": {"rank": 32},
            "user_metadata": {
                "adapter": "soft_prompt",
                "mode": "cspd",
                "num_tokens": 256,
                "optimizer": "muon",
                "pinned_prefix_swa": True,
                "num_passes": 3,
            },
        },
    )
    assert status == 200 and cm["model_id"], cm
    cspd_model_id = cm["model_id"]

    status, info = http_json("POST", "/api/v1/get_info", {"model_id": cspd_model_id})
    assert status == 200, info
    md = info["model_data"]
    assert md["mode"] == "cspd" and md["num_tokens"] == 256 and md["optimizer"] == "muon", md
    assert md["pinned_prefix_swa"] is True, md

    sft_losses = []
    for step in range(3):
        status, fut = http_json(
            "POST",
            "/api/v1/forward_backward",
            {
                "model_id": cspd_model_id,
                "seq_id": step,
                "forward_backward_input": {
                    "loss_fn": "cross_entropy",
                    "data": [
                        {
                            "model_input": {
                                "chunks": [{"tokens": [11, 22, 33, 44, 55, 66, 77, 88], "type": "encoded_text"}]
                            },
                            "loss_fn_inputs": {
                                "target_tokens": {
                                    "data": [22, 33, 44, 55, 66, 77, 88, 99],
                                    "dtype": "int64",
                                    "shape": [8],
                                },
                                "weights": {
                                    "data": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                                    "dtype": "float32",
                                    "shape": [8],
                                },
                            },
                        }
                    ],
                },
            },
        )
        assert status == 200 and "request_id" in fut, fut
        fb_out, _ = poll_future(fut["request_id"])
        assert "loss_fn_outputs" in fb_out and len(fb_out["loss_fn_outputs"]) == 1, fb_out
        lps = fb_out["loss_fn_outputs"][0]["logprobs"]["data"]
        assert len(lps) == 8 and all(math.isfinite(x) for x in lps), lps
        loss_val = fb_out["loss"]
        assert math.isfinite(loss_val), fb_out
        sft_losses.append(loss_val)

        status, opt_fut = http_json(
            "POST",
            "/api/v1/optim_step",
            {
                "model_id": cspd_model_id,
                "seq_id": step,
                "muon_params": {"learning_rate": 0.05, "momentum": 0.95, "ns_steps": 5, "rms_scale": 0.2},
            },
        )
        assert status == 200 and "request_id" in opt_fut, opt_fut
        opt_out, _ = poll_future(opt_fut["request_id"])
        assert "metrics" in opt_out and opt_out["metrics"]["step"] == step + 1, opt_out

    print(f"      CSPD+Muon SFT losses: {[round(x, 4) for x in sft_losses]}")

    print("[3/7] Checkpoints: save_weights, list checkpoints, copy_weights, load_weights...")
    status, sw_fut = http_json(
        "POST",
        "/api/v1/save_weights",
        {"model_id": cspd_model_id, "path": "cspd-step-3", "overwrite": True},
    )
    assert status == 200 and "request_id" in sw_fut, sw_fut
    sw_out, _ = poll_future(sw_fut["request_id"])
    ckpt_path = sw_out["path"]
    assert ckpt_path.startswith("tinker://"), sw_out

    status, ckpts = http_json("GET", f"/api/v1/training_runs/{cspd_model_id}/checkpoints")
    assert status == 200 and len(ckpts["checkpoints"]) >= 1, ckpts

    status, cp = http_json(
        "POST",
        "/api/v1/copy_weights",
        {"source_path": ckpt_path, "session_id": session_id},
    )
    assert status == 200 and cp["tinker_path"].startswith("tinker://"), cp

    status, lw_fut = http_json(
        "POST",
        "/api/v1/load_weights",
        {"session_id": session_id, "model_id": cspd_model_id, "path": ckpt_path, "optimizer": True},
    )
    assert status == 200 and "request_id" in lw_fut, lw_fut
    lw_out, _ = poll_future(lw_fut["request_id"])
    assert lw_out["model_id"] == cspd_model_id, lw_out

    print("[4/7] ELM (K=20) + AdamW + varloop model & DR-GRPO / PPO losses...")
    status, cm_elm = http_json(
        "POST",
        "/api/v1/create_model",
        {
            "session_id": session_id,
            "model_seq_id": 1,
            "base_model": "thinkingmachines/TML-d24-varloop-research",
            "user_metadata": {
                "adapter": "soft_prompt",
                "mode": "elm",
                "num_tokens": 20,
                "optimizer": "adamw",
                "is_varloop": True,
                "num_passes": 2,
            },
        },
    )
    assert status == 200 and cm_elm["model_id"], cm_elm
    elm_model_id = cm_elm["model_id"]

    status, elm_info = http_json("POST", "/api/v1/get_info", {"model_id": elm_model_id})
    assert status == 200 and elm_info["model_data"]["is_varloop"] is True, elm_info
    assert elm_info["model_data"]["num_tokens"] == 20, elm_info

    for loss_fn in ("dr_grpo", "ppo", "importance_sampling"):
        status, fut = http_json(
            "POST",
            "/api/v1/forward_backward",
            {
                "model_id": elm_model_id,
                "forward_backward_input": {
                    "loss_fn": loss_fn,
                    "loss_fn_config": {"kl_beta": 0.02, "clip_low_threshold": 0.2, "clip_high_threshold": 0.28},
                    "data": [
                        {
                            "model_input": {"chunks": [{"tokens": [5, 10, 15, 20, 25, 30], "type": "encoded_text"}]},
                            "loss_fn_inputs": {
                                "target_tokens": {"data": [10, 15, 20, 25, 30, 35], "dtype": "int64", "shape": [6]},
                                "weights": {"data": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "dtype": "float32", "shape": [6]},
                                "advantages": {"data": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8], "dtype": "float32", "shape": [6]},
                                "logprobs": {"data": [-2.0, -1.8, -1.9, -2.1, -1.7, -1.6], "dtype": "float32", "shape": [6]},
                                "clip_low_threshold": 0.2,
                                "clip_high_threshold": 0.28,
                            },
                        }
                    ],
                },
            },
        )
        assert status == 200 and "request_id" in fut, fut
        out, _ = poll_future(fut["request_id"])
        assert math.isfinite(out["loss"]), out

    status, adam_fut = http_json(
        "POST",
        "/api/v1/optim_step",
        {
            "model_id": elm_model_id,
            "adam_params": {"learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "grad_clip_norm": 1.0},
        },
    )
    assert status == 200 and "request_id" in adam_fut, adam_fut
    adam_out, _ = poll_future(adam_fut["request_id"])
    assert adam_out["metrics"]["step"] == 1, adam_out

    print("[5/7] Sampling session + save_weights_for_sampler + asample with LoopCD + retrieve_futures...")
    status, sws_fut = http_json(
        "POST",
        "/api/v1/save_weights_for_sampler",
        {"model_id": elm_model_id, "path": "elm-sampler-1", "sampling_session_seq_id": 1},
    )
    assert status == 200 and "request_id" in sws_fut, sws_fut
    sws_out, _ = poll_future(sws_fut["request_id"])
    sampler_path = sws_out["path"]
    sampling_session_id = sws_out.get("sampling_session_id")
    if not sampling_session_id:
        status, css = http_json(
            "POST",
            "/api/v1/create_sampling_session",
            {"session_id": session_id, "sampling_session_seq_id": 1, "model_path": sampler_path},
        )
        assert status == 200, css
        sampling_session_id = css["sampling_session_id"]

    status, jss = http_json(
        "POST",
        "/api/v1/join_sampling_session",
        {"sampling_session_id": sampling_session_id},
    )
    assert status == 200 and jss["client_counter"] >= 1, jss

    status, samp_fut = http_json(
        "POST",
        "/api/v1/asample",
        {
            "sampling_session_id": sampling_session_id,
            "seq_id": 1,
            "num_samples": 2,
            "prompt": {"chunks": [{"tokens": [1, 2, 3, 4, 5, 6], "type": "encoded_text"}]},
            "sampling_params": {
                "max_tokens": 8,
                "temperature": 0.8,
                "top_p": 0.95,
                "seed": 42,
                "loopcd": {"enabled": True, "mode": "logits", "alpha": 0.5, "beta": 0.1, "contrast_pass": 1},
                "num_passes": 2,
            },
        },
    )
    assert status == 200 and "request_id" in samp_fut, samp_fut
    samp_out, _ = poll_future(samp_fut["request_id"])
    assert len(samp_out["sequences"]) == 2, samp_out
    assert samp_out["loopcd_used"] is True, samp_out
    assert samp_out["num_passes"] == 2, samp_out
    for seq in samp_out["sequences"]:
        assert len(seq["tokens"]) > 0 and len(seq["tokens"]) == len(seq["logprobs"]), seq

    status, rf_batch = http_json(
        "POST",
        "/api/v1/retrieve_futures",
        {
            "target": {"type": "sampling_session", "sampling_session_id": sampling_session_id, "cloned_sampler_id": 0},
            "prev_cursor": 0,
            "retrieved_request_ids": [samp_fut["request_id"]],
        },
    )
    assert status == 200 and len(rf_batch["completions"]) >= 1 and rf_batch["cursor"] >= 1, rf_batch

    print("[6/7] Non-blocking concurrent queue submission test...")
    queued_ids = []
    for i in range(4):
        st, f = http_json(
            "POST",
            "/api/v1/asample",
            {
                "sampling_session_id": sampling_session_id,
                "seq_id": 10 + i,
                "num_samples": 1,
                "prompt": {"chunks": [{"tokens": [7, 8, 9, 10], "type": "encoded_text"}]},
                "sampling_params": {"max_tokens": 4, "temperature": 0.5, "seed": 100 + i},
            },
        )
        assert st == 200 and "request_id" in f, f
        queued_ids.append(f["request_id"])

    for rid in queued_ids:
        res, _ = poll_future(rid)
        assert len(res["sequences"]) == 1, res

    print("[7/7] ELM/CSPD memories/retrieve and memories/compose...")
    status, mr = http_json(
        "POST",
        "/api/v1/memories/retrieve",
        {"query_tokens": [11, 22, 33, 44], "top_k": 4},
    )
    assert status == 200 and "memories" in mr and "backend" in mr, mr
    mem_ids = [m["memory_id"] for m in mr["memories"][:2]]
    if len(mem_ids) == 0:
        mem_ids = [cspd_model_id, elm_model_id]

    status, mc = http_json(
        "POST",
        "/api/v1/memories/compose",
        {"memory_ids": mem_ids, "target_model_id": elm_model_id, "mode": "concat"},
    )
    assert status == 200 and "composed_memory_id" in mc and mc["total_tokens"] > 0, mc

    print("ALL 7/7 TINKER E2E TESTS PASSED!")


def main():
    if not BIN.exists():
        print(f"ERROR: Binary not found at {BIN}. Run `zig build` first.", file=sys.stderr)
        sys.exit(1)

    cmd = [
        str(BIN),
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--synthetic-test",
        "--memory-dir",
        str(ROOT / ".cache" / "e2e_memories"),
        "--spill-dir",
        str(ROOT / ".cache" / "e2e_spill"),
    ]
    print(f"Starting server: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        wait_for_server(timeout_s=30.0)
        run_tests()
    except Exception:
        print("\n--- Server logs ---", file=sys.stderr)
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=3)
            print(out, file=sys.stderr)
        except Exception:
            pass
        raise
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
