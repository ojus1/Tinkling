#!/usr/bin/env python3
"""
Atomic pi-autoresearch 2.0-style Experiment Runner for Official Antigravity (/goal, /teamwork, agy).

Shifts measurement, bench-first gating, correctness veto, MAD confidence scoring,
git commit/revert, and dead-end logging out of LLM memory into ONE deterministic call:

  python3 .auto/run_experiment.py baseline --description "initial-baseline"
  python3 .auto/run_experiment.py run --description "selective 8-expert decode gemv" \
      --hypothesis "Reading only 8 active experts eliminates 16x VRAM traffic + 384 syncs/tok" \
      --learning "Baseline decode was 0.4% of 960 GB/s roofline"
  python3 .auto/run_experiment.py status
  python3 .auto/run_experiment.py new-segment --name "64k-confirm"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
AUTO_DIR = ROOT / ".auto"
MEASURE_SH = AUTO_DIR / "measure.sh"
CHECKS_SH = AUTO_DIR / "checks.sh"
LOG_PATH = AUTO_DIR / "log.jsonl"
LEADERBOARD_PATH = AUTO_DIR / "leaderboard.md"
DEAD_ENDS_PATH = AUTO_DIR / "dead_ends.md"

PRIMARY_METRIC = "combined_score"
DIRECTION = "higher"  # "higher" or "lower"
EDITABLE_PATHS = ["kernels", "src"]
PROTECTED_PATHS = ["tests", ".auto/checks.sh", ".auto/measure.sh", ".auto/verify_merged.sh"]

METRIC_RE = re.compile(r"^METRIC\s+([A-Za-z0-9_.\u00b5]+)=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")
TIMING_RE = re.compile(r"^TIMING\s+(start|end)\s+([A-Za-z0-9_.:/-]+)(?:\s+(\d+))?\s*$")


def run_cmd(cmd: List[str], cwd: Path = ROOT, timeout_s: int = 600, env: Optional[Dict[str, str]] = None) -> Tuple[int, str, float]:
    t0 = time.monotonic()
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
        env=full_env,
    )
    return proc.returncode, proc.stdout, time.monotonic() - t0


def git_head() -> str:
    rc, out, _ = run_cmd(["git", "rev-parse", "--short", "HEAD"])
    return out.strip() if rc == 0 else "unknown"


def git_changed_files() -> List[str]:
    rc, out, _ = run_cmd(["git", "status", "--porcelain"])
    if rc != 0:
        return []
    files = []
    for ln in out.splitlines():
        if ln.strip():
            files.append(ln[3:].strip())
    return files


def check_protected_untouched() -> List[str]:
    rc, out, _ = run_cmd(["git", "diff", "--name-only", "--", *PROTECTED_PATHS])
    if rc != 0:
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def revert_code_changes() -> None:
    """Revert only tracked editable paths (`kernels/`, `src/`) while keeping `.auto/` learnings intact."""
    run_cmd(["git", "checkout", "--", *EDITABLE_PATHS])
    # Also clean any untracked scratch files inside kernels/ or src/
    run_cmd(["git", "clean", "-fd", "--", *EDITABLE_PATHS])


def commit_kept_changes(description: str, old_best: Optional[float], new_score: float) -> Tuple[bool, str]:
    rc_add, out_add, _ = run_cmd(["git", "add", "--", *EDITABLE_PATHS])
    if rc_add != 0:
        return False, f"git add failed: {out_add}"
    rc_diff, _, _ = run_cmd(["git", "diff", "--cached", "--quiet"])
    if rc_diff == 0:
        return True, "no code diff to commit"
    delta_str = ""
    if old_best is not None and old_best != 0:
        pct = ((new_score - old_best) / abs(old_best)) * 100.0
        delta_str = f" ({old_best:.2f} -> {new_score:.2f}, {pct:+.2f}%)"
    msg = f"perf(auto): {description}{delta_str}"
    rc_c, out_c, _ = run_cmd(["git", "commit", "-m", msg])
    return rc_c == 0, (out_c.strip() if rc_c != 0 else git_head())


def parse_measure_output(output: str) -> Tuple[Dict[str, float], Dict[str, float], List[str]]:
    metrics: Dict[str, float] = {}
    starts: Dict[str, int] = {}
    timings_s: Dict[str, float] = {}
    diag_lines: List[str] = []

    for line in output.splitlines():
        m = METRIC_RE.match(line.strip())
        if m:
            metrics[m.group(1)] = float(m.group(2))
            continue
        tm = TIMING_RE.match(line.strip())
        if tm:
            kind, name, ts_str = tm.group(1), tm.group(2), tm.group(3)
            ts = int(ts_str) if ts_str else int(time.time() * 1000)
            if kind == "start":
                starts[name] = ts
            elif kind == "end" and name in starts:
                timings_s[name] = round(max(0.0, (ts - starts[name]) / 1000.0), 2)
            continue
        if line.strip():
            diag_lines.append(line)

    return metrics, timings_s, diag_lines


def load_log() -> List[Dict[str, Any]]:
    if not LOG_PATH.exists():
        return []
    entries = []
    for ln in LOG_PATH.read_text().splitlines():
        if ln.strip():
            entries.append(json.loads(ln))
    return entries


def current_segment(entries: List[Dict[str, Any]]) -> Tuple[int, List[Dict[str, Any]]]:
    seg = 0
    for e in entries:
        if e.get("type") == "segment":
            seg = int(e.get("segment", seg))
    seg_runs = [e for e in entries if e.get("type") == "run" and int(e.get("segment", 0)) == seg]
    return seg, seg_runs


def best_in_segment(seg_runs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    kept = [r for r in seg_runs if r.get("status") in ("baseline", "keep") and PRIMARY_METRIC in r.get("metrics", {})]
    if not kept:
        return None
    if DIRECTION == "higher":
        return max(kept, key=lambda r: float(r["metrics"][PRIMARY_METRIC]))
    return min(kept, key=lambda r: float(r["metrics"][PRIMARY_METRIC]))


def compute_mad_confidence(seg_runs: List[Dict[str, Any]], new_val: float, prev_best: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    """pi-autoresearch 2.0 MAD noise floor & marginal confidence = |gain| / MAD."""
    vals = [
        float(r["metrics"][PRIMARY_METRIC])
        for r in seg_runs
        if PRIMARY_METRIC in r.get("metrics", {}) and r.get("status") in ("baseline", "keep", "discard")
    ]
    if len(vals) < 3 or prev_best is None:
        return None, None
    med = statistics.median(vals)
    abs_devs = [abs(v - med) for v in vals]
    mad = statistics.median(abs_devs)
    if mad <= 1e-9:
        return 0.0, None
    conf = abs(new_val - prev_best) / mad
    return round(mad, 4), round(conf, 2)


def append_log(entry: Dict[str, Any]) -> None:
    AUTO_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def append_dead_end(entry: Dict[str, Any]) -> None:
    if not DEAD_ENDS_PATH.exists():
        DEAD_ENDS_PATH.write_text("# Dead Ends & Rejected Experiments\n\nDo not re-try these approaches without a structural change:\n\n")
    m = entry.get("metrics", {})
    score_str = f"score={m[PRIMARY_METRIC]:.2f}" if PRIMARY_METRIC in m else "no-score"
    line = (
        f"- **[{entry['status'].upper()}]** `{entry['timestamp_utc'][:19]}` — **{entry['description']}** ({score_str})\n"
        f"  - Hypothesis: {entry.get('hypothesis') or '—'}\n"
        f"  - Reason / Learning: {entry.get('reason') or entry.get('learning') or '—'}\n"
    )
    with DEAD_ENDS_PATH.open("a") as f:
        f.write(line)


def write_leaderboard() -> None:
    entries = load_log()
    runs = [e for e in entries if e.get("type") == "run"]
    lines = [
        "# Inkling-2-Mini Auto-Research Leaderboard\n",
        "| # | Seg | Status | Commit | Score | Delta % | E2E RL Step (ms) | GRPO G=4 (ms) | Decode (tok/s) | 64K DecAttn (ms) | 12K Train P=3 (s / tok/s) | VRAM (GiB) | Description |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(runs, 1):
        m = r.get("metrics", {})
        sc = f"{m[PRIMARY_METRIC]:.2f}" if PRIMARY_METRIC in m else "—"
        dp = f"{r['delta_pct']:+.2f}%" if r.get("delta_pct") is not None else "—"
        e2e = f"{m['e2e_rl_step_ms']:.0f}" if "e2e_rl_step_ms" in m else "—"
        grpo = f"{m['e2e_grpo_ms']:.0f}" if "e2e_grpo_ms" in m else "—"
        dec = f"{m['decode_tok_s']:.2f}" if "decode_tok_s" in m else "—"
        dka = f"{m['dk_64k_48pass_ms']:.2f}" if "dk_64k_48pass_ms" in m else "—"
        tr = f"{m['train_p3_step_s']:.2f}s / {m['train_p3_tok_s']:.0f}" if "train_p3_step_s" in m else "—"
        vr = f"{m['peak_vram_gib']:.2f}" if "peak_vram_gib" in m else "—"
        lines.append(
            f"| {i} | {r.get('segment', 0)} | **{r['status']}** | `{r.get('commit', '?')}` | {sc} | {dp} | {e2e} | {grpo} | {dec} | {dka} | {tr} | {vr} | {r.get('description', '')} |"
        )
    LEADERBOARD_PATH.write_text("\n".join(lines) + "\n")


def is_improvement(new_val: float, best_val: float, keep_on_tie: bool) -> bool:
    if DIRECTION == "higher":
        return new_val >= best_val if keep_on_tie else new_val > best_val
    return new_val <= best_val if keep_on_tie else new_val < best_val


def cmd_baseline(args: argparse.Namespace) -> int:
    entries = load_log()
    seg, _ = current_segment(entries)

    env = {}
    if args.seq_len:
        env["AR_SEQ_LEN"] = str(args.seq_len)
    if getattr(args, "real", False):
        env["AR_SYNTHETIC"] = "0"
    elif args.synthetic:
        env["AR_SYNTHETIC"] = "1"

    rc_m, out_m, dt_m = run_cmd([str(MEASURE_SH)], env=env, timeout_s=900)
    metrics, timings, diag = parse_measure_output(out_m)
    if rc_m != 0 or PRIMARY_METRIC not in metrics:
        print(f"BASELINE MEASURE FAILED (rc={rc_m}):\n{out_m[-1500:]}", file=sys.stderr)
        return 1

    rc_c, out_c, dt_c = run_cmd([str(CHECKS_SH)], timeout_s=600)
    if rc_c != 0:
        print(f"BASELINE CHECKS FAILED (rc={rc_c}):\n{out_c[-1500:]}", file=sys.stderr)
        return 1

    entry = {
        "type": "run",
        "segment": seg,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git_head(),
        "status": "baseline",
        "description": args.description or "baseline",
        "hypothesis": "Establish verified baseline",
        "learning": args.learning or "",
        "metrics": metrics,
        "timings_s": {**timings, "measure_total": round(dt_m, 2), "checks_total": round(dt_c, 2)},
        "delta_pct": 0.0,
        "mad": None,
        "confidence": None,
    }
    append_log(entry)
    write_leaderboard()
    for ln in diag:
        print(ln)
    print(f"\n[BASELINE RECORDED] seg={seg} commit={entry['commit']} {PRIMARY_METRIC}={metrics[PRIMARY_METRIC]:.4f} (measure={dt_m:.1f}s, checks={dt_c:.1f}s)")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    entries = load_log()
    seg, seg_runs = current_segment(entries)
    prev_best_rec = best_in_segment(seg_runs)
    prev_best = float(prev_best_rec["metrics"][PRIMARY_METRIC]) if prev_best_rec else None

    # 1. Protected path guard
    tampered = check_protected_untouched()
    if tampered:
        print(f"[REJECT: TAMPER] Protected files modified: {tampered}", file=sys.stderr)
        if not args.no_git:
            run_cmd(["git", "checkout", "--", *tampered])
        return 1

    env = {}
    if args.seq_len:
        env["AR_SEQ_LEN"] = str(args.seq_len)
    if getattr(args, "real", False):
        env["AR_SYNTHETIC"] = "0"
    elif args.synthetic:
        env["AR_SYNTHETIC"] = "1"

    # 2. Fast Bench FIRST (pi-autoresearch 2.0 bench-first gating)
    rc_m, out_m, dt_m = run_cmd([str(MEASURE_SH)], env=env, timeout_s=900)
    metrics, timings, diag = parse_measure_output(out_m)

    if rc_m != 0 or PRIMARY_METRIC not in metrics:
        reason = f"measure.sh failed (rc={rc_m}): {out_m[-600:].strip()}"
        if not args.no_git:
            revert_code_changes()
        entry = {
            "type": "run",
            "segment": seg,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "commit": git_head(),
            "status": "crash",
            "description": args.description,
            "hypothesis": args.hypothesis or "",
            "learning": args.learning or "",
            "reason": reason[:500],
            "metrics": metrics,
            "timings_s": {**timings, "measure_total": round(dt_m, 2)},
            "delta_pct": None,
        }
        append_log(entry)
        append_dead_end(entry)
        write_leaderboard()
        print(f"[CRASH -> REVERTED] {args.description}\n{out_m[-1200:]}")
        return 1

    new_score = float(metrics[PRIMARY_METRIC])
    delta_pct = ((new_score - prev_best) / abs(prev_best) * 100.0) if (prev_best is not None and prev_best != 0) else 0.0
    mad, conf = compute_mad_confidence(seg_runs, new_score, prev_best)

    # First run in a segment establishes baseline automatically (if checks pass)
    is_first = prev_best is None
    improved = is_first or is_improvement(new_score, prev_best, args.keep_on_tie)

    if not improved:
        reason = f"{PRIMARY_METRIC}={new_score:.4f} did not beat best={prev_best:.4f} ({delta_pct:+.2f}%)"
        if not args.no_git:
            revert_code_changes()
        entry = {
            "type": "run",
            "segment": seg,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "commit": git_head(),
            "status": "discard",
            "description": args.description,
            "hypothesis": args.hypothesis or "",
            "learning": args.learning or "",
            "reason": reason,
            "metrics": metrics,
            "timings_s": {**timings, "measure_total": round(dt_m, 2), "checks_total": 0.0},
            "delta_pct": round(delta_pct, 3),
            "mad": mad,
            "confidence": conf,
        }
        append_log(entry)
        append_dead_end(entry)
        write_leaderboard()
        for ln in diag:
            print(ln)
        print(f"\n[DISCARD -> REVERTED] {reason} (skipped checks.sh, saved ~35s)")
        return 2

    # 3. Candidate beat best -> run full correctness backpressure checks!
    rc_c, out_c, dt_c = run_cmd([str(CHECKS_SH)], timeout_s=600)
    if rc_c != 0:
        reason = f"checks.sh failed (rc={rc_c}): {out_c[-600:].strip()}"
        if not args.no_git:
            revert_code_changes()
        entry = {
            "type": "run",
            "segment": seg,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "commit": git_head(),
            "status": "checks_failed",
            "description": args.description,
            "hypothesis": args.hypothesis or "",
            "learning": args.learning or "",
            "reason": reason[:500],
            "metrics": metrics,
            "timings_s": {**timings, "measure_total": round(dt_m, 2), "checks_total": round(dt_c, 2)},
            "delta_pct": round(delta_pct, 3),
            "mad": mad,
            "confidence": conf,
        }
        append_log(entry)
        append_dead_end(entry)
        write_leaderboard()
        print(f"[CHECKS_FAILED -> REVERTED] {args.description} (bench was {new_score:.4f}, {delta_pct:+.2f}%)\n{out_c[-1500:]}")
        return 1

    # 4. KEEP -> auto-commit!
    status = "baseline" if is_first else "keep"
    commit_sha = git_head()
    if not args.no_git and status == "keep":
        ok_c, info_c = commit_kept_changes(args.description, prev_best, new_score)
        if not ok_c:
            print(f"WARNING: git commit failed: {info_c}", file=sys.stderr)
        else:
            commit_sha = info_c

    entry = {
        "type": "run",
        "segment": seg,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "commit": commit_sha,
        "status": status,
        "description": args.description,
        "hypothesis": args.hypothesis or "",
        "learning": args.learning or "",
        "metrics": metrics,
        "timings_s": {**timings, "measure_total": round(dt_m, 2), "checks_total": round(dt_c, 2)},
        "delta_pct": round(delta_pct, 3),
        "mad": mad,
        "confidence": conf,
    }
    append_log(entry)
    write_leaderboard()

    for ln in diag:
        print(ln)
    conf_note = ""
    if conf is not None:
        conf_note = f" | MAD={mad:.3f}, confidence={conf:.2f}x"
        if conf < 1.0:
            conf_note += " (LOW CONFIDENCE <1.0x — consider a verification rerun!)"
    print(
        f"\n[{status.upper()} -> COMMITTED `{commit_sha}`] {PRIMARY_METRIC}={new_score:.4f} ({delta_pct:+.2f}%){conf_note} | "
        f"measure={dt_m:.1f}s, checks={dt_c:.1f}s"
    )
    return 0


def cmd_new_segment(args: argparse.Namespace) -> int:
    entries = load_log()
    seg, _ = current_segment(entries)
    new_seg = seg + 1
    append_log({
        "type": "segment",
        "segment": new_seg,
        "name": args.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(f"Started segment {new_seg}: {args.name}")
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    entries = load_log()
    seg, seg_runs = current_segment(entries)
    best = best_in_segment(seg_runs)
    print(f"Segment: {seg} | Total runs in segment: {len(seg_runs)}")
    if not best:
        print("No baseline recorded yet. Run: python3 .auto/run_experiment.py baseline --description initial-baseline")
        return 0
    m = best["metrics"]
    print(f"Best ({best['status']} @ `{best['commit']}`): {PRIMARY_METRIC}={m[PRIMARY_METRIC]:.4f} | {best['description']}")
    if "e2e_rl_step_ms" in m:
        print(
            f"  E2E RL Step: {m.get('e2e_rl_step_ms', 0):.1f} ms "
            f"(GRPO G=4: {m.get('e2e_grpo_ms', 0):.1f} ms | FwdOnly: {m.get('e2e_fwd_only_ms', 0):.1f} ms | "
            f"ELM FwdBwd: {m.get('real_fwdbwd_ms', 0):.1f} ms)"
        )
    print(
        f"  Decode: {m.get('decode_tok_s', 0):.2f} tok/s ({m.get('decode_ms_tok', 0):.2f} ms/tok, {m.get('roofline_decode_bw_pct', 0):.2f}% of 960 GB/s) | "
        f"Prefill: {m.get('prefill_tok_s', 0):.1f} tok/s | 64K DecAttn: {m.get('dk_64k_48pass_ms', 0):.2f} ms"
    )
    print(
        f"  Train 12K P=3: {m.get('train_p3_step_s', 0):.2f} s ({m.get('train_p3_tok_s', 0):.1f} tok/s) | "
        f"MsgGate: {m.get('message_gate_ms', 0):.2f} ms | AttnOps: {m.get('attn_ops_ms', 0):.2f} ms | MoE: {m.get('moe_nvfp4_ms', 0):.2f} ms"
    )
    print(f"  Resources: Peak VRAM={m.get('peak_vram_gib', 0):.3f} GiB (<22.5) | Arena HWM={m.get('arena_hwm_mib', 0):.1f} MiB | PCIe={m.get('pcie_overlap_pct', 0):.1f}%")
    kept = sum(1 for r in seg_runs if r["status"] == "keep")
    disc = sum(1 for r in seg_runs if r["status"] == "discard")
    fail = sum(1 for r in seg_runs if r["status"] in ("crash", "checks_failed"))
    print(f"  History: {kept} kept, {disc} discarded, {fail} crashed/check-failed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Atomic pi-autoresearch 2.0-style runner for Antigravity")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("baseline", help="Run measure + checks and record baseline")
    pb.add_argument("--description", default="initial-baseline")
    pb.add_argument("--learning", default="")
    pb.add_argument("--seq-len", type=int, default=None)
    pb.add_argument("--synthetic", action="store_true", help="Fast synthetic decode mode (default)")
    pb.add_argument("--real", action="store_true", help="Use real TML-d24-varloop-research checkpoint")

    pr = sub.add_parser("run", help="Atomic run: measure -> bench-first gate -> checks -> commit/revert -> log")
    pr.add_argument("--description", required=True, help="Short description of this experiment")
    pr.add_argument("--hypothesis", default="", help="Why this change should improve the roofline bottleneck")
    pr.add_argument("--learning", default="", help="Key takeaway from the previous run")
    pr.add_argument("--keep-on-tie", action="store_true", help="Keep if score ties (e.g. simplification)")
    pr.add_argument("--no-git", action="store_true", help="Do not auto-commit or auto-revert")
    pr.add_argument("--seq-len", type=int, default=None)
    pr.add_argument("--synthetic", action="store_true", help="Fast synthetic decode mode (default)")
    pr.add_argument("--real", action="store_true", help="Use real TML-d24-varloop-research checkpoint")

    ps = sub.add_parser("new-segment", help="Start a new experiment segment")
    ps.add_argument("--name", required=True)

    sub.add_parser("status", help="Show best run and bottleneck summary")

    args = ap.parse_args()
    if args.cmd == "baseline":
        return cmd_baseline(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "new-segment":
        return cmd_new_segment(args)
    if args.cmd == "status":
        return cmd_status(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
