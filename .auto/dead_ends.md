# Dead Ends & Rejected Experiments

Do not re-try these approaches without a structural change:

- **[CRASH]** `2026-12-02T17:18:44` — **round12-consolidated-audited: W8A16 DSpark + init pre-autotune + coalesced MoE/CE + T<48 TM6/TM8 cached TTFT (reverted B<=4 dedup ping-pong)** (no-score)
  - Hypothesis: —
  - Reason / Learning: measure.sh failed (rc=1): ^~~~~~~~~~~~~~~~~
/tmp/comgr-275462-11-31068e/input/attn_ops.hip:6358:37: error: use of undeclared identifier 'w13_dot_nvfp4_row'
 6358 |                     if (m_tile > 3) w13_dot_nvfp4_row(sx3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
      |                                     ^~~~~~~~~~~~~~~~~
fatal error: too many errors emitted, stopping now [-ferror-limit=]
20 errors generated when compiling for gfx1100.

=============================================
[rocm/hiprtc
- **[DISCARD]** `2026-12-02T17:19:51` — **round12-consolidated-audited: W8A16 DSpark + init pre-autotune + coalesced MoE/CE + T<48 TM6/TM8 cached TTFT (reverted B<=4 dedup ping-pong)** (score=154.01)
  - Hypothesis: —
  - Reason / Learning: combined_score=154.0101 did not beat best=154.6230 (-0.40%)
- **[CRASH]** `2026-12-02T18:29:50` — **round13-consolidated-merge: 64B-sector 2x-pipelined WMMA MoE fwd+bwd + Cauchy-Schwarz W8A16 DSpark** (no-score)
  - Hypothesis: —
  - Reason / Learning: measure.sh failed (rc=1): ggingface/hub/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c'...
info: inkling-tinker-server listening on http://127.0.0.1:44301 (iGPU=CPU AVX2, pinned_prefix_swa=false, loopcd=false)
info: [DSpark] gamma=3 steps=1 acc=2/3 avg_tok/step=3.00 propose=1.54ms verify=25.17ms
info: [DSpark] gamma=3 steps=26 acc=51/78 avg_tok/step=2.96 propose=1.44ms verify=21.98ms
info: [DSpark] gamma=3 steps=27 acc=60/81 avg_tok/step=3.2
