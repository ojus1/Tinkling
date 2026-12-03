# Tinkling Benchmarks & Verification Report

All numbers below were measured end-to-end on real **`thinkingmachines/TML-d24-varloop-research`** weights (**26.4B parameters**, 24 physical layers = 4 Global + 20 SWA-1024, 128-expert NVFP4/MXFP8 MoE, VarLoop `P = 3` = 48 layer visits, bundled `mtp.safetensors` 3-layer DSpark speculator) on a **single consumer AMD Radeon RX 7900 XTX (`gfx1100`, 96 CUs, 23.98 GiB GDDR6, 960 GB/s, ROCm 10.2)** with 62 GiB DDR4 host RAM.

---

## 1. Headline End-to-End Performance (`main` @ Round 18)

| Workload / Metric | Initial Baseline | Final (`main` @ Round 18) | Speedup / Delta | Peak Server VRAM |
|---|---:|---:|---:|---:|
| **Composite Autoresearch Score** (Seg-8 anchor = `100.0`) | `101.55` | **`189.52`** | **`+86.6%`** | `20.67 GiB` |
| **Non-Speculative `T=1` Decode** | `2.28 tok/s` | **`81.51 tok/s`** (`12.27 ms/tok`) | **`35.7×`** | `20.67 GiB` |
| **Lossless DSpark Speculative Decode** (raw) | `44.76 tok/s` (R9) | **`112.8–113.2 tok/s`** (`2.58 tok/step`) | **`2.52×`** (`49.5×` vs T=1 base) | `20.67 GiB` |
| **Live OpenAI / Anthropic SSE Streaming (short)** | — | **`142.1–145.6 tok/s`** (`56–60 ms` TTFT) | — | `20.67 GiB` |
| **Live AIME 2025 Reasoning Stream** (OpenAI + Anthropic) | `51.00 tok/s` (R9) | **`108.6–117.5 tok/s`** (`75–84 ms` TTFT) | **`2.13×–2.30×`** | `20.67 GiB` |
| **Live Agentic Multi-Turn Cold TTFT** | `389.0 ms` (R9) | **`113.8 ms`** | **`3.42×` faster** | `20.67 GiB` |
| **Live Agentic Multi-Turn Cached TTFT** (3-Tier Prefix KV) | `283.0 ms` (R9) | **`71.0 ms`** (`63–67 ms` per turn, `709` hits) | **`3.99×` faster** | `20.67 GiB` |
| **E2E RL Step** (`GRPO G=4 + FwdOnly + ELM FwdBwd + AdamW`) | `4,463 ms` (R8) | **`722.3 ms`** | **`6.18×` faster** | `20.67 GiB` |
| **GRPO `G=4` Batched Group Rollout** (`T=0.8`, `16` tok) | `2,849 ms` (R8) | **`395.4 ms`** | **`7.21×` faster** | `20.67 GiB` |
| **64K Decode Attention** (`48` visits projected) | `122.94 ms` | **`3.14 ms`** (`~88%` of 960 GB/s) | **`39.2×` faster** | `19.83 GiB` |
| **12K `P=3` Training Step** (`48` visits Fwd+Bwd) | `20.20 s` (`608 tok/s`) | **`6.48–6.54 s`** (`1,879–1,896 tok/s`) | **`3.09×` faster** | `20.67 GiB` |

---

## 2. Exact Long-Context Inference & `P=3` Training (Up to 128K on Single 24 GiB GPU)

### 2a. Exact Needle-in-a-Haystack (NIAH) via Live `/v1/chat/completions`

Needle buried at ~8% depth (well outside the `W = 1024` SWA window, requiring exact Global attention across all 8 non-shared Global KV visits):

| Context Length | Prompt Tokens | Exact Retrieval | Wall Time | Effective Prefill | Server Peak VRAM | Global KV Mode |
|---|---:|---|---:|---:|---:|---|
| **1.5K** (Chunked + DSpark) | `1,528` | **PASS** (`31415`) | `2.54 s` | `601 tok/s` | `20.56 GiB` | On-GPU VRAM |
| **4K** | `4,070` | **PASS** (`48291`) | `3.1 s` | `1,385 tok/s` | `20.85 GiB` | On-GPU VRAM |
| **32K** | `32,020` | **PASS** (`91537`) | `22.95 s` | `1,395 tok/s` | `21.75 GiB` | On-GPU VRAM |
| **64K** | `65,032` | **PASS** (`58319`) | `61.64 s` | `1,055 tok/s` | `19.84 GiB` | Exact 8-Slot Pinned-DDR4 + 2× Async Staging |
| **128K** | `130,552` | **PASS** (`73942`) | `129.21 s` | `1,010–1,326 tok/s` | **`20.50–21.66 GiB`** | Exact 8-Slot Pinned-DDR4 + 2× Async Staging |
| **Post-128K Recovery** | Multi-turn | **PASS** (`196` cache hits) | `1.43 s` | — | `20.50 GiB` | Clean `cached_kv` + PrefixCache recovery |

### 2b. Long-Sequence `P=3` Real-Weight Training via Tinker API (`/api/v1/forward_backward` + `/api/v1/optim_step`)

Automatically dispatches to tiled `forwardBackwardLongSeq` ([long_seq_train.zig](../src/model/long_seq_train.zig)) for `T > 12,288` with dynamic exact block sizing and automatic NVMe `h_slots` spill (`MemAvailable` guard reserving `>= 18 GiB` host RAM headroom):

| Sequence Length (`P = 3`, 48 visits) | Step 1 Fwd+Bwd | Step 2 Fwd-Only | Loss Drop (`Step 1 → Step 2`) | `grad_norm` | Server Peak VRAM |
|---|---:|---:|---|---:|---:|
| **16K** (`T = 16,384`) | `68.89 s` (`237.8 tok/s`) | `12.49 s` (`1,312.0 tok/s`) | `10.9707 → 10.9487` (`-0.0220`) | `0.0119` | `20.36 GiB` |
| **32K** (`T = 32,768`) | `116.6 s` (`281.0 tok/s`) | `17.9 s` (`1,835.4 tok/s`) | `0.6974 → 0.6919` (`-0.0055`) | `0.0045` | `20.73 GiB` |
| **128K** (`T = 131,072`) | `552.40 s` (`237.3 tok/s`) | `86.20 s` (`1,520.6 tok/s`) | `0.4136 → 0.4067` (`-0.0069`) | `0.0018` | **`20.44 GiB`** |

---

## 3. Live Agentic & Competition Math Evals (`12/12 PASS`, `3/3` AIME 2025)

Measured live over HTTP/1.1 SSE against `inkling-tinker-server` ([test_agentic_evals.py](../tests/test_agentic_evals.py)):

| Category | Test | Protocol | Result | Latency / Speed |
|---|---|---|---|---|
| **Protocol & Grammar** | `GET /v1/models` | OpenAI | **PASS** | HTTP 200 |
| **Protocol & Grammar** | `response_format: json_schema` | OpenAI | **PASS** | `430 ms` (`{"country": "France", "capital": "Paris", "eu_member": true}`) |
| **Protocol & Grammar** | `output_config.format.json_schema` | Anthropic | **PASS** | `177 ms` (`{"product": 391}`) |
| **Protocol & Grammar** | `guided_regex` (`\d{1,3}`) | OpenAI | **PASS** | `75 ms` (`42`) |
| **Protocol & Grammar** | Dual SSE Streaming | OpenAI + Anthropic | **PASS** | OpenAI `60 ms` (`142.1 tok/s`) \| Anthropic `56 ms` (`145.6 tok/s`) |
| **BFCL v4 Agentic** | Simple Function Calling | OpenAI `tool_calls` | **PASS** | `TTFT = 106 ms`, `130.4 tok/s` |
| **BFCL v4 Agentic** | Multiple Function Selection | Anthropic `tool_use` | **PASS** | `TTFT = 157 ms`, `122.6 tok/s` |
| **BFCL v4 Agentic** | 3-Turn Tool Loop + Prefix Cache | Anthropic `/v1/messages` | **PASS** | `t1 = 126 ms`, `t2 = 63 ms` (`310` hits), `t3 = 67 ms` (`386` hits) |
| **BFCL v4 Agentic** | Irrelevance Abstention | OpenAI `tool_choice: auto` | **PASS** | `TTFT = 101 ms`, `tool_calls = 0`, `'Paris.'` |
| **AIME 2025 Math** | 2025 AIME I #1 (thinking) | OpenAI | **PASS** (`70`) | `TTFT = 75 ms`, `108.6 tok/s` (`642` tok in `6.0 s`) |
| **AIME 2025 Math** | 2025 AIME II #2 (thinking) | Anthropic | **PASS** (`49`) | `TTFT = 84 ms`, **`117.5 tok/s`** (`879` tok in `7.6 s`) |
| **AIME 2025 Math** | 2025 AIME II #1 (think + JSON) | OpenAI | **PASS** (`468`) | `TTFT = 107 ms`, **`114.6 tok/s`** (`669` tok in `5.9 s`) |

---

## 4. 18-Round Autonomous Multi-Lane Optimization Progression

Highlights from [`.auto/leaderboard.md`](../.auto/leaderboard.md):

| Milestone | Commit | Score (Seg-8) | E2E RL Step | GRPO `G=4` | `T=1` Decode | DSpark | 12K `P=3` Train | Key Innovations |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Initial Baseline** | `75e8abd` | — | — | — | `2.28 tok/s` | — | `20.20 s` | Initial Zig + ROCm bring-up (`64K DecAttn = 122.94 ms`) |
| **Round 7** | `5c8767f` | — | `4,463 ms` | `2,849 ms` | `81.45 tok/s` | — | `6.74 s` | Split-K FlashDecoding (`3.12 ms`), HIP Graph 2-slot, selective 8-expert GEMV, phase-split FA2 |
| **Round 9 Baseline** | `a9028c3` | `101.55` | `1,945 ms` | `700 ms` | `80.17 tok/s` | `44.76 tok/s` | `6.71 s` | Bundled DSpark + live OpenAI/Anthropic HTTP TTFT/TPS benchmark added |
| **Round 11** | `f4da141` | `151.48` | `1,157 ms` | `511 ms` | `80.62 tok/s` | `94+ tok/s` | `6.64 s` | Batched `B=4` GRPO & DSpark verify HIP Graph + shared prefix KV |
| **Round 12** | `2e331b4` | `156.34` | `1,145 ms` | `511 ms` | `81.12 tok/s` | `109.4 tok/s` | `6.56 s` | W8A16 INT8 DSpark draft + exact BF16 Markov RNN + `T<48` TM6/TM8 cached TTFT |
| **Round 13** | `45452bc` | `168.82` | `933 ms` | `450 ms` | `81.15 tok/s` | `110+ tok/s` | `6.59 s` | 64B-sector 2×-pipelined RDNA3 WMMA small-batch MoE fwd+bwd + Cauchy-Schwarz Markov pruning |
| **Round 14** | `89d7b17` | `171.70` | `865 ms` | `441 ms` | `80.92 tok/s` | `110+ tok/s` | `6.53 s` | Exact-FP32 single-pass BlockAttnRes + deterministic Split-D MessageGate + high-occ small-T FA2 |
| **Round 15** | `13a4484` | `177.51` | `779 ms` | `443 ms` | `81.14 tok/s` | `109.4 tok/s` | `6.56 s` | In-arena activation cache + Toeplitz-WMMA FA2 `rel_bias` + MALL-1024 CE + bank-conflict-free DSpark |
| **Round 16** | `8ac496b` | `180.49` | `772 ms` | `436 ms` | `81.19 tok/s` | `109.4 tok/s` | `6.61 s` | Assistant header prefill + async SDMA ShortConv + 4-WG/CU `B<=4` verify/GRPO + fused online LM head |
| **Round 17** | `fd18d03` | `183.88` | `753 ms` | `426 ms` | `81.27 tok/s` | `112.9 tok/s` | `6.53 s` | Custom RDNA3 WMMA BF16/FP32 GEMM v2 + zero-bubble `B=4` LM-head/W2/MsgGate + packed-LUT MoE bwd |
| **128K Milestone** | `2c4acea` | `189.07` | `721 ms` | `394 ms` | `81.22 tok/s` | `113.2 tok/s` | `6.56 s` | Exact 128K inference + 128K `P=3` training + 3-range SWA `writeKvRange` (`cold_TTFT 161→114 ms`) |
| **Round 18 Final** | `6d1559c` | **`189.52`** | **`722 ms`** | **`395 ms`** | **`81.51 tok/s`** | **`112.8 tok/s`** | **`6.48–6.54 s`** | RDNA3 WMMA GEMM v3 (`192`-WG Stream-K) + 1-wave 3-row `B=4` AttnIn/W13/LM-head + OOM-safe 128K |

---

## 5. Independent Correctness & Anti-Hack Verification Suite

Every kept commit is gated by:
1. **`tests/verify_math_ref.py`** — 6 pure-Python/NumPy FP64 mathematical reference suites (NVFP4/MXFP8 quant, attention ops, Inkling attention + pinned SWA, BlockAttnRes + MessageGate, MoE router + softcapped SwiGLU, softcap-30 CE + RL losses + Muon NS5).
2. **`guards-oracle` (11 independent FP64 GPU oracle guards)**:
   - `fa_global_137` & `fa_swa_pin_1091`: exact FP64 verification of `O`, `dQ`, `dK`, `dV`, **`d_rel_states`**, and `d_sink`
   - `fa_decode_1103` & **`fa_decode_wrapped_swa`** (`q_pos = 2507`, `kv_len = 1024`, `pin = 0 & 19` on both `flashAttnDecode` and `flash_attn_decode_graph_t1`)
   - **`fa_chunked_race_512`**: chunked Global+SWA Fwd+Bwd parity + 5-repeat `T = 512` LDS-race determinism check
   - **`hipblaslt_wmma_odd`**: custom RDNA3 WMMA + Tensile GEMM on non-128-aligned Zipfian shapes (`M = 137, 513`, `NN/NT/TN/TT`, `beta = 0/1`, BF16 & FP32) + `< 2.5 s` anti-stall guard
   - `msg_gate_2304_r64`, `moe_swiglu_ce_prime` (including **signed negative DPO weights**), `engine_convergence_det`
   - `moe_decode_t1_all_fmts` & **`moe_batched_b4_all_fmts`** (`B = 4`, production `I = 1152` across BF16, NVFP4, and MXFP8)
3. **5 Zig GPU/Server Unit Suites** (`test-rocm`, `test-attn`, `test-moe`, `test-model` [10/10 incl. 128K tiled `P=3` gradient parity, DPO signed-weight CE, immutable snapshot isolation, `owned_kv ↔ cached_kv` cycle], `test-server`).
4. **Real-Weight Parity Canaries**: English factual canary (`logp(" Paris") = -1.293 > -1.5`), HIP-Graph `T=1` vs eager prefill max logprob diff (`0.0099 < 0.08`), lossless `dspark_parity_ok = true` (`avg_tok/step = 2.58 >= 2.0`), `G=4` greedy parity, `32K` swarm gate (`tests/test_long_context.py --mode swarm32k`), and full-length `128K` gate (`--mode full128k`).
