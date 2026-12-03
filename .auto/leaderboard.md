# Inkling-2-Mini Auto-Research Leaderboard

| # | Seg | Status | Commit | Score | Delta % | E2E RL Step (ms) | GRPO G=4 (ms) | Decode (tok/s) | 64K DecAttn (ms) | 12K Train P=3 (s / tok/s) | VRAM (GiB) | Description |
|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 | **baseline** | `75e8abd` | 98.76 | +0.00% | — | — | 2.28 | 122.94 | 20.20s / 608 | 19.79 | initial-baseline |
| 2 | 0 | **keep** | `300196e` | 890.97 | +802.18% | — | — | 446.55 | 3.11 | 16.42s / 748 | 19.79 | swarm-merged-combined |
| 3 | 0 | **keep** | `300196e` | 1208.96 | +35.69% | — | — | 21.92 | 3.12 | 16.48s / 746 | 19.79 | swarm-merged-real-verify |
| 4 | 1 | **baseline** | `476e3e8` | 99.13 | +0.00% | — | — | 22.07 | 3.12 | 16.91s / 727 | 19.81 | round2-mxfp8-fixed-baseline |
| 5 | 1 | **keep** | `14c2fae` | 171.80 | +73.30% | — | — | 68.19 | 3.65 | 14.87s / 827 | 19.81 | round2-swarm-merged-real |
| 6 | 2 | **baseline** | `7d30938` | 132.84 | +0.00% | — | — | 69.72 | 3.23 | 8.03s / 1531 | 19.83 | round3-swarm-merged-real |
| 7 | 4 | **baseline** | `f99d9d8` | 114.85 | +0.00% | — | — | 83.19 | 3.10 | 6.96s / 1765 | 19.83 | round5-swarm-merged-real |
| 8 | 6 | **baseline** | `5c8767f` | 99.63 | +0.00% | — | — | 81.45 | 3.12 | 6.74s / 1823 | 19.81 | round7-final-verified-real |
| 9 | 7 | **baseline** | `a5c7f3b` | 99.56 | +0.00% | 4463 | 2849 | 81.02 | 3.13 | 6.83s / 1799 | 19.83 | round8-e2e-unit-baseline |
| 10 | 8 | **baseline** | `a9028c3` | 101.55 | +0.00% | 1945 | 700 | 80.17 | 3.12 | 6.71s / 1832 | 20.28 | round9-dspark-http-baseline |
| 11 | 8 | **keep** | `d3c4b01` | 104.88 | +3.28% | 1978 | 712 | 80.31 | 3.14 | 6.68s / 1839 | 20.27 | round9-consolidated-merge |
| 12 | 8 | **keep** | `158eb6a` | 106.74 | +1.77% | 1935 | 699 | 80.71 | 3.11 | 6.66s / 1846 | 20.28 | round9-clean-consolidated |
| 13 | 8 | **keep** | `29b15a5` | 130.70 | +22.45% | 1785 | 561 | 80.96 | 3.13 | 6.67s / 1843 | 20.29 | round10-consolidated-merge |
| 14 | 8 | **keep** | `f4da141` | 151.48 | +15.89% | 1157 | 511 | 80.62 | 3.14 | 6.64s / 1849 | 20.29 | round11-consolidated-merge |
| 15 | 8 | **keep** | `58ee7d2` | 154.62 | +2.08% | 1153 | 520 | 81.29 | 3.18 | 6.57s / 1870 | 20.46 | round12-consolidated-merge: W8A16 DSpark + HIP-Graphed commit + init pre-autotune + coalesced MoE/CE + T<48 TM6/TM8 cached TTFT |
| 16 | 8 | **crash** | `2cee610` | — | — | — | — | — | — | — | — | round12-consolidated-audited: W8A16 DSpark + init pre-autotune + coalesced MoE/CE + T<48 TM6/TM8 cached TTFT (reverted B<=4 dedup ping-pong) |
| 17 | 8 | **discard** | `2e331b4` | 154.01 | -0.40% | 1145 | 508 | 81.26 | 3.15 | 6.58s / 1867 | 20.46 | round12-consolidated-audited: W8A16 DSpark + init pre-autotune + coalesced MoE/CE + T<48 TM6/TM8 cached TTFT (reverted B<=4 dedup ping-pong) |
| 18 | 8 | **keep** | `2e331b4` | 156.34 | +1.11% | 1145 | 511 | 81.12 | 3.15 | 6.56s / 1874 | 20.44 | round12-consolidated-audited-verify: confirm steady-state DSpark + GRPO G=4 508ms + cached TTFT 113ms |
| 19 | 8 | **crash** | `45452bc` | — | — | — | — | — | — | — | — | round13-consolidated-merge: 64B-sector 2x-pipelined WMMA MoE fwd+bwd + Cauchy-Schwarz W8A16 DSpark |
| 20 | 8 | **keep** | `45452bc` | 168.82 | +7.98% | 933 | 450 | 81.15 | 3.14 | 6.59s / 1864 | 20.46 | round13-consolidated-merge: 64B-sector 2x-pipelined WMMA MoE fwd+bwd + Cauchy-Schwarz W8A16 DSpark |
| 21 | 8 | **keep** | `89d7b17` | 171.70 | +1.71% | 865 | 441 | 80.92 | 3.16 | 6.53s / 1883 | 20.36 | round14-consolidated-merge: exact-FP32 BlockAttnRes + Split-D MessageGate + high-occ small-T FA2 |
| 22 | 8 | **keep** | `13a4484` | 176.14 | +2.58% | 779 | 444 | 81.09 | 3.15 | 6.54s / 1880 | 20.38 | round15-final-consolidated: in-arena act cache + T>=16 WMMA + bank-conflict-free W8A16 DSpark + Toeplitz FA2 + MALL CE |
| 23 | 8 | **keep** | `13a4484` | 177.51 | +0.78% | 779 | 443 | 81.14 | 3.15 | 6.56s / 1874 | 20.38 | round15-final-steady-state: warm hipRTC steady-state verification |
| 24 | 8 | **keep** | `8ac496b` | 180.49 | +1.68% | 772 | 436 | 81.19 | 3.15 | 6.61s / 1860 | 20.38 | round16-consolidated-merge: assistant header prefill + async SDMA ShortConv + 4-WG/CU B<=4 verify/GRPO + fused online LM-head |
| 25 | 8 | **keep** | `fd18d03` | 183.88 | +1.88% | 753 | 426 | 81.27 | 3.13 | 6.53s / 1883 | 20.39 | round17-consolidated-merge: custom RDNA3 WMMA BF16/FP32 GEMM v2 + zero-bubble B=4 LM-head/W2/MsgGate + packed-LUT MoE bwd |
| 26 | 8 | **keep** | `no code diff to commit` | 189.07 | +2.82% | 721 | 394 | 81.22 | 3.17 | 6.62s / 1855 | 20.39 | 128k-milestone-anchor: exact 128K inference + 128K P=3 training + 3-range SWA writeKvRange |
| 27 | 8 | **keep** | `6d1559c` | 189.52 | +0.24% | 722 | 395 | 81.51 | 3.14 | 6.54s / 1879 | 20.67 | round18-consolidated-merge: RDNA3 WMMA GEMM v3 + 1-wave 3-row B=4 AttnIn/W13/LM-head + OOM-safe 128K train |
