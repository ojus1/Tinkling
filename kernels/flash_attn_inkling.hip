// Inkling-2-Mini FlashAttention-2 (Forward + Backward + Decode) for AMD RX 7900 XTX (gfx1100, Wave32)
// Self-contained hipRTC source (zero external C++ headers).
//
// Features:
//   - GQA (24:8 or any H_q % H_kv == 0), head_dim <= 128 (optimized for head_dim = 128)
//   - Global full causal (sliding_window == 0) & SWA-1024 (sliding_window > 0)
//   - Prefix-Pinned SWA toggle (pinned_prefix_len > 0): attends to [0, pinned_prefix_len) U [i - window + 1, i]
//   - NoPE + Query-Dependent Relative Position Bias (rel_extent = 1024):
//       * Explicit mode: rel_logits [H_q, T, rel_extent] FP32 -> d_rel_logits [H_q, T, rel_extent] FP32
//       * Fused low-rank mode: rel_states [T, H_q, d_rel] BF16 @ rel_proj [d_rel, rel_extent] BF16 -> d_rel_states [T, H_q, d_rel] BF16
//       * Fast zero-bias inner loop for far tiles (q_start >= k_end + rel_extent - 1)
//   - Per-token, per-head Learnable Attention Sink (sink [H_q, T] FP32):
//       * Fwd: online softmax initialized with m_i = sink[h, i], l_i = 1.0f
//       * Bwd: exact d_sink[h, i] = -exp(sink[h, i] - lse[h, i]) * D_i
//   - Atomic-free deterministic Backward (preprocess + bwd_dkv + bwd_dq), zero dQ_fp32 scratch buffer!
//   - Fast single-token Wave32 Split-K Decode kernel (flash_attn_decode_inkling) for KV-cached sampling.

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FA_BR 32u
#define FA_BC 32u
#define FA_WARPS 8u
#define FA_ROWS_PER_WARP 4u
#define FA_D_PAD 136u
#define FA_NEG_INF (-1e30f)

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    u32 bits = ((u32)x) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return (u16)(bits >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor(val, 16, 32);
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 32));
    val = fmaxf(val, __shfl_xor(val, 8, 32));
    val = fmaxf(val, __shfl_xor(val, 4, 32));
    val = fmaxf(val, __shfl_xor(val, 2, 32));
    val = fmaxf(val, __shfl_xor(val, 1, 32));
    return val;
}

__device__ __forceinline__ bool is_attended(
    u32 i,
    u32 j,
    u32 sliding_window,
    u32 pinned_prefix_len
) {
    if (j > i) return false;
    if (sliding_window == 0u) return true;
    if (j < pinned_prefix_len) return true;
    return (i - j) < sliding_window;
}

// Compute the 1 or 2 disjoint KV tile ranges for a Q-block [q_start, q_end)
__device__ __forceinline__ void compute_kv_ranges(
    u32 q_start,
    u32 q_end,
    u32 sliding_window,
    u32 pinned_prefix_len,
    u32* r0_start,
    u32* r0_end,
    u32* r1_start,
    u32* r1_end
) {
    if (sliding_window == 0u) {
        *r0_start = 0u;
        *r0_end = 0u;
        *r1_start = 0u;
        *r1_end = q_end;
        return;
    }

    u32 win_min = (q_start >= sliding_window - 1u) ? (q_start - (sliding_window - 1u)) : 0u;
    u32 win_tile_start = (win_min / FA_BC) * FA_BC;

    if (pinned_prefix_len == 0u) {
        *r0_start = 0u;
        *r0_end = 0u;
        *r1_start = win_tile_start;
        *r1_end = q_end;
        return;
    }

    u32 pin_eff = (pinned_prefix_len < q_end) ? pinned_prefix_len : q_end;
    u32 pin_tile_end = ((pin_eff + FA_BC - 1u) / FA_BC) * FA_BC;

    if (pin_tile_end >= win_tile_start) {
        *r0_start = 0u;
        *r0_end = 0u;
        *r1_start = 0u;
        *r1_end = q_end;
    } else {
        *r0_start = 0u;
        *r0_end = pin_tile_end;
        *r1_start = win_tile_start;
        *r1_end = q_end;
    }
}

// ============================================================================
// 1. FlashAttention-2 Forward Kernel
//    Grid: (ceil(T / 32), H_q), Block: 256 threads (8 Wave32 warps, 4 Q rows/warp)
//    Q, O: [T, H_q, D] BF16
//    K, V: [T, H_kv, D] BF16
//    LSE:  [H_q, T] FP32
//    rel_logits (optional): [H_q, T, rel_extent] FP32
//    rel_states (optional, fused mode when rel_logits == null): [T, H_q, d_rel] BF16
//    rel_proj   (optional, fused mode): [d_rel, rel_extent] BF16
//    sink       (optional): [H_q, T] FP32
// ============================================================================

extern "C" __global__ void flash_attn_inkling_fwd(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const float* __restrict__ rel_logits,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    u32 q_blk = blockIdx.x;
    u32 h_q = blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_BR < T) ? (q_start + FA_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;

    // Persistent per-warp registers for 4 query rows
    float q_reg[FA_ROWS_PER_WARP][4];
    float o_reg[FA_ROWS_PER_WARP][4];
    float m_reg[FA_ROWS_PER_WARP];
    float l_reg[FA_ROWS_PER_WARP];
    float rs_reg[FA_ROWS_PER_WARP]; // fused rel_states (lane < d_rel)

    u32 q_row_base = q_start + warp_id * FA_ROWS_PER_WARP;

    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 i = q_row_base + r;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (i < T && d < D) {
                q_reg[r][c] = bf16_to_f32(Q[((u64)i * H_q + h_q) * D + d]);
            } else {
                q_reg[r][c] = 0.0f;
            }
            o_reg[r][c] = 0.0f;
        }
        if (has_fused_rel && i < T && lane < d_rel) {
            rs_reg[r] = bf16_to_f32(rel_states[((u64)i * H_q + h_q) * d_rel + lane]);
        } else {
            rs_reg[r] = 0.0f;
        }
        if (sink != nullptr && i < T) {
            m_reg[r] = sink[(u64)h_q * T + i];
            l_reg[r] = 1.0f;
        } else {
            m_reg[r] = FA_NEG_INF;
            l_reg[r] = 0.0f;
        }
    }

    __shared__ u16 sK[FA_BC][FA_D_PAD];
    __shared__ u16 sV[FA_BC][FA_D_PAD];
    __shared__ float sS[FA_BR][FA_BC + 1u];

    u32 ranges[2][2];
    compute_kv_ranges(
        q_start, q_end, sliding_window, pinned_prefix_len,
        &ranges[0][0], &ranges[0][1], &ranges[1][0], &ranges[1][1]
    );

    for (u32 rng = 0u; rng < 2u; ++rng) {
        u32 r_start = ranges[rng][0];
        u32 r_end = ranges[rng][1];
        for (u32 k_start = r_start; k_start < r_end; k_start += FA_BC) {
            u32 k_end = (k_start + FA_BC < T) ? (k_start + FA_BC) : T;
            u32 tile_k_len = k_end - k_start;

            // Cooperative load of sK and sV (256 threads load 32 * D elements)
            u32 total_elems = FA_BC * D;
            for (u32 idx = tid; idx < total_elems; idx += 256u) {
                u32 kj = idx / D;
                u32 d = idx - kj * D;
                if (kj < tile_k_len) {
                    u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * D + d;
                    sK[kj][d] = K[kv_off];
                    sV[kj][d] = V[kv_off];
                } else {
                    sK[kj][d] = 0u;
                    sV[kj][d] = 0u;
                }
            }
            __syncthreads();

            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);
            bool tile_full_unmasked =
                (k_end <= q_start) &&
                (tile_k_len == FA_BC) &&
                (sliding_window == 0u ||
                 k_end <= pinned_prefix_len ||
                 ((q_end - 1u) - k_start) < sliding_window);

            // Step 1: Compute QK^T (+ optional relative bias + mask) -> sS[32][32]
            if (tile_full_unmasked && !tile_has_rel) {
                // FAST PATH: zero-bias, zero-mask inner loop for far global or far prefix-pinned tiles!
                for (u32 kj = 0u; kj < FA_BC; ++kj) {
                    float k_val[4];
                    #pragma unroll
                    for (u32 c = 0u; c < 4u; ++c) {
                        u32 d = lane + c * 32u;
                        k_val[c] = (d < D) ? bf16_to_f32(sK[kj][d]) : 0.0f;
                    }
                    #pragma unroll
                    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                        float dot = fmaf(q_reg[r][0], k_val[0],
                                    fmaf(q_reg[r][1], k_val[1],
                                    fmaf(q_reg[r][2], k_val[2],
                                         q_reg[r][3] * k_val[3])));
                        dot = warp_reduce_sum(dot);
                        if (lane == 0u) {
                            sS[warp_id * FA_ROWS_PER_WARP + r][kj] = dot * scale;
                        }
                    }
                }
            } else {
                // GENERAL PATH: near tiles (with rel_bias) and/or causal/SWA boundary tiles
                for (u32 kj = 0u; kj < FA_BC; ++kj) {
                    u32 j = k_start + kj;
                    float k_val[4];
                    if (kj < tile_k_len) {
                        #pragma unroll
                        for (u32 c = 0u; c < 4u; ++c) {
                            u32 d = lane + c * 32u;
                            k_val[c] = (d < D) ? bf16_to_f32(sK[kj][d]) : 0.0f;
                        }
                    } else {
                        #pragma unroll
                        for (u32 c = 0u; c < 4u; ++c) k_val[c] = 0.0f;
                    }

                    #pragma unroll
                    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                        u32 i = q_row_base + r;
                        bool valid = (i < T) && (kj < tile_k_len) && is_attended(i, j, sliding_window, pinned_prefix_len);
                        if (valid) {
                            float dot = fmaf(q_reg[r][0], k_val[0],
                                        fmaf(q_reg[r][1], k_val[1],
                                        fmaf(q_reg[r][2], k_val[2],
                                             q_reg[r][3] * k_val[3])));
                            dot = warp_reduce_sum(dot) * scale;

                            if (tile_has_rel) {
                                u32 dist = i - j;
                                if (dist < rel_extent) {
                                    if (has_explicit_rel) {
                                        if (lane == 0u) {
                                            dot += rel_logits[((u64)h_q * T + i) * rel_extent + dist];
                                        }
                                    } else {
                                        float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                                        float rb = warp_reduce_sum(rs_reg[r] * rp);
                                        dot += rb;
                                    }
                                }
                            }
                            if (lane == 0u) {
                                sS[warp_id * FA_ROWS_PER_WARP + r][kj] = dot;
                            }
                        } else {
                            if (lane == 0u) {
                                sS[warp_id * FA_ROWS_PER_WARP + r][kj] = FA_NEG_INF;
                            }
                        }
                    }
                }
            }

            // Ensure warp's own lane 0 writes to sS are visible to all lanes of the warp
            // (Wave32 executes in lockstep on gfx1100; __threadfence_block not needed inside warp,
            //  but __syncthreads is cheap and guarantees visibility across all warps before next phase)
            __syncthreads();

            // Step 2: Online Softmax across Bc = 32 keys (1 lane per key!)
            #pragma unroll
            for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                u32 s_row = warp_id * FA_ROWS_PER_WARP + r;
                float score = sS[s_row][lane];
                float m_tile = warp_reduce_max(score);

                if (m_tile > (FA_NEG_INF * 0.5f)) {
                    float m_new = fmaxf(m_reg[r], m_tile);
                    float alpha = (m_reg[r] > (FA_NEG_INF * 0.5f)) ? expf(m_reg[r] - m_new) : 0.0f;
                    float p = (score > (FA_NEG_INF * 0.5f)) ? expf(score - m_new) : 0.0f;
                    float l_tile = warp_reduce_sum(p);

                    l_reg[r] = l_reg[r] * alpha + l_tile;
                    m_reg[r] = m_new;
                    sS[s_row][lane] = p;

                    #pragma unroll
                    for (u32 c = 0u; c < 4u; ++c) {
                        o_reg[r][c] *= alpha;
                    }
                } else {
                    sS[s_row][lane] = 0.0f;
                }
            }
            __syncthreads();

            // Step 3: Accumulate P @ V into o_reg
            for (u32 kj = 0u; kj < tile_k_len; ++kj) {
                float v_val[4];
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    v_val[c] = (d < D) ? bf16_to_f32(sV[kj][d]) : 0.0f;
                }
                #pragma unroll
                for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                    float p_rj = sS[warp_id * FA_ROWS_PER_WARP + r][kj];
                    #pragma unroll
                    for (u32 c = 0u; c < 4u; ++c) {
                        o_reg[r][c] = fmaf(p_rj, v_val[c], o_reg[r][c]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Finalize: normalize O and write LSE
    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 i = q_row_base + r;
        if (i < T) {
            float inv_l = (l_reg[r] > 0.0f) ? (1.0f / l_reg[r]) : 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 d = lane + c * 32u;
                if (d < D) {
                    O[((u64)i * H_q + h_q) * D + d] = f32_to_bf16(o_reg[r][c] * inv_l);
                }
            }
            if (lane == 0u && LSE != nullptr) {
                LSE[(u64)h_q * T + i] = m_reg[r] + logf(l_reg[r]);
            }
        }
    }
}

// ============================================================================
// 2A. FlashAttention-2 Backward Preprocess:
//     Computes D[h, i] = dot(dO[i, h], O[i, h])
//     and exact d_sink[h, i] = -exp(sink[h, i] - LSE[h, i]) * D[h, i]
//     Grid: (ceil(H_q * T / 8), 1), Block: 256 (8 Wave32 warps, 1 warp per (h, i))
// ============================================================================

extern "C" __global__ void flash_attn_inkling_bwd_preprocess(
    const u16* __restrict__ O,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ sink,
    float* __restrict__ D_buf,
    float* __restrict__ d_sink,
    u32 T,
    u32 H_q,
    u32 D
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 idx = blockIdx.x * warps_per_block + warp_in_block;
    u32 total = H_q * T;
    if (idx >= total) return;

    u32 h_q = idx / T;
    u32 i = idx - h_q * T;
    u64 base = ((u64)i * H_q + h_q) * D;

    float dot = 0.0f;
    for (u32 d = lane; d < D; d += 32u) {
        dot = fmaf(bf16_to_f32(dO[base + d]), bf16_to_f32(O[base + d]), dot);
    }
    dot = warp_reduce_sum(dot);

    if (lane == 0u) {
        D_buf[idx] = dot;
        if (sink != nullptr && d_sink != nullptr) {
            float p_sink = expf(sink[idx] - LSE[idx]);
            d_sink[idx] = -p_sink * dot;
        }
    }
}

// ============================================================================
// 2B. FlashAttention-2 Backward Pass 1: dK, dV (Atomic-Free, GQA-accumulated)
//     Grid: (ceil(T / 32), H_kv), Block: 256 (8 Wave32 warps, 4 KV rows/warp)
// ============================================================================

extern "C" __global__ void flash_attn_inkling_bwd_dkv(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const float* __restrict__ rel_logits,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dK,
    u16* __restrict__ dV,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    u32 k_blk = blockIdx.x;
    u32 h_kv = blockIdx.y;
    if (h_kv >= H_kv) return;

    u32 k_start = k_blk * FA_BC;
    if (k_start >= T) return;
    u32 k_end = (k_start + FA_BC < T) ? (k_start + FA_BC) : T;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    u32 gqa_ratio = H_q / H_kv;
    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;

    // Load 4 KV rows into warp registers and zero-init dK, dV accumulators
    float k_reg[FA_ROWS_PER_WARP][4];
    float v_reg[FA_ROWS_PER_WARP][4];
    float dk_reg[FA_ROWS_PER_WARP][4];
    float dv_reg[FA_ROWS_PER_WARP][4];

    u32 k_row_base = k_start + warp_id * FA_ROWS_PER_WARP;
    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 j = k_row_base + r;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (j < T && d < D) {
                u64 kv_off = ((u64)j * H_kv + h_kv) * D + d;
                k_reg[r][c] = bf16_to_f32(K[kv_off]);
                v_reg[r][c] = bf16_to_f32(V[kv_off]);
            } else {
                k_reg[r][c] = 0.0f;
                v_reg[r][c] = 0.0f;
            }
            dk_reg[r][c] = 0.0f;
            dv_reg[r][c] = 0.0f;
        }
    }

    __shared__ u16 sQ[FA_BR][FA_D_PAD];
    __shared__ u16 sdO[FA_BR][FA_D_PAD];
    __shared__ float sLSE[FA_BR];
    __shared__ float sD[FA_BR];
    __shared__ u16 sRS[FA_BR][32]; // for fused rel_states (d_rel <= 32)

    // Q tile range that can attend to any key in [k_start, k_end)
    u32 q_tile_start = (k_start / FA_BR) * FA_BR;
    u32 q_limit;
    if (sliding_window == 0u || k_start < pinned_prefix_len) {
        q_limit = T;
    } else {
        u32 max_q = k_end + sliding_window - 1u;
        q_limit = (max_q < T) ? max_q : T;
    }

    for (u32 h_g = 0u; h_g < gqa_ratio; ++h_g) {
        u32 h_q = h_kv * gqa_ratio + h_g;

        for (u32 q_start = q_tile_start; q_start < q_limit; q_start += FA_BR) {
            u32 q_end = (q_start + FA_BR < T) ? (q_start + FA_BR) : T;
            u32 tile_q_len = q_end - q_start;
            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);

            // Cooperative load of sQ, sdO, sLSE, sD (+ optional sRS)
            u32 total_elems = FA_BR * D;
            for (u32 idx = tid; idx < total_elems; idx += 256u) {
                u32 qi = idx / D;
                u32 d = idx - qi * D;
                if (qi < tile_q_len) {
                    u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * D + d;
                    sQ[qi][d] = Q[q_off];
                    sdO[qi][d] = dO[q_off];
                } else {
                    sQ[qi][d] = 0u;
                    sdO[qi][d] = 0u;
                }
            }
            if (tid < FA_BR) {
                if (tid < tile_q_len) {
                    u64 meta_off = (u64)h_q * T + (q_start + tid);
                    sLSE[tid] = LSE[meta_off];
                    sD[tid] = D_buf[meta_off];
                } else {
                    sLSE[tid] = 0.0f;
                    sD[tid] = 0.0f;
                }
            }
            if (tile_has_rel && has_fused_rel) {
                u32 rs_elems = FA_BR * d_rel;
                for (u32 idx = tid; idx < rs_elems; idx += 256u) {
                    u32 qi = idx / d_rel;
                    u32 rr = idx - qi * d_rel;
                    if (qi < tile_q_len) {
                        sRS[qi][rr] = rel_states[((u64)(q_start + qi) * H_q + h_q) * d_rel + rr];
                    } else {
                        sRS[qi][rr] = 0u;
                    }
                }
            }
            __syncthreads();

            for (u32 qi = 0u; qi < tile_q_len; ++qi) {
                u32 i = q_start + qi;
                float q_val[4];
                float do_val[4];
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    q_val[c] = (d < D) ? bf16_to_f32(sQ[qi][d]) : 0.0f;
                    do_val[c] = (d < D) ? bf16_to_f32(sdO[qi][d]) : 0.0f;
                }
                float lse_i = sLSE[qi];
                float D_i = sD[qi];
                float rs_qi = (tile_has_rel && has_fused_rel && lane < d_rel) ? bf16_to_f32(sRS[qi][lane]) : 0.0f;

                #pragma unroll
                for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                    u32 j = k_row_base + r;
                    if (j < T && is_attended(i, j, sliding_window, pinned_prefix_len)) {
                        float dot_qk = fmaf(k_reg[r][0], q_val[0],
                                       fmaf(k_reg[r][1], q_val[1],
                                       fmaf(k_reg[r][2], q_val[2],
                                            k_reg[r][3] * q_val[3])));
                        dot_qk = warp_reduce_sum(dot_qk) * scale;

                        if (tile_has_rel) {
                            u32 dist = i - j;
                            if (dist < rel_extent) {
                                if (has_explicit_rel) {
                                    dot_qk += rel_logits[((u64)h_q * T + i) * rel_extent + dist];
                                } else {
                                    float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                                    dot_qk += warp_reduce_sum(rs_qi * rp);
                                }
                            }
                        }

                        float p_ij = expf(dot_qk - lse_i);

                        float dp_ij = fmaf(v_reg[r][0], do_val[0],
                                      fmaf(v_reg[r][1], do_val[1],
                                      fmaf(v_reg[r][2], do_val[2],
                                           v_reg[r][3] * do_val[3])));
                        dp_ij = warp_reduce_sum(dp_ij);

                        float ds_ij = p_ij * (dp_ij - D_i);
                        float ds_scaled = ds_ij * scale;

                        #pragma unroll
                        for (u32 c = 0u; c < 4u; ++c) {
                            dv_reg[r][c] = fmaf(p_ij, do_val[c], dv_reg[r][c]);
                            dk_reg[r][c] = fmaf(ds_scaled, q_val[c], dk_reg[r][c]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Store dK and dV in BF16 (zero atomics!)
    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 j = k_row_base + r;
        if (j < T) {
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 d = lane + c * 32u;
                if (d < D) {
                    u64 kv_off = ((u64)j * H_kv + h_kv) * D + d;
                    dK[kv_off] = f32_to_bf16(dk_reg[r][c]);
                    dV[kv_off] = f32_to_bf16(dv_reg[r][c]);
                }
            }
        }
    }
}

// ============================================================================
// 2C. FlashAttention-2 Backward Pass 2: dQ + d_rel_logits (or d_rel_states) (Atomic-Free!)
//     Grid: (ceil(T / 32), H_q), Block: 256 (8 Wave32 warps, 4 Q rows/warp)
// ============================================================================

extern "C" __global__ void flash_attn_inkling_bwd_dq(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const float* __restrict__ rel_logits,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ,
    float* __restrict__ d_rel_logits,
    u16* __restrict__ d_rel_states,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    u32 q_blk = blockIdx.x;
    u32 h_q = blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_BR < T) ? (q_start + FA_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;

    float q_reg[FA_ROWS_PER_WARP][4];
    float do_reg[FA_ROWS_PER_WARP][4];
    float dq_reg[FA_ROWS_PER_WARP][4];
    float lse_reg[FA_ROWS_PER_WARP];
    float D_reg[FA_ROWS_PER_WARP];
    float rs_reg[FA_ROWS_PER_WARP];
    float drs_reg[FA_ROWS_PER_WARP];

    u32 q_row_base = q_start + warp_id * FA_ROWS_PER_WARP;
    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 i = q_row_base + r;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (i < T && d < D) {
                u64 q_off = ((u64)i * H_q + h_q) * D + d;
                q_reg[r][c] = bf16_to_f32(Q[q_off]);
                do_reg[r][c] = bf16_to_f32(dO[q_off]);
            } else {
                q_reg[r][c] = 0.0f;
                do_reg[r][c] = 0.0f;
            }
            dq_reg[r][c] = 0.0f;
        }
        if (i < T) {
            u64 meta_off = (u64)h_q * T + i;
            lse_reg[r] = LSE[meta_off];
            D_reg[r] = D_buf[meta_off];
        } else {
            lse_reg[r] = 0.0f;
            D_reg[r] = 0.0f;
        }
        if (has_fused_rel && i < T && lane < d_rel) {
            rs_reg[r] = bf16_to_f32(rel_states[((u64)i * H_q + h_q) * d_rel + lane]);
        } else {
            rs_reg[r] = 0.0f;
        }
        drs_reg[r] = 0.0f;
    }

    __shared__ u16 sK[FA_BC][FA_D_PAD];
    __shared__ u16 sV[FA_BC][FA_D_PAD];

    u32 ranges[2][2];
    compute_kv_ranges(
        q_start, q_end, sliding_window, pinned_prefix_len,
        &ranges[0][0], &ranges[0][1], &ranges[1][0], &ranges[1][1]
    );

    for (u32 rng = 0u; rng < 2u; ++rng) {
        u32 r_start = ranges[rng][0];
        u32 r_end = ranges[rng][1];
        for (u32 k_start = r_start; k_start < r_end; k_start += FA_BC) {
            u32 k_end = (k_start + FA_BC < T) ? (k_start + FA_BC) : T;
            u32 tile_k_len = k_end - k_start;

            u32 total_elems = FA_BC * D;
            for (u32 idx = tid; idx < total_elems; idx += 256u) {
                u32 kj = idx / D;
                u32 d = idx - kj * D;
                if (kj < tile_k_len) {
                    u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * D + d;
                    sK[kj][d] = K[kv_off];
                    sV[kj][d] = V[kv_off];
                } else {
                    sK[kj][d] = 0u;
                    sV[kj][d] = 0u;
                }
            }
            __syncthreads();

            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);

            for (u32 kj = 0u; kj < tile_k_len; ++kj) {
                u32 j = k_start + kj;
                float k_val[4];
                float v_val[4];
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    k_val[c] = (d < D) ? bf16_to_f32(sK[kj][d]) : 0.0f;
                    v_val[c] = (d < D) ? bf16_to_f32(sV[kj][d]) : 0.0f;
                }

                #pragma unroll
                for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
                    u32 i = q_row_base + r;
                    if (i < T && is_attended(i, j, sliding_window, pinned_prefix_len)) {
                        float dot_qk = fmaf(q_reg[r][0], k_val[0],
                                       fmaf(q_reg[r][1], k_val[1],
                                       fmaf(q_reg[r][2], k_val[2],
                                            q_reg[r][3] * k_val[3])));
                        dot_qk = warp_reduce_sum(dot_qk) * scale;

                        float rp_lane = 0.0f;
                        bool in_rel = false;
                        u32 dist = 0u;
                        if (tile_has_rel) {
                            dist = i - j;
                            if (dist < rel_extent) {
                                in_rel = true;
                                if (has_explicit_rel) {
                                    dot_qk += rel_logits[((u64)h_q * T + i) * rel_extent + dist];
                                } else {
                                    rp_lane = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                                    dot_qk += warp_reduce_sum(rs_reg[r] * rp_lane);
                                }
                            }
                        }

                        float p_ij = expf(dot_qk - lse_reg[r]);

                        float dp_ij = fmaf(do_reg[r][0], v_val[0],
                                      fmaf(do_reg[r][1], v_val[1],
                                      fmaf(do_reg[r][2], v_val[2],
                                           do_reg[r][3] * v_val[3])));
                        dp_ij = warp_reduce_sum(dp_ij);

                        float ds_ij = p_ij * (dp_ij - D_reg[r]);
                        float ds_scaled = ds_ij * scale;

                        #pragma unroll
                        for (u32 c = 0u; c < 4u; ++c) {
                            dq_reg[r][c] = fmaf(ds_scaled, k_val[c], dq_reg[r][c]);
                        }

                        if (in_rel) {
                            if (has_explicit_rel && d_rel_logits != nullptr && lane == 0u) {
                                d_rel_logits[((u64)h_q * T + i) * rel_extent + dist] = ds_ij;
                            } else if (has_fused_rel && d_rel_states != nullptr && lane < d_rel) {
                                drs_reg[r] = fmaf(ds_ij, rp_lane, drs_reg[r]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Store dQ (and optional d_rel_states in fused mode) in BF16 (zero atomics!)
    #pragma unroll
    for (u32 r = 0u; r < FA_ROWS_PER_WARP; ++r) {
        u32 i = q_row_base + r;
        if (i < T) {
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 d = lane + c * 32u;
                if (d < D) {
                    dQ[((u64)i * H_q + h_q) * D + d] = f32_to_bf16(dq_reg[r][c]);
                }
            }
            if (has_fused_rel && d_rel_states != nullptr && lane < d_rel) {
                d_rel_states[((u64)i * H_q + h_q) * d_rel + lane] = f32_to_bf16(drs_reg[r]);
            }
        }
    }
}

// ============================================================================
// 3. Fast Single-Token Decode Attention Kernel (flash_attn_decode_inkling)
//    Grid: (H_q, 1), Block: 256 (8 Wave32 warps doing Split-K across KV cache)
//    Q: [H_q, D] BF16
//    K_cache, V_cache: strided by (kv_stride_t, kv_stride_h) in elements of u16
//      e.g. for [max_seq, H_kv, D]: kv_stride_t = H_kv * D, kv_stride_h = D
//      e.g. for [H_kv, max_seq, D]: kv_stride_t = D, kv_stride_h = max_seq * D
//    rel_logits (optional): [H_q, rel_extent] FP32
//    rel_states (optional, fused): [H_q, d_rel] BF16 + rel_proj [d_rel, rel_extent] BF16
//    sink (optional): [H_q] FP32
//    O: [H_q, D] BF16
// ============================================================================

extern "C" __global__ void flash_attn_decode_inkling(
    const u16* __restrict__ Q,
    const u16* __restrict__ K_cache,
    const u16* __restrict__ V_cache,
    const float* __restrict__ rel_logits,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    u32 kv_len,
    u32 q_pos,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 kv_stride_t,
    u32 kv_stride_h,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    u32 h_q = blockIdx.x;
    if (h_q >= H_q) return;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;

    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);

    float q_reg[4];
    float o_reg[4];
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        u32 d = lane + c * 32u;
        q_reg[c] = (d < D) ? bf16_to_f32(Q[(u64)h_q * D + d]) : 0.0f;
        o_reg[c] = 0.0f;
    }
    float rs_val = (has_fused_rel && lane < d_rel) ? bf16_to_f32(rel_states[(u64)h_q * d_rel + lane]) : 0.0f;

    float m_w = FA_NEG_INF;
    float l_w = 0.0f;

    // Determine the 1 or 2 contiguous key index ranges to visit
    u32 r_start[2] = {0u, 0u};
    u32 r_end[2] = {0u, 0u};
    u32 max_j_excl = (q_pos + 1u < kv_len) ? (q_pos + 1u) : kv_len;

    if (sliding_window == 0u) {
        r_start[1] = 0u;
        r_end[1] = max_j_excl;
    } else {
        u32 win_start = (q_pos >= sliding_window - 1u) ? (q_pos - (sliding_window - 1u)) : 0u;
        u32 pin_end = (pinned_prefix_len < max_j_excl) ? pinned_prefix_len : max_j_excl;
        if (pin_end == 0u) {
            r_start[1] = win_start;
            r_end[1] = max_j_excl;
        } else if (pin_end >= win_start) {
            r_start[1] = 0u;
            r_end[1] = max_j_excl;
        } else {
            r_start[0] = 0u;
            r_end[0] = pin_end;
            r_start[1] = win_start;
            r_end[1] = max_j_excl;
        }
    }

    u64 h_kv_off = (u64)h_kv * kv_stride_h;

    for (u32 rng = 0u; rng < 2u; ++rng) {
        for (u32 j = r_start[rng] + warp_id; j < r_end[rng]; j += FA_WARPS) {
            u64 kv_off = (u64)j * kv_stride_t + h_kv_off;
            float dot = 0.0f;
            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 d = lane + c * 32u;
                if (d < D) {
                    dot = fmaf(q_reg[c], bf16_to_f32(K_cache[kv_off + d]), dot);
                }
            }
            dot = warp_reduce_sum(dot) * scale;

            u32 dist = q_pos - j;
            if (dist < rel_extent) {
                if (has_explicit_rel) {
                    dot += rel_logits[(u64)h_q * rel_extent + dist];
                } else if (has_fused_rel) {
                    float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                    dot += warp_reduce_sum(rs_val * rp);
                }
            }

            float m_new = fmaxf(m_w, dot);
            float alpha = (m_w > (FA_NEG_INF * 0.5f)) ? expf(m_w - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            #pragma unroll
            for (u32 c = 0u; c < 4u; ++c) {
                u32 d = lane + c * 32u;
                float vv = (d < D) ? bf16_to_f32(V_cache[kv_off + d]) : 0.0f;
                o_reg[c] = fmaf(p, vv, o_reg[c] * alpha);
            }
        }
    }

    // Combine across 8 warps + optional sink in shared memory
    __shared__ float sM[FA_WARPS];
    __shared__ float sL[FA_WARPS];
    __shared__ float sO[FA_WARPS][128];

    if (lane == 0u) {
        sM[warp_id] = m_w;
        sL[warp_id] = l_w;
    }
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {
        u32 d = lane + c * 32u;
        if (d < D) {
            sO[warp_id][d] = o_reg[c];
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        float m_all = (sink != nullptr) ? sink[h_q] : FA_NEG_INF;
        #pragma unroll
        for (u32 w = 0u; w < FA_WARPS; ++w) {
            m_all = fmaxf(m_all, sM[w]);
        }

        float l_all = (sink != nullptr) ? expf(sink[h_q] - m_all) : 0.0f;
        float w_scale[FA_WARPS];
        #pragma unroll
        for (u32 w = 0u; w < FA_WARPS; ++w) {
            if (sL[w] > 0.0f) {
                float sc = expf(sM[w] - m_all);
                w_scale[w] = sc;
                l_all += sL[w] * sc;
            } else {
                w_scale[w] = 0.0f;
            }
        }

        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            if (d < D) {
                float acc = 0.0f;
                #pragma unroll
                for (u32 w = 0u; w < FA_WARPS; ++w) {
                    acc = fmaf(w_scale[w], sO[w][d], acc);
                }
                O[(u64)h_q * D + d] = f32_to_bf16(acc * inv_l);
            }
        }
    }
}
