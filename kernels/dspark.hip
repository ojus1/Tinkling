// ============================================================================
// Inkling-2 Lossless DSpark Speculator Kernels (ROCm / RDNA3 gfx1100 Wave32)
// ============================================================================
// Implements exact SGLang Inkling2ForConditionalGenerationMTP + Inkling2MTPHead
// equations plus exact ShortConv / SWA-1024 rollback for lossless T=8 verification.
// ============================================================================

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(u16 h) {
    u32 bits = ((u32)h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float bf16_lo_to_f32(u32 packed2) {
    return __uint_as_float(packed2 << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(u32 packed2) {
    return __uint_as_float(packed2 & 0xFFFF0000u);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 bits = __float_as_uint(f);
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (u16)(bits >> 16);
}

__device__ __forceinline__ u32 pack_bf16_2(float lo, float hi) {
    return ((u32)f32_to_bf16(lo)) | (((u32)f32_to_bf16(hi)) << 16);
}

__device__ __forceinline__ float dot2_f32_bf16(u32 a, u32 b, float c) {
    float out;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor(v, offset, 32));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float smem[8];
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0u) smem[wid] = v;
    __syncthreads();
    float total = (threadIdx.x < 8u) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0u) {
        total = warp_reduce_sum(total);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// ----------------------------------------------------------------------------
// 1. dspark_mix_rmsnorm: exact softmax-weighted mixture of 4 target taps + RMSNorm
//    taps_bf16: [T, 4, D] BF16
//    alpha_f32: [4] FP32 (row of softmax(fuse_weight))
//    norm_w:    [D] BF16
//    out_bf16:  [T, D] BF16
//    Grid: (T, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_mix_rmsnorm(
    const u16* __restrict__ taps_bf16,
    const float* __restrict__ alpha_f32,
    const u16* __restrict__ norm_w,
    u16* __restrict__ out_bf16,
    u32 T,
    u32 D,
    float eps
) {
    const u32 row = blockIdx.x;
    if (row >= T) return;
    const u32 tid = threadIdx.x;

    const float a0 = alpha_f32[0];
    const float a1 = alpha_f32[1];
    const float a2 = alpha_f32[2];
    const float a3 = alpha_f32[3];

    const u64 base = (u64)row * 4u * D;
    const u16* t0 = taps_bf16 + base;
    const u16* t1 = taps_bf16 + base + D;
    const u16* t2 = taps_bf16 + base + 2u * D;
    const u16* t3 = taps_bf16 + base + 3u * D;

    float regs[16];
    float sum_sq = 0.0f;
    u32 ridx = 0u;
    for (u32 d = tid; d < D; d += 256u) {
        float m = a0 * bf16_to_f32(t0[d]) +
                  a1 * bf16_to_f32(t1[d]) +
                  a2 * bf16_to_f32(t2[d]) +
                  a3 * bf16_to_f32(t3[d]);
        if (ridx < 16u) regs[ridx] = m;
        ridx++;
        sum_sq = fmaf(m, m, sum_sq);
    }

    const float total_sq = block_reduce_sum_256(sum_sq);
    const float inv_rms = rsqrtf(total_sq / (float)D + eps);

    u16* out_row = out_bf16 + (u64)row * D;
    ridx = 0u;
    for (u32 d = tid; d < D; d += 256u) {
        float m = (ridx < 16u) ? regs[ridx] : (
            a0 * bf16_to_f32(t0[d]) +
            a1 * bf16_to_f32(t1[d]) +
            a2 * bf16_to_f32(t2[d]) +
            a3 * bf16_to_f32(t3[d])
        );
        ridx++;
        float w = bf16_to_f32(norm_w[d]);
        out_row[d] = f32_to_bf16(m * inv_rms * w);
    }
}

// ----------------------------------------------------------------------------
// 2. dspark_qk_norm_rope: Per-head RMSNorm + NeoX half-rotated RoPE (in-place)
//    If q_bf16 != nullptr: processes (H_q + H_kv) heads per token; else H_kv only.
//    Grid: (T * total_heads, 1, 1), Block: (32, 1, 1) (1 Wave32 per head, D_h=128)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void dspark_qk_norm_rope(
    u16* __restrict__ q_bf16,
    u16* __restrict__ k_bf16,
    const u16* __restrict__ q_norm_w,
    const u16* __restrict__ k_norm_w,
    const u32* __restrict__ pos_offset_ptr,
    u32 pos_offset_val,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    float eps,
    float rope_theta
) {
    const u32 has_q = (q_bf16 != nullptr) ? 1u : 0u;
    const u32 total_h = has_q ? (H_q + H_kv) : H_kv;
    const u32 idx = blockIdx.x;
    if (idx >= T * total_h) return;

    const u32 t = idx / total_h;
    const u32 h_idx = idx - t * total_h;
    const u32 is_q = (has_q && h_idx < H_q) ? 1u : 0u;
    const u32 h = is_q ? h_idx : (has_q ? (h_idx - H_q) : h_idx);

    u16* vec = is_q
        ? (q_bf16 + ((u64)t * H_q + h) * D_h)
        : (k_bf16 + ((u64)t * H_kv + h) * D_h);
    const u16* nw = is_q ? q_norm_w : k_norm_w;

    const u32 lane = threadIdx.x; // 0..31
    const u32 half = D_h >> 1;    // 64 for D_h=128
    const u32 pos_offset = (pos_offset_ptr != nullptr) ? pos_offset_ptr[0] : pos_offset_val;
    const float pos = (float)(pos_offset + t);

    // Load 4 elements per lane (2 pairs: (i, i+half)) for D_h <= 128
    float x_lo[2], x_hi[2];
    float sq = 0.0f;
    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 i = lane + p * 32u;
        if (i < half) {
            float lo = bf16_to_f32(vec[i]);
            float hi = bf16_to_f32(vec[i + half]);
            x_lo[p] = lo;
            x_hi[p] = hi;
            sq = fmaf(lo, lo, fmaf(hi, hi, sq));
        } else {
            x_lo[p] = 0.0f;
            x_hi[p] = 0.0f;
        }
    }
    const float inv_rms = rsqrtf(warp_reduce_sum(sq) / (float)D_h + eps);

    // Apply RMSNorm weight + NeoX RoPE
    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 i = lane + p * 32u;
        if (i < half) {
            float lo = x_lo[p] * inv_rms * bf16_to_f32(nw[i]);
            float hi = x_hi[p] * inv_rms * bf16_to_f32(nw[i + half]);
            float freq = 1.0f / powf(rope_theta, (2.0f * (float)i) / (float)D_h);
            float angle = pos * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            vec[i]        = f32_to_bf16(lo * c - hi * s);
            vec[i + half] = f32_to_bf16(hi * c + lo * s);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. dspark_write_kv_ctx: scatter verified context K/V into draft KV ring/linear cache
//    Grid: (ceil(T * H_kv * D_h / 256), 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_write_kv_ctx(
    const u16* __restrict__ k_ctx,
    const u16* __restrict__ v_ctx,
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    u32 pos_offset,
    u32 T,
    u32 capacity,
    u32 H_kv,
    u32 D_h
) {
    const u32 stride = H_kv * D_h;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)T * stride;
    if (idx >= total) return;
    const u32 t = (u32)(idx / stride);
    const u32 rem = (u32)(idx - (u64)t * stride);
    const u32 slot = (pos_offset + t) % capacity;
    k_cache[(u64)slot * stride + rem] = k_ctx[idx];
    v_cache[(u64)slot * stride + rem] = v_ctx[idx];
}

// ----------------------------------------------------------------------------
// 4. dspark_block_attn: Draft block attention over [cached ctx KV, B block KV]
//    1 Wave32 warp per (t in 0..B-1, h_q in 0..H_q-1), D_h=128 (4 contiguous dims/lane via u32x2 + v_dot2_f32_bf16).
//    Attends over ctx [ctx_start..ctx_len) + ALL B block tokens (bidirectional!).
//    Grid: (B * H_q, 1, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void dspark_block_attn(
    const u16* __restrict__ q_bf16,      // [B, H_q, D_h]
    const u16* __restrict__ k_blk,       // [B, H_kv, D_h]
    const u16* __restrict__ v_blk,       // [B, H_kv, D_h]
    const u16* __restrict__ k_cache,     // [capacity, H_kv, D_h]
    const u16* __restrict__ v_cache,     // [capacity, H_kv, D_h]
    u16* __restrict__ out_bf16,          // [B, H_q, D_h]
    const u32* __restrict__ ctx_len_ptr, // optional GPU pointer for HIP Graph replay
    u32 ctx_len_val,
    u32 B,
    u32 capacity,
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    u32 swa_win,
    float inv_sqrt_d
) {
    const u32 gid = blockIdx.x;
    if (gid >= B * H_q) return;
    const u32 t = gid / H_q;
    const u32 h_q = gid - t * H_q;
    const u32 h_kv = h_q / (H_q / H_kv);
    const u32 lane = threadIdx.x; // 0..31
    const u32 ctx_len = (ctx_len_ptr != nullptr) ? ctx_len_ptr[0] : ctx_len_val;

    // Load 4 contiguous Q dims per lane (u32x2 = 8 bytes, D_h = 128)
    const u32x2* q_ptr2 = reinterpret_cast<const u32x2*>(q_bf16 + ((u64)t * H_q + h_q) * D_h);
    const u32x2 qv = q_ptr2[lane];

    const float LOG2E = 1.4426950408889634f;
    const float scale_log2 = inv_sqrt_d * LOG2E;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const u32 ctx_start = (swa_win > 0u && ctx_len > swa_win) ? (ctx_len - swa_win) : 0u;

    // A) Cached verified context KV [ctx_start .. ctx_len)
    for (u32 p = ctx_start; p < ctx_len; ++p) {
        const u32 slot = p % capacity;
        const u64 kv_off = ((u64)slot * H_kv + h_kv) * D_h;
        const u32x2 kv = reinterpret_cast<const u32x2*>(k_cache + kv_off)[lane];
        const u32x2 vv = reinterpret_cast<const u32x2*>(v_cache + kv_off)[lane];

        float dot = dot2_f32_bf16(qv[0], kv[0], 0.0f);
        dot = dot2_f32_bf16(qv[1], kv[1], dot);
        float score = warp_reduce_sum(dot) * scale_log2;

        float m_new = fmaxf(m_i, score);
        float alpha = exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, bf16_lo_to_f32(vv[0]), o0 * alpha);
        o1 = fmaf(beta, bf16_hi_to_f32(vv[0]), o1 * alpha);
        o2 = fmaf(beta, bf16_lo_to_f32(vv[1]), o2 * alpha);
        o3 = fmaf(beta, bf16_hi_to_f32(vv[1]), o3 * alpha);
        m_i = m_new;
    }

    // B) Bidirectional draft-block KV [0 .. B-1]
    for (u32 b = 0u; b < B; ++b) {
        const u64 kv_off = ((u64)b * H_kv + h_kv) * D_h;
        const u32x2 kv = reinterpret_cast<const u32x2*>(k_blk + kv_off)[lane];
        const u32x2 vv = reinterpret_cast<const u32x2*>(v_blk + kv_off)[lane];

        float dot = dot2_f32_bf16(qv[0], kv[0], 0.0f);
        dot = dot2_f32_bf16(qv[1], kv[1], dot);
        float score = warp_reduce_sum(dot) * scale_log2;

        float m_new = fmaxf(m_i, score);
        float alpha = exp2f(m_i - m_new);
        float beta = exp2f(score - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, bf16_lo_to_f32(vv[0]), o0 * alpha);
        o1 = fmaf(beta, bf16_hi_to_f32(vv[0]), o1 * alpha);
        o2 = fmaf(beta, bf16_lo_to_f32(vv[1]), o2 * alpha);
        o3 = fmaf(beta, bf16_hi_to_f32(vv[1]), o3 * alpha);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    u32x2* op2 = reinterpret_cast<u32x2*>(out_bf16 + ((u64)t * H_q + h_q) * D_h);
    u32x2 ov;
    ov[0] = pack_bf16_2(o0 * inv_l, o1 * inv_l);
    ov[1] = pack_bf16_2(o2 * inv_l, o3 * inv_l);
    op2[lane] = ov;
}

// ----------------------------------------------------------------------------
// 5. dspark_swiglu_bf16: out[i] = silu(gate[i]) * up[i]
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_swiglu_bf16(
    const u16* __restrict__ gate,
    const u16* __restrict__ up,
    u16* __restrict__ out,
    u64 N
) {
    const u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = bf16_to_f32(gate[i]);
    float u = bf16_to_f32(up[i]);
    float sg = g / (1.0f + expf(-g));
    out[i] = f32_to_bf16(sg * u);
}

// ----------------------------------------------------------------------------
// 6. dspark_res_add_rmsnorm_bf16:
//    If delta != nullptr: res[t, d] += delta[t, d] (BF16 in-place)
//    Then out[t, d] = rmsnorm(res[t, d], norm_w[d], eps)
//    Grid: (T, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_res_add_rmsnorm_bf16(
    u16* __restrict__ res,
    const u16* __restrict__ delta,
    const u16* __restrict__ norm_w,
    u16* __restrict__ out,
    u32 T,
    u32 D,
    float eps
) {
    const u32 t = blockIdx.x;
    if (t >= T) return;
    const u32 tid = threadIdx.x;
    u16* r_row = res + (u64)t * D;
    const u16* d_row = (delta != nullptr) ? (delta + (u64)t * D) : nullptr;

    float regs[16];
    float sq = 0.0f;
    u32 ridx = 0u;
    for (u32 d = tid; d < D; d += 256u) {
        float v = bf16_to_f32(r_row[d]);
        if (d_row != nullptr) {
            v = bf16_round(v + bf16_to_f32(d_row[d]));
            r_row[d] = f32_to_bf16(v);
        }
        if (ridx < 16u) regs[ridx] = v;
        ridx++;
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)D + eps);
    u16* o_row = out + (u64)t * D;
    ridx = 0u;
    for (u32 d = tid; d < D; d += 256u) {
        float v = (ridx < 16u) ? regs[ridx] : bf16_to_f32(r_row[d]);
        ridx++;
        o_row[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(norm_w[d]));
    }
}

// ----------------------------------------------------------------------------
// 7. dspark_prepare_block_embed: row 0 = anchor_embed, rows 1..B-1 = mask_embed
//    Also optionally zeros rnn_state_a[0..R-1] to avoid a separate memset inside HIP Graph.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_prepare_block_embed(
    const u16* __restrict__ anchor_embed,
    const u16* __restrict__ mask_embed,
    u16* __restrict__ out,
    u16* __restrict__ rnn_state_zero,
    u32 B,
    u32 D,
    u32 R
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (rnn_state_zero != nullptr && idx < R) {
        rnn_state_zero[idx] = 0u;
    }
    const u64 total = (u64)B * D;
    if (idx >= total) return;
    const u32 b = (u32)(idx / D);
    const u32 d = (u32)(idx - (u64)b * D);
    out[idx] = (b == 0u) ? anchor_embed[d] : mask_embed[d];
}

// ----------------------------------------------------------------------------
// 7b. Fused Wave32 B=8 BF16 GEMM Kernels (u32x4 + v_dot2_f32_bf16 + conflict-free LDS X)
//     Replaces 21 tiny M=8 hipBLASLt GEMMs + 3 SwiGLU launches + 1 M=7 LM Head GEMM!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_b8_gemm_bf16(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u16* __restrict__ w_bf16,     // [N, K]
    u16* __restrict__ y_bf16,           // [8, N]
    u32 N,
    u32 K
) {
    __shared__ u32 s_x[8][4][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row * K) : nullptr;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (u32 k = 0u; k < K4; k += 32u) {
        const u32x4 xv = x4[(u64)wid * K4 + k + lane];
        s_x[wid][0][lane] = xv[0];
        s_x[wid][1][lane] = xv[1];
        s_x[wid][2][lane] = xv[2];
        s_x[wid][3][lane] = xv[3];
        __syncthreads();

        if (w_row4 != nullptr) {
            const u32x4 w = w_row4[k + lane];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
            }
        }
        __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            float v = warp_reduce_sum(acc[b]);
            if (lane == 0u) {
                y_bf16[(u64)b * N + row] = f32_to_bf16(v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_b8_qkv_bf16(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u16* __restrict__ wq_bf16,    // [N_q, K]
    const u16* __restrict__ wk_bf16,    // [N_kv, K]
    const u16* __restrict__ wv_bf16,    // [N_kv, K]
    u16* __restrict__ q_bf16,           // [8, N_q]
    u16* __restrict__ k_bf16,           // [8, N_kv]
    u16* __restrict__ v_bf16,           // [8, N_kv]
    u32 N_q,
    u32 N_kv,
    u32 K
) {
    __shared__ u32 s_x[8][4][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 total_n = N_q + 2u * N_kv;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = nullptr;
    u16* y_dst = nullptr;
    u32 y_col = 0u;
    u32 y_stride = 0u;

    if (row < N_q) {
        w_row4 = reinterpret_cast<const u32x4*>(wq_bf16 + (u64)row * K);
        y_dst = q_bf16;
        y_col = row;
        y_stride = N_q;
    } else if (row < N_q + N_kv) {
        const u32 r = row - N_q;
        w_row4 = reinterpret_cast<const u32x4*>(wk_bf16 + (u64)r * K);
        y_dst = k_bf16;
        y_col = r;
        y_stride = N_kv;
    } else if (row < total_n) {
        const u32 r = row - N_q - N_kv;
        w_row4 = reinterpret_cast<const u32x4*>(wv_bf16 + (u64)r * K);
        y_dst = v_bf16;
        y_col = r;
        y_stride = N_kv;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (u32 k = 0u; k < K4; k += 32u) {
        const u32x4 xv = x4[(u64)wid * K4 + k + lane];
        s_x[wid][0][lane] = xv[0];
        s_x[wid][1][lane] = xv[1];
        s_x[wid][2][lane] = xv[2];
        s_x[wid][3][lane] = xv[3];
        __syncthreads();

        if (w_row4 != nullptr) {
            const u32x4 w = w_row4[k + lane];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
            }
        }
        __syncthreads();
    }

    if (y_dst != nullptr) {
        #pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            float v = warp_reduce_sum(acc[b]);
            if (lane == 0u) {
                y_dst[(u64)b * y_stride + y_col] = f32_to_bf16(v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_b8_gate_up_swiglu_bf16(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u16* __restrict__ wgate_bf16, // [I, K]
    const u16* __restrict__ wup_bf16,   // [I, K]
    u16* __restrict__ act_bf16,         // [8, I]
    u32 I,
    u32 K
) {
    __shared__ u32 s_x[8][4][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* wg_row4 = (row < I) ? reinterpret_cast<const u32x4*>(wgate_bf16 + (u64)row * K) : nullptr;
    const u32x4* wu_row4 = (row < I) ? reinterpret_cast<const u32x4*>(wup_bf16 + (u64)row * K) : nullptr;

    float acc_g[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (u32 k = 0u; k < K4; k += 32u) {
        const u32x4 xv = x4[(u64)wid * K4 + k + lane];
        s_x[wid][0][lane] = xv[0];
        s_x[wid][1][lane] = xv[1];
        s_x[wid][2][lane] = xv[2];
        s_x[wid][3][lane] = xv[3];
        __syncthreads();

        if (wg_row4 != nullptr) {
            const u32x4 wg = wg_row4[k + lane];
            const u32x4 wu = wu_row4[k + lane];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                const u32 x0 = s_x[b][0][lane];
                const u32 x1 = s_x[b][1][lane];
                const u32 x2 = s_x[b][2][lane];
                const u32 x3 = s_x[b][3][lane];
                acc_g[b] = dot2_f32_bf16(wg[0], x0, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu[0], x0, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg[1], x1, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu[1], x1, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg[2], x2, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu[2], x2, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg[3], x3, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu[3], x3, acc_u[b]);
            }
        }
        __syncthreads();
    }

    if (row < I) {
        #pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            float g = warp_reduce_sum(acc_g[b]);
            float u = warp_reduce_sum(acc_u[b]);
            if (lane == 0u) {
                float sg = g / (1.0f + expf(-g));
                act_bf16[(u64)b * I + row] = f32_to_bf16(sg * u);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_smallm_gemm_bf16_to_f32(
    const u16* __restrict__ x_bf16,     // [M, K] (M <= 8)
    const u16* __restrict__ w_bf16,     // [N, K]
    float* __restrict__ y_f32,          // [M, N]
    u32 M,
    u32 N,
    u32 K
) {
    __shared__ u32 s_x[8][4][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row * K) : nullptr;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (u32 k = 0u; k < K4; k += 32u) {
        if (wid < M) {
            const u32x4 xv = x4[(u64)wid * K4 + k + lane];
            s_x[wid][0][lane] = xv[0];
            s_x[wid][1][lane] = xv[1];
            s_x[wid][2][lane] = xv[2];
            s_x[wid][3][lane] = xv[3];
        }
        __syncthreads();

        if (w_row4 != nullptr) {
            const u32x4 w = w_row4[k + lane];
            if (M == 4u) {
                #pragma unroll
                for (u32 b = 0u; b < 4u; ++b) {
                    acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
                }
            } else if (M == 7u) {
                #pragma unroll
                for (u32 b = 0u; b < 7u; ++b) {
                    acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
                }
            } else {
                for (u32 b = 0u; b < M; ++b) {
                    acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        if (M == 4u) {
            #pragma unroll
            for (u32 b = 0u; b < 4u; ++b) {
                float v = warp_reduce_sum(acc[b]);
                if (lane == 0u) {
                    y_f32[(u64)b * N + row] = v;
                }
            }
        } else {
            for (u32 b = 0u; b < M; ++b) {
                float v = warp_reduce_sum(acc[b]);
                if (lane == 0u) {
                    y_f32[(u64)b * N + row] = v;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_smallm_kv_ctx_bf16(
    const u16* __restrict__ x_bf16,     // [M, K] (1 <= M <= 8)
    const u16* __restrict__ wk_bf16,    // [N_kv, K]
    const u16* __restrict__ wv_bf16,    // [N_kv, K]
    u16* __restrict__ k_bf16,           // [M, N_kv]
    u16* __restrict__ v_bf16,           // [M, N_kv]
    u32 M,
    u32 N_kv,
    u32 K
) {
    __shared__ u32 s_x[8][4][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = nullptr;
    u16* y_dst = nullptr;
    u32 y_col = 0u;

    if (row < N_kv) {
        w_row4 = reinterpret_cast<const u32x4*>(wk_bf16 + (u64)row * K);
        y_dst = k_bf16;
        y_col = row;
    } else if (row < 2u * N_kv) {
        const u32 r = row - N_kv;
        w_row4 = reinterpret_cast<const u32x4*>(wv_bf16 + (u64)r * K);
        y_dst = v_bf16;
        y_col = r;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    for (u32 k = 0u; k < K4; k += 32u) {
        const bool in_k = (k + lane) < K4;
        if (wid < M && in_k) {
            const u32x4 xv = x4[(u64)wid * K4 + k + lane];
            s_x[wid][0][lane] = xv[0];
            s_x[wid][1][lane] = xv[1];
            s_x[wid][2][lane] = xv[2];
            s_x[wid][3][lane] = xv[3];
        }
        __syncthreads();

        if (w_row4 != nullptr && in_k) {
            const u32x4 w = w_row4[k + lane];
            for (u32 b = 0u; b < M; ++b) {
                acc[b] = dot2_f32_bf16(w[0], s_x[b][0][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[1], s_x[b][1][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[2], s_x[b][2][lane], acc[b]);
                acc[b] = dot2_f32_bf16(w[3], s_x[b][3][lane], acc[b]);
            }
        }
        __syncthreads();
    }

    if (y_dst != nullptr) {
        for (u32 b = 0u; b < M; ++b) {
            float v = warp_reduce_sum(acc[b]);
            if (lane == 0u) {
                y_dst[(u64)b * N_kv + y_col] = f32_to_bf16(v);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 8. dspark_rnn_proj_gemv + dspark_rnn_gates:
//    Exact Inkling2MTPHead._rnn_step:
//    inp = concat([state[R], markov_w1[prev_tok][R], hidden_k[D], f_rnn[D]])  (5120)
//    proj[row] = dot(rnn_proj_w[row], inp) + rnn_proj_b[row]                  (768)
//    Grid: (3*R / 8, 1, 1), Block: (256, 1, 1) -> 8 Wave32 warps/block, 1 row/warp!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_rnn_proj_gemv(
    const u16* __restrict__ state_bf16,     // [R]
    const u32* __restrict__ prev_tok_ptr,   // [1] GPU token ID
    const u16* __restrict__ markov_w1,      // [V, R]
    const u16* __restrict__ hidden_k,       // [D]
    const u16* __restrict__ f_rnn,          // [D]
    const u16* __restrict__ rnn_proj_w,     // [3*R, 2*R + 2*D]
    const u16* __restrict__ rnn_proj_b,     // [3*R]
    float* __restrict__ proj_out,           // [3*R]
    u32 R,
    u32 D
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    if (row >= 3u * R) return;

    const u32 prev_tok = prev_tok_ptr[0];
    const u16* emb = markov_w1 + (u64)prev_tok * R;
    const u32 width = 2u * R + 2u * D;
    const u16* w = rnn_proj_w + (u64)row * width;

    float acc = 0.0f;
    if (((R & 7u) == 0u) && ((D & 7u) == 0u)) {
        const u32 R4 = R >> 3;
        const u32 D4 = D >> 3;
        const u32x4* w0 = reinterpret_cast<const u32x4*>(w);
        const u32x4* st4 = reinterpret_cast<const u32x4*>(state_bf16);
        for (u32 i = lane; i < R4; i += 32u) {
            u32x4 wv = w0[i];
            u32x4 xv = st4[i];
            acc = dot2_f32_bf16(wv[0], xv[0], acc);
            acc = dot2_f32_bf16(wv[1], xv[1], acc);
            acc = dot2_f32_bf16(wv[2], xv[2], acc);
            acc = dot2_f32_bf16(wv[3], xv[3], acc);
        }
        const u32x4* w1 = reinterpret_cast<const u32x4*>(w + R);
        const u32x4* emb4 = reinterpret_cast<const u32x4*>(emb);
        for (u32 i = lane; i < R4; i += 32u) {
            u32x4 wv = w1[i];
            u32x4 xv = emb4[i];
            acc = dot2_f32_bf16(wv[0], xv[0], acc);
            acc = dot2_f32_bf16(wv[1], xv[1], acc);
            acc = dot2_f32_bf16(wv[2], xv[2], acc);
            acc = dot2_f32_bf16(wv[3], xv[3], acc);
        }
        const u32x4* w2 = reinterpret_cast<const u32x4*>(w + 2u * R);
        const u32x4* hk4 = reinterpret_cast<const u32x4*>(hidden_k);
        for (u32 i = lane; i < D4; i += 32u) {
            u32x4 wv = w2[i];
            u32x4 xv = hk4[i];
            acc = dot2_f32_bf16(wv[0], xv[0], acc);
            acc = dot2_f32_bf16(wv[1], xv[1], acc);
            acc = dot2_f32_bf16(wv[2], xv[2], acc);
            acc = dot2_f32_bf16(wv[3], xv[3], acc);
        }
        const u32x4* w3 = reinterpret_cast<const u32x4*>(w + 2u * R + D);
        const u32x4* fr4 = reinterpret_cast<const u32x4*>(f_rnn);
        for (u32 i = lane; i < D4; i += 32u) {
            u32x4 wv = w3[i];
            u32x4 xv = fr4[i];
            acc = dot2_f32_bf16(wv[0], xv[0], acc);
            acc = dot2_f32_bf16(wv[1], xv[1], acc);
            acc = dot2_f32_bf16(wv[2], xv[2], acc);
            acc = dot2_f32_bf16(wv[3], xv[3], acc);
        }
    } else {
        // Segment 0: state [0..R)
        for (u32 i = lane; i < R; i += 32u) {
            acc = fmaf(bf16_to_f32(w[i]), bf16_to_f32(state_bf16[i]), acc);
        }
        // Segment 1: markov_w1[prev_tok] [R..2R)
        const u16* w1 = w + R;
        for (u32 i = lane; i < R; i += 32u) {
            acc = fmaf(bf16_to_f32(w1[i]), bf16_to_f32(emb[i]), acc);
        }
        // Segment 2: hidden_k [2R..2R+D)
        const u16* w2 = w + 2u * R;
        for (u32 i = lane; i < D; i += 32u) {
            acc = fmaf(bf16_to_f32(w2[i]), bf16_to_f32(hidden_k[i]), acc);
        }
        // Segment 3: f_rnn [2R+D..2R+2D)
        const u16* w3 = w + 2u * R + D;
        for (u32 i = lane; i < D; i += 32u) {
            acc = fmaf(bf16_to_f32(w3[i]), bf16_to_f32(f_rnn[i]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        proj_out[row] = acc + bf16_to_f32(rnn_proj_b[row]);
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_rnn_gates(
    const float* __restrict__ proj,
    const u16* __restrict__ state_in,
    u16* __restrict__ state_out,
    u16* __restrict__ latent_out,
    u32 R
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R) return;
    float g_raw = proj[i];
    float c_raw = proj[R + i];
    float o_raw = proj[2u * R + i];
    float st = bf16_to_f32(state_in[i]);
    // Exact BF16 rounding matching SGLang `_rnn_gates`
    float gate = bf16_round(1.0f / (1.0f + expf(-g_raw)));
    float kept = bf16_round(gate * st);
    float blend = bf16_round(bf16_round(1.0f - gate) * bf16_round(tanhf(c_raw)));
    state_out[i] = f32_to_bf16(kept + blend);
    latent_out[i] = f32_to_bf16(tanhf(o_raw));
}

// ----------------------------------------------------------------------------
// 9. Fused Folded Markov Argmax (`z[v] = base[v] + dot(fold_w[v], latent) + fold_b[v]`)
//    Since softcap(x) = cap * tanh(x / cap) is strictly monotonic, argmax(softcap(z)) == argmax(z)!
//    Stage 1: 256 threads/block (8 warps), each warp computes 1 vocab row at a time via strided loop.
//    Reads fold_w [V, 256] BF16 (98 MiB) at full GDDR6 bandwidth -> ~0.11 ms!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_folded_argmax_stage1(
    const float* __restrict__ base_logits,   // [V] FP32
    const u16* __restrict__ fold_w,          // [V, R] BF16
    const u16* __restrict__ fold_b,          // [V] BF16
    const u16* __restrict__ latent_bf16,     // [R] BF16
    float* __restrict__ block_max_val,       // [gridDim.x]
    u32* __restrict__ block_max_idx,         // [gridDim.x]
    u32 V,
    u32 R
) {
    __shared__ float s_lat[256];
    __shared__ float s_val[8];
    __shared__ u32 s_idx[8];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 total_warps = gridDim.x * 8u;
    const u32 g_warp = blockIdx.x * 8u + wid;

    float best_v = -1e30f;
    u32 best_i = 0u;

    if (R == 256u) {
        // Fast path: 32 lanes * 8 BF16 (u32x4) = 256 = entire row in 1 coalesced 128-bit load!
        const u32x4 lat = reinterpret_cast<const u32x4*>(latent_bf16)[lane];
        const u32x4* fold_w4 = reinterpret_cast<const u32x4*>(fold_w);
        for (u32 v = g_warp; v < V; v += total_warps) {
            const u32x4 w = fold_w4[(u64)v * 32u + lane];
            float dot0 = dot2_f32_bf16(w[0], lat[0], 0.0f);
            float dot1 = dot2_f32_bf16(w[1], lat[1], 0.0f);
            dot0 = dot2_f32_bf16(w[2], lat[2], dot0);
            dot1 = dot2_f32_bf16(w[3], lat[3], dot1);
            float dot = warp_reduce_sum(dot0 + dot1);
            if (lane == 0u) {
                float z = base_logits[v] + dot + bf16_to_f32(fold_b[v]);
                if (z > best_v) {
                    best_v = z;
                    best_i = v;
                }
            }
        }
    } else {
        if (tid < R) s_lat[tid] = bf16_to_f32(latent_bf16[tid]);
        __syncthreads();
        for (u32 v = g_warp; v < V; v += total_warps) {
            const u16* row = fold_w + (u64)v * R;
            float dot = 0.0f;
            #pragma unroll 4
            for (u32 k = lane; k < R; k += 32u) {
                dot = fmaf(bf16_to_f32(row[k]), s_lat[k], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                float z = base_logits[v] + dot + bf16_to_f32(fold_b[v]);
                if (z > best_v) {
                    best_v = z;
                    best_i = v;
                }
            }
        }
    }

    if (lane == 0u) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = s_val[0];
        u32 bi = s_idx[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            if (s_val[w] > bv) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_folded_argmax_stage2(
    const float* __restrict__ block_max_val,
    const u32* __restrict__ block_max_idx,
    u32* __restrict__ out_tok_gpu,
    u32 n_blocks
) {
    __shared__ float sv[256];
    __shared__ u32 si[256];
    const u32 tid = threadIdx.x;
    float bv = -1e30f;
    u32 bi = 0u;
    for (u32 i = tid; i < n_blocks; i += 256u) {
        float v = block_max_val[i];
        if (v > bv) {
            bv = v;
            bi = block_max_idx[i];
        }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (u32 s = 128u; s > 0u; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) out_tok_gpu[0] = si[0];
}

// ----------------------------------------------------------------------------
// 10. Batched B<=8 Softcap Greedy + Exact Logprob (`logits_f32 [B, V]` -> `out_pairs [B, 2]`)
//     Computes exact softcap30(logits[b, v]), global argmax, AND exact log_softmax(max)
//     in 2 fast launches without copying [8, V] D2H!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_verify_greedy_stage1(
    const float* __restrict__ logits_f32,   // [B, V]
    float* __restrict__ blk_max,            // [B, NB]
    u32* __restrict__ blk_idx,              // [B, NB]
    float* __restrict__ blk_sum,            // [B, NB]
    u32 B,
    u32 V,
    float softcap
) {
    const u32 b = blockIdx.y;
    if (b >= B) return;
    const u32 NB = gridDim.x;
    const u32 tid = threadIdx.x;
    const float* row = logits_f32 + (u64)b * V;
    const bool use_cap = (softcap > 0.0f);
    const float inv_cap = use_cap ? (1.0f / softcap) : 0.0f;

    float lm = -1e30f;
    u32 li = 0u;
    float ls = 0.0f;

    const u32 V4 = V >> 2;
    const f32x4* row4 = reinterpret_cast<const f32x4*>(row);
    for (u32 v4 = blockIdx.x * 256u + tid; v4 < V4; v4 += NB * 256u) {
        const f32x4 zv = row4[v4];
        const u32 base_v = v4 << 2;
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            float z = zv[j];
            if (use_cap) z = softcap * tanhf(z * inv_cap);
            if (z > lm) {
                ls = ls * expf(lm - z) + 1.0f;
                lm = z;
                li = base_v + j;
            } else {
                ls += expf(z - lm);
            }
        }
    }
    if (blockIdx.x == 0u) {
        const u32 tail_v = (V4 << 2) + tid;
        if (tail_v < V) {
            float z = row[tail_v];
            if (use_cap) z = softcap * tanhf(z * inv_cap);
            if (z > lm) {
                ls = ls * expf(lm - z) + 1.0f;
                lm = z;
                li = tail_v;
            } else {
                ls += expf(z - lm);
            }
        }
    }

    __shared__ float sm[256];
    __shared__ u32 si[256];
    __shared__ float ss[256];
    sm[tid] = lm;
    si[tid] = li;
    ss[tid] = ls;
    __syncthreads();

    for (u32 s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float m1 = sm[tid], m2 = sm[tid + s];
            float s1 = ss[tid], s2 = ss[tid + s];
            u32 i1 = si[tid], i2 = si[tid + s];
            if (m2 > m1) {
                ss[tid] = s1 * expf(m1 - m2) + s2;
                sm[tid] = m2;
                si[tid] = i2;
            } else {
                ss[tid] = s1 + s2 * expf(m2 - m1);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        blk_max[(u64)b * NB + blockIdx.x] = sm[0];
        blk_idx[(u64)b * NB + blockIdx.x] = si[0];
        blk_sum[(u64)b * NB + blockIdx.x] = ss[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_verify_greedy_stage2(
    const float* __restrict__ blk_max,
    const u32* __restrict__ blk_idx,
    const float* __restrict__ blk_sum,
    u32* __restrict__ out_pairs,            // [B, 2]: (token_id, float_as_uint(logprob))
    u32 B,
    u32 NB
) {
    const u32 b = blockIdx.x;
    if (b >= B) return;
    const u32 tid = threadIdx.x;
    const float* bm = blk_max + (u64)b * NB;
    const u32* bi = blk_idx + (u64)b * NB;
    const float* bs = blk_sum + (u64)b * NB;

    float lm = -1e30f;
    u32 li = 0u;
    float ls = 0.0f;
    for (u32 i = tid; i < NB; i += 256u) {
        float m2 = bm[i];
        float s2 = bs[i];
        u32 i2 = bi[i];
        if (m2 > lm) {
            ls = ls * expf(lm - m2) + s2;
            lm = m2;
            li = i2;
        } else {
            ls += s2 * expf(m2 - lm);
        }
    }

    __shared__ float sm[256];
    __shared__ u32 si[256];
    __shared__ float ss[256];
    sm[tid] = lm;
    si[tid] = li;
    ss[tid] = ls;
    __syncthreads();

    for (u32 s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float m1 = sm[tid], m2 = sm[tid + s];
            float s1 = ss[tid], s2 = ss[tid + s];
            u32 i1 = si[tid], i2 = si[tid + s];
            if (m2 > m1) {
                ss[tid] = s1 * expf(m1 - m2) + s2;
                sm[tid] = m2;
                si[tid] = i2;
            } else {
                ss[tid] = s1 + s2 * expf(m2 - m1);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        // log_softmax(max) = max - (max + log(sum_exp)) = -log(sum_exp)
        float lp = -logf(fmaxf(ss[0], 1e-30f));
        out_pairs[2u * b + 0u] = si[0];
        out_pairs[2u * b + 1u] = __float_as_uint(lp);
    }
}

// ----------------------------------------------------------------------------
// 11. Exact ShortConv State Rewind for Speculative Verification Rollback
//     Given pre-step `saved_state [K-1, C]` FP32 and `step_x [T, C]` BF16,
//     computes exact `[K-1, C]` FP32 history after `commit_len` (1 <= commit_len <= T) tokens.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_sconv_rewind(
    const float* __restrict__ saved_state,  // [K-1, C] FP32
    const u16* __restrict__ step_x,         // [T, C] BF16
    float* __restrict__ state_out,          // [K-1, C] FP32
    u32 C,
    u32 K,
    u32 commit_len
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || K <= 1u) return;
    const u32 nm1 = K - 1u;
    for (u32 s = 0u; s < nm1; ++s) {
        const u32 back = (K - 2u) - s;
        float xv = 0.0f;
        if (commit_len - 1u >= back) {
            xv = bf16_to_f32(step_x[(u64)(commit_len - 1u - back) * C + c]);
        } else {
            const u32 old_s = nm1 + (commit_len - 1u) - back;
            xv = saved_state[(u64)old_s * C + c];
        }
        state_out[(u64)s * C + c] = xv;
    }
}

// ----------------------------------------------------------------------------
// 11b. Batched Save & Rewind of ALL 48*4 ShortConv slots in 1 kernel launch each!
//      Eliminates 382 separate ROCm API calls per speculative verification step!
// ----------------------------------------------------------------------------
struct SconvBatchDesc {
    float* live_state;
    float* saved_state;
    const u16* step_x;
    u32 C;
    u32 K;
};

extern "C" __global__ __launch_bounds__(256) void dspark_sconv_save_all(
    const SconvBatchDesc* __restrict__ descs,
    u32 n_descs
) {
    const u32 idx = blockIdx.y;
    if (idx >= n_descs) return;
    const SconvBatchDesc d = descs[idx];
    const u32 nm1 = (d.K > 1u) ? (d.K - 1u) : 0u;
    const u32 total = nm1 * d.C;
    for (u32 i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
        d.saved_state[i] = d.live_state[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_sconv_rewind_all(
    const SconvBatchDesc* __restrict__ descs,
    u32 n_descs,
    u32 commit_len
) {
    const u32 idx = blockIdx.y;
    if (idx >= n_descs) return;
    const SconvBatchDesc d = descs[idx];
    if (d.K <= 1u) return;
    const u32 nm1 = d.K - 1u;
    for (u32 c = blockIdx.x * 256u + threadIdx.x; c < d.C; c += gridDim.x * 256u) {
        for (u32 s = 0u; s < nm1; ++s) {
            const u32 back = (d.K - 2u) - s;
            float xv = 0.0f;
            if (commit_len - 1u >= back) {
                xv = bf16_to_f32(d.step_x[(u64)(commit_len - 1u - back) * d.C + c]);
            } else {
                const u32 old_s = nm1 + (commit_len - 1u) - back;
                xv = d.saved_state[(u64)old_s * d.C + c];
            }
            d.live_state[(u64)s * d.C + c] = xv;
        }
    }
}

// ----------------------------------------------------------------------------
// 12. SWA-1024 Ring Backup / Restore for Lossless Rollback Past pos >= 1024
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_swa_ring_backup_restore(
    u16* __restrict__ k_cache,
    u16* __restrict__ v_cache,
    u16* __restrict__ k_bak,
    u16* __restrict__ v_bak,
    u32 pos_offset,
    u32 start_j,
    u32 count_j,
    u32 capacity,
    u32 stride,
    u32 is_restore
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)count_j * stride;
    if (idx >= total) return;
    const u32 j = (u32)(idx / stride);
    const u32 rem = (u32)(idx - (u64)j * stride);
    const u32 pos = pos_offset + start_j + j;
    const u32 slot = pos % capacity;
    const u64 cache_idx = (u64)slot * stride + rem;
    const u64 bak_idx = (u64)(start_j + j) * stride + rem;
    if (is_restore) {
        k_cache[cache_idx] = k_bak[bak_idx];
        v_cache[cache_idx] = v_bak[bak_idx];
    } else {
        k_bak[bak_idx] = k_cache[cache_idx];
        v_bak[bak_idx] = v_cache[cache_idx];
    }
}

// ----------------------------------------------------------------------------
// 13. Copy FP32 [T, D] -> BF16 tap slot `taps[t, tap_idx, d]`
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_capture_tap_f32(
    const float* __restrict__ src_f32,      // [T, D]
    u16* __restrict__ taps_bf16,            // [T, 4, D]
    u32 T,
    u32 D,
    u32 tap_idx
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)T * D;
    if (idx >= total) return;
    const u32 t = (u32)(idx / D);
    const u32 d = (u32)(idx - (u64)t * D);
    taps_bf16[((u64)t * 4u + tap_idx) * D + d] = f32_to_bf16(src_f32[idx]);
}

extern "C" __global__ __launch_bounds__(256) void dspark_capture_tap_bf16(
    const u16* __restrict__ src_bf16,       // [T, D]
    u16* __restrict__ taps_bf16,            // [T, 4, D]
    u32 T,
    u32 D,
    u32 tap_idx
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)T * D;
    if (idx >= total) return;
    const u32 t = (u32)(idx / D);
    const u32 d = (u32)(idx - (u64)t * D);
    taps_bf16[((u64)t * 4u + tap_idx) * D + d] = src_bf16[idx];
}
