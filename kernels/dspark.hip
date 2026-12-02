// ============================================================================
// Inkling-2 Lossless DSpark Speculator Kernels (ROCm / RDNA3 gfx1100 Wave32)
// ============================================================================
// Implements exact SGLang Inkling2ForConditionalGenerationMTP + Inkling2MTPHead
// equations plus exact ShortConv / SWA-1024 rollback for lossless T=8 verification.
// ============================================================================

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_to_f32(u16 h) {
    u32 bits = ((u32)h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 bits = __float_as_uint(f);
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (u16)(bits >> 16);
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
    u32 pos_offset,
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
//    1 Wave32 warp per (t in 0..B-1, h_q in 0..H_q-1), D_h=128 (4 dims/lane).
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
    u32 ctx_len,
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

    // Load 4 Q dims per lane (D_h = 128)
    const u16* q_ptr = q_bf16 + ((u64)t * H_q + h_q) * D_h;
    float q0 = bf16_to_f32(q_ptr[lane]);
    float q1 = bf16_to_f32(q_ptr[lane + 32u]);
    float q2 = bf16_to_f32(q_ptr[lane + 64u]);
    float q3 = bf16_to_f32(q_ptr[lane + 96u]);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const u32 ctx_start = (swa_win > 0u && ctx_len > swa_win) ? (ctx_len - swa_win) : 0u;

    // A) Cached verified context KV [ctx_start .. ctx_len)
    for (u32 p = ctx_start; p < ctx_len; ++p) {
        const u32 slot = p % capacity;
        const u64 kv_off = ((u64)slot * H_kv + h_kv) * D_h;
        const u16* kp = k_cache + kv_off;
        const u16* vp = v_cache + kv_off;

        float dot = q0 * bf16_to_f32(kp[lane]) +
                    q1 * bf16_to_f32(kp[lane + 32u]) +
                    q2 * bf16_to_f32(kp[lane + 64u]) +
                    q3 * bf16_to_f32(kp[lane + 96u]);
        float score = warp_reduce_sum(dot) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, bf16_to_f32(vp[lane]),       o0 * alpha);
        o1 = fmaf(beta, bf16_to_f32(vp[lane + 32u]), o1 * alpha);
        o2 = fmaf(beta, bf16_to_f32(vp[lane + 64u]), o2 * alpha);
        o3 = fmaf(beta, bf16_to_f32(vp[lane + 96u]), o3 * alpha);
        m_i = m_new;
    }

    // B) Bidirectional draft-block KV [0 .. B-1]
    for (u32 b = 0u; b < B; ++b) {
        const u64 kv_off = ((u64)b * H_kv + h_kv) * D_h;
        const u16* kp = k_blk + kv_off;
        const u16* vp = v_blk + kv_off;

        float dot = q0 * bf16_to_f32(kp[lane]) +
                    q1 * bf16_to_f32(kp[lane + 32u]) +
                    q2 * bf16_to_f32(kp[lane + 64u]) +
                    q3 * bf16_to_f32(kp[lane + 96u]);
        float score = warp_reduce_sum(dot) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        o0 = fmaf(beta, bf16_to_f32(vp[lane]),       o0 * alpha);
        o1 = fmaf(beta, bf16_to_f32(vp[lane + 32u]), o1 * alpha);
        o2 = fmaf(beta, bf16_to_f32(vp[lane + 64u]), o2 * alpha);
        o3 = fmaf(beta, bf16_to_f32(vp[lane + 96u]), o3 * alpha);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    u16* op = out_bf16 + ((u64)t * H_q + h_q) * D_h;
    op[lane]       = f32_to_bf16(o0 * inv_l);
    op[lane + 32u] = f32_to_bf16(o1 * inv_l);
    op[lane + 64u] = f32_to_bf16(o2 * inv_l);
    op[lane + 96u] = f32_to_bf16(o3 * inv_l);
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
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_prepare_block_embed(
    const u16* __restrict__ anchor_embed,
    const u16* __restrict__ mask_embed,
    u16* __restrict__ out,
    u32 B,
    u32 D
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)B * D;
    if (idx >= total) return;
    const u32 b = (u32)(idx / D);
    const u32 d = (u32)(idx - (u64)b * D);
    out[idx] = (b == 0u) ? anchor_embed[d] : mask_embed[d];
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
    if (tid < R) s_lat[tid] = bf16_to_f32(latent_bf16[tid]);
    __syncthreads();

    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 total_warps = gridDim.x * 8u;
    const u32 g_warp = blockIdx.x * 8u + wid;

    float best_v = -1e30f;
    u32 best_i = 0u;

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

    for (u32 v = blockIdx.x * 256u + tid; v < V; v += NB * 256u) {
        float z = row[v];
        if (use_cap) z = softcap * tanhf(z * inv_cap);
        if (z > lm) {
            ls = ls * expf(lm - z) + 1.0f;
            lm = z;
            li = v;
        } else {
            ls += expf(z - lm);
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
