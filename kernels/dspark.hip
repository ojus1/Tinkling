// ============================================================================
// Inkling-2 Lossless DSpark Speculator Kernels (ROCm / RDNA3 gfx1100 Wave32)
// ============================================================================
// Implements exact SGLang Inkling2ForConditionalGenerationMTP + Inkling2MTPHead
// equations plus exact ShortConv / SWA-1024 rollback for lossless T=8 verification.
// ============================================================================

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int quant_i8_sym(float v, float inv_scale) {
    const float scaled = v * inv_scale;
    int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

__device__ __forceinline__ u32 pack_i8_4(int a, int b, int c, int d) {
    return ((u32)(a & 0xFF)) |
           (((u32)(b & 0xFF)) << 8) |
           (((u32)(c & 0xFF)) << 16) |
           (((u32)(d & 0xFF)) << 24);
}

__device__ __forceinline__ u32x2 unpack_i8x4_to_bf16x4(u32 w) {
    // Every integer in [-127, 127] is 100% exact in IEEE-754 BF16 (low 16 bits of FP32 are zero).
    // RDNA3 v_perm_b32 packs hi16(f1) | (hi16(f0) >> 16) in 1 single cycle (saves 4 VALU ops per 4 weights).
    const int s0 = (int)(signed char)(w & 0xFFu);
    const int s1 = (int)(signed char)((w >> 8) & 0xFFu);
    const int s2 = (int)(signed char)((w >> 16) & 0xFFu);
    const int s3 = (int)(signed char)(w >> 24);
    const u32 f0 = __float_as_uint((float)s0);
    const u32 f1 = __float_as_uint((float)s1);
    const u32 f2 = __float_as_uint((float)s2);
    const u32 f3 = __float_as_uint((float)s3);
    u32x2 out;
    out[0] = __builtin_amdgcn_perm(f1, f0, 0x07060302u);
    out[1] = __builtin_amdgcn_perm(f3, f2, 0x07060302u);
    return out;
}

__device__ __forceinline__ u32x4 unpack_i8x8_to_bf16x8(u32x2 w2) {
    const u32x2 lo = unpack_i8x4_to_bf16x4(w2[0]);
    const u32x2 hi = unpack_i8x4_to_bf16x4(w2[1]);
    u32x4 out;
    out[0] = lo[0];
    out[1] = lo[1];
    out[2] = hi[0];
    out[3] = hi[1];
    return out;
}

__device__ __forceinline__ float dot_i8x8_f32(
    u32x2 w,
    float l0, float l1, float l2, float l3,
    float l4, float l5, float l6, float l7
) {
    const u32 w0 = w[0];
    const u32 w1 = w[1];
    float s0 = (float)(signed char)(w0 & 0xFFu) * l0;
    float s1 = (float)(signed char)((w0 >> 8) & 0xFFu) * l1;
    s0 = fmaf((float)(signed char)((w0 >> 16) & 0xFFu), l2, s0);
    s1 = fmaf((float)(signed char)(w0 >> 24), l3, s1);
    s0 = fmaf((float)(signed char)(w1 & 0xFFu), l4, s0);
    s1 = fmaf((float)(signed char)((w1 >> 8) & 0xFFu), l5, s1);
    s0 = fmaf((float)(signed char)((w1 >> 16) & 0xFFu), l6, s0);
    s1 = fmaf((float)(signed char)(w1 >> 24), l7, s1);
    return s0 + s1;
}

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
// 1b. dspark_mix_rmsnorm_all4: Fused 3-layer ctx mix + f_rnn mix in 1 launch!
//     Grid: (T, 4, 1), Block: (256, 1, 1)
//     blockIdx.y in 0..2 -> out_mix_3l[li, row, d]
//     blockIdx.y == 3    -> out_f_rnn[d] (only row == T - 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_mix_rmsnorm_all4(
    const u16* __restrict__ taps_bf16,
    const float* __restrict__ fuse_alpha_f32, // [4, 4]
    const u16* __restrict__ norm_w0,
    const u16* __restrict__ norm_w1,
    const u16* __restrict__ norm_w2,
    const u16* __restrict__ norm_wrnn,
    u16* __restrict__ out_mix_3l,             // [3, T, D]
    u16* __restrict__ out_f_rnn,              // [D]
    u32 T,
    u32 D,
    float eps
) {
    const u32 li = blockIdx.y;
    const u32 row = blockIdx.x;
    if (row >= T || li >= 4u) return;
    if (li == 3u && row != T - 1u) return;
    const u32 tid = threadIdx.x;

    const float* alpha_f32 = fuse_alpha_f32 + li * 4u;
    const float a0 = alpha_f32[0];
    const float a1 = alpha_f32[1];
    const float a2 = alpha_f32[2];
    const float a3 = alpha_f32[3];

    const u16* norm_w = (li == 0u) ? norm_w0 : (li == 1u) ? norm_w1 : (li == 2u) ? norm_w2 : norm_wrnn;

    const u64 base = (u64)row * 4u * D;
    const u16* t0 = taps_bf16 + base;
    const u16* t1 = taps_bf16 + base + D;
    const u16* t2 = taps_bf16 + base + 2u * D;
    const u16* t3 = taps_bf16 + base + 3u * D;
    u16* out_row = (li == 3u) ? out_f_rnn : (out_mix_3l + ((u64)li * T + row) * D);

    if ((D & 3u) == 0u && D <= 4096u) {
        const u32 D4 = D >> 2;
        const u32x2* t0_4 = reinterpret_cast<const u32x2*>(t0);
        const u32x2* t1_4 = reinterpret_cast<const u32x2*>(t1);
        const u32x2* t2_4 = reinterpret_cast<const u32x2*>(t2);
        const u32x2* t3_4 = reinterpret_cast<const u32x2*>(t3);
        const u32x2* nw_4 = reinterpret_cast<const u32x2*>(norm_w);
        u32x2* out_4 = reinterpret_cast<u32x2*>(out_row);

        f32x4 regs[4];
        float sum_sq = 0.0f;
        u32 ridx = 0u;
        for (u32 d4 = tid; d4 < D4; d4 += 256u) {
            const u32x2 v0 = t0_4[d4];
            const u32x2 v1 = t1_4[d4];
            const u32x2 v2 = t2_4[d4];
            const u32x2 v3 = t3_4[d4];
            f32x4 m;
            m[0] = a0 * bf16_lo_to_f32(v0[0]) + a1 * bf16_lo_to_f32(v1[0]) + a2 * bf16_lo_to_f32(v2[0]) + a3 * bf16_lo_to_f32(v3[0]);
            m[1] = a0 * bf16_hi_to_f32(v0[0]) + a1 * bf16_hi_to_f32(v1[0]) + a2 * bf16_hi_to_f32(v2[0]) + a3 * bf16_hi_to_f32(v3[0]);
            m[2] = a0 * bf16_lo_to_f32(v0[1]) + a1 * bf16_lo_to_f32(v1[1]) + a2 * bf16_lo_to_f32(v2[1]) + a3 * bf16_lo_to_f32(v3[1]);
            m[3] = a0 * bf16_hi_to_f32(v0[1]) + a1 * bf16_hi_to_f32(v1[1]) + a2 * bf16_hi_to_f32(v2[1]) + a3 * bf16_hi_to_f32(v3[1]);
            regs[ridx++] = m;
            sum_sq = fmaf(m[0], m[0], fmaf(m[1], m[1], fmaf(m[2], m[2], fmaf(m[3], m[3], sum_sq))));
        }

        const float total_sq = block_reduce_sum_256(sum_sq);
        const float inv_rms = rsqrtf(total_sq / (float)D + eps);

        ridx = 0u;
        for (u32 d4 = tid; d4 < D4; d4 += 256u) {
            const f32x4 m = regs[ridx++];
            const u32x2 wv = nw_4[d4];
            u32x2 ov;
            ov[0] = pack_bf16_2(m[0] * inv_rms * bf16_lo_to_f32(wv[0]), m[1] * inv_rms * bf16_hi_to_f32(wv[0]));
            ov[1] = pack_bf16_2(m[2] * inv_rms * bf16_lo_to_f32(wv[1]), m[3] * inv_rms * bf16_hi_to_f32(wv[1]));
            out_4[d4] = ov;
        }
        return;
    }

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
    const float neg_log2_theta = -log2f(rope_theta);

    // Apply RMSNorm weight + NeoX RoPE (fast exp2f matching ctx kernel)
    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 i = lane + p * 32u;
        if (i < half) {
            float lo = x_lo[p] * inv_rms * bf16_to_f32(nw[i]);
            float hi = x_hi[p] * inv_rms * bf16_to_f32(nw[i + half]);
            float freq = exp2f(((2.0f * (float)i) / (float)D_h) * neg_log2_theta);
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
// 3b. dspark_qk_norm_rope_write_kv_ctx_3layer:
//     Fused 3-layer per-head K-RMSNorm + NeoX RoPE + direct scatter into draft kv_k/kv_v rings!
//     Eliminates 3 separate write_kv_ctx launches and runs all 3 layers in parallel.
//     Grid: (T * H_kv, 3, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void dspark_qk_norm_rope_write_kv_ctx_3layer(
    const u16* __restrict__ k_ctx_3l,  // [3, T, H_kv * D_h]
    const u16* __restrict__ v_ctx_3l,  // [3, T, H_kv * D_h] (used only when copy_v != 0)
    const u16* __restrict__ knw0,
    const u16* __restrict__ knw1,
    const u16* __restrict__ knw2,
    u16* __restrict__ k_cache0,
    u16* __restrict__ k_cache1,
    u16* __restrict__ k_cache2,
    u16* __restrict__ v_cache0,
    u16* __restrict__ v_cache1,
    u16* __restrict__ v_cache2,
    u32 cap0,
    u32 cap1,
    u32 cap2,
    const u32* __restrict__ pos_offset_ptr,
    u32 pos_offset_val,
    u32 T,
    u32 H_kv,
    u32 D_h,
    u32 copy_v,
    float eps,
    float rope_theta
) {
    const u32 li = blockIdx.y;
    const u32 idx = blockIdx.x;
    if (li >= 3u || idx >= T * H_kv) return;

    const u32 t = idx / H_kv;
    const u32 h = idx - t * H_kv;
    const u32 stride = H_kv * D_h;
    const u32 cap = (li == 0u) ? cap0 : (li == 1u) ? cap1 : cap2;
    const u32 pos_offset = (pos_offset_ptr != nullptr) ? pos_offset_ptr[0] : pos_offset_val;
    const u32 pos_u = pos_offset + t;
    const u32 slot = ((cap & (cap - 1u)) == 0u) ? (pos_u & (cap - 1u)) : (pos_u % cap);

    const u16* k_src = k_ctx_3l + ((u64)li * T + t) * stride + (u64)h * D_h;
    const u16* nw = (li == 0u) ? knw0 : (li == 1u) ? knw1 : knw2;
    u16* k_dst = ((li == 0u) ? k_cache0 : (li == 1u) ? k_cache1 : k_cache2) + (u64)slot * stride + (u64)h * D_h;

    const u32 lane = threadIdx.x;
    const u32 half = D_h >> 1;
    const float pos = (float)pos_u;

    float x_lo[2], x_hi[2];
    float sq = 0.0f;
    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 i = lane + p * 32u;
        if (i < half) {
            float lo = bf16_to_f32(k_src[i]);
            float hi = bf16_to_f32(k_src[i + half]);
            x_lo[p] = lo;
            x_hi[p] = hi;
            sq = fmaf(lo, lo, fmaf(hi, hi, sq));
        } else {
            x_lo[p] = 0.0f;
            x_hi[p] = 0.0f;
        }
    }
    const float inv_rms = rsqrtf(warp_reduce_sum(sq) / (float)D_h + eps);
    const float neg_log2_theta = -log2f(rope_theta);

    #pragma unroll
    for (u32 p = 0u; p < 2u; ++p) {
        const u32 i = lane + p * 32u;
        if (i < half) {
            float lo = x_lo[p] * inv_rms * bf16_to_f32(nw[i]);
            float hi = x_hi[p] * inv_rms * bf16_to_f32(nw[i + half]);
            float freq = exp2f(((2.0f * (float)i) / (float)D_h) * neg_log2_theta);
            float angle = pos * freq;
            float s, c;
            __sincosf(angle, &s, &c);
            k_dst[i]        = f32_to_bf16(lo * c - hi * s);
            k_dst[i + half] = f32_to_bf16(hi * c + lo * s);
        }
    }

    if (copy_v != 0u) {
        const u16* v_src = v_ctx_3l + ((u64)li * T + t) * stride + (u64)h * D_h;
        u16* v_dst = ((li == 0u) ? v_cache0 : (li == 1u) ? v_cache1 : v_cache2) + (u64)slot * stride + (u64)h * D_h;
        if (D_h == 128u) {
            reinterpret_cast<u32x2*>(v_dst)[lane] = reinterpret_cast<const u32x2*>(v_src)[lane];
        } else {
            #pragma unroll
            for (u32 p = 0u; p < 2u; ++p) {
                const u32 i = lane + p * 32u;
                if (i < half) {
                    v_dst[i]        = v_src[i];
                    v_dst[i + half] = v_src[i + half];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. dspark_block_attn: Draft block attention over [cached ctx KV, B block KV]
//    1 Wave32 warp per (t in t_start..t_start+t_count-1, h_q in 0..H_q-1), D_h=128.
//    Attends over ctx [ctx_start..ctx_len) + ALL B block tokens (bidirectional!).
//    Grid: (t_count * H_q, 1, 1), Block: (32, 1, 1)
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
    u32 t_start,
    u32 t_count,
    u32 capacity,
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    u32 swa_win,
    float inv_sqrt_d
) {
    const u32 gid = blockIdx.x;
    if (gid >= t_count * H_q) return;
    const u32 rel_t = gid / H_q;
    const u32 t = t_start + rel_t;
    const u32 h_q = gid - rel_t * H_q;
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
    const bool pow2_cap = (capacity > 0u) && ((capacity & (capacity - 1u)) == 0u);
    const u32 cap_mask = capacity - 1u;

    // A) Cached verified context KV [ctx_start .. ctx_len) (2x unrolled for K/V MLP & halved rescaling!)
    u32 p = ctx_start;
    for (; p + 1u < ctx_len; p += 2u) {
        const u32 slot0 = pow2_cap ? (p & cap_mask) : (p % capacity);
        const u32 slot1 = pow2_cap ? ((p + 1u) & cap_mask) : ((p + 1u) % capacity);
        const u64 kv_off0 = ((u64)slot0 * H_kv + h_kv) * D_h;
        const u64 kv_off1 = ((u64)slot1 * H_kv + h_kv) * D_h;
        const u32x2 kv0 = reinterpret_cast<const u32x2*>(k_cache + kv_off0)[lane];
        const u32x2 vv0 = reinterpret_cast<const u32x2*>(v_cache + kv_off0)[lane];
        const u32x2 kv1 = reinterpret_cast<const u32x2*>(k_cache + kv_off1)[lane];
        const u32x2 vv1 = reinterpret_cast<const u32x2*>(v_cache + kv_off1)[lane];

        float dot0 = dot2_f32_bf16(qv[0], kv0[0], 0.0f);
        float dot1 = dot2_f32_bf16(qv[0], kv1[0], 0.0f);
        dot0 = dot2_f32_bf16(qv[1], kv0[1], dot0);
        dot1 = dot2_f32_bf16(qv[1], kv1[1], dot1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot0 += __shfl_xor(dot0, off, 32);
            dot1 += __shfl_xor(dot1, off, 32);
        }
        const float score0 = dot0 * scale_log2;
        const float score1 = dot1 * scale_log2;

        const float m_new = fmaxf(m_i, fmaxf(score0, score1));
        const float alpha = exp2f(m_i - m_new);
        const float beta0 = exp2f(score0 - m_new);
        const float beta1 = exp2f(score1 - m_new);
        l_i = l_i * alpha + beta0 + beta1;
        o0 = fmaf(beta1, bf16_lo_to_f32(vv1[0]), fmaf(beta0, bf16_lo_to_f32(vv0[0]), o0 * alpha));
        o1 = fmaf(beta1, bf16_hi_to_f32(vv1[0]), fmaf(beta0, bf16_hi_to_f32(vv0[0]), o1 * alpha));
        o2 = fmaf(beta1, bf16_lo_to_f32(vv1[1]), fmaf(beta0, bf16_lo_to_f32(vv0[1]), o2 * alpha));
        o3 = fmaf(beta1, bf16_hi_to_f32(vv1[1]), fmaf(beta0, bf16_hi_to_f32(vv0[1]), o3 * alpha));
        m_i = m_new;
    }
    if (p < ctx_len) {
        const u32 slot = pow2_cap ? (p & cap_mask) : (p % capacity);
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

    // B) Bidirectional draft-block KV [0 .. B-1] (2x unrolled)
    u32 b = 0u;
    for (; b + 1u < B; b += 2u) {
        const u64 kv_off0 = ((u64)b * H_kv + h_kv) * D_h;
        const u64 kv_off1 = ((u64)(b + 1u) * H_kv + h_kv) * D_h;
        const u32x2 kv0 = reinterpret_cast<const u32x2*>(k_blk + kv_off0)[lane];
        const u32x2 vv0 = reinterpret_cast<const u32x2*>(v_blk + kv_off0)[lane];
        const u32x2 kv1 = reinterpret_cast<const u32x2*>(k_blk + kv_off1)[lane];
        const u32x2 vv1 = reinterpret_cast<const u32x2*>(v_blk + kv_off1)[lane];

        float dot0 = dot2_f32_bf16(qv[0], kv0[0], 0.0f);
        float dot1 = dot2_f32_bf16(qv[0], kv1[0], 0.0f);
        dot0 = dot2_f32_bf16(qv[1], kv0[1], dot0);
        dot1 = dot2_f32_bf16(qv[1], kv1[1], dot1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot0 += __shfl_xor(dot0, off, 32);
            dot1 += __shfl_xor(dot1, off, 32);
        }
        const float score0 = dot0 * scale_log2;
        const float score1 = dot1 * scale_log2;

        const float m_new = fmaxf(m_i, fmaxf(score0, score1));
        const float alpha = exp2f(m_i - m_new);
        const float beta0 = exp2f(score0 - m_new);
        const float beta1 = exp2f(score1 - m_new);
        l_i = l_i * alpha + beta0 + beta1;
        o0 = fmaf(beta1, bf16_lo_to_f32(vv1[0]), fmaf(beta0, bf16_lo_to_f32(vv0[0]), o0 * alpha));
        o1 = fmaf(beta1, bf16_hi_to_f32(vv1[0]), fmaf(beta0, bf16_hi_to_f32(vv0[0]), o1 * alpha));
        o2 = fmaf(beta1, bf16_lo_to_f32(vv1[1]), fmaf(beta0, bf16_lo_to_f32(vv0[1]), o2 * alpha));
        o3 = fmaf(beta1, bf16_hi_to_f32(vv1[1]), fmaf(beta0, bf16_hi_to_f32(vv0[1]), o3 * alpha));
        m_i = m_new;
    }
    if (b < B) {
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
    u16* o_row = out + (u64)t * D;

    if ((D & 3u) == 0u && D <= 4096u) {
        const u32 D4 = D >> 2;
        u32x2* r4 = reinterpret_cast<u32x2*>(r_row);
        const u32x2* d4_ptr = (d_row != nullptr) ? reinterpret_cast<const u32x2*>(d_row) : nullptr;
        const u32x2* nw4 = reinterpret_cast<const u32x2*>(norm_w);
        u32x2* o4 = reinterpret_cast<u32x2*>(o_row);

        f32x4 regs[4];
        float sq = 0.0f;
        u32 ridx = 0u;
        for (u32 i = tid; i < D4; i += 256u) {
            const u32x2 rv = r4[i];
            f32x4 v;
            v[0] = bf16_lo_to_f32(rv[0]);
            v[1] = bf16_hi_to_f32(rv[0]);
            v[2] = bf16_lo_to_f32(rv[1]);
            v[3] = bf16_hi_to_f32(rv[1]);
            if (d4_ptr != nullptr) {
                const u32x2 dv = d4_ptr[i];
                u32x2 sum_pk;
                sum_pk[0] = pack_bf16_2(v[0] + bf16_lo_to_f32(dv[0]), v[1] + bf16_hi_to_f32(dv[0]));
                sum_pk[1] = pack_bf16_2(v[2] + bf16_lo_to_f32(dv[1]), v[3] + bf16_hi_to_f32(dv[1]));
                r4[i] = sum_pk;
                v[0] = bf16_lo_to_f32(sum_pk[0]);
                v[1] = bf16_hi_to_f32(sum_pk[0]);
                v[2] = bf16_lo_to_f32(sum_pk[1]);
                v[3] = bf16_hi_to_f32(sum_pk[1]);
            }
            regs[ridx++] = v;
            sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3], sq))));
        }
        const float inv_rms = rsqrtf(block_reduce_sum_256(sq) / (float)D + eps);
        ridx = 0u;
        for (u32 i = tid; i < D4; i += 256u) {
            const f32x4 v = regs[ridx++];
            const u32x2 wv = nw4[i];
            u32x2 ov;
            ov[0] = pack_bf16_2(v[0] * inv_rms * bf16_lo_to_f32(wv[0]), v[1] * inv_rms * bf16_hi_to_f32(wv[0]));
            ov[1] = pack_bf16_2(v[2] * inv_rms * bf16_lo_to_f32(wv[1]), v[3] * inv_rms * bf16_hi_to_f32(wv[1]));
            o4[i] = ov;
        }
        return;
    }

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
    ridx = 0u;
    for (u32 d = tid; d < D; d += 256u) {
        float v = (ridx < 16u) ? regs[ridx] : bf16_to_f32(r_row[d]);
        ridx++;
        o_row[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(norm_w[d]));
    }
}

// ----------------------------------------------------------------------------
// 7. dspark_prepare_block_embed: row 0 = anchor_embed, rows 1..B-1 = mask_embed
//    Also optionally zeros rnn_state_a[0..R-1] and copies anchor_tok into draft_toks[0]
//    so proposeBlock needs only 1 single pinned H2D upload before HIP Graph replay.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_prepare_block_embed(
    const u16* __restrict__ anchor_embed,
    const u16* __restrict__ mask_embed,
    u16* __restrict__ out,
    u16* __restrict__ rnn_state_zero,
    const u32* __restrict__ anchor_tok_ptr,
    u32* __restrict__ draft_toks_out,
    u32 B,
    u32 D,
    u32 R
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0u && anchor_tok_ptr != nullptr && draft_toks_out != nullptr) {
        draft_toks_out[0] = anchor_tok_ptr[0];
    }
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
// 7b. Fused Wave32 B=8 BF16 GEMM Kernels (u32x4 + v_dot2_f32_bf16 + 2x K-tile double-buffered LDS X)
//     Uses 16 KiB LDS (still 4 WGs/CU on gfx1100), halves barriers, and doubles W MLP!
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_b8_gemm_bf16(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u16* __restrict__ w_bf16,     // [N, K]
    u16* __restrict__ y_bf16,           // [8, N]
    u32 N,
    u32 K
) {
    __shared__ u32 s_x[2][8][8][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row * K) : nullptr;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    u32x4 w_cur0, w_cur1;
    if (lane < K4) {
        const u32x4 xv0 = x4[(u64)wid * K4 + lane];
        if (w_row4 != nullptr) w_cur0 = w_row4[lane];
        s_x[0][wid][0][lane] = xv0[0];
        s_x[0][wid][1][lane] = xv0[1];
        s_x[0][wid][2][lane] = xv0[2];
        s_x[0][wid][3][lane] = xv0[3];
    }
    if (32u + lane < K4) {
        const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
        if (w_row4 != nullptr) w_cur1 = w_row4[32u + lane];
        s_x[0][wid][4][lane] = xv1[0];
        s_x[0][wid][5][lane] = xv1[1];
        s_x[0][wid][6][lane] = xv1[2];
        s_x[0][wid][7][lane] = xv1[3];
    }
    __syncthreads();

    u32 cur = 0u;
    for (u32 k = 0u; k < K4; k += 64u) {
        const u32 k_next = k + 64u;
        const u32 nxt = cur ^ 1u;
        const bool has_n0 = (k_next + lane) < K4;
        const bool has_n1 = (k_next + 32u + lane) < K4;
        u32x4 xvn0, xvn1, w_nxt0, w_nxt1;
        if (has_n0) {
            xvn0 = x4[(u64)wid * K4 + k_next + lane];
            if (w_row4 != nullptr) w_nxt0 = w_row4[k_next + lane];
        }
        if (has_n1) {
            xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];
            if (w_row4 != nullptr) w_nxt1 = w_row4[k_next + 32u + lane];
        }

        if (w_row4 != nullptr) {
            if (k + lane < K4) {
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(w_cur0[0], s_x[cur][b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[1], s_x[cur][b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[2], s_x[cur][b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[3], s_x[cur][b][3][lane], acc[b]);
                }
            }
            if (k + 32u + lane < K4) {
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(w_cur1[0], s_x[cur][b][4][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[1], s_x[cur][b][5][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[2], s_x[cur][b][6][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[3], s_x[cur][b][7][lane], acc[b]);
                }
            }
        }

        if (k_next < K4) {
            if (has_n0) {
                s_x[nxt][wid][0][lane] = xvn0[0];
                s_x[nxt][wid][1][lane] = xvn0[1];
                s_x[nxt][wid][2][lane] = xvn0[2];
                s_x[nxt][wid][3][lane] = xvn0[3];
            }
            if (has_n1) {
                s_x[nxt][wid][4][lane] = xvn1[0];
                s_x[nxt][wid][5][lane] = xvn1[1];
                s_x[nxt][wid][6][lane] = xvn1[2];
                s_x[nxt][wid][7][lane] = xvn1[3];
            }
            __syncthreads();
            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
            cur = nxt;
        }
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
    __shared__ u32 s_x[2][8][8][32];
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

    u32x4 w_cur0, w_cur1;
    if (lane < K4) {
        const u32x4 xv0 = x4[(u64)wid * K4 + lane];
        if (w_row4 != nullptr) w_cur0 = w_row4[lane];
        s_x[0][wid][0][lane] = xv0[0];
        s_x[0][wid][1][lane] = xv0[1];
        s_x[0][wid][2][lane] = xv0[2];
        s_x[0][wid][3][lane] = xv0[3];
    }
    if (32u + lane < K4) {
        const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
        if (w_row4 != nullptr) w_cur1 = w_row4[32u + lane];
        s_x[0][wid][4][lane] = xv1[0];
        s_x[0][wid][5][lane] = xv1[1];
        s_x[0][wid][6][lane] = xv1[2];
        s_x[0][wid][7][lane] = xv1[3];
    }
    __syncthreads();

    u32 cur = 0u;
    for (u32 k = 0u; k < K4; k += 64u) {
        const u32 k_next = k + 64u;
        const u32 nxt = cur ^ 1u;
        const bool has_n0 = (k_next + lane) < K4;
        const bool has_n1 = (k_next + 32u + lane) < K4;
        u32x4 xvn0, xvn1, w_nxt0, w_nxt1;
        if (has_n0) {
            xvn0 = x4[(u64)wid * K4 + k_next + lane];
            if (w_row4 != nullptr) w_nxt0 = w_row4[k_next + lane];
        }
        if (has_n1) {
            xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];
            if (w_row4 != nullptr) w_nxt1 = w_row4[k_next + 32u + lane];
        }

        if (w_row4 != nullptr) {
            if (k + lane < K4) {
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(w_cur0[0], s_x[cur][b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[1], s_x[cur][b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[2], s_x[cur][b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur0[3], s_x[cur][b][3][lane], acc[b]);
                }
            }
            if (k + 32u + lane < K4) {
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(w_cur1[0], s_x[cur][b][4][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[1], s_x[cur][b][5][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[2], s_x[cur][b][6][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(w_cur1[3], s_x[cur][b][7][lane], acc[b]);
                }
            }
        }

        if (k_next < K4) {
            if (has_n0) {
                s_x[nxt][wid][0][lane] = xvn0[0];
                s_x[nxt][wid][1][lane] = xvn0[1];
                s_x[nxt][wid][2][lane] = xvn0[2];
                s_x[nxt][wid][3][lane] = xvn0[3];
            }
            if (has_n1) {
                s_x[nxt][wid][4][lane] = xvn1[0];
                s_x[nxt][wid][5][lane] = xvn1[1];
                s_x[nxt][wid][6][lane] = xvn1[2];
                s_x[nxt][wid][7][lane] = xvn1[3];
            }
            __syncthreads();
            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
            cur = nxt;
        }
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
    __shared__ u32 s_x[2][8][8][32];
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

    u32x4 wg_cur, wu_cur;
    if (lane < K4) {
        const u32x4 xv0 = x4[(u64)wid * K4 + lane];
        if (wg_row4 != nullptr) {
            wg_cur = wg_row4[lane];
            wu_cur = wu_row4[lane];
        }
        s_x[0][wid][0][lane] = xv0[0];
        s_x[0][wid][1][lane] = xv0[1];
        s_x[0][wid][2][lane] = xv0[2];
        s_x[0][wid][3][lane] = xv0[3];
    }
    if (32u + lane < K4) {
        const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
        s_x[0][wid][4][lane] = xv1[0];
        s_x[0][wid][5][lane] = xv1[1];
        s_x[0][wid][6][lane] = xv1[2];
        s_x[0][wid][7][lane] = xv1[3];
    }
    __syncthreads();

    u32 cur = 0u;
    for (u32 k = 0u; k < K4; k += 64u) {
        const u32 k_next = k + 64u;
        const u32 nxt = cur ^ 1u;
        const bool has_hi = (k + 32u + lane) < K4;
        const bool has_n0 = (k_next + lane) < K4;
        const bool has_n1 = (k_next + 32u + lane) < K4;

        // Overlap sub-tile 1 W load with sub-tile 0 compute
        u32x4 wg_hi, wu_hi;
        if (wg_row4 != nullptr && has_hi) {
            wg_hi = wg_row4[k + 32u + lane];
            wu_hi = wu_row4[k + 32u + lane];
        }

        if (wg_row4 != nullptr && (k + lane) < K4) {
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                const u32 x0 = s_x[cur][b][0][lane];
                const u32 x1 = s_x[cur][b][1][lane];
                const u32 x2 = s_x[cur][b][2][lane];
                const u32 x3 = s_x[cur][b][3][lane];
                acc_g[b] = dot2_f32_bf16(wg_cur[0], x0, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_cur[0], x0, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_cur[1], x1, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_cur[1], x1, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_cur[2], x2, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_cur[2], x2, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_cur[3], x3, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_cur[3], x3, acc_u[b]);
            }
        }

        // Overlap next-tile X & sub-tile 0 W load with sub-tile 1 compute
        u32x4 xvn0, xvn1, wg_nxt, wu_nxt;
        if (has_n0) {
            xvn0 = x4[(u64)wid * K4 + k_next + lane];
            if (wg_row4 != nullptr) {
                wg_nxt = wg_row4[k_next + lane];
                wu_nxt = wu_row4[k_next + lane];
            }
        }
        if (has_n1) {
            xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];
        }

        if (wg_row4 != nullptr && has_hi) {
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                const u32 x0 = s_x[cur][b][4][lane];
                const u32 x1 = s_x[cur][b][5][lane];
                const u32 x2 = s_x[cur][b][6][lane];
                const u32 x3 = s_x[cur][b][7][lane];
                acc_g[b] = dot2_f32_bf16(wg_hi[0], x0, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_hi[0], x0, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_hi[1], x1, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_hi[1], x1, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_hi[2], x2, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_hi[2], x2, acc_u[b]);
                acc_g[b] = dot2_f32_bf16(wg_hi[3], x3, acc_g[b]);
                acc_u[b] = dot2_f32_bf16(wu_hi[3], x3, acc_u[b]);
            }
        }

        if (k_next < K4) {
            if (has_n0) {
                s_x[nxt][wid][0][lane] = xvn0[0];
                s_x[nxt][wid][1][lane] = xvn0[1];
                s_x[nxt][wid][2][lane] = xvn0[2];
                s_x[nxt][wid][3][lane] = xvn0[3];
            }
            if (has_n1) {
                s_x[nxt][wid][4][lane] = xvn1[0];
                s_x[nxt][wid][5][lane] = xvn1[1];
                s_x[nxt][wid][6][lane] = xvn1[2];
                s_x[nxt][wid][7][lane] = xvn1[3];
            }
            __syncthreads();
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            cur = nxt;
        }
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

// ----------------------------------------------------------------------------
// 7c. Pruned M=3 Final-Layer Draft Kernels (exact for rows 1..3 of Draft Layer 2!)
//     1-barrier (o_proj/gate_up) or 3-barrier (down_proj) dynamic LDS + software-pipelined W loads.
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_m3_gemm_bf16(
    const u16* __restrict__ x_bf16,     // [3, K]
    const u16* __restrict__ w_bf16,     // [N, K]
    u16* __restrict__ y_bf16,           // [3, N]
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;
    const u32 CHUNK4 = 384u; // 3 * 384 * 16B = 18 KiB -> 3 WGs/CU (1 barrier for o_proj, 3 for down_proj!)

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row * K) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (u32 k0 = 0u; k0 < K4; k0 += CHUNK4) {
        const u32 clen = (k0 + CHUNK4 <= K4) ? CHUNK4 : (K4 - k0);
        const u32 total_x4 = 3u * clen;
        for (u32 idx = tid; idx < total_x4; idx += 256u) {
            const u32 b = idx / clen;
            const u32 c = idx - b * clen;
            sx4[idx] = x4[(u64)b * K4 + k0 + c];
        }
        __syncthreads();

        if (w_row4 != nullptr && lane < clen) {
            const u32x4* sx0 = sx4;
            const u32x4* sx1 = sx4 + clen;
            const u32x4* sx2 = sx4 + 2u * clen;
            u32 j = lane;
            u32x4 w_cur = w_row4[k0 + j];
            for (;;) {
                const u32 j_next = j + 32u;
                const bool has_next = (j_next < clen);
                u32x4 w_nxt;
                if (has_next) w_nxt = w_row4[k0 + j_next];

                const u32x4 x0 = sx0[j];
                a0 = dot2_f32_bf16(w_cur[0], x0[0], a0);
                a0 = dot2_f32_bf16(w_cur[1], x0[1], a0);
                a0 = dot2_f32_bf16(w_cur[2], x0[2], a0);
                a0 = dot2_f32_bf16(w_cur[3], x0[3], a0);

                const u32x4 x1 = sx1[j];
                a1 = dot2_f32_bf16(w_cur[0], x1[0], a1);
                a1 = dot2_f32_bf16(w_cur[1], x1[1], a1);
                a1 = dot2_f32_bf16(w_cur[2], x1[2], a1);
                a1 = dot2_f32_bf16(w_cur[3], x1[3], a1);

                const u32x4 x2 = sx2[j];
                a2 = dot2_f32_bf16(w_cur[0], x2[0], a2);
                a2 = dot2_f32_bf16(w_cur[1], x2[1], a2);
                a2 = dot2_f32_bf16(w_cur[2], x2[2], a2);
                a2 = dot2_f32_bf16(w_cur[3], x2[3], a2);

                if (!has_next) break;
                w_cur = w_nxt;
                j = j_next;
            }
        }
        if (k0 + CHUNK4 < K4) __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor(a0, off, 32);
            a1 += __shfl_xor(a1, off, 32);
            a2 += __shfl_xor(a2, off, 32);
        }
        if (lane == 0u) {
            y_bf16[(u64)0u * N + row] = f32_to_bf16(a0);
            y_bf16[(u64)1u * N + row] = f32_to_bf16(a1);
            y_bf16[(u64)2u * N + row] = f32_to_bf16(a2);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_m3_gate_up_swiglu_bf16(
    const u16* __restrict__ x_bf16,     // [3, K]
    const u16* __restrict__ wgate_bf16, // [I, K]
    const u16* __restrict__ wup_bf16,   // [I, K]
    u16* __restrict__ act_bf16,         // [3, I]
    u32 I,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32 total_x4 = 3u * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

    if (row >= I) return;

    const u32x4* wg_row4 = reinterpret_cast<const u32x4*>(wgate_bf16 + (u64)row * K);
    const u32x4* wu_row4 = reinterpret_cast<const u32x4*>(wup_bf16 + (u64)row * K);
    const u32x4* sx0 = sx4;
    const u32x4* sx1 = sx4 + K4;
    const u32x4* sx2 = sx4 + 2u * K4;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

    if (lane < K4) {
        u32 k = lane;
        u32x4 wg_cur = wg_row4[k];
        u32x4 wu_cur = wu_row4[k];
        for (;;) {
            const u32 k_next = k + 32u;
            const bool has_next = (k_next < K4);
            u32x4 wg_nxt, wu_nxt;
            if (has_next) {
                wg_nxt = wg_row4[k_next];
                wu_nxt = wu_row4[k_next];
            }

            const u32x4 x0 = sx0[k];
            ag0 = dot2_f32_bf16(wg_cur[0], x0[0], ag0); au0 = dot2_f32_bf16(wu_cur[0], x0[0], au0);
            ag0 = dot2_f32_bf16(wg_cur[1], x0[1], ag0); au0 = dot2_f32_bf16(wu_cur[1], x0[1], au0);
            ag0 = dot2_f32_bf16(wg_cur[2], x0[2], ag0); au0 = dot2_f32_bf16(wu_cur[2], x0[2], au0);
            ag0 = dot2_f32_bf16(wg_cur[3], x0[3], ag0); au0 = dot2_f32_bf16(wu_cur[3], x0[3], au0);

            const u32x4 x1 = sx1[k];
            ag1 = dot2_f32_bf16(wg_cur[0], x1[0], ag1); au1 = dot2_f32_bf16(wu_cur[0], x1[0], au1);
            ag1 = dot2_f32_bf16(wg_cur[1], x1[1], ag1); au1 = dot2_f32_bf16(wu_cur[1], x1[1], au1);
            ag1 = dot2_f32_bf16(wg_cur[2], x1[2], ag1); au1 = dot2_f32_bf16(wu_cur[2], x1[2], au1);
            ag1 = dot2_f32_bf16(wg_cur[3], x1[3], ag1); au1 = dot2_f32_bf16(wu_cur[3], x1[3], au1);

            const u32x4 x2 = sx2[k];
            ag2 = dot2_f32_bf16(wg_cur[0], x2[0], ag2); au2 = dot2_f32_bf16(wu_cur[0], x2[0], au2);
            ag2 = dot2_f32_bf16(wg_cur[1], x2[1], ag2); au2 = dot2_f32_bf16(wu_cur[1], x2[1], au2);
            ag2 = dot2_f32_bf16(wg_cur[2], x2[2], ag2); au2 = dot2_f32_bf16(wu_cur[2], x2[2], au2);
            ag2 = dot2_f32_bf16(wg_cur[3], x2[3], ag2); au2 = dot2_f32_bf16(wu_cur[3], x2[3], au2);

            if (!has_next) break;
            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            k = k_next;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ag0 += __shfl_xor(ag0, off, 32); au0 += __shfl_xor(au0, off, 32);
        ag1 += __shfl_xor(ag1, off, 32); au1 += __shfl_xor(au1, off, 32);
        ag2 += __shfl_xor(ag2, off, 32); au2 += __shfl_xor(au2, off, 32);
    }

    if (lane == 0u) {
        act_bf16[(u64)0u * I + row] = f32_to_bf16((ag0 / (1.0f + expf(-ag0))) * au0);
        act_bf16[(u64)1u * I + row] = f32_to_bf16((ag1 / (1.0f + expf(-ag1))) * au1);
        act_bf16[(u64)2u * I + row] = f32_to_bf16((ag2 / (1.0f + expf(-ag2))) * au2);
    }
}

// ----------------------------------------------------------------------------
// 7d. dspark_fuse_hidden_out:
//     out_h0[d] = BF16(draft_h1[d] + dot(hidden_out_w[d, 0..R-1], latent[0..R-1]) + hidden_out_b[d])
//     Enables fusing Markov RNN k=0 argmax directly into the M=3 LM head (eliminates 103 MB fold_w pass!).
//     Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_fuse_hidden_out(
    const u16* __restrict__ draft_h1,      // [D] BF16
    const u16* __restrict__ hidden_out_w,  // [D, R] BF16
    const u16* __restrict__ hidden_out_b,  // [D] BF16
    const u16* __restrict__ latent_bf16,   // [R] BF16
    u16* __restrict__ out_h0,              // [D] BF16
    u32 D,
    u32 R
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 d = blockIdx.x * 8u + wid;
    if (d >= D) return;

    float dot = 0.0f;
    if (R == 256u) {
        const u32x4 lat = reinterpret_cast<const u32x4*>(latent_bf16)[lane];
        const u32x4 w = reinterpret_cast<const u32x4*>(hidden_out_w + (u64)d * 256u)[lane];
        float d0 = dot2_f32_bf16(w[0], lat[0], 0.0f);
        float d1 = dot2_f32_bf16(w[1], lat[1], 0.0f);
        d0 = dot2_f32_bf16(w[2], lat[2], d0);
        d1 = dot2_f32_bf16(w[3], lat[3], d1);
        dot = warp_reduce_sum(d0 + d1);
    } else {
        const u16* w = hidden_out_w + (u64)d * R;
        for (u32 r = lane; r < R; r += 32u) {
            dot = fmaf(bf16_to_f32(w[r]), bf16_to_f32(latent_bf16[r]), dot);
        }
        dot = warp_reduce_sum(dot);
    }
    if (lane == 0u) {
        out_h0[d] = f32_to_bf16(bf16_to_f32(draft_h1[d]) + dot + bf16_to_f32(hidden_out_b[d]));
    }
}

// Dynamic-LDS 1-barrier, 2-rows/warp, 2x K-unrolled Wave32 BF16->FP32 LM Head GEMM (+ optional bias_bf16)
// Grid: ((N + 15) / 16, 1, 1), Block: (256, 1, 1), Dynamic smem: M * K * 2 bytes (18 KiB for M=4 -> 3 WG/CU!)
extern "C" __global__ __launch_bounds__(256) void dspark_smallm_gemm_bf16_to_f32(
    const u16* __restrict__ x_bf16,     // [M, K] (M <= 8)
    const u16* __restrict__ w_bf16,     // [N, K]
    const u16* __restrict__ bias_bf16,  // [N] nullable (pre-fuses fold_b into base_logits!)
    float* __restrict__ y_f32,          // [M, N]
    u32 M,
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32 total_x4 = M * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

    const u32 row0 = blockIdx.x * 16u + wid * 2u;
    if (row0 >= N) return;
    const u32 row1 = row0 + 1u;
    const bool has_r1 = (row1 < N);

    const u32x4* w0_ptr = reinterpret_cast<const u32x4*>(w_bf16 + (u64)row0 * K);
    const u32x4* w1_ptr = has_r1 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row1 * K) : w0_ptr;

    float acc0[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc1[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    #define DSPARK_SMALLM_STEP_UNROLL(M_CNT, IDX_K, WA, WB) do { \
        _Pragma("unroll") \
        for (u32 b = 0u; b < (M_CNT); ++b) { \
            const u32x4 xv = sx4[(u64)b * K4 + (IDX_K)]; \
            acc0[b] = dot2_f32_bf16((WA)[0], xv[0], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[0], xv[0], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[1], xv[1], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[1], xv[1], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[2], xv[2], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[2], xv[2], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[3], xv[3], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[3], xv[3], acc1[b]); \
        } \
    } while (0)

    #define DSPARK_SMALLM_STEP_DYN(M_CNT, IDX_K, WA, WB) do { \
        for (u32 b = 0u; b < (M_CNT); ++b) { \
            const u32x4 xv = sx4[(u64)b * K4 + (IDX_K)]; \
            acc0[b] = dot2_f32_bf16((WA)[0], xv[0], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[0], xv[0], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[1], xv[1], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[1], xv[1], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[2], xv[2], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[2], xv[2], acc1[b]); \
            acc0[b] = dot2_f32_bf16((WA)[3], xv[3], acc0[b]); \
            acc1[b] = dot2_f32_bf16((WB)[3], xv[3], acc1[b]); \
        } \
    } while (0)

    u32 k = lane;
    if (M == 3u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_UNROLL(3u, k, w0a, w1a);
            DSPARK_SMALLM_STEP_UNROLL(3u, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_UNROLL(3u, k, w0a, w1a);
        }
    } else if (M == 4u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_UNROLL(4u, k, w0a, w1a);
            DSPARK_SMALLM_STEP_UNROLL(4u, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_UNROLL(4u, k, w0a, w1a);
        }
    } else if (M == 5u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_UNROLL(5u, k, w0a, w1a);
            DSPARK_SMALLM_STEP_UNROLL(5u, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_UNROLL(5u, k, w0a, w1a);
        }
    } else if (M == 6u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_UNROLL(6u, k, w0a, w1a);
            DSPARK_SMALLM_STEP_UNROLL(6u, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_UNROLL(6u, k, w0a, w1a);
        }
    } else if (M == 7u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_UNROLL(7u, k, w0a, w1a);
            DSPARK_SMALLM_STEP_UNROLL(7u, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_UNROLL(7u, k, w0a, w1a);
        }
    } else {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            const u32x4 w0b = w0_ptr[k + 32u];
            const u32x4 w1b = w1_ptr[k + 32u];
            DSPARK_SMALLM_STEP_DYN(M, k, w0a, w1a);
            DSPARK_SMALLM_STEP_DYN(M, k + 32u, w0b, w1b);
        }
        if (k < K4) {
            const u32x4 w0a = w0_ptr[k];
            const u32x4 w1a = w1_ptr[k];
            DSPARK_SMALLM_STEP_DYN(M, k, w0a, w1a);
        }
    }
    #undef DSPARK_SMALLM_STEP_UNROLL
    #undef DSPARK_SMALLM_STEP_DYN

    const float b0 = (lane == 0u && bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row0]) : 0.0f;
    const float b1 = (lane == 0u && bias_bf16 != nullptr && has_r1) ? bf16_to_f32(bias_bf16[row1]) : 0.0f;
    for (u32 b = 0u; b < M; ++b) {
        float v0 = acc0[b];
        float v1 = acc1[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor(v0, off, 32);
            v1 += __shfl_xor(v1, off, 32);
        }
        if (lane == 0u) {
            y_f32[(u64)b * N + row0] = v0 + b0;
            if (has_r1) y_f32[(u64)b * N + row1] = v1 + b1;
        }
    }
}

// Dedicated 4-rows/warp, 1-barrier, 4-WG/CU (13.5 KiB LDS) Wave32 BF16->FP32 LM Head for M == 3 (+ fused fold_b)
// Cuts global X loads, barriers, and LDS reads in half vs 2-rows/warp while keeping 4 u32x4 W loads in flight!
// Grid: ((N + 31) / 32, 1, 1), Block: (256, 1, 1), Dynamic smem: 3 * K * 2 bytes
extern "C" __global__ __launch_bounds__(256) void dspark_m3_gemm_bf16_to_f32(
    const u16* __restrict__ x_bf16,     // [3, K]
    const u16* __restrict__ w_bf16,     // [N, K]
    const u16* __restrict__ bias_bf16,  // [N] nullable
    float* __restrict__ y_f32,          // [3, N]
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32 total_x4 = 3u * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

    const u32 row0 = blockIdx.x * 32u + wid * 4u;
    if (row0 >= N) return;
    const u32 row1 = row0 + 1u;
    const u32 row2 = row0 + 2u;
    const u32 row3 = row0 + 3u;
    const bool has_r1 = (row1 < N);
    const bool has_r2 = (row2 < N);
    const bool has_r3 = (row3 < N);

    const u32x4* w0_ptr = reinterpret_cast<const u32x4*>(w_bf16 + (u64)row0 * K);
    const u32x4* w1_ptr = has_r1 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row1 * K) : w0_ptr;
    const u32x4* w2_ptr = has_r2 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row2 * K) : w0_ptr;
    const u32x4* w3_ptr = has_r3 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row3 * K) : w0_ptr;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f;

    const u32x4* sx0 = sx4;
    const u32x4* sx1 = sx4 + K4;
    const u32x4* sx2 = sx4 + 2u * K4;

    for (u32 k = lane; k < K4; k += 32u) {
        const u32x4 w0 = w0_ptr[k];
        const u32x4 w1 = w1_ptr[k];
        const u32x4 w2 = w2_ptr[k];
        const u32x4 w3 = w3_ptr[k];

        const u32x4 x0 = sx0[k];
        a00 = dot2_f32_bf16(w0[0], x0[0], a00);
        a10 = dot2_f32_bf16(w1[0], x0[0], a10);
        a20 = dot2_f32_bf16(w2[0], x0[0], a20);
        a30 = dot2_f32_bf16(w3[0], x0[0], a30);
        a00 = dot2_f32_bf16(w0[1], x0[1], a00);
        a10 = dot2_f32_bf16(w1[1], x0[1], a10);
        a20 = dot2_f32_bf16(w2[1], x0[1], a20);
        a30 = dot2_f32_bf16(w3[1], x0[1], a30);
        a00 = dot2_f32_bf16(w0[2], x0[2], a00);
        a10 = dot2_f32_bf16(w1[2], x0[2], a10);
        a20 = dot2_f32_bf16(w2[2], x0[2], a20);
        a30 = dot2_f32_bf16(w3[2], x0[2], a30);
        a00 = dot2_f32_bf16(w0[3], x0[3], a00);
        a10 = dot2_f32_bf16(w1[3], x0[3], a10);
        a20 = dot2_f32_bf16(w2[3], x0[3], a20);
        a30 = dot2_f32_bf16(w3[3], x0[3], a30);

        const u32x4 x1 = sx1[k];
        a01 = dot2_f32_bf16(w0[0], x1[0], a01);
        a11 = dot2_f32_bf16(w1[0], x1[0], a11);
        a21 = dot2_f32_bf16(w2[0], x1[0], a21);
        a31 = dot2_f32_bf16(w3[0], x1[0], a31);
        a01 = dot2_f32_bf16(w0[1], x1[1], a01);
        a11 = dot2_f32_bf16(w1[1], x1[1], a11);
        a21 = dot2_f32_bf16(w2[1], x1[1], a21);
        a31 = dot2_f32_bf16(w3[1], x1[1], a31);
        a01 = dot2_f32_bf16(w0[2], x1[2], a01);
        a11 = dot2_f32_bf16(w1[2], x1[2], a11);
        a21 = dot2_f32_bf16(w2[2], x1[2], a21);
        a31 = dot2_f32_bf16(w3[2], x1[2], a31);
        a01 = dot2_f32_bf16(w0[3], x1[3], a01);
        a11 = dot2_f32_bf16(w1[3], x1[3], a11);
        a21 = dot2_f32_bf16(w2[3], x1[3], a21);
        a31 = dot2_f32_bf16(w3[3], x1[3], a31);

        const u32x4 x2 = sx2[k];
        a02 = dot2_f32_bf16(w0[0], x2[0], a02);
        a12 = dot2_f32_bf16(w1[0], x2[0], a12);
        a22 = dot2_f32_bf16(w2[0], x2[0], a22);
        a32 = dot2_f32_bf16(w3[0], x2[0], a32);
        a02 = dot2_f32_bf16(w0[1], x2[1], a02);
        a12 = dot2_f32_bf16(w1[1], x2[1], a12);
        a22 = dot2_f32_bf16(w2[1], x2[1], a22);
        a32 = dot2_f32_bf16(w3[1], x2[1], a32);
        a02 = dot2_f32_bf16(w0[2], x2[2], a02);
        a12 = dot2_f32_bf16(w1[2], x2[2], a12);
        a22 = dot2_f32_bf16(w2[2], x2[2], a22);
        a32 = dot2_f32_bf16(w3[2], x2[2], a32);
        a02 = dot2_f32_bf16(w0[3], x2[3], a02);
        a12 = dot2_f32_bf16(w1[3], x2[3], a12);
        a22 = dot2_f32_bf16(w2[3], x2[3], a22);
        a32 = dot2_f32_bf16(w3[3], x2[3], a32);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a00 += __shfl_xor(a00, off, 32); a10 += __shfl_xor(a10, off, 32);
        a20 += __shfl_xor(a20, off, 32); a30 += __shfl_xor(a30, off, 32);
        a01 += __shfl_xor(a01, off, 32); a11 += __shfl_xor(a11, off, 32);
        a21 += __shfl_xor(a21, off, 32); a31 += __shfl_xor(a31, off, 32);
        a02 += __shfl_xor(a02, off, 32); a12 += __shfl_xor(a12, off, 32);
        a22 += __shfl_xor(a22, off, 32); a32 += __shfl_xor(a32, off, 32);
    }

    if (lane == 0u) {
        const float b0 = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row0]) : 0.0f;
        const float b1 = (bias_bf16 != nullptr && has_r1) ? bf16_to_f32(bias_bf16[row1]) : 0.0f;
        const float b2 = (bias_bf16 != nullptr && has_r2) ? bf16_to_f32(bias_bf16[row2]) : 0.0f;
        const float b3 = (bias_bf16 != nullptr && has_r3) ? bf16_to_f32(bias_bf16[row3]) : 0.0f;
        if (has_r3 && ((N & 3u) == 0u) && ((((u64)y_f32) & 15ULL) == 0ULL)) {
            f32x4 v0; v0[0] = a00 + b0; v0[1] = a10 + b1; v0[2] = a20 + b2; v0[3] = a30 + b3;
            f32x4 v1; v1[0] = a01 + b0; v1[1] = a11 + b1; v1[2] = a21 + b2; v1[3] = a31 + b3;
            f32x4 v2; v2[0] = a02 + b0; v2[1] = a12 + b1; v2[2] = a22 + b2; v2[3] = a32 + b3;
            *reinterpret_cast<f32x4*>(y_f32 + (u64)0u * N + row0) = v0;
            *reinterpret_cast<f32x4*>(y_f32 + (u64)1u * N + row0) = v1;
            *reinterpret_cast<f32x4*>(y_f32 + (u64)2u * N + row0) = v2;
        } else {
            y_f32[(u64)0u * N + row0] = a00 + b0;
            y_f32[(u64)1u * N + row0] = a01 + b0;
            y_f32[(u64)2u * N + row0] = a02 + b0;
            if (has_r1) {
                y_f32[(u64)0u * N + row1] = a10 + b1;
                y_f32[(u64)1u * N + row1] = a11 + b1;
                y_f32[(u64)2u * N + row1] = a12 + b1;
            }
            if (has_r2) {
                y_f32[(u64)0u * N + row2] = a20 + b2;
                y_f32[(u64)1u * N + row2] = a21 + b2;
                y_f32[(u64)2u * N + row2] = a22 + b2;
            }
            if (has_r3) {
                y_f32[(u64)0u * N + row3] = a30 + b3;
                y_f32[(u64)1u * N + row3] = a31 + b3;
                y_f32[(u64)2u * N + row3] = a32 + b3;
            }
        }
    }
}

// Dedicated 4-rows/warp, 1-barrier, 4-WG/CU (13.6 KiB LDS) software-pipelined M=3 LM Head
// with FUSED k=0 argmax!
//   - Row 0 (`x0_bf16` = eff_h0 = draft_hidden[1] + hidden_out(latent_0)) produces exact block-level
//     argmax `(blk_max_val[blockIdx.x], blk_max_idx[blockIdx.x])` directly (eliminates 103 MB fold_w
//     pass + 1.6 MB base_logits[0] write/read!).
//   - Rows 1 & 2 (`x12_bf16` = draft_hidden[2..3]) add `bias_bf16` (`fold_b`) and store `y12_f32 [2, N]`.
// Grid: ((N + 31) / 32, 1, 1), Block: (256, 1, 1), Dynamic smem: 3 * K * 2 bytes
extern "C" __global__ __launch_bounds__(256) void dspark_m3_lm_head_fused_k0(
    const u16* __restrict__ x0_bf16,    // [K] eff_h0 (k=0)
    const u16* __restrict__ x12_bf16,   // [2, K] draft_hidden[2..3] (k=1,2)
    const u16* __restrict__ w_bf16,     // [N, K] lm_head_w
    const u16* __restrict__ bias_bf16,  // [N] fold_b (applied to rows 1 & 2 ONLY)
    float* __restrict__ y12_f32,        // [2, N] base_logits for k=1,2
    float* __restrict__ blk_max_val,    // [gridDim.x] k=0 block max
    u32* __restrict__ blk_max_idx,      // [gridDim.x] k=0 block argmax
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    __shared__ float sm_v[8];
    __shared__ u32 sm_i[8];

    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 K4 = K >> 3;

    const u32x4* x0_4 = reinterpret_cast<const u32x4*>(x0_bf16);
    const u32x4* x12_4 = reinterpret_cast<const u32x4*>(x12_bf16);
    const u32 total_x4 = 3u * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = (idx < K4) ? x0_4[idx] : x12_4[idx - K4];
    }
    __syncthreads();

    const u32 row0 = blockIdx.x * 32u + wid * 4u;
    float best_v = -1e30f;
    u32 best_i = 0u;

    if (row0 < N) {
        const u32 row1 = row0 + 1u;
        const u32 row2 = row0 + 2u;
        const u32 row3 = row0 + 3u;
        const bool has_r1 = (row1 < N);
        const bool has_r2 = (row2 < N);
        const bool has_r3 = (row3 < N);

        const u32x4* w0_ptr = reinterpret_cast<const u32x4*>(w_bf16 + (u64)row0 * K);
        const u32x4* w1_ptr = has_r1 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row1 * K) : w0_ptr;
        const u32x4* w2_ptr = has_r2 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row2 * K) : w0_ptr;
        const u32x4* w3_ptr = has_r3 ? reinterpret_cast<const u32x4*>(w_bf16 + (u64)row3 * K) : w0_ptr;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f;

        const u32x4* sx0 = sx4;
        const u32x4* sx1 = sx4 + K4;
        const u32x4* sx2 = sx4 + 2u * K4;

        if (lane < K4) {
            u32 k = lane;
            u32x4 w0 = w0_ptr[k];
            u32x4 w1 = w1_ptr[k];
            u32x4 w2 = w2_ptr[k];
            u32x4 w3 = w3_ptr[k];
            for (;;) {
                const u32 k_next = k + 32u;
                const bool has_next = (k_next < K4);
                u32x4 nw0, nw1, nw2, nw3;
                if (has_next) {
                    nw0 = w0_ptr[k_next];
                    nw1 = w1_ptr[k_next];
                    nw2 = w2_ptr[k_next];
                    nw3 = w3_ptr[k_next];
                }

                const u32x4 x0 = sx0[k];
                a00 = dot2_f32_bf16(w0[0], x0[0], a00);
                a10 = dot2_f32_bf16(w1[0], x0[0], a10);
                a20 = dot2_f32_bf16(w2[0], x0[0], a20);
                a30 = dot2_f32_bf16(w3[0], x0[0], a30);
                a00 = dot2_f32_bf16(w0[1], x0[1], a00);
                a10 = dot2_f32_bf16(w1[1], x0[1], a10);
                a20 = dot2_f32_bf16(w2[1], x0[1], a20);
                a30 = dot2_f32_bf16(w3[1], x0[1], a30);
                a00 = dot2_f32_bf16(w0[2], x0[2], a00);
                a10 = dot2_f32_bf16(w1[2], x0[2], a10);
                a20 = dot2_f32_bf16(w2[2], x0[2], a20);
                a30 = dot2_f32_bf16(w3[2], x0[2], a30);
                a00 = dot2_f32_bf16(w0[3], x0[3], a00);
                a10 = dot2_f32_bf16(w1[3], x0[3], a10);
                a20 = dot2_f32_bf16(w2[3], x0[3], a20);
                a30 = dot2_f32_bf16(w3[3], x0[3], a30);

                const u32x4 x1 = sx1[k];
                a01 = dot2_f32_bf16(w0[0], x1[0], a01);
                a11 = dot2_f32_bf16(w1[0], x1[0], a11);
                a21 = dot2_f32_bf16(w2[0], x1[0], a21);
                a31 = dot2_f32_bf16(w3[0], x1[0], a31);
                a01 = dot2_f32_bf16(w0[1], x1[1], a01);
                a11 = dot2_f32_bf16(w1[1], x1[1], a11);
                a21 = dot2_f32_bf16(w2[1], x1[1], a21);
                a31 = dot2_f32_bf16(w3[1], x1[1], a31);
                a01 = dot2_f32_bf16(w0[2], x1[2], a01);
                a11 = dot2_f32_bf16(w1[2], x1[2], a11);
                a21 = dot2_f32_bf16(w2[2], x1[2], a21);
                a31 = dot2_f32_bf16(w3[2], x1[2], a31);
                a01 = dot2_f32_bf16(w0[3], x1[3], a01);
                a11 = dot2_f32_bf16(w1[3], x1[3], a11);
                a21 = dot2_f32_bf16(w2[3], x1[3], a21);
                a31 = dot2_f32_bf16(w3[3], x1[3], a31);

                const u32x4 x2 = sx2[k];
                a02 = dot2_f32_bf16(w0[0], x2[0], a02);
                a12 = dot2_f32_bf16(w1[0], x2[0], a12);
                a22 = dot2_f32_bf16(w2[0], x2[0], a22);
                a32 = dot2_f32_bf16(w3[0], x2[0], a32);
                a02 = dot2_f32_bf16(w0[1], x2[1], a02);
                a12 = dot2_f32_bf16(w1[1], x2[1], a12);
                a22 = dot2_f32_bf16(w2[1], x2[1], a22);
                a32 = dot2_f32_bf16(w3[1], x2[1], a32);
                a02 = dot2_f32_bf16(w0[2], x2[2], a02);
                a12 = dot2_f32_bf16(w1[2], x2[2], a12);
                a22 = dot2_f32_bf16(w2[2], x2[2], a22);
                a32 = dot2_f32_bf16(w3[2], x2[2], a32);
                a02 = dot2_f32_bf16(w0[3], x2[3], a02);
                a12 = dot2_f32_bf16(w1[3], x2[3], a12);
                a22 = dot2_f32_bf16(w2[3], x2[3], a22);
                a32 = dot2_f32_bf16(w3[3], x2[3], a32);

                if (!has_next) break;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                k = k_next;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a00 += __shfl_xor(a00, off, 32); a10 += __shfl_xor(a10, off, 32);
            a20 += __shfl_xor(a20, off, 32); a30 += __shfl_xor(a30, off, 32);
            a01 += __shfl_xor(a01, off, 32); a11 += __shfl_xor(a11, off, 32);
            a21 += __shfl_xor(a21, off, 32); a31 += __shfl_xor(a31, off, 32);
            a02 += __shfl_xor(a02, off, 32); a12 += __shfl_xor(a12, off, 32);
            a22 += __shfl_xor(a22, off, 32); a32 += __shfl_xor(a32, off, 32);
        }

        if (lane == 0u) {
            best_v = a00; best_i = row0;
            if (has_r1 && a10 > best_v) { best_v = a10; best_i = row1; }
            if (has_r2 && a20 > best_v) { best_v = a20; best_i = row2; }
            if (has_r3 && a30 > best_v) { best_v = a30; best_i = row3; }

            const float b0 = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row0]) : 0.0f;
            const float b1 = (bias_bf16 != nullptr && has_r1) ? bf16_to_f32(bias_bf16[row1]) : 0.0f;
            const float b2 = (bias_bf16 != nullptr && has_r2) ? bf16_to_f32(bias_bf16[row2]) : 0.0f;
            const float b3 = (bias_bf16 != nullptr && has_r3) ? bf16_to_f32(bias_bf16[row3]) : 0.0f;
            if (has_r3 && ((N & 3u) == 0u) && ((((u64)y12_f32) & 15ULL) == 0ULL)) {
                f32x4 v1; v1[0] = a01 + b0; v1[1] = a11 + b1; v1[2] = a21 + b2; v1[3] = a31 + b3;
                f32x4 v2; v2[0] = a02 + b0; v2[1] = a12 + b1; v2[2] = a22 + b2; v2[3] = a32 + b3;
                *reinterpret_cast<f32x4*>(y12_f32 + (u64)0u * N + row0) = v1;
                *reinterpret_cast<f32x4*>(y12_f32 + (u64)1u * N + row0) = v2;
            } else {
                y12_f32[(u64)0u * N + row0] = a01 + b0;
                y12_f32[(u64)1u * N + row0] = a02 + b0;
                if (has_r1) {
                    y12_f32[(u64)0u * N + row1] = a11 + b1;
                    y12_f32[(u64)1u * N + row1] = a12 + b1;
                }
                if (has_r2) {
                    y12_f32[(u64)0u * N + row2] = a21 + b2;
                    y12_f32[(u64)1u * N + row2] = a22 + b2;
                }
                if (has_r3) {
                    y12_f32[(u64)0u * N + row3] = a31 + b3;
                    y12_f32[(u64)1u * N + row3] = a32 + b3;
                }
            }
        }
    }

    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = sm_v[0];
        u32 bi = sm_i[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            if (sm_v[w] > bv) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        blk_max_val[blockIdx.x] = bv;
        blk_max_idx[blockIdx.x] = bi;
    }
}

// Parallel 3-layer Dynamic-LDS 1-barrier KV-ctx projection for 1 <= M <= 8
// Writes K into k_out_3l[li, b, col] and writes V DIRECTLY into v_cache[li][(pos_offset+b)%cap, col]!
// Grid: ((2 * N_kv + 7) / 8, 3, 1), Block: (256, 1, 1), Dynamic smem: M * K * 2 bytes
extern "C" __global__ __launch_bounds__(256) void dspark_smallm_kv_ctx_3layer(
    const u16* __restrict__ x_3l_bf16,  // [3, M, K]
    const u16* __restrict__ wk0,
    const u16* __restrict__ wk1,
    const u16* __restrict__ wk2,
    const u16* __restrict__ wv0,
    const u16* __restrict__ wv1,
    const u16* __restrict__ wv2,
    u16* __restrict__ k_out_3l,         // [3, M, N_kv]
    u16* __restrict__ v_cache0,
    u16* __restrict__ v_cache1,
    u16* __restrict__ v_cache2,
    u32 cap0,
    u32 cap1,
    u32 cap2,
    const u32* __restrict__ pos_offset_ptr,
    u32 pos_offset_val,
    u32 M,
    u32 N_kv,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 li = blockIdx.y;
    if (li >= 3u) return;
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_3l_bf16 + (u64)li * M * K);
    const u32 total_x4 = M * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

    const u16* wk = (li == 0u) ? wk0 : (li == 1u) ? wk1 : wk2;
    const u16* wv = (li == 0u) ? wv0 : (li == 1u) ? wv1 : wv2;
    const u32x4* w_row4 = nullptr;
    const bool is_k = (row < N_kv);
    u32 y_col = 0u;
    if (is_k) {
        w_row4 = reinterpret_cast<const u32x4*>(wk + (u64)row * K);
        y_col = row;
    } else if (row < 2u * N_kv) {
        const u32 r = row - N_kv;
        w_row4 = reinterpret_cast<const u32x4*>(wv + (u64)r * K);
        y_col = r;
    }
    if (w_row4 == nullptr) return;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    #define DSPARK_KV3L_STEP(M_CNT, WA, WB, K_IDX) do { \
        _Pragma("unroll") \
        for (u32 b = 0u; b < (M_CNT); ++b) { \
            const u32x4 xa = sx4[(u64)b * K4 + (K_IDX)]; \
            const u32x4 xb = sx4[(u64)b * K4 + (K_IDX) + 32u]; \
            acc[b] = dot2_f32_bf16((WA)[0], xa[0], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[1], xa[1], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[2], xa[2], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[3], xa[3], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[0], xb[0], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[1], xb[1], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[2], xb[2], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[3], xb[3], acc[b]); \
        } \
    } while (0)

    #define DSPARK_KV3L_PREFETCH_LOOP(M_CNT) do { \
        if (lane + 32u < K4) { \
            u32 k_cur = lane; \
            u32x4 wa_cur = w_row4[k_cur]; \
            u32x4 wb_cur = w_row4[k_cur + 32u]; \
            for (;;) { \
                const u32 k_nxt = k_cur + 64u; \
                const bool has_pair = (k_nxt + 32u < K4); \
                const bool has_tail = (!has_pair) && (k_nxt < K4); \
                u32x4 wa_nxt, wb_nxt; \
                if (has_pair) { \
                    wa_nxt = w_row4[k_nxt]; \
                    wb_nxt = w_row4[k_nxt + 32u]; \
                } else if (has_tail) { \
                    wa_nxt = w_row4[k_nxt]; \
                } \
                DSPARK_KV3L_STEP(M_CNT, wa_cur, wb_cur, k_cur); \
                if (has_pair) { \
                    wa_cur = wa_nxt; \
                    wb_cur = wb_nxt; \
                    k_cur = k_nxt; \
                } else { \
                    if (has_tail) { \
                        _Pragma("unroll") \
                        for (u32 b = 0u; b < (M_CNT); ++b) { \
                            const u32x4 xa = sx4[(u64)b * K4 + k_nxt]; \
                            acc[b] = dot2_f32_bf16(wa_nxt[0], xa[0], acc[b]); \
                            acc[b] = dot2_f32_bf16(wa_nxt[1], xa[1], acc[b]); \
                            acc[b] = dot2_f32_bf16(wa_nxt[2], xa[2], acc[b]); \
                            acc[b] = dot2_f32_bf16(wa_nxt[3], xa[3], acc[b]); \
                        } \
                    } \
                    break; \
                } \
            } \
        } else if (lane < K4) { \
            const u32x4 wa = w_row4[lane]; \
            _Pragma("unroll") \
            for (u32 b = 0u; b < (M_CNT); ++b) { \
                const u32x4 xa = sx4[(u64)b * K4 + lane]; \
                acc[b] = dot2_f32_bf16(wa[0], xa[0], acc[b]); \
                acc[b] = dot2_f32_bf16(wa[1], xa[1], acc[b]); \
                acc[b] = dot2_f32_bf16(wa[2], xa[2], acc[b]); \
                acc[b] = dot2_f32_bf16(wa[3], xa[3], acc[b]); \
            } \
        } \
    } while (0)

    if (M == 1u) {
        DSPARK_KV3L_PREFETCH_LOOP(1u);
    } else if (M == 2u) {
        DSPARK_KV3L_PREFETCH_LOOP(2u);
    } else if (M == 3u) {
        DSPARK_KV3L_PREFETCH_LOOP(3u);
    } else if (M == 4u) {
        DSPARK_KV3L_PREFETCH_LOOP(4u);
    } else {
        u32 k = lane;
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            for (u32 b = 0u; b < M; ++b) {
                const u32x4 xa = sx4[(u64)b * K4 + k];
                const u32x4 xb = sx4[(u64)b * K4 + k + 32u];
                acc[b] = dot2_f32_bf16(wa[0], xa[0], acc[b]);
                acc[b] = dot2_f32_bf16(wa[1], xa[1], acc[b]);
                acc[b] = dot2_f32_bf16(wa[2], xa[2], acc[b]);
                acc[b] = dot2_f32_bf16(wa[3], xa[3], acc[b]);
                acc[b] = dot2_f32_bf16(wb[0], xb[0], acc[b]);
                acc[b] = dot2_f32_bf16(wb[1], xb[1], acc[b]);
                acc[b] = dot2_f32_bf16(wb[2], xb[2], acc[b]);
                acc[b] = dot2_f32_bf16(wb[3], xb[3], acc[b]);
            }
        }
        if (k < K4) {
            const u32x4 wa = w_row4[k];
            for (u32 b = 0u; b < M; ++b) {
                const u32x4 xa = sx4[(u64)b * K4 + k];
                acc[b] = dot2_f32_bf16(wa[0], xa[0], acc[b]);
                acc[b] = dot2_f32_bf16(wa[1], xa[1], acc[b]);
                acc[b] = dot2_f32_bf16(wa[2], xa[2], acc[b]);
                acc[b] = dot2_f32_bf16(wa[3], xa[3], acc[b]);
            }
        }
    }
    #undef DSPARK_KV3L_PREFETCH_LOOP
    #undef DSPARK_KV3L_STEP

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        for (u32 b = 0u; b < M; ++b) {
            acc[b] += __shfl_xor(acc[b], off, 32);
        }
    }

    if (is_k) {
        u16* k_dst = k_out_3l + (u64)li * M * N_kv;
        if (lane == 0u) {
            for (u32 b = 0u; b < M; ++b) {
                k_dst[(u64)b * N_kv + y_col] = f32_to_bf16(acc[b]);
            }
        }
    } else {
        u16* v_dst = (li == 0u) ? v_cache0 : (li == 1u) ? v_cache1 : v_cache2;
        const u32 cap = (li == 0u) ? cap0 : (li == 1u) ? cap1 : cap2;
        const u32 pos_offset = (pos_offset_ptr != nullptr) ? pos_offset_ptr[0] : pos_offset_val;
        const bool pow2_cap = ((cap & (cap - 1u)) == 0u);
        const u32 cap_mask = cap - 1u;
        if (lane == 0u) {
            for (u32 b = 0u; b < M; ++b) {
                const u32 slot = pow2_cap ? ((pos_offset + b) & cap_mask) : ((pos_offset + b) % cap);
                v_dst[(u64)slot * N_kv + y_col] = f32_to_bf16(acc[b]);
            }
        }
    }
}

// Dynamic-LDS 1-barrier, 2x K-unrolled Wave32 KV-ctx projection for 1 <= M <= 8
// Grid: ((2 * N_kv + 7) / 8, 1, 1), Block: (256, 1, 1), Dynamic smem: M * K * 2 bytes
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
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32 total_x4 = M * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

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
    if (w_row4 == nullptr) return;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    #define DSPARK_KVCTX_STEP_UNROLL(M_CNT, WA, WB, K_IDX) do { \
        _Pragma("unroll") \
        for (u32 b = 0u; b < (M_CNT); ++b) { \
            const u32x4 xa = sx4[(u64)b * K4 + (K_IDX)]; \
            const u32x4 xb = sx4[(u64)b * K4 + (K_IDX) + 32u]; \
            acc[b] = dot2_f32_bf16((WA)[0], xa[0], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[1], xa[1], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[2], xa[2], acc[b]); \
            acc[b] = dot2_f32_bf16((WA)[3], xa[3], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[0], xb[0], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[1], xb[1], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[2], xb[2], acc[b]); \
            acc[b] = dot2_f32_bf16((WB)[3], xb[3], acc[b]); \
        } \
    } while (0)

    u32 k = lane;
    if (M == 1u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            DSPARK_KVCTX_STEP_UNROLL(1u, wa, wb, k);
        }
    } else if (M == 2u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            DSPARK_KVCTX_STEP_UNROLL(2u, wa, wb, k);
        }
    } else if (M == 3u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            DSPARK_KVCTX_STEP_UNROLL(3u, wa, wb, k);
        }
    } else if (M == 4u) {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            DSPARK_KVCTX_STEP_UNROLL(4u, wa, wb, k);
        }
    } else {
        for (; k + 32u < K4; k += 64u) {
            const u32x4 wa = w_row4[k];
            const u32x4 wb = w_row4[k + 32u];
            for (u32 b = 0u; b < M; ++b) {
                const u32x4 xa = sx4[(u64)b * K4 + k];
                const u32x4 xb = sx4[(u64)b * K4 + k + 32u];
                acc[b] = dot2_f32_bf16(wa[0], xa[0], acc[b]);
                acc[b] = dot2_f32_bf16(wa[1], xa[1], acc[b]);
                acc[b] = dot2_f32_bf16(wa[2], xa[2], acc[b]);
                acc[b] = dot2_f32_bf16(wa[3], xa[3], acc[b]);
                acc[b] = dot2_f32_bf16(wb[0], xb[0], acc[b]);
                acc[b] = dot2_f32_bf16(wb[1], xb[1], acc[b]);
                acc[b] = dot2_f32_bf16(wb[2], xb[2], acc[b]);
                acc[b] = dot2_f32_bf16(wb[3], xb[3], acc[b]);
            }
        }
    }
    #undef DSPARK_KVCTX_STEP_UNROLL
    if (k < K4) {
        const u32x4 wa = w_row4[k];
        for (u32 b = 0u; b < M; ++b) {
            const u32x4 xa = sx4[(u64)b * K4 + k];
            acc[b] = dot2_f32_bf16(wa[0], xa[0], acc[b]);
            acc[b] = dot2_f32_bf16(wa[1], xa[1], acc[b]);
            acc[b] = dot2_f32_bf16(wa[2], xa[2], acc[b]);
            acc[b] = dot2_f32_bf16(wa[3], xa[3], acc[b]);
        }
    }

    for (u32 b = 0u; b < M; ++b) {
        float v = warp_reduce_sum(acc[b]);
        if (lane == 0u) {
            y_dst[(u64)b * N_kv + y_col] = f32_to_bf16(v);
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
extern "C" __global__ __launch_bounds__(64) void dspark_rnn_proj_gemv(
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
    const u32 warps_per_blk = blockDim.x >> 5;
    const u32 row = blockIdx.x * warps_per_blk + wid;
    if (row >= 3u * R) return;

    const u32 prev_tok = prev_tok_ptr[0];
    const u16* emb = markov_w1 + (u64)prev_tok * R;
    const u32 width = 2u * R + 2u * D;
    const u16* w = rnn_proj_w + (u64)row * width;

    float acc = 0.0f;
    if (((R & 7u) == 0u) && ((D & 7u) == 0u)) {
        const u32 R4 = R >> 3;
        const u32 D4 = D >> 3;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const u32x4* w0 = reinterpret_cast<const u32x4*>(w);
        const u32x4* w1 = reinterpret_cast<const u32x4*>(w + R);
        const u32x4* emb4 = reinterpret_cast<const u32x4*>(emb);
        if (R4 == 32u) {
            u32x4 w1v = w1[lane];
            u32x4 e1v = emb4[lane];
            if (state_bf16 != nullptr) {
                const u32x4* st4 = reinterpret_cast<const u32x4*>(state_bf16);
                u32x4 w0v = w0[lane];
                u32x4 s0v = st4[lane];
                acc0 = dot2_f32_bf16(w0v[0], s0v[0], acc0);
                acc1 = dot2_f32_bf16(w0v[1], s0v[1], acc1);
                acc0 = dot2_f32_bf16(w0v[2], s0v[2], acc0);
                acc1 = dot2_f32_bf16(w0v[3], s0v[3], acc1);
            }
            acc0 = dot2_f32_bf16(w1v[0], e1v[0], acc0);
            acc1 = dot2_f32_bf16(w1v[1], e1v[1], acc1);
            acc0 = dot2_f32_bf16(w1v[2], e1v[2], acc0);
            acc1 = dot2_f32_bf16(w1v[3], e1v[3], acc1);
        } else {
            if (state_bf16 != nullptr) {
                const u32x4* st4 = reinterpret_cast<const u32x4*>(state_bf16);
                for (u32 i = lane; i < R4; i += 32u) {
                    u32x4 wv = w0[i];
                    u32x4 xv = st4[i];
                    acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
                    acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
                    acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
                    acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
                }
            }
            for (u32 i = lane; i < R4; i += 32u) {
                u32x4 wv = w1[i];
                u32x4 xv = emb4[i];
                acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
                acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
                acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
                acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
            }
        }
        const u32x4* w2 = reinterpret_cast<const u32x4*>(w + 2u * R);
        const u32x4* hk4 = reinterpret_cast<const u32x4*>(hidden_k);
        const u32x4* w3 = reinterpret_cast<const u32x4*>(w + 2u * R + D);
        const u32x4* fr4 = reinterpret_cast<const u32x4*>(f_rnn);
        // Interleave w2 (hidden_k) and w3 (f_rnn) with software prefetch for high memory-level parallelism
        if (lane < D4) {
            u32 i = lane;
            u32x4 w2_cur = w2[i];
            u32x4 hk_cur = hk4[i];
            u32x4 w3_cur = w3[i];
            u32x4 fr_cur = fr4[i];
            for (;;) {
                const u32 i_nxt = i + 32u;
                const bool has_nxt = (i_nxt < D4);
                u32x4 w2_nxt, hk_nxt, w3_nxt, fr_nxt;
                if (has_nxt) {
                    w2_nxt = w2[i_nxt];
                    hk_nxt = hk4[i_nxt];
                    w3_nxt = w3[i_nxt];
                    fr_nxt = fr4[i_nxt];
                }
                acc0 = dot2_f32_bf16(w2_cur[0], hk_cur[0], acc0);
                acc1 = dot2_f32_bf16(w3_cur[0], fr_cur[0], acc1);
                acc0 = dot2_f32_bf16(w2_cur[1], hk_cur[1], acc0);
                acc1 = dot2_f32_bf16(w3_cur[1], fr_cur[1], acc1);
                acc0 = dot2_f32_bf16(w2_cur[2], hk_cur[2], acc0);
                acc1 = dot2_f32_bf16(w3_cur[2], fr_cur[2], acc1);
                acc0 = dot2_f32_bf16(w2_cur[3], hk_cur[3], acc0);
                acc1 = dot2_f32_bf16(w3_cur[3], fr_cur[3], acc1);
                if (!has_nxt) break;
                w2_cur = w2_nxt; hk_cur = hk_nxt;
                w3_cur = w3_nxt; fr_cur = fr_nxt;
                i = i_nxt;
            }
        }
        acc = acc0 + acc1;
    } else {
        // Segment 0: state [0..R)
        if (state_bf16 != nullptr) {
            for (u32 i = lane; i < R; i += 32u) {
                acc = fmaf(bf16_to_f32(w[i]), bf16_to_f32(state_bf16[i]), acc);
            }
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

// Fused exact BF16/FP32 M=3 static Markov projection:
// Reads W_hid [3R, D] ONCE for all 3 draft_hidden[1..3] rows and W_frnn [3R, D] ONCE for f_rnn
// (cuts 23.6 MB -> 7.47 MB across k=0,1,2 — 100% bit-exact BF16 weights!).
// Emits final k=0 proj_out (with anchor markov_w1[tok0] and state=0) + static_k12[0..1] for k=1,2!
extern "C" __global__ __launch_bounds__(64) void dspark_rnn_static_m3(
    const u32* __restrict__ tok0_ptr,         // [1] anchor token ID
    const u16* __restrict__ markov_w1,        // [V, R]
    const u16* __restrict__ hidden_123,       // [3, D] draft_hidden[1..3]
    const u16* __restrict__ f_rnn,            // [D]
    const u16* __restrict__ rnn_proj_w,       // [3*R, 2*R + 2*D]
    const u16* __restrict__ rnn_proj_b,       // [3*R]
    float* __restrict__ proj_k0_out,          // [3*R]
    float* __restrict__ static_k12_out,       // [2, 3*R]
    u32 R,
    u32 D
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps_per_blk = blockDim.x >> 5;
    const u32 row = blockIdx.x * warps_per_blk + wid;
    if (row >= 3u * R) return;

    const u32 tok0 = tok0_ptr[0];
    const u16* emb = markov_w1 + (u64)tok0 * R;
    const u32 width = 2u * R + 2u * D;
    const u16* w = rnn_proj_w + (u64)row * width;

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float af = 0.0f;

    if (((R & 7u) == 0u) && ((D & 7u) == 0u)) {
        const u32 R4 = R >> 3;
        const u32 D4 = D >> 3;
        const u32x4* w1 = reinterpret_cast<const u32x4*>(w + R);
        const u32x4* emb4 = reinterpret_cast<const u32x4*>(emb);
        if (R4 == 32u) {
            const u32x4 wv = w1[lane];
            const u32x4 ev = emb4[lane];
            a0 = dot2_f32_bf16(wv[0], ev[0], a0);
            a0 = dot2_f32_bf16(wv[1], ev[1], a0);
            a0 = dot2_f32_bf16(wv[2], ev[2], a0);
            a0 = dot2_f32_bf16(wv[3], ev[3], a0);
        } else {
            for (u32 i = lane; i < R4; i += 32u) {
                const u32x4 wv = w1[i];
                const u32x4 ev = emb4[i];
                a0 = dot2_f32_bf16(wv[0], ev[0], a0);
                a0 = dot2_f32_bf16(wv[1], ev[1], a0);
                a0 = dot2_f32_bf16(wv[2], ev[2], a0);
                a0 = dot2_f32_bf16(wv[3], ev[3], a0);
            }
        }

        const u32x4* w2 = reinterpret_cast<const u32x4*>(w + 2u * R);
        const u32x4* w3 = reinterpret_cast<const u32x4*>(w + 2u * R + D);
        const u32x4* h0_4 = reinterpret_cast<const u32x4*>(hidden_123);
        const u32x4* h1_4 = reinterpret_cast<const u32x4*>(hidden_123 + D);
        const u32x4* h2_4 = reinterpret_cast<const u32x4*>(hidden_123 + 2u * D);
        const u32x4* fr4 = reinterpret_cast<const u32x4*>(f_rnn);

        if (lane < D4) {
            u32 i = lane;
            u32x4 w2_cur = w2[i];
            u32x4 w3_cur = w3[i];
            for (;;) {
                const u32 i_nxt = i + 32u;
                const bool has_nxt = (i_nxt < D4);
                u32x4 w2_nxt, w3_nxt;
                if (has_nxt) {
                    w2_nxt = w2[i_nxt];
                    w3_nxt = w3[i_nxt];
                }
                const u32x4 x0 = h0_4[i];
                const u32x4 x1 = h1_4[i];
                const u32x4 x2 = h2_4[i];
                const u32x4 xf = fr4[i];
                a0 = dot2_f32_bf16(w2_cur[0], x0[0], a0);
                a1 = dot2_f32_bf16(w2_cur[0], x1[0], a1);
                a2 = dot2_f32_bf16(w2_cur[0], x2[0], a2);
                af = dot2_f32_bf16(w3_cur[0], xf[0], af);
                a0 = dot2_f32_bf16(w2_cur[1], x0[1], a0);
                a1 = dot2_f32_bf16(w2_cur[1], x1[1], a1);
                a2 = dot2_f32_bf16(w2_cur[1], x2[1], a2);
                af = dot2_f32_bf16(w3_cur[1], xf[1], af);
                a0 = dot2_f32_bf16(w2_cur[2], x0[2], a0);
                a1 = dot2_f32_bf16(w2_cur[2], x1[2], a1);
                a2 = dot2_f32_bf16(w2_cur[2], x2[2], a2);
                af = dot2_f32_bf16(w3_cur[2], xf[2], af);
                a0 = dot2_f32_bf16(w2_cur[3], x0[3], a0);
                a1 = dot2_f32_bf16(w2_cur[3], x1[3], a1);
                a2 = dot2_f32_bf16(w2_cur[3], x2[3], a2);
                af = dot2_f32_bf16(w3_cur[3], xf[3], af);
                if (!has_nxt) break;
                w2_cur = w2_nxt;
                w3_cur = w3_nxt;
                i = i_nxt;
            }
        }
    } else {
        const u16* w1 = w + R;
        for (u32 i = lane; i < R; i += 32u) {
            a0 = fmaf(bf16_to_f32(w1[i]), bf16_to_f32(emb[i]), a0);
        }
        const u16* w2 = w + 2u * R;
        const u16* w3 = w + 2u * R + D;
        for (u32 i = lane; i < D; i += 32u) {
            const float w2v = bf16_to_f32(w2[i]);
            a0 = fmaf(w2v, bf16_to_f32(hidden_123[i]), a0);
            a1 = fmaf(w2v, bf16_to_f32(hidden_123[D + i]), a1);
            a2 = fmaf(w2v, bf16_to_f32(hidden_123[2u * D + i]), a2);
            af = fmaf(bf16_to_f32(w3[i]), bf16_to_f32(f_rnn[i]), af);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_xor(a0, off, 32);
        a1 += __shfl_xor(a1, off, 32);
        a2 += __shfl_xor(a2, off, 32);
        af += __shfl_xor(af, off, 32);
    }
    if (lane == 0u) {
        const float fb = af + bf16_to_f32(rnn_proj_b[row]);
        proj_k0_out[row] = a0 + fb;
        static_k12_out[row] = a1 + fb;
        static_k12_out[3u * R + row] = a2 + fb;
    }
}

// Tiny L2-resident dynamic Markov RNN step (reads ONLY [W_state, W_emb] = 0.78 MB total for k=1,2!)
extern "C" __global__ __launch_bounds__(64) void dspark_rnn_dyn_gemv(
    const u16* __restrict__ state_bf16,     // [R]
    const u32* __restrict__ prev_tok_ptr,   // [1] GPU token ID
    const u16* __restrict__ markov_w1,      // [V, R]
    const u16* __restrict__ rnn_proj_w,     // [3*R, 2*R + 2*D]
    const float* __restrict__ static_in,    // [3*R] precomputed W_hid @ h_k + W_frnn @ f_rnn + bias
    float* __restrict__ proj_out,           // [3*R]
    u32 R,
    u32 D
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 warps_per_blk = blockDim.x >> 5;
    const u32 row = blockIdx.x * warps_per_blk + wid;
    if (row >= 3u * R) return;

    const u32 prev_tok = prev_tok_ptr[0];
    const u16* emb = markov_w1 + (u64)prev_tok * R;
    const u32 width = 2u * R + 2u * D;
    const u16* w = rnn_proj_w + (u64)row * width;

    float acc = 0.0f;
    if ((R & 7u) == 0u) {
        const u32 R4 = R >> 3;
        const u32x4* w0 = reinterpret_cast<const u32x4*>(w);
        const u32x4* w1 = reinterpret_cast<const u32x4*>(w + R);
        const u32x4* st4 = reinterpret_cast<const u32x4*>(state_bf16);
        const u32x4* emb4 = reinterpret_cast<const u32x4*>(emb);
        float acc0 = 0.0f, acc1 = 0.0f;
        if (R4 == 32u) {
            const u32x4 w0v = w0[lane];
            const u32x4 s0v = st4[lane];
            const u32x4 w1v = w1[lane];
            const u32x4 e1v = emb4[lane];
            acc0 = dot2_f32_bf16(w0v[0], s0v[0], acc0);
            acc1 = dot2_f32_bf16(w1v[0], e1v[0], acc1);
            acc0 = dot2_f32_bf16(w0v[1], s0v[1], acc0);
            acc1 = dot2_f32_bf16(w1v[1], e1v[1], acc1);
            acc0 = dot2_f32_bf16(w0v[2], s0v[2], acc0);
            acc1 = dot2_f32_bf16(w1v[2], e1v[2], acc1);
            acc0 = dot2_f32_bf16(w0v[3], s0v[3], acc0);
            acc1 = dot2_f32_bf16(w1v[3], e1v[3], acc1);
        } else {
            for (u32 i = lane; i < R4; i += 32u) {
                const u32x4 w0v = w0[i];
                const u32x4 s0v = st4[i];
                const u32x4 w1v = w1[i];
                const u32x4 e1v = emb4[i];
                acc0 = dot2_f32_bf16(w0v[0], s0v[0], acc0);
                acc1 = dot2_f32_bf16(w1v[0], e1v[0], acc1);
                acc0 = dot2_f32_bf16(w0v[1], s0v[1], acc0);
                acc1 = dot2_f32_bf16(w1v[1], e1v[1], acc1);
                acc0 = dot2_f32_bf16(w0v[2], s0v[2], acc0);
                acc1 = dot2_f32_bf16(w1v[2], e1v[2], acc1);
                acc0 = dot2_f32_bf16(w0v[3], s0v[3], acc0);
                acc1 = dot2_f32_bf16(w1v[3], e1v[3], acc1);
            }
        }
        acc = acc0 + acc1;
    } else {
        const u16* w1 = w + R;
        for (u32 i = lane; i < R; i += 32u) {
            acc = fmaf(bf16_to_f32(w[i]), bf16_to_f32(state_bf16[i]), acc);
            acc = fmaf(bf16_to_f32(w1[i]), bf16_to_f32(emb[i]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        proj_out[row] = acc + static_in[row];
    }
}

extern "C" __global__ __launch_bounds__(256) void dspark_rnn_gates(
    const float* __restrict__ proj,
    const u16* __restrict__ state_in,
    u16* __restrict__ state_out,
    u16* __restrict__ latent_out,
    u32 R,
    const float* __restrict__ base_logits,   // [V] nullable (for Cauchy-Schwarz seed)
    const u8* __restrict__ fold_w_i8,        // [V, R] nullable
    const float* __restrict__ fold_scale,    // [V] nullable
    const u32* __restrict__ seed_idx_ptr,    // [1] nullable
    float* __restrict__ prune_meta_out       // [3]: {seed_z, uint_as_float(v_seed), lat_norm_safe} nullable
) {
    __shared__ float s_sq[8];
    __shared__ float s_dot[8];
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    u16 lat_bf16 = 0u;
    if (i < R) {
        float g_raw = proj[i];
        float c_raw = proj[R + i];
        float o_raw = proj[2u * R + i];
        float st = bf16_to_f32(state_in[i]);
        // Exact BF16 rounding matching SGLang `_rnn_gates`
        float gate = bf16_round(1.0f / (1.0f + exp2f(-g_raw * 1.4426950408889634f)));
        float kept = bf16_round(gate * st);
        float blend = bf16_round(bf16_round(1.0f - gate) * bf16_round(tanhf(c_raw)));
        state_out[i] = f32_to_bf16(kept + blend);
        lat_bf16 = f32_to_bf16(tanhf(o_raw));
        latent_out[i] = lat_bf16;
    }

    // Fused exact Cauchy-Schwarz seed evaluation (0 extra kernel launches, 256-byte row read!)
    if (R == 256u && base_logits != nullptr && fold_w_i8 != nullptr &&
        fold_scale != nullptr && seed_idx_ptr != nullptr && prune_meta_out != nullptr) {
        const u32 tid = threadIdx.x;
        const u32 wid = tid >> 5;
        const u32 lane = tid & 31u;
        const u32 v_seed = seed_idx_ptr[0];
        const float lat_f = bf16_to_f32(lat_bf16);
        const float w_val = (float)(signed char)fold_w_i8[(u64)v_seed * 256u + tid];
        const float w_sq = warp_reduce_sum(lat_f * lat_f);
        const float w_dot = warp_reduce_sum(w_val * lat_f);
        if (lane == 0u) {
            s_sq[wid] = w_sq;
            s_dot[wid] = w_dot;
        }
        __syncthreads();
        if (tid == 0u) {
            float tot_sq = 0.0f;
            float tot_dot = 0.0f;
            #pragma unroll
            for (u32 w = 0u; w < 8u; ++w) {
                tot_sq += s_sq[w];
                tot_dot += s_dot[w];
            }
            const float seed_z = fmaf(tot_dot, fold_scale[v_seed], base_logits[v_seed]);
            const float lat_norm_safe = sqrtf(tot_sq) * 1.001f + 1e-4f;
            prune_meta_out[0] = seed_z;
            prune_meta_out[1] = __uint_as_float(v_seed);
            prune_meta_out[2] = lat_norm_safe;
        }
    }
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
        // Fast path: 4 contiguous rows/warp with 4x back-to-back u32x4 fold_w loads + vectorized base_logits!
        const u32x4 lat = reinterpret_cast<const u32x4*>(latent_bf16)[lane];
        const u32x4* fold_w4 = reinterpret_cast<const u32x4*>(fold_w);
        const bool aligned16 = ((((u64)base_logits) & 15ULL) == 0ULL);
        const bool has_bias = (fold_b != nullptr);
        const u32 V4 = V & ~3u;
        const u32 stride4 = total_warps * 4u;

        // Software-pipelined 4 contiguous rows/warp: overlaps next 4 rows' GDDR6 u32x4 fold_w loads
        // with the 16 v_dot2_f32_bf16 + 20 __shfl_xor reduction of the current 4 rows!
        u32 v0 = g_warp * 4u;
        if (v0 < V4) {
            u32x4 w0 = fold_w4[(u64)(v0 + 0u) * 32u + lane];
            u32x4 w1 = fold_w4[(u64)(v0 + 1u) * 32u + lane];
            u32x4 w2 = fold_w4[(u64)(v0 + 2u) * 32u + lane];
            u32x4 w3 = fold_w4[(u64)(v0 + 3u) * 32u + lane];
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            if (lane == 0u) {
                if (aligned16) {
                    const f32x4 bv4 = *reinterpret_cast<const f32x4*>(base_logits + v0);
                    b0 = bv4[0]; b1 = bv4[1]; b2 = bv4[2]; b3 = bv4[3];
                } else {
                    b0 = base_logits[v0 + 0u]; b1 = base_logits[v0 + 1u];
                    b2 = base_logits[v0 + 2u]; b3 = base_logits[v0 + 3u];
                }
                if (has_bias) {
                    b0 += bf16_to_f32(fold_b[v0 + 0u]); b1 += bf16_to_f32(fold_b[v0 + 1u]);
                    b2 += bf16_to_f32(fold_b[v0 + 2u]); b3 += bf16_to_f32(fold_b[v0 + 3u]);
                }
            }

            for (;;) {
                const u32 v_next = v0 + stride4;
                const bool has_next = (v_next < V4);
                u32x4 nw0, nw1, nw2, nw3;
                float nb0 = 0.0f, nb1 = 0.0f, nb2 = 0.0f, nb3 = 0.0f;
                if (has_next) {
                    nw0 = fold_w4[(u64)(v_next + 0u) * 32u + lane];
                    nw1 = fold_w4[(u64)(v_next + 1u) * 32u + lane];
                    nw2 = fold_w4[(u64)(v_next + 2u) * 32u + lane];
                    nw3 = fold_w4[(u64)(v_next + 3u) * 32u + lane];
                    if (lane == 0u) {
                        if (aligned16) {
                            const f32x4 bv4 = *reinterpret_cast<const f32x4*>(base_logits + v_next);
                            nb0 = bv4[0]; nb1 = bv4[1]; nb2 = bv4[2]; nb3 = bv4[3];
                        } else {
                            nb0 = base_logits[v_next + 0u]; nb1 = base_logits[v_next + 1u];
                            nb2 = base_logits[v_next + 2u]; nb3 = base_logits[v_next + 3u];
                        }
                        if (has_bias) {
                            nb0 += bf16_to_f32(fold_b[v_next + 0u]); nb1 += bf16_to_f32(fold_b[v_next + 1u]);
                            nb2 += bf16_to_f32(fold_b[v_next + 2u]); nb3 += bf16_to_f32(fold_b[v_next + 3u]);
                        }
                    }
                }

                float d0a = dot2_f32_bf16(w0[0], lat[0], 0.0f);
                float d0b = dot2_f32_bf16(w0[1], lat[1], 0.0f);
                d0a = dot2_f32_bf16(w0[2], lat[2], d0a);
                d0b = dot2_f32_bf16(w0[3], lat[3], d0b);

                float d1a = dot2_f32_bf16(w1[0], lat[0], 0.0f);
                float d1b = dot2_f32_bf16(w1[1], lat[1], 0.0f);
                d1a = dot2_f32_bf16(w1[2], lat[2], d1a);
                d1b = dot2_f32_bf16(w1[3], lat[3], d1b);

                float d2a = dot2_f32_bf16(w2[0], lat[0], 0.0f);
                float d2b = dot2_f32_bf16(w2[1], lat[1], 0.0f);
                d2a = dot2_f32_bf16(w2[2], lat[2], d2a);
                d2b = dot2_f32_bf16(w2[3], lat[3], d2b);

                float d3a = dot2_f32_bf16(w3[0], lat[0], 0.0f);
                float d3b = dot2_f32_bf16(w3[1], lat[1], 0.0f);
                d3a = dot2_f32_bf16(w3[2], lat[2], d3a);
                d3b = dot2_f32_bf16(w3[3], lat[3], d3b);

                float s0 = d0a + d0b;
                float s1 = d1a + d1b;
                float s2 = d2a + d2b;
                float s3 = d3a + d3b;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor(s0, off, 32);
                    s1 += __shfl_xor(s1, off, 32);
                    s2 += __shfl_xor(s2, off, 32);
                    s3 += __shfl_xor(s3, off, 32);
                }

                if (lane == 0u) {
                    const float z0 = b0 + s0;
                    const float z1 = b1 + s1;
                    const float z2 = b2 + s2;
                    const float z3 = b3 + s3;
                    if (z0 > best_v) { best_v = z0; best_i = v0 + 0u; }
                    if (z1 > best_v) { best_v = z1; best_i = v0 + 1u; }
                    if (z2 > best_v) { best_v = z2; best_i = v0 + 2u; }
                    if (z3 > best_v) { best_v = z3; best_i = v0 + 3u; }
                }

                if (!has_next) break;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                v0 = v_next;
            }
        }
        for (u32 v = V4 + g_warp; v < V; v += total_warps) {
            const u32x4 w = fold_w4[(u64)v * 32u + lane];
            float dot0 = dot2_f32_bf16(w[0], lat[0], 0.0f);
            float dot1 = dot2_f32_bf16(w[1], lat[1], 0.0f);
            dot0 = dot2_f32_bf16(w[2], lat[2], dot0);
            dot1 = dot2_f32_bf16(w[3], lat[3], dot1);
            float dot = warp_reduce_sum(dot0 + dot1);
            if (lane == 0u) {
                float z = base_logits[v] + dot + (has_bias ? bf16_to_f32(fold_b[v]) : 0.0f);
                if (z > best_v) {
                    best_v = z;
                    best_i = v;
                }
            }
        }
    } else {
        if (tid < R) s_lat[tid] = bf16_to_f32(latent_bf16[tid]);
        __syncthreads();
        const bool has_bias = (fold_b != nullptr);
        for (u32 v = g_warp; v < V; v += total_warps) {
            const u16* row = fold_w + (u64)v * R;
            float dot = 0.0f;
            #pragma unroll 4
            for (u32 k = lane; k < R; k += 32u) {
                dot = fmaf(bf16_to_f32(row[k]), s_lat[k], dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                float z = base_logits[v] + dot + (has_bias ? bf16_to_f32(fold_b[v]) : 0.0f);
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

// 3-way parallel argmax stage 2: reduces k=0 final draft token + k=1,2 base_logits pruning seeds in 1 launch!
// Grid: (3, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void dspark_argmax_stage2_m3(
    const float* __restrict__ block_max_val, // [3, n_blocks]
    const u32* __restrict__ block_max_idx,   // [3, n_blocks]
    u32* __restrict__ out_tok_k0,            // [1] -> draft_toks[1]
    u32* __restrict__ out_seed_k12,          // [2] -> prune_seed_idx[0..1]
    u32 n_blocks
) {
    __shared__ float sv[256];
    __shared__ u32 si[256];
    const u32 slot = blockIdx.x;
    if (slot >= 3u) return;
    const u32 tid = threadIdx.x;
    const float* bmv = block_max_val + (u64)slot * n_blocks;
    const u32* bmi = block_max_idx + (u64)slot * n_blocks;
    float bv = -1e30f;
    u32 bi = 0u;
    for (u32 i = tid; i < n_blocks; i += 256u) {
        const float v = bmv[i];
        if (v > bv) {
            bv = v;
            bi = bmi[i];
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
    if (tid == 0u) {
        if (slot == 0u) out_tok_k0[0] = si[0];
        else out_seed_k12[slot - 1u] = si[0];
    }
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

    const float LOG2E = 1.4426950408889634f;
    const float NEG2_LOG2E = -2.8853900817779268f;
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
            if (use_cap) {
                const float x = z * inv_cap;
                const float e = exp2f(fabsf(x) * NEG2_LOG2E);
                z = softcap * copysignf((1.0f - e) / (1.0f + e), x);
            }
            if (z > lm) {
                ls = ls * exp2f((lm - z) * LOG2E) + 1.0f;
                lm = z;
                li = base_v + j;
            } else {
                ls += exp2f((z - lm) * LOG2E);
            }
        }
    }
    if (blockIdx.x == 0u) {
        const u32 tail_v = (V4 << 2) + tid;
        if (tail_v < V) {
            float z = row[tail_v];
            if (use_cap) {
                const float x = z * inv_cap;
                const float e = exp2f(fabsf(x) * NEG2_LOG2E);
                z = softcap * copysignf((1.0f - e) / (1.0f + e), x);
            }
            if (z > lm) {
                ls = ls * exp2f((lm - z) * LOG2E) + 1.0f;
                lm = z;
                li = tail_v;
            } else {
                ls += exp2f((z - lm) * LOG2E);
            }
        }
    }

    // Fast Wave32 shuffle reduction before 8-warp LDS reduction (1 barrier instead of 8!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float m2 = __shfl_xor(lm, off, 32);
        const float s2 = __shfl_xor(ls, off, 32);
        const u32 i2 = (u32)__shfl_xor((int)li, off, 32);
        if (m2 > lm) {
            ls = ls * exp2f((lm - m2) * LOG2E) + s2;
            lm = m2;
            li = i2;
        } else {
            ls = ls + s2 * exp2f((m2 - lm) * LOG2E);
        }
    }

    __shared__ float sm[8];
    __shared__ u32 si[8];
    __shared__ float ss[8];
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    if (lane == 0u) {
        sm[wid] = lm;
        si[wid] = li;
        ss[wid] = ls;
    }
    __syncthreads();

    if (tid == 0u) {
        float fm = sm[0];
        u32 fi = si[0];
        float fs = ss[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            const float m2 = sm[w];
            const float s2 = ss[w];
            const u32 i2 = si[w];
            if (m2 > fm) {
                fs = fs * exp2f((fm - m2) * LOG2E) + s2;
                fm = m2;
                fi = i2;
            } else {
                fs += s2 * exp2f((m2 - fm) * LOG2E);
            }
        }
        blk_max[(u64)b * NB + blockIdx.x] = fm;
        blk_idx[(u64)b * NB + blockIdx.x] = fi;
        blk_sum[(u64)b * NB + blockIdx.x] = fs;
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

    const float LOG2E = 1.4426950408889634f;
    float lm = -1e30f;
    u32 li = 0u;
    float ls = 0.0f;
    for (u32 i = tid; i < NB; i += 256u) {
        float m2 = bm[i];
        float s2 = bs[i];
        u32 i2 = bi[i];
        if (m2 > lm) {
            ls = ls * exp2f((lm - m2) * LOG2E) + s2;
            lm = m2;
            li = i2;
        } else {
            ls += s2 * exp2f((m2 - lm) * LOG2E);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float m2 = __shfl_xor(lm, off, 32);
        const float s2 = __shfl_xor(ls, off, 32);
        const u32 i2 = (u32)__shfl_xor((int)li, off, 32);
        if (m2 > lm) {
            ls = ls * exp2f((lm - m2) * LOG2E) + s2;
            lm = m2;
            li = i2;
        } else {
            ls = ls + s2 * exp2f((m2 - lm) * LOG2E);
        }
    }

    __shared__ float sm[8];
    __shared__ u32 si[8];
    __shared__ float ss[8];
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    if (lane == 0u) {
        sm[wid] = lm;
        si[wid] = li;
        ss[wid] = ls;
    }
    __syncthreads();

    if (tid == 0u) {
        float fm = sm[0];
        u32 fi = si[0];
        float fs = ss[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            const float m2 = sm[w];
            const float s2 = ss[w];
            const u32 i2 = si[w];
            if (m2 > fm) {
                fs = fs * exp2f((fm - m2) * LOG2E) + s2;
                fm = m2;
                fi = i2;
            } else {
                fs += s2 * exp2f((m2 - fm) * LOG2E);
            }
        }
        // log_softmax(max) = max - (max + log(sum_exp)) = -log(sum_exp)
        float lp = -logf(fmaxf(fs, 1e-30f));
        out_pairs[2u * b + 0u] = fi;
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
    if (((total & 3u) == 0u) && ((((u64)d.live_state | (u64)d.saved_state) & 15ULL) == 0ULL)) {
        const f32x4* src4 = reinterpret_cast<const f32x4*>(d.live_state);
        f32x4* dst4 = reinterpret_cast<f32x4*>(d.saved_state);
        const u32 total4 = total >> 2;
        for (u32 i = blockIdx.x * 256u + threadIdx.x; i < total4; i += gridDim.x * 256u) {
            dst4[i] = src4[i];
        }
    } else {
        for (u32 i = blockIdx.x * 256u + threadIdx.x; i < total; i += gridDim.x * 256u) {
            d.saved_state[i] = d.live_state[i];
        }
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
    if (((d.C & 3u) == 0u) && ((((u64)d.live_state | (u64)d.saved_state) & 15ULL) == 0ULL) && ((((u64)d.step_x) & 7ULL) == 0ULL)) {
        const u32 C4 = d.C >> 2;
        const f32x4* saved4 = reinterpret_cast<const f32x4*>(d.saved_state);
        const u32x2* stepx4 = reinterpret_cast<const u32x2*>(d.step_x);
        f32x4* live4 = reinterpret_cast<f32x4*>(d.live_state);
        for (u32 c4 = blockIdx.x * 256u + threadIdx.x; c4 < C4; c4 += gridDim.x * 256u) {
            for (u32 s = 0u; s < nm1; ++s) {
                const u32 back = (d.K - 2u) - s;
                f32x4 xv;
                if (commit_len - 1u >= back) {
                    const u32x2 pk = stepx4[(u64)(commit_len - 1u - back) * C4 + c4];
                    xv[0] = bf16_lo_to_f32(pk[0]);
                    xv[1] = bf16_hi_to_f32(pk[0]);
                    xv[2] = bf16_lo_to_f32(pk[1]);
                    xv[3] = bf16_hi_to_f32(pk[1]);
                } else {
                    const u32 old_s = nm1 + (commit_len - 1u) - back;
                    xv = saved4[(u64)old_s * C4 + c4];
                }
                live4[(u64)s * C4 + c4] = xv;
            }
        }
    } else {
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
// 13. Copy FP32 [T, D] -> BF16 tap slot `taps[t, tap_idx, d]` (vectorized 4x/8x!)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void dspark_capture_tap_f32(
    const float* __restrict__ src_f32,      // [T, D]
    u16* __restrict__ taps_bf16,            // [T, 4, D]
    u32 T,
    u32 D,
    u32 tap_idx
) {
    if (((D & 3u) == 0u) && ((((u64)src_f32) & 15ULL) == 0ULL) && ((((u64)taps_bf16) & 7ULL) == 0ULL)) {
        const u32 D4 = D >> 2;
        const u64 idx4 = (u64)blockIdx.x * blockDim.x + threadIdx.x;
        const u64 total4 = (u64)T * D4;
        if (idx4 >= total4) return;
        const u32 t = (u32)(idx4 / D4);
        const u32 d4 = (u32)(idx4 - (u64)t * D4);
        const f32x4 v = reinterpret_cast<const f32x4*>(src_f32)[idx4];
        u32x2 pk;
        pk[0] = pack_bf16_2(v[0], v[1]);
        pk[1] = pack_bf16_2(v[2], v[3]);
        reinterpret_cast<u32x2*>(taps_bf16 + ((u64)t * 4u + tap_idx) * D)[d4] = pk;
        return;
    }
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
    if (((D & 7u) == 0u) && ((((u64)src_bf16 | (u64)taps_bf16) & 15ULL) == 0ULL)) {
        const u32 D8 = D >> 3;
        const u64 idx8 = (u64)blockIdx.x * blockDim.x + threadIdx.x;
        const u64 total8 = (u64)T * D8;
        if (idx8 >= total8) return;
        const u32 t = (u32)(idx8 / D8);
        const u32 d8 = (u32)(idx8 - (u64)t * D8);
        reinterpret_cast<u32x4*>(taps_bf16 + ((u64)t * 4u + tap_idx) * D)[d8] =
            reinterpret_cast<const u32x4*>(src_bf16)[idx8];
        return;
    }
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)T * D;
    if (idx >= total) return;
    const u32 t = (u32)(idx / D);
    const u32 d = (u32)(idx - (u64)t * D);
    taps_bf16[((u64)t * 4u + tap_idx) * D + d] = src_bf16[idx];
}

// ============================================================================
// 14. W8A16 Symmetric Per-Row INT8 DSpark Draft Kernels (2x GDDR6 BW Cut!)
//     Exact BF16 activations x symmetric per-row INT8 weights (0% target parity risk,
//     since target verification remains 100% untouched lossless BF16/NVFP4).
// ============================================================================

// One-time GPU quantization: BF16 [N, K] -> INT8 [N, K] + FP32 scale [N] (+ optional exact row L2 norm [N])
// Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1) (8 Wave32 warps/WG, 1 warp/row)
extern "C" __global__ __launch_bounds__(256) void dspark_quantize_bf16_to_i8(
    const u16* __restrict__ src_bf16,
    u8* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    float* __restrict__ dst_l2,
    u32 N,
    u32 K
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    if (row >= N) return;

    const u32 K8 = K >> 3;
    const u32x4* src4 = reinterpret_cast<const u32x4*>(src_bf16 + (u64)row * K);
    u32x2* dst2 = reinterpret_cast<u32x2*>(dst_i8 + (u64)row * K);

    float amax = 0.0f;
    for (u32 k = lane; k < K8; k += 32u) {
        const u32x4 v = src4[k];
        amax = fmaxf(amax, fabsf(bf16_lo_to_f32(v[0])));
        amax = fmaxf(amax, fabsf(bf16_hi_to_f32(v[0])));
        amax = fmaxf(amax, fabsf(bf16_lo_to_f32(v[1])));
        amax = fmaxf(amax, fabsf(bf16_hi_to_f32(v[1])));
        amax = fmaxf(amax, fabsf(bf16_lo_to_f32(v[2])));
        amax = fmaxf(amax, fabsf(bf16_hi_to_f32(v[2])));
        amax = fmaxf(amax, fabsf(bf16_lo_to_f32(v[3])));
        amax = fmaxf(amax, fabsf(bf16_hi_to_f32(v[3])));
    }
    amax = warp_reduce_max(amax);

    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) {
        dst_scale[row] = scale;
    }

    float q_sq = 0.0f;
    for (u32 k = lane; k < K8; k += 32u) {
        const u32x4 v = src4[k];
        const int q0 = quant_i8_sym(bf16_lo_to_f32(v[0]), inv_scale);
        const int q1 = quant_i8_sym(bf16_hi_to_f32(v[0]), inv_scale);
        const int q2 = quant_i8_sym(bf16_lo_to_f32(v[1]), inv_scale);
        const int q3 = quant_i8_sym(bf16_hi_to_f32(v[1]), inv_scale);
        const int q4 = quant_i8_sym(bf16_lo_to_f32(v[2]), inv_scale);
        const int q5 = quant_i8_sym(bf16_hi_to_f32(v[2]), inv_scale);
        const int q6 = quant_i8_sym(bf16_lo_to_f32(v[3]), inv_scale);
        const int q7 = quant_i8_sym(bf16_hi_to_f32(v[3]), inv_scale);
        if (dst_l2 != nullptr) {
            q_sq += (float)(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7);
        }
        u32x2 pk;
        pk[0] = pack_i8_4(q0, q1, q2, q3);
        pk[1] = pack_i8_4(q4, q5, q6, q7);
        dst2[k] = pk;
    }
    if (dst_l2 != nullptr) {
        q_sq = warp_reduce_sum(q_sq);
        if (lane == 0u) {
            dst_l2[row] = scale * sqrtf(q_sq);
        }
    }
}

// W8A16 B=8 GEMM (128-bit u32x4 weight loads, 2x fewer global load instructions!)
extern "C" __global__ __launch_bounds__(256) void dspark_b8_gemm_i8(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u8* __restrict__ w_i8,        // [N, K]
    const float* __restrict__ w_scale,  // [N]
    u16* __restrict__ y_bf16,           // [8, N]
    u32 N,
    u32 K
) {
    __shared__ u32 s_x[2][8][8][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;
    const u32 K16 = K >> 4;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if (((K & 15u) == 0u) && ((((u64)w_i8) & 15ULL) == 0ULL)) {
        const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row * K) : nullptr;
        u32x4 w_cur;
        if (lane < K16) {
            const u32 k2 = lane << 1;
            const u32x4 xv0 = x4[(u64)wid * K4 + k2];
            const u32x4 xv1 = x4[(u64)wid * K4 + k2 + 1u];
            if (w_row4 != nullptr) w_cur = w_row4[lane];
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k16 = 0u; k16 < K16; k16 += 32u) {
            const u32 k16_next = k16 + 32u;
            const u32 nxt = cur ^ 1u;
            const bool has_next = (k16_next + lane) < K16;
            u32x4 xvn0, xvn1, w_nxt;
            if (has_next) {
                const u32 kn2 = (k16_next + lane) << 1;
                xvn0 = x4[(u64)wid * K4 + kn2];
                xvn1 = x4[(u64)wid * K4 + kn2 + 1u];
                if (w_row4 != nullptr) w_nxt = w_row4[k16_next + lane];
            }

            if (w_row4 != nullptr && (k16 + lane) < K16) {
                u32x2 wlo; wlo[0] = w_cur[0]; wlo[1] = w_cur[1];
                u32x2 whi; whi[0] = w_cur[2]; whi[1] = w_cur[3];
                const u32x4 wf0 = unpack_i8x8_to_bf16x8(wlo);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(wf0[0], s_x[cur][b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[1], s_x[cur][b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[2], s_x[cur][b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[3], s_x[cur][b][3][lane], acc[b]);
                }
                const u32x4 wf1 = unpack_i8x8_to_bf16x8(whi);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(wf1[0], s_x[cur][b][4][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[1], s_x[cur][b][5][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[2], s_x[cur][b][6][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[3], s_x[cur][b][7][lane], acc[b]);
                }
            }

            if (k16_next < K16) {
                if (has_next) {
                    s_x[nxt][wid][0][lane] = xvn0[0];
                    s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2];
                    s_x[nxt][wid][3][lane] = xvn0[3];
                    s_x[nxt][wid][4][lane] = xvn1[0];
                    s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2];
                    s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                w_cur = w_nxt;
                cur = nxt;
            }
        }
    } else {
        const u32x2* w_row2 = (row < N) ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row * K) : nullptr;
        u32x2 w_cur0, w_cur1;
        if (lane < K4) {
            const u32x4 xv0 = x4[(u64)wid * K4 + lane];
            if (w_row2 != nullptr) w_cur0 = w_row2[lane];
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
        }
        if (32u + lane < K4) {
            const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
            if (w_row2 != nullptr) w_cur1 = w_row2[32u + lane];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k = 0u; k < K4; k += 64u) {
            const u32 k_next = k + 64u;
            const u32 nxt = cur ^ 1u;
            const bool has_n0 = (k_next + lane) < K4;
            const bool has_n1 = (k_next + 32u + lane) < K4;
            u32x4 xvn0, xvn1;
            u32x2 w_nxt0, w_nxt1;
            if (has_n0) {
                xvn0 = x4[(u64)wid * K4 + k_next + lane];
                if (w_row2 != nullptr) w_nxt0 = w_row2[k_next + lane];
            }
            if (has_n1) {
                xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];
                if (w_row2 != nullptr) w_nxt1 = w_row2[k_next + 32u + lane];
            }

            if (w_row2 != nullptr) {
                if (k + lane < K4) {
                    const u32x4 wf0 = unpack_i8x8_to_bf16x8(w_cur0);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        acc[b] = dot2_f32_bf16(wf0[0], s_x[cur][b][0][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[1], s_x[cur][b][1][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[2], s_x[cur][b][2][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[3], s_x[cur][b][3][lane], acc[b]);
                    }
                }
                if (k + 32u + lane < K4) {
                    const u32x4 wf1 = unpack_i8x8_to_bf16x8(w_cur1);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        acc[b] = dot2_f32_bf16(wf1[0], s_x[cur][b][4][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[1], s_x[cur][b][5][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[2], s_x[cur][b][6][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[3], s_x[cur][b][7][lane], acc[b]);
                    }
                }
            }

            if (k_next < K4) {
                if (has_n0) {
                    s_x[nxt][wid][0][lane] = xvn0[0];
                    s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2];
                    s_x[nxt][wid][3][lane] = xvn0[3];
                }
                if (has_n1) {
                    s_x[nxt][wid][4][lane] = xvn1[0];
                    s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2];
                    s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                w_cur0 = w_nxt0;
                w_cur1 = w_nxt1;
                cur = nxt;
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                acc[b] += __shfl_xor(acc[b], off, 32);
            }
        }
        if (lane == 0u) {
            const float sc = w_scale[row];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                y_bf16[(u64)b * N + row] = f32_to_bf16(acc[b] * sc);
            }
        }
    }
}

// W8A16 B=8 Fused QKV Projection (128-bit u32x4 weight loads!)
extern "C" __global__ __launch_bounds__(256) void dspark_b8_qkv_i8(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u8* __restrict__ wq_i8,       // [N_q, K]
    const u8* __restrict__ wk_i8,       // [N_kv, K]
    const u8* __restrict__ wv_i8,       // [N_kv, K]
    const float* __restrict__ sq_f32,   // [N_q]
    const float* __restrict__ sk_f32,   // [N_kv]
    const float* __restrict__ sv_f32,   // [N_kv]
    u16* __restrict__ q_bf16,           // [8, N_q]
    u16* __restrict__ k_bf16,           // [8, N_kv]
    u16* __restrict__ v_bf16,           // [8, N_kv]
    u32 N_q,
    u32 N_kv,
    u32 K
) {
    __shared__ u32 s_x[2][8][8][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 total_n = N_q + 2u * N_kv;
    const u32 K4 = K >> 3;
    const u32 K16 = K >> 4;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u8* w_row_u8 = nullptr;
    const float* s_ptr = nullptr;
    u16* y_dst = nullptr;
    u32 y_col = 0u;
    u32 y_stride = 0u;

    if (row < N_q) {
        w_row_u8 = wq_i8 + (u64)row * K;
        s_ptr = sq_f32;
        y_dst = q_bf16;
        y_col = row;
        y_stride = N_q;
    } else if (row < N_q + N_kv) {
        const u32 r = row - N_q;
        w_row_u8 = wk_i8 + (u64)r * K;
        s_ptr = sk_f32;
        y_dst = k_bf16;
        y_col = r;
        y_stride = N_kv;
    } else if (row < total_n) {
        const u32 r = row - N_q - N_kv;
        w_row_u8 = wv_i8 + (u64)r * K;
        s_ptr = sv_f32;
        y_dst = v_bf16;
        y_col = r;
        y_stride = N_kv;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if ((K & 15u) == 0u) {
        const u32x4* w_row4 = reinterpret_cast<const u32x4*>(w_row_u8);
        u32x4 w_cur;
        if (lane < K16) {
            const u32 k2 = lane << 1;
            const u32x4 xv0 = x4[(u64)wid * K4 + k2];
            const u32x4 xv1 = x4[(u64)wid * K4 + k2 + 1u];
            if (w_row4 != nullptr) w_cur = w_row4[lane];
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k16 = 0u; k16 < K16; k16 += 32u) {
            const u32 k16_next = k16 + 32u;
            const u32 nxt = cur ^ 1u;
            const bool has_next = (k16_next + lane) < K16;
            u32x4 xvn0, xvn1, w_nxt;
            if (has_next) {
                const u32 kn2 = (k16_next + lane) << 1;
                xvn0 = x4[(u64)wid * K4 + kn2];
                xvn1 = x4[(u64)wid * K4 + kn2 + 1u];
                if (w_row4 != nullptr) w_nxt = w_row4[k16_next + lane];
            }

            if (w_row4 != nullptr && (k16 + lane) < K16) {
                u32x2 wlo; wlo[0] = w_cur[0]; wlo[1] = w_cur[1];
                u32x2 whi; whi[0] = w_cur[2]; whi[1] = w_cur[3];
                const u32x4 wf0 = unpack_i8x8_to_bf16x8(wlo);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(wf0[0], s_x[cur][b][0][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[1], s_x[cur][b][1][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[2], s_x[cur][b][2][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf0[3], s_x[cur][b][3][lane], acc[b]);
                }
                const u32x4 wf1 = unpack_i8x8_to_bf16x8(whi);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    acc[b] = dot2_f32_bf16(wf1[0], s_x[cur][b][4][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[1], s_x[cur][b][5][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[2], s_x[cur][b][6][lane], acc[b]);
                    acc[b] = dot2_f32_bf16(wf1[3], s_x[cur][b][7][lane], acc[b]);
                }
            }

            if (k16_next < K16) {
                if (has_next) {
                    s_x[nxt][wid][0][lane] = xvn0[0];
                    s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2];
                    s_x[nxt][wid][3][lane] = xvn0[3];
                    s_x[nxt][wid][4][lane] = xvn1[0];
                    s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2];
                    s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                w_cur = w_nxt;
                cur = nxt;
            }
        }
    } else {
        const u32x2* w_row2 = reinterpret_cast<const u32x2*>(w_row_u8);
        u32x2 w_cur0, w_cur1;
        if (lane < K4) {
            const u32x4 xv0 = x4[(u64)wid * K4 + lane];
            if (w_row2 != nullptr) w_cur0 = w_row2[lane];
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
        }
        if (32u + lane < K4) {
            const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
            if (w_row2 != nullptr) w_cur1 = w_row2[32u + lane];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k = 0u; k < K4; k += 64u) {
            const u32 k_next = k + 64u;
            const u32 nxt = cur ^ 1u;
            const bool has_n0 = (k_next + lane) < K4;
            const bool has_n1 = (k_next + 32u + lane) < K4;
            u32x4 xvn0, xvn1;
            u32x2 w_nxt0, w_nxt1;
            if (has_n0) {
                xvn0 = x4[(u64)wid * K4 + k_next + lane];
                if (w_row2 != nullptr) w_nxt0 = w_row2[k_next + lane];
            }
            if (has_n1) {
                xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];
                if (w_row2 != nullptr) w_nxt1 = w_row2[k_next + 32u + lane];
            }

            if (w_row2 != nullptr) {
                if (k + lane < K4) {
                    const u32x4 wf0 = unpack_i8x8_to_bf16x8(w_cur0);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        acc[b] = dot2_f32_bf16(wf0[0], s_x[cur][b][0][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[1], s_x[cur][b][1][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[2], s_x[cur][b][2][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf0[3], s_x[cur][b][3][lane], acc[b]);
                    }
                }
                if (k + 32u + lane < K4) {
                    const u32x4 wf1 = unpack_i8x8_to_bf16x8(w_cur1);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        acc[b] = dot2_f32_bf16(wf1[0], s_x[cur][b][4][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[1], s_x[cur][b][5][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[2], s_x[cur][b][6][lane], acc[b]);
                        acc[b] = dot2_f32_bf16(wf1[3], s_x[cur][b][7][lane], acc[b]);
                    }
                }
            }

            if (k_next < K4) {
                if (has_n0) {
                    s_x[nxt][wid][0][lane] = xvn0[0];
                    s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2];
                    s_x[nxt][wid][3][lane] = xvn0[3];
                }
                if (has_n1) {
                    s_x[nxt][wid][4][lane] = xvn1[0];
                    s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2];
                    s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                w_cur0 = w_nxt0;
                w_cur1 = w_nxt1;
                cur = nxt;
            }
        }
    }

    if (y_dst != nullptr) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                acc[b] += __shfl_xor(acc[b], off, 32);
            }
        }
        if (lane == 0u) {
            const float sc = s_ptr[y_col];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                y_dst[(u64)b * y_stride + y_col] = f32_to_bf16(acc[b] * sc);
            }
        }
    }
}

// W8A16 B=8 Fused Gate+Up+SwiGLU (128-bit u32x4 weight loads!)
extern "C" __global__ __launch_bounds__(256) void dspark_b8_gate_up_swiglu_i8(
    const u16* __restrict__ x_bf16,     // [8, K]
    const u8* __restrict__ wgate_i8,    // [I, K]
    const u8* __restrict__ wup_i8,      // [I, K]
    const float* __restrict__ sg_f32,   // [I]
    const float* __restrict__ su_f32,   // [I]
    u16* __restrict__ act_bf16,         // [8, I]
    u32 I,
    u32 K
) {
    __shared__ u32 s_x[2][8][8][32];
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;
    const u32 K16 = K >> 4;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    float acc_g[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if (((K & 15u) == 0u) && ((((u64)wgate_i8 | (u64)wup_i8) & 15ULL) == 0ULL)) {
        const u32x4* wg_row4 = (row < I) ? reinterpret_cast<const u32x4*>(wgate_i8 + (u64)row * K) : nullptr;
        const u32x4* wu_row4 = (row < I) ? reinterpret_cast<const u32x4*>(wup_i8 + (u64)row * K) : nullptr;

        u32x4 wg_cur, wu_cur;
        if (lane < K16) {
            const u32 k2 = lane << 1;
            const u32x4 xv0 = x4[(u64)wid * K4 + k2];
            const u32x4 xv1 = x4[(u64)wid * K4 + k2 + 1u];
            if (wg_row4 != nullptr) {
                wg_cur = wg_row4[lane];
                wu_cur = wu_row4[lane];
            }
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k16 = 0u; k16 < K16; k16 += 32u) {
            const u32 k16_next = k16 + 32u;
            const u32 nxt = cur ^ 1u;
            const bool has_next = (k16_next + lane) < K16;

            u32x4 xvn0, xvn1, wg_nxt, wu_nxt;
            if (has_next) {
                const u32 kn2 = (k16_next + lane) << 1;
                xvn0 = x4[(u64)wid * K4 + kn2];
                xvn1 = x4[(u64)wid * K4 + kn2 + 1u];
                if (wg_row4 != nullptr) {
                    wg_nxt = wg_row4[k16_next + lane];
                    wu_nxt = wu_row4[k16_next + lane];
                }
            }

            if (wg_row4 != nullptr && (k16 + lane) < K16) {
                {
                    u32x2 wgl; wgl[0] = wg_cur[0]; wgl[1] = wg_cur[1];
                    u32x2 wul; wul[0] = wu_cur[0]; wul[1] = wu_cur[1];
                    const u32x4 wgf = unpack_i8x8_to_bf16x8(wgl);
                    const u32x4 wuf = unpack_i8x8_to_bf16x8(wul);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        const u32 x0 = s_x[cur][b][0][lane];
                        const u32 x1 = s_x[cur][b][1][lane];
                        const u32 x2 = s_x[cur][b][2][lane];
                        const u32 x3 = s_x[cur][b][3][lane];
                        acc_g[b] = dot2_f32_bf16(wgf[0], x0, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[0], x0, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[1], x1, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[1], x1, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[2], x2, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[2], x2, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[3], x3, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[3], x3, acc_u[b]);
                    }
                }
                {
                    u32x2 wgh; wgh[0] = wg_cur[2]; wgh[1] = wg_cur[3];
                    u32x2 wuh; wuh[0] = wu_cur[2]; wuh[1] = wu_cur[3];
                    const u32x4 wgf = unpack_i8x8_to_bf16x8(wgh);
                    const u32x4 wuf = unpack_i8x8_to_bf16x8(wuh);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        const u32 x0 = s_x[cur][b][4][lane];
                        const u32 x1 = s_x[cur][b][5][lane];
                        const u32 x2 = s_x[cur][b][6][lane];
                        const u32 x3 = s_x[cur][b][7][lane];
                        acc_g[b] = dot2_f32_bf16(wgf[0], x0, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[0], x0, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[1], x1, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[1], x1, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[2], x2, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[2], x2, acc_u[b]);
                        acc_g[b] = dot2_f32_bf16(wgf[3], x3, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[3], x3, acc_u[b]);
                    }
                }
            }

            if (k16_next < K16) {
                if (has_next) {
                    s_x[nxt][wid][0][lane] = xvn0[0];
                    s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2];
                    s_x[nxt][wid][3][lane] = xvn0[3];
                    s_x[nxt][wid][4][lane] = xvn1[0];
                    s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2];
                    s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                wg_cur = wg_nxt;
                wu_cur = wu_nxt;
                cur = nxt;
            }
        }
    } else {
        const u32x2* wg_row2 = (row < I) ? reinterpret_cast<const u32x2*>(wgate_i8 + (u64)row * K) : nullptr;
        const u32x2* wu_row2 = (row < I) ? reinterpret_cast<const u32x2*>(wup_i8 + (u64)row * K) : nullptr;
        u32x2 wg_cur, wu_cur;
        if (lane < K4) {
            const u32x4 xv0 = x4[(u64)wid * K4 + lane];
            if (wg_row2 != nullptr) {
                wg_cur = wg_row2[lane];
                wu_cur = wu_row2[lane];
            }
            s_x[0][wid][0][lane] = xv0[0];
            s_x[0][wid][1][lane] = xv0[1];
            s_x[0][wid][2][lane] = xv0[2];
            s_x[0][wid][3][lane] = xv0[3];
        }
        if (32u + lane < K4) {
            const u32x4 xv1 = x4[(u64)wid * K4 + 32u + lane];
            s_x[0][wid][4][lane] = xv1[0];
            s_x[0][wid][5][lane] = xv1[1];
            s_x[0][wid][6][lane] = xv1[2];
            s_x[0][wid][7][lane] = xv1[3];
        }
        __syncthreads();

        u32 cur = 0u;
        for (u32 k = 0u; k < K4; k += 64u) {
            const u32 k_next = k + 64u;
            const u32 nxt = cur ^ 1u;
            const bool has_hi = (k + 32u + lane) < K4;
            const bool has_n0 = (k_next + lane) < K4;
            const bool has_n1 = (k_next + 32u + lane) < K4;

            u32x2 wg_hi, wu_hi;
            if (wg_row2 != nullptr && has_hi) {
                wg_hi = wg_row2[k + 32u + lane];
                wu_hi = wu_row2[k + 32u + lane];
            }

            if (wg_row2 != nullptr && (k + lane) < K4) {
                const u32x4 wgf = unpack_i8x8_to_bf16x8(wg_cur);
                const u32x4 wuf = unpack_i8x8_to_bf16x8(wu_cur);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    const u32 x0 = s_x[cur][b][0][lane];
                    const u32 x1 = s_x[cur][b][1][lane];
                    const u32 x2 = s_x[cur][b][2][lane];
                    const u32 x3 = s_x[cur][b][3][lane];
                    acc_g[b] = dot2_f32_bf16(wgf[0], x0, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[0], x0, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[1], x1, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[1], x1, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[2], x2, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[2], x2, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[3], x3, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[3], x3, acc_u[b]);
                }
            }

            u32x4 xvn0, xvn1;
            u32x2 wg_nxt, wu_nxt;
            if (has_n0) {
                xvn0 = x4[(u64)wid * K4 + k_next + lane];
                if (wg_row2 != nullptr) {
                    wg_nxt = wg_row2[k_next + lane];
                    wu_nxt = wu_row2[k_next + lane];
                }
            }
            if (has_n1) xvn1 = x4[(u64)wid * K4 + k_next + 32u + lane];

            if (wg_row2 != nullptr && has_hi) {
                const u32x4 wgf = unpack_i8x8_to_bf16x8(wg_hi);
                const u32x4 wuf = unpack_i8x8_to_bf16x8(wu_hi);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    const u32 x0 = s_x[cur][b][4][lane];
                    const u32 x1 = s_x[cur][b][5][lane];
                    const u32 x2 = s_x[cur][b][6][lane];
                    const u32 x3 = s_x[cur][b][7][lane];
                    acc_g[b] = dot2_f32_bf16(wgf[0], x0, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[0], x0, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[1], x1, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[1], x1, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[2], x2, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[2], x2, acc_u[b]);
                    acc_g[b] = dot2_f32_bf16(wgf[3], x3, acc_g[b]); acc_u[b] = dot2_f32_bf16(wuf[3], x3, acc_u[b]);
                }
            }

            if (k_next < K4) {
                if (has_n0) {
                    s_x[nxt][wid][0][lane] = xvn0[0]; s_x[nxt][wid][1][lane] = xvn0[1];
                    s_x[nxt][wid][2][lane] = xvn0[2]; s_x[nxt][wid][3][lane] = xvn0[3];
                }
                if (has_n1) {
                    s_x[nxt][wid][4][lane] = xvn1[0]; s_x[nxt][wid][5][lane] = xvn1[1];
                    s_x[nxt][wid][6][lane] = xvn1[2]; s_x[nxt][wid][7][lane] = xvn1[3];
                }
                __syncthreads();
                wg_cur = wg_nxt; wu_cur = wu_nxt; cur = nxt;
            }
        }
    }

    if (row < I) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                acc_g[b] += __shfl_xor(acc_g[b], off, 32);
                acc_u[b] += __shfl_xor(acc_u[b], off, 32);
            }
        }
        if (lane == 0u) {
            const float sc_g = sg_f32[row];
            const float sc_u = su_f32[row];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                const float g = acc_g[b] * sc_g;
                const float u = acc_u[b] * sc_u;
                const float sg = g / (1.0f + exp2f(-g * 1.4426950408889634f));
                act_bf16[(u64)b * I + row] = f32_to_bf16(sg * u);
            }
        }
    }
}

// W8A16 Pruned M=3 GEMM (Draft Layer 2 o_proj & down_proj — 128-bit u32x4 weight loads!)
extern "C" __global__ __launch_bounds__(256) void dspark_m3_gemm_i8(
    const u16* __restrict__ x_bf16,     // [3, K]
    const u8* __restrict__ w_i8,        // [N, K]
    const float* __restrict__ w_scale,  // [N]
    u16* __restrict__ y_bf16,           // [3, N]
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 row = blockIdx.x * 8u + wid;
    const u32 K4 = K >> 3;
    const u32 CHUNK4 = 384u;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const bool use_u32x4 = ((K & 15u) == 0u) && ((((u64)w_i8) & 15ULL) == 0ULL);
    const u32x4* w_row4 = (row < N) ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row * K) : nullptr;
    const u32x2* w_row2 = (row < N) ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row * K) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    for (u32 k0 = 0u; k0 < K4; k0 += CHUNK4) {
        const u32 clen = (k0 + CHUNK4 <= K4) ? CHUNK4 : (K4 - k0);
        const u32 total_x4 = 3u * clen;
        for (u32 idx = tid; idx < total_x4; idx += 256u) {
            const u32 b = idx / clen;
            const u32 c = idx - b * clen;
            sx4[idx] = x4[(u64)b * K4 + k0 + c];
        }
        __syncthreads();

        if (w_row2 != nullptr) {
            const u32x4* sx0 = sx4;
            const u32x4* sx1 = sx4 + clen;
            const u32x4* sx2 = sx4 + 2u * clen;
            if (use_u32x4 && ((clen & 1u) == 0u)) {
                const u32 clen16 = clen >> 1;
                const u32 k0_16 = k0 >> 1;
                if (lane < clen16) {
                    u32 j16 = lane;
                    u32x4 w_cur = w_row4[k0_16 + j16];
                    for (;;) {
                        const u32 j16_next = j16 + 32u;
                        const bool has_next = (j16_next < clen16);
                        u32x4 w_nxt;
                        if (has_next) w_nxt = w_row4[k0_16 + j16_next];

                        const u32 j2 = j16 << 1;
                        {
                            u32x2 wlo; wlo[0] = w_cur[0]; wlo[1] = w_cur[1];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wlo);
                            const u32x4 x0 = sx0[j2];
                            a0 = dot2_f32_bf16(wf[0], x0[0], a0); a0 = dot2_f32_bf16(wf[1], x0[1], a0);
                            a0 = dot2_f32_bf16(wf[2], x0[2], a0); a0 = dot2_f32_bf16(wf[3], x0[3], a0);
                            const u32x4 x1 = sx1[j2];
                            a1 = dot2_f32_bf16(wf[0], x1[0], a1); a1 = dot2_f32_bf16(wf[1], x1[1], a1);
                            a1 = dot2_f32_bf16(wf[2], x1[2], a1); a1 = dot2_f32_bf16(wf[3], x1[3], a1);
                            const u32x4 x2 = sx2[j2];
                            a2 = dot2_f32_bf16(wf[0], x2[0], a2); a2 = dot2_f32_bf16(wf[1], x2[1], a2);
                            a2 = dot2_f32_bf16(wf[2], x2[2], a2); a2 = dot2_f32_bf16(wf[3], x2[3], a2);
                        }
                        {
                            u32x2 whi; whi[0] = w_cur[2]; whi[1] = w_cur[3];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(whi);
                            const u32x4 x0 = sx0[j2 + 1u];
                            a0 = dot2_f32_bf16(wf[0], x0[0], a0); a0 = dot2_f32_bf16(wf[1], x0[1], a0);
                            a0 = dot2_f32_bf16(wf[2], x0[2], a0); a0 = dot2_f32_bf16(wf[3], x0[3], a0);
                            const u32x4 x1 = sx1[j2 + 1u];
                            a1 = dot2_f32_bf16(wf[0], x1[0], a1); a1 = dot2_f32_bf16(wf[1], x1[1], a1);
                            a1 = dot2_f32_bf16(wf[2], x1[2], a1); a1 = dot2_f32_bf16(wf[3], x1[3], a1);
                            const u32x4 x2 = sx2[j2 + 1u];
                            a2 = dot2_f32_bf16(wf[0], x2[0], a2); a2 = dot2_f32_bf16(wf[1], x2[1], a2);
                            a2 = dot2_f32_bf16(wf[2], x2[2], a2); a2 = dot2_f32_bf16(wf[3], x2[3], a2);
                        }

                        if (!has_next) break;
                        w_cur = w_nxt;
                        j16 = j16_next;
                    }
                }
            } else if (lane < clen) {
                u32 j = lane;
                u32x2 w_cur = w_row2[k0 + j];
                for (;;) {
                    const u32 j_next = j + 32u;
                    const bool has_next = (j_next < clen);
                    u32x2 w_nxt;
                    if (has_next) w_nxt = w_row2[k0 + j_next];

                    const u32x4 wf = unpack_i8x8_to_bf16x8(w_cur);
                    const u32x4 x0 = sx0[j];
                    a0 = dot2_f32_bf16(wf[0], x0[0], a0); a0 = dot2_f32_bf16(wf[1], x0[1], a0);
                    a0 = dot2_f32_bf16(wf[2], x0[2], a0); a0 = dot2_f32_bf16(wf[3], x0[3], a0);
                    const u32x4 x1 = sx1[j];
                    a1 = dot2_f32_bf16(wf[0], x1[0], a1); a1 = dot2_f32_bf16(wf[1], x1[1], a1);
                    a1 = dot2_f32_bf16(wf[2], x1[2], a1); a1 = dot2_f32_bf16(wf[3], x1[3], a1);
                    const u32x4 x2 = sx2[j];
                    a2 = dot2_f32_bf16(wf[0], x2[0], a2); a2 = dot2_f32_bf16(wf[1], x2[1], a2);
                    a2 = dot2_f32_bf16(wf[2], x2[2], a2); a2 = dot2_f32_bf16(wf[3], x2[3], a2);

                    if (!has_next) break;
                    w_cur = w_nxt;
                    j = j_next;
                }
            }
        }
        if (k0 + CHUNK4 < K4) __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor(a0, off, 32);
            a1 += __shfl_xor(a1, off, 32);
            a2 += __shfl_xor(a2, off, 32);
        }
        if (lane == 0u) {
            const float sc = w_scale[row];
            y_bf16[(u64)0u * N + row] = f32_to_bf16(a0 * sc);
            y_bf16[(u64)1u * N + row] = f32_to_bf16(a1 * sc);
            y_bf16[(u64)2u * N + row] = f32_to_bf16(a2 * sc);
        }
    }
}

// W8A16 Persistent 384-WG Pruned M=3 Fused Gate+Up+SwiGLU (128-bit u32x4 loads + 1x LDS fill!)
extern "C" __global__ __launch_bounds__(256) void dspark_m3_gate_up_swiglu_i8(
    const u16* __restrict__ x_bf16,     // [3, K]
    const u8* __restrict__ wgate_i8,    // [I, K]
    const u8* __restrict__ wup_i8,      // [I, K]
    const float* __restrict__ sg_f32,   // [I]
    const float* __restrict__ su_f32,   // [I]
    u16* __restrict__ act_bf16,         // [3, I]
    u32 I,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 K4 = K >> 3;
    const u32 K16 = K >> 4;

    const u32x4* x4 = reinterpret_cast<const u32x4*>(x_bf16);
    const u32 total_x4 = 3u * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = x4[idx];
    }
    __syncthreads();

    const u32x4* sx0 = sx4;
    const u32x4* sx1 = sx4 + K4;
    const u32x4* sx2 = sx4 + 2u * K4;
    const u32 K16_full = K16 & ~31u;
    const u32 k_tail0 = K16_full << 1;
    const bool use_u32x4 = ((K & 15u) == 0u) && ((((u64)wgate_i8 | (u64)wup_i8) & 15ULL) == 0ULL);
    const bool use_zero_bubble = use_u32x4 && (K16_full > 0u) && ((K4 - k_tail0) == 32u);
    const u32 stride_rows = gridDim.x * 8u;

    if (use_zero_bubble) {
        u32 row = blockIdx.x * 8u + wid;
        if (row < I) {
            const u32x4* wg_row4 = reinterpret_cast<const u32x4*>(wgate_i8 + (u64)row * K);
            const u32x4* wu_row4 = reinterpret_cast<const u32x4*>(wup_i8 + (u64)row * K);
            u32x4 wg_cur = wg_row4[lane];
            u32x4 wu_cur = wu_row4[lane];

            for (;;) {
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

                const u32x2* wg_row2 = reinterpret_cast<const u32x2*>(wg_row4);
                const u32x2* wu_row2 = reinterpret_cast<const u32x2*>(wu_row4);
                u32x2 wg_t, wu_t;

                u32 k16 = lane;
                for (;;) {
                    const u32 k16_next = k16 + 32u;
                    const bool has_next = (k16_next < K16_full);
                    u32x4 wg_nxt, wu_nxt;
                    if (has_next) {
                        wg_nxt = wg_row4[k16_next];
                        wu_nxt = wu_row4[k16_next];
                    } else {
                        wg_t = wg_row2[k_tail0 + lane];
                        wu_t = wu_row2[k_tail0 + lane];
                    }
                    const u32 k2 = k16 << 1;
                    {
                        u32x2 wgl; wgl[0] = wg_cur[0]; wgl[1] = wg_cur[1];
                        u32x2 wul; wul[0] = wu_cur[0]; wul[1] = wu_cur[1];
                        const u32x4 wgf = unpack_i8x8_to_bf16x8(wgl);
                        const u32x4 wuf = unpack_i8x8_to_bf16x8(wul);
                        const u32x4 x0 = sx0[k2];
                        ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                        ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                        ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                        ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                        const u32x4 x1 = sx1[k2];
                        ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                        ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                        ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                        ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                        const u32x4 x2 = sx2[k2];
                        ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                        ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                        ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                        ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                    }
                    {
                        u32x2 wgh; wgh[0] = wg_cur[2]; wgh[1] = wg_cur[3];
                        u32x2 wuh; wuh[0] = wu_cur[2]; wuh[1] = wu_cur[3];
                        const u32x4 wgf = unpack_i8x8_to_bf16x8(wgh);
                        const u32x4 wuf = unpack_i8x8_to_bf16x8(wuh);
                        const u32x4 x0 = sx0[k2 + 1u];
                        ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                        ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                        ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                        ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                        const u32x4 x1 = sx1[k2 + 1u];
                        ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                        ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                        ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                        ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                        const u32x4 x2 = sx2[k2 + 1u];
                        ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                        ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                        ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                        ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                    }
                    if (!has_next) break;
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                    k16 = k16_next;
                }

                // Cross-row software prefetch overlaps next row's initial load with tail + reduction + SwiGLU!
                const u32 next_row = row + stride_rows;
                if (next_row < I) {
                    wg_row4 = reinterpret_cast<const u32x4*>(wgate_i8 + (u64)next_row * K);
                    wu_row4 = reinterpret_cast<const u32x4*>(wup_i8 + (u64)next_row * K);
                    wg_cur = wg_row4[lane];
                    wu_cur = wu_row4[lane];
                }

                {
                    const u32 kt = k_tail0 + lane;
                    const u32x4 wgf = unpack_i8x8_to_bf16x8(wg_t);
                    const u32x4 wuf = unpack_i8x8_to_bf16x8(wu_t);
                    const u32x4 x0 = sx0[kt];
                    ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                    ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                    ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                    ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                    const u32x4 x1 = sx1[kt];
                    ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                    ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                    ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                    ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                    const u32x4 x2 = sx2[kt];
                    ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                    ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                    ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                    ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                }

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ag0 += __shfl_xor(ag0, off, 32); au0 += __shfl_xor(au0, off, 32);
                    ag1 += __shfl_xor(ag1, off, 32); au1 += __shfl_xor(au1, off, 32);
                    ag2 += __shfl_xor(ag2, off, 32); au2 += __shfl_xor(au2, off, 32);
                }

                if (lane == 0u) {
                    const float sc_g = sg_f32[row];
                    const float sc_u = su_f32[row];
                    ag0 *= sc_g; au0 *= sc_u;
                    ag1 *= sc_g; au1 *= sc_u;
                    ag2 *= sc_g; au2 *= sc_u;
                    const float LOG2E = 1.4426950408889634f;
                    act_bf16[(u64)0u * I + row] = f32_to_bf16((ag0 / (1.0f + exp2f(-ag0 * LOG2E))) * au0);
                    act_bf16[(u64)1u * I + row] = f32_to_bf16((ag1 / (1.0f + exp2f(-ag1 * LOG2E))) * au1);
                    act_bf16[(u64)2u * I + row] = f32_to_bf16((ag2 / (1.0f + exp2f(-ag2 * LOG2E))) * au2);
                }

                if (next_row >= I) break;
                row = next_row;
            }
        }
        return;
    }

    for (u32 row = blockIdx.x * 8u + wid; row < I; row += stride_rows) {
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

        if (use_u32x4) {
            const u32x4* wg_row4 = reinterpret_cast<const u32x4*>(wgate_i8 + (u64)row * K);
            const u32x4* wu_row4 = reinterpret_cast<const u32x4*>(wup_i8 + (u64)row * K);
            if (lane < K16) {
                u32 k16 = lane;
                u32x4 wg_cur = wg_row4[k16];
                u32x4 wu_cur = wu_row4[k16];
                for (;;) {
                    const u32 k16_next = k16 + 32u;
                    const bool has_next = (k16_next < K16);
                    u32x4 wg_nxt, wu_nxt;
                    if (has_next) {
                        wg_nxt = wg_row4[k16_next];
                        wu_nxt = wu_row4[k16_next];
                    }
                    const u32 k2 = k16 << 1;
                    {
                        u32x2 wgl; wgl[0] = wg_cur[0]; wgl[1] = wg_cur[1];
                        u32x2 wul; wul[0] = wu_cur[0]; wul[1] = wu_cur[1];
                        const u32x4 wgf = unpack_i8x8_to_bf16x8(wgl);
                        const u32x4 wuf = unpack_i8x8_to_bf16x8(wul);
                        const u32x4 x0 = sx0[k2];
                        ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                        ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                        ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                        ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                        const u32x4 x1 = sx1[k2];
                        ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                        ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                        ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                        ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                        const u32x4 x2 = sx2[k2];
                        ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                        ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                        ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                        ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                    }
                    {
                        u32x2 wgh; wgh[0] = wg_cur[2]; wgh[1] = wg_cur[3];
                        u32x2 wuh; wuh[0] = wu_cur[2]; wuh[1] = wu_cur[3];
                        const u32x4 wgf = unpack_i8x8_to_bf16x8(wgh);
                        const u32x4 wuf = unpack_i8x8_to_bf16x8(wuh);
                        const u32x4 x0 = sx0[k2 + 1u];
                        ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                        ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                        ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                        ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                        const u32x4 x1 = sx1[k2 + 1u];
                        ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                        ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                        ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                        ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                        const u32x4 x2 = sx2[k2 + 1u];
                        ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                        ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                        ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                        ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                    }
                    if (!has_next) break;
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                    k16 = k16_next;
                }
            }
        } else {
            const u32x2* wg_row2 = reinterpret_cast<const u32x2*>(wgate_i8 + (u64)row * K);
            const u32x2* wu_row2 = reinterpret_cast<const u32x2*>(wup_i8 + (u64)row * K);
            if (lane < K4) {
                u32 k = lane;
                u32x2 wg_cur = wg_row2[k];
                u32x2 wu_cur = wu_row2[k];
                for (;;) {
                    const u32 k_next = k + 32u;
                    const bool has_next = (k_next < K4);
                    u32x2 wg_nxt, wu_nxt;
                    if (has_next) {
                        wg_nxt = wg_row2[k_next];
                        wu_nxt = wu_row2[k_next];
                    }
                    const u32x4 wgf = unpack_i8x8_to_bf16x8(wg_cur);
                    const u32x4 wuf = unpack_i8x8_to_bf16x8(wu_cur);
                    const u32x4 x0 = sx0[k];
                    ag0 = dot2_f32_bf16(wgf[0], x0[0], ag0); au0 = dot2_f32_bf16(wuf[0], x0[0], au0);
                    ag0 = dot2_f32_bf16(wgf[1], x0[1], ag0); au0 = dot2_f32_bf16(wuf[1], x0[1], au0);
                    ag0 = dot2_f32_bf16(wgf[2], x0[2], ag0); au0 = dot2_f32_bf16(wuf[2], x0[2], au0);
                    ag0 = dot2_f32_bf16(wgf[3], x0[3], ag0); au0 = dot2_f32_bf16(wuf[3], x0[3], au0);
                    const u32x4 x1 = sx1[k];
                    ag1 = dot2_f32_bf16(wgf[0], x1[0], ag1); au1 = dot2_f32_bf16(wuf[0], x1[0], au1);
                    ag1 = dot2_f32_bf16(wgf[1], x1[1], ag1); au1 = dot2_f32_bf16(wuf[1], x1[1], au1);
                    ag1 = dot2_f32_bf16(wgf[2], x1[2], ag1); au1 = dot2_f32_bf16(wuf[2], x1[2], au1);
                    ag1 = dot2_f32_bf16(wgf[3], x1[3], ag1); au1 = dot2_f32_bf16(wuf[3], x1[3], au1);
                    const u32x4 x2 = sx2[k];
                    ag2 = dot2_f32_bf16(wgf[0], x2[0], ag2); au2 = dot2_f32_bf16(wuf[0], x2[0], au2);
                    ag2 = dot2_f32_bf16(wgf[1], x2[1], ag2); au2 = dot2_f32_bf16(wuf[1], x2[1], au2);
                    ag2 = dot2_f32_bf16(wgf[2], x2[2], ag2); au2 = dot2_f32_bf16(wuf[2], x2[2], au2);
                    ag2 = dot2_f32_bf16(wgf[3], x2[3], ag2); au2 = dot2_f32_bf16(wuf[3], x2[3], au2);
                    if (!has_next) break;
                    wg_cur = wg_nxt;
                    wu_cur = wu_nxt;
                    k = k_next;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ag0 += __shfl_xor(ag0, off, 32); au0 += __shfl_xor(au0, off, 32);
            ag1 += __shfl_xor(ag1, off, 32); au1 += __shfl_xor(au1, off, 32);
            ag2 += __shfl_xor(ag2, off, 32); au2 += __shfl_xor(au2, off, 32);
        }

        if (lane == 0u) {
            const float sc_g = sg_f32[row];
            const float sc_u = su_f32[row];
            ag0 *= sc_g; au0 *= sc_u;
            ag1 *= sc_g; au1 *= sc_u;
            ag2 *= sc_g; au2 *= sc_u;
            const float LOG2E = 1.4426950408889634f;
            act_bf16[(u64)0u * I + row] = f32_to_bf16((ag0 / (1.0f + exp2f(-ag0 * LOG2E))) * au0);
            act_bf16[(u64)1u * I + row] = f32_to_bf16((ag1 / (1.0f + exp2f(-ag1 * LOG2E))) * au1);
            act_bf16[(u64)2u * I + row] = f32_to_bf16((ag2 / (1.0f + exp2f(-ag2 * LOG2E))) * au2);
        }
    }
}

// W8A16 Persistent 384-WG (4-WG/CU), 128-bit u32x4 M=3 LM Head with FUSED k=0 argmax + k=1,2 base-logit seeds!
// Eliminates 16.4x redundant 13.5 KiB LDS fills/barriers, final wave-tail starvation, and 6282->384 stage-2 reduction!
extern "C" __global__ __launch_bounds__(256) void dspark_m3_lm_head_fused_k0_i8(
    const u16* __restrict__ x0_bf16,    // [K] eff_h0 (k=0)
    const u16* __restrict__ x12_bf16,   // [2, K] draft_hidden[2..3] (k=1,2)
    const u8* __restrict__ w_i8,        // [N, K] lm_head_i8
    const float* __restrict__ w_scale,  // [N] lm_head_scale
    const u16* __restrict__ bias_bf16,  // [N] fold_b (applied to rows 1 & 2 ONLY)
    float* __restrict__ y12_f32,        // [2, N] base_logits for k=1,2
    float* __restrict__ blk_max_val,    // [3, gridDim.x] k=0,1,2 block maxes
    u32* __restrict__ blk_max_idx,      // [3, gridDim.x] k=0,1,2 block argmaxes
    u32 N,
    u32 K
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    __shared__ float sm_v[3][8];
    __shared__ u32 sm_i[3][8];

    u32x4* sx4 = reinterpret_cast<u32x4*>(smem_raw);
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 K4 = K >> 3;
    const u32 K16 = K >> 4;
    const u32 K16_full = K16 & ~31u;
    const bool use_u32x4 = ((K & 15u) == 0u) && ((((u64)w_i8) & 15ULL) == 0ULL) && (K16_full > 0u);

    const u32x4* x0_4 = reinterpret_cast<const u32x4*>(x0_bf16);
    const u32x4* x12_4 = reinterpret_cast<const u32x4*>(x12_bf16);
    const u32 total_x4 = 3u * K4;
    for (u32 idx = tid; idx < total_x4; idx += 256u) {
        sx4[idx] = (idx < K4) ? x0_4[idx] : x12_4[idx - K4];
    }
    __syncthreads();

    const u32x4* sx0 = sx4;
    const u32x4* sx1 = sx4 + K4;
    const u32x4* sx2 = sx4 + 2u * K4;

    const u32 total_warps = gridDim.x * 8u;
    const u32 g_warp = blockIdx.x * 8u + wid;
    const u32 stride4 = total_warps * 4u;
    const bool scale_aligned16 = ((((u64)w_scale) & 15ULL) == 0ULL);
    const bool y_aligned16 = ((N & 3u) == 0u) && ((((u64)y12_f32) & 15ULL) == 0ULL);

    float best_v0 = -1e30f; u32 best_i0 = 0u;
    float best_v1 = -1e30f; u32 best_i1 = 0u;
    float best_v2 = -1e30f; u32 best_i2 = 0u;

    const u32 k_tail0 = K16_full << 1;
    const bool use_zero_bubble = use_u32x4 && ((K4 - k_tail0) == 32u);

    if (use_zero_bubble) {
        u32 row0 = g_warp * 4u;
        if (row0 < N) {
            u32 row1 = row0 + 1u;
            u32 row2 = row0 + 2u;
            u32 row3 = row0 + 3u;
            bool has_r1 = (row1 < N);
            bool has_r2 = (row2 < N);
            bool has_r3 = (row3 < N);

            const u32x4* w0_4 = reinterpret_cast<const u32x4*>(w_i8 + (u64)row0 * K);
            const u32x4* w1_4 = has_r1 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row1 * K) : w0_4;
            const u32x4* w2_4 = has_r2 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row2 * K) : w0_4;
            const u32x4* w3_4 = has_r3 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row3 * K) : w0_4;

            u32x4 w0 = w0_4[lane];
            u32x4 w1 = w1_4[lane];
            u32x4 w2 = w2_4[lane];
            u32x4 w3 = w3_4[lane];

            for (;;) {
                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
                float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
                float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f;

                const u32x2* w0_2 = reinterpret_cast<const u32x2*>(w0_4);
                const u32x2* w1_2 = reinterpret_cast<const u32x2*>(w1_4);
                const u32x2* w2_2 = reinterpret_cast<const u32x2*>(w2_4);
                const u32x2* w3_2 = reinterpret_cast<const u32x2*>(w3_4);
                u32x2 t0, t1, t2, t3;

                u32 k16 = lane;
                for (;;) {
                    const u32 k16_next = k16 + 32u;
                    const bool has_next = (k16_next < K16_full);
                    u32x4 nw0, nw1, nw2, nw3;
                    if (has_next) {
                        nw0 = w0_4[k16_next];
                        nw1 = w1_4[k16_next];
                        nw2 = w2_4[k16_next];
                        nw3 = w3_4[k16_next];
                    } else {
                        // Prefetch 256-byte tail into registers while computing last full u32x4 chunk!
                        t0 = w0_2[k_tail0 + lane];
                        t1 = w1_2[k_tail0 + lane];
                        t2 = w2_2[k_tail0 + lane];
                        t3 = w3_2[k_tail0 + lane];
                    }

                    const u32 k2 = k16 << 1;
                    {
                        const u32x4 x0 = sx0[k2];
                        const u32x4 x1 = sx1[k2];
                        const u32x4 x2 = sx2[k2];
                        {
                            u32x2 wl; wl[0] = w0[0]; wl[1] = w0[1];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                            a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                            a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                            a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                            a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                        }
                        {
                            u32x2 wl; wl[0] = w1[0]; wl[1] = w1[1];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                            a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                            a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                            a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                            a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                        }
                        {
                            u32x2 wl; wl[0] = w2[0]; wl[1] = w2[1];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                            a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                            a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                            a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                            a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                        }
                        {
                            u32x2 wl; wl[0] = w3[0]; wl[1] = w3[1];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                            a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                            a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                            a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                            a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                        }
                    }
                    {
                        const u32x4 x0 = sx0[k2 + 1u];
                        const u32x4 x1 = sx1[k2 + 1u];
                        const u32x4 x2 = sx2[k2 + 1u];
                        {
                            u32x2 wh; wh[0] = w0[2]; wh[1] = w0[3];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                            a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                            a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                            a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                            a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                        }
                        {
                            u32x2 wh; wh[0] = w1[2]; wh[1] = w1[3];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                            a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                            a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                            a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                            a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                        }
                        {
                            u32x2 wh; wh[0] = w2[2]; wh[1] = w2[3];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                            a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                            a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                            a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                            a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                        }
                        {
                            u32x2 wh; wh[0] = w3[2]; wh[1] = w3[3];
                            const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                            a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                            a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                            a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                            a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                        }
                    }

                    if (!has_next) break;
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                    k16 = k16_next;
                }

                // Cross-tile software prefetch: overlap NEXT 4 rows' first u32x4 loads with tail + 12-way reduction + epilogue!
                const u32 next_row0 = row0 + stride4;
                const u32 nr1 = next_row0 + 1u;
                const u32 nr2 = next_row0 + 2u;
                const u32 nr3 = next_row0 + 3u;
                const bool nh1 = (nr1 < N);
                const bool nh2 = (nr2 < N);
                const bool nh3 = (nr3 < N);
                if (next_row0 < N) {
                    w0_4 = reinterpret_cast<const u32x4*>(w_i8 + (u64)next_row0 * K);
                    w1_4 = nh1 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)nr1 * K) : w0_4;
                    w2_4 = nh2 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)nr2 * K) : w0_4;
                    w3_4 = nh3 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)nr3 * K) : w0_4;
                    w0 = w0_4[lane];
                    w1 = w1_4[lane];
                    w2 = w2_4[lane];
                    w3 = w3_4[lane];
                }

                {
                    const u32 kt = k_tail0 + lane;
                    const u32x4 x0 = sx0[kt];
                    const u32x4 x1 = sx1[kt];
                    const u32x4 x2 = sx2[kt];
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(t0);
                        a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                        a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                        a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                        a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(t1);
                        a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                        a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                        a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                        a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(t2);
                        a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                        a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                        a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                        a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(t3);
                        a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                        a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                        a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                        a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                    }
                }

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    a00 += __shfl_xor(a00, off, 32); a10 += __shfl_xor(a10, off, 32);
                    a20 += __shfl_xor(a20, off, 32); a30 += __shfl_xor(a30, off, 32);
                    a01 += __shfl_xor(a01, off, 32); a11 += __shfl_xor(a11, off, 32);
                    a21 += __shfl_xor(a21, off, 32); a31 += __shfl_xor(a31, off, 32);
                    a02 += __shfl_xor(a02, off, 32); a12 += __shfl_xor(a12, off, 32);
                    a22 += __shfl_xor(a22, off, 32); a32 += __shfl_xor(a32, off, 32);
                }

                if (lane == 0u) {
                    float sc0, sc1, sc2, sc3;
                    if (has_r3 && scale_aligned16) {
                        const f32x4 sc4 = *reinterpret_cast<const f32x4*>(w_scale + row0);
                        sc0 = sc4[0]; sc1 = sc4[1]; sc2 = sc4[2]; sc3 = sc4[3];
                    } else {
                        sc0 = w_scale[row0];
                        sc1 = has_r1 ? w_scale[row1] : 0.0f;
                        sc2 = has_r2 ? w_scale[row2] : 0.0f;
                        sc3 = has_r3 ? w_scale[row3] : 0.0f;
                    }
                    a00 *= sc0; a01 *= sc0; a02 *= sc0;
                    a10 *= sc1; a11 *= sc1; a12 *= sc1;
                    a20 *= sc2; a21 *= sc2; a22 *= sc2;
                    a30 *= sc3; a31 *= sc3; a32 *= sc3;

                    if (a00 > best_v0) { best_v0 = a00; best_i0 = row0; }
                    if (has_r1 && a10 > best_v0) { best_v0 = a10; best_i0 = row1; }
                    if (has_r2 && a20 > best_v0) { best_v0 = a20; best_i0 = row2; }
                    if (has_r3 && a30 > best_v0) { best_v0 = a30; best_i0 = row3; }

                    const float b0 = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row0]) : 0.0f;
                    const float b1 = (bias_bf16 != nullptr && has_r1) ? bf16_to_f32(bias_bf16[row1]) : 0.0f;
                    const float b2 = (bias_bf16 != nullptr && has_r2) ? bf16_to_f32(bias_bf16[row2]) : 0.0f;
                    const float b3 = (bias_bf16 != nullptr && has_r3) ? bf16_to_f32(bias_bf16[row3]) : 0.0f;

                    const float y1_0 = a01 + b0, y2_0 = a02 + b0;
                    const float y1_1 = a11 + b1, y2_1 = a12 + b1;
                    const float y1_2 = a21 + b2, y2_2 = a22 + b2;
                    const float y1_3 = a31 + b3, y2_3 = a32 + b3;

                    if (y1_0 > best_v1) { best_v1 = y1_0; best_i1 = row0; }
                    if (y2_0 > best_v2) { best_v2 = y2_0; best_i2 = row0; }
                    if (has_r1) {
                        if (y1_1 > best_v1) { best_v1 = y1_1; best_i1 = row1; }
                        if (y2_1 > best_v2) { best_v2 = y2_1; best_i2 = row1; }
                    }
                    if (has_r2) {
                        if (y1_2 > best_v1) { best_v1 = y1_2; best_i1 = row2; }
                        if (y2_2 > best_v2) { best_v2 = y2_2; best_i2 = row2; }
                    }
                    if (has_r3) {
                        if (y1_3 > best_v1) { best_v1 = y1_3; best_i1 = row3; }
                        if (y2_3 > best_v2) { best_v2 = y2_3; best_i2 = row3; }
                    }

                    if (has_r3 && y_aligned16) {
                        f32x4 v1; v1[0] = y1_0; v1[1] = y1_1; v1[2] = y1_2; v1[3] = y1_3;
                        f32x4 v2; v2[0] = y2_0; v2[1] = y2_1; v2[2] = y2_2; v2[3] = y2_3;
                        *reinterpret_cast<f32x4*>(y12_f32 + (u64)0u * N + row0) = v1;
                        *reinterpret_cast<f32x4*>(y12_f32 + (u64)1u * N + row0) = v2;
                    } else {
                        y12_f32[(u64)0u * N + row0] = y1_0;
                        y12_f32[(u64)1u * N + row0] = y2_0;
                        if (has_r1) { y12_f32[(u64)0u * N + row1] = y1_1; y12_f32[(u64)1u * N + row1] = y2_1; }
                        if (has_r2) { y12_f32[(u64)0u * N + row2] = y1_2; y12_f32[(u64)1u * N + row2] = y2_2; }
                        if (has_r3) { y12_f32[(u64)0u * N + row3] = y1_3; y12_f32[(u64)1u * N + row3] = y2_3; }
                    }
                }

                if (next_row0 >= N) break;
                row0 = next_row0;
                row1 = nr1; row2 = nr2; row3 = nr3;
                has_r1 = nh1; has_r2 = nh2; has_r3 = nh3;
            }
        }
    } else for (u32 row0 = g_warp * 4u; row0 < N; row0 += stride4) {
        const u32 row1 = row0 + 1u;
        const u32 row2 = row0 + 2u;
        const u32 row3 = row0 + 3u;
        const bool has_r1 = (row1 < N);
        const bool has_r2 = (row2 < N);
        const bool has_r3 = (row3 < N);

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f;

        if (use_u32x4) {
            const u32x4* w0_4 = reinterpret_cast<const u32x4*>(w_i8 + (u64)row0 * K);
            const u32x4* w1_4 = has_r1 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row1 * K) : w0_4;
            const u32x4* w2_4 = has_r2 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row2 * K) : w0_4;
            const u32x4* w3_4 = has_r3 ? reinterpret_cast<const u32x4*>(w_i8 + (u64)row3 * K) : w0_4;

            u32 k16 = lane;
            u32x4 w0 = w0_4[k16];
            u32x4 w1 = w1_4[k16];
            u32x4 w2 = w2_4[k16];
            u32x4 w3 = w3_4[k16];
            for (;;) {
                const u32 k16_next = k16 + 32u;
                const bool has_next = (k16_next < K16_full);
                u32x4 nw0, nw1, nw2, nw3;
                if (has_next) {
                    nw0 = w0_4[k16_next];
                    nw1 = w1_4[k16_next];
                    nw2 = w2_4[k16_next];
                    nw3 = w3_4[k16_next];
                }

                const u32 k2 = k16 << 1;
                {
                    const u32x4 x0 = sx0[k2];
                    const u32x4 x1 = sx1[k2];
                    const u32x4 x2 = sx2[k2];
                    {
                        u32x2 wl; wl[0] = w0[0]; wl[1] = w0[1];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                        a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                        a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                        a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                        a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                    }
                    {
                        u32x2 wl; wl[0] = w1[0]; wl[1] = w1[1];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                        a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                        a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                        a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                        a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                    }
                    {
                        u32x2 wl; wl[0] = w2[0]; wl[1] = w2[1];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                        a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                        a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                        a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                        a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                    }
                    {
                        u32x2 wl; wl[0] = w3[0]; wl[1] = w3[1];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wl);
                        a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                        a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                        a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                        a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                    }
                }
                {
                    const u32x4 x0 = sx0[k2 + 1u];
                    const u32x4 x1 = sx1[k2 + 1u];
                    const u32x4 x2 = sx2[k2 + 1u];
                    {
                        u32x2 wh; wh[0] = w0[2]; wh[1] = w0[3];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                        a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                        a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                        a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                        a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                    }
                    {
                        u32x2 wh; wh[0] = w1[2]; wh[1] = w1[3];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                        a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                        a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                        a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                        a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                    }
                    {
                        u32x2 wh; wh[0] = w2[2]; wh[1] = w2[3];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                        a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                        a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                        a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                        a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                    }
                    {
                        u32x2 wh; wh[0] = w3[2]; wh[1] = w3[3];
                        const u32x4 wf = unpack_i8x8_to_bf16x8(wh);
                        a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                        a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                        a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                        a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                    }
                }

                if (!has_next) break;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                k16 = k16_next;
            }

            // Exact tail sweep (for K=2304: 256 remaining bytes = 1 full 32-lane u32x2 sweep, zero divergence!)
            const u32x2* w0_2 = reinterpret_cast<const u32x2*>(w_i8 + (u64)row0 * K);
            const u32x2* w1_2 = has_r1 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row1 * K) : w0_2;
            const u32x2* w2_2 = has_r2 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row2 * K) : w0_2;
            const u32x2* w3_2 = has_r3 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row3 * K) : w0_2;
            for (u32 k = (K16_full << 1) + lane; k < K4; k += 32u) {
                const u32x2 t0 = w0_2[k];
                const u32x2 t1 = w1_2[k];
                const u32x2 t2 = w2_2[k];
                const u32x2 t3 = w3_2[k];
                const u32x4 x0 = sx0[k];
                const u32x4 x1 = sx1[k];
                const u32x4 x2 = sx2[k];
                {
                    const u32x4 wf = unpack_i8x8_to_bf16x8(t0);
                    a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                    a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                    a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                    a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                }
                {
                    const u32x4 wf = unpack_i8x8_to_bf16x8(t1);
                    a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                    a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                    a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                    a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                }
                {
                    const u32x4 wf = unpack_i8x8_to_bf16x8(t2);
                    a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                    a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                    a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                    a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                }
                {
                    const u32x4 wf = unpack_i8x8_to_bf16x8(t3);
                    a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                    a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                    a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                    a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                }
            }
        } else {
            const u32x2* w0_ptr = reinterpret_cast<const u32x2*>(w_i8 + (u64)row0 * K);
            const u32x2* w1_ptr = has_r1 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row1 * K) : w0_ptr;
            const u32x2* w2_ptr = has_r2 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row2 * K) : w0_ptr;
            const u32x2* w3_ptr = has_r3 ? reinterpret_cast<const u32x2*>(w_i8 + (u64)row3 * K) : w0_ptr;
            if (lane < K4) {
                u32 k = lane;
                u32x2 w0 = w0_ptr[k];
                u32x2 w1 = w1_ptr[k];
                u32x2 w2 = w2_ptr[k];
                u32x2 w3 = w3_ptr[k];
                for (;;) {
                    const u32 k_next = k + 32u;
                    const bool has_next = (k_next < K4);
                    u32x2 nw0, nw1, nw2, nw3;
                    if (has_next) {
                        nw0 = w0_ptr[k_next]; nw1 = w1_ptr[k_next];
                        nw2 = w2_ptr[k_next]; nw3 = w3_ptr[k_next];
                    }
                    const u32x4 x0 = sx0[k]; const u32x4 x1 = sx1[k]; const u32x4 x2 = sx2[k];
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(w0);
                        a00 = dot2_f32_bf16(wf[0], x0[0], a00); a01 = dot2_f32_bf16(wf[0], x1[0], a01); a02 = dot2_f32_bf16(wf[0], x2[0], a02);
                        a00 = dot2_f32_bf16(wf[1], x0[1], a00); a01 = dot2_f32_bf16(wf[1], x1[1], a01); a02 = dot2_f32_bf16(wf[1], x2[1], a02);
                        a00 = dot2_f32_bf16(wf[2], x0[2], a00); a01 = dot2_f32_bf16(wf[2], x1[2], a01); a02 = dot2_f32_bf16(wf[2], x2[2], a02);
                        a00 = dot2_f32_bf16(wf[3], x0[3], a00); a01 = dot2_f32_bf16(wf[3], x1[3], a01); a02 = dot2_f32_bf16(wf[3], x2[3], a02);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(w1);
                        a10 = dot2_f32_bf16(wf[0], x0[0], a10); a11 = dot2_f32_bf16(wf[0], x1[0], a11); a12 = dot2_f32_bf16(wf[0], x2[0], a12);
                        a10 = dot2_f32_bf16(wf[1], x0[1], a10); a11 = dot2_f32_bf16(wf[1], x1[1], a11); a12 = dot2_f32_bf16(wf[1], x2[1], a12);
                        a10 = dot2_f32_bf16(wf[2], x0[2], a10); a11 = dot2_f32_bf16(wf[2], x1[2], a11); a12 = dot2_f32_bf16(wf[2], x2[2], a12);
                        a10 = dot2_f32_bf16(wf[3], x0[3], a10); a11 = dot2_f32_bf16(wf[3], x1[3], a11); a12 = dot2_f32_bf16(wf[3], x2[3], a12);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(w2);
                        a20 = dot2_f32_bf16(wf[0], x0[0], a20); a21 = dot2_f32_bf16(wf[0], x1[0], a21); a22 = dot2_f32_bf16(wf[0], x2[0], a22);
                        a20 = dot2_f32_bf16(wf[1], x0[1], a20); a21 = dot2_f32_bf16(wf[1], x1[1], a21); a22 = dot2_f32_bf16(wf[1], x2[1], a22);
                        a20 = dot2_f32_bf16(wf[2], x0[2], a20); a21 = dot2_f32_bf16(wf[2], x1[2], a21); a22 = dot2_f32_bf16(wf[2], x2[2], a22);
                        a20 = dot2_f32_bf16(wf[3], x0[3], a20); a21 = dot2_f32_bf16(wf[3], x1[3], a21); a22 = dot2_f32_bf16(wf[3], x2[3], a22);
                    }
                    {
                        const u32x4 wf = unpack_i8x8_to_bf16x8(w3);
                        a30 = dot2_f32_bf16(wf[0], x0[0], a30); a31 = dot2_f32_bf16(wf[0], x1[0], a31); a32 = dot2_f32_bf16(wf[0], x2[0], a32);
                        a30 = dot2_f32_bf16(wf[1], x0[1], a30); a31 = dot2_f32_bf16(wf[1], x1[1], a31); a32 = dot2_f32_bf16(wf[1], x2[1], a32);
                        a30 = dot2_f32_bf16(wf[2], x0[2], a30); a31 = dot2_f32_bf16(wf[2], x1[2], a31); a32 = dot2_f32_bf16(wf[2], x2[2], a32);
                        a30 = dot2_f32_bf16(wf[3], x0[3], a30); a31 = dot2_f32_bf16(wf[3], x1[3], a31); a32 = dot2_f32_bf16(wf[3], x2[3], a32);
                    }
                    if (!has_next) break;
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                    k = k_next;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a00 += __shfl_xor(a00, off, 32); a10 += __shfl_xor(a10, off, 32);
            a20 += __shfl_xor(a20, off, 32); a30 += __shfl_xor(a30, off, 32);
            a01 += __shfl_xor(a01, off, 32); a11 += __shfl_xor(a11, off, 32);
            a21 += __shfl_xor(a21, off, 32); a31 += __shfl_xor(a31, off, 32);
            a02 += __shfl_xor(a02, off, 32); a12 += __shfl_xor(a12, off, 32);
            a22 += __shfl_xor(a22, off, 32); a32 += __shfl_xor(a32, off, 32);
        }

        if (lane == 0u) {
            float sc0, sc1, sc2, sc3;
            if (has_r3 && scale_aligned16) {
                const f32x4 sc4 = *reinterpret_cast<const f32x4*>(w_scale + row0);
                sc0 = sc4[0]; sc1 = sc4[1]; sc2 = sc4[2]; sc3 = sc4[3];
            } else {
                sc0 = w_scale[row0];
                sc1 = has_r1 ? w_scale[row1] : 0.0f;
                sc2 = has_r2 ? w_scale[row2] : 0.0f;
                sc3 = has_r3 ? w_scale[row3] : 0.0f;
            }
            a00 *= sc0; a01 *= sc0; a02 *= sc0;
            a10 *= sc1; a11 *= sc1; a12 *= sc1;
            a20 *= sc2; a21 *= sc2; a22 *= sc2;
            a30 *= sc3; a31 *= sc3; a32 *= sc3;

            if (a00 > best_v0) { best_v0 = a00; best_i0 = row0; }
            if (has_r1 && a10 > best_v0) { best_v0 = a10; best_i0 = row1; }
            if (has_r2 && a20 > best_v0) { best_v0 = a20; best_i0 = row2; }
            if (has_r3 && a30 > best_v0) { best_v0 = a30; best_i0 = row3; }

            const float b0 = (bias_bf16 != nullptr) ? bf16_to_f32(bias_bf16[row0]) : 0.0f;
            const float b1 = (bias_bf16 != nullptr && has_r1) ? bf16_to_f32(bias_bf16[row1]) : 0.0f;
            const float b2 = (bias_bf16 != nullptr && has_r2) ? bf16_to_f32(bias_bf16[row2]) : 0.0f;
            const float b3 = (bias_bf16 != nullptr && has_r3) ? bf16_to_f32(bias_bf16[row3]) : 0.0f;

            const float y1_0 = a01 + b0, y2_0 = a02 + b0;
            const float y1_1 = a11 + b1, y2_1 = a12 + b1;
            const float y1_2 = a21 + b2, y2_2 = a22 + b2;
            const float y1_3 = a31 + b3, y2_3 = a32 + b3;

            if (y1_0 > best_v1) { best_v1 = y1_0; best_i1 = row0; }
            if (y2_0 > best_v2) { best_v2 = y2_0; best_i2 = row0; }
            if (has_r1) {
                if (y1_1 > best_v1) { best_v1 = y1_1; best_i1 = row1; }
                if (y2_1 > best_v2) { best_v2 = y2_1; best_i2 = row1; }
            }
            if (has_r2) {
                if (y1_2 > best_v1) { best_v1 = y1_2; best_i1 = row2; }
                if (y2_2 > best_v2) { best_v2 = y2_2; best_i2 = row2; }
            }
            if (has_r3) {
                if (y1_3 > best_v1) { best_v1 = y1_3; best_i1 = row3; }
                if (y2_3 > best_v2) { best_v2 = y2_3; best_i2 = row3; }
            }

            if (has_r3 && y_aligned16) {
                f32x4 v1; v1[0] = y1_0; v1[1] = y1_1; v1[2] = y1_2; v1[3] = y1_3;
                f32x4 v2; v2[0] = y2_0; v2[1] = y2_1; v2[2] = y2_2; v2[3] = y2_3;
                *reinterpret_cast<f32x4*>(y12_f32 + (u64)0u * N + row0) = v1;
                *reinterpret_cast<f32x4*>(y12_f32 + (u64)1u * N + row0) = v2;
            } else {
                y12_f32[(u64)0u * N + row0] = y1_0;
                y12_f32[(u64)1u * N + row0] = y2_0;
                if (has_r1) { y12_f32[(u64)0u * N + row1] = y1_1; y12_f32[(u64)1u * N + row1] = y2_1; }
                if (has_r2) { y12_f32[(u64)0u * N + row2] = y1_2; y12_f32[(u64)1u * N + row2] = y2_2; }
                if (has_r3) { y12_f32[(u64)0u * N + row3] = y1_3; y12_f32[(u64)1u * N + row3] = y2_3; }
            }
        }
    }

    if (lane == 0u) {
        sm_v[0][wid] = best_v0; sm_i[0][wid] = best_i0;
        sm_v[1][wid] = best_v1; sm_i[1][wid] = best_i1;
        sm_v[2][wid] = best_v2; sm_i[2][wid] = best_i2;
    }
    __syncthreads();

    if (tid < 3u) {
        float bv = sm_v[tid][0];
        u32 bi = sm_i[tid][0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; ++w) {
            if (sm_v[tid][w] > bv) {
                bv = sm_v[tid][w];
                bi = sm_i[tid][w];
            }
        }
        blk_max_val[(u64)tid * gridDim.x + blockIdx.x] = bv;
        blk_max_idx[(u64)tid * gridDim.x + blockIdx.x] = bi;
    }
}

// W8A16 Markov RNN Projection GEMV (`[3*R, 2*R+2*D]`)
extern "C" __global__ __launch_bounds__(256) void dspark_rnn_proj_gemv_i8(
    const u16* __restrict__ state_bf16,     // [R] nullable
    const u32* __restrict__ prev_tok_ptr,   // [1] GPU token ID
    const u16* __restrict__ markov_w1,      // [V, R]
    const u16* __restrict__ hidden_k,       // [D]
    const u16* __restrict__ f_rnn,          // [D]
    const u8* __restrict__ rnn_proj_w_i8,   // [3*R, 2*R + 2*D]
    const float* __restrict__ rnn_proj_sc,  // [3*R]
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
    const u8* w = rnn_proj_w_i8 + (u64)row * width;

    const u32 R4 = R >> 3;
    const u32 D4 = D >> 3;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const u32x2* w0 = reinterpret_cast<const u32x2*>(w);
    if (state_bf16 != nullptr) {
        const u32x4* st4 = reinterpret_cast<const u32x4*>(state_bf16);
        for (u32 i = lane; i < R4; i += 32u) {
            const u32x4 wv = unpack_i8x8_to_bf16x8(w0[i]);
            const u32x4 xv = st4[i];
            acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
            acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
            acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
            acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
        }
    }
    const u32x2* w1 = reinterpret_cast<const u32x2*>(w + R);
    const u32x4* emb4 = reinterpret_cast<const u32x4*>(emb);
    for (u32 i = lane; i < R4; i += 32u) {
        const u32x4 wv = unpack_i8x8_to_bf16x8(w1[i]);
        const u32x4 xv = emb4[i];
        acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
        acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
        acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
        acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
    }
    const u32x2* w2 = reinterpret_cast<const u32x2*>(w + 2u * R);
    const u32x4* hk4 = reinterpret_cast<const u32x4*>(hidden_k);
    u32 i2 = lane;
    for (; i2 + 32u < D4; i2 += 64u) {
        const u32x2 raw_a = w2[i2];
        const u32x4 xva = hk4[i2];
        const u32x2 raw_b = w2[i2 + 32u];
        const u32x4 xvb = hk4[i2 + 32u];
        const u32x4 wva = unpack_i8x8_to_bf16x8(raw_a);
        const u32x4 wvb = unpack_i8x8_to_bf16x8(raw_b);
        acc0 = dot2_f32_bf16(wva[0], xva[0], acc0);
        acc1 = dot2_f32_bf16(wva[1], xva[1], acc1);
        acc0 = dot2_f32_bf16(wva[2], xva[2], acc0);
        acc1 = dot2_f32_bf16(wva[3], xva[3], acc1);
        acc0 = dot2_f32_bf16(wvb[0], xvb[0], acc0);
        acc1 = dot2_f32_bf16(wvb[1], xvb[1], acc1);
        acc0 = dot2_f32_bf16(wvb[2], xvb[2], acc0);
        acc1 = dot2_f32_bf16(wvb[3], xvb[3], acc1);
    }
    if (i2 < D4) {
        const u32x4 wv = unpack_i8x8_to_bf16x8(w2[i2]);
        const u32x4 xv = hk4[i2];
        acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
        acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
        acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
        acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
    }
    const u32x2* w3 = reinterpret_cast<const u32x2*>(w + 2u * R + D);
    const u32x4* fr4 = reinterpret_cast<const u32x4*>(f_rnn);
    u32 i3 = lane;
    for (; i3 + 32u < D4; i3 += 64u) {
        const u32x2 raw_a = w3[i3];
        const u32x4 xva = fr4[i3];
        const u32x2 raw_b = w3[i3 + 32u];
        const u32x4 xvb = fr4[i3 + 32u];
        const u32x4 wva = unpack_i8x8_to_bf16x8(raw_a);
        const u32x4 wvb = unpack_i8x8_to_bf16x8(raw_b);
        acc0 = dot2_f32_bf16(wva[0], xva[0], acc0);
        acc1 = dot2_f32_bf16(wva[1], xva[1], acc1);
        acc0 = dot2_f32_bf16(wva[2], xva[2], acc0);
        acc1 = dot2_f32_bf16(wva[3], xva[3], acc1);
        acc0 = dot2_f32_bf16(wvb[0], xvb[0], acc0);
        acc1 = dot2_f32_bf16(wvb[1], xvb[1], acc1);
        acc0 = dot2_f32_bf16(wvb[2], xvb[2], acc0);
        acc1 = dot2_f32_bf16(wvb[3], xvb[3], acc1);
    }
    if (i3 < D4) {
        const u32x4 wv = unpack_i8x8_to_bf16x8(w3[i3]);
        const u32x4 xv = fr4[i3];
        acc0 = dot2_f32_bf16(wv[0], xv[0], acc0);
        acc1 = dot2_f32_bf16(wv[1], xv[1], acc1);
        acc0 = dot2_f32_bf16(wv[2], xv[2], acc0);
        acc1 = dot2_f32_bf16(wv[3], xv[3], acc1);
    }

    const float acc = warp_reduce_sum(acc0 + acc1);
    if (lane == 0u) {
        proj_out[row] = acc * rnn_proj_sc[row] + bf16_to_f32(rnn_proj_b[row]);
    }
}

// W8A16 Folded Markov Argmax Stage 1 with Exact Cauchy-Schwarz Row Pruning!
// Skips reading 256-byte rows of fold_w_i8 whenever base_logits[v] + ||fold_w[v]||_2 * ||latent||_2 <= best_v
// (100% mathematically exact argmax, cuts 51.5 MB -> ~3-6 MB per Markov step!).
extern "C" __global__ __launch_bounds__(256) void dspark_folded_argmax_stage1_i8(
    const float* __restrict__ base_logits,   // [V] FP32
    const u8* __restrict__ fold_w_i8,        // [V, R] INT8
    const float* __restrict__ fold_scale,    // [V] FP32
    const float* __restrict__ fold_norm,     // [V] FP32 exact row L2 norm (nullable)
    const float* __restrict__ prune_meta,    // [3] {seed_z, uint_as_float(v_seed), lat_norm_safe} (nullable)
    const u16* __restrict__ fold_b,          // [V] BF16 nullable
    const u16* __restrict__ latent_bf16,     // [R] BF16
    float* __restrict__ block_max_val,       // [gridDim.x]
    u32* __restrict__ block_max_idx,         // [gridDim.x]
    u32 V,
    u32 R
) {
    __shared__ float s_val[8];
    __shared__ u32 s_idx[8];

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 total_warps = gridDim.x * 8u;

    float best_v = -1e30f;
    u32 best_i = 0u;

    if (R == 256u && fold_norm != nullptr && prune_meta != nullptr) {
        const u32x4 lat = reinterpret_cast<const u32x4*>(latent_bf16)[lane];
        const float l0 = bf16_lo_to_f32(lat[0]);
        const float l1 = bf16_hi_to_f32(lat[0]);
        const float l2 = bf16_lo_to_f32(lat[1]);
        const float l3 = bf16_hi_to_f32(lat[1]);
        const float l4 = bf16_lo_to_f32(lat[2]);
        const float l5 = bf16_hi_to_f32(lat[2]);
        const float l6 = bf16_lo_to_f32(lat[3]);
        const float l7 = bf16_hi_to_f32(lat[3]);

        best_v = prune_meta[0];
        best_i = __float_as_uint(prune_meta[1]);
        const float lat_norm = prune_meta[2];

        const u32x2* fold_w2 = reinterpret_cast<const u32x2*>(fold_w_i8);
        const bool has_bias = (fold_b != nullptr);
        // Interleave warp assignment across WGs so low-ID common BPE tokens spread evenly across all 96 CUs!
        const u32 g_warp = wid * gridDim.x + blockIdx.x;
        const u32 stride32 = total_warps * 32u;

        for (u32 v0 = g_warp * 32u; v0 < V; v0 += stride32) {
            const u32 v = v0 + lane;
            float my_base = -1e30f;
            bool cand = false;
            if (v < V) {
                my_base = base_logits[v] + (has_bias ? bf16_to_f32(fold_b[v]) : 0.0f);
                const float ub = fmaf(fold_norm[v], lat_norm, my_base) + 1e-3f;
                cand = (ub > best_v);
            }
            u32 mask = (u32)__ballot((int)cand);
            if (mask != 0u) {
                u32 bit = (u32)__builtin_ctz(mask);
                mask &= (mask - 1u);
                u32 vc = v0 + bit;
                u32x2 w_cur = fold_w2[(u64)vc * 32u + lane];
                for (;;) {
                    u32 next_bit = 0u;
                    u32 next_vc = 0u;
                    u32x2 w_nxt;
                    const bool has_nxt = (mask != 0u);
                    if (has_nxt) {
                        next_bit = (u32)__builtin_ctz(mask);
                        mask &= (mask - 1u);
                        next_vc = v0 + next_bit;
                        w_nxt = fold_w2[(u64)next_vc * 32u + lane];
                    }
                    const float dot = warp_reduce_sum(dot_i8x8_f32(w_cur, l0, l1, l2, l3, l4, l5, l6, l7));
                    const float bz = __shfl(my_base, (int)bit, 32);
                    const float z = fmaf(dot, fold_scale[vc], bz);
                    if (z > best_v) {
                        best_v = z;
                        best_i = vc;
                    }
                    if (!has_nxt) break;
                    bit = next_bit;
                    vc = next_vc;
                    w_cur = w_nxt;
                }
            }
        }
    } else if (R == 256u) {
        const u32 g_warp = blockIdx.x * 8u + wid;
        const u32x4 lat = reinterpret_cast<const u32x4*>(latent_bf16)[lane];
        const float l0 = bf16_lo_to_f32(lat[0]);
        const float l1 = bf16_hi_to_f32(lat[0]);
        const float l2 = bf16_lo_to_f32(lat[1]);
        const float l3 = bf16_hi_to_f32(lat[1]);
        const float l4 = bf16_lo_to_f32(lat[2]);
        const float l5 = bf16_hi_to_f32(lat[2]);
        const float l6 = bf16_lo_to_f32(lat[3]);
        const float l7 = bf16_hi_to_f32(lat[3]);

        const u32x2* fold_w2 = reinterpret_cast<const u32x2*>(fold_w_i8);
        const bool aligned16 = ((((u64)base_logits) & 15ULL) == 0ULL);
        const bool sc_aligned16 = ((((u64)fold_scale) & 15ULL) == 0ULL);
        const bool has_bias = (fold_b != nullptr);
        const u32 V4 = V & ~3u;
        const u32 stride4 = total_warps * 4u;

        u32 v0 = g_warp * 4u;
        if (v0 < V4) {
            u32x2 w0 = fold_w2[(u64)(v0 + 0u) * 32u + lane];
            u32x2 w1 = fold_w2[(u64)(v0 + 1u) * 32u + lane];
            u32x2 w2 = fold_w2[(u64)(v0 + 2u) * 32u + lane];
            u32x2 w3 = fold_w2[(u64)(v0 + 3u) * 32u + lane];
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            float sc0 = 1.0f, sc1 = 1.0f, sc2 = 1.0f, sc3 = 1.0f;
            if (lane == 0u) {
                if (aligned16) {
                    const f32x4 bv4 = *reinterpret_cast<const f32x4*>(base_logits + v0);
                    b0 = bv4[0]; b1 = bv4[1]; b2 = bv4[2]; b3 = bv4[3];
                } else {
                    b0 = base_logits[v0 + 0u]; b1 = base_logits[v0 + 1u];
                    b2 = base_logits[v0 + 2u]; b3 = base_logits[v0 + 3u];
                }
                if (sc_aligned16) {
                    const f32x4 sc4 = *reinterpret_cast<const f32x4*>(fold_scale + v0);
                    sc0 = sc4[0]; sc1 = sc4[1]; sc2 = sc4[2]; sc3 = sc4[3];
                } else {
                    sc0 = fold_scale[v0 + 0u]; sc1 = fold_scale[v0 + 1u];
                    sc2 = fold_scale[v0 + 2u]; sc3 = fold_scale[v0 + 3u];
                }
                if (has_bias) {
                    b0 += bf16_to_f32(fold_b[v0 + 0u]); b1 += bf16_to_f32(fold_b[v0 + 1u]);
                    b2 += bf16_to_f32(fold_b[v0 + 2u]); b3 += bf16_to_f32(fold_b[v0 + 3u]);
                }
            }

            for (;;) {
                const u32 v_next = v0 + stride4;
                const bool has_next = (v_next < V4);
                u32x2 nw0, nw1, nw2, nw3;
                float nb0 = 0.0f, nb1 = 0.0f, nb2 = 0.0f, nb3 = 0.0f;
                float nsc0 = 1.0f, nsc1 = 1.0f, nsc2 = 1.0f, nsc3 = 1.0f;
                if (has_next) {
                    nw0 = fold_w2[(u64)(v_next + 0u) * 32u + lane];
                    nw1 = fold_w2[(u64)(v_next + 1u) * 32u + lane];
                    nw2 = fold_w2[(u64)(v_next + 2u) * 32u + lane];
                    nw3 = fold_w2[(u64)(v_next + 3u) * 32u + lane];
                    if (lane == 0u) {
                        if (aligned16) {
                            const f32x4 bv4 = *reinterpret_cast<const f32x4*>(base_logits + v_next);
                            nb0 = bv4[0]; nb1 = bv4[1]; nb2 = bv4[2]; nb3 = bv4[3];
                        } else {
                            nb0 = base_logits[v_next + 0u]; nb1 = base_logits[v_next + 1u];
                            nb2 = base_logits[v_next + 2u]; nb3 = base_logits[v_next + 3u];
                        }
                        if (sc_aligned16) {
                            const f32x4 sc4 = *reinterpret_cast<const f32x4*>(fold_scale + v_next);
                            nsc0 = sc4[0]; nsc1 = sc4[1]; nsc2 = sc4[2]; nsc3 = sc4[3];
                        } else {
                            nsc0 = fold_scale[v_next + 0u]; nsc1 = fold_scale[v_next + 1u];
                            nsc2 = fold_scale[v_next + 2u]; nsc3 = fold_scale[v_next + 3u];
                        }
                        if (has_bias) {
                            nb0 += bf16_to_f32(fold_b[v_next + 0u]); nb1 += bf16_to_f32(fold_b[v_next + 1u]);
                            nb2 += bf16_to_f32(fold_b[v_next + 2u]); nb3 += bf16_to_f32(fold_b[v_next + 3u]);
                        }
                    }
                }

                float s0 = dot_i8x8_f32(w0, l0, l1, l2, l3, l4, l5, l6, l7);
                float s1 = dot_i8x8_f32(w1, l0, l1, l2, l3, l4, l5, l6, l7);
                float s2 = dot_i8x8_f32(w2, l0, l1, l2, l3, l4, l5, l6, l7);
                float s3 = dot_i8x8_f32(w3, l0, l1, l2, l3, l4, l5, l6, l7);

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor(s0, off, 32);
                    s1 += __shfl_xor(s1, off, 32);
                    s2 += __shfl_xor(s2, off, 32);
                    s3 += __shfl_xor(s3, off, 32);
                }

                if (lane == 0u) {
                    const float z0 = fmaf(s0, sc0, b0);
                    const float z1 = fmaf(s1, sc1, b1);
                    const float z2 = fmaf(s2, sc2, b2);
                    const float z3 = fmaf(s3, sc3, b3);
                    if (z0 > best_v) { best_v = z0; best_i = v0 + 0u; }
                    if (z1 > best_v) { best_v = z1; best_i = v0 + 1u; }
                    if (z2 > best_v) { best_v = z2; best_i = v0 + 2u; }
                    if (z3 > best_v) { best_v = z3; best_i = v0 + 3u; }
                }

                if (!has_next) break;
                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
                sc0 = nsc0; sc1 = nsc1; sc2 = nsc2; sc3 = nsc3;
                v0 = v_next;
            }
        }
        for (u32 v = V4 + g_warp; v < V; v += total_warps) {
            const u32x2 w = fold_w2[(u64)v * 32u + lane];
            const float dot = warp_reduce_sum(dot_i8x8_f32(w, l0, l1, l2, l3, l4, l5, l6, l7));
            if (lane == 0u) {
                const float z = fmaf(dot, fold_scale[v], base_logits[v]) + (has_bias ? bf16_to_f32(fold_b[v]) : 0.0f);
                if (z > best_v) {
                    best_v = z;
                    best_i = v;
                }
            }
        }
    } else {
        const u32 g_warp = blockIdx.x * 8u + wid;
        const bool has_bias = (fold_b != nullptr);
        for (u32 v = g_warp; v < V; v += total_warps) {
            const u8* row = fold_w_i8 + (u64)v * R;
            float dot = 0.0f;
            for (u32 k = lane; k < R; k += 32u) {
                dot = fmaf((float)(signed char)row[k], bf16_to_f32(latent_bf16[k]), dot);
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                const float z = fmaf(dot, fold_scale[v], base_logits[v]) + (has_bias ? bf16_to_f32(fold_b[v]) : 0.0f);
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
