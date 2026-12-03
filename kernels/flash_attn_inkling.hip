// Inkling-2-Mini FlashAttention-2 (RDNA3 Turbo WMMA Forward + Backward + Decode)
// Target: AMD Radeon RX 7900 XTX (gfx1100, Wave32, v_wmma_f32_16x16x16_bf16_w32)
// Self-contained hipRTC source (zero external C++ headers).
//
// RDNA3 Microarchitectural Optimizations:
//   - Hardware Wave32 BF16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32) for all 7 GEMMs
//   - Fwd: Br=128 (8 warps, 256T), Bc=64 (4x16 KV sub-tiles, halves barriers & O-rescales),
//          register-resident Q & O, transposed sV_T[128][68] for vectorized LDS reads
//   - Bwd dKV: Bc=128 (8 warps, 256T), Br=32, transposed sQ_T[128][36] & sdO_T[128][36]
//          (eliminates all scalar ds_read_u16!), register-resident K, dK, dV
//   - Bwd dQ:  Br=128 (8 warps, 256T), Bc=32, transposed sK_T[128][36],
//          register-resident Q, dO, dQ (zero inner-loop global reloads of Q/dO!)
//   - Hardware base-2 exp2f() (single-instruction v_exp_f32) with pre-scaled scale_log2
//   - Reverse causal block scheduling (heaviest blocks launch first -> zero tail stall)
//   - Wave-uniform WMMA execution + 1-shuffle row softmax + 4-shuffle fragment transpose
//   - Supports GQA 24:8, SWA-1024, Prefix-Pinned SWA, NoPE + fused low-rank rel_extent=1024, attn_sink

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8   __attribute__((ext_vector_type(8)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2   __attribute__((ext_vector_type(2)));
typedef float f32x4   __attribute__((ext_vector_type(4)));

// Tile parameters (must match launch config in src/kernels/attn.zig):
//   Fwd:     Br = 128 (8 warps x 16 Q rows, 256 threads), Bc = 64 (4 x 16 KV tiles)
//   Bwd dKV: Bc = 128 (8 warps x 16 KV rows, 256 threads), Br = 32 (2 x 16 Q tiles)
//   Bwd dQ:  Br = 128 (8 warps x 16 Q rows, 256 threads),  Bc = 32 (2 x 16 KV tiles)
#define FA_FWD_BR 128u
#define FA_FWD_BC 64u
#define FA_FWD_VT_PAD 72u
#define FA_BWD_BR 128u
#define FA_BWD_BC 128u
#define FA_BWD_TILE_K 32u
#define FA_BWD_T_PAD 40u
#define FA_D_PAD 136u
#define FA_DECODE_WARPS 8u
#define FA_DECODE_MAX_SPLITS 64u
#define FA_NEG_INF (-1e30f)
#define FA_LOG2E 1.4426950408889634074f
#define FA_LN2   0.6931471805599453094f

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

__device__ __forceinline__ u16 f32_to_bf16_fast(float f) {
    u32 bits = __float_as_uint(f);
    bits += 0x7fffu + ((bits >> 16) & 1u);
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

__device__ __forceinline__ float sub_warp_reduce_sum_16(float val) {
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ void unpack_bf16x8(u32x4 v, float out[8]) {
    out[0] = __uint_as_float(v[0] << 16);
    out[1] = __uint_as_float(v[0] & 0xffff0000u);
    out[2] = __uint_as_float(v[1] << 16);
    out[3] = __uint_as_float(v[1] & 0xffff0000u);
    out[4] = __uint_as_float(v[2] << 16);
    out[5] = __uint_as_float(v[2] & 0xffff0000u);
    out[6] = __uint_as_float(v[3] << 16);
    out[7] = __uint_as_float(v[3] & 0xffff0000u);
}

__device__ __forceinline__ f32x8 wmma_bf16(bf16x16 a, bf16x16 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ float dot2_f32_bf16(u32 a, u32 b, float c) {
    float out;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

__device__ __forceinline__ float dot_bf16x16_u32x4(
    u32x4 a0,
    u32x4 a1,
    u32x4 b0,
    u32x4 b1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    acc0 = dot2_f32_bf16(a0[0], b0[0], acc0);
    acc1 = dot2_f32_bf16(a0[1], b0[1], acc1);
    acc0 = dot2_f32_bf16(a0[2], b0[2], acc0);
    acc1 = dot2_f32_bf16(a0[3], b0[3], acc1);
    acc0 = dot2_f32_bf16(a1[0], b1[0], acc0);
    acc1 = dot2_f32_bf16(a1[1], b1[1], acc1);
    acc0 = dot2_f32_bf16(a1[2], b1[2], acc0);
    acc1 = dot2_f32_bf16(a1[3], b1[3], acc1);
    return acc0 + acc1;
}

__device__ __forceinline__ void unpack_bf16x16_u32x4(u32x4 v0, u32x4 v1, float out[16]) {
    unpack_bf16x8(v0, out);
    unpack_bf16x8(v1, out + 8);
}

__device__ __forceinline__ float dot_f32x16_bf16x16_u32x4(
    const float a[16],
    u32x4 b0,
    u32x4 b1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 bv = b0[w];
        acc0 = fmaf(a[2u * w],      __uint_as_float(bv << 16),         acc0);
        acc1 = fmaf(a[2u * w + 1u], __uint_as_float(bv & 0xffff0000u), acc1);
    }
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 bv = b1[w];
        acc0 = fmaf(a[8u + 2u * w],      __uint_as_float(bv << 16),         acc0);
        acc1 = fmaf(a[8u + 2u * w + 1u], __uint_as_float(bv & 0xffff0000u), acc1);
    }
    return acc0 + acc1;
}

__device__ __forceinline__ float dot_f32x16(const float a[16], const float b[16]) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    #pragma unroll
    for (u32 u = 0u; u < 8u; ++u) {
        acc0 = fmaf(a[2u * u],      b[2u * u],      acc0);
        acc1 = fmaf(a[2u * u + 1u], b[2u * u + 1u], acc1);
    }
    return acc0 + acc1;
}

__device__ __forceinline__ void accum_drs_u32x4(
    float drs_reg[16],
    float ds_ij,
    u32x4 rp0,
    u32x4 rp1
) {
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 bv = rp0[w];
        drs_reg[2u * w]      = fmaf(ds_ij, __uint_as_float(bv << 16), drs_reg[2u * w]);
        drs_reg[2u * w + 1u] = fmaf(ds_ij, __uint_as_float(bv & 0xffff0000u), drs_reg[2u * w + 1u]);
    }
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 bv = rp1[w];
        drs_reg[8u + 2u * w]      = fmaf(ds_ij, __uint_as_float(bv << 16), drs_reg[8u + 2u * w]);
        drs_reg[8u + 2u * w + 1u] = fmaf(ds_ij, __uint_as_float(bv & 0xffff0000u), drs_reg[8u + 2u * w + 1u]);
    }
}

__device__ __forceinline__ void accum_drs_pair_dot2(
    float drs_reg[16],
    u32 ds_pk,
    u32x4 ra0,
    u32x4 ra1,
    u32x4 rb0,
    u32x4 rb1
) {
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 a = ra0[w];
        u32 b = rb0[w];
        u32 p_lo = (a & 0xffffu) | (b << 16);
        u32 p_hi = (a >> 16) | (b & 0xffff0000u);
        drs_reg[2u * w]      = dot2_f32_bf16(ds_pk, p_lo, drs_reg[2u * w]);
        drs_reg[2u * w + 1u] = dot2_f32_bf16(ds_pk, p_hi, drs_reg[2u * w + 1u]);
    }
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 a = ra1[w];
        u32 b = rb1[w];
        u32 p_lo = (a & 0xffffu) | (b << 16);
        u32 p_hi = (a >> 16) | (b & 0xffff0000u);
        drs_reg[8u + 2u * w]      = dot2_f32_bf16(ds_pk, p_lo, drs_reg[8u + 2u * w]);
        drs_reg[8u + 2u * w + 1u] = dot2_f32_bf16(ds_pk, p_hi, drs_reg[8u + 2u * w + 1u]);
    }
}

__device__ __forceinline__ bf16x16 f32x8_to_bf16x16_interleaved(f32x8 v, u32 half) {
    u32 p0 = ((u32)f32_to_bf16_fast(v[0])) | (((u32)f32_to_bf16_fast(v[1])) << 16);
    u32 p1 = ((u32)f32_to_bf16_fast(v[2])) | (((u32)f32_to_bf16_fast(v[3])) << 16);
    u32 p2 = ((u32)f32_to_bf16_fast(v[4])) | (((u32)f32_to_bf16_fast(v[5])) << 16);
    u32 p3 = ((u32)f32_to_bf16_fast(v[6])) | (((u32)f32_to_bf16_fast(v[7])) << 16);

    u32 q0 = __shfl_xor(p0, 16, 32);
    u32 q1 = __shfl_xor(p1, 16, 32);
    u32 q2 = __shfl_xor(p2, 16, 32);
    u32 q3 = __shfl_xor(p3, 16, 32);

    u32 e0 = (half == 0u) ? p0 : q0;
    u32 o0 = (half == 0u) ? q0 : p0;
    u32 e1 = (half == 0u) ? p1 : q1;
    u32 o1 = (half == 0u) ? q1 : p1;
    u32 e2 = (half == 0u) ? p2 : q2;
    u32 o2 = (half == 0u) ? q2 : p2;
    u32 e3 = (half == 0u) ? p3 : q3;
    u32 o3 = (half == 0u) ? q3 : p3;

    bf16x16 out;
    out[0]  = (short)(e0 & 0xffffu); out[1]  = (short)(o0 & 0xffffu);
    out[2]  = (short)(e0 >> 16);     out[3]  = (short)(o0 >> 16);
    out[4]  = (short)(e1 & 0xffffu); out[5]  = (short)(o1 & 0xffffu);
    out[6]  = (short)(e1 >> 16);     out[7]  = (short)(o1 >> 16);
    out[8]  = (short)(e2 & 0xffffu); out[9]  = (short)(o2 & 0xffffu);
    out[10] = (short)(e2 >> 16);     out[11] = (short)(o2 >> 16);
    out[12] = (short)(e3 & 0xffffu); out[13] = (short)(o3 & 0xffffu);
    out[14] = (short)(e3 >> 16);     out[15] = (short)(o3 >> 16);
    return out;
}

__device__ __forceinline__ bf16x16 load_bf16x16_aligned(const u16* ptr) {
    const u32* p32 = reinterpret_cast<const u32*>(ptr);
    bf16x16 f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {
        u32 w = p32[i];
        f[2u * i]      = (short)(w & 0xffffu);
        f[2u * i + 1u] = (short)(w >> 16);
    }
    return f;
}

__device__ __forceinline__ bf16x16 load_bf16x16_lds(const u16* ptr) {
    const u32x4* p128 = reinterpret_cast<const u32x4*>(ptr);
    union {
        u32x4 v[2];
        bf16x16 f;
    } u;
    u.v[0] = p128[0];
    u.v[1] = p128[1];
    return u.f;
}

template<u32 T_STRIDE>
__device__ __forceinline__ void store_transpose_u32x4_pair(
    u16 (*sT)[T_STRIDE],
    u32x4 v4,
    u32 d0,
    u32 k_pair,
    u32 half
) {
    u32 send0 = (half == 0u) ? v4[2] : v4[0];
    u32 send1 = (half == 0u) ? v4[3] : v4[1];
    u32 recv0 = __shfl_xor(send0, 16, 32);
    u32 recv1 = __shfl_xor(send1, 16, 32);
    u32 lo0 = (half == 0u) ? v4[0] : recv0;
    u32 hi0 = (half == 0u) ? recv0 : v4[2];
    u32 lo1 = (half == 0u) ? v4[1] : recv1;
    u32 hi1 = (half == 0u) ? recv1 : v4[3];
    u32 d_t = d0 + (half << 2);
    *reinterpret_cast<u32*>(&sT[d_t + 0u][k_pair]) = (lo0 & 0xffffu) | (hi0 << 16);
    *reinterpret_cast<u32*>(&sT[d_t + 1u][k_pair]) = (lo0 >> 16)     | (hi0 & 0xffff0000u);
    *reinterpret_cast<u32*>(&sT[d_t + 2u][k_pair]) = (lo1 & 0xffffu) | (hi1 << 16);
    *reinterpret_cast<u32*>(&sT[d_t + 3u][k_pair]) = (lo1 >> 16)     | (hi1 & 0xffff0000u);
}

__device__ __forceinline__ void load_srp_swizzled(
    u16 (*sRP)[16],
    const u16* __restrict__ rel_proj,
    u32 rel_extent,
    u32 dist_lo,
    u32 n_dist,
    u32 tid
) {
    if (n_dist == 0u) return;
    u32 u = tid >> 4;
    u32 dd_lane = tid & 15u;
    const u16* rp_row = rel_proj + (u64)u * rel_extent + dist_lo;
    if ((((u64)rel_proj & 3u) == 0u) && ((rel_extent & 1u) == 0u)) {
        u32 dd_start = dist_lo & 1u;
        if (dd_start != 0u && dd_lane == 0u) {
            sRP[0][u] = rp_row[0];
        }
        u32 rem = n_dist - dd_start;
        u32 n_pairs = rem >> 1;
        const u32* rp32 = reinterpret_cast<const u32*>(rp_row + dd_start);
        for (u32 p = dd_lane; p < n_pairs; p += 16u) {
            u32 pair = rp32[p];
            u32 dd0 = dd_start + (p << 1);
            u32 dd1 = dd0 + 1u;
            u32 u_sw0 = u ^ (((dd0 >> 2) & 1u) << 3);
            u32 u_sw1 = u ^ (((dd1 >> 2) & 1u) << 3);
            sRP[dd0][u_sw0] = (u16)(pair & 0xffffu);
            sRP[dd1][u_sw1] = (u16)(pair >> 16);
        }
        if ((rem & 1u) != 0u && dd_lane == 0u) {
            u32 last_dd = n_dist - 1u;
            u32 u_sw = u ^ (((last_dd >> 2) & 1u) << 3);
            sRP[last_dd][u_sw] = rp_row[last_dd];
        }
    } else {
        for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
            u32 u_sw = u ^ (((dd >> 2) & 1u) << 3);
            sRP[dd][u_sw] = rp_row[dd];
        }
    }
}

__device__ __forceinline__ void read_srp_swizzled(
    u16 (*sRP)[16],
    u32 dd,
    u32x4* rp0,
    u32x4* rp1
) {
    u32 off0 = ((dd >> 2) & 1u) << 3;
    *rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][off0]);
    *rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][off0 ^ 8u]);
}

__device__ __forceinline__ bf16x16 read_srp_bf16x16_swizzled(
    u16 (*sRP)[16],
    u32 dd
) {
    u32 off0 = ((dd >> 2) & 1u) << 3;
    union {
        u32x4 v[2];
        bf16x16 f;
    } u;
    u.v[0] = *reinterpret_cast<const u32x4*>(&sRP[dd][off0]);
    u.v[1] = *reinterpret_cast<const u32x4*>(&sRP[dd][off0 ^ 8u]);
    return u.f;
}

__device__ __forceinline__ void store_bf16x16_row_vec(
    u16* row_ptr,
    u32 d_base,
    f32x8 frag,
    float scale_mul,
    u32 half,
    bool row_valid
) {
    u32 p0 = ((u32)f32_to_bf16(frag[0] * scale_mul)) | (((u32)f32_to_bf16(frag[1] * scale_mul)) << 16);
    u32 p1 = ((u32)f32_to_bf16(frag[2] * scale_mul)) | (((u32)f32_to_bf16(frag[3] * scale_mul)) << 16);
    u32 p2 = ((u32)f32_to_bf16(frag[4] * scale_mul)) | (((u32)f32_to_bf16(frag[5] * scale_mul)) << 16);
    u32 p3 = ((u32)f32_to_bf16(frag[6] * scale_mul)) | (((u32)f32_to_bf16(frag[7] * scale_mul)) << 16);

    u32 send0 = (half == 0u) ? p2 : p0;
    u32 send1 = (half == 0u) ? p3 : p1;
    u32 recv0 = __shfl_xor(send0, 16, 32);
    u32 recv1 = __shfl_xor(send1, 16, 32);

    if (row_valid) {
        u32 ev0 = (half == 0u) ? p0 : recv0;
        u32 od0 = (half == 0u) ? recv0 : p2;
        u32 ev1 = (half == 0u) ? p1 : recv1;
        u32 od1 = (half == 0u) ? recv1 : p3;
        u32x4 out4;
        out4[0] = (ev0 & 0xffffu) | (od0 << 16);
        out4[1] = (ev0 >> 16)     | (od0 & 0xffff0000u);
        out4[2] = (ev1 & 0xffffu) | (od1 << 16);
        out4[3] = (ev1 >> 16)     | (od1 & 0xffff0000u);
        u16* dst = row_ptr + d_base + (half << 3);
        if ((((u64)dst) & 15u) == 0u) {
            *reinterpret_cast<u32x4*>(dst) = out4;
        } else {
            dst[0] = (u16)(out4[0] & 0xffffu); dst[1] = (u16)(out4[0] >> 16);
            dst[2] = (u16)(out4[1] & 0xffffu); dst[3] = (u16)(out4[1] >> 16);
            dst[4] = (u16)(out4[2] & 0xffffu); dst[5] = (u16)(out4[2] >> 16);
            dst[6] = (u16)(out4[3] & 0xffffu); dst[7] = (u16)(out4[3] >> 16);
        }
    }
}

__device__ __forceinline__ bf16x16 load_bf16x16_gmem(const u16* ptr) {
    const u32x4* p128 = reinterpret_cast<const u32x4*>(ptr);
    union {
        u32x4 v[2];
        bf16x16 f;
    } u;
    u.v[0] = p128[0];
    u.v[1] = p128[1];
    return u.f;
}

__device__ __forceinline__ bf16x16 load_bf16x16_global(const u16* row_ptr, u32 d_base, u32 D, bool row_valid) {
    bf16x16 f;
    if (row_valid && (d_base + 16u <= D)) {
        return load_bf16x16_aligned(row_ptr + d_base);
    }
    #pragma unroll
    for (u32 k = 0u; k < 16u; ++k) {
        u32 d = d_base + k;
        f[k] = (row_valid && d < D) ? (short)row_ptr[d] : (short)0;
    }
    return f;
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

__device__ __forceinline__ void compute_kv_ranges(
    u32 q_start,
    u32 q_end,
    u32 tile_bc,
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
    u32 win_tile_start = (win_min / tile_bc) * tile_bc;

    if (pinned_prefix_len == 0u) {
        *r0_start = 0u;
        *r0_end = 0u;
        *r1_start = win_tile_start;
        *r1_end = q_end;
        return;
    }

    u32 pin_eff = (pinned_prefix_len < q_end) ? pinned_prefix_len : q_end;
    u32 pin_tile_end = ((pin_eff + tile_bc - 1u) / tile_bc) * tile_bc;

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
// 1. RDNA3 Turbo WMMA FlashAttention-2 Forward Kernel
//    Grid: (ceil(T / 128), H_q), Block: 256 threads (8 Wave32 warps, 16 Q rows/warp)
//    KV tile: Bc = 64 (4 x 16 sub-tiles -> half as many barriers & O rescales!)
//    LDS: sK[64][132] (16.9 KB) + sV_T[128][68] (17.4 KB) + sRS[128][16] (4.1 KB) = 38.4 KB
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
    // Reverse causal scheduling: launch heaviest Q blocks first to eliminate tail stalls
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_FWD_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_FWD_BR < T) ? (q_start + FA_FWD_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;

    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;
    bool fast_fused_rel = has_fused_rel && (d_rel <= 16u);

    u32 d_tiles = (D + 15u) >> 4;
    const bool fast_d128 = (D == 128u);
    const float scale_log2 = scale * FA_LOG2E;

    u32 q_local = warp_id * 16u + idx16;
    u32 i = q_start + q_local;
    bool q_valid = (i < T);

    bf16x16 q_frag[8];
    f32x8 o_frag[8];
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * D;

    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (dt < d_tiles) {
            q_frag[dt] = load_bf16x16_global(q_row_ptr, dt * 16u, D, q_valid);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    // Track m_reg in log2 units so exp(x - m) == single-instruction exp2f(x_log2 - m_reg)!
    float m_reg;
    float l_reg;
    if (sink != nullptr && q_valid) {
        m_reg = sink[(u64)h_q * T + i] * FA_LOG2E;
        l_reg = 1.0f;
    } else {
        m_reg = FA_NEG_INF;
        l_reg = 0.0f;
    }

    // Keep thread's fixed rel_states[i, 0..15] in 8 VGPRs (zero LDS sRS reads!)
    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (fast_fused_rel && q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * d_rel;
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            u32 u0 = 2u * w;
            u32 u1 = u0 + 1u;
            u16 v0 = (u0 < d_rel) ? rsp[u0] : 0u;
            u16 v1 = (u1 < d_rel) ? rsp[u1] : 0u;
            rs0[w] = ((u32)v0) | (((u32)v1) << 16);
        }
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            u32 u0 = 8u + 2u * w;
            u32 u1 = u0 + 1u;
            u16 v0 = (u0 < d_rel) ? rsp[u0] : 0u;
            u16 v1 = (u1 < d_rel) ? rsp[u1] : 0u;
            rs1[w] = ((u32)v0) | (((u32)v1) << 16);
        }
    }

    __shared__ u16 sK[FA_FWD_BC][FA_D_PAD];
    __shared__ u16 sV_T[128][FA_FWD_VT_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_FWD_BR + FA_FWD_BC][16];

    u32 ranges[2][2];
    compute_kv_ranges(
        q_start, q_end, FA_FWD_BC, sliding_window, pinned_prefix_len,
        &ranges[0][0], &ranges[0][1], &ranges[1][0], &ranges[1][1]
    );

    for (u32 rng = 0u; rng < 2u; ++rng) {
        u32 r_start = ranges[rng][0];
        u32 r_end = ranges[rng][1];
        for (u32 k_start = r_start; k_start < r_end; k_start += FA_FWD_BC) {
            u32 k_end = (k_start + FA_FWD_BC < T) ? (k_start + FA_FWD_BC) : T;
            u32 tile_k_len = k_end - k_start;
            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);
            u32 dist_lo = 0u;

            // Cooperative vectorized load of sK[64][132] and transposed sV_T[128][68]
            if (fast_d128) {
                // 256 threads = 16 threads/row (4 u32 = 8 BF16/thread) x 4 rows/thread -> 64 rows
                u32 col_grp = tid & 15u;
                u32 row_base = tid >> 4; // 0..15
                u32 d0 = col_grp * 8u;
                #pragma unroll
                for (u32 step = 0u; step < 4u; ++step) {
                    u32 kj = row_base + step * 16u;
                    if (kj < tile_k_len) {
                        u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                        const u32* kp = reinterpret_cast<const u32*>(K + kv_off);
                        const u32* vp = reinterpret_cast<const u32*>(V + kv_off);
                        u32* skp = reinterpret_cast<u32*>(&sK[kj][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            skp[w] = kp[w];
                            u32 vv = vp[w];
                            sV_T[d0 + 2u * w][kj]      = (u16)(vv & 0xffffu);
                            sV_T[d0 + 2u * w + 1u][kj] = (u16)(vv >> 16);
                        }
                    } else {
                        u32* skp = reinterpret_cast<u32*>(&sK[kj][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            skp[w] = 0u;
                            sV_T[d0 + 2u * w][kj]      = 0u;
                            sV_T[d0 + 2u * w + 1u][kj] = 0u;
                        }
                    }
                }
            } else {
                u32 total_elems = FA_FWD_BC * 128u;
                for (u32 idx = tid; idx < total_elems; idx += 256u) {
                    u32 kj = idx >> 7;
                    u32 d = idx & 127u;
                    if (kj < tile_k_len && d < D) {
                        u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * D + d;
                        sK[kj][d] = K[kv_off];
                        sV_T[d][kj] = V[kv_off];
                    } else {
                        sK[kj][d] = 0u;
                        sV_T[d][kj] = 0u;
                    }
                }
            }

            // Coalesced cooperative load of transposed sRP[n_dist][16] for this tile's dist window
            if (tile_has_rel && fast_fused_rel) {
                dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
                u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
                if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
                u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
                u32 u = tid >> 4;
                u32 dd_lane = tid & 15u;
                if (u < d_rel) {
                    const u16* rp_row = rel_proj + (u64)u * rel_extent + dist_lo;
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = rp_row[dd];
                    }
                } else {
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = 0u;
                    }
                }
            }
            __syncthreads();

            // Step 1: WMMA Q @ K^T across 4 x 16 = 64 keys
            f32x8 s_sub[4];
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                s_sub[ks] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }

            if (fast_d128) {
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    bf16x16 qf = q_frag[dt];
                    u32 d_off = dt * 16u;
                    #pragma unroll
                    for (u32 ks = 0u; ks < 4u; ++ks) {
                        bf16x16 kf = load_bf16x16_aligned(&sK[ks * 16u + idx16][d_off]);
                        s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
                    }
                }
            } else {
                for (u32 dt = 0u; dt < d_tiles; ++dt) {
                    bf16x16 qf = q_frag[dt];
                    u32 d_off = dt * 16u;
                    #pragma unroll
                    for (u32 ks = 0u; ks < 4u; ++ks) {
                        bf16x16 kf = load_bf16x16_aligned(&sK[ks * 16u + idx16][d_off]);
                        s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
                    }
                }
            }

            bool tile_full_unmasked =
                (k_end <= q_start) &&
                (tile_k_len == FA_FWD_BC) &&
                (sliding_window == 0u ||
                 k_end <= pinned_prefix_len ||
                 ((q_end - 1u) - k_start) < sliding_window);
            bool tile_full_fused_rel =
                tile_full_unmasked &&
                (q_end == q_start + FA_FWD_BR) &&
                fast_fused_rel &&
                (((q_end - 1u) - k_start) < rel_extent);

            // Step 2: Scale (in log2) + optional rel bias & mask + Online Softmax
            float m_local = FA_NEG_INF;
            if (tile_full_unmasked && !tile_has_rel) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float v = s_sub[ks][r] * scale_log2;
                        s_sub[ks][r] = v;
                        m_local = fmaxf(m_local, v);
                    }
                }
            } else if (tile_full_fused_rel) {
                u32 dist_base = i - k_start - dist_lo;
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 kj = ks * 16u + half + 2u * r;
                        u32 dd = dist_base - kj;
                        u32x4 rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][0]);
                        u32x4 rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][8]);
                        float v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, s_sub[ks][r] * scale_log2);
                        s_sub[ks][r] = v;
                        m_local = fmaxf(m_local, v);
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 kj = ks * 16u + half + 2u * r;
                        u32 j = k_start + kj;
                        if (q_valid && kj < tile_k_len && is_attended(i, j, sliding_window, pinned_prefix_len)) {
                            float v = s_sub[ks][r] * scale_log2;
                            if (tile_has_rel) {
                                u32 dist = i - j;
                                if (dist < rel_extent) {
                                    if (has_explicit_rel) {
                                        v += rel_logits[((u64)h_q * T + i) * rel_extent + dist] * FA_LOG2E;
                                    } else if (fast_fused_rel) {
                                        u32 dd = dist - dist_lo;
                                        u32x4 rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][0]);
                                        u32x4 rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][8]);
                                        v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, v);
                                    } else {
                                        float rb = 0.0f;
                                        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * d_rel;
                                        for (u32 u = 0u; u < d_rel; ++u) {
                                            rb = fmaf(bf16_to_f32(rsp[u]), bf16_to_f32(rel_proj[(u64)u * rel_extent + dist]), rb);
                                        }
                                        v += rb * FA_LOG2E;
                                    }
                                }
                            }
                            s_sub[ks][r] = v;
                            m_local = fmaxf(m_local, v);
                        } else {
                            s_sub[ks][r] = FA_NEG_INF;
                        }
                    }
                }
            }

            float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
            bool row_active = (m_tile > (FA_NEG_INF * 0.5f));
            if (__any(row_active)) {
                float m_new = row_active ? fmaxf(m_reg, m_tile) : m_reg;
                float alpha = row_active
                    ? ((m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f)
                    : 1.0f;
                f32x8 p_sub[4];
                float l_local = 0.0f;

                if (tile_full_unmasked && (!tile_has_rel || tile_full_fused_rel)) {
                    #pragma unroll
                    for (u32 ks = 0u; ks < 4u; ++ks) {
                        #pragma unroll
                        for (u32 r = 0u; r < 8u; ++r) {
                            float e = row_active ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                            p_sub[ks][r] = e;
                            l_local += e;
                        }
                    }
                } else {
                    #pragma unroll
                    for (u32 ks = 0u; ks < 4u; ++ks) {
                        #pragma unroll
                        for (u32 r = 0u; r < 8u; ++r) {
                            float e = (row_active && s_sub[ks][r] > (FA_NEG_INF * 0.5f))
                                ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                            p_sub[ks][r] = e;
                            l_local += e;
                        }
                    }
                }

                float l_tile = l_local + __shfl_xor(l_local, 16, 32);
                if (row_active) {
                    l_reg = l_reg * alpha + l_tile;
                    m_reg = m_new;
                }

                // Rescale O once per 64 keys!
                if (fast_d128) {
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        o_frag[dt] *= alpha;
                    }
                } else {
                    for (u32 dt = 0u; dt < d_tiles; ++dt) {
                        o_frag[dt] *= alpha;
                    }
                }

                // Step 3: 4-shuffle P transpose + WMMA P @ V -> O!
                bf16x16 p_bf16[4];
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    p_bf16[ks] = f32x8_to_bf16x16_interleaved(p_sub[ks], half);
                }

                if (fast_d128) {
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        #pragma unroll
                        for (u32 ks = 0u; ks < 4u; ++ks) {
                            bf16x16 vf = load_bf16x16_aligned(&sV_T[d_row][ks * 16u]);
                            o_frag[dt] = wmma_bf16(vf, p_bf16[ks], o_frag[dt]);
                        }
                    }
                } else {
                    for (u32 dt = 0u; dt < d_tiles; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        #pragma unroll
                        for (u32 ks = 0u; ks < 4u; ++ks) {
                            bf16x16 vf = load_bf16x16_aligned(&sV_T[d_row][ks * 16u]);
                            o_frag[dt] = wmma_bf16(vf, p_bf16[ks], o_frag[dt]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: normalize O and convert LSE back from log2 to natural log
    if (q_valid) {
        float inv_l = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        u16* o_row_ptr = O + ((u64)i * H_q + h_q) * D;
        for (u32 dt = 0u; dt < d_tiles; ++dt) {
            u32 d_base = dt * 16u;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 d = d_base + half + 2u * r;
                if (d < D) {
                    o_row_ptr[d] = f32_to_bf16(o_frag[dt][r] * inv_l);
                }
            }
        }
        if (half == 0u && LSE != nullptr) {
            LSE[(u64)h_q * T + i] = m_reg * FA_LN2 + logf(l_reg);
        }
    }
}

// ============================================================================
// 2A. FlashAttention-2 Backward Preprocess:
//     Computes D[h, i] = dot(dO[i, h], O[i, h])
//     and exact d_sink[h, i] = -exp(sink[h, i] - LSE[h, i]) * D[h, i]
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
    if (D == 128u && ((((u64)O | (u64)dO) & 7u) == 0u)) {
        u32 d0 = lane * 4u;
        u32x2 ov = *reinterpret_cast<const u32x2*>(O + base + d0);
        u32x2 dov = *reinterpret_cast<const u32x2*>(dO + base + d0);
        float dot0 = dot2_f32_bf16(dov[0], ov[0], 0.0f);
        float dot1 = dot2_f32_bf16(dov[1], ov[1], 0.0f);
        dot = dot0 + dot1;
    } else {
        for (u32 d = lane; d < D; d += 32u) {
            dot = fmaf(bf16_to_f32(dO[base + d]), bf16_to_f32(O[base + d]), dot);
        }
    }
    dot = warp_reduce_sum(dot);

    if (lane == 0u) {
        D_buf[idx] = dot;
        if (sink != nullptr && d_sink != nullptr) {
            float p_sink = exp2f((sink[idx] - LSE[idx]) * FA_LOG2E);
            d_sink[idx] = -p_sink * dot;
        }
    }
}

// ============================================================================
// 2B. RDNA3 Turbo WMMA FlashAttention-2 Backward Pass 1: dK, dV (Atomic-Free, GQA)
//     Grid: (ceil(T / 128), H_kv), Block: 256 threads (8 Wave32 warps, 16 KV rows/warp)
//     Q-tile: FA_BWD_TILE_K = 32 (2 x 16 Q sub-tiles)
//     LDS: sQ[32][132] (8.4 KB) + sdO[32][132] (8.4 KB)
//        + sQ_T[128][36] (9.2 KB) + sdO_T[128][36] (9.2 KB)
//        + sLSE[32] + sD[32] + sRS[32][16] = 36.6 KB (zero scalar ds_read_u16!)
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
    u32 h_kv = blockIdx.x;
    u32 k_blk = blockIdx.y;
    if (h_kv >= H_kv) return;

    u32 k_start = k_blk * FA_BWD_BC;
    if (k_start >= T) return;
    u32 k_end = (k_start + FA_BWD_BC < T) ? (k_start + FA_BWD_BC) : T;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;

    u32 gqa_ratio = H_q / H_kv;
    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;
    bool fast_fused_rel = has_fused_rel && (d_rel <= 16u);

    u32 d_tiles = (D + 15u) >> 4;
    const bool fast_d128 = (D == 128u);
    const float scale_log2 = scale * FA_LOG2E;

    u32 j = k_start + warp_id * 16u + idx16;
    bool k_valid = (j < T);
    const u16* k_row_ptr = K + ((u64)j * H_kv + h_kv) * D;
    const u16* v_row_ptr = V + ((u64)j * H_kv + h_kv) * D;

    // Keep K (64 VGPRs), dK (64 VGPRs), dV (64 VGPRs) persistent in registers; V hits L0/L1 cache
    bf16x16 k_frag[8];
    f32x8 dk_frag[8];
    f32x8 dv_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (dt < d_tiles) {
            k_frag[dt] = load_bf16x16_global(k_row_ptr, dt * 16u, D, k_valid);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) k_frag[dt][k] = 0;
        }
        dk_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dv_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    __shared__ u16 sQ[FA_BWD_TILE_K][FA_D_PAD];
    __shared__ u16 sdO[FA_BWD_TILE_K][FA_D_PAD];
    __shared__ u16 sQ_T[128][FA_BWD_T_PAD];
    __shared__ u16 sdO_T[128][FA_BWD_T_PAD];
    __shared__ float sLSE_log2[FA_BWD_TILE_K];
    __shared__ float sD[FA_BWD_TILE_K];
    __shared__ __attribute__((aligned(16))) u16 sRS[FA_BWD_TILE_K][16];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BC + FA_BWD_TILE_K][16];

    u32 q_tile_start = (k_start / FA_BWD_TILE_K) * FA_BWD_TILE_K;
    u32 q_limit;
    if (sliding_window == 0u || k_start < pinned_prefix_len) {
        q_limit = T;
    } else {
        u32 max_q = k_end + sliding_window - 1u;
        q_limit = (max_q < T) ? max_q : T;
    }

    for (u32 h_g = 0u; h_g < gqa_ratio; ++h_g) {
        u32 h_q = h_kv * gqa_ratio + h_g;

        for (u32 q_start = q_tile_start; q_start < q_limit; q_start += FA_BWD_TILE_K) {
            u32 q_end = (q_start + FA_BWD_TILE_K < T) ? (q_start + FA_BWD_TILE_K) : T;
            u32 tile_q_len = q_end - q_start;
            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);
            u32 dist_lo = 0u;

            // Cooperative vectorized load of sQ, sdO AND transposed sQ_T, sdO_T (256 threads!)
            if (fast_d128) {
                // 256 threads: 16 threads/row (4 u32 = 8 BF16/thread) x 2 rows/thread = 32 rows
                u32 col_grp = tid & 15u;
                u32 row_base = tid >> 4; // 0..15
                u32 d0 = col_grp * 8u;
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 qi = row_base + step * 16u;
                    if (qi < tile_q_len) {
                        u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + d0;
                        const u32* qp = reinterpret_cast<const u32*>(Q + q_off);
                        const u32* dop = reinterpret_cast<const u32*>(dO + q_off);
                        u32* sqp = reinterpret_cast<u32*>(&sQ[qi][d0]);
                        u32* sdop = reinterpret_cast<u32*>(&sdO[qi][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            u32 qv = qp[w];
                            u32 dov = dop[w];
                            sqp[w] = qv;
                            sdop[w] = dov;
                            sQ_T[d0 + 2u * w][qi]      = (u16)(qv & 0xffffu);
                            sQ_T[d0 + 2u * w + 1u][qi] = (u16)(qv >> 16);
                            sdO_T[d0 + 2u * w][qi]      = (u16)(dov & 0xffffu);
                            sdO_T[d0 + 2u * w + 1u][qi] = (u16)(dov >> 16);
                        }
                    } else {
                        u32* sqp = reinterpret_cast<u32*>(&sQ[qi][d0]);
                        u32* sdop = reinterpret_cast<u32*>(&sdO[qi][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            sqp[w] = 0u;
                            sdop[w] = 0u;
                            sQ_T[d0 + 2u * w][qi]      = 0u;
                            sQ_T[d0 + 2u * w + 1u][qi] = 0u;
                            sdO_T[d0 + 2u * w][qi]      = 0u;
                            sdO_T[d0 + 2u * w + 1u][qi] = 0u;
                        }
                    }
                }
            } else {
                u32 total_elems = FA_BWD_TILE_K * 128u;
                for (u32 idx = tid; idx < total_elems; idx += 256u) {
                    u32 qi = idx >> 7;
                    u32 d = idx & 127u;
                    if (qi < tile_q_len && d < D) {
                        u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * D + d;
                        u16 qv = Q[q_off];
                        u16 dov = dO[q_off];
                        sQ[qi][d] = qv;
                        sdO[qi][d] = dov;
                        sQ_T[d][qi] = qv;
                        sdO_T[d][qi] = dov;
                    } else {
                        sQ[qi][d] = 0u;
                        sdO[qi][d] = 0u;
                        sQ_T[d][qi] = 0u;
                        sdO_T[d][qi] = 0u;
                    }
                }
            }

            if (tid < FA_BWD_TILE_K) {
                if (tid < tile_q_len) {
                    u64 meta_off = (u64)h_q * T + (q_start + tid);
                    sLSE_log2[tid] = LSE[meta_off] * FA_LOG2E;
                    sD[tid] = D_buf[meta_off];
                } else {
                    sLSE_log2[tid] = 0.0f;
                    sD[tid] = 0.0f;
                }
            }
            if (tile_has_rel && fast_fused_rel) {
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 idx = tid + step * 256u;
                    u32 qi = idx >> 4;
                    u32 rr = idx & 15u;
                    sRS[qi][rr] = (qi < tile_q_len && rr < d_rel)
                        ? rel_states[((u64)(q_start + qi) * H_q + h_q) * d_rel + rr]
                        : 0u;
                }
                dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
                u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
                if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
                u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
                u32 u = tid >> 4;
                u32 dd_lane = tid & 15u;
                if (u < d_rel) {
                    const u16* rp_row = rel_proj + (u64)u * rel_extent + dist_lo;
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = rp_row[dd];
                    }
                } else {
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = 0u;
                    }
                }
            }
            __syncthreads();

            bool tile_full_unmasked =
                (k_end <= q_start) &&
                (tile_q_len == FA_BWD_TILE_K) &&
                (k_end == k_start + FA_BWD_BC) &&
                (sliding_window == 0u ||
                 k_end <= pinned_prefix_len ||
                 ((q_end - 1u) - k_start) < sliding_window);
            bool tile_full_fused_rel =
                tile_full_unmasked &&
                fast_fused_rel &&
                (((q_end - 1u) - k_start) < rel_extent);

            // Process 2 Q sub-tiles of 16 rows each with 100% vectorized LDS loads!
            f32x8 s_sub[2];
            f32x8 dp_sub[2];
            s_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            s_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            // 1. WMMA S^T = K @ Q^T and dP^T = V @ dO^T (reuse each V load across BOTH q_subs!)
            if (fast_d128) {
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 kf = k_frag[dt];
                    bf16x16 q0 = load_bf16x16_aligned(&sQ[idx16][d_off]);
                    bf16x16 q1 = load_bf16x16_aligned(&sQ[16u + idx16][d_off]);
                    s_sub[0] = wmma_bf16(q0, kf, s_sub[0]);
                    s_sub[1] = wmma_bf16(q1, kf, s_sub[1]);

                    bf16x16 vf = load_bf16x16_global(v_row_ptr, d_off, 128u, k_valid);
                    bf16x16 do0 = load_bf16x16_aligned(&sdO[idx16][d_off]);
                    bf16x16 do1 = load_bf16x16_aligned(&sdO[16u + idx16][d_off]);
                    dp_sub[0] = wmma_bf16(do0, vf, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(do1, vf, dp_sub[1]);
                }
            } else {
                for (u32 dt = 0u; dt < d_tiles; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 kf = k_frag[dt];
                    bf16x16 q0 = load_bf16x16_aligned(&sQ[idx16][d_off]);
                    bf16x16 q1 = load_bf16x16_aligned(&sQ[16u + idx16][d_off]);
                    s_sub[0] = wmma_bf16(q0, kf, s_sub[0]);
                    s_sub[1] = wmma_bf16(q1, kf, s_sub[1]);

                    bf16x16 vf = load_bf16x16_global(v_row_ptr, d_off, D, k_valid);
                    bf16x16 do0 = load_bf16x16_aligned(&sdO[idx16][d_off]);
                    bf16x16 do1 = load_bf16x16_aligned(&sdO[16u + idx16][d_off]);
                    dp_sub[0] = wmma_bf16(do0, vf, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(do1, vf, dp_sub[1]);
                }
            }

            // 2. Compute P and dS in registers (single-cycle exp2f!)
            f32x8 p_sub[2], ds_sub[2];
            if (tile_full_unmasked && !tile_has_rel) {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        float p_ij = exp2f(s_sub[qs][r] * scale_log2 - sLSE_log2[qi]);
                        p_sub[qs][r] = p_ij;
                        ds_sub[qs][r] = p_ij * (dp_sub[qs][r] - sD[qi]);
                    }
                }
            } else if (tile_full_fused_rel) {
                u32 dist_base = q_start - j - dist_lo;
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        u32 dd = dist_base + qi;
                        u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sRS[qi][0]);
                        u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sRS[qi][8]);
                        u32x4 rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][0]);
                        u32x4 rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][8]);
                        float sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, s_sub[qs][r] * scale_log2);
                        float p_ij = exp2f(sc - sLSE_log2[qi]);
                        p_sub[qs][r] = p_ij;
                        ds_sub[qs][r] = p_ij * (dp_sub[qs][r] - sD[qi]);
                    }
                }
            } else {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        u32 i = q_start + qi;
                        if (k_valid && qi < tile_q_len && is_attended(i, j, sliding_window, pinned_prefix_len)) {
                            float sc = s_sub[qs][r] * scale_log2;
                            if (tile_has_rel) {
                                u32 dist = i - j;
                                if (dist < rel_extent) {
                                    if (has_explicit_rel) {
                                        sc += rel_logits[((u64)h_q * T + i) * rel_extent + dist] * FA_LOG2E;
                                    } else if (fast_fused_rel) {
                                        u32 dd = dist - dist_lo;
                                        u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sRS[qi][0]);
                                        u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sRS[qi][8]);
                                        u32x4 rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][0]);
                                        u32x4 rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][8]);
                                        sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                                    } else {
                                        float rb = 0.0f;
                                        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * d_rel;
                                        for (u32 u = 0u; u < d_rel; ++u) {
                                            rb = fmaf(bf16_to_f32(rsp[u]), bf16_to_f32(rel_proj[(u64)u * rel_extent + dist]), rb);
                                        }
                                        sc += rb * FA_LOG2E;
                                    }
                                }
                            }
                            float p_ij = exp2f(sc - sLSE_log2[qi]);
                            p_sub[qs][r] = p_ij;
                            ds_sub[qs][r] = p_ij * (dp_sub[qs][r] - sD[qi]);
                        } else {
                            p_sub[qs][r] = 0.0f;
                            ds_sub[qs][r] = 0.0f;
                        }
                    }
                }
            }

            // 3. Exchange P and dS fragments via 4-shuffle Wave32 transpose
            bf16x16 p0_bf16  = f32x8_to_bf16x16_interleaved(p_sub[0], half);
            bf16x16 p1_bf16  = f32x8_to_bf16x16_interleaved(p_sub[1], half);
            bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(ds_sub[0], half);
            bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(ds_sub[1], half);

            // 4. WMMA dV += P^T @ dO and dK += dS^T @ Q using 100% vectorized aligned LDS reads!
            if (fast_d128) {
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 do0_t = load_bf16x16_aligned(&sdO_T[d_row][0]);
                    bf16x16 do1_t = load_bf16x16_aligned(&sdO_T[d_row][16]);
                    dv_frag[dt] = wmma_bf16(do0_t, p0_bf16, dv_frag[dt]);
                    dv_frag[dt] = wmma_bf16(do1_t, p1_bf16, dv_frag[dt]);

                    bf16x16 q0_t = load_bf16x16_aligned(&sQ_T[d_row][0]);
                    bf16x16 q1_t = load_bf16x16_aligned(&sQ_T[d_row][16]);
                    dk_frag[dt] = wmma_bf16(q0_t, ds0_bf16, dk_frag[dt]);
                    dk_frag[dt] = wmma_bf16(q1_t, ds1_bf16, dk_frag[dt]);
                }
            } else {
                for (u32 dt = 0u; dt < d_tiles; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 do0_t = load_bf16x16_aligned(&sdO_T[d_row][0]);
                    bf16x16 do1_t = load_bf16x16_aligned(&sdO_T[d_row][16]);
                    dv_frag[dt] = wmma_bf16(do0_t, p0_bf16, dv_frag[dt]);
                    dv_frag[dt] = wmma_bf16(do1_t, p1_bf16, dv_frag[dt]);

                    bf16x16 q0_t = load_bf16x16_aligned(&sQ_T[d_row][0]);
                    bf16x16 q1_t = load_bf16x16_aligned(&sQ_T[d_row][16]);
                    dk_frag[dt] = wmma_bf16(q0_t, ds0_bf16, dk_frag[dt]);
                    dk_frag[dt] = wmma_bf16(q1_t, ds1_bf16, dk_frag[dt]);
                }
            }
            __syncthreads();
        }
    }

    if (k_valid) {
        u16* dk_row = dK + ((u64)j * H_kv + h_kv) * D;
        u16* dv_row = dV + ((u64)j * H_kv + h_kv) * D;
        for (u32 dt = 0u; dt < d_tiles; ++dt) {
            u32 d_base = dt * 16u;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 d = d_base + half + 2u * r;
                if (d < D) {
                    dk_row[d] = f32_to_bf16(dk_frag[dt][r] * scale);
                    dv_row[d] = f32_to_bf16(dv_frag[dt][r]);
                }
            }
        }
    }
}

// ============================================================================
// 2C. RDNA3 Turbo WMMA FlashAttention-2 Backward Pass 2: dQ + d_rel_logits / d_rel_states
//     Grid: (ceil(T / 128), H_q), Block: 256 threads (8 Wave32 warps, 16 Q rows/warp)
//     KV-tile: FA_BWD_TILE_K = 32 (2 x 16 KV sub-tiles)
//     LDS: sK[32][132] (8.4 KB) + sK_T[128][36] (9.2 KB) + sV[32][132] (8.4 KB)
//        + sRS[128][16] (4.1 KB) = 30.2 KB (< 32 KB -> 2 WGs/CU!)
//     Registers: Q (64 VGPRs), dO (64 VGPRs), dQ (64 VGPRs) = 192 VGPRs (ZERO global Q/dO reloads!)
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
    // Reverse causal scheduling: heaviest Q blocks first
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_BWD_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_BWD_BR < T) ? (q_start + FA_BWD_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;

    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;
    bool fast_fused_rel = has_fused_rel && (d_rel <= 16u);

    u32 d_tiles = (D + 15u) >> 4;
    const bool fast_d128 = (D == 128u);
    const float scale_log2 = scale * FA_LOG2E;

    u32 q_local = warp_id * 16u + idx16;
    u32 i = q_start + q_local;
    bool q_valid = (i < T);
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * D;
    const u16* do_row_ptr = dO + ((u64)i * H_q + h_q) * D;

    // Keep Q, dO, and dQ persistent in registers (zero inner-loop global reloads!)
    bf16x16 q_frag[8];
    bf16x16 do_frag[8];
    f32x8 dq_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (dt < d_tiles) {
            q_frag[dt]  = load_bf16x16_global(q_row_ptr, dt * 16u, D, q_valid);
            do_frag[dt] = load_bf16x16_global(do_row_ptr, dt * 16u, D, q_valid);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) {
                q_frag[dt][k] = 0;
                do_frag[dt][k] = 0;
            }
        }
        dq_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float lse_log2 = 0.0f;
    float D_val = 0.0f;
    if (q_valid) {
        u64 meta_off = (u64)h_q * T + i;
        lse_log2 = LSE[meta_off] * FA_LOG2E;
        D_val = D_buf[meta_off];
    }

    // Keep thread's fixed rel_states[i, 0..15] in 8 VGPRs (frees 4 KB LDS for sRP!)
    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (fast_fused_rel && q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * d_rel;
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            u32 u0 = 2u * w;
            u32 u1 = u0 + 1u;
            u16 v0 = (u0 < d_rel) ? rsp[u0] : 0u;
            u16 v1 = (u1 < d_rel) ? rsp[u1] : 0u;
            rs0[w] = ((u32)v0) | (((u32)v1) << 16);
        }
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            u32 u0 = 8u + 2u * w;
            u32 u1 = u0 + 1u;
            u16 v0 = (u0 < d_rel) ? rsp[u0] : 0u;
            u16 v1 = (u1 < d_rel) ? rsp[u1] : 0u;
            rs1[w] = ((u32)v0) | (((u32)v1) << 16);
        }
    }

    float drs_reg[16];
    if (has_fused_rel && d_rel_states != nullptr) {
        #pragma unroll
        for (u32 u = 0u; u < 16u; ++u) drs_reg[u] = 0.0f;
    }

    __shared__ u16 sK[FA_BWD_TILE_K][FA_D_PAD];
    __shared__ u16 sK_T[128][FA_BWD_T_PAD];
    __shared__ u16 sV[FA_BWD_TILE_K][FA_D_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BR + FA_BWD_TILE_K][16];

    u32 ranges[2][2];
    compute_kv_ranges(
        q_start, q_end, FA_BWD_TILE_K, sliding_window, pinned_prefix_len,
        &ranges[0][0], &ranges[0][1], &ranges[1][0], &ranges[1][1]
    );

    for (u32 rng = 0u; rng < 2u; ++rng) {
        u32 r_start = ranges[rng][0];
        u32 r_end = ranges[rng][1];
        for (u32 k_start = r_start; k_start < r_end; k_start += FA_BWD_TILE_K) {
            u32 k_end = (k_start + FA_BWD_TILE_K < T) ? (k_start + FA_BWD_TILE_K) : T;
            u32 tile_k_len = k_end - k_start;
            bool tile_has_rel = has_rel && (q_start < k_end + rel_extent - 1u);
            u32 dist_lo = 0u;

            // Cooperative vectorized load of sK[32][132], sK_T[128][36], and sV[32][132]
            if (fast_d128) {
                u32 col_grp = tid & 15u;
                u32 row_base = tid >> 4; // 0..15
                u32 d0 = col_grp * 8u;
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 kj = row_base + step * 16u;
                    if (kj < tile_k_len) {
                        u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                        const u32* kp = reinterpret_cast<const u32*>(K + kv_off);
                        const u32* vp = reinterpret_cast<const u32*>(V + kv_off);
                        u32* skp = reinterpret_cast<u32*>(&sK[kj][d0]);
                        u32* svp = reinterpret_cast<u32*>(&sV[kj][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            u32 kv = kp[w];
                            skp[w] = kv;
                            svp[w] = vp[w];
                            sK_T[d0 + 2u * w][kj]      = (u16)(kv & 0xffffu);
                            sK_T[d0 + 2u * w + 1u][kj] = (u16)(kv >> 16);
                        }
                    } else {
                        u32* skp = reinterpret_cast<u32*>(&sK[kj][d0]);
                        u32* svp = reinterpret_cast<u32*>(&sV[kj][d0]);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            skp[w] = 0u;
                            svp[w] = 0u;
                            sK_T[d0 + 2u * w][kj]      = 0u;
                            sK_T[d0 + 2u * w + 1u][kj] = 0u;
                        }
                    }
                }
            } else {
                u32 total_elems = FA_BWD_TILE_K * 128u;
                for (u32 idx = tid; idx < total_elems; idx += 256u) {
                    u32 kj = idx >> 7;
                    u32 d = idx & 127u;
                    if (kj < tile_k_len && d < D) {
                        u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * D + d;
                        u16 kv = K[kv_off];
                        sK[kj][d] = kv;
                        sK_T[d][kj] = kv;
                        sV[kj][d] = V[kv_off];
                    } else {
                        sK[kj][d] = 0u;
                        sK_T[d][kj] = 0u;
                        sV[kj][d] = 0u;
                    }
                }
            }

            // Coalesced cooperative load of transposed sRP[n_dist][16] for this tile's dist window
            if (tile_has_rel && fast_fused_rel) {
                dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
                u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
                if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
                u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
                u32 u = tid >> 4;
                u32 dd_lane = tid & 15u;
                if (u < d_rel) {
                    const u16* rp_row = rel_proj + (u64)u * rel_extent + dist_lo;
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = rp_row[dd];
                    }
                } else {
                    for (u32 dd = dd_lane; dd < n_dist; dd += 16u) {
                        sRP[dd][u] = 0u;
                    }
                }
            }
            __syncthreads();

            bool tile_full_unmasked =
                (k_end <= q_start) &&
                (tile_k_len == FA_BWD_TILE_K) &&
                (q_end == q_start + FA_BWD_BR) &&
                (sliding_window == 0u ||
                 k_end <= pinned_prefix_len ||
                 ((q_end - 1u) - k_start) < sliding_window);
            bool tile_full_fused_rel =
                tile_full_unmasked &&
                fast_fused_rel &&
                (((q_end - 1u) - k_start) < rel_extent);

            // 1. WMMA S = Q @ K^T and dP = dO @ V^T across both 16-key sub-tiles
            f32x8 s_sub[2], dp_sub[2];
            s_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            s_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            if (fast_d128) {
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 qf = q_frag[dt];
                    bf16x16 k0 = load_bf16x16_aligned(&sK[idx16][d_off]);
                    bf16x16 k1 = load_bf16x16_aligned(&sK[16u + idx16][d_off]);
                    s_sub[0] = wmma_bf16(k0, qf, s_sub[0]);
                    s_sub[1] = wmma_bf16(k1, qf, s_sub[1]);

                    bf16x16 dof = do_frag[dt];
                    bf16x16 v0 = load_bf16x16_aligned(&sV[idx16][d_off]);
                    bf16x16 v1 = load_bf16x16_aligned(&sV[16u + idx16][d_off]);
                    dp_sub[0] = wmma_bf16(v0, dof, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(v1, dof, dp_sub[1]);
                }
            } else {
                for (u32 dt = 0u; dt < d_tiles; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 qf = q_frag[dt];
                    bf16x16 k0 = load_bf16x16_aligned(&sK[idx16][d_off]);
                    bf16x16 k1 = load_bf16x16_aligned(&sK[16u + idx16][d_off]);
                    s_sub[0] = wmma_bf16(k0, qf, s_sub[0]);
                    s_sub[1] = wmma_bf16(k1, qf, s_sub[1]);

                    bf16x16 dof = do_frag[dt];
                    bf16x16 v0 = load_bf16x16_aligned(&sV[idx16][d_off]);
                    bf16x16 v1 = load_bf16x16_aligned(&sV[16u + idx16][d_off]);
                    dp_sub[0] = wmma_bf16(v0, dof, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(v1, dof, dp_sub[1]);
                }
            }

            // 2. Compute dS in registers (single-cycle exp2f!) + optional d_rel_logits / d_rel_states
            f32x8 ds_sub[2];
            if (tile_full_unmasked && !tile_has_rel) {
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float p_ij = exp2f(s_sub[ks][r] * scale_log2 - lse_log2);
                        ds_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                    }
                }
            } else if (tile_full_fused_rel) {
                u32 dist_base = i - k_start - dist_lo;
                bool accum_drs = (d_rel_states != nullptr);
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    u32 k_sub_off = ks * 16u;
                    #pragma unroll
                    for (u32 p = 0u; p < 4u; ++p) {
                        u32 r0 = 2u * p;
                        u32 r1 = r0 + 1u;
                        u32 kj0 = k_sub_off + half + 4u * p;
                        u32 dd0 = dist_base - kj0;
                        u32 dd1 = dd0 - 2u;
                        u32x4 rp0_a = *reinterpret_cast<const u32x4*>(&sRP[dd0][0]);
                        u32x4 rp1_a = *reinterpret_cast<const u32x4*>(&sRP[dd0][8]);
                        u32x4 rp0_b = *reinterpret_cast<const u32x4*>(&sRP[dd1][0]);
                        u32x4 rp1_b = *reinterpret_cast<const u32x4*>(&sRP[dd1][8]);
                        float sc0 = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0_a, rp1_a), FA_LOG2E, s_sub[ks][r0] * scale_log2);
                        float sc1 = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0_b, rp1_b), FA_LOG2E, s_sub[ks][r1] * scale_log2);
                        float p0 = exp2f(sc0 - lse_log2);
                        float p1 = exp2f(sc1 - lse_log2);
                        float ds0 = p0 * (dp_sub[ks][r0] - D_val);
                        float ds1 = p1 * (dp_sub[ks][r1] - D_val);
                        ds_sub[ks][r0] = ds0;
                        ds_sub[ks][r1] = ds1;
                        if (accum_drs) {
                            u32 ds_pk = ((u32)f32_to_bf16_fast(ds0)) | (((u32)f32_to_bf16_fast(ds1)) << 16);
                            accum_drs_pair_dot2(drs_reg, ds_pk, rp0_a, rp1_a, rp0_b, rp1_b);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    u32 k_sub_off = ks * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 kj = k_sub_off + half + 2u * r;
                        u32 j = k_start + kj;
                        if (q_valid && kj < tile_k_len && is_attended(i, j, sliding_window, pinned_prefix_len)) {
                            float sc = s_sub[ks][r] * scale_log2;
                            bool in_rel = false;
                            u32 dist = 0u;
                            u32x4 rp0 = {0u, 0u, 0u, 0u};
                            u32x4 rp1 = {0u, 0u, 0u, 0u};
                            if (tile_has_rel) {
                                dist = i - j;
                                if (dist < rel_extent) {
                                    in_rel = true;
                                    if (has_explicit_rel) {
                                        sc += rel_logits[((u64)h_q * T + i) * rel_extent + dist] * FA_LOG2E;
                                    } else if (fast_fused_rel) {
                                        u32 dd = dist - dist_lo;
                                        rp0 = *reinterpret_cast<const u32x4*>(&sRP[dd][0]);
                                        rp1 = *reinterpret_cast<const u32x4*>(&sRP[dd][8]);
                                        sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                                    } else {
                                        float rb = 0.0f;
                                        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * d_rel;
                                        for (u32 u = 0u; u < d_rel; ++u) {
                                            rb = fmaf(bf16_to_f32(rsp[u]), bf16_to_f32(rel_proj[(u64)u * rel_extent + dist]), rb);
                                        }
                                        sc += rb * FA_LOG2E;
                                    }
                                }
                            }
                            float p_ij = exp2f(sc - lse_log2);
                            float ds_ij = p_ij * (dp_sub[ks][r] - D_val);
                            ds_sub[ks][r] = ds_ij;

                            if (in_rel) {
                                if (has_explicit_rel && d_rel_logits != nullptr) {
                                    d_rel_logits[((u64)h_q * T + i) * rel_extent + dist] = ds_ij;
                                } else if (fast_fused_rel && d_rel_states != nullptr) {
                                    accum_drs_u32x4(drs_reg, ds_ij, rp0, rp1);
                                } else if (has_fused_rel && d_rel_states != nullptr) {
                                    for (u32 u = 0u; u < d_rel; ++u) {
                                        drs_reg[u] = fmaf(ds_ij, bf16_to_f32(rel_proj[(u64)u * rel_extent + dist]), drs_reg[u]);
                                    }
                                }
                            }
                        } else {
                            ds_sub[ks][r] = 0.0f;
                        }
                    }
                }
            }

            // 3. Exchange dS fragments via 4-shuffle Wave32 transpose
            bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(ds_sub[0], half);
            bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(ds_sub[1], half);

            // 4. WMMA dQ += dS @ K using 100% vectorized aligned LDS reads from sK_T!
            if (fast_d128) {
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 k0_t = load_bf16x16_aligned(&sK_T[d_row][0]);
                    bf16x16 k1_t = load_bf16x16_aligned(&sK_T[d_row][16]);
                    dq_frag[dt] = wmma_bf16(k0_t, ds0_bf16, dq_frag[dt]);
                    dq_frag[dt] = wmma_bf16(k1_t, ds1_bf16, dq_frag[dt]);
                }
            } else {
                for (u32 dt = 0u; dt < d_tiles; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 k0_t = load_bf16x16_aligned(&sK_T[d_row][0]);
                    bf16x16 k1_t = load_bf16x16_aligned(&sK_T[d_row][16]);
                    dq_frag[dt] = wmma_bf16(k0_t, ds0_bf16, dq_frag[dt]);
                    dq_frag[dt] = wmma_bf16(k1_t, ds1_bf16, dq_frag[dt]);
                }
            }
            __syncthreads();
        }
    }

    if (q_valid) {
        u16* dq_row = dQ + ((u64)i * H_q + h_q) * D;
        for (u32 dt = 0u; dt < d_tiles; ++dt) {
            u32 d_base = dt * 16u;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 d = d_base + half + 2u * r;
                if (d < D) {
                    dq_row[d] = f32_to_bf16(dq_frag[dt][r] * scale);
                }
            }
        }
        if (has_fused_rel && d_rel_states != nullptr) {
            for (u32 u = 0u; u < d_rel; ++u) {
                float sum_u = drs_reg[u] + __shfl_xor(drs_reg[u], 16, 32);
                if (half == 0u) {
                    d_rel_states[((u64)i * H_q + h_q) * d_rel + u] = f32_to_bf16(sum_u);
                }
            }
        }
    }
}

// ============================================================================
// 2D. Specialized Fast-Path FA2 Kernels (D=128, d_rel=16 fused, pinned_prefix=0)
//     - Compile-time IS_SWA (Global vs SWA) specialization
//     - Phase-split Global loops: pure unmasked no-rel Phase 1/2 with zero sRP/rs/drs
//       overhead and zero VGPR spills on 92%-98% of Global tiles
//     - Reduced VGPR pressure in bwd_dkv and bwd_dq (in-place s_sub/dp_sub, split WMMA)
// ============================================================================

template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_fwd_fast_impl(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    float scale
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_FWD_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_FWD_BR < T) ? (q_start + FA_FWD_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;

    u32 q_local = warp_id * 16u + idx16;
    u32 i = q_start + q_local;
    bool q_valid = (i < T);

    bf16x16 q_frag[8];
    f32x8 o_frag[8];
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * 128u;
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_reg;
    float l_reg;
    if (sink != nullptr && q_valid) {
        m_reg = sink[(u64)h_q * T + i] * FA_LOG2E;
        l_reg = 1.0f;
    } else {
        m_reg = FA_NEG_INF;
        l_reg = 0.0f;
    }

    __shared__ union {
        u32x4 _align16;
        u16 sK[FA_FWD_BC][FA_D_PAD];
        float sB[8][16][33];
    } uK;
    __shared__ __attribute__((aligned(16))) u16 sV_T[128][FA_FWD_VT_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_FWD_BR + FA_FWD_BC][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    u32 phase2_start = 0u;
    if (!IS_SWA) {
        u32 norel_limit = (q_start + 1u > rel_extent) ? (q_start + 1u - rel_extent) : 0u;
        if (norel_limit > q_start) norel_limit = q_start;
        u32 norel_k_end = (norel_limit / FA_FWD_BC) * FA_FWD_BC;
        phase2_start = norel_k_end;

        // Phase 1 (Global): Pure unmasked, no-rel tiles [0, norel_k_end)
        for (u32 k_start = 0u; k_start < norel_k_end; k_start += FA_FWD_BC) {
            u32x4 vv_buf[4];
            #pragma unroll
            for (u32 step = 0u; step < 4u; ++step) {
                u32 kj = row_base + step * 16u;
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                *reinterpret_cast<u32x4*>(&uK.sK[kj][d0]) = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv_buf[step] = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            #pragma unroll
            for (u32 step = 0u; step < 4u; ++step) {
                u32 k_pair = row_pair_base + step * 16u;
                store_transpose_u32x4_pair<FA_FWD_VT_PAD>(sV_T, vv_buf[step], d0, k_pair, half);
            }
            __syncthreads();

            f32x8 s_sub[4];
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                s_sub[ks] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                bf16x16 qf = q_frag[dt];
                u32 d_off = dt * 16u;
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    bf16x16 kf = load_bf16x16_lds(&uK.sK[ks * 16u + idx16][d_off]);
                    s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
                }
            }

            float m_local = FA_NEG_INF;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = s_sub[ks][r] * scale_log2;
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
            float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
            float m_new = fmaxf(m_reg, m_tile);
            float alpha = (m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f;

            float l_local = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float e = exp2f(s_sub[ks][r] - m_new);
                    s_sub[ks][r] = e;
                    l_local += e;
                }
            }
            float l_tile = l_local + __shfl_xor(l_local, 16, 32);
            l_reg = l_reg * alpha + l_tile;
            m_reg = m_new;

            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                o_frag[dt] *= alpha;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 pf = f32x8_to_bf16x16_interleaved(s_sub[ks], half);
                u32 k_off = ks * 16u;
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 vf = load_bf16x16_lds(&sV_T[d_row][k_off]);
                    o_frag[dt] = wmma_bf16(vf, pf, o_frag[dt]);
                }
            }
            __syncthreads();
        }
    } else {
        u32 win_min = (q_start >= sliding_window - 1u) ? (q_start - (sliding_window - 1u)) : 0u;
        phase2_start = (win_min / FA_FWD_BC) * FA_FWD_BC;
    }

    // Keep thread's raw BF16 rel_states[i, 0..15] in 8 VGPRs for native v_dot2_f32_bf16
    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    // Phase 2 (Global rel/boundary) or full SWA loop
    for (u32 k_start = phase2_start; k_start < q_end; k_start += FA_FWD_BC) {
        u32 k_end = (k_start + FA_FWD_BC < T) ? (k_start + FA_FWD_BC) : T;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        u32x4 vv_buf[4];
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 kj = row_base + step * 16u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&uK.sK[kj][d0]) = kv4;
            vv_buf[step] = vv4;
        }
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 k_pair = row_pair_base + step * 16u;
            store_transpose_u32x4_pair<FA_FWD_VT_PAD>(sV_T, vv_buf[step], d0, k_pair, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_start >= k_end) ? (q_start - k_end) : 0u;
            u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        f32x8 s_sub[4];
        #pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            s_sub[ks] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            bf16x16 qf = q_frag[dt];
            u32 d_off = dt * 16u;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 kf = load_bf16x16_lds(&uK.sK[ks * 16u + idx16][d_off]);
                s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
            }
        }

        bool tile_full_unmasked =
            (k_end <= q_start) &&
            (tile_k_len == FA_FWD_BC) &&
            (!IS_SWA || ((q_end - 1u) - k_start) < sliding_window);
        bool tile_full_fused_rel =
            tile_full_unmasked &&
            (q_end == q_start + FA_FWD_BR) &&
            (((q_end - 1u) - k_start) < rel_extent);

        float m_local = FA_NEG_INF;
        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = s_sub[ks][r] * scale_log2;
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
        } else if (tile_full_fused_rel) {
            // Toeplitz-WMMA relative bias: 5 WMMAs (40 cycles) replace 256 scalar v_dot2 + 64 ds_load_b128!
            __syncthreads();
            union { u32x4 v[2]; bf16x16 f; } rs_u;
            rs_u.v[0] = rs0;
            rs_u.v[1] = rs1;
            const bf16x16 rs_frag = rs_u.f;
            const u32 dd_base = warp_id * 16u;
            const f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            {
                bf16x16 rp4 = read_srp_bf16x16_swizzled(sRP, dd_base + 64u + idx16);
                f32x8 b4 = wmma_bf16(rp4, rs_frag, z8);
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) {
                    uK.sB[warp_id][idx16][half + 2u * k] = b4[k];
                }
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                u32 ch = 3u - ks;
                u32 slot_off = (ch & 1u) << 4;
                bf16x16 rp_ch = read_srp_bf16x16_swizzled(sRP, dd_base + ch * 16u + idx16);
                f32x8 b_ch = wmma_bf16(rp_ch, rs_frag, z8);
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) {
                    uK.sB[warp_id][idx16][slot_off + half + 2u * k] = b_ch[k];
                }
                asm volatile("" ::: "memory");
                u32 t_base = 64u + idx16 - (ks * 16u + half);
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float rb = uK.sB[warp_id][idx16][(t_base - 2u * r) & 31u];
                    float v = fmaf(rb, FA_LOG2E, s_sub[ks][r] * scale_log2);
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
                asm volatile("" ::: "memory");
            }
        } else {
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = ks * 16u + half + 2u * r;
                    u32 j = k_start + kj;
                    bool att = q_valid && (kj < tile_k_len) && (j <= i) && (!IS_SWA || (i - j) < sliding_window);
                    if (att) {
                        float v = s_sub[ks][r] * scale_log2;
                        if (tile_has_rel) {
                            u32 dist = i - j;
                            if (dist < rel_extent) {
                                u32 dd = dist - dist_lo;
                                u32x4 rp0, rp1;
                                read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, v);
                            }
                        }
                        s_sub[ks][r] = v;
                        m_local = fmaxf(m_local, v);
                    } else {
                        s_sub[ks][r] = FA_NEG_INF;
                    }
                }
            }
        }

        float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
        bool row_active = (m_tile > (FA_NEG_INF * 0.5f));
        if (__any(row_active)) {
            float m_new = row_active ? fmaxf(m_reg, m_tile) : m_reg;
            float alpha = row_active
                ? ((m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f)
                : 1.0f;
            float l_local = 0.0f;

            if (tile_full_unmasked && (!tile_has_rel || tile_full_fused_rel)) {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float e = row_active ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                        s_sub[ks][r] = e;
                        l_local += e;
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float e = (row_active && s_sub[ks][r] > (FA_NEG_INF * 0.5f))
                            ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                        s_sub[ks][r] = e;
                        l_local += e;
                    }
                }
            }

            float l_tile = l_local + __shfl_xor(l_local, 16, 32);
            if (row_active) {
                l_reg = l_reg * alpha + l_tile;
                m_reg = m_new;
            }

            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                o_frag[dt] *= alpha;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 pf = f32x8_to_bf16x16_interleaved(s_sub[ks], half);
                u32 k_off = ks * 16u;
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 vf = load_bf16x16_lds(&sV_T[d_row][k_off]);
                    o_frag[dt] = wmma_bf16(vf, pf, o_frag[dt]);
                }
            }
        }
        __syncthreads();
    }

    {
        float inv_l = (q_valid && l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        u16* o_row_ptr = O + ((u64)i * H_q + h_q) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(o_row_ptr, dt * 16u, o_frag[dt], inv_l, half, q_valid);
        }
        if (q_valid && half == 0u && LSE != nullptr) {
            LSE[(u64)h_q * T + i] = m_reg * FA_LN2 + logf(l_reg);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_fwd_global_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_fwd_fast_impl<false>(Q, K, V, rel_states, rel_proj, sink, O, LSE, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_fwd_swa_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_fwd_fast_impl<true>(Q, K, V, rel_states, rel_proj, sink, O, LSE, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_bwd_dkv_fast_impl(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dK,
    u16* __restrict__ dV,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    float scale
) {
    u32 h_kv = blockIdx.x;
    u32 k_blk = blockIdx.y;
    if (h_kv >= H_kv) return;

    u32 k_start = k_blk * FA_BWD_BC;
    if (k_start >= T) return;
    u32 k_end = (k_start + FA_BWD_BC < T) ? (k_start + FA_BWD_BC) : T;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    u32 gqa_ratio = H_q / H_kv;
    const float scale_log2 = scale * FA_LOG2E;

    u32 j = k_start + warp_id * 16u + idx16;
    bool k_valid = (j < T);
    const u16* k_row_ptr = K + ((u64)j * H_kv + h_kv) * 128u;
    const u16* v_row_ptr = V + ((u64)j * H_kv + h_kv) * 128u;

    bf16x16 k_frag[8];
    f32x8 dk_frag[8];
    f32x8 dv_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (k_valid) {
            k_frag[dt] = load_bf16x16_gmem(k_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) k_frag[dt][k] = 0;
        }
        dk_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dv_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    __shared__ union {
        u32x4 _align16;
        struct {
            u16 sQ[FA_BWD_TILE_K][FA_D_PAD];
            u16 sdO[FA_BWD_TILE_K][FA_D_PAD];
        } qdo;
        float sB[8][16][33];
    } uQDO;
    __shared__ __attribute__((aligned(16))) u16 sQ_T[128][FA_BWD_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sdO_T[128][FA_BWD_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BC + FA_BWD_TILE_K][16];
    // Total LDS = 43,008 B (42.0 KiB exact -> 3 WGs/WGP = 24 waves/WGP on gfx1100!):
    //   - sB[8][16][33] (16,896 B) unioned over dead sQ + sdO (17,408 B) after Phase-A WMMAs
    //   - {neg_lse_log2[qi], D[qi]} packed as f32x2 in unused 16B-aligned sQ_T[qi][32..35]
    //   - sRS[qi][0..7]  packed in unused 16B-aligned padding sQ_T[32 + qi][32..39]
    //   - sRS[qi][8..15] packed in unused 16B-aligned padding sdO_T[32 + qi][32..39]

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    u32 q_tile_start = k_start; // FA_BWD_BC (128) is a multiple of FA_BWD_TILE_K (32)
    u32 q_limit;
    u32 phase1_q_end;
    u32 phase2_full_end = 0u;
    if (!IS_SWA) {
        q_limit = T;
        u32 rel_q_limit = k_end + rel_extent - 1u;
        phase1_q_end = ((rel_q_limit + FA_BWD_TILE_K - 1u) / FA_BWD_TILE_K) * FA_BWD_TILE_K;
        if (phase1_q_end > T) phase1_q_end = T;
        phase2_full_end = (T / FA_BWD_TILE_K) * FA_BWD_TILE_K;
        if (phase2_full_end < phase1_q_end) phase2_full_end = phase1_q_end;
    } else {
        u32 max_q = k_end + sliding_window - 1u;
        q_limit = (max_q < T) ? max_q : T;
        phase1_q_end = q_limit;
    }

    for (u32 h_g = 0u; h_g < gqa_ratio; ++h_g) {
        u32 h_q = h_kv * gqa_ratio + h_g;

        // Phase 1: Rel-Active + causal/window boundary tiles
        for (u32 q_start = q_tile_start; q_start < phase1_q_end; q_start += FA_BWD_TILE_K) {
            u32 q_end = (q_start + FA_BWD_TILE_K < T) ? (q_start + FA_BWD_TILE_K) : T;
            u32 tile_q_len = q_end - q_start;
            bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
            u32 dist_lo = 0u;

            u32x4 qv_buf[2];
            u32x4 dov_buf[2];
            #pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 qi = row_base + step * 16u;
                u32x4 qv4 = {0u, 0u, 0u, 0u};
                u32x4 dov4 = {0u, 0u, 0u, 0u};
                if (qi < tile_q_len) {
                    u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + d0;
                    qv4 = *reinterpret_cast<const u32x4*>(Q + q_off);
                    dov4 = *reinterpret_cast<const u32x4*>(dO + q_off);
                }
                *reinterpret_cast<u32x4*>(&uQDO.qdo.sQ[qi][d0]) = qv4;
                *reinterpret_cast<u32x4*>(&uQDO.qdo.sdO[qi][d0]) = dov4;
                qv_buf[step] = qv4;
                dov_buf[step] = dov4;
            }
            #pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 q_pair = row_pair_base + step * 16u;
                store_transpose_u32x4_pair<FA_BWD_T_PAD>(sQ_T, qv_buf[step], d0, q_pair, half);
                store_transpose_u32x4_pair<FA_BWD_T_PAD>(sdO_T, dov_buf[step], d0, q_pair, half);
            }

            if (tid < FA_BWD_TILE_K) {
                f32x2 md = {0.0f, 0.0f};
                if (tid < tile_q_len) {
                    u64 meta_off = (u64)h_q * T + (q_start + tid);
                    md[0] = -LSE[meta_off] * FA_LOG2E;
                    md[1] = D_buf[meta_off];
                }
                *reinterpret_cast<f32x2*>(&sQ_T[tid][32]) = md;
            }
            if (tile_has_rel) {
                if (tid < FA_BWD_TILE_K) {
                    u32x4 rs0 = {0u, 0u, 0u, 0u};
                    u32x4 rs1 = {0u, 0u, 0u, 0u};
                    if (tid < tile_q_len) {
                        const u16* rsp = rel_states + ((u64)(q_start + tid) * H_q + h_q) * 16u;
                        rs0 = *reinterpret_cast<const u32x4*>(rsp);
                        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
                    }
                    *reinterpret_cast<u32x4*>(&sQ_T[32u + tid][32])  = rs0;
                    *reinterpret_cast<u32x4*>(&sdO_T[32u + tid][32]) = rs1;
                }
                dist_lo = (q_start >= k_end) ? (q_start - k_end) : 0u;
                u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
                if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
                u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
                load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
            }
            __syncthreads();

            bool tile_full_unmasked =
                (k_end <= q_start) &&
                (tile_q_len == FA_BWD_TILE_K) &&
                (k_end == k_start + FA_BWD_BC) &&
                (!IS_SWA || ((q_end - 1u) - k_start) < sliding_window);
            bool tile_full_fused_rel =
                tile_full_unmasked &&
                (((q_end - 1u) - k_start) < rel_extent);

            f32x8 s_sub[2];
            f32x8 dp_sub[2];
            s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            // Software-pipeline V global/L1 load by 1 stage across Q@K^T & dO@V^T WMMAs!
            bf16x16 vf_cur;
            if (k_valid) {
                vf_cur = load_bf16x16_gmem(v_row_ptr);
            } else {
                #pragma unroll
                for (u32 k = 0u; k < 16u; ++k) vf_cur[k] = 0;
            }
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_off = dt * 16u;
                bf16x16 kf = k_frag[dt];
                s_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[idx16][d_off]), kf, s_sub[0]);
                s_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[16u + idx16][d_off]), kf, s_sub[1]);
                bf16x16 vf_next;
                if (dt < 7u) {
                    if (k_valid) {
                        vf_next = load_bf16x16_gmem(v_row_ptr + (dt + 1u) * 16u);
                    } else {
                        #pragma unroll
                        for (u32 k = 0u; k < 16u; ++k) vf_next[k] = 0;
                    }
                }
                dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[idx16][d_off]), vf_cur, dp_sub[0]);
                dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[16u + idx16][d_off]), vf_cur, dp_sub[1]);
                if (dt < 7u) {
                    vf_cur = vf_next;
                }
            }

            // Overwrite s_sub in-place with P and dp_sub in-place with dS (saves 32 VGPRs!)
            if (tile_full_unmasked && !tile_has_rel) {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                        float p_ij = exp2f(fmaf(s_sub[qs][r], scale_log2, md[0]));
                        s_sub[qs][r] = p_ij;
                        dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                    }
                }
            } else if (tile_full_fused_rel) {
                // Toeplitz-WMMA relative bias: 4 WMMAs (32 cycles) replace 128 scalar v_dot2 + 64 ds_load_b128!
                __syncthreads();
                const u32 dd_warp = (7u - warp_id) * 16u;
                const f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    u32 qi_load = q_sub_off + idx16;
                    union { u32x4 v[2]; bf16x16 f; } rs_u;
                    rs_u.v[0] = *reinterpret_cast<const u32x4*>(&sQ_T[32u + qi_load][32]);
                    rs_u.v[1] = *reinterpret_cast<const u32x4*>(&sdO_T[32u + qi_load][32]);
                    bf16x16 rs_frag = rs_u.f;

                    u32 dd_qs = dd_warp + q_sub_off;
                    {
                        bf16x16 rp0 = read_srp_bf16x16_swizzled(sRP, dd_qs + idx16);
                        f32x8 b0 = wmma_bf16(rp0, rs_frag, z8);
                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            uQDO.sB[warp_id][idx16][half + 2u * k] = b0[k];
                        }
                    }
                    {
                        bf16x16 rp1 = read_srp_bf16x16_swizzled(sRP, dd_qs + 16u + idx16);
                        f32x8 b1 = wmma_bf16(rp1, rs_frag, z8);
                        #pragma unroll
                        for (u32 k = 0u; k < 8u; ++k) {
                            uQDO.sB[warp_id][idx16][16u + half + 2u * k] = b1[k];
                        }
                    }
                    asm volatile("" ::: "memory");

                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi_loc = half + 2u * r;
                        u32 qi = q_sub_off + qi_loc;
                        f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                        float rb = uQDO.sB[warp_id][qi_loc][16u + qi_loc - idx16];
                        float sc = fmaf(rb, FA_LOG2E, fmaf(s_sub[qs][r], scale_log2, md[0]));
                        float p_ij = exp2f(sc);
                        s_sub[qs][r] = p_ij;
                        dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                    }
                    asm volatile("" ::: "memory");
                }
            } else {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        u32 i = q_start + qi;
                        bool att = k_valid && (qi < tile_q_len) && (j <= i) && (!IS_SWA || (i - j) < sliding_window);
                        if (att) {
                            f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                            float sc = fmaf(s_sub[qs][r], scale_log2, md[0]);
                            if (tile_has_rel) {
                                u32 dist = i - j;
                                if (dist < rel_extent) {
                                    u32 dd = dist - dist_lo;
                                    u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sQ_T[32u + qi][32]);
                                    u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sdO_T[32u + qi][32]);
                                    u32x4 rp0, rp1;
                                    read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                    sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                                }
                            }
                            float p_ij = exp2f(sc);
                            s_sub[qs][r] = p_ij;
                            dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                        } else {
                            s_sub[qs][r] = 0.0f;
                            dp_sub[qs][r] = 0.0f;
                        }
                    }
                }
            }

            // Sequential fragment transpose + WMMA keeps peak VGPRs low (zero spills!)
            {
                bf16x16 p0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][0]), p0_bf16, dv_frag[dt]);
                }
                bf16x16 p1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][16]), p1_bf16, dv_frag[dt]);
                }
                bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[0], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][0]), ds0_bf16, dk_frag[dt]);
                }
                bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[1], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][16]), ds1_bf16, dk_frag[dt]);
                }
            }
            __syncthreads();
        }

        // Phase 2 (Global only): Pure unmasked, no-rel, full 32-row Q tiles [phase1_q_end, phase2_full_end)
        if (!IS_SWA) {
            for (u32 q_start = phase1_q_end; q_start < phase2_full_end; q_start += FA_BWD_TILE_K) {
                u32x4 qv_buf[2];
                u32x4 dov_buf[2];
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 qi = row_base + step * 16u;
                    u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + d0;
                    u32x4 qv4 = *reinterpret_cast<const u32x4*>(Q + q_off);
                    u32x4 dov4 = *reinterpret_cast<const u32x4*>(dO + q_off);
                    *reinterpret_cast<u32x4*>(&uQDO.qdo.sQ[qi][d0]) = qv4;
                    *reinterpret_cast<u32x4*>(&uQDO.qdo.sdO[qi][d0]) = dov4;
                    qv_buf[step] = qv4;
                    dov_buf[step] = dov4;
                }
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 q_pair = row_pair_base + step * 16u;
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sQ_T, qv_buf[step], d0, q_pair, half);
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sdO_T, dov_buf[step], d0, q_pair, half);
                }
                if (tid < FA_BWD_TILE_K) {
                    u64 meta_off = (u64)h_q * T + (q_start + tid);
                    f32x2 md = {-LSE[meta_off] * FA_LOG2E, D_buf[meta_off]};
                    *reinterpret_cast<f32x2*>(&sQ_T[tid][32]) = md;
                }
                __syncthreads();

                f32x8 s_sub[2];
                f32x8 dp_sub[2];
                s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                bf16x16 vf_cur = load_bf16x16_gmem(v_row_ptr);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 kf = k_frag[dt];
                    s_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[idx16][d_off]), kf, s_sub[0]);
                    s_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[16u + idx16][d_off]), kf, s_sub[1]);
                    bf16x16 vf_next;
                    if (dt < 7u) {
                        vf_next = load_bf16x16_gmem(v_row_ptr + (dt + 1u) * 16u);
                    }
                    dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[idx16][d_off]), vf_cur, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[16u + idx16][d_off]), vf_cur, dp_sub[1]);
                    if (dt < 7u) {
                        vf_cur = vf_next;
                    }
                }

                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                        float p_ij = exp2f(fmaf(s_sub[qs][r], scale_log2, md[0]));
                        s_sub[qs][r] = p_ij;
                        dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                    }
                }

                {
                    bf16x16 p0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][0]), p0_bf16, dv_frag[dt]);
                    }
                    bf16x16 p1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][16]), p1_bf16, dv_frag[dt]);
                    }
                    bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[0], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][0]), ds0_bf16, dk_frag[dt]);
                    }
                    bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[1], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][16]), ds1_bf16, dk_frag[dt]);
                    }
                }
                __syncthreads();
            }

            // Phase 3 (Global tail if T % 32 != 0): single partial no-rel tile
            if (phase2_full_end < T) {
                u32 q_start = phase2_full_end;
                u32 tile_q_len = T - q_start;
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 qi = row_base + step * 16u;
                    u32 q_pair = row_pair_base + step * 16u;
                    u32x4 qv4 = {0u, 0u, 0u, 0u};
                    u32x4 dov4 = {0u, 0u, 0u, 0u};
                    if (qi < tile_q_len) {
                        u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + d0;
                        qv4 = *reinterpret_cast<const u32x4*>(Q + q_off);
                        dov4 = *reinterpret_cast<const u32x4*>(dO + q_off);
                    }
                    *reinterpret_cast<u32x4*>(&uQDO.qdo.sQ[qi][d0]) = qv4;
                    *reinterpret_cast<u32x4*>(&uQDO.qdo.sdO[qi][d0]) = dov4;
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sQ_T, qv4, d0, q_pair, half);
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sdO_T, dov4, d0, q_pair, half);
                }
                if (tid < FA_BWD_TILE_K) {
                    f32x2 md = {0.0f, 0.0f};
                    if (tid < tile_q_len) {
                        u64 meta_off = (u64)h_q * T + (q_start + tid);
                        md[0] = -LSE[meta_off] * FA_LOG2E;
                        md[1] = D_buf[meta_off];
                    }
                    *reinterpret_cast<f32x2*>(&sQ_T[tid][32]) = md;
                }
                __syncthreads();

                f32x8 s_sub[2];
                f32x8 dp_sub[2];
                s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 vf;
                    if (k_valid) {
                        vf = load_bf16x16_gmem(v_row_ptr + d_off);
                    } else {
                        #pragma unroll
                        for (u32 k = 0u; k < 16u; ++k) vf[k] = 0;
                    }
                    bf16x16 kf = k_frag[dt];
                    s_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[idx16][d_off]), kf, s_sub[0]);
                    s_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[16u + idx16][d_off]), kf, s_sub[1]);
                    dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[idx16][d_off]), vf, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[16u + idx16][d_off]), vf, dp_sub[1]);
                }

                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        if (k_valid && qi < tile_q_len) {
                            f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                            float p_ij = exp2f(fmaf(s_sub[qs][r], scale_log2, md[0]));
                            s_sub[qs][r] = p_ij;
                            dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                        } else {
                            s_sub[qs][r] = 0.0f;
                            dp_sub[qs][r] = 0.0f;
                        }
                    }
                }

                {
                    bf16x16 p0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][0]), p0_bf16, dv_frag[dt]);
                    }
                    bf16x16 p1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][16]), p1_bf16, dv_frag[dt]);
                    }
                    bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[0], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][0]), ds0_bf16, dk_frag[dt]);
                    }
                    bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[1], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][16]), ds1_bf16, dk_frag[dt]);
                    }
                }
                __syncthreads();
            }
        }
    }

    {
        u16* dk_row = dK + ((u64)j * H_kv + h_kv) * 128u;
        u16* dv_row = dV + ((u64)j * H_kv + h_kv) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(dk_row, dt * 16u, dk_frag[dt], scale, half, k_valid);
            store_bf16x16_row_vec(dv_row, dt * 16u, dv_frag[dt], 1.0f, half, k_valid);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dkv_global_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dK,
    u16* __restrict__ dV,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_bwd_dkv_fast_impl<false>(Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dK, dV, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dkv_swa_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dK,
    u16* __restrict__ dV,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_bwd_dkv_fast_impl<true>(Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dK, dV, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_bwd_dq_fast_impl(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ,
    u16* __restrict__ d_rel_states,
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    float scale
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_BWD_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_BWD_BR < T) ? (q_start + FA_BWD_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;

    u32 q_local = warp_id * 16u + idx16;
    u32 i = q_start + q_local;
    bool q_valid = (i < T);
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * 128u;
    const u16* do_row_ptr = dO + ((u64)i * H_q + h_q) * 128u;

    bf16x16 q_frag[8];
    f32x8 dq_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) {
                q_frag[dt][k] = 0;
            }
        }
        dq_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float neg_lse_log2 = 0.0f;
    float D_val = 0.0f;
    if (q_valid) {
        u64 meta_off = (u64)h_q * T + i;
        neg_lse_log2 = -LSE[meta_off] * FA_LOG2E;
        D_val = D_buf[meta_off];
    }

    __shared__ union {
        u32x4 _align16;
        struct {
            u16 sK[FA_BWD_TILE_K][FA_D_PAD];
            u16 sV[FA_BWD_TILE_K][FA_D_PAD];
        } kv;
        float sB[8][16][33];
        u16   sDS[8][16][48];
    } uKV;
    __shared__ __attribute__((aligned(16))) u16 sK_T[128][FA_BWD_T_PAD];
    // Total LDS = 17408 + 10240 + 5120 = 32,768 B (32.0 KiB exact -> 4 WGs/WGP = 2 WGs/CU on gfx1100!)
    // sB[8][16][33] (16,896 B) & sDS[8][16][48] (12,288 B) unioned over dead sK+sV (17,408 B) after Phase-A WMMAs!
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BR + FA_BWD_TILE_K][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    u32 phase2_start = 0u;
    if (!IS_SWA) {
        u32 norel_limit = (q_start + 1u > rel_extent) ? (q_start + 1u - rel_extent) : 0u;
        if (norel_limit > q_start) norel_limit = q_start;
        u32 norel_k_end = (norel_limit / FA_BWD_TILE_K) * FA_BWD_TILE_K;
        phase2_start = norel_k_end;

        // Phase 1 (Global): Pure unmasked, no-rel tiles [0, norel_k_end)
        // rs and drs_frag are NOT live here -> keep do_frag[8] in registers with zero spills!
        if (norel_k_end > 0u) {
            bf16x16 do_frag[8];
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                if (q_valid) {
                    do_frag[dt] = load_bf16x16_gmem(do_row_ptr + dt * 16u);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) do_frag[dt][k] = 0;
                }
            }

            for (u32 k_start = 0u; k_start < norel_k_end; k_start += FA_BWD_TILE_K) {
                u32x4 kv_buf[2];
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 kj = row_base + step * 16u;
                    u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
                    *reinterpret_cast<u32x4*>(&uKV.kv.sK[kj][d0]) = kv4;
                    *reinterpret_cast<u32x4*>(&uKV.kv.sV[kj][d0]) = vv4;
                    kv_buf[step] = kv4;
                }
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 k_pair = row_pair_base + step * 16u;
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sK_T, kv_buf[step], d0, k_pair, half);
                }
                __syncthreads();

                f32x8 s_sub[2];
                f32x8 dp_sub[2];
                s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 qf = q_frag[dt];
                    s_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[idx16][d_off]), qf, s_sub[0]);
                    s_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[16u + idx16][d_off]), qf, s_sub[1]);
                    bf16x16 dof = do_frag[dt];
                    dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[idx16][d_off]), dof, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[16u + idx16][d_off]), dof, dp_sub[1]);
                }

                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float p_ij = exp2f(fmaf(s_sub[ks][r], scale_log2, neg_lse_log2));
                        s_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                    }
                }

                {
                    bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][0]), ds0_bf16, dq_frag[dt]);
                    }
                    bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
                    #pragma unroll
                    for (u32 dt = 0u; dt < 8u; ++dt) {
                        u32 d_row = dt * 16u + idx16;
                        dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][16]), ds1_bf16, dq_frag[dt]);
                    }
                }
                __syncthreads();
            }
        }
    } else {
        u32 win_min = (q_start >= sliding_window - 1u) ? (q_start - (sliding_window - 1u)) : 0u;
        phase2_start = (win_min / FA_BWD_TILE_K) * FA_BWD_TILE_K;
    }

    // Keep thread's raw BF16 rel_states[i, 0..15] in 8 VGPRs for native v_dot2_f32_bf16
    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    f32x8 drs_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool accum_drs = (d_rel_states != nullptr);
    const bool rp_aligned16 = ((((u64)rel_proj) & 15u) == 0u) && ((rel_extent & 7u) == 0u);

    // Phase 2 (Global rel/boundary) or full SWA loop
    for (u32 k_start = phase2_start; k_start < q_end; k_start += FA_BWD_TILE_K) {
        u32 k_end = (k_start + FA_BWD_TILE_K < T) ? (k_start + FA_BWD_TILE_K) : T;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        u32x4 kv_buf[2];
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 kj = row_base + step * 16u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&uKV.kv.sK[kj][d0]) = kv4;
            *reinterpret_cast<u32x4*>(&uKV.kv.sV[kj][d0]) = vv4;
            kv_buf[step] = kv4;
        }
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 k_pair = row_pair_base + step * 16u;
            store_transpose_u32x4_pair<FA_BWD_T_PAD>(sK_T, kv_buf[step], d0, k_pair, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_start >= k_end) ? (q_start - k_end) : 0u;
            u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        bool tile_full_unmasked =
            (k_end <= q_start) &&
            (tile_k_len == FA_BWD_TILE_K) &&
            (q_end == q_start + FA_BWD_BR) &&
            (!IS_SWA || ((q_end - 1u) - k_start) < sliding_window);
        bool tile_full_fused_rel =
            tile_full_unmasked &&
            (((q_end - 1u) - k_start) < rel_extent);

        f32x8 s_sub[2];
        f32x8 dp_sub[2];
        s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        bf16x16 dof_cur;
        if (q_valid) {
            dof_cur = load_bf16x16_gmem(do_row_ptr);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) dof_cur[k] = 0;
        }
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            u32 d_off = dt * 16u;
            bf16x16 qf = q_frag[dt];
            s_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[idx16][d_off]), qf, s_sub[0]);
            s_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[16u + idx16][d_off]), qf, s_sub[1]);
            bf16x16 dof_next;
            if (dt < 7u) {
                if (q_valid) {
                    dof_next = load_bf16x16_gmem(do_row_ptr + (dt + 1u) * 16u);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) dof_next[k] = 0;
                }
            }
            dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[idx16][d_off]), dof_cur, dp_sub[0]);
            dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[16u + idx16][d_off]), dof_cur, dp_sub[1]);
            if (dt < 7u) {
                dof_cur = dof_next;
            }
        }

        // Overwrite s_sub in-place with dS (saves 16 VGPRs!)
        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float p_ij = exp2f(fmaf(s_sub[ks][r], scale_log2, neg_lse_log2));
                    s_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                }
            }
        } else if (tile_full_fused_rel) {
            // Toeplitz-WMMA for BOTH rel_bias (3 WMMAs) AND d_rel_states (3 WMMAs)!
            // Replaces 256 scalar v_dot2 + 128 bit-packs + 32 ds_load_b128 with 6 hardware WMMAs!
            __syncthreads();
            union { u32x4 v[2]; bf16x16 f; } rs_u;
            rs_u.v[0] = rs0;
            rs_u.v[1] = rs1;
            const bf16x16 rs_frag = rs_u.f;
            const u32 dd_base = warp_id * 16u;
            const f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            {
                bf16x16 rp2 = read_srp_bf16x16_swizzled(sRP, dd_base + 32u + idx16);
                f32x8 b2 = wmma_bf16(rp2, rs_frag, z8);
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) {
                    uKV.sB[warp_id][idx16][half + 2u * k] = b2[k];
                }
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 ch = 1u - ks;
                u32 slot_off = (ch & 1u) << 4;
                bf16x16 rp_ch = read_srp_bf16x16_swizzled(sRP, dd_base + ch * 16u + idx16);
                f32x8 b_ch = wmma_bf16(rp_ch, rs_frag, z8);
                #pragma unroll
                for (u32 k = 0u; k < 8u; ++k) {
                    uKV.sB[warp_id][idx16][slot_off + half + 2u * k] = b_ch[k];
                }
                asm volatile("" ::: "memory");
                u32 t_base = 32u + idx16 - (ks * 16u + half);
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float rb = uKV.sB[warp_id][idx16][(t_base - 2u * r) & 31u];
                    float sc = fmaf(rb, FA_LOG2E, fmaf(s_sub[ks][r], scale_log2, neg_lse_log2));
                    float p_ij = exp2f(sc);
                    s_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                }
                asm volatile("" ::: "memory");
            }
            // Wait for ALL 8 warps to finish reading uKV.sB before aliasing into uKV.sDS!
            __syncthreads();
            if (accum_drs) {
                u32x4 z4 = {0u, 0u, 0u, 0u};
                u32x4* ds4 = reinterpret_cast<u32x4*>(&uKV.sDS[warp_id][0][0]);
                ds4[lane]       = z4;
                ds4[lane + 32u] = z4;
                ds4[lane + 64u] = z4;
                asm volatile("" ::: "memory");
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    u32 t_base = 32u + idx16 - (ks * 16u + half);
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        uKV.sDS[warp_id][idx16][t_base - 2u * r] = f32_to_bf16_fast(s_sub[ks][r]);
                    }
                }
                asm volatile("" ::: "memory");
                const u32 d_base_w = dist_lo + dd_base;
                const u16* rp_row = rel_proj + (u64)idx16 * rel_extent + d_base_w;
                #pragma unroll
                for (u32 ch = 0u; ch < 3u; ++ch) {
                    bf16x16 ds_f = load_bf16x16_lds(&uKV.sDS[warp_id][idx16][ch * 16u]);
                    bf16x16 rp_u;
                    if (rp_aligned16) {
                        rp_u = load_bf16x16_gmem(rp_row + ch * 16u);
                    } else {
                        #pragma unroll
                        for (u32 k = 0u; k < 16u; ++k) {
                            rp_u[k] = (short)rp_row[ch * 16u + k];
                        }
                    }
                    drs_frag = wmma_bf16(rp_u, ds_f, drs_frag);
                }
            }
        } else {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 k_sub_off = ks * 16u;
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = k_sub_off + half + 2u * r;
                    u32 j = k_start + kj;
                    bool att = q_valid && (kj < tile_k_len) && (j <= i) && (!IS_SWA || (i - j) < sliding_window);
                    float ds_ij = 0.0f;
                    u32 dd_self = 0xFFFFFFFFu;
                    u32x4 rp0 = {0u, 0u, 0u, 0u};
                    u32x4 rp1 = {0u, 0u, 0u, 0u};
                    if (att) {
                        float sc = fmaf(s_sub[ks][r], scale_log2, neg_lse_log2);
                        if (tile_has_rel) {
                            u32 dist = i - j;
                            if (dist < rel_extent) {
                                dd_self = dist - dist_lo;
                                read_srp_swizzled(sRP, dd_self, &rp0, &rp1);
                                sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                            }
                        }
                        float p_ij = exp2f(sc);
                        ds_ij = p_ij * (dp_sub[ks][r] - D_val);
                    }
                    s_sub[ks][r] = ds_ij;
                    if (tile_has_rel && accum_drs) {
                        float ds_other = __shfl_xor(ds_ij, 16, 32);
                        u32 dd_other = __shfl_xor(dd_self, 16, 32);
                        if (dd_self != 0xFFFFFFFFu) {
                            #pragma unroll
                            for (u32 w = 0u; w < 4u; ++w) {
                                u32 bv0 = rp0[w];
                                u32 bv1 = rp1[w];
                                float v0 = (half == 0u) ? __uint_as_float(bv0 << 16) : __uint_as_float(bv0 & 0xffff0000u);
                                float v1 = (half == 0u) ? __uint_as_float(bv1 << 16) : __uint_as_float(bv1 & 0xffff0000u);
                                drs_frag[w]      = fmaf(ds_ij, v0, drs_frag[w]);
                                drs_frag[w + 4u] = fmaf(ds_ij, v1, drs_frag[w + 4u]);
                            }
                        }
                        if (dd_other != 0xFFFFFFFFu) {
                            u32x4 orp0, orp1;
                            read_srp_swizzled(sRP, dd_other, &orp0, &orp1);
                            #pragma unroll
                            for (u32 w = 0u; w < 4u; ++w) {
                                u32 bv0 = orp0[w];
                                u32 bv1 = orp1[w];
                                float v0 = (half == 0u) ? __uint_as_float(bv0 << 16) : __uint_as_float(bv0 & 0xffff0000u);
                                float v1 = (half == 0u) ? __uint_as_float(bv1 << 16) : __uint_as_float(bv1 & 0xffff0000u);
                                drs_frag[w]      = fmaf(ds_other, v0, drs_frag[w]);
                                drs_frag[w + 4u] = fmaf(ds_other, v1, drs_frag[w + 4u]);
                            }
                        }
                    }
                }
            }
        }

        {
            bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][0]), ds0_bf16, dq_frag[dt]);
            }
            bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][16]), ds1_bf16, dq_frag[dt]);
            }
        }
        __syncthreads();
    }

    {
        u16* dq_row = dQ + ((u64)i * H_q + h_q) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(dq_row, dt * 16u, dq_frag[dt], scale, half, q_valid);
        }
        if (accum_drs) {
            u16* drs_row = d_rel_states + ((u64)i * H_q + h_q) * 16u;
            store_bf16x16_row_vec(drs_row, 0u, drs_frag, 1.0f, half, q_valid);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dq_global_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ,
    u16* __restrict__ d_rel_states,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_bwd_dq_fast_impl<false>(Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dQ, d_rel_states, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dq_swa_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ,
    u16* __restrict__ d_rel_states,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, float scale
) {
    flash_attn_inkling_bwd_dq_fast_impl<true>(Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dQ, d_rel_states, T, H_q, H_kv, rel_extent, sliding_window, scale);
}

// ============================================================================
// 2E. High-Occupancy Small-T (T <= 512, pure causal, D=128, d_rel=16 fused)
//     RDNA3 WMMA FlashAttention-2 Forward + Backward Kernels:
//     - Fwd:     Br=32 (2 warps, 64T), Bc=32 -> 96-120 blocks at T=128..148 (4x CU saturation!)
//     - Bwd dQ:  Br=32 (2 warps, 64T), Bc=32 -> 96-120 blocks at T=128..148 (zero tail waste!)
//     - Bwd dKV: Bc=16, 3 warps (96T) parallelizing all 3 GQA heads simultaneously ->
//                64-80 blocks x 3 warps = 192-240 waves at T=128..148 (vs 8-16 blocks!),
//                exact FP32 cross-warp reduction in LDS (zero atomics, zero extra VRAM!)
// ============================================================================

#define FA_ST_BR 32u
#define FA_ST_BC 32u
#define FA_ST_T_PAD 40u

__device__ __forceinline__ void load_srp_swizzled_64(
    u16 (*sRP)[16],
    const u16* __restrict__ rel_proj,
    u32 rel_extent,
    u32 dist_lo,
    u32 n_dist,
    u32 tid
) {
    if (n_dist == 0u) return;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    #pragma unroll
    for (u32 u = warp_id; u < 16u; u += 2u) {
        const u16* rp_row = rel_proj + (u64)u * rel_extent + dist_lo;
        for (u32 dd = lane; dd < n_dist; dd += 32u) {
            u32 u_sw = u ^ (((dd >> 2) & 1u) << 3);
            sRP[dd][u_sw] = rp_row[dd];
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void flash_attn_inkling_fwd_smallt_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, float scale
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_ST_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_ST_BR < T) ? (q_start + FA_ST_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;

    u32 i = q_start + warp_id * 16u + idx16;
    bool q_valid = (i < T);

    bf16x16 q_frag[8];
    f32x8 o_frag[8];
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * 128u;
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_reg;
    float l_reg;
    if (sink != nullptr && q_valid) {
        m_reg = sink[(u64)h_q * T + i] * FA_LOG2E;
        l_reg = 1.0f;
    } else {
        m_reg = FA_NEG_INF;
        l_reg = 0.0f;
    }

    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    __shared__ __attribute__((aligned(16))) u16 sK[FA_ST_BC][FA_D_PAD];
    __shared__ __attribute__((aligned(16))) u16 sV_T[128][FA_ST_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_ST_BR + FA_ST_BC][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    for (u32 k_start = 0u; k_start < q_end; k_start += FA_ST_BC) {
        u32 k_end = (k_start + FA_ST_BC < T) ? (k_start + FA_ST_BC) : T;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        #pragma unroll
        for (u32 step = 0u; step < 8u; ++step) {
            u32 kj = row_base + step * 4u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&sK[kj][d0]) = kv4;
            store_transpose_u32x4_pair<FA_ST_T_PAD>(sV_T, vv4, d0, row_pair_base + step * 4u, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
            u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled_64(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        f32x8 s_sub[2];
        s_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        s_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            bf16x16 qf = q_frag[dt];
            u32 d_off = dt * 16u;
            s_sub[0] = wmma_bf16(load_bf16x16_lds(&sK[idx16][d_off]), qf, s_sub[0]);
            s_sub[1] = wmma_bf16(load_bf16x16_lds(&sK[16u + idx16][d_off]), qf, s_sub[1]);
        }

        bool tile_full_unmasked = (k_end <= q_start) && (tile_k_len == FA_ST_BC);
        bool tile_full_fused_rel =
            tile_full_unmasked &&
            (q_end == q_start + FA_ST_BR) &&
            (((q_end - 1u) - k_start) < rel_extent);

        float m_local = FA_NEG_INF;
        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = s_sub[ks][r] * scale_log2;
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
        } else if (tile_full_fused_rel) {
            u32 dist_base = i - k_start - dist_lo;
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = ks * 16u + half + 2u * r;
                    u32 dd = dist_base - kj;
                    u32x4 rp0, rp1;
                    read_srp_swizzled(sRP, dd, &rp0, &rp1);
                    float v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, s_sub[ks][r] * scale_log2);
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
        } else {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = ks * 16u + half + 2u * r;
                    u32 j = k_start + kj;
                    bool att = q_valid && (kj < tile_k_len) && (j <= i);
                    if (att) {
                        float v = s_sub[ks][r] * scale_log2;
                        if (tile_has_rel) {
                            u32 dist = i - j;
                            if (dist < rel_extent) {
                                u32 dd = dist - dist_lo;
                                u32x4 rp0, rp1;
                                read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, v);
                            }
                        }
                        s_sub[ks][r] = v;
                        m_local = fmaxf(m_local, v);
                    } else {
                        s_sub[ks][r] = FA_NEG_INF;
                    }
                }
            }
        }

        float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
        bool row_active = (m_tile > (FA_NEG_INF * 0.5f));
        if (__any(row_active)) {
            float m_new = row_active ? fmaxf(m_reg, m_tile) : m_reg;
            float alpha = row_active
                ? ((m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f)
                : 1.0f;
            float l_local = 0.0f;

            if (tile_full_unmasked && (!tile_has_rel || tile_full_fused_rel)) {
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float e = row_active ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                        s_sub[ks][r] = e;
                        l_local += e;
                    }
                }
            } else {
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float e = (row_active && s_sub[ks][r] > (FA_NEG_INF * 0.5f))
                            ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                        s_sub[ks][r] = e;
                        l_local += e;
                    }
                }
            }

            float l_tile = l_local + __shfl_xor(l_local, 16, 32);
            if (row_active) {
                l_reg = l_reg * alpha + l_tile;
                m_reg = m_new;
            }

            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                o_frag[dt] *= alpha;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                bf16x16 pf = f32x8_to_bf16x16_interleaved(s_sub[ks], half);
                u32 k_off = ks * 16u;
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    o_frag[dt] = wmma_bf16(load_bf16x16_lds(&sV_T[d_row][k_off]), pf, o_frag[dt]);
                }
            }
        }
        __syncthreads();
    }

    {
        float inv_l = (q_valid && l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        u16* o_row_ptr = O + ((u64)i * H_q + h_q) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(o_row_ptr, dt * 16u, o_frag[dt], inv_l, half, q_valid);
        }
        if (q_valid && half == 0u && LSE != nullptr) {
            LSE[(u64)h_q * T + i] = m_reg * FA_LN2 + logf(l_reg);
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void flash_attn_inkling_bwd_dq_smallt_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ,
    u16* __restrict__ d_rel_states,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, float scale
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_start = q_blk * FA_ST_BR;
    if (q_start >= T) return;
    u32 q_end = (q_start + FA_ST_BR < T) ? (q_start + FA_ST_BR) : T;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;

    u32 i = q_start + warp_id * 16u + idx16;
    bool q_valid = (i < T);
    const u16* q_row_ptr = Q + ((u64)i * H_q + h_q) * 128u;
    const u16* do_row_ptr = dO + ((u64)i * H_q + h_q) * 128u;

    bf16x16 q_frag[8];
    f32x8 dq_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        dq_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float neg_lse_log2 = 0.0f;
    float D_val = 0.0f;
    if (q_valid) {
        u64 meta_off = (u64)h_q * T + i;
        neg_lse_log2 = -LSE[meta_off] * FA_LOG2E;
        D_val = D_buf[meta_off];
    }

    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid) {
        const u16* rsp = rel_states + ((u64)i * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    float drs_reg[16];
    const bool accum_drs = (d_rel_states != nullptr);
    if (accum_drs) {
        #pragma unroll
        for (u32 u = 0u; u < 16u; ++u) drs_reg[u] = 0.0f;
    }

    __shared__ __attribute__((aligned(16))) u16 sK[FA_ST_BC][FA_D_PAD];
    __shared__ __attribute__((aligned(16))) u16 sK_T[128][FA_ST_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sV[FA_ST_BC][FA_D_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_ST_BR + FA_ST_BC][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    for (u32 k_start = 0u; k_start < q_end; k_start += FA_ST_BC) {
        u32 k_end = (k_start + FA_ST_BC < T) ? (k_start + FA_ST_BC) : T;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        #pragma unroll
        for (u32 step = 0u; step < 8u; ++step) {
            u32 kj = row_base + step * 4u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&sK[kj][d0]) = kv4;
            *reinterpret_cast<u32x4*>(&sV[kj][d0]) = vv4;
            store_transpose_u32x4_pair<FA_ST_T_PAD>(sK_T, kv4, d0, row_pair_base + step * 4u, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
            u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled_64(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        bool tile_full_unmasked =
            (k_end <= q_start) &&
            (tile_k_len == FA_ST_BC) &&
            (q_end == q_start + FA_ST_BR);
        bool tile_full_fused_rel =
            tile_full_unmasked &&
            (((q_end - 1u) - k_start) < rel_extent);

        f32x8 s_sub[2];
        f32x8 dp_sub[2];
        s_sub[0]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        s_sub[1]  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dp_sub[0] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dp_sub[1] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        bf16x16 dof_cur;
        if (q_valid) {
            dof_cur = load_bf16x16_gmem(do_row_ptr);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) dof_cur[k] = 0;
        }
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            u32 d_off = dt * 16u;
            bf16x16 qf = q_frag[dt];
            s_sub[0] = wmma_bf16(load_bf16x16_lds(&sK[idx16][d_off]), qf, s_sub[0]);
            s_sub[1] = wmma_bf16(load_bf16x16_lds(&sK[16u + idx16][d_off]), qf, s_sub[1]);
            bf16x16 dof_next;
            if (dt < 7u) {
                if (q_valid) {
                    dof_next = load_bf16x16_gmem(do_row_ptr + (dt + 1u) * 16u);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) dof_next[k] = 0;
                }
            }
            dp_sub[0] = wmma_bf16(load_bf16x16_lds(&sV[idx16][d_off]), dof_cur, dp_sub[0]);
            dp_sub[1] = wmma_bf16(load_bf16x16_lds(&sV[16u + idx16][d_off]), dof_cur, dp_sub[1]);
            if (dt < 7u) dof_cur = dof_next;
        }

        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float p_ij = exp2f(fmaf(s_sub[ks][r], scale_log2, neg_lse_log2));
                    s_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                }
            }
        } else if (tile_full_fused_rel) {
            u32 dist_base = i - k_start - dist_lo;
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 k_sub_off = ks * 16u;
                #pragma unroll
                for (u32 p = 0u; p < 4u; ++p) {
                    u32 r0 = 2u * p;
                    u32 r1 = r0 + 1u;
                    u32 kj0 = k_sub_off + half + 4u * p;
                    u32 dd0 = dist_base - kj0;
                    u32 dd1 = dd0 - 2u;
                    u32x4 rp0_a, rp1_a, rp0_b, rp1_b;
                    read_srp_swizzled(sRP, dd0, &rp0_a, &rp1_a);
                    read_srp_swizzled(sRP, dd1, &rp0_b, &rp1_b);
                    float sc0 = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0_a, rp1_a), FA_LOG2E, fmaf(s_sub[ks][r0], scale_log2, neg_lse_log2));
                    float sc1 = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0_b, rp1_b), FA_LOG2E, fmaf(s_sub[ks][r1], scale_log2, neg_lse_log2));
                    float ds0 = exp2f(sc0) * (dp_sub[ks][r0] - D_val);
                    float ds1 = exp2f(sc1) * (dp_sub[ks][r1] - D_val);
                    s_sub[ks][r0] = ds0;
                    s_sub[ks][r1] = ds1;
                    if (accum_drs) {
                        u32 ds_pk = ((u32)f32_to_bf16_fast(ds0)) | (((u32)f32_to_bf16_fast(ds1)) << 16);
                        accum_drs_pair_dot2(drs_reg, ds_pk, rp0_a, rp1_a, rp0_b, rp1_b);
                    }
                }
            }
        } else {
            #pragma unroll
            for (u32 ks = 0u; ks < 2u; ++ks) {
                u32 k_sub_off = ks * 16u;
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = k_sub_off + half + 2u * r;
                    u32 j = k_start + kj;
                    bool att = q_valid && (kj < tile_k_len) && (j <= i);
                    if (att) {
                        float sc = fmaf(s_sub[ks][r], scale_log2, neg_lse_log2);
                        bool in_rel = false;
                        u32x4 rp0 = {0u, 0u, 0u, 0u};
                        u32x4 rp1 = {0u, 0u, 0u, 0u};
                        if (tile_has_rel) {
                            u32 dist = i - j;
                            if (dist < rel_extent) {
                                in_rel = true;
                                u32 dd = dist - dist_lo;
                                read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                            }
                        }
                        float ds_ij = exp2f(sc) * (dp_sub[ks][r] - D_val);
                        s_sub[ks][r] = ds_ij;
                        if (in_rel && accum_drs) {
                            accum_drs_u32x4(drs_reg, ds_ij, rp0, rp1);
                        }
                    } else {
                        s_sub[ks][r] = 0.0f;
                    }
                }
            }
        }

        {
            bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][0]), ds0_bf16, dq_frag[dt]);
            }
            bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][16]), ds1_bf16, dq_frag[dt]);
            }
        }
        __syncthreads();
    }

    {
        u16* dq_row = dQ + ((u64)i * H_q + h_q) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(dq_row, dt * 16u, dq_frag[dt], scale, half, q_valid);
        }
        if (accum_drs) {
            u16* drs_row = d_rel_states + ((u64)i * H_q + h_q) * 16u;
            #pragma unroll
            for (u32 u = 0u; u < 16u; ++u) {
                float sum_u = drs_reg[u] + __shfl_xor(drs_reg[u], 16, 32);
                if (q_valid && half == 0u) {
                    drs_row[u] = f32_to_bf16(sum_u);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(96) void flash_attn_inkling_bwd_dkv_smallt_gqa3_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    u16* __restrict__ dK,
    u16* __restrict__ dV,
    u32 T, u32 H_q, u32 H_kv, u32 rel_extent, float scale
) {
    u32 h_kv = blockIdx.x;
    u32 k_blk = blockIdx.y;
    if (h_kv >= H_kv) return;

    u32 k_start = k_blk * 16u;
    if (k_start >= T) return;
    u32 k_end = (k_start + 16u < T) ? (k_start + 16u) : T;

    u32 tid = threadIdx.x;
    u32 w = tid >> 5;       // 0, 1, 2 (one warp per GQA query head!)
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    u32 h_q = h_kv * 3u + w;
    const float scale_log2 = scale * FA_LOG2E;

    u32 j = k_start + idx16;
    bool k_valid = (j < T);
    const u16* k_row_ptr = K + ((u64)j * H_kv + h_kv) * 128u;
    const u16* v_row_ptr = V + ((u64)j * H_kv + h_kv) * 128u;

    bf16x16 k_frag[8];
    f32x8 dk_frag[8];
    f32x8 dv_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (k_valid) {
            k_frag[dt] = load_bf16x16_gmem(k_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) k_frag[dt][k] = 0;
        }
        dk_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dv_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    __shared__ __attribute__((aligned(16))) u16 sTmp[3][16][FA_D_PAD]; // 13,056 B
    __shared__ union {
        u32x4 _align16;
        struct {
            u16 sQ_T[3][128][16];   // 12,288 B
            u16 sdO_T[3][128][16];  // 12,288 B
        } t;                        // 24,576 B
        float sRed[2][32][65];      // 16,640 B (zero-bank-conflict exact FP32 cross-warp reduction)
    } sU;
    __shared__ __attribute__((aligned(16))) u16 sRP[32][16];           // 1,024 B
    __shared__ __attribute__((aligned(16))) u16 sRS[3][16][16];        // 1,536 B
    __shared__ __attribute__((aligned(16))) f32x2 sMD[3][16];          //   384 B

    u32 q_d0 = idx16 * 8u;

    for (u32 q_start = k_start; q_start < T; q_start += 16u) {
        u32 q_end = (q_start + 16u < T) ? (q_start + 16u) : T;
        u32 tile_q_len = q_end - q_start;
        bool tile_has_rel = (q_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        // 1. Load Q [16, 128] for this warp's GQA head h_q -> sTmp[w] and transposed sQ_T[w]
        #pragma unroll
        for (u32 step = 0u; step < 8u; ++step) {
            u32 qi = step * 2u + half;
            u32x4 qv4 = {0u, 0u, 0u, 0u};
            if (qi < tile_q_len) {
                u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + q_d0;
                qv4 = *reinterpret_cast<const u32x4*>(Q + q_off);
            }
            *reinterpret_cast<u32x4*>(&sTmp[w][qi][q_d0]) = qv4;
            store_transpose_u32x4_pair<16u>(sU.t.sQ_T[w], qv4, q_d0, step * 2u, half);
        }

        if (lane < 16u) {
            f32x2 md = {0.0f, 0.0f};
            if (lane < tile_q_len) {
                u64 meta_off = (u64)h_q * T + (q_start + lane);
                md[0] = -LSE[meta_off] * FA_LOG2E;
                md[1] = D_buf[meta_off];
            }
            sMD[w][lane] = md;
        }

        if (tile_has_rel) {
            if (lane < 16u) {
                u32x4 rs0 = {0u, 0u, 0u, 0u};
                u32x4 rs1 = {0u, 0u, 0u, 0u};
                if (lane < tile_q_len) {
                    const u16* rsp = rel_states + ((u64)(q_start + lane) * H_q + h_q) * 16u;
                    rs0 = *reinterpret_cast<const u32x4*>(rsp);
                    rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
                }
                *reinterpret_cast<u32x4*>(&sRS[w][lane][0]) = rs0;
                *reinterpret_cast<u32x4*>(&sRS[w][lane][8]) = rs1;
            }
            dist_lo = (q_start > (k_end - 1u)) ? (q_start - (k_end - 1u)) : 0u;
            u32 dist_hi_excl = ((q_end - 1u) >= k_start) ? ((q_end - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            if (lane < n_dist) {
                for (u32 u = w; u < 16u; u += 3u) {
                    u32 u_sw = u ^ (((lane >> 2) & 1u) << 3);
                    sRP[lane][u_sw] = rel_proj[(u64)u * rel_extent + dist_lo + lane];
                }
            }
        }
        __syncthreads();

        // 2. S = Q @ K^T (16x16)
        f32x8 s_sub = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            s_sub = wmma_bf16(load_bf16x16_lds(&sTmp[w][idx16][dt * 16u]), k_frag[dt], s_sub);
        }
        __syncthreads();

        // 3. Load dO [16, 128] -> sTmp[w] and transposed sdO_T[w]
        #pragma unroll
        for (u32 step = 0u; step < 8u; ++step) {
            u32 qi = step * 2u + half;
            u32x4 dov4 = {0u, 0u, 0u, 0u};
            if (qi < tile_q_len) {
                u64 q_off = ((u64)(q_start + qi) * H_q + h_q) * 128u + q_d0;
                dov4 = *reinterpret_cast<const u32x4*>(dO + q_off);
            }
            *reinterpret_cast<u32x4*>(&sTmp[w][qi][q_d0]) = dov4;
            store_transpose_u32x4_pair<16u>(sU.t.sdO_T[w], dov4, q_d0, step * 2u, half);
        }
        __syncthreads();

        // 4. dP = dO @ V^T (16x16) with 1-stage pipelined V load from L1
        f32x8 dp_sub = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bf16x16 vf_cur;
        if (k_valid) {
            vf_cur = load_bf16x16_gmem(v_row_ptr);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) vf_cur[k] = 0;
        }
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            bf16x16 vf_next;
            if (dt < 7u) {
                if (k_valid) {
                    vf_next = load_bf16x16_gmem(v_row_ptr + (dt + 1u) * 16u);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) vf_next[k] = 0;
                }
            }
            dp_sub = wmma_bf16(load_bf16x16_lds(&sTmp[w][idx16][dt * 16u]), vf_cur, dp_sub);
            if (dt < 7u) vf_cur = vf_next;
        }

        // 5. Recompute P and dS in-place
        bool tile_full_unmasked =
            (k_end <= q_start) &&
            (tile_q_len == 16u) &&
            (k_end == k_start + 16u);
        bool tile_full_fused_rel =
            tile_full_unmasked &&
            (((q_end - 1u) - k_start) < rel_extent);

        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 qi = half + 2u * r;
                f32x2 md = sMD[w][qi];
                float p_ij = exp2f(fmaf(s_sub[r], scale_log2, md[0]));
                s_sub[r] = p_ij;
                dp_sub[r] = p_ij * (dp_sub[r] - md[1]);
            }
        } else if (tile_full_fused_rel) {
            u32 dist_base = q_start - j - dist_lo;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 qi = half + 2u * r;
                u32 dd = dist_base + qi;
                f32x2 md = sMD[w][qi];
                u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sRS[w][qi][0]);
                u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sRS[w][qi][8]);
                u32x4 rp0, rp1;
                read_srp_swizzled(sRP, dd, &rp0, &rp1);
                float sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, fmaf(s_sub[r], scale_log2, md[0]));
                float p_ij = exp2f(sc);
                s_sub[r] = p_ij;
                dp_sub[r] = p_ij * (dp_sub[r] - md[1]);
            }
        } else {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 qi = half + 2u * r;
                u32 i = q_start + qi;
                bool att = k_valid && (qi < tile_q_len) && (j <= i);
                if (att) {
                    f32x2 md = sMD[w][qi];
                    float sc = fmaf(s_sub[r], scale_log2, md[0]);
                    if (tile_has_rel) {
                        u32 dist = i - j;
                        if (dist < rel_extent) {
                            u32 dd = dist - dist_lo;
                            u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sRS[w][qi][0]);
                            u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sRS[w][qi][8]);
                            u32x4 rp0, rp1;
                            read_srp_swizzled(sRP, dd, &rp0, &rp1);
                            sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                        }
                    }
                    float p_ij = exp2f(sc);
                    s_sub[r] = p_ij;
                    dp_sub[r] = p_ij * (dp_sub[r] - md[1]);
                } else {
                    s_sub[r] = 0.0f;
                    dp_sub[r] = 0.0f;
                }
            }
        }

        // 6. Accumulate dV += P^T @ dO and dK += dS^T @ Q
        {
            bf16x16 p_bf16 = f32x8_to_bf16x16_interleaved(s_sub, half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sU.t.sdO_T[w][d_row][0]), p_bf16, dv_frag[dt]);
            }
            bf16x16 ds_bf16 = f32x8_to_bf16x16_interleaved(dp_sub, half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sU.t.sQ_T[w][d_row][0]), ds_bf16, dk_frag[dt]);
            }
        }
        __syncthreads();
    }

    // Exact FP32 reduction across the 3 parallel GQA warps (w = 0, 1, 2)
    if (w > 0u) {
        float* dst = &sU.sRed[w - 1u][lane][0];
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                dst[dt * 8u + r] = dk_frag[dt][r];
            }
        }
    }
    __syncthreads();
    if (w == 0u) {
        const float* s0 = &sU.sRed[0][lane][0];
        const float* s1 = &sU.sRed[1][lane][0];
        u16* dk_row = dK + ((u64)j * H_kv + h_kv) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                dk_frag[dt][r] += s0[dt * 8u + r] + s1[dt * 8u + r];
            }
            store_bf16x16_row_vec(dk_row, dt * 16u, dk_frag[dt], scale, half, k_valid);
        }
    }
    __syncthreads();
    if (w > 0u) {
        float* dst = &sU.sRed[w - 1u][lane][0];
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                dst[dt * 8u + r] = dv_frag[dt][r];
            }
        }
    }
    __syncthreads();
    if (w == 0u) {
        const float* s0 = &sU.sRed[0][lane][0];
        const float* s1 = &sU.sRed[1][lane][0];
        u16* dv_row = dV + ((u64)j * H_kv + h_kv) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                dv_frag[dt][r] += s0[dt * 8u + r] + s1[dt * 8u + r];
            }
            store_bf16x16_row_vec(dv_row, dt * 16u, dv_frag[dt], 1.0f, half, k_valid);
        }
    }
}

// ============================================================================
// 3. Fast Single-Token Decode Attention Kernels (RDNA3 Vectorized + Split-K)
//    - flash_attn_decode_inkling:          Single-pass vectorized decode (short ctx & fallback)
//    - flash_attn_decode_splitk_gqa3_d128: GQA=3 grouped Split-K FlashDecoding (saturates 96 CUs,
//                                          128-bit u32x4 loads, 3x less KV VRAM traffic, exp2f)
//    - flash_attn_decode_reduce:           Wave32 log2-LSE Split-K reduction + sink
// ============================================================================

__device__ __forceinline__ void compute_decode_ranges(
    u32 kv_len,
    u32 q_pos,
    u32 sliding_window,
    u32 pinned_prefix_len,
    u32 r_start[3],
    u32 r_end[3],
    u32 r_dist_base[3]
) {
    r_start[0] = 0u; r_end[0] = 0u; r_dist_base[0] = q_pos;
    r_start[1] = 0u; r_end[1] = 0u; r_dist_base[1] = q_pos;
    r_start[2] = 0u; r_end[2] = 0u; r_dist_base[2] = q_pos;

    if (sliding_window == 0u) {
        u32 max_j_excl = (q_pos + 1u < kv_len) ? (q_pos + 1u) : kv_len;
        r_start[1] = 0u;
        r_end[1] = max_j_excl;
        r_dist_base[1] = q_pos;
        return;
    }

    if (q_pos < kv_len) {
        u32 max_j_excl = q_pos + 1u;
        u32 win_start = (q_pos >= sliding_window - 1u) ? (q_pos - (sliding_window - 1u)) : 0u;
        u32 pin_end = (pinned_prefix_len < max_j_excl) ? pinned_prefix_len : max_j_excl;
        if (pin_end == 0u) {
            r_start[1] = win_start;
            r_end[1] = max_j_excl;
            r_dist_base[1] = q_pos;
        } else if (pin_end >= win_start) {
            r_start[1] = 0u;
            r_end[1] = max_j_excl;
            r_dist_base[1] = q_pos;
        } else {
            r_start[0] = 0u;
            r_end[0] = pin_end;
            r_dist_base[0] = q_pos;
            r_start[1] = win_start;
            r_end[1] = max_j_excl;
            r_dist_base[1] = q_pos;
        }
        return;
    }

    // Wrapped SWA ring buffer (`q_pos >= kv_len`)
    u32 pin = (pinned_prefix_len < kv_len) ? pinned_prefix_len : kv_len;
    u32 ring_cap = kv_len - pin;
    if (pin > 0u) {
        r_start[0] = 0u;
        r_end[0] = pin;
        r_dist_base[0] = q_pos;
    }
    if (ring_cap == 0u) return;

    u32 win_start = (q_pos >= sliding_window - 1u) ? (q_pos - (sliding_window - 1u)) : 0u;
    u32 ring_oldest = (q_pos + 1u > ring_cap) ? (q_pos + 1u - ring_cap) : pin;
    u32 win_lo = (win_start > ring_oldest) ? win_start : ring_oldest;
    if (win_lo < pin) win_lo = pin;
    if (win_lo > q_pos) return;

    u32 q_ring = (q_pos - pin) % ring_cap;
    u32 lo_ring = (win_lo - pin) % ring_cap;
    if (lo_ring <= q_ring) {
        r_start[1] = pin + lo_ring;
        r_end[1] = pin + q_ring + 1u;
        r_dist_base[1] = pin + q_ring;
    } else {
        r_start[1] = pin + lo_ring;
        r_end[1] = kv_len;
        r_dist_base[1] = pin + q_ring + ring_cap;
        r_start[2] = pin;
        r_end[2] = pin + q_ring + 1u;
        r_dist_base[2] = pin + q_ring;
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_decode_inkling(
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
    bool has_rel = has_explicit_rel || has_fused_rel;
    const float scale_log2 = scale * FA_LOG2E;

    u32 r_start[3];
    u32 r_end[3];
    u32 r_dist_base[3];
    compute_decode_ranges(kv_len, q_pos, sliding_window, pinned_prefix_len, r_start, r_end, r_dist_base);

    u64 h_kv_off = (u64)h_kv * kv_stride_h;

    __shared__ float sM[FA_DECODE_WARPS];
    __shared__ float sL[FA_DECODE_WARPS];
    __shared__ float sO[FA_DECODE_WARPS][128];

    bool fast_d128_vec =
        (D == 128u) &&
        (!has_fused_rel || d_rel <= 16u) &&
        ((kv_stride_t & 7u) == 0u) &&
        ((kv_stride_h & 7u) == 0u) &&
        ((((u64)Q) & 15u) == 0u) &&
        ((((u64)K_cache) & 15u) == 0u) &&
        ((((u64)V_cache) & 15u) == 0u);

    if (fast_d128_vec) {
        u32 sub_warp = tid >> 4;   // 0..15 (16 half-warps per block)
        u32 sub_lane = lane & 15u; // 0..15
        u32 half = lane >> 4;      // 0..1
        u32 d_base = sub_lane * 8u;

        u32x4 qv4 = *reinterpret_cast<const u32x4*>(Q + (u64)h_q * 128u + d_base);
        float o_reg[8];
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            o_reg[c] = 0.0f;
        }
        float rs_val = (has_fused_rel && sub_lane < d_rel)
            ? (bf16_to_f32(rel_states[(u64)h_q * d_rel + sub_lane]) * FA_LOG2E)
            : 0.0f;

        float m_w = FA_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 3u; ++rng) {
            u32 ps = r_start[rng];
            u32 pe = r_end[rng];
            if (ps >= pe) continue;
            u32 dbase = r_dist_base[rng];
            bool rng_has_rel = has_rel && ((dbase - (pe - 1u)) < rel_extent);

            if (!rng_has_rel) {
                for (u32 j = ps + sub_warp; j < pe; j += 16u) {
                    u64 kv_off = (u64)j * kv_stride_t + h_kv_off + d_base;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K_cache + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V_cache + kv_off);

                    float dot0 = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                    float dot1 = dot2_f32_bf16(qv4[1], kv4[1], 0.0f);
                    dot0 = dot2_f32_bf16(qv4[2], kv4[2], dot0);
                    dot1 = dot2_f32_bf16(qv4[3], kv4[3], dot1);
                    float dot = sub_warp_reduce_sum_16(dot0 + dot1) * scale_log2;

                    float m_new = fmaxf(m_w, dot);
                    float alpha = exp2f(m_w - m_new);
                    float p = exp2f(dot - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

                    float vf[8];
                    unpack_bf16x8(vv4, vf);
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) {
                        o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                    }
                }
            } else {
                for (u32 j = ps + sub_warp; j < pe; j += 16u) {
                    u64 kv_off = (u64)j * kv_stride_t + h_kv_off + d_base;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K_cache + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V_cache + kv_off);

                    float dot0 = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                    float dot1 = dot2_f32_bf16(qv4[1], kv4[1], 0.0f);
                    dot0 = dot2_f32_bf16(qv4[2], kv4[2], dot0);
                    dot1 = dot2_f32_bf16(qv4[3], kv4[3], dot1);
                    float dot = sub_warp_reduce_sum_16(dot0 + dot1) * scale_log2;

                    u32 dist = dbase - j;
                    if (dist < rel_extent) {
                        if (has_explicit_rel) {
                            dot += rel_logits[(u64)h_q * rel_extent + dist] * FA_LOG2E;
                        } else if (has_fused_rel) {
                            float rp = (sub_lane < d_rel)
                                ? bf16_to_f32(rel_proj[(u64)sub_lane * rel_extent + dist])
                                : 0.0f;
                            dot += sub_warp_reduce_sum_16(rs_val * rp);
                        }
                    }

                    float m_new = fmaxf(m_w, dot);
                    float alpha = exp2f(m_w - m_new);
                    float p = exp2f(dot - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

                    float vf[8];
                    unpack_bf16x8(vv4, vf);
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) {
                        o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                    }
                }
            }
        }

        // Merge the 2 half-warps inside each Wave32 in registers
        float m_other = __shfl_xor(m_w, 16, 32);
        float l_other = __shfl_xor(l_w, 16, 32);
        float m_comb = fmaxf(m_w, m_other);
        float sc_self = (l_w > 0.0f) ? exp2f(m_w - m_comb) : 0.0f;
        float sc_other = (l_other > 0.0f) ? exp2f(m_other - m_comb) : 0.0f;
        l_w = l_w * sc_self + l_other * sc_other;
        m_w = m_comb;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            float o_other = __shfl_xor(o_reg[c], 16, 32);
            o_reg[c] = o_reg[c] * sc_self + o_other * sc_other;
        }

        if (half == 0u) {
            if (sub_lane == 0u) {
                sM[warp_id] = m_w;
                sL[warp_id] = l_w;
            }
            f32x4 o0 = {o_reg[0], o_reg[1], o_reg[2], o_reg[3]};
            f32x4 o1 = {o_reg[4], o_reg[5], o_reg[6], o_reg[7]};
            *reinterpret_cast<f32x4*>(&sO[warp_id][d_base]) = o0;
            *reinterpret_cast<f32x4*>(&sO[warp_id][d_base + 4u]) = o1;
        }
    } else {
        float q_reg[4];
        float o_reg[4];
        #pragma unroll
        for (u32 c = 0u; c < 4u; ++c) {
            u32 d = lane + c * 32u;
            q_reg[c] = (d < D) ? (bf16_to_f32(Q[(u64)h_q * D + d]) * scale_log2) : 0.0f;
            o_reg[c] = 0.0f;
        }
        float rs_val = (has_fused_rel && lane < d_rel)
            ? (bf16_to_f32(rel_states[(u64)h_q * d_rel + lane]) * FA_LOG2E)
            : 0.0f;

        float m_w = FA_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 3u; ++rng) {
            u32 dbase = r_dist_base[rng];
            for (u32 j = r_start[rng] + warp_id; j < r_end[rng]; j += FA_DECODE_WARPS) {
                u64 kv_off = (u64)j * kv_stride_t + h_kv_off;
                float dot = 0.0f;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    if (d < D) {
                        dot = fmaf(q_reg[c], bf16_to_f32(K_cache[kv_off + d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot);

                u32 dist = dbase - j;
                if (dist < rel_extent) {
                    if (has_explicit_rel) {
                        dot += rel_logits[(u64)h_q * rel_extent + dist] * FA_LOG2E;
                    } else if (has_fused_rel) {
                        float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                        dot += warp_reduce_sum(rs_val * rp);
                    }
                }

                float m_new = fmaxf(m_w, dot);
                float alpha = exp2f(m_w - m_new);
                float p = exp2f(dot - m_new);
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
    }
    __syncthreads();

    if (warp_id == 0u) {
        float sink_log2 = (sink != nullptr) ? (sink[h_q] * FA_LOG2E) : FA_NEG_INF;
        float m_all = sink_log2;
        #pragma unroll
        for (u32 w = 0u; w < FA_DECODE_WARPS; ++w) {
            if (sL[w] > 0.0f) {
                m_all = fmaxf(m_all, sM[w]);
            }
        }

        float l_all = (sink != nullptr) ? exp2f(sink_log2 - m_all) : 0.0f;
        float w_scale[FA_DECODE_WARPS];
        #pragma unroll
        for (u32 w = 0u; w < FA_DECODE_WARPS; ++w) {
            if (sL[w] > 0.0f) {
                float sc = exp2f(sM[w] - m_all);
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
                for (u32 w = 0u; w < FA_DECODE_WARPS; ++w) {
                    acc = fmaf(w_scale[w], sO[w][d], acc);
                }
                O[(u64)h_q * D + d] = f32_to_bf16(acc * inv_l);
            }
        }
    }
}

// ============================================================================
// 3B. GQA=3 Grouped Split-K FlashDecoding Stage 1 (D=128, 16B-aligned K/V)
//     Grid: (H_kv, num_splits), Block: 128 threads (4 Wave32 warps = 8 half-warps)
//     - 4-token micro-tiled K/V loop: 4x MLP with overlapped K/V 128-bit loads,
//       batched 4-token online softmax (37.5% fewer exp2f, 4x fewer o_reg rescales)
//     - Interleaved GQA=3 sub-warp butterfly reductions (3x shuffle ILP)
//     - Coalesced tiled sRel[3][128] precomputation (eliminates 2048B-strided
//       rel_proj loads & 3x extra warp shuffles on SWA-1024 and Global tail split)
// ============================================================================

__device__ __forceinline__ void dot_gqa3_bf16x8(
    const u32x4 q_pk[3],
    u32x4 kv4,
    float scale_log2,
    float* out0,
    float* out1,
    float* out2
) {
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    float dot2 = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 kw = kv4[w];
        dot0 = dot2_f32_bf16(q_pk[0][w], kw, dot0);
        dot1 = dot2_f32_bf16(q_pk[1][w], kw, dot1);
        dot2 = dot2_f32_bf16(q_pk[2][w], kw, dot2);
    }
    dot0 += __shfl_xor(dot0, 8, 32);
    dot1 += __shfl_xor(dot1, 8, 32);
    dot2 += __shfl_xor(dot2, 8, 32);
    dot0 += __shfl_xor(dot0, 4, 32);
    dot1 += __shfl_xor(dot1, 4, 32);
    dot2 += __shfl_xor(dot2, 4, 32);
    dot0 += __shfl_xor(dot0, 2, 32);
    dot1 += __shfl_xor(dot1, 2, 32);
    dot2 += __shfl_xor(dot2, 2, 32);
    dot0 += __shfl_xor(dot0, 1, 32);
    dot1 += __shfl_xor(dot1, 1, 32);
    dot2 += __shfl_xor(dot2, 1, 32);
    *out0 = dot0 * scale_log2;
    *out1 = dot1 * scale_log2;
    *out2 = dot2 * scale_log2;
}

__device__ __forceinline__ void accum_v_scale_gqa3(
    float o_reg[3][8],
    u32x4 vv4,
    float a0, float a1, float a2,
    float p0, float p1, float p2
) {
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 packed = vv4[w];
        float v0 = __uint_as_float(packed << 16);
        float v1 = __uint_as_float(packed & 0xffff0000u);
        o_reg[0][2u * w]      = fmaf(p0, v0, o_reg[0][2u * w]      * a0);
        o_reg[1][2u * w]      = fmaf(p1, v0, o_reg[1][2u * w]      * a1);
        o_reg[2][2u * w]      = fmaf(p2, v0, o_reg[2][2u * w]      * a2);
        o_reg[0][2u * w + 1u] = fmaf(p0, v1, o_reg[0][2u * w + 1u] * a0);
        o_reg[1][2u * w + 1u] = fmaf(p1, v1, o_reg[1][2u * w + 1u] * a1);
        o_reg[2][2u * w + 1u] = fmaf(p2, v1, o_reg[2][2u * w + 1u] * a2);
    }
}

__device__ __forceinline__ void accum_v_add_gqa3(
    float o_reg[3][8],
    u32x4 vv4,
    float p0, float p1, float p2
) {
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {
        u32 packed = vv4[w];
        float v0 = __uint_as_float(packed << 16);
        float v1 = __uint_as_float(packed & 0xffff0000u);
        o_reg[0][2u * w]      = fmaf(p0, v0, o_reg[0][2u * w]);
        o_reg[1][2u * w]      = fmaf(p1, v0, o_reg[1][2u * w]);
        o_reg[2][2u * w]      = fmaf(p2, v0, o_reg[2][2u * w]);
        o_reg[0][2u * w + 1u] = fmaf(p0, v1, o_reg[0][2u * w + 1u]);
        o_reg[1][2u * w + 1u] = fmaf(p1, v1, o_reg[1][2u * w + 1u]);
        o_reg[2][2u * w + 1u] = fmaf(p2, v1, o_reg[2][2u * w + 1u]);
    }
}

__device__ __forceinline__ void softmax_update4_gqa3(
    float m_reg[3],
    float l_reg[3],
    float o_reg[3][8],
    float d0_0, float d1_0, float d2_0,
    float d0_1, float d1_1, float d2_1,
    float d0_2, float d1_2, float d2_2,
    float d0_3, float d1_3, float d2_3,
    u32x4 v0, u32x4 v1, u32x4 v2, u32x4 v3
) {
    float m_t0 = fmaxf(fmaxf(d0_0, d0_1), fmaxf(d0_2, d0_3));
    float m_n0 = fmaxf(m_reg[0], m_t0);
    float a0   = exp2f(m_reg[0] - m_n0);
    float p0_0 = exp2f(d0_0 - m_n0);
    float p0_1 = exp2f(d0_1 - m_n0);
    float p0_2 = exp2f(d0_2 - m_n0);
    float p0_3 = exp2f(d0_3 - m_n0);
    l_reg[0] = l_reg[0] * a0 + ((p0_0 + p0_1) + (p0_2 + p0_3));
    m_reg[0] = m_n0;

    float m_t1 = fmaxf(fmaxf(d1_0, d1_1), fmaxf(d1_2, d1_3));
    float m_n1 = fmaxf(m_reg[1], m_t1);
    float a1   = exp2f(m_reg[1] - m_n1);
    float p1_0 = exp2f(d1_0 - m_n1);
    float p1_1 = exp2f(d1_1 - m_n1);
    float p1_2 = exp2f(d1_2 - m_n1);
    float p1_3 = exp2f(d1_3 - m_n1);
    l_reg[1] = l_reg[1] * a1 + ((p1_0 + p1_1) + (p1_2 + p1_3));
    m_reg[1] = m_n1;

    float m_t2 = fmaxf(fmaxf(d2_0, d2_1), fmaxf(d2_2, d2_3));
    float m_n2 = fmaxf(m_reg[2], m_t2);
    float a2   = exp2f(m_reg[2] - m_n2);
    float p2_0 = exp2f(d2_0 - m_n2);
    float p2_1 = exp2f(d2_1 - m_n2);
    float p2_2 = exp2f(d2_2 - m_n2);
    float p2_3 = exp2f(d2_3 - m_n2);
    l_reg[2] = l_reg[2] * a2 + ((p2_0 + p2_1) + (p2_2 + p2_3));
    m_reg[2] = m_n2;

    accum_v_scale_gqa3(o_reg, v0, a0, a1, a2, p0_0, p1_0, p2_0);
    accum_v_add_gqa3(o_reg, v1, p0_1, p1_1, p2_1);
    accum_v_add_gqa3(o_reg, v2, p0_2, p1_2, p2_2);
    accum_v_add_gqa3(o_reg, v3, p0_3, p1_3, p2_3);
}

__device__ __forceinline__ void softmax_update1_gqa3(
    float m_reg[3],
    float l_reg[3],
    float o_reg[3][8],
    float dot0, float dot1, float dot2,
    u32x4 vv4
) {
    float m_n0 = fmaxf(m_reg[0], dot0);
    float a0 = exp2f(m_reg[0] - m_n0);
    float p0 = exp2f(dot0 - m_n0);
    l_reg[0] = l_reg[0] * a0 + p0;
    m_reg[0] = m_n0;

    float m_n1 = fmaxf(m_reg[1], dot1);
    float a1 = exp2f(m_reg[1] - m_n1);
    float p1 = exp2f(dot1 - m_n1);
    l_reg[1] = l_reg[1] * a1 + p1;
    m_reg[1] = m_n1;

    float m_n2 = fmaxf(m_reg[2], dot2);
    float a2 = exp2f(m_reg[2] - m_n2);
    float p2 = exp2f(dot2 - m_n2);
    l_reg[2] = l_reg[2] * a2 + p2;
    m_reg[2] = m_n2;

    accum_v_scale_gqa3(o_reg, vv4, a0, a1, a2, p0, p1, p2);
}

extern "C" __global__ __launch_bounds__(128, 4) void flash_attn_decode_splitk_gqa3_d128(
    const u16* __restrict__ Q,
    const u16* __restrict__ K_cache,
    const u16* __restrict__ V_cache,
    const float* __restrict__ rel_logits,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    float* __restrict__ partial_O,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    u32 kv_len,
    u32 q_pos,
    u32 H_kv,
    u32 kv_stride_t,
    u32 kv_stride_h,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    u32 num_splits,
    float scale
) {
    u32 h_kv = blockIdx.x;
    u32 split_idx = blockIdx.y;
    if (h_kv >= H_kv || split_idx >= num_splits) return;

    u32 tid = threadIdx.x;     // 0..127
    u32 warp_id = tid >> 5;    // 0..3
    u32 lane = tid & 31u;      // 0..31
    u32 sub_warp = tid >> 4;   // 0..7 (8 half-warps per block)
    u32 sub_lane = lane & 15u; // 0..15
    u32 half = lane >> 4;      // 0..1
    u32 d_base = sub_lane * 8u;

    u32 h_q0 = h_kv * 3u;
    bool has_explicit_rel = (rel_logits != nullptr && rel_extent > 0u);
    bool has_fused_rel = (!has_explicit_rel && rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    bool has_rel = has_explicit_rel || has_fused_rel;
    const float scale_log2 = scale * FA_LOG2E;

    __shared__ union {
        float sO[3][4][128];
        float sRel[3][128];
    } sBuf;
    __shared__ float sM[3][4];
    __shared__ float sL[3][4];
    __shared__ float sRS[3][16];

    u32x4 q_pk[3];
    float o_reg[3][8];
    float m_reg[3];
    float l_reg[3];

    #pragma unroll
    for (u32 g = 0u; g < 3u; ++g) {
        u32 h_q = h_q0 + g;
        q_pk[g] = *reinterpret_cast<const u32x4*>(Q + (u64)h_q * 128u + d_base);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            o_reg[g][c] = 0.0f;
        }
        m_reg[g] = FA_NEG_INF;
        l_reg[g] = 0.0f;
    }

    u32 r_start[3];
    u32 r_end[3];
    u32 r_dist_base[3];
    compute_decode_ranges(kv_len, q_pos, sliding_window, pinned_prefix_len, r_start, r_end, r_dist_base);

    u32 len0 = r_end[0] - r_start[0];
    u32 len1 = r_end[1] - r_start[1];
    u32 len2 = r_end[2] - r_start[2];
    u32 len01 = len0 + len1;
    u32 total_tokens = len01 + len2;

    u32 chunk = (total_tokens + num_splits - 1u) / num_splits;
    u32 p_start = split_idx * chunk;
    if (p_start > total_tokens) p_start = total_tokens;
    u32 p_end = (p_start + chunk < total_tokens) ? (p_start + chunk) : total_tokens;

    u32 phys_start[3];
    u32 phys_end[3];
    phys_start[0] = r_start[0] + ((p_start < len0) ? p_start : len0);
    phys_end[0]   = r_start[0] + ((p_end   < len0) ? p_end   : len0);
    phys_start[1] = r_start[1] + ((p_start > len0) ? ((p_start - len0 < len1) ? (p_start - len0) : len1) : 0u);
    phys_end[1]   = r_start[1] + ((p_end   > len0) ? ((p_end   - len0 < len1) ? (p_end   - len0) : len1) : 0u);
    phys_start[2] = r_start[2] + ((p_start > len01) ? (p_start - len01) : 0u);
    phys_end[2]   = r_start[2] + ((p_end   > len01) ? (p_end   - len01) : 0u);

    bool block_has_rel = false;
    if (has_rel) {
        for (u32 r = 0u; r < 3u; ++r) {
            if (phys_start[r] < phys_end[r]) {
                u32 db = r_dist_base[r];
                u32 rj = (db + 1u > rel_extent) ? (db + 1u - rel_extent) : 0u;
                if (phys_end[r] > rj) block_has_rel = true;
            }
        }
    }
    if (block_has_rel && has_fused_rel) {
        if (tid < 48u) {
            u32 g = tid >> 4;
            u32 u = tid & 15u;
            sRS[g][u] = (u < d_rel)
                ? (bf16_to_f32(rel_states[(u64)(h_q0 + g) * d_rel + u]) * FA_LOG2E)
                : 0.0f;
        }
        __syncthreads();
    }

    const u64 h_kv_off = (u64)h_kv * kv_stride_h + d_base;
    const u64 stride8  = (u64)kv_stride_t * 8u;
    const u64 stride16 = stride8 * 2u;
    const u64 stride24 = stride8 * 3u;
    const u64 stride32 = stride8 * 4u;

    for (u32 rng = 0u; rng < 3u; ++rng) {
        u32 ps = phys_start[rng];
        u32 pe = phys_end[rng];
        if (ps >= pe) continue;
        u32 dbase = r_dist_base[rng];
        u32 rel_j_start = (has_rel && (dbase + 1u > rel_extent)) ? (dbase + 1u - rel_extent) : 0u;

        // Part A: Pure no-rel sub-range [ps, no_rel_end) with 4-token overlapped K/V micro-tiling
        u32 no_rel_end = has_rel ? ((pe < rel_j_start) ? pe : rel_j_start) : pe;
        if (ps < no_rel_end) {
            u32 j = ps + sub_warp;
            if (j < no_rel_end) {
                const u16* kp = K_cache + (u64)j * kv_stride_t + h_kv_off;
                const u16* vp = V_cache + (u64)j * kv_stride_t + h_kv_off;
                u32 end_u4 = (no_rel_end > 24u) ? (no_rel_end - 24u) : 0u;
                for (; j < end_u4; j += 32u) {
                    u32x4 k0 = *reinterpret_cast<const u32x4*>(kp);
                    u32x4 k1 = *reinterpret_cast<const u32x4*>(kp + stride8);
                    u32x4 k2 = *reinterpret_cast<const u32x4*>(kp + stride16);
                    u32x4 k3 = *reinterpret_cast<const u32x4*>(kp + stride24);
                    u32x4 v0 = *reinterpret_cast<const u32x4*>(vp);
                    u32x4 v1 = *reinterpret_cast<const u32x4*>(vp + stride8);

                    float d0_0, d1_0, d2_0;
                    dot_gqa3_bf16x8(q_pk, k0, scale_log2, &d0_0, &d1_0, &d2_0);
                    u32x4 v2 = *reinterpret_cast<const u32x4*>(vp + stride16);

                    float d0_1, d1_1, d2_1;
                    dot_gqa3_bf16x8(q_pk, k1, scale_log2, &d0_1, &d1_1, &d2_1);
                    u32x4 v3 = *reinterpret_cast<const u32x4*>(vp + stride24);

                    float d0_2, d1_2, d2_2;
                    dot_gqa3_bf16x8(q_pk, k2, scale_log2, &d0_2, &d1_2, &d2_2);

                    float d0_3, d1_3, d2_3;
                    dot_gqa3_bf16x8(q_pk, k3, scale_log2, &d0_3, &d1_3, &d2_3);

                    softmax_update4_gqa3(
                        m_reg, l_reg, o_reg,
                        d0_0, d1_0, d2_0,
                        d0_1, d1_1, d2_1,
                        d0_2, d1_2, d2_2,
                        d0_3, d1_3, d2_3,
                        v0, v1, v2, v3
                    );
                    kp += stride32;
                    vp += stride32;
                }
                for (; j < no_rel_end; j += 8u) {
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(kp);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(vp);
                    float dot0, dot1, dot2;
                    dot_gqa3_bf16x8(q_pk, kv4, scale_log2, &dot0, &dot1, &dot2);
                    softmax_update1_gqa3(m_reg, l_reg, o_reg, dot0, dot1, dot2, vv4);
                    kp += stride8;
                    vp += stride8;
                }
            }
        }

        // Part B: Rel-active sub-range [rel_start, pe) tiled in 128-token blocks with coalesced sRel
        if (has_rel) {
            u32 rel_start = (ps > rel_j_start) ? ps : rel_j_start;
            for (u32 t0 = rel_start; t0 < pe; t0 += 128u) {
                u32 t_end = (t0 + 128u < pe) ? (t0 + 128u) : pe;
                u32 t_len = t_end - t0;

                if (tid < t_len) {
                    u32 k_idx = t_len - 1u - tid;
                    u32 dist = (dbase - (t_end - 1u)) + tid;
                    if (has_explicit_rel) {
                        sBuf.sRel[0][k_idx] = rel_logits[(u64)(h_q0 + 0u) * rel_extent + dist] * FA_LOG2E;
                        sBuf.sRel[1][k_idx] = rel_logits[(u64)(h_q0 + 1u) * rel_extent + dist] * FA_LOG2E;
                        sBuf.sRel[2][k_idx] = rel_logits[(u64)(h_q0 + 2u) * rel_extent + dist] * FA_LOG2E;
                    } else {
                        float rb0 = 0.0f;
                        float rb1 = 0.0f;
                        float rb2 = 0.0f;
                        const u16* rp_ptr = rel_proj + dist;
                        if (d_rel == 16u) {
                            #pragma unroll
                            for (u32 u = 0u; u < 16u; ++u) {
                                float rp = bf16_to_f32(rp_ptr[(u64)u * rel_extent]);
                                rb0 = fmaf(sRS[0][u], rp, rb0);
                                rb1 = fmaf(sRS[1][u], rp, rb1);
                                rb2 = fmaf(sRS[2][u], rp, rb2);
                            }
                        } else {
                            for (u32 u = 0u; u < d_rel; ++u) {
                                float rp = bf16_to_f32(rp_ptr[(u64)u * rel_extent]);
                                rb0 = fmaf(sRS[0][u], rp, rb0);
                                rb1 = fmaf(sRS[1][u], rp, rb1);
                                rb2 = fmaf(sRS[2][u], rp, rb2);
                            }
                        }
                        sBuf.sRel[0][k_idx] = rb0;
                        sBuf.sRel[1][k_idx] = rb1;
                        sBuf.sRel[2][k_idx] = rb2;
                    }
                }
                __syncthreads();

                u32 off = sub_warp;
                if (off < t_len) {
                    const u16* kp = K_cache + (u64)(t0 + off) * kv_stride_t + h_kv_off;
                    const u16* vp = V_cache + (u64)(t0 + off) * kv_stride_t + h_kv_off;
                    u32 end_u4 = (t_len > 24u) ? (t_len - 24u) : 0u;
                    for (; off < end_u4; off += 32u) {
                        u32x4 k0 = *reinterpret_cast<const u32x4*>(kp);
                        u32x4 k1 = *reinterpret_cast<const u32x4*>(kp + stride8);
                        u32x4 k2 = *reinterpret_cast<const u32x4*>(kp + stride16);
                        u32x4 k3 = *reinterpret_cast<const u32x4*>(kp + stride24);
                        u32x4 v0 = *reinterpret_cast<const u32x4*>(vp);
                        u32x4 v1 = *reinterpret_cast<const u32x4*>(vp + stride8);

                        float d0_0, d1_0, d2_0;
                        dot_gqa3_bf16x8(q_pk, k0, scale_log2, &d0_0, &d1_0, &d2_0);
                        d0_0 += sBuf.sRel[0][off];
                        d1_0 += sBuf.sRel[1][off];
                        d2_0 += sBuf.sRel[2][off];
                        u32x4 v2 = *reinterpret_cast<const u32x4*>(vp + stride16);

                        float d0_1, d1_1, d2_1;
                        dot_gqa3_bf16x8(q_pk, k1, scale_log2, &d0_1, &d1_1, &d2_1);
                        d0_1 += sBuf.sRel[0][off + 8u];
                        d1_1 += sBuf.sRel[1][off + 8u];
                        d2_1 += sBuf.sRel[2][off + 8u];
                        u32x4 v3 = *reinterpret_cast<const u32x4*>(vp + stride24);

                        float d0_2, d1_2, d2_2;
                        dot_gqa3_bf16x8(q_pk, k2, scale_log2, &d0_2, &d1_2, &d2_2);
                        d0_2 += sBuf.sRel[0][off + 16u];
                        d1_2 += sBuf.sRel[1][off + 16u];
                        d2_2 += sBuf.sRel[2][off + 16u];

                        float d0_3, d1_3, d2_3;
                        dot_gqa3_bf16x8(q_pk, k3, scale_log2, &d0_3, &d1_3, &d2_3);
                        d0_3 += sBuf.sRel[0][off + 24u];
                        d1_3 += sBuf.sRel[1][off + 24u];
                        d2_3 += sBuf.sRel[2][off + 24u];

                        softmax_update4_gqa3(
                            m_reg, l_reg, o_reg,
                            d0_0, d1_0, d2_0,
                            d0_1, d1_1, d2_1,
                            d0_2, d1_2, d2_2,
                            d0_3, d1_3, d2_3,
                            v0, v1, v2, v3
                        );
                        kp += stride32;
                        vp += stride32;
                    }
                    for (; off < t_len; off += 8u) {
                        u32x4 kv4 = *reinterpret_cast<const u32x4*>(kp);
                        u32x4 vv4 = *reinterpret_cast<const u32x4*>(vp);
                        float dot0, dot1, dot2;
                        dot_gqa3_bf16x8(q_pk, kv4, scale_log2, &dot0, &dot1, &dot2);
                        dot0 += sBuf.sRel[0][off];
                        dot1 += sBuf.sRel[1][off];
                        dot2 += sBuf.sRel[2][off];
                        softmax_update1_gqa3(m_reg, l_reg, o_reg, dot0, dot1, dot2, vv4);
                        kp += stride8;
                        vp += stride8;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 1: In-register merge of the 2 half-warps inside each Wave32
    #pragma unroll
    for (u32 g = 0u; g < 3u; ++g) {
        float m_other = __shfl_xor(m_reg[g], 16, 32);
        float l_other = __shfl_xor(l_reg[g], 16, 32);
        float m_comb = fmaxf(m_reg[g], m_other);
        float sc_self = (l_reg[g] > 0.0f) ? exp2f(m_reg[g] - m_comb) : 0.0f;
        float sc_other = (l_other > 0.0f) ? exp2f(m_other - m_comb) : 0.0f;
        l_reg[g] = l_reg[g] * sc_self + l_other * sc_other;
        m_reg[g] = m_comb;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            float o_other = __shfl_xor(o_reg[g][c], 16, 32);
            o_reg[g][c] = o_reg[g][c] * sc_self + o_other * sc_other;
        }
    }

    // Step 2: Cross-warp reduction across the 4 warps via 6 KiB LDS (reusing sBuf)
    if (half == 0u) {
        #pragma unroll
        for (u32 g = 0u; g < 3u; ++g) {
            if (sub_lane == 0u) {
                sM[g][warp_id] = m_reg[g];
                sL[g][warp_id] = l_reg[g];
            }
            f32x4 o0 = {o_reg[g][0], o_reg[g][1], o_reg[g][2], o_reg[g][3]};
            f32x4 o1 = {o_reg[g][4], o_reg[g][5], o_reg[g][6], o_reg[g][7]};
            *reinterpret_cast<f32x4*>(&sBuf.sO[g][warp_id][d_base]) = o0;
            *reinterpret_cast<f32x4*>(&sBuf.sO[g][warp_id][d_base + 4u]) = o1;
        }
    }
    __syncthreads();

    // Step 3: Warps 0, 1, 2 reduce the 3 GQA heads in parallel and store partial_O/m/l
    if (warp_id < 3u) {
        u32 g = warp_id;
        u32 h_q = h_q0 + g;

        float m_blk = FA_NEG_INF;
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            if (sL[g][w] > 0.0f) {
                m_blk = fmaxf(m_blk, sM[g][w]);
            }
        }

        float l_blk = 0.0f;
        float sc[4];
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            if (sL[g][w] > 0.0f) {
                float s = exp2f(sM[g][w] - m_blk);
                sc[w] = s;
                l_blk += sL[g][w] * s;
            } else {
                sc[w] = 0.0f;
            }
        }

        u32 d4 = lane * 4u;
        f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {
            f32x4 ov = *reinterpret_cast<const f32x4*>(&sBuf.sO[g][w][d4]);
            acc += ov * sc[w];
        }

        u64 slot = (u64)h_q * num_splits + split_idx;
        *reinterpret_cast<f32x4*>(partial_O + slot * 128u + d4) = acc;
        if (lane == 0u) {
            partial_m[slot] = m_blk;
            partial_l[slot] = l_blk;
        }
    }
}

// ============================================================================
// 3C. Split-K FlashDecoding Stage 2: Barrier-Free 1-Wave32 Vectorized Reduce
//     Grid: (H_q, 1), Block: 32 threads (1 Wave32, 4 dims/lane via f32x4)
//     Zero __syncthreads(), zero LDS, 128-bit f32x4 loads, 64-bit BF16x4 store.
// ============================================================================

extern "C" __global__ __launch_bounds__(32) void flash_attn_decode_reduce(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    u32 H_q,
    u32 D,
    u32 num_splits
) {
    u32 h_q = blockIdx.x;
    if (h_q >= H_q) return;

    u32 lane = threadIdx.x; // 0..31 (D == 128 -> 4 elements per lane)
    const float* pm_row = partial_m + (u64)h_q * num_splits;
    const float* pl_row = partial_l + (u64)h_q * num_splits;

    float m0 = (lane < num_splits) ? pm_row[lane] : FA_NEG_INF;
    float l0 = (lane < num_splits) ? pl_row[lane] : 0.0f;
    float m1 = (lane + 32u < num_splits) ? pm_row[lane + 32u] : FA_NEG_INF;
    float l1 = (lane + 32u < num_splits) ? pl_row[lane + 32u] : 0.0f;

    float sink_log2 = (sink != nullptr) ? (sink[h_q] * FA_LOG2E) : FA_NEG_INF;
    float m_loc = (lane == 0u) ? sink_log2 : FA_NEG_INF;
    if (l0 > 0.0f) m_loc = fmaxf(m_loc, m0);
    if (l1 > 0.0f) m_loc = fmaxf(m_loc, m1);

    m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
    m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 8, 32));
    m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 4, 32));
    m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 2, 32));
    m_loc = fmaxf(m_loc, __shfl_xor(m_loc, 1, 32));
    float m_all = m_loc;

    float sc0 = (l0 > 0.0f) ? exp2f(m0 - m_all) : 0.0f;
    float sc1 = (l1 > 0.0f) ? exp2f(m1 - m_all) : 0.0f;
    float l_loc = (sink != nullptr && lane == 0u) ? exp2f(sink_log2 - m_all) : 0.0f;
    l_loc += l0 * sc0 + l1 * sc1;
    float l_all = warp_reduce_sum(l_loc);
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    sc0 *= inv_l;
    sc1 *= inv_l;

    u32 d4 = lane * 4u;
    f32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* po_base = partial_O + (u64)h_q * num_splits * D + d4;

    u32 s_lo_end = (num_splits < 32u) ? num_splits : 32u;
    for (u32 s = 0u; s < s_lo_end; ++s) {
        float sc = __shfl(sc0, (int)s, 32);
        f32x4 ov = *reinterpret_cast<const f32x4*>(po_base + (u64)s * D);
        acc += ov * sc;
    }
    for (u32 s = 32u; s < num_splits; ++s) {
        float sc = __shfl(sc1, (int)(s - 32u), 32);
        f32x4 ov = *reinterpret_cast<const f32x4*>(po_base + (u64)s * D);
        acc += ov * sc;
    }

    u32 p0 = ((u32)f32_to_bf16(acc[0])) | (((u32)f32_to_bf16(acc[1])) << 16);
    u32 p1 = ((u32)f32_to_bf16(acc[2])) | (((u32)f32_to_bf16(acc[3])) << 16);
    u32* o_ptr = reinterpret_cast<u32*>(O + (u64)h_q * D + d4);
    o_ptr[0] = p0;
    o_ptr[1] = p1;
}

// ============================================================================
// 4. 128K Chunked Global & SWA FlashAttention-2 Forward (RDNA3 WMMA, arbitrary T_q / T_kv / q_offset)
//    Used for BOTH:
//      (a) 128K Chunked Prefill (`pos_offset > 0`, `T_q >= 64`, Global & SWA-1024) at 52+ TFLOP/s!
//      (b) 128K P=3 Tiled Training Forward (`Q` streamed in 4096-token tiles against resident K/V)!
//    Grid: (H_q, ceil(T_q / 128)), Block: 256 threads (8 Wave32 warps, 16 Q rows/warp).
// ============================================================================
template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_fwd_kv_chunk_impl(
    const u16* __restrict__ Q,          // [T_q, H_q, 128] BF16
    const u16* __restrict__ K,          // [T_kv, H_kv, 128] BF16
    const u16* __restrict__ V,          // [T_kv, H_kv, 128] BF16
    const u16* __restrict__ rel_states, // [T_q, H_q, 16] BF16 or nullptr
    const u16* __restrict__ rel_proj,   // [16, rel_extent] BF16 or nullptr
    const float* __restrict__ sink,     // [H_q, T_q] (sink_is_th==0) or [T_q, H_q] (sink_is_th!=0) or nullptr
    u16* __restrict__ O,                // [T_q, H_q, 128] BF16
    float* __restrict__ LSE,            // [H_q, T_q] FP32 or nullptr
    u32 T_q,
    u32 T_kv,
    u32 q_offset,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale,
    u32 sink_is_th
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_local_start = q_blk * FA_FWD_BR;
    if (q_local_start >= T_q) return;
    u32 q_local_end = (q_local_start + FA_FWD_BR < T_q) ? (q_local_start + FA_FWD_BR) : T_q;

    u32 q_pos_start = q_offset + q_local_start;
    u32 q_pos_end_raw = q_offset + q_local_end;
    u32 q_pos_end = (q_pos_end_raw < T_kv) ? q_pos_end_raw : T_kv;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;
    const bool has_rel = (rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u);

    u32 q_local = warp_id * 16u + idx16;
    u32 i_local = q_local_start + q_local;
    u32 i_pos = q_offset + i_local;
    bool q_valid = (i_local < T_q);

    bf16x16 q_frag[8];
    f32x8 o_frag[8];
    const u16* q_row_ptr = Q + ((u64)i_local * H_q + h_q) * 128u;
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        o_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float m_reg;
    float l_reg;
    if (sink != nullptr && q_valid) {
        float sv = (sink_is_th != 0u) ? sink[(u64)i_local * H_q + h_q] : sink[(u64)h_q * T_q + i_local];
        m_reg = sv * FA_LOG2E;
        l_reg = 1.0f;
    } else {
        m_reg = FA_NEG_INF;
        l_reg = 0.0f;
    }

    __shared__ union {
        u32x4 _align16;
        u16 sK[FA_FWD_BC][FA_D_PAD];
        float sB[8][16][33];
    } uK;
    __shared__ __attribute__((aligned(16))) u16 sV_T[128][FA_FWD_VT_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_FWD_BR + FA_FWD_BC][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    u32 phase2_start = 0u;
    u32 swa_pin_tile_end = 0u;
    u32 swa_win_tile_start = 0u;
    if (!IS_SWA) {
        u32 norel_limit = has_rel
            ? ((q_pos_start + 1u > rel_extent) ? (q_pos_start + 1u - rel_extent) : 0u)
            : q_pos_start;
        if (norel_limit > q_pos_start) norel_limit = q_pos_start;
        if (norel_limit > T_kv) norel_limit = T_kv;
        u32 norel_k_end = (norel_limit / FA_FWD_BC) * FA_FWD_BC;
        phase2_start = norel_k_end;

        // Phase 1 (Global): Pure unmasked, no-rel tiles [0, norel_k_end)
        for (u32 k_start = 0u; k_start < norel_k_end; k_start += FA_FWD_BC) {
            u32x4 vv_buf[4];
            #pragma unroll
            for (u32 step = 0u; step < 4u; ++step) {
                u32 kj = row_base + step * 16u;
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                *reinterpret_cast<u32x4*>(&uK.sK[kj][d0]) = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv_buf[step] = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            #pragma unroll
            for (u32 step = 0u; step < 4u; ++step) {
                u32 k_pair = row_pair_base + step * 16u;
                store_transpose_u32x4_pair<FA_FWD_VT_PAD>(sV_T, vv_buf[step], d0, k_pair, half);
            }
            __syncthreads();

            f32x8 s_sub[4];
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                s_sub[ks] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            }
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                bf16x16 qf = q_frag[dt];
                u32 d_off = dt * 16u;
                #pragma unroll
                for (u32 ks = 0u; ks < 4u; ++ks) {
                    bf16x16 kf = load_bf16x16_lds(&uK.sK[ks * 16u + idx16][d_off]);
                    s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
                }
            }

            float m_local = FA_NEG_INF;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = s_sub[ks][r] * scale_log2;
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
            float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
            float m_new = fmaxf(m_reg, m_tile);
            float alpha = (m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f;

            float l_local = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float e = exp2f(s_sub[ks][r] - m_new);
                    s_sub[ks][r] = e;
                    l_local += e;
                }
            }
            float l_tile = l_local + __shfl_xor(l_local, 16, 32);
            l_reg = l_reg * alpha + l_tile;
            m_reg = m_new;

            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                o_frag[dt] *= alpha;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 pf = f32x8_to_bf16x16_interleaved(s_sub[ks], half);
                u32 k_off = ks * 16u;
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 vf = load_bf16x16_lds(&sV_T[d_row][k_off]);
                    o_frag[dt] = wmma_bf16(vf, pf, o_frag[dt]);
                }
            }
            __syncthreads();
        }
    } else {
        u32 win_min = (q_pos_start >= sliding_window - 1u) ? (q_pos_start - (sliding_window - 1u)) : 0u;
        swa_win_tile_start = (win_min / FA_FWD_BC) * FA_FWD_BC;
        if (pinned_prefix_len > 0u) {
            u32 pin_eff = (pinned_prefix_len < q_pos_end) ? pinned_prefix_len : q_pos_end;
            swa_pin_tile_end = ((pin_eff + FA_FWD_BC - 1u) / FA_FWD_BC) * FA_FWD_BC;
            phase2_start = 0u;
        } else {
            phase2_start = swa_win_tile_start;
        }
    }

    // Keep thread's raw BF16 rel_states[i_local, 0..15] in 8 VGPRs
    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid && has_rel) {
        const u16* rsp = rel_states + ((u64)i_local * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    // Phase 2: Rel-active + causal/SWA (with optional pinned prefix) boundary tiles
    for (u32 k_start = phase2_start; k_start < q_pos_end; ) {
        u32 k_end = (k_start + FA_FWD_BC < T_kv) ? (k_start + FA_FWD_BC) : T_kv;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = has_rel && (q_pos_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        u32x4 vv_buf[4];
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 kj = row_base + step * 16u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&uK.sK[kj][d0]) = kv4;
            vv_buf[step] = vv4;
        }
        #pragma unroll
        for (u32 step = 0u; step < 4u; ++step) {
            u32 k_pair = row_pair_base + step * 16u;
            store_transpose_u32x4_pair<FA_FWD_VT_PAD>(sV_T, vv_buf[step], d0, k_pair, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_pos_start >= k_end) ? (q_pos_start - k_end) : 0u;
            u32 dist_hi_excl = ((q_pos_end_raw - 1u) >= k_start) ? ((q_pos_end_raw - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        f32x8 s_sub[4];
        #pragma unroll
        for (u32 ks = 0u; ks < 4u; ++ks) {
            s_sub[ks] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            bf16x16 qf = q_frag[dt];
            u32 d_off = dt * 16u;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 kf = load_bf16x16_lds(&uK.sK[ks * 16u + idx16][d_off]);
                s_sub[ks] = wmma_bf16(kf, qf, s_sub[ks]);
            }
        }

        bool tile_full_unmasked = (!IS_SWA) && (k_end <= q_pos_start) && (tile_k_len == FA_FWD_BC);
        float m_local = FA_NEG_INF;
        if (tile_full_unmasked && !tile_has_rel) {
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float v = s_sub[ks][r] * scale_log2;
                    s_sub[ks][r] = v;
                    m_local = fmaxf(m_local, v);
                }
            }
        } else {
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    u32 kj = ks * 16u + half + 2u * r;
                    u32 j = k_start + kj;
                    bool att = q_valid && (kj < tile_k_len) && (j <= i_pos);
                    if (IS_SWA && att) {
                        att = (j < pinned_prefix_len) || ((i_pos - j) < sliding_window);
                    }
                    if (att) {
                        float v = s_sub[ks][r] * scale_log2;
                        if (tile_has_rel) {
                            u32 dist = i_pos - j;
                            if (dist < rel_extent) {
                                u32 dd = dist - dist_lo;
                                u32x4 rp0, rp1;
                                read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                v = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, v);
                            }
                        }
                        s_sub[ks][r] = v;
                        m_local = fmaxf(m_local, v);
                    } else {
                        s_sub[ks][r] = FA_NEG_INF;
                    }
                }
            }
        }

        float m_tile = fmaxf(m_local, __shfl_xor(m_local, 16, 32));
        bool row_active = (m_tile > (FA_NEG_INF * 0.5f));
        if (__any(row_active)) {
            float m_new = row_active ? fmaxf(m_reg, m_tile) : m_reg;
            float alpha = row_active
                ? ((m_reg > (FA_NEG_INF * 0.5f)) ? exp2f(m_reg - m_new) : 0.0f)
                : 1.0f;
            float l_local = 0.0f;
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                #pragma unroll
                for (u32 r = 0u; r < 8u; ++r) {
                    float e = (row_active && s_sub[ks][r] > (FA_NEG_INF * 0.5f))
                        ? exp2f(s_sub[ks][r] - m_new) : 0.0f;
                    s_sub[ks][r] = e;
                    l_local += e;
                }
            }
            float l_tile = l_local + __shfl_xor(l_local, 16, 32);
            if (row_active) {
                l_reg = l_reg * alpha + l_tile;
                m_reg = m_new;
            }
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                o_frag[dt] *= alpha;
            }
            #pragma unroll
            for (u32 ks = 0u; ks < 4u; ++ks) {
                bf16x16 pf = f32x8_to_bf16x16_interleaved(s_sub[ks], half);
                u32 k_off = ks * 16u;
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    bf16x16 vf = load_bf16x16_lds(&sV_T[d_row][k_off]);
                    o_frag[dt] = wmma_bf16(vf, pf, o_frag[dt]);
                }
            }
        }
        __syncthreads();
        k_start += FA_FWD_BC;
        if (IS_SWA && pinned_prefix_len > 0u && k_start >= swa_pin_tile_end && k_start < swa_win_tile_start) {
            k_start = swa_win_tile_start;
        }
    }

    {
        float inv_l = (q_valid && l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
        u16* o_row_ptr = O + ((u64)i_local * H_q + h_q) * 128u;
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            store_bf16x16_row_vec(o_row_ptr, dt * 16u, o_frag[dt], inv_l, half, q_valid);
        }
        if (q_valid && half == 0u && LSE != nullptr) {
            LSE[(u64)h_q * T_q + i_local] = m_reg * FA_LN2 + logf(l_reg);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_fwd_global_kv_chunk_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T_q, u32 T_kv, u32 q_offset, u32 H_q, u32 H_kv, u32 rel_extent, float scale, u32 sink_is_th
) {
    flash_attn_inkling_fwd_kv_chunk_impl<false>(
        Q, K, V, rel_states, rel_proj, sink, O, LSE,
        T_q, T_kv, q_offset, H_q, H_kv, rel_extent, 0u, 0u, scale, sink_is_th
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_fwd_swa_kv_chunk_d128_r16(
    const u16* __restrict__ Q,
    const u16* __restrict__ K,
    const u16* __restrict__ V,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    float* __restrict__ LSE,
    u32 T_q, u32 T_kv, u32 q_offset, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, u32 pinned_prefix_len, float scale, u32 sink_is_th
) {
    flash_attn_inkling_fwd_kv_chunk_impl<true>(
        Q, K, V, rel_states, rel_proj, sink, O, LSE,
        T_q, T_kv, q_offset, H_q, H_kv, rel_extent, sliding_window, pinned_prefix_len, scale, sink_is_th
    );
}

// ============================================================================
// 5. 128K Tiled Training Backward Kernels (RDNA3 WMMA, arbitrary T_q / T_kv / q_offset / k_offset)
//    - flash_attn_inkling_bwd_dq_{global,swa}_kv_chunk_d128_r16
//    - flash_attn_inkling_bwd_dkv_{global,swa}_chunk_f32_d128_r16 (exact FP32 accum, zero atomics!)
// ============================================================================
__device__ __forceinline__ void accum_f32x16_row(
    float* row_ptr,
    u32 d_base,
    f32x8 frag,
    float scale_mul,
    u32 half,
    bool row_valid,
    bool accumulate
) {
    if (!row_valid) return;
    #pragma unroll
    for (u32 r = 0u; r < 8u; ++r) {
        u32 col = d_base + half + 2u * r;
        float val = frag[r] * scale_mul;
        if (accumulate) {
            row_ptr[col] += val;
        } else {
            row_ptr[col] = val;
        }
    }
}

template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_bwd_dq_kv_chunk_impl(
    const u16* __restrict__ Q,          // [T_q, H_q, 128] BF16
    const u16* __restrict__ K,          // [T_kv, H_kv, 128] BF16
    const u16* __restrict__ V,          // [T_kv, H_kv, 128] BF16
    const u16* __restrict__ dO,         // [T_q, H_q, 128] BF16
    const float* __restrict__ LSE,      // [H_q, T_q] FP32
    const float* __restrict__ D_buf,    // [H_q, T_q] FP32
    const u16* __restrict__ rel_states, // [T_q, H_q, 16] BF16 or nullptr
    const u16* __restrict__ rel_proj,   // [16, rel_extent] BF16 or nullptr
    u16* __restrict__ dQ,               // [T_q, H_q, 128] BF16
    u16* __restrict__ d_rel_states,     // [T_q, H_q, 16] BF16 or nullptr
    u32 T_q,
    u32 T_kv,
    u32 q_offset,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    u32 h_q = blockIdx.x;
    u32 q_blk = (gridDim.y - 1u) - blockIdx.y;
    if (h_q >= H_q) return;

    u32 q_local_start = q_blk * FA_BWD_BR;
    if (q_local_start >= T_q) return;
    u32 q_local_end = (q_local_start + FA_BWD_BR < T_q) ? (q_local_start + FA_BWD_BR) : T_q;

    u32 q_pos_start = q_offset + q_local_start;
    u32 q_pos_end_raw = q_offset + q_local_end;
    u32 q_pos_end = (q_pos_end_raw < T_kv) ? q_pos_end_raw : T_kv;

    u32 gqa_ratio = H_q / H_kv;
    u32 h_kv = h_q / gqa_ratio;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    const float scale_log2 = scale * FA_LOG2E;
    const bool has_rel = (rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u);

    u32 q_local = warp_id * 16u + idx16;
    u32 i_local = q_local_start + q_local;
    u32 i_pos = q_offset + i_local;
    bool q_valid = (i_local < T_q);
    const u16* q_row_ptr = Q + ((u64)i_local * H_q + h_q) * 128u;
    const u16* do_row_ptr = dO + ((u64)i_local * H_q + h_q) * 128u;

    bf16x16 q_frag[8];
    f32x8 dq_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (q_valid) {
            q_frag[dt] = load_bf16x16_gmem(q_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) q_frag[dt][k] = 0;
        }
        dq_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    float neg_lse_log2 = 0.0f;
    float D_val = 0.0f;
    if (q_valid) {
        u64 meta_off = (u64)h_q * T_q + i_local;
        neg_lse_log2 = -LSE[meta_off] * FA_LOG2E;
        D_val = D_buf[meta_off];
    }

    __shared__ union {
        u32x4 _align16;
        struct {
            u16 sK[FA_BWD_TILE_K][FA_D_PAD];
            u16 sV[FA_BWD_TILE_K][FA_D_PAD];
        } kv;
        float sB[8][16][33];
        u16   sDS[8][16][48];
    } uKV;
    __shared__ __attribute__((aligned(16))) u16 sK_T[128][FA_BWD_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BR + FA_BWD_TILE_K][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    u32 phase2_start = 0u;
    u32 swa_pin_tile_end = 0u;
    u32 swa_win_tile_start = 0u;
    if (!IS_SWA) {
        u32 norel_limit = has_rel
            ? ((q_pos_start + 1u > rel_extent) ? (q_pos_start + 1u - rel_extent) : 0u)
            : q_pos_start;
        if (norel_limit > q_pos_start) norel_limit = q_pos_start;
        if (norel_limit > T_kv) norel_limit = T_kv;
        u32 norel_k_end = (norel_limit / FA_BWD_TILE_K) * FA_BWD_TILE_K;
        phase2_start = norel_k_end;

        if (norel_k_end > 0u) {
            bf16x16 do_frag[8];
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                if (q_valid) {
                    do_frag[dt] = load_bf16x16_gmem(do_row_ptr + dt * 16u);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) do_frag[dt][k] = 0;
                }
            }

            for (u32 k_start = 0u; k_start < norel_k_end; k_start += FA_BWD_TILE_K) {
                u32x4 kv_buf[2];
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 kj = row_base + step * 16u;
                    u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
                    *reinterpret_cast<u32x4*>(&uKV.kv.sK[kj][d0]) = kv4;
                    *reinterpret_cast<u32x4*>(&uKV.kv.sV[kj][d0]) = vv4;
                    kv_buf[step] = kv4;
                }
                #pragma unroll
                for (u32 step = 0u; step < 2u; ++step) {
                    u32 k_pair = row_pair_base + step * 16u;
                    store_transpose_u32x4_pair<FA_BWD_T_PAD>(sK_T, kv_buf[step], d0, k_pair, half);
                }
                __syncthreads();

                f32x8 s_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
                f32x8 dp_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_off = dt * 16u;
                    bf16x16 qf = q_frag[dt];
                    s_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[idx16][d_off]), qf, s_sub[0]);
                    s_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[16u + idx16][d_off]), qf, s_sub[1]);
                    bf16x16 dof = do_frag[dt];
                    dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[idx16][d_off]), dof, dp_sub[0]);
                    dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[16u + idx16][d_off]), dof, dp_sub[1]);
                }
                #pragma unroll
                for (u32 ks = 0u; ks < 2u; ++ks) {
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        float p_ij = exp2f(fmaf(s_sub[ks][r], scale_log2, neg_lse_log2));
                        s_sub[ks][r] = p_ij * (dp_sub[ks][r] - D_val);
                    }
                }
                bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][0]), ds0_bf16, dq_frag[dt]);
                }
                bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
                #pragma unroll
                for (u32 dt = 0u; dt < 8u; ++dt) {
                    u32 d_row = dt * 16u + idx16;
                    dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][16]), ds1_bf16, dq_frag[dt]);
                }
                __syncthreads();
            }
        }
    } else {
        u32 win_min = (q_pos_start >= sliding_window - 1u) ? (q_pos_start - (sliding_window - 1u)) : 0u;
        swa_win_tile_start = (win_min / FA_BWD_TILE_K) * FA_BWD_TILE_K;
        if (pinned_prefix_len > 0u) {
            u32 pin_eff = (pinned_prefix_len < q_pos_end) ? pinned_prefix_len : q_pos_end;
            swa_pin_tile_end = ((pin_eff + FA_BWD_TILE_K - 1u) / FA_BWD_TILE_K) * FA_BWD_TILE_K;
            phase2_start = 0u;
        } else {
            phase2_start = swa_win_tile_start;
        }
    }

    u32x4 rs0 = {0u, 0u, 0u, 0u};
    u32x4 rs1 = {0u, 0u, 0u, 0u};
    if (q_valid && has_rel) {
        const u16* rsp = rel_states + ((u64)i_local * H_q + h_q) * 16u;
        rs0 = *reinterpret_cast<const u32x4*>(rsp);
        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
    }

    f32x8 drs_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const bool accum_drs = (d_rel_states != nullptr && has_rel);

    for (u32 k_start = phase2_start; k_start < q_pos_end; ) {
        u32 k_end = (k_start + FA_BWD_TILE_K < T_kv) ? (k_start + FA_BWD_TILE_K) : T_kv;
        u32 tile_k_len = k_end - k_start;
        bool tile_has_rel = has_rel && (q_pos_start < k_end + rel_extent - 1u);
        u32 dist_lo = 0u;

        u32x4 kv_buf[2];
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 kj = row_base + step * 16u;
            u32x4 kv4 = {0u, 0u, 0u, 0u};
            u32x4 vv4 = {0u, 0u, 0u, 0u};
            if (kj < tile_k_len) {
                u64 kv_off = ((u64)(k_start + kj) * H_kv + h_kv) * 128u + d0;
                kv4 = *reinterpret_cast<const u32x4*>(K + kv_off);
                vv4 = *reinterpret_cast<const u32x4*>(V + kv_off);
            }
            *reinterpret_cast<u32x4*>(&uKV.kv.sK[kj][d0]) = kv4;
            *reinterpret_cast<u32x4*>(&uKV.kv.sV[kj][d0]) = vv4;
            kv_buf[step] = kv4;
        }
        #pragma unroll
        for (u32 step = 0u; step < 2u; ++step) {
            u32 k_pair = row_pair_base + step * 16u;
            store_transpose_u32x4_pair<FA_BWD_T_PAD>(sK_T, kv_buf[step], d0, k_pair, half);
        }

        if (tile_has_rel) {
            dist_lo = (q_pos_start >= k_end) ? (q_pos_start - k_end) : 0u;
            u32 dist_hi_excl = ((q_pos_end_raw - 1u) >= k_start) ? ((q_pos_end_raw - 1u) - k_start + 1u) : 0u;
            if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
            u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
            load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
        }
        __syncthreads();

        f32x8 s_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
        f32x8 dp_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            u32 d_off = dt * 16u;
            bf16x16 qf = q_frag[dt];
            s_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[idx16][d_off]), qf, s_sub[0]);
            s_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sK[16u + idx16][d_off]), qf, s_sub[1]);
            bf16x16 dof;
            if (q_valid) {
                dof = load_bf16x16_gmem(do_row_ptr + d_off);
            } else {
                #pragma unroll
                for (u32 k = 0u; k < 16u; ++k) dof[k] = 0;
            }
            dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[idx16][d_off]), dof, dp_sub[0]);
            dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uKV.kv.sV[16u + idx16][d_off]), dof, dp_sub[1]);
        }

        #pragma unroll
        for (u32 ks = 0u; ks < 2u; ++ks) {
            u32 k_sub_off = ks * 16u;
            #pragma unroll
            for (u32 r = 0u; r < 8u; ++r) {
                u32 kj = k_sub_off + half + 2u * r;
                u32 j = k_start + kj;
                bool att = q_valid && (kj < tile_k_len) && (j <= i_pos) && (!IS_SWA || (j < pinned_prefix_len) || ((i_pos - j) < sliding_window));
                float ds_ij = 0.0f;
                u32 dd_self = 0xFFFFFFFFu;
                u32x4 rp0 = {0u, 0u, 0u, 0u};
                u32x4 rp1 = {0u, 0u, 0u, 0u};
                if (att) {
                    float sc = fmaf(s_sub[ks][r], scale_log2, neg_lse_log2);
                    if (tile_has_rel) {
                        u32 dist = i_pos - j;
                        if (dist < rel_extent) {
                            dd_self = dist - dist_lo;
                            read_srp_swizzled(sRP, dd_self, &rp0, &rp1);
                            sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                        }
                    }
                    float p_ij = exp2f(sc);
                    ds_ij = p_ij * (dp_sub[ks][r] - D_val);
                }
                s_sub[ks][r] = ds_ij;
                if (tile_has_rel && accum_drs) {
                    float ds_other = __shfl_xor(ds_ij, 16, 32);
                    u32 dd_other = __shfl_xor(dd_self, 16, 32);
                    if (dd_self != 0xFFFFFFFFu) {
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            u32 bv0 = rp0[w];
                            u32 bv1 = rp1[w];
                            float v0 = (half == 0u) ? __uint_as_float(bv0 << 16) : __uint_as_float(bv0 & 0xffff0000u);
                            float v1 = (half == 0u) ? __uint_as_float(bv1 << 16) : __uint_as_float(bv1 & 0xffff0000u);
                            drs_frag[w]      = fmaf(ds_ij, v0, drs_frag[w]);
                            drs_frag[w + 4u] = fmaf(ds_ij, v1, drs_frag[w + 4u]);
                        }
                    }
                    if (dd_other != 0xFFFFFFFFu) {
                        u32x4 orp0, orp1;
                        read_srp_swizzled(sRP, dd_other, &orp0, &orp1);
                        #pragma unroll
                        for (u32 w = 0u; w < 4u; ++w) {
                            u32 bv0 = orp0[w];
                            u32 bv1 = orp1[w];
                            float v0 = (half == 0u) ? __uint_as_float(bv0 << 16) : __uint_as_float(bv0 & 0xffff0000u);
                            float v1 = (half == 0u) ? __uint_as_float(bv1 << 16) : __uint_as_float(bv1 & 0xffff0000u);
                            drs_frag[w]      = fmaf(ds_other, v0, drs_frag[w]);
                            drs_frag[w + 4u] = fmaf(ds_other, v1, drs_frag[w + 4u]);
                        }
                    }
                }
            }
        }

        bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            u32 d_row = dt * 16u + idx16;
            dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][0]), ds0_bf16, dq_frag[dt]);
        }
        bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
        #pragma unroll
        for (u32 dt = 0u; dt < 8u; ++dt) {
            u32 d_row = dt * 16u + idx16;
            dq_frag[dt] = wmma_bf16(load_bf16x16_lds(&sK_T[d_row][16]), ds1_bf16, dq_frag[dt]);
        }
        __syncthreads();
        k_start += FA_BWD_TILE_K;
        if (IS_SWA && pinned_prefix_len > 0u && k_start >= swa_pin_tile_end && k_start < swa_win_tile_start) {
            k_start = swa_win_tile_start;
        }
    }

    u16* dq_row = dQ + ((u64)i_local * H_q + h_q) * 128u;
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        store_bf16x16_row_vec(dq_row, dt * 16u, dq_frag[dt], scale, half, q_valid);
    }
    if (d_rel_states != nullptr) {
        u16* drs_row = d_rel_states + ((u64)i_local * H_q + h_q) * 16u;
        store_bf16x16_row_vec(drs_row, 0u, drs_frag, 1.0f, half, q_valid);
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dq_global_kv_chunk_d128_r16(
    const u16* __restrict__ Q, const u16* __restrict__ K, const u16* __restrict__ V,
    const u16* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states, const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ, u16* __restrict__ d_rel_states,
    u32 T_q, u32 T_kv, u32 q_offset, u32 H_q, u32 H_kv, u32 rel_extent, float scale
) {
    flash_attn_inkling_bwd_dq_kv_chunk_impl<false>(
        Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dQ, d_rel_states,
        T_q, T_kv, q_offset, H_q, H_kv, rel_extent, 0u, 0u, scale
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dq_swa_kv_chunk_d128_r16(
    const u16* __restrict__ Q, const u16* __restrict__ K, const u16* __restrict__ V,
    const u16* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states, const u16* __restrict__ rel_proj,
    u16* __restrict__ dQ, u16* __restrict__ d_rel_states,
    u32 T_q, u32 T_kv, u32 q_offset, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, u32 pinned_prefix_len, float scale
) {
    flash_attn_inkling_bwd_dq_kv_chunk_impl<true>(
        Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dQ, d_rel_states,
        T_q, T_kv, q_offset, H_q, H_kv, rel_extent, sliding_window, pinned_prefix_len, scale
    );
}

template<bool IS_SWA>
__device__ __forceinline__ void flash_attn_inkling_bwd_dkv_chunk_f32_impl(
    const u16* __restrict__ Q,          // [T_q, H_q, 128] BF16
    const u16* __restrict__ K,          // [T_k, H_kv, 128] BF16
    const u16* __restrict__ V,          // [T_k, H_kv, 128] BF16
    const u16* __restrict__ dO,         // [T_q, H_q, 128] BF16
    const float* __restrict__ LSE,      // [H_q, T_q] FP32
    const float* __restrict__ D_buf,    // [H_q, T_q] FP32
    const u16* __restrict__ rel_states, // [T_q, H_q, 16] BF16 or nullptr
    const u16* __restrict__ rel_proj,   // [16, rel_extent] BF16 or nullptr
    float* __restrict__ dK_f32,         // [T_k, H_kv, 128] FP32
    float* __restrict__ dV_f32,         // [T_k, H_kv, 128] FP32
    u32 T_q,
    u32 q_offset,
    u32 T_k,
    u32 k_offset,
    u32 H_q,
    u32 H_kv,
    u32 rel_extent,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale,
    u32 accumulate
) {
    u32 h_kv = blockIdx.x;
    u32 k_blk = blockIdx.y;
    if (h_kv >= H_kv) return;

    u32 k_local_start = k_blk * FA_BWD_BC;
    if (k_local_start >= T_k) return;
    u32 k_local_end = (k_local_start + FA_BWD_BC < T_k) ? (k_local_start + FA_BWD_BC) : T_k;

    u32 k_pos_start = k_offset + k_local_start;
    u32 k_pos_end = k_offset + k_local_end;

    // Intersect query chunk [q_offset, q_offset + T_q) with legal query range for this key block.
    // Any key block containing pinned prefix keys (`k_pos_start < pinned_prefix_len`) is attended
    // by all queries `i_pos >= j_pos` up to `q_chunk_end_pos`.
    u32 q_chunk_end_pos = q_offset + T_q;
    u32 legal_q_lo = k_pos_start;
    u32 legal_q_hi = (IS_SWA && k_pos_start >= pinned_prefix_len) ? (k_pos_end + sliding_window - 1u) : q_chunk_end_pos;
    if (legal_q_hi > q_chunk_end_pos) legal_q_hi = q_chunk_end_pos;

    u32 tid = threadIdx.x;
    u32 warp_id = tid >> 5;
    u32 lane = tid & 31u;
    u32 idx16 = lane & 15u;
    u32 half = lane >> 4;
    u32 gqa_ratio = H_q / H_kv;
    const float scale_log2 = scale * FA_LOG2E;
    const bool has_rel = (rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u);

    u32 j_local = k_local_start + warp_id * 16u + idx16;
    u32 j_pos = k_offset + j_local;
    bool k_valid = (j_local < T_k);

    if (legal_q_hi <= q_offset || legal_q_lo >= legal_q_hi || q_chunk_end_pos <= legal_q_lo) {
        if (accumulate == 0u && k_valid) {
            float* dk_row = dK_f32 + ((u64)j_local * H_kv + h_kv) * 128u;
            float* dv_row = dV_f32 + ((u64)j_local * H_kv + h_kv) * 128u;
            f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                accum_f32x16_row(dk_row, dt * 16u, z8, 1.0f, half, true, false);
                accum_f32x16_row(dv_row, dt * 16u, z8, 1.0f, half, true, false);
            }
        }
        return;
    }

    u32 q_loc_lo = (legal_q_lo > q_offset) ? (legal_q_lo - q_offset) : 0u;
    u32 q_loc_hi = legal_q_hi - q_offset;

    const u16* k_row_ptr = K + ((u64)j_local * H_kv + h_kv) * 128u;
    const u16* v_row_ptr = V + ((u64)j_local * H_kv + h_kv) * 128u;

    bf16x16 k_frag[8];
    f32x8 dk_frag[8];
    f32x8 dv_frag[8];
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        if (k_valid) {
            k_frag[dt] = load_bf16x16_gmem(k_row_ptr + dt * 16u);
        } else {
            #pragma unroll
            for (u32 k = 0u; k < 16u; ++k) k_frag[dt][k] = 0;
        }
        dk_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        dv_frag[dt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    __shared__ union {
        u32x4 _align16;
        struct {
            u16 sQ[FA_BWD_TILE_K][FA_D_PAD];
            u16 sdO[FA_BWD_TILE_K][FA_D_PAD];
        } qdo;
    } uQDO;
    __shared__ __attribute__((aligned(16))) u16 sQ_T[128][FA_BWD_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sdO_T[128][FA_BWD_T_PAD];
    __shared__ __attribute__((aligned(16))) u16 sRP[FA_BWD_BC + FA_BWD_TILE_K][16];

    u32 col_grp = tid & 15u;
    u32 row_base = tid >> 4;
    u32 row_pair_base = row_base & ~1u;
    u32 d0 = col_grp * 8u;

    for (u32 h_g = 0u; h_g < gqa_ratio; ++h_g) {
        u32 h_q = h_kv * gqa_ratio + h_g;

        for (u32 q_loc_start = q_loc_lo; q_loc_start < q_loc_hi; q_loc_start += FA_BWD_TILE_K) {
            u32 q_loc_end = (q_loc_start + FA_BWD_TILE_K < q_loc_hi) ? (q_loc_start + FA_BWD_TILE_K) : q_loc_hi;
            u32 tile_q_len = q_loc_end - q_loc_start;
            u32 q_pos_start = q_offset + q_loc_start;
            u32 q_pos_end = q_offset + q_loc_end;
            bool tile_has_rel = has_rel && (q_pos_start < k_pos_end + rel_extent - 1u);
            u32 dist_lo = 0u;

            u32x4 qv_buf[2];
            u32x4 dov_buf[2];
            #pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 qi = row_base + step * 16u;
                u32x4 qv4 = {0u, 0u, 0u, 0u};
                u32x4 dov4 = {0u, 0u, 0u, 0u};
                if (qi < tile_q_len) {
                    u64 q_off = ((u64)(q_loc_start + qi) * H_q + h_q) * 128u + d0;
                    qv4 = *reinterpret_cast<const u32x4*>(Q + q_off);
                    dov4 = *reinterpret_cast<const u32x4*>(dO + q_off);
                }
                *reinterpret_cast<u32x4*>(&uQDO.qdo.sQ[qi][d0]) = qv4;
                *reinterpret_cast<u32x4*>(&uQDO.qdo.sdO[qi][d0]) = dov4;
                qv_buf[step] = qv4;
                dov_buf[step] = dov4;
            }
            #pragma unroll
            for (u32 step = 0u; step < 2u; ++step) {
                u32 q_pair = row_pair_base + step * 16u;
                store_transpose_u32x4_pair<FA_BWD_T_PAD>(sQ_T, qv_buf[step], d0, q_pair, half);
                store_transpose_u32x4_pair<FA_BWD_T_PAD>(sdO_T, dov_buf[step], d0, q_pair, half);
            }

            if (tid < FA_BWD_TILE_K) {
                f32x2 md = {0.0f, 0.0f};
                if (tid < tile_q_len) {
                    u64 meta_off = (u64)h_q * T_q + (q_loc_start + tid);
                    md[0] = -LSE[meta_off] * FA_LOG2E;
                    md[1] = D_buf[meta_off];
                }
                *reinterpret_cast<f32x2*>(&sQ_T[tid][32]) = md;
            }
            if (tile_has_rel) {
                if (tid < FA_BWD_TILE_K) {
                    u32x4 rs0 = {0u, 0u, 0u, 0u};
                    u32x4 rs1 = {0u, 0u, 0u, 0u};
                    if (tid < tile_q_len) {
                        const u16* rsp = rel_states + ((u64)(q_loc_start + tid) * H_q + h_q) * 16u;
                        rs0 = *reinterpret_cast<const u32x4*>(rsp);
                        rs1 = *reinterpret_cast<const u32x4*>(rsp + 8u);
                    }
                    *reinterpret_cast<u32x4*>(&sQ_T[32u + tid][32])  = rs0;
                    *reinterpret_cast<u32x4*>(&sdO_T[32u + tid][32]) = rs1;
                }
                dist_lo = (q_pos_start >= k_pos_end) ? (q_pos_start - k_pos_end) : 0u;
                u32 dist_hi_excl = ((q_pos_end - 1u) >= k_pos_start) ? ((q_pos_end - 1u) - k_pos_start + 1u) : 0u;
                if (dist_hi_excl > rel_extent) dist_hi_excl = rel_extent;
                u32 n_dist = (dist_hi_excl > dist_lo) ? (dist_hi_excl - dist_lo) : 0u;
                load_srp_swizzled(sRP, rel_proj, rel_extent, dist_lo, n_dist, tid);
            }
            __syncthreads();

            f32x8 s_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
            f32x8 dp_sub[2] = {{0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}, {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}};
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_off = dt * 16u;
                bf16x16 kf = k_frag[dt];
                s_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[idx16][d_off]), kf, s_sub[0]);
                s_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sQ[16u + idx16][d_off]), kf, s_sub[1]);
                bf16x16 vf;
                if (k_valid) {
                    vf = load_bf16x16_gmem(v_row_ptr + d_off);
                } else {
                    #pragma unroll
                    for (u32 k = 0u; k < 16u; ++k) vf[k] = 0;
                }
                dp_sub[0] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[idx16][d_off]), vf, dp_sub[0]);
                dp_sub[1] = wmma_bf16(load_bf16x16_lds(&uQDO.qdo.sdO[16u + idx16][d_off]), vf, dp_sub[1]);
            }

            bool tile_full_unmasked =
                (!IS_SWA) &&
                !tile_has_rel &&
                (k_pos_end <= q_pos_start) &&
                (tile_q_len == FA_BWD_TILE_K);
            if (tile_full_unmasked) {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                        float p_ij = exp2f(fmaf(s_sub[qs][r], scale_log2, md[0]));
                        s_sub[qs][r] = p_ij;
                        dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                    }
                }
            } else {
                #pragma unroll
                for (u32 qs = 0u; qs < 2u; ++qs) {
                    u32 q_sub_off = qs * 16u;
                    #pragma unroll
                    for (u32 r = 0u; r < 8u; ++r) {
                        u32 qi = q_sub_off + half + 2u * r;
                        u32 i_pos = q_pos_start + qi;
                        bool att = k_valid && (qi < tile_q_len) && (i_pos >= j_pos) && (!IS_SWA || (j_pos < pinned_prefix_len) || ((i_pos - j_pos) < sliding_window));
                        if (att) {
                            f32x2 md = *reinterpret_cast<const f32x2*>(&sQ_T[qi][32]);
                            float sc = fmaf(s_sub[qs][r], scale_log2, md[0]);
                            if (tile_has_rel) {
                                u32 dist = i_pos - j_pos;
                                if (dist < rel_extent) {
                                    u32 dd = dist - dist_lo;
                                    u32x4 rp0, rp1;
                                    read_srp_swizzled(sRP, dd, &rp0, &rp1);
                                    u32x4 rs0 = *reinterpret_cast<const u32x4*>(&sQ_T[32u + qi][32]);
                                    u32x4 rs1 = *reinterpret_cast<const u32x4*>(&sdO_T[32u + qi][32]);
                                    sc = fmaf(dot_bf16x16_u32x4(rs0, rs1, rp0, rp1), FA_LOG2E, sc);
                                }
                            }
                            float p_ij = exp2f(sc);
                            s_sub[qs][r] = p_ij;
                            dp_sub[qs][r] = p_ij * (dp_sub[qs][r] - md[1]);
                        } else {
                            s_sub[qs][r] = 0.0f;
                            dp_sub[qs][r] = 0.0f;
                        }
                    }
                }
            }

            bf16x16 p0_bf16 = f32x8_to_bf16x16_interleaved(s_sub[0], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][0]), p0_bf16, dv_frag[dt]);
            }
            bf16x16 p1_bf16 = f32x8_to_bf16x16_interleaved(s_sub[1], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dv_frag[dt] = wmma_bf16(load_bf16x16_lds(&sdO_T[d_row][16]), p1_bf16, dv_frag[dt]);
            }
            bf16x16 ds0_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[0], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][0]), ds0_bf16, dk_frag[dt]);
            }
            bf16x16 ds1_bf16 = f32x8_to_bf16x16_interleaved(dp_sub[1], half);
            #pragma unroll
            for (u32 dt = 0u; dt < 8u; ++dt) {
                u32 d_row = dt * 16u + idx16;
                dk_frag[dt] = wmma_bf16(load_bf16x16_lds(&sQ_T[d_row][16]), ds1_bf16, dk_frag[dt]);
            }
            __syncthreads();
        }
    }

    float* dk_row = dK_f32 + ((u64)j_local * H_kv + h_kv) * 128u;
    float* dv_row = dV_f32 + ((u64)j_local * H_kv + h_kv) * 128u;
    bool acc = (accumulate != 0u);
    #pragma unroll
    for (u32 dt = 0u; dt < 8u; ++dt) {
        accum_f32x16_row(dk_row, dt * 16u, dk_frag[dt], scale, half, k_valid, acc);
        accum_f32x16_row(dv_row, dt * 16u, dv_frag[dt], 1.0f, half, k_valid, acc);
    }
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dkv_global_chunk_f32_d128_r16(
    const u16* __restrict__ Q, const u16* __restrict__ K, const u16* __restrict__ V,
    const u16* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states, const u16* __restrict__ rel_proj,
    float* __restrict__ dK_f32, float* __restrict__ dV_f32,
    u32 T_q, u32 q_offset, u32 T_k, u32 k_offset, u32 H_q, u32 H_kv, u32 rel_extent, float scale, u32 accumulate
) {
    flash_attn_inkling_bwd_dkv_chunk_f32_impl<false>(
        Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dK_f32, dV_f32,
        T_q, q_offset, T_k, k_offset, H_q, H_kv, rel_extent, 0u, 0u, scale, accumulate
    );
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_inkling_bwd_dkv_swa_chunk_f32_d128_r16(
    const u16* __restrict__ Q, const u16* __restrict__ K, const u16* __restrict__ V,
    const u16* __restrict__ dO, const float* __restrict__ LSE, const float* __restrict__ D_buf,
    const u16* __restrict__ rel_states, const u16* __restrict__ rel_proj,
    float* __restrict__ dK_f32, float* __restrict__ dV_f32,
    u32 T_q, u32 q_offset, u32 T_k, u32 k_offset, u32 H_q, u32 H_kv, u32 rel_extent, u32 sliding_window, u32 pinned_prefix_len, float scale, u32 accumulate
) {
    flash_attn_inkling_bwd_dkv_chunk_f32_impl<true>(
        Q, K, V, dO, LSE, D_buf, rel_states, rel_proj, dK_f32, dV_f32,
        T_q, q_offset, T_k, k_offset, H_q, H_kv, rel_extent, sliding_window, pinned_prefix_len, scale, accumulate
    );
}
