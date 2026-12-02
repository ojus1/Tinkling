// Self-contained HIP kernels for Inkling-2-Mini Loop & Residual blocks:
//   1. Block Attention Residuals (Inkling2LoopBlockAttentionResidual, Q=1 or Q=3) fwd + bwd
//   2. Cross-Pass Message Attention Residual (Inkling2LoopMessageAttentionResidual, Q=4) fwd + bwd
//   3. Rank-64 Loop Message Gate (Inkling2LoopMessageGate) fwd + bwd
// Compiles cleanly via hipRTC with --offload-arch=gfx1100 -O3 and ZERO system HIP headers.

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(unsigned int packed2) {
    return __uint_as_float(packed2 << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(unsigned int packed2) {
    return __uint_as_float(packed2 & 0xFFFF0000u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16);
}

struct __attribute__((aligned(16))) f32x4 {
    float x, y, z, w;
};

struct __attribute__((aligned(8))) u16x4 {
    unsigned short x, y, z, w;
};

struct __attribute__((aligned(8))) u32x2 {
    unsigned int x, y;
};

struct __attribute__((aligned(16))) u32x4 {
    unsigned int x, y, z, w;
};

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float out;
    asm("v_rcp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    const float e = exp2f(-2.8853900817779268147f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
}

__device__ __forceinline__ void fast_atomic_add_f32(float* addr, float val) {
    __builtin_amdgcn_global_atomic_fadd_f32(addr, val);
}

__device__ __forceinline__ float warp_reduce_sum_32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* sh_warp) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum_32(val);
    if (lane == 0) sh_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? sh_warp[lane] : 0.0f;
        val = warp_reduce_sum_32(val);
        if (lane == 0) sh_warp[0] = val;
    }
    __syncthreads();
    float res = sh_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_reduce_sum_n_256(
    float* vals,
    int n_vals,
    float sh_warp[10][8]
) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int i = 0; i < n_vals; ++i) {
        float v = warp_reduce_sum_32(vals[i]);
        if (lane == 0) sh_warp[i][wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        for (int i = 0; i < n_vals; ++i) {
            float s = (lane < 8) ? sh_warp[i][lane] : 0.0f;
            s = warp_reduce_sum_32(s);
            if (lane == 0) sh_warp[i][0] = s;
        }
    }
    __syncthreads();
    for (int i = 0; i < n_vals; ++i) {
        vals[i] = sh_warp[i][0];
    }
    __syncthreads();
}

// ============================================================================
// 1. Block Attention Residual & Cross-Pass Message Attention Residual (FP32)
// ============================================================================
// Exact formula from reference_modeling_inkling2_loop.py:
//   stacked = cat([block_states[t, 0..N_blocks-1], partial_state[t]], dim=-2)  // [T, S, D], S = N_blocks + 1
//   v[s]    = UnweightedRMSNorm(stacked[s], eps)                               // attn_res_normalize_values = true
//   score[q, s] = (dot(queries[q], v[s])) * (1 / sqrt(D))
//   p[q, :] = softmax(score[q, :])
//   out[t, q, d] = sum_s p[q, s] * v[s, d]
//
// Supports:
//   - Inkling2LoopBlockAttentionResidual (Q=1 for sliding/mlp/final, Q=3 for full-attn Q/K/V)
//   - Inkling2LoopMessageAttentionResidual (Q=4, pass queries = &all_queries[loop_layer_idx * 4 * D])
// Constraints: S = N_blocks + 1 <= 16, Q <= 4.
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void block_attn_res_fwd(
    const float* __restrict__ block_states,  // [T, N_blocks, D] (may be nullptr if N_blocks == 0)
    const float* __restrict__ partial_state, // [T, D]
    const float* __restrict__ queries,       // [Q, D] FP32
    float* __restrict__ out,                 // [T, Q, D] FP32
    int T,
    int N_blocks,
    int Q,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int S = N_blocks + 1;
    const float scale = rsqrtf((float)D);
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_warp[10][8];
    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_w[4][16]; // probs[q][s] * inv_rms[s]

    const float* part_row = partial_state + (long long)t * D;
    const float* blk_base = (N_blocks > 0) ? (block_states + (long long)t * N_blocks * D) : nullptr;
    float* out_base       = out + (long long)t * Q * D;

    const bool can_vec4 =
        ((D & 3) == 0) &&
        ((((unsigned long long)part_row | (unsigned long long)queries | (unsigned long long)out_base |
           (N_blocks > 0 ? (unsigned long long)blk_base : 0ULL)) & 15ULL) == 0ULL);
    const int D4 = D >> 2;

    // Step 1: Single pass per state s: compute sum_sq and dot(queries[q], x[s]) simultaneously
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks) ? (blk_base + (long long)s * D) : part_row;

        float vals[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (can_vec4) {
            const f32x4* x4 = reinterpret_cast<const f32x4*>(x_ptr);
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                f32x4 xv = x4[i];
                vals[0] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                for (int q = 0; q < Q; ++q) {
                    const f32x4* q4 = reinterpret_cast<const f32x4*>(queries + (long long)q * D);
                    f32x4 qv = q4[i];
                    vals[1 + q] += qv.x * xv.x + qv.y * xv.y + qv.z * xv.z + qv.w * xv.w;
                }
            }
        } else {
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float x = x_ptr[d];
                vals[0] += x * x;
                for (int q = 0; q < Q; ++q) {
                    vals[1 + q] += queries[(long long)q * D + d] * x;
                }
            }
        }

        block_reduce_sum_n_256(vals, 1 + Q, sh_warp);
        if (threadIdx.x == 0) {
            float inv_rms = rsqrtf(vals[0] * inv_D + eps);
            sh_inv_rms[s] = inv_rms;
            float inv_rms_scale = inv_rms * scale;
            for (int q = 0; q < Q; ++q) {
                sh_scores[q][s] = vals[1 + q] * inv_rms_scale;
            }
        }
    }
    __syncthreads();

    // Step 2: Softmax over S for each q and pre-multiply by inv_rms[s]
    if (threadIdx.x == 0) {
        for (int q = 0; q < Q; ++q) {
            float m = -3.402823466e+38f;
            for (int s = 0; s < S; ++s) {
                if (sh_scores[q][s] > m) m = sh_scores[q][s];
            }
            float sum_e = 0.0f;
            float e_arr[16];
            for (int s = 0; s < S; ++s) {
                float e = expf(sh_scores[q][s] - m);
                e_arr[s] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            for (int s = 0; s < S; ++s) {
                sh_w[q][s] = (e_arr[s] * inv_e) * sh_inv_rms[s];
            }
        }
    }
    __syncthreads();

    // Step 3: Vectorized weighted sum out[t, q, d] = sum_s sh_w[q][s] * x[s, d]
    if (can_vec4) {
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            f32x4 acc[4];
            for (int q = 0; q < Q; ++q) {
                acc[q] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
            for (int s = 0; s < S; ++s) {
                const f32x4* x4 = reinterpret_cast<const f32x4*>((s < N_blocks) ? (blk_base + (long long)s * D) : part_row);
                f32x4 xv = x4[i];
                for (int q = 0; q < Q; ++q) {
                    float w = sh_w[q][s];
                    acc[q].x = fmaf(w, xv.x, acc[q].x);
                    acc[q].y = fmaf(w, xv.y, acc[q].y);
                    acc[q].z = fmaf(w, xv.z, acc[q].z);
                    acc[q].w = fmaf(w, xv.w, acc[q].w);
                }
            }
            for (int q = 0; q < Q; ++q) {
                f32x4* out4 = reinterpret_cast<f32x4*>(out_base + (long long)q * D);
                out4[i] = acc[q];
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < S; ++s) {
                const float* x_ptr = (s < N_blocks) ? (blk_base + (long long)s * D) : part_row;
                float x = x_ptr[d];
                for (int q = 0; q < Q; ++q) {
                    acc[q] = fmaf(sh_w[q][s], x, acc[q]);
                }
            }
            for (int q = 0; q < Q; ++q) {
                out_base[(long long)q * D + d] = acc[q];
            }
        }
    }
}

// Exact Backward of Block Attention Residual & Message Attention Residual:
// Computes exact d_block_states, d_partial_state, and optionally d_queries (if non-null).
// If accumulate_block_grad != 0, adds into d_block_states; otherwise overwrites.
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void block_attn_res_bwd(
    const float* __restrict__ block_states,  // [T, N_blocks, D] (nullable if N_blocks == 0)
    const float* __restrict__ partial_state, // [T, D]
    const float* __restrict__ queries,       // [Q, D]
    const float* __restrict__ d_out,         // [T, Q, D]
    float* __restrict__ d_block_states,      // [T, N_blocks, D] (nullable if N_blocks == 0)
    float* __restrict__ d_partial_state,     // [T, D]
    float* __restrict__ d_queries,           // [Q, D] optional (nullable; atomicAdd if non-null)
    int T,
    int N_blocks,
    int Q,
    int D,
    float eps,
    int accumulate_block_grad
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int S = N_blocks + 1;
    const float scale = rsqrtf((float)D);
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_warp[10][8];
    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_probs[4][16];
    __shared__ float sh_dp[4][16];
    __shared__ float sh_dscore[4][16];

    const float* part_row  = partial_state + (long long)t * D;
    const float* blk_base  = (N_blocks > 0) ? (block_states + (long long)t * N_blocks * D) : nullptr;
    const float* dout_base = d_out + (long long)t * Q * D;
    float* dpart_row       = d_partial_state + (long long)t * D;
    float* dblk_base       = (N_blocks > 0) ? (d_block_states + (long long)t * N_blocks * D) : nullptr;

    const bool can_vec4 =
        ((D & 3) == 0) &&
        ((((unsigned long long)part_row | (unsigned long long)queries | (unsigned long long)dout_base |
           (unsigned long long)dpart_row |
           (N_blocks > 0 ? ((unsigned long long)blk_base | (unsigned long long)dblk_base) : 0ULL)) & 15ULL) == 0ULL);
    const int D4 = D >> 2;

    // Step 1: Single pass per state s: compute sum_sq, dot(q, x[s]), and dot(d_out, x[s]) simultaneously
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks) ? (blk_base + (long long)s * D) : part_row;

        float vals[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (can_vec4) {
            const f32x4* x4 = reinterpret_cast<const f32x4*>(x_ptr);
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                f32x4 xv = x4[i];
                vals[0] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                for (int q = 0; q < Q; ++q) {
                    const f32x4* q4  = reinterpret_cast<const f32x4*>(queries + (long long)q * D);
                    const f32x4* do4 = reinterpret_cast<const f32x4*>(dout_base + (long long)q * D);
                    f32x4 qv  = q4[i];
                    f32x4 dov = do4[i];
                    vals[1 + q]     += qv.x * xv.x  + qv.y * xv.y  + qv.z * xv.z  + qv.w * xv.w;
                    vals[1 + Q + q] += dov.x * xv.x + dov.y * xv.y + dov.z * xv.z + dov.w * xv.w;
                }
            }
        } else {
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float x = x_ptr[d];
                vals[0] += x * x;
                for (int q = 0; q < Q; ++q) {
                    vals[1 + q]     += queries[(long long)q * D + d] * x;
                    vals[1 + Q + q] += dout_base[(long long)q * D + d] * x;
                }
            }
        }

        block_reduce_sum_n_256(vals, 1 + 2 * Q, sh_warp);
        if (threadIdx.x == 0) {
            float inv_rms = rsqrtf(vals[0] * inv_D + eps);
            sh_inv_rms[s] = inv_rms;
            float inv_rms_scale = inv_rms * scale;
            for (int q = 0; q < Q; ++q) {
                sh_scores[q][s] = vals[1 + q] * inv_rms_scale;
                sh_dp[q][s]     = vals[1 + Q + q] * inv_rms;
            }
        }
    }
    __syncthreads();

    // Step 2: Recompute probs[q][s] and softmax backward dscore[q][s]
    if (threadIdx.x == 0) {
        for (int q = 0; q < Q; ++q) {
            float m = -3.402823466e+38f;
            for (int s = 0; s < S; ++s) {
                if (sh_scores[q][s] > m) m = sh_scores[q][s];
            }
            float sum_e = 0.0f;
            for (int s = 0; s < S; ++s) {
                float e = expf(sh_scores[q][s] - m);
                sh_probs[q][s] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            float dot_p_dp = 0.0f;
            for (int s = 0; s < S; ++s) {
                sh_probs[q][s] *= inv_e;
                dot_p_dp += sh_probs[q][s] * sh_dp[q][s];
            }
            for (int s = 0; s < S; ++s) {
                sh_dscore[q][s] = sh_probs[q][s] * (sh_dp[q][s] - dot_p_dp) * scale;
            }
        }
    }
    __syncthreads();

    // Step 3: For each s, single-pass register-cached d_v & v (<= 4 vec4s/thread for D <= 4096) -> d_x
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks) ? (blk_base + (long long)s * D) : part_row;
        float* dx_ptr      = (s < N_blocks) ? (dblk_base + (long long)s * D) : dpart_row;
        const float inv_rms = sh_inv_rms[s];
        const bool do_accum = (s < N_blocks && accumulate_block_grad != 0);

        if (can_vec4 && D <= 4096) {
            const f32x4* x4 = reinterpret_cast<const f32x4*>(x_ptr);
            f32x4* dx4      = reinterpret_cast<f32x4*>(dx_ptr);
            f32x4 reg_v[4];
            f32x4 reg_dv[4];
            float dot_dv_v = 0.0f;

            int k = 0;
            for (int i = threadIdx.x; i < D4; i += 256, ++k) {
                f32x4 xv = x4[i];
                f32x4 vv = { xv.x * inv_rms, xv.y * inv_rms, xv.z * inv_rms, xv.w * inv_rms };
                f32x4 dv = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (int q = 0; q < Q; ++q) {
                    const f32x4* do4 = reinterpret_cast<const f32x4*>(dout_base + (long long)q * D);
                    const f32x4* q4  = reinterpret_cast<const f32x4*>(queries + (long long)q * D);
                    f32x4 dov = do4[i];
                    f32x4 qv  = q4[i];
                    float p   = sh_probs[q][s];
                    float ds  = sh_dscore[q][s];
                    dv.x = fmaf(p, dov.x, fmaf(ds, qv.x, dv.x));
                    dv.y = fmaf(p, dov.y, fmaf(ds, qv.y, dv.y));
                    dv.z = fmaf(p, dov.z, fmaf(ds, qv.z, dv.z));
                    dv.w = fmaf(p, dov.w, fmaf(ds, qv.w, dv.w));
                    if (d_queries != nullptr) {
                        float* dq_row = d_queries + (long long)q * D + (i << 2);
                        fast_atomic_add_f32(&dq_row[0], ds * vv.x);
                        fast_atomic_add_f32(&dq_row[1], ds * vv.y);
                        fast_atomic_add_f32(&dq_row[2], ds * vv.z);
                        fast_atomic_add_f32(&dq_row[3], ds * vv.w);
                    }
                }
                reg_v[k]  = vv;
                reg_dv[k] = dv;
                dot_dv_v += dv.x * vv.x + dv.y * vv.y + dv.z * vv.z + dv.w * vv.w;
            }

            float tot_dot = block_reduce_sum_256(dot_dv_v, sh_warp[0]);
            float c_norm  = tot_dot * inv_D;

            k = 0;
            for (int i = threadIdx.x; i < D4; i += 256, ++k) {
                f32x4 vv = reg_v[k];
                f32x4 dv = reg_dv[k];
                f32x4 dx = {
                    inv_rms * (dv.x - c_norm * vv.x),
                    inv_rms * (dv.y - c_norm * vv.y),
                    inv_rms * (dv.z - c_norm * vv.z),
                    inv_rms * (dv.w - c_norm * vv.w)
                };
                if (do_accum) {
                    f32x4 cur = dx4[i];
                    dx.x += cur.x; dx.y += cur.y; dx.z += cur.z; dx.w += cur.w;
                }
                dx4[i] = dx;
            }
        } else {
            float dot_dv_v = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = x_ptr[d] * inv_rms;
                float dv = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    float do_val = dout_base[(long long)q * D + d];
                    float q_val  = queries[(long long)q * D + d];
                    dv += sh_probs[q][s] * do_val + sh_dscore[q][s] * q_val;
                    if (d_queries != nullptr) {
                        fast_atomic_add_f32(&d_queries[(long long)q * D + d], sh_dscore[q][s] * v);
                    }
                }
                dot_dv_v += dv * v;
            }
            float tot_dot = block_reduce_sum_256(dot_dv_v, sh_warp[0]);
            float c_norm = tot_dot * inv_D;

            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = x_ptr[d] * inv_rms;
                float dv = 0.0f;
                for (int q = 0; q < Q; ++q) {
                    float do_val = dout_base[(long long)q * D + d];
                    float q_val  = queries[(long long)q * D + d];
                    dv += sh_probs[q][s] * do_val + sh_dscore[q][s] * q_val;
                }
                float dx = inv_rms * (dv - c_norm * v);
                if (do_accum) {
                    dx_ptr[d] += dx;
                } else {
                    dx_ptr[d] = dx;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 1b. Exact-FP32 Single-Pass Register-Cached BlockAttnRes (D == 2304)
// ============================================================================
// Uses 576 threads = 18 Wave32 warps = EXACTLY 1 f32x4 (4 FP32 elems) per thread!
// Reads queries[0..Q-1] ONCE and all S states x[0..S-1] ONCE into exact FP32 VGPRs
// (zero BF16/FP16 drift, zero second read, only 3 barriers fwd / 5 barriers bwd!).
// 100% safe for in-place aliasing (d_block_states == block_states, d_partial_state == partial_state).

template<int S_CAP, int Q_VAL>
__device__ __forceinline__ void block_attn_res_fwd_d2304_impl(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int T,
    int N_blocks,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid  = threadIdx.x; // 0..575 (18 Wave32 warps, 576 * 4 = 2304)
    const int wid  = tid >> 5;    // 0..17
    const int lane = tid & 31;    // 0..31
    const int S    = N_blocks + 1;

    const float inv_D = 1.0f / 2304.0f;
    const float scale = rsqrtf(2304.0f);

    __shared__ float sh_warp[S_CAP][1 + Q_VAL][18];
    __shared__ float sh_inv_rms[S_CAP];
    __shared__ float sh_scores[Q_VAL][S_CAP];
    __shared__ float sh_w[Q_VAL][S_CAP];

    const f32x4* part4 = reinterpret_cast<const f32x4*>(partial_state + (long long)t * 2304LL);
    const f32x4* blk4  = (N_blocks > 0) ? reinterpret_cast<const f32x4*>(block_states + (long long)t * N_blocks * 2304LL) : nullptr;
    f32x4* out4        = reinterpret_cast<f32x4*>(out + (long long)t * (Q_VAL * 2304LL));

    // Load queries ONCE into exact FP32 registers
    f32x4 q_reg[Q_VAL];
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) {
        q_reg[q] = reinterpret_cast<const f32x4*>(queries + (long long)q * 2304LL)[tid];
    }

    // Single pass: load all S states into exact FP32 VGPRs + warp-reduce sq & dots (0 barriers in loop)
    f32x4 x_reg[S_CAP];
    #pragma unroll
    for (int s = 0; s < S_CAP; ++s) {
        if (s < S) {
            const f32x4* x4 = (s < N_blocks) ? (blk4 + (long long)s * 576LL) : part4;
            f32x4 xv = x4[tid];
            x_reg[s] = xv;
            float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
            sq = warp_reduce_sum_32(sq);
            if (lane == 0) sh_warp[s][0][wid] = sq;
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                f32x4 qv = q_reg[q];
                float dt = fmaf(qv.x, xv.x, fmaf(qv.y, xv.y, fmaf(qv.z, xv.z, qv.w * xv.w)));
                dt = warp_reduce_sum_32(dt);
                if (lane == 0) sh_warp[s][1 + q][wid] = dt;
            }
        }
    }
    __syncthreads();

    // Parallel block reduction: warp wid reduces state s = wid across all 18 warps
    if (wid < S) {
        float sq = (lane < 18) ? sh_warp[wid][0][lane] : 0.0f;
        sq = warp_reduce_sum_32(sq);
        float inv_rms = rsqrtf(sq * inv_D + eps);
        float inv_rms_scale = inv_rms * scale;
        if (lane == 0) sh_inv_rms[wid] = inv_rms;
        #pragma unroll
        for (int q = 0; q < Q_VAL; ++q) {
            float dt = (lane < 18) ? sh_warp[wid][1 + q][lane] : 0.0f;
            dt = warp_reduce_sum_32(dt);
            if (lane == 0) sh_scores[q][wid] = dt * inv_rms_scale;
        }
    }
    __syncthreads();

    // Parallel softmax over S <= 16 for each q in parallel (1 warp per q, 16-lane butterfly)
    if (wid < Q_VAL) {
        float sc = (lane < S) ? sh_scores[wid][lane] : -3.402823466e+38f;
        float m = sc;
        m = fmaxf(m, __shfl_xor(m, 8, 32));
        m = fmaxf(m, __shfl_xor(m, 4, 32));
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        float e = (lane < S) ? expf(sc - m) : 0.0f;
        float sum_e = e;
        sum_e += __shfl_xor(sum_e, 8, 32);
        sum_e += __shfl_xor(sum_e, 4, 32);
        sum_e += __shfl_xor(sum_e, 2, 32);
        sum_e += __shfl_xor(sum_e, 1, 32);
        if (lane < S) {
            sh_w[wid][lane] = (e / sum_e) * sh_inv_rms[lane];
        }
    }
    __syncthreads();

    // Weighted sum directly from exact FP32 VGPRs (ZERO global reloads!)
    f32x4 acc[Q_VAL];
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) {
        acc[q] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    #pragma unroll
    for (int s = 0; s < S_CAP; ++s) {
        if (s < S) {
            f32x4 xv = x_reg[s];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                float w = sh_w[q][s];
                acc[q].x = fmaf(w, xv.x, acc[q].x);
                acc[q].y = fmaf(w, xv.y, acc[q].y);
                acc[q].z = fmaf(w, xv.z, acc[q].z);
                acc[q].w = fmaf(w, xv.w, acc[q].w);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) {
        out4[(long long)q * 576LL + tid] = acc[q];
    }
}

template<int S_CAP, int Q_VAL>
__device__ __forceinline__ void block_attn_res_bwd_d2304_impl(
    const float* __restrict__ block_states,
    const float* __restrict__ partial_state,
    const float* __restrict__ queries,
    const float* __restrict__ d_out,
    float* __restrict__ d_block_states,
    float* __restrict__ d_partial_state,
    float* __restrict__ d_queries,
    int T,
    int N_blocks,
    float eps,
    int accumulate_block_grad
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const int tid  = threadIdx.x; // 0..575
    const int wid  = tid >> 5;    // 0..17
    const int lane = tid & 31;    // 0..31
    const int S    = N_blocks + 1;

    const float inv_D = 1.0f / 2304.0f;
    const float scale = rsqrtf(2304.0f);

    __shared__ float sh_warp[S_CAP][1 + 2 * Q_VAL][18];
    __shared__ float sh_inv_rms[S_CAP];
    __shared__ float sh_scores[Q_VAL][S_CAP];
    __shared__ float sh_probs[Q_VAL][S_CAP];
    __shared__ float sh_dp[Q_VAL][S_CAP];
    __shared__ float sh_dscore[Q_VAL][S_CAP];
    __shared__ float sh_c_norm[S_CAP];

    const f32x4* part4 = reinterpret_cast<const f32x4*>(partial_state + (long long)t * 2304LL);
    const f32x4* blk4  = (N_blocks > 0) ? reinterpret_cast<const f32x4*>(block_states + (long long)t * N_blocks * 2304LL) : nullptr;
    const f32x4* dout4 = reinterpret_cast<const f32x4*>(d_out + (long long)t * (Q_VAL * 2304LL));
    f32x4* dpart4      = reinterpret_cast<f32x4*>(d_partial_state + (long long)t * 2304LL);
    f32x4* dblk4       = (N_blocks > 0) ? reinterpret_cast<f32x4*>(d_block_states + (long long)t * N_blocks * 2304LL) : nullptr;

    // Load queries and d_out ONCE into exact FP32 VGPRs
    f32x4 q_reg[Q_VAL];
    f32x4 do_reg[Q_VAL];
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) {
        q_reg[q]  = reinterpret_cast<const f32x4*>(queries + (long long)q * 2304LL)[tid];
        do_reg[q] = dout4[(long long)q * 576LL + tid];
    }

    // Step 1: Load all S states ONCE into exact FP32 VGPRs + warp-reduce sq, dot_q, dot_do
    f32x4 x_reg[S_CAP];
    #pragma unroll
    for (int s = 0; s < S_CAP; ++s) {
        if (s < S) {
            const f32x4* x4 = (s < N_blocks) ? (blk4 + (long long)s * 576LL) : part4;
            f32x4 xv = x4[tid];
            x_reg[s] = xv;
            float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
            sq = warp_reduce_sum_32(sq);
            if (lane == 0) sh_warp[s][0][wid] = sq;
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                f32x4 qv  = q_reg[q];
                f32x4 dov = do_reg[q];
                float dq  = fmaf(qv.x, xv.x, fmaf(qv.y, xv.y, fmaf(qv.z, xv.z, qv.w * xv.w)));
                float ddo = fmaf(dov.x, xv.x, fmaf(dov.y, xv.y, fmaf(dov.z, xv.z, dov.w * xv.w)));
                dq  = warp_reduce_sum_32(dq);
                ddo = warp_reduce_sum_32(ddo);
                if (lane == 0) {
                    sh_warp[s][1 + q][wid]         = dq;
                    sh_warp[s][1 + Q_VAL + q][wid] = ddo;
                }
            }
        }
    }
    __syncthreads();

    // Step 2a: Parallel block reduction across all S states
    if (wid < S) {
        float sq = (lane < 18) ? sh_warp[wid][0][lane] : 0.0f;
        sq = warp_reduce_sum_32(sq);
        float inv_rms = rsqrtf(sq * inv_D + eps);
        float inv_rms_scale = inv_rms * scale;
        if (lane == 0) sh_inv_rms[wid] = inv_rms;
        #pragma unroll
        for (int q = 0; q < Q_VAL; ++q) {
            float dq  = (lane < 18) ? sh_warp[wid][1 + q][lane] : 0.0f;
            float ddo = (lane < 18) ? sh_warp[wid][1 + Q_VAL + q][lane] : 0.0f;
            dq  = warp_reduce_sum_32(dq);
            ddo = warp_reduce_sum_32(ddo);
            if (lane == 0) {
                sh_scores[q][wid] = dq * inv_rms_scale;
                sh_dp[q][wid]     = ddo * inv_rms;
            }
        }
    }
    __syncthreads();

    // Step 2b: Parallel softmax + dscore across Q_VAL
    if (wid < Q_VAL) {
        float sc = (lane < S) ? sh_scores[wid][lane] : -3.402823466e+38f;
        float m = sc;
        m = fmaxf(m, __shfl_xor(m, 8, 32));
        m = fmaxf(m, __shfl_xor(m, 4, 32));
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        float e = (lane < S) ? expf(sc - m) : 0.0f;
        float sum_e = e;
        sum_e += __shfl_xor(sum_e, 8, 32);
        sum_e += __shfl_xor(sum_e, 4, 32);
        sum_e += __shfl_xor(sum_e, 2, 32);
        sum_e += __shfl_xor(sum_e, 1, 32);
        float p = (lane < S) ? (e / sum_e) : 0.0f;
        float dp_val = (lane < S) ? sh_dp[wid][lane] : 0.0f;
        float dot_p_dp = p * dp_val;
        dot_p_dp += __shfl_xor(dot_p_dp, 8, 32);
        dot_p_dp += __shfl_xor(dot_p_dp, 4, 32);
        dot_p_dp += __shfl_xor(dot_p_dp, 2, 32);
        dot_p_dp += __shfl_xor(dot_p_dp, 1, 32);
        if (lane < S) {
            sh_probs[wid][lane]  = p;
            sh_dscore[wid][lane] = p * (dp_val - dot_p_dp) * scale;
        }
    }
    __syncthreads();

    // Step 3a: Compute dot(dv, v) for all S states from registers + optional d_queries atomicAdd
    #pragma unroll
    for (int s = 0; s < S_CAP; ++s) {
        if (s < S) {
            const float ir = sh_inv_rms[s];
            f32x4 xv = x_reg[s];
            f32x4 vv = { xv.x * ir, xv.y * ir, xv.z * ir, xv.w * ir };
            f32x4 dv = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                float p  = sh_probs[q][s];
                float ds = sh_dscore[q][s];
                dv.x = fmaf(p, do_reg[q].x, fmaf(ds, q_reg[q].x, dv.x));
                dv.y = fmaf(p, do_reg[q].y, fmaf(ds, q_reg[q].y, dv.y));
                dv.z = fmaf(p, do_reg[q].z, fmaf(ds, q_reg[q].z, dv.z));
                dv.w = fmaf(p, do_reg[q].w, fmaf(ds, q_reg[q].w, dv.w));
                if (d_queries != nullptr) {
                    float* dq_row = d_queries + (long long)q * 2304LL + (tid << 2);
                    fast_atomic_add_f32(&dq_row[0], ds * vv.x);
                    fast_atomic_add_f32(&dq_row[1], ds * vv.y);
                    fast_atomic_add_f32(&dq_row[2], ds * vv.z);
                    fast_atomic_add_f32(&dq_row[3], ds * vv.w);
                }
            }
            float dot_dv_v = fmaf(dv.x, vv.x, fmaf(dv.y, vv.y, fmaf(dv.z, vv.z, dv.w * vv.w)));
            dot_dv_v = warp_reduce_sum_32(dot_dv_v);
            if (lane == 0) sh_warp[s][0][wid] = dot_dv_v;
        }
    }
    __syncthreads();

    // Step 3b: Parallel block reduction of dot(dv, v) across all S states
    if (wid < S) {
        float tot_dot = (lane < 18) ? sh_warp[wid][0][lane] : 0.0f;
        tot_dot = warp_reduce_sum_32(tot_dot);
        if (lane == 0) sh_c_norm[wid] = tot_dot * inv_D;
    }
    __syncthreads();

    // Step 3c: Compute final d_x from exact FP32 VGPRs and write once (100% in-place aliasing safe!)
    #pragma unroll
    for (int s = 0; s < S_CAP; ++s) {
        if (s < S) {
            const float ir = sh_inv_rms[s];
            const float c_norm = sh_c_norm[s];
            f32x4 xv = x_reg[s];
            f32x4 vv = { xv.x * ir, xv.y * ir, xv.z * ir, xv.w * ir };
            f32x4 dv = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                float p  = sh_probs[q][s];
                float ds = sh_dscore[q][s];
                dv.x = fmaf(p, do_reg[q].x, fmaf(ds, q_reg[q].x, dv.x));
                dv.y = fmaf(p, do_reg[q].y, fmaf(ds, q_reg[q].y, dv.y));
                dv.z = fmaf(p, do_reg[q].z, fmaf(ds, q_reg[q].z, dv.z));
                dv.w = fmaf(p, do_reg[q].w, fmaf(ds, q_reg[q].w, dv.w));
            }
            f32x4 dx = {
                ir * (dv.x - c_norm * vv.x),
                ir * (dv.y - c_norm * vv.y),
                ir * (dv.z - c_norm * vv.z),
                ir * (dv.w - c_norm * vv.w)
            };
            f32x4* dx4 = (s < N_blocks) ? (dblk4 + (long long)s * 576LL) : dpart4;
            if (s < N_blocks && accumulate_block_grad != 0) {
                f32x4 cur = dx4[tid];
                dx.x += cur.x; dx.y += cur.y; dx.z += cur.z; dx.w += cur.w;
            }
            dx4[tid] = dx;
        }
    }
}

#define DEF_BAR_FWD_D2304(SCAP, QVAL) \
extern "C" __global__ __launch_bounds__(576) void block_attn_res_fwd_d2304_s##SCAP##_q##QVAL( \
    const float* __restrict__ block_states, \
    const float* __restrict__ partial_state, \
    const float* __restrict__ queries, \
    float* __restrict__ out, \
    int T, \
    int N_blocks, \
    float eps \
) { \
    block_attn_res_fwd_d2304_impl<SCAP, QVAL>(block_states, partial_state, queries, out, T, N_blocks, eps); \
}

#define DEF_BAR_BWD_D2304(SCAP, QVAL) \
extern "C" __global__ __launch_bounds__(576) void block_attn_res_bwd_d2304_s##SCAP##_q##QVAL( \
    const float* __restrict__ block_states, \
    const float* __restrict__ partial_state, \
    const float* __restrict__ queries, \
    const float* __restrict__ d_out, \
    float* __restrict__ d_block_states, \
    float* __restrict__ d_partial_state, \
    float* __restrict__ d_queries, \
    int T, \
    int N_blocks, \
    float eps, \
    int accumulate_block_grad \
) { \
    block_attn_res_bwd_d2304_impl<SCAP, QVAL>(block_states, partial_state, queries, d_out, d_block_states, d_partial_state, d_queries, T, N_blocks, eps, accumulate_block_grad); \
}

DEF_BAR_FWD_D2304(4, 1)
DEF_BAR_FWD_D2304(10, 1)
DEF_BAR_FWD_D2304(10, 3)
DEF_BAR_FWD_D2304(10, 4)
DEF_BAR_FWD_D2304(16, 1)
DEF_BAR_FWD_D2304(16, 3)
DEF_BAR_FWD_D2304(16, 4)

DEF_BAR_BWD_D2304(4, 1)
DEF_BAR_BWD_D2304(10, 1)
DEF_BAR_BWD_D2304(10, 3)
DEF_BAR_BWD_D2304(10, 4)
DEF_BAR_BWD_D2304(16, 1)
DEF_BAR_BWD_D2304(16, 3)
DEF_BAR_BWD_D2304(16, 4)

#undef DEF_BAR_FWD_D2304
#undef DEF_BAR_BWD_D2304

// ============================================================================
// 2. Rank-64 Loop Message Gate (Inkling2LoopMessageGate) Forward & Backward
// ============================================================================
// Exact formula from reference_modeling_inkling2_loop.py:
//   gate_in = cat([UnweightedRMSNorm(h), UnweightedRMSNorm(m)], dim=-1)  // [T, 2*D]
//   g_lat   = gate_in @ down_weight^T                                    // [T, R]  (R=64)
//   forget  = tanh(g_lat @ forget_weight^T)                              // [T, D]
//   gain    = tanh(g_lat @ gain_weight^T)                                // [T, D]
//   out     = (1 - forget) * h + gain * m                                // [T, D]
//
// Fused 2-pass design avoids materializing [T, 2*D] or [T, D] gate intermediates
// (only [T, R] = 16 MiB at T=65536!).
// Weights stored in BF16 (as in hf_quant_config.json), computed in FP32.
// Constraints: R <= 128.

// Pass 1 Forward: g_lat[t, r] = sum_d (norm(h)[t, d] * down_w[r, d] + norm(m)[t, d] * down_w[r, D + d])
// Launch: gridDim.x = T, blockDim.x = 256 (8 Wave32 warps).
extern "C" __global__ void message_gate_down_fwd(
    const float* __restrict__ h,               // [T, D] FP32
    const float* __restrict__ m,               // [T, D] FP32
    const unsigned short* __restrict__ down_w, // [R, 2*D] BF16
    float* __restrict__ g_lat,                 // [T, R] FP32
    int T,
    int D,
    int R,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_warp[8];
    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vh = row_h[d];
        float vm = row_m[d];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    const float inv_rms_h = rsqrtf(block_reduce_sum_256(sq_h, sh_warp) * inv_D + eps);
    const float inv_rms_m = rsqrtf(block_reduce_sum_256(sq_m, sh_warp) * inv_D + eps);

    // 8 Wave32 warps compute 8 rank rows in parallel
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long stride_2d = 2LL * D;

    for (int r = wid; r < R; r += 8) {
        const unsigned short* w_h = down_w + (long long)r * stride_2d;
        const unsigned short* w_m = w_h + D;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float nh = row_h[d] * inv_rms_h;
            float nm = row_m[d] * inv_rms_m;
            acc += nh * bf16_to_f32(w_h[d]) + nm * bf16_to_f32(w_m[d]);
        }
        acc = warp_reduce_sum_32(acc);
        if (lane == 0) {
            g_lat[(long long)t * R + r] = acc;
        }
    }
}

// Pass 2 Forward: out[t, d] = (1 - tanh(dot(g_lat[t], forget_w[d]))) * h[t, d]
//                           + tanh(dot(g_lat[t], gain_w[d])) * m[t, d]
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void message_gate_mix_fwd(
    const float* __restrict__ h,                 // [T, D] FP32
    const float* __restrict__ m,                 // [T, D] FP32
    const float* __restrict__ g_lat,             // [T, R] FP32
    const unsigned short* __restrict__ forget_w, // [D, R] BF16
    const unsigned short* __restrict__ gain_w,   // [D, R] BF16
    float* __restrict__ out,                     // [T, D] FP32
    int T,
    int D,
    int R
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float sh_glat[128];
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        sh_glat[r] = g_lat[(long long)t * R + r];
    }
    __syncthreads();

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    float* row_out     = out + (long long)t * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const unsigned short* fw = forget_w + (long long)d * R;
        const unsigned short* gw = gain_w + (long long)d * R;
        float f_raw = 0.0f;
        float g_raw = 0.0f;
        for (int r = 0; r < R; ++r) {
            float gl = sh_glat[r];
            f_raw += gl * bf16_to_f32(fw[r]);
            g_raw += gl * bf16_to_f32(gw[r]);
        }
        float f_gate = tanhf(f_raw);
        float g_gate = tanhf(g_raw);
        row_out[d] = (1.0f - f_gate) * row_h[d] + g_gate * row_m[d];
    }
}

// Pass 1 Backward (Mix):
//   d_h[t, d] = d_out[t, d] * (1 - f_gate)   (direct term; RMSNorm term added in Pass 2)
//   d_m[t, d] = d_out[t, d] * g_gate         (direct term; RMSNorm term added in Pass 2)
//   d_g_lat[t, r] = sum_d (-d_out*h*(1-f^2)*forget_w[d,r] + d_out*m*(1-g^2)*gain_w[d,r])
// Launch: gridDim.x = T, blockDim.x = 256 (8 Wave32 warps).
extern "C" __global__ void message_gate_mix_bwd(
    const float* __restrict__ h,                 // [T, D] FP32
    const float* __restrict__ m,                 // [T, D] FP32
    const float* __restrict__ g_lat,             // [T, R] FP32
    const unsigned short* __restrict__ forget_w, // [D, R] BF16
    const unsigned short* __restrict__ gain_w,   // [D, R] BF16
    const float* __restrict__ d_out,             // [T, D] FP32
    float* __restrict__ d_h,                     // [T, D] FP32
    float* __restrict__ d_m,                     // [T, D] FP32
    float* __restrict__ d_g_lat,                 // [T, R] FP32
    int T,
    int D,
    int R
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float sh_glat[128];
    __shared__ float sh_dglat[8][128];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        sh_glat[r] = g_lat[(long long)t * R + r];
    }
    for (int r = lane; r < R; r += 32) {
        sh_dglat[wid][r] = 0.0f;
    }
    __syncthreads();

    const float* row_h  = h + (long long)t * D;
    const float* row_m  = m + (long long)t * D;
    const float* row_do = d_out + (long long)t * D;
    float* row_dh       = d_h + (long long)t * D;
    float* row_dm       = d_m + (long long)t * D;

    for (int d_base = 0; d_base < D; d_base += blockDim.x) {
        int d = d_base + threadIdx.x;
        float df_raw = 0.0f;
        float dg_raw = 0.0f;
        if (d < D) {
            const unsigned short* fw = forget_w + (long long)d * R;
            const unsigned short* gw = gain_w + (long long)d * R;
            float f_raw = 0.0f;
            float g_raw = 0.0f;
            for (int r = 0; r < R; ++r) {
                float gl = sh_glat[r];
                f_raw += gl * bf16_to_f32(fw[r]);
                g_raw += gl * bf16_to_f32(gw[r]);
            }
            float f_gate = tanhf(f_raw);
            float g_gate = tanhf(g_raw);
            float hv = row_h[d];
            float mv = row_m[d];
            float dov = row_do[d];
            row_dh[d] = dov * (1.0f - f_gate);
            row_dm[d] = dov * g_gate;
            df_raw = -dov * hv * (1.0f - f_gate * f_gate);
            dg_raw =  dov * mv * (1.0f - g_gate * g_gate);
        }

        // Reduce across each warp for every r in 0..R-1
        const unsigned short* fw = (d < D) ? (forget_w + (long long)d * R) : nullptr;
        const unsigned short* gw = (d < D) ? (gain_w + (long long)d * R) : nullptr;
        for (int r = 0; r < R; ++r) {
            float contrib = (d < D) ? (df_raw * bf16_to_f32(fw[r]) + dg_raw * bf16_to_f32(gw[r])) : 0.0f;
            float wsum = warp_reduce_sum_32(contrib);
            if (lane == 0) {
                sh_dglat[wid][r] += wsum;
            }
        }
    }
    __syncthreads();

    // Sum 8 warps into d_g_lat[t, r]
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            acc += sh_dglat[w][r];
        }
        d_g_lat[(long long)t * R + r] = acc;
    }
}

// Pass 2 Backward (Down proj + Unweighted RMSNorm backward):
// Adds exact RMSNorm(h) & RMSNorm(m) gradients into d_h and d_m!
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void message_gate_down_bwd(
    const float* __restrict__ h,               // [T, D] FP32
    const float* __restrict__ m,               // [T, D] FP32
    const unsigned short* __restrict__ down_w, // [R, 2*D] BF16
    const float* __restrict__ d_g_lat,         // [T, R] FP32
    float* __restrict__ d_h,                   // [T, D] FP32 (in/out: accumulates)
    float* __restrict__ d_m,                   // [T, D] FP32 (in/out: accumulates)
    int T,
    int D,
    int R,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float sh_warp[8];
    __shared__ float sh_dglat[128];

    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        sh_dglat[r] = d_g_lat[(long long)t * R + r];
    }
    __syncthreads();

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    float* row_dh      = d_h + (long long)t * D;
    float* row_dm      = d_m + (long long)t * D;
    const float inv_D  = 1.0f / (float)D;
    const long long stride_2d = 2LL * D;

    // Recompute inv_rms_h and inv_rms_m
    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vh = row_h[d];
        float vm = row_m[d];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    const float inv_rms_h = rsqrtf(block_reduce_sum_256(sq_h, sh_warp) * inv_D + eps);
    const float inv_rms_m = rsqrtf(block_reduce_sum_256(sq_m, sh_warp) * inv_D + eps);

    // First pass: compute d_vh, d_vm and their dot products with vh, vm
    // For D <= 4096 and blockDim=256, each thread handles <= 16 elements
    float reg_dvh[16];
    float reg_dvm[16];
    float dot_h = 0.0f;
    float dot_m = 0.0f;

    int k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++k) {
        float dvh = 0.0f;
        float dvm = 0.0f;
        for (int r = 0; r < R; ++r) {
            float dg = sh_dglat[r];
            const unsigned short* w_row = down_w + (long long)r * stride_2d;
            dvh += dg * bf16_to_f32(w_row[d]);
            dvm += dg * bf16_to_f32(w_row[D + d]);
        }
        reg_dvh[k] = dvh;
        reg_dvm[k] = dvm;
        dot_h += dvh * (row_h[d] * inv_rms_h);
        dot_m += dvm * (row_m[d] * inv_rms_m);
    }

    const float c_h = block_reduce_sum_256(dot_h, sh_warp) * inv_D;
    const float c_m = block_reduce_sum_256(dot_m, sh_warp) * inv_D;

    k = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x, ++k) {
        float vh = row_h[d] * inv_rms_h;
        float vm = row_m[d] * inv_rms_m;
        row_dh[d] += inv_rms_h * (reg_dvh[k] - c_h * vh);
        row_dm[d] += inv_rms_m * (reg_dvm[k] - c_m * vm);
    }
}

// ============================================================================
// 3. Vectorized BF16-WMMA Helper Kernels for Rank-64 Loop Message Gate
// ============================================================================
// Used with hipBLASLt BF16 WMMA GEMMs (chunked over T) to replace scalar dot loops.

__device__ __forceinline__ u16x4 pack_f32x4_to_u16x4(float a, float b, float c, float d) {
    u16x4 r;
    r.x = f32_to_bf16(a);
    r.y = f32_to_bf16(b);
    r.z = f32_to_bf16(c);
    r.w = f32_to_bf16(d);
    return r;
}

__device__ __forceinline__ void block_reduce_sum2_256(
    float& v0,
    float& v1,
    float sh_warp[2][8]
) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v0 = warp_reduce_sum_32(v0);
    v1 = warp_reduce_sum_32(v1);
    if (lane == 0) {
        sh_warp[0][wid] = v0;
        sh_warp[1][wid] = v1;
    }
    __syncthreads();
    if (wid == 0) {
        float s0 = (lane < 8) ? sh_warp[0][lane] : 0.0f;
        float s1 = (lane < 8) ? sh_warp[1][lane] : 0.0f;
        s0 = warp_reduce_sum_32(s0);
        s1 = warp_reduce_sum_32(s1);
        if (lane == 0) {
            sh_warp[0][0] = s0;
            sh_warp[1][0] = s1;
        }
    }
    __syncthreads();
    v0 = sh_warp[0][0];
    v1 = sh_warp[1][0];
    __syncthreads();
}

__device__ __forceinline__ void block_reduce_sum4_256(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    float sh_warp[4][8]
) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v0 = warp_reduce_sum_32(v0);
    v1 = warp_reduce_sum_32(v1);
    v2 = warp_reduce_sum_32(v2);
    v3 = warp_reduce_sum_32(v3);
    if (lane == 0) {
        sh_warp[0][wid] = v0;
        sh_warp[1][wid] = v1;
        sh_warp[2][wid] = v2;
        sh_warp[3][wid] = v3;
    }
    __syncthreads();
    if (wid == 0) {
        float s0 = (lane < 8) ? sh_warp[0][lane] : 0.0f;
        float s1 = (lane < 8) ? sh_warp[1][lane] : 0.0f;
        float s2 = (lane < 8) ? sh_warp[2][lane] : 0.0f;
        float s3 = (lane < 8) ? sh_warp[3][lane] : 0.0f;
        s0 = warp_reduce_sum_32(s0);
        s1 = warp_reduce_sum_32(s1);
        s2 = warp_reduce_sum_32(s2);
        s3 = warp_reduce_sum_32(s3);
        if (lane == 0) {
            sh_warp[0][0] = s0;
            sh_warp[1][0] = s1;
            sh_warp[2][0] = s2;
            sh_warp[3][0] = s3;
        }
    }
    __syncthreads();
    v0 = sh_warp[0][0];
    v1 = sh_warp[1][0];
    v2 = sh_warp[2][0];
    v3 = sh_warp[3][0];
    __syncthreads();
}

// Kernel 3a: Single-pass Unweighted RMSNorm(h) & RMSNorm(m) -> packed BF16 [T, 2*D].
// Register-caches h and m across the block reduction so each row is read ONCE from VRAM.
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void message_gate_norm_pack_bf16(
    const float* __restrict__ h,         // [T, D] FP32
    const float* __restrict__ m,         // [T, D] FP32
    unsigned short* __restrict__ gate_in,// [T, 2*D] BF16
    int T,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    unsigned short* out_h = gate_in + (long long)t * (2LL * D);
    unsigned short* out_m = out_h + D;
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_warp[2][8];

    const bool can_vec4 =
        ((D & 3) == 0) &&
        (D <= 4096) &&
        ((((unsigned long long)row_h | (unsigned long long)row_m) & 15ULL) == 0ULL) &&
        ((((unsigned long long)out_h | (unsigned long long)out_m) & 7ULL) == 0ULL);

    if (can_vec4) {
        const int D4 = D >> 2;
        const f32x4* row_h4 = (const f32x4*)row_h;
        const f32x4* row_m4 = (const f32x4*)row_m;
        u16x4* out_h4 = (u16x4*)out_h;
        u16x4* out_m4 = (u16x4*)out_m;

        f32x4 reg_h[4];
        f32x4 reg_m[4];
        float sq_h = 0.0f;
        float sq_m = 0.0f;

        int k = 0;
        for (int i = threadIdx.x; i < D4; i += 256, ++k) {
            f32x4 vh = row_h4[i];
            f32x4 vm = row_m4[i];
            reg_h[k] = vh;
            reg_m[k] = vm;
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }

        block_reduce_sum2_256(sq_h, sq_m, sh_warp);
        const float ir_h = rsqrtf(sq_h * inv_D + eps);
        const float ir_m = rsqrtf(sq_m * inv_D + eps);

        k = 0;
        for (int i = threadIdx.x; i < D4; i += 256, ++k) {
            f32x4 vh = reg_h[k];
            f32x4 vm = reg_m[k];
            out_h4[i] = pack_f32x4_to_u16x4(vh.x * ir_h, vh.y * ir_h, vh.z * ir_h, vh.w * ir_h);
            out_m4[i] = pack_f32x4_to_u16x4(vm.x * ir_m, vm.y * ir_m, vm.z * ir_m, vm.w * ir_m);
        }
        return;
    }

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vh = row_h[d];
        float vm = row_m[d];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    block_reduce_sum2_256(sq_h, sq_m, sh_warp);
    const float ir_h = rsqrtf(sq_h * inv_D + eps);
    const float ir_m = rsqrtf(sq_m * inv_D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out_h[d] = f32_to_bf16(row_h[d] * ir_h);
        out_m[d] = f32_to_bf16(row_m[d] * ir_m);
    }
}

// Kernel 3b: Fused Forward Gate Mix from GEMM outputs f_raw, g_raw (BF16).
// Safe when out aliases h or m.
// Launch: gridDim.x = ceilDiv((N + 3) / 4, 256), blockDim.x = 256.
extern "C" __global__ void message_gate_apply_mix_bf16_fwd(
    const float* h,                      // [N] FP32
    const float* m,                      // [N] FP32
    const unsigned short* __restrict__ f_raw, // [N] BF16
    const unsigned short* __restrict__ g_raw, // [N] BF16
    float* out,                          // [N] FP32 (may alias h or m)
    long long N
) {
    const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long base = idx4 << 2;
    if (base >= N) return;

    const bool can_vec4 =
        (base + 4 <= N) &&
        ((((unsigned long long)h | (unsigned long long)m | (unsigned long long)out) & 15ULL) == 0ULL) &&
        ((((unsigned long long)f_raw | (unsigned long long)g_raw) & 7ULL) == 0ULL);

    if (can_vec4) {
        f32x4 vh = ((const f32x4*)h)[idx4];
        f32x4 vm = ((const f32x4*)m)[idx4];
        u16x4 fr = ((const u16x4*)f_raw)[idx4];
        u16x4 gr = ((const u16x4*)g_raw)[idx4];

        f32x4 vo;
        vo.x = (1.0f - tanhf(bf16_to_f32(fr.x))) * vh.x + tanhf(bf16_to_f32(gr.x)) * vm.x;
        vo.y = (1.0f - tanhf(bf16_to_f32(fr.y))) * vh.y + tanhf(bf16_to_f32(gr.y)) * vm.y;
        vo.z = (1.0f - tanhf(bf16_to_f32(fr.z))) * vh.z + tanhf(bf16_to_f32(gr.z)) * vm.z;
        vo.w = (1.0f - tanhf(bf16_to_f32(fr.w))) * vh.w + tanhf(bf16_to_f32(gr.w)) * vm.w;
        ((f32x4*)out)[idx4] = vo;
        return;
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        long long idx = base + j;
        if (idx < N) {
            float vh = h[idx];
            float vm = m[idx];
            float fg = tanhf(bf16_to_f32(f_raw[idx]));
            float gg = tanhf(bf16_to_f32(g_raw[idx]));
            out[idx] = (1.0f - fg) * vh + gg * vm;
        }
    }
}

// Kernel 3c: Fused Backward Gate Mix (supports IN-PLACE df_raw == f_raw, dg_raw == g_raw,
// and aliased d_h == d_out or d_m == d_out).
// Launch: gridDim.x = ceilDiv((N + 3) / 4, 256), blockDim.x = 256.
extern "C" __global__ void message_gate_apply_mix_bf16_bwd(
    const float* h,         // [N] FP32
    const float* m,         // [N] FP32
    const float* d_out,     // [N] FP32
    unsigned short* f_buf,  // [N] BF16 in: f_raw, out: df_raw
    unsigned short* g_buf,  // [N] BF16 in: g_raw, out: dg_raw
    float* d_h,             // [N] FP32 (may alias d_out or h)
    float* d_m,             // [N] FP32 (may alias d_out or m)
    long long N
) {
    const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long base = idx4 << 2;
    if (base >= N) return;

    const bool can_vec4 =
        (base + 4 <= N) &&
        ((((unsigned long long)h | (unsigned long long)m | (unsigned long long)d_out |
           (unsigned long long)d_h | (unsigned long long)d_m) & 15ULL) == 0ULL) &&
        ((((unsigned long long)f_buf | (unsigned long long)g_buf) & 7ULL) == 0ULL);

    if (can_vec4) {
        f32x4 vh  = ((const f32x4*)h)[idx4];
        f32x4 vm  = ((const f32x4*)m)[idx4];
        f32x4 vdo = ((const f32x4*)d_out)[idx4];
        u16x4 fr  = ((const u16x4*)f_buf)[idx4];
        u16x4 gr  = ((const u16x4*)g_buf)[idx4];

        float fg0 = tanhf(bf16_to_f32(fr.x));
        float fg1 = tanhf(bf16_to_f32(fr.y));
        float fg2 = tanhf(bf16_to_f32(fr.z));
        float fg3 = tanhf(bf16_to_f32(fr.w));

        float gg0 = tanhf(bf16_to_f32(gr.x));
        float gg1 = tanhf(bf16_to_f32(gr.y));
        float gg2 = tanhf(bf16_to_f32(gr.z));
        float gg3 = tanhf(bf16_to_f32(gr.w));

        f32x4 vdh;
        vdh.x = vdo.x * (1.0f - fg0);
        vdh.y = vdo.y * (1.0f - fg1);
        vdh.z = vdo.z * (1.0f - fg2);
        vdh.w = vdo.w * (1.0f - fg3);

        f32x4 vdm;
        vdm.x = vdo.x * gg0;
        vdm.y = vdo.y * gg1;
        vdm.z = vdo.z * gg2;
        vdm.w = vdo.w * gg3;

        u16x4 vdf = pack_f32x4_to_u16x4(
            -vdo.x * vh.x * (1.0f - fg0 * fg0),
            -vdo.y * vh.y * (1.0f - fg1 * fg1),
            -vdo.z * vh.z * (1.0f - fg2 * fg2),
            -vdo.w * vh.w * (1.0f - fg3 * fg3)
        );
        u16x4 vdg = pack_f32x4_to_u16x4(
             vdo.x * vm.x * (1.0f - gg0 * gg0),
             vdo.y * vm.y * (1.0f - gg1 * gg1),
             vdo.z * vm.z * (1.0f - gg2 * gg2),
             vdo.w * vm.w * (1.0f - gg3 * gg3)
        );

        ((f32x4*)d_h)[idx4] = vdh;
        ((f32x4*)d_m)[idx4] = vdm;
        ((u16x4*)f_buf)[idx4] = vdf;
        ((u16x4*)g_buf)[idx4] = vdg;
        return;
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        long long idx = base + j;
        if (idx < N) {
            float vh  = h[idx];
            float vm  = m[idx];
            float vdo = d_out[idx];
            float fg  = tanhf(bf16_to_f32(f_buf[idx]));
            float gg  = tanhf(bf16_to_f32(g_buf[idx]));
            d_h[idx]   = vdo * (1.0f - fg);
            d_m[idx]   = vdo * gg;
            f_buf[idx] = f32_to_bf16(-vdo * vh * (1.0f - fg * fg));
            g_buf[idx] = f32_to_bf16( vdo * vm * (1.0f - gg * gg));
        }
    }
}

// Kernel 3d: Single-pass Unweighted RMSNorm backward + accumulate into d_h, d_m
// from d_gate_in [T, 2*D] BF16 (produced by GEMM d_g_lat @ down_w).
// Launch: gridDim.x = T, blockDim.x = 256.
extern "C" __global__ void message_gate_norm_bwd_add_bf16(
    const float* h,                            // [T, D] FP32
    const float* m,                            // [T, D] FP32
    const unsigned short* __restrict__ d_gate, // [T, 2*D] BF16 ([d_vh, d_vm])
    float* d_h,                                // [T, D] FP32 (in/out: accumulates)
    float* d_m,                                // [T, D] FP32 (in/out: accumulates)
    int T,
    int D,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    const unsigned short* row_dvh = d_gate + (long long)t * (2LL * D);
    const unsigned short* row_dvm = row_dvh + D;
    float* row_dh = d_h + (long long)t * D;
    float* row_dm = d_m + (long long)t * D;
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_warp[4][8];

    const bool can_vec4 =
        ((D & 3) == 0) &&
        (D <= 4096) &&
        ((((unsigned long long)row_h | (unsigned long long)row_m |
           (unsigned long long)row_dh | (unsigned long long)row_dm) & 15ULL) == 0ULL) &&
        ((((unsigned long long)row_dvh | (unsigned long long)row_dvm) & 7ULL) == 0ULL);

    if (can_vec4) {
        const int D4 = D >> 2;
        const f32x4* row_h4   = (const f32x4*)row_h;
        const f32x4* row_m4   = (const f32x4*)row_m;
        const u16x4* row_dvh4 = (const u16x4*)row_dvh;
        const u16x4* row_dvm4 = (const u16x4*)row_dvm;
        f32x4* row_dh4 = (f32x4*)row_dh;
        f32x4* row_dm4 = (f32x4*)row_dm;

        f32x4 reg_h[4];
        f32x4 reg_m[4];
        u16x4 reg_dvh[4];
        u16x4 reg_dvm[4];

        float sq_h = 0.0f;
        float sq_m = 0.0f;
        float raw_dot_h = 0.0f;
        float raw_dot_m = 0.0f;

        int k = 0;
        for (int i = threadIdx.x; i < D4; i += 256, ++k) {
            f32x4 vh = row_h4[i];
            f32x4 vm = row_m4[i];
            u16x4 dvh_b = row_dvh4[i];
            u16x4 dvm_b = row_dvm4[i];

            reg_h[k] = vh;
            reg_m[k] = vm;
            reg_dvh[k] = dvh_b;
            reg_dvm[k] = dvm_b;

            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;

            raw_dot_h += bf16_to_f32(dvh_b.x) * vh.x + bf16_to_f32(dvh_b.y) * vh.y
                       + bf16_to_f32(dvh_b.z) * vh.z + bf16_to_f32(dvh_b.w) * vh.w;
            raw_dot_m += bf16_to_f32(dvm_b.x) * vm.x + bf16_to_f32(dvm_b.y) * vm.y
                       + bf16_to_f32(dvm_b.z) * vm.z + bf16_to_f32(dvm_b.w) * vm.w;
        }

        block_reduce_sum4_256(sq_h, sq_m, raw_dot_h, raw_dot_m, sh_warp);

        const float ir_h = rsqrtf(sq_h * inv_D + eps);
        const float ir_m = rsqrtf(sq_m * inv_D + eps);
        const float c_h  = (raw_dot_h * ir_h) * inv_D;
        const float c_m  = (raw_dot_m * ir_m) * inv_D;

        k = 0;
        for (int i = threadIdx.x; i < D4; i += 256, ++k) {
            f32x4 vh = reg_h[k];
            f32x4 vm = reg_m[k];
            u16x4 dvh_b = reg_dvh[k];
            u16x4 dvm_b = reg_dvm[k];

            f32x4 dh_cur = row_dh4[i];
            f32x4 dm_cur = row_dm4[i];

            dh_cur.x += ir_h * (bf16_to_f32(dvh_b.x) - c_h * (vh.x * ir_h));
            dh_cur.y += ir_h * (bf16_to_f32(dvh_b.y) - c_h * (vh.y * ir_h));
            dh_cur.z += ir_h * (bf16_to_f32(dvh_b.z) - c_h * (vh.z * ir_h));
            dh_cur.w += ir_h * (bf16_to_f32(dvh_b.w) - c_h * (vh.w * ir_h));

            dm_cur.x += ir_m * (bf16_to_f32(dvm_b.x) - c_m * (vm.x * ir_m));
            dm_cur.y += ir_m * (bf16_to_f32(dvm_b.y) - c_m * (vm.y * ir_m));
            dm_cur.z += ir_m * (bf16_to_f32(dvm_b.z) - c_m * (vm.z * ir_m));
            dm_cur.w += ir_m * (bf16_to_f32(dvm_b.w) - c_m * (vm.w * ir_m));

            row_dh4[i] = dh_cur;
            row_dm4[i] = dm_cur;
        }
        return;
    }

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    float raw_dot_h = 0.0f;
    float raw_dot_m = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vh = row_h[d];
        float vm = row_m[d];
        sq_h += vh * vh;
        sq_m += vm * vm;
        raw_dot_h += bf16_to_f32(row_dvh[d]) * vh;
        raw_dot_m += bf16_to_f32(row_dvm[d]) * vm;
    }
    block_reduce_sum4_256(sq_h, sq_m, raw_dot_h, raw_dot_m, sh_warp);
    const float ir_h = rsqrtf(sq_h * inv_D + eps);
    const float ir_m = rsqrtf(sq_m * inv_D + eps);
    const float c_h  = (raw_dot_h * ir_h) * inv_D;
    const float c_m  = (raw_dot_m * ir_m) * inv_D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float vh = row_h[d] * ir_h;
        float vm = row_m[d] * ir_m;
        row_dh[d] += ir_h * (bf16_to_f32(row_dvh[d]) - c_h * vh);
        row_dm[d] += ir_m * (bf16_to_f32(row_dvm[d]) - c_m * vm);
    }
}

// ============================================================================
// 4. Single-Kernel Fused RDNA3 WMMA Rank-64 MessageGate (Forward & Backward)
// ============================================================================
// Eliminates all intermediate [T, 2*D] and [T, D] VRAM round-trips and hipBLASLt
// scratch buffers by keeping BM=16 tokens per block inside RX 7900 XTX Infinity
// Cache (MALL) across Pass 1 and Pass 2 while using hardware Wave32 BF16 WMMA
// (__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32) for all rank-64 projections.
//
// Preconditions (enforced by Zig launcher):
//   R == 64, (D % 64) == 0, D >= 512, all buffers 16-byte aligned.
// Launch: gridDim.x = ceilDiv(T, 16), blockDim.x = 128 (4 Wave32 warps).

typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned short f32_to_bf16_fast(float f) {
    unsigned int u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ u16x4 pack_f32x4_to_u16x4_fast(f32x4 v) {
    u16x4 r;
    r.x = f32_to_bf16_fast(v.x);
    r.y = f32_to_bf16_fast(v.y);
    r.z = f32_to_bf16_fast(v.z);
    r.w = f32_to_bf16_fast(v.w);
    return r;
}

__device__ __forceinline__ f32x8 wmma_bf16(bf16x16 a, bf16x16 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ bf16x16 load_bf16x16_v4(const unsigned short* ptr) {
    const u32x4* p = reinterpret_cast<const u32x4*>(ptr);
    u32x4 v0 = p[0];
    u32x4 v1 = p[1];
    bf16x16 f;
    f[0]  = (short)(v0.x & 0xffffu); f[1]  = (short)(v0.x >> 16);
    f[2]  = (short)(v0.y & 0xffffu); f[3]  = (short)(v0.y >> 16);
    f[4]  = (short)(v0.z & 0xffffu); f[5]  = (short)(v0.z >> 16);
    f[6]  = (short)(v0.w & 0xffffu); f[7]  = (short)(v0.w >> 16);
    f[8]  = (short)(v1.x & 0xffffu); f[9]  = (short)(v1.x >> 16);
    f[10] = (short)(v1.y & 0xffffu); f[11] = (short)(v1.y >> 16);
    f[12] = (short)(v1.z & 0xffffu); f[13] = (short)(v1.z >> 16);
    f[14] = (short)(v1.w & 0xffffu); f[15] = (short)(v1.w >> 16);
    return f;
}

__device__ __forceinline__ bf16x16 load_bf16x16_lds64(const unsigned short* ptr) {
    const u32x2* p = reinterpret_cast<const u32x2*>(ptr);
    u32x2 v0 = p[0];
    u32x2 v1 = p[1];
    u32x2 v2 = p[2];
    u32x2 v3 = p[3];
    bf16x16 f;
    f[0]  = (short)(v0.x & 0xffffu); f[1]  = (short)(v0.x >> 16);
    f[2]  = (short)(v0.y & 0xffffu); f[3]  = (short)(v0.y >> 16);
    f[4]  = (short)(v1.x & 0xffffu); f[5]  = (short)(v1.x >> 16);
    f[6]  = (short)(v1.y & 0xffffu); f[7]  = (short)(v1.y >> 16);
    f[8]  = (short)(v2.x & 0xffffu); f[9]  = (short)(v2.x >> 16);
    f[10] = (short)(v2.y & 0xffffu); f[11] = (short)(v2.y >> 16);
    f[12] = (short)(v3.x & 0xffffu); f[13] = (short)(v3.x >> 16);
    f[14] = (short)(v3.y & 0xffffu); f[15] = (short)(v3.y >> 16);
    return f;
}

__device__ __forceinline__ u32x4 pack_f32x8_to_u32x4_fast(f32x4 a, f32x4 b) {
    u32x4 r;
    r.x = (unsigned int)f32_to_bf16_fast(a.x) | ((unsigned int)f32_to_bf16_fast(a.y) << 16);
    r.y = (unsigned int)f32_to_bf16_fast(a.z) | ((unsigned int)f32_to_bf16_fast(a.w) << 16);
    r.z = (unsigned int)f32_to_bf16_fast(b.x) | ((unsigned int)f32_to_bf16_fast(b.y) << 16);
    r.w = (unsigned int)f32_to_bf16_fast(b.z) | ((unsigned int)f32_to_bf16_fast(b.w) << 16);
    return r;
}

// Single-kernel fused Forward for R=64:
//   Pass 1: stream h, m once -> compute inv_rms_h, inv_rms_m and WMMA down_proj -> g_lat [16, 64]
//   Pass 2: WMMA forget_proj & gain_proj from register-resident g_lat -> fused tanh mix -> out
// Safe when out aliases h or m.
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_fwd(
    const float* h,                              // [T, D] FP32
    const float* m,                              // [T, D] FP32
    const unsigned short* __restrict__ down_w,   // [64, 2*D] BF16
    const unsigned short* __restrict__ forget_w, // [D, 64] BF16
    const unsigned short* __restrict__ gain_w,   // [D, 64] BF16
    float* __restrict__ g_lat,                   // [T, 64] FP32
    float* out,                                  // [T, D] FP32 (may alias h or m)
    int T,
    int D,
    float eps
) {
    const int t_base = blockIdx.x * 16;
    if (t_base >= T) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const float inv_D = 1.0f / (float)D;
    const long long stride_2d = 2LL * D;

    __shared__ __attribute__((aligned(16))) unsigned short sh_h[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_m[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_glat[16][72];
    __shared__ float sh_ir_h[16];
    __shared__ float sh_ir_m[16];

    // Pass 1: single read of h, m -> accumulate sq_h, sq_m and unnormalized WMMA down_proj
    const int ld_row  = tid >> 3;
    const int ld_col8 = (tid & 7) * 8;
    const int ld_t    = t_base + ld_row;
    const bool ld_valid = (ld_t < T);
    const f32x4* row_h4 = ld_valid ? reinterpret_cast<const f32x4*>(h + (long long)ld_t * D) : nullptr;
    const f32x4* row_m4 = ld_valid ? reinterpret_cast<const f32x4*>(m + (long long)ld_t * D) : nullptr;

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    f32x8 acc_h = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_m = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int r_row = wid * 16 + idx16;
    const unsigned short* wh_base = down_w + (long long)r_row * stride_2d;
    const unsigned short* wm_base = wh_base + D;

    for (int d_base = 0; d_base < D; d_base += 64) {
        u32x4* sh_h128 = reinterpret_cast<u32x4*>(&sh_h[ld_row][ld_col8]);
        u32x4* sh_m128 = reinterpret_cast<u32x4*>(&sh_m[ld_row][ld_col8]);
        if (ld_valid) {
            const int c4 = (d_base + ld_col8) >> 2;
            f32x4 h0 = row_h4[c4];
            f32x4 h1 = row_h4[c4 + 1];
            f32x4 m0 = row_m4[c4];
            f32x4 m1 = row_m4[c4 + 1];
            sq_h += h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w
                  + h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
            sq_m += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w
                  + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w;
            *sh_h128 = pack_f32x8_to_u32x4_fast(h0, h1);
            *sh_m128 = pack_f32x8_to_u32x4_fast(m0, m1);
        } else {
            u32x4 z128 = {0u, 0u, 0u, 0u};
            *sh_h128 = z128;
            *sh_m128 = z128;
        }
        __syncthreads();

        const unsigned short* wh_tile = wh_base + d_base;
        const unsigned short* wm_tile = wm_base + d_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bf16x16 hf  = load_bf16x16_v4(&sh_h[idx16][ks * 16]);
            bf16x16 whf = load_bf16x16_v4(wh_tile + ks * 16);
            acc_h = wmma_bf16(whf, hf, acc_h);

            bf16x16 mf  = load_bf16x16_v4(&sh_m[idx16][ks * 16]);
            bf16x16 wmf = load_bf16x16_v4(wm_tile + ks * 16);
            acc_m = wmma_bf16(wmf, mf, acc_m);
        }
        __syncthreads();
    }

    // Reduce sq_h, sq_m across the 8 contiguous lanes owning each row
    sq_h += __shfl_xor(sq_h, 4, 32);
    sq_h += __shfl_xor(sq_h, 2, 32);
    sq_h += __shfl_xor(sq_h, 1, 32);
    sq_m += __shfl_xor(sq_m, 4, 32);
    sq_m += __shfl_xor(sq_m, 2, 32);
    sq_m += __shfl_xor(sq_m, 1, 32);
    if ((tid & 7) == 0) {
        sh_ir_h[ld_row] = rsqrtf(sq_h * inv_D + eps);
        sh_ir_m[ld_row] = rsqrtf(sq_m * inv_D + eps);
    }
    __syncthreads();

    // Scale by inv_rms, store FP32 g_lat and BF16 sh_glat
    const float ir_h = sh_ir_h[idx16];
    const float ir_m = sh_ir_m[idx16];
    const int tok_t = t_base + idx16;
    const bool tok_valid = (tok_t < T);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = wid * 16 + half + 2 * k;
        const float gl = tok_valid ? (acc_h[k] * ir_h + acc_m[k] * ir_m) : 0.0f;
        if (tok_valid) {
            g_lat[(long long)tok_t * 64 + r] = gl;
        }
        sh_glat[idx16][r] = f32_to_bf16_fast(gl);
    }
    __syncthreads();

    // Pass 2: Load g_lat into registers, compute forget & gain via WMMA, apply tanh mix
    bf16x16 gl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        gl_frag[rs] = load_bf16x16_v4(&sh_glat[idx16][rs * 16]);
    }

    for (int d_base = 0; d_base < D; d_base += 64) {
        const int d_col = d_base + wid * 16 + idx16;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf = load_bf16x16_v4(fw_row + rs * 16);
            bf16x16 gwf = load_bf16x16_v4(gw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);
        }

        // Prefetch all 8 h & m elements in parallel before tanh pipeline (hides global load latency)
        float hv_arr[8], mv_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k] = h[off];
                mv_arr[k] = m[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                const float fg = fast_tanh_f32(f_raw[k]);
                const float gg = fast_tanh_f32(g_raw[k]);
                out[off] = fmaf(1.0f - fg, hv_arr[k], gg * mv_arr[k]);
            }
        }
    }
}

// Single-kernel fused Backward for R=64:
//   Pass 1: compute f_raw, g_raw, df_raw, dg_raw -> accumulate d_g_lat, proj_h, proj_m, sq_h, sq_m
//           (uses exact bilinear identity dot(d_vh, h) = dot(d_g_lat, proj_h) -> zero extra pass!)
//   Pass 2: recompute f_raw, g_raw + WMMA d_vh, d_vm -> write final d_h, d_m in one coalesced pass.
// 100% safe for arbitrary pointer aliasing among h, m, d_out, d_h, d_m!
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_bwd(
    const float* h,                              // [T, D] FP32
    const float* m,                              // [T, D] FP32
    const float* __restrict__ g_lat,             // [T, 64] FP32
    const unsigned short* __restrict__ down_w,   // [64, 2*D] BF16
    const unsigned short* __restrict__ forget_w, // [D, 64] BF16
    const unsigned short* __restrict__ gain_w,   // [D, 64] BF16
    const float* d_out,                          // [T, D] FP32
    float* __restrict__ d_g_lat,                 // [T, 64] FP32
    float* d_h,                                  // [T, D] FP32 (may alias h, m, or d_out)
    float* d_m,                                  // [T, D] FP32 (may alias h, m, or d_out)
    int T,
    int D,
    float eps
) {
    const int t_base = blockIdx.x * 16;
    if (t_base >= T) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const float inv_D = 1.0f / (float)D;
    const long long stride_2d = 2LL * D;

    // Total LDS: 31,232 B (<= 32 KiB -> 2 blocks/CU) with 16-byte aligned stride 72 for ds_read_b128!
    __shared__ __attribute__((aligned(16))) unsigned short sh_glat[16][72];
    __shared__ __attribute__((aligned(16))) union {
        struct {
            unsigned short h[16][72];
            unsigned short m[16][72];
            unsigned short df[16][72];
            unsigned short dg[16][72];
        } p1;
        unsigned short dglat[16][72];
    } sh_act;
    __shared__ __attribute__((aligned(16))) unsigned short sh_fwT[64][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_gwT[64][72];
    __shared__ float sh_sq_h[4][16];
    __shared__ float sh_sq_m[4][16];
    __shared__ float sh_dot_h[4][16];
    __shared__ float sh_dot_m[4][16];
    __shared__ float sh_ir_h[16];
    __shared__ float sh_ir_m[16];
    __shared__ float sh_coeff_h[16];
    __shared__ float sh_coeff_m[16];

    // Load g_lat [16, 64] FP32 -> sh_glat [16, 64] BF16
    {
        const int ld_row  = tid >> 3;
        const int ld_col8 = (tid & 7) * 8;
        const int ld_t    = t_base + ld_row;
        u32x4* dst128 = reinterpret_cast<u32x4*>(&sh_glat[ld_row][ld_col8]);
        if (ld_t < T) {
            const f32x4* src4 = reinterpret_cast<const f32x4*>(g_lat + (long long)ld_t * 64 + ld_col8);
            *dst128 = pack_f32x8_to_u32x4_fast(src4[0], src4[1]);
        } else {
            u32x4 z128 = {0u, 0u, 0u, 0u};
            *dst128 = z128;
        }
    }
    __syncthreads();

    bf16x16 gl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        gl_frag[rs] = load_bf16x16_v4(&sh_glat[idx16][rs * 16]);
    }

    f32x8 acc_dglat  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_proj_h = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_proj_m = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq_h_local[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq_m_local[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int d_local = wid * 16 + idx16;
    const int r_row   = wid * 16 + idx16;
    const unsigned short* wh_base = down_w + (long long)r_row * stride_2d;
    const unsigned short* wm_base = wh_base + D;

    // Pass 1: accumulate d_g_lat, proj_h, proj_m, sq_h, sq_m
    for (int d_base = 0; d_base < D; d_base += 64) {
        const int d_col = d_base + d_local;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf = load_bf16x16_v4(fw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            if (half == 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    sh_fwT[rs * 16 + j][d_local] = (unsigned short)fwf[j];
                }
            }
            bf16x16 gwf = load_bf16x16_v4(gw_row + rs * 16);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);
            if (half == 1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    sh_gwT[rs * 16 + j][d_local] = (unsigned short)gwf[j];
                }
            }
        }

        float hv_arr[8], mv_arr[8], dov_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k]  = h[off];
                mv_arr[k]  = m[off];
                dov_arr[k] = d_out[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int tok = half + 2 * k;
            const int t = t_base + tok;
            if (t < T) {
                const float hv  = hv_arr[k];
                const float mv  = mv_arr[k];
                const float dov = dov_arr[k];
                sq_h_local[k] += hv * hv;
                sq_m_local[k] += mv * mv;
                const float fg = fast_tanh_f32(f_raw[k]);
                const float gg = fast_tanh_f32(g_raw[k]);
                const float df = -dov * hv * (1.0f - fg * fg);
                const float dg =  dov * mv * (1.0f - gg * gg);
                sh_act.p1.h[tok][d_local]  = f32_to_bf16_fast(hv);
                sh_act.p1.m[tok][d_local]  = f32_to_bf16_fast(mv);
                sh_act.p1.df[tok][d_local] = f32_to_bf16_fast(df);
                sh_act.p1.dg[tok][d_local] = f32_to_bf16_fast(dg);
            } else {
                sh_act.p1.h[tok][d_local]  = 0;
                sh_act.p1.m[tok][d_local]  = 0;
                sh_act.p1.df[tok][d_local] = 0;
                sh_act.p1.dg[tok][d_local] = 0;
            }
        }
        __syncthreads();

        const unsigned short* wh_tile = wh_base + d_base;
        const unsigned short* wm_tile = wm_base + d_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bf16x16 dff  = load_bf16x16_v4(&sh_act.p1.df[idx16][ks * 16]);
            bf16x16 fwtf = load_bf16x16_v4(&sh_fwT[r_row][ks * 16]);
            acc_dglat = wmma_bf16(fwtf, dff, acc_dglat);

            bf16x16 dgf  = load_bf16x16_v4(&sh_act.p1.dg[idx16][ks * 16]);
            bf16x16 gwtf = load_bf16x16_v4(&sh_gwT[r_row][ks * 16]);
            acc_dglat = wmma_bf16(gwtf, dgf, acc_dglat);

            bf16x16 hf  = load_bf16x16_v4(&sh_act.p1.h[idx16][ks * 16]);
            bf16x16 whf = load_bf16x16_v4(wh_tile + ks * 16);
            acc_proj_h = wmma_bf16(whf, hf, acc_proj_h);

            bf16x16 mf  = load_bf16x16_v4(&sh_act.p1.m[idx16][ks * 16]);
            bf16x16 wmf = load_bf16x16_v4(wm_tile + ks * 16);
            acc_proj_m = wmma_bf16(wmf, mf, acc_proj_m);
        }
        __syncthreads();
    }

    // Reduce sq_h_local and sq_m_local across idx16 (0..15) per warp
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float shv = sq_h_local[k];
        shv += __shfl_xor(shv, 8, 32);
        shv += __shfl_xor(shv, 4, 32);
        shv += __shfl_xor(shv, 2, 32);
        shv += __shfl_xor(shv, 1, 32);

        float smv = sq_m_local[k];
        smv += __shfl_xor(smv, 8, 32);
        smv += __shfl_xor(smv, 4, 32);
        smv += __shfl_xor(smv, 2, 32);
        smv += __shfl_xor(smv, 1, 32);

        if (idx16 == 0) {
            sh_sq_h[wid][half + 2 * k] = shv;
            sh_sq_m[wid][half + 2 * k] = smv;
        }
    }

    // Store d_g_lat, sh_act.dglat, and compute partial bilinear dot products dot(d_g_lat, proj_{h,m})
    const int tok_t = t_base + idx16;
    const bool tok_valid = (tok_t < T);
    float pdot_h = 0.0f;
    float pdot_m = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = wid * 16 + half + 2 * k;
        const float dg = tok_valid ? acc_dglat[k] : 0.0f;
        if (tok_valid) {
            d_g_lat[(long long)tok_t * 64 + r] = dg;
        }
        sh_act.dglat[idx16][r] = f32_to_bf16_fast(dg);
        pdot_h += dg * acc_proj_h[k];
        pdot_m += dg * acc_proj_m[k];
    }
    pdot_h += __shfl_xor(pdot_h, 16, 32);
    pdot_m += __shfl_xor(pdot_m, 16, 32);
    if (half == 0) {
        sh_dot_h[wid][idx16] = pdot_h;
        sh_dot_m[wid][idx16] = pdot_m;
    }
    __syncthreads();

    if (tid < 16) {
        const float tot_sq_h  = sh_sq_h[0][tid]  + sh_sq_h[1][tid]  + sh_sq_h[2][tid]  + sh_sq_h[3][tid];
        const float tot_sq_m  = sh_sq_m[0][tid]  + sh_sq_m[1][tid]  + sh_sq_m[2][tid]  + sh_sq_m[3][tid];
        const float tot_dot_h = sh_dot_h[0][tid] + sh_dot_h[1][tid] + sh_dot_h[2][tid] + sh_dot_h[3][tid];
        const float tot_dot_m = sh_dot_m[0][tid] + sh_dot_m[1][tid] + sh_dot_m[2][tid] + sh_dot_m[3][tid];
        const float ir_h = rsqrtf(tot_sq_h * inv_D + eps);
        const float ir_m = rsqrtf(tot_sq_m * inv_D + eps);
        sh_ir_h[tid]    = ir_h;
        sh_ir_m[tid]    = ir_m;
        sh_coeff_h[tid] = (tot_dot_h * inv_D) * ir_h * ir_h * ir_h;
        sh_coeff_m[tid] = (tot_dot_m * inv_D) * ir_m * ir_m * ir_m;
    }
    __syncthreads();

    // Pass 2: transpose down_w tiles -> WMMA d_vh, d_vm & recomputed f_raw, g_raw -> final d_h, d_m
    bf16x16 dgl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        dgl_frag[rs] = load_bf16x16_v4(&sh_act.dglat[idx16][rs * 16]);
    }

    const int r_ld   = tid & 63;
    const int d_half = (tid >> 6) * 32;
    const unsigned short* dw_h_row = down_w + (long long)r_ld * stride_2d + d_half;
    const unsigned short* dw_m_row = dw_h_row + D;

    for (int d_base = 0; d_base < D; d_base += 64) {
        const u32x4* src_h = reinterpret_cast<const u32x4*>(dw_h_row + d_base);
        const u32x4* src_m = reinterpret_cast<const u32x4*>(dw_m_row + d_base);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            u32x4 vh = src_h[g];
            u32x4 vm = src_m[g];
            const int dl = d_half + g * 8;
            sh_fwT[dl + 0][r_ld] = (unsigned short)(vh.x & 0xffffu);
            sh_fwT[dl + 1][r_ld] = (unsigned short)(vh.x >> 16);
            sh_fwT[dl + 2][r_ld] = (unsigned short)(vh.y & 0xffffu);
            sh_fwT[dl + 3][r_ld] = (unsigned short)(vh.y >> 16);
            sh_fwT[dl + 4][r_ld] = (unsigned short)(vh.z & 0xffffu);
            sh_fwT[dl + 5][r_ld] = (unsigned short)(vh.z >> 16);
            sh_fwT[dl + 6][r_ld] = (unsigned short)(vh.w & 0xffffu);
            sh_fwT[dl + 7][r_ld] = (unsigned short)(vh.w >> 16);

            sh_gwT[dl + 0][r_ld] = (unsigned short)(vm.x & 0xffffu);
            sh_gwT[dl + 1][r_ld] = (unsigned short)(vm.x >> 16);
            sh_gwT[dl + 2][r_ld] = (unsigned short)(vm.y & 0xffffu);
            sh_gwT[dl + 3][r_ld] = (unsigned short)(vm.y >> 16);
            sh_gwT[dl + 4][r_ld] = (unsigned short)(vm.z & 0xffffu);
            sh_gwT[dl + 5][r_ld] = (unsigned short)(vm.z >> 16);
            sh_gwT[dl + 6][r_ld] = (unsigned short)(vm.w & 0xffffu);
            sh_gwT[dl + 7][r_ld] = (unsigned short)(vm.w >> 16);
        }
        __syncthreads();

        const int d_col = d_base + d_local;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 dvh   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 dvm   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf  = load_bf16x16_v4(fw_row + rs * 16);
            bf16x16 gwf  = load_bf16x16_v4(gw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);

            bf16x16 dwhf = load_bf16x16_v4(&sh_fwT[d_local][rs * 16]);
            bf16x16 dwmf = load_bf16x16_v4(&sh_gwT[d_local][rs * 16]);
            dvh = wmma_bf16(dgl_frag[rs], dwhf, dvh);
            dvm = wmma_bf16(dgl_frag[rs], dwmf, dvm);
        }

        float hv_arr[8], mv_arr[8], dov_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k]  = h[off];
                mv_arr[k]  = m[off];
                dov_arr[k] = d_out[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int tok = half + 2 * k;
            const int t = t_base + tok;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                const float fg  = fast_tanh_f32(f_raw[k]);
                const float gg  = fast_tanh_f32(g_raw[k]);
                d_h[off] = dov_arr[k] * (1.0f - fg) + sh_ir_h[tok] * dvh[k] - sh_coeff_h[tok] * hv_arr[k];
                d_m[off] = dov_arr[k] * gg          + sh_ir_m[tok] * dvm[k] - sh_coeff_m[tok] * mv_arr[k];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4b. High-MLP Split-D RDNA3 WMMA Rank-64 MessageGate (Forward & Backward)
// ============================================================================
// Saturates all 96 CUs for medium T (9 <= T <= 512, e.g. T=128 prefill/fwd_only,
// T=148 ELM fwdbwd, T=73 Guard-4, HTTP cold/cached TTFT) by splitting D=2304
// across split_d blocks (grid = (ceilDiv(T, 16), split_d, 1) -> 72..108 blocks!).
// Deterministic atomic-free L2-resident partial reduction (zero memset, zero atomics,
// bit-for-bit deterministic, exact same WMMA+FP32 numerics as single-kernel path!).

// Split-D Forward Pass 1:
//   Each (t_blk, d_blk) computes partial acc_h[64][16], acc_m[64][16], sq_h[16], sq_m[16]
//   into L2-resident scratch slot (2080 floats = 8320 B per (t_blk, d_blk)).
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_fwd_splitd_p1(
    const float* __restrict__ h,                 // [T, D] FP32
    const float* __restrict__ m,                 // [T, D] FP32
    const unsigned short* __restrict__ down_w,   // [64, 2*D] BF16
    float* __restrict__ scratch,                 // [n_t * split_d * 2080] FP32
    int T,
    int D,
    int split_d
) {
    const int t_blk = blockIdx.x;
    const int d_blk = blockIdx.y;
    const int t_base = t_blk * 16;
    if (t_base >= T || d_blk >= split_d) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const int tiles_per_blk = (D >> 6) / split_d;
    const int d_start = d_blk * tiles_per_blk * 64;
    const int d_end   = d_start + tiles_per_blk * 64;
    const long long stride_2d = 2LL * D;

    __shared__ __attribute__((aligned(16))) unsigned short sh_h[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_m[16][72];

    const int ld_row  = tid >> 3;
    const int ld_col8 = (tid & 7) * 8;
    const int ld_t    = t_base + ld_row;
    const bool ld_valid = (ld_t < T);
    const f32x4* row_h4 = ld_valid ? reinterpret_cast<const f32x4*>(h + (long long)ld_t * D) : nullptr;
    const f32x4* row_m4 = ld_valid ? reinterpret_cast<const f32x4*>(m + (long long)ld_t * D) : nullptr;

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    f32x8 acc_h = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_m = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int r_row = wid * 16 + idx16;
    const unsigned short* wh_base = down_w + (long long)r_row * stride_2d;
    const unsigned short* wm_base = wh_base + D;

    for (int d_base = d_start; d_base < d_end; d_base += 64) {
        u32x4* sh_h128 = reinterpret_cast<u32x4*>(&sh_h[ld_row][ld_col8]);
        u32x4* sh_m128 = reinterpret_cast<u32x4*>(&sh_m[ld_row][ld_col8]);
        if (ld_valid) {
            const int c4 = (d_base + ld_col8) >> 2;
            f32x4 h0 = row_h4[c4];
            f32x4 h1 = row_h4[c4 + 1];
            f32x4 m0 = row_m4[c4];
            f32x4 m1 = row_m4[c4 + 1];
            sq_h += h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w
                  + h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
            sq_m += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w
                  + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w;
            *sh_h128 = pack_f32x8_to_u32x4_fast(h0, h1);
            *sh_m128 = pack_f32x8_to_u32x4_fast(m0, m1);
        } else {
            u32x4 z128 = {0u, 0u, 0u, 0u};
            *sh_h128 = z128;
            *sh_m128 = z128;
        }
        __syncthreads();

        const unsigned short* wh_tile = wh_base + d_base;
        const unsigned short* wm_tile = wm_base + d_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bf16x16 hf  = load_bf16x16_v4(&sh_h[idx16][ks * 16]);
            bf16x16 whf = load_bf16x16_v4(wh_tile + ks * 16);
            acc_h = wmma_bf16(whf, hf, acc_h);

            bf16x16 mf  = load_bf16x16_v4(&sh_m[idx16][ks * 16]);
            bf16x16 wmf = load_bf16x16_v4(wm_tile + ks * 16);
            acc_m = wmma_bf16(wmf, mf, acc_m);
        }
        __syncthreads();
    }

    sq_h += __shfl_xor(sq_h, 4, 32);
    sq_h += __shfl_xor(sq_h, 2, 32);
    sq_h += __shfl_xor(sq_h, 1, 32);
    sq_m += __shfl_xor(sq_m, 4, 32);
    sq_m += __shfl_xor(sq_m, 2, 32);
    sq_m += __shfl_xor(sq_m, 1, 32);

    float* slot = scratch + (long long)(t_blk * split_d + d_blk) * 2080LL;
    if ((tid & 7) == 0) {
        slot[2048 + ld_row] = sq_h;
        slot[2064 + ld_row] = sq_m;
    }
    // Coalesced [r][idx16] layout: lanes 0..15 write 64 contiguous bytes per r!
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = wid * 16 + half + 2 * k;
        slot[       r * 16 + idx16] = acc_h[k];
        slot[1024 + r * 16 + idx16] = acc_m[k];
    }
}

// Split-D Forward Pass 2:
//   Deterministically reduces partial sums across split_d in L2, writes g_lat (d_blk==0),
//   and computes WMMA forget_w/gain_w + tanh mix for this block's disjoint D slice [d_start, d_end).
//   100% safe when out aliases h or m!
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_fwd_splitd_p2(
    const float* h,                              // [T, D] FP32
    const float* m,                              // [T, D] FP32
    const unsigned short* __restrict__ forget_w, // [D, 64] BF16
    const unsigned short* __restrict__ gain_w,   // [D, 64] BF16
    const float* __restrict__ scratch,           // [n_t * split_d * 2080] FP32
    float* __restrict__ g_lat,                   // [T, 64] FP32
    float* out,                                  // [T, D] FP32 (may alias h or m)
    int T,
    int D,
    int split_d,
    float eps
) {
    const int t_blk = blockIdx.x;
    const int d_blk = blockIdx.y;
    const int t_base = t_blk * 16;
    if (t_base >= T || d_blk >= split_d) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const float inv_D = 1.0f / (float)D;
    const int tiles_per_blk = (D >> 6) / split_d;
    const int d_start = d_blk * tiles_per_blk * 64;
    const int d_end   = d_start + tiles_per_blk * 64;

    __shared__ __attribute__((aligned(16))) unsigned short sh_glat[16][72];
    __shared__ float sh_ir_h[16];
    __shared__ float sh_ir_m[16];

    const float* t_scratch = scratch + (long long)(t_blk * split_d) * 2080LL;

    if (tid < 16) {
        float sq_h = 0.0f;
        float sq_m = 0.0f;
        for (int b = 0; b < split_d; ++b) {
            const float* sb = t_scratch + (long long)b * 2080LL;
            sq_h += sb[2048 + tid];
            sq_m += sb[2064 + tid];
        }
        sh_ir_h[tid] = rsqrtf(sq_h * inv_D + eps);
        sh_ir_m[tid] = rsqrtf(sq_m * inv_D + eps);
    }
    __syncthreads();

    // Deterministic coalesced reduction of acc_h, acc_m over b = 0..split_d-1
    const int tok   = tid & 15;
    const int r_grp = tid >> 4; // 0..7
    const float ir_h = sh_ir_h[tok];
    const float ir_m = sh_ir_m[tok];
    const int tok_t = t_base + tok;
    const bool tok_valid = (tok_t < T);
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = r_grp + s * 8;
        float ah = 0.0f;
        float am = 0.0f;
        for (int b = 0; b < split_d; ++b) {
            const float* sb = t_scratch + (long long)b * 2080LL;
            ah += sb[       r * 16 + tok];
            am += sb[1024 + r * 16 + tok];
        }
        const float gl = tok_valid ? (ah * ir_h + am * ir_m) : 0.0f;
        if (d_blk == 0 && tok_valid) {
            g_lat[(long long)tok_t * 64 + r] = gl;
        }
        sh_glat[tok][r] = f32_to_bf16_fast(gl);
    }
    __syncthreads();

    bf16x16 gl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        gl_frag[rs] = load_bf16x16_v4(&sh_glat[idx16][rs * 16]);
    }

    for (int d_base = d_start; d_base < d_end; d_base += 64) {
        const int d_col = d_base + wid * 16 + idx16;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf = load_bf16x16_v4(fw_row + rs * 16);
            bf16x16 gwf = load_bf16x16_v4(gw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);
        }

        float hv_arr[8], mv_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k] = h[off];
                mv_arr[k] = m[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                const float fg = fast_tanh_f32(f_raw[k]);
                const float gg = fast_tanh_f32(g_raw[k]);
                out[off] = fmaf(1.0f - fg, hv_arr[k], gg * mv_arr[k]);
            }
        }
    }
}

// Split-D Backward Pass 1:
//   Each (t_blk, d_blk) computes partial d_g_lat[64][16], proj_h[64][16], proj_m[64][16],
//   sq_h[16], sq_m[16] into L2-resident scratch slot (3104 floats = 12416 B per (t_blk, d_blk)).
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_bwd_splitd_p1(
    const float* __restrict__ h,                 // [T, D] FP32
    const float* __restrict__ m,                 // [T, D] FP32
    const float* __restrict__ g_lat,             // [T, 64] FP32
    const unsigned short* __restrict__ down_w,   // [64, 2*D] BF16
    const unsigned short* __restrict__ forget_w, // [D, 64] BF16
    const unsigned short* __restrict__ gain_w,   // [D, 64] BF16
    const float* __restrict__ d_out,             // [T, D] FP32
    float* __restrict__ scratch,                 // [n_t * split_d * 3104] FP32
    int T,
    int D,
    int split_d
) {
    const int t_blk = blockIdx.x;
    const int d_blk = blockIdx.y;
    const int t_base = t_blk * 16;
    if (t_base >= T || d_blk >= split_d) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const int tiles_per_blk = (D >> 6) / split_d;
    const int d_start = d_blk * tiles_per_blk * 64;
    const int d_end   = d_start + tiles_per_blk * 64;
    const long long stride_2d = 2LL * D;

    __shared__ __attribute__((aligned(16))) unsigned short sh_glat[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_h[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_m[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_df[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_dg[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_fwT[64][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_gwT[64][72];
    __shared__ float sh_sq_h[4][16];
    __shared__ float sh_sq_m[4][16];

    {
        const int ld_row  = tid >> 3;
        const int ld_col8 = (tid & 7) * 8;
        const int ld_t    = t_base + ld_row;
        u32x4* dst128 = reinterpret_cast<u32x4*>(&sh_glat[ld_row][ld_col8]);
        if (ld_t < T) {
            const f32x4* src4 = reinterpret_cast<const f32x4*>(g_lat + (long long)ld_t * 64 + ld_col8);
            *dst128 = pack_f32x8_to_u32x4_fast(src4[0], src4[1]);
        } else {
            u32x4 z128 = {0u, 0u, 0u, 0u};
            *dst128 = z128;
        }
    }
    __syncthreads();

    bf16x16 gl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        gl_frag[rs] = load_bf16x16_v4(&sh_glat[idx16][rs * 16]);
    }

    f32x8 acc_dglat  = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_proj_h = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc_proj_m = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq_h_local[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sq_m_local[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int d_local = wid * 16 + idx16;
    const int r_row   = wid * 16 + idx16;
    const unsigned short* wh_base = down_w + (long long)r_row * stride_2d;
    const unsigned short* wm_base = wh_base + D;

    for (int d_base = d_start; d_base < d_end; d_base += 64) {
        const int d_col = d_base + d_local;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf = load_bf16x16_v4(fw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            if (half == 0) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    sh_fwT[rs * 16 + j][d_local] = (unsigned short)fwf[j];
                }
            }
            bf16x16 gwf = load_bf16x16_v4(gw_row + rs * 16);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);
            if (half == 1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    sh_gwT[rs * 16 + j][d_local] = (unsigned short)gwf[j];
                }
            }
        }

        float hv_arr[8], mv_arr[8], dov_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k]  = h[off];
                mv_arr[k]  = m[off];
                dov_arr[k] = d_out[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int tok = half + 2 * k;
            const int t = t_base + tok;
            if (t < T) {
                const float hv  = hv_arr[k];
                const float mv  = mv_arr[k];
                const float dov = dov_arr[k];
                sq_h_local[k] += hv * hv;
                sq_m_local[k] += mv * mv;
                const float fg = fast_tanh_f32(f_raw[k]);
                const float gg = fast_tanh_f32(g_raw[k]);
                const float df = -dov * hv * (1.0f - fg * fg);
                const float dg =  dov * mv * (1.0f - gg * gg);
                sh_h[tok][d_local]  = f32_to_bf16_fast(hv);
                sh_m[tok][d_local]  = f32_to_bf16_fast(mv);
                sh_df[tok][d_local] = f32_to_bf16_fast(df);
                sh_dg[tok][d_local] = f32_to_bf16_fast(dg);
            } else {
                sh_h[tok][d_local]  = 0;
                sh_m[tok][d_local]  = 0;
                sh_df[tok][d_local] = 0;
                sh_dg[tok][d_local] = 0;
            }
        }
        __syncthreads();

        const unsigned short* wh_tile = wh_base + d_base;
        const unsigned short* wm_tile = wm_base + d_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bf16x16 dff  = load_bf16x16_v4(&sh_df[idx16][ks * 16]);
            bf16x16 fwtf = load_bf16x16_v4(&sh_fwT[r_row][ks * 16]);
            acc_dglat = wmma_bf16(fwtf, dff, acc_dglat);

            bf16x16 dgf  = load_bf16x16_v4(&sh_dg[idx16][ks * 16]);
            bf16x16 gwtf = load_bf16x16_v4(&sh_gwT[r_row][ks * 16]);
            acc_dglat = wmma_bf16(gwtf, dgf, acc_dglat);

            bf16x16 hf  = load_bf16x16_v4(&sh_h[idx16][ks * 16]);
            bf16x16 whf = load_bf16x16_v4(wh_tile + ks * 16);
            acc_proj_h = wmma_bf16(whf, hf, acc_proj_h);

            bf16x16 mf  = load_bf16x16_v4(&sh_m[idx16][ks * 16]);
            bf16x16 wmf = load_bf16x16_v4(wm_tile + ks * 16);
            acc_proj_m = wmma_bf16(wmf, mf, acc_proj_m);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float shv = sq_h_local[k];
        shv += __shfl_xor(shv, 8, 32);
        shv += __shfl_xor(shv, 4, 32);
        shv += __shfl_xor(shv, 2, 32);
        shv += __shfl_xor(shv, 1, 32);

        float smv = sq_m_local[k];
        smv += __shfl_xor(smv, 8, 32);
        smv += __shfl_xor(smv, 4, 32);
        smv += __shfl_xor(smv, 2, 32);
        smv += __shfl_xor(smv, 1, 32);

        if (idx16 == 0) {
            sh_sq_h[wid][half + 2 * k] = shv;
            sh_sq_m[wid][half + 2 * k] = smv;
        }
    }
    __syncthreads();

    float* slot = scratch + (long long)(t_blk * split_d + d_blk) * 3104LL;
    if (tid < 16) {
        slot[3072 + tid] = sh_sq_h[0][tid] + sh_sq_h[1][tid] + sh_sq_h[2][tid] + sh_sq_h[3][tid];
        slot[3088 + tid] = sh_sq_m[0][tid] + sh_sq_m[1][tid] + sh_sq_m[2][tid] + sh_sq_m[3][tid];
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = wid * 16 + half + 2 * k;
        slot[       r * 16 + idx16] = acc_dglat[k];
        slot[1024 + r * 16 + idx16] = acc_proj_h[k];
        slot[2048 + r * 16 + idx16] = acc_proj_m[k];
    }
}

// Split-D Backward Pass 2:
//   Deterministically reduces d_g_lat, proj_h, proj_m, sq_h, sq_m across split_d in L2,
//   writes d_g_lat (d_blk==0), and computes final d_h, d_m for disjoint D slice [d_start, d_end).
//   100% safe for arbitrary pointer aliasing among h, m, d_out, d_h, d_m!
extern "C" __global__ __launch_bounds__(128) void message_gate_wmma_r64_bwd_splitd_p2(
    const float* h,                              // [T, D] FP32
    const float* m,                              // [T, D] FP32
    const float* __restrict__ g_lat,             // [T, 64] FP32
    const unsigned short* __restrict__ down_w,   // [64, 2*D] BF16
    const unsigned short* __restrict__ forget_w, // [D, 64] BF16
    const unsigned short* __restrict__ gain_w,   // [D, 64] BF16
    const float* d_out,                          // [T, D] FP32
    const float* __restrict__ scratch,           // [n_t * split_d * 3104] FP32
    float* __restrict__ d_g_lat,                 // [T, 64] FP32
    float* d_h,                                  // [T, D] FP32 (may alias h, m, or d_out)
    float* d_m,                                  // [T, D] FP32 (may alias h, m, or d_out)
    int T,
    int D,
    int split_d,
    float eps
) {
    const int t_blk = blockIdx.x;
    const int d_blk = blockIdx.y;
    const int t_base = t_blk * 16;
    if (t_base >= T || d_blk >= split_d) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int idx16 = lane & 15;
    const int half  = lane >> 4;

    const float inv_D = 1.0f / (float)D;
    const long long stride_2d = 2LL * D;
    const int tiles_per_blk = (D >> 6) / split_d;
    const int d_start = d_blk * tiles_per_blk * 64;
    const int d_end   = d_start + tiles_per_blk * 64;

    __shared__ __attribute__((aligned(16))) unsigned short sh_glat[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_dglat[16][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_fwT[64][72];
    __shared__ __attribute__((aligned(16))) unsigned short sh_gwT[64][72];
    __shared__ float sh_dot_h[8][16];
    __shared__ float sh_dot_m[8][16];
    __shared__ float sh_ir_h[16];
    __shared__ float sh_ir_m[16];
    __shared__ float sh_coeff_h[16];
    __shared__ float sh_coeff_m[16];

    // Load g_lat -> sh_glat
    {
        const int ld_row  = tid >> 3;
        const int ld_col8 = (tid & 7) * 8;
        const int ld_t    = t_base + ld_row;
        u32x4* dst128 = reinterpret_cast<u32x4*>(&sh_glat[ld_row][ld_col8]);
        if (ld_t < T) {
            const f32x4* src4 = reinterpret_cast<const f32x4*>(g_lat + (long long)ld_t * 64 + ld_col8);
            *dst128 = pack_f32x8_to_u32x4_fast(src4[0], src4[1]);
        } else {
            u32x4 z128 = {0u, 0u, 0u, 0u};
            *dst128 = z128;
        }
    }

    const float* t_scratch = scratch + (long long)(t_blk * split_d) * 3104LL;

    if (tid < 16) {
        float tot_sq_h = 0.0f;
        float tot_sq_m = 0.0f;
        for (int b = 0; b < split_d; ++b) {
            const float* sb = t_scratch + (long long)b * 3104LL;
            tot_sq_h += sb[3072 + tid];
            tot_sq_m += sb[3088 + tid];
        }
        sh_ir_h[tid] = rsqrtf(tot_sq_h * inv_D + eps);
        sh_ir_m[tid] = rsqrtf(tot_sq_m * inv_D + eps);
    }

    // Coalesced deterministic reduction of d_g_lat, proj_h, proj_m over b = 0..split_d-1
    const int tok   = tid & 15;
    const int r_grp = tid >> 4; // 0..7
    const int tok_t = t_base + tok;
    const bool tok_valid = (tok_t < T);
    float pdot_h = 0.0f;
    float pdot_m = 0.0f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = r_grp + s * 8;
        float dg = 0.0f;
        float ph = 0.0f;
        float pm = 0.0f;
        for (int b = 0; b < split_d; ++b) {
            const float* sb = t_scratch + (long long)b * 3104LL;
            dg += sb[       r * 16 + tok];
            ph += sb[1024 + r * 16 + tok];
            pm += sb[2048 + r * 16 + tok];
        }
        if (!tok_valid) dg = 0.0f;
        if (d_blk == 0 && tok_valid) {
            d_g_lat[(long long)tok_t * 64 + r] = dg;
        }
        sh_dglat[tok][r] = f32_to_bf16_fast(dg);
        pdot_h += dg * ph;
        pdot_m += dg * pm;
    }
    sh_dot_h[r_grp][tok] = pdot_h;
    sh_dot_m[r_grp][tok] = pdot_m;
    __syncthreads();

    if (tid < 16) {
        float tot_dot_h = 0.0f;
        float tot_dot_m = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            tot_dot_h += sh_dot_h[g][tid];
            tot_dot_m += sh_dot_m[g][tid];
        }
        const float ir_h = sh_ir_h[tid];
        const float ir_m = sh_ir_m[tid];
        sh_coeff_h[tid] = (tot_dot_h * inv_D) * ir_h * ir_h * ir_h;
        sh_coeff_m[tid] = (tot_dot_m * inv_D) * ir_m * ir_m * ir_m;
    }
    __syncthreads();

    bf16x16 gl_frag[4];
    bf16x16 dgl_frag[4];
    #pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        gl_frag[rs]  = load_bf16x16_v4(&sh_glat[idx16][rs * 16]);
        dgl_frag[rs] = load_bf16x16_v4(&sh_dglat[idx16][rs * 16]);
    }

    const int d_local = wid * 16 + idx16;
    const int r_ld    = tid & 63;
    const int d_half  = (tid >> 6) * 32;
    const unsigned short* dw_h_row = down_w + (long long)r_ld * stride_2d + d_half;
    const unsigned short* dw_m_row = dw_h_row + D;

    for (int d_base = d_start; d_base < d_end; d_base += 64) {
        const u32x4* src_h = reinterpret_cast<const u32x4*>(dw_h_row + d_base);
        const u32x4* src_m = reinterpret_cast<const u32x4*>(dw_m_row + d_base);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            u32x4 vh = src_h[g];
            u32x4 vm = src_m[g];
            const int dl = d_half + g * 8;
            sh_fwT[dl + 0][r_ld] = (unsigned short)(vh.x & 0xffffu);
            sh_fwT[dl + 1][r_ld] = (unsigned short)(vh.x >> 16);
            sh_fwT[dl + 2][r_ld] = (unsigned short)(vh.y & 0xffffu);
            sh_fwT[dl + 3][r_ld] = (unsigned short)(vh.y >> 16);
            sh_fwT[dl + 4][r_ld] = (unsigned short)(vh.z & 0xffffu);
            sh_fwT[dl + 5][r_ld] = (unsigned short)(vh.z >> 16);
            sh_fwT[dl + 6][r_ld] = (unsigned short)(vh.w & 0xffffu);
            sh_fwT[dl + 7][r_ld] = (unsigned short)(vh.w >> 16);

            sh_gwT[dl + 0][r_ld] = (unsigned short)(vm.x & 0xffffu);
            sh_gwT[dl + 1][r_ld] = (unsigned short)(vm.x >> 16);
            sh_gwT[dl + 2][r_ld] = (unsigned short)(vm.y & 0xffffu);
            sh_gwT[dl + 3][r_ld] = (unsigned short)(vm.y >> 16);
            sh_gwT[dl + 4][r_ld] = (unsigned short)(vm.z & 0xffffu);
            sh_gwT[dl + 5][r_ld] = (unsigned short)(vm.z >> 16);
            sh_gwT[dl + 6][r_ld] = (unsigned short)(vm.w & 0xffffu);
            sh_gwT[dl + 7][r_ld] = (unsigned short)(vm.w >> 16);
        }
        __syncthreads();

        const int d_col = d_base + d_local;
        const unsigned short* fw_row = forget_w + (long long)d_col * 64;
        const unsigned short* gw_row = gain_w + (long long)d_col * 64;

        f32x8 f_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 g_raw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 dvh   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        f32x8 dvm   = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            bf16x16 fwf  = load_bf16x16_v4(fw_row + rs * 16);
            bf16x16 gwf  = load_bf16x16_v4(gw_row + rs * 16);
            f_raw = wmma_bf16(gl_frag[rs], fwf, f_raw);
            g_raw = wmma_bf16(gl_frag[rs], gwf, g_raw);

            bf16x16 dwhf = load_bf16x16_v4(&sh_fwT[d_local][rs * 16]);
            bf16x16 dwmf = load_bf16x16_v4(&sh_gwT[d_local][rs * 16]);
            dvh = wmma_bf16(dgl_frag[rs], dwhf, dvh);
            dvm = wmma_bf16(dgl_frag[rs], dwmf, dvm);
        }

        float hv_arr[8], mv_arr[8], dov_arr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int t = t_base + half + 2 * k;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                hv_arr[k]  = h[off];
                mv_arr[k]  = m[off];
                dov_arr[k] = d_out[off];
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int tok = half + 2 * k;
            const int t = t_base + tok;
            if (t < T) {
                const long long off = (long long)t * D + d_col;
                const float fg  = fast_tanh_f32(f_raw[k]);
                const float gg  = fast_tanh_f32(g_raw[k]);
                d_h[off] = dov_arr[k] * (1.0f - fg) + sh_ir_h[tok] * dvh[k] - sh_coeff_h[tok] * hv_arr[k];
                d_m[off] = dov_arr[k] * gg          + sh_ir_m[tok] * dvm[k] - sh_coeff_m[tok] * mv_arr[k];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Single-Kernel Fused Small-T / T=1 Decode MessageGate Forward
// ============================================================================
// Eliminates the 2-kernel launch overhead (message_gate_down_fwd + message_gate_mix_fwd)
// and vectorizes down_w / forget_w / gain_w loads with coalesced 128-bit u32x4 transactions.
// Safe when out aliases h or m. Constraints: D <= 4096, R <= 128.
// Launch: gridDim.x = T, blockDim.x = 256 (8 Wave32 warps).
extern "C" __global__ void message_gate_fused_small_t_fwd(
    const float* h,                              // [T, D] FP32
    const float* m,                              // [T, D] FP32
    const unsigned short* __restrict__ down_w,   // [R, 2*D] BF16
    const unsigned short* __restrict__ forget_w, // [D, R] BF16
    const unsigned short* __restrict__ gain_w,   // [D, R] BF16
    float* __restrict__ g_lat,                   // [T, R] FP32
    float* out,                                  // [T, D] FP32 (may alias h or m)
    int T,
    int D,
    int R,
    float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;

    const float* row_h = h + (long long)t * D;
    const float* row_m = m + (long long)t * D;
    float* row_out     = out + (long long)t * D;
    const float inv_D  = 1.0f / (float)D;

    __shared__ __attribute__((aligned(16))) float sh_h[4096];
    __shared__ __attribute__((aligned(16))) float sh_m[4096];
    __shared__ __attribute__((aligned(16))) float sh_glat[128];
    __shared__ float sh_warp[2][8];

    // Step 1: Load h, m into LDS once and accumulate sq_h, sq_m
    float sq_h = 0.0f;
    float sq_m = 0.0f;
    const bool can_hm4 =
        ((D & 3) == 0) &&
        ((((unsigned long long)row_h | (unsigned long long)row_m) & 15ULL) == 0ULL);

    if (can_hm4) {
        const int D4 = D >> 2;
        const f32x4* rh4 = reinterpret_cast<const f32x4*>(row_h);
        const f32x4* rm4 = reinterpret_cast<const f32x4*>(row_m);
        f32x4* sh_h4 = reinterpret_cast<f32x4*>(sh_h);
        f32x4* sh_m4 = reinterpret_cast<f32x4*>(sh_m);
        for (int i = threadIdx.x; i < D4; i += 256) {
            f32x4 vh = rh4[i];
            f32x4 vm = rm4[i];
            sh_h4[i] = vh;
            sh_m4[i] = vm;
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += 256) {
            float vh = row_h[d];
            float vm = row_m[d];
            sh_h[d] = vh;
            sh_m[d] = vm;
            sq_h += vh * vh;
            sq_m += vm * vm;
        }
    }

    block_reduce_sum2_256(sq_h, sq_m, sh_warp);
    const float inv_rms_h = rsqrtf(sq_h * inv_D + eps);
    const float inv_rms_m = rsqrtf(sq_m * inv_D + eps);

    // Step 2: Down projection -> g_lat [R] (8 Wave32 warps in parallel, coalesced u32x4)
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long stride_2d = 2LL * D;
    const bool can_dw8 = ((D & 7) == 0) && ((((unsigned long long)down_w) & 15ULL) == 0ULL);

    if (can_dw8) {
        const int D8 = D >> 3;
        const f32x4* sh_h4 = reinterpret_cast<const f32x4*>(sh_h);
        const f32x4* sh_m4 = reinterpret_cast<const f32x4*>(sh_m);
        for (int r = wid; r < R; r += 8) {
            const unsigned short* w_h = down_w + (long long)r * stride_2d;
            const unsigned short* w_m = w_h + D;
            const u32x4* wh4 = reinterpret_cast<const u32x4*>(w_h);
            const u32x4* wm4 = reinterpret_cast<const u32x4*>(w_m);
            float acc_h = 0.0f;
            float acc_m = 0.0f;
            for (int v = lane; v < D8; v += 32) {
                u32x4 whv = wh4[v];
                u32x4 wmv = wm4[v];
                f32x4 h0 = sh_h4[v << 1];
                f32x4 h1 = sh_h4[(v << 1) | 1];
                f32x4 m0 = sh_m4[v << 1];
                f32x4 m1 = sh_m4[(v << 1) | 1];
                acc_h = fmaf(h0.x, bf16_lo_to_f32(whv.x), acc_h);
                acc_h = fmaf(h0.y, bf16_hi_to_f32(whv.x), acc_h);
                acc_h = fmaf(h0.z, bf16_lo_to_f32(whv.y), acc_h);
                acc_h = fmaf(h0.w, bf16_hi_to_f32(whv.y), acc_h);
                acc_h = fmaf(h1.x, bf16_lo_to_f32(whv.z), acc_h);
                acc_h = fmaf(h1.y, bf16_hi_to_f32(whv.z), acc_h);
                acc_h = fmaf(h1.z, bf16_lo_to_f32(whv.w), acc_h);
                acc_h = fmaf(h1.w, bf16_hi_to_f32(whv.w), acc_h);

                acc_m = fmaf(m0.x, bf16_lo_to_f32(wmv.x), acc_m);
                acc_m = fmaf(m0.y, bf16_hi_to_f32(wmv.x), acc_m);
                acc_m = fmaf(m0.z, bf16_lo_to_f32(wmv.y), acc_m);
                acc_m = fmaf(m0.w, bf16_hi_to_f32(wmv.y), acc_m);
                acc_m = fmaf(m1.x, bf16_lo_to_f32(wmv.z), acc_m);
                acc_m = fmaf(m1.y, bf16_hi_to_f32(wmv.z), acc_m);
                acc_m = fmaf(m1.z, bf16_lo_to_f32(wmv.w), acc_m);
                acc_m = fmaf(m1.w, bf16_hi_to_f32(wmv.w), acc_m);
            }
            float acc = warp_reduce_sum_32(acc_h * inv_rms_h + acc_m * inv_rms_m);
            if (lane == 0) {
                g_lat[(long long)t * R + r] = acc;
                sh_glat[r] = acc;
            }
        }
    } else {
        for (int r = wid; r < R; r += 8) {
            const unsigned short* w_h = down_w + (long long)r * stride_2d;
            const unsigned short* w_m = w_h + D;
            float acc = 0.0f;
            for (int d = lane; d < D; d += 32) {
                acc += (sh_h[d] * inv_rms_h) * bf16_to_f32(w_h[d])
                     + (sh_m[d] * inv_rms_m) * bf16_to_f32(w_m[d]);
            }
            acc = warp_reduce_sum_32(acc);
            if (lane == 0) {
                g_lat[(long long)t * R + r] = acc;
                sh_glat[r] = acc;
            }
        }
    }
    __syncthreads();

    // Step 3: Up-project forget & gain + fused tanh mix -> out[t, D]
    const bool fg_aligned16 = ((((unsigned long long)forget_w | (unsigned long long)gain_w) & 15ULL) == 0ULL);
    if (R == 64 && fg_aligned16) {
        // 8 lanes per d (each lane loads 8 BF16 = 16B -> 128B coalesced cache line per row)
        const int sub = lane & 7;
        const int d_start = wid * 4 + (lane >> 3);
        const f32x4 gl0 = reinterpret_cast<const f32x4*>(sh_glat)[sub << 1];
        const f32x4 gl1 = reinterpret_cast<const f32x4*>(sh_glat)[(sub << 1) | 1];
        for (int d = d_start; d < D; d += 32) {
            const u32x4 fwv = reinterpret_cast<const u32x4*>(forget_w + (long long)d * 64)[sub];
            const u32x4 gwv = reinterpret_cast<const u32x4*>(gain_w + (long long)d * 64)[sub];
            float f_raw = 0.0f;
            float g_raw = 0.0f;
            f_raw = fmaf(gl0.x, bf16_lo_to_f32(fwv.x), f_raw);
            f_raw = fmaf(gl0.y, bf16_hi_to_f32(fwv.x), f_raw);
            f_raw = fmaf(gl0.z, bf16_lo_to_f32(fwv.y), f_raw);
            f_raw = fmaf(gl0.w, bf16_hi_to_f32(fwv.y), f_raw);
            f_raw = fmaf(gl1.x, bf16_lo_to_f32(fwv.z), f_raw);
            f_raw = fmaf(gl1.y, bf16_hi_to_f32(fwv.z), f_raw);
            f_raw = fmaf(gl1.z, bf16_lo_to_f32(fwv.w), f_raw);
            f_raw = fmaf(gl1.w, bf16_hi_to_f32(fwv.w), f_raw);

            g_raw = fmaf(gl0.x, bf16_lo_to_f32(gwv.x), g_raw);
            g_raw = fmaf(gl0.y, bf16_hi_to_f32(gwv.x), g_raw);
            g_raw = fmaf(gl0.z, bf16_lo_to_f32(gwv.y), g_raw);
            g_raw = fmaf(gl0.w, bf16_hi_to_f32(gwv.y), g_raw);
            g_raw = fmaf(gl1.x, bf16_lo_to_f32(gwv.z), g_raw);
            g_raw = fmaf(gl1.y, bf16_hi_to_f32(gwv.z), g_raw);
            g_raw = fmaf(gl1.z, bf16_lo_to_f32(gwv.w), g_raw);
            g_raw = fmaf(gl1.w, bf16_hi_to_f32(gwv.w), g_raw);

            f_raw += __shfl_xor(f_raw, 4, 32);
            f_raw += __shfl_xor(f_raw, 2, 32);
            f_raw += __shfl_xor(f_raw, 1, 32);
            g_raw += __shfl_xor(g_raw, 4, 32);
            g_raw += __shfl_xor(g_raw, 2, 32);
            g_raw += __shfl_xor(g_raw, 1, 32);

            if (sub == 0) {
                float fg = fast_tanh_f32(f_raw);
                float gg = fast_tanh_f32(g_raw);
                row_out[d] = (1.0f - fg) * sh_h[d] + gg * sh_m[d];
            }
        }
    } else if (R == 16 && fg_aligned16) {
        // 2 lanes per d (each lane loads 8 BF16 = 16B -> 32B coalesced per row)
        const int sub = lane & 1;
        const int d_start = wid * 16 + (lane >> 1);
        const f32x4 gl0 = reinterpret_cast<const f32x4*>(sh_glat)[sub << 1];
        const f32x4 gl1 = reinterpret_cast<const f32x4*>(sh_glat)[(sub << 1) | 1];
        for (int d = d_start; d < D; d += 128) {
            const u32x4 fwv = reinterpret_cast<const u32x4*>(forget_w + (long long)d * 16)[sub];
            const u32x4 gwv = reinterpret_cast<const u32x4*>(gain_w + (long long)d * 16)[sub];
            float f_raw = 0.0f;
            float g_raw = 0.0f;
            f_raw = fmaf(gl0.x, bf16_lo_to_f32(fwv.x), f_raw);
            f_raw = fmaf(gl0.y, bf16_hi_to_f32(fwv.x), f_raw);
            f_raw = fmaf(gl0.z, bf16_lo_to_f32(fwv.y), f_raw);
            f_raw = fmaf(gl0.w, bf16_hi_to_f32(fwv.y), f_raw);
            f_raw = fmaf(gl1.x, bf16_lo_to_f32(fwv.z), f_raw);
            f_raw = fmaf(gl1.y, bf16_hi_to_f32(fwv.z), f_raw);
            f_raw = fmaf(gl1.z, bf16_lo_to_f32(fwv.w), f_raw);
            f_raw = fmaf(gl1.w, bf16_hi_to_f32(fwv.w), f_raw);

            g_raw = fmaf(gl0.x, bf16_lo_to_f32(gwv.x), g_raw);
            g_raw = fmaf(gl0.y, bf16_hi_to_f32(gwv.x), g_raw);
            g_raw = fmaf(gl0.z, bf16_lo_to_f32(gwv.y), g_raw);
            g_raw = fmaf(gl0.w, bf16_hi_to_f32(gwv.y), g_raw);
            g_raw = fmaf(gl1.x, bf16_lo_to_f32(gwv.z), g_raw);
            g_raw = fmaf(gl1.y, bf16_hi_to_f32(gwv.z), g_raw);
            g_raw = fmaf(gl1.z, bf16_lo_to_f32(gwv.w), g_raw);
            g_raw = fmaf(gl1.w, bf16_hi_to_f32(gwv.w), g_raw);

            f_raw += __shfl_xor(f_raw, 1, 32);
            g_raw += __shfl_xor(g_raw, 1, 32);

            if (sub == 0) {
                float fg = fast_tanh_f32(f_raw);
                float gg = fast_tanh_f32(g_raw);
                row_out[d] = (1.0f - fg) * sh_h[d] + gg * sh_m[d];
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += 256) {
            const unsigned short* fw = forget_w + (long long)d * R;
            const unsigned short* gw = gain_w + (long long)d * R;
            float f_raw = 0.0f;
            float g_raw = 0.0f;
            for (int r = 0; r < R; ++r) {
                float gl = sh_glat[r];
                f_raw = fmaf(gl, bf16_to_f32(fw[r]), f_raw);
                g_raw = fmaf(gl, bf16_to_f32(gw[r]), g_raw);
            }
            float fg = fast_tanh_f32(f_raw);
            float gg = fast_tanh_f32(g_raw);
            row_out[d] = (1.0f - fg) * sh_h[d] + gg * sh_m[d];
        }
    }
}
