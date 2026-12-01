// Self-contained HIP kernels for Inkling-2-Mini Loop & Residual blocks:
//   1. Block Attention Residuals (Inkling2LoopBlockAttentionResidual, Q=1 or Q=3) fwd + bwd
//   2. Cross-Pass Message Attention Residual (Inkling2LoopMessageAttentionResidual, Q=4) fwd + bwd
//   3. Rank-64 Loop Message Gate (Inkling2LoopMessageGate) fwd + bwd
// Compiles cleanly via hipRTC with --offload-arch=gfx1100 -O3 and ZERO system HIP headers.

__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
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

    __shared__ float sh_warp[8];
    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_probs[4][16];

    // Step 1: Compute inv_rms[s] and scores[q][s] for each s in 0..S-1
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks)
            ? (block_states + ((long long)t * N_blocks + s) * D)
            : (partial_state + (long long)t * D);

        float sum_sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float x = x_ptr[d];
            sum_sq += x * x;
        }
        float total_sq = block_reduce_sum_256(sum_sq, sh_warp);
        float inv_rms = rsqrtf(total_sq * inv_D + eps);
        if (threadIdx.x == 0) {
            sh_inv_rms[s] = inv_rms;
        }
        __syncthreads();

        for (int q = 0; q < Q; ++q) {
            const float* q_ptr = queries + (long long)q * D;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                dot += q_ptr[d] * (x_ptr[d] * inv_rms);
            }
            float total_dot = block_reduce_sum_256(dot, sh_warp);
            if (threadIdx.x == 0) {
                sh_scores[q][s] = total_dot * scale;
            }
            __syncthreads();
        }
    }

    // Step 2: Softmax over S for each q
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
            for (int s = 0; s < S; ++s) {
                sh_probs[q][s] *= inv_e;
            }
        }
    }
    __syncthreads();

    // Step 3: Weighted sum out[t, q, d] = sum_s p[q, s] * (x[s, d] * inv_rms[s])
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < S; ++s) {
            const float* x_ptr = (s < N_blocks)
                ? (block_states + ((long long)t * N_blocks + s) * D)
                : (partial_state + (long long)t * D);
            float v = x_ptr[d] * sh_inv_rms[s];
            for (int q = 0; q < Q; ++q) {
                acc[q] += sh_probs[q][s] * v;
            }
        }
        for (int q = 0; q < Q; ++q) {
            out[((long long)t * Q + q) * D + d] = acc[q];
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

    __shared__ float sh_warp[8];
    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_probs[4][16];
    __shared__ float sh_dp[4][16];
    __shared__ float sh_dscore[4][16];

    // Step 1: Recompute inv_rms[s], scores[q][s], and dp[q][s] = dot(d_out[q], v[s])
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks)
            ? (block_states + ((long long)t * N_blocks + s) * D)
            : (partial_state + (long long)t * D);

        float sum_sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float x = x_ptr[d];
            sum_sq += x * x;
        }
        float total_sq = block_reduce_sum_256(sum_sq, sh_warp);
        float inv_rms = rsqrtf(total_sq * inv_D + eps);
        if (threadIdx.x == 0) {
            sh_inv_rms[s] = inv_rms;
        }
        __syncthreads();

        for (int q = 0; q < Q; ++q) {
            const float* q_ptr  = queries + (long long)q * D;
            const float* do_ptr = d_out + ((long long)t * Q + q) * D;
            float dot_qv = 0.0f;
            float dot_dv = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = x_ptr[d] * inv_rms;
                dot_qv += q_ptr[d] * v;
                dot_dv += do_ptr[d] * v;
            }
            float tot_qv = block_reduce_sum_256(dot_qv, sh_warp);
            float tot_dv = block_reduce_sum_256(dot_dv, sh_warp);
            if (threadIdx.x == 0) {
                sh_scores[q][s] = tot_qv * scale;
                sh_dp[q][s]     = tot_dv;
            }
            __syncthreads();
        }
    }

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

    // Step 3: For each s, compute d_v[s, d], RMSNorm backward -> d_x[s, d], and optional d_queries
    for (int s = 0; s < S; ++s) {
        const float* x_ptr = (s < N_blocks)
            ? (block_states + ((long long)t * N_blocks + s) * D)
            : (partial_state + (long long)t * D);
        const float inv_rms = sh_inv_rms[s];

        // First compute dot_dv_v = sum_d d_v[s, d] * v[s, d]
        float dot_dv_v = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = x_ptr[d] * inv_rms;
            float dv = 0.0f;
            for (int q = 0; q < Q; ++q) {
                float do_val = d_out[((long long)t * Q + q) * D + d];
                float q_val  = queries[(long long)q * D + d];
                dv += sh_probs[q][s] * do_val + sh_dscore[q][s] * q_val;
                if (d_queries != nullptr) {
                    atomicAdd(&d_queries[(long long)q * D + d], sh_dscore[q][s] * v);
                }
            }
            dot_dv_v += dv * v;
        }
        float tot_dot = block_reduce_sum_256(dot_dv_v, sh_warp);
        float c_norm = tot_dot * inv_D;

        float* dx_ptr = (s < N_blocks)
            ? (d_block_states + ((long long)t * N_blocks + s) * D)
            : (d_partial_state + (long long)t * D);

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = x_ptr[d] * inv_rms;
            float dv = 0.0f;
            for (int q = 0; q < Q; ++q) {
                float do_val = d_out[((long long)t * Q + q) * D + d];
                float q_val  = queries[(long long)q * D + d];
                dv += sh_probs[q][s] * do_val + sh_dscore[q][s] * q_val;
            }
            float dx = inv_rms * (dv - c_norm * v);
            if (s < N_blocks && accumulate_block_grad != 0) {
                dx_ptr[d] += dx;
            } else {
                dx_ptr[d] = dx;
            }
        }
        __syncthreads();
    }
}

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

struct __attribute__((aligned(16))) f32x4 {
    float x, y, z, w;
};

struct __attribute__((aligned(8))) u16x4 {
    unsigned short x, y, z, w;
};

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
