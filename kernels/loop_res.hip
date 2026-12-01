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
