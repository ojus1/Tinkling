// Inkling-2-Mini Attention Auxiliary Kernels for AMD RX 7900 XTX (gfx1100, Wave32)
// Self-contained hipRTC source (zero external C++ headers).
//
// Kernels:
//   1. Weighted RMSNorm (BF16 & FP32 weights) & Unweighted V-RMSNorm (fwd + bwd)
//   2. L2Clip / ScaledL2Clip / LogScaledL2Clip + standalone LogScale (fwd + bwd)
//   3. Static 4-tap causal sconv with residual + 1/sqrt(K+1) (fwd + bwd + decode state)
//   4. Dynamic 4-tap causal sconv (static_w + weight_proj) with residual + 1/sqrt(2K+1) (fwd + bwd + decode state)
//   5. GatedOutputProjection: attn_out * sigmoid(gate_pre) (fwd + bwd)

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    u32 bits = ((u32)x) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 bits = __float_as_uint(f);
    // Preserve NaN as quiet NaN
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    // Round to nearest even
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

__device__ __forceinline__ float load_weight(const u16* w_bf16, const float* w_f32, u32 idx) {
    if (w_bf16 != nullptr) return bf16_to_f32(w_bf16[idx]);
    if (w_f32 != nullptr) return w_f32[idx];
    return 1.0f;
}

// ============================================================================
// 1A. Weighted RMSNorm (Inkling2LoopRMSNorm): 1 block (256 threads = 8 warps) per row
// ============================================================================

extern "C" __global__ void rmsnorm_fwd_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    u16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    u32 N,
    u32 D,
    float eps
) {
    u32 row = blockIdx.x;
    if (row >= N) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;

    const u16* x_row = x + (u64)row * D;
    u16* y_row = y + (u64)row * D;

    float sum_sq = 0.0f;
    for (u32 d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    if (lane == 0u) smem[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0u) {
        u32 num_warps = blockDim.x >> 5;
        float v = (lane < num_warps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv_rms = smem[0];
    if (tid == 0u && inv_rms_out != nullptr) {
        inv_rms_out[row] = inv_rms;
    }

    for (u32 d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]);
        float wf = load_weight(w_bf16, w_f32, d);
        y_row[d] = f32_to_bf16(v * inv_rms * wf);
    }
}

extern "C" __global__ void rmsnorm_bwd_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    const float* __restrict__ inv_rms_in,
    u16* __restrict__ dx,
    float* __restrict__ dw_out,
    u32 N,
    u32 D,
    float eps
) {
    u32 row = blockIdx.x;
    if (row >= N) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;
    u32 num_warps = blockDim.x >> 5;

    const u16* dy_row = dy + (u64)row * D;
    const u16* x_row = x + (u64)row * D;
    u16* dx_row = dx + (u64)row * D;

    __shared__ float smem[8];
    float inv_rms;
    if (inv_rms_in != nullptr) {
        inv_rms = inv_rms_in[row];
    } else {
        float sum_sq = 0.0f;
        for (u32 d = tid; d < D; d += blockDim.x) {
            float v = bf16_to_f32(x_row[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0u) smem[warp_id] = sum_sq;
        __syncthreads();
        if (warp_id == 0u) {
            float v = (lane < num_warps) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();
        inv_rms = smem[0];
    }

    float dot = 0.0f;
    for (u32 d = tid; d < D; d += blockDim.x) {
        float xv = bf16_to_f32(x_row[d]);
        float dyv = bf16_to_f32(dy_row[d]);
        float wf = load_weight(w_bf16, w_f32, d);
        float x_hat = xv * inv_rms;
        dot = fmaf(dyv * wf, x_hat, dot);
        if (dw_out != nullptr) {
            atomicAdd(&dw_out[d], dyv * x_hat);
        }
    }

    dot = warp_reduce_sum(dot);
    if (lane == 0u) smem[warp_id] = dot;
    __syncthreads();
    if (warp_id == 0u) {
        float v = (lane < num_warps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) smem[0] = v / (float)D;
    }
    __syncthreads();

    float mean_dot = smem[0];
    for (u32 d = tid; d < D; d += blockDim.x) {
        float xv = bf16_to_f32(x_row[d]);
        float dyv = bf16_to_f32(dy_row[d]);
        float wf = load_weight(w_bf16, w_f32, d);
        float x_hat = xv * inv_rms;
        float g = dyv * wf;
        dx_row[d] = f32_to_bf16(inv_rms * (g - x_hat * mean_dot));
    }
}

// ============================================================================
// 1B. Unweighted V-RMSNorm (Inkling2LoopUnweightedRMSNorm): 1 Wave32 warp per row
// ============================================================================

extern "C" __global__ void v_rmsnorm_fwd_bf16(
    const u16* __restrict__ x,
    u16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    u32 N,
    u32 D,
    float eps
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= N) return;

    const u16* x_row = x + (u64)row * D;
    u16* y_row = y + (u64)row * D;

    float sum_sq = 0.0f;
    for (u32 d = lane; d < D; d += 32u) {
        float v = bf16_to_f32(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / (float)D + eps);

    if (lane == 0u && inv_rms_out != nullptr) {
        inv_rms_out[row] = inv_rms;
    }

    for (u32 d = lane; d < D; d += 32u) {
        float v = bf16_to_f32(x_row[d]);
        y_row[d] = f32_to_bf16(v * inv_rms);
    }
}

extern "C" __global__ void v_rmsnorm_bwd_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    const float* __restrict__ inv_rms_in,
    u16* __restrict__ dx,
    u32 N,
    u32 D,
    float eps
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 row = blockIdx.x * warps_per_block + warp_in_block;
    if (row >= N) return;

    const u16* dy_row = dy + (u64)row * D;
    const u16* x_row = x + (u64)row * D;
    u16* dx_row = dx + (u64)row * D;

    float inv_rms;
    if (inv_rms_in != nullptr) {
        inv_rms = inv_rms_in[row];
    } else {
        float sum_sq = 0.0f;
        for (u32 d = lane; d < D; d += 32u) {
            float v = bf16_to_f32(x_row[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        inv_rms = rsqrtf(sum_sq / (float)D + eps);
    }

    float dot = 0.0f;
    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_row[d]);
        float dyv = bf16_to_f32(dy_row[d]);
        dot = fmaf(dyv, xv * inv_rms, dot);
    }
    dot = warp_reduce_sum(dot) / (float)D;

    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_row[d]);
        float dyv = bf16_to_f32(dy_row[d]);
        float x_hat = xv * inv_rms;
        dx_row[d] = f32_to_bf16(inv_rms * (dyv - x_hat * dot));
    }
}

// ============================================================================
// 2. Inkling2LoopL2Clip / ScaledL2Clip / LogScaledL2Clip + LogScale (fwd + bwd)
//    x: [T, H, D] BF16, scale: optional [H, D] BF16 or FP32
//    tau(pos) = 1.0 + log_alpha * log(max((pos + 1) / log_n_floor, 1.0))
//    1 Wave32 warp per (t, h) vector
// ============================================================================

__device__ __forceinline__ float compute_log_scale_tau(
    u32 t,
    const u32* pos_ids,
    u32 pos_offset,
    u32 use_log_scale,
    float log_alpha,
    float log_n_floor
) {
    if (!use_log_scale) return 1.0f;
    u32 pos = (pos_ids != nullptr) ? pos_ids[t] : (t + pos_offset);
    float ratio = ((float)(pos + 1u)) / log_n_floor;
    if (ratio <= 1.0f) return 1.0f;
    return 1.0f + log_alpha * logf(ratio);
}

extern "C" __global__ void l2_clip_fwd_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ scale_bf16,
    const float* __restrict__ scale_f32,
    const u32* __restrict__ pos_ids,
    u16* __restrict__ y,
    u32 T,
    u32 H,
    u32 D,
    float threshold,
    u32 use_log_scale,
    float log_alpha,
    float log_n_floor,
    u32 pos_offset
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 vec_idx = blockIdx.x * warps_per_block + warp_in_block;
    u32 total_vecs = T * H;
    if (vec_idx >= total_vecs) return;

    u32 t = vec_idx / H;
    u32 h = vec_idx - t * H;

    const u16* x_vec = x + (u64)vec_idx * D;
    u16* y_vec = y + (u64)vec_idx * D;
    u32 scale_base = h * D;

    float sum_sq = 0.0f;
    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_vec[d]);
        float sv = load_weight(scale_bf16, scale_f32, scale_base + d);
        float u = xv * sv;
        sum_sq = fmaf(u, u, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);

    float norm = sqrtf(sum_sq);
    float factor = threshold / (norm + 1e-6f);
    if (factor > 1.0f) factor = 1.0f;

    float tau = compute_log_scale_tau(t, pos_ids, pos_offset, use_log_scale, log_alpha, log_n_floor);
    float combined = factor * tau;

    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_vec[d]);
        float sv = load_weight(scale_bf16, scale_f32, scale_base + d);
        y_vec[d] = f32_to_bf16((xv * sv) * combined);
    }
}

extern "C" __global__ void l2_clip_bwd_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    const u16* __restrict__ scale_bf16,
    const float* __restrict__ scale_f32,
    const u32* __restrict__ pos_ids,
    u16* __restrict__ dx,
    float* __restrict__ d_scale_out,
    u32 T,
    u32 H,
    u32 D,
    float threshold,
    u32 use_log_scale,
    float log_alpha,
    float log_n_floor,
    u32 pos_offset
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 vec_idx = blockIdx.x * warps_per_block + warp_in_block;
    u32 total_vecs = T * H;
    if (vec_idx >= total_vecs) return;

    u32 t = vec_idx / H;
    u32 h = vec_idx - t * H;

    const u16* dy_vec = dy + (u64)vec_idx * D;
    const u16* x_vec = x + (u64)vec_idx * D;
    u16* dx_vec = dx + (u64)vec_idx * D;
    u32 scale_base = h * D;

    float tau = compute_log_scale_tau(t, pos_ids, pos_offset, use_log_scale, log_alpha, log_n_floor);

    float sum_sq = 0.0f;
    float dot_dy_u = 0.0f;
    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_vec[d]);
        float sv = load_weight(scale_bf16, scale_f32, scale_base + d);
        float u = xv * sv;
        float dy_eff = bf16_to_f32(dy_vec[d]) * tau;
        sum_sq = fmaf(u, u, sum_sq);
        dot_dy_u = fmaf(dy_eff, u, dot_dy_u);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    dot_dy_u = warp_reduce_sum(dot_dy_u);

    float norm = sqrtf(sum_sq);
    float raw_factor = threshold / (norm + 1e-6f);
    bool clipped = (raw_factor < 1.0f);
    float coeff = clipped ? (dot_dy_u / (norm * (norm + 1e-6f))) : 0.0f;

    for (u32 d = lane; d < D; d += 32u) {
        float xv = bf16_to_f32(x_vec[d]);
        float sv = load_weight(scale_bf16, scale_f32, scale_base + d);
        float u = xv * sv;
        float dy_eff = bf16_to_f32(dy_vec[d]) * tau;
        float du = clipped ? (raw_factor * (dy_eff - coeff * u)) : dy_eff;
        dx_vec[d] = f32_to_bf16(du * sv);
        if (d_scale_out != nullptr) {
            atomicAdd(&d_scale_out[scale_base + d], du * xv);
        }
    }
}

extern "C" __global__ void log_scale_bf16(
    const u16* __restrict__ x,
    const u32* __restrict__ pos_ids,
    u16* __restrict__ y,
    u32 T,
    u32 inner_dim,
    float log_alpha,
    float log_n_floor,
    u32 pos_offset
) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 total = (u64)T * inner_dim;
    if (idx >= total) return;

    u32 t = (u32)(idx / inner_dim);
    float tau = compute_log_scale_tau(t, pos_ids, pos_offset, 1u, log_alpha, log_n_floor);
    y[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * tau);
}

// ============================================================================
// 3. Static Causal Short Convolution (Inkling2LoopShortConvolution)
//    x: [T, C] BF16
//    w: [C, K] BF16 or FP32 (PyTorch Conv1d layout: w[c, K-1] is lag 0, w[c, 0] is lag K-1)
//    state_in / state_out: optional [K-1, C] FP32 (state[0] = t-(K-1), ..., state[K-2] = t-1)
//    y[t, c] = (x[t, c] + sum_{lag=0}^{K-1} w[c, K-1-lag] * x[t-lag, c]) / sqrt(K + 1)
// ============================================================================

extern "C" __global__ void sconv_static_fwd_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    const float* __restrict__ state_in,
    u16* __restrict__ y,
    float* __restrict__ state_out,
    u32 T,
    u32 C,
    u32 K
) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    u32 t = blockIdx.y;
    if (c >= C || t >= T) return;

    float inv_s = rsqrtf((float)(K + 1u));
    float x_cur = bf16_to_f32(x[(u64)t * C + c]);
    float acc = x_cur;

    u32 w_base = c * K;
    for (u32 lag = 0u; lag < K; ++lag) {
        float xv = 0.0f;
        if (t >= lag) {
            xv = bf16_to_f32(x[(u64)(t - lag) * C + c]);
        } else if (state_in != nullptr) {
            // state_in has length K - 1, indexed 0..(K-2) where K-2 is t=-1
            u32 s_idx = (K - 1u) + t - lag;
            xv = state_in[(u64)s_idx * C + c];
        }
        float wf = load_weight(w_bf16, w_f32, w_base + (K - 1u - lag));
        acc = fmaf(wf, xv, acc);
    }

    y[(u64)t * C + c] = f32_to_bf16(acc * inv_s);

    // Save last K-1 raw inputs to state_out on the final token t == T - 1
    if (state_out != nullptr && t == T - 1u && K > 1u) {
        for (u32 s = 0u; s < K - 1u; ++s) {
            // s = K-2 -> token T-1; s = 0 -> token T - (K-1)
            u32 back = (K - 2u) - s;
            float xv = 0.0f;
            if (T - 1u >= back) {
                xv = bf16_to_f32(x[(u64)(T - 1u - back) * C + c]);
            } else if (state_in != nullptr) {
                u32 old_s = (K - 1u) + (T - 1u) - back;
                xv = state_in[(u64)old_s * C + c];
            }
            state_out[(u64)s * C + c] = xv;
        }
    }
}

extern "C" __global__ void sconv_static_bwd_dx_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    u16* __restrict__ dx,
    u32 T,
    u32 C,
    u32 K
) {
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    u32 t = blockIdx.y;
    if (c >= C || t >= T) return;

    float inv_s = rsqrtf((float)(K + 1u));
    float acc = bf16_to_f32(dy[(u64)t * C + c]);

    u32 w_base = c * K;
    for (u32 lag = 0u; lag < K; ++lag) {
        if (t + lag < T) {
            float wf = load_weight(w_bf16, w_f32, w_base + (K - 1u - lag));
            float dy_f = bf16_to_f32(dy[(u64)(t + lag) * C + c]);
            acc = fmaf(wf, dy_f, acc);
        }
    }

    dx[(u64)t * C + c] = f32_to_bf16(acc * inv_s);
}

// 1 block (256 threads) per channel c; computes dw[c, k] in FP32
extern "C" __global__ void sconv_static_bwd_dw_f32(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    float* __restrict__ dw,
    u32 T,
    u32 C,
    u32 K
) {
    u32 c = blockIdx.x;
    if (c >= C) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;
    u32 num_warps = blockDim.x >> 5;
    float inv_s = rsqrtf((float)(K + 1u));

    __shared__ float smem[8];

    for (u32 k = 0u; k < K; ++k) {
        u32 lag = K - 1u - k;
        float acc = 0.0f;
        for (u32 t = lag + tid; t < T; t += blockDim.x) {
            float dyv = bf16_to_f32(dy[(u64)t * C + c]);
            float xv = bf16_to_f32(x[(u64)(t - lag) * C + c]);
            acc = fmaf(dyv, xv, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) smem[warp_id] = acc;
        __syncthreads();
        if (warp_id == 0u) {
            float v = (lane < num_warps) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0u) {
                dw[c * K + k] = v * inv_s;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Dynamic Causal Short Convolution (Inkling2LoopDynamicShortConvolution)
//    Used on global layers 5, 11, 17, 23 for K and V.
//    x: [T, H * D_h] BF16
//    static_w: [K, C] BF16 or FP32 (tap index l = backward distance lag l!)
//    dyn_w: [T, H, K] BF16 or FP32 (tap index l = backward distance lag l!)
//    y[t, c] = (x[t, c] + sum_{l=0}^{K-1} (static_w[l, c] + dyn_w[t, h, l]) * x[t-l, c]) / sqrt(2K + 1)
// ============================================================================

extern "C" __global__ void sconv_dynamic_fwd_bf16(
    const u16* __restrict__ x,
    const u16* __restrict__ static_w_bf16,
    const float* __restrict__ static_w_f32,
    const u16* __restrict__ dyn_w_bf16,
    const float* __restrict__ dyn_w_f32,
    const float* __restrict__ state_in,
    u16* __restrict__ y,
    float* __restrict__ state_out,
    u32 T,
    u32 H,
    u32 D_h,
    u32 K
) {
    u32 C = H * D_h;
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    u32 t = blockIdx.y;
    if (c >= C || t >= T) return;

    u32 h = c / D_h;
    float inv_s = rsqrtf((float)(2u * K + 1u));
    float x_cur = bf16_to_f32(x[(u64)t * C + c]);
    float acc = x_cur;

    u32 dyn_base = (t * H + h) * K;
    for (u32 l = 0u; l < K; ++l) {
        float xv = 0.0f;
        if (t >= l) {
            xv = bf16_to_f32(x[(u64)(t - l) * C + c]);
        } else if (state_in != nullptr) {
            u32 s_idx = (K - 1u) + t - l;
            xv = state_in[(u64)s_idx * C + c];
        }
        float sw = load_weight(static_w_bf16, static_w_f32, l * C + c);
        float dw = load_weight(dyn_w_bf16, dyn_w_f32, dyn_base + l);
        acc = fmaf(sw + dw, xv, acc);
    }

    y[(u64)t * C + c] = f32_to_bf16(acc * inv_s);

    if (state_out != nullptr && t == T - 1u && K > 1u) {
        for (u32 s = 0u; s < K - 1u; ++s) {
            u32 back = (K - 2u) - s;
            float xv = 0.0f;
            if (T - 1u >= back) {
                xv = bf16_to_f32(x[(u64)(T - 1u - back) * C + c]);
            } else if (state_in != nullptr) {
                u32 old_s = (K - 1u) + (T - 1u) - back;
                xv = state_in[(u64)old_s * C + c];
            }
            state_out[(u64)s * C + c] = xv;
        }
    }
}

extern "C" __global__ void sconv_dynamic_bwd_dx_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ static_w_bf16,
    const float* __restrict__ static_w_f32,
    const u16* __restrict__ dyn_w_bf16,
    const float* __restrict__ dyn_w_f32,
    u16* __restrict__ dx,
    u32 T,
    u32 H,
    u32 D_h,
    u32 K
) {
    u32 C = H * D_h;
    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    u32 t = blockIdx.y;
    if (c >= C || t >= T) return;

    u32 h = c / D_h;
    float inv_s = rsqrtf((float)(2u * K + 1u));
    float acc = bf16_to_f32(dy[(u64)t * C + c]);

    for (u32 l = 0u; l < K; ++l) {
        if (t + l < T) {
            float sw = load_weight(static_w_bf16, static_w_f32, l * C + c);
            float dw = load_weight(dyn_w_bf16, dyn_w_f32, ((t + l) * H + h) * K + l);
            float dy_f = bf16_to_f32(dy[(u64)(t + l) * C + c]);
            acc = fmaf(sw + dw, dy_f, acc);
        }
    }

    dx[(u64)t * C + c] = f32_to_bf16(acc * inv_s);
}

// 1 Wave32 warp per (t, h); computes d_dyn_w[t, h, l] = inv_s * sum_d dy[t, h, d] * x[t-l, h, d]
extern "C" __global__ void sconv_dynamic_bwd_ddyn(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    u16* __restrict__ d_dyn_bf16,
    float* __restrict__ d_dyn_f32,
    u32 T,
    u32 H,
    u32 D_h,
    u32 K
) {
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_in_block = tid >> 5;
    u32 warps_per_block = blockDim.x >> 5;
    u32 pair_idx = blockIdx.x * warps_per_block + warp_in_block;
    if (pair_idx >= T * H) return;

    u32 t = pair_idx / H;
    u32 h = pair_idx - t * H;
    u32 C = H * D_h;
    float inv_s = rsqrtf((float)(2u * K + 1u));

    const u16* dy_ptr = dy + (u64)t * C + h * D_h;
    u64 out_base = (u64)pair_idx * K;

    for (u32 l = 0u; l < K; ++l) {
        float acc = 0.0f;
        if (t >= l) {
            const u16* x_ptr = x + (u64)(t - l) * C + h * D_h;
            for (u32 d = lane; d < D_h; d += 32u) {
                acc = fmaf(bf16_to_f32(dy_ptr[d]), bf16_to_f32(x_ptr[d]), acc);
            }
            acc = warp_reduce_sum(acc) * inv_s;
        }
        if (lane == 0u) {
            if (d_dyn_bf16 != nullptr) d_dyn_bf16[out_base + l] = f32_to_bf16(acc);
            if (d_dyn_f32 != nullptr) d_dyn_f32[out_base + l] = acc;
        }
    }
}

// 1 block (256 threads) per channel c; computes d_static_w[l, c] in FP32
extern "C" __global__ void sconv_dynamic_bwd_dstatic_f32(
    const u16* __restrict__ dy,
    const u16* __restrict__ x,
    float* __restrict__ d_static_w,
    u32 T,
    u32 C,
    u32 K
) {
    u32 c = blockIdx.x;
    if (c >= C) return;

    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 warp_id = tid >> 5;
    u32 num_warps = blockDim.x >> 5;
    float inv_s = rsqrtf((float)(2u * K + 1u));

    __shared__ float smem[8];

    for (u32 l = 0u; l < K; ++l) {
        float acc = 0.0f;
        for (u32 t = l + tid; t < T; t += blockDim.x) {
            float dyv = bf16_to_f32(dy[(u64)t * C + c]);
            float xv = bf16_to_f32(x[(u64)(t - l) * C + c]);
            acc = fmaf(dyv, xv, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0u) smem[warp_id] = acc;
        __syncthreads();
        if (warp_id == 0u) {
            float v = (lane < num_warps) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0u) {
                d_static_w[(u64)l * C + c] = v * inv_s;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Inkling2LoopGatedOutputProjection: y = attn_out * sigmoid(gate_pre)
// ============================================================================

extern "C" __global__ void gated_output_fwd_bf16(
    const u16* __restrict__ attn_out,
    const u16* __restrict__ gate_pre,
    u16* __restrict__ y,
    u32 N
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float a = bf16_to_f32(attn_out[i]);
    float g = bf16_to_f32(gate_pre[i]);
    float s = 1.0f / (1.0f + expf(-g));
    y[i] = f32_to_bf16(a * s);
}

extern "C" __global__ void gated_output_bwd_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ attn_out,
    const u16* __restrict__ gate_pre,
    u16* __restrict__ d_attn_out,
    u16* __restrict__ d_gate_pre,
    u32 N
) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float dyv = bf16_to_f32(dy[i]);
    float a = bf16_to_f32(attn_out[i]);
    float g = bf16_to_f32(gate_pre[i]);
    float s = 1.0f / (1.0f + expf(-g));

    d_attn_out[i] = f32_to_bf16(dyv * s);
    d_gate_pre[i] = f32_to_bf16(dyv * a * s * (1.0f - s));
}
