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
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(u16 x) {
    u32 bits = ((u32)x) << 16;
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
    // Preserve NaN as quiet NaN
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (u16)((bits >> 16) | 0x0040u);
    }
    // Round to nearest even
    u32 lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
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

__device__ __forceinline__ void load_weight_8(
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    u32 vec_idx,
    float wf[8]
) {
    if (w_bf16 != nullptr) {
        u32x4 wv = reinterpret_cast<const u32x4*>(w_bf16)[vec_idx];
        wf[0] = bf16_lo_to_f32(wv[0]); wf[1] = bf16_hi_to_f32(wv[0]);
        wf[2] = bf16_lo_to_f32(wv[1]); wf[3] = bf16_hi_to_f32(wv[1]);
        wf[4] = bf16_lo_to_f32(wv[2]); wf[5] = bf16_hi_to_f32(wv[2]);
        wf[6] = bf16_lo_to_f32(wv[3]); wf[7] = bf16_hi_to_f32(wv[3]);
    } else if (w_f32 != nullptr) {
        const f32x4* w4 = reinterpret_cast<const f32x4*>(w_f32);
        f32x4 w0 = w4[vec_idx * 2u];
        f32x4 w1 = w4[vec_idx * 2u + 1u];
        wf[0] = w0[0]; wf[1] = w0[1]; wf[2] = w0[2]; wf[3] = w0[3];
        wf[4] = w1[0]; wf[5] = w1[1]; wf[6] = w1[2]; wf[7] = w1[3];
    } else {
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) wf[j] = 1.0f;
    }
}

extern "C" __global__ __launch_bounds__(256) void rmsnorm_fwd_bf16(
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

    __shared__ float smem[8];

    if ((blockDim.x == 256u) && ((D & 7u) == 0u) && (D <= 4096u) &&
        ((((u64)x_row) & 15ULL) == 0ULL) && ((((u64)y_row) & 15ULL) == 0ULL) &&
        (w_bf16 == nullptr || (((u64)w_bf16) & 15ULL) == 0ULL) &&
        (w_f32 == nullptr || (((u64)w_f32) & 15ULL) == 0ULL)) {
        const u32 n_vec = D >> 3;
        const u32x4* x4 = reinterpret_cast<const u32x4*>(x_row);
        u32x4* y4 = reinterpret_cast<u32x4*>(y_row);

        u32x4 xv_reg[2];
        u32 count = 0u;
        float sum_sq = 0.0f;
        for (u32 v = tid; v < n_vec; v += 256u) {
            u32x4 xv = x4[v];
            xv_reg[count++] = xv;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float a = bf16_lo_to_f32(xv[j]);
                float b = bf16_hi_to_f32(xv[j]);
                sum_sq = fmaf(a, a, sum_sq);
                sum_sq = fmaf(b, b, sum_sq);
            }
        }

        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0u) smem[warp_id] = sum_sq;
        __syncthreads();

        if (warp_id == 0u) {
            float v = (lane < 8u) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
        }
        __syncthreads();

        float inv_rms = smem[0];
        if (tid == 0u && inv_rms_out != nullptr) {
            inv_rms_out[row] = inv_rms;
        }

        for (u32 it = 0u; it < count; ++it) {
            u32 v = tid + it * 256u;
            u32x4 xv = xv_reg[it];
            float wf[8];
            load_weight_8(w_bf16, w_f32, v, wf);
            u32x4 yv;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float a = bf16_lo_to_f32(xv[j]) * inv_rms * wf[2u * j];
                float b = bf16_hi_to_f32(xv[j]) * inv_rms * wf[2u * j + 1u];
                yv[j] = pack_bf16_2(a, b);
            }
            y4[v] = yv;
        }
        return;
    }

    float sum_sq = 0.0f;
    for (u32 d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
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

extern "C" __global__ __launch_bounds__(256) void rmsnorm_bwd_bf16(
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

    if ((blockDim.x == 256u) && ((D & 7u) == 0u) && (D <= 4096u) &&
        ((((u64)dy_row) & 15ULL) == 0ULL) && ((((u64)x_row) & 15ULL) == 0ULL) &&
        ((((u64)dx_row) & 15ULL) == 0ULL) &&
        (w_bf16 == nullptr || (((u64)w_bf16) & 15ULL) == 0ULL) &&
        (w_f32 == nullptr || (((u64)w_f32) & 15ULL) == 0ULL)) {
        const u32 n_vec = D >> 3;
        const u32x4* dy4 = reinterpret_cast<const u32x4*>(dy_row);
        const u32x4* x4 = reinterpret_cast<const u32x4*>(x_row);
        u32x4* dx4 = reinterpret_cast<u32x4*>(dx_row);

        u32x4 xv_reg[2];
        u32x4 dyv_reg[2];
        u32 count = 0u;
        float sum_sq = 0.0f;
        for (u32 v = tid; v < n_vec; v += 256u) {
            u32x4 xv = x4[v];
            u32x4 dyv = dy4[v];
            xv_reg[count] = xv;
            dyv_reg[count] = dyv;
            count++;
            if (inv_rms_in == nullptr) {
                #pragma unroll
                for (u32 j = 0u; j < 4u; ++j) {
                    float a = bf16_lo_to_f32(xv[j]);
                    float b = bf16_hi_to_f32(xv[j]);
                    sum_sq = fmaf(a, a, sum_sq);
                    sum_sq = fmaf(b, b, sum_sq);
                }
            }
        }

        float inv_rms;
        if (inv_rms_in != nullptr) {
            inv_rms = inv_rms_in[row];
        } else {
            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0u) smem[warp_id] = sum_sq;
            __syncthreads();
            if (warp_id == 0u) {
                float v = (lane < 8u) ? smem[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
            }
            __syncthreads();
            inv_rms = smem[0];
        }

        float dot = 0.0f;
        for (u32 it = 0u; it < count; ++it) {
            u32 v = tid + it * 256u;
            u32x4 xv = xv_reg[it];
            u32x4 dyv = dyv_reg[it];
            float wf[8];
            load_weight_8(w_bf16, w_f32, v, wf);
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float x0 = bf16_lo_to_f32(xv[j]) * inv_rms;
                float x1 = bf16_hi_to_f32(xv[j]) * inv_rms;
                float dy0 = bf16_lo_to_f32(dyv[j]);
                float dy1 = bf16_hi_to_f32(dyv[j]);
                dot = fmaf(dy0 * wf[2u * j], x0, dot);
                dot = fmaf(dy1 * wf[2u * j + 1u], x1, dot);
                if (dw_out != nullptr) {
                    atomicAdd(&dw_out[v * 8u + 2u * j], dy0 * x0);
                    atomicAdd(&dw_out[v * 8u + 2u * j + 1u], dy1 * x1);
                }
            }
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0u) smem[warp_id] = dot;
        __syncthreads();
        if (warp_id == 0u) {
            float v = (lane < 8u) ? smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0u) smem[0] = v / (float)D;
        }
        __syncthreads();

        float mean_dot = smem[0];
        for (u32 it = 0u; it < count; ++it) {
            u32 v = tid + it * 256u;
            u32x4 xv = xv_reg[it];
            u32x4 dyv = dyv_reg[it];
            float wf[8];
            load_weight_8(w_bf16, w_f32, v, wf);
            u32x4 dxv;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float x0 = bf16_lo_to_f32(xv[j]) * inv_rms;
                float x1 = bf16_hi_to_f32(xv[j]) * inv_rms;
                float g0 = bf16_lo_to_f32(dyv[j]) * wf[2u * j];
                float g1 = bf16_hi_to_f32(dyv[j]) * wf[2u * j + 1u];
                dxv[j] = pack_bf16_2(inv_rms * (g0 - x0 * mean_dot), inv_rms * (g1 - x1 * mean_dot));
            }
            dx4[v] = dxv;
        }
        return;
    }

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

extern "C" __global__ __launch_bounds__(256) void v_rmsnorm_fwd_bf16(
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

    if (((D & 3u) == 0u) && (D <= 256u) && ((((u64)x_row) & 7ULL) == 0ULL) && ((((u64)y_row) & 7ULL) == 0ULL)) {
        const u32 n_vec = D >> 2;
        const u32x2* x2 = reinterpret_cast<const u32x2*>(x_row);
        u32x2* y2 = reinterpret_cast<u32x2*>(y_row);

        u32x2 xv_reg[2];
        u32 count = 0u;
        float sum_sq = 0.0f;
        for (u32 v = lane; v < n_vec; v += 32u) {
            u32x2 xv = x2[v];
            xv_reg[count++] = xv;
            float x0 = bf16_lo_to_f32(xv[0]);
            float x1 = bf16_hi_to_f32(xv[0]);
            float x2f = bf16_lo_to_f32(xv[1]);
            float x3 = bf16_hi_to_f32(xv[1]);
            sum_sq = fmaf(x0, x0, sum_sq);
            sum_sq = fmaf(x1, x1, sum_sq);
            sum_sq = fmaf(x2f, x2f, sum_sq);
            sum_sq = fmaf(x3, x3, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / (float)D + eps);
        if (lane == 0u && inv_rms_out != nullptr) {
            inv_rms_out[row] = inv_rms;
        }
        for (u32 it = 0u; it < count; ++it) {
            u32 v = lane + it * 32u;
            u32x2 xv = xv_reg[it];
            u32x2 yv;
            yv[0] = pack_bf16_2(bf16_lo_to_f32(xv[0]) * inv_rms, bf16_hi_to_f32(xv[0]) * inv_rms);
            yv[1] = pack_bf16_2(bf16_lo_to_f32(xv[1]) * inv_rms, bf16_hi_to_f32(xv[1]) * inv_rms);
            y2[v] = yv;
        }
        return;
    }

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

extern "C" __global__ __launch_bounds__(256) void v_rmsnorm_bwd_bf16(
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

    if (((D & 3u) == 0u) && (D <= 256u) &&
        ((((u64)dy_row) & 7ULL) == 0ULL) && ((((u64)x_row) & 7ULL) == 0ULL) && ((((u64)dx_row) & 7ULL) == 0ULL)) {
        const u32 n_vec = D >> 2;
        const u32x2* dy2 = reinterpret_cast<const u32x2*>(dy_row);
        const u32x2* x2 = reinterpret_cast<const u32x2*>(x_row);
        u32x2* dx2 = reinterpret_cast<u32x2*>(dx_row);

        u32x2 xv_reg[2];
        u32x2 dyv_reg[2];
        u32 count = 0u;
        float sum_sq = 0.0f;
        for (u32 v = lane; v < n_vec; v += 32u) {
            u32x2 xv = x2[v];
            u32x2 dyv = dy2[v];
            xv_reg[count] = xv;
            dyv_reg[count] = dyv;
            count++;
            if (inv_rms_in == nullptr) {
                float x0 = bf16_lo_to_f32(xv[0]);
                float x1 = bf16_hi_to_f32(xv[0]);
                float x2f = bf16_lo_to_f32(xv[1]);
                float x3 = bf16_hi_to_f32(xv[1]);
                sum_sq = fmaf(x0, x0, sum_sq);
                sum_sq = fmaf(x1, x1, sum_sq);
                sum_sq = fmaf(x2f, x2f, sum_sq);
                sum_sq = fmaf(x3, x3, sum_sq);
            }
        }

        float inv_rms;
        if (inv_rms_in != nullptr) {
            inv_rms = inv_rms_in[row];
        } else {
            sum_sq = warp_reduce_sum(sum_sq);
            inv_rms = rsqrtf(sum_sq / (float)D + eps);
        }

        float dot = 0.0f;
        for (u32 it = 0u; it < count; ++it) {
            u32x2 xv = xv_reg[it];
            u32x2 dyv = dyv_reg[it];
            dot = fmaf(bf16_lo_to_f32(dyv[0]), bf16_lo_to_f32(xv[0]) * inv_rms, dot);
            dot = fmaf(bf16_hi_to_f32(dyv[0]), bf16_hi_to_f32(xv[0]) * inv_rms, dot);
            dot = fmaf(bf16_lo_to_f32(dyv[1]), bf16_lo_to_f32(xv[1]) * inv_rms, dot);
            dot = fmaf(bf16_hi_to_f32(dyv[1]), bf16_hi_to_f32(xv[1]) * inv_rms, dot);
        }
        dot = warp_reduce_sum(dot) / (float)D;

        for (u32 it = 0u; it < count; ++it) {
            u32 v = lane + it * 32u;
            u32x2 xv = xv_reg[it];
            u32x2 dyv = dyv_reg[it];
            float x0 = bf16_lo_to_f32(xv[0]) * inv_rms;
            float x1 = bf16_hi_to_f32(xv[0]) * inv_rms;
            float x2f = bf16_lo_to_f32(xv[1]) * inv_rms;
            float x3 = bf16_hi_to_f32(xv[1]) * inv_rms;
            u32x2 dxv;
            dxv[0] = pack_bf16_2(
                inv_rms * (bf16_lo_to_f32(dyv[0]) - x0 * dot),
                inv_rms * (bf16_hi_to_f32(dyv[0]) - x1 * dot)
            );
            dxv[1] = pack_bf16_2(
                inv_rms * (bf16_lo_to_f32(dyv[1]) - x2f * dot),
                inv_rms * (bf16_hi_to_f32(dyv[1]) - x3 * dot)
            );
            dx2[v] = dxv;
        }
        return;
    }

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

__device__ __forceinline__ void load_weight_4(
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    u32 vec4_idx,
    float wf[4]
) {
    if (w_bf16 != nullptr) {
        u32x2 wv = reinterpret_cast<const u32x2*>(w_bf16)[vec4_idx];
        wf[0] = bf16_lo_to_f32(wv[0]); wf[1] = bf16_hi_to_f32(wv[0]);
        wf[2] = bf16_lo_to_f32(wv[1]); wf[3] = bf16_hi_to_f32(wv[1]);
    } else if (w_f32 != nullptr) {
        f32x4 wv = reinterpret_cast<const f32x4*>(w_f32)[vec4_idx];
        wf[0] = wv[0]; wf[1] = wv[1]; wf[2] = wv[2]; wf[3] = wv[3];
    } else {
        wf[0] = 1.0f; wf[1] = 1.0f; wf[2] = 1.0f; wf[3] = 1.0f;
    }
}

extern "C" __global__ __launch_bounds__(256) void l2_clip_fwd_bf16(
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

    if (((D & 3u) == 0u) && (D <= 256u) &&
        ((((u64)x_vec) & 7ULL) == 0ULL) && ((((u64)y_vec) & 7ULL) == 0ULL) &&
        (scale_bf16 == nullptr || (((u64)(scale_bf16 + scale_base)) & 7ULL) == 0ULL) &&
        (scale_f32 == nullptr || (((u64)(scale_f32 + scale_base)) & 15ULL) == 0ULL)) {
        const u32 n_vec = D >> 2;
        const u32x2* x2 = reinterpret_cast<const u32x2*>(x_vec);
        u32x2* y2 = reinterpret_cast<u32x2*>(y_vec);
        const u16* sb = (scale_bf16 != nullptr) ? (scale_bf16 + scale_base) : nullptr;
        const float* sf = (scale_f32 != nullptr) ? (scale_f32 + scale_base) : nullptr;

        float u_reg[8];
        u32 count = 0u;
        float sum_sq = 0.0f;
        for (u32 v = lane; v < n_vec; v += 32u) {
            u32x2 xv = x2[v];
            float sv[4];
            load_weight_4(sb, sf, v, sv);
            float u0 = bf16_lo_to_f32(xv[0]) * sv[0];
            float u1 = bf16_hi_to_f32(xv[0]) * sv[1];
            float u2 = bf16_lo_to_f32(xv[1]) * sv[2];
            float u3 = bf16_hi_to_f32(xv[1]) * sv[3];
            u_reg[count * 4u + 0u] = u0;
            u_reg[count * 4u + 1u] = u1;
            u_reg[count * 4u + 2u] = u2;
            u_reg[count * 4u + 3u] = u3;
            count++;
            sum_sq = fmaf(u0, u0, sum_sq);
            sum_sq = fmaf(u1, u1, sum_sq);
            sum_sq = fmaf(u2, u2, sum_sq);
            sum_sq = fmaf(u3, u3, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);

        float norm = sqrtf(sum_sq);
        float factor = threshold / (norm + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;

        float tau = compute_log_scale_tau(t, pos_ids, pos_offset, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;

        for (u32 it = 0u; it < count; ++it) {
            u32 v = lane + it * 32u;
            u32x2 yv;
            yv[0] = pack_bf16_2(u_reg[it * 4u + 0u] * combined, u_reg[it * 4u + 1u] * combined);
            yv[1] = pack_bf16_2(u_reg[it * 4u + 2u] * combined, u_reg[it * 4u + 3u] * combined);
            y2[v] = yv;
        }
        return;
    }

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

extern "C" __global__ __launch_bounds__(256) void l2_clip_bwd_bf16(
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

    if (((D & 3u) == 0u) && (D <= 256u) &&
        ((((u64)dy_vec) & 7ULL) == 0ULL) && ((((u64)x_vec) & 7ULL) == 0ULL) &&
        ((((u64)dx_vec) & 7ULL) == 0ULL) &&
        (scale_bf16 == nullptr || (((u64)(scale_bf16 + scale_base)) & 7ULL) == 0ULL) &&
        (scale_f32 == nullptr || (((u64)(scale_f32 + scale_base)) & 15ULL) == 0ULL)) {
        const u32 n_vec = D >> 2;
        const u32x2* dy2 = reinterpret_cast<const u32x2*>(dy_vec);
        const u32x2* x2 = reinterpret_cast<const u32x2*>(x_vec);
        u32x2* dx2 = reinterpret_cast<u32x2*>(dx_vec);
        const u16* sb = (scale_bf16 != nullptr) ? (scale_bf16 + scale_base) : nullptr;
        const float* sf = (scale_f32 != nullptr) ? (scale_f32 + scale_base) : nullptr;

        u32x2 xv_reg[2];
        u32x2 dyv_reg[2];
        float sv_reg[8];
        u32 count = 0u;
        float sum_sq = 0.0f;
        float dot_dy_u = 0.0f;

        for (u32 v = lane; v < n_vec; v += 32u) {
            u32x2 xv = x2[v];
            u32x2 dyv = dy2[v];
            float sv[4];
            load_weight_4(sb, sf, v, sv);
            xv_reg[count] = xv;
            dyv_reg[count] = dyv;
            sv_reg[count * 4u + 0u] = sv[0];
            sv_reg[count * 4u + 1u] = sv[1];
            sv_reg[count * 4u + 2u] = sv[2];
            sv_reg[count * 4u + 3u] = sv[3];
            count++;

            float u0 = bf16_lo_to_f32(xv[0]) * sv[0];
            float u1 = bf16_hi_to_f32(xv[0]) * sv[1];
            float u2 = bf16_lo_to_f32(xv[1]) * sv[2];
            float u3 = bf16_hi_to_f32(xv[1]) * sv[3];
            sum_sq = fmaf(u0, u0, sum_sq);
            sum_sq = fmaf(u1, u1, sum_sq);
            sum_sq = fmaf(u2, u2, sum_sq);
            sum_sq = fmaf(u3, u3, sum_sq);

            dot_dy_u = fmaf(bf16_lo_to_f32(dyv[0]) * tau, u0, dot_dy_u);
            dot_dy_u = fmaf(bf16_hi_to_f32(dyv[0]) * tau, u1, dot_dy_u);
            dot_dy_u = fmaf(bf16_lo_to_f32(dyv[1]) * tau, u2, dot_dy_u);
            dot_dy_u = fmaf(bf16_hi_to_f32(dyv[1]) * tau, u3, dot_dy_u);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        dot_dy_u = warp_reduce_sum(dot_dy_u);

        float norm = sqrtf(sum_sq);
        float raw_factor = threshold / (norm + 1e-6f);
        bool clipped = (raw_factor < 1.0f);
        float coeff = clipped ? (dot_dy_u / (norm * (norm + 1e-6f))) : 0.0f;

        for (u32 it = 0u; it < count; ++it) {
            u32 v = lane + it * 32u;
            u32x2 xv = xv_reg[it];
            u32x2 dyv = dyv_reg[it];
            float xf[4] = {
                bf16_lo_to_f32(xv[0]), bf16_hi_to_f32(xv[0]),
                bf16_lo_to_f32(xv[1]), bf16_hi_to_f32(xv[1])
            };
            float dyf[4] = {
                bf16_lo_to_f32(dyv[0]) * tau, bf16_hi_to_f32(dyv[0]) * tau,
                bf16_lo_to_f32(dyv[1]) * tau, bf16_hi_to_f32(dyv[1]) * tau
            };
            float out_dx[4];
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float sv = sv_reg[it * 4u + j];
                float u = xf[j] * sv;
                float du = clipped ? (raw_factor * (dyf[j] - coeff * u)) : dyf[j];
                out_dx[j] = du * sv;
                if (d_scale_out != nullptr) {
                    atomicAdd(&d_scale_out[scale_base + v * 4u + j], du * xf[j]);
                }
            }
            u32x2 dxv;
            dxv[0] = pack_bf16_2(out_dx[0], out_dx[1]);
            dxv[1] = pack_bf16_2(out_dx[2], out_dx[3]);
            dx2[v] = dxv;
        }
        return;
    }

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

__device__ __forceinline__ void unpack_u32x4_bf16(u32x4 v, float out[8]) {
    out[0] = bf16_lo_to_f32(v[0]); out[1] = bf16_hi_to_f32(v[0]);
    out[2] = bf16_lo_to_f32(v[1]); out[3] = bf16_hi_to_f32(v[1]);
    out[4] = bf16_lo_to_f32(v[2]); out[5] = bf16_hi_to_f32(v[2]);
    out[6] = bf16_lo_to_f32(v[3]); out[7] = bf16_hi_to_f32(v[3]);
}

extern "C" __global__ __launch_bounds__(256) void sconv_static_fwd_bf16(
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
    u32 t = blockIdx.y;
    if (t >= T) return;

    if ((K == 4u) && (state_in == nullptr) && (state_out == nullptr) &&
        ((C & 7u) == 0u) && ((((u64)x) & 15ULL) == 0ULL) && ((((u64)y) & 15ULL) == 0ULL) &&
        (w_bf16 == nullptr || (((u64)w_bf16) & 7ULL) == 0ULL) &&
        (w_f32 == nullptr || (((u64)w_f32) & 15ULL) == 0ULL)) {
        const u32 n_vec = C >> 3;
        const u32 v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= n_vec) return;

        const u32x4* x4 = reinterpret_cast<const u32x4*>(x);
        u32x4* y4 = reinterpret_cast<u32x4*>(y);
        const u32x4 zero4 = {0u, 0u, 0u, 0u};

        u32x4 xv0 = x4[(u64)t * n_vec + v];
        u32x4 xv1 = (t >= 1u) ? x4[(u64)(t - 1u) * n_vec + v] : zero4;
        u32x4 xv2 = (t >= 2u) ? x4[(u64)(t - 2u) * n_vec + v] : zero4;
        u32x4 xv3 = (t >= 3u) ? x4[(u64)(t - 3u) * n_vec + v] : zero4;

        float f0[8], f1[8], f2[8], f3[8];
        unpack_u32x4_bf16(xv0, f0);
        unpack_u32x4_bf16(xv1, f1);
        unpack_u32x4_bf16(xv2, f2);
        unpack_u32x4_bf16(xv3, f3);

        const float inv_s = rsqrtf(5.0f);
        float out_f[8];
        const u32 c_base = v * 8u;
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            float wf[4];
            load_weight_4(w_bf16, w_f32, c_base + j, wf);
            float acc = fmaf(wf[3], f0[j], f0[j]);
            acc = fmaf(wf[2], f1[j], acc);
            acc = fmaf(wf[1], f2[j], acc);
            acc = fmaf(wf[0], f3[j], acc);
            out_f[j] = acc * inv_s;
        }
        u32x4 yv;
        yv[0] = pack_bf16_2(out_f[0], out_f[1]);
        yv[1] = pack_bf16_2(out_f[2], out_f[3]);
        yv[2] = pack_bf16_2(out_f[4], out_f[5]);
        yv[3] = pack_bf16_2(out_f[6], out_f[7]);
        y4[(u64)t * n_vec + v] = yv;
        return;
    }

    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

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

extern "C" __global__ __launch_bounds__(256) void sconv_static_bwd_dx_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ w_bf16,
    const float* __restrict__ w_f32,
    u16* __restrict__ dx,
    u32 T,
    u32 C,
    u32 K
) {
    u32 t = blockIdx.y;
    if (t >= T) return;

    if ((K == 4u) && ((C & 7u) == 0u) &&
        ((((u64)dy) & 15ULL) == 0ULL) && ((((u64)dx) & 15ULL) == 0ULL) &&
        (w_bf16 == nullptr || (((u64)w_bf16) & 7ULL) == 0ULL) &&
        (w_f32 == nullptr || (((u64)w_f32) & 15ULL) == 0ULL)) {
        const u32 n_vec = C >> 3;
        const u32 v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= n_vec) return;

        const u32x4* dy4 = reinterpret_cast<const u32x4*>(dy);
        u32x4* dx4 = reinterpret_cast<u32x4*>(dx);
        const u32x4 zero4 = {0u, 0u, 0u, 0u};

        u32x4 d0 = dy4[(u64)t * n_vec + v];
        u32x4 d1 = (t + 1u < T) ? dy4[(u64)(t + 1u) * n_vec + v] : zero4;
        u32x4 d2 = (t + 2u < T) ? dy4[(u64)(t + 2u) * n_vec + v] : zero4;
        u32x4 d3 = (t + 3u < T) ? dy4[(u64)(t + 3u) * n_vec + v] : zero4;

        float f0[8], f1[8], f2[8], f3[8];
        unpack_u32x4_bf16(d0, f0);
        unpack_u32x4_bf16(d1, f1);
        unpack_u32x4_bf16(d2, f2);
        unpack_u32x4_bf16(d3, f3);

        const float inv_s = rsqrtf(5.0f);
        float out_f[8];
        const u32 c_base = v * 8u;
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) {
            float wf[4];
            load_weight_4(w_bf16, w_f32, c_base + j, wf);
            float acc = fmaf(wf[3], f0[j], f0[j]);
            acc = fmaf(wf[2], f1[j], acc);
            acc = fmaf(wf[1], f2[j], acc);
            acc = fmaf(wf[0], f3[j], acc);
            out_f[j] = acc * inv_s;
        }
        u32x4 dxv;
        dxv[0] = pack_bf16_2(out_f[0], out_f[1]);
        dxv[1] = pack_bf16_2(out_f[2], out_f[3]);
        dxv[2] = pack_bf16_2(out_f[4], out_f[5]);
        dxv[3] = pack_bf16_2(out_f[6], out_f[7]);
        dx4[(u64)t * n_vec + v] = dxv;
        return;
    }

    u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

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

extern "C" __global__ __launch_bounds__(256) void gated_output_fwd_bf16(
    const u16* __restrict__ attn_out,
    const u16* __restrict__ gate_pre,
    u16* __restrict__ y,
    u32 N
) {
    if (((N & 7u) == 0u) && ((((u64)attn_out) & 15ULL) == 0ULL) &&
        ((((u64)gate_pre) & 15ULL) == 0ULL) && ((((u64)y) & 15ULL) == 0ULL)) {
        const u32 n_vec = N >> 3;
        const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_vec) return;
        u32x4 av = reinterpret_cast<const u32x4*>(attn_out)[idx];
        u32x4 gv = reinterpret_cast<const u32x4*>(gate_pre)[idx];
        u32x4 yv;
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            float a0 = bf16_lo_to_f32(av[j]);
            float g0 = bf16_lo_to_f32(gv[j]);
            float a1 = bf16_hi_to_f32(av[j]);
            float g1 = bf16_hi_to_f32(gv[j]);
            yv[j] = pack_bf16_2(a0 / (1.0f + expf(-g0)), a1 / (1.0f + expf(-g1)));
        }
        reinterpret_cast<u32x4*>(y)[idx] = yv;
        return;
    }

    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float a = bf16_to_f32(attn_out[i]);
    float g = bf16_to_f32(gate_pre[i]);
    float s = 1.0f / (1.0f + expf(-g));
    y[i] = f32_to_bf16(a * s);
}

extern "C" __global__ __launch_bounds__(256) void gated_output_bwd_bf16(
    const u16* __restrict__ dy,
    const u16* __restrict__ attn_out,
    const u16* __restrict__ gate_pre,
    u16* __restrict__ d_attn_out,
    u16* __restrict__ d_gate_pre,
    u32 N
) {
    if (((N & 7u) == 0u) && ((((u64)dy) & 15ULL) == 0ULL) &&
        ((((u64)attn_out) & 15ULL) == 0ULL) && ((((u64)gate_pre) & 15ULL) == 0ULL) &&
        ((((u64)d_attn_out) & 15ULL) == 0ULL) && ((((u64)d_gate_pre) & 15ULL) == 0ULL)) {
        const u32 n_vec = N >> 3;
        const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_vec) return;
        u32x4 dyv = reinterpret_cast<const u32x4*>(dy)[idx];
        u32x4 av = reinterpret_cast<const u32x4*>(attn_out)[idx];
        u32x4 gv = reinterpret_cast<const u32x4*>(gate_pre)[idx];
        u32x4 dav, dgv;
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) {
            float dy0 = bf16_lo_to_f32(dyv[j]);
            float a0 = bf16_lo_to_f32(av[j]);
            float s0 = 1.0f / (1.0f + expf(-bf16_lo_to_f32(gv[j])));
            float dy1 = bf16_hi_to_f32(dyv[j]);
            float a1 = bf16_hi_to_f32(av[j]);
            float s1 = 1.0f / (1.0f + expf(-bf16_hi_to_f32(gv[j])));
            dav[j] = pack_bf16_2(dy0 * s0, dy1 * s1);
            dgv[j] = pack_bf16_2(dy0 * a0 * s0 * (1.0f - s0), dy1 * a1 * s1 * (1.0f - s1));
        }
        reinterpret_cast<u32x4*>(d_attn_out)[idx] = dav;
        reinterpret_cast<u32x4*>(d_gate_pre)[idx] = dgv;
        return;
    }

    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float dyv = bf16_to_f32(dy[i]);
    float a = bf16_to_f32(attn_out[i]);
    float g = bf16_to_f32(gate_pre[i]);
    float s = 1.0f / (1.0f + expf(-g));

    d_attn_out[i] = f32_to_bf16(dyv * s);
    d_gate_pre[i] = f32_to_bf16(dyv * a * s * (1.0f - s));
}

// ============================================================================
// 6. Custom Wave32 BF16 T=1 Dense GEMV Kernels (gfx1100 RDNA3)
//    - gemv_attn_in_t1: Single-launch fused Q + Gate + Rel + Sink + K + V (+ K_dyn + V_dyn)
//    - gemv_gated_wo_t1: Fused GatedOutput (attn_out * sigmoid(gate_pre)) + Wo GEMV
//    - gemv_lm_head_t1: 4-rows/warp BF16 -> FP32 LM Head GEMV + fused softcap
// ============================================================================

__device__ __forceinline__ void load_x_to_lds(
    const u16* __restrict__ x,
    u16* __restrict__ s_x,
    u32 K
) {
    if (((K & 7u) == 0u) && ((((u64)x) & 15ULL) == 0ULL)) {
        const u32x4* x4_g = reinterpret_cast<const u32x4*>(x);
        u32x4* x4_s = reinterpret_cast<u32x4*>(s_x);
        const u32 n_vec = K >> 3;
        for (u32 v = threadIdx.x; v < n_vec; v += blockDim.x) {
            x4_s[v] = x4_g[v];
        }
    } else {
        for (u32 k = threadIdx.x; k < K; k += blockDim.x) {
            s_x[k] = x[k];
        }
    }
}

__device__ __forceinline__ float dot_bf16_1row_warp32(
    const u16* __restrict__ s_x,
    const u16* __restrict__ w0,
    u32 K,
    u32 lane
) {
    float acc0 = 0.0f;
    if (((K & 7u) == 0u) && ((((u64)w0) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4_0 = reinterpret_cast<const u32x4*>(w0);
        const u32 n_vec = K >> 3;
        u32 v = lane;
        for (; v + 32u < n_vec; v += 64u) {
            u32x4 wv_a = w4_0[v];
            u32x4 wv_b = w4_0[v + 32u];
            u32x4 xv_a = x4[v];
            acc0 = fmaf(bf16_lo_to_f32(xv_a[0]), bf16_lo_to_f32(wv_a[0]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_a[0]), bf16_hi_to_f32(wv_a[0]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_a[1]), bf16_lo_to_f32(wv_a[1]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_a[1]), bf16_hi_to_f32(wv_a[1]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_a[2]), bf16_lo_to_f32(wv_a[2]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_a[2]), bf16_hi_to_f32(wv_a[2]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_a[3]), bf16_lo_to_f32(wv_a[3]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_a[3]), bf16_hi_to_f32(wv_a[3]), acc0);

            u32x4 xv_b = x4[v + 32u];
            acc0 = fmaf(bf16_lo_to_f32(xv_b[0]), bf16_lo_to_f32(wv_b[0]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_b[0]), bf16_hi_to_f32(wv_b[0]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_b[1]), bf16_lo_to_f32(wv_b[1]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_b[1]), bf16_hi_to_f32(wv_b[1]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_b[2]), bf16_lo_to_f32(wv_b[2]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_b[2]), bf16_hi_to_f32(wv_b[2]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv_b[3]), bf16_lo_to_f32(wv_b[3]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv_b[3]), bf16_hi_to_f32(wv_b[3]), acc0);
        }
        if (v < n_vec) {
            u32x4 xv = x4[v];
            u32x4 wv0 = w4_0[v];
            acc0 = fmaf(bf16_lo_to_f32(xv[0]), bf16_lo_to_f32(wv0[0]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv[0]), bf16_hi_to_f32(wv0[0]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv[1]), bf16_lo_to_f32(wv0[1]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv[1]), bf16_hi_to_f32(wv0[1]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv[2]), bf16_lo_to_f32(wv0[2]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv[2]), bf16_hi_to_f32(wv0[2]), acc0);
            acc0 = fmaf(bf16_lo_to_f32(xv[3]), bf16_lo_to_f32(wv0[3]), acc0);
            acc0 = fmaf(bf16_hi_to_f32(xv[3]), bf16_hi_to_f32(wv0[3]), acc0);
        }
    } else {
        for (u32 k = lane; k < K; k += 32u) {
            acc0 = fmaf(bf16_to_f32(s_x[k]), bf16_to_f32(w0[k]), acc0);
        }
    }
    return warp_reduce_sum(acc0);
}

__device__ __forceinline__ void dot_bf16_2rows_warp32(
    const u16* __restrict__ s_x,
    const u16* __restrict__ w0,
    const u16* __restrict__ w1,
    u32 K,
    u32 lane,
    float& out0,
    float& out1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (((K & 7u) == 0u) && ((((u64)w0) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4_0 = reinterpret_cast<const u32x4*>(w0);
        const u32x4* w4_1 = reinterpret_cast<const u32x4*>(w1);
        const u32 n_vec = K >> 3;
        u32 v = lane;
        for (; v + 32u < n_vec; v += 64u) {
            u32x4 wv0_a = w4_0[v];
            u32x4 wv1_a = w4_1[v];
            u32x4 wv0_b = w4_0[v + 32u];
            u32x4 wv1_b = w4_1[v + 32u];

            u32x4 xv_a = x4[v];
            float x0 = bf16_lo_to_f32(xv_a[0]), x1 = bf16_hi_to_f32(xv_a[0]);
            float x2 = bf16_lo_to_f32(xv_a[1]), x3 = bf16_hi_to_f32(xv_a[1]);
            float x4f = bf16_lo_to_f32(xv_a[2]), x5 = bf16_hi_to_f32(xv_a[2]);
            float x6 = bf16_lo_to_f32(xv_a[3]), x7 = bf16_hi_to_f32(xv_a[3]);

            acc0 = fmaf(x0, bf16_lo_to_f32(wv0_a[0]), acc0);
            acc0 = fmaf(x1, bf16_hi_to_f32(wv0_a[0]), acc0);
            acc0 = fmaf(x2, bf16_lo_to_f32(wv0_a[1]), acc0);
            acc0 = fmaf(x3, bf16_hi_to_f32(wv0_a[1]), acc0);
            acc0 = fmaf(x4f, bf16_lo_to_f32(wv0_a[2]), acc0);
            acc0 = fmaf(x5, bf16_hi_to_f32(wv0_a[2]), acc0);
            acc0 = fmaf(x6, bf16_lo_to_f32(wv0_a[3]), acc0);
            acc0 = fmaf(x7, bf16_hi_to_f32(wv0_a[3]), acc0);

            acc1 = fmaf(x0, bf16_lo_to_f32(wv1_a[0]), acc1);
            acc1 = fmaf(x1, bf16_hi_to_f32(wv1_a[0]), acc1);
            acc1 = fmaf(x2, bf16_lo_to_f32(wv1_a[1]), acc1);
            acc1 = fmaf(x3, bf16_hi_to_f32(wv1_a[1]), acc1);
            acc1 = fmaf(x4f, bf16_lo_to_f32(wv1_a[2]), acc1);
            acc1 = fmaf(x5, bf16_hi_to_f32(wv1_a[2]), acc1);
            acc1 = fmaf(x6, bf16_lo_to_f32(wv1_a[3]), acc1);
            acc1 = fmaf(x7, bf16_hi_to_f32(wv1_a[3]), acc1);

            u32x4 xv_b = x4[v + 32u];
            x0 = bf16_lo_to_f32(xv_b[0]); x1 = bf16_hi_to_f32(xv_b[0]);
            x2 = bf16_lo_to_f32(xv_b[1]); x3 = bf16_hi_to_f32(xv_b[1]);
            x4f = bf16_lo_to_f32(xv_b[2]); x5 = bf16_hi_to_f32(xv_b[2]);
            x6 = bf16_lo_to_f32(xv_b[3]); x7 = bf16_hi_to_f32(xv_b[3]);

            acc0 = fmaf(x0, bf16_lo_to_f32(wv0_b[0]), acc0);
            acc0 = fmaf(x1, bf16_hi_to_f32(wv0_b[0]), acc0);
            acc0 = fmaf(x2, bf16_lo_to_f32(wv0_b[1]), acc0);
            acc0 = fmaf(x3, bf16_hi_to_f32(wv0_b[1]), acc0);
            acc0 = fmaf(x4f, bf16_lo_to_f32(wv0_b[2]), acc0);
            acc0 = fmaf(x5, bf16_hi_to_f32(wv0_b[2]), acc0);
            acc0 = fmaf(x6, bf16_lo_to_f32(wv0_b[3]), acc0);
            acc0 = fmaf(x7, bf16_hi_to_f32(wv0_b[3]), acc0);

            acc1 = fmaf(x0, bf16_lo_to_f32(wv1_b[0]), acc1);
            acc1 = fmaf(x1, bf16_hi_to_f32(wv1_b[0]), acc1);
            acc1 = fmaf(x2, bf16_lo_to_f32(wv1_b[1]), acc1);
            acc1 = fmaf(x3, bf16_hi_to_f32(wv1_b[1]), acc1);
            acc1 = fmaf(x4f, bf16_lo_to_f32(wv1_b[2]), acc1);
            acc1 = fmaf(x5, bf16_hi_to_f32(wv1_b[2]), acc1);
            acc1 = fmaf(x6, bf16_lo_to_f32(wv1_b[3]), acc1);
            acc1 = fmaf(x7, bf16_hi_to_f32(wv1_b[3]), acc1);
        }
        if (v < n_vec) {
            u32x4 xv = x4[v];
            u32x4 wv0 = w4_0[v];
            u32x4 wv1 = w4_1[v];
            float x0 = bf16_lo_to_f32(xv[0]), x1 = bf16_hi_to_f32(xv[0]);
            float x2 = bf16_lo_to_f32(xv[1]), x3 = bf16_hi_to_f32(xv[1]);
            float x4f = bf16_lo_to_f32(xv[2]), x5 = bf16_hi_to_f32(xv[2]);
            float x6 = bf16_lo_to_f32(xv[3]), x7 = bf16_hi_to_f32(xv[3]);

            acc0 = fmaf(x0, bf16_lo_to_f32(wv0[0]), acc0);
            acc0 = fmaf(x1, bf16_hi_to_f32(wv0[0]), acc0);
            acc0 = fmaf(x2, bf16_lo_to_f32(wv0[1]), acc0);
            acc0 = fmaf(x3, bf16_hi_to_f32(wv0[1]), acc0);
            acc0 = fmaf(x4f, bf16_lo_to_f32(wv0[2]), acc0);
            acc0 = fmaf(x5, bf16_hi_to_f32(wv0[2]), acc0);
            acc0 = fmaf(x6, bf16_lo_to_f32(wv0[3]), acc0);
            acc0 = fmaf(x7, bf16_hi_to_f32(wv0[3]), acc0);

            acc1 = fmaf(x0, bf16_lo_to_f32(wv1[0]), acc1);
            acc1 = fmaf(x1, bf16_hi_to_f32(wv1[0]), acc1);
            acc1 = fmaf(x2, bf16_lo_to_f32(wv1[1]), acc1);
            acc1 = fmaf(x3, bf16_hi_to_f32(wv1[1]), acc1);
            acc1 = fmaf(x4f, bf16_lo_to_f32(wv1[2]), acc1);
            acc1 = fmaf(x5, bf16_hi_to_f32(wv1[2]), acc1);
            acc1 = fmaf(x6, bf16_lo_to_f32(wv1[3]), acc1);
            acc1 = fmaf(x7, bf16_hi_to_f32(wv1[3]), acc1);
        }
    } else {
        for (u32 k = lane; k < K; k += 32u) {
            float xf = bf16_to_f32(s_x[k]);
            acc0 = fmaf(xf, bf16_to_f32(w0[k]), acc0);
            acc1 = fmaf(xf, bf16_to_f32(w1[k]), acc1);
        }
    }
    out0 = warp_reduce_sum(acc0);
    out1 = warp_reduce_sum(acc1);
}

__device__ __forceinline__ void dot_bf16_4rows_warp32(
    const u16* __restrict__ s_x,
    const u16* __restrict__ w0,
    const u16* __restrict__ w1,
    const u16* __restrict__ w2,
    const u16* __restrict__ w3,
    u32 K,
    u32 lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3
) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (((K & 7u) == 0u) && ((((u64)w0) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4_0 = reinterpret_cast<const u32x4*>(w0);
        const u32x4* w4_1 = reinterpret_cast<const u32x4*>(w1);
        const u32x4* w4_2 = reinterpret_cast<const u32x4*>(w2);
        const u32x4* w4_3 = reinterpret_cast<const u32x4*>(w3);
        const u32 n_vec = K >> 3;
        for (u32 v = lane; v < n_vec; v += 32u) {
            u32x4 xv = x4[v];
            u32x4 wv0 = w4_0[v];
            u32x4 wv1 = w4_1[v];
            u32x4 wv2 = w4_2[v];
            u32x4 wv3 = w4_3[v];

            float x0 = bf16_lo_to_f32(xv[0]), x1 = bf16_hi_to_f32(xv[0]);
            float x2 = bf16_lo_to_f32(xv[1]), x3 = bf16_hi_to_f32(xv[1]);
            float x4f = bf16_lo_to_f32(xv[2]), x5 = bf16_hi_to_f32(xv[2]);
            float x6 = bf16_lo_to_f32(xv[3]), x7 = bf16_hi_to_f32(xv[3]);

            acc0 = fmaf(x0, bf16_lo_to_f32(wv0[0]), acc0);
            acc0 = fmaf(x1, bf16_hi_to_f32(wv0[0]), acc0);
            acc0 = fmaf(x2, bf16_lo_to_f32(wv0[1]), acc0);
            acc0 = fmaf(x3, bf16_hi_to_f32(wv0[1]), acc0);
            acc0 = fmaf(x4f, bf16_lo_to_f32(wv0[2]), acc0);
            acc0 = fmaf(x5, bf16_hi_to_f32(wv0[2]), acc0);
            acc0 = fmaf(x6, bf16_lo_to_f32(wv0[3]), acc0);
            acc0 = fmaf(x7, bf16_hi_to_f32(wv0[3]), acc0);

            acc1 = fmaf(x0, bf16_lo_to_f32(wv1[0]), acc1);
            acc1 = fmaf(x1, bf16_hi_to_f32(wv1[0]), acc1);
            acc1 = fmaf(x2, bf16_lo_to_f32(wv1[1]), acc1);
            acc1 = fmaf(x3, bf16_hi_to_f32(wv1[1]), acc1);
            acc1 = fmaf(x4f, bf16_lo_to_f32(wv1[2]), acc1);
            acc1 = fmaf(x5, bf16_hi_to_f32(wv1[2]), acc1);
            acc1 = fmaf(x6, bf16_lo_to_f32(wv1[3]), acc1);
            acc1 = fmaf(x7, bf16_hi_to_f32(wv1[3]), acc1);

            acc2 = fmaf(x0, bf16_lo_to_f32(wv2[0]), acc2);
            acc2 = fmaf(x1, bf16_hi_to_f32(wv2[0]), acc2);
            acc2 = fmaf(x2, bf16_lo_to_f32(wv2[1]), acc2);
            acc2 = fmaf(x3, bf16_hi_to_f32(wv2[1]), acc2);
            acc2 = fmaf(x4f, bf16_lo_to_f32(wv2[2]), acc2);
            acc2 = fmaf(x5, bf16_hi_to_f32(wv2[2]), acc2);
            acc2 = fmaf(x6, bf16_lo_to_f32(wv2[3]), acc2);
            acc2 = fmaf(x7, bf16_hi_to_f32(wv2[3]), acc2);

            acc3 = fmaf(x0, bf16_lo_to_f32(wv3[0]), acc3);
            acc3 = fmaf(x1, bf16_hi_to_f32(wv3[0]), acc3);
            acc3 = fmaf(x2, bf16_lo_to_f32(wv3[1]), acc3);
            acc3 = fmaf(x3, bf16_hi_to_f32(wv3[1]), acc3);
            acc3 = fmaf(x4f, bf16_lo_to_f32(wv3[2]), acc3);
            acc3 = fmaf(x5, bf16_hi_to_f32(wv3[2]), acc3);
            acc3 = fmaf(x6, bf16_lo_to_f32(wv3[3]), acc3);
            acc3 = fmaf(x7, bf16_hi_to_f32(wv3[3]), acc3);
        }
    } else {
        for (u32 k = lane; k < K; k += 32u) {
            float xf = bf16_to_f32(s_x[k]);
            acc0 = fmaf(xf, bf16_to_f32(w0[k]), acc0);
            acc1 = fmaf(xf, bf16_to_f32(w1[k]), acc1);
            acc2 = fmaf(xf, bf16_to_f32(w2[k]), acc2);
            acc3 = fmaf(xf, bf16_to_f32(w3[k]), acc3);
        }
    }
    out0 = warp_reduce_sum(acc0);
    out1 = warp_reduce_sum(acc1);
    out2 = warp_reduce_sum(acc2);
    out3 = warp_reduce_sum(acc3);
}

// Single-launch fused Q + Gate + Rel + Sink(FP32) + K + V (+ optional K_dyn + V_dyn) GEMV for T=1
// Block: (256, 1, 1) = 8 Wave32 warps x 2 rows/warp = 16 rows/block (538 blocks/layer -> high CU occupancy). D <= 4096.
extern "C" __global__ __launch_bounds__(256) void gemv_attn_in_t1(
    const u16* __restrict__ x_q,
    const u16* __restrict__ x_k,
    const u16* __restrict__ x_v,
    const u16* __restrict__ wq,
    const u16* __restrict__ wgate,
    const u16* __restrict__ wr,
    const u16* __restrict__ wsink,
    const u16* __restrict__ wk,
    const u16* __restrict__ wv,
    const u16* __restrict__ wk_dyn,
    const u16* __restrict__ wv_dyn,
    u16* __restrict__ out_q,
    u16* __restrict__ out_gate,
    u16* __restrict__ out_r,
    float* __restrict__ out_sink,
    u16* __restrict__ out_k,
    u16* __restrict__ out_v,
    u16* __restrict__ out_kdyn,
    u16* __restrict__ out_vdyn,
    u32 D,
    u32 M_q,
    u32 M_gate,
    u32 M_r,
    u32 M_sink,
    u32 M_k,
    u32 M_v,
    u32 M_kdyn,
    u32 M_vdyn
) {
    const u32 bq  = (M_q    + 15u) >> 4;
    const u32 bg  = (M_gate + 15u) >> 4;
    const u32 br  = (M_r    + 15u) >> 4;
    const u32 bs  = (M_sink + 15u) >> 4;
    const u32 bk  = (M_k    + 15u) >> 4;
    const u32 bv  = (M_v    + 15u) >> 4;
    const u32 bkd = (M_kdyn + 15u) >> 4;
    const u32 bvd = (M_vdyn + 15u) >> 4;

    u32 bid = blockIdx.x;
    const u16* x_ptr = nullptr;
    const u16* w_ptr = nullptr;
    u16* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    u32 M_cur = 0u;

    if (bid < bq) {
        x_ptr = x_q; w_ptr = wq; out_bf16 = out_q; M_cur = M_q;
    } else if ((bid -= bq) < bg) {
        x_ptr = x_q; w_ptr = wgate; out_bf16 = out_gate; M_cur = M_gate;
    } else if ((bid -= bg) < br) {
        x_ptr = x_q; w_ptr = wr; out_bf16 = out_r; M_cur = M_r;
    } else if ((bid -= br) < bs) {
        x_ptr = x_q; w_ptr = wsink; out_f32 = out_sink; M_cur = M_sink;
    } else if ((bid -= bs) < bk) {
        x_ptr = x_k; w_ptr = wk; out_bf16 = out_k; M_cur = M_k;
    } else if ((bid -= bk) < bv) {
        x_ptr = x_v; w_ptr = wv; out_bf16 = out_v; M_cur = M_v;
    } else if ((bid -= bv) < bkd) {
        x_ptr = x_k; w_ptr = wk_dyn; out_bf16 = out_kdyn; M_cur = M_kdyn;
    } else if ((bid -= bkd) < bvd) {
        x_ptr = x_v; w_ptr = wv_dyn; out_bf16 = out_vdyn; M_cur = M_vdyn;
    } else {
        return;
    }

    __shared__ __align__(16) u16 s_x[4096];
    load_x_to_lds(x_ptr, s_x, D);
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = bid * 16u + wid * 2u;
    if (r0 >= M_cur) return;

    if (r0 + 1u < M_cur) {
        float v0, v1;
        dot_bf16_2rows_warp32(
            s_x,
            w_ptr + (u64)r0 * D,
            w_ptr + (u64)(r0 + 1u) * D,
            D, lane, v0, v1
        );
        if (lane == 0u) {
            if (out_f32 != nullptr) {
                out_f32[r0]      = v0;
                out_f32[r0 + 1u] = v1;
            } else {
                out_bf16[r0]      = f32_to_bf16(v0);
                out_bf16[r0 + 1u] = f32_to_bf16(v1);
            }
        }
    } else {
        float v0 = dot_bf16_1row_warp32(s_x, w_ptr + (u64)r0 * D, D, lane);
        if (lane == 0u) {
            if (out_f32 != nullptr) {
                out_f32[r0] = v0;
            } else {
                out_bf16[r0] = f32_to_bf16(v0);
            }
        }
    }
}

__device__ __forceinline__ void apply_sconv_res_elem_t1(
    u32 c,
    float v_wo,
    const u16* __restrict__ sconv_w,
    float* __restrict__ state_io,
    const float* __restrict__ res_in,
    float* __restrict__ res_out,
    u32 D,
    u32 K_conv,
    u32 update_state
) {
    const float x_cur = bf16_to_f32(f32_to_bf16(v_wo));
    const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;
    const float inv_s = rsqrtf((float)(K_conv + 1u));

    float s_hist[7];
    for (u32 s = 0u; s < hist; ++s) {
        s_hist[s] = (state_io != nullptr) ? state_io[(u64)s * D + c] : 0.0f;
    }

    const u32 w_base = c * K_conv;
    float acc = fmaf(bf16_to_f32(sconv_w[w_base + (K_conv - 1u)]), x_cur, x_cur);
    for (u32 lag = 1u; lag < K_conv; ++lag) {
        acc = fmaf(bf16_to_f32(sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[hist - lag], acc);
    }

    if (state_io != nullptr && update_state != 0u && hist > 0u) {
        for (u32 s = 0u; s + 1u < hist; ++s) {
            state_io[(u64)s * D + c] = s_hist[s + 1u];
        }
        state_io[(u64)(hist - 1u) * D + c] = x_cur;
    }

    float conv_f32 = bf16_to_f32(f32_to_bf16(acc * inv_s));
    res_out[c] = (res_in != nullptr) ? (res_in[c] + conv_f32) : conv_f32;
}

// Fused GatedOutput (attn_out * sigmoid(gate_pre), rounded to BF16) + Wo GEMV
// + optional Post-Wo Static ShortConv (in-place state) + FP32 residual add for T=1
// Block: (256, 1, 1) = 8 Wave32 warps x 1 row/warp = 8 rows/block (288 blocks = exact 3x96 CUs!). K <= 4096.
extern "C" __global__ __launch_bounds__(256) void gemv_gated_wo_t1(
    const u16* __restrict__ attn_out, // [K]
    const u16* __restrict__ gate_pre, // [K]
    const u16* __restrict__ wo,       // [D, K]
    u16* __restrict__ out_bf16,       // [D] (used when sconv_w == nullptr)
    const u16* __restrict__ sconv_w,  // optional [D, K_conv] BF16
    float* __restrict__ state_io,     // optional [K_conv-1, D] FP32
    const float* __restrict__ res_in, // optional [D] FP32
    float* __restrict__ res_out,      // optional [D] FP32 (used when sconv_w != nullptr)
    u32 D,
    u32 K,
    u32 K_conv,
    u32 update_state
) {
    __shared__ __align__(16) u16 s_x[4096];
    if (((K & 7u) == 0u) && ((((u64)attn_out) & 15ULL) == 0ULL) && ((((u64)gate_pre) & 15ULL) == 0ULL)) {
        const u32x4* a4 = reinterpret_cast<const u32x4*>(attn_out);
        const u32x4* g4 = reinterpret_cast<const u32x4*>(gate_pre);
        u32x4* sx4 = reinterpret_cast<u32x4*>(s_x);
        const u32 n8 = K >> 3;
        for (u32 v = threadIdx.x; v < n8; v += 256u) {
            u32x4 av = a4[v];
            u32x4 gv = g4[v];
            u32x4 outv;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float a0 = bf16_lo_to_f32(av[j]);
                float g0 = bf16_lo_to_f32(gv[j]);
                float s0 = 1.0f / (1.0f + expf(-g0));
                u32 b0 = (u32)f32_to_bf16(a0 * s0);
                float a1 = bf16_hi_to_f32(av[j]);
                float g1 = bf16_hi_to_f32(gv[j]);
                float s1 = 1.0f / (1.0f + expf(-g1));
                u32 b1 = (u32)f32_to_bf16(a1 * s1);
                outv[j] = b0 | (b1 << 16);
            }
            sx4[v] = outv;
        }
    } else {
        for (u32 k = threadIdx.x; k < K; k += 256u) {
            float a = bf16_to_f32(attn_out[k]);
            float g = bf16_to_f32(gate_pre[k]);
            float s = 1.0f / (1.0f + expf(-g));
            s_x[k] = f32_to_bf16(a * s);
        }
    }
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = blockIdx.x * 8u + wid;
    if (r0 >= D) return;

    float v0 = dot_bf16_1row_warp32(s_x, wo + (u64)r0 * K, K, lane);
    if (lane == 0u) {
        if (sconv_w != nullptr) {
            apply_sconv_res_elem_t1(r0, v0, sconv_w, state_io, res_in, res_out, D, K_conv, update_state);
        } else {
            out_bf16[r0] = f32_to_bf16(v0);
        }
    }
}

// High-bandwidth 2-rows/warp Wave32 BF16 -> FP32 LM Head GEMV + fused tanh softcap
// Block: (256, 1, 1) = 8 Wave32 warps x 2 rows/warp = 16 rows/block (high wave occupancy). D <= 4096.
extern "C" __global__ __launch_bounds__(256) void gemv_lm_head_t1(
    const u16* __restrict__ x,      // [D]
    const u16* __restrict__ w,      // [V, D]
    float* __restrict__ out_f32,    // [V]
    u32 V,
    u32 D,
    float softcap
) {
    __shared__ __align__(16) u16 s_x[4096];
    load_x_to_lds(x, s_x, D);
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = blockIdx.x * 16u + wid * 2u;
    if (r0 >= V) return;

    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    if (r0 + 1u < V) {
        float v0, v1;
        dot_bf16_2rows_warp32(
            s_x,
            w + (u64)r0 * D,
            w + (u64)(r0 + 1u) * D,
            D, lane, v0, v1
        );
        if (lane == 0u) {
            if (softcap > 0.0f) {
                v0 = softcap * tanhf(v0 * inv_cap);
                v1 = softcap * tanhf(v1 * inv_cap);
            }
            out_f32[r0]      = v0;
            out_f32[r0 + 1u] = v1;
        }
    } else {
        float v0 = dot_bf16_1row_warp32(s_x, w + (u64)r0 * D, D, lane);
        if (lane == 0u) {
            if (softcap > 0.0f) v0 = softcap * tanhf(v0 * inv_cap);
            out_f32[r0] = v0;
        }
    }
}

// ============================================================================
// 7. Exact Deterministic GPU Greedy Argmax + LogProb (-log(sum_exp))
//    Matches applyLoopCDAndSample() for temperature <= 1e-6 (ties -> smallest idx)
// ============================================================================

__device__ __forceinline__ bool better_max_idx(float va, u32 ia, float vb, u32 ib) {
    return (va > vb) || (va == vb && ia < ib);
}

extern "C" __global__ void logits_greedy_stage1(
    const float* __restrict__ logits,
    float* __restrict__ part_max,
    u32* __restrict__ part_idx,
    double* __restrict__ part_sum,
    u32 V
) {
    const u32 tid = threadIdx.x;
    const u32 n_blocks = gridDim.x;
    const u32 chunk = (V + n_blocks - 1u) / n_blocks;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < V) ? (start + chunk) : V;

    const float NEG_INF = __uint_as_float(0xFF800000u);
    float my_max = NEG_INF;
    u32 my_idx = 0xFFFFFFFFu;

    for (u32 i = start + tid; i < end; i += 256u) {
        float v = logits[i];
        if (better_max_idx(v, i, my_max, my_idx)) {
            my_max = v;
            my_idx = i;
        }
    }

    __shared__ float s_max[256];
    __shared__ u32 s_idx[256];
    s_max[tid] = my_max;
    s_idx[tid] = my_idx;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_max[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ov, oi, s_max[tid], s_idx[tid])) {
                s_max[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    const float blk_max = s_max[0];
    const u32 blk_idx = s_idx[0];

    double my_sum = 0.0;
    if (blk_max > -1e20f) {
        for (u32 i = start + tid; i < end; i += 256u) {
            float v = logits[i];
            if (v > -1e20f) {
                my_sum += exp((double)v - (double)blk_max);
            }
        }
    }

    __shared__ double s_sum[256];
    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        part_max[blockIdx.x] = blk_max;
        part_idx[blockIdx.x] = blk_idx;
        part_sum[blockIdx.x] = s_sum[0];
    }
}

extern "C" __global__ void logits_greedy_stage2(
    const float* __restrict__ part_max,
    const u32* __restrict__ part_idx,
    const double* __restrict__ part_sum,
    u32* __restrict__ out_pair, // [0] = token (u32), [1] = __float_as_uint(logprob)
    u32 n_parts
) {
    const u32 tid = threadIdx.x;
    const float NEG_INF = __uint_as_float(0xFF800000u);

    float my_max = (tid < n_parts) ? part_max[tid] : NEG_INF;
    u32 my_idx = (tid < n_parts) ? part_idx[tid] : 0xFFFFFFFFu;

    __shared__ float s_max[256];
    __shared__ u32 s_idx[256];
    s_max[tid] = my_max;
    s_idx[tid] = my_idx;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_max[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ov, oi, s_max[tid], s_idx[tid])) {
                s_max[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }

    const float g_max = s_max[0];
    const u32 g_idx = (s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0];

    double my_sum = 0.0;
    if (tid < n_parts && part_max[tid] > -1e20f && g_max > -1e20f) {
        my_sum = part_sum[tid] * exp((double)part_max[tid] - (double)g_max);
    }

    __shared__ double s_sum[256];
    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        double sum_clamped = (s_sum[0] > 1e-30) ? s_sum[0] : 1e-30;
        double lse = (double)g_max + log(sum_clamped);
        float logprob = (float)((double)g_max - lse);
        out_pair[0] = g_idx;
        out_pair[1] = __float_as_uint(logprob);
    }
}

// ============================================================================
// 7b. Unified Exact Deterministic GPU Greedy + Stochastic (Gumbel-Max) Sampler
//     Reads [pos, inv_temp_bits, seed_lo, seed_hi] from io_params (16 bytes in
//     decode_graph_io_gpu) so BOTH T=0 greedy and T>0 stochastic decode run 100%
//     inside the same captured HIP Graph with exact FP64-accumulated LSE logprob!
// ============================================================================

__device__ __forceinline__ u64 splitmix64_dev(u64 x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

extern "C" __global__ void logits_sample_stage1(
    const float* __restrict__ logits,
    const u32* __restrict__ io_params, // [0]=pos, [1]=inv_temp_bits (0=greedy), [2]=seed_lo, [3]=seed_hi
    float* __restrict__ part_max,      // [n_parts] max scaled logit s (for stable LSE)
    float* __restrict__ part_key,      // [n_parts] max selection key (s or s + gumbel)
    u32* __restrict__ part_idx,        // [n_parts] argmax vocab index of selection key
    float* __restrict__ part_pick_s,   // [n_parts] scaled logit s at argmax index
    double* __restrict__ part_sum,     // [n_parts] sum exp(s - blk_max)
    u32 V
) {
    const u32 tid = threadIdx.x;
    const u32 n_blocks = gridDim.x;
    const u32 chunk = (V + n_blocks - 1u) / n_blocks;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < V) ? (start + chunk) : V;

    const u32 inv_temp_bits = io_params[1];
    const float NEG_INF = __uint_as_float(0xFF800000u);

    __shared__ float s_max[256];
    __shared__ float s_key[256];
    __shared__ u32 s_idx[256];
    __shared__ float s_pick_s[256];
    __shared__ double s_sum[256];

    if (inv_temp_bits == 0u) {
        // Exact greedy path (uniform branch across entire grid, bit-exact with logits_greedy_stage1)
        float my_max = NEG_INF;
        u32 my_idx = 0xFFFFFFFFu;
        for (u32 i = start + tid; i < end; i += 256u) {
            float v = logits[i];
            if (better_max_idx(v, i, my_max, my_idx)) {
                my_max = v;
                my_idx = i;
            }
        }
        s_max[tid] = my_max;
        s_idx[tid] = my_idx;
        __syncthreads();

        for (u32 stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                float ov = s_max[tid + stride];
                u32 oi = s_idx[tid + stride];
                if (better_max_idx(ov, oi, s_max[tid], s_idx[tid])) {
                    s_max[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }

        const float blk_max = s_max[0];
        const u32 blk_idx = s_idx[0];

        double my_sum = 0.0;
        if (blk_max > -1e20f) {
            for (u32 i = start + tid; i < end; i += 256u) {
                float v = logits[i];
                if (v > -1e20f) {
                    my_sum += exp((double)v - (double)blk_max);
                }
            }
        }
        s_sum[tid] = my_sum;
        __syncthreads();

        for (u32 stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                s_sum[tid] += s_sum[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0u) {
            part_max[blockIdx.x] = blk_max;
            part_key[blockIdx.x] = blk_max;
            part_idx[blockIdx.x] = blk_idx;
            part_pick_s[blockIdx.x] = blk_max;
            part_sum[blockIdx.x] = s_sum[0];
        }
        return;
    }

    // Exact stochastic Gumbel-Max path: argmax_v (z_v * inv_temp - log(-log(U_v)))
    const float inv_temp = __uint_as_float(inv_temp_bits);
    const u64 step_seed = ((u64)io_params[3] << 32) | (u64)io_params[2];

    float my_max = NEG_INF;
    float my_key = NEG_INF;
    u32 my_idx = 0xFFFFFFFFu;
    float my_pick_s = NEG_INF;

    for (u32 i = start + tid; i < end; i += 256u) {
        float s = logits[i] * inv_temp;
        if (s > my_max) my_max = s;
        if (s > -1e20f) {
            u64 h = splitmix64_dev(step_seed ^ ((u64)i * 0x9E3779B97F4A7C15ULL));
            double u = ((double)(h >> 11) + 0.5) * 1.1102230246251565e-16;
            float key = s + (float)(-log(-log(u)));
            if (better_max_idx(key, i, my_key, my_idx)) {
                my_key = key;
                my_idx = i;
                my_pick_s = s;
            }
        }
    }

    s_max[tid] = my_max;
    s_key[tid] = my_key;
    s_idx[tid] = my_idx;
    s_pick_s[tid] = my_pick_s;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid]) {
                s_max[tid] = s_max[tid + stride];
            }
            float ok = s_key[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ok, oi, s_key[tid], s_idx[tid])) {
                s_key[tid] = ok;
                s_idx[tid] = oi;
                s_pick_s[tid] = s_pick_s[tid + stride];
            }
        }
        __syncthreads();
    }

    const float blk_max = s_max[0];

    double my_sum = 0.0;
    if (blk_max > -1e20f) {
        for (u32 i = start + tid; i < end; i += 256u) {
            float s = logits[i] * inv_temp;
            if (s > -1e20f) {
                my_sum += exp((double)s - (double)blk_max);
            }
        }
    }

    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        part_max[blockIdx.x] = blk_max;
        part_key[blockIdx.x] = s_key[0];
        part_idx[blockIdx.x] = s_idx[0];
        part_pick_s[blockIdx.x] = s_pick_s[0];
        part_sum[blockIdx.x] = s_sum[0];
    }
}

extern "C" __global__ void logits_sample_stage2(
    const float* __restrict__ part_max,
    const float* __restrict__ part_key,
    const u32* __restrict__ part_idx,
    const float* __restrict__ part_pick_s,
    const double* __restrict__ part_sum,
    u32* __restrict__ out_pair, // [0] = token (u32), [1] = __float_as_uint(logprob)
    u32 n_parts
) {
    const u32 tid = threadIdx.x;
    const float NEG_INF = __uint_as_float(0xFF800000u);

    __shared__ float s_max[256];
    __shared__ float s_key[256];
    __shared__ u32 s_idx[256];
    __shared__ float s_pick_s[256];
    __shared__ double s_sum[256];

    s_max[tid] = (tid < n_parts) ? part_max[tid] : NEG_INF;
    s_key[tid] = (tid < n_parts) ? part_key[tid] : NEG_INF;
    s_idx[tid] = (tid < n_parts) ? part_idx[tid] : 0xFFFFFFFFu;
    s_pick_s[tid] = (tid < n_parts) ? part_pick_s[tid] : NEG_INF;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid]) {
                s_max[tid] = s_max[tid + stride];
            }
            float ok = s_key[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ok, oi, s_key[tid], s_idx[tid])) {
                s_key[tid] = ok;
                s_idx[tid] = oi;
                s_pick_s[tid] = s_pick_s[tid + stride];
            }
        }
        __syncthreads();
    }

    const float g_max = s_max[0];
    const u32 g_idx = s_idx[0];
    const float g_pick_s = s_pick_s[0];

    double my_sum = 0.0;
    if (tid < n_parts && part_max[tid] > -1e20f && g_max > -1e20f) {
        my_sum = part_sum[tid] * exp((double)part_max[tid] - (double)g_max);
    }

    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const u32 chosen_idx = (g_idx == 0xFFFFFFFFu) ? 0u : g_idx;
        const float chosen_s = (g_idx == 0xFFFFFFFFu) ? g_max : g_pick_s;
        double sum_clamped = (s_sum[0] > 1e-30) ? s_sum[0] : 1e-30;
        double lse = (double)g_max + log(sum_clamped);
        float logprob = (float)((double)chosen_s - lse);
        out_pair[0] = chosen_idx;
        out_pair[1] = __float_as_uint(logprob);
    }
}

// ============================================================================
// 8. Fused T=1 Decode Micro-Ops (Zero-Copy / In-Place State / Direct KV Write)
//    - rmsnorm_f32_to_bf16_t1: Fused fp32ToBf16 + RMSNorm for 1..3 vectors
//    - attn_prep_kv_t1: Single-launch Q/Rel L2Clip + K/V SConv (static/dyn) +
//      in-place SConv state update + K L2Clip + V RMSNorm + direct KV write
//    - sconv_static_res_t1: Fused post-Wo/post-MoE Static SConv + in-place
//      state update + FP32 residual add
// ============================================================================

// Block: (256, 1, 1), Grid: (n_vecs, 1, 1) where n_vecs in {1, 2, 3}.
// Bit-exact with fp32ToBf16 followed by rmsnorm_fwd_bf16.
extern "C" __global__ void rmsnorm_f32_to_bf16_t1(
    const float* __restrict__ x0,
    const u16* __restrict__ w0,
    u16* __restrict__ y0,
    const float* __restrict__ x1,
    const u16* __restrict__ w1,
    u16* __restrict__ y1,
    const float* __restrict__ x2,
    const u16* __restrict__ w2,
    u16* __restrict__ y2,
    u32 D,
    float eps
) {
    const u32 b = blockIdx.y;
    const float* x_row = ((blockIdx.x == 0u) ? x0 : ((blockIdx.x == 1u) ? x1 : x2)) + (u64)b * D;
    const u16* w_row   = (blockIdx.x == 0u) ? w0 : ((blockIdx.x == 1u) ? w1 : w2);
    u16* y_row         = ((blockIdx.x == 0u) ? y0 : ((blockIdx.x == 1u) ? y1 : y2)) + (u64)b * D;

    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 warp_id = tid >> 5;

    float sum_sq = 0.0f;
    float regs[16];
    if (D <= 4096u) {
        u32 idx = 0u;
        for (u32 d = tid; d < D; d += 256u) {
            float v = bf16_to_f32(f32_to_bf16(x_row[d]));
            regs[idx++] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    } else {
        for (u32 d = tid; d < D; d += 256u) {
            float v = bf16_to_f32(f32_to_bf16(x_row[d]));
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    if (lane == 0u) smem[warp_id] = sum_sq;
    __syncthreads();

    if (warp_id == 0u) {
        float v = (lane < 8u) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0u) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    if (D <= 4096u) {
        u32 idx = 0u;
        for (u32 d = tid; d < D; d += 256u) {
            float wf = (w_row != nullptr) ? bf16_to_f32(w_row[d]) : 1.0f;
            y_row[d] = f32_to_bf16(regs[idx++] * inv_rms * wf);
        }
    } else {
        for (u32 d = tid; d < D; d += 256u) {
            float v = bf16_to_f32(f32_to_bf16(x_row[d]));
            float wf = (w_row != nullptr) ? bf16_to_f32(w_row[d]) : 1.0f;
            y_row[d] = f32_to_bf16(v * inv_rms * wf);
        }
    }
}

// Single-launch T=1 Attention Prep:
//   - Warps [0 .. H_q): Q L2Clip (+ optional log-scale)
//   - Warps [H_q .. 2*H_q): Rel L2Clip (+ optional log-scale)
//   - Warps [2*H_q .. 2*H_q + H_kv): K SConv (static/dynamic) + in-place k_state + K L2Clip -> k_out
//   - Warps [2*H_q + H_kv .. 2*H_q + 2*H_kv): V SConv (static/dynamic) + in-place v_state + V RMSNorm -> v_out
// Block: (128, 1, 1) = 4 Wave32 warps/block. Supports D_h <= 128, d_rel <= 128, K_conv <= 8.
extern "C" __global__ void attn_prep_kv_t1(
    const u16* __restrict__ q_raw,
    const u16* __restrict__ q_l2_scale,
    u16* __restrict__ q_clipped,
    const u16* __restrict__ rel_raw,
    const u16* __restrict__ rel_l2_scale,
    u16* __restrict__ rel_clipped,
    const u16* __restrict__ k_raw,
    const u16* __restrict__ k_sconv_w,
    const u16* __restrict__ k_dyn,
    float* __restrict__ k_state,
    u16* __restrict__ k_out,
    const u16* __restrict__ v_raw,
    const u16* __restrict__ v_sconv_w,
    const u16* __restrict__ v_dyn,
    float* __restrict__ v_state,
    u16* __restrict__ v_out,
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    u32 d_rel,
    u32 K_conv,
    u32 is_local,
    u32 update_state,
    u32 pos_offset,
    float qk_thresh,
    float rel_thresh,
    float log_alpha,
    float log_n_floor,
    float eps,
    const u32* __restrict__ pos_ptr,
    u32 kv_capacity,
    u32 pinned_prefix_len
) {
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 use_log_scale = (is_local == 0u) ? 1u : 0u;
    const u32 eff_pos = (pos_ptr != nullptr) ? (*pos_ptr) : pos_offset;

    if (wid < H_q) {
        // 1. Q L2Clip (+ optional log_scale)
        const u32 base = wid * D_h;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            float xv = bf16_to_f32(q_raw[base + d]);
            float sv = (q_l2_scale != nullptr) ? bf16_to_f32(q_l2_scale[base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(0u, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            q_clipped[base + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid1 = wid - H_q;
    if (wid1 < H_q) {
        // 2. Rel L2Clip (+ optional log_scale)
        const u32 base = wid1 * d_rel;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            float xv = bf16_to_f32(rel_raw[base + d]);
            float sv = (rel_l2_scale != nullptr) ? bf16_to_f32(rel_l2_scale[base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = rel_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(0u, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            rel_clipped[base + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid2 = wid1 - H_q;
    const u32 C = H_kv * D_h;
    const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;

    u64 kv_tok_off = 0ULL;
    if (pos_ptr != nullptr && kv_capacity > 0u) {
        u32 dst_idx;
        if (is_local == 0u) {
            dst_idx = eff_pos;
        } else {
            u32 pin = (pinned_prefix_len < kv_capacity) ? pinned_prefix_len : kv_capacity;
            u32 ring_cap = kv_capacity - pin;
            if (eff_pos < pin || ring_cap == 0u) {
                dst_idx = eff_pos % kv_capacity;
            } else {
                dst_idx = pin + ((eff_pos - pin) % ring_cap);
            }
        }
        kv_tok_off = (u64)dst_idx * (u64)C;
    }

    if (wid2 < H_kv) {
        // 3. K SConv + in-place k_state + K L2Clip -> k_out
        const u32 h = wid2;
        const u32 base = h * D_h;
        const float inv_s = (is_local != 0u) ? rsqrtf((float)(K_conv + 1u)) : rsqrtf((float)(2u * K_conv + 1u));
        float dyn_w[8];
        if (is_local == 0u) {
            const u32 db = h * K_conv;
            for (u32 l = 0u; l < K_conv; ++l) {
                dyn_w[l] = (k_dyn != nullptr) ? bf16_to_f32(k_dyn[db + l]) : 1.0f;
            }
        }
        float kv_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            const u32 c = base + d;
            float x_cur = bf16_to_f32(k_raw[c]);
            float s_hist[7];
            for (u32 s = 0u; s < hist; ++s) {
                s_hist[s] = (k_state != nullptr) ? k_state[(u64)s * C + c] : 0.0f;
            }
            float acc = x_cur;
            if (is_local != 0u) {
                const u32 w_base = c * K_conv;
                acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                for (u32 lag = 1u; lag < K_conv; ++lag) {
                    acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[hist - lag], acc);
                }
            } else {
                acc = fmaf(bf16_to_f32(k_sconv_w[c]) + dyn_w[0], x_cur, acc);
                for (u32 l = 1u; l < K_conv; ++l) {
                    acc = fmaf(bf16_to_f32(k_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[hist - l], acc);
                }
            }
            if (k_state != nullptr && update_state != 0u && hist > 0u) {
                for (u32 s = 0u; s + 1u < hist; ++s) {
                    k_state[(u64)s * C + c] = s_hist[s + 1u];
                }
                k_state[(u64)(hist - 1u) * C + c] = x_cur;
            }
            float kv = bf16_to_f32(f32_to_bf16(acc * inv_s));
            kv_reg[ni++] = kv;
            sum_sq = fmaf(kv, kv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            k_out[kv_tok_off + base + d] = f32_to_bf16(kv_reg[ni++] * factor);
        }
        return;
    }

    const u32 wid3 = wid2 - H_kv;
    if (wid3 < H_kv) {
        // 4. V SConv + in-place v_state + V RMSNorm -> v_out
        const u32 h = wid3;
        const u32 base = h * D_h;
        const float inv_s = (is_local != 0u) ? rsqrtf((float)(K_conv + 1u)) : rsqrtf((float)(2u * K_conv + 1u));
        float dyn_w[8];
        if (is_local == 0u) {
            const u32 db = h * K_conv;
            for (u32 l = 0u; l < K_conv; ++l) {
                dyn_w[l] = (v_dyn != nullptr) ? bf16_to_f32(v_dyn[db + l]) : 1.0f;
            }
        }
        float vv_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            const u32 c = base + d;
            float x_cur = bf16_to_f32(v_raw[c]);
            float s_hist[7];
            for (u32 s = 0u; s < hist; ++s) {
                s_hist[s] = (v_state != nullptr) ? v_state[(u64)s * C + c] : 0.0f;
            }
            float acc = x_cur;
            if (is_local != 0u) {
                const u32 w_base = c * K_conv;
                acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                for (u32 lag = 1u; lag < K_conv; ++lag) {
                    acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[hist - lag], acc);
                }
            } else {
                acc = fmaf(bf16_to_f32(v_sconv_w[c]) + dyn_w[0], x_cur, acc);
                for (u32 l = 1u; l < K_conv; ++l) {
                    acc = fmaf(bf16_to_f32(v_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[hist - l], acc);
                }
            }
            if (v_state != nullptr && update_state != 0u && hist > 0u) {
                for (u32 s = 0u; s + 1u < hist; ++s) {
                    v_state[(u64)s * C + c] = s_hist[s + 1u];
                }
                v_state[(u64)(hist - 1u) * C + c] = x_cur;
            }
            float vv = bf16_to_f32(f32_to_bf16(acc * inv_s));
            vv_reg[ni++] = vv;
            sum_sq = fmaf(vv, vv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / (float)D_h + eps);
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            v_out[kv_tok_off + base + d] = f32_to_bf16(vv_reg[ni++] * inv_rms);
        }
    }
}

// Fused T=1 Post-Wo / Post-MoE Static ShortConv + in-place state update + FP32 residual add
// Block: (256, 1, 1), Grid: ((C + 255) / 256, 1, 1). Supports K <= 8.
extern "C" __global__ void sconv_static_res_t1(
    const u16* __restrict__ x,          // [C] BF16
    const u16* __restrict__ w_bf16,     // [C, K] BF16
    float* __restrict__ state_io,       // optional [K-1, C] FP32 (in-place read & update)
    const float* __restrict__ res_in,   // optional [C] FP32 (nullptr -> boundary: res_out = conv)
    float* __restrict__ res_out,        // [C] FP32
    u32 C,
    u32 K,
    u32 update_state
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const u32 b = blockIdx.y;
    const u32 hist = (K > 1u) ? (K - 1u) : 0u;
    const u16* x_b = x + (u64)b * C;
    float* st_b = (state_io != nullptr) ? (state_io + (u64)b * hist * C) : nullptr;
    const float* ri_b = (res_in != nullptr) ? (res_in + (u64)b * C) : nullptr;
    float* ro_b = res_out + (u64)b * C;
    const float inv_s = rsqrtf((float)(K + 1u));
    const float x_cur = bf16_to_f32(x_b[c]);

    float s_hist[7];
    for (u32 s = 0u; s < hist; ++s) {
        s_hist[s] = (st_b != nullptr) ? st_b[(u64)s * C + c] : 0.0f;
    }

    const u32 w_base = c * K;
    float acc = fmaf(bf16_to_f32(w_bf16[w_base + (K - 1u)]), x_cur, x_cur);
    for (u32 lag = 1u; lag < K; ++lag) {
        acc = fmaf(bf16_to_f32(w_bf16[w_base + (K - 1u - lag)]), s_hist[hist - lag], acc);
    }

    if (st_b != nullptr && update_state != 0u && hist > 0u) {
        for (u32 s = 0u; s + 1u < hist; ++s) {
            st_b[(u64)s * C + c] = s_hist[s + 1u];
        }
        st_b[(u64)(hist - 1u) * C + c] = x_cur;
    }

    float conv_f32 = bf16_to_f32(f32_to_bf16(acc * inv_s));
    ro_b[c] = (ri_b != nullptr) ? (ri_b[c] + conv_f32) : conv_f32;
}

// ============================================================================
// 9. Fast Multi-Block Vectorized T=1 MessageGate & Parallel-Warp BlockAttnRes
//    - msg_gate_down_t1: 2 warps/block x (R/2) blocks x n_gates -> up to 96 blocks
//      for Q/K/V fused in 1 launch, 128-bit u32x4/f32x4 coalesced loads
//    - msg_gate_mix_t1: 4 warps/block x 4 sub-warps(8 lanes)/warp -> 100% coalesced
//      128-byte loads for R=64 forget_w/gain_w, 432 blocks for Q/K/V in 1 launch
//    - block_attn_res_t1: 8-warp parallel-S f32x4 BlockAttnRes (2 syncthreads total)
//      with optional fused BF16 RMSNorm output (eliminates ~50 launches/token)
// ============================================================================

// Block: (64, 1, 1) = 2 Wave32 warps (1 rank row per warp).
// Grid:  ((R + 1) / 2, n_gates, 1), where n_gates in {1, 3}. Supports D <= 4096.
extern "C" __global__ void msg_gate_down_t1(
    const float* __restrict__ h0, const float* __restrict__ m0, const u16* __restrict__ dw0, float* __restrict__ gl0,
    const float* __restrict__ h1, const float* __restrict__ m1, const u16* __restrict__ dw1, float* __restrict__ gl1,
    const float* __restrict__ h2, const float* __restrict__ m2, const u16* __restrict__ dw2, float* __restrict__ gl2,
    u32 D,
    u32 R,
    float eps
) {
    const u32 g = blockIdx.y;
    const u32 b = blockIdx.z;
    const float* h_ptr = ((g == 0u) ? h0 : ((g == 1u) ? h1 : h2)) + (u64)b * D;
    const float* m_ptr = ((g == 0u) ? m0 : ((g == 1u) ? m1 : m2)) + (u64)b * D;
    const u16* dw_ptr  = (g == 0u) ? dw0 : ((g == 1u) ? dw1 : dw2);
    float* gl_ptr      = ((g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2)) + (u64)b * R;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;

    __shared__ __align__(16) float s_h[4096];
    __shared__ __align__(16) float s_m[4096];
    __shared__ float smem[4];

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    if (((D & 3u) == 0u) && ((((u64)h_ptr) & 15ULL) == 0ULL) && ((((u64)m_ptr) & 15ULL) == 0ULL)) {
        const f32x4* h4 = reinterpret_cast<const f32x4*>(h_ptr);
        const f32x4* m4 = reinterpret_cast<const f32x4*>(m_ptr);
        f32x4* sh4 = reinterpret_cast<f32x4*>(s_h);
        f32x4* sm4 = reinterpret_cast<f32x4*>(s_m);
        const u32 n4 = D >> 2;
        for (u32 i = tid; i < n4; i += 64u) {
            f32x4 hv = h4[i];
            f32x4 mv = m4[i];
            sh4[i] = hv;
            sm4[i] = mv;
            sq_h = fmaf(hv[0], hv[0], sq_h);
            sq_h = fmaf(hv[1], hv[1], sq_h);
            sq_h = fmaf(hv[2], hv[2], sq_h);
            sq_h = fmaf(hv[3], hv[3], sq_h);
            sq_m = fmaf(mv[0], mv[0], sq_m);
            sq_m = fmaf(mv[1], mv[1], sq_m);
            sq_m = fmaf(mv[2], mv[2], sq_m);
            sq_m = fmaf(mv[3], mv[3], sq_m);
        }
    } else {
        for (u32 d = tid; d < D; d += 64u) {
            float hv = h_ptr[d];
            float mv = m_ptr[d];
            s_h[d] = hv;
            s_m[d] = mv;
            sq_h = fmaf(hv, hv, sq_h);
            sq_m = fmaf(mv, mv, sq_m);
        }
    }

    sq_h = warp_reduce_sum(sq_h);
    sq_m = warp_reduce_sum(sq_m);
    if (lane == 0u) {
        smem[wid] = sq_h;
        smem[2u + wid] = sq_m;
    }
    __syncthreads();

    const u32 r = blockIdx.x * 2u + wid;
    if (r >= R) return;

    const float inv_D = 1.0f / (float)D;
    const float inv_rms_h = rsqrtf((smem[0] + smem[1]) * inv_D + eps);
    const float inv_rms_m = rsqrtf((smem[2] + smem[3]) * inv_D + eps);

    const u16* w_h = dw_ptr + (u64)r * (2u * D);
    const u16* w_m = w_h + D;

    float acc_h = 0.0f;
    float acc_m = 0.0f;
    if (((D & 7u) == 0u) && ((((u64)w_h) & 15ULL) == 0ULL)) {
        const u32x4* wh4 = reinterpret_cast<const u32x4*>(w_h);
        const u32x4* wm4 = reinterpret_cast<const u32x4*>(w_m);
        const f32x4* sh4 = reinterpret_cast<const f32x4*>(s_h);
        const f32x4* sm4 = reinterpret_cast<const f32x4*>(s_m);
        const u32 n8 = D >> 3;
        for (u32 v = lane; v < n8; v += 32u) {
            u32x4 wv_h = wh4[v];
            u32x4 wv_m = wm4[v];
            f32x4 h_lo = sh4[v << 1];
            f32x4 h_hi = sh4[(v << 1) | 1u];
            f32x4 m_lo = sm4[v << 1];
            f32x4 m_hi = sm4[(v << 1) | 1u];

            acc_h = fmaf(h_lo[0], bf16_lo_to_f32(wv_h[0]), acc_h);
            acc_h = fmaf(h_lo[1], bf16_hi_to_f32(wv_h[0]), acc_h);
            acc_h = fmaf(h_lo[2], bf16_lo_to_f32(wv_h[1]), acc_h);
            acc_h = fmaf(h_lo[3], bf16_hi_to_f32(wv_h[1]), acc_h);
            acc_h = fmaf(h_hi[0], bf16_lo_to_f32(wv_h[2]), acc_h);
            acc_h = fmaf(h_hi[1], bf16_hi_to_f32(wv_h[2]), acc_h);
            acc_h = fmaf(h_hi[2], bf16_lo_to_f32(wv_h[3]), acc_h);
            acc_h = fmaf(h_hi[3], bf16_hi_to_f32(wv_h[3]), acc_h);

            acc_m = fmaf(m_lo[0], bf16_lo_to_f32(wv_m[0]), acc_m);
            acc_m = fmaf(m_lo[1], bf16_hi_to_f32(wv_m[0]), acc_m);
            acc_m = fmaf(m_lo[2], bf16_lo_to_f32(wv_m[1]), acc_m);
            acc_m = fmaf(m_lo[3], bf16_hi_to_f32(wv_m[1]), acc_m);
            acc_m = fmaf(m_hi[0], bf16_lo_to_f32(wv_m[2]), acc_m);
            acc_m = fmaf(m_hi[1], bf16_hi_to_f32(wv_m[2]), acc_m);
            acc_m = fmaf(m_hi[2], bf16_lo_to_f32(wv_m[3]), acc_m);
            acc_m = fmaf(m_hi[3], bf16_hi_to_f32(wv_m[3]), acc_m);
        }
    } else {
        for (u32 d = lane; d < D; d += 32u) {
            acc_h = fmaf(s_h[d], bf16_to_f32(w_h[d]), acc_h);
            acc_m = fmaf(s_m[d], bf16_to_f32(w_m[d]), acc_m);
        }
    }

    acc_h = warp_reduce_sum(acc_h);
    acc_m = warp_reduce_sum(acc_m);
    if (lane == 0u) {
        gl_ptr[r] = acc_h * inv_rms_h + acc_m * inv_rms_m;
    }
}

// Block: (128, 1, 1) = 4 Wave32 warps x 4 sub-warps(8 lanes)/warp = 16 output dims/block.
// Grid:  ((D + 15) / 16, n_gates, 1), where n_gates in {1, 3}. Supports R <= 128.
extern "C" __global__ void msg_gate_mix_t1(
    const float* __restrict__ h0, const float* __restrict__ m0, const float* __restrict__ gl0,
    const u16* __restrict__ fw0, const u16* __restrict__ gw0, float* __restrict__ out0,
    const float* __restrict__ h1, const float* __restrict__ m1, const float* __restrict__ gl1,
    const u16* __restrict__ fw1, const u16* __restrict__ gw1, float* __restrict__ out1,
    const float* __restrict__ h2, const float* __restrict__ m2, const float* __restrict__ gl2,
    const u16* __restrict__ fw2, const u16* __restrict__ gw2, float* __restrict__ out2,
    u32 D,
    u32 R
) {
    const u32 g = blockIdx.y;
    const u32 b = blockIdx.z;
    const float* h_ptr  = ((g == 0u) ? h0 : ((g == 1u) ? h1 : h2)) + (u64)b * D;
    const float* m_ptr  = ((g == 0u) ? m0 : ((g == 1u) ? m1 : m2)) + (u64)b * D;
    const float* gl_ptr = ((g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2)) + (u64)b * R;
    const u16* fw_ptr   = (g == 0u) ? fw0 : ((g == 1u) ? fw1 : fw2);
    const u16* gw_ptr   = (g == 0u) ? gw0 : ((g == 1u) ? gw1 : gw2);
    float* out_ptr      = ((g == 0u) ? out0 : ((g == 1u) ? out1 : out2)) + (u64)b * D;

    __shared__ __align__(16) float s_gl[128];
    for (u32 r = threadIdx.x; r < R; r += 128u) {
        s_gl[r] = gl_ptr[r];
    }
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 sub_id = lane >> 3;
    const u32 sub_lane = lane & 7u;
    const u32 d = blockIdx.x * 16u + wid * 4u + sub_id;
    if (d >= D) return;

    const u16* fw_row = fw_ptr + (u64)d * R;
    const u16* gw_row = gw_ptr + (u64)d * R;

    float f_raw = 0.0f;
    float g_raw = 0.0f;
    if (((R & 7u) == 0u) && ((((u64)fw_row) & 15ULL) == 0ULL) && ((((u64)gw_row) & 15ULL) == 0ULL)) {
        const u32x4* fw4 = reinterpret_cast<const u32x4*>(fw_row);
        const u32x4* gw4 = reinterpret_cast<const u32x4*>(gw_row);
        const f32x4* gl4 = reinterpret_cast<const f32x4*>(s_gl);
        const u32 n8 = R >> 3;
        for (u32 v = sub_lane; v < n8; v += 8u) {
            u32x4 fv = fw4[v];
            u32x4 gv = gw4[v];
            f32x4 g_lo = gl4[v << 1];
            f32x4 g_hi = gl4[(v << 1) | 1u];

            f_raw = fmaf(g_lo[0], bf16_lo_to_f32(fv[0]), f_raw);
            f_raw = fmaf(g_lo[1], bf16_hi_to_f32(fv[0]), f_raw);
            f_raw = fmaf(g_lo[2], bf16_lo_to_f32(fv[1]), f_raw);
            f_raw = fmaf(g_lo[3], bf16_hi_to_f32(fv[1]), f_raw);
            f_raw = fmaf(g_hi[0], bf16_lo_to_f32(fv[2]), f_raw);
            f_raw = fmaf(g_hi[1], bf16_hi_to_f32(fv[2]), f_raw);
            f_raw = fmaf(g_hi[2], bf16_lo_to_f32(fv[3]), f_raw);
            f_raw = fmaf(g_hi[3], bf16_hi_to_f32(fv[3]), f_raw);

            g_raw = fmaf(g_lo[0], bf16_lo_to_f32(gv[0]), g_raw);
            g_raw = fmaf(g_lo[1], bf16_hi_to_f32(gv[0]), g_raw);
            g_raw = fmaf(g_lo[2], bf16_lo_to_f32(gv[1]), g_raw);
            g_raw = fmaf(g_lo[3], bf16_hi_to_f32(gv[1]), g_raw);
            g_raw = fmaf(g_hi[0], bf16_lo_to_f32(gv[2]), g_raw);
            g_raw = fmaf(g_hi[1], bf16_hi_to_f32(gv[2]), g_raw);
            g_raw = fmaf(g_hi[2], bf16_lo_to_f32(gv[3]), g_raw);
            g_raw = fmaf(g_hi[3], bf16_hi_to_f32(gv[3]), g_raw);
        }
    } else {
        for (u32 r = sub_lane; r < R; r += 8u) {
            float glv = s_gl[r];
            f_raw = fmaf(glv, bf16_to_f32(fw_row[r]), f_raw);
            g_raw = fmaf(glv, bf16_to_f32(gw_row[r]), g_raw);
        }
    }

    f_raw += __shfl_xor(f_raw, 4, 32);
    f_raw += __shfl_xor(f_raw, 2, 32);
    f_raw += __shfl_xor(f_raw, 1, 32);
    g_raw += __shfl_xor(g_raw, 4, 32);
    g_raw += __shfl_xor(g_raw, 2, 32);
    g_raw += __shfl_xor(g_raw, 1, 32);

    if (sub_lane == 0u) {
        float f_gate = tanhf(f_raw);
        float g_gate = tanhf(g_raw);
        out_ptr[d] = (1.0f - f_gate) * h_ptr[d] + g_gate * m_ptr[d];
    }
}

// True Batched B <= 8 Weight-Sharing + Zero-Copy Strided MessageGate Down Projection.
// Reads down_w ONCE across all B sequences (saves 3x DRAM traffic at B=4!) and reads
// strided h_ptr (stride h_stride_d) & m_ptr (stride m_stride_d) directly (eliminates extractQSlice!).
// Static LDS: 192 bytes (vs 32 KiB in msg_gate_down_t1 -> full occupancy!).
// Block: (64, 1, 1) = 2 Wave32 warps (1 rank row/warp). Grid: ((R + 1) / 2, n_gates, 1).
extern "C" __global__ __launch_bounds__(64) void msg_gate_down_b(
    const float* __restrict__ h0, const float* __restrict__ m0, const u16* __restrict__ dw0, float* __restrict__ gl0,
    const float* __restrict__ h1, const float* __restrict__ m1, const u16* __restrict__ dw1, float* __restrict__ gl1,
    const float* __restrict__ h2, const float* __restrict__ m2, const u16* __restrict__ dw2, float* __restrict__ gl2,
    u32 B,
    u32 h_stride_d,
    u32 m_stride_d,
    u32 D,
    u32 R,
    float eps
) {
    const u32 g = blockIdx.y;
    const float* h_base = (g == 0u) ? h0 : ((g == 1u) ? h1 : h2);
    const float* m_base = (g == 0u) ? m0 : ((g == 1u) ? m1 : m2);
    const u16* dw_ptr   = (g == 0u) ? dw0 : ((g == 1u) ? dw1 : dw2);
    float* gl_base      = (g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2);

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;

    __shared__ float sh_sq_h[2][8];
    __shared__ float sh_sq_m[2][8];
    __shared__ float sh_inv_h[8];
    __shared__ float sh_inv_m[8];

    const bool vec4_ok = ((D & 3u) == 0u) && ((h_stride_d & 3u) == 0u) && ((m_stride_d & 3u) == 0u) &&
                         ((((u64)h_base) & 15ULL) == 0ULL) && ((((u64)m_base) & 15ULL) == 0ULL);

    if (vec4_ok) {
        const u32 n4 = D >> 2;
        const u32 hs4 = h_stride_d >> 2;
        const u32 ms4 = m_stride_d >> 2;
        const f32x4* h4_all = reinterpret_cast<const f32x4*>(h_base);
        const f32x4* m4_all = reinterpret_cast<const f32x4*>(m_base);
        for (u32 b = 0u; b < B; ++b) {
            const f32x4* h4 = h4_all + (u64)b * hs4;
            const f32x4* m4 = m4_all + (u64)b * ms4;
            float sq_h = 0.0f;
            float sq_m = 0.0f;
            for (u32 i = tid; i < n4; i += 64u) {
                const f32x4 hv = h4[i];
                const f32x4 mv = m4[i];
                sq_h = fmaf(hv[0], hv[0], sq_h); sq_h = fmaf(hv[1], hv[1], sq_h);
                sq_h = fmaf(hv[2], hv[2], sq_h); sq_h = fmaf(hv[3], hv[3], sq_h);
                sq_m = fmaf(mv[0], mv[0], sq_m); sq_m = fmaf(mv[1], mv[1], sq_m);
                sq_m = fmaf(mv[2], mv[2], sq_m); sq_m = fmaf(mv[3], mv[3], sq_m);
            }
            sq_h = warp_reduce_sum(sq_h);
            sq_m = warp_reduce_sum(sq_m);
            if (lane == 0u) {
                sh_sq_h[wid][b] = sq_h;
                sh_sq_m[wid][b] = sq_m;
            }
        }
    } else {
        for (u32 b = 0u; b < B; ++b) {
            const float* hp = h_base + (u64)b * h_stride_d;
            const float* mp = m_base + (u64)b * m_stride_d;
            float sq_h = 0.0f;
            float sq_m = 0.0f;
            for (u32 d = tid; d < D; d += 64u) {
                const float hv = hp[d];
                const float mv = mp[d];
                sq_h = fmaf(hv, hv, sq_h);
                sq_m = fmaf(mv, mv, sq_m);
            }
            sq_h = warp_reduce_sum(sq_h);
            sq_m = warp_reduce_sum(sq_m);
            if (lane == 0u) {
                sh_sq_h[wid][b] = sq_h;
                sh_sq_m[wid][b] = sq_m;
            }
        }
    }
    __syncthreads();

    if (tid < B) {
        const float inv_D = 1.0f / (float)D;
        sh_inv_h[tid] = rsqrtf((sh_sq_h[0][tid] + sh_sq_h[1][tid]) * inv_D + eps);
        sh_inv_m[tid] = rsqrtf((sh_sq_m[0][tid] + sh_sq_m[1][tid]) * inv_D + eps);
    }
    __syncthreads();

    const u32 r = blockIdx.x * 2u + wid;
    if (r >= R) return;

    const u16* w_h = dw_ptr + (u64)r * (2u * D);
    const u16* w_m = w_h + D;

    if (vec4_ok && ((D & 7u) == 0u) && ((((u64)w_h) & 15ULL) == 0ULL)) {
        const u32x4* wh4 = reinterpret_cast<const u32x4*>(w_h);
        const u32x4* wm4 = reinterpret_cast<const u32x4*>(w_m);
        const f32x4* h4_all = reinterpret_cast<const f32x4*>(h_base);
        const f32x4* m4_all = reinterpret_cast<const f32x4*>(m_base);
        const u32 hs4 = h_stride_d >> 2;
        const u32 ms4 = m_stride_d >> 2;
        const u32 n8 = D >> 3;

        if (B == 4u) {
            float ah0 = 0.0f, ah1 = 0.0f, ah2 = 0.0f, ah3 = 0.0f;
            float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
            if (lane < n8) {
                u32x4 wvh_cur = wh4[lane];
                u32x4 wvm_cur = wm4[lane];
                for (u32 v = lane; v < n8; v += 32u) {
                    const u32 vn = v + 32u;
                    u32x4 wvh_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wvm_nxt = {0u, 0u, 0u, 0u};
                    if (vn < n8) {
                        wvh_nxt = wh4[vn];
                        wvm_nxt = wm4[vn];
                    }
                    const float wh0 = bf16_lo_to_f32(wvh_cur[0]), wh1 = bf16_hi_to_f32(wvh_cur[0]);
                    const float wh2 = bf16_lo_to_f32(wvh_cur[1]), wh3 = bf16_hi_to_f32(wvh_cur[1]);
                    const float wh4f = bf16_lo_to_f32(wvh_cur[2]), wh5 = bf16_hi_to_f32(wvh_cur[2]);
                    const float wh6 = bf16_lo_to_f32(wvh_cur[3]), wh7 = bf16_hi_to_f32(wvh_cur[3]);

                    const float wm0 = bf16_lo_to_f32(wvm_cur[0]), wm1 = bf16_hi_to_f32(wvm_cur[0]);
                    const float wm2 = bf16_lo_to_f32(wvm_cur[1]), wm3 = bf16_hi_to_f32(wvm_cur[1]);
                    const float wm4f = bf16_lo_to_f32(wvm_cur[2]), wm5 = bf16_hi_to_f32(wvm_cur[2]);
                    const float wm6 = bf16_lo_to_f32(wvm_cur[3]), wm7 = bf16_hi_to_f32(wvm_cur[3]);

                    const u32 idx_lo = v << 1;
                    const u32 idx_hi = idx_lo | 1u;
                    #define MGD_ACC_B(B_IDX, AH, AM) do { \
                        const f32x4 hlo = h4_all[(u64)(B_IDX) * hs4 + idx_lo]; \
                        const f32x4 hhi = h4_all[(u64)(B_IDX) * hs4 + idx_hi]; \
                        const f32x4 mlo = m4_all[(u64)(B_IDX) * ms4 + idx_lo]; \
                        const f32x4 mhi = m4_all[(u64)(B_IDX) * ms4 + idx_hi]; \
                        AH = fmaf(hlo[0], wh0, AH); AH = fmaf(hlo[1], wh1, AH); \
                        AH = fmaf(hlo[2], wh2, AH); AH = fmaf(hlo[3], wh3, AH); \
                        AH = fmaf(hhi[0], wh4f, AH); AH = fmaf(hhi[1], wh5, AH); \
                        AH = fmaf(hhi[2], wh6, AH); AH = fmaf(hhi[3], wh7, AH); \
                        AM = fmaf(mlo[0], wm0, AM); AM = fmaf(mlo[1], wm1, AM); \
                        AM = fmaf(mlo[2], wm2, AM); AM = fmaf(mlo[3], wm3, AM); \
                        AM = fmaf(mhi[0], wm4f, AM); AM = fmaf(mhi[1], wm5, AM); \
                        AM = fmaf(mhi[2], wm6, AM); AM = fmaf(mhi[3], wm7, AM); \
                    } while (0)
                    MGD_ACC_B(0u, ah0, am0);
                    MGD_ACC_B(1u, ah1, am1);
                    MGD_ACC_B(2u, ah2, am2);
                    MGD_ACC_B(3u, ah3, am3);
                    #undef MGD_ACC_B

                    wvh_cur = wvh_nxt;
                    wvm_cur = wvm_nxt;
                }
            }
            ah0 = warp_reduce_sum(ah0); am0 = warp_reduce_sum(am0);
            ah1 = warp_reduce_sum(ah1); am1 = warp_reduce_sum(am1);
            ah2 = warp_reduce_sum(ah2); am2 = warp_reduce_sum(am2);
            ah3 = warp_reduce_sum(ah3); am3 = warp_reduce_sum(am3);
            if (lane == 0u) {
                gl_base[(u64)0 * R + r] = ah0 * sh_inv_h[0] + am0 * sh_inv_m[0];
                gl_base[(u64)1 * R + r] = ah1 * sh_inv_h[1] + am1 * sh_inv_m[1];
                gl_base[(u64)2 * R + r] = ah2 * sh_inv_h[2] + am2 * sh_inv_m[2];
                gl_base[(u64)3 * R + r] = ah3 * sh_inv_h[3] + am3 * sh_inv_m[3];
            }
            return;
        }

        float ah[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float am[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 v = lane; v < n8; v += 32u) {
            const u32x4 wvh = wh4[v];
            const u32x4 wvm = wm4[v];
            const float wh0 = bf16_lo_to_f32(wvh[0]), wh1 = bf16_hi_to_f32(wvh[0]);
            const float wh2 = bf16_lo_to_f32(wvh[1]), wh3 = bf16_hi_to_f32(wvh[1]);
            const float wh4f = bf16_lo_to_f32(wvh[2]), wh5 = bf16_hi_to_f32(wvh[2]);
            const float wh6 = bf16_lo_to_f32(wvh[3]), wh7 = bf16_hi_to_f32(wvh[3]);
            const float wm0 = bf16_lo_to_f32(wvm[0]), wm1 = bf16_hi_to_f32(wvm[0]);
            const float wm2 = bf16_lo_to_f32(wvm[1]), wm3 = bf16_hi_to_f32(wvm[1]);
            const float wm4f = bf16_lo_to_f32(wvm[2]), wm5 = bf16_hi_to_f32(wvm[2]);
            const float wm6 = bf16_lo_to_f32(wvm[3]), wm7 = bf16_hi_to_f32(wvm[3]);
            const u32 idx_lo = v << 1;
            const u32 idx_hi = idx_lo | 1u;
            for (u32 b = 0u; b < B; ++b) {
                const f32x4 hlo = h4_all[(u64)b * hs4 + idx_lo];
                const f32x4 hhi = h4_all[(u64)b * hs4 + idx_hi];
                const f32x4 mlo = m4_all[(u64)b * ms4 + idx_lo];
                const f32x4 mhi = m4_all[(u64)b * ms4 + idx_hi];
                ah[b] = fmaf(hlo[0], wh0, ah[b]); ah[b] = fmaf(hlo[1], wh1, ah[b]);
                ah[b] = fmaf(hlo[2], wh2, ah[b]); ah[b] = fmaf(hlo[3], wh3, ah[b]);
                ah[b] = fmaf(hhi[0], wh4f, ah[b]); ah[b] = fmaf(hhi[1], wh5, ah[b]);
                ah[b] = fmaf(hhi[2], wh6, ah[b]); ah[b] = fmaf(hhi[3], wh7, ah[b]);
                am[b] = fmaf(mlo[0], wm0, am[b]); am[b] = fmaf(mlo[1], wm1, am[b]);
                am[b] = fmaf(mlo[2], wm2, am[b]); am[b] = fmaf(mlo[3], wm3, am[b]);
                am[b] = fmaf(mhi[0], wm4f, am[b]); am[b] = fmaf(mhi[1], wm5, am[b]);
                am[b] = fmaf(mhi[2], wm6, am[b]); am[b] = fmaf(mhi[3], wm7, am[b]);
            }
        }
        for (u32 b = 0u; b < B; ++b) {
            const float ah_s = warp_reduce_sum(ah[b]);
            const float am_s = warp_reduce_sum(am[b]);
            if (lane == 0u) {
                gl_base[(u64)b * R + r] = ah_s * sh_inv_h[b] + am_s * sh_inv_m[b];
            }
        }
        return;
    }

    float ah[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float am[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 d = lane; d < D; d += 32u) {
        const float wh = bf16_to_f32(w_h[d]);
        const float wm = bf16_to_f32(w_m[d]);
        for (u32 b = 0u; b < B; ++b) {
            ah[b] = fmaf(h_base[(u64)b * h_stride_d + d], wh, ah[b]);
            am[b] = fmaf(m_base[(u64)b * m_stride_d + d], wm, am[b]);
        }
    }
    for (u32 b = 0u; b < B; ++b) {
        const float ah_s = warp_reduce_sum(ah[b]);
        const float am_s = warp_reduce_sum(am[b]);
        if (lane == 0u) {
            gl_base[(u64)b * R + r] = ah_s * sh_inv_h[b] + am_s * sh_inv_m[b];
        }
    }
}

// True Batched B <= 8 Weight-Sharing + Zero-Copy Strided MessageGate Up-Mix.
// Reads forget_w & gain_w ONCE across all B sequences (saves 3x DRAM traffic at B=4!)
// and reads strided h_ptr & m_ptr directly (eliminates extractQSlice!).
// Static LDS: 4 KiB (<= 16 KiB -> full occupancy!).
// Block: (128, 1, 1) = 4 Wave32 warps x 4 sub-warps(8 lanes)/warp = 16 dims/block.
// Grid: ((D + 15) / 16, n_gates, 1).
extern "C" __global__ __launch_bounds__(128) void msg_gate_mix_b(
    const float* __restrict__ h0, const float* __restrict__ m0, const float* __restrict__ gl0,
    const u16* __restrict__ fw0, const u16* __restrict__ gw0, float* __restrict__ out0,
    const float* __restrict__ h1, const float* __restrict__ m1, const float* __restrict__ gl1,
    const u16* __restrict__ fw1, const u16* __restrict__ gw1, float* __restrict__ out1,
    const float* __restrict__ h2, const float* __restrict__ m2, const float* __restrict__ gl2,
    const u16* __restrict__ fw2, const u16* __restrict__ gw2, float* __restrict__ out2,
    u32 B,
    u32 h_stride_d,
    u32 m_stride_d,
    u32 D,
    u32 R
) {
    const u32 g = blockIdx.y;
    const float* h_base  = (g == 0u) ? h0 : ((g == 1u) ? h1 : h2);
    const float* m_base  = (g == 0u) ? m0 : ((g == 1u) ? m1 : m2);
    const float* gl_base = (g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2);
    const u16* fw_ptr    = (g == 0u) ? fw0 : ((g == 1u) ? fw1 : fw2);
    const u16* gw_ptr    = (g == 0u) ? gw0 : ((g == 1u) ? gw1 : gw2);
    float* out_base      = (g == 0u) ? out0 : ((g == 1u) ? out1 : out2);

    __shared__ __align__(16) float s_gl[8][128];
    const u32 total_gl = B * R;
    for (u32 idx = threadIdx.x; idx < total_gl; idx += 128u) {
        const u32 b = idx / R;
        const u32 r = idx - b * R;
        s_gl[b][r] = gl_base[idx];
    }
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 sub_id = lane >> 3;
    const u32 sub_lane = lane & 7u;
    const u32 d = blockIdx.x * 16u + wid * 4u + sub_id;
    if (d >= D) return;

    const u16* fw_row = fw_ptr + (u64)d * R;
    const u16* gw_row = gw_ptr + (u64)d * R;

    if (((R & 7u) == 0u) && ((((u64)fw_row) & 15ULL) == 0ULL) && ((((u64)gw_row) & 15ULL) == 0ULL)) {
        const u32x4* fw4 = reinterpret_cast<const u32x4*>(fw_row);
        const u32x4* gw4 = reinterpret_cast<const u32x4*>(gw_row);
        const u32 n8 = R >> 3;

        if (B == 4u) {
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            for (u32 v = sub_lane; v < n8; v += 8u) {
                const u32x4 fv = fw4[v];
                const u32x4 gv = gw4[v];
                const float fw0f = bf16_lo_to_f32(fv[0]), fw1f = bf16_hi_to_f32(fv[0]);
                const float fw2f = bf16_lo_to_f32(fv[1]), fw3f = bf16_hi_to_f32(fv[1]);
                const float fw4f = bf16_lo_to_f32(fv[2]), fw5f = bf16_hi_to_f32(fv[2]);
                const float fw6f = bf16_lo_to_f32(fv[3]), fw7f = bf16_hi_to_f32(fv[3]);
                const float gw0f = bf16_lo_to_f32(gv[0]), gw1f = bf16_hi_to_f32(gv[0]);
                const float gw2f = bf16_lo_to_f32(gv[1]), gw3f = bf16_hi_to_f32(gv[1]);
                const float gw4f = bf16_lo_to_f32(gv[2]), gw5f = bf16_hi_to_f32(gv[2]);
                const float gw6f = bf16_lo_to_f32(gv[3]), gw7f = bf16_hi_to_f32(gv[3]);

                const u32 r_base = v << 3;
                #define MGM_ACC_B(B_IDX, FA, GA) do { \
                    const f32x4 glo = *reinterpret_cast<const f32x4*>(&s_gl[B_IDX][r_base]); \
                    const f32x4 ghi = *reinterpret_cast<const f32x4*>(&s_gl[B_IDX][r_base + 4u]); \
                    FA = fmaf(glo[0], fw0f, FA); FA = fmaf(glo[1], fw1f, FA); \
                    FA = fmaf(glo[2], fw2f, FA); FA = fmaf(glo[3], fw3f, FA); \
                    FA = fmaf(ghi[0], fw4f, FA); FA = fmaf(ghi[1], fw5f, FA); \
                    FA = fmaf(ghi[2], fw6f, FA); FA = fmaf(ghi[3], fw7f, FA); \
                    GA = fmaf(glo[0], gw0f, GA); GA = fmaf(glo[1], gw1f, GA); \
                    GA = fmaf(glo[2], gw2f, GA); GA = fmaf(glo[3], gw3f, GA); \
                    GA = fmaf(ghi[0], gw4f, GA); GA = fmaf(ghi[1], gw5f, GA); \
                    GA = fmaf(ghi[2], gw6f, GA); GA = fmaf(ghi[3], gw7f, GA); \
                } while (0)
                MGM_ACC_B(0u, f0, g0);
                MGM_ACC_B(1u, f1, g1);
                MGM_ACC_B(2u, f2, g2);
                MGM_ACC_B(3u, f3, g3);
                #undef MGM_ACC_B
            }
            #define MGM_REDUCE_8(X) do { X += __shfl_xor(X, 4, 32); X += __shfl_xor(X, 2, 32); X += __shfl_xor(X, 1, 32); } while (0)
            MGM_REDUCE_8(f0); MGM_REDUCE_8(g0);
            MGM_REDUCE_8(f1); MGM_REDUCE_8(g1);
            MGM_REDUCE_8(f2); MGM_REDUCE_8(g2);
            MGM_REDUCE_8(f3); MGM_REDUCE_8(g3);
            #undef MGM_REDUCE_8
            if (sub_lane == 0u) {
                out_base[(u64)0 * D + d] = (1.0f - tanhf(f0)) * h_base[(u64)0 * h_stride_d + d] + tanhf(g0) * m_base[(u64)0 * m_stride_d + d];
                out_base[(u64)1 * D + d] = (1.0f - tanhf(f1)) * h_base[(u64)1 * h_stride_d + d] + tanhf(g1) * m_base[(u64)1 * m_stride_d + d];
                out_base[(u64)2 * D + d] = (1.0f - tanhf(f2)) * h_base[(u64)2 * h_stride_d + d] + tanhf(g2) * m_base[(u64)2 * m_stride_d + d];
                out_base[(u64)3 * D + d] = (1.0f - tanhf(f3)) * h_base[(u64)3 * h_stride_d + d] + tanhf(g3) * m_base[(u64)3 * m_stride_d + d];
            }
            return;
        }

        float f_raw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float g_raw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (u32 v = sub_lane; v < n8; v += 8u) {
            const u32x4 fv = fw4[v];
            const u32x4 gv = gw4[v];
            const float fw0f = bf16_lo_to_f32(fv[0]), fw1f = bf16_hi_to_f32(fv[0]);
            const float fw2f = bf16_lo_to_f32(fv[1]), fw3f = bf16_hi_to_f32(fv[1]);
            const float fw4f = bf16_lo_to_f32(fv[2]), fw5f = bf16_hi_to_f32(fv[2]);
            const float fw6f = bf16_lo_to_f32(fv[3]), fw7f = bf16_hi_to_f32(fv[3]);
            const float gw0f = bf16_lo_to_f32(gv[0]), gw1f = bf16_hi_to_f32(gv[0]);
            const float gw2f = bf16_lo_to_f32(gv[1]), gw3f = bf16_hi_to_f32(gv[1]);
            const float gw4f = bf16_lo_to_f32(gv[2]), gw5f = bf16_hi_to_f32(gv[2]);
            const float gw6f = bf16_lo_to_f32(gv[3]), gw7f = bf16_hi_to_f32(gv[3]);
            const u32 r_base = v << 3;
            for (u32 b = 0u; b < B; ++b) {
                const f32x4 glo = *reinterpret_cast<const f32x4*>(&s_gl[b][r_base]);
                const f32x4 ghi = *reinterpret_cast<const f32x4*>(&s_gl[b][r_base + 4u]);
                f_raw[b] = fmaf(glo[0], fw0f, f_raw[b]); f_raw[b] = fmaf(glo[1], fw1f, f_raw[b]);
                f_raw[b] = fmaf(glo[2], fw2f, f_raw[b]); f_raw[b] = fmaf(glo[3], fw3f, f_raw[b]);
                f_raw[b] = fmaf(ghi[0], fw4f, f_raw[b]); f_raw[b] = fmaf(ghi[1], fw5f, f_raw[b]);
                f_raw[b] = fmaf(ghi[2], fw6f, f_raw[b]); f_raw[b] = fmaf(ghi[3], fw7f, f_raw[b]);
                g_raw[b] = fmaf(glo[0], gw0f, g_raw[b]); g_raw[b] = fmaf(glo[1], gw1f, g_raw[b]);
                g_raw[b] = fmaf(glo[2], gw2f, g_raw[b]); g_raw[b] = fmaf(glo[3], gw3f, g_raw[b]);
                g_raw[b] = fmaf(ghi[0], gw4f, g_raw[b]); g_raw[b] = fmaf(ghi[1], gw5f, g_raw[b]);
                g_raw[b] = fmaf(ghi[2], gw6f, g_raw[b]); g_raw[b] = fmaf(ghi[3], gw7f, g_raw[b]);
            }
        }
        for (u32 b = 0u; b < B; ++b) {
            float fr = f_raw[b];
            float gr = g_raw[b];
            fr += __shfl_xor(fr, 4, 32); fr += __shfl_xor(fr, 2, 32); fr += __shfl_xor(fr, 1, 32);
            gr += __shfl_xor(gr, 4, 32); gr += __shfl_xor(gr, 2, 32); gr += __shfl_xor(gr, 1, 32);
            if (sub_lane == 0u) {
                out_base[(u64)b * D + d] = (1.0f - tanhf(fr)) * h_base[(u64)b * h_stride_d + d] + tanhf(gr) * m_base[(u64)b * m_stride_d + d];
            }
        }
        return;
    }

    float f_raw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float g_raw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 r = sub_lane; r < R; r += 8u) {
        const float fw = bf16_to_f32(fw_row[r]);
        const float gw = bf16_to_f32(gw_row[r]);
        for (u32 b = 0u; b < B; ++b) {
            const float glv = s_gl[b][r];
            f_raw[b] = fmaf(glv, fw, f_raw[b]);
            g_raw[b] = fmaf(glv, gw, g_raw[b]);
        }
    }
    for (u32 b = 0u; b < B; ++b) {
        float fr = f_raw[b];
        float gr = g_raw[b];
        fr += __shfl_xor(fr, 4, 32); fr += __shfl_xor(fr, 2, 32); fr += __shfl_xor(fr, 1, 32);
        gr += __shfl_xor(gr, 4, 32); gr += __shfl_xor(gr, 2, 32); gr += __shfl_xor(gr, 1, 32);
        if (sub_lane == 0u) {
            out_base[(u64)b * D + d] = (1.0f - tanhf(fr)) * h_base[(u64)b * h_stride_d + d] + tanhf(gr) * m_base[(u64)b * m_stride_d + d];
        }
    }
}

// Parallel-warp f32x4 T=1 BlockAttnRes (S = N_blocks + 1 <= 16, Q <= 4, D <= 4096)
// If y_bf16_0 != nullptr (Q in {1, 3}), fuses fp32ToBf16 + weighted RMSNorm directly to BF16.
// Block: (256, 1, 1), Grid: (1, 1, 1).
extern "C" __global__ void block_attn_res_t1(
    const float* __restrict__ block_states,  // [N_blocks, D] FP32 (nullable if N_blocks == 0)
    const float* __restrict__ partial_state, // [D] FP32
    const float* __restrict__ queries,       // [Q, D] FP32
    float* __restrict__ out_f32,             // [Q, D] FP32 (used when y_bf16_0 == nullptr)
    const u16* __restrict__ w_bf16_0,
    const u16* __restrict__ w_bf16_1,
    const u16* __restrict__ w_bf16_2,
    u16* __restrict__ y_bf16_0,
    u16* __restrict__ y_bf16_1,
    u16* __restrict__ y_bf16_2,
    u32 N_blocks,
    u32 Q,
    u32 D,
    float eps
) {
    const u32 b = blockIdx.y;
    if (b != 0u) {
        if (block_states != nullptr) block_states += (u64)b * N_blocks * D;
        partial_state += (u64)b * D;
        if (out_f32 != nullptr) out_f32 += (u64)b * Q * D;
        if (y_bf16_0 != nullptr) y_bf16_0 += (u64)b * D;
        if (y_bf16_1 != nullptr) y_bf16_1 += (u64)b * D;
        if (y_bf16_2 != nullptr) y_bf16_2 += (u64)b * D;
    }
    const u32 S = N_blocks + 1u;
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const float inv_D = 1.0f / (float)D;
    const float scale = rsqrtf((float)D);

    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_w_eff[4][16];

    // Step 1: 8 warps process S blocks in parallel (single pass per s, zero inter-warp syncs)
    for (u32 s = wid; s < S; s += 8u) {
        const float* x_ptr = (s < N_blocks) ? (block_states + (u64)s * D) : partial_state;
        float sum_sq = 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;

        if (((D & 3u) == 0u) && ((((u64)x_ptr) & 15ULL) == 0ULL) && ((((u64)queries) & 15ULL) == 0ULL)) {
            const f32x4* x4 = reinterpret_cast<const f32x4*>(x_ptr);
            const f32x4* q4_0 = reinterpret_cast<const f32x4*>(queries);
            const f32x4* q4_1 = reinterpret_cast<const f32x4*>(queries + D);
            const f32x4* q4_2 = reinterpret_cast<const f32x4*>(queries + 2u * D);
            const f32x4* q4_3 = reinterpret_cast<const f32x4*>(queries + 3u * D);
            const u32 n4 = D >> 2;
            for (u32 i = lane; i < n4; i += 32u) {
                f32x4 xv = x4[i];
                sum_sq = fmaf(xv[0], xv[0], sum_sq);
                sum_sq = fmaf(xv[1], xv[1], sum_sq);
                sum_sq = fmaf(xv[2], xv[2], sum_sq);
                sum_sq = fmaf(xv[3], xv[3], sum_sq);
                f32x4 qv0 = q4_0[i];
                dot0 = fmaf(qv0[0], xv[0], dot0);
                dot0 = fmaf(qv0[1], xv[1], dot0);
                dot0 = fmaf(qv0[2], xv[2], dot0);
                dot0 = fmaf(qv0[3], xv[3], dot0);
                if (Q > 1u) {
                    f32x4 qv1 = q4_1[i];
                    dot1 = fmaf(qv1[0], xv[0], dot1);
                    dot1 = fmaf(qv1[1], xv[1], dot1);
                    dot1 = fmaf(qv1[2], xv[2], dot1);
                    dot1 = fmaf(qv1[3], xv[3], dot1);
                }
                if (Q > 2u) {
                    f32x4 qv2 = q4_2[i];
                    dot2 = fmaf(qv2[0], xv[0], dot2);
                    dot2 = fmaf(qv2[1], xv[1], dot2);
                    dot2 = fmaf(qv2[2], xv[2], dot2);
                    dot2 = fmaf(qv2[3], xv[3], dot2);
                }
                if (Q > 3u) {
                    f32x4 qv3 = q4_3[i];
                    dot3 = fmaf(qv3[0], xv[0], dot3);
                    dot3 = fmaf(qv3[1], xv[1], dot3);
                    dot3 = fmaf(qv3[2], xv[2], dot3);
                    dot3 = fmaf(qv3[3], xv[3], dot3);
                }
            }
        } else {
            for (u32 d = lane; d < D; d += 32u) {
                float xv = x_ptr[d];
                sum_sq = fmaf(xv, xv, sum_sq);
                dot0 = fmaf(queries[d], xv, dot0);
                if (Q > 1u) dot1 = fmaf(queries[D + d], xv, dot1);
                if (Q > 2u) dot2 = fmaf(queries[2u * D + d], xv, dot2);
                if (Q > 3u) dot3 = fmaf(queries[3u * D + d], xv, dot3);
            }
        }

        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq * inv_D + eps);
        float inv_rms_scale = inv_rms * scale;
        dot0 = warp_reduce_sum(dot0);
        if (Q > 1u) dot1 = warp_reduce_sum(dot1);
        if (Q > 2u) dot2 = warp_reduce_sum(dot2);
        if (Q > 3u) dot3 = warp_reduce_sum(dot3);

        if (lane == 0u) {
            sh_inv_rms[s] = inv_rms;
            sh_scores[0][s] = dot0 * inv_rms_scale;
            if (Q > 1u) sh_scores[1][s] = dot1 * inv_rms_scale;
            if (Q > 2u) sh_scores[2][s] = dot2 * inv_rms_scale;
            if (Q > 3u) sh_scores[3][s] = dot3 * inv_rms_scale;
        }
    }
    __syncthreads();

    // Step 2: Softmax over S for each q in parallel
    if (tid < Q) {
        const u32 q = tid;
        float m = -3.402823466e+38f;
        for (u32 s = 0u; s < S; ++s) {
            if (sh_scores[q][s] > m) m = sh_scores[q][s];
        }
        float probs[16];
        float sum_e = 0.0f;
        for (u32 s = 0u; s < S; ++s) {
            float e = expf(sh_scores[q][s] - m);
            probs[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (u32 s = 0u; s < S; ++s) {
            sh_w_eff[q][s] = (probs[s] * inv_e) * sh_inv_rms[s];
        }
    }
    __syncthreads();

    // Step 3A: Unfused FP32 output
    if (y_bf16_0 == nullptr) {
        if (((D & 3u) == 0u) && ((((u64)partial_state) & 15ULL) == 0ULL) &&
            ((((u64)out_f32) & 15ULL) == 0ULL) &&
            (N_blocks == 0u || ((((u64)block_states) & 15ULL) == 0ULL))) {
            const u32 n4 = D >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(out_f32);
            for (u32 i = tid; i < n4; i += 256u) {
                f32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
                for (u32 s = 0u; s < S; ++s) {
                    const f32x4* x4 = reinterpret_cast<const f32x4*>(
                        (s < N_blocks) ? (block_states + (u64)s * D) : partial_state
                    );
                    f32x4 xv = x4[i];
                    float w0 = sh_w_eff[0][s];
                    acc0[0] = fmaf(w0, xv[0], acc0[0]);
                    acc0[1] = fmaf(w0, xv[1], acc0[1]);
                    acc0[2] = fmaf(w0, xv[2], acc0[2]);
                    acc0[3] = fmaf(w0, xv[3], acc0[3]);
                    if (Q > 1u) {
                        float w1 = sh_w_eff[1][s];
                        acc1[0] = fmaf(w1, xv[0], acc1[0]);
                        acc1[1] = fmaf(w1, xv[1], acc1[1]);
                        acc1[2] = fmaf(w1, xv[2], acc1[2]);
                        acc1[3] = fmaf(w1, xv[3], acc1[3]);
                    }
                    if (Q > 2u) {
                        float w2 = sh_w_eff[2][s];
                        acc2[0] = fmaf(w2, xv[0], acc2[0]);
                        acc2[1] = fmaf(w2, xv[1], acc2[1]);
                        acc2[2] = fmaf(w2, xv[2], acc2[2]);
                        acc2[3] = fmaf(w2, xv[3], acc2[3]);
                    }
                    if (Q > 3u) {
                        float w3 = sh_w_eff[3][s];
                        acc3[0] = fmaf(w3, xv[0], acc3[0]);
                        acc3[1] = fmaf(w3, xv[1], acc3[1]);
                        acc3[2] = fmaf(w3, xv[2], acc3[2]);
                        acc3[3] = fmaf(w3, xv[3], acc3[3]);
                    }
                }
                out4[i] = acc0;
                if (Q > 1u) out4[n4 + i] = acc1;
                if (Q > 2u) out4[2u * n4 + i] = acc2;
                if (Q > 3u) out4[3u * n4 + i] = acc3;
            }
        } else {
            for (u32 d = tid; d < D; d += 256u) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (u32 s = 0u; s < S; ++s) {
                    const float* x_ptr = (s < N_blocks) ? (block_states + (u64)s * D) : partial_state;
                    float xv = x_ptr[d];
                    acc0 = fmaf(sh_w_eff[0][s], xv, acc0);
                    if (Q > 1u) acc1 = fmaf(sh_w_eff[1][s], xv, acc1);
                    if (Q > 2u) acc2 = fmaf(sh_w_eff[2][s], xv, acc2);
                    if (Q > 3u) acc3 = fmaf(sh_w_eff[3][s], xv, acc3);
                }
                out_f32[d] = acc0;
                if (Q > 1u) out_f32[D + d] = acc1;
                if (Q > 2u) out_f32[2u * D + d] = acc2;
                if (Q > 3u) out_f32[3u * D + d] = acc3;
            }
        }
        return;
    }

    // Step 3B: Fused fp32ToBf16 + weighted RMSNorm -> BF16 (Q in {1, 3}, D <= 4096)
    float regs0[16], regs1[16], regs2[16];
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
    u32 idx = 0u;
    for (u32 d = tid; d < D; d += 256u, ++idx) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (u32 s = 0u; s < S; ++s) {
            const float* x_ptr = (s < N_blocks) ? (block_states + (u64)s * D) : partial_state;
            float xv = x_ptr[d];
            acc0 = fmaf(sh_w_eff[0][s], xv, acc0);
            if (Q > 1u) acc1 = fmaf(sh_w_eff[1][s], xv, acc1);
            if (Q > 2u) acc2 = fmaf(sh_w_eff[2][s], xv, acc2);
        }
        float v0 = bf16_to_f32(f32_to_bf16(acc0));
        regs0[idx] = v0;
        sq0 = fmaf(v0, v0, sq0);
        if (Q > 1u) {
            float v1 = bf16_to_f32(f32_to_bf16(acc1));
            regs1[idx] = v1;
            sq1 = fmaf(v1, v1, sq1);
        }
        if (Q > 2u) {
            float v2 = bf16_to_f32(f32_to_bf16(acc2));
            regs2[idx] = v2;
            sq2 = fmaf(v2, v2, sq2);
        }
    }

    __shared__ float sh_sq[3][8];
    sq0 = warp_reduce_sum(sq0);
    if (Q > 1u) sq1 = warp_reduce_sum(sq1);
    if (Q > 2u) sq2 = warp_reduce_sum(sq2);
    if (lane == 0u) {
        sh_sq[0][wid] = sq0;
        if (Q > 1u) sh_sq[1][wid] = sq1;
        if (Q > 2u) sh_sq[2][wid] = sq2;
    }
    __syncthreads();

    if (wid == 0u) {
        float t0 = warp_reduce_sum((lane < 8u) ? sh_sq[0][lane] : 0.0f);
        if (lane == 0u) sh_sq[0][0] = rsqrtf(t0 * inv_D + eps);
        if (Q > 1u) {
            float t1 = warp_reduce_sum((lane < 8u) ? sh_sq[1][lane] : 0.0f);
            if (lane == 0u) sh_sq[1][0] = rsqrtf(t1 * inv_D + eps);
        }
        if (Q > 2u) {
            float t2 = warp_reduce_sum((lane < 8u) ? sh_sq[2][lane] : 0.0f);
            if (lane == 0u) sh_sq[2][0] = rsqrtf(t2 * inv_D + eps);
        }
    }
    __syncthreads();

    const float ir0 = sh_sq[0][0];
    const float ir1 = (Q > 1u) ? sh_sq[1][0] : 0.0f;
    const float ir2 = (Q > 2u) ? sh_sq[2][0] : 0.0f;
    idx = 0u;
    for (u32 d = tid; d < D; d += 256u, ++idx) {
        float wf0 = (w_bf16_0 != nullptr) ? bf16_to_f32(w_bf16_0[d]) : 1.0f;
        y_bf16_0[d] = f32_to_bf16(regs0[idx] * ir0 * wf0);
        if (Q > 1u && y_bf16_1 != nullptr) {
            float wf1 = (w_bf16_1 != nullptr) ? bf16_to_f32(w_bf16_1[d]) : 1.0f;
            y_bf16_1[d] = f32_to_bf16(regs1[idx] * ir1 * wf1);
        }
        if (Q > 2u && y_bf16_2 != nullptr) {
            float wf2 = (w_bf16_2 != nullptr) ? bf16_to_f32(w_bf16_2[d]) : 1.0f;
            y_bf16_2[d] = f32_to_bf16(regs2[idx] * ir2 * wf2);
        }
    }
}

// ============================================================================
// 10. Dual-Block Parallel BlockAttnRes (Cross-Pass + Attn-Input in 1 Launch)
//     & Multi-Block Vectorized T=1 MoE Router GEMV + 1-Warp Top-K
// ============================================================================

// Block: (256, 1, 1), Grid: (2, 1, 1).
// blockIdx.x == 0: Cross-pass BlockAttnRes (Q0 <= 4) -> out0
// blockIdx.x == 1: Attn-input BlockAttnRes (Q1 <= 4) -> out1
extern "C" __global__ void block_attn_res_dual_t1(
    const float* __restrict__ blocks0,
    const float* __restrict__ partial0,
    const float* __restrict__ queries0,
    float* __restrict__ out0,
    u32 N_blocks0,
    u32 Q0,
    const float* __restrict__ blocks1,
    const float* __restrict__ partial1,
    const float* __restrict__ queries1,
    float* __restrict__ out1,
    u32 N_blocks1,
    u32 Q1,
    u32 D,
    float eps
) {
    const bool is_b0 = (blockIdx.x == 0u);
    const u32 b = blockIdx.y;
    const u32 N_blocks         = is_b0 ? N_blocks0 : N_blocks1;
    const u32 Q                = is_b0 ? Q0       : Q1;
    const float* block_states  = is_b0 ? blocks0  : blocks1;
    const float* partial_state = is_b0 ? partial0 : partial1;
    const float* queries       = is_b0 ? queries0 : queries1;
    float* out_f32             = is_b0 ? out0     : out1;
    if (b != 0u) {
        if (block_states != nullptr) block_states += (u64)b * N_blocks * D;
        partial_state += (u64)b * D;
        out_f32 += (u64)b * Q * D;
    }

    const u32 S = N_blocks + 1u;
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const float inv_D = 1.0f / (float)D;
    const float scale = rsqrtf((float)D);

    __shared__ float sh_inv_rms[16];
    __shared__ float sh_scores[4][16];
    __shared__ float sh_w_eff[4][16];

    for (u32 s = wid; s < S; s += 8u) {
        const float* x_ptr = (s < N_blocks) ? (block_states + (u64)s * D) : partial_state;
        float sum_sq = 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;

        if (((D & 3u) == 0u) && ((((u64)x_ptr) & 15ULL) == 0ULL) && ((((u64)queries) & 15ULL) == 0ULL)) {
            const f32x4* x4 = reinterpret_cast<const f32x4*>(x_ptr);
            const f32x4* q4_0 = reinterpret_cast<const f32x4*>(queries);
            const f32x4* q4_1 = reinterpret_cast<const f32x4*>(queries + D);
            const f32x4* q4_2 = reinterpret_cast<const f32x4*>(queries + 2u * D);
            const f32x4* q4_3 = reinterpret_cast<const f32x4*>(queries + 3u * D);
            const u32 n4 = D >> 2;
            for (u32 i = lane; i < n4; i += 32u) {
                f32x4 xv = x4[i];
                sum_sq = fmaf(xv[0], xv[0], sum_sq);
                sum_sq = fmaf(xv[1], xv[1], sum_sq);
                sum_sq = fmaf(xv[2], xv[2], sum_sq);
                sum_sq = fmaf(xv[3], xv[3], sum_sq);
                f32x4 qv0 = q4_0[i];
                dot0 = fmaf(qv0[0], xv[0], dot0);
                dot0 = fmaf(qv0[1], xv[1], dot0);
                dot0 = fmaf(qv0[2], xv[2], dot0);
                dot0 = fmaf(qv0[3], xv[3], dot0);
                if (Q > 1u) {
                    f32x4 qv1 = q4_1[i];
                    dot1 = fmaf(qv1[0], xv[0], dot1);
                    dot1 = fmaf(qv1[1], xv[1], dot1);
                    dot1 = fmaf(qv1[2], xv[2], dot1);
                    dot1 = fmaf(qv1[3], xv[3], dot1);
                }
                if (Q > 2u) {
                    f32x4 qv2 = q4_2[i];
                    dot2 = fmaf(qv2[0], xv[0], dot2);
                    dot2 = fmaf(qv2[1], xv[1], dot2);
                    dot2 = fmaf(qv2[2], xv[2], dot2);
                    dot2 = fmaf(qv2[3], xv[3], dot2);
                }
                if (Q > 3u) {
                    f32x4 qv3 = q4_3[i];
                    dot3 = fmaf(qv3[0], xv[0], dot3);
                    dot3 = fmaf(qv3[1], xv[1], dot3);
                    dot3 = fmaf(qv3[2], xv[2], dot3);
                    dot3 = fmaf(qv3[3], xv[3], dot3);
                }
            }
        } else {
            for (u32 d = lane; d < D; d += 32u) {
                float xv = x_ptr[d];
                sum_sq = fmaf(xv, xv, sum_sq);
                dot0 = fmaf(queries[d], xv, dot0);
                if (Q > 1u) dot1 = fmaf(queries[D + d], xv, dot1);
                if (Q > 2u) dot2 = fmaf(queries[2u * D + d], xv, dot2);
                if (Q > 3u) dot3 = fmaf(queries[3u * D + d], xv, dot3);
            }
        }

        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq * inv_D + eps);
        float inv_rms_scale = inv_rms * scale;
        dot0 = warp_reduce_sum(dot0);
        if (Q > 1u) dot1 = warp_reduce_sum(dot1);
        if (Q > 2u) dot2 = warp_reduce_sum(dot2);
        if (Q > 3u) dot3 = warp_reduce_sum(dot3);

        if (lane == 0u) {
            sh_inv_rms[s] = inv_rms;
            sh_scores[0][s] = dot0 * inv_rms_scale;
            if (Q > 1u) sh_scores[1][s] = dot1 * inv_rms_scale;
            if (Q > 2u) sh_scores[2][s] = dot2 * inv_rms_scale;
            if (Q > 3u) sh_scores[3][s] = dot3 * inv_rms_scale;
        }
    }
    __syncthreads();

    if (tid < Q) {
        const u32 q = tid;
        float m = -3.402823466e+38f;
        for (u32 s = 0u; s < S; ++s) {
            if (sh_scores[q][s] > m) m = sh_scores[q][s];
        }
        float probs[16];
        float sum_e = 0.0f;
        for (u32 s = 0u; s < S; ++s) {
            float e = expf(sh_scores[q][s] - m);
            probs[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (u32 s = 0u; s < S; ++s) {
            sh_w_eff[q][s] = (probs[s] * inv_e) * sh_inv_rms[s];
        }
    }
    __syncthreads();

    if (((D & 3u) == 0u) && ((((u64)partial_state) & 15ULL) == 0ULL) &&
        ((((u64)out_f32) & 15ULL) == 0ULL) &&
        (N_blocks == 0u || ((((u64)block_states) & 15ULL) == 0ULL))) {
        const u32 n4 = D >> 2;
        f32x4* out4 = reinterpret_cast<f32x4*>(out_f32);
        for (u32 i = tid; i < n4; i += 256u) {
            f32x4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
            f32x4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
            f32x4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
            f32x4 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 s = 0u; s < S; ++s) {
                const f32x4* x4 = reinterpret_cast<const f32x4*>(
                    (s < N_blocks) ? (block_states + (u64)s * D) : partial_state
                );
                f32x4 xv = x4[i];
                float w0 = sh_w_eff[0][s];
                acc0[0] = fmaf(w0, xv[0], acc0[0]);
                acc0[1] = fmaf(w0, xv[1], acc0[1]);
                acc0[2] = fmaf(w0, xv[2], acc0[2]);
                acc0[3] = fmaf(w0, xv[3], acc0[3]);
                if (Q > 1u) {
                    float w1 = sh_w_eff[1][s];
                    acc1[0] = fmaf(w1, xv[0], acc1[0]);
                    acc1[1] = fmaf(w1, xv[1], acc1[1]);
                    acc1[2] = fmaf(w1, xv[2], acc1[2]);
                    acc1[3] = fmaf(w1, xv[3], acc1[3]);
                }
                if (Q > 2u) {
                    float w2 = sh_w_eff[2][s];
                    acc2[0] = fmaf(w2, xv[0], acc2[0]);
                    acc2[1] = fmaf(w2, xv[1], acc2[1]);
                    acc2[2] = fmaf(w2, xv[2], acc2[2]);
                    acc2[3] = fmaf(w2, xv[3], acc2[3]);
                }
                if (Q > 3u) {
                    float w3 = sh_w_eff[3][s];
                    acc3[0] = fmaf(w3, xv[0], acc3[0]);
                    acc3[1] = fmaf(w3, xv[1], acc3[1]);
                    acc3[2] = fmaf(w3, xv[2], acc3[2]);
                    acc3[3] = fmaf(w3, xv[3], acc3[3]);
                }
            }
            out4[i] = acc0;
            if (Q > 1u) out4[n4 + i] = acc1;
            if (Q > 2u) out4[2u * n4 + i] = acc2;
            if (Q > 3u) out4[3u * n4 + i] = acc3;
        }
    } else {
        for (u32 d = tid; d < D; d += 256u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (u32 s = 0u; s < S; ++s) {
                const float* x_ptr = (s < N_blocks) ? (block_states + (u64)s * D) : partial_state;
                float xv = x_ptr[d];
                acc0 = fmaf(sh_w_eff[0][s], xv, acc0);
                if (Q > 1u) acc1 = fmaf(sh_w_eff[1][s], xv, acc1);
                if (Q > 2u) acc2 = fmaf(sh_w_eff[2][s], xv, acc2);
                if (Q > 3u) acc3 = fmaf(sh_w_eff[3][s], xv, acc3);
            }
            out_f32[d] = acc0;
            if (Q > 1u) out_f32[D + d] = acc1;
            if (Q > 2u) out_f32[2u * D + d] = acc2;
            if (Q > 3u) out_f32[3u * D + d] = acc3;
        }
    }
}

// Multi-block vectorized T=1 MoE Router GEMV + Sigmoid + Bias (replaces 1-CU serialized router)
// Block: (64, 1, 1) = 2 Wave32 warps (1 expert/warp -> 64 blocks for E=128 across 64 CUs!).
// Grid:  ((E + 1) / 2, 1, 1). Supports D <= 4096.
extern "C" __global__ void moe_router_gemv_t1(
    const u16* __restrict__ x_bf16,   // [D]
    const u16* __restrict__ router_w, // [E, D]
    const float* __restrict__ gate_bias, // [E] nullable
    float* __restrict__ sig_out,      // [E]
    float* __restrict__ sel_out,      // [E]
    u32 D,
    u32 E
) {
    __shared__ __align__(16) u16 s_x[4096];
    load_x_to_lds(x_bf16, s_x, D);
    __syncthreads();

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 e = blockIdx.x * 2u + wid;
    if (e >= E) return;

    const float logit = dot_bf16_1row_warp32(s_x, router_w + (u64)e * D, D, lane);
    if (lane == 0u) {
        const float s = 1.0f / (1.0f + expf(-logit));
        const float b = (gate_bias != nullptr) ? gate_bias[e] : 0.0f;
        sig_out[e] = s;
        sel_out[e] = s + b;
    }
}

__device__ __forceinline__ void warp_reduce_max_idx_32(float& val, int& idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o_val = __shfl_xor(val, offset, 32);
        int o_idx = __shfl_xor(idx, offset, 32);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
}

// 1-warp (32-thread) exact Top-K + RouteScale from L2-resident sig_in/sel_in (E <= 512, K <= 16)
extern "C" __global__ void moe_router_topk_t1(
    const float* __restrict__ sig_in,
    const float* __restrict__ sel_in,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int E,
    int K,
    float route_scale
) {
    const int b = (int)blockIdx.x;
    if (b != 0) {
        sig_in += (long long)b * E;
        sel_in += (long long)b * E;
        topk_indices += (long long)b * K;
        topk_weights += (long long)b * K;
    }
    const int lane = (int)(threadIdx.x & 31u);
    float reg_sig[16];
    float reg_sel[16];
    const int n_iters = (E + 31) >> 5;
    for (int it = 0; it < n_iters; ++it) {
        int e = it * 32 + lane;
        if (e < E) {
            reg_sig[it] = sig_in[e];
            reg_sel[it] = sel_in[e];
        } else {
            reg_sig[it] = 0.0f;
            reg_sel[it] = -3.402823466e+38f;
        }
    }

    int chosen_idx[16];
    float chosen_sig[16];
    float sum_w = 0.0f;

    for (int k = 0; k < K; ++k) {
        float best_val = -3.402823466e+38f;
        int best_e = E;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            float v = reg_sel[it];
            if (e < E && (v > best_val || (v == best_val && e < best_e))) {
                best_val = v;
                best_e = e;
            }
        }
        warp_reduce_max_idx_32(best_val, best_e);

        float win_sig = 0.0f;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            if (e == best_e) {
                win_sig = reg_sig[it];
                reg_sel[it] = -3.402823466e+38f;
            }
        }
        win_sig = warp_reduce_sum(win_sig);

        chosen_idx[k] = best_e;
        chosen_sig[k] = win_sig;
        sum_w += win_sig;
    }

    if (lane == 0) {
        const float inv_denom = route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_indices[k] = chosen_idx[k];
            topk_weights[k] = chosen_sig[k] * inv_denom;
        }
    }
}

// ============================================================================
// 11. HIP-Graph-Compatible Single-Token Decode Attention (GPU-side pos_ptr)
//     Bit-identical to flash_attn_decode_inkling, reading q_pos = *pos_ptr and
//     kv_len = min(q_pos + 1, kv_capacity) directly on GPU so HIP Graphs need
//     ZERO host-side kernel parameter updates between decode tokens!
// ============================================================================

__device__ __forceinline__ float sub_warp_reduce_sum_16_g(float val) {
    val += __shfl_xor(val, 8, 32);
    val += __shfl_xor(val, 4, 32);
    val += __shfl_xor(val, 2, 32);
    val += __shfl_xor(val, 1, 32);
    return val;
}

__device__ __forceinline__ void unpack_bf16x8_g(u32x4 v, float out[8]) {
    out[0] = bf16_lo_to_f32(v[0]);
    out[1] = bf16_hi_to_f32(v[0]);
    out[2] = bf16_lo_to_f32(v[1]);
    out[3] = bf16_hi_to_f32(v[1]);
    out[4] = bf16_lo_to_f32(v[2]);
    out[5] = bf16_hi_to_f32(v[2]);
    out[6] = bf16_lo_to_f32(v[3]);
    out[7] = bf16_hi_to_f32(v[3]);
}

__device__ __forceinline__ void compute_decode_ranges_g3(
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

__device__ __forceinline__ void compute_decode_ranges_g(
    u32 kv_len,
    u32 q_pos,
    u32 sliding_window,
    u32 pinned_prefix_len,
    u32 r_start[2],
    u32 r_end[2]
) {
    r_start[0] = 0u;
    r_end[0] = 0u;
    r_start[1] = 0u;
    r_end[1] = 0u;
    u32 max_j_excl = (q_pos + 1u < kv_len) ? (q_pos + 1u) : kv_len;

    if (sliding_window == 0u) {
        r_start[1] = 0u;
        r_end[1] = max_j_excl;
    } else {
        u32 win_start = (q_pos >= sliding_window - 1u) ? (q_pos - (sliding_window - 1u)) : 0u;
        if (win_start > max_j_excl) win_start = max_j_excl;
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
}

extern "C" __global__ __launch_bounds__(256) void flash_attn_decode_graph_t1(
    const u16* __restrict__ Q,
    const u16* __restrict__ K_cache,
    const u16* __restrict__ V_cache,
    const u16* __restrict__ rel_states,
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,
    u16* __restrict__ O,
    const u32* __restrict__ pos_ptr,
    u32 kv_capacity,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    const u32 h_q = blockIdx.x;
    if (h_q >= H_q) return;

    const u32 q_pos = *pos_ptr;
    const u32 kv_len = (q_pos + 1u < kv_capacity) ? (q_pos + 1u) : kv_capacity;
    const u32 kv_stride_t = H_kv * D;
    const u32 kv_stride_h = D;

    const u32 gqa_ratio = H_q / H_kv;
    const u32 h_kv = h_q / gqa_ratio;

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;

    const float FA_G_LOG2E = 1.44269504088896340736f;
    const float FA_G_NEG_INF = -3.402823466e+38f;
    const bool has_fused_rel = (rel_states != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    const float scale_log2 = scale * FA_G_LOG2E;

    u32 r_start[3];
    u32 r_end[3];
    u32 r_dist_base[3];
    compute_decode_ranges_g3(kv_len, q_pos, sliding_window, pinned_prefix_len, r_start, r_end, r_dist_base);

    const u64 h_kv_off = (u64)h_kv * kv_stride_h;

    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sO[8][128];

    const bool fast_d128_vec =
        (D == 128u) &&
        (!has_fused_rel || d_rel <= 16u) &&
        ((kv_stride_t & 7u) == 0u) &&
        ((kv_stride_h & 7u) == 0u) &&
        ((((u64)Q) & 15ULL) == 0ULL) &&
        ((((u64)K_cache) & 15ULL) == 0ULL) &&
        ((((u64)V_cache) & 15ULL) == 0ULL);

    if (fast_d128_vec) {
        const u32 sub_warp = tid >> 4;
        const u32 sub_lane = lane & 15u;
        const u32 half = lane >> 4;
        const u32 d_base = sub_lane * 8u;

        u32x4 qv4 = *reinterpret_cast<const u32x4*>(Q + (u64)h_q * 128u + d_base);
        float q_reg[8];
        float o_reg[8];
        unpack_bf16x8_g(qv4, q_reg);
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            q_reg[c] *= scale_log2;
            o_reg[c] = 0.0f;
        }
        float rs_val = (has_fused_rel && sub_lane < d_rel)
            ? (bf16_to_f32(rel_states[(u64)h_q * d_rel + sub_lane]) * FA_G_LOG2E)
            : 0.0f;

        float m_w = FA_G_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 3u; ++rng) {
            u32 ps = r_start[rng];
            u32 pe = r_end[rng];
            if (ps >= pe) continue;
            u32 dbase = r_dist_base[rng];
            bool rng_has_rel = has_fused_rel && ((dbase - (pe - 1u)) < rel_extent);

            if (!rng_has_rel) {
                for (u32 j = ps + sub_warp; j < pe; j += 16u) {
                    u64 kv_off = (u64)j * kv_stride_t + h_kv_off + d_base;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K_cache + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V_cache + kv_off);

                    float kf[8];
                    unpack_bf16x8_g(kv4, kf);
                    float dot = 0.0f;
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) dot = fmaf(q_reg[c], kf[c], dot);
                    dot = sub_warp_reduce_sum_16_g(dot);

                    float m_new = fmaxf(m_w, dot);
                    float alpha = exp2f(m_w - m_new);
                    float p = exp2f(dot - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

                    float vf[8];
                    unpack_bf16x8_g(vv4, vf);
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

                    float kf[8];
                    unpack_bf16x8_g(kv4, kf);
                    float dot = 0.0f;
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) dot = fmaf(q_reg[c], kf[c], dot);
                    dot = sub_warp_reduce_sum_16_g(dot);

                    u32 dist = dbase - j;
                    if (dist < rel_extent) {
                        float rp = (sub_lane < d_rel)
                            ? bf16_to_f32(rel_proj[(u64)sub_lane * rel_extent + dist])
                            : 0.0f;
                        dot += sub_warp_reduce_sum_16_g(rs_val * rp);
                    }

                    float m_new = fmaxf(m_w, dot);
                    float alpha = exp2f(m_w - m_new);
                    float p = exp2f(dot - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

                    float vf[8];
                    unpack_bf16x8_g(vv4, vf);
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) {
                        o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                    }
                }
            }
        }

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
            ? (bf16_to_f32(rel_states[(u64)h_q * d_rel + lane]) * FA_G_LOG2E)
            : 0.0f;

        float m_w = FA_G_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 3u; ++rng) {
            u32 dbase = r_dist_base[rng];
            for (u32 j = r_start[rng] + warp_id; j < r_end[rng]; j += 8u) {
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
                if (has_fused_rel && dist < rel_extent) {
                    float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                    dot += warp_reduce_sum(rs_val * rp);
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
        float sink_log2 = (sink != nullptr) ? (sink[h_q] * FA_G_LOG2E) : FA_G_NEG_INF;
        float m_all = sink_log2;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (sL[w] > 0.0f) {
                m_all = fmaxf(m_all, sM[w]);
            }
        }

        float l_all = (sink != nullptr) ? exp2f(sink_log2 - m_all) : 0.0f;
        float w_scale[8];
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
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
                for (u32 w = 0u; w < 8u; ++w) {
                    acc = fmaf(w_scale[w], sO[w][d], acc);
                }
                O[(u64)h_q * D + d] = f32_to_bf16(acc * inv_l);
            }
        }
    }
}


// ============================================================================
// 12. Batched Shared-Prefix GRPO Decode Kernels (B <= 4, HIP-Graph Compatible)
//     Reads all dense, LM-head, router, and deduplicated MoE expert weights
//     ONCE per decode step across all B sequences in lockstep!
// ============================================================================

__device__ __forceinline__ float fast_tanh_f32_b(float x) {
    const float ax = fabsf(x);
    const float e = exp2f(-2.8853900817779268147f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? -t : t;
}

__device__ __forceinline__ float fast_sigmoid_f32_b(float x) {
    return 1.0f / (1.0f + exp2f(-1.4426950408889634074f * x));
}

__device__ __forceinline__ float e2m1_to_f32_b(u32 nibble) {
    const u32 m = nibble & 7u;
    const u32 sign = (nibble & 8u) << 28;
    const u32 mag_bits = (m <= 1u)
        ? (m ? 0x3F000000u : 0u)
        : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    return __uint_as_float(sign | mag_bits);
}

__device__ __forceinline__ float f8_e4m3fn_to_f32_b(u32 b) {
    const u32 sign  = (b & 0x80u) << 24;
    const u32 abs_b = b & 0x7Fu;
    const u32 normal_bits = sign | ((abs_b + 960u) << 20);
    const u32 sub_bits    = sign | __float_as_uint((float)abs_b * (1.0f / 512.0f));
    u32 res = (abs_b < 8u) ? sub_bits : normal_bits;
    res = (abs_b == 0x7Fu) ? 0x7FC00000u : res;
    return __uint_as_float(res);
}

__device__ __forceinline__ float ue8m0_to_f32_b(unsigned char u) {
    u32 bits = ((u32)u) << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void load_xb_to_lds(const u16* __restrict__ x, u16* __restrict__ s_x, u32 B, u32 D) {
    const u32 total = B * D;
    if (((total & 7u) == 0u) && ((((u64)x) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(x);
        u32x4* s4 = reinterpret_cast<u32x4*>(s_x);
        const u32 n8 = total >> 3;
        for (u32 i = threadIdx.x; i < n8; i += blockDim.x) {
            s4[i] = x4[i];
        }
    } else {
        for (u32 i = threadIdx.x; i < total; i += blockDim.x) {
            s_x[i] = x[i];
        }
    }
}

__device__ __forceinline__ u32 e2m1_pair_to_bf16x2(u32 byte_val) {
    const u32 lo = __float_as_uint(e2m1_to_f32_b(byte_val & 0xFu)) >> 16;
    const u32 hi = __float_as_uint(e2m1_to_f32_b((byte_val >> 4) & 0xFu)) & 0xFFFF0000u;
    return lo | hi;
}

__device__ __forceinline__ void dot_bf16_1row_b_warp32_accum(
    const u16* __restrict__ x_mat, // [B, K_stride] in L0/L1 or LDS (B <= 8)
    const u16* __restrict__ w_row, // [K_len] starting at tile offset
    u32 K_len,
    u32 K_stride,
    u32 B,
    u32 lane,
    float acc_io[8]
) {
    if (((K_len & 7u) == 0u) && ((K_stride & 7u) == 0u) && ((((u64)x_mat | (u64)w_row) & 15ULL) == 0ULL)) {
        const u32x4* w4 = reinterpret_cast<const u32x4*>(w_row);
        const u32x4* x4 = reinterpret_cast<const u32x4*>(x_mat);
        const u32 n8 = K_len >> 3;
        const u32 s8 = K_stride >> 3;
        if (B == 4u) {
            float a0 = acc_io[0], a1 = acc_io[1], a2 = acc_io[2], a3 = acc_io[3];
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                const u32x4 x0a = x4[k];
                const u32x4 x1a = x4[s8 + k];
                const u32x4 x2a = x4[2u * s8 + k];
                const u32x4 x3a = x4[3u * s8 + k];
                a0 = dot2_f32_bf16(x0a[0], wv_a[0], a0); a1 = dot2_f32_bf16(x1a[0], wv_a[0], a1);
                a2 = dot2_f32_bf16(x2a[0], wv_a[0], a2); a3 = dot2_f32_bf16(x3a[0], wv_a[0], a3);
                a0 = dot2_f32_bf16(x0a[1], wv_a[1], a0); a1 = dot2_f32_bf16(x1a[1], wv_a[1], a1);
                a2 = dot2_f32_bf16(x2a[1], wv_a[1], a2); a3 = dot2_f32_bf16(x3a[1], wv_a[1], a3);
                a0 = dot2_f32_bf16(x0a[2], wv_a[2], a0); a1 = dot2_f32_bf16(x1a[2], wv_a[2], a1);
                a2 = dot2_f32_bf16(x2a[2], wv_a[2], a2); a3 = dot2_f32_bf16(x3a[2], wv_a[2], a3);
                a0 = dot2_f32_bf16(x0a[3], wv_a[3], a0); a1 = dot2_f32_bf16(x1a[3], wv_a[3], a1);
                a2 = dot2_f32_bf16(x2a[3], wv_a[3], a2); a3 = dot2_f32_bf16(x3a[3], wv_a[3], a3);

                const u32 k1 = k + 32u;
                const u32x4 x0b = x4[k1];
                const u32x4 x1b = x4[s8 + k1];
                const u32x4 x2b = x4[2u * s8 + k1];
                const u32x4 x3b = x4[3u * s8 + k1];
                a0 = dot2_f32_bf16(x0b[0], wv_b[0], a0); a1 = dot2_f32_bf16(x1b[0], wv_b[0], a1);
                a2 = dot2_f32_bf16(x2b[0], wv_b[0], a2); a3 = dot2_f32_bf16(x3b[0], wv_b[0], a3);
                a0 = dot2_f32_bf16(x0b[1], wv_b[1], a0); a1 = dot2_f32_bf16(x1b[1], wv_b[1], a1);
                a2 = dot2_f32_bf16(x2b[1], wv_b[1], a2); a3 = dot2_f32_bf16(x3b[1], wv_b[1], a3);
                a0 = dot2_f32_bf16(x0b[2], wv_b[2], a0); a1 = dot2_f32_bf16(x1b[2], wv_b[2], a1);
                a2 = dot2_f32_bf16(x2b[2], wv_b[2], a2); a3 = dot2_f32_bf16(x3b[2], wv_b[2], a3);
                a0 = dot2_f32_bf16(x0b[3], wv_b[3], a0); a1 = dot2_f32_bf16(x1b[3], wv_b[3], a1);
                a2 = dot2_f32_bf16(x2b[3], wv_b[3], a2); a3 = dot2_f32_bf16(x3b[3], wv_b[3], a3);
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                const u32x4 x0 = x4[k];
                const u32x4 x1 = x4[s8 + k];
                const u32x4 x2 = x4[2u * s8 + k];
                const u32x4 x3 = x4[3u * s8 + k];
                a0 = dot2_f32_bf16(x0[0], wv[0], a0); a1 = dot2_f32_bf16(x1[0], wv[0], a1);
                a2 = dot2_f32_bf16(x2[0], wv[0], a2); a3 = dot2_f32_bf16(x3[0], wv[0], a3);
                a0 = dot2_f32_bf16(x0[1], wv[1], a0); a1 = dot2_f32_bf16(x1[1], wv[1], a1);
                a2 = dot2_f32_bf16(x2[1], wv[1], a2); a3 = dot2_f32_bf16(x3[1], wv[1], a3);
                a0 = dot2_f32_bf16(x0[2], wv[2], a0); a1 = dot2_f32_bf16(x1[2], wv[2], a1);
                a2 = dot2_f32_bf16(x2[2], wv[2], a2); a3 = dot2_f32_bf16(x3[2], wv[2], a3);
                a0 = dot2_f32_bf16(x0[3], wv[3], a0); a1 = dot2_f32_bf16(x1[3], wv[3], a1);
                a2 = dot2_f32_bf16(x2[3], wv[3], a2); a3 = dot2_f32_bf16(x3[3], wv[3], a3);
            }
            acc_io[0] = a0; acc_io[1] = a1; acc_io[2] = a2; acc_io[3] = a3;
            return;
        } else if (B == 2u) {
            float a0 = acc_io[0], a1 = acc_io[1];
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                const u32x4 x0a = x4[k], x1a = x4[s8 + k];
                a0 = dot2_f32_bf16(x0a[0], wv_a[0], a0); a1 = dot2_f32_bf16(x1a[0], wv_a[0], a1);
                a0 = dot2_f32_bf16(x0a[1], wv_a[1], a0); a1 = dot2_f32_bf16(x1a[1], wv_a[1], a1);
                a0 = dot2_f32_bf16(x0a[2], wv_a[2], a0); a1 = dot2_f32_bf16(x1a[2], wv_a[2], a1);
                a0 = dot2_f32_bf16(x0a[3], wv_a[3], a0); a1 = dot2_f32_bf16(x1a[3], wv_a[3], a1);
                const u32 k1 = k + 32u;
                const u32x4 x0b = x4[k1], x1b = x4[s8 + k1];
                a0 = dot2_f32_bf16(x0b[0], wv_b[0], a0); a1 = dot2_f32_bf16(x1b[0], wv_b[0], a1);
                a0 = dot2_f32_bf16(x0b[1], wv_b[1], a0); a1 = dot2_f32_bf16(x1b[1], wv_b[1], a1);
                a0 = dot2_f32_bf16(x0b[2], wv_b[2], a0); a1 = dot2_f32_bf16(x1b[2], wv_b[2], a1);
                a0 = dot2_f32_bf16(x0b[3], wv_b[3], a0); a1 = dot2_f32_bf16(x1b[3], wv_b[3], a1);
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                const u32x4 x0 = x4[k], x1 = x4[s8 + k];
                a0 = dot2_f32_bf16(x0[0], wv[0], a0); a1 = dot2_f32_bf16(x1[0], wv[0], a1);
                a0 = dot2_f32_bf16(x0[1], wv[1], a0); a1 = dot2_f32_bf16(x1[1], wv[1], a1);
                a0 = dot2_f32_bf16(x0[2], wv[2], a0); a1 = dot2_f32_bf16(x1[2], wv[2], a1);
                a0 = dot2_f32_bf16(x0[3], wv[3], a0); a1 = dot2_f32_bf16(x1[3], wv[3], a1);
            }
            acc_io[0] = a0; acc_io[1] = a1;
            return;
        } else if (B == 3u) {
            float a0 = acc_io[0], a1 = acc_io[1], a2 = acc_io[2];
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                const u32x4 x0a = x4[k], x1a = x4[s8 + k], x2a = x4[2u * s8 + k];
                a0 = dot2_f32_bf16(x0a[0], wv_a[0], a0); a1 = dot2_f32_bf16(x1a[0], wv_a[0], a1); a2 = dot2_f32_bf16(x2a[0], wv_a[0], a2);
                a0 = dot2_f32_bf16(x0a[1], wv_a[1], a0); a1 = dot2_f32_bf16(x1a[1], wv_a[1], a1); a2 = dot2_f32_bf16(x2a[1], wv_a[1], a2);
                a0 = dot2_f32_bf16(x0a[2], wv_a[2], a0); a1 = dot2_f32_bf16(x1a[2], wv_a[2], a1); a2 = dot2_f32_bf16(x2a[2], wv_a[2], a2);
                a0 = dot2_f32_bf16(x0a[3], wv_a[3], a0); a1 = dot2_f32_bf16(x1a[3], wv_a[3], a1); a2 = dot2_f32_bf16(x2a[3], wv_a[3], a2);
                const u32 k1 = k + 32u;
                const u32x4 x0b = x4[k1], x1b = x4[s8 + k1], x2b = x4[2u * s8 + k1];
                a0 = dot2_f32_bf16(x0b[0], wv_b[0], a0); a1 = dot2_f32_bf16(x1b[0], wv_b[0], a1); a2 = dot2_f32_bf16(x2b[0], wv_b[0], a2);
                a0 = dot2_f32_bf16(x0b[1], wv_b[1], a0); a1 = dot2_f32_bf16(x1b[1], wv_b[1], a1); a2 = dot2_f32_bf16(x2b[1], wv_b[1], a2);
                a0 = dot2_f32_bf16(x0b[2], wv_b[2], a0); a1 = dot2_f32_bf16(x1b[2], wv_b[2], a1); a2 = dot2_f32_bf16(x2b[2], wv_b[2], a2);
                a0 = dot2_f32_bf16(x0b[3], wv_b[3], a0); a1 = dot2_f32_bf16(x1b[3], wv_b[3], a1); a2 = dot2_f32_bf16(x2b[3], wv_b[3], a2);
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                const u32x4 x0 = x4[k], x1 = x4[s8 + k], x2 = x4[2u * s8 + k];
                a0 = dot2_f32_bf16(x0[0], wv[0], a0); a1 = dot2_f32_bf16(x1[0], wv[0], a1); a2 = dot2_f32_bf16(x2[0], wv[0], a2);
                a0 = dot2_f32_bf16(x0[1], wv[1], a0); a1 = dot2_f32_bf16(x1[1], wv[1], a1); a2 = dot2_f32_bf16(x2[1], wv[1], a2);
                a0 = dot2_f32_bf16(x0[2], wv[2], a0); a1 = dot2_f32_bf16(x1[2], wv[2], a1); a2 = dot2_f32_bf16(x2[2], wv[2], a2);
                a0 = dot2_f32_bf16(x0[3], wv[3], a0); a1 = dot2_f32_bf16(x1[3], wv[3], a1); a2 = dot2_f32_bf16(x2[3], wv[3], a2);
            }
            acc_io[0] = a0; acc_io[1] = a1; acc_io[2] = a2;
            return;
        } else if (B == 1u) {
            float a0 = acc_io[0];
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                const u32x4 x0a = x4[k];
                a0 = dot2_f32_bf16(x0a[0], wv_a[0], a0);
                a0 = dot2_f32_bf16(x0a[1], wv_a[1], a0);
                a0 = dot2_f32_bf16(x0a[2], wv_a[2], a0);
                a0 = dot2_f32_bf16(x0a[3], wv_a[3], a0);
                const u32x4 x0b = x4[k + 32u];
                a0 = dot2_f32_bf16(x0b[0], wv_b[0], a0);
                a0 = dot2_f32_bf16(x0b[1], wv_b[1], a0);
                a0 = dot2_f32_bf16(x0b[2], wv_b[2], a0);
                a0 = dot2_f32_bf16(x0b[3], wv_b[3], a0);
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                const u32x4 x0 = x4[k];
                a0 = dot2_f32_bf16(x0[0], wv[0], a0);
                a0 = dot2_f32_bf16(x0[1], wv[1], a0);
                a0 = dot2_f32_bf16(x0[2], wv[2], a0);
                a0 = dot2_f32_bf16(x0[3], wv[3], a0);
            }
            acc_io[0] = a0;
            return;
        } else if (B == 5u) {
            float acc[5] = {acc_io[0], acc_io[1], acc_io[2], acc_io[3], acc_io[4]};
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                #pragma unroll
                for (u32 b = 0u; b < 5u; ++b) {
                    const u32x4 xv_a = x4[b * s8 + k];
                    acc[b] = dot2_f32_bf16(xv_a[0], wv_a[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[1], wv_a[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[2], wv_a[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[3], wv_a[3], acc[b]);
                }
                #pragma unroll
                for (u32 b = 0u; b < 5u; ++b) {
                    const u32x4 xv_b = x4[b * s8 + k + 32u];
                    acc[b] = dot2_f32_bf16(xv_b[0], wv_b[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[1], wv_b[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[2], wv_b[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[3], wv_b[3], acc[b]);
                }
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                #pragma unroll
                for (u32 b = 0u; b < 5u; ++b) {
                    const u32x4 xv = x4[b * s8 + k];
                    acc[b] = dot2_f32_bf16(xv[0], wv[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[1], wv[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[2], wv[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[3], wv[3], acc[b]);
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 5u; ++b) acc_io[b] = acc[b];
            return;
        } else if (B == 8u) {
            float acc[8];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) acc[b] = acc_io[b];
            u32 k = lane;
            for (; k + 32u < n8; k += 64u) {
                const u32x4 wv_a = w4[k];
                const u32x4 wv_b = w4[k + 32u];
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    const u32x4 xv_a = x4[b * s8 + k];
                    acc[b] = dot2_f32_bf16(xv_a[0], wv_a[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[1], wv_a[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[2], wv_a[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_a[3], wv_a[3], acc[b]);
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    const u32x4 xv_b = x4[b * s8 + k + 32u];
                    acc[b] = dot2_f32_bf16(xv_b[0], wv_b[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[1], wv_b[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[2], wv_b[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv_b[3], wv_b[3], acc[b]);
                }
            }
            if (k < n8) {
                const u32x4 wv = w4[k];
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    const u32x4 xv = x4[b * s8 + k];
                    acc[b] = dot2_f32_bf16(xv[0], wv[0], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[1], wv[1], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[2], wv[2], acc[b]);
                    acc[b] = dot2_f32_bf16(xv[3], wv[3], acc[b]);
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) acc_io[b] = acc[b];
            return;
        } else {
            for (u32 k = lane; k < n8; k += 32u) {
                const u32x4 wv = w4[k];
                for (u32 b = 0u; b < B; ++b) {
                    const u32x4 xv = x4[b * s8 + k];
                    acc_io[b] = dot2_f32_bf16(xv[0], wv[0], acc_io[b]);
                    acc_io[b] = dot2_f32_bf16(xv[1], wv[1], acc_io[b]);
                    acc_io[b] = dot2_f32_bf16(xv[2], wv[2], acc_io[b]);
                    acc_io[b] = dot2_f32_bf16(xv[3], wv[3], acc_io[b]);
                }
            }
            return;
        }
    }
    for (u32 k = lane; k < K_len; k += 32u) {
        float wf = bf16_to_f32(w_row[k]);
        for (u32 b = 0u; b < B; ++b) {
            acc_io[b] = fmaf(bf16_to_f32(x_mat[(u64)b * K_stride + k]), wf, acc_io[b]);
        }
    }
}

__device__ __forceinline__ void dot_bf16_1row_b_warp32(
    const u16* __restrict__ s_x, // [B, D] in L0/L1 or LDS (B <= 8)
    const u16* __restrict__ w_row,
    u32 D,
    u32 B,
    u32 lane,
    float out[8]
) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    dot_bf16_1row_b_warp32_accum(s_x, w_row, D, D, B, lane, acc);
    for (u32 b = 0u; b < B; ++b) {
        out[b] = warp_reduce_sum(acc[b]);
    }
}

__device__ __forceinline__ void dot_bf16_2rows_b_warp32(
    const u16* __restrict__ s_x, // [B, D] in L0/L1 or LDS (B <= 8)
    const u16* __restrict__ w_row0,
    const u16* __restrict__ w_row1,
    u32 D,
    u32 B,
    u32 lane,
    float out0[8],
    float out1[8]
) {
    if (((D & 7u) == 0u) && ((((u64)s_x | (u64)w_row0 | (u64)w_row1) & 15ULL) == 0ULL)) {
        const u32x4* w4_0 = reinterpret_cast<const u32x4*>(w_row0);
        const u32x4* w4_1 = reinterpret_cast<const u32x4*>(w_row1);
        const u32x4* sx4 = reinterpret_cast<const u32x4*>(s_x);
        const u32 n8 = D >> 3;
        if (B == 4u) {
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) {
                        wv0_nxt = w4_0[kn];
                        wv1_nxt = w4_1[kn];
                    }
                    const u32x4 x0 = sx4[k];
                    const u32x4 x1 = sx4[n8 + k];
                    const u32x4 x2 = sx4[2u * n8 + k];
                    const u32x4 x3 = sx4[3u * n8 + k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                    a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11);
                    a02 = dot2_f32_bf16(x2[0], wv0_cur[0], a02); a12 = dot2_f32_bf16(x2[0], wv1_cur[0], a12);
                    a03 = dot2_f32_bf16(x3[0], wv0_cur[0], a03); a13 = dot2_f32_bf16(x3[0], wv1_cur[0], a13);

                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                    a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11);
                    a02 = dot2_f32_bf16(x2[1], wv0_cur[1], a02); a12 = dot2_f32_bf16(x2[1], wv1_cur[1], a12);
                    a03 = dot2_f32_bf16(x3[1], wv0_cur[1], a03); a13 = dot2_f32_bf16(x3[1], wv1_cur[1], a13);

                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                    a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11);
                    a02 = dot2_f32_bf16(x2[2], wv0_cur[2], a02); a12 = dot2_f32_bf16(x2[2], wv1_cur[2], a12);
                    a03 = dot2_f32_bf16(x3[2], wv0_cur[2], a03); a13 = dot2_f32_bf16(x3[2], wv1_cur[2], a13);

                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                    a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11);
                    a02 = dot2_f32_bf16(x2[3], wv0_cur[3], a02); a12 = dot2_f32_bf16(x2[3], wv1_cur[3], a12);
                    a03 = dot2_f32_bf16(x3[3], wv0_cur[3], a03); a13 = dot2_f32_bf16(x3[3], wv1_cur[3], a13);

                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11);
            out0[2] = warp_reduce_sum(a02); out1[2] = warp_reduce_sum(a12);
            out0[3] = warp_reduce_sum(a03); out1[3] = warp_reduce_sum(a13);
            return;
        } else if (B == 1u) {
            float a00 = 0.0f, a10 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) {
                        wv0_nxt = w4_0[kn];
                        wv1_nxt = w4_1[kn];
                    }
                    const u32x4 x0 = sx4[k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10);
            return;
        } else if (B == 2u) {
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) {
                        wv0_nxt = w4_0[kn];
                        wv1_nxt = w4_1[kn];
                    }
                    const u32x4 x0 = sx4[k];
                    const u32x4 x1 = sx4[n8 + k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                    a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                    a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                    a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                    a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11);
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11);
            return;
        } else if (B == 3u) {
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) {
                        wv0_nxt = w4_0[kn];
                        wv1_nxt = w4_1[kn];
                    }
                    const u32x4 x0 = sx4[k];
                    const u32x4 x1 = sx4[n8 + k];
                    const u32x4 x2 = sx4[2u * n8 + k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                    a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11);
                    a02 = dot2_f32_bf16(x2[0], wv0_cur[0], a02); a12 = dot2_f32_bf16(x2[0], wv1_cur[0], a12);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                    a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11);
                    a02 = dot2_f32_bf16(x2[1], wv0_cur[1], a02); a12 = dot2_f32_bf16(x2[1], wv1_cur[1], a12);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                    a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11);
                    a02 = dot2_f32_bf16(x2[2], wv0_cur[2], a02); a12 = dot2_f32_bf16(x2[2], wv1_cur[2], a12);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                    a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11);
                    a02 = dot2_f32_bf16(x2[3], wv0_cur[3], a02); a12 = dot2_f32_bf16(x2[3], wv1_cur[3], a12);
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11);
            out0[2] = warp_reduce_sum(a02); out1[2] = warp_reduce_sum(a12);
            return;
        } else if (B == 5u) {
            float a0[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float a1[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) { wv0_nxt = w4_0[kn]; wv1_nxt = w4_1[kn]; }
                    #pragma unroll
                    for (u32 b = 0u; b < 5u; ++b) {
                        const u32x4 xv = sx4[b * n8 + k];
                        a0[b] = dot2_f32_bf16(xv[0], wv0_cur[0], a0[b]); a1[b] = dot2_f32_bf16(xv[0], wv1_cur[0], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[1], wv0_cur[1], a0[b]); a1[b] = dot2_f32_bf16(xv[1], wv1_cur[1], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[2], wv0_cur[2], a0[b]); a1[b] = dot2_f32_bf16(xv[2], wv1_cur[2], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[3], wv0_cur[3], a0[b]); a1[b] = dot2_f32_bf16(xv[3], wv1_cur[3], a1[b]);
                    }
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 5u; ++b) {
                out0[b] = warp_reduce_sum(a0[b]);
                out1[b] = warp_reduce_sum(a1[b]);
            }
            return;
        } else if (B == 8u) {
            float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = {0u, 0u, 0u, 0u};
                    u32x4 wv1_nxt = {0u, 0u, 0u, 0u};
                    if (kn < n8) { wv0_nxt = w4_0[kn]; wv1_nxt = w4_1[kn]; }
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        const u32x4 xv = sx4[b * n8 + k];
                        a0[b] = dot2_f32_bf16(xv[0], wv0_cur[0], a0[b]); a1[b] = dot2_f32_bf16(xv[0], wv1_cur[0], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[1], wv0_cur[1], a0[b]); a1[b] = dot2_f32_bf16(xv[1], wv1_cur[1], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[2], wv0_cur[2], a0[b]); a1[b] = dot2_f32_bf16(xv[2], wv1_cur[2], a1[b]);
                        a0[b] = dot2_f32_bf16(xv[3], wv0_cur[3], a0[b]); a1[b] = dot2_f32_bf16(xv[3], wv1_cur[3], a1[b]);
                    }
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                out0[b] = warp_reduce_sum(a0[b]);
                out1[b] = warp_reduce_sum(a1[b]);
            }
            return;
        } else {
            float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 k = lane; k < n8; k += 32u) {
                const u32x4 wv0 = w4_0[k];
                const u32x4 wv1 = w4_1[k];
                for (u32 b = 0u; b < B; ++b) {
                    const u32x4 xv = sx4[b * n8 + k];
                    a0[b] = dot2_f32_bf16(xv[0], wv0[0], a0[b]); a1[b] = dot2_f32_bf16(xv[0], wv1[0], a1[b]);
                    a0[b] = dot2_f32_bf16(xv[1], wv0[1], a0[b]); a1[b] = dot2_f32_bf16(xv[1], wv1[1], a1[b]);
                    a0[b] = dot2_f32_bf16(xv[2], wv0[2], a0[b]); a1[b] = dot2_f32_bf16(xv[2], wv1[2], a1[b]);
                    a0[b] = dot2_f32_bf16(xv[3], wv0[3], a0[b]); a1[b] = dot2_f32_bf16(xv[3], wv1[3], a1[b]);
                }
            }
            for (u32 b = 0u; b < B; ++b) {
                out0[b] = warp_reduce_sum(a0[b]);
                out1[b] = warp_reduce_sum(a1[b]);
            }
            return;
        }
    }
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k = lane; k < D; k += 32u) {
        const float wf0 = bf16_to_f32(w_row0[k]);
        const float wf1 = bf16_to_f32(w_row1[k]);
        for (u32 b = 0u; b < B; ++b) {
            const float xf = bf16_to_f32(s_x[(u64)b * D + k]);
            a0[b] = fmaf(xf, wf0, a0[b]);
            a1[b] = fmaf(xf, wf1, a1[b]);
        }
    }
    for (u32 b = 0u; b < B; ++b) {
        out0[b] = warp_reduce_sum(a0[b]);
        out1[b] = warp_reduce_sum(a1[b]);
    }
}

__device__ __forceinline__ void dot_bf16_3rows_b_warp32(
    const u16* __restrict__ s_x, // [B, D] in L0/L1 (B <= 8)
    const u16* __restrict__ w_row0,
    const u16* __restrict__ w_row1,
    const u16* __restrict__ w_row2,
    u32 D,
    u32 B,
    u32 lane,
    float out0[8],
    float out1[8],
    float out2[8]
) {
    if (((D & 7u) == 0u) && ((((u64)s_x | (u64)w_row0 | (u64)w_row1 | (u64)w_row2) & 15ULL) == 0ULL)) {
        const u32x4* w4_0 = reinterpret_cast<const u32x4*>(w_row0);
        const u32x4* w4_1 = reinterpret_cast<const u32x4*>(w_row1);
        const u32x4* w4_2 = reinterpret_cast<const u32x4*>(w_row2);
        const u32x4* sx4 = reinterpret_cast<const u32x4*>(s_x);
        const u32 n8 = D >> 3;
        const u32x4 z4 = {0u, 0u, 0u, 0u};
        if (B == 4u) {
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                u32x4 wv2_cur = w4_2[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = z4, wv1_nxt = z4, wv2_nxt = z4;
                    if (kn < n8) {
                        wv0_nxt = w4_0[kn];
                        wv1_nxt = w4_1[kn];
                        wv2_nxt = w4_2[kn];
                    }
                    {
                        const u32x4 x0 = sx4[k];
                        a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10); a20 = dot2_f32_bf16(x0[0], wv2_cur[0], a20);
                        a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10); a20 = dot2_f32_bf16(x0[1], wv2_cur[1], a20);
                        a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10); a20 = dot2_f32_bf16(x0[2], wv2_cur[2], a20);
                        a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10); a20 = dot2_f32_bf16(x0[3], wv2_cur[3], a20);
                    }
                    {
                        const u32x4 x1 = sx4[n8 + k];
                        a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11); a21 = dot2_f32_bf16(x1[0], wv2_cur[0], a21);
                        a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11); a21 = dot2_f32_bf16(x1[1], wv2_cur[1], a21);
                        a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11); a21 = dot2_f32_bf16(x1[2], wv2_cur[2], a21);
                        a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11); a21 = dot2_f32_bf16(x1[3], wv2_cur[3], a21);
                    }
                    {
                        const u32x4 x2 = sx4[2u * n8 + k];
                        a02 = dot2_f32_bf16(x2[0], wv0_cur[0], a02); a12 = dot2_f32_bf16(x2[0], wv1_cur[0], a12); a22 = dot2_f32_bf16(x2[0], wv2_cur[0], a22);
                        a02 = dot2_f32_bf16(x2[1], wv0_cur[1], a02); a12 = dot2_f32_bf16(x2[1], wv1_cur[1], a12); a22 = dot2_f32_bf16(x2[1], wv2_cur[1], a22);
                        a02 = dot2_f32_bf16(x2[2], wv0_cur[2], a02); a12 = dot2_f32_bf16(x2[2], wv1_cur[2], a12); a22 = dot2_f32_bf16(x2[2], wv2_cur[2], a22);
                        a02 = dot2_f32_bf16(x2[3], wv0_cur[3], a02); a12 = dot2_f32_bf16(x2[3], wv1_cur[3], a12); a22 = dot2_f32_bf16(x2[3], wv2_cur[3], a22);
                    }
                    {
                        const u32x4 x3 = sx4[3u * n8 + k];
                        a03 = dot2_f32_bf16(x3[0], wv0_cur[0], a03); a13 = dot2_f32_bf16(x3[0], wv1_cur[0], a13); a23 = dot2_f32_bf16(x3[0], wv2_cur[0], a23);
                        a03 = dot2_f32_bf16(x3[1], wv0_cur[1], a03); a13 = dot2_f32_bf16(x3[1], wv1_cur[1], a13); a23 = dot2_f32_bf16(x3[1], wv2_cur[1], a23);
                        a03 = dot2_f32_bf16(x3[2], wv0_cur[2], a03); a13 = dot2_f32_bf16(x3[2], wv1_cur[2], a13); a23 = dot2_f32_bf16(x3[2], wv2_cur[2], a23);
                        a03 = dot2_f32_bf16(x3[3], wv0_cur[3], a03); a13 = dot2_f32_bf16(x3[3], wv1_cur[3], a13); a23 = dot2_f32_bf16(x3[3], wv2_cur[3], a23);
                    }
                    wv0_cur = wv0_nxt;
                    wv1_cur = wv1_nxt;
                    wv2_cur = wv2_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10); out2[0] = warp_reduce_sum(a20);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11); out2[1] = warp_reduce_sum(a21);
            out0[2] = warp_reduce_sum(a02); out1[2] = warp_reduce_sum(a12); out2[2] = warp_reduce_sum(a22);
            out0[3] = warp_reduce_sum(a03); out1[3] = warp_reduce_sum(a13); out2[3] = warp_reduce_sum(a23);
            return;
        } else if (B == 1u) {
            float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                u32x4 wv2_cur = w4_2[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = z4, wv1_nxt = z4, wv2_nxt = z4;
                    if (kn < n8) { wv0_nxt = w4_0[kn]; wv1_nxt = w4_1[kn]; wv2_nxt = w4_2[kn]; }
                    const u32x4 x0 = sx4[k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10); a20 = dot2_f32_bf16(x0[0], wv2_cur[0], a20);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10); a20 = dot2_f32_bf16(x0[1], wv2_cur[1], a20);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10); a20 = dot2_f32_bf16(x0[2], wv2_cur[2], a20);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10); a20 = dot2_f32_bf16(x0[3], wv2_cur[3], a20);
                    wv0_cur = wv0_nxt; wv1_cur = wv1_nxt; wv2_cur = wv2_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10); out2[0] = warp_reduce_sum(a20);
            return;
        } else if (B == 2u) {
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                u32x4 wv2_cur = w4_2[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = z4, wv1_nxt = z4, wv2_nxt = z4;
                    if (kn < n8) { wv0_nxt = w4_0[kn]; wv1_nxt = w4_1[kn]; wv2_nxt = w4_2[kn]; }
                    const u32x4 x0 = sx4[k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10); a20 = dot2_f32_bf16(x0[0], wv2_cur[0], a20);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10); a20 = dot2_f32_bf16(x0[1], wv2_cur[1], a20);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10); a20 = dot2_f32_bf16(x0[2], wv2_cur[2], a20);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10); a20 = dot2_f32_bf16(x0[3], wv2_cur[3], a20);
                    const u32x4 x1 = sx4[n8 + k];
                    a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11); a21 = dot2_f32_bf16(x1[0], wv2_cur[0], a21);
                    a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11); a21 = dot2_f32_bf16(x1[1], wv2_cur[1], a21);
                    a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11); a21 = dot2_f32_bf16(x1[2], wv2_cur[2], a21);
                    a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11); a21 = dot2_f32_bf16(x1[3], wv2_cur[3], a21);
                    wv0_cur = wv0_nxt; wv1_cur = wv1_nxt; wv2_cur = wv2_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10); out2[0] = warp_reduce_sum(a20);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11); out2[1] = warp_reduce_sum(a21);
            return;
        } else if (B == 3u) {
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
            if (lane < n8) {
                u32x4 wv0_cur = w4_0[lane];
                u32x4 wv1_cur = w4_1[lane];
                u32x4 wv2_cur = w4_2[lane];
                for (u32 k = lane; k < n8; k += 32u) {
                    const u32 kn = k + 32u;
                    u32x4 wv0_nxt = z4, wv1_nxt = z4, wv2_nxt = z4;
                    if (kn < n8) { wv0_nxt = w4_0[kn]; wv1_nxt = w4_1[kn]; wv2_nxt = w4_2[kn]; }
                    const u32x4 x0 = sx4[k];
                    a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10); a20 = dot2_f32_bf16(x0[0], wv2_cur[0], a20);
                    a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10); a20 = dot2_f32_bf16(x0[1], wv2_cur[1], a20);
                    a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10); a20 = dot2_f32_bf16(x0[2], wv2_cur[2], a20);
                    a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10); a20 = dot2_f32_bf16(x0[3], wv2_cur[3], a20);
                    const u32x4 x1 = sx4[n8 + k];
                    a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11); a21 = dot2_f32_bf16(x1[0], wv2_cur[0], a21);
                    a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11); a21 = dot2_f32_bf16(x1[1], wv2_cur[1], a21);
                    a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11); a21 = dot2_f32_bf16(x1[2], wv2_cur[2], a21);
                    a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11); a21 = dot2_f32_bf16(x1[3], wv2_cur[3], a21);
                    const u32x4 x2 = sx4[2u * n8 + k];
                    a02 = dot2_f32_bf16(x2[0], wv0_cur[0], a02); a12 = dot2_f32_bf16(x2[0], wv1_cur[0], a12); a22 = dot2_f32_bf16(x2[0], wv2_cur[0], a22);
                    a02 = dot2_f32_bf16(x2[1], wv0_cur[1], a02); a12 = dot2_f32_bf16(x2[1], wv1_cur[1], a12); a22 = dot2_f32_bf16(x2[1], wv2_cur[1], a22);
                    a02 = dot2_f32_bf16(x2[2], wv0_cur[2], a02); a12 = dot2_f32_bf16(x2[2], wv1_cur[2], a12); a22 = dot2_f32_bf16(x2[2], wv2_cur[2], a22);
                    a02 = dot2_f32_bf16(x2[3], wv0_cur[3], a02); a12 = dot2_f32_bf16(x2[3], wv1_cur[3], a12); a22 = dot2_f32_bf16(x2[3], wv2_cur[3], a22);
                    wv0_cur = wv0_nxt; wv1_cur = wv1_nxt; wv2_cur = wv2_nxt;
                }
            }
            out0[0] = warp_reduce_sum(a00); out1[0] = warp_reduce_sum(a10); out2[0] = warp_reduce_sum(a20);
            out0[1] = warp_reduce_sum(a01); out1[1] = warp_reduce_sum(a11); out2[1] = warp_reduce_sum(a21);
            out0[2] = warp_reduce_sum(a02); out1[2] = warp_reduce_sum(a12); out2[2] = warp_reduce_sum(a22);
            return;
        } else {
            float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float a2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 k = lane; k < n8; k += 32u) {
                const u32x4 wv0 = w4_0[k];
                const u32x4 wv1 = w4_1[k];
                const u32x4 wv2 = w4_2[k];
                for (u32 b = 0u; b < B; ++b) {
                    const u32x4 xv = sx4[b * n8 + k];
                    a0[b] = dot2_f32_bf16(xv[0], wv0[0], a0[b]); a1[b] = dot2_f32_bf16(xv[0], wv1[0], a1[b]); a2[b] = dot2_f32_bf16(xv[0], wv2[0], a2[b]);
                    a0[b] = dot2_f32_bf16(xv[1], wv0[1], a0[b]); a1[b] = dot2_f32_bf16(xv[1], wv1[1], a1[b]); a2[b] = dot2_f32_bf16(xv[1], wv2[1], a2[b]);
                    a0[b] = dot2_f32_bf16(xv[2], wv0[2], a0[b]); a1[b] = dot2_f32_bf16(xv[2], wv1[2], a1[b]); a2[b] = dot2_f32_bf16(xv[2], wv2[2], a2[b]);
                    a0[b] = dot2_f32_bf16(xv[3], wv0[3], a0[b]); a1[b] = dot2_f32_bf16(xv[3], wv1[3], a1[b]); a2[b] = dot2_f32_bf16(xv[3], wv2[3], a2[b]);
                }
            }
            for (u32 b = 0u; b < B; ++b) {
                out0[b] = warp_reduce_sum(a0[b]);
                out1[b] = warp_reduce_sum(a1[b]);
                out2[b] = warp_reduce_sum(a2[b]);
            }
            return;
        }
    }
    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k = lane; k < D; k += 32u) {
        const float wf0 = bf16_to_f32(w_row0[k]);
        const float wf1 = bf16_to_f32(w_row1[k]);
        const float wf2 = bf16_to_f32(w_row2[k]);
        for (u32 b = 0u; b < B; ++b) {
            const float xf = bf16_to_f32(s_x[(u64)b * D + k]);
            a0[b] = fmaf(xf, wf0, a0[b]);
            a1[b] = fmaf(xf, wf1, a1[b]);
            a2[b] = fmaf(xf, wf2, a2[b]);
        }
    }
    for (u32 b = 0u; b < B; ++b) {
        out0[b] = warp_reduce_sum(a0[b]);
        out1[b] = warp_reduce_sum(a1[b]);
        out2[b] = warp_reduce_sum(a2[b]);
    }
}

// Batched Q+Gate+Rel+Sink+K+V(+Kdyn+Vdyn) GEMM for B <= 8 (reads weights ONCE, 0 B LDS -> 4 WGs/CU!).
// 3 rows/warp (24 rows/block): 359 local / 363 global blocks <= 384 (1 single wave on 96 CUs, ZERO tail wave!).
// Block: (256, 1, 1) = 8 warps x 3 rows/warp = 24 rows/block. Dynamic smem: 0 bytes.
extern "C" __global__ __launch_bounds__(256) void gemv_attn_in_b(
    const u16* __restrict__ x_q,
    const u16* __restrict__ x_k,
    const u16* __restrict__ x_v,
    const u16* __restrict__ wq,
    const u16* __restrict__ wgate,
    const u16* __restrict__ wr,
    const u16* __restrict__ wsink,
    const u16* __restrict__ wk,
    const u16* __restrict__ wv,
    const u16* __restrict__ wk_dyn,
    const u16* __restrict__ wv_dyn,
    u16* __restrict__ out_q,
    u16* __restrict__ out_gate,
    u16* __restrict__ out_r,
    float* __restrict__ out_sink,
    u16* __restrict__ out_k,
    u16* __restrict__ out_v,
    u16* __restrict__ out_kdyn,
    u16* __restrict__ out_vdyn,
    u32 B,
    u32 D,
    u32 M_q,
    u32 M_gate,
    u32 M_r,
    u32 M_sink,
    u32 M_k,
    u32 M_v,
    u32 M_kdyn,
    u32 M_vdyn
) {
    const u32 bq  = (M_q    + 23u) / 24u;
    const u32 bg  = (M_gate + 23u) / 24u;
    const u32 br  = (M_r    + 23u) / 24u;
    const u32 bs  = (M_sink + 23u) / 24u;
    const u32 bk  = (M_k    + 23u) / 24u;
    const u32 bv  = (M_v    + 23u) / 24u;
    const u32 bkd = (M_kdyn + 23u) / 24u;
    const u32 bvd = (M_vdyn + 23u) / 24u;

    u32 bid = blockIdx.x;
    const u16* x_ptr = nullptr;
    const u16* w_ptr = nullptr;
    u16* out_bf16 = nullptr;
    float* out_f32 = nullptr;
    u32 M_cur = 0u;

    if (bid < bq) {
        x_ptr = x_q; w_ptr = wq; out_bf16 = out_q; M_cur = M_q;
    } else if ((bid -= bq) < bg) {
        x_ptr = x_q; w_ptr = wgate; out_bf16 = out_gate; M_cur = M_gate;
    } else if ((bid -= bg) < br) {
        x_ptr = x_q; w_ptr = wr; out_bf16 = out_r; M_cur = M_r;
    } else if ((bid -= br) < bs) {
        x_ptr = x_q; w_ptr = wsink; out_f32 = out_sink; M_cur = M_sink;
    } else if ((bid -= bs) < bk) {
        x_ptr = x_k; w_ptr = wk; out_bf16 = out_k; M_cur = M_k;
    } else if ((bid -= bk) < bv) {
        x_ptr = x_v; w_ptr = wv; out_bf16 = out_v; M_cur = M_v;
    } else if ((bid -= bv) < bkd) {
        x_ptr = x_k; w_ptr = wk_dyn; out_bf16 = out_kdyn; M_cur = M_kdyn;
    } else if ((bid -= bkd) < bvd) {
        x_ptr = x_v; w_ptr = wv_dyn; out_bf16 = out_vdyn; M_cur = M_vdyn;
    } else {
        return;
    }

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = bid * 24u + wid * 3u;
    if (r0 >= M_cur) return;

    if (r0 + 2u < M_cur) {
        float vals0[8], vals1[8], vals2[8];
        dot_bf16_3rows_b_warp32(
            x_ptr,
            w_ptr + (u64)r0 * D,
            w_ptr + (u64)(r0 + 1u) * D,
            w_ptr + (u64)(r0 + 2u) * D,
            D, B, lane, vals0, vals1, vals2
        );
        if (B == 4u) {
            if (lane < 4u) {
                const float v0 = (lane == 0u) ? vals0[0] : ((lane == 1u) ? vals0[1] : ((lane == 2u) ? vals0[2] : vals0[3]));
                const float v1 = (lane == 0u) ? vals1[0] : ((lane == 1u) ? vals1[1] : ((lane == 2u) ? vals1[2] : vals1[3]));
                const float v2 = (lane == 0u) ? vals2[0] : ((lane == 1u) ? vals2[1] : ((lane == 2u) ? vals2[2] : vals2[3]));
                const u64 base = (u64)lane * M_cur + r0;
                if (out_f32 != nullptr) {
                    out_f32[base]      = v0;
                    out_f32[base + 1u] = v1;
                    out_f32[base + 2u] = v2;
                } else {
                    out_bf16[base]      = f32_to_bf16(v0);
                    out_bf16[base + 1u] = f32_to_bf16(v1);
                    out_bf16[base + 2u] = f32_to_bf16(v2);
                }
            }
        } else if (lane == 0u) {
            if (out_f32 != nullptr) {
                for (u32 b = 0u; b < B; ++b) {
                    const u64 base = (u64)b * M_cur + r0;
                    out_f32[base]      = vals0[b];
                    out_f32[base + 1u] = vals1[b];
                    out_f32[base + 2u] = vals2[b];
                }
            } else {
                for (u32 b = 0u; b < B; ++b) {
                    const u64 base = (u64)b * M_cur + r0;
                    out_bf16[base]      = f32_to_bf16(vals0[b]);
                    out_bf16[base + 1u] = f32_to_bf16(vals1[b]);
                    out_bf16[base + 2u] = f32_to_bf16(vals2[b]);
                }
            }
        }
    } else if (r0 + 1u < M_cur) {
        float vals0[8], vals1[8];
        dot_bf16_2rows_b_warp32(x_ptr, w_ptr + (u64)r0 * D, w_ptr + (u64)(r0 + 1u) * D, D, B, lane, vals0, vals1);
        if (lane == 0u) {
            if (out_f32 != nullptr) {
                for (u32 b = 0u; b < B; ++b) {
                    const u64 base = (u64)b * M_cur + r0;
                    out_f32[base]      = vals0[b];
                    out_f32[base + 1u] = vals1[b];
                }
            } else {
                for (u32 b = 0u; b < B; ++b) {
                    const u64 base = (u64)b * M_cur + r0;
                    out_bf16[base]      = f32_to_bf16(vals0[b]);
                    out_bf16[base + 1u] = f32_to_bf16(vals1[b]);
                }
            }
        }
    } else {
        float vals[8];
        dot_bf16_1row_b_warp32(x_ptr, w_ptr + (u64)r0 * D, D, B, lane, vals);
        if (lane == 0u) {
            if (out_f32 != nullptr) {
                for (u32 b = 0u; b < B; ++b) {
                    out_f32[(u64)b * M_cur + r0] = vals[b];
                }
            } else {
                for (u32 b = 0u; b < B; ++b) {
                    out_bf16[(u64)b * M_cur + r0] = f32_to_bf16(vals[b]);
                }
            }
        }
    }
}

__device__ __forceinline__ void load_gated_wo_tile_to_lds(
    const u16* __restrict__ attn_out,
    const u16* __restrict__ gate_pre,
    u16* __restrict__ s_x,
    u32 B,
    u32 K,
    u32 k0,
    u32 k_len
) {
    if (((K & 7u) == 0u) && ((k0 & 7u) == 0u) && ((k_len & 7u) == 0u) &&
        ((((u64)attn_out | (u64)gate_pre) & 15ULL) == 0ULL)) {
        const u32x4* a4 = reinterpret_cast<const u32x4*>(attn_out);
        const u32x4* g4 = reinterpret_cast<const u32x4*>(gate_pre);
        u32x4* sx4 = reinterpret_cast<u32x4*>(s_x);
        const u32 K8 = K >> 3;
        const u32 k0_8 = k0 >> 3;
        const u32 kl_8 = k_len >> 3;
        const u32 total8 = B * kl_8;
        for (u32 v = threadIdx.x; v < total8; v += 256u) {
            const u32 b = v / kl_8;
            const u32 j8 = v - b * kl_8;
            const u32 src_idx = b * K8 + k0_8 + j8;
            const u32x4 av = a4[src_idx];
            const u32x4 gv = g4[src_idx];
            u32x4 outv;
            #pragma unroll
            for (u32 j = 0u; j < 4u; ++j) {
                float a0 = bf16_lo_to_f32(av[j]);
                float g0 = bf16_lo_to_f32(gv[j]);
                u32 b0 = (u32)f32_to_bf16(a0 * fast_sigmoid_f32_b(g0));
                float a1 = bf16_hi_to_f32(av[j]);
                float g1 = bf16_hi_to_f32(gv[j]);
                u32 b1 = (u32)f32_to_bf16(a1 * fast_sigmoid_f32_b(g1));
                outv[j] = b0 | (b1 << 16);
            }
            sx4[v] = outv;
        }
    } else {
        const u32 total = B * k_len;
        for (u32 idx = threadIdx.x; idx < total; idx += 256u) {
            const u32 b = idx / k_len;
            const u32 j = idx - b * k_len;
            const u64 src_idx = (u64)b * K + k0 + j;
            float a = bf16_to_f32(attn_out[src_idx]);
            float g = bf16_to_f32(gate_pre[src_idx]);
            s_x[idx] = f32_to_bf16(a * fast_sigmoid_f32_b(g));
        }
    }
}

// Batched Fused GatedOutput + Wo GEMM + Post-Wo ShortConv + FP32 Residual for B <= 8.
// K-tiled so dynamic LDS stays <= 16 KiB (e.g., 12 KiB for B=4, K=3072 -> all 288 WGs in 1 wave!).
// Block: (256, 1, 1) = 8 warps x 1 row/warp = 8 rows/block. Dynamic smem: B * K_tile * 2 bytes.
extern "C" __global__ __launch_bounds__(256) void gemv_gated_wo_b(
    const u16* __restrict__ attn_out, // [B, K]
    const u16* __restrict__ gate_pre, // [B, K]
    const u16* __restrict__ wo,       // [D, K]
    u16* __restrict__ out_bf16,       // [B, D] (used when sconv_w == nullptr)
    const u16* __restrict__ sconv_w,  // optional [D, K_conv] BF16
    float* __restrict__ state_io,     // optional [B, K_conv-1, D] FP32
    const float* __restrict__ res_in, // optional [B, D] FP32
    float* __restrict__ res_out,      // optional [B, D] FP32
    u32 B,
    u32 D,
    u32 K,
    u32 K_tile,
    u32 K_conv,
    u32 update_state
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u16* s_x = reinterpret_cast<u16*>(smem_raw);

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = blockIdx.x * 8u + wid;
    const u32 kt = (K_tile > 0u && K_tile < K) ? K_tile : K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k0 = 0u; k0 < K; k0 += kt) {
        const u32 k_len = (k0 + kt <= K) ? kt : (K - k0);
        load_gated_wo_tile_to_lds(attn_out, gate_pre, s_x, B, K, k0, k_len);
        __syncthreads();
        if (r0 < D) {
            dot_bf16_1row_b_warp32_accum(s_x, wo + (u64)r0 * K + k0, k_len, k_len, B, lane, acc);
        }
        if (k0 + kt < K) __syncthreads();
    }

    if (r0 >= D) return;
    float vals[8];
    for (u32 b = 0u; b < B; ++b) {
        vals[b] = warp_reduce_sum(acc[b]);
    }
    if (lane == 0u) {
        const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;
        for (u32 b = 0u; b < B; ++b) {
            if (sconv_w != nullptr) {
                float* st_b = (state_io != nullptr) ? (state_io + (u64)b * hist * D) : nullptr;
                const float* ri_b = (res_in != nullptr) ? (res_in + (u64)b * D) : nullptr;
                float* ro_b = res_out + (u64)b * D;
                apply_sconv_res_elem_t1(r0, vals[b], sconv_w, st_b, ri_b, ro_b, D, K_conv, update_state);
            } else {
                out_bf16[(u64)b * D + r0] = f32_to_bf16(vals[b]);
            }
        }
    }
}

// Batched LM Head GEMM + fused tanh softcap for B <= 8 (reads lm_head_w ONCE, 0 B LDS -> 4 WGs/CU!).
// Block: (256, 1, 1) = 8 warps x 2 rows/warp = 16 rows/block. Dynamic smem: 0 bytes.
extern "C" __global__ __launch_bounds__(256) void gemv_lm_head_b(
    const u16* __restrict__ x,      // [B, D]
    const u16* __restrict__ w,      // [V, D]
    float* __restrict__ out_f32,    // [B, V]
    u32 B,
    u32 V,
    u32 D,
    float softcap
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = blockIdx.x * 16u + wid * 2u;
    if (r0 >= V) return;

    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    if (r0 + 1u < V) {
        float vals0[8], vals1[8];
        dot_bf16_2rows_b_warp32(x, w + (u64)r0 * D, w + (u64)(r0 + 1u) * D, D, B, lane, vals0, vals1);
        if (lane == 0u) {
            for (u32 b = 0u; b < B; ++b) {
                float v0 = vals0[b];
                float v1 = vals1[b];
                if (softcap > 0.0f) {
                    v0 = softcap * fast_tanh_f32_b(v0 * inv_cap);
                    v1 = softcap * fast_tanh_f32_b(v1 * inv_cap);
                }
                const u64 base = (u64)b * V + r0;
                out_f32[base]      = v0;
                out_f32[base + 1u] = v1;
            }
        }
    } else {
        float vals[8];
        dot_bf16_1row_b_warp32(x, w + (u64)r0 * D, D, B, lane, vals);
        if (lane == 0u) {
            for (u32 b = 0u; b < B; ++b) {
                float v = vals[b];
                if (softcap > 0.0f) v = softcap * fast_tanh_f32_b(v * inv_cap);
                out_f32[(u64)b * V + r0] = v;
            }
        }
    }
}

__device__ __forceinline__ void lm_head_online_update(
    float raw_v,
    u32 row,
    float softcap,
    float inv_cap,
    u32 inv_temp_bits,
    float inv_temp,
    u64 step_seed,
    float& w_max,
    double& w_sum,
    float& w_key,
    u32& w_idx,
    float& w_pick_s
) {
    float v = raw_v;
    if (softcap > 0.0f) {
        v = softcap * fast_tanh_f32_b(v * inv_cap);
    }
    const float s = (inv_temp_bits == 0u) ? v : (v * inv_temp);
    if (s > -1e20f) {
        if (s > w_max) {
            if (w_sum > 0.0) {
                w_sum *= (double)exp2f((w_max - s) * 1.44269504088896340736f);
            }
            w_max = s;
            w_sum += 1.0;
        } else {
            w_sum += (double)exp2f((s - w_max) * 1.44269504088896340736f);
        }
        if (inv_temp_bits == 0u) {
            if (better_max_idx(s, row, w_key, w_idx)) {
                w_key = s;
                w_idx = row;
                w_pick_s = s;
            }
        } else {
            const u64 h = splitmix64_dev(step_seed ^ ((u64)row * 0x9E3779B97F4A7C15ULL));
            // Exact FP32 uniform in [2^-24, 1 - 2^-24] (23-bit mantissa -> strictly in (0, 1))
            const float u = ((float)(h >> 41) + 0.5f) * 1.1920928955078125e-7f;
            const float neg_ln_u = -logf(u);
            const float key = s - logf(neg_ln_u);
            if (better_max_idx(key, row, w_key, w_idx)) {
                w_key = key;
                w_idx = row;
                w_pick_s = s;
            }
        }
    }
}

__device__ __forceinline__ double shfl_xor_f64_b(double val, int mask) {
    union { double d; u32 u[2]; } in_u, out_u;
    in_u.d = val;
    out_u.u[0] = (u32)__shfl_xor((int)in_u.u[0], mask, 32);
    out_u.u[1] = (u32)__shfl_xor((int)in_u.u[1], mask, 32);
    return out_u.d;
}

// Fused LM Head GEMM + Softcap + Online Max/Argmax/Gumbel-Max + FP64-Accumulated SumExp (Stage 1).
// Eliminates writing & 2x-reading [B, V] FP32 logits (9.6 MB), zero inner-loop LDS traffic
// (parallel 2*B-lane online softmax + Gumbel-Max across r0 & r0+1 simultaneously!),
// and zero-bubble inter-row software prefetch across r0 iterations (4 WGs/CU, 1.5 KiB static LDS).
// Grid: (n_parts, 1, 1) with n_parts = min(384, (V+15)/16) -> 4 WGs/CU on 96 CUs.
// io_mode == 0: batch/verify layout [2]=inv_temp_bits, [4+2*b]=seed_lo, [5+2*b]=seed_hi.
// io_mode == 1: T=1 decode layout   [1]=inv_temp_bits, [2]=seed_lo,     [3]=seed_hi.
extern "C" __global__ __launch_bounds__(256) void gemv_lm_head_sample_stage1_b(
    const u16* __restrict__ x,         // [B, D]
    const u16* __restrict__ w,         // [V, D]
    const u32* __restrict__ io_params,
    float* __restrict__ part_max,      // [B, n_parts]
    float* __restrict__ part_key,      // [B, n_parts]
    u32* __restrict__ part_idx,        // [B, n_parts]
    float* __restrict__ part_pick_s,   // [B, n_parts]
    double* __restrict__ part_sum,     // [B, n_parts]
    u32 B,
    u32 V,
    u32 D,
    float softcap,
    u32 io_mode
) {
    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 n_parts = gridDim.x;
    const float NEG_INF = __uint_as_float(0xFF800000u);

    __shared__ float s_wmax[8][8];
    __shared__ float s_wkey[8][8];
    __shared__ u32 s_widx[8][8];
    __shared__ float s_wpick[8][8];
    __shared__ double s_wsum[8][8];

    const u32 inv_temp_bits = (io_mode == 0u) ? io_params[2] : io_params[1];
    const float inv_temp = (inv_temp_bits != 0u) ? __uint_as_float(inv_temp_bits) : 1.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    const u32 stride_r = n_parts * 16u;
    const u32 r_start = blockIdx.x * 16u + wid * 2u;
    const bool aligned = ((D & 7u) == 0u) && ((((u64)x | (u64)w) & 15ULL) == 0ULL);
    const u32x4 z4 = {0u, 0u, 0u, 0u};

    // Per-lane register-resident online accumulators:
    // For aligned B==4: lanes 0..3 own r0, lanes 4..7 own r0+1 (2x parallel tanh/exp2/FP64/Gumbel!).
    // For aligned B==1: lane 0 owns r0, lane 1 owns r0+1.
    float my_max = NEG_INF;
    double my_sum = 0.0;
    float my_key = NEG_INF;
    u32 my_idx = 0xFFFFFFFFu;
    float my_pick_s = NEG_INF;
    u64 my_seed = 0ULL;
    if (inv_temp_bits != 0u) {
        if (aligned && B == 4u && lane < 8u) {
            const u32 b_own = lane & 3u;
            if (io_mode == 0u) {
                my_seed = ((u64)io_params[5u + 2u * b_own] << 32) | (u64)io_params[4u + 2u * b_own];
            } else {
                my_seed = ((u64)io_params[3] << 32) | (u64)io_params[2];
            }
        } else if (aligned && B == 1u && lane < 2u) {
            if (io_mode == 0u) {
                my_seed = ((u64)io_params[5] << 32) | (u64)io_params[4];
            } else {
                my_seed = ((u64)io_params[3] << 32) | (u64)io_params[2];
            }
        } else if (lane < B) {
            if (io_mode == 0u) {
                my_seed = ((u64)io_params[5u + 2u * lane] << 32) | (u64)io_params[4u + 2u * lane];
            } else {
                my_seed = ((u64)io_params[3] << 32) | (u64)io_params[2];
            }
        }
    }

    if (aligned && B == 4u) {
        if (r_start < V) {
            const u32 n8 = D >> 3;
            const u32x4* sx4 = reinterpret_cast<const u32x4*>(x);
            const u32x4* w4_all = reinterpret_cast<const u32x4*>(w);
            const bool has_pair0 = (r_start + 1u < V);
            u32x4 wv0_cur = (lane < n8) ? w4_all[(u64)r_start * n8 + lane] : z4;
            u32x4 wv1_cur = (has_pair0 && lane < n8) ? w4_all[(u64)(r_start + 1u) * n8 + lane] : z4;

            for (u32 r0 = r_start; r0 < V; r0 += stride_r) {
                const bool has_pair = (r0 + 1u < V);
                const u32 r_nxt = r0 + stride_r;
                const bool has_nxt = (r_nxt < V);
                const bool has_nxt_pair = (r_nxt + 1u < V);
                const u32x4* w4_0 = w4_all + (u64)r0 * n8;
                const u32x4* w4_1 = w4_all + (u64)(r0 + 1u) * n8;

                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

                if (lane < n8) {
                    for (u32 k = lane; k < n8; k += 32u) {
                        const u32 kn = k + 32u;
                        u32x4 wv0_nxt = z4;
                        u32x4 wv1_nxt = z4;
                        if (kn < n8) {
                            wv0_nxt = w4_0[kn];
                            if (has_pair) wv1_nxt = w4_1[kn];
                        } else if (has_nxt) {
                            // Zero-bubble inter-row prefetch overlaps DRAM latency with reductions + online sampler!
                            wv0_nxt = w4_all[(u64)r_nxt * n8 + lane];
                            if (has_nxt_pair) wv1_nxt = w4_all[(u64)(r_nxt + 1u) * n8 + lane];
                        }
                        const u32x4 x0 = sx4[k];
                        const u32x4 x1 = sx4[n8 + k];
                        const u32x4 x2 = sx4[2u * n8 + k];
                        const u32x4 x3 = sx4[3u * n8 + k];
                        a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                        a01 = dot2_f32_bf16(x1[0], wv0_cur[0], a01); a11 = dot2_f32_bf16(x1[0], wv1_cur[0], a11);
                        a02 = dot2_f32_bf16(x2[0], wv0_cur[0], a02); a12 = dot2_f32_bf16(x2[0], wv1_cur[0], a12);
                        a03 = dot2_f32_bf16(x3[0], wv0_cur[0], a03); a13 = dot2_f32_bf16(x3[0], wv1_cur[0], a13);

                        a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                        a01 = dot2_f32_bf16(x1[1], wv0_cur[1], a01); a11 = dot2_f32_bf16(x1[1], wv1_cur[1], a11);
                        a02 = dot2_f32_bf16(x2[1], wv0_cur[1], a02); a12 = dot2_f32_bf16(x2[1], wv1_cur[1], a12);
                        a03 = dot2_f32_bf16(x3[1], wv0_cur[1], a03); a13 = dot2_f32_bf16(x3[1], wv1_cur[1], a13);

                        a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                        a01 = dot2_f32_bf16(x1[2], wv0_cur[2], a01); a11 = dot2_f32_bf16(x1[2], wv1_cur[2], a11);
                        a02 = dot2_f32_bf16(x2[2], wv0_cur[2], a02); a12 = dot2_f32_bf16(x2[2], wv1_cur[2], a12);
                        a03 = dot2_f32_bf16(x3[2], wv0_cur[2], a03); a13 = dot2_f32_bf16(x3[2], wv1_cur[2], a13);

                        a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                        a01 = dot2_f32_bf16(x1[3], wv0_cur[3], a01); a11 = dot2_f32_bf16(x1[3], wv1_cur[3], a11);
                        a02 = dot2_f32_bf16(x2[3], wv0_cur[3], a02); a12 = dot2_f32_bf16(x2[3], wv1_cur[3], a12);
                        a03 = dot2_f32_bf16(x3[3], wv0_cur[3], a03); a13 = dot2_f32_bf16(x3[3], wv1_cur[3], a13);

                        wv0_cur = wv0_nxt;
                        wv1_cur = wv1_nxt;
                    }
                }
                const float v00 = warp_reduce_sum(a00); const float v10 = has_pair ? warp_reduce_sum(a10) : 0.0f;
                const float v01 = warp_reduce_sum(a01); const float v11 = has_pair ? warp_reduce_sum(a11) : 0.0f;
                const float v02 = warp_reduce_sum(a02); const float v12 = has_pair ? warp_reduce_sum(a12) : 0.0f;
                const float v03 = warp_reduce_sum(a03); const float v13 = has_pair ? warp_reduce_sum(a13) : 0.0f;

                if (lane < 8u) {
                    const bool is_r1 = (lane >= 4u);
                    if (!is_r1 || has_pair) {
                        const u32 b_own = lane & 3u;
                        const float my_v = !is_r1
                            ? ((b_own == 0u) ? v00 : ((b_own == 1u) ? v01 : ((b_own == 2u) ? v02 : v03)))
                            : ((b_own == 0u) ? v10 : ((b_own == 1u) ? v11 : ((b_own == 2u) ? v12 : v13)));
                        lm_head_online_update(my_v, is_r1 ? (r0 + 1u) : r0, softcap, inv_cap, inv_temp_bits, inv_temp, my_seed, my_max, my_sum, my_key, my_idx, my_pick_s);
                    }
                }
            }
        }
        // Merge odd-row lanes (4..7) into even-row lanes (0..3) once with exact FP64 LSE rescale!
        {
            const float o_max  = __shfl_xor(my_max, 4, 32);
            const double o_sum = shfl_xor_f64_b(my_sum, 4);
            const float o_key  = __shfl_xor(my_key, 4, 32);
            const u32 o_idx    = (u32)__shfl_xor((int)my_idx, 4, 32);
            const float o_pick = __shfl_xor(my_pick_s, 4, 32);
            if (lane < 4u && o_sum > 0.0 && o_max > -1e20f) {
                if (my_sum > 0.0 && my_max > -1e20f) {
                    const float m_new = fmaxf(my_max, o_max);
                    my_sum = my_sum * exp((double)my_max - (double)m_new)
                           + o_sum  * exp((double)o_max  - (double)m_new);
                    my_max = m_new;
                } else {
                    my_max = o_max;
                    my_sum = o_sum;
                }
                if (better_max_idx(o_key, o_idx, my_key, my_idx)) {
                    my_key = o_key;
                    my_idx = o_idx;
                    my_pick_s = o_pick;
                }
            }
        }
    } else if (aligned && B == 1u) {
        if (r_start < V) {
            const u32 n8 = D >> 3;
            const u32x4* sx4 = reinterpret_cast<const u32x4*>(x);
            const u32x4* w4_all = reinterpret_cast<const u32x4*>(w);
            const bool has_pair0 = (r_start + 1u < V);
            u32x4 wv0_cur = (lane < n8) ? w4_all[(u64)r_start * n8 + lane] : z4;
            u32x4 wv1_cur = (has_pair0 && lane < n8) ? w4_all[(u64)(r_start + 1u) * n8 + lane] : z4;

            for (u32 r0 = r_start; r0 < V; r0 += stride_r) {
                const bool has_pair = (r0 + 1u < V);
                const u32 r_nxt = r0 + stride_r;
                const bool has_nxt = (r_nxt < V);
                const bool has_nxt_pair = (r_nxt + 1u < V);
                const u32x4* w4_0 = w4_all + (u64)r0 * n8;
                const u32x4* w4_1 = w4_all + (u64)(r0 + 1u) * n8;

                float a00 = 0.0f, a10 = 0.0f;
                if (lane < n8) {
                    for (u32 k = lane; k < n8; k += 32u) {
                        const u32 kn = k + 32u;
                        u32x4 wv0_nxt = z4;
                        u32x4 wv1_nxt = z4;
                        if (kn < n8) {
                            wv0_nxt = w4_0[kn];
                            if (has_pair) wv1_nxt = w4_1[kn];
                        } else if (has_nxt) {
                            wv0_nxt = w4_all[(u64)r_nxt * n8 + lane];
                            if (has_nxt_pair) wv1_nxt = w4_all[(u64)(r_nxt + 1u) * n8 + lane];
                        }
                        const u32x4 x0 = sx4[k];
                        a00 = dot2_f32_bf16(x0[0], wv0_cur[0], a00); a10 = dot2_f32_bf16(x0[0], wv1_cur[0], a10);
                        a00 = dot2_f32_bf16(x0[1], wv0_cur[1], a00); a10 = dot2_f32_bf16(x0[1], wv1_cur[1], a10);
                        a00 = dot2_f32_bf16(x0[2], wv0_cur[2], a00); a10 = dot2_f32_bf16(x0[2], wv1_cur[2], a10);
                        a00 = dot2_f32_bf16(x0[3], wv0_cur[3], a00); a10 = dot2_f32_bf16(x0[3], wv1_cur[3], a10);
                        wv0_cur = wv0_nxt;
                        wv1_cur = wv1_nxt;
                    }
                }
                const float v00 = warp_reduce_sum(a00);
                const float v10 = has_pair ? warp_reduce_sum(a10) : 0.0f;
                if (lane < 2u) {
                    if (lane == 0u || has_pair) {
                        lm_head_online_update((lane == 0u) ? v00 : v10, (lane == 0u) ? r0 : (r0 + 1u), softcap, inv_cap, inv_temp_bits, inv_temp, my_seed, my_max, my_sum, my_key, my_idx, my_pick_s);
                    }
                }
            }
        }
        {
            const float o_max  = __shfl_xor(my_max, 1, 32);
            const double o_sum = shfl_xor_f64_b(my_sum, 1);
            const float o_key  = __shfl_xor(my_key, 1, 32);
            const u32 o_idx    = (u32)__shfl_xor((int)my_idx, 1, 32);
            const float o_pick = __shfl_xor(my_pick_s, 1, 32);
            if (lane == 0u && o_sum > 0.0 && o_max > -1e20f) {
                if (my_sum > 0.0 && my_max > -1e20f) {
                    const float m_new = fmaxf(my_max, o_max);
                    my_sum = my_sum * exp((double)my_max - (double)m_new)
                           + o_sum  * exp((double)o_max  - (double)m_new);
                    my_max = m_new;
                } else {
                    my_max = o_max;
                    my_sum = o_sum;
                }
                if (better_max_idx(o_key, o_idx, my_key, my_idx)) {
                    my_key = o_key;
                    my_idx = o_idx;
                    my_pick_s = o_pick;
                }
            }
        }
    } else {
        for (u32 r0 = r_start; r0 < V; r0 += stride_r) {
            if (r0 + 1u < V) {
                float vals0[8], vals1[8];
                dot_bf16_2rows_b_warp32(x, w + (u64)r0 * D, w + (u64)(r0 + 1u) * D, D, B, lane, vals0, vals1);
                if (lane < B) {
                    lm_head_online_update(vals0[lane], r0,      softcap, inv_cap, inv_temp_bits, inv_temp, my_seed, my_max, my_sum, my_key, my_idx, my_pick_s);
                    lm_head_online_update(vals1[lane], r0 + 1u, softcap, inv_cap, inv_temp_bits, inv_temp, my_seed, my_max, my_sum, my_key, my_idx, my_pick_s);
                }
            } else {
                float vals[8];
                dot_bf16_1row_b_warp32(x, w + (u64)r0 * D, D, B, lane, vals);
                if (lane < B) {
                    lm_head_online_update(vals[lane], r0, softcap, inv_cap, inv_temp_bits, inv_temp, my_seed, my_max, my_sum, my_key, my_idx, my_pick_s);
                }
            }
        }
    }

    if (lane < B) {
        s_wmax[wid][lane] = my_max;
        s_wsum[wid][lane] = my_sum;
        s_wkey[wid][lane] = my_key;
        s_widx[wid][lane] = my_idx;
        s_wpick[wid][lane] = my_pick_s;
    }
    __syncthreads();

    if (tid < B) {
        const u32 b = tid;
        float blk_max = NEG_INF;
        float blk_key = NEG_INF;
        u32 blk_idx = 0xFFFFFFFFu;
        float blk_pick_s = NEG_INF;
        #pragma unroll
        for (u32 w0 = 0u; w0 < 8u; ++w0) {
            if (s_wmax[w0][b] > blk_max) blk_max = s_wmax[w0][b];
            if (better_max_idx(s_wkey[w0][b], s_widx[w0][b], blk_key, blk_idx)) {
                blk_key = s_wkey[w0][b];
                blk_idx = s_widx[w0][b];
                blk_pick_s = s_wpick[w0][b];
            }
        }
        double blk_sum = 0.0;
        if (blk_max > -1e20f) {
            #pragma unroll
            for (u32 w0 = 0u; w0 < 8u; ++w0) {
                if (s_wsum[w0][b] > 0.0 && s_wmax[w0][b] > -1e20f) {
                    blk_sum += s_wsum[w0][b] * exp((double)s_wmax[w0][b] - (double)blk_max);
                }
            }
        }
        const u32 part_off = b * n_parts + blockIdx.x;
        part_max[part_off] = blk_max;
        part_key[part_off] = blk_key;
        part_idx[part_off] = blk_idx;
        part_pick_s[part_off] = blk_pick_s;
        part_sum[part_off] = blk_sum;
    }
}

// Batched MoE Router GEMV for B <= 8 (reads router_w ONCE, 0 B LDS!).
// Block: (64, 1, 1) = 2 warps (1 expert/warp). Grid: ((E + 1) / 2, 1, 1). Dynamic smem: 0 bytes.
extern "C" __global__ void moe_router_gemv_b(
    const u16* __restrict__ x_bf16,      // [B, D]
    const u16* __restrict__ router_w,    // [E, D]
    const float* __restrict__ gate_bias, // [E] nullable
    float* __restrict__ sig_out,         // [B, E]
    float* __restrict__ sel_out,         // [B, E]
    u32 B,
    u32 D,
    u32 E
) {
    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 e = blockIdx.x * 2u + wid;
    if (e >= E) return;

    float vals[8];
    dot_bf16_1row_b_warp32(x_bf16, router_w + (u64)e * D, D, B, lane, vals);
    if (lane == 0u) {
        const float bias = (gate_bias != nullptr) ? gate_bias[e] : 0.0f;
        for (u32 b = 0u; b < B; ++b) {
            const float s = fast_sigmoid_f32_b(vals[b]);
            sig_out[(u64)b * E + e] = s;
            sel_out[(u64)b * E + e] = s + bias;
        }
    }
}

// 1-warp exact expert deduplication across B <= 8 sequences (max B * K_top <= 128).
extern "C" __global__ void moe_batch_dedup_experts(
    const int* __restrict__ topk_indices, // [B, K_top]
    int* __restrict__ uniq_exp,           // [B * K_top] (-1 if unused)
    u32* __restrict__ uniq_bmask,         // [B * K_top] bitmask of active sequences
    int* __restrict__ uniq_kslot,         // [B * K_top, 8] k-index per sequence (-1 if inactive)
    u32* __restrict__ n_uniq_out,         // [1]
    u32 B,
    u32 K_top
) {
    __shared__ int s_exp[128];
    __shared__ u32 s_mask[128];
    __shared__ int s_kslot[128 * 8];
    __shared__ u32 s_n_uniq;

    const u32 max_slots = B * K_top;
    for (u32 i = threadIdx.x; i < max_slots * 8u; i += 32u) {
        s_kslot[i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        u32 n_uniq = 0u;
        for (u32 b = 0u; b < B; ++b) {
            for (u32 k = 0u; k < K_top; ++k) {
                int e = topk_indices[b * K_top + k];
                u32 found = n_uniq;
                for (u32 u = 0u; u < n_uniq; ++u) {
                    if (s_exp[u] == e) {
                        found = u;
                        break;
                    }
                }
                if (found == n_uniq) {
                    s_exp[n_uniq] = e;
                    s_mask[n_uniq] = (1u << b);
                    s_kslot[n_uniq * 8u + b] = (int)k;
                    ++n_uniq;
                } else {
                    s_mask[found] |= (1u << b);
                    s_kslot[found * 8u + b] = (int)k;
                }
            }
        }
        s_n_uniq = n_uniq;
        n_uniq_out[0] = n_uniq;
    }
    __syncthreads();

    const u32 n_uniq = s_n_uniq;
    for (u32 u = threadIdx.x; u < max_slots; u += 32u) {
        if (u < n_uniq) {
            uniq_exp[u] = s_exp[u];
            uniq_bmask[u] = s_mask[u];
        } else {
            uniq_exp[u] = -1;
            uniq_bmask[u] = 0u;
        }
    }
    for (u32 i = threadIdx.x; i < max_slots * 8u; i += 32u) {
        const u32 u = i >> 3;
        uniq_kslot[i] = (u < n_uniq) ? s_kslot[i] : -1;
    }
}

// Fused 1-block Top-K + RouteScale + O(1) Expert Deduplication for B <= 8, E <= 512, K_top <= 16.
// Eliminates separate topk + dedup kernel launches (saves 48 serialized launches per B=4 step!).
// Grid: (1, 1, 1), Block: (256, 1, 1) = 8 warps (1 warp per sequence b < B).
extern "C" __global__ __launch_bounds__(256) void moe_router_topk_dedup_b(
    const float* __restrict__ sig_in,     // [B, E]
    const float* __restrict__ sel_in,     // [B, E]
    int* __restrict__ topk_indices,       // [B, K_top]
    float* __restrict__ topk_weights,     // [B, K_top]
    int* __restrict__ uniq_exp,           // [B * K_top]
    u32* __restrict__ uniq_bmask,         // [B * K_top]
    int* __restrict__ uniq_kslot,         // [B * K_top, 8]
    u32* __restrict__ n_uniq_out,         // [1]
    u32 B,
    int E,
    int K_top,
    float route_scale
) {
    __shared__ int s_topk[8 * 16];
    __shared__ int s_e2u[512];
    __shared__ int s_exp[128];
    __shared__ u32 s_mask[128];
    __shared__ int s_kslot[128 * 8];
    __shared__ u32 s_n_uniq;

    const u32 tid = threadIdx.x;
    const u32 wid = tid >> 5;
    const int lane = (int)(tid & 31u);
    const u32 max_slots = B * (u32)K_top;

    for (u32 i = tid; i < 512u; i += 256u) s_e2u[i] = -1;
    for (u32 i = tid; i < max_slots * 8u; i += 256u) s_kslot[i] = -1;

    if (wid < B) {
        const float* sig_b = sig_in + (long long)wid * E;
        const float* sel_b = sel_in + (long long)wid * E;
        float reg_sig[16];
        float reg_sel[16];
        const int n_iters = (E + 31) >> 5;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            if (e < E) {
                reg_sig[it] = sig_b[e];
                reg_sel[it] = sel_b[e];
            } else {
                reg_sig[it] = 0.0f;
                reg_sel[it] = -3.402823466e+38f;
            }
        }
        int chosen_idx[16];
        float chosen_sig[16];
        float sum_w = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            float best_val = -3.402823466e+38f;
            int best_e = E;
            for (int it = 0; it < n_iters; ++it) {
                int e = it * 32 + lane;
                float v = reg_sel[it];
                if (e < E && (v > best_val || (v == best_val && e < best_e))) {
                    best_val = v;
                    best_e = e;
                }
            }
            warp_reduce_max_idx_32(best_val, best_e);
            float win_sig = 0.0f;
            for (int it = 0; it < n_iters; ++it) {
                int e = it * 32 + lane;
                if (e == best_e) {
                    win_sig = reg_sig[it];
                    reg_sel[it] = -3.402823466e+38f;
                }
            }
            win_sig = warp_reduce_sum(win_sig);
            chosen_idx[k] = best_e;
            chosen_sig[k] = win_sig;
            sum_w += win_sig;
        }
        if (lane == 0) {
            const float inv_denom = route_scale / (sum_w + 1e-20f);
            int* ti_b = topk_indices + (long long)wid * K_top;
            float* tw_b = topk_weights + (long long)wid * K_top;
            for (int k = 0; k < K_top; ++k) {
                ti_b[k] = chosen_idx[k];
                tw_b[k] = chosen_sig[k] * inv_denom;
                s_topk[wid * 16u + (u32)k] = chosen_idx[k];
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        u32 n_uniq = 0u;
        for (u32 b = 0u; b < B; ++b) {
            for (u32 k = 0u; k < (u32)K_top; ++k) {
                const int e = s_topk[b * 16u + k];
                int u = (e >= 0 && e < 512) ? s_e2u[e] : -1;
                if (u < 0) {
                    u = (int)n_uniq;
                    if (e >= 0 && e < 512) s_e2u[e] = u;
                    s_exp[n_uniq] = e;
                    s_mask[n_uniq] = (1u << b);
                    s_kslot[n_uniq * 8u + b] = (int)k;
                    ++n_uniq;
                } else {
                    s_mask[u] |= (1u << b);
                    s_kslot[(u32)u * 8u + b] = (int)k;
                }
            }
        }
        s_n_uniq = n_uniq;
        n_uniq_out[0] = n_uniq;
    }
    __syncthreads();

    const u32 n_uniq = s_n_uniq;
    for (u32 u = tid; u < max_slots; u += 256u) {
        if (u < n_uniq) {
            uniq_exp[u] = s_exp[u];
            uniq_bmask[u] = s_mask[u];
        } else {
            uniq_exp[u] = -1;
            uniq_bmask[u] = 0u;
        }
    }
    for (u32 i = tid; i < max_slots * 8u; i += 256u) {
        const u32 u = i >> 3;
        uniq_kslot[i] = (u < n_uniq) ? s_kslot[i] : -1;
    }
}

__device__ __forceinline__ void w13_dedup_emit_b(
    float ga,
    float ua,
    float post_scale,
    int lane,
    u32 u,
    u32 b,
    int i,
    int I,
    int K_top,
    const int* __restrict__ uniq_kslot,
    u16* __restrict__ act_bf16,
    float gate_cap,
    float up_cap
) {
    const float gv = warp_reduce_sum(ga) * post_scale;
    const float uv = warp_reduce_sum(ua) * post_scale;
    if (lane == 0) {
        const int ks = uniq_kslot[u * 8u + b];
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
        const float sig  = fast_sigmoid_f32_b(gv);
        act_bf16[((long long)b * K_top + ks) * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

__device__ __forceinline__ void w13_dot_16_b(
    const u32x4* __restrict__ x4_row,
    int blk,
    const u32 wg_b[8],
    const u32 wu_b[8],
    float sc_g,
    float sc_u,
    float& ga,
    float& ua
) {
    const u32x4 xlo = x4_row[blk << 1];
    const u32x4 xhi = x4_row[(blk << 1) | 1];
    float dg = dot2_f32_bf16(xlo[0], wg_b[0], 0.0f);
    float du = dot2_f32_bf16(xlo[0], wu_b[0], 0.0f);
    dg = dot2_f32_bf16(xlo[1], wg_b[1], dg); du = dot2_f32_bf16(xlo[1], wu_b[1], du);
    dg = dot2_f32_bf16(xlo[2], wg_b[2], dg); du = dot2_f32_bf16(xlo[2], wu_b[2], du);
    dg = dot2_f32_bf16(xlo[3], wg_b[3], dg); du = dot2_f32_bf16(xlo[3], wu_b[3], du);
    dg = dot2_f32_bf16(xhi[0], wg_b[4], dg); du = dot2_f32_bf16(xhi[0], wu_b[4], du);
    dg = dot2_f32_bf16(xhi[1], wg_b[5], dg); du = dot2_f32_bf16(xhi[1], wu_b[5], du);
    dg = dot2_f32_bf16(xhi[2], wg_b[6], dg); du = dot2_f32_bf16(xhi[2], wu_b[6], du);
    dg = dot2_f32_bf16(xhi[3], wg_b[7], dg); du = dot2_f32_bf16(xhi[3], wu_b[7], du);
    ga = fmaf(dg, sc_g, ga);
    ua = fmaf(du, sc_u, ua);
}

// Batched Deduplicated MoE W13 + Softcapped SwiGLU for B <= 8 (reads each unique expert's W13 ONCE!).
// ZERO dynamic LDS (only 2 KiB static LUT -> 4 WGs/CU = 32 waves/CU!), direct L0/L1 x_bf16 reads,
// 2x software-pipelined weight prefetch, hoisted o_scale, zero scratch spills!
// Grid: ((I + 7) / 8, B * K_top, 1), Block: (256, 1, 1). Dynamic smem: 0 bytes.
extern "C" __global__ __launch_bounds__(256) void moe_decode_w13_swiglu_dedup_b(
    const u16* __restrict__ x_bf16,             // [B, D]
    const unsigned char* __restrict__ w13_data, // [E, 2*I, D]
    const unsigned char* __restrict__ w13_scales,
    const float* __restrict__ w13_amax,
    const int* __restrict__ uniq_exp,           // [B * K_top]
    const u32* __restrict__ uniq_bmask,         // [B * K_top]
    const int* __restrict__ uniq_kslot,         // [B * K_top, 8]
    u16* __restrict__ act_bf16,                 // [B, K_top, I]
    u32 B,
    int D,
    int I,
    int K_top,
    int expert_format,
    float outer_scale_denominator,
    float gate_cap,
    float up_cap
) {
    const u32 u = blockIdx.y;
    const int e = uniq_exp[u];
    const u32 bmask = uniq_bmask[u];
    if (e < 0 || bmask == 0u) return;

    __shared__ u32 s_lut0[256];
    __shared__ u32 s_lut1[256];
    if (expert_format == 1) {
        s_lut0[threadIdx.x] = e2m1_pair_to_bf16x2(threadIdx.x);
        s_lut1[threadIdx.x] = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        __syncthreads();
    } else if (expert_format == 2) {
        const u32 fbits = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        s_lut0[threadIdx.x] = fbits >> 16;
        s_lut1[threadIdx.x] = fbits & 0xFFFF0000u;
        __syncthreads();
    }

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int i = (int)blockIdx.x * 8 + wid;
    if (i >= I) return;

    const u32 n_act = (u32)__builtin_popcount(bmask);
    u32 m_rem = bmask;
    const u32 b0 = (u32)__builtin_ctz(m_rem); m_rem &= m_rem - 1u;
    const u32 b1 = (n_act > 1u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 1u) m_rem &= m_rem - 1u;
    const u32 b2 = (n_act > 2u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 2u) m_rem &= m_rem - 1u;
    const u32 b3 = (n_act > 3u) ? (u32)__builtin_ctz(m_rem) : 0u;

    const long long gate_row = (long long)e * (2LL * I) + i;
    const long long up_row   = gate_row + I;
    const int stride_x4 = D >> 3;
    const bool x_aligned = ((D & 7) == 0) && ((((u64)x_bf16) & 15ULL) == 0ULL);

    if (expert_format == 1 && x_aligned) {
        const float* s_e4m3_f = reinterpret_cast<const float*>(s_lut1);
        const float post_scale = (w13_amax != nullptr) ? (w13_amax[e] / outer_scale_denominator) : 1.0f;
        const long long half_d = (long long)(D >> 1);
        const long long blk_d  = (long long)(D >> 4);
        const u32x2* wg_pk = reinterpret_cast<const u32x2*>(w13_data + gate_row * half_d);
        const u32x2* wu_pk = reinterpret_cast<const u32x2*>(w13_data + up_row * half_d);
        const unsigned char* sg = w13_scales + gate_row * blk_d;
        const unsigned char* su = w13_scales + up_row * blk_d;
        const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
        const int n_blocks = D >> 4;

        if (n_act == 1u) {
            float ga0 = 0.0f, ua0 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x2 pg_cur = wg_pk[lane];
                u32x2 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane];
                unsigned char su_cur = su[lane];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x2 pg_nxt = {0u, 0u}, pu_nxt = {0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt];
                        pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt];
                        su_nxt = su[nxt];
                    }
                    const float sc_g = s_e4m3_f[sg_cur];
                    const float sc_u = s_e4m3_f[su_cur];
                    const u32x4 xlo = x4_0[blk << 1];
                    const u32x4 xhi = x4_0[(blk << 1) | 1];
                    const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                    const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                    float dg = dot2_f32_bf16(xlo[0], s_lut0[ g0        & 0xFFu], 0.0f);
                    float du = dot2_f32_bf16(xlo[0], s_lut0[ u0        & 0xFFu], 0.0f);
                    dg = dot2_f32_bf16(xlo[1], s_lut0[(g0 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xlo[1], s_lut0[(u0 >>  8) & 0xFFu], du);
                    dg = dot2_f32_bf16(xlo[2], s_lut0[(g0 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xlo[2], s_lut0[(u0 >> 16) & 0xFFu], du);
                    dg = dot2_f32_bf16(xlo[3], s_lut0[ g0 >> 24         ], dg); du = dot2_f32_bf16(xlo[3], s_lut0[ u0 >> 24         ], du);
                    dg = dot2_f32_bf16(xhi[0], s_lut0[ g1        & 0xFFu], dg); du = dot2_f32_bf16(xhi[0], s_lut0[ u1        & 0xFFu], du);
                    dg = dot2_f32_bf16(xhi[1], s_lut0[(g1 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xhi[1], s_lut0[(u1 >>  8) & 0xFFu], du);
                    dg = dot2_f32_bf16(xhi[2], s_lut0[(g1 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xhi[2], s_lut0[(u1 >> 16) & 0xFFu], du);
                    dg = dot2_f32_bf16(xhi[3], s_lut0[ g1 >> 24         ], dg); du = dot2_f32_bf16(xhi[3], s_lut0[ u1 >> 24         ], du);
                    ga0 = fmaf(dg, sc_g, ga0);
                    ua0 = fmaf(du, sc_u, ua0);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, post_scale, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else if (n_act == 2u) {
            float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x2 pg_cur = wg_pk[lane];
                u32x2 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane];
                unsigned char su_cur = su[lane];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x2 pg_nxt = {0u, 0u}, pu_nxt = {0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt];    su_nxt = su[nxt];
                    }
                    const float sc_g = s_e4m3_f[sg_cur];
                    const float sc_u = s_e4m3_f[su_cur];
                    const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                    const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                    const u32 wg_b[8] = {
                        s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                        s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                        s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                        s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                    };
                    const u32 wu_b[8] = {
                        s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                        s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                        s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                        s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                    };
                    w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                    w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, post_scale, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga1, ua1, post_scale, lane, u, b1, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else if (n_act == 3u) {
            float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f, ga2 = 0.0f, ua2 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            const u32x4* x4_2 = x4_all + (u64)b2 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x2 pg_cur = wg_pk[lane];
                u32x2 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane];
                unsigned char su_cur = su[lane];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x2 pg_nxt = {0u, 0u}, pu_nxt = {0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt];    su_nxt = su[nxt];
                    }
                    const float sc_g = s_e4m3_f[sg_cur];
                    const float sc_u = s_e4m3_f[su_cur];
                    const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                    const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                    const u32 wg_b[8] = {
                        s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                        s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                        s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                        s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                    };
                    const u32 wu_b[8] = {
                        s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                        s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                        s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                        s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                    };
                    w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                    w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, post_scale, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga1, ua1, post_scale, lane, u, b1, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga2, ua2, post_scale, lane, u, b2, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else if (n_act == 4u) {
            float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
            float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            const u32x4* x4_2 = x4_all + (u64)b2 * (u32)stride_x4;
            const u32x4* x4_3 = x4_all + (u64)b3 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x2 pg_cur = wg_pk[lane];
                u32x2 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane];
                unsigned char su_cur = su[lane];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x2 pg_nxt = {0u, 0u}, pu_nxt = {0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt];    su_nxt = su[nxt];
                    }
                    const float sc_g = s_e4m3_f[sg_cur];
                    const float sc_u = s_e4m3_f[su_cur];
                    const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                    const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                    const u32 wg_b[8] = {
                        s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                        s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                        s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                        s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                    };
                    const u32 wu_b[8] = {
                        s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                        s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                        s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                        s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                    };
                    w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                    w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                    w13_dot_16_b(x4_3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, post_scale, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga1, ua1, post_scale, lane, u, b1, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga2, ua2, post_scale, lane, u, b2, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga3, ua3, post_scale, lane, u, b3, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else {
            // 5 <= n_act <= 8 (rare B > 4 case)
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk = lane; blk < n_blocks; blk += 32) {
                const u32x2 pg = wg_pk[blk];
                const u32x2 pu = wu_pk[blk];
                const float sc_g = s_e4m3_f[sg[blk]];
                const float sc_u = s_e4m3_f[su[blk]];
                const u32 g0 = pg[0], g1 = pg[1];
                const u32 u0 = pu[0], u1 = pu[1];
                const u32 wg_b[8] = {
                    s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                    s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                    s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                    s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                };
                const u32 wu_b[8] = {
                    s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                    s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                    s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                    s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                };
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w13_dot_16_b(x4_all + (u64)b * (u32)stride_x4, blk, wg_b, wu_b, sc_g, sc_u, g_acc[b], u_acc[b]);
                    }
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                if ((bmask >> b) & 1u) {
                    w13_dedup_emit_b(g_acc[b], u_acc[b], post_scale, lane, u, b, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
                }
            }
            return;
        }
    }

    if (expert_format == 2 && x_aligned) {
        const int scale_cols = (D + 31) >> 5;
        const u32x4* wg_pk = reinterpret_cast<const u32x4*>(w13_data + gate_row * D);
        const u32x4* wu_pk = reinterpret_cast<const u32x4*>(w13_data + up_row * D);
        const unsigned char* sg = w13_scales + gate_row * scale_cols;
        const unsigned char* su = w13_scales + up_row * scale_cols;
        const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
        const int n_blocks = D >> 4;

        if (n_act == 1u) {
            float ga0 = 0.0f, ua0 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x4 pg_cur = wg_pk[lane];
                u32x4 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane >> 1];
                unsigned char su_cur = su[lane >> 1];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x4 pg_nxt = {0u, 0u, 0u, 0u}, pu_nxt = {0u, 0u, 0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt >> 1]; su_nxt = su[nxt >> 1];
                    }
                    const float sc_g = ue8m0_to_f32_b(sg_cur);
                    const float sc_u = ue8m0_to_f32_b(su_cur);
                    const u32x4 xlo = x4_0[blk << 1];
                    const u32x4 xhi = x4_0[(blk << 1) | 1];
                    float dg = 0.0f, du = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const u32 gw = pg_cur[q], uw = pu_cur[q];
                        dg = dot2_f32_bf16(xlo[2 * q],     s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu], dg);
                        du = dot2_f32_bf16(xlo[2 * q],     s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu], du);
                        dg = dot2_f32_bf16(xlo[2 * q + 1], s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ], dg);
                        du = dot2_f32_bf16(xlo[2 * q + 1], s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ], du);
                    }
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const u32 gw = pg_cur[q + 2], uw = pu_cur[q + 2];
                        dg = dot2_f32_bf16(xhi[2 * q],     s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu], dg);
                        du = dot2_f32_bf16(xhi[2 * q],     s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu], du);
                        dg = dot2_f32_bf16(xhi[2 * q + 1], s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ], dg);
                        du = dot2_f32_bf16(xhi[2 * q + 1], s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ], du);
                    }
                    ga0 = fmaf(dg, sc_g, ga0);
                    ua0 = fmaf(du, sc_u, ua0);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, 1.0f, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else if (n_act <= 4u) {
            float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
            float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            const u32x4* x4_2 = x4_all + (u64)b2 * (u32)stride_x4;
            const u32x4* x4_3 = x4_all + (u64)b3 * (u32)stride_x4;
            if (lane < n_blocks) {
                u32x4 pg_cur = wg_pk[lane];
                u32x4 pu_cur = wu_pk[lane];
                unsigned char sg_cur = sg[lane >> 1];
                unsigned char su_cur = su[lane >> 1];
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const int nxt = blk + 32;
                    u32x4 pg_nxt = {0u, 0u, 0u, 0u}, pu_nxt = {0u, 0u, 0u, 0u};
                    unsigned char sg_nxt = 0u, su_nxt = 0u;
                    if (nxt < n_blocks) {
                        pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                        sg_nxt = sg[nxt >> 1]; su_nxt = su[nxt >> 1];
                    }
                    const float sc_g = ue8m0_to_f32_b(sg_cur);
                    const float sc_u = ue8m0_to_f32_b(su_cur);
                    u32 wg_b[8], wu_b[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 gw = pg_cur[q], uw = pu_cur[q];
                        wg_b[2 * q]     = s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu];
                        wg_b[2 * q + 1] = s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ];
                        wu_b[2 * q]     = s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu];
                        wu_b[2 * q + 1] = s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ];
                    }
                    w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                    w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    if (n_act > 2u) w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                    if (n_act > 3u) w13_dot_16_b(x4_3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                    pg_cur = pg_nxt; pu_cur = pu_nxt;
                    sg_cur = sg_nxt; su_cur = su_nxt;
                }
            }
            w13_dedup_emit_b(ga0, ua0, 1.0f, lane, u, b0, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            w13_dedup_emit_b(ga1, ua1, 1.0f, lane, u, b1, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            if (n_act > 2u) w13_dedup_emit_b(ga2, ua2, 1.0f, lane, u, b2, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            if (n_act > 3u) w13_dedup_emit_b(ga3, ua3, 1.0f, lane, u, b3, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            return;
        } else {
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int blk = lane; blk < n_blocks; blk += 32) {
                const u32x4 pg = wg_pk[blk];
                const u32x4 pu = wu_pk[blk];
                const float sc_g = ue8m0_to_f32_b(sg[blk >> 1]);
                const float sc_u = ue8m0_to_f32_b(su[blk >> 1]);
                u32 wg_b[8], wu_b[8];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const u32 gw = pg[q], uw = pu[q];
                    wg_b[2 * q]     = s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu];
                    wg_b[2 * q + 1] = s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ];
                    wu_b[2 * q]     = s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu];
                    wu_b[2 * q + 1] = s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ];
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w13_dot_16_b(x4_all + (u64)b * (u32)stride_x4, blk, wg_b, wu_b, sc_g, sc_u, g_acc[b], u_acc[b]);
                    }
                }
            }
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                if ((bmask >> b) & 1u) {
                    w13_dedup_emit_b(g_acc[b], u_acc[b], 1.0f, lane, u, b, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
                }
            }
            return;
        }
    }

    // BF16 (expert_format == 0) or unaligned fallback
    const u16* w_all = reinterpret_cast<const u16*>(w13_data);
    const u16* wg = w_all + gate_row * D;
    const u16* wu = w_all + up_row * D;
    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (x_aligned && ((((u64)wg | (u64)wu) & 15ULL) == 0ULL)) {
        const u32x4* wg4 = reinterpret_cast<const u32x4*>(wg);
        const u32x4* wu4 = reinterpret_cast<const u32x4*>(wu);
        const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
        for (int k = lane; k < stride_x4; k += 32) {
            const u32x4 wgv = wg4[k];
            const u32x4 wuv = wu4[k];
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                if ((bmask >> b) & 1u) {
                    const u32x4 xv = x4_all[(int)b * stride_x4 + k];
                    g_acc[b] = dot2_f32_bf16(xv[0], wgv[0], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[0], wuv[0], u_acc[b]);
                    g_acc[b] = dot2_f32_bf16(xv[1], wgv[1], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[1], wuv[1], u_acc[b]);
                    g_acc[b] = dot2_f32_bf16(xv[2], wgv[2], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[2], wuv[2], u_acc[b]);
                    g_acc[b] = dot2_f32_bf16(xv[3], wgv[3], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[3], wuv[3], u_acc[b]);
                }
            }
        }
    } else {
        for (int k = lane; k < D; k += 32) {
            const float fg = bf16_to_f32(wg[k]);
            const float fu = bf16_to_f32(wu[k]);
            #pragma unroll
            for (u32 b = 0u; b < 8u; ++b) {
                if ((bmask >> b) & 1u) {
                    const float xv = bf16_to_f32(x_bf16[(u64)b * (u32)D + (u32)k]);
                    g_acc[b] = fmaf(xv, fg, g_acc[b]);
                    u_acc[b] = fmaf(xv, fu, u_acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (u32 b = 0u; b < 8u; ++b) {
        if ((bmask >> b) & 1u) {
            w13_dedup_emit_b(g_acc[b], u_acc[b], 1.0f, lane, u, b, i, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
        }
    }
}

__device__ __forceinline__ void w13_dedup_emit_par_b(
    u32 n_act,
    float ga0, float ua0, u32 b0, int ks0,
    float ga1, float ua1, u32 b1, int ks1,
    float ga2, float ua2, u32 b2, int ks2,
    float ga3, float ua3, u32 b3, int ks3,
    float post_scale,
    int lane,
    int i,
    int I,
    int K_top,
    u16* __restrict__ act_bf16,
    float gate_cap,
    float up_cap
) {
    const float gv0 = warp_reduce_sum(ga0) * post_scale;
    const float uv0 = warp_reduce_sum(ua0) * post_scale;
    const float gv1 = (n_act > 1u) ? (warp_reduce_sum(ga1) * post_scale) : 0.0f;
    const float uv1 = (n_act > 1u) ? (warp_reduce_sum(ua1) * post_scale) : 0.0f;
    const float gv2 = (n_act > 2u) ? (warp_reduce_sum(ga2) * post_scale) : 0.0f;
    const float uv2 = (n_act > 2u) ? (warp_reduce_sum(ua2) * post_scale) : 0.0f;
    const float gv3 = (n_act > 3u) ? (warp_reduce_sum(ga3) * post_scale) : 0.0f;
    const float uv3 = (n_act > 3u) ? (warp_reduce_sum(ua3) * post_scale) : 0.0f;
    if ((u32)lane < n_act) {
        const float gv = (lane == 0) ? gv0 : ((lane == 1) ? gv1 : ((lane == 2) ? gv2 : gv3));
        const float uv = (lane == 0) ? uv0 : ((lane == 1) ? uv1 : ((lane == 2) ? uv2 : uv3));
        const u32 b_out = (lane == 0) ? b0 : ((lane == 1) ? b1 : ((lane == 2) ? b2 : b3));
        const int ks = (lane == 0) ? ks0 : ((lane == 1) ? ks1 : ((lane == 2) ? ks2 : ks3));
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
        const float sig  = fast_sigmoid_f32_b(gv);
        act_bf16[((long long)b_out * K_top + ks) * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

// 3-Row-Per-Warp (24 rows/block) Zero-Bubble Cross-Row Prefetch Batched Deduplicated MoE W13 + SwiGLU.
// Cuts total/empty WGs 3x (4608 -> 1536 for I=1152, B=4), amortizes 2 KiB LUT build + barrier 3x,
// overlaps row r+1 DRAM weight+scale prefetch with row r warp reductions + parallel B-lane SwiGLU!
// Static LDS: 2 KiB (0 B dynamic LDS -> 4 WGs/CU). 100% bit-exact with moe_decode_w13_swiglu_dedup_b.
// Grid: ((I + 23) / 24, B * K_top, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void moe_decode_w13_swiglu_dedup_b_r3(
    const u16* __restrict__ x_bf16,             // [B, D]
    const unsigned char* __restrict__ w13_data, // [E, 2*I, D]
    const unsigned char* __restrict__ w13_scales,
    const float* __restrict__ w13_amax,
    const int* __restrict__ uniq_exp,           // [B * K_top]
    const u32* __restrict__ uniq_bmask,         // [B * K_top]
    const int* __restrict__ uniq_kslot,         // [B * K_top, 8]
    u16* __restrict__ act_bf16,                 // [B, K_top, I]
    u32 B,
    int D,
    int I,
    int K_top,
    int expert_format,
    float outer_scale_denominator,
    float gate_cap,
    float up_cap
) {
    const u32 u = blockIdx.y;
    const int e = uniq_exp[u];
    const u32 bmask = uniq_bmask[u];
    if (e < 0 || bmask == 0u) return;

    __shared__ u32 s_lut0[256];
    __shared__ u32 s_lut1[256];
    if (expert_format == 1) {
        s_lut0[threadIdx.x] = e2m1_pair_to_bf16x2(threadIdx.x);
        s_lut1[threadIdx.x] = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        __syncthreads();
    } else if (expert_format == 2) {
        const u32 fbits = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        s_lut0[threadIdx.x] = fbits >> 16;
        s_lut1[threadIdx.x] = fbits & 0xFFFF0000u;
        __syncthreads();
    }

    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int i0 = (int)blockIdx.x * 24 + wid * 3;
    if (i0 >= I) return;
    const int n_rows = (i0 + 3 <= I) ? 3 : (I - i0);

    const u32 n_act = (u32)__builtin_popcount(bmask);
    u32 m_rem = bmask;
    const u32 b0 = (u32)__builtin_ctz(m_rem); m_rem &= m_rem - 1u;
    const u32 b1 = (n_act > 1u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 1u) m_rem &= m_rem - 1u;
    const u32 b2 = (n_act > 2u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 2u) m_rem &= m_rem - 1u;
    const u32 b3 = (n_act > 3u) ? (u32)__builtin_ctz(m_rem) : 0u;

    const int ks0 = uniq_kslot[u * 8u + b0];
    const int ks1 = (n_act > 1u) ? uniq_kslot[u * 8u + b1] : 0;
    const int ks2 = (n_act > 2u) ? uniq_kslot[u * 8u + b2] : 0;
    const int ks3 = (n_act > 3u) ? uniq_kslot[u * 8u + b3] : 0;

    const long long gate_row0 = (long long)e * (2LL * I) + i0;
    const long long up_row0   = gate_row0 + I;
    const int stride_x4 = D >> 3;
    const bool x_aligned = ((D & 7) == 0) && ((((u64)x_bf16) & 15ULL) == 0ULL);

    if (expert_format == 1 && x_aligned) {
        const float* s_e4m3_f = reinterpret_cast<const float*>(s_lut1);
        const float post_scale = (w13_amax != nullptr) ? (w13_amax[e] / outer_scale_denominator) : 1.0f;
        const long long half_d = (long long)(D >> 1);
        const long long blk_d  = (long long)(D >> 4);
        const u32x2* wg_pk_base = reinterpret_cast<const u32x2*>(w13_data + gate_row0 * half_d);
        const u32x2* wu_pk_base = reinterpret_cast<const u32x2*>(w13_data + up_row0 * half_d);
        const unsigned char* sg_base = w13_scales + gate_row0 * blk_d;
        const unsigned char* su_base = w13_scales + up_row0 * blk_d;
        const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
        const int n_blocks = D >> 4;
        const u32x2 z2 = {0u, 0u};

        if (n_act <= 4u) {
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            const u32x4* x4_2 = x4_all + (u64)b2 * (u32)stride_x4;
            const u32x4* x4_3 = x4_all + (u64)b3 * (u32)stride_x4;

            u32x2 pg_cur = (lane < n_blocks) ? wg_pk_base[lane] : z2;
            u32x2 pu_cur = (lane < n_blocks) ? wu_pk_base[lane] : z2;
            unsigned char sg_cur = (lane < n_blocks) ? sg_base[lane] : 0u;
            unsigned char su_cur = (lane < n_blocks) ? su_base[lane] : 0u;

            for (int rr = 0; rr < n_rows; ++rr) {
                const bool has_nxt_row = (rr + 1 < n_rows);
                const u32x2* wg_pk = wg_pk_base + (long long)rr * n_blocks;
                const u32x2* wu_pk = wu_pk_base + (long long)rr * n_blocks;
                const unsigned char* sg = sg_base + (long long)rr * n_blocks;
                const unsigned char* su = su_base + (long long)rr * n_blocks;
                const u32x2* wg_pk_nr = wg_pk + n_blocks;
                const u32x2* wu_pk_nr = wu_pk + n_blocks;
                const unsigned char* sg_nr = sg + n_blocks;
                const unsigned char* su_nr = su + n_blocks;

                float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
                float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;

                if (lane < n_blocks) {
                    if (n_act == 1u) {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x2 pg_nxt = z2, pu_nxt = z2;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt];    su_nxt = su[nxt];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane];    su_nxt = su_nr[lane];
                            }
                            const float sc_g = s_e4m3_f[sg_cur];
                            const float sc_u = s_e4m3_f[su_cur];
                            const u32x4 xlo = x4_0[blk << 1];
                            const u32x4 xhi = x4_0[(blk << 1) | 1];
                            const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                            const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                            float dg = dot2_f32_bf16(xlo[0], s_lut0[ g0        & 0xFFu], 0.0f);
                            float du = dot2_f32_bf16(xlo[0], s_lut0[ u0        & 0xFFu], 0.0f);
                            dg = dot2_f32_bf16(xlo[1], s_lut0[(g0 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xlo[1], s_lut0[(u0 >>  8) & 0xFFu], du);
                            dg = dot2_f32_bf16(xlo[2], s_lut0[(g0 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xlo[2], s_lut0[(u0 >> 16) & 0xFFu], du);
                            dg = dot2_f32_bf16(xlo[3], s_lut0[ g0 >> 24         ], dg); du = dot2_f32_bf16(xlo[3], s_lut0[ u0 >> 24         ], du);
                            dg = dot2_f32_bf16(xhi[0], s_lut0[ g1        & 0xFFu], dg); du = dot2_f32_bf16(xhi[0], s_lut0[ u1        & 0xFFu], du);
                            dg = dot2_f32_bf16(xhi[1], s_lut0[(g1 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xhi[1], s_lut0[(u1 >>  8) & 0xFFu], du);
                            dg = dot2_f32_bf16(xhi[2], s_lut0[(g1 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xhi[2], s_lut0[(u1 >> 16) & 0xFFu], du);
                            dg = dot2_f32_bf16(xhi[3], s_lut0[ g1 >> 24         ], dg); du = dot2_f32_bf16(xhi[3], s_lut0[ u1 >> 24         ], du);
                            ga0 = fmaf(dg, sc_g, ga0);
                            ua0 = fmaf(du, sc_u, ua0);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    } else if (n_act == 2u) {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x2 pg_nxt = z2, pu_nxt = z2;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt];    su_nxt = su[nxt];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane];    su_nxt = su_nr[lane];
                            }
                            const float sc_g = s_e4m3_f[sg_cur];
                            const float sc_u = s_e4m3_f[su_cur];
                            const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                            const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                            const u32 wg_b[8] = {
                                s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                                s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                                s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                                s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                            };
                            const u32 wu_b[8] = {
                                s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                                s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                                s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                                s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                            };
                            w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                            w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    } else if (n_act == 3u) {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x2 pg_nxt = z2, pu_nxt = z2;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt];    su_nxt = su[nxt];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane];    su_nxt = su_nr[lane];
                            }
                            const float sc_g = s_e4m3_f[sg_cur];
                            const float sc_u = s_e4m3_f[su_cur];
                            const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                            const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                            const u32 wg_b[8] = {
                                s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                                s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                                s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                                s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                            };
                            const u32 wu_b[8] = {
                                s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                                s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                                s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                                s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                            };
                            w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                            w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                            w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    } else {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x2 pg_nxt = z2, pu_nxt = z2;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt];    su_nxt = su[nxt];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane];    su_nxt = su_nr[lane];
                            }
                            const float sc_g = s_e4m3_f[sg_cur];
                            const float sc_u = s_e4m3_f[su_cur];
                            const u32 g0 = pg_cur[0], g1 = pg_cur[1];
                            const u32 u0 = pu_cur[0], u1 = pu_cur[1];
                            const u32 wg_b[8] = {
                                s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                                s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                                s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                                s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                            };
                            const u32 wu_b[8] = {
                                s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                                s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                                s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                                s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                            };
                            w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                            w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                            w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                            w13_dot_16_b(x4_3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    }
                }
                w13_dedup_emit_par_b(
                    n_act,
                    ga0, ua0, b0, ks0,
                    ga1, ua1, b1, ks1,
                    ga2, ua2, b2, ks2,
                    ga3, ua3, b3, ks3,
                    post_scale, lane, i0 + rr, I, K_top, act_bf16, gate_cap, up_cap
                );
            }
            return;
        } else {
            for (int rr = 0; rr < n_rows; ++rr) {
                const u32x2* wg_pk = wg_pk_base + (long long)rr * n_blocks;
                const u32x2* wu_pk = wu_pk_base + (long long)rr * n_blocks;
                const unsigned char* sg = sg_base + (long long)rr * n_blocks;
                const unsigned char* su = su_base + (long long)rr * n_blocks;
                float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x2 pg = wg_pk[blk];
                    const u32x2 pu = wu_pk[blk];
                    const float sc_g = s_e4m3_f[sg[blk]];
                    const float sc_u = s_e4m3_f[su[blk]];
                    const u32 g0 = pg[0], g1 = pg[1];
                    const u32 u0 = pu[0], u1 = pu[1];
                    const u32 wg_b[8] = {
                        s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                        s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                        s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                        s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                    };
                    const u32 wu_b[8] = {
                        s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                        s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                        s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                        s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                    };
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask >> b) & 1u) {
                            w13_dot_16_b(x4_all + (u64)b * (u32)stride_x4, blk, wg_b, wu_b, sc_g, sc_u, g_acc[b], u_acc[b]);
                        }
                    }
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w13_dedup_emit_b(g_acc[b], u_acc[b], post_scale, lane, u, b, i0 + rr, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
                    }
                }
            }
            return;
        }
    }

    if (expert_format == 2 && x_aligned) {
        const int scale_cols = (D + 31) >> 5;
        const u32x4* wg_pk_base = reinterpret_cast<const u32x4*>(w13_data + gate_row0 * D);
        const u32x4* wu_pk_base = reinterpret_cast<const u32x4*>(w13_data + up_row0 * D);
        const unsigned char* sg_base = w13_scales + gate_row0 * scale_cols;
        const unsigned char* su_base = w13_scales + up_row0 * scale_cols;
        const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
        const int n_blocks = D >> 4;
        const u32x4 z4 = {0u, 0u, 0u, 0u};

        if (n_act <= 4u) {
            const u32x4* x4_0 = x4_all + (u64)b0 * (u32)stride_x4;
            const u32x4* x4_1 = x4_all + (u64)b1 * (u32)stride_x4;
            const u32x4* x4_2 = x4_all + (u64)b2 * (u32)stride_x4;
            const u32x4* x4_3 = x4_all + (u64)b3 * (u32)stride_x4;

            u32x4 pg_cur = (lane < n_blocks) ? wg_pk_base[lane] : z4;
            u32x4 pu_cur = (lane < n_blocks) ? wu_pk_base[lane] : z4;
            unsigned char sg_cur = (lane < n_blocks) ? sg_base[lane >> 1] : 0u;
            unsigned char su_cur = (lane < n_blocks) ? su_base[lane >> 1] : 0u;

            for (int rr = 0; rr < n_rows; ++rr) {
                const bool has_nxt_row = (rr + 1 < n_rows);
                const u32x4* wg_pk = wg_pk_base + (long long)rr * n_blocks;
                const u32x4* wu_pk = wu_pk_base + (long long)rr * n_blocks;
                const unsigned char* sg = sg_base + (long long)rr * scale_cols;
                const unsigned char* su = su_base + (long long)rr * scale_cols;
                const u32x4* wg_pk_nr = wg_pk + n_blocks;
                const u32x4* wu_pk_nr = wu_pk + n_blocks;
                const unsigned char* sg_nr = sg + scale_cols;
                const unsigned char* su_nr = su + scale_cols;

                float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
                float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;

                if (lane < n_blocks) {
                    if (n_act == 1u) {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x4 pg_nxt = z4, pu_nxt = z4;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt >> 1]; su_nxt = su[nxt >> 1];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane >> 1]; su_nxt = su_nr[lane >> 1];
                            }
                            const float sc_g = ue8m0_to_f32_b(sg_cur);
                            const float sc_u = ue8m0_to_f32_b(su_cur);
                            const u32x4 xlo = x4_0[blk << 1];
                            const u32x4 xhi = x4_0[(blk << 1) | 1];
                            float dg = 0.0f, du = 0.0f;
                            #pragma unroll
                            for (int q = 0; q < 2; ++q) {
                                const u32 gw = pg_cur[q], uw = pu_cur[q];
                                dg = dot2_f32_bf16(xlo[2 * q],     s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu], dg);
                                du = dot2_f32_bf16(xlo[2 * q],     s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu], du);
                                dg = dot2_f32_bf16(xlo[2 * q + 1], s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ], dg);
                                du = dot2_f32_bf16(xlo[2 * q + 1], s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ], du);
                            }
                            #pragma unroll
                            for (int q = 0; q < 2; ++q) {
                                const u32 gw = pg_cur[q + 2], uw = pu_cur[q + 2];
                                dg = dot2_f32_bf16(xhi[2 * q],     s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu], dg);
                                du = dot2_f32_bf16(xhi[2 * q],     s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu], du);
                                dg = dot2_f32_bf16(xhi[2 * q + 1], s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ], dg);
                                du = dot2_f32_bf16(xhi[2 * q + 1], s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ], du);
                            }
                            ga0 = fmaf(dg, sc_g, ga0);
                            ua0 = fmaf(du, sc_u, ua0);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    } else {
                        for (int blk = lane; blk < n_blocks; blk += 32) {
                            const int nxt = blk + 32;
                            u32x4 pg_nxt = z4, pu_nxt = z4;
                            unsigned char sg_nxt = 0u, su_nxt = 0u;
                            if (nxt < n_blocks) {
                                pg_nxt = wg_pk[nxt]; pu_nxt = wu_pk[nxt];
                                sg_nxt = sg[nxt >> 1]; su_nxt = su[nxt >> 1];
                            } else if (has_nxt_row) {
                                pg_nxt = wg_pk_nr[lane]; pu_nxt = wu_pk_nr[lane];
                                sg_nxt = sg_nr[lane >> 1]; su_nxt = su_nr[lane >> 1];
                            }
                            const float sc_g = ue8m0_to_f32_b(sg_cur);
                            const float sc_u = ue8m0_to_f32_b(su_cur);
                            u32 wg_b[8], wu_b[8];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const u32 gw = pg_cur[q], uw = pu_cur[q];
                                wg_b[2 * q]     = s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu];
                                wg_b[2 * q + 1] = s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ];
                                wu_b[2 * q]     = s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu];
                                wu_b[2 * q + 1] = s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ];
                            }
                            w13_dot_16_b(x4_0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                            w13_dot_16_b(x4_1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                            if (n_act > 2u) w13_dot_16_b(x4_2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                            if (n_act > 3u) w13_dot_16_b(x4_3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                            pg_cur = pg_nxt; pu_cur = pu_nxt;
                            sg_cur = sg_nxt; su_cur = su_nxt;
                        }
                    }
                }
                w13_dedup_emit_par_b(
                    n_act,
                    ga0, ua0, b0, ks0,
                    ga1, ua1, b1, ks1,
                    ga2, ua2, b2, ks2,
                    ga3, ua3, b3, ks3,
                    1.0f, lane, i0 + rr, I, K_top, act_bf16, gate_cap, up_cap
                );
            }
            return;
        } else {
            for (int rr = 0; rr < n_rows; ++rr) {
                const u32x4* wg_pk = wg_pk_base + (long long)rr * n_blocks;
                const u32x4* wu_pk = wu_pk_base + (long long)rr * n_blocks;
                const unsigned char* sg = sg_base + (long long)rr * scale_cols;
                const unsigned char* su = su_base + (long long)rr * scale_cols;
                float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x4 pg = wg_pk[blk];
                    const u32x4 pu = wu_pk[blk];
                    const float sc_g = ue8m0_to_f32_b(sg[blk >> 1]);
                    const float sc_u = ue8m0_to_f32_b(su[blk >> 1]);
                    u32 wg_b[8], wu_b[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 gw = pg[q], uw = pu[q];
                        wg_b[2 * q]     = s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu];
                        wg_b[2 * q + 1] = s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ];
                        wu_b[2 * q]     = s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu];
                        wu_b[2 * q + 1] = s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ];
                    }
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask >> b) & 1u) {
                            w13_dot_16_b(x4_all + (u64)b * (u32)stride_x4, blk, wg_b, wu_b, sc_g, sc_u, g_acc[b], u_acc[b]);
                        }
                    }
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w13_dedup_emit_b(g_acc[b], u_acc[b], 1.0f, lane, u, b, i0 + rr, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
                    }
                }
            }
            return;
        }
    }

    // BF16 (expert_format == 0) or unaligned fallback
    const u16* w_all = reinterpret_cast<const u16*>(w13_data);
    for (int rr = 0; rr < n_rows; ++rr) {
        const u16* wg = w_all + (gate_row0 + rr) * D;
        const u16* wu = w_all + (up_row0 + rr) * D;
        float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (x_aligned && ((((u64)wg | (u64)wu) & 15ULL) == 0ULL)) {
            const u32x4* wg4 = reinterpret_cast<const u32x4*>(wg);
            const u32x4* wu4 = reinterpret_cast<const u32x4*>(wu);
            const u32x4* x4_all = reinterpret_cast<const u32x4*>(x_bf16);
            for (int k = lane; k < stride_x4; k += 32) {
                const u32x4 wgv = wg4[k];
                const u32x4 wuv = wu4[k];
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        const u32x4 xv = x4_all[(int)b * stride_x4 + k];
                        g_acc[b] = dot2_f32_bf16(xv[0], wgv[0], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[0], wuv[0], u_acc[b]);
                        g_acc[b] = dot2_f32_bf16(xv[1], wgv[1], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[1], wuv[1], u_acc[b]);
                        g_acc[b] = dot2_f32_bf16(xv[2], wgv[2], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[2], wuv[2], u_acc[b]);
                        g_acc[b] = dot2_f32_bf16(xv[3], wgv[3], g_acc[b]); u_acc[b] = dot2_f32_bf16(xv[3], wuv[3], u_acc[b]);
                    }
                }
            }
        } else {
            for (int k = lane; k < D; k += 32) {
                const float fg = bf16_to_f32(wg[k]);
                const float fu = bf16_to_f32(wu[k]);
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        const float xv = bf16_to_f32(x_bf16[(u64)b * (u32)D + (u32)k]);
                        g_acc[b] = fmaf(xv, fg, g_acc[b]);
                        u_acc[b] = fmaf(xv, fu, u_acc[b]);
                    }
                }
            }
        }
        #pragma unroll
        for (u32 b = 0u; b < 8u; ++b) {
            if ((bmask >> b) & 1u) {
                w13_dedup_emit_b(g_acc[b], u_acc[b], 1.0f, lane, u, b, i0 + rr, I, K_top, uniq_kslot, act_bf16, gate_cap, up_cap);
            }
        }
    }
}

__device__ __forceinline__ void w2_accum_scalar_b(
    u32 b,
    float acc,
    float we,
    float& t0, float& t1, float& t2, float& t3,
    float& t4, float& t5, float& t6, float& t7
) {
    switch (b) {
        case 0u: t0 = fmaf(acc, we, t0); break;
        case 1u: t1 = fmaf(acc, we, t1); break;
        case 2u: t2 = fmaf(acc, we, t2); break;
        case 3u: t3 = fmaf(acc, we, t3); break;
        case 4u: t4 = fmaf(acc, we, t4); break;
        case 5u: t5 = fmaf(acc, we, t5); break;
        case 6u: t6 = fmaf(acc, we, t6); break;
        default: t7 = fmaf(acc, we, t7); break;
    }
}

__device__ __forceinline__ void w2_nvfp4_dot_blk_1(
    const u32x4* __restrict__ x4,
    int blk,
    u32x2 pk,
    float b_sc,
    const u32* __restrict__ s_lut0,
    float& acc0
) {
    const u32x4 xlo = x4[blk << 1];
    const u32x4 xhi = x4[(blk << 1) | 1];
    const u32 w0 = pk[0], w1 = pk[1];
    float dot = dot2_f32_bf16(xlo[0], s_lut0[ w0        & 0xFFu], 0.0f);
    dot = dot2_f32_bf16(xlo[1], s_lut0[(w0 >>  8) & 0xFFu], dot);
    dot = dot2_f32_bf16(xlo[2], s_lut0[(w0 >> 16) & 0xFFu], dot);
    dot = dot2_f32_bf16(xlo[3], s_lut0[ w0 >> 24         ], dot);
    dot = dot2_f32_bf16(xhi[0], s_lut0[ w1        & 0xFFu], dot);
    dot = dot2_f32_bf16(xhi[1], s_lut0[(w1 >>  8) & 0xFFu], dot);
    dot = dot2_f32_bf16(xhi[2], s_lut0[(w1 >> 16) & 0xFFu], dot);
    dot = dot2_f32_bf16(xhi[3], s_lut0[ w1 >> 24         ], dot);
    acc0 = fmaf(dot, b_sc, acc0);
}

__device__ __forceinline__ void w2_dot_16_b(
    const u32x4* __restrict__ x4,
    int blk,
    const u32 fw_b[8],
    float b_sc,
    float& acc
) {
    const u32x4 xlo = x4[blk << 1];
    const u32x4 xhi = x4[(blk << 1) | 1];
    float dot = dot2_f32_bf16(xlo[0], fw_b[0], 0.0f);
    dot = dot2_f32_bf16(xlo[1], fw_b[1], dot);
    dot = dot2_f32_bf16(xlo[2], fw_b[2], dot);
    dot = dot2_f32_bf16(xlo[3], fw_b[3], dot);
    dot = dot2_f32_bf16(xhi[0], fw_b[4], dot);
    dot = dot2_f32_bf16(xhi[1], fw_b[5], dot);
    dot = dot2_f32_bf16(xhi[2], fw_b[6], dot);
    dot = dot2_f32_bf16(xhi[3], fw_b[7], dot);
    acc = fmaf(dot, b_sc, acc);
}

__device__ __forceinline__ void w2_decode_nvfp4_8(u32x2 pk, const u32* __restrict__ s_lut0, u32 fw_b[8]) {
    const u32 w0 = pk[0], w1 = pk[1];
    fw_b[0] = s_lut0[ w0        & 0xFFu]; fw_b[1] = s_lut0[(w0 >>  8) & 0xFFu];
    fw_b[2] = s_lut0[(w0 >> 16) & 0xFFu]; fw_b[3] = s_lut0[ w0 >> 24         ];
    fw_b[4] = s_lut0[ w1        & 0xFFu]; fw_b[5] = s_lut0[(w1 >>  8) & 0xFFu];
    fw_b[6] = s_lut0[(w1 >> 16) & 0xFFu]; fw_b[7] = s_lut0[ w1 >> 24         ];
}

__device__ __forceinline__ void w2_decode_mxfp8_8(u32x4 pw, const u32* __restrict__ s_lut0, const u32* __restrict__ s_lut1, u32 fw_b[8]) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const u32 wq = pw[q];
        fw_b[2 * q]     = s_lut0[ wq        & 0xFFu] | s_lut1[(wq >>  8) & 0xFFu];
        fw_b[2 * q + 1] = s_lut0[(wq >> 16) & 0xFFu] | s_lut1[ wq >> 24         ];
    }
}

// Batched Deduplicated MoE W2 + Weighted Reduce -> BF16 for B <= 8 (reads each unique expert's W2 ONCE!).
// SINGLE __syncthreads() total (eliminates ~2,304 per-expert barriers/step!), ZERO dynamic LDS
// (8.5 KiB static LUT+metadata -> 4 WGs/CU!), direct L0/L1 act_bf16 reads, hoisted s_oscale,
// and 2x cross-expert software-pipelined I=1152 (n_blocks=72) NVFP4/MXFP8 fast paths!
// Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1). Dynamic smem: 0 bytes.
extern "C" __global__ __launch_bounds__(256) void moe_decode_w2_reduce_dedup_b(
    const u16* __restrict__ act_bf16,          // [B, K_top, I]
    const unsigned char* __restrict__ w2_data, // [E, D, I]
    const unsigned char* __restrict__ w2_scales,
    const float* __restrict__ w2_amax,
    const float* __restrict__ topk_weights,    // [B, K_top]
    const int* __restrict__ uniq_exp,          // [B * K_top]
    const u32* __restrict__ uniq_bmask,        // [B * K_top]
    const int* __restrict__ uniq_kslot,        // [B * K_top, 8]
    const u32* __restrict__ n_uniq_ptr,        // [1]
    u16* __restrict__ out_bf16,                // [B, D]
    u32 B,
    int D,
    int I,
    int K_top,
    int expert_format,
    float outer_scale_denominator
) {
    __shared__ u32 s_lut0[256];
    __shared__ u32 s_lut1[256];
    __shared__ int s_exp[128];
    __shared__ u32 s_bmask[128];
    __shared__ float s_oscale[128];
    __shared__ signed char s_ks[1024];
    __shared__ float s_weff[1024];

    const u32 tid = threadIdx.x;
    if (expert_format == 1) {
        s_lut0[tid] = e2m1_pair_to_bf16x2(tid);
        s_lut1[tid] = __float_as_uint(f8_e4m3fn_to_f32_b(tid));
    } else if (expert_format == 2) {
        const u32 fbits = __float_as_uint(f8_e4m3fn_to_f32_b(tid));
        s_lut0[tid] = fbits >> 16;
        s_lut1[tid] = fbits & 0xFFFF0000u;
    }

    const u32 n_uniq_raw = n_uniq_ptr[0];
    const u32 n_uniq = (n_uniq_raw <= 128u) ? n_uniq_raw : 128u;
    if (tid < n_uniq) {
        const int e = uniq_exp[tid];
        s_exp[tid] = e;
        s_bmask[tid] = uniq_bmask[tid];
        s_oscale[tid] = (expert_format == 1 && w2_amax != nullptr && e >= 0)
            ? (w2_amax[e] / outer_scale_denominator)
            : 1.0f;
    }
    const u32 total_slots = n_uniq * 8u;
    for (u32 idx = tid; idx < total_slots; idx += 256u) {
        const u32 b = idx & 7u;
        const int ks = uniq_kslot[idx];
        s_ks[idx] = (signed char)ks;
        s_weff[idx] = (b < B && ks >= 0) ? topk_weights[b * (u32)K_top + (u32)ks] : 0.0f;
    }
    __syncthreads();

    const int wid = (int)(tid >> 5);
    const int lane = (int)(tid & 31u);
    const int d = (int)blockIdx.x * 8 + wid;
    if (d >= D) return;

    const float* s_e4m3_f = reinterpret_cast<const float*>(s_lut1);
    const int n_blocks = I >> 4;
    const int stride_x4 = I >> 3;
    const bool act_aligned = ((I & 7) == 0) && ((((u64)act_bf16) & 15ULL) == 0ULL);
    const u32x4* act4_base = reinterpret_cast<const u32x4*>(act_bf16);

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

    if (expert_format == 1 && act_aligned && n_blocks == 72 && n_uniq > 0u) {
        // Exact Inkling-2-Mini I=1152 2x cross-expert software-pipelined NVFP4 fast path:
        // Prefetches expert u+1's weights & scales BEFORE computing expert u's dot products!
        const u32x2* w2_pk_all = reinterpret_cast<const u32x2*>(w2_data);
        const u32x2 z2 = {0u, 0u};

        int e_cur = s_exp[0];
        u32 bmask_cur = s_bmask[0];
        u32x2 pk0_cur = z2, pk1_cur = z2, pk2_cur = z2;
        unsigned char sc0_b_cur = 0u, sc1_b_cur = 0u, sc2_b_cur = 0u;
        if (e_cur >= 0 && bmask_cur != 0u) {
            const long long row_idx = (long long)e_cur * D + d;
            const u32x2* w2_pk = w2_pk_all + row_idx * 72;
            const unsigned char* sc_row = w2_scales + row_idx * 72;
            pk0_cur = w2_pk[lane];
            pk1_cur = w2_pk[lane + 32];
            sc0_b_cur = sc_row[lane];
            sc1_b_cur = sc_row[lane + 32];
            if (lane < 8) {
                pk2_cur = w2_pk[lane + 64];
                sc2_b_cur = sc_row[lane + 64];
            }
        }

        for (u32 u = 0u; u < n_uniq; ++u) {
            int e_nxt = -1;
            u32 bmask_nxt = 0u;
            u32x2 pk0_nxt = z2, pk1_nxt = z2, pk2_nxt = z2;
            unsigned char sc0_b_nxt = 0u, sc1_b_nxt = 0u, sc2_b_nxt = 0u;
            if (u + 1u < n_uniq) {
                e_nxt = s_exp[u + 1u];
                bmask_nxt = s_bmask[u + 1u];
                if (e_nxt >= 0 && bmask_nxt != 0u) {
                    const long long row_nxt = (long long)e_nxt * D + d;
                    const u32x2* w2_pk_n = w2_pk_all + row_nxt * 72;
                    const unsigned char* sc_row_n = w2_scales + row_nxt * 72;
                    pk0_nxt = w2_pk_n[lane];
                    pk1_nxt = w2_pk_n[lane + 32];
                    sc0_b_nxt = sc_row_n[lane];
                    sc1_b_nxt = sc_row_n[lane + 32];
                    if (lane < 8) {
                        pk2_nxt = w2_pk_n[lane + 64];
                        sc2_b_nxt = sc_row_n[lane + 64];
                    }
                }
            }

            if (e_cur >= 0 && bmask_cur != 0u) {
                const float sc0 = s_e4m3_f[sc0_b_cur];
                const float sc1 = s_e4m3_f[sc1_b_cur];
                const float sc2 = (lane < 8) ? s_e4m3_f[sc2_b_cur] : 0.0f;
                const float osc = s_oscale[u];

                const u32 n_act = (u32)__builtin_popcount(bmask_cur);
                u32 m_rem = bmask_cur;
                const u32 b0 = (u32)__builtin_ctz(m_rem); m_rem &= m_rem - 1u;
                const u32 b1 = (n_act > 1u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 1u) m_rem &= m_rem - 1u;
                const u32 b2 = (n_act > 2u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 2u) m_rem &= m_rem - 1u;
                const u32 b3 = (n_act > 3u) ? (u32)__builtin_ctz(m_rem) : 0u;

                if (n_act == 1u) {
                    const u32x4* x0 = act4_base + ((long long)b0 * K_top + (int)s_ks[u * 8u + b0]) * stride_x4;
                    float a0 = 0.0f;
                    w2_nvfp4_dot_blk_1(x0, lane,      pk0_cur, sc0, s_lut0, a0);
                    w2_nvfp4_dot_blk_1(x0, lane + 32, pk1_cur, sc1, s_lut0, a0);
                    if (lane < 8) w2_nvfp4_dot_blk_1(x0, lane + 64, pk2_cur, sc2, s_lut0, a0);
                    w2_accum_scalar_b(b0, a0, s_weff[u * 8u + b0] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                } else if (n_act == 2u) {
                    const u32x4* x0 = act4_base + ((long long)b0 * K_top + (int)s_ks[u * 8u + b0]) * stride_x4;
                    const u32x4* x1 = act4_base + ((long long)b1 * K_top + (int)s_ks[u * 8u + b1]) * stride_x4;
                    float a0 = 0.0f, a1 = 0.0f;
                    u32 fw[8];
                    w2_decode_nvfp4_8(pk0_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane, fw, sc0, a0);
                    w2_dot_16_b(x1, lane, fw, sc0, a1);
                    w2_decode_nvfp4_8(pk1_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane + 32, fw, sc1, a0);
                    w2_dot_16_b(x1, lane + 32, fw, sc1, a1);
                    if (lane < 8) {
                        w2_decode_nvfp4_8(pk2_cur, s_lut0, fw);
                        w2_dot_16_b(x0, lane + 64, fw, sc2, a0);
                        w2_dot_16_b(x1, lane + 64, fw, sc2, a1);
                    }
                    w2_accum_scalar_b(b0, a0, s_weff[u * 8u + b0] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b1, a1, s_weff[u * 8u + b1] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                } else if (n_act == 3u) {
                    const u32x4* x0 = act4_base + ((long long)b0 * K_top + (int)s_ks[u * 8u + b0]) * stride_x4;
                    const u32x4* x1 = act4_base + ((long long)b1 * K_top + (int)s_ks[u * 8u + b1]) * stride_x4;
                    const u32x4* x2 = act4_base + ((long long)b2 * K_top + (int)s_ks[u * 8u + b2]) * stride_x4;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                    u32 fw[8];
                    w2_decode_nvfp4_8(pk0_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane, fw, sc0, a0); w2_dot_16_b(x1, lane, fw, sc0, a1); w2_dot_16_b(x2, lane, fw, sc0, a2);
                    w2_decode_nvfp4_8(pk1_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane + 32, fw, sc1, a0); w2_dot_16_b(x1, lane + 32, fw, sc1, a1); w2_dot_16_b(x2, lane + 32, fw, sc1, a2);
                    if (lane < 8) {
                        w2_decode_nvfp4_8(pk2_cur, s_lut0, fw);
                        w2_dot_16_b(x0, lane + 64, fw, sc2, a0); w2_dot_16_b(x1, lane + 64, fw, sc2, a1); w2_dot_16_b(x2, lane + 64, fw, sc2, a2);
                    }
                    w2_accum_scalar_b(b0, a0, s_weff[u * 8u + b0] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b1, a1, s_weff[u * 8u + b1] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b2, a2, s_weff[u * 8u + b2] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                } else if (n_act == 4u) {
                    const u32x4* x0 = act4_base + ((long long)b0 * K_top + (int)s_ks[u * 8u + b0]) * stride_x4;
                    const u32x4* x1 = act4_base + ((long long)b1 * K_top + (int)s_ks[u * 8u + b1]) * stride_x4;
                    const u32x4* x2 = act4_base + ((long long)b2 * K_top + (int)s_ks[u * 8u + b2]) * stride_x4;
                    const u32x4* x3 = act4_base + ((long long)b3 * K_top + (int)s_ks[u * 8u + b3]) * stride_x4;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    u32 fw[8];
                    w2_decode_nvfp4_8(pk0_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane, fw, sc0, a0); w2_dot_16_b(x1, lane, fw, sc0, a1);
                    w2_dot_16_b(x2, lane, fw, sc0, a2); w2_dot_16_b(x3, lane, fw, sc0, a3);
                    w2_decode_nvfp4_8(pk1_cur, s_lut0, fw);
                    w2_dot_16_b(x0, lane + 32, fw, sc1, a0); w2_dot_16_b(x1, lane + 32, fw, sc1, a1);
                    w2_dot_16_b(x2, lane + 32, fw, sc1, a2); w2_dot_16_b(x3, lane + 32, fw, sc1, a3);
                    if (lane < 8) {
                        w2_decode_nvfp4_8(pk2_cur, s_lut0, fw);
                        w2_dot_16_b(x0, lane + 64, fw, sc2, a0); w2_dot_16_b(x1, lane + 64, fw, sc2, a1);
                        w2_dot_16_b(x2, lane + 64, fw, sc2, a2); w2_dot_16_b(x3, lane + 64, fw, sc2, a3);
                    }
                    w2_accum_scalar_b(b0, a0, s_weff[u * 8u + b0] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b1, a1, s_weff[u * 8u + b1] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b2, a2, s_weff[u * 8u + b2] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    w2_accum_scalar_b(b3, a3, s_weff[u * 8u + b3] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                } else {
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    u32 fw[8];
                    w2_decode_nvfp4_8(pk0_cur, s_lut0, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask_cur >> b) & 1u) {
                            const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                            w2_dot_16_b(xb, lane, fw, sc0, acc[b]);
                        }
                    }
                    w2_decode_nvfp4_8(pk1_cur, s_lut0, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask_cur >> b) & 1u) {
                            const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                            w2_dot_16_b(xb, lane + 32, fw, sc1, acc[b]);
                        }
                    }
                    if (lane < 8) {
                        w2_decode_nvfp4_8(pk2_cur, s_lut0, fw);
                        #pragma unroll
                        for (u32 b = 0u; b < 8u; ++b) {
                            if ((bmask_cur >> b) & 1u) {
                                const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                                w2_dot_16_b(xb, lane + 64, fw, sc2, acc[b]);
                            }
                        }
                    }
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask_cur >> b) & 1u) {
                            w2_accum_scalar_b(b, acc[b], s_weff[u * 8u + b] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                        }
                    }
                }
            }

            e_cur = e_nxt;
            bmask_cur = bmask_nxt;
            pk0_cur = pk0_nxt; pk1_cur = pk1_nxt; pk2_cur = pk2_nxt;
            sc0_b_cur = sc0_b_nxt; sc1_b_cur = sc1_b_nxt; sc2_b_cur = sc2_b_nxt;
        }
    } else if (expert_format == 2 && act_aligned && n_blocks == 72 && n_uniq > 0u) {
        // Exact Inkling-2-Mini I=1152 2x cross-expert software-pipelined MXFP8 fast path
        const int scale_cols = (I + 31) >> 5;
        const u32x4 z4 = {0u, 0u, 0u, 0u};

        int e_cur = s_exp[0];
        u32 bmask_cur = s_bmask[0];
        u32x4 pw0_cur = z4, pw1_cur = z4, pw2_cur = z4;
        unsigned char sc0_b_cur = 0u, sc1_b_cur = 0u, sc2_b_cur = 0u;
        if (e_cur >= 0 && bmask_cur != 0u) {
            const long long row_idx = (long long)e_cur * D + d;
            const u32x4* w_pk = reinterpret_cast<const u32x4*>(w2_data + row_idx * I);
            const unsigned char* sc_row = w2_scales + row_idx * scale_cols;
            pw0_cur = w_pk[lane];
            pw1_cur = w_pk[lane + 32];
            sc0_b_cur = sc_row[lane >> 1];
            sc1_b_cur = sc_row[(lane + 32) >> 1];
            if (lane < 8) {
                pw2_cur = w_pk[lane + 64];
                sc2_b_cur = sc_row[(lane + 64) >> 1];
            }
        }

        for (u32 u = 0u; u < n_uniq; ++u) {
            int e_nxt = -1;
            u32 bmask_nxt = 0u;
            u32x4 pw0_nxt = z4, pw1_nxt = z4, pw2_nxt = z4;
            unsigned char sc0_b_nxt = 0u, sc1_b_nxt = 0u, sc2_b_nxt = 0u;
            if (u + 1u < n_uniq) {
                e_nxt = s_exp[u + 1u];
                bmask_nxt = s_bmask[u + 1u];
                if (e_nxt >= 0 && bmask_nxt != 0u) {
                    const long long row_nxt = (long long)e_nxt * D + d;
                    const u32x4* w_pk_n = reinterpret_cast<const u32x4*>(w2_data + row_nxt * I);
                    const unsigned char* sc_row_n = w2_scales + row_nxt * scale_cols;
                    pw0_nxt = w_pk_n[lane];
                    pw1_nxt = w_pk_n[lane + 32];
                    sc0_b_nxt = sc_row_n[lane >> 1];
                    sc1_b_nxt = sc_row_n[(lane + 32) >> 1];
                    if (lane < 8) {
                        pw2_nxt = w_pk_n[lane + 64];
                        sc2_b_nxt = sc_row_n[(lane + 64) >> 1];
                    }
                }
            }

            if (e_cur >= 0 && bmask_cur != 0u) {
                const float sc0 = ue8m0_to_f32_b(sc0_b_cur);
                const float sc1 = ue8m0_to_f32_b(sc1_b_cur);
                const float sc2 = (lane < 8) ? ue8m0_to_f32_b(sc2_b_cur) : 0.0f;

                const u32 n_act = (u32)__builtin_popcount(bmask_cur);
                u32 m_rem = bmask_cur;
                const u32 b0 = (u32)__builtin_ctz(m_rem); m_rem &= m_rem - 1u;
                const u32 b1 = (n_act > 1u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 1u) m_rem &= m_rem - 1u;
                const u32 b2 = (n_act > 2u) ? (u32)__builtin_ctz(m_rem) : 0u; if (n_act > 2u) m_rem &= m_rem - 1u;
                const u32 b3 = (n_act > 3u) ? (u32)__builtin_ctz(m_rem) : 0u;

                if (n_act <= 4u) {
                    const u32x4* x0 = act4_base + ((long long)b0 * K_top + (int)s_ks[u * 8u + b0]) * stride_x4;
                    const u32x4* x1 = (n_act > 1u) ? (act4_base + ((long long)b1 * K_top + (int)s_ks[u * 8u + b1]) * stride_x4) : nullptr;
                    const u32x4* x2 = (n_act > 2u) ? (act4_base + ((long long)b2 * K_top + (int)s_ks[u * 8u + b2]) * stride_x4) : nullptr;
                    const u32x4* x3 = (n_act > 3u) ? (act4_base + ((long long)b3 * K_top + (int)s_ks[u * 8u + b3]) * stride_x4) : nullptr;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    u32 fw[8];
                    w2_decode_mxfp8_8(pw0_cur, s_lut0, s_lut1, fw);
                    w2_dot_16_b(x0, lane, fw, sc0, a0);
                    if (n_act > 1u) w2_dot_16_b(x1, lane, fw, sc0, a1);
                    if (n_act > 2u) w2_dot_16_b(x2, lane, fw, sc0, a2);
                    if (n_act > 3u) w2_dot_16_b(x3, lane, fw, sc0, a3);
                    w2_decode_mxfp8_8(pw1_cur, s_lut0, s_lut1, fw);
                    w2_dot_16_b(x0, lane + 32, fw, sc1, a0);
                    if (n_act > 1u) w2_dot_16_b(x1, lane + 32, fw, sc1, a1);
                    if (n_act > 2u) w2_dot_16_b(x2, lane + 32, fw, sc1, a2);
                    if (n_act > 3u) w2_dot_16_b(x3, lane + 32, fw, sc1, a3);
                    if (lane < 8) {
                        w2_decode_mxfp8_8(pw2_cur, s_lut0, s_lut1, fw);
                        w2_dot_16_b(x0, lane + 64, fw, sc2, a0);
                        if (n_act > 1u) w2_dot_16_b(x1, lane + 64, fw, sc2, a1);
                        if (n_act > 2u) w2_dot_16_b(x2, lane + 64, fw, sc2, a2);
                        if (n_act > 3u) w2_dot_16_b(x3, lane + 64, fw, sc2, a3);
                    }
                    w2_accum_scalar_b(b0, a0, s_weff[u * 8u + b0], t0, t1, t2, t3, t4, t5, t6, t7);
                    if (n_act > 1u) w2_accum_scalar_b(b1, a1, s_weff[u * 8u + b1], t0, t1, t2, t3, t4, t5, t6, t7);
                    if (n_act > 2u) w2_accum_scalar_b(b2, a2, s_weff[u * 8u + b2], t0, t1, t2, t3, t4, t5, t6, t7);
                    if (n_act > 3u) w2_accum_scalar_b(b3, a3, s_weff[u * 8u + b3], t0, t1, t2, t3, t4, t5, t6, t7);
                } else {
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    u32 fw[8];
                    w2_decode_mxfp8_8(pw0_cur, s_lut0, s_lut1, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) if ((bmask_cur >> b) & 1u) w2_dot_16_b(act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4, lane, fw, sc0, acc[b]);
                    w2_decode_mxfp8_8(pw1_cur, s_lut0, s_lut1, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) if ((bmask_cur >> b) & 1u) w2_dot_16_b(act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4, lane + 32, fw, sc1, acc[b]);
                    if (lane < 8) {
                        w2_decode_mxfp8_8(pw2_cur, s_lut0, s_lut1, fw);
                        #pragma unroll
                        for (u32 b = 0u; b < 8u; ++b) if ((bmask_cur >> b) & 1u) w2_dot_16_b(act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4, lane + 64, fw, sc2, acc[b]);
                    }
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) if ((bmask_cur >> b) & 1u) w2_accum_scalar_b(b, acc[b], s_weff[u * 8u + b], t0, t1, t2, t3, t4, t5, t6, t7);
                }
            }

            e_cur = e_nxt;
            bmask_cur = bmask_nxt;
            pw0_cur = pw0_nxt; pw1_cur = pw1_nxt; pw2_cur = pw2_nxt;
            sc0_b_cur = sc0_b_nxt; sc1_b_cur = sc1_b_nxt; sc2_b_cur = sc2_b_nxt;
        }
    } else {
        for (u32 u = 0u; u < n_uniq; ++u) {
            const int e = s_exp[u];
            const u32 bmask = s_bmask[u];
            if (e < 0 || bmask == 0u) continue;
            const float osc = s_oscale[u];
            const long long row_idx = (long long)e * D + d;

            if (expert_format == 1 && act_aligned) {
                const u32x2* w2_pk = reinterpret_cast<const u32x2*>(w2_data) + row_idx * n_blocks;
                const unsigned char* sc_row = w2_scales + row_idx * n_blocks;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x2 pk = w2_pk[blk];
                    const float b_sc = s_e4m3_f[sc_row[blk]];
                    u32 fw[8];
                    w2_decode_nvfp4_8(pk, s_lut0, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask >> b) & 1u) {
                            const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                            w2_dot_16_b(xb, blk, fw, b_sc, acc[b]);
                        }
                    }
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w2_accum_scalar_b(b, acc[b], s_weff[u * 8u + b] * osc, t0, t1, t2, t3, t4, t5, t6, t7);
                    }
                }
            } else if (expert_format == 2 && act_aligned) {
                const int scale_cols = (I + 31) >> 5;
                const u32x4* w_pk = reinterpret_cast<const u32x4*>(w2_data + row_idx * I);
                const unsigned char* sc_row = w2_scales + row_idx * scale_cols;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x4 pw = w_pk[blk];
                    const float b_sc = ue8m0_to_f32_b(sc_row[blk >> 1]);
                    u32 fw[8];
                    w2_decode_mxfp8_8(pw, s_lut0, s_lut1, fw);
                    #pragma unroll
                    for (u32 b = 0u; b < 8u; ++b) {
                        if ((bmask >> b) & 1u) {
                            const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                            w2_dot_16_b(xb, blk, fw, b_sc, acc[b]);
                        }
                    }
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w2_accum_scalar_b(b, acc[b], s_weff[u * 8u + b], t0, t1, t2, t3, t4, t5, t6, t7);
                    }
                }
            } else {
                // BF16 (expert_format == 0) or unaligned fallback
                const u16* w_row = reinterpret_cast<const u16*>(w2_data) + row_idx * I;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (act_aligned && ((((u64)w_row) & 15ULL) == 0ULL)) {
                    const u32x4* w4 = reinterpret_cast<const u32x4*>(w_row);
                    for (int k = lane; k < stride_x4; k += 32) {
                        const u32x4 wv = w4[k];
                        #pragma unroll
                        for (u32 b = 0u; b < 8u; ++b) {
                            if ((bmask >> b) & 1u) {
                                const u32x4* xb = act4_base + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * stride_x4;
                                const u32x4 xv = xb[k];
                                acc[b] = dot2_f32_bf16(xv[0], wv[0], acc[b]);
                                acc[b] = dot2_f32_bf16(xv[1], wv[1], acc[b]);
                                acc[b] = dot2_f32_bf16(xv[2], wv[2], acc[b]);
                                acc[b] = dot2_f32_bf16(xv[3], wv[3], acc[b]);
                            }
                        }
                    }
                } else {
                    for (int k = lane; k < I; k += 32) {
                        const float fw = bf16_to_f32(w_row[k]);
                        #pragma unroll
                        for (u32 b = 0u; b < 8u; ++b) {
                            if ((bmask >> b) & 1u) {
                                const u16* xb = act_bf16 + ((long long)b * K_top + (int)s_ks[u * 8u + b]) * I;
                                acc[b] = fmaf(bf16_to_f32(xb[k]), fw, acc[b]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (u32 b = 0u; b < 8u; ++b) {
                    if ((bmask >> b) & 1u) {
                        w2_accum_scalar_b(b, acc[b], s_weff[u * 8u + b], t0, t1, t2, t3, t4, t5, t6, t7);
                    }
                }
            }
        }
    }

    if (B > 0u) { float v = warp_reduce_sum(t0); if (lane == 0) out_bf16[(long long)0 * D + d] = f32_to_bf16(v); }
    if (B > 1u) { float v = warp_reduce_sum(t1); if (lane == 0) out_bf16[(long long)1 * D + d] = f32_to_bf16(v); }
    if (B > 2u) { float v = warp_reduce_sum(t2); if (lane == 0) out_bf16[(long long)2 * D + d] = f32_to_bf16(v); }
    if (B > 3u) { float v = warp_reduce_sum(t3); if (lane == 0) out_bf16[(long long)3 * D + d] = f32_to_bf16(v); }
    if (B > 4u) { float v = warp_reduce_sum(t4); if (lane == 0) out_bf16[(long long)4 * D + d] = f32_to_bf16(v); }
    if (B > 5u) { float v = warp_reduce_sum(t5); if (lane == 0) out_bf16[(long long)5 * D + d] = f32_to_bf16(v); }
    if (B > 6u) { float v = warp_reduce_sum(t6); if (lane == 0) out_bf16[(long long)6 * D + d] = f32_to_bf16(v); }
    if (B > 7u) { float v = warp_reduce_sum(t7); if (lane == 0) out_bf16[(long long)7 * D + d] = f32_to_bf16(v); }
}

// Batched Attention Prep + Direct Suffix KV Write for B <= 4
// Grid: ((2*H_q + 2*H_kv + 3) / 4, B, 1), Block: (128, 1, 1)
extern "C" __global__ void attn_prep_kv_b(
    const u16* __restrict__ q_raw,      // [B, H_q, D_h]
    const u16* __restrict__ q_l2_scale,
    u16* __restrict__ q_clipped,        // [B, H_q, D_h]
    const u16* __restrict__ rel_raw,    // [B, H_q, d_rel]
    const u16* __restrict__ rel_l2_scale,
    u16* __restrict__ rel_clipped,      // [B, H_q, d_rel]
    const u16* __restrict__ k_raw,      // [B, H_kv, D_h]
    const u16* __restrict__ k_sconv_w,
    const u16* __restrict__ k_dyn,      // [B, H_kv, K_conv]
    float* __restrict__ k_state,        // [B, K_conv-1, H_kv*D_h]
    u16* __restrict__ k_suffix,         // [B, suffix_cap, H_kv*D_h]
    const u16* __restrict__ v_raw,      // [B, H_kv, D_h]
    const u16* __restrict__ v_sconv_w,
    const u16* __restrict__ v_dyn,      // [B, H_kv, K_conv]
    float* __restrict__ v_state,        // [B, K_conv-1, H_kv*D_h]
    u16* __restrict__ v_suffix,         // [B, suffix_cap, H_kv*D_h]
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    u32 d_rel,
    u32 K_conv,
    u32 is_local,
    float qk_thresh,
    float rel_thresh,
    float log_alpha,
    float log_n_floor,
    float eps,
    const u32* __restrict__ io_ptr,     // [0]=pos_offset, [1]=prefix_len
    u32 suffix_cap
) {
    const u32 b = blockIdx.y;
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 use_log_scale = (is_local == 0u) ? 1u : 0u;
    const u32 eff_pos = io_ptr[0];
    const u32 prefix_len = io_ptr[1];
    const u32 suffix_idx = eff_pos - prefix_len;

    if (wid < H_q) {
        const u64 b_off = (u64)b * H_q * D_h;
        const u32 base = wid * D_h;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            float xv = bf16_to_f32(q_raw[b_off + base + d]);
            float sv = (q_l2_scale != nullptr) ? bf16_to_f32(q_l2_scale[base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(0u, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            q_clipped[b_off + base + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid1 = wid - H_q;
    if (wid1 < H_q) {
        const u64 b_off = (u64)b * H_q * d_rel;
        const u32 base = wid1 * d_rel;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            float xv = bf16_to_f32(rel_raw[b_off + base + d]);
            float sv = (rel_l2_scale != nullptr) ? bf16_to_f32(rel_l2_scale[base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = rel_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(0u, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            rel_clipped[b_off + base + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid2 = wid1 - H_q;
    const u32 C = H_kv * D_h;
    const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;
    const u64 kv_dst_off = ((u64)b * suffix_cap + (u64)suffix_idx) * (u64)C;

    if (wid2 < H_kv) {
        const u32 h = wid2;
        const u32 base = h * D_h;
        const float inv_s = (is_local != 0u) ? rsqrtf((float)(K_conv + 1u)) : rsqrtf((float)(2u * K_conv + 1u));
        const u16* kr_b = k_raw + (u64)b * C;
        float* ks_b = (k_state != nullptr) ? (k_state + (u64)b * hist * C) : nullptr;
        float dyn_w[8];
        if (is_local == 0u) {
            const u64 db = (u64)b * H_kv * K_conv + (u64)h * K_conv;
            for (u32 l = 0u; l < K_conv; ++l) {
                dyn_w[l] = (k_dyn != nullptr) ? bf16_to_f32(k_dyn[db + l]) : 1.0f;
            }
        }
        float kv_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            const u32 c = base + d;
            float x_cur = bf16_to_f32(kr_b[c]);
            float s_hist[7];
            for (u32 s = 0u; s < hist; ++s) {
                s_hist[s] = (ks_b != nullptr) ? ks_b[(u64)s * C + c] : 0.0f;
            }
            float acc = x_cur;
            if (is_local != 0u) {
                const u32 w_base = c * K_conv;
                acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                for (u32 lag = 1u; lag < K_conv; ++lag) {
                    acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[hist - lag], acc);
                }
            } else {
                acc = fmaf(bf16_to_f32(k_sconv_w[c]) + dyn_w[0], x_cur, acc);
                for (u32 l = 1u; l < K_conv; ++l) {
                    acc = fmaf(bf16_to_f32(k_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[hist - l], acc);
                }
            }
            if (ks_b != nullptr && hist > 0u) {
                for (u32 s = 0u; s + 1u < hist; ++s) {
                    ks_b[(u64)s * C + c] = s_hist[s + 1u];
                }
                ks_b[(u64)(hist - 1u) * C + c] = x_cur;
            }
            float kv = bf16_to_f32(f32_to_bf16(acc * inv_s));
            kv_reg[ni++] = kv;
            sum_sq = fmaf(kv, kv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            k_suffix[kv_dst_off + base + d] = f32_to_bf16(kv_reg[ni++] * factor);
        }
        return;
    }

    const u32 wid3 = wid2 - H_kv;
    if (wid3 < H_kv) {
        const u32 h = wid3;
        const u32 base = h * D_h;
        const float inv_s = (is_local != 0u) ? rsqrtf((float)(K_conv + 1u)) : rsqrtf((float)(2u * K_conv + 1u));
        const u16* vr_b = v_raw + (u64)b * C;
        float* vs_b = (v_state != nullptr) ? (v_state + (u64)b * hist * C) : nullptr;
        float dyn_w[8];
        if (is_local == 0u) {
            const u64 db = (u64)b * H_kv * K_conv + (u64)h * K_conv;
            for (u32 l = 0u; l < K_conv; ++l) {
                dyn_w[l] = (v_dyn != nullptr) ? bf16_to_f32(v_dyn[db + l]) : 1.0f;
            }
        }
        float vv_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            const u32 c = base + d;
            float x_cur = bf16_to_f32(vr_b[c]);
            float s_hist[7];
            for (u32 s = 0u; s < hist; ++s) {
                s_hist[s] = (vs_b != nullptr) ? vs_b[(u64)s * C + c] : 0.0f;
            }
            float acc = x_cur;
            if (is_local != 0u) {
                const u32 w_base = c * K_conv;
                acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                for (u32 lag = 1u; lag < K_conv; ++lag) {
                    acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[hist - lag], acc);
                }
            } else {
                acc = fmaf(bf16_to_f32(v_sconv_w[c]) + dyn_w[0], x_cur, acc);
                for (u32 l = 1u; l < K_conv; ++l) {
                    acc = fmaf(bf16_to_f32(v_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[hist - l], acc);
                }
            }
            if (vs_b != nullptr && hist > 0u) {
                for (u32 s = 0u; s + 1u < hist; ++s) {
                    vs_b[(u64)s * C + c] = s_hist[s + 1u];
                }
                vs_b[(u64)(hist - 1u) * C + c] = x_cur;
            }
            float vv = bf16_to_f32(f32_to_bf16(acc * inv_s));
            vv_reg[ni++] = vv;
            sum_sq = fmaf(vv, vv, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / (float)D_h + eps);
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            v_suffix[kv_dst_off + base + d] = f32_to_bf16(vv_reg[ni++] * inv_rms);
        }
    }
}

// Batched Shared-Prefix FlashAttention Decode for B <= 4 (reads shared K_prefix/V_prefix + per-seq K_suffix/V_suffix!)
// Grid: (H_q, B, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void flash_attn_decode_graph_b(
    const u16* __restrict__ Q,          // [B, H_q, D]
    const u16* __restrict__ K_prefix,   // [kv_capacity, H_kv, D]
    const u16* __restrict__ V_prefix,   // [kv_capacity, H_kv, D]
    const u16* __restrict__ K_suffix,   // [B, suffix_cap, H_kv, D]
    const u16* __restrict__ V_suffix,   // [B, suffix_cap, H_kv, D]
    const u16* __restrict__ rel_states, // [B, H_q, d_rel]
    const u16* __restrict__ rel_proj,
    const float* __restrict__ sink,     // [B, H_q]
    u16* __restrict__ O,                // [B, H_q, D]
    const u32* __restrict__ io_ptr,     // [0]=q_pos, [1]=prefix_len
    u32 kv_capacity,
    u32 suffix_cap,
    u32 H_q,
    u32 H_kv,
    u32 D,
    u32 rel_extent,
    u32 d_rel,
    u32 sliding_window,
    u32 pinned_prefix_len,
    float scale
) {
    const u32 h_q = blockIdx.x;
    const u32 b = blockIdx.y;
    if (h_q >= H_q) return;

    const u32 q_pos = io_ptr[0];
    const u32 prefix_len = io_ptr[1];
    const u32 kv_len = (q_pos + 1u < kv_capacity) ? (q_pos + 1u) : kv_capacity;
    const u32 kv_stride_t = H_kv * D;
    const u32 kv_stride_h = D;

    const u16* Q_b = Q + (u64)b * H_q * D;
    const u16* rel_b = (rel_states != nullptr) ? (rel_states + (u64)b * H_q * d_rel) : nullptr;
    const float* sink_b = (sink != nullptr) ? (sink + (u64)b * H_q) : nullptr;
    u16* O_b = O + (u64)b * H_q * D;
    const u16* K_suf_b = K_suffix + (u64)b * suffix_cap * kv_stride_t;
    const u16* V_suf_b = V_suffix + (u64)b * suffix_cap * kv_stride_t;

    const u32 gqa_ratio = H_q / H_kv;
    const u32 h_kv = h_q / gqa_ratio;

    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;

    const float FA_G_LOG2E = 1.44269504088896340736f;
    const float FA_G_NEG_INF = -3.402823466e+38f;
    const bool has_fused_rel = (rel_b != nullptr && rel_proj != nullptr && rel_extent > 0u && d_rel > 0u);
    const float scale_log2 = scale * FA_G_LOG2E;

    u32 r_start[2];
    u32 r_end[2];
    compute_decode_ranges_g(kv_len, q_pos, sliding_window, pinned_prefix_len, r_start, r_end);

    const u64 h_kv_off = (u64)h_kv * kv_stride_h;

    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sO[8][128];

    const bool fast_d128_vec =
        (D == 128u) &&
        (!has_fused_rel || d_rel <= 16u) &&
        ((kv_stride_t & 7u) == 0u) &&
        ((kv_stride_h & 7u) == 0u) &&
        ((((u64)Q_b) & 15ULL) == 0ULL) &&
        ((((u64)K_prefix) & 15ULL) == 0ULL) &&
        ((((u64)V_prefix) & 15ULL) == 0ULL) &&
        ((((u64)K_suf_b) & 15ULL) == 0ULL) &&
        ((((u64)V_suf_b) & 15ULL) == 0ULL);

    if (fast_d128_vec) {
        const u32 sub_warp = tid >> 4;
        const u32 sub_lane = lane & 15u;
        const u32 half = lane >> 4;
        const u32 d_base = sub_lane * 8u;

        u32x4 qv4 = *reinterpret_cast<const u32x4*>(Q_b + (u64)h_q * 128u + d_base);
        float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float rs_val = (has_fused_rel && sub_lane < d_rel)
            ? (bf16_to_f32(rel_b[(u64)h_q * d_rel + sub_lane]) * FA_G_LOG2E)
            : 0.0f;

        float m_w = FA_G_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 2u; ++rng) {
            u32 ps = r_start[rng];
            u32 pe = r_end[rng];
            if (ps >= pe) continue;
            bool rng_has_rel = has_fused_rel && ((q_pos - (pe - 1u)) < rel_extent);

            for (u32 j = ps + sub_warp; j < pe; j += 16u) {
                const u16* k_src = (j < prefix_len)
                    ? (K_prefix + (u64)j * kv_stride_t + h_kv_off + d_base)
                    : (K_suf_b + (u64)(j - prefix_len) * kv_stride_t + h_kv_off + d_base);
                const u16* v_src = (j < prefix_len)
                    ? (V_prefix + (u64)j * kv_stride_t + h_kv_off + d_base)
                    : (V_suf_b + (u64)(j - prefix_len) * kv_stride_t + h_kv_off + d_base);
                u32x4 kv4 = *reinterpret_cast<const u32x4*>(k_src);
                u32x4 vv4 = *reinterpret_cast<const u32x4*>(v_src);

                float dot = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                dot = dot2_f32_bf16(qv4[1], kv4[1], dot);
                dot = dot2_f32_bf16(qv4[2], kv4[2], dot);
                dot = dot2_f32_bf16(qv4[3], kv4[3], dot);
                dot = sub_warp_reduce_sum_16_g(dot) * scale_log2;

                if (rng_has_rel) {
                    u32 dist = q_pos - j;
                    if (dist < rel_extent) {
                        float rp = (sub_lane < d_rel)
                            ? bf16_to_f32(rel_proj[(u64)sub_lane * rel_extent + dist])
                            : 0.0f;
                        dot += sub_warp_reduce_sum_16_g(rs_val * rp);
                    }
                }

                float m_new = fmaxf(m_w, dot);
                float alpha = exp2f(m_w - m_new);
                float p = exp2f(dot - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;

                float vf[8];
                unpack_bf16x8_g(vv4, vf);
                #pragma unroll
                for (u32 c = 0u; c < 8u; ++c) {
                    o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                }
            }
        }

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
            q_reg[c] = (d < D) ? (bf16_to_f32(Q_b[(u64)h_q * D + d]) * scale_log2) : 0.0f;
            o_reg[c] = 0.0f;
        }
        float rs_val = (has_fused_rel && lane < d_rel)
            ? (bf16_to_f32(rel_b[(u64)h_q * d_rel + lane]) * FA_G_LOG2E)
            : 0.0f;

        float m_w = FA_G_NEG_INF;
        float l_w = 0.0f;

        for (u32 rng = 0u; rng < 2u; ++rng) {
            for (u32 j = r_start[rng] + warp_id; j < r_end[rng]; j += 8u) {
                const u16* k_row = (j < prefix_len)
                    ? (K_prefix + (u64)j * kv_stride_t + h_kv_off)
                    : (K_suf_b + (u64)(j - prefix_len) * kv_stride_t + h_kv_off);
                const u16* v_row = (j < prefix_len)
                    ? (V_prefix + (u64)j * kv_stride_t + h_kv_off)
                    : (V_suf_b + (u64)(j - prefix_len) * kv_stride_t + h_kv_off);
                float dot = 0.0f;
                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    if (d < D) dot = fmaf(q_reg[c], bf16_to_f32(k_row[d]), dot);
                }
                dot = warp_reduce_sum(dot);

                u32 dist = q_pos - j;
                if (has_fused_rel && dist < rel_extent) {
                    float rp = (lane < d_rel) ? bf16_to_f32(rel_proj[(u64)lane * rel_extent + dist]) : 0.0f;
                    dot += warp_reduce_sum(rs_val * rp);
                }

                float m_new = fmaxf(m_w, dot);
                float alpha = exp2f(m_w - m_new);
                float p = exp2f(dot - m_new);
                l_w = l_w * alpha + p;
                m_w = m_new;

                #pragma unroll
                for (u32 c = 0u; c < 4u; ++c) {
                    u32 d = lane + c * 32u;
                    float vv = (d < D) ? bf16_to_f32(v_row[d]) : 0.0f;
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
            if (d < D) sO[warp_id][d] = o_reg[c];
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        float sink_log2 = (sink_b != nullptr) ? (sink_b[h_q] * FA_G_LOG2E) : FA_G_NEG_INF;
        float m_all = sink_log2;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (sL[w] > 0.0f) m_all = fmaxf(m_all, sM[w]);
        }

        float l_all = (sink_b != nullptr) ? exp2f(sink_log2 - m_all) : 0.0f;
        float w_scale[8];
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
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
                for (u32 w = 0u; w < 8u; ++w) {
                    acc = fmaf(w_scale[w], sO[w][d], acc);
                }
                O_b[(u64)h_q * D + d] = f32_to_bf16(acc * inv_l);
            }
        }
    }
}

// Batched Exact Greedy / Gumbel-Max Stochastic Sampler + FP64 LSE for B <= 4
// Stage 1 Grid: (n_parts, B, 1), Block: (256, 1, 1)
extern "C" __global__ void logits_sample_stage1_b(
    const float* __restrict__ logits,  // [B, V]
    const u32* __restrict__ io_params, // [0]=pos, [1]=prefix_len, [2]=inv_temp_bits, [3]=0, [4+2*b]=seed_lo, [5+2*b]=seed_hi
    float* __restrict__ part_max,      // [B, n_parts]
    float* __restrict__ part_key,      // [B, n_parts]
    u32* __restrict__ part_idx,        // [B, n_parts]
    float* __restrict__ part_pick_s,   // [B, n_parts]
    double* __restrict__ part_sum,     // [B, n_parts]
    u32 V
) {
    const u32 b = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 n_blocks = gridDim.x;
    const u32 chunk = (V + n_blocks - 1u) / n_blocks;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < V) ? (start + chunk) : V;

    const float* logits_b = logits + (u64)b * V;
    const u32 part_off = b * n_blocks + blockIdx.x;
    const u32 inv_temp_bits = io_params[2];
    const float NEG_INF = __uint_as_float(0xFF800000u);

    __shared__ float s_max[256];
    __shared__ float s_key[256];
    __shared__ u32 s_idx[256];
    __shared__ float s_pick_s[256];
    __shared__ double s_sum[256];

    if (inv_temp_bits == 0u) {
        float my_max = NEG_INF;
        u32 my_idx = 0xFFFFFFFFu;
        for (u32 i = start + tid; i < end; i += 256u) {
            float v = logits_b[i];
            if (better_max_idx(v, i, my_max, my_idx)) {
                my_max = v;
                my_idx = i;
            }
        }
        s_max[tid] = my_max;
        s_idx[tid] = my_idx;
        __syncthreads();

        for (u32 stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) {
                float ov = s_max[tid + stride];
                u32 oi = s_idx[tid + stride];
                if (better_max_idx(ov, oi, s_max[tid], s_idx[tid])) {
                    s_max[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }

        const float blk_max = s_max[0];
        const u32 blk_idx = s_idx[0];

        double my_sum = 0.0;
        if (blk_max > -1e20f) {
            for (u32 i = start + tid; i < end; i += 256u) {
                float v = logits_b[i];
                if (v > -1e20f) {
                    my_sum += exp((double)v - (double)blk_max);
                }
            }
        }
        s_sum[tid] = my_sum;
        __syncthreads();

        for (u32 stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride) s_sum[tid] += s_sum[tid + stride];
            __syncthreads();
        }

        if (tid == 0u) {
            part_max[part_off] = blk_max;
            part_key[part_off] = blk_max;
            part_idx[part_off] = blk_idx;
            part_pick_s[part_off] = blk_max;
            part_sum[part_off] = s_sum[0];
        }
        return;
    }

    const float inv_temp = __uint_as_float(inv_temp_bits);
    const u64 step_seed = ((u64)io_params[5u + 2u * b] << 32) | (u64)io_params[4u + 2u * b];

    float my_max = NEG_INF;
    float my_key = NEG_INF;
    u32 my_idx = 0xFFFFFFFFu;
    float my_pick_s = NEG_INF;

    for (u32 i = start + tid; i < end; i += 256u) {
        float s = logits_b[i] * inv_temp;
        if (s > my_max) my_max = s;
        if (s > -1e20f) {
            u64 h = splitmix64_dev(step_seed ^ ((u64)i * 0x9E3779B97F4A7C15ULL));
            double u = ((double)(h >> 11) + 0.5) * 1.1102230246251565e-16;
            float key = s + (float)(-log(-log(u)));
            if (better_max_idx(key, i, my_key, my_idx)) {
                my_key = key;
                my_idx = i;
                my_pick_s = s;
            }
        }
    }

    s_max[tid] = my_max;
    s_key[tid] = my_key;
    s_idx[tid] = my_idx;
    s_pick_s[tid] = my_pick_s;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
            float ok = s_key[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ok, oi, s_key[tid], s_idx[tid])) {
                s_key[tid] = ok;
                s_idx[tid] = oi;
                s_pick_s[tid] = s_pick_s[tid + stride];
            }
        }
        __syncthreads();
    }

    const float blk_max = s_max[0];

    double my_sum = 0.0;
    if (blk_max > -1e20f) {
        for (u32 i = start + tid; i < end; i += 256u) {
            float s = logits_b[i] * inv_temp;
            if (s > -1e20f) {
                my_sum += exp((double)s - (double)blk_max);
            }
        }
    }

    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }

    if (tid == 0u) {
        part_max[part_off] = blk_max;
        part_key[part_off] = s_key[0];
        part_idx[part_off] = s_idx[0];
        part_pick_s[part_off] = s_pick_s[0];
        part_sum[part_off] = s_sum[0];
    }
}

// Stage 2 Grid: (1, B, 1), Block: (256, 1, 1)
extern "C" __global__ void logits_sample_stage2_b(
    const float* __restrict__ part_max,
    const float* __restrict__ part_key,
    const u32* __restrict__ part_idx,
    const float* __restrict__ part_pick_s,
    const double* __restrict__ part_sum,
    u32* __restrict__ out_pairs, // [B * 2]
    u32 n_parts
) {
    const u32 b = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 base = b * n_parts;
    const float NEG_INF = __uint_as_float(0xFF800000u);

    __shared__ float s_max[256];
    __shared__ float s_key[256];
    __shared__ u32 s_idx[256];
    __shared__ float s_pick_s[256];
    __shared__ double s_sum[256];

    float my_max = NEG_INF;
    float my_key = NEG_INF;
    u32 my_idx = 0xFFFFFFFFu;
    float my_pick_s = NEG_INF;
    for (u32 p = tid; p < n_parts; p += 256u) {
        const float pm = part_max[base + p];
        if (pm > my_max) my_max = pm;
        const float pk = part_key[base + p];
        const u32 pi = part_idx[base + p];
        if (better_max_idx(pk, pi, my_key, my_idx)) {
            my_key = pk;
            my_idx = pi;
            my_pick_s = part_pick_s[base + p];
        }
    }
    s_max[tid] = my_max;
    s_key[tid] = my_key;
    s_idx[tid] = my_idx;
    s_pick_s[tid] = my_pick_s;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
            float ok = s_key[tid + stride];
            u32 oi = s_idx[tid + stride];
            if (better_max_idx(ok, oi, s_key[tid], s_idx[tid])) {
                s_key[tid] = ok;
                s_idx[tid] = oi;
                s_pick_s[tid] = s_pick_s[tid + stride];
            }
        }
        __syncthreads();
    }

    const float g_max = s_max[0];
    const u32 g_idx = s_idx[0];
    const float g_pick_s = s_pick_s[0];

    double my_sum = 0.0;
    if (g_max > -1e20f) {
        for (u32 p = tid; p < n_parts; p += 256u) {
            const float pm = part_max[base + p];
            if (pm > -1e20f) {
                my_sum += part_sum[base + p] * exp((double)pm - (double)g_max);
            }
        }
    }

    s_sum[tid] = my_sum;
    __syncthreads();

    for (u32 stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }

    if (tid == 0u) {
        const u32 chosen_idx = (g_idx == 0xFFFFFFFFu) ? 0u : g_idx;
        const float chosen_s = (g_idx == 0xFFFFFFFFu) ? g_max : g_pick_s;
        double sum_clamped = (s_sum[0] > 1e-30) ? s_sum[0] : 1e-30;
        double lse = (double)g_max + log(sum_clamped);
        float logprob = (float)((double)chosen_s - lse);
        out_pairs[2u * b] = chosen_idx;
        out_pairs[2u * b + 1u] = __float_as_uint(logprob);
    }
}

// ============================================================================
// Direct GPU-Driven Small-Batch (2 <= T <= 256) Quantized MoE Forward Kernels
// Eliminates 384 host syncs, 196 GB BF16 dequant traffic, and 6,144 tiny GEMMs!
// ============================================================================

// Single-block routing map build for all E <= 512 experts at once (zero host syncs).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void moe_small_batch_build_map(
    const int* __restrict__ topk_idx,   // [T * K_top]
    const float* __restrict__ topk_w,   // [T * K_top]
    int* __restrict__ offsets,          // [E + 1]
    int* __restrict__ sorted_toks,      // [T * K_top]
    int* __restrict__ sorted_kpos,      // optional [T * K_top] (nullable)
    float* __restrict__ sorted_w,       // [T * K_top]
    int T,
    int K_top,
    int E
) {
    __shared__ int s_counts[512];
    __shared__ int s_offsets[513];
    __shared__ int s_cursors[512];

    const int tid = (int)threadIdx.x;
    for (int e = tid; e < E; e += 256) {
        s_counts[e] = 0;
    }
    __syncthreads();

    const int total = T * K_top;
    for (int idx = tid; idx < total; idx += 256) {
        int e = topk_idx[idx];
        if (e >= 0 && e < E) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            s_offsets[e] = sum;
            s_cursors[e] = sum;
            sum += s_counts[e];
        }
        s_offsets[E] = sum;
    }
    __syncthreads();

    for (int e = tid; e <= E; e += 256) {
        offsets[e] = s_offsets[e];
    }

    for (int idx = tid; idx < total; idx += 256) {
        int e = topk_idx[idx];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursors[e], 1);
            int tok = idx / K_top;
            sorted_toks[pos] = tok;
            if (sorted_kpos != nullptr) sorted_kpos[pos] = idx - tok * K_top;
            sorted_w[pos] = topk_w[idx];
        }
    }
}

// ============================================================================
// Direct Quantized RDNA3 Wave32 BF16 WMMA Small-Batch MoE (2 <= T <= 512)
// Forward + Backward: TM=32 (2x16 WMMA) single-pass weight reuse, 16-entry
// zero-bank-conflict E2M1 LUT, register-only E4M3FN->BF16, coalesced stores!
// ============================================================================

typedef short sb_bf16x16 __attribute__((ext_vector_type(16)));
typedef float sb_f32x8   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ sb_f32x8 sb_wmma_bf16(sb_bf16x16 a, sb_bf16x16 b, sb_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ u16 sb_f32_to_bf16_fast(float f) {
    u32 u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}

__device__ __forceinline__ sb_bf16x16 sb_load_bf16x16_v4(const u16* __restrict__ ptr) {
    const u32x4* p = reinterpret_cast<const u32x4*>(ptr);
    const u32x4 v0 = p[0];
    const u32x4 v1 = p[1];
    sb_bf16x16 f;
    f[0]  = (short)(v0[0] & 0xFFFFu); f[1]  = (short)(v0[0] >> 16);
    f[2]  = (short)(v0[1] & 0xFFFFu); f[3]  = (short)(v0[1] >> 16);
    f[4]  = (short)(v0[2] & 0xFFFFu); f[5]  = (short)(v0[2] >> 16);
    f[6]  = (short)(v0[3] & 0xFFFFu); f[7]  = (short)(v0[3] >> 16);
    f[8]  = (short)(v1[0] & 0xFFFFu); f[9]  = (short)(v1[0] >> 16);
    f[10] = (short)(v1[1] & 0xFFFFu); f[11] = (short)(v1[1] >> 16);
    f[12] = (short)(v1[2] & 0xFFFFu); f[13] = (short)(v1[2] >> 16);
    f[14] = (short)(v1[3] & 0xFFFFu); f[15] = (short)(v1[3] >> 16);
    return f;
}

__device__ __forceinline__ sb_bf16x16 sb_load_bf16x16_v2(const u16* __restrict__ ptr) {
    const u32x2* p = reinterpret_cast<const u32x2*>(ptr);
    const u32x2 v0 = p[0];
    const u32x2 v1 = p[1];
    const u32x2 v2 = p[2];
    const u32x2 v3 = p[3];
    sb_bf16x16 f;
    f[0]  = (short)(v0[0] & 0xFFFFu); f[1]  = (short)(v0[0] >> 16);
    f[2]  = (short)(v0[1] & 0xFFFFu); f[3]  = (short)(v0[1] >> 16);
    f[4]  = (short)(v1[0] & 0xFFFFu); f[5]  = (short)(v1[0] >> 16);
    f[6]  = (short)(v1[1] & 0xFFFFu); f[7]  = (short)(v1[1] >> 16);
    f[8]  = (short)(v2[0] & 0xFFFFu); f[9]  = (short)(v2[0] >> 16);
    f[10] = (short)(v2[1] & 0xFFFFu); f[11] = (short)(v2[1] >> 16);
    f[12] = (short)(v3[0] & 0xFFFFu); f[13] = (short)(v3[0] >> 16);
    f[14] = (short)(v3[1] & 0xFFFFu); f[15] = (short)(v3[1] >> 16);
    return f;
}

__device__ __forceinline__ short sb_f8_e4m3fn_to_bf16_s(u32 b) {
    return (short)(__float_as_uint(f8_e4m3fn_to_f32_b(b)) >> 16);
}

__device__ __forceinline__ sb_bf16x16 sb_unpack_nvfp4_bf16x16(u32x2 pk, const u32* __restrict__ s_e2m1_u32) {
    sb_bf16x16 f;
    const u32 p0 = pk[0], p1 = pk[1];
    f[0]  = (short)s_e2m1_u32[ p0        & 0xFu];
    f[1]  = (short)s_e2m1_u32[(p0 >>  4) & 0xFu];
    f[2]  = (short)s_e2m1_u32[(p0 >>  8) & 0xFu];
    f[3]  = (short)s_e2m1_u32[(p0 >> 12) & 0xFu];
    f[4]  = (short)s_e2m1_u32[(p0 >> 16) & 0xFu];
    f[5]  = (short)s_e2m1_u32[(p0 >> 20) & 0xFu];
    f[6]  = (short)s_e2m1_u32[(p0 >> 24) & 0xFu];
    f[7]  = (short)s_e2m1_u32[(p0 >> 28) & 0xFu];
    f[8]  = (short)s_e2m1_u32[ p1        & 0xFu];
    f[9]  = (short)s_e2m1_u32[(p1 >>  4) & 0xFu];
    f[10] = (short)s_e2m1_u32[(p1 >>  8) & 0xFu];
    f[11] = (short)s_e2m1_u32[(p1 >> 12) & 0xFu];
    f[12] = (short)s_e2m1_u32[(p1 >> 16) & 0xFu];
    f[13] = (short)s_e2m1_u32[(p1 >> 20) & 0xFu];
    f[14] = (short)s_e2m1_u32[(p1 >> 24) & 0xFu];
    f[15] = (short)s_e2m1_u32[(p1 >> 28) & 0xFu];
    return f;
}

__device__ __forceinline__ u32x2 sb_make_u32x2(u32 a, u32 b) {
    u32x2 v = {a, b};
    return v;
}

__device__ __forceinline__ sb_bf16x16 sb_unpack_nvfp4_bf16x16_lut256(u32x2 pk, const u32* __restrict__ s_pair) {
    const u32 p0 = pk[0], p1 = pk[1];
    const u32 u0 = s_pair[ p0        & 0xFFu];
    const u32 u1 = s_pair[(p0 >>  8) & 0xFFu];
    const u32 u2 = s_pair[(p0 >> 16) & 0xFFu];
    const u32 u3 = s_pair[ p0 >> 24         ];
    const u32 u4 = s_pair[ p1        & 0xFFu];
    const u32 u5 = s_pair[(p1 >>  8) & 0xFFu];
    const u32 u6 = s_pair[(p1 >> 16) & 0xFFu];
    const u32 u7 = s_pair[ p1 >> 24         ];
    sb_bf16x16 f;
    f[0]  = (short)(u0 & 0xFFFFu); f[1]  = (short)(u0 >> 16);
    f[2]  = (short)(u1 & 0xFFFFu); f[3]  = (short)(u1 >> 16);
    f[4]  = (short)(u2 & 0xFFFFu); f[5]  = (short)(u2 >> 16);
    f[6]  = (short)(u3 & 0xFFFFu); f[7]  = (short)(u3 >> 16);
    f[8]  = (short)(u4 & 0xFFFFu); f[9]  = (short)(u4 >> 16);
    f[10] = (short)(u5 & 0xFFFFu); f[11] = (short)(u5 >> 16);
    f[12] = (short)(u6 & 0xFFFFu); f[13] = (short)(u6 >> 16);
    f[14] = (short)(u7 & 0xFFFFu); f[15] = (short)(u7 >> 16);
    return f;
}

__device__ __forceinline__ sb_bf16x16 sb_unpack_fp8_bf16x16_lut(u32x2 pk0, u32x2 pk1, const u32* __restrict__ s_fp8) {
    const u32 w0 = pk0[0], w1 = pk0[1], w2 = pk1[0], w3 = pk1[1];
    sb_bf16x16 f;
    f[0]  = (short)s_fp8[ w0        & 0xFFu]; f[1]  = (short)s_fp8[(w0 >>  8) & 0xFFu];
    f[2]  = (short)s_fp8[(w0 >> 16) & 0xFFu]; f[3]  = (short)s_fp8[ w0 >> 24         ];
    f[4]  = (short)s_fp8[ w1        & 0xFFu]; f[5]  = (short)s_fp8[(w1 >>  8) & 0xFFu];
    f[6]  = (short)s_fp8[(w1 >> 16) & 0xFFu]; f[7]  = (short)s_fp8[ w1 >> 24         ];
    f[8]  = (short)s_fp8[ w2        & 0xFFu]; f[9]  = (short)s_fp8[(w2 >>  8) & 0xFFu];
    f[10] = (short)s_fp8[(w2 >> 16) & 0xFFu]; f[11] = (short)s_fp8[ w2 >> 24         ];
    f[12] = (short)s_fp8[ w3        & 0xFFu]; f[13] = (short)s_fp8[(w3 >>  8) & 0xFFu];
    f[14] = (short)s_fp8[(w3 >> 16) & 0xFFu]; f[15] = (short)s_fp8[ w3 >> 24         ];
    return f;
}

__device__ __forceinline__ sb_bf16x16 sb_unpack_fp8_bf16x16(u32x4 pk) {
    sb_bf16x16 f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const u32 wq = pk[q];
        f[q * 4 + 0] = sb_f8_e4m3fn_to_bf16_s( wq        & 0xFFu);
        f[q * 4 + 1] = sb_f8_e4m3fn_to_bf16_s((wq >>  8) & 0xFFu);
        f[q * 4 + 2] = sb_f8_e4m3fn_to_bf16_s((wq >> 16) & 0xFFu);
        f[q * 4 + 3] = sb_f8_e4m3fn_to_bf16_s( wq >> 24         );
    }
    return f;
}

__device__ __forceinline__ void w13_dedup_emit(
    float ga,
    float ua,
    float post_scale,
    int lane,
    u32 u,
    u32 b,
    int i,
    int I,
    int K_top,
    const int* __restrict__ uniq_kslot,
    u16* __restrict__ act_bf16,
    float gate_cap,
    float up_cap
) {
    const float gv = warp_reduce_sum(ga) * post_scale;
    const float uv = warp_reduce_sum(ua) * post_scale;
    if (lane == 0) {
        const int ks = uniq_kslot[u * 8u + b];
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
        const float sig  = fast_sigmoid_f32_b(gv);
        act_bf16[((long long)b * K_top + ks) * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

__device__ __forceinline__ void w13_dot_nvfp4_row(
    const u32x4* __restrict__ sx4_row,
    int blk,
    const u32 wg_b[8],
    const u32 wu_b[8],
    float sc_g,
    float sc_u,
    float& ga,
    float& ua
) {
    const u32x4 xlo = sx4_row[blk << 1];
    const u32x4 xhi = sx4_row[(blk << 1) | 1];
    float dg = dot2_f32_bf16(xlo[0], wg_b[0], 0.0f);
    float du = dot2_f32_bf16(xlo[0], wu_b[0], 0.0f);
    dg = dot2_f32_bf16(xlo[1], wg_b[1], dg); du = dot2_f32_bf16(xlo[1], wu_b[1], du);
    dg = dot2_f32_bf16(xlo[2], wg_b[2], dg); du = dot2_f32_bf16(xlo[2], wu_b[2], du);
    dg = dot2_f32_bf16(xlo[3], wg_b[3], dg); du = dot2_f32_bf16(xlo[3], wu_b[3], du);
    dg = dot2_f32_bf16(xhi[0], wg_b[4], dg); du = dot2_f32_bf16(xhi[0], wu_b[4], du);
    dg = dot2_f32_bf16(xhi[1], wg_b[5], dg); du = dot2_f32_bf16(xhi[1], wu_b[5], du);
    dg = dot2_f32_bf16(xhi[2], wg_b[6], dg); du = dot2_f32_bf16(xhi[2], wu_b[6], du);
    dg = dot2_f32_bf16(xhi[3], wg_b[7], dg); du = dot2_f32_bf16(xhi[3], wu_b[7], du);
    ga = fmaf(dg, sc_g, ga);
    ua = fmaf(du, sc_u, ua);
}

__device__ __forceinline__ void w2_dot_row(
    const u32x4* __restrict__ sx4_row,
    int blk,
    const u32 fw_b[8],
    float b_sc,
    float& acc
) {
    const u32x4 xlo = sx4_row[blk << 1];
    const u32x4 xhi = sx4_row[(blk << 1) | 1];
    float dot = dot2_f32_bf16(xlo[0], fw_b[0], 0.0f);
    dot = dot2_f32_bf16(xlo[1], fw_b[1], dot);
    dot = dot2_f32_bf16(xlo[2], fw_b[2], dot);
    dot = dot2_f32_bf16(xlo[3], fw_b[3], dot);
    dot = dot2_f32_bf16(xhi[0], fw_b[4], dot);
    dot = dot2_f32_bf16(xhi[1], fw_b[5], dot);
    dot = dot2_f32_bf16(xhi[2], fw_b[6], dot);
    dot = dot2_f32_bf16(xhi[3], fw_b[7], dot);
    acc = fmaf(dot, b_sc, acc);
}

__device__ __forceinline__ void w2_dedup_accum(
    u32 B,
    u32 b,
    float val,
    float& t0, float& t1, float& t2, float& t3,
    float& t4, float& t5, float& t6, float& t7
) {
    if (B <= 4u) {
        if (b == 0u) t0 += val;
        else if (b == 1u) t1 += val;
        else if (b == 2u) t2 += val;
        else t3 += val;
    } else {
        if (b == 0u) t0 += val;
        else if (b == 1u) t1 += val;
        else if (b == 2u) t2 += val;
        else if (b == 3u) t3 += val;
        else if (b == 4u) t4 += val;
        else if (b == 5u) t5 += val;
        else if (b == 6u) t6 += val;
        else t7 += val;
    }
}

// Batched Deduplicated MoE W13 + Softcapped SwiGLU for B <= 8 (reads each unique expert's W13 ONCE!).
// Zero-scratch pure-VGPR scalar accumulators (n_act=1..4 single-pass), hoisted o_scale, RDNA3 v_dot2 + 2 KiB LUTs.
// Grid: ((I + 7) / 8, B * K_top, 1), Block: (256, 1, 1). Dynamic smem: B * D * 2 bytes.

__device__ __forceinline__ void sb_tm6_emit(
    float ga,
    float ua,
    float post_scale,
    int lane,
    int row_out,
    int i,
    int I,
    u16* __restrict__ act_bf16,
    u16* __restrict__ gate_up_bf16,
    float gate_cap,
    float up_cap
) {
    float gv = warp_reduce_sum(ga) * post_scale;
    float uv = warp_reduce_sum(ua) * post_scale;
    if (lane == 0) {
        if (gate_up_bf16 != nullptr) {
            const u16 g_h = f32_to_bf16(gv);
            const u16 u_h = f32_to_bf16(uv);
            const long long gu_base = (long long)row_out * (2LL * I);
            gate_up_bf16[gu_base + i]     = g_h;
            gate_up_bf16[gu_base + I + i] = u_h;
        }
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
        const float sig  = fast_sigmoid_f32_b(gv);
        act_bf16[(long long)row_out * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

__device__ __forceinline__ void sb_tm8_emit(
    float acc,
    int lane,
    int tok,
    float w_eff,
    int d,
    int D,
    float* __restrict__ out_f32
) {
    const float v = warp_reduce_sum(acc) * w_eff;
    if (lane == 0) {
        atomicAdd(&out_f32[(long long)tok * D + d], v);
    }
}

// Coalesced 1-warp/row Direct Quantized MoE W13 + Softcapped SwiGLU for Short Cached Prefills (T < 48).
// 100%-coalesced 256B weight loads + RDNA3 v_dot2_f32_bf16 + 2 KiB LUTs + zero-scratch scalar TM=6!
// Grid: ((I + 7) / 8, E, 1), Block: (256, 1, 1). Dynamic smem: (D <= 2560 ? 6 : 4) * D * 2 bytes.
extern "C" __global__ __launch_bounds__(256) void moe_small_batch_w13_swiglu_tm6(
    const u16* __restrict__ x_bf16,             // [T, D]
    const unsigned char* __restrict__ w13_data, // [E, 2*I, D]
    const unsigned char* __restrict__ w13_scales,
    const float* __restrict__ w13_amax,
    const int* __restrict__ offsets,            // [E + 1]
    const int* __restrict__ sorted_toks,        // [T * K_top]
    u16* __restrict__ act_bf16,                 // [T * K_top, I]
    u16* __restrict__ gate_up_bf16,             // optional [T * K_top, 2 * I] (nullable)
    int D,
    int I,
    int expert_format,
    float outer_scale_denominator,
    float gate_cap,
    float up_cap
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    extern __shared__ __align__(16) u32 smem_raw[];
    u16* s_x = reinterpret_cast<u16*>(smem_raw);
    u32x4* sx4 = reinterpret_cast<u32x4*>(s_x);
    __shared__ u32 s_lut0[256];
    __shared__ u32 s_lut1[256];
    if (expert_format == 1) {
        s_lut0[threadIdx.x] = e2m1_pair_to_bf16x2(threadIdx.x);
        s_lut1[threadIdx.x] = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
    } else if (expert_format == 2) {
        const u32 fbits = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        s_lut0[threadIdx.x] = fbits >> 16;
        s_lut1[threadIdx.x] = fbits & 0xFFFF0000u;
    }

    const float* s_e4m3_f = reinterpret_cast<const float*>(s_lut1);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int i = (int)blockIdx.x * 8 + wid;
    const int stride_x4 = D >> 3;
    const int tm_max = (D <= 2560) ? 6 : 4;
    const int n_blocks = D >> 4;

    const long long gate_row = (long long)e * (2LL * I) + i;
    const long long up_row   = gate_row + I;
    const float post_scale = (expert_format == 1 && w13_amax != nullptr)
        ? (w13_amax[e] / outer_scale_denominator)
        : 1.0f;

    for (int t0 = off0; t0 < off1; t0 += tm_max) {
        const int rem = off1 - t0;
        const int m_tile = (rem < tm_max) ? rem : tm_max;

        for (int b = 0; b < m_tile; ++b) {
            const int tok = sorted_toks[t0 + b];
            const u32x4* src4 = reinterpret_cast<const u32x4*>(x_bf16 + (long long)tok * D);
            u32x4* dst4 = sx4 + b * stride_x4;
            for (int k4 = (int)threadIdx.x; k4 < stride_x4; k4 += 256) {
                dst4[k4] = src4[k4];
            }
        }
        __syncthreads();

        if (i < I) {
            float ga0 = 0.0f, ua0 = 0.0f;
            float ga1 = 0.0f, ua1 = 0.0f;
            float ga2 = 0.0f, ua2 = 0.0f;
            float ga3 = 0.0f, ua3 = 0.0f;
            float ga4 = 0.0f, ua4 = 0.0f;
            float ga5 = 0.0f, ua5 = 0.0f;

            const u32x4* sx0 = sx4;
            const u32x4* sx1 = sx0 + stride_x4;
            const u32x4* sx2 = sx1 + stride_x4;
            const u32x4* sx3 = sx2 + stride_x4;
            const u32x4* sx4p = sx3 + stride_x4;
            const u32x4* sx5p = sx4p + stride_x4;

            if (expert_format == 1) {
                const long long half_d = (long long)(D >> 1);
                const long long blk_d  = (long long)(D >> 4);
                const u32x2* wg_pk = reinterpret_cast<const u32x2*>(w13_data + gate_row * half_d);
                const u32x2* wu_pk = reinterpret_cast<const u32x2*>(w13_data + up_row * half_d);
                const unsigned char* sg = w13_scales + gate_row * blk_d;
                const unsigned char* su = w13_scales + up_row * blk_d;

                if (m_tile == 1) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pg = wg_pk[blk];
                        const u32x2 pu = wu_pk[blk];
                        const float sc_g = s_e4m3_f[sg[blk]];
                        const float sc_u = s_e4m3_f[su[blk]];
                        const u32x4 xlo = sx0[blk << 1];
                        const u32x4 xhi = sx0[(blk << 1) | 1];
                        const u32 g0 = pg[0], g1 = pg[1];
                        const u32 u0 = pu[0], u1 = pu[1];
                        float dg = dot2_f32_bf16(xlo[0], s_lut0[ g0        & 0xFFu], 0.0f);
                        float du = dot2_f32_bf16(xlo[0], s_lut0[ u0        & 0xFFu], 0.0f);
                        dg = dot2_f32_bf16(xlo[1], s_lut0[(g0 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xlo[1], s_lut0[(u0 >>  8) & 0xFFu], du);
                        dg = dot2_f32_bf16(xlo[2], s_lut0[(g0 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xlo[2], s_lut0[(u0 >> 16) & 0xFFu], du);
                        dg = dot2_f32_bf16(xlo[3], s_lut0[ g0 >> 24         ], dg); du = dot2_f32_bf16(xlo[3], s_lut0[ u0 >> 24         ], du);
                        dg = dot2_f32_bf16(xhi[0], s_lut0[ g1        & 0xFFu], dg); du = dot2_f32_bf16(xhi[0], s_lut0[ u1        & 0xFFu], du);
                        dg = dot2_f32_bf16(xhi[1], s_lut0[(g1 >>  8) & 0xFFu], dg); du = dot2_f32_bf16(xhi[1], s_lut0[(u1 >>  8) & 0xFFu], du);
                        dg = dot2_f32_bf16(xhi[2], s_lut0[(g1 >> 16) & 0xFFu], dg); du = dot2_f32_bf16(xhi[2], s_lut0[(u1 >> 16) & 0xFFu], du);
                        dg = dot2_f32_bf16(xhi[3], s_lut0[ g1 >> 24         ], dg); du = dot2_f32_bf16(xhi[3], s_lut0[ u1 >> 24         ], du);
                        ga0 = fmaf(dg, sc_g, ga0);
                        ua0 = fmaf(du, sc_u, ua0);
                    }
                } else if (m_tile == 2) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pg = wg_pk[blk];
                        const u32x2 pu = wu_pk[blk];
                        const float sc_g = s_e4m3_f[sg[blk]];
                        const float sc_u = s_e4m3_f[su[blk]];
                        const u32 g0 = pg[0], g1 = pg[1];
                        const u32 u0 = pu[0], u1 = pu[1];
                        const u32 wg_b[8] = {
                            s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                            s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                            s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                            s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                        };
                        const u32 wu_b[8] = {
                            s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                            s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                            s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                            s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                        };
                        w13_dot_nvfp4_row(sx0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                        w13_dot_nvfp4_row(sx1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    }
                } else if (m_tile == 3) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pg = wg_pk[blk];
                        const u32x2 pu = wu_pk[blk];
                        const float sc_g = s_e4m3_f[sg[blk]];
                        const float sc_u = s_e4m3_f[su[blk]];
                        const u32 g0 = pg[0], g1 = pg[1];
                        const u32 u0 = pu[0], u1 = pu[1];
                        const u32 wg_b[8] = {
                            s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                            s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                            s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                            s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                        };
                        const u32 wu_b[8] = {
                            s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                            s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                            s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                            s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                        };
                        w13_dot_nvfp4_row(sx0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                        w13_dot_nvfp4_row(sx1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                        w13_dot_nvfp4_row(sx2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                    }
                } else if (m_tile == 4) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pg = wg_pk[blk];
                        const u32x2 pu = wu_pk[blk];
                        const float sc_g = s_e4m3_f[sg[blk]];
                        const float sc_u = s_e4m3_f[su[blk]];
                        const u32 g0 = pg[0], g1 = pg[1];
                        const u32 u0 = pu[0], u1 = pu[1];
                        const u32 wg_b[8] = {
                            s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                            s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                            s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                            s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                        };
                        const u32 wu_b[8] = {
                            s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                            s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                            s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                            s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                        };
                        w13_dot_nvfp4_row(sx0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                        w13_dot_nvfp4_row(sx1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                        w13_dot_nvfp4_row(sx2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                        w13_dot_nvfp4_row(sx3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                    }
                } else {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pg = wg_pk[blk];
                        const u32x2 pu = wu_pk[blk];
                        const float sc_g = s_e4m3_f[sg[blk]];
                        const float sc_u = s_e4m3_f[su[blk]];
                        const u32 g0 = pg[0], g1 = pg[1];
                        const u32 u0 = pu[0], u1 = pu[1];
                        const u32 wg_b[8] = {
                            s_lut0[ g0        & 0xFFu], s_lut0[(g0 >>  8) & 0xFFu],
                            s_lut0[(g0 >> 16) & 0xFFu], s_lut0[ g0 >> 24         ],
                            s_lut0[ g1        & 0xFFu], s_lut0[(g1 >>  8) & 0xFFu],
                            s_lut0[(g1 >> 16) & 0xFFu], s_lut0[ g1 >> 24         ]
                        };
                        const u32 wu_b[8] = {
                            s_lut0[ u0        & 0xFFu], s_lut0[(u0 >>  8) & 0xFFu],
                            s_lut0[(u0 >> 16) & 0xFFu], s_lut0[ u0 >> 24         ],
                            s_lut0[ u1        & 0xFFu], s_lut0[(u1 >>  8) & 0xFFu],
                            s_lut0[(u1 >> 16) & 0xFFu], s_lut0[ u1 >> 24         ]
                        };
                        w13_dot_nvfp4_row(sx0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                        w13_dot_nvfp4_row(sx1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                        w13_dot_nvfp4_row(sx2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                        w13_dot_nvfp4_row(sx3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                        w13_dot_nvfp4_row(sx4p, blk, wg_b, wu_b, sc_g, sc_u, ga4, ua4);
                        if (m_tile > 5) w13_dot_nvfp4_row(sx5p, blk, wg_b, wu_b, sc_g, sc_u, ga5, ua5);
                    }
                }
            } else if (expert_format == 0) {
                const u16* w_all = reinterpret_cast<const u16*>(w13_data);
                const u32x4* wg4 = reinterpret_cast<const u32x4*>(w_all + gate_row * D);
                const u32x4* wu4 = reinterpret_cast<const u32x4*>(w_all + up_row * D);
                for (int k = lane; k < stride_x4; k += 32) {
                    const u32x4 wgv = wg4[k];
                    const u32x4 wuv = wu4[k];
                    {
                        const u32x4 xv = sx0[k];
                        ga0 = dot2_f32_bf16(xv[0], wgv[0], ga0); ua0 = dot2_f32_bf16(xv[0], wuv[0], ua0);
                        ga0 = dot2_f32_bf16(xv[1], wgv[1], ga0); ua0 = dot2_f32_bf16(xv[1], wuv[1], ua0);
                        ga0 = dot2_f32_bf16(xv[2], wgv[2], ga0); ua0 = dot2_f32_bf16(xv[2], wuv[2], ua0);
                        ga0 = dot2_f32_bf16(xv[3], wgv[3], ga0); ua0 = dot2_f32_bf16(xv[3], wuv[3], ua0);
                    }
                    if (m_tile > 1) {
                        const u32x4 xv = sx1[k];
                        ga1 = dot2_f32_bf16(xv[0], wgv[0], ga1); ua1 = dot2_f32_bf16(xv[0], wuv[0], ua1);
                        ga1 = dot2_f32_bf16(xv[1], wgv[1], ga1); ua1 = dot2_f32_bf16(xv[1], wuv[1], ua1);
                        ga1 = dot2_f32_bf16(xv[2], wgv[2], ga1); ua1 = dot2_f32_bf16(xv[2], wuv[2], ua1);
                        ga1 = dot2_f32_bf16(xv[3], wgv[3], ga1); ua1 = dot2_f32_bf16(xv[3], wuv[3], ua1);
                    }
                    if (m_tile > 2) {
                        const u32x4 xv = sx2[k];
                        ga2 = dot2_f32_bf16(xv[0], wgv[0], ga2); ua2 = dot2_f32_bf16(xv[0], wuv[0], ua2);
                        ga2 = dot2_f32_bf16(xv[1], wgv[1], ga2); ua2 = dot2_f32_bf16(xv[1], wuv[1], ua2);
                        ga2 = dot2_f32_bf16(xv[2], wgv[2], ga2); ua2 = dot2_f32_bf16(xv[2], wuv[2], ua2);
                        ga2 = dot2_f32_bf16(xv[3], wgv[3], ga2); ua2 = dot2_f32_bf16(xv[3], wuv[3], ua2);
                    }
                    if (m_tile > 3) {
                        const u32x4 xv = sx3[k];
                        ga3 = dot2_f32_bf16(xv[0], wgv[0], ga3); ua3 = dot2_f32_bf16(xv[0], wuv[0], ua3);
                        ga3 = dot2_f32_bf16(xv[1], wgv[1], ga3); ua3 = dot2_f32_bf16(xv[1], wuv[1], ua3);
                        ga3 = dot2_f32_bf16(xv[2], wgv[2], ga3); ua3 = dot2_f32_bf16(xv[2], wuv[2], ua3);
                        ga3 = dot2_f32_bf16(xv[3], wgv[3], ga3); ua3 = dot2_f32_bf16(xv[3], wuv[3], ua3);
                    }
                    if (m_tile > 4) {
                        const u32x4 xv = sx4p[k];
                        ga4 = dot2_f32_bf16(xv[0], wgv[0], ga4); ua4 = dot2_f32_bf16(xv[0], wuv[0], ua4);
                        ga4 = dot2_f32_bf16(xv[1], wgv[1], ga4); ua4 = dot2_f32_bf16(xv[1], wuv[1], ua4);
                        ga4 = dot2_f32_bf16(xv[2], wgv[2], ga4); ua4 = dot2_f32_bf16(xv[2], wuv[2], ua4);
                        ga4 = dot2_f32_bf16(xv[3], wgv[3], ga4); ua4 = dot2_f32_bf16(xv[3], wuv[3], ua4);
                    }
                    if (m_tile > 5) {
                        const u32x4 xv = sx5p[k];
                        ga5 = dot2_f32_bf16(xv[0], wgv[0], ga5); ua5 = dot2_f32_bf16(xv[0], wuv[0], ua5);
                        ga5 = dot2_f32_bf16(xv[1], wgv[1], ga5); ua5 = dot2_f32_bf16(xv[1], wuv[1], ua5);
                        ga5 = dot2_f32_bf16(xv[2], wgv[2], ga5); ua5 = dot2_f32_bf16(xv[2], wuv[2], ua5);
                        ga5 = dot2_f32_bf16(xv[3], wgv[3], ga5); ua5 = dot2_f32_bf16(xv[3], wuv[3], ua5);
                    }
                }
            } else {
                const int scale_cols = (D + 31) >> 5;
                const u32x4* wg_pk = reinterpret_cast<const u32x4*>(w13_data + gate_row * D);
                const u32x4* wu_pk = reinterpret_cast<const u32x4*>(w13_data + up_row * D);
                const unsigned char* sg = w13_scales + gate_row * scale_cols;
                const unsigned char* su = w13_scales + up_row * scale_cols;
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x4 pg = wg_pk[blk];
                    const u32x4 pu = wu_pk[blk];
                    const int sc_idx = blk >> 1;
                    const float sc_g = ue8m0_to_f32_b(sg[sc_idx]);
                    const float sc_u = ue8m0_to_f32_b(su[sc_idx]);
                    u32 wg_b[8], wu_b[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 gw = pg[q];
                        const u32 uw = pu[q];
                        wg_b[2 * q]     = s_lut0[ gw        & 0xFFu] | s_lut1[(gw >>  8) & 0xFFu];
                        wg_b[2 * q + 1] = s_lut0[(gw >> 16) & 0xFFu] | s_lut1[ gw >> 24         ];
                        wu_b[2 * q]     = s_lut0[ uw        & 0xFFu] | s_lut1[(uw >>  8) & 0xFFu];
                        wu_b[2 * q + 1] = s_lut0[(uw >> 16) & 0xFFu] | s_lut1[ uw >> 24         ];
                    }
                    w13_dot_nvfp4_row(sx0, blk, wg_b, wu_b, sc_g, sc_u, ga0, ua0);
                    if (m_tile > 1) w13_dot_nvfp4_row(sx1, blk, wg_b, wu_b, sc_g, sc_u, ga1, ua1);
                    if (m_tile > 2) w13_dot_nvfp4_row(sx2, blk, wg_b, wu_b, sc_g, sc_u, ga2, ua2);
                    if (m_tile > 3) w13_dot_nvfp4_row(sx3, blk, wg_b, wu_b, sc_g, sc_u, ga3, ua3);
                    if (m_tile > 4) w13_dot_nvfp4_row(sx4p, blk, wg_b, wu_b, sc_g, sc_u, ga4, ua4);
                    if (m_tile > 5) w13_dot_nvfp4_row(sx5p, blk, wg_b, wu_b, sc_g, sc_u, ga5, ua5);
                }
            }

            sb_tm6_emit(ga0, ua0, post_scale, lane, t0 + 0, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
            if (m_tile > 1) sb_tm6_emit(ga1, ua1, post_scale, lane, t0 + 1, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
            if (m_tile > 2) sb_tm6_emit(ga2, ua2, post_scale, lane, t0 + 2, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
            if (m_tile > 3) sb_tm6_emit(ga3, ua3, post_scale, lane, t0 + 3, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
            if (m_tile > 4) sb_tm6_emit(ga4, ua4, post_scale, lane, t0 + 4, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
            if (m_tile > 5) sb_tm6_emit(ga5, ua5, post_scale, lane, t0 + 5, i, I, act_bf16, gate_up_bf16, gate_cap, up_cap);
        }
        __syncthreads();
    }
}

// Coalesced 1-warp/row Direct Quantized MoE W2 + Weighted FP32 Scatter-Add for Short Cached Prefills (T < 48).
// 100%-coalesced 256B weight loads + RDNA3 v_dot2_f32_bf16 + 2 KiB LUTs + zero-scratch scalar TM=8!
// Grid: ((D + 7) / 8, E, 1), Block: (256, 1, 1). Dynamic smem: (I <= 1536 ? 8 : 4) * I * 2 bytes.
extern "C" __global__ __launch_bounds__(256) void moe_small_batch_w2_scatter_tm8(
    const u16* __restrict__ act_bf16,          // [T * K_top, I]
    const unsigned char* __restrict__ w2_data, // [E, D, I]
    const unsigned char* __restrict__ w2_scales,
    const float* __restrict__ w2_amax,
    const int* __restrict__ offsets,           // [E + 1]
    const int* __restrict__ sorted_toks,       // [T * K_top]
    const float* __restrict__ sorted_w,        // [T * K_top]
    float* __restrict__ out_f32,               // [T, D]
    int D,
    int I,
    int expert_format,
    float outer_scale_denominator
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    extern __shared__ __align__(16) u32 smem_raw[];
    u16* s_act = reinterpret_cast<u16*>(smem_raw);
    u32x4* sx4 = reinterpret_cast<u32x4*>(s_act);
    __shared__ u32 s_lut0[256];
    __shared__ u32 s_lut1[256];
    __shared__ int s_tok[8];
    __shared__ float s_w[8];
    if (expert_format == 1) {
        s_lut0[threadIdx.x] = e2m1_pair_to_bf16x2(threadIdx.x);
        s_lut1[threadIdx.x] = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
    } else if (expert_format == 2) {
        const u32 fbits = __float_as_uint(f8_e4m3fn_to_f32_b(threadIdx.x));
        s_lut0[threadIdx.x] = fbits >> 16;
        s_lut1[threadIdx.x] = fbits & 0xFFFF0000u;
    }

    const float* s_e4m3_f = reinterpret_cast<const float*>(s_lut1);
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int d = (int)blockIdx.x * 8 + wid;
    const int stride_x4 = I >> 3;
    const int tm_max = (I <= 1536) ? 8 : 4;
    const int n_blocks = I >> 4;

    const long long row_idx = (long long)e * D + d;
    const float post_scale = (expert_format == 1 && w2_amax != nullptr)
        ? (w2_amax[e] / outer_scale_denominator)
        : 1.0f;

    for (int t0 = off0; t0 < off1; t0 += tm_max) {
        const int rem = off1 - t0;
        const int m_tile = (rem < tm_max) ? rem : tm_max;

        if ((int)threadIdx.x < m_tile) {
            s_tok[threadIdx.x] = sorted_toks[t0 + threadIdx.x];
            s_w[threadIdx.x]   = sorted_w[t0 + threadIdx.x] * post_scale;
        }
        const u32x4* src4 = reinterpret_cast<const u32x4*>(act_bf16 + (long long)t0 * I);
        const int total_x4 = m_tile * stride_x4;
        for (int k4 = (int)threadIdx.x; k4 < total_x4; k4 += 256) {
            sx4[k4] = src4[k4];
        }
        __syncthreads();

        if (d < D) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            const u32x4* sx0 = sx4;
            const u32x4* sx1 = sx0 + stride_x4;
            const u32x4* sx2 = sx1 + stride_x4;
            const u32x4* sx3 = sx2 + stride_x4;
            const u32x4* sx4p = sx3 + stride_x4;
            const u32x4* sx5p = sx4p + stride_x4;
            const u32x4* sx6p = sx5p + stride_x4;
            const u32x4* sx7p = sx6p + stride_x4;

            if (expert_format == 1) {
                const u32x2* w2_pk = reinterpret_cast<const u32x2*>(w2_data) + row_idx * n_blocks;
                const unsigned char* sc_row = w2_scales + row_idx * n_blocks;

                if (m_tile == 1) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pk = w2_pk[blk];
                        const float b_sc = s_e4m3_f[sc_row[blk]];
                        const u32x4 xlo = sx0[blk << 1];
                        const u32x4 xhi = sx0[(blk << 1) | 1];
                        const u32 w0 = pk[0], w1 = pk[1];
                        float dot = dot2_f32_bf16(xlo[0], s_lut0[ w0        & 0xFFu], 0.0f);
                        dot = dot2_f32_bf16(xlo[1], s_lut0[(w0 >>  8) & 0xFFu], dot);
                        dot = dot2_f32_bf16(xlo[2], s_lut0[(w0 >> 16) & 0xFFu], dot);
                        dot = dot2_f32_bf16(xlo[3], s_lut0[ w0 >> 24         ], dot);
                        dot = dot2_f32_bf16(xhi[0], s_lut0[ w1        & 0xFFu], dot);
                        dot = dot2_f32_bf16(xhi[1], s_lut0[(w1 >>  8) & 0xFFu], dot);
                        dot = dot2_f32_bf16(xhi[2], s_lut0[(w1 >> 16) & 0xFFu], dot);
                        dot = dot2_f32_bf16(xhi[3], s_lut0[ w1 >> 24         ], dot);
                        a0 = fmaf(dot, b_sc, a0);
                    }
                } else if (m_tile == 2) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pk = w2_pk[blk];
                        const float b_sc = s_e4m3_f[sc_row[blk]];
                        const u32 w0 = pk[0], w1 = pk[1];
                        const u32 fw_b[8] = {
                            s_lut0[ w0        & 0xFFu], s_lut0[(w0 >>  8) & 0xFFu],
                            s_lut0[(w0 >> 16) & 0xFFu], s_lut0[ w0 >> 24         ],
                            s_lut0[ w1        & 0xFFu], s_lut0[(w1 >>  8) & 0xFFu],
                            s_lut0[(w1 >> 16) & 0xFFu], s_lut0[ w1 >> 24         ]
                        };
                        w2_dot_row(sx0, blk, fw_b, b_sc, a0);
                        w2_dot_row(sx1, blk, fw_b, b_sc, a1);
                    }
                } else if (m_tile == 3) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pk = w2_pk[blk];
                        const float b_sc = s_e4m3_f[sc_row[blk]];
                        const u32 w0 = pk[0], w1 = pk[1];
                        const u32 fw_b[8] = {
                            s_lut0[ w0        & 0xFFu], s_lut0[(w0 >>  8) & 0xFFu],
                            s_lut0[(w0 >> 16) & 0xFFu], s_lut0[ w0 >> 24         ],
                            s_lut0[ w1        & 0xFFu], s_lut0[(w1 >>  8) & 0xFFu],
                            s_lut0[(w1 >> 16) & 0xFFu], s_lut0[ w1 >> 24         ]
                        };
                        w2_dot_row(sx0, blk, fw_b, b_sc, a0);
                        w2_dot_row(sx1, blk, fw_b, b_sc, a1);
                        w2_dot_row(sx2, blk, fw_b, b_sc, a2);
                    }
                } else if (m_tile == 4) {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pk = w2_pk[blk];
                        const float b_sc = s_e4m3_f[sc_row[blk]];
                        const u32 w0 = pk[0], w1 = pk[1];
                        const u32 fw_b[8] = {
                            s_lut0[ w0        & 0xFFu], s_lut0[(w0 >>  8) & 0xFFu],
                            s_lut0[(w0 >> 16) & 0xFFu], s_lut0[ w0 >> 24         ],
                            s_lut0[ w1        & 0xFFu], s_lut0[(w1 >>  8) & 0xFFu],
                            s_lut0[(w1 >> 16) & 0xFFu], s_lut0[ w1 >> 24         ]
                        };
                        w2_dot_row(sx0, blk, fw_b, b_sc, a0);
                        w2_dot_row(sx1, blk, fw_b, b_sc, a1);
                        w2_dot_row(sx2, blk, fw_b, b_sc, a2);
                        w2_dot_row(sx3, blk, fw_b, b_sc, a3);
                    }
                } else {
                    for (int blk = lane; blk < n_blocks; blk += 32) {
                        const u32x2 pk = w2_pk[blk];
                        const float b_sc = s_e4m3_f[sc_row[blk]];
                        const u32 w0 = pk[0], w1 = pk[1];
                        const u32 fw_b[8] = {
                            s_lut0[ w0        & 0xFFu], s_lut0[(w0 >>  8) & 0xFFu],
                            s_lut0[(w0 >> 16) & 0xFFu], s_lut0[ w0 >> 24         ],
                            s_lut0[ w1        & 0xFFu], s_lut0[(w1 >>  8) & 0xFFu],
                            s_lut0[(w1 >> 16) & 0xFFu], s_lut0[ w1 >> 24         ]
                        };
                        w2_dot_row(sx0, blk, fw_b, b_sc, a0);
                        w2_dot_row(sx1, blk, fw_b, b_sc, a1);
                        w2_dot_row(sx2, blk, fw_b, b_sc, a2);
                        w2_dot_row(sx3, blk, fw_b, b_sc, a3);
                        w2_dot_row(sx4p, blk, fw_b, b_sc, a4);
                        if (m_tile > 5) w2_dot_row(sx5p, blk, fw_b, b_sc, a5);
                        if (m_tile > 6) w2_dot_row(sx6p, blk, fw_b, b_sc, a6);
                        if (m_tile > 7) w2_dot_row(sx7p, blk, fw_b, b_sc, a7);
                    }
                }
            } else if (expert_format == 0) {
                const u32x4* w4 = reinterpret_cast<const u32x4*>(reinterpret_cast<const u16*>(w2_data) + row_idx * I);
                for (int k = lane; k < stride_x4; k += 32) {
                    const u32x4 wv = w4[k];
                    {
                        const u32x4 xv = sx0[k];
                        a0 = dot2_f32_bf16(xv[0], wv[0], a0); a0 = dot2_f32_bf16(xv[1], wv[1], a0);
                        a0 = dot2_f32_bf16(xv[2], wv[2], a0); a0 = dot2_f32_bf16(xv[3], wv[3], a0);
                    }
                    if (m_tile > 1) { const u32x4 xv = sx1[k]; a1 = dot2_f32_bf16(xv[0], wv[0], a1); a1 = dot2_f32_bf16(xv[1], wv[1], a1); a1 = dot2_f32_bf16(xv[2], wv[2], a1); a1 = dot2_f32_bf16(xv[3], wv[3], a1); }
                    if (m_tile > 2) { const u32x4 xv = sx2[k]; a2 = dot2_f32_bf16(xv[0], wv[0], a2); a2 = dot2_f32_bf16(xv[1], wv[1], a2); a2 = dot2_f32_bf16(xv[2], wv[2], a2); a2 = dot2_f32_bf16(xv[3], wv[3], a2); }
                    if (m_tile > 3) { const u32x4 xv = sx3[k]; a3 = dot2_f32_bf16(xv[0], wv[0], a3); a3 = dot2_f32_bf16(xv[1], wv[1], a3); a3 = dot2_f32_bf16(xv[2], wv[2], a3); a3 = dot2_f32_bf16(xv[3], wv[3], a3); }
                    if (m_tile > 4) { const u32x4 xv = sx4p[k]; a4 = dot2_f32_bf16(xv[0], wv[0], a4); a4 = dot2_f32_bf16(xv[1], wv[1], a4); a4 = dot2_f32_bf16(xv[2], wv[2], a4); a4 = dot2_f32_bf16(xv[3], wv[3], a4); }
                    if (m_tile > 5) { const u32x4 xv = sx5p[k]; a5 = dot2_f32_bf16(xv[0], wv[0], a5); a5 = dot2_f32_bf16(xv[1], wv[1], a5); a5 = dot2_f32_bf16(xv[2], wv[2], a5); a5 = dot2_f32_bf16(xv[3], wv[3], a5); }
                    if (m_tile > 6) { const u32x4 xv = sx6p[k]; a6 = dot2_f32_bf16(xv[0], wv[0], a6); a6 = dot2_f32_bf16(xv[1], wv[1], a6); a6 = dot2_f32_bf16(xv[2], wv[2], a6); a6 = dot2_f32_bf16(xv[3], wv[3], a6); }
                    if (m_tile > 7) { const u32x4 xv = sx7p[k]; a7 = dot2_f32_bf16(xv[0], wv[0], a7); a7 = dot2_f32_bf16(xv[1], wv[1], a7); a7 = dot2_f32_bf16(xv[2], wv[2], a7); a7 = dot2_f32_bf16(xv[3], wv[3], a7); }
                }
            } else {
                const int scale_cols = (I + 31) >> 5;
                const u32x4* w_pk = reinterpret_cast<const u32x4*>(w2_data + row_idx * I);
                const unsigned char* sc_row = w2_scales + row_idx * scale_cols;
                for (int blk = lane; blk < n_blocks; blk += 32) {
                    const u32x4 pw = w_pk[blk];
                    const float b_sc = ue8m0_to_f32_b(sc_row[blk >> 1]);
                    u32 fw_b[8];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 wq = pw[q];
                        fw_b[2 * q]     = s_lut0[ wq        & 0xFFu] | s_lut1[(wq >>  8) & 0xFFu];
                        fw_b[2 * q + 1] = s_lut0[(wq >> 16) & 0xFFu] | s_lut1[ wq >> 24         ];
                    }
                    w2_dot_row(sx0, blk, fw_b, b_sc, a0);
                    if (m_tile > 1) w2_dot_row(sx1, blk, fw_b, b_sc, a1);
                    if (m_tile > 2) w2_dot_row(sx2, blk, fw_b, b_sc, a2);
                    if (m_tile > 3) w2_dot_row(sx3, blk, fw_b, b_sc, a3);
                    if (m_tile > 4) w2_dot_row(sx4p, blk, fw_b, b_sc, a4);
                    if (m_tile > 5) w2_dot_row(sx5p, blk, fw_b, b_sc, a5);
                    if (m_tile > 6) w2_dot_row(sx6p, blk, fw_b, b_sc, a6);
                    if (m_tile > 7) w2_dot_row(sx7p, blk, fw_b, b_sc, a7);
                }
            }

            sb_tm8_emit(a0, lane, s_tok[0], s_w[0], d, D, out_f32);
            if (m_tile > 1) sb_tm8_emit(a1, lane, s_tok[1], s_w[1], d, D, out_f32);
            if (m_tile > 2) sb_tm8_emit(a2, lane, s_tok[2], s_w[2], d, D, out_f32);
            if (m_tile > 3) sb_tm8_emit(a3, lane, s_tok[3], s_w[3], d, D, out_f32);
            if (m_tile > 4) sb_tm8_emit(a4, lane, s_tok[4], s_w[4], d, D, out_f32);
            if (m_tile > 5) sb_tm8_emit(a5, lane, s_tok[5], s_w[5], d, D, out_f32);
            if (m_tile > 6) sb_tm8_emit(a6, lane, s_tok[6], s_w[6], d, D, out_f32);
            if (m_tile > 7) sb_tm8_emit(a7, lane, s_tok[7], s_w[7], d, D, out_f32);
        }
        __syncthreads();
    }
}

// Direct Quantized MoE W13 + Softcapped SwiGLU for Small Batch (2 <= T <= 512).
// Grid: ((I + 63) / 64, E, 1), Block: (128, 1, 1) [4 Wave32 warps x 16 rows/warp = 64 rows/block].
// Coalesced 64B-sector weight staging + 2x K-step software pipelining + 256-entry BF16x2/E4M3 LUTs!
// Static LDS: 16,000 B (<= 16 KiB -> 8 blocks/WGP = 32 waves/WGP); processes TM=32 tokens per weight pass!
extern "C" __global__ __launch_bounds__(128) void moe_small_batch_w13_swiglu(
    const u16* __restrict__ x_bf16,             // [T, D]
    const unsigned char* __restrict__ w13_data, // [E, 2*I, D]
    const unsigned char* __restrict__ w13_scales,
    const float* __restrict__ w13_amax,
    const int* __restrict__ offsets,            // [E + 1]
    const int* __restrict__ sorted_toks,        // [T * K_top]
    u16* __restrict__ act_bf16,                 // [T * K_top, I]
    u16* __restrict__ gate_up_bf16,             // optional [T * K_top, 2 * I] (nullable)
    int D,
    int I,
    int expert_format,
    float outer_scale_denominator,
    float gate_cap,
    float up_cap
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    __shared__ __align__(16) u16 s_x[32][136];
    __shared__ __align__(16) u32x2 s_w_pk[64][9];
    __shared__ __align__(8)  u32 s_sc[64][2];
    __shared__ u32 s_lut0[256];
    __shared__ float s_lut1[256];
    __shared__ int s_tok[32];

    const int tid = (int)threadIdx.x;
    if (expert_format == 1) {
        s_lut0[tid]       = e2m1_pair_to_bf16x2((u32)tid);
        s_lut0[tid + 128] = e2m1_pair_to_bf16x2((u32)(tid + 128));
        s_lut1[tid]       = f8_e4m3fn_to_f32_b((u32)tid);
        s_lut1[tid + 128] = f8_e4m3fn_to_f32_b((u32)(tid + 128));
    } else if (expert_format == 2) {
        s_lut0[tid]       = __float_as_uint(f8_e4m3fn_to_f32_b((u32)tid)) >> 16;
        s_lut0[tid + 128] = __float_as_uint(f8_e4m3fn_to_f32_b((u32)(tid + 128))) >> 16;
        s_lut1[tid]       = ue8m0_to_f32_b((unsigned char)tid);
        s_lut1[tid + 128] = ue8m0_to_f32_b((unsigned char)(tid + 128));
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int idx16 = lane & 15;
    const int half = lane >> 4;
    const int w_local_row = wid * 16 + idx16;

    const int row_base = (int)blockIdx.x * 64;
    const int i_row = row_base + w_local_row;
    const bool i_valid = (i_row < I);
    const int i_safe = i_valid ? i_row : (I - 1);

    const long long gate_row = (long long)e * (2LL * I) + i_safe;
    const long long up_row   = gate_row + I;
    const float post_scale = (expert_format == 1 && w13_amax != nullptr)
        ? (w13_amax[e] / outer_scale_denominator)
        : 1.0f;

    const long long half_d = (long long)(D >> 1);
    const long long blk_d  = (long long)(D >> 4);
    const int sc_cols = (D + 31) >> 5;

    const bool fast_nv4 = (expert_format == 1) && ((D & 127) == 0) &&
        ((((u64)x_bf16) & 15ULL) == 0ULL) &&
        ((((u64)w13_data) & 15ULL) == 0ULL) &&
        ((((u64)w13_scales) & 7ULL) == 0ULL);
    const bool fast_fp8 = (expert_format == 2) && ((D & 63) == 0) &&
        ((((u64)x_bf16) & 15ULL) == 0ULL) &&
        ((((u64)w13_data) & 15ULL) == 0ULL);

    const int w_r0 = tid >> 2;          // 0..31
    const int w_r1 = w_r0 + 32;         // 32..63
    const int w_c4 = tid & 3;           // 0..3 (4 lanes x 16B = 64B coalesced sector!)
    const int i_r0_safe = (row_base + w_r0 < I) ? (row_base + w_r0) : (I - 1);
    const int i_r1_safe = (row_base + w_r1 < I) ? (row_base + w_r1) : (I - 1);
    const long long gr0 = (long long)e * (2LL * I) + i_r0_safe;
    const long long gr1 = (long long)e * (2LL * I) + i_r1_safe;
    const int i_sc_safe = (row_base + (tid & 63) < I) ? (row_base + (tid & 63)) : (I - 1);
    const long long gr_sc = (long long)e * (2LL * I) + i_sc_safe;

    const int x_r  = tid >> 4;          // 0..7
    const int x_c8 = (tid & 15) * 8;    // 0, 8, ..., 120 (16 lanes x 16B = 256B coalesced!)
    const int ld_row = tid >> 3;        // 0..15 (for 64-wide fallback)
    const int ld_col8 = (tid & 7) * 8;  // 0, 8, ..., 56

    const sb_f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const u32x4 z4 = {0u, 0u, 0u, 0u};

    for (int t0 = off0; t0 < off1; t0 += 32) {
        const int rem = off1 - t0;
        const int m_tile = (rem < 32) ? rem : 32;
        if (tid < m_tile) {
            s_tok[tid] = sorted_toks[t0 + tid];
        }
        __syncthreads();

        sb_f32x8 g_acc0 = z8;
        sb_f32x8 u_acc0 = z8;
        sb_f32x8 g_acc1 = z8;
        sb_f32x8 u_acc1 = z8;
        const bool hi_active = (m_tile > 16);

        if (fast_nv4) {
            const unsigned char* wg_ld0 = w13_data + gr0 * half_d + (long long)(w_c4 * 16);
            const unsigned char* wg_ld1 = w13_data + gr1 * half_d + (long long)(w_c4 * 16);
            const unsigned char* wu_ld0 = w13_data + (gr0 + I) * half_d + (long long)(w_c4 * 16);
            const unsigned char* wu_ld1 = w13_data + (gr1 + I) * half_d + (long long)(w_c4 * 16);
            const unsigned char* sg_ld  = w13_scales + gr_sc * blk_d;
            const unsigned char* su_ld  = w13_scales + (gr_sc + I) * blk_d;

            u32x4 vg0 = *reinterpret_cast<const u32x4*>(wg_ld0);
            u32x4 vg1 = *reinterpret_cast<const u32x4*>(wg_ld1);
            u32x2 sg_pk = {0u, 0u};
            if (tid < 64) sg_pk = *reinterpret_cast<const u32x2*>(sg_ld);

            for (int k0 = 0; k0 < D; k0 += 128) {
                const int byte_off = k0 >> 1;
                const int blk0 = k0 >> 4;

                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vg0[0], vg0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vg0[2], vg0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vg1[0], vg1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vg1[2], vg1[3]);
                if (tid < 64) {
                    s_sc[tid][0] = sg_pk[0];
                    s_sc[tid][1] = sg_pk[1];
                }

                {
                    const int r0 = x_r;
                    *reinterpret_cast<u32x4*>(&s_x[r0][x_c8]) = (r0 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r0] * D + k0 + x_c8)
                        : z4;
                    const int r1 = x_r + 8;
                    *reinterpret_cast<u32x4*>(&s_x[r1][x_c8]) = (r1 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r1] * D + k0 + x_c8)
                        : z4;
                    if (hi_active) {
                        const int r2 = x_r + 16;
                        *reinterpret_cast<u32x4*>(&s_x[r2][x_c8]) = (r2 < m_tile)
                            ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r2] * D + k0 + x_c8)
                            : z4;
                        const int r3 = x_r + 24;
                        *reinterpret_cast<u32x4*>(&s_x[r3][x_c8]) = (r3 < m_tile)
                            ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r3] * D + k0 + x_c8)
                            : z4;
                    }
                }

                u32x4 vu0 = *reinterpret_cast<const u32x4*>(wu_ld0 + byte_off);
                u32x4 vu1 = *reinterpret_cast<const u32x4*>(wu_ld1 + byte_off);
                u32x2 su_pk = {0u, 0u};
                if (tid < 64) su_pk = *reinterpret_cast<const u32x2*>(su_ld + blk0);
                __syncthreads();

                const u32 sc_g0 = s_sc[w_local_row][0];
                const u32 sc_g1 = s_sc[w_local_row][1];
                if (!hi_active) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wg = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_g0 : sc_g1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc_g = s_lut1[sc_b];
                        const sb_f32x8 dg0 = sb_wmma_bf16(x0, wg, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) g_acc0[k] = fmaf(dg0[k], sc_g, g_acc0[k]);
                    }
                } else {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                        const sb_bf16x16 wg = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_g0 : sc_g1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc_g = s_lut1[sc_b];
                        const sb_f32x8 dg0 = sb_wmma_bf16(x0, wg, z8);
                        const sb_f32x8 dg1 = sb_wmma_bf16(x1, wg, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            g_acc0[k] = fmaf(dg0[k], sc_g, g_acc0[k]);
                            g_acc1[k] = fmaf(dg1[k], sc_g, g_acc1[k]);
                        }
                    }
                }
                __syncthreads();

                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vu0[0], vu0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vu0[2], vu0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vu1[0], vu1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vu1[2], vu1[3]);
                if (tid < 64) {
                    s_sc[tid][0] = su_pk[0];
                    s_sc[tid][1] = su_pk[1];
                }

                if (k0 + 128 < D) {
                    const int next_byte_off = (k0 + 128) >> 1;
                    const int next_blk0 = (k0 + 128) >> 4;
                    vg0 = *reinterpret_cast<const u32x4*>(wg_ld0 + next_byte_off);
                    vg1 = *reinterpret_cast<const u32x4*>(wg_ld1 + next_byte_off);
                    if (tid < 64) sg_pk = *reinterpret_cast<const u32x2*>(sg_ld + next_blk0);
                }
                __syncthreads();

                const u32 sc_u0 = s_sc[w_local_row][0];
                const u32 sc_u1 = s_sc[w_local_row][1];
                if (!hi_active) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wu = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_u0 : sc_u1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc_u = s_lut1[sc_b];
                        const sb_f32x8 du0 = sb_wmma_bf16(x0, wu, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) u_acc0[k] = fmaf(du0[k], sc_u, u_acc0[k]);
                    }
                } else {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                        const sb_bf16x16 wu = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_u0 : sc_u1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc_u = s_lut1[sc_b];
                        const sb_f32x8 du0 = sb_wmma_bf16(x0, wu, z8);
                        const sb_f32x8 du1 = sb_wmma_bf16(x1, wu, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            u_acc0[k] = fmaf(du0[k], sc_u, u_acc0[k]);
                            u_acc1[k] = fmaf(du1[k], sc_u, u_acc1[k]);
                        }
                    }
                }
                __syncthreads();
            }
        } else if (fast_fp8) {
            const unsigned char* wg_ld0 = w13_data + gr0 * D + (long long)(w_c4 * 16);
            const unsigned char* wg_ld1 = w13_data + gr1 * D + (long long)(w_c4 * 16);
            const unsigned char* wu_ld0 = w13_data + (gr0 + I) * D + (long long)(w_c4 * 16);
            const unsigned char* wu_ld1 = w13_data + (gr1 + I) * D + (long long)(w_c4 * 16);
            const unsigned char* sg_ld  = w13_scales + gr_sc * sc_cols;
            const unsigned char* su_ld  = w13_scales + (gr_sc + I) * sc_cols;

            u32x4 vg0 = *reinterpret_cast<const u32x4*>(wg_ld0);
            u32x4 vg1 = *reinterpret_cast<const u32x4*>(wg_ld1);
            u32 sg0 = 0u, sg1 = 0u;
            if (tid < 64) { sg0 = (u32)sg_ld[0]; sg1 = (u32)sg_ld[1]; }

            for (int k0 = 0; k0 < D; k0 += 64) {
                const int sc0 = k0 >> 5;
                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vg0[0], vg0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vg0[2], vg0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vg1[0], vg1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vg1[2], vg1[3]);
                if (tid < 64) { s_sc[tid][0] = sg0; s_sc[tid][1] = sg1; }

                *reinterpret_cast<u32x4*>(&s_x[ld_row][ld_col8]) = (ld_row < m_tile)
                    ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[ld_row] * D + k0 + ld_col8)
                    : z4;
                if (hi_active) {
                    const int r1 = ld_row + 16;
                    *reinterpret_cast<u32x4*>(&s_x[r1][ld_col8]) = (r1 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r1] * D + k0 + ld_col8)
                        : z4;
                }

                u32x4 vu0 = *reinterpret_cast<const u32x4*>(wu_ld0 + k0);
                u32x4 vu1 = *reinterpret_cast<const u32x4*>(wu_ld1 + k0);
                u32 su0 = 0u, su1 = 0u;
                if (tid < 64) { su0 = (u32)su_ld[sc0]; su1 = (u32)su_ld[sc0 + 1]; }
                __syncthreads();

                #pragma unroll
                for (int blk32 = 0; blk32 < 2; ++blk32) {
                    const float sc_g = s_lut1[s_sc[w_local_row][blk32]];
                    const int ks0 = blk32 * 2;
                    const sb_bf16x16 x0a = sb_load_bf16x16_v4(&s_x[idx16][ks0 * 16]);
                    const sb_bf16x16 x0b = sb_load_bf16x16_v4(&s_x[idx16][(ks0 + 1) * 16]);
                    const sb_bf16x16 wga = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2], s_w_pk[w_local_row][ks0 * 2 + 1], s_lut0);
                    const sb_bf16x16 wgb = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2 + 2], s_w_pk[w_local_row][ks0 * 2 + 3], s_lut0);
                    sb_f32x8 dg0 = sb_wmma_bf16(x0a, wga, z8);
                    dg0 = sb_wmma_bf16(x0b, wgb, dg0);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) g_acc0[k] = fmaf(dg0[k], sc_g, g_acc0[k]);
                    if (hi_active) {
                        const sb_bf16x16 x1a = sb_load_bf16x16_v4(&s_x[16 + idx16][ks0 * 16]);
                        const sb_bf16x16 x1b = sb_load_bf16x16_v4(&s_x[16 + idx16][(ks0 + 1) * 16]);
                        sb_f32x8 dg1 = sb_wmma_bf16(x1a, wga, z8);
                        dg1 = sb_wmma_bf16(x1b, wgb, dg1);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) g_acc1[k] = fmaf(dg1[k], sc_g, g_acc1[k]);
                    }
                }
                __syncthreads();

                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vu0[0], vu0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vu0[2], vu0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vu1[0], vu1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vu1[2], vu1[3]);
                if (tid < 64) { s_sc[tid][0] = su0; s_sc[tid][1] = su1; }

                if (k0 + 64 < D) {
                    const int next_sc0 = (k0 + 64) >> 5;
                    vg0 = *reinterpret_cast<const u32x4*>(wg_ld0 + k0 + 64);
                    vg1 = *reinterpret_cast<const u32x4*>(wg_ld1 + k0 + 64);
                    if (tid < 64) { sg0 = (u32)sg_ld[next_sc0]; sg1 = (u32)sg_ld[next_sc0 + 1]; }
                }
                __syncthreads();

                #pragma unroll
                for (int blk32 = 0; blk32 < 2; ++blk32) {
                    const float sc_u = s_lut1[s_sc[w_local_row][blk32]];
                    const int ks0 = blk32 * 2;
                    const sb_bf16x16 x0a = sb_load_bf16x16_v4(&s_x[idx16][ks0 * 16]);
                    const sb_bf16x16 x0b = sb_load_bf16x16_v4(&s_x[idx16][(ks0 + 1) * 16]);
                    const sb_bf16x16 wua = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2], s_w_pk[w_local_row][ks0 * 2 + 1], s_lut0);
                    const sb_bf16x16 wub = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2 + 2], s_w_pk[w_local_row][ks0 * 2 + 3], s_lut0);
                    sb_f32x8 du0 = sb_wmma_bf16(x0a, wua, z8);
                    du0 = sb_wmma_bf16(x0b, wub, du0);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) u_acc0[k] = fmaf(du0[k], sc_u, u_acc0[k]);
                    if (hi_active) {
                        const sb_bf16x16 x1a = sb_load_bf16x16_v4(&s_x[16 + idx16][ks0 * 16]);
                        const sb_bf16x16 x1b = sb_load_bf16x16_v4(&s_x[16 + idx16][(ks0 + 1) * 16]);
                        sb_f32x8 du1 = sb_wmma_bf16(x1a, wua, z8);
                        du1 = sb_wmma_bf16(x1b, wub, du1);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) u_acc1[k] = fmaf(du1[k], sc_u, u_acc1[k]);
                    }
                }
                __syncthreads();
            }
        } else {
            const u16* wg_bf16 = reinterpret_cast<const u16*>(w13_data) + gate_row * D;
            const u16* wu_bf16 = reinterpret_cast<const u16*>(w13_data) + up_row * D;
            const u32x2* wg_nv4 = reinterpret_cast<const u32x2*>(w13_data + gate_row * half_d);
            const u32x2* wu_nv4 = reinterpret_cast<const u32x2*>(w13_data + up_row * half_d);
            const unsigned char* sg_nv4 = w13_scales + gate_row * blk_d;
            const unsigned char* su_nv4 = w13_scales + up_row * blk_d;
            const u32x4* wg_fp8 = reinterpret_cast<const u32x4*>(w13_data + gate_row * D);
            const u32x4* wu_fp8 = reinterpret_cast<const u32x4*>(w13_data + up_row * D);
            const unsigned char* sg_fp8 = w13_scales + gate_row * sc_cols;
            const unsigned char* su_fp8 = w13_scales + up_row * sc_cols;

            for (int k0 = 0; k0 < D; k0 += 64) {
                const int k_lim = (k0 + 64 <= D) ? 64 : (D - k0);
                const int n_k16 = k_lim >> 4;

                if (ld_row < m_tile && ld_col8 < k_lim) {
                    *reinterpret_cast<u32x4*>(&s_x[ld_row][ld_col8]) =
                        *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[ld_row] * D + k0 + ld_col8);
                } else {
                    *reinterpret_cast<u32x4*>(&s_x[ld_row][ld_col8]) = z4;
                }
                if (hi_active) {
                    const int r1 = ld_row + 16;
                    if (r1 < m_tile && ld_col8 < k_lim) {
                        *reinterpret_cast<u32x4*>(&s_x[r1][ld_col8]) =
                            *reinterpret_cast<const u32x4*>(x_bf16 + (long long)s_tok[r1] * D + k0 + ld_col8);
                    } else {
                        *reinterpret_cast<u32x4*>(&s_x[r1][ld_col8]) = z4;
                    }
                }
                __syncthreads();

                const int blk0 = k0 >> 4;
                if (expert_format == 1) {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const int blk = blk0 + ks;
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wg = sb_unpack_nvfp4_bf16x16_lut256(wg_nv4[blk], s_lut0);
                        const sb_bf16x16 wu = sb_unpack_nvfp4_bf16x16_lut256(wu_nv4[blk], s_lut0);
                        const float sc_g = s_lut1[sg_nv4[blk]];
                        const float sc_u = s_lut1[su_nv4[blk]];
                        const sb_f32x8 dg0 = sb_wmma_bf16(x0, wg, z8);
                        const sb_f32x8 du0 = sb_wmma_bf16(x0, wu, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            g_acc0[k] = fmaf(dg0[k], sc_g, g_acc0[k]);
                            u_acc0[k] = fmaf(du0[k], sc_u, u_acc0[k]);
                        }
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            const sb_f32x8 dg1 = sb_wmma_bf16(x1, wg, z8);
                            const sb_f32x8 du1 = sb_wmma_bf16(x1, wu, z8);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                g_acc1[k] = fmaf(dg1[k], sc_g, g_acc1[k]);
                                u_acc1[k] = fmaf(du1[k], sc_u, u_acc1[k]);
                            }
                        }
                    }
                } else if (expert_format == 0) {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wg = sb_load_bf16x16_v4(wg_bf16 + k0 + ks * 16);
                        const sb_bf16x16 wu = sb_load_bf16x16_v4(wu_bf16 + k0 + ks * 16);
                        g_acc0 = sb_wmma_bf16(x0, wg, g_acc0);
                        u_acc0 = sb_wmma_bf16(x0, wu, u_acc0);
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            g_acc1 = sb_wmma_bf16(x1, wg, g_acc1);
                            u_acc1 = sb_wmma_bf16(x1, wu, u_acc1);
                        }
                    }
                } else {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const int blk = blk0 + ks;
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const u32x4 pg = wg_fp8[blk];
                        const u32x4 pu = wu_fp8[blk];
                        const sb_bf16x16 wg = sb_unpack_fp8_bf16x16_lut(sb_make_u32x2(pg[0], pg[1]), sb_make_u32x2(pg[2], pg[3]), s_lut0);
                        const sb_bf16x16 wu = sb_unpack_fp8_bf16x16_lut(sb_make_u32x2(pu[0], pu[1]), sb_make_u32x2(pu[2], pu[3]), s_lut0);
                        const float sc_g = s_lut1[sg_fp8[blk >> 1]];
                        const float sc_u = s_lut1[su_fp8[blk >> 1]];
                        const sb_f32x8 dg0 = sb_wmma_bf16(x0, wg, z8);
                        const sb_f32x8 du0 = sb_wmma_bf16(x0, wu, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            g_acc0[k] = fmaf(dg0[k], sc_g, g_acc0[k]);
                            u_acc0[k] = fmaf(du0[k], sc_u, u_acc0[k]);
                        }
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            const sb_f32x8 dg1 = sb_wmma_bf16(x1, wg, z8);
                            const sb_f32x8 du1 = sb_wmma_bf16(x1, wu, z8);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                g_acc1[k] = fmaf(dg1[k], sc_g, g_acc1[k]);
                                u_acc1[k] = fmaf(du1[k], sc_u, u_acc1[k]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (i_valid) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = half + 2 * k;
                if (b < m_tile) {
                    float gv = g_acc0[k] * post_scale;
                    float uv = u_acc0[k] * post_scale;
                    if (gate_up_bf16 != nullptr) {
                        const u16 g_h = f32_to_bf16(gv);
                        const u16 u_h = f32_to_bf16(uv);
                        const long long gu_base = (long long)(t0 + b) * (2LL * I);
                        gate_up_bf16[gu_base + i_row]     = g_h;
                        gate_up_bf16[gu_base + I + i_row] = u_h;
                    }
                    const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
                    const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
                    const float sig  = fast_sigmoid_f32_b(gv);
                    act_bf16[(long long)(t0 + b) * I + i_row] = f32_to_bf16(g_sc * sig * u_sc);
                }
            }
            if (hi_active) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int b = 16 + half + 2 * k;
                    if (b < m_tile) {
                        float gv = g_acc1[k] * post_scale;
                        float uv = u_acc1[k] * post_scale;
                        if (gate_up_bf16 != nullptr) {
                            const u16 g_h = f32_to_bf16(gv);
                            const u16 u_h = f32_to_bf16(uv);
                            const long long gu_base = (long long)(t0 + b) * (2LL * I);
                            gate_up_bf16[gu_base + i_row]     = g_h;
                            gate_up_bf16[gu_base + I + i_row] = u_h;
                        }
                        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32_b(gv / gate_cap)) : gv;
                        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32_b(uv / up_cap))     : uv;
                        const float sig  = fast_sigmoid_f32_b(gv);
                        act_bf16[(long long)(t0 + b) * I + i_row] = f32_to_bf16(g_sc * sig * u_sc);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Direct Quantized MoE W2 + Weighted FP32 Scatter-Add for Small Batch (2 <= T <= 512).
// Grid: ((D + 63) / 64, E, 1), Block: (128, 1, 1) [4 Wave32 warps x 16 rows/warp = 64 rows/block].
// Coalesced 64B-sector weight staging + 2x K-step software pipelining + 256-entry BF16x2/E4M3 LUTs!
// Static LDS: 16,128 B (<= 16 KiB -> 8 blocks/WGP = 32 waves/WGP); processes TM=32 tokens per weight pass!
extern "C" __global__ __launch_bounds__(128) void moe_small_batch_w2_scatter(
    const u16* __restrict__ act_bf16,          // [T * K_top, I]
    const unsigned char* __restrict__ w2_data, // [E, D, I]
    const unsigned char* __restrict__ w2_scales,
    const float* __restrict__ w2_amax,
    const int* __restrict__ offsets,           // [E + 1]
    const int* __restrict__ sorted_toks,       // [T * K_top]
    const float* __restrict__ sorted_w,        // [T * K_top]
    float* __restrict__ out_f32,               // [T, D]
    int D,
    int I,
    int expert_format,
    float outer_scale_denominator
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    __shared__ __align__(16) u16 s_act[32][136];
    __shared__ __align__(16) u32x2 s_w_pk[64][9];
    __shared__ __align__(8)  u32 s_sc[64][2];
    __shared__ u32 s_lut0[256];
    __shared__ float s_lut1[256];
    __shared__ int s_tok[32];
    __shared__ float s_w[32];

    const int tid = (int)threadIdx.x;
    if (expert_format == 1) {
        s_lut0[tid]       = e2m1_pair_to_bf16x2((u32)tid);
        s_lut0[tid + 128] = e2m1_pair_to_bf16x2((u32)(tid + 128));
        s_lut1[tid]       = f8_e4m3fn_to_f32_b((u32)tid);
        s_lut1[tid + 128] = f8_e4m3fn_to_f32_b((u32)(tid + 128));
    } else if (expert_format == 2) {
        s_lut0[tid]       = __float_as_uint(f8_e4m3fn_to_f32_b((u32)tid)) >> 16;
        s_lut0[tid + 128] = __float_as_uint(f8_e4m3fn_to_f32_b((u32)(tid + 128))) >> 16;
        s_lut1[tid]       = ue8m0_to_f32_b((unsigned char)tid);
        s_lut1[tid + 128] = ue8m0_to_f32_b((unsigned char)(tid + 128));
    }

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int idx16 = lane & 15;
    const int half = lane >> 4;
    const int w_local_row = wid * 16 + idx16;

    const int row_base = (int)blockIdx.x * 64;
    const int d_row = row_base + w_local_row;
    const bool d_valid = (d_row < D);
    const int d_safe = d_valid ? d_row : (D - 1);
    const long long row = (long long)e * D + d_safe;
    const float post_scale = (expert_format == 1 && w2_amax != nullptr)
        ? (w2_amax[e] / outer_scale_denominator)
        : 1.0f;

    const long long half_i = (long long)(I >> 1);
    const long long blk_i  = (long long)(I >> 4);
    const int sc_cols = (I + 31) >> 5;

    const bool fast_nv4 = (expert_format == 1) && ((I & 127) == 0) &&
        ((((u64)act_bf16) & 15ULL) == 0ULL) &&
        ((((u64)w2_data) & 15ULL) == 0ULL) &&
        ((((u64)w2_scales) & 7ULL) == 0ULL);
    const bool fast_fp8 = (expert_format == 2) && ((I & 63) == 0) &&
        ((((u64)act_bf16) & 15ULL) == 0ULL) &&
        ((((u64)w2_data) & 15ULL) == 0ULL);

    const int w_r0 = tid >> 2;          // 0..31
    const int w_r1 = w_r0 + 32;         // 32..63
    const int w_c4 = tid & 3;           // 0..3
    const int d_r0_safe = (row_base + w_r0 < D) ? (row_base + w_r0) : (D - 1);
    const int d_r1_safe = (row_base + w_r1 < D) ? (row_base + w_r1) : (D - 1);
    const long long wr0 = (long long)e * D + d_r0_safe;
    const long long wr1 = (long long)e * D + d_r1_safe;
    const int d_sc_safe = (row_base + (tid & 63) < D) ? (row_base + (tid & 63)) : (D - 1);
    const long long wr_sc = (long long)e * D + d_sc_safe;

    const int x_r  = tid >> 4;          // 0..7
    const int x_c8 = (tid & 15) * 8;    // 0, 8, ..., 120
    const int ld_row = tid >> 3;        // 0..15
    const int ld_col8 = (tid & 7) * 8;  // 0, 8, ..., 56

    const sb_f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const u32x4 z4 = {0u, 0u, 0u, 0u};

    for (int t0 = off0; t0 < off1; t0 += 32) {
        const int rem = off1 - t0;
        const int m_tile = (rem < 32) ? rem : 32;
        if (tid < m_tile) {
            s_tok[tid] = sorted_toks[t0 + tid];
            s_w[tid]   = sorted_w[t0 + tid] * post_scale;
        }
        __syncthreads();

        sb_f32x8 acc0 = z8;
        sb_f32x8 acc1 = z8;
        const bool hi_active = (m_tile > 16);

        if (fast_nv4) {
            const unsigned char* w_ld0 = w2_data + wr0 * half_i + (long long)(w_c4 * 16);
            const unsigned char* w_ld1 = w2_data + wr1 * half_i + (long long)(w_c4 * 16);
            const unsigned char* sc_ld = w2_scales + wr_sc * blk_i;

            u32x4 vw0 = *reinterpret_cast<const u32x4*>(w_ld0);
            u32x4 vw1 = *reinterpret_cast<const u32x4*>(w_ld1);
            u32x2 sc_pk = {0u, 0u};
            if (tid < 64) sc_pk = *reinterpret_cast<const u32x2*>(sc_ld);

            for (int k0 = 0; k0 < I; k0 += 128) {
                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vw0[0], vw0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vw0[2], vw0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vw1[0], vw1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vw1[2], vw1[3]);
                if (tid < 64) {
                    s_sc[tid][0] = sc_pk[0];
                    s_sc[tid][1] = sc_pk[1];
                }

                {
                    const int r0 = x_r;
                    *reinterpret_cast<u32x4*>(&s_act[r0][x_c8]) = (r0 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r0) * I + k0 + x_c8)
                        : z4;
                    const int r1 = x_r + 8;
                    *reinterpret_cast<u32x4*>(&s_act[r1][x_c8]) = (r1 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r1) * I + k0 + x_c8)
                        : z4;
                    if (hi_active) {
                        const int r2 = x_r + 16;
                        *reinterpret_cast<u32x4*>(&s_act[r2][x_c8]) = (r2 < m_tile)
                            ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r2) * I + k0 + x_c8)
                            : z4;
                        const int r3 = x_r + 24;
                        *reinterpret_cast<u32x4*>(&s_act[r3][x_c8]) = (r3 < m_tile)
                            ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r3) * I + k0 + x_c8)
                            : z4;
                    }
                }

                if (k0 + 128 < I) {
                    const int next_byte_off = (k0 + 128) >> 1;
                    const int next_blk0 = (k0 + 128) >> 4;
                    vw0 = *reinterpret_cast<const u32x4*>(w_ld0 + next_byte_off);
                    vw1 = *reinterpret_cast<const u32x4*>(w_ld1 + next_byte_off);
                    if (tid < 64) sc_pk = *reinterpret_cast<const u32x2*>(sc_ld + next_blk0);
                }
                __syncthreads();

                const u32 sc_0 = s_sc[w_local_row][0];
                const u32 sc_1 = s_sc[w_local_row][1];
                if (!hi_active) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 a0 = sb_load_bf16x16_v4(&s_act[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_0 : sc_1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc = s_lut1[sc_b];
                        const sb_f32x8 d0 = sb_wmma_bf16(a0, wf, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(d0[k], sc, acc0[k]);
                    }
                } else {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const sb_bf16x16 a0 = sb_load_bf16x16_v4(&s_act[idx16][ks * 16]);
                        const sb_bf16x16 a1 = sb_load_bf16x16_v4(&s_act[16 + idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_unpack_nvfp4_bf16x16_lut256(s_w_pk[w_local_row][ks], s_lut0);
                        const u32 sc_b = ((ks < 4 ? sc_0 : sc_1) >> ((ks & 3) * 8)) & 0xFFu;
                        const float sc = s_lut1[sc_b];
                        const sb_f32x8 d0 = sb_wmma_bf16(a0, wf, z8);
                        const sb_f32x8 d1 = sb_wmma_bf16(a1, wf, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            acc0[k] = fmaf(d0[k], sc, acc0[k]);
                            acc1[k] = fmaf(d1[k], sc, acc1[k]);
                        }
                    }
                }
                __syncthreads();
            }
        } else if (fast_fp8) {
            const unsigned char* w_ld0 = w2_data + wr0 * I + (long long)(w_c4 * 16);
            const unsigned char* w_ld1 = w2_data + wr1 * I + (long long)(w_c4 * 16);
            const unsigned char* sc_ld = w2_scales + wr_sc * sc_cols;

            u32x4 vw0 = *reinterpret_cast<const u32x4*>(w_ld0);
            u32x4 vw1 = *reinterpret_cast<const u32x4*>(w_ld1);
            u32 sc0_v = 0u, sc1_v = 0u;
            if (tid < 64) { sc0_v = (u32)sc_ld[0]; sc1_v = (u32)sc_ld[1]; }

            for (int k0 = 0; k0 < I; k0 += 64) {
                s_w_pk[w_r0][w_c4 * 2]     = sb_make_u32x2(vw0[0], vw0[1]);
                s_w_pk[w_r0][w_c4 * 2 + 1] = sb_make_u32x2(vw0[2], vw0[3]);
                s_w_pk[w_r1][w_c4 * 2]     = sb_make_u32x2(vw1[0], vw1[1]);
                s_w_pk[w_r1][w_c4 * 2 + 1] = sb_make_u32x2(vw1[2], vw1[3]);
                if (tid < 64) { s_sc[tid][0] = sc0_v; s_sc[tid][1] = sc1_v; }

                *reinterpret_cast<u32x4*>(&s_act[ld_row][ld_col8]) = (ld_row < m_tile)
                    ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + ld_row) * I + k0 + ld_col8)
                    : z4;
                if (hi_active) {
                    const int r1 = ld_row + 16;
                    *reinterpret_cast<u32x4*>(&s_act[r1][ld_col8]) = (r1 < m_tile)
                        ? *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r1) * I + k0 + ld_col8)
                        : z4;
                }

                if (k0 + 64 < I) {
                    const int next_sc0 = (k0 + 64) >> 5;
                    vw0 = *reinterpret_cast<const u32x4*>(w_ld0 + k0 + 64);
                    vw1 = *reinterpret_cast<const u32x4*>(w_ld1 + k0 + 64);
                    if (tid < 64) { sc0_v = (u32)sc_ld[next_sc0]; sc1_v = (u32)sc_ld[next_sc0 + 1]; }
                }
                __syncthreads();

                #pragma unroll
                for (int blk32 = 0; blk32 < 2; ++blk32) {
                    const float sc = s_lut1[s_sc[w_local_row][blk32]];
                    const int ks0 = blk32 * 2;
                    const sb_bf16x16 a0a = sb_load_bf16x16_v4(&s_act[idx16][ks0 * 16]);
                    const sb_bf16x16 a0b = sb_load_bf16x16_v4(&s_act[idx16][(ks0 + 1) * 16]);
                    const sb_bf16x16 wfa = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2], s_w_pk[w_local_row][ks0 * 2 + 1], s_lut0);
                    const sb_bf16x16 wfb = sb_unpack_fp8_bf16x16_lut(s_w_pk[w_local_row][ks0 * 2 + 2], s_w_pk[w_local_row][ks0 * 2 + 3], s_lut0);
                    sb_f32x8 d0 = sb_wmma_bf16(a0a, wfa, z8);
                    d0 = sb_wmma_bf16(a0b, wfb, d0);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) acc0[k] = fmaf(d0[k], sc, acc0[k]);
                    if (hi_active) {
                        const sb_bf16x16 a1a = sb_load_bf16x16_v4(&s_act[16 + idx16][ks0 * 16]);
                        const sb_bf16x16 a1b = sb_load_bf16x16_v4(&s_act[16 + idx16][(ks0 + 1) * 16]);
                        sb_f32x8 d1 = sb_wmma_bf16(a1a, wfa, z8);
                        d1 = sb_wmma_bf16(a1b, wfb, d1);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc1[k] = fmaf(d1[k], sc, acc1[k]);
                    }
                }
                __syncthreads();
            }
        } else {
            const u16* w_bf16 = reinterpret_cast<const u16*>(w2_data) + row * I;
            const u32x2* w_nv4 = reinterpret_cast<const u32x2*>(w2_data + row * half_i);
            const unsigned char* sc_nv4 = w2_scales + row * blk_i;
            const u32x4* w_fp8 = reinterpret_cast<const u32x4*>(w2_data + row * I);
            const unsigned char* sc_fp8 = w2_scales + row * sc_cols;

            for (int k0 = 0; k0 < I; k0 += 64) {
                const int k_lim = (k0 + 64 <= I) ? 64 : (I - k0);
                const int n_k16 = k_lim >> 4;

                if (ld_row < m_tile && ld_col8 < k_lim) {
                    *reinterpret_cast<u32x4*>(&s_act[ld_row][ld_col8]) =
                        *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + ld_row) * I + k0 + ld_col8);
                } else {
                    *reinterpret_cast<u32x4*>(&s_act[ld_row][ld_col8]) = z4;
                }
                if (hi_active) {
                    const int r1 = ld_row + 16;
                    if (r1 < m_tile && ld_col8 < k_lim) {
                        *reinterpret_cast<u32x4*>(&s_act[r1][ld_col8]) =
                            *reinterpret_cast<const u32x4*>(act_bf16 + (long long)(t0 + r1) * I + k0 + ld_col8);
                    } else {
                        *reinterpret_cast<u32x4*>(&s_act[r1][ld_col8]) = z4;
                    }
                }
                __syncthreads();

                const int blk0 = k0 >> 4;
                if (expert_format == 1) {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const int blk = blk0 + ks;
                        const sb_bf16x16 a0 = sb_load_bf16x16_v4(&s_act[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_unpack_nvfp4_bf16x16_lut256(w_nv4[blk], s_lut0);
                        const float sc = s_lut1[sc_nv4[blk]];
                        const sb_f32x8 d0 = sb_wmma_bf16(a0, wf, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(d0[k], sc, acc0[k]);
                        if (hi_active) {
                            const sb_bf16x16 a1 = sb_load_bf16x16_v4(&s_act[16 + idx16][ks * 16]);
                            const sb_f32x8 d1 = sb_wmma_bf16(a1, wf, z8);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) acc1[k] = fmaf(d1[k], sc, acc1[k]);
                        }
                    }
                } else if (expert_format == 0) {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const sb_bf16x16 a0 = sb_load_bf16x16_v4(&s_act[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_load_bf16x16_v4(w_bf16 + k0 + ks * 16);
                        acc0 = sb_wmma_bf16(a0, wf, acc0);
                        if (hi_active) {
                            const sb_bf16x16 a1 = sb_load_bf16x16_v4(&s_act[16 + idx16][ks * 16]);
                            acc1 = sb_wmma_bf16(a1, wf, acc1);
                        }
                    }
                } else {
                    for (int ks = 0; ks < n_k16; ++ks) {
                        const int blk = blk0 + ks;
                        const sb_bf16x16 a0 = sb_load_bf16x16_v4(&s_act[idx16][ks * 16]);
                        const u32x4 pw = w_fp8[blk];
                        const sb_bf16x16 wf = sb_unpack_fp8_bf16x16_lut(sb_make_u32x2(pw[0], pw[1]), sb_make_u32x2(pw[2], pw[3]), s_lut0);
                        const float sc = s_lut1[sc_fp8[blk >> 1]];
                        const sb_f32x8 d0 = sb_wmma_bf16(a0, wf, z8);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) acc0[k] = fmaf(d0[k], sc, acc0[k]);
                        if (hi_active) {
                            const sb_bf16x16 a1 = sb_load_bf16x16_v4(&s_act[16 + idx16][ks * 16]);
                            const sb_f32x8 d1 = sb_wmma_bf16(a1, wf, z8);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) acc1[k] = fmaf(d1[k], sc, acc1[k]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (d_valid) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = half + 2 * k;
                if (b < m_tile) {
                    atomicAdd(&out_f32[(long long)s_tok[b] * D + d_row], acc0[k] * s_w[b]);
                }
            }
            if (hi_active) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int b = 16 + half + 2 * k;
                    if (b < m_tile) {
                        atomicAdd(&out_f32[(long long)s_tok[b] * D + d_row], acc1[k] * s_w[b]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Direct Quantized RDNA3 WMMA Small-Batch (2 <= T <= 512) MoE Backward Kernels
// Coalesced 64B/row loads + early 2x r0 software pipelining + 256-entry E2M1x2 & E4M3 LUTs
// + 2x packed branchless full-warp ds_write_b32 transpose + unrolled 128-bit ds_read_b128 WMMA!
// Grid: ((C + 127) / 128, E, 1), Block: (256, 1, 1) [8 Wave32 warps x 16 cols/warp].
// Static LDS: 15,872 B (<= 16 KiB -> 8 blocks/WGP = 64 waves/WGP = 100% occupancy!).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void moe_small_batch_bwd_w2_fused(
    const u16* __restrict__ d_out_bf16,        // [T, D]
    const u16* __restrict__ act_bf16,          // [M, I]
    const unsigned char* __restrict__ w2_data, // [E, D, I]
    const unsigned char* __restrict__ w2_scales,
    const float* __restrict__ w2_amax,
    const int* __restrict__ offsets,           // [E + 1]
    const int* __restrict__ sorted_toks,       // [M]
    const int* __restrict__ sorted_kpos,       // [M]
    const float* __restrict__ sorted_w,        // [M]
    u16* __restrict__ d_act_bf16,              // [M, I]
    float* __restrict__ d_topk_w,              // [T, K_top]
    int D,
    int I,
    int K_top,
    int expert_format,
    float outer_scale_denominator
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    __shared__ __align__(16) u16 s_x[32][40];
    __shared__ __align__(16) u16 s_w[8][17][40];
    __shared__ float s_e4m3_f[256];
    __shared__ u32 s_e2m1_pair[256];
    __shared__ int s_tok[32];
    __shared__ int s_kpos[32];
    __shared__ float s_w_tok[32];

    const int tid = (int)threadIdx.x;
    if (expert_format != 0) s_e4m3_f[tid] = f8_e4m3fn_to_f32_b((u32)tid);
    if (expert_format == 1) s_e2m1_pair[tid] = e2m1_pair_to_bf16x2((u32)tid);

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int idx16 = lane & 15;
    const int half = lane >> 4;
    const int wr = tid >> 3;        // 0..31 (row inside BR=32)
    const int wb = tid & 7;         // 0..7  (which 16-col block inside BN=128)
    const int ld_col4 = wb * 4;     // 0, 4, 8, ..., 28
    const bool wr_even = ((wr & 1) == 0);
    const int wr_base = wr & ~1;
    const int j_dst_off = wr & 1;

    const int c_block = (int)blockIdx.x * 128;
    const int c_blk_col = c_block + wb * 16;
    const bool blk_in_c = (c_blk_col < I);
    const int c_col = c_block + wid * 16 + idx16;
    const bool c_valid = (c_col < I);

    const float o_scale = (expert_format == 1 && w2_amax != nullptr)
        ? (w2_amax[e] / outer_scale_denominator)
        : 1.0f;

    const long long half_i = (long long)(I >> 1);
    const long long blk_i  = (long long)(I >> 4);
    const int sc_cols      = (I + 31) >> 5;
    const sb_f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const u32x2 z2 = {0u, 0u};

    for (int t0 = off0; t0 < off1; t0 += 32) {
        const int rem = off1 - t0;
        const int m_tile = (rem < 32) ? rem : 32;
        if (tid < m_tile) {
            s_tok[tid]   = sorted_toks[t0 + tid];
            s_kpos[tid]  = sorted_kpos[t0 + tid];
            s_w_tok[tid] = sorted_w[t0 + tid];
        }
        __syncthreads();

        sb_f32x8 acc0 = z8;
        sb_f32x8 acc1 = z8;
        const bool hi_active = (m_tile > 16);
        const long long x_row_off = (wr < m_tile) ? ((long long)s_tok[wr] * D + ld_col4) : 0LL;

        if (expert_format == 1) {
            const int r_lim0 = (32 <= D) ? 32 : D;
            u32x2 x_cur = (wr < m_tile && ld_col4 < r_lim0)
                ? *reinterpret_cast<const u32x2*>(d_out_bf16 + x_row_off)
                : z2;
            u32x2 pk_cur = z2;
            u32 sc_cur = 0u;
            if (wr < r_lim0 && blk_in_c) {
                const long long row_e = (long long)e * D + wr;
                pk_cur = *reinterpret_cast<const u32x2*>(w2_data + row_e * half_i + (c_blk_col >> 1));
                sc_cur = (u32)w2_scales[row_e * blk_i + (c_blk_col >> 4)];
            }

            for (int r0 = 0; r0 < D; r0 += 32) {
                const int r_lim = (r0 + 32 <= D) ? 32 : (D - r0);
                const int n_r16 = r_lim >> 4;

                // Early global prefetch for r0 + 32 overlaps DRAM latency with dequant + transpose + WMMA!
                u32x2 x_next = z2;
                u32x2 pk_next = z2;
                u32 sc_next = 0u;
                if (r0 + 32 < D) {
                    const int nr = r0 + 32;
                    const int nr_lim = (nr + 32 <= D) ? 32 : (D - nr);
                    if (wr < m_tile && ld_col4 < nr_lim) {
                        x_next = *reinterpret_cast<const u32x2*>(d_out_bf16 + x_row_off + nr);
                    }
                    if (wr < nr_lim && blk_in_c) {
                        const long long row_e = (long long)e * D + nr + wr;
                        pk_next = *reinterpret_cast<const u32x2*>(w2_data + row_e * half_i + (c_blk_col >> 1));
                        sc_next = (u32)w2_scales[row_e * blk_i + (c_blk_col >> 4)];
                    }
                }

                if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = x_cur;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const float sc = s_e4m3_f[sc_cur];
                    const u32 p0 = pk_cur[0], p1 = pk_cur[1];
                    const u32 u0 = s_e2m1_pair[ p0        & 0xFFu];
                    const u32 u1 = s_e2m1_pair[(p0 >>  8) & 0xFFu];
                    const u32 u2 = s_e2m1_pair[(p0 >> 16) & 0xFFu];
                    const u32 u3 = s_e2m1_pair[ p0 >> 24         ];
                    const u32 u4 = s_e2m1_pair[ p1        & 0xFFu];
                    const u32 u5 = s_e2m1_pair[(p1 >>  8) & 0xFFu];
                    const u32 u6 = s_e2m1_pair[(p1 >> 16) & 0xFFu];
                    const u32 u7 = s_e2m1_pair[ p1 >> 24         ];
                    w_bf[0]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u0) * sc);
                    w_bf[1]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u0) * sc);
                    w_bf[2]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u1) * sc);
                    w_bf[3]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u1) * sc);
                    w_bf[4]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u2) * sc);
                    w_bf[5]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u2) * sc);
                    w_bf[6]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u3) * sc);
                    w_bf[7]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u3) * sc);
                    w_bf[8]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u4) * sc);
                    w_bf[9]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u4) * sc);
                    w_bf[10] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u5) * sc);
                    w_bf[11] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u5) * sc);
                    w_bf[12] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u6) * sc);
                    w_bf[13] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u6) * sc);
                    w_bf[14] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u7) * sc);
                    w_bf[15] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u7) * sc);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                if (n_r16 == 2) {
                    const sb_bf16x16 x0_0 = sb_load_bf16x16_v4(&s_x[idx16][0]);
                    const sb_bf16x16 wf_0 = sb_load_bf16x16_v4(&s_w[wid][idx16][0]);
                    const sb_bf16x16 x0_1 = sb_load_bf16x16_v4(&s_x[idx16][16]);
                    const sb_bf16x16 wf_1 = sb_load_bf16x16_v4(&s_w[wid][idx16][16]);
                    acc0 = sb_wmma_bf16(x0_0, wf_0, acc0);
                    acc0 = sb_wmma_bf16(x0_1, wf_1, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1_0 = sb_load_bf16x16_v4(&s_x[16 + idx16][0]);
                        const sb_bf16x16 x1_1 = sb_load_bf16x16_v4(&s_x[16 + idx16][16]);
                        acc1 = sb_wmma_bf16(x1_0, wf_0, acc1);
                        acc1 = sb_wmma_bf16(x1_1, wf_1, acc1);
                    }
                } else {
                    for (int ks = 0; ks < n_r16; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                        acc0 = sb_wmma_bf16(x0, wf, acc0);
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            acc1 = sb_wmma_bf16(x1, wf, acc1);
                        }
                    }
                }
                x_cur = x_next;
                pk_cur = pk_next;
                sc_cur = sc_next;
                if (r0 + 32 < D) __syncthreads();
            }
        } else if (expert_format == 2) {
            const int r_lim0 = (32 <= D) ? 32 : D;
            u32x2 x_cur = (wr < m_tile && ld_col4 < r_lim0)
                ? *reinterpret_cast<const u32x2*>(d_out_bf16 + x_row_off)
                : z2;
            u32x4 pk_cur = {0u, 0u, 0u, 0u};
            unsigned char sc_cur = 0u;
            if (wr < r_lim0 && blk_in_c) {
                const long long row_e = (long long)e * D + wr;
                pk_cur = *reinterpret_cast<const u32x4*>(w2_data + row_e * I + c_blk_col);
                sc_cur = w2_scales[row_e * sc_cols + (c_blk_col >> 5)];
            }

            for (int r0 = 0; r0 < D; r0 += 32) {
                const int r_lim = (r0 + 32 <= D) ? 32 : (D - r0);
                const int n_r16 = r_lim >> 4;

                u32x2 x_next = z2;
                u32x4 pk_next = {0u, 0u, 0u, 0u};
                unsigned char sc_next = 0u;
                if (r0 + 32 < D) {
                    const int nr = r0 + 32;
                    const int nr_lim = (nr + 32 <= D) ? 32 : (D - nr);
                    if (wr < m_tile && ld_col4 < nr_lim) {
                        x_next = *reinterpret_cast<const u32x2*>(d_out_bf16 + x_row_off + nr);
                    }
                    if (wr < nr_lim && blk_in_c) {
                        const long long row_e = (long long)e * D + nr + wr;
                        pk_next = *reinterpret_cast<const u32x4*>(w2_data + row_e * I + c_blk_col);
                        sc_next = w2_scales[row_e * sc_cols + (c_blk_col >> 5)];
                    }
                }

                if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = x_cur;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const float sc = ue8m0_to_f32_b(sc_cur);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 wq = pk_cur[q];
                        w_bf[q * 4 + 0] = sb_f32_to_bf16_fast(s_e4m3_f[ wq        & 0xFFu] * sc);
                        w_bf[q * 4 + 1] = sb_f32_to_bf16_fast(s_e4m3_f[(wq >>  8) & 0xFFu] * sc);
                        w_bf[q * 4 + 2] = sb_f32_to_bf16_fast(s_e4m3_f[(wq >> 16) & 0xFFu] * sc);
                        w_bf[q * 4 + 3] = sb_f32_to_bf16_fast(s_e4m3_f[ wq >> 24         ] * sc);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                if (n_r16 == 2) {
                    const sb_bf16x16 x0_0 = sb_load_bf16x16_v4(&s_x[idx16][0]);
                    const sb_bf16x16 wf_0 = sb_load_bf16x16_v4(&s_w[wid][idx16][0]);
                    const sb_bf16x16 x0_1 = sb_load_bf16x16_v4(&s_x[idx16][16]);
                    const sb_bf16x16 wf_1 = sb_load_bf16x16_v4(&s_w[wid][idx16][16]);
                    acc0 = sb_wmma_bf16(x0_0, wf_0, acc0);
                    acc0 = sb_wmma_bf16(x0_1, wf_1, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1_0 = sb_load_bf16x16_v4(&s_x[16 + idx16][0]);
                        const sb_bf16x16 x1_1 = sb_load_bf16x16_v4(&s_x[16 + idx16][16]);
                        acc1 = sb_wmma_bf16(x1_0, wf_0, acc1);
                        acc1 = sb_wmma_bf16(x1_1, wf_1, acc1);
                    }
                } else {
                    for (int ks = 0; ks < n_r16; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                        acc0 = sb_wmma_bf16(x0, wf, acc0);
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            acc1 = sb_wmma_bf16(x1, wf, acc1);
                        }
                    }
                }
                x_cur = x_next;
                pk_cur = pk_next;
                sc_cur = sc_next;
                if (r0 + 32 < D) __syncthreads();
            }
        } else {
            for (int r0 = 0; r0 < D; r0 += 32) {
                const int r_lim = (r0 + 32 <= D) ? 32 : (D - r0);
                const int n_r16 = r_lim >> 4;

                if (wr < m_tile && ld_col4 < r_lim) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) =
                        *reinterpret_cast<const u32x2*>(d_out_bf16 + x_row_off + r0);
                } else if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = z2;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const long long row_e = (long long)e * D + r0 + wr;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(
                        reinterpret_cast<const u16*>(w2_data) + row_e * I + c_blk_col
                    );
                    const u32x4 v0 = wp[0];
                    const u32x4 v1 = wp[1];
                    w_bf[0]  = (u16)(v0[0] & 0xFFFFu); w_bf[1]  = (u16)(v0[0] >> 16);
                    w_bf[2]  = (u16)(v0[1] & 0xFFFFu); w_bf[3]  = (u16)(v0[1] >> 16);
                    w_bf[4]  = (u16)(v0[2] & 0xFFFFu); w_bf[5]  = (u16)(v0[2] >> 16);
                    w_bf[6]  = (u16)(v0[3] & 0xFFFFu); w_bf[7]  = (u16)(v0[3] >> 16);
                    w_bf[8]  = (u16)(v1[0] & 0xFFFFu); w_bf[9]  = (u16)(v1[0] >> 16);
                    w_bf[10] = (u16)(v1[1] & 0xFFFFu); w_bf[11] = (u16)(v1[1] >> 16);
                    w_bf[12] = (u16)(v1[2] & 0xFFFFu); w_bf[13] = (u16)(v1[2] >> 16);
                    w_bf[14] = (u16)(v1[3] & 0xFFFFu); w_bf[15] = (u16)(v1[3] >> 16);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                for (int ks = 0; ks < n_r16; ++ks) {
                    const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                    const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                    acc0 = sb_wmma_bf16(x0, wf, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                        acc1 = sb_wmma_bf16(x1, wf, acc1);
                    }
                }
                if (r0 + 32 < D) __syncthreads();
            }
        }

        // Epilogue: coalesced d_act_bf16 store + zero-LDS 16-lane warp-shuffle d_topk_w reduction!
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int b = half + 2 * k;
            float prod = 0.0f;
            if (c_valid && b < m_tile) {
                const float u_val = acc0[k] * o_scale;
                const long long act_idx = (long long)(t0 + b) * I + c_col;
                d_act_bf16[act_idx] = f32_to_bf16(u_val * s_w_tok[b]);
                prod = bf16_to_f32(act_bf16[act_idx]) * u_val;
            }
            prod += __shfl_xor(prod, 8, 32);
            prod += __shfl_xor(prod, 4, 32);
            prod += __shfl_xor(prod, 2, 32);
            prod += __shfl_xor(prod, 1, 32);
            if (idx16 == 0 && b < m_tile && prod != 0.0f) {
                atomicAdd(&d_topk_w[(long long)s_tok[b] * K_top + s_kpos[b]], prod);
            }
        }
        if (hi_active) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = 16 + half + 2 * k;
                float prod = 0.0f;
                if (c_valid && b < m_tile) {
                    const float u_val = acc1[k] * o_scale;
                    const long long act_idx = (long long)(t0 + b) * I + c_col;
                    d_act_bf16[act_idx] = f32_to_bf16(u_val * s_w_tok[b]);
                    prod = bf16_to_f32(act_bf16[act_idx]) * u_val;
                }
                prod += __shfl_xor(prod, 8, 32);
                prod += __shfl_xor(prod, 4, 32);
                prod += __shfl_xor(prod, 2, 32);
                prod += __shfl_xor(prod, 1, 32);
                if (idx16 == 0 && b < m_tile && prod != 0.0f) {
                    atomicAdd(&d_topk_w[(long long)s_tok[b] * K_top + s_kpos[b]], prod);
                }
            }
        }
        if (t0 + 32 < off1) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void moe_small_batch_bwd_w13_scatter(
    const u16* __restrict__ d_gate_up_bf16,     // [M, 2 * I]
    const unsigned char* __restrict__ w13_data, // [E, 2 * I, D]
    const unsigned char* __restrict__ w13_scales,
    const float* __restrict__ w13_amax,
    const int* __restrict__ offsets,            // [E + 1]
    const int* __restrict__ sorted_toks,        // [M]
    float* __restrict__ d_x_f32,                // [T, D]
    int D,
    int I,
    int expert_format,
    float outer_scale_denominator
) {
    const int e = (int)blockIdx.y;
    const int off0 = offsets[e];
    const int off1 = offsets[e + 1];
    if (off0 >= off1) return;

    __shared__ __align__(16) u16 s_x[32][40];
    __shared__ __align__(16) u16 s_w[8][17][40];
    __shared__ float s_e4m3_f[256];
    __shared__ u32 s_e2m1_pair[256];
    __shared__ int s_tok[32];

    const int tid = (int)threadIdx.x;
    if (expert_format != 0) s_e4m3_f[tid] = f8_e4m3fn_to_f32_b((u32)tid);
    if (expert_format == 1) s_e2m1_pair[tid] = e2m1_pair_to_bf16x2((u32)tid);

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int idx16 = lane & 15;
    const int half = lane >> 4;
    const int wr = tid >> 3;        // 0..31 (row inside BR=32)
    const int wb = tid & 7;         // 0..7  (which 16-col block inside BN=128)
    const int ld_col4 = wb * 4;     // 0, 4, 8, ..., 28
    const bool wr_even = ((wr & 1) == 0);
    const int wr_base = wr & ~1;
    const int j_dst_off = wr & 1;

    const int c_block = (int)blockIdx.x * 128;
    const int c_blk_col = c_block + wb * 16;
    const bool blk_in_c = (c_blk_col < D);
    const int c_col = c_block + wid * 16 + idx16;
    const bool c_valid = (c_col < D);

    const float o_scale = (expert_format == 1 && w13_amax != nullptr)
        ? (w13_amax[e] / outer_scale_denominator)
        : 1.0f;

    const int R = 2 * I;
    const long long half_d = (long long)(D >> 1);
    const long long blk_d  = (long long)(D >> 4);
    const int sc_cols      = (D + 31) >> 5;
    const sb_f32x8 z8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const u32x2 z2 = {0u, 0u};

    for (int t0 = off0; t0 < off1; t0 += 32) {
        const int rem = off1 - t0;
        const int m_tile = (rem < 32) ? rem : 32;
        if (tid < m_tile) {
            s_tok[tid] = sorted_toks[t0 + tid];
        }
        __syncthreads();

        sb_f32x8 acc0 = z8;
        sb_f32x8 acc1 = z8;
        const bool hi_active = (m_tile > 16);
        const long long x_row_off = (wr < m_tile) ? ((long long)(t0 + wr) * R + ld_col4) : 0LL;

        if (expert_format == 1) {
            const int r_lim0 = (32 <= R) ? 32 : R;
            u32x2 x_cur = (wr < m_tile && ld_col4 < r_lim0)
                ? *reinterpret_cast<const u32x2*>(d_gate_up_bf16 + x_row_off)
                : z2;
            u32x2 pk_cur = z2;
            u32 sc_cur = 0u;
            if (wr < r_lim0 && blk_in_c) {
                const long long row_e = (long long)e * R + wr;
                pk_cur = *reinterpret_cast<const u32x2*>(w13_data + row_e * half_d + (c_blk_col >> 1));
                sc_cur = (u32)w13_scales[row_e * blk_d + (c_blk_col >> 4)];
            }

            for (int r0 = 0; r0 < R; r0 += 32) {
                const int r_lim = (r0 + 32 <= R) ? 32 : (R - r0);
                const int n_r16 = r_lim >> 4;

                // Early global prefetch for r0 + 32 overlaps DRAM latency with dequant + transpose + WMMA!
                u32x2 x_next = z2;
                u32x2 pk_next = z2;
                u32 sc_next = 0u;
                if (r0 + 32 < R) {
                    const int nr = r0 + 32;
                    const int nr_lim = (nr + 32 <= R) ? 32 : (R - nr);
                    if (wr < m_tile && ld_col4 < nr_lim) {
                        x_next = *reinterpret_cast<const u32x2*>(d_gate_up_bf16 + x_row_off + nr);
                    }
                    if (wr < nr_lim && blk_in_c) {
                        const long long row_e = (long long)e * R + nr + wr;
                        pk_next = *reinterpret_cast<const u32x2*>(w13_data + row_e * half_d + (c_blk_col >> 1));
                        sc_next = (u32)w13_scales[row_e * blk_d + (c_blk_col >> 4)];
                    }
                }

                if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = x_cur;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const float sc = s_e4m3_f[sc_cur];
                    const u32 p0 = pk_cur[0], p1 = pk_cur[1];
                    const u32 u0 = s_e2m1_pair[ p0        & 0xFFu];
                    const u32 u1 = s_e2m1_pair[(p0 >>  8) & 0xFFu];
                    const u32 u2 = s_e2m1_pair[(p0 >> 16) & 0xFFu];
                    const u32 u3 = s_e2m1_pair[ p0 >> 24         ];
                    const u32 u4 = s_e2m1_pair[ p1        & 0xFFu];
                    const u32 u5 = s_e2m1_pair[(p1 >>  8) & 0xFFu];
                    const u32 u6 = s_e2m1_pair[(p1 >> 16) & 0xFFu];
                    const u32 u7 = s_e2m1_pair[ p1 >> 24         ];
                    w_bf[0]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u0) * sc);
                    w_bf[1]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u0) * sc);
                    w_bf[2]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u1) * sc);
                    w_bf[3]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u1) * sc);
                    w_bf[4]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u2) * sc);
                    w_bf[5]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u2) * sc);
                    w_bf[6]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u3) * sc);
                    w_bf[7]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u3) * sc);
                    w_bf[8]  = sb_f32_to_bf16_fast(bf16_lo_to_f32(u4) * sc);
                    w_bf[9]  = sb_f32_to_bf16_fast(bf16_hi_to_f32(u4) * sc);
                    w_bf[10] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u5) * sc);
                    w_bf[11] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u5) * sc);
                    w_bf[12] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u6) * sc);
                    w_bf[13] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u6) * sc);
                    w_bf[14] = sb_f32_to_bf16_fast(bf16_lo_to_f32(u7) * sc);
                    w_bf[15] = sb_f32_to_bf16_fast(bf16_hi_to_f32(u7) * sc);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                if (n_r16 == 2) {
                    const sb_bf16x16 x0_0 = sb_load_bf16x16_v4(&s_x[idx16][0]);
                    const sb_bf16x16 wf_0 = sb_load_bf16x16_v4(&s_w[wid][idx16][0]);
                    const sb_bf16x16 x0_1 = sb_load_bf16x16_v4(&s_x[idx16][16]);
                    const sb_bf16x16 wf_1 = sb_load_bf16x16_v4(&s_w[wid][idx16][16]);
                    acc0 = sb_wmma_bf16(x0_0, wf_0, acc0);
                    acc0 = sb_wmma_bf16(x0_1, wf_1, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1_0 = sb_load_bf16x16_v4(&s_x[16 + idx16][0]);
                        const sb_bf16x16 x1_1 = sb_load_bf16x16_v4(&s_x[16 + idx16][16]);
                        acc1 = sb_wmma_bf16(x1_0, wf_0, acc1);
                        acc1 = sb_wmma_bf16(x1_1, wf_1, acc1);
                    }
                } else {
                    for (int ks = 0; ks < n_r16; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                        acc0 = sb_wmma_bf16(x0, wf, acc0);
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            acc1 = sb_wmma_bf16(x1, wf, acc1);
                        }
                    }
                }
                x_cur = x_next;
                pk_cur = pk_next;
                sc_cur = sc_next;
                if (r0 + 32 < R) __syncthreads();
            }
        } else if (expert_format == 2) {
            const int r_lim0 = (32 <= R) ? 32 : R;
            u32x2 x_cur = (wr < m_tile && ld_col4 < r_lim0)
                ? *reinterpret_cast<const u32x2*>(d_gate_up_bf16 + x_row_off)
                : z2;
            u32x4 pk_cur = {0u, 0u, 0u, 0u};
            unsigned char sc_cur = 0u;
            if (wr < r_lim0 && blk_in_c) {
                const long long row_e = (long long)e * R + wr;
                pk_cur = *reinterpret_cast<const u32x4*>(w13_data + row_e * D + c_blk_col);
                sc_cur = w13_scales[row_e * sc_cols + (c_blk_col >> 5)];
            }

            for (int r0 = 0; r0 < R; r0 += 32) {
                const int r_lim = (r0 + 32 <= R) ? 32 : (R - r0);
                const int n_r16 = r_lim >> 4;

                u32x2 x_next = z2;
                u32x4 pk_next = {0u, 0u, 0u, 0u};
                unsigned char sc_next = 0u;
                if (r0 + 32 < R) {
                    const int nr = r0 + 32;
                    const int nr_lim = (nr + 32 <= R) ? 32 : (R - nr);
                    if (wr < m_tile && ld_col4 < nr_lim) {
                        x_next = *reinterpret_cast<const u32x2*>(d_gate_up_bf16 + x_row_off + nr);
                    }
                    if (wr < nr_lim && blk_in_c) {
                        const long long row_e = (long long)e * R + nr + wr;
                        pk_next = *reinterpret_cast<const u32x4*>(w13_data + row_e * D + c_blk_col);
                        sc_next = w13_scales[row_e * sc_cols + (c_blk_col >> 5)];
                    }
                }

                if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = x_cur;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const float sc = ue8m0_to_f32_b(sc_cur);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u32 wq = pk_cur[q];
                        w_bf[q * 4 + 0] = sb_f32_to_bf16_fast(s_e4m3_f[ wq        & 0xFFu] * sc);
                        w_bf[q * 4 + 1] = sb_f32_to_bf16_fast(s_e4m3_f[(wq >>  8) & 0xFFu] * sc);
                        w_bf[q * 4 + 2] = sb_f32_to_bf16_fast(s_e4m3_f[(wq >> 16) & 0xFFu] * sc);
                        w_bf[q * 4 + 3] = sb_f32_to_bf16_fast(s_e4m3_f[ wq >> 24         ] * sc);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                if (n_r16 == 2) {
                    const sb_bf16x16 x0_0 = sb_load_bf16x16_v4(&s_x[idx16][0]);
                    const sb_bf16x16 wf_0 = sb_load_bf16x16_v4(&s_w[wid][idx16][0]);
                    const sb_bf16x16 x0_1 = sb_load_bf16x16_v4(&s_x[idx16][16]);
                    const sb_bf16x16 wf_1 = sb_load_bf16x16_v4(&s_w[wid][idx16][16]);
                    acc0 = sb_wmma_bf16(x0_0, wf_0, acc0);
                    acc0 = sb_wmma_bf16(x0_1, wf_1, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1_0 = sb_load_bf16x16_v4(&s_x[16 + idx16][0]);
                        const sb_bf16x16 x1_1 = sb_load_bf16x16_v4(&s_x[16 + idx16][16]);
                        acc1 = sb_wmma_bf16(x1_0, wf_0, acc1);
                        acc1 = sb_wmma_bf16(x1_1, wf_1, acc1);
                    }
                } else {
                    for (int ks = 0; ks < n_r16; ++ks) {
                        const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                        const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                        acc0 = sb_wmma_bf16(x0, wf, acc0);
                        if (hi_active) {
                            const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                            acc1 = sb_wmma_bf16(x1, wf, acc1);
                        }
                    }
                }
                x_cur = x_next;
                pk_cur = pk_next;
                sc_cur = sc_next;
                if (r0 + 32 < R) __syncthreads();
            }
        } else {
            for (int r0 = 0; r0 < R; r0 += 32) {
                const int r_lim = (r0 + 32 <= R) ? 32 : (R - r0);
                const int n_r16 = r_lim >> 4;

                if (wr < m_tile && ld_col4 < r_lim) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) =
                        *reinterpret_cast<const u32x2*>(d_gate_up_bf16 + x_row_off + r0);
                } else if (wr < 16 || hi_active) {
                    *reinterpret_cast<u32x2*>(&s_x[wr][ld_col4]) = z2;
                }

                u16 w_bf[16];
                if (wr < r_lim && blk_in_c) {
                    const long long row_e = (long long)e * R + r0 + wr;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(
                        reinterpret_cast<const u16*>(w13_data) + row_e * D + c_blk_col
                    );
                    const u32x4 v0 = wp[0];
                    const u32x4 v1 = wp[1];
                    w_bf[0]  = (u16)(v0[0] & 0xFFFFu); w_bf[1]  = (u16)(v0[0] >> 16);
                    w_bf[2]  = (u16)(v0[1] & 0xFFFFu); w_bf[3]  = (u16)(v0[1] >> 16);
                    w_bf[4]  = (u16)(v0[2] & 0xFFFFu); w_bf[5]  = (u16)(v0[2] >> 16);
                    w_bf[6]  = (u16)(v0[3] & 0xFFFFu); w_bf[7]  = (u16)(v0[3] >> 16);
                    w_bf[8]  = (u16)(v1[0] & 0xFFFFu); w_bf[9]  = (u16)(v1[0] >> 16);
                    w_bf[10] = (u16)(v1[1] & 0xFFFFu); w_bf[11] = (u16)(v1[1] >> 16);
                    w_bf[12] = (u16)(v1[2] & 0xFFFFu); w_bf[13] = (u16)(v1[2] >> 16);
                    w_bf[14] = (u16)(v1[3] & 0xFFFFu); w_bf[15] = (u16)(v1[3] >> 16);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) w_bf[j] = 0u;
                }
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const u32 packed = (u32)w_bf[2 * p] | ((u32)w_bf[2 * p + 1] << 16);
                    const u32 peer = (u32)__shfl_xor((int)packed, 8, 32);
                    const u32 out32 = wr_even
                        ? ((packed & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                        : ((peer >> 16) | (packed & 0xFFFF0000u));
                    *reinterpret_cast<u32*>(&s_w[wb][2 * p + j_dst_off][wr_base]) = out32;
                }
                __syncthreads();

                for (int ks = 0; ks < n_r16; ++ks) {
                    const sb_bf16x16 x0 = sb_load_bf16x16_v4(&s_x[idx16][ks * 16]);
                    const sb_bf16x16 wf = sb_load_bf16x16_v4(&s_w[wid][idx16][ks * 16]);
                    acc0 = sb_wmma_bf16(x0, wf, acc0);
                    if (hi_active) {
                        const sb_bf16x16 x1 = sb_load_bf16x16_v4(&s_x[16 + idx16][ks * 16]);
                        acc1 = sb_wmma_bf16(x1, wf, acc1);
                    }
                }
                if (r0 + 32 < R) __syncthreads();
            }
        }

        if (c_valid) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = half + 2 * k;
                if (b < m_tile) {
                    atomicAdd(&d_x_f32[(long long)s_tok[b] * D + c_col], acc0[k] * o_scale);
                }
            }
            if (hi_active) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int b = 16 + half + 2 * k;
                    if (b < m_tile) {
                        atomicAdd(&d_x_f32[(long long)s_tok[b] * D + c_col], acc1[k] * o_scale);
                    }
                }
            }
        }
        if (t0 + 32 < off1) __syncthreads();
    }
}


// ============================================================================
// Incremental Cached-KV Prefill / Speculative Verify Attention (`pos_offset > 0`)
// Supports Global causal, SWA-1024 ring + pinned prefix, fused relative bias,
// per-head attention sinks ([H_q, T] OR [T, H_q]), and optional GPU `pos_ptr`
// for 100% HIP-Graph-capturable DSpark T<=8 verification!
// Launch: grid = (H_q, T, 1), block = (256, 1, 1) [16 sub-warps of 16 lanes for D=128].
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void flash_attn_prefill_kv_cache(
    const unsigned short* __restrict__ q,          // [T, H_q, D] BF16
    const unsigned short* __restrict__ k_cache,    // [kv_cap, H_kv, D] BF16
    const unsigned short* __restrict__ v_cache,    // [kv_cap, H_kv, D] BF16
    const unsigned short* __restrict__ rel_states, // [T, H_q, d_rel] BF16 or null
    const unsigned short* __restrict__ rel_proj,   // [d_rel, rel_extent] BF16 or null
    const float* __restrict__ sink,                // [H_q, T] (sink_is_th==0) or [T, H_q] (sink_is_th!=0) FP32 or null
    unsigned short* __restrict__ o,                // [T, H_q, D] BF16
    int T,
    int pos_offset,
    int kv_cap,
    int H_q,
    int H_kv,
    int D,
    int rel_extent,
    int d_rel,
    int swa_win,
    int pin_len,
    float scale,
    const u32* __restrict__ pos_ptr,
    int sink_is_th
) {
    const int h_q = blockIdx.x;
    const int t   = blockIdx.y;
    if (h_q >= H_q || t >= T) return;

    const int eff_pos = (pos_ptr != nullptr) ? (int)(*pos_ptr) : pos_offset;
    const int gqa_ratio = H_q / H_kv;
    const int h_kv = h_q / gqa_ratio;
    const int q_pos = eff_pos + t;
    const u32 tid = threadIdx.x;
    const u32 warp_id = tid >> 5;
    const u32 lane = tid & 31u;

    const float FA_LOG2E = 1.44269504088896340736f;
    const float FA_NEG_INF = -3.402823466e+38f;
    const bool has_rel = (rel_states != nullptr && rel_proj != nullptr && d_rel > 0 && rel_extent > 0);
    const float scale_log2 = scale * FA_LOG2E;

    // Determine exact legal logical key indices [0 .. total_k)
    const int pin = (swa_win > 0) ? ((pin_len < kv_cap) ? pin_len : kv_cap) : 0;
    const int ring_cap = kv_cap - pin;
    int win_start = 0;
    int total_k = q_pos + 1;
    bool split_pin = false;
    if (swa_win > 0) {
        win_start = (q_pos + 1 > swa_win) ? (q_pos + 1 - swa_win) : 0;
        if (win_start > pin) {
            split_pin = true;
            total_k = pin + (q_pos + 1 - win_start);
        }
    }

    const long long kv_stride_t = (long long)H_kv * D;
    const long long kv_off_h = (long long)h_kv * D;
    const unsigned short* q_row = q + ((long long)t * H_q + h_q) * D;
    const unsigned short* r_row = has_rel ? (rel_states + ((long long)t * H_q + h_q) * d_rel) : nullptr;

    __shared__ float sM[8];
    __shared__ float sL[8];
    __shared__ float sO[8][128];

    const bool fast_d128_vec =
        (D == 128) &&
        (!has_rel || d_rel <= 16) &&
        ((kv_stride_t & 7LL) == 0LL) &&
        ((kv_off_h & 7LL) == 0LL) &&
        ((((u64)q_row) & 15ULL) == 0ULL) &&
        ((((u64)k_cache) & 15ULL) == 0ULL) &&
        ((((u64)v_cache) & 15ULL) == 0ULL);

    if (fast_d128_vec) {
        const u32 sub_warp = tid >> 4;
        const u32 sub_lane = lane & 15u;
        const u32 half = lane >> 4;
        const u32 d_base = sub_lane * 8u;

        const u32x4 qv4 = *reinterpret_cast<const u32x4*>(q_row + d_base);
        float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float rs_val = (has_rel && (int)sub_lane < d_rel)
            ? (bf16_to_f32(r_row[sub_lane]) * FA_LOG2E)
            : 0.0f;

        float m_w = FA_NEG_INF;
        float l_w = 0.0f;

        // Decompose legal keys into up to 2 contiguous logical ranges (eliminates integer % modulo in hot loop!)
        int r_start[2] = {0, 0};
        int r_end[2]   = {0, 0};
        bool r_ring[2] = {false, false};
        if (swa_win == 0) {
            r_start[0] = 0;
            r_end[0]   = (q_pos + 1 < kv_cap) ? (q_pos + 1) : kv_cap;
        } else if (split_pin) {
            r_start[0] = 0;
            r_end[0]   = pin;
            r_start[1] = win_start;
            r_end[1]   = q_pos + 1;
            r_ring[1]  = true;
        } else if (q_pos < kv_cap) {
            r_start[0] = 0;
            r_end[0]   = q_pos + 1;
        } else {
            r_start[0] = 0;
            r_end[0]   = pin;
            r_start[1] = pin;
            r_end[1]   = q_pos + 1;
            r_ring[1]  = true;
        }

        const unsigned short* k_head = k_cache + kv_off_h + d_base;
        const unsigned short* v_head = v_cache + kv_off_h + d_base;

        for (int rng = 0; rng < 2; ++rng) {
            const int ps = r_start[rng];
            const int pe = r_end[rng];
            if (ps >= pe) continue;

            const bool is_ring = r_ring[rng];
            const bool rng_has_rel = has_rel && ((q_pos - (pe - 1)) < rel_extent);

            if (!is_ring) {
                if (!rng_has_rel) {
                    for (int k_pos = ps + (int)sub_warp; k_pos < pe; k_pos += 16) {
                        const long long off = (long long)k_pos * kv_stride_t;
                        const u32x4 kv4 = *reinterpret_cast<const u32x4*>(k_head + off);
                        const u32x4 vv4 = *reinterpret_cast<const u32x4*>(v_head + off);

                        float dot = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                        dot = dot2_f32_bf16(qv4[1], kv4[1], dot);
                        dot = dot2_f32_bf16(qv4[2], kv4[2], dot);
                        dot = dot2_f32_bf16(qv4[3], kv4[3], dot);
                        const float score = sub_warp_reduce_sum_16_g(dot) * scale_log2;

                        const float m_new = fmaxf(m_w, score);
                        const float alpha = (l_w > 0.0f) ? exp2f(m_w - m_new) : 0.0f;
                        const float p = exp2f(score - m_new);
                        l_w = l_w * alpha + p;
                        m_w = m_new;

                        float vf[8];
                        unpack_bf16x8_g(vv4, vf);
                        #pragma unroll
                        for (u32 c = 0u; c < 8u; ++c) {
                            o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                        }
                    }
                } else {
                    for (int k_pos = ps + (int)sub_warp; k_pos < pe; k_pos += 16) {
                        const long long off = (long long)k_pos * kv_stride_t;
                        const u32x4 kv4 = *reinterpret_cast<const u32x4*>(k_head + off);
                        const u32x4 vv4 = *reinterpret_cast<const u32x4*>(v_head + off);

                        float dot = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                        dot = dot2_f32_bf16(qv4[1], kv4[1], dot);
                        dot = dot2_f32_bf16(qv4[2], kv4[2], dot);
                        dot = dot2_f32_bf16(qv4[3], kv4[3], dot);
                        float score = sub_warp_reduce_sum_16_g(dot) * scale_log2;

                        const int dist = q_pos - k_pos;
                        if (dist < rel_extent) {
                            const float rp = ((int)sub_lane < d_rel)
                                ? bf16_to_f32(rel_proj[(long long)sub_lane * rel_extent + dist])
                                : 0.0f;
                            score += sub_warp_reduce_sum_16_g(rs_val * rp);
                        }

                        const float m_new = fmaxf(m_w, score);
                        const float alpha = (l_w > 0.0f) ? exp2f(m_w - m_new) : 0.0f;
                        const float p = exp2f(score - m_new);
                        l_w = l_w * alpha + p;
                        m_w = m_new;

                        float vf[8];
                        unpack_bf16x8_g(vv4, vf);
                        #pragma unroll
                        for (u32 c = 0u; c < 8u; ++c) {
                            o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                        }
                    }
                }
            } else {
                const int k_pos0 = ps + (int)sub_warp;
                const bool fast_step = (ring_cap >= 16);
                int phys = 0;
                if (k_pos0 < pe) {
                    phys = (ring_cap > 0) ? (pin + ((k_pos0 - pin) % ring_cap)) : (k_pos0 % kv_cap);
                }
                for (int k_pos = k_pos0; k_pos < pe; k_pos += 16) {
                    if (!fast_step) {
                        phys = (ring_cap > 0) ? (pin + ((k_pos - pin) % ring_cap)) : (k_pos % kv_cap);
                    }
                    const long long off = (long long)phys * kv_stride_t;
                    const u32x4 kv4 = *reinterpret_cast<const u32x4*>(k_head + off);
                    const u32x4 vv4 = *reinterpret_cast<const u32x4*>(v_head + off);

                    float dot = dot2_f32_bf16(qv4[0], kv4[0], 0.0f);
                    dot = dot2_f32_bf16(qv4[1], kv4[1], dot);
                    dot = dot2_f32_bf16(qv4[2], kv4[2], dot);
                    dot = dot2_f32_bf16(qv4[3], kv4[3], dot);
                    float score = sub_warp_reduce_sum_16_g(dot) * scale_log2;

                    if (rng_has_rel) {
                        const int dist = q_pos - k_pos;
                        if (dist < rel_extent) {
                            const float rp = ((int)sub_lane < d_rel)
                                ? bf16_to_f32(rel_proj[(long long)sub_lane * rel_extent + dist])
                                : 0.0f;
                            score += sub_warp_reduce_sum_16_g(rs_val * rp);
                        }
                    }

                    const float m_new = fmaxf(m_w, score);
                    const float alpha = (l_w > 0.0f) ? exp2f(m_w - m_new) : 0.0f;
                    const float p = exp2f(score - m_new);
                    l_w = l_w * alpha + p;
                    m_w = m_new;

                    float vf[8];
                    unpack_bf16x8_g(vv4, vf);
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) {
                        o_reg[c] = fmaf(p, vf[c], o_reg[c] * alpha);
                    }

                    if (fast_step) {
                        phys += 16;
                        if (phys >= kv_cap) phys -= ring_cap;
                    }
                }
            }
        }

        const float m_other = __shfl_xor(m_w, 16, 32);
        const float l_other = __shfl_xor(l_w, 16, 32);
        const float m_comb = fmaxf(m_w, m_other);
        const float sc_self = (l_w > 0.0f) ? exp2f(m_w - m_comb) : 0.0f;
        const float sc_other = (l_other > 0.0f) ? exp2f(m_other - m_comb) : 0.0f;
        l_w = l_w * sc_self + l_other * sc_other;
        m_w = m_comb;
        #pragma unroll
        for (u32 c = 0u; c < 8u; ++c) {
            const float o_other = __shfl_xor(o_reg[c], 16, 32);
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
        float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = (int)lane + (c << 5);
            q_reg[c] = (d < D) ? (bf16_to_f32(q_row[d]) * scale_log2) : 0.0f;
        }
        const float rs_val = (has_rel && (int)lane < d_rel)
            ? (bf16_to_f32(r_row[lane]) * FA_LOG2E)
            : 0.0f;

        float m_w = FA_NEG_INF;
        float l_w = 0.0f;

        for (int idx = (int)warp_id; idx < total_k; idx += 8) {
            const int k_pos = (split_pin && idx >= pin) ? (win_start + (idx - pin)) : idx;
            int phys = k_pos;
            if (swa_win > 0) {
                phys = (k_pos < pin || ring_cap <= 0) ? (k_pos % kv_cap) : (pin + ((k_pos - pin) % ring_cap));
            }
            if (phys < 0 || phys >= kv_cap) continue;

            const unsigned short* k_ptr = k_cache + (long long)phys * kv_stride_t + kv_off_h;
            const unsigned short* v_ptr = v_cache + (long long)phys * kv_stride_t + kv_off_h;

            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = (int)lane + (c << 5);
                if (d < D) dot = fmaf(q_reg[c], bf16_to_f32(k_ptr[d]), dot);
            }
            float score = warp_reduce_sum(dot);

            if (has_rel) {
                const int dist = q_pos - k_pos;
                if (dist >= 0 && dist < rel_extent) {
                    float rb = 0.0f;
                    if (d_rel <= 32) {
                        const float rp = ((int)lane < d_rel)
                            ? bf16_to_f32(rel_proj[(long long)lane * rel_extent + dist])
                            : 0.0f;
                        rb = rs_val * rp;
                    } else {
                        for (int r = (int)lane; r < d_rel; r += 32) {
                            rb = fmaf(bf16_to_f32(r_row[r]) * FA_LOG2E, bf16_to_f32(rel_proj[(long long)r * rel_extent + dist]), rb);
                        }
                    }
                    score += warp_reduce_sum(rb);
                }
            }

            const float m_new = fmaxf(m_w, score);
            const float alpha = (l_w > 0.0f) ? exp2f(m_w - m_new) : 0.0f;
            const float p = exp2f(score - m_new);
            l_w = l_w * alpha + p;
            m_w = m_new;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = (int)lane + (c << 5);
                const float vv = (d < D) ? bf16_to_f32(v_ptr[d]) : 0.0f;
                o_reg[c] = fmaf(p, vv, o_reg[c] * alpha);
            }
        }

        if (lane == 0u) {
            sM[warp_id] = m_w;
            sL[warp_id] = l_w;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = (int)lane + (c << 5);
            if (d < D) sO[warp_id][d] = o_reg[c];
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        const bool has_sink = (sink != nullptr);
        const float sink_raw = has_sink
            ? ((sink_is_th != 0) ? sink[(long long)t * H_q + h_q] : sink[(long long)h_q * T + t])
            : 0.0f;
        const float sink_log2 = has_sink ? (sink_raw * FA_LOG2E) : FA_NEG_INF;
        float m_all = sink_log2;
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (sL[w] > 0.0f) m_all = fmaxf(m_all, sM[w]);
        }
        float l_all = has_sink ? exp2f(sink_log2 - m_all) : 0.0f;
        float w_scale[8];
        #pragma unroll
        for (u32 w = 0u; w < 8u; ++w) {
            if (sL[w] > 0.0f) {
                const float sc = exp2f(sM[w] - m_all);
                w_scale[w] = sc;
                l_all += sL[w] * sc;
            } else {
                w_scale[w] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = (int)lane + (c << 5);
            if (d < D) {
                float acc = 0.0f;
                #pragma unroll
                for (u32 w = 0u; w < 8u; ++w) {
                    acc = fmaf(w_scale[w], sO[w][d], acc);
                }
                o[((long long)t * H_q + h_q) * D + d] = f32_to_bf16(acc * inv_l);
            }
        }
    }
}

// ============================================================================
// Fused Sequential Multi-Token (2 <= T <= 8) Attention Prep + SConv + Trace +
// Direct KV Cache Write (100% HIP-Graph-capturable via GPU `pos_ptr`!).
// Grid: ((2*T*H_q + 2*H_kv + 3) / 4, 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void attn_prep_kv_seq_t(
    const u16* __restrict__ q_raw,       // [T, H_q, D_h]
    const u16* __restrict__ q_l2_scale,
    u16* __restrict__ q_clipped,         // [T, H_q, D_h]
    const u16* __restrict__ rel_raw,     // [T, H_q, d_rel]
    const u16* __restrict__ rel_l2_scale,
    u16* __restrict__ rel_clipped,       // [T, H_q, d_rel]
    const u16* __restrict__ k_raw,       // [T, H_kv, D_h]
    const u16* __restrict__ k_sconv_w,
    const u16* __restrict__ k_dyn,       // [T, H_kv, K_conv] (global only)
    float* __restrict__ k_state,         // [K_conv-1, H_kv*D_h] FP32
    u16* __restrict__ k_trace,           // optional [T, H_kv*D_h] BF16 (DSpark trace)
    u16* __restrict__ k_out,             // kv_slot.k_gpu (if direct_kv_write) else [T, H_kv*D_h]
    const u16* __restrict__ v_raw,       // [T, H_kv, D_h]
    const u16* __restrict__ v_sconv_w,
    const u16* __restrict__ v_dyn,       // [T, H_kv, K_conv] (global only)
    float* __restrict__ v_state,         // [K_conv-1, H_kv*D_h] FP32
    u16* __restrict__ v_trace,           // optional [T, H_kv*D_h] BF16 (DSpark trace)
    u16* __restrict__ v_out,             // kv_slot.v_gpu (if direct_kv_write) else [T, H_kv*D_h]
    u32 T,
    u32 H_q,
    u32 H_kv,
    u32 D_h,
    u32 d_rel,
    u32 K_conv,
    u32 is_local,
    u32 update_state,
    u32 direct_kv_write,
    u32 pos_offset,
    float qk_thresh,
    float rel_thresh,
    float log_alpha,
    float log_n_floor,
    float eps,
    const u32* __restrict__ pos_ptr,
    u32 kv_capacity,
    u32 pinned_prefix_len
) {
    const u32 lane = threadIdx.x & 31u;
    const u32 wid = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 use_log_scale = (is_local == 0u) ? 1u : 0u;
    const u32 eff_pos = (pos_ptr != nullptr) ? (*pos_ptr) : pos_offset;
    const u32 q_warps = T * H_q;

    if (wid < q_warps) {
        const u32 t = wid / H_q;
        const u32 h = wid - t * H_q;
        const u64 vec_off = (u64)wid * D_h;
        const u32 scale_base = h * D_h;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            float xv = bf16_to_f32(q_raw[vec_off + d]);
            float sv = (q_l2_scale != nullptr) ? bf16_to_f32(q_l2_scale[scale_base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(t, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < D_h; d += 32u) {
            q_clipped[vec_off + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid1 = wid - q_warps;
    if (wid1 < q_warps) {
        const u32 t = wid1 / H_q;
        const u32 h = wid1 - t * H_q;
        const u64 vec_off = (u64)wid1 * d_rel;
        const u32 scale_base = h * d_rel;
        float u_reg[4];
        float sum_sq = 0.0f;
        u32 ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            float xv = bf16_to_f32(rel_raw[vec_off + d]);
            float sv = (rel_l2_scale != nullptr) ? bf16_to_f32(rel_l2_scale[scale_base + d]) : 1.0f;
            float u = xv * sv;
            u_reg[ni++] = u;
            sum_sq = fmaf(u, u, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float factor = rel_thresh / (sqrtf(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        float tau = compute_log_scale_tau(t, nullptr, eff_pos, use_log_scale, log_alpha, log_n_floor);
        float combined = factor * tau;
        ni = 0u;
        for (u32 d = lane; d < d_rel; d += 32u) {
            rel_clipped[vec_off + d] = f32_to_bf16(u_reg[ni++] * combined);
        }
        return;
    }

    const u32 wid2 = wid1 - q_warps;
    const u32 C = H_kv * D_h;
    const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;
    const float inv_s = (is_local != 0u) ? rsqrtf((float)(K_conv + 1u)) : rsqrtf((float)(2u * K_conv + 1u));

    if (wid2 < H_kv) {
        const u32 h = wid2;
        const u32 base = h * D_h;
        float s_hist[4][7];
        {
            u32 ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                for (u32 s = 0u; s < hist; ++s) {
                    s_hist[ni][s] = (k_state != nullptr) ? k_state[(u64)s * C + c] : 0.0f;
                }
            }
        }
        for (u32 t = 0u; t < T; ++t) {
            float dyn_w[8];
            if (is_local == 0u) {
                const u64 db = ((u64)t * H_kv + h) * K_conv;
                for (u32 l = 0u; l < K_conv; ++l) {
                    dyn_w[l] = (k_dyn != nullptr) ? bf16_to_f32(k_dyn[db + l]) : 1.0f;
                }
            }
            float kv_reg[4];
            float sum_sq = 0.0f;
            u32 ni = 0u;
            const u64 t_off = (u64)t * C;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                const u16 raw_h = k_raw[t_off + c];
                if (k_trace != nullptr) k_trace[t_off + c] = raw_h;
                const float x_cur = bf16_to_f32(raw_h);
                float acc = x_cur;
                if (is_local != 0u) {
                    const u32 w_base = c * K_conv;
                    acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                    for (u32 lag = 1u; lag < K_conv; ++lag) {
                        acc = fmaf(bf16_to_f32(k_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[ni][hist - lag], acc);
                    }
                } else {
                    acc = fmaf(bf16_to_f32(k_sconv_w[c]) + dyn_w[0], x_cur, acc);
                    for (u32 l = 1u; l < K_conv; ++l) {
                        acc = fmaf(bf16_to_f32(k_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[ni][hist - l], acc);
                    }
                }
                if (hist > 0u) {
                    for (u32 s = 0u; s + 1u < hist; ++s) s_hist[ni][s] = s_hist[ni][s + 1u];
                    s_hist[ni][hist - 1u] = x_cur;
                }
                const float kv = bf16_to_f32(f32_to_bf16(acc * inv_s));
                kv_reg[ni] = kv;
                sum_sq = fmaf(kv, kv, sum_sq);
            }
            sum_sq = warp_reduce_sum(sum_sq);
            float factor = qk_thresh / (sqrtf(sum_sq) + 1e-6f);
            if (factor > 1.0f) factor = 1.0f;

            u32 dst_idx = t;
            if (direct_kv_write != 0u && kv_capacity > 0u) {
                const u32 abs_pos = eff_pos + t;
                if (is_local == 0u) {
                    dst_idx = abs_pos;
                } else {
                    const u32 pin = (pinned_prefix_len < kv_capacity) ? pinned_prefix_len : kv_capacity;
                    const u32 ring_cap = kv_capacity - pin;
                    dst_idx = (abs_pos < pin || ring_cap == 0u) ? (abs_pos % kv_capacity) : (pin + ((abs_pos - pin) % ring_cap));
                }
            }
            const u64 dst_off = (u64)dst_idx * C;
            ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                k_out[dst_off + base + d] = f32_to_bf16(kv_reg[ni] * factor);
            }
        }
        if (k_state != nullptr && update_state != 0u && hist > 0u) {
            u32 ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                for (u32 s = 0u; s < hist; ++s) {
                    k_state[(u64)s * C + c] = s_hist[ni][s];
                }
            }
        }
        return;
    }

    const u32 wid3 = wid2 - H_kv;
    if (wid3 < H_kv) {
        const u32 h = wid3;
        const u32 base = h * D_h;
        float s_hist[4][7];
        {
            u32 ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                for (u32 s = 0u; s < hist; ++s) {
                    s_hist[ni][s] = (v_state != nullptr) ? v_state[(u64)s * C + c] : 0.0f;
                }
            }
        }
        for (u32 t = 0u; t < T; ++t) {
            float dyn_w[8];
            if (is_local == 0u) {
                const u64 db = ((u64)t * H_kv + h) * K_conv;
                for (u32 l = 0u; l < K_conv; ++l) {
                    dyn_w[l] = (v_dyn != nullptr) ? bf16_to_f32(v_dyn[db + l]) : 1.0f;
                }
            }
            float vv_reg[4];
            float sum_sq = 0.0f;
            u32 ni = 0u;
            const u64 t_off = (u64)t * C;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                const u16 raw_h = v_raw[t_off + c];
                if (v_trace != nullptr) v_trace[t_off + c] = raw_h;
                const float x_cur = bf16_to_f32(raw_h);
                float acc = x_cur;
                if (is_local != 0u) {
                    const u32 w_base = c * K_conv;
                    acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u)]), x_cur, acc);
                    for (u32 lag = 1u; lag < K_conv; ++lag) {
                        acc = fmaf(bf16_to_f32(v_sconv_w[w_base + (K_conv - 1u - lag)]), s_hist[ni][hist - lag], acc);
                    }
                } else {
                    acc = fmaf(bf16_to_f32(v_sconv_w[c]) + dyn_w[0], x_cur, acc);
                    for (u32 l = 1u; l < K_conv; ++l) {
                        acc = fmaf(bf16_to_f32(v_sconv_w[(u64)l * C + c]) + dyn_w[l], s_hist[ni][hist - l], acc);
                    }
                }
                if (hist > 0u) {
                    for (u32 s = 0u; s + 1u < hist; ++s) s_hist[ni][s] = s_hist[ni][s + 1u];
                    s_hist[ni][hist - 1u] = x_cur;
                }
                const float vv = bf16_to_f32(f32_to_bf16(acc * inv_s));
                vv_reg[ni] = vv;
                sum_sq = fmaf(vv, vv, sum_sq);
            }
            sum_sq = warp_reduce_sum(sum_sq);
            const float inv_rms = rsqrtf(sum_sq / (float)D_h + eps);

            u32 dst_idx = t;
            if (direct_kv_write != 0u && kv_capacity > 0u) {
                const u32 abs_pos = eff_pos + t;
                if (is_local == 0u) {
                    dst_idx = abs_pos;
                } else {
                    const u32 pin = (pinned_prefix_len < kv_capacity) ? pinned_prefix_len : kv_capacity;
                    const u32 ring_cap = kv_capacity - pin;
                    dst_idx = (abs_pos < pin || ring_cap == 0u) ? (abs_pos % kv_capacity) : (pin + ((abs_pos - pin) % ring_cap));
                }
            }
            const u64 dst_off = (u64)dst_idx * C;
            ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                v_out[dst_off + base + d] = f32_to_bf16(vv_reg[ni] * inv_rms);
            }
        }
        if (v_state != nullptr && update_state != 0u && hist > 0u) {
            u32 ni = 0u;
            for (u32 d = lane; d < D_h; d += 32u, ++ni) {
                const u32 c = base + d;
                for (u32 s = 0u; s < hist; ++s) {
                    v_state[(u64)s * C + c] = s_hist[ni][s];
                }
            }
        }
    }
}

// ============================================================================
// Fused Sequential Multi-Token (2 <= T <= 8) GatedOutput + Wo GEMM +
// Direct SConv Trace + Sequential Post-Attn ShortConv + FP32 Residual Add.
// K-tiled so dynamic LDS stays <= 16 KiB (12 KiB for T=4, K=3072 -> all 288 WGs in 1 wave!).
// Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1). Dynamic smem: T * K_tile * 2 bytes.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void gemv_gated_wo_seq_t(
    const u16* __restrict__ attn_out, // [T, K]
    const u16* __restrict__ gate_pre, // [T, K]
    const u16* __restrict__ wo,       // [D, K]
    const u16* __restrict__ sconv_w,  // [D, K_conv] BF16
    float* __restrict__ state_io,     // optional [K_conv-1, D] FP32
    u16* __restrict__ trace_out,      // optional [T, D] BF16 (DSpark attn_inputs)
    const float* __restrict__ res_in, // optional [T, D] FP32 (nullptr -> boundary)
    float* __restrict__ res_out,      // [T, D] FP32
    u32 T,
    u32 D,
    u32 K,
    u32 K_tile,
    u32 K_conv,
    u32 update_state
) {
    extern __shared__ __align__(16) u32 smem_raw[];
    u16* s_x = reinterpret_cast<u16*>(smem_raw);

    const u32 wid = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 r0 = blockIdx.x * 8u + wid;
    const u32 kt = (K_tile > 0u && K_tile < K) ? K_tile : K;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 k0 = 0u; k0 < K; k0 += kt) {
        const u32 k_len = (k0 + kt <= K) ? kt : (K - k0);
        load_gated_wo_tile_to_lds(attn_out, gate_pre, s_x, T, K, k0, k_len);
        __syncthreads();
        if (r0 < D) {
            dot_bf16_1row_b_warp32_accum(s_x, wo + (u64)r0 * K + k0, k_len, k_len, T, lane, acc);
        }
        if (k0 + kt < K) __syncthreads();
    }

    if (r0 >= D) return;
    float vals[8];
    for (u32 t = 0u; t < T; ++t) {
        vals[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0u) {
        const u32 hist = (K_conv > 1u) ? (K_conv - 1u) : 0u;
        const float inv_s = rsqrtf((float)(K_conv + 1u));
        float s_hist[7];
        for (u32 s = 0u; s < hist; ++s) {
            s_hist[s] = (state_io != nullptr) ? state_io[(u64)s * D + r0] : 0.0f;
        }
        float w_s[8];
        const u32 w_base = r0 * K_conv;
        for (u32 k = 0u; k < K_conv; ++k) {
            w_s[k] = bf16_to_f32(sconv_w[w_base + k]);
        }
        for (u32 t = 0u; t < T; ++t) {
            const u16 x_h = f32_to_bf16(vals[t]);
            if (trace_out != nullptr) trace_out[(u64)t * D + r0] = x_h;
            const float x_cur = bf16_to_f32(x_h);
            float acc = fmaf(w_s[K_conv - 1u], x_cur, x_cur);
            for (u32 lag = 1u; lag < K_conv; ++lag) {
                acc = fmaf(w_s[K_conv - 1u - lag], s_hist[hist - lag], acc);
            }
            if (hist > 0u) {
                for (u32 s = 0u; s + 1u < hist; ++s) s_hist[s] = s_hist[s + 1u];
                s_hist[hist - 1u] = x_cur;
            }
            const float conv_f32 = bf16_to_f32(f32_to_bf16(acc * inv_s));
            const u64 idx = (u64)t * D + r0;
            res_out[idx] = (res_in != nullptr) ? (res_in[idx] + conv_f32) : conv_f32;
        }
        if (state_io != nullptr && update_state != 0u && hist > 0u) {
            for (u32 s = 0u; s < hist; ++s) {
                state_io[(u64)s * D + r0] = s_hist[s];
            }
        }
    }
}

// ============================================================================
// Fused Sequential Multi-Token (2 <= T <= 8) Post-MoE Static ShortConv +
// Direct SConv Trace + In-Place State Update + FP32 Residual Add.
// Grid: ((C + 255) / 256, 1, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void sconv_static_res_seq_t(
    const u16* __restrict__ x,          // [T, C] BF16
    const u16* __restrict__ w_bf16,     // [C, K] BF16
    float* __restrict__ state_io,       // optional [K-1, C] FP32
    u16* __restrict__ trace_out,        // optional [T, C] BF16 (DSpark mlp_inputs)
    const float* __restrict__ res_in,   // optional [T, C] FP32
    float* __restrict__ res_out,        // [T, C] FP32
    u32 T,
    u32 C,
    u32 K,
    u32 update_state
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const u32 hist = (K > 1u) ? (K - 1u) : 0u;
    const float inv_s = rsqrtf((float)(K + 1u));
    float s_hist[7];
    for (u32 s = 0u; s < hist; ++s) {
        s_hist[s] = (state_io != nullptr) ? state_io[(u64)s * C + c] : 0.0f;
    }
    float w_s[8];
    const u32 w_base = c * K;
    for (u32 k = 0u; k < K; ++k) {
        w_s[k] = bf16_to_f32(w_bf16[w_base + k]);
    }
    for (u32 t = 0u; t < T; ++t) {
        const u64 idx = (u64)t * C + c;
        const u16 x_h = x[idx];
        if (trace_out != nullptr) trace_out[idx] = x_h;
        const float x_cur = bf16_to_f32(x_h);
        float acc = fmaf(w_s[K - 1u], x_cur, x_cur);
        for (u32 lag = 1u; lag < K; ++lag) {
            acc = fmaf(w_s[K - 1u - lag], s_hist[hist - lag], acc);
        }
        if (hist > 0u) {
            for (u32 s = 0u; s + 1u < hist; ++s) s_hist[s] = s_hist[s + 1u];
            s_hist[hist - 1u] = x_cur;
        }
        const float conv_f32 = bf16_to_f32(f32_to_bf16(acc * inv_s));
        res_out[idx] = (res_in != nullptr) ? (res_in[idx] + conv_f32) : conv_f32;
    }
    if (state_io != nullptr && update_state != 0u && hist > 0u) {
        for (u32 s = 0u; s < hist; ++s) {
            state_io[(u64)s * C + c] = s_hist[s];
        }
    }
}
