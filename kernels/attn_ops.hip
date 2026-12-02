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
    const float* x_row = (blockIdx.x == 0u) ? x0 : ((blockIdx.x == 1u) ? x1 : x2);
    const u16* w_row   = (blockIdx.x == 0u) ? w0 : ((blockIdx.x == 1u) ? w1 : w2);
    u16* y_row         = (blockIdx.x == 0u) ? y0 : ((blockIdx.x == 1u) ? y1 : y2);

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

    const u32 hist = (K > 1u) ? (K - 1u) : 0u;
    const float inv_s = rsqrtf((float)(K + 1u));
    const float x_cur = bf16_to_f32(x[c]);

    float s_hist[7];
    for (u32 s = 0u; s < hist; ++s) {
        s_hist[s] = (state_io != nullptr) ? state_io[(u64)s * C + c] : 0.0f;
    }

    const u32 w_base = c * K;
    float acc = fmaf(bf16_to_f32(w_bf16[w_base + (K - 1u)]), x_cur, x_cur);
    for (u32 lag = 1u; lag < K; ++lag) {
        acc = fmaf(bf16_to_f32(w_bf16[w_base + (K - 1u - lag)]), s_hist[hist - lag], acc);
    }

    if (state_io != nullptr && update_state != 0u && hist > 0u) {
        for (u32 s = 0u; s + 1u < hist; ++s) {
            state_io[(u64)s * C + c] = s_hist[s + 1u];
        }
        state_io[(u64)(hist - 1u) * C + c] = x_cur;
    }

    float conv_f32 = bf16_to_f32(f32_to_bf16(acc * inv_s));
    res_out[c] = (res_in != nullptr) ? (res_in[c] + conv_f32) : conv_f32;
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
    const float* h_ptr = (g == 0u) ? h0 : ((g == 1u) ? h1 : h2);
    const float* m_ptr = (g == 0u) ? m0 : ((g == 1u) ? m1 : m2);
    const u16* dw_ptr  = (g == 0u) ? dw0 : ((g == 1u) ? dw1 : dw2);
    float* gl_ptr      = (g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2);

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
    const float* h_ptr  = (g == 0u) ? h0 : ((g == 1u) ? h1 : h2);
    const float* m_ptr  = (g == 0u) ? m0 : ((g == 1u) ? m1 : m2);
    const float* gl_ptr = (g == 0u) ? gl0 : ((g == 1u) ? gl1 : gl2);
    const u16* fw_ptr   = (g == 0u) ? fw0 : ((g == 1u) ? fw1 : fw2);
    const u16* gw_ptr   = (g == 0u) ? gw0 : ((g == 1u) ? gw1 : gw2);
    float* out_ptr      = (g == 0u) ? out0 : ((g == 1u) ? out1 : out2);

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
    const float* block_states  = is_b0 ? blocks0  : blocks1;
    const float* partial_state = is_b0 ? partial0 : partial1;
    const float* queries       = is_b0 ? queries0 : queries1;
    float* out_f32             = is_b0 ? out0     : out1;
    const u32 N_blocks         = is_b0 ? N_blocks0 : N_blocks1;
    const u32 Q                = is_b0 ? Q0       : Q1;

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

        for (u32 rng = 0u; rng < 2u; ++rng) {
            u32 ps = r_start[rng];
            u32 pe = r_end[rng];
            if (ps >= pe) continue;
            bool rng_has_rel = has_fused_rel && ((q_pos - (pe - 1u)) < rel_extent);

            if (!rng_has_rel) {
                for (u32 j = ps + sub_warp; j < pe; j += 16u) {
                    u64 kv_off = (u64)j * kv_stride_t + h_kv_off + d_base;
                    u32x4 kv4 = *reinterpret_cast<const u32x4*>(K_cache + kv_off);
                    u32x4 vv4 = *reinterpret_cast<const u32x4*>(V_cache + kv_off);

                    float kf[8];
                    unpack_bf16x8_g(kv4, kf);
                    float dot = 0.0f;
                    #pragma unroll
                    for (u32 c = 0u; c < 8u; ++c) {
                        dot = fmaf(q_reg[c], kf[c], dot);
                    }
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
                    for (u32 c = 0u; c < 8u; ++c) {
                        dot = fmaf(q_reg[c], kf[c], dot);
                    }
                    dot = sub_warp_reduce_sum_16_g(dot);

                    u32 dist = q_pos - j;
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

        for (u32 rng = 0u; rng < 2u; ++rng) {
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
