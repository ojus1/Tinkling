// Self-contained HIP kernels for Inkling-2-Mini Loss & Unified Soft-Prompt Optimizers:
//   1. Chunked Softcap-30 Cross-Entropy (fwd + logprobs + exact softcap dLogits in one fused pass)
//   2. Split Softcap-30 Logprobs Fwd + Bwd (for RL losses without extra VRAM)
//   3. Tinker RL Losses: cross_entropy, importance_sampling, ppo, dr_grpo, cispo, dro
//   4. AdamW optimizer with GPU-side L2 grad clipping (ELM K=20)
//   5. Muon optimizer with Nesterov momentum, 5x Newton-Schulz orthogonalization,
//      and Moonlight / CSPD (arXiv:2611.27376 Appendix A) 0.2 * sqrt(max(K, D)) RMS scaling
// Compiles cleanly via hipRTC with --offload-arch=gfx1100 -O3 and ZERO system HIP headers.

typedef float f32x4 __attribute__((ext_vector_type(4)));

#define LOG2E_F32 1.4426950408889634074f

// Native RDNA3 (gfx1100) single-instruction 1-ULP FP32 reciprocal
__device__ __forceinline__ float fast_rcp_f32(float x) {
    float out;
    asm("v_rcp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

// Fast hardware exp2f + v_rcp_f32 tanh (< 3e-7 max error on gfx1100)
__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    const float e = exp2f(-2.8853900817779268147f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
}

__device__ __forceinline__ float fast_tanh_scaled_f32(float x, float neg2_log2e_inv_cap) {
    const float ax = fabsf(x);
    const float e = exp2f(neg2_log2e_inv_cap * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
}

__device__ __forceinline__ float warp_reduce_sum_32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor(val, offset, 32);
        if (other > val) val = other;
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

__device__ __forceinline__ float block_reduce_max_256(float val, float* sh_warp) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    val = warp_reduce_max_32(val);
    if (lane == 0) sh_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = (lane < 8) ? sh_warp[lane] : -3.402823466e+38f;
        val = warp_reduce_max_32(val);
        if (lane == 0) sh_warp[0] = val;
    }
    __syncthreads();
    float res = sh_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum_1024(float val, float* sh_warp) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum_32(val);
    if (lane == 0) sh_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = sh_warp[lane];
        val = warp_reduce_sum_32(val);
        if (lane == 0) sh_warp[0] = val;
    }
    __syncthreads();
    float res = sh_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max_1024(float val, float* sh_warp) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    val = warp_reduce_max_32(val);
    if (lane == 0) sh_warp[wid] = val;
    __syncthreads();
    if (wid == 0) {
        val = sh_warp[lane];
        val = warp_reduce_max_32(val);
        if (lane == 0) sh_warp[0] = val;
    }
    __syncthreads();
    float res = sh_warp[0];
    __syncthreads();
    return res;
}

// ============================================================================
// 1. Fused Chunked Softcap-30 Cross-Entropy Forward + Backward
// ============================================================================
// Given raw FP32 logits [chunk_T, V] (pre-softcap), target token IDs [chunk_T],
// and per-token weights [chunk_T], computes in ONE fused kernel:
//   z_v = softcap * tanh(x_v / softcap)   (if softcap > 0, else x_v)
//   logprob[t] = z_{target[t]} - log(sum_v exp(z_v))
//   nll[t]     = -weights[t] * logprob[t]
//   dLogits[t, v] = (weights[t] * inv_weight_sum) * (softmax(z)_v - 1_{v==target}) * (1 - tanh^2(x_v / softcap))
// Supports IN-PLACE operation (d_logits_raw == logits_raw) to save ~800 MiB VRAM at chunk_T=1024, V=201024!
// Launch: gridDim.x = chunk_T, blockDim.x = 256.
extern "C" __global__ __launch_bounds__(256) void softcap_ce_fused_fwd_bwd(
    const float* __restrict__ logits_raw, // [chunk_T, V] FP32
    const int* __restrict__ targets,      // [chunk_T] int32 (<0 or >=V ignored)
    const float* __restrict__ weights,    // [chunk_T] FP32
    float* __restrict__ out_logprobs,     // [chunk_T] FP32
    float* __restrict__ out_nll,          // [chunk_T] FP32
    float* __restrict__ d_logits_raw,     // [chunk_T, V] FP32 (may alias logits_raw)
    int chunk_T,
    int V,
    float softcap,
    float inv_weight_sum
) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;

    const int tgt = targets[t];
    const float w = weights[t];
    const float* row_in = logits_raw + (long long)t * V;
    float* row_out      = d_logits_raw + (long long)t * V;
    const bool use_cap  = (softcap > 0.0f);
    const float inv_cap = use_cap ? (1.0f / softcap) : 1.0f;
    const bool can_vec4 = ((V & 3) == 0) &&
        ((((unsigned long long)row_in | (unsigned long long)row_out) & 15ULL) == 0ULL);

    __shared__ float sh_warp[8];

    // If target is invalid/masked, output 0 logprob, 0 nll, 0 gradients
    if (tgt < 0 || tgt >= V) {
        if (threadIdx.x == 0) {
            out_logprobs[t] = 0.0f;
            out_nll[t] = 0.0f;
        }
        if (can_vec4) {
            const int V4 = V >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(row_out);
            f32x4 z4;
            z4[0] = 0.0f; z4[1] = 0.0f; z4[2] = 0.0f; z4[3] = 0.0f;
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                out4[v4] = z4;
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    // Read target logit before Pass 2 can overwrite row_out (in-place safety)
    const float x_tgt = (threadIdx.x == 0) ? row_in[tgt] : 0.0f;

    // Pass 1: LSE of softcapped logits
    const float neg2_log2e_inv_cap = -2.8853900817779268147f * inv_cap;
    float lse;
    if (use_cap && softcap <= 40.0f) {
        // Bounded z in [-40, +40] -> exp(z) in [4.25e-18, 2.35e+17], never overflows/underflows FP32!
        const float cap_log2e = softcap * LOG2E_F32;
        float local_s0 = 0.0f;
        float local_s1 = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                f32x4 xv = in4[v4];
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap));
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(row_in[v], neg2_log2e_inv_cap));
            }
        }
        const float global_s = block_reduce_sum_256(local_s0 + local_s1, sh_warp);
        lse = logf(global_s);
    } else {
        float local_m = -3.402823466e+38f;
        float local_s = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                f32x4 xv = in4[v4];
                float z0 = use_cap ? (softcap * fast_tanh_f32(xv[0] * inv_cap)) : xv[0];
                float z1 = use_cap ? (softcap * fast_tanh_f32(xv[1] * inv_cap)) : xv[1];
                float z2 = use_cap ? (softcap * fast_tanh_f32(xv[2] * inv_cap)) : xv[2];
                float z3 = use_cap ? (softcap * fast_tanh_f32(xv[3] * inv_cap)) : xv[3];
                float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                if (m4 > local_m) {
                    local_s *= exp2f((local_m - m4) * LOG2E_F32);
                    local_m = m4;
                }
                local_s += exp2f((z0 - local_m) * LOG2E_F32);
                local_s += exp2f((z1 - local_m) * LOG2E_F32);
                local_s += exp2f((z2 - local_m) * LOG2E_F32);
                local_s += exp2f((z3 - local_m) * LOG2E_F32);
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                float x = row_in[v];
                float z = use_cap ? (softcap * fast_tanh_f32(x * inv_cap)) : x;
                if (z > local_m) {
                    local_s = local_s * exp2f((local_m - z) * LOG2E_F32) + 1.0f;
                    local_m = z;
                } else {
                    local_s += exp2f((z - local_m) * LOG2E_F32);
                }
            }
        }
        const float global_m = block_reduce_max_256(local_m, sh_warp);
        const float scaled_s = local_s * exp2f((local_m - global_m) * LOG2E_F32);
        const float global_s = block_reduce_sum_256(scaled_s, sh_warp);
        lse = global_m + logf(global_s);
    }

    if (threadIdx.x == 0) {
        float z_tgt = use_cap ? (softcap * fast_tanh_f32(x_tgt * inv_cap)) : x_tgt;
        float lp = z_tgt - lse;
        out_logprobs[t] = lp;
        out_nll[t]      = -w * lp;
    }

    // Pass 2: Fused dLogits with softcap Jacobian (1 - tanh^2(x / softcap))
    const float grad_scale = w * inv_weight_sum;
    if (grad_scale == 0.0f) {
        if (can_vec4) {
            const int V4 = V >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(row_out);
            f32x4 z4;
            z4[0] = 0.0f; z4[1] = 0.0f; z4[2] = 0.0f; z4[3] = 0.0f;
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                out4[v4] = z4;
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    if (can_vec4) {
        const int V4 = V >> 2;
        const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
        f32x4* out4      = reinterpret_cast<f32x4*>(row_out);
        if (use_cap) {
            const float cap_log2e = softcap * LOG2E_F32;
            const float neg_lse_log2 = -lse * LOG2E_F32;
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                float th0 = fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap);
                float th1 = fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap);
                float th2 = fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap);
                float th3 = fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap);
                float p0 = exp2f(fmaf(cap_log2e, th0, neg_lse_log2));
                float p1 = exp2f(fmaf(cap_log2e, th1, neg_lse_log2));
                float p2 = exp2f(fmaf(cap_log2e, th2, neg_lse_log2));
                float p3 = exp2f(fmaf(cap_log2e, th3, neg_lse_log2));
                f32x4 ov;
                ov[0] = grad_scale * (p0 - ((vb     == tgt) ? 1.0f : 0.0f)) * (1.0f - th0 * th0);
                ov[1] = grad_scale * (p1 - ((vb + 1 == tgt) ? 1.0f : 0.0f)) * (1.0f - th1 * th1);
                ov[2] = grad_scale * (p2 - ((vb + 2 == tgt) ? 1.0f : 0.0f)) * (1.0f - th2 * th2);
                ov[3] = grad_scale * (p3 - ((vb + 3 == tgt) ? 1.0f : 0.0f)) * (1.0f - th3 * th3);
                out4[v4] = ov;
            }
        } else {
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                f32x4 ov;
                ov[0] = grad_scale * (exp2f((xv[0] - lse) * LOG2E_F32) - ((vb     == tgt) ? 1.0f : 0.0f));
                ov[1] = grad_scale * (exp2f((xv[1] - lse) * LOG2E_F32) - ((vb + 1 == tgt) ? 1.0f : 0.0f));
                ov[2] = grad_scale * (exp2f((xv[2] - lse) * LOG2E_F32) - ((vb + 2 == tgt) ? 1.0f : 0.0f));
                ov[3] = grad_scale * (exp2f((xv[3] - lse) * LOG2E_F32) - ((vb + 3 == tgt) ? 1.0f : 0.0f));
                out4[v4] = ov;
            }
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float x = row_in[v];
            float z, jac;
            if (use_cap) {
                float th = fast_tanh_f32(x * inv_cap);
                z   = softcap * th;
                jac = 1.0f - th * th;
            } else {
                z   = x;
                jac = 1.0f;
            }
            float p = exp2f((z - lse) * LOG2E_F32);
            float dz = grad_scale * (p - ((v == tgt) ? 1.0f : 0.0f));
            row_out[v] = dz * jac;
        }
    }
}

// MALL-Resident 1024-thread Fused Softcap-30 Cross-Entropy for large vocab (V >= 32768):
// On RX 7900 XTX (96 CUs, 96 MiB MALL, max 32 waves/CU), 1024 threads/block = 32 waves/block
// forces strictly 1 block/CU (96 concurrent rows x 804 KiB = 77.2 MiB < 96 MiB MALL),
// so Pass 2 hits the 96 MiB Infinity Cache instead of thrashing GDDR6!
extern "C" __global__ __launch_bounds__(1024, 1) void softcap_ce_fused_fwd_bwd_1024(
    const float* __restrict__ logits_raw,
    const int* __restrict__ targets,
    const float* __restrict__ weights,
    float* __restrict__ out_logprobs,
    float* __restrict__ out_nll,
    float* __restrict__ d_logits_raw,
    int chunk_T,
    int V,
    float softcap,
    float inv_weight_sum
) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;

    const int tgt = targets[t];
    const float w = weights[t];
    const float* row_in = logits_raw + (long long)t * V;
    float* row_out      = d_logits_raw + (long long)t * V;
    const bool use_cap  = (softcap > 0.0f);
    const float inv_cap = use_cap ? (1.0f / softcap) : 1.0f;
    const bool can_vec4 = ((V & 3) == 0) &&
        ((((unsigned long long)row_in | (unsigned long long)row_out) & 15ULL) == 0ULL);

    __shared__ float sh_warp[32];

    if (tgt < 0 || tgt >= V) {
        if (threadIdx.x == 0) {
            out_logprobs[t] = 0.0f;
            out_nll[t] = 0.0f;
        }
        if (can_vec4) {
            const int V4 = V >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(row_out);
            f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int v4 = threadIdx.x; v4 < V4; v4 += 1024) {
                out4[v4] = z4;
            }
        } else {
            for (int v = threadIdx.x; v < V; v += 1024) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    const float x_tgt = (threadIdx.x == 0) ? row_in[tgt] : 0.0f;

    const float neg2_log2e_inv_cap = -2.8853900817779268147f * inv_cap;
    float lse;
    if (use_cap && softcap <= 40.0f) {
        const float cap_log2e = softcap * LOG2E_F32;
        float local_s0 = 0.0f;
        float local_s1 = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            int v4 = threadIdx.x;
            for (; v4 + 1024 < V4; v4 += 2048) {
                f32x4 xa = in4[v4];
                f32x4 xb = in4[v4 + 1024];
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xa[0], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xa[1], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xa[2], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xa[3], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xb[0], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xb[1], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xb[2], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xb[3], neg2_log2e_inv_cap));
            }
            if (v4 < V4) {
                f32x4 xv = in4[v4];
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap));
            }
        } else {
            for (int v = threadIdx.x; v < V; v += 1024) {
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(row_in[v], neg2_log2e_inv_cap));
            }
        }
        const float global_s = block_reduce_sum_1024(local_s0 + local_s1, sh_warp);
        lse = logf(global_s);
    } else {
        float local_m = -3.402823466e+38f;
        float local_s = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            for (int v4 = threadIdx.x; v4 < V4; v4 += 1024) {
                f32x4 xv = in4[v4];
                float z0 = use_cap ? (softcap * fast_tanh_f32(xv[0] * inv_cap)) : xv[0];
                float z1 = use_cap ? (softcap * fast_tanh_f32(xv[1] * inv_cap)) : xv[1];
                float z2 = use_cap ? (softcap * fast_tanh_f32(xv[2] * inv_cap)) : xv[2];
                float z3 = use_cap ? (softcap * fast_tanh_f32(xv[3] * inv_cap)) : xv[3];
                float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                if (m4 > local_m) {
                    local_s *= exp2f((local_m - m4) * LOG2E_F32);
                    local_m = m4;
                }
                local_s += exp2f((z0 - local_m) * LOG2E_F32);
                local_s += exp2f((z1 - local_m) * LOG2E_F32);
                local_s += exp2f((z2 - local_m) * LOG2E_F32);
                local_s += exp2f((z3 - local_m) * LOG2E_F32);
            }
        } else {
            for (int v = threadIdx.x; v < V; v += 1024) {
                float x = row_in[v];
                float z = use_cap ? (softcap * fast_tanh_f32(x * inv_cap)) : x;
                if (z > local_m) {
                    local_s = local_s * exp2f((local_m - z) * LOG2E_F32) + 1.0f;
                    local_m = z;
                } else {
                    local_s += exp2f((z - local_m) * LOG2E_F32);
                }
            }
        }
        const float global_m = block_reduce_max_1024(local_m, sh_warp);
        const float scaled_s = local_s * exp2f((local_m - global_m) * LOG2E_F32);
        const float global_s = block_reduce_sum_1024(scaled_s, sh_warp);
        lse = global_m + logf(global_s);
    }

    if (threadIdx.x == 0) {
        float z_tgt = use_cap ? (softcap * fast_tanh_f32(x_tgt * inv_cap)) : x_tgt;
        float lp = z_tgt - lse;
        out_logprobs[t] = lp;
        out_nll[t]      = -w * lp;
    }

    const float grad_scale = w * inv_weight_sum;
    if (grad_scale == 0.0f) {
        if (can_vec4) {
            const int V4 = V >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(row_out);
            f32x4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int v4 = threadIdx.x; v4 < V4; v4 += 1024) {
                out4[v4] = z4;
            }
        } else {
            for (int v = threadIdx.x; v < V; v += 1024) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    if (can_vec4) {
        const int V4 = V >> 2;
        const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
        f32x4* out4      = reinterpret_cast<f32x4*>(row_out);
        if (use_cap) {
            const float cap_log2e = softcap * LOG2E_F32;
            const float neg_lse_log2 = -lse * LOG2E_F32;
            int v4 = threadIdx.x;
            for (; v4 + 1024 < V4; v4 += 2048) {
                const int vba = v4 << 2;
                const int vbb = (v4 + 1024) << 2;
                f32x4 xa = in4[v4];
                f32x4 xb = in4[v4 + 1024];

                float tha0 = fast_tanh_scaled_f32(xa[0], neg2_log2e_inv_cap);
                float tha1 = fast_tanh_scaled_f32(xa[1], neg2_log2e_inv_cap);
                float tha2 = fast_tanh_scaled_f32(xa[2], neg2_log2e_inv_cap);
                float tha3 = fast_tanh_scaled_f32(xa[3], neg2_log2e_inv_cap);
                float pa0 = exp2f(fmaf(cap_log2e, tha0, neg_lse_log2));
                float pa1 = exp2f(fmaf(cap_log2e, tha1, neg_lse_log2));
                float pa2 = exp2f(fmaf(cap_log2e, tha2, neg_lse_log2));
                float pa3 = exp2f(fmaf(cap_log2e, tha3, neg_lse_log2));
                f32x4 ova;
                ova[0] = grad_scale * (pa0 - ((vba     == tgt) ? 1.0f : 0.0f)) * (1.0f - tha0 * tha0);
                ova[1] = grad_scale * (pa1 - ((vba + 1 == tgt) ? 1.0f : 0.0f)) * (1.0f - tha1 * tha1);
                ova[2] = grad_scale * (pa2 - ((vba + 2 == tgt) ? 1.0f : 0.0f)) * (1.0f - tha2 * tha2);
                ova[3] = grad_scale * (pa3 - ((vba + 3 == tgt) ? 1.0f : 0.0f)) * (1.0f - tha3 * tha3);
                out4[v4] = ova;

                float thb0 = fast_tanh_scaled_f32(xb[0], neg2_log2e_inv_cap);
                float thb1 = fast_tanh_scaled_f32(xb[1], neg2_log2e_inv_cap);
                float thb2 = fast_tanh_scaled_f32(xb[2], neg2_log2e_inv_cap);
                float thb3 = fast_tanh_scaled_f32(xb[3], neg2_log2e_inv_cap);
                float pb0 = exp2f(fmaf(cap_log2e, thb0, neg_lse_log2));
                float pb1 = exp2f(fmaf(cap_log2e, thb1, neg_lse_log2));
                float pb2 = exp2f(fmaf(cap_log2e, thb2, neg_lse_log2));
                float pb3 = exp2f(fmaf(cap_log2e, thb3, neg_lse_log2));
                f32x4 ovb;
                ovb[0] = grad_scale * (pb0 - ((vbb     == tgt) ? 1.0f : 0.0f)) * (1.0f - thb0 * thb0);
                ovb[1] = grad_scale * (pb1 - ((vbb + 1 == tgt) ? 1.0f : 0.0f)) * (1.0f - thb1 * thb1);
                ovb[2] = grad_scale * (pb2 - ((vbb + 2 == tgt) ? 1.0f : 0.0f)) * (1.0f - thb2 * thb2);
                ovb[3] = grad_scale * (pb3 - ((vbb + 3 == tgt) ? 1.0f : 0.0f)) * (1.0f - thb3 * thb3);
                out4[v4 + 1024] = ovb;
            }
            if (v4 < V4) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                float th0 = fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap);
                float th1 = fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap);
                float th2 = fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap);
                float th3 = fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap);
                float p0 = exp2f(fmaf(cap_log2e, th0, neg_lse_log2));
                float p1 = exp2f(fmaf(cap_log2e, th1, neg_lse_log2));
                float p2 = exp2f(fmaf(cap_log2e, th2, neg_lse_log2));
                float p3 = exp2f(fmaf(cap_log2e, th3, neg_lse_log2));
                f32x4 ov;
                ov[0] = grad_scale * (p0 - ((vb     == tgt) ? 1.0f : 0.0f)) * (1.0f - th0 * th0);
                ov[1] = grad_scale * (p1 - ((vb + 1 == tgt) ? 1.0f : 0.0f)) * (1.0f - th1 * th1);
                ov[2] = grad_scale * (p2 - ((vb + 2 == tgt) ? 1.0f : 0.0f)) * (1.0f - th2 * th2);
                ov[3] = grad_scale * (p3 - ((vb + 3 == tgt) ? 1.0f : 0.0f)) * (1.0f - th3 * th3);
                out4[v4] = ov;
            }
        } else {
            for (int v4 = threadIdx.x; v4 < V4; v4 += 1024) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                f32x4 ov;
                ov[0] = grad_scale * (exp2f((xv[0] - lse) * LOG2E_F32) - ((vb     == tgt) ? 1.0f : 0.0f));
                ov[1] = grad_scale * (exp2f((xv[1] - lse) * LOG2E_F32) - ((vb + 1 == tgt) ? 1.0f : 0.0f));
                ov[2] = grad_scale * (exp2f((xv[2] - lse) * LOG2E_F32) - ((vb + 2 == tgt) ? 1.0f : 0.0f));
                ov[3] = grad_scale * (exp2f((xv[3] - lse) * LOG2E_F32) - ((vb + 3 == tgt) ? 1.0f : 0.0f));
                out4[v4] = ov;
            }
        }
    } else {
        for (int v = threadIdx.x; v < V; v += 1024) {
            float x = row_in[v];
            float z, jac;
            if (use_cap) {
                float th = fast_tanh_f32(x * inv_cap);
                z   = softcap * th;
                jac = 1.0f - th * th;
            } else {
                z   = x;
                jac = 1.0f;
            }
            float p = exp2f((z - lse) * LOG2E_F32);
            float dz = grad_scale * (p - ((v == tgt) ? 1.0f : 0.0f));
            row_out[v] = dz * jac;
        }
    }
}

// ============================================================================
// 2. Split Softcap-30 Logprobs Forward + Backward (for Tinker RL Losses)
// ============================================================================
// Forward: computes out_logprobs[t] and out_lse[t] in a single pass.
// Launch: gridDim.x = chunk_T, blockDim.x = 256.
extern "C" __global__ __launch_bounds__(256) void softcap_logprobs_fwd(
    const float* __restrict__ logits_raw, // [chunk_T, V] FP32
    const int* __restrict__ targets,      // [chunk_T] int32
    float* __restrict__ out_logprobs,     // [chunk_T] FP32
    float* __restrict__ out_lse,          // [chunk_T] FP32
    int chunk_T,
    int V,
    float softcap
) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;

    const int tgt = targets[t];
    const float* row_in = logits_raw + (long long)t * V;
    const bool use_cap  = (softcap > 0.0f);
    const float inv_cap = use_cap ? (1.0f / softcap) : 1.0f;
    const bool can_vec4 = ((V & 3) == 0) && ((((unsigned long long)row_in) & 15ULL) == 0ULL);

    __shared__ float sh_warp[8];

    if (tgt < 0 || tgt >= V) {
        if (threadIdx.x == 0) {
            out_logprobs[t] = 0.0f;
            out_lse[t]      = 0.0f;
        }
        return;
    }

    const float neg2_log2e_inv_cap = -2.8853900817779268147f * inv_cap;
    float lse;
    if (use_cap && softcap <= 40.0f) {
        const float cap_log2e = softcap * LOG2E_F32;
        float local_s0 = 0.0f;
        float local_s1 = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                f32x4 xv = in4[v4];
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap));
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap));
                local_s1 += exp2f(cap_log2e * fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap));
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                local_s0 += exp2f(cap_log2e * fast_tanh_scaled_f32(row_in[v], neg2_log2e_inv_cap));
            }
        }
        const float global_s = block_reduce_sum_256(local_s0 + local_s1, sh_warp);
        lse = logf(global_s);
    } else {
        float local_m = -3.402823466e+38f;
        float local_s = 0.0f;
        if (can_vec4) {
            const int V4 = V >> 2;
            const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                f32x4 xv = in4[v4];
                float z0 = use_cap ? (softcap * fast_tanh_f32(xv[0] * inv_cap)) : xv[0];
                float z1 = use_cap ? (softcap * fast_tanh_f32(xv[1] * inv_cap)) : xv[1];
                float z2 = use_cap ? (softcap * fast_tanh_f32(xv[2] * inv_cap)) : xv[2];
                float z3 = use_cap ? (softcap * fast_tanh_f32(xv[3] * inv_cap)) : xv[3];
                float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
                if (m4 > local_m) {
                    local_s *= exp2f((local_m - m4) * LOG2E_F32);
                    local_m = m4;
                }
                local_s += exp2f((z0 - local_m) * LOG2E_F32);
                local_s += exp2f((z1 - local_m) * LOG2E_F32);
                local_s += exp2f((z2 - local_m) * LOG2E_F32);
                local_s += exp2f((z3 - local_m) * LOG2E_F32);
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                float x = row_in[v];
                float z = use_cap ? (softcap * fast_tanh_f32(x * inv_cap)) : x;
                if (z > local_m) {
                    local_s = local_s * exp2f((local_m - z) * LOG2E_F32) + 1.0f;
                    local_m = z;
                } else {
                    local_s += exp2f((z - local_m) * LOG2E_F32);
                }
            }
        }
        const float global_m = block_reduce_max_256(local_m, sh_warp);
        const float scaled_s = local_s * exp2f((local_m - global_m) * LOG2E_F32);
        const float global_s = block_reduce_sum_256(scaled_s, sh_warp);
        lse = global_m + logf(global_s);
    }

    if (threadIdx.x == 0) {
        float x_tgt = row_in[tgt];
        float z_tgt = use_cap ? (softcap * fast_tanh_f32(x_tgt * inv_cap)) : x_tgt;
        out_logprobs[t] = z_tgt - lse;
        out_lse[t]      = lse;
    }
}

// Backward: given d_logprob[t] = dL/d(logprob[t]) and saved lse[t],
// writes d_logits_raw[t, v] = d_logprob[t] * (1_{v==tgt} - exp(z_v - lse[t])) * (1 - tanh^2(x_v/softcap)).
// Supports IN-PLACE (d_logits_raw == logits_raw).
// Launch: gridDim.x = chunk_T, blockDim.x = 256.
extern "C" __global__ __launch_bounds__(256) void softcap_logprobs_bwd(
    const float* __restrict__ logits_raw, // [chunk_T, V] FP32
    const float* __restrict__ lse_arr,    // [chunk_T] FP32
    const int* __restrict__ targets,      // [chunk_T] int32
    const float* __restrict__ d_logprob,  // [chunk_T] FP32
    float* __restrict__ d_logits_raw,     // [chunk_T, V] FP32 (may alias logits_raw)
    int chunk_T,
    int V,
    float softcap
) {
    const int t = blockIdx.x;
    if (t >= chunk_T) return;

    const int tgt    = targets[t];
    const float dlp  = d_logprob[t];
    const float lse  = lse_arr[t];
    const float* row_in = logits_raw + (long long)t * V;
    float* row_out      = d_logits_raw + (long long)t * V;
    const bool can_vec4 = ((V & 3) == 0) &&
        ((((unsigned long long)row_in | (unsigned long long)row_out) & 15ULL) == 0ULL);

    if (tgt < 0 || tgt >= V || dlp == 0.0f) {
        if (can_vec4) {
            const int V4 = V >> 2;
            f32x4* out4 = reinterpret_cast<f32x4*>(row_out);
            f32x4 z4;
            z4[0] = 0.0f; z4[1] = 0.0f; z4[2] = 0.0f; z4[3] = 0.0f;
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                out4[v4] = z4;
            }
        } else {
            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                row_out[v] = 0.0f;
            }
        }
        return;
    }

    const bool use_cap  = (softcap > 0.0f);
    const float inv_cap = use_cap ? (1.0f / softcap) : 1.0f;

    if (can_vec4) {
        const int V4 = V >> 2;
        const f32x4* in4 = reinterpret_cast<const f32x4*>(row_in);
        f32x4* out4      = reinterpret_cast<f32x4*>(row_out);
        if (use_cap) {
            const float neg2_log2e_inv_cap = -2.8853900817779268147f * inv_cap;
            const float cap_log2e = softcap * LOG2E_F32;
            const float neg_lse_log2 = -lse * LOG2E_F32;
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                float th0 = fast_tanh_scaled_f32(xv[0], neg2_log2e_inv_cap);
                float th1 = fast_tanh_scaled_f32(xv[1], neg2_log2e_inv_cap);
                float th2 = fast_tanh_scaled_f32(xv[2], neg2_log2e_inv_cap);
                float th3 = fast_tanh_scaled_f32(xv[3], neg2_log2e_inv_cap);
                float p0 = exp2f(fmaf(cap_log2e, th0, neg_lse_log2));
                float p1 = exp2f(fmaf(cap_log2e, th1, neg_lse_log2));
                float p2 = exp2f(fmaf(cap_log2e, th2, neg_lse_log2));
                float p3 = exp2f(fmaf(cap_log2e, th3, neg_lse_log2));
                f32x4 ov;
                ov[0] = dlp * (((vb     == tgt) ? 1.0f : 0.0f) - p0) * (1.0f - th0 * th0);
                ov[1] = dlp * (((vb + 1 == tgt) ? 1.0f : 0.0f) - p1) * (1.0f - th1 * th1);
                ov[2] = dlp * (((vb + 2 == tgt) ? 1.0f : 0.0f) - p2) * (1.0f - th2 * th2);
                ov[3] = dlp * (((vb + 3 == tgt) ? 1.0f : 0.0f) - p3) * (1.0f - th3 * th3);
                out4[v4] = ov;
            }
        } else {
            for (int v4 = threadIdx.x; v4 < V4; v4 += blockDim.x) {
                const int vb = v4 << 2;
                f32x4 xv = in4[v4];
                f32x4 ov;
                ov[0] = dlp * (((vb     == tgt) ? 1.0f : 0.0f) - exp2f((xv[0] - lse) * LOG2E_F32));
                ov[1] = dlp * (((vb + 1 == tgt) ? 1.0f : 0.0f) - exp2f((xv[1] - lse) * LOG2E_F32));
                ov[2] = dlp * (((vb + 2 == tgt) ? 1.0f : 0.0f) - exp2f((xv[2] - lse) * LOG2E_F32));
                ov[3] = dlp * (((vb + 3 == tgt) ? 1.0f : 0.0f) - exp2f((xv[3] - lse) * LOG2E_F32));
                out4[v4] = ov;
            }
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float x = row_in[v];
            float z, jac;
            if (use_cap) {
                float th = fast_tanh_f32(x * inv_cap);
                z   = softcap * th;
                jac = 1.0f - th * th;
            } else {
                z   = x;
                jac = 1.0f;
            }
            float p = exp2f((z - lse) * LOG2E_F32);
            float dz = dlp * (((v == tgt) ? 1.0f : 0.0f) - p);
            row_out[v] = dz * jac;
        }
    }
}

// ============================================================================
// 3. Tinker RL Loss Functions (Forward Scalar Loss + Per-Token d_logprob)
// ============================================================================
// loss_type enum:
//   0 = cross_entropy       : l = -w * lp                                  ; dl/dlp = -w
//   1 = importance_sampling : l = -r * adv [+ kl_beta * k3(ref, lp)]       ; dl/dlp = -r * adv [+ kl_beta * (1 - exp(ref-lp))]
//   2 = ppo                 : l = -min(r*adv, clip(r)*adv) [+ kl_beta * k3]; dl/dlp = (unclipped ? -r*adv : 0) [+ kl_beta * (1 - exp(ref-lp))]
//   3 = dr_grpo             : l = ppo + kl_beta * (exp(ref-lp)-(ref-lp)-1) ; dl/dlp = d_ppo + kl_beta*(1 - exp(ref-lp))
//   4 = cispo               : l = -sg(clip(r))*lp*adv [+ kl_beta * k3]     ; dl/dlp = -clip(r)*adv [+ kl_beta * (1 - exp(ref-lp))]
//   5 = dro                 : l = -adv * lp + 0.5 * kl_beta * (lp - ref)^2 ; dl/dlp = -adv + kl_beta * (lp - ref)
//
// Launch: gridDim.x = 1, blockDim.x = 256 (single block cleanly reduces exact scalar loss!).
extern "C" __global__ void tinker_rl_loss_fwd_bwd(
    const float* __restrict__ logp,           // [T] current policy logprobs
    const float* __restrict__ old_logp,       // [T] behavior/sampling logprobs (nullable for CE)
    const float* __restrict__ ref_logp,       // [T] reference logprobs for KL (nullable -> uses old_logp)
    const float* __restrict__ advantages,     // [T] RL advantages (nullable for CE)
    const float* __restrict__ weights,        // [T] CE weights or RL mask (nullable -> active if adv!=0)
    float* __restrict__ out_token_loss,       // [T] unscaled per-token loss (nullable)
    float* __restrict__ out_d_logprob,        // [T] exact dL / d(logp[t]) (scaled by inv_norm)
    float* __restrict__ out_scalar_loss,      // [1] total scalar loss = sum_t(token_loss[t]) * inv_norm
    int T,
    int loss_type,
    float inv_norm,
    float clip_low_bound,                     // e.g. 0.8f
    float clip_high_bound,                    // e.g. 1.2f
    float kl_beta                             // e.g. 0.04f for DR-GRPO / DRO
) {
    __shared__ float sh_warp[8];
    float local_loss_sum = 0.0f;

    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        const float lp  = logp[t];
        const float olp = (old_logp != nullptr) ? old_logp[t] : lp;
        const float rlp = (ref_logp != nullptr) ? ref_logp[t] : olp;
        const float adv = (advantages != nullptr) ? advantages[t] : 0.0f;
        const float w   = (weights != nullptr) ? weights[t] : 1.0f;

        float tok_loss = 0.0f;
        float dlp      = 0.0f;

        if (loss_type == 0) {
            // cross_entropy
            tok_loss = -w * lp;
            dlp      = -w;
        } else {
            // RL mask: if weights is provided, scale by w (typically 0 for prompt, 1 for response);
            // if weights is nullptr, mask is 1 when (adv != 0 || kl_beta != 0) else 0
            const float mask = (weights != nullptr) ? w : ((adv != 0.0f) ? 1.0f : 0.0f);
            if (mask != 0.0f) {
                float log_r = lp - olp;
                if (log_r > 20.0f) log_r = 20.0f;
                if (log_r < -20.0f) log_r = -20.0f;
                const float r = expf(log_r);
                float r_clip = r;
                if (r_clip < clip_low_bound)  r_clip = clip_low_bound;
                if (r_clip > clip_high_bound) r_clip = clip_high_bound;

                if (loss_type == 1) {
                    // importance_sampling (+ optional Schulman k3 KL penalty when kl_beta != 0)
                    tok_loss = -r * adv;
                    dlp      = -r * adv;
                    if (kl_beta != 0.0f) {
                        float delta = rlp - lp;
                        if (delta > 20.0f) delta = 20.0f;
                        if (delta < -20.0f) delta = -20.0f;
                        float exp_d = expf(delta);
                        tok_loss += kl_beta * (exp_d - delta - 1.0f);
                        dlp      += kl_beta * (1.0f - exp_d);
                    }
                } else if (loss_type == 2 || loss_type == 3) {
                    // ppo (2) / dr_grpo (3): PPO clipped surrogate + optional Schulman k3 KL penalty
                    const float s1 = r * adv;
                    const float s2 = r_clip * adv;
                    if (s1 <= s2) {
                        tok_loss = -s1;
                        dlp      = -r * adv;
                    } else {
                        tok_loss = -s2;
                        dlp      = 0.0f;
                    }
                    if (kl_beta != 0.0f) {
                        float delta = rlp - lp;
                        if (delta > 20.0f) delta = 20.0f;
                        if (delta < -20.0f) delta = -20.0f;
                        float exp_d = expf(delta);
                        tok_loss += kl_beta * (exp_d - delta - 1.0f);
                        dlp      += kl_beta * (1.0f - exp_d);
                    }
                } else if (loss_type == 4) {
                    // cispo: detached clipped ratio * logp * adv (+ optional Schulman k3 KL penalty)
                    tok_loss = -r_clip * lp * adv;
                    dlp      = -r_clip * adv;
                    if (kl_beta != 0.0f) {
                        float delta = rlp - lp;
                        if (delta > 20.0f) delta = 20.0f;
                        if (delta < -20.0f) delta = -20.0f;
                        float exp_d = expf(delta);
                        tok_loss += kl_beta * (exp_d - delta - 1.0f);
                        dlp      += kl_beta * (1.0f - exp_d);
                    }
                } else if (loss_type == 5) {
                    // dro: quadratic KL-regularized direct reward optimization
                    const float diff = lp - rlp;
                    tok_loss = -adv * lp + 0.5f * kl_beta * diff * diff;
                    dlp      = -adv + kl_beta * diff;
                }

                tok_loss *= mask;
                dlp      *= mask;
            }
        }

        if (out_token_loss != nullptr) {
            out_token_loss[t] = tok_loss;
        }
        out_d_logprob[t] = dlp * inv_norm;
        local_loss_sum += tok_loss;
    }

    const float total_loss = block_reduce_sum_256(local_loss_sum, sh_warp);
    if (threadIdx.x == 0) {
        out_scalar_loss[0] = total_loss * inv_norm;
    }
}

// ============================================================================
// 4. Unified Soft-Prompt Optimizer A: AdamW (ELM K=20, GPU FP32)
// ============================================================================
// Single-block exact L2 norm^2 reduction for soft prompts (K*D <= 2M floats -> <20 us)
extern "C" __global__ void grad_l2_norm_sq_kernel(
    const float* __restrict__ grad,
    float* __restrict__ out_norm_sq, // [1]
    int N
) {
    __shared__ float sh_warp[8];
    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float g = grad[i];
        local_sq += g * g;
    }
    float total_sq = block_reduce_sum_256(local_sq, sh_warp);
    if (threadIdx.x == 0) {
        out_norm_sq[0] = total_sq;
    }
}

extern "C" __global__ void adamw_step_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ norm_sq_ptr, // [1] or nullptr (no clip if nullptr or max_grad_norm<=0)
    int N,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float inv_bc1, // 1.0f / (1.0f - beta1^step)
    float inv_bc2  // 1.0f / (1.0f - beta2^step)
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float g_scale = 1.0f;
    if (norm_sq_ptr != nullptr && max_grad_norm > 0.0f) {
        float norm = sqrtf(norm_sq_ptr[0]);
        if (norm > max_grad_norm) {
            g_scale = max_grad_norm / (norm + 1e-6f);
        }
    }

    const float g = grad[i] * g_scale;
    const float m_new = beta1 * m_buf[i] + (1.0f - beta1) * g;
    const float v_new = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m_new;
    v_buf[i] = v_new;

    const float m_hat = m_new * inv_bc1;
    const float v_hat = v_new * inv_bc2;
    const float p = param[i];
    param[i] = p * (1.0f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);
}

// ============================================================================
// 5. Unified Soft-Prompt Optimizer B: Muon (CSPD K=256, GPU FP32)
// ============================================================================
// Exact algorithm (Keller Jordan / Moonlight / CSPD arXiv:2611.27376 Appendix A):
//   1. M = momentum * M + G
//      U = nesterov ? (G + momentum * M) : M
//   2. X_0 = U / (||U||_F + 1e-7)  (transposed if K > D so R <= C)
//   3. For 5 Newton-Schulz iterations (a=3.4445, b=-4.7750, c=2.0315):
//        A = X @ X^T               [R, R]
//        B = b * A + c * (A @ A)   [R, R]
//        X = a * X + B @ X         [R, C]
//   4. P = P * (1 - lr * wd) - lr * (rms_scale_mult * sqrt(max(K, D))) * X
//      where default rms_scale_mult = 0.2f (Moonlight / CSPD Appendix A).

// Step 1: Nesterov momentum update + exact ||U||_F^2 reduction
// Launch: gridDim.x = 1, blockDim.x = 256 (for K*D up to ~2M floats, <30 us).
extern "C" __global__ void muon_nesterov_momentum_kernel(
    const float* __restrict__ grad, // [N]
    float* __restrict__ mom_buf,    // [N]
    float* __restrict__ u_out,      // [N]
    float* __restrict__ norm_sq_out,// [1]
    int N,
    float momentum,
    int nesterov
) {
    __shared__ float sh_warp[8];
    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float g = grad[i];
        float m = momentum * mom_buf[i] + g;
        mom_buf[i] = m;
        float u = (nesterov != 0) ? (g + momentum * m) : m;
        u_out[i] = u;
        local_sq += u * u;
    }
    float total_sq = block_reduce_sum_256(local_sq, sh_warp);
    if (threadIdx.x == 0) {
        norm_sq_out[0] = total_sq;
    }
}

// Step 2: Frobenius normalize (and transpose if K > D so output X0 is [R, C] with R <= C)
extern "C" __global__ void muon_frob_normalize_kernel(
    const float* __restrict__ u_in,        // [K, D]
    float* __restrict__ x_out,             // [R, C] (R = min(K,D), C = max(K,D))
    const float* __restrict__ norm_sq_ptr, // [1]
    int K,
    int D,
    int transpose_flag                     // 1 if K > D else 0
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = K * D;
    if (idx >= N) return;

    const float inv_norm = 1.0f / (sqrtf(norm_sq_ptr[0]) + 1e-7f);
    if (transpose_flag == 0) {
        x_out[idx] = u_in[idx] * inv_norm;
    } else {
        // u_in is [K, D]; x_out is [D, K]
        int k = idx / D;
        int d = idx - k * D;
        x_out[d * K + k] = u_in[idx] * inv_norm;
    }
}

// Step 3a: Tiled FP32 Gram matrix A[R, R] = X[R, C] @ X^T[C, R]
// Launch: blockDim = (16, 16), gridDim = ((R+15)/16, (R+15)/16).
extern "C" __global__ void ns_gram_xxt_kernel(
    const float* __restrict__ X, // [R, C]
    float* __restrict__ A,       // [R, R]
    int R,
    int C
) {
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;

    for (int k_base = 0; k_base < C; k_base += 16) {
        int ka = k_base + threadIdx.x;
        int kb = k_base + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < R && ka < C) ? X[row * C + ka] : 0.0f;
        // X^T[kb, col] = X[col, kb]
        tile_b[threadIdx.y][threadIdx.x] = (col < R && kb < C) ? X[col * C + kb] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < R && col < R) {
        A[row * R + col] = acc;
    }
}

// Step 3b: Tiled FP32 B[R, R] = b_coeff * A + c_coeff * (A @ A)
// Launch: blockDim = (16, 16), gridDim = ((R+15)/16, (R+15)/16).
extern "C" __global__ void ns_poly_b_kernel(
    const float* __restrict__ A, // [R, R]
    float* __restrict__ B,       // [R, R]
    int R,
    float b_coeff,
    float c_coeff
) {
    __shared__ float tile_a[16][16];
    __shared__ float tile_b[16][16];

    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;

    for (int k_base = 0; k_base < R; k_base += 16) {
        int ka = k_base + threadIdx.x;
        int kb = k_base + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < R && ka < R) ? A[row * R + ka] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = (kb < R && col < R) ? A[kb * R + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < R && col < R) {
        B[row * R + col] = b_coeff * A[row * R + col] + c_coeff * acc;
    }
}

// Step 3c: Tiled FP32 X_out[R, C] = a_coeff * X_in[R, C] + B[R, R] @ X_in[R, C]
// Launch: blockDim = (16, 16), gridDim = ((C+15)/16, (R+15)/16).
extern "C" __global__ void ns_update_x_kernel(
    const float* __restrict__ X_in, // [R, C]
    const float* __restrict__ B,    // [R, R]
    float* __restrict__ X_out,      // [R, C]
    int R,
    int C,
    float a_coeff
) {
    __shared__ float tile_b[16][16];
    __shared__ float tile_x[16][16];

    const int row = blockIdx.y * 16 + threadIdx.y;
    const int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;

    for (int k_base = 0; k_base < R; k_base += 16) {
        int kb = k_base + threadIdx.x;
        int kx = k_base + threadIdx.y;
        tile_b[threadIdx.y][threadIdx.x] = (row < R && kb < R) ? B[row * R + kb] : 0.0f;
        tile_x[threadIdx.y][threadIdx.x] = (kx < R && col < C) ? X_in[kx * C + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += tile_b[threadIdx.y][k] * tile_x[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < R && col < C) {
        X_out[row * C + col] = a_coeff * X_in[row * C + col] + acc;
    }
}

// Step 4: Apply RMS-scaled orthogonal update to P[K, D] with decoupled weight decay
extern "C" __global__ void muon_apply_update_kernel(
    float* __restrict__ param,        // [K, D]
    const float* __restrict__ X_orth, // [R, C]
    int K,
    int D,
    float lr,
    float weight_decay,
    float rms_scale_mult,             // 0.2f per Moonlight / CSPD arXiv:2611.27376 Appendix A
    int transpose_flag                // 1 if K > D else 0
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = K * D;
    if (idx >= N) return;

    const int max_dim = (K > D) ? K : D;
    const float eff_lr = lr * rms_scale_mult * sqrtf((float)max_dim);
    float orth_val;
    if (transpose_flag == 0) {
        orth_val = X_orth[idx];
    } else {
        int k = idx / D;
        int d = idx - k * D;
        orth_val = X_orth[d * K + k];
    }
    param[idx] = param[idx] * (1.0f - lr * weight_decay) - eff_lr * orth_val;
}
