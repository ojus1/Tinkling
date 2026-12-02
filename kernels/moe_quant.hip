// Self-contained HIP kernels for Inkling-2-Mini MoE quantization (NVFP4 & MXFP8),
// Top-K Sigmoid Router (fwd + bwd), Chunked MoE Gather/Scatter (fwd + bwd),
// and Softcapped SwiGLU (fwd + bwd).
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

// NVFP4 E2M1 4-bit nibble -> FP32 exact value
__device__ __forceinline__ float e2m1_to_f32(unsigned char nibble) {
    const unsigned char mag = nibble & 0x07u;
    float val;
    switch (mag) {
        case 0: val = 0.0f; break;
        case 1: val = 0.5f; break;
        case 2: val = 1.0f; break;
        case 3: val = 1.5f; break;
        case 4: val = 2.0f; break;
        case 5: val = 3.0f; break;
        case 6: val = 4.0f; break;
        default: val = 6.0f; break;
    }
    return (nibble & 0x08u) ? -val : val;
}

// FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa; no inf; 0x7F/0xFF = NaN) -> FP32
__device__ __forceinline__ float f8_e4m3fn_to_f32(unsigned char b) {
    unsigned int sign = ((unsigned int)b >> 7) & 1u;
    unsigned int exp  = ((unsigned int)b >> 3) & 0x0Fu;
    unsigned int man  = ((unsigned int)b) & 0x07u;
    if (exp == 0u) {
        if (man == 0u) {
            return __uint_as_float(sign << 31);
        }
        float v = (float)man * (1.0f / 512.0f); // man * 2^-9
        return sign ? -v : v;
    }
    if (exp == 15u && man == 7u) {
        return __uint_as_float(0x7FC00000u);
    }
    unsigned int f_bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
    return __uint_as_float(f_bits);
}

// OCP MX UE8M0 (unsigned 8-bit exponent-only, bias=127) -> FP32 = 2^(u - 127)
__device__ __forceinline__ float ue8m0_to_f32(unsigned char u) {
    if (u == 255u) {
        return __uint_as_float(0x7FC00000u); // NaN per OCP MX spec
    }
    if (u == 0u) {
        return __uint_as_float(0x00400000u); // 2^-127 (FP32 subnormal)
    }
    return __uint_as_float(((unsigned int)u) << 23);
}

// Wave32 warp reductions (gfx1100 native wave size = 32)
__device__ __forceinline__ float warp_reduce_sum_32(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, 32);
    }
    return val;
}

__device__ __forceinline__ void warp_reduce_max_idx_32(float& val, int& idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_xor(val, offset, 32);
        int   other_idx = __shfl_xor(idx, offset, 32);
        if (other_val > val || (other_val == val && other_idx < idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// ============================================================================
// 1. NVFP4 (E2M1, block [1, 16], F8_E4M3FN block scale, amax_denominator) -> BF16
// ============================================================================
// packed:       [num_experts, rows, cols / 2]  uint8 (low nibble = even col, high = odd col)
// block_scales: [num_experts, rows, cols / 16] uint8 (F8_E4M3FN)
// expert_amax:  [num_experts]                  fp32  (nullable; outer_scale = amax[e] / denom)
// out_bf16:     [num_experts, rows, cols]      bf16
extern "C" __global__ void dequant_nvfp4_to_bf16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ block_scales,
    const float* __restrict__ expert_amax,
    float outer_scale_denominator,
    unsigned short* __restrict__ out_bf16,
    int num_experts,
    int rows,
    int cols
) {
    const int blocks_per_row = cols >> 4; // cols / 16
    const long long total_blocks = (long long)num_experts * (long long)rows * (long long)blocks_per_row;
    const long long blk_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (blk_idx >= total_blocks) return;

    const long long row_blocks = (long long)rows * (long long)blocks_per_row;
    const int e = (int)(blk_idx / row_blocks);

    const float b_scale = f8_e4m3fn_to_f32(block_scales[blk_idx]);
    const float o_scale = (expert_amax != nullptr) ? (expert_amax[e] / outer_scale_denominator) : 1.0f;
    const float scale = b_scale * o_scale;

    const unsigned char* p_in = packed + (blk_idx << 3);     // 8 packed bytes = 16 elements
    unsigned short* p_out = out_bf16 + (blk_idx << 4);       // 16 BF16 elements

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned char byte = p_in[i];
        float v0 = e2m1_to_f32(byte & 0x0Fu) * scale;
        float v1 = e2m1_to_f32((byte >> 4) & 0x0Fu) * scale;
        p_out[2 * i]     = f32_to_bf16(v0);
        p_out[2 * i + 1] = f32_to_bf16(v1);
    }
}

// ============================================================================
// 2. MXFP8 (F8_E4M3FN, block [32, 32], U8 UE8M0 scale) -> BF16
// ============================================================================
// fp8_weights:  [num_experts, rows, cols]                      uint8 (F8_E4M3FN)
// ue8m0_scales: [num_experts, (rows+31)/32, (cols+31)/32]      uint8 (UE8M0)
// out_bf16:     [num_experts, rows, cols]                      bf16
extern "C" __global__ void dequant_mxfp8_to_bf16(
    const unsigned char* __restrict__ fp8_weights,
    const unsigned char* __restrict__ ue8m0_scales,
    unsigned short* __restrict__ out_bf16,
    int num_experts,
    int rows,
    int cols
) {
    const long long total = (long long)num_experts * (long long)rows * (long long)cols;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;

    const long long mat_elems = (long long)rows * (long long)cols;
    const int e = (int)(idx / mat_elems);
    const long long rem = idx - (long long)e * mat_elems;
    const int r = (int)(rem / cols);
    const int c = (int)(rem - (long long)r * cols);

    const int scale_rows = (rows + 31) >> 5;
    const int scale_cols = (cols + 31) >> 5;
    const long long s_idx = ((long long)e * scale_rows + (r >> 5)) * scale_cols + (c >> 5);

    const float s = ue8m0_to_f32(ue8m0_scales[s_idx]);
    const float w = f8_e4m3fn_to_f32(fp8_weights[idx]);
    out_bf16[idx] = f32_to_bf16(w * s);
}

// ============================================================================
// 3. Top-K Sigmoid MoE Router (Inkling2LoopTopKRouter) Forward & Backward
// ============================================================================
// Exact formula from reference_modeling_inkling2_loop.py:
//   scores = sigmoid(logits)
//   indices = topk(scores + e_score_correction_bias, K)
//   weights = scores[indices]
//   weights = (weights / (sum(weights) + 1e-20)) * route_scale
//
// Launch: 1 Wave32 warp (32 threads) per token; e.g. blockDim.x = 128 (4 tokens/block),
// gridDim.x = (T + 3) / 4. Supports E up to 512 (<= 16 experts/lane), K <= 16.
extern "C" __global__ void moe_router_topk_fwd(
    const float* __restrict__ logits,
    const float* __restrict__ gate_bias,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int T,
    int E,
    int K,
    float route_scale
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= T) return;

    const float* row_logits = logits + (long long)t * E;

    // Cache sigmoid scores & biased scores in registers (up to 16 per lane -> E <= 512)
    float reg_sig[16];
    float reg_sel[16];
    const int n_iters = (E + 31) >> 5;

    for (int it = 0; it < n_iters; ++it) {
        int e = it * 32 + lane;
        if (e < E) {
            float l = row_logits[e];
            float s = 1.0f / (1.0f + expf(-l));
            float b = (gate_bias != nullptr) ? gate_bias[e] : 0.0f;
            reg_sig[it] = s;
            reg_sel[it] = s + b;
        } else {
            reg_sig[it] = 0.0f;
            reg_sel[it] = -3.402823466e+38f;
        }
    }

    int   chosen_idx[16];
    float chosen_sig[16];
    float sum_w = 0.0f;

    for (int k = 0; k < K; ++k) {
        float best_val = -3.402823466e+38f;
        int   best_e = E;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            float v = reg_sel[it];
            if (e < E && (v > best_val || (v == best_val && e < best_e))) {
                best_val = v;
                best_e = e;
            }
        }
        warp_reduce_max_idx_32(best_val, best_e);

        // Broadcast winning expert's unbiased sigmoid score
        float win_sig = 0.0f;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            if (e == best_e) {
                win_sig = reg_sig[it];
                reg_sel[it] = -3.402823466e+38f; // mask out for subsequent k
            }
        }
        win_sig = warp_reduce_sum_32(win_sig);

        chosen_idx[k] = best_e;
        chosen_sig[k] = win_sig;
        sum_w += win_sig;
    }

    if (lane == 0) {
        const float inv_denom = route_scale / (sum_w + 1e-20f);
        int* out_idx = topk_indices + (long long)t * K;
        float* out_w = topk_weights + (long long)t * K;
        for (int k = 0; k < K; ++k) {
            out_idx[k] = chosen_idx[k];
            out_w[k]   = chosen_sig[k] * inv_denom;
        }
    }
}

// Exact Router Backward:
//   d_s_i = (route_scale * d_w_i - sum_j(d_w_j * w_j)) / (sum_j s_j + 1e-20)
//   d_logit_{idx_i} = d_s_i * s_i * (1 - s_i)
//   d_logit_e = 0 for all unselected e
// Launch: 1 Wave32 warp per token (same grid/block as fwd).
extern "C" __global__ void moe_router_topk_bwd(
    const float* __restrict__ logits,
    const int* __restrict__ topk_indices,
    const float* __restrict__ topk_weights,
    const float* __restrict__ d_topk_weights,
    float* __restrict__ d_logits,
    int T,
    int E,
    int K,
    float route_scale
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= T) return;

    float* row_dlogits = d_logits + (long long)t * E;
    for (int e = lane; e < E; e += 32) {
        row_dlogits[e] = 0.0f;
    }

    // Lane 0 computes exact gradients for the K selected experts (K <= 16)
    if (lane == 0) {
        const float* row_logits = logits + (long long)t * E;
        const int*   row_idx    = topk_indices + (long long)t * K;
        const float* row_w      = topk_weights + (long long)t * K;
        const float* row_dw     = d_topk_weights + (long long)t * K;

        float s_arr[16];
        float sum_s = 0.0f;
        float dot_dw_w = 0.0f;

        for (int k = 0; k < K; ++k) {
            int e = row_idx[k];
            float s = 1.0f / (1.0f + expf(-row_logits[e]));
            s_arr[k] = s;
            sum_s += s;
            dot_dw_w += row_dw[k] * row_w[k];
        }

        const float inv_denom = 1.0f / (sum_s + 1e-20f);
        for (int k = 0; k < K; ++k) {
            int e = row_idx[k];
            float s = s_arr[k];
            float d_s = (route_scale * row_dw[k] - dot_dw_w) * inv_denom;
            row_dlogits[e] = d_s * s * (1.0f - s);
        }
    }
}

// ============================================================================
// 4. Chunked MoE Token Counting, Index Scatter, Gather & Weighted Scatter-Add
// ============================================================================
// Supports processing E_chunk experts at a time (e.g. 16 of 128) so peak scratch
// stays < 600 MiB at T = 65536.

extern "C" __global__ void moe_chunk_count_kernel(
    const int* __restrict__ topk_indices, // [T * K]
    int* __restrict__ counts,             // [e_chunk], zeroed before launch
    int total_assignments,                // T * K
    int e_start,
    int e_chunk
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_assignments) return;
    int e = topk_indices[idx] - e_start;
    if (e >= 0 && e < e_chunk) {
        atomicAdd(&counts[e], 1);
    }
}

// Single-thread / single-block prefix sum over e_chunk (e_chunk <= 256)
extern "C" __global__ void moe_chunk_prefix_sum_kernel(
    const int* __restrict__ counts, // [e_chunk]
    int* __restrict__ offsets,      // [e_chunk + 1]
    int* __restrict__ cursors,      // [e_chunk]
    int e_chunk
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < e_chunk; ++i) {
            offsets[i] = acc;
            cursors[i] = acc;
            acc += counts[i];
        }
        offsets[e_chunk] = acc;
    }
}

extern "C" __global__ void moe_chunk_scatter_indices_kernel(
    const int* __restrict__ topk_indices,   // [T * K]
    const float* __restrict__ topk_weights, // [T * K]
    int* __restrict__ cursors,              // [e_chunk]
    int* __restrict__ sorted_token_ids,     // [M_chunk]
    int* __restrict__ sorted_topk_pos,      // [M_chunk]
    float* __restrict__ sorted_weights,     // [M_chunk]
    int T,
    int K,
    int e_start,
    int e_chunk
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * K) return;
    int e = topk_indices[idx] - e_start;
    if (e >= 0 && e < e_chunk) {
        int pos = atomicAdd(&cursors[e], 1);
        sorted_token_ids[pos] = idx / K;
        sorted_topk_pos[pos]  = idx % K;
        sorted_weights[pos]   = topk_weights[idx];
    }
}

// Gather hidden_states[sorted_token_ids[pos], :] -> gathered[pos, :]
extern "C" __global__ void moe_gather_bf16_kernel(
    const unsigned short* __restrict__ x_bf16, // [T, D]
    const int* __restrict__ sorted_token_ids,  // [M_chunk]
    unsigned short* __restrict__ gathered_bf16,// [M_chunk, D]
    int M_chunk,
    int D
) {
    const long long total = (long long)M_chunk * (long long)D;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;
    const int pos = (int)(idx / D);
    const int d   = (int)(idx - (long long)pos * D);
    const int t   = sorted_token_ids[pos];
    gathered_bf16[idx] = x_bf16[(long long)t * D + d];
}

// Backward of Gather: d_x_fp32[sorted_token_ids[pos], d] += d_gathered_bf16[pos, d]
extern "C" __global__ void moe_gather_bwd_add_kernel(
    const unsigned short* __restrict__ d_gathered_bf16, // [M_chunk, D]
    const int* __restrict__ sorted_token_ids,           // [M_chunk]
    float* __restrict__ d_x_fp32,                       // [T, D]
    int M_chunk,
    int D
) {
    const long long total = (long long)M_chunk * (long long)D;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;
    const int pos = (int)(idx / D);
    const int d   = (int)(idx - (long long)pos * D);
    const int t   = sorted_token_ids[pos];
    atomicAdd(&d_x_fp32[(long long)t * D + d], bf16_to_f32(d_gathered_bf16[idx]));
}

// Weighted Scatter-Add Forward: out_fp32[t, d] += expert_out[pos, d] * weight[pos]
extern "C" __global__ void moe_scatter_add_fwd_kernel(
    const unsigned short* __restrict__ expert_out_bf16, // [M_chunk, D]
    const int* __restrict__ sorted_token_ids,           // [M_chunk]
    const float* __restrict__ sorted_weights,           // [M_chunk]
    float* __restrict__ out_fp32,                       // [T, D]
    int M_chunk,
    int D
) {
    const long long total = (long long)M_chunk * (long long)D;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;
    const int pos = (int)(idx / D);
    const int d   = (int)(idx - (long long)pos * D);
    const int t   = sorted_token_ids[pos];
    const float w = sorted_weights[pos];
    const float v = bf16_to_f32(expert_out_bf16[idx]) * w;
    atomicAdd(&out_fp32[(long long)t * D + d], v);
}

// Weighted Scatter-Add Backward:
//   d_expert_out[pos, d] = d_out[t, d] * sorted_weights[pos]
//   d_topk_weights[t * K + k] = sum_d (d_out[t, d] * expert_out[pos, d])
// Launch: gridDim.x = M_chunk, blockDim.x = 256 (8 Wave32 warps per block).
extern "C" __global__ void moe_scatter_add_bwd_kernel(
    const unsigned short* __restrict__ d_out_bf16,      // [T, D]
    const unsigned short* __restrict__ expert_out_bf16, // [M_chunk, D]
    const int* __restrict__ sorted_token_ids,           // [M_chunk]
    const int* __restrict__ sorted_topk_pos,            // [M_chunk]
    const float* __restrict__ sorted_weights,           // [M_chunk]
    unsigned short* __restrict__ d_expert_out_bf16,     // [M_chunk, D]
    float* __restrict__ d_topk_weights,                 // [T, K]
    int M_chunk,
    int D,
    int K
) {
    const int pos = blockIdx.x;
    if (pos >= M_chunk) return;

    const int t = sorted_token_ids[pos];
    const int k = sorted_topk_pos[pos];
    const float w = sorted_weights[pos];

    const unsigned short* row_dout = d_out_bf16 + (long long)t * D;
    const unsigned short* row_eout = expert_out_bf16 + (long long)pos * D;
    unsigned short* row_deout      = d_expert_out_bf16 + (long long)pos * D;

    float partial = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = bf16_to_f32(row_dout[d]);
        float y = bf16_to_f32(row_eout[d]);
        row_deout[d] = f32_to_bf16(g * w);
        partial += g * y;
    }

    // Block reduction across Wave32 warps
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    partial = warp_reduce_sum_32(partial);
    if (lane == 0) warp_sums[wid] = partial;
    __syncthreads();

    if (wid == 0) {
        int n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? warp_sums[lane] : 0.0f;
        v = warp_reduce_sum_32(v);
        if (lane == 0) {
            d_topk_weights[(long long)t * K + k] = v;
        }
    }
}

// ============================================================================
// 5. Softcapped SwiGLU (Inkling2LoopSoftcappedSwiGLU) Forward & Backward
// ============================================================================
// Exact formula from reference_modeling_inkling2_loop.py:
//   gate = gate_up[:, :I], up = gate_up[:, I:]
//   out = (gate_cap * tanh(gate / gate_cap)) * sigmoid(gate) * (up_cap * tanh(up / up_cap))
// Note: sigmoid sees the RAW gate, NOT softcapped gate!
extern "C" __global__ void moe_swiglu_softcap_fwd(
    const unsigned short* __restrict__ gate_up_bf16, // [M, 2 * I]
    unsigned short* __restrict__ act_bf16,           // [M, I]
    int M,
    int I,
    float gate_cap,
    float up_cap
) {
    const long long total = (long long)M * (long long)I;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;

    const int m = (int)(idx / I);
    const int i = (int)(idx - (long long)m * I);
    const long long base = (long long)m * (2LL * I);

    const float g = bf16_to_f32(gate_up_bf16[base + i]);
    const float u = bf16_to_f32(gate_up_bf16[base + I + i]);

    const float g_sc = (gate_cap > 0.0f) ? (gate_cap * tanhf(g / gate_cap)) : g;
    const float u_sc = (up_cap > 0.0f)   ? (up_cap * tanhf(u / up_cap))     : u;
    const float sig  = 1.0f / (1.0f + expf(-g));

    act_bf16[idx] = f32_to_bf16(g_sc * sig * u_sc);
}

// Exact Softcapped SwiGLU Backward:
//   tg = tanh(g / C_g), g_sc = C_g * tg, dg_sc/dg = 1 - tg^2
//   sig = sigmoid(g), dsig/dg = sig * (1 - sig)
//   tu = tanh(u / C_u), u_sc = C_u * tu, du_sc/du = 1 - tu^2
//   d_g = d_act * u_sc * ((1 - tg^2) * sig + g_sc * sig * (1 - sig))
//   d_u = d_act * (g_sc * sig) * (1 - tu^2)
extern "C" __global__ void moe_swiglu_softcap_bwd(
    const unsigned short* __restrict__ gate_up_bf16, // [M, 2 * I]
    const unsigned short* __restrict__ d_act_bf16,   // [M, I]
    unsigned short* __restrict__ d_gate_up_bf16,     // [M, 2 * I]
    int M,
    int I,
    float gate_cap,
    float up_cap
) {
    const long long total = (long long)M * (long long)I;
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total) return;

    const int m = (int)(idx / I);
    const int i = (int)(idx - (long long)m * I);
    const long long base = (long long)m * (2LL * I);

    const float g  = bf16_to_f32(gate_up_bf16[base + i]);
    const float u  = bf16_to_f32(gate_up_bf16[base + I + i]);
    const float da = bf16_to_f32(d_act_bf16[idx]);

    float g_sc, dg_sc;
    if (gate_cap > 0.0f) {
        float tg = tanhf(g / gate_cap);
        g_sc = gate_cap * tg;
        dg_sc = 1.0f - tg * tg;
    } else {
        g_sc = g;
        dg_sc = 1.0f;
    }

    float u_sc, du_sc;
    if (up_cap > 0.0f) {
        float tu = tanhf(u / up_cap);
        u_sc = up_cap * tu;
        du_sc = 1.0f - tu * tu;
    } else {
        u_sc = u;
        du_sc = 1.0f;
    }

    const float sig = 1.0f / (1.0f + expf(-g));
    const float dg = da * u_sc * (dg_sc * sig + g_sc * sig * (1.0f - sig));
    const float du = da * (g_sc * sig) * du_sc;

    d_gate_up_bf16[base + i]     = f32_to_bf16(dg);
    d_gate_up_bf16[base + I + i] = f32_to_bf16(du);
}

// Utility conversion kernels
extern "C" __global__ void fp32_to_bf16_kernel(
    const float* __restrict__ in_fp32,
    unsigned short* __restrict__ out_bf16,
    long long N
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx < N) {
        out_bf16[idx] = f32_to_bf16(in_fp32[idx]);
    }
}

extern "C" __global__ void bf16_to_fp32_kernel(
    const unsigned short* __restrict__ in_bf16,
    float* __restrict__ out_fp32,
    long long N
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx < N) {
        out_fp32[idx] = bf16_to_f32(in_bf16[idx]);
    }
}

// ============================================================================
// 6. Selective Fused T=1 Decode MoE (BF16 / NVFP4 / MXFP8, Zero Host Syncs)
// ============================================================================

typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_lo_to_f32(unsigned int packed2) {
    return __uint_as_float(packed2 << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(unsigned int packed2) {
    return __uint_as_float(packed2 & 0xFFFF0000u);
}

// Branchless bit-exact NVFP4 E2M1 nibble -> FP32
__device__ __forceinline__ float e2m1_to_f32_fast(unsigned int nibble) {
    const unsigned int m = nibble & 7u;
    const unsigned int sign = (nibble & 8u) << 28;
    const unsigned int mag_bits = (m <= 1u)
        ? (m ? 0x3F000000u : 0u)
        : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    return __uint_as_float(sign | mag_bits);
}

__device__ __forceinline__ float dot_bf16_row_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned short* __restrict__ row_w,
    int K_dim,
    int lane
) {
    float acc = 0.0f;
    if (((K_dim & 7) == 0) && ((((unsigned long long)row_w) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4 = reinterpret_cast<const u32x4*>(row_w);
        const int n_vec = K_dim >> 3;
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 xv = x4[v];
            u32x4 wv = w4[v];
            acc = fmaf(bf16_lo_to_f32(xv[0]), bf16_lo_to_f32(wv[0]), acc);
            acc = fmaf(bf16_hi_to_f32(xv[0]), bf16_hi_to_f32(wv[0]), acc);
            acc = fmaf(bf16_lo_to_f32(xv[1]), bf16_lo_to_f32(wv[1]), acc);
            acc = fmaf(bf16_hi_to_f32(xv[1]), bf16_hi_to_f32(wv[1]), acc);
            acc = fmaf(bf16_lo_to_f32(xv[2]), bf16_lo_to_f32(wv[2]), acc);
            acc = fmaf(bf16_hi_to_f32(xv[2]), bf16_hi_to_f32(wv[2]), acc);
            acc = fmaf(bf16_lo_to_f32(xv[3]), bf16_lo_to_f32(wv[3]), acc);
            acc = fmaf(bf16_hi_to_f32(xv[3]), bf16_hi_to_f32(wv[3]), acc);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            acc = fmaf(bf16_to_f32(s_x[k]), bf16_to_f32(row_w[k]), acc);
        }
    }
    return warp_reduce_sum_32(acc);
}

__device__ __forceinline__ float dot_nvfp4_row_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned char* __restrict__ row_packed, // [K_dim / 2]
    const unsigned char* __restrict__ row_scales, // [K_dim / 16]
    float o_scale,
    int K_dim,
    int lane
) {
    float acc = 0.0f;
    const int n_blocks = K_dim >> 4; // K_dim / 16
    const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
    const bool aligned8 = ((((unsigned long long)row_packed) & 7ULL) == 0ULL);
    for (int b = lane; b < n_blocks; b += 32) {
        const float scale = f8_e4m3fn_to_f32(row_scales[b]) * o_scale;
        unsigned int w0, w1;
        if (aligned8) {
            u32x2 pk = reinterpret_cast<const u32x2*>(row_packed)[b];
            w0 = pk[0];
            w1 = pk[1];
        } else {
            const unsigned char* p = row_packed + (b << 3);
            w0 = (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
            w1 = (unsigned int)p[4] | ((unsigned int)p[5] << 8) | ((unsigned int)p[6] << 16) | ((unsigned int)p[7] << 24);
        }
        u32x4 xlo = x4[b << 1];
        u32x4 xhi = x4[(b << 1) | 1];
        float dot16 = 0.0f;
        dot16 = fmaf(bf16_lo_to_f32(xlo[0]), e2m1_to_f32_fast(w0 & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xlo[0]), e2m1_to_f32_fast((w0 >>  4) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xlo[1]), e2m1_to_f32_fast((w0 >>  8) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xlo[1]), e2m1_to_f32_fast((w0 >> 12) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xlo[2]), e2m1_to_f32_fast((w0 >> 16) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xlo[2]), e2m1_to_f32_fast((w0 >> 20) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xlo[3]), e2m1_to_f32_fast((w0 >> 24) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xlo[3]), e2m1_to_f32_fast((w0 >> 28) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xhi[0]), e2m1_to_f32_fast(w1 & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xhi[0]), e2m1_to_f32_fast((w1 >>  4) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xhi[1]), e2m1_to_f32_fast((w1 >>  8) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xhi[1]), e2m1_to_f32_fast((w1 >> 12) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xhi[2]), e2m1_to_f32_fast((w1 >> 16) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xhi[2]), e2m1_to_f32_fast((w1 >> 20) & 0xFu), dot16);
        dot16 = fmaf(bf16_lo_to_f32(xhi[3]), e2m1_to_f32_fast((w1 >> 24) & 0xFu), dot16);
        dot16 = fmaf(bf16_hi_to_f32(xhi[3]), e2m1_to_f32_fast((w1 >> 28) & 0xFu), dot16);
        acc = fmaf(dot16, scale, acc);
    }
    return warp_reduce_sum_32(acc);
}

__device__ __forceinline__ float dot_mxfp8_row_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned char* __restrict__ row_fp8,    // [K_dim]
    const unsigned char* __restrict__ row_scales, // [(K_dim + 31) / 32]
    int K_dim,
    int lane
) {
    float acc = 0.0f;
    if (((K_dim & 15) == 0) && ((((unsigned long long)row_fp8) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4 = reinterpret_cast<const u32x4*>(row_fp8);
        const int n_vec = K_dim >> 4; // 16 elements per vector; all 16 share the same 32-col scale
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 pk = w4[v];
            u32x4 xlo = x4[v << 1];
            u32x4 xhi = x4[(v << 1) | 1];
            const float s = ue8m0_to_f32(row_scales[v >> 1]);
            float d16 = 0.0f;
            d16 = fmaf(bf16_lo_to_f32(xlo[0]), f8_e4m3fn_to_f32((unsigned char)(pk[0] & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xlo[0]), f8_e4m3fn_to_f32((unsigned char)((pk[0] >>  8) & 0xFFu)), d16);
            d16 = fmaf(bf16_lo_to_f32(xlo[1]), f8_e4m3fn_to_f32((unsigned char)((pk[0] >> 16) & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xlo[1]), f8_e4m3fn_to_f32((unsigned char)(pk[0] >> 24)), d16);
            d16 = fmaf(bf16_lo_to_f32(xlo[2]), f8_e4m3fn_to_f32((unsigned char)(pk[1] & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xlo[2]), f8_e4m3fn_to_f32((unsigned char)((pk[1] >>  8) & 0xFFu)), d16);
            d16 = fmaf(bf16_lo_to_f32(xlo[3]), f8_e4m3fn_to_f32((unsigned char)((pk[1] >> 16) & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xlo[3]), f8_e4m3fn_to_f32((unsigned char)(pk[1] >> 24)), d16);
            d16 = fmaf(bf16_lo_to_f32(xhi[0]), f8_e4m3fn_to_f32((unsigned char)(pk[2] & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xhi[0]), f8_e4m3fn_to_f32((unsigned char)((pk[2] >>  8) & 0xFFu)), d16);
            d16 = fmaf(bf16_lo_to_f32(xhi[1]), f8_e4m3fn_to_f32((unsigned char)((pk[2] >> 16) & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xhi[1]), f8_e4m3fn_to_f32((unsigned char)(pk[2] >> 24)), d16);
            d16 = fmaf(bf16_lo_to_f32(xhi[2]), f8_e4m3fn_to_f32((unsigned char)(pk[3] & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xhi[2]), f8_e4m3fn_to_f32((unsigned char)((pk[3] >>  8) & 0xFFu)), d16);
            d16 = fmaf(bf16_lo_to_f32(xhi[3]), f8_e4m3fn_to_f32((unsigned char)((pk[3] >> 16) & 0xFFu)), d16);
            d16 = fmaf(bf16_hi_to_f32(xhi[3]), f8_e4m3fn_to_f32((unsigned char)(pk[3] >> 24)), d16);
            acc = fmaf(d16, s, acc);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            const float s = ue8m0_to_f32(row_scales[k >> 5]);
            acc = fmaf(bf16_to_f32(s_x[k]), f8_e4m3fn_to_f32(row_fp8[k]) * s, acc);
        }
    }
    return warp_reduce_sum_32(acc);
}

// Single-block fused T=1 Router GEMV + Sigmoid + Bias + Top-K + RouteScale (D <= 4096, E <= 512, K <= 16)
extern "C" __global__ void moe_decode_router_topk_t1(
    const unsigned short* __restrict__ x_bf16,   // [D]
    const unsigned short* __restrict__ router_w, // [E, D]
    const float* __restrict__ gate_bias,         // [E] nullable
    int* __restrict__ topk_indices,              // [K]
    float* __restrict__ topk_weights,            // [K]
    int D,
    int E,
    int K,
    float route_scale
) {
    __shared__ __align__(16) unsigned short s_x[4096];
    __shared__ float s_sig[512];
    __shared__ float s_sel[512];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        s_x[d] = x_bf16[d];
    }
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;

    for (int e = wid; e < E; e += num_warps) {
        const float logit = dot_bf16_row_warp32(s_x, router_w + (long long)e * D, D, lane);
        if (lane == 0) {
            const float s = 1.0f / (1.0f + expf(-logit));
            const float b = (gate_bias != nullptr) ? gate_bias[e] : 0.0f;
            s_sig[e] = s;
            s_sel[e] = s + b;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float reg_sig[16];
        float reg_sel[16];
        const int n_iters = (E + 31) >> 5;
        for (int it = 0; it < n_iters; ++it) {
            int e = it * 32 + lane;
            if (e < E) {
                reg_sig[it] = s_sig[e];
                reg_sel[it] = s_sel[e];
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
            win_sig = warp_reduce_sum_32(win_sig);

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
}

// Selective K_top-Expert Fused W13 GEMV (BF16/NVFP4/MXFP8) + Softcapped SwiGLU for T=1
// Grid: ((I + 7) / 8, K_top, 1), Block: (256, 1, 1) (8 Wave32 warps per block).
extern "C" __global__ void moe_decode_w13_swiglu_t1(
    const unsigned short* __restrict__ x_bf16,    // [D]
    const unsigned char* __restrict__ w13_data,   // [E, 2*I, D] (BF16 / NVFP4 / MXFP8)
    const unsigned char* __restrict__ w13_scales, // nullable for BF16
    const float* __restrict__ w13_amax,           // nullable
    const int* __restrict__ topk_indices,         // [K_top]
    unsigned short* __restrict__ act_bf16,        // [K_top, I]
    int D,
    int I,
    int K_top,
    int expert_format,                            // 0=BF16, 1=NVFP4, 2=MXFP8
    float outer_scale_denominator,
    float gate_cap,
    float up_cap
) {
    __shared__ __align__(16) unsigned short s_x[4096];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        s_x[d] = x_bf16[d];
    }
    __syncthreads();

    const int k = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + wid;
    if (k >= K_top || i >= I) return;

    const int e = topk_indices[k];
    const long long gate_row = (long long)e * (2LL * I) + i;
    const long long up_row   = gate_row + I;

    float gate = 0.0f;
    float up = 0.0f;

    if (expert_format == 0) {
        const unsigned short* w_all = reinterpret_cast<const unsigned short*>(w13_data);
        gate = dot_bf16_row_warp32(s_x, w_all + gate_row * D, D, lane);
        up   = dot_bf16_row_warp32(s_x, w_all + up_row * D, D, lane);
    } else if (expert_format == 1) {
        const float o_scale = (w13_amax != nullptr) ? (w13_amax[e] / outer_scale_denominator) : 1.0f;
        const long long half_d = (long long)(D >> 1);
        const long long blk_d  = (long long)(D >> 4);
        gate = dot_nvfp4_row_warp32(s_x, w13_data + gate_row * half_d, w13_scales + gate_row * blk_d, o_scale, D, lane);
        up   = dot_nvfp4_row_warp32(s_x, w13_data + up_row * half_d,   w13_scales + up_row * blk_d,   o_scale, D, lane);
    } else {
        const int scale_rows = (2 * I + 31) >> 5;
        const int scale_cols = (D + 31) >> 5;
        const long long s_base_e = (long long)e * scale_rows * scale_cols;
        const unsigned char* s_gate = w13_scales + s_base_e + (long long)(i >> 5) * scale_cols;
        const unsigned char* s_up   = w13_scales + s_base_e + (long long)((I + i) >> 5) * scale_cols;
        gate = dot_mxfp8_row_warp32(s_x, w13_data + gate_row * D, s_gate, D, lane);
        up   = dot_mxfp8_row_warp32(s_x, w13_data + up_row * D,   s_up,   D, lane);
    }

    if (lane == 0) {
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * tanhf(gate / gate_cap)) : gate;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * tanhf(up / up_cap))       : up;
        const float sig  = 1.0f / (1.0f + expf(-gate));
        act_bf16[(long long)k * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

// Selective K_top-Expert Fused W2 GEMV (BF16/NVFP4/MXFP8) + Weighted Reduce -> BF16 for T=1
// Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1) (8 Wave32 warps per block).
extern "C" __global__ void moe_decode_w2_reduce_t1(
    const unsigned short* __restrict__ act_bf16, // [K_top, I]
    const unsigned char* __restrict__ w2_data,   // [E, D, I] (BF16 / NVFP4 / MXFP8)
    const unsigned char* __restrict__ w2_scales, // nullable for BF16
    const float* __restrict__ w2_amax,           // nullable
    const int* __restrict__ topk_indices,        // [K_top]
    const float* __restrict__ topk_weights,      // [K_top]
    unsigned short* __restrict__ out_bf16,       // [D]
    int D,
    int I,
    int K_top,
    int expert_format,                           // 0=BF16, 1=NVFP4, 2=MXFP8
    float outer_scale_denominator
) {
    __shared__ int s_idx[16];
    __shared__ float s_w[16];
    __shared__ __align__(16) unsigned short s_act[2048];

    if (threadIdx.x < K_top) {
        s_idx[threadIdx.x] = topk_indices[threadIdx.x];
        s_w[threadIdx.x] = topk_weights[threadIdx.x];
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + wid;

    float total = 0.0f;

    for (int k = 0; k < K_top; ++k) {
        const unsigned short* act_row = act_bf16 + (long long)k * I;
        for (int idx = threadIdx.x; idx < I; idx += blockDim.x) {
            s_act[idx] = act_row[idx];
        }
        __syncthreads();

        if (d < D) {
            const int e = s_idx[k];
            const long long row_global = (long long)e * D + d;
            float val = 0.0f;
            if (expert_format == 0) {
                const unsigned short* w_all = reinterpret_cast<const unsigned short*>(w2_data);
                val = dot_bf16_row_warp32(s_act, w_all + row_global * I, I, lane);
            } else if (expert_format == 1) {
                const float o_scale = (w2_amax != nullptr) ? (w2_amax[e] / outer_scale_denominator) : 1.0f;
                const long long half_i = (long long)(I >> 1);
                const long long blk_i  = (long long)(I >> 4);
                val = dot_nvfp4_row_warp32(s_act, w2_data + row_global * half_i, w2_scales + row_global * blk_i, o_scale, I, lane);
            } else {
                const int scale_rows = (D + 31) >> 5;
                const int scale_cols = (I + 31) >> 5;
                const unsigned char* s_row = w2_scales + ((long long)e * scale_rows + (d >> 5)) * scale_cols;
                val = dot_mxfp8_row_warp32(s_act, w2_data + row_global * I, s_row, I, lane);
            }
            if (lane == 0) {
                total = fmaf(s_w[k], val, total);
            }
        }
        __syncthreads();
    }

    if (d < D && lane == 0) {
        out_bf16[d] = f32_to_bf16(total);
    }
}
