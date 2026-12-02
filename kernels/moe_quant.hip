// Self-contained HIP kernels for Inkling-2-Mini MoE quantization (NVFP4 & MXFP8),
// Top-K Sigmoid Router (fwd + bwd), Chunked MoE Gather/Scatter (fwd + bwd),
// and Softcapped SwiGLU (fwd + bwd).
// Compiles cleanly via hipRTC with --offload-arch=gfx1100 -O3 and ZERO system HIP headers.

typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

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
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounded = (u + (0x7FFFu + lsb)) >> 16;
    unsigned int nan_res = (u >> 16) | 0x0040u;
    return (unsigned short)(((u & 0x7FFFFFFFu) > 0x7F800000u) ? nan_res : rounded);
}

__device__ __forceinline__ unsigned short f32_to_bf16_fast(float f) {
    unsigned int u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ unsigned int pack_bf16x2(float f0, float f1) {
    return (unsigned int)f32_to_bf16(f0) | ((unsigned int)f32_to_bf16(f1) << 16);
}

__device__ __forceinline__ unsigned int pack_bf16x2_fast(float f0, float f1) {
    unsigned int u0 = __float_as_uint(f0);
    unsigned int u1 = __float_as_uint(f1);
    u0 += 0x7FFFu + ((u0 >> 16) & 1u);
    u1 += 0x7FFFu + ((u1 >> 16) & 1u);
    return (u0 >> 16) | (u1 & 0xFFFF0000u);
}

// Native RDNA3 (gfx1100) hardware fire-and-forget FP32 global atomic add (eliminates CAS loop)
__device__ __forceinline__ void fast_atomic_add_f32(float* addr, float val) {
    __builtin_amdgcn_global_atomic_fadd_f32(addr, val);
}

// Native RDNA3 (gfx1100) packed BF16x2 -> FP32 dot product accumulate
__device__ __forceinline__ float dot2_f32_bf16(unsigned int a, unsigned int b, float c) {
    float out;
    asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}

// Native RDNA3 (gfx1100) single-instruction 1-ULP FP32 reciprocal (eliminates multi-cycle IEEE div)
__device__ __forceinline__ float fast_rcp_f32(float x) {
    float out;
    asm("v_rcp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
}

// Fast hardware exp2f + v_rcp_f32 tanh & sigmoid (< 3e-7 max error on gfx1100)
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

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return fast_rcp_f32(1.0f + exp2f(-1.4426950408889634074f * x));
}

// Branchless bit-exact NVFP4 E2M1 4-bit nibble -> FP32
__device__ __forceinline__ float e2m1_to_f32_fast(unsigned int nibble) {
    const unsigned int m = nibble & 7u;
    const unsigned int sign = (nibble & 8u) << 28;
    const unsigned int mag_bits = (m <= 1u)
        ? (m ? 0x3F000000u : 0u)
        : (((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    return __uint_as_float(sign | mag_bits);
}

// NVFP4 E2M1 4-bit nibble -> FP32 exact value
__device__ __forceinline__ float e2m1_to_f32(unsigned char nibble) {
    return e2m1_to_f32_fast((unsigned int)nibble);
}

// Branchless bit-exact FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa; no inf; 0x7F/0xFF = NaN) -> FP32
__device__ __forceinline__ float f8_e4m3fn_to_f32_fast(unsigned int b) {
    const unsigned int sign  = (b & 0x80u) << 24;
    const unsigned int abs_b = b & 0x7Fu;
    const unsigned int normal_bits = sign | ((abs_b + 960u) << 20);
    const unsigned int sub_bits    = sign | __float_as_uint((float)abs_b * (1.0f / 512.0f));
    unsigned int res = (abs_b < 8u) ? sub_bits : normal_bits;
    res = (abs_b == 0x7Fu) ? 0x7FC00000u : res;
    return __uint_as_float(res);
}

__device__ __forceinline__ float f8_e4m3fn_to_f32(unsigned char b) {
    return f8_e4m3fn_to_f32_fast((unsigned int)b);
}

// Branchless bit-exact OCP MX UE8M0 (unsigned 8-bit exponent-only, bias=127) -> FP32 = 2^(u - 127)
__device__ __forceinline__ float ue8m0_to_f32(unsigned char u) {
    unsigned int bits = ((unsigned int)u) << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 255u) ? 0x7FC00000u : bits;
    return __uint_as_float(bits);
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

// Vectorized 128-bit NVFP4 -> BF16 (4x-unrolled MLP, 1-cycle LDS s_f8_scaled[256] + s_e2m1[16] LUTs,
// 4x fewer block launches & barriers, 100% coalesced u32 reads + 512B/wave u32x4 stores)
// Grid: (ceilDiv(rows * (cols / 8), 1024), num_experts, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void dequant_nvfp4_to_bf16_vec8(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ block_scales,
    const float* __restrict__ expert_amax,
    float outer_scale_denominator,
    unsigned short* __restrict__ out_bf16,
    int num_experts,
    int rows,
    int cols
) {
    const int e = (int)blockIdx.y;
    if (e >= num_experts) return;

    __shared__ float s_e2m1[16];
    __shared__ float s_f8_scaled[256];
    const float o_scale = (expert_amax != nullptr) ? (expert_amax[e] / outer_scale_denominator) : 1.0f;
    if (threadIdx.x < 16) {
        s_e2m1[threadIdx.x] = e2m1_to_f32_fast(threadIdx.x);
    }
    s_f8_scaled[threadIdx.x] = f8_e4m3fn_to_f32_fast(threadIdx.x) * o_scale;
    __syncthreads();

    const long long blocks_per_expert = (long long)rows * (long long)(cols >> 4);
    const long long half_per_expert   = blocks_per_expert << 1;
    const long long base_blk_e        = (long long)e * blocks_per_expert;
    const long long base_half_e       = (long long)e * half_per_expert;
    const long long block_half_base   = (long long)blockIdx.x * 1024LL;

    const unsigned int* pk_base = reinterpret_cast<const unsigned int*>(packed) + base_half_e;
    const unsigned char* sc_base = block_scales + base_blk_e;
    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16) + base_half_e;

    if (block_half_base + 1024LL <= half_per_expert) {
        const long long h0 = block_half_base + (long long)threadIdx.x;
        const long long h1 = h0 + 256LL;
        const long long h2 = h0 + 512LL;
        const long long h3 = h0 + 768LL;

        const unsigned int pk0 = pk_base[h0];
        const unsigned int pk1 = pk_base[h1];
        const unsigned int pk2 = pk_base[h2];
        const unsigned int pk3 = pk_base[h3];
        const unsigned char sc0 = sc_base[h0 >> 1];
        const unsigned char sc1 = sc_base[h1 >> 1];
        const unsigned char sc2 = sc_base[h2 >> 1];
        const unsigned char sc3 = sc_base[h3 >> 1];

        const float s0 = s_f8_scaled[sc0];
        u32x4 o0;
        o0[0] = pack_bf16x2_fast(s_e2m1[ pk0        & 0xFu] * s0, s_e2m1[(pk0 >>  4) & 0xFu] * s0);
        o0[1] = pack_bf16x2_fast(s_e2m1[(pk0 >>  8) & 0xFu] * s0, s_e2m1[(pk0 >> 12) & 0xFu] * s0);
        o0[2] = pack_bf16x2_fast(s_e2m1[(pk0 >> 16) & 0xFu] * s0, s_e2m1[(pk0 >> 20) & 0xFu] * s0);
        o0[3] = pack_bf16x2_fast(s_e2m1[(pk0 >> 24) & 0xFu] * s0, s_e2m1[(pk0 >> 28) & 0xFu] * s0);
        dst4[h0] = o0;

        const float s1 = s_f8_scaled[sc1];
        u32x4 o1;
        o1[0] = pack_bf16x2_fast(s_e2m1[ pk1        & 0xFu] * s1, s_e2m1[(pk1 >>  4) & 0xFu] * s1);
        o1[1] = pack_bf16x2_fast(s_e2m1[(pk1 >>  8) & 0xFu] * s1, s_e2m1[(pk1 >> 12) & 0xFu] * s1);
        o1[2] = pack_bf16x2_fast(s_e2m1[(pk1 >> 16) & 0xFu] * s1, s_e2m1[(pk1 >> 20) & 0xFu] * s1);
        o1[3] = pack_bf16x2_fast(s_e2m1[(pk1 >> 24) & 0xFu] * s1, s_e2m1[(pk1 >> 28) & 0xFu] * s1);
        dst4[h1] = o1;

        const float s2 = s_f8_scaled[sc2];
        u32x4 o2;
        o2[0] = pack_bf16x2_fast(s_e2m1[ pk2        & 0xFu] * s2, s_e2m1[(pk2 >>  4) & 0xFu] * s2);
        o2[1] = pack_bf16x2_fast(s_e2m1[(pk2 >>  8) & 0xFu] * s2, s_e2m1[(pk2 >> 12) & 0xFu] * s2);
        o2[2] = pack_bf16x2_fast(s_e2m1[(pk2 >> 16) & 0xFu] * s2, s_e2m1[(pk2 >> 20) & 0xFu] * s2);
        o2[3] = pack_bf16x2_fast(s_e2m1[(pk2 >> 24) & 0xFu] * s2, s_e2m1[(pk2 >> 28) & 0xFu] * s2);
        dst4[h2] = o2;

        const float s3 = s_f8_scaled[sc3];
        u32x4 o3;
        o3[0] = pack_bf16x2_fast(s_e2m1[ pk3        & 0xFu] * s3, s_e2m1[(pk3 >>  4) & 0xFu] * s3);
        o3[1] = pack_bf16x2_fast(s_e2m1[(pk3 >>  8) & 0xFu] * s3, s_e2m1[(pk3 >> 12) & 0xFu] * s3);
        o3[2] = pack_bf16x2_fast(s_e2m1[(pk3 >> 16) & 0xFu] * s3, s_e2m1[(pk3 >> 20) & 0xFu] * s3);
        o3[3] = pack_bf16x2_fast(s_e2m1[(pk3 >> 24) & 0xFu] * s3, s_e2m1[(pk3 >> 28) & 0xFu] * s3);
        dst4[h3] = o3;
        return;
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long long h = block_half_base + (long long)k * 256LL + (long long)threadIdx.x;
        if (h >= half_per_expert) break;
        const float scale = s_f8_scaled[sc_base[h >> 1]];
        const unsigned int pk = pk_base[h];
        u32x4 out4;
        out4[0] = pack_bf16x2_fast(s_e2m1[ pk        & 0xFu] * scale, s_e2m1[(pk >>  4) & 0xFu] * scale);
        out4[1] = pack_bf16x2_fast(s_e2m1[(pk >>  8) & 0xFu] * scale, s_e2m1[(pk >> 12) & 0xFu] * scale);
        out4[2] = pack_bf16x2_fast(s_e2m1[(pk >> 16) & 0xFu] * scale, s_e2m1[(pk >> 20) & 0xFu] * scale);
        out4[3] = pack_bf16x2_fast(s_e2m1[(pk >> 24) & 0xFu] * scale, s_e2m1[(pk >> 28) & 0xFu] * scale);
        dst4[h] = out4;
    }
}

// Vectorized 16-elem/thread NVFP4 -> BF16 (1 thread per full [1,16] block: 1 scale load, u32x2 read, 2x u32x4 stores)
// Uses 64-byte zero-bank-conflict LDS E2M1 LUT + block-hoisted s_o_scale.
// Grid: (ceilDiv(rows * (cols / 16), 256), num_experts, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void dequant_nvfp4_to_bf16_vec16(
    const unsigned char* __restrict__ packed,
    const unsigned char* __restrict__ block_scales,
    const float* __restrict__ expert_amax,
    float outer_scale_denominator,
    unsigned short* __restrict__ out_bf16,
    int num_experts,
    int rows,
    int cols
) {
    const int e = (int)blockIdx.y;
    if (e >= num_experts) return;

    __shared__ float s_e2m1[16];
    __shared__ float s_o_scale;
    if (threadIdx.x < 16) {
        s_e2m1[threadIdx.x] = e2m1_to_f32_fast(threadIdx.x);
    }
    if (threadIdx.x == 0) {
        s_o_scale = (expert_amax != nullptr) ? (expert_amax[e] / outer_scale_denominator) : 1.0f;
    }
    __syncthreads();

    const long long blocks_per_expert = (long long)rows * (long long)(cols >> 4);
    const long long blk_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (blk_idx >= blocks_per_expert) return;

    const long long blk_global = (long long)e * blocks_per_expert + blk_idx;

    const float b_scale = f8_e4m3fn_to_f32_fast((unsigned int)block_scales[blk_global]);
    const float scale   = b_scale * s_o_scale;

    const u32x2 pk = reinterpret_cast<const u32x2*>(packed)[blk_global];
    const unsigned int pk0 = pk[0];
    const unsigned int pk1 = pk[1];

    u32x4 out0, out1;
    out0[0] = pack_bf16x2_fast(s_e2m1[ pk0        & 0xFu] * scale,
                               s_e2m1[(pk0 >>  4) & 0xFu] * scale);
    out0[1] = pack_bf16x2_fast(s_e2m1[(pk0 >>  8) & 0xFu] * scale,
                               s_e2m1[(pk0 >> 12) & 0xFu] * scale);
    out0[2] = pack_bf16x2_fast(s_e2m1[(pk0 >> 16) & 0xFu] * scale,
                               s_e2m1[(pk0 >> 20) & 0xFu] * scale);
    out0[3] = pack_bf16x2_fast(s_e2m1[(pk0 >> 24) & 0xFu] * scale,
                               s_e2m1[(pk0 >> 28) & 0xFu] * scale);

    out1[0] = pack_bf16x2_fast(s_e2m1[ pk1        & 0xFu] * scale,
                               s_e2m1[(pk1 >>  4) & 0xFu] * scale);
    out1[1] = pack_bf16x2_fast(s_e2m1[(pk1 >>  8) & 0xFu] * scale,
                               s_e2m1[(pk1 >> 12) & 0xFu] * scale);
    out1[2] = pack_bf16x2_fast(s_e2m1[(pk1 >> 16) & 0xFu] * scale,
                               s_e2m1[(pk1 >> 20) & 0xFu] * scale);
    out1[3] = pack_bf16x2_fast(s_e2m1[(pk1 >> 24) & 0xFu] * scale,
                               s_e2m1[(pk1 >> 28) & 0xFu] * scale);

    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16);
    dst4[blk_global << 1]       = out0;
    dst4[(blk_global << 1) | 1] = out1;
}

// ============================================================================
// 2. MXFP8 (F8_E4M3FN, OCP MX block [1, 32], U8 UE8M0 scale) -> BF16
// ============================================================================
// fp8_weights:  [num_experts, rows, cols]            uint8 (F8_E4M3FN)
// ue8m0_scales: [num_experts, rows, (cols+31)/32]    uint8 (UE8M0)
// out_bf16:     [num_experts, rows, cols]            bf16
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

    const int scale_cols = (cols + 31) >> 5;
    const long long s_idx = ((long long)e * rows + r) * scale_cols + (c >> 5);

    const float s = ue8m0_to_f32(ue8m0_scales[s_idx]);
    const float w = f8_e4m3fn_to_f32(fp8_weights[idx]);
    out_bf16[idx] = f32_to_bf16(w * s);
}

// Vectorized 128-bit MXFP8 -> BF16 (4x-unrolled MLP + 1-cycle LDS s_f8[256] LUT,
// exact OCP MX [1, 32] scales for cols % 32 == 0, 256B/wave u32x2 loads + 512B/wave u32x4 stores)
// Grid: (ceilDiv(total_vec8, 1024), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void dequant_mxfp8_to_bf16_vec8(
    const unsigned char* __restrict__ fp8_weights,
    const unsigned char* __restrict__ ue8m0_scales,
    unsigned short* __restrict__ out_bf16,
    long long total_vec8
) {
    __shared__ float s_f8[256];
    s_f8[threadIdx.x] = f8_e4m3fn_to_f32_fast(threadIdx.x);
    __syncthreads();

    const long long block_base = (long long)blockIdx.x * 1024LL;
    const u32x2* pk_base = reinterpret_cast<const u32x2*>(fp8_weights);
    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16);

    if (block_base + 1024LL <= total_vec8) {
        const long long v0 = block_base + (long long)threadIdx.x;
        const long long v1 = v0 + 256LL;
        const long long v2 = v0 + 512LL;
        const long long v3 = v0 + 768LL;

        const u32x2 p0 = pk_base[v0];
        const u32x2 p1 = pk_base[v1];
        const u32x2 p2 = pk_base[v2];
        const u32x2 p3 = pk_base[v3];
        const unsigned char u0 = ue8m0_scales[v0 >> 2];
        const unsigned char u1 = ue8m0_scales[v1 >> 2];
        const unsigned char u2 = ue8m0_scales[v2 >> 2];
        const unsigned char u3 = ue8m0_scales[v3 >> 2];

        {
            const float s = ue8m0_to_f32(u0);
            const unsigned int w0 = p0[0], w1 = p0[1];
            u32x4 o;
            o[0] = pack_bf16x2_fast(s_f8[ w0        & 0xFFu] * s, s_f8[(w0 >>  8) & 0xFFu] * s);
            o[1] = pack_bf16x2_fast(s_f8[(w0 >> 16) & 0xFFu] * s, s_f8[ w0 >> 24         ] * s);
            o[2] = pack_bf16x2_fast(s_f8[ w1        & 0xFFu] * s, s_f8[(w1 >>  8) & 0xFFu] * s);
            o[3] = pack_bf16x2_fast(s_f8[(w1 >> 16) & 0xFFu] * s, s_f8[ w1 >> 24         ] * s);
            dst4[v0] = o;
        }
        {
            const float s = ue8m0_to_f32(u1);
            const unsigned int w0 = p1[0], w1 = p1[1];
            u32x4 o;
            o[0] = pack_bf16x2_fast(s_f8[ w0        & 0xFFu] * s, s_f8[(w0 >>  8) & 0xFFu] * s);
            o[1] = pack_bf16x2_fast(s_f8[(w0 >> 16) & 0xFFu] * s, s_f8[ w0 >> 24         ] * s);
            o[2] = pack_bf16x2_fast(s_f8[ w1        & 0xFFu] * s, s_f8[(w1 >>  8) & 0xFFu] * s);
            o[3] = pack_bf16x2_fast(s_f8[(w1 >> 16) & 0xFFu] * s, s_f8[ w1 >> 24         ] * s);
            dst4[v1] = o;
        }
        {
            const float s = ue8m0_to_f32(u2);
            const unsigned int w0 = p2[0], w1 = p2[1];
            u32x4 o;
            o[0] = pack_bf16x2_fast(s_f8[ w0        & 0xFFu] * s, s_f8[(w0 >>  8) & 0xFFu] * s);
            o[1] = pack_bf16x2_fast(s_f8[(w0 >> 16) & 0xFFu] * s, s_f8[ w0 >> 24         ] * s);
            o[2] = pack_bf16x2_fast(s_f8[ w1        & 0xFFu] * s, s_f8[(w1 >>  8) & 0xFFu] * s);
            o[3] = pack_bf16x2_fast(s_f8[(w1 >> 16) & 0xFFu] * s, s_f8[ w1 >> 24         ] * s);
            dst4[v2] = o;
        }
        {
            const float s = ue8m0_to_f32(u3);
            const unsigned int w0 = p3[0], w1 = p3[1];
            u32x4 o;
            o[0] = pack_bf16x2_fast(s_f8[ w0        & 0xFFu] * s, s_f8[(w0 >>  8) & 0xFFu] * s);
            o[1] = pack_bf16x2_fast(s_f8[(w0 >> 16) & 0xFFu] * s, s_f8[ w0 >> 24         ] * s);
            o[2] = pack_bf16x2_fast(s_f8[ w1        & 0xFFu] * s, s_f8[(w1 >>  8) & 0xFFu] * s);
            o[3] = pack_bf16x2_fast(s_f8[(w1 >> 16) & 0xFFu] * s, s_f8[ w1 >> 24         ] * s);
            dst4[v3] = o;
        }
        return;
    }

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const long long v_idx = block_base + (long long)k * 256LL + (long long)threadIdx.x;
        if (v_idx >= total_vec8) break;
        const float s = ue8m0_to_f32(ue8m0_scales[v_idx >> 2]);
        const u32x2 pk = pk_base[v_idx];
        const unsigned int w0 = pk[0];
        const unsigned int w1 = pk[1];
        u32x4 out4;
        out4[0] = pack_bf16x2_fast(s_f8[ w0        & 0xFFu] * s, s_f8[(w0 >>  8) & 0xFFu] * s);
        out4[1] = pack_bf16x2_fast(s_f8[(w0 >> 16) & 0xFFu] * s, s_f8[ w0 >> 24         ] * s);
        out4[2] = pack_bf16x2_fast(s_f8[ w1        & 0xFFu] * s, s_f8[(w1 >>  8) & 0xFFu] * s);
        out4[3] = pack_bf16x2_fast(s_f8[(w1 >> 16) & 0xFFu] * s, s_f8[ w1 >> 24         ] * s);
        dst4[v_idx] = out4;
    }
}

// Vectorized 16-elem/thread MXFP8 -> BF16 (exact OCP MX [1, 32] scales for cols % 32 == 0, u32x4 load + 2x u32x4 stores)
extern "C" __global__ __launch_bounds__(256) void dequant_mxfp8_to_bf16_vec16(
    const unsigned char* __restrict__ fp8_weights,
    const unsigned char* __restrict__ ue8m0_scales,
    unsigned short* __restrict__ out_bf16,
    long long total_vec16
) {
    const long long v_idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (v_idx >= total_vec16) return;

    const float s = ue8m0_to_f32(ue8m0_scales[v_idx >> 1]);
    const u32x4 pk = reinterpret_cast<const u32x4*>(fp8_weights)[v_idx];
    const unsigned int w0 = pk[0];
    const unsigned int w1 = pk[1];
    const unsigned int w2 = pk[2];
    const unsigned int w3 = pk[3];

    u32x4 out0, out1;
    out0[0] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast( w0        & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast((w0 >>  8) & 0xFFu) * s);
    out0[1] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast((w0 >> 16) & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast( w0 >> 24         ) * s);
    out0[2] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast( w1        & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast((w1 >>  8) & 0xFFu) * s);
    out0[3] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast((w1 >> 16) & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast( w1 >> 24         ) * s);

    out1[0] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast( w2        & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast((w2 >>  8) & 0xFFu) * s);
    out1[1] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast((w2 >> 16) & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast( w2 >> 24         ) * s);
    out1[2] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast( w3        & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast((w3 >>  8) & 0xFFu) * s);
    out1[3] = pack_bf16x2_fast(f8_e4m3fn_to_f32_fast((w3 >> 16) & 0xFFu) * s,
                               f8_e4m3fn_to_f32_fast( w3 >> 24         ) * s);

    u32x4* dst4 = reinterpret_cast<u32x4*>(out_bf16);
    dst4[v_idx << 1]       = out0;
    dst4[(v_idx << 1) | 1] = out1;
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
    __shared__ int sh_counts[256];
    const bool use_sh = (e_chunk <= 256);
    if (use_sh) {
        for (int i = threadIdx.x; i < e_chunk; i += blockDim.x) {
            sh_counts[i] = 0;
        }
        __syncthreads();
    }

    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_assignments; idx += stride) {
        int e = topk_indices[idx] - e_start;
        if ((unsigned int)e < (unsigned int)e_chunk) {
            if (use_sh) {
                atomicAdd(&sh_counts[e], 1);
            } else {
                atomicAdd(&counts[e], 1);
            }
        }
    }

    if (use_sh) {
        __syncthreads();
        for (int i = threadIdx.x; i < e_chunk; i += blockDim.x) {
            int c = sh_counts[i];
            if (c > 0) {
                atomicAdd(&counts[i], c);
            }
        }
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
    __shared__ int sh_counts[256];
    __shared__ int sh_base[256];
    const bool use_sh = (e_chunk <= 256);
    const int total = T * K;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (use_sh) {
        for (int i = threadIdx.x; i < e_chunk; i += blockDim.x) {
            sh_counts[i] = 0;
        }
        __syncthreads();
    }

    int e = -1;
    int local_off = 0;
    if (idx < total) {
        int diff = topk_indices[idx] - e_start;
        if ((unsigned int)diff < (unsigned int)e_chunk) {
            e = diff;
            if (use_sh) {
                local_off = atomicAdd(&sh_counts[e], 1);
            }
        }
    }

    if (use_sh) {
        __syncthreads();
        for (int i = threadIdx.x; i < e_chunk; i += blockDim.x) {
            int c = sh_counts[i];
            if (c > 0) {
                sh_base[i] = atomicAdd(&cursors[i], c);
            }
        }
        __syncthreads();
    }

    if (e >= 0) {
        int pos = use_sh ? (sh_base[e] + local_off) : atomicAdd(&cursors[e], 1);
        int tok, kpos;
        if (K == 8) {
            tok = idx >> 3;
            kpos = idx & 7;
        } else {
            tok = idx / K;
            kpos = idx - tok * K;
        }
        sorted_token_ids[pos] = tok;
        sorted_topk_pos[pos]  = kpos;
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

// Vectorized 128-bit row-per-block Gather: 1 scalar token ID load per row, u32x4 copy, zero divisions
extern "C" __global__ void moe_gather_bf16_vec8(
    const unsigned short* __restrict__ x_bf16, // [T, D]
    const int* __restrict__ sorted_token_ids,  // [M_chunk]
    unsigned short* __restrict__ gathered_bf16,// [M_chunk, D]
    int M_chunk,
    int D
) {
    const int pos = blockIdx.x;
    if (pos >= M_chunk) return;
    const int t = sorted_token_ids[pos];
    const int D8 = D >> 3;
    const u32x4* src = reinterpret_cast<const u32x4*>(x_bf16 + (long long)t * D);
    u32x4* dst       = reinterpret_cast<u32x4*>(gathered_bf16 + (long long)pos * D);
    for (int v = threadIdx.x; v < D8; v += blockDim.x) {
        dst[v] = src[v];
    }
}

// Backward of Gather (row-per-block, zero divisions, pipelined BF16 preloads & coalesced FP32 L2 atomics)
extern "C" __global__ __launch_bounds__(256) void moe_gather_bwd_add_kernel(
    const unsigned short* __restrict__ d_gathered_bf16, // [M_chunk, D]
    const int* __restrict__ sorted_token_ids,           // [M_chunk]
    float* __restrict__ d_x_fp32,                       // [T, D]
    int M_chunk,
    int D
) {
    const int pos = blockIdx.x;
    if (pos >= M_chunk) return;
    const int t = sorted_token_ids[pos];
    const unsigned short* src = d_gathered_bf16 + (long long)pos * D;
    float* dst = d_x_fp32 + (long long)t * D;
    const int tid = threadIdx.x;
    if (D == 2304 && blockDim.x == 256) {
        unsigned short b0 = src[tid];
        unsigned short b1 = src[tid + 256];
        unsigned short b2 = src[tid + 512];
        unsigned short b3 = src[tid + 768];
        unsigned short b4 = src[tid + 1024];
        unsigned short b5 = src[tid + 1280];
        unsigned short b6 = src[tid + 1536];
        unsigned short b7 = src[tid + 1792];
        unsigned short b8 = src[tid + 2048];
        fast_atomic_add_f32(&dst[tid],        bf16_to_f32(b0));
        fast_atomic_add_f32(&dst[tid + 256],  bf16_to_f32(b1));
        fast_atomic_add_f32(&dst[tid + 512],  bf16_to_f32(b2));
        fast_atomic_add_f32(&dst[tid + 768],  bf16_to_f32(b3));
        fast_atomic_add_f32(&dst[tid + 1024], bf16_to_f32(b4));
        fast_atomic_add_f32(&dst[tid + 1280], bf16_to_f32(b5));
        fast_atomic_add_f32(&dst[tid + 1536], bf16_to_f32(b6));
        fast_atomic_add_f32(&dst[tid + 1792], bf16_to_f32(b7));
        fast_atomic_add_f32(&dst[tid + 2048], bf16_to_f32(b8));
        return;
    }
    const int stride = blockDim.x;
    int d = tid;
    for (; d + 3 * stride < D; d += 4 * stride) {
        unsigned short b0 = src[d];
        unsigned short b1 = src[d + stride];
        unsigned short b2 = src[d + 2 * stride];
        unsigned short b3 = src[d + 3 * stride];
        fast_atomic_add_f32(&dst[d],              bf16_to_f32(b0));
        fast_atomic_add_f32(&dst[d + stride],     bf16_to_f32(b1));
        fast_atomic_add_f32(&dst[d + 2 * stride], bf16_to_f32(b2));
        fast_atomic_add_f32(&dst[d + 3 * stride], bf16_to_f32(b3));
    }
    for (; d < D; d += stride) {
        fast_atomic_add_f32(&dst[d], bf16_to_f32(src[d]));
    }
}

// Weighted Scatter-Add Forward (row-per-block, zero divisions, pipelined BF16 preloads & coalesced FP32 L2 atomics)
extern "C" __global__ __launch_bounds__(256) void moe_scatter_add_fwd_kernel(
    const unsigned short* __restrict__ expert_out_bf16, // [M_chunk, D]
    const int* __restrict__ sorted_token_ids,           // [M_chunk]
    const float* __restrict__ sorted_weights,           // [M_chunk]
    float* __restrict__ out_fp32,                       // [T, D]
    int M_chunk,
    int D
) {
    const int pos = blockIdx.x;
    if (pos >= M_chunk) return;
    const int t = sorted_token_ids[pos];
    const float w = sorted_weights[pos];
    const unsigned short* src = expert_out_bf16 + (long long)pos * D;
    float* dst = out_fp32 + (long long)t * D;
    const int tid = threadIdx.x;
    if (D == 2304 && blockDim.x == 256) {
        unsigned short b0 = src[tid];
        unsigned short b1 = src[tid + 256];
        unsigned short b2 = src[tid + 512];
        unsigned short b3 = src[tid + 768];
        unsigned short b4 = src[tid + 1024];
        unsigned short b5 = src[tid + 1280];
        unsigned short b6 = src[tid + 1536];
        unsigned short b7 = src[tid + 1792];
        unsigned short b8 = src[tid + 2048];
        fast_atomic_add_f32(&dst[tid],        bf16_to_f32(b0) * w);
        fast_atomic_add_f32(&dst[tid + 256],  bf16_to_f32(b1) * w);
        fast_atomic_add_f32(&dst[tid + 512],  bf16_to_f32(b2) * w);
        fast_atomic_add_f32(&dst[tid + 768],  bf16_to_f32(b3) * w);
        fast_atomic_add_f32(&dst[tid + 1024], bf16_to_f32(b4) * w);
        fast_atomic_add_f32(&dst[tid + 1280], bf16_to_f32(b5) * w);
        fast_atomic_add_f32(&dst[tid + 1536], bf16_to_f32(b6) * w);
        fast_atomic_add_f32(&dst[tid + 1792], bf16_to_f32(b7) * w);
        fast_atomic_add_f32(&dst[tid + 2048], bf16_to_f32(b8) * w);
        return;
    }
    const int stride = blockDim.x;
    int d = tid;
    for (; d + 3 * stride < D; d += 4 * stride) {
        unsigned short b0 = src[d];
        unsigned short b1 = src[d + stride];
        unsigned short b2 = src[d + 2 * stride];
        unsigned short b3 = src[d + 3 * stride];
        fast_atomic_add_f32(&dst[d],              bf16_to_f32(b0) * w);
        fast_atomic_add_f32(&dst[d + stride],     bf16_to_f32(b1) * w);
        fast_atomic_add_f32(&dst[d + 2 * stride], bf16_to_f32(b2) * w);
        fast_atomic_add_f32(&dst[d + 3 * stride], bf16_to_f32(b3) * w);
    }
    for (; d < D; d += stride) {
        fast_atomic_add_f32(&dst[d], bf16_to_f32(src[d]) * w);
    }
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
    const bool can_vec8 =
        ((D & 7) == 0) &&
        ((((unsigned long long)row_dout | (unsigned long long)row_eout | (unsigned long long)row_deout) & 15ULL) == 0ULL);

    if (can_vec8) {
        const int D8 = D >> 3;
        const u32x4* dout4 = reinterpret_cast<const u32x4*>(row_dout);
        const u32x4* eout4 = reinterpret_cast<const u32x4*>(row_eout);
        u32x4* deout4      = reinterpret_cast<u32x4*>(row_deout);
        float p0 = 0.0f;
        float p1 = 0.0f;
        for (int v = threadIdx.x; v < D8; v += blockDim.x) {
            u32x4 gv = dout4[v];
            u32x4 yv = eout4[v];
            u32x4 ov;
            p0 = dot2_f32_bf16(gv[0], yv[0], p0);
            p1 = dot2_f32_bf16(gv[1], yv[1], p1);
            p0 = dot2_f32_bf16(gv[2], yv[2], p0);
            p1 = dot2_f32_bf16(gv[3], yv[3], p1);
            ov[0] = pack_bf16x2(bf16_lo_to_f32(gv[0]) * w, bf16_hi_to_f32(gv[0]) * w);
            ov[1] = pack_bf16x2(bf16_lo_to_f32(gv[1]) * w, bf16_hi_to_f32(gv[1]) * w);
            ov[2] = pack_bf16x2(bf16_lo_to_f32(gv[2]) * w, bf16_hi_to_f32(gv[2]) * w);
            ov[3] = pack_bf16x2(bf16_lo_to_f32(gv[3]) * w, bf16_hi_to_f32(gv[3]) * w);
            deout4[v] = ov;
        }
        partial = p0 + p1;
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float g = bf16_to_f32(row_dout[d]);
            float y = bf16_to_f32(row_eout[d]);
            row_deout[d] = f32_to_bf16(g * w);
            partial = fmaf(g, y, partial);
        }
    }

    // Block reduction across Wave32 warps (supports up to 16 warps = 512 threads, e.g. 288 for D=2304)
    __shared__ float warp_sums[16];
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
__device__ __forceinline__ float swiglu_softcap_elem_fwd(
    float g, float u, float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap
) {
    const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32(g * inv_gate_cap)) : g;
    const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32(u * inv_up_cap))     : u;
    const float sig  = fast_sigmoid_f32(g);
    return g_sc * sig * u_sc;
}

__device__ __forceinline__ void swiglu_softcap_elem_bwd(
    float g, float u, float da,
    float gate_cap, float inv_gate_cap, float up_cap, float inv_up_cap,
    float& dg, float& du
) {
    float g_sc, dg_sc;
    if (gate_cap > 0.0f) {
        float tg = fast_tanh_f32(g * inv_gate_cap);
        g_sc = gate_cap * tg;
        dg_sc = 1.0f - tg * tg;
    } else {
        g_sc = g;
        dg_sc = 1.0f;
    }

    float u_sc, du_sc;
    if (up_cap > 0.0f) {
        float tu = fast_tanh_f32(u * inv_up_cap);
        u_sc = up_cap * tu;
        du_sc = 1.0f - tu * tu;
    } else {
        u_sc = u;
        du_sc = 1.0f;
    }

    const float sig = fast_sigmoid_f32(g);
    dg = da * u_sc * (dg_sc * sig + g_sc * sig * (1.0f - sig));
    du = da * (g_sc * sig) * du_sc;
}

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
    const float inv_gc = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float inv_uc = (up_cap > 0.0f)   ? (1.0f / up_cap)   : 0.0f;

    const float g = bf16_to_f32(gate_up_bf16[base + i]);
    const float u = bf16_to_f32(gate_up_bf16[base + I + i]);
    act_bf16[idx] = f32_to_bf16(swiglu_softcap_elem_fwd(g, u, gate_cap, inv_gc, up_cap, inv_uc));
}

__device__ __forceinline__ float swiglu_softcap_elem_fwd_fast(
    float g, float u, float gate_cap, float neg2_log2e_inv_gc, float up_cap, float neg2_log2e_inv_uc
) {
    const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_scaled_f32(g, neg2_log2e_inv_gc)) : g;
    const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_scaled_f32(u, neg2_log2e_inv_uc))   : u;
    const float sig  = fast_sigmoid_f32(g);
    return g_sc * sig * u_sc;
}

__device__ __forceinline__ void swiglu_softcap_elem_bwd_fast(
    float g, float u, float da,
    float gate_cap, float neg2_log2e_inv_gc, float up_cap, float neg2_log2e_inv_uc,
    float& dg, float& du
) {
    float g_sc, dg_sc;
    if (gate_cap > 0.0f) {
        float tg = fast_tanh_scaled_f32(g, neg2_log2e_inv_gc);
        g_sc = gate_cap * tg;
        dg_sc = 1.0f - tg * tg;
    } else {
        g_sc = g;
        dg_sc = 1.0f;
    }

    float u_sc, du_sc;
    if (up_cap > 0.0f) {
        float tu = fast_tanh_scaled_f32(u, neg2_log2e_inv_uc);
        u_sc = up_cap * tu;
        du_sc = 1.0f - tu * tu;
    } else {
        u_sc = u;
        du_sc = 1.0f;
    }

    const float sig = fast_sigmoid_f32(g);
    dg = da * u_sc * (dg_sc * sig + g_sc * sig * (1.0f - sig));
    du = da * (g_sc * sig) * du_sc;
}

// Vectorized 128-bit SwiGLU Forward (row-per-block or 2-row-per-block for I=1152 with 0 idle lanes)
extern "C" __global__ __launch_bounds__(288) void moe_swiglu_softcap_fwd_vec8(
    const unsigned short* __restrict__ gate_up_bf16, // [M, 2 * I]
    unsigned short* __restrict__ act_bf16,           // [M, I]
    int M,
    int I,
    float gate_cap,
    float up_cap
) {
    const float k_gc = (gate_cap > 0.0f) ? (-2.8853900817779268147f / gate_cap) : 0.0f;
    const float k_uc = (up_cap > 0.0f)   ? (-2.8853900817779268147f / up_cap)   : 0.0f;

    if (I == 1152 && blockDim.x == 288) {
        const int half_row = (threadIdx.x >= 144) ? 1 : 0;
        const int m = (blockIdx.x << 1) + half_row;
        if (m >= M) return;
        const int v = half_row ? (threadIdx.x - 144) : threadIdx.x;
        const unsigned short* row_gu = gate_up_bf16 + (long long)m * 2304LL;
        const u32x4 gv = reinterpret_cast<const u32x4*>(row_gu)[v];
        const u32x4 uv = reinterpret_cast<const u32x4*>(row_gu + 1152)[v];
        u32x4 ov;
        ov[0] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[0]), bf16_lo_to_f32(uv[0]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[0]), bf16_hi_to_f32(uv[0]), gate_cap, k_gc, up_cap, k_uc));
        ov[1] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[1]), bf16_lo_to_f32(uv[1]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[1]), bf16_hi_to_f32(uv[1]), gate_cap, k_gc, up_cap, k_uc));
        ov[2] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[2]), bf16_lo_to_f32(uv[2]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[2]), bf16_hi_to_f32(uv[2]), gate_cap, k_gc, up_cap, k_uc));
        ov[3] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[3]), bf16_lo_to_f32(uv[3]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[3]), bf16_hi_to_f32(uv[3]), gate_cap, k_gc, up_cap, k_uc));
        reinterpret_cast<u32x4*>(act_bf16 + (long long)m * 1152LL)[v] = ov;
        return;
    }

    const int m = blockIdx.x;
    if (m >= M) return;

    const int I8 = I >> 3;
    const unsigned short* row_gu = gate_up_bf16 + (long long)m * (2LL * I);
    const u32x4* g4 = reinterpret_cast<const u32x4*>(row_gu);
    const u32x4* u4 = reinterpret_cast<const u32x4*>(row_gu + I);
    u32x4* out4     = reinterpret_cast<u32x4*>(act_bf16 + (long long)m * I);

    for (int v = threadIdx.x; v < I8; v += blockDim.x) {
        u32x4 gv = g4[v];
        u32x4 uv = u4[v];
        u32x4 ov;
        ov[0] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[0]), bf16_lo_to_f32(uv[0]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[0]), bf16_hi_to_f32(uv[0]), gate_cap, k_gc, up_cap, k_uc));
        ov[1] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[1]), bf16_lo_to_f32(uv[1]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[1]), bf16_hi_to_f32(uv[1]), gate_cap, k_gc, up_cap, k_uc));
        ov[2] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[2]), bf16_lo_to_f32(uv[2]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[2]), bf16_hi_to_f32(uv[2]), gate_cap, k_gc, up_cap, k_uc));
        ov[3] = pack_bf16x2_fast(
            swiglu_softcap_elem_fwd_fast(bf16_lo_to_f32(gv[3]), bf16_lo_to_f32(uv[3]), gate_cap, k_gc, up_cap, k_uc),
            swiglu_softcap_elem_fwd_fast(bf16_hi_to_f32(gv[3]), bf16_hi_to_f32(uv[3]), gate_cap, k_gc, up_cap, k_uc));
        out4[v] = ov;
    }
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
    const float inv_gc = (gate_cap > 0.0f) ? (1.0f / gate_cap) : 0.0f;
    const float inv_uc = (up_cap > 0.0f)   ? (1.0f / up_cap)   : 0.0f;

    const float g  = bf16_to_f32(gate_up_bf16[base + i]);
    const float u  = bf16_to_f32(gate_up_bf16[base + I + i]);
    const float da = bf16_to_f32(d_act_bf16[idx]);

    float dg, du;
    swiglu_softcap_elem_bwd(g, u, da, gate_cap, inv_gc, up_cap, inv_uc, dg, du);

    d_gate_up_bf16[base + i]     = f32_to_bf16(dg);
    d_gate_up_bf16[base + I + i] = f32_to_bf16(du);
}

// Vectorized 128-bit SwiGLU Backward (row-per-block or 2-row-per-block for I=1152, safe in-place)
extern "C" __global__ __launch_bounds__(288) void moe_swiglu_softcap_bwd_vec8(
    const unsigned short* __restrict__ gate_up_bf16, // [M, 2 * I]
    const unsigned short* __restrict__ d_act_bf16,   // [M, I]
    unsigned short* __restrict__ d_gate_up_bf16,     // [M, 2 * I]
    int M,
    int I,
    float gate_cap,
    float up_cap
) {
    const float k_gc = (gate_cap > 0.0f) ? (-2.8853900817779268147f / gate_cap) : 0.0f;
    const float k_uc = (up_cap > 0.0f)   ? (-2.8853900817779268147f / up_cap)   : 0.0f;

    if (I == 1152 && blockDim.x == 288) {
        const int half_row = (threadIdx.x >= 144) ? 1 : 0;
        const int m = (blockIdx.x << 1) + half_row;
        if (m >= M) return;
        const int v = half_row ? (threadIdx.x - 144) : threadIdx.x;
        const unsigned short* row_gu = gate_up_bf16 + (long long)m * 2304LL;
        unsigned short* row_dgu      = d_gate_up_bf16 + (long long)m * 2304LL;
        const u32x4 gv  = reinterpret_cast<const u32x4*>(row_gu)[v];
        const u32x4 uv  = reinterpret_cast<const u32x4*>(row_gu + 1152)[v];
        const u32x4 dav = reinterpret_cast<const u32x4*>(d_act_bf16 + (long long)m * 1152LL)[v];
        u32x4 dgv, duv;
        float dg0, du0, dg1, du1;

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[0]), bf16_lo_to_f32(uv[0]), bf16_lo_to_f32(dav[0]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[0]), bf16_hi_to_f32(uv[0]), bf16_hi_to_f32(dav[0]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[0] = pack_bf16x2_fast(dg0, dg1);
        duv[0] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[1]), bf16_lo_to_f32(uv[1]), bf16_lo_to_f32(dav[1]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[1]), bf16_hi_to_f32(uv[1]), bf16_hi_to_f32(dav[1]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[1] = pack_bf16x2_fast(dg0, dg1);
        duv[1] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[2]), bf16_lo_to_f32(uv[2]), bf16_lo_to_f32(dav[2]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[2]), bf16_hi_to_f32(uv[2]), bf16_hi_to_f32(dav[2]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[2] = pack_bf16x2_fast(dg0, dg1);
        duv[2] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[3]), bf16_lo_to_f32(uv[3]), bf16_lo_to_f32(dav[3]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[3]), bf16_hi_to_f32(uv[3]), bf16_hi_to_f32(dav[3]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[3] = pack_bf16x2_fast(dg0, dg1);
        duv[3] = pack_bf16x2_fast(du0, du1);

        reinterpret_cast<u32x4*>(row_dgu)[v]        = dgv;
        reinterpret_cast<u32x4*>(row_dgu + 1152)[v] = duv;
        return;
    }

    const int m = blockIdx.x;
    if (m >= M) return;

    const int I8 = I >> 3;
    const unsigned short* row_gu = gate_up_bf16 + (long long)m * (2LL * I);
    unsigned short* row_dgu      = d_gate_up_bf16 + (long long)m * (2LL * I);
    const u32x4* g4  = reinterpret_cast<const u32x4*>(row_gu);
    const u32x4* u4  = reinterpret_cast<const u32x4*>(row_gu + I);
    const u32x4* da4 = reinterpret_cast<const u32x4*>(d_act_bf16 + (long long)m * I);
    u32x4* dg4       = reinterpret_cast<u32x4*>(row_dgu);
    u32x4* du4       = reinterpret_cast<u32x4*>(row_dgu + I);

    for (int v = threadIdx.x; v < I8; v += blockDim.x) {
        u32x4 gv  = g4[v];
        u32x4 uv  = u4[v];
        u32x4 dav = da4[v];
        u32x4 dgv, duv;
        float dg0, du0, dg1, du1;

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[0]), bf16_lo_to_f32(uv[0]), bf16_lo_to_f32(dav[0]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[0]), bf16_hi_to_f32(uv[0]), bf16_hi_to_f32(dav[0]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[0] = pack_bf16x2_fast(dg0, dg1);
        duv[0] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[1]), bf16_lo_to_f32(uv[1]), bf16_lo_to_f32(dav[1]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[1]), bf16_hi_to_f32(uv[1]), bf16_hi_to_f32(dav[1]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[1] = pack_bf16x2_fast(dg0, dg1);
        duv[1] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[2]), bf16_lo_to_f32(uv[2]), bf16_lo_to_f32(dav[2]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[2]), bf16_hi_to_f32(uv[2]), bf16_hi_to_f32(dav[2]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[2] = pack_bf16x2_fast(dg0, dg1);
        duv[2] = pack_bf16x2_fast(du0, du1);

        swiglu_softcap_elem_bwd_fast(bf16_lo_to_f32(gv[3]), bf16_lo_to_f32(uv[3]), bf16_lo_to_f32(dav[3]), gate_cap, k_gc, up_cap, k_uc, dg0, du0);
        swiglu_softcap_elem_bwd_fast(bf16_hi_to_f32(gv[3]), bf16_hi_to_f32(uv[3]), bf16_hi_to_f32(dav[3]), gate_cap, k_gc, up_cap, k_uc, dg1, du1);
        dgv[3] = pack_bf16x2_fast(dg0, dg1);
        duv[3] = pack_bf16x2_fast(du0, du1);

        dg4[v] = dgv;
        du4[v] = duv;
    }
}

// Coalesced 128-bit FP32 -> 64-bit BF16 (512B/wave contiguous load + 256B/wave contiguous store, zero stride-2 gap)
extern "C" __global__ __launch_bounds__(256) void fp32_to_bf16_vec4(
    const float* __restrict__ in_fp32,
    unsigned short* __restrict__ out_bf16,
    long long N4
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= N4) return;
    f32x4 a = reinterpret_cast<const f32x4*>(in_fp32)[idx];
    u32x2 out2;
    out2[0] = pack_bf16x2(a[0], a[1]);
    out2[1] = pack_bf16x2(a[2], a[3]);
    reinterpret_cast<u32x2*>(out_bf16)[idx] = out2;
}

// Coalesced 64-bit BF16 -> 128-bit FP32 (256B/wave contiguous load + 512B/wave contiguous store, zero stride-2 gap)
extern "C" __global__ __launch_bounds__(256) void bf16_to_fp32_vec4(
    const unsigned short* __restrict__ in_bf16,
    float* __restrict__ out_fp32,
    long long N4
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= N4) return;
    u32x2 pk = reinterpret_cast<const u32x2*>(in_bf16)[idx];
    f32x4 a;
    a[0] = bf16_lo_to_f32(pk[0]);
    a[1] = bf16_hi_to_f32(pk[0]);
    a[2] = bf16_lo_to_f32(pk[1]);
    a[3] = bf16_hi_to_f32(pk[1]);
    reinterpret_cast<f32x4*>(out_fp32)[idx] = a;
}

// Utility conversion kernels (scalar fallback + 128-bit vectorized vec8)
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

extern "C" __global__ void fp32_to_bf16_vec8(
    const float* __restrict__ in_fp32,
    unsigned short* __restrict__ out_bf16,
    long long N8
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= N8) return;
    const f32x4* in4 = reinterpret_cast<const f32x4*>(in_fp32);
    f32x4 a = in4[idx << 1];
    f32x4 b = in4[(idx << 1) | 1];
    u32x4 out4;
    out4[0] = pack_bf16x2(a[0], a[1]);
    out4[1] = pack_bf16x2(a[2], a[3]);
    out4[2] = pack_bf16x2(b[0], b[1]);
    out4[3] = pack_bf16x2(b[2], b[3]);
    reinterpret_cast<u32x4*>(out_bf16)[idx] = out4;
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

extern "C" __global__ void bf16_to_fp32_vec8(
    const unsigned short* __restrict__ in_bf16,
    float* __restrict__ out_fp32,
    long long N8
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= N8) return;
    u32x4 pk = reinterpret_cast<const u32x4*>(in_bf16)[idx];
    f32x4 a, b;
    a[0] = bf16_lo_to_f32(pk[0]);
    a[1] = bf16_hi_to_f32(pk[0]);
    a[2] = bf16_lo_to_f32(pk[1]);
    a[3] = bf16_hi_to_f32(pk[1]);
    b[0] = bf16_lo_to_f32(pk[2]);
    b[1] = bf16_hi_to_f32(pk[2]);
    b[2] = bf16_lo_to_f32(pk[3]);
    b[3] = bf16_hi_to_f32(pk[3]);
    f32x4* out4 = reinterpret_cast<f32x4*>(out_fp32);
    out4[idx << 1]       = a;
    out4[(idx << 1) | 1] = b;
}

// ============================================================================
// 6. Selective Fused T=1 Decode MoE (BF16 / NVFP4 / MXFP8, Zero Host Syncs)
// ============================================================================

__device__ __forceinline__ float dot_bf16_row_lane32(
    const unsigned short* __restrict__ s_x,
    const unsigned short* __restrict__ row_w,
    int K_dim,
    int lane
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (((K_dim & 7) == 0) && ((((unsigned long long)row_w) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w4 = reinterpret_cast<const u32x4*>(row_w);
        const int n_vec = K_dim >> 3;
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 xv = x4[v];
            u32x4 wv = w4[v];
            acc0 = fmaf(bf16_lo_to_f32(xv[0]), bf16_lo_to_f32(wv[0]), acc0);
            acc1 = fmaf(bf16_hi_to_f32(xv[0]), bf16_hi_to_f32(wv[0]), acc1);
            acc0 = fmaf(bf16_lo_to_f32(xv[1]), bf16_lo_to_f32(wv[1]), acc0);
            acc1 = fmaf(bf16_hi_to_f32(xv[1]), bf16_hi_to_f32(wv[1]), acc1);
            acc0 = fmaf(bf16_lo_to_f32(xv[2]), bf16_lo_to_f32(wv[2]), acc0);
            acc1 = fmaf(bf16_hi_to_f32(xv[2]), bf16_hi_to_f32(wv[2]), acc1);
            acc0 = fmaf(bf16_lo_to_f32(xv[3]), bf16_lo_to_f32(wv[3]), acc0);
            acc1 = fmaf(bf16_hi_to_f32(xv[3]), bf16_hi_to_f32(wv[3]), acc1);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            acc0 = fmaf(bf16_to_f32(s_x[k]), bf16_to_f32(row_w[k]), acc0);
        }
    }
    return acc0 + acc1;
}

__device__ __forceinline__ float dot_bf16_row_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned short* __restrict__ row_w,
    int K_dim,
    int lane
) {
    return warp_reduce_sum_32(dot_bf16_row_lane32(s_x, row_w, K_dim, lane));
}

__device__ __forceinline__ float dot_nvfp4_row_lane32(
    const unsigned short* __restrict__ s_x,
    const float* __restrict__ s_e2m1,
    const unsigned char* __restrict__ row_packed, // [K_dim / 2]
    const unsigned char* __restrict__ row_scales, // [K_dim / 16]
    int K_dim,
    int lane
) {
    float acc = 0.0f;
    const int n_blocks = K_dim >> 4; // K_dim / 16
    const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
    const bool aligned8 = ((((unsigned long long)row_packed) & 7ULL) == 0ULL);
    for (int b = lane; b < n_blocks; b += 32) {
        const float scale = f8_e4m3fn_to_f32_fast((unsigned int)row_scales[b]);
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
        float d0 = 0.0f;
        float d1 = 0.0f;
        d0 = fmaf(bf16_lo_to_f32(xlo[0]), s_e2m1[w0 & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xlo[0]), s_e2m1[(w0 >>  4) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xlo[1]), s_e2m1[(w0 >>  8) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xlo[1]), s_e2m1[(w0 >> 12) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xlo[2]), s_e2m1[(w0 >> 16) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xlo[2]), s_e2m1[(w0 >> 20) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xlo[3]), s_e2m1[(w0 >> 24) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xlo[3]), s_e2m1[(w0 >> 28) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xhi[0]), s_e2m1[w1 & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xhi[0]), s_e2m1[(w1 >>  4) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xhi[1]), s_e2m1[(w1 >>  8) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xhi[1]), s_e2m1[(w1 >> 12) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xhi[2]), s_e2m1[(w1 >> 16) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xhi[2]), s_e2m1[(w1 >> 20) & 0xFu], d1);
        d0 = fmaf(bf16_lo_to_f32(xhi[3]), s_e2m1[(w1 >> 24) & 0xFu], d0);
        d1 = fmaf(bf16_hi_to_f32(xhi[3]), s_e2m1[(w1 >> 28) & 0xFu], d1);
        acc = fmaf(d0 + d1, scale, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_mxfp8_row_lane32(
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
        const int n_vec = K_dim >> 4; // 16 elements per vector; all 16 share the same OCP [1,32] scale
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 pk = w4[v];
            u32x4 xlo = x4[v << 1];
            u32x4 xhi = x4[(v << 1) | 1];
            const float s = ue8m0_to_f32(row_scales[v >> 1]);
            float d0 = 0.0f;
            float d1 = 0.0f;
            d0 = fmaf(bf16_lo_to_f32(xlo[0]), f8_e4m3fn_to_f32_fast( pk[0]        & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xlo[0]), f8_e4m3fn_to_f32_fast((pk[0] >>  8) & 0xFFu), d1);
            d0 = fmaf(bf16_lo_to_f32(xlo[1]), f8_e4m3fn_to_f32_fast((pk[0] >> 16) & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xlo[1]), f8_e4m3fn_to_f32_fast( pk[0] >> 24         ), d1);
            d0 = fmaf(bf16_lo_to_f32(xlo[2]), f8_e4m3fn_to_f32_fast( pk[1]        & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xlo[2]), f8_e4m3fn_to_f32_fast((pk[1] >>  8) & 0xFFu), d1);
            d0 = fmaf(bf16_lo_to_f32(xlo[3]), f8_e4m3fn_to_f32_fast((pk[1] >> 16) & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xlo[3]), f8_e4m3fn_to_f32_fast( pk[1] >> 24         ), d1);
            d0 = fmaf(bf16_lo_to_f32(xhi[0]), f8_e4m3fn_to_f32_fast( pk[2]        & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xhi[0]), f8_e4m3fn_to_f32_fast((pk[2] >>  8) & 0xFFu), d1);
            d0 = fmaf(bf16_lo_to_f32(xhi[1]), f8_e4m3fn_to_f32_fast((pk[2] >> 16) & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xhi[1]), f8_e4m3fn_to_f32_fast( pk[2] >> 24         ), d1);
            d0 = fmaf(bf16_lo_to_f32(xhi[2]), f8_e4m3fn_to_f32_fast( pk[3]        & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xhi[2]), f8_e4m3fn_to_f32_fast((pk[3] >>  8) & 0xFFu), d1);
            d0 = fmaf(bf16_lo_to_f32(xhi[3]), f8_e4m3fn_to_f32_fast((pk[3] >> 16) & 0xFFu), d0);
            d1 = fmaf(bf16_hi_to_f32(xhi[3]), f8_e4m3fn_to_f32_fast( pk[3] >> 24         ), d1);
            acc = fmaf(d0 + d1, s, acc);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            const float s = ue8m0_to_f32(row_scales[k >> 5]);
            acc = fmaf(bf16_to_f32(s_x[k]), f8_e4m3fn_to_f32(row_fp8[k]) * s, acc);
        }
    }
    return acc;
}

__device__ __forceinline__ void load_bf16_to_lds(
    unsigned short* __restrict__ s_dst,
    const unsigned short* __restrict__ g_src,
    int n
) {
    if (((n & 7) == 0) && ((((unsigned long long)g_src) & 15ULL) == 0ULL)) {
        const int n8 = n >> 3;
        const u32x4* src4 = reinterpret_cast<const u32x4*>(g_src);
        u32x4* dst4 = reinterpret_cast<u32x4*>(s_dst);
        for (int v = threadIdx.x; v < n8; v += blockDim.x) {
            dst4[v] = src4[v];
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            s_dst[i] = g_src[i];
        }
    }
}

__device__ __forceinline__ void dot_bf16_pair_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned short* __restrict__ row_w0,
    const unsigned short* __restrict__ row_w1,
    int K_dim,
    int lane,
    float& out0,
    float& out1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (((K_dim & 7) == 0) && ((((unsigned long long)row_w0 | (unsigned long long)row_w1) & 15ULL) == 0ULL)) {
        const u32x4* x4  = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* w04 = reinterpret_cast<const u32x4*>(row_w0);
        const u32x4* w14 = reinterpret_cast<const u32x4*>(row_w1);
        const int n_vec = K_dim >> 3;
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 xv  = x4[v];
            u32x4 w0v = w04[v];
            u32x4 w1v = w14[v];
            float x0 = bf16_lo_to_f32(xv[0]), x1 = bf16_hi_to_f32(xv[0]);
            float x2 = bf16_lo_to_f32(xv[1]), x3 = bf16_hi_to_f32(xv[1]);
            float x4f = bf16_lo_to_f32(xv[2]), x5 = bf16_hi_to_f32(xv[2]);
            float x6 = bf16_lo_to_f32(xv[3]), x7 = bf16_hi_to_f32(xv[3]);

            acc0 = fmaf(x0, bf16_lo_to_f32(w0v[0]), acc0);
            acc0 = fmaf(x1, bf16_hi_to_f32(w0v[0]), acc0);
            acc0 = fmaf(x2, bf16_lo_to_f32(w0v[1]), acc0);
            acc0 = fmaf(x3, bf16_hi_to_f32(w0v[1]), acc0);
            acc0 = fmaf(x4f, bf16_lo_to_f32(w0v[2]), acc0);
            acc0 = fmaf(x5, bf16_hi_to_f32(w0v[2]), acc0);
            acc0 = fmaf(x6, bf16_lo_to_f32(w0v[3]), acc0);
            acc0 = fmaf(x7, bf16_hi_to_f32(w0v[3]), acc0);

            acc1 = fmaf(x0, bf16_lo_to_f32(w1v[0]), acc1);
            acc1 = fmaf(x1, bf16_hi_to_f32(w1v[0]), acc1);
            acc1 = fmaf(x2, bf16_lo_to_f32(w1v[1]), acc1);
            acc1 = fmaf(x3, bf16_hi_to_f32(w1v[1]), acc1);
            acc1 = fmaf(x4f, bf16_lo_to_f32(w1v[2]), acc1);
            acc1 = fmaf(x5, bf16_hi_to_f32(w1v[2]), acc1);
            acc1 = fmaf(x6, bf16_lo_to_f32(w1v[3]), acc1);
            acc1 = fmaf(x7, bf16_hi_to_f32(w1v[3]), acc1);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            float xv = bf16_to_f32(s_x[k]);
            acc0 = fmaf(xv, bf16_to_f32(row_w0[k]), acc0);
            acc1 = fmaf(xv, bf16_to_f32(row_w1[k]), acc1);
        }
    }
    out0 = warp_reduce_sum_32(acc0);
    out1 = warp_reduce_sum_32(acc1);
}

__device__ __forceinline__ void dot_nvfp4_pair_warp32(
    const unsigned short* __restrict__ s_x,
    const float* __restrict__ s_e2m1,
    const unsigned char* __restrict__ row_packed0,
    const unsigned char* __restrict__ row_scales0,
    const unsigned char* __restrict__ row_packed1,
    const unsigned char* __restrict__ row_scales1,
    float o_scale,
    int K_dim,
    int lane,
    float& out0,
    float& out1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int n_blocks = K_dim >> 4;
    const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
    const bool aligned8 = ((((unsigned long long)row_packed0 | (unsigned long long)row_packed1) & 7ULL) == 0ULL);
    for (int b = lane; b < n_blocks; b += 32) {
        const float s0 = f8_e4m3fn_to_f32_fast((unsigned int)row_scales0[b]);
        const float s1 = f8_e4m3fn_to_f32_fast((unsigned int)row_scales1[b]);
        unsigned int a0, a1, b0, b1;
        if (aligned8) {
            u32x2 pa = reinterpret_cast<const u32x2*>(row_packed0)[b];
            u32x2 pb = reinterpret_cast<const u32x2*>(row_packed1)[b];
            a0 = pa[0]; a1 = pa[1];
            b0 = pb[0]; b1 = pb[1];
        } else {
            const unsigned char* p0 = row_packed0 + (b << 3);
            const unsigned char* p1 = row_packed1 + (b << 3);
            a0 = (unsigned int)p0[0] | ((unsigned int)p0[1] << 8) | ((unsigned int)p0[2] << 16) | ((unsigned int)p0[3] << 24);
            a1 = (unsigned int)p0[4] | ((unsigned int)p0[5] << 8) | ((unsigned int)p0[6] << 16) | ((unsigned int)p0[7] << 24);
            b0 = (unsigned int)p1[0] | ((unsigned int)p1[1] << 8) | ((unsigned int)p1[2] << 16) | ((unsigned int)p1[3] << 24);
            b1 = (unsigned int)p1[4] | ((unsigned int)p1[5] << 8) | ((unsigned int)p1[6] << 16) | ((unsigned int)p1[7] << 24);
        }
        u32x4 xlo = x4[b << 1];
        u32x4 xhi = x4[(b << 1) | 1];
        float d0a = 0.0f, d0b = 0.0f, d1a = 0.0f, d1b = 0.0f;
        float v;
        v = bf16_lo_to_f32(xlo[0]); d0a = fmaf(v, s_e2m1[ a0        & 0xFu], d0a); d1a = fmaf(v, s_e2m1[ b0        & 0xFu], d1a);
        v = bf16_hi_to_f32(xlo[0]); d0b = fmaf(v, s_e2m1[(a0 >>  4) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b0 >>  4) & 0xFu], d1b);
        v = bf16_lo_to_f32(xlo[1]); d0a = fmaf(v, s_e2m1[(a0 >>  8) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b0 >>  8) & 0xFu], d1a);
        v = bf16_hi_to_f32(xlo[1]); d0b = fmaf(v, s_e2m1[(a0 >> 12) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b0 >> 12) & 0xFu], d1b);
        v = bf16_lo_to_f32(xlo[2]); d0a = fmaf(v, s_e2m1[(a0 >> 16) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b0 >> 16) & 0xFu], d1a);
        v = bf16_hi_to_f32(xlo[2]); d0b = fmaf(v, s_e2m1[(a0 >> 20) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b0 >> 20) & 0xFu], d1b);
        v = bf16_lo_to_f32(xlo[3]); d0a = fmaf(v, s_e2m1[(a0 >> 24) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b0 >> 24) & 0xFu], d1a);
        v = bf16_hi_to_f32(xlo[3]); d0b = fmaf(v, s_e2m1[(a0 >> 28) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b0 >> 28) & 0xFu], d1b);
        v = bf16_lo_to_f32(xhi[0]); d0a = fmaf(v, s_e2m1[ a1        & 0xFu], d0a); d1a = fmaf(v, s_e2m1[ b1        & 0xFu], d1a);
        v = bf16_hi_to_f32(xhi[0]); d0b = fmaf(v, s_e2m1[(a1 >>  4) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b1 >>  4) & 0xFu], d1b);
        v = bf16_lo_to_f32(xhi[1]); d0a = fmaf(v, s_e2m1[(a1 >>  8) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b1 >>  8) & 0xFu], d1a);
        v = bf16_hi_to_f32(xhi[1]); d0b = fmaf(v, s_e2m1[(a1 >> 12) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b1 >> 12) & 0xFu], d1b);
        v = bf16_lo_to_f32(xhi[2]); d0a = fmaf(v, s_e2m1[(a1 >> 16) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b1 >> 16) & 0xFu], d1a);
        v = bf16_hi_to_f32(xhi[2]); d0b = fmaf(v, s_e2m1[(a1 >> 20) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b1 >> 20) & 0xFu], d1b);
        v = bf16_lo_to_f32(xhi[3]); d0a = fmaf(v, s_e2m1[(a1 >> 24) & 0xFu], d0a); d1a = fmaf(v, s_e2m1[(b1 >> 24) & 0xFu], d1a);
        v = bf16_hi_to_f32(xhi[3]); d0b = fmaf(v, s_e2m1[(a1 >> 28) & 0xFu], d0b); d1b = fmaf(v, s_e2m1[(b1 >> 28) & 0xFu], d1b);
        acc0 = fmaf(d0a + d0b, s0, acc0);
        acc1 = fmaf(d1a + d1b, s1, acc1);
    }
    out0 = warp_reduce_sum_32(acc0) * o_scale;
    out1 = warp_reduce_sum_32(acc1) * o_scale;
}

__device__ __forceinline__ void dot_mxfp8_pair_warp32(
    const unsigned short* __restrict__ s_x,
    const unsigned char* __restrict__ row_fp8_0,
    const unsigned char* __restrict__ row_scales0,
    const unsigned char* __restrict__ row_fp8_1,
    const unsigned char* __restrict__ row_scales1,
    int K_dim,
    int lane,
    float& out0,
    float& out1
) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (((K_dim & 15) == 0) && ((((unsigned long long)row_fp8_0 | (unsigned long long)row_fp8_1) & 15ULL) == 0ULL)) {
        const u32x4* x4 = reinterpret_cast<const u32x4*>(s_x);
        const u32x4* wa = reinterpret_cast<const u32x4*>(row_fp8_0);
        const u32x4* wb = reinterpret_cast<const u32x4*>(row_fp8_1);
        const int n_vec = K_dim >> 4;
        for (int v = lane; v < n_vec; v += 32) {
            u32x4 pa = wa[v];
            u32x4 pb = wb[v];
            u32x4 xlo = x4[v << 1];
            u32x4 xhi = x4[(v << 1) | 1];
            const float s0 = ue8m0_to_f32(row_scales0[v >> 1]);
            const float s1 = ue8m0_to_f32(row_scales1[v >> 1]);
            float d0 = 0.0f, d1 = 0.0f;
            float xv;
            xv = bf16_lo_to_f32(xlo[0]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[0]        & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[0]        & 0xFFu), d1);
            xv = bf16_hi_to_f32(xlo[0]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[0] >>  8) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[0] >>  8) & 0xFFu), d1);
            xv = bf16_lo_to_f32(xlo[1]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[0] >> 16) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[0] >> 16) & 0xFFu), d1);
            xv = bf16_hi_to_f32(xlo[1]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[0] >> 24         ), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[0] >> 24         ), d1);
            xv = bf16_lo_to_f32(xlo[2]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[1]        & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[1]        & 0xFFu), d1);
            xv = bf16_hi_to_f32(xlo[2]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[1] >>  8) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[1] >>  8) & 0xFFu), d1);
            xv = bf16_lo_to_f32(xlo[3]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[1] >> 16) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[1] >> 16) & 0xFFu), d1);
            xv = bf16_hi_to_f32(xlo[3]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[1] >> 24         ), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[1] >> 24         ), d1);
            xv = bf16_lo_to_f32(xhi[0]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[2]        & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[2]        & 0xFFu), d1);
            xv = bf16_hi_to_f32(xhi[0]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[2] >>  8) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[2] >>  8) & 0xFFu), d1);
            xv = bf16_lo_to_f32(xhi[1]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[2] >> 16) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[2] >> 16) & 0xFFu), d1);
            xv = bf16_hi_to_f32(xhi[1]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[2] >> 24         ), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[2] >> 24         ), d1);
            xv = bf16_lo_to_f32(xhi[2]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[3]        & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[3]        & 0xFFu), d1);
            xv = bf16_hi_to_f32(xhi[2]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[3] >>  8) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[3] >>  8) & 0xFFu), d1);
            xv = bf16_lo_to_f32(xhi[3]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast((pa[3] >> 16) & 0xFFu), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast((pb[3] >> 16) & 0xFFu), d1);
            xv = bf16_hi_to_f32(xhi[3]); d0 = fmaf(xv, f8_e4m3fn_to_f32_fast( pa[3] >> 24         ), d0); d1 = fmaf(xv, f8_e4m3fn_to_f32_fast( pb[3] >> 24         ), d1);
            acc0 = fmaf(d0, s0, acc0);
            acc1 = fmaf(d1, s1, acc1);
        }
    } else {
        for (int k = lane; k < K_dim; k += 32) {
            const float xv = bf16_to_f32(s_x[k]);
            const float s0 = ue8m0_to_f32(row_scales0[k >> 5]);
            const float s1 = ue8m0_to_f32(row_scales1[k >> 5]);
            acc0 = fmaf(xv, f8_e4m3fn_to_f32(row_fp8_0[k]) * s0, acc0);
            acc1 = fmaf(xv, f8_e4m3fn_to_f32(row_fp8_1[k]) * s1, acc1);
        }
    }
    out0 = warp_reduce_sum_32(acc0);
    out1 = warp_reduce_sum_32(acc1);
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

    load_bf16_to_lds(s_x, x_bf16, D);
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;

    for (int e = wid; e < E; e += num_warps) {
        const float logit = dot_bf16_row_warp32(s_x, router_w + (long long)e * D, D, lane);
        if (lane == 0) {
            const float s = fast_sigmoid_f32(logit);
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
extern "C" __global__ __launch_bounds__(256) void moe_decode_w13_swiglu_t1(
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
    __shared__ float s_e2m1[16];

    if (threadIdx.x < 16) {
        s_e2m1[threadIdx.x] = e2m1_to_f32_fast(threadIdx.x);
    }
    load_bf16_to_lds(s_x, x_bf16, D);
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
        dot_bf16_pair_warp32(s_x, w_all + gate_row * D, w_all + up_row * D, D, lane, gate, up);
    } else if (expert_format == 1) {
        const float o_scale = (w13_amax != nullptr) ? (w13_amax[e] / outer_scale_denominator) : 1.0f;
        const long long half_d = (long long)(D >> 1);
        const long long blk_d  = (long long)(D >> 4);
        dot_nvfp4_pair_warp32(
            s_x,
            s_e2m1,
            w13_data + gate_row * half_d, w13_scales + gate_row * blk_d,
            w13_data + up_row * half_d,   w13_scales + up_row * blk_d,
            o_scale, D, lane, gate, up
        );
    } else {
        const int scale_cols = (D + 31) >> 5;
        const unsigned char* s_gate = w13_scales + gate_row * scale_cols;
        const unsigned char* s_up   = w13_scales + up_row * scale_cols;
        dot_mxfp8_pair_warp32(
            s_x,
            w13_data + gate_row * D, s_gate,
            w13_data + up_row * D,   s_up,
            D, lane, gate, up
        );
    }

    if (lane == 0) {
        const float g_sc = (gate_cap > 0.0f) ? (gate_cap * fast_tanh_f32(gate / gate_cap)) : gate;
        const float u_sc = (up_cap > 0.0f)   ? (up_cap * fast_tanh_f32(up / up_cap))       : up;
        const float sig  = fast_sigmoid_f32(gate);
        act_bf16[(long long)k * I + i] = f32_to_bf16(g_sc * sig * u_sc);
    }
}

// Selective K_top-Expert Fused W2 GEMV (BF16/NVFP4/MXFP8) + Weighted Reduce -> BF16 for T=1
// Grid: ((D + 7) / 8, 1, 1), Block: (256, 1, 1) (8 Wave32 warps per block).
extern "C" __global__ __launch_bounds__(256) void moe_decode_w2_reduce_t1(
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
    __shared__ float s_e2m1[16];
    __shared__ long long s_blk_base[16];
    // 9216 BF16 = 18 KiB LDS: fits all K_top=8 x I=1152 rows in one load & 3 blocks/CU (288/96 CUs exact!)
    __shared__ __align__(16) unsigned short s_act[9216];

    if (threadIdx.x < 16) {
        s_e2m1[threadIdx.x] = e2m1_to_f32_fast(threadIdx.x);
    }
    if (threadIdx.x < K_top) {
        const int e = topk_indices[threadIdx.x];
        s_idx[threadIdx.x] = e;
        s_blk_base[threadIdx.x] = (long long)e * (long long)D * (long long)(I >> 4);
        float w_eff = topk_weights[threadIdx.x];
        if (expert_format == 1 && w2_amax != nullptr) {
            w_eff *= (w2_amax[e] / outer_scale_denominator);
        }
        s_w[threadIdx.x] = w_eff;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + wid;

    float total_lane = 0.0f;

    // Fast single-barrier path when all K_top activation rows fit in 18 KiB LDS with 16B row alignment
    if (K_top * I <= 9216 && (I & 7) == 0) {
        load_bf16_to_lds(s_act, act_bf16, K_top * I);
        __syncthreads();

        if (d < D) {
            if (expert_format == 1 && I >= 512 && (I & 15) == 0 && ((((unsigned long long)w2_data) & 7ULL) == 0ULL)) {
                // Flattened (k, b) NVFP4 loop: eliminates per-expert tail divergence (e.g. 8*72=576 -> 18 full warps vs 24)
                const int n_blocks = I >> 4;
                const int total_blocks = K_top * n_blocks;
                const u32x2* w2_pk = reinterpret_cast<const u32x2*>(w2_data);
                const u32x4* x4 = reinterpret_cast<const u32x4*>(s_act);
                const long long d_off = (long long)d * (long long)n_blocks;
                int k = 0;
                int b = lane;
                for (int idx = lane; idx < total_blocks; idx += 32) {
                    const long long blk_off = s_blk_base[k] + d_off + b;
                    const u32x2 pk = w2_pk[blk_off];
                    const float scale = f8_e4m3fn_to_f32_fast((unsigned int)w2_scales[blk_off]) * s_w[k];
                    const u32x4 xlo = x4[idx << 1];
                    const u32x4 xhi = x4[(idx << 1) | 1];
                    const unsigned int w0 = pk[0];
                    const unsigned int w1 = pk[1];
                    float d0 = 0.0f;
                    float d1 = 0.0f;
                    d0 = fmaf(bf16_lo_to_f32(xlo[0]), s_e2m1[ w0        & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xlo[0]), s_e2m1[(w0 >>  4) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xlo[1]), s_e2m1[(w0 >>  8) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xlo[1]), s_e2m1[(w0 >> 12) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xlo[2]), s_e2m1[(w0 >> 16) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xlo[2]), s_e2m1[(w0 >> 20) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xlo[3]), s_e2m1[(w0 >> 24) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xlo[3]), s_e2m1[(w0 >> 28) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xhi[0]), s_e2m1[ w1        & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xhi[0]), s_e2m1[(w1 >>  4) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xhi[1]), s_e2m1[(w1 >>  8) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xhi[1]), s_e2m1[(w1 >> 12) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xhi[2]), s_e2m1[(w1 >> 16) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xhi[2]), s_e2m1[(w1 >> 20) & 0xFu], d1);
                    d0 = fmaf(bf16_lo_to_f32(xhi[3]), s_e2m1[(w1 >> 24) & 0xFu], d0);
                    d1 = fmaf(bf16_hi_to_f32(xhi[3]), s_e2m1[(w1 >> 28) & 0xFu], d1);
                    total_lane = fmaf(d0 + d1, scale, total_lane);
                    b += 32;
                    if (b >= n_blocks) {
                        b -= n_blocks;
                        ++k;
                    }
                }
            } else {
                for (int k = 0; k < K_top; ++k) {
                    const unsigned short* s_row_act = s_act + k * I;
                    const int e = s_idx[k];
                    const long long row_global = (long long)e * D + d;
                    float val_lane = 0.0f;
                    if (expert_format == 0) {
                        const unsigned short* w_all = reinterpret_cast<const unsigned short*>(w2_data);
                        val_lane = dot_bf16_row_lane32(s_row_act, w_all + row_global * I, I, lane);
                    } else if (expert_format == 1) {
                        const long long half_i = (long long)(I >> 1);
                        const long long blk_i  = (long long)(I >> 4);
                        val_lane = dot_nvfp4_row_lane32(s_row_act, s_e2m1, w2_data + row_global * half_i, w2_scales + row_global * blk_i, I, lane);
                    } else {
                        const int scale_cols = (I + 31) >> 5;
                        const unsigned char* s_row = w2_scales + row_global * scale_cols;
                        val_lane = dot_mxfp8_row_lane32(s_row_act, w2_data + row_global * I, s_row, I, lane);
                    }
                    total_lane = fmaf(s_w[k], val_lane, total_lane);
                }
            }
        }
    } else {
        for (int k = 0; k < K_top; ++k) {
            const unsigned short* act_row = act_bf16 + (long long)k * I;
            load_bf16_to_lds(s_act, act_row, I);
            __syncthreads();

            if (d < D) {
                const int e = s_idx[k];
                const long long row_global = (long long)e * D + d;
                float val_lane = 0.0f;
                if (expert_format == 0) {
                    const unsigned short* w_all = reinterpret_cast<const unsigned short*>(w2_data);
                    val_lane = dot_bf16_row_lane32(s_act, w_all + row_global * I, I, lane);
                } else if (expert_format == 1) {
                    const long long half_i = (long long)(I >> 1);
                    const long long blk_i  = (long long)(I >> 4);
                    val_lane = dot_nvfp4_row_lane32(s_act, s_e2m1, w2_data + row_global * half_i, w2_scales + row_global * blk_i, I, lane);
                } else {
                    const int scale_cols = (I + 31) >> 5;
                    const unsigned char* s_row = w2_scales + row_global * scale_cols;
                    val_lane = dot_mxfp8_row_lane32(s_act, w2_data + row_global * I, s_row, I, lane);
                }
                total_lane = fmaf(s_w[k], val_lane, total_lane);
            }
            __syncthreads();
        }
    }

    if (d < D) {
        const float total = warp_reduce_sum_32(total_lane);
        if (lane == 0) {
            out_bf16[d] = f32_to_bf16(total);
        }
    }
}
