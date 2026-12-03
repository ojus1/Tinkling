const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const kernels_moe = @import("kernels_moe");
const hetero = @import("hetero");

const config = @import("config.zig");
const safetensors = @import("safetensors.zig");
const soft_prompt_mod = @import("soft_prompt.zig");
const kv_cache_mod = @import("kv_cache.zig");
const prefix_cache_mod = @import("prefix_kv_cache.zig");
const dspark_mod = @import("dspark.zig");
const grammar_mod = @import("grammar.zig");
const long_seq_train = @import("long_seq_train.zig");

pub const ModelConfig = config.ModelConfig;
pub const SoftPromptConfig = config.SoftPromptConfig;
pub const SoftPromptState = soft_prompt_mod.SoftPromptState;
pub const HybridKvCache = kv_cache_mod.HybridKvCache;
pub const LoopCDConfig = config.LoopCDConfig;
pub const LossFnType = kernels_moe.LossFnType;

// Tiny self-contained HIP helper kernels for residual ops, block-state slices, sink transpose,
// LoopCD hidden extrapolation, and soft-prompt gradient accumulation (compiles via hipRTC, cached).
const HELPER_KERNELS_SRC =
    \\typedef unsigned short u16;
    \\typedef unsigned int u32;
    \\typedef unsigned long long u64;
    \\
    \\__device__ __forceinline__ float bf16_to_f32(u16 b) {
    \\    return __uint_as_float(((u32)b) << 16);
    \\}
    \\__device__ __forceinline__ u16 f32_to_bf16(float f) {
    \\    u32 u = __float_as_uint(f);
    \\    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u16)((u >> 16) | 0x0040u);
    \\    u32 lsb = (u >> 16) & 1u;
    \\    return (u16)((u + 0x7FFFu + lsb) >> 16);
    \\}
    \\
    \\extern "C" __global__ void add_f32_inplace(float* __restrict__ a, const float* __restrict__ b, u64 n) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) a[i] += b[i];
    \\}
    \\
    \\extern "C" __global__ void add_bf16_to_f32(float* __restrict__ dst, const u16* __restrict__ src, u64 n) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) dst[i] += bf16_to_f32(src[i]);
    \\}
    \\
    \\extern "C" __global__ void add_f32_and_bf16_to_f32(float* __restrict__ out, const float* __restrict__ a, const u16* __restrict__ b, u64 n) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) out[i] = a[i] + bf16_to_f32(b[i]);
    \\}
    \\
    \\extern "C" __global__ void add_bf16_inplace(u16* __restrict__ a, const u16* __restrict__ b, u64 n) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) a[i] = f32_to_bf16(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
    \\}
    \\
    \\// Append `vec[T, D]` FP32 into `blocks[T, max_blocks, D]` at slot `slot_idx`.
    \\// `packed_blocks[T, cur_blocks, D]` is compacted on the fly when stride == cur_blocks.
    \\extern "C" __global__ void pack_block_states(
    \\    const float* __restrict__ src_blocks, // [T, old_n, D] (nullable if old_n==0)
    \\    const float* __restrict__ new_vec,    // [T, D]
    \\    float* __restrict__ dst_blocks,       // [T, old_n + 1, D]
    \\    u32 T, u32 old_n, u32 D
    \\) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u32 new_n = old_n + 1u;
    \\    u64 total = (u64)T * new_n * D;
    \\    if (idx >= total) return;
    \\    u32 d = (u32)(idx % D);
    \\    u64 tmp = idx / D;
    \\    u32 b = (u32)(tmp % new_n);
    \\    u32 t = (u32)(tmp / new_n);
    \\    if (b < old_n) {
    \\        dst_blocks[idx] = src_blocks[((u64)t * old_n + b) * D + d];
    \\    } else {
    \\        dst_blocks[idx] = new_vec[(u64)t * D + d];
    \\    }
    \\}
    \\
    \\// Slice `[T, src_n, D]` -> `[T, slice_n, D]` starting at block offset `start_b`.
    \\extern "C" __global__ void slice_block_states(
    \\    const float* __restrict__ src,
    \\    float* __restrict__ dst,
    \\    u32 T, u32 src_n, u32 start_b, u32 slice_n, u32 D
    \\) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * slice_n * D;
    \\    if (idx >= total) return;
    \\    u32 d = (u32)(idx % D);
    \\    u64 tmp = idx / D;
    \\    u32 b = (u32)(tmp % slice_n);
    \\    u32 t = (u32)(tmp / slice_n);
    \\    dst[idx] = src[((u64)t * src_n + (start_b + b)) * D + d];
    \\}
    \\
    \\// Add `d_slice[T, slice_n, D]` back into `d_dst[T, dst_n, D]` at block offset `start_b`.
    \\extern "C" __global__ void add_block_slice_grad(
    \\    const float* __restrict__ d_slice,
    \\    float* __restrict__ d_dst,
    \\    u32 T, u32 dst_n, u32 start_b, u32 slice_n, u32 D
    \\) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * slice_n * D;
    \\    if (idx >= total) return;
    \\    u32 d = (u32)(idx % D);
    \\    u64 tmp = idx / D;
    \\    u32 b = (u32)(tmp % slice_n);
    \\    u32 t = (u32)(tmp / slice_n);
    \\    d_dst[((u64)t * dst_n + (start_b + b)) * D + d] += d_slice[idx];
    \\}
    \\
    \\// Extract query slice `q_idx` from `[T, Q, D]` FP32 -> `[T, D]` FP32
    \\extern "C" __global__ void extract_q_slice(
    \\    const float* __restrict__ src, float* __restrict__ dst,
    \\    u32 T, u32 Q, u32 q_idx, u32 D
    \\) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * D;
    \\    if (idx >= total) return;
    \\    u32 t = (u32)(idx / D);
    \\    u32 d = (u32)(idx % D);
    \\    dst[idx] = src[((u64)t * Q + q_idx) * D + d];
    \\}
    \\
    \\// Insert `[T, D]` FP32 into `[T, Q, D]` FP32 at `q_idx`
    \\extern "C" __global__ void insert_q_slice(
    \\    const float* __restrict__ src, float* __restrict__ dst,
    \\    u32 T, u32 Q, u32 q_idx, u32 D
    \\) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * D;
    \\    if (idx >= total) return;
    \\    u32 t = (u32)(idx / D);
    \\    u32 d = (u32)(idx % D);
    \\    dst[((u64)t * Q + q_idx) * D + d] = src[idx];
    \\}
    \\
    \\// Transpose `[T, H]` FP32 -> `[H, T]` FP32 (for attention sinks)
    \\extern "C" __global__ void transpose_th_to_ht(const float* __restrict__ src, float* __restrict__ dst, u32 T, u32 H) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * H;
    \\    if (idx >= total) return;
    \\    u32 t = (u32)(idx / H);
    \\    u32 h = (u32)(idx % H);
    \\    dst[(u64)h * T + t] = src[idx];
    \\}
    \\
    \\// Transpose `[H, T]` FP32 -> `[T, H]` BF16 (for backward d_sink -> sink_proj backward)
    \\extern "C" __global__ void transpose_ht_to_th_bf16(const float* __restrict__ src, u16* __restrict__ dst, u32 T, u32 H) {
    \\    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    u64 total = (u64)T * H;
    \\    if (idx >= total) return;
    \\    u32 t = (u32)(idx / H);
    \\    u32 h = (u32)(idx % H);
    \\    dst[idx] = f32_to_bf16(src[(u64)h * T + t]);
    \\}
    \\
    \\// LoopCD-Hidden extrapolation: dst = expert + alpha * (expert - amateur)
    \\extern "C" __global__ void loopcd_extrapolate_f32(
    \\    float* __restrict__ dst,
    \\    const float* __restrict__ expert,
    \\    const float* __restrict__ amateur,
    \\    float alpha,
    \\    u64 n
    \\) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) {
    \\        float e = expert[i];
    \\        float a = amateur[i];
    \\        dst[i] = e + alpha * (e - a);
    \\    }
    \\}
    \\
    \\// Pack `[T, D]` FP32 -> BF16 while replacing rows `[0..K)` with FP32 soft prompt `P[K, D]`
    \\extern "C" __global__ void splice_soft_prompt_bf16(
    \\    const float* __restrict__ sp_f32,
    \\    u16* __restrict__ hidden_bf16,
    \\    u64 k_elems
    \\) {
    \\    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < k_elems) hidden_bf16[i] = f32_to_bf16(sp_f32[i]);
    \\}
;

const HelperKernels = struct {
    hip_ctx: *const rocm.Hip,
    mod: rocm.hip.hipModule_t,
    fn_add_f32_inplace: rocm.hip.hipFunction_t,
    fn_add_bf16_to_f32: rocm.hip.hipFunction_t,
    fn_add_f32_and_bf16_to_f32: rocm.hip.hipFunction_t,
    fn_add_bf16_inplace: rocm.hip.hipFunction_t,
    fn_pack_block_states: rocm.hip.hipFunction_t,
    fn_slice_block_states: rocm.hip.hipFunction_t,
    fn_add_block_slice_grad: rocm.hip.hipFunction_t,
    fn_extract_q_slice: rocm.hip.hipFunction_t,
    fn_insert_q_slice: rocm.hip.hipFunction_t,
    fn_transpose_th_to_ht: rocm.hip.hipFunction_t,
    fn_transpose_ht_to_th_bf16: rocm.hip.hipFunction_t,
    fn_loopcd_extrapolate_f32: rocm.hip.hipFunction_t,
    fn_splice_soft_prompt_bf16: rocm.hip.hipFunction_t,
    // Selective fused T=1 decode MoE functions loaded from `moe.mod_moe_quant` (not owned here)
    fn_moe_decode_router_topk_t1: rocm.hip.hipFunction_t,
    fn_moe_decode_w13_swiglu_t1: rocm.hip.hipFunction_t,
    fn_moe_decode_w2_reduce_t1: rocm.hip.hipFunction_t,
    // Custom Wave32 BF16 T=1 Dense GEMV & GPU greedy argmax/LSE loaded from `attn.ops_mod` (not owned here)
    fn_gemv_attn_in_t1: rocm.hip.hipFunction_t,
    fn_gemv_gated_wo_t1: rocm.hip.hipFunction_t,
    fn_gemv_lm_head_t1: rocm.hip.hipFunction_t,
    fn_logits_greedy_stage1: rocm.hip.hipFunction_t,
    fn_logits_greedy_stage2: rocm.hip.hipFunction_t,
    fn_logits_sample_stage1: rocm.hip.hipFunction_t,
    fn_logits_sample_stage2: rocm.hip.hipFunction_t,
    fn_rmsnorm_f32_to_bf16_t1: rocm.hip.hipFunction_t,
    fn_attn_prep_kv_t1: rocm.hip.hipFunction_t,
    fn_sconv_static_res_t1: rocm.hip.hipFunction_t,
    fn_msg_gate_down_t1: rocm.hip.hipFunction_t,
    fn_msg_gate_mix_t1: rocm.hip.hipFunction_t,
    fn_msg_gate_down_b: rocm.hip.hipFunction_t,
    fn_msg_gate_mix_b: rocm.hip.hipFunction_t,
    fn_block_attn_res_t1: rocm.hip.hipFunction_t,
    fn_block_attn_res_dual_t1: rocm.hip.hipFunction_t,
    fn_moe_router_gemv_t1: rocm.hip.hipFunction_t,
    fn_moe_router_topk_t1: rocm.hip.hipFunction_t,
    fn_flash_attn_decode_graph_t1: rocm.hip.hipFunction_t,
    // Batched B <= 8 shared-prefix GRPO & DSpark verify kernels loaded from `attn.ops_mod`
    fn_gemv_attn_in_b: rocm.hip.hipFunction_t,
    fn_gemv_gated_wo_b: rocm.hip.hipFunction_t,
    fn_gemv_lm_head_b: rocm.hip.hipFunction_t,
    fn_gemv_lm_head_sample_stage1_b: rocm.hip.hipFunction_t,
    fn_moe_router_gemv_b: rocm.hip.hipFunction_t,
    fn_moe_batch_dedup_experts: rocm.hip.hipFunction_t,
    fn_moe_router_topk_dedup_b: rocm.hip.hipFunction_t,
    fn_moe_decode_w13_swiglu_dedup_b: rocm.hip.hipFunction_t,
    fn_moe_decode_w13_swiglu_dedup_b_r3: rocm.hip.hipFunction_t,
    fn_moe_decode_w2_reduce_dedup_b: rocm.hip.hipFunction_t,
    fn_attn_prep_kv_b: rocm.hip.hipFunction_t,
    fn_flash_attn_decode_graph_b: rocm.hip.hipFunction_t,
    fn_logits_sample_stage1_b: rocm.hip.hipFunction_t,
    fn_logits_sample_stage2_b: rocm.hip.hipFunction_t,
    // Direct GPU-driven small-batch (2 <= T <= 512) quantized MoE forward + backward kernels
    fn_moe_small_batch_build_map: rocm.hip.hipFunction_t,
    fn_moe_small_batch_w13_swiglu: rocm.hip.hipFunction_t,
    fn_moe_small_batch_w2_scatter: rocm.hip.hipFunction_t,
    fn_moe_small_batch_w13_swiglu_tm6: rocm.hip.hipFunction_t,
    fn_moe_small_batch_w2_scatter_tm8: rocm.hip.hipFunction_t,
    fn_moe_small_batch_bwd_w2_fused: rocm.hip.hipFunction_t,
    fn_moe_small_batch_bwd_w13_scatter: rocm.hip.hipFunction_t,
    // Incremental cached-KV prefill / speculative verify attention (`pos_offset > 0`, `T >= 1`)
    fn_flash_attn_prefill_kv_cache: rocm.hip.hipFunction_t,
    // Fused sequential multi-token (2 <= T <= 8) DSpark verify / short-prefill kernels
    fn_attn_prep_kv_seq_t: rocm.hip.hipFunction_t,
    fn_gemv_gated_wo_seq_t: rocm.hip.hipFunction_t,
    fn_sconv_static_res_seq_t: rocm.hip.hipFunction_t,

    fn init(
        hip_ctx: *const rocm.Hip,
        rtc: *const rocm.HipRtc,
        moe_mod: rocm.hip.hipModule_t,
        attn_ops_mod: rocm.hip.hipModule_t,
        allocator: std.mem.Allocator,
    ) !HelperKernels {
        const mod = try rtc.compileAndLoad(hip_ctx, allocator, HELPER_KERNELS_SRC, "inkling2_helpers.hip", &.{});
        errdefer hip_ctx.moduleUnload(mod) catch {};
        return .{
            .hip_ctx = hip_ctx,
            .mod = mod,
            .fn_add_f32_inplace = try hip_ctx.moduleGetFunction(mod, "add_f32_inplace"),
            .fn_add_bf16_to_f32 = try hip_ctx.moduleGetFunction(mod, "add_bf16_to_f32"),
            .fn_add_f32_and_bf16_to_f32 = try hip_ctx.moduleGetFunction(mod, "add_f32_and_bf16_to_f32"),
            .fn_add_bf16_inplace = try hip_ctx.moduleGetFunction(mod, "add_bf16_inplace"),
            .fn_pack_block_states = try hip_ctx.moduleGetFunction(mod, "pack_block_states"),
            .fn_slice_block_states = try hip_ctx.moduleGetFunction(mod, "slice_block_states"),
            .fn_add_block_slice_grad = try hip_ctx.moduleGetFunction(mod, "add_block_slice_grad"),
            .fn_extract_q_slice = try hip_ctx.moduleGetFunction(mod, "extract_q_slice"),
            .fn_insert_q_slice = try hip_ctx.moduleGetFunction(mod, "insert_q_slice"),
            .fn_transpose_th_to_ht = try hip_ctx.moduleGetFunction(mod, "transpose_th_to_ht"),
            .fn_transpose_ht_to_th_bf16 = try hip_ctx.moduleGetFunction(mod, "transpose_ht_to_th_bf16"),
            .fn_loopcd_extrapolate_f32 = try hip_ctx.moduleGetFunction(mod, "loopcd_extrapolate_f32"),
            .fn_splice_soft_prompt_bf16 = try hip_ctx.moduleGetFunction(mod, "splice_soft_prompt_bf16"),
            .fn_moe_decode_router_topk_t1 = try hip_ctx.moduleGetFunction(moe_mod, "moe_decode_router_topk_t1"),
            .fn_moe_decode_w13_swiglu_t1 = try hip_ctx.moduleGetFunction(moe_mod, "moe_decode_w13_swiglu_t1"),
            .fn_moe_decode_w2_reduce_t1 = try hip_ctx.moduleGetFunction(moe_mod, "moe_decode_w2_reduce_t1"),
            .fn_gemv_attn_in_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_attn_in_t1"),
            .fn_gemv_gated_wo_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_gated_wo_t1"),
            .fn_gemv_lm_head_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_lm_head_t1"),
            .fn_logits_greedy_stage1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_greedy_stage1"),
            .fn_logits_greedy_stage2 = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_greedy_stage2"),
            .fn_logits_sample_stage1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_sample_stage1"),
            .fn_logits_sample_stage2 = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_sample_stage2"),
            .fn_rmsnorm_f32_to_bf16_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "rmsnorm_f32_to_bf16_t1"),
            .fn_attn_prep_kv_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "attn_prep_kv_t1"),
            .fn_sconv_static_res_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "sconv_static_res_t1"),
            .fn_msg_gate_down_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "msg_gate_down_t1"),
            .fn_msg_gate_mix_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "msg_gate_mix_t1"),
            .fn_msg_gate_down_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "msg_gate_down_b"),
            .fn_msg_gate_mix_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "msg_gate_mix_b"),
            .fn_block_attn_res_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "block_attn_res_t1"),
            .fn_block_attn_res_dual_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "block_attn_res_dual_t1"),
            .fn_moe_router_gemv_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_router_gemv_t1"),
            .fn_moe_router_topk_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_router_topk_t1"),
            .fn_flash_attn_decode_graph_t1 = try hip_ctx.moduleGetFunction(attn_ops_mod, "flash_attn_decode_graph_t1"),
            .fn_gemv_attn_in_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_attn_in_b"),
            .fn_gemv_gated_wo_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_gated_wo_b"),
            .fn_gemv_lm_head_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_lm_head_b"),
            .fn_gemv_lm_head_sample_stage1_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_lm_head_sample_stage1_b"),
            .fn_moe_router_gemv_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_router_gemv_b"),
            .fn_moe_batch_dedup_experts = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_batch_dedup_experts"),
            .fn_moe_router_topk_dedup_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_router_topk_dedup_b"),
            .fn_moe_decode_w13_swiglu_dedup_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_decode_w13_swiglu_dedup_b"),
            .fn_moe_decode_w13_swiglu_dedup_b_r3 = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_decode_w13_swiglu_dedup_b_r3"),
            .fn_moe_decode_w2_reduce_dedup_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_decode_w2_reduce_dedup_b"),
            .fn_attn_prep_kv_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "attn_prep_kv_b"),
            .fn_flash_attn_decode_graph_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "flash_attn_decode_graph_b"),
            .fn_logits_sample_stage1_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_sample_stage1_b"),
            .fn_logits_sample_stage2_b = try hip_ctx.moduleGetFunction(attn_ops_mod, "logits_sample_stage2_b"),
            .fn_moe_small_batch_build_map = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_build_map"),
            .fn_moe_small_batch_w13_swiglu = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_w13_swiglu"),
            .fn_moe_small_batch_w2_scatter = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_w2_scatter"),
            .fn_moe_small_batch_w13_swiglu_tm6 = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_w13_swiglu_tm6"),
            .fn_moe_small_batch_w2_scatter_tm8 = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_w2_scatter_tm8"),
            .fn_moe_small_batch_bwd_w2_fused = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_bwd_w2_fused"),
            .fn_moe_small_batch_bwd_w13_scatter = try hip_ctx.moduleGetFunction(attn_ops_mod, "moe_small_batch_bwd_w13_scatter"),
            .fn_flash_attn_prefill_kv_cache = try hip_ctx.moduleGetFunction(attn_ops_mod, "flash_attn_prefill_kv_cache"),
            .fn_attn_prep_kv_seq_t = try hip_ctx.moduleGetFunction(attn_ops_mod, "attn_prep_kv_seq_t"),
            .fn_gemv_gated_wo_seq_t = try hip_ctx.moduleGetFunction(attn_ops_mod, "gemv_gated_wo_seq_t"),
            .fn_sconv_static_res_seq_t = try hip_ctx.moduleGetFunction(attn_ops_mod, "sconv_static_res_seq_t"),
        };
    }

    fn deinit(self: *HelperKernels) void {
        self.hip_ctx.moduleUnload(self.mod) catch {};
    }

    inline fn grid1d(n: u64) u32 {
        return @intCast((n + 255) / 256);
    }

    pub fn addF32Inplace(self: *const HelperKernels, a: ?*anyopaque, b: ?*const anyopaque, n: u64, stream: rocm.hip.hipStream_t) !void {
        if (n == 0) return;
        var p_a = a;
        var p_b = b;
        var p_n = n;
        var params = [_]?*anyopaque{ @ptrCast(&p_a), @ptrCast(&p_b), @ptrCast(&p_n) };
        try self.hip_ctx.launchKernel(self.fn_add_f32_inplace, .{ grid1d(n), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn addBf16ToF32(self: *const HelperKernels, dst: ?*anyopaque, src: ?*const anyopaque, n: u64, stream: rocm.hip.hipStream_t) !void {
        if (n == 0) return;
        var p_d = dst;
        var p_s = src;
        var p_n = n;
        var params = [_]?*anyopaque{ @ptrCast(&p_d), @ptrCast(&p_s), @ptrCast(&p_n) };
        try self.hip_ctx.launchKernel(self.fn_add_bf16_to_f32, .{ grid1d(n), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn addF32AndBf16ToF32(self: *const HelperKernels, out: ?*anyopaque, a: ?*const anyopaque, b: ?*const anyopaque, n: u64, stream: rocm.hip.hipStream_t) !void {
        if (n == 0) return;
        var p_o = out;
        var p_a = a;
        var p_b = b;
        var p_n = n;
        var params = [_]?*anyopaque{ @ptrCast(&p_o), @ptrCast(&p_a), @ptrCast(&p_b), @ptrCast(&p_n) };
        try self.hip_ctx.launchKernel(self.fn_add_f32_and_bf16_to_f32, .{ grid1d(n), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn addBf16Inplace(self: *const HelperKernels, a: ?*anyopaque, b: ?*const anyopaque, n: u64, stream: rocm.hip.hipStream_t) !void {
        if (n == 0) return;
        var p_a = a;
        var p_b = b;
        var p_n = n;
        var params = [_]?*anyopaque{ @ptrCast(&p_a), @ptrCast(&p_b), @ptrCast(&p_n) };
        try self.hip_ctx.launchKernel(self.fn_add_bf16_inplace, .{ grid1d(n), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn packBlockStates(self: *const HelperKernels, src_blocks: ?*const anyopaque, new_vec: ?*const anyopaque, dst_blocks: ?*anyopaque, T: u32, old_n: u32, D: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * (old_n + 1) * D;
        if (total == 0) return;
        var p_s = src_blocks;
        var p_v = new_vec;
        var p_d = dst_blocks;
        var a_t = T;
        var a_o = old_n;
        var a_d = D;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_v), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_o), @ptrCast(&a_d) };
        try self.hip_ctx.launchKernel(self.fn_pack_block_states, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn sliceBlockStates(self: *const HelperKernels, src: ?*const anyopaque, dst: ?*anyopaque, T: u32, src_n: u32, start_b: u32, slice_n: u32, D: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * slice_n * D;
        if (total == 0) return;
        var p_s = src;
        var p_d = dst;
        var a_t = T;
        var a_sn = src_n;
        var a_sb = start_b;
        var a_ln = slice_n;
        var a_d = D;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_sn), @ptrCast(&a_sb), @ptrCast(&a_ln), @ptrCast(&a_d) };
        try self.hip_ctx.launchKernel(self.fn_slice_block_states, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn addBlockSliceGrad(self: *const HelperKernels, d_slice: ?*const anyopaque, d_dst: ?*anyopaque, T: u32, dst_n: u32, start_b: u32, slice_n: u32, D: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * slice_n * D;
        if (total == 0) return;
        var p_s = d_slice;
        var p_d = d_dst;
        var a_t = T;
        var a_dn = dst_n;
        var a_sb = start_b;
        var a_ln = slice_n;
        var a_d = D;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_dn), @ptrCast(&a_sb), @ptrCast(&a_ln), @ptrCast(&a_d) };
        try self.hip_ctx.launchKernel(self.fn_add_block_slice_grad, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn extractQSlice(self: *const HelperKernels, src: ?*const anyopaque, dst: ?*anyopaque, T: u32, Q: u32, q_idx: u32, D: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * D;
        if (total == 0) return;
        var p_s = src;
        var p_d = dst;
        var a_t = T;
        var a_q = Q;
        var a_qi = q_idx;
        var a_d = D;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_q), @ptrCast(&a_qi), @ptrCast(&a_d) };
        try self.hip_ctx.launchKernel(self.fn_extract_q_slice, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn insertQSlice(self: *const HelperKernels, src: ?*const anyopaque, dst: ?*anyopaque, T: u32, Q: u32, q_idx: u32, D: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * D;
        if (total == 0) return;
        var p_s = src;
        var p_d = dst;
        var a_t = T;
        var a_q = Q;
        var a_qi = q_idx;
        var a_d = D;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_q), @ptrCast(&a_qi), @ptrCast(&a_d) };
        try self.hip_ctx.launchKernel(self.fn_insert_q_slice, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn transposeTHtoHT(self: *const HelperKernels, src: ?*const anyopaque, dst: ?*anyopaque, T: u32, H: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * H;
        if (total == 0) return;
        var p_s = src;
        var p_d = dst;
        var a_t = T;
        var a_h = H;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_h) };
        try self.hip_ctx.launchKernel(self.fn_transpose_th_to_ht, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn transposeHTtoTHBf16(self: *const HelperKernels, src: ?*const anyopaque, dst: ?*anyopaque, T: u32, H: u32, stream: rocm.hip.hipStream_t) !void {
        const total = @as(u64, T) * H;
        if (total == 0) return;
        var p_s = src;
        var p_d = dst;
        var a_t = T;
        var a_h = H;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_d), @ptrCast(&a_t), @ptrCast(&a_h) };
        try self.hip_ctx.launchKernel(self.fn_transpose_ht_to_th_bf16, .{ grid1d(total), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn loopcdExtrapolateF32(self: *const HelperKernels, dst: ?*anyopaque, expert: ?*const anyopaque, amateur: ?*const anyopaque, alpha: f32, n: u64, stream: rocm.hip.hipStream_t) !void {
        if (n == 0) return;
        var p_d = dst;
        var p_e = expert;
        var p_a = amateur;
        var a_al = alpha;
        var a_n = n;
        var params = [_]?*anyopaque{ @ptrCast(&p_d), @ptrCast(&p_e), @ptrCast(&p_a), @ptrCast(&a_al), @ptrCast(&a_n) };
        try self.hip_ctx.launchKernel(self.fn_loopcd_extrapolate_f32, .{ grid1d(n), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn spliceSoftPromptBf16(self: *const HelperKernels, sp_f32: ?*const anyopaque, hidden_bf16: ?*anyopaque, k_elems: u64, stream: rocm.hip.hipStream_t) !void {
        if (k_elems == 0) return;
        var p_s = sp_f32;
        var p_h = hidden_bf16;
        var a_k = k_elems;
        var params = [_]?*anyopaque{ @ptrCast(&p_s), @ptrCast(&p_h), @ptrCast(&a_k) };
        try self.hip_ctx.launchKernel(self.fn_splice_soft_prompt_bf16, .{ grid1d(k_elems), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeDecodeRouterTopkT1(
        self: *const HelperKernels,
        x_bf16: ?*const anyopaque,
        router_w: ?*const anyopaque,
        gate_bias: ?*const anyopaque,
        topk_indices: ?*anyopaque,
        topk_weights: ?*anyopaque,
        D: i32,
        E: i32,
        K: i32,
        route_scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_x = x_bf16;
        var p_rw = router_w;
        var p_b = gate_bias;
        var p_idx = topk_indices;
        var p_w = topk_weights;
        var a_d = D;
        var a_e = E;
        var a_k = K;
        var a_rs = route_scale;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_rw), @ptrCast(&p_b), @ptrCast(&p_idx), @ptrCast(&p_w),
            @ptrCast(&a_d), @ptrCast(&a_e),  @ptrCast(&a_k), @ptrCast(&a_rs),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_decode_router_topk_t1, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeDecodeW13SwigluT1(
        self: *const HelperKernels,
        x_bf16: ?*const anyopaque,
        w13_data: ?*const anyopaque,
        w13_scales: ?*const anyopaque,
        w13_amax: ?*const anyopaque,
        topk_indices: ?*const anyopaque,
        act_bf16: ?*anyopaque,
        D: i32,
        I: i32,
        K_top: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        gate_cap: f32,
        up_cap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_x = x_bf16;
        var p_d = w13_data;
        var p_s = w13_scales;
        var p_a = w13_amax;
        var p_idx = topk_indices;
        var p_act = act_bf16;
        var a_d = D;
        var a_i = I;
        var a_k = K_top;
        var a_fmt = expert_format;
        var a_den = outer_scale_denominator;
        var a_gc = gate_cap;
        var a_uc = up_cap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x),   @ptrCast(&p_d),   @ptrCast(&p_s),   @ptrCast(&p_a), @ptrCast(&p_idx),
            @ptrCast(&p_act), @ptrCast(&a_d),   @ptrCast(&a_i),   @ptrCast(&a_k), @ptrCast(&a_fmt),
            @ptrCast(&a_den), @ptrCast(&a_gc),  @ptrCast(&a_uc),
        };
        const gx: u32 = @intCast((@as(usize, @intCast(I)) + 7) / 8);
        const gy: u32 = @intCast(K_top);
        try self.hip_ctx.launchKernel(self.fn_moe_decode_w13_swiglu_t1, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeDecodeW2ReduceT1(
        self: *const HelperKernels,
        act_bf16: ?*const anyopaque,
        w2_data: ?*const anyopaque,
        w2_scales: ?*const anyopaque,
        w2_amax: ?*const anyopaque,
        topk_indices: ?*const anyopaque,
        topk_weights: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        D: i32,
        I: i32,
        K_top: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_act = act_bf16;
        var p_d = w2_data;
        var p_s = w2_scales;
        var p_a = w2_amax;
        var p_idx = topk_indices;
        var p_w = topk_weights;
        var p_out = out_bf16;
        var a_d = D;
        var a_i = I;
        var a_k = K_top;
        var a_fmt = expert_format;
        var a_den = outer_scale_denominator;
        var params = [_]?*anyopaque{
            @ptrCast(&p_act), @ptrCast(&p_d),   @ptrCast(&p_s), @ptrCast(&p_a), @ptrCast(&p_idx),
            @ptrCast(&p_w),   @ptrCast(&p_out), @ptrCast(&a_d), @ptrCast(&a_i), @ptrCast(&a_k),
            @ptrCast(&a_fmt), @ptrCast(&a_den),
        };
        const gx: u32 = @intCast((@as(usize, @intCast(D)) + 7) / 8);
        try self.hip_ctx.launchKernel(self.fn_moe_decode_w2_reduce_t1, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn gemvAttnInT1(
        self: *const HelperKernels,
        x_q: ?*const anyopaque,
        x_k: ?*const anyopaque,
        x_v: ?*const anyopaque,
        wq: ?*const anyopaque,
        wgate: ?*const anyopaque,
        wr: ?*const anyopaque,
        wsink: ?*const anyopaque,
        wk: ?*const anyopaque,
        wv: ?*const anyopaque,
        wk_dyn: ?*const anyopaque,
        wv_dyn: ?*const anyopaque,
        out_q: ?*anyopaque,
        out_gate: ?*anyopaque,
        out_r: ?*anyopaque,
        out_sink: ?*anyopaque,
        out_k: ?*anyopaque,
        out_v: ?*anyopaque,
        out_kdyn: ?*anyopaque,
        out_vdyn: ?*anyopaque,
        D: u32,
        M_q: u32,
        M_gate: u32,
        M_r: u32,
        M_sink: u32,
        M_k: u32,
        M_v: u32,
        M_kdyn: u32,
        M_vdyn: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        const gx: u32 = ((M_q + 15) / 16) + ((M_gate + 15) / 16) + ((M_r + 15) / 16) + ((M_sink + 15) / 16) +
            ((M_k + 15) / 16) + ((M_v + 15) / 16) + ((M_kdyn + 15) / 16) + ((M_vdyn + 15) / 16);
        if (gx == 0) return;
        var p_xq = x_q;
        var p_xk = x_k;
        var p_xv = x_v;
        var p_wq = wq;
        var p_wg = wgate;
        var p_wr = wr;
        var p_ws = wsink;
        var p_wk = wk;
        var p_wv = wv;
        var p_wkd = wk_dyn;
        var p_wvd = wv_dyn;
        var p_oq = out_q;
        var p_og = out_gate;
        var p_or = out_r;
        var p_os = out_sink;
        var p_ok = out_k;
        var p_ov = out_v;
        var p_okd = out_kdyn;
        var p_ovd = out_vdyn;
        var a_d = D;
        var a_mq = M_q;
        var a_mg = M_gate;
        var a_mr = M_r;
        var a_ms = M_sink;
        var a_mk = M_k;
        var a_mv = M_v;
        var a_mkd = M_kdyn;
        var a_mvd = M_vdyn;
        var params = [_]?*anyopaque{
            @ptrCast(&p_xq),  @ptrCast(&p_xk),  @ptrCast(&p_xv),  @ptrCast(&p_wq),  @ptrCast(&p_wg),
            @ptrCast(&p_wr),  @ptrCast(&p_ws),  @ptrCast(&p_wk),  @ptrCast(&p_wv),  @ptrCast(&p_wkd),
            @ptrCast(&p_wvd), @ptrCast(&p_oq),  @ptrCast(&p_og),  @ptrCast(&p_or),  @ptrCast(&p_os),
            @ptrCast(&p_ok),  @ptrCast(&p_ov),  @ptrCast(&p_okd), @ptrCast(&p_ovd), @ptrCast(&a_d),
            @ptrCast(&a_mq),  @ptrCast(&a_mg),  @ptrCast(&a_mr),  @ptrCast(&a_ms),  @ptrCast(&a_mk),
            @ptrCast(&a_mv),  @ptrCast(&a_mkd), @ptrCast(&a_mvd),
        };
        try self.hip_ctx.launchKernel(self.fn_gemv_attn_in_t1, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn gemvGatedWoT1(
        self: *const HelperKernels,
        attn_out: ?*const anyopaque,
        gate_pre: ?*const anyopaque,
        wo: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        sconv_w: ?*const anyopaque,
        state_io: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        D: u32,
        K: u32,
        K_conv: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (D == 0) return;
        var p_a = attn_out;
        var p_g = gate_pre;
        var p_w = wo;
        var p_o = out_bf16;
        var p_sw = sconv_w;
        var p_st = state_io;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_d = D;
        var a_k = K;
        var a_kc = K_conv;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_a),  @ptrCast(&p_g),  @ptrCast(&p_w),  @ptrCast(&p_o),
            @ptrCast(&p_sw), @ptrCast(&p_st), @ptrCast(&p_ri), @ptrCast(&p_ro),
            @ptrCast(&a_d),  @ptrCast(&a_k),  @ptrCast(&a_kc), @ptrCast(&a_upd),
        };
        const gx: u32 = (D + 7) / 8;
        try self.hip_ctx.launchKernel(self.fn_gemv_gated_wo_t1, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn gemvLmHeadT1(
        self: *const HelperKernels,
        x: ?*const anyopaque,
        w: ?*const anyopaque,
        out_f32: ?*anyopaque,
        V: u32,
        D: u32,
        softcap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (V == 0) return;
        var p_x = x;
        var p_w = w;
        var p_o = out_f32;
        var a_v = V;
        var a_d = D;
        var a_sc = softcap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_w), @ptrCast(&p_o), @ptrCast(&a_v), @ptrCast(&a_d), @ptrCast(&a_sc),
        };
        const gx: u32 = (V + 15) / 16;
        try self.hip_ctx.launchKernel(self.fn_gemv_lm_head_t1, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn logitsGreedyArgmaxLse(
        self: *const HelperKernels,
        logits: ?*const anyopaque,
        part_max: ?*anyopaque,
        part_idx: ?*anyopaque,
        part_sum: ?*anyopaque,
        out_pair: ?*anyopaque,
        V: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (V == 0) return;
        const n_parts: u32 = @min(@as(u32, 256), (V + 255) / 256);
        var p_l = logits;
        var p_pm = part_max;
        var p_pi = part_idx;
        var p_ps = part_sum;
        var a_v = V;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_l), @ptrCast(&p_pm), @ptrCast(&p_pi), @ptrCast(&p_ps), @ptrCast(&a_v),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_greedy_stage1, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params1);

        var p_pm2: ?*const anyopaque = part_max;
        var p_pi2: ?*const anyopaque = part_idx;
        var p_ps2: ?*const anyopaque = part_sum;
        var p_op = out_pair;
        var a_np = n_parts;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_pm2), @ptrCast(&p_pi2), @ptrCast(&p_ps2), @ptrCast(&p_op), @ptrCast(&a_np),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_greedy_stage2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params2);
    }

    fn logitsSampleLse(
        self: *const HelperKernels,
        logits: ?*const anyopaque,
        io_params: ?*const anyopaque,
        part_max: ?*anyopaque,
        part_key: ?*anyopaque,
        part_idx: ?*anyopaque,
        part_pick_s: ?*anyopaque,
        part_sum: ?*anyopaque,
        out_pair: ?*anyopaque,
        V: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (V == 0) return;
        const n_parts: u32 = @min(@as(u32, 256), (V + 255) / 256);
        var p_l = logits;
        var p_io = io_params;
        var p_pm = part_max;
        var p_pk = part_key;
        var p_pi = part_idx;
        var p_ps_s = part_pick_s;
        var p_ps = part_sum;
        var a_v = V;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_l),    @ptrCast(&p_io), @ptrCast(&p_pm), @ptrCast(&p_pk),
            @ptrCast(&p_pi),   @ptrCast(&p_ps_s), @ptrCast(&p_ps), @ptrCast(&a_v),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_sample_stage1, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params1);

        var p_pm2: ?*const anyopaque = part_max;
        var p_pk2: ?*const anyopaque = part_key;
        var p_pi2: ?*const anyopaque = part_idx;
        var p_ps_s2: ?*const anyopaque = part_pick_s;
        var p_ps2: ?*const anyopaque = part_sum;
        var p_op = out_pair;
        var a_np = n_parts;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_pm2), @ptrCast(&p_pk2), @ptrCast(&p_pi2), @ptrCast(&p_ps_s2),
            @ptrCast(&p_ps2), @ptrCast(&p_op),  @ptrCast(&a_np),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_sample_stage2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params2);
    }

    fn rmsnormF32ToBf16T1(
        self: *const HelperKernels,
        n_vecs: u32,
        x0: ?*const anyopaque,
        w0: ?*const anyopaque,
        y0: ?*anyopaque,
        x1: ?*const anyopaque,
        w1: ?*const anyopaque,
        y1: ?*anyopaque,
        x2: ?*const anyopaque,
        w2: ?*const anyopaque,
        y2: ?*anyopaque,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (n_vecs == 0 or D == 0) return;
        var p_x0 = x0;
        var p_w0 = w0;
        var p_y0 = y0;
        var p_x1 = x1;
        var p_w1 = w1;
        var p_y1 = y1;
        var p_x2 = x2;
        var p_w2 = w2;
        var p_y2 = y2;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x0), @ptrCast(&p_w0), @ptrCast(&p_y0),
            @ptrCast(&p_x1), @ptrCast(&p_w1), @ptrCast(&p_y1),
            @ptrCast(&p_x2), @ptrCast(&p_w2), @ptrCast(&p_y2),
            @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_rmsnorm_f32_to_bf16_t1, .{ n_vecs, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn attnPrepKvT1(
        self: *const HelperKernels,
        q_raw: ?*const anyopaque,
        q_l2_scale: ?*const anyopaque,
        q_clipped: ?*anyopaque,
        rel_raw: ?*const anyopaque,
        rel_l2_scale: ?*const anyopaque,
        rel_clipped: ?*anyopaque,
        k_raw: ?*const anyopaque,
        k_sconv_w: ?*const anyopaque,
        k_dyn: ?*const anyopaque,
        k_state: ?*anyopaque,
        k_out: ?*anyopaque,
        v_raw: ?*const anyopaque,
        v_sconv_w: ?*const anyopaque,
        v_dyn: ?*const anyopaque,
        v_state: ?*anyopaque,
        v_out: ?*anyopaque,
        H_q: u32,
        H_kv: u32,
        D_h: u32,
        d_rel: u32,
        K_conv: u32,
        is_local: bool,
        update_state: bool,
        pos_offset: u32,
        qk_thresh: f32,
        rel_thresh: f32,
        log_alpha: f32,
        log_n_floor: f32,
        eps: f32,
        pos_ptr: ?*const anyopaque,
        kv_capacity: u32,
        pinned_prefix_len: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        const total_warps: u32 = 2 * H_q + 2 * H_kv;
        if (total_warps == 0) return;
        const gx: u32 = (total_warps + 3) / 4;
        var p_qr = q_raw;
        var p_qs = q_l2_scale;
        var p_qc = q_clipped;
        var p_rr = rel_raw;
        var p_rs = rel_l2_scale;
        var p_rc = rel_clipped;
        var p_kr = k_raw;
        var p_kw = k_sconv_w;
        var p_kd = k_dyn;
        var p_ks = k_state;
        var p_ko = k_out;
        var p_vr = v_raw;
        var p_vw = v_sconv_w;
        var p_vd = v_dyn;
        var p_vs = v_state;
        var p_vo = v_out;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_dh = D_h;
        var a_dr = d_rel;
        var a_kc = K_conv;
        var a_loc: u32 = if (is_local) 1 else 0;
        var a_upd: u32 = if (update_state) 1 else 0;
        var a_pos = pos_offset;
        var a_qkt = qk_thresh;
        var a_rlt = rel_thresh;
        var a_la = log_alpha;
        var a_lf = log_n_floor;
        var a_eps = eps;
        var p_pos = pos_ptr;
        var a_cap = kv_capacity;
        var a_pin = pinned_prefix_len;
        var params = [_]?*anyopaque{
            @ptrCast(&p_qr),  @ptrCast(&p_qs),  @ptrCast(&p_qc),
            @ptrCast(&p_rr),  @ptrCast(&p_rs),  @ptrCast(&p_rc),
            @ptrCast(&p_kr),  @ptrCast(&p_kw),  @ptrCast(&p_kd),  @ptrCast(&p_ks), @ptrCast(&p_ko),
            @ptrCast(&p_vr),  @ptrCast(&p_vw),  @ptrCast(&p_vd),  @ptrCast(&p_vs), @ptrCast(&p_vo),
            @ptrCast(&a_hq),  @ptrCast(&a_hkv), @ptrCast(&a_dh),  @ptrCast(&a_dr), @ptrCast(&a_kc),
            @ptrCast(&a_loc), @ptrCast(&a_upd), @ptrCast(&a_pos),
            @ptrCast(&a_qkt), @ptrCast(&a_rlt), @ptrCast(&a_la),  @ptrCast(&a_lf), @ptrCast(&a_eps),
            @ptrCast(&p_pos), @ptrCast(&a_cap), @ptrCast(&a_pin),
        };
        try self.hip_ctx.launchKernel(self.fn_attn_prep_kv_t1, .{ gx, 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    fn flashAttnDecodeGraphT1(
        self: *const HelperKernels,
        q: ?*const anyopaque,
        k_cache: ?*const anyopaque,
        v_cache: ?*const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        sink: ?*const anyopaque,
        o: ?*anyopaque,
        pos_ptr: ?*const anyopaque,
        kv_capacity: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        rel_extent: u32,
        d_rel: u32,
        sliding_window: u32,
        pinned_prefix_len: u32,
        scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (H_q == 0 or H_kv == 0 or D == 0) return;
        var p_q = q;
        var p_k = k_cache;
        var p_v = v_cache;
        var p_rs = rel_states;
        var p_rp = rel_proj;
        var p_sk = sink;
        var p_o = o;
        var p_pos = pos_ptr;
        var a_cap = kv_capacity;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_d = D;
        var a_re = rel_extent;
        var a_dr = d_rel;
        var a_sw = sliding_window;
        var a_pp = pinned_prefix_len;
        var a_sc = scale;
        var params = [_]?*anyopaque{
            @ptrCast(&p_q),   @ptrCast(&p_k),   @ptrCast(&p_v),   @ptrCast(&p_rs),
            @ptrCast(&p_rp),  @ptrCast(&p_sk),  @ptrCast(&p_o),   @ptrCast(&p_pos),
            @ptrCast(&a_cap), @ptrCast(&a_hq),  @ptrCast(&a_hkv), @ptrCast(&a_d),
            @ptrCast(&a_re),  @ptrCast(&a_dr),  @ptrCast(&a_sw),  @ptrCast(&a_pp),
            @ptrCast(&a_sc),
        };
        try self.hip_ctx.launchKernel(self.fn_flash_attn_decode_graph_t1, .{ H_q, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn sconvStaticResT1(
        self: *const HelperKernels,
        x: ?*const anyopaque,
        w_bf16: ?*const anyopaque,
        state_io: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        C: u32,
        K: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (C == 0) return;
        var p_x = x;
        var p_w = w_bf16;
        var p_s = state_io;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_c = C;
        var a_k = K;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_w), @ptrCast(&p_s), @ptrCast(&p_ri), @ptrCast(&p_ro),
            @ptrCast(&a_c), @ptrCast(&a_k), @ptrCast(&a_upd),
        };
        try self.hip_ctx.launchKernel(self.fn_sconv_static_res_t1, .{ grid1d(C), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn msgGateDownT1(
        self: *const HelperKernels,
        n_gates: u32,
        h0: ?*const anyopaque,
        m0: ?*const anyopaque,
        dw0: ?*const anyopaque,
        gl0: ?*anyopaque,
        h1: ?*const anyopaque,
        m1: ?*const anyopaque,
        dw1: ?*const anyopaque,
        gl1: ?*anyopaque,
        h2: ?*const anyopaque,
        m2: ?*const anyopaque,
        dw2: ?*const anyopaque,
        gl2: ?*anyopaque,
        D: u32,
        R: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (n_gates == 0 or D == 0 or R == 0) return;
        var p_h0 = h0;
        var p_m0 = m0;
        var p_dw0 = dw0;
        var p_gl0 = gl0;
        var p_h1 = h1;
        var p_m1 = m1;
        var p_dw1 = dw1;
        var p_gl1 = gl1;
        var p_h2 = h2;
        var p_m2 = m2;
        var p_dw2 = dw2;
        var p_gl2 = gl2;
        var a_d = D;
        var a_r = R;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_h0),  @ptrCast(&p_m0),  @ptrCast(&p_dw0), @ptrCast(&p_gl0),
            @ptrCast(&p_h1),  @ptrCast(&p_m1),  @ptrCast(&p_dw1), @ptrCast(&p_gl1),
            @ptrCast(&p_h2),  @ptrCast(&p_m2),  @ptrCast(&p_dw2), @ptrCast(&p_gl2),
            @ptrCast(&a_d),   @ptrCast(&a_r),   @ptrCast(&a_eps),
        };
        const gx: u32 = (R + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_msg_gate_down_t1, .{ gx, n_gates, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
    }

    fn msgGateMixT1(
        self: *const HelperKernels,
        n_gates: u32,
        h0: ?*const anyopaque,
        m0: ?*const anyopaque,
        gl0: ?*const anyopaque,
        fw0: ?*const anyopaque,
        gw0: ?*const anyopaque,
        out0: ?*anyopaque,
        h1: ?*const anyopaque,
        m1: ?*const anyopaque,
        gl1: ?*const anyopaque,
        fw1: ?*const anyopaque,
        gw1: ?*const anyopaque,
        out1: ?*anyopaque,
        h2: ?*const anyopaque,
        m2: ?*const anyopaque,
        gl2: ?*const anyopaque,
        fw2: ?*const anyopaque,
        gw2: ?*const anyopaque,
        out2: ?*anyopaque,
        D: u32,
        R: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (n_gates == 0 or D == 0 or R == 0) return;
        var p_h0 = h0;
        var p_m0 = m0;
        var p_gl0 = gl0;
        var p_fw0 = fw0;
        var p_gw0 = gw0;
        var p_o0 = out0;
        var p_h1 = h1;
        var p_m1 = m1;
        var p_gl1 = gl1;
        var p_fw1 = fw1;
        var p_gw1 = gw1;
        var p_o1 = out1;
        var p_h2 = h2;
        var p_m2 = m2;
        var p_gl2 = gl2;
        var p_fw2 = fw2;
        var p_gw2 = gw2;
        var p_o2 = out2;
        var a_d = D;
        var a_r = R;
        var params = [_]?*anyopaque{
            @ptrCast(&p_h0), @ptrCast(&p_m0), @ptrCast(&p_gl0), @ptrCast(&p_fw0), @ptrCast(&p_gw0), @ptrCast(&p_o0),
            @ptrCast(&p_h1), @ptrCast(&p_m1), @ptrCast(&p_gl1), @ptrCast(&p_fw1), @ptrCast(&p_gw1), @ptrCast(&p_o1),
            @ptrCast(&p_h2), @ptrCast(&p_m2), @ptrCast(&p_gl2), @ptrCast(&p_fw2), @ptrCast(&p_gw2), @ptrCast(&p_o2),
            @ptrCast(&a_d),  @ptrCast(&a_r),
        };
        const gx: u32 = (D + 15) / 16;
        try self.hip_ctx.launchKernel(self.fn_msg_gate_mix_t1, .{ gx, n_gates, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    fn blockAttnResT1(
        self: *const HelperKernels,
        block_states: ?*const anyopaque,
        partial_state: ?*const anyopaque,
        queries: ?*const anyopaque,
        out_f32: ?*anyopaque,
        w_bf16_0: ?*const anyopaque,
        w_bf16_1: ?*const anyopaque,
        w_bf16_2: ?*const anyopaque,
        y_bf16_0: ?*anyopaque,
        y_bf16_1: ?*anyopaque,
        y_bf16_2: ?*anyopaque,
        N_blocks: u32,
        Q: u32,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (Q == 0 or D == 0) return;
        var p_blk = block_states;
        var p_part = partial_state;
        var p_q = queries;
        var p_of = out_f32;
        var p_w0 = w_bf16_0;
        var p_w1 = w_bf16_1;
        var p_w2 = w_bf16_2;
        var p_y0 = y_bf16_0;
        var p_y1 = y_bf16_1;
        var p_y2 = y_bf16_2;
        var a_nb = N_blocks;
        var a_q = Q;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_blk), @ptrCast(&p_part), @ptrCast(&p_q),  @ptrCast(&p_of),
            @ptrCast(&p_w0),  @ptrCast(&p_w1),   @ptrCast(&p_w2),
            @ptrCast(&p_y0),  @ptrCast(&p_y1),   @ptrCast(&p_y2),
            @ptrCast(&a_nb),  @ptrCast(&a_q),    @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_block_attn_res_t1, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn blockAttnResDualT1(
        self: *const HelperKernels,
        blocks0: ?*const anyopaque,
        partial0: ?*const anyopaque,
        queries0: ?*const anyopaque,
        out0: ?*anyopaque,
        N_blocks0: u32,
        Q0: u32,
        blocks1: ?*const anyopaque,
        partial1: ?*const anyopaque,
        queries1: ?*const anyopaque,
        out1: ?*anyopaque,
        N_blocks1: u32,
        Q1: u32,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (D == 0) return;
        var p_b0 = blocks0;
        var p_p0 = partial0;
        var p_q0 = queries0;
        var p_o0 = out0;
        var a_nb0 = N_blocks0;
        var a_q0 = Q0;
        var p_b1 = blocks1;
        var p_p1 = partial1;
        var p_q1 = queries1;
        var p_o1 = out1;
        var a_nb1 = N_blocks1;
        var a_q1 = Q1;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_b0), @ptrCast(&p_p0), @ptrCast(&p_q0), @ptrCast(&p_o0), @ptrCast(&a_nb0), @ptrCast(&a_q0),
            @ptrCast(&p_b1), @ptrCast(&p_p1), @ptrCast(&p_q1), @ptrCast(&p_o1), @ptrCast(&a_nb1), @ptrCast(&a_q1),
            @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_block_attn_res_dual_t1, .{ 2, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeRouterGemvTopkT1(
        self: *const HelperKernels,
        x_bf16: ?*const anyopaque,
        router_w: ?*const anyopaque,
        gate_bias: ?*const anyopaque,
        sig_buf: ?*anyopaque,
        sel_buf: ?*anyopaque,
        topk_indices: ?*anyopaque,
        topk_weights: ?*anyopaque,
        D: u32,
        E: u32,
        K: u32,
        route_scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (E == 0 or K == 0) return;
        var p_x = x_bf16;
        var p_rw = router_w;
        var p_gb = gate_bias;
        var p_sig = sig_buf;
        var p_sel = sel_buf;
        var a_d = D;
        var a_e = E;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_rw), @ptrCast(&p_gb), @ptrCast(&p_sig), @ptrCast(&p_sel),
            @ptrCast(&a_d), @ptrCast(&a_e),
        };
        const gx: u32 = (E + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_moe_router_gemv_t1, .{ gx, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params1);

        var p_sig2: ?*const anyopaque = sig_buf;
        var p_sel2: ?*const anyopaque = sel_buf;
        var p_idx = topk_indices;
        var p_w = topk_weights;
        var a_ei: i32 = @intCast(E);
        var a_ki: i32 = @intCast(K);
        var a_rs = route_scale;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_sig2), @ptrCast(&p_sel2), @ptrCast(&p_idx), @ptrCast(&p_w),
            @ptrCast(&a_ei),   @ptrCast(&a_ki),   @ptrCast(&a_rs),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_router_topk_t1, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params2);
    }

    // ---- Batched B <= 4 shared-prefix decode launch wrappers ----

    fn rmsnormF32ToBf16B(
        self: *const HelperKernels,
        B: u32,
        n_vecs: u32,
        x0: ?*const anyopaque,
        w0: ?*const anyopaque,
        y0: ?*anyopaque,
        x1: ?*const anyopaque,
        w1: ?*const anyopaque,
        y1: ?*anyopaque,
        x2: ?*const anyopaque,
        w2: ?*const anyopaque,
        y2: ?*anyopaque,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or n_vecs == 0 or D == 0) return;
        var p_x0 = x0;
        var p_w0 = w0;
        var p_y0 = y0;
        var p_x1 = x1;
        var p_w1 = w1;
        var p_y1 = y1;
        var p_x2 = x2;
        var p_w2 = w2;
        var p_y2 = y2;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x0), @ptrCast(&p_w0), @ptrCast(&p_y0),
            @ptrCast(&p_x1), @ptrCast(&p_w1), @ptrCast(&p_y1),
            @ptrCast(&p_x2), @ptrCast(&p_w2), @ptrCast(&p_y2),
            @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_rmsnorm_f32_to_bf16_t1, .{ n_vecs, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn sconvStaticResB(
        self: *const HelperKernels,
        B: u32,
        x: ?*const anyopaque,
        w_bf16: ?*const anyopaque,
        state_io: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        C: u32,
        K: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or C == 0) return;
        var p_x = x;
        var p_w = w_bf16;
        var p_s = state_io;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_c = C;
        var a_k = K;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_w), @ptrCast(&p_s), @ptrCast(&p_ri), @ptrCast(&p_ro),
            @ptrCast(&a_c), @ptrCast(&a_k), @ptrCast(&a_upd),
        };
        try self.hip_ctx.launchKernel(self.fn_sconv_static_res_t1, .{ grid1d(C), B, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn msgGateDownB(
        self: *const HelperKernels,
        B: u32,
        n_gates: u32,
        h0: ?*const anyopaque,
        m0: ?*const anyopaque,
        dw0: ?*const anyopaque,
        gl0: ?*anyopaque,
        h1: ?*const anyopaque,
        m1: ?*const anyopaque,
        dw1: ?*const anyopaque,
        gl1: ?*anyopaque,
        h2: ?*const anyopaque,
        m2: ?*const anyopaque,
        dw2: ?*const anyopaque,
        gl2: ?*anyopaque,
        h_stride_d: u32,
        m_stride_d: u32,
        D: u32,
        R: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or n_gates == 0 or D == 0 or R == 0) return;
        const gx: u32 = (R + 1) / 2;
        var p_h0 = h0;
        var p_m0 = m0;
        var p_dw0 = dw0;
        var p_gl0 = gl0;
        var p_h1 = h1;
        var p_m1 = m1;
        var p_dw1 = dw1;
        var p_gl1 = gl1;
        var p_h2 = h2;
        var p_m2 = m2;
        var p_dw2 = dw2;
        var p_gl2 = gl2;
        var a_d = D;
        var a_r = R;
        var a_eps = eps;
        if (B == 1) {
            var params = [_]?*anyopaque{
                @ptrCast(&p_h0),  @ptrCast(&p_m0),  @ptrCast(&p_dw0), @ptrCast(&p_gl0),
                @ptrCast(&p_h1),  @ptrCast(&p_m1),  @ptrCast(&p_dw1), @ptrCast(&p_gl1),
                @ptrCast(&p_h2),  @ptrCast(&p_m2),  @ptrCast(&p_dw2), @ptrCast(&p_gl2),
                @ptrCast(&a_d),   @ptrCast(&a_r),   @ptrCast(&a_eps),
            };
            try self.hip_ctx.launchKernel(self.fn_msg_gate_down_t1, .{ gx, n_gates, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
        } else {
            var a_b = B;
            var a_hs = h_stride_d;
            var a_ms = m_stride_d;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h0),  @ptrCast(&p_m0),  @ptrCast(&p_dw0), @ptrCast(&p_gl0),
                @ptrCast(&p_h1),  @ptrCast(&p_m1),  @ptrCast(&p_dw1), @ptrCast(&p_gl1),
                @ptrCast(&p_h2),  @ptrCast(&p_m2),  @ptrCast(&p_dw2), @ptrCast(&p_gl2),
                @ptrCast(&a_b),   @ptrCast(&a_hs),  @ptrCast(&a_ms),
                @ptrCast(&a_d),   @ptrCast(&a_r),   @ptrCast(&a_eps),
            };
            try self.hip_ctx.launchKernel(self.fn_msg_gate_down_b, .{ gx, n_gates, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
        }
    }

    fn msgGateMixB(
        self: *const HelperKernels,
        B: u32,
        n_gates: u32,
        h0: ?*const anyopaque,
        m0: ?*const anyopaque,
        gl0: ?*const anyopaque,
        fw0: ?*const anyopaque,
        gw0: ?*const anyopaque,
        out0: ?*anyopaque,
        h1: ?*const anyopaque,
        m1: ?*const anyopaque,
        gl1: ?*const anyopaque,
        fw1: ?*const anyopaque,
        gw1: ?*const anyopaque,
        out1: ?*anyopaque,
        h2: ?*const anyopaque,
        m2: ?*const anyopaque,
        gl2: ?*const anyopaque,
        fw2: ?*const anyopaque,
        gw2: ?*const anyopaque,
        out2: ?*anyopaque,
        h_stride_d: u32,
        m_stride_d: u32,
        D: u32,
        R: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or n_gates == 0 or D == 0 or R == 0) return;
        const gx: u32 = (D + 15) / 16;
        var p_h0 = h0;
        var p_m0 = m0;
        var p_gl0 = gl0;
        var p_fw0 = fw0;
        var p_gw0 = gw0;
        var p_o0 = out0;
        var p_h1 = h1;
        var p_m1 = m1;
        var p_gl1 = gl1;
        var p_fw1 = fw1;
        var p_gw1 = gw1;
        var p_o1 = out1;
        var p_h2 = h2;
        var p_m2 = m2;
        var p_gl2 = gl2;
        var p_fw2 = fw2;
        var p_gw2 = gw2;
        var p_o2 = out2;
        var a_d = D;
        var a_r = R;
        if (B == 1) {
            var params = [_]?*anyopaque{
                @ptrCast(&p_h0), @ptrCast(&p_m0), @ptrCast(&p_gl0), @ptrCast(&p_fw0), @ptrCast(&p_gw0), @ptrCast(&p_o0),
                @ptrCast(&p_h1), @ptrCast(&p_m1), @ptrCast(&p_gl1), @ptrCast(&p_fw1), @ptrCast(&p_gw1), @ptrCast(&p_o1),
                @ptrCast(&p_h2), @ptrCast(&p_m2), @ptrCast(&p_gl2), @ptrCast(&p_fw2), @ptrCast(&p_gw2), @ptrCast(&p_o2),
                @ptrCast(&a_d),  @ptrCast(&a_r),
            };
            try self.hip_ctx.launchKernel(self.fn_msg_gate_mix_t1, .{ gx, n_gates, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
        } else {
            var a_b = B;
            var a_hs = h_stride_d;
            var a_ms = m_stride_d;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h0), @ptrCast(&p_m0), @ptrCast(&p_gl0), @ptrCast(&p_fw0), @ptrCast(&p_gw0), @ptrCast(&p_o0),
                @ptrCast(&p_h1), @ptrCast(&p_m1), @ptrCast(&p_gl1), @ptrCast(&p_fw1), @ptrCast(&p_gw1), @ptrCast(&p_o1),
                @ptrCast(&p_h2), @ptrCast(&p_m2), @ptrCast(&p_gl2), @ptrCast(&p_fw2), @ptrCast(&p_gw2), @ptrCast(&p_o2),
                @ptrCast(&a_b),  @ptrCast(&a_hs), @ptrCast(&a_ms),  @ptrCast(&a_d),   @ptrCast(&a_r),
            };
            try self.hip_ctx.launchKernel(self.fn_msg_gate_mix_b, .{ gx, n_gates, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
        }
    }

    fn blockAttnResB(
        self: *const HelperKernels,
        B: u32,
        block_states: ?*const anyopaque,
        partial_state: ?*const anyopaque,
        queries: ?*const anyopaque,
        out_f32: ?*anyopaque,
        w_bf16_0: ?*const anyopaque,
        w_bf16_1: ?*const anyopaque,
        w_bf16_2: ?*const anyopaque,
        y_bf16_0: ?*anyopaque,
        y_bf16_1: ?*anyopaque,
        y_bf16_2: ?*anyopaque,
        N_blocks: u32,
        Q: u32,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or Q == 0 or D == 0) return;
        var p_blk = block_states;
        var p_part = partial_state;
        var p_q = queries;
        var p_of = out_f32;
        var p_w0 = w_bf16_0;
        var p_w1 = w_bf16_1;
        var p_w2 = w_bf16_2;
        var p_y0 = y_bf16_0;
        var p_y1 = y_bf16_1;
        var p_y2 = y_bf16_2;
        var a_nb = N_blocks;
        var a_q = Q;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_blk), @ptrCast(&p_part), @ptrCast(&p_q),  @ptrCast(&p_of),
            @ptrCast(&p_w0),  @ptrCast(&p_w1),   @ptrCast(&p_w2),
            @ptrCast(&p_y0),  @ptrCast(&p_y1),   @ptrCast(&p_y2),
            @ptrCast(&a_nb),  @ptrCast(&a_q),    @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_block_attn_res_t1, .{ 1, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn blockAttnResDualB(
        self: *const HelperKernels,
        B: u32,
        blocks0: ?*const anyopaque,
        partial0: ?*const anyopaque,
        queries0: ?*const anyopaque,
        out0: ?*anyopaque,
        N_blocks0: u32,
        Q0: u32,
        blocks1: ?*const anyopaque,
        partial1: ?*const anyopaque,
        queries1: ?*const anyopaque,
        out1: ?*anyopaque,
        N_blocks1: u32,
        Q1: u32,
        D: u32,
        eps: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or D == 0) return;
        var p_b0 = blocks0;
        var p_p0 = partial0;
        var p_q0 = queries0;
        var p_o0 = out0;
        var a_nb0 = N_blocks0;
        var a_q0 = Q0;
        var p_b1 = blocks1;
        var p_p1 = partial1;
        var p_q1 = queries1;
        var p_o1 = out1;
        var a_nb1 = N_blocks1;
        var a_q1 = Q1;
        var a_d = D;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&p_b0), @ptrCast(&p_p0), @ptrCast(&p_q0), @ptrCast(&p_o0), @ptrCast(&a_nb0), @ptrCast(&a_q0),
            @ptrCast(&p_b1), @ptrCast(&p_p1), @ptrCast(&p_q1), @ptrCast(&p_o1), @ptrCast(&a_nb1), @ptrCast(&a_q1),
            @ptrCast(&a_d),  @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_block_attn_res_dual_t1, .{ 2, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn gemvAttnInB(
        self: *const HelperKernels,
        B: u32,
        x_q: ?*const anyopaque,
        x_k: ?*const anyopaque,
        x_v: ?*const anyopaque,
        wq: ?*const anyopaque,
        wgate: ?*const anyopaque,
        wr: ?*const anyopaque,
        wsink: ?*const anyopaque,
        wk: ?*const anyopaque,
        wv: ?*const anyopaque,
        wk_dyn: ?*const anyopaque,
        wv_dyn: ?*const anyopaque,
        out_q: ?*anyopaque,
        out_gate: ?*anyopaque,
        out_r: ?*anyopaque,
        out_sink: ?*anyopaque,
        out_k: ?*anyopaque,
        out_v: ?*anyopaque,
        out_kdyn: ?*anyopaque,
        out_vdyn: ?*anyopaque,
        D: u32,
        M_q: u32,
        M_gate: u32,
        M_r: u32,
        M_sink: u32,
        M_k: u32,
        M_v: u32,
        M_kdyn: u32,
        M_vdyn: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        const gx: u32 = ((M_q + 23) / 24) + ((M_gate + 23) / 24) + ((M_r + 23) / 24) + ((M_sink + 23) / 24) +
            ((M_k + 23) / 24) + ((M_v + 23) / 24) + ((M_kdyn + 23) / 24) + ((M_vdyn + 23) / 24);
        if (B == 0 or gx == 0) return;
        var p_xq = x_q;
        var p_xk = x_k;
        var p_xv = x_v;
        var p_wq = wq;
        var p_wg = wgate;
        var p_wr = wr;
        var p_ws = wsink;
        var p_wk = wk;
        var p_wv = wv;
        var p_wkd = wk_dyn;
        var p_wvd = wv_dyn;
        var p_oq = out_q;
        var p_og = out_gate;
        var p_or = out_r;
        var p_os = out_sink;
        var p_ok = out_k;
        var p_ov = out_v;
        var p_okd = out_kdyn;
        var p_ovd = out_vdyn;
        var a_b = B;
        var a_d = D;
        var a_mq = M_q;
        var a_mg = M_gate;
        var a_mr = M_r;
        var a_ms = M_sink;
        var a_mk = M_k;
        var a_mv = M_v;
        var a_mkd = M_kdyn;
        var a_mvd = M_vdyn;
        var params = [_]?*anyopaque{
            @ptrCast(&p_xq),  @ptrCast(&p_xk),  @ptrCast(&p_xv),  @ptrCast(&p_wq),  @ptrCast(&p_wg),
            @ptrCast(&p_wr),  @ptrCast(&p_ws),  @ptrCast(&p_wk),  @ptrCast(&p_wv),  @ptrCast(&p_wkd),
            @ptrCast(&p_wvd), @ptrCast(&p_oq),  @ptrCast(&p_og),  @ptrCast(&p_or),  @ptrCast(&p_os),
            @ptrCast(&p_ok),  @ptrCast(&p_ov),  @ptrCast(&p_okd), @ptrCast(&p_ovd), @ptrCast(&a_b),
            @ptrCast(&a_d),   @ptrCast(&a_mq),  @ptrCast(&a_mg),  @ptrCast(&a_mr),  @ptrCast(&a_ms),
            @ptrCast(&a_mk),  @ptrCast(&a_mv),  @ptrCast(&a_mkd), @ptrCast(&a_mvd),
        };
        try self.hip_ctx.launchKernel(self.fn_gemv_attn_in_b, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    inline fn computeWoKTile(B: u32, K: u32) u32 {
        const full_bytes: usize = @as(usize, B) * @as(usize, K) * @sizeOf(u16);
        if (full_bytes <= 16384) return K;
        const max_tile: u32 = @intCast((16384 / (@as(usize, B) * @sizeOf(u16))) & ~@as(usize, 255));
        const clamped_max: u32 = @max(@as(u32, 256), max_tile);
        if ((K & 511) == 0 and (K >> 1) <= clamped_max) return K >> 1;
        return @min(K, clamped_max);
    }

    fn gemvGatedWoB(
        self: *const HelperKernels,
        B: u32,
        attn_out: ?*const anyopaque,
        gate_pre: ?*const anyopaque,
        wo: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        sconv_w: ?*const anyopaque,
        state_io: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        D: u32,
        K: u32,
        K_conv: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or D == 0) return;
        const k_tile = computeWoKTile(B, K);
        var p_a = attn_out;
        var p_g = gate_pre;
        var p_w = wo;
        var p_o = out_bf16;
        var p_sw = sconv_w;
        var p_st = state_io;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_b = B;
        var a_d = D;
        var a_k = K;
        var a_kt = k_tile;
        var a_kc = K_conv;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_a),  @ptrCast(&p_g),  @ptrCast(&p_w),  @ptrCast(&p_o),
            @ptrCast(&p_sw), @ptrCast(&p_st), @ptrCast(&p_ri), @ptrCast(&p_ro),
            @ptrCast(&a_b),  @ptrCast(&a_d),  @ptrCast(&a_k),  @ptrCast(&a_kt),
            @ptrCast(&a_kc), @ptrCast(&a_upd),
        };
        const gx: u32 = (D + 7) / 8;
        const smem: u32 = B * k_tile * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_gemv_gated_wo_b, .{ gx, 1, 1 }, .{ 256, 1, 1 }, smem, stream, &params);
    }

    fn gemvLmHeadB(
        self: *const HelperKernels,
        B: u32,
        x: ?*const anyopaque,
        w: ?*const anyopaque,
        out_f32: ?*anyopaque,
        V: u32,
        D: u32,
        softcap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or V == 0) return;
        var p_x = x;
        var p_w = w;
        var p_o = out_f32;
        var a_b = B;
        var a_v = V;
        var a_d = D;
        var a_sc = softcap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_w), @ptrCast(&p_o), @ptrCast(&a_b),
            @ptrCast(&a_v), @ptrCast(&a_d), @ptrCast(&a_sc),
        };
        const gx: u32 = (V + 15) / 16;
        try self.hip_ctx.launchKernel(self.fn_gemv_lm_head_b, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn gemvLmHeadSampleLseB(
        self: *const HelperKernels,
        B: u32,
        x: ?*const anyopaque,
        w: ?*const anyopaque,
        io_params: ?*const anyopaque,
        io_mode: u32,
        part_max: ?*anyopaque,
        part_key: ?*anyopaque,
        part_idx: ?*anyopaque,
        part_pick_s: ?*anyopaque,
        part_sum: ?*anyopaque,
        out_pairs: ?*anyopaque,
        V: u32,
        D: u32,
        softcap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or V == 0) return;
        const n_parts: u32 = @min(@as(u32, 384), (V + 15) / 16);
        var p_x = x;
        var p_w = w;
        var p_io = io_params;
        var p_pm = part_max;
        var p_pk = part_key;
        var p_pi = part_idx;
        var p_ps_s = part_pick_s;
        var p_ps = part_sum;
        var a_b = B;
        var a_v = V;
        var a_d = D;
        var a_sc = softcap;
        var a_iom = io_mode;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_x),    @ptrCast(&p_w),   @ptrCast(&p_io),   @ptrCast(&p_pm),
            @ptrCast(&p_pk),   @ptrCast(&p_pi),  @ptrCast(&p_ps_s), @ptrCast(&p_ps),
            @ptrCast(&a_b),    @ptrCast(&a_v),   @ptrCast(&a_d),    @ptrCast(&a_sc),
            @ptrCast(&a_iom),
        };
        try self.hip_ctx.launchKernel(self.fn_gemv_lm_head_sample_stage1_b, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params1);

        var p_pm2: ?*const anyopaque = part_max;
        var p_pk2: ?*const anyopaque = part_key;
        var p_pi2: ?*const anyopaque = part_idx;
        var p_ps_s2: ?*const anyopaque = part_pick_s;
        var p_ps2: ?*const anyopaque = part_sum;
        var p_op = out_pairs;
        var a_np = n_parts;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_pm2), @ptrCast(&p_pk2), @ptrCast(&p_pi2), @ptrCast(&p_ps_s2),
            @ptrCast(&p_ps2), @ptrCast(&p_op),  @ptrCast(&a_np),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_sample_stage2_b, .{ 1, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params2);
    }

    fn moeRouterGemvTopkDedupB(
        self: *const HelperKernels,
        B: u32,
        x_bf16: ?*const anyopaque,
        router_w: ?*const anyopaque,
        gate_bias: ?*const anyopaque,
        sig_buf: ?*anyopaque,
        sel_buf: ?*anyopaque,
        topk_indices: ?*anyopaque,
        topk_weights: ?*anyopaque,
        uniq_exp: ?*anyopaque,
        uniq_bmask: ?*anyopaque,
        uniq_kslot: ?*anyopaque,
        n_uniq_out: ?*anyopaque,
        D: u32,
        E: u32,
        K: u32,
        route_scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or E == 0 or K == 0) return;
        var p_x = x_bf16;
        var p_rw = router_w;
        var p_gb = gate_bias;
        var p_sig = sig_buf;
        var p_sel = sel_buf;
        var a_b = B;
        var a_d = D;
        var a_e = E;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_rw), @ptrCast(&p_gb), @ptrCast(&p_sig), @ptrCast(&p_sel),
            @ptrCast(&a_b), @ptrCast(&a_d),  @ptrCast(&a_e),
        };
        const gx: u32 = (E + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_moe_router_gemv_b, .{ gx, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params1);

        var p_sig2: ?*const anyopaque = sig_buf;
        var p_sel2: ?*const anyopaque = sel_buf;
        var p_ti = topk_indices;
        var p_tw = topk_weights;
        var p_ue = uniq_exp;
        var p_um = uniq_bmask;
        var p_uk = uniq_kslot;
        var p_nu = n_uniq_out;
        var a_b2 = B;
        var a_ei: i32 = @intCast(E);
        var a_ki: i32 = @intCast(K);
        var a_rs = route_scale;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_sig2), @ptrCast(&p_sel2), @ptrCast(&p_ti), @ptrCast(&p_tw),
            @ptrCast(&p_ue),   @ptrCast(&p_um),   @ptrCast(&p_uk), @ptrCast(&p_nu),
            @ptrCast(&a_b2),   @ptrCast(&a_ei),   @ptrCast(&a_ki), @ptrCast(&a_rs),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_router_topk_dedup_b, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params2);
    }

    fn moeRouterGemvTopkB(
        self: *const HelperKernels,
        B: u32,
        x_bf16: ?*const anyopaque,
        router_w: ?*const anyopaque,
        gate_bias: ?*const anyopaque,
        sig_buf: ?*anyopaque,
        sel_buf: ?*anyopaque,
        topk_indices: ?*anyopaque,
        topk_weights: ?*anyopaque,
        D: u32,
        E: u32,
        K: u32,
        route_scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or E == 0 or K == 0) return;
        var p_x = x_bf16;
        var p_rw = router_w;
        var p_gb = gate_bias;
        var p_sig = sig_buf;
        var p_sel = sel_buf;
        var a_b = B;
        var a_d = D;
        var a_e = E;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_rw), @ptrCast(&p_gb), @ptrCast(&p_sig), @ptrCast(&p_sel),
            @ptrCast(&a_b), @ptrCast(&a_d),  @ptrCast(&a_e),
        };
        const gx: u32 = (E + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_moe_router_gemv_b, .{ gx, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params1);

        var p_sig2: ?*const anyopaque = sig_buf;
        var p_sel2: ?*const anyopaque = sel_buf;
        var p_idx = topk_indices;
        var p_w = topk_weights;
        var a_ei: i32 = @intCast(E);
        var a_ki: i32 = @intCast(K);
        var a_rs = route_scale;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_sig2), @ptrCast(&p_sel2), @ptrCast(&p_idx), @ptrCast(&p_w),
            @ptrCast(&a_ei),   @ptrCast(&a_ki),   @ptrCast(&a_rs),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_router_topk_t1, .{ B, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params2);
    }

    fn moeBatchDedupExperts(
        self: *const HelperKernels,
        topk_indices: ?*const anyopaque,
        uniq_exp: ?*anyopaque,
        uniq_bmask: ?*anyopaque,
        uniq_kslot: ?*anyopaque,
        n_uniq_out: ?*anyopaque,
        B: u32,
        K_top: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_ti = topk_indices;
        var p_ue = uniq_exp;
        var p_um = uniq_bmask;
        var p_uk = uniq_kslot;
        var p_nu = n_uniq_out;
        var a_b = B;
        var a_k = K_top;
        var params = [_]?*anyopaque{
            @ptrCast(&p_ti), @ptrCast(&p_ue), @ptrCast(&p_um), @ptrCast(&p_uk),
            @ptrCast(&p_nu), @ptrCast(&a_b),  @ptrCast(&a_k),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_batch_dedup_experts, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    fn moeDecodeW13SwigluDedupB(
        self: *const HelperKernels,
        B: u32,
        x_bf16: ?*const anyopaque,
        w13_data: ?*const anyopaque,
        w13_scales: ?*const anyopaque,
        w13_amax: ?*const anyopaque,
        uniq_exp: ?*const anyopaque,
        uniq_bmask: ?*const anyopaque,
        uniq_kslot: ?*const anyopaque,
        act_bf16: ?*anyopaque,
        D: i32,
        I: i32,
        K_top: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        gate_cap: f32,
        up_cap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_x = x_bf16;
        var p_d = w13_data;
        var p_s = w13_scales;
        var p_a = w13_amax;
        var p_ue = uniq_exp;
        var p_um = uniq_bmask;
        var p_uk = uniq_kslot;
        var p_act = act_bf16;
        var a_b = B;
        var a_d = D;
        var a_i = I;
        var a_k = K_top;
        var a_fmt = expert_format;
        var a_den = outer_scale_denominator;
        var a_gc = gate_cap;
        var a_uc = up_cap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x),   @ptrCast(&p_d),   @ptrCast(&p_s),   @ptrCast(&p_a),
            @ptrCast(&p_ue),  @ptrCast(&p_um),  @ptrCast(&p_uk),  @ptrCast(&p_act),
            @ptrCast(&a_b),   @ptrCast(&a_d),   @ptrCast(&a_i),   @ptrCast(&a_k),
            @ptrCast(&a_fmt), @ptrCast(&a_den), @ptrCast(&a_gc),  @ptrCast(&a_uc),
        };
        const gx: u32 = @intCast((@as(usize, @intCast(I)) + 23) / 24);
        const gy: u32 = B * @as(u32, @intCast(K_top));
        try self.hip_ctx.launchKernel(self.fn_moe_decode_w13_swiglu_dedup_b_r3, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeDecodeW2ReduceDedupB(
        self: *const HelperKernels,
        B: u32,
        act_bf16: ?*const anyopaque,
        w2_data: ?*const anyopaque,
        w2_scales: ?*const anyopaque,
        w2_amax: ?*const anyopaque,
        topk_weights: ?*const anyopaque,
        uniq_exp: ?*const anyopaque,
        uniq_bmask: ?*const anyopaque,
        uniq_kslot: ?*const anyopaque,
        n_uniq_ptr: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        D: i32,
        I: i32,
        K_top: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_act = act_bf16;
        var p_d = w2_data;
        var p_s = w2_scales;
        var p_a = w2_amax;
        var p_tw = topk_weights;
        var p_ue = uniq_exp;
        var p_um = uniq_bmask;
        var p_uk = uniq_kslot;
        var p_nu = n_uniq_ptr;
        var p_out = out_bf16;
        var a_b = B;
        var a_d = D;
        var a_i = I;
        var a_k = K_top;
        var a_fmt = expert_format;
        var a_den = outer_scale_denominator;
        var params = [_]?*anyopaque{
            @ptrCast(&p_act), @ptrCast(&p_d),   @ptrCast(&p_s),   @ptrCast(&p_a),
            @ptrCast(&p_tw),  @ptrCast(&p_ue),  @ptrCast(&p_um),  @ptrCast(&p_uk),
            @ptrCast(&p_nu),  @ptrCast(&p_out), @ptrCast(&a_b),   @ptrCast(&a_d),
            @ptrCast(&a_i),   @ptrCast(&a_k),   @ptrCast(&a_fmt), @ptrCast(&a_den),
        };
        const gx: u32 = @intCast((@as(usize, @intCast(D)) + 7) / 8);
        try self.hip_ctx.launchKernel(self.fn_moe_decode_w2_reduce_dedup_b, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn attnPrepKvB(
        self: *const HelperKernels,
        B: u32,
        q_raw: ?*const anyopaque,
        q_l2_scale: ?*const anyopaque,
        q_clipped: ?*anyopaque,
        rel_raw: ?*const anyopaque,
        rel_l2_scale: ?*const anyopaque,
        rel_clipped: ?*anyopaque,
        k_raw: ?*const anyopaque,
        k_sconv_w: ?*const anyopaque,
        k_dyn: ?*const anyopaque,
        k_state: ?*anyopaque,
        k_suffix: ?*anyopaque,
        v_raw: ?*const anyopaque,
        v_sconv_w: ?*const anyopaque,
        v_dyn: ?*const anyopaque,
        v_state: ?*anyopaque,
        v_suffix: ?*anyopaque,
        H_q: u32,
        H_kv: u32,
        D_h: u32,
        d_rel: u32,
        K_conv: u32,
        is_local: bool,
        qk_thresh: f32,
        rel_thresh: f32,
        log_alpha: f32,
        log_n_floor: f32,
        eps: f32,
        io_ptr: ?*const anyopaque,
        suffix_cap: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        const total_warps: u32 = 2 * H_q + 2 * H_kv;
        if (B == 0 or total_warps == 0) return;
        const gx: u32 = (total_warps + 3) / 4;
        var p_qr = q_raw;
        var p_qs = q_l2_scale;
        var p_qc = q_clipped;
        var p_rr = rel_raw;
        var p_rs = rel_l2_scale;
        var p_rc = rel_clipped;
        var p_kr = k_raw;
        var p_kw = k_sconv_w;
        var p_kd = k_dyn;
        var p_ks = k_state;
        var p_ko = k_suffix;
        var p_vr = v_raw;
        var p_vw = v_sconv_w;
        var p_vd = v_dyn;
        var p_vs = v_state;
        var p_vo = v_suffix;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_dh = D_h;
        var a_dr = d_rel;
        var a_kc = K_conv;
        var a_loc: u32 = if (is_local) 1 else 0;
        var a_qkt = qk_thresh;
        var a_rlt = rel_thresh;
        var a_la = log_alpha;
        var a_lf = log_n_floor;
        var a_eps = eps;
        var p_io = io_ptr;
        var a_sc = suffix_cap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_qr),  @ptrCast(&p_qs),  @ptrCast(&p_qc),
            @ptrCast(&p_rr),  @ptrCast(&p_rs),  @ptrCast(&p_rc),
            @ptrCast(&p_kr),  @ptrCast(&p_kw),  @ptrCast(&p_kd),  @ptrCast(&p_ks), @ptrCast(&p_ko),
            @ptrCast(&p_vr),  @ptrCast(&p_vw),  @ptrCast(&p_vd),  @ptrCast(&p_vs), @ptrCast(&p_vo),
            @ptrCast(&a_hq),  @ptrCast(&a_hkv), @ptrCast(&a_dh),  @ptrCast(&a_dr), @ptrCast(&a_kc),
            @ptrCast(&a_loc), @ptrCast(&a_qkt), @ptrCast(&a_rlt), @ptrCast(&a_la), @ptrCast(&a_lf),
            @ptrCast(&a_eps), @ptrCast(&p_io),  @ptrCast(&a_sc),
        };
        try self.hip_ctx.launchKernel(self.fn_attn_prep_kv_b, .{ gx, B, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    fn flashAttnDecodeGraphB(
        self: *const HelperKernels,
        B: u32,
        q: ?*const anyopaque,
        k_prefix: ?*const anyopaque,
        v_prefix: ?*const anyopaque,
        k_suffix: ?*const anyopaque,
        v_suffix: ?*const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        sink: ?*const anyopaque,
        o: ?*anyopaque,
        io_ptr: ?*const anyopaque,
        kv_capacity: u32,
        suffix_cap: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        rel_extent: u32,
        d_rel: u32,
        sliding_window: u32,
        pinned_prefix_len: u32,
        scale: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or H_q == 0 or H_kv == 0 or D == 0) return;
        var p_q = q;
        var p_kp = k_prefix;
        var p_vp = v_prefix;
        var p_ks = k_suffix;
        var p_vs = v_suffix;
        var p_rs = rel_states;
        var p_rp = rel_proj;
        var p_sk = sink;
        var p_o = o;
        var p_io = io_ptr;
        var a_cap = kv_capacity;
        var a_sc = suffix_cap;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_d = D;
        var a_re = rel_extent;
        var a_dr = d_rel;
        var a_sw = sliding_window;
        var a_pp = pinned_prefix_len;
        var a_scl = scale;
        var params = [_]?*anyopaque{
            @ptrCast(&p_q),   @ptrCast(&p_kp),  @ptrCast(&p_vp),  @ptrCast(&p_ks),  @ptrCast(&p_vs),
            @ptrCast(&p_rs),  @ptrCast(&p_rp),  @ptrCast(&p_sk),  @ptrCast(&p_o),   @ptrCast(&p_io),
            @ptrCast(&a_cap), @ptrCast(&a_sc),  @ptrCast(&a_hq),  @ptrCast(&a_hkv), @ptrCast(&a_d),
            @ptrCast(&a_re),  @ptrCast(&a_dr),  @ptrCast(&a_sw),  @ptrCast(&a_pp),  @ptrCast(&a_scl),
        };
        try self.hip_ctx.launchKernel(self.fn_flash_attn_decode_graph_b, .{ H_q, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn logitsSampleLseB(
        self: *const HelperKernels,
        B: u32,
        logits: ?*const anyopaque,
        io_params: ?*const anyopaque,
        part_max: ?*anyopaque,
        part_key: ?*anyopaque,
        part_idx: ?*anyopaque,
        part_pick_s: ?*anyopaque,
        part_sum: ?*anyopaque,
        out_pairs: ?*anyopaque,
        V: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (B == 0 or V == 0) return;
        const n_parts: u32 = @min(@as(u32, 256), (V + 255) / 256);
        var p_l = logits;
        var p_io = io_params;
        var p_pm = part_max;
        var p_pk = part_key;
        var p_pi = part_idx;
        var p_ps_s = part_pick_s;
        var p_ps = part_sum;
        var a_v = V;
        var params1 = [_]?*anyopaque{
            @ptrCast(&p_l),    @ptrCast(&p_io),   @ptrCast(&p_pm), @ptrCast(&p_pk),
            @ptrCast(&p_pi),   @ptrCast(&p_ps_s), @ptrCast(&p_ps), @ptrCast(&a_v),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_sample_stage1_b, .{ n_parts, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params1);

        var p_pm2: ?*const anyopaque = part_max;
        var p_pk2: ?*const anyopaque = part_key;
        var p_pi2: ?*const anyopaque = part_idx;
        var p_ps_s2: ?*const anyopaque = part_pick_s;
        var p_ps2: ?*const anyopaque = part_sum;
        var p_op = out_pairs;
        var a_np = n_parts;
        var params2 = [_]?*anyopaque{
            @ptrCast(&p_pm2), @ptrCast(&p_pk2), @ptrCast(&p_pi2), @ptrCast(&p_ps_s2),
            @ptrCast(&p_ps2), @ptrCast(&p_op),  @ptrCast(&a_np),
        };
        try self.hip_ctx.launchKernel(self.fn_logits_sample_stage2_b, .{ 1, B, 1 }, .{ 256, 1, 1 }, 0, stream, &params2);
    }

    fn moeSmallBatchBuildMap(
        self: *const HelperKernels,
        topk_idx: ?*const anyopaque,
        topk_w: ?*const anyopaque,
        offsets: ?*anyopaque,
        sorted_toks: ?*anyopaque,
        sorted_kpos: ?*anyopaque,
        sorted_w: ?*anyopaque,
        T: i32,
        K_top: i32,
        E: i32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_ti = topk_idx;
        var p_tw = topk_w;
        var p_off = offsets;
        var p_st = sorted_toks;
        var p_sk = sorted_kpos;
        var p_sw = sorted_w;
        var a_t = T;
        var a_k = K_top;
        var a_e = E;
        var params = [_]?*anyopaque{
            @ptrCast(&p_ti), @ptrCast(&p_tw), @ptrCast(&p_off), @ptrCast(&p_st),
            @ptrCast(&p_sk), @ptrCast(&p_sw), @ptrCast(&a_t),   @ptrCast(&a_k),
            @ptrCast(&a_e),
        };
        try self.hip_ctx.launchKernel(self.fn_moe_small_batch_build_map, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeSmallBatchW13Swiglu(
        self: *const HelperKernels,
        T: u32,
        x_bf16: ?*const anyopaque,
        w13_data: ?*const anyopaque,
        w13_scales: ?*const anyopaque,
        w13_amax: ?*const anyopaque,
        offsets: ?*const anyopaque,
        sorted_toks: ?*const anyopaque,
        act_bf16: ?*anyopaque,
        gate_up_bf16: ?*anyopaque,
        D: i32,
        I: i32,
        E: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        gate_cap: f32,
        up_cap: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_x = x_bf16;
        var p_wd = w13_data;
        var p_ws = w13_scales;
        var p_wa = w13_amax;
        var p_off = offsets;
        var p_st = sorted_toks;
        var p_act = act_bf16;
        var p_gu = gate_up_bf16;
        var a_d = D;
        var a_i = I;
        var a_fmt = expert_format;
        var a_osd = outer_scale_denominator;
        var a_gc = gate_cap;
        var a_uc = up_cap;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x),   @ptrCast(&p_wd),  @ptrCast(&p_ws), @ptrCast(&p_wa),
            @ptrCast(&p_off), @ptrCast(&p_st),  @ptrCast(&p_act), @ptrCast(&p_gu),
            @ptrCast(&a_d),   @ptrCast(&a_i),   @ptrCast(&a_fmt),
            @ptrCast(&a_osd), @ptrCast(&a_gc),  @ptrCast(&a_uc),
        };
        const gy: u32 = @intCast(E);
        if (T < 16) {
            const gx: u32 = @intCast(@divTrunc(I + 7, 8));
            const tm_max: u32 = if (D <= 2560) 6 else 4;
            const smem: u32 = tm_max * @as(u32, @intCast(D)) * @sizeOf(u16);
            try self.hip_ctx.launchKernel(self.fn_moe_small_batch_w13_swiglu_tm6, .{ gx, gy, 1 }, .{ 256, 1, 1 }, smem, stream, &params);
        } else {
            const gx: u32 = @intCast(@divTrunc(I + 63, 64));
            try self.hip_ctx.launchKernel(self.fn_moe_small_batch_w13_swiglu, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
        }
    }

    fn moeSmallBatchW2Scatter(
        self: *const HelperKernels,
        T: u32,
        act_bf16: ?*const anyopaque,
        w2_data: ?*const anyopaque,
        w2_scales: ?*const anyopaque,
        w2_amax: ?*const anyopaque,
        offsets: ?*const anyopaque,
        sorted_toks: ?*const anyopaque,
        sorted_w: ?*const anyopaque,
        out_f32: ?*anyopaque,
        D: i32,
        I: i32,
        E: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_act = act_bf16;
        var p_wd = w2_data;
        var p_ws = w2_scales;
        var p_wa = w2_amax;
        var p_off = offsets;
        var p_st = sorted_toks;
        var p_sw = sorted_w;
        var p_out = out_f32;
        var a_d = D;
        var a_i = I;
        var a_fmt = expert_format;
        var a_osd = outer_scale_denominator;
        var params = [_]?*anyopaque{
            @ptrCast(&p_act), @ptrCast(&p_wd),  @ptrCast(&p_ws),  @ptrCast(&p_wa),
            @ptrCast(&p_off), @ptrCast(&p_st),  @ptrCast(&p_sw),  @ptrCast(&p_out),
            @ptrCast(&a_d),   @ptrCast(&a_i),   @ptrCast(&a_fmt), @ptrCast(&a_osd),
        };
        const gy: u32 = @intCast(E);
        if (T < 16) {
            const gx: u32 = @intCast(@divTrunc(D + 7, 8));
            const tm_max: u32 = if (I <= 1536) 8 else 4;
            const smem: u32 = tm_max * @as(u32, @intCast(I)) * @sizeOf(u16);
            try self.hip_ctx.launchKernel(self.fn_moe_small_batch_w2_scatter_tm8, .{ gx, gy, 1 }, .{ 256, 1, 1 }, smem, stream, &params);
        } else {
            const gx: u32 = @intCast(@divTrunc(D + 63, 64));
            try self.hip_ctx.launchKernel(self.fn_moe_small_batch_w2_scatter, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
        }
    }

    fn moeSmallBatchBwdW2Fused(
        self: *const HelperKernels,
        d_out_bf16: ?*const anyopaque,
        act_bf16: ?*const anyopaque,
        w2_data: ?*const anyopaque,
        w2_scales: ?*const anyopaque,
        w2_amax: ?*const anyopaque,
        offsets: ?*const anyopaque,
        sorted_toks: ?*const anyopaque,
        sorted_kpos: ?*const anyopaque,
        sorted_w: ?*const anyopaque,
        d_act_bf16: ?*anyopaque,
        d_topk_w: ?*anyopaque,
        D: i32,
        I: i32,
        E: i32,
        K_top: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_dout = d_out_bf16;
        var p_act = act_bf16;
        var p_wd = w2_data;
        var p_ws = w2_scales;
        var p_wa = w2_amax;
        var p_off = offsets;
        var p_st = sorted_toks;
        var p_sk = sorted_kpos;
        var p_sw = sorted_w;
        var p_da = d_act_bf16;
        var p_dtw = d_topk_w;
        var a_d = D;
        var a_i = I;
        var a_k = K_top;
        var a_fmt = expert_format;
        var a_osd = outer_scale_denominator;
        var params = [_]?*anyopaque{
            @ptrCast(&p_dout), @ptrCast(&p_act), @ptrCast(&p_wd),  @ptrCast(&p_ws),
            @ptrCast(&p_wa),   @ptrCast(&p_off), @ptrCast(&p_st),  @ptrCast(&p_sk),
            @ptrCast(&p_sw),   @ptrCast(&p_da),  @ptrCast(&p_dtw), @ptrCast(&a_d),
            @ptrCast(&a_i),    @ptrCast(&a_k),   @ptrCast(&a_fmt), @ptrCast(&a_osd),
        };
        const gx: u32 = @intCast(@divTrunc(I + 127, 128));
        const gy: u32 = @intCast(E);
        try self.hip_ctx.launchKernel(self.fn_moe_small_batch_bwd_w2_fused, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn moeSmallBatchBwdW13Scatter(
        self: *const HelperKernels,
        d_gate_up_bf16: ?*const anyopaque,
        w13_data: ?*const anyopaque,
        w13_scales: ?*const anyopaque,
        w13_amax: ?*const anyopaque,
        offsets: ?*const anyopaque,
        sorted_toks: ?*const anyopaque,
        d_x_f32: ?*anyopaque,
        D: i32,
        I: i32,
        E: i32,
        expert_format: i32,
        outer_scale_denominator: f32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_dgu = d_gate_up_bf16;
        var p_wd = w13_data;
        var p_ws = w13_scales;
        var p_wa = w13_amax;
        var p_off = offsets;
        var p_st = sorted_toks;
        var p_dx = d_x_f32;
        var a_d = D;
        var a_i = I;
        var a_fmt = expert_format;
        var a_osd = outer_scale_denominator;
        var params = [_]?*anyopaque{
            @ptrCast(&p_dgu), @ptrCast(&p_wd),  @ptrCast(&p_ws),  @ptrCast(&p_wa),
            @ptrCast(&p_off), @ptrCast(&p_st),  @ptrCast(&p_dx),  @ptrCast(&a_d),
            @ptrCast(&a_i),   @ptrCast(&a_fmt), @ptrCast(&a_osd),
        };
        const gx: u32 = @intCast(@divTrunc(D + 127, 128));
        const gy: u32 = @intCast(E);
        try self.hip_ctx.launchKernel(self.fn_moe_small_batch_bwd_w13_scatter, .{ gx, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn flashAttnPrefillKvCache(
        self: *const HelperKernels,
        q: ?*const anyopaque,
        k_cache: ?*const anyopaque,
        v_cache: ?*const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        sink: ?*const anyopaque,
        o: ?*anyopaque,
        T: u32,
        pos_offset: u32,
        kv_cap: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        rel_extent: u32,
        d_rel: u32,
        swa_win: u32,
        pin_len: u32,
        scale: f32,
        pos_ptr: ?*const anyopaque,
        sink_is_th: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        var p_q = q;
        var p_k = k_cache;
        var p_v = v_cache;
        var p_rs = rel_states;
        var p_rp = rel_proj;
        var p_sk = sink;
        var p_o = o;
        var a_t: i32 = @intCast(T);
        var a_po: i32 = @intCast(pos_offset);
        var a_cap: i32 = @intCast(kv_cap);
        var a_hq: i32 = @intCast(H_q);
        var a_hkv: i32 = @intCast(H_kv);
        var a_d: i32 = @intCast(D);
        var a_re: i32 = @intCast(rel_extent);
        var a_dr: i32 = @intCast(d_rel);
        var a_sw: i32 = @intCast(swa_win);
        var a_pl: i32 = @intCast(pin_len);
        var a_sc: f32 = scale;
        var p_pos = pos_ptr;
        var a_sth: i32 = if (sink_is_th) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_q),   @ptrCast(&p_k),  @ptrCast(&p_v),   @ptrCast(&p_rs),
            @ptrCast(&p_rp),  @ptrCast(&p_sk), @ptrCast(&p_o),   @ptrCast(&a_t),
            @ptrCast(&a_po),  @ptrCast(&a_cap), @ptrCast(&a_hq), @ptrCast(&a_hkv),
            @ptrCast(&a_d),   @ptrCast(&a_re), @ptrCast(&a_dr),  @ptrCast(&a_sw),
            @ptrCast(&a_pl),  @ptrCast(&a_sc), @ptrCast(&p_pos), @ptrCast(&a_sth),
        };
        try self.hip_ctx.launchKernel(self.fn_flash_attn_prefill_kv_cache, .{ H_q, T, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn attnPrepKvSeqT(
        self: *const HelperKernels,
        q_raw: ?*const anyopaque,
        q_l2_scale: ?*const anyopaque,
        q_clipped: ?*anyopaque,
        rel_raw: ?*const anyopaque,
        rel_l2_scale: ?*const anyopaque,
        rel_clipped: ?*anyopaque,
        k_raw: ?*const anyopaque,
        k_sconv_w: ?*const anyopaque,
        k_dyn: ?*const anyopaque,
        k_state: ?*anyopaque,
        k_trace: ?*anyopaque,
        k_out: ?*anyopaque,
        v_raw: ?*const anyopaque,
        v_sconv_w: ?*const anyopaque,
        v_dyn: ?*const anyopaque,
        v_state: ?*anyopaque,
        v_trace: ?*anyopaque,
        v_out: ?*anyopaque,
        T: u32,
        H_q: u32,
        H_kv: u32,
        D_h: u32,
        d_rel: u32,
        K_conv: u32,
        is_local: bool,
        update_state: bool,
        direct_kv_write: bool,
        pos_offset: u32,
        qk_thresh: f32,
        rel_thresh: f32,
        log_alpha: f32,
        log_n_floor: f32,
        eps: f32,
        pos_ptr: ?*const anyopaque,
        kv_capacity: u32,
        pinned_prefix_len: u32,
        stream: rocm.hip.hipStream_t,
    ) !void {
        const total_warps: u32 = 2 * T * H_q + 2 * H_kv;
        if (T == 0 or total_warps == 0) return;
        const gx: u32 = (total_warps + 3) / 4;
        var p_qr = q_raw;
        var p_qs = q_l2_scale;
        var p_qc = q_clipped;
        var p_rr = rel_raw;
        var p_rs = rel_l2_scale;
        var p_rc = rel_clipped;
        var p_kr = k_raw;
        var p_kw = k_sconv_w;
        var p_kd = k_dyn;
        var p_ks = k_state;
        var p_kt = k_trace;
        var p_ko = k_out;
        var p_vr = v_raw;
        var p_vw = v_sconv_w;
        var p_vd = v_dyn;
        var p_vs = v_state;
        var p_vt = v_trace;
        var p_vo = v_out;
        var a_t = T;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_dh = D_h;
        var a_dr = d_rel;
        var a_kc = K_conv;
        var a_loc: u32 = if (is_local) 1 else 0;
        var a_upd: u32 = if (update_state) 1 else 0;
        var a_dkv: u32 = if (direct_kv_write) 1 else 0;
        var a_pos = pos_offset;
        var a_qkt = qk_thresh;
        var a_rlt = rel_thresh;
        var a_la = log_alpha;
        var a_lf = log_n_floor;
        var a_eps = eps;
        var p_pos = pos_ptr;
        var a_cap = kv_capacity;
        var a_pin = pinned_prefix_len;
        var params = [_]?*anyopaque{
            @ptrCast(&p_qr),  @ptrCast(&p_qs),  @ptrCast(&p_qc),
            @ptrCast(&p_rr),  @ptrCast(&p_rs),  @ptrCast(&p_rc),
            @ptrCast(&p_kr),  @ptrCast(&p_kw),  @ptrCast(&p_kd),  @ptrCast(&p_ks), @ptrCast(&p_kt), @ptrCast(&p_ko),
            @ptrCast(&p_vr),  @ptrCast(&p_vw),  @ptrCast(&p_vd),  @ptrCast(&p_vs), @ptrCast(&p_vt), @ptrCast(&p_vo),
            @ptrCast(&a_t),   @ptrCast(&a_hq),  @ptrCast(&a_hkv), @ptrCast(&a_dh), @ptrCast(&a_dr), @ptrCast(&a_kc),
            @ptrCast(&a_loc), @ptrCast(&a_upd), @ptrCast(&a_dkv), @ptrCast(&a_pos),
            @ptrCast(&a_qkt), @ptrCast(&a_rlt), @ptrCast(&a_la),  @ptrCast(&a_lf), @ptrCast(&a_eps),
            @ptrCast(&p_pos), @ptrCast(&a_cap), @ptrCast(&a_pin),
        };
        try self.hip_ctx.launchKernel(self.fn_attn_prep_kv_seq_t, .{ gx, 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    fn gemvGatedWoSeqT(
        self: *const HelperKernels,
        T: u32,
        attn_out: ?*const anyopaque,
        gate_pre: ?*const anyopaque,
        wo: ?*const anyopaque,
        sconv_w: ?*const anyopaque,
        state_io: ?*anyopaque,
        trace_out: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        D: u32,
        K: u32,
        K_conv: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (T == 0 or D == 0) return;
        const k_tile = computeWoKTile(T, K);
        var p_a = attn_out;
        var p_g = gate_pre;
        var p_w = wo;
        var p_sw = sconv_w;
        var p_st = state_io;
        var p_tr = trace_out;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_t = T;
        var a_d = D;
        var a_k = K;
        var a_kt = k_tile;
        var a_kc = K_conv;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_a),  @ptrCast(&p_g),  @ptrCast(&p_w),  @ptrCast(&p_sw),
            @ptrCast(&p_st), @ptrCast(&p_tr), @ptrCast(&p_ri), @ptrCast(&p_ro),
            @ptrCast(&a_t),  @ptrCast(&a_d),  @ptrCast(&a_k),  @ptrCast(&a_kt),
            @ptrCast(&a_kc), @ptrCast(&a_upd),
        };
        const gx: u32 = (D + 7) / 8;
        const smem: u32 = T * k_tile * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_gemv_gated_wo_seq_t, .{ gx, 1, 1 }, .{ 256, 1, 1 }, smem, stream, &params);
    }

    fn sconvStaticResSeqT(
        self: *const HelperKernels,
        T: u32,
        x: ?*const anyopaque,
        w_bf16: ?*const anyopaque,
        state_io: ?*anyopaque,
        trace_out: ?*anyopaque,
        res_in: ?*const anyopaque,
        res_out: ?*anyopaque,
        C: u32,
        K: u32,
        update_state: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (T == 0 or C == 0) return;
        var p_x = x;
        var p_w = w_bf16;
        var p_s = state_io;
        var p_tr = trace_out;
        var p_ri = res_in;
        var p_ro = res_out;
        var a_t = T;
        var a_c = C;
        var a_k = K;
        var a_upd: u32 = if (update_state) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x),  @ptrCast(&p_w),  @ptrCast(&p_s),  @ptrCast(&p_tr),
            @ptrCast(&p_ri), @ptrCast(&p_ro), @ptrCast(&a_t),  @ptrCast(&a_c),
            @ptrCast(&a_k),  @ptrCast(&a_upd),
        };
        try self.hip_ctx.launchKernel(self.fn_sconv_static_res_seq_t, .{ grid1d(C), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }
};

pub const ExpertFormat = enum {
    bf16,
    nvfp4,
    mxfp8,
};

pub const MessageGateWeights = struct {
    /// `[R, 2*D]` BF16
    down_w: ?*anyopaque = null,
    /// `[D, R]` BF16
    forget_w: ?*anyopaque = null,
    /// `[D, R]` BF16
    gain_w: ?*anyopaque = null,
};

pub const LayerWeights = struct {
    is_local: bool,
    is_loop: bool,
    expert_format: ExpertFormat = .bf16,

    // Block AttnRes queries (FP32)
    /// `[1, D]` for sliding layers, `[3, D]` for global layers (null for layer 0)
    attn_query_f32: ?*anyopaque = null,
    /// `[1, D]` FP32
    mlp_query_f32: ?*anyopaque = null,

    // Input RMSNorm weights (BF16 `[D]`)
    attn_norm_w: ?*anyopaque = null, // sliding layers
    q_input_norm_w: ?*anyopaque = null, // global layers
    k_input_norm_w: ?*anyopaque = null, // global layers
    v_input_norm_w: ?*anyopaque = null, // global layers
    mlp_norm_w: ?*anyopaque = null,

    // Attention projections (BF16 row-major `[out, in]`)
    wq: ?*anyopaque = null, // [H_q * D_h, D]
    wk: ?*anyopaque = null, // [H_kv * D_h, D]
    wv: ?*anyopaque = null, // [H_kv * D_h, D]
    wo: ?*anyopaque = null, // [D, H_q * D_h]
    gate_attn: ?*anyopaque = null, // [H_q * D_h, D]
    sink_proj: ?*anyopaque = null, // [H_q, D]
    wr: ?*anyopaque = null, // [H_q * d_rel, D]
    rel_proj: ?*anyopaque = null, // [d_rel, rel_extent] BF16

    // L2Clip scales (BF16)
    q_l2_scale: ?*anyopaque = null, // [H_q, D_h]
    rel_l2_scale: ?*anyopaque = null, // [H_q, d_rel]

    // Short Convolutions (BF16)
    k_sconv_w: ?*anyopaque = null, // sliding: [H_kv*D_h, K]; global: static_w [K, H_kv*D_h]
    k_sconv_dyn_proj: ?*anyopaque = null, // global only: [H_kv * K, D]
    v_sconv_w: ?*anyopaque = null,
    v_sconv_dyn_proj: ?*anyopaque = null,
    attn_sconv_w: ?*anyopaque = null, // [D, K]
    mlp_sconv_w: ?*anyopaque = null, // [D, K]

    // MoE Router (BF16 weight `[E, D]` + FP32 bias `[E]`)
    router_w: ?*anyopaque = null,
    router_bias_f32: ?*anyopaque = null,

    // MoE Experts: either BF16 (`w13_bf16 [E, 2*I, D]`, `w2_bf16 [E, D, I]`) or quantized NVFP4/MXFP8
    w13_data: ?*anyopaque = null,
    w13_scales: ?*anyopaque = null,
    w13_amax: ?*anyopaque = null,
    w2_data: ?*anyopaque = null,
    w2_scales: ?*anyopaque = null,
    w2_amax: ?*anyopaque = null,

    // Loop Controllers (only populated when `is_loop == true`: Q, K, V, MLP)
    controllers: [4]MessageGateWeights = @splat(.{}),
};

pub const ModelWeights = struct {
    allocator: std.mem.Allocator,
    hip_ctx: *const rocm.Hip,
    cfg: ModelConfig,
    layers: []LayerWeights,
    /// Cross-pass MessageAttentionResidual queries `[core_len, 4, D]` FP32.
    cross_pass_queries_f32: ?*anyopaque = null,
    /// Final BlockAttnRes query `[1, D]` FP32.
    final_query_f32: ?*anyopaque = null,
    /// Final RMSNorm weight `[D]` BF16.
    final_norm_w: ?*anyopaque = null,
    /// Unembed / LM head weight `[unpadded_vocab_size, D]` BF16.
    lm_head_w: ?*anyopaque = null,
    /// Tracks all GPU allocations owned by `ModelWeights` for clean teardown.
    owned_allocs: std.ArrayList(?*anyopaque) = .empty,
    total_vram_bytes: usize = 0,

    fn allocGpu(self: *ModelWeights, bytes: usize) !?*anyopaque {
        const req = @max(bytes, 256);
        const ptr = try self.hip_ctx.malloc(req);
        try self.owned_allocs.append(self.allocator, ptr);
        self.total_vram_bytes += req;
        return ptr;
    }

    fn uploadBf16Random(self: *ModelWeights, rng: std.Random, elems: usize, scale: f32) !?*anyopaque {
        const host = try self.allocator.alloc(u16, elems);
        defer self.allocator.free(host);
        for (host) |*x| {
            const v = (rng.float(f32) * 2.0 - 1.0) * scale;
            x.* = rocm.f32ToBf16(v);
        }
        const ptr = try self.allocGpu(elems * @sizeOf(u16));
        try self.hip_ctx.memcpyHtoD(ptr, std.mem.sliceAsBytes(host));
        return ptr;
    }

    fn uploadBf16Const(self: *ModelWeights, elems: usize, val: f32) !?*anyopaque {
        const host = try self.allocator.alloc(u16, elems);
        defer self.allocator.free(host);
        @memset(host, rocm.f32ToBf16(val));
        const ptr = try self.allocGpu(elems * @sizeOf(u16));
        try self.hip_ctx.memcpyHtoD(ptr, std.mem.sliceAsBytes(host));
        return ptr;
    }

    fn uploadF32Const(self: *ModelWeights, elems: usize, val: f32) !?*anyopaque {
        const host = try self.allocator.alloc(f32, elems);
        defer self.allocator.free(host);
        @memset(host, val);
        const ptr = try self.allocGpu(elems * @sizeOf(f32));
        try self.hip_ctx.memcpyHtoD(ptr, std.mem.sliceAsBytes(host));
        return ptr;
    }

    pub fn initSynthetic(allocator: std.mem.Allocator, hip_ctx: *const rocm.Hip, cfg: ModelConfig, seed: u64) !ModelWeights {
        const layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        for (0..cfg.num_hidden_layers) |l| {
            layers[l] = .{
                .is_local = cfg.isLocalLayer(@intCast(l)),
                .is_loop = cfg.isLoopLayer(@intCast(l)),
            };
        }

        var self = ModelWeights{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .layers = layers,
        };
        errdefer self.deinit();

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const D: usize = cfg.hidden_size;
        const I: usize = cfg.intermediate_size;
        const E: usize = cfg.n_routed_experts;
        const K_conv: usize = cfg.sconv_kernel_size;
        const R: usize = cfg.loop_config.gate_rank;
        const d_rel: usize = cfg.d_rel;
        const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D))) * 0.5;

        for (0..cfg.num_hidden_layers) |l_usize| {
            const l: u32 = @intCast(l_usize);
            const is_local = cfg.isLocalLayer(l);
            const is_loop = cfg.isLoopLayer(l);
            const H_q: usize = cfg.numHeads(l);
            const H_kv: usize = cfg.numKvHeads(l);
            const D_h: usize = cfg.headDim(l);
            const rel_ext: usize = cfg.relExtentForLayer(l);

            var lw = LayerWeights{
                .is_local = is_local,
                .is_loop = is_loop,
                .expert_format = .bf16,
            };

            if (l > 0) {
                const nq: usize = if (is_local) 1 else 3;
                lw.attn_query_f32 = try self.uploadF32Const(nq * D, 0.0);
            }
            lw.mlp_query_f32 = try self.uploadF32Const(D, 0.0);

            if (is_local) {
                lw.attn_norm_w = try self.uploadBf16Const(D, 1.0);
            } else {
                lw.q_input_norm_w = try self.uploadBf16Const(D, 1.0);
                lw.k_input_norm_w = try self.uploadBf16Const(D, 1.0);
                lw.v_input_norm_w = try self.uploadBf16Const(D, 1.0);
            }
            lw.mlp_norm_w = try self.uploadBf16Const(D, 1.0);

            lw.wq = try self.uploadBf16Random(rng, H_q * D_h * D, w_scale);
            lw.wk = try self.uploadBf16Random(rng, H_kv * D_h * D, w_scale);
            lw.wv = try self.uploadBf16Random(rng, H_kv * D_h * D, w_scale);
            lw.wo = try self.uploadBf16Random(rng, D * H_q * D_h, w_scale);
            lw.gate_attn = try self.uploadBf16Random(rng, H_q * D_h * D, w_scale);
            lw.sink_proj = try self.uploadBf16Random(rng, H_q * D, w_scale * 0.25);
            lw.wr = try self.uploadBf16Random(rng, H_q * d_rel * D, w_scale);
            lw.rel_proj = try self.uploadBf16Random(rng, d_rel * rel_ext, 0.02);

            lw.q_l2_scale = try self.uploadBf16Const(H_q * D_h, 1.0);
            lw.rel_l2_scale = try self.uploadBf16Const(H_q * d_rel, 1.0);

            lw.k_sconv_w = try self.uploadBf16Const(K_conv * H_kv * D_h, 0.05);
            lw.v_sconv_w = try self.uploadBf16Const(K_conv * H_kv * D_h, 0.05);
            if (!is_local) {
                lw.k_sconv_dyn_proj = try self.uploadBf16Random(rng, H_kv * K_conv * D, 0.01);
                lw.v_sconv_dyn_proj = try self.uploadBf16Random(rng, H_kv * K_conv * D, 0.01);
            }
            lw.attn_sconv_w = try self.uploadBf16Const(D * K_conv, 0.05);
            lw.mlp_sconv_w = try self.uploadBf16Const(D * K_conv, 0.05);

            lw.router_w = try self.uploadBf16Random(rng, E * D, w_scale);
            lw.router_bias_f32 = try self.uploadF32Const(E, 0.0);

            lw.w13_data = try self.uploadBf16Random(rng, E * 2 * I * D, w_scale);
            lw.w2_data = try self.uploadBf16Random(rng, E * D * I, w_scale);

            if (is_loop) {
                for (0..4) |ci| {
                    lw.controllers[ci] = .{
                        .down_w = try self.uploadBf16Random(rng, R * 2 * D, w_scale * 0.5),
                        .forget_w = try self.uploadBf16Random(rng, D * R, w_scale * 0.25),
                        .gain_w = try self.uploadBf16Random(rng, D * R, w_scale * 0.25),
                    };
                }
            }

            self.layers[l_usize] = lw;
        }

        const core_len: usize = cfg.loop_config.coreLayerCount();
        self.cross_pass_queries_f32 = try self.uploadF32Const(@max(core_len, 1) * 4 * D, 0.0);
        self.final_query_f32 = try self.uploadF32Const(D, 0.0);
        self.final_norm_w = try self.uploadBf16Const(D, 1.0);
        self.lm_head_w = try self.uploadBf16Random(rng, @as(usize, cfg.unpadded_vocab_size) * D, w_scale);

        return self;
    }

    fn uploadRawBytes(self: *ModelWeights, bytes: []const u8) !?*anyopaque {
        const ptr = try self.allocGpu(bytes.len);
        if (bytes.len > 0) {
            try self.hip_ctx.memcpyHtoD(ptr, bytes);
        }
        return ptr;
    }

    /// De-interleave `mlp.experts.w13_weight` / `w13_weight_scale` from Thinking Machines'
    /// checkpoint layout `[E, 2*I, row_bytes]` where rows alternate `(gate[0], up[0], gate[1], up[1], ...)`
    /// into contiguous split layout `[E, (gate[0..I], up[0..I]), row_bytes]` expected by all
    /// BF16/NVFP4/MXFP8 SwiGLU forward/backward and fused T=1 decode kernels.
    fn uploadDeinterleavedW13(self: *ModelWeights, view: safetensors.TensorView) !?*anyopaque {
        const shape = view.meta.shapeSlice();
        if (shape.len != 3 or shape[0] == 0 or shape[1] == 0 or (shape[1] & 1) != 0) {
            return self.uploadRawBytes(view.bytes);
        }
        const E = shape[0];
        const two_I = shape[1];
        const I = two_I / 2;
        const expert_bytes = view.bytes.len / E;
        const row_bytes = expert_bytes / two_I;
        if (E * two_I * row_bytes != view.bytes.len) {
            return self.uploadRawBytes(view.bytes);
        }

        const ptr = try self.allocGpu(view.bytes.len);
        const host = try self.allocator.alloc(u8, view.bytes.len);
        defer self.allocator.free(host);

        for (0..E) |e| {
            const src_e = view.bytes[e * expert_bytes .. (e + 1) * expert_bytes];
            const dst_e = host[e * expert_bytes .. (e + 1) * expert_bytes];
            for (0..I) |i| {
                const src_g = src_e[(2 * i) * row_bytes .. (2 * i + 1) * row_bytes];
                const src_u = src_e[(2 * i + 1) * row_bytes .. (2 * i + 2) * row_bytes];
                @memcpy(dst_e[i * row_bytes .. (i + 1) * row_bytes], src_g);
                @memcpy(dst_e[(I + i) * row_bytes .. (I + i + 1) * row_bytes], src_u);
            }
        }
        if (host.len > 0) {
            try self.hip_ctx.memcpyHtoD(ptr, host);
        }
        return ptr;
    }

    /// Stream model weights from a zero-copy `SafetensorsCollection` into RX 7900 XTX VRAM,
    /// leaving `model.llm.embed.weight` in CPU RAM and skipping vision/MTP tensors.
    pub fn loadFromSafetensors(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        cfg: ModelConfig,
        col: *const safetensors.SafetensorsCollection,
    ) !ModelWeights {
        const layers = try allocator.alloc(LayerWeights, cfg.num_hidden_layers);
        for (0..cfg.num_hidden_layers) |l| {
            layers[l] = .{
                .is_local = cfg.isLocalLayer(@intCast(l)),
                .is_loop = cfg.isLoopLayer(@intCast(l)),
            };
        }

        var self = ModelWeights{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .layers = layers,
        };
        errdefer self.deinit();

        const D: usize = cfg.hidden_size;
        const core_len: usize = cfg.loop_config.coreLayerCount();

        // Interleave `middle_cycle_cross_pass_queries` + `middle_cycle_cross_pass_kv_queries`
        // per verified SGLang layout: (Q_attn, Q_k, Q_v, Q_mlp) = (cpq[2c], cpkv[2c], cpkv[2c+1], cpq[2c+1]).
        if (col.get("model.llm.middle_cycle_cross_pass_queries")) |cpq| {
            if (col.get("model.llm.middle_cycle_cross_pass_kv_queries")) |cpkv| {
                const cpq_f = cpq.asSlice(f32);
                const cpkv_f = cpkv.asSlice(f32);
                const packed_q = try allocator.alloc(f32, core_len * 4 * D);
                defer allocator.free(packed_q);
                for (0..core_len) |c| {
                    @memcpy(packed_q[(c * 4 + 0) * D .. (c * 4 + 1) * D], cpq_f[(2 * c) * D .. (2 * c + 1) * D]);
                    @memcpy(packed_q[(c * 4 + 1) * D .. (c * 4 + 2) * D], cpkv_f[(2 * c) * D .. (2 * c + 1) * D]);
                    @memcpy(packed_q[(c * 4 + 2) * D .. (c * 4 + 3) * D], cpkv_f[(2 * c + 1) * D .. (2 * c + 2) * D]);
                    @memcpy(packed_q[(c * 4 + 3) * D .. (c * 4 + 4) * D], cpq_f[(2 * c + 1) * D .. (2 * c + 2) * D]);
                }
                self.cross_pass_queries_f32 = try self.uploadRawBytes(std.mem.sliceAsBytes(packed_q));
            }
        }

        const LoaderCtx = struct { mw: *ModelWeights };
        _ = try col.streamAll(LoaderCtx{ .mw = &self }, struct {
            fn onTensor(ctx: LoaderCtx, view: safetensors.TensorView, placement: safetensors.TensorPlacement) !void {
                if (placement != .gpu_vram) return;
                const name = view.meta.name;
                if (std.mem.eql(u8, name, "model.llm.norm.weight")) {
                    ctx.mw.final_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                } else if (std.mem.eql(u8, name, "model.llm.unembed.weight")) {
                    ctx.mw.lm_head_w = try ctx.mw.uploadRawBytes(view.bytes);
                } else if (std.mem.eql(u8, name, "model.llm.attn_res.output_query")) {
                    ctx.mw.final_query_f32 = try ctx.mw.uploadRawBytes(view.bytes);
                } else if (std.mem.startsWith(u8, name, "model.llm.attn_res.attn_queries.")) {
                    const idx = std.fmt.parseInt(usize, name["model.llm.attn_res.attn_queries.".len..], 10) catch return;
                    // Layer 0 has no attention_input BlockAttnRes; attn_queries.0..22 map to layers[1..23]
                    if (idx + 1 < ctx.mw.layers.len) ctx.mw.layers[idx + 1].attn_query_f32 = try ctx.mw.uploadRawBytes(view.bytes);
                } else if (std.mem.startsWith(u8, name, "model.llm.attn_res.mlp_queries.")) {
                    const idx = std.fmt.parseInt(usize, name["model.llm.attn_res.mlp_queries.".len..], 10) catch return;
                    if (idx < ctx.mw.layers.len) ctx.mw.layers[idx].mlp_query_f32 = try ctx.mw.uploadRawBytes(view.bytes);
                } else if (std.mem.startsWith(u8, name, "model.llm.layers.")) {
                    const rest = name["model.llm.layers.".len..];
                    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return;
                    const idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return;
                    if (idx >= ctx.mw.layers.len) return;
                    const sub = rest[dot + 1 ..];
                    const lw = &ctx.mw.layers[idx];
                    if (std.mem.eql(u8, sub, "attn_norm.weight")) {
                        lw.attn_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "q_input_norm.weight")) {
                        lw.q_input_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "k_input_norm.weight")) {
                        lw.k_input_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "v_input_norm.weight")) {
                        lw.v_input_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp_norm.weight")) {
                        lw.mlp_norm_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.wq_du.weight")) {
                        lw.wq = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.wk_dv.weight")) {
                        lw.wk = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.wv_dv.weight")) {
                        lw.wv = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.wo_ud.weight")) {
                        lw.wo = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.gate_attn.weight")) {
                        lw.gate_attn = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.attn_sink_proj.weight")) {
                        lw.sink_proj = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.wr_du.weight")) {
                        lw.wr = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.rel_logits_proj.proj")) {
                        lw.rel_proj = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.q_l2_clip.scale")) {
                        lw.q_l2_scale = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.rel_l2_clip.scale")) {
                        lw.rel_l2_scale = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.k_sconv.weight") or std.mem.eql(u8, sub, "attn.k_sconv.static_w")) {
                        lw.k_sconv_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.k_sconv.weight_proj")) {
                        lw.k_sconv_dyn_proj = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.v_sconv.weight") or std.mem.eql(u8, sub, "attn.v_sconv.static_w")) {
                        lw.v_sconv_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn.v_sconv.weight_proj")) {
                        lw.v_sconv_dyn_proj = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "attn_sconv.weight")) {
                        lw.attn_sconv_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp_sconv.weight")) {
                        lw.mlp_sconv_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.gate.weight")) {
                        lw.router_w = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.gate.bias")) {
                        lw.router_bias_f32 = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w13_weight")) {
                        lw.w13_data = try ctx.mw.uploadDeinterleavedW13(view);
                        lw.expert_format = switch (view.meta.dtype) {
                            .U8 => .nvfp4,
                            .F8_E4M3 => .mxfp8,
                            else => .bf16,
                        };
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w13_weight_scale")) {
                        lw.w13_scales = try ctx.mw.uploadDeinterleavedW13(view);
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w13_weight_scale_2") or std.mem.eql(u8, sub, "mlp.experts.w13_weight_amax")) {
                        lw.w13_amax = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w2_weight")) {
                        lw.w2_data = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w2_weight_scale")) {
                        lw.w2_scales = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.eql(u8, sub, "mlp.experts.w2_weight_scale_2") or std.mem.eql(u8, sub, "mlp.experts.w2_weight_amax")) {
                        lw.w2_amax = try ctx.mw.uploadRawBytes(view.bytes);
                    } else if (std.mem.startsWith(u8, sub, "controllers.")) {
                        const crel = sub["controllers.".len..];
                        const cdot = std.mem.indexOfScalar(u8, crel, '.') orelse return;
                        const cname = crel[0..cdot];
                        const cfield = crel[cdot + 1 ..];
                        const ci: usize = if (std.mem.eql(u8, cname, "attn")) 0 else if (std.mem.eql(u8, cname, "k")) 1 else if (std.mem.eql(u8, cname, "v")) 2 else if (std.mem.eql(u8, cname, "mlp")) 3 else return;
                        if (std.mem.eql(u8, cfield, "down_weight")) {
                            lw.controllers[ci].down_w = try ctx.mw.uploadRawBytes(view.bytes);
                        } else if (std.mem.eql(u8, cfield, "forget_weight")) {
                            lw.controllers[ci].forget_w = try ctx.mw.uploadRawBytes(view.bytes);
                        } else if (std.mem.eql(u8, cfield, "gain_weight")) {
                            lw.controllers[ci].gain_w = try ctx.mw.uploadRawBytes(view.bytes);
                        }
                    }
                }
            }
        }.onTensor);

        return self;
    }

    pub fn deinit(self: *ModelWeights) void {
        for (self.owned_allocs.items) |p| {
            if (p != null) self.hip_ctx.free(p) catch {};
        }
        self.owned_allocs.deinit(self.allocator);
        self.allocator.free(self.layers);
    }
};

pub const RlLossInputs = struct {
    old_logprobs: ?[]const f32 = null,
    ref_logprobs: ?[]const f32 = null,
    advantages: ?[]const f32 = null,
    clip_low: f32 = 0.8,
    clip_high: f32 = 1.2,
    kl_beta: f32 = 0.0,
    /// When false, `cross_entropy` computes exact `L = sum(-weights[t] * logprob[t])`
    /// without per-sequence `1/sum(weights)` rescaling (required by Tinker SDK `forward_backward_custom` / DPO).
    normalize_ce_weights: bool = true,
};

pub const ForwardBackwardResult = struct {
    allocator: std.mem.Allocator,
    loss: f32,
    logprobs: []f32,
    grad_norm: f32,
    num_tokens: usize,
    active_passes: u32,
    tier_cache_bytes_offloaded: usize = 0,
    tier_cache_bytes_prefetched: usize = 0,

    pub fn deinit(self: *ForwardBackwardResult) void {
        self.allocator.free(self.logprobs);
    }
};

pub const OptimStepResult = struct {
    step: u32,
    grad_norm: f32,
    param_norm: f32,
    optimizer: config.OptimizerType,
};

pub const SamplingParams = struct {
    max_tokens: u32 = 32,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    seed: u64 = 42,
    stop_token_id: ?u32 = null,
    extra_stop_tokens: []const u32 = &.{},
    /// Optional per-request pass override (validated against `is_varloop`).
    num_passes: ?u32 = null,
    /// Optional per-request shared KV override (validated against `is_varloop`).
    loop_share_cache: ?bool = null,
    /// Optional LoopCD configuration.
    loopcd: LoopCDConfig = .{},
    /// Optional incremental grammar / JSON-schema / regex constrained decoder.
    grammar: ?*grammar_mod.GrammarMatcher = null,
    /// Optional token-by-token live streaming callback (invoked immediately as each token is generated).
    on_token: ?*const fn (ctx: *anyopaque, token: u32) void = null,
    on_token_ctx: ?*anyopaque = null,
    /// Optional pointer updated with `prompt_cache_hit_tokens` right after prefix lookup (before first `on_token`).
    prefill_cache_hit_out: ?*u32 = null,
    /// Enable 3-tier multi-turn prefix KV cache reuse (`VRAM <-> Pinned DDR4 <-> SSD`).
    /// Disabled by default for raw `engine.sample()` microbenchmarks; enabled on HTTP server endpoints.
    enable_prefix_cache: bool = false,
    /// Enable lossless DSpark speculative decoding when `mtp.safetensors` is loaded.
    enable_speculative: bool = true,
};

pub const SampleResult = struct {
    allocator: std.mem.Allocator,
    tokens: []u32,
    /// Guided behavior `log_softmax(z')` at sampled tokens (unbiased for Tinker off-policy RL!).
    logprobs: []f32,
    active_passes: u32,
    loop_share_cache: bool,
    loopcd_applied: bool,
    prompt_cache_hit_tokens: u32 = 0,

    pub fn deinit(self: *SampleResult) void {
        self.allocator.free(self.tokens);
        self.allocator.free(self.logprobs);
    }
};

/// Cache key identifying a captured T=1 greedy decode HIP Graph.
const DecodeGraphKey = struct {
    kv_hash: u64,
    arena_base: usize,
    passes: u32,
    pinned_prefix_len: u32,
    kv_max_seq_len: u32,
    loop_share_cache: bool,
};

const DecodeGraphEntry = struct {
    exec: rocm.hip.hipGraphExec_t = null,
    key: ?DecodeGraphKey = null,
    embed_gpu: ?*anyopaque = null,
};

const BatchDecodeGraphKey = struct {
    kv_hash: u64,
    batch_state_hash: u64,
    arena_base: usize,
    batch_size: u32,
    passes: u32,
    pinned_prefix_len: u32,
    kv_max_seq_len: u32,
    loop_share_cache: bool,
};

const BatchDecodeGraphEntry = struct {
    exec: rocm.hip.hipGraphExec_t = null,
    key: ?BatchDecodeGraphKey = null,
    embed_gpu: ?*anyopaque = null,
};

const VerifyGraphKey = struct {
    kv_hash: u64,
    arena_base: usize,
    taps_gpu: usize,
    trace_blob_gpu: usize,
    sconv_descs_gpu: usize,
    verify_t: u32,
    passes: u32,
    pinned_prefix_len: u32,
    kv_max_seq_len: u32,
    loop_share_cache: bool,
    record_sconv_trace: bool,
};

const VerifyGraphEntry = struct {
    exec: rocm.hip.hipGraphExec_t = null,
    key: ?VerifyGraphKey = null,
    embed_gpu: ?*anyopaque = null,
};

const MoeSavedAct = struct {
    valid: bool = false,
    router_logits: ?*anyopaque = null,
    topk_idx: ?*anyopaque = null,
    topk_w: ?*anyopaque = null,
    offsets: ?*anyopaque = null,
    sorted_toks: ?*anyopaque = null,
    sorted_kpos: ?*anyopaque = null,
    sorted_w: ?*anyopaque = null,
    act_bf16: ?*anyopaque = null,
    gate_up_bf16: ?*anyopaque = null,
};

const LayerSavedAct = struct {
    valid: bool = false,
    q_pre_mg: ?*anyopaque = null,
    k_pre_mg: ?*anyopaque = null,
    v_pre_mg: ?*anyopaque = null,
    mlp_pre_mg: ?*anyopaque = null,
    glat_bufs: [4]?*anyopaque = .{ null, null, null, null },
    q_in_bf16: ?*anyopaque = null,
    q_inv_rms: ?*anyopaque = null,
    k_in_bf16: ?*anyopaque = null,
    v_in_bf16: ?*anyopaque = null,
    k_inv_rms: ?*anyopaque = null,
    v_inv_rms: ?*anyopaque = null,
    q_raw: ?*anyopaque = null,
    q_clipped: ?*anyopaque = null,
    k_raw: ?*anyopaque = null,
    k_conv: ?*anyopaque = null,
    k_clipped: ?*anyopaque = null,
    v_raw: ?*anyopaque = null,
    v_conv: ?*anyopaque = null,
    v_normed: ?*anyopaque = null,
    v_inv_rms_h: ?*anyopaque = null,
    k_dyn: ?*anyopaque = null,
    v_dyn: ?*anyopaque = null,
    rel_raw: ?*anyopaque = null,
    rel_clipped: ?*anyopaque = null,
    sink_ht: ?*anyopaque = null,
    attn_out: ?*anyopaque = null,
    lse: ?*anyopaque = null,
    gate_pre: ?*anyopaque = null,
    residual_f32: ?*anyopaque = null,
    mlp_in_bf16: ?*anyopaque = null,
    mlp_norm_bf16: ?*anyopaque = null,
    mlp_inv_rms: ?*anyopaque = null,
    moe: MoeSavedAct = .{},
};

/// Full Inkling-2-Mini & TML-d24-varloop-research GPU + Heterogeneous CPU/iGPU Engine.
pub const Inkling2Engine = struct {
    allocator: std.mem.Allocator,
    cfg: ModelConfig,

    hip_ctx: rocm.Hip,
    hiprtc: rocm.HipRtc,
    blas: rocm.HipBlasLt,
    attn: kernels_attn.AttnKernels,
    moe: kernels_moe.MoeLossKernels,
    helpers: HelperKernels,
    compute_stream: rocm.hip.hipStream_t,

    weights: ModelWeights,
    embed: hetero.CpuEmbedTable,
    igpu: hetero.IgpuVulkan,
    memory_pool: hetero.ElmMemoryPool,

    /// Reusable VRAM scratch arena (zero hipMalloc inside training/decode steps).
    arena: rocm.VramArena,
    /// Pinned host staging buffer for CPU AVX2 embedding gather -> async H2D.
    pinned_embed_host: ?*anyopaque = null,
    pinned_embed_cap_bytes: usize = 0,
    /// Pinned 64-byte host buffer for 8-byte GPU greedy argmax+logprob readback.
    pinned_sample_host: ?*anyopaque = null,
    /// Optional safetensors collection (kept open when loaded from disk for zero-copy CPU embed).
    safetensors_col: ?safetensors.SafetensorsCollection = null,
    /// Muon optimizer scratch buffer on GPU (lazily sized to max K x D).
    muon_scratch: ?kernels_moe.MuonScratch = null,
    /// Scalar GPU scratch buffer `[1]` float for AdamW grad-norm clipping.
    norm_sq_gpu: ?*anyopaque = null,
    /// Cached HIP Graph executables (2-slot cache so base + pinned-prefix graphs don't evict each other).
    decode_graphs: [2]DecodeGraphEntry = .{ .{}, .{} },
    decode_graph_next_slot: u8 = 0,
    /// Cached HIP Graph executables for batched B <= 4 shared-prefix GRPO decode.
    batch_decode_graphs: [2]BatchDecodeGraphEntry = .{ .{}, .{} },
    batch_decode_graph_next_slot: u8 = 0,
    /// Cached HIP Graph executables for sequential T <= 8 DSpark speculative verification.
    verify_graphs: [2]VerifyGraphEntry = .{ .{}, .{} },
    verify_graph_next_slot: u8 = 0,
    /// Persistent 256-byte GPU buffer for HIP Graph T=1, batched GRPO, & DSpark verify:
    /// offset 0 = T=1 io[4] (16B), offset 16 = T=1 out_pair[2] (8B),
    /// offset 64 = Batch io[12] (48B), offset 128 = Batch out_pairs[8] (32B),
    /// offset 160 = Verify io[4] (16B), offset 192 = Verify out_pairs[16] (64B).
    decode_graph_io_gpu: ?*anyopaque = null,
    /// Persistent GPU buffer caching shared-prefix prefill logits `[V]` FP32 for `sampleGroup()`.
    prefill_logits_gpu: ?*anyopaque = null,
    prefill_logits_cap_bytes: usize = 0,
    /// Reusable internal KV cache for `sample(..., external_kv = null)` (avoids 288 hipMalloc/hipFree per call
    /// and preserves stable KV GPU pointers so captured HIP Graphs hit 100% across `sample()` calls).
    cached_kv: ?HybridKvCache = null,
    /// Reusable lightweight suffix KV + SConv state for lockstep batched GRPO decoding (`B <= 4`).
    batch_decode_state: ?kv_cache_mod.BatchDecodeState = null,
    /// Reusable TierCache across `forwardBackwardEx` calls (eliminates per-step 75 MiB hipHostMalloc/Free).
    cached_tier_cache: ?rocm.TierCache = null,
    /// 3-tier multi-turn inference prefix KV + ShortConv cache (VRAM <-> Pinned DDR4 <-> NVMe/SSD).
    prefix_cache: prefix_cache_mod.PrefixKvCache = undefined,
    /// Optional lossless DSpark speculator (`mtp.safetensors`, auto-loaded if present in model dir).
    dspark: ?*dspark_mod.DsparkEngine = null,
    /// Scoped active speculative tap-capture / SConv-trace hooks (null outside DSpark prefill/verify).
    active_spec_hooks: ?*SpecVerifyHooks = null,

    const SpecVerifyHooks = struct {
        dspark: *dspark_mod.DsparkEngine,
        taps_gpu: *anyopaque,
        record_sconv_trace: bool = false,
        verify_picks_out: ?*[8]dspark_mod.VerifyPick = null,
    };

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        cfg: ModelConfig,
        enable_igpu: bool,
        memory_dir: ?[]const u8,
    ) !*Inkling2Engine {
        var eng = try allocator.create(Inkling2Engine);
        errdefer allocator.destroy(eng);

        var hip_ctx = try rocm.Hip.init();
        errdefer hip_ctx.deinit();
        try hip_ctx.initDevice(0);

        var hiprtc = try rocm.HipRtc.init();
        errdefer hiprtc.deinit();

        var blas = try rocm.HipBlasLt.init(allocator, &hip_ctx, 32 * 1024 * 1024);
        errdefer blas.deinit();

        const compute_stream = try hip_ctx.streamCreate(rocm.hip.hipStreamNonBlocking);
        errdefer hip_ctx.streamDestroy(compute_stream) catch {};

        var attn = try kernels_attn.AttnKernels.init(&hip_ctx, &hiprtc, allocator);
        errdefer attn.deinit();

        var moe = try kernels_moe.MoeLossKernels.init(&hip_ctx, &hiprtc, allocator);
        errdefer moe.deinit();

        var helpers = try HelperKernels.init(&hip_ctx, &hiprtc, moe.mod_moe_quant, attn.ops_mod, allocator);
        errdefer helpers.deinit();

        var weights = try ModelWeights.initSynthetic(allocator, &hip_ctx, cfg, 0x1337_C0DE);
        errdefer weights.deinit();

        var embed = try hetero.CpuEmbedTable.initSynthetic(allocator, cfg.vocab_size, cfg.hidden_size, 0xCAFE_BABE, cfg.rms_norm_eps);
        errdefer embed.deinit();

        var igpu = hetero.IgpuVulkan.init(enable_igpu);
        errdefer igpu.deinit();

        // 128 MiB deterministic scratch arena for micro/medium runs (expandable)
        const arena_bytes: usize = if (cfg.hidden_size <= 512) 128 * 1024 * 1024 else 1536 * 1024 * 1024;
        var arena = try rocm.VramArena.init(&hip_ctx, arena_bytes);
        errdefer arena.deinit();

        const norm_sq_gpu = try hip_ctx.malloc(256);
        errdefer hip_ctx.free(norm_sq_gpu) catch {};

        eng.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .hip_ctx = hip_ctx,
            .hiprtc = hiprtc,
            .blas = blas,
            .attn = attn,
            .moe = moe,
            .helpers = helpers,
            .compute_stream = compute_stream,
            .weights = weights,
            .embed = embed,
            .igpu = igpu,
            .memory_pool = undefined,
            .arena = arena,
            .norm_sq_gpu = norm_sq_gpu,
        };
        // Fix up interior pointers after struct placement
        eng.blas.hip_ctx = &eng.hip_ctx;
        eng.attn.hip_ctx = &eng.hip_ctx;
        eng.moe.hip = &eng.hip_ctx;
        eng.helpers.hip_ctx = &eng.hip_ctx;
        eng.weights.hip_ctx = &eng.hip_ctx;
        eng.arena.hip_ctx = &eng.hip_ctx;

        eng.memory_pool = try hetero.ElmMemoryPool.init(allocator, cfg.hidden_size, memory_dir, &eng.igpu);
        _ = eng.memory_pool.loadAllFromDisk() catch 0;
        eng.prefix_cache = try prefix_cache_mod.PrefixKvCache.init(allocator, &eng.hip_ctx, .{
            .max_tier1_bytes = if (cfg.hidden_size <= 512) 16 * 1024 * 1024 else 512 * 1024 * 1024,
            .max_entries = 64,
            .min_prefix_tokens = if (cfg.hidden_size <= 512) 4 else 16,
        });

        return eng;
    }

    /// Initialize engine directly from a real HuggingFace Inkling-2-Mini or TML-d24-varloop-research
    /// checkpoint directory (`config.json` + `*.safetensors`), keeping `embed.weight` in CPU RAM
    /// and streaming all text-model GPU tensors into RX 7900 XTX VRAM.
    pub fn initFromCheckpoint(
        allocator: std.mem.Allocator,
        model_dir: []const u8,
        enable_igpu: bool,
        memory_dir: ?[]const u8,
    ) !*Inkling2Engine {
        const cfg_path = try std.Io.Dir.path.join(allocator, &.{ model_dir, "config.json" });
        defer allocator.free(cfg_path);
        const cfg = try ModelConfig.fromJsonFile(allocator, cfg_path);

        var col = try safetensors.SafetensorsCollection.openDir(allocator, model_dir);
        errdefer col.deinit();

        const embed_view = col.get("model.llm.embed.weight") orelse return error.MissingEmbedWeight;
        const norm_view = col.get("model.llm.embed_norm.weight");
        var embed = try hetero.CpuEmbedTable.initBorrowed(
            allocator,
            cfg.vocab_size,
            cfg.hidden_size,
            embed_view.asSlice(u16),
            if (norm_view) |nv| nv.asSlice(u16) else null,
            cfg.rms_norm_eps,
        );
        errdefer embed.deinit();

        var eng = try allocator.create(Inkling2Engine);
        errdefer allocator.destroy(eng);

        var hip_ctx = try rocm.Hip.init();
        errdefer hip_ctx.deinit();
        try hip_ctx.initDevice(0);

        var hiprtc = try rocm.HipRtc.init();
        errdefer hiprtc.deinit();

        var blas = try rocm.HipBlasLt.init(allocator, &hip_ctx, 32 * 1024 * 1024);
        errdefer blas.deinit();

        const compute_stream = try hip_ctx.streamCreate(rocm.hip.hipStreamNonBlocking);
        errdefer hip_ctx.streamDestroy(compute_stream) catch {};

        var attn = try kernels_attn.AttnKernels.init(&hip_ctx, &hiprtc, allocator);
        errdefer attn.deinit();

        var moe = try kernels_moe.MoeLossKernels.init(&hip_ctx, &hiprtc, allocator);
        errdefer moe.deinit();

        var helpers = try HelperKernels.init(&hip_ctx, &hiprtc, moe.mod_moe_quant, attn.ops_mod, allocator);
        errdefer helpers.deinit();

        var weights = try ModelWeights.loadFromSafetensors(allocator, &hip_ctx, cfg, &col);
        errdefer weights.deinit();

        var igpu = hetero.IgpuVulkan.init(enable_igpu);
        errdefer igpu.deinit();

        var arena = try rocm.VramArena.init(&hip_ctx, 2048 * 1024 * 1024);
        errdefer arena.deinit();

        const norm_sq_gpu = try hip_ctx.malloc(256);
        errdefer hip_ctx.free(norm_sq_gpu) catch {};

        eng.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .hip_ctx = hip_ctx,
            .hiprtc = hiprtc,
            .blas = blas,
            .attn = attn,
            .moe = moe,
            .helpers = helpers,
            .compute_stream = compute_stream,
            .weights = weights,
            .embed = embed,
            .igpu = igpu,
            .memory_pool = undefined,
            .arena = arena,
            .safetensors_col = col,
            .norm_sq_gpu = norm_sq_gpu,
        };
        eng.blas.hip_ctx = &eng.hip_ctx;
        eng.attn.hip_ctx = &eng.hip_ctx;
        eng.moe.hip = &eng.hip_ctx;
        eng.helpers.hip_ctx = &eng.hip_ctx;
        eng.weights.hip_ctx = &eng.hip_ctx;
        eng.arena.hip_ctx = &eng.hip_ctx;

        eng.memory_pool = try hetero.ElmMemoryPool.init(allocator, cfg.hidden_size, memory_dir, &eng.igpu);
        _ = eng.memory_pool.loadAllFromDisk() catch 0;
        eng.prefix_cache = try prefix_cache_mod.PrefixKvCache.init(allocator, &eng.hip_ctx, .{
            .max_tier1_bytes = if (cfg.hidden_size <= 512) 16 * 1024 * 1024 else 512 * 1024 * 1024,
            .max_entries = 64,
            .min_prefix_tokens = if (cfg.hidden_size <= 512) 4 else 16,
        });

        // Auto-load lossless DSpark speculator (`mtp.safetensors`, ~0.592 GiB) if bundled in `model_dir`
        if (cfg.hidden_size == 2304 and cfg.loop_config.num_passes == 3 and eng.weights.lm_head_w != null) {
            eng.dspark = dspark_mod.DsparkEngine.tryInitFromModelDir(
                allocator,
                &eng.hip_ctx,
                &eng.hiprtc,
                &eng.blas,
                model_dir,
                eng.weights.lm_head_w.?,
                cfg.unpadded_vocab_size,
                eng.compute_stream,
            ) catch |err| blk: {
                std.log.warn("[DSpark] Failed to initialize mtp.safetensors (continuing without speculator): {s}", .{@errorName(err)});
                break :blk null;
            };
        }

        return eng;
    }

    /// Configure optional Tier-2 NVMe/SSD spill directory for multi-turn inference prefix KV cache.
    pub fn configurePrefixSpillDir(self: *Inkling2Engine, spill_dir: []const u8) !void {
        try self.prefix_cache.setSpillDir(spill_dir);
    }

    pub fn deinit(self: *Inkling2Engine) void {
        self.hip_ctx.streamSynchronize(self.compute_stream) catch {};
        self.invalidateDecodeGraph();
        if (self.dspark) |ds| ds.deinit();
        self.prefix_cache.deinit();
        if (self.decode_graph_io_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.prefill_logits_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.batch_decode_state) |*bds| bds.deinit();
        if (self.cached_tier_cache) |*tc| tc.deinit();
        if (self.cached_kv) |*kvc| kvc.deinit();
        if (self.muon_scratch) |*ms| ms.deinit(&self.hip_ctx);
        if (self.norm_sq_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.pinned_sample_host) |p| self.hip_ctx.hostFree(p) catch {};
        if (self.pinned_embed_host) |p| self.hip_ctx.hostFree(p) catch {};
        self.memory_pool.deinit();
        self.igpu.deinit();
        self.embed.deinit();
        if (self.safetensors_col) |*col| col.deinit();
        self.arena.deinit();
        self.weights.deinit();
        self.helpers.deinit();
        self.moe.deinit();
        self.attn.deinit();
        self.hip_ctx.streamDestroy(self.compute_stream) catch {};
        self.blas.deinit();
        self.hiprtc.deinit();
        self.hip_ctx.deinit();
        self.allocator.destroy(self);
    }

    fn ensureTierCache(self: *Inkling2Engine, slot_bytes: usize, num_slots: usize) !*rocm.TierCache {
        if (self.cached_tier_cache) |*tc| {
            if (tc.cfg.slot_bytes == slot_bytes and tc.cfg.num_slots >= num_slots) {
                return tc;
            }
            tc.deinit();
            self.cached_tier_cache = null;
        }
        self.cached_tier_cache = try rocm.TierCache.init(self.allocator, &self.hip_ctx, .{
            .slot_bytes = slot_bytes,
            .num_slots = num_slots,
            .tier1_slots = num_slots,
            .use_vram_staging = true,
        });
        return &self.cached_tier_cache.?;
    }

    pub fn ensurePinnedEmbedBuffer(self: *Inkling2Engine, needed_bytes: usize) ![]u16 {
        const req = @max(needed_bytes, 4096);
        if (self.pinned_embed_cap_bytes < req or self.pinned_embed_host == null) {
            if (self.pinned_embed_host) |old| self.hip_ctx.hostFree(old) catch {};
            self.pinned_embed_host = try self.hip_ctx.hostMalloc(req, rocm.hip.hipHostMallocDefault);
            self.pinned_embed_cap_bytes = req;
        }
        const ptr: [*]u16 = @ptrCast(@alignCast(self.pinned_embed_host.?));
        return ptr[0 .. req / @sizeOf(u16)];
    }

    fn ensurePinnedSamplePair(self: *Inkling2Engine) !*[2]u32 {
        if (self.pinned_sample_host == null) {
            self.pinned_sample_host = try self.hip_ctx.hostMalloc(256, rocm.hip.hipHostMallocDefault);
        }
        return @ptrCast(@alignCast(self.pinned_sample_host.?));
    }

    fn ensurePinnedSampleIo(self: *Inkling2Engine) !*[4]u32 {
        _ = try self.ensurePinnedSamplePair();
        const base: [*]u8 = @ptrCast(self.pinned_sample_host.?);
        return @ptrCast(@alignCast(base + 16));
    }

    fn ensurePinnedBatchIo(self: *Inkling2Engine) !*[12]u32 {
        _ = try self.ensurePinnedSamplePair();
        const base: [*]u8 = @ptrCast(self.pinned_sample_host.?);
        return @ptrCast(@alignCast(base + 64));
    }

    fn ensurePinnedBatchPairs(self: *Inkling2Engine) !*[8]u32 {
        _ = try self.ensurePinnedSamplePair();
        const base: [*]u8 = @ptrCast(self.pinned_sample_host.?);
        return @ptrCast(@alignCast(base + 128));
    }

    fn ensurePinnedVerifyIo(self: *Inkling2Engine) !*[4]u32 {
        _ = try self.ensurePinnedSamplePair();
        const base: [*]u8 = @ptrCast(self.pinned_sample_host.?);
        return @ptrCast(@alignCast(base + 160));
    }

    fn ensurePinnedVerifyPairs(self: *Inkling2Engine) !*[16]u32 {
        _ = try self.ensurePinnedSamplePair();
        const base: [*]u8 = @ptrCast(self.pinned_sample_host.?);
        return @ptrCast(@alignCast(base + 192));
    }

    fn ensureBatchDecodeState(
        self: *Inkling2Engine,
        batch_cap: u32,
        suffix_cap: u32,
        passes: u32,
        share_kv: bool,
    ) !*kv_cache_mod.BatchDecodeState {
        const need_alloc = if (self.batch_decode_state) |*bds|
            !(bds.batch_cap >= batch_cap and bds.suffix_cap >= suffix_cap and bds.active_passes == passes and bds.loop_share_cache == share_kv)
        else
            true;
        if (need_alloc) {
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            self.invalidateBatchDecodeGraph();
            if (self.batch_decode_state) |*old| {
                old.deinit();
                self.batch_decode_state = null;
            }
            const alloc_b: u32 = @max(batch_cap, 4);
            const alloc_suf: u32 = @max(suffix_cap, 32);
            self.batch_decode_state = try kv_cache_mod.BatchDecodeState.init(
                self.allocator,
                &self.hip_ctx,
                self.cfg,
                alloc_b,
                alloc_suf,
                passes,
                share_kv,
            );
        }
        return &self.batch_decode_state.?;
    }

    fn ensureDecodeGraphIoGpu(self: *Inkling2Engine) !*anyopaque {
        if (self.decode_graph_io_gpu == null) {
            self.decode_graph_io_gpu = try self.hip_ctx.malloc(256);
        }
        return self.decode_graph_io_gpu.?;
    }

    fn ensurePrefillLogitsGpu(self: *Inkling2Engine, needed_bytes: usize) !*anyopaque {
        const req = @max(needed_bytes, 256);
        if (self.prefill_logits_cap_bytes < req or self.prefill_logits_gpu == null) {
            if (self.prefill_logits_gpu) |old| self.hip_ctx.free(old) catch {};
            self.prefill_logits_gpu = try self.hip_ctx.malloc(req);
            self.prefill_logits_cap_bytes = req;
        }
        return self.prefill_logits_gpu.?;
    }

    fn sampleFromSavedLogitsGpu(
        self: *Inkling2Engine,
        logits_gpu: *const anyopaque,
        inv_temp_bits: u32,
        step_seed: u64,
    ) !SamplePick {
        const V: u32 = self.cfg.unpadded_vocab_size;
        if (V == 0) return .{ .token = 0, .logprob = 0.0 };
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const io_gpu = try self.ensureDecodeGraphIoGpu();
        const out_pair_gpu: *anyopaque = rocm.hip.ptrAdd(io_gpu, 16).?;
        const host_io = try self.ensurePinnedSampleIo();
        host_io[0] = 0;
        host_io[1] = inv_temp_bits;
        host_io[2] = @truncate(step_seed);
        host_io[3] = @truncate(step_seed >> 32);
        try self.hip_ctx.memcpyAsync(io_gpu, @ptrCast(host_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);

        const part_max = try self.arena.alloc(256 * @sizeOf(f32));
        const part_key = try self.arena.alloc(256 * @sizeOf(f32));
        const part_idx = try self.arena.alloc(256 * @sizeOf(u32));
        const part_pick_s = try self.arena.alloc(256 * @sizeOf(f32));
        const part_sum = try self.arena.alloc(256 * @sizeOf(f64));
        try self.helpers.logitsSampleLse(logits_gpu, io_gpu, part_max, part_key, part_idx, part_pick_s, part_sum, out_pair_gpu, V, self.compute_stream);

        const host_pair = try self.ensurePinnedSamplePair();
        try self.hip_ctx.memcpyAsync(@ptrCast(host_pair), out_pair_gpu, 2 * @sizeOf(u32), .DeviceToHost, self.compute_stream);
        try self.hip_ctx.streamSynchronize(self.compute_stream);
        return .{
            .token = host_pair[0],
            .logprob = @bitCast(host_pair[1]),
        };
    }

    fn invalidateDecodeGraph(self: *Inkling2Engine) void {
        for (&self.decode_graphs) |*entry| {
            if (entry.exec) |ge| {
                self.hip_ctx.graphExecDestroy(ge) catch {};
            }
            entry.* = .{};
        }
        self.decode_graph_next_slot = 0;
        self.invalidateBatchDecodeGraph();
        self.invalidateVerifyGraph();
    }

    fn invalidateVerifyGraph(self: *Inkling2Engine) void {
        for (&self.verify_graphs) |*entry| {
            if (entry.exec) |ge| {
                self.hip_ctx.graphExecDestroy(ge) catch {};
            }
            entry.* = .{};
        }
        self.verify_graph_next_slot = 0;
    }

    fn findVerifyGraph(self: *const Inkling2Engine, key: VerifyGraphKey) ?VerifyGraphEntry {
        for (self.verify_graphs) |entry| {
            if (entry.exec != null and entry.key != null and std.meta.eql(entry.key.?, key)) {
                return entry;
            }
        }
        return null;
    }

    fn storeVerifyGraph(self: *Inkling2Engine, key: VerifyGraphKey, exec: rocm.hip.hipGraphExec_t, embed_gpu: *anyopaque) void {
        for (&self.verify_graphs) |*entry| {
            if (entry.exec == null) {
                entry.* = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
                return;
            }
        }
        const slot = self.verify_graph_next_slot & 1;
        if (self.verify_graphs[slot].exec) |old| {
            self.hip_ctx.graphExecDestroy(old) catch {};
        }
        self.verify_graphs[slot] = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
        self.verify_graph_next_slot ^= 1;
    }

    fn invalidateBatchDecodeGraph(self: *Inkling2Engine) void {
        for (&self.batch_decode_graphs) |*entry| {
            if (entry.exec) |ge| {
                self.hip_ctx.graphExecDestroy(ge) catch {};
            }
            entry.* = .{};
        }
        self.batch_decode_graph_next_slot = 0;
    }

    fn findBatchDecodeGraph(self: *const Inkling2Engine, key: BatchDecodeGraphKey) ?BatchDecodeGraphEntry {
        for (self.batch_decode_graphs) |entry| {
            if (entry.exec != null and entry.key != null and std.meta.eql(entry.key.?, key)) {
                return entry;
            }
        }
        return null;
    }

    fn storeBatchDecodeGraph(self: *Inkling2Engine, key: BatchDecodeGraphKey, exec: rocm.hip.hipGraphExec_t, embed_gpu: *anyopaque) void {
        for (&self.batch_decode_graphs) |*entry| {
            if (entry.exec == null) {
                entry.* = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
                return;
            }
        }
        const slot = self.batch_decode_graph_next_slot & 1;
        if (self.batch_decode_graphs[slot].exec) |old| {
            self.hip_ctx.graphExecDestroy(old) catch {};
        }
        self.batch_decode_graphs[slot] = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
        self.batch_decode_graph_next_slot ^= 1;
    }

    fn findDecodeGraph(self: *const Inkling2Engine, key: DecodeGraphKey) ?DecodeGraphEntry {
        for (self.decode_graphs) |entry| {
            if (entry.exec != null and entry.key != null and std.meta.eql(entry.key.?, key)) {
                return entry;
            }
        }
        return null;
    }

    fn storeDecodeGraph(self: *Inkling2Engine, key: DecodeGraphKey, exec: rocm.hip.hipGraphExec_t, embed_gpu: *anyopaque) void {
        for (&self.decode_graphs) |*entry| {
            if (entry.exec == null) {
                entry.* = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
                return;
            }
        }
        const slot = self.decode_graph_next_slot & 1;
        if (self.decode_graphs[slot].exec) |old| {
            self.hip_ctx.graphExecDestroy(old) catch {};
        }
        self.decode_graphs[slot] = .{ .exec = exec, .key = key, .embed_gpu = embed_gpu };
        self.decode_graph_next_slot ^= 1;
    }

    fn computeKvCacheHash(kv_cache: *const HybridKvCache) u64 {
        var h: u64 = 14695981039346656037;
        const mix = struct {
            inline fn step(acc: *u64, v: u64) void {
                acc.* ^= v;
                acc.* *%= 1099511628211;
            }
        }.step;
        mix(&h, kv_cache.kv_slots.len);
        mix(&h, kv_cache.conv_slots.len);
        for (kv_cache.kv_slots) |s| {
            mix(&h, @intFromPtr(s.k_gpu));
            mix(&h, @intFromPtr(s.v_gpu));
            mix(&h, s.capacity);
        }
        for (kv_cache.conv_slots) |c| {
            mix(&h, @intFromPtr(c.k_state));
            mix(&h, @intFromPtr(c.v_state));
            mix(&h, @intFromPtr(c.attn_state));
            mix(&h, @intFromPtr(c.mlp_state));
        }
        return h;
    }

    pub fn createSoftPrompt(
        self: *Inkling2Engine,
        id: []const u8,
        sp_cfg: SoftPromptConfig,
        init_tokens: ?[]const u32,
        seed: u64,
    ) !SoftPromptState {
        var sp = try SoftPromptState.init(self.allocator, &self.hip_ctx, id, sp_cfg, self.cfg.hidden_size);
        errdefer sp.deinit();
        switch (sp_cfg.init_strategy) {
            .input_embed => {
                if (init_tokens) |toks| {
                    try sp.initFromTokens(&self.embed, toks, true, self.compute_stream);
                } else {
                    try sp.initFromVocab(&self.embed, seed, true, self.compute_stream);
                }
            },
            .vocab_sample => try sp.initFromVocab(&self.embed, seed, true, self.compute_stream),
            .normal => {
                var prng = std.Random.DefaultPrng.init(seed);
                const rng = prng.random();
                for (sp.host_params_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.02;
                try sp.uploadFromHost(sp.host_params_f32, self.compute_stream);
            },
            .zero => {},
        }
        try self.hip_ctx.streamSynchronize(self.compute_stream);
        return sp;
    }

    /// Execute one physical decoder layer forward (supporting both training/prefill `T >= 1`
    /// and single-token cached decode `T == 1` with `HybridKvCache` + `readonly_cache`).
    fn runLayerForward(
        self: *Inkling2Engine,
        layer_idx: u32,
        pass_idx: u32,
        T: u32,
        pos_offset: u32,
        pinned_prefix_len: u32,
        hidden_in_f32: ?*const anyopaque, // [T, D] FP32
        block_states_f32: ?*const anyopaque, // [T, n_blocks, D] FP32
        n_blocks: u32,
        messages_f32: ?*const anyopaque, // [T, 4, D] FP32 (loop passes >= 1 only)
        precomputed_attn_res: ?*const anyopaque, // optional [1, nq, D] FP32 from dual BlockAttnRes
        hidden_out_f32: ?*anyopaque, // [T, D] FP32
        kv_cache: ?*HybridKvCache,
        readonly_cache: bool,
        graph_pos_gpu: ?*const anyopaque,
        save_act: ?*LayerSavedAct,
    ) !void {
        const lw = &self.weights.layers[layer_idx];
        const D: u32 = self.cfg.hidden_size;
        const H_q: u32 = self.cfg.numHeads(layer_idx);
        const H_kv: u32 = self.cfg.numKvHeads(layer_idx);
        const D_h: u32 = self.cfg.headDim(layer_idx);
        const d_rel: u32 = self.cfg.d_rel;
        const rel_ext: u32 = self.cfg.relExtentForLayer(layer_idx);
        const K_conv: u32 = self.cfg.sconv_kernel_size;
        const R: u32 = self.cfg.loop_config.gate_rank;
        const eps: f32 = self.cfg.rms_norm_eps;
        const is_boundary = self.cfg.isBlockBoundary(layer_idx);

        const td_f32: usize = @as(usize, T) * D * @sizeOf(f32);
        const td_bf16: usize = @as(usize, T) * D * @sizeOf(u16);
        const separate_kv = (!lw.is_local or messages_f32 != null);

        // Pre-allocate persistent activation buffers BEFORE `mark` so all layer temporaries
        // are still reclaimed immediately on return while saved activations persist for backward!
        if (save_act) |sa| {
            sa.* = .{};
            if (messages_f32 != null) {
                if (lw.attn_query_f32 != null) {
                    if (lw.is_local) {
                        sa.q_pre_mg = try self.arena.alloc(td_f32);
                        sa.k_pre_mg = sa.q_pre_mg;
                        sa.v_pre_mg = sa.q_pre_mg;
                    } else {
                        sa.q_pre_mg = try self.arena.alloc(td_f32);
                        sa.k_pre_mg = try self.arena.alloc(td_f32);
                        sa.v_pre_mg = try self.arena.alloc(td_f32);
                    }
                }
                sa.mlp_pre_mg = try self.arena.alloc(td_f32);
                for (0..4) |ci| {
                    sa.glat_bufs[ci] = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                }
            }
            sa.q_in_bf16 = try self.arena.alloc(td_bf16);
            sa.q_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
            if (separate_kv) {
                sa.k_in_bf16 = try self.arena.alloc(td_bf16);
                sa.v_in_bf16 = try self.arena.alloc(td_bf16);
                sa.k_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
                sa.v_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
            }
            sa.q_raw = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            sa.q_clipped = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            if (!lw.is_local) {
                sa.k_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
                sa.v_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
                sa.k_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
                sa.v_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
            }
            sa.k_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            sa.k_clipped = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            sa.v_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            sa.v_normed = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            sa.v_inv_rms_h = try self.arena.alloc(@as(usize, T) * H_kv * @sizeOf(f32));
            sa.rel_raw = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
            sa.rel_clipped = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
            sa.sink_ht = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
            sa.attn_out = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            sa.lse = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
            sa.gate_pre = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            sa.residual_f32 = try self.arena.alloc(td_f32);
            sa.mlp_in_bf16 = try self.arena.alloc(td_bf16);
            sa.mlp_norm_bf16 = try self.arena.alloc(td_bf16);
            sa.mlp_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));

            const I_moe: usize = self.cfg.intermediate_size;
            const E_moe: usize = self.cfg.n_routed_experts;
            const K_top: usize = self.cfg.num_experts_per_tok;
            if (T >= 16 and T <= 512 and D <= 4096 and I_moe <= 2048 and E_moe <= 512 and K_top <= 16 and (D % 16 == 0) and (I_moe % 16 == 0)) {
                const max_m: usize = @as(usize, T) * K_top;
                sa.moe = .{
                    .valid = true,
                    .router_logits = try self.arena.alloc(@as(usize, T) * E_moe * @sizeOf(f32)),
                    .topk_idx = try self.arena.alloc(max_m * @sizeOf(i32)),
                    .topk_w = try self.arena.alloc(max_m * @sizeOf(f32)),
                    .offsets = try self.arena.alloc((E_moe + 1) * @sizeOf(i32)),
                    .sorted_toks = try self.arena.alloc(max_m * @sizeOf(i32)),
                    .sorted_kpos = try self.arena.alloc(max_m * @sizeOf(i32)),
                    .sorted_w = try self.arena.alloc(max_m * @sizeOf(f32)),
                    .act_bf16 = try self.arena.alloc(max_m * I_moe * @sizeOf(u16)),
                    .gate_up_bf16 = try self.arena.alloc(max_m * 2 * I_moe * @sizeOf(u16)),
                };
            }
            sa.valid = true;
        }

        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        // 1-3. Attention Input BlockAttnRes + optional Cross-Pass MessageGate + Cast & RMSNorm -> BF16
        const q_norm_bf16 = try self.arena.alloc(td_bf16);
        const q_nw = if (lw.is_local) lw.attn_norm_w else lw.q_input_norm_w;
        var k_norm_bf16: *anyopaque = q_norm_bf16;
        var v_norm_bf16: *anyopaque = q_norm_bf16;
        var mlp_msg_f32: ?*const anyopaque = null;
        var mlp_msg_stride_d: u32 = D;
        const use_tb_bar = (save_act == null) and (T >= 1 and T <= 8 and D <= 4096 and n_blocks + 1 <= 16);
        const use_fast_mg_b = (save_act == null and T <= 8 and D <= 4096 and R <= 128);

        if (use_tb_bar and lw.attn_query_f32 != null and messages_f32 == null) {
            // Fused T<=8 BlockAttnRes + fp32ToBf16 + RMSNorm in 1 launch (zero FP32 intermediate!)
            const aq = lw.attn_query_f32.?;
            if (lw.is_local) {
                try self.helpers.blockAttnResB(
                    T, block_states_f32, hidden_in_f32, aq, null,
                    q_nw, null, null,
                    q_norm_bf16, null, null,
                    n_blocks, 1, D, eps, self.compute_stream,
                );
            } else {
                k_norm_bf16 = try self.arena.alloc(td_bf16);
                v_norm_bf16 = try self.arena.alloc(td_bf16);
                try self.helpers.blockAttnResB(
                    T, block_states_f32, hidden_in_f32, aq, null,
                    q_nw, lw.k_input_norm_w, lw.v_input_norm_w,
                    q_norm_bf16, k_norm_bf16, v_norm_bf16,
                    n_blocks, 3, D, eps, self.compute_stream,
                );
            }
        } else {
            // 1. Attention Input BlockAttnRes
            var q_in_f32: ?*const anyopaque = hidden_in_f32;
            var k_in_f32: ?*const anyopaque = hidden_in_f32;
            var v_in_f32: ?*const anyopaque = hidden_in_f32;
            var h_mg_stride_d: u32 = D;
            if (lw.attn_query_f32) |aq| {
                const nq: u32 = if (lw.is_local) 1 else 3;
                const res_out: ?*const anyopaque = if (precomputed_attn_res) |pre| pre else blk: {
                    const buf = if (save_act != null and messages_f32 != null and lw.is_local)
                        save_act.?.q_pre_mg.?
                    else
                        try self.arena.alloc(@as(usize, T) * nq * D * @sizeOf(f32));
                    if (use_tb_bar) {
                        try self.helpers.blockAttnResB(
                            T, block_states_f32, hidden_in_f32, aq, buf,
                            null, null, null, null, null, null,
                            n_blocks, nq, D, eps, self.compute_stream,
                        );
                    } else {
                        try self.moe.blockAttnResFwd(block_states_f32, hidden_in_f32, aq, buf, T, n_blocks, nq, D, eps, self.compute_stream);
                    }
                    break :blk buf;
                };
                if (lw.is_local) {
                    q_in_f32 = res_out;
                    k_in_f32 = res_out;
                    v_in_f32 = res_out;
                } else if (T == 1 or (use_fast_mg_b and messages_f32 != null)) {
                    // Zero-copy strided slice views of [T, 3, D] FP32 buffer (eliminates 3 extractQSlice launches!)
                    q_in_f32 = res_out;
                    k_in_f32 = rocm.hip.constPtrAdd(res_out, @as(usize, D) * @sizeOf(f32));
                    v_in_f32 = rocm.hip.constPtrAdd(res_out, @as(usize, 2) * D * @sizeOf(f32));
                    h_mg_stride_d = 3 * D;
                } else {
                    const qb = if (save_act != null and messages_f32 != null) save_act.?.q_pre_mg.? else try self.arena.alloc(td_f32);
                    const kb = if (save_act != null and messages_f32 != null) save_act.?.k_pre_mg.? else try self.arena.alloc(td_f32);
                    const vb = if (save_act != null and messages_f32 != null) save_act.?.v_pre_mg.? else try self.arena.alloc(td_f32);
                    try self.helpers.extractQSlice(res_out, qb, T, 3, 0, D, self.compute_stream);
                    try self.helpers.extractQSlice(res_out, kb, T, 3, 1, D, self.compute_stream);
                    try self.helpers.extractQSlice(res_out, vb, T, 3, 2, D, self.compute_stream);
                    q_in_f32 = qb;
                    k_in_f32 = kb;
                    v_in_f32 = vb;
                }
            }

            // 2. Optional Cross-Pass MessageGate for Q, K, V (passes >= 1 on loop layers)
            if (messages_f32) |msgs| {
                var mq: ?*const anyopaque = null;
                var mk: ?*const anyopaque = null;
                var mv: ?*const anyopaque = null;
                var mm: ?*const anyopaque = null;
                if (T == 1 or use_fast_mg_b) {
                    // Zero-copy strided slice views of [T, 4, D] FP32 buffer (eliminates 4 extractQSlice launches!)
                    mq = msgs;
                    mk = rocm.hip.constPtrAdd(msgs, @as(usize, D) * @sizeOf(f32));
                    mv = rocm.hip.constPtrAdd(msgs, @as(usize, 2) * D * @sizeOf(f32));
                    mm = rocm.hip.constPtrAdd(msgs, @as(usize, 3) * D * @sizeOf(f32));
                    mlp_msg_stride_d = 4 * D;
                } else {
                    const mq_b = try self.arena.alloc(td_f32);
                    const mk_b = try self.arena.alloc(td_f32);
                    const mv_b = try self.arena.alloc(td_f32);
                    const mm_b = try self.arena.alloc(td_f32);
                    try self.helpers.extractQSlice(msgs, mq_b, T, 4, 0, D, self.compute_stream);
                    try self.helpers.extractQSlice(msgs, mk_b, T, 4, 1, D, self.compute_stream);
                    try self.helpers.extractQSlice(msgs, mv_b, T, 4, 2, D, self.compute_stream);
                    try self.helpers.extractQSlice(msgs, mm_b, T, 4, 3, D, self.compute_stream);
                    mq = mq_b;
                    mk = mk_b;
                    mv = mv_b;
                    mm = mm_b;
                }
                mlp_msg_f32 = mm;

                const q_mg = try self.arena.alloc(td_f32);
                const k_mg = try self.arena.alloc(td_f32);
                const v_mg = try self.arena.alloc(td_f32);
                if (use_fast_mg_b) {
                    // Batched weight-sharing + zero-copy strided 3-gate T<=8 MessageGate
                    const gl0 = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                    const gl1 = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                    const gl2 = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                    try self.helpers.msgGateDownB(
                        T,
                        3,
                        q_in_f32, mq, lw.controllers[0].down_w, gl0,
                        k_in_f32, mk, lw.controllers[1].down_w, gl1,
                        v_in_f32, mv, lw.controllers[2].down_w, gl2,
                        h_mg_stride_d, mlp_msg_stride_d,
                        D, R, eps, self.compute_stream,
                    );
                    try self.helpers.msgGateMixB(
                        T,
                        3,
                        q_in_f32, mq, gl0, lw.controllers[0].forget_w, lw.controllers[0].gain_w, q_mg,
                        k_in_f32, mk, gl1, lw.controllers[1].forget_w, lw.controllers[1].gain_w, k_mg,
                        v_in_f32, mv, gl2, lw.controllers[2].forget_w, lw.controllers[2].gain_w, v_mg,
                        h_mg_stride_d, mlp_msg_stride_d,
                        D, R, self.compute_stream,
                    );
                } else if (save_act) |sa| {
                    try self.moe.messageGateFwd(q_in_f32, mq, lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, sa.glat_bufs[0], q_mg, T, D, R, eps, self.compute_stream);
                    try self.moe.messageGateFwd(k_in_f32, mk, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, sa.glat_bufs[1], k_mg, T, D, R, eps, self.compute_stream);
                    try self.moe.messageGateFwd(v_in_f32, mv, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, sa.glat_bufs[2], v_mg, T, D, R, eps, self.compute_stream);
                } else {
                    const g_lat = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                    try self.moe.messageGateFwd(q_in_f32, mq, lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, g_lat, q_mg, T, D, R, eps, self.compute_stream);
                    try self.moe.messageGateFwd(k_in_f32, mk, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, g_lat, k_mg, T, D, R, eps, self.compute_stream);
                    try self.moe.messageGateFwd(v_in_f32, mv, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, g_lat, v_mg, T, D, R, eps, self.compute_stream);
                }
                q_in_f32 = q_mg;
                k_in_f32 = k_mg;
                v_in_f32 = v_mg;
            }

            // 3. Cast & RMSNorm Q/K/V inputs -> BF16
            if (save_act == null and T <= 8) {
                if (separate_kv) {
                    k_norm_bf16 = try self.arena.alloc(td_bf16);
                    v_norm_bf16 = try self.arena.alloc(td_bf16);
                    const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
                    const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
                    try self.helpers.rmsnormF32ToBf16B(T, 3, q_in_f32, q_nw, q_norm_bf16, k_in_f32, k_nw, k_norm_bf16, v_in_f32, v_nw, v_norm_bf16, D, eps, self.compute_stream);
                } else {
                    try self.helpers.rmsnormF32ToBf16B(T, 1, q_in_f32, q_nw, q_norm_bf16, null, null, null, null, null, null, D, eps, self.compute_stream);
                }
            } else {
                const q_in_bf16 = if (save_act) |sa| sa.q_in_bf16.? else try self.arena.alloc(td_bf16);
                const q_inv_rms_out: ?*anyopaque = if (save_act) |sa| sa.q_inv_rms else null;
                try self.moe.fp32ToBf16(q_in_f32, q_in_bf16, @as(usize, T) * D, self.compute_stream);
                try self.attn.rmsNormFwd(q_in_bf16, q_nw, null, q_norm_bf16, q_inv_rms_out, T, D, eps, self.compute_stream);
                if (separate_kv) {
                    const kb_raw = if (save_act) |sa| sa.k_in_bf16.? else try self.arena.alloc(td_bf16);
                    const vb_raw = if (save_act) |sa| sa.v_in_bf16.? else try self.arena.alloc(td_bf16);
                    const k_inv_rms_out: ?*anyopaque = if (save_act) |sa| sa.k_inv_rms else null;
                    const v_inv_rms_out: ?*anyopaque = if (save_act) |sa| sa.v_inv_rms else null;
                    k_norm_bf16 = try self.arena.alloc(td_bf16);
                    v_norm_bf16 = try self.arena.alloc(td_bf16);
                    try self.moe.fp32ToBf16(k_in_f32, kb_raw, @as(usize, T) * D, self.compute_stream);
                    try self.moe.fp32ToBf16(v_in_f32, vb_raw, @as(usize, T) * D, self.compute_stream);
                    const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
                    const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
                    try self.attn.rmsNormFwd(kb_raw, k_nw, null, k_norm_bf16, k_inv_rms_out, T, D, eps, self.compute_stream);
                    try self.attn.rmsNormFwd(vb_raw, v_nw, null, v_norm_bf16, v_inv_rms_out, T, D, eps, self.compute_stream);
                }
            }
        }

        // 4. Q/K/V/Rel/Sink/Gate linear projections
        //    Fast path for T == 1: single-launch Wave32 BF16 fused GEMV (bypasses slow M=1 hipBLASLt)
        //    Fast path for 2 <= T <= 8: single-launch Wave32 BF16 batched GEMV (bypasses 8x slow M<=8 hipBLASLt!)
        const use_t1_gemv = (save_act == null) and (T == 1 and D <= 4096 and H_q * D_h <= 4096);
        const use_tb_gemv = (save_act == null) and (T >= 2 and T <= 8 and D <= 4096 and H_q * D_h <= 3072 and (@as(usize, T) * H_q * D_h * @sizeOf(u16) <= 56 * 1024));
        const q_raw = if (save_act) |sa| sa.q_raw.? else try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const q_clipped = if (save_act) |sa| sa.q_clipped.? else try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const k_raw = if (save_act != null and !lw.is_local) save_act.?.k_raw.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const k_conv = if (save_act) |sa| sa.k_conv.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const k_clipped = if (save_act) |sa| sa.k_clipped.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const v_raw = if (save_act != null and !lw.is_local) save_act.?.v_raw.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const v_conv = if (save_act) |sa| sa.v_conv.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const v_normed = if (save_act) |sa| sa.v_normed.? else try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const rel_raw = if (save_act) |sa| sa.rel_raw.? else try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
        const rel_clipped = if (save_act) |sa| sa.rel_clipped.? else try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
        const gate_pre = if (save_act) |sa| sa.gate_pre.? else try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const sink_ht = if (save_act) |sa| sa.sink_ht.? else try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
        const k_dyn: ?*anyopaque = if (!lw.is_local) (if (save_act) |sa| sa.k_dyn.? else try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16))) else null;
        const v_dyn: ?*anyopaque = if (!lw.is_local) (if (save_act) |sa| sa.v_dyn.? else try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16))) else null;

        var sink_for_attn: ?*const anyopaque = sink_ht;
        var sink_is_th: bool = false;
        if (use_t1_gemv) {
            const m_dyn: u32 = if (!lw.is_local) H_kv * K_conv else 0;
            try self.helpers.gemvAttnInT1(
                q_norm_bf16,
                k_norm_bf16,
                v_norm_bf16,
                lw.wq,
                lw.gate_attn,
                lw.wr,
                lw.sink_proj,
                lw.wk,
                lw.wv,
                lw.k_sconv_dyn_proj,
                lw.v_sconv_dyn_proj,
                q_raw,
                gate_pre,
                rel_raw,
                sink_ht,
                k_raw,
                v_raw,
                k_dyn,
                v_dyn,
                D,
                H_q * D_h,
                H_q * D_h,
                H_q * d_rel,
                H_q,
                H_kv * D_h,
                H_kv * D_h,
                m_dyn,
                m_dyn,
                self.compute_stream,
            );
        } else if (use_tb_gemv) {
            const m_dyn: u32 = if (!lw.is_local) H_kv * K_conv else 0;
            const sink_th = try self.arena.alloc(@as(usize, T) * H_q * @sizeOf(f32));
            try self.helpers.gemvAttnInB(
                T,
                q_norm_bf16,
                k_norm_bf16,
                v_norm_bf16,
                lw.wq,
                lw.gate_attn,
                lw.wr,
                lw.sink_proj,
                lw.wk,
                lw.wv,
                lw.k_sconv_dyn_proj,
                lw.v_sconv_dyn_proj,
                q_raw,
                gate_pre,
                rel_raw,
                sink_th,
                k_raw,
                v_raw,
                k_dyn,
                v_dyn,
                D,
                H_q * D_h,
                H_q * D_h,
                H_q * d_rel,
                H_q,
                H_kv * D_h,
                H_kv * D_h,
                m_dyn,
                m_dyn,
                self.compute_stream,
            );
            if (kv_cache != null and pos_offset > 0) {
                // Pass [T, H_q] sink directly to flashAttnPrefillKvCache (eliminates 48 transposeTHtoHT launches!)
                sink_for_attn = sink_th;
                sink_is_th = true;
            } else {
                try self.helpers.transposeTHtoHT(sink_th, sink_ht, T, H_q, self.compute_stream);
            }
        } else {
            const sink_th = try self.arena.alloc(@as(usize, T) * H_q * @sizeOf(f32));
            try self.blas.gemmBf16(T, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.wq, true, 0.0, q_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_kv * D_h, D, 1.0, k_norm_bf16, false, lw.wk, true, 0.0, k_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_kv * D_h, D, 1.0, v_norm_bf16, false, lw.wv, true, 0.0, v_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_q * d_rel, D, 1.0, q_norm_bf16, false, lw.wr, true, 0.0, rel_raw, self.compute_stream);
            try self.blas.gemmBf16ToF32(T, H_q, D, 1.0, q_norm_bf16, false, lw.sink_proj, true, 0.0, sink_th, self.compute_stream);
            try self.helpers.transposeTHtoHT(sink_th, sink_ht, T, H_q, self.compute_stream);
        }

        // L2Clip + LogScale (Q, Rel) + K/V ShortConv (in-place state) + K L2Clip + V RMSNorm (+ direct KV write)
        const conv_slot = if (kv_cache) |kvc| kvc.convSlot(layer_idx, pass_idx) else null;
        const use_t1_prep = use_t1_gemv and K_conv <= 8 and D_h <= 128 and d_rel <= 128;
        const use_tb_prep = use_tb_gemv and K_conv <= 8 and D_h <= 128 and d_rel <= 128;
        const direct_kv_write = (use_t1_prep or use_tb_prep) and (kv_cache != null) and (pos_offset > 0) and !readonly_cache and (lw.is_local or !kv_cache.?.host_offload_global);

        if (use_t1_prep) {
            var k_dst: ?*anyopaque = k_clipped;
            var v_dst: ?*anyopaque = v_normed;
            var prep_pos_ptr: ?*const anyopaque = null;
            var prep_kv_cap: u32 = 0;
            var prep_pin_len: u32 = 0;
            if (direct_kv_write) {
                if (graph_pos_gpu) |gp| {
                    const slot = kv_cache.?.kvSlot(layer_idx, pass_idx);
                    k_dst = slot.k_gpu;
                    v_dst = slot.v_gpu;
                    prep_pos_ptr = gp;
                    prep_kv_cap = slot.capacity;
                    prep_pin_len = kv_cache.?.pinned_prefix_len;
                } else {
                    const ptrs = try kv_cache.?.tokenSlotPtrs(layer_idx, pass_idx, pos_offset);
                    k_dst = ptrs.k;
                    v_dst = ptrs.v;
                }
            }
            const k_st_io = if (conv_slot) |cs| cs.k_state else null;
            const v_st_io = if (conv_slot) |cs| cs.v_state else null;
            try self.helpers.attnPrepKvT1(
                q_raw,
                lw.q_l2_scale,
                q_clipped,
                rel_raw,
                lw.rel_l2_scale,
                rel_clipped,
                k_raw,
                lw.k_sconv_w,
                k_dyn,
                k_st_io,
                k_dst,
                v_raw,
                lw.v_sconv_w,
                v_dyn,
                v_st_io,
                v_dst,
                H_q,
                H_kv,
                D_h,
                d_rel,
                K_conv,
                lw.is_local,
                conv_slot != null and !readonly_cache,
                pos_offset,
                self.cfg.qk_l2_clip_threshold,
                self.cfg.rel_l2_clip_threshold,
                self.cfg.log_scaling_alpha,
                @floatFromInt(self.cfg.log_scaling_n_floor),
                eps,
                prep_pos_ptr,
                prep_kv_cap,
                prep_pin_len,
                self.compute_stream,
            );
        } else if (use_tb_prep) {
            var k_dst: ?*anyopaque = k_clipped;
            var v_dst: ?*anyopaque = v_normed;
            var prep_kv_cap: u32 = 0;
            var prep_pin_len: u32 = 0;
            if (direct_kv_write) {
                const slot = kv_cache.?.kvSlot(layer_idx, pass_idx);
                k_dst = slot.k_gpu;
                v_dst = slot.v_gpu;
                prep_kv_cap = slot.capacity;
                prep_pin_len = kv_cache.?.pinned_prefix_len;
            }
            const k_st_io = if (conv_slot) |cs| cs.k_state else null;
            const v_st_io = if (conv_slot) |cs| cs.v_state else null;
            var k_trace: ?*anyopaque = null;
            var v_trace: ?*anyopaque = null;
            if (self.active_spec_hooks) |sh| {
                if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                    const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                    k_trace = tr.k_inputs;
                    v_trace = tr.v_inputs;
                }
            }
            try self.helpers.attnPrepKvSeqT(
                q_raw,
                lw.q_l2_scale,
                q_clipped,
                rel_raw,
                lw.rel_l2_scale,
                rel_clipped,
                k_raw,
                lw.k_sconv_w,
                k_dyn,
                k_st_io,
                k_trace,
                k_dst,
                v_raw,
                lw.v_sconv_w,
                v_dyn,
                v_st_io,
                v_trace,
                v_dst,
                T,
                H_q,
                H_kv,
                D_h,
                d_rel,
                K_conv,
                lw.is_local,
                conv_slot != null and !readonly_cache,
                direct_kv_write,
                pos_offset,
                self.cfg.qk_l2_clip_threshold,
                self.cfg.rel_l2_clip_threshold,
                self.cfg.log_scaling_alpha,
                @floatFromInt(self.cfg.log_scaling_n_floor),
                eps,
                graph_pos_gpu,
                prep_kv_cap,
                prep_pin_len,
                self.compute_stream,
            );
        } else {
            try self.attn.l2ClipFwd(q_raw, lw.q_l2_scale, null, null, q_clipped, .{
                .T = T,
                .H = H_q,
                .D = D_h,
                .threshold = self.cfg.qk_l2_clip_threshold,
                .use_log_scale = !lw.is_local,
                .log_alpha = self.cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(self.cfg.log_scaling_n_floor),
                .pos_offset = pos_offset,
            }, self.compute_stream);
            try self.attn.l2ClipFwd(rel_raw, lw.rel_l2_scale, null, null, rel_clipped, .{
                .T = T,
                .H = H_q,
                .D = d_rel,
                .threshold = self.cfg.rel_l2_clip_threshold,
                .use_log_scale = !lw.is_local,
                .log_alpha = self.cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(self.cfg.log_scaling_n_floor),
                .pos_offset = pos_offset,
            }, self.compute_stream);

            const k_state_in = if (conv_slot) |cs| cs.k_state else null;
            const v_state_in = if (conv_slot) |cs| cs.v_state else null;
            const k_state_out = if (conv_slot != null and !readonly_cache) try self.arena.alloc(conv_slot.?.kv_state_bytes) else null;
            const v_state_out = if (conv_slot != null and !readonly_cache) try self.arena.alloc(conv_slot.?.kv_state_bytes) else null;

            if (self.active_spec_hooks) |sh| {
                if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                    const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                    const kv_bytes = @as(usize, T) * H_kv * D_h * @sizeOf(u16);
                    try self.hip_ctx.memcpyAsync(tr.k_inputs, k_raw, kv_bytes, .DeviceToDevice, self.compute_stream);
                    try self.hip_ctx.memcpyAsync(tr.v_inputs, v_raw, kv_bytes, .DeviceToDevice, self.compute_stream);
                }
            }

            if (lw.is_local) {
                try self.attn.sconvStaticFwd(k_raw, lw.k_sconv_w, null, k_state_in, k_conv, k_state_out, T, H_kv * D_h, K_conv, self.compute_stream);
                try self.attn.sconvStaticFwd(v_raw, lw.v_sconv_w, null, v_state_in, v_conv, v_state_out, T, H_kv * D_h, K_conv, self.compute_stream);
            } else {
                if (!use_t1_gemv and !use_tb_gemv) {
                    try self.blas.gemmBf16(T, H_kv * K_conv, D, 1.0, k_norm_bf16, false, lw.k_sconv_dyn_proj, true, 0.0, k_dyn, self.compute_stream);
                    try self.blas.gemmBf16(T, H_kv * K_conv, D, 1.0, v_norm_bf16, false, lw.v_sconv_dyn_proj, true, 0.0, v_dyn, self.compute_stream);
                }
                try self.attn.sconvDynamicFwd(k_raw, lw.k_sconv_w, null, k_dyn, null, k_state_in, k_conv, k_state_out, T, H_kv, D_h, K_conv, self.compute_stream);
                try self.attn.sconvDynamicFwd(v_raw, lw.v_sconv_w, null, v_dyn, null, v_state_in, v_conv, v_state_out, T, H_kv, D_h, K_conv, self.compute_stream);
            }
            if (conv_slot != null and !readonly_cache) {
                try self.hip_ctx.memcpyAsync(conv_slot.?.k_state, k_state_out, conv_slot.?.kv_state_bytes, .DeviceToDevice, self.compute_stream);
                try self.hip_ctx.memcpyAsync(conv_slot.?.v_state, v_state_out, conv_slot.?.kv_state_bytes, .DeviceToDevice, self.compute_stream);
            }

            try self.attn.l2ClipFwd(k_conv, null, null, null, k_clipped, .{
                .T = T,
                .H = H_kv,
                .D = D_h,
                .threshold = self.cfg.qk_l2_clip_threshold,
                .use_log_scale = false,
            }, self.compute_stream);
            const v_inv_rms_out: ?*anyopaque = if (save_act) |sa| sa.v_inv_rms_h else null;
            try self.attn.vRmsNormFwd(v_conv, v_normed, v_inv_rms_out, T * H_kv, D_h, eps, self.compute_stream);
        }

        // 5. Attention (FlashAttention-2 prefill/training OR FlashAttention single-token decode)
        const attn_out = if (save_act) |sa| sa.attn_out.? else try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const swa_win: u32 = if (lw.is_local) self.cfg.sliding_window_size else 0;
        const pin_len: u32 = if (lw.is_local) pinned_prefix_len else 0;

        if (kv_cache) |kvc| {
            if (T == 1 and pos_offset > 0) {
                const slot = kvc.kvSlot(layer_idx, pass_idx);
                if (!readonly_cache) {
                    const use_staged_global = !lw.is_local and kvc.host_offload_global;
                    const staged = if (use_staged_global)
                        try kvc.acquireGlobalSlot(layer_idx, pass_idx, pos_offset, self.compute_stream)
                    else
                        HybridKvCache.StagedGlobalSlot{ .k_gpu = slot.k_gpu.?, .v_gpu = slot.v_gpu.?, .buf_idx = 0, .is_staged = false };
                    if (use_staged_global) {
                        try kvc.writeGlobalStagedRange(staged, layer_idx, pass_idx, pos_offset, 1, k_clipped, v_normed, false, self.compute_stream);
                    } else if (!direct_kv_write) {
                        try kvc.writeKvRange(layer_idx, pass_idx, pos_offset, 1, k_clipped, v_normed, false, self.compute_stream);
                    }
                    if (graph_pos_gpu) |gp| {
                        try self.helpers.flashAttnDecodeGraphT1(
                            q_clipped,
                            staged.k_gpu,
                            staged.v_gpu,
                            rel_clipped,
                            lw.rel_proj,
                            sink_ht,
                            attn_out,
                            gp,
                            slot.capacity,
                            H_q,
                            H_kv,
                            D_h,
                            rel_ext,
                            d_rel,
                            swa_win,
                            pin_len,
                            1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
                            self.compute_stream,
                        );
                    } else {
                        const total_kv = @min(pos_offset + 1, slot.capacity);
                        try self.attn.flashAttnDecode(.{
                            .q = q_clipped,
                            .k_cache = staged.k_gpu,
                            .v_cache = staged.v_gpu,
                            .rel_states = rel_clipped,
                            .rel_proj = lw.rel_proj,
                            .sink = sink_ht,
                            .o = attn_out,
                        }, .{
                            .kv_len = total_kv,
                            .q_pos = pos_offset,
                            .H_q = H_q,
                            .H_kv = H_kv,
                            .D = D_h,
                            .rel_extent = rel_ext,
                            .d_rel = d_rel,
                            .sliding_window = swa_win,
                            .pinned_prefix_len = pin_len,
                        }, self.compute_stream);
                    }
                    if (use_staged_global) {
                        try kvc.releaseGlobalSlotAndPrefetchNext(staged, pos_offset, self.compute_stream);
                    }
                } else {
                    // Read-only amateur coda pass (LoopCD-Logits): copy past [0..pos_offset) + current amateur K/V into temp buffer
                    const total_kv = @min(pos_offset + 1, slot.capacity);
                    const tok_bytes = @as(usize, H_kv) * D_h * @sizeOf(u16);
                    const tmp_k = try self.arena.alloc(@as(usize, total_kv) * tok_bytes);
                    const tmp_v = try self.arena.alloc(@as(usize, total_kv) * tok_bytes);
                    const past_count = @min(pos_offset, total_kv - 1);
                    if (past_count > 0) {
                        try self.hip_ctx.memcpyAsync(tmp_k, slot.k_gpu, @as(usize, past_count) * tok_bytes, .DeviceToDevice, self.compute_stream);
                        try self.hip_ctx.memcpyAsync(tmp_v, slot.v_gpu, @as(usize, past_count) * tok_bytes, .DeviceToDevice, self.compute_stream);
                    }
                    try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(tmp_k, @as(usize, past_count) * tok_bytes), k_clipped, tok_bytes, .DeviceToDevice, self.compute_stream);
                    try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(tmp_v, @as(usize, past_count) * tok_bytes), v_normed, tok_bytes, .DeviceToDevice, self.compute_stream);
                    try self.attn.flashAttnDecode(.{
                        .q = q_clipped,
                        .k_cache = tmp_k,
                        .v_cache = tmp_v,
                        .rel_states = rel_clipped,
                        .rel_proj = lw.rel_proj,
                        .sink = sink_ht,
                        .o = attn_out,
                    }, .{
                        .kv_len = past_count + 1,
                        .q_pos = pos_offset,
                        .H_q = H_q,
                        .H_kv = H_kv,
                        .D = D_h,
                        .rel_extent = rel_ext,
                        .d_rel = d_rel,
                        .sliding_window = swa_win,
                        .pinned_prefix_len = pin_len,
                    }, self.compute_stream);
                }
            } else {
                // Prefill / speculative verify path (full `pos_offset == 0` OR incremental cached-KV `pos_offset > 0`)
                const slot = kvc.kvSlot(layer_idx, pass_idx);
                const swa_chunk_needs_halo = lw.is_local and (pos_offset > 0) and (T > 1) and !direct_kv_write and (graph_pos_gpu == null) and (pos_offset + T > slot.capacity);
                const use_staged_global = !lw.is_local and (pos_offset > 0) and kvc.host_offload_global;
                if (!direct_kv_write and !swa_chunk_needs_halo and !use_staged_global) {
                    try kvc.writeKvRange(layer_idx, pass_idx, pos_offset, T, k_clipped, v_normed, readonly_cache, self.compute_stream);
                }
                if (pos_offset > 0) {
                    if (swa_chunk_needs_halo) {
                        // Assemble contiguous `[pin_copy .. pin_copy+halo_len .. pin_copy+halo_len+T]`
                        // BEFORE writing the new chunk into the SWA ring buffer (avoids overwriting
                        // earlier chunk keys before the new chunk's first tokens attend to them!).
                        const tok_bytes = @as(usize, H_kv) * D_h * @sizeOf(u16);
                        const pin_est = @min(pin_len, @min(slot.capacity, pos_offset));
                        const max_halo_est = if (swa_win > 1) @min(swa_win - 1, slot.capacity - pin_est) else 0;
                        const halo_est = @min(pos_offset - pin_est, max_halo_est);
                        const total_tmp: u32 = pin_est + halo_est + T;
                        const tmp_k = try self.arena.alloc(@as(usize, total_tmp) * tok_bytes);
                        const tmp_v = try self.arena.alloc(@as(usize, total_tmp) * tok_bytes);
                        const halo_info = try kvc.readSwaHaloToContiguous(layer_idx, pass_idx, pos_offset, swa_win, tmp_k, tmp_v, self.compute_stream);
                        const past_len: u32 = halo_info.pin_copy + halo_info.halo_len;
                        const new_bytes = @as(usize, T) * tok_bytes;
                        try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(tmp_k, @as(usize, past_len) * tok_bytes), k_clipped, new_bytes, .DeviceToDevice, self.compute_stream);
                        try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(tmp_v, @as(usize, past_len) * tok_bytes), v_normed, new_bytes, .DeviceToDevice, self.compute_stream);

                        if (halo_info.pin_copy == 0 and T >= 64 and D_h == 128 and d_rel <= 16) {
                            try self.attn.flashAttnFwdSwaKvChunk(
                                q_clipped,
                                tmp_k,
                                tmp_v,
                                rel_clipped,
                                lw.rel_proj,
                                sink_for_attn,
                                attn_out,
                                null,
                                T,
                                past_len + T,
                                past_len,
                                H_q,
                                H_kv,
                                rel_ext,
                                swa_win,
                                0,
                                1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
                                sink_is_th,
                                self.compute_stream,
                            );
                        } else {
                            try self.helpers.flashAttnPrefillKvCache(
                                q_clipped,
                                tmp_k,
                                tmp_v,
                                rel_clipped,
                                lw.rel_proj,
                                sink_for_attn,
                                attn_out,
                                T,
                                past_len,
                                past_len + T,
                                H_q,
                                H_kv,
                                D_h,
                                rel_ext,
                                d_rel,
                                swa_win,
                                halo_info.pin_copy,
                                1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
                                null,
                                sink_is_th,
                                self.compute_stream,
                            );
                        }
                        try kvc.writeKvRange(layer_idx, pass_idx, pos_offset, T, k_clipped, v_normed, readonly_cache, self.compute_stream);
                    } else if (!lw.is_local and graph_pos_gpu == null and T >= 64 and D_h == 128 and d_rel <= 16) {
                        const staged = if (use_staged_global)
                            try kvc.acquireGlobalSlot(layer_idx, pass_idx, pos_offset, self.compute_stream)
                        else
                            HybridKvCache.StagedGlobalSlot{ .k_gpu = slot.k_gpu.?, .v_gpu = slot.v_gpu.?, .buf_idx = 0, .is_staged = false };
                        if (use_staged_global) {
                            try kvc.writeGlobalStagedRange(staged, layer_idx, pass_idx, pos_offset, T, k_clipped, v_normed, readonly_cache, self.compute_stream);
                        }
                        const t_kv: u32 = @min(pos_offset + T, slot.capacity);
                        try self.attn.flashAttnFwdGlobalKvChunk(
                            q_clipped,
                            staged.k_gpu,
                            staged.v_gpu,
                            rel_clipped,
                            lw.rel_proj,
                            sink_for_attn,
                            attn_out,
                            null,
                            T,
                            t_kv,
                            pos_offset,
                            H_q,
                            H_kv,
                            rel_ext,
                            1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
                            sink_is_th,
                            self.compute_stream,
                        );
                        if (use_staged_global) {
                            try kvc.releaseGlobalSlotAndPrefetchNext(staged, pos_offset, self.compute_stream);
                        }
                    } else {
                        const staged = if (use_staged_global)
                            try kvc.acquireGlobalSlot(layer_idx, pass_idx, pos_offset, self.compute_stream)
                        else
                            HybridKvCache.StagedGlobalSlot{ .k_gpu = slot.k_gpu.?, .v_gpu = slot.v_gpu.?, .buf_idx = 0, .is_staged = false };
                        if (use_staged_global) {
                            try kvc.writeGlobalStagedRange(staged, layer_idx, pass_idx, pos_offset, T, k_clipped, v_normed, readonly_cache, self.compute_stream);
                        }
                        try self.helpers.flashAttnPrefillKvCache(
                            q_clipped,
                            staged.k_gpu,
                            staged.v_gpu,
                            rel_clipped,
                            lw.rel_proj,
                            sink_for_attn,
                            attn_out,
                            T,
                            pos_offset,
                            slot.capacity,
                            H_q,
                            H_kv,
                            D_h,
                            rel_ext,
                            d_rel,
                            swa_win,
                            pin_len,
                            1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
                            graph_pos_gpu,
                            sink_is_th,
                            self.compute_stream,
                        );
                        if (use_staged_global) {
                            try kvc.releaseGlobalSlotAndPrefetchNext(staged, pos_offset, self.compute_stream);
                        }
                    }
                } else {
                    try self.attn.flashAttnFwd(.{
                        .q = q_clipped,
                        .k = k_clipped,
                        .v = v_normed,
                        .rel_states = rel_clipped,
                        .rel_proj = lw.rel_proj,
                        .sink = sink_ht,
                        .o = attn_out,
                        .lse = null,
                    }, .{
                        .T = T,
                        .H_q = H_q,
                        .H_kv = H_kv,
                        .D = D_h,
                        .rel_extent = rel_ext,
                        .d_rel = d_rel,
                        .sliding_window = swa_win,
                        .pinned_prefix_len = pin_len,
                    }, self.compute_stream);
                }
            }
        } else {
            try self.attn.flashAttnFwd(.{
                .q = q_clipped,
                .k = k_clipped,
                .v = v_normed,
                .rel_states = rel_clipped,
                .rel_proj = lw.rel_proj,
                .sink = sink_ht,
                .o = attn_out,
                .lse = if (save_act) |sa| sa.lse else null,
            }, .{
                .T = T,
                .H_q = H_q,
                .H_kv = H_kv,
                .D = D_h,
                .rel_extent = rel_ext,
                .d_rel = d_rel,
                .sliding_window = swa_win,
                .pinned_prefix_len = pin_len,
            }, self.compute_stream);
        }

        // 6. Gated Output Projection + Post-Attention ShortConv + Mid-layer Block Boundary Residual
        const residual_f32 = if (save_act) |sa| sa.residual_f32.? else try self.arena.alloc(td_f32);
        var mlp_blocks_f32: ?*const anyopaque = block_states_f32;
        var mlp_n_blocks: u32 = n_blocks;
        const attn_st_io = if (conv_slot) |cs| cs.attn_state else null;
        if (use_t1_gemv and K_conv <= 8) {
            // Single-launch fused GatedOutput + Wo GEMV + Post-Attn ShortConv (in-place state) + FP32 residual add
            try self.helpers.gemvGatedWoT1(
                attn_out,
                gate_pre,
                lw.wo,
                null,
                lw.attn_sconv_w,
                attn_st_io,
                if (is_boundary) null else hidden_in_f32,
                residual_f32,
                D,
                H_q * D_h,
                K_conv,
                conv_slot != null and !readonly_cache,
                self.compute_stream,
            );
            if (is_boundary) {
                const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                mlp_blocks_f32 = packed_blocks;
                mlp_n_blocks = n_blocks + 1;
            }
        } else if (use_tb_gemv and K_conv <= 8) {
            // Single-launch fused T<=8 GatedOutput + Wo GEMM + SConv Trace + Sequential Post-Attn ShortConv + FP32 residual
            var attn_trace: ?*anyopaque = null;
            if (self.active_spec_hooks) |sh| {
                if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                    const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                    attn_trace = tr.attn_inputs;
                }
            }
            try self.helpers.gemvGatedWoSeqT(
                T,
                attn_out,
                gate_pre,
                lw.wo,
                lw.attn_sconv_w,
                attn_st_io,
                attn_trace,
                if (is_boundary) null else hidden_in_f32,
                residual_f32,
                D,
                H_q * D_h,
                K_conv,
                conv_slot != null and !readonly_cache,
                self.compute_stream,
            );
            if (is_boundary) {
                const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                mlp_blocks_f32 = packed_blocks;
                mlp_n_blocks = n_blocks + 1;
            }
        } else {
            const proj_out = try self.arena.alloc(td_bf16);
            if (use_t1_gemv) {
                try self.helpers.gemvGatedWoT1(attn_out, gate_pre, lw.wo, proj_out, null, null, null, null, D, H_q * D_h, 0, false, self.compute_stream);
            } else if (use_tb_gemv) {
                try self.helpers.gemvGatedWoB(T, attn_out, gate_pre, lw.wo, proj_out, null, null, null, null, D, H_q * D_h, 0, false, self.compute_stream);
            } else {
                const gated_out = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
                try self.blas.gemmBf16(T, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.gate_attn, true, 0.0, gate_pre, self.compute_stream);
                try self.attn.gatedOutputFwd(attn_out, gate_pre, gated_out, T * H_q * D_h, self.compute_stream);
                try self.blas.gemmBf16(T, D, H_q * D_h, 1.0, gated_out, false, lw.wo, true, 0.0, proj_out, self.compute_stream);
            }

            if (T == 1 and K_conv <= 8) {
                try self.helpers.sconvStaticResT1(
                    proj_out,
                    lw.attn_sconv_w,
                    attn_st_io,
                    if (is_boundary) null else hidden_in_f32,
                    residual_f32,
                    D,
                    K_conv,
                    conv_slot != null and !readonly_cache,
                    self.compute_stream,
                );
                if (is_boundary) {
                    const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                    try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                    mlp_blocks_f32 = packed_blocks;
                    mlp_n_blocks = n_blocks + 1;
                }
            } else {
                const attn_conv_out = try self.arena.alloc(td_bf16);
                const attn_st_out = if (conv_slot != null and !readonly_cache) try self.arena.alloc(conv_slot.?.hidden_state_bytes) else null;
                if (self.active_spec_hooks) |sh| {
                    if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                        const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                        try self.hip_ctx.memcpyAsync(tr.attn_inputs, proj_out, td_bf16, .DeviceToDevice, self.compute_stream);
                    }
                }
                try self.attn.sconvStaticFwd(proj_out, lw.attn_sconv_w, null, attn_st_io, attn_conv_out, attn_st_out, T, D, K_conv, self.compute_stream);
                if (conv_slot != null and !readonly_cache) {
                    try self.hip_ctx.memcpyAsync(conv_slot.?.attn_state, attn_st_out, conv_slot.?.hidden_state_bytes, .DeviceToDevice, self.compute_stream);
                }

                if (is_boundary) {
                    try self.moe.bf16ToFp32(attn_conv_out, residual_f32, @as(usize, T) * D, self.compute_stream);
                    const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                    try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                    mlp_blocks_f32 = packed_blocks;
                    mlp_n_blocks = n_blocks + 1;
                } else {
                    try self.helpers.addF32AndBf16ToF32(residual_f32, hidden_in_f32, attn_conv_out, @as(u64, T) * D, self.compute_stream);
                }
            }
        }

        // 7-8. MLP Input BlockAttnRes + optional MessageGate + MLP RMSNorm -> BF16
        const mlp_norm_bf16 = if (save_act) |sa| sa.mlp_norm_bf16.? else try self.arena.alloc(td_bf16);
        const use_tb_mlp_bar = (save_act == null) and (T >= 1 and T <= 8 and D <= 4096 and mlp_n_blocks + 1 <= 16);
        if (use_tb_mlp_bar and mlp_msg_f32 == null) {
            try self.helpers.blockAttnResB(
                T, mlp_blocks_f32, residual_f32, lw.mlp_query_f32, null,
                lw.mlp_norm_w, null, null,
                mlp_norm_bf16, null, null,
                mlp_n_blocks, 1, D, eps, self.compute_stream,
            );
        } else {
            var mlp_in_f32 = if (save_act != null and mlp_msg_f32 != null)
                save_act.?.mlp_pre_mg.?
            else
                try self.arena.alloc(td_f32);
            if (use_tb_mlp_bar) {
                try self.helpers.blockAttnResB(
                    T, mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_in_f32,
                    null, null, null, null, null, null,
                    mlp_n_blocks, 1, D, eps, self.compute_stream,
                );
            } else {
                try self.moe.blockAttnResFwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_in_f32, T, mlp_n_blocks, 1, D, eps, self.compute_stream);
            }

            if (mlp_msg_f32) |mm| {
                const g_lat = if (save_act) |sa| sa.glat_bufs[3].? else try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                const mlp_mg = try self.arena.alloc(td_f32);
                if (use_fast_mg_b) {
                    try self.helpers.msgGateDownB(
                        T,
                        1,
                        mlp_in_f32, mm, lw.controllers[3].down_w, g_lat,
                        null, null, null, null,
                        null, null, null, null,
                        D, mlp_msg_stride_d,
                        D, R, eps, self.compute_stream,
                    );
                    try self.helpers.msgGateMixB(
                        T,
                        1,
                        mlp_in_f32, mm, g_lat, lw.controllers[3].forget_w, lw.controllers[3].gain_w, mlp_mg,
                        null, null, null, null, null, null,
                        null, null, null, null, null, null,
                        D, mlp_msg_stride_d,
                        D, R, self.compute_stream,
                    );
                } else {
                    try self.moe.messageGateFwd(mlp_in_f32, mm, lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, g_lat, mlp_mg, T, D, R, eps, self.compute_stream);
                }
                mlp_in_f32 = mlp_mg;
            }

            if (save_act == null and T <= 8) {
                try self.helpers.rmsnormF32ToBf16B(T, 1, mlp_in_f32, lw.mlp_norm_w, mlp_norm_bf16, null, null, null, null, null, null, D, eps, self.compute_stream);
            } else {
                const mlp_in_bf16 = if (save_act) |sa| sa.mlp_in_bf16.? else try self.arena.alloc(td_bf16);
                const mlp_inv_rms_out: ?*anyopaque = if (save_act) |sa| sa.mlp_inv_rms else null;
                try self.moe.fp32ToBf16(mlp_in_f32, mlp_in_bf16, @as(usize, T) * D, self.compute_stream);
                try self.attn.rmsNormFwd(mlp_in_bf16, lw.mlp_norm_w, null, mlp_norm_bf16, mlp_inv_rms_out, T, D, eps, self.compute_stream);
            }
        }

        const moe_out_bf16 = try self.arena.alloc(td_bf16);
        try self.runSparseMoeForward(lw, mlp_norm_bf16, moe_out_bf16, T, if (save_act) |sa| &sa.moe else null);

        const mlp_st_io = if (conv_slot) |cs| cs.mlp_state else null;
        if (T == 1 and K_conv <= 8) {
            // Fused T=1 Post-MoE ShortConv + in-place mlp_state update + FP32 residual add
            try self.helpers.sconvStaticResT1(
                moe_out_bf16,
                lw.mlp_sconv_w,
                mlp_st_io,
                residual_f32,
                hidden_out_f32,
                D,
                K_conv,
                conv_slot != null and !readonly_cache,
                self.compute_stream,
            );
        } else if (T >= 2 and T <= 8 and K_conv <= 8) {
            // Fused T<=8 Post-MoE ShortConv + SConv trace + in-place mlp_state update + FP32 residual add
            var mlp_trace: ?*anyopaque = null;
            if (self.active_spec_hooks) |sh| {
                if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                    const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                    mlp_trace = tr.mlp_inputs;
                }
            }
            try self.helpers.sconvStaticResSeqT(
                T,
                moe_out_bf16,
                lw.mlp_sconv_w,
                mlp_st_io,
                mlp_trace,
                residual_f32,
                hidden_out_f32,
                D,
                K_conv,
                conv_slot != null and !readonly_cache,
                self.compute_stream,
            );
        } else {
            const mlp_conv_out = try self.arena.alloc(td_bf16);
            const mlp_st_out = if (conv_slot != null and !readonly_cache) try self.arena.alloc(conv_slot.?.hidden_state_bytes) else null;
            if (self.active_spec_hooks) |sh| {
                if (sh.record_sconv_trace and conv_slot != null and !readonly_cache) {
                    const tr = &sh.dspark.trace_slots[self.cfg.convLayerId(layer_idx, pass_idx)];
                    try self.hip_ctx.memcpyAsync(tr.mlp_inputs, moe_out_bf16, td_bf16, .DeviceToDevice, self.compute_stream);
                }
            }
            try self.attn.sconvStaticFwd(moe_out_bf16, lw.mlp_sconv_w, null, mlp_st_io, mlp_conv_out, mlp_st_out, T, D, K_conv, self.compute_stream);
            if (conv_slot != null and !readonly_cache) {
                try self.hip_ctx.memcpyAsync(conv_slot.?.mlp_state, mlp_st_out, conv_slot.?.hidden_state_bytes, .DeviceToDevice, self.compute_stream);
            }

            // Output residual in FP32
            try self.helpers.addF32AndBf16ToF32(hidden_out_f32, residual_f32, mlp_conv_out, @as(u64, T) * D, self.compute_stream);
        }
    }

    pub fn runSparseMoeForward(
        self: *Inkling2Engine,
        lw: *const LayerWeights,
        x_bf16: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        T: u32,
        save_moe: ?*MoeSavedAct,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const D: usize = self.cfg.hidden_size;
        const I: usize = self.cfg.intermediate_size;
        const E: usize = self.cfg.n_routed_experts;
        const K_top: usize = self.cfg.num_experts_per_tok;
        const use_saved_moe = (save_moe != null and save_moe.?.valid);

        // Selective K_top-expert fused T=1 decode MoE (BF16/NVFP4/MXFP8) with ZERO host syncs
        const fmt_aligned = (lw.expert_format != .nvfp4) or ((D % 16 == 0) and (I % 16 == 0));
        if (T == 1 and D <= 4096 and I <= 2048 and E <= 512 and K_top <= 16 and fmt_aligned) {
            const topk_idx = try self.arena.alloc(K_top * @sizeOf(i32));
            const topk_w = try self.arena.alloc(K_top * @sizeOf(f32));
            const act_bf16 = try self.arena.alloc(K_top * I * @sizeOf(u16));
            const sig_buf = try self.arena.alloc(E * @sizeOf(f32));
            const sel_buf = try self.arena.alloc(E * @sizeOf(f32));

            try self.helpers.moeRouterGemvTopkT1(
                x_bf16,
                lw.router_w,
                lw.router_bias_f32,
                sig_buf,
                sel_buf,
                topk_idx,
                topk_w,
                @intCast(D),
                @intCast(E),
                @intCast(K_top),
                self.cfg.route_scale,
                self.compute_stream,
            );

            const fmt_i: i32 = switch (lw.expert_format) {
                .bf16 => 0,
                .nvfp4 => 1,
                .mxfp8 => 2,
            };

            try self.helpers.moeDecodeW13SwigluT1(
                x_bf16,
                lw.w13_data,
                lw.w13_scales,
                lw.w13_amax,
                topk_idx,
                act_bf16,
                @intCast(D),
                @intCast(I),
                @intCast(K_top),
                fmt_i,
                2688.0,
                self.cfg.mlp_gate_softcap,
                self.cfg.mlp_up_softcap,
                self.compute_stream,
            );

            try self.helpers.moeDecodeW2ReduceT1(
                act_bf16,
                lw.w2_data,
                lw.w2_scales,
                lw.w2_amax,
                topk_idx,
                topk_w,
                out_bf16,
                @intCast(D),
                @intCast(I),
                @intCast(K_top),
                fmt_i,
                2688.0,
                self.compute_stream,
            );
            return;
        }

        // Fast expert-deduplicated MoE for 2 <= T <= 8 (DSpark verify / short suffix prefill):
        // Zero hipBLASLt router GEMM, zero memset/atomicAdd, zero empty-expert blocks, 100% HIP-Graph-capturable!
        if (T >= 2 and T <= 8 and D <= 4096 and I <= 2048 and E <= 512 and K_top <= 16 and (@as(usize, T) * K_top <= 128) and (D % 16 == 0) and (I % 16 == 0)) {
            try self.runSparseMoeForwardBatch(T, lw, x_bf16, out_bf16);
            return;
        }

        // Router logits: X[T, D] @ router_w^T[D, E] -> FP32 [T, E]
        const router_logits = if (use_saved_moe) save_moe.?.router_logits.? else try self.arena.alloc(@as(usize, T) * E * @sizeOf(f32));
        try self.blas.gemmBf16ToF32(T, E, D, 1.0, x_bf16, false, lw.router_w, true, 0.0, router_logits, self.compute_stream);

        const topk_idx = if (use_saved_moe) save_moe.?.topk_idx.? else try self.arena.alloc(@as(usize, T) * K_top * @sizeOf(i32));
        const topk_w = if (use_saved_moe) save_moe.?.topk_w.? else try self.arena.alloc(@as(usize, T) * K_top * @sizeOf(f32));
        try self.moe.moeRouterTopkFwd(router_logits, lw.router_bias_f32, topk_idx, topk_w, T, E, K_top, self.cfg.route_scale, self.compute_stream);

        const out_f32 = try self.arena.allocZeroed(@as(usize, T) * D * @sizeOf(f32), self.compute_stream);

        // Direct GPU-driven RDNA3 WMMA small-batch (2 <= T <= 512) fused quantized MoE forward:
        // Zero host syncs, zero BF16 dequant buffer in VRAM, zero tiny hipBLASLt GEMMs!
        if (T >= 2 and T <= 512 and D <= 4096 and I <= 2048 and E <= 512 and K_top <= 16 and (D % 16 == 0) and (I % 16 == 0)) {
            const max_m: usize = @as(usize, T) * K_top;
            const offsets = if (use_saved_moe) save_moe.?.offsets.? else try self.arena.alloc((E + 1) * @sizeOf(i32));
            const sorted_toks = if (use_saved_moe) save_moe.?.sorted_toks.? else try self.arena.alloc(max_m * @sizeOf(i32));
            const sorted_kpos: ?*anyopaque = if (use_saved_moe) save_moe.?.sorted_kpos else null;
            const sorted_w = if (use_saved_moe) save_moe.?.sorted_w.? else try self.arena.alloc(max_m * @sizeOf(f32));
            const act_bf16 = if (use_saved_moe) save_moe.?.act_bf16.? else try self.arena.alloc(max_m * I * @sizeOf(u16));
            const gate_up_bf16: ?*anyopaque = if (use_saved_moe) save_moe.?.gate_up_bf16 else null;

            try self.helpers.moeSmallBatchBuildMap(
                topk_idx,
                topk_w,
                offsets,
                sorted_toks,
                sorted_kpos,
                sorted_w,
                @intCast(T),
                @intCast(K_top),
                @intCast(E),
                self.compute_stream,
            );

            const fmt_i: i32 = switch (lw.expert_format) {
                .bf16 => 0,
                .nvfp4 => 1,
                .mxfp8 => 2,
            };

            try self.helpers.moeSmallBatchW13Swiglu(
                T,
                x_bf16,
                lw.w13_data,
                lw.w13_scales,
                lw.w13_amax,
                offsets,
                sorted_toks,
                act_bf16,
                gate_up_bf16,
                @intCast(D),
                @intCast(I),
                @intCast(E),
                fmt_i,
                2688.0,
                self.cfg.mlp_gate_softcap,
                self.cfg.mlp_up_softcap,
                self.compute_stream,
            );

            try self.helpers.moeSmallBatchW2Scatter(
                T,
                act_bf16,
                lw.w2_data,
                lw.w2_scales,
                lw.w2_amax,
                offsets,
                sorted_toks,
                sorted_w,
                out_f32,
                @intCast(D),
                @intCast(I),
                @intCast(E),
                fmt_i,
                2688.0,
                self.compute_stream,
            );

            try self.moe.fp32ToBf16(out_f32, out_bf16, @as(usize, T) * D, self.compute_stream);
            return;
        }

        // Process experts in chunks (16 at full scale, or E for small micro models)
        const e_chunk: usize = @min(E, 16);
        const max_m: usize = @as(usize, T) * K_top;
        const counts = try self.arena.alloc(e_chunk * @sizeOf(i32));
        const offsets = try self.arena.alloc((e_chunk + 1) * @sizeOf(i32));
        const cursors = try self.arena.alloc(e_chunk * @sizeOf(i32));
        const sorted_toks = try self.arena.alloc(max_m * @sizeOf(i32));
        const sorted_kpos = try self.arena.alloc(max_m * @sizeOf(i32));
        const sorted_w = try self.arena.alloc(max_m * @sizeOf(f32));
        const gathered = try self.arena.alloc(max_m * D * @sizeOf(u16));
        const gate_up = try self.arena.alloc(max_m * 2 * I * @sizeOf(u16));
        const act = try self.arena.alloc(max_m * I * @sizeOf(u16));
        const exp_out = try self.arena.alloc(max_m * D * @sizeOf(u16));

        var host_offsets: [17]i32 = undefined;

        var e_start: usize = 0;
        while (e_start < E) : (e_start += e_chunk) {
            const cur_chunk = @min(e_chunk, E - e_start);
            try self.moe.moeChunkBuildMap(
                topk_idx,
                topk_w,
                counts,
                offsets,
                cursors,
                sorted_toks,
                sorted_kpos,
                sorted_w,
                T,
                K_top,
                e_start,
                cur_chunk,
                self.compute_stream,
            );
            try self.hip_ctx.memcpyAsync(@ptrCast(&host_offsets), offsets, (cur_chunk + 1) * @sizeOf(i32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);

            const m_chunk: usize = @intCast(host_offsets[cur_chunk]);
            if (m_chunk == 0) continue;

            try self.moe.moeGatherBf16(x_bf16, sorted_toks, gathered, m_chunk, D, self.compute_stream);

            // Optional dequantize chunk weights if NVFP4/MXFP8
            var w13_chunk_bf16: ?*const anyopaque = rocm.hip.constPtrAdd(lw.w13_data, e_start * 2 * I * D * @sizeOf(u16));
            var w2_chunk_bf16: ?*const anyopaque = rocm.hip.constPtrAdd(lw.w2_data, e_start * D * I * @sizeOf(u16));
            const dq_mark = self.arena.mark();
            defer self.arena.resetTo(dq_mark);

            if (lw.expert_format == .nvfp4) {
                const dq_w13 = try self.arena.alloc(cur_chunk * 2 * I * D * @sizeOf(u16));
                const dq_w2 = try self.arena.alloc(cur_chunk * D * I * @sizeOf(u16));
                const w13_off = e_start * 2 * I * (D / 2);
                const w13_sc_off = e_start * 2 * I * (D / 16);
                const w2_off = e_start * D * (I / 2);
                const w2_sc_off = e_start * D * (I / 16);
                try self.moe.dequantNvfp4ToBf16(
                    rocm.hip.constPtrAdd(lw.w13_data, w13_off),
                    rocm.hip.constPtrAdd(lw.w13_scales, w13_sc_off),
                    if (lw.w13_amax != null) rocm.hip.constPtrAdd(lw.w13_amax, e_start * @sizeOf(f32)) else null,
                    2688.0,
                    dq_w13,
                    cur_chunk,
                    2 * I,
                    D,
                    self.compute_stream,
                );
                try self.moe.dequantNvfp4ToBf16(
                    rocm.hip.constPtrAdd(lw.w2_data, w2_off),
                    rocm.hip.constPtrAdd(lw.w2_scales, w2_sc_off),
                    if (lw.w2_amax != null) rocm.hip.constPtrAdd(lw.w2_amax, e_start * @sizeOf(f32)) else null,
                    2688.0,
                    dq_w2,
                    cur_chunk,
                    D,
                    I,
                    self.compute_stream,
                );
                w13_chunk_bf16 = dq_w13;
                w2_chunk_bf16 = dq_w2;
            } else if (lw.expert_format == .mxfp8) {
                const dq_w13 = try self.arena.alloc(cur_chunk * 2 * I * D * @sizeOf(u16));
                const dq_w2 = try self.arena.alloc(cur_chunk * D * I * @sizeOf(u16));
                try self.moe.dequantMxfp8ToBf16(
                    rocm.hip.constPtrAdd(lw.w13_data, e_start * 2 * I * D),
                    rocm.hip.constPtrAdd(lw.w13_scales, e_start * (2 * I) * ((D + 31) / 32)),
                    dq_w13,
                    cur_chunk,
                    2 * I,
                    D,
                    self.compute_stream,
                );
                try self.moe.dequantMxfp8ToBf16(
                    rocm.hip.constPtrAdd(lw.w2_data, e_start * D * I),
                    rocm.hip.constPtrAdd(lw.w2_scales, e_start * D * ((I + 31) / 32)),
                    dq_w2,
                    cur_chunk,
                    D,
                    I,
                    self.compute_stream,
                );
                w13_chunk_bf16 = dq_w13;
                w2_chunk_bf16 = dq_w2;
            }

            // Per-expert GEMM inside the active chunk
            for (0..cur_chunk) |le| {
                const off0: usize = @intCast(host_offsets[le]);
                const off1: usize = @intCast(host_offsets[le + 1]);
                const m_e = off1 - off0;
                if (m_e == 0) continue;

                const x_e = rocm.hip.constPtrAdd(gathered, off0 * D * @sizeOf(u16));
                const gu_e = rocm.hip.ptrAdd(gate_up, off0 * 2 * I * @sizeOf(u16));
                const act_e = rocm.hip.ptrAdd(act, off0 * I * @sizeOf(u16));
                const out_e = rocm.hip.ptrAdd(exp_out, off0 * D * @sizeOf(u16));
                const w13_e = rocm.hip.constPtrAdd(w13_chunk_bf16, le * 2 * I * D * @sizeOf(u16));
                const w2_e = rocm.hip.constPtrAdd(w2_chunk_bf16, le * D * I * @sizeOf(u16));

                try self.blas.gemmBf16(m_e, 2 * I, D, 1.0, x_e, false, w13_e, true, 0.0, gu_e, self.compute_stream);
                try self.moe.moeSwigluSoftcapFwd(gu_e, act_e, m_e, I, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, self.compute_stream);
                try self.blas.gemmBf16(m_e, D, I, 1.0, act_e, false, w2_e, true, 0.0, out_e, self.compute_stream);
            }

            try self.moe.moeScatterAddFwd(exp_out, sorted_toks, sorted_w, out_f32, m_chunk, D, self.compute_stream);
        }

        try self.moe.fp32ToBf16(out_f32, out_bf16, @as(usize, T) * D, self.compute_stream);
    }

    /// Recompute (or reuse saved) layer forward activations & execute exact reverse-mode backward
    /// for one physical layer. Accumulates gradients into `d_hidden_in_f32`, `d_block_states_f32`,
    /// and optional `d_messages_f32`.
    fn runLayerBackward(
        self: *Inkling2Engine,
        layer_idx: u32,
        T: u32,
        pinned_prefix_len: u32,
        hidden_in_f32: ?*const anyopaque, // [T, D] FP32
        block_states_f32: ?*const anyopaque, // [T, n_blocks, D] FP32
        n_blocks: u32,
        messages_f32: ?*const anyopaque, // [T, 4, D] FP32 (optional)
        d_hidden_out_f32: ?*const anyopaque, // [T, D] FP32
        d_hidden_in_f32: ?*anyopaque, // [T, D] FP32 (output)
        d_block_states_f32: ?*anyopaque, // [T, n_blocks, D] FP32 (accumulated)
        d_messages_f32: ?*anyopaque, // [T, 4, D] FP32 (optional output)
        saved_act: ?*const LayerSavedAct,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const lw = &self.weights.layers[layer_idx];
        const D: u32 = self.cfg.hidden_size;
        const H_q: u32 = self.cfg.numHeads(layer_idx);
        const H_kv: u32 = self.cfg.numKvHeads(layer_idx);
        const D_h: u32 = self.cfg.headDim(layer_idx);
        const d_rel: u32 = self.cfg.d_rel;
        const rel_ext: u32 = self.cfg.relExtentForLayer(layer_idx);
        const K_conv: u32 = self.cfg.sconv_kernel_size;
        const R: u32 = self.cfg.loop_config.gate_rank;
        const eps: f32 = self.cfg.rms_norm_eps;
        const is_boundary = self.cfg.isBlockBoundary(layer_idx);
        const swa_win: u32 = if (lw.is_local) self.cfg.sliding_window_size else 0;
        const pin_len: u32 = if (lw.is_local) pinned_prefix_len else 0;

        const td_f32: usize = @as(usize, T) * D * @sizeOf(f32);
        const td_bf16: usize = @as(usize, T) * D * @sizeOf(u16);
        const q_nw = if (lw.is_local) lw.attn_norm_w else lw.q_input_norm_w;
        const separate_kv = (!lw.is_local or messages_f32 != null);

        const q_clip_cfg = kernels_attn.L2ClipConfig{
            .T = T,
            .H = H_q,
            .D = D_h,
            .threshold = self.cfg.qk_l2_clip_threshold,
            .use_log_scale = !lw.is_local,
            .log_alpha = self.cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(self.cfg.log_scaling_n_floor),
        };
        const rel_clip_cfg = kernels_attn.L2ClipConfig{
            .T = T,
            .H = H_q,
            .D = d_rel,
            .threshold = self.cfg.rel_l2_clip_threshold,
            .use_log_scale = !lw.is_local,
            .log_alpha = self.cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(self.cfg.log_scaling_n_floor),
        };
        const k_clip_cfg = kernels_attn.L2ClipConfig{
            .T = T,
            .H = H_kv,
            .D = D_h,
            .threshold = self.cfg.qk_l2_clip_threshold,
            .use_log_scale = false,
        };

        var q_pre_mg: ?*const anyopaque = hidden_in_f32;
        var k_pre_mg: ?*const anyopaque = hidden_in_f32;
        var v_pre_mg: ?*const anyopaque = hidden_in_f32;
        var msg_slices: [4]?*anyopaque = .{ null, null, null, null };
        var glat_bufs: [4]?*anyopaque = .{ null, null, null, null };
        var q_in_bf16: *anyopaque = undefined;
        var q_inv_rms: *anyopaque = undefined;
        var k_in_bf16: *anyopaque = undefined;
        var v_in_bf16: *anyopaque = undefined;
        var k_inv_rms: *anyopaque = undefined;
        var v_inv_rms: *anyopaque = undefined;
        var q_raw: *anyopaque = undefined;
        var q_clipped: *anyopaque = undefined;
        var k_raw: *anyopaque = undefined;
        var k_conv: *anyopaque = undefined;
        var k_clipped: *anyopaque = undefined;
        var v_raw: *anyopaque = undefined;
        var v_conv: *anyopaque = undefined;
        var v_normed: *anyopaque = undefined;
        var v_inv_rms_h: *anyopaque = undefined;
        var rel_raw: *anyopaque = undefined;
        var rel_clipped: *anyopaque = undefined;
        var sink_ht: *anyopaque = undefined;
        var attn_out: *anyopaque = undefined;
        var lse: *anyopaque = undefined;
        var gate_pre: *anyopaque = undefined;
        var proj_out: *anyopaque = undefined;
        var k_dyn: ?*anyopaque = null;
        var v_dyn: ?*anyopaque = null;
        var residual_f32: *anyopaque = undefined;
        var mlp_blocks_f32: ?*const anyopaque = block_states_f32;
        var mlp_n_blocks: u32 = n_blocks;
        var mlp_pre_mg: *anyopaque = undefined;
        var mlp_in_bf16: *anyopaque = undefined;
        var mlp_norm_bf16: *anyopaque = undefined;
        var mlp_inv_rms: *anyopaque = undefined;
        var saved_moe: ?*const MoeSavedAct = null;

        if (saved_act != null and saved_act.?.valid) {
            // Fast path: reuse exact in-arena forward activations (ZERO forward recompute!)
            const sa = saved_act.?;
            if (messages_f32) |msgs| {
                for (0..4) |ci| {
                    msg_slices[ci] = try self.arena.alloc(td_f32);
                    try self.helpers.extractQSlice(msgs, msg_slices[ci], T, 4, @intCast(ci), D, self.compute_stream);
                }
                glat_bufs = sa.glat_bufs;
                if (lw.attn_query_f32 != null) {
                    q_pre_mg = sa.q_pre_mg;
                    k_pre_mg = sa.k_pre_mg;
                    v_pre_mg = sa.v_pre_mg;
                }
            }
            q_in_bf16 = sa.q_in_bf16.?;
            q_inv_rms = sa.q_inv_rms.?;
            if (separate_kv) {
                k_in_bf16 = sa.k_in_bf16.?;
                v_in_bf16 = sa.v_in_bf16.?;
                k_inv_rms = sa.k_inv_rms.?;
                v_inv_rms = sa.v_inv_rms.?;
            } else {
                k_in_bf16 = q_in_bf16;
                v_in_bf16 = q_in_bf16;
                k_inv_rms = q_inv_rms;
                v_inv_rms = q_inv_rms;
            }
            q_raw = sa.q_raw.?;
            q_clipped = sa.q_clipped.?;
            k_conv = sa.k_conv.?;
            k_clipped = sa.k_clipped.?;
            v_conv = sa.v_conv.?;
            v_normed = sa.v_normed.?;
            v_inv_rms_h = sa.v_inv_rms_h.?;
            k_raw = if (sa.k_raw) |kr| kr else k_conv;
            v_raw = if (sa.v_raw) |vr| vr else v_conv;
            k_dyn = sa.k_dyn;
            v_dyn = sa.v_dyn;
            rel_raw = sa.rel_raw.?;
            rel_clipped = sa.rel_clipped.?;
            sink_ht = sa.sink_ht.?;
            attn_out = sa.attn_out.?;
            lse = sa.lse.?;
            gate_pre = sa.gate_pre.?;
            residual_f32 = sa.residual_f32.?;
            mlp_in_bf16 = sa.mlp_in_bf16.?;
            mlp_norm_bf16 = sa.mlp_norm_bf16.?;
            mlp_inv_rms = sa.mlp_inv_rms.?;
            proj_out = mlp_norm_bf16;
            mlp_pre_mg = if (sa.mlp_pre_mg) |mp| mp else residual_f32;
            if (is_boundary) {
                const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                mlp_blocks_f32 = packed_blocks;
                mlp_n_blocks = n_blocks + 1;
            }
            if (sa.moe.valid) {
                saved_moe = &sa.moe;
            }
        } else {
            // --- Recompute Forward intermediates inside arena (checkpointed long-context path) ---
            const attn_nq: u32 = if (lw.is_local) 1 else 3;
            var attn_res_out: ?*anyopaque = null;
            if (lw.attn_query_f32) |aq| {
                attn_res_out = try self.arena.alloc(@as(usize, T) * attn_nq * D * @sizeOf(f32));
                try self.moe.blockAttnResFwd(block_states_f32, hidden_in_f32, aq, attn_res_out, T, n_blocks, attn_nq, D, eps, self.compute_stream);
                if (lw.is_local) {
                    q_pre_mg = attn_res_out;
                    k_pre_mg = attn_res_out;
                    v_pre_mg = attn_res_out;
                } else {
                    const qb = try self.arena.alloc(td_f32);
                    const kb = try self.arena.alloc(td_f32);
                    const vb = try self.arena.alloc(td_f32);
                    try self.helpers.extractQSlice(attn_res_out, qb, T, 3, 0, D, self.compute_stream);
                    try self.helpers.extractQSlice(attn_res_out, kb, T, 3, 1, D, self.compute_stream);
                    try self.helpers.extractQSlice(attn_res_out, vb, T, 3, 2, D, self.compute_stream);
                    q_pre_mg = qb;
                    k_pre_mg = kb;
                    v_pre_mg = vb;
                }
            }

            var q_in_f32 = q_pre_mg;
            var k_in_f32 = k_pre_mg;
            var v_in_f32 = v_pre_mg;
            if (messages_f32) |msgs| {
                for (0..4) |ci| {
                    msg_slices[ci] = try self.arena.alloc(td_f32);
                    glat_bufs[ci] = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                    try self.helpers.extractQSlice(msgs, msg_slices[ci], T, 4, @intCast(ci), D, self.compute_stream);
                }
                const q_mg = try self.arena.alloc(td_f32);
                const k_mg = try self.arena.alloc(td_f32);
                const v_mg = try self.arena.alloc(td_f32);
                try self.moe.messageGateFwd(q_pre_mg, msg_slices[0], lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, glat_bufs[0], q_mg, T, D, R, eps, self.compute_stream);
                try self.moe.messageGateFwd(k_pre_mg, msg_slices[1], lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, glat_bufs[1], k_mg, T, D, R, eps, self.compute_stream);
                try self.moe.messageGateFwd(v_pre_mg, msg_slices[2], lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, glat_bufs[2], v_mg, T, D, R, eps, self.compute_stream);
                q_in_f32 = q_mg;
                k_in_f32 = k_mg;
                v_in_f32 = v_mg;
            }

            q_in_bf16 = try self.arena.alloc(td_bf16);
            const q_norm_bf16 = try self.arena.alloc(td_bf16);
            q_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
            try self.moe.fp32ToBf16(q_in_f32, q_in_bf16, @as(usize, T) * D, self.compute_stream);
            try self.attn.rmsNormFwd(q_in_bf16, q_nw, null, q_norm_bf16, q_inv_rms, T, D, eps, self.compute_stream);

            k_in_bf16 = q_in_bf16;
            v_in_bf16 = q_in_bf16;
            var k_norm_bf16: *anyopaque = q_norm_bf16;
            var v_norm_bf16: *anyopaque = q_norm_bf16;
            k_inv_rms = q_inv_rms;
            v_inv_rms = q_inv_rms;
            if (separate_kv) {
                k_in_bf16 = try self.arena.alloc(td_bf16);
                v_in_bf16 = try self.arena.alloc(td_bf16);
                k_norm_bf16 = try self.arena.alloc(td_bf16);
                v_norm_bf16 = try self.arena.alloc(td_bf16);
                k_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
                v_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
                try self.moe.fp32ToBf16(k_in_f32, k_in_bf16, @as(usize, T) * D, self.compute_stream);
                try self.moe.fp32ToBf16(v_in_f32, v_in_bf16, @as(usize, T) * D, self.compute_stream);
                const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
                const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
                try self.attn.rmsNormFwd(k_in_bf16, k_nw, null, k_norm_bf16, k_inv_rms, T, D, eps, self.compute_stream);
                try self.attn.rmsNormFwd(v_in_bf16, v_nw, null, v_norm_bf16, v_inv_rms, T, D, eps, self.compute_stream);
            }

            q_raw = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            q_clipped = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            k_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            k_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            k_clipped = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            v_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            v_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            v_normed = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
            v_inv_rms_h = try self.arena.alloc(@as(usize, T) * H_kv * @sizeOf(f32));
            rel_raw = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
            rel_clipped = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
            const sink_th = try self.arena.alloc(@as(usize, T) * H_q * @sizeOf(f32));
            sink_ht = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
            attn_out = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            lse = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
            gate_pre = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            const gated_out = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
            proj_out = try self.arena.alloc(td_bf16);
            const attn_conv_out = try self.arena.alloc(td_bf16);

            try self.blas.gemmBf16(T, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.wq, true, 0.0, q_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_kv * D_h, D, 1.0, k_norm_bf16, false, lw.wk, true, 0.0, k_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_kv * D_h, D, 1.0, v_norm_bf16, false, lw.wv, true, 0.0, v_raw, self.compute_stream);
            try self.blas.gemmBf16(T, H_q * d_rel, D, 1.0, q_norm_bf16, false, lw.wr, true, 0.0, rel_raw, self.compute_stream);
            try self.blas.gemmBf16ToF32(T, H_q, D, 1.0, q_norm_bf16, false, lw.sink_proj, true, 0.0, sink_th, self.compute_stream);
            try self.helpers.transposeTHtoHT(sink_th, sink_ht, T, H_q, self.compute_stream);

            try self.attn.l2ClipFwd(q_raw, lw.q_l2_scale, null, null, q_clipped, q_clip_cfg, self.compute_stream);
            try self.attn.l2ClipFwd(rel_raw, lw.rel_l2_scale, null, null, rel_clipped, rel_clip_cfg, self.compute_stream);

            if (lw.is_local) {
                try self.attn.sconvStaticFwd(k_raw, lw.k_sconv_w, null, null, k_conv, null, T, H_kv * D_h, K_conv, self.compute_stream);
                try self.attn.sconvStaticFwd(v_raw, lw.v_sconv_w, null, null, v_conv, null, T, H_kv * D_h, K_conv, self.compute_stream);
            } else {
                k_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
                v_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
                try self.blas.gemmBf16(T, H_kv * K_conv, D, 1.0, k_norm_bf16, false, lw.k_sconv_dyn_proj, true, 0.0, k_dyn, self.compute_stream);
                try self.blas.gemmBf16(T, H_kv * K_conv, D, 1.0, v_norm_bf16, false, lw.v_sconv_dyn_proj, true, 0.0, v_dyn, self.compute_stream);
                try self.attn.sconvDynamicFwd(k_raw, lw.k_sconv_w, null, k_dyn, null, null, k_conv, null, T, H_kv, D_h, K_conv, self.compute_stream);
                try self.attn.sconvDynamicFwd(v_raw, lw.v_sconv_w, null, v_dyn, null, null, v_conv, null, T, H_kv, D_h, K_conv, self.compute_stream);
            }
            try self.attn.l2ClipFwd(k_conv, null, null, null, k_clipped, k_clip_cfg, self.compute_stream);
            try self.attn.vRmsNormFwd(v_conv, v_normed, v_inv_rms_h, T * H_kv, D_h, eps, self.compute_stream);

            try self.attn.flashAttnFwd(.{
                .q = q_clipped,
                .k = k_clipped,
                .v = v_normed,
                .rel_states = rel_clipped,
                .rel_proj = lw.rel_proj,
                .sink = sink_ht,
                .o = attn_out,
                .lse = lse,
            }, .{
                .T = T,
                .H_q = H_q,
                .H_kv = H_kv,
                .D = D_h,
                .rel_extent = rel_ext,
                .d_rel = d_rel,
                .sliding_window = swa_win,
                .pinned_prefix_len = pin_len,
            }, self.compute_stream);

            try self.blas.gemmBf16(T, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.gate_attn, true, 0.0, gate_pre, self.compute_stream);
            try self.attn.gatedOutputFwd(attn_out, gate_pre, gated_out, T * H_q * D_h, self.compute_stream);
            try self.blas.gemmBf16(T, D, H_q * D_h, 1.0, gated_out, false, lw.wo, true, 0.0, proj_out, self.compute_stream);
            try self.attn.sconvStaticFwd(proj_out, lw.attn_sconv_w, null, null, attn_conv_out, null, T, D, K_conv, self.compute_stream);

            // Mid-layer residual & MLP BlockAttnRes forward
            residual_f32 = try self.arena.alloc(td_f32);
            if (is_boundary) {
                try self.moe.bf16ToFp32(attn_conv_out, residual_f32, @as(usize, T) * D, self.compute_stream);
                const packed_blocks = try self.arena.alloc(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32));
                try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, T, n_blocks, D, self.compute_stream);
                mlp_blocks_f32 = packed_blocks;
                mlp_n_blocks = n_blocks + 1;
            } else {
                try self.helpers.addF32AndBf16ToF32(residual_f32, hidden_in_f32, attn_conv_out, @as(u64, T) * D, self.compute_stream);
            }

            mlp_pre_mg = try self.arena.alloc(td_f32);
            try self.moe.blockAttnResFwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_pre_mg, T, mlp_n_blocks, 1, D, eps, self.compute_stream);
            var mlp_in_f32: *anyopaque = mlp_pre_mg;
            if (messages_f32 != null) {
                mlp_in_f32 = try self.arena.alloc(td_f32);
                try self.moe.messageGateFwd(mlp_pre_mg, msg_slices[3], lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, glat_bufs[3], mlp_in_f32, T, D, R, eps, self.compute_stream);
            }

            mlp_in_bf16 = try self.arena.alloc(td_bf16);
            mlp_norm_bf16 = try self.arena.alloc(td_bf16);
            mlp_inv_rms = try self.arena.alloc(@as(usize, T) * @sizeOf(f32));
            try self.moe.fp32ToBf16(mlp_in_f32, mlp_in_bf16, @as(usize, T) * D, self.compute_stream);
            try self.attn.rmsNormFwd(mlp_in_bf16, lw.mlp_norm_w, null, mlp_norm_bf16, mlp_inv_rms, T, D, eps, self.compute_stream);
        }

        // --- Reverse-Mode Backward ---
        // 1. Residual + Post-MLP ShortConv backward
        const d_residual_f32 = try self.arena.alloc(td_f32);
        try self.hip_ctx.memcpyAsync(d_residual_f32, d_hidden_out_f32, td_f32, .DeviceToDevice, self.compute_stream);

        const d_mlp_conv_bf16 = try self.arena.alloc(td_bf16);
        const d_moe_out_bf16 = try self.arena.alloc(td_bf16);
        try self.moe.fp32ToBf16(d_hidden_out_f32, d_mlp_conv_bf16, @as(usize, T) * D, self.compute_stream);
        try self.attn.sconvStaticBwd(d_mlp_conv_bf16, mlp_norm_bf16, lw.mlp_sconv_w, null, d_moe_out_bf16, null, T, D, K_conv, self.compute_stream);

        // 2. Sparse MoE backward -> d_mlp_norm_bf16
        const d_mlp_norm_bf16 = try self.arena.alloc(td_bf16);
        try self.runSparseMoeBackward(lw, mlp_norm_bf16, d_moe_out_bf16, d_mlp_norm_bf16, T, saved_moe);

        // 3. MLP RMSNorm backward -> d_mlp_in_f32
        const d_mlp_in_bf16 = try self.arena.alloc(td_bf16);
        try self.attn.rmsNormBwd(d_mlp_norm_bf16, mlp_in_bf16, lw.mlp_norm_w, null, mlp_inv_rms, d_mlp_in_bf16, null, T, D, eps, self.compute_stream);
        var d_mlp_pre_mg = try self.arena.alloc(td_f32);
        try self.moe.bf16ToFp32(d_mlp_in_bf16, d_mlp_pre_mg, @as(usize, T) * D, self.compute_stream);

        // 4. Optional MLP MessageGate backward
        if (messages_f32 != null) {
            const d_glat = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
            const dh = try self.arena.alloc(td_f32);
            const dm = try self.arena.alloc(td_f32);
            try self.moe.messageGateBwd(mlp_pre_mg, msg_slices[3], glat_bufs[3], lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, d_mlp_pre_mg, d_glat, dh, dm, T, D, R, eps, self.compute_stream);
            d_mlp_pre_mg = dh;
            if (d_messages_f32) |dmsgs| {
                try self.helpers.insertQSlice(dm, dmsgs, T, 4, 3, D, self.compute_stream);
            }
        }

        // 5. MLP BlockAttnRes backward -> accumulates into d_residual_f32 and d_block_states
        const d_res_from_mlp = try self.arena.alloc(td_f32);
        const d_hidden_in_accum = try self.arena.allocZeroed(td_f32, self.compute_stream);
        if (is_boundary) {
            const d_packed_blocks = try self.arena.allocZeroed(@as(usize, T) * (n_blocks + 1) * D * @sizeOf(f32), self.compute_stream);
            try self.moe.blockAttnResBwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, d_mlp_pre_mg, d_packed_blocks, d_res_from_mlp, null, T, n_blocks + 1, 1, D, eps, false, self.compute_stream);
            if (n_blocks > 0) {
                const d_prev_slice = try self.arena.alloc(@as(usize, T) * n_blocks * D * @sizeOf(f32));
                try self.helpers.sliceBlockStates(d_packed_blocks, d_prev_slice, T, n_blocks + 1, 0, n_blocks, D, self.compute_stream);
                try self.helpers.addF32Inplace(d_block_states_f32, d_prev_slice, @as(u64, T) * n_blocks * D, self.compute_stream);
            }
            // Slot `n_blocks` in packed_blocks was `hidden_in_f32`!
            const d_h_boundary = try self.arena.alloc(td_f32);
            try self.helpers.sliceBlockStates(d_packed_blocks, d_h_boundary, T, n_blocks + 1, n_blocks, 1, D, self.compute_stream);
            try self.helpers.addF32Inplace(d_hidden_in_accum, d_h_boundary, @as(u64, T) * D, self.compute_stream);
        } else {
            try self.moe.blockAttnResBwd(block_states_f32, residual_f32, lw.mlp_query_f32, d_mlp_pre_mg, d_block_states_f32, d_res_from_mlp, null, T, n_blocks, 1, D, eps, true, self.compute_stream);
        }
        try self.helpers.addF32Inplace(d_residual_f32, d_res_from_mlp, @as(u64, T) * D, self.compute_stream);
        if (!is_boundary) {
            try self.helpers.addF32Inplace(d_hidden_in_accum, d_residual_f32, @as(u64, T) * D, self.compute_stream);
        }

        // 6. Post-Attention ShortConv + Wo + GatedOutput backward
        const d_attn_conv_bf16 = try self.arena.alloc(td_bf16);
        const d_proj_bf16 = try self.arena.alloc(td_bf16);
        const d_gated_bf16 = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const d_attn_out_bf16 = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const d_gate_pre_bf16 = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));

        try self.moe.fp32ToBf16(d_residual_f32, d_attn_conv_bf16, @as(usize, T) * D, self.compute_stream);
        try self.attn.sconvStaticBwd(d_attn_conv_bf16, proj_out, lw.attn_sconv_w, null, d_proj_bf16, null, T, D, K_conv, self.compute_stream);
        try self.blas.gemmBf16(T, H_q * D_h, D, 1.0, d_proj_bf16, false, lw.wo, false, 0.0, d_gated_bf16, self.compute_stream);
        try self.attn.gatedOutputBwd(d_gated_bf16, attn_out, gate_pre, d_attn_out_bf16, d_gate_pre_bf16, T * H_q * D_h, self.compute_stream);

        // 7. FlashAttention-2 backward -> dQ, dK, dV, d_rel_states, d_sink
        const d_buf_fa = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));
        const dq_clipped = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const dk_clipped = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const dv_normed = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const d_rel_clipped = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
        const d_sink_ht = try self.arena.alloc(@as(usize, H_q) * T * @sizeOf(f32));

        try self.attn.flashAttnBwd(.{
            .q = q_clipped,
            .k = k_clipped,
            .v = v_normed,
            .o = attn_out,
            .do = d_attn_out_bf16,
            .lse = lse,
            .d_buf = d_buf_fa,
            .rel_states = rel_clipped,
            .rel_proj = lw.rel_proj,
            .sink = sink_ht,
            .dq = dq_clipped,
            .dk = dk_clipped,
            .dv = dv_normed,
            .d_rel_states = d_rel_clipped,
            .d_sink = d_sink_ht,
        }, .{
            .T = T,
            .H_q = H_q,
            .H_kv = H_kv,
            .D = D_h,
            .rel_extent = rel_ext,
            .d_rel = d_rel,
            .sliding_window = swa_win,
            .pinned_prefix_len = pin_len,
        }, self.compute_stream);

        // 8. L2Clip / ShortConv / V-RMSNorm backward -> dQ_raw, dK_raw, dV_raw, dRel_raw, dSink_th
        const dq_raw = try self.arena.alloc(@as(usize, T) * H_q * D_h * @sizeOf(u16));
        const d_rel_raw = try self.arena.alloc(@as(usize, T) * H_q * d_rel * @sizeOf(u16));
        const dk_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const dk_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const dv_conv = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const dv_raw = try self.arena.alloc(@as(usize, T) * H_kv * D_h * @sizeOf(u16));
        const d_sink_th_bf16 = try self.arena.alloc(@as(usize, T) * H_q * @sizeOf(u16));

        try self.attn.l2ClipBwd(dq_clipped, q_raw, lw.q_l2_scale, null, null, dq_raw, null, q_clip_cfg, self.compute_stream);
        try self.attn.l2ClipBwd(d_rel_clipped, rel_raw, lw.rel_l2_scale, null, null, d_rel_raw, null, rel_clip_cfg, self.compute_stream);
        try self.attn.l2ClipBwd(dk_clipped, k_conv, null, null, null, dk_conv, null, k_clip_cfg, self.compute_stream);
        try self.attn.vRmsNormBwd(dv_normed, v_conv, v_inv_rms_h, dv_conv, T * H_kv, D_h, eps, self.compute_stream);
        try self.helpers.transposeHTtoTHBf16(d_sink_ht, d_sink_th_bf16, T, H_q, self.compute_stream);

        var d_k_dyn: ?*anyopaque = null;
        var d_v_dyn: ?*anyopaque = null;
        if (lw.is_local) {
            try self.attn.sconvStaticBwd(dk_conv, k_raw, lw.k_sconv_w, null, dk_raw, null, T, H_kv * D_h, K_conv, self.compute_stream);
            try self.attn.sconvStaticBwd(dv_conv, v_raw, lw.v_sconv_w, null, dv_raw, null, T, H_kv * D_h, K_conv, self.compute_stream);
        } else {
            d_k_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
            d_v_dyn = try self.arena.alloc(@as(usize, T) * H_kv * K_conv * @sizeOf(u16));
            try self.attn.sconvDynamicBwd(dk_conv, k_raw, lw.k_sconv_w, null, k_dyn, null, dk_raw, d_k_dyn, null, null, T, H_kv, D_h, K_conv, self.compute_stream);
            try self.attn.sconvDynamicBwd(dv_conv, v_raw, lw.v_sconv_w, null, v_dyn, null, dv_raw, d_v_dyn, null, null, T, H_kv, D_h, K_conv, self.compute_stream);
        }

        // 9. Q/K/V/Rel/Sink/Gate linear backward -> d_q_norm, d_k_norm, d_v_norm
        const d_q_norm = try self.arena.alloc(td_bf16);
        try self.blas.gemmBf16(T, D, H_q * D_h, 1.0, dq_raw, false, lw.wq, false, 0.0, d_q_norm, self.compute_stream);
        try self.blas.gemmBf16(T, D, H_q * D_h, 1.0, d_gate_pre_bf16, false, lw.gate_attn, false, 1.0, d_q_norm, self.compute_stream);
        try self.blas.gemmBf16(T, D, H_q * d_rel, 1.0, d_rel_raw, false, lw.wr, false, 1.0, d_q_norm, self.compute_stream);
        try self.blas.gemmBf16(T, D, H_q, 1.0, d_sink_th_bf16, false, lw.sink_proj, false, 1.0, d_q_norm, self.compute_stream);

        if (!separate_kv) {
            // Shared input norm (sliding non-loop or pass-0): accumulate dK and dV into d_q_norm
            try self.blas.gemmBf16(T, D, H_kv * D_h, 1.0, dk_raw, false, lw.wk, false, 1.0, d_q_norm, self.compute_stream);
            try self.blas.gemmBf16(T, D, H_kv * D_h, 1.0, dv_raw, false, lw.wv, false, 1.0, d_q_norm, self.compute_stream);

            const d_q_in_bf16 = try self.arena.alloc(td_bf16);
            try self.attn.rmsNormBwd(d_q_norm, q_in_bf16, q_nw, null, q_inv_rms, d_q_in_bf16, null, T, D, eps, self.compute_stream);
            const d_attn_res_f32 = try self.arena.alloc(td_f32);
            try self.moe.bf16ToFp32(d_q_in_bf16, d_attn_res_f32, @as(usize, T) * D, self.compute_stream);

            if (lw.attn_query_f32) |aq| {
                const d_h_from_attn = try self.arena.alloc(td_f32);
                try self.moe.blockAttnResBwd(block_states_f32, hidden_in_f32, aq, d_attn_res_f32, d_block_states_f32, d_h_from_attn, null, T, n_blocks, 1, D, eps, true, self.compute_stream);
                try self.helpers.addF32Inplace(d_hidden_in_accum, d_h_from_attn, @as(u64, T) * D, self.compute_stream);
            } else {
                try self.helpers.addF32Inplace(d_hidden_in_accum, d_attn_res_f32, @as(u64, T) * D, self.compute_stream);
            }
        } else {
            const d_k_norm = try self.arena.alloc(td_bf16);
            const d_v_norm = try self.arena.alloc(td_bf16);
            try self.blas.gemmBf16(T, D, H_kv * D_h, 1.0, dk_raw, false, lw.wk, false, 0.0, d_k_norm, self.compute_stream);
            try self.blas.gemmBf16(T, D, H_kv * D_h, 1.0, dv_raw, false, lw.wv, false, 0.0, d_v_norm, self.compute_stream);
            if (!lw.is_local) {
                try self.blas.gemmBf16(T, D, H_kv * K_conv, 1.0, d_k_dyn, false, lw.k_sconv_dyn_proj, false, 1.0, d_k_norm, self.compute_stream);
                try self.blas.gemmBf16(T, D, H_kv * K_conv, 1.0, d_v_dyn, false, lw.v_sconv_dyn_proj, false, 1.0, d_v_norm, self.compute_stream);
            }

            const d_q_in_bf16 = try self.arena.alloc(td_bf16);
            const d_k_in_bf16 = try self.arena.alloc(td_bf16);
            const d_v_in_bf16 = try self.arena.alloc(td_bf16);
            const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
            const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
            try self.attn.rmsNormBwd(d_q_norm, q_in_bf16, q_nw, null, q_inv_rms, d_q_in_bf16, null, T, D, eps, self.compute_stream);
            try self.attn.rmsNormBwd(d_k_norm, k_in_bf16, k_nw, null, k_inv_rms, d_k_in_bf16, null, T, D, eps, self.compute_stream);
            try self.attn.rmsNormBwd(d_v_norm, v_in_bf16, v_nw, null, v_inv_rms, d_v_in_bf16, null, T, D, eps, self.compute_stream);

            var dq_f32 = try self.arena.alloc(td_f32);
            var dk_f32 = try self.arena.alloc(td_f32);
            var dv_f32 = try self.arena.alloc(td_f32);
            try self.moe.bf16ToFp32(d_q_in_bf16, dq_f32, @as(usize, T) * D, self.compute_stream);
            try self.moe.bf16ToFp32(d_k_in_bf16, dk_f32, @as(usize, T) * D, self.compute_stream);
            try self.moe.bf16ToFp32(d_v_in_bf16, dv_f32, @as(usize, T) * D, self.compute_stream);

            if (messages_f32 != null) {
                const d_glat = try self.arena.alloc(@as(usize, T) * R * @sizeOf(f32));
                const dh0 = try self.arena.alloc(td_f32);
                const dm0 = try self.arena.alloc(td_f32);
                const dh1 = try self.arena.alloc(td_f32);
                const dm1 = try self.arena.alloc(td_f32);
                const dh2 = try self.arena.alloc(td_f32);
                const dm2 = try self.arena.alloc(td_f32);
                try self.moe.messageGateBwd(q_pre_mg, msg_slices[0], glat_bufs[0], lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, dq_f32, d_glat, dh0, dm0, T, D, R, eps, self.compute_stream);
                try self.moe.messageGateBwd(k_pre_mg, msg_slices[1], glat_bufs[1], lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, dk_f32, d_glat, dh1, dm1, T, D, R, eps, self.compute_stream);
                try self.moe.messageGateBwd(v_pre_mg, msg_slices[2], glat_bufs[2], lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, dv_f32, d_glat, dh2, dm2, T, D, R, eps, self.compute_stream);
                dq_f32 = dh0;
                dk_f32 = dh1;
                dv_f32 = dh2;
                if (d_messages_f32) |dmsgs| {
                    try self.helpers.insertQSlice(dm0, dmsgs, T, 4, 0, D, self.compute_stream);
                    try self.helpers.insertQSlice(dm1, dmsgs, T, 4, 1, D, self.compute_stream);
                    try self.helpers.insertQSlice(dm2, dmsgs, T, 4, 2, D, self.compute_stream);
                }
            }

            if (lw.attn_query_f32) |aq| {
                const d_h_from_attn = try self.arena.alloc(td_f32);
                if (lw.is_local) {
                    // Q=1 BlockAttnRes: sum dq + dk + dv
                    try self.helpers.addF32Inplace(dq_f32, dk_f32, @as(u64, T) * D, self.compute_stream);
                    try self.helpers.addF32Inplace(dq_f32, dv_f32, @as(u64, T) * D, self.compute_stream);
                    try self.moe.blockAttnResBwd(block_states_f32, hidden_in_f32, aq, dq_f32, d_block_states_f32, d_h_from_attn, null, T, n_blocks, 1, D, eps, true, self.compute_stream);
                } else {
                    const d_qkv_packed = try self.arena.alloc(@as(usize, T) * 3 * D * @sizeOf(f32));
                    try self.helpers.insertQSlice(dq_f32, d_qkv_packed, T, 3, 0, D, self.compute_stream);
                    try self.helpers.insertQSlice(dk_f32, d_qkv_packed, T, 3, 1, D, self.compute_stream);
                    try self.helpers.insertQSlice(dv_f32, d_qkv_packed, T, 3, 2, D, self.compute_stream);
                    try self.moe.blockAttnResBwd(block_states_f32, hidden_in_f32, aq, d_qkv_packed, d_block_states_f32, d_h_from_attn, null, T, n_blocks, 3, D, eps, true, self.compute_stream);
                }
                try self.helpers.addF32Inplace(d_hidden_in_accum, d_h_from_attn, @as(u64, T) * D, self.compute_stream);
            } else {
                try self.helpers.addF32Inplace(d_hidden_in_accum, dq_f32, @as(u64, T) * D, self.compute_stream);
                try self.helpers.addF32Inplace(d_hidden_in_accum, dk_f32, @as(u64, T) * D, self.compute_stream);
                try self.helpers.addF32Inplace(d_hidden_in_accum, dv_f32, @as(u64, T) * D, self.compute_stream);
            }
        }

        try self.hip_ctx.memcpyAsync(d_hidden_in_f32, d_hidden_in_accum, td_f32, .DeviceToDevice, self.compute_stream);
    }

    pub fn runSparseMoeBackward(
        self: *Inkling2Engine,
        lw: *const LayerWeights,
        x_bf16: ?*const anyopaque,
        d_out_bf16: ?*const anyopaque,
        d_x_bf16: ?*anyopaque,
        T: u32,
        saved_moe: ?*const MoeSavedAct,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const D: usize = self.cfg.hidden_size;
        const I: usize = self.cfg.intermediate_size;
        const E: usize = self.cfg.n_routed_experts;
        const K_top: usize = self.cfg.num_experts_per_tok;

        const use_saved = (saved_moe != null and saved_moe.?.valid);
        var router_logits: *anyopaque = undefined;
        var topk_idx: *anyopaque = undefined;
        var topk_w: *anyopaque = undefined;
        if (use_saved) {
            const sm = saved_moe.?;
            router_logits = sm.router_logits.?;
            topk_idx = sm.topk_idx.?;
            topk_w = sm.topk_w.?;
        } else {
            router_logits = try self.arena.alloc(@as(usize, T) * E * @sizeOf(f32));
            try self.blas.gemmBf16ToF32(T, E, D, 1.0, x_bf16, false, lw.router_w, true, 0.0, router_logits, self.compute_stream);

            topk_idx = try self.arena.alloc(@as(usize, T) * K_top * @sizeOf(i32));
            topk_w = try self.arena.alloc(@as(usize, T) * K_top * @sizeOf(f32));
            try self.moe.moeRouterTopkFwd(router_logits, lw.router_bias_f32, topk_idx, topk_w, T, E, K_top, self.cfg.route_scale, self.compute_stream);
        }

        const d_x_f32 = try self.arena.allocZeroed(@as(usize, T) * D * @sizeOf(f32), self.compute_stream);
        const d_topk_w = try self.arena.allocZeroed(@as(usize, T) * K_top * @sizeOf(f32), self.compute_stream);

        // Direct GPU-driven RDNA3 WMMA small-batch (2 <= T <= 512) quantized MoE backward:
        // Zero host syncs, zero BF16 expert dequant buffers, reads W2 ONCE via exact bilinear identity!
        if (T >= 2 and T <= 512 and D <= 4096 and I <= 2048 and E <= 512 and K_top <= 16 and (D % 16 == 0) and (I % 16 == 0)) {
            const max_m: usize = @as(usize, T) * K_top;
            const d_act_bf16 = try self.arena.alloc(max_m * I * @sizeOf(u16));
            const d_gate_up_bf16 = try self.arena.alloc(max_m * 2 * I * @sizeOf(u16));

            const fmt_i: i32 = switch (lw.expert_format) {
                .bf16 => 0,
                .nvfp4 => 1,
                .mxfp8 => 2,
            };

            var offsets: *anyopaque = undefined;
            var sorted_toks: *anyopaque = undefined;
            var sorted_kpos: *anyopaque = undefined;
            var sorted_w: *anyopaque = undefined;
            var act_bf16: *anyopaque = undefined;
            var gate_up_bf16: *anyopaque = undefined;

            if (use_saved) {
                // Skip buildMap + 19.5 GB W13 recompute — reuse exact forward act_bf16 + gate_up_bf16!
                const sm = saved_moe.?;
                offsets = sm.offsets.?;
                sorted_toks = sm.sorted_toks.?;
                sorted_kpos = sm.sorted_kpos.?;
                sorted_w = sm.sorted_w.?;
                act_bf16 = sm.act_bf16.?;
                gate_up_bf16 = sm.gate_up_bf16.?;
            } else {
                offsets = try self.arena.alloc((E + 1) * @sizeOf(i32));
                sorted_toks = try self.arena.alloc(max_m * @sizeOf(i32));
                sorted_kpos = try self.arena.alloc(max_m * @sizeOf(i32));
                sorted_w = try self.arena.alloc(max_m * @sizeOf(f32));
                act_bf16 = try self.arena.alloc(max_m * I * @sizeOf(u16));
                gate_up_bf16 = try self.arena.alloc(max_m * 2 * I * @sizeOf(u16));

                try self.helpers.moeSmallBatchBuildMap(
                    topk_idx,
                    topk_w,
                    offsets,
                    sorted_toks,
                    sorted_kpos,
                    sorted_w,
                    @intCast(T),
                    @intCast(K_top),
                    @intCast(E),
                    self.compute_stream,
                );

                // 1. Recompute gate_up + act directly from quantized W13
                try self.helpers.moeSmallBatchW13Swiglu(
                    T,
                    x_bf16,
                    lw.w13_data,
                    lw.w13_scales,
                    lw.w13_amax,
                    offsets,
                    sorted_toks,
                    act_bf16,
                    gate_up_bf16,
                    @intCast(D),
                    @intCast(I),
                    @intCast(E),
                    fmt_i,
                    2688.0,
                    self.cfg.mlp_gate_softcap,
                    self.cfg.mlp_up_softcap,
                    self.compute_stream,
                );
            }

            // 2. Fused W2 transpose -> d_act_bf16 + exact d_topk_w (reads W2 ONCE!)
            try self.helpers.moeSmallBatchBwdW2Fused(
                d_out_bf16,
                act_bf16,
                lw.w2_data,
                lw.w2_scales,
                lw.w2_amax,
                offsets,
                sorted_toks,
                sorted_kpos,
                sorted_w,
                d_act_bf16,
                d_topk_w,
                @intCast(D),
                @intCast(I),
                @intCast(E),
                @intCast(K_top),
                fmt_i,
                2688.0,
                self.compute_stream,
            );

            // 3. Single-launch SwiGLU softcap backward across all M = T * K_top rows
            try self.moe.moeSwigluSoftcapBwd(
                gate_up_bf16,
                d_act_bf16,
                d_gate_up_bf16,
                max_m,
                I,
                self.cfg.mlp_gate_softcap,
                self.cfg.mlp_up_softcap,
                self.compute_stream,
            );

            // 4. Direct quantized W13 transpose + scatter-add -> d_x_f32
            try self.helpers.moeSmallBatchBwdW13Scatter(
                d_gate_up_bf16,
                lw.w13_data,
                lw.w13_scales,
                lw.w13_amax,
                offsets,
                sorted_toks,
                d_x_f32,
                @intCast(D),
                @intCast(I),
                @intCast(E),
                fmt_i,
                2688.0,
                self.compute_stream,
            );

            // 5. Router backward -> d_router_logits -> add into d_x_f32
            const d_router_logits = try self.arena.alloc(@as(usize, T) * E * @sizeOf(f32));
            const d_router_bf16 = try self.arena.alloc(@as(usize, T) * E * @sizeOf(u16));
            const d_x_router_bf16 = try self.arena.alloc(@as(usize, T) * D * @sizeOf(u16));
            try self.moe.moeRouterTopkBwd(router_logits, topk_idx, topk_w, d_topk_w, d_router_logits, T, E, K_top, self.cfg.route_scale, self.compute_stream);
            try self.moe.fp32ToBf16(d_router_logits, d_router_bf16, @as(usize, T) * E, self.compute_stream);
            try self.blas.gemmBf16(T, D, E, 1.0, d_router_bf16, false, lw.router_w, false, 0.0, d_x_router_bf16, self.compute_stream);
            try self.helpers.addBf16ToF32(d_x_f32, d_x_router_bf16, @as(u64, T) * D, self.compute_stream);
            try self.moe.fp32ToBf16(d_x_f32, d_x_bf16, @as(usize, T) * D, self.compute_stream);
            return;
        }

        const e_chunk: usize = @min(E, 16);
        const max_m: usize = @as(usize, T) * K_top;
        const counts = try self.arena.alloc(e_chunk * @sizeOf(i32));
        const offsets = try self.arena.alloc((e_chunk + 1) * @sizeOf(i32));
        const cursors = try self.arena.alloc(e_chunk * @sizeOf(i32));
        const sorted_toks = try self.arena.alloc(max_m * @sizeOf(i32));
        const sorted_kpos = try self.arena.alloc(max_m * @sizeOf(i32));
        const sorted_w = try self.arena.alloc(max_m * @sizeOf(f32));
        const gathered = try self.arena.alloc(max_m * D * @sizeOf(u16));
        const gate_up = try self.arena.alloc(max_m * 2 * I * @sizeOf(u16));
        const act = try self.arena.alloc(max_m * I * @sizeOf(u16));
        const exp_out = try self.arena.alloc(max_m * D * @sizeOf(u16));
        const d_exp_out = try self.arena.alloc(max_m * D * @sizeOf(u16));
        const d_act = try self.arena.alloc(max_m * I * @sizeOf(u16));
        const d_gate_up = try self.arena.alloc(max_m * 2 * I * @sizeOf(u16));
        const d_gathered = try self.arena.alloc(max_m * D * @sizeOf(u16));

        var host_offsets: [17]i32 = undefined;

        var e_start: usize = 0;
        while (e_start < E) : (e_start += e_chunk) {
            const cur_chunk = @min(e_chunk, E - e_start);
            try self.moe.moeChunkBuildMap(topk_idx, topk_w, counts, offsets, cursors, sorted_toks, sorted_kpos, sorted_w, T, K_top, e_start, cur_chunk, self.compute_stream);
            try self.hip_ctx.memcpyAsync(@ptrCast(&host_offsets), offsets, (cur_chunk + 1) * @sizeOf(i32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);

            const m_chunk: usize = @intCast(host_offsets[cur_chunk]);
            if (m_chunk == 0) continue;

            try self.moe.moeGatherBf16(x_bf16, sorted_toks, gathered, m_chunk, D, self.compute_stream);

            var w13_chunk_bf16: ?*const anyopaque = rocm.hip.constPtrAdd(lw.w13_data, e_start * 2 * I * D * @sizeOf(u16));
            var w2_chunk_bf16: ?*const anyopaque = rocm.hip.constPtrAdd(lw.w2_data, e_start * D * I * @sizeOf(u16));
            const dq_mark = self.arena.mark();
            defer self.arena.resetTo(dq_mark);

            if (lw.expert_format == .nvfp4) {
                const dq_w13 = try self.arena.alloc(cur_chunk * 2 * I * D * @sizeOf(u16));
                const dq_w2 = try self.arena.alloc(cur_chunk * D * I * @sizeOf(u16));
                const w13_off = e_start * 2 * I * (D / 2);
                const w13_sc_off = e_start * 2 * I * (D / 16);
                const w2_off = e_start * D * (I / 2);
                const w2_sc_off = e_start * D * (I / 16);
                try self.moe.dequantNvfp4ToBf16(
                    rocm.hip.constPtrAdd(lw.w13_data, w13_off),
                    rocm.hip.constPtrAdd(lw.w13_scales, w13_sc_off),
                    if (lw.w13_amax != null) rocm.hip.constPtrAdd(lw.w13_amax, e_start * @sizeOf(f32)) else null,
                    2688.0,
                    dq_w13,
                    cur_chunk,
                    2 * I,
                    D,
                    self.compute_stream,
                );
                try self.moe.dequantNvfp4ToBf16(
                    rocm.hip.constPtrAdd(lw.w2_data, w2_off),
                    rocm.hip.constPtrAdd(lw.w2_scales, w2_sc_off),
                    if (lw.w2_amax != null) rocm.hip.constPtrAdd(lw.w2_amax, e_start * @sizeOf(f32)) else null,
                    2688.0,
                    dq_w2,
                    cur_chunk,
                    D,
                    I,
                    self.compute_stream,
                );
                w13_chunk_bf16 = dq_w13;
                w2_chunk_bf16 = dq_w2;
            } else if (lw.expert_format == .mxfp8) {
                const dq_w13 = try self.arena.alloc(cur_chunk * 2 * I * D * @sizeOf(u16));
                const dq_w2 = try self.arena.alloc(cur_chunk * D * I * @sizeOf(u16));
                try self.moe.dequantMxfp8ToBf16(
                    rocm.hip.constPtrAdd(lw.w13_data, e_start * 2 * I * D),
                    rocm.hip.constPtrAdd(lw.w13_scales, e_start * (2 * I) * ((D + 31) / 32)),
                    dq_w13,
                    cur_chunk,
                    2 * I,
                    D,
                    self.compute_stream,
                );
                try self.moe.dequantMxfp8ToBf16(
                    rocm.hip.constPtrAdd(lw.w2_data, e_start * D * I),
                    rocm.hip.constPtrAdd(lw.w2_scales, e_start * D * ((I + 31) / 32)),
                    dq_w2,
                    cur_chunk,
                    D,
                    I,
                    self.compute_stream,
                );
                w13_chunk_bf16 = dq_w13;
                w2_chunk_bf16 = dq_w2;
            }

            // Recompute expert forward for this chunk
            for (0..cur_chunk) |le| {
                const off0: usize = @intCast(host_offsets[le]);
                const off1: usize = @intCast(host_offsets[le + 1]);
                const m_e = off1 - off0;
                if (m_e == 0) continue;

                const x_e = rocm.hip.constPtrAdd(gathered, off0 * D * @sizeOf(u16));
                const gu_e = rocm.hip.ptrAdd(gate_up, off0 * 2 * I * @sizeOf(u16));
                const act_e = rocm.hip.ptrAdd(act, off0 * I * @sizeOf(u16));
                const out_e = rocm.hip.ptrAdd(exp_out, off0 * D * @sizeOf(u16));
                const w13_e = rocm.hip.constPtrAdd(w13_chunk_bf16, le * 2 * I * D * @sizeOf(u16));
                const w2_e = rocm.hip.constPtrAdd(w2_chunk_bf16, le * D * I * @sizeOf(u16));

                try self.blas.gemmBf16(m_e, 2 * I, D, 1.0, x_e, false, w13_e, true, 0.0, gu_e, self.compute_stream);
                try self.moe.moeSwigluSoftcapFwd(gu_e, act_e, m_e, I, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, self.compute_stream);
                try self.blas.gemmBf16(m_e, D, I, 1.0, act_e, false, w2_e, true, 0.0, out_e, self.compute_stream);
            }

            try self.moe.moeScatterAddBwd(d_out_bf16, exp_out, sorted_toks, sorted_kpos, sorted_w, d_exp_out, d_topk_w, m_chunk, D, K_top, self.compute_stream);

            // Backward through w2 -> SwiGLU -> w13
            for (0..cur_chunk) |le| {
                const off0: usize = @intCast(host_offsets[le]);
                const off1: usize = @intCast(host_offsets[le + 1]);
                const m_e = off1 - off0;
                if (m_e == 0) continue;

                const gu_e = rocm.hip.constPtrAdd(gate_up, off0 * 2 * I * @sizeOf(u16));
                const d_out_e = rocm.hip.constPtrAdd(d_exp_out, off0 * D * @sizeOf(u16));
                const d_act_e = rocm.hip.ptrAdd(d_act, off0 * I * @sizeOf(u16));
                const d_gu_e = rocm.hip.ptrAdd(d_gate_up, off0 * 2 * I * @sizeOf(u16));
                const d_x_e = rocm.hip.ptrAdd(d_gathered, off0 * D * @sizeOf(u16));
                const w13_e = rocm.hip.constPtrAdd(w13_chunk_bf16, le * 2 * I * D * @sizeOf(u16));
                const w2_e = rocm.hip.constPtrAdd(w2_chunk_bf16, le * D * I * @sizeOf(u16));

                try self.blas.gemmBf16(m_e, I, D, 1.0, d_out_e, false, w2_e, false, 0.0, d_act_e, self.compute_stream);
                try self.moe.moeSwigluSoftcapBwd(gu_e, d_act_e, d_gu_e, m_e, I, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap, self.compute_stream);
                try self.blas.gemmBf16(m_e, D, 2 * I, 1.0, d_gu_e, false, w13_e, false, 0.0, d_x_e, self.compute_stream);
            }

            try self.moe.moeGatherBwdAdd(d_gathered, sorted_toks, d_x_f32, m_chunk, D, self.compute_stream);
        }

        // Router backward -> d_router_logits -> add into d_x_f32
        const d_router_logits = try self.arena.alloc(@as(usize, T) * E * @sizeOf(f32));
        const d_router_bf16 = try self.arena.alloc(@as(usize, T) * E * @sizeOf(u16));
        const d_x_router_bf16 = try self.arena.alloc(@as(usize, T) * D * @sizeOf(u16));
        try self.moe.moeRouterTopkBwd(router_logits, topk_idx, topk_w, d_topk_w, d_router_logits, T, E, K_top, self.cfg.route_scale, self.compute_stream);
        try self.moe.fp32ToBf16(d_router_logits, d_router_bf16, @as(usize, T) * E, self.compute_stream);
        try self.blas.gemmBf16(T, D, E, 1.0, d_router_bf16, false, lw.router_w, false, 0.0, d_x_router_bf16, self.compute_stream);
        try self.helpers.addBf16ToF32(d_x_f32, d_x_router_bf16, @as(u64, T) * D, self.compute_stream);
        try self.moe.fp32ToBf16(d_x_f32, d_x_bf16, @as(usize, T) * D, self.compute_stream);
    }

    /// Full Inkling-2-Mini / Varloop Forward + Backward pass with 3-tier async activation checkpointing
    /// (`rocm.TierCache`), chunked Softcap-30 LM head (CE or Tinker RL losses), and exact `dP [K, D]`
    /// gradient accumulation into `soft_prompt.grad_f32`!
    pub fn forwardBackwardLongSeq(
        self: *Inkling2Engine,
        tokens: []const u32,
        targets: []const i32,
        weights_opt: ?[]const f32,
        loss_type: LossFnType,
        rl_inputs: ?RlLossInputs,
        soft_prompt: ?*SoftPromptState,
        active_passes_opt: ?u32,
        skip_backward: bool,
        chunk_size_override: ?u32,
    ) !ForwardBackwardResult {
        return long_seq_train.forwardBackwardLongSeq(self, tokens, targets, weights_opt, loss_type, rl_inputs, soft_prompt, active_passes_opt, skip_backward, chunk_size_override);
    }

    pub fn forwardBackward(
        self: *Inkling2Engine,
        tokens: []const u32,
        targets: []const i32,
        weights_opt: ?[]const f32,
        loss_type: LossFnType,
        rl_inputs: ?RlLossInputs,
        soft_prompt: ?*SoftPromptState,
        active_passes_opt: ?u32,
    ) !ForwardBackwardResult {
        return self.forwardBackwardEx(tokens, targets, weights_opt, loss_type, rl_inputs, soft_prompt, active_passes_opt, false);
    }

    pub fn forwardBackwardEx(
        self: *Inkling2Engine,
        tokens: []const u32,
        targets: []const i32,
        weights_opt: ?[]const f32,
        loss_type: LossFnType,
        rl_inputs: ?RlLossInputs,
        soft_prompt: ?*SoftPromptState,
        active_passes_opt: ?u32,
        skip_backward: bool,
    ) !ForwardBackwardResult {
        if (tokens.len == 0 or targets.len != tokens.len) return error.InvalidInputLength;
        const passes = self.cfg.loop_config.clampPasses(active_passes_opt);
        const D: u32 = self.cfg.hidden_size;
        const V: u32 = self.cfg.unpadded_vocab_size;
        const K_sp: u32 = if (soft_prompt) |sp| sp.num_tokens else 0;
        const pinned_prefix_len: u32 = if (soft_prompt) |sp| sp.pinnedPrefixLen() else 0;
        const T_tok: u32 = @intCast(tokens.len);
        const T_total: u32 = K_sp + T_tok;
        if (T_total > 1536) {
            return self.forwardBackwardLongSeq(tokens, targets, weights_opt, loss_type, rl_inputs, soft_prompt, active_passes_opt, skip_backward, null);
        }
        const core_start = self.cfg.loop_config.core_start;
        const core_end = self.cfg.loop_config.core_end;
        const core_len = self.cfg.loop_config.coreLayerCount();
        const n_visits = self.cfg.numLayerVisits(passes);

        self.arena.reset();

        // 1. CPU AVX2 embed gather directly into HIP pinned staging buffer -> async H2D
        const embed_bytes = @as(usize, T_total) * D * @sizeOf(u16);
        const pinned_bf16 = try self.ensurePinnedEmbedBuffer(embed_bytes);
        if (soft_prompt) |sp| {
            self.embed.gatherWithSoftPromptToBf16(sp.host_params_f32, K_sp, tokens, pinned_bf16, true, 4);
        } else {
            self.embed.gatherToBf16(tokens, pinned_bf16, true, 4);
        }

        const td_f32: usize = @as(usize, T_total) * D * @sizeOf(f32);
        const hidden_bf16 = try self.arena.alloc(@as(usize, T_total) * D * @sizeOf(u16));
        try self.hip_ctx.memcpyAsync(hidden_bf16, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
        // Splice live GPU FP32 soft prompt params directly into [0..K) so GPU-only updates are always reflected
        if (soft_prompt) |sp| {
            if (K_sp > 0) {
                try self.helpers.spliceSoftPromptBf16(sp.params_f32, hidden_bf16, @as(u64, K_sp) * D, self.compute_stream);
            }
        }

        var cur_h = try self.arena.alloc(td_f32);
        try self.moe.bf16ToFp32(hidden_bf16, cur_h, @as(usize, T_total) * D, self.compute_stream);

        // Max Block AttnRes summaries <= 12
        const max_blocks: u32 = 12;
        const ckpt_slot_bytes: usize = td_f32;
        const tier_cache: ?*rocm.TierCache = if (!skip_backward)
            try self.ensureTierCache(ckpt_slot_bytes, n_visits + passes + 4)
        else
            null;
        const tc_off_before: usize = if (tier_cache) |tc| tc.stats.bytes_offloaded else 0;
        const tc_pre_before: usize = if (tier_cache) |tc| tc.stats.bytes_prefetched else 0;

        // Track block_states on GPU for forward + checkpoint metadata per visit
        const VisitMeta = struct {
            phys_layer: u32,
            pass_idx: u32,
            n_blocks_in: u32,
            has_messages: bool,
            prev_n_blocks: u32,
            prev_blocks_start: u32,
            ckpt_h_slot: usize,
        };
        const visit_metas = try self.allocator.alloc(VisitMeta, if (skip_backward) 0 else n_visits);
        defer self.allocator.free(visit_metas);

        // Store block states buffer (max_blocks slots) & per-pass snapshots for cross-pass backward
        const block_buf_a = try self.arena.alloc(@as(usize, T_total) * max_blocks * D * @sizeOf(f32));
        const block_buf_b = try self.arena.alloc(@as(usize, T_total) * max_blocks * D * @sizeOf(f32));
        var cur_blocks = block_buf_a;
        var alt_blocks = block_buf_b;
        var cur_n_blocks: u32 = 0;

        var next_h = try self.arena.alloc(td_f32);
        const pre_loop_h = try self.arena.alloc(td_f32);
        const pre_loop_blocks = try self.arena.alloc(@as(usize, T_total) * max_blocks * D * @sizeOf(f32));
        var pre_loop_n_blocks: u32 = 0;

        // Per-pass saved end states `(prev_h, prev_blocks)` for loop passes `0 .. passes - 1`
        const pass_end_h = try self.allocator.alloc(?*anyopaque, passes);
        defer self.allocator.free(pass_end_h);
        const pass_end_blocks = try self.allocator.alloc(?*anyopaque, passes);
        defer self.allocator.free(pass_end_blocks);
        const pass_end_n_blocks = try self.allocator.alloc(u32, passes);
        defer self.allocator.free(pass_end_n_blocks);
        for (0..passes) |p| {
            pass_end_h[p] = try self.arena.alloc(td_f32);
            pass_end_blocks[p] = try self.arena.alloc(@as(usize, T_total) * max_blocks * D * @sizeOf(f32));
            pass_end_n_blocks[p] = 0;
        }

        // Also keep exact per-visit block_states snapshots in GPU arena for micro/medium or recomputable checkpoints
        const visit_blocks_saved = try self.allocator.alloc(?*anyopaque, if (skip_backward) 0 else n_visits);
        defer self.allocator.free(visit_blocks_saved);

        // Decide whether full per-visit forward activations fit inside the already-preallocated VRAM arena
        // (ZERO extra hipMalloc / ZERO extra peak VRAM; eliminates entire 48-visit forward recompute in backward!).
        const can_save_acts: bool = blk_sa: {
            if (skip_backward) break :blk_sa false;
            const I_moe: usize = self.cfg.intermediate_size;
            const E_moe: usize = self.cfg.n_routed_experts;
            const K_top: usize = self.cfg.num_experts_per_tok;
            if (T_total < 16 or T_total > 512 or D > 4096 or I_moe > 2048 or E_moe > 512 or K_top > 16 or (D % 16 != 0) or (I_moe % 16 != 0)) {
                break :blk_sa false;
            }
            const t_sz: usize = T_total;
            const td_b: usize = t_sz * D * @sizeOf(u16);
            const r_sz: usize = self.cfg.loop_config.gate_rank;
            const d_rel_sz: usize = self.cfg.d_rel;
            const k_conv_sz: usize = self.cfg.sconv_kernel_size;
            const max_m: usize = t_sz * K_top;
            const moe_per_visit: usize = t_sz * E_moe * @sizeOf(f32) +
                max_m * (3 * @sizeOf(i32) + 2 * @sizeOf(f32) + 3 * I_moe * @sizeOf(u16)) +
                (E_moe + 1) * @sizeOf(i32);
            var est: usize = 0;
            var sim_nb: u32 = 0;
            // Prelude
            var sl: u32 = 0;
            while (sl < core_start) : (sl += 1) {
                const lw_s = &self.weights.layers[sl];
                const hq_s: usize = self.cfg.numHeads(sl);
                const hkv_s: usize = self.cfg.numKvHeads(sl);
                const dh_s: usize = self.cfg.headDim(sl);
                est += @as(usize, sim_nb) * td_f32 + moe_per_visit + 16384;
                est += 3 * td_b + td_f32 + 2 * t_sz * @sizeOf(f32);
                est += 4 * t_sz * hq_s * dh_s * @sizeOf(u16) + 4 * t_sz * hkv_s * dh_s * @sizeOf(u16);
                est += 2 * t_sz * hq_s * d_rel_sz * @sizeOf(u16) + 2 * hq_s * t_sz * @sizeOf(f32) + t_sz * hkv_s * @sizeOf(f32);
                if (!lw_s.is_local) {
                    est += 2 * td_b + 2 * t_sz * @sizeOf(f32) + 2 * t_sz * hkv_s * dh_s * @sizeOf(u16) + 2 * t_sz * hkv_s * k_conv_sz * @sizeOf(u16);
                }
                if (self.cfg.isBlockBoundary(sl)) sim_nb += 1;
            }
            const pre_nb = sim_nb;
            // Loop core
            var sp: u32 = 0;
            while (sp < passes) : (sp += 1) {
                sim_nb = pre_nb;
                const has_m = (sp > 0);
                var scl: u32 = 0;
                while (scl < core_len) : (scl += 1) {
                    const pl = core_start + scl;
                    const lw_s = &self.weights.layers[pl];
                    const hq_s: usize = self.cfg.numHeads(pl);
                    const hkv_s: usize = self.cfg.numKvHeads(pl);
                    const dh_s: usize = self.cfg.headDim(pl);
                    est += @as(usize, sim_nb) * td_f32 + moe_per_visit + 16384;
                    est += 3 * td_b + td_f32 + 2 * t_sz * @sizeOf(f32);
                    est += 4 * t_sz * hq_s * dh_s * @sizeOf(u16) + 4 * t_sz * hkv_s * dh_s * @sizeOf(u16);
                    est += 2 * t_sz * hq_s * d_rel_sz * @sizeOf(u16) + 2 * hq_s * t_sz * @sizeOf(f32) + t_sz * hkv_s * @sizeOf(f32);
                    if (!lw_s.is_local or has_m) {
                        est += 2 * td_b + 2 * t_sz * @sizeOf(f32);
                    }
                    if (!lw_s.is_local) {
                        est += 2 * t_sz * hkv_s * dh_s * @sizeOf(u16) + 2 * t_sz * hkv_s * k_conv_sz * @sizeOf(u16);
                    }
                    if (has_m) {
                        est += (if (lw_s.is_local) @as(usize, 2) else @as(usize, 4)) * td_f32 + 4 * t_sz * r_sz * @sizeOf(f32);
                    }
                    if (self.cfg.isBlockBoundary(pl)) sim_nb += 1;
                }
            }
            // Coda
            sl = core_end;
            while (sl < self.cfg.num_hidden_layers) : (sl += 1) {
                const lw_s = &self.weights.layers[sl];
                const hq_s: usize = self.cfg.numHeads(sl);
                const hkv_s: usize = self.cfg.numKvHeads(sl);
                const dh_s: usize = self.cfg.headDim(sl);
                est += @as(usize, sim_nb) * td_f32 + moe_per_visit + 16384;
                est += 3 * td_b + td_f32 + 2 * t_sz * @sizeOf(f32);
                est += 4 * t_sz * hq_s * dh_s * @sizeOf(u16) + 4 * t_sz * hkv_s * dh_s * @sizeOf(u16);
                est += 2 * t_sz * hq_s * d_rel_sz * @sizeOf(u16) + 2 * hq_s * t_sz * @sizeOf(f32) + t_sz * hkv_s * @sizeOf(f32);
                if (!lw_s.is_local) {
                    est += 2 * td_b + 2 * t_sz * @sizeOf(f32) + 2 * t_sz * hkv_s * dh_s * @sizeOf(u16) + 2 * t_sz * hkv_s * k_conv_sz * @sizeOf(u16);
                }
                if (self.cfg.isBlockBoundary(sl)) sim_nb += 1;
            }
            const chunk_t_est: usize = @min(T_tok, 1024);
            const lm_head_peak: usize = chunk_t_est * V * (@sizeOf(f32) + @sizeOf(u16));
            const bwd_peak: usize = 5 * @as(usize, max_blocks) * td_f32 + 12 * td_f32 + 3 * max_m * I_moe * @sizeOf(u16) + 16 * 1024 * 1024;
            est += @max(lm_head_peak, bwd_peak) + 8 * td_f32;
            break :blk_sa (est <= self.arena.freeBytes());
        };

        const visit_saved_acts = try self.allocator.alloc(LayerSavedAct, if (can_save_acts) n_visits else 0);
        defer self.allocator.free(visit_saved_acts);
        for (visit_saved_acts) |*sa| sa.* = .{};

        var visit_cursor: usize = 0;

        // --- FORWARD: Prelude [0 .. core_start) ---
        var l: u32 = 0;
        while (l < core_start) : (l += 1) {
            if (!skip_backward) {
                try tier_cache.?.offloadAsync(visit_cursor, cur_h, self.compute_stream);
                visit_blocks_saved[visit_cursor] = if (cur_n_blocks > 0) blk: {
                    const b = try self.arena.alloc(@as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32));
                    try self.hip_ctx.memcpyAsync(b, cur_blocks, @as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                    break :blk b;
                } else null;
                visit_metas[visit_cursor] = .{
                    .phys_layer = l,
                    .pass_idx = 0,
                    .n_blocks_in = cur_n_blocks,
                    .has_messages = false,
                    .prev_n_blocks = 0,
                    .prev_blocks_start = 0,
                    .ckpt_h_slot = visit_cursor,
                };
            }

            const sa_ptr: ?*LayerSavedAct = if (can_save_acts) &visit_saved_acts[visit_cursor] else null;
            try self.runLayerForward(l, 0, T_total, 0, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, null, false, null, sa_ptr);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, T_total, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
            visit_cursor += 1;
        }

        // Save pre-loop states
        try self.hip_ctx.memcpyAsync(pre_loop_h, cur_h, td_f32, .DeviceToDevice, self.compute_stream);
        pre_loop_n_blocks = cur_n_blocks;
        if (pre_loop_n_blocks > 0) {
            try self.hip_ctx.memcpyAsync(pre_loop_blocks, cur_blocks, @as(usize, T_total) * pre_loop_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
        }

        // --- FORWARD: Loop Core [core_start .. core_end) x passes ---
        const msg_buf = try self.arena.alloc(@as(usize, T_total) * 4 * D * @sizeOf(f32));
        var pass_idx: u32 = 0;
        while (pass_idx < passes) : (pass_idx += 1) {
            var prev_loop_slice: ?*anyopaque = null;
            var prev_loop_slice_n: u32 = 0;
            var prev_blocks_start: u32 = 0;
            if (pass_idx > 0) {
                const prev_total_b = pass_end_n_blocks[pass_idx - 1];
                // Skip pre_loop blocks + 1 block appended by core_start boundary (per reference_modeling_inkling2_loop.py:1443)
                prev_blocks_start = @min(pre_loop_n_blocks + 1, prev_total_b);
                prev_loop_slice_n = prev_total_b - prev_blocks_start;
                if (prev_loop_slice_n > 0) {
                    prev_loop_slice = try self.arena.alloc(@as(usize, T_total) * prev_loop_slice_n * D * @sizeOf(f32));
                    try self.helpers.sliceBlockStates(pass_end_blocks[pass_idx - 1], prev_loop_slice, T_total, prev_total_b, prev_blocks_start, prev_loop_slice_n, D, self.compute_stream);
                }
                // Restart from pre-loop state
                try self.hip_ctx.memcpyAsync(cur_h, pre_loop_h, td_f32, .DeviceToDevice, self.compute_stream);
                cur_n_blocks = pre_loop_n_blocks;
                if (cur_n_blocks > 0) {
                    try self.hip_ctx.memcpyAsync(cur_blocks, pre_loop_blocks, @as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                }
            }

            var cl: u32 = 0;
            while (cl < core_len) : (cl += 1) {
                const phys_l = core_start + cl;
                if (!skip_backward) {
                    try tier_cache.?.offloadAsync(visit_cursor, cur_h, self.compute_stream);
                    visit_blocks_saved[visit_cursor] = if (cur_n_blocks > 0) blk: {
                        const b = try self.arena.alloc(@as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32));
                        try self.hip_ctx.memcpyAsync(b, cur_blocks, @as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                        break :blk b;
                    } else null;
                    visit_metas[visit_cursor] = .{
                        .phys_layer = phys_l,
                        .pass_idx = pass_idx,
                        .n_blocks_in = cur_n_blocks,
                        .has_messages = pass_idx > 0,
                        .prev_n_blocks = prev_loop_slice_n,
                        .prev_blocks_start = prev_blocks_start,
                        .ckpt_h_slot = visit_cursor,
                    };
                }

                var maybe_msgs: ?*const anyopaque = null;
                if (pass_idx > 0) {
                    const q_ptr = rocm.hip.constPtrAdd(self.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                    try self.moe.blockAttnResFwd(prev_loop_slice, pass_end_h[pass_idx - 1], q_ptr, msg_buf, T_total, prev_loop_slice_n, 4, D, self.cfg.rms_norm_eps, self.compute_stream);
                    maybe_msgs = msg_buf;
                }

                const sa_ptr: ?*LayerSavedAct = if (can_save_acts) &visit_saved_acts[visit_cursor] else null;
                try self.runLayerForward(phys_l, pass_idx, T_total, 0, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, maybe_msgs, null, next_h, null, false, null, sa_ptr);
                if (self.cfg.isBlockBoundary(phys_l)) {
                    try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, T_total, cur_n_blocks, D, self.compute_stream);
                    std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                    cur_n_blocks += 1;
                }
                std.mem.swap(*anyopaque, &cur_h, &next_h);
                visit_cursor += 1;
            }

            // Record pass end states (needed for next loop pass, and for backward)
            if (!skip_backward or pass_idx + 1 < passes) {
                try self.hip_ctx.memcpyAsync(pass_end_h[pass_idx], cur_h, td_f32, .DeviceToDevice, self.compute_stream);
                pass_end_n_blocks[pass_idx] = cur_n_blocks;
                if (cur_n_blocks > 0) {
                    try self.hip_ctx.memcpyAsync(pass_end_blocks[pass_idx], cur_blocks, @as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                }
            }
        }

        // --- FORWARD: Coda [core_end .. num_hidden_layers) ---
        l = core_end;
        while (l < self.cfg.num_hidden_layers) : (l += 1) {
            if (!skip_backward) {
                try tier_cache.?.offloadAsync(visit_cursor, cur_h, self.compute_stream);
                visit_blocks_saved[visit_cursor] = if (cur_n_blocks > 0) blk: {
                    const b = try self.arena.alloc(@as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32));
                    try self.hip_ctx.memcpyAsync(b, cur_blocks, @as(usize, T_total) * cur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                    break :blk b;
                } else null;
                visit_metas[visit_cursor] = .{
                    .phys_layer = l,
                    .pass_idx = passes - 1,
                    .n_blocks_in = cur_n_blocks,
                    .has_messages = false,
                    .prev_n_blocks = 0,
                    .prev_blocks_start = 0,
                    .ckpt_h_slot = visit_cursor,
                };
            }

            const sa_ptr: ?*LayerSavedAct = if (can_save_acts) &visit_saved_acts[visit_cursor] else null;
            try self.runLayerForward(l, passes - 1, T_total, 0, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, null, false, null, sa_ptr);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, T_total, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
            visit_cursor += 1;
        }

        // --- Final BlockAttnRes + Final RMSNorm ---
        const pre_final_h: *anyopaque = if (skip_backward) cur_h else blk: {
            const b = try self.arena.alloc(td_f32);
            try self.hip_ctx.memcpyAsync(b, cur_h, td_f32, .DeviceToDevice, self.compute_stream);
            break :blk b;
        };
        const final_res_f32 = try self.arena.alloc(td_f32);
        try self.moe.blockAttnResFwd(cur_blocks, pre_final_h, self.weights.final_query_f32, final_res_f32, T_total, cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream);

        const final_in_bf16 = try self.arena.alloc(@as(usize, T_total) * D * @sizeOf(u16));
        const final_norm_bf16 = try self.arena.alloc(@as(usize, T_total) * D * @sizeOf(u16));
        const final_inv_rms: ?*anyopaque = if (!skip_backward) try self.arena.alloc(@as(usize, T_total) * @sizeOf(f32)) else null;
        try self.moe.fp32ToBf16(final_res_f32, final_in_bf16, @as(usize, T_total) * D, self.compute_stream);
        try self.attn.rmsNormFwd(final_in_bf16, self.weights.final_norm_w, null, final_norm_bf16, final_inv_rms, T_total, D, self.cfg.rms_norm_eps, self.compute_stream);

        // --- Chunked Softcap-30 LM Head + Loss + optional d_final_norm ---
        const d_final_norm_bf16: ?*anyopaque = if (!skip_backward) try self.arena.allocZeroed(@as(usize, T_total) * D * @sizeOf(u16), self.compute_stream) else null;
        const head_mark = self.arena.mark();

        // Upload targets & weights for token slice `[K_sp .. K_sp + T_tok)`
        const tgt_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(i32));
        try self.hip_ctx.memcpyAsync(tgt_gpu, @ptrCast(targets.ptr), @as(usize, T_tok) * @sizeOf(i32), .HostToDevice, self.compute_stream);

        const host_w = try self.allocator.alloc(f32, T_tok);
        defer self.allocator.free(host_w);
        var w_sum: f64 = 0.0;
        for (0..T_tok) |i| {
            const wi: f32 = if (weights_opt) |ws| ws[i] else if (targets[i] >= 0) 1.0 else 0.0;
            host_w[i] = wi;
            if (targets[i] >= 0) w_sum += wi;
        }
        const do_norm_ce: bool = if (rl_inputs) |rl| rl.normalize_ce_weights else true;
        const inv_w_sum: f32 = if (do_norm_ce and w_sum > 0.0) @floatCast(1.0 / w_sum) else 1.0;
        const w_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
        try self.hip_ctx.memcpyAsync(w_gpu, @ptrCast(host_w.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, self.compute_stream);

        const logp_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
        const nll_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
        const chunk_t_max: u32 = @min(T_tok, 1024);
        const logits_chunk = try self.arena.alloc(@as(usize, chunk_t_max) * V * @sizeOf(f32));
        const d_logits_bf16: ?*anyopaque = if (!skip_backward) try self.arena.alloc(@as(usize, chunk_t_max) * V * @sizeOf(u16)) else null;

        var total_loss: f32 = 0.0;
        const tok_norm_base = rocm.hip.constPtrAdd(final_norm_bf16, @as(usize, K_sp) * D * @sizeOf(u16));
        const tok_dnorm_base = if (d_final_norm_bf16) |dfn| rocm.hip.ptrAdd(dfn, @as(usize, K_sp) * D * @sizeOf(u16)) else null;

        if (loss_type == .cross_entropy) {
            var c_start: u32 = 0;
            while (c_start < T_tok) : (c_start += chunk_t_max) {
                const ct = @min(chunk_t_max, T_tok - c_start);
                const h_c = rocm.hip.constPtrAdd(tok_norm_base, @as(usize, c_start) * D * @sizeOf(u16));
                const tgt_c = rocm.hip.constPtrAdd(tgt_gpu, @as(usize, c_start) * @sizeOf(i32));
                const w_c = rocm.hip.constPtrAdd(w_gpu, @as(usize, c_start) * @sizeOf(f32));
                const lp_c = rocm.hip.ptrAdd(logp_gpu, @as(usize, c_start) * @sizeOf(f32));
                const nll_c = rocm.hip.ptrAdd(nll_gpu, @as(usize, c_start) * @sizeOf(f32));

                try self.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, self.weights.lm_head_w, true, 0.0, logits_chunk, self.compute_stream);
                try self.moe.softcapCrossEntropyFused(logits_chunk, tgt_c, w_c, lp_c, nll_c, logits_chunk, ct, V, self.cfg.final_logit_softcapping, inv_w_sum, self.compute_stream);
                if (!skip_backward) {
                    const dh_c = rocm.hip.ptrAdd(tok_dnorm_base, @as(usize, c_start) * D * @sizeOf(u16));
                    try self.moe.fp32ToBf16(logits_chunk, d_logits_bf16, @as(usize, ct) * V, self.compute_stream);
                    try self.blas.gemmBf16(ct, D, V, 1.0, d_logits_bf16, false, self.weights.lm_head_w, false, 0.0, dh_c, self.compute_stream);
                }
            }
            const host_nll = try self.allocator.alloc(f32, T_tok);
            defer self.allocator.free(host_nll);
            try self.hip_ctx.memcpyAsync(@ptrCast(host_nll.ptr), nll_gpu, @as(usize, T_tok) * @sizeOf(f32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            var nll_sum: f64 = 0.0;
            for (0..T_tok) |i| {
                if (targets[i] >= 0) nll_sum += @as(f64, host_nll[i]);
            }
            total_loss = @floatCast(nll_sum * @as(f64, inv_w_sum));
        } else {
            // RL Loss path (`importance_sampling`, `ppo`, `dr_grpo`, `cispo`, `dro`):
            // Pass 1: chunked softcapLogprobsFwd -> logp_gpu + lse_gpu
            const lse_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
            var c_start: u32 = 0;
            while (c_start < T_tok) : (c_start += chunk_t_max) {
                const ct = @min(chunk_t_max, T_tok - c_start);
                const h_c = rocm.hip.constPtrAdd(tok_norm_base, @as(usize, c_start) * D * @sizeOf(u16));
                const tgt_c = rocm.hip.constPtrAdd(tgt_gpu, @as(usize, c_start) * @sizeOf(i32));
                const lp_c = rocm.hip.ptrAdd(logp_gpu, @as(usize, c_start) * @sizeOf(f32));
                const lse_c = rocm.hip.ptrAdd(lse_gpu, @as(usize, c_start) * @sizeOf(f32));
                try self.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, self.weights.lm_head_w, true, 0.0, logits_chunk, self.compute_stream);
                try self.moe.softcapLogprobsFwd(logits_chunk, tgt_c, lp_c, lse_c, ct, V, self.cfg.final_logit_softcapping, self.compute_stream);
            }

            const rl = rl_inputs orelse RlLossInputs{};
            const old_lp_gpu: ?*anyopaque = if (rl.old_logprobs) |olp| blk: {
                const b = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                try self.hip_ctx.memcpyAsync(b, @ptrCast(olp.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, self.compute_stream);
                break :blk b;
            } else logp_gpu;
            const ref_lp_gpu: ?*anyopaque = if (rl.ref_logprobs) |rlp| blk: {
                const b = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                try self.hip_ctx.memcpyAsync(b, @ptrCast(rlp.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, self.compute_stream);
                break :blk b;
            } else null;
            const adv_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
            if (rl.advantages) |adv| {
                try self.hip_ctx.memcpyAsync(adv_gpu, @ptrCast(adv.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, self.compute_stream);
            } else {
                const ones = try self.allocator.alloc(f32, T_tok);
                defer self.allocator.free(ones);
                @memset(ones, 1.0);
                try self.hip_ctx.memcpyAsync(adv_gpu, @ptrCast(ones.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, self.compute_stream);
            }

            const d_logp_gpu = try self.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
            const scalar_loss_gpu = try self.arena.alloc(256);
            try self.moe.tinkerRlLossFwdBwd(logp_gpu, old_lp_gpu, ref_lp_gpu, adv_gpu, w_gpu, nll_gpu, d_logp_gpu, scalar_loss_gpu, T_tok, .{
                .loss_type = loss_type,
                .inv_norm = inv_w_sum,
                .clip_low_bound = rl.clip_low,
                .clip_high_bound = rl.clip_high,
                .kl_beta = rl.kl_beta,
            }, self.compute_stream);
            try self.hip_ctx.memcpyAsync(@ptrCast(&total_loss), scalar_loss_gpu, @sizeOf(f32), .DeviceToHost, self.compute_stream);

            // Pass 2: chunked softcapLogprobsBwd -> d_final_norm_bf16 (only needed when backward runs)
            if (!skip_backward) {
                c_start = 0;
                while (c_start < T_tok) : (c_start += chunk_t_max) {
                    const ct = @min(chunk_t_max, T_tok - c_start);
                    const h_c = rocm.hip.constPtrAdd(tok_norm_base, @as(usize, c_start) * D * @sizeOf(u16));
                    const dh_c = rocm.hip.ptrAdd(tok_dnorm_base, @as(usize, c_start) * D * @sizeOf(u16));
                    const tgt_c = rocm.hip.constPtrAdd(tgt_gpu, @as(usize, c_start) * @sizeOf(i32));
                    const lse_c = rocm.hip.constPtrAdd(lse_gpu, @as(usize, c_start) * @sizeOf(f32));
                    const dlp_c = rocm.hip.constPtrAdd(d_logp_gpu, @as(usize, c_start) * @sizeOf(f32));
                    try self.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, self.weights.lm_head_w, true, 0.0, logits_chunk, self.compute_stream);
                    try self.moe.softcapLogprobsBwd(logits_chunk, lse_c, tgt_c, dlp_c, logits_chunk, ct, V, self.cfg.final_logit_softcapping, self.compute_stream);
                    try self.moe.fp32ToBf16(logits_chunk, d_logits_bf16, @as(usize, ct) * V, self.compute_stream);
                    try self.blas.gemmBf16(ct, D, V, 1.0, d_logits_bf16, false, self.weights.lm_head_w, false, 0.0, dh_c, self.compute_stream);
                }
            }
        }

        // Download per-token logprobs, then reclaim LM-head scratch before backward
        const host_logprobs = try self.allocator.alloc(f32, T_tok);
        errdefer self.allocator.free(host_logprobs);
        try self.hip_ctx.memcpyAsync(@ptrCast(host_logprobs.ptr), logp_gpu, @as(usize, T_tok) * @sizeOf(f32), .DeviceToHost, self.compute_stream);
        try self.hip_ctx.streamSynchronize(self.compute_stream);
        self.arena.resetTo(head_mark);

        if (skip_backward) {
            return .{
                .allocator = self.allocator,
                .loss = total_loss,
                .logprobs = host_logprobs,
                .grad_norm = 0.0,
                .num_tokens = T_tok,
                .active_passes = passes,
                .tier_cache_bytes_offloaded = 0,
                .tier_cache_bytes_prefetched = 0,
            };
        }

        // --- REVERSE-MODE BACKWARD THROUGH LAYERS ---
        const d_final_in_bf16 = try self.arena.alloc(@as(usize, T_total) * D * @sizeOf(u16));
        try self.attn.rmsNormBwd(d_final_norm_bf16.?, final_in_bf16, self.weights.final_norm_w, null, final_inv_rms.?, d_final_in_bf16, null, T_total, D, self.cfg.rms_norm_eps, self.compute_stream);
        const d_final_res_f32 = try self.arena.alloc(td_f32);
        try self.moe.bf16ToFp32(d_final_in_bf16, d_final_res_f32, @as(usize, T_total) * D, self.compute_stream);

        var d_cur_h = try self.arena.alloc(td_f32);
        const d_cur_blocks = try self.arena.allocZeroed(@as(usize, T_total) * max_blocks * D * @sizeOf(f32), self.compute_stream);
        try self.moe.blockAttnResBwd(cur_blocks, pre_final_h, self.weights.final_query_f32, d_final_res_f32, d_cur_blocks, d_cur_h, null, T_total, cur_n_blocks, 1, D, self.cfg.rms_norm_eps, false, self.compute_stream);

        // Gradient buffers for cross-pass loop states
        const d_pre_loop_h = try self.arena.allocZeroed(td_f32, self.compute_stream);
        const d_pre_loop_blocks = try self.arena.allocZeroed(@as(usize, T_total) * max_blocks * D * @sizeOf(f32), self.compute_stream);
        const d_prev_pass_h = try self.arena.allocZeroed(td_f32, self.compute_stream);
        const d_prev_pass_blocks = try self.arena.allocZeroed(@as(usize, T_total) * max_blocks * D * @sizeOf(f32), self.compute_stream);
        const d_msg_buf = try self.arena.alloc(@as(usize, T_total) * 4 * D * @sizeOf(f32));
        const prefetched_h: [2]*anyopaque = .{
            try self.arena.alloc(td_f32),
            try self.arena.alloc(td_f32),
        };
        var d_next_h = try self.arena.alloc(td_f32);

        // Double-buffered TierCache prefetch: issue first slot before loop so H2D overlaps with backward!
        if (n_visits > 0) {
            try tier_cache.?.prefetchAsync(visit_metas[n_visits - 1].ckpt_h_slot, prefetched_h[(n_visits - 1) & 1], self.compute_stream);
        }

        // Walk all visits in reverse order (`n_visits - 1` down to `0`)
        var vi: usize = n_visits;
        while (vi > 0) {
            vi -= 1;
            const step_mark = self.arena.mark();
            defer self.arena.resetTo(step_mark);
            const vm = visit_metas[vi];
            const phys_l = vm.phys_layer;
            const is_boundary = self.cfg.isBlockBoundary(phys_l);

            // Wait for current visit's checkpoint H2D, then immediately overlap prefetch of visit `vi - 1`!
            const cur_prefetched_h = prefetched_h[vi & 1];
            try tier_cache.?.waitReady(vm.ckpt_h_slot, self.compute_stream);
            if (vi > 0) {
                try tier_cache.?.prefetchAsync(visit_metas[vi - 1].ckpt_h_slot, prefetched_h[(vi - 1) & 1], self.compute_stream);
            }

            // If this layer appended `hidden_in` to block_states after forward, extract that boundary grad
            var d_boundary_h: ?*anyopaque = null;
            if (is_boundary) {
                const n_after = vm.n_blocks_in + 1;
                d_boundary_h = try self.arena.alloc(td_f32);
                try self.helpers.sliceBlockStates(d_cur_blocks, d_boundary_h, T_total, n_after, vm.n_blocks_in, 1, D, self.compute_stream);
                // Compact d_cur_blocks from `n_after` back to `vm.n_blocks_in`
                if (vm.n_blocks_in > 0) {
                    const tmp_b = try self.arena.alloc(@as(usize, T_total) * vm.n_blocks_in * D * @sizeOf(f32));
                    try self.helpers.sliceBlockStates(d_cur_blocks, tmp_b, T_total, n_after, 0, vm.n_blocks_in, D, self.compute_stream);
                    try self.hip_ctx.memcpyAsync(d_cur_blocks, tmp_b, @as(usize, T_total) * vm.n_blocks_in * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                }
            }

            // Recompute cross-pass messages if pass_idx > 0
            var maybe_msgs: ?*const anyopaque = null;
            var maybe_prev_slice: ?*anyopaque = null;
            if (vm.has_messages) {
                const cl = phys_l - core_start;
                const prev_total_b = pass_end_n_blocks[vm.pass_idx - 1];
                if (vm.prev_n_blocks > 0) {
                    maybe_prev_slice = try self.arena.alloc(@as(usize, T_total) * vm.prev_n_blocks * D * @sizeOf(f32));
                    try self.helpers.sliceBlockStates(pass_end_blocks[vm.pass_idx - 1], maybe_prev_slice, T_total, prev_total_b, vm.prev_blocks_start, vm.prev_n_blocks, D, self.compute_stream);
                }
                const q_ptr = rocm.hip.constPtrAdd(self.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                try self.moe.blockAttnResFwd(maybe_prev_slice, pass_end_h[vm.pass_idx - 1], q_ptr, msg_buf, T_total, vm.prev_n_blocks, 4, D, self.cfg.rms_norm_eps, self.compute_stream);
                maybe_msgs = msg_buf;
            }

            const saved_ptr: ?*const LayerSavedAct = if (can_save_acts) &visit_saved_acts[vi] else null;
            try self.runLayerBackward(
                phys_l,
                T_total,
                pinned_prefix_len,
                cur_prefetched_h,
                visit_blocks_saved[vi],
                vm.n_blocks_in,
                maybe_msgs,
                d_cur_h,
                d_next_h,
                d_cur_blocks,
                if (vm.has_messages) d_msg_buf else null,
                saved_ptr,
            );

            if (d_boundary_h) |dbh| {
                try self.helpers.addF32Inplace(d_next_h, dbh, @as(u64, T_total) * D, self.compute_stream);
            }

            // Backprop cross-pass message grads into `d_prev_pass_h` and `d_prev_pass_blocks`
            if (vm.has_messages) {
                const cl = phys_l - core_start;
                const prev_total_b = pass_end_n_blocks[vm.pass_idx - 1];
                const q_ptr = rocm.hip.constPtrAdd(self.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                const d_prev_h_contrib = try self.arena.alloc(td_f32);
                const d_prev_slice_contrib = if (vm.prev_n_blocks > 0)
                    try self.arena.allocZeroed(@as(usize, T_total) * vm.prev_n_blocks * D * @sizeOf(f32), self.compute_stream)
                else
                    null;
                try self.moe.blockAttnResBwd(
                    maybe_prev_slice,
                    pass_end_h[vm.pass_idx - 1],
                    q_ptr,
                    d_msg_buf,
                    d_prev_slice_contrib,
                    d_prev_h_contrib,
                    null,
                    T_total,
                    vm.prev_n_blocks,
                    4,
                    D,
                    self.cfg.rms_norm_eps,
                    false,
                    self.compute_stream,
                );
                try self.helpers.addF32Inplace(d_prev_pass_h, d_prev_h_contrib, @as(u64, T_total) * D, self.compute_stream);
                if (d_prev_slice_contrib) |dpsc| {
                    try self.helpers.addBlockSliceGrad(dpsc, d_prev_pass_blocks, T_total, prev_total_b, vm.prev_blocks_start, vm.prev_n_blocks, D, self.compute_stream);
                }
            }

            // Handle loop pass boundary transitions in reverse
            if (self.cfg.isLoopLayer(phys_l) and phys_l == core_start) {
                // Finished backward through pass `vm.pass_idx` -> accumulate into pre_loop grads!
                try self.helpers.addF32Inplace(d_pre_loop_h, d_next_h, @as(u64, T_total) * D, self.compute_stream);
                if (pre_loop_n_blocks > 0) {
                    try self.helpers.addF32Inplace(d_pre_loop_blocks, d_cur_blocks, @as(u64, T_total) * pre_loop_n_blocks * D, self.compute_stream);
                }
                if (vm.pass_idx > 0) {
                    // Hand off accumulated cross-pass grads to pass `vm.pass_idx - 1`
                    const prev_total_b = pass_end_n_blocks[vm.pass_idx - 1];
                    try self.hip_ctx.memcpyAsync(d_cur_h, d_prev_pass_h, td_f32, .DeviceToDevice, self.compute_stream);
                    try self.hip_ctx.memsetAsync(d_prev_pass_h, 0, td_f32, self.compute_stream);
                    if (prev_total_b > 0) {
                        try self.hip_ctx.memcpyAsync(d_cur_blocks, d_prev_pass_blocks, @as(usize, T_total) * prev_total_b * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                        try self.hip_ctx.memsetAsync(d_prev_pass_blocks, 0, @as(usize, T_total) * prev_total_b * D * @sizeOf(f32), self.compute_stream);
                    }
                } else {
                    // Exiting loop core back into Prelude: load total accumulated pre_loop grads!
                    try self.hip_ctx.memcpyAsync(d_cur_h, d_pre_loop_h, td_f32, .DeviceToDevice, self.compute_stream);
                    if (pre_loop_n_blocks > 0) {
                        try self.hip_ctx.memcpyAsync(d_cur_blocks, d_pre_loop_blocks, @as(usize, T_total) * pre_loop_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                    }
                }
            } else {
                std.mem.swap(*anyopaque, &d_cur_h, &d_next_h);
            }
        }

        // Accumulate exact FP32 soft-prompt gradient `d_cur_h[0..K_sp, :]` into `soft_prompt.grad_f32`!
        var grad_norm: f32 = 0.0;
        if (soft_prompt) |sp| {
            if (K_sp > 0) {
                try self.helpers.addF32Inplace(sp.grad_f32, d_cur_h, @as(u64, K_sp) * D, self.compute_stream);
                grad_norm = try sp.computeGradNormL2(self.compute_stream);
            }
        }
        try self.hip_ctx.streamSynchronize(self.compute_stream);

        return .{
            .allocator = self.allocator,
            .loss = total_loss,
            .logprobs = host_logprobs,
            .grad_norm = grad_norm,
            .num_tokens = T_tok,
            .active_passes = passes,
            .tier_cache_bytes_offloaded = tier_cache.?.stats.bytes_offloaded - tc_off_before,
            .tier_cache_bytes_prefetched = tier_cache.?.stats.bytes_prefetched - tc_pre_before,
        };
    }

    /// Update active soft prompt `P [K, D]` on GPU using AdamW (ELM) or Muon (CSPD) and clear `dP`.
    pub fn optimStep(
        self: *Inkling2Engine,
        soft_prompt: *SoftPromptState,
        lr_override: ?f32,
        optimizer_override: ?config.OptimizerType,
    ) !OptimStepResult {
        const opt = optimizer_override orelse soft_prompt.cfg.optimizer;
        const lr = lr_override orelse soft_prompt.cfg.learning_rate;
        const grad_norm = try soft_prompt.computeGradNormL2(self.compute_stream);
        soft_prompt.step += 1;

        switch (opt) {
            .adamw => {
                try self.moe.adamwStep(
                    soft_prompt.params_f32,
                    soft_prompt.grad_f32,
                    soft_prompt.opt_m_f32,
                    soft_prompt.opt_v_f32,
                    self.norm_sq_gpu,
                    soft_prompt.numElements(),
                    .{
                        .lr = lr,
                        .beta1 = soft_prompt.cfg.adam_beta1,
                        .beta2 = soft_prompt.cfg.adam_beta2,
                        .eps = soft_prompt.cfg.adam_eps,
                        .weight_decay = soft_prompt.cfg.weight_decay,
                        .max_grad_norm = soft_prompt.cfg.grad_clip_norm,
                        .step = soft_prompt.step,
                    },
                    self.compute_stream,
                );
            },
            .muon => {
                const K = soft_prompt.num_tokens;
                const D = soft_prompt.hidden_size;
                if (self.muon_scratch == null or self.muon_scratch.?.k_cap < K or self.muon_scratch.?.d_cap < D) {
                    if (self.muon_scratch) |*old| old.deinit(&self.hip_ctx);
                    self.muon_scratch = try kernels_moe.MuonScratch.init(&self.hip_ctx, @max(K, 32), D);
                }
                try self.moe.muonStep(
                    soft_prompt.params_f32,
                    soft_prompt.grad_f32,
                    soft_prompt.opt_m_f32,
                    &self.muon_scratch.?,
                    K,
                    D,
                    .{
                        .lr = lr,
                        .momentum = soft_prompt.cfg.muon_momentum,
                        .weight_decay = soft_prompt.cfg.weight_decay,
                        .nesterov = true,
                        .ns_steps = soft_prompt.cfg.muon_ns_steps,
                    },
                    self.compute_stream,
                );
            },
        }

        try soft_prompt.zeroGrad(self.compute_stream);
        try soft_prompt.downloadToHost(null, self.compute_stream);

        var p_sq: f64 = 0.0;
        for (soft_prompt.host_params_f32) |v| p_sq += @as(f64, v) * @as(f64, v);

        return .{
            .step = soft_prompt.step,
            .grad_norm = grad_norm,
            .param_norm = @floatCast(@sqrt(p_sq)),
            .optimizer = opt,
        };
    }

    /// Run full autoregressive sampling (`prefill` + `decode`) with Hybrid KV Cache, optional Soft Prompt,
    /// `varloop` dynamic passes / shared-KV mode, and optional **LoopCD** (`hidden` or `logits`)!
    pub fn sample(
        self: *Inkling2Engine,
        prompt_tokens: []const u32,
        params: SamplingParams,
        soft_prompt: ?*const SoftPromptState,
        external_kv: ?*HybridKvCache,
    ) !SampleResult {
        try self.cfg.validateLoopOverride(params.num_passes, params.loop_share_cache, params.loopcd, false);

        const passes = self.cfg.loop_config.clampPasses(params.num_passes);
        const K_sp: u32 = if (soft_prompt) |sp| sp.num_tokens else 0;
        const pin_len: u32 = if (soft_prompt) |sp| sp.pinnedPrefixLen() else 0;
        const max_seq: u32 = K_sp + @as(u32, @intCast(prompt_tokens.len)) + params.max_tokens + 4;
        const share_kv = params.loop_share_cache orelse self.cfg.loop_config.loop_share_cache;

        var owned_kv: ?HybridKvCache = null;
        defer if (owned_kv) |*kvc| {
            self.prefix_cache.invalidateTier0();
            self.hip_ctx.streamSynchronize(self.compute_stream) catch {};
            self.invalidateDecodeGraph();
            kvc.deinit();
        };

        const kv_cache: *HybridKvCache = if (external_kv) |ext| ext else if (max_seq <= 4096) blk: {
            const need_alloc = if (self.cached_kv) |*kvc|
                !(kvc.active_passes == passes and kvc.loop_share_cache == share_kv and kvc.max_seq_len >= max_seq and kvc.pinned_prefix_len == pin_len)
            else
                true;
            if (need_alloc) {
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                self.invalidateDecodeGraph();
                self.prefix_cache.invalidateTier0();
                if (self.dspark) |ds| ds.invalidateSync();
                if (self.cached_kv) |*old| {
                    old.deinit();
                    self.cached_kv = null;
                }
                const alloc_max_seq: u32 = @max(max_seq, 512);
                self.cached_kv = try HybridKvCache.initWithPinned(self.allocator, &self.hip_ctx, self.cfg, alloc_max_seq, passes, share_kv, pin_len);
            }
            break :blk &self.cached_kv.?;
        } else blk: {
            // Release cached_kv (~300 MiB) and invalidate Tier-0 VRAM tracking BEFORE allocating
            // `owned_kv`: (1) avoids duplicate VRAM pressure on desktop GPUs when crossing 4K+,
            // and (2) ensures `findBestPrefix` restores from Tier-1 DDR4 into the fresh `owned_kv`
            // instead of treating the empty `owned_kv` as a Tier-0 VRAM hit!
            if (self.cached_kv) |*old| {
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                self.invalidateDecodeGraph();
                self.prefix_cache.invalidateTier0();
                if (max_seq > 32768) {
                    if (self.dspark) |ds| ds.invalidateSync();
                }
                old.deinit();
                self.cached_kv = null;
            } else {
                self.prefix_cache.invalidateTier0();
            }
            owned_kv = try HybridKvCache.initWithPinned(self.allocator, &self.hip_ctx, self.cfg, max_seq, passes, share_kv, pin_len);
            break :blk &owned_kv.?;
        };
        kv_cache.pinned_prefix_len = pin_len;

        // 3-Tier Multi-Turn Prefix KV Cache Lookup (Tier-0 VRAM -> Tier-1 Pinned DDR4 -> Tier-2 SSD)
        // Supports both base model (`soft_prompt == null`) and ELM/CSPD soft prompts by keying
        // `soft_prompt_hash` on `(id, num_tokens, step, weights)` and prefixing `K_sp` sentinel
        // IDs (`0xFFFF_0000 + i`) so physical KV positions `[0..K_sp + T)` match 1:1.
        const use_prefix_cache = params.enable_prefix_cache and (external_kv == null) and !params.loopcd.enabled;
        const sp_hash: u64 = if (soft_prompt) |sp| blk_sph: {
            var h = std.hash.Wyhash.init(0x50F7_9A01_C59D_0001);
            h.update(sp.id);
            h.update(std.mem.asBytes(&sp.num_tokens));
            h.update(std.mem.asBytes(&sp.step));
            h.update(std.mem.sliceAsBytes(sp.host_params_f32));
            const v = h.final();
            break :blk_sph if (v == 0) 1 else v;
        } else 0;
        const prefix_key = prefix_cache_mod.PrefixKvCache.MatchKey{
            .passes = passes,
            .loop_share_cache = share_kv,
            .pinned_prefix_len = pin_len,
            .soft_prompt_hash = sp_hash,
        };
        var kv_hit_len: u32 = 0;
        var prompt_cache_hit: u32 = 0;
        if (use_prefix_cache and prompt_tokens.len > 1) {
            const lookup_buf: ?[]u32 = if (K_sp > 0) blk_lb: {
                const buf = try self.allocator.alloc(u32, @as(usize, K_sp) + prompt_tokens.len);
                for (0..K_sp) |si| buf[si] = 0xFFFF_0000 +% @as(u32, @intCast(si));
                @memcpy(buf[K_sp..], prompt_tokens);
                break :blk_lb buf;
            } else null;
            defer if (lookup_buf) |lb| self.allocator.free(lb);
            const lookup_seq: []const u32 = lookup_buf orelse prompt_tokens;

            const lookup = self.prefix_cache.findBestPrefix(prefix_key, lookup_seq, kv_cache.max_seq_len);
            if (lookup.hit_tokens >= K_sp and lookup.hit_tokens > 0) {
                kv_hit_len = try self.prefix_cache.restorePrefix(lookup, kv_cache, self.compute_stream);
                if (kv_hit_len >= K_sp) {
                    prompt_cache_hit = kv_hit_len - K_sp;
                } else {
                    kv_hit_len = 0;
                    prompt_cache_hit = 0;
                    self.prefix_cache.invalidateTier0();
                    try kv_cache.reset(self.compute_stream);
                }
            } else {
                self.prefix_cache.stats.misses += 1;
                try kv_cache.reset(self.compute_stream);
            }
        } else {
            if (external_kv == null) self.prefix_cache.invalidateTier0();
            try kv_cache.reset(self.compute_stream);
        }
        if (params.prefill_cache_hit_out) |out_hit| out_hit.* = prompt_cache_hit;

        const V: usize = self.cfg.unpadded_vocab_size;
        const prefill_len: u32 = K_sp + @as(u32, @intCast(prompt_tokens.len));
        const can_gpu_base = (prefill_len > 0) and
            !(params.loopcd.enabled and params.loopcd.mode == .logits) and
            (self.cfg.hidden_size <= 4096) and
            ((params.temperature <= 1e-6) or (params.top_p >= 1.0 - 1e-6 and params.top_k == 0));

        const need_host_logits = !can_gpu_base or (params.grammar != null);
        const logits_expert: []f32 = if (!need_host_logits) &.{} else try self.allocator.alloc(f32, V);
        defer if (need_host_logits) self.allocator.free(logits_expert);
        const logits_amateur: []f32 = if (!need_host_logits) &.{} else try self.allocator.alloc(f32, V);
        defer if (need_host_logits) self.allocator.free(logits_amateur);

        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(self.allocator);
        var out_logprobs: std.ArrayList(f32) = .empty;
        errdefer out_logprobs.deinit(self.allocator);

        var prng = std.Random.DefaultPrng.init(params.seed);
        const rng = prng.random();

        // Prefill `[soft_prompt, prompt_tokens[prompt_cache_hit..]]` at `pos_offset = prompt_cache_hit`
        var loopcd_applied = false;
        var gpu_pick: SamplePick = .{ .token = 0, .logprob = 0.0 };
        var step_use_gpu = can_gpu_base and (params.grammar == null or !params.grammar.?.active);
        const inv_temp_bits: u32 = if (params.temperature > 1e-6) @bitCast(@as(f32, 1.0 / params.temperature)) else 0;

        // Check lossless DSpark speculative decoding eligibility
        const dspark_eligible = params.enable_speculative and
            (self.dspark != null) and
            (passes == 3) and
            (soft_prompt == null) and
            !params.loopcd.enabled and
            (params.temperature <= 1e-6) and
            (params.max_tokens > 1) and
            (max_seq <= self.dspark.?.cfg.max_seq_len) and
            (self.cfg.hidden_size == self.dspark.?.cfg.hidden_size) and
            (self.weights.lm_head_w != null) and
            (prompt_cache_hit == 0 or self.dspark.?.hasSyncedPrefix(prompt_tokens, prompt_cache_hit));

        if (!dspark_eligible) {
            if (self.dspark) |ds| ds.invalidateSync();
        }

        if (prefill_len > kv_hit_len) {
            const step_seed0: u64 = if (inv_temp_bits != 0) splitmix64Host(params.seed) else 0;
            const suffix_tokens = prompt_tokens[prompt_cache_hit..];
            const prefill_chunk_max: usize = 1024;

            if (suffix_tokens.len > prefill_chunk_max) {
                // Chunked long-context prefill (supports 32K / 64K / 128K prompts inside existing 1.5 GiB arena!)
                const sp_prefix_offset: u32 = if (kv_hit_len == 0) K_sp else 0;
                var c_off: usize = 0;
                while (c_off < suffix_tokens.len) {
                    const is_first = (c_off == 0);
                    const max_toks = if (is_first and sp_prefix_offset < prefill_chunk_max) prefill_chunk_max - sp_prefix_offset else prefill_chunk_max;
                    const c_len = @min(max_toks, suffix_tokens.len - c_off);
                    const c_end = c_off + c_len;
                    const is_last = (c_end == suffix_tokens.len);
                    const chunk_pos_off: u32 = kv_hit_len + (if (is_first) 0 else sp_prefix_offset) + @as(u32, @intCast(c_off));

                    var prefill_hooks: SpecVerifyHooks = undefined;
                    if (dspark_eligible) {
                        const ds = self.dspark.?;
                        prefill_hooks = .{
                            .dspark = ds,
                            .taps_gpu = try ds.ensureTapsBuffer(@intCast(c_len)),
                            .record_sconv_trace = false,
                            .verify_picks_out = null,
                        };
                        self.active_spec_hooks = &prefill_hooks;
                    }
                    defer self.active_spec_hooks = null;

                    const chunk_loopcd = try self.runInferenceStep(
                        suffix_tokens[c_off..c_end],
                        if (is_first and kv_hit_len == 0) soft_prompt else null,
                        chunk_pos_off,
                        passes,
                        pin_len,
                        params.loopcd,
                        kv_cache,
                        if (is_last) logits_expert else &.{},
                        if (is_last) logits_amateur else &.{},
                        if (is_last and step_use_gpu) &gpu_pick else null,
                        .{ .inv_temp_bits = inv_temp_bits, .step_seed = step_seed0 },
                        null,
                    );
                    if (is_last) loopcd_applied = chunk_loopcd;
                    self.active_spec_hooks = null;
                    kv_cache.seq_len = chunk_pos_off + @as(u32, @intCast(c_len)) + (if (is_first) sp_prefix_offset else 0);

                    if (dspark_eligible) {
                        const ds = self.dspark.?;
                        try ds.commitTargetTaps(prefill_hooks.taps_gpu, chunk_pos_off, @intCast(c_len), &self.blas, self.compute_stream);
                        try ds.recordSyncedTokens(chunk_pos_off, suffix_tokens[c_off..c_end]);
                    }
                    c_off = c_end;
                }
                kv_cache.seq_len = prefill_len;
            } else {
                var prefill_hooks: SpecVerifyHooks = undefined;
                if (dspark_eligible) {
                    const ds = self.dspark.?;
                    prefill_hooks = .{
                        .dspark = ds,
                        .taps_gpu = try ds.ensureTapsBuffer(@intCast(suffix_tokens.len)),
                        .record_sconv_trace = false,
                        .verify_picks_out = null,
                    };
                    self.active_spec_hooks = &prefill_hooks;
                }
                defer self.active_spec_hooks = null;

                loopcd_applied = try self.runInferenceStep(
                    suffix_tokens,
                    if (kv_hit_len == 0) soft_prompt else null,
                    kv_hit_len,
                    passes,
                    pin_len,
                    params.loopcd,
                    kv_cache,
                    logits_expert,
                    logits_amateur,
                    if (step_use_gpu) &gpu_pick else null,
                    .{ .inv_temp_bits = inv_temp_bits, .step_seed = step_seed0 },
                    null,
                );
                self.active_spec_hooks = null;
                kv_cache.seq_len = prefill_len;

                if (dspark_eligible) {
                    const ds = self.dspark.?;
                    try ds.commitTargetTaps(prefill_hooks.taps_gpu, kv_hit_len, @intCast(suffix_tokens.len), &self.blas, self.compute_stream);
                    try ds.recordSyncedTokens(kv_hit_len, suffix_tokens);
                }
            }
        }

        // Autoregressive / Lossless DSpark Speculative decode loop
        // (with live `on_token` callback + dynamic Thinking->Grammar handoff!)
        var gen: u32 = 0;
        var fed_gen_tokens: usize = 0;

        if (dspark_eligible and params.max_tokens > 0) {
            const ds = self.dspark.?;
            // 1. Emit the first prefill-sampled token (`pick0`)
            if (!step_use_gpu) {
                if (params.grammar) |gm| gm.maskLogits(logits_expert);
            }
            var last_pick = if (step_use_gpu) gpu_pick else applyLoopCDAndSample(logits_expert, logits_amateur, params, loopcd_applied, rng);
            try out_tokens.append(self.allocator, last_pick.token);
            try out_logprobs.append(self.allocator, last_pick.logprob);
            if (params.on_token) |cb| cb(params.on_token_ctx.?, last_pick.token);
            if (params.grammar) |gm| gm.advance(last_pick.token);
            gen = 1;

            var stopped = isStopToken(last_pick.token, self.cfg.eos_token_id, params.stop_token_id, params.extra_stop_tokens);

            // 2. Speculative block loop (`block_size = 8`, `gamma = 7`) while grammar is inactive
            const anchor_embed_host = try self.allocator.alloc(u16, self.cfg.hidden_size);
            defer self.allocator.free(anchor_embed_host);
            const steps_start = ds.stats.steps;
            const acc_start = ds.stats.accepted_draft_tokens;
            const emit_start = ds.stats.emitted_tokens;
            var propose_ns: i128 = 0;
            var verify_ns: i128 = 0;

            const verify_gamma = @min(ds.cfg.verify_gamma, ds.cfg.block_size - 1);
            const verify_t = verify_gamma + 1;

            while (!stopped and gen < params.max_tokens and
                (params.grammar == null or !params.grammar.?.active) and
                (params.max_tokens - gen >= 2) and
                (kv_cache.seq_len + verify_t <= kv_cache.max_seq_len) and
                (kv_cache.seq_len + verify_t <= ds.cfg.max_seq_len))
            {
                const t_p0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
                const pos0 = kv_cache.seq_len;
                const single_anchor = [_]u32{last_pick.token};
                self.embed.gatherToBf16(&single_anchor, anchor_embed_host, true, 1);

                const draft_7 = try ds.proposeBlock(
                    anchor_embed_host,
                    last_pick.token,
                    pos0,
                    self.weights.lm_head_w.?,
                    &self.blas,
                    self.compute_stream,
                );
                const t_p1 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
                propose_ns += t_p0.durationTo(t_p1).nanoseconds;
                var verify_toks: [8]u32 = undefined;
                verify_toks[0] = last_pick.token;
                for (0..verify_gamma) |k| verify_toks[k + 1] = draft_7[k];

                try ds.ensureRollbackBuffers(kv_cache);
                // SWA ring backup is only needed once we wrap past sliding_window_size;
                // ShortConv state snapshot (`dspark_sconv_save_all`) runs inline as Node 0 inside the verify HIP Graph!
                if (pos0 + verify_t > ds.cfg.sliding_window_size) {
                    for (ds.swa_bak_slots) |sb| {
                        const slot = &kv_cache.kv_slots[sb.slot_idx];
                        var a0 = slot.k_gpu.?;
                        var a1 = slot.v_gpu.?;
                        var a2 = sb.k_bak;
                        var a3 = sb.v_bak;
                        var a4 = pos0;
                        var a5: u32 = 0;
                        var a6 = verify_t;
                        var a7 = slot.capacity;
                        var a8 = sb.stride;
                        var a9: u32 = 0;
                        var swa_params = [_]?*anyopaque{
                            @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4),
                            @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9),
                        };
                        const total = @as(u64, verify_t) * sb.stride;
                        try self.hip_ctx.launchKernel(ds.fn_swa_ring_backup_restore, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, self.compute_stream, &swa_params);
                    }
                }

                var verify_picks: [8]dspark_mod.VerifyPick = undefined;
                var vhooks = SpecVerifyHooks{
                    .dspark = ds,
                    .taps_gpu = try ds.ensureTapsBuffer(verify_t),
                    .record_sconv_trace = true,
                    .verify_picks_out = &verify_picks,
                };
                self.active_spec_hooks = &vhooks;
                defer self.active_spec_hooks = null;

                _ = try self.runInferenceStep(
                    verify_toks[0..verify_t],
                    null,
                    pos0,
                    passes,
                    pin_len,
                    params.loopcd,
                    kv_cache,
                    logits_expert,
                    logits_amateur,
                    null,
                    .{},
                    null,
                );
                self.active_spec_hooks = null;
                const t_v1 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
                verify_ns += t_p1.durationTo(t_v1).nanoseconds;

                // Lossless exact greedy verification: accept drafts while `verify_picks[j].token == draft_7[j]`,
                // then emit exact target bonus token `verify_picks[a]`.
                var accepted_drafts: u32 = 0;
                var emitted: u32 = 0;
                var grammar_activated = false;
                for (0..verify_t) |j| {
                    const vp = verify_picks[j];
                    try out_tokens.append(self.allocator, vp.token);
                    try out_logprobs.append(self.allocator, vp.logprob);
                    if (params.on_token) |cb| cb(params.on_token_ctx.?, vp.token);
                    if (params.grammar) |gm| {
                        gm.advance(vp.token);
                        if (gm.active) grammar_activated = true;
                    }
                    last_pick = .{ .token = vp.token, .logprob = vp.logprob };
                    emitted += 1;
                    gen += 1;

                    if (isStopToken(vp.token, self.cfg.eos_token_id, params.stop_token_id, params.extra_stop_tokens)) {
                        stopped = true;
                        break;
                    }
                    if (gen >= params.max_tokens) {
                        stopped = true;
                        break;
                    }
                    if (grammar_activated) break;

                    if (j < verify_gamma and vp.token == draft_7[j]) {
                        accepted_drafts += 1;
                    } else {
                        break;
                    }
                }

                // Exact rollback of target ShortConv + SWA ring + KV to `pos0 + emitted`
                const commit_len: u32 = emitted;
                try ds.rollbackToCommitLen(kv_cache, pos0, verify_t, commit_len, self.compute_stream);
                kv_cache.seq_len = pos0 + commit_len;
                fed_gen_tokens += commit_len;

                try ds.commitTargetTaps(vhooks.taps_gpu, pos0, commit_len, &self.blas, self.compute_stream);
                try ds.recordSyncedTokens(pos0, verify_toks[0..commit_len]);

                ds.stats.steps += 1;
                ds.stats.proposed_tokens += verify_gamma;
                ds.stats.accepted_draft_tokens += accepted_drafts;
                ds.stats.emitted_tokens += emitted;
            }
            const d_steps = ds.stats.steps - steps_start;
            if (d_steps > 0) {
                const d_acc = ds.stats.accepted_draft_tokens - acc_start;
                const d_emit = ds.stats.emitted_tokens - emit_start;
                const avg_tok = @as(f64, @floatFromInt(d_emit)) / @as(f64, @floatFromInt(d_steps));
                const avg_p_ms = (@as(f64, @floatFromInt(propose_ns)) / 1.0e6) / @as(f64, @floatFromInt(d_steps));
                const avg_v_ms = (@as(f64, @floatFromInt(verify_ns)) / 1.0e6) / @as(f64, @floatFromInt(d_steps));
                std.log.info("[DSpark] gamma={d} steps={d} acc={d}/{d} avg_tok/step={d:.2} propose={d:.2}ms verify={d:.2}ms", .{
                    verify_gamma, d_steps, d_acc, d_steps * verify_gamma, avg_tok, avg_p_ms, avg_v_ms,
                });
            }

            // 3. Tail fallback if we exited speculative loop early (grammar activated, <2 tokens left, or near max_seq)
            if (!stopped and gen < params.max_tokens) {
                ds.invalidateSync();
                // Feed `last_pick.token` first to obtain logits for next token
                step_use_gpu = can_gpu_base and (params.grammar == null or !params.grammar.?.active);
                const single0 = [_]u32{last_pick.token};
                loopcd_applied = try self.runInferenceStep(
                    &single0,
                    null,
                    kv_cache.seq_len,
                    passes,
                    pin_len,
                    params.loopcd,
                    kv_cache,
                    logits_expert,
                    logits_amateur,
                    if (step_use_gpu) &gpu_pick else null,
                    .{},
                    null,
                );
                kv_cache.seq_len += 1;
                fed_gen_tokens += 1;

                while (gen < params.max_tokens) : (gen += 1) {
                    if (!step_use_gpu) {
                        if (params.grammar) |gm| gm.maskLogits(logits_expert);
                    }
                    const pick = if (step_use_gpu) gpu_pick else applyLoopCDAndSample(logits_expert, logits_amateur, params, loopcd_applied, rng);
                    try out_tokens.append(self.allocator, pick.token);
                    try out_logprobs.append(self.allocator, pick.logprob);
                    if (params.on_token) |cb| cb(params.on_token_ctx.?, pick.token);
                    if (params.grammar) |gm| gm.advance(pick.token);
                    if (isStopToken(pick.token, self.cfg.eos_token_id, params.stop_token_id, params.extra_stop_tokens)) break;
                    if (gen + 1 >= params.max_tokens) break;

                    step_use_gpu = can_gpu_base and (params.grammar == null or !params.grammar.?.active);
                    const single = [_]u32{pick.token};
                    loopcd_applied = try self.runInferenceStep(
                        &single,
                        null,
                        kv_cache.seq_len,
                        passes,
                        pin_len,
                        params.loopcd,
                        kv_cache,
                        logits_expert,
                        logits_amateur,
                        if (step_use_gpu) &gpu_pick else null,
                        .{},
                        null,
                    );
                    kv_cache.seq_len += 1;
                    fed_gen_tokens += 1;
                }
            }
        } else {
            while (gen < params.max_tokens) : (gen += 1) {
                if (!step_use_gpu) {
                    if (params.grammar) |gm| {
                        gm.maskLogits(logits_expert);
                    }
                }
                const pick = if (step_use_gpu) gpu_pick else applyLoopCDAndSample(logits_expert, logits_amateur, params, loopcd_applied, rng);
                try out_tokens.append(self.allocator, pick.token);
                try out_logprobs.append(self.allocator, pick.logprob);

                if (params.on_token) |cb| {
                    cb(params.on_token_ctx.?, pick.token);
                }

                if (params.grammar) |gm| {
                    gm.advance(pick.token);
                }

                if (isStopToken(pick.token, self.cfg.eos_token_id, params.stop_token_id, params.extra_stop_tokens)) break;
                if (gen + 1 >= params.max_tokens) break;

                step_use_gpu = can_gpu_base and (params.grammar == null or !params.grammar.?.active);
                const single = [_]u32{pick.token};
                const step_seed_next: u64 = if (inv_temp_bits != 0)
                    splitmix64Host(params.seed ^ (@as(u64, gen + 1) *% 0x9E3779B97F4A7C15))
                else
                    0;
                loopcd_applied = try self.runInferenceStep(
                    &single,
                    null,
                    kv_cache.seq_len,
                    passes,
                    pin_len,
                    params.loopcd,
                    kv_cache,
                    logits_expert,
                    logits_amateur,
                    if (step_use_gpu) &gpu_pick else null,
                    .{ .inv_temp_bits = inv_temp_bits, .step_seed = step_seed_next },
                    null,
                );
                kv_cache.seq_len += 1;
                fed_gen_tokens += 1;
            }
        }

        // Update 3-tier prefix cache with exact KV tokens (`[sp_sentinels] ++ prompt ++ out_tokens[0..fed_gen_tokens]`).
        // Supports both `cached_kv` (Tier-0 + Tier-1) and `owned_kv` up to 16K (Tier-1 DDR4; Tier-0 cleared on `owned_kv.deinit()`).
        const total_kv_fed: usize = @as(usize, K_sp) + prompt_tokens.len + fed_gen_tokens;
        const can_snapshot_kv = (owned_kv == null) or (kv_cache.seq_len <= 16384);
        if (use_prefix_cache and can_snapshot_kv and kv_cache.seq_len == total_kv_fed) {
            const full_seq = try self.allocator.alloc(u32, total_kv_fed);
            defer self.allocator.free(full_seq);
            for (0..K_sp) |si| full_seq[si] = 0xFFFF_0000 +% @as(u32, @intCast(si));
            @memcpy(full_seq[K_sp .. K_sp + prompt_tokens.len], prompt_tokens);
            if (fed_gen_tokens > 0) {
                @memcpy(full_seq[K_sp + prompt_tokens.len ..], out_tokens.items[0..fed_gen_tokens]);
            }
            self.prefix_cache.recordTier0(prefix_key, full_seq) catch {};
            self.prefix_cache.saveSnapshot(prefix_key, full_seq, kv_cache, self.compute_stream) catch {};
        }

        return .{
            .allocator = self.allocator,
            .tokens = try out_tokens.toOwnedSlice(self.allocator),
            .logprobs = try out_logprobs.toOwnedSlice(self.allocator),
            .active_passes = passes,
            .loop_share_cache = share_kv,
            .loopcd_applied = loopcd_applied,
            .prompt_cache_hit_tokens = prompt_cache_hit,
        };
    }

    /// Sample a group of `num_samples` completions from a shared prompt (e.g., GRPO/RL rollouts).
    /// Sequence `i` uses deterministic seed `params.seed +% @as(u64, @intCast(i)) *% 1009`.
    /// Uses shared-prefix prefill (prefills prompt ONCE, snapshots GPU SConv states + prefill logits,
    /// and decodes all `G` rollouts via the GPU-stochastic HIP Graph!) when eligible.
    /// Caller owns the returned slice (`self.allocator.free(res)`) and must call `.deinit()` on each element.
    pub fn sampleGroup(
        self: *Inkling2Engine,
        prompt_tokens: []const u32,
        params: SamplingParams,
        num_samples: usize,
        soft_prompt: ?*const SoftPromptState,
    ) ![]SampleResult {
        const n = @max(num_samples, 1);
        const results = try self.allocator.alloc(SampleResult, n);
        var built: usize = 0;
        errdefer {
            for (results[0..built]) |*r| r.deinit();
            self.allocator.free(results);
        }

        try self.cfg.validateLoopOverride(params.num_passes, params.loop_share_cache, params.loopcd, false);
        const passes = self.cfg.loop_config.clampPasses(params.num_passes);
        const share_kv = params.loop_share_cache orelse self.cfg.loop_config.loop_share_cache;
        const K_sp: u32 = if (soft_prompt) |sp| sp.num_tokens else 0;
        const pin_len: u32 = if (soft_prompt) |sp| sp.pinnedPrefixLen() else 0;
        const prefill_len: u32 = K_sp + @as(u32, @intCast(prompt_tokens.len));
        const max_seq: u32 = prefill_len + params.max_tokens + 4;

        const use_gpu_sample = (prefill_len > 0) and
            (params.grammar == null) and
            !(params.loopcd.enabled and params.loopcd.mode == .logits) and
            (self.cfg.hidden_size <= 4096) and
            ((params.temperature <= 1e-6) or (params.top_p >= 1.0 - 1e-6 and params.top_k == 0));
        const no_swa_wrap = (self.cfg.sliding_window_size == 0) or (prefill_len + params.max_tokens <= self.cfg.sliding_window_size);
        const can_share_prefix = (n > 1) and use_gpu_sample and no_swa_wrap and (params.max_tokens > 0);
        if (can_share_prefix) {
            self.prefix_cache.invalidateTier0();
            if (self.dspark) |ds| ds.invalidateSync();
        }
        const use_loopcd = params.loopcd.enabled and passes >= 2 and params.loopcd.contrast_pass >= 1 and params.loopcd.contrast_pass < passes;
        const hq_max: u32 = @max(self.cfg.numHeads(0), self.cfg.numHeads(self.cfg.num_hidden_layers - 1));
        const dh_max: u32 = @max(self.cfg.headDim(0), self.cfg.headDim(self.cfg.num_hidden_layers - 1));
        const D_cfg: u32 = self.cfg.hidden_size;
        const can_batch_decode = can_share_prefix and !use_loopcd and (params.max_tokens <= 64) and
            (D_cfg <= 4096) and (self.cfg.intermediate_size <= 2048) and
            (self.cfg.n_routed_experts <= 512) and (self.cfg.num_experts_per_tok <= 16) and
            (hq_max * dh_max <= 4096) and (self.cfg.sconv_kernel_size <= 8) and
            (dh_max <= 128) and (self.cfg.d_rel <= 128) and (self.cfg.unpadded_vocab_size > 0) and
            (D_cfg % 16 == 0) and (self.cfg.intermediate_size % 16 == 0) and
            (4 * D_cfg <= 16384) and (4 * hq_max * dh_max <= 16384) and
            (4 * self.cfg.intermediate_size <= 16384);

        if (!can_share_prefix) {
            for (0..n) |i| {
                var p = params;
                p.seed = params.seed +% @as(u64, @intCast(i)) *% 1009;
                results[i] = try self.sample(prompt_tokens, p, soft_prompt, null);
                built += 1;
            }
            return results;
        }

        // Fast shared-prefix GRPO rollout path:
        // 1. Prefill `[soft_prompt, prompt_tokens]` ONCE into `kv_cache`, saving prefill logits.
        // 2. Decode in lockstep batches (`B <= 4`) reading weights ONCE per step inside a captured HIP Graph!
        var owned_kv: ?HybridKvCache = null;
        defer if (owned_kv) |*kvc| {
            self.prefix_cache.invalidateTier0();
            self.hip_ctx.streamSynchronize(self.compute_stream) catch {};
            self.invalidateDecodeGraph();
            kvc.deinit();
        };

        const kv_cache: *HybridKvCache = if (max_seq <= 1024) blk: {
            const need_alloc = if (self.cached_kv) |*kvc|
                !(kvc.active_passes == passes and kvc.loop_share_cache == share_kv and kvc.max_seq_len >= max_seq and kvc.pinned_prefix_len == pin_len)
            else
                true;
            if (need_alloc) {
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                self.invalidateDecodeGraph();
                if (self.cached_kv) |*old| {
                    old.deinit();
                    self.cached_kv = null;
                }
                const alloc_max_seq: u32 = @max(max_seq, 512);
                self.cached_kv = try HybridKvCache.initWithPinned(self.allocator, &self.hip_ctx, self.cfg, alloc_max_seq, passes, share_kv, pin_len);
            }
            break :blk &self.cached_kv.?;
        } else blk: {
            // Release cached_kv (~300 MiB) and invalidate Tier-0 VRAM tracking BEFORE allocating
            // `owned_kv`: (1) avoids duplicate VRAM pressure on desktop GPUs when crossing 4K+,
            // and (2) ensures `findBestPrefix` restores from Tier-1 DDR4 into the fresh `owned_kv`
            // instead of treating the empty `owned_kv` as a Tier-0 VRAM hit!
            if (self.cached_kv) |*old| {
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                self.invalidateDecodeGraph();
                self.prefix_cache.invalidateTier0();
                if (max_seq > 32768) {
                    if (self.dspark) |ds| ds.invalidateSync();
                }
                old.deinit();
                self.cached_kv = null;
            } else {
                self.prefix_cache.invalidateTier0();
            }
            owned_kv = try HybridKvCache.initWithPinned(self.allocator, &self.hip_ctx, self.cfg, max_seq, passes, share_kv, pin_len);
            break :blk &owned_kv.?;
        };
        kv_cache.pinned_prefix_len = pin_len;
        try kv_cache.reset(self.compute_stream);

        const V: usize = self.cfg.unpadded_vocab_size;
        const inv_temp_bits: u32 = if (params.temperature > 1e-6) @bitCast(@as(f32, 1.0 / params.temperature)) else 0;
        const saved_logits_gpu: ?*anyopaque = if (inv_temp_bits != 0 and V > 0)
            try self.ensurePrefillLogitsGpu(V * @sizeOf(f32))
        else
            null;

        var first_pick: SamplePick = .{ .token = 0, .logprob = 0.0 };
        const step_seed0: u64 = if (inv_temp_bits != 0) splitmix64Host(params.seed) else 0;
        const loopcd_applied = try self.runInferenceStep(
            prompt_tokens,
            soft_prompt,
            0,
            passes,
            pin_len,
            params.loopcd,
            kv_cache,
            &.{},
            &.{},
            &first_pick,
            .{ .inv_temp_bits = inv_temp_bits, .step_seed = step_seed0 },
            saved_logits_gpu,
        );
        kv_cache.seq_len = prefill_len;

        if (can_batch_decode) {
            const batch_state = try self.ensureBatchDecodeState(4, params.max_tokens, passes, share_kv);
            var base_i: usize = 0;
            while (base_i < n) {
                const B_usize: usize = @min(@as(usize, 4), n - base_i);
                const B: u32 = @intCast(B_usize);

                try batch_state.copyPrefixConvFrom(kv_cache, B, self.compute_stream);

                var seq_seeds: [4]u64 = @splat(0);
                var cur_picks: [4]SamplePick = @splat(.{ .token = 0, .logprob = 0.0 });
                var active: [4]bool = @splat(false);
                var out_tokens: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
                var out_logprobs: [4]std.ArrayList(f32) = .{ .empty, .empty, .empty, .empty };
                errdefer {
                    for (0..B_usize) |b| {
                        out_tokens[b].deinit(self.allocator);
                        out_logprobs[b].deinit(self.allocator);
                    }
                }

                for (0..B_usize) |b| {
                    const gi = base_i + b;
                    seq_seeds[b] = params.seed +% @as(u64, @intCast(gi)) *% 1009;
                    active[b] = true;
                    try out_tokens[b].ensureTotalCapacity(self.allocator, params.max_tokens);
                    try out_logprobs[b].ensureTotalCapacity(self.allocator, params.max_tokens);
                    cur_picks[b] = if (gi == 0 or inv_temp_bits == 0 or saved_logits_gpu == null)
                        first_pick
                    else
                        try self.sampleFromSavedLogitsGpu(saved_logits_gpu.?, inv_temp_bits, splitmix64Host(seq_seeds[b]));
                }

                var gen: u32 = 0;
                while (gen < params.max_tokens) : (gen += 1) {
                    var any_active = false;
                    for (0..B_usize) |b| {
                        if (!active[b]) continue;
                        try out_tokens[b].append(self.allocator, cur_picks[b].token);
                        try out_logprobs[b].append(self.allocator, cur_picks[b].logprob);

                        var stopped = (cur_picks[b].token == self.cfg.eos_token_id);
                        if (!stopped) {
                            if (params.stop_token_id) |st| {
                                if (cur_picks[b].token == st) stopped = true;
                            }
                        }
                        if (!stopped) {
                            for (params.extra_stop_tokens) |est| {
                                if (cur_picks[b].token == est) {
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                        if (stopped) {
                            active[b] = false;
                        } else {
                            any_active = true;
                        }
                    }

                    if (!any_active or gen + 1 >= params.max_tokens) break;

                    var batch_tokens: [4]u32 = @splat(0);
                    var step_seeds: [4]u64 = @splat(0);
                    for (0..B_usize) |b| {
                        batch_tokens[b] = if (active[b]) cur_picks[b].token else 0;
                        step_seeds[b] = if (inv_temp_bits != 0)
                            splitmix64Host(seq_seeds[b] ^ (@as(u64, gen + 1) *% 0x9E3779B97F4A7C15))
                        else
                            0;
                    }

                    try self.runBatchDecodeStep(
                        batch_tokens[0..B_usize],
                        prefill_len + gen,
                        prefill_len,
                        passes,
                        pin_len,
                        kv_cache,
                        batch_state,
                        inv_temp_bits,
                        step_seeds[0..B_usize],
                        cur_picks[0..B_usize],
                    );
                }

                for (0..B_usize) |b| {
                    results[base_i + b] = .{
                        .allocator = self.allocator,
                        .tokens = try out_tokens[b].toOwnedSlice(self.allocator),
                        .logprobs = try out_logprobs[b].toOwnedSlice(self.allocator),
                        .active_passes = passes,
                        .loop_share_cache = share_kv,
                        .loopcd_applied = loopcd_applied,
                    };
                    built += 1;
                }
                base_i += B_usize;
            }
            return results;
        }

        try kv_cache.savePrefixSnapshotGpu(self.compute_stream);

        for (0..n) |i| {
            const seq_seed = params.seed +% @as(u64, @intCast(i)) *% 1009;
            if (i > 0) {
                try kv_cache.restorePrefixSnapshotGpu(self.compute_stream);
            }

            const pick0: SamplePick = if (i == 0 or inv_temp_bits == 0 or saved_logits_gpu == null)
                first_pick
            else
                try self.sampleFromSavedLogitsGpu(saved_logits_gpu.?, inv_temp_bits, splitmix64Host(seq_seed));

            var out_tokens: std.ArrayList(u32) = .empty;
            errdefer out_tokens.deinit(self.allocator);
            var out_logprobs: std.ArrayList(f32) = .empty;
            errdefer out_logprobs.deinit(self.allocator);

            try out_tokens.ensureTotalCapacity(self.allocator, params.max_tokens);
            try out_logprobs.ensureTotalCapacity(self.allocator, params.max_tokens);

            var cur_pick = pick0;
            var gen: u32 = 0;
            while (gen < params.max_tokens) : (gen += 1) {
                try out_tokens.append(self.allocator, cur_pick.token);
                try out_logprobs.append(self.allocator, cur_pick.logprob);

                if (cur_pick.token == self.cfg.eos_token_id) break;
                if (params.stop_token_id) |st| {
                    if (cur_pick.token == st) break;
                }
                var hit_extra_stop = false;
                for (params.extra_stop_tokens) |est| {
                    if (cur_pick.token == est) {
                        hit_extra_stop = true;
                        break;
                    }
                }
                if (hit_extra_stop) break;
                if (gen + 1 >= params.max_tokens) break;

                const single = [_]u32{cur_pick.token};
                const step_seed_next: u64 = if (inv_temp_bits != 0)
                    splitmix64Host(seq_seed ^ (@as(u64, gen + 1) *% 0x9E3779B97F4A7C15))
                else
                    0;
                _ = try self.runInferenceStep(
                    &single,
                    null,
                    kv_cache.seq_len,
                    passes,
                    pin_len,
                    params.loopcd,
                    kv_cache,
                    &.{},
                    &.{},
                    &cur_pick,
                    .{ .inv_temp_bits = inv_temp_bits, .step_seed = step_seed_next },
                    null,
                );
                kv_cache.seq_len += 1;
            }

            results[i] = .{
                .allocator = self.allocator,
                .tokens = try out_tokens.toOwnedSlice(self.allocator),
                .logprobs = try out_logprobs.toOwnedSlice(self.allocator),
                .active_passes = passes,
                .loop_share_cache = share_kv,
                .loopcd_applied = loopcd_applied,
            };
            built += 1;
        }
        return results;
    }

    /// Runs Prelude -> Loop Core (P passes, capturing amateur state if LoopCD enabled) -> Coda -> LM Head
    /// for either prefill (`T >= 1`) or single-token decode (`T == 1`), returning the last-token logits
    /// in `logits_expert_out` (and `logits_amateur_out` when `loopcd.mode == .logits`) or writing
    /// greedy/stochastic `(token, logprob)` directly into `greedy_pick_out` without copying full vocab logits D2H.
    fn runInferenceStep(
        self: *Inkling2Engine,
        tokens: []const u32,
        soft_prompt: ?*const SoftPromptState,
        pos_offset: u32,
        passes: u32,
        pinned_prefix_len: u32,
        loopcd: LoopCDConfig,
        kv_cache: *HybridKvCache,
        logits_expert_out: []f32,
        logits_amateur_out: []f32,
        greedy_pick_out: ?*SamplePick,
        gpu_sample_spec: GpuSampleSpec,
        save_logits_gpu: ?*anyopaque,
    ) !bool {
        self.arena.reset();

        const D: u32 = self.cfg.hidden_size;
        const V: u32 = self.cfg.unpadded_vocab_size;
        const K_sp: u32 = if (soft_prompt) |sp| sp.num_tokens else 0;
        const T: u32 = K_sp + @as(u32, @intCast(tokens.len));
        const core_start = self.cfg.loop_config.core_start;
        const core_len = self.cfg.loop_config.coreLayerCount();
        const max_blocks: u32 = 12;
        const td_f32: usize = @as(usize, T) * D * @sizeOf(f32);

        // Gather embeddings via AVX2 into pinned host buffer -> H2D
        const embed_bytes = @as(usize, T) * D * @sizeOf(u16);
        const pinned_bf16 = try self.ensurePinnedEmbedBuffer(embed_bytes);
        if (soft_prompt) |sp| {
            self.embed.gatherWithSoftPromptToBf16(sp.host_params_f32, K_sp, tokens, pinned_bf16, true, 4);
        } else {
            self.embed.gatherToBf16(tokens, pinned_bf16, true, 4);
        }

        const use_loopcd = loopcd.enabled and passes >= 2 and loopcd.contrast_pass >= 1 and loopcd.contrast_pass < passes;
        const hq_max: u32 = @max(self.cfg.numHeads(0), self.cfg.numHeads(self.cfg.num_hidden_layers - 1));
        const dh_max: u32 = @max(self.cfg.headDim(0), self.cfg.headDim(self.cfg.num_hidden_layers - 1));
        const within_swa_linear = (self.cfg.sliding_window_size == 0) or (pos_offset + 1 <= self.cfg.sliding_window_size);
        const can_use_graph = (T == 1) and (pos_offset > 0) and within_swa_linear and !kv_cache.host_offload_global and
            (pos_offset + 1 <= kv_cache.max_seq_len) and (soft_prompt == null) and
            !use_loopcd and (greedy_pick_out != null) and (save_logits_gpu == null) and
            (self.active_spec_hooks == null) and
            (D <= 4096) and (self.cfg.intermediate_size <= 2048) and
            (self.cfg.n_routed_experts <= 512) and (self.cfg.num_experts_per_tok <= 16) and
            (hq_max * dh_max <= 4096) and
            (self.cfg.sconv_kernel_size <= 8) and (dh_max <= 128) and
            (self.cfg.d_rel <= 128) and (V > 0) and
            (D % 16 == 0) and (self.cfg.intermediate_size % 16 == 0);

        const can_use_verify_graph = !can_use_graph and (T >= 2 and T <= 8) and (pos_offset > 0) and !kv_cache.host_offload_global and
            (pos_offset + T <= kv_cache.max_seq_len) and (soft_prompt == null) and
            !use_loopcd and (greedy_pick_out == null) and (save_logits_gpu == null) and
            (self.active_spec_hooks != null) and
            (self.active_spec_hooks.?.verify_picks_out != null) and
            (D <= 4096) and (self.cfg.intermediate_size <= 2048) and
            (self.cfg.n_routed_experts <= 512) and (self.cfg.num_experts_per_tok <= 16) and
            (@as(usize, T) * self.cfg.num_experts_per_tok <= 128) and
            (hq_max * dh_max <= 3072) and (@as(usize, T) * hq_max * dh_max * @sizeOf(u16) <= 56 * 1024) and
            (self.cfg.sconv_kernel_size <= 8) and (dh_max <= 128) and
            (self.cfg.d_rel <= 128) and (V > 0) and
            (D % 16 == 0) and (self.cfg.intermediate_size % 16 == 0);

        var graph_key: DecodeGraphKey = undefined;
        var verify_graph_key: VerifyGraphKey = undefined;
        var graph_pos_gpu: ?*const anyopaque = null;
        var graph_out_pair_gpu: ?*anyopaque = null;
        var host_pair_graph: ?*[2]u32 = null;
        var host_verify_pairs_graph: ?*[16]u32 = null;

        if (can_use_graph) {
            graph_key = .{
                .kv_hash = computeKvCacheHash(kv_cache),
                .arena_base = @intFromPtr(self.arena.base),
                .passes = passes,
                .pinned_prefix_len = pinned_prefix_len,
                .kv_max_seq_len = kv_cache.max_seq_len,
                .loop_share_cache = kv_cache.loop_share_cache,
            };
            const io_gpu = try self.ensureDecodeGraphIoGpu();
            const pos_gpu: *anyopaque = io_gpu;
            const out_pair_gpu: *anyopaque = rocm.hip.ptrAdd(io_gpu, 16).?;
            const host_pair = try self.ensurePinnedSamplePair();
            const host_io = try self.ensurePinnedSampleIo();
            host_io[0] = pos_offset;
            host_io[1] = gpu_sample_spec.inv_temp_bits;
            host_io[2] = @truncate(gpu_sample_spec.step_seed);
            host_io[3] = @truncate(gpu_sample_spec.step_seed >> 32);

            // Fast path: HIP Graph replay (1 driver call for all ~650 decode kernels — greedy AND stochastic!)
            if (self.findDecodeGraph(graph_key)) |entry| {
                try self.hip_ctx.memcpyAsync(entry.embed_gpu.?, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
                try self.hip_ctx.memcpyAsync(pos_gpu, @ptrCast(host_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
                try self.hip_ctx.graphLaunch(entry.exec, self.compute_stream);
                try self.hip_ctx.memcpyAsync(@ptrCast(host_pair), out_pair_gpu, 2 * @sizeOf(u32), .DeviceToHost, self.compute_stream);
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                greedy_pick_out.?.* = .{
                    .token = host_pair[0],
                    .logprob = @bitCast(host_pair[1]),
                };
                return false;
            }

            // Cache miss: prepare to capture into 2-slot graph cache
            graph_pos_gpu = pos_gpu;
            graph_out_pair_gpu = out_pair_gpu;
            host_pair_graph = host_pair;
        } else if (can_use_verify_graph) {
            const sh = self.active_spec_hooks.?;
            verify_graph_key = .{
                .kv_hash = computeKvCacheHash(kv_cache),
                .arena_base = @intFromPtr(self.arena.base),
                .taps_gpu = @intFromPtr(sh.taps_gpu),
                .trace_blob_gpu = @intFromPtr(sh.dspark.trace_blob_gpu),
                .sconv_descs_gpu = @intFromPtr(sh.dspark.sconv_descs_gpu),
                .verify_t = T,
                .passes = passes,
                .pinned_prefix_len = pinned_prefix_len,
                .kv_max_seq_len = kv_cache.max_seq_len,
                .loop_share_cache = kv_cache.loop_share_cache,
                .record_sconv_trace = sh.record_sconv_trace,
            };
            const io_base = try self.ensureDecodeGraphIoGpu();
            const verify_io_gpu: *anyopaque = rocm.hip.ptrAdd(io_base, 160).?;
            const verify_out_pairs_gpu: *anyopaque = rocm.hip.ptrAdd(io_base, 192).?;
            const host_verify_io = try self.ensurePinnedVerifyIo();
            const host_verify_pairs = try self.ensurePinnedVerifyPairs();
            host_verify_io[0] = pos_offset;
            host_verify_io[1] = 0;
            host_verify_io[2] = 0; // inv_temp_bits = 0 (exact greedy + FP64-LSE)
            host_verify_io[3] = 0;

            // Fast path: 1 HIP Graph launch for entire 48-layer T<=8 DSpark verify + taps + trace + LM head + greedy!
            if (self.findVerifyGraph(verify_graph_key)) |entry| {
                try self.hip_ctx.memcpyAsync(entry.embed_gpu.?, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
                try self.hip_ctx.memcpyAsync(verify_io_gpu, @ptrCast(host_verify_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
                try self.hip_ctx.graphLaunch(entry.exec, self.compute_stream);
                try self.hip_ctx.memcpyAsync(@ptrCast(host_verify_pairs), verify_out_pairs_gpu, 2 * @as(usize, T) * @sizeOf(u32), .DeviceToHost, self.compute_stream);
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                const vp = sh.verify_picks_out.?;
                for (vp) |*r| r.* = .{ .token = 0, .logprob = 0.0 };
                for (0..T) |j| {
                    vp[j] = .{
                        .token = host_verify_pairs[2 * j],
                        .logprob = @bitCast(host_verify_pairs[2 * j + 1]),
                    };
                }
                return false;
            }

            // Cache miss: prepare to capture into 2-slot verify graph cache
            graph_pos_gpu = verify_io_gpu;
            graph_out_pair_gpu = verify_out_pairs_gpu;
            host_verify_pairs_graph = host_verify_pairs;
        }

        const hidden_bf16 = try self.arena.alloc(embed_bytes);
        try self.hip_ctx.memcpyAsync(hidden_bf16, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
        if (can_use_graph) {
            const host_io = try self.ensurePinnedSampleIo();
            try self.hip_ctx.memcpyAsync(self.decode_graph_io_gpu.?, @ptrCast(host_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
            try self.hip_ctx.streamBeginCapture(self.compute_stream, .ThreadLocal);
        } else if (can_use_verify_graph) {
            const host_verify_io = try self.ensurePinnedVerifyIo();
            const verify_io_gpu: *anyopaque = rocm.hip.ptrAdd(self.decode_graph_io_gpu.?, 160).?;
            try self.hip_ctx.memcpyAsync(verify_io_gpu, @ptrCast(host_verify_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
            try self.hip_ctx.streamBeginCapture(self.compute_stream, .ThreadLocal);
        }
        var capturing_graph = can_use_graph or can_use_verify_graph;
        errdefer if (capturing_graph) {
            if (self.hip_ctx.streamEndCapture(self.compute_stream)) |g| {
                self.hip_ctx.graphDestroy(g) catch {};
            } else |_| {}
        };

        var cur_h = try self.arena.alloc(td_f32);
        var next_h = try self.arena.alloc(td_f32);
        // Inline DSpark pre-step ShortConv snapshot inside the captured verify HIP Graph (or fallback stream)
        if (self.active_spec_hooks) |sh| {
            if (sh.record_sconv_trace and sh.dspark.sconv_descs_gpu != null) {
                var d_ptr: *const anyopaque = sh.dspark.sconv_descs_gpu.?;
                var n_v = sh.dspark.sconv_descs_count;
                var p_save = [_]?*anyopaque{ @ptrCast(&d_ptr), @ptrCast(&n_v) };
                try self.hip_ctx.launchKernel(sh.dspark.fn_sconv_save_all, .{ 4, n_v, 1 }, .{ 256, 1, 1 }, 0, self.compute_stream, &p_save);
            }
        }
        try self.moe.bf16ToFp32(hidden_bf16, cur_h, @as(usize, T) * D, self.compute_stream);

        var cur_blocks = try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32));
        var alt_blocks = try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32));
        var cur_n_blocks: u32 = 0;

        // 1. Prelude (kick off async H2D prefetch for first global layer if 128K+ host-offloaded!)
        try kv_cache.beginStepPrefetch(pos_offset, self.compute_stream);
        var l: u32 = 0;
        while (l < core_start) : (l += 1) {
            try self.runLayerForward(l, 0, T, pos_offset, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, kv_cache, false, graph_pos_gpu, null);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, T, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
        }

        // Save immutable pre-loop pointers (zero-copy: never mutated during loop passes)
        const pre_loop_h: *anyopaque = cur_h;
        const pre_loop_blocks: *anyopaque = cur_blocks;
        const pre_loop_n_blocks = cur_n_blocks;
        // DSpark Tap #0 (visit 5 = right after Prelude, before Loop Core pass 0)
        if (self.active_spec_hooks) |sh| {
            try sh.dspark.captureTapF32(pre_loop_h, sh.taps_gpu, T, 0, self.compute_stream);
        }

        // LoopCD amateur capture buffers
        const amateur_h = if (use_loopcd) try self.arena.alloc(td_f32) else null;
        const amateur_blocks = if (use_loopcd) try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32)) else null;
        var amateur_n_blocks: u32 = 0;

        // 2. Loop Core (passes 0 .. P-1) with zero-copy 3-buffer pointer rotation (zero D2D memcpys when !use_loopcd)
        var work_h_0: *anyopaque = next_h;
        var work_h_1: *anyopaque = try self.arena.alloc(td_f32);
        var prev_h_buf: *anyopaque = try self.arena.alloc(td_f32);
        var prev_h: *anyopaque = pre_loop_h;

        var work_blocks_0: *anyopaque = alt_blocks;
        var work_blocks_1: *anyopaque = try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32));
        var prev_blocks_buf: *anyopaque = try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32));
        var prev_blocks: *anyopaque = pre_loop_blocks;
        var prev_n_blocks: u32 = 0;

        const msg_buf = try self.arena.alloc(@as(usize, T) * 4 * D * @sizeOf(f32));
        const attn_res_dual_buf = if (T <= 8 and D <= 4096) try self.arena.alloc(@as(usize, T) * 3 * D * @sizeOf(f32)) else null;
        const prev_loop_slice_reusable: ?*anyopaque = if (passes > 1 and T > 1)
            try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32))
        else
            null;

        var pass_idx: u32 = 0;
        while (pass_idx < passes) : (pass_idx += 1) {
            var prev_loop_slice: ?*anyopaque = null;
            var prev_loop_slice_n: u32 = 0;
            if (pass_idx > 0) {
                const start_b = @min(pre_loop_n_blocks + 1, prev_n_blocks);
                prev_loop_slice_n = prev_n_blocks - start_b;
                if (prev_loop_slice_n > 0) {
                    if (T == 1) {
                        prev_loop_slice = rocm.hip.ptrAdd(prev_blocks, @as(usize, start_b) * D * @sizeOf(f32));
                    } else {
                        prev_loop_slice = prev_loop_slice_reusable.?;
                        try self.helpers.sliceBlockStates(prev_blocks, prev_loop_slice, T, prev_n_blocks, start_b, prev_loop_slice_n, D, self.compute_stream);
                    }
                }
            }

            cur_h = pre_loop_h;
            var h_is_preloop = true;
            var step_next_h: *anyopaque = work_h_0;
            const step_spare_h: *anyopaque = work_h_1;

            cur_blocks = pre_loop_blocks;
            cur_n_blocks = pre_loop_n_blocks;
            var blocks_is_preloop = true;
            var step_alt_blocks: *anyopaque = work_blocks_0;
            const step_spare_blocks: *anyopaque = work_blocks_1;

            var cl: u32 = 0;
            while (cl < core_len) : (cl += 1) {
                const phys_l = core_start + cl;
                // DSpark Tap #1 (visit 23 = before pass_idx=1, cl=6: 5 + 12 + 6 = 23)
                if (self.active_spec_hooks) |sh| {
                    if (pass_idx == 1 and cl == 6) {
                        try sh.dspark.captureTapF32(cur_h, sh.taps_gpu, T, 1, self.compute_stream);
                    }
                }
                var maybe_msgs: ?*const anyopaque = null;
                var pre_attn_res: ?*const anyopaque = null;
                if (pass_idx > 0) {
                    const q_ptr = rocm.hip.constPtrAdd(self.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                    const lw = &self.weights.layers[phys_l];
                    if (T <= 8 and D <= 4096 and prev_loop_slice_n + 1 <= 16 and cur_n_blocks + 1 <= 16 and lw.attn_query_f32 != null and attn_res_dual_buf != null) {
                        const nq_attn: u32 = if (lw.is_local) 1 else 3;
                        try self.helpers.blockAttnResDualB(
                            T,
                            prev_loop_slice, prev_h, q_ptr, msg_buf, prev_loop_slice_n, 4,
                            cur_blocks, cur_h, lw.attn_query_f32.?, attn_res_dual_buf, cur_n_blocks, nq_attn,
                            D, self.cfg.rms_norm_eps, self.compute_stream,
                        );
                        pre_attn_res = attn_res_dual_buf;
                    } else if (T <= 8 and D <= 4096 and prev_loop_slice_n + 1 <= 16) {
                        try self.helpers.blockAttnResB(
                            T,
                            prev_loop_slice, prev_h, q_ptr, msg_buf,
                            null, null, null, null, null, null,
                            prev_loop_slice_n, 4, D, self.cfg.rms_norm_eps, self.compute_stream,
                        );
                    } else {
                        try self.moe.blockAttnResFwd(prev_loop_slice, prev_h, q_ptr, msg_buf, T, prev_loop_slice_n, 4, D, self.cfg.rms_norm_eps, self.compute_stream);
                    }
                    maybe_msgs = msg_buf;
                }
                try self.runLayerForward(phys_l, pass_idx, T, pos_offset, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, maybe_msgs, pre_attn_res, step_next_h, kv_cache, false, graph_pos_gpu, null);
                if (self.cfg.isBlockBoundary(phys_l)) {
                    try self.helpers.packBlockStates(cur_blocks, cur_h, step_alt_blocks, T, cur_n_blocks, D, self.compute_stream);
                    if (blocks_is_preloop) {
                        cur_blocks = step_alt_blocks;
                        step_alt_blocks = step_spare_blocks;
                        blocks_is_preloop = false;
                    } else {
                        std.mem.swap(*anyopaque, &cur_blocks, &step_alt_blocks);
                    }
                    cur_n_blocks += 1;
                }
                if (h_is_preloop) {
                    cur_h = step_next_h;
                    step_next_h = step_spare_h;
                    h_is_preloop = false;
                } else {
                    std.mem.swap(*anyopaque, &cur_h, &step_next_h);
                }
            }

            // Capture amateur state at `pass_idx + 1 == contrast_pass`
            if (use_loopcd and (pass_idx + 1) == loopcd.contrast_pass) {
                try self.hip_ctx.memcpyAsync(amateur_h, cur_h, td_f32, .DeviceToDevice, self.compute_stream);
                amateur_n_blocks = cur_n_blocks;
                if (amateur_n_blocks > 0) {
                    try self.hip_ctx.memcpyAsync(amateur_blocks, cur_blocks, @as(usize, T) * amateur_n_blocks * D * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
                }
            }

            // Rotate current pass output into prev_h / prev_blocks for next pass (zero D2D memcpy!)
            if (pass_idx + 1 < passes) {
                prev_n_blocks = cur_n_blocks;
                if (h_is_preloop) {
                    prev_h = pre_loop_h;
                } else {
                    const old_prev_h = prev_h_buf;
                    prev_h_buf = cur_h;
                    prev_h = cur_h;
                    work_h_0 = step_next_h;
                    work_h_1 = old_prev_h;
                }
                if (blocks_is_preloop) {
                    prev_blocks = pre_loop_blocks;
                } else {
                    const old_prev_b = prev_blocks_buf;
                    prev_blocks_buf = cur_blocks;
                    prev_blocks = cur_blocks;
                    work_blocks_0 = step_alt_blocks;
                    work_blocks_1 = old_prev_b;
                }
            }
        }

        // DSpark Tap #2 (visit 41 = right after Loop Core ends, before Coda)
        if (self.active_spec_hooks) |sh| {
            try sh.dspark.captureTapF32(cur_h, sh.taps_gpu, T, 2, self.compute_stream);
        }

        // 3. Branch B: LoopCD-Hidden extrapolates BOTH `(B_last, h)` in-place before Coda (0% extra FLOPs!)
        if (use_loopcd and loopcd.mode == .hidden) {
            try self.helpers.loopcdExtrapolateF32(cur_h, cur_h, amateur_h, loopcd.alpha, @as(u64, T) * D, self.compute_stream);
            if (cur_n_blocks > 0 and cur_n_blocks == amateur_n_blocks) {
                try self.helpers.loopcdExtrapolateF32(cur_blocks, cur_blocks, amateur_blocks, loopcd.alpha, @as(u64, T) * cur_n_blocks * D, self.compute_stream);
            }
        }

        // 4. Expert Coda + Final BlockAttnRes + Final Norm + Last-Token LM Head (readonly_cache = false)
        try self.runCodaAndHead(cur_h, cur_blocks, cur_n_blocks, T, pos_offset, passes - 1, pinned_prefix_len, kv_cache, false, logits_expert_out, greedy_pick_out, gpu_sample_spec, save_logits_gpu, graph_pos_gpu, graph_out_pair_gpu);

        if (capturing_graph) {
            const graph = try self.hip_ctx.streamEndCapture(self.compute_stream);
            capturing_graph = false;
            defer self.hip_ctx.graphDestroy(graph) catch {};
            const graph_exec = try self.hip_ctx.graphInstantiate(graph);
            if (can_use_verify_graph) {
                self.storeVerifyGraph(verify_graph_key, graph_exec, hidden_bf16);
                try self.hip_ctx.graphLaunch(graph_exec, self.compute_stream);
                try self.hip_ctx.memcpyAsync(@ptrCast(host_verify_pairs_graph.?), graph_out_pair_gpu.?, 2 * @as(usize, T) * @sizeOf(u32), .DeviceToHost, self.compute_stream);
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                const vp = self.active_spec_hooks.?.verify_picks_out.?;
                for (vp) |*r| r.* = .{ .token = 0, .logprob = 0.0 };
                for (0..T) |j| {
                    vp[j] = .{
                        .token = host_verify_pairs_graph.?[2 * j],
                        .logprob = @bitCast(host_verify_pairs_graph.?[2 * j + 1]),
                    };
                }
                return false;
            }
            self.storeDecodeGraph(graph_key, graph_exec, hidden_bf16);

            try self.hip_ctx.graphLaunch(graph_exec, self.compute_stream);
            try self.hip_ctx.memcpyAsync(@ptrCast(host_pair_graph.?), graph_out_pair_gpu.?, 2 * @sizeOf(u32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            greedy_pick_out.?.* = .{
                .token = host_pair_graph.?[0],
                .logprob = @bitCast(host_pair_graph.?[1]),
            };
            return false;
        }

        // 5. Branch C: LoopCD-Logits runs amateur Coda + LM Head with `readonly_cache = true` (zero KV/SConv mutation!)
        if (use_loopcd and loopcd.mode == .logits) {
            try self.runCodaAndHead(amateur_h.?, amateur_blocks.?, amateur_n_blocks, T, pos_offset, passes - 1, pinned_prefix_len, kv_cache, true, logits_amateur_out, null, .{}, null, null, null);
        }

        return use_loopcd;
    }

    fn runCodaAndHead(
        self: *Inkling2Engine,
        in_h_f32: ?*anyopaque,
        in_blocks_f32: ?*anyopaque,
        in_n_blocks: u32,
        T: u32,
        pos_offset: u32,
        pass_idx: u32,
        pinned_prefix_len: u32,
        kv_cache: *HybridKvCache,
        readonly_cache: bool,
        last_logits_out: []f32,
        greedy_pick_out: ?*SamplePick,
        gpu_sample_spec: GpuSampleSpec,
        save_logits_gpu: ?*anyopaque,
        graph_pos_gpu: ?*const anyopaque,
        graph_out_pair_gpu: ?*anyopaque,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const D: u32 = self.cfg.hidden_size;
        const V: u32 = self.cfg.unpadded_vocab_size;
        const core_end = self.cfg.loop_config.core_end;
        const max_blocks: u32 = 12;
        const td_f32: usize = @as(usize, T) * D * @sizeOf(f32);

        var cur_h: *anyopaque = in_h_f32.?;
        var next_h = try self.arena.alloc(td_f32);
        var cur_blocks: *anyopaque = in_blocks_f32.?;
        var alt_blocks = try self.arena.alloc(@as(usize, T) * max_blocks * D * @sizeOf(f32));
        var cur_n_blocks = in_n_blocks;

        var l: u32 = core_end;
        while (l < self.cfg.num_hidden_layers) : (l += 1) {
            try self.runLayerForward(l, pass_idx, T, pos_offset, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, kv_cache, readonly_cache, graph_pos_gpu, null);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, T, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
        }

        if (V == 0) {
            if (greedy_pick_out) |gp| gp.* = .{ .token = 0, .logprob = 0.0 };
            return;
        }
        // Intermediate chunked-prefill chunks only populate KV/SConv caches (no LM head needed!)
        if (last_logits_out.len == 0 and greedy_pick_out == null and save_logits_gpu == null and self.active_spec_hooks == null) {
            return;
        }

        // Final BlockAttnRes + Final RMSNorm + Last-token LM head + softcap(30.0)
        const cap = self.cfg.final_logit_softcapping;
        const last_norm_bf16 = try self.arena.alloc(@as(usize, D) * @sizeOf(u16));
        if (T == 1 and D <= 4096 and cur_n_blocks + 1 <= 16 and (self.active_spec_hooks == null or readonly_cache)) {
            try self.helpers.blockAttnResT1(
                cur_blocks, cur_h, self.weights.final_query_f32, null,
                self.weights.final_norm_w, null, null,
                last_norm_bf16, null, null,
                cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream,
            );
        } else if (self.active_spec_hooks != null and !readonly_cache) {
            const sh = self.active_spec_hooks.?;
            const final_norm_all_bf16 = try self.arena.alloc(@as(usize, T) * D * @sizeOf(u16));
            if (T <= 8 and D <= 4096 and cur_n_blocks + 1 <= 16) {
                try self.helpers.blockAttnResB(
                    T, cur_blocks, cur_h, self.weights.final_query_f32, null,
                    self.weights.final_norm_w, null, null,
                    final_norm_all_bf16, null, null,
                    cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream,
                );
            } else {
                const final_res_f32 = try self.arena.alloc(td_f32);
                const final_res_bf16 = try self.arena.alloc(@as(usize, T) * D * @sizeOf(u16));
                try self.moe.blockAttnResFwd(cur_blocks, cur_h, self.weights.final_query_f32, final_res_f32, T, cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream);
                try self.moe.fp32ToBf16(final_res_f32, final_res_bf16, @as(usize, T) * D, self.compute_stream);
                try self.attn.rmsNormFwd(final_res_bf16, self.weights.final_norm_w, null, final_norm_all_bf16, null, T, D, self.cfg.rms_norm_eps, self.compute_stream);
            }
            // DSpark Tap #3 (visit 48 = post final BlockAttnRes + final RMSNorm!)
            try sh.dspark.captureTapBf16(final_norm_all_bf16, sh.taps_gpu, T, 3, self.compute_stream);
            if (sh.verify_picks_out == null and last_logits_out.len == 0 and greedy_pick_out == null and save_logits_gpu == null) {
                // Intermediate chunked-prefill chunk with DSpark enabled: Tap #3 captured, skip LM head!
                return;
            }
            if (sh.verify_picks_out) |vp| {
                if (T <= 8 and D <= 4096 and graph_pos_gpu != null and graph_out_pair_gpu != null) {
                    // Fused 384-WG Wave32 v_dot2 LM head + online softcap + exact FP64-LSE greedy (0 [T,V] logits traffic!)
                    const part_max = try self.arena.alloc(@as(usize, T) * 384 * @sizeOf(f32));
                    const part_key = try self.arena.alloc(@as(usize, T) * 384 * @sizeOf(f32));
                    const part_idx = try self.arena.alloc(@as(usize, T) * 384 * @sizeOf(u32));
                    const part_pick_s = try self.arena.alloc(@as(usize, T) * 384 * @sizeOf(f32));
                    const part_sum = try self.arena.alloc(@as(usize, T) * 384 * @sizeOf(f64));
                    try self.helpers.gemvLmHeadSampleLseB(
                        T, final_norm_all_bf16, self.weights.lm_head_w, graph_pos_gpu, 0,
                        part_max, part_key, part_idx, part_pick_s, part_sum, graph_out_pair_gpu,
                        V, D, cap, self.compute_stream,
                    );
                    return;
                }
                const all_logits_f32 = try self.arena.alloc(@as(usize, T) * V * @sizeOf(f32));
                if (T <= 8 and D <= 4096) {
                    try self.helpers.gemvLmHeadB(T, final_norm_all_bf16, self.weights.lm_head_w, all_logits_f32, V, D, 0.0, self.compute_stream);
                } else {
                    try self.blas.gemmBf16ToF32(T, V, D, 1.0, final_norm_all_bf16, false, self.weights.lm_head_w, true, 0.0, all_logits_f32, self.compute_stream);
                }
                vp.* = try sh.dspark.verifyGreedyBatch(all_logits_f32, T, V, cap, self.compute_stream);
                return;
            }
            const last_row = rocm.hip.constPtrAdd(final_norm_all_bf16, @as(usize, T - 1) * D * @sizeOf(u16));
            try self.hip_ctx.memcpyAsync(last_norm_bf16, last_row, @as(usize, D) * @sizeOf(u16), .DeviceToDevice, self.compute_stream);
        } else {
            const final_res_f32 = try self.arena.alloc(td_f32);
            try self.moe.blockAttnResFwd(cur_blocks, cur_h, self.weights.final_query_f32, final_res_f32, T, cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream);
            const last_f32 = rocm.hip.constPtrAdd(final_res_f32, @as(usize, T - 1) * D * @sizeOf(f32));
            try self.helpers.rmsnormF32ToBf16T1(1, last_f32, self.weights.final_norm_w, last_norm_bf16, null, null, null, null, null, null, D, self.cfg.rms_norm_eps, self.compute_stream);
        }

        if (D <= 4096 and save_logits_gpu == null and greedy_pick_out != null) {
            const gp = greedy_pick_out.?;
            const io_gpu: *anyopaque = if (graph_pos_gpu != null)
                self.decode_graph_io_gpu.?
            else blk: {
                const buf = try self.ensureDecodeGraphIoGpu();
                const host_io = try self.ensurePinnedSampleIo();
                host_io[0] = pos_offset;
                host_io[1] = gpu_sample_spec.inv_temp_bits;
                host_io[2] = @truncate(gpu_sample_spec.step_seed);
                host_io[3] = @truncate(gpu_sample_spec.step_seed >> 32);
                try self.hip_ctx.memcpyAsync(buf, @ptrCast(host_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
                break :blk buf;
            };
            const part_max = try self.arena.alloc(384 * @sizeOf(f32));
            const part_key = try self.arena.alloc(384 * @sizeOf(f32));
            const part_idx = try self.arena.alloc(384 * @sizeOf(u32));
            const part_pick_s = try self.arena.alloc(384 * @sizeOf(f32));
            const part_sum = try self.arena.alloc(384 * @sizeOf(f64));
            const out_pair = if (graph_out_pair_gpu) |gop| gop else try self.arena.alloc(2 * @sizeOf(u32));
            try self.helpers.gemvLmHeadSampleLseB(
                1, last_norm_bf16, self.weights.lm_head_w, io_gpu, 1,
                part_max, part_key, part_idx, part_pick_s, part_sum, out_pair,
                V, D, cap, self.compute_stream,
            );
            if (graph_out_pair_gpu != null) {
                return;
            }
            const host_pair = try self.ensurePinnedSamplePair();
            try self.hip_ctx.memcpyAsync(@ptrCast(host_pair), out_pair, 2 * @sizeOf(u32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            gp.* = .{
                .token = host_pair[0],
                .logprob = @bitCast(host_pair[1]),
            };
            return;
        }

        const logits_gpu = try self.arena.alloc(@as(usize, V) * @sizeOf(f32));
        if (D <= 4096) {
            // Custom 4-rows/warp Wave32 BF16 GEMV + fused softcap on GPU (bypasses slow M=1 hipBLASLt & CPU tanh!)
            try self.helpers.gemvLmHeadT1(last_norm_bf16, self.weights.lm_head_w, logits_gpu, V, D, cap, self.compute_stream);

            if (save_logits_gpu) |dst_logits| {
                try self.hip_ctx.memcpyAsync(dst_logits, logits_gpu, @as(usize, V) * @sizeOf(f32), .DeviceToDevice, self.compute_stream);
            }

            if (greedy_pick_out) |gp| {
                // Exact GPU greedy/stochastic sampler + FP64-accumulated LSE -> 8-byte pinned D2H readback!
                const io_gpu: *anyopaque = if (graph_pos_gpu != null)
                    self.decode_graph_io_gpu.?
                else blk: {
                    const buf = try self.ensureDecodeGraphIoGpu();
                    const host_io = try self.ensurePinnedSampleIo();
                    host_io[0] = pos_offset;
                    host_io[1] = gpu_sample_spec.inv_temp_bits;
                    host_io[2] = @truncate(gpu_sample_spec.step_seed);
                    host_io[3] = @truncate(gpu_sample_spec.step_seed >> 32);
                    try self.hip_ctx.memcpyAsync(buf, @ptrCast(host_io), 4 * @sizeOf(u32), .HostToDevice, self.compute_stream);
                    break :blk buf;
                };
                const part_max = try self.arena.alloc(256 * @sizeOf(f32));
                const part_key = try self.arena.alloc(256 * @sizeOf(f32));
                const part_idx = try self.arena.alloc(256 * @sizeOf(u32));
                const part_pick_s = try self.arena.alloc(256 * @sizeOf(f32));
                const part_sum = try self.arena.alloc(256 * @sizeOf(f64));
                const out_pair = if (graph_out_pair_gpu) |gop| gop else try self.arena.alloc(2 * @sizeOf(u32));
                try self.helpers.logitsSampleLse(logits_gpu, io_gpu, part_max, part_key, part_idx, part_pick_s, part_sum, out_pair, V, self.compute_stream);

                if (graph_out_pair_gpu != null) {
                    // During HIP Graph capture, D2H readback and sync happen after hipGraphLaunch.
                    return;
                }

                const host_pair = try self.ensurePinnedSamplePair();
                try self.hip_ctx.memcpyAsync(@ptrCast(host_pair), out_pair, 2 * @sizeOf(u32), .DeviceToHost, self.compute_stream);
                try self.hip_ctx.streamSynchronize(self.compute_stream);
                gp.* = .{
                    .token = host_pair[0],
                    .logprob = @bitCast(host_pair[1]),
                };
                return;
            }

            try self.hip_ctx.memcpyAsync(@ptrCast(last_logits_out.ptr), logits_gpu, @as(usize, V) * @sizeOf(f32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            return;
        }

        try self.blas.gemmBf16ToF32(1, V, D, 1.0, last_norm_bf16, false, self.weights.lm_head_w, true, 0.0, logits_gpu, self.compute_stream);

        try self.hip_ctx.memcpyAsync(@ptrCast(last_logits_out.ptr), logits_gpu, @as(usize, V) * @sizeOf(f32), .DeviceToHost, self.compute_stream);
        try self.hip_ctx.streamSynchronize(self.compute_stream);

        // Apply Inkling-2 final_logit_softcapping = 30.0
        if (cap > 0.0) {
            const inv_cap = 1.0 / cap;
            for (last_logits_out[0..V]) |*z| {
                z.* = std.math.tanh(z.* * inv_cap) * cap;
            }
        }
    }

    /// Lockstep batched shared-prefix decode step for `B <= 4` GRPO sequences inside a captured HIP Graph.
    /// Reads all dense, LM-head, router, and deduplicated MoE expert weights ONCE per step!
    fn runBatchDecodeStep(
        self: *Inkling2Engine,
        tokens: []const u32,
        pos_offset: u32,
        prefix_len: u32,
        passes: u32,
        pinned_prefix_len: u32,
        kv_cache: *const HybridKvCache,
        batch_state: *const kv_cache_mod.BatchDecodeState,
        inv_temp_bits: u32,
        step_seeds: []const u64,
        picks_out: []SamplePick,
    ) !void {
        self.arena.reset();

        const B: u32 = @intCast(tokens.len);
        const D: u32 = self.cfg.hidden_size;
        const core_start = self.cfg.loop_config.core_start;
        const core_len = self.cfg.loop_config.coreLayerCount();
        const max_blocks: u32 = 12;
        const bd_f32: usize = @as(usize, B) * D * @sizeOf(f32);
        const embed_bytes: usize = @as(usize, B) * D * @sizeOf(u16);

        const pinned_bf16 = try self.ensurePinnedEmbedBuffer(embed_bytes);
        self.embed.gatherToBf16(tokens, pinned_bf16, true, 4);

        const io_base = try self.ensureDecodeGraphIoGpu();
        const batch_io_gpu: *anyopaque = rocm.hip.ptrAdd(io_base, 64).?;
        const batch_out_pairs_gpu: *anyopaque = rocm.hip.ptrAdd(io_base, 128).?;
        const host_io = try self.ensurePinnedBatchIo();
        const host_pairs = try self.ensurePinnedBatchPairs();
        host_io[0] = pos_offset;
        host_io[1] = prefix_len;
        host_io[2] = inv_temp_bits;
        host_io[3] = 0;
        for (0..4) |b| {
            const s: u64 = if (b < step_seeds.len) step_seeds[b] else 0;
            host_io[4 + 2 * b] = @truncate(s);
            host_io[5 + 2 * b] = @truncate(s >> 32);
        }

        const graph_key = BatchDecodeGraphKey{
            .kv_hash = computeKvCacheHash(kv_cache),
            .batch_state_hash = batch_state.computeHash(),
            .arena_base = @intFromPtr(self.arena.base),
            .batch_size = B,
            .passes = passes,
            .pinned_prefix_len = pinned_prefix_len,
            .kv_max_seq_len = kv_cache.max_seq_len,
            .loop_share_cache = kv_cache.loop_share_cache,
        };

        // Fast path: 1 HIP Graph launch for all ~650 batched kernels across all B sequences!
        if (self.findBatchDecodeGraph(graph_key)) |entry| {
            try self.hip_ctx.memcpyAsync(entry.embed_gpu.?, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
            try self.hip_ctx.memcpyAsync(batch_io_gpu, @ptrCast(host_io), 12 * @sizeOf(u32), .HostToDevice, self.compute_stream);
            try self.hip_ctx.graphLaunch(entry.exec, self.compute_stream);
            try self.hip_ctx.memcpyAsync(@ptrCast(host_pairs), batch_out_pairs_gpu, 2 * @as(usize, B) * @sizeOf(u32), .DeviceToHost, self.compute_stream);
            try self.hip_ctx.streamSynchronize(self.compute_stream);
            for (0..tokens.len) |b| {
                picks_out[b] = .{
                    .token = host_pairs[2 * b],
                    .logprob = @bitCast(host_pairs[2 * b + 1]),
                };
            }
            return;
        }

        // Cache miss: capture B-sequence HIP Graph
        const hidden_bf16 = try self.arena.alloc(embed_bytes);
        try self.hip_ctx.memcpyAsync(hidden_bf16, @ptrCast(pinned_bf16.ptr), embed_bytes, .HostToDevice, self.compute_stream);
        try self.hip_ctx.memcpyAsync(batch_io_gpu, @ptrCast(host_io), 12 * @sizeOf(u32), .HostToDevice, self.compute_stream);
        try self.hip_ctx.streamBeginCapture(self.compute_stream, .ThreadLocal);
        var capturing_graph = true;
        errdefer if (capturing_graph) {
            if (self.hip_ctx.streamEndCapture(self.compute_stream)) |g| {
                self.hip_ctx.graphDestroy(g) catch {};
            } else |_| {}
        };

        var cur_h = try self.arena.alloc(bd_f32);
        var next_h = try self.arena.alloc(bd_f32);
        try self.moe.bf16ToFp32(hidden_bf16, cur_h, @as(usize, B) * D, self.compute_stream);

        var cur_blocks = try self.arena.alloc(@as(usize, B) * max_blocks * D * @sizeOf(f32));
        var alt_blocks = try self.arena.alloc(@as(usize, B) * max_blocks * D * @sizeOf(f32));
        var cur_n_blocks: u32 = 0;

        // 1. Prelude
        var l: u32 = 0;
        while (l < core_start) : (l += 1) {
            try self.runLayerForwardBatch(l, 0, B, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, kv_cache, batch_state, batch_io_gpu);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, B, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
        }

        const pre_loop_h: *anyopaque = cur_h;
        const pre_loop_blocks: *anyopaque = cur_blocks;
        const pre_loop_n_blocks = cur_n_blocks;

        // 2. Loop Core (passes 0 .. P-1)
        var work_h_0: *anyopaque = next_h;
        var work_h_1: *anyopaque = try self.arena.alloc(bd_f32);
        var prev_h_buf: *anyopaque = try self.arena.alloc(bd_f32);
        var prev_h: *anyopaque = pre_loop_h;

        var work_blocks_0: *anyopaque = alt_blocks;
        var work_blocks_1: *anyopaque = try self.arena.alloc(@as(usize, B) * max_blocks * D * @sizeOf(f32));
        var prev_blocks_buf: *anyopaque = try self.arena.alloc(@as(usize, B) * max_blocks * D * @sizeOf(f32));
        var prev_blocks: *anyopaque = pre_loop_blocks;
        var prev_n_blocks: u32 = 0;

        const msg_buf = try self.arena.alloc(@as(usize, B) * 4 * D * @sizeOf(f32));
        const attn_res_dual_buf = try self.arena.alloc(@as(usize, B) * 3 * D * @sizeOf(f32));

        var pass_idx: u32 = 0;
        while (pass_idx < passes) : (pass_idx += 1) {
            var prev_loop_slice: ?*anyopaque = null;
            var prev_loop_slice_n: u32 = 0;
            if (pass_idx > 0) {
                const start_b = @min(pre_loop_n_blocks + 1, prev_n_blocks);
                prev_loop_slice_n = prev_n_blocks - start_b;
                if (prev_loop_slice_n > 0) {
                    prev_loop_slice = try self.arena.alloc(@as(usize, B) * prev_loop_slice_n * D * @sizeOf(f32));
                    try self.helpers.sliceBlockStates(prev_blocks, prev_loop_slice, B, prev_n_blocks, start_b, prev_loop_slice_n, D, self.compute_stream);
                }
            }

            cur_h = pre_loop_h;
            var h_is_preloop = true;
            var step_next_h: *anyopaque = work_h_0;
            const step_spare_h: *anyopaque = work_h_1;

            cur_blocks = pre_loop_blocks;
            cur_n_blocks = pre_loop_n_blocks;
            var blocks_is_preloop = true;
            var step_alt_blocks: *anyopaque = work_blocks_0;
            const step_spare_blocks: *anyopaque = work_blocks_1;

            var cl: u32 = 0;
            while (cl < core_len) : (cl += 1) {
                const phys_l = core_start + cl;
                var maybe_msgs: ?*const anyopaque = null;
                var pre_attn_res: ?*const anyopaque = null;
                if (pass_idx > 0) {
                    const q_ptr = rocm.hip.constPtrAdd(self.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                    const lw = &self.weights.layers[phys_l];
                    if (prev_loop_slice_n + 1 <= 16 and cur_n_blocks + 1 <= 16 and lw.attn_query_f32 != null) {
                        const nq_attn: u32 = if (lw.is_local) 1 else 3;
                        try self.helpers.blockAttnResDualB(
                            B,
                            prev_loop_slice, prev_h, q_ptr, msg_buf, prev_loop_slice_n, 4,
                            cur_blocks, cur_h, lw.attn_query_f32.?, attn_res_dual_buf, cur_n_blocks, nq_attn,
                            D, self.cfg.rms_norm_eps, self.compute_stream,
                        );
                        pre_attn_res = attn_res_dual_buf;
                    } else if (prev_loop_slice_n + 1 <= 16) {
                        try self.helpers.blockAttnResB(
                            B,
                            prev_loop_slice, prev_h, q_ptr, msg_buf,
                            null, null, null, null, null, null,
                            prev_loop_slice_n, 4, D, self.cfg.rms_norm_eps, self.compute_stream,
                        );
                    } else {
                        try self.moe.blockAttnResFwd(prev_loop_slice, prev_h, q_ptr, msg_buf, B, prev_loop_slice_n, 4, D, self.cfg.rms_norm_eps, self.compute_stream);
                    }
                    maybe_msgs = msg_buf;
                }
                try self.runLayerForwardBatch(phys_l, pass_idx, B, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, maybe_msgs, pre_attn_res, step_next_h, kv_cache, batch_state, batch_io_gpu);
                if (self.cfg.isBlockBoundary(phys_l)) {
                    try self.helpers.packBlockStates(cur_blocks, cur_h, step_alt_blocks, B, cur_n_blocks, D, self.compute_stream);
                    if (blocks_is_preloop) {
                        cur_blocks = step_alt_blocks;
                        step_alt_blocks = step_spare_blocks;
                        blocks_is_preloop = false;
                    } else {
                        std.mem.swap(*anyopaque, &cur_blocks, &step_alt_blocks);
                    }
                    cur_n_blocks += 1;
                }
                if (h_is_preloop) {
                    cur_h = step_next_h;
                    step_next_h = step_spare_h;
                    h_is_preloop = false;
                } else {
                    std.mem.swap(*anyopaque, &cur_h, &step_next_h);
                }
            }

            if (pass_idx + 1 < passes) {
                prev_n_blocks = cur_n_blocks;
                if (h_is_preloop) {
                    prev_h = pre_loop_h;
                } else {
                    const old_prev_h = prev_h_buf;
                    prev_h_buf = cur_h;
                    prev_h = cur_h;
                    work_h_0 = step_next_h;
                    work_h_1 = old_prev_h;
                }
                if (blocks_is_preloop) {
                    prev_blocks = pre_loop_blocks;
                } else {
                    const old_prev_b = prev_blocks_buf;
                    prev_blocks_buf = cur_blocks;
                    prev_blocks = cur_blocks;
                    work_blocks_0 = step_alt_blocks;
                    work_blocks_1 = old_prev_b;
                }
            }
        }

        // 3. Coda + Final Norm + Batched LM Head + Batched GPU Sampler
        try self.runCodaAndHeadBatch(cur_h, cur_blocks, cur_n_blocks, B, passes - 1, pinned_prefix_len, kv_cache, batch_state, batch_io_gpu, batch_out_pairs_gpu);

        const graph = try self.hip_ctx.streamEndCapture(self.compute_stream);
        capturing_graph = false;
        defer self.hip_ctx.graphDestroy(graph) catch {};
        const graph_exec = try self.hip_ctx.graphInstantiate(graph);
        self.storeBatchDecodeGraph(graph_key, graph_exec, hidden_bf16);

        try self.hip_ctx.graphLaunch(graph_exec, self.compute_stream);
        try self.hip_ctx.memcpyAsync(@ptrCast(host_pairs), batch_out_pairs_gpu, 2 * @as(usize, B) * @sizeOf(u32), .DeviceToHost, self.compute_stream);
        try self.hip_ctx.streamSynchronize(self.compute_stream);
        for (0..tokens.len) |b| {
            picks_out[b] = .{
                .token = host_pairs[2 * b],
                .logprob = @bitCast(host_pairs[2 * b + 1]),
            };
        }
    }

    fn runLayerForwardBatch(
        self: *Inkling2Engine,
        layer_idx: u32,
        pass_idx: u32,
        B: u32,
        pinned_prefix_len: u32,
        hidden_in_f32: ?*const anyopaque,
        block_states_f32: ?*const anyopaque,
        n_blocks: u32,
        messages_f32: ?*const anyopaque,
        precomputed_attn_res: ?*const anyopaque,
        hidden_out_f32: ?*anyopaque,
        kv_cache: *const HybridKvCache,
        batch_state: *const kv_cache_mod.BatchDecodeState,
        batch_io_gpu: ?*const anyopaque,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const lw = &self.weights.layers[layer_idx];
        const D: u32 = self.cfg.hidden_size;
        const H_q: u32 = self.cfg.numHeads(layer_idx);
        const H_kv: u32 = self.cfg.numKvHeads(layer_idx);
        const D_h: u32 = self.cfg.headDim(layer_idx);
        const d_rel: u32 = self.cfg.d_rel;
        const rel_ext: u32 = self.cfg.relExtentForLayer(layer_idx);
        const K_conv: u32 = self.cfg.sconv_kernel_size;
        const R: u32 = self.cfg.loop_config.gate_rank;
        const eps: f32 = self.cfg.rms_norm_eps;
        const is_boundary = self.cfg.isBlockBoundary(layer_idx);

        const bd_f32: usize = @as(usize, B) * D * @sizeOf(f32);
        const bd_bf16: usize = @as(usize, B) * D * @sizeOf(u16);

        const q_nw = if (lw.is_local) lw.attn_norm_w else lw.q_input_norm_w;
        const q_norm_bf16 = try self.arena.alloc(bd_bf16);
        var k_norm_bf16: *anyopaque = q_norm_bf16;
        var v_norm_bf16: *anyopaque = q_norm_bf16;
        const separate_kv = (!lw.is_local or messages_f32 != null);
        var mlp_msg_f32: ?*const anyopaque = null;

        if (n_blocks + 1 <= 16 and lw.attn_query_f32 != null and messages_f32 == null) {
            const aq = lw.attn_query_f32.?;
            if (lw.is_local) {
                try self.helpers.blockAttnResB(
                    B, block_states_f32, hidden_in_f32, aq, null,
                    q_nw, null, null,
                    q_norm_bf16, null, null,
                    n_blocks, 1, D, eps, self.compute_stream,
                );
            } else {
                k_norm_bf16 = try self.arena.alloc(bd_bf16);
                v_norm_bf16 = try self.arena.alloc(bd_bf16);
                try self.helpers.blockAttnResB(
                    B, block_states_f32, hidden_in_f32, aq, null,
                    q_nw, lw.k_input_norm_w, lw.v_input_norm_w,
                    q_norm_bf16, k_norm_bf16, v_norm_bf16,
                    n_blocks, 3, D, eps, self.compute_stream,
                );
            }
        } else {
            var q_in_f32: ?*const anyopaque = hidden_in_f32;
            var k_in_f32: ?*const anyopaque = hidden_in_f32;
            var v_in_f32: ?*const anyopaque = hidden_in_f32;
            var h_mg_stride_d: u32 = D;
            if (lw.attn_query_f32) |aq| {
                const nq: u32 = if (lw.is_local) 1 else 3;
                const res_out: ?*const anyopaque = if (precomputed_attn_res) |pre| pre else blk: {
                    const buf = try self.arena.alloc(@as(usize, B) * nq * D * @sizeOf(f32));
                    if (n_blocks + 1 <= 16) {
                        try self.helpers.blockAttnResB(
                            B, block_states_f32, hidden_in_f32, aq, buf,
                            null, null, null, null, null, null,
                            n_blocks, nq, D, eps, self.compute_stream,
                        );
                    } else {
                        try self.moe.blockAttnResFwd(block_states_f32, hidden_in_f32, aq, buf, B, n_blocks, nq, D, eps, self.compute_stream);
                    }
                    break :blk buf;
                };
                if (lw.is_local) {
                    q_in_f32 = res_out;
                    k_in_f32 = res_out;
                    v_in_f32 = res_out;
                } else if (B == 1 or messages_f32 != null) {
                    // Zero-copy strided slice views of [B, 3, D] FP32 buffer (eliminates 3 extractQSlice launches!)
                    q_in_f32 = res_out;
                    k_in_f32 = rocm.hip.constPtrAdd(res_out, @as(usize, D) * @sizeOf(f32));
                    v_in_f32 = rocm.hip.constPtrAdd(res_out, @as(usize, 2) * D * @sizeOf(f32));
                    h_mg_stride_d = 3 * D;
                } else {
                    const qb = try self.arena.alloc(bd_f32);
                    const kb = try self.arena.alloc(bd_f32);
                    const vb = try self.arena.alloc(bd_f32);
                    try self.helpers.extractQSlice(res_out, qb, B, 3, 0, D, self.compute_stream);
                    try self.helpers.extractQSlice(res_out, kb, B, 3, 1, D, self.compute_stream);
                    try self.helpers.extractQSlice(res_out, vb, B, 3, 2, D, self.compute_stream);
                    q_in_f32 = qb;
                    k_in_f32 = kb;
                    v_in_f32 = vb;
                }
            }

            if (messages_f32) |msgs| {
                // Zero-copy strided slice views of [B, 4, D] FP32 buffer (eliminates 4 extractQSlice launches!)
                const mq = msgs;
                const mk = rocm.hip.constPtrAdd(msgs, @as(usize, D) * @sizeOf(f32));
                const mv = rocm.hip.constPtrAdd(msgs, @as(usize, 2) * D * @sizeOf(f32));
                const mm = rocm.hip.constPtrAdd(msgs, @as(usize, 3) * D * @sizeOf(f32));
                mlp_msg_f32 = mm;

                const q_mg = try self.arena.alloc(bd_f32);
                const k_mg = try self.arena.alloc(bd_f32);
                const v_mg = try self.arena.alloc(bd_f32);
                const gl0 = try self.arena.alloc(@as(usize, B) * R * @sizeOf(f32));
                const gl1 = try self.arena.alloc(@as(usize, B) * R * @sizeOf(f32));
                const gl2 = try self.arena.alloc(@as(usize, B) * R * @sizeOf(f32));
                try self.helpers.msgGateDownB(
                    B, 3,
                    q_in_f32, mq, lw.controllers[0].down_w, gl0,
                    k_in_f32, mk, lw.controllers[1].down_w, gl1,
                    v_in_f32, mv, lw.controllers[2].down_w, gl2,
                    h_mg_stride_d, 4 * D,
                    D, R, eps, self.compute_stream,
                );
                try self.helpers.msgGateMixB(
                    B, 3,
                    q_in_f32, mq, gl0, lw.controllers[0].forget_w, lw.controllers[0].gain_w, q_mg,
                    k_in_f32, mk, gl1, lw.controllers[1].forget_w, lw.controllers[1].gain_w, k_mg,
                    v_in_f32, mv, gl2, lw.controllers[2].forget_w, lw.controllers[2].gain_w, v_mg,
                    h_mg_stride_d, 4 * D,
                    D, R, self.compute_stream,
                );
                q_in_f32 = q_mg;
                k_in_f32 = k_mg;
                v_in_f32 = v_mg;
            }

            if (separate_kv) {
                k_norm_bf16 = try self.arena.alloc(bd_bf16);
                v_norm_bf16 = try self.arena.alloc(bd_bf16);
                const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
                const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
                try self.helpers.rmsnormF32ToBf16B(B, 3, q_in_f32, q_nw, q_norm_bf16, k_in_f32, k_nw, k_norm_bf16, v_in_f32, v_nw, v_norm_bf16, D, eps, self.compute_stream);
            } else {
                try self.helpers.rmsnormF32ToBf16B(B, 1, q_in_f32, q_nw, q_norm_bf16, null, null, null, null, null, null, D, eps, self.compute_stream);
            }
        }

        // Batched Q/Gate/Rel/Sink/K/V(+Kdyn+Vdyn) GEMM reading weights ONCE for all B sequences!
        const q_raw = try self.arena.alloc(@as(usize, B) * H_q * D_h * @sizeOf(u16));
        const q_clipped = try self.arena.alloc(@as(usize, B) * H_q * D_h * @sizeOf(u16));
        const k_raw = try self.arena.alloc(@as(usize, B) * H_kv * D_h * @sizeOf(u16));
        const v_raw = try self.arena.alloc(@as(usize, B) * H_kv * D_h * @sizeOf(u16));
        const rel_raw = try self.arena.alloc(@as(usize, B) * H_q * d_rel * @sizeOf(u16));
        const rel_clipped = try self.arena.alloc(@as(usize, B) * H_q * d_rel * @sizeOf(u16));
        const gate_pre = try self.arena.alloc(@as(usize, B) * H_q * D_h * @sizeOf(u16));
        const sink_bh = try self.arena.alloc(@as(usize, B) * H_q * @sizeOf(f32));
        const k_dyn: ?*anyopaque = if (!lw.is_local) try self.arena.alloc(@as(usize, B) * H_kv * K_conv * @sizeOf(u16)) else null;
        const v_dyn: ?*anyopaque = if (!lw.is_local) try self.arena.alloc(@as(usize, B) * H_kv * K_conv * @sizeOf(u16)) else null;
        const m_dyn: u32 = if (!lw.is_local) H_kv * K_conv else 0;

        try self.helpers.gemvAttnInB(
            B,
            q_norm_bf16, k_norm_bf16, v_norm_bf16,
            lw.wq, lw.gate_attn, lw.wr, lw.sink_proj, lw.wk, lw.wv, lw.k_sconv_dyn_proj, lw.v_sconv_dyn_proj,
            q_raw, gate_pre, rel_raw, sink_bh, k_raw, v_raw, k_dyn, v_dyn,
            D, H_q * D_h, H_q * D_h, H_q * d_rel, H_q, H_kv * D_h, H_kv * D_h, m_dyn, m_dyn,
            self.compute_stream,
        );

        const kv_slot = kv_cache.kvSlot(layer_idx, pass_idx);
        const b_kv = batch_state.kvSlot(layer_idx, pass_idx);
        const b_conv = batch_state.convSlot(layer_idx, pass_idx);

        try self.helpers.attnPrepKvB(
            B,
            q_raw, lw.q_l2_scale, q_clipped,
            rel_raw, lw.rel_l2_scale, rel_clipped,
            k_raw, lw.k_sconv_w, k_dyn, b_conv.k_state, b_kv.k_suffix,
            v_raw, lw.v_sconv_w, v_dyn, b_conv.v_state, b_kv.v_suffix,
            H_q, H_kv, D_h, d_rel, K_conv, lw.is_local,
            self.cfg.qk_l2_clip_threshold, self.cfg.rel_l2_clip_threshold,
            self.cfg.log_scaling_alpha, @floatFromInt(self.cfg.log_scaling_n_floor), eps,
            batch_io_gpu, batch_state.suffix_cap,
            self.compute_stream,
        );

        const attn_out = try self.arena.alloc(@as(usize, B) * H_q * D_h * @sizeOf(u16));
        const swa_win: u32 = if (lw.is_local) self.cfg.sliding_window_size else 0;
        const pin_len: u32 = if (lw.is_local) pinned_prefix_len else 0;
        try self.helpers.flashAttnDecodeGraphB(
            B,
            q_clipped,
            kv_slot.k_gpu, kv_slot.v_gpu,
            b_kv.k_suffix, b_kv.v_suffix,
            rel_clipped, lw.rel_proj, sink_bh, attn_out,
            batch_io_gpu, kv_slot.capacity, batch_state.suffix_cap,
            H_q, H_kv, D_h, rel_ext, d_rel, swa_win, pin_len,
            1.0 / @sqrt(@as(f32, @floatFromInt(D_h))),
            self.compute_stream,
        );

        // Batched Fused GatedOutput + Wo GEMM + Post-Attn ShortConv + FP32 Residual
        const residual_f32 = try self.arena.alloc(bd_f32);
        var mlp_blocks_f32: ?*const anyopaque = block_states_f32;
        var mlp_n_blocks: u32 = n_blocks;
        try self.helpers.gemvGatedWoB(
            B,
            attn_out, gate_pre, lw.wo, null,
            lw.attn_sconv_w, b_conv.attn_state,
            if (is_boundary) null else hidden_in_f32,
            residual_f32,
            D, H_q * D_h, K_conv, true,
            self.compute_stream,
        );
        if (is_boundary) {
            const packed_blocks = try self.arena.alloc(@as(usize, B) * (n_blocks + 1) * D * @sizeOf(f32));
            try self.helpers.packBlockStates(block_states_f32, hidden_in_f32, packed_blocks, B, n_blocks, D, self.compute_stream);
            mlp_blocks_f32 = packed_blocks;
            mlp_n_blocks = n_blocks + 1;
        }

        // MLP Input BlockAttnRes + optional MessageGate + RMSNorm -> BF16
        const mlp_norm_bf16 = try self.arena.alloc(bd_bf16);
        if (mlp_n_blocks + 1 <= 16 and mlp_msg_f32 == null) {
            try self.helpers.blockAttnResB(
                B, mlp_blocks_f32, residual_f32, lw.mlp_query_f32, null,
                lw.mlp_norm_w, null, null,
                mlp_norm_bf16, null, null,
                mlp_n_blocks, 1, D, eps, self.compute_stream,
            );
        } else {
            var mlp_in_f32 = try self.arena.alloc(bd_f32);
            if (mlp_n_blocks + 1 <= 16) {
                try self.helpers.blockAttnResB(
                    B, mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_in_f32,
                    null, null, null, null, null, null,
                    mlp_n_blocks, 1, D, eps, self.compute_stream,
                );
            } else {
                try self.moe.blockAttnResFwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_in_f32, B, mlp_n_blocks, 1, D, eps, self.compute_stream);
            }
            if (mlp_msg_f32) |mm| {
                const g_lat = try self.arena.alloc(@as(usize, B) * R * @sizeOf(f32));
                const mlp_mg = try self.arena.alloc(bd_f32);
                try self.helpers.msgGateDownB(
                    B, 1,
                    mlp_in_f32, mm, lw.controllers[3].down_w, g_lat,
                    null, null, null, null,
                    null, null, null, null,
                    D, 4 * D,
                    D, R, eps, self.compute_stream,
                );
                try self.helpers.msgGateMixB(
                    B, 1,
                    mlp_in_f32, mm, g_lat, lw.controllers[3].forget_w, lw.controllers[3].gain_w, mlp_mg,
                    null, null, null, null, null, null,
                    null, null, null, null, null, null,
                    D, 4 * D,
                    D, R, self.compute_stream,
                );
                mlp_in_f32 = mlp_mg;
            }
            try self.helpers.rmsnormF32ToBf16B(B, 1, mlp_in_f32, lw.mlp_norm_w, mlp_norm_bf16, null, null, null, null, null, null, D, eps, self.compute_stream);
        }

        // Batched Expert-Deduplicated MoE (reads each unique active expert ONCE!)
        const moe_out_bf16 = try self.arena.alloc(bd_bf16);
        try self.runSparseMoeForwardBatch(B, lw, mlp_norm_bf16, moe_out_bf16);

        // Batched Post-MoE ShortConv + in-place mlp_state update + FP32 residual add
        try self.helpers.sconvStaticResB(
            B, moe_out_bf16, lw.mlp_sconv_w, b_conv.mlp_state,
            residual_f32, hidden_out_f32, D, K_conv, true, self.compute_stream,
        );
    }

    fn runSparseMoeForwardBatch(
        self: *Inkling2Engine,
        B: u32,
        lw: *const LayerWeights,
        x_bf16: ?*const anyopaque,
        out_bf16: ?*anyopaque,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const D: usize = self.cfg.hidden_size;
        const I: usize = self.cfg.intermediate_size;
        const E: usize = self.cfg.n_routed_experts;
        const K_top: usize = self.cfg.num_experts_per_tok;
        const max_slots: usize = @as(usize, B) * K_top;

        const sig_buf = try self.arena.alloc(@as(usize, B) * E * @sizeOf(f32));
        const sel_buf = try self.arena.alloc(@as(usize, B) * E * @sizeOf(f32));
        const topk_idx = try self.arena.alloc(max_slots * @sizeOf(i32));
        const topk_w = try self.arena.alloc(max_slots * @sizeOf(f32));
        const uniq_exp = try self.arena.alloc(max_slots * @sizeOf(i32));
        const uniq_bmask = try self.arena.alloc(max_slots * @sizeOf(u32));
        const uniq_kslot = try self.arena.alloc(max_slots * 8 * @sizeOf(i32));
        const n_uniq_buf = try self.arena.alloc(@sizeOf(u32));
        const act_bf16 = try self.arena.alloc(max_slots * I * @sizeOf(u16));

        try self.helpers.moeRouterGemvTopkDedupB(
            B, x_bf16, lw.router_w, lw.router_bias_f32,
            sig_buf, sel_buf, topk_idx, topk_w,
            uniq_exp, uniq_bmask, uniq_kslot, n_uniq_buf,
            @intCast(D), @intCast(E), @intCast(K_top),
            self.cfg.route_scale, self.compute_stream,
        );

        const fmt_i: i32 = switch (lw.expert_format) {
            .bf16 => 0,
            .nvfp4 => 1,
            .mxfp8 => 2,
        };

        try self.helpers.moeDecodeW13SwigluDedupB(
            B, x_bf16, lw.w13_data, lw.w13_scales, lw.w13_amax,
            uniq_exp, uniq_bmask, uniq_kslot, act_bf16,
            @intCast(D), @intCast(I), @intCast(K_top), fmt_i,
            2688.0, self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap,
            self.compute_stream,
        );

        try self.helpers.moeDecodeW2ReduceDedupB(
            B, act_bf16, lw.w2_data, lw.w2_scales, lw.w2_amax,
            topk_w, uniq_exp, uniq_bmask, uniq_kslot, n_uniq_buf, out_bf16,
            @intCast(D), @intCast(I), @intCast(K_top), fmt_i, 2688.0,
            self.compute_stream,
        );
    }

    fn runCodaAndHeadBatch(
        self: *Inkling2Engine,
        in_h_f32: ?*anyopaque,
        in_blocks_f32: ?*anyopaque,
        in_n_blocks: u32,
        B: u32,
        pass_idx: u32,
        pinned_prefix_len: u32,
        kv_cache: *const HybridKvCache,
        batch_state: *const kv_cache_mod.BatchDecodeState,
        batch_io_gpu: ?*const anyopaque,
        batch_out_pairs_gpu: ?*anyopaque,
    ) !void {
        const mark = self.arena.mark();
        defer self.arena.resetTo(mark);

        const D: u32 = self.cfg.hidden_size;
        const V: u32 = self.cfg.unpadded_vocab_size;
        const core_end = self.cfg.loop_config.core_end;
        const max_blocks: u32 = 12;
        const bd_f32: usize = @as(usize, B) * D * @sizeOf(f32);

        var cur_h: *anyopaque = in_h_f32.?;
        var next_h = try self.arena.alloc(bd_f32);
        var cur_blocks: *anyopaque = in_blocks_f32.?;
        var alt_blocks = try self.arena.alloc(@as(usize, B) * max_blocks * D * @sizeOf(f32));
        var cur_n_blocks = in_n_blocks;

        var l: u32 = core_end;
        while (l < self.cfg.num_hidden_layers) : (l += 1) {
            try self.runLayerForwardBatch(l, pass_idx, B, pinned_prefix_len, cur_h, cur_blocks, cur_n_blocks, null, null, next_h, kv_cache, batch_state, batch_io_gpu);
            if (self.cfg.isBlockBoundary(l)) {
                try self.helpers.packBlockStates(cur_blocks, cur_h, alt_blocks, B, cur_n_blocks, D, self.compute_stream);
                std.mem.swap(*anyopaque, &cur_blocks, &alt_blocks);
                cur_n_blocks += 1;
            }
            std.mem.swap(*anyopaque, &cur_h, &next_h);
        }

        const last_norm_bf16 = try self.arena.alloc(@as(usize, B) * D * @sizeOf(u16));
        if (cur_n_blocks + 1 <= 16) {
            try self.helpers.blockAttnResB(
                B, cur_blocks, cur_h, self.weights.final_query_f32, null,
                self.weights.final_norm_w, null, null,
                last_norm_bf16, null, null,
                cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream,
            );
        } else {
            const final_res_f32 = try self.arena.alloc(bd_f32);
            try self.moe.blockAttnResFwd(cur_blocks, cur_h, self.weights.final_query_f32, final_res_f32, B, cur_n_blocks, 1, D, self.cfg.rms_norm_eps, self.compute_stream);
            try self.helpers.rmsnormF32ToBf16B(B, 1, final_res_f32, self.weights.final_norm_w, last_norm_bf16, null, null, null, null, null, null, D, self.cfg.rms_norm_eps, self.compute_stream);
        }

        const part_max = try self.arena.alloc(@as(usize, B) * 384 * @sizeOf(f32));
        const part_key = try self.arena.alloc(@as(usize, B) * 384 * @sizeOf(f32));
        const part_idx = try self.arena.alloc(@as(usize, B) * 384 * @sizeOf(u32));
        const part_pick_s = try self.arena.alloc(@as(usize, B) * 384 * @sizeOf(f32));
        const part_sum = try self.arena.alloc(@as(usize, B) * 384 * @sizeOf(f64));
        try self.helpers.gemvLmHeadSampleLseB(
            B, last_norm_bf16, self.weights.lm_head_w, batch_io_gpu, 0,
            part_max, part_key, part_idx, part_pick_s, part_sum, batch_out_pairs_gpu,
            V, D, self.cfg.final_logit_softcapping, self.compute_stream,
        );
    }
};

const SamplePick = struct {
    token: u32,
    logprob: f32,
};

const GpuSampleSpec = struct {
    inv_temp_bits: u32 = 0, // 0 = greedy, else @bitCast(1.0 / temperature)
    step_seed: u64 = 0,
};

fn splitmix64Host(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// Apply LoopCD-Logits (with optional Apple adaptive margin + POSTECH APC cutoff) and sample a token,
/// returning BOTH the sampled token ID and its exact guided `log_softmax(z')` behavior logprob.
pub fn applyLoopCDAndSample(
    logits_expert: []f32,
    logits_amateur: []const f32,
    params: SamplingParams,
    loopcd_applied: bool,
    rng: std.Random,
) SamplePick {
    const V = logits_expert.len;
    if (V == 0) return .{ .token = 0, .logprob = 0.0 };

    if (loopcd_applied and params.loopcd.mode == .logits) {
        // Compute softmax(z_P) top-1 and top-2 probabilities for adaptive margin & APC
        var max_z: f32 = -std.math.inf(f32);
        for (logits_expert) |z| {
            if (z > max_z) max_z = z;
        }
        var sum_exp: f64 = 0.0;
        var e1: f32 = 0.0;
        var e2: f32 = 0.0;
        for (logits_expert) |z| {
            const ev = @exp(z - max_z);
            sum_exp += ev;
            if (ev > e1) {
                e2 = e1;
                e1 = ev;
            } else if (ev > e2) {
                e2 = ev;
            }
        }
        const inv_sum: f32 = @floatCast(1.0 / sum_exp);
        const p1 = e1 * inv_sum;
        const p2 = e2 * inv_sum;

        const w: f32 = if (params.loopcd.adaptive_margin)
            params.loopcd.omega_max * (1.0 - (p1 - p2))
        else
            params.loopcd.alpha;

        const apc_thresh: f32 = params.loopcd.apc_beta * e1;
        for (0..V) |v| {
            const ev = @exp(logits_expert[v] - max_z);
            if (params.loopcd.apc_beta > 0.0 and ev < apc_thresh) {
                logits_expert[v] = -1e30;
            } else {
                logits_expert[v] = logits_expert[v] + w * (logits_expert[v] - logits_amateur[v]);
            }
        }
    }

    // Compute exact guided log_softmax(z') (temperature-scaled if temperature > 0)
    const temp: f32 = if (params.temperature > 1e-6) params.temperature else 1.0;
    const inv_temp: f32 = 1.0 / temp;

    var max_z: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    for (logits_expert, 0..) |z, i| {
        const s = z * inv_temp;
        if (s > max_z) {
            max_z = s;
            argmax = @intCast(i);
        }
    }

    var sum_exp: f64 = 0.0;
    for (logits_expert) |z| {
        const s = z * inv_temp;
        if (s > -1e20) sum_exp += @exp(@as(f64, s - max_z));
    }
    const lse: f32 = max_z + @as(f32, @floatCast(@log(@max(sum_exp, 1e-30))));

    // Greedy decoding when temperature <= 0
    if (params.temperature <= 1e-6) {
        return .{
            .token = argmax,
            .logprob = logits_expert[argmax] * inv_temp - lse,
        };
    }

    // Stochastic sampling from guided distribution
    const u: f64 = rng.float(f64) * sum_exp;
    var cdf: f64 = 0.0;
    var chosen: u32 = argmax;
    for (logits_expert, 0..) |z, i| {
        const s = z * inv_temp;
        if (s <= -1e20) continue;
        cdf += @exp(@as(f64, s - max_z));
        if (cdf >= u) {
            chosen = @intCast(i);
            break;
        }
    }
    return .{
        .token = chosen,
        .logprob = logits_expert[chosen] * inv_temp - lse,
    };
}

fn isStopToken(tok: u32, eos_id: u32, stop_opt: ?u32, extras: []const u32) bool {
    if (tok == eos_id) return true;
    if (stop_opt) |st| {
        if (tok == st) return true;
    }
    for (extras) |est| {
        if (tok == est) return true;
    }
    return false;
}
