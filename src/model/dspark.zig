const std = @import("std");
const Allocator = std.mem.Allocator;
const rocm = @import("rocm");
const hip = rocm.hip;
const hiprtc = rocm.hiprtc;
const safetensors = @import("safetensors.zig");
const kv_mod = @import("kv_cache.zig");
const HybridKvCache = kv_mod.HybridKvCache;

extern "c" fn close(fd: c_int) c_int;

pub const DsparkConfig = struct {
    hidden_size: u32 = 2304,
    num_layers: u32 = 3,
    num_attention_heads: u32 = 24,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    intermediate_size: u32 = 9216,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 1_000_000.0,
    sliding_window_size: u32 = 1024,
    block_size: u32 = 8,
    /// Number of draft tokens proposed & verified per step (`1..7`; `3` => `verify_t=4` hits B<=4 unrolled/3-WG-per-CU MoE+dense fast path).
    verify_gamma: u32 = 3,
    markov_rank: u32 = 256,
    max_seq_len: u32 = 4096,
    target_layer_ids: [4]u32 = .{ 5, 23, 41, 48 },

    pub fn verifyT(self: DsparkConfig) u32 {
        return @min(self.verify_gamma, self.block_size - 1) + 1;
    }

    pub fn isLocalLayer(self: DsparkConfig, layer_idx: u32) bool {
        _ = self;
        return layer_idx == 0 or layer_idx == 2;
    }

    pub fn kvCapacity(self: DsparkConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx))
            @min(self.max_seq_len, self.sliding_window_size)
        else
            self.max_seq_len;
    }

    pub fn swaWindow(self: DsparkConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx)) self.sliding_window_size else 0;
    }
};

const QuantWeightI8 = struct {
    data: ?*anyopaque = null,
    scale: ?*anyopaque = null,

    fn deinit(self: *QuantWeightI8, hip_ctx: *const hip.Hip) void {
        if (self.data) |p| hip_ctx.free(p) catch {};
        if (self.scale) |p| hip_ctx.free(p) catch {};
        self.data = null;
        self.scale = null;
    }
};

const DraftLayerWeights = struct {
    dflare_norm_w: ?*anyopaque = null,
    input_layernorm_w: ?*anyopaque = null,
    post_attention_layernorm_w: ?*anyopaque = null,
    q_proj: QuantWeightI8 = .{},
    k_proj: QuantWeightI8 = .{},
    v_proj: QuantWeightI8 = .{},
    o_proj: QuantWeightI8 = .{},
    k_proj_ctx: ?*anyopaque = null,
    v_proj_ctx: ?*anyopaque = null,
    q_norm_w: ?*anyopaque = null,
    k_norm_w: ?*anyopaque = null,
    k_norm_ctx_w: ?*anyopaque = null,
    gate_proj: QuantWeightI8 = .{},
    up_proj: QuantWeightI8 = .{},
    down_proj: QuantWeightI8 = .{},

    fn deinit(self: *DraftLayerWeights, hip_ctx: *const hip.Hip) void {
        const ptrs = [_]?*anyopaque{
            self.dflare_norm_w, self.input_layernorm_w, self.post_attention_layernorm_w,
            self.k_proj_ctx,    self.v_proj_ctx,        self.q_norm_w,
            self.k_norm_w,      self.k_norm_ctx_w,
        };
        for (ptrs) |p| if (p) |ptr| hip_ctx.free(ptr) catch {};
        self.q_proj.deinit(hip_ctx);
        self.k_proj.deinit(hip_ctx);
        self.v_proj.deinit(hip_ctx);
        self.o_proj.deinit(hip_ctx);
        self.gate_proj.deinit(hip_ctx);
        self.up_proj.deinit(hip_ctx);
        self.down_proj.deinit(hip_ctx);
    }
};

pub const VerifyPick = struct {
    token: u32,
    logprob: f32,
};

pub const SconvVisitTrace = struct {
    k_saved: *anyopaque,
    v_saved: *anyopaque,
    attn_saved: *anyopaque,
    mlp_saved: *anyopaque,
    k_inputs: *anyopaque, // [8, H_kv * D_h] BF16
    v_inputs: *anyopaque, // [8, H_kv * D_h] BF16
    attn_inputs: *anyopaque, // [8, D] BF16
    mlp_inputs: *anyopaque, // [8, D] BF16
};

pub const SwaBackupSlot = struct {
    slot_idx: usize,
    k_bak: *anyopaque, // [8, H_kv * D_h] BF16
    v_bak: *anyopaque, // [8, H_kv * D_h] BF16
    stride: u32,
};

const SconvBatchDesc = extern struct {
    live_state: *anyopaque,
    saved_state: *anyopaque,
    step_x: *const anyopaque,
    C: u32,
    K: u32,
};

pub const DsparkStats = struct {
    steps: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_draft_tokens: u64 = 0,
    emitted_tokens: u64 = 0,
};

pub const DsparkEngine = struct {
    allocator: Allocator,
    hip_ctx: *const hip.Hip,
    cfg: DsparkConfig,
    unpadded_vocab_size: u32,

    // Compiled HIP module & kernels
    mod: hip.hipModule_t,
    fn_mix_rmsnorm: hip.hipFunction_t,
    fn_mix_rmsnorm_all4: hip.hipFunction_t,
    fn_qk_norm_rope: hip.hipFunction_t,
    fn_qk_norm_rope_write_kv_ctx_3layer: hip.hipFunction_t,
    fn_write_kv_ctx: hip.hipFunction_t,
    fn_block_attn: hip.hipFunction_t,
    fn_swiglu_bf16: hip.hipFunction_t,
    fn_res_add_rmsnorm_bf16: hip.hipFunction_t,
    fn_prepare_block_embed: hip.hipFunction_t,
    fn_b8_gemm_bf16: hip.hipFunction_t,
    fn_b8_qkv_bf16: hip.hipFunction_t,
    fn_b8_gate_up_swiglu_bf16: hip.hipFunction_t,
    fn_m3_gemm_bf16: hip.hipFunction_t,
    fn_m3_gate_up_swiglu_bf16: hip.hipFunction_t,
    fn_fuse_hidden_out: hip.hipFunction_t,
    fn_rnn_gates_fuse_hidden_out_k0: hip.hipFunction_t,
    fn_smallm_gemm_bf16_to_f32: hip.hipFunction_t,
    fn_m3_gemm_bf16_to_f32: hip.hipFunction_t,
    fn_m3_lm_head_fused_k0: hip.hipFunction_t,
    fn_smallm_kv_ctx_bf16: hip.hipFunction_t,
    fn_smallm_kv_ctx_3layer: hip.hipFunction_t,
    fn_kv_ctx_wmma_3layer: hip.hipFunction_t,
    fn_rnn_proj_gemv: hip.hipFunction_t,
    fn_rnn_static_m3: hip.hipFunction_t,
    fn_rnn_dyn_gemv: hip.hipFunction_t,
    fn_rnn_gates: hip.hipFunction_t,
    fn_folded_argmax_stage1: hip.hipFunction_t,
    fn_folded_argmax_stage2: hip.hipFunction_t,
    fn_argmax_stage2_m3: hip.hipFunction_t,
    fn_verify_greedy_stage1: hip.hipFunction_t,
    fn_verify_greedy_stage2: hip.hipFunction_t,
    fn_sconv_rewind: hip.hipFunction_t,
    fn_sconv_save_all: hip.hipFunction_t,
    fn_sconv_rewind_all: hip.hipFunction_t,
    fn_swa_ring_backup_restore: hip.hipFunction_t,
    fn_capture_tap_f32: hip.hipFunction_t,
    fn_capture_tap_bf16: hip.hipFunction_t,
    fn_quantize_bf16_to_i8: hip.hipFunction_t,
    fn_b8_gemm_i8: hip.hipFunction_t,
    fn_b8_qkv_i8: hip.hipFunction_t,
    fn_b8_gate_up_swiglu_i8: hip.hipFunction_t,
    fn_m3_gemm_i8: hip.hipFunction_t,
    fn_m3_gate_up_swiglu_i8: hip.hipFunction_t,
    fn_m3_lm_head_fused_k0_i8: hip.hipFunction_t,
    fn_rnn_proj_gemv_i8: hip.hipFunction_t,
    fn_folded_argmax_stage1_i8: hip.hipFunction_t,

    // Weights in VRAM (W8A16 per-row INT8 for draft projections + folded Markov + draft LM head)
    fuse_alpha_gpu: *anyopaque, // [4, 4] FP32
    mask_embed_gpu: *anyopaque, // [D] BF16
    norm_w_gpu: *anyopaque, // [D] BF16
    layers: [3]DraftLayerWeights,
    markov_dflare_norm_w: *anyopaque, // [D] BF16
    markov_w1_gpu: *anyopaque, // [V_pad, R] BF16
    rnn_proj_w_gpu: *anyopaque, // [3*R, 2*R+2*D] BF16 (exact: 4 concat segments have 8.3x RMS span!)
    rnn_proj_b_gpu: *anyopaque, // [3*R] BF16
    hidden_out_w_gpu: *anyopaque, // [D, R] BF16
    hidden_out_b_gpu: *anyopaque, // [D] BF16
    fold_w_i8_gpu: *anyopaque, // [V, R] INT8 = quant(lm_head[0..V] @ hidden_out_w)
    fold_scale_gpu: *anyopaque, // [V] FP32
    fold_norm_gpu: *anyopaque, // [V] FP32 exact row L2 norm of dequantized fold_w_i8 for Cauchy-Schwarz pruning
    fold_b_gpu: *anyopaque, // [V] BF16 = lm_head[0..V] @ hidden_out_b
    lm_head_i8_gpu: *anyopaque, // [V, D] INT8 draft-only copy of target lm_head_w
    lm_head_scale_gpu: *anyopaque, // [V] FP32
    lm_head_i8_src_addr: usize,

    // Draft KV cache (`~24 MiB` total for max_seq=4096)
    kv_k: [3]*anyopaque,
    kv_v: [3]*anyopaque,
    kv_cap: [3]u32,
    ctx_len: u32 = 0,
    synced_tokens: std.ArrayList(u32) = .empty,

    // Reusable runtime scratch buffers (`~12 MiB` total)
    f_rnn_gpu: *anyopaque, // [D] BF16
    propose_in_gpu: *anyopaque, // [D*2 + 16] bytes: anchor_embed[D] BF16 + {pos_offset, ctx_len, anchor_tok} u32
    propose_in_host: [*]align(16) u8, // pinned host mirror for 1-DMA proposeBlock upload
    anchor_embed_gpu: *anyopaque, // alias of propose_in_gpu + 0
    propose_meta_gpu: *anyopaque, // alias of propose_in_gpu + D*2: { pos_offset, ctx_len, anchor_tok }
    block_h_gpu: *anyopaque, // [8, D] BF16
    block_norm_gpu: *anyopaque, // [8, D] BF16
    block_q_gpu: *anyopaque, // [8, H_q * D_h] BF16
    block_k_gpu: *anyopaque, // [8, H_kv * D_h] BF16
    block_v_gpu: *anyopaque, // [8, H_kv * D_h] BF16
    block_attn_o_gpu: *anyopaque, // [8, H_q * D_h] BF16
    block_proj_gpu: *anyopaque, // [8, D] BF16
    block_gate_gpu: *anyopaque, // [8, I] BF16
    block_up_gpu: *anyopaque, // [8, I] BF16
    block_act_gpu: *anyopaque, // [8, I] BF16
    draft_hidden_gpu: *anyopaque, // [8, D] BF16
    base_logits_f32_gpu: *anyopaque, // [7, V] FP32
    rnn_state_a_gpu: *anyopaque, // [R] BF16
    rnn_state_b_gpu: *anyopaque, // [R] BF16
    rnn_proj_out_gpu: *anyopaque, // [3*R] FP32
    rnn_static_gpu: *anyopaque, // [2, 3*R] FP32 precomputed static Markov projections for k=1,2
    rnn_latent_gpu: *anyopaque, // [R] BF16
    draft_toks_gpu: *anyopaque, // [8] u32 (slot 0 = anchor, slots 1..7 = drafts)
    draft_toks_host: *[8]u32, // pinned host mirror
    argmax_blk_val_gpu: *anyopaque, // [8 * 256] FP32
    argmax_blk_idx_gpu: *anyopaque, // [8 * 256] u32
    argmax_blk_sum_gpu: *anyopaque, // [8 * 256] FP32
    prune_seed_idx_gpu: *anyopaque, // [2] u32 (k=1,2 base_logits argmax seeds)
    prune_meta_gpu: *anyopaque, // [3] FP32 ({seed_z, uint_as_float(v_seed), lat_norm_safe})
    verify_pairs_gpu: *anyopaque, // [8, 2] u32
    verify_pairs_host: *[16]u32, // pinned host mirror
    propose_graph_exec: hip.hipGraphExec_t = null,
    propose_graph_lm_head: usize = 0,
    propose_graph_gamma: u32 = 0,
    commit_pos_gpu: *anyopaque, // [1] u32 GPU pos_offset for HIP-Graphed commitTargetTaps (T in 1..4)
    commit_pos_host: *u32, // pinned host mirror
    commit_graphs: [4]hip.hipGraphExec_t = .{ null, null, null, null },
    commit_graph_taps: [4]usize = .{ 0, 0, 0, 0 },
    commit_graph_mix: [4]usize = .{ 0, 0, 0, 0 },

    // Dynamic context write scratch (grows up to prompt_len)
    ctx_buf_cap: u32 = 0,
    ctx_mix_gpu: ?*anyopaque = null,
    ctx_k_gpu: ?*anyopaque = null,
    ctx_v_gpu: ?*anyopaque = null,
    taps_buf_cap: u32 = 0,
    taps_gpu: ?*anyopaque = null, // [T, 4, D] BF16

    // Rollback trace buffers (allocated lazily for active `kv_cache` visit count)
    trace_visits: usize = 0,
    trace_kv_hash: u64 = 0,
    trace_blob_gpu: ?*anyopaque = null,
    trace_slots: []SconvVisitTrace = &.{},
    sconv_descs_gpu: ?*anyopaque = null,
    sconv_descs_count: u32 = 0,
    swa_bak_blob_gpu: ?*anyopaque = null,
    swa_bak_slots: []SwaBackupSlot = &.{},

    stats: DsparkStats = .{},

    const ARGMAX_BLOCKS: u32 = 384;

    pub fn tryInitFromModelDir(
        allocator: Allocator,
        hip_ctx: *const hip.Hip,
        rtc: *const hiprtc.HipRtc,
        blas: *rocm.HipBlasLt,
        model_dir: []const u8,
        lm_head_w: *const anyopaque,
        unpadded_vocab_size: u32,
        stream: hip.hipStream_t,
    ) !?*DsparkEngine {
        const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{model_dir});
        defer allocator.free(mtp_path);

        // Silently return null if checkpoint does not bundle mtp.safetensors
        var st = safetensors.SafetensorsFile.open(allocator, mtp_path) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
        defer st.deinit();

        const cfg = DsparkConfig{};
        const D: usize = cfg.hidden_size;
        const R: usize = cfg.markov_rank;
        const H_q: usize = cfg.num_attention_heads;
        const H_kv: usize = cfg.num_key_value_heads;
        const D_h: usize = cfg.head_dim;
        const I: usize = cfg.intermediate_size;
        const B: usize = cfg.block_size;
        const V: usize = unpadded_vocab_size;

        const src = try readKernelSource(allocator, "dspark.hip");
        defer allocator.free(src);
        const mod = try rtc.compileAndLoad(hip_ctx, allocator, src, "dspark.hip", &.{});
        errdefer hip_ctx.moduleUnload(mod) catch {};

        const self = try allocator.create(DsparkEngine);
        errdefer allocator.destroy(self);

        // Compute FP32 softmax(fuse_weight [4, 4]) on host and upload
        const fw_view = st.get("fuse_weight") orelse return error.MissingMtpTensor;
        if (fw_view.bytes.len < 16 * @sizeOf(u16)) return error.InvalidMtpTensor;
        const fw_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, fw_view.bytes));
        var alpha_host: [16]f32 = undefined;
        for (0..4) |row| {
            var mx: f32 = -1e30;
            var vals: [4]f32 = undefined;
            for (0..4) |c| {
                vals[c] = bf16ToF32Host(fw_u16[row * 4 + c]);
                mx = @max(mx, vals[c]);
            }
            var s: f32 = 0.0;
            for (0..4) |c| {
                vals[c] = @exp(vals[c] - mx);
                s += vals[c];
            }
            for (0..4) |c| {
                alpha_host[row * 4 + c] = vals[c] / s;
            }
        }
        const fuse_alpha_gpu = try uploadBytes(hip_ctx, std.mem.sliceAsBytes(&alpha_host));
        errdefer hip_ctx.free(fuse_alpha_gpu) catch {};

        const mask_embed_gpu = try uploadTensor(hip_ctx, &st, "mask_embed");
        errdefer hip_ctx.free(mask_embed_gpu) catch {};
        const norm_w_gpu = try uploadTensor(hip_ctx, &st, "norm.weight");
        errdefer hip_ctx.free(norm_w_gpu) catch {};

        const fn_quant = try hip_ctx.moduleGetFunction(mod, "dspark_quantize_bf16_to_i8");

        var layers: [3]DraftLayerWeights = .{ .{}, .{}, .{} };
        errdefer for (&layers) |*lw| lw.deinit(hip_ctx);

        {
            // Single reusable 42.5 MiB staging buffer eliminates 21x hipMalloc/hipFree/streamSync stalls!
            const stage_bytes = @as(usize, I) * D * @sizeOf(u16);
            const stage_bf16 = try hip_ctx.malloc(stage_bytes);
            defer {
                hip_ctx.streamSynchronize(stream) catch {};
                hip_ctx.free(stage_bf16) catch {};
            }

            var name_buf: [128]u8 = undefined;
            for (0..3) |li| {
                layers[li].dflare_norm_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.dflare_norm.weight", .{li});
                layers[li].input_layernorm_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.input_layernorm.weight", .{li});
                layers[li].post_attention_layernorm_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.post_attention_layernorm.weight", .{li});
                layers[li].q_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.self_attn.q_proj.weight", .{li}, @intCast(H_q * D_h), @intCast(D), stage_bf16, stream);
                layers[li].k_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.self_attn.k_proj.weight", .{li}, @intCast(H_kv * D_h), @intCast(D), stage_bf16, stream);
                layers[li].v_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.self_attn.v_proj.weight", .{li}, @intCast(H_kv * D_h), @intCast(D), stage_bf16, stream);
                layers[li].o_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.self_attn.o_proj.weight", .{li}, @intCast(D), @intCast(H_q * D_h), stage_bf16, stream);
                layers[li].k_proj_ctx = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.self_attn.k_proj_ctx.weight", .{li});
                layers[li].v_proj_ctx = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.self_attn.v_proj_ctx.weight", .{li});
                layers[li].q_norm_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.self_attn.q_norm.weight", .{li});
                layers[li].k_norm_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.self_attn.k_norm.weight", .{li});
                layers[li].k_norm_ctx_w = try uploadTensorFmt(hip_ctx, &st, &name_buf, "layers.{d}.self_attn.k_norm_ctx.weight", .{li});
                layers[li].gate_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.mlp.gate_proj.weight", .{li}, @intCast(I), @intCast(D), stage_bf16, stream);
                layers[li].up_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.mlp.up_proj.weight", .{li}, @intCast(I), @intCast(D), stage_bf16, stream);
                layers[li].down_proj = try uploadTensorFmtAsI8Staged(hip_ctx, fn_quant, &st, &name_buf, "layers.{d}.mlp.down_proj.weight", .{li}, @intCast(D), @intCast(I), stage_bf16, stream);
            }
            try hip_ctx.streamSynchronize(stream);
        }

        const markov_dflare_norm_w = try uploadTensor(hip_ctx, &st, "markov_head.dflare_norm.weight");
        errdefer hip_ctx.free(markov_dflare_norm_w) catch {};
        const markov_w1_gpu = try uploadTensor(hip_ctx, &st, "markov_head.markov_w1.weight");
        errdefer hip_ctx.free(markov_w1_gpu) catch {};
        const rnn_proj_w_gpu = try uploadTensor(hip_ctx, &st, "markov_head.rnn_proj.weight");
        errdefer hip_ctx.free(rnn_proj_w_gpu) catch {};
        const rnn_proj_b_gpu = try uploadTensor(hip_ctx, &st, "markov_head.rnn_proj.bias");
        errdefer hip_ctx.free(rnn_proj_b_gpu) catch {};
        const hidden_out_w_gpu = try uploadTensor(hip_ctx, &st, "markov_head.hidden_out.weight");
        errdefer hip_ctx.free(hidden_out_w_gpu) catch {};
        const hidden_out_b_gpu = try uploadTensor(hip_ctx, &st, "markov_head.hidden_out.bias");
        errdefer hip_ctx.free(hidden_out_b_gpu) catch {};

        // Pre-fold `fold_w = lm_head[0..V] @ hidden_out_w` directly into per-row INT8 ([V, 256] i8 + [V] f32)
        // using an 8 MiB chunk buffer (saves 50+ MiB permanent VRAM and 95 MiB peak init VRAM!), plus `fold_b` ([V] BF16).
        const fold_w_i8_gpu = try hip_ctx.malloc(V * R);
        errdefer hip_ctx.free(fold_w_i8_gpu) catch {};
        const fold_scale_gpu = try hip_ctx.malloc(V * @sizeOf(f32));
        errdefer hip_ctx.free(fold_scale_gpu) catch {};
        const fold_norm_gpu = try hip_ctx.malloc(V * @sizeOf(f32));
        errdefer hip_ctx.free(fold_norm_gpu) catch {};
        const fold_b_gpu = try hip_ctx.malloc(V * @sizeOf(u16));
        errdefer hip_ctx.free(fold_b_gpu) catch {};
        {
            const chunk: usize = 16384;
            const fold_chunk_bf16 = try hip_ctx.malloc(chunk * R * @sizeOf(u16));
            defer hip_ctx.free(fold_chunk_bf16) catch {};
            var r0: usize = 0;
            while (r0 < V) : (r0 += chunk) {
                const m = @min(chunk, V - r0);
                const lm_slice = hip.constPtrAdd(lm_head_w, r0 * D * @sizeOf(u16)).?;
                const fw_i8_slice = hip.ptrAdd(fold_w_i8_gpu, r0 * R).?;
                const fw_sc_slice = hip.ptrAdd(fold_scale_gpu, r0 * @sizeOf(f32)).?;
                const fw_l2_slice = hip.ptrAdd(fold_norm_gpu, r0 * @sizeOf(f32)).?;
                const fb_slice = hip.ptrAdd(fold_b_gpu, r0 * @sizeOf(u16)).?;
                try blas.gemmBf16(m, R, D, 1.0, lm_slice, false, hidden_out_w_gpu, false, 0.0, fold_chunk_bf16, stream);
                try launchQuantizeBf16ToI8Raw(hip_ctx, fn_quant, fold_chunk_bf16, fw_i8_slice, fw_sc_slice, fw_l2_slice, @intCast(m), @intCast(R), stream);
                try blas.gemmBf16(m, 1, D, 1.0, lm_slice, false, hidden_out_b_gpu, false, 0.0, fb_slice, stream);
            }
            try hip_ctx.streamSynchronize(stream);
        }

        // Quantize draft-only copy of target `lm_head_w` [V, D] -> per-row INT8 (cuts 926 MB -> 464 MB per step!)
        const lm_head_i8_gpu = try hip_ctx.malloc(V * D);
        errdefer hip_ctx.free(lm_head_i8_gpu) catch {};
        const lm_head_scale_gpu = try hip_ctx.malloc(V * @sizeOf(f32));
        errdefer hip_ctx.free(lm_head_scale_gpu) catch {};
        try launchQuantizeBf16ToI8Raw(hip_ctx, fn_quant, lm_head_w, lm_head_i8_gpu, lm_head_scale_gpu, null, @intCast(V), @intCast(D), stream);
        try hip_ctx.streamSynchronize(stream);

        // Draft KV cache (layers 0 & 2: SWA-1024, layer 1: linear max_seq_len)
        var kv_k: [3]*anyopaque = undefined;
        var kv_v: [3]*anyopaque = undefined;
        var kv_cap: [3]u32 = undefined;
        var kv_built: usize = 0;
        errdefer for (0..kv_built) |i| {
            hip_ctx.free(kv_k[i]) catch {};
            hip_ctx.free(kv_v[i]) catch {};
        };
        for (0..3) |li| {
            const cap = cfg.kvCapacity(@intCast(li));
            const bytes = @as(usize, cap) * H_kv * D_h * @sizeOf(u16);
            kv_cap[li] = cap;
            kv_k[li] = try hip_ctx.malloc(bytes);
            errdefer hip_ctx.free(kv_k[li]) catch {};
            kv_v[li] = try hip_ctx.malloc(bytes);
            kv_built += 1;
        }

        const draft_toks_raw = try hip_ctx.hostMalloc(8 * @sizeOf(u32), hip.hipHostMallocDefault);
        errdefer hip_ctx.hostFree(draft_toks_raw) catch {};
        const verify_pairs_raw = try hip_ctx.hostMalloc(16 * @sizeOf(u32), hip.hipHostMallocDefault);
        errdefer hip_ctx.hostFree(verify_pairs_raw) catch {};
        const propose_in_bytes: usize = D * @sizeOf(u16) + 4 * @sizeOf(u32);
        const propose_in_raw = try hip_ctx.hostMalloc(propose_in_bytes, hip.hipHostMallocDefault);
        errdefer hip_ctx.hostFree(propose_in_raw) catch {};
        const propose_in_gpu = try hip_ctx.malloc(propose_in_bytes);
        errdefer hip_ctx.free(propose_in_gpu) catch {};
        const commit_pos_raw = try hip_ctx.hostMalloc(@sizeOf(u32), hip.hipHostMallocDefault);
        errdefer hip_ctx.hostFree(commit_pos_raw) catch {};
        const commit_pos_gpu = try hip_ctx.malloc(@sizeOf(u32));
        errdefer hip_ctx.free(commit_pos_gpu) catch {};

        self.* = .{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .unpadded_vocab_size = unpadded_vocab_size,
            .mod = mod,
            .fn_mix_rmsnorm = try hip_ctx.moduleGetFunction(mod, "dspark_mix_rmsnorm"),
            .fn_mix_rmsnorm_all4 = try hip_ctx.moduleGetFunction(mod, "dspark_mix_rmsnorm_all4"),
            .fn_qk_norm_rope = try hip_ctx.moduleGetFunction(mod, "dspark_qk_norm_rope"),
            .fn_qk_norm_rope_write_kv_ctx_3layer = try hip_ctx.moduleGetFunction(mod, "dspark_qk_norm_rope_write_kv_ctx_3layer"),
            .fn_write_kv_ctx = try hip_ctx.moduleGetFunction(mod, "dspark_write_kv_ctx"),
            .fn_block_attn = try hip_ctx.moduleGetFunction(mod, "dspark_block_attn"),
            .fn_swiglu_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_swiglu_bf16"),
            .fn_res_add_rmsnorm_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_res_add_rmsnorm_bf16"),
            .fn_prepare_block_embed = try hip_ctx.moduleGetFunction(mod, "dspark_prepare_block_embed"),
            .fn_b8_gemm_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_gemm_bf16"),
            .fn_b8_qkv_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_qkv_bf16"),
            .fn_b8_gate_up_swiglu_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_gate_up_swiglu_bf16"),
            .fn_m3_gemm_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_gemm_bf16"),
            .fn_m3_gate_up_swiglu_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_gate_up_swiglu_bf16"),
            .fn_fuse_hidden_out = try hip_ctx.moduleGetFunction(mod, "dspark_fuse_hidden_out"),
            .fn_rnn_gates_fuse_hidden_out_k0 = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_gates_fuse_hidden_out_k0"),
            .fn_smallm_gemm_bf16_to_f32 = try hip_ctx.moduleGetFunction(mod, "dspark_smallm_gemm_bf16_to_f32"),
            .fn_m3_gemm_bf16_to_f32 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_gemm_bf16_to_f32"),
            .fn_m3_lm_head_fused_k0 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_lm_head_fused_k0"),
            .fn_smallm_kv_ctx_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_smallm_kv_ctx_bf16"),
            .fn_smallm_kv_ctx_3layer = try hip_ctx.moduleGetFunction(mod, "dspark_smallm_kv_ctx_3layer"),
            .fn_kv_ctx_wmma_3layer = try hip_ctx.moduleGetFunction(mod, "dspark_kv_ctx_wmma_3layer"),
            .fn_rnn_proj_gemv = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_proj_gemv"),
            .fn_rnn_static_m3 = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_static_m3"),
            .fn_rnn_dyn_gemv = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_dyn_gemv"),
            .fn_rnn_gates = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_gates"),
            .fn_folded_argmax_stage1 = try hip_ctx.moduleGetFunction(mod, "dspark_folded_argmax_stage1"),
            .fn_folded_argmax_stage2 = try hip_ctx.moduleGetFunction(mod, "dspark_folded_argmax_stage2"),
            .fn_argmax_stage2_m3 = try hip_ctx.moduleGetFunction(mod, "dspark_argmax_stage2_m3"),
            .fn_verify_greedy_stage1 = try hip_ctx.moduleGetFunction(mod, "dspark_verify_greedy_stage1"),
            .fn_verify_greedy_stage2 = try hip_ctx.moduleGetFunction(mod, "dspark_verify_greedy_stage2"),
            .fn_sconv_rewind = try hip_ctx.moduleGetFunction(mod, "dspark_sconv_rewind"),
            .fn_sconv_save_all = try hip_ctx.moduleGetFunction(mod, "dspark_sconv_save_all"),
            .fn_sconv_rewind_all = try hip_ctx.moduleGetFunction(mod, "dspark_sconv_rewind_all"),
            .fn_swa_ring_backup_restore = try hip_ctx.moduleGetFunction(mod, "dspark_swa_ring_backup_restore"),
            .fn_capture_tap_f32 = try hip_ctx.moduleGetFunction(mod, "dspark_capture_tap_f32"),
            .fn_capture_tap_bf16 = try hip_ctx.moduleGetFunction(mod, "dspark_capture_tap_bf16"),
            .fn_quantize_bf16_to_i8 = fn_quant,
            .fn_b8_gemm_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_gemm_i8"),
            .fn_b8_qkv_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_qkv_i8"),
            .fn_b8_gate_up_swiglu_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_b8_gate_up_swiglu_i8"),
            .fn_m3_gemm_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_gemm_i8"),
            .fn_m3_gate_up_swiglu_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_gate_up_swiglu_i8"),
            .fn_m3_lm_head_fused_k0_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_m3_lm_head_fused_k0_i8"),
            .fn_rnn_proj_gemv_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_rnn_proj_gemv_i8"),
            .fn_folded_argmax_stage1_i8 = try hip_ctx.moduleGetFunction(mod, "dspark_folded_argmax_stage1_i8"),
            .fuse_alpha_gpu = fuse_alpha_gpu,
            .mask_embed_gpu = mask_embed_gpu,
            .norm_w_gpu = norm_w_gpu,
            .layers = layers,
            .markov_dflare_norm_w = markov_dflare_norm_w,
            .markov_w1_gpu = markov_w1_gpu,
            .rnn_proj_w_gpu = rnn_proj_w_gpu,
            .rnn_proj_b_gpu = rnn_proj_b_gpu,
            .hidden_out_w_gpu = hidden_out_w_gpu,
            .hidden_out_b_gpu = hidden_out_b_gpu,
            .fold_w_i8_gpu = fold_w_i8_gpu,
            .fold_scale_gpu = fold_scale_gpu,
            .fold_norm_gpu = fold_norm_gpu,
            .fold_b_gpu = fold_b_gpu,
            .lm_head_i8_gpu = lm_head_i8_gpu,
            .lm_head_scale_gpu = lm_head_scale_gpu,
            .lm_head_i8_src_addr = @intFromPtr(lm_head_w),
            .kv_k = kv_k,
            .kv_v = kv_v,
            .kv_cap = kv_cap,
            .f_rnn_gpu = try hip_ctx.malloc(D * @sizeOf(u16)),
            .propose_in_gpu = propose_in_gpu,
            .propose_in_host = @ptrCast(@alignCast(propose_in_raw)),
            .anchor_embed_gpu = propose_in_gpu,
            .propose_meta_gpu = hip.ptrAdd(propose_in_gpu, D * @sizeOf(u16)).?,
            .block_h_gpu = try hip_ctx.malloc(B * D * @sizeOf(u16)),
            .block_norm_gpu = try hip_ctx.malloc(B * D * @sizeOf(u16)),
            .block_q_gpu = try hip_ctx.malloc(B * H_q * D_h * @sizeOf(u16)),
            .block_k_gpu = try hip_ctx.malloc(B * H_kv * D_h * @sizeOf(u16)),
            .block_v_gpu = try hip_ctx.malloc(B * H_kv * D_h * @sizeOf(u16)),
            .block_attn_o_gpu = try hip_ctx.malloc(B * H_q * D_h * @sizeOf(u16)),
            .block_proj_gpu = try hip_ctx.malloc(B * D * @sizeOf(u16)),
            .block_gate_gpu = try hip_ctx.malloc(B * I * @sizeOf(u16)),
            .block_up_gpu = try hip_ctx.malloc(B * I * @sizeOf(u16)),
            .block_act_gpu = try hip_ctx.malloc(B * I * @sizeOf(u16)),
            .draft_hidden_gpu = try hip_ctx.malloc(B * D * @sizeOf(u16)),
            .base_logits_f32_gpu = try hip_ctx.malloc((B - 1) * V * @sizeOf(f32)),
            .rnn_state_a_gpu = try hip_ctx.malloc(R * @sizeOf(u16)),
            .rnn_state_b_gpu = try hip_ctx.malloc(R * @sizeOf(u16)),
            .rnn_proj_out_gpu = try hip_ctx.malloc(3 * R * @sizeOf(f32)),
            .rnn_static_gpu = try hip_ctx.malloc(2 * 3 * R * @sizeOf(f32)),
            .rnn_latent_gpu = try hip_ctx.malloc(R * @sizeOf(u16)),
            .draft_toks_gpu = try hip_ctx.malloc(8 * @sizeOf(u32)),
            .draft_toks_host = @ptrCast(@alignCast(draft_toks_raw)),
            .argmax_blk_val_gpu = try hip_ctx.malloc(@max(@as(usize, 8) * ARGMAX_BLOCKS, (V + 31) / 32) * @sizeOf(f32)),
            .argmax_blk_idx_gpu = try hip_ctx.malloc(@max(@as(usize, 8) * ARGMAX_BLOCKS, (V + 31) / 32) * @sizeOf(u32)),
            .argmax_blk_sum_gpu = try hip_ctx.malloc(8 * ARGMAX_BLOCKS * @sizeOf(f32)),
            .prune_seed_idx_gpu = try hip_ctx.malloc(2 * @sizeOf(u32)),
            .prune_meta_gpu = try hip_ctx.malloc(3 * @sizeOf(f32)),
            .verify_pairs_gpu = try hip_ctx.malloc(16 * @sizeOf(u32)),
            .verify_pairs_host = @ptrCast(@alignCast(verify_pairs_raw)),
            .commit_pos_gpu = commit_pos_gpu,
            .commit_pos_host = @ptrCast(@alignCast(commit_pos_raw)),
        };

        self.commit_pos_host.* = 0;
        // Pre-allocate taps & ctx scratch (`cap = 512`, ~22.7 MiB) so cold/cached HTTP turns
        // never incur runtime hipMalloc/hipFree sync stalls or invalidate commit_graphs[0..3]!
        _ = try self.ensureTapsBuffer(512);
        try self.ensureCtxScratch(512);

        std.log.info("[DSpark] Loaded mtp.safetensors (W8A16 INT8 3-layer draft + exact BF16 Markov RNN + W8A16 draft LM head, block=8, gamma={d})", .{cfg.verify_gamma});
        return self;
    }

    pub fn deinit(self: *DsparkEngine) void {
        self.synced_tokens.deinit(self.allocator);
        if (self.ctx_mix_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.ctx_k_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.ctx_v_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.taps_gpu) |p| self.hip_ctx.free(p) catch {};
        if (self.trace_blob_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.trace_blob_gpu = null;
        }
        if (self.trace_slots.len > 0) {
            self.allocator.free(self.trace_slots);
            self.trace_slots = &.{};
        }
        if (self.sconv_descs_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.sconv_descs_gpu = null;
        }
        if (self.swa_bak_blob_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.swa_bak_blob_gpu = null;
        }
        if (self.swa_bak_slots.len > 0) {
            self.allocator.free(self.swa_bak_slots);
            self.swa_bak_slots = &.{};
        }
        self.trace_visits = 0;
        self.trace_kv_hash = 0;
        self.sconv_descs_count = 0;

        if (self.propose_graph_exec) |exec| {
            self.hip_ctx.graphExecDestroy(exec) catch {};
            self.propose_graph_exec = null;
        }
        for (&self.commit_graphs) |*cg| {
            if (cg.*) |exec| {
                self.hip_ctx.graphExecDestroy(exec) catch {};
                cg.* = null;
            }
        }
        self.hip_ctx.hostFree(@ptrCast(self.draft_toks_host)) catch {};
        self.hip_ctx.hostFree(@ptrCast(self.verify_pairs_host)) catch {};
        self.hip_ctx.hostFree(@ptrCast(self.propose_in_host)) catch {};
        self.hip_ctx.hostFree(@ptrCast(self.commit_pos_host)) catch {};

        const scratch = [_]*anyopaque{
            self.f_rnn_gpu,          self.propose_in_gpu,   self.commit_pos_gpu,
            self.block_h_gpu,
            self.block_norm_gpu,     self.block_q_gpu,      self.block_k_gpu,
            self.block_v_gpu,        self.block_attn_o_gpu, self.block_proj_gpu,
            self.block_gate_gpu,     self.block_up_gpu,     self.block_act_gpu,
            self.draft_hidden_gpu,   self.base_logits_f32_gpu,
            self.rnn_state_a_gpu,    self.rnn_state_b_gpu,  self.rnn_proj_out_gpu,
            self.rnn_static_gpu,     self.rnn_latent_gpu,   self.draft_toks_gpu,   self.argmax_blk_val_gpu,
            self.argmax_blk_idx_gpu, self.argmax_blk_sum_gpu, self.prune_seed_idx_gpu,
            self.prune_meta_gpu,     self.verify_pairs_gpu,
            self.fuse_alpha_gpu,     self.mask_embed_gpu,   self.norm_w_gpu,
            self.markov_dflare_norm_w, self.markov_w1_gpu,  self.rnn_proj_w_gpu,
            self.rnn_proj_b_gpu,     self.hidden_out_w_gpu,
            self.hidden_out_b_gpu,   self.fold_w_i8_gpu,    self.fold_scale_gpu,
            self.fold_norm_gpu,      self.fold_b_gpu,       self.lm_head_i8_gpu,
            self.lm_head_scale_gpu,
        };
        for (scratch) |p| self.hip_ctx.free(p) catch {};
        for (0..3) |i| {
            self.hip_ctx.free(self.kv_k[i]) catch {};
            self.hip_ctx.free(self.kv_v[i]) catch {};
            self.layers[i].deinit(self.hip_ctx);
        }
        self.hip_ctx.moduleUnload(self.mod) catch {};
        self.allocator.destroy(self);
    }

    pub fn invalidateSync(self: *DsparkEngine) void {
        self.ctx_len = 0;
        self.synced_tokens.clearRetainingCapacity();
    }

    /// Check whether `dspark_kv` currently holds the exact prefix `tokens[0..prefix_len]`.
    pub fn hasSyncedPrefix(self: *const DsparkEngine, tokens: []const u32, prefix_len: u32) bool {
        if (prefix_len == 0) return true;
        if (self.synced_tokens.items.len < prefix_len) return false;
        return std.mem.eql(u32, self.synced_tokens.items[0..prefix_len], tokens[0..prefix_len]);
    }

    pub fn recordSyncedTokens(self: *DsparkEngine, prefix_len: u32, appended: []const u32) !void {
        if (prefix_len == 0) {
            self.synced_tokens.clearRetainingCapacity();
        } else if (prefix_len <= self.synced_tokens.items.len) {
            self.synced_tokens.shrinkRetainingCapacity(prefix_len);
        } else {
            self.invalidateSync();
            return;
        }
        try self.synced_tokens.appendSlice(self.allocator, appended);
        self.ctx_len = @intCast(self.synced_tokens.items.len);
    }

    pub fn ensureTapsBuffer(self: *DsparkEngine, T: u32) !*anyopaque {
        if (self.taps_buf_cap < T or self.taps_gpu == null) {
            if (self.taps_gpu) |old| {
                self.hip_ctx.free(old) catch {};
                self.taps_gpu = null;
                self.taps_buf_cap = 0;
            }
            const cap = @max(T, 64);
            const bytes = @as(usize, cap) * 4 * self.cfg.hidden_size * @sizeOf(u16);
            self.taps_gpu = try self.hip_ctx.malloc(bytes);
            self.taps_buf_cap = cap;
        }
        return self.taps_gpu.?;
    }

    fn ensureCtxScratch(self: *DsparkEngine, T: u32) !void {
        if (self.ctx_buf_cap >= T and self.ctx_mix_gpu != null) return;
        for (&self.commit_graphs, 0..) |*cg, i| {
            if (cg.*) |exec| {
                self.hip_ctx.graphExecDestroy(exec) catch {};
                cg.* = null;
                self.commit_graph_taps[i] = 0;
                self.commit_graph_mix[i] = 0;
            }
        }
        if (self.ctx_mix_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.ctx_mix_gpu = null;
        }
        if (self.ctx_k_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.ctx_k_gpu = null;
        }
        if (self.ctx_v_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.ctx_v_gpu = null;
        }
        self.ctx_buf_cap = 0;
        const cap = @max(T, 64);
        const kv_dim = @as(usize, self.cfg.num_key_value_heads) * self.cfg.head_dim;
        self.ctx_mix_gpu = try self.hip_ctx.malloc(3 * @as(usize, cap) * self.cfg.hidden_size * @sizeOf(u16));
        self.ctx_k_gpu = try self.hip_ctx.malloc(3 * @as(usize, cap) * kv_dim * @sizeOf(u16));
        self.ctx_v_gpu = try self.hip_ctx.malloc(3 * @as(usize, cap) * kv_dim * @sizeOf(u16));
        self.ctx_buf_cap = cap;
    }

    /// Ensure reusable GPU rollback trace buffers match `kv_cache` dimensions (`~10.4 MiB` total).
    pub fn ensureRollbackBuffers(self: *DsparkEngine, kv_cache: *const HybridKvCache) !void {
        const n_visits = kv_cache.conv_slots.len;
        // Full FNV-1a hash over ALL conv_slots + kv_slots pointers so reallocating a temporary
        // `owned_kv` that happens to reuse `conv_slots[0].k_state` never reuses stale `sconv_descs_gpu`!
        var kv_hash: u64 = 14695981039346656037;
        const mix = struct {
            inline fn step(acc: *u64, v: u64) void {
                acc.* ^= v;
                acc.* *%= 1099511628211;
            }
        }.step;
        mix(&kv_hash, kv_cache.kv_slots.len);
        mix(&kv_hash, kv_cache.conv_slots.len);
        for (kv_cache.kv_slots) |s| {
            mix(&kv_hash, @intFromPtr(s.k_gpu));
            mix(&kv_hash, @intFromPtr(s.v_gpu));
            mix(&kv_hash, s.capacity);
        }
        for (kv_cache.conv_slots) |c| {
            mix(&kv_hash, @intFromPtr(c.k_state));
            mix(&kv_hash, @intFromPtr(c.v_state));
            mix(&kv_hash, @intFromPtr(c.attn_state));
            mix(&kv_hash, @intFromPtr(c.mlp_state));
        }
        if (self.trace_visits == n_visits and self.trace_kv_hash == kv_hash and self.trace_blob_gpu != null and self.sconv_descs_gpu != null) return;

        if (self.trace_blob_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.trace_blob_gpu = null;
        }
        if (self.trace_slots.len > 0) {
            self.allocator.free(self.trace_slots);
            self.trace_slots = &.{};
        }
        if (self.sconv_descs_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.sconv_descs_gpu = null;
        }
        if (self.swa_bak_blob_gpu) |p| {
            self.hip_ctx.free(p) catch {};
            self.swa_bak_blob_gpu = null;
        }
        if (self.swa_bak_slots.len > 0) {
            self.allocator.free(self.swa_bak_slots);
            self.swa_bak_slots = &.{};
        }
        self.trace_visits = 0;
        self.trace_kv_hash = 0;
        self.sconv_descs_count = 0;

        const B: usize = self.cfg.block_size;
        const K_conv: u32 = kv_cache.cfg.sconv_kernel_size;
        const nm1: usize = @max(@as(usize, K_conv) - 1, 1);
        var total_trace_bytes: usize = 0;
        for (kv_cache.conv_slots) |c| {
            const kv_dim = c.kv_state_bytes / (nm1 * @sizeOf(f32));
            const hid_dim = c.hidden_state_bytes / (nm1 * @sizeOf(f32));
            total_trace_bytes += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes;
            total_trace_bytes += 2 * B * kv_dim * @sizeOf(u16);
            total_trace_bytes += 2 * B * hid_dim * @sizeOf(u16);
        }
        const blob = try self.hip_ctx.malloc(total_trace_bytes);
        errdefer self.hip_ctx.free(blob) catch {};

        const slots = try self.allocator.alloc(SconvVisitTrace, n_visits);
        errdefer self.allocator.free(slots);
        var off: usize = 0;
        for (kv_cache.conv_slots, 0..) |c, i| {
            const kv_dim = c.kv_state_bytes / (nm1 * @sizeOf(f32));
            const hid_dim = c.hidden_state_bytes / (nm1 * @sizeOf(f32));
            const kv_in_bytes = B * kv_dim * @sizeOf(u16);
            const h_in_bytes = B * hid_dim * @sizeOf(u16);
            slots[i] = .{
                .k_saved = hip.ptrAdd(blob, off).?,
                .v_saved = hip.ptrAdd(blob, off + c.kv_state_bytes).?,
                .attn_saved = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes).?,
                .mlp_saved = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes + c.hidden_state_bytes).?,
                .k_inputs = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes).?,
                .v_inputs = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes + kv_in_bytes).?,
                .attn_inputs = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes + 2 * kv_in_bytes).?,
                .mlp_inputs = hip.ptrAdd(blob, off + 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes + 2 * kv_in_bytes + h_in_bytes).?,
            };
            off += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes + 2 * kv_in_bytes + 2 * h_in_bytes;
        }

        // SWA ring backup buffers for all local KV slots (`~0.75 MiB`)
        var n_local: usize = 0;
        var total_swa_bytes: usize = 0;
        for (kv_cache.kv_slots) |s| {
            if (s.is_local) {
                n_local += 1;
                total_swa_bytes += 2 * B * @as(usize, s.num_kv_heads) * s.head_dim * @sizeOf(u16);
            }
        }
        var swa_blob: ?*anyopaque = null;
        errdefer if (swa_blob) |sb| self.hip_ctx.free(sb) catch {};
        var swa_slots: []SwaBackupSlot = &.{};
        errdefer if (swa_slots.len > 0) self.allocator.free(swa_slots);
        if (n_local > 0) {
            swa_blob = try self.hip_ctx.malloc(total_swa_bytes);
            swa_slots = try self.allocator.alloc(SwaBackupSlot, n_local);
            var si: usize = 0;
            var soff: usize = 0;
            for (kv_cache.kv_slots, 0..) |s, idx| {
                if (!s.is_local) continue;
                const stride: u32 = s.num_kv_heads * s.head_dim;
                const bbytes = B * @as(usize, stride) * @sizeOf(u16);
                swa_slots[si] = .{
                    .slot_idx = idx,
                    .k_bak = hip.ptrAdd(swa_blob.?, soff).?,
                    .v_bak = hip.ptrAdd(swa_blob.?, soff + bbytes).?,
                    .stride = stride,
                };
                soff += 2 * bbytes;
                si += 1;
            }
        }

        // Build persistent GPU descriptor table (`n_visits * 4` entries) for 1-launch save & 1-launch rewind!
        const host_descs = try self.allocator.alloc(SconvBatchDesc, n_visits * 4);
        defer self.allocator.free(host_descs);
        for (kv_cache.conv_slots, 0..) |c, i| {
            const tr = slots[i];
            const kv_dim: u32 = @intCast(c.kv_state_bytes / (nm1 * @sizeOf(f32)));
            const hid_dim: u32 = @intCast(c.hidden_state_bytes / (nm1 * @sizeOf(f32)));
            host_descs[i * 4 + 0] = .{ .live_state = c.k_state.?, .saved_state = tr.k_saved, .step_x = tr.k_inputs, .C = kv_dim, .K = K_conv };
            host_descs[i * 4 + 1] = .{ .live_state = c.v_state.?, .saved_state = tr.v_saved, .step_x = tr.v_inputs, .C = kv_dim, .K = K_conv };
            host_descs[i * 4 + 2] = .{ .live_state = c.attn_state.?, .saved_state = tr.attn_saved, .step_x = tr.attn_inputs, .C = hid_dim, .K = K_conv };
            host_descs[i * 4 + 3] = .{ .live_state = c.mlp_state.?, .saved_state = tr.mlp_saved, .step_x = tr.mlp_inputs, .C = hid_dim, .K = K_conv };
        }
        const descs_gpu = try uploadBytes(self.hip_ctx, std.mem.sliceAsBytes(host_descs));

        self.trace_visits = n_visits;
        self.trace_kv_hash = kv_hash;
        self.trace_blob_gpu = blob;
        self.trace_slots = slots;
        self.sconv_descs_gpu = descs_gpu;
        self.sconv_descs_count = @intCast(n_visits * 4);
        self.swa_bak_blob_gpu = swa_blob;
        self.swa_bak_slots = swa_slots;
    }

    pub fn savePreStepRollbackState(self: *DsparkEngine, kv_cache: *const HybridKvCache, pos_offset: u32, verify_t: u32, stream: hip.hipStream_t) !void {
        try self.ensureRollbackBuffers(kv_cache);
        // 1 launch saves ALL 48*4 ShortConv slots (instead of 192 separate hipMemcpyAsync calls!)
        var d_ptr: *const anyopaque = self.sconv_descs_gpu.?;
        var n_v = self.sconv_descs_count;
        var p_save = [_]?*anyopaque{ @ptrCast(&d_ptr), @ptrCast(&n_v) };
        try self.hip_ctx.launchKernel(self.fn_sconv_save_all, .{ 4, n_v, 1 }, .{ 256, 1, 1 }, 0, stream, &p_save);

        // Only need SWA ring backup when `pos_offset + verify_t > sliding_window_size`
        if (pos_offset + verify_t > self.cfg.sliding_window_size) {
            for (self.swa_bak_slots) |sb| {
                const slot = &kv_cache.kv_slots[sb.slot_idx];
                try self.launchSwaRingBackupRestore(slot.k_gpu.?, slot.v_gpu.?, sb.k_bak, sb.v_bak, pos_offset, 0, verify_t, slot.capacity, sb.stride, 0, stream);
            }
        }
    }

    pub fn rollbackToCommitLen(self: *DsparkEngine, kv_cache: *HybridKvCache, pos_offset: u32, verify_t: u32, commit_len: u32, stream: hip.hipStream_t) !void {
        if (commit_len >= verify_t) return;
        // 1. Single-launch exact ShortConv 3-tap history rewind for ALL 48*4 slots!
        var d_ptr: *const anyopaque = self.sconv_descs_gpu.?;
        var n_v = self.sconv_descs_count;
        var cl_v = commit_len;
        var p_rew = [_]?*anyopaque{ @ptrCast(&d_ptr), @ptrCast(&n_v), @ptrCast(&cl_v) };
        const grid_x: u32 = @max(@as(u32, 1), ((kv_cache.cfg.hidden_size + 3) / 4 + 255) / 256);
        try self.hip_ctx.launchKernel(self.fn_sconv_rewind_all, .{ grid_x, n_v, 1 }, .{ 256, 1, 1 }, 0, stream, &p_rew);
        // 2. Restore overwritten SWA ring rows if past window wrap
        if (pos_offset + verify_t > self.cfg.sliding_window_size) {
            const restore_cnt = verify_t - commit_len;
            for (self.swa_bak_slots) |sb| {
                const slot = &kv_cache.kv_slots[sb.slot_idx];
                try self.launchSwaRingBackupRestore(slot.k_gpu.?, slot.v_gpu.?, sb.k_bak, sb.v_bak, pos_offset, commit_len, restore_cnt, slot.capacity, sb.stride, 1, stream);
            }
        }
    }

    pub fn captureTapF32(self: *const DsparkEngine, src_f32: *const anyopaque, taps_bf16: *anyopaque, T: u32, tap_idx: u32, stream: hip.hipStream_t) !void {
        const D = self.cfg.hidden_size;
        var s = src_f32;
        var dst = taps_bf16;
        var t_v = T;
        var d_v = D;
        var idx_v = tap_idx;
        var params = [_]?*anyopaque{ @ptrCast(&s), @ptrCast(&dst), @ptrCast(&t_v), @ptrCast(&d_v), @ptrCast(&idx_v) };
        const vec4 = ((D & 3) == 0) and ((@intFromPtr(src_f32) & 15) == 0) and ((@intFromPtr(taps_bf16) & 7) == 0);
        const total = if (vec4) (@as(u64, T) * (D >> 2)) else (@as(u64, T) * D);
        const grid_x = @as(u32, @intCast((total + 255) / 256));
        try self.hip_ctx.launchKernel(self.fn_capture_tap_f32, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn captureTapBf16(self: *const DsparkEngine, src_bf16: *const anyopaque, taps_bf16: *anyopaque, T: u32, tap_idx: u32, stream: hip.hipStream_t) !void {
        const D = self.cfg.hidden_size;
        var s = src_bf16;
        var dst = taps_bf16;
        var t_v = T;
        var d_v = D;
        var idx_v = tap_idx;
        var params = [_]?*anyopaque{ @ptrCast(&s), @ptrCast(&dst), @ptrCast(&t_v), @ptrCast(&d_v), @ptrCast(&idx_v) };
        const vec8 = ((D & 7) == 0) and (((@intFromPtr(src_bf16) | @intFromPtr(taps_bf16)) & 15) == 0);
        const total = if (vec8) (@as(u64, T) * (D >> 3)) else (@as(u64, T) * D);
        const grid_x = @as(u32, @intCast((total + 255) / 256));
        try self.hip_ctx.launchKernel(self.fn_capture_tap_bf16, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// Write target hidden taps `[T, 4, D]` into all 3 DSpark context KV caches at `pos_offset..pos_offset+T`
    /// and update `f_rnn` from row `T - 1` (the last committed token)!
    /// Fused 3-layer parallel path: 13 serial launches -> 3 high-occupancy launches for `T <= 8`!
    pub fn commitTargetTaps(
        self: *DsparkEngine,
        taps_gpu: *const anyopaque,
        pos_offset: u32,
        T: u32,
        blas: *rocm.HipBlasLt,
        stream: hip.hipStream_t,
    ) !void {
        if (T == 0) return;
        try self.ensureCtxScratch(T);
        const D = self.cfg.hidden_size;
        const H_kv = self.cfg.num_key_value_heads;
        const D_h = self.cfg.head_dim;
        const kv_dim = H_kv * D_h;

        // HIP-Graphed 1-launch commitTargetTaps fast path for speculative decode commit_len in 1..4!
        if (T >= 1 and T <= 4 and (D % 8 == 0)) {
            const gi = T - 1;
            const taps_addr = @intFromPtr(taps_gpu);
            const mix_addr = @intFromPtr(self.ctx_mix_gpu.?);
            self.commit_pos_host.* = pos_offset;
            try self.hip_ctx.memcpyAsync(self.commit_pos_gpu, @ptrCast(self.commit_pos_host), @sizeOf(u32), .HostToDevice, stream);

            if (self.commit_graphs[gi] != null and self.commit_graph_taps[gi] == taps_addr and self.commit_graph_mix[gi] == mix_addr) {
                try self.hip_ctx.graphLaunch(self.commit_graphs[gi], stream);
            } else {
                if (self.commit_graphs[gi]) |old_exec| {
                    self.hip_ctx.graphExecDestroy(old_exec) catch {};
                    self.commit_graphs[gi] = null;
                }
                try self.hip_ctx.streamBeginCapture(stream, .ThreadLocal);
                var capturing = true;
                errdefer if (capturing) {
                    if (self.hip_ctx.streamEndCapture(stream)) |g| {
                        self.hip_ctx.graphDestroy(g) catch {};
                    } else |_| {}
                };
                try self.launchMixRmsNormAll4(taps_gpu, self.ctx_mix_gpu.?, T, stream);
                try self.launchSmallMKvCtx3Layer(self.ctx_mix_gpu.?, self.ctx_k_gpu.?, self.commit_pos_gpu, 0, T, kv_dim, D, stream);
                try self.launchQkNormRopeWriteKvCtx3Layer(self.ctx_k_gpu.?, self.ctx_v_gpu.?, self.commit_pos_gpu, 0, T, 0, stream);
                const graph = try self.hip_ctx.streamEndCapture(stream);
                capturing = false;
                defer self.hip_ctx.graphDestroy(graph) catch {};
                const exec = try self.hip_ctx.graphInstantiate(graph);
                self.commit_graphs[gi] = exec;
                self.commit_graph_taps[gi] = taps_addr;
                self.commit_graph_mix[gi] = mix_addr;
                try self.hip_ctx.graphLaunch(exec, stream);
            }
            self.ctx_len = pos_offset + T;
            return;
        }

        // 1. All 3 draft layers' ctx_mix + f_rnn in 1 single kernel launch
        try self.launchMixRmsNormAll4(taps_gpu, self.ctx_mix_gpu.?, T, stream);

        // 2. K/V context projections across all 3 layers
        const use_fused_3l = (T <= 8 and (D % 8 == 0));
        const use_wmma_3l = (!use_fused_3l and (D % 32 == 0) and (kv_dim % 64 == 0));
        if (use_fused_3l) {
            // 768 WGs across all 96 CUs simultaneously; writes V directly into draft kv_v[0..2]!
            try self.launchSmallMKvCtx3Layer(self.ctx_mix_gpu.?, self.ctx_k_gpu.?, null, pos_offset, T, kv_dim, D, stream);
        } else if (use_wmma_3l) {
            // 1-launch RDNA3 Wave32 WMMA across all 3 layers (zero cold hipBLASLt heuristic stalls, direct V ring scatter!)
            try self.launchKvCtxWmma3Layer(self.ctx_mix_gpu.?, self.ctx_k_gpu.?, null, pos_offset, T, kv_dim, D, stream);
        } else {
            const mix_stride_bytes = @as(usize, T) * D * @sizeOf(u16);
            const kv_stride_bytes = @as(usize, T) * kv_dim * @sizeOf(u16);
            for (0..3) |li| {
                const mix_li = hip.constPtrAdd(self.ctx_mix_gpu.?, li * mix_stride_bytes).?;
                const k_li = hip.ptrAdd(self.ctx_k_gpu.?, li * kv_stride_bytes).?;
                const v_li = hip.ptrAdd(self.ctx_v_gpu.?, li * kv_stride_bytes).?;
                try blas.gemmBf16(T, kv_dim, D, 1.0, mix_li, false, self.layers[li].k_proj_ctx.?, true, 0.0, k_li, stream);
                try blas.gemmBf16(T, kv_dim, D, 1.0, mix_li, false, self.layers[li].v_proj_ctx.?, true, 0.0, v_li, stream);
            }
        }

        // 3. Fused 3-layer per-head K-RMSNorm + NeoX RoPE + direct scatter into draft kv_k/kv_v rings!
        try self.launchQkNormRopeWriteKvCtx3Layer(
            self.ctx_k_gpu.?,
            self.ctx_v_gpu.?,
            null,
            pos_offset,
            T,
            if (use_fused_3l or use_wmma_3l) 0 else 1,
            stream,
        );

        self.ctx_len = pos_offset + T;
    }

    /// Emit the full 3-layer bidirectional block draft (`B=8`) + `gamma`-step folded Markov RNN
    /// using fused Wave32 kernels (zero hipBLASLt calls, 100% HIP Graph capturable!).
    fn emitProposeBlockKernels(
        self: *DsparkEngine,
        lm_head_w: *const anyopaque,
        gamma: u32,
        stream: hip.hipStream_t,
    ) !void {
        const D = self.cfg.hidden_size;
        const B = self.cfg.block_size; // 8
        const H_q = self.cfg.num_attention_heads;
        const H_kv = self.cfg.num_key_value_heads;
        const D_h = self.cfg.head_dim;
        const I = self.cfg.intermediate_size;
        const V = self.unpadded_vocab_size;

        const pos_ptr: *const anyopaque = self.propose_meta_gpu;
        const ctx_len_ptr: *const anyopaque = hip.constPtrAdd(self.propose_meta_gpu, @sizeOf(u32)).?;
        const anchor_tok_ptr: *const anyopaque = hip.constPtrAdd(self.propose_meta_gpu, 2 * @sizeOf(u32)).?;

        // 1. Build `[anchor, mask x 7]`, copy `anchor_tok -> draft_toks[0]`, and zero `rnn_state_a_gpu` in 1 launch
        try self.launchPrepareBlockEmbed(self.anchor_embed_gpu, self.mask_embed_gpu, self.block_h_gpu, self.rnn_state_a_gpu, anchor_tok_ptr, self.draft_toks_gpu, B, stream);

        const use_m3_fast = (gamma == 3 and (D % 8 == 0) and (I % 8 == 0) and ((H_q * D_h) % 8 == 0));

        // 2. 3 dense W8A16 INT8 Qwen3-style draft layers (Layers 0-1 full B=8; Layer 2 exact pruned M=3 rows 1..3!)
        for (0..3) |li| {
            const lw = &self.layers[li];
            const prev_mlp_delta: ?*const anyopaque = if (li == 0) null else self.block_proj_gpu;
            try self.launchResAddRmsNorm(self.block_h_gpu, prev_mlp_delta, lw.input_layernorm_w.?, self.block_norm_gpu, B, stream);

            try self.launchB8QkvI8(
                self.block_norm_gpu,
                lw.q_proj.data.?,
                lw.k_proj.data.?,
                lw.v_proj.data.?,
                lw.q_proj.scale.?,
                lw.k_proj.scale.?,
                lw.v_proj.scale.?,
                self.block_q_gpu,
                self.block_k_gpu,
                self.block_v_gpu,
                H_q * D_h,
                H_kv * D_h,
                D,
                stream,
            );
            try self.launchQkNormRope(self.block_q_gpu, self.block_k_gpu, lw.q_norm_w.?, lw.k_norm_w.?, pos_ptr, 0, B, stream);

            if (li == 2 and use_m3_fast) {
                // Exact Layer-2 pruning: K/V attend over all 8 bidirectional block tokens, but only
                // query rows 1..3 are ever consumed by o_proj -> MLP -> final norm -> draft_hidden[1..3]!
                try self.launchBlockAttn(
                    self.block_q_gpu,
                    self.block_k_gpu,
                    self.block_v_gpu,
                    self.kv_k[li],
                    self.kv_v[li],
                    self.block_attn_o_gpu,
                    ctx_len_ptr,
                    0,
                    B,
                    1,
                    3,
                    self.kv_cap[li],
                    self.cfg.swaWindow(@intCast(li)),
                    stream,
                );
                const o_row1 = hip.constPtrAdd(self.block_attn_o_gpu, @as(usize, H_q * D_h) * @sizeOf(u16)).?;
                const proj_row1 = hip.ptrAdd(self.block_proj_gpu, @as(usize, D) * @sizeOf(u16)).?;
                const h_row1 = hip.ptrAdd(self.block_h_gpu, @as(usize, D) * @sizeOf(u16)).?;
                const norm_row1 = hip.ptrAdd(self.block_norm_gpu, @as(usize, D) * @sizeOf(u16)).?;
                const act_row1 = hip.ptrAdd(self.block_act_gpu, @as(usize, I) * @sizeOf(u16)).?;
                const dh_row1_mut = hip.ptrAdd(self.draft_hidden_gpu, @as(usize, D) * @sizeOf(u16)).?;

                try self.launchM3GemmI8(o_row1, lw.o_proj.data.?, lw.o_proj.scale.?, proj_row1, D, H_q * D_h, stream);
                try self.launchResAddRmsNorm(h_row1, proj_row1, lw.post_attention_layernorm_w.?, norm_row1, 3, stream);
                try self.launchM3GateUpSwigluI8(norm_row1, lw.gate_proj.data.?, lw.up_proj.data.?, lw.gate_proj.scale.?, lw.up_proj.scale.?, act_row1, I, D, stream);
                try self.launchM3GemmI8(act_row1, lw.down_proj.data.?, lw.down_proj.scale.?, proj_row1, D, I, stream);
                try self.launchResAddRmsNorm(h_row1, proj_row1, self.norm_w_gpu, dh_row1_mut, 3, stream);
            } else {
                try self.launchBlockAttn(
                    self.block_q_gpu,
                    self.block_k_gpu,
                    self.block_v_gpu,
                    self.kv_k[li],
                    self.kv_v[li],
                    self.block_attn_o_gpu,
                    ctx_len_ptr,
                    0,
                    B,
                    0,
                    B,
                    self.kv_cap[li],
                    self.cfg.swaWindow(@intCast(li)),
                    stream,
                );
                try self.launchB8GemmI8(self.block_attn_o_gpu, lw.o_proj.data.?, lw.o_proj.scale.?, self.block_proj_gpu, D, H_q * D_h, stream);

                try self.launchResAddRmsNorm(self.block_h_gpu, self.block_proj_gpu, lw.post_attention_layernorm_w.?, self.block_norm_gpu, B, stream);
                try self.launchB8GateUpSwigluI8(self.block_norm_gpu, lw.gate_proj.data.?, lw.up_proj.data.?, lw.gate_proj.scale.?, lw.up_proj.scale.?, self.block_act_gpu, I, D, stream);
                try self.launchB8GemmI8(self.block_act_gpu, lw.down_proj.data.?, lw.down_proj.scale.?, self.block_proj_gpu, D, I, stream);
            }
        }

        if (use_m3_fast) {
            // 3. Fused M=3 static Markov projection (reads W_hid + W_frnn ONCE for k=0,1,2 -> saves 16.1 MB!)
            //    + Persistent 384-WG zero-bubble u32x4 W8A16 M=3 LM Head (emits k=0 tok + k=1,2 prune seeds!)
            const dh_row1 = hip.constPtrAdd(self.draft_hidden_gpu, @as(usize, D) * @sizeOf(u16)).?;
            const dh_row2 = hip.constPtrAdd(self.draft_hidden_gpu, 2 * @as(usize, D) * @sizeOf(u16)).?;
            const tok0_ptr = self.draft_toks_gpu;
            const tok1_ptr = hip.ptrAdd(self.draft_toks_gpu, @sizeOf(u32)).?;

            try self.launchRnnStaticM3(tok0_ptr, dh_row1, stream);
            if (self.cfg.markov_rank == 256) {
                // Fused k=0 RNN gates (state_in == 0) + hidden_out projection in 1 launch (zero global latent round-trip!)
                try self.launchRnnGatesFuseHiddenOutK0(self.rnn_state_b_gpu, dh_row1, self.block_norm_gpu, stream);
            } else {
                try self.launchRnnGates(self.rnn_state_a_gpu, self.rnn_state_b_gpu, null, null, null, stream);
                // Reuse block_norm_gpu[0..D) as eff_h0 scratch (zero extra VRAM!)
                try self.launchFuseHiddenOut(dh_row1, self.rnn_latent_gpu, self.block_norm_gpu, stream);
            }
            const lm_blocks = try self.launchM3LmHeadFusedK0I8(self.block_norm_gpu, dh_row2, self.lm_head_i8_gpu, self.lm_head_scale_gpu, self.fold_b_gpu, self.base_logits_f32_gpu, V, D, stream);
            try self.launchArgmaxStage2M3(lm_blocks, tok1_ptr, self.prune_seed_idx_gpu, stream);

            // 4. Only 2 remaining exact Cauchy-Schwarz pruned W8A16 folded Markov RNN steps (k = 1, 2!)
            //    Uses L2-resident 0.78 MB dynamic projection (`[W_state, W_emb] + precomputed static`)!
            var cur_st = self.rnn_state_b_gpu;
            var nxt_st = self.rnn_state_a_gpu;
            const static_stride_bytes: usize = 3 * @as(usize, self.cfg.markov_rank) * @sizeOf(f32);
            for (1..gamma) |k| {
                const prev_tok_ptr = hip.constPtrAdd(self.draft_toks_gpu, k * @sizeOf(u32)).?;
                const out_tok_ptr = hip.ptrAdd(self.draft_toks_gpu, (k + 1) * @sizeOf(u32)).?;
                const static_k = hip.constPtrAdd(self.rnn_static_gpu, (k - 1) * static_stride_bytes).?;
                const base_k = hip.constPtrAdd(self.base_logits_f32_gpu, (k - 1) * @as(usize, V) * @sizeOf(f32)).?;
                const seed_k = hip.constPtrAdd(self.prune_seed_idx_gpu, (k - 1) * @sizeOf(u32)).?;

                try self.launchRnnDynGemv(cur_st, prev_tok_ptr, static_k, stream);
                try self.launchRnnGates(cur_st, nxt_st, base_k, seed_k, self.prune_meta_gpu, stream);
                try self.launchFoldedArgmaxI8(base_k, self.fold_norm_gpu, self.prune_meta_gpu, null, out_tok_ptr, stream);

                std.mem.swap(*anyopaque, &cur_st, &nxt_st);
            }
            return;
        }

        // Generic fallback for gamma != 3:
        try self.launchResAddRmsNorm(self.block_h_gpu, self.block_proj_gpu, self.norm_w_gpu, self.draft_hidden_gpu, B, stream);

        const dh_row1 = hip.constPtrAdd(self.draft_hidden_gpu, @as(usize, D) * @sizeOf(u16)).?;
        try self.launchSmallMGemmToF32(dh_row1, lm_head_w, self.fold_b_gpu, self.base_logits_f32_gpu, gamma, V, D, stream);

        var cur_st = self.rnn_state_a_gpu;
        var nxt_st = self.rnn_state_b_gpu;

        for (0..gamma) |k| {
            const prev_tok_ptr = hip.constPtrAdd(self.draft_toks_gpu, k * @sizeOf(u32)).?;
            const out_tok_ptr = hip.ptrAdd(self.draft_toks_gpu, (k + 1) * @sizeOf(u32)).?;
            const hid_k = hip.constPtrAdd(self.draft_hidden_gpu, (k + 1) * @as(usize, D) * @sizeOf(u16)).?;
            const base_k = hip.constPtrAdd(self.base_logits_f32_gpu, k * @as(usize, V) * @sizeOf(f32)).?;

            try self.launchRnnProjGemv(if (k == 0) null else cur_st, prev_tok_ptr, hid_k, stream);
            try self.launchRnnGates(cur_st, nxt_st, null, null, null, stream);
            try self.launchFoldedArgmaxI8(base_k, null, null, null, out_tok_ptr, stream);

            std.mem.swap(*anyopaque, &cur_st, &nxt_st);
        }
    }

    /// Run 3-layer bidirectional block draft (`B=8`) + 7-step folded Markov RNN -> returns 7 draft tokens!
    /// Captures and replays the entire 55-kernel proposal sequence as a single HIP Graph!
    pub fn proposeBlock(
        self: *DsparkEngine,
        anchor_embed_host_bf16: []const u16,
        anchor_tok: u32,
        pos_offset: u32,
        lm_head_w: *const anyopaque,
        blas: *rocm.HipBlasLt,
        stream: hip.hipStream_t,
    ) ![7]u32 {
        _ = blas;
        const D = self.cfg.hidden_size;
        const B = self.cfg.block_size; // 8
        const gamma = @min(self.cfg.verify_gamma, B - 1);
        const lm_addr = @intFromPtr(lm_head_w);
        if (lm_addr != self.lm_head_i8_src_addr) {
            try launchQuantizeBf16ToI8Raw(self.hip_ctx, self.fn_quantize_bf16_to_i8, lm_head_w, self.lm_head_i8_gpu, self.lm_head_scale_gpu, null, self.unpadded_vocab_size, D, stream);
            self.lm_head_i8_src_addr = lm_addr;
        }

        // 1. Single pinned H2D upload: anchor embedding + `{pos_offset, ctx_len, anchor_tok}` metadata
        const embed_bytes = @as(usize, D) * @sizeOf(u16);
        const dst_embed: [*]u16 = @ptrCast(@alignCast(self.propose_in_host));
        @memcpy(dst_embed[0..D], anchor_embed_host_bf16[0..D]);
        const meta_host: *[3]u32 = @ptrCast(@alignCast(self.propose_in_host + embed_bytes));
        meta_host[0] = pos_offset;
        meta_host[1] = self.ctx_len;
        meta_host[2] = anchor_tok;
        try self.hip_ctx.memcpyAsync(self.propose_in_gpu, @ptrCast(self.propose_in_host), embed_bytes + 3 * @sizeOf(u32), .HostToDevice, stream);

        // 2. Replay cached HIP Graph, or capture on first call / key change
        if (self.propose_graph_exec != null and self.propose_graph_lm_head == lm_addr and self.propose_graph_gamma == gamma) {
            try self.hip_ctx.graphLaunch(self.propose_graph_exec, stream);
        } else {
            if (self.propose_graph_exec) |old_exec| {
                self.hip_ctx.graphExecDestroy(old_exec) catch {};
                self.propose_graph_exec = null;
            }
            try self.hip_ctx.streamBeginCapture(stream, .ThreadLocal);
            var capturing = true;
            errdefer if (capturing) {
                if (self.hip_ctx.streamEndCapture(stream)) |g| {
                    self.hip_ctx.graphDestroy(g) catch {};
                } else |_| {}
            };
            try self.emitProposeBlockKernels(lm_head_w, gamma, stream);
            const graph = try self.hip_ctx.streamEndCapture(stream);
            capturing = false;
            defer self.hip_ctx.graphDestroy(graph) catch {};
            const exec = try self.hip_ctx.graphInstantiate(graph);
            self.propose_graph_exec = exec;
            self.propose_graph_lm_head = lm_addr;
            self.propose_graph_gamma = gamma;
            try self.hip_ctx.graphLaunch(exec, stream);
        }

        // Single small D2H copy for `gamma` draft tokens
        try self.hip_ctx.memcpyAsync(@ptrCast(self.draft_toks_host), self.draft_toks_gpu, (gamma + 1) * @sizeOf(u32), .DeviceToHost, stream);
        try self.hip_ctx.streamSynchronize(stream);

        var out: [7]u32 = .{ 0, 0, 0, 0, 0, 0, 0 };
        for (0..gamma) |k| out[k] = self.draft_toks_host[k + 1];
        return out;
    }

    /// Batched GPU greedy + exact softcap30 logprob for `B <= 8` verified target logit rows `[B, V]`.
    pub fn verifyGreedyBatch(
        self: *DsparkEngine,
        logits_f32_gpu: *const anyopaque,
        B: u32,
        V: u32,
        softcap: f32,
        stream: hip.hipStream_t,
    ) ![8]VerifyPick {
        // Avoid launching idle blocks (for V=201024, V/4=50256 -> only 197 blocks have work;
        // for B=4, 96 blocks/row = 384 total WGs = exact 4 WGs/CU with 4x smaller stage2!).
        const max_useful: u32 = @max(@as(u32, 1), ((V >> 2) + 255) / 256);
        const nb: u32 = if (B >= 4) @min(@as(u32, 96), max_useful) else @min(ARGMAX_BLOCKS, max_useful);

        var lg = logits_f32_gpu;
        var bm = self.argmax_blk_val_gpu;
        var bi = self.argmax_blk_idx_gpu;
        var bs = self.argmax_blk_sum_gpu;
        var b_v = B;
        var v_v = V;
        var sc_v = softcap;
        var p1 = [_]?*anyopaque{ @ptrCast(&lg), @ptrCast(&bm), @ptrCast(&bi), @ptrCast(&bs), @ptrCast(&b_v), @ptrCast(&v_v), @ptrCast(&sc_v) };
        try self.hip_ctx.launchKernel(self.fn_verify_greedy_stage1, .{ nb, B, 1 }, .{ 256, 1, 1 }, 0, stream, &p1);

        var pairs = self.verify_pairs_gpu;
        var nb_v: u32 = nb;
        var p2 = [_]?*anyopaque{ @ptrCast(&bm), @ptrCast(&bi), @ptrCast(&bs), @ptrCast(&pairs), @ptrCast(&b_v), @ptrCast(&nb_v) };
        try self.hip_ctx.launchKernel(self.fn_verify_greedy_stage2, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &p2);

        try self.hip_ctx.memcpyAsync(@ptrCast(self.verify_pairs_host), self.verify_pairs_gpu, @as(usize, B) * 2 * @sizeOf(u32), .DeviceToHost, stream);
        try self.hip_ctx.streamSynchronize(stream);

        var res: [8]VerifyPick = undefined;
        for (&res) |*r| r.* = .{ .token = 0, .logprob = 0.0 };
        for (0..B) |i| {
            res[i] = .{
                .token = self.verify_pairs_host[2 * i],
                .logprob = @bitCast(self.verify_pairs_host[2 * i + 1]),
            };
        }
        return res;
    }

    // ---- Low-level kernel launchers ----

    fn launchMixRmsNorm(self: *const DsparkEngine, taps: *const anyopaque, alpha: *const anyopaque, norm_w: *const anyopaque, out: *anyopaque, T: u32, stream: hip.hipStream_t) !void {
        var a0 = taps;
        var a1 = alpha;
        var a2 = norm_w;
        var a3 = out;
        var a4 = T;
        var a5 = self.cfg.hidden_size;
        var a6 = self.cfg.rms_norm_eps;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6) };
        try self.hip_ctx.launchKernel(self.fn_mix_rmsnorm, .{ T, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchQkNormRope(self: *const DsparkEngine, q: ?*anyopaque, k: *anyopaque, q_nw: ?*const anyopaque, k_nw: *const anyopaque, pos_offset_ptr: ?*const anyopaque, pos_offset_val: u32, T: u32, stream: hip.hipStream_t) !void {
        var a0: ?*anyopaque = q;
        var a1: ?*anyopaque = k;
        var a2: ?*const anyopaque = q_nw;
        var a3: ?*const anyopaque = k_nw;
        var a4: ?*const anyopaque = pos_offset_ptr;
        var a5 = pos_offset_val;
        var a6 = T;
        var a7 = self.cfg.num_attention_heads;
        var a8 = self.cfg.num_key_value_heads;
        var a9 = self.cfg.head_dim;
        var a10 = self.cfg.rms_norm_eps;
        var a11 = self.cfg.rope_theta;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9), @ptrCast(&a10), @ptrCast(&a11) };
        const total_h = if (q != null) (self.cfg.num_attention_heads + self.cfg.num_key_value_heads) else self.cfg.num_key_value_heads;
        try self.hip_ctx.launchKernel(self.fn_qk_norm_rope, .{ T * total_h, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    fn launchWriteKvCtx(self: *const DsparkEngine, k_ctx: *const anyopaque, v_ctx: *const anyopaque, k_cache: *anyopaque, v_cache: *anyopaque, pos_offset: u32, T: u32, cap: u32, stream: hip.hipStream_t) !void {
        var a0 = k_ctx;
        var a1 = v_ctx;
        var a2 = k_cache;
        var a3 = v_cache;
        var a4 = pos_offset;
        var a5 = T;
        var a6 = cap;
        var a7 = self.cfg.num_key_value_heads;
        var a8 = self.cfg.head_dim;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8) };
        const total = @as(u64, T) * self.cfg.num_key_value_heads * self.cfg.head_dim;
        try self.hip_ctx.launchKernel(self.fn_write_kv_ctx, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchMixRmsNormAll4(self: *const DsparkEngine, taps: *const anyopaque, out_mix_3l: *anyopaque, T: u32, stream: hip.hipStream_t) !void {
        var a0 = taps;
        var a1: *const anyopaque = self.fuse_alpha_gpu;
        var a2: *const anyopaque = self.layers[0].dflare_norm_w.?;
        var a3: *const anyopaque = self.layers[1].dflare_norm_w.?;
        var a4: *const anyopaque = self.layers[2].dflare_norm_w.?;
        var a5: *const anyopaque = self.markov_dflare_norm_w;
        var a6 = out_mix_3l;
        var a7 = self.f_rnn_gpu;
        var a8 = T;
        var a9 = self.cfg.hidden_size;
        var a10 = self.cfg.rms_norm_eps;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9), @ptrCast(&a10) };
        try self.hip_ctx.launchKernel(self.fn_mix_rmsnorm_all4, .{ T, 4, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchQkNormRopeWriteKvCtx3Layer(self: *const DsparkEngine, k_ctx_3l: *const anyopaque, v_ctx_3l: *const anyopaque, pos_offset_ptr: ?*const anyopaque, pos_offset_val: u32, T: u32, copy_v: u32, stream: hip.hipStream_t) !void {
        var a0 = k_ctx_3l;
        var a1 = v_ctx_3l;
        var a2: *const anyopaque = self.layers[0].k_norm_ctx_w.?;
        var a3: *const anyopaque = self.layers[1].k_norm_ctx_w.?;
        var a4: *const anyopaque = self.layers[2].k_norm_ctx_w.?;
        var a5 = self.kv_k[0];
        var a6 = self.kv_k[1];
        var a7 = self.kv_k[2];
        var a8 = self.kv_v[0];
        var a9 = self.kv_v[1];
        var a10 = self.kv_v[2];
        var a11 = self.kv_cap[0];
        var a12 = self.kv_cap[1];
        var a13 = self.kv_cap[2];
        var a14: ?*const anyopaque = pos_offset_ptr;
        var a15 = pos_offset_val;
        var a16 = T;
        var a17 = self.cfg.num_key_value_heads;
        var a18 = self.cfg.head_dim;
        var a19 = copy_v;
        var a20 = self.cfg.rms_norm_eps;
        var a21 = self.cfg.rope_theta;
        var params = [_]?*anyopaque{
            @ptrCast(&a0),  @ptrCast(&a1),  @ptrCast(&a2),  @ptrCast(&a3),  @ptrCast(&a4),
            @ptrCast(&a5),  @ptrCast(&a6),  @ptrCast(&a7),  @ptrCast(&a8),  @ptrCast(&a9),
            @ptrCast(&a10), @ptrCast(&a11), @ptrCast(&a12), @ptrCast(&a13), @ptrCast(&a14),
            @ptrCast(&a15), @ptrCast(&a16), @ptrCast(&a17), @ptrCast(&a18), @ptrCast(&a19),
            @ptrCast(&a20), @ptrCast(&a21),
        };
        try self.hip_ctx.launchKernel(self.fn_qk_norm_rope_write_kv_ctx_3layer, .{ T * self.cfg.num_key_value_heads, 3, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    fn launchBlockAttn(self: *const DsparkEngine, q: *const anyopaque, k_blk: *const anyopaque, v_blk: *const anyopaque, k_cache: *const anyopaque, v_cache: *const anyopaque, out: *anyopaque, ctx_len_ptr: ?*const anyopaque, ctx_len_val: u32, B: u32, t_start: u32, t_count: u32, cap: u32, swa_win: u32, stream: hip.hipStream_t) !void {
        var a0 = q;
        var a1 = k_blk;
        var a2 = v_blk;
        var a3 = k_cache;
        var a4 = v_cache;
        var a5 = out;
        var a6: ?*const anyopaque = ctx_len_ptr;
        var a7 = ctx_len_val;
        var a8 = B;
        var a9 = t_start;
        var a10 = t_count;
        var a11 = cap;
        var a12 = self.cfg.num_attention_heads;
        var a13 = self.cfg.num_key_value_heads;
        var a14 = self.cfg.head_dim;
        var a15 = swa_win;
        var a16: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9), @ptrCast(&a10), @ptrCast(&a11), @ptrCast(&a12), @ptrCast(&a13), @ptrCast(&a14), @ptrCast(&a15), @ptrCast(&a16) };
        try self.hip_ctx.launchKernel(self.fn_block_attn, .{ t_count * self.cfg.num_attention_heads, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    fn launchSwiglu(self: *const DsparkEngine, gate: *const anyopaque, up: *const anyopaque, out: *anyopaque, n: u64, stream: hip.hipStream_t) !void {
        var a0 = gate;
        var a1 = up;
        var a2 = out;
        var a3 = n;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3) };
        try self.hip_ctx.launchKernel(self.fn_swiglu_bf16, .{ @intCast((n + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchResAddRmsNorm(self: *const DsparkEngine, res: *anyopaque, delta: ?*const anyopaque, norm_w: *const anyopaque, out: *anyopaque, T: u32, stream: hip.hipStream_t) !void {
        var a0 = res;
        var a1: ?*const anyopaque = delta;
        var a2 = norm_w;
        var a3 = out;
        var a4 = T;
        var a5 = self.cfg.hidden_size;
        var a6 = self.cfg.rms_norm_eps;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6) };
        try self.hip_ctx.launchKernel(self.fn_res_add_rmsnorm_bf16, .{ T, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchPrepareBlockEmbed(self: *const DsparkEngine, anchor: *const anyopaque, mask: *const anyopaque, out: *anyopaque, rnn_state_zero: ?*anyopaque, anchor_tok_ptr: ?*const anyopaque, draft_toks_out: ?*anyopaque, B: u32, stream: hip.hipStream_t) !void {
        var a0 = anchor;
        var a1 = mask;
        var a2 = out;
        var a3: ?*anyopaque = rnn_state_zero;
        var a4: ?*const anyopaque = anchor_tok_ptr;
        var a5: ?*anyopaque = draft_toks_out;
        var a6 = B;
        var a7 = self.cfg.hidden_size;
        var a8 = self.cfg.markov_rank;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8) };
        const total = @as(u64, B) * self.cfg.hidden_size;
        try self.hip_ctx.launchKernel(self.fn_prepare_block_embed, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchB8Gemm(self: *const DsparkEngine, x: *const anyopaque, w: *const anyopaque, y: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = w;
        var a2 = y;
        var a3 = N;
        var a4 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4) };
        try self.hip_ctx.launchKernel(self.fn_b8_gemm_bf16, .{ (N + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchB8Qkv(self: *const DsparkEngine, x: *const anyopaque, wq: *const anyopaque, wk: *const anyopaque, wv: *const anyopaque, q: *anyopaque, k: *anyopaque, v: *anyopaque, N_q: u32, N_kv: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wq;
        var a2 = wk;
        var a3 = wv;
        var a4 = q;
        var a5 = k;
        var a6 = v;
        var a7 = N_q;
        var a8 = N_kv;
        var a9 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9) };
        const total_n = N_q + 2 * N_kv;
        try self.hip_ctx.launchKernel(self.fn_b8_qkv_bf16, .{ (total_n + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchB8GateUpSwiglu(self: *const DsparkEngine, x: *const anyopaque, wgate: *const anyopaque, wup: *const anyopaque, act: *anyopaque, I: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wgate;
        var a2 = wup;
        var a3 = act;
        var a4 = I;
        var a5 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
        try self.hip_ctx.launchKernel(self.fn_b8_gate_up_swiglu_bf16, .{ (I + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchSmallMGemmToF32(self: *const DsparkEngine, x: *const anyopaque, w: *const anyopaque, bias: ?*const anyopaque, y: *anyopaque, M: u32, N: u32, K: u32, stream: hip.hipStream_t) !void {
        const smem_bytes: u32 = M * K * @sizeOf(u16);
        if (M == 3 and (K % 8 == 0)) {
            var a0 = x;
            var a1 = w;
            var a2: ?*const anyopaque = bias;
            var a3 = y;
            var a4 = N;
            var a5 = K;
            var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
            try self.hip_ctx.launchKernel(self.fn_m3_gemm_bf16_to_f32, .{ (N + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
            return;
        }
        var a0 = x;
        var a1 = w;
        var a2: ?*const anyopaque = bias;
        var a3 = y;
        var a4 = M;
        var a5 = N;
        var a6 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6) };
        try self.hip_ctx.launchKernel(self.fn_smallm_gemm_bf16_to_f32, .{ (N + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchSmallMKvCtx(self: *const DsparkEngine, x: *const anyopaque, wk: *const anyopaque, wv: *const anyopaque, k_out: *anyopaque, v_out: *anyopaque, M: u32, N_kv: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wk;
        var a2 = wv;
        var a3 = k_out;
        var a4 = v_out;
        var a5 = M;
        var a6 = N_kv;
        var a7 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7) };
        const smem_bytes: u32 = M * K * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_smallm_kv_ctx_bf16, .{ (2 * N_kv + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchM3Gemm(self: *const DsparkEngine, x: *const anyopaque, w: *const anyopaque, y: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = w;
        var a2 = y;
        var a3 = N;
        var a4 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4) };
        const clen4: u32 = @min(K >> 3, 384);
        const smem_bytes: u32 = 3 * clen4 * 16;
        try self.hip_ctx.launchKernel(self.fn_m3_gemm_bf16, .{ (N + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchM3GateUpSwiglu(self: *const DsparkEngine, x: *const anyopaque, wgate: *const anyopaque, wup: *const anyopaque, act: *anyopaque, I: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wgate;
        var a2 = wup;
        var a3 = act;
        var a4 = I;
        var a5 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
        const smem_bytes: u32 = 3 * K * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_m3_gate_up_swiglu_bf16, .{ (I + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchFuseHiddenOut(self: *const DsparkEngine, draft_h1: *const anyopaque, latent: *const anyopaque, out_h0: *anyopaque, stream: hip.hipStream_t) !void {
        var a0 = draft_h1;
        var a1: *const anyopaque = self.hidden_out_w_gpu;
        var a2: *const anyopaque = self.hidden_out_b_gpu;
        var a3 = latent;
        var a4 = out_h0;
        var a5 = self.cfg.hidden_size;
        var a6 = self.cfg.markov_rank;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6) };
        try self.hip_ctx.launchKernel(self.fn_fuse_hidden_out, .{ (self.cfg.hidden_size + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchRnnGatesFuseHiddenOutK0(self: *const DsparkEngine, state_out: *anyopaque, draft_h1: *const anyopaque, out_h0: *anyopaque, stream: hip.hipStream_t) !void {
        var a0: *const anyopaque = self.rnn_proj_out_gpu;
        var a1 = state_out;
        var a2 = self.rnn_latent_gpu;
        var a3 = draft_h1;
        var a4: *const anyopaque = self.hidden_out_w_gpu;
        var a5: *const anyopaque = self.hidden_out_b_gpu;
        var a6 = out_h0;
        var a7 = self.cfg.hidden_size;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7) };
        try self.hip_ctx.launchKernel(self.fn_rnn_gates_fuse_hidden_out_k0, .{ (self.cfg.hidden_size + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchM3LmHeadFusedK0(self: *const DsparkEngine, x0: *const anyopaque, x12: *const anyopaque, w: *const anyopaque, bias: ?*const anyopaque, y12: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x0;
        var a1 = x12;
        var a2 = w;
        var a3: ?*const anyopaque = bias;
        var a4 = y12;
        var a5 = self.argmax_blk_val_gpu;
        var a6 = self.argmax_blk_idx_gpu;
        var a7 = N;
        var a8 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8) };
        const smem_bytes: u32 = 3 * K * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_m3_lm_head_fused_k0, .{ (N + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchSmallMKvCtx3Layer(self: *const DsparkEngine, x_3l: *const anyopaque, k_out_3l: *anyopaque, pos_offset_ptr: ?*const anyopaque, pos_offset_val: u32, M: u32, N_kv: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x_3l;
        var a1: *const anyopaque = self.layers[0].k_proj_ctx.?;
        var a2: *const anyopaque = self.layers[1].k_proj_ctx.?;
        var a3: *const anyopaque = self.layers[2].k_proj_ctx.?;
        var a4: *const anyopaque = self.layers[0].v_proj_ctx.?;
        var a5: *const anyopaque = self.layers[1].v_proj_ctx.?;
        var a6: *const anyopaque = self.layers[2].v_proj_ctx.?;
        var a7 = k_out_3l;
        var a8 = self.kv_v[0];
        var a9 = self.kv_v[1];
        var a10 = self.kv_v[2];
        var a11 = self.kv_cap[0];
        var a12 = self.kv_cap[1];
        var a13 = self.kv_cap[2];
        var a14: ?*const anyopaque = pos_offset_ptr;
        var a15 = pos_offset_val;
        var a16 = M;
        var a17 = N_kv;
        var a18 = K;
        var params = [_]?*anyopaque{
            @ptrCast(&a0),  @ptrCast(&a1),  @ptrCast(&a2),  @ptrCast(&a3),  @ptrCast(&a4),  @ptrCast(&a5),
            @ptrCast(&a6),  @ptrCast(&a7),  @ptrCast(&a8),  @ptrCast(&a9),  @ptrCast(&a10), @ptrCast(&a11),
            @ptrCast(&a12), @ptrCast(&a13), @ptrCast(&a14), @ptrCast(&a15), @ptrCast(&a16), @ptrCast(&a17),
            @ptrCast(&a18),
        };
        const smem_bytes: u32 = M * K * @sizeOf(u16);
        try self.hip_ctx.launchKernel(self.fn_smallm_kv_ctx_3layer, .{ (2 * N_kv + 7) / 8, 3, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchKvCtxWmma3Layer(self: *const DsparkEngine, x_3l: *const anyopaque, k_out_3l: *anyopaque, pos_offset_ptr: ?*const anyopaque, pos_offset_val: u32, T: u32, N_kv: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x_3l;
        var a1: *const anyopaque = self.layers[0].k_proj_ctx.?;
        var a2: *const anyopaque = self.layers[1].k_proj_ctx.?;
        var a3: *const anyopaque = self.layers[2].k_proj_ctx.?;
        var a4: *const anyopaque = self.layers[0].v_proj_ctx.?;
        var a5: *const anyopaque = self.layers[1].v_proj_ctx.?;
        var a6: *const anyopaque = self.layers[2].v_proj_ctx.?;
        var a7 = k_out_3l;
        var a8 = self.kv_v[0];
        var a9 = self.kv_v[1];
        var a10 = self.kv_v[2];
        var a11 = self.kv_cap[0];
        var a12 = self.kv_cap[1];
        var a13 = self.kv_cap[2];
        var a14: ?*const anyopaque = pos_offset_ptr;
        var a15 = pos_offset_val;
        var a16 = T;
        var a17 = N_kv;
        var a18 = K;
        var params = [_]?*anyopaque{
            @ptrCast(&a0),  @ptrCast(&a1),  @ptrCast(&a2),  @ptrCast(&a3),  @ptrCast(&a4),  @ptrCast(&a5),
            @ptrCast(&a6),  @ptrCast(&a7),  @ptrCast(&a8),  @ptrCast(&a9),  @ptrCast(&a10), @ptrCast(&a11),
            @ptrCast(&a12), @ptrCast(&a13), @ptrCast(&a14), @ptrCast(&a15), @ptrCast(&a16), @ptrCast(&a17),
            @ptrCast(&a18),
        };
        const tiles_m: u32 = (T + 15) / 16;
        const tiles_n: u32 = (2 * N_kv) / 64;
        try self.hip_ctx.launchKernel(self.fn_kv_ctx_wmma_3layer, .{ tiles_m, tiles_n, 3 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    fn launchRnnProjGemv(self: *const DsparkEngine, state: ?*const anyopaque, prev_tok_ptr: *const anyopaque, hid_k: *const anyopaque, stream: hip.hipStream_t) !void {
        var a0: ?*const anyopaque = state;
        var a1 = prev_tok_ptr;
        var a2: *const anyopaque = self.markov_w1_gpu;
        var a3 = hid_k;
        var a4: *const anyopaque = self.f_rnn_gpu;
        var a5: *const anyopaque = self.rnn_proj_w_gpu;
        var a6: *const anyopaque = self.rnn_proj_b_gpu;
        var a7 = self.rnn_proj_out_gpu;
        var a8 = self.cfg.markov_rank;
        var a9 = self.cfg.hidden_size;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9) };
        const grid_x = (3 * self.cfg.markov_rank + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_rnn_proj_gemv, .{ grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
    }

    fn launchRnnStaticM3(self: *const DsparkEngine, tok0_ptr: *const anyopaque, hidden_123: *const anyopaque, stream: hip.hipStream_t) !void {
        var a0 = tok0_ptr;
        var a1: *const anyopaque = self.markov_w1_gpu;
        var a2 = hidden_123;
        var a3: *const anyopaque = self.f_rnn_gpu;
        var a4: *const anyopaque = self.rnn_proj_w_gpu;
        var a5: *const anyopaque = self.rnn_proj_b_gpu;
        var a6 = self.rnn_proj_out_gpu;
        var a7 = self.rnn_static_gpu;
        var a8 = self.cfg.markov_rank;
        var a9 = self.cfg.hidden_size;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9) };
        const grid_x = (3 * self.cfg.markov_rank + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_rnn_static_m3, .{ grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
    }

    fn launchRnnDynGemv(self: *const DsparkEngine, state: *const anyopaque, prev_tok_ptr: *const anyopaque, static_in: *const anyopaque, stream: hip.hipStream_t) !void {
        var a0 = state;
        var a1 = prev_tok_ptr;
        var a2: *const anyopaque = self.markov_w1_gpu;
        var a3: *const anyopaque = self.rnn_proj_w_gpu;
        var a4 = static_in;
        var a5 = self.rnn_proj_out_gpu;
        var a6 = self.cfg.markov_rank;
        var a7 = self.cfg.hidden_size;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7) };
        const grid_x = (3 * self.cfg.markov_rank + 1) / 2;
        try self.hip_ctx.launchKernel(self.fn_rnn_dyn_gemv, .{ grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, stream, &params);
    }

    fn launchRnnGates(
        self: *const DsparkEngine,
        state_in: *const anyopaque,
        state_out: *anyopaque,
        base_logits: ?*const anyopaque,
        seed_idx_ptr: ?*const anyopaque,
        prune_meta_out: ?*anyopaque,
        stream: hip.hipStream_t,
    ) !void {
        var a0: *const anyopaque = self.rnn_proj_out_gpu;
        var a1 = state_in;
        var a2 = state_out;
        var a3 = self.rnn_latent_gpu;
        var a4 = self.cfg.markov_rank;
        var a5: ?*const anyopaque = base_logits;
        var a6: ?*const anyopaque = if (base_logits != null) self.fold_w_i8_gpu else null;
        var a7: ?*const anyopaque = if (base_logits != null) self.fold_scale_gpu else null;
        var a8: ?*const anyopaque = seed_idx_ptr;
        var a9: ?*anyopaque = prune_meta_out;
        var params = [_]?*anyopaque{
            @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4),
            @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9),
        };
        const grid_x = (self.cfg.markov_rank + 255) / 256;
        try self.hip_ctx.launchKernel(self.fn_rnn_gates, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchArgmaxStage2(self: *const DsparkEngine, n_blocks: u32, out_tok_gpu: *anyopaque, stream: hip.hipStream_t) !void {
        var b0: *const anyopaque = self.argmax_blk_val_gpu;
        var b1: *const anyopaque = self.argmax_blk_idx_gpu;
        var b2 = out_tok_gpu;
        var b3: u32 = n_blocks;
        var p2 = [_]?*anyopaque{ @ptrCast(&b0), @ptrCast(&b1), @ptrCast(&b2), @ptrCast(&b3) };
        try self.hip_ctx.launchKernel(self.fn_folded_argmax_stage2, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &p2);
    }

    fn launchArgmaxStage2M3(self: *const DsparkEngine, n_blocks: u32, out_tok_k0: *anyopaque, out_seed_k12: *anyopaque, stream: hip.hipStream_t) !void {
        var b0: *const anyopaque = self.argmax_blk_val_gpu;
        var b1: *const anyopaque = self.argmax_blk_idx_gpu;
        var b2 = out_tok_k0;
        var b3 = out_seed_k12;
        var b4: u32 = n_blocks;
        var p2 = [_]?*anyopaque{ @ptrCast(&b0), @ptrCast(&b1), @ptrCast(&b2), @ptrCast(&b3), @ptrCast(&b4) };
        try self.hip_ctx.launchKernel(self.fn_argmax_stage2_m3, .{ 3, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &p2);
    }

    fn launchFoldedArgmaxI8(
        self: *const DsparkEngine,
        base_logits: *const anyopaque,
        fold_norm: ?*const anyopaque,
        prune_meta: ?*const anyopaque,
        fold_b: ?*const anyopaque,
        out_tok_gpu: *anyopaque,
        stream: hip.hipStream_t,
    ) !void {
        var a0 = base_logits;
        var a1: *const anyopaque = self.fold_w_i8_gpu;
        var a2: *const anyopaque = self.fold_scale_gpu;
        var a3: ?*const anyopaque = fold_norm;
        var a4: ?*const anyopaque = prune_meta;
        var a5: ?*const anyopaque = fold_b;
        var a6: *const anyopaque = self.rnn_latent_gpu;
        var a7 = self.argmax_blk_val_gpu;
        var a8 = self.argmax_blk_idx_gpu;
        var a9 = self.unpadded_vocab_size;
        var a10 = self.cfg.markov_rank;
        var p1 = [_]?*anyopaque{
            @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4),
            @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9),
            @ptrCast(&a10),
        };
        try self.hip_ctx.launchKernel(self.fn_folded_argmax_stage1_i8, .{ ARGMAX_BLOCKS, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &p1);
        try self.launchArgmaxStage2(ARGMAX_BLOCKS, out_tok_gpu, stream);
    }

    fn launchB8GemmI8(self: *const DsparkEngine, x: *const anyopaque, w_i8: *const anyopaque, w_sc: *const anyopaque, y: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = w_i8;
        var a2 = w_sc;
        var a3 = y;
        var a4 = N;
        var a5 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
        try self.hip_ctx.launchKernel(self.fn_b8_gemm_i8, .{ (N + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchB8QkvI8(self: *const DsparkEngine, x: *const anyopaque, wq: *const anyopaque, wk: *const anyopaque, wv: *const anyopaque, sq: *const anyopaque, sk: *const anyopaque, sv: *const anyopaque, q: *anyopaque, k: *anyopaque, v: *anyopaque, N_q: u32, N_kv: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wq;
        var a2 = wk;
        var a3 = wv;
        var a4 = sq;
        var a5 = sk;
        var a6 = sv;
        var a7 = q;
        var a8 = k;
        var a9 = v;
        var a10 = N_q;
        var a11 = N_kv;
        var a12 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9), @ptrCast(&a10), @ptrCast(&a11), @ptrCast(&a12) };
        const total_n = N_q + 2 * N_kv;
        try self.hip_ctx.launchKernel(self.fn_b8_qkv_i8, .{ (total_n + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchB8GateUpSwigluI8(self: *const DsparkEngine, x: *const anyopaque, wgate: *const anyopaque, wup: *const anyopaque, sg: *const anyopaque, su: *const anyopaque, act: *anyopaque, I: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wgate;
        var a2 = wup;
        var a3 = sg;
        var a4 = su;
        var a5 = act;
        var a6 = I;
        var a7 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7) };
        try self.hip_ctx.launchKernel(self.fn_b8_gate_up_swiglu_i8, .{ (I + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchM3GemmI8(self: *const DsparkEngine, x: *const anyopaque, w_i8: *const anyopaque, w_sc: *const anyopaque, y: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = w_i8;
        var a2 = w_sc;
        var a3 = y;
        var a4 = N;
        var a5 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
        const clen4: u32 = @min(K >> 3, 384);
        const smem_bytes: u32 = 3 * clen4 * 16;
        try self.hip_ctx.launchKernel(self.fn_m3_gemm_i8, .{ (N + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchM3GateUpSwigluI8(self: *const DsparkEngine, x: *const anyopaque, wgate: *const anyopaque, wup: *const anyopaque, sg: *const anyopaque, su: *const anyopaque, act: *anyopaque, I: u32, K: u32, stream: hip.hipStream_t) !void {
        var a0 = x;
        var a1 = wgate;
        var a2 = wup;
        var a3 = sg;
        var a4 = su;
        var a5 = act;
        var a6 = I;
        var a7 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7) };
        const smem_bytes: u32 = 3 * K * @sizeOf(u16);
        const grid_x = @min((I + 7) / 8, ARGMAX_BLOCKS);
        try self.hip_ctx.launchKernel(self.fn_m3_gate_up_swiglu_i8, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
    }

    fn launchM3LmHeadFusedK0I8(self: *const DsparkEngine, x0: *const anyopaque, x12: *const anyopaque, w_i8: *const anyopaque, w_sc: *const anyopaque, bias: ?*const anyopaque, y12: *anyopaque, N: u32, K: u32, stream: hip.hipStream_t) !u32 {
        var a0 = x0;
        var a1 = x12;
        var a2 = w_i8;
        var a3 = w_sc;
        var a4: ?*const anyopaque = bias;
        var a5 = y12;
        var a6 = self.argmax_blk_val_gpu;
        var a7 = self.argmax_blk_idx_gpu;
        var a8 = N;
        var a9 = K;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9) };
        const smem_bytes: u32 = 3 * K * @sizeOf(u16);
        const grid_x = @min((N + 15) / 16, ARGMAX_BLOCKS);
        try self.hip_ctx.launchKernel(self.fn_m3_lm_head_fused_k0_i8, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, smem_bytes, stream, &params);
        return grid_x;
    }

    fn launchSconvRewind(self: *const DsparkEngine, saved: *const anyopaque, step_x: *const anyopaque, state_out: *anyopaque, C: u32, K: u32, commit_len: u32, stream: hip.hipStream_t) !void {
        var a0 = saved;
        var a1 = step_x;
        var a2 = state_out;
        var a3 = C;
        var a4 = K;
        var a5 = commit_len;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
        try self.hip_ctx.launchKernel(self.fn_sconv_rewind, .{ (C + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    fn launchSwaRingBackupRestore(self: *const DsparkEngine, k_cache: *anyopaque, v_cache: *anyopaque, k_bak: *anyopaque, v_bak: *anyopaque, pos_offset: u32, start_j: u32, count_j: u32, cap: u32, stride: u32, is_restore: u32, stream: hip.hipStream_t) !void {
        var a0 = k_cache;
        var a1 = v_cache;
        var a2 = k_bak;
        var a3 = v_bak;
        var a4 = pos_offset;
        var a5 = start_j;
        var a6 = count_j;
        var a7 = cap;
        var a8 = stride;
        var a9 = is_restore;
        var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5), @ptrCast(&a6), @ptrCast(&a7), @ptrCast(&a8), @ptrCast(&a9) };
        const total = @as(u64, count_j) * stride;
        try self.hip_ctx.launchKernel(self.fn_swa_ring_backup_restore, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }
};

fn bf16ToF32Host(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn uploadBytes(hip_ctx: *const hip.Hip, bytes: []const u8) !*anyopaque {
    const ptr = try hip_ctx.malloc(bytes.len);
    errdefer hip_ctx.free(ptr) catch {};
    try hip_ctx.memcpy(ptr, @ptrCast(bytes.ptr), bytes.len, .HostToDevice);
    return ptr;
}

fn uploadTensor(hip_ctx: *const hip.Hip, st: *const safetensors.SafetensorsFile, name: []const u8) !*anyopaque {
    const tv = st.get(name) orelse return error.MissingMtpTensor;
    return uploadBytes(hip_ctx, tv.bytes);
}

fn uploadTensorFmt(hip_ctx: *const hip.Hip, st: *const safetensors.SafetensorsFile, buf: []u8, comptime fmt: []const u8, args: anytype) !*anyopaque {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return uploadTensor(hip_ctx, st, name);
}

fn launchQuantizeBf16ToI8Raw(
    hip_ctx: *const hip.Hip,
    fn_quant: hip.hipFunction_t,
    src_bf16: *const anyopaque,
    dst_i8: *anyopaque,
    dst_scale: *anyopaque,
    dst_l2: ?*anyopaque,
    N: u32,
    K: u32,
    stream: hip.hipStream_t,
) !void {
    var a0 = src_bf16;
    var a1 = dst_i8;
    var a2 = dst_scale;
    var a3: ?*anyopaque = dst_l2;
    var a4 = N;
    var a5 = K;
    var params = [_]?*anyopaque{ @ptrCast(&a0), @ptrCast(&a1), @ptrCast(&a2), @ptrCast(&a3), @ptrCast(&a4), @ptrCast(&a5) };
    try hip_ctx.launchKernel(fn_quant, .{ (N + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
}

fn uploadTensorAsI8Staged(
    hip_ctx: *const hip.Hip,
    fn_quant: hip.hipFunction_t,
    st: *const safetensors.SafetensorsFile,
    name: []const u8,
    N: u32,
    K: u32,
    stage_bf16: *anyopaque,
    stream: hip.hipStream_t,
) !QuantWeightI8 {
    const tv = st.get(name) orelse return error.MissingMtpTensor;
    const expected_bytes = @as(usize, N) * @as(usize, K) * @sizeOf(u16);
    if (tv.bytes.len != expected_bytes) return error.InvalidMtpTensor;

    try hip_ctx.memcpyAsync(stage_bf16, @ptrCast(tv.bytes.ptr), expected_bytes, .HostToDevice, stream);

    const w_i8 = try hip_ctx.malloc(@as(usize, N) * @as(usize, K));
    errdefer hip_ctx.free(w_i8) catch {};
    const w_sc = try hip_ctx.malloc(@as(usize, N) * @sizeOf(f32));
    errdefer hip_ctx.free(w_sc) catch {};

    try launchQuantizeBf16ToI8Raw(hip_ctx, fn_quant, stage_bf16, w_i8, w_sc, null, N, K, stream);
    return .{ .data = w_i8, .scale = w_sc };
}

fn uploadTensorFmtAsI8Staged(
    hip_ctx: *const hip.Hip,
    fn_quant: hip.hipFunction_t,
    st: *const safetensors.SafetensorsFile,
    buf: []u8,
    comptime fmt: []const u8,
    args: anytype,
    N: u32,
    K: u32,
    stage_bf16: *anyopaque,
    stream: hip.hipStream_t,
) !QuantWeightI8 {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return uploadTensorAsI8Staged(hip_ctx, fn_quant, st, name, N, K, stage_bf16, stream);
}

fn readKernelSource(allocator: Allocator, filename: []const u8) ![]u8 {
    const candidates = [_][]const u8{ "kernels", "../kernels", "../../kernels" };
    for (candidates) |dir| {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, filename }, 0);
        defer allocator.free(path);
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) continue;
        defer _ = close(fd);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        var tmp: [16384]u8 = undefined;
        while (true) {
            const n = std.c.read(fd, &tmp, tmp.len);
            if (n <= 0) break;
            try out.appendSlice(allocator, tmp[0..@intCast(n)]);
        }
        return try out.toOwnedSlice(allocator);
    }
    return error.KernelSourceNotFound;
}
