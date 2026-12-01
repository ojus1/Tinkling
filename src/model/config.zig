const std = @import("std");

pub const MAX_PHYSICAL_LAYERS: usize = 64;

pub const LoopValidationError = error{
    FixedLoopModel,
    InvalidLoopPassCount,
    InvalidLoopCDPass,
    InvalidLoopCDAlpha,
    InvalidLoopCDBeta,
    UnsupportedAdaptiveHidden,
};

pub const LoopConfig = struct {
    core_start: u32 = 6,
    core_end: u32 = 18,
    /// Active pass count P.
    num_passes: u32 = 3,
    /// Original `config.json` pass count (used to validate fixed-loop overrides).
    checkpoint_num_passes: u32 = 3,
    gate_rank: u32 = 64,
    /// True for `thinkingmachines/TML-d24-varloop-research`.
    is_varloop: bool = false,
    /// Inference-only shared KV cache across loop passes (requires `is_varloop == true` unless forced).
    loop_share_cache: bool = false,
    min_passes: u32 = 1,
    max_passes: u32 = 5,

    pub fn coreLayerCount(self: LoopConfig) u32 {
        return if (self.core_end > self.core_start) self.core_end - self.core_start else 0;
    }

    pub fn clampPasses(self: LoopConfig, requested: ?u32) u32 {
        const p = requested orelse self.num_passes;
        if (!self.is_varloop) {
            return if (p == 0) self.num_passes else @min(p, 8);
        }
        return std.math.clamp(p, self.min_passes, 8);
    }
};

pub const SoftPromptMode = enum {
    elm,
    cspd,
};

pub const OptimizerType = enum {
    adamw,
    muon,
};

pub const SoftPromptInit = enum {
    input_embed,
    vocab_sample,
    normal,
    zero,
};

pub const SoftPromptConfig = struct {
    mode: SoftPromptMode = .elm,
    /// K = 20 for ELM (arXiv:2606.17803), K = 256 for CSPD (arXiv:2611.27376)
    num_tokens: u32 = 20,
    optimizer: OptimizerType = .adamw,
    /// When true, SWA-1024 layers attend to `[0, K) U [max(0, i-W+1), i]` so soft prompts remain visible at 64K.
    pinned_prefix_swa: bool = false,
    init_strategy: SoftPromptInit = .input_embed,
    learning_rate: f32 = 1e-3,
    weight_decay: f32 = 0.0,
    adam_beta1: f32 = 0.9,
    adam_beta2: f32 = 0.95,
    adam_eps: f32 = 1e-8,
    muon_momentum: f32 = 0.95,
    muon_ns_steps: u32 = 5,
    grad_clip_norm: f32 = 1.0,

    pub fn elmDefault() SoftPromptConfig {
        return .{
            .mode = .elm,
            .num_tokens = 20,
            .optimizer = .adamw,
            .pinned_prefix_swa = false,
            .init_strategy = .input_embed,
            .learning_rate = 1e-3,
        };
    }

    pub fn cspdDefault() SoftPromptConfig {
        return .{
            .mode = .cspd,
            .num_tokens = 256,
            .optimizer = .muon,
            .pinned_prefix_swa = false,
            .init_strategy = .vocab_sample,
            .learning_rate = 2e-2,
        };
    }
};

pub const LoopCDMode = enum {
    /// Zero extra coda/LM-head FLOPs; extrapolates `(B_2, partial)` before Coda Layer 18.
    hidden,
    /// Second read-only coda+LM-head pass; supports adaptive margin + APC plausibility cutoff.
    logits,
};

/// LoopCD (Loop-wise Contrastive Decoding, arXiv:2610.02185 & arXiv:2609.24196) configuration.
pub const LoopCDConfig = struct {
    enabled: bool = false,
    mode: LoopCDMode = .hidden,
    /// Fixed guidance strength omega (recommended: 0.35 for hidden, 0.25 for logits).
    alpha: f32 = 0.35,
    /// 1-indexed amateur pass `a in [1, active_num_passes - 1]` (default 1 = end of first core pass).
    contrast_pass: u32 = 1,
    /// Logits only: `omega_t = omega_max * (1 - (p1 - p2))`.
    adaptive_margin: bool = false,
    /// Cap when `adaptive_margin == true`.
    omega_max: f32 = 0.6,
    /// Logits only: Adaptive Plausibility Constraint (`p_P(v) >= apc_beta * p1`; 0.0 disables).
    apc_beta: f32 = 0.1,
};

pub const ModelConfig = struct {
    model_type: []const u8 = "inkling2_loop",
    eos_token_id: u32 = 200006,
    pad_token_id: u32 = 0,
    model_max_length: u32 = 1048576,

    hidden_size: u32 = 2304,
    num_hidden_layers: u32 = 24,
    vocab_size: u32 = 201024,
    unpadded_vocab_size: u32 = 200058,

    num_attention_heads: u32 = 24,
    num_key_value_heads: u32 = 8,
    head_dim: u32 = 128,
    swa_num_attention_heads: u32 = 24,
    swa_num_key_value_heads: u32 = 8,
    swa_head_dim: u32 = 128,
    sliding_window_size: u32 = 1024,

    d_rel: u32 = 16,
    rel_extent: u32 = 1024,
    q_bias: bool = false,
    o_bias: bool = false,

    log_scaling_n_floor: u32 = 8192,
    log_scaling_alpha: f32 = 0.1,
    rms_norm_eps: f32 = 1e-6,
    use_value_norm_no_gamma: bool = true,
    qk_l2_clip_threshold: f32 = 22.627416997969522,
    rel_l2_clip_threshold: f32 = 8.0,

    sconv_kernel_size: u32 = 4,
    final_logit_softcapping: f32 = 30.0,

    n_layers_per_attn_res_block: u32 = 6,
    attn_res_normalize_values: bool = true,

    n_routed_experts: u32 = 128,
    num_experts_per_tok: u32 = 8,
    n_shared_experts: u32 = 0,
    intermediate_size: u32 = 1152,
    mlp_gate_softcap: f32 = 4.0,
    mlp_up_softcap: f32 = 25.0,
    route_scale: f32 = 8.0,
    use_gate_bias: bool = true,

    /// Bitset of local (SWA) physical layer IDs; bit `i` == 1 means layer `i` is SWA, 0 means global.
    local_layer_mask: u64 = defaultLocalLayerMask(),

    loop_config: LoopConfig = .{},
    soft_prompt: SoftPromptConfig = .{},
    loopcd: LoopCDConfig = .{},

    pub fn defaultLocalLayerMask() u64 {
        const local_ids = [_]u6{
            0,  1,  2,  3,  4,
            6,  7,  8,  9,  10,
            12, 13, 14, 15, 16,
            18, 19, 20, 21, 22,
        };
        var mask: u64 = 0;
        for (local_ids) |id| {
            mask |= (@as(u64, 1) << id);
        }
        return mask;
    }

    /// Stock `thinkingmachines/Inkling-2-Mini` configuration (24 physical -> 48 logical layers, 3 passes).
    pub fn inkling2Mini() ModelConfig {
        return .{};
    }

    /// `thinkingmachines/TML-d24-varloop-research` configuration (dynamic 1..5 passes, optional shared KV).
    pub fn varloopResearch(num_passes: u32, loop_share_cache: bool) ModelConfig {
        var cfg = ModelConfig.inkling2Mini();
        cfg.loop_config.is_varloop = true;
        cfg.loop_config.checkpoint_num_passes = 3;
        cfg.loop_config.num_passes = std.math.clamp(num_passes, 1, 5);
        cfg.loop_config.loop_share_cache = loop_share_cache;
        cfg.loop_config.min_passes = 1;
        cfg.loop_config.max_passes = 5;
        return cfg;
    }

    /// Micro-dimension configuration for fast (<2s) live GPU end-to-end forward+backward+optim+sample tests.
    pub fn syntheticMicro() ModelConfig {
        // 6 physical layers: prelude [0..2], loop core [2..4] x 3 passes, coda [4..6] -> 10 logical layers.
        // Local (SWA): 0, 2, 4. Global: 1, 3, 5.
        var mask: u64 = 0;
        mask |= (@as(u64, 1) << 0);
        mask |= (@as(u64, 1) << 2);
        mask |= (@as(u64, 1) << 4);
        return .{
            .model_type = "inkling2_loop_micro",
            .eos_token_id = 2,
            .pad_token_id = 0,
            .model_max_length = 4096,
            .hidden_size = 256,
            .num_hidden_layers = 6,
            .vocab_size = 512,
            .unpadded_vocab_size = 512,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .swa_num_attention_heads = 4,
            .swa_num_key_value_heads = 2,
            .swa_head_dim = 64,
            .sliding_window_size = 32,
            .d_rel = 8,
            .rel_extent = 32,
            .log_scaling_n_floor = 64,
            .log_scaling_alpha = 0.1,
            .rms_norm_eps = 1e-6,
            .qk_l2_clip_threshold = 22.627416997969522,
            .rel_l2_clip_threshold = 8.0,
            .sconv_kernel_size = 4,
            .final_logit_softcapping = 30.0,
            .n_layers_per_attn_res_block = 2,
            .attn_res_normalize_values = true,
            .n_routed_experts = 8,
            .num_experts_per_tok = 2,
            .n_shared_experts = 0,
            .intermediate_size = 128,
            .mlp_gate_softcap = 4.0,
            .mlp_up_softcap = 25.0,
            .route_scale = 2.0,
            .use_gate_bias = true,
            .local_layer_mask = mask,
            .loop_config = .{
                .core_start = 2,
                .core_end = 4,
                .num_passes = 3,
                .checkpoint_num_passes = 3,
                .gate_rank = 16,
                .is_varloop = false,
                .loop_share_cache = false,
                .min_passes = 1,
                .max_passes = 5,
            },
            .soft_prompt = .{
                .mode = .elm,
                .num_tokens = 8,
                .optimizer = .adamw,
                .pinned_prefix_swa = false,
                .init_strategy = .input_embed,
                .learning_rate = 1e-2,
            },
            .loopcd = .{},
        };
    }

    pub fn validateLoopOverride(
        self: ModelConfig,
        override_num_passes: ?u32,
        override_share_cache: ?bool,
        loopcd: ?LoopCDConfig,
        force_share_cache: bool,
    ) LoopValidationError!void {
        const active_passes = override_num_passes orelse self.loop_config.num_passes;
        if (override_num_passes) |p| {
            if (!self.loop_config.is_varloop and p != self.loop_config.checkpoint_num_passes) {
                return LoopValidationError.FixedLoopModel;
            }
            if (p < 1 or p > 8) return LoopValidationError.InvalidLoopPassCount;
        }
        const share = override_share_cache orelse self.loop_config.loop_share_cache;
        if (share and !self.loop_config.is_varloop and !force_share_cache) {
            return LoopValidationError.FixedLoopModel;
        }
        if (loopcd) |lcd| {
            if (lcd.enabled) {
                if (active_passes < 2 or lcd.contrast_pass < 1 or lcd.contrast_pass >= active_passes) {
                    return LoopValidationError.InvalidLoopCDPass;
                }
                if (lcd.alpha < 0.0) return LoopValidationError.InvalidLoopCDAlpha;
                if (lcd.apc_beta < 0.0 or lcd.apc_beta >= 1.0) return LoopValidationError.InvalidLoopCDBeta;
                if (lcd.mode == .hidden and lcd.adaptive_margin) {
                    return LoopValidationError.UnsupportedAdaptiveHidden;
                }
            }
        }
    }

    pub fn isLocalLayer(self: ModelConfig, layer_idx: u32) bool {
        if (layer_idx >= MAX_PHYSICAL_LAYERS) return false;
        return ((self.local_layer_mask >> @intCast(layer_idx)) & 1) != 0;
    }

    pub fn isGlobalLayer(self: ModelConfig, layer_idx: u32) bool {
        return !self.isLocalLayer(layer_idx);
    }

    pub fn isLoopLayer(self: ModelConfig, layer_idx: u32) bool {
        return layer_idx >= self.loop_config.core_start and layer_idx < self.loop_config.core_end;
    }

    pub fn isBlockBoundary(self: ModelConfig, layer_idx: u32) bool {
        if (self.n_layers_per_attn_res_block == 0) return false;
        return (layer_idx % self.n_layers_per_attn_res_block) == 0;
    }

    /// Total logical layer visits = `num_hidden_layers + (P - 1) * (core_end - core_start)`.
    pub fn numLayerVisits(self: ModelConfig, active_passes: ?u32) u32 {
        const passes = self.loop_config.clampPasses(active_passes);
        const core = self.loop_config.coreLayerCount();
        return self.num_hidden_layers + (passes - 1) * core;
    }

    pub fn totalLogicalLayers(self: ModelConfig, active_passes: ?u32) u32 {
        return self.numLayerVisits(active_passes);
    }

    /// Conv-state slot index: ALWAYS per-visit (`0 .. numLayerVisits - 1`).
    pub fn convLayerId(self: ModelConfig, physical_layer_idx: u32, pass_idx: u32) u32 {
        if (pass_idx == 0 or !self.isLoopLayer(physical_layer_idx)) {
            return physical_layer_idx;
        }
        const core_len = self.loop_config.coreLayerCount();
        return self.num_hidden_layers + (pass_idx - 1) * core_len + (physical_layer_idx - self.loop_config.core_start);
    }

    /// KV cache slot index: collapses to physical `layer_idx` (`0..num_hidden_layers-1`) when `loop_share_cache == true`.
    pub fn kvCacheLayerId(self: ModelConfig, physical_layer_idx: u32, pass_idx: u32, share_override: ?bool) u32 {
        const share = share_override orelse self.loop_config.loop_share_cache;
        if (share) return physical_layer_idx;
        return self.convLayerId(physical_layer_idx, pass_idx);
    }

    pub fn numGlobalLogicalLayers(self: ModelConfig, active_passes: ?u32) u32 {
        const passes = self.loop_config.clampPasses(active_passes);
        var count: u32 = 0;
        var l: u32 = 0;
        while (l < self.num_hidden_layers) : (l += 1) {
            if (self.isGlobalLayer(l)) {
                count += if (self.isLoopLayer(l)) passes else 1;
            }
        }
        return count;
    }

    pub fn numLocalLogicalLayers(self: ModelConfig, active_passes: ?u32) u32 {
        return self.numLayerVisits(active_passes) - self.numGlobalLogicalLayers(active_passes);
    }

    /// Number of KV cache slots allocated.
    pub fn kvCacheLayerCount(self: ModelConfig, active_passes: ?u32, share_override: ?bool) u32 {
        const share = share_override orelse self.loop_config.loop_share_cache;
        if (share) return self.num_hidden_layers;
        return self.numLayerVisits(active_passes);
    }

    pub fn numHeads(self: ModelConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx)) self.swa_num_attention_heads else self.num_attention_heads;
    }

    pub fn numKvHeads(self: ModelConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx)) self.swa_num_key_value_heads else self.num_key_value_heads;
    }

    pub fn headDim(self: ModelConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx)) self.swa_head_dim else self.head_dim;
    }

    pub fn relExtentForLayer(self: ModelConfig, layer_idx: u32) u32 {
        return if (self.isLocalLayer(layer_idx)) self.sliding_window_size else self.rel_extent;
    }

    /// Parse HuggingFace `config.json` supporting BOTH nested `text_config` (Inkling-2-Mini & TML-d24-varloop-research)
    /// and flat top-level text configs.
    pub fn fromJsonSlice(allocator: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidConfigJson;
        const root = parsed.value.object;

        var cfg = ModelConfig.inkling2Mini();

        if (root.get("eos_token_id")) |v| {
            cfg.eos_token_id = extractU32(v, cfg.eos_token_id);
        }
        if (root.get("pad_token_id")) |v| {
            cfg.pad_token_id = extractU32(v, cfg.pad_token_id);
        }

        const tc = if (root.get("text_config")) |tc_val| blk: {
            if (tc_val == .object) break :blk tc_val.object;
            break :blk root;
        } else root;

        if (tc.get("model_max_length")) |v| cfg.model_max_length = extractU32(v, cfg.model_max_length);
        if (tc.get("max_position_embeddings")) |v| cfg.model_max_length = extractU32(v, cfg.model_max_length);
        if (tc.get("hidden_size")) |v| cfg.hidden_size = extractU32(v, cfg.hidden_size);
        if (tc.get("num_hidden_layers")) |v| cfg.num_hidden_layers = extractU32(v, cfg.num_hidden_layers);
        if (tc.get("vocab_size")) |v| cfg.vocab_size = extractU32(v, cfg.vocab_size);
        if (tc.get("unpadded_vocab_size")) |v| {
            cfg.unpadded_vocab_size = extractU32(v, cfg.unpadded_vocab_size);
        } else {
            cfg.unpadded_vocab_size = cfg.vocab_size;
        }

        if (tc.get("num_attention_heads")) |v| cfg.num_attention_heads = extractU32(v, cfg.num_attention_heads);
        if (tc.get("num_key_value_heads")) |v| cfg.num_key_value_heads = extractU32(v, cfg.num_key_value_heads);
        if (tc.get("head_dim")) |v| cfg.head_dim = extractU32(v, cfg.head_dim);

        cfg.swa_num_attention_heads = cfg.num_attention_heads;
        cfg.swa_num_key_value_heads = cfg.num_key_value_heads;
        cfg.swa_head_dim = cfg.head_dim;
        if (tc.get("swa_num_attention_heads")) |v| cfg.swa_num_attention_heads = extractU32(v, cfg.swa_num_attention_heads);
        if (tc.get("swa_num_key_value_heads")) |v| cfg.swa_num_key_value_heads = extractU32(v, cfg.swa_num_key_value_heads);
        if (tc.get("swa_head_dim")) |v| cfg.swa_head_dim = extractU32(v, cfg.swa_head_dim);
        if (tc.get("sliding_window_size")) |v| cfg.sliding_window_size = extractU32(v, cfg.sliding_window_size);
        if (tc.get("sliding_window")) |v| cfg.sliding_window_size = extractU32(v, cfg.sliding_window_size);

        if (tc.get("d_rel")) |v| cfg.d_rel = extractU32(v, cfg.d_rel);
        if (tc.get("rel_extent")) |v| cfg.rel_extent = extractU32(v, cfg.rel_extent);
        if (tc.get("q_bias")) |v| cfg.q_bias = extractBool(v, cfg.q_bias);
        if (tc.get("o_bias")) |v| cfg.o_bias = extractBool(v, cfg.o_bias);

        if (tc.get("log_scaling_n_floor")) |v| cfg.log_scaling_n_floor = extractU32(v, cfg.log_scaling_n_floor);
        if (tc.get("log_scaling_alpha")) |v| cfg.log_scaling_alpha = extractF32(v, cfg.log_scaling_alpha);
        if (tc.get("rms_norm_eps")) |v| cfg.rms_norm_eps = extractF32(v, cfg.rms_norm_eps);
        if (tc.get("use_value_norm_no_gamma")) |v| cfg.use_value_norm_no_gamma = extractBool(v, cfg.use_value_norm_no_gamma);
        if (tc.get("qk_l2_clip_threshold")) |v| cfg.qk_l2_clip_threshold = extractF32(v, cfg.qk_l2_clip_threshold);
        if (tc.get("rel_l2_clip_threshold")) |v| cfg.rel_l2_clip_threshold = extractF32(v, cfg.rel_l2_clip_threshold);

        if (tc.get("sconv_kernel_size")) |v| cfg.sconv_kernel_size = extractU32(v, cfg.sconv_kernel_size);
        if (tc.get("conv_kernel_size")) |v| cfg.sconv_kernel_size = extractU32(v, cfg.sconv_kernel_size);
        if (tc.get("final_logit_softcapping")) |v| cfg.final_logit_softcapping = extractF32(v, cfg.final_logit_softcapping);

        if (tc.get("n_layers_per_attn_res_block")) |v| cfg.n_layers_per_attn_res_block = extractU32(v, cfg.n_layers_per_attn_res_block);
        if (tc.get("attn_res_normalize_values")) |v| cfg.attn_res_normalize_values = extractBool(v, cfg.attn_res_normalize_values);

        if (tc.get("n_routed_experts")) |v| cfg.n_routed_experts = extractU32(v, cfg.n_routed_experts);
        if (tc.get("num_local_experts")) |v| cfg.n_routed_experts = extractU32(v, cfg.n_routed_experts);
        if (tc.get("num_experts_per_tok")) |v| cfg.num_experts_per_tok = extractU32(v, cfg.num_experts_per_tok);
        if (tc.get("n_shared_experts")) |v| cfg.n_shared_experts = extractU32(v, cfg.n_shared_experts);
        if (tc.get("intermediate_size")) |v| cfg.intermediate_size = extractU32(v, cfg.intermediate_size);
        if (tc.get("moe_intermediate_size")) |v| cfg.intermediate_size = extractU32(v, cfg.intermediate_size);
        if (tc.get("mlp_gate_softcap")) |v| cfg.mlp_gate_softcap = extractF32(v, cfg.mlp_gate_softcap);
        if (tc.get("mlp_up_softcap")) |v| cfg.mlp_up_softcap = extractF32(v, cfg.mlp_up_softcap);
        if (tc.get("route_scale")) |v| cfg.route_scale = extractF32(v, cfg.route_scale);
        if (tc.get("routed_scaling_factor")) |v| cfg.route_scale = extractF32(v, cfg.route_scale);
        if (tc.get("use_gate_bias")) |v| cfg.use_gate_bias = extractBool(v, cfg.use_gate_bias);

        if (tc.get("local_layer_ids")) |v| {
            if (v == .array) {
                var mask: u64 = 0;
                for (v.array.items) |item| {
                    const id = extractU32(item, 999);
                    if (id < MAX_PHYSICAL_LAYERS) {
                        mask |= (@as(u64, 1) << @intCast(id));
                    }
                }
                cfg.local_layer_mask = mask;
            }
        } else if (tc.get("layer_types")) |v| {
            if (v == .array) {
                var mask: u64 = 0;
                for (v.array.items, 0..) |item, idx| {
                    if (item == .string and idx < MAX_PHYSICAL_LAYERS) {
                        if (std.mem.eql(u8, item.string, "hybrid_sliding") or
                            std.mem.eql(u8, item.string, "sliding_attention"))
                        {
                            mask |= (@as(u64, 1) << @intCast(idx));
                        }
                    }
                }
                cfg.local_layer_mask = mask;
            }
        }

        if (tc.get("loop_config")) |lv| {
            if (lv == .object) {
                const lo = lv.object;
                if (lo.get("core_start")) |v| cfg.loop_config.core_start = extractU32(v, cfg.loop_config.core_start);
                if (lo.get("core_end")) |v| cfg.loop_config.core_end = extractU32(v, cfg.loop_config.core_end);
                if (lo.get("num_passes")) |v| {
                    cfg.loop_config.num_passes = extractU32(v, cfg.loop_config.num_passes);
                    cfg.loop_config.checkpoint_num_passes = cfg.loop_config.num_passes;
                }
                if (lo.get("gate_rank")) |v| cfg.loop_config.gate_rank = extractU32(v, cfg.loop_config.gate_rank);
                if (lo.get("is_varloop")) |v| cfg.loop_config.is_varloop = extractBool(v, cfg.loop_config.is_varloop);
                if (lo.get("loop_share_cache")) |v| {
                    cfg.loop_config.loop_share_cache = extractBool(v, cfg.loop_config.loop_share_cache);
                } else if (lo.get("shared_kv_cache")) |v| {
                    cfg.loop_config.loop_share_cache = extractBool(v, cfg.loop_config.loop_share_cache);
                }
                if (lo.get("min_passes")) |v| cfg.loop_config.min_passes = extractU32(v, cfg.loop_config.min_passes);
                if (lo.get("max_passes")) |v| cfg.loop_config.max_passes = extractU32(v, cfg.loop_config.max_passes);
            }
        } else {
            if (tc.get("loop_layer_index_start")) |v| cfg.loop_config.core_start = extractU32(v, cfg.loop_config.core_start);
            if (tc.get("loop_layer_index_end")) |v| cfg.loop_config.core_end = extractU32(v, cfg.loop_config.core_end);
            if (tc.get("loop_num_passes")) |v| {
                cfg.loop_config.num_passes = extractU32(v, cfg.loop_config.num_passes);
                cfg.loop_config.checkpoint_num_passes = cfg.loop_config.num_passes;
            }
            if (tc.get("loop_gate_rank")) |v| cfg.loop_config.gate_rank = extractU32(v, cfg.loop_config.gate_rank);
            if (tc.get("is_varloop")) |v| cfg.loop_config.is_varloop = extractBool(v, cfg.loop_config.is_varloop);
        }

        if (root.get("loopcd_config")) |lcd_val| {
            if (lcd_val == .object) {
                const lo = lcd_val.object;
                if (lo.get("enabled")) |v| cfg.loopcd.enabled = extractBool(v, cfg.loopcd.enabled);
                if (lo.get("alpha")) |v| cfg.loopcd.alpha = extractF32(v, cfg.loopcd.alpha);
                if (lo.get("contrast_pass")) |v| cfg.loopcd.contrast_pass = extractU32(v, cfg.loopcd.contrast_pass);
                if (lo.get("adaptive_margin")) |v| cfg.loopcd.adaptive_margin = extractBool(v, cfg.loopcd.adaptive_margin);
                if (lo.get("omega_max")) |v| cfg.loopcd.omega_max = extractF32(v, cfg.loopcd.omega_max);
                if (lo.get("apc_beta")) |v| cfg.loopcd.apc_beta = extractF32(v, cfg.loopcd.apc_beta);
                if (lo.get("mode")) |v| {
                    if (v == .string) {
                        if (std.mem.eql(u8, v.string, "hidden")) {
                            cfg.loopcd.mode = .hidden;
                        } else if (std.mem.eql(u8, v.string, "logits")) {
                            cfg.loopcd.mode = .logits;
                        }
                    }
                }
            }
        }

        return cfg;
    }

    pub fn fromJsonFile(allocator: std.mem.Allocator, path: []const u8) !ModelConfig {
        const io = std.Io.Threaded.global_single_threaded.io();
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(bytes);
        return fromJsonSlice(allocator, bytes);
    }
};

fn extractU32(val: std.json.Value, default: u32) u32 {
    return switch (val) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        .float => |f| if (f >= 0) @intFromFloat(f) else default,
        else => default,
    };
}

fn extractF32(val: std.json.Value, default: f32) f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

fn extractBool(val: std.json.Value, default: bool) bool {
    return switch (val) {
        .bool => |b| b,
        else => default,
    };
}
