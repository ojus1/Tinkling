const std = @import("std");
const Allocator = std.mem.Allocator;

/// Supported Tinker loss functions (standard + ELM DR-GRPO extension).
pub const LossFnType = enum {
    cross_entropy,
    importance_sampling,
    ppo,
    dr_grpo,
    cispo,
    dro,
    gspo,
    stable_reinforce,
    custom,

    pub fn fromString(s: []const u8) ?LossFnType {
        if (std.mem.eql(u8, s, "cross_entropy")) return .cross_entropy;
        if (std.mem.eql(u8, s, "importance_sampling")) return .importance_sampling;
        if (std.mem.eql(u8, s, "ppo")) return .ppo;
        if (std.mem.eql(u8, s, "dr_grpo")) return .dr_grpo;
        if (std.mem.eql(u8, s, "cispo")) return .cispo;
        if (std.mem.eql(u8, s, "dro")) return .dro;
        if (std.mem.eql(u8, s, "gspo")) return .gspo;
        if (std.mem.eql(u8, s, "stable_reinforce")) return .stable_reinforce;
        if (std.mem.eql(u8, s, "custom")) return .custom;
        return null;
    }

    pub fn toString(self: LossFnType) []const u8 {
        return @tagName(self);
    }
};

pub const OptimizerKind = enum {
    adamw,
    muon,
    dimuon,

    pub fn fromString(s: []const u8) OptimizerKind {
        if (std.ascii.eqlIgnoreCase(s, "muon")) return .muon;
        if (std.ascii.eqlIgnoreCase(s, "dimuon")) return .dimuon;
        return .adamw;
    }

    pub fn toString(self: OptimizerKind) []const u8 {
        return @tagName(self);
    }
};

pub const AdapterMode = enum {
    elm,
    cspd,
    lora,

    pub fn fromString(s: []const u8) AdapterMode {
        if (std.ascii.eqlIgnoreCase(s, "elm")) return .elm;
        if (std.ascii.eqlIgnoreCase(s, "lora")) return .lora;
        return .cspd;
    }

    pub fn toString(self: AdapterMode) []const u8 {
        return @tagName(self);
    }
};

pub const LoopCDMode = enum {
    none,
    hidden,
    logits,

    pub fn fromString(s: []const u8) LoopCDMode {
        if (std.ascii.eqlIgnoreCase(s, "hidden")) return .hidden;
        if (std.ascii.eqlIgnoreCase(s, "logits")) return .logits;
        return .none;
    }

    pub fn toString(self: LoopCDMode) []const u8 {
        return @tagName(self);
    }
};

// ---------------------------------------------------------------------------
// Wire Response Types (exact thinking-machines-lab/tinker SDK compatibility)
// ---------------------------------------------------------------------------

pub const HealthResponse = struct {
    status: []const u8 = "ok",
};

pub const SupportedModel = struct {
    model_name: []const u8,
    max_context_length: u64 = 65536,
    trainable: bool = true,
    sampleable: bool = true,
};

pub const GetServerCapabilitiesResponse = struct {
    supported_models: []const SupportedModel,
};

pub const ClientConfigResponse = struct {
    pjwt_auth_enabled: bool = false,
    credential_default_source: []const u8 = "api_key",
    sample_dispatch_bytes_semaphore_size: u64 = 10 * 1024 * 1024,
    inflight_response_bytes_semaphore_size: u64 = 50 * 1024 * 1024,
    parallel_fwdbwd_chunks: bool = true,
    proto_write_fwdbwd: bool = false,
    proto_compress_fwdbwd: bool = false,
    fwd_via_fwdbwd: bool = false,
    fwdbwd_max_chunk_len: u32 = 1024,
    fwdbwd_max_chunk_bytes_count: u64 = 5_000_000,
    fwdbwd_dispatch_bytes_semaphore_size: u64 = 50_000_000,
    billing_exception_max_pause_duration_sec: u32 = 3600,
    sample_no_retries: bool = false,
    sample_enable_stuck_detection: bool = true,
    sample_max_concurrent_requests: u32 = 2000,
    use_pyqwest_transport: bool = false,
    sample_use_retrieve_futures: bool = false,
};

pub const ClientDynamicConfigResponse = struct {
    refresh_interval_sec: u32 = 300,
    sample_cancel_enabled: bool = false,
    sample_cancel_max_batch_size: u32 = 64,
    sample_drain_after_cancel_duration_sec: ?f64 = 300.0,
    sample_drain_after_cancel_period_sec: f64 = 60.0,
    retry_detector_cancelled_request_ttl_sec: u32 = 60,
    retry_detector_warning_interval_sec: u32 = 30,
};

pub const CreateSessionResponse = struct {
    type: []const u8 = "create_session",
    info_message: ?[]const u8 = null,
    warning_message: ?[]const u8 = null,
    error_message: ?[]const u8 = null,
    session_id: []const u8,
};

pub const SessionHeartbeatResponse = struct {
    type: []const u8 = "session_heartbeat",
};

pub const CreateModelResponse = struct {
    model_id: []const u8,
    type: []const u8 = "create_model",
};

pub const CreateModelFutureResponse = struct {
    request_id: []const u8,
    model_id: []const u8,
    type: []const u8 = "create_model",
};

pub const UnloadModelResponse = struct {
    model_id: []const u8,
    type: []const u8 = "unload_model",
};

pub const ModelData = struct {
    arch: []const u8 = "inkling2_loop",
    model_name: []const u8,
    tokenizer_id: []const u8 = "thinkingmachines/Inkling-2-Mini",
    adapter: []const u8 = "soft_prompt",
    mode: []const u8 = "cspd",
    num_tokens: u32 = 256,
    optimizer: []const u8 = "muon",
    pinned_prefix_swa: bool = false,
    is_varloop: bool = false,
    num_passes: u32 = 3,
};

pub const GetInfoResponse = struct {
    type: []const u8 = "get_info",
    model_id: []const u8,
    model_data: ModelData,
    is_lora: bool = true,
    lora_rank: ?u32 = null,
    model_name: []const u8,
    base_model: []const u8,
};

pub const CopyWeightsResponse = struct {
    tinker_path: []const u8,
};

pub const UntypedAPIFuture = struct {
    request_id: []const u8,
    model_id: ?[]const u8 = null,
};

pub const TryAgainResponse = struct {
    type: []const u8 = "try_again",
    request_id: []const u8,
    queue_state: []const u8 = "active",
    retry_after_ms: u32 = 200,
};

pub const RequestFailedResponse = struct {
    type: []const u8 = "request_failed",
    @"error": []const u8,
    category: []const u8 = "Server",
};

pub const CreateSamplingSessionResponse = struct {
    type: []const u8 = "create_sampling_session",
    sampling_session_id: []const u8,
};

pub const JoinSamplingSessionResponse = struct {
    type: []const u8 = "join_sampling_session",
    client_counter: u32,
};

pub const SaveWeightsResponse = struct {
    path: []const u8,
    type: []const u8 = "save_weights",
};

pub const SaveWeightsForSamplerResponse = struct {
    path: []const u8,
    sampling_session_id: ?[]const u8 = null,
    type: []const u8 = "save_weights_for_sampler",
};

pub const LoadWeightsResponse = struct {
    path: []const u8,
    model_id: []const u8,
    type: []const u8 = "load_weights",
};

pub const CheckpointInfo = struct {
    checkpoint_id: []const u8,
    checkpoint_type: []const u8, // "training" | "sampler" | "external"
    time: []const u8,
    tinker_path: []const u8,
    size_bytes: ?u64 = null,
    public: bool = false,
    base_model: ?[]const u8 = null,
};

pub const CheckpointsListResponse = struct {
    checkpoints: []const CheckpointInfo,
    cursor: ?[]const u8 = null,
};

pub const TelemetryResponse = struct {
    status: []const u8 = "accepted",
};

pub const FutureCompletionItem = struct {
    state: []const u8, // "finished" | "failed"
    request_id: []const u8,
    response_payload_uncompressed_size: ?usize = null,
};

pub const FuturesRetrieveResponse = struct {
    completions: []const FutureCompletionItem,
    cursor: u64,
};

pub const TensorDataF32 = struct {
    data: []const f32,
    dtype: []const u8 = "float32",
    shape: [1]usize,
};

pub const LossFnOutputDatum = struct {
    logprobs: TensorDataF32,
    elementwise_loss: TensorDataF32,
};

pub const ForwardBackwardMetrics = struct {
    @"loss:sum": f64,
    @"loss:mean": f64,
    @"num_tokens:sum": f64,
    @"grad_norm:mean": f64,
    @"step_time_ms:sum": f64,
};

pub const ForwardBackwardOutput = struct {
    loss_fn_output_type: []const u8 = "TorchLossReturn",
    loss_fn_outputs: []const LossFnOutputDatum,
    loss: f64,
    metrics: ForwardBackwardMetrics,
};

pub const OptimStepMetrics = struct {
    learning_rate: f64,
    grad_norm: f64,
    param_norm: f64,
    step: f64,
};

pub const OptimStepResponse = struct {
    metrics: OptimStepMetrics,
};

pub const SampledSequence = struct {
    stop_reason: []const u8 = "length",
    sequence_id: []const u8,
    tokens: []const u32,
    logprobs: []const f32,
};

pub const SampleResponse = struct {
    type: []const u8 = "sample",
    sequences: []const SampledSequence,
    prompt_logprobs: ?[]const ?f32 = null,
    prompt_cache_hit_tokens: u32 = 0,
    loopcd_used: bool = false,
    num_passes: u32 = 3,
};

pub const MemoryEntryInfo = struct {
    memory_id: []const u8,
    score: f32,
    num_tokens: u32,
    mode: []const u8,
    tinker_path: []const u8,
};

pub const MemoryRetrieveResponse = struct {
    memories: []const MemoryEntryInfo,
    backend: []const u8,
};

pub const MemoryComposeResponse = struct {
    composed_memory_id: []const u8,
    tinker_path: []const u8,
    model_id: ?[]const u8 = null,
    total_tokens: u32,
    source_memory_ids: []const []const u8,
};

// ---------------------------------------------------------------------------
// Parsed Request Structures (flexible JSON decoding)
// ---------------------------------------------------------------------------

pub const SoftPromptSpec = struct {
    adapter: []const u8 = "soft_prompt",
    mode: AdapterMode = .cspd,
    num_tokens: u32 = 256,
    optimizer: OptimizerKind = .muon,
    pinned_prefix_swa: bool = false,
    is_varloop: bool = false,
    num_passes: u32 = 3,
    loop_share_cache: bool = false,
    lora_rank: ?u32 = null,
};

pub const ParsedCreateModelRequest = struct {
    session_id: []const u8,
    model_seq_id: i64 = 0,
    base_model: []const u8,
    spec: SoftPromptSpec,
};

pub const ParsedDatum = struct {
    input_tokens: []u32,
    target_tokens: []u32,
    weights: []f32,
    advantages: []f32,
    logprobs: []f32,
    ref_logprobs: []f32 = &.{},
    clip_low_threshold: f32 = 0.2,
    clip_high_threshold: f32 = 0.2,

    pub fn deinit(self: *ParsedDatum, allocator: Allocator) void {
        allocator.free(self.input_tokens);
        allocator.free(self.target_tokens);
        allocator.free(self.weights);
        allocator.free(self.advantages);
        allocator.free(self.logprobs);
        allocator.free(self.ref_logprobs);
    }
};

pub const ParsedForwardBackwardRequest = struct {
    model_id: []u8,
    seq_id: ?i64 = null,
    forward_only: bool = false,
    loss_fn: LossFnType = .cross_entropy,
    kl_beta: f32 = 0.0,
    clip_low: f32 = 0.2,
    clip_high: f32 = 0.2,
    data: []ParsedDatum,

    pub fn deinit(self: *ParsedForwardBackwardRequest, allocator: Allocator) void {
        allocator.free(self.model_id);
        for (self.data) |*d| d.deinit(allocator);
        allocator.free(self.data);
    }
};

pub const AdamParams = struct {
    learning_rate: f32 = 1e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
    grad_clip_norm: f32 = 1.0,
};

pub const MuonParams = struct {
    learning_rate: f32 = 0.05,
    momentum: f32 = 0.95,
    ns_steps: u32 = 5,
    rms_scale: f32 = 0.2,
    weight_decay: f32 = 0.0,
    grad_clip_norm: f32 = 1.0,
};

pub const ParsedOptimStepRequest = struct {
    model_id: []u8,
    seq_id: ?i64 = null,
    optimizer_override: ?OptimizerKind = null,
    adam: AdamParams = .{},
    muon: MuonParams = .{},

    pub fn deinit(self: *ParsedOptimStepRequest, allocator: Allocator) void {
        allocator.free(self.model_id);
    }
};

pub const LoopCDParams = struct {
    enabled: bool = false,
    mode: LoopCDMode = .hidden,
    alpha: f32 = 0.35,
    beta: f32 = 0.1,
    contrast_pass: u32 = 1,
    adaptive_margin: bool = false,
    omega_max: f32 = 0.6,
};

pub const GrammarKind = enum {
    none,
    json_object,
    json_schema,
    regex,
};

pub const ParsedSampleRequest = struct {
    sampling_session_id: ?[]u8 = null,
    model_path: ?[]u8 = null,
    base_model: ?[]u8 = null,
    model_id: ?[]u8 = null,
    seq_id: ?i64 = null,
    num_samples: u32 = 1,
    prompt_tokens: []u32,
    max_tokens: u32 = 32,
    temperature: f32 = 1.0,
    top_p: f32 = 1.0,
    top_k: i32 = -1,
    seed: ?u64 = null,
    stop_tokens: []u32,
    prompt_logprobs: bool = false,
    loopcd: LoopCDParams = .{},
    num_passes: u32 = 0, // 0 => model default
    loop_share_cache: ?bool = null,
    grammar_kind: GrammarKind = .none,
    grammar_spec: ?[]u8 = null,
    grammar_trigger_token: ?u32 = null,
    on_token: ?*const fn (ctx: *anyopaque, token: u32) void = null,
    on_token_ctx: ?*anyopaque = null,
    prefill_cache_hit_out: ?*u32 = null,
    enable_prefix_cache: bool = true,

    pub fn deinit(self: *ParsedSampleRequest, allocator: Allocator) void {
        if (self.sampling_session_id) |s| allocator.free(s);
        if (self.model_path) |s| allocator.free(s);
        if (self.base_model) |s| allocator.free(s);
        if (self.model_id) |s| allocator.free(s);
        if (self.grammar_spec) |s| allocator.free(s);
        allocator.free(self.prompt_tokens);
        allocator.free(self.stop_tokens);
    }
};

pub const ParsedSaveWeightsRequest = struct {
    model_id: []u8,
    path: ?[]u8 = null,
    for_sampler: bool = false,
    sampling_session_seq_id: ?i64 = null,
    overwrite: bool = false,

    pub fn deinit(self: *ParsedSaveWeightsRequest, allocator: Allocator) void {
        allocator.free(self.model_id);
        if (self.path) |p| allocator.free(p);
    }
};

pub const ParsedLoadWeightsRequest = struct {
    session_id: ?[]u8 = null,
    model_id: ?[]u8 = null,
    model_seq_id: i64 = 0,
    base_model: ?[]u8 = null,
    path: []u8,
    optimizer: bool = false,

    pub fn deinit(self: *ParsedLoadWeightsRequest, allocator: Allocator) void {
        if (self.session_id) |s| allocator.free(s);
        if (self.model_id) |s| allocator.free(s);
        if (self.base_model) |s| allocator.free(s);
        allocator.free(self.path);
    }
};

// ---------------------------------------------------------------------------
// JSON Parsing Helpers
// ---------------------------------------------------------------------------

pub fn getJsonString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

pub fn getJsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

pub fn getJsonInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| i,
        .float => |f| @intFromFloat(f),
        else => null,
    };
}

pub fn getJsonFloat(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn getJsonObject(obj: std.json.ObjectMap, key: []const u8) ?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .object => |o| o,
        else => null,
    };
}

fn jsonValueToU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else 0,
        .float => |f| if (f >= 0) @intFromFloat(f) else 0,
        else => null,
    };
}

fn jsonValueToF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// Extracts a 1D u32 array from either a raw JSON array `[1,2,3]` or a Tinker `TensorData` object `{"data":[1,2,3],"dtype":"int64"}`.
pub fn extractU32Array(allocator: Allocator, val: std.json.Value) ![]u32 {
    const arr_items: []const std.json.Value = switch (val) {
        .array => |a| a.items,
        .object => |o| blk: {
            const d = o.get("data") orelse return try allocator.alloc(u32, 0);
            break :blk switch (d) {
                .array => |a| a.items,
                else => return try allocator.alloc(u32, 0),
            };
        },
        else => return try allocator.alloc(u32, 0),
    };
    var out = try allocator.alloc(u32, arr_items.len);
    for (arr_items, 0..) |item, i| {
        out[i] = jsonValueToU32(item) orelse 0;
    }
    return out;
}

/// Extracts a 1D f32 array from either a raw JSON array `[1.0, 2.0]` or a Tinker `TensorData` object `{"data":[...],"dtype":"float32"}`.
pub fn extractF32Array(allocator: Allocator, val: std.json.Value) ![]f32 {
    const arr_items: []const std.json.Value = switch (val) {
        .array => |a| a.items,
        .object => |o| blk: {
            const d = o.get("data") orelse return try allocator.alloc(f32, 0);
            break :blk switch (d) {
                .array => |a| a.items,
                else => return try allocator.alloc(f32, 0),
            };
        },
        else => return try allocator.alloc(f32, 0),
    };
    var out = try allocator.alloc(f32, arr_items.len);
    for (arr_items, 0..) |item, i| {
        out[i] = jsonValueToF32(item) orelse 0.0;
    }
    return out;
}

/// Extracts flattened token IDs from a Tinker `ModelInput` (`{"chunks": [{"tokens": [...]}]}` or `{"tokens": [...]}` or `[...]`).
pub fn extractModelInputTokens(allocator: Allocator, val: std.json.Value) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(allocator);

    switch (val) {
        .array => |a| {
            for (a.items) |it| {
                if (jsonValueToU32(it)) |tok| try list.append(allocator, tok);
            }
        },
        .object => |o| {
            if (o.get("chunks")) |chunks_val| {
                if (chunks_val == .array) {
                    for (chunks_val.array.items) |chunk_val| {
                        if (chunk_val == .object) {
                            if (chunk_val.object.get("tokens")) |toks_val| {
                                if (toks_val == .array) {
                                    for (toks_val.array.items) |it| {
                                        if (jsonValueToU32(it)) |tok| try list.append(allocator, tok);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (o.get("tokens")) |toks_val| {
                if (toks_val == .array) {
                    for (toks_val.array.items) |it| {
                        if (jsonValueToU32(it)) |tok| try list.append(allocator, tok);
                    }
                }
            }
        },
        else => {},
    }
    return list.toOwnedSlice(allocator);
}

/// Parses CreateModelRequest + ELM/CSPD/varloop metadata from JSON root object.
pub fn parseCreateModelRequest(root: std.json.ObjectMap, default_pinned_swa: bool) !ParsedCreateModelRequest {
    const session_id = getJsonString(root, "session_id") orelse return error.MissingSessionId;
    const base_model = getJsonString(root, "base_model") orelse "thinkingmachines/Inkling-2-Mini";
    const model_seq_id = getJsonInt(root, "model_seq_id") orelse 0;

    var spec: SoftPromptSpec = .{
        .pinned_prefix_swa = default_pinned_swa,
        .is_varloop = std.mem.indexOf(u8, base_model, "varloop") != null,
    };

    if (getJsonObject(root, "lora_config")) |lc| {
        if (getJsonInt(lc, "rank")) |r| {
            spec.lora_rank = @intCast(@max(r, 1));
        }
    }

    if (getJsonObject(root, "optimizer_config")) |oc| {
        if (getJsonString(oc, "type")) |ot| {
            spec.optimizer = OptimizerKind.fromString(ot);
        }
    }

    if (getJsonObject(root, "user_metadata")) |um| {
        if (getJsonString(um, "adapter")) |a| spec.adapter = a;
        if (getJsonString(um, "mode")) |m| {
            spec.mode = AdapterMode.fromString(m);
            if (spec.mode == .elm) {
                spec.num_tokens = 20;
                spec.optimizer = .adamw;
            } else if (spec.mode == .cspd) {
                spec.num_tokens = 256;
                spec.optimizer = .muon;
            }
        }
        if (getJsonInt(um, "num_tokens")) |nt| {
            spec.num_tokens = @intCast(@max(nt, 1));
        }
        if (getJsonString(um, "optimizer")) |opt| {
            spec.optimizer = OptimizerKind.fromString(opt);
        }
        if (getJsonBool(um, "pinned_prefix_swa")) |p| {
            spec.pinned_prefix_swa = p;
        }
        if (getJsonBool(um, "is_varloop")) |vl| {
            spec.is_varloop = vl;
        }
        if (getJsonInt(um, "num_passes")) |np| {
            spec.num_passes = @intCast(@max(np, 1));
        }
        if (getJsonBool(um, "loop_share_cache")) |lsc| {
            spec.loop_share_cache = lsc;
        }
    }

    return .{
        .session_id = session_id,
        .model_seq_id = model_seq_id,
        .base_model = base_model,
        .spec = spec,
    };
}

/// Parses ForwardBackwardRequest from JSON body into an owned `ParsedForwardBackwardRequest`.
pub fn parseForwardBackwardRequest(allocator: Allocator, body: []const u8) !ParsedForwardBackwardRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;

    const model_id_str = getJsonString(root, "model_id") orelse return error.MissingModelId;
    const seq_id = getJsonInt(root, "seq_id");

    // Official Tinker wraps in `forward_backward_input` or `forward_input`; also allow flat top-level.
    const fbi = getJsonObject(root, "forward_backward_input") orelse
        getJsonObject(root, "forward_input") orelse
        root;

    const loss_fn_str = getJsonString(fbi, "loss_fn") orelse "cross_entropy";
    const loss_fn = LossFnType.fromString(loss_fn_str) orelse return error.UnsupportedLossFn;

    var kl_beta: f32 = switch (loss_fn) {
        .dr_grpo, .dro, .stable_reinforce => 0.01,
        else => 0.0,
    };
    var clip_low: f32 = 0.2;
    var clip_high: f32 = 0.2;
    if (getJsonObject(fbi, "loss_fn_config")) |cfg| {
        if (getJsonFloat(cfg, "kl_beta")) |v| kl_beta = @floatCast(v);
        if (getJsonFloat(cfg, "kl_coeff")) |v| kl_beta = @floatCast(v);
        if (getJsonFloat(cfg, "clip_low_threshold")) |v| clip_low = @floatCast(v);
        if (getJsonFloat(cfg, "clip_high_threshold")) |v| clip_high = @floatCast(v);
    }

    const data_val = fbi.get("data") orelse return error.MissingData;
    if (data_val != .array) return error.InvalidData;

    var datums: std.ArrayList(ParsedDatum) = .empty;
    errdefer {
        for (datums.items) |*d| d.deinit(allocator);
        datums.deinit(allocator);
    }

    for (data_val.array.items) |d_val| {
        if (d_val != .object) return error.InvalidDatum;
        const d_obj = d_val.object;
        const mi_val = d_obj.get("model_input") orelse return error.MissingModelInput;
        var input_tokens = try extractModelInputTokens(allocator, mi_val);
        errdefer allocator.free(input_tokens);

        var target_tokens: []u32 = &.{};
        errdefer allocator.free(target_tokens);
        var weights: []f32 = &.{};
        errdefer allocator.free(weights);
        var advantages: []f32 = &.{};
        errdefer allocator.free(advantages);
        var logprobs: []f32 = &.{};
        errdefer allocator.free(logprobs);
        var ref_logprobs: []f32 = &.{};
        errdefer allocator.free(ref_logprobs);
        var d_clip_low: f32 = clip_low;
        var d_clip_high: f32 = clip_high;

        if (getJsonObject(d_obj, "loss_fn_inputs")) |lfi| {
            if (lfi.get("target_tokens")) |v| {
                target_tokens = try extractU32Array(allocator, v);
            }
            if (lfi.get("weights")) |v| {
                weights = try extractF32Array(allocator, v);
            }
            if (lfi.get("advantages")) |v| {
                advantages = try extractF32Array(allocator, v);
            }
            if (lfi.get("logprobs")) |v| {
                logprobs = try extractF32Array(allocator, v);
            }
            if (lfi.get("ref_logprobs")) |v| {
                ref_logprobs = try extractF32Array(allocator, v);
            }
            if (lfi.get("clip_low_threshold")) |v| {
                const tmp = try extractF32Array(allocator, v);
                defer allocator.free(tmp);
                if (tmp.len > 0) d_clip_low = tmp[0] else if (jsonValueToF32(v)) |f| d_clip_low = f;
            }
            if (lfi.get("clip_high_threshold")) |v| {
                const tmp = try extractF32Array(allocator, v);
                defer allocator.free(tmp);
                if (tmp.len > 0) d_clip_high = tmp[0] else if (jsonValueToF32(v)) |f| d_clip_high = f;
            }
        }

        // If target_tokens omitted, derive shifted next-token targets from input_tokens
        if (target_tokens.len == 0 and input_tokens.len > 0) {
            allocator.free(target_tokens);
            target_tokens = &.{};
            target_tokens = try allocator.alloc(u32, input_tokens.len);
            for (0..input_tokens.len) |i| {
                target_tokens[i] = if (i + 1 < input_tokens.len) input_tokens[i + 1] else input_tokens[i];
            }
        }
        // Only default omitted `weights` to 1.0 for cross_entropy; for RL losses keep `weights`
        // empty so the engine masks active tokens from `advantages != 0` instead of prompt+completion.
        if (loss_fn == .cross_entropy and weights.len == 0 and target_tokens.len > 0) {
            allocator.free(weights);
            weights = &.{};
            weights = try allocator.alloc(f32, target_tokens.len);
            @memset(weights, 1.0);
        }

        // Make sure input_tokens is at least length 1 if empty
        if (input_tokens.len == 0 and target_tokens.len > 0) {
            allocator.free(input_tokens);
            input_tokens = &.{};
            input_tokens = try allocator.dupe(u32, target_tokens);
        }

        try datums.append(allocator, .{
            .input_tokens = input_tokens,
            .target_tokens = target_tokens,
            .weights = weights,
            .advantages = advantages,
            .logprobs = logprobs,
            .ref_logprobs = ref_logprobs,
            .clip_low_threshold = d_clip_low,
            .clip_high_threshold = d_clip_high,
        });
    }

    const model_id = try allocator.dupe(u8, model_id_str);
    errdefer allocator.free(model_id);

    return .{
        .model_id = model_id,
        .seq_id = seq_id,
        .loss_fn = loss_fn,
        .kl_beta = kl_beta,
        .clip_low = clip_low,
        .clip_high = clip_high,
        .data = try datums.toOwnedSlice(allocator),
    };
}

/// Parses OptimStepRequest supporting `adam_params`, `muon_params`, `optimizer_params`, and `optim_params`.
pub fn parseOptimStepRequest(allocator: Allocator, body: []const u8) !ParsedOptimStepRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    const model_id_str = getJsonString(root, "model_id") orelse return error.MissingModelId;

    var req: ParsedOptimStepRequest = .{
        .model_id = try allocator.dupe(u8, model_id_str),
        .seq_id = getJsonInt(root, "seq_id"),
    };
    errdefer req.deinit(allocator);

    if (getJsonObject(root, "muon_params")) |mp| {
        req.optimizer_override = .muon;
        fillMuonParams(&req.muon, mp);
    } else if (getJsonObject(root, "optimizer_params")) |op| {
        if (getJsonString(op, "type")) |t| {
            req.optimizer_override = OptimizerKind.fromString(t);
        }
        if (req.optimizer_override == .muon or req.optimizer_override == .dimuon) {
            fillMuonParams(&req.muon, op);
        } else {
            fillAdamParams(&req.adam, op);
        }
    } else if (getJsonObject(root, "optim_params")) |op| {
        if (getJsonString(op, "type")) |t| {
            req.optimizer_override = OptimizerKind.fromString(t);
        }
        if (req.optimizer_override == .muon or req.optimizer_override == .dimuon) {
            fillMuonParams(&req.muon, op);
        } else {
            fillAdamParams(&req.adam, op);
        }
    } else if (getJsonObject(root, "adam_params")) |ap| {
        if (getJsonString(ap, "type")) |t| {
            req.optimizer_override = OptimizerKind.fromString(t);
        }
        fillAdamParams(&req.adam, ap);
        fillMuonParams(&req.muon, ap);
    }

    return req;
}

fn fillAdamParams(p: *AdamParams, obj: std.json.ObjectMap) void {
    if (getJsonFloat(obj, "learning_rate")) |v| p.learning_rate = @floatCast(v);
    if (getJsonFloat(obj, "beta1")) |v| p.beta1 = @floatCast(v);
    if (getJsonFloat(obj, "beta2")) |v| p.beta2 = @floatCast(v);
    if (getJsonFloat(obj, "eps")) |v| p.eps = @floatCast(v);
    if (getJsonFloat(obj, "weight_decay")) |v| p.weight_decay = @floatCast(v);
    if (getJsonFloat(obj, "grad_clip_norm")) |v| p.grad_clip_norm = @floatCast(v);
}

fn fillMuonParams(p: *MuonParams, obj: std.json.ObjectMap) void {
    if (getJsonFloat(obj, "learning_rate")) |v| p.learning_rate = @floatCast(v);
    if (getJsonFloat(obj, "momentum")) |v| p.momentum = @floatCast(v);
    if (getJsonFloat(obj, "beta1")) |v| p.momentum = @floatCast(v);
    if (getJsonInt(obj, "ns_steps")) |v| p.ns_steps = @intCast(@max(v, 1));
    if (getJsonFloat(obj, "rms_scale")) |v| p.rms_scale = @floatCast(v);
    if (getJsonFloat(obj, "weight_decay")) |v| p.weight_decay = @floatCast(v);
    if (getJsonFloat(obj, "grad_clip_norm")) |v| p.grad_clip_norm = @floatCast(v);
}

/// Parses SampleRequest (`asample`) including optional LoopCD & `num_passes` fields.
pub fn parseSampleRequest(allocator: Allocator, body: []const u8, default_loopcd: bool) !ParsedSampleRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;

    const prompt_val = root.get("prompt") orelse return error.MissingPrompt;
    const prompt_tokens = try extractModelInputTokens(allocator, prompt_val);
    var owns_prompt = true;
    errdefer if (owns_prompt) allocator.free(prompt_tokens);

    var req: ParsedSampleRequest = .{
        .sampling_session_id = null,
        .model_path = null,
        .base_model = null,
        .model_id = null,
        .seq_id = getJsonInt(root, "seq_id"),
        .num_samples = @intCast(@max(getJsonInt(root, "num_samples") orelse 1, 1)),
        .prompt_tokens = prompt_tokens,
        .stop_tokens = &.{},
        .prompt_logprobs = getJsonBool(root, "prompt_logprobs") orelse false,
        .loopcd = .{ .enabled = default_loopcd, .mode = if (default_loopcd) .logits else .none },
    };
    owns_prompt = false;
    errdefer req.deinit(allocator);

    if (getJsonString(root, "sampling_session_id")) |s| req.sampling_session_id = try allocator.dupe(u8, s);
    if (getJsonString(root, "model_path")) |s| req.model_path = try allocator.dupe(u8, s);
    if (getJsonString(root, "base_model")) |s| req.base_model = try allocator.dupe(u8, s);
    if (getJsonString(root, "model_id")) |s| req.model_id = try allocator.dupe(u8, s);
    req.stop_tokens = try allocator.alloc(u32, 0);

    if (getJsonInt(root, "num_passes")) |np| {
        req.num_passes = @intCast(@max(np, 1));
    }
    if (getJsonBool(root, "loop_share_cache")) |lsc| {
        req.loop_share_cache = lsc;
    }

    if (getJsonObject(root, "sampling_params")) |sp| {
        if (getJsonInt(sp, "max_tokens")) |mt| req.max_tokens = @intCast(@max(mt, 1));
        if (getJsonFloat(sp, "temperature")) |t| req.temperature = @floatCast(t);
        if (getJsonFloat(sp, "top_p")) |tp| req.top_p = @floatCast(tp);
        if (getJsonInt(sp, "top_k")) |tk| req.top_k = @intCast(tk);
        if (getJsonInt(sp, "seed")) |sd| req.seed = @bitCast(sd);
        if (getJsonInt(sp, "num_passes")) |np| req.num_passes = @intCast(@max(np, 1));
        if (getJsonBool(sp, "loop_share_cache")) |lsc| req.loop_share_cache = lsc;

        if (sp.get("stop")) |stop_val| {
            if (stop_val == .array) {
                var stops: std.ArrayList(u32) = .empty;
                defer stops.deinit(allocator);
                for (stop_val.array.items) |it| {
                    if (jsonValueToU32(it)) |tok| try stops.append(allocator, tok);
                }
                allocator.free(req.stop_tokens);
                req.stop_tokens = &.{};
                req.stop_tokens = try stops.toOwnedSlice(allocator);
            }
        }
        parseLoopCDInto(&req.loopcd, sp);
    }

    // Also allow loopcd at top-level or inside user_metadata
    parseLoopCDInto(&req.loopcd, root);
    if (getJsonObject(root, "user_metadata")) |um| {
        parseLoopCDInto(&req.loopcd, um);
        if (getJsonInt(um, "num_passes")) |np| req.num_passes = @intCast(@max(np, 1));
    }

    return req;
}

fn parseLoopCDInto(dst: *LoopCDParams, obj: std.json.ObjectMap) void {
    if (obj.get("loopcd")) |lc| {
        switch (lc) {
            .bool => |b| {
                dst.enabled = b;
                if (b and dst.mode == .none) dst.mode = .logits;
            },
            .object => |lo| {
                dst.enabled = getJsonBool(lo, "enabled") orelse true;
                if (getJsonString(lo, "mode")) |m| dst.mode = LoopCDMode.fromString(m);
                if (dst.enabled and dst.mode == .none) dst.mode = .hidden;
                if (getJsonFloat(lo, "alpha")) |a| dst.alpha = @floatCast(a);
                if (getJsonFloat(lo, "beta")) |b| dst.beta = @floatCast(b);
                if (getJsonFloat(lo, "apc_beta")) |b| dst.beta = @floatCast(b);
                if (getJsonInt(lo, "contrast_pass")) |cp| dst.contrast_pass = @intCast(@max(cp, 1));
                if (getJsonBool(lo, "adaptive_margin")) |am| dst.adaptive_margin = am;
                if (getJsonFloat(lo, "omega_max")) |om| dst.omega_max = @floatCast(om);
            },
            else => {},
        }
    }
    if (getJsonBool(obj, "loopcd_enabled")) |b| dst.enabled = b;
    if (getJsonFloat(obj, "loopcd_alpha")) |a| dst.alpha = @floatCast(a);
    if (getJsonFloat(obj, "loopcd_beta")) |b| dst.beta = @floatCast(b);
    if (getJsonInt(obj, "loopcd_contrast_pass")) |cp| dst.contrast_pass = @intCast(@max(cp, 1));
}

pub fn parseSaveWeightsRequest(allocator: Allocator, body: []const u8, for_sampler: bool) !ParsedSaveWeightsRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    const model_id_str = getJsonString(root, "model_id") orelse return error.MissingModelId;

    return .{
        .model_id = try allocator.dupe(u8, model_id_str),
        .path = if (getJsonString(root, "path")) |p| try allocator.dupe(u8, p) else null,
        .for_sampler = for_sampler,
        .sampling_session_seq_id = getJsonInt(root, "sampling_session_seq_id"),
        .overwrite = getJsonBool(root, "overwrite") orelse false,
    };
}

pub fn parseLoadWeightsRequest(allocator: Allocator, body: []const u8) !ParsedLoadWeightsRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const root = parsed.value.object;
    const path_str = getJsonString(root, "path") orelse return error.MissingPath;

    return .{
        .session_id = if (getJsonString(root, "session_id")) |s| try allocator.dupe(u8, s) else null,
        .model_id = if (getJsonString(root, "model_id")) |s| try allocator.dupe(u8, s) else null,
        .model_seq_id = getJsonInt(root, "model_seq_id") orelse 0,
        .base_model = if (getJsonString(root, "base_model")) |s| try allocator.dupe(u8, s) else null,
        .path = try allocator.dupe(u8, path_str),
        .optimizer = getJsonBool(root, "optimizer") orelse false,
    };
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "tinker_types parseCreateModelRequest ELM and CSPD metadata" {
    const allocator = std.testing.allocator;
    const body =
        \\{"session_id":"sess-1","model_seq_id":0,"base_model":"thinkingmachines/Inkling-2-Mini",
        \\"user_metadata":{"adapter":"soft_prompt","mode":"elm","num_tokens":20,"optimizer":"adamw","pinned_prefix_swa":true,"num_passes":3}}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, body, .{});
    defer parsed.deinit();

    const req = try parseCreateModelRequest(parsed.value.object, false);
    try std.testing.expectEqualStrings("sess-1", req.session_id);
    try std.testing.expectEqual(AdapterMode.elm, req.spec.mode);
    try std.testing.expectEqual(@as(u32, 20), req.spec.num_tokens);
    try std.testing.expectEqual(OptimizerKind.adamw, req.spec.optimizer);
    try std.testing.expect(req.spec.pinned_prefix_swa);
    try std.testing.expect(!req.spec.is_varloop);
}

test "tinker_types parseForwardBackwardRequest with TensorData and dr_grpo" {
    const allocator = std.testing.allocator;
    const body =
        \\{"model_id":"model-1","forward_backward_input":{
        \\"loss_fn":"dr_grpo",
        \\"loss_fn_config":{"kl_beta":0.04,"clip_low_threshold":0.2,"clip_high_threshold":0.28},
        \\"data":[{"model_input":{"chunks":[{"tokens":[10,20,30],"type":"encoded_text"}]},
        \\"loss_fn_inputs":{
        \\"target_tokens":{"data":[20,30,40],"dtype":"int64","shape":[3]},
        \\"weights":{"data":[1.0,1.0,1.0],"dtype":"float32","shape":[3]},
        \\"advantages":{"data":[0.5,0.5,0.5],"dtype":"float32","shape":[3]},
        \\"logprobs":{"data":[-1.2,-0.8,-0.5],"dtype":"float32","shape":[3]}}}]}}
    ;
    var req = try parseForwardBackwardRequest(allocator, body);
    defer req.deinit(allocator);

    try std.testing.expectEqualStrings("model-1", req.model_id);
    try std.testing.expectEqual(LossFnType.dr_grpo, req.loss_fn);
    try std.testing.expectEqual(@as(usize, 1), req.data.len);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, req.data[0].input_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 20, 30, 40 }, req.data[0].target_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), req.data[0].advantages[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.2), req.data[0].logprobs[0], 1e-6);
}

test "tinker_types parseSampleRequest with LoopCD" {
    const allocator = std.testing.allocator;
    const body =
        \\{"sampling_session_id":"samp-1","num_samples":2,
        \\"prompt":{"chunks":[{"tokens":[1,2,3,4],"type":"encoded_text"}]},
        \\"sampling_params":{"max_tokens":16,"temperature":0.7,"loopcd":{"enabled":true,"mode":"logits","alpha":0.6,"beta":0.1,"contrast_pass":1},"num_passes":2}}
    ;
    var req = try parseSampleRequest(allocator, body, false);
    defer req.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 2), req.num_samples);
    try std.testing.expectEqual(@as(u32, 16), req.max_tokens);
    try std.testing.expect(req.loopcd.enabled);
    try std.testing.expectEqual(LoopCDMode.logits, req.loopcd.mode);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), req.loopcd.alpha, 1e-6);
    try std.testing.expectEqual(@as(u32, 2), req.num_passes);
}

test "tinker_types parseSampleRequest OOM unwind has no double-free or leak" {
    const body =
        \\{"sampling_session_id":"samp-1","model_path":"tinker://m/w","base_model":"bm","model_id":"m-1","num_samples":2,
        \\"prompt":{"chunks":[{"tokens":[1,2,3,4],"type":"encoded_text"}]},
        \\"sampling_params":{"max_tokens":16,"stop":[10,20]}}
    ;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        const res = parseSampleRequest(fa.allocator(), body, false);
        if (res) |*r_const| {
            var r = r_const.*;
            r.deinit(fa.allocator());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }
}

test "tinker_types parseForwardBackwardRequest parses ref_logprobs, kl_beta defaults, and RL omitted weights" {
    const allocator = std.testing.allocator;
    // 1. CISPO without kl_beta or weights: kl_beta defaults to 0.0, weights stays empty, ref_logprobs parsed cleanly
    const cispo_body =
        \\{"model_id":"m-1","forward_backward_input":{"loss_fn":"cispo","data":[{
        \\"model_input":{"chunks":[{"tokens":[1,2,3]}]},
        \\"loss_fn_inputs":{
        \\"target_tokens":[2,3,4],
        \\"advantages":[0.0,1.0,1.0],
        \\"logprobs":[-1.0,-0.5,-0.2],
        \\"ref_logprobs":[-1.1,-0.6,-0.3]}}]}}
    ;
    var req1 = try parseForwardBackwardRequest(allocator, cispo_body);
    defer req1.deinit(allocator);
    try std.testing.expectEqual(LossFnType.cispo, req1.loss_fn);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), req1.kl_beta, 1e-7);
    try std.testing.expectEqual(@as(usize, 0), req1.data[0].weights.len);
    try std.testing.expectEqual(@as(usize, 3), req1.data[0].ref_logprobs.len);
    try std.testing.expectApproxEqAbs(@as(f32, -0.6), req1.data[0].ref_logprobs[1], 1e-6);

    // 2. PPO with explicit kl_beta in loss_fn_config
    const ppo_body =
        \\{"model_id":"m-1","forward_backward_input":{"loss_fn":"ppo","loss_fn_config":{"kl_beta":0.05},"data":[{
        \\"model_input":{"chunks":[{"tokens":[1,2]}]},
        \\"loss_fn_inputs":{"target_tokens":[2,3],"advantages":[0.0,0.5],"logprobs":[-1.0,-0.5]}}]}}
    ;
    var req2 = try parseForwardBackwardRequest(allocator, ppo_body);
    defer req2.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), req2.kl_beta, 1e-6);
}
