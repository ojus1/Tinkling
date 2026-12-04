const std = @import("std");
const Allocator = std.mem.Allocator;
const rocm = @import("rocm");
const kernels_moe = @import("kernels_moe");
const hetero = @import("hetero");
const model = @import("model");
const server = @import("server");

const types = server.types;
const sched_mod = server.scheduler;
const http_mod = server.http;

const CliOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_dir: ?[]const u8 = null,
    memory_dir: ?[]const u8 = null,
    spill_dir: ?[]const u8 = null,
    synthetic_test: bool = false,
    enable_igpu: bool = false,
    pinned_prefix_swa: bool = false,
    loop_num_passes: ?u32 = null,
    loop_share_cache: bool = false,
    loopcd_enabled: bool = false,
    loopcd_mode: model.LoopCDMode = .hidden,
    loopcd_alpha: f32 = 0.35,
    loopcd_contrast_pass: u32 = 1,
    loopcd_adaptive: bool = false,
    loopcd_apc_beta: f32 = 0.1,
    show_help: bool = false,
};

fn parseCli(args_vec: std.process.Args) !CliOptions {
    var opts: CliOptions = .{};
    var it = std.process.Args.Iterator.init(args_vec);
    _ = it.next(); // program name

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            opts.show_help = true;
        } else if (std.mem.eql(u8, arg, "--host")) {
            opts.host = it.next() orelse return error.MissingFlagValue;
        } else if (std.mem.eql(u8, arg, "--port")) {
            const p = it.next() orelse return error.MissingFlagValue;
            opts.port = try std.fmt.parseInt(u16, p, 10);
        } else if (std.mem.eql(u8, arg, "--model-dir")) {
            opts.model_dir = it.next() orelse return error.MissingFlagValue;
        } else if (std.mem.eql(u8, arg, "--memory-dir")) {
            opts.memory_dir = it.next() orelse return error.MissingFlagValue;
        } else if (std.mem.eql(u8, arg, "--spill-dir")) {
            opts.spill_dir = it.next() orelse return error.MissingFlagValue;
        } else if (std.mem.eql(u8, arg, "--synthetic-test")) {
            opts.synthetic_test = true;
        } else if (std.mem.eql(u8, arg, "--enable-igpu")) {
            opts.enable_igpu = true;
        } else if (std.mem.eql(u8, arg, "--pinned-prefix-swa")) {
            opts.pinned_prefix_swa = true;
        } else if (std.mem.eql(u8, arg, "--loop-num-passes")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.loop_num_passes = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--loop-share-cache")) {
            opts.loop_share_cache = true;
        } else if (std.mem.eql(u8, arg, "--loopcd")) {
            opts.loopcd_enabled = true;
            // Allow optional mode argument (`--loopcd hidden|logits|off`) or bare `--loopcd` flag.
            // Peek-less handling: check if `--loopcd=mode` was used; bare `--loopcd` enables hidden mode.
        } else if (std.mem.startsWith(u8, arg, "--loopcd=")) {
            const mode_str = arg["--loopcd=".len..];
            if (std.ascii.eqlIgnoreCase(mode_str, "off") or std.ascii.eqlIgnoreCase(mode_str, "none")) {
                opts.loopcd_enabled = false;
            } else if (std.ascii.eqlIgnoreCase(mode_str, "logits")) {
                opts.loopcd_enabled = true;
                opts.loopcd_mode = .logits;
            } else {
                opts.loopcd_enabled = true;
                opts.loopcd_mode = .hidden;
            }
        } else if (std.mem.eql(u8, arg, "--loopcd-alpha")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.loopcd_alpha = try std.fmt.parseFloat(f32, v);
        } else if (std.mem.eql(u8, arg, "--loopcd-contrast-pass")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.loopcd_contrast_pass = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--loopcd-adaptive")) {
            opts.loopcd_adaptive = true;
        } else if (std.mem.eql(u8, arg, "--loopcd-apc-beta")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.loopcd_apc_beta = try std.fmt.parseFloat(f32, v);
        } else {
            std.log.warn("ignoring unknown CLI flag: {s}", .{arg});
        }
    }
    return opts;
}

fn printUsage() void {
    std.debug.print(
        \\inkling-tinker-server — Native Zig + ROCm Tinker API v1 Server for Inkling-2-Mini & Varloop
        \\
        \\Options:
        \\  --host <addr>                 Bind address (default: 127.0.0.1)
        \\  --port <port>                 TCP listen port (default: 8080)
        \\  --model-dir <path>            Path to Inkling-2-Mini / TML-d24-varloop safetensors directory
        \\  --memory-dir <path>           Tier-2 directory for ELM/CSPD soft-prompt memory pool
        \\  --spill-dir <path>            Tier-2 SSD spill directory for 64K activation checkpoints
        \\  --synthetic-test              Boot fast micro-dimension GPU engine on RX 7900 XTX
        \\  --enable-igpu                 Enable Intel UHD 630 Vulkan compute backend for ELM retrieval
        \\  --pinned-prefix-swa           Enable Prefix-Pinned SWA-1024 by default on soft-prompt models
        \\  --loop-num-passes <1..5>      Default active loop passes
        \\  --loop-share-cache            Enable shared KV cache across loop passes (varloop only)
        \\  --loopcd[=hidden|logits|off]  Enable LoopCD contrastive decoding by default
        \\  --loopcd-alpha <f32>          LoopCD guidance strength (default: 0.35)
        \\  --loopcd-contrast-pass <u32>  LoopCD 1-indexed amateur pass (default: 1)
        \\  --loopcd-adaptive             Enable adaptive margin weighting (logits mode)
        \\  --loopcd-apc-beta <f32>       Adaptive plausibility constraint cutoff (default: 0.1)
        \\  -h, --help                    Show this help message
        \\
    , .{});
}

/// Real GPU Engine Adapter wiring `model.Inkling2Engine` + `hetero.ElmMemoryPool` into
/// `server.scheduler.EngineBackend`. Runs strictly serialized on the Scheduler's GPU thread
/// for GPU ops, with a lightweight mutex protecting `memory_pool` for concurrent HTTP memory routes.
const GpuEngineAdapter = struct {
    allocator: Allocator,
    io: std.Io,
    engine: *model.Inkling2Engine,
    tokenizer: *const server.tokenizer.Tokenizer,
    opts: CliOptions,
    soft_prompts: std.StringHashMapUnmanaged(model.SoftPromptState) = .empty,
    /// Maps `tinker://...` checkpoint paths to stored memory IDs in `engine.memory_pool`.
    ckpt_to_mem: std.StringHashMapUnmanaged([]u8) = .empty,
    mem_mutex: std.Io.Mutex = .init,
    next_mem_seq: u64 = 1,
    next_sample_seed: u64 = 0x517cc1b727220a95,

    fn init(
        allocator: Allocator,
        io: std.Io,
        engine: *model.Inkling2Engine,
        tokenizer: *const server.tokenizer.Tokenizer,
        opts: CliOptions,
    ) GpuEngineAdapter {
        return .{
            .allocator = allocator,
            .io = io,
            .engine = engine,
            .tokenizer = tokenizer,
            .opts = opts,
        };
    }

    fn deinit(self: *GpuEngineAdapter) void {
        var sp_it = self.soft_prompts.iterator();
        while (sp_it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            kv.value_ptr.deinit();
        }
        self.soft_prompts.deinit(self.allocator);

        var cm_it = self.ckpt_to_mem.iterator();
        while (cm_it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            self.allocator.free(kv.value_ptr.*);
        }
        self.ckpt_to_mem.deinit(self.allocator);
    }

    fn backend(self: *GpuEngineAdapter) sched_mod.EngineBackend {
        return .{
            .ctx = self,
            .vtable = &.{
                .createModel = createModel,
                .forwardBackward = forwardBackward,
                .optimStep = optimStep,
                .sample = sample,
                .saveWeights = saveWeights,
                .loadWeights = loadWeights,
                .memoryRetrieve = memoryRetrieve,
                .memoryCompose = memoryCompose,
            },
        };
    }

    fn mapLossType(lt: types.LossFnType) kernels_moe.LossFnType {
        return switch (lt) {
            .cross_entropy => .cross_entropy,
            .importance_sampling => .importance_sampling,
            .ppo => .ppo,
            .dr_grpo => .dr_grpo,
            .cispo => .cispo,
            .dro => .dro,
            .gspo => .ppo,
            .stable_reinforce => .dr_grpo,
            .custom => .cross_entropy,
        };
    }

    fn mapOptimizer(opt: types.OptimizerKind) model.config.OptimizerType {
        return switch (opt) {
            .muon, .dimuon => .muon,
            .adamw => .adamw,
        };
    }

    fn mapSoftPromptConfig(spec: types.SoftPromptSpec) model.SoftPromptConfig {
        var sp_cfg = if (spec.mode == .elm) model.SoftPromptConfig.elmDefault() else model.SoftPromptConfig.cspdDefault();
        sp_cfg.num_tokens = spec.num_tokens;
        sp_cfg.optimizer = mapOptimizer(spec.optimizer);
        sp_cfg.pinned_prefix_swa = spec.pinned_prefix_swa;
        return sp_cfg;
    }

    fn clampToken(self: *const GpuEngineAdapter, tok: u32) u32 {
        const vocab = self.engine.cfg.unpadded_vocab_size;
        return if (tok < vocab) tok else tok % vocab;
    }

    fn computePromptMeanKey(self: *const GpuEngineAdapter, allocator: Allocator, prompt_data: []const f32, num_tokens: u32) ![]f32 {
        const d: usize = self.engine.cfg.hidden_size;
        const key = try allocator.alloc(f32, d);
        @memset(key, 0.0);
        if (num_tokens > 0 and prompt_data.len >= @as(usize, num_tokens) * d) {
            for (0..num_tokens) |k| {
                const row = prompt_data[k * d .. (k + 1) * d];
                for (0..d) |j| key[j] += row[j];
            }
            const inv: f32 = 1.0 / @as(f32, @floatFromInt(num_tokens));
            for (key) |*v| v.* *= inv;
        }
        return key;
    }

    fn createModel(
        ctx: *anyopaque,
        _: Allocator,
        model_id: []const u8,
        _: []const u8,
        spec: types.SoftPromptSpec,
    ) anyerror!void {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const sp_cfg = mapSoftPromptConfig(spec);

        // Deterministic per-model seed derived from model_id
        var seed: u64 = 0x9e3779b97f4a7c15;
        for (model_id) |c| seed = seed *% 31 +% c;

        var sp = try self.engine.createSoftPrompt(model_id, sp_cfg, null, seed);
        errdefer sp.deinit();

        const key_id = try self.allocator.dupe(u8, model_id);
        errdefer self.allocator.free(key_id);
        try self.soft_prompts.put(self.allocator, key_id, sp);

        // Also seed this soft prompt into the ELM/CSPD memory pool so immediate retrieve/compose works.
        const mean_key = try self.computePromptMeanKey(self.allocator, sp.host_params_f32, sp.num_tokens);
        defer self.allocator.free(mean_key);
        self.mem_mutex.lockUncancelable(self.io);
        defer self.mem_mutex.unlock(self.io);
        try self.engine.memory_pool.put(
            model_id,
            sp.num_tokens,
            sp.host_params_f32,
            mean_key,
            null,
            0,
            spec.mode.toString(),
            self.opts.memory_dir != null,
        );
    }

    fn forwardBackward(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedForwardBackwardRequest,
        spec: types.SoftPromptSpec,
    ) anyerror![]u8 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const t0 = std.Io.Timestamp.now(self.io, .awake);

        const sp_ptr = self.soft_prompts.getPtr(req.model_id);
        const loss_type = mapLossType(req.loss_fn);

        // If `forward_only` (POST /api/v1/forward), preserve soft-prompt gradients so we don't perturb training state.
        var saved_grad: ?[]f32 = null;
        defer if (saved_grad) |sg| {
            if (sp_ptr) |sp| {
                if (sp.byteLen() > 0) {
                    self.engine.hip_ctx.memcpyAsync(
                        sp.grad_f32,
                        @ptrCast(sg.ptr),
                        sp.byteLen(),
                        .HostToDevice,
                        self.engine.compute_stream,
                    ) catch {};
                    self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream) catch {};
                }
            }
            allocator.free(sg);
        };
        if (req.forward_only) {
            if (sp_ptr) |sp| {
                if (sp.numElements() > 0) {
                    const buf = try allocator.alloc(f32, sp.numElements());
                    try self.engine.hip_ctx.memcpyAsync(
                        @ptrCast(buf.ptr),
                        sp.grad_f32,
                        sp.byteLen(),
                        .DeviceToHost,
                        self.engine.compute_stream,
                    );
                    try self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream);
                    saved_grad = buf;
                }
            }
        }

        var outputs = try allocator.alloc(types.LossFnOutputDatum, req.data.len);
        var built_outputs: usize = 0;
        defer {
            for (outputs[0..built_outputs]) |o| {
                allocator.free(o.logprobs.data);
                allocator.free(o.elementwise_loss.data);
            }
            allocator.free(outputs);
        }

        var loss_sum: f64 = 0.0;
        var total_tokens: usize = 0;
        var last_grad_norm: f64 = 0.0;

        for (req.data, 0..) |d, di| {
            const n = @min(d.input_tokens.len, d.target_tokens.len);
            if (n == 0) {
                outputs[di] = .{
                    .logprobs = .{ .data = try allocator.alloc(f32, 0), .shape = .{0} },
                    .elementwise_loss = .{ .data = try allocator.alloc(f32, 0), .shape = .{0} },
                };
                built_outputs += 1;
                continue;
            }

            const toks = try allocator.alloc(u32, n);
            defer allocator.free(toks);
            const tgts = try allocator.alloc(i32, n);
            defer allocator.free(tgts);
            const wts = try allocator.alloc(f32, n);
            defer allocator.free(wts);

            for (0..n) |t| {
                toks[t] = self.clampToken(d.input_tokens[t]);
                tgts[t] = @intCast(self.clampToken(d.target_tokens[t]));
                if (t < d.weights.len) {
                    wts[t] = d.weights[t];
                } else if (loss_type != .cross_entropy and t < d.advantages.len) {
                    // When RL caller omits `weights`, mask active tokens via `advantages != 0`
                    // so prompt tokens are never penalized by `kl_beta`.
                    wts[t] = if (d.advantages[t] != 0.0) 1.0 else 0.0;
                } else {
                    wts[t] = 1.0;
                }
            }

            var rl_inputs: ?model.RlLossInputs = null;
            if (loss_type != .cross_entropy) {
                const clip_low = if (d.clip_low_threshold < 0.5) 1.0 - d.clip_low_threshold else d.clip_low_threshold;
                const clip_high = if (d.clip_high_threshold < 0.5) 1.0 + d.clip_high_threshold else d.clip_high_threshold;
                // Official Tinker API spec: ALL loss functions (CE, IS, PPO, CISPO, DR-GRPO, DRO)
                // compute exact unnormalized token sums (`normalize_ce_weights = false`) so pre-scaled
                // `weights` / `advantages` are never cancelled or distorted per datum!
                rl_inputs = .{
                    .old_logprobs = if (d.logprobs.len >= n) d.logprobs[0..n] else null,
                    .ref_logprobs = if (d.ref_logprobs.len >= n)
                        d.ref_logprobs[0..n]
                    else if (d.logprobs.len >= n)
                        d.logprobs[0..n]
                    else
                        null,
                    .advantages = if (d.advantages.len >= n) d.advantages[0..n] else null,
                    .clip_low = clip_low,
                    .clip_high = clip_high,
                    .kl_beta = req.kl_beta,
                    .normalize_ce_weights = false,
                };
            } else if (d.weights.len > 0) {
                // Official Tinker API spec: backend CE is `L = sum(-logprobs * weights)` without
                // per-sequence `1/sum(weights)` rescaling, so signed gradients from `forward_backward_custom`
                // (DPO, SDFT, KL distillation) preserve exact chosen/rejected symmetry.
                rl_inputs = .{ .normalize_ce_weights = false };
            }

            const passes_opt: ?u32 = if (spec.is_varloop) spec.num_passes else null;
            var fb_res = try self.engine.forwardBackwardEx(
                toks,
                tgts,
                wts,
                loss_type,
                rl_inputs,
                sp_ptr,
                passes_opt,
                req.forward_only,
            );
            defer fb_res.deinit();

            const lps_copy = try allocator.dupe(f32, fb_res.logprobs);
            errdefer allocator.free(lps_copy);
            const els = try allocator.alloc(f32, lps_copy.len);
            errdefer allocator.free(els);
            const rl_cfg = rl_inputs orelse model.RlLossInputs{};
            var datum_loss_sum: f64 = 0.0;
            for (lps_copy, 0..) |lp, t| {
                const w = if (t < wts.len) wts[t] else 1.0;
                const tok_l: f32 = if (loss_type == .cross_entropy)
                    -lp * w
                else if (w == 0.0)
                    0.0
                else blk: {
                    const olp: f32 = if (rl_cfg.old_logprobs) |o| o[t] else lp;
                    const rlp: f32 = if (rl_cfg.ref_logprobs) |r| r[t] else olp;
                    const adv: f32 = if (rl_cfg.advantages) |a| a[t] else 1.0;
                    const log_r = std.math.clamp(lp - olp, -20.0, 20.0);
                    const r = @exp(log_r);
                    const r_clip = std.math.clamp(r, rl_cfg.clip_low, rl_cfg.clip_high);
                    const kl: f32 = if (rl_cfg.kl_beta != 0.0) kl_blk: {
                        const delta = std.math.clamp(rlp - lp, -20.0, 20.0);
                        break :kl_blk rl_cfg.kl_beta * (@exp(delta) - delta - 1.0);
                    } else 0.0;
                    const base: f32 = switch (loss_type) {
                        .cross_entropy => -lp,
                        .importance_sampling => -r * adv + kl,
                        .ppo, .dr_grpo => -@min(r * adv, r_clip * adv) + kl,
                        .cispo => -r_clip * lp * adv + kl,
                        .dro => blk_dro: {
                            const diff = lp - rlp;
                            break :blk_dro -adv * lp + 0.5 * rl_cfg.kl_beta * diff * diff;
                        },
                    };
                    break :blk w * base;
                };
                els[t] = tok_l;
                datum_loss_sum += @as(f64, tok_l);
            }

            loss_sum += datum_loss_sum;
            total_tokens += n;
            last_grad_norm = fb_res.grad_norm;

            outputs[di] = .{
                .logprobs = .{ .data = lps_copy, .shape = .{lps_copy.len} },
                .elementwise_loss = .{ .data = els, .shape = .{els.len} },
            };
            built_outputs += 1;
        }

        const t1 = std.Io.Timestamp.now(self.io, .awake);
        const elapsed_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1_000_000.0;
        const mean_loss: f64 = if (total_tokens > 0) loss_sum / @as(f64, @floatFromInt(total_tokens)) else 0.0;

        const out: types.ForwardBackwardOutput = .{
            .loss_fn_outputs = outputs,
            .loss = mean_loss,
            .metrics = .{
                .@"loss:sum" = loss_sum,
                .@"loss:mean" = mean_loss,
                .@"num_tokens:sum" = @floatFromInt(total_tokens),
                .@"grad_norm:mean" = last_grad_norm,
                .@"step_time_ms:sum" = elapsed_ms,
            },
        };
        return try std.json.Stringify.valueAlloc(allocator, out, .{});
    }

    fn optimStep(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedOptimStepRequest,
        spec: types.SoftPromptSpec,
        step_index: u64,
    ) anyerror![]u8 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const sp_ptr = self.soft_prompts.getPtr(req.model_id) orelse return error.ModelNotFound;

        const opt_kind = req.optimizer_override orelse spec.optimizer;
        const opt_type = mapOptimizer(opt_kind);
        const lr: f32 = if (opt_type == .muon) req.muon.learning_rate else req.adam.learning_rate;

        if (opt_type == .muon) {
            sp_ptr.cfg.muon_momentum = req.muon.momentum;
            sp_ptr.cfg.muon_ns_steps = req.muon.ns_steps;
            sp_ptr.cfg.weight_decay = req.muon.weight_decay;
            sp_ptr.cfg.grad_clip_norm = req.muon.grad_clip_norm;
        } else {
            sp_ptr.cfg.adam_beta1 = req.adam.beta1;
            sp_ptr.cfg.adam_beta2 = req.adam.beta2;
            sp_ptr.cfg.adam_eps = req.adam.eps;
            sp_ptr.cfg.weight_decay = req.adam.weight_decay;
            sp_ptr.cfg.grad_clip_norm = req.adam.grad_clip_norm;
        }

        const res = try self.engine.optimStep(sp_ptr, lr, opt_type);

        const resp: types.OptimStepResponse = .{
            .metrics = .{
                .learning_rate = lr,
                .grad_norm = res.grad_norm,
                .param_norm = res.param_norm,
                .step = @floatFromInt(step_index),
            },
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn sample(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedSampleRequest,
        resolved_model_id: ?[]const u8,
        spec: ?types.SoftPromptSpec,
    ) anyerror![]u8 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));

        const sp_ptr: ?*const model.SoftPromptState = if (resolved_model_id) |mid|
            self.soft_prompts.getPtr(mid) orelse blk: {
                if (server.scheduler.extractModelIdFromTinkerPath(mid)) |base_mid| {
                    break :blk self.soft_prompts.getPtr(base_mid);
                }
                break :blk null;
            }
        else
            null;

        const prompt_len = @max(req.prompt_tokens.len, 1);
        const prompt_toks = try allocator.alloc(u32, prompt_len);
        defer allocator.free(prompt_toks);
        if (req.prompt_tokens.len > 0) {
            for (req.prompt_tokens, 0..) |t, i| prompt_toks[i] = self.clampToken(t);
        } else {
            prompt_toks[0] = 1;
        }

        const loopcd_cfg: model.LoopCDConfig = .{
            .enabled = req.loopcd.enabled,
            .mode = if (req.loopcd.mode == .logits) .logits else .hidden,
            .alpha = req.loopcd.alpha,
            .contrast_pass = req.loopcd.contrast_pass,
            .adaptive_margin = req.loopcd.adaptive_margin,
            .omega_max = req.loopcd.omega_max,
            .apc_beta = req.loopcd.beta,
        };

        const req_passes: ?u32 = if (req.num_passes > 0)
            req.num_passes
        else if (spec) |s|
            (if (s.is_varloop) s.num_passes else null)
        else
            self.opts.loop_num_passes;

        const share_cache: ?bool = req.loop_share_cache orelse
            (if (spec) |s| (if (s.is_varloop) s.loop_share_cache else false) else null);

        // Temporarily enable varloop on synthetic engine if requested by model spec
        const prev_varloop = self.engine.cfg.loop_config.is_varloop;
        if (self.opts.synthetic_test and (spec != null and spec.?.is_varloop)) {
            self.engine.cfg.loop_config.is_varloop = true;
        }
        defer self.engine.cfg.loop_config.is_varloop = prev_varloop;

        const n_samples = @max(req.num_samples, 1);
        var seqs = try allocator.alloc(types.SampledSequence, n_samples);
        var built: usize = 0;
        defer {
            for (seqs[0..built]) |s| {
                allocator.free(s.sequence_id);
                allocator.free(s.tokens);
                allocator.free(s.logprobs);
            }
            allocator.free(seqs);
        }

        var used_loopcd = false;
        var active_passes: u32 = self.engine.cfg.loop_config.num_passes;
        const base_seed: u64 = req.seed orelse blk: {
            self.next_sample_seed = self.next_sample_seed *% 6364136223846793005 +% 1442695040888963407;
            break :blk self.next_sample_seed;
        };
        const stop_tok: ?u32 = if (req.stop_tokens.len > 0) self.clampToken(req.stop_tokens[0]) else null;
        const extra_stops: []const u32 = if (req.stop_tokens.len > 1) req.stop_tokens[1..] else &.{};

        var gm_opt: ?model.GrammarMatcher = null;
        defer if (gm_opt) |*gm| gm.deinit();
        if (req.grammar_kind != .none) {
            const gm_spec: model.GrammarSpec = switch (req.grammar_kind) {
                .json_object => .json_object,
                .json_schema => .{ .json_schema = req.grammar_spec orelse "{}" },
                .regex => .{ .regex = req.grammar_spec orelse ".*" },
                .none => unreachable,
            };
            const vview = self.tokenizer.vocabView(req.stop_tokens, req.grammar_trigger_token);
            gm_opt = try model.GrammarMatcher.init(self.allocator, gm_spec, vview);
        }

        const group_res = try self.engine.sampleGroup(
            prompt_toks,
            .{
                .max_tokens = req.max_tokens,
                .temperature = req.temperature,
                .top_p = req.top_p,
                .top_k = if (req.top_k > 0) @intCast(req.top_k) else 0,
                .seed = base_seed,
                .stop_token_id = stop_tok,
                .extra_stop_tokens = extra_stops,
                .num_passes = req_passes,
                .loop_share_cache = share_cache,
                .loopcd = loopcd_cfg,
                .grammar = if (gm_opt) |*gm| gm else null,
                .on_token = req.on_token,
                .on_token_ctx = req.on_token_ctx,
                .prefill_cache_hit_out = req.prefill_cache_hit_out,
                .enable_prefix_cache = req.enable_prefix_cache,
            },
            n_samples,
            sp_ptr,
        );
        defer {
            for (group_res) |*r| r.deinit();
            self.engine.allocator.free(group_res);
        }

        for (group_res, 0..) |res, i| {
            used_loopcd = used_loopcd or res.loopcd_applied;
            active_passes = res.active_passes;

            const stopped_eos = res.tokens.len < req.max_tokens;
            seqs[i] = .{
                .stop_reason = if (stopped_eos) "stop" else "length",
                .sequence_id = try std.fmt.allocPrint(allocator, "seq-{d}", .{i}),
                .tokens = try allocator.dupe(u32, res.tokens),
                .logprobs = try allocator.dupe(f32, res.logprobs),
            };
            built += 1;
        }

        var prompt_lps_out: ?[]?f32 = null;
        defer if (prompt_lps_out) |plp| allocator.free(plp);
        if (req.prompt_logprobs) {
            const plp = try allocator.alloc(?f32, prompt_len);
            plp[0] = null;
            if (prompt_len > 1) {
                const n_pred = prompt_len - 1;
                const tgts = try allocator.alloc(i32, n_pred);
                defer allocator.free(tgts);
                const wts = try allocator.alloc(f32, n_pred);
                defer allocator.free(wts);
                for (0..n_pred) |t| {
                    tgts[t] = @intCast(prompt_toks[t + 1]);
                    wts[t] = 1.0;
                }
                const mut_sp = if (resolved_model_id) |mid|
                    self.soft_prompts.getPtr(mid) orelse blk: {
                        if (server.scheduler.extractModelIdFromTinkerPath(mid)) |base_mid| {
                            break :blk self.soft_prompts.getPtr(base_mid);
                        }
                        break :blk null;
                    }
                else
                    null;
                var saved_g: ?[]f32 = null;
                defer if (saved_g) |sg| {
                    if (mut_sp) |sp| {
                        if (sp.byteLen() > 0) {
                            self.engine.hip_ctx.memcpyAsync(sp.grad_f32, @ptrCast(sg.ptr), sp.byteLen(), .HostToDevice, self.engine.compute_stream) catch {};
                            self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream) catch {};
                        }
                    }
                    allocator.free(sg);
                };
                if (mut_sp) |sp| {
                    if (sp.numElements() > 0) {
                        const buf = try allocator.alloc(f32, sp.numElements());
                        try self.engine.hip_ctx.memcpyAsync(@ptrCast(buf.ptr), sp.grad_f32, sp.byteLen(), .DeviceToHost, self.engine.compute_stream);
                        try self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream);
                        saved_g = buf;
                    }
                }
                var fb_res = try self.engine.forwardBackwardEx(
                    prompt_toks[0..n_pred],
                    tgts,
                    wts,
                    .cross_entropy,
                    null,
                    mut_sp,
                    req_passes,
                    true,
                );
                defer fb_res.deinit();
                for (0..n_pred) |t| {
                    plp[t + 1] = if (t < fb_res.logprobs.len) fb_res.logprobs[t] else 0.0;
                }
            }
            prompt_lps_out = plp;
        }

        const cache_hit_toks: u32 = if (group_res.len > 0) group_res[0].prompt_cache_hit_tokens else 0;
        const resp: types.SampleResponse = .{
            .sequences = seqs,
            .prompt_logprobs = prompt_lps_out,
            .prompt_cache_hit_tokens = cache_hit_toks,
            .loopcd_used = used_loopcd,
            .num_passes = active_passes,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn saveWeights(
        ctx: *anyopaque,
        allocator: Allocator,
        model_id: []const u8,
        tinker_path: []const u8,
        _: bool,
    ) anyerror!u64 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const sp_ptr = self.soft_prompts.getPtr(model_id) orelse return error.ModelNotFound;

        // Sync GPU FP32 soft prompt to host and store in ElmMemoryPool (Tier-1 RAM + optional Tier-2 SSD)
        try sp_ptr.downloadToHost(null, self.engine.compute_stream);
        const mean_key = try self.computePromptMeanKey(allocator, sp_ptr.host_params_f32, sp_ptr.num_tokens);
        defer allocator.free(mean_key);

        self.mem_mutex.lockUncancelable(self.io);
        defer self.mem_mutex.unlock(self.io);

        const mem_id = try std.fmt.allocPrint(self.allocator, "mem-{s}-{d}", .{ model_id, self.next_mem_seq });
        self.next_mem_seq += 1;
        errdefer self.allocator.free(mem_id);

        try self.engine.memory_pool.put(
            mem_id,
            sp_ptr.num_tokens,
            sp_ptr.host_params_f32,
            mean_key,
            null,
            0,
            if (sp_ptr.cfg.mode == .elm) "elm" else "cspd",
            self.opts.memory_dir != null,
        );

        // Also update model_id entry with latest trained weights
        try self.engine.memory_pool.put(
            model_id,
            sp_ptr.num_tokens,
            sp_ptr.host_params_f32,
            mean_key,
            null,
            0,
            if (sp_ptr.cfg.mode == .elm) "elm" else "cspd",
            self.opts.memory_dir != null,
        );

        const path_key = try self.allocator.dupe(u8, tinker_path);
        errdefer self.allocator.free(path_key);
        if (self.ckpt_to_mem.fetchRemove(tinker_path)) |old| {
            self.allocator.free(old.key);
            self.allocator.free(old.value);
        }
        try self.ckpt_to_mem.put(self.allocator, path_key, mem_id);

        // Store an immutable frozen GPU SoftPromptState snapshot keyed by `tinker_path`
        // (~92 KiB VRAM for K=20) so sampling clients created from `save_weights_for_sampler`
        // (e.g. DPO reference_client, KL ref policy, checkpoint evals) never mutate as training proceeds!
        var snap_sp = try self.engine.createSoftPrompt(tinker_path, sp_ptr.cfg, null, 0);
        errdefer snap_sp.deinit();
        try snap_sp.uploadFromHost(sp_ptr.host_params_f32, self.engine.compute_stream);
        try self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream);
        if (self.soft_prompts.fetchRemove(tinker_path)) |old_sp| {
            self.allocator.free(old_sp.key);
            var old_val = old_sp.value;
            old_val.deinit();
        }
        const snap_key = try self.allocator.dupe(u8, tinker_path);
        errdefer self.allocator.free(snap_key);
        try self.soft_prompts.put(self.allocator, snap_key, snap_sp);

        return @as(u64, sp_ptr.byteLen());
    }

    fn loadWeights(
        ctx: *anyopaque,
        _: Allocator,
        model_id: []const u8,
        tinker_path: []const u8,
        _: bool,
    ) anyerror!void {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const sp_ptr = self.soft_prompts.getPtr(model_id) orelse return error.ModelNotFound;

        self.mem_mutex.lockUncancelable(self.io);
        defer self.mem_mutex.unlock(self.io);

        const mem_id = self.ckpt_to_mem.get(tinker_path) orelse
            server.scheduler.extractModelIdFromTinkerPath(tinker_path) orelse
            model_id;
        const entry = self.engine.memory_pool.get(mem_id) orelse return error.ModelNotFound;
        if (entry.prompt_data.len == sp_ptr.host_params_f32.len) {
            try sp_ptr.uploadFromHost(entry.prompt_data, self.engine.compute_stream);
            try self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream);
        }
    }

    fn memoryRetrieve(
        ctx: *anyopaque,
        allocator: Allocator,
        query_tokens: []const u32,
        top_k: u32,
        mode: ?[]const u8,
    ) anyerror![]u8 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));
        const d: usize = self.engine.cfg.hidden_size;

        const q_key = try allocator.alloc(f32, d);
        defer allocator.free(q_key);

        if (query_tokens.len > 0) {
            const clamped = try allocator.alloc(u32, query_tokens.len);
            defer allocator.free(clamped);
            for (query_tokens, 0..) |t, i| clamped[i] = self.clampToken(t);
            const scratch = try allocator.alloc(f32, d);
            defer allocator.free(scratch);
            self.engine.embed.computeMeanEmbeddingKey(clamped, q_key, true, scratch);
        } else {
            @memset(q_key, 1.0 / @sqrt(@as(f32, @floatFromInt(d))));
        }

        self.mem_mutex.lockUncancelable(self.io);
        defer self.mem_mutex.unlock(self.io);

        var used_igpu = false;
        const hits = try self.engine.memory_pool.retrieve(allocator, q_key, top_k, &used_igpu);
        defer allocator.free(hits);

        var entries = try allocator.alloc(types.MemoryEntryInfo, hits.len);
        var built: usize = 0;
        defer {
            for (entries[0..built]) |e| allocator.free(e.tinker_path);
            allocator.free(entries);
        }

        for (hits, 0..) |h, i| {
            const entry = self.engine.memory_pool.get(h.id);
            const entry_mode = if (entry) |e| (e.metadata orelse (mode orelse "elm")) else (mode orelse "elm");
            entries[i] = .{
                .memory_id = h.id,
                .score = h.score,
                .num_tokens = h.num_tokens,
                .mode = entry_mode,
                .tinker_path = try std.fmt.allocPrint(allocator, "tinker://{s}/weights/soft_prompt", .{h.id}),
            };
            built += 1;
        }

        const resp: types.MemoryRetrieveResponse = .{
            .memories = entries,
            .backend = if (used_igpu) "intel_uhd_630_vulkan" else "cpu_avx2",
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn memoryCompose(
        ctx: *anyopaque,
        allocator: Allocator,
        memory_ids: []const []const u8,
        target_model_id: ?[]const u8,
        _: []const u8,
    ) anyerror![]u8 {
        const self: *GpuEngineAdapter = @ptrCast(@alignCast(ctx));

        self.mem_mutex.lockUncancelable(self.io);
        defer self.mem_mutex.unlock(self.io);

        var composed = try self.engine.memory_pool.compose(allocator, memory_ids);
        defer composed.deinit();

        const cid = try std.fmt.allocPrint(allocator, "mem-composed-{d}", .{self.next_mem_seq});
        defer allocator.free(cid);
        self.next_mem_seq += 1;

        const mean_key = try self.computePromptMeanKey(allocator, composed.data, composed.total_tokens);
        defer allocator.free(mean_key);

        try self.engine.memory_pool.put(
            cid,
            composed.total_tokens,
            composed.data,
            mean_key,
            null,
            0,
            "cspd",
            self.opts.memory_dir != null,
        );

        const tpath = try std.fmt.allocPrint(allocator, "tinker://{s}/weights/composed", .{cid});
        defer allocator.free(tpath);

        // If target_model_id is specified, hot-swap its GPU SoftPromptState to the composed prompt!
        if (target_model_id) |tmid| {
            if (self.soft_prompts.getPtr(tmid)) |old_sp| {
                var new_cfg = old_sp.cfg;
                new_cfg.num_tokens = composed.total_tokens;
                var new_sp = try model.SoftPromptState.init(
                    self.allocator,
                    &self.engine.hip_ctx,
                    tmid,
                    new_cfg,
                    self.engine.cfg.hidden_size,
                );
                try new_sp.uploadFromHost(composed.data, self.engine.compute_stream);
                try self.engine.hip_ctx.streamSynchronize(self.engine.compute_stream);
                old_sp.deinit();
                old_sp.* = new_sp;
            }
        }

        const resp: types.MemoryComposeResponse = .{
            .composed_memory_id = cid,
            .tinker_path = tpath,
            .model_id = target_model_id,
            .total_tokens = composed.total_tokens,
            .source_memory_ids = memory_ids,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    const opts = parseCli(init.minimal.args) catch |err| {
        std.debug.print("CLI error: {s}\n", .{@errorName(err)});
        printUsage();
        return err;
    };
    if (opts.show_help) {
        printUsage();
        return;
    }

    if (opts.spill_dir) |sd| {
        std.Io.Dir.cwd().createDirPath(io, sd) catch {};
    }

    // Boot real RX 7900 XTX GPU Engine (synthetic micro-model or full checkpoint directory)
    var engine: *model.Inkling2Engine = undefined;
    if (opts.synthetic_test or opts.model_dir == null) {
        var cfg = model.ModelConfig.syntheticMicro();
        cfg.loop_config.is_varloop = true; // allow testing both Inkling-2-Mini (P=3) and Varloop (P=1..5)
        if (opts.loop_num_passes) |p| cfg.loop_config.num_passes = p;
        cfg.loop_config.loop_share_cache = opts.loop_share_cache;
        cfg.soft_prompt.pinned_prefix_swa = opts.pinned_prefix_swa;
        cfg.loopcd = .{
            .enabled = opts.loopcd_enabled,
            .mode = opts.loopcd_mode,
            .alpha = opts.loopcd_alpha,
            .contrast_pass = opts.loopcd_contrast_pass,
            .adaptive_margin = opts.loopcd_adaptive,
            .apc_beta = opts.loopcd_apc_beta,
        };
        std.log.info(
            "Booting Inkling2Engine (synthetic-test GPU mode: D={d}, L={d}, E={d}, V={d}, igpu={any})...",
            .{ cfg.hidden_size, cfg.num_hidden_layers, cfg.n_routed_experts, cfg.vocab_size, opts.enable_igpu },
        );
        engine = try model.Inkling2Engine.initSynthetic(gpa, cfg, opts.enable_igpu, opts.memory_dir);
    } else {
        const mdir = opts.model_dir.?;
        std.log.info("Booting Inkling2Engine from checkpoint directory '{s}' (igpu={any})...", .{ mdir, opts.enable_igpu });
        engine = try model.Inkling2Engine.initFromCheckpoint(gpa, mdir, opts.enable_igpu, opts.memory_dir);
        if (opts.loop_num_passes) |p| engine.cfg.loop_config.num_passes = p;
        if (opts.loop_share_cache) engine.cfg.loop_config.loop_share_cache = true;
    }
    defer engine.deinit();

    if (opts.spill_dir) |sd| {
        engine.configurePrefixSpillDir(sd) catch {};
    }

    // Load native Zig ByteLevel BPE tokenizer (`tokenizer.json` from --model-dir, or ASCII fallback in synthetic mode)
    var tok: server.tokenizer.Tokenizer = undefined;
    if (!opts.synthetic_test and opts.model_dir != null) {
        std.log.info("Loading tokenizer.json from '{s}'...", .{opts.model_dir.?});
        tok = server.tokenizer.Tokenizer.loadFromModelDir(gpa, io, opts.model_dir.?) catch |err| blk: {
            std.log.warn("Failed loading tokenizer.json ({s}); falling back to synthetic ASCII tokenizer", .{@errorName(err)});
            break :blk try server.tokenizer.Tokenizer.initSynthetic(gpa, engine.cfg.unpadded_vocab_size);
        };
    } else {
        tok = try server.tokenizer.Tokenizer.initSynthetic(gpa, engine.cfg.unpadded_vocab_size);
    }
    defer tok.deinit();

    var adapter = GpuEngineAdapter.init(gpa, io, engine, &tok, opts);
    defer adapter.deinit();

    const sched = try sched_mod.Scheduler.init(gpa, io, adapter.backend(), .{
        .default_pinned_prefix_swa = opts.pinned_prefix_swa,
        .default_loopcd = opts.loopcd_enabled,
        .synthetic_test = opts.synthetic_test,
        .enable_igpu = opts.enable_igpu,
        .tokenizer = &tok,
    });
    defer sched.deinit();

    var http_server = try http_mod.HttpServer.init(gpa, io, sched, .{
        .host = opts.host,
        .port = opts.port,
    });
    defer http_server.deinit();

    std.log.info(
        "inkling-tinker-server listening on http://{s}:{d} (iGPU={s}, pinned_prefix_swa={any}, loopcd={any})",
        .{
            opts.host,
            http_server.bound_port,
            if (engine.igpu.available) "Intel UHD 630 Vulkan" else "CPU AVX2",
            opts.pinned_prefix_swa,
            opts.loopcd_enabled,
        },
    );

    http_server.serve();
}
