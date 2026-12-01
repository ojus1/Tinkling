const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const model = @import("model");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const AttnKernels = kernels_attn.AttnKernels;
const MAX_TRIALS: usize = 15;

const CliOpts = struct {
    model_dir: ?[]const u8 = null,
    trials: usize = 3,
    prompt_len: usize = 64,
    gen_tokens: u32 = 32,
    train_steps: usize = 2,
    enable_igpu: bool = false,
};

fn parseCli(args_vec: std.process.Args) !CliOpts {
    var opts: CliOpts = .{};
    var it = std.process.Args.Iterator.init(args_vec);
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--model-dir")) {
            opts.model_dir = it.next() orelse return error.MissingFlagValue;
        } else if (std.mem.eql(u8, arg, "--trials")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.trials = std.math.clamp(try std.fmt.parseInt(usize, v, 10), 1, MAX_TRIALS);
        } else if (std.mem.eql(u8, arg, "--prompt-len")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.prompt_len = @max(try std.fmt.parseInt(usize, v, 10), 8);
        } else if (std.mem.eql(u8, arg, "--gen-tokens")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.gen_tokens = @max(try std.fmt.parseInt(u32, v, 10), 4);
        } else if (std.mem.eql(u8, arg, "--train-steps")) {
            const v = it.next() orelse return error.MissingFlagValue;
            opts.train_steps = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--enable-igpu")) {
            opts.enable_igpu = true;
        } else if (std.mem.eql(u8, arg, "--quick")) {
            opts.trials = 1;
        }
    }
    return opts;
}

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    const ns: i128 = @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
    return @as(f64, @floatFromInt(ns)) / 1.0e6;
}

fn bytesToGib(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0 * 1024.0);
}

fn bytesToMib(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
}

fn getPeakRssMib() f64 {
    var ru: std.c.rusage = undefined;
    if (std.c.getrusage(std.c.rusage.SELF, &ru) != 0) return 0.0;
    return @as(f64, @floatFromInt(ru.maxrss)) / 1024.0;
}

fn medianOf(samples_in: []const f64) f64 {
    var buf: [MAX_TRIALS]f64 = undefined;
    const n = @min(samples_in.len, MAX_TRIALS);
    @memcpy(buf[0..n], samples_in[0..n]);
    std.mem.sort(f64, buf[0..n], {}, std.sort.asc(f64));
    if (n % 2 == 1) return buf[n / 2];
    return 0.5 * (buf[n / 2 - 1] + buf[n / 2]);
}

fn timeEvents(hip: *const Hip, ev_start: rocm.hip.hipEvent_t, ev_stop: rocm.hip.hipEvent_t) !f64 {
    try hip.eventSynchronize(ev_stop);
    return @as(f64, try hip.eventElapsedTime(ev_start, ev_stop));
}

fn fillPatternBf16(hip: *const Hip, alloc: std.mem.Allocator, dst: *anyopaque, n_elems: usize, val: f32) !void {
    const chunk: usize = @min(n_elems, 2 * 1024 * 1024);
    const host = try alloc.alloc(u16, chunk);
    defer alloc.free(host);
    for (host, 0..) |*h, idx| {
        const s: f32 = if (idx % 7 == 0) -0.7 else if (idx % 3 == 0) 0.5 else 1.0;
        h.* = rocm.f32ToBf16(val * s);
    }
    var off: usize = 0;
    while (off < n_elems) {
        const cur = @min(chunk, n_elems - off);
        try hip.memcpyHtoD(rocm.hip.ptrAdd(dst, off * @sizeOf(u16)), std.mem.sliceAsBytes(host[0..cur]));
        off += cur;
    }
}

fn checkDeviceBf16NonTrivial(hip: *const Hip, d_ptr: *const anyopaque, n_elems: usize) !bool {
    var buf: [1024]u16 = undefined;
    const n = @min(n_elems, buf.len);
    try hip.memcpyDtoH(std.mem.sliceAsBytes(buf[0..n]), d_ptr);
    var sq: f64 = 0.0;
    for (buf[0..n]) |b| {
        const v = rocm.bf16ToF32(b);
        if (!std.math.isFinite(v)) return false;
        sq += @as(f64, v) * @as(f64, v);
    }
    return @sqrt(sq) > 1e-4;
}

const DecodeKernelMetrics = struct {
    glob_1k_us: f64,
    glob_8k_us: f64,
    glob_64k_us: f64,
    swa_64k_pin0_us: f64,
    swa_64k_pin256_us: f64,
    proj_48pass_attn_ms: f64,
    sanity_ok: bool,
};

fn benchDecodeAttention64k(alloc: std.mem.Allocator, trials: usize) !DecodeKernelMetrics {
    const H_Q: u32 = 24;
    const H_KV: u32 = 8;
    const D_H: u32 = 128;
    const D_REL: u32 = 16;
    const REL_EXTENT: u32 = 1024;
    const MAX_KV: u32 = 65_536;

    var hip = try Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var hiprtc = try HipRtc.init();
    defer hiprtc.deinit();

    var attn_k = try AttnKernels.init(&hip, &hiprtc, alloc);
    defer attn_k.deinit();

    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};
    const ev0 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev0) catch {};
    const ev1 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev1) catch {};

    const d_q = try hip.malloc(@as(usize, H_Q) * D_H * @sizeOf(u16));
    defer hip.free(d_q) catch {};
    const d_k = try hip.malloc(@as(usize, MAX_KV) * H_KV * D_H * @sizeOf(u16));
    defer hip.free(d_k) catch {};
    const d_v = try hip.malloc(@as(usize, MAX_KV) * H_KV * D_H * @sizeOf(u16));
    defer hip.free(d_v) catch {};
    const d_o = try hip.malloc(@as(usize, H_Q) * D_H * @sizeOf(u16));
    defer hip.free(d_o) catch {};
    const d_rel_states = try hip.malloc(@as(usize, H_Q) * D_REL * @sizeOf(u16));
    defer hip.free(d_rel_states) catch {};
    const d_rel_proj = try hip.malloc(@as(usize, D_REL) * REL_EXTENT * @sizeOf(u16));
    defer hip.free(d_rel_proj) catch {};
    const d_sink = try hip.malloc(@as(usize, H_Q) * @sizeOf(f32));
    defer hip.free(d_sink) catch {};

    try fillPatternBf16(&hip, alloc, d_q, @as(usize, H_Q) * D_H, 0.25);
    try fillPatternBf16(&hip, alloc, d_k, @as(usize, MAX_KV) * H_KV * D_H, 0.2);
    try fillPatternBf16(&hip, alloc, d_v, @as(usize, MAX_KV) * H_KV * D_H, 0.2);
    try fillPatternBf16(&hip, alloc, d_rel_states, @as(usize, H_Q) * D_REL, 0.1);
    try fillPatternBf16(&hip, alloc, d_rel_proj, @as(usize, D_REL) * REL_EXTENT, 0.05);
    {
        var hs: [H_Q]f32 = @splat(0.15);
        try hip.memcpyHtoD(d_sink, std.mem.sliceAsBytes(&hs));
    }

    const bufs = kernels_attn.FlashAttnDecodeBuffers{
        .q = d_q,
        .k_cache = d_k,
        .v_cache = d_v,
        .rel_states = d_rel_states,
        .rel_proj = d_rel_proj,
        .sink = d_sink,
        .o = d_o,
    };

    const runCfg = struct {
        fn call(
            hip_p: *const Hip,
            ak: *const AttnKernels,
            b: kernels_attn.FlashAttnDecodeBuffers,
            cfg: kernels_attn.FlashAttnDecodeConfig,
            st: rocm.hip.hipStream_t,
            e0: rocm.hip.hipEvent_t,
            e1: rocm.hip.hipEvent_t,
            n_tr: usize,
        ) !f64 {
            const inner_iters: usize = 8;
            // Warmup
            try ak.flashAttnDecode(b, cfg, st);
            try hip_p.streamSynchronize(st);

            var arr: [MAX_TRIALS]f64 = undefined;
            for (0..n_tr) |ti| {
                try hip_p.eventRecord(e0, st);
                for (0..inner_iters) |_| {
                    try ak.flashAttnDecode(b, cfg, st);
                }
                try hip_p.eventRecord(e1, st);
                const ms = try timeEvents(hip_p, e0, e1);
                arr[ti] = (ms * 1000.0) / @as(f64, @floatFromInt(inner_iters)); // us
            }
            return medianOf(arr[0..n_tr]);
        }
    }.call;

    const glob_1k = try runCfg(&hip, &attn_k, bufs, .{ .kv_len = 1024, .H_q = H_Q, .H_kv = H_KV, .D = D_H, .sliding_window = 0 }, stream, ev0, ev1, trials);
    const glob_8k = try runCfg(&hip, &attn_k, bufs, .{ .kv_len = 8192, .H_q = H_Q, .H_kv = H_KV, .D = D_H, .sliding_window = 0 }, stream, ev0, ev1, trials);
    const glob_64k = try runCfg(&hip, &attn_k, bufs, .{ .kv_len = 65536, .H_q = H_Q, .H_kv = H_KV, .D = D_H, .sliding_window = 0 }, stream, ev0, ev1, trials);
    const sanity_ok = try checkDeviceBf16NonTrivial(&hip, d_o, @as(usize, H_Q) * D_H);
    const swa_pin0 = try runCfg(&hip, &attn_k, bufs, .{ .kv_len = 65536, .H_q = H_Q, .H_kv = H_KV, .D = D_H, .sliding_window = 1024, .pinned_prefix_len = 0 }, stream, ev0, ev1, trials);
    const swa_pin256 = try runCfg(&hip, &attn_k, bufs, .{ .kv_len = 65536, .H_q = H_Q, .H_kv = H_KV, .D = D_H, .sliding_window = 1024, .pinned_prefix_len = 256 }, stream, ev0, ev1, trials);

    const proj_48pass_attn_ms = (8.0 * glob_64k + 40.0 * swa_pin0) / 1000.0;
    return .{
        .glob_1k_us = glob_1k,
        .glob_8k_us = glob_8k,
        .glob_64k_us = glob_64k,
        .swa_64k_pin0_us = swa_pin0,
        .swa_64k_pin256_us = swa_pin256,
        .proj_48pass_attn_ms = proj_48pass_attn_ms,
        .sanity_ok = sanity_ok,
    };
}

const EngineBenchResult = struct {
    ckpt_load_ms: f64,
    resident_vram_gib: f64,
    peak_vram_gib: f64,
    kv_stock_64k_gib: f64,
    kv_shared_64k_gib: f64,
    prefill_ms: f64,
    prefill_tok_per_s: f64,
    decode_base_ms_per_tok: f64,
    decode_base_tok_per_s: f64,
    decode_loopcd_ms_per_tok: f64,
    decode_loopcd_tok_per_s: f64,
    decode_sp_ms_per_tok: f64,
    decode_sp_tok_per_s: f64,
    fwdbwd_ms: f64,
    optim_ms: f64,
    loss_start: f64,
    loss_end: f64,
    deterministic_ok: bool,
    finite_ok: bool,
    train_ok: bool,
    greedy_tokens: [32]u32,
    greedy_len: usize,
    greedy_logprobs: [8]f32,
    greedy_lp_len: usize,
};

fn runEngineBench(alloc: std.mem.Allocator, opts: CliOpts) !EngineBenchResult {
    const t_load0 = nowMs();
    var eng: *model.Inkling2Engine = undefined;
    if (opts.model_dir) |mdir| {
        eng = try model.Inkling2Engine.initFromCheckpoint(alloc, mdir, opts.enable_igpu, null);
    } else {
        var cfg = model.ModelConfig.syntheticMicro();
        cfg.loop_config.is_varloop = true;
        eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, opts.enable_igpu, null);
    }
    defer eng.deinit();
    const ckpt_load_ms = nowMs() - t_load0;

    var peak_vram_gib: f64 = 0.0;
    const resident_vram_gib = blk: {
        const m = try eng.hip_ctx.memGetInfo();
        const used = bytesToGib(m.total - m.free);
        peak_vram_gib = @max(peak_vram_gib, used);
        break :blk used;
    };

    const kv_stock_64k_gib = bytesToGib(model.HybridKvCache.estimateVramBytes(eng.cfg, 65_536, eng.cfg.loop_config.num_passes, false));
    const kv_shared_64k_gib = bytesToGib(model.HybridKvCache.estimateVramBytes(eng.cfg, 65_536, eng.cfg.loop_config.num_passes, true));

    // Build deterministic prompt tokens within unpadded_vocab_size
    const vocab = eng.cfg.unpadded_vocab_size;
    const prompt = try alloc.alloc(u32, opts.prompt_len);
    defer alloc.free(prompt);
    const targets = try alloc.alloc(i32, opts.prompt_len);
    defer alloc.free(targets);
    for (0..opts.prompt_len) |i| {
        const tok: u32 = @intCast(((i * 131 + 17) % (vocab - 16)) + 8);
        const nxt: u32 = @intCast((((i + 1) * 131 + 17) % (vocab - 16)) + 8);
        prompt[i] = tok;
        targets[i] = @intCast(nxt);
    }

    // Create ELM soft prompt (K=20 on real model, K=8 on synthetic micro)
    const k_elm: u32 = if (opts.model_dir != null) 20 else 8;
    var sp_elm = try eng.createSoftPrompt("judge_elm", .{
        .mode = .elm,
        .num_tokens = k_elm,
        .optimizer = .adamw,
        .pinned_prefix_swa = true,
        .init_strategy = .input_embed,
        .learning_rate = 1e-2,
    }, prompt, 1337);
    defer sp_elm.deinit();

    // Warmup sample()
    {
        var w = try eng.sample(prompt[0..@min(prompt.len, 16)], .{
            .max_tokens = 2,
            .temperature = 0.0,
            .seed = 42,
        }, null, null);
        w.deinit();
    }

    var finite_ok = true;
    var deterministic_ok = true;
    var greedy_tokens: [32]u32 = @splat(0);
    var greedy_len: usize = 0;
    var greedy_logprobs: [8]f32 = @splat(0.0);
    var greedy_lp_len: usize = 0;

    // 1) Prefill + Base P=3 greedy decode (separated cleanly via max_tokens=1 vs max_tokens=1+gen)
    const gen_n = opts.gen_tokens;
    var prefill_arr: [MAX_TRIALS]f64 = undefined;
    var decode_base_arr: [MAX_TRIALS]f64 = undefined;
    var decode_loopcd_arr: [MAX_TRIALS]f64 = undefined;
    var decode_sp_arr: [MAX_TRIALS]f64 = undefined;

    for (0..opts.trials) |ti| {
        // Prefill-only (1 token emitted after prefill)
        const tp0 = nowMs();
        var s_pf = try eng.sample(prompt, .{
            .max_tokens = 1,
            .temperature = 0.0,
            .seed = 42,
            .stop_token_id = 0xFFFF_FFFE,
        }, null, null);
        const pf_ms = nowMs() - tp0;
        s_pf.deinit();
        prefill_arr[ti] = pf_ms;

        // Full base generation (prefill + gen_n decode steps)
        const tb0 = nowMs();
        var s_base = try eng.sample(prompt, .{
            .max_tokens = gen_n + 1,
            .temperature = 0.0,
            .seed = 42,
            .stop_token_id = 0xFFFF_FFFE,
        }, null, null);
        const tb_ms = nowMs() - tb0;
        defer s_base.deinit();

        const actual_decode_steps = if (s_base.tokens.len > 1) s_base.tokens.len - 1 else 1;
        const dec_ms = @max(0.01, tb_ms - pf_ms);
        decode_base_arr[ti] = dec_ms / @as(f64, @floatFromInt(actual_decode_steps));

        for (s_base.logprobs) |lp| {
            if (!std.math.isFinite(lp) or lp > 1e-4) finite_ok = false;
        }
        if (ti == 0) {
            greedy_len = @min(s_base.tokens.len, greedy_tokens.len);
            @memcpy(greedy_tokens[0..greedy_len], s_base.tokens[0..greedy_len]);
            greedy_lp_len = @min(s_base.logprobs.len, greedy_logprobs.len);
            @memcpy(greedy_logprobs[0..greedy_lp_len], s_base.logprobs[0..greedy_lp_len]);
        } else {
            // Exact token determinism on real checkpoint; logprob stability on random uniform synthetic micro
            if (opts.model_dir != null) {
                if (s_base.tokens.len < greedy_len) {
                    deterministic_ok = false;
                } else {
                    for (0..greedy_len) |idx| {
                        if (s_base.tokens[idx] != greedy_tokens[idx]) deterministic_ok = false;
                    }
                }
            } else {
                const cmp_lp = @min(@as(usize, 4), @min(greedy_lp_len, s_base.logprobs.len));
                if (cmp_lp == 0) deterministic_ok = false;
                for (0..cmp_lp) |idx| {
                    if (@abs(s_base.logprobs[idx] - greedy_logprobs[idx]) > 5e-2) deterministic_ok = false;
                }
            }
        }

        // LoopCD-Hidden decode
        const tl0 = nowMs();
        var s_lcd = try eng.sample(prompt, .{
            .max_tokens = gen_n + 1,
            .temperature = 0.0,
            .seed = 42,
            .stop_token_id = 0xFFFF_FFFE,
            .loopcd = .{ .enabled = true, .mode = .hidden, .alpha = 0.35, .contrast_pass = 1 },
        }, null, null);
        const tl_ms = nowMs() - tl0;
        defer s_lcd.deinit();

        const lcd_steps = if (s_lcd.tokens.len > 1) s_lcd.tokens.len - 1 else 1;
        decode_loopcd_arr[ti] = @max(0.01, tl_ms - pf_ms) / @as(f64, @floatFromInt(lcd_steps));
        for (s_lcd.logprobs) |lp| {
            if (!std.math.isFinite(lp) or lp > 1e-4) finite_ok = false;
        }

        // Prefix-Pinned SWA Soft-Prompt decode
        const ts0 = nowMs();
        var s_sp = try eng.sample(prompt, .{
            .max_tokens = gen_n + 1,
            .temperature = 0.0,
            .seed = 42,
            .stop_token_id = 0xFFFF_FFFE,
        }, &sp_elm, null);
        const ts_ms = nowMs() - ts0;
        defer s_sp.deinit();

        const sp_steps = if (s_sp.tokens.len > 1) s_sp.tokens.len - 1 else 1;
        decode_sp_arr[ti] = @max(0.01, ts_ms - pf_ms) / @as(f64, @floatFromInt(sp_steps));

        const m = try eng.hip_ctx.memGetInfo();
        peak_vram_gib = @max(peak_vram_gib, bytesToGib(m.total - m.free));
    }

    // Extra determinism verification if trials == 1 (exact tokens on real ckpt; logprob stability on synthetic)
    if (opts.trials == 1) {
        var s_chk = try eng.sample(prompt, .{
            .max_tokens = gen_n + 1,
            .temperature = 0.0,
            .seed = 42,
            .stop_token_id = 0xFFFF_FFFE,
        }, null, null);
        defer s_chk.deinit();
        if (opts.model_dir != null) {
            const cmp_n = @min(greedy_len, s_chk.tokens.len);
            if (cmp_n == 0) deterministic_ok = false;
            for (0..cmp_n) |idx| {
                if (s_chk.tokens[idx] != greedy_tokens[idx]) {
                    deterministic_ok = false;
                    break;
                }
            }
        } else {
            const cmp_lp = @min(@as(usize, 4), @min(greedy_lp_len, s_chk.logprobs.len));
            if (cmp_lp == 0) deterministic_ok = false;
            for (0..cmp_lp) |idx| {
                if (@abs(s_chk.logprobs[idx] - greedy_logprobs[idx]) > 5e-2) {
                    deterministic_ok = false;
                    break;
                }
            }
        }
    }

    // 2) Optional forwardBackward + optimStep check on engine (verifies training path too!)
    var fwdbwd_ms: f64 = 0.0;
    var optim_ms: f64 = 0.0;
    var loss_start: f64 = 0.0;
    var loss_end: f64 = 0.0;
    var train_ok = true;

    if (opts.train_steps > 0) {
        var fb_sum: f64 = 0.0;
        var opt_sum: f64 = 0.0;
        for (0..opts.train_steps) |step| {
            const tf0 = nowMs();
            var fb = try eng.forwardBackward(prompt, targets, null, .cross_entropy, null, &sp_elm, null);
            fb_sum += nowMs() - tf0;
            defer fb.deinit();

            if (!std.math.isFinite(fb.loss) or fb.grad_norm <= 0.0) train_ok = false;
            if (step == 0) loss_start = fb.loss;
            loss_end = fb.loss;

            const to0 = nowMs();
            _ = try eng.optimStep(&sp_elm, null, null);
            opt_sum += nowMs() - to0;

            const m = try eng.hip_ctx.memGetInfo();
            peak_vram_gib = @max(peak_vram_gib, bytesToGib(m.total - m.free));
        }
        fwdbwd_ms = fb_sum / @as(f64, @floatFromInt(opts.train_steps));
        optim_ms = opt_sum / @as(f64, @floatFromInt(opts.train_steps));
    }

    const prefill_ms = medianOf(prefill_arr[0..opts.trials]);
    const decode_base_ms = medianOf(decode_base_arr[0..opts.trials]);
    const decode_loopcd_ms = medianOf(decode_loopcd_arr[0..opts.trials]);
    const decode_sp_ms = medianOf(decode_sp_arr[0..opts.trials]);

    return .{
        .ckpt_load_ms = ckpt_load_ms,
        .resident_vram_gib = resident_vram_gib,
        .peak_vram_gib = peak_vram_gib,
        .kv_stock_64k_gib = kv_stock_64k_gib,
        .kv_shared_64k_gib = kv_shared_64k_gib,
        .prefill_ms = prefill_ms,
        .prefill_tok_per_s = @as(f64, @floatFromInt(opts.prompt_len)) / (prefill_ms / 1000.0),
        .decode_base_ms_per_tok = decode_base_ms,
        .decode_base_tok_per_s = 1000.0 / decode_base_ms,
        .decode_loopcd_ms_per_tok = decode_loopcd_ms,
        .decode_loopcd_tok_per_s = 1000.0 / decode_loopcd_ms,
        .decode_sp_ms_per_tok = decode_sp_ms,
        .decode_sp_tok_per_s = 1000.0 / decode_sp_ms,
        .fwdbwd_ms = fwdbwd_ms,
        .optim_ms = optim_ms,
        .loss_start = loss_start,
        .loss_end = loss_end,
        .deterministic_ok = deterministic_ok,
        .finite_ok = finite_ok,
        .train_ok = train_ok,
        .greedy_tokens = greedy_tokens,
        .greedy_len = greedy_len,
        .greedy_logprobs = greedy_logprobs,
        .greedy_lp_len = greedy_lp_len,
    };
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.c_allocator;
    const opts = try parseCli(init.minimal.args);

    // 1. Production-shape 64K Decode Attention kernel benchmark (always runs first, frees VRAM cleanly)
    const dk = try benchDecodeAttention64k(alloc, opts.trials);

    // 2. Full Inkling2Engine sample() + prefill + KV + optional real checkpoint benchmark
    const eb = try runEngineBench(alloc, opts);
    const peak_rss_mib = getPeakRssMib();

    const vram_pass = eb.peak_vram_gib < 22.5;
    const overall_pass = dk.sanity_ok and eb.finite_ok and eb.deterministic_ok and eb.train_ok and vram_pass;

    // Format greedy_tokens & greedy_logprobs arrays cleanly
    var tok_buf: [512]u8 = undefined;
    var tok_pos: usize = 0;
    for (0..eb.greedy_len) |i| {
        const slice = if (i == 0)
            try std.fmt.bufPrint(tok_buf[tok_pos..], "{d}", .{eb.greedy_tokens[i]})
        else
            try std.fmt.bufPrint(tok_buf[tok_pos..], ",{d}", .{eb.greedy_tokens[i]});
        tok_pos += slice.len;
    }

    var lp_buf: [256]u8 = undefined;
    var lp_pos: usize = 0;
    for (0..eb.greedy_lp_len) |i| {
        const slice = if (i == 0)
            try std.fmt.bufPrint(lp_buf[lp_pos..], "{d:.5}", .{eb.greedy_logprobs[i]})
        else
            try std.fmt.bufPrint(lp_buf[lp_pos..], ",{d:.5}", .{eb.greedy_logprobs[i]});
        lp_pos += slice.len;
    }

    std.debug.print(
        "JUDGE_DECODE_JSON:{{" ++
            "\"pass\":{s},\"mode\":\"{s}\",\"trials\":{d},\"prompt_len\":{d},\"gen_tokens\":{d}," ++
            "\"dk_glob_1k_us\":{d:.2},\"dk_glob_8k_us\":{d:.2},\"dk_glob_64k_us\":{d:.2}," ++
            "\"dk_swa_64k_pin0_us\":{d:.2},\"dk_swa_64k_pin256_us\":{d:.2},\"dk_proj_48pass_ms\":{d:.3},\"dk_sanity\":{s}," ++
            "\"ckpt_load_ms\":{d:.2},\"resident_vram_gib\":{d:.4},\"peak_vram_gib\":{d:.4},\"peak_rss_mib\":{d:.2}," ++
            "\"kv_stock_64k_gib\":{d:.4},\"kv_shared_64k_gib\":{d:.4},",
        .{
            if (overall_pass) "true" else "false",
            if (opts.model_dir != null) "real_checkpoint" else "synthetic_micro",
            opts.trials,
            opts.prompt_len,
            opts.gen_tokens,
            dk.glob_1k_us,
            dk.glob_8k_us,
            dk.glob_64k_us,
            dk.swa_64k_pin0_us,
            dk.swa_64k_pin256_us,
            dk.proj_48pass_attn_ms,
            if (dk.sanity_ok) "true" else "false",
            eb.ckpt_load_ms,
            eb.resident_vram_gib,
            eb.peak_vram_gib,
            peak_rss_mib,
            eb.kv_stock_64k_gib,
            eb.kv_shared_64k_gib,
        },
    );
    std.debug.print(
        "\"prefill_ms\":{d:.3},\"prefill_tok_per_s\":{d:.2}," ++
            "\"decode_base_ms_per_tok\":{d:.3},\"decode_base_tok_per_s\":{d:.2}," ++
            "\"decode_loopcd_ms_per_tok\":{d:.3},\"decode_loopcd_tok_per_s\":{d:.2}," ++
            "\"decode_sp_ms_per_tok\":{d:.3},\"decode_sp_tok_per_s\":{d:.2}," ++
            "\"fwdbwd_ms\":{d:.3},\"optim_ms\":{d:.3},\"loss_start\":{d:.5},\"loss_end\":{d:.5}," ++
            "\"deterministic_ok\":{s},\"finite_ok\":{s},\"train_ok\":{s},\"vram_pass\":{s}," ++
            "\"greedy_tokens\":[{s}],\"greedy_logprobs\":[{s}]" ++
            "}}\n",
        .{
            eb.prefill_ms,
            eb.prefill_tok_per_s,
            eb.decode_base_ms_per_tok,
            eb.decode_base_tok_per_s,
            eb.decode_loopcd_ms_per_tok,
            eb.decode_loopcd_tok_per_s,
            eb.decode_sp_ms_per_tok,
            eb.decode_sp_tok_per_s,
            eb.fwdbwd_ms,
            eb.optim_ms,
            eb.loss_start,
            eb.loss_end,
            if (eb.deterministic_ok) "true" else "false",
            if (eb.finite_ok) "true" else "false",
            if (eb.train_ok) "true" else "false",
            if (vram_pass) "true" else "false",
            tok_buf[0..tok_pos],
            lp_buf[0..lp_pos],
        },
    );

    if (!overall_pass) return error.DecodeJudgeGuardFailed;
}
