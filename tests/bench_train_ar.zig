const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const kernels_moe = @import("kernels_moe");
const model = @import("model");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const HipBlasLt = rocm.HipBlasLt;
const VramArena = rocm.VramArena;
const TierCache = rocm.TierCache;
const AttnKernels = kernels_attn.AttnKernels;
const MoeLossKernels = kernels_moe.MoeLossKernels;

// Full Inkling-2-Mini architectural dimensions (docs/config.json)
const DEFAULT_SEQ_LEN: usize = 65_536;
const D: usize = 2_304;
const H_Q: usize = 24;
const H_KV: usize = 8;
const HEAD_DIM: usize = 128;
const D_REL: usize = 16;
const REL_EXTENT: usize = 1_024;
const SWA_WINDOW: usize = 1_024;
const I_MOE: usize = 1_152;
const E_TOTAL: usize = 128;
const E_CHUNK: usize = 16;
const K_TOP: usize = 8;
const V_VOCAB: usize = 201_024;
const CE_CHUNK_T: usize = 1_024;
const MSG_RANK: usize = 64;
const LOGICAL_PASSES: usize = 48;

const TARGET_RESIDENT_WEIGHT_BYTES: usize = 17_963_696_128; // 16.730 GiB
const WORKSPACE_ARENA_BYTES: usize = 2_560 * 1024 * 1024; // 2.50 GiB
const HIPBLASLT_WS_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_PEAK_VRAM_GIB: f64 = 22.5;
const MAX_TRIALS: usize = 15;

const CliOpts = struct {
    trials: usize = 3,
    seq_len: usize = DEFAULT_SEQ_LEN,
    skip_global_repeats: bool = false,
};

fn parseCli(args_vec: std.process.Args) !CliOpts {
    var opts: CliOpts = .{};
    var it = std.process.Args.Iterator.init(args_vec);
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--trials")) {
            const v = it.next() orelse return error.MissingFlagValue;
            const n = try std.fmt.parseInt(usize, v, 10);
            opts.trials = std.math.clamp(n, 1, MAX_TRIALS);
        } else if (std.mem.eql(u8, arg, "--seq-len")) {
            const v = it.next() orelse return error.MissingFlagValue;
            const n = try std.fmt.parseInt(usize, v, 10);
            // Must be a multiple of 1024 (CE_CHUNK_T & E_TOTAL/K_TOP=16) in [1024, 65536]
            const aligned = (std.math.clamp(n, 1024, 65_536) / 1024) * 1024;
            opts.seq_len = aligned;
        } else if (std.mem.eql(u8, arg, "--quick")) {
            opts.trials = 1;
            opts.skip_global_repeats = true;
        }
    }
    return opts;
}

const MetricStats = struct {
    median: f64,
    min: f64,
    max: f64,
    mean: f64,
    cv_pct: f64,
};

fn summarize(samples_in: []const f64) MetricStats {
    var buf: [MAX_TRIALS]f64 = undefined;
    const n = @min(samples_in.len, MAX_TRIALS);
    @memcpy(buf[0..n], samples_in[0..n]);
    std.mem.sort(f64, buf[0..n], {}, std.sort.asc(f64));

    const med = if (n % 2 == 1)
        buf[n / 2]
    else
        0.5 * (buf[n / 2 - 1] + buf[n / 2]);

    var sum: f64 = 0.0;
    for (buf[0..n]) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(n));

    var var_sum: f64 = 0.0;
    for (buf[0..n]) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const sd = if (n > 1) @sqrt(var_sum / @as(f64, @floatFromInt(n - 1))) else 0.0;
    const cv = if (mean > 1e-12) (sd / mean) * 100.0 else 0.0;

    return .{
        .median = med,
        .min = buf[0],
        .max = buf[n - 1],
        .mean = mean,
        .cv_pct = cv,
    };
}

fn bytesToGib(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0 * 1024.0);
}

fn bytesToMib(b: usize) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
}

fn timeEvents(hip: *const Hip, ev_start: rocm.hip.hipEvent_t, ev_stop: rocm.hip.hipEvent_t) !f64 {
    try hip.eventSynchronize(ev_stop);
    return @as(f64, try hip.eventElapsedTime(ev_start, ev_stop));
}

fn getPeakRssMib() f64 {
    var ru: std.c.rusage = undefined;
    if (std.c.getrusage(std.c.rusage.SELF, &ru) != 0) return 0.0;
    // Linux ru_maxrss is in KiB
    return @as(f64, @floatFromInt(ru.maxrss)) / 1024.0;
}

fn fillDevicePatternBf16(hip: *const Hip, alloc: std.mem.Allocator, dst: *anyopaque, n_elems: usize, val: f32) !void {
    const chunk_elems: usize = @min(n_elems, 4 * 1024 * 1024);
    const host = try alloc.alloc(u16, chunk_elems);
    defer alloc.free(host);
    const bf = rocm.f32ToBf16(val);
    for (host, 0..) |*h, idx| {
        if (idx % 17 == 0) {
            h.* = rocm.f32ToBf16(-val * 0.75);
        } else if (idx % 5 == 0) {
            h.* = rocm.f32ToBf16(val * 0.5);
        } else {
            h.* = bf;
        }
    }
    var off: usize = 0;
    while (off < n_elems) {
        const cur = @min(chunk_elems, n_elems - off);
        try hip.memcpyHtoD(rocm.hip.ptrAdd(dst, off * @sizeOf(u16)), std.mem.sliceAsBytes(host[0..cur]));
        off += cur;
    }
}

fn fillDevicePatternF32(hip: *const Hip, alloc: std.mem.Allocator, dst: *anyopaque, n_elems: usize, val: f32) !void {
    const chunk_elems: usize = @min(n_elems, 4 * 1024 * 1024);
    const host = try alloc.alloc(f32, chunk_elems);
    defer alloc.free(host);
    for (host, 0..) |*h, idx| {
        const s: f32 = if ((idx & 1) == 0) 1.0 else -0.8;
        h.* = val * s;
    }
    var off: usize = 0;
    while (off < n_elems) {
        const cur = @min(chunk_elems, n_elems - off);
        try hip.memcpyHtoD(rocm.hip.ptrAdd(dst, off * @sizeOf(f32)), std.mem.sliceAsBytes(host[0..cur]));
        off += cur;
    }
}

/// Anti-cheat sanity guard: download a sample slice from GPU and verify all values are
/// finite and non-degenerate (L2 norm > min_norm), preventing NOP/short-circuit cheating.
fn checkDeviceBf16NonTrivial(hip: *const Hip, d_ptr: *const anyopaque, sample_elems: usize, min_norm: f64) !bool {
    var buf: [4096]u16 = undefined;
    const n = @min(sample_elems, buf.len);
    try hip.memcpyDtoH(std.mem.sliceAsBytes(buf[0..n]), d_ptr);
    var sq: f64 = 0.0;
    for (buf[0..n]) |b| {
        const v = rocm.bf16ToF32(b);
        if (!std.math.isFinite(v)) return false;
        sq += @as(f64, v) * @as(f64, v);
    }
    return @sqrt(sq) > min_norm;
}

fn checkDeviceF32NonTrivial(hip: *const Hip, d_ptr: *const anyopaque, sample_elems: usize, min_norm: f64) !bool {
    var buf: [4096]f32 = undefined;
    const n = @min(sample_elems, buf.len);
    try hip.memcpyDtoH(std.mem.sliceAsBytes(buf[0..n]), d_ptr);
    var sq: f64 = 0.0;
    for (buf[0..n]) |v| {
        if (!std.math.isFinite(v)) return false;
        sq += @as(f64, v) * @as(f64, v);
    }
    return @sqrt(sq) > min_norm;
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.c_allocator;
    const opts = try parseCli(init.minimal.args);
    const T: usize = opts.seq_len;
    const T_u32: u32 = @intCast(T);
    const CHECKPOINT_SLOT_BYTES: usize = T * D * @sizeOf(u16);

    var hip = try Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var name_buf: [256]u8 = undefined;
    const gpu_name = try hip.deviceGetName(&name_buf, 0);
    const mem_init = try hip.memGetInfo();
    const total_vram_gib = bytesToGib(mem_init.total);

    var hiprtc = try HipRtc.init();
    defer hiprtc.deinit();

    var blas = try HipBlasLt.init(alloc, &hip, HIPBLASLT_WS_BYTES);
    defer blas.deinit();

    var attn_k = try AttnKernels.init(&hip, &hiprtc, alloc);
    defer attn_k.deinit();

    var moe_k = try MoeLossKernels.init(&hip, &hiprtc, alloc);
    defer moe_k.deinit();

    const compute_stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(compute_stream) catch {};

    const ev_start = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev_start) catch {};
    const ev_stop = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev_stop) catch {};

    // =========================================================================
    // 1. Full-Scale 64K Memory Allocation (16.73 GiB weights + 13.5 GiB Tier-1 + 2.5 GiB Arena)
    // =========================================================================
    const w_q_bytes = D * (H_Q * HEAD_DIM) * @sizeOf(u16);
    const w_kv_bytes = D * (H_KV * HEAD_DIM) * @sizeOf(u16);
    const w_o_bytes = (H_Q * HEAD_DIM) * D * @sizeOf(u16);
    const w_rel_lin_bytes = D * (H_Q * D_REL) * @sizeOf(u16);
    const w_rel_proj_bytes = D_REL * REL_EXTENT * @sizeOf(u16);
    const w_sink_bytes = D * H_Q * @sizeOf(u16);
    const w_norm_bytes = D * @sizeOf(u16);
    const w_q_scale_bytes = H_Q * HEAD_DIM * @sizeOf(u16);
    const w_sconv_static_bytes = (H_KV * HEAD_DIM) * 4 * @sizeOf(f32);
    const w_router_bytes = E_TOTAL * D * @sizeOf(u16);
    const w_router_bias_bytes = E_TOTAL * @sizeOf(f32);

    const nv_w13_packed_bytes = E_CHUNK * (2 * I_MOE) * (D / 2);
    const nv_w13_scale_bytes = E_CHUNK * (2 * I_MOE) * (D / 16);
    const nv_w2_packed_bytes = E_CHUNK * D * (I_MOE / 2);
    const nv_w2_scale_bytes = E_CHUNK * D * (I_MOE / 16);
    const nv_amax_bytes = E_CHUNK * @sizeOf(f32);

    const mx_w13_bytes = E_CHUNK * (2 * I_MOE) * D;
    const mx_w13_scale_bytes = E_CHUNK * ((2 * I_MOE) / 32) * (D / 32);
    const mx_w2_bytes = E_CHUNK * D * I_MOE;
    const mx_w2_scale_bytes = E_CHUNK * (D / 32) * (I_MOE / 32);

    const w_lm_head_bytes = V_VOCAB * D * @sizeOf(u16);
    const w_attn_res_q_bytes = 4 * D * @sizeOf(f32);
    const w_msg_down_bytes = MSG_RANK * (2 * D) * @sizeOf(u16);
    const w_msg_fg_bytes = D * MSG_RANK * @sizeOf(u16);

    var weight_arena = try VramArena.init(&hip, TARGET_RESIDENT_WEIGHT_BYTES);
    defer weight_arena.deinit();

    const w_q = try weight_arena.alloc(w_q_bytes);
    const w_k = try weight_arena.alloc(w_kv_bytes);
    const w_v = try weight_arena.alloc(w_kv_bytes);
    const w_o = try weight_arena.alloc(w_o_bytes);
    const w_gate = try weight_arena.alloc(w_q_bytes);
    const w_rel_lin = try weight_arena.alloc(w_rel_lin_bytes);
    const w_rel_proj = try weight_arena.alloc(w_rel_proj_bytes);
    const w_sink = try weight_arena.alloc(w_sink_bytes);
    const w_norm = try weight_arena.alloc(w_norm_bytes);
    const w_q_scale = try weight_arena.alloc(w_q_scale_bytes);
    const w_sconv_static = try weight_arena.alloc(w_sconv_static_bytes);
    const w_router = try weight_arena.alloc(w_router_bytes);
    const w_router_bias = try weight_arena.alloc(w_router_bias_bytes);

    const nv_w13_packed = try weight_arena.alloc(nv_w13_packed_bytes);
    const nv_w13_scales = try weight_arena.alloc(nv_w13_scale_bytes);
    const nv_w13_amax = try weight_arena.alloc(nv_amax_bytes);
    const nv_w2_packed = try weight_arena.alloc(nv_w2_packed_bytes);
    const nv_w2_scales = try weight_arena.alloc(nv_w2_scale_bytes);
    const nv_w2_amax = try weight_arena.alloc(nv_amax_bytes);

    const mx_w13 = try weight_arena.alloc(mx_w13_bytes);
    const mx_w13_scales = try weight_arena.alloc(mx_w13_scale_bytes);
    const mx_w2 = try weight_arena.alloc(mx_w2_bytes);
    const mx_w2_scales = try weight_arena.alloc(mx_w2_scale_bytes);

    const w_lm_head = try weight_arena.alloc(w_lm_head_bytes);
    const w_attn_res_q = try weight_arena.alloc(w_attn_res_q_bytes);
    const w_msg_down = try weight_arena.alloc(w_msg_down_bytes);
    const w_msg_forget = try weight_arena.alloc(w_msg_fg_bytes);
    const w_msg_gain = try weight_arena.alloc(w_msg_fg_bytes);

    var tier_cache = try TierCache.init(alloc, &hip, .{
        .slot_bytes = CHECKPOINT_SLOT_BYTES,
        .num_slots = LOGICAL_PASSES,
        .tier1_slots = LOGICAL_PASSES,
        .spill_path = null,
        .use_vram_staging = true,
    });
    defer tier_cache.deinit();

    var ws_arena = try VramArena.init(&hip, WORKSPACE_ARENA_BYTES);
    defer ws_arena.deinit();

    var peak_used_gib: f64 = 0.0;
    {
        const m = try hip.memGetInfo();
        peak_used_gib = @max(peak_used_gib, bytesToGib(m.total - m.free));
    }

    try fillDevicePatternBf16(&hip, alloc, w_q, w_q_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_k, w_kv_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_v, w_kv_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_o, w_o_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_gate, w_q_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_rel_lin, w_rel_lin_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_rel_proj, w_rel_proj_bytes / 2, 0.05);
    try fillDevicePatternBf16(&hip, alloc, w_sink, w_sink_bytes / 2, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_norm, D, 1.0);
    try fillDevicePatternBf16(&hip, alloc, w_q_scale, H_Q * HEAD_DIM, 1.0);
    try fillDevicePatternF32(&hip, alloc, w_sconv_static, (H_KV * HEAD_DIM) * 4, 0.1);
    try fillDevicePatternBf16(&hip, alloc, w_router, E_TOTAL * D, 0.02);
    try hip.memset(w_router_bias, 0, w_router_bias_bytes);

    try hip.memset(nv_w13_packed, 0x33, nv_w13_packed_bytes);
    try hip.memset(nv_w13_scales, 0x38, nv_w13_scale_bytes);
    try fillDevicePatternF32(&hip, alloc, nv_w13_amax, E_CHUNK, 26.88);
    try hip.memset(nv_w2_packed, 0x33, nv_w2_packed_bytes);
    try hip.memset(nv_w2_scales, 0x38, nv_w2_scale_bytes);
    try fillDevicePatternF32(&hip, alloc, nv_w2_amax, E_CHUNK, 26.88);

    try hip.memset(mx_w13, 0x38, mx_w13_bytes);
    try hip.memset(mx_w13_scales, 124, mx_w13_scale_bytes);
    try hip.memset(mx_w2, 0x38, mx_w2_bytes);
    try hip.memset(mx_w2_scales, 124, mx_w2_scale_bytes);

    try fillDevicePatternBf16(&hip, alloc, w_lm_head, V_VOCAB * D, 0.02);
    try fillDevicePatternF32(&hip, alloc, w_attn_res_q, 4 * D, 0.05);
    // Use zero-mean small weights for MessageGate so tanh(f_raw)/tanh(g_raw) stay unsaturated
    try fillDevicePatternBf16(&hip, alloc, w_msg_down, MSG_RANK * 2 * D, 0.002);
    try fillDevicePatternBf16(&hip, alloc, w_msg_forget, D * MSG_RANK, 0.01);
    try fillDevicePatternBf16(&hip, alloc, w_msg_gain, D * MSG_RANK, 0.01);

    var sanity_fa_ok = true;
    var sanity_moe_ok = true;
    var sanity_loop_ok = true;
    var sanity_ce_ok = true;

    const n_trials = opts.trials;
    const n_global_trials = if (opts.skip_global_repeats) 1 else n_trials;

    // =========================================================================
    // 2. Attention 64K Benchmarks (multi-trial)
    // =========================================================================
    const mark_attn = ws_arena.mark();
    const d_q = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_k = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_v = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_o = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_do = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_dq = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_dk = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_dv = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_rel_states = try ws_arena.alloc(T * H_Q * D_REL * @sizeOf(u16));
    const d_d_rel_states = try ws_arena.alloc(T * H_Q * D_REL * @sizeOf(u16));
    const d_sink = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    const d_d_sink = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    const d_lse = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    const d_dbuf = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    const d_h_in = try ws_arena.alloc(T * D * @sizeOf(u16));

    try fillDevicePatternBf16(&hip, alloc, d_h_in, T * D, 0.25);
    try fillDevicePatternBf16(&hip, alloc, d_q, T * H_Q * HEAD_DIM, 0.25);
    try fillDevicePatternBf16(&hip, alloc, d_k, T * H_KV * HEAD_DIM, 0.25);
    try fillDevicePatternBf16(&hip, alloc, d_v, T * H_KV * HEAD_DIM, 0.25);
    try fillDevicePatternBf16(&hip, alloc, d_do, T * H_Q * HEAD_DIM, 0.1);
    try fillDevicePatternBf16(&hip, alloc, d_rel_states, T * H_Q * D_REL, 0.1);
    try fillDevicePatternF32(&hip, alloc, d_sink, H_Q * T, 0.2);

    const fa_fwd_bufs = kernels_attn.FlashAttnFwdBuffers{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .rel_states = d_rel_states,
        .rel_proj = w_rel_proj,
        .sink = d_sink,
        .o = d_o,
        .lse = d_lse,
    };
    const fa_bwd_bufs = kernels_attn.FlashAttnBwdBuffers{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .o = d_o,
        .do = d_do,
        .lse = d_lse,
        .d_buf = d_dbuf,
        .rel_states = d_rel_states,
        .rel_proj = w_rel_proj,
        .sink = d_sink,
        .dq = d_dq,
        .dk = d_dk,
        .dv = d_dv,
        .d_rel_states = d_d_rel_states,
        .d_sink = d_d_sink,
    };

    const cfg_swa_stock = kernels_attn.FlashAttnConfig{
        .T = T_u32,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 0,
    };
    const cfg_swa_elm = kernels_attn.FlashAttnConfig{
        .T = T_u32,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 20,
    };
    const cfg_swa_cspd = kernels_attn.FlashAttnConfig{
        .T = T_u32,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 256,
    };
    const cfg_global = kernels_attn.FlashAttnConfig{
        .T = T_u32,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = 0,
        .pinned_prefix_len = 0,
    };

    // Warmup FA2 fwd + bwd
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_stock, compute_stream);
    try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_stock, compute_stream);
    try hip.streamSynchronize(compute_stream);

    var swa_fwd_arr: [MAX_TRIALS]f64 = undefined;
    var swa_bwd_arr: [MAX_TRIALS]f64 = undefined;
    var swa_elm_arr: [MAX_TRIALS]f64 = undefined;
    var swa_cspd_arr: [MAX_TRIALS]f64 = undefined;
    var glob_fwd_arr: [MAX_TRIALS]f64 = undefined;
    var glob_bwd_arr: [MAX_TRIALS]f64 = undefined;
    var attn_ops_arr: [MAX_TRIALS]f64 = undefined;

    for (0..n_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_stock, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        swa_fwd_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_stock, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        swa_bwd_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        if (ti == 0) {
            sanity_fa_ok = sanity_fa_ok and try checkDeviceBf16NonTrivial(&hip, d_o, 4096, 1e-3);
            sanity_fa_ok = sanity_fa_ok and try checkDeviceBf16NonTrivial(&hip, d_dq, 4096, 1e-6);
        }

        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_elm, compute_stream);
        try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_elm, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        swa_elm_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_cspd, compute_stream);
        try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_cspd, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        swa_cspd_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);
    }

    for (0..n_global_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_global, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        glob_fwd_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_global, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        glob_bwd_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        if (ti == 0) {
            sanity_fa_ok = sanity_fa_ok and try checkDeviceBf16NonTrivial(&hip, d_o, 4096, 1e-3);
            sanity_fa_ok = sanity_fa_ok and try checkDeviceBf16NonTrivial(&hip, d_dq, 4096, 1e-6);
        }
    }

    // Warmup hipBLASLt attn projection plans
    try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_q, false, 0.0, d_q, compute_stream);
    try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_k, false, 0.0, d_k, compute_stream);
    try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_o, false, w_o, false, 0.0, d_h_in, compute_stream);
    try blas.gemmBf16(T, H_Q * D_REL, D, 1.0, d_h_in, false, w_rel_lin, false, 0.0, d_rel_states, compute_stream);
    try blas.gemmBf16ToF32(T, H_Q, D, 1.0, d_h_in, false, w_sink, false, 0.0, d_sink, compute_stream);
    try hip.streamSynchronize(compute_stream);

    for (0..n_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        try attn_k.rmsNormFwd(d_h_in, w_norm, null, d_h_in, null, T_u32, D, 1e-6, compute_stream);
        try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_q, false, 0.0, d_q, compute_stream);
        try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_k, false, 0.0, d_k, compute_stream);
        try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_v, false, 0.0, d_v, compute_stream);
        try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_gate, false, 0.0, d_do, compute_stream);
        try blas.gemmBf16(T, H_Q * D_REL, D, 1.0, d_h_in, false, w_rel_lin, false, 0.0, d_rel_states, compute_stream);
        try blas.gemmBf16ToF32(T, H_Q, D, 1.0, d_h_in, false, w_sink, false, 0.0, d_sink, compute_stream);
        try attn_k.l2ClipFwd(d_q, w_q_scale, null, null, d_q, .{ .T = T_u32, .H = H_Q, .D = HEAD_DIM, .use_log_scale = true }, compute_stream);
        try attn_k.sconvStaticFwd(d_k, null, w_sconv_static, null, d_dk, null, T_u32, H_KV * HEAD_DIM, 4, compute_stream);
        try attn_k.sconvStaticFwd(d_v, null, w_sconv_static, null, d_dv, null, T_u32, H_KV * HEAD_DIM, 4, compute_stream);
        try attn_k.vRmsNormFwd(d_dv, d_v, null, T_u32 * @as(u32, H_KV), HEAD_DIM, 1e-6, compute_stream);
        try attn_k.gatedOutputFwd(d_o, d_do, d_dq, T_u32 * @as(u32, H_Q * HEAD_DIM), compute_stream);
        try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_dq, false, w_o, false, 0.0, d_h_in, compute_stream);
        // Backward
        try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_o, true, 0.0, d_dq, compute_stream);
        try attn_k.gatedOutputBwd(d_dq, d_o, d_do, d_do, d_q, T_u32 * @as(u32, H_Q * HEAD_DIM), compute_stream);
        try attn_k.vRmsNormBwd(d_dv, d_v, null, d_dv, T_u32 * @as(u32, H_KV), HEAD_DIM, 1e-6, compute_stream);
        try attn_k.sconvStaticBwd(d_dk, d_k, null, w_sconv_static, d_dk, null, T_u32, H_KV * HEAD_DIM, 4, compute_stream);
        try attn_k.sconvStaticBwd(d_dv, d_v, null, w_sconv_static, d_dv, null, T_u32, H_KV * HEAD_DIM, 4, compute_stream);
        try attn_k.l2ClipBwd(d_dq, d_q, w_q_scale, null, null, d_dq, null, .{ .T = T_u32, .H = H_Q, .D = HEAD_DIM, .use_log_scale = true }, compute_stream);
        try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_dq, false, w_q, true, 0.0, d_h_in, compute_stream);
        try blas.gemmBf16(T, D, H_KV * HEAD_DIM, 1.0, d_dk, false, w_k, true, 1.0, d_h_in, compute_stream);
        try blas.gemmBf16(T, D, H_KV * HEAD_DIM, 1.0, d_dv, false, w_v, true, 1.0, d_h_in, compute_stream);
        try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_q, false, w_gate, true, 1.0, d_h_in, compute_stream);
        try attn_k.rmsNormBwd(d_h_in, d_h_in, w_norm, null, null, d_h_in, null, T_u32, D, 1e-6, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        attn_ops_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);
    }

    ws_arena.resetTo(mark_attn);

    // =========================================================================
    // 3. MoE-128 Chunk-16 (NVFP4 & MXFP8) Benchmarks
    // =========================================================================
    const mark_moe = ws_arena.mark();
    const tokens_per_expert: usize = (T * K_TOP) / E_TOTAL;
    const m_chunk: usize = E_CHUNK * tokens_per_expert;

    const d_moe_x = try ws_arena.alloc(T * D * @sizeOf(u16));
    const d_moe_out_f32 = try ws_arena.alloc(T * D * @sizeOf(f32));
    const d_router_logits = try ws_arena.alloc(T * E_TOTAL * @sizeOf(f32));
    const d_topk_idx = try ws_arena.alloc(T * K_TOP * @sizeOf(i32));
    const d_topk_w = try ws_arena.alloc(T * K_TOP * @sizeOf(f32));
    const d_d_topk_w = try ws_arena.alloc(T * K_TOP * @sizeOf(f32));
    const d_counts = try ws_arena.alloc(E_CHUNK * @sizeOf(i32));
    const d_offsets = try ws_arena.alloc((E_CHUNK + 1) * @sizeOf(i32));
    const d_cursors = try ws_arena.alloc(E_CHUNK * @sizeOf(i32));
    const d_sorted_tok = try ws_arena.alloc(m_chunk * @sizeOf(i32));
    const d_sorted_kpos = try ws_arena.alloc(m_chunk * @sizeOf(i32));
    const d_sorted_w = try ws_arena.alloc(m_chunk * @sizeOf(f32));
    const d_w13_bf16 = try ws_arena.alloc(E_CHUNK * (2 * I_MOE) * D * @sizeOf(u16));
    const d_w2_bf16 = try ws_arena.alloc(E_CHUNK * D * I_MOE * @sizeOf(u16));
    const d_gathered = try ws_arena.alloc(m_chunk * D * @sizeOf(u16));
    const d_gate_up = try ws_arena.alloc(m_chunk * (2 * I_MOE) * @sizeOf(u16));
    const d_act = try ws_arena.alloc(m_chunk * I_MOE * @sizeOf(u16));
    const d_exp_out = try ws_arena.alloc(m_chunk * D * @sizeOf(u16));

    try fillDevicePatternBf16(&hip, alloc, d_moe_x, T * D, 0.25);
    {
        const h_idx = try alloc.alloc(i32, T * K_TOP);
        defer alloc.free(h_idx);
        const h_w = try alloc.alloc(f32, T * K_TOP);
        defer alloc.free(h_w);
        for (0..T) |t| {
            for (0..K_TOP) |k| {
                h_idx[t * K_TOP + k] = @intCast((t * K_TOP + k) % E_TOTAL);
                h_w[t * K_TOP + k] = 1.0;
            }
        }
        try hip.memcpyHtoD(d_topk_idx, std.mem.sliceAsBytes(h_idx));
        try hip.memcpyHtoD(d_topk_w, std.mem.sliceAsBytes(h_w));
    }

    // Warmup MoE plans
    try blas.gemmBf16ToF32(T, E_TOTAL, D, 1.0, d_moe_x, false, w_router, true, 0.0, d_router_logits, compute_stream);
    try blas.gemmBf16(tokens_per_expert, 2 * I_MOE, D, 1.0, d_gathered, false, d_w13_bf16, true, 0.0, d_gate_up, compute_stream);
    try blas.gemmBf16(tokens_per_expert, D, I_MOE, 1.0, d_act, false, d_w2_bf16, true, 0.0, d_exp_out, compute_stream);
    try blas.gemmBf16(tokens_per_expert, I_MOE, D, 1.0, d_exp_out, false, d_w2_bf16, false, 0.0, d_act, compute_stream);
    try blas.gemmBf16(tokens_per_expert, D, 2 * I_MOE, 1.0, d_gate_up, false, d_w13_bf16, false, 0.0, d_gathered, compute_stream);
    try hip.streamSynchronize(compute_stream);

    var nv_deq_arr: [MAX_TRIALS]f64 = undefined;
    var mx_deq_arr: [MAX_TRIALS]f64 = undefined;
    var moe_nv_fwd_arr: [MAX_TRIALS]f64 = undefined;
    var moe_nv_bwd_arr: [MAX_TRIALS]f64 = undefined;
    var moe_mx_fwd_arr: [MAX_TRIALS]f64 = undefined;
    var moe_mx_bwd_arr: [MAX_TRIALS]f64 = undefined;

    for (0..n_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        try moe_k.dequantNvfp4ToBf16(nv_w13_packed, nv_w13_scales, nv_w13_amax, 2688.0, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
        try moe_k.dequantNvfp4ToBf16(nv_w2_packed, nv_w2_scales, nv_w2_amax, 2688.0, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        nv_deq_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        try hip.eventRecord(ev_start, compute_stream);
        try moe_k.dequantMxfp8ToBf16(mx_w13, mx_w13_scales, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
        try moe_k.dequantMxfp8ToBf16(mx_w2, mx_w2_scales, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        mx_deq_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        inline for (.{ true, false }) |is_nvfp4| {
            try hip.eventRecord(ev_start, compute_stream);
            try blas.gemmBf16ToF32(T, E_TOTAL, D, 1.0, d_moe_x, false, w_router, true, 0.0, d_router_logits, compute_stream);
            try moe_k.moeRouterTopkFwd(d_router_logits, w_router_bias, d_sorted_tok, d_sorted_w, T, E_TOTAL, K_TOP, 8.0, compute_stream);
            try hip.memsetAsync(d_moe_out_f32, 0, T * D * @sizeOf(f32), compute_stream);
            for (0..(E_TOTAL / E_CHUNK)) |chunk_i| {
                const e_start = chunk_i * E_CHUNK;
                if (is_nvfp4) {
                    try moe_k.dequantNvfp4ToBf16(nv_w13_packed, nv_w13_scales, nv_w13_amax, 2688.0, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
                    try moe_k.dequantNvfp4ToBf16(nv_w2_packed, nv_w2_scales, nv_w2_amax, 2688.0, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
                } else {
                    try moe_k.dequantMxfp8ToBf16(mx_w13, mx_w13_scales, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
                    try moe_k.dequantMxfp8ToBf16(mx_w2, mx_w2_scales, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
                }
                try moe_k.moeChunkBuildMap(d_topk_idx, d_topk_w, d_counts, d_offsets, d_cursors, d_sorted_tok, d_sorted_kpos, d_sorted_w, T, K_TOP, e_start, E_CHUNK, compute_stream);
                try moe_k.moeGatherBf16(d_moe_x, d_sorted_tok, d_gathered, m_chunk, D, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        2 * I_MOE,
                        D,
                        1.0,
                        rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16)),
                        true,
                        0.0,
                        rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeSwigluSoftcapFwd(d_gate_up, d_act, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        D,
                        I_MOE,
                        1.0,
                        rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16)),
                        true,
                        0.0,
                        rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeScatterAddFwd(d_exp_out, d_sorted_tok, d_sorted_w, d_moe_out_f32, m_chunk, D, compute_stream);
            }
            try hip.eventRecord(ev_stop, compute_stream);
            const fwd_ms = try timeEvents(&hip, ev_start, ev_stop);

            if (ti == 0 and is_nvfp4) {
                sanity_moe_ok = sanity_moe_ok and try checkDeviceF32NonTrivial(&hip, d_moe_out_f32, 4096, 1e-4);
            }

            try hip.eventRecord(ev_start, compute_stream);
            try hip.memsetAsync(d_moe_out_f32, 0, T * D * @sizeOf(f32), compute_stream);
            for (0..(E_TOTAL / E_CHUNK)) |chunk_i| {
                const e_start = chunk_i * E_CHUNK;
                if (is_nvfp4) {
                    try moe_k.dequantNvfp4ToBf16(nv_w13_packed, nv_w13_scales, nv_w13_amax, 2688.0, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
                    try moe_k.dequantNvfp4ToBf16(nv_w2_packed, nv_w2_scales, nv_w2_amax, 2688.0, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
                } else {
                    try moe_k.dequantMxfp8ToBf16(mx_w13, mx_w13_scales, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
                    try moe_k.dequantMxfp8ToBf16(mx_w2, mx_w2_scales, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
                }
                try moe_k.moeChunkBuildMap(d_topk_idx, d_topk_w, d_counts, d_offsets, d_cursors, d_sorted_tok, d_sorted_kpos, d_sorted_w, T, K_TOP, e_start, E_CHUNK, compute_stream);
                try moe_k.moeGatherBf16(d_moe_x, d_sorted_tok, d_gathered, m_chunk, D, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        2 * I_MOE,
                        D,
                        1.0,
                        rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16)),
                        true,
                        0.0,
                        rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeSwigluSoftcapFwd(d_gate_up, d_act, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        D,
                        I_MOE,
                        1.0,
                        rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16)),
                        true,
                        0.0,
                        rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeScatterAddBwd(d_moe_x, d_exp_out, d_sorted_tok, d_sorted_kpos, d_sorted_w, d_exp_out, d_d_topk_w, m_chunk, D, K_TOP, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        I_MOE,
                        D,
                        1.0,
                        rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16)),
                        false,
                        0.0,
                        rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeSwigluSoftcapBwd(d_gate_up, d_act, d_gate_up, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
                for (0..E_CHUNK) |e_loc| {
                    const tok_off = e_loc * tokens_per_expert;
                    try blas.gemmBf16(
                        tokens_per_expert,
                        D,
                        2 * I_MOE,
                        1.0,
                        rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16)),
                        false,
                        rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16)),
                        false,
                        0.0,
                        rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16)),
                        compute_stream,
                    );
                }
                try moe_k.moeGatherBwdAdd(d_gathered, d_sorted_tok, d_moe_out_f32, m_chunk, D, compute_stream);
            }
            try moe_k.moeRouterTopkBwd(d_router_logits, d_topk_idx, d_topk_w, d_d_topk_w, d_router_logits, T, E_TOTAL, K_TOP, 8.0, compute_stream);
            try hip.eventRecord(ev_stop, compute_stream);
            const bwd_ms = try timeEvents(&hip, ev_start, ev_stop);

            if (is_nvfp4) {
                moe_nv_fwd_arr[ti] = fwd_ms;
                moe_nv_bwd_arr[ti] = bwd_ms;
            } else {
                moe_mx_fwd_arr[ti] = fwd_ms;
                moe_mx_bwd_arr[ti] = bwd_ms;
            }
        }
    }

    ws_arena.resetTo(mark_moe);

    // =========================================================================
    // 4. Block AttnRes + Rank-64 MessageGate Benchmarks
    // =========================================================================
    const mark_loop = ws_arena.mark();
    const d_blk = try ws_arena.alloc(T * 2 * D * @sizeOf(f32)); // 1152 MiB (2 slots of T*D f32)
    const d_part = try ws_arena.alloc(T * D * @sizeOf(f32)); // 576 MiB
    const d_ar_out = try ws_arena.alloc(T * D * @sizeOf(f32)); // 576 MiB
    const d_glat = try ws_arena.alloc(T * MSG_RANK * @sizeOf(f32)); // 16 MiB
    const d_dglat = try ws_arena.alloc(T * MSG_RANK * @sizeOf(f32)); // 16 MiB
    // Non-aliased slices inside d_blk (1152 MiB = two 576 MiB slots) for MessageGate d_h / d_m
    const d_msg_dh = d_blk;
    const d_msg_dm = rocm.hip.ptrAdd(d_blk, T * D * @sizeOf(f32));

    try fillDevicePatternF32(&hip, alloc, d_blk, T * 2 * D, 0.2);
    try fillDevicePatternF32(&hip, alloc, d_part, T * D, 0.25);
    try fillDevicePatternF32(&hip, alloc, d_ar_out, T * D, 0.25);

    // Warmup
    try moe_k.blockAttnResFwd(d_blk, d_part, w_attn_res_q, d_ar_out, T, 2, 1, D, 1e-6, compute_stream);
    try moe_k.messageGateFwd(d_part, d_ar_out, w_msg_down, w_msg_forget, w_msg_gain, d_glat, d_msg_dh, T, D, MSG_RANK, 1e-6, compute_stream);
    try hip.streamSynchronize(compute_stream);

    var attn_res_arr: [MAX_TRIALS]f64 = undefined;
    var msg_gate_arr: [MAX_TRIALS]f64 = undefined;

    for (0..n_trials) |ti| {
        try fillDevicePatternF32(&hip, alloc, d_blk, T * 2 * D, 0.2);
        try fillDevicePatternF32(&hip, alloc, d_part, T * D, 0.25);
        try fillDevicePatternF32(&hip, alloc, d_ar_out, T * D, 0.25);

        try hip.eventRecord(ev_start, compute_stream);
        try moe_k.blockAttnResFwd(d_blk, d_part, w_attn_res_q, d_ar_out, T, 2, 1, D, 1e-6, compute_stream);
        try moe_k.blockAttnResBwd(d_blk, d_part, w_attn_res_q, d_ar_out, d_blk, d_part, null, T, 2, 1, D, 1e-6, false, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        attn_res_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        try fillDevicePatternF32(&hip, alloc, d_part, T * D, 0.25);
        try fillDevicePatternF32(&hip, alloc, d_ar_out, T * D, 0.25);

        // Use non-aliased outputs (d_msg_dh, d_msg_dm) so MessageGate bwd never clobbers its inputs h/m!
        try hip.eventRecord(ev_start, compute_stream);
        try moe_k.messageGateFwd(d_part, d_ar_out, w_msg_down, w_msg_forget, w_msg_gain, d_glat, d_msg_dh, T, D, MSG_RANK, 1e-6, compute_stream);
        try moe_k.messageGateBwd(d_part, d_ar_out, d_glat, w_msg_down, w_msg_forget, w_msg_gain, d_msg_dh, d_dglat, d_msg_dh, d_msg_dm, T, D, MSG_RANK, 1e-6, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        msg_gate_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        if (ti == 0) {
            sanity_loop_ok = sanity_loop_ok and try checkDeviceF32NonTrivial(&hip, d_msg_dh, 4096, 1e-4);
            sanity_loop_ok = sanity_loop_ok and try checkDeviceF32NonTrivial(&hip, d_msg_dm.?, 4096, 1e-4);
        }
    }

    ws_arena.resetTo(mark_loop);

    // =========================================================================
    // 5. Chunked Softcap-30 Cross-Entropy (64 chunks x 1024, V=201024)
    // =========================================================================
    const mark_ce = ws_arena.mark();
    const d_h_full = try ws_arena.alloc(T * D * @sizeOf(u16));
    const d_dh_full = try ws_arena.alloc(T * D * @sizeOf(u16));
    const d_logits_f32 = try ws_arena.alloc(CE_CHUNK_T * V_VOCAB * @sizeOf(f32));
    const d_dlogits_bf16 = try ws_arena.alloc(CE_CHUNK_T * V_VOCAB * @sizeOf(u16));
    const d_targets = try ws_arena.alloc(T * @sizeOf(i32));
    const d_weights = try ws_arena.alloc(T * @sizeOf(f32));
    const d_logprobs = try ws_arena.alloc(T * @sizeOf(f32));
    const d_nll = try ws_arena.alloc(T * @sizeOf(f32));

    try fillDevicePatternBf16(&hip, alloc, d_h_full, T * D, 0.2);
    {
        const h_tgt = try alloc.alloc(i32, T);
        defer alloc.free(h_tgt);
        const h_w = try alloc.alloc(f32, T);
        defer alloc.free(h_w);
        for (0..T) |i| {
            h_tgt[i] = @intCast(i % 200_000);
            h_w[i] = 1.0;
        }
        try hip.memcpyHtoD(d_targets, std.mem.sliceAsBytes(h_tgt));
        try hip.memcpyHtoD(d_weights, std.mem.sliceAsBytes(h_w));
    }

    try blas.gemmBf16ToF32(CE_CHUNK_T, V_VOCAB, D, 1.0, d_h_full, false, w_lm_head, true, 0.0, d_logits_f32, compute_stream);
    try blas.gemmBf16(CE_CHUNK_T, D, V_VOCAB, 1.0, d_dlogits_bf16, false, w_lm_head, false, 0.0, d_dh_full, compute_stream);
    try hip.streamSynchronize(compute_stream);

    const num_ce_chunks = T / CE_CHUNK_T;
    const inv_w_sum: f32 = 1.0 / @as(f32, @floatFromInt(T));

    var ce_arr: [MAX_TRIALS]f64 = undefined;
    var sample_nll0: f64 = 0.0;
    for (0..n_global_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        for (0..num_ce_chunks) |c| {
            const tok_off = c * CE_CHUNK_T;
            const h_c = rocm.hip.ptrAdd(d_h_full, tok_off * D * @sizeOf(u16));
            const dh_c = rocm.hip.ptrAdd(d_dh_full, tok_off * D * @sizeOf(u16));
            const tgt_c = rocm.hip.ptrAdd(d_targets, tok_off * @sizeOf(i32));
            const w_c = rocm.hip.ptrAdd(d_weights, tok_off * @sizeOf(f32));
            const lp_c = rocm.hip.ptrAdd(d_logprobs, tok_off * @sizeOf(f32));
            const nll_c = rocm.hip.ptrAdd(d_nll, tok_off * @sizeOf(f32));

            try blas.gemmBf16ToF32(CE_CHUNK_T, V_VOCAB, D, 1.0, h_c, false, w_lm_head, true, 0.0, d_logits_f32, compute_stream);
            try moe_k.softcapCrossEntropyFused(d_logits_f32, tgt_c, w_c, lp_c, nll_c, d_logits_f32, CE_CHUNK_T, V_VOCAB, 30.0, inv_w_sum, compute_stream);
            try moe_k.fp32ToBf16(d_logits_f32, d_dlogits_bf16, CE_CHUNK_T * V_VOCAB, compute_stream);
            try blas.gemmBf16(CE_CHUNK_T, D, V_VOCAB, 1.0, d_dlogits_bf16, false, w_lm_head, false, 0.0, dh_c, compute_stream);
        }
        try hip.eventRecord(ev_stop, compute_stream);
        ce_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);

        if (ti == 0) {
            var sample_nll: [16]f32 = undefined;
            try hip.memcpyDtoH(std.mem.sliceAsBytes(&sample_nll), d_nll);
            sample_nll0 = sample_nll[0];
            for (sample_nll) |v| {
                if (!std.math.isFinite(v) or v <= 0.0) sanity_ce_ok = false;
            }
            sanity_ce_ok = sanity_ce_ok and try checkDeviceBf16NonTrivial(&hip, d_dh_full, 4096, 1e-7);
        }
    }

    ws_arena.resetTo(mark_ce);

    // =========================================================================
    // 6. Soft-Prompt Muon Optimizer (K=256x2304)
    // =========================================================================
    const mark_opt = ws_arena.mark();
    const d_sp_p = try ws_arena.alloc(256 * D * @sizeOf(f32));
    const d_sp_g = try ws_arena.alloc(256 * D * @sizeOf(f32));
    const d_sp_m = try ws_arena.alloc(256 * D * @sizeOf(f32));
    try fillDevicePatternF32(&hip, alloc, d_sp_p, 256 * D, 0.05);
    try fillDevicePatternF32(&hip, alloc, d_sp_g, 256 * D, 0.01);
    try hip.memset(d_sp_m, 0, 256 * D * @sizeOf(f32));

    var muon_scratch = try kernels_moe.MuonScratch.init(&hip, 256, D);
    defer muon_scratch.deinit(&hip);

    try moe_k.muonStep(d_sp_p, d_sp_g, d_sp_m, &muon_scratch, 256, D, .{}, compute_stream);
    try hip.streamSynchronize(compute_stream);

    var muon_arr: [MAX_TRIALS]f64 = undefined;
    for (0..n_trials) |ti| {
        try hip.eventRecord(ev_start, compute_stream);
        try moe_k.muonStep(d_sp_p, d_sp_g, d_sp_m, &muon_scratch, 256, D, .{}, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        muon_arr[ti] = try timeEvents(&hip, ev_start, ev_stop);
    }
    ws_arena.resetTo(mark_opt);

    // =========================================================================
    // 7. PCIe 3.0 x16 Async DMA Overlap (TierCache + Compute)
    // =========================================================================
    const mark_dma = ws_arena.mark();
    const d_ckpt_src = try ws_arena.alloc(CHECKPOINT_SLOT_BYTES);
    const d_ckpt_dst = try ws_arena.alloc(CHECKPOINT_SLOT_BYTES);
    const d_ovl_q = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_ovl_k = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_ovl_v = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_ovl_o = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_ovl_lse = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    try fillDevicePatternBf16(&hip, alloc, d_ckpt_src, T * D, 0.3);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_q, T * H_Q * HEAD_DIM, 0.2);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_k, T * H_KV * HEAD_DIM, 0.2);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_v, T * H_KV * HEAD_DIM, 0.2);

    try tier_cache.offloadAsync(0, d_ckpt_src, compute_stream);
    try tier_cache.offloadAsync(1, d_ckpt_src, compute_stream);
    try tier_cache.waitHost(0);
    try tier_cache.waitHost(1);
    try hip.streamSynchronize(compute_stream);

    const t0_d2h = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(t0_d2h) catch {};
    const t1_d2h = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(t1_d2h) catch {};

    try hip.eventRecord(t0_d2h, tier_cache.copy_stream);
    try tier_cache.offloadAsync(2, d_ckpt_src, compute_stream);
    try hip.eventRecord(t1_d2h, tier_cache.copy_stream);
    const d2h_ms = try timeEvents(&hip, t0_d2h, t1_d2h);
    try tier_cache.waitHost(2);

    try hip.eventRecord(t0_d2h, tier_cache.copy_stream);
    try tier_cache.prefetchAsync(0, d_ckpt_dst, compute_stream);
    try hip.eventRecord(t1_d2h, tier_cache.copy_stream);
    const h2d_ms = try timeEvents(&hip, t0_d2h, t1_d2h);
    try tier_cache.waitHost(0);
    try hip.streamSynchronize(compute_stream);

    const d2h_gbps = @as(f64, @floatFromInt(CHECKPOINT_SLOT_BYTES)) / (d2h_ms * 1.0e6);
    const h2d_gbps = @as(f64, @floatFromInt(CHECKPOINT_SLOT_BYTES)) / (h2d_ms * 1.0e6);

    const ovl_bufs = kernels_attn.FlashAttnFwdBuffers{
        .q = d_ovl_q,
        .k = d_ovl_k,
        .v = d_ovl_v,
        .o = d_ovl_o,
        .lse = d_ovl_lse,
    };
    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnFwd(ovl_bufs, cfg_swa_stock, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const solo_compute_ms = try timeEvents(&hip, ev_start, ev_stop);

    try hip.eventRecord(t0_d2h, tier_cache.copy_stream);
    try tier_cache.offloadAsync(3, d_ckpt_src, compute_stream);
    try tier_cache.prefetchAsync(1, d_ckpt_dst, compute_stream);
    try hip.eventRecord(t1_d2h, tier_cache.copy_stream);
    const solo_dma_ms = try timeEvents(&hip, t0_d2h, t1_d2h);
    try hip.streamSynchronize(compute_stream);

    var ts0: std.c.timespec = undefined;
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts0);
    try tier_cache.offloadAsync(4, d_ckpt_src, compute_stream);
    try tier_cache.prefetchAsync(0, d_ckpt_dst, compute_stream);
    try attn_k.flashAttnFwd(ovl_bufs, cfg_swa_stock, compute_stream);
    try hip.streamSynchronize(compute_stream);
    try hip.streamSynchronize(tier_cache.copy_stream);
    _ = std.c.clock_gettime(.MONOTONIC, &ts1);

    const wall_ns: i128 = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
    const overlapped_ms = @as(f64, @floatFromInt(wall_ns)) / 1.0e6;
    const min_leg = @min(solo_compute_ms, solo_dma_ms);
    const overlap_ratio = std.math.clamp((solo_compute_ms + solo_dma_ms - overlapped_ms) / min_leg, 0.0, 1.0);
    const exposed_dma_ms = @max(0.0, overlapped_ms - solo_compute_ms);

    ws_arena.resetTo(mark_dma);

    {
        const m = try hip.memGetInfo();
        peak_used_gib = @max(peak_used_gib, bytesToGib(m.total - m.free));
    }
    const arena_hwm_mib = bytesToMib(ws_arena.highWaterMarkBytes());
    const peak_rss_mib = getPeakRssMib();

    // Summarize medians
    const swa_fwd = summarize(swa_fwd_arr[0..n_trials]);
    const swa_bwd = summarize(swa_bwd_arr[0..n_trials]);
    const swa_elm = summarize(swa_elm_arr[0..n_trials]);
    const swa_cspd = summarize(swa_cspd_arr[0..n_trials]);
    const glob_fwd = summarize(glob_fwd_arr[0..n_global_trials]);
    const glob_bwd = summarize(glob_bwd_arr[0..n_global_trials]);
    const attn_ops = summarize(attn_ops_arr[0..n_trials]);
    const nv_deq = summarize(nv_deq_arr[0..n_trials]);
    const mx_deq = summarize(mx_deq_arr[0..n_trials]);
    const moe_nv_fwd = summarize(moe_nv_fwd_arr[0..n_trials]);
    const moe_nv_bwd = summarize(moe_nv_bwd_arr[0..n_trials]);
    const moe_mx_fwd = summarize(moe_mx_fwd_arr[0..n_trials]);
    const moe_mx_bwd = summarize(moe_mx_bwd_arr[0..n_trials]);
    const attn_res = summarize(attn_res_arr[0..n_trials]);
    const msg_gate = summarize(msg_gate_arr[0..n_trials]);
    const ce_64k = summarize(ce_arr[0..n_global_trials]);
    const muon = summarize(muon_arr[0..n_trials]);

    const per_layer_res_ms = 2.0 * attn_res.median;
    const swa_nv_layer_ms = swa_fwd.median + swa_bwd.median + attn_ops.median + moe_nv_fwd.median + moe_nv_bwd.median + per_layer_res_ms;
    const glob_nv_layer_ms = glob_fwd.median + glob_bwd.median + attn_ops.median + moe_nv_fwd.median + moe_nv_bwd.median + per_layer_res_ms;
    const swa_mx_layer_ms = swa_fwd.median + swa_bwd.median + attn_ops.median + moe_mx_fwd.median + moe_mx_bwd.median + per_layer_res_ms;
    const glob_mx_layer_ms = glob_fwd.median + glob_bwd.median + attn_ops.median + moe_mx_fwd.median + moe_mx_bwd.median + per_layer_res_ms;
    const msg_gates_total_ms = 24.0 * 4.0 * msg_gate.median;

    const total_step_p3_ms =
        37.0 * swa_nv_layer_ms +
        7.0 * glob_nv_layer_ms +
        3.0 * swa_mx_layer_ms +
        1.0 * glob_mx_layer_ms +
        msg_gates_total_ms +
        ce_64k.median +
        muon.median +
        48.0 * exposed_dma_ms;

    const total_step_p1_ms =
        17.0 * swa_nv_layer_ms +
        3.0 * glob_nv_layer_ms +
        3.0 * swa_mx_layer_ms +
        1.0 * glob_mx_layer_ms +
        ce_64k.median +
        muon.median +
        24.0 * exposed_dma_ms;

    const p3_step_s = total_step_p3_ms / 1000.0;
    const p1_step_s = total_step_p1_ms / 1000.0;
    const p3_tok_per_s = @as(f64, @floatFromInt(T)) / p3_step_s;
    const p1_tok_per_s = @as(f64, @floatFromInt(T)) / p1_step_s;
    const glob_fwd_tflops = (2.0 * @as(f64, H_Q) * (@as(f64, @floatFromInt(T)) * @as(f64, @floatFromInt(T)) * 0.5) * 2.0 * @as(f64, HEAD_DIM)) / (glob_fwd.median * 1.0e9);
    const moe_fwd_tflops = (2.0 * @as(f64, @floatFromInt(T * K_TOP)) * @as(f64, 3 * I_MOE * D)) / (moe_nv_fwd.median * 1.0e9);

    const vram_pass = peak_used_gib < MAX_PEAK_VRAM_GIB;
    const arena_pass = arena_hwm_mib <= bytesToMib(WORKSPACE_ARENA_BYTES);
    const all_sanity_ok = sanity_fa_ok and sanity_moe_ok and sanity_loop_ok and sanity_ce_ok;
    const overall_pass = vram_pass and arena_pass and all_sanity_ok;

    // Emit single-line machine-readable JSON prefixed with JUDGE_64K_JSON:
    std.debug.print(
        "JUDGE_64K_JSON:{{" ++
            "\"pass\":{s},\"gpu\":\"{s}\",\"seq_len\":{d},\"trials\":{d},\"global_trials\":{d}," ++
            "\"p3_step_s\":{d:.4},\"p3_tok_per_s\":{d:.2},\"p1_step_s\":{d:.4},\"p1_tok_per_s\":{d:.2}," ++
            "\"peak_vram_gib\":{d:.4},\"total_vram_gib\":{d:.4},\"arena_hwm_mib\":{d:.2},\"peak_rss_mib\":{d:.2}," ++
            "\"vram_pass\":{s},\"arena_pass\":{s},\"sanity_fa\":{s},\"sanity_moe\":{s},\"sanity_loop\":{s},\"sanity_ce\":{s}," ++
            "\"sample_nll\":{d:.4},",
        .{
            if (overall_pass) "true" else "false",
            gpu_name,
            T,
            n_trials,
            n_global_trials,
            p3_step_s,
            p3_tok_per_s,
            p1_step_s,
            p1_tok_per_s,
            peak_used_gib,
            total_vram_gib,
            arena_hwm_mib,
            peak_rss_mib,
            if (vram_pass) "true" else "false",
            if (arena_pass) "true" else "false",
            if (sanity_fa_ok) "true" else "false",
            if (sanity_moe_ok) "true" else "false",
            if (sanity_loop_ok) "true" else "false",
            if (sanity_ce_ok) "true" else "false",
            sample_nll0,
        },
    );
    std.debug.print(
        "\"swa_fwd_ms\":{d:.3},\"swa_fwd_cv_pct\":{d:.2},\"swa_bwd_ms\":{d:.3},\"swa_bwd_cv_pct\":{d:.2}," ++
            "\"swa_elm_ms\":{d:.3},\"swa_cspd_ms\":{d:.3}," ++
            "\"global_fwd_ms\":{d:.3},\"global_fwd_tflops\":{d:.3},\"global_bwd_ms\":{d:.3}," ++
            "\"attn_ops_ms\":{d:.3},\"attn_ops_cv_pct\":{d:.2}," ++
            "\"nvfp4_deq_ms\":{d:.4},\"mxfp8_deq_ms\":{d:.4}," ++
            "\"moe_nvfp4_fwd_ms\":{d:.3},\"moe_nvfp4_bwd_ms\":{d:.3},\"moe_fwd_tflops\":{d:.3}," ++
            "\"moe_mxfp8_fwd_ms\":{d:.3},\"moe_mxfp8_bwd_ms\":{d:.3}," ++
            "\"block_attn_res_ms\":{d:.3},\"message_gate_ms\":{d:.3},\"message_gate_cv_pct\":{d:.2}," ++
            "\"ce_64k_ms\":{d:.3},\"muon_ms\":{d:.4}," ++
            "\"pcie_d2h_gbps\":{d:.3},\"pcie_h2d_gbps\":{d:.3},\"pcie_overlap_ratio\":{d:.4},\"exposed_dma_ms\":{d:.3}" ++
            "}}\n",
        .{
            swa_fwd.median,
            swa_fwd.cv_pct,
            swa_bwd.median,
            swa_bwd.cv_pct,
            swa_elm.median,
            swa_cspd.median,
            glob_fwd.median,
            glob_fwd_tflops,
            glob_bwd.median,
            attn_ops.median,
            attn_ops.cv_pct,
            nv_deq.median,
            mx_deq.median,
            moe_nv_fwd.median,
            moe_nv_bwd.median,
            moe_fwd_tflops,
            moe_mx_fwd.median,
            moe_mx_bwd.median,
            attn_res.median,
            msg_gate.median,
            msg_gate.cv_pct,
            ce_64k.median,
            muon.median,
            d2h_gbps,
            h2d_gbps,
            overlap_ratio,
            exposed_dma_ms,
        },
    );

    if (!overall_pass) return error.JudgeGuardFailed;
}
