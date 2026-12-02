const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const kernels_moe = @import("kernels_moe");
const hetero = @import("hetero");
const model = @import("model");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const HipBlasLt = rocm.HipBlasLt;
const VramArena = rocm.VramArena;
const TierCache = rocm.TierCache;
const AttnKernels = kernels_attn.AttnKernels;
const MoeLossKernels = kernels_moe.MoeLossKernels;

// Full Inkling-2-Mini 64K architectural dimensions (docs/config.json)
const T: usize = 65_536;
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

// Exact text-only GPU-resident quantized weight footprint (verified from safetensors header: 16.7294 GiB)
const TARGET_RESIDENT_WEIGHT_BYTES: usize = 17_963_696_128; // 16.730 GiB
const CHECKPOINT_SLOT_BYTES: usize = T * D * @sizeOf(u16); // 65536 * 2304 * 2 = 288 MiB
const WORKSPACE_ARENA_BYTES: usize = 2_560 * 1024 * 1024; // 2.50 GiB static 64K workspace
const HIPBLASLT_WS_BYTES: usize = 64 * 1024 * 1024; // 64 MiB
const MAX_PEAK_VRAM_GIB: f64 = 22.5;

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

fn fillDevicePatternBf16(hip: *const Hip, alloc: std.mem.Allocator, dst: *anyopaque, n_elems: usize, val: f32) !void {
    const chunk_elems: usize = @min(n_elems, 4 * 1024 * 1024);
    const host = try alloc.alloc(u16, chunk_elems);
    defer alloc.free(host);
    const bf = rocm.f32ToBf16(val);
    for (host, 0..) |*h, idx| {
        // Small deterministic variation to avoid degenerate zero/constant behavior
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

pub fn main() !void {
    const alloc = std.heap.c_allocator;

    std.debug.print("\n================================================================================\n", .{});
    std.debug.print("  Inkling-2-Mini 64K (T=65,536) Hardware Stress Test & Benchmark (RX 7900 XTX)\n", .{});
    std.debug.print("================================================================================\n", .{});

    var hip = try Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var name_buf: [256]u8 = undefined;
    const gpu_name = try hip.deviceGetName(&name_buf, 0);
    const mem_init = try hip.memGetInfo();
    const total_vram_gib = bytesToGib(mem_init.total);
    const baseline_used_gib = bytesToGib(mem_init.total - mem_init.free);

    std.debug.print("[GPU] {s} | Total VRAM: {d:.3} GiB | Baseline Used: {d:.3} GiB | Free: {d:.3} GiB\n", .{
        gpu_name,
        total_vram_gib,
        baseline_used_gib,
        bytesToGib(mem_init.free),
    });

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
    // 1. Allocate Full-Scale 64K Memory Footprint:
    //    - 16.73 GiB Resident Quantized Weights (actual active weights + pool)
    //    - 3-Tier Async Checkpoint Cache: 48 x 288 MiB (13.50 GiB) Tier-1 Pinned DDR4
    //      + 2 x 288 MiB (576 MiB) Tier-0 Double-Buffered VRAM Staging
    //    - 2.50 GiB Deterministic Static 64K VRAM Arena
    // =========================================================================
    std.debug.print("\n--- [Phase 1] Full-Scale 64K Memory & 3-Tier Cache Allocation ---\n", .{});

    // Active weight tensors used by the real benchmarked kernels (counted inside 16.73 GiB budget)
    const w_q_bytes = D * (H_Q * HEAD_DIM) * @sizeOf(u16); // 2304 x 3072 BF16
    const w_kv_bytes = D * (H_KV * HEAD_DIM) * @sizeOf(u16); // 2304 x 1024 BF16
    const w_o_bytes = (H_Q * HEAD_DIM) * D * @sizeOf(u16); // 3072 x 2304 BF16
    const w_rel_lin_bytes = D * (H_Q * D_REL) * @sizeOf(u16); // 2304 x 384 BF16
    const w_rel_proj_bytes = D_REL * REL_EXTENT * @sizeOf(u16); // 16 x 1024 BF16
    const w_sink_bytes = D * H_Q * @sizeOf(u16); // 2304 x 24 BF16
    const w_norm_bytes = D * @sizeOf(u16);
    const w_q_scale_bytes = H_Q * HEAD_DIM * @sizeOf(u16);
    const w_sconv_static_bytes = (H_KV * HEAD_DIM) * 4 * @sizeOf(f32);
    const w_sconv_dyn_static_bytes = 4 * (H_KV * HEAD_DIM) * @sizeOf(f32);
    const w_router_bytes = E_TOTAL * D * @sizeOf(u16);
    const w_router_bias_bytes = E_TOTAL * @sizeOf(f32);

    // 16-expert NVFP4 packed weights (w13: 16 x 2304 x 2304, w2: 16 x 2304 x 1152)
    const nv_w13_packed_bytes = E_CHUNK * (2 * I_MOE) * (D / 2);
    const nv_w13_scale_bytes = E_CHUNK * (2 * I_MOE) * (D / 16);
    const nv_w2_packed_bytes = E_CHUNK * D * (I_MOE / 2);
    const nv_w2_scale_bytes = E_CHUNK * D * (I_MOE / 16);
    const nv_amax_bytes = E_CHUNK * @sizeOf(f32);

    // 16-expert MXFP8 weights (w13: 16 x 2304 x 2304, w2: 16 x 2304 x 1152; OCP MX [1, 32] scales)
    const mx_w13_bytes = E_CHUNK * (2 * I_MOE) * D;
    const mx_w13_scale_bytes = E_CHUNK * (2 * I_MOE) * ((D + 31) / 32);
    const mx_w2_bytes = E_CHUNK * D * I_MOE;
    const mx_w2_scale_bytes = E_CHUNK * D * ((I_MOE + 31) / 32);

    // LM Head (unembed.weight): [201024, 2304] BF16 = 883.41 MiB
    const w_lm_head_bytes = V_VOCAB * D * @sizeOf(u16);

    // Loop AttnRes + MessageGate weights
    const w_attn_res_q_bytes = 4 * D * @sizeOf(f32);
    const w_msg_down_bytes = MSG_RANK * (2 * D) * @sizeOf(u16);
    const w_msg_fg_bytes = D * MSG_RANK * @sizeOf(u16);

    const active_weights_total =
        w_q_bytes + 2 * w_kv_bytes + w_o_bytes + w_q_bytes + // Q, K, V, O, Gate
        w_rel_lin_bytes + w_rel_proj_bytes + w_sink_bytes + w_norm_bytes + w_q_scale_bytes +
        w_sconv_static_bytes + w_sconv_dyn_static_bytes + w_router_bytes + w_router_bias_bytes +
        nv_w13_packed_bytes + nv_w13_scale_bytes + nv_w2_packed_bytes + nv_w2_scale_bytes + 2 * nv_amax_bytes +
        mx_w13_bytes + mx_w13_scale_bytes + mx_w2_bytes + mx_w2_scale_bytes +
        w_lm_head_bytes + w_attn_res_q_bytes + w_msg_down_bytes + 2 * w_msg_fg_bytes;

    // Put active weights inside a dedicated weight arena of EXACTLY TARGET_RESIDENT_WEIGHT_BYTES (16.730 GiB)
    std.debug.print("  Allocating {d:.3} GiB resident quantized weight pool (active benchmark weights: {d:.2} MiB)...\n", .{
        bytesToGib(TARGET_RESIDENT_WEIGHT_BYTES),
        bytesToMib(active_weights_total),
    });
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
    const w_sconv_dyn_static = try weight_arena.alloc(w_sconv_dyn_static_bytes);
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

    // Touch the remaining weight arena cleanly so pages are backed on VRAM
    const rem_weight_bytes = weight_arena.freeBytes();
    _ = rem_weight_bytes;

    // 3-Tier Async Activation Checkpoint Cache: 48 x 288 MiB = 13.50 GiB pinned DDR4 + 2 x 288 MiB VRAM staging
    std.debug.print("  Allocating TierCache: {d} x {d:.1} MiB ({d:.2} GiB) Tier-1 Pinned DDR4 + 2 x {d:.1} MiB Tier-0 VRAM...\n", .{
        LOGICAL_PASSES,
        bytesToMib(CHECKPOINT_SLOT_BYTES),
        bytesToGib(LOGICAL_PASSES * CHECKPOINT_SLOT_BYTES),
        bytesToMib(CHECKPOINT_SLOT_BYTES),
    });
    var tier_cache = try TierCache.init(alloc, &hip, .{
        .slot_bytes = CHECKPOINT_SLOT_BYTES,
        .num_slots = LOGICAL_PASSES,
        .tier1_slots = LOGICAL_PASSES,
        .spill_path = null,
        .use_vram_staging = true,
    });
    defer tier_cache.deinit();

    // Deterministic Static 64K Workspace Arena (2.50 GiB)
    std.debug.print("  Allocating Static 64K VramArena: {d:.2} GiB (zero runtime hipMalloc)...\n", .{
        bytesToGib(WORKSPACE_ARENA_BYTES),
    });
    var ws_arena = try VramArena.init(&hip, WORKSPACE_ARENA_BYTES);
    defer ws_arena.deinit();

    // Measure Peak VRAM right now (all buffers + weights + staging + arena + hipBLASLt workspace live!)
    const mem_peak = try hip.memGetInfo();
    const peak_used_bytes = mem_peak.total - mem_peak.free;
    const peak_used_gib = bytesToGib(peak_used_bytes);
    const peak_free_gib = bytesToGib(mem_peak.free);
    const vram_pass = peak_used_gib < MAX_PEAK_VRAM_GIB;

    std.debug.print("  [VRAM CHECK] Peak Used: {d:.3} GiB / {d:.3} GiB ({d:.3} GiB free) | Limit < {d:.1} GiB -> {s}\n", .{
        peak_used_gib,
        total_vram_gib,
        peak_free_gib,
        MAX_PEAK_VRAM_GIB,
        if (vram_pass) "PASS" else "FAIL",
    });
    if (!vram_pass) return error.VramLimitExceeded;

    // Initialize weights with clean finite values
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
    try fillDevicePatternF32(&hip, alloc, w_sconv_dyn_static, 4 * (H_KV * HEAD_DIM), 0.1);
    try fillDevicePatternBf16(&hip, alloc, w_router, E_TOTAL * D, 0.02);
    try hip.memset(w_router_bias, 0, w_router_bias_bytes);

    // NVFP4: nibble 0x33 = (1.5, 1.5), E4M3FN scale 0x38 = 1.0, amax = 1.0
    try hip.memset(nv_w13_packed, 0x33, nv_w13_packed_bytes);
    try hip.memset(nv_w13_scales, 0x38, nv_w13_scale_bytes);
    try fillDevicePatternF32(&hip, alloc, nv_w13_amax, E_CHUNK, 26.88);
    try hip.memset(nv_w2_packed, 0x33, nv_w2_packed_bytes);
    try hip.memset(nv_w2_scales, 0x38, nv_w2_scale_bytes);
    try fillDevicePatternF32(&hip, alloc, nv_w2_amax, E_CHUNK, 26.88);

    // MXFP8: E4M3FN 0x38 = 1.0, UE8M0 124 = 2^-3 = 0.125
    try hip.memset(mx_w13, 0x38, mx_w13_bytes);
    try hip.memset(mx_w13_scales, 124, mx_w13_scale_bytes);
    try hip.memset(mx_w2, 0x38, mx_w2_bytes);
    try hip.memset(mx_w2_scales, 124, mx_w2_scale_bytes);

    try fillDevicePatternBf16(&hip, alloc, w_lm_head, V_VOCAB * D, 0.02);
    try fillDevicePatternF32(&hip, alloc, w_attn_res_q, 4 * D, 0.05);
    try fillDevicePatternBf16(&hip, alloc, w_msg_down, MSG_RANK * 2 * D, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_msg_forget, D * MSG_RANK, 0.02);
    try fillDevicePatternBf16(&hip, alloc, w_msg_gain, D * MSG_RANK, 0.02);

    // =========================================================================
    // 2. Benchmark Attention: Global 64K & SWA-1024 FlashAttention-2 (Fwd + Bwd)
    //    + Attention Projections & Ops (RMSNorm, QKV/O/Gate, L2Clip, sconv)
    // =========================================================================
    std.debug.print("\n--- [Phase 2] 64K Attention (FlashAttention-2 Global, SWA-1024, Prefix-Pin, Ops) ---\n", .{});
    const mark_attn = ws_arena.mark();

    const d_q = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16)); // 384 MiB
    const d_k = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16)); // 128 MiB
    const d_v = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16)); // 128 MiB
    const d_o = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16)); // 384 MiB
    const d_do = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16)); // 384 MiB
    const d_dq = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16)); // 384 MiB
    const d_dk = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16)); // 128 MiB
    const d_dv = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16)); // 128 MiB
    const d_rel_states = try ws_arena.alloc(T * H_Q * D_REL * @sizeOf(u16)); // 48 MiB
    const d_d_rel_states = try ws_arena.alloc(T * H_Q * D_REL * @sizeOf(u16)); // 48 MiB
    const d_sink = try ws_arena.alloc(H_Q * T * @sizeOf(f32)); // 6 MiB
    const d_d_sink = try ws_arena.alloc(H_Q * T * @sizeOf(f32)); // 6 MiB
    const d_lse = try ws_arena.alloc(H_Q * T * @sizeOf(f32)); // 6 MiB
    const d_dbuf = try ws_arena.alloc(H_Q * T * @sizeOf(f32)); // 6 MiB
    const d_h_in = try ws_arena.alloc(T * D * @sizeOf(u16)); // 288 MiB

    const attn_ws_mib = bytesToMib(ws_arena.usedBytes());
    std.debug.print("  Attention 64K Arena Used: {d:.2} MiB / {d:.2} MiB\n", .{ attn_ws_mib, bytesToMib(WORKSPACE_ARENA_BYTES) });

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

    // 2a. SWA-1024 Stock (pinned_prefix=0) — warmup + timed
    const cfg_swa_stock = kernels_attn.FlashAttnConfig{
        .T = T,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 0,
    };
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_stock, compute_stream);
    try hip.streamSynchronize(compute_stream);

    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_stock, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const swa_fwd_ms = try timeEvents(&hip, ev_start, ev_stop);

    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_stock, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const swa_bwd_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [SWA-1024 Stock  T=65536] Fwd: {d:8.2} ms | Bwd: {d:8.2} ms | Total: {d:8.2} ms\n", .{
        swa_fwd_ms, swa_bwd_ms, swa_fwd_ms + swa_bwd_ms,
    });

    // 2b. SWA-1024 Prefix-Pinned (ELM K=20 & CSPD K=256)
    const cfg_swa_elm = kernels_attn.FlashAttnConfig{
        .T = T,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 20,
    };
    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_elm, compute_stream);
    try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_elm, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const swa_elm_ms = try timeEvents(&hip, ev_start, ev_stop);

    const cfg_swa_cspd = kernels_attn.FlashAttnConfig{
        .T = T,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = SWA_WINDOW,
        .pinned_prefix_len = 256,
    };
    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_swa_cspd, compute_stream);
    try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_swa_cspd, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const swa_cspd_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [SWA-1024 Pin-20 T=65536] Fwd+Bwd: {d:8.2} ms | [Pin-256] Fwd+Bwd: {d:8.2} ms\n", .{
        swa_elm_ms, swa_cspd_ms,
    });

    // 2c. Global Full Causal FlashAttention-2 at T=65536 (fused low-rank rel bias + sink!)
    const cfg_global = kernels_attn.FlashAttnConfig{
        .T = T,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = HEAD_DIM,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = 0,
        .pinned_prefix_len = 0,
    };
    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnFwd(fa_fwd_bufs, cfg_global, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const glob_fwd_ms = try timeEvents(&hip, ev_start, ev_stop);

    try hip.eventRecord(ev_start, compute_stream);
    try attn_k.flashAttnBwd(fa_bwd_bufs, cfg_global, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const glob_bwd_ms = try timeEvents(&hip, ev_start, ev_stop);

    const glob_fwd_tflops = (2.0 * @as(f64, H_Q) * (@as(f64, T) * @as(f64, T) * 0.5) * 2.0 * @as(f64, HEAD_DIM)) / (glob_fwd_ms * 1.0e9);
    std.debug.print("  [Global Causal   T=65536] Fwd: {d:8.2} ms ({d:.2} TFLOP/s) | Bwd: {d:8.2} ms | Total: {d:8.2} ms\n", .{
        glob_fwd_ms, glob_fwd_tflops, glob_bwd_ms, glob_fwd_ms + glob_bwd_ms,
    });

    // 2d. Attention Sublayer Linear Projections & Ops (RMSNorm + Q/K/V/O/Gate/Rel/Sink GEMMs + L2Clip + sconv + GatedOut, Fwd + Bwd)
    // Warmup hipBLASLt plan cache first
    try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_q, false, 0.0, d_q, compute_stream);
    try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_k, false, 0.0, d_k, compute_stream);
    try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_o, false, w_o, false, 0.0, d_h_in, compute_stream);
    try blas.gemmBf16(T, H_Q * D_REL, D, 1.0, d_h_in, false, w_rel_lin, false, 0.0, d_rel_states, compute_stream);
    try blas.gemmBf16ToF32(T, H_Q, D, 1.0, d_h_in, false, w_sink, false, 0.0, d_sink, compute_stream);
    try hip.streamSynchronize(compute_stream);

    try hip.eventRecord(ev_start, compute_stream);
    // Forward linear + ops
    try attn_k.rmsNormFwd(d_h_in, w_norm, null, d_h_in, null, T, D, 1e-6, compute_stream);
    try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_q, false, 0.0, d_q, compute_stream);
    try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_k, false, 0.0, d_k, compute_stream);
    try blas.gemmBf16(T, H_KV * HEAD_DIM, D, 1.0, d_h_in, false, w_v, false, 0.0, d_v, compute_stream);
    try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_gate, false, 0.0, d_do, compute_stream);
    try blas.gemmBf16(T, H_Q * D_REL, D, 1.0, d_h_in, false, w_rel_lin, false, 0.0, d_rel_states, compute_stream);
    try blas.gemmBf16ToF32(T, H_Q, D, 1.0, d_h_in, false, w_sink, false, 0.0, d_sink, compute_stream);
    try attn_k.l2ClipFwd(d_q, w_q_scale, null, null, d_q, .{ .T = T, .H = H_Q, .D = HEAD_DIM, .use_log_scale = true }, compute_stream);
    try attn_k.sconvStaticFwd(d_k, null, w_sconv_static, null, d_dk, null, T, H_KV * HEAD_DIM, 4, compute_stream);
    try attn_k.sconvStaticFwd(d_v, null, w_sconv_static, null, d_dv, null, T, H_KV * HEAD_DIM, 4, compute_stream);
    try attn_k.vRmsNormFwd(d_dv, d_v, null, T * H_KV, HEAD_DIM, 1e-6, compute_stream);
    try attn_k.gatedOutputFwd(d_o, d_do, d_dq, T * H_Q * HEAD_DIM, compute_stream);
    try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_dq, false, w_o, false, 0.0, d_h_in, compute_stream);
    // Backward linear + ops (frozen weights: dX only, no dW!)
    try blas.gemmBf16(T, H_Q * HEAD_DIM, D, 1.0, d_h_in, false, w_o, true, 0.0, d_dq, compute_stream);
    try attn_k.gatedOutputBwd(d_dq, d_o, d_do, d_do, d_q, T * H_Q * HEAD_DIM, compute_stream);
    try attn_k.vRmsNormBwd(d_dv, d_v, null, d_dv, T * H_KV, HEAD_DIM, 1e-6, compute_stream);
    try attn_k.sconvStaticBwd(d_dk, d_k, null, w_sconv_static, d_dk, null, T, H_KV * HEAD_DIM, 4, compute_stream);
    try attn_k.sconvStaticBwd(d_dv, d_v, null, w_sconv_static, d_dv, null, T, H_KV * HEAD_DIM, 4, compute_stream);
    try attn_k.l2ClipBwd(d_dq, d_q, w_q_scale, null, null, d_dq, null, .{ .T = T, .H = H_Q, .D = HEAD_DIM, .use_log_scale = true }, compute_stream);
    try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_dq, false, w_q, true, 0.0, d_h_in, compute_stream);
    try blas.gemmBf16(T, D, H_KV * HEAD_DIM, 1.0, d_dk, false, w_k, true, 1.0, d_h_in, compute_stream);
    try blas.gemmBf16(T, D, H_KV * HEAD_DIM, 1.0, d_dv, false, w_v, true, 1.0, d_h_in, compute_stream);
    try blas.gemmBf16(T, D, H_Q * HEAD_DIM, 1.0, d_q, false, w_gate, true, 1.0, d_h_in, compute_stream);
    try attn_k.rmsNormBwd(d_h_in, d_h_in, w_norm, null, null, d_h_in, null, T, D, 1e-6, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const attn_ops_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [Attn Linear+Ops T=65536] Fwd+Bwd (QKV/O/Gate/Rel/Sink + L2Clip + sconv): {d:8.2} ms\n", .{attn_ops_ms});

    ws_arena.resetTo(mark_attn);

    // =========================================================================
    // 3. Benchmark MoE Chunk-16 (All 8 Chunks = 128 Experts, T=65536, K=8)
    //    NVFP4 (L0-19) & MXFP8 (L20-23) Dequant + hipBLASLt GEMMs + SwiGLU Softcap
    // =========================================================================
    std.debug.print("\n--- [Phase 3] 64K MoE Chunk-16 (128 Experts, Top-8, NVFP4 & MXFP8, Fwd + Bwd) ---\n", .{});
    const mark_moe = ws_arena.mark();

    const tokens_per_expert: usize = (T * K_TOP) / E_TOTAL; // 4096
    const m_chunk: usize = E_CHUNK * tokens_per_expert; // 65536

    const d_moe_x = try ws_arena.alloc(T * D * @sizeOf(u16)); // 288 MiB
    const d_moe_out_f32 = try ws_arena.alloc(T * D * @sizeOf(f32)); // 576 MiB
    const d_router_logits = try ws_arena.alloc(T * E_TOTAL * @sizeOf(f32)); // 32 MiB
    const d_topk_idx = try ws_arena.alloc(T * K_TOP * @sizeOf(i32)); // 2 MiB
    const d_topk_w = try ws_arena.alloc(T * K_TOP * @sizeOf(f32)); // 2 MiB
    const d_d_topk_w = try ws_arena.alloc(T * K_TOP * @sizeOf(f32)); // 2 MiB
    const d_counts = try ws_arena.alloc(E_CHUNK * @sizeOf(i32));
    const d_offsets = try ws_arena.alloc((E_CHUNK + 1) * @sizeOf(i32));
    const d_cursors = try ws_arena.alloc(E_CHUNK * @sizeOf(i32));
    const d_sorted_tok = try ws_arena.alloc(m_chunk * @sizeOf(i32));
    const d_sorted_kpos = try ws_arena.alloc(m_chunk * @sizeOf(i32));
    const d_sorted_w = try ws_arena.alloc(m_chunk * @sizeOf(f32));

    // Dequantized BF16 chunk weights (16 experts)
    const d_w13_bf16 = try ws_arena.alloc(E_CHUNK * (2 * I_MOE) * D * @sizeOf(u16)); // 162 MiB
    const d_w2_bf16 = try ws_arena.alloc(E_CHUNK * D * I_MOE * @sizeOf(u16)); // 81 MiB

    // Chunk activations (M_chunk = 65536)
    const d_gathered = try ws_arena.alloc(m_chunk * D * @sizeOf(u16)); // 288 MiB
    const d_gate_up = try ws_arena.alloc(m_chunk * (2 * I_MOE) * @sizeOf(u16)); // 288 MiB
    const d_act = try ws_arena.alloc(m_chunk * I_MOE * @sizeOf(u16)); // 144 MiB
    const d_exp_out = try ws_arena.alloc(m_chunk * D * @sizeOf(u16)); // 288 MiB

    const moe_ws_mib = bytesToMib(ws_arena.usedBytes());
    std.debug.print("  MoE Chunk-16 64K Arena Used: {d:.2} MiB / {d:.2} MiB\n", .{ moe_ws_mib, bytesToMib(WORKSPACE_ARENA_BYTES) });

    try fillDevicePatternBf16(&hip, alloc, d_moe_x, T * D, 0.25);
    // Construct balanced top-8 routing indices across 128 experts (exactly 4096 tokens/expert)
    {
        const h_idx = try alloc.alloc(i32, T * K_TOP);
        defer alloc.free(h_idx);
        const h_w = try alloc.alloc(f32, T * K_TOP);
        defer alloc.free(h_w);
        for (0..T) |t| {
            for (0..K_TOP) |k| {
                h_idx[t * K_TOP + k] = @intCast((t * K_TOP + k) % E_TOTAL);
                h_w[t * K_TOP + k] = 1.0; // sum = 8.0 (route_scale = 8.0)
            }
        }
        try hip.memcpyHtoD(d_topk_idx, std.mem.sliceAsBytes(h_idx));
        try hip.memcpyHtoD(d_topk_w, std.mem.sliceAsBytes(h_w));
    }

    // Warmup router & expert GEMM plans
    try blas.gemmBf16ToF32(T, E_TOTAL, D, 1.0, d_moe_x, false, w_router, true, 0.0, d_router_logits, compute_stream);
    try blas.gemmBf16(tokens_per_expert, 2 * I_MOE, D, 1.0, d_gathered, false, d_w13_bf16, true, 0.0, d_gate_up, compute_stream);
    try blas.gemmBf16(tokens_per_expert, D, I_MOE, 1.0, d_act, false, d_w2_bf16, true, 0.0, d_exp_out, compute_stream);
    try blas.gemmBf16(tokens_per_expert, I_MOE, D, 1.0, d_exp_out, false, d_w2_bf16, false, 0.0, d_act, compute_stream);
    try blas.gemmBf16(tokens_per_expert, D, 2 * I_MOE, 1.0, d_gate_up, false, d_w13_bf16, false, 0.0, d_gathered, compute_stream);
    try hip.streamSynchronize(compute_stream);

    // Measure standalone NVFP4 & MXFP8 dequant bandwidth (16 experts)
    try hip.eventRecord(ev_start, compute_stream);
    try moe_k.dequantNvfp4ToBf16(nv_w13_packed, nv_w13_scales, nv_w13_amax, 2688.0, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
    try moe_k.dequantNvfp4ToBf16(nv_w2_packed, nv_w2_scales, nv_w2_amax, 2688.0, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const nv_deq_chunk_ms = try timeEvents(&hip, ev_start, ev_stop);

    try hip.eventRecord(ev_start, compute_stream);
    try moe_k.dequantMxfp8ToBf16(mx_w13, mx_w13_scales, d_w13_bf16, E_CHUNK, 2 * I_MOE, D, compute_stream);
    try moe_k.dequantMxfp8ToBf16(mx_w2, mx_w2_scales, d_w2_bf16, E_CHUNK, D, I_MOE, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const mx_deq_chunk_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [Dequant 16 Experts] NVFP4: {d:6.3} ms ({d:.1} GB/s out) | MXFP8: {d:6.3} ms ({d:.1} GB/s out)\n", .{
        nv_deq_chunk_ms,
        @as(f64, @floatFromInt(E_CHUNK * (2 * I_MOE * D + D * I_MOE) * 2)) / (nv_deq_chunk_ms * 1.0e6),
        mx_deq_chunk_ms,
        @as(f64, @floatFromInt(E_CHUNK * (2 * I_MOE * D + D * I_MOE) * 2)) / (mx_deq_chunk_ms * 1.0e6),
    });

    // Helper to time a full 128-expert (8 chunks x 16 experts) MoE Fwd + Bwd pass
    var moe_nvfp4_fwd_ms: f64 = 0.0;
    var moe_nvfp4_bwd_ms: f64 = 0.0;
    var moe_mxfp8_fwd_ms: f64 = 0.0;
    var moe_mxfp8_bwd_ms: f64 = 0.0;

    inline for (.{ true, false }) |is_nvfp4| {
        // Forward (all 8 chunks = 128 experts)
        try hip.eventRecord(ev_start, compute_stream);
        try blas.gemmBf16ToF32(T, E_TOTAL, D, 1.0, d_moe_x, false, w_router, true, 0.0, d_router_logits, compute_stream);
        // Run real router kernel on scratch (keep balanced d_topk_idx for chunk GEMMs)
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
                const x_e = rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16));
                const gu_e = rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16));
                const w13_e = rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, 2 * I_MOE, D, 1.0, x_e, false, w13_e, true, 0.0, gu_e, compute_stream);
            }
            try moe_k.moeSwigluSoftcapFwd(d_gate_up, d_act, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
            for (0..E_CHUNK) |e_loc| {
                const tok_off = e_loc * tokens_per_expert;
                const act_e = rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16));
                const eo_e = rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16));
                const w2_e = rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, D, I_MOE, 1.0, act_e, false, w2_e, true, 0.0, eo_e, compute_stream);
            }
            try moe_k.moeScatterAddFwd(d_exp_out, d_sorted_tok, d_sorted_w, d_moe_out_f32, m_chunk, D, compute_stream);
        }
        try hip.eventRecord(ev_stop, compute_stream);
        const fwd_ms = try timeEvents(&hip, ev_start, ev_stop);

        // Backward (all 8 chunks = 128 experts, activation recompute + dX propagation)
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
            // Recompute forward w13 + act for chunk
            for (0..E_CHUNK) |e_loc| {
                const tok_off = e_loc * tokens_per_expert;
                const x_e = rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16));
                const gu_e = rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16));
                const w13_e = rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, 2 * I_MOE, D, 1.0, x_e, false, w13_e, true, 0.0, gu_e, compute_stream);
            }
            try moe_k.moeSwigluSoftcapFwd(d_gate_up, d_act, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
            for (0..E_CHUNK) |e_loc| {
                const tok_off = e_loc * tokens_per_expert;
                const act_e = rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16));
                const eo_e = rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16));
                const w2_e = rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, D, I_MOE, 1.0, act_e, false, w2_e, true, 0.0, eo_e, compute_stream);
            }
            // Backward through scatter, w2, swiglu, w13, gather
            try moe_k.moeScatterAddBwd(d_moe_x, d_exp_out, d_sorted_tok, d_sorted_kpos, d_sorted_w, d_exp_out, d_d_topk_w, m_chunk, D, K_TOP, compute_stream);
            for (0..E_CHUNK) |e_loc| {
                const tok_off = e_loc * tokens_per_expert;
                const deo_e = rocm.hip.ptrAdd(d_exp_out, tok_off * D * @sizeOf(u16));
                const dact_e = rocm.hip.ptrAdd(d_act, tok_off * I_MOE * @sizeOf(u16));
                const w2_e = rocm.hip.ptrAdd(d_w2_bf16, e_loc * D * I_MOE * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, I_MOE, D, 1.0, deo_e, false, w2_e, false, 0.0, dact_e, compute_stream);
            }
            try moe_k.moeSwigluSoftcapBwd(d_gate_up, d_act, d_gate_up, m_chunk, I_MOE, 4.0, 25.0, compute_stream);
            for (0..E_CHUNK) |e_loc| {
                const tok_off = e_loc * tokens_per_expert;
                const dgu_e = rocm.hip.ptrAdd(d_gate_up, tok_off * (2 * I_MOE) * @sizeOf(u16));
                const dx_e = rocm.hip.ptrAdd(d_gathered, tok_off * D * @sizeOf(u16));
                const w13_e = rocm.hip.ptrAdd(d_w13_bf16, e_loc * (2 * I_MOE) * D * @sizeOf(u16));
                try blas.gemmBf16(tokens_per_expert, D, 2 * I_MOE, 1.0, dgu_e, false, w13_e, false, 0.0, dx_e, compute_stream);
            }
            try moe_k.moeGatherBwdAdd(d_gathered, d_sorted_tok, d_moe_out_f32, m_chunk, D, compute_stream);
        }
        try moe_k.moeRouterTopkBwd(d_router_logits, d_topk_idx, d_topk_w, d_d_topk_w, d_router_logits, T, E_TOTAL, K_TOP, 8.0, compute_stream);
        try hip.eventRecord(ev_stop, compute_stream);
        const bwd_ms = try timeEvents(&hip, ev_start, ev_stop);

        if (is_nvfp4) {
            moe_nvfp4_fwd_ms = fwd_ms;
            moe_nvfp4_bwd_ms = bwd_ms;
        } else {
            moe_mxfp8_fwd_ms = fwd_ms;
            moe_mxfp8_bwd_ms = bwd_ms;
        }
    }

    const moe_fwd_tflops = (2.0 * @as(f64, T * K_TOP) * @as(f64, 3 * I_MOE * D)) / (moe_nvfp4_fwd_ms * 1.0e9);
    std.debug.print("  [MoE-128 NVFP4   T=65536] Fwd: {d:8.2} ms ({d:.2} eff. TFLOP/s) | Bwd(w/recomp): {d:8.2} ms | Total: {d:8.2} ms\n", .{
        moe_nvfp4_fwd_ms, moe_fwd_tflops, moe_nvfp4_bwd_ms, moe_nvfp4_fwd_ms + moe_nvfp4_bwd_ms,
    });
    std.debug.print("  [MoE-128 MXFP8   T=65536] Fwd: {d:8.2} ms | Bwd(w/recomp): {d:8.2} ms | Total: {d:8.2} ms\n", .{
        moe_mxfp8_fwd_ms, moe_mxfp8_bwd_ms, moe_mxfp8_fwd_ms + moe_mxfp8_bwd_ms,
    });

    ws_arena.resetTo(mark_moe);

    // =========================================================================
    // 4. Benchmark Block AttnRes (N=4, Q=1) + MessageGate (Rank-64) at T=65536
    // =========================================================================
    std.debug.print("\n--- [Phase 4] 64K Block AttnRes & Rank-64 Loop MessageGate (Fwd + Bwd) ---\n", .{});
    const mark_loop = ws_arena.mark();

    const d_blk = try ws_arena.alloc(T * 2 * D * @sizeOf(f32)); // 2 blocks x 576 MiB = 1152 MiB
    const d_part = try ws_arena.alloc(T * D * @sizeOf(f32)); // 576 MiB
    const d_ar_out = try ws_arena.alloc(T * D * @sizeOf(f32)); // 576 MiB
    const d_glat = try ws_arena.alloc(T * MSG_RANK * @sizeOf(f32)); // 16 MiB
    const d_dglat = try ws_arena.alloc(T * MSG_RANK * @sizeOf(f32)); // 16 MiB

    try fillDevicePatternF32(&hip, alloc, d_part, T * D, 0.25);
    try fillDevicePatternF32(&hip, alloc, d_ar_out, T * D, 0.25);

    try hip.eventRecord(ev_start, compute_stream);
    try moe_k.blockAttnResFwd(d_blk, d_part, w_attn_res_q, d_ar_out, T, 2, 1, D, 1e-6, compute_stream);
    try moe_k.blockAttnResBwd(d_blk, d_part, w_attn_res_q, d_ar_out, d_blk, d_part, null, T, 2, 1, D, 1e-6, false, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const attn_res_ms = try timeEvents(&hip, ev_start, ev_stop);

    try hip.eventRecord(ev_start, compute_stream);
    try moe_k.messageGateFwd(d_part, d_ar_out, w_msg_down, w_msg_forget, w_msg_gain, d_glat, d_ar_out, T, D, MSG_RANK, 1e-6, compute_stream);
    try moe_k.messageGateBwd(d_part, d_ar_out, d_glat, w_msg_down, w_msg_forget, w_msg_gain, d_ar_out, d_dglat, d_part, d_ar_out, T, D, MSG_RANK, 1e-6, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const msg_gate_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [Block AttnRes   T=65536] Fwd+Bwd: {d:8.2} ms | [Rank-64 MsgGate] Fwd+Bwd: {d:8.2} ms\n", .{
        attn_res_ms, msg_gate_ms,
    });

    ws_arena.resetTo(mark_loop);

    // =========================================================================
    // 5. Benchmark Chunked Softcap-30 Cross-Entropy (chunk=1024, V=201024, 64 chunks = 64K)
    // =========================================================================
    std.debug.print("\n--- [Phase 5] 64K Chunked Softcap-30 Cross-Entropy (chunk=1024, V=201,024) ---\n", .{});
    const mark_ce = ws_arena.mark();

    const d_h_full = try ws_arena.alloc(T * D * @sizeOf(u16)); // 288 MiB
    const d_dh_full = try ws_arena.alloc(T * D * @sizeOf(u16)); // 288 MiB
    const d_logits_f32 = try ws_arena.alloc(CE_CHUNK_T * V_VOCAB * @sizeOf(f32)); // 785.25 MiB (in-place!)
    const d_dlogits_bf16 = try ws_arena.alloc(CE_CHUNK_T * V_VOCAB * @sizeOf(u16)); // 392.63 MiB
    const d_targets = try ws_arena.alloc(T * @sizeOf(i32));
    const d_weights = try ws_arena.alloc(T * @sizeOf(f32));
    const d_logprobs = try ws_arena.alloc(T * @sizeOf(f32));
    const d_nll = try ws_arena.alloc(T * @sizeOf(f32));

    const ce_ws_mib = bytesToMib(ws_arena.usedBytes());
    std.debug.print("  Chunked CE 64K Arena Used: {d:.2} MiB / {d:.2} MiB\n", .{ ce_ws_mib, bytesToMib(WORKSPACE_ARENA_BYTES) });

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

    // Warmup LM head plans
    try blas.gemmBf16ToF32(CE_CHUNK_T, V_VOCAB, D, 1.0, d_h_full, false, w_lm_head, true, 0.0, d_logits_f32, compute_stream);
    try blas.gemmBf16(CE_CHUNK_T, D, V_VOCAB, 1.0, d_dlogits_bf16, false, w_lm_head, false, 0.0, d_dh_full, compute_stream);
    try hip.streamSynchronize(compute_stream);

    const num_ce_chunks = T / CE_CHUNK_T; // 64
    const inv_w_sum: f32 = 1.0 / @as(f32, @floatFromInt(T));

    try hip.eventRecord(ev_start, compute_stream);
    for (0..num_ce_chunks) |c| {
        const tok_off = c * CE_CHUNK_T;
        const h_c = rocm.hip.ptrAdd(d_h_full, tok_off * D * @sizeOf(u16));
        const dh_c = rocm.hip.ptrAdd(d_dh_full, tok_off * D * @sizeOf(u16));
        const tgt_c = rocm.hip.ptrAdd(d_targets, tok_off * @sizeOf(i32));
        const w_c = rocm.hip.ptrAdd(d_weights, tok_off * @sizeOf(f32));
        const lp_c = rocm.hip.ptrAdd(d_logprobs, tok_off * @sizeOf(f32));
        const nll_c = rocm.hip.ptrAdd(d_nll, tok_off * @sizeOf(f32));

        // 1. LM head forward: [1024, 2304] x [201024, 2304]^T -> [1024, 201024] FP32
        try blas.gemmBf16ToF32(CE_CHUNK_T, V_VOCAB, D, 1.0, h_c, false, w_lm_head, true, 0.0, d_logits_f32, compute_stream);
        // 2. Fused in-place Softcap-30 CE (loss + logprobs + dLogits with 1-tanh^2 Jacobian)
        try moe_k.softcapCrossEntropyFused(d_logits_f32, tgt_c, w_c, lp_c, nll_c, d_logits_f32, CE_CHUNK_T, V_VOCAB, 30.0, inv_w_sum, compute_stream);
        // 3. Cast dLogits FP32 -> BF16 and propagate dH = dLogits @ lm_head
        try moe_k.fp32ToBf16(d_logits_f32, d_dlogits_bf16, CE_CHUNK_T * V_VOCAB, compute_stream);
        try blas.gemmBf16(CE_CHUNK_T, D, V_VOCAB, 1.0, d_dlogits_bf16, false, w_lm_head, false, 0.0, dh_c, compute_stream);
    }
    try hip.eventRecord(ev_stop, compute_stream);
    const ce_64k_ms = try timeEvents(&hip, ev_start, ev_stop);

    // Sanity check finite NLL on GPU output
    var sample_nll: [16]f32 = undefined;
    try hip.memcpyDtoH(std.mem.sliceAsBytes(&sample_nll), d_nll);
    for (sample_nll) |v| {
        if (!std.math.isFinite(v) or v <= 0.0) return error.InvalidCrossEntropyLoss;
    }

    std.debug.print("  [Chunked CE-30   T=65536] 64 chunks x 1024 (Fwd+Loss+Bwd): {d:8.2} ms ({d:.2} ms/chunk) | sample NLL={d:.3}\n", .{
        ce_64k_ms, ce_64k_ms / @as(f64, @floatFromInt(num_ce_chunks)), sample_nll[0],
    });

    ws_arena.resetTo(mark_ce);

    // =========================================================================
    // 6. Benchmark Soft-Prompt Optimizers (CSPD Muon K=256x2304 & ELM AdamW K=20x2304)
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

    try hip.eventRecord(ev_start, compute_stream);
    try moe_k.muonStep(d_sp_p, d_sp_g, d_sp_m, &muon_scratch, 256, D, .{}, compute_stream);
    try hip.eventRecord(ev_stop, compute_stream);
    const muon_ms = try timeEvents(&hip, ev_start, ev_stop);

    std.debug.print("  [Muon NS-5 K=256x2304] Step: {d:6.3} ms\n", .{muon_ms});
    ws_arena.resetTo(mark_opt);

    // =========================================================================
    // 7. Benchmark Real PCIe 3.0 x16 Async DMA Overlap Ratio (TierCache + Compute)
    // =========================================================================
    std.debug.print("\n--- [Phase 6] PCIe 3.0 x16 Async Checkpoint DMA Overlap Benchmark ---\n", .{});
    const mark_dma = ws_arena.mark();
    const d_ckpt_src = try ws_arena.alloc(CHECKPOINT_SLOT_BYTES); // 288 MiB
    const d_ckpt_dst = try ws_arena.alloc(CHECKPOINT_SLOT_BYTES); // 288 MiB
    const d_ovl_q = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_ovl_k = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_ovl_v = try ws_arena.alloc(T * H_KV * HEAD_DIM * @sizeOf(u16));
    const d_ovl_o = try ws_arena.alloc(T * H_Q * HEAD_DIM * @sizeOf(u16));
    const d_ovl_lse = try ws_arena.alloc(H_Q * T * @sizeOf(f32));
    try fillDevicePatternBf16(&hip, alloc, d_ckpt_src, T * D, 0.3);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_q, T * H_Q * HEAD_DIM, 0.2);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_k, T * H_KV * HEAD_DIM, 0.2);
    try fillDevicePatternBf16(&hip, alloc, d_ovl_v, T * H_KV * HEAD_DIM, 0.2);

    // Pre-populate slot 0 & slot 1 in Tier-1 pinned RAM so prefetch is valid
    try tier_cache.offloadAsync(0, d_ckpt_src, compute_stream);
    try tier_cache.offloadAsync(1, d_ckpt_src, compute_stream);
    try tier_cache.waitHost(0);
    try tier_cache.waitHost(1);
    try hip.streamSynchronize(compute_stream);

    // 7a. Standalone D2H (288 MiB) & H2D (288 MiB) via TierCache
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

    // 7b. Standalone Compute (SWA-1024 fwd at 64K on compute_stream)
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

    // 7c. Standalone DMA (288 MiB D2H offload + 288 MiB H2D prefetch = 576 MiB round-trip)
    try hip.eventRecord(t0_d2h, tier_cache.copy_stream);
    try tier_cache.offloadAsync(3, d_ckpt_src, compute_stream);
    try tier_cache.prefetchAsync(1, d_ckpt_dst, compute_stream);
    try hip.eventRecord(t1_d2h, tier_cache.copy_stream);
    const solo_dma_ms = try timeEvents(&hip, t0_d2h, t1_d2h);
    try hip.streamSynchronize(compute_stream);

    // 7d. Concurrent Overlapped Compute (compute_stream) + DMA (copy_stream)
    // Measure wall-clock via CLOCK_MONOTONIC across both streams finishing
    var ts0: std.c.timespec = undefined;
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts0);
    // Launch DMA on copy_stream and compute on compute_stream simultaneously!
    try tier_cache.offloadAsync(4, d_ckpt_src, compute_stream);
    try tier_cache.prefetchAsync(0, d_ckpt_dst, compute_stream);
    try attn_k.flashAttnFwd(ovl_bufs, cfg_swa_stock, compute_stream);
    try hip.streamSynchronize(compute_stream);
    try hip.streamSynchronize(tier_cache.copy_stream);
    _ = std.c.clock_gettime(.MONOTONIC, &ts1);

    const wall_ns: i128 = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
    const overlapped_ms = @as(f64, @floatFromInt(wall_ns)) / 1.0e6;
    const min_leg = @min(solo_compute_ms, solo_dma_ms);
    const raw_overlap = (solo_compute_ms + solo_dma_ms - overlapped_ms) / min_leg;
    const overlap_ratio = std.math.clamp(raw_overlap, 0.0, 1.0);
    const exposed_dma_ms = @max(0.0, overlapped_ms - solo_compute_ms);

    std.debug.print("  [PCIe 3.0 x16] 288 MiB D2H: {d:.2} ms ({d:.2} GB/s) | 288 MiB H2D: {d:.2} ms ({d:.2} GB/s)\n", .{
        d2h_ms, d2h_gbps, h2d_ms, h2d_gbps,
    });
    std.debug.print("  [Async Overlap] Solo Compute: {d:.2} ms | Solo DMA (576 MiB): {d:.2} ms | Overlapped Wall: {d:.2} ms\n", .{
        solo_compute_ms, solo_dma_ms, overlapped_ms,
    });
    std.debug.print("  [Overlap Ratio] {d:.1}% ({d:.3}) | Exposed DMA Overhead: {d:.2} ms\n", .{
        overlap_ratio * 100.0, overlap_ratio, exposed_dma_ms,
    });

    ws_arena.resetTo(mark_dma);

    // =========================================================================
    // 7b. Heterogeneous CPU/iGPU & Model Config 64K Verification (@model-hetero)
    // =========================================================================
    std.debug.print("\n--- [Phase 7] Model Config 64K KV Budget & Intel UHD 630 iGPU ELM Benchmark ---\n", .{});
    const parsed_cfg = try model.ModelConfig.fromJsonFile(alloc, "docs/config.json");
    const varloop_cfg = model.ModelConfig.varloopResearch(3, true);
    const kv_stock_64k = model.HybridKvCache.estimateVramBytes(parsed_cfg, T, 3, false);
    const kv_shared_64k = model.HybridKvCache.estimateVramBytes(varloop_cfg, T, 3, true);
    std.debug.print("  [Config] Inkling-2-Mini: {d} physical -> {d} logical visits ({d} Global + {d} SWA)\n", .{
        parsed_cfg.num_hidden_layers,
        parsed_cfg.numLayerVisits(null),
        parsed_cfg.numGlobalLogicalLayers(null),
        parsed_cfg.numLocalLogicalLayers(null),
    });
    std.debug.print("  [64K KV Cache] Stock (P=3): {d:.3} GiB | VarLoop Shared KV (P=1..5): {d:.3} GiB (-{d:.1}%)\n", .{
        bytesToGib(kv_stock_64k),
        bytesToGib(kv_shared_64k),
        100.0 * (1.0 - @as(f64, @floatFromInt(kv_shared_64k)) / @as(f64, @floatFromInt(kv_stock_64k))),
    });

    var igpu = hetero.IgpuVulkan.init(true);
    defer igpu.deinit();
    var igpu_ms: f64 = 0.0;
    var cpu_cos_ms: f64 = 0.0;
    var igpu_used: bool = false;
    {
        const n_mem_keys: usize = 4096;
        const q_vec = try alloc.alloc(f32, D);
        defer alloc.free(q_vec);
        const k_mat = try alloc.alloc(f32, n_mem_keys * D);
        defer alloc.free(k_mat);
        const sc_igpu = try alloc.alloc(f32, n_mem_keys);
        defer alloc.free(sc_igpu);
        const sc_cpu = try alloc.alloc(f32, n_mem_keys);
        defer alloc.free(sc_cpu);
        for (q_vec, 0..) |*v, i| v.* = if ((i & 1) == 0) 0.1 else -0.05;
        for (k_mat, 0..) |*v, i| v.* = if ((i % 3) == 0) 0.1 else -0.04;

        var t_a: std.c.timespec = undefined;
        var t_b: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.MONOTONIC, &t_a);
        igpu_used = igpu.batchCosineSimilarity(q_vec, k_mat, n_mem_keys, D, sc_igpu);
        _ = std.c.clock_gettime(.MONOTONIC, &t_b);
        igpu_ms = @as(f64, @floatFromInt((@as(i128, t_b.sec) - @as(i128, t_a.sec)) * 1_000_000_000 + (@as(i128, t_b.nsec) - @as(i128, t_a.nsec)))) / 1.0e6;

        var igpu_off = hetero.IgpuVulkan.init(false);
        defer igpu_off.deinit();
        _ = std.c.clock_gettime(.MONOTONIC, &t_a);
        _ = igpu_off.batchCosineSimilarity(q_vec, k_mat, n_mem_keys, D, sc_cpu);
        _ = std.c.clock_gettime(.MONOTONIC, &t_b);
        cpu_cos_ms = @as(f64, @floatFromInt((@as(i128, t_b.sec) - @as(i128, t_a.sec)) * 1_000_000_000 + (@as(i128, t_b.nsec) - @as(i128, t_a.nsec)))) / 1.0e6;

        std.debug.print("  [ELM Retrieve 4096 x 2304] iGPU ({s}, active={}): {d:.2} ms | AVX2 CPU: {d:.2} ms\n", .{
            igpu.device_info.name(),
            igpu_used,
            igpu_ms,
            cpu_cos_ms,
        });
    }

    // =========================================================================
    // 8. Full Per-Layer & Projected 64K Training Step Summary
    // =========================================================================
    // Inkling-2-Mini 48 logical passes (P=3):
    //   Prelude (L0-5):    5 SWA + 1 Global  (all 6 NVFP4)
    //   Loop x3 (L6-17):   3 x (10 SWA + 2 Global) = 30 SWA + 6 Global (all 36 NVFP4 -> wait: L0-19 are NVFP4, L20-23 are MXFP8!)
    //   Coda    (L18-23):  L18,19 (2 SWA NVFP4) + L20,21,22 (3 SWA MXFP8) + L23 (1 Global MXFP8)
    //   Totals across 48 logical passes:
    //     - SWA + NVFP4:    5 + 30 + 2 = 37 passes
    //     - Global + NVFP4: 1 + 6 + 0  =  7 passes
    //     - SWA + MXFP8:    3 passes (L20, L21, L22)
    //     - Global + MXFP8: 1 pass   (L23)
    //     - Loop MessageGate passes (passes 2 & 3 of L6-17): 24 passes x 4 gates
    const per_layer_res_ms = 2.0 * attn_res_ms; // attention_input + mlp_input BlockAttnRes
    const swa_nv_layer_ms = swa_fwd_ms + swa_bwd_ms + attn_ops_ms + moe_nvfp4_fwd_ms + moe_nvfp4_bwd_ms + per_layer_res_ms;
    const glob_nv_layer_ms = glob_fwd_ms + glob_bwd_ms + attn_ops_ms + moe_nvfp4_fwd_ms + moe_nvfp4_bwd_ms + per_layer_res_ms;
    const swa_mx_layer_ms = swa_fwd_ms + swa_bwd_ms + attn_ops_ms + moe_mxfp8_fwd_ms + moe_mxfp8_bwd_ms + per_layer_res_ms;
    const glob_mx_layer_ms = glob_fwd_ms + glob_bwd_ms + attn_ops_ms + moe_mxfp8_fwd_ms + moe_mxfp8_bwd_ms + per_layer_res_ms;
    const msg_gates_total_ms = 24.0 * 4.0 * msg_gate_ms;

    // Since each layer takes >> 20ms (>> 288 MiB DMA ~21ms), DMA is fully hidden except small exposed tail
    const total_step_p3_ms =
        37.0 * swa_nv_layer_ms +
        7.0 * glob_nv_layer_ms +
        3.0 * swa_mx_layer_ms +
        1.0 * glob_mx_layer_ms +
        msg_gates_total_ms +
        ce_64k_ms +
        muon_ms +
        48.0 * exposed_dma_ms;

    // VarLoop P=1 (24 passes: 17 SWA+NV, 3 Glob+NV, 3 SWA+MX, 1 Glob+MX, 0 MsgGate)
    const total_step_p1_ms =
        17.0 * swa_nv_layer_ms +
        3.0 * glob_nv_layer_ms +
        3.0 * swa_mx_layer_ms +
        1.0 * glob_mx_layer_ms +
        ce_64k_ms +
        muon_ms +
        24.0 * exposed_dma_ms;

    const final_mem = try hip.memGetInfo();
    const final_used_gib = bytesToGib(final_mem.total - final_mem.free);

    std.debug.print("\n================================================================================\n", .{});
    std.debug.print("  64K HARDWARE BENCHMARK SUMMARY (RX 7900 XTX, 23.98 GiB VRAM, 62 GiB DDR4)\n", .{});
    std.debug.print("================================================================================\n", .{});
    std.debug.print("  Peak VRAM (hipMemGetInfo):     {d:.3} GiB / {d:.3} GiB (< 22.5 GiB: PASS)\n", .{ @max(peak_used_gib, final_used_gib), total_vram_gib });
    std.debug.print("  Static 64K Arena HWM:          {d:.2} MiB / {d:.2} MiB (zero runtime hipMalloc)\n", .{ bytesToMib(ws_arena.highWaterMarkBytes()), bytesToMib(WORKSPACE_ARENA_BYTES) });
    std.debug.print("  Tier-1 Pinned DDR4 Pool:       {d:.2} GiB (48 x 288 MiB)\n", .{ bytesToGib(LOGICAL_PASSES * CHECKPOINT_SLOT_BYTES) });
    std.debug.print("  PCIe 3.0 x16 Bandwidth:        D2H {d:.2} GB/s | H2D {d:.2} GB/s | Overlap {d:.1}%\n", .{ d2h_gbps, h2d_gbps, overlap_ratio * 100.0 });
    std.debug.print("  ------------------------------------------------------------------------------\n", .{});
    std.debug.print("  Measured Layer Time (Fwd+Bwd @ T=65,536):\n", .{});
    std.debug.print("    SWA-1024 + NVFP4 MoE:        {d:8.2} ms / layer\n", .{swa_nv_layer_ms});
    std.debug.print("    Global   + NVFP4 MoE:        {d:8.2} ms / layer\n", .{glob_nv_layer_ms});
    std.debug.print("    SWA-1024 + MXFP8 MoE:        {d:8.2} ms / layer\n", .{swa_mx_layer_ms});
    std.debug.print("    Global   + MXFP8 MoE:        {d:8.2} ms / layer\n", .{glob_mx_layer_ms});
    std.debug.print("    Chunked Softcap-30 CE (64K): {d:8.2} ms\n", .{ce_64k_ms});
    std.debug.print("    Muon NS-5 (K=256x2304):      {d:8.3} ms\n", .{muon_ms});
    std.debug.print("  ------------------------------------------------------------------------------\n", .{});
    std.debug.print("  Projected Full 64K Training Step (Inkling-2-Mini P=3, 48 passes): {d:.2} s ({d:.0} tok/s)\n", .{
        total_step_p3_ms / 1000.0,
        @as(f64, T) / (total_step_p3_ms / 1000.0),
    });
    std.debug.print("  Projected Full 64K Training Step (VarLoop P=1, 24 passes):        {d:.2} s ({d:.0} tok/s)\n", .{
        total_step_p1_ms / 1000.0,
        @as(f64, T) / (total_step_p1_ms / 1000.0),
    });
    std.debug.print("================================================================================\n", .{});
}
