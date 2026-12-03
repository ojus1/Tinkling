const std = @import("std");
const rocm = @import("rocm");
const hip = rocm.hip;
const hiprtc = rocm.hiprtc;

pub const Hip = hip.Hip;
pub const HipRtc = hiprtc.HipRtc;
pub const hipStream_t = hip.hipStream_t;

extern "c" fn close(fd: c_int) c_int;

pub const QK_L2_CLIP_THRESHOLD: f32 = 22.627416997969522;
pub const REL_L2_CLIP_THRESHOLD: f32 = 8.0;
pub const DEFAULT_RMS_EPS: f32 = 1.0e-6;
pub const DEFAULT_LOG_ALPHA: f32 = 0.1;
pub const DEFAULT_LOG_N_FLOOR: f32 = 8192.0;

pub const Error = hip.Error || hiprtc.Error || error{
    KernelSourceNotFound,
    InvalidConfig,
};

pub const L2ClipConfig = struct {
    T: u32,
    H: u32,
    D: u32,
    threshold: f32 = QK_L2_CLIP_THRESHOLD,
    use_log_scale: bool = false,
    log_alpha: f32 = DEFAULT_LOG_ALPHA,
    log_n_floor: f32 = DEFAULT_LOG_N_FLOOR,
    pos_offset: u32 = 0,
};

pub const FlashAttnConfig = struct {
    T: u32,
    H_q: u32 = 24,
    H_kv: u32 = 8,
    D: u32 = 128,
    rel_extent: u32 = 1024,
    d_rel: u32 = 16,
    /// 0 = Global full causal; > 0 = Sliding Window Attention (e.g. 1024)
    sliding_window: u32 = 0,
    /// > 0 on SWA layers allows query i to attend to [0, pinned_prefix_len) U [i - window + 1, i]
    pinned_prefix_len: u32 = 0,
    /// Attention logit scale; defaults to 1.0 / sqrt(D)
    scale: ?f32 = null,

    pub fn effectiveScale(self: FlashAttnConfig) f32 {
        return self.scale orelse (1.0 / @sqrt(@as(f32, @floatFromInt(self.D))));
    }
};

pub const FlashAttnFwdBuffers = struct {
    /// [T, H_q, D] BF16
    q: *const anyopaque,
    /// [T, H_kv, D] BF16
    k: *const anyopaque,
    /// [T, H_kv, D] BF16
    v: *const anyopaque,
    /// Optional explicit relative logits [H_q, T, rel_extent] FP32
    rel_logits: ?*const anyopaque = null,
    /// Optional fused relative states [T, H_q, d_rel] BF16 (used when rel_logits == null)
    rel_states: ?*const anyopaque = null,
    /// Optional fused relative projection [d_rel, rel_extent] BF16 (used when rel_logits == null)
    rel_proj: ?*const anyopaque = null,
    /// Optional per-token per-head attention sink [H_q, T] FP32
    sink: ?*const anyopaque = null,
    /// Output [T, H_q, D] BF16
    o: *anyopaque,
    /// Optional output log-sum-exp [H_q, T] FP32 (required for backward)
    lse: ?*anyopaque = null,
};

pub const FlashAttnBwdBuffers = struct {
    /// [T, H_q, D] BF16
    q: *const anyopaque,
    /// [T, H_kv, D] BF16
    k: *const anyopaque,
    /// [T, H_kv, D] BF16
    v: *const anyopaque,
    /// [T, H_q, D] BF16
    o: *const anyopaque,
    /// [T, H_q, D] BF16
    do: *const anyopaque,
    /// [H_q, T] FP32 from forward
    lse: *const anyopaque,
    /// Scratch buffer [H_q, T] FP32 for D_i = dot(dO_i, O_i)
    d_buf: *anyopaque,
    /// Optional explicit relative logits [H_q, T, rel_extent] FP32
    rel_logits: ?*const anyopaque = null,
    /// Optional fused relative states [T, H_q, d_rel] BF16
    rel_states: ?*const anyopaque = null,
    /// Optional fused relative projection [d_rel, rel_extent] BF16
    rel_proj: ?*const anyopaque = null,
    /// Optional per-token per-head sink [H_q, T] FP32
    sink: ?*const anyopaque = null,
    /// Output dQ [T, H_q, D] BF16
    dq: *anyopaque,
    /// Output dK [T, H_kv, D] BF16
    dk: *anyopaque,
    /// Output dV [T, H_kv, D] BF16
    dv: *anyopaque,
    /// Optional output d_rel_logits [H_q, T, rel_extent] FP32 (zeroed internally before launch)
    d_rel_logits: ?*anyopaque = null,
    /// Optional output d_rel_states [T, H_q, d_rel] BF16 (fused mode)
    d_rel_states: ?*anyopaque = null,
    /// Optional output d_sink [H_q, T] FP32
    d_sink: ?*anyopaque = null,
};

pub const FlashAttnDecodeConfig = struct {
    kv_len: u32,
    /// Query position (defaults to kv_len - 1 if null)
    q_pos: ?u32 = null,
    H_q: u32 = 24,
    H_kv: u32 = 8,
    D: u32 = 128,
    /// Element stride (in BF16 elements) between consecutive time steps in K_cache/V_cache.
    /// Defaults to H_kv * D (i.e. [max_seq, H_kv, D] layout).
    kv_stride_t: ?u32 = null,
    /// Element stride (in BF16 elements) between consecutive KV heads in K_cache/V_cache.
    /// Defaults to D (i.e. [max_seq, H_kv, D] layout).
    kv_stride_h: ?u32 = null,
    rel_extent: u32 = 1024,
    d_rel: u32 = 16,
    sliding_window: u32 = 0,
    pinned_prefix_len: u32 = 0,
    scale: ?f32 = null,
};

pub const FlashAttnDecodeBuffers = struct {
    /// [H_q, D] BF16
    q: *const anyopaque,
    /// K cache BF16 (strided by kv_stride_t, kv_stride_h)
    k_cache: *const anyopaque,
    /// V cache BF16 (strided by kv_stride_t, kv_stride_h)
    v_cache: *const anyopaque,
    /// Optional explicit relative logits [H_q, rel_extent] FP32
    rel_logits: ?*const anyopaque = null,
    /// Optional fused relative states [H_q, d_rel] BF16
    rel_states: ?*const anyopaque = null,
    /// Optional fused relative projection [d_rel, rel_extent] BF16
    rel_proj: ?*const anyopaque = null,
    /// Optional attention sink [H_q] FP32
    sink: ?*const anyopaque = null,
    /// Output [H_q, D] BF16
    o: *anyopaque,
};

fn readSourceFile(allocator: std.mem.Allocator, kernel_dir: ?[]const u8, filename: []const u8) Error![]u8 {
    var path_buf: [512]u8 = undefined;

    if (kernel_dir) |dir| {
        const slice = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ dir, filename }) catch return Error.KernelSourceNotFound;
        path_buf[slice.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(path_buf[0..slice.len :0].ptr);
        if (tryReadFd(allocator, path_z)) |buf| return buf;
        std.debug.print("[kernels/attn] could not locate HIP kernel source: {s}\n", .{slice});
        return Error.KernelSourceNotFound;
    }

    const prefixes = [_][]const u8{
        "kernels/",
        "/home/surya-workstation/Documents/Projects/inkling-tinker-zig/kernels/",
    };

    for (prefixes) |prefix| {
        const slice = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}{s}", .{ prefix, filename }) catch continue;
        path_buf[slice.len] = 0;
        const path_z: [*:0]const u8 = @ptrCast(path_buf[0..slice.len :0].ptr);
        if (tryReadFd(allocator, path_z)) |buf| return buf;
    }

    std.debug.print("[kernels/attn] could not locate HIP kernel source: kernels/{s}\n", .{filename});
    return Error.KernelSourceNotFound;
}

fn tryReadFd(allocator: std.mem.Allocator, path_z: [*:0]const u8) ?[]u8 {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = close(fd);

    const end_pos = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_pos <= 0) return null;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return null;

    const len: usize = @intCast(end_pos);
    const buf = allocator.alloc(u8, len) catch return null;
    var off: usize = 0;
    while (off < len) {
        const n = std.c.read(fd, buf.ptr + off, len - off);
        if (n <= 0) {
            allocator.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const AttnKernels = struct {
    hip_ctx: *const Hip,
    ops_mod: hip.hipModule_t,
    fa_mod: hip.hipModule_t,

    // kernels/attn_ops.hip
    fn_rmsnorm_fwd: hip.hipFunction_t,
    fn_rmsnorm_bwd: hip.hipFunction_t,
    fn_v_rmsnorm_fwd: hip.hipFunction_t,
    fn_v_rmsnorm_bwd: hip.hipFunction_t,
    fn_l2_clip_fwd: hip.hipFunction_t,
    fn_l2_clip_bwd: hip.hipFunction_t,
    fn_log_scale: hip.hipFunction_t,
    fn_sconv_static_fwd: hip.hipFunction_t,
    fn_sconv_static_bwd_dx: hip.hipFunction_t,
    fn_sconv_static_bwd_dw: hip.hipFunction_t,
    fn_sconv_dynamic_fwd: hip.hipFunction_t,
    fn_sconv_dynamic_bwd_dx: hip.hipFunction_t,
    fn_sconv_dynamic_bwd_ddyn: hip.hipFunction_t,
    fn_sconv_dynamic_bwd_dstatic: hip.hipFunction_t,
    fn_gated_output_fwd: hip.hipFunction_t,
    fn_gated_output_bwd: hip.hipFunction_t,

    // kernels/flash_attn_inkling.hip
    fn_fa_fwd: hip.hipFunction_t,
    fn_fa_fwd_global_d128_r16: hip.hipFunction_t,
    fn_fa_fwd_global_kv_chunk_d128_r16: hip.hipFunction_t,
    fn_fa_fwd_swa_kv_chunk_d128_r16: hip.hipFunction_t,
    fn_fa_fwd_swa_d128_r16: hip.hipFunction_t,
    fn_fa_fwd_smallt_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_preprocess: hip.hipFunction_t,
    fn_fa_bwd_dkv: hip.hipFunction_t,
    fn_fa_bwd_dkv_global_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dkv_swa_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dkv_smallt_gqa3_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dq: hip.hipFunction_t,
    fn_fa_bwd_dq_global_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dq_swa_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dq_smallt_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dq_global_kv_chunk_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dq_swa_kv_chunk_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dkv_global_chunk_f32_d128_r16: hip.hipFunction_t,
    fn_fa_bwd_dkv_swa_chunk_f32_d128_r16: hip.hipFunction_t,
    fn_fa_decode: hip.hipFunction_t,
    fn_fa_decode_splitk_gqa3_d128: hip.hipFunction_t,
    fn_fa_decode_reduce: hip.hipFunction_t,

    // Persistent ~1.015 MiB Split-K FlashDecoding partial accumulator scratch
    decode_scratch: *anyopaque,

    const DECODE_MAX_SPLITS: u32 = 64;
    const DECODE_SCRATCH_MAX_SLOTS: u32 = 2048; // supports H_q*splits <= 2048 (e.g. H_q=24, splits<=64)
    const DECODE_SCRATCH_O_BYTES: usize = @as(usize, DECODE_SCRATCH_MAX_SLOTS) * 128 * @sizeOf(f32);
    const DECODE_SCRATCH_M_BYTES: usize = @as(usize, DECODE_SCRATCH_MAX_SLOTS) * @sizeOf(f32);
    const DECODE_SCRATCH_L_BYTES: usize = @as(usize, DECODE_SCRATCH_MAX_SLOTS) * @sizeOf(f32);
    const DECODE_SCRATCH_TOTAL_BYTES: usize = DECODE_SCRATCH_O_BYTES + DECODE_SCRATCH_M_BYTES + DECODE_SCRATCH_L_BYTES;

    pub fn init(hip_ctx: *const Hip, rtc: *const HipRtc, allocator: std.mem.Allocator) Error!AttnKernels {
        return initFromDir(hip_ctx, rtc, allocator, null);
    }

    pub fn initFromDir(
        hip_ctx: *const Hip,
        rtc: *const HipRtc,
        allocator: std.mem.Allocator,
        kernel_dir: ?[]const u8,
    ) Error!AttnKernels {
        const ops_src = try readSourceFile(allocator, kernel_dir, "attn_ops.hip");
        defer allocator.free(ops_src);

        const fa_src = try readSourceFile(allocator, kernel_dir, "flash_attn_inkling.hip");
        defer allocator.free(fa_src);

        const ops_mod = try rtc.compileAndLoad(hip_ctx, allocator, ops_src, "attn_ops.hip", &.{"-munsafe-fp-atomics"});
        errdefer hip_ctx.moduleUnload(ops_mod) catch {};

        const fa_mod = try rtc.compileAndLoad(hip_ctx, allocator, fa_src, "flash_attn_inkling.hip", &.{});
        errdefer hip_ctx.moduleUnload(fa_mod) catch {};

        const decode_scratch = try hip_ctx.malloc(DECODE_SCRATCH_TOTAL_BYTES);
        errdefer hip_ctx.free(decode_scratch) catch {};

        return AttnKernels{
            .hip_ctx = hip_ctx,
            .ops_mod = ops_mod,
            .fa_mod = fa_mod,

            .fn_rmsnorm_fwd = try hip_ctx.moduleGetFunction(ops_mod, "rmsnorm_fwd_bf16"),
            .fn_rmsnorm_bwd = try hip_ctx.moduleGetFunction(ops_mod, "rmsnorm_bwd_bf16"),
            .fn_v_rmsnorm_fwd = try hip_ctx.moduleGetFunction(ops_mod, "v_rmsnorm_fwd_bf16"),
            .fn_v_rmsnorm_bwd = try hip_ctx.moduleGetFunction(ops_mod, "v_rmsnorm_bwd_bf16"),
            .fn_l2_clip_fwd = try hip_ctx.moduleGetFunction(ops_mod, "l2_clip_fwd_bf16"),
            .fn_l2_clip_bwd = try hip_ctx.moduleGetFunction(ops_mod, "l2_clip_bwd_bf16"),
            .fn_log_scale = try hip_ctx.moduleGetFunction(ops_mod, "log_scale_bf16"),
            .fn_sconv_static_fwd = try hip_ctx.moduleGetFunction(ops_mod, "sconv_static_fwd_bf16"),
            .fn_sconv_static_bwd_dx = try hip_ctx.moduleGetFunction(ops_mod, "sconv_static_bwd_dx_bf16"),
            .fn_sconv_static_bwd_dw = try hip_ctx.moduleGetFunction(ops_mod, "sconv_static_bwd_dw_f32"),
            .fn_sconv_dynamic_fwd = try hip_ctx.moduleGetFunction(ops_mod, "sconv_dynamic_fwd_bf16"),
            .fn_sconv_dynamic_bwd_dx = try hip_ctx.moduleGetFunction(ops_mod, "sconv_dynamic_bwd_dx_bf16"),
            .fn_sconv_dynamic_bwd_ddyn = try hip_ctx.moduleGetFunction(ops_mod, "sconv_dynamic_bwd_ddyn"),
            .fn_sconv_dynamic_bwd_dstatic = try hip_ctx.moduleGetFunction(ops_mod, "sconv_dynamic_bwd_dstatic_f32"),
            .fn_gated_output_fwd = try hip_ctx.moduleGetFunction(ops_mod, "gated_output_fwd_bf16"),
            .fn_gated_output_bwd = try hip_ctx.moduleGetFunction(ops_mod, "gated_output_bwd_bf16"),

            .fn_fa_fwd = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd"),
            .fn_fa_fwd_global_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd_global_d128_r16"),
            .fn_fa_fwd_global_kv_chunk_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd_global_kv_chunk_d128_r16"),
            .fn_fa_fwd_swa_kv_chunk_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd_swa_kv_chunk_d128_r16"),
            .fn_fa_fwd_swa_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd_swa_d128_r16"),
            .fn_fa_fwd_smallt_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_fwd_smallt_d128_r16"),
            .fn_fa_bwd_preprocess = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_preprocess"),
            .fn_fa_bwd_dkv = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv"),
            .fn_fa_bwd_dkv_global_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv_global_d128_r16"),
            .fn_fa_bwd_dkv_swa_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv_swa_d128_r16"),
            .fn_fa_bwd_dkv_smallt_gqa3_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv_smallt_gqa3_d128_r16"),
            .fn_fa_bwd_dq = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq"),
            .fn_fa_bwd_dq_global_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq_global_d128_r16"),
            .fn_fa_bwd_dq_swa_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq_swa_d128_r16"),
            .fn_fa_bwd_dq_smallt_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq_smallt_d128_r16"),
            .fn_fa_bwd_dq_global_kv_chunk_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq_global_kv_chunk_d128_r16"),
            .fn_fa_bwd_dq_swa_kv_chunk_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dq_swa_kv_chunk_d128_r16"),
            .fn_fa_bwd_dkv_global_chunk_f32_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv_global_chunk_f32_d128_r16"),
            .fn_fa_bwd_dkv_swa_chunk_f32_d128_r16 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_inkling_bwd_dkv_swa_chunk_f32_d128_r16"),
            .fn_fa_decode = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_decode_inkling"),
            .fn_fa_decode_splitk_gqa3_d128 = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_decode_splitk_gqa3_d128"),
            .fn_fa_decode_reduce = try hip_ctx.moduleGetFunction(fa_mod, "flash_attn_decode_reduce"),

            .decode_scratch = decode_scratch,
        };
    }

    pub fn deinit(self: *AttnKernels) void {
        self.hip_ctx.free(self.decode_scratch) catch {};
        self.hip_ctx.moduleUnload(self.fa_mod) catch {};
        self.hip_ctx.moduleUnload(self.ops_mod) catch {};
    }

    // ------------------------------------------------------------------------
    // 1. Weighted RMSNorm & Unweighted V-RMSNorm
    // ------------------------------------------------------------------------

    pub fn rmsNormFwd(
        self: *const AttnKernels,
        x: *const anyopaque,
        w_bf16: ?*const anyopaque,
        w_f32: ?*const anyopaque,
        y: *anyopaque,
        inv_rms_out: ?*anyopaque,
        n_rows: u32,
        d: u32,
        eps: f32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_rows == 0 or d == 0) return;
        var a_x = x;
        var a_wb = w_bf16;
        var a_wf = w_f32;
        var a_y = y;
        var a_inv = inv_rms_out;
        var a_n = n_rows;
        var a_d = d;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_wb),
            @ptrCast(&a_wf),
            @ptrCast(&a_y),
            @ptrCast(&a_inv),
            @ptrCast(&a_n),
            @ptrCast(&a_d),
            @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_rmsnorm_fwd, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn rmsNormBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        x: *const anyopaque,
        w_bf16: ?*const anyopaque,
        w_f32: ?*const anyopaque,
        inv_rms_in: ?*const anyopaque,
        dx: *anyopaque,
        dw_out: ?*anyopaque,
        n_rows: u32,
        d: u32,
        eps: f32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_rows == 0 or d == 0) return;
        if (dw_out) |dw| {
            try self.hip_ctx.memsetAsync(dw, 0, @as(usize, d) * @sizeOf(f32), stream);
        }
        var a_dy = dy;
        var a_x = x;
        var a_wb = w_bf16;
        var a_wf = w_f32;
        var a_inv = inv_rms_in;
        var a_dx = dx;
        var a_dw = dw_out;
        var a_n = n_rows;
        var a_d = d;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&a_dy),
            @ptrCast(&a_x),
            @ptrCast(&a_wb),
            @ptrCast(&a_wf),
            @ptrCast(&a_inv),
            @ptrCast(&a_dx),
            @ptrCast(&a_dw),
            @ptrCast(&a_n),
            @ptrCast(&a_d),
            @ptrCast(&a_eps),
        };
        try self.hip_ctx.launchKernel(self.fn_rmsnorm_bwd, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn vRmsNormFwd(
        self: *const AttnKernels,
        x: *const anyopaque,
        y: *anyopaque,
        inv_rms_out: ?*anyopaque,
        n_rows: u32,
        d: u32,
        eps: f32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_rows == 0 or d == 0) return;
        var a_x = x;
        var a_y = y;
        var a_inv = inv_rms_out;
        var a_n = n_rows;
        var a_d = d;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_y),
            @ptrCast(&a_inv),
            @ptrCast(&a_n),
            @ptrCast(&a_d),
            @ptrCast(&a_eps),
        };
        const blocks = ceilDiv(n_rows, 8);
        try self.hip_ctx.launchKernel(self.fn_v_rmsnorm_fwd, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn vRmsNormBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        x: *const anyopaque,
        inv_rms_in: ?*const anyopaque,
        dx: *anyopaque,
        n_rows: u32,
        d: u32,
        eps: f32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_rows == 0 or d == 0) return;
        var a_dy = dy;
        var a_x = x;
        var a_inv = inv_rms_in;
        var a_dx = dx;
        var a_n = n_rows;
        var a_d = d;
        var a_eps = eps;
        var params = [_]?*anyopaque{
            @ptrCast(&a_dy),
            @ptrCast(&a_x),
            @ptrCast(&a_inv),
            @ptrCast(&a_dx),
            @ptrCast(&a_n),
            @ptrCast(&a_d),
            @ptrCast(&a_eps),
        };
        const blocks = ceilDiv(n_rows, 8);
        try self.hip_ctx.launchKernel(self.fn_v_rmsnorm_bwd, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ------------------------------------------------------------------------
    // 2. L2Clip / ScaledL2Clip / LogScaledL2Clip + LogScale
    // ------------------------------------------------------------------------

    pub fn l2ClipFwd(
        self: *const AttnKernels,
        x: *const anyopaque,
        scale_bf16: ?*const anyopaque,
        scale_f32: ?*const anyopaque,
        pos_ids: ?*const anyopaque,
        y: *anyopaque,
        cfg: L2ClipConfig,
        stream: hipStream_t,
    ) hip.Error!void {
        const total_vecs = cfg.T * cfg.H;
        if (total_vecs == 0 or cfg.D == 0) return;
        var a_x = x;
        var a_sb = scale_bf16;
        var a_sf = scale_f32;
        var a_pos = pos_ids;
        var a_y = y;
        var a_T = cfg.T;
        var a_H = cfg.H;
        var a_D = cfg.D;
        var a_thr = cfg.threshold;
        var a_use_log: u32 = if (cfg.use_log_scale) 1 else 0;
        var a_alpha = cfg.log_alpha;
        var a_nfloor = cfg.log_n_floor;
        var a_off = cfg.pos_offset;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_sb),
            @ptrCast(&a_sf),
            @ptrCast(&a_pos),
            @ptrCast(&a_y),
            @ptrCast(&a_T),
            @ptrCast(&a_H),
            @ptrCast(&a_D),
            @ptrCast(&a_thr),
            @ptrCast(&a_use_log),
            @ptrCast(&a_alpha),
            @ptrCast(&a_nfloor),
            @ptrCast(&a_off),
        };
        const blocks = ceilDiv(total_vecs, 8);
        try self.hip_ctx.launchKernel(self.fn_l2_clip_fwd, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn l2ClipBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        x: *const anyopaque,
        scale_bf16: ?*const anyopaque,
        scale_f32: ?*const anyopaque,
        pos_ids: ?*const anyopaque,
        dx: *anyopaque,
        d_scale_out: ?*anyopaque,
        cfg: L2ClipConfig,
        stream: hipStream_t,
    ) hip.Error!void {
        const total_vecs = cfg.T * cfg.H;
        if (total_vecs == 0 or cfg.D == 0) return;
        if (d_scale_out) |ds| {
            try self.hip_ctx.memsetAsync(ds, 0, @as(usize, cfg.H) * cfg.D * @sizeOf(f32), stream);
        }
        var a_dy = dy;
        var a_x = x;
        var a_sb = scale_bf16;
        var a_sf = scale_f32;
        var a_pos = pos_ids;
        var a_dx = dx;
        var a_ds = d_scale_out;
        var a_T = cfg.T;
        var a_H = cfg.H;
        var a_D = cfg.D;
        var a_thr = cfg.threshold;
        var a_use_log: u32 = if (cfg.use_log_scale) 1 else 0;
        var a_alpha = cfg.log_alpha;
        var a_nfloor = cfg.log_n_floor;
        var a_off = cfg.pos_offset;
        var params = [_]?*anyopaque{
            @ptrCast(&a_dy),
            @ptrCast(&a_x),
            @ptrCast(&a_sb),
            @ptrCast(&a_sf),
            @ptrCast(&a_pos),
            @ptrCast(&a_dx),
            @ptrCast(&a_ds),
            @ptrCast(&a_T),
            @ptrCast(&a_H),
            @ptrCast(&a_D),
            @ptrCast(&a_thr),
            @ptrCast(&a_use_log),
            @ptrCast(&a_alpha),
            @ptrCast(&a_nfloor),
            @ptrCast(&a_off),
        };
        const blocks = ceilDiv(total_vecs, 8);
        try self.hip_ctx.launchKernel(self.fn_l2_clip_bwd, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn logScale(
        self: *const AttnKernels,
        x: *const anyopaque,
        pos_ids: ?*const anyopaque,
        y: *anyopaque,
        T: u32,
        inner_dim: u32,
        log_alpha: f32,
        log_n_floor: f32,
        pos_offset: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        const total = @as(u64, T) * inner_dim;
        if (total == 0) return;
        var a_x = x;
        var a_pos = pos_ids;
        var a_y = y;
        var a_T = T;
        var a_id = inner_dim;
        var a_alpha = log_alpha;
        var a_nf = log_n_floor;
        var a_off = pos_offset;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_pos),
            @ptrCast(&a_y),
            @ptrCast(&a_T),
            @ptrCast(&a_id),
            @ptrCast(&a_alpha),
            @ptrCast(&a_nf),
            @ptrCast(&a_off),
        };
        const blocks: u32 = @intCast((total + 255) / 256);
        try self.hip_ctx.launchKernel(self.fn_log_scale, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ------------------------------------------------------------------------
    // 3. Static 4-Tap Causal Short Convolution
    // ------------------------------------------------------------------------

    pub fn sconvStaticFwd(
        self: *const AttnKernels,
        x: *const anyopaque,
        w_bf16: ?*const anyopaque,
        w_f32: ?*const anyopaque,
        state_in: ?*const anyopaque,
        y: *anyopaque,
        state_out: ?*anyopaque,
        T: u32,
        C: u32,
        K: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (T == 0 or C == 0) return;
        var a_x = x;
        var a_wb = w_bf16;
        var a_wf = w_f32;
        var a_si = state_in;
        var a_y = y;
        var a_so = state_out;
        var a_T = T;
        var a_C = C;
        var a_K = K;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_wb),
            @ptrCast(&a_wf),
            @ptrCast(&a_si),
            @ptrCast(&a_y),
            @ptrCast(&a_so),
            @ptrCast(&a_T),
            @ptrCast(&a_C),
            @ptrCast(&a_K),
        };
        try self.hip_ctx.launchKernel(self.fn_sconv_static_fwd, .{ ceilDiv(C, 256), T, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn sconvStaticBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        x: *const anyopaque,
        w_bf16: ?*const anyopaque,
        w_f32: ?*const anyopaque,
        dx: *anyopaque,
        dw_f32_opt: ?*anyopaque,
        T: u32,
        C: u32,
        K: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (T == 0 or C == 0) return;
        {
            var a_dy = dy;
            var a_wb = w_bf16;
            var a_wf = w_f32;
            var a_dx = dx;
            var a_T = T;
            var a_C = C;
            var a_K = K;
            var params = [_]?*anyopaque{
                @ptrCast(&a_dy),
                @ptrCast(&a_wb),
                @ptrCast(&a_wf),
                @ptrCast(&a_dx),
                @ptrCast(&a_T),
                @ptrCast(&a_C),
                @ptrCast(&a_K),
            };
            try self.hip_ctx.launchKernel(self.fn_sconv_static_bwd_dx, .{ ceilDiv(C, 256), T, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        if (dw_f32_opt) |dw| {
            var a_dy = dy;
            var a_x = x;
            var a_dw = dw;
            var a_T = T;
            var a_C = C;
            var a_K = K;
            var params = [_]?*anyopaque{
                @ptrCast(&a_dy),
                @ptrCast(&a_x),
                @ptrCast(&a_dw),
                @ptrCast(&a_T),
                @ptrCast(&a_C),
                @ptrCast(&a_K),
            };
            try self.hip_ctx.launchKernel(self.fn_sconv_static_bwd_dw, .{ C, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    // ------------------------------------------------------------------------
    // 4. Dynamic 4-Tap Causal Short Convolution (Global layers 5, 11, 17, 23)
    // ------------------------------------------------------------------------

    pub fn sconvDynamicFwd(
        self: *const AttnKernels,
        x: *const anyopaque,
        static_w_bf16: ?*const anyopaque,
        static_w_f32: ?*const anyopaque,
        dyn_w_bf16: ?*const anyopaque,
        dyn_w_f32: ?*const anyopaque,
        state_in: ?*const anyopaque,
        y: *anyopaque,
        state_out: ?*anyopaque,
        T: u32,
        H: u32,
        D_h: u32,
        K: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        const C = H * D_h;
        if (T == 0 or C == 0) return;
        var a_x = x;
        var a_swb = static_w_bf16;
        var a_swf = static_w_f32;
        var a_dwb = dyn_w_bf16;
        var a_dwf = dyn_w_f32;
        var a_si = state_in;
        var a_y = y;
        var a_so = state_out;
        var a_T = T;
        var a_H = H;
        var a_Dh = D_h;
        var a_K = K;
        var params = [_]?*anyopaque{
            @ptrCast(&a_x),
            @ptrCast(&a_swb),
            @ptrCast(&a_swf),
            @ptrCast(&a_dwb),
            @ptrCast(&a_dwf),
            @ptrCast(&a_si),
            @ptrCast(&a_y),
            @ptrCast(&a_so),
            @ptrCast(&a_T),
            @ptrCast(&a_H),
            @ptrCast(&a_Dh),
            @ptrCast(&a_K),
        };
        try self.hip_ctx.launchKernel(self.fn_sconv_dynamic_fwd, .{ ceilDiv(C, 256), T, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn sconvDynamicBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        x: *const anyopaque,
        static_w_bf16: ?*const anyopaque,
        static_w_f32: ?*const anyopaque,
        dyn_w_bf16: ?*const anyopaque,
        dyn_w_f32: ?*const anyopaque,
        dx: *anyopaque,
        d_dyn_bf16_opt: ?*anyopaque,
        d_dyn_f32_opt: ?*anyopaque,
        d_static_f32_opt: ?*anyopaque,
        T: u32,
        H: u32,
        D_h: u32,
        K: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        const C = H * D_h;
        if (T == 0 or C == 0) return;
        {
            var a_dy = dy;
            var a_swb = static_w_bf16;
            var a_swf = static_w_f32;
            var a_dwb = dyn_w_bf16;
            var a_dwf = dyn_w_f32;
            var a_dx = dx;
            var a_T = T;
            var a_H = H;
            var a_Dh = D_h;
            var a_K = K;
            var params = [_]?*anyopaque{
                @ptrCast(&a_dy),
                @ptrCast(&a_swb),
                @ptrCast(&a_swf),
                @ptrCast(&a_dwb),
                @ptrCast(&a_dwf),
                @ptrCast(&a_dx),
                @ptrCast(&a_T),
                @ptrCast(&a_H),
                @ptrCast(&a_Dh),
                @ptrCast(&a_K),
            };
            try self.hip_ctx.launchKernel(self.fn_sconv_dynamic_bwd_dx, .{ ceilDiv(C, 256), T, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        if (d_dyn_bf16_opt != null or d_dyn_f32_opt != null) {
            var a_dy = dy;
            var a_x = x;
            var a_ddb = d_dyn_bf16_opt;
            var a_ddf = d_dyn_f32_opt;
            var a_T = T;
            var a_H = H;
            var a_Dh = D_h;
            var a_K = K;
            var params = [_]?*anyopaque{
                @ptrCast(&a_dy),
                @ptrCast(&a_x),
                @ptrCast(&a_ddb),
                @ptrCast(&a_ddf),
                @ptrCast(&a_T),
                @ptrCast(&a_H),
                @ptrCast(&a_Dh),
                @ptrCast(&a_K),
            };
            try self.hip_ctx.launchKernel(self.fn_sconv_dynamic_bwd_ddyn, .{ ceilDiv(T * H, 8), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        if (d_static_f32_opt) |ds| {
            var a_dy = dy;
            var a_x = x;
            var a_ds = ds;
            var a_T = T;
            var a_C = C;
            var a_K = K;
            var params = [_]?*anyopaque{
                @ptrCast(&a_dy),
                @ptrCast(&a_x),
                @ptrCast(&a_ds),
                @ptrCast(&a_T),
                @ptrCast(&a_C),
                @ptrCast(&a_K),
            };
            try self.hip_ctx.launchKernel(self.fn_sconv_dynamic_bwd_dstatic, .{ C, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    // ------------------------------------------------------------------------
    // 5. Gated Output Projection: y = attn_out * sigmoid(gate_pre)
    // ------------------------------------------------------------------------

    pub fn gatedOutputFwd(
        self: *const AttnKernels,
        attn_out: *const anyopaque,
        gate_pre: *const anyopaque,
        y: *anyopaque,
        n_elems: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_elems == 0) return;
        var a_a = attn_out;
        var a_g = gate_pre;
        var a_y = y;
        var a_n = n_elems;
        var params = [_]?*anyopaque{
            @ptrCast(&a_a),
            @ptrCast(&a_g),
            @ptrCast(&a_y),
            @ptrCast(&a_n),
        };
        try self.hip_ctx.launchKernel(self.fn_gated_output_fwd, .{ ceilDiv(n_elems, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn gatedOutputBwd(
        self: *const AttnKernels,
        dy: *const anyopaque,
        attn_out: *const anyopaque,
        gate_pre: *const anyopaque,
        d_attn_out: *anyopaque,
        d_gate_pre: *anyopaque,
        n_elems: u32,
        stream: hipStream_t,
    ) hip.Error!void {
        if (n_elems == 0) return;
        var a_dy = dy;
        var a_a = attn_out;
        var a_g = gate_pre;
        var a_da = d_attn_out;
        var a_dg = d_gate_pre;
        var a_n = n_elems;
        var params = [_]?*anyopaque{
            @ptrCast(&a_dy),
            @ptrCast(&a_a),
            @ptrCast(&a_g),
            @ptrCast(&a_da),
            @ptrCast(&a_dg),
            @ptrCast(&a_n),
        };
        try self.hip_ctx.launchKernel(self.fn_gated_output_bwd, .{ ceilDiv(n_elems, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ------------------------------------------------------------------------
    // 6. FlashAttention-2 Inkling (Forward, Backward, Single-Token Decode)
    // ------------------------------------------------------------------------

    pub fn flashAttnFwd(
        self: *const AttnKernels,
        bufs: FlashAttnFwdBuffers,
        cfg: FlashAttnConfig,
        stream: hipStream_t,
    ) Error!void {
        if (cfg.T == 0 or cfg.H_q == 0 or cfg.H_kv == 0 or cfg.D == 0 or cfg.D > 128 or (cfg.H_q % cfg.H_kv != 0)) {
            return Error.InvalidConfig;
        }
        var a_q = bufs.q;
        var a_k = bufs.k;
        var a_v = bufs.v;
        var a_rl = bufs.rel_logits;
        var a_rs = bufs.rel_states;
        var a_rp = bufs.rel_proj;
        var a_sk = bufs.sink;
        var a_o = bufs.o;
        var a_lse = bufs.lse;
        var a_T = cfg.T;
        var a_Hq = cfg.H_q;
        // When T <= sliding_window, every causal pair (j <= i) satisfies (i - j) < sliding_window,
        // so sliding_window and pinned_prefix_len are exact mathematical no-ops (pure causal).
        const eff_sw: u32 = if (cfg.sliding_window == 0 or cfg.T <= cfg.sliding_window) 0 else cfg.sliding_window;
        const eff_pin: u32 = if (eff_sw == 0) 0 else cfg.pinned_prefix_len;

        var a_Hkv = cfg.H_kv;
        var a_D = cfg.D;
        var a_re = cfg.rel_extent;
        var a_dr = cfg.d_rel;
        var a_sw = eff_sw;
        var a_pp = eff_pin;
        var a_sc = cfg.effectiveScale();

        const q_blocks = ceilDiv(cfg.T, 128);
        const fast_d128_r16 =
            (cfg.D == 128) and
            (eff_pin == 0) and
            (bufs.rel_logits == null) and
            (bufs.rel_states != null) and
            (bufs.rel_proj != null) and
            (cfg.rel_extent > 0) and
            (cfg.d_rel == 16) and
            ((@intFromPtr(bufs.q) & 15) == 0) and
            ((@intFromPtr(bufs.k) & 15) == 0) and
            ((@intFromPtr(bufs.v) & 15) == 0) and
            ((@intFromPtr(bufs.rel_states.?) & 15) == 0);

        if (fast_d128_r16 and eff_sw == 0 and cfg.T <= 512) {
            var params_st = [_]?*anyopaque{
                @ptrCast(&a_q),
                @ptrCast(&a_k),
                @ptrCast(&a_v),
                @ptrCast(&a_rs),
                @ptrCast(&a_rp),
                @ptrCast(&a_sk),
                @ptrCast(&a_o),
                @ptrCast(&a_lse),
                @ptrCast(&a_T),
                @ptrCast(&a_Hq),
                @ptrCast(&a_Hkv),
                @ptrCast(&a_re),
                @ptrCast(&a_sc),
            };
            const q_blocks_st = ceilDiv(cfg.T, 32);
            try self.hip_ctx.launchKernel(self.fn_fa_fwd_smallt_d128_r16, .{ cfg.H_q, q_blocks_st, 1 }, .{ 64, 1, 1 }, 0, stream, &params_st);
            return;
        }

        if (fast_d128_r16) {
            var params_fast = [_]?*anyopaque{
                @ptrCast(&a_q),
                @ptrCast(&a_k),
                @ptrCast(&a_v),
                @ptrCast(&a_rs),
                @ptrCast(&a_rp),
                @ptrCast(&a_sk),
                @ptrCast(&a_o),
                @ptrCast(&a_lse),
                @ptrCast(&a_T),
                @ptrCast(&a_Hq),
                @ptrCast(&a_Hkv),
                @ptrCast(&a_re),
                @ptrCast(&a_sw),
                @ptrCast(&a_sc),
            };
            const func = if (eff_sw == 0) self.fn_fa_fwd_global_d128_r16 else self.fn_fa_fwd_swa_d128_r16;
            try self.hip_ctx.launchKernel(func, .{ cfg.H_q, q_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params_fast);
            return;
        }

        var params = [_]?*anyopaque{
            @ptrCast(&a_q),
            @ptrCast(&a_k),
            @ptrCast(&a_v),
            @ptrCast(&a_rl),
            @ptrCast(&a_rs),
            @ptrCast(&a_rp),
            @ptrCast(&a_sk),
            @ptrCast(&a_o),
            @ptrCast(&a_lse),
            @ptrCast(&a_T),
            @ptrCast(&a_Hq),
            @ptrCast(&a_Hkv),
            @ptrCast(&a_D),
            @ptrCast(&a_re),
            @ptrCast(&a_dr),
            @ptrCast(&a_sw),
            @ptrCast(&a_pp),
            @ptrCast(&a_sc),
        };
        try self.hip_ctx.launchKernel(self.fn_fa_fwd, .{ cfg.H_q, q_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn flashAttnBwd(
        self: *const AttnKernels,
        bufs: FlashAttnBwdBuffers,
        cfg: FlashAttnConfig,
        stream: hipStream_t,
    ) Error!void {
        if (cfg.T == 0 or cfg.H_q == 0 or cfg.H_kv == 0 or cfg.D == 0 or cfg.D > 128 or (cfg.H_q % cfg.H_kv != 0)) {
            return Error.InvalidConfig;
        }
        const eff_scale = cfg.effectiveScale();

        // Zero d_rel_logits so masked/out-of-range distances are guaranteed 0.0
        if (bufs.d_rel_logits) |drl| {
            const bytes = @as(usize, cfg.H_q) * cfg.T * cfg.rel_extent * @sizeOf(f32);
            try self.hip_ctx.memsetAsync(drl, 0, bytes, stream);
        }

        // Stage 1: Preprocess D_i = dot(dO_i, O_i) and d_sink[h, i]
        {
            var a_o = bufs.o;
            var a_do = bufs.do;
            var a_lse = bufs.lse;
            var a_sk = bufs.sink;
            var a_db = bufs.d_buf;
            var a_dsk = bufs.d_sink;
            var a_T = cfg.T;
            var a_Hq = cfg.H_q;
            var a_D = cfg.D;
            var params = [_]?*anyopaque{
                @ptrCast(&a_o),
                @ptrCast(&a_do),
                @ptrCast(&a_lse),
                @ptrCast(&a_sk),
                @ptrCast(&a_db),
                @ptrCast(&a_dsk),
                @ptrCast(&a_T),
                @ptrCast(&a_Hq),
                @ptrCast(&a_D),
            };
            const blocks = ceilDiv(cfg.H_q * cfg.T, 8);
            try self.hip_ctx.launchKernel(self.fn_fa_bwd_preprocess, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }

        const eff_sw: u32 = if (cfg.sliding_window == 0 or cfg.T <= cfg.sliding_window) 0 else cfg.sliding_window;
        const eff_pin: u32 = if (eff_sw == 0) 0 else cfg.pinned_prefix_len;

        const fast_bwd_d128_r16 =
            (cfg.D == 128) and
            (eff_pin == 0) and
            (bufs.rel_logits == null) and
            (bufs.d_rel_logits == null) and
            (bufs.rel_states != null) and
            (bufs.rel_proj != null) and
            (cfg.rel_extent > 0) and
            (cfg.d_rel == 16) and
            ((@intFromPtr(bufs.q) & 15) == 0) and
            ((@intFromPtr(bufs.k) & 15) == 0) and
            ((@intFromPtr(bufs.v) & 15) == 0) and
            ((@intFromPtr(bufs.do) & 15) == 0) and
            ((@intFromPtr(bufs.rel_states.?) & 15) == 0);

        // Stage 2: Atomic-free dK, dV (KV-tiled, GQA-accumulated)
        {
            var a_q = bufs.q;
            var a_k = bufs.k;
            var a_v = bufs.v;
            var a_do = bufs.do;
            var a_lse = bufs.lse;
            var a_db: *const anyopaque = bufs.d_buf;
            var a_rl = bufs.rel_logits;
            var a_rs = bufs.rel_states;
            var a_rp = bufs.rel_proj;
            var a_dk = bufs.dk;
            var a_dv = bufs.dv;
            var a_T = cfg.T;
            var a_Hq = cfg.H_q;
            var a_Hkv = cfg.H_kv;
            var a_D = cfg.D;
            var a_re = cfg.rel_extent;
            var a_dr = cfg.d_rel;
            var a_sw = eff_sw;
            var a_pp = eff_pin;
            var a_sc = eff_scale;
            const k_blocks = ceilDiv(cfg.T, 128);
            if (fast_bwd_d128_r16 and eff_sw == 0 and cfg.T <= 512 and cfg.H_q == cfg.H_kv * 3) {
                var params_st = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dk),
                    @ptrCast(&a_dv),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_re),
                    @ptrCast(&a_sc),
                };
                const k_blocks_st = ceilDiv(cfg.T, 16);
                try self.hip_ctx.launchKernel(self.fn_fa_bwd_dkv_smallt_gqa3_d128_r16, .{ cfg.H_kv, k_blocks_st, 1 }, .{ 96, 1, 1 }, 0, stream, &params_st);
            } else if (fast_bwd_d128_r16) {
                var params_fast = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dk),
                    @ptrCast(&a_dv),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_re),
                    @ptrCast(&a_sw),
                    @ptrCast(&a_sc),
                };
                const func = if (eff_sw == 0) self.fn_fa_bwd_dkv_global_d128_r16 else self.fn_fa_bwd_dkv_swa_d128_r16;
                try self.hip_ctx.launchKernel(func, .{ cfg.H_kv, k_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params_fast);
            } else {
                var params = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rl),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dk),
                    @ptrCast(&a_dv),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_D),
                    @ptrCast(&a_re),
                    @ptrCast(&a_dr),
                    @ptrCast(&a_sw),
                    @ptrCast(&a_pp),
                    @ptrCast(&a_sc),
                };
                try self.hip_ctx.launchKernel(self.fn_fa_bwd_dkv, .{ cfg.H_kv, k_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }
        }

        // Stage 3: Atomic-free dQ + d_rel_logits (or d_rel_states) (Q-tiled)
        {
            var a_q = bufs.q;
            var a_k = bufs.k;
            var a_v = bufs.v;
            var a_do = bufs.do;
            var a_lse = bufs.lse;
            var a_db: *const anyopaque = bufs.d_buf;
            var a_rl = bufs.rel_logits;
            var a_rs = bufs.rel_states;
            var a_rp = bufs.rel_proj;
            var a_dq = bufs.dq;
            var a_drl = bufs.d_rel_logits;
            var a_drs = bufs.d_rel_states;
            var a_T = cfg.T;
            var a_Hq = cfg.H_q;
            var a_Hkv = cfg.H_kv;
            var a_D = cfg.D;
            var a_re = cfg.rel_extent;
            var a_dr = cfg.d_rel;
            var a_sw = eff_sw;
            var a_pp = eff_pin;
            var a_sc = eff_scale;
            const q_blocks = ceilDiv(cfg.T, 128);
            if (fast_bwd_d128_r16 and eff_sw == 0 and cfg.T <= 512) {
                var params_st = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dq),
                    @ptrCast(&a_drs),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_re),
                    @ptrCast(&a_sc),
                };
                const q_blocks_st = ceilDiv(cfg.T, 32);
                try self.hip_ctx.launchKernel(self.fn_fa_bwd_dq_smallt_d128_r16, .{ cfg.H_q, q_blocks_st, 1 }, .{ 64, 1, 1 }, 0, stream, &params_st);
            } else if (fast_bwd_d128_r16) {
                var params_fast = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dq),
                    @ptrCast(&a_drs),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_re),
                    @ptrCast(&a_sw),
                    @ptrCast(&a_sc),
                };
                const func = if (eff_sw == 0) self.fn_fa_bwd_dq_global_d128_r16 else self.fn_fa_bwd_dq_swa_d128_r16;
                try self.hip_ctx.launchKernel(func, .{ cfg.H_q, q_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params_fast);
            } else {
                var params = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_do),
                    @ptrCast(&a_lse),
                    @ptrCast(&a_db),
                    @ptrCast(&a_rl),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_dq),
                    @ptrCast(&a_drl),
                    @ptrCast(&a_drs),
                    @ptrCast(&a_T),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_D),
                    @ptrCast(&a_re),
                    @ptrCast(&a_dr),
                    @ptrCast(&a_sw),
                    @ptrCast(&a_pp),
                    @ptrCast(&a_sc),
                };
                try self.hip_ctx.launchKernel(self.fn_fa_bwd_dq, .{ cfg.H_q, q_blocks, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }
        }
    }

    pub fn flashAttnDecode(
        self: *const AttnKernels,
        bufs: FlashAttnDecodeBuffers,
        cfg: FlashAttnDecodeConfig,
        stream: hipStream_t,
    ) Error!void {
        if (cfg.kv_len == 0 or cfg.H_q == 0 or cfg.H_kv == 0 or cfg.D == 0 or cfg.D > 128 or (cfg.H_q % cfg.H_kv != 0)) {
            return Error.InvalidConfig;
        }
        var a_q = bufs.q;
        var a_k = bufs.k_cache;
        var a_v = bufs.v_cache;
        var a_rl = bufs.rel_logits;
        var a_rs = bufs.rel_states;
        var a_rp = bufs.rel_proj;
        var a_sk = bufs.sink;
        var a_o = bufs.o;
        var a_kvlen = cfg.kv_len;
        var a_qpos = cfg.q_pos orelse (cfg.kv_len - 1);
        var a_Hq = cfg.H_q;
        var a_Hkv = cfg.H_kv;
        var a_D = cfg.D;
        var a_st = cfg.kv_stride_t orelse (cfg.H_kv * cfg.D);
        var a_sh = cfg.kv_stride_h orelse cfg.D;
        var a_re = cfg.rel_extent;
        var a_dr = cfg.d_rel;
        var a_sw = cfg.sliding_window;
        var a_pp = cfg.pinned_prefix_len;
        var a_sc = cfg.scale orelse (1.0 / @sqrt(@as(f32, @floatFromInt(cfg.D))));

        // Compute effective attended token count across (optional pinned prefix + sliding window)
        const max_j_excl: u32 = @min(a_qpos + 1, a_kvlen);
        const total_tokens: u32 = blk: {
            if (a_sw == 0) {
                break :blk max_j_excl;
            } else {
                const win_start_raw: u32 = if (a_qpos >= a_sw - 1) (a_qpos - (a_sw - 1)) else 0;
                const win_start: u32 = @min(win_start_raw, max_j_excl);
                const pin_end: u32 = @min(a_pp, max_j_excl);
                if (pin_end == 0) {
                    break :blk max_j_excl - win_start;
                } else if (pin_end >= win_start) {
                    break :blk max_j_excl;
                } else {
                    break :blk pin_end + (max_j_excl - win_start);
                }
            }
        };

        const has_explicit_rel = (bufs.rel_logits != null and a_re > 0);
        const has_fused_rel = (!has_explicit_rel and bufs.rel_states != null and bufs.rel_proj != null and a_re > 0 and a_dr > 0);
        const gqa3_splitk_ok =
            (total_tokens > 256) and
            (a_D == 128) and
            (a_Hq == a_Hkv * 3) and
            (!has_fused_rel or a_dr <= 16) and
            ((a_st & 7) == 0) and
            ((a_sh & 7) == 0) and
            ((@intFromPtr(bufs.q) & 15) == 0) and
            ((@intFromPtr(bufs.k_cache) & 15) == 0) and
            ((@intFromPtr(bufs.v_cache) & 15) == 0) and
            ((@intFromPtr(bufs.o) & 3) == 0);

        if (gqa3_splitk_ok) {
            // Saturate all 96 RDNA3 CUs:
            //   <= 1536 tokens (SWA-1024 / Pin256 in L3): 96 blocks (12 splits, 1 blk/CU -> 1 sRel tile, 2x less partial_O)
            //   1537..4095 tokens: 192 blocks (24 splits, 2 blk/CU)
            //   >= 4096 tokens (8K..64K GDDR6 streaming): 384 blocks (48 splits, 4 blk/CU)
            const target_blocks: u32 = if (total_tokens >= 4096) 384 else if (total_tokens > 1536) 192 else 96;
            const desired_splits: u32 = ceilDiv(target_blocks, a_Hkv);
            const max_by_tokens: u32 = total_tokens / 32;
            const max_by_scratch: u32 = DECODE_SCRATCH_MAX_SLOTS / a_Hq;
            const num_splits: u32 = @min(@min(desired_splits, max_by_tokens), @min(DECODE_MAX_SPLITS, max_by_scratch));

            if (num_splits > 1) {
                var a_po: *anyopaque = self.decode_scratch;
                var a_pm: *anyopaque = hip.ptrAdd(self.decode_scratch, DECODE_SCRATCH_O_BYTES).?;
                var a_pl: *anyopaque = hip.ptrAdd(self.decode_scratch, DECODE_SCRATCH_O_BYTES + DECODE_SCRATCH_M_BYTES).?;
                var a_splits: u32 = num_splits;

                var p1 = [_]?*anyopaque{
                    @ptrCast(&a_q),
                    @ptrCast(&a_k),
                    @ptrCast(&a_v),
                    @ptrCast(&a_rl),
                    @ptrCast(&a_rs),
                    @ptrCast(&a_rp),
                    @ptrCast(&a_po),
                    @ptrCast(&a_pm),
                    @ptrCast(&a_pl),
                    @ptrCast(&a_kvlen),
                    @ptrCast(&a_qpos),
                    @ptrCast(&a_Hkv),
                    @ptrCast(&a_st),
                    @ptrCast(&a_sh),
                    @ptrCast(&a_re),
                    @ptrCast(&a_dr),
                    @ptrCast(&a_sw),
                    @ptrCast(&a_pp),
                    @ptrCast(&a_splits),
                    @ptrCast(&a_sc),
                };
                try self.hip_ctx.launchKernel(self.fn_fa_decode_splitk_gqa3_d128, .{ a_Hkv, num_splits, 1 }, .{ 128, 1, 1 }, 0, stream, &p1);

                var a_po_c: *const anyopaque = a_po;
                var a_pm_c: *const anyopaque = a_pm;
                var a_pl_c: *const anyopaque = a_pl;
                var p2 = [_]?*anyopaque{
                    @ptrCast(&a_po_c),
                    @ptrCast(&a_pm_c),
                    @ptrCast(&a_pl_c),
                    @ptrCast(&a_sk),
                    @ptrCast(&a_o),
                    @ptrCast(&a_Hq),
                    @ptrCast(&a_D),
                    @ptrCast(&a_splits),
                };
                try self.hip_ctx.launchKernel(self.fn_fa_decode_reduce, .{ a_Hq, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &p2);
                return;
            }
        }

        var params = [_]?*anyopaque{
            @ptrCast(&a_q),
            @ptrCast(&a_k),
            @ptrCast(&a_v),
            @ptrCast(&a_rl),
            @ptrCast(&a_rs),
            @ptrCast(&a_rp),
            @ptrCast(&a_sk),
            @ptrCast(&a_o),
            @ptrCast(&a_kvlen),
            @ptrCast(&a_qpos),
            @ptrCast(&a_Hq),
            @ptrCast(&a_Hkv),
            @ptrCast(&a_D),
            @ptrCast(&a_st),
            @ptrCast(&a_sh),
            @ptrCast(&a_re),
            @ptrCast(&a_dr),
            @ptrCast(&a_sw),
            @ptrCast(&a_pp),
            @ptrCast(&a_sc),
        };
        try self.hip_ctx.launchKernel(self.fn_fa_decode, .{ cfg.H_q, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// 128K Chunked Global FlashAttention-2 Forward (RDNA3 WMMA, arbitrary `T_q`, `T_kv`, `q_offset`).
    pub fn flashAttnFwdGlobalKvChunk(
        self: *const AttnKernels,
        q: *const anyopaque,
        k: *const anyopaque,
        v: *const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        sink: ?*const anyopaque,
        o: *anyopaque,
        lse: ?*anyopaque,
        T_q: u32,
        T_kv: u32,
        q_offset: u32,
        H_q: u32,
        H_kv: u32,
        rel_extent: u32,
        scale: f32,
        sink_is_th: bool,
        stream: hipStream_t,
    ) Error!void {
        if (T_q == 0 or T_kv == 0 or H_q == 0 or H_kv == 0) return;
        var a_q = q;
        var a_k = k;
        var a_v = v;
        var a_rs = rel_states;
        var a_rp = rel_proj;
        var a_sk = sink;
        var a_o = o;
        var a_lse = lse;
        var a_tq = T_q;
        var a_tkv = T_kv;
        var a_qoff = q_offset;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_re = rel_extent;
        var a_sc = scale;
        var a_sth: u32 = if (sink_is_th) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&a_q),    @ptrCast(&a_k),   @ptrCast(&a_v),
            @ptrCast(&a_rs),   @ptrCast(&a_rp),  @ptrCast(&a_sk),
            @ptrCast(&a_o),    @ptrCast(&a_lse), @ptrCast(&a_tq),
            @ptrCast(&a_tkv),  @ptrCast(&a_qoff), @ptrCast(&a_hq),
            @ptrCast(&a_hkv),  @ptrCast(&a_re),  @ptrCast(&a_sc),
            @ptrCast(&a_sth),
        };
        const gy = ceilDiv(T_q, 128);
        try self.hip_ctx.launchKernel(self.fn_fa_fwd_global_kv_chunk_d128_r16, .{ H_q, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// 128K Chunked SWA FlashAttention-2 Forward (RDNA3 WMMA, arbitrary `T_q`, `T_kv`, `q_offset`, `sliding_window`, `pinned_prefix_len`).
    pub fn flashAttnFwdSwaKvChunk(
        self: *const AttnKernels,
        q: *const anyopaque,
        k: *const anyopaque,
        v: *const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        sink: ?*const anyopaque,
        o: *anyopaque,
        lse: ?*anyopaque,
        T_q: u32,
        T_kv: u32,
        q_offset: u32,
        H_q: u32,
        H_kv: u32,
        rel_extent: u32,
        sliding_window: u32,
        pinned_prefix_len: u32,
        scale: f32,
        sink_is_th: bool,
        stream: hipStream_t,
    ) Error!void {
        if (T_q == 0 or T_kv == 0 or H_q == 0 or H_kv == 0) return;
        var a_q = q;
        var a_k = k;
        var a_v = v;
        var a_rs = rel_states;
        var a_rp = rel_proj;
        var a_sk = sink;
        var a_o = o;
        var a_lse = lse;
        var a_tq = T_q;
        var a_tkv = T_kv;
        var a_qoff = q_offset;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_re = rel_extent;
        var a_sw = sliding_window;
        var a_pp = pinned_prefix_len;
        var a_sc = scale;
        var a_sth: u32 = if (sink_is_th) 1 else 0;
        var params = [_]?*anyopaque{
            @ptrCast(&a_q),    @ptrCast(&a_k),   @ptrCast(&a_v),
            @ptrCast(&a_rs),   @ptrCast(&a_rp),  @ptrCast(&a_sk),
            @ptrCast(&a_o),    @ptrCast(&a_lse), @ptrCast(&a_tq),
            @ptrCast(&a_tkv),  @ptrCast(&a_qoff), @ptrCast(&a_hq),
            @ptrCast(&a_hkv),  @ptrCast(&a_re),  @ptrCast(&a_sw),
            @ptrCast(&a_pp),   @ptrCast(&a_sc),  @ptrCast(&a_sth),
        };
        const gy = ceilDiv(T_q, 128);
        try self.hip_ctx.launchKernel(self.fn_fa_fwd_swa_kv_chunk_d128_r16, .{ H_q, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// Preprocess `D_i = dot(dO_i, O_i)` and optional `d_sink_i = -exp(sink_i - LSE_i) * D_i` for a query tile.
    pub fn flashAttnBwdPreprocess(
        self: *const AttnKernels,
        o: *const anyopaque,
        do: *const anyopaque,
        lse: *const anyopaque,
        sink: ?*const anyopaque,
        d_buf: *anyopaque,
        d_sink: ?*anyopaque,
        T_q: u32,
        H_q: u32,
        D: u32,
        stream: hipStream_t,
    ) Error!void {
        if (T_q == 0 or H_q == 0) return;
        var a_o = o;
        var a_do = do;
        var a_lse = lse;
        var a_sk = sink;
        var a_db = d_buf;
        var a_dsk = d_sink;
        var a_t = T_q;
        var a_hq = H_q;
        var a_d = D;
        var params = [_]?*anyopaque{
            @ptrCast(&a_o),   @ptrCast(&a_do),  @ptrCast(&a_lse),
            @ptrCast(&a_sk),  @ptrCast(&a_db),  @ptrCast(&a_dsk),
            @ptrCast(&a_t),   @ptrCast(&a_hq),  @ptrCast(&a_d),
        };
        const blocks = ceilDiv(H_q * T_q, 8);
        try self.hip_ctx.launchKernel(self.fn_fa_bwd_preprocess, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// 128K Tiled FlashAttention-2 Backward dQ + d_rel_states (RDNA3 WMMA, Global or SWA with optional pinned prefix).
    pub fn flashAttnBwdDqKvChunk(
        self: *const AttnKernels,
        q: *const anyopaque,
        k: *const anyopaque,
        v: *const anyopaque,
        do: *const anyopaque,
        lse: *const anyopaque,
        d_buf: *const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        dq: *anyopaque,
        d_rel_states: ?*anyopaque,
        T_q: u32,
        T_kv: u32,
        q_offset: u32,
        H_q: u32,
        H_kv: u32,
        rel_extent: u32,
        sliding_window: u32,
        pinned_prefix_len: u32,
        scale: f32,
        stream: hipStream_t,
    ) Error!void {
        if (T_q == 0 or T_kv == 0 or H_q == 0 or H_kv == 0) return;
        var a_q = q;
        var a_k = k;
        var a_v = v;
        var a_do = do;
        var a_lse = lse;
        var a_db = d_buf;
        var a_rs = rel_states;
        var a_rp = rel_proj;
        var a_dq = dq;
        var a_drs = d_rel_states;
        var a_tq = T_q;
        var a_tkv = T_kv;
        var a_qoff = q_offset;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_re = rel_extent;
        var a_sw = sliding_window;
        var a_pp = pinned_prefix_len;
        var a_sc = scale;
        const gy = ceilDiv(T_q, 128);
        if (sliding_window > 0) {
            var params = [_]?*anyopaque{
                @ptrCast(&a_q),   @ptrCast(&a_k),    @ptrCast(&a_v),
                @ptrCast(&a_do),  @ptrCast(&a_lse),  @ptrCast(&a_db),
                @ptrCast(&a_rs),  @ptrCast(&a_rp),   @ptrCast(&a_dq),
                @ptrCast(&a_drs), @ptrCast(&a_tq),   @ptrCast(&a_tkv),
                @ptrCast(&a_qoff), @ptrCast(&a_hq),  @ptrCast(&a_hkv),
                @ptrCast(&a_re),  @ptrCast(&a_sw),   @ptrCast(&a_pp),
                @ptrCast(&a_sc),
            };
            try self.hip_ctx.launchKernel(self.fn_fa_bwd_dq_swa_kv_chunk_d128_r16, .{ H_q, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        } else {
            var params = [_]?*anyopaque{
                @ptrCast(&a_q),   @ptrCast(&a_k),    @ptrCast(&a_v),
                @ptrCast(&a_do),  @ptrCast(&a_lse),  @ptrCast(&a_db),
                @ptrCast(&a_rs),  @ptrCast(&a_rp),   @ptrCast(&a_dq),
                @ptrCast(&a_drs), @ptrCast(&a_tq),   @ptrCast(&a_tkv),
                @ptrCast(&a_qoff), @ptrCast(&a_hq),  @ptrCast(&a_hkv),
                @ptrCast(&a_re),  @ptrCast(&a_sc),
            };
            try self.hip_ctx.launchKernel(self.fn_fa_bwd_dq_global_kv_chunk_d128_r16, .{ H_q, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    /// 128K Tiled FlashAttention-2 Backward dK/dV FP32 accumulation (RDNA3 WMMA, Global or SWA with optional pinned prefix, zero atomics).
    pub fn flashAttnBwdDkvChunkF32(
        self: *const AttnKernels,
        q: *const anyopaque,
        k: *const anyopaque,
        v: *const anyopaque,
        do: *const anyopaque,
        lse: *const anyopaque,
        d_buf: *const anyopaque,
        rel_states: ?*const anyopaque,
        rel_proj: ?*const anyopaque,
        dk_f32: *anyopaque,
        dv_f32: *anyopaque,
        T_q: u32,
        q_offset: u32,
        T_k: u32,
        k_offset: u32,
        H_q: u32,
        H_kv: u32,
        rel_extent: u32,
        sliding_window: u32,
        pinned_prefix_len: u32,
        scale: f32,
        accumulate: bool,
        stream: hipStream_t,
    ) Error!void {
        if (T_q == 0 or T_k == 0 or H_q == 0 or H_kv == 0) return;
        var a_q = q;
        var a_k = k;
        var a_v = v;
        var a_do = do;
        var a_lse = lse;
        var a_db = d_buf;
        var a_rs = rel_states;
        var a_rp = rel_proj;
        var a_dk = dk_f32;
        var a_dv = dv_f32;
        var a_tq = T_q;
        var a_qoff = q_offset;
        var a_tk = T_k;
        var a_koff = k_offset;
        var a_hq = H_q;
        var a_hkv = H_kv;
        var a_re = rel_extent;
        var a_sw = sliding_window;
        var a_pp = pinned_prefix_len;
        var a_sc = scale;
        var a_acc: u32 = if (accumulate) 1 else 0;
        const gy = ceilDiv(T_k, 128);
        if (sliding_window > 0) {
            var params = [_]?*anyopaque{
                @ptrCast(&a_q),   @ptrCast(&a_k),    @ptrCast(&a_v),
                @ptrCast(&a_do),  @ptrCast(&a_lse),  @ptrCast(&a_db),
                @ptrCast(&a_rs),  @ptrCast(&a_rp),   @ptrCast(&a_dk),
                @ptrCast(&a_dv),  @ptrCast(&a_tq),   @ptrCast(&a_qoff),
                @ptrCast(&a_tk),  @ptrCast(&a_koff), @ptrCast(&a_hq),
                @ptrCast(&a_hkv), @ptrCast(&a_re),   @ptrCast(&a_sw),
                @ptrCast(&a_pp),  @ptrCast(&a_sc),   @ptrCast(&a_acc),
            };
            try self.hip_ctx.launchKernel(self.fn_fa_bwd_dkv_swa_chunk_f32_d128_r16, .{ H_kv, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        } else {
            var params = [_]?*anyopaque{
                @ptrCast(&a_q),   @ptrCast(&a_k),    @ptrCast(&a_v),
                @ptrCast(&a_do),  @ptrCast(&a_lse),  @ptrCast(&a_db),
                @ptrCast(&a_rs),  @ptrCast(&a_rp),   @ptrCast(&a_dk),
                @ptrCast(&a_dv),  @ptrCast(&a_tq),   @ptrCast(&a_qoff),
                @ptrCast(&a_tk),  @ptrCast(&a_koff), @ptrCast(&a_hq),
                @ptrCast(&a_hkv), @ptrCast(&a_re),   @ptrCast(&a_sc),
                @ptrCast(&a_acc),
            };
            try self.hip_ctx.launchKernel(self.fn_fa_bwd_dkv_global_chunk_f32_d128_r16, .{ H_kv, gy, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }
};
