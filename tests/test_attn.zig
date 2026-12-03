const std = @import("std");
const rocm = @import("rocm");
const attn = @import("kernels_attn");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const AttnKernels = attn.AttnKernels;
const f32ToBf16 = rocm.f32ToBf16;
const bf16ToF32 = rocm.bf16ToF32;

const SharedGpu = struct {
    hip: Hip,
    rtc: HipRtc,
    kernels: AttnKernels,

    var instance: ?SharedGpu = null;

    fn get() !*SharedGpu {
        if (instance == null) {
            const h = try Hip.init();
            try h.initDevice(0);
            const r = try HipRtc.init();
            instance = .{
                .hip = h,
                .rtc = r,
                .kernels = undefined,
            };
            instance.?.kernels = try AttnKernels.init(&instance.?.hip, &instance.?.rtc, std.testing.allocator);
        }
        return &instance.?;
    }
};

fn randF32(rng: *std.Random.DefaultPrng, scale: f32) f32 {
    const r = rng.random().float(f32);
    return (r * 2.0 - 1.0) * scale;
}

fn fillRandomBf16(rng: *std.Random.DefaultPrng, dst: []u16, scale: f32) void {
    for (dst) |*v| {
        v.* = f32ToBf16(randF32(rng, scale));
    }
}

fn fillRandomF32(rng: *std.Random.DefaultPrng, dst: []f32, scale: f32) void {
    for (dst) |*v| {
        v.* = randF32(rng, scale);
    }
}

fn allocAndCopyHtoD(hip: *const Hip, comptime T: type, src: []const T) !*anyopaque {
    const bytes = src.len * @sizeOf(T);
    const dev = try hip.malloc(bytes);
    errdefer hip.free(dev) catch {};
    try hip.memcpyHtoD(dev, std.mem.sliceAsBytes(src));
    return dev;
}

fn copyDtoH(hip: *const Hip, comptime T: type, dst: []T, src: *const anyopaque) !void {
    try hip.memcpyDtoH(std.mem.sliceAsBytes(dst), src);
}

const ErrStats = struct {
    max_abs: f32,
    rel_l2: f32,
};

fn compareBf16ToRef(got_bf16: []const u16, ref_f32: []const f32) ErrStats {
    std.debug.assert(got_bf16.len == ref_f32.len);
    var max_abs: f32 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got_bf16, ref_f32) |g_b, r| {
        const g = bf16ToF32(g_b);
        const diff = @abs(g - r);
        if (diff > max_abs) max_abs = diff;
        const d64 = @as(f64, g) - @as(f64, r);
        diff_sq += d64 * d64;
        ref_sq += @as(f64, r) * @as(f64, r);
    }
    const rel_l2: f32 = @floatCast(@sqrt(diff_sq) / (@sqrt(ref_sq) + 1e-12));
    return .{ .max_abs = max_abs, .rel_l2 = rel_l2 };
}

fn compareF32ToRef(got: []const f32, ref: []const f32) ErrStats {
    std.debug.assert(got.len == ref.len);
    var max_abs: f32 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got, ref) |g, r| {
        const diff = @abs(g - r);
        if (diff > max_abs) max_abs = diff;
        const d64 = @as(f64, g) - @as(f64, r);
        diff_sq += d64 * d64;
        ref_sq += @as(f64, r) * @as(f64, r);
    }
    const rel_l2: f32 = @floatCast(@sqrt(diff_sq) / (@sqrt(ref_sq) + 1e-12));
    return .{ .max_abs = max_abs, .rel_l2 = rel_l2 };
}

// ============================================================================
// Test 1: Weighted RMSNorm (D=2304) & Unweighted V-RMSNorm (D=128) Fwd + Bwd
// ============================================================================

test "Weighted RMSNorm & Unweighted V-RMSNorm fwd+bwd on RX 7900 XTX" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x1111_2222);

    // 1A: Weighted RMSNorm (N=19, D=2304, eps=1e-6)
    {
        const N: u32 = 19;
        const D: u32 = 2304;
        const eps: f32 = 1e-6;

        const h_x = try alloc.alloc(u16, N * D);
        defer alloc.free(h_x);
        const h_w = try alloc.alloc(u16, D);
        defer alloc.free(h_w);
        const h_dy = try alloc.alloc(u16, N * D);
        defer alloc.free(h_dy);
        fillRandomBf16(&rng, h_x, 2.0);
        fillRandomBf16(&rng, h_w, 1.5);
        fillRandomBf16(&rng, h_dy, 1.0);

        const ref_y = try alloc.alloc(f32, N * D);
        defer alloc.free(ref_y);
        const ref_inv = try alloc.alloc(f32, N);
        defer alloc.free(ref_inv);
        const ref_dx = try alloc.alloc(f32, N * D);
        defer alloc.free(ref_dx);
        const ref_dw = try alloc.alloc(f32, D);
        defer alloc.free(ref_dw);
        @memset(ref_dw, 0.0);

        for (0..N) |n| {
            var sq: f64 = 0.0;
            for (0..D) |d| {
                const xv = bf16ToF32(h_x[n * D + d]);
                sq += @as(f64, xv) * @as(f64, xv);
            }
            const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(D)) + @as(f64, eps)));
            ref_inv[n] = inv_rms;

            var dot: f64 = 0.0;
            for (0..D) |d| {
                const xv = bf16ToF32(h_x[n * D + d]);
                const wv = bf16ToF32(h_w[d]);
                const dyv = bf16ToF32(h_dy[n * D + d]);
                const xhat = xv * inv_rms;
                ref_y[n * D + d] = xhat * wv;
                dot += @as(f64, dyv * wv) * @as(f64, xhat);
                ref_dw[d] += dyv * xhat;
            }
            const mean_dot: f32 = @floatCast(dot / @as(f64, @floatFromInt(D)));
            for (0..D) |d| {
                const xv = bf16ToF32(h_x[n * D + d]);
                const wv = bf16ToF32(h_w[d]);
                const dyv = bf16ToF32(h_dy[n * D + d]);
                ref_dx[n * D + d] = inv_rms * (dyv * wv - (xv * inv_rms) * mean_dot);
            }
        }

        const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
        defer gpu.hip.free(d_x) catch {};
        const d_w = try allocAndCopyHtoD(&gpu.hip, u16, h_w);
        defer gpu.hip.free(d_w) catch {};
        const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
        defer gpu.hip.free(d_dy) catch {};
        const d_y = try gpu.hip.malloc(N * D * @sizeOf(u16));
        defer gpu.hip.free(d_y) catch {};
        const d_inv = try gpu.hip.malloc(N * @sizeOf(f32));
        defer gpu.hip.free(d_inv) catch {};
        const d_dx = try gpu.hip.malloc(N * D * @sizeOf(u16));
        defer gpu.hip.free(d_dx) catch {};
        const d_dw = try gpu.hip.malloc(D * @sizeOf(f32));
        defer gpu.hip.free(d_dw) catch {};

        try gpu.kernels.rmsNormFwd(d_x, d_w, null, d_y, d_inv, N, D, eps, null);
        try gpu.kernels.rmsNormBwd(d_dy, d_x, d_w, null, d_inv, d_dx, d_dw, N, D, eps, null);
        try gpu.hip.deviceSynchronize();

        const got_y = try alloc.alloc(u16, N * D);
        defer alloc.free(got_y);
        const got_inv = try alloc.alloc(f32, N);
        defer alloc.free(got_inv);
        const got_dx = try alloc.alloc(u16, N * D);
        defer alloc.free(got_dx);
        const got_dw = try alloc.alloc(f32, D);
        defer alloc.free(got_dw);

        try copyDtoH(&gpu.hip, u16, got_y, d_y);
        try copyDtoH(&gpu.hip, f32, got_inv, d_inv);
        try copyDtoH(&gpu.hip, u16, got_dx, d_dx);
        try copyDtoH(&gpu.hip, f32, got_dw, d_dw);

        const st_y = compareBf16ToRef(got_y, ref_y);
        const st_inv = compareF32ToRef(got_inv, ref_inv);
        const st_dx = compareBf16ToRef(got_dx, ref_dx);
        const st_dw = compareF32ToRef(got_dw, ref_dw);

        try std.testing.expect(st_y.rel_l2 < 5e-3);
        try std.testing.expect(st_inv.max_abs < 1e-5);
        try std.testing.expect(st_dx.rel_l2 < 5e-3);
        try std.testing.expect(st_dw.rel_l2 < 1e-4);
    }

    // 1B: Unweighted V-RMSNorm (T=64, H_kv=8 -> N=512, D=128)
    {
        const N: u32 = 512;
        const D: u32 = 128;
        const eps: f32 = 1e-6;

        const h_x = try alloc.alloc(u16, N * D);
        defer alloc.free(h_x);
        const h_dy = try alloc.alloc(u16, N * D);
        defer alloc.free(h_dy);
        fillRandomBf16(&rng, h_x, 3.0);
        fillRandomBf16(&rng, h_dy, 1.0);

        const ref_y = try alloc.alloc(f32, N * D);
        defer alloc.free(ref_y);
        const ref_dx = try alloc.alloc(f32, N * D);
        defer alloc.free(ref_dx);

        for (0..N) |n| {
            var sq: f64 = 0.0;
            for (0..D) |d| {
                const xv = bf16ToF32(h_x[n * D + d]);
                sq += @as(f64, xv) * @as(f64, xv);
            }
            const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(D)) + @as(f64, eps)));
            var dot: f64 = 0.0;
            for (0..D) |d| {
                const xhat = bf16ToF32(h_x[n * D + d]) * inv_rms;
                ref_y[n * D + d] = xhat;
                dot += @as(f64, bf16ToF32(h_dy[n * D + d])) * @as(f64, xhat);
            }
            const mean_dot: f32 = @floatCast(dot / @as(f64, @floatFromInt(D)));
            for (0..D) |d| {
                const xhat = bf16ToF32(h_x[n * D + d]) * inv_rms;
                ref_dx[n * D + d] = inv_rms * (bf16ToF32(h_dy[n * D + d]) - xhat * mean_dot);
            }
        }

        const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
        defer gpu.hip.free(d_x) catch {};
        const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
        defer gpu.hip.free(d_dy) catch {};
        const d_y = try gpu.hip.malloc(N * D * @sizeOf(u16));
        defer gpu.hip.free(d_y) catch {};
        const d_dx = try gpu.hip.malloc(N * D * @sizeOf(u16));
        defer gpu.hip.free(d_dx) catch {};

        try gpu.kernels.vRmsNormFwd(d_x, d_y, null, N, D, eps, null);
        try gpu.kernels.vRmsNormBwd(d_dy, d_x, null, d_dx, N, D, eps, null);
        try gpu.hip.deviceSynchronize();

        const got_y = try alloc.alloc(u16, N * D);
        defer alloc.free(got_y);
        const got_dx = try alloc.alloc(u16, N * D);
        defer alloc.free(got_dx);
        try copyDtoH(&gpu.hip, u16, got_y, d_y);
        try copyDtoH(&gpu.hip, u16, got_dx, d_dx);

        try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
        try std.testing.expect(compareBf16ToRef(got_dx, ref_dx).rel_l2 < 5e-3);
    }
}

// ============================================================================
// Test 2: L2Clip / ScaledL2Clip / LogScaledL2Clip (crossing pos=8192) Fwd + Bwd
// ============================================================================

test "L2Clip, ScaledL2Clip & LogScaledL2Clip fwd+bwd on RX 7900 XTX" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x3333_4444);

    // Test both Q-style (D=128, threshold=22.627417, log_scale crossing 8192) and Rel-style (D=16, threshold=8.0)
    const cases = [_]struct {
        T: u32,
        H: u32,
        D: u32,
        thr: f32,
        scaled: bool,
        use_log: bool,
        pos_offset: u32,
    }{
        .{ .T = 32, .H = 8, .D = 128, .thr = attn.QK_L2_CLIP_THRESHOLD, .scaled = false, .use_log = false, .pos_offset = 0 },
        .{ .T = 32, .H = 24, .D = 128, .thr = attn.QK_L2_CLIP_THRESHOLD, .scaled = true, .use_log = true, .pos_offset = 8180 },
        .{ .T = 24, .H = 24, .D = 16, .thr = attn.REL_L2_CLIP_THRESHOLD, .scaled = true, .use_log = true, .pos_offset = 16384 },
    };

    for (cases) |c| {
        const total = c.T * c.H * c.D;
        const h_x = try alloc.alloc(u16, total);
        defer alloc.free(h_x);
        const h_dy = try alloc.alloc(u16, total);
        defer alloc.free(h_dy);
        const h_scale = try alloc.alloc(u16, c.H * c.D);
        defer alloc.free(h_scale);

        // Mix large (clipped) and small (unclipped) norms across tokens
        for (0..c.T) |t| {
            const amp: f32 = if (t % 2 == 0) 4.0 else 0.5;
            for (0..c.H * c.D) |k| {
                h_x[t * c.H * c.D + k] = f32ToBf16(randF32(&rng, amp));
            }
        }
        fillRandomBf16(&rng, h_dy, 1.0);
        fillRandomBf16(&rng, h_scale, 1.5);

        const ref_y = try alloc.alloc(f32, total);
        defer alloc.free(ref_y);
        const ref_dx = try alloc.alloc(f32, total);
        defer alloc.free(ref_dx);
        const ref_dscale = try alloc.alloc(f32, c.H * c.D);
        defer alloc.free(ref_dscale);
        @memset(ref_dscale, 0.0);

        for (0..c.T) |t| {
            const pos: u32 = @as(u32, @intCast(t)) + c.pos_offset;
            const ratio: f32 = @as(f32, @floatFromInt(pos + 1)) / attn.DEFAULT_LOG_N_FLOOR;
            const tau: f32 = if (c.use_log and ratio > 1.0)
                1.0 + attn.DEFAULT_LOG_ALPHA * @log(ratio)
            else
                1.0;

            for (0..c.H) |h| {
                const base = (t * c.H + h) * c.D;
                var sq: f64 = 0.0;
                var dot: f64 = 0.0;
                for (0..c.D) |d| {
                    const xv = bf16ToF32(h_x[base + d]);
                    const sv = if (c.scaled) bf16ToF32(h_scale[h * c.D + d]) else 1.0;
                    const u = xv * sv;
                    const dy_eff = bf16ToF32(h_dy[base + d]) * tau;
                    sq += @as(f64, u) * @as(f64, u);
                    dot += @as(f64, dy_eff) * @as(f64, u);
                }
                const norm: f32 = @floatCast(@sqrt(sq));
                const raw_factor = c.thr / (norm + 1e-6);
                const clipped = raw_factor < 1.0;
                const factor = if (clipped) raw_factor else 1.0;
                const coeff: f32 = if (clipped) @floatCast(dot / (@as(f64, norm) * (@as(f64, norm) + 1e-6))) else 0.0;

                for (0..c.D) |d| {
                    const xv = bf16ToF32(h_x[base + d]);
                    const sv = if (c.scaled) bf16ToF32(h_scale[h * c.D + d]) else 1.0;
                    const u = xv * sv;
                    const dy_eff = bf16ToF32(h_dy[base + d]) * tau;
                    ref_y[base + d] = u * factor * tau;
                    const du = if (clipped) raw_factor * (dy_eff - coeff * u) else dy_eff;
                    ref_dx[base + d] = du * sv;
                    ref_dscale[h * c.D + d] += du * xv;
                }
            }
        }

        const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
        defer gpu.hip.free(d_x) catch {};
        const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
        defer gpu.hip.free(d_dy) catch {};
        const d_scale = try allocAndCopyHtoD(&gpu.hip, u16, h_scale);
        defer gpu.hip.free(d_scale) catch {};
        const d_y = try gpu.hip.malloc(total * @sizeOf(u16));
        defer gpu.hip.free(d_y) catch {};
        const d_dx = try gpu.hip.malloc(total * @sizeOf(u16));
        defer gpu.hip.free(d_dx) catch {};
        const d_dscale = try gpu.hip.malloc(c.H * c.D * @sizeOf(f32));
        defer gpu.hip.free(d_dscale) catch {};

        const cfg = attn.L2ClipConfig{
            .T = c.T,
            .H = c.H,
            .D = c.D,
            .threshold = c.thr,
            .use_log_scale = c.use_log,
            .pos_offset = c.pos_offset,
        };
        const sc_ptr: ?*const anyopaque = if (c.scaled) d_scale else null;
        const dsc_ptr: ?*anyopaque = if (c.scaled) d_dscale else null;

        try gpu.kernels.l2ClipFwd(d_x, sc_ptr, null, null, d_y, cfg, null);
        try gpu.kernels.l2ClipBwd(d_dy, d_x, sc_ptr, null, null, d_dx, dsc_ptr, cfg, null);
        try gpu.hip.deviceSynchronize();

        const got_y = try alloc.alloc(u16, total);
        defer alloc.free(got_y);
        const got_dx = try alloc.alloc(u16, total);
        defer alloc.free(got_dx);
        try copyDtoH(&gpu.hip, u16, got_y, d_y);
        try copyDtoH(&gpu.hip, u16, got_dx, d_dx);

        try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
        try std.testing.expect(compareBf16ToRef(got_dx, ref_dx).rel_l2 < 5e-3);

        if (c.scaled) {
            const got_ds = try alloc.alloc(f32, c.H * c.D);
            defer alloc.free(got_ds);
            try copyDtoH(&gpu.hip, f32, got_ds, d_dscale);
            try std.testing.expect(compareF32ToRef(got_ds, ref_dscale).rel_l2 < 1e-4);
        }
    }
}

// ============================================================================
// Test 3: Static & Dynamic 4-Tap Causal sconv (Fwd + Bwd + Decode State)
// ============================================================================

test "Static & Dynamic 4-tap causal sconv fwd+bwd+state on RX 7900 XTX" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x5555_6666);

    // 3A: Static 4-tap causal sconv (T=48, C=1024, K=4)
    {
        const T: u32 = 48;
        const C: u32 = 1024;
        const K: u32 = 4;
        const inv_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(K + 1)));

        const h_x = try alloc.alloc(u16, T * C);
        defer alloc.free(h_x);
        const h_w = try alloc.alloc(f32, C * K);
        defer alloc.free(h_w);
        const h_dy = try alloc.alloc(u16, T * C);
        defer alloc.free(h_dy);
        fillRandomBf16(&rng, h_x, 1.5);
        fillRandomF32(&rng, h_w, 0.5);
        fillRandomBf16(&rng, h_dy, 1.0);

        const ref_y = try alloc.alloc(f32, T * C);
        defer alloc.free(ref_y);
        const ref_dx = try alloc.alloc(f32, T * C);
        defer alloc.free(ref_dx);
        const ref_dw = try alloc.alloc(f32, C * K);
        defer alloc.free(ref_dw);
        @memset(ref_dw, 0.0);

        for (0..T) |t| {
            for (0..C) |c| {
                var acc: f32 = bf16ToF32(h_x[t * C + c]);
                for (0..K) |lag| {
                    if (t >= lag) {
                        const wv = h_w[c * K + (K - 1 - lag)];
                        acc += wv * bf16ToF32(h_x[(t - lag) * C + c]);
                    }
                }
                ref_y[t * C + c] = acc * inv_s;

                var dacc: f32 = bf16ToF32(h_dy[t * C + c]);
                for (0..K) |lag| {
                    if (t + lag < T) {
                        const wv = h_w[c * K + (K - 1 - lag)];
                        dacc += wv * bf16ToF32(h_dy[(t + lag) * C + c]);
                    }
                }
                ref_dx[t * C + c] = dacc * inv_s;
            }
        }
        for (0..C) |c| {
            for (0..K) |k| {
                const lag = K - 1 - k;
                var acc: f64 = 0.0;
                for (lag..T) |t| {
                    acc += @as(f64, bf16ToF32(h_dy[t * C + c])) * @as(f64, bf16ToF32(h_x[(t - lag) * C + c]));
                }
                ref_dw[c * K + k] = @floatCast(acc * @as(f64, inv_s));
            }
        }

        const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
        defer gpu.hip.free(d_x) catch {};
        const d_w = try allocAndCopyHtoD(&gpu.hip, f32, h_w);
        defer gpu.hip.free(d_w) catch {};
        const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
        defer gpu.hip.free(d_dy) catch {};
        const d_y = try gpu.hip.malloc(T * C * @sizeOf(u16));
        defer gpu.hip.free(d_y) catch {};
        const d_dx = try gpu.hip.malloc(T * C * @sizeOf(u16));
        defer gpu.hip.free(d_dx) catch {};
        const d_dw = try gpu.hip.malloc(C * K * @sizeOf(f32));
        defer gpu.hip.free(d_dw) catch {};

        try gpu.kernels.sconvStaticFwd(d_x, null, d_w, null, d_y, null, T, C, K, null);
        try gpu.kernels.sconvStaticBwd(d_dy, d_x, null, d_w, d_dx, d_dw, T, C, K, null);
        try gpu.hip.deviceSynchronize();

        const got_y = try alloc.alloc(u16, T * C);
        defer alloc.free(got_y);
        const got_dx = try alloc.alloc(u16, T * C);
        defer alloc.free(got_dx);
        const got_dw = try alloc.alloc(f32, C * K);
        defer alloc.free(got_dw);
        try copyDtoH(&gpu.hip, u16, got_y, d_y);
        try copyDtoH(&gpu.hip, u16, got_dx, d_dx);
        try copyDtoH(&gpu.hip, f32, got_dw, d_dw);

        try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
        try std.testing.expect(compareBf16ToRef(got_dx, ref_dx).rel_l2 < 5e-3);
        try std.testing.expect(compareF32ToRef(got_dw, ref_dw).rel_l2 < 1e-4);

        // Verify incremental state continuity: prefill [0..T-1) then decode [T-1] matches full!
        const d_state = try gpu.hip.malloc((K - 1) * C * @sizeOf(f32));
        defer gpu.hip.free(d_state) catch {};
        const d_y_part = try gpu.hip.malloc(T * C * @sizeOf(u16));
        defer gpu.hip.free(d_y_part) catch {};
        try gpu.kernels.sconvStaticFwd(d_x, null, d_w, null, d_y_part, d_state, T - 1, C, K, null);
        const x_last = rocm.hip.constPtrAdd(d_x, (T - 1) * C * @sizeOf(u16)).?;
        const y_last = rocm.hip.ptrAdd(d_y_part, (T - 1) * C * @sizeOf(u16)).?;
        try gpu.kernels.sconvStaticFwd(x_last, null, d_w, d_state, y_last, null, 1, C, K, null);
        try gpu.hip.deviceSynchronize();

        const got_y_part = try alloc.alloc(u16, T * C);
        defer alloc.free(got_y_part);
        try copyDtoH(&gpu.hip, u16, got_y_part, d_y_part);
        try std.testing.expectEqualSlices(u16, got_y, got_y_part);
    }

    // 3B: Dynamic 4-tap causal sconv (T=48, H=8, D_h=128, K=4)
    {
        const T: u32 = 48;
        const H: u32 = 8;
        const D_h: u32 = 128;
        const C: u32 = H * D_h;
        const K: u32 = 4;
        const inv_s: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * K + 1)));

        const h_x = try alloc.alloc(u16, T * C);
        defer alloc.free(h_x);
        const h_sw = try alloc.alloc(u16, K * C);
        defer alloc.free(h_sw);
        const h_dyn = try alloc.alloc(u16, T * H * K);
        defer alloc.free(h_dyn);
        const h_dy = try alloc.alloc(u16, T * C);
        defer alloc.free(h_dy);
        fillRandomBf16(&rng, h_x, 1.5);
        fillRandomBf16(&rng, h_sw, 0.4);
        fillRandomBf16(&rng, h_dyn, 0.4);
        fillRandomBf16(&rng, h_dy, 1.0);

        const ref_y = try alloc.alloc(f32, T * C);
        defer alloc.free(ref_y);
        const ref_dx = try alloc.alloc(f32, T * C);
        defer alloc.free(ref_dx);
        const ref_ddyn = try alloc.alloc(f32, T * H * K);
        defer alloc.free(ref_ddyn);
        const ref_dsw = try alloc.alloc(f32, K * C);
        defer alloc.free(ref_dsw);
        @memset(ref_ddyn, 0.0);
        @memset(ref_dsw, 0.0);

        for (0..T) |t| {
            for (0..H) |h| {
                for (0..D_h) |d| {
                    const c = h * D_h + d;
                    var acc: f32 = bf16ToF32(h_x[t * C + c]);
                    for (0..K) |l| {
                        if (t >= l) {
                            const weff = bf16ToF32(h_sw[l * C + c]) + bf16ToF32(h_dyn[(t * H + h) * K + l]);
                            acc += weff * bf16ToF32(h_x[(t - l) * C + c]);
                            ref_ddyn[(t * H + h) * K + l] += bf16ToF32(h_dy[t * C + c]) * bf16ToF32(h_x[(t - l) * C + c]) * inv_s;
                            ref_dsw[l * C + c] += bf16ToF32(h_dy[t * C + c]) * bf16ToF32(h_x[(t - l) * C + c]) * inv_s;
                        }
                    }
                    ref_y[t * C + c] = acc * inv_s;

                    var dacc: f32 = bf16ToF32(h_dy[t * C + c]);
                    for (0..K) |l| {
                        if (t + l < T) {
                            const weff = bf16ToF32(h_sw[l * C + c]) + bf16ToF32(h_dyn[((t + l) * H + h) * K + l]);
                            dacc += weff * bf16ToF32(h_dy[(t + l) * C + c]);
                        }
                    }
                    ref_dx[t * C + c] = dacc * inv_s;
                }
            }
        }

        const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
        defer gpu.hip.free(d_x) catch {};
        const d_sw = try allocAndCopyHtoD(&gpu.hip, u16, h_sw);
        defer gpu.hip.free(d_sw) catch {};
        const d_dyn = try allocAndCopyHtoD(&gpu.hip, u16, h_dyn);
        defer gpu.hip.free(d_dyn) catch {};
        const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
        defer gpu.hip.free(d_dy) catch {};
        const d_y = try gpu.hip.malloc(T * C * @sizeOf(u16));
        defer gpu.hip.free(d_y) catch {};
        const d_dx = try gpu.hip.malloc(T * C * @sizeOf(u16));
        defer gpu.hip.free(d_dx) catch {};
        const d_ddyn_bf16 = try gpu.hip.malloc(T * H * K * @sizeOf(u16));
        defer gpu.hip.free(d_ddyn_bf16) catch {};
        const d_ddyn_f32 = try gpu.hip.malloc(T * H * K * @sizeOf(f32));
        defer gpu.hip.free(d_ddyn_f32) catch {};
        const d_dsw = try gpu.hip.malloc(K * C * @sizeOf(f32));
        defer gpu.hip.free(d_dsw) catch {};

        try gpu.kernels.sconvDynamicFwd(d_x, d_sw, null, d_dyn, null, null, d_y, null, T, H, D_h, K, null);
        try gpu.kernels.sconvDynamicBwd(d_dy, d_x, d_sw, null, d_dyn, null, d_dx, d_ddyn_bf16, d_ddyn_f32, d_dsw, T, H, D_h, K, null);
        try gpu.hip.deviceSynchronize();

        const got_y = try alloc.alloc(u16, T * C);
        defer alloc.free(got_y);
        const got_dx = try alloc.alloc(u16, T * C);
        defer alloc.free(got_dx);
        const got_ddyn_b = try alloc.alloc(u16, T * H * K);
        defer alloc.free(got_ddyn_b);
        const got_ddyn_f = try alloc.alloc(f32, T * H * K);
        defer alloc.free(got_ddyn_f);
        const got_dsw = try alloc.alloc(f32, K * C);
        defer alloc.free(got_dsw);

        try copyDtoH(&gpu.hip, u16, got_y, d_y);
        try copyDtoH(&gpu.hip, u16, got_dx, d_dx);
        try copyDtoH(&gpu.hip, u16, got_ddyn_b, d_ddyn_bf16);
        try copyDtoH(&gpu.hip, f32, got_ddyn_f, d_ddyn_f32);
        try copyDtoH(&gpu.hip, f32, got_dsw, d_dsw);

        try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
        try std.testing.expect(compareBf16ToRef(got_dx, ref_dx).rel_l2 < 5e-3);
        try std.testing.expect(compareBf16ToRef(got_ddyn_b, ref_ddyn).rel_l2 < 5e-3);
        try std.testing.expect(compareF32ToRef(got_ddyn_f, ref_ddyn).rel_l2 < 1e-4);
        try std.testing.expect(compareF32ToRef(got_dsw, ref_dsw).rel_l2 < 1e-4);
    }
}

// ============================================================================
// Test 4: GatedOutputProjection (attn_out * sigmoid(gate_pre)) Fwd + Bwd
// ============================================================================

test "GatedOutputProjection fwd+bwd on RX 7900 XTX" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x7777_8888);

    const N: u32 = 64 * 3072;
    const h_a = try alloc.alloc(u16, N);
    defer alloc.free(h_a);
    const h_g = try alloc.alloc(u16, N);
    defer alloc.free(h_g);
    const h_dy = try alloc.alloc(u16, N);
    defer alloc.free(h_dy);
    fillRandomBf16(&rng, h_a, 2.0);
    fillRandomBf16(&rng, h_g, 3.0);
    fillRandomBf16(&rng, h_dy, 1.0);

    const ref_y = try alloc.alloc(f32, N);
    defer alloc.free(ref_y);
    const ref_da = try alloc.alloc(f32, N);
    defer alloc.free(ref_da);
    const ref_dg = try alloc.alloc(f32, N);
    defer alloc.free(ref_dg);

    for (0..N) |i| {
        const a = bf16ToF32(h_a[i]);
        const g = bf16ToF32(h_g[i]);
        const dy = bf16ToF32(h_dy[i]);
        const s = 1.0 / (1.0 + @exp(-g));
        ref_y[i] = a * s;
        ref_da[i] = dy * s;
        ref_dg[i] = dy * a * s * (1.0 - s);
    }

    const d_a = try allocAndCopyHtoD(&gpu.hip, u16, h_a);
    defer gpu.hip.free(d_a) catch {};
    const d_g = try allocAndCopyHtoD(&gpu.hip, u16, h_g);
    defer gpu.hip.free(d_g) catch {};
    const d_dy = try allocAndCopyHtoD(&gpu.hip, u16, h_dy);
    defer gpu.hip.free(d_dy) catch {};
    const d_y = try gpu.hip.malloc(N * @sizeOf(u16));
    defer gpu.hip.free(d_y) catch {};
    const d_da = try gpu.hip.malloc(N * @sizeOf(u16));
    defer gpu.hip.free(d_da) catch {};
    const d_dg = try gpu.hip.malloc(N * @sizeOf(u16));
    defer gpu.hip.free(d_dg) catch {};

    try gpu.kernels.gatedOutputFwd(d_a, d_g, d_y, N, null);
    try gpu.kernels.gatedOutputBwd(d_dy, d_a, d_g, d_da, d_dg, N, null);
    try gpu.hip.deviceSynchronize();

    const got_y = try alloc.alloc(u16, N);
    defer alloc.free(got_y);
    const got_da = try alloc.alloc(u16, N);
    defer alloc.free(got_da);
    const got_dg = try alloc.alloc(u16, N);
    defer alloc.free(got_dg);
    try copyDtoH(&gpu.hip, u16, got_y, d_y);
    try copyDtoH(&gpu.hip, u16, got_da, d_da);
    try copyDtoH(&gpu.hip, u16, got_dg, d_dg);

    try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
    try std.testing.expect(compareBf16ToRef(got_da, ref_da).rel_l2 < 5e-3);
    try std.testing.expect(compareBf16ToRef(got_dg, ref_dg).rel_l2 < 5e-3);
}

// ============================================================================
// Exact FP32 CPU Reference for Inkling-2-Mini Attention (Fwd + Bwd)
// ============================================================================

const CpuAttnRef = struct {
    o: []f32,
    lse: []f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    d_rel_logits: []f32,
    d_sink: []f32,

    fn deinit(self: *CpuAttnRef, alloc: std.mem.Allocator) void {
        alloc.free(self.o);
        alloc.free(self.lse);
        alloc.free(self.dq);
        alloc.free(self.dk);
        alloc.free(self.dv);
        alloc.free(self.d_rel_logits);
        alloc.free(self.d_sink);
    }
};

fn cpuIsAttended(i: u32, j: u32, sliding_window: u32, pinned_prefix_len: u32) bool {
    if (j > i) return false;
    if (sliding_window == 0) return true;
    if (j < pinned_prefix_len) return true;
    return (i - j) < sliding_window;
}

inline fn simdDot(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var acc: V = @splat(0.0);
    var d: usize = 0;
    while (d + 8 <= a.len) : (d += 8) {
        const va: V = a[d..][0..8].*;
        const vb: V = b[d..][0..8].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (d < a.len) : (d += 1) {
        sum += a[d] * b[d];
    }
    return sum;
}

inline fn simdAxpy(dst: []f32, alpha: f32, src: []const f32) void {
    const V = @Vector(8, f32);
    const va: V = @splat(alpha);
    var d: usize = 0;
    while (d + 8 <= dst.len) : (d += 8) {
        const vd: V = dst[d..][0..8].*;
        const vs: V = src[d..][0..8].*;
        dst[d..][0..8].* = vd + va * vs;
    }
    while (d < dst.len) : (d += 1) {
        dst[d] += alpha * src[d];
    }
}

fn bf16SliceToF32(alloc: std.mem.Allocator, src: []const u16) ![]f32 {
    const out = try alloc.alloc(f32, src.len);
    for (src, out) |b, *f| f.* = bf16ToF32(b);
    return out;
}

fn runCpuAttnRef(
    alloc: std.mem.Allocator,
    q: []const u16,
    k: []const u16,
    v: []const u16,
    do: []const u16,
    rel_logits: ?[]const f32,
    sink: ?[]const f32,
    cfg: attn.FlashAttnConfig,
) !CpuAttnRef {
    const T = cfg.T;
    const H_q = cfg.H_q;
    const H_kv = cfg.H_kv;
    const D = cfg.D;
    const gqa = H_q / H_kv;
    const scale = cfg.effectiveScale();

    const qf = try bf16SliceToF32(alloc, q);
    defer alloc.free(qf);
    const kf = try bf16SliceToF32(alloc, k);
    defer alloc.free(kf);
    const vf = try bf16SliceToF32(alloc, v);
    defer alloc.free(vf);
    const dof = try bf16SliceToF32(alloc, do);
    defer alloc.free(dof);

    const ref_o = try alloc.alloc(f32, T * H_q * D);
    const ref_lse = try alloc.alloc(f32, H_q * T);
    const ref_dq = try alloc.alloc(f32, T * H_q * D);
    const ref_dk = try alloc.alloc(f32, T * H_kv * D);
    const ref_dv = try alloc.alloc(f32, T * H_kv * D);
    const ref_drl = try alloc.alloc(f32, if (rel_logits != null) @as(usize, H_q) * T * cfg.rel_extent else 0);
    const ref_dsink = try alloc.alloc(f32, if (sink != null) @as(usize, H_q) * T else 0);

    @memset(ref_o, 0.0);
    @memset(ref_dq, 0.0);
    @memset(ref_dk, 0.0);
    @memset(ref_dv, 0.0);
    @memset(ref_drl, 0.0);
    @memset(ref_dsink, 0.0);

    const scores = try alloc.alloc(f32, T);
    defer alloc.free(scores);
    const probs = try alloc.alloc(f32, T);
    defer alloc.free(probs);

    for (0..H_q) |h_q| {
        const h_kv = h_q / gqa;
        for (0..T) |i_usize| {
            const i: u32 = @intCast(i_usize);
            const q_off = (i_usize * H_q + h_q) * D;
            const q_vec = qf[q_off .. q_off + D];
            const do_vec = dof[q_off .. q_off + D];
            const o_vec = ref_o[q_off .. q_off + D];
            const dq_vec = ref_dq[q_off .. q_off + D];

            var max_s: f32 = if (sink) |sk| sk[h_q * T + i_usize] else -1e30;

            for (0..i_usize + 1) |j_usize| {
                const j: u32 = @intCast(j_usize);
                if (!cpuIsAttended(i, j, cfg.sliding_window, cfg.pinned_prefix_len)) {
                    scores[j_usize] = -1e30;
                    continue;
                }
                const k_off = (j_usize * H_kv + h_kv) * D;
                var s = simdDot(q_vec, kf[k_off .. k_off + D]) * scale;
                if (rel_logits) |rl| {
                    const dist = i - j;
                    if (dist < cfg.rel_extent) {
                        s += rl[(h_q * T + i_usize) * cfg.rel_extent + dist];
                    }
                }
                scores[j_usize] = s;
                if (s > max_s) max_s = s;
            }

            var denom: f64 = if (sink) |sk| @exp(@as(f64, sk[h_q * T + i_usize] - max_s)) else 0.0;
            for (0..i_usize + 1) |j_usize| {
                const j: u32 = @intCast(j_usize);
                if (!cpuIsAttended(i, j, cfg.sliding_window, cfg.pinned_prefix_len)) {
                    probs[j_usize] = 0.0;
                    continue;
                }
                const e = @exp(@as(f64, scores[j_usize] - max_s));
                probs[j_usize] = @floatCast(e);
                denom += e;
            }

            const lse_i: f32 = @floatCast(@as(f64, max_s) + @log(denom));
            ref_lse[h_q * T + i_usize] = lse_i;
            const inv_denom: f32 = @floatCast(1.0 / denom);

            for (0..i_usize + 1) |j_usize| {
                const p = probs[j_usize] * inv_denom;
                probs[j_usize] = p;
                if (p == 0.0) continue;
                const v_off = (j_usize * H_kv + h_kv) * D;
                simdAxpy(o_vec, p, vf[v_off .. v_off + D]);
            }

            // Backward: D_i = dot(dO_i, O_i)
            const D_i = simdDot(do_vec, o_vec);

            if (sink) |sk| {
                const p_sink: f32 = @floatCast(@exp(@as(f64, sk[h_q * T + i_usize] - lse_i)));
                ref_dsink[h_q * T + i_usize] = -p_sink * D_i;
            }

            for (0..i_usize + 1) |j_usize| {
                const j: u32 = @intCast(j_usize);
                if (!cpuIsAttended(i, j, cfg.sliding_window, cfg.pinned_prefix_len)) continue;
                const p = probs[j_usize];
                const kv_off = (j_usize * H_kv + h_kv) * D;

                const dp_ij = simdDot(do_vec, vf[kv_off .. kv_off + D]);
                const ds_ij = p * (dp_ij - D_i);

                if (rel_logits != null) {
                    const dist = i - j;
                    if (dist < cfg.rel_extent) {
                        ref_drl[(h_q * T + i_usize) * cfg.rel_extent + dist] = ds_ij;
                    }
                }

                const ds_sc = ds_ij * scale;
                simdAxpy(ref_dv[kv_off .. kv_off + D], p, do_vec);
                simdAxpy(ref_dk[kv_off .. kv_off + D], ds_sc, q_vec);
                simdAxpy(dq_vec, ds_sc, kf[kv_off .. kv_off + D]);
            }
        }
    }

    return CpuAttnRef{
        .o = ref_o,
        .lse = ref_lse,
        .dq = ref_dq,
        .dk = ref_dk,
        .dv = ref_dv,
        .d_rel_logits = ref_drl,
        .d_sink = ref_dsink,
    };
}

fn verifyFlashAttnCase(
    gpu: *SharedGpu,
    alloc: std.mem.Allocator,
    rng: *std.Random.DefaultPrng,
    cfg: attn.FlashAttnConfig,
    label: []const u8,
) !void {
    const T = cfg.T;
    const H_q = cfg.H_q;
    const H_kv = cfg.H_kv;
    const D = cfg.D;

    const h_q = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_v);
    const h_do = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_do);
    const h_rel = try alloc.alloc(f32, @as(usize, H_q) * T * cfg.rel_extent);
    defer alloc.free(h_rel);
    const h_sink = try alloc.alloc(f32, @as(usize, H_q) * T);
    defer alloc.free(h_sink);

    fillRandomBf16(rng, h_q, 0.8);
    fillRandomBf16(rng, h_k, 0.8);
    fillRandomBf16(rng, h_v, 0.8);
    fillRandomBf16(rng, h_do, 0.8);
    fillRandomF32(rng, h_rel, 0.5);
    fillRandomF32(rng, h_sink, 1.0);

    var ref = try runCpuAttnRef(alloc, h_q, h_k, h_v, h_do, h_rel, h_sink, cfg);
    defer ref.deinit(alloc);

    const d_q = try allocAndCopyHtoD(&gpu.hip, u16, h_q);
    defer gpu.hip.free(d_q) catch {};
    const d_k = try allocAndCopyHtoD(&gpu.hip, u16, h_k);
    defer gpu.hip.free(d_k) catch {};
    const d_v = try allocAndCopyHtoD(&gpu.hip, u16, h_v);
    defer gpu.hip.free(d_v) catch {};
    const d_do = try allocAndCopyHtoD(&gpu.hip, u16, h_do);
    defer gpu.hip.free(d_do) catch {};
    const d_rel = try allocAndCopyHtoD(&gpu.hip, f32, h_rel);
    defer gpu.hip.free(d_rel) catch {};
    const d_sink = try allocAndCopyHtoD(&gpu.hip, f32, h_sink);
    defer gpu.hip.free(d_sink) catch {};

    const d_o = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_o) catch {};
    const d_lse = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_lse) catch {};
    const d_D = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_D) catch {};
    const d_dq = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_dq) catch {};
    const d_dk = try gpu.hip.malloc(T * H_kv * D * @sizeOf(u16));
    defer gpu.hip.free(d_dk) catch {};
    const d_dv = try gpu.hip.malloc(T * H_kv * D * @sizeOf(u16));
    defer gpu.hip.free(d_dv) catch {};
    const d_drl = try gpu.hip.malloc(@as(usize, H_q) * T * cfg.rel_extent * @sizeOf(f32));
    defer gpu.hip.free(d_drl) catch {};
    const d_dsink = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_dsink) catch {};

    try gpu.kernels.flashAttnFwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .rel_logits = d_rel,
        .sink = d_sink,
        .o = d_o,
        .lse = d_lse,
    }, cfg, null);

    try gpu.kernels.flashAttnBwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .o = d_o,
        .do = d_do,
        .lse = d_lse,
        .d_buf = d_D,
        .rel_logits = d_rel,
        .sink = d_sink,
        .dq = d_dq,
        .dk = d_dk,
        .dv = d_dv,
        .d_rel_logits = d_drl,
        .d_sink = d_dsink,
    }, cfg, null);
    try gpu.hip.deviceSynchronize();

    const got_o = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(got_o);
    const got_lse = try alloc.alloc(f32, @as(usize, H_q) * T);
    defer alloc.free(got_lse);
    const got_dq = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(got_dq);
    const got_dk = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(got_dk);
    const got_dv = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(got_dv);
    const got_drl = try alloc.alloc(f32, @as(usize, H_q) * T * cfg.rel_extent);
    defer alloc.free(got_drl);
    const got_dsink = try alloc.alloc(f32, @as(usize, H_q) * T);
    defer alloc.free(got_dsink);

    try copyDtoH(&gpu.hip, u16, got_o, d_o);
    try copyDtoH(&gpu.hip, f32, got_lse, d_lse);
    try copyDtoH(&gpu.hip, u16, got_dq, d_dq);
    try copyDtoH(&gpu.hip, u16, got_dk, d_dk);
    try copyDtoH(&gpu.hip, u16, got_dv, d_dv);
    try copyDtoH(&gpu.hip, f32, got_drl, d_drl);
    try copyDtoH(&gpu.hip, f32, got_dsink, d_dsink);

    const st_o = compareBf16ToRef(got_o, ref.o);
    const st_lse = compareF32ToRef(got_lse, ref.lse);
    const st_dq = compareBf16ToRef(got_dq, ref.dq);
    const st_dk = compareBf16ToRef(got_dk, ref.dk);
    const st_dv = compareBf16ToRef(got_dv, ref.dv);
    const st_drl = compareF32ToRef(got_drl, ref.d_rel_logits);
    const st_dsink = compareF32ToRef(got_dsink, ref.d_sink);
    _ = label;

    try std.testing.expect(st_o.rel_l2 < 5e-3);
    try std.testing.expect(st_lse.max_abs < 1e-4);
    try std.testing.expect(st_dq.rel_l2 < 5e-3);
    try std.testing.expect(st_dk.rel_l2 < 5e-3);
    try std.testing.expect(st_dv.rel_l2 < 5e-3);
    try std.testing.expect(st_drl.rel_l2 < 5e-3);
    try std.testing.expect(st_dsink.rel_l2 < 5e-3);
}

// ============================================================================
// Test 5: FlashAttention-2 Inkling Fwd+Bwd at T=64 and T=128 (GQA 24:8, D=128)
// ============================================================================

test "FlashAttention-2 Inkling fwd+bwd T=64 & T=128 (Global, SWA, Prefix-Pinned)" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xAAAA_BBBB);

    // T=64, full GQA 24:8, Global
    try verifyFlashAttnCase(gpu, alloc, &rng, .{
        .T = 64,
        .H_q = 24,
        .H_kv = 8,
        .D = 128,
        .rel_extent = 1024,
        .sliding_window = 0,
        .pinned_prefix_len = 0,
    }, "T=64 GQA24:8 Global");

    // T=128, full GQA 24:8, SWA(window=64, pinned_prefix=20)
    try verifyFlashAttnCase(gpu, alloc, &rng, .{
        .T = 128,
        .H_q = 24,
        .H_kv = 8,
        .D = 128,
        .rel_extent = 1024,
        .sliding_window = 64,
        .pinned_prefix_len = 20,
    }, "T=128 GQA24:8 SWA64+Pin20");
}

// ============================================================================
// Test 6: FlashAttention-2 Inkling Fwd+Bwd at T=1200 (Crossing rel_extent=1024 & SWA-1024!)
// ============================================================================

test "FlashAttention-2 Inkling fwd+bwd T=1200 crossing rel_extent=1024 & SWA-1024" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xCCCC_DDDD);

    // T=1200 Global Full Causal (exercises fast zero-bias far tiles for i-j >= 1024!)
    try verifyFlashAttnCase(gpu, alloc, &rng, .{
        .T = 1200,
        .H_q = 6,
        .H_kv = 2,
        .D = 128,
        .rel_extent = 1024,
        .sliding_window = 0,
        .pinned_prefix_len = 0,
    }, "T=1200 GQA6:2 Global (cross 1024)");

    // T=1200 Stock SWA-1024
    try verifyFlashAttnCase(gpu, alloc, &rng, .{
        .T = 1200,
        .H_q = 6,
        .H_kv = 2,
        .D = 128,
        .rel_extent = 1024,
        .sliding_window = 1024,
        .pinned_prefix_len = 0,
    }, "T=1200 GQA6:2 SWA-1024 Stock");

    // T=1200 Prefix-Pinned SWA-1024 (pinned_prefix_len=20: skips [32, 160), attends [0, 20) U [i-1023, i]!)
    try verifyFlashAttnCase(gpu, alloc, &rng, .{
        .T = 1200,
        .H_q = 6,
        .H_kv = 2,
        .D = 128,
        .rel_extent = 1024,
        .sliding_window = 1024,
        .pinned_prefix_len = 20,
    }, "T=1200 GQA6:2 SWA-1024+Pin20");
}

// ============================================================================
// Test 7: FlashAttention-2 Fused Low-Rank Rel Bias (rel_states @ rel_proj, 64K-ready!)
// ============================================================================

test "FlashAttention-2 Inkling fused low-rank relative bias fwd+bwd" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xEEEE_FFFF);

    const cfg = attn.FlashAttnConfig{
        .T = 96,
        .H_q = 12,
        .H_kv = 4,
        .D = 128,
        .rel_extent = 64,
        .d_rel = 16,
        .sliding_window = 0,
        .pinned_prefix_len = 0,
    };

    const h_q = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, cfg.T * cfg.H_kv * cfg.D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, cfg.T * cfg.H_kv * cfg.D);
    defer alloc.free(h_v);
    const h_do = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.D);
    defer alloc.free(h_do);
    const h_rs = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.d_rel);
    defer alloc.free(h_rs);
    const h_rp = try alloc.alloc(u16, cfg.d_rel * cfg.rel_extent);
    defer alloc.free(h_rp);
    const h_sink = try alloc.alloc(f32, cfg.H_q * cfg.T);
    defer alloc.free(h_sink);

    fillRandomBf16(&rng, h_q, 0.8);
    fillRandomBf16(&rng, h_k, 0.8);
    fillRandomBf16(&rng, h_v, 0.8);
    fillRandomBf16(&rng, h_do, 0.8);
    fillRandomBf16(&rng, h_rs, 0.5);
    fillRandomBf16(&rng, h_rp, 0.5);
    fillRandomF32(&rng, h_sink, 1.0);

    // Materialize exact rel_logits on CPU to run the reference oracle
    const h_rel = try alloc.alloc(f32, @as(usize, cfg.H_q) * cfg.T * cfg.rel_extent);
    defer alloc.free(h_rel);
    for (0..cfg.H_q) |h| {
        for (0..cfg.T) |i| {
            for (0..cfg.rel_extent) |dist| {
                var acc: f32 = 0.0;
                for (0..cfg.d_rel) |r| {
                    acc += bf16ToF32(h_rs[(i * cfg.H_q + h) * cfg.d_rel + r]) * bf16ToF32(h_rp[r * cfg.rel_extent + dist]);
                }
                h_rel[(h * cfg.T + i) * cfg.rel_extent + dist] = acc;
            }
        }
    }

    var ref = try runCpuAttnRef(alloc, h_q, h_k, h_v, h_do, h_rel, h_sink, cfg);
    defer ref.deinit(alloc);

    // Compute exact ref d_rel_states = d_rel_logits @ rel_proj^T
    const ref_drs = try alloc.alloc(f32, cfg.T * cfg.H_q * cfg.d_rel);
    defer alloc.free(ref_drs);
    for (0..cfg.T) |i| {
        for (0..cfg.H_q) |h| {
            for (0..cfg.d_rel) |r| {
                var acc: f32 = 0.0;
                for (0..cfg.rel_extent) |dist| {
                    acc += ref.d_rel_logits[(h * cfg.T + i) * cfg.rel_extent + dist] * bf16ToF32(h_rp[r * cfg.rel_extent + dist]);
                }
                ref_drs[(i * cfg.H_q + h) * cfg.d_rel + r] = acc;
            }
        }
    }

    const d_q = try allocAndCopyHtoD(&gpu.hip, u16, h_q);
    defer gpu.hip.free(d_q) catch {};
    const d_k = try allocAndCopyHtoD(&gpu.hip, u16, h_k);
    defer gpu.hip.free(d_k) catch {};
    const d_v = try allocAndCopyHtoD(&gpu.hip, u16, h_v);
    defer gpu.hip.free(d_v) catch {};
    const d_do = try allocAndCopyHtoD(&gpu.hip, u16, h_do);
    defer gpu.hip.free(d_do) catch {};
    const d_rs = try allocAndCopyHtoD(&gpu.hip, u16, h_rs);
    defer gpu.hip.free(d_rs) catch {};
    const d_rp = try allocAndCopyHtoD(&gpu.hip, u16, h_rp);
    defer gpu.hip.free(d_rp) catch {};
    const d_sink = try allocAndCopyHtoD(&gpu.hip, f32, h_sink);
    defer gpu.hip.free(d_sink) catch {};

    const d_o = try gpu.hip.malloc(cfg.T * cfg.H_q * cfg.D * @sizeOf(u16));
    defer gpu.hip.free(d_o) catch {};
    const d_lse = try gpu.hip.malloc(cfg.H_q * cfg.T * @sizeOf(f32));
    defer gpu.hip.free(d_lse) catch {};
    const d_D = try gpu.hip.malloc(cfg.H_q * cfg.T * @sizeOf(f32));
    defer gpu.hip.free(d_D) catch {};
    const d_dq = try gpu.hip.malloc(cfg.T * cfg.H_q * cfg.D * @sizeOf(u16));
    defer gpu.hip.free(d_dq) catch {};
    const d_dk = try gpu.hip.malloc(cfg.T * cfg.H_kv * cfg.D * @sizeOf(u16));
    defer gpu.hip.free(d_dk) catch {};
    const d_dv = try gpu.hip.malloc(cfg.T * cfg.H_kv * cfg.D * @sizeOf(u16));
    defer gpu.hip.free(d_dv) catch {};
    const d_drs = try gpu.hip.malloc(cfg.T * cfg.H_q * cfg.d_rel * @sizeOf(u16));
    defer gpu.hip.free(d_drs) catch {};
    const d_dsink = try gpu.hip.malloc(cfg.H_q * cfg.T * @sizeOf(f32));
    defer gpu.hip.free(d_dsink) catch {};

    try gpu.kernels.flashAttnFwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .rel_states = d_rs,
        .rel_proj = d_rp,
        .sink = d_sink,
        .o = d_o,
        .lse = d_lse,
    }, cfg, null);

    try gpu.kernels.flashAttnBwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .o = d_o,
        .do = d_do,
        .lse = d_lse,
        .d_buf = d_D,
        .rel_states = d_rs,
        .rel_proj = d_rp,
        .sink = d_sink,
        .dq = d_dq,
        .dk = d_dk,
        .dv = d_dv,
        .d_rel_states = d_drs,
        .d_sink = d_dsink,
    }, cfg, null);
    try gpu.hip.deviceSynchronize();

    const got_o = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.D);
    defer alloc.free(got_o);
    const got_dq = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.D);
    defer alloc.free(got_dq);
    const got_dk = try alloc.alloc(u16, cfg.T * cfg.H_kv * cfg.D);
    defer alloc.free(got_dk);
    const got_dv = try alloc.alloc(u16, cfg.T * cfg.H_kv * cfg.D);
    defer alloc.free(got_dv);
    const got_drs = try alloc.alloc(u16, cfg.T * cfg.H_q * cfg.d_rel);
    defer alloc.free(got_drs);

    try copyDtoH(&gpu.hip, u16, got_o, d_o);
    try copyDtoH(&gpu.hip, u16, got_dq, d_dq);
    try copyDtoH(&gpu.hip, u16, got_dk, d_dk);
    try copyDtoH(&gpu.hip, u16, got_dv, d_dv);
    try copyDtoH(&gpu.hip, u16, got_drs, d_drs);

    try std.testing.expect(compareBf16ToRef(got_o, ref.o).rel_l2 < 8e-3);
    try std.testing.expect(compareBf16ToRef(got_dq, ref.dq).rel_l2 < 1.2e-2);
    try std.testing.expect(compareBf16ToRef(got_dk, ref.dk).rel_l2 < 1.2e-2);
    try std.testing.expect(compareBf16ToRef(got_dv, ref.dv).rel_l2 < 1.2e-2);
    try std.testing.expect(compareBf16ToRef(got_drs, ref_drs).rel_l2 < 1.2e-2);
}

// ============================================================================
// Test 8: Single-Token Decode Kernel (Global, SWA-1024, Prefix-Pinned SWA-1024)
// ============================================================================

test "flash_attn_decode_inkling at kv_len=1200 (Global, SWA-1024, Pin20, GQA 24:8)" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x9999_1234);

    const kv_len: u32 = 1200;
    const q_pos: u32 = kv_len - 1;
    const H_q: u32 = 24;
    const H_kv: u32 = 8;
    const D: u32 = 128;
    const rel_extent: u32 = 1024;
    const gqa = H_q / H_kv;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const h_q = try alloc.alloc(u16, H_q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, kv_len * H_kv * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, kv_len * H_kv * D);
    defer alloc.free(h_v);
    const h_rel = try alloc.alloc(f32, H_q * rel_extent);
    defer alloc.free(h_rel);
    const h_sink = try alloc.alloc(f32, H_q);
    defer alloc.free(h_sink);

    fillRandomBf16(&rng, h_q, 0.8);
    fillRandomBf16(&rng, h_k, 0.8);
    fillRandomBf16(&rng, h_v, 0.8);
    fillRandomF32(&rng, h_rel, 0.5);
    fillRandomF32(&rng, h_sink, 1.0);

    const d_q = try allocAndCopyHtoD(&gpu.hip, u16, h_q);
    defer gpu.hip.free(d_q) catch {};
    const d_k = try allocAndCopyHtoD(&gpu.hip, u16, h_k);
    defer gpu.hip.free(d_k) catch {};
    const d_v = try allocAndCopyHtoD(&gpu.hip, u16, h_v);
    defer gpu.hip.free(d_v) catch {};
    const d_rel = try allocAndCopyHtoD(&gpu.hip, f32, h_rel);
    defer gpu.hip.free(d_rel) catch {};
    const d_sink = try allocAndCopyHtoD(&gpu.hip, f32, h_sink);
    defer gpu.hip.free(d_sink) catch {};
    const d_o = try gpu.hip.malloc(H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_o) catch {};

    const modes = [_]struct { sw: u32, pin: u32 }{
        .{ .sw = 0, .pin = 0 },
        .{ .sw = 1024, .pin = 0 },
        .{ .sw = 1024, .pin = 20 },
    };

    const ref_o = try alloc.alloc(f32, H_q * D);
    defer alloc.free(ref_o);
    const got_o = try alloc.alloc(u16, H_q * D);
    defer alloc.free(got_o);
    const scores = try alloc.alloc(f32, kv_len);
    defer alloc.free(scores);

    for (modes) |m| {
        @memset(ref_o, 0.0);
        for (0..H_q) |hq| {
            const h_kv = hq / gqa;
            var max_s: f32 = h_sink[hq];
            for (0..kv_len) |j_u| {
                const j: u32 = @intCast(j_u);
                if (!cpuIsAttended(q_pos, j, m.sw, m.pin)) {
                    scores[j_u] = -1e30;
                    continue;
                }
                var dot: f32 = 0.0;
                for (0..D) |d| {
                    dot += bf16ToF32(h_q[hq * D + d]) * bf16ToF32(h_k[(j_u * H_kv + h_kv) * D + d]);
                }
                var s = dot * scale;
                const dist = q_pos - j;
                if (dist < rel_extent) s += h_rel[hq * rel_extent + dist];
                scores[j_u] = s;
                if (s > max_s) max_s = s;
            }
            var denom: f64 = @exp(@as(f64, h_sink[hq] - max_s));
            for (0..kv_len) |j_u| {
                const j: u32 = @intCast(j_u);
                if (!cpuIsAttended(q_pos, j, m.sw, m.pin)) continue;
                denom += @exp(@as(f64, scores[j_u] - max_s));
            }
            const inv_d: f32 = @floatCast(1.0 / denom);
            for (0..kv_len) |j_u| {
                const j: u32 = @intCast(j_u);
                if (!cpuIsAttended(q_pos, j, m.sw, m.pin)) continue;
                const p: f32 = @as(f32, @floatCast(@exp(@as(f64, scores[j_u] - max_s)))) * inv_d;
                for (0..D) |d| {
                    ref_o[hq * D + d] += p * bf16ToF32(h_v[(j_u * H_kv + h_kv) * D + d]);
                }
            }
        }

        try gpu.kernels.flashAttnDecode(.{
            .q = d_q,
            .k_cache = d_k,
            .v_cache = d_v,
            .rel_logits = d_rel,
            .sink = d_sink,
            .o = d_o,
        }, .{
            .kv_len = kv_len,
            .q_pos = q_pos,
            .H_q = H_q,
            .H_kv = H_kv,
            .D = D,
            .rel_extent = rel_extent,
            .sliding_window = m.sw,
            .pinned_prefix_len = m.pin,
        }, null);
        try gpu.hip.deviceSynchronize();
        try copyDtoH(&gpu.hip, u16, got_o, d_o);

        const st = compareBf16ToRef(got_o, ref_o);
        try std.testing.expect(st.rel_l2 < 5e-3);
    }

    // Also test [H_kv, kv_len, D] strided KV cache layout (kv_stride_t = D, kv_stride_h = kv_len * D)
    const h_k_htd = try alloc.alloc(u16, H_kv * kv_len * D);
    defer alloc.free(h_k_htd);
    const h_v_htd = try alloc.alloc(u16, H_kv * kv_len * D);
    defer alloc.free(h_v_htd);
    for (0..H_kv) |h_kv| {
        for (0..kv_len) |j| {
            @memcpy(
                h_k_htd[(h_kv * kv_len + j) * D ..][0..D],
                h_k[(j * H_kv + h_kv) * D ..][0..D],
            );
            @memcpy(
                h_v_htd[(h_kv * kv_len + j) * D ..][0..D],
                h_v[(j * H_kv + h_kv) * D ..][0..D],
            );
        }
    }
    const d_k_htd = try allocAndCopyHtoD(&gpu.hip, u16, h_k_htd);
    defer gpu.hip.free(d_k_htd) catch {};
    const d_v_htd = try allocAndCopyHtoD(&gpu.hip, u16, h_v_htd);
    defer gpu.hip.free(d_v_htd) catch {};

    // Compare against ref_o from last mode (SWA-1024 + Pin20)
    try gpu.kernels.flashAttnDecode(.{
        .q = d_q,
        .k_cache = d_k_htd,
        .v_cache = d_v_htd,
        .rel_logits = d_rel,
        .sink = d_sink,
        .o = d_o,
    }, .{
        .kv_len = kv_len,
        .q_pos = q_pos,
        .H_q = H_q,
        .H_kv = H_kv,
        .D = D,
        .kv_stride_t = D,
        .kv_stride_h = kv_len * D,
        .rel_extent = rel_extent,
        .sliding_window = 1024,
        .pinned_prefix_len = 20,
    }, null);
    try gpu.hip.deviceSynchronize();
    try copyDtoH(&gpu.hip, u16, got_o, d_o);
    try std.testing.expect(compareBf16ToRef(got_o, ref_o).rel_l2 < 5e-3);
}

test "Standalone logScale crossing pos=8192 on RX 7900 XTX" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0xABCD_1234);

    const T: u32 = 32;
    const inner: u32 = 256;
    const pos_offset: u32 = 8180;
    const h_x = try alloc.alloc(u16, T * inner);
    defer alloc.free(h_x);
    fillRandomBf16(&rng, h_x, 2.0);

    const ref_y = try alloc.alloc(f32, T * inner);
    defer alloc.free(ref_y);
    for (0..T) |t| {
        const pos: u32 = @as(u32, @intCast(t)) + pos_offset;
        const ratio: f32 = @as(f32, @floatFromInt(pos + 1)) / attn.DEFAULT_LOG_N_FLOOR;
        const tau: f32 = if (ratio > 1.0) 1.0 + attn.DEFAULT_LOG_ALPHA * @log(ratio) else 1.0;
        for (0..inner) |d| {
            ref_y[t * inner + d] = bf16ToF32(h_x[t * inner + d]) * tau;
        }
    }

    const d_x = try allocAndCopyHtoD(&gpu.hip, u16, h_x);
    defer gpu.hip.free(d_x) catch {};
    const d_y = try gpu.hip.malloc(T * inner * @sizeOf(u16));
    defer gpu.hip.free(d_y) catch {};

    try gpu.kernels.logScale(d_x, null, d_y, T, inner, attn.DEFAULT_LOG_ALPHA, attn.DEFAULT_LOG_N_FLOOR, pos_offset, null);
    try gpu.hip.deviceSynchronize();

    const got_y = try alloc.alloc(u16, T * inner);
    defer alloc.free(got_y);
    try copyDtoH(&gpu.hip, u16, got_y, d_y);
    try std.testing.expect(compareBf16ToRef(got_y, ref_y).rel_l2 < 5e-3);
}

test "128K Chunked FlashAttention-2 Fwd+Bwd exact parity vs full-sequence (Global & SWA)" {
    const gpu = try SharedGpu.get();
    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x128C_CAFE);

    const T: u32 = 768;
    const CHUNK: u32 = 256;
    const H_q: u32 = 24;
    const H_kv: u32 = 8;
    const D: u32 = 128;
    const d_rel: u32 = 16;
    const rel_extent: u32 = 512;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const h_q = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_v);
    const h_do = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_do);
    const h_rs = try alloc.alloc(u16, T * H_q * d_rel);
    defer alloc.free(h_rs);
    const h_rp = try alloc.alloc(u16, d_rel * rel_extent);
    defer alloc.free(h_rp);
    const h_sink = try alloc.alloc(f32, @as(usize, H_q) * T);
    defer alloc.free(h_sink);

    fillRandomBf16(&rng, h_q, 0.7);
    fillRandomBf16(&rng, h_k, 0.7);
    fillRandomBf16(&rng, h_v, 0.7);
    fillRandomBf16(&rng, h_do, 0.7);
    fillRandomBf16(&rng, h_rs, 0.3);
    fillRandomBf16(&rng, h_rp, 0.3);
    fillRandomF32(&rng, h_sink, 0.5);

    const d_q = try allocAndCopyHtoD(&gpu.hip, u16, h_q);
    defer gpu.hip.free(d_q) catch {};
    const d_k = try allocAndCopyHtoD(&gpu.hip, u16, h_k);
    defer gpu.hip.free(d_k) catch {};
    const d_v = try allocAndCopyHtoD(&gpu.hip, u16, h_v);
    defer gpu.hip.free(d_v) catch {};
    const d_do = try allocAndCopyHtoD(&gpu.hip, u16, h_do);
    defer gpu.hip.free(d_do) catch {};
    const d_rs = try allocAndCopyHtoD(&gpu.hip, u16, h_rs);
    defer gpu.hip.free(d_rs) catch {};
    const d_rp = try allocAndCopyHtoD(&gpu.hip, u16, h_rp);
    defer gpu.hip.free(d_rp) catch {};
    const d_sink = try allocAndCopyHtoD(&gpu.hip, f32, h_sink);
    defer gpu.hip.free(d_sink) catch {};

    // Full-sequence reference buffers
    const d_o_ref = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_o_ref) catch {};
    const d_lse_ref = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_lse_ref) catch {};
    const d_D_ref = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_D_ref) catch {};
    const d_dq_ref = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_dq_ref) catch {};
    const d_dk_ref = try gpu.hip.malloc(T * H_kv * D * @sizeOf(u16));
    defer gpu.hip.free(d_dk_ref) catch {};
    const d_dv_ref = try gpu.hip.malloc(T * H_kv * D * @sizeOf(u16));
    defer gpu.hip.free(d_dv_ref) catch {};
    const d_drs_ref = try gpu.hip.malloc(T * H_q * d_rel * @sizeOf(u16));
    defer gpu.hip.free(d_drs_ref) catch {};
    const d_dsink_ref = try gpu.hip.malloc(@as(usize, H_q) * T * @sizeOf(f32));
    defer gpu.hip.free(d_dsink_ref) catch {};

    // Chunked test buffers
    const d_o_chk = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_o_chk) catch {};
    const d_dq_chk = try gpu.hip.malloc(T * H_q * D * @sizeOf(u16));
    defer gpu.hip.free(d_dq_chk) catch {};
    const d_drs_chk = try gpu.hip.malloc(T * H_q * d_rel * @sizeOf(u16));
    defer gpu.hip.free(d_drs_chk) catch {};
    const d_dk_f32 = try gpu.hip.malloc(T * H_kv * D * @sizeOf(f32));
    defer gpu.hip.free(d_dk_f32) catch {};
    const d_dv_f32 = try gpu.hip.malloc(T * H_kv * D * @sizeOf(f32));
    defer gpu.hip.free(d_dv_f32) catch {};
    const d_lse_tile = try gpu.hip.malloc(@as(usize, H_q) * CHUNK * @sizeOf(f32));
    defer gpu.hip.free(d_lse_tile) catch {};
    const d_D_tile = try gpu.hip.malloc(@as(usize, H_q) * CHUNK * @sizeOf(f32));
    defer gpu.hip.free(d_D_tile) catch {};
    const d_sink_tile = try gpu.hip.malloc(@as(usize, H_q) * CHUNK * @sizeOf(f32));
    defer gpu.hip.free(d_sink_tile) catch {};
    const d_dsink_tile = try gpu.hip.malloc(@as(usize, H_q) * CHUNK * @sizeOf(f32));
    defer gpu.hip.free(d_dsink_tile) catch {};

    const h_sink_tile = try alloc.alloc(f32, @as(usize, H_q) * CHUNK);
    defer alloc.free(h_sink_tile);
    const h_o_ref = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_o_ref);
    const h_o_chk = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_o_chk);
    const h_dq_ref = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_dq_ref);
    const h_dq_chk = try alloc.alloc(u16, T * H_q * D);
    defer alloc.free(h_dq_chk);
    const h_drs_ref = try alloc.alloc(u16, T * H_q * d_rel);
    defer alloc.free(h_drs_ref);
    const h_drs_chk = try alloc.alloc(u16, T * H_q * d_rel);
    defer alloc.free(h_drs_chk);
    const h_dk_ref = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_dk_ref);
    const h_dv_ref = try alloc.alloc(u16, T * H_kv * D);
    defer alloc.free(h_dv_ref);
    const h_dk_chk = try alloc.alloc(f32, T * H_kv * D);
    defer alloc.free(h_dk_chk);
    const h_dv_chk = try alloc.alloc(f32, T * H_kv * D);
    defer alloc.free(h_dv_chk);

    const Mode = struct { sw: u32, pin: u32 };
    const modes = [_]Mode{
        .{ .sw = 0, .pin = 0 },
        .{ .sw = 384, .pin = 0 },
        .{ .sw = 384, .pin = 37 },
        .{ .sw = 384, .pin = 96 },
    };
    for (modes) |m| {
        const sw = m.sw;
        const pin = m.pin;
        const cfg = attn.FlashAttnConfig{
            .T = T,
            .H_q = H_q,
            .H_kv = H_kv,
            .D = D,
            .rel_extent = rel_extent,
            .d_rel = d_rel,
            .sliding_window = sw,
            .pinned_prefix_len = pin,
            .scale = scale,
        };
        try gpu.kernels.flashAttnFwd(.{
            .q = d_q, .k = d_k, .v = d_v,
            .rel_states = d_rs, .rel_proj = d_rp, .sink = d_sink,
            .o = d_o_ref, .lse = d_lse_ref,
        }, cfg, null);
        try gpu.kernels.flashAttnBwd(.{
            .q = d_q, .k = d_k, .v = d_v, .o = d_o_ref, .do = d_do,
            .lse = d_lse_ref, .d_buf = d_D_ref,
            .rel_states = d_rs, .rel_proj = d_rp, .sink = d_sink,
            .dq = d_dq_ref, .dk = d_dk_ref, .dv = d_dv_ref,
            .d_rel_states = d_drs_ref, .d_sink = d_dsink_ref,
        }, cfg, null);

        // Run chunked fwd + chunked bwd (Q tiles of 256 against full K/V, K tiles of 256 accumulating across Q tiles!)
        var q_off: u32 = 0;
        var q_idx: u32 = 0;
        while (q_off < T) : ({ q_off += CHUNK; q_idx += 1; }) {
            for (0..H_q) |h| {
                @memcpy(h_sink_tile[h * CHUNK ..][0..CHUNK], h_sink[h * T + q_off ..][0..CHUNK]);
            }
            try gpu.hip.memcpyHtoD(d_sink_tile, std.mem.sliceAsBytes(h_sink_tile));

            const q_p = rocm.hip.constPtrAdd(d_q, @as(usize, q_off) * H_q * D * @sizeOf(u16)).?;
            const do_p = rocm.hip.constPtrAdd(d_do, @as(usize, q_off) * H_q * D * @sizeOf(u16)).?;
            const rs_p = rocm.hip.constPtrAdd(d_rs, @as(usize, q_off) * H_q * d_rel * @sizeOf(u16)).?;
            const o_p = rocm.hip.ptrAdd(d_o_chk, @as(usize, q_off) * H_q * D * @sizeOf(u16)).?;
            const dq_p = rocm.hip.ptrAdd(d_dq_chk, @as(usize, q_off) * H_q * D * @sizeOf(u16)).?;
            const drs_p = rocm.hip.ptrAdd(d_drs_chk, @as(usize, q_off) * H_q * d_rel * @sizeOf(u16)).?;

            if (sw > 0) {
                try gpu.kernels.flashAttnFwdSwaKvChunk(q_p, d_k, d_v, rs_p, d_rp, d_sink_tile, o_p, d_lse_tile, CHUNK, q_off + CHUNK, q_off, H_q, H_kv, rel_extent, sw, pin, scale, false, null);
            } else {
                try gpu.kernels.flashAttnFwdGlobalKvChunk(q_p, d_k, d_v, rs_p, d_rp, d_sink_tile, o_p, d_lse_tile, CHUNK, q_off + CHUNK, q_off, H_q, H_kv, rel_extent, scale, false, null);
            }
            try gpu.kernels.flashAttnBwdPreprocess(o_p, do_p, d_lse_tile, d_sink_tile, d_D_tile, d_dsink_tile, CHUNK, H_q, D, null);
            try gpu.kernels.flashAttnBwdDqKvChunk(q_p, d_k, d_v, do_p, d_lse_tile, d_D_tile, rs_p, d_rp, dq_p, drs_p, CHUNK, q_off + CHUNK, q_off, H_q, H_kv, rel_extent, sw, pin, scale, null);
            // Accumulate dK/dV across all K chunks [0..T) from this Q chunk
            try gpu.kernels.flashAttnBwdDkvChunkF32(q_p, d_k, d_v, do_p, d_lse_tile, d_D_tile, rs_p, d_rp, d_dk_f32, d_dv_f32, CHUNK, q_off, T, 0, H_q, H_kv, rel_extent, sw, pin, scale, q_idx > 0, null);
        }
        try gpu.hip.deviceSynchronize();

        try copyDtoH(&gpu.hip, u16, h_o_ref, d_o_ref);
        try copyDtoH(&gpu.hip, u16, h_o_chk, d_o_chk);
        try copyDtoH(&gpu.hip, u16, h_dq_ref, d_dq_ref);
        try copyDtoH(&gpu.hip, u16, h_dq_chk, d_dq_chk);
        try copyDtoH(&gpu.hip, u16, h_drs_ref, d_drs_ref);
        try copyDtoH(&gpu.hip, u16, h_drs_chk, d_drs_chk);
        try copyDtoH(&gpu.hip, u16, h_dk_ref, d_dk_ref);
        try copyDtoH(&gpu.hip, u16, h_dv_ref, d_dv_ref);
        try copyDtoH(&gpu.hip, f32, h_dk_chk, d_dk_f32);
        try copyDtoH(&gpu.hip, f32, h_dv_chk, d_dv_f32);

        const ref_o_f32 = try alloc.alloc(f32, h_o_ref.len);
        defer alloc.free(ref_o_f32);
        const ref_dq_f32 = try alloc.alloc(f32, h_dq_ref.len);
        defer alloc.free(ref_dq_f32);
        const ref_drs_f32 = try alloc.alloc(f32, h_drs_ref.len);
        defer alloc.free(ref_drs_f32);
        const ref_dk_f32 = try alloc.alloc(f32, h_dk_ref.len);
        defer alloc.free(ref_dk_f32);
        const ref_dv_f32 = try alloc.alloc(f32, h_dv_ref.len);
        defer alloc.free(ref_dv_f32);
        for (h_o_ref, 0..) |x, idx| ref_o_f32[idx] = bf16ToF32(x);
        for (h_dq_ref, 0..) |x, idx| ref_dq_f32[idx] = bf16ToF32(x);
        for (h_drs_ref, 0..) |x, idx| ref_drs_f32[idx] = bf16ToF32(x);
        for (h_dk_ref, 0..) |x, idx| ref_dk_f32[idx] = bf16ToF32(x);
        for (h_dv_ref, 0..) |x, idx| ref_dv_f32[idx] = bf16ToF32(x);

        const e_o = compareBf16ToRef(h_o_chk, ref_o_f32).rel_l2;
        const e_dq = compareBf16ToRef(h_dq_chk, ref_dq_f32).rel_l2;
        const e_drs = compareBf16ToRef(h_drs_chk, ref_drs_f32).rel_l2;
        const e_dk = compareF32ToRef(h_dk_chk, ref_dk_f32).rel_l2;
        const e_dv = compareF32ToRef(h_dv_chk, ref_dv_f32).rel_l2;
        if (e_o >= 2e-3 or e_dq >= 5e-3 or e_drs >= 5e-3 or e_dk >= 5e-3 or e_dv >= 5e-3) {
            std.debug.print("CHUNK PARITY sw={d}: O={e:.3} dQ={e:.3} dRS={e:.3} dK={e:.3} dV={e:.3}\n", .{ sw, e_o, e_dq, e_drs, e_dk, e_dv });
            var first_bad: usize = h_drs_chk.len;
            var max_d: f32 = 0.0;
            for (h_drs_chk, 0..) |x, idx| {
                const diff = @abs(bf16ToF32(x) - ref_drs_f32[idx]);
                if (std.math.isNan(diff) or diff > 0.05) {
                    if (first_bad == h_drs_chk.len) first_bad = idx;
                }
                if (diff > max_d or std.math.isNan(diff)) max_d = diff;
            }
            if (first_bad < h_drs_chk.len) {
                const t_bad = first_bad / (H_q * d_rel);
                const h_bad = (first_bad / d_rel) % H_q;
                const u_bad = first_bad % d_rel;
                std.debug.print("  first_bad idx={d} (t={d}, h={d}, u={d}): ref={d:.5} chk={d:.5} max_d={e:.3}\n", .{
                    first_bad, t_bad, h_bad, u_bad, ref_drs_f32[first_bad], bf16ToF32(h_drs_chk[first_bad]), max_d,
                });
            }
        }
        try std.testing.expect(e_o < 2e-3);
        try std.testing.expect(e_dq < 5e-3);
        try std.testing.expect(e_drs < 5e-3);
        try std.testing.expect(e_dk < 5e-3);
        try std.testing.expect(e_dv < 5e-3);
    }
}
