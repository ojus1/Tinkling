const std = @import("std");
const rocm = @import("rocm");
const moe_loss = @import("kernels_moe");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const MoeLossKernels = moe_loss.MoeLossKernels;
const f32ToBf16 = rocm.f32ToBf16;
const bf16ToF32 = rocm.bf16ToF32;

// ============================================================================
// Deterministic PRNG & CPU reference helpers
// ============================================================================
const Rng = struct {
    state: u64,
    fn init(seed: u64) Rng {
        return .{ .state = seed };
    }
    fn nextU32(self: *Rng) u32 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        return @truncate(self.state >> 32);
    }
    fn uniform(self: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(self.nextU32() >> 8)) / @as(f32, 16777216.0);
        return lo + u * (hi - lo);
    }
};

fn cpuE2m1ToF32(nibble: u8) f32 {
    const lut = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const v = lut[nibble & 0x7];
    return if ((nibble & 0x8) != 0) -v else v;
}

fn cpuF8E4m3fnToF32(b: u8) f32 {
    const sign: u32 = (@as(u32, b) >> 7) & 1;
    const exp: u32 = (@as(u32, b) >> 3) & 0xF;
    const man: u32 = @as(u32, b) & 0x7;
    if (exp == 0) {
        if (man == 0) return @bitCast(sign << 31);
        const v: f32 = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        return if (sign != 0) -v else v;
    }
    if (exp == 15 and man == 7) return std.math.nan(f32);
    const bits: u32 = (sign << 31) | ((exp + 120) << 23) | (man << 20);
    return @bitCast(bits);
}

fn cpuUe8m0ToF32(u: u8) f32 {
    if (u == 255) return std.math.nan(f32);
    if (u == 0) return @bitCast(@as(u32, 0x0040_0000));
    return @bitCast(@as(u32, u) << 23);
}

fn sigmoid64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn allocAndUpload(hip: *const Hip, comptime T: type, slice: []const T) !*anyopaque {
    const bytes = std.mem.sliceAsBytes(slice);
    const d_ptr = try hip.malloc(bytes.len);
    errdefer hip.free(d_ptr) catch {};
    try hip.memcpyHtoD(d_ptr, bytes);
    return d_ptr;
}

fn downloadSlice(hip: *const Hip, comptime T: type, dst: []T, d_ptr: *const anyopaque) !void {
    try hip.memcpyDtoH(std.mem.sliceAsBytes(dst), d_ptr);
}

const GpuFixture = struct {
    hip: Hip,
    hiprtc: HipRtc,
    kernels: MoeLossKernels,

    fn initInPlace(self: *GpuFixture, allocator: std.mem.Allocator) !void {
        self.hip = try Hip.init();
        errdefer self.hip.deinit();
        try self.hip.initDevice(0);

        self.hiprtc = try HipRtc.init();
        errdefer self.hiprtc.deinit();

        self.kernels = try MoeLossKernels.init(&self.hip, &self.hiprtc, allocator);
    }

    fn deinit(self: *GpuFixture) void {
        self.kernels.deinit();
        self.hiprtc.deinit();
        self.hip.deinit();
    }
};

// ============================================================================
// Test 1: NVFP4 (E2M1, [1, 16], F8_E4M3FN scale + amax_denominator) -> BF16
// ============================================================================
test "NVFP4 dequantize-to-BF16 exactness on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    const E: usize = 4;
    const rows: usize = 32;
    const cols: usize = 64;
    const total = E * rows * cols;
    const denom: f32 = 2688.0; // 448.0 * 6.0

    var rng = Rng.init(101);
    const packed_h = try allocator.alloc(u8, total / 2);
    defer allocator.free(packed_h);
    for (packed_h, 0..) |*b, idx| {
        // Cover all 16 nibble values deterministically + random
        const lo: u8 = @intCast((idx * 3) & 0xF);
        const hi: u8 = @intCast((rng.nextU32()) & 0xF);
        b.* = lo | (hi << 4);
    }

    const scales_h = try allocator.alloc(u8, total / 16);
    defer allocator.free(scales_h);
    for (scales_h, 0..) |*s, idx| {
        // Avoid NaN (0x7F / 0xFF); test subnormals (0x01..0x07), normals, max (0x7E = 448.0)
        const v: u8 = switch (idx % 6) {
            0 => 0x01, // subnormal 2^-9
            1 => 0x07, // subnormal 7*2^-9
            2 => 0x38, // 1.0
            3 => 0x44, // 3.0
            4 => 0x7E, // 448.0
            else => @as(u8, @truncate(rng.nextU32() & 0x7D)),
        };
        s.* = v;
    }

    const amax_h = [E]f32{ 12.5, 0.75, 448.0 * 6.0, 3.25 };

    const d_packed = try allocAndUpload(hip, u8, packed_h);
    defer hip.free(d_packed) catch {};
    const d_scales = try allocAndUpload(hip, u8, scales_h);
    defer hip.free(d_scales) catch {};
    const d_amax = try allocAndUpload(hip, f32, &amax_h);
    defer hip.free(d_amax) catch {};
    const d_out = try hip.malloc(total * @sizeOf(u16));
    defer hip.free(d_out) catch {};

    try fix.kernels.dequantNvfp4ToBf16(d_packed, d_scales, d_amax, denom, d_out, E, rows, cols, null);
    try hip.deviceSynchronize();

    const out_gpu = try allocator.alloc(u16, total);
    defer allocator.free(out_gpu);
    try downloadSlice(hip, u16, out_gpu, d_out);

    var mismatches: usize = 0;
    for (0..E) |e| {
        const o_scale = amax_h[e] / denom;
        for (0..rows) |r| {
            for (0..cols) |c| {
                const flat = (e * rows + r) * cols + c;
                const byte = packed_h[flat / 2];
                const nib: u8 = if ((c & 1) == 0) (byte & 0xF) else (byte >> 4);
                const b_scale = cpuF8E4m3fnToF32(scales_h[flat / 16]);
                const expected = f32ToBf16(cpuE2m1ToF32(nib) * b_scale * o_scale);
                if (out_gpu[flat] != expected) {
                    mismatches += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

// ============================================================================
// Test 2: MXFP8 (F8_E4M3FN, OCP MX [1, 32], U8 UE8M0 scale) -> BF16
// ============================================================================
test "MXFP8 dequantize-to-BF16 exactness on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    // Test both exact-multiple and non-32-multiple shapes
    const shapes = [_][3]usize{
        .{ 2, 64, 96 },
        .{ 2, 40, 50 },
    };

    var rng = Rng.init(202);
    for (shapes) |sh| {
        const E = sh[0];
        const rows = sh[1];
        const cols = sh[2];
        const total = E * rows * cols;
        const s_cols = (cols + 31) / 32;

        const w_h = try allocator.alloc(u8, total);
        defer allocator.free(w_h);
        for (w_h, 0..) |*b, idx| {
            var v: u8 = @truncate(rng.nextU32() & 0xFF);
            if ((v & 0x7F) == 0x7F) v &= 0xFE; // avoid NaN
            if (idx < 16) v = @intCast(idx); // cover zero & subnormals
            b.* = v;
        }

        const s_h = try allocator.alloc(u8, E * rows * s_cols);
        defer allocator.free(s_h);
        for (s_h, 0..) |*s, idx| {
            s.* = switch (idx % 5) {
                0 => 127, // 2^0 = 1.0
                1 => 124, // 2^-3 = 0.125
                2 => 130, // 2^3 = 8.0
                3 => 120, // 2^-7
                else => 128, // 2.0
            };
        }

        const d_w = try allocAndUpload(hip, u8, w_h);
        defer hip.free(d_w) catch {};
        const d_s = try allocAndUpload(hip, u8, s_h);
        defer hip.free(d_s) catch {};
        const d_out = try hip.malloc(total * @sizeOf(u16));
        defer hip.free(d_out) catch {};

        try fix.kernels.dequantMxfp8ToBf16(d_w, d_s, d_out, E, rows, cols, null);
        try hip.deviceSynchronize();

        const out_gpu = try allocator.alloc(u16, total);
        defer allocator.free(out_gpu);
        try downloadSlice(hip, u16, out_gpu, d_out);

        var mismatches: usize = 0;
        for (0..E) |e| {
            for (0..rows) |r| {
                for (0..cols) |c| {
                    const flat = (e * rows + r) * cols + c;
                    const s_idx = (e * rows + r) * s_cols + (c / 32);
                    const expected = f32ToBf16(cpuF8E4m3fnToF32(w_h[flat]) * cpuUe8m0ToF32(s_h[s_idx]));
                    if (out_gpu[flat] != expected) {
                        mismatches += 1;
                    }
                }
            }
        }
        try std.testing.expectEqual(@as(usize, 0), mismatches);
    }
}

// ============================================================================
// Test 3: Top-8 Sigmoid MoE Router (E=128, K=8, route_scale=8.0, gate_bias)
// ============================================================================
test "Top-8 Sigmoid MoE Router fwd + bwd accuracy on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    const T: usize = 32;
    const E: usize = 128;
    const K: usize = 8;
    const route_scale: f32 = 8.0;

    var rng = Rng.init(303);
    const logits_h = try allocator.alloc(f32, T * E);
    defer allocator.free(logits_h);
    for (logits_h) |*v| v.* = rng.uniform(-3.0, 3.0);

    const bias_h = try allocator.alloc(f32, E);
    defer allocator.free(bias_h);
    for (bias_h) |*v| v.* = rng.uniform(-0.25, 0.25);

    const d_topk_w_h = try allocator.alloc(f32, T * K);
    defer allocator.free(d_topk_w_h);
    for (d_topk_w_h) |*v| v.* = rng.uniform(-1.0, 1.0);

    const d_logits = try allocAndUpload(hip, f32, logits_h);
    defer hip.free(d_logits) catch {};
    const d_bias = try allocAndUpload(hip, f32, bias_h);
    defer hip.free(d_bias) catch {};
    const d_idx = try hip.malloc(T * K * @sizeOf(i32));
    defer hip.free(d_idx) catch {};
    const d_w = try hip.malloc(T * K * @sizeOf(f32));
    defer hip.free(d_w) catch {};
    const d_dw = try allocAndUpload(hip, f32, d_topk_w_h);
    defer hip.free(d_dw) catch {};
    const d_dlogits = try hip.malloc(T * E * @sizeOf(f32));
    defer hip.free(d_dlogits) catch {};

    try fix.kernels.moeRouterTopkFwd(d_logits, d_bias, d_idx, d_w, T, E, K, route_scale, null);
    try fix.kernels.moeRouterTopkBwd(d_logits, d_idx, d_w, d_dw, d_dlogits, T, E, K, route_scale, null);
    try hip.deviceSynchronize();

    const idx_gpu = try allocator.alloc(i32, T * K);
    defer allocator.free(idx_gpu);
    const w_gpu = try allocator.alloc(f32, T * K);
    defer allocator.free(w_gpu);
    const dl_gpu = try allocator.alloc(f32, T * E);
    defer allocator.free(dl_gpu);

    try downloadSlice(hip, i32, idx_gpu, d_idx);
    try downloadSlice(hip, f32, w_gpu, d_w);
    try downloadSlice(hip, f32, dl_gpu, d_dlogits);

    var max_w_err: f64 = 0.0;
    var max_dl_err: f64 = 0.0;

    for (0..T) |t| {
        var scores: [E]f64 = undefined;
        var sel: [E]f64 = undefined;
        var used: [E]bool = @splat(false);
        for (0..E) |e| {
            scores[e] = sigmoid64(logits_h[t * E + e]);
            sel[e] = scores[e] + bias_h[e];
        }
        var cpu_idx: [K]usize = undefined;
        var sum_s: f64 = 0.0;
        for (0..K) |k| {
            var best_e: usize = 0;
            var best_v: f64 = -std.math.inf(f64);
            for (0..E) |e| {
                if (!used[e] and sel[e] > best_v) {
                    best_v = sel[e];
                    best_e = e;
                }
            }
            used[best_e] = true;
            cpu_idx[k] = best_e;
            sum_s += scores[best_e];
            try std.testing.expectEqual(@as(i32, @intCast(best_e)), idx_gpu[t * K + k]);
        }

        var cpu_w: [K]f64 = undefined;
        var dot_dw_w: f64 = 0.0;
        for (0..K) |k| {
            cpu_w[k] = (scores[cpu_idx[k]] / (sum_s + 1e-20)) * @as(f64, route_scale);
            max_w_err = @max(max_w_err, @abs(cpu_w[k] - w_gpu[t * K + k]));
            dot_dw_w += @as(f64, d_topk_w_h[t * K + k]) * cpu_w[k];
        }

        var cpu_dl: [E]f64 = @splat(0.0);
        for (0..K) |k| {
            const e = cpu_idx[k];
            const s = scores[e];
            const d_s = (@as(f64, route_scale) * @as(f64, d_topk_w_h[t * K + k]) - dot_dw_w) / (sum_s + 1e-20);
            cpu_dl[e] = d_s * s * (1.0 - s);
        }
        for (0..E) |e| {
            max_dl_err = @max(max_dl_err, @abs(cpu_dl[e] - dl_gpu[t * E + e]));
        }
    }
    try std.testing.expect(max_w_err < 1e-5);
    try std.testing.expect(max_dl_err < 1e-5);
}

// ============================================================================
// Test 4: Softcapped SwiGLU (4.0, 25.0) + Chunked-16 MoE Gather/Scatter Fwd+Bwd
// ============================================================================
test "Softcapped SwiGLU and Chunk-16 MoE gather/scatter fwd + bwd on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    // 4a. Softcapped SwiGLU Fwd + Bwd (gate_cap=4.0, up_cap=25.0)
    {
        const M: usize = 64;
        const I: usize = 128;
        const gate_cap: f32 = 4.0;
        const up_cap: f32 = 25.0;

        var rng = Rng.init(404);
        const gu_h = try allocator.alloc(u16, M * 2 * I);
        defer allocator.free(gu_h);
        const da_h = try allocator.alloc(u16, M * I);
        defer allocator.free(da_h);
        for (gu_h) |*v| v.* = f32ToBf16(rng.uniform(-10.0, 10.0));
        for (da_h) |*v| v.* = f32ToBf16(rng.uniform(-2.0, 2.0));

        const d_gu = try allocAndUpload(hip, u16, gu_h);
        defer hip.free(d_gu) catch {};
        const d_act = try hip.malloc(M * I * @sizeOf(u16));
        defer hip.free(d_act) catch {};
        const d_da = try allocAndUpload(hip, u16, da_h);
        defer hip.free(d_da) catch {};
        const d_dgu = try hip.malloc(M * 2 * I * @sizeOf(u16));
        defer hip.free(d_dgu) catch {};

        try fix.kernels.moeSwigluSoftcapFwd(d_gu, d_act, M, I, gate_cap, up_cap, null);
        try fix.kernels.moeSwigluSoftcapBwd(d_gu, d_da, d_dgu, M, I, gate_cap, up_cap, null);
        try hip.deviceSynchronize();

        const act_gpu = try allocator.alloc(u16, M * I);
        defer allocator.free(act_gpu);
        const dgu_gpu = try allocator.alloc(u16, M * 2 * I);
        defer allocator.free(dgu_gpu);
        try downloadSlice(hip, u16, act_gpu, d_act);
        try downloadSlice(hip, u16, dgu_gpu, d_dgu);

        var max_act_rel: f64 = 0.0;
        var max_dg_rel: f64 = 0.0;
        var max_du_rel: f64 = 0.0;
        for (0..M) |m| {
            for (0..I) |i| {
                const g: f64 = bf16ToF32(gu_h[m * 2 * I + i]);
                const u: f64 = bf16ToF32(gu_h[m * 2 * I + I + i]);
                const da: f64 = bf16ToF32(da_h[m * I + i]);

                const tg = std.math.tanh(g / gate_cap);
                const g_sc = gate_cap * tg;
                const sig = sigmoid64(g);
                const tu = std.math.tanh(u / up_cap);
                const u_sc = up_cap * tu;
                const ref_act = g_sc * sig * u_sc;

                // Verify analytical backward against central finite differences too!
                const h_fd: f64 = 1e-5;
                const f_gp = (gate_cap * std.math.tanh((g + h_fd) / gate_cap)) * sigmoid64(g + h_fd) * u_sc;
                const f_gm = (gate_cap * std.math.tanh((g - h_fd) / gate_cap)) * sigmoid64(g - h_fd) * u_sc;
                const ref_dg = da * (f_gp - f_gm) / (2.0 * h_fd);

                const f_up = g_sc * sig * (up_cap * std.math.tanh((u + h_fd) / up_cap));
                const f_um = g_sc * sig * (up_cap * std.math.tanh((u - h_fd) / up_cap));
                const ref_du = da * (f_up - f_um) / (2.0 * h_fd);

                const gpu_act: f64 = bf16ToF32(act_gpu[m * I + i]);
                const gpu_dg: f64 = bf16ToF32(dgu_gpu[m * 2 * I + i]);
                const gpu_du: f64 = bf16ToF32(dgu_gpu[m * 2 * I + I + i]);

                max_act_rel = @max(max_act_rel, @abs(gpu_act - ref_act) / @max(@abs(ref_act), 1.0));
                max_dg_rel = @max(max_dg_rel, @abs(gpu_dg - ref_dg) / @max(@abs(ref_dg), 1.0));
                max_du_rel = @max(max_du_rel, @abs(gpu_du - ref_du) / @max(@abs(ref_du), 1.0));
            }
        }
        // BF16 has ~0.004 relative quantization step
        try std.testing.expect(max_act_rel < 1e-2);
        try std.testing.expect(max_dg_rel < 1e-2);
        try std.testing.expect(max_du_rel < 1e-2);
    }

    // 4b. Chunk-16 MoE Token Routing, Gather, Weighted Scatter-Add Fwd + Bwd
    {
        const T: usize = 64;
        const E: usize = 128;
        const K: usize = 8;
        const D: usize = 64;
        const E_CHUNK: usize = 16;

        var rng = Rng.init(405);
        const x_h = try allocator.alloc(u16, T * D);
        defer allocator.free(x_h);
        const dout_h = try allocator.alloc(u16, T * D);
        defer allocator.free(dout_h);
        for (x_h) |*v| v.* = f32ToBf16(rng.uniform(-1.0, 1.0));
        for (dout_h) |*v| v.* = f32ToBf16(rng.uniform(-1.0, 1.0));

        const topk_idx_h = try allocator.alloc(i32, T * K);
        defer allocator.free(topk_idx_h);
        const topk_w_h = try allocator.alloc(f32, T * K);
        defer allocator.free(topk_w_h);
        for (0..T) |t| {
            for (0..K) |k| {
                // Distinct experts per token across 0..127
                topk_idx_h[t * K + k] = @intCast((t * 11 + k * 17) % E);
                topk_w_h[t * K + k] = rng.uniform(0.1, 1.5);
            }
        }

        const d_x = try allocAndUpload(hip, u16, x_h);
        defer hip.free(d_x) catch {};
        const d_dout = try allocAndUpload(hip, u16, dout_h);
        defer hip.free(d_dout) catch {};
        const d_idx = try allocAndUpload(hip, i32, topk_idx_h);
        defer hip.free(d_idx) catch {};
        const d_w = try allocAndUpload(hip, f32, topk_w_h);
        defer hip.free(d_w) catch {};

        const d_out_fp32 = try hip.malloc(T * D * @sizeOf(f32));
        defer hip.free(d_out_fp32) catch {};
        const d_dx_fp32 = try hip.malloc(T * D * @sizeOf(f32));
        defer hip.free(d_dx_fp32) catch {};
        const d_dw_fp32 = try hip.malloc(T * K * @sizeOf(f32));
        defer hip.free(d_dw_fp32) catch {};
        try hip.memset(d_out_fp32, 0, T * D * @sizeOf(f32));
        try hip.memset(d_dx_fp32, 0, T * D * @sizeOf(f32));
        try hip.memset(d_dw_fp32, 0, T * K * @sizeOf(f32));

        const max_chunk = T * K;
        const d_counts = try hip.malloc(E_CHUNK * @sizeOf(i32));
        defer hip.free(d_counts) catch {};
        const d_offsets = try hip.malloc((E_CHUNK + 1) * @sizeOf(i32));
        defer hip.free(d_offsets) catch {};
        const d_cursors = try hip.malloc(E_CHUNK * @sizeOf(i32));
        defer hip.free(d_cursors) catch {};
        const d_st = try hip.malloc(max_chunk * @sizeOf(i32));
        defer hip.free(d_st) catch {};
        const d_sk = try hip.malloc(max_chunk * @sizeOf(i32));
        defer hip.free(d_sk) catch {};
        const d_sw = try hip.malloc(max_chunk * @sizeOf(f32));
        defer hip.free(d_sw) catch {};
        const d_gathered = try hip.malloc(max_chunk * D * @sizeOf(u16));
        defer hip.free(d_gathered) catch {};
        const d_dgathered = try hip.malloc(max_chunk * D * @sizeOf(u16));
        defer hip.free(d_dgathered) catch {};

        var total_seen: usize = 0;
        var e_start: usize = 0;
        while (e_start < E) : (e_start += E_CHUNK) {
            try fix.kernels.moeChunkBuildMap(
                d_idx, d_w, d_counts, d_offsets, d_cursors,
                d_st, d_sk, d_sw, T, K, e_start, E_CHUNK, null,
            );
            try hip.deviceSynchronize();
            var offsets_h: [E_CHUNK + 1]i32 = undefined;
            try downloadSlice(hip, i32, &offsets_h, d_offsets);
            const m_chunk: usize = @intCast(offsets_h[E_CHUNK]);
            total_seen += m_chunk;
            if (m_chunk == 0) continue;

            // Identity expert (expert_out = gathered_x) to test exact gather + scatter fwd & bwd!
            try fix.kernels.moeGatherBf16(d_x, d_st, d_gathered, m_chunk, D, null);
            try fix.kernels.moeScatterAddFwd(d_gathered, d_st, d_sw, d_out_fp32, m_chunk, D, null);
            try fix.kernels.moeScatterAddBwd(d_dout, d_gathered, d_st, d_sk, d_sw, d_dgathered, d_dw_fp32, m_chunk, D, K, null);
            try fix.kernels.moeGatherBwdAdd(d_dgathered, d_st, d_dx_fp32, m_chunk, D, null);
        }
        try hip.deviceSynchronize();
        try std.testing.expectEqual(T * K, total_seen);

        const out_gpu = try allocator.alloc(f32, T * D);
        defer allocator.free(out_gpu);
        const dx_gpu = try allocator.alloc(f32, T * D);
        defer allocator.free(dx_gpu);
        const dw_gpu = try allocator.alloc(f32, T * K);
        defer allocator.free(dw_gpu);
        try downloadSlice(hip, f32, out_gpu, d_out_fp32);
        try downloadSlice(hip, f32, dx_gpu, d_dx_fp32);
        try downloadSlice(hip, f32, dw_gpu, d_dw_fp32);

        var max_out_err: f64 = 0.0;
        var max_dx_err: f64 = 0.0;
        var max_dw_err: f64 = 0.0;
        for (0..T) |t| {
            var sum_w: f64 = 0.0;
            for (0..K) |k| sum_w += topk_w_h[t * K + k];
            var dot_x_do: f64 = 0.0;
            for (0..D) |d| {
                const xv: f64 = bf16ToF32(x_h[t * D + d]);
                const dov: f64 = bf16ToF32(dout_h[t * D + d]);
                dot_x_do += xv * dov;
                max_out_err = @max(max_out_err, @abs(out_gpu[t * D + d] - xv * sum_w));
                max_dx_err = @max(max_dx_err, @abs(dx_gpu[t * D + d] - dov * sum_w));
            }
            for (0..K) |k| {
                max_dw_err = @max(max_dw_err, @abs(dw_gpu[t * K + k] - dot_x_do));
            }
        }
        try std.testing.expect(max_out_err < 1e-3);
        try std.testing.expect(max_dx_err < 2e-2); // d_gathered rounds through BF16
        try std.testing.expect(max_dw_err < 1e-3);
    }
}

// ============================================================================
// Test 5: Block Attention Residuals (Q=1, Q=3) & Cross-Pass Message AttnRes (Q=4)
// ============================================================================
fn cpuBlockAttnResFwd(
    allocator: std.mem.Allocator,
    block_states: []const f32,
    partial_state: []const f32,
    queries: []const f32,
    T: usize,
    N_blocks: usize,
    Q: usize,
    D: usize,
    eps: f64,
) ![]f64 {
    const out = try allocator.alloc(f64, T * Q * D);
    const S = N_blocks + 1;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));

    const v_buf = try allocator.alloc(f64, S * D);
    defer allocator.free(v_buf);

    for (0..T) |t| {
        for (0..S) |s| {
            var sq: f64 = 0.0;
            for (0..D) |d| {
                const x: f64 = if (s < N_blocks) block_states[(t * N_blocks + s) * D + d] else partial_state[t * D + d];
                sq += x * x;
            }
            const inv_rms = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(D)) + eps);
            for (0..D) |d| {
                const x: f64 = if (s < N_blocks) block_states[(t * N_blocks + s) * D + d] else partial_state[t * D + d];
                v_buf[s * D + d] = x * inv_rms;
            }
        }
        for (0..Q) |q| {
            var scores: [16]f64 = undefined;
            var m: f64 = -std.math.inf(f64);
            for (0..S) |s| {
                var dot: f64 = 0.0;
                for (0..D) |d| dot += @as(f64, queries[q * D + d]) * v_buf[s * D + d];
                scores[s] = dot * scale;
                if (scores[s] > m) m = scores[s];
            }
            var sum_e: f64 = 0.0;
            var probs: [16]f64 = undefined;
            for (0..S) |s| {
                probs[s] = @exp(scores[s] - m);
                sum_e += probs[s];
            }
            for (0..S) |s| probs[s] /= sum_e;
            for (0..D) |d| {
                var acc: f64 = 0.0;
                for (0..S) |s| acc += probs[s] * v_buf[s * D + d];
                out[(t * Q + q) * D + d] = acc;
            }
        }
    }
    return out;
}

test "Block AttnRes (Q=1, Q=3) and Message AttnRes (Q=4) fwd + bwd on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    const cases = [_]struct { T: usize, N_blocks: usize, Q: usize, D: usize }{
        .{ .T = 4, .N_blocks = 0, .Q = 1, .D = 64 },
        .{ .T = 8, .N_blocks = 3, .Q = 1, .D = 128 },
        .{ .T = 6, .N_blocks = 4, .Q = 3, .D = 128 },
        .{ .T = 4, .N_blocks = 2, .Q = 4, .D = 64 }, // MessageAttentionResidual
    };

    const eps: f32 = 1e-6;
    var rng = Rng.init(505);

    for (cases) |c| {
        const blk_h = try allocator.alloc(f32, @max(c.T * c.N_blocks * c.D, 1));
        defer allocator.free(blk_h);
        for (blk_h) |*v| v.* = rng.uniform(-1.5, 1.5);

        const part_h = try allocator.alloc(f32, c.T * c.D);
        defer allocator.free(part_h);
        for (part_h) |*v| v.* = rng.uniform(-1.5, 1.5);

        const q_h = try allocator.alloc(f32, c.Q * c.D);
        defer allocator.free(q_h);
        for (q_h) |*v| v.* = rng.uniform(-0.8, 0.8);

        const dout_h = try allocator.alloc(f32, c.T * c.Q * c.D);
        defer allocator.free(dout_h);
        for (dout_h) |*v| v.* = rng.uniform(-1.0, 1.0);

        const d_blk: ?*anyopaque = if (c.N_blocks > 0) try allocAndUpload(hip, f32, blk_h) else null;
        defer if (d_blk) |p| hip.free(p) catch {};
        const d_part = try allocAndUpload(hip, f32, part_h);
        defer hip.free(d_part) catch {};
        const d_q = try allocAndUpload(hip, f32, q_h);
        defer hip.free(d_q) catch {};
        const d_out = try hip.malloc(c.T * c.Q * c.D * @sizeOf(f32));
        defer hip.free(d_out) catch {};
        const d_dout = try allocAndUpload(hip, f32, dout_h);
        defer hip.free(d_dout) catch {};

        const d_dblk: ?*anyopaque = if (c.N_blocks > 0) try hip.malloc(c.T * c.N_blocks * c.D * @sizeOf(f32)) else null;
        defer if (d_dblk) |p| hip.free(p) catch {};
        const d_dpart = try hip.malloc(c.T * c.D * @sizeOf(f32));
        defer hip.free(d_dpart) catch {};
        const d_dq = try hip.malloc(c.Q * c.D * @sizeOf(f32));
        defer hip.free(d_dq) catch {};
        try hip.memset(d_dq, 0, c.Q * c.D * @sizeOf(f32));

        try fix.kernels.blockAttnResFwd(d_blk, d_part, d_q, d_out, c.T, c.N_blocks, c.Q, c.D, eps, null);
        try fix.kernels.blockAttnResBwd(d_blk, d_part, d_q, d_dout, d_dblk, d_dpart, d_dq, c.T, c.N_blocks, c.Q, c.D, eps, false, null);
        try hip.deviceSynchronize();

        const out_gpu = try allocator.alloc(f32, c.T * c.Q * c.D);
        defer allocator.free(out_gpu);
        try downloadSlice(hip, f32, out_gpu, d_out);

        const out_ref = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
        defer allocator.free(out_ref);

        var max_fwd_err: f64 = 0.0;
        for (out_gpu, out_ref) |g, r| max_fwd_err = @max(max_fwd_err, @abs(@as(f64, g) - r));
        try std.testing.expect(max_fwd_err < 1e-5);

        // Finite-difference gradient check on d_partial, d_block_states, and d_queries
        const dpart_gpu = try allocator.alloc(f32, c.T * c.D);
        defer allocator.free(dpart_gpu);
        try downloadSlice(hip, f32, dpart_gpu, d_dpart);

        const dq_gpu = try allocator.alloc(f32, c.Q * c.D);
        defer allocator.free(dq_gpu);
        try downloadSlice(hip, f32, dq_gpu, d_dq);

        const h_fd: f32 = 2e-3;
        // Check 8 spots in partial_state
        for (0..8) |probe| {
            const idx = (probe * 17) % (c.T * c.D);
            const orig = part_h[idx];
            part_h[idx] = orig + h_fd;
            const op = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
            defer allocator.free(op);
            part_h[idx] = orig - h_fd;
            const om = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
            defer allocator.free(om);
            part_h[idx] = orig;

            var num_grad: f64 = 0.0;
            for (op, om, dout_h) |vp, vm, w| num_grad += ((vp - vm) / (2.0 * h_fd)) * @as(f64, w);
            try std.testing.expect(@abs(@as(f64, dpart_gpu[idx]) - num_grad) < 2e-3);
        }

        // Check 8 spots in queries
        for (0..8) |probe| {
            const idx = (probe * 13) % (c.Q * c.D);
            const orig = q_h[idx];
            q_h[idx] = orig + h_fd;
            const op = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
            defer allocator.free(op);
            q_h[idx] = orig - h_fd;
            const om = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
            defer allocator.free(om);
            q_h[idx] = orig;

            var num_grad: f64 = 0.0;
            for (op, om, dout_h) |vp, vm, w| num_grad += ((vp - vm) / (2.0 * h_fd)) * @as(f64, w);
            try std.testing.expect(@abs(@as(f64, dq_gpu[idx]) - num_grad) < 2e-3);
        }

        if (c.N_blocks > 0) {
            const dblk_gpu = try allocator.alloc(f32, c.T * c.N_blocks * c.D);
            defer allocator.free(dblk_gpu);
            try downloadSlice(hip, f32, dblk_gpu, d_dblk.?);

            for (0..8) |probe| {
                const idx = (probe * 29) % (c.T * c.N_blocks * c.D);
                const orig = blk_h[idx];
                blk_h[idx] = orig + h_fd;
                const op = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
                defer allocator.free(op);
                blk_h[idx] = orig - h_fd;
                const om = try cpuBlockAttnResFwd(allocator, blk_h, part_h, q_h, c.T, c.N_blocks, c.Q, c.D, eps);
                defer allocator.free(om);
                blk_h[idx] = orig;

                var num_grad: f64 = 0.0;
                for (op, om, dout_h) |vp, vm, w| num_grad += ((vp - vm) / (2.0 * h_fd)) * @as(f64, w);
                try std.testing.expect(@abs(@as(f64, dblk_gpu[idx]) - num_grad) < 2e-3);
            }
        }
    }
}

// ============================================================================
// Test 6: Rank-64 Loop Message Gate (Inkling2LoopMessageGate) Fwd + Bwd
// ============================================================================
fn cpuMessageGateFwd(
    allocator: std.mem.Allocator,
    h: []const f32,
    m: []const f32,
    down_w: []const u16,
    forget_w: []const u16,
    gain_w: []const u16,
    T: usize,
    D: usize,
    R: usize,
    eps: f64,
) ![]f64 {
    const out = try allocator.alloc(f64, T * D);
    const glat = try allocator.alloc(f64, R);
    defer allocator.free(glat);

    for (0..T) |t| {
        var sq_h: f64 = 0.0;
        var sq_m: f64 = 0.0;
        for (0..D) |d| {
            const hv: f64 = h[t * D + d];
            const mv: f64 = m[t * D + d];
            sq_h += hv * hv;
            sq_m += mv * mv;
        }
        const ir_h = 1.0 / @sqrt(sq_h / @as(f64, @floatFromInt(D)) + eps);
        const ir_m = 1.0 / @sqrt(sq_m / @as(f64, @floatFromInt(D)) + eps);

        for (0..R) |r| {
            var acc: f64 = 0.0;
            for (0..D) |d| {
                acc += (@as(f64, h[t * D + d]) * ir_h) * @as(f64, bf16ToF32(down_w[r * 2 * D + d]));
                acc += (@as(f64, m[t * D + d]) * ir_m) * @as(f64, bf16ToF32(down_w[r * 2 * D + D + d]));
            }
            glat[r] = acc;
        }

        for (0..D) |d| {
            var fr: f64 = 0.0;
            var gr: f64 = 0.0;
            for (0..R) |r| {
                fr += glat[r] * @as(f64, bf16ToF32(forget_w[d * R + r]));
                gr += glat[r] * @as(f64, bf16ToF32(gain_w[d * R + r]));
            }
            const fg = std.math.tanh(fr);
            const gg = std.math.tanh(gr);
            out[t * D + d] = (1.0 - fg) * @as(f64, h[t * D + d]) + gg * @as(f64, m[t * D + d]);
        }
    }
    return out;
}

test "Rank-64 Loop MessageGate fwd + bwd accuracy on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    const T: usize = 6;
    const D: usize = 256;
    const R: usize = 64;
    const eps: f32 = 1e-6;

    var rng = Rng.init(606);
    const h_h = try allocator.alloc(f32, T * D);
    defer allocator.free(h_h);
    const m_h = try allocator.alloc(f32, T * D);
    defer allocator.free(m_h);
    const dout_h = try allocator.alloc(f32, T * D);
    defer allocator.free(dout_h);
    for (h_h) |*v| v.* = rng.uniform(-1.5, 1.5);
    for (m_h) |*v| v.* = rng.uniform(-1.5, 1.5);
    for (dout_h) |*v| v.* = rng.uniform(-1.0, 1.0);

    const down_w_h = try allocator.alloc(u16, R * 2 * D);
    defer allocator.free(down_w_h);
    const forget_w_h = try allocator.alloc(u16, D * R);
    defer allocator.free(forget_w_h);
    const gain_w_h = try allocator.alloc(u16, D * R);
    defer allocator.free(gain_w_h);
    for (down_w_h) |*v| v.* = f32ToBf16(rng.uniform(-0.15, 0.15));
    for (forget_w_h) |*v| v.* = f32ToBf16(rng.uniform(-0.15, 0.15));
    for (gain_w_h) |*v| v.* = f32ToBf16(rng.uniform(-0.15, 0.15));

    const d_h_in = try allocAndUpload(hip, f32, h_h);
    defer hip.free(d_h_in) catch {};
    const d_m_in = try allocAndUpload(hip, f32, m_h);
    defer hip.free(d_m_in) catch {};
    const d_down = try allocAndUpload(hip, u16, down_w_h);
    defer hip.free(d_down) catch {};
    const d_forget = try allocAndUpload(hip, u16, forget_w_h);
    defer hip.free(d_forget) catch {};
    const d_gain = try allocAndUpload(hip, u16, gain_w_h);
    defer hip.free(d_gain) catch {};
    const d_dout = try allocAndUpload(hip, f32, dout_h);
    defer hip.free(d_dout) catch {};

    const d_glat = try hip.malloc(T * R * @sizeOf(f32));
    defer hip.free(d_glat) catch {};
    const d_dglat = try hip.malloc(T * R * @sizeOf(f32));
    defer hip.free(d_dglat) catch {};
    const d_out = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_out) catch {};
    const d_dh = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_dh) catch {};
    const d_dm = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_dm) catch {};

    try fix.kernels.messageGateFwd(d_h_in, d_m_in, d_down, d_forget, d_gain, d_glat, d_out, T, D, R, eps, null);
    try fix.kernels.messageGateBwd(d_h_in, d_m_in, d_glat, d_down, d_forget, d_gain, d_dout, d_dglat, d_dh, d_dm, T, D, R, eps, null);
    try hip.deviceSynchronize();

    const out_gpu = try allocator.alloc(f32, T * D);
    defer allocator.free(out_gpu);
    const dh_gpu = try allocator.alloc(f32, T * D);
    defer allocator.free(dh_gpu);
    const dm_gpu = try allocator.alloc(f32, T * D);
    defer allocator.free(dm_gpu);
    try downloadSlice(hip, f32, out_gpu, d_out);
    try downloadSlice(hip, f32, dh_gpu, d_dh);
    try downloadSlice(hip, f32, dm_gpu, d_dm);

    const out_ref = try cpuMessageGateFwd(allocator, h_h, m_h, down_w_h, forget_w_h, gain_w_h, T, D, R, eps);
    defer allocator.free(out_ref);

    var max_fwd_err: f64 = 0.0;
    for (out_gpu, out_ref) |g, r| max_fwd_err = @max(max_fwd_err, @abs(@as(f64, g) - r));
    try std.testing.expect(max_fwd_err < 1e-5);

    // Finite-difference check on d_h and d_m (verifies both direct + RMSNorm/down_proj paths!)
    const h_fd: f32 = 2e-3;
    for (0..10) |probe| {
        const idx = (probe * 37) % (T * D);

        const orig_h = h_h[idx];
        h_h[idx] = orig_h + h_fd;
        const op_h = try cpuMessageGateFwd(allocator, h_h, m_h, down_w_h, forget_w_h, gain_w_h, T, D, R, eps);
        defer allocator.free(op_h);
        h_h[idx] = orig_h - h_fd;
        const om_h = try cpuMessageGateFwd(allocator, h_h, m_h, down_w_h, forget_w_h, gain_w_h, T, D, R, eps);
        defer allocator.free(om_h);
        h_h[idx] = orig_h;
        var ng_h: f64 = 0.0;
        for (op_h, om_h, dout_h) |vp, vm, w| ng_h += ((vp - vm) / (2.0 * h_fd)) * @as(f64, w);
        try std.testing.expect(@abs(@as(f64, dh_gpu[idx]) - ng_h) < 3e-3);

        const orig_m = m_h[idx];
        m_h[idx] = orig_m + h_fd;
        const op_m = try cpuMessageGateFwd(allocator, h_h, m_h, down_w_h, forget_w_h, gain_w_h, T, D, R, eps);
        defer allocator.free(op_m);
        m_h[idx] = orig_m - h_fd;
        const om_m = try cpuMessageGateFwd(allocator, h_h, m_h, down_w_h, forget_w_h, gain_w_h, T, D, R, eps);
        defer allocator.free(om_m);
        m_h[idx] = orig_m;
        var ng_m: f64 = 0.0;
        for (op_m, om_m, dout_h) |vp, vm, w| ng_m += ((vp - vm) / (2.0 * h_fd)) * @as(f64, w);
        try std.testing.expect(@abs(@as(f64, dm_gpu[idx]) - ng_m) < 3e-3);
    }
}

// ============================================================================
// Test 7: Chunked Softcap-30 Cross-Entropy (incl. V=201024 & in-place dLogits)
// ============================================================================
test "Softcap-30 Cross-Entropy fused fwd+bwd (incl. V=201024) on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    // 7a. Full accuracy check vs FP64 CPU reference + in-place verification
    {
        const T: usize = 8;
        const V: usize = 2048;
        const softcap: f32 = 30.0;

        var rng = Rng.init(707);
        const logits_h = try allocator.alloc(f32, T * V);
        defer allocator.free(logits_h);
        // Include large values (>30) to exercise tanh saturation & Jacobian (1 - tanh^2(x/30))!
        for (logits_h) |*v| v.* = rng.uniform(-45.0, 45.0);

        const targets_h = [T]i32{ 0, 17, 511, 2047, -1, 1024, 33, 999 };
        const weights_h = [T]f32{ 1.0, 0.5, 2.0, 1.0, 0.0, 1.5, 0.0, 1.0 };
        var w_sum: f32 = 0.0;
        for (weights_h, targets_h) |w, tgt| {
            if (tgt >= 0) w_sum += w;
        }
        const inv_w_sum: f32 = 1.0 / w_sum;

        const d_logits = try allocAndUpload(hip, f32, logits_h);
        defer hip.free(d_logits) catch {};
        const d_targets = try allocAndUpload(hip, i32, &targets_h);
        defer hip.free(d_targets) catch {};
        const d_weights = try allocAndUpload(hip, f32, &weights_h);
        defer hip.free(d_weights) catch {};
        const d_lp = try hip.malloc(T * @sizeOf(f32));
        defer hip.free(d_lp) catch {};
        const d_nll = try hip.malloc(T * @sizeOf(f32));
        defer hip.free(d_nll) catch {};

        // Run IN-PLACE (d_logits == logits_raw)!
        try fix.kernels.softcapCrossEntropyFused(
            d_logits, d_targets, d_weights, d_lp, d_nll, d_logits,
            T, V, softcap, inv_w_sum, null,
        );
        try hip.deviceSynchronize();

        var lp_gpu: [T]f32 = undefined;
        var nll_gpu: [T]f32 = undefined;
        const dlog_gpu = try allocator.alloc(f32, T * V);
        defer allocator.free(dlog_gpu);
        try downloadSlice(hip, f32, &lp_gpu, d_lp);
        try downloadSlice(hip, f32, &nll_gpu, d_nll);
        try downloadSlice(hip, f32, dlog_gpu, d_logits);

        var max_lp_err: f64 = 0.0;
        var max_nll_err: f64 = 0.0;
        var max_dlog_err: f64 = 0.0;

        for (0..T) |t| {
            const tgt = targets_h[t];
            if (tgt < 0 or tgt >= @as(i32, @intCast(V))) {
                try std.testing.expectEqual(@as(f32, 0.0), lp_gpu[t]);
                try std.testing.expectEqual(@as(f32, 0.0), nll_gpu[t]);
                for (0..V) |v| try std.testing.expectEqual(@as(f32, 0.0), dlog_gpu[t * V + v]);
                continue;
            }
            var m: f64 = -std.math.inf(f64);
            for (0..V) |v| {
                const z = @as(f64, softcap) * std.math.tanh(@as(f64, logits_h[t * V + v]) / softcap);
                if (z > m) m = z;
            }
            var s: f64 = 0.0;
            for (0..V) |v| {
                const z = @as(f64, softcap) * std.math.tanh(@as(f64, logits_h[t * V + v]) / softcap);
                s += @exp(z - m);
            }
            const lse = m + @log(s);
            const z_tgt = @as(f64, softcap) * std.math.tanh(@as(f64, logits_h[t * V + @as(usize, @intCast(tgt))]) / softcap);
            const ref_lp = z_tgt - lse;
            const ref_nll = -@as(f64, weights_h[t]) * ref_lp;

            max_lp_err = @max(max_lp_err, @abs(@as(f64, lp_gpu[t]) - ref_lp));
            max_nll_err = @max(max_nll_err, @abs(@as(f64, nll_gpu[t]) - ref_nll));

            const gs = @as(f64, weights_h[t]) * @as(f64, inv_w_sum);
            for (0..V) |v| {
                const th = std.math.tanh(@as(f64, logits_h[t * V + v]) / softcap);
                const z = @as(f64, softcap) * th;
                const p = @exp(z - lse);
                const one_hot: f64 = if (v == @as(usize, @intCast(tgt))) 1.0 else 0.0;
                const ref_dx = gs * (p - one_hot) * (1.0 - th * th);
                max_dlog_err = @max(max_dlog_err, @abs(@as(f64, dlog_gpu[t * V + v]) - ref_dx));
            }
        }
        try std.testing.expect(max_lp_err < 1e-4);
        try std.testing.expect(max_nll_err < 1e-4);
        try std.testing.expect(max_dlog_err < 1e-5);
    }

    // 7b. Full Inkling-2-Mini vocab size V=201024 smoke + exactness test
    {
        const T: usize = 4;
        const V: usize = 201024;
        const softcap: f32 = 30.0;

        var rng = Rng.init(708);
        const logits_h = try allocator.alloc(f32, T * V);
        defer allocator.free(logits_h);
        for (logits_h) |*v| v.* = rng.uniform(-5.0, 5.0);
        const targets_h = [T]i32{ 200006, 12345, 0, 201023 };
        const weights_h = [T]f32{ 1.0, 1.0, 1.0, 1.0 };

        const d_logits = try allocAndUpload(hip, f32, logits_h);
        defer hip.free(d_logits) catch {};
        const d_targets = try allocAndUpload(hip, i32, &targets_h);
        defer hip.free(d_targets) catch {};
        const d_weights = try allocAndUpload(hip, f32, &weights_h);
        defer hip.free(d_weights) catch {};
        const d_lp = try hip.malloc(T * @sizeOf(f32));
        defer hip.free(d_lp) catch {};
        const d_nll = try hip.malloc(T * @sizeOf(f32));
        defer hip.free(d_nll) catch {};

        try fix.kernels.softcapCrossEntropyFused(
            d_logits, d_targets, d_weights, d_lp, d_nll, d_logits,
            T, V, softcap, 0.25, null,
        );
        try hip.deviceSynchronize();

        var lp_gpu: [T]f32 = undefined;
        try downloadSlice(hip, f32, &lp_gpu, d_lp);
        for (0..T) |t| {
            var m: f64 = -std.math.inf(f64);
            for (0..V) |v| {
                const z = 30.0 * std.math.tanh(@as(f64, logits_h[t * V + v]) / 30.0);
                if (z > m) m = z;
            }
            var s: f64 = 0.0;
            for (0..V) |v| {
                const z = 30.0 * std.math.tanh(@as(f64, logits_h[t * V + v]) / 30.0);
                s += @exp(z - m);
            }
            const tgt: usize = @intCast(targets_h[t]);
            const ref_lp = 30.0 * std.math.tanh(@as(f64, logits_h[t * V + tgt]) / 30.0) - (m + @log(s));
            try std.testing.expect(@abs(@as(f64, lp_gpu[t]) - ref_lp) < 2e-4);
        }
    }
}

// ============================================================================
// Test 8: All 6 Tinker RL Losses + Split Softcap Logprobs Fwd/Bwd
// ============================================================================
test "All 6 Tinker RL losses (CE, IS, PPO, DR-GRPO, CISPO, DRO) + split softcap bwd" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    const T: usize = 16;
    const logp_h = [T]f32{ -1.2, -0.5, -2.0, -0.8, -1.5, -0.3, -1.0, -2.5, -0.9, -1.1, -0.4, -1.8, -0.7, -1.3, -0.6, -2.1 };
    const old_lp_h = [T]f32{ -1.0, -0.9, -1.5, -0.8, -1.9, -0.2, -1.0, -2.0, -1.4, -0.8, -0.4, -2.3, -0.5, -1.3, -1.1, -1.6 };
    const ref_lp_h = [T]f32{ -1.1, -0.8, -1.7, -0.7, -1.6, -0.4, -1.2, -2.2, -1.3, -0.9, -0.5, -2.0, -0.6, -1.4, -0.9, -1.8 };
    // Mix of positive, negative, and zero (prompt) advantages
    const adv_h = [T]f32{ 0.0, 0.0, 1.5, -1.2, 2.0, -0.8, 0.5, -2.5, 1.0, -1.5, 0.8, 1.2, -0.6, 0.9, 1.8, -1.0 };
    const w_h = [T]f32{ 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    const inv_norm: f32 = 1.0 / 14.0;
    const clip_lo: f32 = 0.8;
    const clip_hi: f32 = 1.2;
    const kl_beta: f32 = 0.04;

    const d_lp = try allocAndUpload(hip, f32, &logp_h);
    defer hip.free(d_lp) catch {};
    const d_olp = try allocAndUpload(hip, f32, &old_lp_h);
    defer hip.free(d_olp) catch {};
    const d_rlp = try allocAndUpload(hip, f32, &ref_lp_h);
    defer hip.free(d_rlp) catch {};
    const d_adv = try allocAndUpload(hip, f32, &adv_h);
    defer hip.free(d_adv) catch {};
    const d_w = try allocAndUpload(hip, f32, &w_h);
    defer hip.free(d_w) catch {};
    const d_tloss = try hip.malloc(T * @sizeOf(f32));
    defer hip.free(d_tloss) catch {};
    const d_dlp = try hip.malloc(T * @sizeOf(f32));
    defer hip.free(d_dlp) catch {};
    const d_sloss = try hip.malloc(@sizeOf(f32));
    defer hip.free(d_sloss) catch {};

    const loss_types = [_]moe_loss.LossFnType{
        .cross_entropy, .importance_sampling, .ppo, .dr_grpo, .cispo, .dro,
    };

    for (loss_types) |lt| {
        const kb_cases = [_]f32{ 0.0, kl_beta };
        for (kb_cases) |kb| {
            try fix.kernels.tinkerRlLossFwdBwd(
                d_lp, d_olp, d_rlp, d_adv, d_w, d_tloss, d_dlp, d_sloss, T,
                .{
                    .loss_type = lt,
                    .inv_norm = inv_norm,
                    .clip_low_bound = clip_lo,
                    .clip_high_bound = clip_hi,
                    .kl_beta = kb,
                },
                null,
            );
            try hip.deviceSynchronize();

            var dlp_gpu: [T]f32 = undefined;
            var sloss_gpu: [1]f32 = undefined;
            try downloadSlice(hip, f32, &dlp_gpu, d_dlp);
            try downloadSlice(hip, f32, &sloss_gpu, d_sloss);

            var ref_total: f64 = 0.0;
            for (0..T) |t| {
                const lp: f64 = logp_h[t];
                const olp: f64 = old_lp_h[t];
                const rlp: f64 = ref_lp_h[t];
                const adv: f64 = adv_h[t];
                const w: f64 = w_h[t];
                const r: f64 = @exp(lp - olp);
                const rc: f64 = @min(@max(r, @as(f64, clip_lo)), @as(f64, clip_hi));
                const delta = rlp - lp;
                const kl = @exp(delta) - delta - 1.0;
                const kl_l: f64 = if (kb != 0.0) @as(f64, kb) * kl else 0.0;
                const kl_g: f64 = if (kb != 0.0) @as(f64, kb) * (1.0 - @exp(delta)) else 0.0;

                var ref_l: f64 = 0.0;
                var ref_g: f64 = 0.0;
                switch (lt) {
                    .cross_entropy => {
                        ref_l = -w * lp;
                        ref_g = -w;
                    },
                    .importance_sampling => {
                        ref_l = w * (-r * adv + kl_l);
                        ref_g = w * (-r * adv + kl_g);
                    },
                    .ppo, .dr_grpo => {
                        const s1 = r * adv;
                        const s2 = rc * adv;
                        ref_l = w * (-@min(s1, s2) + kl_l);
                        ref_g = w * ((if (s1 <= s2) -r * adv else 0.0) + kl_g);
                    },
                    .cispo => {
                        ref_l = w * (-rc * lp * adv + kl_l);
                        ref_g = w * (-rc * adv + kl_g);
                    },
                    .dro => {
                        const diff = lp - rlp;
                        ref_l = w * (-adv * lp + 0.5 * @as(f64, kb) * diff * diff);
                        ref_g = w * (-adv + @as(f64, kb) * diff);
                    },
                }
                ref_total += ref_l;
                try std.testing.expect(@abs(@as(f64, dlp_gpu[t]) - ref_g * @as(f64, inv_norm)) < 1e-5);
            }
            try std.testing.expect(@abs(@as(f64, sloss_gpu[0]) - ref_total * @as(f64, inv_norm)) < 1e-5);
        }
    }

    // Verify split pipeline (softcapLogprobsFwd -> tinkerRlLoss(.cross_entropy) -> softcapLogprobsBwd)
    // matches fused softcapCrossEntropyFused identically!
    {
        const ct: usize = 4;
        const V: usize = 512;
        var rng = Rng.init(808);
        const logits_h = try allocator.alloc(f32, ct * V);
        defer allocator.free(logits_h);
        for (logits_h) |*v| v.* = rng.uniform(-35.0, 35.0);
        const tgts = [ct]i32{ 5, 100, 333, 511 };
        const wts = [ct]f32{ 1.0, 2.0, 0.5, 1.5 };
        const inv_w: f32 = 1.0 / 5.0;

        const d_log_a = try allocAndUpload(hip, f32, logits_h);
        defer hip.free(d_log_a) catch {};
        const d_log_b = try allocAndUpload(hip, f32, logits_h);
        defer hip.free(d_log_b) catch {};
        const d_tgts = try allocAndUpload(hip, i32, &tgts);
        defer hip.free(d_tgts) catch {};
        const d_wts = try allocAndUpload(hip, f32, &wts);
        defer hip.free(d_wts) catch {};
        const d_lp_a = try hip.malloc(ct * @sizeOf(f32));
        defer hip.free(d_lp_a) catch {};
        const d_nll_a = try hip.malloc(ct * @sizeOf(f32));
        defer hip.free(d_nll_a) catch {};
        const d_lp_b = try hip.malloc(ct * @sizeOf(f32));
        defer hip.free(d_lp_b) catch {};
        const d_lse_b = try hip.malloc(ct * @sizeOf(f32));
        defer hip.free(d_lse_b) catch {};
        const d_dlp_b = try hip.malloc(ct * @sizeOf(f32));
        defer hip.free(d_dlp_b) catch {};
        const d_sl_b = try hip.malloc(@sizeOf(f32));
        defer hip.free(d_sl_b) catch {};

        try fix.kernels.softcapCrossEntropyFused(d_log_a, d_tgts, d_wts, d_lp_a, d_nll_a, d_log_a, ct, V, 30.0, inv_w, null);
        try fix.kernels.softcapLogprobsFwd(d_log_b, d_tgts, d_lp_b, d_lse_b, ct, V, 30.0, null);
        try fix.kernels.tinkerRlLossFwdBwd(d_lp_b, null, null, null, d_wts, null, d_dlp_b, d_sl_b, ct, .{ .loss_type = .cross_entropy, .inv_norm = inv_w }, null);
        try fix.kernels.softcapLogprobsBwd(d_log_b, d_lse_b, d_tgts, d_dlp_b, d_log_b, ct, V, 30.0, null);
        try hip.deviceSynchronize();

        const ga = try allocator.alloc(f32, ct * V);
        defer allocator.free(ga);
        const gb = try allocator.alloc(f32, ct * V);
        defer allocator.free(gb);
        try downloadSlice(hip, f32, ga, d_log_a);
        try downloadSlice(hip, f32, gb, d_log_b);
        var max_diff: f32 = 0.0;
        for (ga, gb) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try std.testing.expect(max_diff < 1e-6);
    }
}

// ============================================================================
// Test 9: Unified Soft-Prompt Optimizers: AdamW (ELM K=20) & Muon (CSPD K=256)
// ============================================================================
test "AdamW (ELM K=20) and Muon (CSPD K=256 + exact NS) on RX 7900 XTX" {
    const allocator = std.testing.allocator;
    var fix: GpuFixture = undefined;
    try fix.initInPlace(allocator);
    defer fix.deinit();
    const hip = &fix.hip;

    // 9a. AdamW with L2 grad clipping on ELM K=20 x D=2304
    {
        const N: usize = 20 * 2304;
        var rng = Rng.init(909);
        const p_h = try allocator.alloc(f32, N);
        defer allocator.free(p_h);
        const g_h = try allocator.alloc(f32, N);
        defer allocator.free(g_h);
        const m_h = try allocator.alloc(f32, N);
        defer allocator.free(m_h);
        const v_h = try allocator.alloc(f32, N);
        defer allocator.free(v_h);
        for (p_h) |*x| x.* = rng.uniform(-0.5, 0.5);
        for (g_h) |*x| x.* = rng.uniform(-0.2, 0.2); // L2 norm >> 1.0 so clipping triggers!
        @memset(m_h, 0.0);
        @memset(v_h, 0.0);

        const d_p = try allocAndUpload(hip, f32, p_h);
        defer hip.free(d_p) catch {};
        const d_g = try allocAndUpload(hip, f32, g_h);
        defer hip.free(d_g) catch {};
        const d_m = try allocAndUpload(hip, f32, m_h);
        defer hip.free(d_m) catch {};
        const d_v = try allocAndUpload(hip, f32, v_h);
        defer hip.free(d_v) catch {};
        const d_ns = try hip.malloc(@sizeOf(f32));
        defer hip.free(d_ns) catch {};

        const params = moe_loss.AdamWParams{
            .lr = 1e-4,
            .beta1 = 0.9,
            .beta2 = 0.999,
            .eps = 1e-8,
            .weight_decay = 0.01,
            .max_grad_norm = 1.0,
            .step = 1,
        };
        try fix.kernels.adamwStep(d_p, d_g, d_m, d_v, d_ns, N, params, null);
        // Step 2
        var params2 = params;
        params2.step = 2;
        try fix.kernels.adamwStep(d_p, d_g, d_m, d_v, d_ns, N, params2, null);
        try hip.deviceSynchronize();

        const p_gpu = try allocator.alloc(f32, N);
        defer allocator.free(p_gpu);
        try downloadSlice(hip, f32, p_gpu, d_p);

        // CPU FP64 reference for 2 steps
        var norm_sq: f64 = 0.0;
        for (g_h) |g| norm_sq += @as(f64, g) * @as(f64, g);
        const g_scale: f64 = 1.0 / (@sqrt(norm_sq) + 1e-6);

        var max_err: f64 = 0.0;
        for (0..N) |i| {
            var p_ref: f64 = p_h[i];
            var m_ref: f64 = 0.0;
            var v_ref: f64 = 0.0;
            const g: f64 = @as(f64, g_h[i]) * g_scale;
            for (1..3) |st| {
                const sf: f64 = @floatFromInt(st);
                m_ref = 0.9 * m_ref + 0.1 * g;
                v_ref = 0.999 * v_ref + 0.001 * g * g;
                const mh = m_ref / (1.0 - std.math.pow(f64, 0.9, sf));
                const vh = v_ref / (1.0 - std.math.pow(f64, 0.999, sf));
                p_ref = p_ref * (1.0 - 1e-4 * 0.01) - 1e-4 * mh / (@sqrt(vh) + 1e-8);
            }
            max_err = @max(max_err, @abs(@as(f64, p_gpu[i]) - p_ref));
        }
        try std.testing.expect(max_err < 1e-6);
    }

    // 9b. Muon exact elementwise check against CPU FP64 (K=16, D=48)
    {
        const K: usize = 16;
        const D: usize = 48;
        const N = K * D;
        var rng = Rng.init(910);

        const p_h = try allocator.alloc(f32, N);
        defer allocator.free(p_h);
        const g_h = try allocator.alloc(f32, N);
        defer allocator.free(g_h);
        const m_h = try allocator.alloc(f32, N);
        defer allocator.free(m_h);
        for (p_h) |*x| x.* = rng.uniform(-0.5, 0.5);
        for (g_h) |*x| x.* = rng.uniform(-1.0, 1.0);
        for (m_h) |*x| x.* = rng.uniform(-0.2, 0.2);

        const d_p = try allocAndUpload(hip, f32, p_h);
        defer hip.free(d_p) catch {};
        const d_g = try allocAndUpload(hip, f32, g_h);
        defer hip.free(d_g) catch {};
        const d_m = try allocAndUpload(hip, f32, m_h);
        defer hip.free(d_m) catch {};
        var scratch = try moe_loss.MuonScratch.init(hip, K, D);
        defer scratch.deinit(hip);

        const mp = moe_loss.MuonParams{ .lr = 0.02, .momentum = 0.95, .weight_decay = 0.01, .nesterov = true, .ns_steps = 5, .rms_scale_mult = 0.2 };
        try fix.kernels.muonStep(d_p, d_g, d_m, &scratch, K, D, mp, null);
        try hip.deviceSynchronize();

        const p_gpu = try allocator.alloc(f32, N);
        defer allocator.free(p_gpu);
        try downloadSlice(hip, f32, p_gpu, d_p);

        // CPU FP64 Newton-Schulz reference
        var x = try allocator.alloc(f64, N);
        defer allocator.free(x);
        var x_nxt = try allocator.alloc(f64, N);
        defer allocator.free(x_nxt);
        var a_mat = try allocator.alloc(f64, K * K);
        defer allocator.free(a_mat);
        var b_mat = try allocator.alloc(f64, K * K);
        defer allocator.free(b_mat);

        var norm_sq: f64 = 0.0;
        for (0..N) |i| {
            const m_new = 0.95 * @as(f64, m_h[i]) + @as(f64, g_h[i]);
            const u = @as(f64, g_h[i]) + 0.95 * m_new;
            x[i] = u;
            norm_sq += u * u;
        }
        const inv_n = 1.0 / (@sqrt(norm_sq) + 1e-7);
        for (x) |*v| v.* *= inv_n;

        for (0..5) |_| {
            // A = X @ X^T
            for (0..K) |r| {
                for (0..K) |c| {
                    var acc: f64 = 0.0;
                    for (0..D) |k| acc += x[r * D + k] * x[c * D + k];
                    a_mat[r * K + c] = acc;
                }
            }
            // B = b*A + c*(A @ A)
            for (0..K) |r| {
                for (0..K) |c| {
                    var acc: f64 = 0.0;
                    for (0..K) |k| acc += a_mat[r * K + k] * a_mat[k * K + c];
                    b_mat[r * K + c] = -4.7750 * a_mat[r * K + c] + 2.0315 * acc;
                }
            }
            // X_next = a*X + B @ X
            for (0..K) |r| {
                for (0..D) |c| {
                    var acc: f64 = 0.0;
                    for (0..K) |k| acc += b_mat[r * K + k] * x[k * D + c];
                    x_nxt[r * D + c] = 3.4445 * x[r * D + c] + acc;
                }
            }
            @memcpy(x, x_nxt);
        }

        const eff_lr: f64 = 0.02 * 0.2 * @sqrt(@as(f64, @floatFromInt(D)));
        var max_err: f64 = 0.0;
        for (0..N) |i| {
            const p_ref = @as(f64, p_h[i]) * (1.0 - 0.02 * 0.01) - eff_lr * x[i];
            max_err = @max(max_err, @abs(@as(f64, p_gpu[i]) - p_ref));
        }
        try std.testing.expect(max_err < 1e-4);
    }

    // 9c. Full CSPD soft-prompt Muon step on GPU: K=256, D=2304 -> verify update RMS ~= 0.2 * lr!
    {
        const K: usize = 256;
        const D: usize = 2304;
        const N = K * D;
        var rng = Rng.init(911);

        const p_h = try allocator.alloc(f32, N);
        defer allocator.free(p_h);
        const g_h = try allocator.alloc(f32, N);
        defer allocator.free(g_h);
        @memset(p_h, 0.0);
        for (g_h) |*x| x.* = rng.uniform(-1.0, 1.0);

        const d_p = try allocAndUpload(hip, f32, p_h);
        defer hip.free(d_p) catch {};
        const d_g = try allocAndUpload(hip, f32, g_h);
        defer hip.free(d_g) catch {};
        const d_m = try hip.malloc(N * @sizeOf(f32));
        defer hip.free(d_m) catch {};
        try hip.memset(d_m, 0, N * @sizeOf(f32));

        var scratch = try moe_loss.MuonScratch.init(hip, K, D);
        defer scratch.deinit(hip);

        const lr: f32 = 0.02;
        try fix.kernels.muonStep(d_p, d_g, d_m, &scratch, K, D, .{ .lr = lr, .weight_decay = 0.0 }, null);
        try hip.deviceSynchronize();

        const p_gpu = try allocator.alloc(f32, N);
        defer allocator.free(p_gpu);
        try downloadSlice(hip, f32, p_gpu, d_p);

        var sum_sq: f64 = 0.0;
        for (p_gpu) |v| {
            try std.testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
            sum_sq += @as(f64, v) * @as(f64, v);
        }
        const update_rms = @sqrt(sum_sq / @as(f64, @floatFromInt(N)));
        const target_rms: f64 = 0.2 * @as(f64, lr); // 0.004!
        // Newton-Schulz quintic converges singular values to ~0.85..1.15, so RMS is tightly near 0.2*lr
        try std.testing.expect(update_rms > target_rms * 0.75 and update_rms < target_rms * 1.25);
    }

    // 9d. Muon transpose path (K > D: K=48, D=16) exactness against CPU FP64
    {
        const K: usize = 48;
        const D: usize = 16;
        const N = K * D;
        var rng = Rng.init(912);

        const p_h = try allocator.alloc(f32, N);
        defer allocator.free(p_h);
        const g_h = try allocator.alloc(f32, N);
        defer allocator.free(g_h);
        const m_h = try allocator.alloc(f32, N);
        defer allocator.free(m_h);
        for (p_h) |*x| x.* = rng.uniform(-0.5, 0.5);
        for (g_h) |*x| x.* = rng.uniform(-1.0, 1.0);
        @memset(m_h, 0.0);

        const d_p = try allocAndUpload(hip, f32, p_h);
        defer hip.free(d_p) catch {};
        const d_g = try allocAndUpload(hip, f32, g_h);
        defer hip.free(d_g) catch {};
        const d_m = try allocAndUpload(hip, f32, m_h);
        defer hip.free(d_m) catch {};
        var scratch = try moe_loss.MuonScratch.init(hip, K, D);
        defer scratch.deinit(hip);

        try fix.kernels.muonStep(d_p, d_g, d_m, &scratch, K, D, .{ .lr = 0.02, .weight_decay = 0.0 }, null);
        try hip.deviceSynchronize();

        const p_gpu = try allocator.alloc(f32, N);
        defer allocator.free(p_gpu);
        try downloadSlice(hip, f32, p_gpu, d_p);

        // Compute transposed CPU FP64 ref: X_T is [D, K] = [16, 48]
        var x = try allocator.alloc(f64, N);
        defer allocator.free(x);
        var x_nxt = try allocator.alloc(f64, N);
        defer allocator.free(x_nxt);
        var a_mat = try allocator.alloc(f64, D * D);
        defer allocator.free(a_mat);
        var b_mat = try allocator.alloc(f64, D * D);
        defer allocator.free(b_mat);

        var norm_sq: f64 = 0.0;
        for (0..K) |k| {
            for (0..D) |d| {
                const g: f64 = g_h[k * D + d];
                const u = g + 0.95 * g;
                x[d * K + k] = u;
                norm_sq += u * u;
            }
        }
        const inv_n = 1.0 / (@sqrt(norm_sq) + 1e-7);
        for (x) |*v| v.* *= inv_n;

        for (0..5) |_| {
            for (0..D) |r| {
                for (0..D) |c| {
                    var acc: f64 = 0.0;
                    for (0..K) |k| acc += x[r * K + k] * x[c * K + k];
                    a_mat[r * D + c] = acc;
                }
            }
            for (0..D) |r| {
                for (0..D) |c| {
                    var acc: f64 = 0.0;
                    for (0..D) |k| acc += a_mat[r * D + k] * a_mat[k * D + c];
                    b_mat[r * D + c] = -4.7750 * a_mat[r * D + c] + 2.0315 * acc;
                }
            }
            for (0..D) |r| {
                for (0..K) |c| {
                    var acc: f64 = 0.0;
                    for (0..D) |k| acc += b_mat[r * D + k] * x[k * K + c];
                    x_nxt[r * K + c] = 3.4445 * x[r * K + c] + acc;
                }
            }
            @memcpy(x, x_nxt);
        }

        const eff_lr: f64 = 0.02 * 0.2 * @sqrt(@as(f64, @floatFromInt(K)));
        var max_err: f64 = 0.0;
        for (0..K) |k| {
            for (0..D) |d| {
                const p_ref = @as(f64, p_h[k * D + d]) - eff_lr * x[d * K + k];
                max_err = @max(max_err, @abs(@as(f64, p_gpu[k * D + d]) - p_ref));
            }
        }
        try std.testing.expect(max_err < 1e-4);
    }
}
