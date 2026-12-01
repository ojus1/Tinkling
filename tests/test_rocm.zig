const std = @import("std");
const rocm = @import("rocm");

test "1. HIP device detection, VRAM info, streams & events on RX 7900 XTX" {
    var hip = try rocm.Hip.init();
    defer hip.deinit();

    try hip.initDevice(0);
    const count = try hip.getDeviceCount();
    try std.testing.expect(count >= 1);

    var name_buf: [256]u8 = undefined;
    const name = try hip.deviceGetName(&name_buf, 0);
    const mem = try hip.memGetInfo();

    std.debug.print(
        "\n[test_rocm] GPU[0/{d}]: {s} | VRAM: {d:.2} GiB free / {d:.2} GiB total\n",
        .{
            count,
            name,
            @as(f64, @floatFromInt(mem.free)) / (1024.0 * 1024.0 * 1024.0),
            @as(f64, @floatFromInt(mem.total)) / (1024.0 * 1024.0 * 1024.0),
        },
    );

    try std.testing.expect(mem.total >= 16 * 1024 * 1024 * 1024);
    try std.testing.expect(mem.free > 0);

    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};

    const ev_start = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev_start) catch {};
    const ev_stop = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev_stop) catch {};

    const dev_buf = try hip.malloc(1024 * 1024);
    defer hip.free(dev_buf) catch {};

    try hip.eventRecord(ev_start, stream);
    try hip.memsetAsync(dev_buf, 0x5A, 1024 * 1024, stream);
    try hip.eventRecord(ev_stop, stream);
    try hip.eventSynchronize(ev_stop);

    const elapsed_ms = try hip.eventElapsedTime(ev_start, ev_stop);
    try std.testing.expect(elapsed_ms >= 0.0);

    var check_host: [64]u8 = undefined;
    try hip.memcpyDtoH(&check_host, dev_buf);
    for (check_host) |b| {
        try std.testing.expectEqual(@as(u8, 0x5A), b);
    }
}

test "2. Static VRAM Arena allocator (256B align, scoped reset, HWM)" {
    var hip = try rocm.Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var arena = try rocm.VramArena.init(&hip, 4096);
    defer arena.deinit();

    const p1 = try arena.alloc(13); // rounds up to 256
    const p2 = try arena.alloc(513); // rounds up to 768
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p1) % 256);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(p2) % 256);
    try std.testing.expectEqual(@as(usize, 256), @intFromPtr(p2) - @intFromPtr(p1));
    try std.testing.expectEqual(@as(usize, 1024), arena.usedBytes());

    const m = arena.mark();
    _ = try arena.alloc(2048);
    try std.testing.expectEqual(@as(usize, 3072), arena.highWaterMarkBytes());
    try std.testing.expectError(rocm.VramArena.Error.ArenaOutOfMemory, arena.alloc(2048));

    arena.resetTo(m);
    try std.testing.expectEqual(@as(usize, 1024), arena.usedBytes());
    try std.testing.expectEqual(@as(usize, 3072), arena.highWaterMarkBytes());

    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};
    const zero_ptr = try arena.allocZeroed(512, stream);
    try hip.streamSynchronize(stream);

    var hbuf: [512]u8 = @splat(0xFF);
    try hip.memcpyDtoH(&hbuf, zero_ptr);
    for (hbuf) |b| try std.testing.expectEqual(@as(u8, 0), b);

    arena.reset();
    try std.testing.expectEqual(@as(usize, 0), arena.usedBytes());
    try std.testing.expectEqual(@as(usize, 3072), arena.highWaterMarkBytes());
}

test "3. hipRTC JIT compile for gfx1100, SHA-256 disk cache, and vector kernel execution" {
    const alloc = std.testing.allocator;
    var hip = try rocm.Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var rtc = try rocm.HipRtc.init();
    defer rtc.deinit();

    const kernel_src =
        \\extern "C" __global__ void vec_axpy(const float* x, const float* y, float* out, float alpha, unsigned int n) {
        \\    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        \\    if (i < n) {
        \\        out[i] = alpha * x[i] + y[i];
        \\    }
        \\}
    ;

    var stats1: rocm.hiprtc.CompileStats = undefined;
    const hsaco1 = try rtc.compileToHsaco(alloc, kernel_src, "vec_axpy.hip", &.{}, &stats1);
    defer alloc.free(hsaco1);
    try std.testing.expect(hsaco1.len > 0);

    // Second compile with identical source must hit SHA-256 disk cache
    var stats2: rocm.hiprtc.CompileStats = undefined;
    const hsaco2 = try rtc.compileToHsaco(alloc, kernel_src, "vec_axpy.hip", &.{}, &stats2);
    defer alloc.free(hsaco2);
    try std.testing.expect(stats2.cache_hit);
    try std.testing.expectEqualSlices(u8, hsaco1, hsaco2);

    std.debug.print(
        "[test_rocm] hipRTC gfx1100 ok: {d} bytes HSACO, sha256={s}.. (1st hit={}, 2nd hit={})\n",
        .{ hsaco1.len, stats1.sha256_hex[0..12], stats1.cache_hit, stats2.cache_hit },
    );

    // Load & launch kernel on RX 7900 XTX
    const module = try hip.moduleLoadData(hsaco1);
    defer hip.moduleUnload(module) catch {};
    const func = try hip.moduleGetFunction(module, "vec_axpy");

    const n: u32 = 16384;
    const bytes = n * @sizeOf(f32);
    const h_x = try alloc.alloc(f32, n);
    defer alloc.free(h_x);
    const h_y = try alloc.alloc(f32, n);
    defer alloc.free(h_y);
    const h_out = try alloc.alloc(f32, n);
    defer alloc.free(h_out);

    for (0..n) |i| {
        const fi: f32 = @floatFromInt(i);
        h_x[i] = fi * 0.25 - 10.0;
        h_y[i] = @sin(fi * 0.01);
    }

    var d_x: ?*anyopaque = try hip.malloc(bytes);
    defer hip.free(d_x) catch {};
    var d_y: ?*anyopaque = try hip.malloc(bytes);
    defer hip.free(d_y) catch {};
    var d_out: ?*anyopaque = try hip.malloc(bytes);
    defer hip.free(d_out) catch {};

    try hip.memcpyHtoD(d_x, std.mem.sliceAsBytes(h_x));
    try hip.memcpyHtoD(d_y, std.mem.sliceAsBytes(h_y));

    var alpha: f32 = 2.5;
    var n_arg: u32 = n;
    var params = [_]?*anyopaque{
        @ptrCast(&d_x),
        @ptrCast(&d_y),
        @ptrCast(&d_out),
        @ptrCast(&alpha),
        @ptrCast(&n_arg),
    };

    const block: u32 = 256;
    const grid: u32 = (n + block - 1) / block;
    try hip.launchKernel(func, .{ grid, 1, 1 }, .{ block, 1, 1 }, 0, null, &params);
    try hip.deviceSynchronize();
    try hip.memcpyDtoH(std.mem.sliceAsBytes(h_out), d_out);

    for (0..n) |i| {
        const expected = alpha * h_x[i] + h_y[i];
        try std.testing.expect(@abs(h_out[i] - expected) < 1e-4);
    }

    // Verify invalid kernel triggers HipRtcCompilationFailed with build log
    const bad_src = "extern \"C\" __global__ void broken( { syntax error }";
    try std.testing.expectError(
        rocm.hiprtc.Error.HipRtcCompilationFailed,
        rtc.compileToHsaco(alloc, bad_src, "broken.hip", &.{}, null),
    );
}

fn verifyBf16GemmCase(
    alloc: std.mem.Allocator,
    hip: *const rocm.Hip,
    blas: *rocm.HipBlasLt,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
) !f32 {
    const a_rows = if (trans_a) k else m;
    const a_cols = if (trans_a) m else k;
    const b_rows = if (trans_b) n else k;
    const b_cols = if (trans_b) k else n;

    const h_a = try alloc.alloc(u16, a_rows * a_cols);
    defer alloc.free(h_a);
    const h_b = try alloc.alloc(u16, b_rows * b_cols);
    defer alloc.free(h_b);
    const h_c = try alloc.alloc(u16, m * n);
    defer alloc.free(h_c);

    for (0..a_rows) |r| {
        for (0..a_cols) |c| {
            const v: f32 = 0.25 * @sin(@as(f32, @floatFromInt(r)) * 0.17 + @as(f32, @floatFromInt(c)) * 0.09);
            h_a[r * a_cols + c] = rocm.f32ToBf16(v);
        }
    }
    for (0..b_rows) |r| {
        for (0..b_cols) |c| {
            const v: f32 = 0.25 * @cos(@as(f32, @floatFromInt(r)) * 0.13 - @as(f32, @floatFromInt(c)) * 0.11);
            h_b[r * b_cols + c] = rocm.f32ToBf16(v);
        }
    }

    const d_a = try hip.malloc(h_a.len * 2);
    defer hip.free(d_a) catch {};
    const d_b = try hip.malloc(h_b.len * 2);
    defer hip.free(d_b) catch {};
    const d_c = try hip.malloc(h_c.len * 2);
    defer hip.free(d_c) catch {};

    try hip.memcpyHtoD(d_a, std.mem.sliceAsBytes(h_a));
    try hip.memcpyHtoD(d_b, std.mem.sliceAsBytes(h_b));

    try blas.gemmBf16(m, n, k, 1.0, d_a, trans_a, d_b, trans_b, 0.0, d_c, null);
    try hip.deviceSynchronize();
    try hip.memcpyDtoH(std.mem.sliceAsBytes(h_c), d_c);

    var max_err: f32 = 0.0;
    for (0..m) |i| {
        for (0..n) |j| {
            var acc: f32 = 0.0;
            for (0..k) |p| {
                const av = if (trans_a) rocm.bf16ToF32(h_a[p * m + i]) else rocm.bf16ToF32(h_a[i * k + p]);
                const bv = if (trans_b) rocm.bf16ToF32(h_b[j * k + p]) else rocm.bf16ToF32(h_b[p * n + j]);
                acc += av * bv;
            }
            const got = rocm.bf16ToF32(h_c[i * n + j]);
            const err = @abs(got - acc);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

test "4. hipBLASLt BF16 WMMA & FP32 GEMM correctness + [4096,2304]x[2304,3072] TFLOP/s benchmark" {
    const alloc = std.testing.allocator;
    var hip = try rocm.Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var blas = try rocm.HipBlasLt.init(alloc, &hip, 32 * 1024 * 1024);
    defer blas.deinit();

    const ver = try blas.getVersion();
    try std.testing.expect(ver > 0);

    // Verify all 4 transpose combinations (NN, NT, TN, TT) in BF16 with FP32 accumulation
    const err_nn = try verifyBf16GemmCase(alloc, &hip, &blas, 64, 48, 32, false, false);
    const err_nt = try verifyBf16GemmCase(alloc, &hip, &blas, 64, 48, 32, false, true);
    const err_tn = try verifyBf16GemmCase(alloc, &hip, &blas, 64, 48, 32, true, false);
    const err_tt = try verifyBf16GemmCase(alloc, &hip, &blas, 64, 48, 32, true, true);

    std.debug.print(
        "[test_rocm] hipBLASLt v{d} BF16 max_err: NN={d:.5}, NT={d:.5}, TN={d:.5}, TT={d:.5}\n",
        .{ ver, err_nn, err_nt, err_tn, err_tt },
    );

    try std.testing.expect(err_nn < 1e-2);
    try std.testing.expect(err_nt < 1e-2);
    try std.testing.expect(err_tn < 1e-2);
    try std.testing.expect(err_tt < 1e-2);

    // Also verify FP32 GEMM (row-major NT)
    {
        const m: usize = 32;
        const n: usize = 32;
        const k: usize = 32;
        var h_a: [m * k]f32 = undefined;
        var h_b: [n * k]f32 = undefined;
        var h_c: [m * n]f32 = undefined;
        for (0..m * k) |i| h_a[i] = @sin(@as(f32, @floatFromInt(i)) * 0.05);
        for (0..n * k) |i| h_b[i] = @cos(@as(f32, @floatFromInt(i)) * 0.07);

        const d_a = try hip.malloc(m * k * 4);
        defer hip.free(d_a) catch {};
        const d_b = try hip.malloc(n * k * 4);
        defer hip.free(d_b) catch {};
        const d_c = try hip.malloc(m * n * 4);
        defer hip.free(d_c) catch {};

        try hip.memcpyHtoD(d_a, std.mem.sliceAsBytes(&h_a));
        try hip.memcpyHtoD(d_b, std.mem.sliceAsBytes(&h_b));
        try blas.gemmF32(m, n, k, 1.0, d_a, false, d_b, true, 0.0, d_c, null);
        try hip.deviceSynchronize();
        try hip.memcpyDtoH(std.mem.sliceAsBytes(&h_c), d_c);

        var max_f32_err: f32 = 0.0;
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0.0;
                for (0..k) |p| acc += h_a[i * k + p] * h_b[j * k + p];
                const e = @abs(h_c[i * n + j] - acc);
                if (e > max_f32_err) max_f32_err = e;
            }
        }
        try std.testing.expect(max_f32_err < 1e-4);
    }

    // Also verify BF16 -> FP32 mixed output GEMM (used for chunked LM head logits)
    {
        const m: usize = 32;
        const n: usize = 64;
        const k: usize = 48;
        var h_a: [m * k]u16 = undefined;
        var h_b: [n * k]u16 = undefined;
        var h_c: [m * n]f32 = undefined;
        for (0..m * k) |i| h_a[i] = rocm.f32ToBf16(0.25 * @sin(@as(f32, @floatFromInt(i)) * 0.07));
        for (0..n * k) |i| h_b[i] = rocm.f32ToBf16(0.25 * @cos(@as(f32, @floatFromInt(i)) * 0.05));

        const d_a = try hip.malloc(m * k * 2);
        defer hip.free(d_a) catch {};
        const d_b = try hip.malloc(n * k * 2);
        defer hip.free(d_b) catch {};
        const d_c = try hip.malloc(m * n * 4);
        defer hip.free(d_c) catch {};

        try hip.memcpyHtoD(d_a, std.mem.sliceAsBytes(&h_a));
        try hip.memcpyHtoD(d_b, std.mem.sliceAsBytes(&h_b));
        try blas.gemmBf16ToF32(m, n, k, 1.0, d_a, false, d_b, true, 0.0, d_c, null);
        try hip.deviceSynchronize();
        try hip.memcpyDtoH(std.mem.sliceAsBytes(&h_c), d_c);

        var max_mix_err: f32 = 0.0;
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0.0;
                for (0..k) |p| acc += rocm.bf16ToF32(h_a[i * k + p]) * rocm.bf16ToF32(h_b[j * k + p]);
                const e = @abs(h_c[i * n + j] - acc);
                if (e > max_mix_err) max_mix_err = e;
            }
        }
        try std.testing.expect(max_mix_err < 1e-4);
    }

    // Live RX 7900 XTX BF16 GEMM benchmark: [4096, 2304] x [2304, 3072]
    const bm: usize = 4096;
    const bk: usize = 2304;
    const bn: usize = 3072;
    const d_ba = try hip.malloc(bm * bk * 2);
    defer hip.free(d_ba) catch {};
    const d_bb = try hip.malloc(bn * bk * 2);
    defer hip.free(d_bb) catch {};
    const d_bc = try hip.malloc(bm * bn * 2);
    defer hip.free(d_bc) catch {};

    try hip.memset(d_ba, 0x3C, bm * bk * 2);
    try hip.memset(d_bb, 0x3C, bn * bk * 2);

    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};
    const ev0 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev0) catch {};
    const ev1 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev1) catch {};

    // Warmup
    for (0..5) |_| {
        try blas.gemmBf16(bm, bn, bk, 1.0, d_ba, false, d_bb, true, 0.0, d_bc, stream);
    }
    try hip.streamSynchronize(stream);

    const iters: usize = 30;
    try hip.eventRecord(ev0, stream);
    for (0..iters) |_| {
        try blas.gemmBf16(bm, bn, bk, 1.0, d_ba, false, d_bb, true, 0.0, d_bc, stream);
    }
    try hip.eventRecord(ev1, stream);
    try hip.eventSynchronize(ev1);

    const total_ms = try hip.eventElapsedTime(ev0, ev1);
    const avg_ms = total_ms / @as(f32, @floatFromInt(iters));
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(bm)) * @as(f64, @floatFromInt(bn)) * @as(f64, @floatFromInt(bk));
    const tflops: f64 = (flops / (@as(f64, avg_ms) * 1e-3)) / 1e12;

    std.debug.print(
        "[test_rocm] BF16 GEMM [4096,2304]x[2304,3072]: {d:.3} ms/iter -> {d:.2} TFLOP/s\n",
        .{ avg_ms, tflops },
    );
    try std.testing.expect(tflops > 10.0);
}

test "5. 3-Tier Async Checkpoint Cache round-trip (Tier 0->1->2->1->0) bit-exact + PCIe 3.0 GB/s" {
    const alloc = std.testing.allocator;
    var hip = try rocm.Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    const compute_stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(compute_stream) catch {};

    const slot_bytes: usize = 16 * 1024 * 1024; // 16 MiB per slot
    const num_slots: usize = 4;
    const tier1_slots: usize = 2; // Forces 2 slots to spill to Tier 2 NVMe!

    var cache = try rocm.TierCache.init(alloc, &hip, .{
        .slot_bytes = slot_bytes,
        .num_slots = num_slots,
        .tier1_slots = tier1_slots,
        .spill_path = "/tmp/inkling_test_tier2_spill.bin",
        .unlink_spill_on_deinit = true,
        .use_vram_staging = true,
    });
    defer cache.deinit();

    const gpu_work = try hip.malloc(slot_bytes);
    defer hip.free(gpu_work) catch {};
    const gpu_recv = try hip.malloc(slot_bytes);
    defer hip.free(gpu_recv) catch {};

    // Prepare 4 distinct deterministic patterns
    const host_patterns = try alloc.alloc([]u8, num_slots);
    defer {
        for (host_patterns) |p| alloc.free(p);
        alloc.free(host_patterns);
    }
    for (0..num_slots) |s| {
        host_patterns[s] = try alloc.alloc(u8, slot_bytes);
        const words: []u64 = std.mem.bytesAsSlice(u64, @as([]align(8) u8, @alignCast(host_patterns[s])));
        var state: u64 = 0x9E3779B97F4A7C15 +% (@as(u64, @intCast(s)) *% 0xBF58476D1CE4E5B9);
        for (words) |*w| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            w.* = state;
        }
    }

    // Offload all 4 slots sequentially: slots 0 & 1 will spill Tier 0 -> Tier 1 -> Tier 2!
    for (0..num_slots) |s| {
        try hip.memcpyAsync(gpu_work, host_patterns[s].ptr, slot_bytes, .HostToDevice, compute_stream);
        try cache.offloadAsync(s, gpu_work, compute_stream);
    }
    try hip.streamSynchronize(compute_stream);
    try cache.syncCopyStream();

    // Verify Tier 2 spills actually occurred
    try std.testing.expectEqual(@as(usize, 2), cache.stats.tier2_spills);
    try std.testing.expectEqual(rocm.TierCache.SlotLocation.tier2, try cache.slotLocation(0));
    try std.testing.expectEqual(rocm.TierCache.SlotLocation.tier2, try cache.slotLocation(1));
    try std.testing.expectEqual(rocm.TierCache.SlotLocation.tier1, try cache.slotLocation(2));
    try std.testing.expectEqual(rocm.TierCache.SlotLocation.tier1, try cache.slotLocation(3));

    // Prefetch all 4 slots back (starting from spilled slots 0 & 1 -> Tier 2 -> Tier 1 -> GPU) and check bit-exactness!
    const host_verify = try alloc.alloc(u8, slot_bytes);
    defer alloc.free(host_verify);

    for (0..num_slots) |s| {
        try hip.memsetAsync(gpu_recv, 0, slot_bytes, compute_stream);
        try cache.prefetchAsync(s, gpu_recv, compute_stream);
        try cache.waitReady(s, compute_stream);
        try hip.streamSynchronize(compute_stream);

        try hip.memcpyDtoH(host_verify, gpu_recv);
        try std.testing.expectEqualSlices(u8, host_patterns[s], host_verify);
    }
    try std.testing.expect(cache.stats.tier2_reloads >= 2);

    // Measure sustained PCIe 3.0 x16 D2H and H2D bandwidth using pinned host memory (64 MiB)
    const bw_bytes: usize = 64 * 1024 * 1024;
    const pinned_host = try hip.hostMalloc(bw_bytes, rocm.hip.hipHostMallocDefault);
    defer hip.hostFree(pinned_host) catch {};
    const gpu_bw = try hip.malloc(bw_bytes);
    defer hip.free(gpu_bw) catch {};

    const ev0 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev0) catch {};
    const ev1 = try hip.eventCreate(rocm.hip.hipEventDefault);
    defer hip.eventDestroy(ev1) catch {};

    const bw_iters: usize = 10;
    // Warmup
    try hip.memcpyAsync(pinned_host, gpu_bw, bw_bytes, .DeviceToHost, compute_stream);
    try hip.memcpyAsync(gpu_bw, pinned_host, bw_bytes, .HostToDevice, compute_stream);
    try hip.streamSynchronize(compute_stream);

    try hip.eventRecord(ev0, compute_stream);
    for (0..bw_iters) |_| {
        try hip.memcpyAsync(pinned_host, gpu_bw, bw_bytes, .DeviceToHost, compute_stream);
    }
    try hip.eventRecord(ev1, compute_stream);
    try hip.eventSynchronize(ev1);
    const d2h_ms = try hip.eventElapsedTime(ev0, ev1);
    const d2h_gbps = (@as(f64, @floatFromInt(bw_bytes * bw_iters)) / (@as(f64, d2h_ms) * 1e-3)) / 1e9;

    try hip.eventRecord(ev0, compute_stream);
    for (0..bw_iters) |_| {
        try hip.memcpyAsync(gpu_bw, pinned_host, bw_bytes, .HostToDevice, compute_stream);
    }
    try hip.eventRecord(ev1, compute_stream);
    try hip.eventSynchronize(ev1);
    const h2d_ms = try hip.eventElapsedTime(ev0, ev1);
    const h2d_gbps = (@as(f64, @floatFromInt(bw_bytes * bw_iters)) / (@as(f64, h2d_ms) * 1e-3)) / 1e9;

    std.debug.print(
        "[test_rocm] 3-Tier Cache bit-exact PASS (spills={d}, reloads={d}) | PCIe pinned D2H: {d:.2} GB/s, H2D: {d:.2} GB/s\n",
        .{ cache.stats.tier2_spills, cache.stats.tier2_reloads, d2h_gbps, h2d_gbps },
    );
    try std.testing.expect(d2h_gbps > 2.0);
    try std.testing.expect(h2d_gbps > 2.0);
}
