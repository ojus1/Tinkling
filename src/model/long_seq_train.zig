const std = @import("std");
const rocm = @import("rocm");
const config = @import("config.zig");
const attn_mod = @import("kernels_attn");
const moe_mod = @import("kernels_moe");
const inkling2 = @import("inkling2.zig");
const Inkling2Engine = inkling2.Inkling2Engine;
const SoftPromptState = inkling2.SoftPromptState;
const ForwardBackwardResult = inkling2.ForwardBackwardResult;
const RlLossInputs = inkling2.RlLossInputs;
const LossFnType = moe_mod.LossFnType;

/// Pure anonymous virtual RAM slab (`MAP_PRIVATE | MAP_ANONYMOUS`), avoiding file-backed
/// `/tmp` dirty-page writeback stalls while giving zero-fragmentation multi-GiB page-aligned
/// buffers (total ~42.5 GiB at 128K P=3 with dynamic exact `n_blocks` sizing).
const HostSlab = struct {
    allocator: std.mem.Allocator,
    bytes: []align(std.heap.page_size_min) u8,
    is_mmap: bool,

    fn init(allocator: std.mem.Allocator, total_bytes: usize) !HostSlab {
        const size = std.mem.alignForward(usize, @max(total_bytes, 4096), std.heap.page_size_min);
        if (size > 256 * 1024 * 1024) {
            const mapped = try std.posix.mmap(
                null,
                size,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                -1,
                0,
            );
            return .{ .allocator = allocator, .bytes = mapped, .is_mmap = true };
        }
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), size);
        @memset(buf, 0);
        return .{ .allocator = allocator, .bytes = buf, .is_mmap = false };
    }

    fn deinit(self: *HostSlab) void {
        if (self.is_mmap) {
            std.posix.munmap(self.bytes);
        } else {
            self.allocator.free(self.bytes);
        }
    }
};

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
const POSIX_FADV_DONTNEED: c_int = 4;

fn readMemAvailableBytes() ?usize {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var toks = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
            if (toks.next()) |kb_str| {
                const kb = std.fmt.parseInt(usize, kb_str, 10) catch return null;
                return kb * 1024;
            }
        }
    }
    return null;
}

fn pwriteAll(fd: c_int, buf: [*]const u8, len: usize, base_offset: usize) !void {
    var done: usize = 0;
    while (done < len) {
        const n = std.c.pwrite(fd, buf + done, len - done, @intCast(base_offset + done));
        if (n <= 0) return error.LongSeqSpillIoError;
        done += @intCast(n);
    }
    _ = posix_fadvise(fd, @intCast(base_offset), @intCast(len), POSIX_FADV_DONTNEED);
}

fn preadAll(fd: c_int, buf: [*]u8, len: usize, base_offset: usize) !void {
    var done: usize = 0;
    while (done < len) {
        const n = std.c.pread(fd, buf + done, len - done, @intCast(base_offset + done));
        if (n <= 0) return error.LongSeqSpillIoError;
        done += @intCast(n);
    }
}

/// Host-side bank for `[T_total, D]` forward activations (`h_slots`, FP32 for <=32K or BF16 for >32K)
/// and FP32 reverse-mode gradients (`d_slots`).
/// Automatically spills `h_slots` to an unlinked NVMe temp file (`pread`/`pwrite` + `POSIX_FADV_DONTNEED`)
/// whenever keeping both `h_slots` and `d_slots` in RAM would leave < 18 GiB headroom for the host OS/desktop,
/// preventing `systemd-oomd` desktop kills on 64 GiB workstations!
const HostSeqBank = struct {
    allocator: std.mem.Allocator,
    slab: HostSlab,
    h_spill_fd: c_int = -1,
    h_io_buf: []u8 = &.{},
    T_total: u32,
    D: u32,
    h_is_bf16: bool,
    n_h: usize,
    n_d: usize,
    h_slot_bytes: usize,
    d_slot_bytes: usize,
    d_base_off: usize,

    fn init(allocator: std.mem.Allocator, T_total: u32, D: u32, n_h: usize, n_d: usize, h_is_bf16: bool) !HostSeqBank {
        const h_elem: usize = if (h_is_bf16) @sizeOf(u16) else @sizeOf(f32);
        const h_slot_bytes = std.mem.alignForward(usize, @as(usize, T_total) * D * h_elem, 4096);
        const d_slot_bytes = std.mem.alignForward(usize, @as(usize, T_total) * D * @sizeOf(f32), 4096);
        const h_total = n_h * h_slot_bytes;
        const d_total = n_d * d_slot_bytes;

        const DESKTOP_HEADROOM_SPILL: usize = 18 * 1024 * 1024 * 1024; // Leave >=18 GiB RAM free before spilling h_slots
        const DESKTOP_HEADROOM_HARD: usize = 10 * 1024 * 1024 * 1024;  // Hard >=10 GiB safety floor
        const BWD_SLAB_RESERVE: usize = 4 * 1024 * 1024 * 1024;        // ~3.2 GiB bwd_slab + misc

        var spill_h = false;
        if (readMemAvailableBytes()) |avail| {
            if (h_total > 256 * 1024 * 1024 and (h_total + d_total + BWD_SLAB_RESERVE + DESKTOP_HEADROOM_SPILL > avail)) {
                spill_h = true;
            }
            const ram_needed = (if (spill_h) 0 else h_total) + d_total + BWD_SLAB_RESERVE;
            if (d_total > 256 * 1024 * 1024 and (ram_needed + DESKTOP_HEADROOM_HARD > avail)) {
                std.log.err("[long_seq_train] Refusing {d:.2} GiB allocation with only {d:.2} GiB MemAvailable (protecting OS/desktop from OOM)", .{
                    @as(f64, @floatFromInt(ram_needed)) / (1024.0 * 1024.0 * 1024.0),
                    @as(f64, @floatFromInt(avail)) / (1024.0 * 1024.0 * 1024.0),
                });
                return error.InsufficientHostRam;
            }
        }

        var h_spill_fd: c_int = -1;
        var h_io_buf: []u8 = &.{};
        if (spill_h) {
            var path_buf: [128]u8 = @splat(0);
            const path = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "/tmp/inkling_long_h_{d}_{d}.bin", .{
                std.c.getpid(), @intFromPtr(&path_buf),
            }) catch return error.LongSeqSpillIoError;
            path_buf[path.len] = 0;
            const path_z: [*:0]const u8 = @ptrCast(&path_buf);
            const fd = std.c.open(path_z, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
            if (fd < 0) return error.LongSeqSpillIoError;
            _ = std.c.unlink(path_z);
            if (std.c.ftruncate(fd, @intCast(@max(h_total, 4096))) != 0) {
                _ = std.c.close(fd);
                return error.LongSeqSpillIoError;
            }
            h_spill_fd = fd;
            const max_chunk_bytes = @as(usize, @min(T_total, 4096)) * D * h_elem;
            h_io_buf = try allocator.alloc(u8, @max(max_chunk_bytes, 4096));
            std.log.info("[long_seq_train] Auto-spilling {d:.2} GiB forward h_slots to NVMe (keeping only {d:.2} GiB d_slots in RAM for OOM safety)", .{
                @as(f64, @floatFromInt(h_total)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(d_total)) / (1024.0 * 1024.0 * 1024.0),
            });
        }
        errdefer {
            if (h_io_buf.len > 0) allocator.free(h_io_buf);
            if (h_spill_fd >= 0) _ = std.c.close(h_spill_fd);
        }

        const d_base_off = if (spill_h) 0 else h_total;
        const total = d_base_off + d_total;
        const slab = try HostSlab.init(allocator, total);
        return .{
            .allocator = allocator,
            .slab = slab,
            .h_spill_fd = h_spill_fd,
            .h_io_buf = h_io_buf,
            .T_total = T_total,
            .D = D,
            .h_is_bf16 = h_is_bf16,
            .n_h = n_h,
            .n_d = n_d,
            .h_slot_bytes = h_slot_bytes,
            .d_slot_bytes = d_slot_bytes,
            .d_base_off = d_base_off,
        };
    }

    fn deinit(self: *HostSeqBank) void {
        self.slab.deinit();
        if (self.h_io_buf.len > 0) self.allocator.free(self.h_io_buf);
        if (self.h_spill_fd >= 0) _ = std.c.close(self.h_spill_fd);
    }

    fn hChunkOffset(self: *const HostSeqBank, slot: usize, c0: u32) usize {
        const elem: usize = if (self.h_is_bf16) @sizeOf(u16) else @sizeOf(f32);
        return slot * self.h_slot_bytes + @as(usize, c0) * self.D * elem;
    }

    fn hChunkBytes(self: *const HostSeqBank, slot: usize, c0: u32, c_len: u32) []u8 {
        const elem: usize = if (self.h_is_bf16) @sizeOf(u16) else @sizeOf(f32);
        const off = self.hChunkOffset(slot, c0);
        return self.slab.bytes[off .. off + @as(usize, c_len) * self.D * elem];
    }

    fn dSlotF32(self: *const HostSeqBank, slot: usize) []f32 {
        const off = self.d_base_off + slot * self.d_slot_bytes;
        const n_elem = @as(usize, self.T_total) * self.D;
        return @as([*]f32, @ptrCast(@alignCast(self.slab.bytes.ptr + off)))[0..n_elem];
    }

    fn dChunkF32(self: *const HostSeqBank, slot: usize, c0: u32, c_len: u32) []f32 {
        const full = self.dSlotF32(slot);
        const off = @as(usize, c0) * self.D;
        return full[off .. off + @as(usize, c_len) * self.D];
    }

    fn zeroDSlot(self: *HostSeqBank, slot: usize) void {
        @memset(self.dSlotF32(slot), 0.0);
    }

    fn copyDSlot(self: *HostSeqBank, dst_slot: usize, src_slot: usize) void {
        @memcpy(self.dSlotF32(dst_slot), self.dSlotF32(src_slot));
    }

    fn addDSlotInplace(self: *HostSeqBank, dst_slot: usize, src_slot: usize) void {
        const dst = self.dSlotF32(dst_slot);
        const src = self.dSlotF32(src_slot);
        for (dst, src) |*d, s| d.* += s;
    }

    fn uploadHChunkF32(
        self: *const HostSeqBank,
        engine: *Inkling2Engine,
        slot: usize,
        c0: u32,
        c_len: u32,
        dst_gpu_f32: *anyopaque,
        scratch_bf16: ?*anyopaque,
    ) !void {
        const elem: usize = if (self.h_is_bf16) @sizeOf(u16) else @sizeOf(f32);
        const n_bytes = @as(usize, c_len) * self.D * elem;
        const src_b: []u8 = if (self.h_spill_fd >= 0) blk: {
            try preadAll(self.h_spill_fd, self.h_io_buf.ptr, n_bytes, self.hChunkOffset(slot, c0));
            break :blk self.h_io_buf[0..n_bytes];
        } else self.hChunkBytes(slot, c0, c_len);

        if (self.h_is_bf16) {
            const tmp = scratch_bf16.?;
            try engine.hip_ctx.memcpyAsync(tmp, @ptrCast(src_b.ptr), src_b.len, .HostToDevice, engine.compute_stream);
            try engine.moe.bf16ToFp32(tmp, dst_gpu_f32, @as(usize, c_len) * self.D, engine.compute_stream);
        } else {
            try engine.hip_ctx.memcpyAsync(dst_gpu_f32, @ptrCast(src_b.ptr), src_b.len, .HostToDevice, engine.compute_stream);
        }
        if (self.h_spill_fd >= 0) {
            try engine.hip_ctx.streamSynchronize(engine.compute_stream);
        }
    }

    fn downloadHChunkF32(
        self: *HostSeqBank,
        engine: *Inkling2Engine,
        slot: usize,
        c0: u32,
        c_len: u32,
        src_gpu_f32: *const anyopaque,
        scratch_bf16: ?*anyopaque,
    ) !void {
        const elem: usize = if (self.h_is_bf16) @sizeOf(u16) else @sizeOf(f32);
        const n_bytes = @as(usize, c_len) * self.D * elem;
        const dst_b: []u8 = if (self.h_spill_fd >= 0) self.h_io_buf[0..n_bytes] else self.hChunkBytes(slot, c0, c_len);
        if (self.h_is_bf16) {
            const tmp = scratch_bf16.?;
            try engine.moe.fp32ToBf16(src_gpu_f32, tmp, @as(usize, c_len) * self.D, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(@ptrCast(dst_b.ptr), tmp, dst_b.len, .DeviceToHost, engine.compute_stream);
        } else {
            try engine.hip_ctx.memcpyAsync(@ptrCast(dst_b.ptr), src_gpu_f32, dst_b.len, .DeviceToHost, engine.compute_stream);
        }
        try engine.hip_ctx.streamSynchronize(engine.compute_stream);
        if (self.h_spill_fd >= 0) {
            try pwriteAll(self.h_spill_fd, dst_b.ptr, n_bytes, self.hChunkOffset(slot, c0));
        }
    }

    fn uploadBlocksChunkF32(
        self: *const HostSeqBank,
        engine: *Inkling2Engine,
        block_h_slots: []const usize,
        c0: u32,
        c_len: u32,
        dst_blocks_gpu: *anyopaque,
        tmp_f32: *anyopaque,
        tmp_bf16: ?*anyopaque,
    ) !void {
        const nb: u32 = @intCast(block_h_slots.len);
        if (nb == 0) return;
        for (block_h_slots, 0..) |h_slot, b| {
            try self.uploadHChunkF32(engine, h_slot, c0, c_len, tmp_f32, tmp_bf16);
            try engine.helpers.insertQSlice(tmp_f32, dst_blocks_gpu, c_len, nb, @intCast(b), self.D, engine.compute_stream);
        }
    }

    fn uploadDChunkF32(
        self: *const HostSeqBank,
        engine: *Inkling2Engine,
        d_slot: usize,
        c0: u32,
        c_len: u32,
        dst_gpu_f32: *anyopaque,
    ) !void {
        const src = self.dChunkF32(d_slot, c0, c_len);
        try engine.hip_ctx.memcpyAsync(dst_gpu_f32, @ptrCast(src.ptr), src.len * @sizeOf(f32), .HostToDevice, engine.compute_stream);
    }

    fn accumDChunkFromGpu(
        self: *HostSeqBank,
        engine: *Inkling2Engine,
        d_slot: usize,
        c0: u32,
        c_len: u32,
        src_gpu_f32: *const anyopaque,
        host_stage: []f32,
    ) !void {
        const n_elem = @as(usize, c_len) * self.D;
        try engine.hip_ctx.memcpyAsync(@ptrCast(host_stage.ptr), src_gpu_f32, n_elem * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
        try engine.hip_ctx.streamSynchronize(engine.compute_stream);
        const dst = self.dChunkF32(d_slot, c0, c_len);
        for (dst, host_stage[0..n_elem]) |*d, s| d.* += s;
    }

    fn accumBlocksDChunkFromGpu(
        self: *HostSeqBank,
        engine: *Inkling2Engine,
        d_block_slots: []const usize,
        c0: u32,
        c_len: u32,
        src_blocks_gpu: *const anyopaque,
        tmp_f32: *anyopaque,
        host_stage: []f32,
    ) !void {
        const nb: u32 = @intCast(d_block_slots.len);
        if (nb == 0) return;
        for (d_block_slots, 0..) |ds, b| {
            try engine.helpers.extractQSlice(src_blocks_gpu, tmp_f32, c_len, nb, @intCast(b), self.D, engine.compute_stream);
            try self.accumDChunkFromGpu(engine, ds, c0, c_len, tmp_f32, host_stage);
        }
    }
};

/// Single reusable host slab (~3.2 GiB at 128K) holding per-layer Q/dO/Rel/LSE/D and K/V backward
/// buffers during `runLongLayerBackward`. Freed automatically when `forwardBackwardLongSeq` returns.
const LayerBwdHostSlab = struct {
    slab: HostSlab,
    q_off: usize,
    do_off: usize,
    rel_off: usize,
    lse_off: usize,
    dbuf_off: usize,
    k_raw_off: usize,
    v_raw_off: usize,
    k_dyn_off: usize,
    v_dyn_off: usize,
    dk_all_off: usize,
    dv_all_off: usize,
    dk_conv_off: usize,
    dv_conv_off: usize,
    tile_lse_elems: usize,

    fn init(allocator: std.mem.Allocator, T_total: u32, T_chunk: u32, H_q: u32, H_kv: u32, D_h: u32, d_rel: u32, K_conv: u32) !LayerBwdHostSlab {
        const n_tiles = (T_total + T_chunk - 1) / T_chunk;
        const tile_lse_elems = @as(usize, H_q) * T_chunk;
        var cur: usize = 0;
        const alignUp = struct {
            fn f(x: usize) usize {
                return std.mem.alignForward(usize, @max(x, 256), 4096);
            }
        }.f;

        const q_off = cur;
        cur += alignUp(@as(usize, T_total) * H_q * D_h * @sizeOf(u16));
        const do_off = cur;
        cur += alignUp(@as(usize, T_total) * H_q * D_h * @sizeOf(u16));
        const rel_off = cur;
        cur += alignUp(@as(usize, T_total) * H_q * d_rel * @sizeOf(u16));
        const lse_off = cur;
        cur += alignUp(@as(usize, n_tiles) * tile_lse_elems * @sizeOf(f32));
        const dbuf_off = cur;
        cur += alignUp(@as(usize, n_tiles) * tile_lse_elems * @sizeOf(f32));
        const k_raw_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
        const v_raw_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
        const k_dyn_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * K_conv * @sizeOf(u16));
        const v_dyn_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * K_conv * @sizeOf(u16));
        const dk_all_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
        const dv_all_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
        const dk_conv_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
        const dv_conv_off = cur;
        cur += alignUp(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));

        const slab = try HostSlab.init(allocator, cur);
        return .{
            .slab = slab,
            .q_off = q_off,
            .do_off = do_off,
            .rel_off = rel_off,
            .lse_off = lse_off,
            .dbuf_off = dbuf_off,
            .k_raw_off = k_raw_off,
            .v_raw_off = v_raw_off,
            .k_dyn_off = k_dyn_off,
            .v_dyn_off = v_dyn_off,
            .dk_all_off = dk_all_off,
            .dv_all_off = dv_all_off,
            .dk_conv_off = dk_conv_off,
            .dv_conv_off = dv_conv_off,
            .tile_lse_elems = tile_lse_elems,
        };
    }

    fn deinit(self: *LayerBwdHostSlab) void {
        self.slab.deinit();
    }

    fn ptrAt(self: *const LayerBwdHostSlab, base: usize, elem_off: usize, elem_size: usize) *anyopaque {
        return @ptrCast(self.slab.bytes.ptr + base + elem_off * elem_size);
    }
};

const MAX_BLOCKS: usize = 12;

const LongVisitMeta = struct {
    phys_layer: u32,
    pass_idx: u32,
    in_h_slot: usize,
    n_blocks_in: u32,
    block_h_slots: [MAX_BLOCKS]usize,
    has_messages: bool,
    prev_h_slot: usize,
    prev_n_blocks: u32,
    prev_blocks_start: u32,
    prev_block_h_slots: [MAX_BLOCKS]usize,
    prev_total_blocks: u32,
};

/// Runs exact tiled Forward + Backward for ultra-long sequences (32K / 64K / 128K `P=3` VarLoop!)
/// inside the existing 1.5 GiB GPU `VramArena` (`~20.4 GiB` Peak Server VRAM on 24 GiB RX 7900 XTX).
pub fn forwardBackwardLongSeq(
    engine: *Inkling2Engine,
    tokens: []const u32,
    targets: []const i32,
    weights_opt: ?[]const f32,
    loss_type: LossFnType,
    rl_inputs: ?RlLossInputs,
    soft_prompt: ?*SoftPromptState,
    active_passes_opt: ?u32,
    skip_backward: bool,
    chunk_size_override: ?u32,
) !ForwardBackwardResult {
    if (tokens.len == 0 or targets.len != tokens.len) return error.InvalidInputLength;
    const passes = engine.cfg.loop_config.clampPasses(active_passes_opt);
    const D: u32 = engine.cfg.hidden_size;
    const V: u32 = engine.cfg.unpadded_vocab_size;
    const K_sp: u32 = if (soft_prompt) |sp| sp.num_tokens else 0;
    const pinned_prefix_len: u32 = if (soft_prompt) |sp| sp.pinnedPrefixLen() else 0;
    const T_tok: u32 = @intCast(tokens.len);
    const T_total: u32 = K_sp + T_tok;
    const T_chunk: u32 = @min(T_total, chunk_size_override orelse 2048);
    const n_tiles: u32 = (T_total + T_chunk - 1) / T_chunk;
    const core_start = engine.cfg.loop_config.core_start;
    const core_end = engine.cfg.loop_config.core_end;
    const core_len = engine.cfg.loop_config.coreLayerCount();
    const n_visits = engine.cfg.numLayerVisits(passes);
    const K_conv: u32 = engine.cfg.sconv_kernel_size;
    const hist_taps: usize = if (K_conv > 1) K_conv - 1 else 1;
    const attn_sconv_snap_bytes: usize = @as(usize, D) * hist_taps * @sizeOf(f32);

    engine.arena.reset();

    // Compute exact dynamic block-boundary slot counts for this model config
    // (on TML-d24-varloop-research: pre_loop=0, pass_end=2, final=4 -> ONLY 10 FP32 d_slots = 11.25 GiB at 128K instead of 36 GiB!).
    var pre_loop_blocks_exact: usize = 0;
    {
        var sl: u32 = 0;
        while (sl < core_start) : (sl += 1) {
            if (engine.cfg.isBlockBoundary(sl)) pre_loop_blocks_exact += 1;
        }
    }
    var pass_end_blocks_exact: usize = pre_loop_blocks_exact;
    {
        var scl: u32 = 0;
        while (scl < core_len) : (scl += 1) {
            if (engine.cfg.isBlockBoundary(core_start + scl)) pass_end_blocks_exact += 1;
        }
    }
    var final_blocks_exact: usize = pass_end_blocks_exact;
    {
        var sl: u32 = core_end;
        while (sl < engine.cfg.num_hidden_layers) : (sl += 1) {
            if (engine.cfg.isBlockBoundary(sl)) final_blocks_exact += 1;
        }
    }
    const cur_blocks_cap: usize = @max(final_blocks_exact, 1);
    const prev_blocks_cap: usize = if (passes > 1) pass_end_blocks_exact else 0;
    const pre_loop_blocks_cap: usize = pre_loop_blocks_exact;
    if (final_blocks_exact > MAX_BLOCKS) return error.InvalidInputLength;

    // Allocate host sequence bank:
    //   h_slots: [0 .. n_visits + 2)
    //   d_slots (when !skip_backward):
    //     0 = d_cur_h, 1 = d_next_h, 2 = d_pre_loop_h, 3 = d_prev_pass_h
    //     [4 .. 4 + cur_blocks_cap) = d_cur_blocks
    //     [.. + prev_blocks_cap) = d_prev_pass_blocks
    //     [.. + pre_loop_blocks_cap) = d_pre_loop_blocks
    const D_CUR_H: usize = 0;
    const D_NEXT_H: usize = 1;
    const D_PRE_LOOP_H: usize = 2;
    const D_PREV_PASS_H: usize = 3;
    const D_CUR_BLOCKS_BASE: usize = 4;
    const D_PREV_BLOCKS_BASE: usize = D_CUR_BLOCKS_BASE + cur_blocks_cap;
    const D_PRE_LOOP_BLOCKS_BASE: usize = D_PREV_BLOCKS_BASE + prev_blocks_cap;
    const N_D_SLOTS: usize = if (skip_backward) 0 else (D_PRE_LOOP_BLOCKS_BASE + pre_loop_blocks_cap);

    const h_is_bf16 = (T_total > 32768);
    var bank = try HostSeqBank.init(engine.allocator, T_total, D, n_visits + 2, N_D_SLOTS, h_is_bf16);
    defer bank.deinit();

    // Tiny per-visit per-tile 3-token attn_sconv state snapshots (~163 MiB at 128K x 48 visits)
    // so backward can recompute tiles in reverse order with 100% bit-exact attn_conv_out!
    const attn_snaps_bytes: usize = if (skip_backward) 0 else @as(usize, n_visits) * n_tiles * attn_sconv_snap_bytes;
    const attn_snaps = try engine.allocator.alloc(u8, attn_snaps_bytes);
    defer engine.allocator.free(attn_snaps);

    const host_d_stage_bytes = @as(usize, T_chunk) * D * @sizeOf(f32);
    const host_d_stage_raw = try engine.hip_ctx.hostMalloc(@max(host_d_stage_bytes, 4096), 0);
    defer engine.hip_ctx.hostFree(host_d_stage_raw) catch {};
    const host_d_stage: []f32 = @as([*]f32, @ptrCast(@alignCast(host_d_stage_raw)))[0 .. @as(usize, T_chunk) * D];

    // 1. Gather embeddings in T_chunk tiles -> h_slot 0
    {
        const mark = engine.arena.mark();
        defer engine.arena.resetTo(mark);
        const emb_bf16_gpu = try engine.arena.alloc(@as(usize, T_chunk) * D * @sizeOf(u16));
        const emb_f32_gpu = try engine.arena.alloc(@as(usize, T_chunk) * D * @sizeOf(f32));
        const pinned_bf16 = try engine.ensurePinnedEmbedBuffer(@as(usize, T_chunk) * D * @sizeOf(u16));

        var c0: u32 = 0;
        while (c0 < T_total) : (c0 += T_chunk) {
            const c_len = @min(T_chunk, T_total - c0);
            const c_end = c0 + c_len;
            const elem_n = @as(usize, c_len) * D;
            const bytes_n = elem_n * @sizeOf(u16);

            if (c0 < K_sp) {
                const sp_here = @min(K_sp - c0, c_len);
                const tok_here = c_len - sp_here;
                const sp_f32 = soft_prompt.?.host_params_f32[@as(usize, c0) * D .. @as(usize, c0 + sp_here) * D];
                engine.embed.gatherWithSoftPromptToBf16(sp_f32, sp_here, tokens[0..tok_here], pinned_bf16[0..elem_n], true, 4);
                try engine.hip_ctx.memcpyAsync(emb_bf16_gpu, @ptrCast(pinned_bf16.ptr), bytes_n, .HostToDevice, engine.compute_stream);
                const sp_gpu_off = rocm.hip.constPtrAdd(soft_prompt.?.params_f32, @as(usize, c0) * D * @sizeOf(f32));
                try engine.helpers.spliceSoftPromptBf16(sp_gpu_off, emb_bf16_gpu, @as(u64, sp_here) * D, engine.compute_stream);
            } else {
                const t0: usize = c0 - K_sp;
                const t1: usize = c_end - K_sp;
                engine.embed.gatherToBf16(tokens[t0..t1], pinned_bf16[0..elem_n], true, 4);
                try engine.hip_ctx.memcpyAsync(emb_bf16_gpu, @ptrCast(pinned_bf16.ptr), bytes_n, .HostToDevice, engine.compute_stream);
            }
            try engine.moe.bf16ToFp32(emb_bf16_gpu, emb_f32_gpu, elem_n, engine.compute_stream);
            try bank.downloadHChunkF32(engine, 0, c0, c_len, emb_f32_gpu, emb_bf16_gpu);
        }
    }

    const visit_metas = try engine.allocator.alloc(LongVisitMeta, n_visits);
    defer engine.allocator.free(visit_metas);

    var cur_h_slot: usize = 0;
    var next_free_h_slot: usize = 1;
    var cur_block_slots: [MAX_BLOCKS]usize = @splat(0);
    var cur_n_blocks: u32 = 0;

    var pre_loop_h_slot: usize = 0;
    var pre_loop_block_slots: [MAX_BLOCKS]usize = @splat(0);
    var pre_loop_n_blocks: u32 = 0;

    var pass_end_h_slot: [8]usize = @splat(0);
    var pass_end_block_slots: [8][MAX_BLOCKS]usize = undefined;
    var pass_end_n_blocks: [8]u32 = @splat(0);

    var vi_fwd: usize = 0;

    // 2. FORWARD: Prelude [0 .. core_start)
    var l: u32 = 0;
    while (l < core_start) : (l += 1) {
        const out_slot = next_free_h_slot;
        next_free_h_slot += 1;
        visit_metas[vi_fwd] = .{
            .phys_layer = l,
            .pass_idx = 0,
            .in_h_slot = cur_h_slot,
            .n_blocks_in = cur_n_blocks,
            .block_h_slots = cur_block_slots,
            .has_messages = false,
            .prev_h_slot = 0,
            .prev_n_blocks = 0,
            .prev_blocks_start = 0,
            .prev_block_h_slots = @splat(0),
            .prev_total_blocks = 0,
        };
        const snap_slice: ?[]u8 = if (skip_backward) null else attn_snaps[vi_fwd * n_tiles * attn_sconv_snap_bytes .. (vi_fwd + 1) * n_tiles * attn_sconv_snap_bytes];
        try runLongLayerForward(engine, &bank, &visit_metas[vi_fwd], out_slot, T_total, T_chunk, pinned_prefix_len, snap_slice);
        if (engine.cfg.isBlockBoundary(l)) {
            cur_block_slots[cur_n_blocks] = cur_h_slot;
            cur_n_blocks += 1;
        }
        cur_h_slot = out_slot;
        vi_fwd += 1;
    }

    pre_loop_h_slot = cur_h_slot;
    pre_loop_block_slots = cur_block_slots;
    pre_loop_n_blocks = cur_n_blocks;
    if (pre_loop_n_blocks > pre_loop_blocks_cap) return error.InvalidInputLength;

    // 3. FORWARD: Loop Core [core_start .. core_end) x passes
    var pass_idx: u32 = 0;
    while (pass_idx < passes) : (pass_idx += 1) {
        var prev_blocks_start: u32 = 0;
        var prev_slice_n: u32 = 0;
        var prev_slice_slots: [MAX_BLOCKS]usize = @splat(0);
        var prev_total_b: u32 = 0;
        if (pass_idx > 0) {
            prev_total_b = pass_end_n_blocks[pass_idx - 1];
            prev_blocks_start = @min(pre_loop_n_blocks + 1, prev_total_b);
            prev_slice_n = prev_total_b - prev_blocks_start;
            for (0..prev_slice_n) |k| {
                prev_slice_slots[k] = pass_end_block_slots[pass_idx - 1][prev_blocks_start + k];
            }
            cur_h_slot = pre_loop_h_slot;
            cur_block_slots = pre_loop_block_slots;
            cur_n_blocks = pre_loop_n_blocks;
        }

        var cl: u32 = 0;
        while (cl < core_len) : (cl += 1) {
            const phys_l = core_start + cl;
            const out_slot = next_free_h_slot;
            next_free_h_slot += 1;
            visit_metas[vi_fwd] = .{
                .phys_layer = phys_l,
                .pass_idx = pass_idx,
                .in_h_slot = cur_h_slot,
                .n_blocks_in = cur_n_blocks,
                .block_h_slots = cur_block_slots,
                .has_messages = pass_idx > 0,
                .prev_h_slot = if (pass_idx > 0) pass_end_h_slot[pass_idx - 1] else 0,
                .prev_n_blocks = prev_slice_n,
                .prev_blocks_start = prev_blocks_start,
                .prev_block_h_slots = prev_slice_slots,
                .prev_total_blocks = prev_total_b,
            };
            const snap_slice: ?[]u8 = if (skip_backward) null else attn_snaps[vi_fwd * n_tiles * attn_sconv_snap_bytes .. (vi_fwd + 1) * n_tiles * attn_sconv_snap_bytes];
            try runLongLayerForward(engine, &bank, &visit_metas[vi_fwd], out_slot, T_total, T_chunk, pinned_prefix_len, snap_slice);
            if (engine.cfg.isBlockBoundary(phys_l)) {
                cur_block_slots[cur_n_blocks] = cur_h_slot;
                cur_n_blocks += 1;
            }
            cur_h_slot = out_slot;
            vi_fwd += 1;
        }

        pass_end_h_slot[pass_idx] = cur_h_slot;
        pass_end_block_slots[pass_idx] = cur_block_slots;
        pass_end_n_blocks[pass_idx] = cur_n_blocks;
    }

    // 4. FORWARD: Coda [core_end .. num_hidden_layers)
    l = core_end;
    while (l < engine.cfg.num_hidden_layers) : (l += 1) {
        const out_slot = next_free_h_slot;
        next_free_h_slot += 1;
        visit_metas[vi_fwd] = .{
            .phys_layer = l,
            .pass_idx = passes - 1,
            .in_h_slot = cur_h_slot,
            .n_blocks_in = cur_n_blocks,
            .block_h_slots = cur_block_slots,
            .has_messages = false,
            .prev_h_slot = 0,
            .prev_n_blocks = 0,
            .prev_blocks_start = 0,
            .prev_block_h_slots = @splat(0),
            .prev_total_blocks = 0,
        };
        const snap_slice: ?[]u8 = if (skip_backward) null else attn_snaps[vi_fwd * n_tiles * attn_sconv_snap_bytes .. (vi_fwd + 1) * n_tiles * attn_sconv_snap_bytes];
        try runLongLayerForward(engine, &bank, &visit_metas[vi_fwd], out_slot, T_total, T_chunk, pinned_prefix_len, snap_slice);
        if (engine.cfg.isBlockBoundary(l)) {
            cur_block_slots[cur_n_blocks] = cur_h_slot;
            cur_n_blocks += 1;
        }
        cur_h_slot = out_slot;
        vi_fwd += 1;
    }

    // 5. Final BlockAttnRes + Final RMSNorm + Chunked Softcap-30 LM Head + Loss (+ initial backward into d_cur_h / d_cur_blocks)
    const host_w = try engine.allocator.alloc(f32, T_tok);
    defer engine.allocator.free(host_w);
    var w_sum: f64 = 0.0;
    for (0..T_tok) |i| {
        const wi: f32 = if (weights_opt) |ws| ws[i] else if (targets[i] >= 0) 1.0 else 0.0;
        host_w[i] = wi;
        if (targets[i] >= 0) w_sum += wi;
    }
    const do_norm_ce: bool = if (rl_inputs) |rl| rl.normalize_ce_weights else true;
    const inv_w_sum: f32 = if (do_norm_ce and w_sum > 0.0) @floatCast(1.0 / w_sum) else 1.0;

    const host_logprobs = try engine.allocator.alloc(f32, T_tok);
    errdefer engine.allocator.free(host_logprobs);
    @memset(host_logprobs, 0.0);

    var total_loss: f32 = 0.0;

    if (!skip_backward) {
        bank.zeroDSlot(D_CUR_H);
        bank.zeroDSlot(D_PRE_LOOP_H);
        bank.zeroDSlot(D_PREV_PASS_H);
        for (0..cur_blocks_cap) |b| bank.zeroDSlot(D_CUR_BLOCKS_BASE + b);
        for (0..prev_blocks_cap) |b| bank.zeroDSlot(D_PREV_BLOCKS_BASE + b);
        for (0..pre_loop_blocks_cap) |b| bank.zeroDSlot(D_PRE_LOOP_BLOCKS_BASE + b);
    }

    {
        const head_mark = engine.arena.mark();
        defer engine.arena.resetTo(head_mark);

        const lm_chunk: u32 = @min(T_chunk, 1024);
        const logits_chunk = try engine.arena.alloc(@as(usize, lm_chunk) * V * @sizeOf(f32));
        const d_logits_bf16: ?*anyopaque = if (!skip_backward) try engine.arena.alloc(@as(usize, lm_chunk) * V * @sizeOf(u16)) else null;
        const tgt_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(i32));
        const w_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(f32));
        const lp_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(f32));
        const nll_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(f32));
        const host_nll_tile = try engine.allocator.alloc(f32, lm_chunk);
        defer engine.allocator.free(host_nll_tile);

        var d_cur_block_indices: [MAX_BLOCKS]usize = undefined;
        for (0..MAX_BLOCKS) |b| d_cur_block_indices[b] = D_CUR_BLOCKS_BASE + b;

        // For non-CE RL losses, precompute d_logp on full sequence after Pass 1 logprobs+lse
        const host_lse_all: ?[]f32 = if (loss_type != .cross_entropy) try engine.allocator.alloc(f32, T_tok) else null;
        defer if (host_lse_all) |s| engine.allocator.free(s);
        const host_dlogp_all: ?[]f32 = if (loss_type != .cross_entropy and !skip_backward) try engine.allocator.alloc(f32, T_tok) else null;
        defer if (host_dlogp_all) |s| engine.allocator.free(s);

        if (loss_type == .cross_entropy) {
            var nll_sum: f64 = 0.0;
            var c0: u32 = 0;
            while (c0 < T_total) : (c0 += lm_chunk) {
                const t_mark = engine.arena.mark();
                defer engine.arena.resetTo(t_mark);
                const c_len = @min(lm_chunk, T_total - c0);
                const td_f32_c = @as(usize, c_len) * D * @sizeOf(f32);
                const td_bf16_c = @as(usize, c_len) * D * @sizeOf(u16);

                const h_gpu = try engine.arena.alloc(td_f32_c);
                const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16_c) else null;
                const tmp_f32 = try engine.arena.alloc(td_f32_c);
                const blocks_gpu = if (cur_n_blocks > 0) try engine.arena.alloc(@as(usize, c_len) * cur_n_blocks * D * @sizeOf(f32)) else null;
                try bank.uploadHChunkF32(engine, cur_h_slot, c0, c_len, h_gpu, tmp_bf16);
                if (cur_n_blocks > 0) {
                    try bank.uploadBlocksChunkF32(engine, cur_block_slots[0..cur_n_blocks], c0, c_len, blocks_gpu.?, tmp_f32, tmp_bf16);
                }

                const final_res_f32 = try engine.arena.alloc(td_f32_c);
                try engine.moe.blockAttnResFwd(blocks_gpu, h_gpu, engine.weights.final_query_f32, final_res_f32, c_len, cur_n_blocks, 1, D, engine.cfg.rms_norm_eps, engine.compute_stream);
                const final_in_bf16 = try engine.arena.alloc(td_bf16_c);
                const final_norm_bf16 = try engine.arena.alloc(td_bf16_c);
                const final_inv_rms: ?*anyopaque = if (!skip_backward) try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32)) else null;
                try engine.moe.fp32ToBf16(final_res_f32, final_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
                try engine.attn.rmsNormFwd(final_in_bf16, engine.weights.final_norm_w, null, final_norm_bf16, final_inv_rms, c_len, D, engine.cfg.rms_norm_eps, engine.compute_stream);

                // Slice overlapping token targets [max(c0, K_sp) .. c0 + c_len)
                const c_end = c0 + c_len;
                const d_final_norm_bf16: ?*anyopaque = if (!skip_backward) try engine.arena.allocZeroed(td_bf16_c, engine.compute_stream) else null;
                if (c_end > K_sp) {
                    const local_start: u32 = if (c0 < K_sp) (K_sp - c0) else 0;
                    const ct: u32 = c_len - local_start;
                    const tok_off: usize = (c0 + local_start) - K_sp;

                    const h_c = rocm.hip.constPtrAdd(final_norm_bf16, @as(usize, local_start) * D * @sizeOf(u16));
                    try engine.hip_ctx.memcpyAsync(tgt_tile_gpu, @ptrCast(targets[tok_off..].ptr), @as(usize, ct) * @sizeOf(i32), .HostToDevice, engine.compute_stream);
                    try engine.hip_ctx.memcpyAsync(w_tile_gpu, @ptrCast(host_w[tok_off..].ptr), @as(usize, ct) * @sizeOf(f32), .HostToDevice, engine.compute_stream);

                    try engine.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, engine.weights.lm_head_w, true, 0.0, logits_chunk, engine.compute_stream);
                    try engine.moe.softcapCrossEntropyFused(logits_chunk, tgt_tile_gpu, w_tile_gpu, lp_tile_gpu, nll_tile_gpu, logits_chunk, ct, V, engine.cfg.final_logit_softcapping, inv_w_sum, engine.compute_stream);

                    if (!skip_backward) {
                        const dh_c = rocm.hip.ptrAdd(d_final_norm_bf16.?, @as(usize, local_start) * D * @sizeOf(u16));
                        try engine.moe.fp32ToBf16(logits_chunk, d_logits_bf16, @as(usize, ct) * V, engine.compute_stream);
                        try engine.blas.gemmBf16(ct, D, V, 1.0, d_logits_bf16, false, engine.weights.lm_head_w, false, 0.0, dh_c, engine.compute_stream);
                    }

                    try engine.hip_ctx.memcpyAsync(@ptrCast(host_logprobs[tok_off..].ptr), lp_tile_gpu, @as(usize, ct) * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                    try engine.hip_ctx.memcpyAsync(@ptrCast(host_nll_tile.ptr), nll_tile_gpu, @as(usize, ct) * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                    try engine.hip_ctx.streamSynchronize(engine.compute_stream);
                    for (0..ct) |i| {
                        if (targets[tok_off + i] >= 0) nll_sum += @as(f64, host_nll_tile[i]);
                    }
                }

                if (!skip_backward) {
                    const d_final_in_bf16 = try engine.arena.alloc(td_bf16_c);
                    try engine.attn.rmsNormBwd(d_final_norm_bf16.?, final_in_bf16, engine.weights.final_norm_w, null, final_inv_rms.?, d_final_in_bf16, null, c_len, D, engine.cfg.rms_norm_eps, engine.compute_stream);
                    const d_final_res_f32 = try engine.arena.alloc(td_f32_c);
                    try engine.moe.bf16ToFp32(d_final_in_bf16, d_final_res_f32, @as(usize, c_len) * D, engine.compute_stream);

                    const d_h_out = try engine.arena.alloc(td_f32_c);
                    const d_blocks_out = if (cur_n_blocks > 0) try engine.arena.allocZeroed(@as(usize, c_len) * cur_n_blocks * D * @sizeOf(f32), engine.compute_stream) else null;
                    try engine.moe.blockAttnResBwd(blocks_gpu, h_gpu, engine.weights.final_query_f32, d_final_res_f32, d_blocks_out, d_h_out, null, c_len, cur_n_blocks, 1, D, engine.cfg.rms_norm_eps, false, engine.compute_stream);

                    try bank.accumDChunkFromGpu(engine, D_CUR_H, c0, c_len, d_h_out, host_d_stage);
                    if (cur_n_blocks > 0) {
                        try bank.accumBlocksDChunkFromGpu(engine, d_cur_block_indices[0..cur_n_blocks], c0, c_len, d_blocks_out.?, tmp_f32, host_d_stage);
                    }
                }
            }
            total_loss = @floatCast(nll_sum * @as(f64, inv_w_sum));
        } else {
            // RL Loss path (Pass 1: logprobs + lse -> tinkerRlLossFwdBwd -> Pass 2: softcapLogprobsBwd)
            const lse_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(f32));
            var c0: u32 = 0;
            while (c0 < T_total) : (c0 += lm_chunk) {
                const t_mark = engine.arena.mark();
                defer engine.arena.resetTo(t_mark);
                const c_len = @min(lm_chunk, T_total - c0);
                const c_end = c0 + c_len;
                if (c_end <= K_sp) continue;
                const td_f32_c = @as(usize, c_len) * D * @sizeOf(f32);
                const td_bf16_c = @as(usize, c_len) * D * @sizeOf(u16);

                const h_gpu = try engine.arena.alloc(td_f32_c);
                const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16_c) else null;
                const tmp_f32 = try engine.arena.alloc(td_f32_c);
                const blocks_gpu = if (cur_n_blocks > 0) try engine.arena.alloc(@as(usize, c_len) * cur_n_blocks * D * @sizeOf(f32)) else null;
                try bank.uploadHChunkF32(engine, cur_h_slot, c0, c_len, h_gpu, tmp_bf16);
                if (cur_n_blocks > 0) {
                    try bank.uploadBlocksChunkF32(engine, cur_block_slots[0..cur_n_blocks], c0, c_len, blocks_gpu.?, tmp_f32, tmp_bf16);
                }
                const final_res_f32 = try engine.arena.alloc(td_f32_c);
                try engine.moe.blockAttnResFwd(blocks_gpu, h_gpu, engine.weights.final_query_f32, final_res_f32, c_len, cur_n_blocks, 1, D, engine.cfg.rms_norm_eps, engine.compute_stream);
                const final_in_bf16 = try engine.arena.alloc(td_bf16_c);
                const final_norm_bf16 = try engine.arena.alloc(td_bf16_c);
                try engine.moe.fp32ToBf16(final_res_f32, final_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
                try engine.attn.rmsNormFwd(final_in_bf16, engine.weights.final_norm_w, null, final_norm_bf16, null, c_len, D, engine.cfg.rms_norm_eps, engine.compute_stream);

                const local_start: u32 = if (c0 < K_sp) (K_sp - c0) else 0;
                const ct: u32 = c_len - local_start;
                const tok_off: usize = (c0 + local_start) - K_sp;
                const h_c = rocm.hip.constPtrAdd(final_norm_bf16, @as(usize, local_start) * D * @sizeOf(u16));
                try engine.hip_ctx.memcpyAsync(tgt_tile_gpu, @ptrCast(targets[tok_off..].ptr), @as(usize, ct) * @sizeOf(i32), .HostToDevice, engine.compute_stream);
                try engine.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, engine.weights.lm_head_w, true, 0.0, logits_chunk, engine.compute_stream);
                try engine.moe.softcapLogprobsFwd(logits_chunk, tgt_tile_gpu, lp_tile_gpu, lse_tile_gpu, ct, V, engine.cfg.final_logit_softcapping, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(@ptrCast(host_logprobs[tok_off..].ptr), lp_tile_gpu, @as(usize, ct) * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(@ptrCast(host_lse_all.?[tok_off..].ptr), lse_tile_gpu, @as(usize, ct) * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                try engine.hip_ctx.streamSynchronize(engine.compute_stream);
            }

            {
                const rl_mark = engine.arena.mark();
                defer engine.arena.resetTo(rl_mark);
                const rl = rl_inputs orelse RlLossInputs{};
                const lp_all_gpu = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                const w_all_gpu = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                const nll_all_gpu = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                const d_lp_all_gpu = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                const scalar_loss_gpu = try engine.arena.alloc(256);
                try engine.hip_ctx.memcpyAsync(lp_all_gpu, @ptrCast(host_logprobs.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(w_all_gpu, @ptrCast(host_w.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);

                const old_lp_gpu: ?*anyopaque = if (rl.old_logprobs) |olp| blk: {
                    const b = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                    try engine.hip_ctx.memcpyAsync(b, @ptrCast(olp.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                    break :blk b;
                } else lp_all_gpu;
                const ref_lp_gpu: ?*anyopaque = if (rl.ref_logprobs) |rlp| blk: {
                    const b = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                    try engine.hip_ctx.memcpyAsync(b, @ptrCast(rlp.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                    break :blk b;
                } else null;
                const adv_gpu = try engine.arena.alloc(@as(usize, T_tok) * @sizeOf(f32));
                if (rl.advantages) |adv| {
                    try engine.hip_ctx.memcpyAsync(adv_gpu, @ptrCast(adv.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                } else {
                    const ones = try engine.allocator.alloc(f32, T_tok);
                    defer engine.allocator.free(ones);
                    @memset(ones, 1.0);
                    try engine.hip_ctx.memcpyAsync(adv_gpu, @ptrCast(ones.ptr), @as(usize, T_tok) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                }
                try engine.moe.tinkerRlLossFwdBwd(lp_all_gpu, old_lp_gpu, ref_lp_gpu, adv_gpu, w_all_gpu, nll_all_gpu, d_lp_all_gpu, scalar_loss_gpu, T_tok, .{
                    .loss_type = loss_type,
                    .inv_norm = inv_w_sum,
                    .clip_low_bound = rl.clip_low,
                    .clip_high_bound = rl.clip_high,
                    .kl_beta = rl.kl_beta,
                }, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(@ptrCast(&total_loss), scalar_loss_gpu, @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                if (host_dlogp_all) |dlp| {
                    try engine.hip_ctx.memcpyAsync(@ptrCast(dlp.ptr), d_lp_all_gpu, @as(usize, T_tok) * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
                }
                try engine.hip_ctx.streamSynchronize(engine.compute_stream);
            }

            if (!skip_backward) {
                const dlp_tile_gpu = try engine.arena.alloc(@as(usize, lm_chunk) * @sizeOf(f32));
                c0 = 0;
                while (c0 < T_total) : (c0 += lm_chunk) {
                    const t_mark = engine.arena.mark();
                    defer engine.arena.resetTo(t_mark);
                    const c_len = @min(lm_chunk, T_total - c0);
                    const c_end = c0 + c_len;
                    const td_f32_c = @as(usize, c_len) * D * @sizeOf(f32);
                    const td_bf16_c = @as(usize, c_len) * D * @sizeOf(u16);

                    const h_gpu = try engine.arena.alloc(td_f32_c);
                    const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16_c) else null;
                    const tmp_f32 = try engine.arena.alloc(td_f32_c);
                    const blocks_gpu = if (cur_n_blocks > 0) try engine.arena.alloc(@as(usize, c_len) * cur_n_blocks * D * @sizeOf(f32)) else null;
                    try bank.uploadHChunkF32(engine, cur_h_slot, c0, c_len, h_gpu, tmp_bf16);
                    if (cur_n_blocks > 0) {
                        try bank.uploadBlocksChunkF32(engine, cur_block_slots[0..cur_n_blocks], c0, c_len, blocks_gpu.?, tmp_f32, tmp_bf16);
                    }
                    const final_res_f32 = try engine.arena.alloc(td_f32_c);
                    try engine.moe.blockAttnResFwd(blocks_gpu, h_gpu, engine.weights.final_query_f32, final_res_f32, c_len, cur_n_blocks, 1, D, engine.cfg.rms_norm_eps, engine.compute_stream);
                    const final_in_bf16 = try engine.arena.alloc(td_bf16_c);
                    const final_norm_bf16 = try engine.arena.alloc(td_bf16_c);
                    const final_inv_rms = try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32));
                    try engine.moe.fp32ToBf16(final_res_f32, final_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
                    try engine.attn.rmsNormFwd(final_in_bf16, engine.weights.final_norm_w, null, final_norm_bf16, final_inv_rms, c_len, D, engine.cfg.rms_norm_eps, engine.compute_stream);

                    const d_final_norm_bf16 = try engine.arena.allocZeroed(td_bf16_c, engine.compute_stream);
                    if (c_end > K_sp) {
                        const local_start: u32 = if (c0 < K_sp) (K_sp - c0) else 0;
                        const ct: u32 = c_len - local_start;
                        const tok_off: usize = (c0 + local_start) - K_sp;
                        const h_c = rocm.hip.constPtrAdd(final_norm_bf16, @as(usize, local_start) * D * @sizeOf(u16));
                        const dh_c = rocm.hip.ptrAdd(d_final_norm_bf16, @as(usize, local_start) * D * @sizeOf(u16));
                        try engine.hip_ctx.memcpyAsync(tgt_tile_gpu, @ptrCast(targets[tok_off..].ptr), @as(usize, ct) * @sizeOf(i32), .HostToDevice, engine.compute_stream);
                        try engine.hip_ctx.memcpyAsync(lse_tile_gpu, @ptrCast(host_lse_all.?[tok_off..].ptr), @as(usize, ct) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                        try engine.hip_ctx.memcpyAsync(dlp_tile_gpu, @ptrCast(host_dlogp_all.?[tok_off..].ptr), @as(usize, ct) * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                        try engine.blas.gemmBf16ToF32(ct, V, D, 1.0, h_c, false, engine.weights.lm_head_w, true, 0.0, logits_chunk, engine.compute_stream);
                        try engine.moe.softcapLogprobsBwd(logits_chunk, lse_tile_gpu, tgt_tile_gpu, dlp_tile_gpu, logits_chunk, ct, V, engine.cfg.final_logit_softcapping, engine.compute_stream);
                        try engine.moe.fp32ToBf16(logits_chunk, d_logits_bf16, @as(usize, ct) * V, engine.compute_stream);
                        try engine.blas.gemmBf16(ct, D, V, 1.0, d_logits_bf16, false, engine.weights.lm_head_w, false, 0.0, dh_c, engine.compute_stream);
                    }
                    const d_final_in_bf16 = try engine.arena.alloc(td_bf16_c);
                    try engine.attn.rmsNormBwd(d_final_norm_bf16, final_in_bf16, engine.weights.final_norm_w, null, final_inv_rms, d_final_in_bf16, null, c_len, D, engine.cfg.rms_norm_eps, engine.compute_stream);
                    const d_final_res_f32 = try engine.arena.alloc(td_f32_c);
                    try engine.moe.bf16ToFp32(d_final_in_bf16, d_final_res_f32, @as(usize, c_len) * D, engine.compute_stream);

                    const d_h_out = try engine.arena.alloc(td_f32_c);
                    const d_blocks_out = if (cur_n_blocks > 0) try engine.arena.allocZeroed(@as(usize, c_len) * cur_n_blocks * D * @sizeOf(f32), engine.compute_stream) else null;
                    try engine.moe.blockAttnResBwd(blocks_gpu, h_gpu, engine.weights.final_query_f32, d_final_res_f32, d_blocks_out, d_h_out, null, c_len, cur_n_blocks, 1, D, engine.cfg.rms_norm_eps, false, engine.compute_stream);

                    try bank.accumDChunkFromGpu(engine, D_CUR_H, c0, c_len, d_h_out, host_d_stage);
                    if (cur_n_blocks > 0) {
                        try bank.accumBlocksDChunkFromGpu(engine, d_cur_block_indices[0..cur_n_blocks], c0, c_len, d_blocks_out.?, tmp_f32, host_d_stage);
                    }
                }
            }
        }
    }

    if (skip_backward) {
        return .{
            .allocator = engine.allocator,
            .loss = total_loss,
            .logprobs = host_logprobs,
            .grad_norm = 0.0,
            .num_tokens = T_tok,
            .active_passes = passes,
            .tier_cache_bytes_offloaded = 0,
            .tier_cache_bytes_prefetched = 0,
        };
    }

    // 6. REVERSE-MODE BACKWARD THROUGH ALL VISITS (`n_visits - 1` down to `0`)
    const H_q_max = @max(engine.cfg.numHeads(0), engine.cfg.numHeads(engine.cfg.num_hidden_layers - 1));
    const H_kv_max = @max(engine.cfg.numKvHeads(0), engine.cfg.numKvHeads(engine.cfg.num_hidden_layers - 1));
    const D_h_max = @max(engine.cfg.headDim(0), engine.cfg.headDim(engine.cfg.num_hidden_layers - 1));
    var bwd_slab = try LayerBwdHostSlab.init(engine.allocator, T_total, T_chunk, H_q_max, H_kv_max, D_h_max, engine.cfg.d_rel, K_conv);
    defer bwd_slab.deinit();

    var vi: usize = n_visits;
    while (vi > 0) {
        vi -= 1;
        const vm = &visit_metas[vi];
        const phys_l = vm.phys_layer;
        const is_boundary = engine.cfg.isBlockBoundary(phys_l);

        // Zero d_next_h before accumulating this layer's backward contributions
        bank.zeroDSlot(D_NEXT_H);

        // If this layer appended `hidden_in` into `block_states[vm.n_blocks_in]` after forward,
        // move that accumulated boundary gradient directly into `d_next_h` and clear the slot!
        if (is_boundary) {
            bank.addDSlotInplace(D_NEXT_H, D_CUR_BLOCKS_BASE + vm.n_blocks_in);
            bank.zeroDSlot(D_CUR_BLOCKS_BASE + vm.n_blocks_in);
        }

        const snap_slice = attn_snaps[vi * n_tiles * attn_sconv_snap_bytes .. (vi + 1) * n_tiles * attn_sconv_snap_bytes];
        try runLongLayerBackward(
            engine,
            &bank,
            &bwd_slab,
            vm,
            T_total,
            T_chunk,
            pinned_prefix_len,
            snap_slice,
            D_CUR_H,
            D_NEXT_H,
            D_CUR_BLOCKS_BASE,
            D_PREV_PASS_H,
            D_PREV_BLOCKS_BASE,
            host_d_stage,
        );

        // Handle loop pass boundary transitions in reverse (100% mirror of forwardBackwardEx)
        if (engine.cfg.isLoopLayer(phys_l) and phys_l == core_start) {
            bank.addDSlotInplace(D_PRE_LOOP_H, D_NEXT_H);
            for (0..pre_loop_n_blocks) |b| {
                bank.addDSlotInplace(D_PRE_LOOP_BLOCKS_BASE + b, D_CUR_BLOCKS_BASE + b);
            }
            if (vm.pass_idx > 0) {
                const prev_total_b = pass_end_n_blocks[vm.pass_idx - 1];
                bank.copyDSlot(D_CUR_H, D_PREV_PASS_H);
                bank.zeroDSlot(D_PREV_PASS_H);
                for (0..cur_blocks_cap) |b| {
                    if (b < prev_total_b) {
                        bank.copyDSlot(D_CUR_BLOCKS_BASE + b, D_PREV_BLOCKS_BASE + b);
                    } else {
                        bank.zeroDSlot(D_CUR_BLOCKS_BASE + b);
                    }
                }
                for (0..prev_blocks_cap) |b| {
                    bank.zeroDSlot(D_PREV_BLOCKS_BASE + b);
                }
            } else {
                bank.copyDSlot(D_CUR_H, D_PRE_LOOP_H);
                for (0..cur_blocks_cap) |b| {
                    if (b < pre_loop_n_blocks) {
                        bank.copyDSlot(D_CUR_BLOCKS_BASE + b, D_PRE_LOOP_BLOCKS_BASE + b);
                    } else {
                        bank.zeroDSlot(D_CUR_BLOCKS_BASE + b);
                    }
                }
            }
        } else {
            bank.copyDSlot(D_CUR_H, D_NEXT_H);
        }
    }

    // 7. Accumulate exact FP32 soft-prompt gradient `d_cur_h[0..K_sp]` into `soft_prompt.grad_f32`
    var grad_norm: f32 = 0.0;
    if (soft_prompt) |sp| {
        if (K_sp > 0) {
            const g_mark = engine.arena.mark();
            defer engine.arena.resetTo(g_mark);
            const sp_grad_tmp = try engine.arena.alloc(@as(usize, K_sp) * D * @sizeOf(f32));
            try bank.uploadDChunkF32(engine, D_CUR_H, 0, K_sp, sp_grad_tmp);
            try engine.helpers.addF32Inplace(sp.grad_f32, sp_grad_tmp, @as(u64, K_sp) * D, engine.compute_stream);
            grad_norm = try sp.computeGradNormL2(engine.compute_stream);
        }
    }
    try engine.hip_ctx.streamSynchronize(engine.compute_stream);

    return .{
        .allocator = engine.allocator,
        .loss = total_loss,
        .logprobs = host_logprobs,
        .grad_norm = grad_norm,
        .num_tokens = T_tok,
        .active_passes = passes,
        .tier_cache_bytes_offloaded = 0,
        .tier_cache_bytes_prefetched = 0,
    };
}

/// Single-pass causal tiled forward for one layer visit (`~792 MiB` peak inside existing 1.5 GiB arena at 128K!).
fn runLongLayerForward(
    engine: *Inkling2Engine,
    bank: *HostSeqBank,
    vm: *const LongVisitMeta,
    out_h_slot: usize,
    T_total: u32,
    T_chunk: u32,
    pinned_prefix_len: u32,
    attn_snaps_out: ?[]u8,
) !void {
    const mark = engine.arena.mark();
    defer engine.arena.resetTo(mark);

    const layer_idx = vm.phys_layer;
    const lw = &engine.weights.layers[layer_idx];
    const D: u32 = engine.cfg.hidden_size;
    const H_q: u32 = engine.cfg.numHeads(layer_idx);
    const H_kv: u32 = engine.cfg.numKvHeads(layer_idx);
    const D_h: u32 = engine.cfg.headDim(layer_idx);
    const d_rel: u32 = engine.cfg.d_rel;
    const rel_ext: u32 = engine.cfg.relExtentForLayer(layer_idx);
    const K_conv: u32 = engine.cfg.sconv_kernel_size;
    const R: u32 = engine.cfg.loop_config.gate_rank;
    const eps: f32 = engine.cfg.rms_norm_eps;
    const is_boundary = engine.cfg.isBlockBoundary(layer_idx);
    const swa_win: u32 = if (lw.is_local) engine.cfg.sliding_window_size else 0;
    const pin_len: u32 = if (lw.is_local) pinned_prefix_len else 0;
    const separate_kv = (!lw.is_local) or vm.has_messages;
    const hist_taps: usize = if (K_conv > 1) K_conv - 1 else 1;
    const kv_st_bytes: usize = @as(usize, H_kv) * D_h * hist_taps * @sizeOf(f32);
    const h_st_bytes: usize = @as(usize, D) * hist_taps * @sizeOf(f32);

    // Resident layer-level KV (512 MiB total at 128K!) + 4 tiny FP32 ShortConv carry states (~60 KiB)
    const k_all = try engine.arena.alloc(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
    const v_all = try engine.arena.alloc(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
    const k_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
    const v_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
    const attn_state = try engine.arena.allocZeroed(h_st_bytes, engine.compute_stream);
    const mlp_state = try engine.arena.allocZeroed(h_st_bytes, engine.compute_stream);
    const k_state_next = try engine.arena.alloc(kv_st_bytes);
    const v_state_next = try engine.arena.alloc(kv_st_bytes);
    const attn_state_next = try engine.arena.alloc(h_st_bytes);
    const mlp_state_next = try engine.arena.alloc(h_st_bytes);

    var tile_idx: usize = 0;
    var c0: u32 = 0;
    while (c0 < T_total) : ({
        c0 += T_chunk;
        tile_idx += 1;
    }) {
        const t_mark = engine.arena.mark();
        defer engine.arena.resetTo(t_mark);

        const c_len = @min(T_chunk, T_total - c0);
        const td_f32: usize = @as(usize, c_len) * D * @sizeOf(f32);
        const td_bf16: usize = @as(usize, c_len) * D * @sizeOf(u16);

        const hidden_in_f32 = try engine.arena.alloc(td_f32);
        const tmp_f32 = try engine.arena.alloc(td_f32);
        const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16) else null;
        try bank.uploadHChunkF32(engine, vm.in_h_slot, c0, c_len, hidden_in_f32, tmp_bf16);

        const blocks_f32: ?*anyopaque = if (vm.n_blocks_in > 0) blk: {
            const b = try engine.arena.alloc(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32));
            try bank.uploadBlocksChunkF32(engine, vm.block_h_slots[0..vm.n_blocks_in], c0, c_len, b, tmp_f32, tmp_bf16);
            break :blk b;
        } else null;

        var msgs_f32: ?*anyopaque = null;
        if (vm.has_messages) {
            const prev_h_gpu = try engine.arena.alloc(td_f32);
            try bank.uploadHChunkF32(engine, vm.prev_h_slot, c0, c_len, prev_h_gpu, tmp_bf16);
            const prev_blocks_gpu: ?*anyopaque = if (vm.prev_n_blocks > 0) blk: {
                const pb = try engine.arena.alloc(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32));
                try bank.uploadBlocksChunkF32(engine, vm.prev_block_h_slots[0..vm.prev_n_blocks], c0, c_len, pb, tmp_f32, tmp_bf16);
                break :blk pb;
            } else null;
            const mb = try engine.arena.alloc(@as(usize, c_len) * 4 * D * @sizeOf(f32));
            const cl = layer_idx - engine.cfg.loop_config.core_start;
            const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
            try engine.moe.blockAttnResFwd(prev_blocks_gpu, prev_h_gpu, q_ptr, mb, c_len, vm.prev_n_blocks, 4, D, eps, engine.compute_stream);
            msgs_f32 = mb;
        }

        // 1. Attention BlockAttnRes
        var q_in_f32: *const anyopaque = hidden_in_f32;
        var k_in_f32: *const anyopaque = hidden_in_f32;
        var v_in_f32: *const anyopaque = hidden_in_f32;
        if (lw.attn_query_f32) |aq| {
            const attn_nq: u32 = if (lw.is_local) 1 else 3;
            const res_out = try engine.arena.alloc(@as(usize, c_len) * attn_nq * D * @sizeOf(f32));
            try engine.moe.blockAttnResFwd(blocks_f32, hidden_in_f32, aq, res_out, c_len, vm.n_blocks_in, attn_nq, D, eps, engine.compute_stream);
            if (lw.is_local) {
                q_in_f32 = res_out;
                k_in_f32 = res_out;
                v_in_f32 = res_out;
            } else {
                const qb = try engine.arena.alloc(td_f32);
                const kb = try engine.arena.alloc(td_f32);
                const vb = try engine.arena.alloc(td_f32);
                try engine.helpers.extractQSlice(res_out, qb, c_len, 3, 0, D, engine.compute_stream);
                try engine.helpers.extractQSlice(res_out, kb, c_len, 3, 1, D, engine.compute_stream);
                try engine.helpers.extractQSlice(res_out, vb, c_len, 3, 2, D, engine.compute_stream);
                q_in_f32 = qb;
                k_in_f32 = kb;
                v_in_f32 = vb;
            }
        }

        // 2. Optional Cross-Pass MessageGate (Q, K, V)
        var mlp_msg_f32: ?*anyopaque = null;
        if (msgs_f32) |msgs| {
            const mq = try engine.arena.alloc(td_f32);
            const mk = try engine.arena.alloc(td_f32);
            const mv = try engine.arena.alloc(td_f32);
            const mm = try engine.arena.alloc(td_f32);
            try engine.helpers.extractQSlice(msgs, mq, c_len, 4, 0, D, engine.compute_stream);
            try engine.helpers.extractQSlice(msgs, mk, c_len, 4, 1, D, engine.compute_stream);
            try engine.helpers.extractQSlice(msgs, mv, c_len, 4, 2, D, engine.compute_stream);
            try engine.helpers.extractQSlice(msgs, mm, c_len, 4, 3, D, engine.compute_stream);
            mlp_msg_f32 = mm;

            const g_lat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
            const q_mg = try engine.arena.alloc(td_f32);
            const k_mg = try engine.arena.alloc(td_f32);
            const v_mg = try engine.arena.alloc(td_f32);
            try engine.moe.messageGateFwd(q_in_f32, mq, lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, g_lat, q_mg, c_len, D, R, eps, engine.compute_stream);
            try engine.moe.messageGateFwd(k_in_f32, mk, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, g_lat, k_mg, c_len, D, R, eps, engine.compute_stream);
            try engine.moe.messageGateFwd(v_in_f32, mv, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, g_lat, v_mg, c_len, D, R, eps, engine.compute_stream);
            q_in_f32 = q_mg;
            k_in_f32 = k_mg;
            v_in_f32 = v_mg;
        }

        // 3. Cast & RMSNorm Q/K/V -> BF16
        const q_in_bf16 = try engine.arena.alloc(td_bf16);
        const q_norm_bf16 = try engine.arena.alloc(td_bf16);
        const q_nw = if (lw.is_local) lw.attn_norm_w else lw.q_input_norm_w;
        try engine.moe.fp32ToBf16(q_in_f32, q_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
        try engine.attn.rmsNormFwd(q_in_bf16, q_nw, null, q_norm_bf16, null, c_len, D, eps, engine.compute_stream);
        var k_norm_bf16: *anyopaque = q_norm_bf16;
        var v_norm_bf16: *anyopaque = q_norm_bf16;
        if (separate_kv) {
            const kb = try engine.arena.alloc(td_bf16);
            const vb = try engine.arena.alloc(td_bf16);
            k_norm_bf16 = try engine.arena.alloc(td_bf16);
            v_norm_bf16 = try engine.arena.alloc(td_bf16);
            try engine.moe.fp32ToBf16(k_in_f32, kb, @as(usize, c_len) * D, engine.compute_stream);
            try engine.moe.fp32ToBf16(v_in_f32, vb, @as(usize, c_len) * D, engine.compute_stream);
            const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
            const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
            try engine.attn.rmsNormFwd(kb, k_nw, null, k_norm_bf16, null, c_len, D, eps, engine.compute_stream);
            try engine.attn.rmsNormFwd(vb, v_nw, null, v_norm_bf16, null, c_len, D, eps, engine.compute_stream);
        }

        // 4. Q/K/V/Rel/Sink projections + L2Clip(pos_offset=c0) + K/V ShortConv (with carry!) -> K_all[c0..], V_all[c0..]
        const q_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
        const q_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
        const k_raw = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
        const k_conv = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
        const v_raw = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
        const v_conv = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
        const rel_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));
        const rel_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));
        const sink_th = try engine.arena.alloc(@as(usize, c_len) * H_q * @sizeOf(f32));
        const sink_ht = try engine.arena.alloc(@as(usize, H_q) * c_len * @sizeOf(f32));

        try engine.blas.gemmBf16(c_len, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.wq, true, 0.0, q_raw, engine.compute_stream);
        try engine.blas.gemmBf16(c_len, H_kv * D_h, D, 1.0, k_norm_bf16, false, lw.wk, true, 0.0, k_raw, engine.compute_stream);
        try engine.blas.gemmBf16(c_len, H_kv * D_h, D, 1.0, v_norm_bf16, false, lw.wv, true, 0.0, v_raw, engine.compute_stream);
        try engine.blas.gemmBf16(c_len, H_q * d_rel, D, 1.0, q_norm_bf16, false, lw.wr, true, 0.0, rel_raw, engine.compute_stream);
        try engine.blas.gemmBf16ToF32(c_len, H_q, D, 1.0, q_norm_bf16, false, lw.sink_proj, true, 0.0, sink_th, engine.compute_stream);
        try engine.helpers.transposeTHtoHT(sink_th, sink_ht, c_len, H_q, engine.compute_stream);

        try engine.attn.l2ClipFwd(q_raw, lw.q_l2_scale, null, null, q_clipped, .{
            .T = c_len,
            .H = H_q,
            .D = D_h,
            .threshold = engine.cfg.qk_l2_clip_threshold,
            .use_log_scale = !lw.is_local,
            .log_alpha = engine.cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(engine.cfg.log_scaling_n_floor),
            .pos_offset = c0,
        }, engine.compute_stream);
        try engine.attn.l2ClipFwd(rel_raw, lw.rel_l2_scale, null, null, rel_clipped, .{
            .T = c_len,
            .H = H_q,
            .D = d_rel,
            .threshold = engine.cfg.rel_l2_clip_threshold,
            .use_log_scale = !lw.is_local,
            .log_alpha = engine.cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(engine.cfg.log_scaling_n_floor),
            .pos_offset = c0,
        }, engine.compute_stream);

        if (lw.is_local) {
            try engine.attn.sconvStaticFwd(k_raw, lw.k_sconv_w, null, k_state, k_conv, k_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
            try engine.attn.sconvStaticFwd(v_raw, lw.v_sconv_w, null, v_state, v_conv, v_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
        } else {
            const k_dyn = try engine.arena.alloc(@as(usize, c_len) * H_kv * K_conv * @sizeOf(u16));
            const v_dyn = try engine.arena.alloc(@as(usize, c_len) * H_kv * K_conv * @sizeOf(u16));
            try engine.blas.gemmBf16(c_len, H_kv * K_conv, D, 1.0, k_norm_bf16, false, lw.k_sconv_dyn_proj, true, 0.0, k_dyn, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, H_kv * K_conv, D, 1.0, v_norm_bf16, false, lw.v_sconv_dyn_proj, true, 0.0, v_dyn, engine.compute_stream);
            try engine.attn.sconvDynamicFwd(k_raw, lw.k_sconv_w, null, k_dyn, null, k_state, k_conv, k_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
            try engine.attn.sconvDynamicFwd(v_raw, lw.v_sconv_w, null, v_dyn, null, v_state, v_conv, v_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
        }
        try engine.hip_ctx.memcpyAsync(k_state, k_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(v_state, v_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);

        const k_dst = rocm.hip.ptrAdd(k_all, @as(usize, c0) * H_kv * D_h * @sizeOf(u16)).?;
        const v_dst = rocm.hip.ptrAdd(v_all, @as(usize, c0) * H_kv * D_h * @sizeOf(u16)).?;
        try engine.attn.l2ClipFwd(k_conv, null, null, null, k_dst, .{
            .T = c_len,
            .H = H_kv,
            .D = D_h,
            .threshold = engine.cfg.qk_l2_clip_threshold,
            .use_log_scale = false,
        }, engine.compute_stream);
        try engine.attn.vRmsNormFwd(v_conv, v_dst, null, c_len * H_kv, D_h, eps, engine.compute_stream);

        // 5. Causal Attention against resident `k_all[0..c0+c_len]`, `v_all[0..c0+c_len]`
        const attn_out = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D_h)));
        if (D_h == 128 and d_rel <= 16) {
            if (lw.is_local) {
                try engine.attn.flashAttnFwdSwaKvChunk(q_clipped, k_all, v_all, rel_clipped, lw.rel_proj, sink_ht, attn_out, null, c_len, c0 + c_len, c0, H_q, H_kv, rel_ext, swa_win, pin_len, scale, false, engine.compute_stream);
            } else {
                try engine.attn.flashAttnFwdGlobalKvChunk(q_clipped, k_all, v_all, rel_clipped, lw.rel_proj, sink_ht, attn_out, null, c_len, c0 + c_len, c0, H_q, H_kv, rel_ext, scale, false, engine.compute_stream);
            }
        } else {
            try engine.helpers.flashAttnPrefillKvCache(q_clipped, k_all, v_all, rel_clipped, lw.rel_proj, sink_ht, attn_out, c_len, c0, c0 + c_len, H_q, H_kv, D_h, rel_ext, d_rel, swa_win, pin_len, scale, null, false, engine.compute_stream);
        }

        // 6. GatedOutput + Wo + Post-Attn ShortConv (save pre-tile `attn_state` for exact reverse backward!)
        if (attn_snaps_out) |snaps| {
            const dst_snap = snaps[tile_idx * h_st_bytes .. (tile_idx + 1) * h_st_bytes];
            try engine.hip_ctx.memcpyAsync(@ptrCast(dst_snap.ptr), attn_state, h_st_bytes, .DeviceToHost, engine.compute_stream);
        }
        const gate_pre = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
        const gated_out = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
        const proj_out = try engine.arena.alloc(td_bf16);
        const attn_conv_out = try engine.arena.alloc(td_bf16);
        try engine.blas.gemmBf16(c_len, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.gate_attn, true, 0.0, gate_pre, engine.compute_stream);
        try engine.attn.gatedOutputFwd(attn_out, gate_pre, gated_out, c_len * H_q * D_h, engine.compute_stream);
        try engine.blas.gemmBf16(c_len, D, H_q * D_h, 1.0, gated_out, false, lw.wo, true, 0.0, proj_out, engine.compute_stream);
        try engine.attn.sconvStaticFwd(proj_out, lw.attn_sconv_w, null, attn_state, attn_conv_out, attn_state_next, c_len, D, K_conv, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(attn_state, attn_state_next, h_st_bytes, .DeviceToDevice, engine.compute_stream);

        const residual_f32 = try engine.arena.alloc(td_f32);
        var mlp_blocks_f32: ?*const anyopaque = blocks_f32;
        var mlp_n_blocks: u32 = vm.n_blocks_in;
        if (is_boundary) {
            try engine.moe.bf16ToFp32(attn_conv_out, residual_f32, @as(usize, c_len) * D, engine.compute_stream);
            const packed_blocks = try engine.arena.alloc(@as(usize, c_len) * (vm.n_blocks_in + 1) * D * @sizeOf(f32));
            try engine.helpers.packBlockStates(blocks_f32, hidden_in_f32, packed_blocks, c_len, vm.n_blocks_in, D, engine.compute_stream);
            mlp_blocks_f32 = packed_blocks;
            mlp_n_blocks = vm.n_blocks_in + 1;
        } else {
            try engine.helpers.addF32AndBf16ToF32(residual_f32, hidden_in_f32, attn_conv_out, @as(u64, c_len) * D, engine.compute_stream);
        }

        // 7. MLP BlockAttnRes + optional MessageGate + RMSNorm + MoE-128 + Post-MLP ShortConv + residual
        var mlp_in_f32 = try engine.arena.alloc(td_f32);
        try engine.moe.blockAttnResFwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_in_f32, c_len, mlp_n_blocks, 1, D, eps, engine.compute_stream);
        if (mlp_msg_f32) |mm| {
            const g_lat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
            const mlp_mg = try engine.arena.alloc(td_f32);
            try engine.moe.messageGateFwd(mlp_in_f32, mm, lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, g_lat, mlp_mg, c_len, D, R, eps, engine.compute_stream);
            mlp_in_f32 = mlp_mg;
        }
        const mlp_in_bf16 = try engine.arena.alloc(td_bf16);
        const mlp_norm_bf16 = try engine.arena.alloc(td_bf16);
        try engine.moe.fp32ToBf16(mlp_in_f32, mlp_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
        try engine.attn.rmsNormFwd(mlp_in_bf16, lw.mlp_norm_w, null, mlp_norm_bf16, null, c_len, D, eps, engine.compute_stream);

        const moe_out_bf16 = try engine.arena.alloc(td_bf16);
        try engine.runSparseMoeForward(lw, mlp_norm_bf16, moe_out_bf16, c_len, null);
        const mlp_conv_out = try engine.arena.alloc(td_bf16);
        try engine.attn.sconvStaticFwd(moe_out_bf16, lw.mlp_sconv_w, null, mlp_state, mlp_conv_out, mlp_state_next, c_len, D, K_conv, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(mlp_state, mlp_state_next, h_st_bytes, .DeviceToDevice, engine.compute_stream);

        const hidden_out_f32 = try engine.arena.alloc(td_f32);
        try engine.helpers.addF32AndBf16ToF32(hidden_out_f32, residual_f32, mlp_conv_out, @as(u64, c_len) * D, engine.compute_stream);
        try bank.downloadHChunkF32(engine, out_h_slot, c0, c_len, hidden_out_f32, tmp_bf16);
    }
}

/// Exact 3-phase reverse-mode tiled backward for one layer visit (`~930 MiB` peak inside existing 1.5 GiB arena at 128K!).
fn runLongLayerBackward(
    engine: *Inkling2Engine,
    bank: *HostSeqBank,
    slab: *LayerBwdHostSlab,
    vm: *const LongVisitMeta,
    T_total: u32,
    T_chunk: u32,
    pinned_prefix_len: u32,
    attn_snaps: []const u8,
    d_in_slot: usize,
    d_out_slot: usize,
    d_cur_blocks_base: usize,
    d_prev_pass_h_slot: usize,
    d_prev_blocks_base: usize,
    host_d_stage: []f32,
) !void {
    const mark = engine.arena.mark();
    defer engine.arena.resetTo(mark);

    const layer_idx = vm.phys_layer;
    const lw = &engine.weights.layers[layer_idx];
    const D: u32 = engine.cfg.hidden_size;
    const H_q: u32 = engine.cfg.numHeads(layer_idx);
    const H_kv: u32 = engine.cfg.numKvHeads(layer_idx);
    const D_h: u32 = engine.cfg.headDim(layer_idx);
    const d_rel: u32 = engine.cfg.d_rel;
    const rel_ext: u32 = engine.cfg.relExtentForLayer(layer_idx);
    const K_conv: u32 = engine.cfg.sconv_kernel_size;
    const R: u32 = engine.cfg.loop_config.gate_rank;
    const eps: f32 = engine.cfg.rms_norm_eps;
    const is_boundary = engine.cfg.isBlockBoundary(layer_idx);
    const swa_win: u32 = if (lw.is_local) engine.cfg.sliding_window_size else 0;
    const pin_len: u32 = if (lw.is_local) pinned_prefix_len else 0;
    const separate_kv = (!lw.is_local) or vm.has_messages;
    const hist_taps: usize = if (K_conv > 1) K_conv - 1 else 1;
    const halo_k: u32 = if (K_conv > 1) K_conv - 1 else 0;
    const kv_st_bytes: usize = @as(usize, H_kv) * D_h * hist_taps * @sizeOf(f32);
    const h_st_bytes: usize = @as(usize, D) * hist_taps * @sizeOf(f32);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D_h)));
    const n_tiles: u32 = (T_total + T_chunk - 1) / T_chunk;

    var d_cur_block_indices: [MAX_BLOCKS]usize = undefined;
    var d_prev_slice_indices: [MAX_BLOCKS]usize = undefined;
    for (0..MAX_BLOCKS) |b| d_cur_block_indices[b] = d_cur_blocks_base + b;
    for (0..vm.prev_n_blocks) |k| d_prev_slice_indices[k] = d_prev_blocks_base + vm.prev_blocks_start + k;

    // Resident K_all, V_all (512 MiB at 128K!)
    const k_all = try engine.arena.alloc(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
    const v_all = try engine.arena.alloc(@as(usize, T_total) * H_kv * D_h * @sizeOf(u16));
    const kv_mark = engine.arena.mark();

    // ------------------------------------------------------------------------
    // PHASE 1: Stream forward K, V (0 .. T_total) -> GPU K_all, V_all + host k_raw, v_raw, k_dyn, v_dyn
    // ------------------------------------------------------------------------
    {
        defer engine.arena.resetTo(kv_mark);
        const k_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
        const v_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
        const k_state_next = try engine.arena.alloc(kv_st_bytes);
        const v_state_next = try engine.arena.alloc(kv_st_bytes);

        var c0: u32 = 0;
        while (c0 < T_total) : (c0 += T_chunk) {
            const t_mark = engine.arena.mark();
            defer engine.arena.resetTo(t_mark);
            const c_len = @min(T_chunk, T_total - c0);
            const td_f32: usize = @as(usize, c_len) * D * @sizeOf(f32);
            const td_bf16: usize = @as(usize, c_len) * D * @sizeOf(u16);

            const hidden_in_f32 = try engine.arena.alloc(td_f32);
            const tmp_f32 = try engine.arena.alloc(td_f32);
            const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16) else null;
            try bank.uploadHChunkF32(engine, vm.in_h_slot, c0, c_len, hidden_in_f32, tmp_bf16);
            const blocks_f32: ?*anyopaque = if (vm.n_blocks_in > 0) blk: {
                const b = try engine.arena.alloc(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32));
                try bank.uploadBlocksChunkF32(engine, vm.block_h_slots[0..vm.n_blocks_in], c0, c_len, b, tmp_f32, tmp_bf16);
                break :blk b;
            } else null;

            var k_in_f32: *const anyopaque = hidden_in_f32;
            var v_in_f32: *const anyopaque = hidden_in_f32;
            if (lw.attn_query_f32) |aq| {
                const attn_nq: u32 = if (lw.is_local) 1 else 3;
                const res_out = try engine.arena.alloc(@as(usize, c_len) * attn_nq * D * @sizeOf(f32));
                try engine.moe.blockAttnResFwd(blocks_f32, hidden_in_f32, aq, res_out, c_len, vm.n_blocks_in, attn_nq, D, eps, engine.compute_stream);
                if (lw.is_local) {
                    k_in_f32 = res_out;
                    v_in_f32 = res_out;
                } else {
                    const kb = try engine.arena.alloc(td_f32);
                    const vb = try engine.arena.alloc(td_f32);
                    try engine.helpers.extractQSlice(res_out, kb, c_len, 3, 1, D, engine.compute_stream);
                    try engine.helpers.extractQSlice(res_out, vb, c_len, 3, 2, D, engine.compute_stream);
                    k_in_f32 = kb;
                    v_in_f32 = vb;
                }
            }
            if (vm.has_messages) {
                const prev_h_gpu = try engine.arena.alloc(td_f32);
                try bank.uploadHChunkF32(engine, vm.prev_h_slot, c0, c_len, prev_h_gpu, tmp_bf16);
                const prev_blocks_gpu: ?*anyopaque = if (vm.prev_n_blocks > 0) blk: {
                    const pb = try engine.arena.alloc(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32));
                    try bank.uploadBlocksChunkF32(engine, vm.prev_block_h_slots[0..vm.prev_n_blocks], c0, c_len, pb, tmp_f32, tmp_bf16);
                    break :blk pb;
                } else null;
                const msgs = try engine.arena.alloc(@as(usize, c_len) * 4 * D * @sizeOf(f32));
                const cl = layer_idx - engine.cfg.loop_config.core_start;
                const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                try engine.moe.blockAttnResFwd(prev_blocks_gpu, prev_h_gpu, q_ptr, msgs, c_len, vm.prev_n_blocks, 4, D, eps, engine.compute_stream);
                const mk = try engine.arena.alloc(td_f32);
                const mv = try engine.arena.alloc(td_f32);
                try engine.helpers.extractQSlice(msgs, mk, c_len, 4, 1, D, engine.compute_stream);
                try engine.helpers.extractQSlice(msgs, mv, c_len, 4, 2, D, engine.compute_stream);
                const g_lat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                const k_mg = try engine.arena.alloc(td_f32);
                const v_mg = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateFwd(k_in_f32, mk, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, g_lat, k_mg, c_len, D, R, eps, engine.compute_stream);
                try engine.moe.messageGateFwd(v_in_f32, mv, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, g_lat, v_mg, c_len, D, R, eps, engine.compute_stream);
                k_in_f32 = k_mg;
                v_in_f32 = v_mg;
            }

            const kb = try engine.arena.alloc(td_bf16);
            const k_norm = try engine.arena.alloc(td_bf16);
            const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
            try engine.moe.fp32ToBf16(k_in_f32, kb, @as(usize, c_len) * D, engine.compute_stream);
            try engine.attn.rmsNormFwd(kb, k_nw, null, k_norm, null, c_len, D, eps, engine.compute_stream);
            var v_norm: *anyopaque = k_norm;
            if (separate_kv) {
                const vb = try engine.arena.alloc(td_bf16);
                v_norm = try engine.arena.alloc(td_bf16);
                const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
                try engine.moe.fp32ToBf16(v_in_f32, vb, @as(usize, c_len) * D, engine.compute_stream);
                try engine.attn.rmsNormFwd(vb, v_nw, null, v_norm, null, c_len, D, eps, engine.compute_stream);
            }

            const k_raw = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
            const v_raw = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
            const k_conv = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
            const v_conv = try engine.arena.alloc(@as(usize, c_len) * H_kv * D_h * @sizeOf(u16));
            try engine.blas.gemmBf16(c_len, H_kv * D_h, D, 1.0, k_norm, false, lw.wk, true, 0.0, k_raw, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, H_kv * D_h, D, 1.0, v_norm, false, lw.wv, true, 0.0, v_raw, engine.compute_stream);

            const kv_chunk_bytes = @as(usize, c_len) * H_kv * D_h * @sizeOf(u16);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.k_raw_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), k_raw, kv_chunk_bytes, .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.v_raw_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), v_raw, kv_chunk_bytes, .DeviceToHost, engine.compute_stream);

            if (lw.is_local) {
                try engine.attn.sconvStaticFwd(k_raw, lw.k_sconv_w, null, k_state, k_conv, k_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
                try engine.attn.sconvStaticFwd(v_raw, lw.v_sconv_w, null, v_state, v_conv, v_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
            } else {
                const k_dyn = try engine.arena.alloc(@as(usize, c_len) * H_kv * K_conv * @sizeOf(u16));
                const v_dyn = try engine.arena.alloc(@as(usize, c_len) * H_kv * K_conv * @sizeOf(u16));
                try engine.blas.gemmBf16(c_len, H_kv * K_conv, D, 1.0, k_norm, false, lw.k_sconv_dyn_proj, true, 0.0, k_dyn, engine.compute_stream);
                try engine.blas.gemmBf16(c_len, H_kv * K_conv, D, 1.0, v_norm, false, lw.v_sconv_dyn_proj, true, 0.0, v_dyn, engine.compute_stream);
                const dyn_bytes = @as(usize, c_len) * H_kv * K_conv * @sizeOf(u16);
                try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.k_dyn_off, @as(usize, c0) * H_kv * K_conv, @sizeOf(u16)), k_dyn, dyn_bytes, .DeviceToHost, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.v_dyn_off, @as(usize, c0) * H_kv * K_conv, @sizeOf(u16)), v_dyn, dyn_bytes, .DeviceToHost, engine.compute_stream);
                try engine.attn.sconvDynamicFwd(k_raw, lw.k_sconv_w, null, k_dyn, null, k_state, k_conv, k_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
                try engine.attn.sconvDynamicFwd(v_raw, lw.v_sconv_w, null, v_dyn, null, v_state, v_conv, v_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
            }
            try engine.hip_ctx.memcpyAsync(k_state, k_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(v_state, v_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);

            const k_dst = rocm.hip.ptrAdd(k_all, @as(usize, c0) * H_kv * D_h * @sizeOf(u16)).?;
            const v_dst = rocm.hip.ptrAdd(v_all, @as(usize, c0) * H_kv * D_h * @sizeOf(u16)).?;
            try engine.attn.l2ClipFwd(k_conv, null, null, null, k_dst, .{
                .T = c_len,
                .H = H_kv,
                .D = D_h,
                .threshold = engine.cfg.qk_l2_clip_threshold,
                .use_log_scale = false,
            }, engine.compute_stream);
            try engine.attn.vRmsNormFwd(v_conv, v_dst, null, c_len * H_kv, D_h, eps, engine.compute_stream);
        }
        try engine.hip_ctx.streamSynchronize(engine.compute_stream);
    }

    // ------------------------------------------------------------------------
    // PHASE 2: Reverse Query-Tile Pass (`tile = n_tiles - 1` down to `0`)
    //   - MLP bwd + attn_sconv bwd (exact 3-tok right halo!) + Wo/Gate bwd -> dO_tile
    //   - FA2 bwd dQ + d_rel_states + d_sink -> Q-path backprop into host_store
    //   - Save (Q, dO, Rel, LSE, D) into `slab` for Phase 3 dK/dV
    // ------------------------------------------------------------------------
    {
        defer engine.arena.resetTo(kv_mark);
        const d_res_right_halo = try engine.arena.allocZeroed(@as(usize, @max(halo_k, 1)) * D * @sizeOf(f32), engine.compute_stream);
        var right_halo_len: u32 = 0;

        var ti: u32 = n_tiles;
        while (ti > 0) {
            ti -= 1;
            const t_mark = engine.arena.mark();
            defer engine.arena.resetTo(t_mark);

            const c0: u32 = ti * T_chunk;
            const c_len: u32 = @min(T_chunk, T_total - c0);
            const td_f32: usize = @as(usize, c_len) * D * @sizeOf(f32);
            const td_bf16: usize = @as(usize, c_len) * D * @sizeOf(u16);

            const hidden_in_f32 = try engine.arena.alloc(td_f32);
            const tmp_f32 = try engine.arena.alloc(td_f32);
            const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16) else null;
            try bank.uploadHChunkF32(engine, vm.in_h_slot, c0, c_len, hidden_in_f32, tmp_bf16);
            const blocks_f32: ?*anyopaque = if (vm.n_blocks_in > 0) blk: {
                const b = try engine.arena.alloc(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32));
                try bank.uploadBlocksChunkF32(engine, vm.block_h_slots[0..vm.n_blocks_in], c0, c_len, b, tmp_f32, tmp_bf16);
                break :blk b;
            } else null;

            var prev_h_gpu: ?*anyopaque = null;
            var prev_blocks_gpu: ?*anyopaque = null;
            var msgs_f32: ?*anyopaque = null;
            var msg_q: ?*anyopaque = null;
            var msg_m: ?*anyopaque = null;
            var glat_q: ?*anyopaque = null;
            var glat_m: ?*anyopaque = null;
            if (vm.has_messages) {
                prev_h_gpu = try engine.arena.alloc(td_f32);
                try bank.uploadHChunkF32(engine, vm.prev_h_slot, c0, c_len, prev_h_gpu.?, tmp_bf16);
                if (vm.prev_n_blocks > 0) {
                    prev_blocks_gpu = try engine.arena.alloc(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32));
                    try bank.uploadBlocksChunkF32(engine, vm.prev_block_h_slots[0..vm.prev_n_blocks], c0, c_len, prev_blocks_gpu.?, tmp_f32, tmp_bf16);
                }
                const mb = try engine.arena.alloc(@as(usize, c_len) * 4 * D * @sizeOf(f32));
                const cl = layer_idx - engine.cfg.loop_config.core_start;
                const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                try engine.moe.blockAttnResFwd(prev_blocks_gpu, prev_h_gpu, q_ptr, mb, c_len, vm.prev_n_blocks, 4, D, eps, engine.compute_stream);
                msgs_f32 = mb;
                msg_q = try engine.arena.alloc(td_f32);
                msg_m = try engine.arena.alloc(td_f32);
                glat_q = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                glat_m = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                try engine.helpers.extractQSlice(mb, msg_q, c_len, 4, 0, D, engine.compute_stream);
                try engine.helpers.extractQSlice(mb, msg_m, c_len, 4, 3, D, engine.compute_stream);
            }

            // Recompute Q-path forward
            var q_pre_mg: *const anyopaque = hidden_in_f32;
            if (lw.attn_query_f32) |aq| {
                const attn_nq: u32 = if (lw.is_local) 1 else 3;
                const res_out = try engine.arena.alloc(@as(usize, c_len) * attn_nq * D * @sizeOf(f32));
                try engine.moe.blockAttnResFwd(blocks_f32, hidden_in_f32, aq, res_out, c_len, vm.n_blocks_in, attn_nq, D, eps, engine.compute_stream);
                if (lw.is_local) {
                    q_pre_mg = res_out;
                } else {
                    const qb = try engine.arena.alloc(td_f32);
                    try engine.helpers.extractQSlice(res_out, qb, c_len, 3, 0, D, engine.compute_stream);
                    q_pre_mg = qb;
                }
            }
            var q_in_f32: *const anyopaque = q_pre_mg;
            if (vm.has_messages) {
                const q_mg = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateFwd(q_pre_mg, msg_q, lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, glat_q, q_mg, c_len, D, R, eps, engine.compute_stream);
                q_in_f32 = q_mg;
            }
            const q_in_bf16 = try engine.arena.alloc(td_bf16);
            const q_norm_bf16 = try engine.arena.alloc(td_bf16);
            const q_inv_rms = try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32));
            const q_nw = if (lw.is_local) lw.attn_norm_w else lw.q_input_norm_w;
            try engine.moe.fp32ToBf16(q_in_f32, q_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
            try engine.attn.rmsNormFwd(q_in_bf16, q_nw, null, q_norm_bf16, q_inv_rms, c_len, D, eps, engine.compute_stream);

            const q_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const q_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const rel_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));
            const rel_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));
            const sink_th = try engine.arena.alloc(@as(usize, c_len) * H_q * @sizeOf(f32));
            const sink_ht = try engine.arena.alloc(@as(usize, H_q) * c_len * @sizeOf(f32));
            const attn_out = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const lse_tile = try engine.arena.alloc(@as(usize, H_q) * c_len * @sizeOf(f32));
            const gate_pre = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const gated_out = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const proj_out = try engine.arena.alloc(td_bf16);
            const attn_conv_out = try engine.arena.alloc(td_bf16);

            try engine.blas.gemmBf16(c_len, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.wq, true, 0.0, q_raw, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, H_q * d_rel, D, 1.0, q_norm_bf16, false, lw.wr, true, 0.0, rel_raw, engine.compute_stream);
            try engine.blas.gemmBf16ToF32(c_len, H_q, D, 1.0, q_norm_bf16, false, lw.sink_proj, true, 0.0, sink_th, engine.compute_stream);
            try engine.helpers.transposeTHtoHT(sink_th, sink_ht, c_len, H_q, engine.compute_stream);

            const q_clip_cfg = attn_mod.L2ClipConfig{
                .T = c_len,
                .H = H_q,
                .D = D_h,
                .threshold = engine.cfg.qk_l2_clip_threshold,
                .use_log_scale = !lw.is_local,
                .log_alpha = engine.cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(engine.cfg.log_scaling_n_floor),
                .pos_offset = c0,
            };
            const rel_clip_cfg = attn_mod.L2ClipConfig{
                .T = c_len,
                .H = H_q,
                .D = d_rel,
                .threshold = engine.cfg.rel_l2_clip_threshold,
                .use_log_scale = !lw.is_local,
                .log_alpha = engine.cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(engine.cfg.log_scaling_n_floor),
                .pos_offset = c0,
            };
            try engine.attn.l2ClipFwd(q_raw, lw.q_l2_scale, null, null, q_clipped, q_clip_cfg, engine.compute_stream);
            try engine.attn.l2ClipFwd(rel_raw, lw.rel_l2_scale, null, null, rel_clipped, rel_clip_cfg, engine.compute_stream);

            // Recompute Attention + LSE using resident K_all, V_all!
            if (D_h == 128 and d_rel <= 16) {
                if (lw.is_local) {
                    try engine.attn.flashAttnFwdSwaKvChunk(q_clipped, k_all, v_all, rel_clipped, lw.rel_proj, sink_ht, attn_out, lse_tile, c_len, c0 + c_len, c0, H_q, H_kv, rel_ext, swa_win, pin_len, scale, false, engine.compute_stream);
                } else {
                    try engine.attn.flashAttnFwdGlobalKvChunk(q_clipped, k_all, v_all, rel_clipped, lw.rel_proj, sink_ht, attn_out, lse_tile, c_len, c0 + c_len, c0, H_q, H_kv, rel_ext, scale, false, engine.compute_stream);
                }
            } else {
                return error.InvalidInputLength;
            }

            try engine.blas.gemmBf16(c_len, H_q * D_h, D, 1.0, q_norm_bf16, false, lw.gate_attn, true, 0.0, gate_pre, engine.compute_stream);
            try engine.attn.gatedOutputFwd(attn_out, gate_pre, gated_out, c_len * H_q * D_h, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_q * D_h, 1.0, gated_out, false, lw.wo, true, 0.0, proj_out, engine.compute_stream);

            // Exact bit-identical attn_sconv forward using the saved 3-token pre-tile snapshot!
            const attn_st_gpu = try engine.arena.alloc(h_st_bytes);
            const snap_src = attn_snaps[@as(usize, ti) * h_st_bytes .. (@as(usize, ti) + 1) * h_st_bytes];
            try engine.hip_ctx.memcpyAsync(attn_st_gpu, @ptrCast(snap_src.ptr), h_st_bytes, .HostToDevice, engine.compute_stream);
            try engine.attn.sconvStaticFwd(proj_out, lw.attn_sconv_w, null, attn_st_gpu, attn_conv_out, null, c_len, D, K_conv, engine.compute_stream);

            const residual_f32 = try engine.arena.alloc(td_f32);
            var mlp_blocks_f32: ?*const anyopaque = blocks_f32;
            var mlp_n_blocks: u32 = vm.n_blocks_in;
            if (is_boundary) {
                try engine.moe.bf16ToFp32(attn_conv_out, residual_f32, @as(usize, c_len) * D, engine.compute_stream);
                const packed_blocks = try engine.arena.alloc(@as(usize, c_len) * (vm.n_blocks_in + 1) * D * @sizeOf(f32));
                try engine.helpers.packBlockStates(blocks_f32, hidden_in_f32, packed_blocks, c_len, vm.n_blocks_in, D, engine.compute_stream);
                mlp_blocks_f32 = packed_blocks;
                mlp_n_blocks = vm.n_blocks_in + 1;
            } else {
                try engine.helpers.addF32AndBf16ToF32(residual_f32, hidden_in_f32, attn_conv_out, @as(u64, c_len) * D, engine.compute_stream);
            }

            const mlp_pre_mg = try engine.arena.alloc(td_f32);
            try engine.moe.blockAttnResFwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, mlp_pre_mg, c_len, mlp_n_blocks, 1, D, eps, engine.compute_stream);
            var mlp_in_f32: *anyopaque = mlp_pre_mg;
            if (vm.has_messages) {
                mlp_in_f32 = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateFwd(mlp_pre_mg, msg_m, lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, glat_m, mlp_in_f32, c_len, D, R, eps, engine.compute_stream);
            }
            const mlp_in_bf16 = try engine.arena.alloc(td_bf16);
            const mlp_norm_bf16 = try engine.arena.alloc(td_bf16);
            const mlp_inv_rms = try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32));
            try engine.moe.fp32ToBf16(mlp_in_f32, mlp_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
            try engine.attn.rmsNormFwd(mlp_in_bf16, lw.mlp_norm_w, null, mlp_norm_bf16, mlp_inv_rms, c_len, D, eps, engine.compute_stream);

            // --- MLP Backward (exact right-halo for mlp_sconv from bank.d_in_slot!) ---
            const ext_mlp_len: u32 = @min(c_len + halo_k, T_total - c0);
            const d_hout_ext_f32 = try engine.arena.alloc(@as(usize, ext_mlp_len) * D * @sizeOf(f32));
            try bank.uploadDChunkF32(engine, d_in_slot, c0, ext_mlp_len, d_hout_ext_f32);

            const d_residual_f32 = try engine.arena.alloc(td_f32);
            try engine.hip_ctx.memcpyAsync(d_residual_f32, d_hout_ext_f32, td_f32, .DeviceToDevice, engine.compute_stream);

            const d_mlp_conv_ext_bf16 = try engine.arena.alloc(@as(usize, ext_mlp_len) * D * @sizeOf(u16));
            const d_moe_out_ext_bf16 = try engine.arena.alloc(@as(usize, ext_mlp_len) * D * @sizeOf(u16));
            try engine.moe.fp32ToBf16(d_hout_ext_f32, d_mlp_conv_ext_bf16, @as(usize, ext_mlp_len) * D, engine.compute_stream);
            try engine.attn.sconvStaticBwd(d_mlp_conv_ext_bf16, d_mlp_conv_ext_bf16, lw.mlp_sconv_w, null, d_moe_out_ext_bf16, null, ext_mlp_len, D, K_conv, engine.compute_stream);

            const d_mlp_norm_bf16 = try engine.arena.alloc(td_bf16);
            try engine.runSparseMoeBackward(lw, mlp_norm_bf16, d_moe_out_ext_bf16, d_mlp_norm_bf16, c_len, null);

            const d_mlp_in_bf16 = try engine.arena.alloc(td_bf16);
            try engine.attn.rmsNormBwd(d_mlp_norm_bf16, mlp_in_bf16, lw.mlp_norm_w, null, mlp_inv_rms, d_mlp_in_bf16, null, c_len, D, eps, engine.compute_stream);
            var d_mlp_pre_mg = try engine.arena.alloc(td_f32);
            try engine.moe.bf16ToFp32(d_mlp_in_bf16, d_mlp_pre_mg, @as(usize, c_len) * D, engine.compute_stream);

            const d_msgs_tile: ?*anyopaque = if (vm.has_messages) try engine.arena.allocZeroed(@as(usize, c_len) * 4 * D * @sizeOf(f32), engine.compute_stream) else null;
            if (vm.has_messages) {
                const d_glat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                const dh = try engine.arena.alloc(td_f32);
                const dm = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateBwd(mlp_pre_mg, msg_m, glat_m, lw.controllers[3].down_w, lw.controllers[3].forget_w, lw.controllers[3].gain_w, d_mlp_pre_mg, d_glat, dh, dm, c_len, D, R, eps, engine.compute_stream);
                d_mlp_pre_mg = dh;
                try engine.helpers.insertQSlice(dm, d_msgs_tile.?, c_len, 4, 3, D, engine.compute_stream);
            }

            const d_res_from_mlp = try engine.arena.alloc(td_f32);
            const d_hidden_in_accum = try engine.arena.allocZeroed(td_f32, engine.compute_stream);
            const d_blocks_tile: ?*anyopaque = if (vm.n_blocks_in > 0) try engine.arena.allocZeroed(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32), engine.compute_stream) else null;

            if (is_boundary) {
                const d_packed_blocks = try engine.arena.allocZeroed(@as(usize, c_len) * (vm.n_blocks_in + 1) * D * @sizeOf(f32), engine.compute_stream);
                try engine.moe.blockAttnResBwd(mlp_blocks_f32, residual_f32, lw.mlp_query_f32, d_mlp_pre_mg, d_packed_blocks, d_res_from_mlp, null, c_len, vm.n_blocks_in + 1, 1, D, eps, false, engine.compute_stream);
                if (vm.n_blocks_in > 0) {
                    try engine.helpers.sliceBlockStates(d_packed_blocks, d_blocks_tile.?, c_len, vm.n_blocks_in + 1, 0, vm.n_blocks_in, D, engine.compute_stream);
                }
                const d_h_boundary = try engine.arena.alloc(td_f32);
                try engine.helpers.sliceBlockStates(d_packed_blocks, d_h_boundary, c_len, vm.n_blocks_in + 1, vm.n_blocks_in, 1, D, engine.compute_stream);
                try engine.helpers.addF32Inplace(d_hidden_in_accum, d_h_boundary, @as(u64, c_len) * D, engine.compute_stream);
            } else {
                try engine.moe.blockAttnResBwd(blocks_f32, residual_f32, lw.mlp_query_f32, d_mlp_pre_mg, d_blocks_tile, d_res_from_mlp, null, c_len, vm.n_blocks_in, 1, D, eps, true, engine.compute_stream);
            }
            try engine.helpers.addF32Inplace(d_residual_f32, d_res_from_mlp, @as(u64, c_len) * D, engine.compute_stream);
            if (!is_boundary) {
                try engine.helpers.addF32Inplace(d_hidden_in_accum, d_residual_f32, @as(u64, c_len) * D, engine.compute_stream);
            }

            // --- Post-Attn ShortConv Backward (exact 3-tok right halo from reverse tile!) ---
            const ext_attn_len: u32 = c_len + right_halo_len;
            const d_res_ext_f32 = try engine.arena.alloc(@as(usize, ext_attn_len) * D * @sizeOf(f32));
            try engine.hip_ctx.memcpyAsync(d_res_ext_f32, d_residual_f32, td_f32, .DeviceToDevice, engine.compute_stream);
            if (right_halo_len > 0) {
                try engine.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(d_res_ext_f32, td_f32), d_res_right_halo, @as(usize, right_halo_len) * D * @sizeOf(f32), .DeviceToDevice, engine.compute_stream);
            }
            // Update right halo for next (earlier) tile `ti - 1`
            right_halo_len = @min(halo_k, c_len);
            if (right_halo_len > 0) {
                try engine.hip_ctx.memcpyAsync(d_res_right_halo, d_residual_f32, @as(usize, right_halo_len) * D * @sizeOf(f32), .DeviceToDevice, engine.compute_stream);
            }

            const d_attn_conv_ext_bf16 = try engine.arena.alloc(@as(usize, ext_attn_len) * D * @sizeOf(u16));
            const d_proj_ext_bf16 = try engine.arena.alloc(@as(usize, ext_attn_len) * D * @sizeOf(u16));
            try engine.moe.fp32ToBf16(d_res_ext_f32, d_attn_conv_ext_bf16, @as(usize, ext_attn_len) * D, engine.compute_stream);
            try engine.attn.sconvStaticBwd(d_attn_conv_ext_bf16, d_attn_conv_ext_bf16, lw.attn_sconv_w, null, d_proj_ext_bf16, null, ext_attn_len, D, K_conv, engine.compute_stream);

            const d_gated_bf16 = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const d_attn_out_bf16 = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const d_gate_pre_bf16 = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            try engine.blas.gemmBf16(c_len, H_q * D_h, D, 1.0, d_proj_ext_bf16, false, lw.wo, false, 0.0, d_gated_bf16, engine.compute_stream);
            try engine.attn.gatedOutputBwd(d_gated_bf16, attn_out, gate_pre, d_attn_out_bf16, d_gate_pre_bf16, c_len * H_q * D_h, engine.compute_stream);

            // --- FlashAttention-2 Backward dQ + d_rel_states + d_sink ---
            const d_buf_tile = try engine.arena.alloc(@as(usize, H_q) * c_len * @sizeOf(f32));
            const d_sink_ht = try engine.arena.alloc(@as(usize, H_q) * c_len * @sizeOf(f32));
            const dq_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const d_rel_clipped = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));

            try engine.attn.flashAttnBwdPreprocess(attn_out, d_attn_out_bf16, lse_tile, sink_ht, d_buf_tile, d_sink_ht, c_len, H_q, D_h, engine.compute_stream);
            try engine.attn.flashAttnBwdDqKvChunk(q_clipped, k_all, v_all, d_attn_out_bf16, lse_tile, d_buf_tile, rel_clipped, lw.rel_proj, dq_clipped, d_rel_clipped, c_len, c0 + c_len, c0, H_q, H_kv, rel_ext, swa_win, pin_len, scale, engine.compute_stream);

            // Save (Q, dO, Rel, LSE, D) into reusable `slab` for Phase 3 dK/dV
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.q_off, @as(usize, c0) * H_q * D_h, @sizeOf(u16)), q_clipped, @as(usize, c_len) * H_q * D_h * @sizeOf(u16), .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.do_off, @as(usize, c0) * H_q * D_h, @sizeOf(u16)), d_attn_out_bf16, @as(usize, c_len) * H_q * D_h * @sizeOf(u16), .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.rel_off, @as(usize, c0) * H_q * d_rel, @sizeOf(u16)), rel_clipped, @as(usize, c_len) * H_q * d_rel * @sizeOf(u16), .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.lse_off, @as(usize, ti) * slab.tile_lse_elems, @sizeOf(f32)), lse_tile, @as(usize, H_q) * c_len * @sizeOf(f32), .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.dbuf_off, @as(usize, ti) * slab.tile_lse_elems, @sizeOf(f32)), d_buf_tile, @as(usize, H_q) * c_len * @sizeOf(f32), .DeviceToHost, engine.compute_stream);

            // --- Backprop Q, Rel, Sink, Gate -> Q RMSNorm -> Q MessageGate -> Q BlockAttnRes ---
            const dq_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * D_h * @sizeOf(u16));
            const d_rel_raw = try engine.arena.alloc(@as(usize, c_len) * H_q * d_rel * @sizeOf(u16));
            const d_sink_th_bf16 = try engine.arena.alloc(@as(usize, c_len) * H_q * @sizeOf(u16));
            try engine.attn.l2ClipBwd(dq_clipped, q_raw, lw.q_l2_scale, null, null, dq_raw, null, q_clip_cfg, engine.compute_stream);
            try engine.attn.l2ClipBwd(d_rel_clipped, rel_raw, lw.rel_l2_scale, null, null, d_rel_raw, null, rel_clip_cfg, engine.compute_stream);
            try engine.helpers.transposeHTtoTHBf16(d_sink_ht, d_sink_th_bf16, c_len, H_q, engine.compute_stream);

            const d_q_norm = try engine.arena.alloc(td_bf16);
            try engine.blas.gemmBf16(c_len, D, H_q * D_h, 1.0, dq_raw, false, lw.wq, false, 0.0, d_q_norm, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_q * D_h, 1.0, d_gate_pre_bf16, false, lw.gate_attn, false, 1.0, d_q_norm, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_q * d_rel, 1.0, d_rel_raw, false, lw.wr, false, 1.0, d_q_norm, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_q, 1.0, d_sink_th_bf16, false, lw.sink_proj, false, 1.0, d_q_norm, engine.compute_stream);

            const d_q_in_bf16 = try engine.arena.alloc(td_bf16);
            try engine.attn.rmsNormBwd(d_q_norm, q_in_bf16, q_nw, null, q_inv_rms, d_q_in_bf16, null, c_len, D, eps, engine.compute_stream);
            var dq_f32 = try engine.arena.alloc(td_f32);
            try engine.moe.bf16ToFp32(d_q_in_bf16, dq_f32, @as(usize, c_len) * D, engine.compute_stream);

            if (vm.has_messages) {
                const d_glat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                const dh0 = try engine.arena.alloc(td_f32);
                const dm0 = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateBwd(q_pre_mg, msg_q, glat_q, lw.controllers[0].down_w, lw.controllers[0].forget_w, lw.controllers[0].gain_w, dq_f32, d_glat, dh0, dm0, c_len, D, R, eps, engine.compute_stream);
                dq_f32 = dh0;
                try engine.helpers.insertQSlice(dm0, d_msgs_tile.?, c_len, 4, 0, D, engine.compute_stream);
            }

            if (lw.attn_query_f32) |aq| {
                const d_h_from_q = try engine.arena.alloc(td_f32);
                if (lw.is_local) {
                    try engine.moe.blockAttnResBwd(blocks_f32, hidden_in_f32, aq, dq_f32, d_blocks_tile, d_h_from_q, null, c_len, vm.n_blocks_in, 1, D, eps, true, engine.compute_stream);
                } else {
                    const d_qkv_packed = try engine.arena.allocZeroed(@as(usize, c_len) * 3 * D * @sizeOf(f32), engine.compute_stream);
                    try engine.helpers.insertQSlice(dq_f32, d_qkv_packed, c_len, 3, 0, D, engine.compute_stream);
                    try engine.moe.blockAttnResBwd(blocks_f32, hidden_in_f32, aq, d_qkv_packed, d_blocks_tile, d_h_from_q, null, c_len, vm.n_blocks_in, 3, D, eps, true, engine.compute_stream);
                }
                try engine.helpers.addF32Inplace(d_hidden_in_accum, d_h_from_q, @as(u64, c_len) * D, engine.compute_stream);
            } else {
                try engine.helpers.addF32Inplace(d_hidden_in_accum, dq_f32, @as(u64, c_len) * D, engine.compute_stream);
            }

            // Accumulate tile grads into host bank
            try bank.accumDChunkFromGpu(engine, d_out_slot, c0, c_len, d_hidden_in_accum, host_d_stage);
            if (vm.n_blocks_in > 0) {
                try bank.accumBlocksDChunkFromGpu(engine, d_cur_block_indices[0..vm.n_blocks_in], c0, c_len, d_blocks_tile.?, tmp_f32, host_d_stage);
            }
            if (vm.has_messages) {
                const cl = layer_idx - engine.cfg.loop_config.core_start;
                const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                const d_prev_h_contrib = try engine.arena.alloc(td_f32);
                const d_prev_slice_contrib = if (vm.prev_n_blocks > 0) try engine.arena.allocZeroed(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32), engine.compute_stream) else null;
                try engine.moe.blockAttnResBwd(prev_blocks_gpu, prev_h_gpu, q_ptr, d_msgs_tile.?, d_prev_slice_contrib, d_prev_h_contrib, null, c_len, vm.prev_n_blocks, 4, D, eps, false, engine.compute_stream);
                try bank.accumDChunkFromGpu(engine, d_prev_pass_h_slot, c0, c_len, d_prev_h_contrib, host_d_stage);
                if (vm.prev_n_blocks > 0) {
                    try bank.accumBlocksDChunkFromGpu(engine, d_prev_slice_indices[0..vm.prev_n_blocks], c0, c_len, d_prev_slice_contrib.?, tmp_f32, host_d_stage);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 3a: Exact Atomic-Free FP32 dK, dV via RDNA3 WMMA `flashAttnBwdDkvChunkF32`
    // ------------------------------------------------------------------------
    {
        defer engine.arena.resetTo(kv_mark);
        const K_CHUNK: u32 = @min(T_total, 4096);
        const dk_f32_gpu = try engine.arena.alloc(@as(usize, K_CHUNK) * H_kv * D_h * @sizeOf(f32));
        const dv_f32_gpu = try engine.arena.alloc(@as(usize, K_CHUNK) * H_kv * D_h * @sizeOf(f32));
        const dk_bf16_gpu = try engine.arena.alloc(@as(usize, K_CHUNK) * H_kv * D_h * @sizeOf(u16));
        const dv_bf16_gpu = try engine.arena.alloc(@as(usize, K_CHUNK) * H_kv * D_h * @sizeOf(u16));

        const q_tile_gpu = try engine.arena.alloc(@as(usize, T_chunk) * H_q * D_h * @sizeOf(u16));
        const do_tile_gpu = try engine.arena.alloc(@as(usize, T_chunk) * H_q * D_h * @sizeOf(u16));
        const rel_tile_gpu = try engine.arena.alloc(@as(usize, T_chunk) * H_q * d_rel * @sizeOf(u16));
        const lse_tile_gpu = try engine.arena.alloc(@as(usize, H_q) * T_chunk * @sizeOf(f32));
        const dbuf_tile_gpu = try engine.arena.alloc(@as(usize, H_q) * T_chunk * @sizeOf(f32));

        var k_c0: u32 = 0;
        while (k_c0 < T_total) : (k_c0 += K_CHUNK) {
            const k_len = @min(K_CHUNK, T_total - k_c0);
            const k_c1 = k_c0 + k_len;
            const k_ptr = rocm.hip.constPtrAdd(k_all, @as(usize, k_c0) * H_kv * D_h * @sizeOf(u16)).?;
            const v_ptr = rocm.hip.constPtrAdd(v_all, @as(usize, k_c0) * H_kv * D_h * @sizeOf(u16)).?;

            var q_iter: u32 = 0;
            var qt: u32 = 0;
            while (qt < n_tiles) : (qt += 1) {
                const q_c0 = qt * T_chunk;
                const q_len = @min(T_chunk, T_total - q_c0);
                const q_c1 = q_c0 + q_len;
                // Skip strictly non-overlapping query tiles!
                // Key chunks containing pinned prefix keys (`k_c0 < pin_len`) are attended by all later queries.
                if (q_c1 <= k_c0) continue;
                if (swa_win > 0 and k_c0 >= pin_len and q_c0 >= k_c1 + swa_win - 1) break;

                try engine.hip_ctx.memcpyAsync(q_tile_gpu, slab.ptrAt(slab.q_off, @as(usize, q_c0) * H_q * D_h, @sizeOf(u16)), @as(usize, q_len) * H_q * D_h * @sizeOf(u16), .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(do_tile_gpu, slab.ptrAt(slab.do_off, @as(usize, q_c0) * H_q * D_h, @sizeOf(u16)), @as(usize, q_len) * H_q * D_h * @sizeOf(u16), .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(rel_tile_gpu, slab.ptrAt(slab.rel_off, @as(usize, q_c0) * H_q * d_rel, @sizeOf(u16)), @as(usize, q_len) * H_q * d_rel * @sizeOf(u16), .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(lse_tile_gpu, slab.ptrAt(slab.lse_off, @as(usize, qt) * slab.tile_lse_elems, @sizeOf(f32)), @as(usize, H_q) * q_len * @sizeOf(f32), .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(dbuf_tile_gpu, slab.ptrAt(slab.dbuf_off, @as(usize, qt) * slab.tile_lse_elems, @sizeOf(f32)), @as(usize, H_q) * q_len * @sizeOf(f32), .HostToDevice, engine.compute_stream);

                try engine.attn.flashAttnBwdDkvChunkF32(
                    q_tile_gpu,
                    k_ptr,
                    v_ptr,
                    do_tile_gpu,
                    lse_tile_gpu,
                    dbuf_tile_gpu,
                    rel_tile_gpu,
                    lw.rel_proj,
                    dk_f32_gpu,
                    dv_f32_gpu,
                    q_len,
                    q_c0,
                    k_len,
                    k_c0,
                    H_q,
                    H_kv,
                    rel_ext,
                    swa_win,
                    pin_len,
                    scale,
                    q_iter > 0,
                    engine.compute_stream,
                );
                q_iter += 1;
            }
            if (q_iter == 0) {
                try engine.hip_ctx.memsetAsync(dk_f32_gpu, 0, @as(usize, k_len) * H_kv * D_h * @sizeOf(f32), engine.compute_stream);
                try engine.hip_ctx.memsetAsync(dv_f32_gpu, 0, @as(usize, k_len) * H_kv * D_h * @sizeOf(f32), engine.compute_stream);
            }
            const k_elems = @as(usize, k_len) * H_kv * D_h;
            try engine.moe.fp32ToBf16(dk_f32_gpu, dk_bf16_gpu, k_elems, engine.compute_stream);
            try engine.moe.fp32ToBf16(dv_f32_gpu, dv_bf16_gpu, k_elems, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.dk_all_off, @as(usize, k_c0) * H_kv * D_h, @sizeOf(u16)), dk_bf16_gpu, k_elems * @sizeOf(u16), .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.dv_all_off, @as(usize, k_c0) * H_kv * D_h, @sizeOf(u16)), dv_bf16_gpu, k_elems * @sizeOf(u16), .DeviceToHost, engine.compute_stream);
        }
        try engine.hip_ctx.streamSynchronize(engine.compute_stream);
    }

    // Reclaim 512 MiB K_all, V_all before Phase 3b/3c!
    engine.arena.resetTo(mark);

    // ------------------------------------------------------------------------
    // PHASE 3b: Stream K L2Clip backward & V RMSNorm backward -> host dk_conv, dv_conv
    // ------------------------------------------------------------------------
    {
        const p3b_mark = engine.arena.mark();
        defer engine.arena.resetTo(p3b_mark);
        const k_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
        const v_state = try engine.arena.allocZeroed(kv_st_bytes, engine.compute_stream);
        const k_state_next = try engine.arena.alloc(kv_st_bytes);
        const v_state_next = try engine.arena.alloc(kv_st_bytes);

        var c0: u32 = 0;
        while (c0 < T_total) : (c0 += T_chunk) {
            const t_mark = engine.arena.mark();
            defer engine.arena.resetTo(t_mark);
            const c_len = @min(T_chunk, T_total - c0);
            const kv_bytes = @as(usize, c_len) * H_kv * D_h * @sizeOf(u16);

            const k_raw = try engine.arena.alloc(kv_bytes);
            const v_raw = try engine.arena.alloc(kv_bytes);
            const k_conv = try engine.arena.alloc(kv_bytes);
            const v_conv = try engine.arena.alloc(kv_bytes);
            const v_normed = try engine.arena.alloc(kv_bytes);
            const v_inv_rms = try engine.arena.alloc(@as(usize, c_len) * H_kv * @sizeOf(f32));
            const dk_clipped = try engine.arena.alloc(kv_bytes);
            const dv_normed = try engine.arena.alloc(kv_bytes);
            const dk_conv = try engine.arena.alloc(kv_bytes);
            const dv_conv = try engine.arena.alloc(kv_bytes);

            try engine.hip_ctx.memcpyAsync(k_raw, slab.ptrAt(slab.k_raw_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), kv_bytes, .HostToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(v_raw, slab.ptrAt(slab.v_raw_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), kv_bytes, .HostToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(dk_clipped, slab.ptrAt(slab.dk_all_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), kv_bytes, .HostToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(dv_normed, slab.ptrAt(slab.dv_all_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), kv_bytes, .HostToDevice, engine.compute_stream);

            if (lw.is_local) {
                try engine.attn.sconvStaticFwd(k_raw, lw.k_sconv_w, null, k_state, k_conv, k_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
                try engine.attn.sconvStaticFwd(v_raw, lw.v_sconv_w, null, v_state, v_conv, v_state_next, c_len, H_kv * D_h, K_conv, engine.compute_stream);
            } else {
                const dyn_bytes = @as(usize, c_len) * H_kv * K_conv * @sizeOf(u16);
                const k_dyn = try engine.arena.alloc(dyn_bytes);
                const v_dyn = try engine.arena.alloc(dyn_bytes);
                try engine.hip_ctx.memcpyAsync(k_dyn, slab.ptrAt(slab.k_dyn_off, @as(usize, c0) * H_kv * K_conv, @sizeOf(u16)), dyn_bytes, .HostToDevice, engine.compute_stream);
                try engine.hip_ctx.memcpyAsync(v_dyn, slab.ptrAt(slab.v_dyn_off, @as(usize, c0) * H_kv * K_conv, @sizeOf(u16)), dyn_bytes, .HostToDevice, engine.compute_stream);
                try engine.attn.sconvDynamicFwd(k_raw, lw.k_sconv_w, null, k_dyn, null, k_state, k_conv, k_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
                try engine.attn.sconvDynamicFwd(v_raw, lw.v_sconv_w, null, v_dyn, null, v_state, v_conv, v_state_next, c_len, H_kv, D_h, K_conv, engine.compute_stream);
            }
            try engine.hip_ctx.memcpyAsync(k_state, k_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(v_state, v_state_next, kv_st_bytes, .DeviceToDevice, engine.compute_stream);

            try engine.attn.vRmsNormFwd(v_conv, v_normed, v_inv_rms, c_len * H_kv, D_h, eps, engine.compute_stream);
            try engine.attn.l2ClipBwd(dk_clipped, k_conv, null, null, null, dk_conv, null, .{
                .T = c_len,
                .H = H_kv,
                .D = D_h,
                .threshold = engine.cfg.qk_l2_clip_threshold,
                .use_log_scale = false,
            }, engine.compute_stream);
            try engine.attn.vRmsNormBwd(dv_normed, v_conv, v_inv_rms, dv_conv, c_len * H_kv, D_h, eps, engine.compute_stream);

            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.dk_conv_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), dk_conv, kv_bytes, .DeviceToHost, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(slab.ptrAt(slab.dv_conv_off, @as(usize, c0) * H_kv * D_h, @sizeOf(u16)), dv_conv, kv_bytes, .DeviceToHost, engine.compute_stream);
        }
        try engine.hip_ctx.streamSynchronize(engine.compute_stream);
    }

    // ------------------------------------------------------------------------
    // PHASE 3c: Exact Halo K/V ShortConv Backward + Wk/Wv/dyn -> RMSNorm -> MessageGate -> BlockAttnRes
    // ------------------------------------------------------------------------
    var c0: u32 = 0;
    while (c0 < T_total) : (c0 += T_chunk) {
        const t_mark = engine.arena.mark();
        defer engine.arena.resetTo(t_mark);

        const c_len = @min(T_chunk, T_total - c0);
        const left_ext: u32 = if (c0 > halo_k) c0 - halo_k else 0;
        const right_ext: u32 = @min(T_total, c0 + c_len + halo_k);
        const ext_len: u32 = right_ext - left_ext;
        const inner_off: u32 = c0 - left_ext;
        const td_f32: usize = @as(usize, c_len) * D * @sizeOf(f32);
        const td_bf16: usize = @as(usize, c_len) * D * @sizeOf(u16);

        const ext_kv_bytes = @as(usize, ext_len) * H_kv * D_h * @sizeOf(u16);
        const dk_conv_ext = try engine.arena.alloc(ext_kv_bytes);
        const dv_conv_ext = try engine.arena.alloc(ext_kv_bytes);
        const k_raw_ext = try engine.arena.alloc(ext_kv_bytes);
        const v_raw_ext = try engine.arena.alloc(ext_kv_bytes);
        const dk_raw_ext = try engine.arena.alloc(ext_kv_bytes);
        const dv_raw_ext = try engine.arena.alloc(ext_kv_bytes);

        try engine.hip_ctx.memcpyAsync(dk_conv_ext, slab.ptrAt(slab.dk_conv_off, @as(usize, left_ext) * H_kv * D_h, @sizeOf(u16)), ext_kv_bytes, .HostToDevice, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(dv_conv_ext, slab.ptrAt(slab.dv_conv_off, @as(usize, left_ext) * H_kv * D_h, @sizeOf(u16)), ext_kv_bytes, .HostToDevice, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(k_raw_ext, slab.ptrAt(slab.k_raw_off, @as(usize, left_ext) * H_kv * D_h, @sizeOf(u16)), ext_kv_bytes, .HostToDevice, engine.compute_stream);
        try engine.hip_ctx.memcpyAsync(v_raw_ext, slab.ptrAt(slab.v_raw_off, @as(usize, left_ext) * H_kv * D_h, @sizeOf(u16)), ext_kv_bytes, .HostToDevice, engine.compute_stream);

        var d_k_dyn_slice: ?*const anyopaque = null;
        var d_v_dyn_slice: ?*const anyopaque = null;
        if (lw.is_local) {
            try engine.attn.sconvStaticBwd(dk_conv_ext, k_raw_ext, lw.k_sconv_w, null, dk_raw_ext, null, ext_len, H_kv * D_h, K_conv, engine.compute_stream);
            try engine.attn.sconvStaticBwd(dv_conv_ext, v_raw_ext, lw.v_sconv_w, null, dv_raw_ext, null, ext_len, H_kv * D_h, K_conv, engine.compute_stream);
        } else {
            const ext_dyn_bytes = @as(usize, ext_len) * H_kv * K_conv * @sizeOf(u16);
            const k_dyn_ext = try engine.arena.alloc(ext_dyn_bytes);
            const v_dyn_ext = try engine.arena.alloc(ext_dyn_bytes);
            const d_k_dyn_ext = try engine.arena.alloc(ext_dyn_bytes);
            const d_v_dyn_ext = try engine.arena.alloc(ext_dyn_bytes);
            try engine.hip_ctx.memcpyAsync(k_dyn_ext, slab.ptrAt(slab.k_dyn_off, @as(usize, left_ext) * H_kv * K_conv, @sizeOf(u16)), ext_dyn_bytes, .HostToDevice, engine.compute_stream);
            try engine.hip_ctx.memcpyAsync(v_dyn_ext, slab.ptrAt(slab.v_dyn_off, @as(usize, left_ext) * H_kv * K_conv, @sizeOf(u16)), ext_dyn_bytes, .HostToDevice, engine.compute_stream);
            try engine.attn.sconvDynamicBwd(dk_conv_ext, k_raw_ext, lw.k_sconv_w, null, k_dyn_ext, null, dk_raw_ext, d_k_dyn_ext, null, null, ext_len, H_kv, D_h, K_conv, engine.compute_stream);
            try engine.attn.sconvDynamicBwd(dv_conv_ext, v_raw_ext, lw.v_sconv_w, null, v_dyn_ext, null, dv_raw_ext, d_v_dyn_ext, null, null, ext_len, H_kv, D_h, K_conv, engine.compute_stream);
            d_k_dyn_slice = rocm.hip.constPtrAdd(d_k_dyn_ext, @as(usize, inner_off) * H_kv * K_conv * @sizeOf(u16));
            d_v_dyn_slice = rocm.hip.constPtrAdd(d_v_dyn_ext, @as(usize, inner_off) * H_kv * K_conv * @sizeOf(u16));
        }

        const dk_raw = rocm.hip.constPtrAdd(dk_raw_ext, @as(usize, inner_off) * H_kv * D_h * @sizeOf(u16));
        const dv_raw = rocm.hip.constPtrAdd(dv_raw_ext, @as(usize, inner_off) * H_kv * D_h * @sizeOf(u16));

        // Recompute K/V pre-norm inputs on `[c0..c0+c_len)` for exact RMSNorm/MessageGate/BlockAttnRes VJP
        const hidden_in_f32 = try engine.arena.alloc(td_f32);
        const tmp_f32 = try engine.arena.alloc(td_f32);
        const tmp_bf16: ?*anyopaque = if (bank.h_is_bf16) try engine.arena.alloc(td_bf16) else null;
        try bank.uploadHChunkF32(engine, vm.in_h_slot, c0, c_len, hidden_in_f32, tmp_bf16);
        const blocks_f32: ?*anyopaque = if (vm.n_blocks_in > 0) blk: {
            const b = try engine.arena.alloc(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32));
            try bank.uploadBlocksChunkF32(engine, vm.block_h_slots[0..vm.n_blocks_in], c0, c_len, b, tmp_f32, tmp_bf16);
            break :blk b;
        } else null;

        var k_pre_mg: *const anyopaque = hidden_in_f32;
        var v_pre_mg: *const anyopaque = hidden_in_f32;
        if (lw.attn_query_f32) |aq| {
            const attn_nq: u32 = if (lw.is_local) 1 else 3;
            const res_out = try engine.arena.alloc(@as(usize, c_len) * attn_nq * D * @sizeOf(f32));
            try engine.moe.blockAttnResFwd(blocks_f32, hidden_in_f32, aq, res_out, c_len, vm.n_blocks_in, attn_nq, D, eps, engine.compute_stream);
            if (lw.is_local) {
                k_pre_mg = res_out;
                v_pre_mg = res_out;
            } else {
                const kb = try engine.arena.alloc(td_f32);
                const vb = try engine.arena.alloc(td_f32);
                try engine.helpers.extractQSlice(res_out, kb, c_len, 3, 1, D, engine.compute_stream);
                try engine.helpers.extractQSlice(res_out, vb, c_len, 3, 2, D, engine.compute_stream);
                k_pre_mg = kb;
                v_pre_mg = vb;
            }
        }

        var prev_h_gpu: ?*anyopaque = null;
        var prev_blocks_gpu: ?*anyopaque = null;
        var msg_k: ?*anyopaque = null;
        var msg_v: ?*anyopaque = null;
        var glat_k: ?*anyopaque = null;
        var glat_v: ?*anyopaque = null;
        var k_in_f32: *const anyopaque = k_pre_mg;
        var v_in_f32: *const anyopaque = v_pre_mg;
        if (vm.has_messages) {
            prev_h_gpu = try engine.arena.alloc(td_f32);
            try bank.uploadHChunkF32(engine, vm.prev_h_slot, c0, c_len, prev_h_gpu.?, tmp_bf16);
            if (vm.prev_n_blocks > 0) {
                prev_blocks_gpu = try engine.arena.alloc(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32));
                try bank.uploadBlocksChunkF32(engine, vm.prev_block_h_slots[0..vm.prev_n_blocks], c0, c_len, prev_blocks_gpu.?, tmp_f32, tmp_bf16);
            }
            const mb = try engine.arena.alloc(@as(usize, c_len) * 4 * D * @sizeOf(f32));
            const cl = layer_idx - engine.cfg.loop_config.core_start;
            const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
            try engine.moe.blockAttnResFwd(prev_blocks_gpu, prev_h_gpu, q_ptr, mb, c_len, vm.prev_n_blocks, 4, D, eps, engine.compute_stream);
            msg_k = try engine.arena.alloc(td_f32);
            msg_v = try engine.arena.alloc(td_f32);
            glat_k = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
            glat_v = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
            try engine.helpers.extractQSlice(mb, msg_k, c_len, 4, 1, D, engine.compute_stream);
            try engine.helpers.extractQSlice(mb, msg_v, c_len, 4, 2, D, engine.compute_stream);
            const k_mg = try engine.arena.alloc(td_f32);
            const v_mg = try engine.arena.alloc(td_f32);
            try engine.moe.messageGateFwd(k_pre_mg, msg_k, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, glat_k, k_mg, c_len, D, R, eps, engine.compute_stream);
            try engine.moe.messageGateFwd(v_pre_mg, msg_v, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, glat_v, v_mg, c_len, D, R, eps, engine.compute_stream);
            k_in_f32 = k_mg;
            v_in_f32 = v_mg;
        }

        const k_nw = if (lw.is_local) lw.attn_norm_w else lw.k_input_norm_w;
        const v_nw = if (lw.is_local) lw.attn_norm_w else lw.v_input_norm_w;
        const k_in_bf16 = try engine.arena.alloc(td_bf16);
        const k_norm_tmp = try engine.arena.alloc(td_bf16);
        const k_inv_rms = try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32));
        try engine.moe.fp32ToBf16(k_in_f32, k_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
        try engine.attn.rmsNormFwd(k_in_bf16, k_nw, null, k_norm_tmp, k_inv_rms, c_len, D, eps, engine.compute_stream);

        const d_blocks_tile: ?*anyopaque = if (vm.n_blocks_in > 0) try engine.arena.allocZeroed(@as(usize, c_len) * vm.n_blocks_in * D * @sizeOf(f32), engine.compute_stream) else null;
        const d_h_tile = try engine.arena.allocZeroed(td_f32, engine.compute_stream);

        if (!separate_kv) {
            const d_kv_norm = try engine.arena.alloc(td_bf16);
            try engine.blas.gemmBf16(c_len, D, H_kv * D_h, 1.0, dk_raw, false, lw.wk, false, 0.0, d_kv_norm, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_kv * D_h, 1.0, dv_raw, false, lw.wv, false, 1.0, d_kv_norm, engine.compute_stream);
            const d_kv_in_bf16 = try engine.arena.alloc(td_bf16);
            try engine.attn.rmsNormBwd(d_kv_norm, k_in_bf16, k_nw, null, k_inv_rms, d_kv_in_bf16, null, c_len, D, eps, engine.compute_stream);
            const d_kv_f32 = try engine.arena.alloc(td_f32);
            try engine.moe.bf16ToFp32(d_kv_in_bf16, d_kv_f32, @as(usize, c_len) * D, engine.compute_stream);
            if (lw.attn_query_f32) |aq| {
                try engine.moe.blockAttnResBwd(blocks_f32, hidden_in_f32, aq, d_kv_f32, d_blocks_tile, d_h_tile, null, c_len, vm.n_blocks_in, 1, D, eps, true, engine.compute_stream);
            } else {
                try engine.helpers.addF32Inplace(d_h_tile, d_kv_f32, @as(u64, c_len) * D, engine.compute_stream);
            }
        } else {
            const v_in_bf16 = try engine.arena.alloc(td_bf16);
            const v_norm_tmp = try engine.arena.alloc(td_bf16);
            const v_inv_rms = try engine.arena.alloc(@as(usize, c_len) * @sizeOf(f32));
            try engine.moe.fp32ToBf16(v_in_f32, v_in_bf16, @as(usize, c_len) * D, engine.compute_stream);
            try engine.attn.rmsNormFwd(v_in_bf16, v_nw, null, v_norm_tmp, v_inv_rms, c_len, D, eps, engine.compute_stream);

            const d_k_norm = try engine.arena.alloc(td_bf16);
            const d_v_norm = try engine.arena.alloc(td_bf16);
            try engine.blas.gemmBf16(c_len, D, H_kv * D_h, 1.0, dk_raw, false, lw.wk, false, 0.0, d_k_norm, engine.compute_stream);
            try engine.blas.gemmBf16(c_len, D, H_kv * D_h, 1.0, dv_raw, false, lw.wv, false, 0.0, d_v_norm, engine.compute_stream);
            if (!lw.is_local) {
                try engine.blas.gemmBf16(c_len, D, H_kv * K_conv, 1.0, d_k_dyn_slice, false, lw.k_sconv_dyn_proj, false, 1.0, d_k_norm, engine.compute_stream);
                try engine.blas.gemmBf16(c_len, D, H_kv * K_conv, 1.0, d_v_dyn_slice, false, lw.v_sconv_dyn_proj, false, 1.0, d_v_norm, engine.compute_stream);
            }

            const d_k_in_bf16 = try engine.arena.alloc(td_bf16);
            const d_v_in_bf16 = try engine.arena.alloc(td_bf16);
            try engine.attn.rmsNormBwd(d_k_norm, k_in_bf16, k_nw, null, k_inv_rms, d_k_in_bf16, null, c_len, D, eps, engine.compute_stream);
            try engine.attn.rmsNormBwd(d_v_norm, v_in_bf16, v_nw, null, v_inv_rms, d_v_in_bf16, null, c_len, D, eps, engine.compute_stream);
            var dk_f32 = try engine.arena.alloc(td_f32);
            var dv_f32 = try engine.arena.alloc(td_f32);
            try engine.moe.bf16ToFp32(d_k_in_bf16, dk_f32, @as(usize, c_len) * D, engine.compute_stream);
            try engine.moe.bf16ToFp32(d_v_in_bf16, dv_f32, @as(usize, c_len) * D, engine.compute_stream);

            if (vm.has_messages) {
                const d_glat = try engine.arena.alloc(@as(usize, c_len) * R * @sizeOf(f32));
                const dh1 = try engine.arena.alloc(td_f32);
                const dm1 = try engine.arena.alloc(td_f32);
                const dh2 = try engine.arena.alloc(td_f32);
                const dm2 = try engine.arena.alloc(td_f32);
                try engine.moe.messageGateBwd(k_pre_mg, msg_k, glat_k, lw.controllers[1].down_w, lw.controllers[1].forget_w, lw.controllers[1].gain_w, dk_f32, d_glat, dh1, dm1, c_len, D, R, eps, engine.compute_stream);
                try engine.moe.messageGateBwd(v_pre_mg, msg_v, glat_v, lw.controllers[2].down_w, lw.controllers[2].forget_w, lw.controllers[2].gain_w, dv_f32, d_glat, dh2, dm2, c_len, D, R, eps, engine.compute_stream);
                dk_f32 = dh1;
                dv_f32 = dh2;

                const d_msgs_kv = try engine.arena.allocZeroed(@as(usize, c_len) * 4 * D * @sizeOf(f32), engine.compute_stream);
                try engine.helpers.insertQSlice(dm1, d_msgs_kv, c_len, 4, 1, D, engine.compute_stream);
                try engine.helpers.insertQSlice(dm2, d_msgs_kv, c_len, 4, 2, D, engine.compute_stream);

                const cl = layer_idx - engine.cfg.loop_config.core_start;
                const q_ptr = rocm.hip.constPtrAdd(engine.weights.cross_pass_queries_f32, @as(usize, cl) * 4 * D * @sizeOf(f32));
                const d_prev_h_contrib = try engine.arena.alloc(td_f32);
                const d_prev_slice_contrib = if (vm.prev_n_blocks > 0) try engine.arena.allocZeroed(@as(usize, c_len) * vm.prev_n_blocks * D * @sizeOf(f32), engine.compute_stream) else null;
                try engine.moe.blockAttnResBwd(prev_blocks_gpu, prev_h_gpu, q_ptr, d_msgs_kv, d_prev_slice_contrib, d_prev_h_contrib, null, c_len, vm.prev_n_blocks, 4, D, eps, false, engine.compute_stream);
                try bank.accumDChunkFromGpu(engine, d_prev_pass_h_slot, c0, c_len, d_prev_h_contrib, host_d_stage);
                if (vm.prev_n_blocks > 0) {
                    try bank.accumBlocksDChunkFromGpu(engine, d_prev_slice_indices[0..vm.prev_n_blocks], c0, c_len, d_prev_slice_contrib.?, tmp_f32, host_d_stage);
                }
            }

            if (lw.attn_query_f32) |aq| {
                if (lw.is_local) {
                    try engine.helpers.addF32Inplace(dk_f32, dv_f32, @as(u64, c_len) * D, engine.compute_stream);
                    try engine.moe.blockAttnResBwd(blocks_f32, hidden_in_f32, aq, dk_f32, d_blocks_tile, d_h_tile, null, c_len, vm.n_blocks_in, 1, D, eps, true, engine.compute_stream);
                } else {
                    const d_qkv_packed = try engine.arena.allocZeroed(@as(usize, c_len) * 3 * D * @sizeOf(f32), engine.compute_stream);
                    try engine.helpers.insertQSlice(dk_f32, d_qkv_packed, c_len, 3, 1, D, engine.compute_stream);
                    try engine.helpers.insertQSlice(dv_f32, d_qkv_packed, c_len, 3, 2, D, engine.compute_stream);
                    try engine.moe.blockAttnResBwd(blocks_f32, hidden_in_f32, aq, d_qkv_packed, d_blocks_tile, d_h_tile, null, c_len, vm.n_blocks_in, 3, D, eps, true, engine.compute_stream);
                }
            } else {
                try engine.helpers.addF32Inplace(d_h_tile, dk_f32, @as(u64, c_len) * D, engine.compute_stream);
                try engine.helpers.addF32Inplace(d_h_tile, dv_f32, @as(u64, c_len) * D, engine.compute_stream);
            }
        }

        try bank.accumDChunkFromGpu(engine, d_out_slot, c0, c_len, d_h_tile, host_d_stage);
        if (vm.n_blocks_in > 0) {
            try bank.accumBlocksDChunkFromGpu(engine, d_cur_block_indices[0..vm.n_blocks_in], c0, c_len, d_blocks_tile.?, tmp_f32, host_d_stage);
        }
    }
}
