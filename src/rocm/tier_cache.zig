const std = @import("std");
const hip = @import("hip.zig");

extern "c" fn close(fd: c_int) c_int;

/// 3-Tier Asynchronous Activation Checkpoint & Offload Cache for 64K Context Training.
///
/// - **Tier 0 (VRAM Staging)**: Double-buffered (`2 * slot_bytes`) VRAM staging slots driven by
///   a dedicated non-blocking HIP `copy_stream` + HIP events so `compute_stream` overlaps with PCIe DMA.
/// - **Tier 1 (Pinned DDR4 Host RAM)**: Page-locked host pool (`hipHostMalloc`) holding up to
///   `tier1_slots` layer checkpoints (e.g. 48 x 288 MiB = 13.5 GiB on 62 GiB workstation RAM).
/// - **Tier 2 (NVMe/SSD Spill)**: File-backed spill (`pread`/`pwrite`) automatically used when
///   `num_slots > tier1_slots` (for multi-sequence batches or 128K+ contexts) or on explicit spill.
pub const TierCache = struct {
    pub const Error = error{
        InvalidSlotId,
        SlotNotPopulated,
        Tier2NotConfigured,
        Tier2IoError,
        OutOfMemory,
    };

    pub const Config = struct {
        slot_bytes: usize,
        num_slots: usize,
        tier1_slots: usize,
        /// Optional path to Tier 2 NVMe/SSD spill file (required when `tier1_slots < num_slots`).
        spill_path: ?[:0]const u8 = null,
        /// Whether to unlink `spill_path` during `deinit()`.
        unlink_spill_on_deinit: bool = true,
        /// Enable Tier 0 double-buffered VRAM staging (`2 * slot_bytes`) so `gpu_src` can be
        /// overwritten immediately on `compute_stream` while PCIe DMA drains in the background.
        use_vram_staging: bool = true,
    };

    pub const SlotLocation = enum(u8) {
        empty = 0,
        tier1 = 1,
        tier2 = 2,
    };

    pub const Stats = struct {
        bytes_offloaded: usize = 0,
        bytes_prefetched: usize = 0,
        tier2_spills: usize = 0,
        tier2_reloads: usize = 0,
    };

    const SlotMeta = struct {
        location: SlotLocation = .empty,
        tier1_idx: usize = std.math.maxInt(usize),
        last_touch: u64 = 0,
        event: hip.hipEvent_t = null,
    };

    allocator: std.mem.Allocator,
    hip_ctx: *const hip.Hip,
    cfg: Config,

    copy_stream: hip.hipStream_t,
    handoff_event: hip.hipEvent_t,

    // Tier 0: Double-buffered VRAM staging
    stage_vram: [2]?*anyopaque,
    stage_ready_events: [2]hip.hipEvent_t,
    stage_free_events: [2]hip.hipEvent_t,
    stage_cursor: usize,

    // Tier 1: Pinned DDR4 Host RAM pool
    tier1_base: [*]u8,
    tier1_owner: []?usize, // tier1_idx -> logical slot_id (or null if free)

    // Tier 2: Optional NVMe/SSD spill file
    spill_fd: c_int,
    spill_path_owned: ?[:0]u8,

    // Logical slot table
    slots: []SlotMeta,
    touch_clock: u64,
    stats: Stats,

    pub fn init(allocator: std.mem.Allocator, hip_ctx: *const hip.Hip, cfg: Config) (Error || hip.Error)!TierCache {
        if (cfg.slot_bytes == 0 or cfg.num_slots == 0 or cfg.tier1_slots == 0) {
            return Error.InvalidSlotId;
        }
        if (cfg.tier1_slots < cfg.num_slots and cfg.spill_path == null) {
            return Error.Tier2NotConfigured;
        }

        const copy_stream = try hip_ctx.streamCreate(hip.hipStreamNonBlocking);
        errdefer hip_ctx.streamDestroy(copy_stream) catch {};

        const handoff_event = try hip_ctx.eventCreate(hip.hipEventDisableTiming);
        errdefer hip_ctx.eventDestroy(handoff_event) catch {};

        var stage_vram: [2]?*anyopaque = .{ null, null };
        var stage_ready: [2]hip.hipEvent_t = .{ null, null };
        var stage_free: [2]hip.hipEvent_t = .{ null, null };

        errdefer {
            for (0..2) |i| {
                if (stage_vram[i] != null) hip_ctx.free(stage_vram[i]) catch {};
                if (stage_ready[i] != null) hip_ctx.eventDestroy(stage_ready[i]) catch {};
                if (stage_free[i] != null) hip_ctx.eventDestroy(stage_free[i]) catch {};
            }
        }

        if (cfg.use_vram_staging) {
            for (0..2) |i| {
                stage_vram[i] = try hip_ctx.malloc(cfg.slot_bytes);
                stage_ready[i] = try hip_ctx.eventCreate(hip.hipEventDisableTiming);
                stage_free[i] = try hip_ctx.eventCreate(hip.hipEventDisableTiming);
                // Record initial signaled state on copy_stream
                try hip_ctx.eventRecord(stage_free[i], copy_stream);
            }
        }

        const effective_tier1 = @min(cfg.tier1_slots, cfg.num_slots);
        const tier1_total_bytes = std.math.mul(usize, effective_tier1, cfg.slot_bytes) catch return Error.OutOfMemory;
        const tier1_raw = try hip_ctx.hostMalloc(tier1_total_bytes, hip.hipHostMallocDefault);
        errdefer hip_ctx.hostFree(tier1_raw) catch {};

        const tier1_owner = try allocator.alloc(?usize, effective_tier1);
        errdefer allocator.free(tier1_owner);
        @memset(tier1_owner, null);

        const slots = try allocator.alloc(SlotMeta, cfg.num_slots);
        errdefer allocator.free(slots);
        for (slots) |*s| {
            s.* = .{};
        }
        errdefer {
            for (slots) |s| {
                if (s.event != null) hip_ctx.eventDestroy(s.event) catch {};
            }
        }
        for (slots) |*s| {
            s.event = try hip_ctx.eventCreate(hip.hipEventDisableTiming);
        }

        var spill_fd: c_int = -1;
        var spill_path_owned: ?[:0]u8 = null;
        errdefer {
            if (spill_fd >= 0) _ = close(spill_fd);
            if (spill_path_owned) |p| allocator.free(p);
        }

        if (cfg.spill_path) |sp| {
            const dup = try allocator.allocSentinel(u8, sp.len, 0);
            @memcpy(dup, sp);
            spill_path_owned = dup;
            const fd = std.c.open(
                spill_path_owned.?.ptr,
                .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true },
                @as(std.c.mode_t, 0o644),
            );
            if (fd < 0) return Error.Tier2IoError;
            spill_fd = fd;

            const file_bytes = std.math.mul(usize, cfg.num_slots, cfg.slot_bytes) catch return Error.OutOfMemory;
            if (std.c.ftruncate(spill_fd, @intCast(file_bytes)) != 0) {
                return Error.Tier2IoError;
            }
        }

        var final_cfg = cfg;
        final_cfg.tier1_slots = effective_tier1;

        return TierCache{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = final_cfg,
            .copy_stream = copy_stream,
            .handoff_event = handoff_event,
            .stage_vram = stage_vram,
            .stage_ready_events = stage_ready,
            .stage_free_events = stage_free,
            .stage_cursor = 0,
            .tier1_base = @ptrCast(tier1_raw),
            .tier1_owner = tier1_owner,
            .spill_fd = spill_fd,
            .spill_path_owned = spill_path_owned,
            .slots = slots,
            .touch_clock = 0,
            .stats = .{},
        };
    }

    pub fn deinit(self: *TierCache) void {
        self.hip_ctx.streamSynchronize(self.copy_stream) catch {};
        for (self.slots) |s| {
            if (s.event != null) self.hip_ctx.eventDestroy(s.event) catch {};
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.tier1_owner);
        self.hip_ctx.hostFree(@ptrCast(self.tier1_base)) catch {};

        for (0..2) |i| {
            if (self.stage_vram[i] != null) self.hip_ctx.free(self.stage_vram[i]) catch {};
            if (self.stage_ready_events[i] != null) self.hip_ctx.eventDestroy(self.stage_ready_events[i]) catch {};
            if (self.stage_free_events[i] != null) self.hip_ctx.eventDestroy(self.stage_free_events[i]) catch {};
        }
        self.hip_ctx.eventDestroy(self.handoff_event) catch {};
        self.hip_ctx.streamDestroy(self.copy_stream) catch {};

        if (self.spill_fd >= 0) {
            _ = close(self.spill_fd);
            self.spill_fd = -1;
        }
        if (self.spill_path_owned) |p| {
            if (self.cfg.unlink_spill_on_deinit) {
                _ = std.c.unlink(p.ptr);
            }
            self.allocator.free(p);
            self.spill_path_owned = null;
        }
    }

    pub fn stagingPtr(self: *const TierCache, buf_idx: usize) ?*anyopaque {
        return self.stage_vram[buf_idx & 1];
    }

    pub fn slotLocation(self: *const TierCache, slot_id: usize) Error!SlotLocation {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;
        return self.slots[slot_id].location;
    }

    pub fn tier1HostPtr(self: *const TierCache, tier1_idx: usize) [*]u8 {
        return self.tier1_base + (tier1_idx * self.cfg.slot_bytes);
    }

    fn pwriteAll(fd: c_int, buf: [*]const u8, len: usize, base_offset: usize) Error!void {
        var done: usize = 0;
        while (done < len) {
            const n = std.c.pwrite(fd, buf + done, len - done, @intCast(base_offset + done));
            if (n <= 0) return Error.Tier2IoError;
            done += @intCast(n);
        }
    }

    fn preadAll(fd: c_int, buf: [*]u8, len: usize, base_offset: usize) Error!void {
        var done: usize = 0;
        while (done < len) {
            const n = std.c.pread(fd, buf + done, len - done, @intCast(base_offset + done));
            if (n <= 0) return Error.Tier2IoError;
            done += @intCast(n);
        }
    }

    /// Acquire a Tier 1 pinned host buffer for `slot_id`, evicting the least-recently-used
    /// resident slot to Tier 2 (NVMe/SSD) if Tier 1 is full.
    fn acquireTier1Slot(self: *TierCache, slot_id: usize) (Error || hip.Error)!usize {
        if (self.slots[slot_id].location == .tier1) {
            self.touch_clock += 1;
            self.slots[slot_id].last_touch = self.touch_clock;
            return self.slots[slot_id].tier1_idx;
        }

        // Check for a free Tier 1 slot first
        for (self.tier1_owner, 0..) |owner, idx| {
            if (owner == null) {
                self.tier1_owner[idx] = slot_id;
                self.slots[slot_id].tier1_idx = idx;
                self.touch_clock += 1;
                self.slots[slot_id].last_touch = self.touch_clock;
                return idx;
            }
        }

        // Tier 1 is full -> evict LRU resident slot to Tier 2 NVMe file
        if (self.spill_fd < 0) return Error.Tier2NotConfigured;

        var victim_t1_idx: usize = 0;
        var oldest_touch: u64 = std.math.maxInt(u64);
        for (self.tier1_owner, 0..) |owner_opt, idx| {
            const owner_slot = owner_opt.?;
            if (owner_slot == slot_id) continue;
            if (self.slots[owner_slot].last_touch < oldest_touch) {
                oldest_touch = self.slots[owner_slot].last_touch;
                victim_t1_idx = idx;
            }
        }

        const victim_slot = self.tier1_owner[victim_t1_idx].?;
        // Ensure any in-flight D2H into victim's pinned host buffer has completed before pwrite
        try self.hip_ctx.eventSynchronize(self.slots[victim_slot].event);

        const victim_ptr = self.tier1HostPtr(victim_t1_idx);
        const file_off = victim_slot * self.cfg.slot_bytes;
        try pwriteAll(self.spill_fd, victim_ptr, self.cfg.slot_bytes, file_off);

        self.slots[victim_slot].location = .tier2;
        self.slots[victim_slot].tier1_idx = std.math.maxInt(usize);
        self.stats.tier2_spills += 1;

        self.tier1_owner[victim_t1_idx] = slot_id;
        self.slots[slot_id].tier1_idx = victim_t1_idx;
        self.touch_clock += 1;
        self.slots[slot_id].last_touch = self.touch_clock;
        return victim_t1_idx;
    }

    /// Explicitly evict a Tier 1 slot to Tier 2 NVMe/SSD spill storage.
    pub fn spillSlotToTier2(self: *TierCache, slot_id: usize) (Error || hip.Error)!void {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;
        if (self.spill_fd < 0) return Error.Tier2NotConfigured;
        if (self.slots[slot_id].location != .tier1) return;

        try self.hip_ctx.eventSynchronize(self.slots[slot_id].event);
        const t1_idx = self.slots[slot_id].tier1_idx;
        const ptr = self.tier1HostPtr(t1_idx);
        try pwriteAll(self.spill_fd, ptr, self.cfg.slot_bytes, slot_id * self.cfg.slot_bytes);

        self.tier1_owner[t1_idx] = null;
        self.slots[slot_id].tier1_idx = std.math.maxInt(usize);
        self.slots[slot_id].location = .tier2;
        self.stats.tier2_spills += 1;
    }

    /// Asynchronously offload `gpu_src` (`slot_bytes`) produced on `compute_stream` into the cache
    /// (Tier 0 VRAM double-buffer -> Tier 1 Pinned DDR4 -> automatic Tier 2 NVMe spill if full).
    pub fn offloadAsync(
        self: *TierCache,
        slot_id: usize,
        gpu_src: ?*const anyopaque,
        compute_stream: hip.hipStream_t,
    ) (Error || hip.Error)!void {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;

        const t1_idx = try self.acquireTier1Slot(slot_id);
        const host_dst = self.tier1HostPtr(t1_idx);

        if (self.cfg.use_vram_staging) {
            const buf_idx = self.stage_cursor & 1;
            self.stage_cursor += 1;
            const stage_ptr = self.stage_vram[buf_idx].?;

            // Wait on compute_stream until prior D2H from this staging buffer finishes
            try self.hip_ctx.streamWaitEvent(compute_stream, self.stage_free_events[buf_idx], 0);
            // Fast VRAM-to-VRAM copy (~800 GB/s) on compute_stream frees gpu_src immediately!
            try self.hip_ctx.memcpyAsync(stage_ptr, gpu_src, self.cfg.slot_bytes, .DeviceToDevice, compute_stream);
            try self.hip_ctx.eventRecord(self.stage_ready_events[buf_idx], compute_stream);

            // Async PCIe D2H on dedicated copy_stream overlaps with subsequent compute kernels
            try self.hip_ctx.streamWaitEvent(self.copy_stream, self.stage_ready_events[buf_idx], 0);
            try self.hip_ctx.memcpyAsync(@ptrCast(host_dst), stage_ptr, self.cfg.slot_bytes, .DeviceToHost, self.copy_stream);
            try self.hip_ctx.eventRecord(self.stage_free_events[buf_idx], self.copy_stream);
            try self.hip_ctx.eventRecord(self.slots[slot_id].event, self.copy_stream);
        } else {
            try self.hip_ctx.eventRecord(self.handoff_event, compute_stream);
            try self.hip_ctx.streamWaitEvent(self.copy_stream, self.handoff_event, 0);
            try self.hip_ctx.memcpyAsync(@ptrCast(host_dst), gpu_src, self.cfg.slot_bytes, .DeviceToHost, self.copy_stream);
            try self.hip_ctx.eventRecord(self.slots[slot_id].event, self.copy_stream);
        }

        self.slots[slot_id].location = .tier1;
        self.stats.bytes_offloaded += self.cfg.slot_bytes;
    }

    /// Asynchronously prefetch `slot_id` into `gpu_dst` on `copy_stream` (reloading from Tier 2
    /// NVMe into Tier 1 pinned RAM first if spilled). Call `waitReady(slot_id, compute_stream)`
    /// before consuming `gpu_dst` on `compute_stream`.
    pub fn prefetchAsync(
        self: *TierCache,
        slot_id: usize,
        gpu_dst: ?*anyopaque,
        compute_stream: hip.hipStream_t,
    ) (Error || hip.Error)!void {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;
        const loc = self.slots[slot_id].location;
        if (loc == .empty) return Error.SlotNotPopulated;

        var t1_idx: usize = undefined;
        if (loc == .tier2) {
            if (self.spill_fd < 0) return Error.Tier2NotConfigured;
            t1_idx = try self.acquireTier1Slot(slot_id);
            const host_ptr = self.tier1HostPtr(t1_idx);
            try preadAll(self.spill_fd, host_ptr, self.cfg.slot_bytes, slot_id * self.cfg.slot_bytes);
            self.slots[slot_id].location = .tier1;
            self.stats.tier2_reloads += 1;
        } else {
            t1_idx = self.slots[slot_id].tier1_idx;
            self.touch_clock += 1;
            self.slots[slot_id].last_touch = self.touch_clock;
        }

        const host_src = self.tier1HostPtr(t1_idx);

        // Wait on copy_stream until compute_stream is done with previous contents of gpu_dst
        try self.hip_ctx.eventRecord(self.handoff_event, compute_stream);
        try self.hip_ctx.streamWaitEvent(self.copy_stream, self.handoff_event, 0);

        // Async PCIe H2D directly into gpu_dst on copy_stream
        try self.hip_ctx.memcpyAsync(gpu_dst, @ptrCast(host_src), self.cfg.slot_bytes, .HostToDevice, self.copy_stream);
        try self.hip_ctx.eventRecord(self.slots[slot_id].event, self.copy_stream);

        self.stats.bytes_prefetched += self.cfg.slot_bytes;
    }

    /// GPU-side synchronization: makes `compute_stream` wait until `slot_id`'s async transfer completes.
    pub fn waitReady(self: *const TierCache, slot_id: usize, compute_stream: hip.hipStream_t) (Error || hip.Error)!void {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;
        try self.hip_ctx.streamWaitEvent(compute_stream, self.slots[slot_id].event, 0);
    }

    /// Host-side synchronization for `slot_id`'s latest transfer.
    pub fn waitHost(self: *const TierCache, slot_id: usize) (Error || hip.Error)!void {
        if (slot_id >= self.cfg.num_slots) return Error.InvalidSlotId;
        try self.hip_ctx.eventSynchronize(self.slots[slot_id].event);
    }

    /// Synchronize the entire background `copy_stream` on the host.
    pub fn syncCopyStream(self: *const TierCache) hip.Error!void {
        try self.hip_ctx.streamSynchronize(self.copy_stream);
    }
};
