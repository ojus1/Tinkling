const std = @import("std");
const Allocator = std.mem.Allocator;
const rocm = @import("rocm");
const hip = rocm.hip;
const kv_mod = @import("kv_cache.zig");
const HybridKvCache = kv_mod.HybridKvCache;

extern "c" fn close(fd: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn pwrite(fd: c_int, buf: *const anyopaque, count: usize, offset: i64) isize;
extern "c" fn unlink(path: [*:0]const u8) c_int;
extern "c" fn mkdir(path: [*:0]const u8, mode: std.c.mode_t) c_int;

/// 3-Tier Multi-Turn Inference Prefix KV + ShortConv Cache (VRAM ↔ Pinned DDR4 ↔ NVMe/SSD).
///
/// - **Tier 0 (Live VRAM)**: Zero-copy fast path when the active `HybridKvCache` already holds an
///   exact prefix of the incoming prompt (common case for consecutive turns of an agentic loop).
/// - **Tier 1 (Pinned DDR4 Host RAM)**: Page-locked (`hipHostMalloc`) LRU pool holding packed
///   Global KV + SWA ring KV + ShortConv snapshots for concurrent/branching sessions (~39 MiB / 1K tok).
/// - **Tier 2 (NVMe/SSD Spill)**: Optional file-backed spill directory (`pread`/`pwrite`) that
///   automatically absorbs LRU evictions from Tier 1 while keeping tiny token metadata in RAM.
pub const PrefixKvCache = struct {
    pub const Config = struct {
        /// Max pinned DDR4 bytes for Tier-1 host snapshots (0 disables Tier-1/Tier-2 offload).
        max_tier1_bytes: usize = 512 * 1024 * 1024,
        /// Max number of cached prefix entries (Tier 1 + Tier 2 combined).
        max_entries: usize = 64,
        /// Optional Tier-2 NVMe/SSD directory for spilled prefix snapshots.
        spill_dir: ?[]const u8 = null,
        /// Minimum prefix length (in tokens) worth snapshotting to Tier 1.
        min_prefix_tokens: u32 = 16,
    };

    pub const MatchKey = struct {
        passes: u32,
        loop_share_cache: bool,
        pinned_prefix_len: u32,
        soft_prompt_hash: u64,
    };

    pub const Tier = enum {
        miss,
        tier0_vram,
        tier1_ddr4,
        tier2_ssd,
    };

    pub const LookupResult = struct {
        tier: Tier = .miss,
        hit_tokens: u32 = 0,
        entry_idx: ?usize = null,
    };

    pub const Stats = struct {
        tier0_hits: u64 = 0,
        tier1_hits: u64 = 0,
        tier2_hits: u64 = 0,
        misses: u64 = 0,
        bytes_saved_tier1: u64 = 0,
        bytes_restored_tier1: u64 = 0,
        tier2_spills: u64 = 0,
        tier2_reloads: u64 = 0,
    };

    const EntryLocation = enum(u8) {
        tier1_pinned = 1,
        tier2_disk = 2,
    };

    const KvSlotSpan = struct {
        slot_idx: u32,
        copy_bytes: usize, // bytes per K (and same per V)
    };

    const PinnedAlloc = struct {
        ptr: [*]u8,
        from_slab: bool,
        slab_off: usize,
    };

    const FreeSpan = struct {
        off: usize,
        len: usize,
    };

    const Entry = struct {
        id: u64,
        key: MatchKey,
        tokens: []u32,
        seq_len: u32,
        payload_bytes: usize,
        kv_spans: []KvSlotSpan,
        location: EntryLocation,
        /// Pinned host buffer (`hipHostMalloc` or slab slice) when `location == .tier1_pinned`, else null.
        pinned_ptr: ?[*]u8 = null,
        from_slab: bool = false,
        slab_off: usize = 0,
        /// HIP event tracking in-flight async D2H/H2D DMA touching `pinned_ptr`.
        sync_event: hip.hipEvent_t = null,
        io_pending: bool = false,
        /// Spill file path (NUL-terminated) when `location == .tier2_disk`, else null.
        spill_path: ?[:0]u8 = null,
        last_touch: u64,

        fn waitPending(self: *Entry, hip_ctx: *const hip.Hip) void {
            if (self.io_pending and self.sync_event != null) {
                hip_ctx.eventSynchronize(self.sync_event) catch {};
                self.io_pending = false;
            }
        }
    };

    allocator: Allocator,
    hip_ctx: *const hip.Hip,
    cfg: Config,
    spill_dir_owned: ?[]u8 = null,

    // Tier-0 live VRAM tracker (mirrors what is currently inside `engine.cached_kv`)
    tier0_valid: bool = false,
    tier0_key: MatchKey = .{ .passes = 0, .loop_share_cache = false, .pinned_prefix_len = 0, .soft_prompt_hash = 0 },
    tier0_tokens: std.ArrayList(u32) = .empty,

    // Tier-1 (Pinned DDR4) + Tier-2 (NVMe/SSD) snapshot table
    entries: std.ArrayList(Entry) = .empty,
    tier1_bytes_used: usize = 0,
    next_entry_id: u64 = 1,
    clock: u64 = 1,
    stats: Stats = .{},

    // Pre-allocated pinned DDR4 slab (eliminates 10-40ms `hipHostMalloc` stalls on hot path)
    slab_ptr: ?[*]u8 = null,
    slab_bytes: usize = 0,
    slab_free: std.ArrayList(FreeSpan) = .empty,

    // Dedicated SDMA async copy stream & pooled synchronization events
    copy_stream: hip.hipStream_t = null,
    handoff_events: [8]hip.hipEvent_t = @splat(null),
    handoff_cursor: u32 = 0,
    event_pool: std.ArrayList(hip.hipEvent_t) = .empty,
    last_copy_event: hip.hipEvent_t = null,
    last_conv_event: hip.hipEvent_t = null,
    last_copy_min_swa_cap: u32 = 0,
    conv_copy_pending: bool = false,

    pub fn init(allocator: Allocator, hip_ctx: *const hip.Hip, cfg: Config) !PrefixKvCache {
        const sd = if (cfg.spill_dir) |d| try allocator.dupe(u8, d) else null;

        var cache = PrefixKvCache{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .spill_dir_owned = sd,
        };
        errdefer cache.deinit();

        cache.copy_stream = hip_ctx.streamCreate(hip.hipStreamNonBlocking) catch null;
        cache.last_copy_event = hip_ctx.eventCreate(hip.hipEventDisableTiming) catch null;
        cache.last_conv_event = hip_ctx.eventCreate(hip.hipEventDisableTiming) catch null;
        for (&cache.handoff_events) |*ev| {
            ev.* = hip_ctx.eventCreate(hip.hipEventDisableTiming) catch null;
        }

        // Pre-allocate a single pinned DDR4 slab for real-checkpoint configs (>= 64 MiB)
        if (cfg.max_tier1_bytes >= 64 * 1024 * 1024) {
            if (hip_ctx.hostMalloc(cfg.max_tier1_bytes, hip.hipHostMallocDefault)) |raw| {
                cache.slab_ptr = @ptrCast(raw);
                cache.slab_bytes = cfg.max_tier1_bytes;
                try cache.slab_free.ensureTotalCapacity(allocator, @max(cfg.max_entries * 2 + 8, 128));
                cache.slab_free.appendAssumeCapacity(.{ .off = 0, .len = cfg.max_tier1_bytes });
            } else |_| {}
        }

        return cache;
    }

    pub fn setSpillDir(self: *PrefixKvCache, spill_dir: []const u8) !void {
        if (self.spill_dir_owned) |old| {
            self.allocator.free(old);
            self.spill_dir_owned = null;
        }
        self.spill_dir_owned = try self.allocator.dupe(u8, spill_dir);
        const dir_z = try std.fmt.allocPrintSentinel(self.allocator, "{s}", .{spill_dir}, 0);
        defer self.allocator.free(dir_z);
        _ = mkdir(dir_z.ptr, 0o755);
    }

    pub fn deinit(self: *PrefixKvCache) void {
        if (self.last_copy_event != null) {
            self.hip_ctx.eventSynchronize(self.last_copy_event) catch {};
        }
        for (self.entries.items) |*e| {
            self.deinitEntry(e, false);
        }
        self.entries.deinit(self.allocator);
        self.tier0_tokens.deinit(self.allocator);
        if (self.spill_dir_owned) |sd| self.allocator.free(sd);

        for (&self.handoff_events) |*ev| {
            if (ev.* != null) {
                self.hip_ctx.eventDestroy(ev.*) catch {};
                ev.* = null;
            }
        }
        for (self.event_pool.items) |ev| {
            if (ev != null) self.hip_ctx.eventDestroy(ev) catch {};
        }
        self.event_pool.deinit(self.allocator);
        if (self.last_copy_event != null) {
            self.hip_ctx.eventDestroy(self.last_copy_event) catch {};
            self.last_copy_event = null;
        }
        if (self.last_conv_event != null) {
            self.hip_ctx.eventDestroy(self.last_conv_event) catch {};
            self.last_conv_event = null;
        }
        if (self.copy_stream != null) {
            self.hip_ctx.streamDestroy(self.copy_stream) catch {};
            self.copy_stream = null;
        }
        self.slab_free.deinit(self.allocator);
        if (self.slab_ptr) |sp| {
            self.hip_ctx.hostFree(@ptrCast(sp)) catch {};
            self.slab_ptr = null;
        }
    }

    /// Invalidate Tier-0 VRAM tracking (e.g. when `cached_kv` is reallocated or reset externally).
    pub fn invalidateTier0(self: *PrefixKvCache) void {
        if (self.last_copy_event != null) {
            self.hip_ctx.eventSynchronize(self.last_copy_event) catch {};
        }
        self.conv_copy_pending = false;
        self.tier0_valid = false;
        self.tier0_tokens.clearRetainingCapacity();
    }

    /// Record the exact token sequence currently resident in Tier-0 VRAM (`cached_kv`).
    pub fn recordTier0(self: *PrefixKvCache, key: MatchKey, tokens: []const u32) !void {
        self.tier0_tokens.clearRetainingCapacity();
        try self.tier0_tokens.appendSlice(self.allocator, tokens);
        self.tier0_key = key;
        self.tier0_valid = true;
    }

    /// Find the longest reusable exact prefix (`< prompt_tokens.len`, leaving >= 1 suffix token
    /// to prefill for next-token logits) across Tier 0 (VRAM), Tier 1 (DDR4), and Tier 2 (SSD).
    pub fn findBestPrefix(
        self: *const PrefixKvCache,
        key: MatchKey,
        prompt_tokens: []const u32,
        kv_max_seq_len: u32,
    ) LookupResult {
        if (prompt_tokens.len <= 1) {
            if (self.last_copy_event != null) {
                self.hip_ctx.eventSynchronize(self.last_copy_event) catch {};
            }
            return .{};
        }
        const max_usable: usize = @min(prompt_tokens.len - 1, @as(usize, kv_max_seq_len));

        var best: LookupResult = .{};

        // 1. Check Tier-0 live VRAM exact prefix match (0 ms restore!)
        if (self.tier0_valid and keysEqual(self.tier0_key, key)) {
            const t0_len = self.tier0_tokens.items.len;
            if (t0_len > 0 and t0_len <= max_usable and std.mem.eql(u32, self.tier0_tokens.items, prompt_tokens[0..t0_len])) {
                best = .{
                    .tier = .tier0_vram,
                    .hit_tokens = @intCast(t0_len),
                    .entry_idx = null,
                };
            }
        }

        // 2. Check Tier-1 (Pinned DDR4) & Tier-2 (SSD) entries for an even longer exact prefix
        for (self.entries.items, 0..) |e, idx| {
            if (!keysEqual(e.key, key)) continue;
            const elen = e.tokens.len;
            if (elen == 0 or elen > max_usable) continue;
            if (elen <= best.hit_tokens) continue;
            if (std.mem.eql(u32, e.tokens, prompt_tokens[0..elen])) {
                best = .{
                    .tier = if (e.location == .tier1_pinned) .tier1_ddr4 else .tier2_ssd,
                    .hit_tokens = @intCast(elen),
                    .entry_idx = idx,
                };
            }
        }

        // Wait for any prior turn's background SDMA KV D2H before resetting or overwriting
        // `[0..tier0_len)`. On a Tier-0 VRAM hit well below SWA ring wrap, the upcoming prefill
        // only writes `[hit_tokens..prompt_tokens.len)` which is disjoint from `[0..hit_tokens)`
        // being read on `copy_stream` (and ShortConv D2H already ran in-order on `compute_stream`).
        const safe_tier0_overlap = (best.tier == .tier0_vram) and
            (self.last_copy_min_swa_cap > 0) and
            (prompt_tokens.len <= self.last_copy_min_swa_cap) and
            (self.last_copy_min_swa_cap - prompt_tokens.len >= 256);
        if (!safe_tier0_overlap and self.last_copy_event != null) {
            self.hip_ctx.eventSynchronize(self.last_copy_event) catch {};
        }
        return best;
    }

    /// Restore a matched prefix into `kv_cache` (no-op for Tier-0 VRAM; async H2D for Tier-1 DDR4;
    /// `pread` + promote + async H2D for Tier-2 SSD). Returns the number of cached tokens restored.
    pub fn restorePrefix(
        self: *PrefixKvCache,
        lookup: LookupResult,
        kv_cache: *HybridKvCache,
        stream: hip.hipStream_t,
    ) !u32 {
        switch (lookup.tier) {
            .miss => {
                self.conv_copy_pending = false;
                self.stats.misses += 1;
                return 0;
            },
            .tier0_vram => {
                // Non-blocking GPU-side barrier: ensures prior turn's async ShortConv D2H (~3.8 MiB on SDMA copy_stream)
                // completed before compute_stream overwrites conv_slots (0 CPU stall; typically already done during HTTP RTT!).
                if (self.conv_copy_pending and self.last_conv_event != null) {
                    try self.hip_ctx.streamWaitEvent(stream, self.last_conv_event, 0);
                    self.conv_copy_pending = false;
                }
                kv_cache.seq_len = lookup.hit_tokens;
                self.stats.tier0_hits += 1;
                return lookup.hit_tokens;
            },
            .tier1_ddr4, .tier2_ssd => {
                self.conv_copy_pending = false;
                var idx = lookup.entry_idx orelse return 0;
                if (idx >= self.entries.items.len) return 0;

                // Promote from Tier-2 SSD to Tier-1 pinned DDR4 if spilled
                if (self.entries.items[idx].location == .tier2_disk) {
                    idx = try self.promoteFromTier2(idx);
                    self.stats.tier2_hits += 1;
                } else {
                    self.stats.tier1_hits += 1;
                }

                var entry = &self.entries.items[idx];
                self.clock += 1;
                entry.last_touch = self.clock;
                const base = entry.pinned_ptr orelse return 0;

                // GPU-side ordering if prior async D2H into `entry.pinned_ptr` is still in flight
                if (entry.io_pending and entry.sync_event != null) {
                    try self.hip_ctx.streamWaitEvent(stream, entry.sync_event, 0);
                }

                var off: usize = 0;
                for (entry.kv_spans) |span| {
                    const slot = &kv_cache.kv_slots[span.slot_idx];
                    if (span.copy_bytes > 0) {
                        if (slot.k_gpu != null and slot.v_gpu != null) {
                            try self.hip_ctx.memcpyAsync(slot.k_gpu, @ptrCast(base + off), span.copy_bytes, .HostToDevice, stream);
                            off += span.copy_bytes;
                            try self.hip_ctx.memcpyAsync(slot.v_gpu, @ptrCast(base + off), span.copy_bytes, .HostToDevice, stream);
                            off += span.copy_bytes;
                        } else if (slot.k_host != null and slot.v_host != null) {
                            entry.waitPending(self.hip_ctx);
                            @memcpy(@as([*]u8, @ptrCast(slot.k_host.?))[0..span.copy_bytes], base[off .. off + span.copy_bytes]);
                            off += span.copy_bytes;
                            @memcpy(@as([*]u8, @ptrCast(slot.v_host.?))[0..span.copy_bytes], base[off .. off + span.copy_bytes]);
                            off += span.copy_bytes;
                        } else {
                            off += 2 * span.copy_bytes;
                        }
                    }
                }
                for (kv_cache.conv_slots) |c| {
                    try self.hip_ctx.memcpyAsync(c.k_state, @ptrCast(base + off), c.kv_state_bytes, .HostToDevice, stream);
                    off += c.kv_state_bytes;
                    try self.hip_ctx.memcpyAsync(c.v_state, @ptrCast(base + off), c.kv_state_bytes, .HostToDevice, stream);
                    off += c.kv_state_bytes;
                    try self.hip_ctx.memcpyAsync(c.attn_state, @ptrCast(base + off), c.hidden_state_bytes, .HostToDevice, stream);
                    off += c.hidden_state_bytes;
                    try self.hip_ctx.memcpyAsync(c.mlp_state, @ptrCast(base + off), c.hidden_state_bytes, .HostToDevice, stream);
                    off += c.hidden_state_bytes;
                }
                // Non-blocking: record event so eviction/demotion waits for H2D completion without stalling CPU!
                if (entry.sync_event == null) {
                    entry.sync_event = self.hip_ctx.eventCreate(hip.hipEventDisableTiming) catch null;
                }
                if (entry.sync_event != null) {
                    try self.hip_ctx.eventRecord(entry.sync_event, stream);
                    entry.io_pending = true;
                } else {
                    try self.hip_ctx.streamSynchronize(stream);
                }

                kv_cache.seq_len = entry.seq_len;
                self.stats.bytes_restored_tier1 += entry.payload_bytes;
                try self.recordTier0(entry.key, entry.tokens);
                return entry.seq_len;
            },
        }
    }

    /// Snapshot the current live `kv_cache` state (Global KV `[0..seq_len)` + SWA active ring +
    /// all ShortConv states) into Tier-1 pinned DDR4 (spilling LRU entries to Tier-2 SSD if needed).
    pub fn saveSnapshot(
        self: *PrefixKvCache,
        key: MatchKey,
        tokens: []const u32,
        kv_cache: *const HybridKvCache,
        stream: hip.hipStream_t,
    ) !void {
        if (self.cfg.max_tier1_bytes == 0 or tokens.len < self.cfg.min_prefix_tokens) return;
        if (tokens.len != kv_cache.seq_len) return;

        // Skip redundant pre-decode prompt-boundary Tier-1 snapshot before Token 0:
        // `inkling2.zig` calls `saveSnapshot` right after prefill (before `recordTier0`, stalling TTFT with
        // 192 compute-stream ShortConv D2H copies + 96 KV D2H submissions) and again right after
        // `recordTier0(key, full_seq)` at end-of-turn (zero TTFT cost!). Snapshotting only once Tier-0
        // matches `(key, tokens)` eliminates the pre-Token-0 DMA stall on both cold and cached TTFT
        // while keeping 100% of end-of-turn Tier-0/Tier-1/Tier-2 prefix caching intact.
        if (!self.tier0_valid or !keysEqual(self.tier0_key, key) or !std.mem.eql(u32, self.tier0_tokens.items, tokens)) {
            return;
        }

        // Deduplicate: if exact `(key, tokens)` already exists, just bump LRU timestamp
        for (self.entries.items) |*e| {
            if (keysEqual(e.key, key) and std.mem.eql(u32, e.tokens, tokens)) {
                self.clock += 1;
                e.last_touch = self.clock;
                return;
            }
        }

        // Compute packed KV + ShortConv byte size
        const kv_spans = try self.allocator.alloc(KvSlotSpan, kv_cache.kv_slots.len);
        errdefer self.allocator.free(kv_spans);

        var kv_total_bytes: usize = 0;
        for (kv_cache.kv_slots, 0..) |slot, si| {
            const tok_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
            // Global layers store exact [0..seq_len); SWA layers store [0..min(seq_len, capacity)) ring
            const rows: usize = @min(@as(usize, kv_cache.seq_len), @as(usize, slot.capacity));
            const cb = rows * tok_bytes;
            kv_spans[si] = .{ .slot_idx = @intCast(si), .copy_bytes = cb };
            kv_total_bytes += 2 * cb;
        }
        var conv_total_bytes: usize = 0;
        for (kv_cache.conv_slots) |c| {
            conv_total_bytes += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes;
        }
        const total_bytes = kv_total_bytes + conv_total_bytes;

        if (total_bytes == 0 or total_bytes > self.cfg.max_tier1_bytes) {
            self.allocator.free(kv_spans);
            return;
        }

        // Ensure room in Tier-1 DDR4 (spilling LRU to Tier-2 SSD if configured, else evicting)
        try self.ensureTier1Space(total_bytes);
        while (self.entries.items.len >= self.cfg.max_entries) {
            self.evictOldestEntry();
        }

        const tok_dup = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(tok_dup);

        const p_alloc = self.allocPinned(total_bytes) catch {
            self.allocator.free(tok_dup);
            self.allocator.free(kv_spans);
            return;
        };
        const base: [*]u8 = p_alloc.ptr;
        errdefer self.freePinned(base, total_bytes, p_alloc.from_slab, p_alloc.slab_off);

        const sync_ev: hip.hipEvent_t = self.acquireEvent();
        errdefer self.releaseEvent(sync_ev);

        try self.entries.ensureUnusedCapacity(self.allocator, 1);

        // Offload BOTH ShortConv (~3.8 MiB, 192 transfers) and bulk KV (~12-20 MiB, 96 transfers) D2H
        // onto dedicated SDMA `copy_stream` whenever SWA ring has headroom before wrapping, leaving
        // ZERO PCIe D2H copies on `compute_stream`! `last_conv_event` guards ShortConv via GPU-side
        // `streamWaitEvent` on subsequent Tier-0 hits while KV D2H overlaps with Turn-2 suffix prefill.
        var use_async_kv_stream = (self.copy_stream != null and self.last_copy_event != null and self.last_conv_event != null and sync_ev != null);
        var min_swa_cap: u32 = std.math.maxInt(u32);
        if (use_async_kv_stream) {
            for (kv_cache.kv_slots) |slot| {
                if (slot.is_local) {
                    if (slot.capacity < min_swa_cap) min_swa_cap = slot.capacity;
                    if (kv_cache.seq_len + 64 > slot.capacity) {
                        use_async_kv_stream = false;
                        break;
                    }
                }
            }
        }
        const hev = self.handoff_events[self.handoff_cursor & 7];
        if (hev == null) use_async_kv_stream = false;

        const kv_stream = if (use_async_kv_stream) blk: {
            self.handoff_cursor +%= 1;
            try self.hip_ctx.eventRecord(hev, stream);
            try self.hip_ctx.streamWaitEvent(self.copy_stream, hev, 0);
            break :blk self.copy_stream;
        } else stream;

        // 1. Copy tiny ShortConv states (~3.8 MiB) FIRST on `kv_stream` and signal `last_conv_event`
        var conv_off: usize = kv_total_bytes;
        for (kv_cache.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(@ptrCast(base + conv_off), c.k_state, c.kv_state_bytes, .DeviceToHost, kv_stream);
            conv_off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + conv_off), c.v_state, c.kv_state_bytes, .DeviceToHost, kv_stream);
            conv_off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + conv_off), c.attn_state, c.hidden_state_bytes, .DeviceToHost, kv_stream);
            conv_off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + conv_off), c.mlp_state, c.hidden_state_bytes, .DeviceToHost, kv_stream);
            conv_off += c.hidden_state_bytes;
        }
        if (use_async_kv_stream) {
            try self.hip_ctx.eventRecord(self.last_conv_event, kv_stream);
            self.conv_copy_pending = true;
        } else {
            self.conv_copy_pending = false;
        }

        // 2. Copy bulk KV tensors (~12-20 MiB) on `kv_stream` (overlaps with next turn's Tier-0 suffix prefill)
        var kv_off: usize = 0;
        for (kv_spans) |span| {
            const slot = &kv_cache.kv_slots[span.slot_idx];
            if (span.copy_bytes > 0) {
                try self.hip_ctx.memcpyAsync(@ptrCast(base + kv_off), slot.k_gpu, span.copy_bytes, .DeviceToHost, kv_stream);
                kv_off += span.copy_bytes;
                try self.hip_ctx.memcpyAsync(@ptrCast(base + kv_off), slot.v_gpu, span.copy_bytes, .DeviceToHost, kv_stream);
                kv_off += span.copy_bytes;
            }
        }

        var io_pending = false;
        if (sync_ev != null) {
            try self.hip_ctx.eventRecord(sync_ev, kv_stream);
            io_pending = true;
            if (use_async_kv_stream and self.last_copy_event != null) {
                try self.hip_ctx.eventRecord(self.last_copy_event, kv_stream);
                self.last_copy_min_swa_cap = min_swa_cap;
            }
        } else {
            try self.hip_ctx.streamSynchronize(stream);
        }

        self.clock += 1;
        const id = self.next_entry_id;
        self.next_entry_id += 1;

        self.entries.appendAssumeCapacity(.{
            .id = id,
            .key = key,
            .tokens = tok_dup,
            .seq_len = kv_cache.seq_len,
            .payload_bytes = total_bytes,
            .kv_spans = kv_spans,
            .location = .tier1_pinned,
            .pinned_ptr = base,
            .from_slab = p_alloc.from_slab,
            .slab_off = p_alloc.slab_off,
            .sync_event = sync_ev,
            .io_pending = io_pending,
            .last_touch = self.clock,
        });
        self.tier1_bytes_used += total_bytes;
        self.stats.bytes_saved_tier1 += total_bytes;
    }

    fn ensureTier1Space(self: *PrefixKvCache, needed: usize) !void {
        while (self.tier1_bytes_used + needed > self.cfg.max_tier1_bytes) {
            // Find LRU entry currently in Tier-1 pinned RAM
            var victim_idx: ?usize = null;
            var oldest_t: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |e, i| {
                if (e.location == .tier1_pinned and e.last_touch < oldest_t) {
                    oldest_t = e.last_touch;
                    victim_idx = i;
                }
            }
            const vi = victim_idx orelse break;
            if (self.spill_dir_owned != null) {
                self.demoteToTier2(vi) catch {
                    self.removeEntry(vi);
                };
            } else {
                self.removeEntry(vi);
            }
        }
    }

    fn demoteToTier2(self: *PrefixKvCache, idx: usize) !void {
        const dir = self.spill_dir_owned orelse return error.Tier2NotConfigured;
        var e = &self.entries.items[idx];
        if (e.location != .tier1_pinned or e.pinned_ptr == null) return;

        // Wait for any in-flight async D2H/H2D DMA before reading/freeing `pinned_ptr`
        e.waitPending(self.hip_ctx);

        const sp = try std.fmt.allocPrintSentinel(self.allocator, "{s}/kv_prefix_{d}.bin", .{ dir, e.id }, 0);
        errdefer self.allocator.free(sp);

        const fd = std.c.open(sp.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.Tier2IoError;
        defer _ = close(fd);

        var written: usize = 0;
        const src = e.pinned_ptr.?;
        while (written < e.payload_bytes) {
            const n = pwrite(fd, @ptrCast(src + written), e.payload_bytes - written, @intCast(written));
            if (n <= 0) {
                _ = unlink(sp.ptr);
                return error.Tier2IoError;
            }
            written += @intCast(n);
        }

        self.freePinned(src, e.payload_bytes, e.from_slab, e.slab_off);
        e.pinned_ptr = null;
        e.from_slab = false;
        e.slab_off = 0;
        e.spill_path = sp;
        e.location = .tier2_disk;
        self.tier1_bytes_used -= e.payload_bytes;
        self.stats.tier2_spills += 1;
    }

    fn promoteFromTier2(self: *PrefixKvCache, idx: usize) !usize {
        const target_id = self.entries.items[idx].id;
        const needed = self.entries.items[idx].payload_bytes;
        try self.ensureTier1Space(needed);
        const cur_idx: usize = blk: {
            for (self.entries.items, 0..) |item, i| {
                if (item.id == target_id) break :blk i;
            }
            return error.Tier2IoError;
        };
        var e = &self.entries.items[cur_idx];
        const sp = e.spill_path orelse return error.Tier2IoError;

        const p_alloc = try self.allocPinned(needed);
        const dst: [*]u8 = p_alloc.ptr;
        errdefer self.freePinned(dst, needed, p_alloc.from_slab, p_alloc.slab_off);

        const fd = std.c.open(sp.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.Tier2IoError;
        defer _ = close(fd);

        var done: usize = 0;
        while (done < needed) {
            const n = pread(fd, @ptrCast(dst + done), needed - done, @intCast(done));
            if (n <= 0) return error.Tier2IoError;
            done += @intCast(n);
        }

        _ = unlink(sp.ptr);
        self.allocator.free(sp);
        e.spill_path = null;
        e.pinned_ptr = dst;
        e.from_slab = p_alloc.from_slab;
        e.slab_off = p_alloc.slab_off;
        e.io_pending = false;
        e.location = .tier1_pinned;
        self.tier1_bytes_used += needed;
        self.stats.tier2_reloads += 1;
        return cur_idx;
    }

    fn evictOldestEntry(self: *PrefixKvCache) void {
        if (self.entries.items.len == 0) return;
        var oldest_i: usize = 0;
        var oldest_t: u64 = self.entries.items[0].last_touch;
        for (self.entries.items, 0..) |e, i| {
            if (e.last_touch < oldest_t) {
                oldest_t = e.last_touch;
                oldest_i = i;
            }
        }
        self.removeEntry(oldest_i);
    }

    fn removeEntry(self: *PrefixKvCache, idx: usize) void {
        var e = self.entries.swapRemove(idx);
        if (e.location == .tier1_pinned) {
            self.tier1_bytes_used -= e.payload_bytes;
        }
        self.deinitEntry(&e, true);
    }

    fn acquireEvent(self: *PrefixKvCache) hip.hipEvent_t {
        if (self.event_pool.items.len > 0) {
            return self.event_pool.pop().?;
        }
        return self.hip_ctx.eventCreate(hip.hipEventDisableTiming) catch null;
    }

    fn releaseEvent(self: *PrefixKvCache, ev: hip.hipEvent_t) void {
        if (ev == null) return;
        if (self.event_pool.items.len < 64) {
            self.event_pool.append(self.allocator, ev) catch {
                self.hip_ctx.eventDestroy(ev) catch {};
            };
        } else {
            self.hip_ctx.eventDestroy(ev) catch {};
        }
    }

    fn deinitEntry(self: *PrefixKvCache, e: *Entry, recycle_slab: bool) void {
        e.waitPending(self.hip_ctx);
        if (e.sync_event != null) {
            if (recycle_slab) {
                self.releaseEvent(e.sync_event);
            } else {
                self.hip_ctx.eventDestroy(e.sync_event) catch {};
            }
            e.sync_event = null;
        }
        self.allocator.free(e.tokens);
        self.allocator.free(e.kv_spans);
        if (e.pinned_ptr) |p| {
            if (recycle_slab) {
                self.freePinned(p, e.payload_bytes, e.from_slab, e.slab_off);
            } else if (!e.from_slab) {
                self.hip_ctx.hostFree(@ptrCast(p)) catch {};
            }
            e.pinned_ptr = null;
        }
        if (e.spill_path) |sp| {
            _ = unlink(sp.ptr);
            self.allocator.free(sp);
            e.spill_path = null;
        }
    }

    fn allocPinned(self: *PrefixKvCache, bytes: usize) !PinnedAlloc {
        const aligned = std.mem.alignForward(usize, bytes, 4096);
        if (self.slab_ptr) |sp| {
            for (self.slab_free.items, 0..) |*span, i| {
                if (span.len >= aligned) {
                    const off = span.off;
                    if (span.len == aligned) {
                        _ = self.slab_free.orderedRemove(i);
                    } else {
                        span.off += aligned;
                        span.len -= aligned;
                    }
                    return .{ .ptr = sp + off, .from_slab = true, .slab_off = off };
                }
            }
        }
        const raw = try self.hip_ctx.hostMalloc(bytes, hip.hipHostMallocDefault);
        return .{ .ptr = @ptrCast(raw), .from_slab = false, .slab_off = 0 };
    }

    fn freePinned(self: *PrefixKvCache, ptr: [*]u8, bytes: usize, from_slab: bool, slab_off: usize) void {
        if (!from_slab or self.slab_ptr == null) {
            self.hip_ctx.hostFree(@ptrCast(ptr)) catch {};
            return;
        }
        const aligned = std.mem.alignForward(usize, bytes, 4096);
        var pos: usize = 0;
        while (pos < self.slab_free.items.len and self.slab_free.items[pos].off < slab_off) : (pos += 1) {}
        self.slab_free.insert(self.allocator, pos, .{ .off = slab_off, .len = aligned }) catch return;

        // Coalesce with right neighbor
        if (pos + 1 < self.slab_free.items.len) {
            const cur = &self.slab_free.items[pos];
            const nxt = self.slab_free.items[pos + 1];
            if (cur.off + cur.len == nxt.off) {
                cur.len += nxt.len;
                _ = self.slab_free.orderedRemove(pos + 1);
            }
        }
        // Coalesce with left neighbor
        if (pos > 0) {
            const prev = &self.slab_free.items[pos - 1];
            const cur = self.slab_free.items[pos];
            if (prev.off + prev.len == cur.off) {
                prev.len += cur.len;
                _ = self.slab_free.orderedRemove(pos);
            }
        }
    }

    fn keysEqual(a: MatchKey, b: MatchKey) bool {
        return a.passes == b.passes and
            a.loop_share_cache == b.loop_share_cache and
            a.pinned_prefix_len == b.pinned_prefix_len and
            a.soft_prompt_hash == b.soft_prompt_hash;
    }
};
