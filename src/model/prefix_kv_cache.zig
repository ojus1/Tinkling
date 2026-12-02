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

    const Entry = struct {
        id: u64,
        key: MatchKey,
        tokens: []u32,
        seq_len: u32,
        payload_bytes: usize,
        kv_spans: []KvSlotSpan,
        location: EntryLocation,
        /// Pinned host buffer (`hipHostMalloc`) when `location == .tier1_pinned`, else null.
        pinned_ptr: ?[*]u8 = null,
        /// Spill file path (NUL-terminated) when `location == .tier2_disk`, else null.
        spill_path: ?[:0]u8 = null,
        last_touch: u64,

        fn deinit(self: *Entry, allocator: Allocator, hip_ctx: *const hip.Hip) void {
            allocator.free(self.tokens);
            allocator.free(self.kv_spans);
            if (self.pinned_ptr) |p| {
                hip_ctx.hostFree(@ptrCast(p)) catch {};
                self.pinned_ptr = null;
            }
            if (self.spill_path) |sp| {
                _ = unlink(sp.ptr);
                allocator.free(sp);
                self.spill_path = null;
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

    pub fn init(allocator: Allocator, hip_ctx: *const hip.Hip, cfg: Config) !PrefixKvCache {
        const sd = if (cfg.spill_dir) |d| try allocator.dupe(u8, d) else null;
        return .{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .spill_dir_owned = sd,
        };
    }

    pub fn setSpillDir(self: *PrefixKvCache, spill_dir: []const u8) !void {
        if (self.spill_dir_owned) |old| self.allocator.free(old);
        self.spill_dir_owned = try self.allocator.dupe(u8, spill_dir);
        const dir_z = try std.fmt.allocPrintSentinel(self.allocator, "{s}", .{spill_dir}, 0);
        defer self.allocator.free(dir_z);
        _ = mkdir(dir_z.ptr, 0o755);
    }

    pub fn deinit(self: *PrefixKvCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator, self.hip_ctx);
        self.entries.deinit(self.allocator);
        self.tier0_tokens.deinit(self.allocator);
        if (self.spill_dir_owned) |sd| self.allocator.free(sd);
    }

    /// Invalidate Tier-0 VRAM tracking (e.g. when `cached_kv` is reallocated or reset externally).
    pub fn invalidateTier0(self: *PrefixKvCache) void {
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
        if (prompt_tokens.len <= 1) return .{};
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
                self.stats.misses += 1;
                return 0;
            },
            .tier0_vram => {
                kv_cache.seq_len = lookup.hit_tokens;
                self.stats.tier0_hits += 1;
                return lookup.hit_tokens;
            },
            .tier1_ddr4, .tier2_ssd => {
                const idx = lookup.entry_idx orelse return 0;
                if (idx >= self.entries.items.len) return 0;

                // Promote from Tier-2 SSD to Tier-1 pinned DDR4 if spilled
                if (self.entries.items[idx].location == .tier2_disk) {
                    try self.promoteFromTier2(idx);
                    self.stats.tier2_hits += 1;
                } else {
                    self.stats.tier1_hits += 1;
                }

                var entry = &self.entries.items[idx];
                self.clock += 1;
                entry.last_touch = self.clock;
                const base = entry.pinned_ptr orelse return 0;

                var off: usize = 0;
                for (entry.kv_spans) |span| {
                    const slot = &kv_cache.kv_slots[span.slot_idx];
                    if (span.copy_bytes > 0) {
                        try self.hip_ctx.memcpyAsync(slot.k_gpu, @ptrCast(base + off), span.copy_bytes, .HostToDevice, stream);
                        off += span.copy_bytes;
                        try self.hip_ctx.memcpyAsync(slot.v_gpu, @ptrCast(base + off), span.copy_bytes, .HostToDevice, stream);
                        off += span.copy_bytes;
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
                try self.hip_ctx.streamSynchronize(stream);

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

        var total_bytes: usize = 0;
        for (kv_cache.kv_slots, 0..) |slot, si| {
            const tok_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
            // Global layers store exact [0..seq_len); SWA layers store [0..min(seq_len, capacity)) ring
            const rows: usize = @min(@as(usize, kv_cache.seq_len), @as(usize, slot.capacity));
            const cb = rows * tok_bytes;
            kv_spans[si] = .{ .slot_idx = @intCast(si), .copy_bytes = cb };
            total_bytes += 2 * cb;
        }
        for (kv_cache.conv_slots) |c| {
            total_bytes += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes;
        }

        if (total_bytes == 0 or total_bytes > self.cfg.max_tier1_bytes) {
            self.allocator.free(kv_spans);
            return;
        }

        // Ensure room in Tier-1 DDR4 (spilling LRU to Tier-2 SSD if configured, else evicting)
        try self.ensureTier1Space(total_bytes);
        while (self.entries.items.len >= self.cfg.max_entries) {
            self.evictOldestEntry();
        }

        const raw_ptr = self.hip_ctx.hostMalloc(total_bytes, hip.hipHostMallocDefault) catch {
            self.allocator.free(kv_spans);
            return;
        };
        const base: [*]u8 = @ptrCast(raw_ptr);
        errdefer self.hip_ctx.hostFree(raw_ptr) catch {};

        var off: usize = 0;
        for (kv_spans) |span| {
            const slot = &kv_cache.kv_slots[span.slot_idx];
            if (span.copy_bytes > 0) {
                try self.hip_ctx.memcpyAsync(@ptrCast(base + off), slot.k_gpu, span.copy_bytes, .DeviceToHost, stream);
                off += span.copy_bytes;
                try self.hip_ctx.memcpyAsync(@ptrCast(base + off), slot.v_gpu, span.copy_bytes, .DeviceToHost, stream);
                off += span.copy_bytes;
            }
        }
        for (kv_cache.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(@ptrCast(base + off), c.k_state, c.kv_state_bytes, .DeviceToHost, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + off), c.v_state, c.kv_state_bytes, .DeviceToHost, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + off), c.attn_state, c.hidden_state_bytes, .DeviceToHost, stream);
            off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(base + off), c.mlp_state, c.hidden_state_bytes, .DeviceToHost, stream);
            off += c.hidden_state_bytes;
        }
        try self.hip_ctx.streamSynchronize(stream);

        const tok_dup = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(tok_dup);

        self.clock += 1;
        const id = self.next_entry_id;
        self.next_entry_id += 1;

        try self.entries.append(self.allocator, .{
            .id = id,
            .key = key,
            .tokens = tok_dup,
            .seq_len = kv_cache.seq_len,
            .payload_bytes = total_bytes,
            .kv_spans = kv_spans,
            .location = .tier1_pinned,
            .pinned_ptr = base,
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

        self.hip_ctx.hostFree(@ptrCast(src)) catch {};
        e.pinned_ptr = null;
        e.spill_path = sp;
        e.location = .tier2_disk;
        self.tier1_bytes_used -= e.payload_bytes;
        self.stats.tier2_spills += 1;
    }

    fn promoteFromTier2(self: *PrefixKvCache, idx: usize) !void {
        const needed = self.entries.items[idx].payload_bytes;
        try self.ensureTier1Space(needed);
        var e = &self.entries.items[idx];
        const sp = e.spill_path orelse return error.Tier2IoError;

        const raw_ptr = try self.hip_ctx.hostMalloc(needed, hip.hipHostMallocDefault);
        const dst: [*]u8 = @ptrCast(raw_ptr);
        errdefer self.hip_ctx.hostFree(raw_ptr) catch {};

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
        e.location = .tier1_pinned;
        self.tier1_bytes_used += needed;
        self.stats.tier2_reloads += 1;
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
        e.deinit(self.allocator, self.hip_ctx);
    }

    fn keysEqual(a: MatchKey, b: MatchKey) bool {
        return a.passes == b.passes and
            a.loop_share_cache == b.loop_share_cache and
            a.pinned_prefix_len == b.pinned_prefix_len and
            a.soft_prompt_hash == b.soft_prompt_hash;
    }
};
