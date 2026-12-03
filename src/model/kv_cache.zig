const std = @import("std");
const rocm = @import("rocm");
const config = @import("config.zig");

pub const KvSlot = struct {
    physical_layer: u32,
    is_local: bool,
    capacity: u32,
    num_kv_heads: u32,
    head_dim: u32,
    /// GPU BF16 `[capacity, num_kv_heads, head_dim]` (null when global slot is offloaded to pinned Host DDR4)
    k_gpu: ?*anyopaque = null,
    /// GPU BF16 `[capacity, num_kv_heads, head_dim]` (null when global slot is offloaded to pinned Host DDR4)
    v_gpu: ?*anyopaque = null,
    /// Pinned Host DDR4 BF16 `[capacity, num_kv_heads, head_dim]` (used for 128K+ global offload)
    k_host: ?*anyopaque = null,
    /// Pinned Host DDR4 BF16 `[capacity, num_kv_heads, head_dim]` (used for 128K+ global offload)
    v_host: ?*anyopaque = null,
    bytes_per_side: usize = 0,
};

pub const ConvSlot = struct {
    /// Causal ShortConv ring/history states in GPU FP32 for `K_conv - 1` taps (default 3 taps):
    /// k_state: `[num_kv_heads * head_dim, K_conv - 1]`
    /// v_state: `[num_kv_heads * head_dim, K_conv - 1]`
    /// attn_state: `[hidden_size, K_conv - 1]`
    /// mlp_state: `[hidden_size, K_conv - 1]`
    k_state: ?*anyopaque = null,
    v_state: ?*anyopaque = null,
    attn_state: ?*anyopaque = null,
    mlp_state: ?*anyopaque = null,
    kv_state_bytes: usize = 0,
    hidden_state_bytes: usize = 0,
};

/// Snapshot of the prefix SConv states (tiny: ~1.8–5.5 MiB total) so repeated GRPO/ELM rollouts
/// sharing a soft prompt + question prefix can rewind `seq_len = prefix_len` in microseconds!
pub const PrefixSnapshot = struct {
    prefix_len: u32 = 0,
    /// Host copy of all per-visit SConv states at `prefix_len`.
    conv_backup: []u8 = &.{},
    /// GPU copy of all per-visit SConv states at `prefix_len` (~5.5 MiB, zero-PCIe D2D rewind).
    conv_backup_gpu: ?*anyopaque = null,
    conv_backup_gpu_bytes: usize = 0,
    gpu_valid: bool = false,
    valid: bool = false,
};

/// Hybrid 64K KV Cache + Per-Visit ShortConv State for Inkling-2-Mini & TML-d24-varloop-research.
///
/// Sizing at 64K (`max_seq = 65536`, `W = 1024`, `H_kv = 8`, `D_h = 128`, BF16):
/// - Stock 3-pass (`loop_share_cache = false`): 8 global (2.00 GiB) + 40 SWA (160 MiB) = **2.16 GiB**
/// - Varloop shared-KV (`loop_share_cache = true`): 4 global (1.00 GiB) + 20 SWA (80 MiB) = **1.078 GiB**
/// - SConv states: ALWAYS per-visit (`numLayerVisits`), ~1.83–5.48 MiB total!
pub const HybridKvCache = struct {
    allocator: std.mem.Allocator,
    hip_ctx: *const rocm.Hip,
    cfg: config.ModelConfig,
    max_seq_len: u32,
    active_passes: u32,
    loop_share_cache: bool,
    seq_len: u32 = 0,
    pinned_prefix_len: u32 = 0,

    kv_slots: []KvSlot,
    conv_slots: []ConvSlot,
    total_vram_bytes: usize = 0,
    total_host_bytes: usize = 0,
    prefix_snapshot: PrefixSnapshot = .{},

    /// Pinned-DDR4 double-buffered GPU staging for 128K+ exact non-shared Global KV caches
    /// (keeps peak server VRAM < 21.4 GiB on 24 GiB RX 7900 XTX with 100% async H2D overlap!).
    host_offload_global: bool = false,
    num_stage_bufs: u32 = 0,
    stage_k: [2]?*anyopaque = .{ null, null },
    stage_v: [2]?*anyopaque = .{ null, null },
    stage_bytes_per_side: usize = 0,
    copy_stream: rocm.hip.hipStream_t = null,
    stage_ready: [2]rocm.hip.hipEvent_t = .{ null, null },
    stage_done: [2]rocm.hip.hipEvent_t = .{ null, null },
    stage_done_recorded: [2]bool = .{ false, false },
    stage_loaded_slot: [2]i32 = .{ -1, -1 },
    stage_loaded_len: [2]u32 = .{ 0, 0 },
    global_visit_order: [32]u32 = @splat(0),
    num_global_visits: u32 = 0,
    cur_global_cursor: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        cfg: config.ModelConfig,
        max_seq_len: u32,
        active_passes: ?u32,
        share_override: ?bool,
    ) !HybridKvCache {
        return initWithPinned(allocator, hip_ctx, cfg, max_seq_len, active_passes, share_override, 0);
    }

    pub fn initWithPinned(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        cfg: config.ModelConfig,
        max_seq_len: u32,
        active_passes: ?u32,
        share_override: ?bool,
        pinned_prefix_len: u32,
    ) !HybridKvCache {
        const passes = cfg.loop_config.clampPasses(active_passes);
        const share = share_override orelse cfg.loop_config.loop_share_cache;
        const n_visits = cfg.numLayerVisits(passes);
        const n_kv_slots = cfg.kvCacheLayerCount(passes, share);
        const swa_cap_target: u32 = cfg.sliding_window_size +| pinned_prefix_len;

        const kv_slots = try allocator.alloc(KvSlot, n_kv_slots);
        @memset(kv_slots, .{
            .physical_layer = 0,
            .is_local = false,
            .capacity = 0,
            .num_kv_heads = 0,
            .head_dim = 0,
        });

        const conv_slots = allocator.alloc(ConvSlot, n_visits) catch |err| {
            allocator.free(kv_slots);
            return err;
        };
        @memset(conv_slots, .{});

        var self = HybridKvCache{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .max_seq_len = max_seq_len,
            .active_passes = passes,
            .loop_share_cache = share,
            .pinned_prefix_len = pinned_prefix_len,
            .kv_slots = kv_slots,
            .conv_slots = conv_slots,
        };
        errdefer self.deinit();

        // Decide whether Global KV slots should use Pinned-DDR4 + Double-Buffered GPU Staging
        // (keeps exact BF16 8-slot non-shared 128K+ KV comfortably below 22.0 GiB total server VRAM,
        // and gracefully falls back to host offload when desktop GPU apps reduce free VRAM headroom).
        var total_global_kv_bytes: usize = 0;
        var total_local_kv_bytes: usize = 0;
        var max_global_side_bytes: usize = 0;
        var si0: u32 = 0;
        while (si0 < n_kv_slots) : (si0 += 1) {
            const phys_layer = physicalLayerForVisit(cfg, si0);
            const is_loc = cfg.isLocalLayer(phys_layer);
            const cap0 = if (is_loc) @min(max_seq_len, swa_cap_target) else max_seq_len;
            const side = @as(usize, cap0) * @as(usize, cfg.numKvHeads(phys_layer)) * @as(usize, cfg.headDim(phys_layer)) * @sizeOf(u16);
            if (!is_loc) {
                total_global_kv_bytes += 2 * side;
                if (side > max_global_side_bytes) max_global_side_bytes = side;
            } else {
                total_local_kv_bytes += 2 * side;
            }
        }
        const GLOBAL_VRAM_BUDGET: usize = 1600 * 1024 * 1024; // 1.56 GiB -> auto-offload above ~48K non-shared / ~96K shared
        const VRAM_SAFETY_MARGIN: usize = 512 * 1024 * 1024; // keep >= 512 MiB headroom for DSpark/desktop/ROCm
        const low_vram_offload = blk: {
            if (max_global_side_bytes == 0 or total_global_kv_bytes <= 4 * max_global_side_bytes) break :blk false;
            const mi = hip_ctx.memGetInfo() catch break :blk false;
            break :blk mi.free < total_global_kv_bytes + total_local_kv_bytes + VRAM_SAFETY_MARGIN;
        };
        if ((total_global_kv_bytes > GLOBAL_VRAM_BUDGET or low_vram_offload) and max_global_side_bytes > 0) {
            self.host_offload_global = true;
            self.stage_bytes_per_side = @max(max_global_side_bytes, 256);
            // 2 double-buffered staging slots when 2*(K+V) <= 1.25 GiB (128K = 1.00 GiB -> 2 slots!); else 1 slot (256K = 1.00 GiB!)
            self.num_stage_bufs = if (4 * self.stage_bytes_per_side <= 1344 * 1024 * 1024) 2 else 1;
            self.copy_stream = try hip_ctx.streamCreate(rocm.hip.hipStreamNonBlocking);
            for (0..self.num_stage_bufs) |b| {
                self.stage_k[b] = try hip_ctx.malloc(self.stage_bytes_per_side);
                self.stage_v[b] = try hip_ctx.malloc(self.stage_bytes_per_side);
                self.stage_ready[b] = try hip_ctx.eventCreate(rocm.hip.hipEventDisableTiming);
                self.stage_done[b] = try hip_ctx.eventCreate(rocm.hip.hipEventDisableTiming);
                self.total_vram_bytes += 2 * self.stage_bytes_per_side;
            }
            // Precompute exact chronological global KV slot visit order: Prelude -> Core passes -> Coda
            var gv: u32 = 0;
            const cs = cfg.loop_config.core_start;
            const ce = cfg.loop_config.core_end;
            var l: u32 = 0;
            while (l < cs) : (l += 1) {
                if (!cfg.isLocalLayer(l) and gv < self.global_visit_order.len) {
                    self.global_visit_order[gv] = cfg.kvCacheLayerId(l, 0, share);
                    gv += 1;
                }
            }
            var p: u32 = 0;
            while (p < passes) : (p += 1) {
                l = cs;
                while (l < ce) : (l += 1) {
                    if (!cfg.isLocalLayer(l) and gv < self.global_visit_order.len) {
                        self.global_visit_order[gv] = cfg.kvCacheLayerId(l, p, share);
                        gv += 1;
                    }
                }
            }
            l = ce;
            while (l < cfg.num_hidden_layers) : (l += 1) {
                if (!cfg.isLocalLayer(l) and gv < self.global_visit_order.len) {
                    self.global_visit_order[gv] = cfg.kvCacheLayerId(l, passes - 1, share);
                    gv += 1;
                }
            }
            self.num_global_visits = gv;
        }

        // Map each KV slot back to its physical layer so capacity (global vs SWA) is exact.
        // Local SWA slots allocate `min(max_seq_len, sliding_window_size + pinned_prefix_len)` so
        // pinned soft-prompt rows `[0..pinned_prefix_len)` preserve the full `sliding_window_size`
        // ring buffer without shrinking the local attention window.
        var slot_idx: u32 = 0;
        while (slot_idx < n_kv_slots) : (slot_idx += 1) {
            const phys_layer = physicalLayerForVisit(cfg, slot_idx);
            const is_local = cfg.isLocalLayer(phys_layer);
            const cap = if (is_local) @min(max_seq_len, swa_cap_target) else max_seq_len;
            const n_kv = cfg.numKvHeads(phys_layer);
            const hd = cfg.headDim(phys_layer);
            const bytes = @as(usize, cap) * @as(usize, n_kv) * @as(usize, hd) * @sizeOf(u16);

            if (!is_local and self.host_offload_global) {
                const alloc_b = @max(bytes, 256);
                self.kv_slots[slot_idx] = .{
                    .physical_layer = phys_layer,
                    .is_local = false,
                    .capacity = cap,
                    .num_kv_heads = n_kv,
                    .head_dim = hd,
                    .bytes_per_side = bytes,
                };
                self.kv_slots[slot_idx].k_host = try hip_ctx.hostMalloc(alloc_b, 0);
                self.kv_slots[slot_idx].v_host = try hip_ctx.hostMalloc(alloc_b, 0);
                self.total_host_bytes += 2 * alloc_b;
            } else {
                const alloc_b = @max(bytes, 256);
                self.kv_slots[slot_idx] = .{
                    .physical_layer = phys_layer,
                    .is_local = is_local,
                    .capacity = cap,
                    .num_kv_heads = n_kv,
                    .head_dim = hd,
                    .bytes_per_side = bytes,
                };
                const k_ptr = try hip_ctx.malloc(alloc_b);
                self.kv_slots[slot_idx].k_gpu = k_ptr;
                const v_ptr = try hip_ctx.malloc(alloc_b);
                self.kv_slots[slot_idx].v_gpu = v_ptr;
                try hip_ctx.memset(k_ptr, 0, alloc_b);
                try hip_ctx.memset(v_ptr, 0, alloc_b);
                self.total_vram_bytes += 2 * alloc_b;
            }
        }

        // Allocate SConv state slots (ALWAYS per-visit).
        const hist_taps: usize = if (cfg.sconv_kernel_size > 1) cfg.sconv_kernel_size - 1 else 1;
        var visit_idx: u32 = 0;
        while (visit_idx < n_visits) : (visit_idx += 1) {
            const phys_layer = physicalLayerForVisit(cfg, visit_idx);
            const kv_dim = @as(usize, cfg.numKvHeads(phys_layer)) * @as(usize, cfg.headDim(phys_layer));
            const kv_bytes = kv_dim * hist_taps * @sizeOf(f32);
            const h_bytes = @as(usize, cfg.hidden_size) * hist_taps * @sizeOf(f32);

            self.conv_slots[visit_idx].kv_state_bytes = kv_bytes;
            self.conv_slots[visit_idx].hidden_state_bytes = h_bytes;
            const ks = try hip_ctx.malloc(@max(kv_bytes, 256));
            self.conv_slots[visit_idx].k_state = ks;
            const vs = try hip_ctx.malloc(@max(kv_bytes, 256));
            self.conv_slots[visit_idx].v_state = vs;
            const as = try hip_ctx.malloc(@max(h_bytes, 256));
            self.conv_slots[visit_idx].attn_state = as;
            const ms = try hip_ctx.malloc(@max(h_bytes, 256));
            self.conv_slots[visit_idx].mlp_state = ms;
            try hip_ctx.memset(ks, 0, @max(kv_bytes, 256));
            try hip_ctx.memset(vs, 0, @max(kv_bytes, 256));
            try hip_ctx.memset(as, 0, @max(h_bytes, 256));
            try hip_ctx.memset(ms, 0, @max(h_bytes, 256));
            self.total_vram_bytes += 2 * @max(kv_bytes, 256) + 2 * @max(h_bytes, 256);
        }

        // `hipMemset` above runs on legacy stream 0, which does NOT synchronize with
        // `hipStreamNonBlocking` streams like `compute_stream`. Sync stream 0 before returning.
        try hip_ctx.streamSynchronize(null);

        return self;
    }

    pub fn deinit(self: *HybridKvCache) void {
        if (self.copy_stream != null) {
            self.hip_ctx.streamSynchronize(self.copy_stream) catch {};
            self.hip_ctx.streamDestroy(self.copy_stream) catch {};
        }
        for (0..2) |b| {
            if (self.stage_ready[b] != null) self.hip_ctx.eventDestroy(self.stage_ready[b]) catch {};
            if (self.stage_done[b] != null) self.hip_ctx.eventDestroy(self.stage_done[b]) catch {};
            if (self.stage_k[b]) |p| self.hip_ctx.free(p) catch {};
            if (self.stage_v[b]) |p| self.hip_ctx.free(p) catch {};
        }
        for (self.kv_slots) |s| {
            if (s.k_gpu) |p| self.hip_ctx.free(p) catch {};
            if (s.v_gpu) |p| self.hip_ctx.free(p) catch {};
            if (s.k_host) |p| self.hip_ctx.hostFree(p) catch {};
            if (s.v_host) |p| self.hip_ctx.hostFree(p) catch {};
        }
        for (self.conv_slots) |c| {
            if (c.k_state) |p| self.hip_ctx.free(p) catch {};
            if (c.v_state) |p| self.hip_ctx.free(p) catch {};
            if (c.attn_state) |p| self.hip_ctx.free(p) catch {};
            if (c.mlp_state) |p| self.hip_ctx.free(p) catch {};
        }
        if (self.prefix_snapshot.conv_backup.len > 0) {
            self.allocator.free(self.prefix_snapshot.conv_backup);
        }
        if (self.prefix_snapshot.conv_backup_gpu) |p| {
            self.hip_ctx.free(p) catch {};
        }
        self.allocator.free(self.kv_slots);
        self.allocator.free(self.conv_slots);
    }

    pub fn physicalLayerForVisit(cfg: config.ModelConfig, visit_idx: u32) u32 {
        if (visit_idx < cfg.num_hidden_layers) return visit_idx;
        const core_len = cfg.loop_config.coreLayerCount();
        if (core_len == 0) return visit_idx % cfg.num_hidden_layers;
        const rel = (visit_idx - cfg.num_hidden_layers) % core_len;
        return cfg.loop_config.core_start + rel;
    }

    /// Returns the KV cache slot for `(physical_layer, pass_idx)`, honoring `loop_share_cache`.
    pub fn kvSlot(self: *const HybridKvCache, physical_layer: u32, pass_idx: u32) *const KvSlot {
        const id = self.cfg.kvCacheLayerId(physical_layer, pass_idx, self.loop_share_cache);
        return &self.kv_slots[id];
    }

    /// Returns the per-visit ShortConv slot for `(physical_layer, pass_idx)`.
    pub fn convSlot(self: *const HybridKvCache, physical_layer: u32, pass_idx: u32) *const ConvSlot {
        const id = self.cfg.convLayerId(physical_layer, pass_idx);
        return &self.conv_slots[id];
    }

    pub const TokenKvPtrs = struct {
        k: ?*anyopaque,
        v: ?*anyopaque,
    };

    /// Returns direct GPU destination pointers for a single token at logical position `pos`,
    /// allowing fused T=1 decode kernels to write K/V directly into the cache without D2D memcpy.
    pub fn tokenSlotPtrs(
        self: *const HybridKvCache,
        physical_layer: u32,
        pass_idx: u32,
        pos: u32,
    ) !TokenKvPtrs {
        const slot = self.kvSlot(physical_layer, pass_idx);
        const token_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
        const dst_idx: usize = if (!slot.is_local) blk: {
            if (pos + 1 > slot.capacity) return error.KvCacheOverflow;
            break :blk pos;
        } else blk: {
            const pin = @min(self.pinned_prefix_len, slot.capacity);
            const ring_cap = slot.capacity - pin;
            break :blk if (pos < pin or ring_cap == 0)
                pos % slot.capacity
            else
                pin + ((pos - pin) % ring_cap);
        };
        const dst_off = dst_idx * token_bytes;
        return .{
            .k = rocm.hip.ptrAdd(slot.k_gpu, dst_off),
            .v = rocm.hip.ptrAdd(slot.v_gpu, dst_off),
        };
    }

    /// Clear cache length and zero SConv history states for a new sequence.
    pub fn reset(self: *HybridKvCache, stream: rocm.hip.hipStream_t) !void {
        self.seq_len = 0;
        self.stage_loaded_slot = .{ -1, -1 };
        self.stage_loaded_len = .{ 0, 0 };
        self.cur_global_cursor = 0;
        for (self.conv_slots) |c| {
            try self.hip_ctx.memsetAsync(c.k_state, 0, @max(c.kv_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.v_state, 0, @max(c.kv_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.attn_state, 0, @max(c.hidden_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.mlp_state, 0, @max(c.hidden_state_bytes, 256), stream);
        }
    }

    pub const StagedGlobalSlot = struct {
        k_gpu: *anyopaque,
        v_gpu: *anyopaque,
        buf_idx: usize,
        is_staged: bool,
    };

    /// Begin a forward step (`pos_offset` past tokens already in KV): kick off async H2D prefetch
    /// of the first global layer's past KV into staging buffer 0 while Prelude SWA layers run!
    pub fn beginStepPrefetch(self: *HybridKvCache, pos_offset: u32, compute_stream: rocm.hip.hipStream_t) !void {
        if (!self.host_offload_global) return;
        self.cur_global_cursor = 0;
        if (pos_offset == 0 or self.num_global_visits == 0) return;

        // Ensure all prior D2H writes on `compute_stream` completed before `copy_stream` reads host KV.
        try self.hip_ctx.eventRecord(self.stage_done[0], compute_stream);
        self.stage_done_recorded[0] = true;
        try self.hip_ctx.streamWaitEvent(self.copy_stream, self.stage_done[0], 0);

        const slot0_id = self.global_visit_order[0];
        const s0 = &self.kv_slots[slot0_id];
        const tok_bytes: usize = @as(usize, s0.num_kv_heads) * @as(usize, s0.head_dim) * @sizeOf(u16);
        const past_bytes = @as(usize, @min(pos_offset, s0.capacity)) * tok_bytes;
        if (past_bytes > 0) {
            try self.hip_ctx.memcpyAsync(self.stage_k[0], s0.k_host, past_bytes, .HostToDevice, self.copy_stream);
            try self.hip_ctx.memcpyAsync(self.stage_v[0], s0.v_host, past_bytes, .HostToDevice, self.copy_stream);
        }
        try self.hip_ctx.eventRecord(self.stage_ready[0], self.copy_stream);
        self.stage_loaded_slot[0] = @intCast(slot0_id);
        self.stage_loaded_len[0] = pos_offset;
    }

    /// Acquire GPU pointers for a global KV slot with `[0 .. valid_past_tokens)` ready on GPU.
    /// When `host_offload_global == false`, returns the permanent VRAM pointers in O(1).
    pub fn acquireGlobalSlot(
        self: *HybridKvCache,
        physical_layer: u32,
        pass_idx: u32,
        valid_past_tokens: u32,
        compute_stream: rocm.hip.hipStream_t,
    ) !StagedGlobalSlot {
        const slot_id = self.cfg.kvCacheLayerId(physical_layer, pass_idx, self.loop_share_cache);
        const slot = &self.kv_slots[slot_id];
        if (!self.host_offload_global or slot.is_local) {
            return .{ .k_gpu = slot.k_gpu.?, .v_gpu = slot.v_gpu.?, .buf_idx = 0, .is_staged = false };
        }
        const buf: usize = @intCast(self.cur_global_cursor & (self.num_stage_bufs - 1));
        if (valid_past_tokens > 0) {
            if (self.stage_loaded_slot[buf] == @as(i32, @intCast(slot_id)) and self.stage_loaded_len[buf] == valid_past_tokens) {
                try self.hip_ctx.streamWaitEvent(compute_stream, self.stage_ready[buf], 0);
            } else {
                const tok_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
                const past_bytes = @as(usize, @min(valid_past_tokens, slot.capacity)) * tok_bytes;
                if (past_bytes > 0) {
                    try self.hip_ctx.memcpyAsync(self.stage_k[buf], slot.k_host, past_bytes, .HostToDevice, compute_stream);
                    try self.hip_ctx.memcpyAsync(self.stage_v[buf], slot.v_host, past_bytes, .HostToDevice, compute_stream);
                }
                self.stage_loaded_slot[buf] = @intCast(slot_id);
                self.stage_loaded_len[buf] = valid_past_tokens;
            }
        }
        return .{ .k_gpu = self.stage_k[buf].?, .v_gpu = self.stage_v[buf].?, .buf_idx = buf, .is_staged = true };
    }

    /// Write new global KV tokens `[start_pos .. start_pos + num_new_tokens)` to BOTH the active GPU
    /// staging slot (for immediate attention) and pinned Host DDR4 (for persistence across steps).
    pub fn writeGlobalStagedRange(
        self: *HybridKvCache,
        staged: StagedGlobalSlot,
        physical_layer: u32,
        pass_idx: u32,
        start_pos: u32,
        num_new_tokens: u32,
        k_src_gpu: ?*const anyopaque,
        v_src_gpu: ?*const anyopaque,
        readonly_cache: bool,
        compute_stream: rocm.hip.hipStream_t,
    ) !void {
        if (readonly_cache or num_new_tokens == 0) return;
        const slot = self.kvSlot(physical_layer, pass_idx);
        if (start_pos + num_new_tokens > slot.capacity) return error.KvCacheOverflow;
        const tok_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
        const dst_off = @as(usize, start_pos) * tok_bytes;
        const copy_bytes = @as(usize, num_new_tokens) * tok_bytes;
        try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(staged.k_gpu, dst_off), k_src_gpu, copy_bytes, .DeviceToDevice, compute_stream);
        try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(staged.v_gpu, dst_off), v_src_gpu, copy_bytes, .DeviceToDevice, compute_stream);
        if (staged.is_staged and slot.k_host != null) {
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.k_host, dst_off), k_src_gpu, copy_bytes, .DeviceToHost, compute_stream);
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.v_host, dst_off), v_src_gpu, copy_bytes, .DeviceToHost, compute_stream);
            self.stage_loaded_len[staged.buf_idx] = start_pos + num_new_tokens;
        }
    }

    /// Release the current global staging slot and asynchronously prefetch the NEXT global visit
    /// into the alternate staging buffer while the next 5 SWA+MoE layers execute on GPU!
    pub fn releaseGlobalSlotAndPrefetchNext(
        self: *HybridKvCache,
        staged: StagedGlobalSlot,
        valid_past_tokens: u32,
        compute_stream: rocm.hip.hipStream_t,
    ) !void {
        if (!staged.is_staged) return;
        const cur_slot_id = self.stage_loaded_slot[staged.buf_idx];
        try self.hip_ctx.eventRecord(self.stage_done[staged.buf_idx], compute_stream);
        self.stage_done_recorded[staged.buf_idx] = true;
        self.cur_global_cursor += 1;

        if (self.num_stage_bufs >= 2 and valid_past_tokens > 0 and self.cur_global_cursor < self.num_global_visits) {
            const next_slot_id = self.global_visit_order[self.cur_global_cursor];
            if (@as(i32, @intCast(next_slot_id)) != cur_slot_id) {
                const next_buf: usize = @intCast(self.cur_global_cursor & 1);
                if (self.stage_done_recorded[next_buf]) {
                    try self.hip_ctx.streamWaitEvent(self.copy_stream, self.stage_done[next_buf], 0);
                }
                const ns = &self.kv_slots[next_slot_id];
                const tok_bytes: usize = @as(usize, ns.num_kv_heads) * @as(usize, ns.head_dim) * @sizeOf(u16);
                const past_bytes = @as(usize, @min(valid_past_tokens, ns.capacity)) * tok_bytes;
                if (past_bytes > 0) {
                    try self.hip_ctx.memcpyAsync(self.stage_k[next_buf], ns.k_host, past_bytes, .HostToDevice, self.copy_stream);
                    try self.hip_ctx.memcpyAsync(self.stage_v[next_buf], ns.v_host, past_bytes, .HostToDevice, self.copy_stream);
                }
                try self.hip_ctx.eventRecord(self.stage_ready[next_buf], self.copy_stream);
                self.stage_loaded_slot[next_buf] = @intCast(next_slot_id);
                self.stage_loaded_len[next_buf] = valid_past_tokens;
            }
        }
    }

    /// Write `num_new_tokens` of K and V (BF16 `[num_new_tokens, H_kv, D_h]`) at logical positions
    /// `[start_pos .. start_pos + num_new_tokens)`. When `readonly_cache == true` (LoopCD-Logits
    /// amateur coda pass), this is a strict no-op so the expert KV cache is never corrupted!
    pub fn writeKvRange(
        self: *HybridKvCache,
        physical_layer: u32,
        pass_idx: u32,
        start_pos: u32,
        num_new_tokens: u32,
        k_src_gpu: ?*const anyopaque,
        v_src_gpu: ?*const anyopaque,
        readonly_cache: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        if (readonly_cache or num_new_tokens == 0) return;
        const slot = self.kvSlot(physical_layer, pass_idx);
        const token_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);

        if (!slot.is_local) {
            if (start_pos + num_new_tokens > slot.capacity) return error.KvCacheOverflow;
            const dst_off = @as(usize, start_pos) * token_bytes;
            const copy_bytes = @as(usize, num_new_tokens) * token_bytes;
            if (self.host_offload_global and slot.k_host != null) {
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.k_host, dst_off), k_src_gpu, copy_bytes, .DeviceToHost, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.v_host, dst_off), v_src_gpu, copy_bytes, .DeviceToHost, stream);
            } else {
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.k_gpu, dst_off), k_src_gpu, copy_bytes, .DeviceToDevice, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.v_gpu, dst_off), v_src_gpu, copy_bytes, .DeviceToDevice, stream);
            }
        } else {
            // SWA ring buffer (preserving pinned prefix `[0 .. pinned_prefix_len)` if enabled).
            // Use contiguous wrap-around D2D memcpys (at most 3 launches instead of `num_new_tokens` launches!).
            const pin = @min(self.pinned_prefix_len, slot.capacity);
            const ring_cap = slot.capacity - pin;
            var src_off_tok: u32 = 0;
            var cur_pos: u32 = start_pos;
            var rem: u32 = num_new_tokens;

            // 1. Pinned prefix portion [start_pos .. pin)
            if (cur_pos < pin and rem > 0) {
                const n_pin = @min(rem, pin - cur_pos);
                const bytes = @as(usize, n_pin) * token_bytes;
                const dst_off = @as(usize, cur_pos) * token_bytes;
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.k_gpu, dst_off), k_src_gpu, bytes, .DeviceToDevice, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.v_gpu, dst_off), v_src_gpu, bytes, .DeviceToDevice, stream);
                src_off_tok += n_pin;
                cur_pos += n_pin;
                rem -= n_pin;
            }

            // 2. Ring buffer portion (only the final `min(rem, ring_cap)` tokens survive in the ring!)
            if (rem > 0) {
                if (ring_cap == 0) {
                    const keep = @min(rem, slot.capacity);
                    src_off_tok += rem - keep;
                    cur_pos += rem - keep;
                    rem = keep;
                    while (rem > 0) {
                        const dst_idx = cur_pos % slot.capacity;
                        const run = @min(rem, slot.capacity - dst_idx);
                        const bytes = @as(usize, run) * token_bytes;
                        try self.hip_ctx.memcpyAsync(
                            rocm.hip.ptrAdd(slot.k_gpu, @as(usize, dst_idx) * token_bytes),
                            rocm.hip.constPtrAdd(k_src_gpu, @as(usize, src_off_tok) * token_bytes),
                            bytes,
                            .DeviceToDevice,
                            stream,
                        );
                        try self.hip_ctx.memcpyAsync(
                            rocm.hip.ptrAdd(slot.v_gpu, @as(usize, dst_idx) * token_bytes),
                            rocm.hip.constPtrAdd(v_src_gpu, @as(usize, src_off_tok) * token_bytes),
                            bytes,
                            .DeviceToDevice,
                            stream,
                        );
                        src_off_tok += run;
                        cur_pos += run;
                        rem -= run;
                    }
                } else {
                    if (rem > ring_cap) {
                        const skip = rem - ring_cap;
                        src_off_tok += skip;
                        cur_pos += skip;
                        rem = ring_cap;
                    }
                    while (rem > 0) {
                        const ring_idx = (cur_pos - pin) % ring_cap;
                        const run = @min(rem, ring_cap - ring_idx);
                        const dst_idx = pin + ring_idx;
                        const bytes = @as(usize, run) * token_bytes;
                        try self.hip_ctx.memcpyAsync(
                            rocm.hip.ptrAdd(slot.k_gpu, @as(usize, dst_idx) * token_bytes),
                            rocm.hip.constPtrAdd(k_src_gpu, @as(usize, src_off_tok) * token_bytes),
                            bytes,
                            .DeviceToDevice,
                            stream,
                        );
                        try self.hip_ctx.memcpyAsync(
                            rocm.hip.ptrAdd(slot.v_gpu, @as(usize, dst_idx) * token_bytes),
                            rocm.hip.constPtrAdd(v_src_gpu, @as(usize, src_off_tok) * token_bytes),
                            bytes,
                            .DeviceToDevice,
                            stream,
                        );
                        src_off_tok += run;
                        cur_pos += run;
                        rem -= run;
                    }
                }
            }
        }
    }

    pub const SwaHaloInfo = struct {
        pin_copy: u32,
        halo_len: u32,
    };

    /// Extract the exact legal past SWA KV context before `pos_offset` (pinned prefix +
    /// chronological sliding-window halo `[max(pin_copy, pos_offset - (swa_win - 1)) .. pos_offset)`)
    /// into contiguous GPU buffers `dst_k`, `dst_v` so chunked prefill can attend cleanly
    /// BEFORE committing new tokens into the SWA ring buffer.
    pub fn readSwaHaloToContiguous(
        self: *const HybridKvCache,
        physical_layer: u32,
        pass_idx: u32,
        pos_offset: u32,
        swa_win: u32,
        dst_k: *anyopaque,
        dst_v: *anyopaque,
        stream: rocm.hip.hipStream_t,
    ) !SwaHaloInfo {
        const slot = self.kvSlot(physical_layer, pass_idx);
        const token_bytes: usize = @as(usize, slot.num_kv_heads) * @as(usize, slot.head_dim) * @sizeOf(u16);
        const pin = @min(self.pinned_prefix_len, slot.capacity);
        const pin_copy = @min(pin, pos_offset);
        const ring_cap = slot.capacity - pin;

        if (pin_copy > 0) {
            const bytes = @as(usize, pin_copy) * token_bytes;
            try self.hip_ctx.memcpyAsync(dst_k, slot.k_gpu, bytes, .DeviceToDevice, stream);
            try self.hip_ctx.memcpyAsync(dst_v, slot.v_gpu, bytes, .DeviceToDevice, stream);
        }

        const max_halo: u32 = if (swa_win > 1) @min(swa_win - 1, ring_cap) else 0;
        const avail_ring: u32 = pos_offset - pin_copy;
        const halo_len: u32 = @min(avail_ring, max_halo);
        if (halo_len > 0 and ring_cap > 0) {
            var logical_pos: u32 = pos_offset - halo_len;
            var dst_tok: u32 = pin_copy;
            var rem: u32 = halo_len;
            while (rem > 0) {
                const ring_idx = (logical_pos - pin) % ring_cap;
                const run = @min(rem, ring_cap - ring_idx);
                const src_idx = pin + ring_idx;
                const bytes = @as(usize, run) * token_bytes;
                try self.hip_ctx.memcpyAsync(
                    rocm.hip.ptrAdd(dst_k, @as(usize, dst_tok) * token_bytes),
                    rocm.hip.constPtrAdd(slot.k_gpu, @as(usize, src_idx) * token_bytes),
                    bytes,
                    .DeviceToDevice,
                    stream,
                );
                try self.hip_ctx.memcpyAsync(
                    rocm.hip.ptrAdd(dst_v, @as(usize, dst_tok) * token_bytes),
                    rocm.hip.constPtrAdd(slot.v_gpu, @as(usize, src_idx) * token_bytes),
                    bytes,
                    .DeviceToDevice,
                    stream,
                );
                logical_pos += run;
                dst_tok += run;
                rem -= run;
            }
        }
        return .{ .pin_copy = pin_copy, .halo_len = halo_len };
    }

    /// Snapshot current `seq_len` and SConv states as a reusable soft-prompt prefix cache!
    pub fn savePrefixSnapshot(self: *HybridKvCache, stream: rocm.hip.hipStream_t) !void {
        var total_bytes: usize = 0;
        for (self.conv_slots) |c| {
            total_bytes += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes;
        }
        if (self.prefix_snapshot.conv_backup.len != total_bytes) {
            if (self.prefix_snapshot.conv_backup.len > 0) {
                self.allocator.free(self.prefix_snapshot.conv_backup);
            }
            self.prefix_snapshot.conv_backup = try self.allocator.alloc(u8, total_bytes);
        }
        var off: usize = 0;
        for (self.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(@ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.k_state, c.kv_state_bytes, .DeviceToHost, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.v_state, c.kv_state_bytes, .DeviceToHost, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.attn_state, c.hidden_state_bytes, .DeviceToHost, stream);
            off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(@ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.mlp_state, c.hidden_state_bytes, .DeviceToHost, stream);
            off += c.hidden_state_bytes;
        }
        try self.hip_ctx.streamSynchronize(stream);
        self.prefix_snapshot.prefix_len = self.seq_len;
        self.prefix_snapshot.valid = true;
    }

    /// Rewind KV cache back to the saved soft-prompt prefix snapshot (O(1) KV rewind + tiny SConv restore).
    pub fn restorePrefixSnapshot(self: *HybridKvCache, stream: rocm.hip.hipStream_t) !void {
        if (!self.prefix_snapshot.valid) return error.NoPrefixSnapshot;
        var off: usize = 0;
        for (self.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(c.k_state, @ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.kv_state_bytes, .HostToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(c.v_state, @ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.kv_state_bytes, .HostToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(c.attn_state, @ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.hidden_state_bytes, .HostToDevice, stream);
            off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(c.mlp_state, @ptrCast(self.prefix_snapshot.conv_backup.ptr + off), c.hidden_state_bytes, .HostToDevice, stream);
            off += c.hidden_state_bytes;
        }
        self.seq_len = self.prefix_snapshot.prefix_len;
    }

    /// Fast GPU-only snapshot of `seq_len` and SConv states (~5.5 MiB D2D, zero host sync!).
    pub fn savePrefixSnapshotGpu(self: *HybridKvCache, stream: rocm.hip.hipStream_t) !void {
        var total_bytes: usize = 0;
        for (self.conv_slots) |c| {
            total_bytes += 2 * c.kv_state_bytes + 2 * c.hidden_state_bytes;
        }
        if (self.prefix_snapshot.conv_backup_gpu_bytes != total_bytes or self.prefix_snapshot.conv_backup_gpu == null) {
            if (self.prefix_snapshot.conv_backup_gpu) |old| {
                self.hip_ctx.free(old) catch {};
            }
            self.prefix_snapshot.conv_backup_gpu = try self.hip_ctx.malloc(@max(total_bytes, 256));
            self.prefix_snapshot.conv_backup_gpu_bytes = total_bytes;
        }
        const dst_base = self.prefix_snapshot.conv_backup_gpu.?;
        var off: usize = 0;
        for (self.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst_base, off), c.k_state, c.kv_state_bytes, .DeviceToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst_base, off), c.v_state, c.kv_state_bytes, .DeviceToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst_base, off), c.attn_state, c.hidden_state_bytes, .DeviceToDevice, stream);
            off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst_base, off), c.mlp_state, c.hidden_state_bytes, .DeviceToDevice, stream);
            off += c.hidden_state_bytes;
        }
        self.prefix_snapshot.prefix_len = self.seq_len;
        self.prefix_snapshot.gpu_valid = true;
    }

    /// Fast GPU-only rewind of `seq_len` and SConv states (~5.5 MiB D2D, zero host sync!).
    pub fn restorePrefixSnapshotGpu(self: *HybridKvCache, stream: rocm.hip.hipStream_t) !void {
        if (!self.prefix_snapshot.gpu_valid or self.prefix_snapshot.conv_backup_gpu == null) return error.NoPrefixSnapshot;
        const src_base = self.prefix_snapshot.conv_backup_gpu.?;
        var off: usize = 0;
        for (self.conv_slots) |c| {
            try self.hip_ctx.memcpyAsync(c.k_state, rocm.hip.constPtrAdd(src_base, off), c.kv_state_bytes, .DeviceToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(c.v_state, rocm.hip.constPtrAdd(src_base, off), c.kv_state_bytes, .DeviceToDevice, stream);
            off += c.kv_state_bytes;
            try self.hip_ctx.memcpyAsync(c.attn_state, rocm.hip.constPtrAdd(src_base, off), c.hidden_state_bytes, .DeviceToDevice, stream);
            off += c.hidden_state_bytes;
            try self.hip_ctx.memcpyAsync(c.mlp_state, rocm.hip.constPtrAdd(src_base, off), c.hidden_state_bytes, .DeviceToDevice, stream);
            off += c.hidden_state_bytes;
        }
        self.seq_len = self.prefix_snapshot.prefix_len;
    }

    /// Static theoretical VRAM footprint calculator for 64K budgeting & verification.
    pub fn estimateVramBytes(cfg: config.ModelConfig, max_seq_len: u32, active_passes: ?u32, share_override: ?bool) usize {
        const passes = cfg.loop_config.clampPasses(active_passes);
        const share = share_override orelse cfg.loop_config.loop_share_cache;
        const n_kv_slots = cfg.kvCacheLayerCount(passes, share);
        const n_visits = cfg.numLayerVisits(passes);
        const hist_taps: usize = if (cfg.sconv_kernel_size > 1) cfg.sconv_kernel_size - 1 else 1;

        var total: usize = 0;
        var s: u32 = 0;
        while (s < n_kv_slots) : (s += 1) {
            const phys = physicalLayerForVisit(cfg, s);
            const cap = if (cfg.isLocalLayer(phys)) @min(max_seq_len, cfg.sliding_window_size) else max_seq_len;
            const kv_bytes = @as(usize, cap) * @as(usize, cfg.numKvHeads(phys)) * @as(usize, cfg.headDim(phys)) * @sizeOf(u16);
            total += 2 * kv_bytes;
        }
        var v: u32 = 0;
        while (v < n_visits) : (v += 1) {
            const phys = physicalLayerForVisit(cfg, v);
            const kv_dim = @as(usize, cfg.numKvHeads(phys)) * @as(usize, cfg.headDim(phys));
            total += 2 * kv_dim * hist_taps * @sizeOf(f32);
            total += 2 * @as(usize, cfg.hidden_size) * hist_taps * @sizeOf(f32);
        }
        return total;
    }
};


/// Lightweight per-sequence suffix KV + SConv state for lockstep batched GRPO decoding (`B <= 4`),
/// sharing the prompt prefix KV `[0..prefix_len)` directly from `HybridKvCache` (~46 MiB for B=4, suffix_cap=32).
pub const BatchDecodeState = struct {
    pub const BatchKvSlot = struct {
        k_suffix: ?*anyopaque = null,
        v_suffix: ?*anyopaque = null,
        bytes_per_side: usize = 0,
    };

    pub const BatchConvSlot = struct {
        k_state: ?*anyopaque = null,
        v_state: ?*anyopaque = null,
        attn_state: ?*anyopaque = null,
        mlp_state: ?*anyopaque = null,
        kv_state_bytes_per_seq: usize = 0,
        hidden_state_bytes_per_seq: usize = 0,
    };

    allocator: std.mem.Allocator,
    hip_ctx: *const rocm.Hip,
    cfg: config.ModelConfig,
    batch_cap: u32,
    suffix_cap: u32,
    active_passes: u32,
    loop_share_cache: bool,
    kv_slots: []BatchKvSlot,
    conv_slots: []BatchConvSlot,
    total_vram_bytes: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        cfg: config.ModelConfig,
        batch_cap: u32,
        suffix_cap: u32,
        active_passes: u32,
        loop_share_cache: bool,
    ) !BatchDecodeState {
        const n_visits = cfg.numLayerVisits(active_passes);
        const n_kv_slots = cfg.kvCacheLayerCount(active_passes, loop_share_cache);

        const kv_slots = try allocator.alloc(BatchKvSlot, n_kv_slots);
        @memset(kv_slots, .{});

        const conv_slots = allocator.alloc(BatchConvSlot, n_visits) catch |err| {
            allocator.free(kv_slots);
            return err;
        };
        @memset(conv_slots, .{});

        var self = BatchDecodeState{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .batch_cap = batch_cap,
            .suffix_cap = suffix_cap,
            .active_passes = active_passes,
            .loop_share_cache = loop_share_cache,
            .kv_slots = kv_slots,
            .conv_slots = conv_slots,
        };
        errdefer self.deinit();

        var slot_idx: u32 = 0;
        while (slot_idx < n_kv_slots) : (slot_idx += 1) {
            const phys_layer = HybridKvCache.physicalLayerForVisit(cfg, slot_idx);
            const n_kv = cfg.numKvHeads(phys_layer);
            const hd = cfg.headDim(phys_layer);
            const bytes = @as(usize, batch_cap) * @as(usize, suffix_cap) * @as(usize, n_kv) * @as(usize, hd) * @sizeOf(u16);
            self.kv_slots[slot_idx].bytes_per_side = bytes;
            self.kv_slots[slot_idx].k_suffix = try hip_ctx.malloc(@max(bytes, 256));
            self.kv_slots[slot_idx].v_suffix = try hip_ctx.malloc(@max(bytes, 256));
            self.total_vram_bytes += 2 * @max(bytes, 256);
        }

        const hist_taps: usize = if (cfg.sconv_kernel_size > 1) cfg.sconv_kernel_size - 1 else 1;
        var visit_idx: u32 = 0;
        while (visit_idx < n_visits) : (visit_idx += 1) {
            const phys_layer = HybridKvCache.physicalLayerForVisit(cfg, visit_idx);
            const kv_dim = @as(usize, cfg.numKvHeads(phys_layer)) * @as(usize, cfg.headDim(phys_layer));
            const kv_bytes_1 = kv_dim * hist_taps * @sizeOf(f32);
            const h_bytes_1 = @as(usize, cfg.hidden_size) * hist_taps * @sizeOf(f32);
            const kv_bytes = @as(usize, batch_cap) * kv_bytes_1;
            const h_bytes = @as(usize, batch_cap) * h_bytes_1;

            self.conv_slots[visit_idx].kv_state_bytes_per_seq = kv_bytes_1;
            self.conv_slots[visit_idx].hidden_state_bytes_per_seq = h_bytes_1;
            self.conv_slots[visit_idx].k_state = try hip_ctx.malloc(@max(kv_bytes, 256));
            self.conv_slots[visit_idx].v_state = try hip_ctx.malloc(@max(kv_bytes, 256));
            self.conv_slots[visit_idx].attn_state = try hip_ctx.malloc(@max(h_bytes, 256));
            self.conv_slots[visit_idx].mlp_state = try hip_ctx.malloc(@max(h_bytes, 256));
            self.total_vram_bytes += 2 * @max(kv_bytes, 256) + 2 * @max(h_bytes, 256);
        }

        return self;
    }

    pub fn deinit(self: *BatchDecodeState) void {
        for (self.kv_slots) |s| {
            if (s.k_suffix) |p| self.hip_ctx.free(p) catch {};
            if (s.v_suffix) |p| self.hip_ctx.free(p) catch {};
        }
        for (self.conv_slots) |c| {
            if (c.k_state) |p| self.hip_ctx.free(p) catch {};
            if (c.v_state) |p| self.hip_ctx.free(p) catch {};
            if (c.attn_state) |p| self.hip_ctx.free(p) catch {};
            if (c.mlp_state) |p| self.hip_ctx.free(p) catch {};
        }
        self.allocator.free(self.kv_slots);
        self.allocator.free(self.conv_slots);
    }

    pub fn kvSlot(self: *const BatchDecodeState, physical_layer: u32, pass_idx: u32) *const BatchKvSlot {
        const id = self.cfg.kvCacheLayerId(physical_layer, pass_idx, self.loop_share_cache);
        return &self.kv_slots[id];
    }

    pub fn convSlot(self: *const BatchDecodeState, physical_layer: u32, pass_idx: u32) *const BatchConvSlot {
        const id = self.cfg.convLayerId(physical_layer, pass_idx);
        return &self.conv_slots[id];
    }

    /// Replicate the prefix SConv states from `kv` to sequences `0..B-1` on GPU (zero host sync).
    pub fn copyPrefixConvFrom(self: *const BatchDecodeState, kv: *const HybridKvCache, B: u32, stream: rocm.hip.hipStream_t) !void {
        for (self.conv_slots, 0..) |dst, v| {
            const src = kv.conv_slots[v];
            var b: u32 = 0;
            while (b < B) : (b += 1) {
                const kv_off = @as(usize, b) * dst.kv_state_bytes_per_seq;
                const h_off = @as(usize, b) * dst.hidden_state_bytes_per_seq;
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst.k_state, kv_off), src.k_state, dst.kv_state_bytes_per_seq, .DeviceToDevice, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst.v_state, kv_off), src.v_state, dst.kv_state_bytes_per_seq, .DeviceToDevice, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst.attn_state, h_off), src.attn_state, dst.hidden_state_bytes_per_seq, .DeviceToDevice, stream);
                try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(dst.mlp_state, h_off), src.mlp_state, dst.hidden_state_bytes_per_seq, .DeviceToDevice, stream);
            }
        }
    }

    pub fn computeHash(self: *const BatchDecodeState) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const mix = struct {
            inline fn f(acc: u64, val: u64) u64 {
                return (acc ^ val) *% 0x100000001b3;
            }
        }.f;
        h = mix(h, self.batch_cap);
        h = mix(h, self.suffix_cap);
        for (self.kv_slots) |s| {
            h = mix(h, @intFromPtr(s.k_suffix));
            h = mix(h, @intFromPtr(s.v_suffix));
        }
        for (self.conv_slots) |c| {
            h = mix(h, @intFromPtr(c.k_state));
            h = mix(h, @intFromPtr(c.v_state));
            h = mix(h, @intFromPtr(c.attn_state));
            h = mix(h, @intFromPtr(c.mlp_state));
        }
        return h;
    }
};
