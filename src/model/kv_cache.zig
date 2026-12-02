const std = @import("std");
const rocm = @import("rocm");
const config = @import("config.zig");

pub const KvSlot = struct {
    physical_layer: u32,
    is_local: bool,
    capacity: u32,
    num_kv_heads: u32,
    head_dim: u32,
    /// GPU BF16 `[capacity, num_kv_heads, head_dim]`
    k_gpu: ?*anyopaque = null,
    /// GPU BF16 `[capacity, num_kv_heads, head_dim]`
    v_gpu: ?*anyopaque = null,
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
    prefix_snapshot: PrefixSnapshot = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        cfg: config.ModelConfig,
        max_seq_len: u32,
        active_passes: ?u32,
        share_override: ?bool,
    ) !HybridKvCache {
        const passes = cfg.loop_config.clampPasses(active_passes);
        const share = share_override orelse cfg.loop_config.loop_share_cache;
        const n_visits = cfg.numLayerVisits(passes);
        const n_kv_slots = cfg.kvCacheLayerCount(passes, share);

        const kv_slots = try allocator.alloc(KvSlot, n_kv_slots);
        errdefer allocator.free(kv_slots);
        @memset(kv_slots, .{
            .physical_layer = 0,
            .is_local = false,
            .capacity = 0,
            .num_kv_heads = 0,
            .head_dim = 0,
        });

        const conv_slots = try allocator.alloc(ConvSlot, n_visits);
        errdefer allocator.free(conv_slots);
        @memset(conv_slots, .{});

        var self = HybridKvCache{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .cfg = cfg,
            .max_seq_len = max_seq_len,
            .active_passes = passes,
            .loop_share_cache = share,
            .kv_slots = kv_slots,
            .conv_slots = conv_slots,
        };
        errdefer self.deinit();

        // Map each KV slot back to its physical layer so capacity (global vs SWA) is exact.
        var slot_idx: u32 = 0;
        while (slot_idx < n_kv_slots) : (slot_idx += 1) {
            const phys_layer = physicalLayerForVisit(cfg, slot_idx);
            const is_local = cfg.isLocalLayer(phys_layer);
            const cap = if (is_local) @min(max_seq_len, cfg.sliding_window_size) else max_seq_len;
            const n_kv = cfg.numKvHeads(phys_layer);
            const hd = cfg.headDim(phys_layer);
            const bytes = @as(usize, cap) * @as(usize, n_kv) * @as(usize, hd) * @sizeOf(u16);

            const k_ptr = try hip_ctx.malloc(@max(bytes, 256));
            errdefer hip_ctx.free(k_ptr) catch {};
            const v_ptr = try hip_ctx.malloc(@max(bytes, 256));
            errdefer hip_ctx.free(v_ptr) catch {};
            try hip_ctx.memset(k_ptr, 0, @max(bytes, 256));
            try hip_ctx.memset(v_ptr, 0, @max(bytes, 256));

            self.kv_slots[slot_idx] = .{
                .physical_layer = phys_layer,
                .is_local = is_local,
                .capacity = cap,
                .num_kv_heads = n_kv,
                .head_dim = hd,
                .k_gpu = k_ptr,
                .v_gpu = v_ptr,
                .bytes_per_side = bytes,
            };
            self.total_vram_bytes += 2 * @max(bytes, 256);
        }

        // Allocate SConv state slots (ALWAYS per-visit).
        const hist_taps: usize = if (cfg.sconv_kernel_size > 1) cfg.sconv_kernel_size - 1 else 1;
        var visit_idx: u32 = 0;
        while (visit_idx < n_visits) : (visit_idx += 1) {
            const phys_layer = physicalLayerForVisit(cfg, visit_idx);
            const kv_dim = @as(usize, cfg.numKvHeads(phys_layer)) * @as(usize, cfg.headDim(phys_layer));
            const kv_bytes = kv_dim * hist_taps * @sizeOf(f32);
            const h_bytes = @as(usize, cfg.hidden_size) * hist_taps * @sizeOf(f32);

            const ks = try hip_ctx.malloc(@max(kv_bytes, 256));
            const vs = try hip_ctx.malloc(@max(kv_bytes, 256));
            const as = try hip_ctx.malloc(@max(h_bytes, 256));
            const ms = try hip_ctx.malloc(@max(h_bytes, 256));
            try hip_ctx.memset(ks, 0, @max(kv_bytes, 256));
            try hip_ctx.memset(vs, 0, @max(kv_bytes, 256));
            try hip_ctx.memset(as, 0, @max(h_bytes, 256));
            try hip_ctx.memset(ms, 0, @max(h_bytes, 256));

            self.conv_slots[visit_idx] = .{
                .k_state = ks,
                .v_state = vs,
                .attn_state = as,
                .mlp_state = ms,
                .kv_state_bytes = kv_bytes,
                .hidden_state_bytes = h_bytes,
            };
            self.total_vram_bytes += 2 * @max(kv_bytes, 256) + 2 * @max(h_bytes, 256);
        }

        // `hipMemset` above runs on legacy stream 0, which does NOT synchronize with
        // `hipStreamNonBlocking` streams like `compute_stream`. Sync stream 0 before returning.
        try hip_ctx.streamSynchronize(null);

        return self;
    }

    pub fn deinit(self: *HybridKvCache) void {
        for (self.kv_slots) |s| {
            if (s.k_gpu) |p| self.hip_ctx.free(p) catch {};
            if (s.v_gpu) |p| self.hip_ctx.free(p) catch {};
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
        for (self.conv_slots) |c| {
            try self.hip_ctx.memsetAsync(c.k_state, 0, @max(c.kv_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.v_state, 0, @max(c.kv_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.attn_state, 0, @max(c.hidden_state_bytes, 256), stream);
            try self.hip_ctx.memsetAsync(c.mlp_state, 0, @max(c.hidden_state_bytes, 256), stream);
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
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.k_gpu, dst_off), k_src_gpu, copy_bytes, .DeviceToDevice, stream);
            try self.hip_ctx.memcpyAsync(rocm.hip.ptrAdd(slot.v_gpu, dst_off), v_src_gpu, copy_bytes, .DeviceToDevice, stream);
        } else {
            // SWA ring buffer (preserving pinned prefix `[0 .. pinned_prefix_len)` if enabled)
            const pin = @min(self.pinned_prefix_len, slot.capacity);
            const ring_cap = slot.capacity - pin;
            var t: u32 = 0;
            while (t < num_new_tokens) : (t += 1) {
                const abs_pos = start_pos + t;
                const dst_idx: usize = if (abs_pos < pin or ring_cap == 0)
                    abs_pos % slot.capacity
                else
                    pin + ((abs_pos - pin) % ring_cap);
                const src_off = @as(usize, t) * token_bytes;
                const dst_off = dst_idx * token_bytes;
                try self.hip_ctx.memcpyAsync(
                    rocm.hip.ptrAdd(slot.k_gpu, dst_off),
                    rocm.hip.constPtrAdd(k_src_gpu, src_off),
                    token_bytes,
                    .DeviceToDevice,
                    stream,
                );
                try self.hip_ctx.memcpyAsync(
                    rocm.hip.ptrAdd(slot.v_gpu, dst_off),
                    rocm.hip.constPtrAdd(v_src_gpu, src_off),
                    token_bytes,
                    .DeviceToDevice,
                    stream,
                );
            }
        }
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
        errdefer allocator.free(kv_slots);
        @memset(kv_slots, .{});

        const conv_slots = try allocator.alloc(BatchConvSlot, n_visits);
        errdefer allocator.free(conv_slots);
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
            const k_ptr = try hip_ctx.malloc(@max(bytes, 256));
            errdefer hip_ctx.free(k_ptr) catch {};
            const v_ptr = try hip_ctx.malloc(@max(bytes, 256));
            errdefer hip_ctx.free(v_ptr) catch {};
            self.kv_slots[slot_idx] = .{
                .k_suffix = k_ptr,
                .v_suffix = v_ptr,
                .bytes_per_side = bytes,
            };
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

            const ks = try hip_ctx.malloc(@max(kv_bytes, 256));
            const vs = try hip_ctx.malloc(@max(kv_bytes, 256));
            const as = try hip_ctx.malloc(@max(h_bytes, 256));
            const ms = try hip_ctx.malloc(@max(h_bytes, 256));

            self.conv_slots[visit_idx] = .{
                .k_state = ks,
                .v_state = vs,
                .attn_state = as,
                .mlp_state = ms,
                .kv_state_bytes_per_seq = kv_bytes_1,
                .hidden_state_bytes_per_seq = h_bytes_1,
            };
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
