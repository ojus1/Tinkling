const std = @import("std");
const rocm = @import("rocm");
const hetero = @import("hetero");
const config = @import("config.zig");

/// GPU-resident Unified Soft-Prompt adapter state (supports ELM K=20 & CSPD K=256+ with AdamW or Muon).
pub const SoftPromptState = struct {
    allocator: std.mem.Allocator,
    hip_ctx: *const rocm.Hip,
    id: []u8,
    cfg: config.SoftPromptConfig,
    num_tokens: u32,
    hidden_size: u32,
    step: u32 = 0,

    /// GPU FP32 `[K, D]` trainable soft-prompt parameters `P`.
    params_f32: ?*anyopaque = null,
    /// GPU FP32 `[K, D]` accumulated gradient `dP`.
    grad_f32: ?*anyopaque = null,
    /// GPU FP32 `[K, D]` first moment (AdamW `m`) or momentum buffer (Muon `B`).
    opt_m_f32: ?*anyopaque = null,
    /// GPU FP32 `[K, D]` second moment (AdamW `v`).
    opt_v_f32: ?*anyopaque = null,
    /// Host mirror `[K, D]` kept updated on upload/download for fast CPU embed packing & ELM pool storage.
    host_params_f32: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        hip_ctx: *const rocm.Hip,
        id: []const u8,
        cfg: config.SoftPromptConfig,
        hidden_size: u32,
    ) !SoftPromptState {
        const k: usize = cfg.num_tokens;
        const d: usize = hidden_size;
        const elems = k * d;
        const bytes = @max(elems * @sizeOf(f32), 256);

        const id_copy = try allocator.dupe(u8, id);
        errdefer allocator.free(id_copy);

        const host_p = try allocator.alloc(f32, elems);
        errdefer allocator.free(host_p);
        @memset(host_p, 0.0);

        const p_gpu = try hip_ctx.malloc(bytes);
        errdefer hip_ctx.free(p_gpu) catch {};
        const g_gpu = try hip_ctx.malloc(bytes);
        errdefer hip_ctx.free(g_gpu) catch {};
        const m_gpu = try hip_ctx.malloc(bytes);
        errdefer hip_ctx.free(m_gpu) catch {};
        const v_gpu = try hip_ctx.malloc(bytes);
        errdefer hip_ctx.free(v_gpu) catch {};

        try hip_ctx.memset(p_gpu, 0, bytes);
        try hip_ctx.memset(g_gpu, 0, bytes);
        try hip_ctx.memset(m_gpu, 0, bytes);
        try hip_ctx.memset(v_gpu, 0, bytes);
        // `hipMemset` runs on the legacy default stream (0), which does NOT order against
        // `hipStreamNonBlocking` streams like `compute_stream`. Synchronize stream 0 before
        // returning so subsequent async H2D uploads never race with zero-initialization.
        try hip_ctx.streamSynchronize(null);

        return .{
            .allocator = allocator,
            .hip_ctx = hip_ctx,
            .id = id_copy,
            .cfg = cfg,
            .num_tokens = cfg.num_tokens,
            .hidden_size = hidden_size,
            .step = 0,
            .params_f32 = p_gpu,
            .grad_f32 = g_gpu,
            .opt_m_f32 = m_gpu,
            .opt_v_f32 = v_gpu,
            .host_params_f32 = host_p,
        };
    }

    pub fn deinit(self: *SoftPromptState) void {
        if (self.params_f32) |p| self.hip_ctx.free(p) catch {};
        if (self.grad_f32) |p| self.hip_ctx.free(p) catch {};
        if (self.opt_m_f32) |p| self.hip_ctx.free(p) catch {};
        if (self.opt_v_f32) |p| self.hip_ctx.free(p) catch {};
        self.allocator.free(self.host_params_f32);
        self.allocator.free(self.id);
    }

    pub fn numElements(self: *const SoftPromptState) usize {
        return @as(usize, self.num_tokens) * @as(usize, self.hidden_size);
    }

    pub fn byteLen(self: *const SoftPromptState) usize {
        return self.numElements() * @sizeOf(f32);
    }

    /// Returns `K` when `pinned_prefix_swa` is enabled, else `0` (stock SWA-1024).
    pub fn pinnedPrefixLen(self: *const SoftPromptState) u32 {
        return if (self.cfg.pinned_prefix_swa) self.num_tokens else 0;
    }

    /// Upload FP32 soft prompt `src[0..K*D]` to GPU and sync host mirror.
    pub fn uploadFromHost(self: *SoftPromptState, src: []const f32, stream: rocm.hip.hipStream_t) !void {
        const elems = self.numElements();
        if (src.len != elems) return error.InvalidSoftPromptShape;
        @memcpy(self.host_params_f32, src);
        if (elems > 0) {
            try self.hip_ctx.memcpyAsync(
                self.params_f32,
                @ptrCast(self.host_params_f32.ptr),
                elems * @sizeOf(f32),
                .HostToDevice,
                stream,
            );
        }
    }

    /// Download GPU FP32 soft prompt into `self.host_params_f32` (and optional `dst` slice).
    pub fn downloadToHost(self: *SoftPromptState, dst: ?[]f32, stream: rocm.hip.hipStream_t) !void {
        const elems = self.numElements();
        if (elems > 0) {
            try self.hip_ctx.memcpyAsync(
                @ptrCast(self.host_params_f32.ptr),
                self.params_f32,
                elems * @sizeOf(f32),
                .DeviceToHost,
                stream,
            );
            try self.hip_ctx.streamSynchronize(stream);
        }
        if (dst) |out| {
            if (out.len < elems) return error.InvalidSoftPromptShape;
            @memcpy(out[0..elems], self.host_params_f32);
        }
    }

    /// Initialize soft prompt from vocab embeddings (CSPD style) and upload to GPU.
    pub fn initFromVocab(
        self: *SoftPromptState,
        embed: *const hetero.CpuEmbedTable,
        seed: u64,
        apply_norm: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        embed.initSoftPromptFromVocab(self.host_params_f32, self.num_tokens, seed, apply_norm);
        if (self.numElements() > 0) {
            try self.hip_ctx.memcpyAsync(
                self.params_f32,
                @ptrCast(self.host_params_f32.ptr),
                self.byteLen(),
                .HostToDevice,
                stream,
            );
        }
    }

    /// Initialize soft prompt from input question token embeddings (ELM style) and upload to GPU.
    pub fn initFromTokens(
        self: *SoftPromptState,
        embed: *const hetero.CpuEmbedTable,
        tokens: []const u32,
        apply_norm: bool,
        stream: rocm.hip.hipStream_t,
    ) !void {
        embed.initSoftPromptFromTokens(tokens, self.host_params_f32, self.num_tokens, apply_norm);
        if (self.numElements() > 0) {
            try self.hip_ctx.memcpyAsync(
                self.params_f32,
                @ptrCast(self.host_params_f32.ptr),
                self.byteLen(),
                .HostToDevice,
                stream,
            );
        }
    }

    /// Reset accumulated gradients `dP = 0` on GPU.
    pub fn zeroGrad(self: *SoftPromptState, stream: rocm.hip.hipStream_t) !void {
        if (self.byteLen() > 0) {
            try self.hip_ctx.memsetAsync(self.grad_f32, 0, self.byteLen(), stream);
        }
    }

    /// Reset optimizer momentum/variance state and step counter.
    pub fn resetOptimizerState(self: *SoftPromptState, stream: rocm.hip.hipStream_t) !void {
        self.step = 0;
        if (self.byteLen() > 0) {
            try self.hip_ctx.memsetAsync(self.opt_m_f32, 0, self.byteLen(), stream);
            try self.hip_ctx.memsetAsync(self.opt_v_f32, 0, self.byteLen(), stream);
        }
    }

    /// Download `dP` and return its global L2 norm (useful for metrics / clipping verification).
    pub fn computeGradNormL2(self: *SoftPromptState, stream: rocm.hip.hipStream_t) !f32 {
        const elems = self.numElements();
        if (elems == 0) return 0.0;
        const tmp = try self.allocator.alloc(f32, elems);
        defer self.allocator.free(tmp);
        try self.hip_ctx.memcpyAsync(@ptrCast(tmp.ptr), self.grad_f32, elems * @sizeOf(f32), .DeviceToHost, stream);
        try self.hip_ctx.streamSynchronize(stream);
        var sq: f64 = 0.0;
        for (tmp) |g| sq += @as(f64, g) * @as(f64, g);
        return @floatCast(@sqrt(sq));
    }

    /// Clone parameters & optimizer state into a new `SoftPromptState` (for Tinker `copy_weights`).
    pub fn clone(self: *const SoftPromptState, new_id: []const u8, stream: rocm.hip.hipStream_t) !SoftPromptState {
        var copy = try SoftPromptState.init(self.allocator, self.hip_ctx, new_id, self.cfg, self.hidden_size);
        errdefer copy.deinit();
        copy.step = self.step;
        @memcpy(copy.host_params_f32, self.host_params_f32);
        const bytes = self.byteLen();
        if (bytes > 0) {
            try self.hip_ctx.memcpyAsync(copy.params_f32, self.params_f32, bytes, .DeviceToDevice, stream);
            try self.hip_ctx.memcpyAsync(copy.opt_m_f32, self.opt_m_f32, bytes, .DeviceToDevice, stream);
            try self.hip_ctx.memcpyAsync(copy.opt_v_f32, self.opt_v_f32, bytes, .DeviceToDevice, stream);
        }
        return copy;
    }
};
