const std = @import("std");
const hip = @import("hip.zig");

/// Deterministic static VRAM Arena Allocator.
/// Performs a single upfront `hipMalloc` and serves 256-byte aligned bump allocations
/// with scoped save/restore marks and high-water-mark tracking — zero `hipMalloc` during training steps!
pub const VramArena = struct {
    pub const alignment: usize = 256;
    pub const Mark = usize;

    pub const Error = error{
        ArenaOutOfMemory,
    };

    hip_ctx: *const hip.Hip,
    base: [*]u8,
    capacity: usize,
    offset: usize,
    high_water_mark: usize,
    owns_memory: bool,

    pub fn init(hip_ctx: *const hip.Hip, capacity_bytes: usize) hip.Error!VramArena {
        const aligned_cap = alignUp(capacity_bytes, alignment);
        const raw = try hip_ctx.malloc(aligned_cap);
        return VramArena{
            .hip_ctx = hip_ctx,
            .base = @ptrCast(raw),
            .capacity = aligned_cap,
            .offset = 0,
            .high_water_mark = 0,
            .owns_memory = true,
        };
    }

    /// Create a sub-arena view over an already-allocated VRAM region (non-owning).
    pub fn initFromBuffer(hip_ctx: *const hip.Hip, ptr: *anyopaque, capacity_bytes: usize) VramArena {
        return VramArena{
            .hip_ctx = hip_ctx,
            .base = @ptrCast(ptr),
            .capacity = capacity_bytes,
            .offset = 0,
            .high_water_mark = 0,
            .owns_memory = false,
        };
    }

    pub fn deinit(self: *VramArena) void {
        if (self.owns_memory) {
            self.hip_ctx.free(@ptrCast(self.base)) catch {};
            self.owns_memory = false;
        }
        self.capacity = 0;
        self.offset = 0;
    }

    pub inline fn alignUp(n: usize, a: usize) usize {
        return (n + (a - 1)) & ~(a - 1);
    }

    /// Bump-allocate `bytes` (rounded up to 256-byte alignment).
    pub fn alloc(self: *VramArena, bytes: usize) Error!*anyopaque {
        const start = alignUp(self.offset, alignment);
        const size = alignUp(if (bytes == 0) alignment else bytes, alignment);
        const end = std.math.add(usize, start, size) catch return Error.ArenaOutOfMemory;
        if (end > self.capacity) return Error.ArenaOutOfMemory;
        self.offset = end;
        if (end > self.high_water_mark) {
            self.high_water_mark = end;
        }
        return @ptrCast(self.base + start);
    }

    /// Typed convenience bump allocator (`count * @sizeOf(T)` bytes, 256-byte aligned).
    pub fn allocTyped(self: *VramArena, comptime T: type, count: usize) Error!*anyopaque {
        const bytes = std.math.mul(usize, count, @sizeOf(T)) catch return Error.ArenaOutOfMemory;
        return self.alloc(bytes);
    }

    /// Bump-allocate and asynchronously zero-initialize on `stream`.
    pub fn allocZeroed(self: *VramArena, bytes: usize, stream: hip.hipStream_t) (Error || hip.Error)!*anyopaque {
        const ptr = try self.alloc(bytes);
        if (bytes > 0) {
            try self.hip_ctx.memsetAsync(ptr, 0, bytes, stream);
        }
        return ptr;
    }

    /// Save current arena cursor for scoped allocations.
    pub fn mark(self: *const VramArena) Mark {
        return self.offset;
    }

    /// Rewind arena cursor to a previously saved `Mark`. Preserves `high_water_mark`.
    pub fn resetTo(self: *VramArena, saved: Mark) void {
        std.debug.assert(saved <= self.offset);
        self.offset = saved;
    }

    /// Reset arena cursor to 0 for the next training step. Preserves `high_water_mark`.
    pub fn reset(self: *VramArena) void {
        self.offset = 0;
    }

    pub fn resetHighWaterMark(self: *VramArena) void {
        self.high_water_mark = self.offset;
    }

    pub fn usedBytes(self: *const VramArena) usize {
        return self.offset;
    }

    pub fn freeBytes(self: *const VramArena) usize {
        return self.capacity - self.offset;
    }

    pub fn capacityBytes(self: *const VramArena) usize {
        return self.capacity;
    }

    pub fn highWaterMarkBytes(self: *const VramArena) usize {
        return self.high_water_mark;
    }
};
