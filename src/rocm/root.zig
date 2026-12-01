pub const hip = @import("hip.zig");
pub const hiprtc = @import("hiprtc.zig");
pub const hipblaslt = @import("hipblaslt.zig");
pub const arena = @import("arena.zig");
pub const tier_cache = @import("tier_cache.zig");

pub const Hip = hip.Hip;
pub const HipRtc = hiprtc.HipRtc;
pub const HipBlasLt = hipblaslt.HipBlasLt;
pub const VramArena = arena.VramArena;
pub const TierCache = tier_cache.TierCache;

/// Convenience BF16 conversion helpers for tests and host-side prep.
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding) >> 16);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}
