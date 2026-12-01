const std = @import("std");
const hip = @import("hip.zig");

extern "c" fn close(fd: c_int) c_int;

pub const hiprtcResult = c_int;
pub const hiprtcProgram = ?*anyopaque;

pub const HIPRTC_SUCCESS: hiprtcResult = 0;

pub const Error = error{
    HipRtcLibraryNotFound,
    HipRtcSymbolNotFound,
    HipRtcOutOfMemory,
    HipRtcProgramCreationFailure,
    HipRtcInvalidInput,
    HipRtcInvalidProgram,
    HipRtcInvalidOption,
    HipRtcCompilationFailed,
    HipRtcInternalError,
    HipRtcError,
    OutOfMemory,
};

const FnCreateProgram = *const fn (
    prog: *hiprtcProgram,
    src: [*:0]const u8,
    name: ?[*:0]const u8,
    num_headers: c_int,
    headers: ?[*]const [*:0]const u8,
    include_names: ?[*]const [*:0]const u8,
) callconv(.c) hiprtcResult;
const FnDestroyProgram = *const fn (prog: *hiprtcProgram) callconv(.c) hiprtcResult;
const FnCompileProgram = *const fn (prog: hiprtcProgram, num_options: c_int, options: ?[*]const [*:0]const u8) callconv(.c) hiprtcResult;
const FnGetProgramLogSize = *const fn (prog: hiprtcProgram, log_size_ret: *usize) callconv(.c) hiprtcResult;
const FnGetProgramLog = *const fn (prog: hiprtcProgram, log: [*]u8) callconv(.c) hiprtcResult;
const FnGetCodeSize = *const fn (prog: hiprtcProgram, code_size_ret: *usize) callconv(.c) hiprtcResult;
const FnGetCode = *const fn (prog: hiprtcProgram, code: [*]u8) callconv(.c) hiprtcResult;
const FnGetErrorString = *const fn (result: hiprtcResult) callconv(.c) [*:0]const u8;
const FnVersion = *const fn (major: *c_int, minor: *c_int) callconv(.c) hiprtcResult;

const LIB_CANDIDATES = [_][]const u8{
    "/opt/rocm/core-10.2/lib/libhiprtc.so",
    "/opt/rocm/lib/libhiprtc.so",
    "libhiprtc.so",
    "libhiprtc.so.7",
};

pub const DEFAULT_ARCH: [:0]const u8 = "--offload-arch=gfx1100";
pub const DEFAULT_CACHE_DIR: []const u8 = ".cache/hsaco";

fn loadSym(lib: *std.DynLib, comptime T: type, name: [:0]const u8) Error!T {
    return lib.lookup(T, name) orelse {
        std.debug.print("[rocm/hiprtc] missing symbol: {s}\n", .{name});
        return Error.HipRtcSymbolNotFound;
    };
}

fn ensureDirTree(dir_path: []const u8) void {
    var path_buf: [512]u8 = undefined;
    if (dir_path.len == 0 or dir_path.len >= path_buf.len) return;
    @memcpy(path_buf[0..dir_path.len], dir_path);
    path_buf[dir_path.len] = 0;

    var i: usize = 1;
    while (i < dir_path.len) : (i += 1) {
        if (path_buf[i] == '/') {
            path_buf[i] = 0;
            _ = std.c.mkdir(@ptrCast(&path_buf[0]), 0o755);
            path_buf[i] = '/';
        }
    }
    _ = std.c.mkdir(@ptrCast(&path_buf[0]), 0o755);
}

fn readFileAlloc(allocator: std.mem.Allocator, path_z: [*:0]const u8) ?[]u8 {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = close(fd);

    const end_pos = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_pos <= 0) return null;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return null;

    const len: usize = @intCast(end_pos);
    const buf = allocator.alloc(u8, len) catch return null;
    var off: usize = 0;
    while (off < len) {
        const n = std.c.read(fd, buf.ptr + off, len - off);
        if (n <= 0) {
            allocator.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeFileAtomic(cache_dir: []const u8, final_path_z: [*:0]const u8, data: []const u8) void {
    ensureDirTree(cache_dir);
    var tmp_buf: [600]u8 = undefined;
    const pid = std.c.getpid();
    const final_slice = std.mem.span(final_path_z);
    const tmp_str = std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp.{d}", .{ final_slice, pid }) catch return;
    tmp_buf[tmp_str.len] = 0;
    const tmp_z: [*:0]const u8 = @ptrCast(tmp_buf[0..tmp_str.len :0].ptr);

    const fd = std.c.open(tmp_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return;

    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) {
            _ = close(fd);
            _ = std.c.unlink(tmp_z);
            return;
        }
        off += @intCast(n);
    }
    _ = close(fd);

    if (std.c.rename(tmp_z, final_path_z) != 0) {
        _ = std.c.unlink(tmp_z);
    }
}

pub const CompileStats = struct {
    cache_hit: bool,
    hsaco_bytes: usize,
    sha256_hex: [64]u8,
};

pub const HipRtc = struct {
    lib: std.DynLib,
    cache_dir: []const u8,
    major_version: c_int,
    minor_version: c_int,

    hiprtcCreateProgram: FnCreateProgram,
    hiprtcDestroyProgram: FnDestroyProgram,
    hiprtcCompileProgram: FnCompileProgram,
    hiprtcGetProgramLogSize: FnGetProgramLogSize,
    hiprtcGetProgramLog: FnGetProgramLog,
    hiprtcGetCodeSize: FnGetCodeSize,
    hiprtcGetCode: FnGetCode,
    hiprtcGetErrorString: FnGetErrorString,
    hiprtcVersion: FnVersion,

    pub fn init() Error!HipRtc {
        return initWithCacheDir(DEFAULT_CACHE_DIR);
    }

    pub fn initWithCacheDir(cache_dir: []const u8) Error!HipRtc {
        var lib_opt: ?std.DynLib = null;
        for (LIB_CANDIDATES) |path| {
            if (std.DynLib.open(path)) |opened| {
                lib_opt = opened;
                break;
            } else |_| {}
        }
        var lib = lib_opt orelse return Error.HipRtcLibraryNotFound;
        errdefer lib.close();

        const fn_version = try loadSym(&lib, FnVersion, "hiprtcVersion");
        var major: c_int = 0;
        var minor: c_int = 0;
        _ = fn_version(&major, &minor);

        return HipRtc{
            .cache_dir = cache_dir,
            .major_version = major,
            .minor_version = minor,
            .hiprtcCreateProgram = try loadSym(&lib, FnCreateProgram, "hiprtcCreateProgram"),
            .hiprtcDestroyProgram = try loadSym(&lib, FnDestroyProgram, "hiprtcDestroyProgram"),
            .hiprtcCompileProgram = try loadSym(&lib, FnCompileProgram, "hiprtcCompileProgram"),
            .hiprtcGetProgramLogSize = try loadSym(&lib, FnGetProgramLogSize, "hiprtcGetProgramLogSize"),
            .hiprtcGetProgramLog = try loadSym(&lib, FnGetProgramLog, "hiprtcGetProgramLog"),
            .hiprtcGetCodeSize = try loadSym(&lib, FnGetCodeSize, "hiprtcGetCodeSize"),
            .hiprtcGetCode = try loadSym(&lib, FnGetCode, "hiprtcGetCode"),
            .hiprtcGetErrorString = try loadSym(&lib, FnGetErrorString, "hiprtcGetErrorString"),
            .hiprtcVersion = fn_version,
            .lib = lib,
        };
    }

    pub fn deinit(self: *HipRtc) void {
        self.lib.close();
    }

    fn check(self: *const HipRtc, res: hiprtcResult, context: []const u8) Error!void {
        if (res == HIPRTC_SUCCESS) return;
        const msg = std.mem.span(self.hiprtcGetErrorString(res));
        std.debug.print("[rocm/hiprtc] {s} failed: {d} ({s})\n", .{ context, res, msg });
        return switch (res) {
            1 => Error.HipRtcOutOfMemory,
            2 => Error.HipRtcProgramCreationFailure,
            3 => Error.HipRtcInvalidInput,
            4 => Error.HipRtcInvalidProgram,
            5 => Error.HipRtcInvalidOption,
            6 => Error.HipRtcCompilationFailed,
            11 => Error.HipRtcInternalError,
            else => Error.HipRtcError,
        };
    }

    fn computeCacheKey(
        self: *const HipRtc,
        source: []const u8,
        options: []const [*:0]const u8,
    ) [64]u8 {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var ver_buf: [32]u8 = undefined;
        const ver_str = std.fmt.bufPrint(&ver_buf, "hiprtc:{d}.{d}\x00", .{ self.major_version, self.minor_version }) catch "hiprtc";
        hasher.update(ver_str);
        for (options) |opt| {
            hasher.update(std.mem.span(opt));
            hasher.update("\x00");
        }
        hasher.update("\x01");
        hasher.update(source);

        var digest: [32]u8 = undefined;
        hasher.final(&digest);

        const hex_chars = "0123456789abcdef";
        var hex: [64]u8 = undefined;
        for (digest, 0..) |b, i| {
            hex[i * 2] = hex_chars[b >> 4];
            hex[i * 2 + 1] = hex_chars[b & 0x0F];
        }
        return hex;
    }

    /// Compile HIP kernel source to a `gfx1100` HSACO binary with SHA-256 disk caching under `.cache/hsaco/`.
    /// Default flags `--offload-arch=gfx1100` and `-O3` are automatically included unless `extra_options`
    /// already specifies an `--offload-arch=` flag.
    pub fn compileToHsaco(
        self: *const HipRtc,
        allocator: std.mem.Allocator,
        source: []const u8,
        name: [:0]const u8,
        extra_options: []const [*:0]const u8,
        stats_out: ?*CompileStats,
    ) Error![]u8 {
        var opt_list_buf: [32][*:0]const u8 = undefined;
        var num_opts: usize = 0;

        var has_arch = false;
        var has_opt_level = false;
        for (extra_options) |opt| {
            const s = std.mem.span(opt);
            if (std.mem.startsWith(u8, s, "--offload-arch=")) has_arch = true;
            if (std.mem.startsWith(u8, s, "-O")) has_opt_level = true;
        }
        if (!has_arch) {
            opt_list_buf[num_opts] = DEFAULT_ARCH.ptr;
            num_opts += 1;
        }
        if (!has_opt_level) {
            opt_list_buf[num_opts] = "-O3";
            num_opts += 1;
        }
        for (extra_options) |opt| {
            if (num_opts >= opt_list_buf.len) return Error.HipRtcInvalidOption;
            opt_list_buf[num_opts] = opt;
            num_opts += 1;
        }
        const options = opt_list_buf[0..num_opts];

        const sha_hex = self.computeCacheKey(source, options);

        // Try SHA-256 disk cache
        var cache_path_buf: [512]u8 = undefined;
        var cache_path_z: ?[:0]const u8 = null;
        if (self.cache_dir.len > 0) {
            if (std.fmt.bufPrint(cache_path_buf[0 .. cache_path_buf.len - 1], "{s}/{s}.hsaco", .{ self.cache_dir, sha_hex })) |s| {
                cache_path_buf[s.len] = 0;
                cache_path_z = cache_path_buf[0..s.len :0];
            } else |_| {}
        }

        if (cache_path_z) |path_z| {
            if (readFileAlloc(allocator, path_z.ptr)) |cached| {
                if (stats_out) |st| {
                    st.* = .{ .cache_hit = true, .hsaco_bytes = cached.len, .sha256_hex = sha_hex };
                }
                return cached;
            }
        }

        // Null-terminate source for hiprtcCreateProgram
        const src_z = try allocator.allocSentinel(u8, source.len, 0);
        defer allocator.free(src_z);
        @memcpy(src_z, source);

        var prog: hiprtcProgram = null;
        try self.check(self.hiprtcCreateProgram(&prog, src_z.ptr, name.ptr, 0, null, null), "hiprtcCreateProgram");
        defer _ = self.hiprtcDestroyProgram(&prog);

        const compile_rc = self.hiprtcCompileProgram(prog, @intCast(options.len), options.ptr);
        if (compile_rc != HIPRTC_SUCCESS) {
            var log_size: usize = 0;
            if (self.hiprtcGetProgramLogSize(prog, &log_size) == HIPRTC_SUCCESS and log_size > 1) {
                if (allocator.alloc(u8, log_size)) |log_buf| {
                    defer allocator.free(log_buf);
                    if (self.hiprtcGetProgramLog(prog, log_buf.ptr) == HIPRTC_SUCCESS) {
                        const log_len = std.mem.indexOfScalar(u8, log_buf, 0) orelse log_buf.len;
                        std.debug.print(
                            "\n========== hipRTC BUILD LOG ({s}) ==========\n{s}\n=============================================\n",
                            .{ name, log_buf[0..log_len] },
                        );
                    }
                } else |_| {}
            }
            try self.check(compile_rc, "hiprtcCompileProgram");
            return Error.HipRtcCompilationFailed;
        }

        var code_size: usize = 0;
        try self.check(self.hiprtcGetCodeSize(prog, &code_size), "hiprtcGetCodeSize");
        const hsaco = try allocator.alloc(u8, code_size);
        errdefer allocator.free(hsaco);
        try self.check(self.hiprtcGetCode(prog, hsaco.ptr), "hiprtcGetCode");

        if (cache_path_z) |path_z| {
            writeFileAtomic(self.cache_dir, path_z.ptr, hsaco);
        }
        if (stats_out) |st| {
            st.* = .{ .cache_hit = false, .hsaco_bytes = hsaco.len, .sha256_hex = sha_hex };
        }
        return hsaco;
    }

    /// Compile (or load from SHA-256 cache) and load directly into a `hipModule_t`.
    pub fn compileAndLoad(
        self: *const HipRtc,
        hip_ctx: *const hip.Hip,
        allocator: std.mem.Allocator,
        source: []const u8,
        name: [:0]const u8,
        extra_options: []const [*:0]const u8,
    ) (Error || hip.Error)!hip.hipModule_t {
        const hsaco = try self.compileToHsaco(allocator, source, name, extra_options, null);
        defer allocator.free(hsaco);
        return try hip_ctx.moduleLoadData(hsaco);
    }
};
