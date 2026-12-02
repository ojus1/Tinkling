const std = @import("std");

pub const hipError_t = c_int;
pub const hipStream_t = ?*anyopaque;
pub const hipEvent_t = ?*anyopaque;
pub const hipModule_t = ?*anyopaque;
pub const hipFunction_t = ?*anyopaque;
pub const hipGraph_t = ?*anyopaque;
pub const hipGraphExec_t = ?*anyopaque;
pub const hipGraphNode_t = ?*anyopaque;

pub const hipStreamCaptureMode = enum(c_int) {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
};

pub const hipSuccess: hipError_t = 0;

pub const hipStreamDefault: c_uint = 0x00;
pub const hipStreamNonBlocking: c_uint = 0x01;

pub const hipEventDefault: c_uint = 0x00;
pub const hipEventBlockingSync: c_uint = 0x01;
pub const hipEventDisableTiming: c_uint = 0x02;

pub const hipHostMallocDefault: c_uint = 0x00;
pub const hipHostMallocPortable: c_uint = 0x01;
pub const hipHostMallocMapped: c_uint = 0x02;
pub const hipHostMallocWriteCombined: c_uint = 0x04;

pub const hipMemcpyKind = enum(c_int) {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    Default = 4,
};

pub const MemInfo = struct {
    free: usize,
    total: usize,
};

pub const Error = error{
    HipLibraryNotFound,
    HipSymbolNotFound,
    HipInvalidValue,
    HipOutOfMemory,
    HipNotInitialized,
    HipInvalidDevice,
    HipLaunchFailure,
    HipNotFound,
    HipNotReady,
    HipRuntimeError,
};

pub inline fn ptrAdd(ptr: ?*anyopaque, byte_offset: usize) ?*anyopaque {
    if (ptr) |p| {
        const base: [*]u8 = @ptrCast(p);
        return @ptrCast(base + byte_offset);
    }
    return null;
}

pub inline fn constPtrAdd(ptr: ?*const anyopaque, byte_offset: usize) ?*const anyopaque {
    if (ptr) |p| {
        const base: [*]const u8 = @ptrCast(p);
        return @ptrCast(base + byte_offset);
    }
    return null;
}

const FnHipInit = *const fn (flags: c_uint) callconv(.c) hipError_t;
const FnHipGetDeviceCount = *const fn (count: *c_int) callconv(.c) hipError_t;
const FnHipSetDevice = *const fn (device_id: c_int) callconv(.c) hipError_t;
const FnHipDeviceGetName = *const fn (name: [*]u8, len: c_int, device: c_int) callconv(.c) hipError_t;
const FnHipDeviceSynchronize = *const fn () callconv(.c) hipError_t;
const FnHipMemGetInfo = *const fn (free: *usize, total: *usize) callconv(.c) hipError_t;
const FnHipMalloc = *const fn (ptr: *?*anyopaque, size: usize) callconv(.c) hipError_t;
const FnHipFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipHostMalloc = *const fn (ptr: *?*anyopaque, size: usize, flags: c_uint) callconv(.c) hipError_t;
const FnHipHostFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipMemcpy = *const fn (dst: ?*anyopaque, src: ?*const anyopaque, size_bytes: usize, kind: hipMemcpyKind) callconv(.c) hipError_t;
const FnHipMemcpyAsync = *const fn (dst: ?*anyopaque, src: ?*const anyopaque, size_bytes: usize, kind: hipMemcpyKind, stream: hipStream_t) callconv(.c) hipError_t;
const FnHipMemset = *const fn (dst: ?*anyopaque, value: c_int, size_bytes: usize) callconv(.c) hipError_t;
const FnHipMemsetAsync = *const fn (dst: ?*anyopaque, value: c_int, size_bytes: usize, stream: hipStream_t) callconv(.c) hipError_t;
const FnHipStreamCreateWithFlags = *const fn (stream: *hipStream_t, flags: c_uint) callconv(.c) hipError_t;
const FnHipStreamDestroy = *const fn (stream: hipStream_t) callconv(.c) hipError_t;
const FnHipStreamSynchronize = *const fn (stream: hipStream_t) callconv(.c) hipError_t;
const FnHipStreamWaitEvent = *const fn (stream: hipStream_t, event: hipEvent_t, flags: c_uint) callconv(.c) hipError_t;
const FnHipEventCreateWithFlags = *const fn (event: *hipEvent_t, flags: c_uint) callconv(.c) hipError_t;
const FnHipEventDestroy = *const fn (event: hipEvent_t) callconv(.c) hipError_t;
const FnHipEventRecord = *const fn (event: hipEvent_t, stream: hipStream_t) callconv(.c) hipError_t;
const FnHipEventSynchronize = *const fn (event: hipEvent_t) callconv(.c) hipError_t;
const FnHipEventElapsedTime = *const fn (ms: *f32, start: hipEvent_t, stop: hipEvent_t) callconv(.c) hipError_t;
const FnHipModuleLoadData = *const fn (module: *hipModule_t, image: *const anyopaque) callconv(.c) hipError_t;
const FnHipModuleUnload = *const fn (module: hipModule_t) callconv(.c) hipError_t;
const FnHipModuleGetFunction = *const fn (func: *hipFunction_t, module: hipModule_t, kname: [*:0]const u8) callconv(.c) hipError_t;
const FnHipModuleLaunchKernel = *const fn (
    f: hipFunction_t,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    stream: hipStream_t,
    kernel_params: ?[*]?*anyopaque,
    extra: ?[*]?*anyopaque,
) callconv(.c) hipError_t;
const FnHipGetErrorName = *const fn (err: hipError_t) callconv(.c) [*:0]const u8;
const FnHipGetErrorString = *const fn (err: hipError_t) callconv(.c) [*:0]const u8;
const FnHipStreamBeginCapture = *const fn (stream: hipStream_t, mode: hipStreamCaptureMode) callconv(.c) hipError_t;
const FnHipStreamEndCapture = *const fn (stream: hipStream_t, p_graph: *hipGraph_t) callconv(.c) hipError_t;
const FnHipGraphInstantiate = *const fn (
    p_graph_exec: *hipGraphExec_t,
    graph: hipGraph_t,
    p_error_node: ?*hipGraphNode_t,
    p_log_buffer: ?[*]u8,
    buffer_size: usize,
) callconv(.c) hipError_t;
const FnHipGraphLaunch = *const fn (graph_exec: hipGraphExec_t, stream: hipStream_t) callconv(.c) hipError_t;
const FnHipGraphDestroy = *const fn (graph: hipGraph_t) callconv(.c) hipError_t;
const FnHipGraphExecDestroy = *const fn (graph_exec: hipGraphExec_t) callconv(.c) hipError_t;

const LIB_CANDIDATES = [_][]const u8{
    "/opt/rocm/core-10.2/lib/libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so",
    "libamdhip64.so",
    "libamdhip64.so.7",
};

fn loadSym(lib: *std.DynLib, comptime T: type, name: [:0]const u8) Error!T {
    return lib.lookup(T, name) orelse {
        std.debug.print("[rocm/hip] missing symbol: {s}\n", .{name});
        return Error.HipSymbolNotFound;
    };
}

pub const Hip = struct {
    lib: std.DynLib,

    hipInit: FnHipInit,
    hipGetDeviceCount: FnHipGetDeviceCount,
    hipSetDevice: FnHipSetDevice,
    hipDeviceGetName: FnHipDeviceGetName,
    hipDeviceSynchronize: FnHipDeviceSynchronize,
    hipMemGetInfo: FnHipMemGetInfo,
    hipMalloc: FnHipMalloc,
    hipFree: FnHipFree,
    hipHostMalloc: FnHipHostMalloc,
    hipHostFree: FnHipHostFree,
    hipMemcpy: FnHipMemcpy,
    hipMemcpyAsync: FnHipMemcpyAsync,
    hipMemset: FnHipMemset,
    hipMemsetAsync: FnHipMemsetAsync,
    hipStreamCreateWithFlags: FnHipStreamCreateWithFlags,
    hipStreamDestroy: FnHipStreamDestroy,
    hipStreamSynchronize: FnHipStreamSynchronize,
    hipStreamWaitEvent: FnHipStreamWaitEvent,
    hipEventCreateWithFlags: FnHipEventCreateWithFlags,
    hipEventDestroy: FnHipEventDestroy,
    hipEventRecord: FnHipEventRecord,
    hipEventSynchronize: FnHipEventSynchronize,
    hipEventElapsedTime: FnHipEventElapsedTime,
    hipModuleLoadData: FnHipModuleLoadData,
    hipModuleUnload: FnHipModuleUnload,
    hipModuleGetFunction: FnHipModuleGetFunction,
    hipModuleLaunchKernel: FnHipModuleLaunchKernel,
    hipGetErrorName: FnHipGetErrorName,
    hipGetErrorString: FnHipGetErrorString,
    hipStreamBeginCapture: FnHipStreamBeginCapture,
    hipStreamEndCapture: FnHipStreamEndCapture,
    hipGraphInstantiate: FnHipGraphInstantiate,
    hipGraphLaunch: FnHipGraphLaunch,
    hipGraphDestroy: FnHipGraphDestroy,
    hipGraphExecDestroy: FnHipGraphExecDestroy,

    pub fn init() Error!Hip {
        var lib_opt: ?std.DynLib = null;
        for (LIB_CANDIDATES) |path| {
            if (std.DynLib.open(path)) |opened| {
                lib_opt = opened;
                break;
            } else |_| {}
        }
        var lib = lib_opt orelse return Error.HipLibraryNotFound;
        errdefer lib.close();

        return Hip{
            .hipInit = try loadSym(&lib, FnHipInit, "hipInit"),
            .hipGetDeviceCount = try loadSym(&lib, FnHipGetDeviceCount, "hipGetDeviceCount"),
            .hipSetDevice = try loadSym(&lib, FnHipSetDevice, "hipSetDevice"),
            .hipDeviceGetName = try loadSym(&lib, FnHipDeviceGetName, "hipDeviceGetName"),
            .hipDeviceSynchronize = try loadSym(&lib, FnHipDeviceSynchronize, "hipDeviceSynchronize"),
            .hipMemGetInfo = try loadSym(&lib, FnHipMemGetInfo, "hipMemGetInfo"),
            .hipMalloc = try loadSym(&lib, FnHipMalloc, "hipMalloc"),
            .hipFree = try loadSym(&lib, FnHipFree, "hipFree"),
            .hipHostMalloc = try loadSym(&lib, FnHipHostMalloc, "hipHostMalloc"),
            .hipHostFree = try loadSym(&lib, FnHipHostFree, "hipHostFree"),
            .hipMemcpy = try loadSym(&lib, FnHipMemcpy, "hipMemcpy"),
            .hipMemcpyAsync = try loadSym(&lib, FnHipMemcpyAsync, "hipMemcpyAsync"),
            .hipMemset = try loadSym(&lib, FnHipMemset, "hipMemset"),
            .hipMemsetAsync = try loadSym(&lib, FnHipMemsetAsync, "hipMemsetAsync"),
            .hipStreamCreateWithFlags = try loadSym(&lib, FnHipStreamCreateWithFlags, "hipStreamCreateWithFlags"),
            .hipStreamDestroy = try loadSym(&lib, FnHipStreamDestroy, "hipStreamDestroy"),
            .hipStreamSynchronize = try loadSym(&lib, FnHipStreamSynchronize, "hipStreamSynchronize"),
            .hipStreamWaitEvent = try loadSym(&lib, FnHipStreamWaitEvent, "hipStreamWaitEvent"),
            .hipEventCreateWithFlags = try loadSym(&lib, FnHipEventCreateWithFlags, "hipEventCreateWithFlags"),
            .hipEventDestroy = try loadSym(&lib, FnHipEventDestroy, "hipEventDestroy"),
            .hipEventRecord = try loadSym(&lib, FnHipEventRecord, "hipEventRecord"),
            .hipEventSynchronize = try loadSym(&lib, FnHipEventSynchronize, "hipEventSynchronize"),
            .hipEventElapsedTime = try loadSym(&lib, FnHipEventElapsedTime, "hipEventElapsedTime"),
            .hipModuleLoadData = try loadSym(&lib, FnHipModuleLoadData, "hipModuleLoadData"),
            .hipModuleUnload = try loadSym(&lib, FnHipModuleUnload, "hipModuleUnload"),
            .hipModuleGetFunction = try loadSym(&lib, FnHipModuleGetFunction, "hipModuleGetFunction"),
            .hipModuleLaunchKernel = try loadSym(&lib, FnHipModuleLaunchKernel, "hipModuleLaunchKernel"),
            .hipGetErrorName = try loadSym(&lib, FnHipGetErrorName, "hipGetErrorName"),
            .hipGetErrorString = try loadSym(&lib, FnHipGetErrorString, "hipGetErrorString"),
            .hipStreamBeginCapture = try loadSym(&lib, FnHipStreamBeginCapture, "hipStreamBeginCapture"),
            .hipStreamEndCapture = try loadSym(&lib, FnHipStreamEndCapture, "hipStreamEndCapture"),
            .hipGraphInstantiate = try loadSym(&lib, FnHipGraphInstantiate, "hipGraphInstantiate"),
            .hipGraphLaunch = try loadSym(&lib, FnHipGraphLaunch, "hipGraphLaunch"),
            .hipGraphDestroy = try loadSym(&lib, FnHipGraphDestroy, "hipGraphDestroy"),
            .hipGraphExecDestroy = try loadSym(&lib, FnHipGraphExecDestroy, "hipGraphExecDestroy"),
            .lib = lib,
        };
    }

    pub fn deinit(self: *Hip) void {
        self.lib.close();
    }

    pub fn check(self: *const Hip, err: hipError_t, context: []const u8) Error!void {
        if (err == hipSuccess) return;
        const name = std.mem.span(self.hipGetErrorName(err));
        const desc = std.mem.span(self.hipGetErrorString(err));
        std.debug.print("[rocm/hip] {s} failed: {d} ({s}: {s})\n", .{ context, err, name, desc });
        return switch (err) {
            1 => Error.HipInvalidValue,
            2 => Error.HipOutOfMemory,
            3 => Error.HipNotInitialized,
            101 => Error.HipInvalidDevice,
            500 => Error.HipNotFound,
            600 => Error.HipNotReady,
            719 => Error.HipLaunchFailure,
            else => Error.HipRuntimeError,
        };
    }

    pub fn initDevice(self: *const Hip, device_id: c_int) Error!void {
        try self.check(self.hipInit(0), "hipInit");
        try self.check(self.hipSetDevice(device_id), "hipSetDevice");
    }

    pub fn getDeviceCount(self: *const Hip) Error!c_int {
        var count: c_int = 0;
        try self.check(self.hipGetDeviceCount(&count), "hipGetDeviceCount");
        return count;
    }

    pub fn setDevice(self: *const Hip, device_id: c_int) Error!void {
        try self.check(self.hipSetDevice(device_id), "hipSetDevice");
    }

    pub fn deviceGetName(self: *const Hip, buf: []u8, device_id: c_int) Error![]const u8 {
        if (buf.len == 0) return Error.HipInvalidValue;
        @memset(buf, 0);
        try self.check(self.hipDeviceGetName(buf.ptr, @intCast(buf.len), device_id), "hipDeviceGetName");
        const end = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
        return buf[0..end];
    }

    pub fn deviceSynchronize(self: *const Hip) Error!void {
        try self.check(self.hipDeviceSynchronize(), "hipDeviceSynchronize");
    }

    pub fn memGetInfo(self: *const Hip) Error!MemInfo {
        var free_b: usize = 0;
        var total_b: usize = 0;
        try self.check(self.hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");
        return .{ .free = free_b, .total = total_b };
    }

    pub fn malloc(self: *const Hip, bytes: usize) Error!*anyopaque {
        var ptr: ?*anyopaque = null;
        try self.check(self.hipMalloc(&ptr, bytes), "hipMalloc");
        return ptr orelse Error.HipOutOfMemory;
    }

    pub fn free(self: *const Hip, ptr: ?*anyopaque) Error!void {
        if (ptr == null) return;
        try self.check(self.hipFree(ptr), "hipFree");
    }

    pub fn hostMalloc(self: *const Hip, bytes: usize, flags: c_uint) Error!*anyopaque {
        var ptr: ?*anyopaque = null;
        try self.check(self.hipHostMalloc(&ptr, bytes, flags), "hipHostMalloc");
        return ptr orelse Error.HipOutOfMemory;
    }

    pub fn hostFree(self: *const Hip, ptr: ?*anyopaque) Error!void {
        if (ptr == null) return;
        try self.check(self.hipHostFree(ptr), "hipHostFree");
    }

    pub fn memcpy(self: *const Hip, dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: hipMemcpyKind) Error!void {
        if (bytes == 0) return;
        try self.check(self.hipMemcpy(dst, src, bytes, kind), "hipMemcpy");
    }

    pub fn memcpyHtoD(self: *const Hip, dst: ?*anyopaque, src: []const u8) Error!void {
        if (src.len == 0) return;
        try self.check(self.hipMemcpy(dst, src.ptr, src.len, .HostToDevice), "hipMemcpy(HtoD)");
    }

    pub fn memcpyDtoH(self: *const Hip, dst: []u8, src: ?*const anyopaque) Error!void {
        if (dst.len == 0) return;
        try self.check(self.hipMemcpy(dst.ptr, src, dst.len, .DeviceToHost), "hipMemcpy(DtoH)");
    }

    pub fn memcpyAsync(self: *const Hip, dst: ?*anyopaque, src: ?*const anyopaque, bytes: usize, kind: hipMemcpyKind, stream: hipStream_t) Error!void {
        if (bytes == 0) return;
        try self.check(self.hipMemcpyAsync(dst, src, bytes, kind, stream), "hipMemcpyAsync");
    }

    pub fn memset(self: *const Hip, dst: ?*anyopaque, value: c_int, bytes: usize) Error!void {
        if (bytes == 0) return;
        try self.check(self.hipMemset(dst, value, bytes), "hipMemset");
    }

    pub fn memsetAsync(self: *const Hip, dst: ?*anyopaque, value: c_int, bytes: usize, stream: hipStream_t) Error!void {
        if (bytes == 0) return;
        try self.check(self.hipMemsetAsync(dst, value, bytes, stream), "hipMemsetAsync");
    }

    pub fn streamCreate(self: *const Hip, flags: c_uint) Error!hipStream_t {
        var stream: hipStream_t = null;
        try self.check(self.hipStreamCreateWithFlags(&stream, flags), "hipStreamCreateWithFlags");
        return stream;
    }

    pub fn streamDestroy(self: *const Hip, stream: hipStream_t) Error!void {
        if (stream == null) return;
        try self.check(self.hipStreamDestroy(stream), "hipStreamDestroy");
    }

    pub fn streamSynchronize(self: *const Hip, stream: hipStream_t) Error!void {
        try self.check(self.hipStreamSynchronize(stream), "hipStreamSynchronize");
    }

    pub fn streamWaitEvent(self: *const Hip, stream: hipStream_t, event: hipEvent_t, flags: c_uint) Error!void {
        try self.check(self.hipStreamWaitEvent(stream, event, flags), "hipStreamWaitEvent");
    }

    pub fn eventCreate(self: *const Hip, flags: c_uint) Error!hipEvent_t {
        var ev: hipEvent_t = null;
        try self.check(self.hipEventCreateWithFlags(&ev, flags), "hipEventCreateWithFlags");
        return ev;
    }

    pub fn eventDestroy(self: *const Hip, event: hipEvent_t) Error!void {
        if (event == null) return;
        try self.check(self.hipEventDestroy(event), "hipEventDestroy");
    }

    pub fn eventRecord(self: *const Hip, event: hipEvent_t, stream: hipStream_t) Error!void {
        try self.check(self.hipEventRecord(event, stream), "hipEventRecord");
    }

    pub fn eventSynchronize(self: *const Hip, event: hipEvent_t) Error!void {
        try self.check(self.hipEventSynchronize(event), "hipEventSynchronize");
    }

    pub fn eventElapsedTime(self: *const Hip, start: hipEvent_t, stop: hipEvent_t) Error!f32 {
        var ms: f32 = 0.0;
        try self.check(self.hipEventElapsedTime(&ms, start, stop), "hipEventElapsedTime");
        return ms;
    }

    pub fn moduleLoadData(self: *const Hip, hsaco: []const u8) Error!hipModule_t {
        if (hsaco.len == 0) return Error.HipInvalidValue;
        var module: hipModule_t = null;
        try self.check(self.hipModuleLoadData(&module, hsaco.ptr), "hipModuleLoadData");
        return module;
    }

    pub fn moduleUnload(self: *const Hip, module: hipModule_t) Error!void {
        if (module == null) return;
        try self.check(self.hipModuleUnload(module), "hipModuleUnload");
    }

    pub fn moduleGetFunction(self: *const Hip, module: hipModule_t, name: [:0]const u8) Error!hipFunction_t {
        var func: hipFunction_t = null;
        try self.check(self.hipModuleGetFunction(&func, module, name.ptr), "hipModuleGetFunction");
        return func;
    }

    pub fn launchKernel(
        self: *const Hip,
        func: hipFunction_t,
        grid: [3]u32,
        block: [3]u32,
        shared_mem_bytes: u32,
        stream: hipStream_t,
        kernel_params: []?*anyopaque,
    ) Error!void {
        const params_ptr: ?[*]?*anyopaque = if (kernel_params.len > 0) kernel_params.ptr else null;
        try self.check(
            self.hipModuleLaunchKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                stream,
                params_ptr,
                null,
            ),
            "hipModuleLaunchKernel",
        );
    }

    pub fn streamBeginCapture(self: *const Hip, stream: hipStream_t, mode: hipStreamCaptureMode) Error!void {
        try self.check(self.hipStreamBeginCapture(stream, mode), "hipStreamBeginCapture");
    }

    pub fn streamEndCapture(self: *const Hip, stream: hipStream_t) Error!hipGraph_t {
        var graph: hipGraph_t = null;
        try self.check(self.hipStreamEndCapture(stream, &graph), "hipStreamEndCapture");
        return graph;
    }

    pub fn graphInstantiate(self: *const Hip, graph: hipGraph_t) Error!hipGraphExec_t {
        var exec: hipGraphExec_t = null;
        try self.check(self.hipGraphInstantiate(&exec, graph, null, null, 0), "hipGraphInstantiate");
        return exec;
    }

    pub fn graphLaunch(self: *const Hip, graph_exec: hipGraphExec_t, stream: hipStream_t) Error!void {
        try self.check(self.hipGraphLaunch(graph_exec, stream), "hipGraphLaunch");
    }

    pub fn graphDestroy(self: *const Hip, graph: hipGraph_t) Error!void {
        if (graph == null) return;
        try self.check(self.hipGraphDestroy(graph), "hipGraphDestroy");
    }

    pub fn graphExecDestroy(self: *const Hip, graph_exec: hipGraphExec_t) Error!void {
        if (graph_exec == null) return;
        try self.check(self.hipGraphExecDestroy(graph_exec), "hipGraphExecDestroy");
    }
};
