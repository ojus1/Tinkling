const std = @import("std");
const hip = @import("hip.zig");
const hiprtc = @import("hiprtc.zig");

pub const hipblasStatus_t = c_int;
pub const hipblasLtHandle_t = ?*anyopaque;
pub const hipblasLtMatrixLayout_t = ?*anyopaque;
pub const hipblasLtMatmulDesc_t = ?*anyopaque;
pub const hipblasLtMatmulPreference_t = ?*anyopaque;

pub const HIPBLAS_STATUS_SUCCESS: hipblasStatus_t = 0;

/// HIP data types verified live against ROCm 10.2 libhipblaslt.so.1.5
pub const DataType = enum(c_int) {
    R_32F = 0,
    R_64F = 1,
    R_16F = 2,
    R_8I = 3,
    R_16BF = 14,
    R_8F_E4M3_FNUZ = 151,
    R_8F_E5M2_FNUZ = 152,
};

pub const HIP_R_32F: c_int = @intFromEnum(DataType.R_32F);
pub const HIP_R_16F: c_int = @intFromEnum(DataType.R_16F);
pub const HIP_R_16BF: c_int = @intFromEnum(DataType.R_16BF);

/// ROCm 10.2 hipblasComputeType_t values (live-verified on RX 7900 XTX via HIPBLASLT_LOG_LEVEL=5!).
/// Note: Unlike cuBLAS (where CUBLAS_COMPUTE_32F=68), ROCm hipBLASLt defines HIPBLAS_COMPUTE_32F=2!
pub const ComputeType = enum(c_int) {
    COMPUTE_16F = 0,
    COMPUTE_32F = 2,
    COMPUTE_32F_FAST_16F = 4,
    COMPUTE_32F_FAST_16BF = 5,
    COMPUTE_32F_FAST_TF32 = 6,
    COMPUTE_64F = 7,
    COMPUTE_32I = 9,
};

pub const HIPBLAS_COMPUTE_32F: c_int = @intFromEnum(ComputeType.COMPUTE_32F);

pub const Operation = enum(c_int) {
    N = 111,
    T = 112,
    C = 113,
};

pub const MatmulDescAttr = enum(c_int) {
    TRANSA = 0,
    TRANSB = 1,
    EPILOGUE = 2,
    BIAS_POINTER = 3,
    BIAS_DATA_TYPE = 4,
};

pub const MatrixLayoutAttr = enum(c_int) {
    BATCH_COUNT = 0,
    STRIDED_BATCH_OFFSET = 1,
};

pub const MatmulPrefAttr = enum(c_int) {
    SEARCH_MODE = 0,
    MAX_WORKSPACE_BYTES = 1,
};

/// Exact ROCm 10.2 ABI (24 bytes)
pub const MatmulAlgo = extern struct {
    data: [16]u8 = @splat(0),
    max_workspace_bytes: usize = 0,
};

/// Exact ROCm 10.2 ABI (56 bytes, live-verified on libhipblaslt.so.1.5)
pub const MatmulHeuristicResult = extern struct {
    algo: MatmulAlgo = .{},
    workspace_size: usize = 0,
    state: hipblasStatus_t = 0,
    waves_count: f32 = 0.0,
    reserved: [4]c_int = .{ 0, 0, 0, 0 },
};

comptime {
    if (@sizeOf(MatmulAlgo) != 24) @compileError("MatmulAlgo must be 24 bytes");
    if (@sizeOf(MatmulHeuristicResult) != 56) @compileError("MatmulHeuristicResult must be 56 bytes");
}

pub const Error = error{
    HipBlasLtLibraryNotFound,
    HipBlasLtSymbolNotFound,
    HipBlasLtNotInitialized,
    HipBlasLtAllocFailed,
    HipBlasLtInvalidValue,
    HipBlasLtMappingError,
    HipBlasLtExecutionFailed,
    HipBlasLtInternalError,
    HipBlasLtNotSupported,
    HipBlasLtArchMismatch,
    HipBlasLtNoAlgorithmFound,
    HipBlasLtError,
    OutOfMemory,
};

const FnCreate = *const fn (handle: *hipblasLtHandle_t) callconv(.c) hipblasStatus_t;
const FnDestroy = *const fn (handle: hipblasLtHandle_t) callconv(.c) hipblasStatus_t;
const FnGetVersion = *const fn (handle: hipblasLtHandle_t, version: *c_int) callconv(.c) hipblasStatus_t;
const FnMatrixLayoutCreate = *const fn (mat_layout: *hipblasLtMatrixLayout_t, dtype: c_int, rows: u64, cols: u64, ld: i64) callconv(.c) hipblasStatus_t;
const FnMatrixLayoutDestroy = *const fn (mat_layout: hipblasLtMatrixLayout_t) callconv(.c) hipblasStatus_t;
const FnMatrixLayoutSetAttribute = *const fn (mat_layout: hipblasLtMatrixLayout_t, attr: c_int, buf: *const anyopaque, size_in_bytes: usize) callconv(.c) hipblasStatus_t;
const FnMatmulDescCreate = *const fn (desc: *hipblasLtMatmulDesc_t, compute_type: c_int, scale_type: c_int) callconv(.c) hipblasStatus_t;
const FnMatmulDescDestroy = *const fn (desc: hipblasLtMatmulDesc_t) callconv(.c) hipblasStatus_t;
const FnMatmulDescSetAttribute = *const fn (desc: hipblasLtMatmulDesc_t, attr: c_int, buf: *const anyopaque, size_in_bytes: usize) callconv(.c) hipblasStatus_t;
const FnMatmulPreferenceCreate = *const fn (pref: *hipblasLtMatmulPreference_t) callconv(.c) hipblasStatus_t;
const FnMatmulPreferenceDestroy = *const fn (pref: hipblasLtMatmulPreference_t) callconv(.c) hipblasStatus_t;
const FnMatmulPreferenceSetAttribute = *const fn (pref: hipblasLtMatmulPreference_t, attr: c_int, buf: *const anyopaque, size_in_bytes: usize) callconv(.c) hipblasStatus_t;
const FnMatmulAlgoGetHeuristic = *const fn (
    handle: hipblasLtHandle_t,
    matmul_desc: hipblasLtMatmulDesc_t,
    a_desc: hipblasLtMatrixLayout_t,
    b_desc: hipblasLtMatrixLayout_t,
    c_desc: hipblasLtMatrixLayout_t,
    d_desc: hipblasLtMatrixLayout_t,
    pref: hipblasLtMatmulPreference_t,
    requested_algo_count: c_int,
    heuristic_results: [*]MatmulHeuristicResult,
    return_algo_count: *c_int,
) callconv(.c) hipblasStatus_t;
const FnMatmul = *const fn (
    handle: hipblasLtHandle_t,
    matmul_desc: hipblasLtMatmulDesc_t,
    alpha: *const anyopaque,
    a: ?*const anyopaque,
    a_desc: hipblasLtMatrixLayout_t,
    b: ?*const anyopaque,
    b_desc: hipblasLtMatrixLayout_t,
    beta: *const anyopaque,
    c: ?*const anyopaque,
    c_desc: hipblasLtMatrixLayout_t,
    d: ?*anyopaque,
    d_desc: hipblasLtMatrixLayout_t,
    algo: *const MatmulAlgo,
    workspace: ?*anyopaque,
    workspace_size_bytes: usize,
    stream: hip.hipStream_t,
) callconv(.c) hipblasStatus_t;

const LIB_CANDIDATES = [_][]const u8{
    "/opt/rocm/core-10.2/lib/libhipblaslt.so",
    "/opt/rocm/lib/libhipblaslt.so",
    "libhipblaslt.so",
    "libhipblaslt.so.1",
};

fn loadSym(lib: *std.DynLib, comptime T: type, name: [:0]const u8) Error!T {
    return lib.lookup(T, name) orelse {
        std.debug.print("[rocm/hipblaslt] missing symbol: {s}\n", .{name});
        return Error.HipBlasLtSymbolNotFound;
    };
}

fn checkStatus(status: hipblasStatus_t, context: []const u8) Error!void {
    if (status == HIPBLAS_STATUS_SUCCESS) return;
    std.debug.print("[rocm/hipblaslt] {s} failed with status {d}\n", .{ context, status });
    return switch (status) {
        1 => Error.HipBlasLtNotInitialized,
        2 => Error.HipBlasLtAllocFailed,
        3 => Error.HipBlasLtInvalidValue,
        4 => Error.HipBlasLtMappingError,
        5 => Error.HipBlasLtExecutionFailed,
        6 => Error.HipBlasLtInternalError,
        7 => Error.HipBlasLtNotSupported,
        8 => Error.HipBlasLtArchMismatch,
        else => Error.HipBlasLtError,
    };
}

const CustomWmmaKind = enum(u8) {
    none = 0,
    t96x96_w4 = 1,
    t96x96_w6 = 2,
    t96x192_w6 = 3,
    t192x96_w6 = 4,
    t128x128_w4 = 5,
    t128x96_w4 = 6,
    t64x96_w2 = 7,
    t48x96_w2 = 8,
};

const CustomWmmaSpec = struct {
    kind: CustomWmmaKind,
    bm: u64,
    bn: u64,
    threads: u32,
};

const CUSTOM_WMMA_SPECS = [_]CustomWmmaSpec{
    .{ .kind = .t96x96_w4, .bm = 96, .bn = 96, .threads = 128 },
    .{ .kind = .t96x96_w6, .bm = 96, .bn = 96, .threads = 192 },
    .{ .kind = .t96x192_w6, .bm = 96, .bn = 192, .threads = 192 },
    .{ .kind = .t192x96_w6, .bm = 192, .bn = 96, .threads = 192 },
    .{ .kind = .t128x128_w4, .bm = 128, .bn = 128, .threads = 128 },
    .{ .kind = .t128x96_w4, .bm = 128, .bn = 96, .threads = 128 },
    .{ .kind = .t64x96_w2, .bm = 64, .bn = 96, .threads = 64 },
    .{ .kind = .t48x96_w2, .bm = 48, .bn = 96, .threads = 64 },
};

const CustomWmmaState = struct {
    initialized: bool = false,
    failed: bool = false,
    mod: hip.hipModule_t = null,
    fn_96x96_w4_tn: hip.hipFunction_t = null,
    fn_96x96_w4_nn: hip.hipFunction_t = null,
    fn_96x96_w4_tn_f32: hip.hipFunction_t = null,
    fn_96x96_w6_tn: hip.hipFunction_t = null,
    fn_96x96_w6_nn: hip.hipFunction_t = null,
    fn_96x192_w6_tn: hip.hipFunction_t = null,
    fn_96x192_w6_nn: hip.hipFunction_t = null,
    fn_192x96_w6_tn: hip.hipFunction_t = null,
    fn_192x96_w6_nn: hip.hipFunction_t = null,
    fn_128x128_w4_tn: hip.hipFunction_t = null,
    fn_128x128_w4_nn: hip.hipFunction_t = null,
    fn_128x128_w4_tn_f32: hip.hipFunction_t = null,
    fn_128x96_w4_tn: hip.hipFunction_t = null,
    fn_128x96_w4_nn: hip.hipFunction_t = null,
    fn_128x96_w4_tn_f32: hip.hipFunction_t = null,
    fn_64x96_w2_tn: hip.hipFunction_t = null,
    fn_64x96_w2_nn: hip.hipFunction_t = null,
    fn_48x96_w2_tn: hip.hipFunction_t = null,
    fn_48x96_w2_nn: hip.hipFunction_t = null,
};

const CUSTOM_WMMA_GEMM_HIP_SRC: []const u8 =
    \\// 96-CU RDNA3 (gfx1100) Wave32 BF16 WMMA GEMM v2
    \\// - 2x-unrolled compile-time stage-0/stage-1 double-buffered XOR-swizzled LDS
    \\// - Uniform SGPR base + single 32-bit VGPR saddr offsets (frees ~20 VGPRs/wave)
    \\// - High register-tile arithmetic intensity (3x3, 3x4, 4x3, 4x4 WMMAs/k16)
    \\// - Cross-k_half fragment prefetching (overlaps kh=1 ds_read_b128 with kh=0 WMMAs)
    \\// - v_perm_b32 4x4 / 2x4 vectorized B_NN transpose with zero idle threads
    \\// - BF16 and FP32 output epilogues (MoE-128, Attn Linear, Chunked CE-30 LM-head)
    \\typedef unsigned short u16;
    \\typedef unsigned int u32;
    \\typedef unsigned long long u64;
    \\typedef short bf16x16 __attribute__((ext_vector_type(16)));
    \\typedef float f32x8   __attribute__((ext_vector_type(8)));
    \\typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
    \\typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
    \\
    \\__device__ __forceinline__ float bf16_to_f32(u16 x) {
    \\    return __uint_as_float(((u32)x) << 16);
    \\}
    \\
    \\__device__ __forceinline__ u16 f32_to_bf16(float f) {
    \\    u32 u = __float_as_uint(f);
    \\    u32 lsb = (u >> 16) & 1u;
    \\    u32 rounded = (u + (0x7fffu + lsb)) >> 16;
    \\    u32 nan_res = (u >> 16) | 0x0040u;
    \\    return (u16)(((u & 0x7fffffffu) > 0x7f800000u) ? nan_res : rounded);
    \\}
    \\
    \\// Period-16 XOR swizzle: zero bank conflicts for ds_read_b128 & ds_write_b128,
    \\// invariant under row += 16*k so every 16/32/48-row tile uses constant LDS offsets.
    \\__device__ __forceinline__ u32 swizzle_c4(u32 row, u32 c) {
    \\    return c ^ ((row >> 1) & 3u) ^ ((row >> 3) & 1u);
    \\}
    \\
    \\__device__ __forceinline__ bf16x16 load_frag_const(const u16* stage_base, u32 off0, u32 off1, u32 tile_elem_off) {
    \\    const u16* p = stage_base + tile_elem_off;
    \\    union {
    \\        u32x4 v[2];
    \\        bf16x16 f;
    \\    } u;
    \\    u.v[0] = *reinterpret_cast<const u32x4*>(p + off0);
    \\    u.v[1] = *reinterpret_cast<const u32x4*>(p + off1);
    \\    return u.f;
    \\}
    \\
    \\template<u32 MT, u32 NT>
    \\__device__ __forceinline__ void wmma_compute_tile(
    \\    const u16* __restrict__ sA_cur,
    \\    const u16* __restrict__ sB_cur,
    \\    u32 a_rd0, u32 a_rd1, u32 a_rd2, u32 a_rd3,
    \\    u32 b_rd0, u32 b_rd1, u32 b_rd2, u32 b_rd3,
    \\    f32x8 (&acc)[MT][NT]
    \\) {
    \\    bf16x16 b_f[NT];
    \\    #pragma unroll
    \\    for (u32 nt = 0u; nt < NT; ++nt) {
    \\        b_f[nt] = load_frag_const(sB_cur, b_rd0, b_rd1, nt * 512u);
    \\    }
    \\    bf16x16 a_cur = load_frag_const(sA_cur, a_rd0, a_rd1, 0u);
    \\    #pragma unroll
    \\    for (u32 mt = 0u; mt < MT; ++mt) {
    \\        bf16x16 a_next = (mt + 1u < MT)
    \\            ? load_frag_const(sA_cur, a_rd0, a_rd1, (mt + 1u) * 512u)
    \\            : load_frag_const(sA_cur, a_rd2, a_rd3, 0u);
    \\        #pragma unroll
    \\        for (u32 nt = 0u; nt < NT; ++nt) {
    \\            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_cur, b_f[nt], acc[mt][nt]);
    \\            if (mt == MT - 1u) {
    \\                b_f[nt] = load_frag_const(sB_cur, b_rd2, b_rd3, nt * 512u);
    \\            }
    \\        }
    \\        a_cur = a_next;
    \\    }
    \\    #pragma unroll
    \\    for (u32 mt = 0u; mt < MT; ++mt) {
    \\        bf16x16 a_next;
    \\        if (mt + 1u < MT) {
    \\            a_next = load_frag_const(sA_cur, a_rd2, a_rd3, (mt + 1u) * 512u);
    \\        }
    \\        #pragma unroll
    \\        for (u32 nt = 0u; nt < NT; ++nt) {
    \\            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_cur, b_f[nt], acc[mt][nt]);
    \\        }
    \\        if (mt + 1u < MT) {
    \\            a_cur = a_next;
    \\        }
    \\    }
    \\}
    \\
    \\template<u32 MT, u32 NT, u32 ROW_STEP, u32 A_LOADS, u32 B_LOADS, u32 NN_BLKS, bool TRANS_B, bool NN_USE_4X4>
    \\__device__ __forceinline__ void wmma_stage_step(
    \\    const u16* __restrict__ sA_cur,
    \\    const u16* __restrict__ sB_cur,
    \\    u16* __restrict__ sA_nxt,
    \\    u16* __restrict__ sB_nxt,
    \\    const u16*& a_base,
    \\    const u16*& b_tn_base,
    \\    const u16*& b_nn_base,
    \\    u32 a_voff,
    \\    u32 ab_lds_off0,
    \\    u64 k_row_step,
    \\    u32 N,
    \\    u64 b_nn_k_step,
    \\    const u32 (&b_nn_voff)[NN_BLKS],
    \\    const u32 (&b_nn_lds0)[NN_BLKS],
    \\    const u32 (&b_nn_lds2)[NN_BLKS],
    \\    u32 a_rd0, u32 a_rd1, u32 a_rd2, u32 a_rd3,
    \\    u32 b_rd0, u32 b_rd1, u32 b_rd2, u32 b_rd3,
    \\    f32x8 (&acc)[MT][NT]
    \\) {
    \\    bf16x16 b_f[NT];
    \\    #pragma unroll
    \\    for (u32 nt = 0u; nt < NT; ++nt) {
    \\        b_f[nt] = load_frag_const(sB_cur, b_rd0, b_rd1, nt * 512u);
    \\    }
    \\    bf16x16 a_cur = load_frag_const(sA_cur, a_rd0, a_rd1, 0u);
    \\
    \\    u32x4 a_reg[A_LOADS];
    \\    #pragma unroll
    \\    for (u32 i = 0u; i < A_LOADS; ++i) {
    \\        a_reg[i] = *reinterpret_cast<const u32x4*>((a_base + i * k_row_step) + a_voff);
    \\    }
    \\    a_base += 32u;
    \\
    \\    u32x4 b_tn_reg[B_LOADS];
    \\    u32x2 b_nn_r0[NN_BLKS], b_nn_r1[NN_BLKS], b_nn_r2[NN_BLKS], b_nn_r3[NN_BLKS];
    \\    if (TRANS_B) {
    \\        #pragma unroll
    \\        for (u32 i = 0u; i < B_LOADS; ++i) {
    \\            b_tn_reg[i] = *reinterpret_cast<const u32x4*>((b_tn_base + i * k_row_step) + a_voff);
    \\        }
    \\        b_tn_base += 32u;
    \\    } else {
    \\        const u16* bn0 = b_nn_base;
    \\        const u16* bn1 = b_nn_base + N;
    \\        const u16* bn2 = b_nn_base + (u64)2u * N;
    \\        const u16* bn3 = b_nn_base + (u64)3u * N;
    \\        #pragma unroll
    \\        for (u32 b = 0u; b < NN_BLKS; ++b) {
    \\            u32 voff = b_nn_voff[b];
    \\            b_nn_r0[b] = *reinterpret_cast<const u32x2*>(bn0 + voff);
    \\            b_nn_r1[b] = *reinterpret_cast<const u32x2*>(bn1 + voff);
    \\            if (NN_USE_4X4) {
    \\                b_nn_r2[b] = *reinterpret_cast<const u32x2*>(bn2 + voff);
    \\                b_nn_r3[b] = *reinterpret_cast<const u32x2*>(bn3 + voff);
    \\            }
    \\        }
    \\        b_nn_base += b_nn_k_step;
    \\    }
    \\
    \\    // kh = 0 WMMAs with cross-kh prefetch of kh = 1 fragments
    \\    #pragma unroll
    \\    for (u32 mt = 0u; mt < MT; ++mt) {
    \\        bf16x16 a_next = (mt + 1u < MT)
    \\            ? load_frag_const(sA_cur, a_rd0, a_rd1, (mt + 1u) * 512u)
    \\            : load_frag_const(sA_cur, a_rd2, a_rd3, 0u);
    \\        #pragma unroll
    \\        for (u32 nt = 0u; nt < NT; ++nt) {
    \\            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_cur, b_f[nt], acc[mt][nt]);
    \\            if (mt == MT - 1u) {
    \\                b_f[nt] = load_frag_const(sB_cur, b_rd2, b_rd3, nt * 512u);
    \\            }
    \\        }
    \\        a_cur = a_next;
    \\    }
    \\    // kh = 1 WMMAs (b_f[] and a_cur already prefetched!)
    \\    #pragma unroll
    \\    for (u32 mt = 0u; mt < MT; ++mt) {
    \\        bf16x16 a_next;
    \\        if (mt + 1u < MT) {
    \\            a_next = load_frag_const(sA_cur, a_rd2, a_rd3, (mt + 1u) * 512u);
    \\        }
    \\        #pragma unroll
    \\        for (u32 nt = 0u; nt < NT; ++nt) {
    \\            acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_cur, b_f[nt], acc[mt][nt]);
    \\        }
    \\        if (mt + 1u < MT) {
    \\            a_cur = a_next;
    \\        }
    \\    }
    \\
    \\    // Store prefetched global tile into NXT LDS buffer
    \\    #pragma unroll
    \\    for (u32 i = 0u; i < A_LOADS; ++i) {
    \\        *reinterpret_cast<u32x4*>(sA_nxt + ab_lds_off0 + i * (ROW_STEP * 32u)) = a_reg[i];
    \\    }
    \\    if (TRANS_B) {
    \\        #pragma unroll
    \\        for (u32 i = 0u; i < B_LOADS; ++i) {
    \\            *reinterpret_cast<u32x4*>(sB_nxt + ab_lds_off0 + i * (ROW_STEP * 32u)) = b_tn_reg[i];
    \\        }
    \\    } else {
    \\        #pragma unroll
    \\        for (u32 b = 0u; b < NN_BLKS; ++b) {
    \\            u32 l0 = b_nn_lds0[b];
    \\            u32 l2 = b_nn_lds2[b];
    \\            if (NN_USE_4X4) {
    \\                u32x2 r0 = b_nn_r0[b], r1 = b_nn_r1[b], r2 = b_nn_r2[b], r3 = b_nn_r3[b];
    \\                u32x2 t0 = { __builtin_amdgcn_perm(r1[0], r0[0], 0x05040100u), __builtin_amdgcn_perm(r3[0], r2[0], 0x05040100u) };
    \\                u32x2 t1 = { __builtin_amdgcn_perm(r1[0], r0[0], 0x07060302u), __builtin_amdgcn_perm(r3[0], r2[0], 0x07060302u) };
    \\                u32x2 t2 = { __builtin_amdgcn_perm(r1[1], r0[1], 0x05040100u), __builtin_amdgcn_perm(r3[1], r2[1], 0x05040100u) };
    \\                u32x2 t3 = { __builtin_amdgcn_perm(r1[1], r0[1], 0x07060302u), __builtin_amdgcn_perm(r3[1], r2[1], 0x07060302u) };
    \\                *reinterpret_cast<u32x2*>(sB_nxt + l0)        = t0;
    \\                *reinterpret_cast<u32x2*>(sB_nxt + l0 + 32u)  = t1;
    \\                *reinterpret_cast<u32x2*>(sB_nxt + l2)        = t2;
    \\                *reinterpret_cast<u32x2*>(sB_nxt + l2 + 32u)  = t3;
    \\            } else {
    \\                u32x2 r0 = b_nn_r0[b], r1 = b_nn_r1[b];
    \\                *reinterpret_cast<u32*>(sB_nxt + l0)        = __builtin_amdgcn_perm(r1[0], r0[0], 0x05040100u);
    \\                *reinterpret_cast<u32*>(sB_nxt + l0 + 32u)  = __builtin_amdgcn_perm(r1[0], r0[0], 0x07060302u);
    \\                *reinterpret_cast<u32*>(sB_nxt + l2)        = __builtin_amdgcn_perm(r1[1], r0[1], 0x05040100u);
    \\                *reinterpret_cast<u32*>(sB_nxt + l2 + 32u)  = __builtin_amdgcn_perm(r1[1], r0[1], 0x07060302u);
    \\            }
    \\        }
    \\    }
    \\    __syncthreads();
    \\}
    \\
    \\template<u32 BM, u32 BN, u32 WM, u32 WN, bool TRANS_B, bool OUT_F32>
    \\__device__ __forceinline__ void wmma_bf16_gemm_impl(
    \\    const u16* __restrict__ A,
    \\    const u16* __restrict__ B,
    \\    void* __restrict__ D_raw,
    \\    u32 M,
    \\    u32 N,
    \\    u32 K,
    \\    float alpha,
    \\    float beta
    \\) {
    \\    constexpr u32 THREADS = WM * WN * 32u;
    \\    constexpr u32 MT = BM / (WM * 16u);
    \\    constexpr u32 NT = BN / (WN * 16u);
    \\    constexpr u32 ROW_STEP = THREADS >> 2; // 16, 32, or 48 (always a multiple of 16)
    \\    constexpr u32 A_LOADS = BM / ROW_STEP;
    \\    constexpr u32 B_LOADS = BN / ROW_STEP;
    \\    constexpr u32 B_N4 = BN >> 2;
    \\    constexpr bool NN_USE_4X4 = (((8u * B_N4) % THREADS) == 0u);
    \\    constexpr u32 NN_BLKS_RAW = NN_USE_4X4 ? ((8u * B_N4) / THREADS) : ((16u * B_N4) / THREADS);
    \\    constexpr u32 NN_BLKS = (NN_BLKS_RAW > 0u) ? NN_BLKS_RAW : 1u;
    \\
    \\    const u32 grid_m = M / BM;
    \\    const u32 grid_n = N / BN;
    \\    const u32 bid = blockIdx.x;
    \\    if (bid >= grid_m * grid_n) return;
    \\
    \\    // L2-friendly swizzled super-tile ordering (GROUP_M = 8)
    \\    const u32 group_size = 8u;
    \\    const u32 num_pid_in_group = group_size * grid_n;
    \\    const u32 group_id = bid / num_pid_in_group;
    \\    const u32 first_m = group_id * group_size;
    \\    const u32 gm = (grid_m - first_m < group_size) ? (grid_m - first_m) : group_size;
    \\    const u32 in_group = bid - group_id * num_pid_in_group;
    \\    const u32 bm = first_m + (in_group % gm);
    \\    const u32 bn = in_group / gm;
    \\
    \\    const u32 tid = threadIdx.x;
    \\    const u32 warp_id = tid >> 5;
    \\    const u32 lane = tid & 31u;
    \\    const u32 idx16 = lane & 15u;
    \\    const u32 half = lane >> 4;
    \\    const u32 warp_m = warp_id / WN;
    \\    const u32 warp_n = warp_id - warp_m * WN;
    \\    const u32 warp_m_base = warp_m * (MT * 16u);
    \\    const u32 warp_n_base = warp_n * (NT * 16u);
    \\
    \\    __shared__ __attribute__((aligned(16))) u16 sA[2][BM * 32u];
    \\    __shared__ __attribute__((aligned(16))) u16 sB[2][BN * 32u];
    \\
    \\    // Uniform SGPR base pointers + single 32-bit VGPR offset for A and B_TN
    \\    const u32 ld_r = tid >> 2;
    \\    const u32 ld_c = tid & 3u;
    \\    const u32 a_voff = ld_r * K + (ld_c << 3);
    \\    const u32 ab_lds_off0 = (ld_r << 5) | (swizzle_c4(ld_r, ld_c) << 3);
    \\    const u64 k_row_step = (u64)ROW_STEP * K;
    \\
    \\    const u16* a_base = A + (u64)(bm * BM) * K;
    \\    const u16* b_tn_base = B + (u64)(bn * BN) * K;
    \\
    \\    // B_NN precomputed 32-bit element offsets + swizzled LDS write offsets (zero idle threads)
    \\    const u16* b_nn_base = B + (u64)(bn * BN);
    \\    const u64 b_nn_k_step = (u64)32u * N;
    \\    u32 b_nn_voff[NN_BLKS];
    \\    u32 b_nn_lds0[NN_BLKS];
    \\    u32 b_nn_lds2[NN_BLKS];
    \\    if (!TRANS_B) {
    \\        #pragma unroll
    \\        for (u32 b = 0u; b < NN_BLKS; ++b) {
    \\            u32 p = tid + b * THREADS;
    \\            u32 kp = p / B_N4;
    \\            u32 nc = p - kp * B_N4;
    \\            u32 k0 = NN_USE_4X4 ? (kp << 2) : (kp << 1);
    \\            u32 n0 = nc << 2;
    \\            u32 k_chunk = k0 >> 3;
    \\            u32 k_sub = k0 & 7u;
    \\            b_nn_voff[b] = k0 * N + n0;
    \\            b_nn_lds0[b] = (n0 << 5) | (swizzle_c4(n0, k_chunk) << 3) | k_sub;
    \\            b_nn_lds2[b] = ((n0 + 2u) << 5) | (swizzle_c4(n0 + 2u, k_chunk) << 3) | k_sub;
    \\        }
    \\    }
    \\
    \\    // Precompute swizzled LDS read offsets for k_chunk = 0,1,2,3 (constant +mt*512 / +nt*512 per tile)
    \\    const u32 a_r0 = warp_m_base + idx16;
    \\    const u32 b_r0 = warp_n_base + idx16;
    \\    const u32 a_rd0 = (a_r0 << 5) | (swizzle_c4(a_r0, 0u) << 3);
    \\    const u32 a_rd1 = (a_r0 << 5) | (swizzle_c4(a_r0, 1u) << 3);
    \\    const u32 a_rd2 = (a_r0 << 5) | (swizzle_c4(a_r0, 2u) << 3);
    \\    const u32 a_rd3 = (a_r0 << 5) | (swizzle_c4(a_r0, 3u) << 3);
    \\    const u32 b_rd0 = (b_r0 << 5) | (swizzle_c4(b_r0, 0u) << 3);
    \\    const u32 b_rd1 = (b_r0 << 5) | (swizzle_c4(b_r0, 1u) << 3);
    \\    const u32 b_rd2 = (b_r0 << 5) | (swizzle_c4(b_r0, 2u) << 3);
    \\    const u32 b_rd3 = (b_r0 << 5) | (swizzle_c4(b_r0, 3u) << 3);
    \\
    \\    f32x8 acc[MT][NT];
    \\    #pragma unroll
    \\    for (u32 mt = 0u; mt < MT; ++mt) {
    \\        #pragma unroll
    \\        for (u32 nt = 0u; nt < NT; ++nt) {
    \\            acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\        }
    \\    }
    \\
    \\    // Helper lambdas via macros/blocks: Prologue loads k=0 into stage 0
    \\    {
    \\        #pragma unroll
    \\        for (u32 i = 0u; i < A_LOADS; ++i) {
    \\            *reinterpret_cast<u32x4*>(sA[0] + ab_lds_off0 + i * (ROW_STEP * 32u)) =
    \\                *reinterpret_cast<const u32x4*>((a_base + i * k_row_step) + a_voff);
    \\        }
    \\        a_base += 32u;
    \\        if (TRANS_B) {
    \\            #pragma unroll
    \\            for (u32 i = 0u; i < B_LOADS; ++i) {
    \\                *reinterpret_cast<u32x4*>(sB[0] + ab_lds_off0 + i * (ROW_STEP * 32u)) =
    \\                    *reinterpret_cast<const u32x4*>((b_tn_base + i * k_row_step) + a_voff);
    \\            }
    \\            b_tn_base += 32u;
    \\        } else {
    \\            const u16* bn0 = b_nn_base;
    \\            const u16* bn1 = b_nn_base + N;
    \\            const u16* bn2 = b_nn_base + (u64)2u * N;
    \\            const u16* bn3 = b_nn_base + (u64)3u * N;
    \\            #pragma unroll
    \\            for (u32 b = 0u; b < NN_BLKS; ++b) {
    \\                u32 voff = b_nn_voff[b];
    \\                u32 l0 = b_nn_lds0[b];
    \\                u32 l2 = b_nn_lds2[b];
    \\                if (NN_USE_4X4) {
    \\                    u32x2 r0 = *reinterpret_cast<const u32x2*>(bn0 + voff);
    \\                    u32x2 r1 = *reinterpret_cast<const u32x2*>(bn1 + voff);
    \\                    u32x2 r2 = *reinterpret_cast<const u32x2*>(bn2 + voff);
    \\                    u32x2 r3 = *reinterpret_cast<const u32x2*>(bn3 + voff);
    \\                    u32x2 t0 = { __builtin_amdgcn_perm(r1[0], r0[0], 0x05040100u), __builtin_amdgcn_perm(r3[0], r2[0], 0x05040100u) };
    \\                    u32x2 t1 = { __builtin_amdgcn_perm(r1[0], r0[0], 0x07060302u), __builtin_amdgcn_perm(r3[0], r2[0], 0x07060302u) };
    \\                    u32x2 t2 = { __builtin_amdgcn_perm(r1[1], r0[1], 0x05040100u), __builtin_amdgcn_perm(r3[1], r2[1], 0x05040100u) };
    \\                    u32x2 t3 = { __builtin_amdgcn_perm(r1[1], r0[1], 0x07060302u), __builtin_amdgcn_perm(r3[1], r2[1], 0x07060302u) };
    \\                    *reinterpret_cast<u32x2*>(sB[0] + l0)        = t0;
    \\                    *reinterpret_cast<u32x2*>(sB[0] + l0 + 32u)  = t1;
    \\                    *reinterpret_cast<u32x2*>(sB[0] + l2)        = t2;
    \\                    *reinterpret_cast<u32x2*>(sB[0] + l2 + 32u)  = t3;
    \\                } else {
    \\                    u32x2 r0 = *reinterpret_cast<const u32x2*>(bn0 + voff);
    \\                    u32x2 r1 = *reinterpret_cast<const u32x2*>(bn1 + voff);
    \\                    *reinterpret_cast<u32*>(sB[0] + l0)        = __builtin_amdgcn_perm(r1[0], r0[0], 0x05040100u);
    \\                    *reinterpret_cast<u32*>(sB[0] + l0 + 32u)  = __builtin_amdgcn_perm(r1[0], r0[0], 0x07060302u);
    \\                    *reinterpret_cast<u32*>(sB[0] + l2)        = __builtin_amdgcn_perm(r1[1], r0[1], 0x05040100u);
    \\                    *reinterpret_cast<u32*>(sB[0] + l2 + 32u)  = __builtin_amdgcn_perm(r1[1], r0[1], 0x07060302u);
    \\                }
    \\            }
    \\            b_nn_base += b_nn_k_step;
    \\        }
    \\    }
    \\    __syncthreads();
    \\
    \\    // 2x-unrolled double-buffered K-loop (compile-time constant stage 0/1 LDS offsets)
    \\    u32 k = 32u;
    \\    for (; k + 32u < K; k += 64u) {
    \\        wmma_stage_step<MT, NT, ROW_STEP, A_LOADS, B_LOADS, NN_BLKS, TRANS_B, NN_USE_4X4>(
    \\            sA[0], sB[0], sA[1], sB[1],
    \\            a_base, b_tn_base, b_nn_base, a_voff, ab_lds_off0, k_row_step, N, b_nn_k_step,
    \\            b_nn_voff, b_nn_lds0, b_nn_lds2,
    \\            a_rd0, a_rd1, a_rd2, a_rd3, b_rd0, b_rd1, b_rd2, b_rd3, acc
    \\        );
    \\        wmma_stage_step<MT, NT, ROW_STEP, A_LOADS, B_LOADS, NN_BLKS, TRANS_B, NN_USE_4X4>(
    \\            sA[1], sB[1], sA[0], sB[0],
    \\            a_base, b_tn_base, b_nn_base, a_voff, ab_lds_off0, k_row_step, N, b_nn_k_step,
    \\            b_nn_voff, b_nn_lds0, b_nn_lds2,
    \\            a_rd0, a_rd1, a_rd2, a_rd3, b_rd0, b_rd1, b_rd2, b_rd3, acc
    \\        );
    \\    }
    \\    if (k < K) {
    \\        wmma_stage_step<MT, NT, ROW_STEP, A_LOADS, B_LOADS, NN_BLKS, TRANS_B, NN_USE_4X4>(
    \\            sA[0], sB[0], sA[1], sB[1],
    \\            a_base, b_tn_base, b_nn_base, a_voff, ab_lds_off0, k_row_step, N, b_nn_k_step,
    \\            b_nn_voff, b_nn_lds0, b_nn_lds2,
    \\            a_rd0, a_rd1, a_rd2, a_rd3, b_rd0, b_rd1, b_rd2, b_rd3, acc
    \\        );
    \\        wmma_compute_tile<MT, NT>(sA[1], sB[1], a_rd0, a_rd1, a_rd2, a_rd3, b_rd0, b_rd1, b_rd2, b_rd3, acc);
    \\    } else {
    \\        wmma_compute_tile<MT, NT>(sA[0], sB[0], a_rd0, a_rd1, a_rd2, a_rd3, b_rd0, b_rd1, b_rd2, b_rd3, acc);
    \\    }
    \\
    \\    // Coalesced epilogue store (BF16 32B/half-warp or FP32 64B full cache-line/half-warp)
    \\    const u32 m_tile_base = bm * BM + warp_m_base;
    \\    const u32 n_tile_base = bn * BN + warp_n_base;
    \\    const bool has_beta = (beta != 0.0f);
    \\    const bool scale_alpha = (alpha != 1.0f);
    \\    if (OUT_F32) {
    \\        float* Df = reinterpret_cast<float*>(D_raw);
    \\        #pragma unroll
    \\        for (u32 mt = 0u; mt < MT; ++mt) {
    \\            #pragma unroll
    \\            for (u32 nt = 0u; nt < NT; ++nt) {
    \\                const u32 n_out = n_tile_base + nt * 16u + idx16;
    \\                #pragma unroll
    \\                for (u32 r = 0u; r < 8u; ++r) {
    \\                    const u32 m_out = m_tile_base + mt * 16u + half + 2u * r;
    \\                    float val = acc[mt][nt][r];
    \\                    if (scale_alpha) val *= alpha;
    \\                    if (has_beta) val = fmaf(beta, Df[(u64)m_out * N + n_out], val);
    \\                    Df[(u64)m_out * N + n_out] = val;
    \\                }
    \\            }
    \\        }
    \\    } else {
    \\        u16* D = reinterpret_cast<u16*>(D_raw);
    \\        #pragma unroll
    \\        for (u32 mt = 0u; mt < MT; ++mt) {
    \\            #pragma unroll
    \\            for (u32 nt = 0u; nt < NT; ++nt) {
    \\                const u32 n_out = n_tile_base + nt * 16u + idx16;
    \\                #pragma unroll
    \\                for (u32 r = 0u; r < 8u; ++r) {
    \\                    const u32 m_out = m_tile_base + mt * 16u + half + 2u * r;
    \\                    float val = acc[mt][nt][r];
    \\                    if (scale_alpha) val *= alpha;
    \\                    if (has_beta) val = fmaf(beta, bf16_to_f32(D[(u64)m_out * N + n_out]), val);
    \\                    u32 b_self = (u32)f32_to_bf16(val);
    \\                    u32 b_other = __shfl_xor(b_self, 1, 32);
    \\                    if ((idx16 & 1u) == 0u) {
    \\                        *reinterpret_cast<u32*>(D + (u64)m_out * N + n_out) = b_self | (b_other << 16);
    \\                    }
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_96x96_w4_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 96u, 2u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_96x96_w4_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 96u, 2u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_96x96_w4_tn_f32(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 96u, 2u, 2u, true, true>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 2) void wmma_bf16_96x96_w6_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 96u, 2u, 3u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 2) void wmma_bf16_96x96_w6_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 96u, 2u, 3u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 1) void wmma_bf16_96x192_w6_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 192u, 2u, 3u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 1) void wmma_bf16_96x192_w6_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<96u, 192u, 2u, 3u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 1) void wmma_bf16_192x96_w6_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<192u, 96u, 3u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(192, 1) void wmma_bf16_192x96_w6_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<192u, 96u, 3u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x128_w4_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 128u, 2u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x128_w4_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 128u, 2u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x128_w4_tn_f32(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 128u, 2u, 2u, true, true>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x96_w4_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 96u, 2u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x96_w4_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 96u, 2u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(128, 2) void wmma_bf16_128x96_w4_tn_f32(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<128u, 96u, 2u, 2u, true, true>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(64, 3) void wmma_bf16_64x96_w2_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<64u, 96u, 1u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(64, 3) void wmma_bf16_64x96_w2_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<64u, 96u, 1u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(64, 3) void wmma_bf16_48x96_w2_tn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<48u, 96u, 1u, 2u, true, false>(A, B, D, M, N, K, alpha, beta);
    \\}
    \\extern "C" __global__ __launch_bounds__(64, 3) void wmma_bf16_48x96_w2_nn(const u16* A, const u16* B, void* D, u32 M, u32 N, u32 K, float alpha, float beta) {
    \\    wmma_bf16_gemm_impl<48u, 96u, 1u, 2u, false, false>(A, B, D, M, N, K, alpha, beta);
    \\}
;

const PlanKey = struct {
    dtype_a: c_int,
    dtype_b: c_int,
    dtype_c: c_int,
    dtype_d: c_int,
    compute_type: c_int,
    m: u64,
    n: u64,
    k: u64,
    trans_a: bool,
    trans_b: bool,
    batch_count: u32,
};

const CachedPlan = struct {
    desc: hipblasLtMatmulDesc_t,
    lay_first: hipblasLtMatrixLayout_t,
    lay_second: hipblasLtMatrixLayout_t,
    lay_c: hipblasLtMatrixLayout_t,
    lay_d: hipblasLtMatrixLayout_t,
    algo: MatmulAlgo,
    workspace_needed: usize,
    custom_kind: CustomWmmaKind = .none,
};

pub const HipBlasLt = struct {
    lib: std.DynLib,
    hip_ctx: *const hip.Hip,
    allocator: std.mem.Allocator,
    handle: hipblasLtHandle_t,
    workspace: ?*anyopaque,
    workspace_bytes: usize,
    ev_start: hip.hipEvent_t,
    ev_stop: hip.hipEvent_t,
    plans: std.AutoHashMap(PlanKey, CachedPlan),
    custom_wmma: CustomWmmaState = .{},

    hipblasLtCreate: FnCreate,
    hipblasLtDestroy: FnDestroy,
    hipblasLtGetVersion: FnGetVersion,
    hipblasLtMatrixLayoutCreate: FnMatrixLayoutCreate,
    hipblasLtMatrixLayoutDestroy: FnMatrixLayoutDestroy,
    hipblasLtMatrixLayoutSetAttribute: FnMatrixLayoutSetAttribute,
    hipblasLtMatmulDescCreate: FnMatmulDescCreate,
    hipblasLtMatmulDescDestroy: FnMatmulDescDestroy,
    hipblasLtMatmulDescSetAttribute: FnMatmulDescSetAttribute,
    hipblasLtMatmulPreferenceCreate: FnMatmulPreferenceCreate,
    hipblasLtMatmulPreferenceDestroy: FnMatmulPreferenceDestroy,
    hipblasLtMatmulPreferenceSetAttribute: FnMatmulPreferenceSetAttribute,
    hipblasLtMatmulAlgoGetHeuristic: FnMatmulAlgoGetHeuristic,
    hipblasLtMatmul: FnMatmul,

    pub fn init(allocator: std.mem.Allocator, hip_ctx: *const hip.Hip, workspace_bytes: usize) (Error || hip.Error)!HipBlasLt {
        var lib_opt: ?std.DynLib = null;
        for (LIB_CANDIDATES) |path| {
            if (std.DynLib.open(path)) |opened| {
                lib_opt = opened;
                break;
            } else |_| {}
        }
        var lib = lib_opt orelse return Error.HipBlasLtLibraryNotFound;
        errdefer lib.close();

        const fn_create = try loadSym(&lib, FnCreate, "hipblasLtCreate");
        const fn_destroy = try loadSym(&lib, FnDestroy, "hipblasLtDestroy");

        var handle: hipblasLtHandle_t = null;
        try checkStatus(fn_create(&handle), "hipblasLtCreate");
        errdefer _ = fn_destroy(handle);

        const ws_ptr: ?*anyopaque = if (workspace_bytes > 0) try hip_ctx.malloc(workspace_bytes) else null;
        errdefer if (ws_ptr != null) hip_ctx.free(ws_ptr) catch {};

        const ev_start: hip.hipEvent_t = hip_ctx.eventCreate(hip.hipEventDefault) catch null;
        errdefer if (ev_start != null) hip_ctx.eventDestroy(ev_start) catch {};
        const ev_stop: hip.hipEvent_t = hip_ctx.eventCreate(hip.hipEventDefault) catch null;
        errdefer if (ev_stop != null) hip_ctx.eventDestroy(ev_stop) catch {};

        var blas = HipBlasLt{
            .hip_ctx = hip_ctx,
            .allocator = allocator,
            .handle = handle,
            .workspace = ws_ptr,
            .workspace_bytes = workspace_bytes,
            .ev_start = ev_start,
            .ev_stop = ev_stop,
            .plans = std.AutoHashMap(PlanKey, CachedPlan).init(allocator),
            .hipblasLtCreate = fn_create,
            .hipblasLtDestroy = fn_destroy,
            .hipblasLtGetVersion = try loadSym(&lib, FnGetVersion, "hipblasLtGetVersion"),
            .hipblasLtMatrixLayoutCreate = try loadSym(&lib, FnMatrixLayoutCreate, "hipblasLtMatrixLayoutCreate"),
            .hipblasLtMatrixLayoutDestroy = try loadSym(&lib, FnMatrixLayoutDestroy, "hipblasLtMatrixLayoutDestroy"),
            .hipblasLtMatrixLayoutSetAttribute = try loadSym(&lib, FnMatrixLayoutSetAttribute, "hipblasLtMatrixLayoutSetAttribute"),
            .hipblasLtMatmulDescCreate = try loadSym(&lib, FnMatmulDescCreate, "hipblasLtMatmulDescCreate"),
            .hipblasLtMatmulDescDestroy = try loadSym(&lib, FnMatmulDescDestroy, "hipblasLtMatmulDescDestroy"),
            .hipblasLtMatmulDescSetAttribute = try loadSym(&lib, FnMatmulDescSetAttribute, "hipblasLtMatmulDescSetAttribute"),
            .hipblasLtMatmulPreferenceCreate = try loadSym(&lib, FnMatmulPreferenceCreate, "hipblasLtMatmulPreferenceCreate"),
            .hipblasLtMatmulPreferenceDestroy = try loadSym(&lib, FnMatmulPreferenceDestroy, "hipblasLtMatmulPreferenceDestroy"),
            .hipblasLtMatmulPreferenceSetAttribute = try loadSym(&lib, FnMatmulPreferenceSetAttribute, "hipblasLtMatmulPreferenceSetAttribute"),
            .hipblasLtMatmulAlgoGetHeuristic = try loadSym(&lib, FnMatmulAlgoGetHeuristic, "hipblasLtMatmulAlgoGetHeuristic"),
            .hipblasLtMatmul = try loadSym(&lib, FnMatmul, "hipblasLtMatmul"),
            .lib = lib,
        };
        blas.prewarmTensileFamilies();
        return blas;
    }

    /// Pre-load ROCm hipBLASLt/Tensile code-object families (NN/TN/NT for BF16 & FP32)
    /// once during init() using slices of the existing workspace so the first backward/
    /// transposed GEMM never stalls on lazy library loading, and pre-autotune core
    /// small-M (T=128/148) real-model E2E shapes with zero extra VRAM.
    fn preAutotuneShape(
        self: *HipBlasLt,
        key: PlanKey,
        a_ptr: ?*const anyopaque,
        b_ptr: ?*const anyopaque,
        d_ptr: ?*anyopaque,
        ws_sub: ?*anyopaque,
        ws_sub_bytes: usize,
        max_cands: usize,
    ) void {
        if (self.plans.contains(key)) return;

        var desc: hipblasLtMatmulDesc_t = null;
        if (self.hipblasLtMatmulDescCreate(&desc, key.compute_type, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return;
        var keep_plan = false;
        defer if (!keep_plan) {
            _ = self.hipblasLtMatmulDescDestroy(desc);
        };

        var op_first: c_int = @intFromEnum(if (key.trans_b) Operation.T else Operation.N);
        var op_second: c_int = @intFromEnum(if (key.trans_a) Operation.T else Operation.N);
        if (self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSA), &op_first, @sizeOf(c_int)) != HIPBLAS_STATUS_SUCCESS) return;
        if (self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSB), &op_second, @sizeOf(c_int)) != HIPBLAS_STATUS_SUCCESS) return;

        const b_rows: u64 = if (key.trans_b) key.k else key.n;
        const b_cols: u64 = if (key.trans_b) key.n else key.k;
        const b_ld: i64 = @intCast(b_rows);

        const a_rows: u64 = if (key.trans_a) key.m else key.k;
        const a_cols: u64 = if (key.trans_a) key.k else key.m;
        const a_ld: i64 = @intCast(a_rows);

        const c_rows: u64 = key.n;
        const c_cols: u64 = key.m;
        const c_ld: i64 = @intCast(c_rows);

        var lay_first: hipblasLtMatrixLayout_t = null;
        var lay_second: hipblasLtMatrixLayout_t = null;
        var lay_c: hipblasLtMatrixLayout_t = null;
        var lay_d: hipblasLtMatrixLayout_t = null;

        if (self.hipblasLtMatrixLayoutCreate(&lay_first, key.dtype_b, b_rows, b_cols, b_ld) != HIPBLAS_STATUS_SUCCESS) return;
        defer if (!keep_plan) {
            _ = self.hipblasLtMatrixLayoutDestroy(lay_first);
        };
        if (self.hipblasLtMatrixLayoutCreate(&lay_second, key.dtype_a, a_rows, a_cols, a_ld) != HIPBLAS_STATUS_SUCCESS) return;
        defer if (!keep_plan) {
            _ = self.hipblasLtMatrixLayoutDestroy(lay_second);
        };
        if (self.hipblasLtMatrixLayoutCreate(&lay_c, key.dtype_c, c_rows, c_cols, c_ld) != HIPBLAS_STATUS_SUCCESS) return;
        defer if (!keep_plan) {
            _ = self.hipblasLtMatrixLayoutDestroy(lay_c);
        };
        if (key.dtype_d == key.dtype_c) {
            lay_d = lay_c;
        } else {
            if (self.hipblasLtMatrixLayoutCreate(&lay_d, key.dtype_d, c_rows, c_cols, c_ld) != HIPBLAS_STATUS_SUCCESS) return;
        }
        defer if (!keep_plan and lay_d != lay_c) {
            _ = self.hipblasLtMatrixLayoutDestroy(lay_d);
        };

        var pref: hipblasLtMatmulPreference_t = null;
        if (self.hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return;
        defer _ = self.hipblasLtMatmulPreferenceDestroy(pref);
        var max_ws: u64 = ws_sub_bytes;
        if (self.hipblasLtMatmulPreferenceSetAttribute(pref, @intFromEnum(MatmulPrefAttr.MAX_WORKSPACE_BYTES), &max_ws, @sizeOf(u64)) != HIPBLAS_STATUS_SUCCESS) return;

        var results: [128]MatmulHeuristicResult = undefined;
        var returned_count: c_int = 0;
        const req_count: c_int = @intCast(@min(max_cands, results.len));
        if (self.hipblasLtMatmulAlgoGetHeuristic(
            self.handle,
            desc,
            lay_first,
            lay_second,
            lay_c,
            lay_d,
            pref,
            req_count,
            &results,
            &returned_count,
        ) != HIPBLAS_STATUS_SUCCESS or returned_count <= 0) return;

        const n_ret: usize = @min(@as(usize, @intCast(returned_count)), @as(usize, @intCast(req_count)));
        var best_idx: usize = 0;
        var found_valid = false;
        var best_ms: f32 = std.math.inf(f32);
        var alpha_v: f32 = 1.0;
        var beta_v: f32 = 0.0;

        for (0..n_ret) |i| {
            if (results[i].state != HIPBLAS_STATUS_SUCCESS or results[i].workspace_size > ws_sub_bytes) continue;
            if (!found_valid) {
                best_idx = i;
                found_valid = true;
            }
            const algo_ptr = &results[i].algo;

            if (self.hipblasLtMatmul(
                self.handle,
                desc,
                &alpha_v,
                b_ptr,
                lay_first,
                a_ptr,
                lay_second,
                &beta_v,
                d_ptr,
                lay_c,
                d_ptr,
                lay_d,
                algo_ptr,
                ws_sub,
                ws_sub_bytes,
                null,
            ) != HIPBLAS_STATUS_SUCCESS) continue;

            self.hip_ctx.eventRecord(self.ev_start, null) catch continue;
            var ok = true;
            for (0..2) |_| {
                if (self.hipblasLtMatmul(
                    self.handle,
                    desc,
                    &alpha_v,
                    b_ptr,
                    lay_first,
                    a_ptr,
                    lay_second,
                    &beta_v,
                    d_ptr,
                    lay_c,
                    d_ptr,
                    lay_d,
                    algo_ptr,
                    ws_sub,
                    ws_sub_bytes,
                    null,
                ) != HIPBLAS_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            self.hip_ctx.eventRecord(self.ev_stop, null) catch continue;
            self.hip_ctx.eventSynchronize(self.ev_stop) catch continue;
            const elapsed_ms = self.hip_ctx.eventElapsedTime(self.ev_start, self.ev_stop) catch continue;
            if (elapsed_ms > 0.0 and elapsed_ms < best_ms) {
                best_ms = elapsed_ms;
                best_idx = i;
            }
        }

        if (!found_valid) return;
        const plan = CachedPlan{
            .desc = desc,
            .lay_first = lay_first,
            .lay_second = lay_second,
            .lay_c = lay_c,
            .lay_d = lay_d,
            .algo = results[best_idx].algo,
            .workspace_needed = results[best_idx].workspace_size,
        };
        self.plans.put(key, plan) catch return;
        keep_plan = true;
    }

    fn prewarmTensileFamilies(self: *HipBlasLt) void {
        const ws = self.workspace orelse return;
        if (self.workspace_bytes < 64 * 1024) return;

        self.hip_ctx.memset(ws, 0, 4096) catch return;
        const a_ptr: ?*const anyopaque = ws;
        const b_ptr: ?*const anyopaque = hip.ptrAdd(ws, 1024);
        const d_ptr: ?*anyopaque = hip.ptrAdd(ws, 2048);
        const ws_sub: ?*anyopaque = hip.ptrAdd(ws, 4096);
        const ws_sub_bytes: usize = self.workspace_bytes - 4096;

        const WarmCase = struct {
            dtype_in: DataType,
            dtype_out: DataType,
            trans_a: bool,
            trans_b: bool,
        };
        const cases = [_]WarmCase{
            .{ .dtype_in = .R_16BF, .dtype_out = .R_16BF, .trans_a = false, .trans_b = false },
            .{ .dtype_in = .R_16BF, .dtype_out = .R_16BF, .trans_a = false, .trans_b = true },
            .{ .dtype_in = .R_16BF, .dtype_out = .R_16BF, .trans_a = true, .trans_b = false },
            .{ .dtype_in = .R_16BF, .dtype_out = .R_32F, .trans_a = false, .trans_b = false },
            .{ .dtype_in = .R_16BF, .dtype_out = .R_32F, .trans_a = false, .trans_b = true },
            .{ .dtype_in = .R_32F, .dtype_out = .R_32F, .trans_a = false, .trans_b = false },
        };

        var pref: hipblasLtMatmulPreference_t = null;
        if (self.hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) return;
        defer _ = self.hipblasLtMatmulPreferenceDestroy(pref);
        var max_ws: u64 = ws_sub_bytes;
        _ = self.hipblasLtMatmulPreferenceSetAttribute(pref, @intFromEnum(MatmulPrefAttr.MAX_WORKSPACE_BYTES), &max_ws, @sizeOf(u64));

        var alpha_v: f32 = 1.0;
        var beta_v: f32 = 0.0;
        for (cases) |c| {
            var desc: hipblasLtMatmulDesc_t = null;
            if (self.hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) continue;
            defer _ = self.hipblasLtMatmulDescDestroy(desc);

            var op_first: c_int = @intFromEnum(if (c.trans_b) Operation.T else Operation.N);
            var op_second: c_int = @intFromEnum(if (c.trans_a) Operation.T else Operation.N);
            if (self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSA), &op_first, @sizeOf(c_int)) != HIPBLAS_STATUS_SUCCESS) continue;
            if (self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSB), &op_second, @sizeOf(c_int)) != HIPBLAS_STATUS_SUCCESS) continue;

            var lay_first: hipblasLtMatrixLayout_t = null;
            var lay_second: hipblasLtMatrixLayout_t = null;
            var lay_c: hipblasLtMatrixLayout_t = null;
            if (self.hipblasLtMatrixLayoutCreate(&lay_first, @intFromEnum(c.dtype_in), 16, 16, 16) != HIPBLAS_STATUS_SUCCESS) continue;
            defer _ = self.hipblasLtMatrixLayoutDestroy(lay_first);
            if (self.hipblasLtMatrixLayoutCreate(&lay_second, @intFromEnum(c.dtype_in), 16, 16, 16) != HIPBLAS_STATUS_SUCCESS) continue;
            defer _ = self.hipblasLtMatrixLayoutDestroy(lay_second);
            if (self.hipblasLtMatrixLayoutCreate(&lay_c, @intFromEnum(c.dtype_out), 16, 16, 16) != HIPBLAS_STATUS_SUCCESS) continue;
            defer _ = self.hipblasLtMatrixLayoutDestroy(lay_c);

            var res: [1]MatmulHeuristicResult = undefined;
            var ret_cnt: c_int = 0;
            if (self.hipblasLtMatmulAlgoGetHeuristic(self.handle, desc, lay_first, lay_second, lay_c, lay_c, pref, 1, &res, &ret_cnt) != HIPBLAS_STATUS_SUCCESS or ret_cnt <= 0) continue;

            _ = self.hipblasLtMatmul(
                self.handle,
                desc,
                &alpha_v,
                b_ptr,
                lay_first,
                a_ptr,
                lay_second,
                &beta_v,
                d_ptr,
                lay_c,
                d_ptr,
                lay_c,
                &res[0].algo,
                ws_sub,
                ws_sub_bytes,
                null,
            );
        }
        self.hip_ctx.streamSynchronize(null) catch {};

        // Pre-autotune core small-M Inkling-2-Mini E2E dense GEMMs (T=128 prefill/fwd_only
        // & T=148 ELM fwdbwd) directly inside the existing 32+ MiB workspace (0 extra VRAM).
        const PRE_SCRATCH_BYTES: usize = 18 * 1024 * 1024;
        if (self.workspace_bytes >= 32 * 1024 * 1024 and self.ev_start != null and self.ev_stop != null) {
            self.hip_ctx.memset(ws, 0, PRE_SCRATCH_BYTES) catch return;
            const pa: ?*const anyopaque = ws;
            const pb: ?*const anyopaque = hip.ptrAdd(ws, 1 * 1024 * 1024);
            const pd: ?*anyopaque = hip.ptrAdd(ws, 16 * 1024 * 1024);
            const pws: ?*anyopaque = hip.ptrAdd(ws, PRE_SCRATCH_BYTES);
            const pws_bytes: usize = self.workspace_bytes - PRE_SCRATCH_BYTES;

            const PreShape = struct {
                dtype_out: DataType,
                m: u64,
                n: u64,
                k: u64,
                trans_b: bool,
            };
            const e2e_shapes = [_]PreShape{
                // T=128 prefill & forward_only
                .{ .dtype_out = .R_16BF, .m = 128, .n = 3072, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 128, .n = 1024, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 128, .n = 2304, .k = 3072, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 128, .n = 384, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_32F, .m = 128, .n = 128, .k = 2304, .trans_b = true },
                // T=148 ELM forward + backward (128 + K=20 soft prompt)
                .{ .dtype_out = .R_16BF, .m = 148, .n = 3072, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 1024, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 2304, .k = 3072, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 384, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_32F, .m = 148, .n = 128, .k = 2304, .trans_b = true },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 3072, .k = 2304, .trans_b = false },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 2304, .k = 3072, .trans_b = false },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 2304, .k = 1024, .trans_b = false },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 2304, .k = 384, .trans_b = false },
                .{ .dtype_out = .R_16BF, .m = 148, .n = 2304, .k = 128, .trans_b = false },
            };
            for (e2e_shapes) |s| {
                const key = PlanKey{
                    .dtype_a = HIP_R_16BF,
                    .dtype_b = HIP_R_16BF,
                    .dtype_c = @intFromEnum(s.dtype_out),
                    .dtype_d = @intFromEnum(s.dtype_out),
                    .compute_type = HIPBLAS_COMPUTE_32F,
                    .m = s.m,
                    .n = s.n,
                    .k = s.k,
                    .trans_a = false,
                    .trans_b = s.trans_b,
                    .batch_count = 1,
                };
                self.preAutotuneShape(key, pa, pb, pd, pws, pws_bytes, 96);
            }
            self.hip_ctx.streamSynchronize(null) catch {};
        }
    }

    pub fn deinit(self: *HipBlasLt) void {
        if (self.custom_wmma.mod != null) {
            self.hip_ctx.moduleUnload(self.custom_wmma.mod) catch {};
            self.custom_wmma.mod = null;
        }
        var it = self.plans.valueIterator();
        while (it.next()) |plan| {
            _ = self.hipblasLtMatrixLayoutDestroy(plan.lay_first);
            _ = self.hipblasLtMatrixLayoutDestroy(plan.lay_second);
            _ = self.hipblasLtMatrixLayoutDestroy(plan.lay_c);
            if (plan.lay_d != plan.lay_c) {
                _ = self.hipblasLtMatrixLayoutDestroy(plan.lay_d);
            }
            _ = self.hipblasLtMatmulDescDestroy(plan.desc);
        }
        self.plans.deinit();
        if (self.ev_stop != null) {
            self.hip_ctx.eventDestroy(self.ev_stop) catch {};
            self.ev_stop = null;
        }
        if (self.ev_start != null) {
            self.hip_ctx.eventDestroy(self.ev_start) catch {};
            self.ev_start = null;
        }
        if (self.workspace != null) {
            self.hip_ctx.free(self.workspace) catch {};
            self.workspace = null;
        }
        _ = self.hipblasLtDestroy(self.handle);
        self.lib.close();
    }

    fn ensureCustomWmmaLoaded(self: *HipBlasLt) bool {
        if (self.custom_wmma.initialized) return !self.custom_wmma.failed;
        self.custom_wmma.initialized = true;

        var rtc = hiprtc.HipRtc.init() catch {
            self.custom_wmma.failed = true;
            return false;
        };
        defer rtc.deinit();

        const mod = rtc.compileAndLoad(
            self.hip_ctx,
            self.allocator,
            CUSTOM_WMMA_GEMM_HIP_SRC,
            "wmma_bf16_gemm_96cu_v2.hip",
            &.{},
        ) catch {
            self.custom_wmma.failed = true;
            return false;
        };

        self.custom_wmma.mod = mod;
        const FnEntry = struct { name: [:0]const u8, dst: *hip.hipFunction_t };
        const entries = [_]FnEntry{
            .{ .name = "wmma_bf16_96x96_w4_tn", .dst = &self.custom_wmma.fn_96x96_w4_tn },
            .{ .name = "wmma_bf16_96x96_w4_nn", .dst = &self.custom_wmma.fn_96x96_w4_nn },
            .{ .name = "wmma_bf16_96x96_w4_tn_f32", .dst = &self.custom_wmma.fn_96x96_w4_tn_f32 },
            .{ .name = "wmma_bf16_96x96_w6_tn", .dst = &self.custom_wmma.fn_96x96_w6_tn },
            .{ .name = "wmma_bf16_96x96_w6_nn", .dst = &self.custom_wmma.fn_96x96_w6_nn },
            .{ .name = "wmma_bf16_96x192_w6_tn", .dst = &self.custom_wmma.fn_96x192_w6_tn },
            .{ .name = "wmma_bf16_96x192_w6_nn", .dst = &self.custom_wmma.fn_96x192_w6_nn },
            .{ .name = "wmma_bf16_192x96_w6_tn", .dst = &self.custom_wmma.fn_192x96_w6_tn },
            .{ .name = "wmma_bf16_192x96_w6_nn", .dst = &self.custom_wmma.fn_192x96_w6_nn },
            .{ .name = "wmma_bf16_128x128_w4_tn", .dst = &self.custom_wmma.fn_128x128_w4_tn },
            .{ .name = "wmma_bf16_128x128_w4_nn", .dst = &self.custom_wmma.fn_128x128_w4_nn },
            .{ .name = "wmma_bf16_128x128_w4_tn_f32", .dst = &self.custom_wmma.fn_128x128_w4_tn_f32 },
            .{ .name = "wmma_bf16_128x96_w4_tn", .dst = &self.custom_wmma.fn_128x96_w4_tn },
            .{ .name = "wmma_bf16_128x96_w4_nn", .dst = &self.custom_wmma.fn_128x96_w4_nn },
            .{ .name = "wmma_bf16_128x96_w4_tn_f32", .dst = &self.custom_wmma.fn_128x96_w4_tn_f32 },
            .{ .name = "wmma_bf16_64x96_w2_tn", .dst = &self.custom_wmma.fn_64x96_w2_tn },
            .{ .name = "wmma_bf16_64x96_w2_nn", .dst = &self.custom_wmma.fn_64x96_w2_nn },
            .{ .name = "wmma_bf16_48x96_w2_tn", .dst = &self.custom_wmma.fn_48x96_w2_tn },
            .{ .name = "wmma_bf16_48x96_w2_nn", .dst = &self.custom_wmma.fn_48x96_w2_nn },
        };
        for (entries) |e| {
            e.dst.* = self.hip_ctx.moduleGetFunction(mod, e.name) catch {
                self.hip_ctx.moduleUnload(mod) catch {};
                self.custom_wmma.mod = null;
                self.custom_wmma.failed = true;
                return false;
            };
        }
        return true;
    }

    fn customWmmaFnAndSpec(self: *const HipBlasLt, kind: CustomWmmaKind, trans_b: bool, out_f32: bool) ?struct { func: hip.hipFunction_t, bm: u64, bn: u64, threads: u32 } {
        if (out_f32) {
            if (!trans_b) return null;
            return switch (kind) {
                .t96x96_w4 => .{ .func = self.custom_wmma.fn_96x96_w4_tn_f32, .bm = 96, .bn = 96, .threads = 128 },
                .t128x128_w4 => .{ .func = self.custom_wmma.fn_128x128_w4_tn_f32, .bm = 128, .bn = 128, .threads = 128 },
                .t128x96_w4 => .{ .func = self.custom_wmma.fn_128x96_w4_tn_f32, .bm = 128, .bn = 96, .threads = 128 },
                else => null,
            };
        }
        return switch (kind) {
            .none => null,
            .t96x96_w4 => .{ .func = if (trans_b) self.custom_wmma.fn_96x96_w4_tn else self.custom_wmma.fn_96x96_w4_nn, .bm = 96, .bn = 96, .threads = 128 },
            .t96x96_w6 => .{ .func = if (trans_b) self.custom_wmma.fn_96x96_w6_tn else self.custom_wmma.fn_96x96_w6_nn, .bm = 96, .bn = 96, .threads = 192 },
            .t96x192_w6 => .{ .func = if (trans_b) self.custom_wmma.fn_96x192_w6_tn else self.custom_wmma.fn_96x192_w6_nn, .bm = 96, .bn = 192, .threads = 192 },
            .t192x96_w6 => .{ .func = if (trans_b) self.custom_wmma.fn_192x96_w6_tn else self.custom_wmma.fn_192x96_w6_nn, .bm = 192, .bn = 96, .threads = 192 },
            .t128x128_w4 => .{ .func = if (trans_b) self.custom_wmma.fn_128x128_w4_tn else self.custom_wmma.fn_128x128_w4_nn, .bm = 128, .bn = 128, .threads = 128 },
            .t128x96_w4 => .{ .func = if (trans_b) self.custom_wmma.fn_128x96_w4_tn else self.custom_wmma.fn_128x96_w4_nn, .bm = 128, .bn = 96, .threads = 128 },
            .t64x96_w2 => .{ .func = if (trans_b) self.custom_wmma.fn_64x96_w2_tn else self.custom_wmma.fn_64x96_w2_nn, .bm = 64, .bn = 96, .threads = 64 },
            .t48x96_w2 => .{ .func = if (trans_b) self.custom_wmma.fn_48x96_w2_tn else self.custom_wmma.fn_48x96_w2_nn, .bm = 48, .bn = 96, .threads = 64 },
        };
    }

    fn launchCustomWmma(
        self: *const HipBlasLt,
        kind: CustomWmmaKind,
        trans_b: bool,
        out_f32: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: *const anyopaque,
        b_ptr: *const anyopaque,
        beta: f32,
        d_ptr: *anyopaque,
        stream: hip.hipStream_t,
    ) bool {
        const info = self.customWmmaFnAndSpec(kind, trans_b, out_f32) orelse return false;
        if (info.func == null) return false;
        if (m == 0 or n == 0 or k < 32 or k > 4_000_000 or n > 4_000_000) return false;
        if ((m % info.bm) != 0 or (n % info.bn) != 0 or (k % 32) != 0) return false;

        const grid_m = m / info.bm;
        const grid_n = n / info.bn;
        const total_blocks = grid_m * grid_n;
        if (total_blocks == 0 or total_blocks > std.math.maxInt(u32)) return false;

        var a_p = a_ptr;
        var b_p = b_ptr;
        var d_p = d_ptr;
        var m_u: u32 = @intCast(m);
        var n_u: u32 = @intCast(n);
        var k_u: u32 = @intCast(k);
        var alpha_v: f32 = alpha;
        var beta_v: f32 = beta;
        var params = [_]?*anyopaque{
            @ptrCast(&a_p),
            @ptrCast(&b_p),
            @ptrCast(&d_p),
            @ptrCast(&m_u),
            @ptrCast(&n_u),
            @ptrCast(&k_u),
            @ptrCast(&alpha_v),
            @ptrCast(&beta_v),
        };
        self.hip_ctx.launchKernel(
            info.func,
            .{ @intCast(total_blocks), 1, 1 },
            .{ info.threads, 1, 1 },
            0,
            stream,
            &params,
        ) catch return false;
        return true;
    }

    pub fn getVersion(self: *const HipBlasLt) Error!c_int {
        var ver: c_int = 0;
        try checkStatus(self.hipblasLtGetVersion(self.handle, &ver), "hipblasLtGetVersion");
        return ver;
    }

    fn getOrCreateRowMajorPlan(
        self: *HipBlasLt,
        key: PlanKey,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        b_ptr: ?*const anyopaque,
        beta: f32,
        c_ptr: ?*const anyopaque,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!*const CachedPlan {
        if (self.plans.getPtr(key)) |existing| {
            return existing;
        }

        // Row-major D[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] + beta * C[m, n]
        // Taking transpose: D^T[n, m] = op(B)^T[n, k] @ op(A)^T[k, m]
        // Every row-major [R, C] buffer is identical in memory to col-major [C, R] with ld = C.
        // Thus col-major first operand = B_col, second operand = A_col, output = D_col[n, m].
        var desc: hipblasLtMatmulDesc_t = null;
        try checkStatus(self.hipblasLtMatmulDescCreate(&desc, key.compute_type, HIP_R_32F), "hipblasLtMatmulDescCreate");
        errdefer _ = self.hipblasLtMatmulDescDestroy(desc);

        var op_first: c_int = @intFromEnum(if (key.trans_b) Operation.T else Operation.N);
        var op_second: c_int = @intFromEnum(if (key.trans_a) Operation.T else Operation.N);
        try checkStatus(self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSA), &op_first, @sizeOf(c_int)), "MatmulDescSet(TRANSA)");
        try checkStatus(self.hipblasLtMatmulDescSetAttribute(desc, @intFromEnum(MatmulDescAttr.TRANSB), &op_second, @sizeOf(c_int)), "MatmulDescSet(TRANSB)");

        // B_col: if !trans_b, B is row-major [k, n] -> col-major [n, k], ld = n
        //        if  trans_b, B is row-major [n, k] -> col-major [k, n], ld = k
        const b_rows: u64 = if (key.trans_b) key.k else key.n;
        const b_cols: u64 = if (key.trans_b) key.n else key.k;
        const b_ld: i64 = @intCast(b_rows);

        // A_col: if !trans_a, A is row-major [m, k] -> col-major [k, m], ld = k
        //        if  trans_a, A is row-major [k, m] -> col-major [m, k], ld = m
        const a_rows: u64 = if (key.trans_a) key.m else key.k;
        const a_cols: u64 = if (key.trans_a) key.k else key.m;
        const a_ld: i64 = @intCast(a_rows);

        // C_col / D_col: row-major [m, n] -> col-major [n, m], ld = n
        const c_rows: u64 = key.n;
        const c_cols: u64 = key.m;
        const c_ld: i64 = @intCast(c_rows);

        var lay_first: hipblasLtMatrixLayout_t = null;
        var lay_second: hipblasLtMatrixLayout_t = null;
        var lay_c: hipblasLtMatrixLayout_t = null;
        var lay_d: hipblasLtMatrixLayout_t = null;

        try checkStatus(self.hipblasLtMatrixLayoutCreate(&lay_first, key.dtype_b, b_rows, b_cols, b_ld), "MatrixLayoutCreate(B)");
        errdefer _ = self.hipblasLtMatrixLayoutDestroy(lay_first);
        try checkStatus(self.hipblasLtMatrixLayoutCreate(&lay_second, key.dtype_a, a_rows, a_cols, a_ld), "MatrixLayoutCreate(A)");
        errdefer _ = self.hipblasLtMatrixLayoutDestroy(lay_second);
        try checkStatus(self.hipblasLtMatrixLayoutCreate(&lay_c, key.dtype_c, c_rows, c_cols, c_ld), "MatrixLayoutCreate(C)");
        errdefer _ = self.hipblasLtMatrixLayoutDestroy(lay_c);
        if (key.dtype_d == key.dtype_c) {
            lay_d = lay_c;
        } else {
            try checkStatus(self.hipblasLtMatrixLayoutCreate(&lay_d, key.dtype_d, c_rows, c_cols, c_ld), "MatrixLayoutCreate(D)");
        }
        errdefer if (lay_d != lay_c) {
            _ = self.hipblasLtMatrixLayoutDestroy(lay_d);
        };

        if (key.batch_count > 1) {
            var bc: c_int = @intCast(key.batch_count);
            var stride_b: i64 = @intCast(b_rows * b_cols);
            var stride_a: i64 = @intCast(a_rows * a_cols);
            var stride_c: i64 = @intCast(c_rows * c_cols);
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_first, @intFromEnum(MatrixLayoutAttr.BATCH_COUNT), &bc, @sizeOf(c_int)), "LayoutSet(B,BATCH)");
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_first, @intFromEnum(MatrixLayoutAttr.STRIDED_BATCH_OFFSET), &stride_b, @sizeOf(i64)), "LayoutSet(B,STRIDE)");
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_second, @intFromEnum(MatrixLayoutAttr.BATCH_COUNT), &bc, @sizeOf(c_int)), "LayoutSet(A,BATCH)");
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_second, @intFromEnum(MatrixLayoutAttr.STRIDED_BATCH_OFFSET), &stride_a, @sizeOf(i64)), "LayoutSet(A,STRIDE)");
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_c, @intFromEnum(MatrixLayoutAttr.BATCH_COUNT), &bc, @sizeOf(c_int)), "LayoutSet(C,BATCH)");
            try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_c, @intFromEnum(MatrixLayoutAttr.STRIDED_BATCH_OFFSET), &stride_c, @sizeOf(i64)), "LayoutSet(C,STRIDE)");
            if (lay_d != lay_c) {
                try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_d, @intFromEnum(MatrixLayoutAttr.BATCH_COUNT), &bc, @sizeOf(c_int)), "LayoutSet(D,BATCH)");
                try checkStatus(self.hipblasLtMatrixLayoutSetAttribute(lay_d, @intFromEnum(MatrixLayoutAttr.STRIDED_BATCH_OFFSET), &stride_c, @sizeOf(i64)), "LayoutSet(D,STRIDE)");
            }
        }

        var pref: hipblasLtMatmulPreference_t = null;
        try checkStatus(self.hipblasLtMatmulPreferenceCreate(&pref), "MatmulPreferenceCreate");
        defer _ = self.hipblasLtMatmulPreferenceDestroy(pref);

        var max_ws: u64 = self.workspace_bytes;
        try checkStatus(self.hipblasLtMatmulPreferenceSetAttribute(pref, @intFromEnum(MatmulPrefAttr.MAX_WORKSPACE_BYTES), &max_ws, @sizeOf(u64)), "MatmulPrefSet(MAX_WS)");

        // Targeted heuristic autotuning strictly for canonical aligned GEMM shapes
        // (Chunked CE-30 m=1024 V=201024; canonical chunk prefill/training m % 128 == 0;
        // and full-sequence forward Attn/router projections). Never runs on arbitrary
        // Zipfian MoE expert counts (`m_e % 128 != 0`) or arbitrary prompt tails so real
        // long-context prompts never stall on 256-candidate live autotuning!
        const work: u128 = @as(u128, key.m) * @as(u128, key.n) * @as(u128, key.k) * @as(u128, key.batch_count);
        const is_canonical_m: bool = (key.m % 128 == 0) or (key.n >= 65536) or (key.k >= 65536);
        const is_target_shape: bool =
            (key.m >= 512 and key.m <= 4096 and is_canonical_m and (key.n >= 65536 or key.k >= 65536 or work >= 500_000_000)) or
            (key.m > 4096 and (!key.trans_b or key.n <= 128) and work >= 500_000_000);
        const ptrs_safe: bool = a_ptr != null and b_ptr != null and d_ptr != null and
            @intFromPtr(a_ptr.?) != @intFromPtr(d_ptr.?) and
            @intFromPtr(b_ptr.?) != @intFromPtr(d_ptr.?);
        const want_autotune: bool = is_target_shape and
            beta == 0.0 and
            ptrs_safe and
            self.ev_start != null and
            self.ev_stop != null;

        var results: [256]MatmulHeuristicResult = undefined;
        var returned_count: c_int = 0;
        const req_count: c_int = if (want_autotune) @intCast(results.len) else 8;
        try checkStatus(
            self.hipblasLtMatmulAlgoGetHeuristic(
                self.handle,
                desc,
                lay_first,
                lay_second,
                lay_c,
                lay_d,
                pref,
                req_count,
                &results,
                &returned_count,
            ),
            "hipblasLtMatmulAlgoGetHeuristic",
        );
        if (returned_count <= 0) {
            return Error.HipBlasLtNoAlgorithmFound;
        }

        const n_ret: usize = @min(@as(usize, @intCast(returned_count)), @as(usize, @intCast(req_count)));
        var valid_indices: [256]usize = undefined;
        var n_valid: usize = 0;
        for (0..n_ret) |i| {
            if (results[i].state == HIPBLAS_STATUS_SUCCESS and results[i].workspace_size <= self.workspace_bytes) {
                valid_indices[n_valid] = i;
                n_valid += 1;
            }
        }
        var best_idx: usize = if (n_valid > 0) valid_indices[0] else 0;
        var best_custom: CustomWmmaKind = .none;
        const can_autotune: bool = want_autotune and n_valid > 1;

        if (can_autotune) {
            const candidate_cap: usize = if (work >= 200_000_000_000) 96 else if (work >= 50_000_000_000) 64 else 256;
            const max_candidates: usize = @min(n_valid, candidate_cap);
            const n_bench_iters: usize = if (work >= 50_000_000_000) 1 else if (work >= 10_000_000_000) 2 else 3;
            var best_ms: f32 = std.math.inf(f32);
            var alpha_v: f32 = alpha;
            var beta_v: f32 = 0.0;
            const c_actual = c_ptr orelse d_ptr;

            for (0..max_candidates) |ci| {
                const idx = valid_indices[ci];
                const algo_ptr = &results[idx].algo;

                // 1 warmup launch to load code object and stabilize clocks
                if (self.hipblasLtMatmul(
                    self.handle,
                    desc,
                    &alpha_v,
                    b_ptr,
                    lay_first,
                    a_ptr,
                    lay_second,
                    &beta_v,
                    c_actual,
                    lay_c,
                    d_ptr,
                    lay_d,
                    algo_ptr,
                    self.workspace,
                    self.workspace_bytes,
                    stream,
                ) != HIPBLAS_STATUS_SUCCESS) continue;

                self.hip_ctx.eventRecord(self.ev_start, stream) catch continue;
                var ok = true;
                for (0..n_bench_iters) |_| {
                    if (self.hipblasLtMatmul(
                        self.handle,
                        desc,
                        &alpha_v,
                        b_ptr,
                        lay_first,
                        a_ptr,
                        lay_second,
                        &beta_v,
                        c_actual,
                        lay_c,
                        d_ptr,
                        lay_d,
                        algo_ptr,
                        self.workspace,
                        self.workspace_bytes,
                        stream,
                    ) != HIPBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;

                self.hip_ctx.eventRecord(self.ev_stop, stream) catch continue;
                self.hip_ctx.eventSynchronize(self.ev_stop) catch continue;
                const elapsed_ms = self.hip_ctx.eventElapsedTime(self.ev_start, self.ev_stop) catch continue;
                if (elapsed_ms > 0.0 and elapsed_ms < best_ms) {
                    best_ms = elapsed_ms;
                    best_idx = idx;
                }
            }

            // Head-to-head race of 96-CU RDNA3 WMMA BF16->BF16/FP32 kernels vs best hipBLASLt algo.
            // Zero regression guarantee: selected ONLY when strictly faster on the live GPU!
            const is_out_bf16: bool = (key.dtype_c == HIP_R_16BF and key.dtype_d == HIP_R_16BF);
            const is_out_f32: bool = (key.dtype_c == HIP_R_32F and key.dtype_d == HIP_R_32F);
            const custom_eligible: bool =
                best_ms < std.math.inf(f32) and
                key.dtype_a == HIP_R_16BF and
                key.dtype_b == HIP_R_16BF and
                (is_out_bf16 or (is_out_f32 and key.trans_b)) and
                key.compute_type == HIPBLAS_COMPUTE_32F and
                !key.trans_a and
                key.batch_count == 1 and
                key.k >= 32 and
                (key.k % 32) == 0 and
                key.k <= 4_000_000 and
                key.n <= 4_000_000 and
                ((@intFromPtr(a_ptr.?) | @intFromPtr(b_ptr.?) | @intFromPtr(d_ptr.?)) & 15) == 0;

            if (custom_eligible and self.ensureCustomWmmaLoaded()) {
                for (CUSTOM_WMMA_SPECS) |spec| {
                    if ((key.m % spec.bm) != 0 or (key.n % spec.bn) != 0) continue;
                    // 1 warmup launch
                    if (!self.launchCustomWmma(spec.kind, key.trans_b, is_out_f32, @intCast(key.m), @intCast(key.n), @intCast(key.k), alpha_v, a_ptr.?, b_ptr.?, 0.0, d_ptr.?, stream)) continue;

                    self.hip_ctx.eventRecord(self.ev_start, stream) catch continue;
                    var ok_c = true;
                    for (0..n_bench_iters) |_| {
                        if (!self.launchCustomWmma(spec.kind, key.trans_b, is_out_f32, @intCast(key.m), @intCast(key.n), @intCast(key.k), alpha_v, a_ptr.?, b_ptr.?, 0.0, d_ptr.?, stream)) {
                            ok_c = false;
                            break;
                        }
                    }
                    if (!ok_c) continue;

                    self.hip_ctx.eventRecord(self.ev_stop, stream) catch continue;
                    self.hip_ctx.eventSynchronize(self.ev_stop) catch continue;
                    const elapsed_ms = self.hip_ctx.eventElapsedTime(self.ev_start, self.ev_stop) catch continue;
                    if (elapsed_ms > 0.0 and elapsed_ms < best_ms) {
                        best_ms = elapsed_ms;
                        best_custom = spec.kind;
                    }
                }
            }
        }

        const plan = CachedPlan{
            .desc = desc,
            .lay_first = lay_first,
            .lay_second = lay_second,
            .lay_c = lay_c,
            .lay_d = lay_d,
            .algo = results[best_idx].algo,
            .workspace_needed = results[best_idx].workspace_size,
            .custom_kind = best_custom,
        };
        try self.plans.put(key, plan);
        return self.plans.getPtr(key).?;
    }

    /// General row-major GEMM: D[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] + beta * C[m, n]
    /// Uses FP32 accumulation (`HIPBLAS_COMPUTE_32F`) and caches hipBLASLt heuristic plans.
    pub fn gemmRowMajor(
        self: *HipBlasLt,
        dtype_in: DataType,
        dtype_out: DataType,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        trans_a: bool,
        b_ptr: ?*const anyopaque,
        trans_b: bool,
        beta: f32,
        c_ptr: ?*const anyopaque,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!void {
        return self.gemmRowMajorStridedBatched(
            dtype_in,
            dtype_out,
            m,
            n,
            k,
            1,
            alpha,
            a_ptr,
            trans_a,
            b_ptr,
            trans_b,
            beta,
            c_ptr,
            d_ptr,
            stream,
        );
    }

    pub fn gemmRowMajorStridedBatched(
        self: *HipBlasLt,
        dtype_in: DataType,
        dtype_out: DataType,
        m: usize,
        n: usize,
        k: usize,
        batch_count: u32,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        trans_a: bool,
        b_ptr: ?*const anyopaque,
        trans_b: bool,
        beta: f32,
        c_ptr: ?*const anyopaque,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!void {
        const key = PlanKey{
            .dtype_a = @intFromEnum(dtype_in),
            .dtype_b = @intFromEnum(dtype_in),
            .dtype_c = @intFromEnum(dtype_out),
            .dtype_d = @intFromEnum(dtype_out),
            .compute_type = HIPBLAS_COMPUTE_32F,
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .trans_a = trans_a,
            .trans_b = trans_b,
            .batch_count = batch_count,
        };
        const plan = try self.getOrCreateRowMajorPlan(key, alpha, a_ptr, b_ptr, beta, c_ptr, d_ptr, stream);

        if (plan.custom_kind != .none and
            (c_ptr == null or c_ptr == d_ptr) and
            a_ptr != null and b_ptr != null and d_ptr != null and
            ((@intFromPtr(a_ptr.?) | @intFromPtr(b_ptr.?) | @intFromPtr(d_ptr.?)) & 15) == 0)
        {
            if (self.launchCustomWmma(plan.custom_kind, trans_b, dtype_out == .R_32F, m, n, k, alpha, a_ptr.?, b_ptr.?, beta, d_ptr.?, stream)) {
                return;
            }
        }

        var alpha_v: f32 = alpha;
        var beta_v: f32 = beta;
        const c_actual = c_ptr orelse d_ptr;

        try checkStatus(
            self.hipblasLtMatmul(
                self.handle,
                plan.desc,
                &alpha_v,
                b_ptr,
                plan.lay_first,
                a_ptr,
                plan.lay_second,
                &beta_v,
                c_actual,
                plan.lay_c,
                d_ptr,
                plan.lay_d,
                &plan.algo,
                self.workspace,
                self.workspace_bytes,
                stream,
            ),
            "hipblasLtMatmul",
        );
    }

    /// BF16 inputs -> BF16 output with FP32 accumulation (row-major).
    pub fn gemmBf16(
        self: *HipBlasLt,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        trans_a: bool,
        b_ptr: ?*const anyopaque,
        trans_b: bool,
        beta: f32,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!void {
        return self.gemmRowMajor(.R_16BF, .R_16BF, m, n, k, alpha, a_ptr, trans_a, b_ptr, trans_b, beta, d_ptr, d_ptr, stream);
    }

    /// BF16 inputs -> FP32 output with FP32 accumulation (row-major, ideal for chunked LM head logits!).
    pub fn gemmBf16ToF32(
        self: *HipBlasLt,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        trans_a: bool,
        b_ptr: ?*const anyopaque,
        trans_b: bool,
        beta: f32,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!void {
        return self.gemmRowMajor(.R_16BF, .R_32F, m, n, k, alpha, a_ptr, trans_a, b_ptr, trans_b, beta, d_ptr, d_ptr, stream);
    }

    /// FP32 inputs -> FP32 output (row-major).
    pub fn gemmF32(
        self: *HipBlasLt,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a_ptr: ?*const anyopaque,
        trans_a: bool,
        b_ptr: ?*const anyopaque,
        trans_b: bool,
        beta: f32,
        d_ptr: ?*anyopaque,
        stream: hip.hipStream_t,
    ) Error!void {
        return self.gemmRowMajor(.R_32F, .R_32F, m, n, k, alpha, a_ptr, trans_a, b_ptr, trans_b, beta, d_ptr, d_ptr, stream);
    }
};
