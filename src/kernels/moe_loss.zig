const std = @import("std");
const rocm = @import("rocm");
const hip_mod = rocm.hip;
const hiprtc_mod = rocm.hiprtc;
const hipblaslt_mod = rocm.hipblaslt;

const Hip = hip_mod.Hip;
const HipRtc = hiprtc_mod.HipRtc;
const HipBlasLt = hipblaslt_mod.HipBlasLt;
const hipStream_t = hip_mod.hipStream_t;
const hipModule_t = hip_mod.hipModule_t;
const hipFunction_t = hip_mod.hipFunction_t;

const MSG_GATE_BLAS_MIN_T: usize = 32;
const MSG_GATE_BLAS_MIN_D: usize = 512;
const MSG_GATE_BLAS_MIN_R: usize = 16;
const MSG_GATE_CHUNK_T: usize = 4096;
const MSG_GATE_BLAS_WS_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const MSG_GATE_SPLITD_MAX_SLOTS: usize = 128;
const MSG_GATE_SPLITD_SCRATCH_BYTES: usize = MSG_GATE_SPLITD_MAX_SLOTS * 3104 * @sizeOf(f32); // ~1.52 MiB

inline fn selectMsgGateSplitD(n_t: u32) u32 {
    if (n_t <= 2) return 36;
    if (n_t <= 4) return 18;
    if (n_t <= 8) return 12;
    if (n_t <= 12) return 9;
    if (n_t <= 18) return 6;
    if (n_t <= 24) return 4;
    return 3;
}

const MsgGateBlasState = struct {
    allocator: std.mem.Allocator,
    blas: ?HipBlasLt = null,
    scratch_main: ?*anyopaque = null, // [chunk_t, 2*D] BF16 (shared across gate_in, [f_raw, g_raw], [df_raw, dg_raw], d_gate_in)
    scratch_main_bytes: usize = 0,
    scratch_lat: ?*anyopaque = null, // [chunk_t, R] BF16 (shared for g_lat_bf16 & d_g_lat_bf16)
    scratch_lat_bytes: usize = 0,
    warmed_chunk_t: usize = 0,
    warmed_d: usize = 0,
    warmed_r: usize = 0,
    disabled: bool = false,
};

inline fn alignUp(n: usize, alignment: usize) usize {
    return (n + alignment - 1) & ~(alignment - 1);
}

inline fn isAligned16(ptr: ?*const anyopaque) bool {
    const p = ptr orelse return false;
    return (@intFromPtr(p) & 15) == 0;
}

inline fn isAligned8(ptr: ?*const anyopaque) bool {
    const p = ptr orelse return false;
    return (@intFromPtr(p) & 7) == 0;
}

inline fn isAligned4(ptr: ?*const anyopaque) bool {
    const p = ptr orelse return false;
    return (@intFromPtr(p) & 3) == 0;
}

extern "c" fn close(fd: c_int) c_int;

pub const Error = hip_mod.Error || hiprtc_mod.Error || error{
    KernelFileNotFound,
    KernelFileReadFailed,
    InvalidDimension,
};

pub const LossFnType = enum(i32) {
    cross_entropy = 0,
    importance_sampling = 1,
    ppo = 2,
    dr_grpo = 3,
    cispo = 4,
    dro = 5,
};

pub const RlLossConfig = struct {
    loss_type: LossFnType = .cross_entropy,
    inv_norm: f32 = 1.0,
    clip_low_bound: f32 = 0.8,
    clip_high_bound: f32 = 1.2,
    kl_beta: f32 = 0.0,
};

pub const AdamWParams = struct {
    lr: f32 = 1e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
    max_grad_norm: f32 = 1.0,
    step: u32 = 1,
};

pub const MuonParams = struct {
    lr: f32 = 2e-2,
    momentum: f32 = 0.95,
    weight_decay: f32 = 0.0,
    nesterov: bool = true,
    ns_steps: u32 = 5,
    rms_scale_mult: f32 = 0.2,
    ns_a: f32 = 3.4445,
    ns_b: f32 = -4.7750,
    ns_c: f32 = 2.0315,
};

pub const MuonScratch = struct {
    u_buf: *anyopaque,
    x_buf_a: *anyopaque,
    x_buf_b: *anyopaque,
    gram_a: *anyopaque,
    poly_b: *anyopaque,
    norm_sq: *anyopaque,
    k_cap: usize,
    d_cap: usize,

    pub fn init(hip: *const Hip, K: usize, D: usize) hip_mod.Error!MuonScratch {
        const n_bytes = K * D * @sizeOf(f32);
        const r = @min(K, D);
        const r2_bytes = r * r * @sizeOf(f32);

        const u_buf = try hip.malloc(n_bytes);
        errdefer hip.free(u_buf) catch {};
        const x_buf_a = try hip.malloc(n_bytes);
        errdefer hip.free(x_buf_a) catch {};
        const x_buf_b = try hip.malloc(n_bytes);
        errdefer hip.free(x_buf_b) catch {};
        const gram_a = try hip.malloc(r2_bytes);
        errdefer hip.free(gram_a) catch {};
        const poly_b = try hip.malloc(r2_bytes);
        errdefer hip.free(poly_b) catch {};
        const norm_sq = try hip.malloc(@sizeOf(f32));

        return .{
            .u_buf = u_buf,
            .x_buf_a = x_buf_a,
            .x_buf_b = x_buf_b,
            .gram_a = gram_a,
            .poly_b = poly_b,
            .norm_sq = norm_sq,
            .k_cap = K,
            .d_cap = D,
        };
    }

    pub fn deinit(self: *MuonScratch, hip: *const Hip) void {
        hip.free(self.norm_sq) catch {};
        hip.free(self.poly_b) catch {};
        hip.free(self.gram_a) catch {};
        hip.free(self.x_buf_b) catch {};
        hip.free(self.x_buf_a) catch {};
        hip.free(self.u_buf) catch {};
    }
};

fn readKernelFile(allocator: std.mem.Allocator, dir: []const u8, filename: []const u8) Error![]u8 {
    var path_buf: [512]u8 = undefined;
    const path_s = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ dir, filename }) catch return Error.KernelFileNotFound;
    path_buf[path_s.len] = 0;
    const path_z: [:0]const u8 = path_buf[0..path_s.len :0];

    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        std.debug.print("[kernels/moe_loss] failed to open kernel source: {s}\n", .{path_z});
        return Error.KernelFileNotFound;
    }
    defer _ = close(fd);

    const end_pos = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_pos <= 0) return Error.KernelFileReadFailed;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return Error.KernelFileReadFailed;

    const len: usize = @intCast(end_pos);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);

    var off: usize = 0;
    while (off < len) {
        const n = std.c.read(fd, buf.ptr + off, len - off);
        if (n <= 0) return Error.KernelFileReadFailed;
        off += @intCast(n);
    }
    return buf;
}

inline fn ceilDiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

pub const MoeLossKernels = struct {
    hip: *const Hip,

    mod_moe_quant: hipModule_t,
    mod_loop_res: hipModule_t,
    mod_loss_optim: hipModule_t,

    // moe_quant.hip
    fn_dequant_nvfp4: hipFunction_t,
    fn_dequant_nvfp4_vec8: hipFunction_t,
    fn_dequant_nvfp4_vec16: hipFunction_t,
    fn_dequant_mxfp8: hipFunction_t,
    fn_dequant_mxfp8_vec8: hipFunction_t,
    fn_dequant_mxfp8_vec16: hipFunction_t,
    fn_router_topk_fwd: hipFunction_t,
    fn_router_topk_bwd: hipFunction_t,
    fn_chunk_count: hipFunction_t,
    fn_chunk_prefix_sum: hipFunction_t,
    fn_chunk_scatter_indices: hipFunction_t,
    fn_gather_bf16: hipFunction_t,
    fn_gather_bf16_vec8: hipFunction_t,
    fn_gather_bwd_add: hipFunction_t,
    fn_scatter_add_fwd: hipFunction_t,
    fn_scatter_add_bwd: hipFunction_t,
    fn_swiglu_softcap_fwd: hipFunction_t,
    fn_swiglu_softcap_fwd_vec8: hipFunction_t,
    fn_swiglu_softcap_bwd: hipFunction_t,
    fn_swiglu_softcap_bwd_vec8: hipFunction_t,
    fn_fp32_to_bf16: hipFunction_t,
    fn_fp32_to_bf16_vec4: hipFunction_t,
    fn_fp32_to_bf16_vec8: hipFunction_t,
    fn_bf16_to_fp32: hipFunction_t,
    fn_bf16_to_fp32_vec4: hipFunction_t,
    fn_bf16_to_fp32_vec8: hipFunction_t,

    // loop_res.hip
    fn_block_attn_res_fwd: hipFunction_t,
    fn_block_attn_res_bwd: hipFunction_t,
    fn_bar_fwd_d2304_s4_q1: hipFunction_t,
    fn_bar_fwd_d2304_s10_q1: hipFunction_t,
    fn_bar_fwd_d2304_s10_q3: hipFunction_t,
    fn_bar_fwd_d2304_s10_q4: hipFunction_t,
    fn_bar_fwd_d2304_s16_q1: hipFunction_t,
    fn_bar_fwd_d2304_s16_q3: hipFunction_t,
    fn_bar_fwd_d2304_s16_q4: hipFunction_t,
    fn_bar_bwd_d2304_s4_q1: hipFunction_t,
    fn_bar_bwd_d2304_s10_q1: hipFunction_t,
    fn_bar_bwd_d2304_s10_q3: hipFunction_t,
    fn_bar_bwd_d2304_s10_q4: hipFunction_t,
    fn_bar_bwd_d2304_s16_q1: hipFunction_t,
    fn_bar_bwd_d2304_s16_q3: hipFunction_t,
    fn_bar_bwd_d2304_s16_q4: hipFunction_t,
    fn_msg_gate_down_fwd: hipFunction_t,
    fn_msg_gate_mix_fwd: hipFunction_t,
    fn_msg_gate_mix_bwd: hipFunction_t,
    fn_msg_gate_down_bwd: hipFunction_t,
    fn_msg_gate_norm_pack_bf16: hipFunction_t,
    fn_msg_gate_apply_mix_bf16_fwd: hipFunction_t,
    fn_msg_gate_apply_mix_bf16_bwd: hipFunction_t,
    fn_msg_gate_norm_bwd_add_bf16: hipFunction_t,
    fn_msg_gate_wmma_r64_fwd: hipFunction_t,
    fn_msg_gate_wmma_r64_bwd: hipFunction_t,
    fn_msg_gate_wmma_r64_fwd_splitd_p1: hipFunction_t,
    fn_msg_gate_wmma_r64_fwd_splitd_p2: hipFunction_t,
    fn_msg_gate_wmma_r64_bwd_splitd_p1: hipFunction_t,
    fn_msg_gate_wmma_r64_bwd_splitd_p2: hipFunction_t,
    fn_msg_gate_fused_small_t_fwd: hipFunction_t,
    msg_splitd_scratch: ?*anyopaque,
    msg_blas: *MsgGateBlasState,

    // loss_optim.hip
    fn_softcap_ce_fused: hipFunction_t,
    fn_softcap_ce_fused_1024: hipFunction_t,
    fn_softcap_logprobs_fwd: hipFunction_t,
    fn_softcap_logprobs_bwd: hipFunction_t,
    fn_tinker_rl_loss: hipFunction_t,
    fn_grad_l2_norm_sq: hipFunction_t,
    fn_adamw_step: hipFunction_t,
    fn_muon_nesterov: hipFunction_t,
    fn_muon_frob_norm: hipFunction_t,
    fn_ns_gram_xxt: hipFunction_t,
    fn_ns_poly_b: hipFunction_t,
    fn_ns_update_x: hipFunction_t,
    fn_muon_apply_update: hipFunction_t,

    pub fn init(hip: *const Hip, hiprtc: *const HipRtc, allocator: std.mem.Allocator) Error!MoeLossKernels {
        return initFromDir(hip, hiprtc, allocator, "kernels");
    }

    pub fn initFromDir(
        hip: *const Hip,
        hiprtc: *const HipRtc,
        allocator: std.mem.Allocator,
        kernel_dir: []const u8,
    ) Error!MoeLossKernels {
        const src_moe = try readKernelFile(allocator, kernel_dir, "moe_quant.hip");
        defer allocator.free(src_moe);
        const mod_moe = try hiprtc.compileAndLoad(hip, allocator, src_moe, "moe_quant.hip", &.{"-munsafe-fp-atomics"});
        errdefer hip.moduleUnload(mod_moe) catch {};

        const src_loop = try readKernelFile(allocator, kernel_dir, "loop_res.hip");
        defer allocator.free(src_loop);
        const mod_loop = try hiprtc.compileAndLoad(hip, allocator, src_loop, "loop_res.hip", &.{"-munsafe-fp-atomics"});
        errdefer hip.moduleUnload(mod_loop) catch {};

        const src_loss = try readKernelFile(allocator, kernel_dir, "loss_optim.hip");
        defer allocator.free(src_loss);
        const mod_loss = try hiprtc.compileAndLoad(hip, allocator, src_loss, "loss_optim.hip", &.{});
        errdefer hip.moduleUnload(mod_loss) catch {};

        const msg_blas = try allocator.create(MsgGateBlasState);
        errdefer allocator.destroy(msg_blas);
        msg_blas.* = .{ .allocator = allocator };

        const msg_splitd_scratch: ?*anyopaque = hip.malloc(MSG_GATE_SPLITD_SCRATCH_BYTES) catch null;
        errdefer if (msg_splitd_scratch) |p| hip.free(p) catch {};

        return MoeLossKernels{
            .hip = hip,
            .mod_moe_quant = mod_moe,
            .mod_loop_res = mod_loop,
            .mod_loss_optim = mod_loss,

            .fn_dequant_nvfp4 = try hip.moduleGetFunction(mod_moe, "dequant_nvfp4_to_bf16"),
            .fn_dequant_nvfp4_vec8 = try hip.moduleGetFunction(mod_moe, "dequant_nvfp4_to_bf16_vec8"),
            .fn_dequant_nvfp4_vec16 = try hip.moduleGetFunction(mod_moe, "dequant_nvfp4_to_bf16_vec16"),
            .fn_dequant_mxfp8 = try hip.moduleGetFunction(mod_moe, "dequant_mxfp8_to_bf16"),
            .fn_dequant_mxfp8_vec8 = try hip.moduleGetFunction(mod_moe, "dequant_mxfp8_to_bf16_vec8"),
            .fn_dequant_mxfp8_vec16 = try hip.moduleGetFunction(mod_moe, "dequant_mxfp8_to_bf16_vec16"),
            .fn_router_topk_fwd = try hip.moduleGetFunction(mod_moe, "moe_router_topk_fwd"),
            .fn_router_topk_bwd = try hip.moduleGetFunction(mod_moe, "moe_router_topk_bwd"),
            .fn_chunk_count = try hip.moduleGetFunction(mod_moe, "moe_chunk_count_kernel"),
            .fn_chunk_prefix_sum = try hip.moduleGetFunction(mod_moe, "moe_chunk_prefix_sum_kernel"),
            .fn_chunk_scatter_indices = try hip.moduleGetFunction(mod_moe, "moe_chunk_scatter_indices_kernel"),
            .fn_gather_bf16 = try hip.moduleGetFunction(mod_moe, "moe_gather_bf16_kernel"),
            .fn_gather_bf16_vec8 = try hip.moduleGetFunction(mod_moe, "moe_gather_bf16_vec8"),
            .fn_gather_bwd_add = try hip.moduleGetFunction(mod_moe, "moe_gather_bwd_add_kernel"),
            .fn_scatter_add_fwd = try hip.moduleGetFunction(mod_moe, "moe_scatter_add_fwd_kernel"),
            .fn_scatter_add_bwd = try hip.moduleGetFunction(mod_moe, "moe_scatter_add_bwd_kernel"),
            .fn_swiglu_softcap_fwd = try hip.moduleGetFunction(mod_moe, "moe_swiglu_softcap_fwd"),
            .fn_swiglu_softcap_fwd_vec8 = try hip.moduleGetFunction(mod_moe, "moe_swiglu_softcap_fwd_vec8"),
            .fn_swiglu_softcap_bwd = try hip.moduleGetFunction(mod_moe, "moe_swiglu_softcap_bwd"),
            .fn_swiglu_softcap_bwd_vec8 = try hip.moduleGetFunction(mod_moe, "moe_swiglu_softcap_bwd_vec8"),
            .fn_fp32_to_bf16 = try hip.moduleGetFunction(mod_moe, "fp32_to_bf16_kernel"),
            .fn_fp32_to_bf16_vec4 = try hip.moduleGetFunction(mod_moe, "fp32_to_bf16_vec4"),
            .fn_fp32_to_bf16_vec8 = try hip.moduleGetFunction(mod_moe, "fp32_to_bf16_vec8"),
            .fn_bf16_to_fp32 = try hip.moduleGetFunction(mod_moe, "bf16_to_fp32_kernel"),
            .fn_bf16_to_fp32_vec4 = try hip.moduleGetFunction(mod_moe, "bf16_to_fp32_vec4"),
            .fn_bf16_to_fp32_vec8 = try hip.moduleGetFunction(mod_moe, "bf16_to_fp32_vec8"),

            .fn_block_attn_res_fwd = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd"),
            .fn_block_attn_res_bwd = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd"),
            .fn_bar_fwd_d2304_s4_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s4_q1"),
            .fn_bar_fwd_d2304_s10_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s10_q1"),
            .fn_bar_fwd_d2304_s10_q3 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s10_q3"),
            .fn_bar_fwd_d2304_s10_q4 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s10_q4"),
            .fn_bar_fwd_d2304_s16_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s16_q1"),
            .fn_bar_fwd_d2304_s16_q3 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s16_q3"),
            .fn_bar_fwd_d2304_s16_q4 = try hip.moduleGetFunction(mod_loop, "block_attn_res_fwd_d2304_s16_q4"),
            .fn_bar_bwd_d2304_s4_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s4_q1"),
            .fn_bar_bwd_d2304_s10_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s10_q1"),
            .fn_bar_bwd_d2304_s10_q3 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s10_q3"),
            .fn_bar_bwd_d2304_s10_q4 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s10_q4"),
            .fn_bar_bwd_d2304_s16_q1 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s16_q1"),
            .fn_bar_bwd_d2304_s16_q3 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s16_q3"),
            .fn_bar_bwd_d2304_s16_q4 = try hip.moduleGetFunction(mod_loop, "block_attn_res_bwd_d2304_s16_q4"),
            .fn_msg_gate_down_fwd = try hip.moduleGetFunction(mod_loop, "message_gate_down_fwd"),
            .fn_msg_gate_mix_fwd = try hip.moduleGetFunction(mod_loop, "message_gate_mix_fwd"),
            .fn_msg_gate_mix_bwd = try hip.moduleGetFunction(mod_loop, "message_gate_mix_bwd"),
            .fn_msg_gate_down_bwd = try hip.moduleGetFunction(mod_loop, "message_gate_down_bwd"),
            .fn_msg_gate_norm_pack_bf16 = try hip.moduleGetFunction(mod_loop, "message_gate_norm_pack_bf16"),
            .fn_msg_gate_apply_mix_bf16_fwd = try hip.moduleGetFunction(mod_loop, "message_gate_apply_mix_bf16_fwd"),
            .fn_msg_gate_apply_mix_bf16_bwd = try hip.moduleGetFunction(mod_loop, "message_gate_apply_mix_bf16_bwd"),
            .fn_msg_gate_norm_bwd_add_bf16 = try hip.moduleGetFunction(mod_loop, "message_gate_norm_bwd_add_bf16"),
            .fn_msg_gate_wmma_r64_fwd = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_fwd"),
            .fn_msg_gate_wmma_r64_bwd = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_bwd"),
            .fn_msg_gate_wmma_r64_fwd_splitd_p1 = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_fwd_splitd_p1"),
            .fn_msg_gate_wmma_r64_fwd_splitd_p2 = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_fwd_splitd_p2"),
            .fn_msg_gate_wmma_r64_bwd_splitd_p1 = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_bwd_splitd_p1"),
            .fn_msg_gate_wmma_r64_bwd_splitd_p2 = try hip.moduleGetFunction(mod_loop, "message_gate_wmma_r64_bwd_splitd_p2"),
            .fn_msg_gate_fused_small_t_fwd = try hip.moduleGetFunction(mod_loop, "message_gate_fused_small_t_fwd"),
            .msg_splitd_scratch = msg_splitd_scratch,
            .msg_blas = msg_blas,

            .fn_softcap_ce_fused = try hip.moduleGetFunction(mod_loss, "softcap_ce_fused_fwd_bwd"),
            .fn_softcap_ce_fused_1024 = try hip.moduleGetFunction(mod_loss, "softcap_ce_fused_fwd_bwd_1024"),
            .fn_softcap_logprobs_fwd = try hip.moduleGetFunction(mod_loss, "softcap_logprobs_fwd"),
            .fn_softcap_logprobs_bwd = try hip.moduleGetFunction(mod_loss, "softcap_logprobs_bwd"),
            .fn_tinker_rl_loss = try hip.moduleGetFunction(mod_loss, "tinker_rl_loss_fwd_bwd"),
            .fn_grad_l2_norm_sq = try hip.moduleGetFunction(mod_loss, "grad_l2_norm_sq_kernel"),
            .fn_adamw_step = try hip.moduleGetFunction(mod_loss, "adamw_step_kernel"),
            .fn_muon_nesterov = try hip.moduleGetFunction(mod_loss, "muon_nesterov_momentum_kernel"),
            .fn_muon_frob_norm = try hip.moduleGetFunction(mod_loss, "muon_frob_normalize_kernel"),
            .fn_ns_gram_xxt = try hip.moduleGetFunction(mod_loss, "ns_gram_xxt_kernel"),
            .fn_ns_poly_b = try hip.moduleGetFunction(mod_loss, "ns_poly_b_kernel"),
            .fn_ns_update_x = try hip.moduleGetFunction(mod_loss, "ns_update_x_kernel"),
            .fn_muon_apply_update = try hip.moduleGetFunction(mod_loss, "muon_apply_update_kernel"),
        };
    }

    pub fn deinit(self: *MoeLossKernels) void {
        if (self.msg_splitd_scratch) |p| self.hip.free(p) catch {};
        const st = self.msg_blas;
        if (st.scratch_lat) |p| self.hip.free(p) catch {};
        if (st.scratch_main) |p| self.hip.free(p) catch {};
        if (st.blas) |*b| {
            b.hip_ctx = self.hip;
            b.deinit();
        }
        st.allocator.destroy(st);

        self.hip.moduleUnload(self.mod_loss_optim) catch {};
        self.hip.moduleUnload(self.mod_loop_res) catch {};
        self.hip.moduleUnload(self.mod_moe_quant) catch {};
    }

    // ========================================================================
    // 1. NVFP4 & MXFP8 Dequantize-to-BF16
    // ========================================================================

    /// Dequantize NVFP4 (E2M1, [1, 16] block, F8_E4M3FN block scale + amax/outer_scale_denominator) -> BF16.
    /// Standard NVFP4 `outer_scale_denominator` is `2688.0` (448.0 * 6.0); pass `1.0` if `expert_amax`
    /// already stores pre-divided outer scales, or `null` for `expert_amax` to use 1.0.
    pub fn dequantNvfp4ToBf16(
        self: *const MoeLossKernels,
        packed_ptr: ?*const anyopaque,
        block_scales_ptr: ?*const anyopaque,
        expert_amax_ptr: ?*const anyopaque,
        outer_scale_denominator: f32,
        out_bf16_ptr: ?*anyopaque,
        num_experts: usize,
        rows: usize,
        cols: usize,
        stream: hipStream_t,
    ) Error!void {
        if (cols % 16 != 0) return Error.InvalidDimension;
        const total_blocks = num_experts * rows * (cols / 16);
        if (total_blocks == 0) return;

        var p_packed = packed_ptr;
        var p_scales = block_scales_ptr;
        var p_amax = expert_amax_ptr;
        var denom = outer_scale_denominator;
        var p_out = out_bf16_ptr;
        var n_exp: i32 = @intCast(num_experts);
        var n_rows: i32 = @intCast(rows);
        var n_cols: i32 = @intCast(cols);

        var params = [_]?*anyopaque{
            @ptrCast(&p_packed),
            @ptrCast(&p_scales),
            @ptrCast(&p_amax),
            @ptrCast(&denom),
            @ptrCast(&p_out),
            @ptrCast(&n_exp),
            @ptrCast(&n_rows),
            @ptrCast(&n_cols),
        };
        if (num_experts <= 65535 and isAligned4(packed_ptr) and isAligned16(out_bf16_ptr)) {
            const half_per_expert = rows * (cols / 8);
            try self.hip.launchKernel(
                self.fn_dequant_nvfp4_vec8,
                .{ ceilDiv(half_per_expert, 1024), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                0,
                stream,
                &params,
            );
            return;
        }
        if (num_experts <= 65535 and isAligned8(packed_ptr) and isAligned16(out_bf16_ptr)) {
            const blocks_per_expert = rows * (cols / 16);
            try self.hip.launchKernel(
                self.fn_dequant_nvfp4_vec16,
                .{ ceilDiv(blocks_per_expert, 256), @intCast(num_experts), 1 },
                .{ 256, 1, 1 },
                0,
                stream,
                &params,
            );
            return;
        }
        try self.hip.launchKernel(self.fn_dequant_nvfp4, .{ ceilDiv(total_blocks, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// Dequantize MXFP8 (F8_E4M3FN, OCP MX [1, 32] block, U8 UE8M0 scale) -> BF16.
    pub fn dequantMxfp8ToBf16(
        self: *const MoeLossKernels,
        fp8_weights_ptr: ?*const anyopaque,
        ue8m0_scales_ptr: ?*const anyopaque,
        out_bf16_ptr: ?*anyopaque,
        num_experts: usize,
        rows: usize,
        cols: usize,
        stream: hipStream_t,
    ) Error!void {
        const total = num_experts * rows * cols;
        if (total == 0) return;

        var p_w = fp8_weights_ptr;
        var p_s = ue8m0_scales_ptr;
        var p_out = out_bf16_ptr;

        if ((cols % 32) == 0 and isAligned8(fp8_weights_ptr) and isAligned16(out_bf16_ptr)) {
            const total_vec8 = total / 8;
            var total_v8_ll: i64 = @intCast(total_vec8);
            var vec_params = [_]?*anyopaque{
                @ptrCast(&p_w),
                @ptrCast(&p_s),
                @ptrCast(&p_out),
                @ptrCast(&total_v8_ll),
            };
            try self.hip.launchKernel(self.fn_dequant_mxfp8_vec8, .{ ceilDiv(total_vec8, 1024), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }

        if ((cols % 32) == 0 and isAligned16(fp8_weights_ptr) and isAligned16(out_bf16_ptr)) {
            const total_vec16 = total / 16;
            var total_v16_ll: i64 = @intCast(total_vec16);
            var vec_params = [_]?*anyopaque{
                @ptrCast(&p_w),
                @ptrCast(&p_s),
                @ptrCast(&p_out),
                @ptrCast(&total_v16_ll),
            };
            try self.hip.launchKernel(self.fn_dequant_mxfp8_vec16, .{ ceilDiv(total_vec16, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }

        var n_exp: i32 = @intCast(num_experts);
        var n_rows: i32 = @intCast(rows);
        var n_cols: i32 = @intCast(cols);

        var params = [_]?*anyopaque{
            @ptrCast(&p_w),
            @ptrCast(&p_s),
            @ptrCast(&p_out),
            @ptrCast(&n_exp),
            @ptrCast(&n_rows),
            @ptrCast(&n_cols),
        };
        try self.hip.launchKernel(self.fn_dequant_mxfp8, .{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ========================================================================
    // 2. Top-K Sigmoid MoE Router Fwd + Bwd
    // ========================================================================

    pub fn moeRouterTopkFwd(
        self: *const MoeLossKernels,
        logits_fp32: ?*const anyopaque,
        gate_bias_fp32: ?*const anyopaque,
        topk_indices_i32: ?*anyopaque,
        topk_weights_fp32: ?*anyopaque,
        T: usize,
        E: usize,
        K: usize,
        route_scale: f32,
        stream: hipStream_t,
    ) Error!void {
        if (E > 512 or K > 16 or K > E) return Error.InvalidDimension;
        if (T == 0) return;

        var p_logits = logits_fp32;
        var p_bias = gate_bias_fp32;
        var p_idx = topk_indices_i32;
        var p_w = topk_weights_fp32;
        var t_i: i32 = @intCast(T);
        var e_i: i32 = @intCast(E);
        var k_i: i32 = @intCast(K);
        var r_scale = route_scale;

        var params = [_]?*anyopaque{
            @ptrCast(&p_logits),
            @ptrCast(&p_bias),
            @ptrCast(&p_idx),
            @ptrCast(&p_w),
            @ptrCast(&t_i),
            @ptrCast(&e_i),
            @ptrCast(&k_i),
            @ptrCast(&r_scale),
        };
        // 128 threads = 4 Wave32 warps = 4 tokens per block
        try self.hip.launchKernel(self.fn_router_topk_fwd, .{ ceilDiv(T, 4), 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    pub fn moeRouterTopkBwd(
        self: *const MoeLossKernels,
        logits_fp32: ?*const anyopaque,
        topk_indices_i32: ?*const anyopaque,
        topk_weights_fp32: ?*const anyopaque,
        d_topk_weights_fp32: ?*const anyopaque,
        d_logits_fp32: ?*anyopaque,
        T: usize,
        E: usize,
        K: usize,
        route_scale: f32,
        stream: hipStream_t,
    ) Error!void {
        if (K > 16 or K > E) return Error.InvalidDimension;
        if (T == 0) return;

        var p_logits = logits_fp32;
        var p_idx = topk_indices_i32;
        var p_w = topk_weights_fp32;
        var p_dw = d_topk_weights_fp32;
        var p_dl = d_logits_fp32;
        var t_i: i32 = @intCast(T);
        var e_i: i32 = @intCast(E);
        var k_i: i32 = @intCast(K);
        var r_scale = route_scale;

        var params = [_]?*anyopaque{
            @ptrCast(&p_logits),
            @ptrCast(&p_idx),
            @ptrCast(&p_w),
            @ptrCast(&p_dw),
            @ptrCast(&p_dl),
            @ptrCast(&t_i),
            @ptrCast(&e_i),
            @ptrCast(&k_i),
            @ptrCast(&r_scale),
        };
        try self.hip.launchKernel(self.fn_router_topk_bwd, .{ ceilDiv(T, 4), 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    // ========================================================================
    // 3. Chunked MoE Routing, Gather/Scatter & Softcapped SwiGLU
    // ========================================================================

    /// Build compact chunk routing tables for experts `[e_start, e_start + e_chunk)`.
    /// Zeroes `counts`, computes `counts[0..e_chunk]`, `offsets[0..e_chunk+1]`,
    /// `sorted_token_ids[0..M_chunk]`, `sorted_topk_pos[0..M_chunk]`, `sorted_weights[0..M_chunk]`.
    pub fn moeChunkBuildMap(
        self: *const MoeLossKernels,
        topk_indices_i32: ?*const anyopaque,
        topk_weights_fp32: ?*const anyopaque,
        counts_i32: ?*anyopaque,
        offsets_i32: ?*anyopaque,
        cursors_i32: ?*anyopaque,
        sorted_token_ids_i32: ?*anyopaque,
        sorted_topk_pos_i32: ?*anyopaque,
        sorted_weights_fp32: ?*anyopaque,
        T: usize,
        K: usize,
        e_start: usize,
        e_chunk: usize,
        stream: hipStream_t,
    ) Error!void {
        const total = T * K;
        if (total == 0 or e_chunk == 0) return;

        try self.hip.memsetAsync(counts_i32, 0, e_chunk * @sizeOf(i32), stream);

        {
            var p_idx = topk_indices_i32;
            var p_cnt = counts_i32;
            var tot_i: i32 = @intCast(total);
            var es_i: i32 = @intCast(e_start);
            var ec_i: i32 = @intCast(e_chunk);
            var params = [_]?*anyopaque{ @ptrCast(&p_idx), @ptrCast(&p_cnt), @ptrCast(&tot_i), @ptrCast(&es_i), @ptrCast(&ec_i) };
            const count_blocks = @min(ceilDiv(total, 256), 256);
            try self.hip.launchKernel(self.fn_chunk_count, .{ count_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        {
            var p_cnt = counts_i32;
            var p_off = offsets_i32;
            var p_cur = cursors_i32;
            var ec_i: i32 = @intCast(e_chunk);
            var params = [_]?*anyopaque{ @ptrCast(&p_cnt), @ptrCast(&p_off), @ptrCast(&p_cur), @ptrCast(&ec_i) };
            try self.hip.launchKernel(self.fn_chunk_prefix_sum, .{ 1, 1, 1 }, .{ 1, 1, 1 }, 0, stream, &params);
        }
        {
            var p_idx = topk_indices_i32;
            var p_w = topk_weights_fp32;
            var p_cur = cursors_i32;
            var p_st = sorted_token_ids_i32;
            var p_sk = sorted_topk_pos_i32;
            var p_sw = sorted_weights_fp32;
            var t_i: i32 = @intCast(T);
            var k_i: i32 = @intCast(K);
            var es_i: i32 = @intCast(e_start);
            var ec_i: i32 = @intCast(e_chunk);
            var params = [_]?*anyopaque{
                @ptrCast(&p_idx), @ptrCast(&p_w),  @ptrCast(&p_cur),
                @ptrCast(&p_st),  @ptrCast(&p_sk), @ptrCast(&p_sw),
                @ptrCast(&t_i),   @ptrCast(&k_i),  @ptrCast(&es_i), @ptrCast(&ec_i),
            };
            try self.hip.launchKernel(self.fn_chunk_scatter_indices, .{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    pub fn moeGatherBf16(
        self: *const MoeLossKernels,
        x_bf16: ?*const anyopaque,
        sorted_token_ids_i32: ?*const anyopaque,
        gathered_bf16: ?*anyopaque,
        M_chunk: usize,
        D: usize,
        stream: hipStream_t,
    ) Error!void {
        const total = M_chunk * D;
        if (total == 0) return;

        var p_x = x_bf16;
        var p_ids = sorted_token_ids_i32;
        var p_out = gathered_bf16;
        var m_i: i32 = @intCast(M_chunk);
        var d_i: i32 = @intCast(D);
        var params = [_]?*anyopaque{ @ptrCast(&p_x), @ptrCast(&p_ids), @ptrCast(&p_out), @ptrCast(&m_i), @ptrCast(&d_i) };
        if ((D % 8) == 0 and isAligned16(x_bf16) and isAligned16(gathered_bf16)) {
            const d8 = D / 8;
            const blk: u32 = if (d8 == 288) 288 else @intCast(@min(256, alignUp(d8, 32)));
            try self.hip.launchKernel(self.fn_gather_bf16_vec8, .{ @intCast(M_chunk), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
            return;
        }
        try self.hip.launchKernel(self.fn_gather_bf16, .{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn moeGatherBwdAdd(
        self: *const MoeLossKernels,
        d_gathered_bf16: ?*const anyopaque,
        sorted_token_ids_i32: ?*const anyopaque,
        d_x_fp32: ?*anyopaque,
        M_chunk: usize,
        D: usize,
        stream: hipStream_t,
    ) Error!void {
        const total = M_chunk * D;
        if (total == 0) return;

        var p_dg = d_gathered_bf16;
        var p_ids = sorted_token_ids_i32;
        var p_dx = d_x_fp32;
        var m_i: i32 = @intCast(M_chunk);
        var d_i: i32 = @intCast(D);
        var params = [_]?*anyopaque{ @ptrCast(&p_dg), @ptrCast(&p_ids), @ptrCast(&p_dx), @ptrCast(&m_i), @ptrCast(&d_i) };
        const blk: u32 = @intCast(@min(256, alignUp(D, 32)));
        try self.hip.launchKernel(self.fn_gather_bwd_add, .{ @intCast(M_chunk), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
    }

    pub fn moeScatterAddFwd(
        self: *const MoeLossKernels,
        expert_out_bf16: ?*const anyopaque,
        sorted_token_ids_i32: ?*const anyopaque,
        sorted_weights_fp32: ?*const anyopaque,
        out_fp32: ?*anyopaque,
        M_chunk: usize,
        D: usize,
        stream: hipStream_t,
    ) Error!void {
        const total = M_chunk * D;
        if (total == 0) return;

        var p_eo = expert_out_bf16;
        var p_ids = sorted_token_ids_i32;
        var p_w = sorted_weights_fp32;
        var p_out = out_fp32;
        var m_i: i32 = @intCast(M_chunk);
        var d_i: i32 = @intCast(D);
        var params = [_]?*anyopaque{ @ptrCast(&p_eo), @ptrCast(&p_ids), @ptrCast(&p_w), @ptrCast(&p_out), @ptrCast(&m_i), @ptrCast(&d_i) };
        const blk: u32 = @intCast(@min(256, alignUp(D, 32)));
        try self.hip.launchKernel(self.fn_scatter_add_fwd, .{ @intCast(M_chunk), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
    }

    pub fn moeScatterAddBwd(
        self: *const MoeLossKernels,
        d_out_bf16: ?*const anyopaque,
        expert_out_bf16: ?*const anyopaque,
        sorted_token_ids_i32: ?*const anyopaque,
        sorted_topk_pos_i32: ?*const anyopaque,
        sorted_weights_fp32: ?*const anyopaque,
        d_expert_out_bf16: ?*anyopaque,
        d_topk_weights_fp32: ?*anyopaque,
        M_chunk: usize,
        D: usize,
        K: usize,
        stream: hipStream_t,
    ) Error!void {
        if (M_chunk == 0) return;

        var p_do = d_out_bf16;
        var p_eo = expert_out_bf16;
        var p_ids = sorted_token_ids_i32;
        var p_kpos = sorted_topk_pos_i32;
        var p_w = sorted_weights_fp32;
        var p_deo = d_expert_out_bf16;
        var p_dw = d_topk_weights_fp32;
        var m_i: i32 = @intCast(M_chunk);
        var d_i: i32 = @intCast(D);
        var k_i: i32 = @intCast(K);

        var params = [_]?*anyopaque{
            @ptrCast(&p_do),  @ptrCast(&p_eo),  @ptrCast(&p_ids), @ptrCast(&p_kpos),
            @ptrCast(&p_w),   @ptrCast(&p_deo), @ptrCast(&p_dw),  @ptrCast(&m_i),
            @ptrCast(&d_i),   @ptrCast(&k_i),
        };
        const blk: u32 = if ((D % 8) == 0 and (D / 8) == 288 and isAligned16(d_out_bf16) and isAligned16(expert_out_bf16) and isAligned16(d_expert_out_bf16)) 288 else 256;
        try self.hip.launchKernel(self.fn_scatter_add_bwd, .{ @intCast(M_chunk), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
    }

    pub fn moeSwigluSoftcapFwd(
        self: *const MoeLossKernels,
        gate_up_bf16: ?*const anyopaque,
        act_bf16: ?*anyopaque,
        M: usize,
        I: usize,
        gate_cap: f32,
        up_cap: f32,
        stream: hipStream_t,
    ) Error!void {
        const total = M * I;
        if (total == 0) return;

        var p_gu = gate_up_bf16;
        var p_act = act_bf16;
        var m_i: i32 = @intCast(M);
        var i_i: i32 = @intCast(I);
        var gc = gate_cap;
        var uc = up_cap;
        var params = [_]?*anyopaque{ @ptrCast(&p_gu), @ptrCast(&p_act), @ptrCast(&m_i), @ptrCast(&i_i), @ptrCast(&gc), @ptrCast(&uc) };
        if ((I % 8) == 0 and isAligned16(gate_up_bf16) and isAligned16(act_bf16)) {
            if (I == 1152) {
                try self.hip.launchKernel(self.fn_swiglu_softcap_fwd_vec8, .{ ceilDiv(M, 2), 1, 1 }, .{ 288, 1, 1 }, 0, stream, &params);
                return;
            }
            const i_vec8 = I / 8;
            const blk: u32 = @intCast(@min(256, alignUp(i_vec8, 32)));
            try self.hip.launchKernel(self.fn_swiglu_softcap_fwd_vec8, .{ @intCast(M), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
            return;
        }
        try self.hip.launchKernel(self.fn_swiglu_softcap_fwd, .{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn moeSwigluSoftcapBwd(
        self: *const MoeLossKernels,
        gate_up_bf16: ?*const anyopaque,
        d_act_bf16: ?*const anyopaque,
        d_gate_up_bf16: ?*anyopaque,
        M: usize,
        I: usize,
        gate_cap: f32,
        up_cap: f32,
        stream: hipStream_t,
    ) Error!void {
        const total = M * I;
        if (total == 0) return;

        var p_gu = gate_up_bf16;
        var p_da = d_act_bf16;
        var p_dgu = d_gate_up_bf16;
        var m_i: i32 = @intCast(M);
        var i_i: i32 = @intCast(I);
        var gc = gate_cap;
        var uc = up_cap;
        var params = [_]?*anyopaque{ @ptrCast(&p_gu), @ptrCast(&p_da), @ptrCast(&p_dgu), @ptrCast(&m_i), @ptrCast(&i_i), @ptrCast(&gc), @ptrCast(&uc) };
        if ((I % 8) == 0 and isAligned16(gate_up_bf16) and isAligned16(d_act_bf16) and isAligned16(d_gate_up_bf16)) {
            if (I == 1152) {
                try self.hip.launchKernel(self.fn_swiglu_softcap_bwd_vec8, .{ ceilDiv(M, 2), 1, 1 }, .{ 288, 1, 1 }, 0, stream, &params);
                return;
            }
            const i_vec8 = I / 8;
            const blk: u32 = @intCast(@min(256, alignUp(i_vec8, 32)));
            try self.hip.launchKernel(self.fn_swiglu_softcap_bwd_vec8, .{ @intCast(M), 1, 1 }, .{ blk, 1, 1 }, 0, stream, &params);
            return;
        }
        try self.hip.launchKernel(self.fn_swiglu_softcap_bwd, .{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn fp32ToBf16(
        self: *const MoeLossKernels,
        in_fp32: ?*const anyopaque,
        out_bf16: ?*anyopaque,
        N: usize,
        stream: hipStream_t,
    ) Error!void {
        if (N == 0) return;
        var p_in = in_fp32;
        var p_out = out_bf16;
        if ((N % 4) == 0 and isAligned16(in_fp32) and isAligned8(out_bf16)) {
            const n4 = N / 4;
            var n4_ll: i64 = @intCast(n4);
            var vec_params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n4_ll) };
            try self.hip.launchKernel(self.fn_fp32_to_bf16_vec4, .{ ceilDiv(n4, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }
        if ((N % 8) == 0 and isAligned16(in_fp32) and isAligned16(out_bf16)) {
            const n8 = N / 8;
            var n8_ll: i64 = @intCast(n8);
            var vec_params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n8_ll) };
            try self.hip.launchKernel(self.fn_fp32_to_bf16_vec8, .{ ceilDiv(n8, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }
        var n_ll: i64 = @intCast(N);
        var params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n_ll) };
        try self.hip.launchKernel(self.fn_fp32_to_bf16, .{ ceilDiv(N, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn bf16ToFp32(
        self: *const MoeLossKernels,
        in_bf16: ?*const anyopaque,
        out_fp32: ?*anyopaque,
        N: usize,
        stream: hipStream_t,
    ) Error!void {
        if (N == 0) return;
        var p_in = in_bf16;
        var p_out = out_fp32;
        if ((N % 4) == 0 and isAligned8(in_bf16) and isAligned16(out_fp32)) {
            const n4 = N / 4;
            var n4_ll: i64 = @intCast(n4);
            var vec_params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n4_ll) };
            try self.hip.launchKernel(self.fn_bf16_to_fp32_vec4, .{ ceilDiv(n4, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }
        if ((N % 8) == 0 and isAligned16(in_bf16) and isAligned16(out_fp32)) {
            const n8 = N / 8;
            var n8_ll: i64 = @intCast(n8);
            var vec_params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n8_ll) };
            try self.hip.launchKernel(self.fn_bf16_to_fp32_vec8, .{ ceilDiv(n8, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &vec_params);
            return;
        }
        var n_ll: i64 = @intCast(N);
        var params = [_]?*anyopaque{ @ptrCast(&p_in), @ptrCast(&p_out), @ptrCast(&n_ll) };
        try self.hip.launchKernel(self.fn_bf16_to_fp32, .{ ceilDiv(N, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ========================================================================
    // 4. Block Attention Residuals & Cross-Pass Message Attention Residual
    // ========================================================================

    /// Forward for BOTH `Inkling2LoopBlockAttentionResidual` (Q=1 or Q=3)
    /// and `Inkling2LoopMessageAttentionResidual` (Q=4).
    pub fn blockAttnResFwd(
        self: *const MoeLossKernels,
        block_states_fp32: ?*const anyopaque,
        partial_state_fp32: ?*const anyopaque,
        queries_fp32: ?*const anyopaque,
        out_fp32: ?*anyopaque,
        T: usize,
        N_blocks: usize,
        Q: usize,
        D: usize,
        eps: f32,
        stream: hipStream_t,
    ) Error!void {
        if (N_blocks + 1 > 16 or Q == 0 or Q > 4) return Error.InvalidDimension;
        if (T == 0) return;

        var p_blk = block_states_fp32;
        var p_part = partial_state_fp32;
        var p_q = queries_fp32;
        var p_out = out_fp32;
        var t_i: i32 = @intCast(T);
        var nb_i: i32 = @intCast(N_blocks);
        var e_f = eps;

        // Exact-FP32 single-pass register-cached path for D=2304 (576 threads = 1 f32x4/thread)
        if (D == 2304 and (Q == 1 or Q == 3 or Q == 4) and
            isAligned16(partial_state_fp32) and isAligned16(queries_fp32) and isAligned16(out_fp32) and
            (N_blocks == 0 or isAligned16(block_states_fp32)))
        {
            const S = N_blocks + 1;
            const func: hipFunction_t = switch (Q) {
                1 => if (S <= 4) self.fn_bar_fwd_d2304_s4_q1 else if (S <= 10) self.fn_bar_fwd_d2304_s10_q1 else self.fn_bar_fwd_d2304_s16_q1,
                3 => if (S <= 10) self.fn_bar_fwd_d2304_s10_q3 else self.fn_bar_fwd_d2304_s16_q3,
                4 => if (S <= 10) self.fn_bar_fwd_d2304_s10_q4 else self.fn_bar_fwd_d2304_s16_q4,
                else => unreachable,
            };
            var params_fast = [_]?*anyopaque{
                @ptrCast(&p_blk), @ptrCast(&p_part), @ptrCast(&p_q), @ptrCast(&p_out),
                @ptrCast(&t_i),   @ptrCast(&nb_i),   @ptrCast(&e_f),
            };
            try self.hip.launchKernel(func, .{ @intCast(T), 1, 1 }, .{ 576, 1, 1 }, 0, stream, &params_fast);
            return;
        }

        var q_i: i32 = @intCast(Q);
        var d_i: i32 = @intCast(D);
        var params = [_]?*anyopaque{
            @ptrCast(&p_blk), @ptrCast(&p_part), @ptrCast(&p_q), @ptrCast(&p_out),
            @ptrCast(&t_i),   @ptrCast(&nb_i),   @ptrCast(&q_i), @ptrCast(&d_i),
            @ptrCast(&e_f),
        };
        try self.hip.launchKernel(self.fn_block_attn_res_fwd, .{ @intCast(T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// Backward for BOTH `Inkling2LoopBlockAttentionResidual` (Q=1 or Q=3)
    /// and `Inkling2LoopMessageAttentionResidual` (Q=4).
    pub fn blockAttnResBwd(
        self: *const MoeLossKernels,
        block_states_fp32: ?*const anyopaque,
        partial_state_fp32: ?*const anyopaque,
        queries_fp32: ?*const anyopaque,
        d_out_fp32: ?*const anyopaque,
        d_block_states_fp32: ?*anyopaque,
        d_partial_state_fp32: ?*anyopaque,
        d_queries_fp32: ?*anyopaque,
        T: usize,
        N_blocks: usize,
        Q: usize,
        D: usize,
        eps: f32,
        accumulate_block_grad: bool,
        stream: hipStream_t,
    ) Error!void {
        if (N_blocks + 1 > 16 or Q == 0 or Q > 4) return Error.InvalidDimension;
        if (T == 0) return;

        var p_blk = block_states_fp32;
        var p_part = partial_state_fp32;
        var p_q = queries_fp32;
        var p_do = d_out_fp32;
        var p_dblk = d_block_states_fp32;
        var p_dpart = d_partial_state_fp32;
        var p_dq = d_queries_fp32;
        var t_i: i32 = @intCast(T);
        var nb_i: i32 = @intCast(N_blocks);
        var e_f = eps;
        var acc_i: i32 = if (accumulate_block_grad) 1 else 0;

        // Exact-FP32 single-pass register-cached backward for D=2304 (576 threads = 1 f32x4/thread)
        if (D == 2304 and (Q == 1 or Q == 3 or Q == 4) and
            isAligned16(partial_state_fp32) and isAligned16(queries_fp32) and
            isAligned16(d_out_fp32) and isAligned16(d_partial_state_fp32) and
            (N_blocks == 0 or (isAligned16(block_states_fp32) and isAligned16(d_block_states_fp32))))
        {
            const S = N_blocks + 1;
            const func: hipFunction_t = switch (Q) {
                1 => if (S <= 4) self.fn_bar_bwd_d2304_s4_q1 else if (S <= 10) self.fn_bar_bwd_d2304_s10_q1 else self.fn_bar_bwd_d2304_s16_q1,
                3 => if (S <= 10) self.fn_bar_bwd_d2304_s10_q3 else self.fn_bar_bwd_d2304_s16_q3,
                4 => if (S <= 10) self.fn_bar_bwd_d2304_s10_q4 else self.fn_bar_bwd_d2304_s16_q4,
                else => unreachable,
            };
            var params_fast = [_]?*anyopaque{
                @ptrCast(&p_blk),  @ptrCast(&p_part),  @ptrCast(&p_q),  @ptrCast(&p_do),
                @ptrCast(&p_dblk), @ptrCast(&p_dpart), @ptrCast(&p_dq), @ptrCast(&t_i),
                @ptrCast(&nb_i),   @ptrCast(&e_f),     @ptrCast(&acc_i),
            };
            try self.hip.launchKernel(func, .{ @intCast(T), 1, 1 }, .{ 576, 1, 1 }, 0, stream, &params_fast);
            return;
        }

        var q_i: i32 = @intCast(Q);
        var d_i: i32 = @intCast(D);
        var params = [_]?*anyopaque{
            @ptrCast(&p_blk),  @ptrCast(&p_part),  @ptrCast(&p_q),   @ptrCast(&p_do),
            @ptrCast(&p_dblk), @ptrCast(&p_dpart), @ptrCast(&p_dq),  @ptrCast(&t_i),
            @ptrCast(&nb_i),   @ptrCast(&q_i),     @ptrCast(&d_i),   @ptrCast(&e_f),
            @ptrCast(&acc_i),
        };
        try self.hip.launchKernel(self.fn_block_attn_res_bwd, .{ @intCast(T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ========================================================================
    // 5. Rank-64 Loop Message Gate Fwd + Bwd
    // ========================================================================

    fn ensureMsgGateBlas(
        self: *const MoeLossKernels,
        chunk_t: usize,
        D: usize,
        R: usize,
        stream: hipStream_t,
    ) ?*MsgGateBlasState {
        const st = self.msg_blas;
        if (st.disabled) return null;

        if (st.blas == null) {
            st.blas = HipBlasLt.init(st.allocator, self.hip, MSG_GATE_BLAS_WS_BYTES) catch {
                st.disabled = true;
                return null;
            };
        }
        // Always refresh hip_ctx in case parent moved Hip after MoeLossKernels.init()
        st.blas.?.hip_ctx = self.hip;

        const half_bytes = alignUp(chunk_t * D * @sizeOf(u16), 256);
        const need_main = @max(chunk_t * 2 * D * @sizeOf(u16), half_bytes * 2);
        const need_lat = alignUp(chunk_t * R * @sizeOf(u16), 256);

        if (need_main > st.scratch_main_bytes) {
            if (st.scratch_main) |old| {
                self.hip.streamSynchronize(stream) catch {};
                self.hip.free(old) catch {};
                st.scratch_main = null;
                st.scratch_main_bytes = 0;
            }
            st.scratch_main = self.hip.malloc(need_main) catch return null;
            st.scratch_main_bytes = need_main;
            self.hip.memsetAsync(st.scratch_main, 0, need_main, stream) catch {};
        }

        if (need_lat > st.scratch_lat_bytes) {
            if (st.scratch_lat) |old| {
                self.hip.streamSynchronize(stream) catch {};
                self.hip.free(old) catch {};
                st.scratch_lat = null;
                st.scratch_lat_bytes = 0;
            }
            st.scratch_lat = self.hip.malloc(need_lat) catch return null;
            st.scratch_lat_bytes = need_lat;
            self.hip.memsetAsync(st.scratch_lat, 0, need_lat, stream) catch {};
        }

        return st;
    }

    fn messageGateFwdBlas(
        self: *const MoeLossKernels,
        h_fp32: ?*const anyopaque,
        m_fp32: ?*const anyopaque,
        down_w_bf16: ?*const anyopaque,
        forget_w_bf16: ?*const anyopaque,
        gain_w_bf16: ?*const anyopaque,
        g_lat_fp32: ?*anyopaque,
        out_fp32: ?*anyopaque,
        T: usize,
        D: usize,
        R: usize,
        eps: f32,
        stream: hipStream_t,
    ) Error!bool {
        const chunk_cap = @min(T, MSG_GATE_CHUNK_T);
        const st = self.ensureMsgGateBlas(chunk_cap, D, R, stream) orelse return false;
        const blas = &st.blas.?;

        // One-time pre-warm of backward-only hipBLASLt heuristic plans during fwd warmup
        // (writes only into scratch_main and g_lat_fp32, both immediately overwritten below).
        if (st.warmed_chunk_t != chunk_cap or st.warmed_d != D or st.warmed_r != R) {
            blas.gemmBf16ToF32(chunk_cap, R, D, 1.0, st.scratch_main, false, forget_w_bf16, false, 0.0, g_lat_fp32, stream) catch return false;
            blas.gemmBf16(chunk_cap, 2 * D, R, 1.0, st.scratch_lat, false, down_w_bf16, false, 0.0, st.scratch_main, stream) catch return false;
            st.warmed_chunk_t = chunk_cap;
            st.warmed_d = D;
            st.warmed_r = R;
        }

        var t_off: usize = 0;
        while (t_off < T) : (t_off += chunk_cap) {
            const cur_t = @min(T - t_off, chunk_cap);
            const h_c = hip_mod.constPtrAdd(h_fp32, t_off * D * @sizeOf(f32));
            const m_c = hip_mod.constPtrAdd(m_fp32, t_off * D * @sizeOf(f32));
            const g_lat_c = hip_mod.ptrAdd(g_lat_fp32, t_off * R * @sizeOf(f32));
            const out_c = hip_mod.ptrAdd(out_fp32, t_off * D * @sizeOf(f32));

            const half_off = alignUp(cur_t * D * @sizeOf(u16), 256);
            const f_raw_bf16 = st.scratch_main;
            const g_raw_bf16 = hip_mod.ptrAdd(st.scratch_main, half_off);

            // 1. Single-pass Unweighted RMSNorm([h, m]) -> gate_in_bf16 [cur_t, 2*D]
            {
                var p_h = h_c;
                var p_m = m_c;
                var p_gi = st.scratch_main;
                var t_i: i32 = @intCast(cur_t);
                var d_i: i32 = @intCast(D);
                var e_f = eps;
                var params = [_]?*anyopaque{
                    @ptrCast(&p_h), @ptrCast(&p_m), @ptrCast(&p_gi),
                    @ptrCast(&t_i), @ptrCast(&d_i), @ptrCast(&e_f),
                };
                try self.hip.launchKernel(self.fn_msg_gate_norm_pack_bf16, .{ @intCast(cur_t), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }

            // 2. g_lat_c [cur_t, R] FP32 = gate_in_bf16 [cur_t, 2*D] @ down_w^T [2*D, R]
            blas.gemmBf16ToF32(cur_t, R, 2 * D, 1.0, st.scratch_main, false, down_w_bf16, true, 0.0, g_lat_c, stream) catch return false;

            // 3. Cast g_lat_c [cur_t, R] -> scratch_lat [cur_t, R] BF16
            try self.fp32ToBf16(g_lat_c, st.scratch_lat, cur_t * R, stream);

            // 4. f_raw [cur_t, D] & g_raw [cur_t, D] BF16 via WMMA GEMMs (reusing scratch_main)
            blas.gemmBf16(cur_t, D, R, 1.0, st.scratch_lat, false, forget_w_bf16, true, 0.0, f_raw_bf16, stream) catch return false;
            blas.gemmBf16(cur_t, D, R, 1.0, st.scratch_lat, false, gain_w_bf16, true, 0.0, g_raw_bf16, stream) catch return false;

            // 5. Fused tanh mix: out = (1 - tanh(f_raw)) * h + tanh(g_raw) * m
            {
                const n_elems = cur_t * D;
                var p_h = h_c;
                var p_m = m_c;
                var p_fr: ?*const anyopaque = f_raw_bf16;
                var p_gr: ?*const anyopaque = g_raw_bf16;
                var p_out = out_c;
                var n_ll: i64 = @intCast(n_elems);
                var params = [_]?*anyopaque{
                    @ptrCast(&p_h),  @ptrCast(&p_m),   @ptrCast(&p_fr),
                    @ptrCast(&p_gr), @ptrCast(&p_out), @ptrCast(&n_ll),
                };
                const n_vec4 = (n_elems + 3) / 4;
                try self.hip.launchKernel(self.fn_msg_gate_apply_mix_bf16_fwd, .{ ceilDiv(n_vec4, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }
        }
        return true;
    }

    fn messageGateBwdBlas(
        self: *const MoeLossKernels,
        h_fp32: ?*const anyopaque,
        m_fp32: ?*const anyopaque,
        g_lat_fp32: ?*const anyopaque,
        down_w_bf16: ?*const anyopaque,
        forget_w_bf16: ?*const anyopaque,
        gain_w_bf16: ?*const anyopaque,
        d_out_fp32: ?*const anyopaque,
        d_g_lat_scratch_fp32: ?*anyopaque,
        d_h_fp32: ?*anyopaque,
        d_m_fp32: ?*anyopaque,
        T: usize,
        D: usize,
        R: usize,
        eps: f32,
        stream: hipStream_t,
    ) Error!bool {
        const chunk_cap = @min(T, MSG_GATE_CHUNK_T);
        const st = self.ensureMsgGateBlas(chunk_cap, D, R, stream) orelse return false;
        const blas = &st.blas.?;

        var t_off: usize = 0;
        while (t_off < T) : (t_off += chunk_cap) {
            const cur_t = @min(T - t_off, chunk_cap);
            const h_c = hip_mod.constPtrAdd(h_fp32, t_off * D * @sizeOf(f32));
            const m_c = hip_mod.constPtrAdd(m_fp32, t_off * D * @sizeOf(f32));
            const g_lat_c = hip_mod.constPtrAdd(g_lat_fp32, t_off * R * @sizeOf(f32));
            const d_out_c = hip_mod.constPtrAdd(d_out_fp32, t_off * D * @sizeOf(f32));
            const d_g_lat_c = hip_mod.ptrAdd(d_g_lat_scratch_fp32, t_off * R * @sizeOf(f32));
            const d_h_c = hip_mod.ptrAdd(d_h_fp32, t_off * D * @sizeOf(f32));
            const d_m_c = hip_mod.ptrAdd(d_m_fp32, t_off * D * @sizeOf(f32));

            const half_off = alignUp(cur_t * D * @sizeOf(u16), 256);
            const f_buf = st.scratch_main;
            const g_buf = hip_mod.ptrAdd(st.scratch_main, half_off);

            // 1. Cast g_lat_c [cur_t, R] -> scratch_lat [cur_t, R] BF16
            try self.fp32ToBf16(g_lat_c, st.scratch_lat, cur_t * R, stream);

            // 2. Recompute f_raw, g_raw [cur_t, D] BF16 via WMMA GEMMs
            blas.gemmBf16(cur_t, D, R, 1.0, st.scratch_lat, false, forget_w_bf16, true, 0.0, f_buf, stream) catch return false;
            blas.gemmBf16(cur_t, D, R, 1.0, st.scratch_lat, false, gain_w_bf16, true, 0.0, g_buf, stream) catch return false;

            // 3. Fused mix backward: direct d_h, d_m + in-place df_raw (f_buf), dg_raw (g_buf)
            {
                const n_elems = cur_t * D;
                var p_h = h_c;
                var p_m = m_c;
                var p_do = d_out_c;
                var p_fb = f_buf;
                var p_gb = g_buf;
                var p_dh = d_h_c;
                var p_dm = d_m_c;
                var n_ll: i64 = @intCast(n_elems);
                var params = [_]?*anyopaque{
                    @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_do),
                    @ptrCast(&p_fb), @ptrCast(&p_gb), @ptrCast(&p_dh),
                    @ptrCast(&p_dm), @ptrCast(&n_ll),
                };
                const n_vec4 = (n_elems + 3) / 4;
                try self.hip.launchKernel(self.fn_msg_gate_apply_mix_bf16_bwd, .{ ceilDiv(n_vec4, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }

            // 4. d_g_lat_c [cur_t, R] FP32 = df_raw @ forget_w + dg_raw @ gain_w
            blas.gemmBf16ToF32(cur_t, R, D, 1.0, f_buf, false, forget_w_bf16, false, 0.0, d_g_lat_c, stream) catch return false;
            blas.gemmBf16ToF32(cur_t, R, D, 1.0, g_buf, false, gain_w_bf16, false, 1.0, d_g_lat_c, stream) catch return false;

            // 5. Cast d_g_lat_c -> scratch_lat BF16, then d_gate_in [cur_t, 2*D] = d_g_lat @ down_w
            try self.fp32ToBf16(d_g_lat_c, st.scratch_lat, cur_t * R, stream);
            blas.gemmBf16(cur_t, 2 * D, R, 1.0, st.scratch_lat, false, down_w_bf16, false, 0.0, st.scratch_main, stream) catch return false;

            // 6. Single-pass Unweighted RMSNorm backward + accumulate into d_h_c, d_m_c
            {
                var p_h = h_c;
                var p_m = m_c;
                var p_dg: ?*const anyopaque = st.scratch_main;
                var p_dh = d_h_c;
                var p_dm = d_m_c;
                var t_i: i32 = @intCast(cur_t);
                var d_i: i32 = @intCast(D);
                var e_f = eps;
                var params = [_]?*anyopaque{
                    @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_dg),
                    @ptrCast(&p_dh), @ptrCast(&p_dm), @ptrCast(&t_i),
                    @ptrCast(&d_i),  @ptrCast(&e_f),
                };
                try self.hip.launchKernel(self.fn_msg_gate_norm_bwd_add_bf16, .{ @intCast(cur_t), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
            }
        }
        return true;
    }

    /// Forward `Inkling2LoopMessageGate`: `out = (1 - tanh(forget)) * h + tanh(gain) * m`.
    /// `g_lat_fp32` is a tiny `[T, R]` FP32 buffer saved for backward (16 MiB at T=65536, R=64).
    pub fn messageGateFwd(
        self: *const MoeLossKernels,
        h_fp32: ?*const anyopaque,
        m_fp32: ?*const anyopaque,
        down_w_bf16: ?*const anyopaque,
        forget_w_bf16: ?*const anyopaque,
        gain_w_bf16: ?*const anyopaque,
        g_lat_fp32: ?*anyopaque,
        out_fp32: ?*anyopaque,
        T: usize,
        D: usize,
        R: usize,
        eps: f32,
        stream: hipStream_t,
    ) Error!void {
        if (R == 0 or R > 128 or D > 4096) return Error.InvalidDimension;
        if (T == 0) return;

        if (T >= 9 and T <= 512 and D == 2304 and R == 64 and self.msg_splitd_scratch != null and
            isAligned16(h_fp32) and isAligned16(m_fp32) and isAligned16(down_w_bf16) and
            isAligned16(forget_w_bf16) and isAligned16(gain_w_bf16) and isAligned16(g_lat_fp32) and
            isAligned16(out_fp32))
        {
            const n_t = ceilDiv(T, 16);
            const split_d = selectMsgGateSplitD(n_t);
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_dw = down_w_bf16;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_sc = self.msg_splitd_scratch;
            var p_sc_c: ?*const anyopaque = self.msg_splitd_scratch;
            var p_gl = g_lat_fp32;
            var p_out = out_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var sd_i: i32 = @intCast(split_d);
            var e_f = eps;

            var params_p1 = [_]?*anyopaque{
                @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_dw), @ptrCast(&p_sc),
                @ptrCast(&t_i),  @ptrCast(&d_i),  @ptrCast(&sd_i),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_fwd_splitd_p1, .{ n_t, split_d, 1 }, .{ 128, 1, 1 }, 0, stream, &params_p1);

            var params_p2 = [_]?*anyopaque{
                @ptrCast(&p_h),   @ptrCast(&p_m),    @ptrCast(&p_fw),  @ptrCast(&p_gw),
                @ptrCast(&p_sc_c), @ptrCast(&p_gl),  @ptrCast(&p_out), @ptrCast(&t_i),
                @ptrCast(&d_i),   @ptrCast(&sd_i),   @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_fwd_splitd_p2, .{ n_t, split_d, 1 }, .{ 128, 1, 1 }, 0, stream, &params_p2);
            return;
        }

        if (T >= MSG_GATE_BLAS_MIN_T and D >= MSG_GATE_BLAS_MIN_D and (D % 64) == 0 and R == 64 and
            isAligned16(h_fp32) and isAligned16(m_fp32) and isAligned16(down_w_bf16) and
            isAligned16(forget_w_bf16) and isAligned16(gain_w_bf16) and isAligned16(g_lat_fp32) and
            isAligned16(out_fp32))
        {
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_dw = down_w_bf16;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_gl = g_lat_fp32;
            var p_out = out_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var e_f = eps;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h),   @ptrCast(&p_m),  @ptrCast(&p_dw),
                @ptrCast(&p_fw),  @ptrCast(&p_gw), @ptrCast(&p_gl),
                @ptrCast(&p_out), @ptrCast(&t_i),  @ptrCast(&d_i),
                @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_fwd, .{ ceilDiv(T, 16), 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
            return;
        }

        if (T >= MSG_GATE_BLAS_MIN_T and D >= MSG_GATE_BLAS_MIN_D and R >= MSG_GATE_BLAS_MIN_R) {
            if (try self.messageGateFwdBlas(
                h_fp32,
                m_fp32,
                down_w_bf16,
                forget_w_bf16,
                gain_w_bf16,
                g_lat_fp32,
                out_fp32,
                T,
                D,
                R,
                eps,
                stream,
            )) {
                return;
            }
        }

        {
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_dw = down_w_bf16;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_gl = g_lat_fp32;
            var p_out = out_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var r_i: i32 = @intCast(R);
            var e_f = eps;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h),   @ptrCast(&p_m),  @ptrCast(&p_dw),
                @ptrCast(&p_fw),  @ptrCast(&p_gw), @ptrCast(&p_gl),
                @ptrCast(&p_out), @ptrCast(&t_i),  @ptrCast(&d_i),
                @ptrCast(&r_i),   @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_fused_small_t_fwd, .{ @intCast(T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    /// Backward `Inkling2LoopMessageGate`: computes exact `d_h` and `d_m` (using `g_lat` + scratch `d_g_lat` `[T, R]`).
    pub fn messageGateBwd(
        self: *const MoeLossKernels,
        h_fp32: ?*const anyopaque,
        m_fp32: ?*const anyopaque,
        g_lat_fp32: ?*const anyopaque,
        down_w_bf16: ?*const anyopaque,
        forget_w_bf16: ?*const anyopaque,
        gain_w_bf16: ?*const anyopaque,
        d_out_fp32: ?*const anyopaque,
        d_g_lat_scratch_fp32: ?*anyopaque,
        d_h_fp32: ?*anyopaque,
        d_m_fp32: ?*anyopaque,
        T: usize,
        D: usize,
        R: usize,
        eps: f32,
        stream: hipStream_t,
    ) Error!void {
        if (R == 0 or R > 128 or D > 4096) return Error.InvalidDimension;
        if (T == 0) return;

        if (T >= 9 and T <= 512 and D == 2304 and R == 64 and self.msg_splitd_scratch != null and
            isAligned16(h_fp32) and isAligned16(m_fp32) and isAligned16(g_lat_fp32) and
            isAligned16(down_w_bf16) and isAligned16(forget_w_bf16) and isAligned16(gain_w_bf16) and
            isAligned16(d_out_fp32) and isAligned16(d_g_lat_scratch_fp32) and
            isAligned16(d_h_fp32) and isAligned16(d_m_fp32))
        {
            const n_t = ceilDiv(T, 16);
            const split_d = selectMsgGateSplitD(n_t);
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_gl = g_lat_fp32;
            var p_dw = down_w_bf16;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_do = d_out_fp32;
            var p_sc = self.msg_splitd_scratch;
            var p_sc_c: ?*const anyopaque = self.msg_splitd_scratch;
            var p_dgl = d_g_lat_scratch_fp32;
            var p_dh = d_h_fp32;
            var p_dm = d_m_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var sd_i: i32 = @intCast(split_d);
            var e_f = eps;

            var params_p1 = [_]?*anyopaque{
                @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_gl), @ptrCast(&p_dw),
                @ptrCast(&p_fw), @ptrCast(&p_gw), @ptrCast(&p_do), @ptrCast(&p_sc),
                @ptrCast(&t_i),  @ptrCast(&d_i),  @ptrCast(&sd_i),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_bwd_splitd_p1, .{ n_t, split_d, 1 }, .{ 128, 1, 1 }, 0, stream, &params_p1);

            var params_p2 = [_]?*anyopaque{
                @ptrCast(&p_h),    @ptrCast(&p_m),   @ptrCast(&p_gl),  @ptrCast(&p_dw),
                @ptrCast(&p_fw),   @ptrCast(&p_gw),  @ptrCast(&p_do),  @ptrCast(&p_sc_c),
                @ptrCast(&p_dgl),  @ptrCast(&p_dh),  @ptrCast(&p_dm),  @ptrCast(&t_i),
                @ptrCast(&d_i),    @ptrCast(&sd_i),  @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_bwd_splitd_p2, .{ n_t, split_d, 1 }, .{ 128, 1, 1 }, 0, stream, &params_p2);
            return;
        }

        if (T >= MSG_GATE_BLAS_MIN_T and D >= MSG_GATE_BLAS_MIN_D and (D % 64) == 0 and R == 64 and
            isAligned16(h_fp32) and isAligned16(m_fp32) and isAligned16(g_lat_fp32) and
            isAligned16(down_w_bf16) and isAligned16(forget_w_bf16) and isAligned16(gain_w_bf16) and
            isAligned16(d_out_fp32) and isAligned16(d_g_lat_scratch_fp32) and
            isAligned16(d_h_fp32) and isAligned16(d_m_fp32))
        {
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_gl = g_lat_fp32;
            var p_dw = down_w_bf16;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_do = d_out_fp32;
            var p_dgl = d_g_lat_scratch_fp32;
            var p_dh = d_h_fp32;
            var p_dm = d_m_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var e_f = eps;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h),   @ptrCast(&p_m),   @ptrCast(&p_gl),
                @ptrCast(&p_dw),  @ptrCast(&p_fw),  @ptrCast(&p_gw),
                @ptrCast(&p_do),  @ptrCast(&p_dgl), @ptrCast(&p_dh),
                @ptrCast(&p_dm),  @ptrCast(&t_i),   @ptrCast(&d_i),
                @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_wmma_r64_bwd, .{ ceilDiv(T, 16), 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
            return;
        }

        if (T >= MSG_GATE_BLAS_MIN_T and D >= MSG_GATE_BLAS_MIN_D and R >= MSG_GATE_BLAS_MIN_R) {
            if (try self.messageGateBwdBlas(
                h_fp32,
                m_fp32,
                g_lat_fp32,
                down_w_bf16,
                forget_w_bf16,
                gain_w_bf16,
                d_out_fp32,
                d_g_lat_scratch_fp32,
                d_h_fp32,
                d_m_fp32,
                T,
                D,
                R,
                eps,
                stream,
            )) {
                return;
            }
        }

        {
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_gl = g_lat_fp32;
            var p_fw = forget_w_bf16;
            var p_gw = gain_w_bf16;
            var p_do = d_out_fp32;
            var p_dh = d_h_fp32;
            var p_dm = d_m_fp32;
            var p_dgl = d_g_lat_scratch_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var r_i: i32 = @intCast(R);
            var params = [_]?*anyopaque{
                @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_gl),
                @ptrCast(&p_fw), @ptrCast(&p_gw), @ptrCast(&p_do),
                @ptrCast(&p_dh), @ptrCast(&p_dm), @ptrCast(&p_dgl),
                @ptrCast(&t_i),  @ptrCast(&d_i),  @ptrCast(&r_i),
            };
            try self.hip.launchKernel(self.fn_msg_gate_mix_bwd, .{ @intCast(T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        {
            var p_h = h_fp32;
            var p_m = m_fp32;
            var p_dw = down_w_bf16;
            var p_dgl: ?*const anyopaque = d_g_lat_scratch_fp32;
            var p_dh = d_h_fp32;
            var p_dm = d_m_fp32;
            var t_i: i32 = @intCast(T);
            var d_i: i32 = @intCast(D);
            var r_i: i32 = @intCast(R);
            var e_f = eps;
            var params = [_]?*anyopaque{
                @ptrCast(&p_h),  @ptrCast(&p_m),  @ptrCast(&p_dw), @ptrCast(&p_dgl),
                @ptrCast(&p_dh), @ptrCast(&p_dm), @ptrCast(&t_i),  @ptrCast(&d_i),
                @ptrCast(&r_i),  @ptrCast(&e_f),
            };
            try self.hip.launchKernel(self.fn_msg_gate_down_bwd, .{ @intCast(T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    // ========================================================================
    // 6. Chunked Softcap-30 Cross-Entropy & Tinker RL Losses
    // ========================================================================

    /// Single-pass fused Softcap-30 Cross-Entropy: computes per-token logprobs, per-token NLL,
    /// AND exact `d_logits_raw` (including `1 - tanh^2(x / softcap)` Jacobian).
    /// Supports IN-PLACE (`d_logits_raw == logits_raw`).
    pub fn softcapCrossEntropyFused(
        self: *const MoeLossKernels,
        logits_raw_fp32: ?*const anyopaque,
        targets_i32: ?*const anyopaque,
        weights_fp32: ?*const anyopaque,
        out_logprobs_fp32: ?*anyopaque,
        out_nll_fp32: ?*anyopaque,
        d_logits_raw_fp32: ?*anyopaque,
        chunk_T: usize,
        V: usize,
        softcap: f32,
        inv_weight_sum: f32,
        stream: hipStream_t,
    ) Error!void {
        if (chunk_T == 0 or V == 0) return;

        var p_log = logits_raw_fp32;
        var p_tgt = targets_i32;
        var p_w = weights_fp32;
        var p_lp = out_logprobs_fp32;
        var p_nll = out_nll_fp32;
        var p_dlog = d_logits_raw_fp32;
        var ct_i: i32 = @intCast(chunk_T);
        var v_i: i32 = @intCast(V);
        var sc = softcap;
        var iws = inv_weight_sum;

        var params = [_]?*anyopaque{
            @ptrCast(&p_log),  @ptrCast(&p_tgt), @ptrCast(&p_w),
            @ptrCast(&p_lp),   @ptrCast(&p_nll), @ptrCast(&p_dlog),
            @ptrCast(&ct_i),   @ptrCast(&v_i),   @ptrCast(&sc),
            @ptrCast(&iws),
        };
        if (V >= 32768) {
            try self.hip.launchKernel(self.fn_softcap_ce_fused_1024, .{ @intCast(chunk_T), 1, 1 }, .{ 1024, 1, 1 }, 0, stream, &params);
        } else {
            try self.hip.launchKernel(self.fn_softcap_ce_fused, .{ @intCast(chunk_T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }

    pub fn softcapLogprobsFwd(
        self: *const MoeLossKernels,
        logits_raw_fp32: ?*const anyopaque,
        targets_i32: ?*const anyopaque,
        out_logprobs_fp32: ?*anyopaque,
        out_lse_fp32: ?*anyopaque,
        chunk_T: usize,
        V: usize,
        softcap: f32,
        stream: hipStream_t,
    ) Error!void {
        if (chunk_T == 0 or V == 0) return;

        var p_log = logits_raw_fp32;
        var p_tgt = targets_i32;
        var p_lp = out_logprobs_fp32;
        var p_lse = out_lse_fp32;
        var ct_i: i32 = @intCast(chunk_T);
        var v_i: i32 = @intCast(V);
        var sc = softcap;

        var params = [_]?*anyopaque{
            @ptrCast(&p_log), @ptrCast(&p_tgt), @ptrCast(&p_lp), @ptrCast(&p_lse),
            @ptrCast(&ct_i),  @ptrCast(&v_i),   @ptrCast(&sc),
        };
        try self.hip.launchKernel(self.fn_softcap_logprobs_fwd, .{ @intCast(chunk_T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    pub fn softcapLogprobsBwd(
        self: *const MoeLossKernels,
        logits_raw_fp32: ?*const anyopaque,
        lse_fp32: ?*const anyopaque,
        targets_i32: ?*const anyopaque,
        d_logprob_fp32: ?*const anyopaque,
        d_logits_raw_fp32: ?*anyopaque,
        chunk_T: usize,
        V: usize,
        softcap: f32,
        stream: hipStream_t,
    ) Error!void {
        if (chunk_T == 0 or V == 0) return;

        var p_log = logits_raw_fp32;
        var p_lse = lse_fp32;
        var p_tgt = targets_i32;
        var p_dlp = d_logprob_fp32;
        var p_dlog = d_logits_raw_fp32;
        var ct_i: i32 = @intCast(chunk_T);
        var v_i: i32 = @intCast(V);
        var sc = softcap;

        var params = [_]?*anyopaque{
            @ptrCast(&p_log),  @ptrCast(&p_lse), @ptrCast(&p_tgt),
            @ptrCast(&p_dlp),  @ptrCast(&p_dlog),
            @ptrCast(&ct_i),   @ptrCast(&v_i),   @ptrCast(&sc),
        };
        try self.hip.launchKernel(self.fn_softcap_logprobs_bwd, .{ @intCast(chunk_T), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// Compute Tinker RL loss (`cross_entropy`, `importance_sampling`, `ppo`, `dr_grpo`, `cispo`, `dro`):
    /// outputs scalar loss `[1]` and exact per-token gradient multipliers `d_logprob [T]`.
    pub fn tinkerRlLossFwdBwd(
        self: *const MoeLossKernels,
        logp_fp32: ?*const anyopaque,
        old_logp_fp32: ?*const anyopaque,
        ref_logp_fp32: ?*const anyopaque,
        advantages_fp32: ?*const anyopaque,
        weights_fp32: ?*const anyopaque,
        out_token_loss_fp32: ?*anyopaque,
        out_d_logprob_fp32: ?*anyopaque,
        out_scalar_loss_fp32: ?*anyopaque,
        T: usize,
        cfg: RlLossConfig,
        stream: hipStream_t,
    ) Error!void {
        if (T == 0) return;

        var p_lp = logp_fp32;
        var p_olp = old_logp_fp32;
        var p_rlp = ref_logp_fp32;
        var p_adv = advantages_fp32;
        var p_w = weights_fp32;
        var p_tl = out_token_loss_fp32;
        var p_dlp = out_d_logprob_fp32;
        var p_sl = out_scalar_loss_fp32;
        var t_i: i32 = @intCast(T);
        var lt_i: i32 = @intFromEnum(cfg.loss_type);
        var inv_n = cfg.inv_norm;
        var cl = cfg.clip_low_bound;
        var ch = cfg.clip_high_bound;
        var kb = cfg.kl_beta;

        var params = [_]?*anyopaque{
            @ptrCast(&p_lp),  @ptrCast(&p_olp), @ptrCast(&p_rlp), @ptrCast(&p_adv),
            @ptrCast(&p_w),   @ptrCast(&p_tl),  @ptrCast(&p_dlp), @ptrCast(&p_sl),
            @ptrCast(&t_i),   @ptrCast(&lt_i),  @ptrCast(&inv_n),
            @ptrCast(&cl),    @ptrCast(&ch),    @ptrCast(&kb),
        };
        try self.hip.launchKernel(self.fn_tinker_rl_loss, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // ========================================================================
    // 7. Unified Soft-Prompt Optimizers: AdamW (ELM) & Muon (CSPD)
    // ========================================================================

    /// GPU FP32 AdamW step with optional GPU-side global L2 grad norm clipping.
    /// `norm_sq_scratch_fp32` is a `[1]` float GPU buffer (pass `null` to skip clipping).
    pub fn adamwStep(
        self: *const MoeLossKernels,
        param_fp32: ?*anyopaque,
        grad_fp32: ?*const anyopaque,
        m_fp32: ?*anyopaque,
        v_fp32: ?*anyopaque,
        norm_sq_scratch_fp32: ?*anyopaque,
        N: usize,
        p: AdamWParams,
        stream: hipStream_t,
    ) Error!void {
        if (N == 0) return;

        if (norm_sq_scratch_fp32 != null and p.max_grad_norm > 0.0) {
            var p_g = grad_fp32;
            var p_ns = norm_sq_scratch_fp32;
            var n_i: i32 = @intCast(N);
            var norm_params = [_]?*anyopaque{ @ptrCast(&p_g), @ptrCast(&p_ns), @ptrCast(&n_i) };
            try self.hip.launchKernel(self.fn_grad_l2_norm_sq, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &norm_params);
        }

        const step_f: f64 = @floatFromInt(@max(p.step, 1));
        const inv_bc1: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, p.beta1), step_f)));
        const inv_bc2: f32 = @floatCast(1.0 / (1.0 - std.math.pow(f64, @as(f64, p.beta2), step_f)));

        var p_param = param_fp32;
        var p_grad = grad_fp32;
        var p_m = m_fp32;
        var p_v = v_fp32;
        var p_ns: ?*const anyopaque = norm_sq_scratch_fp32;
        var n_i: i32 = @intCast(N);
        var lr = p.lr;
        var b1 = p.beta1;
        var b2 = p.beta2;
        var eps = p.eps;
        var wd = p.weight_decay;
        var mgn = p.max_grad_norm;
        var ib1 = inv_bc1;
        var ib2 = inv_bc2;

        var params = [_]?*anyopaque{
            @ptrCast(&p_param), @ptrCast(&p_grad), @ptrCast(&p_m),  @ptrCast(&p_v),
            @ptrCast(&p_ns),    @ptrCast(&n_i),    @ptrCast(&lr),   @ptrCast(&b1),
            @ptrCast(&b2),      @ptrCast(&eps),    @ptrCast(&wd),   @ptrCast(&mgn),
            @ptrCast(&ib1),     @ptrCast(&ib2),
        };
        try self.hip.launchKernel(self.fn_adamw_step, .{ ceilDiv(N, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    /// GPU FP32 Muon step on `[K, D]` soft prompt (Nesterov momentum + 5x Newton-Schulz
    /// orthogonalization + Moonlight/CSPD `0.2 * sqrt(max(K, D))` RMS scaling).
    pub fn muonStep(
        self: *const MoeLossKernels,
        param_fp32: ?*anyopaque,
        grad_fp32: ?*const anyopaque,
        mom_fp32: ?*anyopaque,
        scratch: *const MuonScratch,
        K: usize,
        D: usize,
        p: MuonParams,
        stream: hipStream_t,
    ) Error!void {
        if (K == 0 or D == 0) return;
        if (K > scratch.k_cap or D > scratch.d_cap) return Error.InvalidDimension;

        const N = K * D;
        const transpose = K > D;
        const R = @min(K, D);
        const C = @max(K, D);

        // 1. Nesterov momentum + ||U||_F^2
        {
            var p_g = grad_fp32;
            var p_m = mom_fp32;
            var p_u: ?*anyopaque = scratch.u_buf;
            var p_ns: ?*anyopaque = scratch.norm_sq;
            var n_i: i32 = @intCast(N);
            var mom = p.momentum;
            var nest: i32 = if (p.nesterov) 1 else 0;
            var params = [_]?*anyopaque{
                @ptrCast(&p_g), @ptrCast(&p_m), @ptrCast(&p_u), @ptrCast(&p_ns),
                @ptrCast(&n_i), @ptrCast(&mom), @ptrCast(&nest),
            };
            try self.hip.launchKernel(self.fn_muon_nesterov, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }

        // 2. Frobenius normalize (and transpose if K > D) -> scratch.x_buf_a
        {
            var p_u: ?*const anyopaque = scratch.u_buf;
            var p_x: ?*anyopaque = scratch.x_buf_a;
            var p_ns: ?*const anyopaque = scratch.norm_sq;
            var k_i: i32 = @intCast(K);
            var d_i: i32 = @intCast(D);
            var tr_i: i32 = if (transpose) 1 else 0;
            var params = [_]?*anyopaque{
                @ptrCast(&p_u), @ptrCast(&p_x), @ptrCast(&p_ns),
                @ptrCast(&k_i), @ptrCast(&d_i), @ptrCast(&tr_i),
            };
            try self.hip.launchKernel(self.fn_muon_frob_norm, .{ ceilDiv(N, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }

        // 3. Newton-Schulz iterations (ping-pong between x_buf_a and x_buf_b)
        var x_cur: *anyopaque = scratch.x_buf_a;
        var x_nxt: *anyopaque = scratch.x_buf_b;
        const grid_rr = [3]u32{ ceilDiv(R, 16), ceilDiv(R, 16), 1 };
        const grid_rc = [3]u32{ ceilDiv(C, 16), ceilDiv(R, 16), 1 };
        const blk_16 = [3]u32{ 16, 16, 1 };

        var iter: u32 = 0;
        while (iter < p.ns_steps) : (iter += 1) {
            // A = X @ X^T  [R, R]
            {
                var p_x: ?*const anyopaque = x_cur;
                var p_a: ?*anyopaque = scratch.gram_a;
                var r_i: i32 = @intCast(R);
                var c_i: i32 = @intCast(C);
                var params = [_]?*anyopaque{ @ptrCast(&p_x), @ptrCast(&p_a), @ptrCast(&r_i), @ptrCast(&c_i) };
                try self.hip.launchKernel(self.fn_ns_gram_xxt, grid_rr, blk_16, 0, stream, &params);
            }
            // B = b*A + c*(A @ A)  [R, R]
            {
                var p_a: ?*const anyopaque = scratch.gram_a;
                var p_b: ?*anyopaque = scratch.poly_b;
                var r_i: i32 = @intCast(R);
                var b_c = p.ns_b;
                var c_c = p.ns_c;
                var params = [_]?*anyopaque{ @ptrCast(&p_a), @ptrCast(&p_b), @ptrCast(&r_i), @ptrCast(&b_c), @ptrCast(&c_c) };
                try self.hip.launchKernel(self.fn_ns_poly_b, grid_rr, blk_16, 0, stream, &params);
            }
            // X_next = a*X + B @ X  [R, C]
            {
                var p_x: ?*const anyopaque = x_cur;
                var p_b: ?*const anyopaque = scratch.poly_b;
                var p_xo: ?*anyopaque = x_nxt;
                var r_i: i32 = @intCast(R);
                var c_i: i32 = @intCast(C);
                var a_c = p.ns_a;
                var params = [_]?*anyopaque{
                    @ptrCast(&p_x), @ptrCast(&p_b), @ptrCast(&p_xo),
                    @ptrCast(&r_i), @ptrCast(&c_i), @ptrCast(&a_c),
                };
                try self.hip.launchKernel(self.fn_ns_update_x, grid_rc, blk_16, 0, stream, &params);
            }
            const tmp = x_cur;
            x_cur = x_nxt;
            x_nxt = tmp;
        }

        // 4. Apply RMS-scaled orthogonal update to param[K, D]
        {
            var p_param = param_fp32;
            var p_orth: ?*const anyopaque = x_cur;
            var k_i: i32 = @intCast(K);
            var d_i: i32 = @intCast(D);
            var lr = p.lr;
            var wd = p.weight_decay;
            var rms_m = p.rms_scale_mult;
            var tr_i: i32 = if (transpose) 1 else 0;
            var params = [_]?*anyopaque{
                @ptrCast(&p_param), @ptrCast(&p_orth), @ptrCast(&k_i), @ptrCast(&d_i),
                @ptrCast(&lr),      @ptrCast(&wd),     @ptrCast(&rms_m), @ptrCast(&tr_i),
            };
            try self.hip.launchKernel(self.fn_muon_apply_update, .{ ceilDiv(N, 256), 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
    }
};
