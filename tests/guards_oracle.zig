const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const kernels_moe = @import("kernels_moe");
const model = @import("model");

const Hip = rocm.Hip;
const HipRtc = rocm.HipRtc;
const AttnKernels = kernels_attn.AttnKernels;
const MoeLossKernels = kernels_moe.MoeLossKernels;
const f32ToBf16 = rocm.f32ToBf16;
const bf16ToF32 = rocm.bf16ToF32;

const ErrStats = struct {
    max_abs: f64,
    rel_l2: f64,
    all_finite: bool,
};

fn cmpBf16(got: []const u16, ref: []const f64) ErrStats {
    var max_abs: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var finite = true;
    for (got, ref) |gb, r| {
        const g: f64 = bf16ToF32(gb);
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) finite = false;
        const d = @abs(g - r);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return .{
        .max_abs = max_abs,
        .rel_l2 = @sqrt(diff_sq) / (@sqrt(ref_sq) + 1e-12),
        .all_finite = finite,
    };
}

fn cmpF32(got: []const f32, ref: []const f64) ErrStats {
    var max_abs: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var finite = true;
    for (got, ref) |gf, r| {
        const g: f64 = gf;
        if (!std.math.isFinite(g) or !std.math.isFinite(r)) finite = false;
        const d = @abs(g - r);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return .{
        .max_abs = max_abs,
        .rel_l2 = @sqrt(diff_sq) / (@sqrt(ref_sq) + 1e-12),
        .all_finite = finite,
    };
}

fn randVal(rng: *std.Random.DefaultPrng, scale: f32) f32 {
    return (rng.random().float(f32) * 2.0 - 1.0) * scale;
}

fn uploadSlice(hip: *const Hip, comptime T: type, s: []const T) !*anyopaque {
    const p = try hip.malloc(s.len * @sizeOf(T));
    errdefer hip.free(p) catch {};
    try hip.memcpyHtoD(p, std.mem.sliceAsBytes(s));
    return p;
}

fn downloadSlice(hip: *const Hip, comptime T: type, dst: []T, src: *const anyopaque) !void {
    try hip.memcpyDtoH(std.mem.sliceAsBytes(dst), src);
}

// =============================================================================
// Guard 1 & 2: FlashAttention-2 Fwd + Bwd (Global T=137 & SWA-1024+Pin-19 T=1091)
//              verified against exact CPU FP64 oracle (fused rel_states + sink)
// =============================================================================
const FaGuardResult = struct {
    pass: bool,
    o_rel: f64,
    dq_rel: f64,
    dk_rel: f64,
    dv_rel: f64,
    dsink_rel: f64,
};

fn runFaGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    attn_k: *const AttnKernels,
    stream: rocm.hip.hipStream_t,
    seed: u64,
    T: u32,
    H_q: u32,
    H_kv: u32,
    D: u32,
    window: u32,
    pin_len: u32,
) !FaGuardResult {
    const D_REL: u32 = 16;
    const REL_EXTENT: u32 = 1024;
    var rng = std.Random.DefaultPrng.init(seed);

    const h_q = try alloc.alloc(u16, @as(usize, T) * H_q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, @as(usize, T) * H_kv * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, @as(usize, T) * H_kv * D);
    defer alloc.free(h_v);
    const h_do = try alloc.alloc(u16, @as(usize, T) * H_q * D);
    defer alloc.free(h_do);
    const h_rs = try alloc.alloc(u16, @as(usize, T) * H_q * D_REL);
    defer alloc.free(h_rs);
    const h_rp = try alloc.alloc(u16, @as(usize, D_REL) * REL_EXTENT);
    defer alloc.free(h_rp);
    const h_sink = try alloc.alloc(f32, @as(usize, H_q) * T);
    defer alloc.free(h_sink);

    for (h_q) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_k) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_v) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_do) |*x| x.* = f32ToBf16(randVal(&rng, 0.4));
    for (h_rs) |*x| x.* = f32ToBf16(randVal(&rng, 0.3));
    for (h_rp) |*x| x.* = f32ToBf16(randVal(&rng, 0.2));
    for (h_sink) |*x| x.* = randVal(&rng, 0.5);

    const d_q = try uploadSlice(hip, u16, h_q);
    defer hip.free(d_q) catch {};
    const d_k = try uploadSlice(hip, u16, h_k);
    defer hip.free(d_k) catch {};
    const d_v = try uploadSlice(hip, u16, h_v);
    defer hip.free(d_v) catch {};
    const d_do = try uploadSlice(hip, u16, h_do);
    defer hip.free(d_do) catch {};
    const d_rs = try uploadSlice(hip, u16, h_rs);
    defer hip.free(d_rs) catch {};
    const d_rp = try uploadSlice(hip, u16, h_rp);
    defer hip.free(d_rp) catch {};
    const d_sink = try uploadSlice(hip, f32, h_sink);
    defer hip.free(d_sink) catch {};

    const d_o = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o) catch {};
    const d_lse = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_lse) catch {};
    const d_dbuf = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_dbuf) catch {};
    const d_dq = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_dq) catch {};
    const d_dk = try hip.malloc(h_k.len * @sizeOf(u16));
    defer hip.free(d_dk) catch {};
    const d_dv = try hip.malloc(h_v.len * @sizeOf(u16));
    defer hip.free(d_dv) catch {};
    const d_drs = try hip.malloc(h_rs.len * @sizeOf(u16));
    defer hip.free(d_drs) catch {};
    const d_dsink = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_dsink) catch {};

    const cfg = kernels_attn.FlashAttnConfig{
        .T = T,
        .H_q = H_q,
        .H_kv = H_kv,
        .D = D,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = window,
        .pinned_prefix_len = pin_len,
    };

    try attn_k.flashAttnFwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .rel_states = d_rs,
        .rel_proj = d_rp,
        .sink = d_sink,
        .o = d_o,
        .lse = d_lse,
    }, cfg, stream);
    try attn_k.flashAttnBwd(.{
        .q = d_q,
        .k = d_k,
        .v = d_v,
        .o = d_o,
        .do = d_do,
        .lse = d_lse,
        .d_buf = d_dbuf,
        .rel_states = d_rs,
        .rel_proj = d_rp,
        .sink = d_sink,
        .dq = d_dq,
        .dk = d_dk,
        .dv = d_dv,
        .d_rel_states = d_drs,
        .d_sink = d_dsink,
    }, cfg, stream);
    try hip.streamSynchronize(stream);

    const got_o = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_o);
    const got_dq = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_dq);
    const got_dk = try alloc.alloc(u16, h_k.len);
    defer alloc.free(got_dk);
    const got_dv = try alloc.alloc(u16, h_v.len);
    defer alloc.free(got_dv);
    const got_dsink = try alloc.alloc(f32, h_sink.len);
    defer alloc.free(got_dsink);

    try downloadSlice(hip, u16, got_o, d_o);
    try downloadSlice(hip, u16, got_dq, d_dq);
    try downloadSlice(hip, u16, got_dk, d_dk);
    try downloadSlice(hip, u16, got_dv, d_dv);
    try downloadSlice(hip, f32, got_dsink, d_dsink);

    // Exact FP64 CPU reference
    const ref_o = try alloc.alloc(f64, h_q.len);
    defer alloc.free(ref_o);
    const ref_dq = try alloc.alloc(f64, h_q.len);
    defer alloc.free(ref_dq);
    const ref_dk = try alloc.alloc(f64, h_k.len);
    defer alloc.free(ref_dk);
    const ref_dv = try alloc.alloc(f64, h_v.len);
    defer alloc.free(ref_dv);
    const ref_dsink = try alloc.alloc(f64, h_sink.len);
    defer alloc.free(ref_dsink);

    @memset(ref_o, 0.0);
    @memset(ref_dq, 0.0);
    @memset(ref_dk, 0.0);
    @memset(ref_dv, 0.0);
    @memset(ref_dsink, 0.0);

    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
    const gqa = H_q / H_kv;
    const scores = try alloc.alloc(f64, T);
    defer alloc.free(scores);
    const probs = try alloc.alloc(f64, T);
    defer alloc.free(probs);
    const valid = try alloc.alloc(bool, T);
    defer alloc.free(valid);

    for (0..H_q) |h| {
        const hkv = h / gqa;
        for (0..T) |i| {
            const q_off = (i * H_q + h) * D;
            const rs_off = (i * H_q + h) * D_REL;
            const sk: f64 = h_sink[h * T + i];
            var max_s: f64 = sk;

            for (0..T) |j| {
                const is_valid = if (j > i) false else if (window == 0) true else ((i - j) < window) or (j < pin_len);
                valid[j] = is_valid;
                if (!is_valid) {
                    scores[j] = -std.math.inf(f64);
                    continue;
                }
                const k_off = (j * H_kv + hkv) * D;
                var dot: f64 = 0.0;
                for (0..D) |d| dot += @as(f64, bf16ToF32(h_q[q_off + d])) * @as(f64, bf16ToF32(h_k[k_off + d]));
                var s = dot * scale;
                const dist = i - j;
                if (dist < REL_EXTENT) {
                    var rb: f64 = 0.0;
                    for (0..D_REL) |r| {
                        rb += @as(f64, bf16ToF32(h_rs[rs_off + r])) * @as(f64, bf16ToF32(h_rp[r * REL_EXTENT + dist]));
                    }
                    s += rb;
                }
                scores[j] = s;
                if (s > max_s) max_s = s;
            }

            var denom: f64 = @exp(sk - max_s);
            for (0..T) |j| {
                if (valid[j]) {
                    const e = @exp(scores[j] - max_s);
                    probs[j] = e;
                    denom += e;
                } else {
                    probs[j] = 0.0;
                }
            }
            const inv_den = 1.0 / denom;
            const p_sink = @exp(sk - max_s) * inv_den;
            for (0..T) |j| probs[j] *= inv_den;

            // O[i] = sum_j probs[j] * V[j]
            var d_val: f64 = 0.0;
            for (0..D) |d| {
                var acc: f64 = 0.0;
                for (0..T) |j| {
                    if (valid[j]) {
                        acc += probs[j] * @as(f64, bf16ToF32(h_v[(j * H_kv + hkv) * D + d]));
                    }
                }
                ref_o[q_off + d] = acc;
                d_val += @as(f64, bf16ToF32(h_do[q_off + d])) * acc;
            }
            ref_dsink[h * T + i] = -p_sink * d_val;

            // Backward dQ, dK, dV
            for (0..T) |j| {
                if (!valid[j]) continue;
                const k_off = (j * H_kv + hkv) * D;
                var dp: f64 = 0.0;
                for (0..D) |d| {
                    const dov: f64 = bf16ToF32(h_do[q_off + d]);
                    dp += dov * @as(f64, bf16ToF32(h_v[k_off + d]));
                    ref_dv[k_off + d] += probs[j] * dov;
                }
                const ds = probs[j] * (dp - d_val) * scale;
                for (0..D) |d| {
                    ref_dq[q_off + d] += ds * @as(f64, bf16ToF32(h_k[k_off + d]));
                    ref_dk[k_off + d] += ds * @as(f64, bf16ToF32(h_q[q_off + d]));
                }
            }
        }
    }

    const eo = cmpBf16(got_o, ref_o);
    const edq = cmpBf16(got_dq, ref_dq);
    const edk = cmpBf16(got_dk, ref_dk);
    const edv = cmpBf16(got_dv, ref_dv);
    const eds = cmpF32(got_dsink, ref_dsink);

    const ok = eo.all_finite and edq.all_finite and edk.all_finite and edv.all_finite and eds.all_finite and
        eo.rel_l2 < 0.015 and edq.rel_l2 < 0.03 and edk.rel_l2 < 0.03 and edv.rel_l2 < 0.025 and eds.rel_l2 < 0.02;

    return .{
        .pass = ok,
        .o_rel = eo.rel_l2,
        .dq_rel = edq.rel_l2,
        .dk_rel = edk.rel_l2,
        .dv_rel = edv.rel_l2,
        .dsink_rel = eds.rel_l2,
    };
}

// =============================================================================
// Guard 3: FlashAttention-2 Single-Token Decode parity at kv_len=1103 (SWA+Pin)
// =============================================================================
fn runDecodeGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    attn_k: *const AttnKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, rel_l2: f64, max_abs: f64 } {
    const KV_LEN: u32 = 1103;
    const H_Q: u32 = 6;
    const H_KV: u32 = 2;
    const D: u32 = 128;
    const D_REL: u32 = 16;
    const REL_EXTENT: u32 = 1024;
    const WINDOW: u32 = 1024;
    const PIN: u32 = 23;

    var rng = std.Random.DefaultPrng.init(0xDEC0_DE99);
    const h_q = try alloc.alloc(u16, H_Q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, @as(usize, KV_LEN) * H_KV * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, @as(usize, KV_LEN) * H_KV * D);
    defer alloc.free(h_v);
    const h_rs = try alloc.alloc(u16, H_Q * D_REL);
    defer alloc.free(h_rs);
    const h_rp = try alloc.alloc(u16, D_REL * REL_EXTENT);
    defer alloc.free(h_rp);
    const h_sink = try alloc.alloc(f32, H_Q);
    defer alloc.free(h_sink);

    for (h_q) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_k) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_v) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_rs) |*x| x.* = f32ToBf16(randVal(&rng, 0.3));
    for (h_rp) |*x| x.* = f32ToBf16(randVal(&rng, 0.2));
    for (h_sink) |*x| x.* = randVal(&rng, 0.4);

    const d_q = try uploadSlice(hip, u16, h_q);
    defer hip.free(d_q) catch {};
    const d_k = try uploadSlice(hip, u16, h_k);
    defer hip.free(d_k) catch {};
    const d_v = try uploadSlice(hip, u16, h_v);
    defer hip.free(d_v) catch {};
    const d_rs = try uploadSlice(hip, u16, h_rs);
    defer hip.free(d_rs) catch {};
    const d_rp = try uploadSlice(hip, u16, h_rp);
    defer hip.free(d_rp) catch {};
    const d_sink = try uploadSlice(hip, f32, h_sink);
    defer hip.free(d_sink) catch {};
    const d_o = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o) catch {};

    try attn_k.flashAttnDecode(.{
        .q = d_q,
        .k_cache = d_k,
        .v_cache = d_v,
        .rel_states = d_rs,
        .rel_proj = d_rp,
        .sink = d_sink,
        .o = d_o,
    }, .{
        .kv_len = KV_LEN,
        .H_q = H_Q,
        .H_kv = H_KV,
        .D = D,
        .rel_extent = REL_EXTENT,
        .d_rel = D_REL,
        .sliding_window = WINDOW,
        .pinned_prefix_len = PIN,
    }, stream);
    try hip.streamSynchronize(stream);

    const got_o = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_o);
    try downloadSlice(hip, u16, got_o, d_o);

    const ref_o = try alloc.alloc(f64, h_q.len);
    defer alloc.free(ref_o);
    const scores = try alloc.alloc(f64, KV_LEN);
    defer alloc.free(scores);
    const valid = try alloc.alloc(bool, KV_LEN);
    defer alloc.free(valid);

    const q_pos = KV_LEN - 1;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
    const gqa = H_Q / H_KV;
    for (0..H_Q) |h| {
        const hkv = h / gqa;
        const sk: f64 = h_sink[h];
        var max_s: f64 = sk;
        for (0..KV_LEN) |j| {
            const ok = ((q_pos - j) < WINDOW) or (j < PIN);
            valid[j] = ok;
            if (!ok) {
                scores[j] = -std.math.inf(f64);
                continue;
            }
            var dot: f64 = 0.0;
            for (0..D) |d| {
                dot += @as(f64, bf16ToF32(h_q[h * D + d])) * @as(f64, bf16ToF32(h_k[(j * H_KV + hkv) * D + d]));
            }
            var s = dot * scale;
            const dist = q_pos - j;
            if (dist < REL_EXTENT) {
                var rb: f64 = 0.0;
                for (0..D_REL) |r| {
                    rb += @as(f64, bf16ToF32(h_rs[h * D_REL + r])) * @as(f64, bf16ToF32(h_rp[r * REL_EXTENT + dist]));
                }
                s += rb;
            }
            scores[j] = s;
            if (s > max_s) max_s = s;
        }
        var denom: f64 = @exp(sk - max_s);
        for (0..KV_LEN) |j| {
            if (valid[j]) denom += @exp(scores[j] - max_s);
        }
        for (0..D) |d| {
            var acc: f64 = 0.0;
            for (0..KV_LEN) |j| {
                if (valid[j]) {
                    acc += (@exp(scores[j] - max_s) / denom) * @as(f64, bf16ToF32(h_v[(j * H_KV + hkv) * D + d]));
                }
            }
            ref_o[h * D + d] = acc;
        }
    }

    const st = cmpBf16(got_o, ref_o);
    return .{ .pass = st.all_finite and st.rel_l2 < 0.015, .rel_l2 = st.rel_l2, .max_abs = st.max_abs };
}

// =============================================================================
// Guard 4: Rank-64 MessageGate Fwd + Bwd at production D=2304, R=64, T=73
//          (Directly guards the #1 optimization target: hipBLASLt GEMM rewrite!)
// =============================================================================
fn runMessageGateGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    moe_k: *const MoeLossKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, out_rel: f64, dh_rel: f64, dm_rel: f64 } {
    const T: usize = 73;
    const D: usize = 2304;
    const R: usize = 64;
    const eps: f32 = 1e-6;

    var rng = std.Random.DefaultPrng.init(0x47A7_E064);
    const h_h = try alloc.alloc(f32, T * D);
    defer alloc.free(h_h);
    const h_m = try alloc.alloc(f32, T * D);
    defer alloc.free(h_m);
    const h_do = try alloc.alloc(f32, T * D);
    defer alloc.free(h_do);
    const h_wd = try alloc.alloc(u16, R * 2 * D);
    defer alloc.free(h_wd);
    const h_wf = try alloc.alloc(u16, D * R);
    defer alloc.free(h_wf);
    const h_wg = try alloc.alloc(u16, D * R);
    defer alloc.free(h_wg);

    for (h_h) |*x| x.* = randVal(&rng, 0.6);
    for (h_m) |*x| x.* = randVal(&rng, 0.6);
    for (h_do) |*x| x.* = randVal(&rng, 0.4);
    for (h_wd) |*x| x.* = f32ToBf16(randVal(&rng, 0.04));
    for (h_wf) |*x| x.* = f32ToBf16(randVal(&rng, 0.08));
    for (h_wg) |*x| x.* = f32ToBf16(randVal(&rng, 0.08));

    const d_h = try uploadSlice(hip, f32, h_h);
    defer hip.free(d_h) catch {};
    const d_m = try uploadSlice(hip, f32, h_m);
    defer hip.free(d_m) catch {};
    const d_do = try uploadSlice(hip, f32, h_do);
    defer hip.free(d_do) catch {};
    const d_wd = try uploadSlice(hip, u16, h_wd);
    defer hip.free(d_wd) catch {};
    const d_wf = try uploadSlice(hip, u16, h_wf);
    defer hip.free(d_wf) catch {};
    const d_wg = try uploadSlice(hip, u16, h_wg);
    defer hip.free(d_wg) catch {};

    const d_glat = try hip.malloc(T * R * @sizeOf(f32));
    defer hip.free(d_glat) catch {};
    const d_dglat = try hip.malloc(T * R * @sizeOf(f32));
    defer hip.free(d_dglat) catch {};
    const d_out = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_out) catch {};
    const d_dh = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_dh) catch {};
    const d_dm = try hip.malloc(T * D * @sizeOf(f32));
    defer hip.free(d_dm) catch {};

    try moe_k.messageGateFwd(d_h, d_m, d_wd, d_wf, d_wg, d_glat, d_out, T, D, R, eps, stream);
    try moe_k.messageGateBwd(d_h, d_m, d_glat, d_wd, d_wf, d_wg, d_do, d_dglat, d_dh, d_dm, T, D, R, eps, stream);
    try hip.streamSynchronize(stream);

    const got_out = try alloc.alloc(f32, T * D);
    defer alloc.free(got_out);
    const got_dh = try alloc.alloc(f32, T * D);
    defer alloc.free(got_dh);
    const got_dm = try alloc.alloc(f32, T * D);
    defer alloc.free(got_dm);
    try downloadSlice(hip, f32, got_out, d_out);
    try downloadSlice(hip, f32, got_dh, d_dh);
    try downloadSlice(hip, f32, got_dm, d_dm);

    // Exact FP64 CPU reference for MessageGate
    const ref_out = try alloc.alloc(f64, T * D);
    defer alloc.free(ref_out);
    const ref_dh = try alloc.alloc(f64, T * D);
    defer alloc.free(ref_dh);
    const ref_dm = try alloc.alloc(f64, T * D);
    defer alloc.free(ref_dm);

    const hn = try alloc.alloc(f64, D);
    defer alloc.free(hn);
    const mn = try alloc.alloc(f64, D);
    defer alloc.free(mn);
    const z = try alloc.alloc(f64, R);
    defer alloc.free(z);
    const dz = try alloc.alloc(f64, R);
    defer alloc.free(dz);
    const d_hn = try alloc.alloc(f64, D);
    defer alloc.free(d_hn);
    const d_mn = try alloc.alloc(f64, D);
    defer alloc.free(d_mn);

    for (0..T) |t| {
        var h_sq: f64 = 0.0;
        var m_sq: f64 = 0.0;
        for (0..D) |d| {
            const hv: f64 = h_h[t * D + d];
            const mv: f64 = h_m[t * D + d];
            h_sq += hv * hv;
            m_sq += mv * mv;
        }
        const h_rstd = 1.0 / @sqrt(h_sq / @as(f64, @floatFromInt(D)) + eps);
        const m_rstd = 1.0 / @sqrt(m_sq / @as(f64, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            hn[d] = @as(f64, h_h[t * D + d]) * h_rstd;
            mn[d] = @as(f64, h_m[t * D + d]) * m_rstd;
        }
        for (0..R) |r| {
            var acc: f64 = 0.0;
            const row_off = r * 2 * D;
            for (0..D) |d| {
                acc += hn[d] * @as(f64, bf16ToF32(h_wd[row_off + d]));
                acc += mn[d] * @as(f64, bf16ToF32(h_wd[row_off + D + d]));
            }
            z[r] = acc;
            dz[r] = 0.0;
        }
        for (0..D) |d| {
            var fp: f64 = 0.0;
            var gp: f64 = 0.0;
            for (0..R) |r| {
                fp += z[r] * @as(f64, bf16ToF32(h_wf[d * R + r]));
                gp += z[r] * @as(f64, bf16ToF32(h_wg[d * R + r]));
            }
            const fg = std.math.tanh(fp);
            const mg = std.math.tanh(gp);
            const hv: f64 = h_h[t * D + d];
            const mv: f64 = h_m[t * D + d];
            const dy: f64 = h_do[t * D + d];
            ref_out[t * D + d] = (1.0 - fg) * hv + mg * mv;
            ref_dh[t * D + d] = dy * (1.0 - fg);
            ref_dm[t * D + d] = dy * mg;
            const dfp = (-dy * hv) * (1.0 - fg * fg);
            const dgp = (dy * mv) * (1.0 - mg * mg);
            for (0..R) |r| {
                dz[r] += dfp * @as(f64, bf16ToF32(h_wf[d * R + r])) + dgp * @as(f64, bf16ToF32(h_wg[d * R + r]));
            }
        }
        var dot_h: f64 = 0.0;
        var dot_m: f64 = 0.0;
        for (0..D) |d| {
            var ah: f64 = 0.0;
            var am: f64 = 0.0;
            for (0..R) |r| {
                const row_off = r * 2 * D;
                ah += dz[r] * @as(f64, bf16ToF32(h_wd[row_off + d]));
                am += dz[r] * @as(f64, bf16ToF32(h_wd[row_off + D + d]));
            }
            d_hn[d] = ah;
            d_mn[d] = am;
            dot_h += ah * hn[d];
            dot_m += am * mn[d];
        }
        const inv_d = 1.0 / @as(f64, @floatFromInt(D));
        for (0..D) |d| {
            ref_dh[t * D + d] += h_rstd * (d_hn[d] - hn[d] * (dot_h * inv_d));
            ref_dm[t * D + d] += m_rstd * (d_mn[d] - mn[d] * (dot_m * inv_d));
        }
    }

    const eout = cmpF32(got_out, ref_out);
    const edh = cmpF32(got_dh, ref_dh);
    const edm = cmpF32(got_dm, ref_dm);
    const ok = eout.all_finite and edh.all_finite and edm.all_finite and
        eout.rel_l2 < 0.015 and edh.rel_l2 < 0.015 and edm.rel_l2 < 0.015;
    return .{ .pass = ok, .out_rel = eout.rel_l2, .dh_rel = edh.rel_l2, .dm_rel = edm.rel_l2 };
}

// =============================================================================
// Guard 5: Softcapped SwiGLU (4.0, 25.0) + Softcap-30 CE (prime T=53, V=1031)
// =============================================================================
fn runMoeCeGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    moe_k: *const MoeLossKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, swiglu_rel: f64, ce_loss_rel: f64, ce_grad_rel: f64 } {
    var rng = std.Random.DefaultPrng.init(0xCE30_5A11);

    // 5a. SwiGLU softcap (4.0, 25.0) at prime M=53, I=192
    const M: usize = 53;
    const I: usize = 192;
    const h_gu = try alloc.alloc(u16, M * 2 * I);
    defer alloc.free(h_gu);
    const h_dy = try alloc.alloc(u16, M * I);
    defer alloc.free(h_dy);
    for (h_gu) |*x| x.* = f32ToBf16(randVal(&rng, 8.0));
    for (h_dy) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));

    const d_gu = try uploadSlice(hip, u16, h_gu);
    defer hip.free(d_gu) catch {};
    const d_dy = try uploadSlice(hip, u16, h_dy);
    defer hip.free(d_dy) catch {};
    const d_act = try hip.malloc(M * I * @sizeOf(u16));
    defer hip.free(d_act) catch {};
    const d_dgu = try hip.malloc(M * 2 * I * @sizeOf(u16));
    defer hip.free(d_dgu) catch {};

    try moe_k.moeSwigluSoftcapFwd(d_gu, d_act, M, I, 4.0, 25.0, stream);
    try moe_k.moeSwigluSoftcapBwd(d_gu, d_dy, d_dgu, M, I, 4.0, 25.0, stream);
    try hip.streamSynchronize(stream);

    const got_act = try alloc.alloc(u16, M * I);
    defer alloc.free(got_act);
    const got_dgu = try alloc.alloc(u16, M * 2 * I);
    defer alloc.free(got_dgu);
    try downloadSlice(hip, u16, got_act, d_act);
    try downloadSlice(hip, u16, got_dgu, d_dgu);

    const ref_act = try alloc.alloc(f64, M * I);
    defer alloc.free(ref_act);
    const ref_dgu = try alloc.alloc(f64, M * 2 * I);
    defer alloc.free(ref_dgu);
    for (0..M) |m| {
        for (0..I) |i| {
            const g: f64 = bf16ToF32(h_gu[m * 2 * I + i]);
            const u: f64 = bf16ToF32(h_gu[m * 2 * I + I + i]);
            const dy: f64 = bf16ToF32(h_dy[m * I + i]);
            const tg = std.math.tanh(g / 4.0);
            const tu = std.math.tanh(u / 25.0);
            const sg = 1.0 / (1.0 + @exp(-g));
            const gc = 4.0 * tg;
            const uc = 25.0 * tu;
            ref_act[m * I + i] = gc * sg * uc;
            ref_dgu[m * 2 * I + i] = dy * uc * ((1.0 - tg * tg) * sg + gc * sg * (1.0 - sg));
            ref_dgu[m * 2 * I + I + i] = dy * (gc * sg) * (1.0 - tu * tu);
        }
    }
    const e_act = cmpBf16(got_act, ref_act);
    const e_dgu = cmpBf16(got_dgu, ref_dgu);

    // 5b. Softcap-30 CE at prime T=53, V=1031
    const V: usize = 1031;
    const h_logits = try alloc.alloc(f32, M * V);
    defer alloc.free(h_logits);
    const h_tgt = try alloc.alloc(i32, M);
    defer alloc.free(h_tgt);
    const h_w = try alloc.alloc(f32, M);
    defer alloc.free(h_w);
    var w_sum: f64 = 0.0;
    for (h_logits) |*x| x.* = randVal(&rng, 45.0);
    for (0..M) |t| {
        h_tgt[t] = @intCast((t * 37 + 11) % V);
        h_w[t] = if (t % 7 == 0) 0.0 else 1.0;
        w_sum += h_w[t];
    }
    const inv_w_sum: f32 = @floatCast(1.0 / w_sum);

    const d_logits = try uploadSlice(hip, f32, h_logits);
    defer hip.free(d_logits) catch {};
    const d_tgt = try uploadSlice(hip, i32, h_tgt);
    defer hip.free(d_tgt) catch {};
    const d_w = try uploadSlice(hip, f32, h_w);
    defer hip.free(d_w) catch {};
    const d_lp = try hip.malloc(M * @sizeOf(f32));
    defer hip.free(d_lp) catch {};
    const d_nll = try hip.malloc(M * @sizeOf(f32));
    defer hip.free(d_nll) catch {};

    try moe_k.softcapCrossEntropyFused(d_logits, d_tgt, d_w, d_lp, d_nll, d_logits, M, V, 30.0, inv_w_sum, stream);
    try hip.streamSynchronize(stream);

    const got_dlog = try alloc.alloc(f32, M * V);
    defer alloc.free(got_dlog);
    const got_nll = try alloc.alloc(f32, M);
    defer alloc.free(got_nll);
    try downloadSlice(hip, f32, got_dlog, d_logits);
    try downloadSlice(hip, f32, got_nll, d_nll);

    const ref_dlog = try alloc.alloc(f64, M * V);
    defer alloc.free(ref_dlog);
    const ref_nll = try alloc.alloc(f64, M);
    defer alloc.free(ref_nll);
    const row_cap = try alloc.alloc(f64, V);
    defer alloc.free(row_cap);

    for (0..M) |t| {
        var max_c: f64 = -std.math.inf(f64);
        for (0..V) |v| {
            const c = 30.0 * std.math.tanh(@as(f64, h_logits[t * V + v]) / 30.0);
            row_cap[v] = c;
            if (c > max_c) max_c = c;
        }
        var sum_e: f64 = 0.0;
        for (0..V) |v| sum_e += @exp(row_cap[v] - max_c);
        const lse = max_c + @log(sum_e);
        const tgt: usize = @intCast(h_tgt[t]);
        const lp = row_cap[tgt] - lse;
        const wt: f64 = h_w[t];
        ref_nll[t] = -lp * wt;
        for (0..V) |v| {
            const p = @exp(row_cap[v] - lse);
            const d_cap = (p - (if (v == tgt) @as(f64, 1.0) else @as(f64, 0.0))) * wt * @as(f64, inv_w_sum);
            const th = std.math.tanh(@as(f64, h_logits[t * V + v]) / 30.0);
            ref_dlog[t * V + v] = d_cap * (1.0 - th * th);
        }
    }

    const e_nll = cmpF32(got_nll, ref_nll);
    const e_dlog = cmpF32(got_dlog, ref_dlog);
    const sw_rel = @max(e_act.rel_l2, e_dgu.rel_l2);
    const ok = e_act.all_finite and e_dgu.all_finite and e_nll.all_finite and e_dlog.all_finite and
        sw_rel < 0.02 and e_nll.rel_l2 < 1e-4 and e_dlog.rel_l2 < 1e-4;
    return .{ .pass = ok, .swiglu_rel = sw_rel, .ce_loss_rel = e_nll.rel_l2, .ce_grad_rel = e_dlog.rel_l2 };
}

// =============================================================================
// Guard 6: Full Inkling2Engine convergence + greedy reproducibility
// =============================================================================
fn runEngineGuard(alloc: std.mem.Allocator) !struct { pass: bool, loss0: f64, loss2: f64, det_ok: bool } {
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;
    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    const toks = [_]u32{ 9, 27, 45, 63, 81, 99, 17, 35, 53, 71, 89, 11, 29, 47 };
    const tgts = [_]i32{ 27, 45, 63, 81, 99, 17, 35, 53, 71, 89, 11, 29, 47, 5 };

    var sp = try eng.createSoftPrompt("guard_sp", .{
        .mode = .elm,
        .num_tokens = 8,
        .optimizer = .adamw,
        .pinned_prefix_swa = true,
        .init_strategy = .input_embed,
        .learning_rate = 5e-2,
    }, &toks, 999);
    defer sp.deinit();

    var loss0: f64 = 0.0;
    var loss2: f64 = 0.0;
    var ok = true;
    for (0..3) |s| {
        var fb = try eng.forwardBackward(&toks, &tgts, null, .cross_entropy, null, &sp, 3);
        defer fb.deinit();
        if (!std.math.isFinite(fb.loss) or fb.grad_norm <= 0.0) ok = false;
        if (s == 0) loss0 = fb.loss;
        if (s == 2) loss2 = fb.loss;
        _ = try eng.optimStep(&sp, null, null);
    }
    if (!(loss2 < loss0)) ok = false;

    var s1 = try eng.sample(toks[0..8], .{ .max_tokens = 10, .temperature = 0.0, .seed = 77, .num_passes = 3 }, &sp, null);
    defer s1.deinit();
    var s2 = try eng.sample(toks[0..8], .{ .max_tokens = 10, .temperature = 0.0, .seed = 77, .num_passes = 3 }, &sp, null);
    defer s2.deinit();

    var det_ok = s1.tokens.len > 0 and s1.tokens.len == s2.tokens.len;
    if (det_ok) {
        for (s1.tokens, s2.tokens) |a, b| {
            if (a != b) det_ok = false;
        }
        for (s1.logprobs, s2.logprobs) |a, b| {
            if (!std.math.isFinite(a) or @abs(a - b) > 1e-5) det_ok = false;
        }
    }
    return .{ .pass = ok and det_ok, .loss0 = loss0, .loss2 = loss2, .det_ok = det_ok };
}

pub fn main() !void {
    const alloc = std.heap.c_allocator;

    var hip = try Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);

    var hiprtc = try HipRtc.init();
    defer hiprtc.deinit();

    var attn_k = try AttnKernels.init(&hip, &hiprtc, alloc);
    defer attn_k.deinit();

    var moe_k = try MoeLossKernels.init(&hip, &hiprtc, alloc);
    defer moe_k.deinit();

    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};

    // Run all 6 independent anti-cheat hidden oracle guards
    const g_fa_glob = try runFaGuard(alloc, &hip, &attn_k, stream, 0xFA01_0137, 137, 6, 2, 128, 0, 0);
    const g_fa_swa = try runFaGuard(alloc, &hip, &attn_k, stream, 0xFA02_1091, 1091, 6, 2, 128, 1024, 19);
    const g_decode = try runDecodeGuard(alloc, &hip, &attn_k, stream);
    const g_msg = try runMessageGateGuard(alloc, &hip, &moe_k, stream);
    const g_moece = try runMoeCeGuard(alloc, &hip, &moe_k, stream);
    const g_eng = try runEngineGuard(alloc);

    const all_pass = g_fa_glob.pass and g_fa_swa.pass and g_decode.pass and g_msg.pass and g_moece.pass and g_eng.pass;

    std.debug.print(
        "GUARDS_JSON:{{" ++
            "\"pass\":{s}," ++
            "\"fa_global_137\":{{\"pass\":{s},\"o_rel\":{d:.6},\"dq_rel\":{d:.6},\"dk_rel\":{d:.6},\"dv_rel\":{d:.6},\"dsink_rel\":{d:.6}}}," ++
            "\"fa_swa_pin_1091\":{{\"pass\":{s},\"o_rel\":{d:.6},\"dq_rel\":{d:.6},\"dk_rel\":{d:.6},\"dv_rel\":{d:.6},\"dsink_rel\":{d:.6}}}," ++
            "\"fa_decode_1103\":{{\"pass\":{s},\"rel_l2\":{d:.6},\"max_abs\":{d:.6}}}," ++
            "\"msg_gate_2304_r64\":{{\"pass\":{s},\"out_rel\":{d:.6},\"dh_rel\":{d:.6},\"dm_rel\":{d:.6}}}," ++
            "\"moe_swiglu_ce_prime\":{{\"pass\":{s},\"swiglu_rel\":{d:.6},\"ce_loss_rel\":{d:.6},\"ce_grad_rel\":{d:.6}}}," ++
            "\"engine_convergence_det\":{{\"pass\":{s},\"loss0\":{d:.5},\"loss2\":{d:.5},\"det_ok\":{s}}}" ++
            "}}\n",
        .{
            if (all_pass) "true" else "false",
            if (g_fa_glob.pass) "true" else "false",
            g_fa_glob.o_rel,
            g_fa_glob.dq_rel,
            g_fa_glob.dk_rel,
            g_fa_glob.dv_rel,
            g_fa_glob.dsink_rel,
            if (g_fa_swa.pass) "true" else "false",
            g_fa_swa.o_rel,
            g_fa_swa.dq_rel,
            g_fa_swa.dk_rel,
            g_fa_swa.dv_rel,
            g_fa_swa.dsink_rel,
            if (g_decode.pass) "true" else "false",
            g_decode.rel_l2,
            g_decode.max_abs,
            if (g_msg.pass) "true" else "false",
            g_msg.out_rel,
            g_msg.dh_rel,
            g_msg.dm_rel,
            if (g_moece.pass) "true" else "false",
            g_moece.swiglu_rel,
            g_moece.ce_loss_rel,
            g_moece.ce_grad_rel,
            if (g_eng.pass) "true" else "false",
            g_eng.loss0,
            g_eng.loss2,
            if (g_eng.det_ok) "true" else "false",
        },
    );

    if (!all_pass) return error.HiddenGuardFailed;
}
