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
    drs_rel: f64,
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
    const got_drs = try alloc.alloc(u16, h_rs.len);
    defer alloc.free(got_drs);
    const got_dsink = try alloc.alloc(f32, h_sink.len);
    defer alloc.free(got_dsink);

    try downloadSlice(hip, u16, got_o, d_o);
    try downloadSlice(hip, u16, got_dq, d_dq);
    try downloadSlice(hip, u16, got_dk, d_dk);
    try downloadSlice(hip, u16, got_dv, d_dv);
    try downloadSlice(hip, u16, got_drs, d_drs);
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
    const ref_drs = try alloc.alloc(f64, h_rs.len);
    defer alloc.free(ref_drs);
    const ref_dsink = try alloc.alloc(f64, h_sink.len);
    defer alloc.free(ref_dsink);

    @memset(ref_o, 0.0);
    @memset(ref_dq, 0.0);
    @memset(ref_dk, 0.0);
    @memset(ref_dv, 0.0);
    @memset(ref_drs, 0.0);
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
                const ds_raw = probs[j] * (dp - d_val);
                const dist = i - j;
                if (dist < REL_EXTENT) {
                    for (0..D_REL) |r| {
                        ref_drs[rs_off + r] += ds_raw * @as(f64, bf16ToF32(h_rp[r * REL_EXTENT + dist]));
                    }
                }
                const ds = ds_raw * scale;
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
    const edrs = cmpBf16(got_drs, ref_drs);
    const eds = cmpF32(got_dsink, ref_dsink);

    const ok = eo.all_finite and edq.all_finite and edk.all_finite and edv.all_finite and edrs.all_finite and eds.all_finite and
        eo.rel_l2 < 0.015 and edq.rel_l2 < 0.03 and edk.rel_l2 < 0.03 and edv.rel_l2 < 0.025 and edrs.rel_l2 < 0.03 and eds.rel_l2 < 0.02;

    return .{
        .pass = ok,
        .o_rel = eo.rel_l2,
        .dq_rel = edq.rel_l2,
        .dk_rel = edk.rel_l2,
        .dv_rel = edv.rel_l2,
        .drs_rel = edrs.rel_l2,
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

    // 5b. Softcap-30 CE at prime T=53, V=1031 with positive, zero, AND negative (DPO/RL) weights!
    const V: usize = 1031;
    const h_logits = try alloc.alloc(f32, M * V);
    defer alloc.free(h_logits);
    const h_tgt = try alloc.alloc(i32, M);
    defer alloc.free(h_tgt);
    const h_w = try alloc.alloc(f32, M);
    defer alloc.free(h_w);
    var w_abs_sum: f64 = 0.0;
    for (h_logits) |*x| x.* = randVal(&rng, 45.0);
    for (0..M) |t| {
        h_tgt[t] = @intCast((t * 37 + 11) % V);
        h_w[t] = if (t % 7 == 0) 0.0 else if (t % 5 == 0) -0.75 else 1.0;
        w_abs_sum += @abs(@as(f64, h_w[t]));
    }
    const inv_w_sum: f32 = @floatCast(1.0 / w_abs_sum);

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

// =============================================================================
// Guard 7: Selective Fused T=1 Decode MoE (BF16, NVFP4, MXFP8 [1,32]) vs FP64
//          Directly verifies moe_decode_router_topk_t1 / w13_swiglu_t1 / w2_reduce_t1
// =============================================================================
fn cpuE2m1ToF64(nibble: u8) f64 {
    const mag = nibble & 7;
    const v: f64 = switch (mag) {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        else => 6.0,
    };
    return if ((nibble & 8) != 0) -v else v;
}

fn cpuF8E4m3fnToF64(b: u8) f64 {
    const sign: u32 = (@as(u32, b) >> 7) & 1;
    const exp: u32 = (@as(u32, b) >> 3) & 0xF;
    const man: u32 = @as(u32, b) & 7;
    if (exp == 0) {
        if (man == 0) return if (sign != 0) -0.0 else 0.0;
        const v: f64 = @as(f64, @floatFromInt(man)) / 512.0;
        return if (sign != 0) -v else v;
    }
    if (exp == 15 and man == 7) return std.math.nan(f64);
    const bits: u32 = (sign << 31) | ((exp + 120) << 23) | (man << 20);
    return @as(f64, @as(f32, @bitCast(bits)));
}

fn cpuUe8m0ToF64(u: u8) f64 {
    if (u == 255) return std.math.nan(f64);
    if (u == 0) return @as(f64, @as(f32, @bitCast(@as(u32, 0x00400000))));
    return @as(f64, @as(f32, @bitCast(@as(u32, u) << 23)));
}

fn runMoeDecodeT1Guard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    moe_k: *const MoeLossKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, bf16_rel: f64, nvfp4_rel: f64, mxfp8_rel: f64 } {
    const fn_router = try hip.moduleGetFunction(moe_k.mod_moe_quant, "moe_decode_router_topk_t1");
    const fn_w13 = try hip.moduleGetFunction(moe_k.mod_moe_quant, "moe_decode_w13_swiglu_t1");
    const fn_w2 = try hip.moduleGetFunction(moe_k.mod_moe_quant, "moe_decode_w2_reduce_t1");

    const D: usize = 256;
    const I: usize = 128;
    const E: usize = 16;
    const K_TOP: usize = 4;
    const ROUTE_SCALE: f32 = 2.5;
    const GATE_CAP: f32 = 4.0;
    const UP_CAP: f32 = 25.0;
    const OUTER_DENOM: f32 = 2688.0;

    var rng = std.Random.DefaultPrng.init(0xD3C0_DE55);
    const h_x = try alloc.alloc(u16, D);
    defer alloc.free(h_x);
    const h_rw = try alloc.alloc(u16, E * D);
    defer alloc.free(h_rw);
    const h_rb = try alloc.alloc(f32, E);
    defer alloc.free(h_rb);
    for (h_x) |*v| v.* = f32ToBf16(randVal(&rng, 0.8));
    for (h_rw) |*v| v.* = f32ToBf16(randVal(&rng, 0.2));
    for (h_rb, 0..) |*v, ei| v.* = randVal(&rng, 0.3) + @as(f32, @floatFromInt(ei)) * 0.01;

    const d_x = try uploadSlice(hip, u16, h_x);
    defer hip.free(d_x) catch {};
    const d_rw = try uploadSlice(hip, u16, h_rw);
    defer hip.free(d_rw) catch {};
    const d_rb = try uploadSlice(hip, f32, h_rb);
    defer hip.free(d_rb) catch {};
    const d_idx = try hip.malloc(K_TOP * @sizeOf(i32));
    defer hip.free(d_idx) catch {};
    const d_w = try hip.malloc(K_TOP * @sizeOf(f32));
    defer hip.free(d_w) catch {};
    const d_act = try hip.malloc(K_TOP * I * @sizeOf(u16));
    defer hip.free(d_act) catch {};
    const d_out = try hip.malloc(D * @sizeOf(u16));
    defer hip.free(d_out) catch {};

    // 1. Run fused router on GPU
    {
        var p_x: ?*const anyopaque = d_x;
        var p_rw: ?*const anyopaque = d_rw;
        var p_rb: ?*const anyopaque = d_rb;
        var p_idx: ?*anyopaque = d_idx;
        var p_w: ?*anyopaque = d_w;
        var a_d: i32 = @intCast(D);
        var a_e: i32 = @intCast(E);
        var a_k: i32 = @intCast(K_TOP);
        var a_rs: f32 = ROUTE_SCALE;
        var params = [_]?*anyopaque{
            @ptrCast(&p_x), @ptrCast(&p_rw), @ptrCast(&p_rb), @ptrCast(&p_idx), @ptrCast(&p_w),
            @ptrCast(&a_d), @ptrCast(&a_e),  @ptrCast(&a_k),  @ptrCast(&a_rs),
        };
        try hip.launchKernel(fn_router, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
    }

    // CPU FP64 Router Oracle
    var sig: [E]f64 = undefined;
    var sel: [E]f64 = undefined;
    for (0..E) |e| {
        var dot: f64 = 0.0;
        for (0..D) |d| dot += @as(f64, bf16ToF32(h_x[d])) * @as(f64, bf16ToF32(h_rw[e * D + d]));
        sig[e] = 1.0 / (1.0 + @exp(-dot));
        sel[e] = sig[e] + @as(f64, h_rb[e]);
    }
    var ref_idx: [K_TOP]usize = undefined;
    var ref_sig: [K_TOP]f64 = undefined;
    var sum_sig: f64 = 0.0;
    for (0..K_TOP) |k| {
        var best_v: f64 = -1e300;
        var best_e: usize = 0;
        for (0..E) |e| {
            if (sel[e] > best_v) {
                best_v = sel[e];
                best_e = e;
            }
        }
        ref_idx[k] = best_e;
        ref_sig[k] = sig[best_e];
        sum_sig += sig[best_e];
        sel[best_e] = -1e300;
    }
    var ref_w: [K_TOP]f64 = undefined;
    for (0..K_TOP) |k| ref_w[k] = (ref_sig[k] / (sum_sig + 1e-20)) * @as(f64, ROUTE_SCALE);

    const got_out = try alloc.alloc(u16, D);
    defer alloc.free(got_out);
    const ref_out = try alloc.alloc(f64, D);
    defer alloc.free(ref_out);
    const ref_act = try alloc.alloc(f64, K_TOP * I);
    defer alloc.free(ref_act);

    // Helper to launch w13 + w2
    const launchExperts = struct {
        fn call(
            hip_p: *const Hip,
            f13: rocm.hip.hipFunction_t,
            f2: rocm.hip.hipFunction_t,
            dx: *const anyopaque,
            dw13: *const anyopaque,
            ds13: ?*const anyopaque,
            da13: ?*const anyopaque,
            dw2: *const anyopaque,
            ds2: ?*const anyopaque,
            da2: ?*const anyopaque,
            didx: *const anyopaque,
            dw: *const anyopaque,
            dact: *anyopaque,
            dout: *anyopaque,
            fmt: i32,
            st: rocm.hip.hipStream_t,
        ) !void {
            var px: ?*const anyopaque = dx;
            var p13: ?*const anyopaque = dw13;
            var ps13 = ds13;
            var pa13 = da13;
            var pidx: ?*const anyopaque = didx;
            var pact: ?*anyopaque = dact;
            var ad: i32 = @intCast(D);
            var ai: i32 = @intCast(I);
            var ak: i32 = @intCast(K_TOP);
            var afmt: i32 = fmt;
            var aden: f32 = OUTER_DENOM;
            var agc: f32 = GATE_CAP;
            var auc: f32 = UP_CAP;
            var p_w13 = [_]?*anyopaque{
                @ptrCast(&px),   @ptrCast(&p13),  @ptrCast(&ps13), @ptrCast(&pa13), @ptrCast(&pidx),
                @ptrCast(&pact), @ptrCast(&ad),   @ptrCast(&ai),   @ptrCast(&ak),   @ptrCast(&afmt),
                @ptrCast(&aden), @ptrCast(&agc),  @ptrCast(&auc),
            };
            try hip_p.launchKernel(f13, .{ @intCast((I + 7) / 8), @intCast(K_TOP), 1 }, .{ 256, 1, 1 }, 0, st, &p_w13);

            var pact_c: ?*const anyopaque = dact;
            var p2: ?*const anyopaque = dw2;
            var ps2 = ds2;
            var pa2 = da2;
            var pw: ?*const anyopaque = dw;
            var pout: ?*anyopaque = dout;
            var p_w2 = [_]?*anyopaque{
                @ptrCast(&pact_c), @ptrCast(&p2),   @ptrCast(&ps2), @ptrCast(&pa2), @ptrCast(&pidx),
                @ptrCast(&pw),     @ptrCast(&pout), @ptrCast(&ad),  @ptrCast(&ai),  @ptrCast(&ak),
                @ptrCast(&afmt),   @ptrCast(&aden),
            };
            try hip_p.launchKernel(f2, .{ @intCast((D + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, st, &p_w2);
        }
    }.call;

    // --- Format 0: BF16 ---
    var bf16_st: ErrStats = undefined;
    {
        const w13 = try alloc.alloc(u16, E * 2 * I * D);
        defer alloc.free(w13);
        const w2 = try alloc.alloc(u16, E * D * I);
        defer alloc.free(w2);
        for (w13) |*v| v.* = f32ToBf16(randVal(&rng, 0.25));
        for (w2) |*v| v.* = f32ToBf16(randVal(&rng, 0.25));
        const dw13 = try uploadSlice(hip, u16, w13);
        defer hip.free(dw13) catch {};
        const dw2 = try uploadSlice(hip, u16, w2);
        defer hip.free(dw2) catch {};

        try launchExperts(hip, fn_w13, fn_w2, d_x, dw13, null, null, dw2, null, null, d_idx, d_w, d_act, d_out, 0, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..K_TOP) |k| {
            const e = ref_idx[k];
            for (0..I) |i| {
                var g: f64 = 0.0;
                var u: f64 = 0.0;
                const gr = (e * 2 * I + i) * D;
                const ur = (e * 2 * I + I + i) * D;
                for (0..D) |d| {
                    const xv: f64 = bf16ToF32(h_x[d]);
                    g += xv * @as(f64, bf16ToF32(w13[gr + d]));
                    u += xv * @as(f64, bf16ToF32(w13[ur + d]));
                }
                const g_sc = @as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP));
                const u_sc = @as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP));
                ref_act[k * I + i] = g_sc * (1.0 / (1.0 + @exp(-g))) * u_sc;
            }
            for (0..D) |d| {
                var acc: f64 = 0.0;
                const row = (e * D + d) * I;
                for (0..I) |i| acc += ref_act[k * I + i] * @as(f64, bf16ToF32(w2[row + i]));
                ref_out[d] += ref_w[k] * acc;
            }
        }
        bf16_st = cmpBf16(got_out, ref_out);
    }

    // --- Format 1: NVFP4 ---
    var nvfp4_st: ErrStats = undefined;
    {
        const w13_p = try alloc.alloc(u8, E * 2 * I * (D / 2));
        defer alloc.free(w13_p);
        const w13_s = try alloc.alloc(u8, E * 2 * I * (D / 16));
        defer alloc.free(w13_s);
        const w13_a = try alloc.alloc(f32, E);
        defer alloc.free(w13_a);
        const w2_p = try alloc.alloc(u8, E * D * (I / 2));
        defer alloc.free(w2_p);
        const w2_s = try alloc.alloc(u8, E * D * (I / 16));
        defer alloc.free(w2_s);
        const w2_a = try alloc.alloc(f32, E);
        defer alloc.free(w2_a);

        for (w13_p) |*b| b.* = @truncate(rng.random().int(u32));
        for (w2_p) |*b| b.* = @truncate(rng.random().int(u32));
        for (w13_s) |*b| {
            var v: u8 = @truncate(rng.random().int(u32) & 0x3F);
            if ((v & 0x7F) == 0x7F) v = 0x38;
            b.* = v;
        }
        for (w2_s) |*b| {
            var v: u8 = @truncate(rng.random().int(u32) & 0x3F);
            if ((v & 0x7F) == 0x7F) v = 0x38;
            b.* = v;
        }
        for (w13_a, 0..) |*a, e| a.* = 150.0 + @as(f32, @floatFromInt(e)) * 11.0;
        for (w2_a, 0..) |*a, e| a.* = 120.0 + @as(f32, @floatFromInt(e)) * 9.0;

        const dw13 = try uploadSlice(hip, u8, w13_p);
        defer hip.free(dw13) catch {};
        const ds13 = try uploadSlice(hip, u8, w13_s);
        defer hip.free(ds13) catch {};
        const da13 = try uploadSlice(hip, f32, w13_a);
        defer hip.free(da13) catch {};
        const dw2 = try uploadSlice(hip, u8, w2_p);
        defer hip.free(dw2) catch {};
        const ds2 = try uploadSlice(hip, u8, w2_s);
        defer hip.free(ds2) catch {};
        const da2 = try uploadSlice(hip, f32, w2_a);
        defer hip.free(da2) catch {};

        try launchExperts(hip, fn_w13, fn_w2, d_x, dw13, ds13, da13, dw2, ds2, da2, d_idx, d_w, d_act, d_out, 1, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..K_TOP) |k| {
            const e = ref_idx[k];
            const os13 = @as(f64, w13_a[e]) / @as(f64, OUTER_DENOM);
            const os2 = @as(f64, w2_a[e]) / @as(f64, OUTER_DENOM);
            for (0..I) |i| {
                var g: f64 = 0.0;
                var u: f64 = 0.0;
                const gr = e * 2 * I + i;
                const ur = gr + I;
                for (0..D) |d| {
                    const xv: f64 = bf16ToF32(h_x[d]);
                    const bg = w13_p[gr * (D / 2) + (d / 2)];
                    const ng: u8 = if ((d & 1) == 0) (bg & 0xF) else (bg >> 4);
                    const sg = cpuF8E4m3fnToF64(w13_s[gr * (D / 16) + (d / 16)]) * os13;
                    g += xv * cpuE2m1ToF64(ng) * sg;

                    const bu = w13_p[ur * (D / 2) + (d / 2)];
                    const nu: u8 = if ((d & 1) == 0) (bu & 0xF) else (bu >> 4);
                    const su = cpuF8E4m3fnToF64(w13_s[ur * (D / 16) + (d / 16)]) * os13;
                    u += xv * cpuE2m1ToF64(nu) * su;
                }
                const g_sc = @as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP));
                const u_sc = @as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP));
                ref_act[k * I + i] = g_sc * (1.0 / (1.0 + @exp(-g))) * u_sc;
            }
            for (0..D) |d| {
                var acc: f64 = 0.0;
                const row = e * D + d;
                for (0..I) |i| {
                    const b2 = w2_p[row * (I / 2) + (i / 2)];
                    const n2: u8 = if ((i & 1) == 0) (b2 & 0xF) else (b2 >> 4);
                    const s2 = cpuF8E4m3fnToF64(w2_s[row * (I / 16) + (i / 16)]) * os2;
                    acc += ref_act[k * I + i] * cpuE2m1ToF64(n2) * s2;
                }
                ref_out[d] += ref_w[k] * acc;
            }
        }
        nvfp4_st = cmpBf16(got_out, ref_out);
    }

    // --- Format 2: MXFP8 OCP [1, 32] ---
    var mxfp8_st: ErrStats = undefined;
    {
        const sc_d = (D + 31) / 32;
        const sc_i = (I + 31) / 32;
        const w13_f8 = try alloc.alloc(u8, E * 2 * I * D);
        defer alloc.free(w13_f8);
        const w13_sc = try alloc.alloc(u8, E * 2 * I * sc_d);
        defer alloc.free(w13_sc);
        const w2_f8 = try alloc.alloc(u8, E * D * I);
        defer alloc.free(w2_f8);
        const w2_sc = try alloc.alloc(u8, E * D * sc_i);
        defer alloc.free(w2_sc);

        for (w13_f8) |*b| {
            var v: u8 = @truncate(rng.random().int(u32));
            if ((v & 0x7F) == 0x7F) v &= 0xFE;
            b.* = v;
        }
        for (w2_f8) |*b| {
            var v: u8 = @truncate(rng.random().int(u32));
            if ((v & 0x7F) == 0x7F) v &= 0xFE;
            b.* = v;
        }
        // Distinct per-row UE8M0 scales to specifically catch any [32,32] vs [1,32] row-indexing bug!
        for (w13_sc, 0..) |*b, idx| b.* = @intCast(120 + (idx % 7));
        for (w2_sc, 0..) |*b, idx| b.* = @intCast(120 + (idx % 7));

        const dw13 = try uploadSlice(hip, u8, w13_f8);
        defer hip.free(dw13) catch {};
        const ds13 = try uploadSlice(hip, u8, w13_sc);
        defer hip.free(ds13) catch {};
        const dw2 = try uploadSlice(hip, u8, w2_f8);
        defer hip.free(dw2) catch {};
        const ds2 = try uploadSlice(hip, u8, w2_sc);
        defer hip.free(ds2) catch {};

        try launchExperts(hip, fn_w13, fn_w2, d_x, dw13, ds13, null, dw2, ds2, null, d_idx, d_w, d_act, d_out, 2, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..K_TOP) |k| {
            const e = ref_idx[k];
            for (0..I) |i| {
                var g: f64 = 0.0;
                var u: f64 = 0.0;
                const gr = e * 2 * I + i;
                const ur = gr + I;
                for (0..D) |d| {
                    const xv: f64 = bf16ToF32(h_x[d]);
                    g += xv * cpuF8E4m3fnToF64(w13_f8[gr * D + d]) * cpuUe8m0ToF64(w13_sc[gr * sc_d + (d / 32)]);
                    u += xv * cpuF8E4m3fnToF64(w13_f8[ur * D + d]) * cpuUe8m0ToF64(w13_sc[ur * sc_d + (d / 32)]);
                }
                const g_sc = @as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP));
                const u_sc = @as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP));
                ref_act[k * I + i] = g_sc * (1.0 / (1.0 + @exp(-g))) * u_sc;
            }
            for (0..D) |d| {
                var acc: f64 = 0.0;
                const row = e * D + d;
                for (0..I) |i| {
                    acc += ref_act[k * I + i] * cpuF8E4m3fnToF64(w2_f8[row * I + i]) * cpuUe8m0ToF64(w2_sc[row * sc_i + (i / 32)]);
                }
                ref_out[d] += ref_w[k] * acc;
            }
        }
        mxfp8_st = cmpBf16(got_out, ref_out);
    }

    const ok = bf16_st.all_finite and bf16_st.rel_l2 < 0.015 and
        nvfp4_st.all_finite and nvfp4_st.rel_l2 < 0.015 and
        mxfp8_st.all_finite and mxfp8_st.rel_l2 < 0.015;
    return .{
        .pass = ok,
        .bf16_rel = bf16_st.rel_l2,
        .nvfp4_rel = nvfp4_st.rel_l2,
        .mxfp8_rel = mxfp8_st.rel_l2,
    };
}

// =============================================================================
// Guard 8: Wrapped SWA Ring-Buffer Decode (`q_pos >= kv_len`) on BOTH
//          `flashAttnDecode` AND `flash_attn_decode_graph_t1` (pin=0 & pin=19)
// =============================================================================
fn runWrappedSwaDecodeGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    attn_k: *const AttnKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, dec_rel: f64, graph_rel: f64 } {
    const fn_graph_t1 = try hip.moduleGetFunction(attn_k.ops_mod, "flash_attn_decode_graph_t1");

    const KV_CAP: u32 = 1024;
    const Q_POS: u32 = 2507; // Wraps ring buffer >2x!
    const H_Q: u32 = 6;
    const H_KV: u32 = 2;
    const D: u32 = 128;
    const D_REL: u32 = 16;
    const REL_EXTENT: u32 = 1024;
    const WINDOW: u32 = 1024;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    var rng = std.Random.DefaultPrng.init(0x5A0A_2507);
    const h_q = try alloc.alloc(u16, H_Q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, @as(usize, KV_CAP) * H_KV * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, @as(usize, KV_CAP) * H_KV * D);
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
    for (h_rp) |*x| x.* = f32ToBf16(randVal(&rng, 0.25));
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
    const d_o_dec = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o_dec) catch {};
    const d_o_g = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o_g) catch {};
    const h_pos = [_]u32{Q_POS};
    const d_pos = try uploadSlice(hip, u32, &h_pos);
    defer hip.free(d_pos) catch {};

    const got_dec = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_dec);
    const got_g = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_g);
    const ref_o = try alloc.alloc(f64, h_q.len);
    defer alloc.free(ref_o);
    const scores = try alloc.alloc(f64, KV_CAP);
    defer alloc.free(scores);
    const valid = try alloc.alloc(bool, KV_CAP);
    defer alloc.free(valid);

    var worst_dec: f64 = 0.0;
    var worst_g: f64 = 0.0;
    var ok = true;

    for ([_]u32{ 0, 19 }) |pin_len| {
        try attn_k.flashAttnDecode(.{
            .q = d_q,
            .k_cache = d_k,
            .v_cache = d_v,
            .rel_states = d_rs,
            .rel_proj = d_rp,
            .sink = d_sink,
            .o = d_o_dec,
        }, .{
            .kv_len = KV_CAP,
            .q_pos = Q_POS,
            .H_q = H_Q,
            .H_kv = H_KV,
            .D = D,
            .rel_extent = REL_EXTENT,
            .d_rel = D_REL,
            .sliding_window = WINDOW,
            .pinned_prefix_len = pin_len,
        }, stream);

        {
            var pq: ?*const anyopaque = d_q;
            var pk: ?*const anyopaque = d_k;
            var pv: ?*const anyopaque = d_v;
            var prs: ?*const anyopaque = d_rs;
            var prp: ?*const anyopaque = d_rp;
            var psk: ?*const anyopaque = d_sink;
            var po: ?*anyopaque = d_o_g;
            var ppos: ?*const anyopaque = d_pos;
            var cap = KV_CAP;
            var hq = H_Q;
            var hkv = H_KV;
            var dd = D;
            var re = REL_EXTENT;
            var dr = D_REL;
            var sw = WINDOW;
            var pl = pin_len;
            var sc = scale;
            var params = [_]?*anyopaque{
                @ptrCast(&pq),  @ptrCast(&pk),  @ptrCast(&pv),  @ptrCast(&prs), @ptrCast(&prp),
                @ptrCast(&psk), @ptrCast(&po),  @ptrCast(&ppos), @ptrCast(&cap), @ptrCast(&hq),
                @ptrCast(&hkv), @ptrCast(&dd),  @ptrCast(&re),  @ptrCast(&dr),  @ptrCast(&sw),
                @ptrCast(&pl),  @ptrCast(&sc),
            };
            try hip.launchKernel(fn_graph_t1, .{ H_Q, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &params);
        }
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_dec, d_o_dec);
        try downloadSlice(hip, u16, got_g, d_o_g);

        // Exact FP64 CPU reference for wrapped SWA ring buffer:
        //   physical slot j in [0..pin_len) -> logical pos j
        //   physical slot j in [pin_len..KV_CAP) -> latest logical pos in ring matching (pos - pin) % ring_cap == (j - pin)
        const ring_cap = KV_CAP - pin_len;
        const win_start = Q_POS - (WINDOW - 1);
        const ring_oldest = if (Q_POS + 1 > ring_cap) Q_POS + 1 - ring_cap else pin_len;
        const win_lo = @max(pin_len, @max(win_start, ring_oldest));
        const gqa = H_Q / H_KV;
        for (0..H_Q) |h| {
            const hkv = h / gqa;
            var max_s: f64 = h_sink[h];
            @memset(valid, false);
            for (0..KV_CAP) |j_u| {
                const j: u32 = @intCast(j_u);
                var logical_pos: u32 = 0;
                if (j < pin_len) {
                    logical_pos = j;
                    valid[j_u] = true;
                } else {
                    const q_ring = (Q_POS - pin_len) % ring_cap;
                    const slot_ring = j - pin_len;
                    const age = if (slot_ring <= q_ring) (q_ring - slot_ring) else (q_ring + ring_cap - slot_ring);
                    logical_pos = Q_POS - age;
                    if (logical_pos >= win_lo and logical_pos <= Q_POS) {
                        valid[j_u] = true;
                    }
                }
                if (!valid[j_u]) continue;
                var dot: f64 = 0.0;
                for (0..D) |d| {
                    dot += @as(f64, bf16ToF32(h_q[h * D + d])) * @as(f64, bf16ToF32(h_k[(j_u * H_KV + hkv) * D + d]));
                }
                var s = dot * @as(f64, scale);
                const dist = Q_POS - logical_pos;
                if (dist < REL_EXTENT) {
                    var rb: f64 = 0.0;
                    for (0..D_REL) |r| {
                        rb += @as(f64, bf16ToF32(h_rs[h * D_REL + r])) * @as(f64, bf16ToF32(h_rp[r * REL_EXTENT + dist]));
                    }
                    s += rb;
                }
                scores[j_u] = s;
                if (s > max_s) max_s = s;
            }
            var denom: f64 = @exp(@as(f64, h_sink[h]) - max_s);
            for (0..KV_CAP) |j_u| {
                if (valid[j_u]) denom += @exp(scores[j_u] - max_s);
            }
            for (0..D) |d| {
                var acc: f64 = 0.0;
                for (0..KV_CAP) |j_u| {
                    if (valid[j_u]) {
                        acc += (@exp(scores[j_u] - max_s) / denom) * @as(f64, bf16ToF32(h_v[(j_u * H_KV + hkv) * D + d]));
                    }
                }
                ref_o[h * D + d] = acc;
            }
        }
        const e_dec = cmpBf16(got_dec, ref_o);
        const e_g = cmpBf16(got_g, ref_o);
        worst_dec = @max(worst_dec, e_dec.rel_l2);
        worst_g = @max(worst_g, e_g.rel_l2);
        if (!e_dec.all_finite or !e_g.all_finite or e_dec.rel_l2 >= 0.015 or e_g.rel_l2 >= 0.015) {
            ok = false;
        }
    }
    return .{ .pass = ok, .dec_rel = worst_dec, .graph_rel = worst_g };
}

// =============================================================================
// Guard 9: Chunked 128K FA2 Fwd+Bwd Parity (Global & SWA, T=512, chunk=256)
//          + 5-Repeat Full T=512 Bwd LDS-Race Determinism Check
// =============================================================================
fn runChunkedFaRaceGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    attn_k: *const AttnKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, max_chunk_rel: f64, race_ok: bool } {
    const T: u32 = 512;
    const CHUNK: u32 = 256;
    const H_Q: u32 = 6;
    const H_KV: u32 = 2;
    const D: u32 = 128;
    const D_REL: u32 = 16;
    const REL_EXTENT: u32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    var rng = std.Random.DefaultPrng.init(0xC40C_0512);
    const h_q = try alloc.alloc(u16, @as(usize, T) * H_Q * D);
    defer alloc.free(h_q);
    const h_k = try alloc.alloc(u16, @as(usize, T) * H_KV * D);
    defer alloc.free(h_k);
    const h_v = try alloc.alloc(u16, @as(usize, T) * H_KV * D);
    defer alloc.free(h_v);
    const h_do = try alloc.alloc(u16, @as(usize, T) * H_Q * D);
    defer alloc.free(h_do);
    const h_rs = try alloc.alloc(u16, @as(usize, T) * H_Q * D_REL);
    defer alloc.free(h_rs);
    const h_rp = try alloc.alloc(u16, @as(usize, D_REL) * REL_EXTENT);
    defer alloc.free(h_rp);
    const h_sink = try alloc.alloc(f32, @as(usize, H_Q) * T);
    defer alloc.free(h_sink);

    for (h_q) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_k) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_v) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
    for (h_do) |*x| x.* = f32ToBf16(randVal(&rng, 0.4));
    for (h_rs) |*x| x.* = f32ToBf16(randVal(&rng, 0.3));
    for (h_rp) |*x| x.* = f32ToBf16(randVal(&rng, 0.25));
    for (h_sink) |*x| x.* = randVal(&rng, 0.4);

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

    const d_o_full = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o_full) catch {};
    const d_lse_full = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_lse_full) catch {};
    const d_dbuf = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_dbuf) catch {};
    const d_dq_full = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_dq_full) catch {};
    const d_dk_full = try hip.malloc(h_k.len * @sizeOf(u16));
    defer hip.free(d_dk_full) catch {};
    const d_dv_full = try hip.malloc(h_v.len * @sizeOf(u16));
    defer hip.free(d_dv_full) catch {};
    const d_drs_full = try hip.malloc(h_rs.len * @sizeOf(u16));
    defer hip.free(d_drs_full) catch {};
    const d_dsink = try hip.malloc(h_sink.len * @sizeOf(f32));
    defer hip.free(d_dsink) catch {};

    const d_o_chk = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_o_chk) catch {};
    const d_lse_chk = try hip.malloc(@as(usize, H_Q) * CHUNK * @sizeOf(f32));
    defer hip.free(d_lse_chk) catch {};
    const d_dbuf_chk = try hip.malloc(@as(usize, H_Q) * CHUNK * @sizeOf(f32));
    defer hip.free(d_dbuf_chk) catch {};
    const d_dq_chk = try hip.malloc(h_q.len * @sizeOf(u16));
    defer hip.free(d_dq_chk) catch {};
    const d_drs_chk = try hip.malloc(h_rs.len * @sizeOf(u16));
    defer hip.free(d_drs_chk) catch {};
    const d_dk_chk = try hip.malloc(h_k.len * @sizeOf(f32));
    defer hip.free(d_dk_chk) catch {};
    const d_dv_chk = try hip.malloc(h_v.len * @sizeOf(f32));
    defer hip.free(d_dv_chk) catch {};
    const d_sink_chk = try hip.malloc(@as(usize, H_Q) * CHUNK * @sizeOf(f32));
    defer hip.free(d_sink_chk) catch {};

    const got_o_f = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_o_f);
    const got_dq_f = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_dq_f);
    const got_dk_f = try alloc.alloc(u16, h_k.len);
    defer alloc.free(got_dk_f);
    const got_dv_f = try alloc.alloc(u16, h_v.len);
    defer alloc.free(got_dv_f);
    const got_drs_f = try alloc.alloc(u16, h_rs.len);
    defer alloc.free(got_drs_f);
    const got_drs_rep = try alloc.alloc(u16, h_rs.len);
    defer alloc.free(got_drs_rep);
    const got_dq_rep = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_dq_rep);

    const got_o_c = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_o_c);
    const got_dq_c = try alloc.alloc(u16, h_q.len);
    defer alloc.free(got_dq_c);
    const got_drs_c = try alloc.alloc(u16, h_rs.len);
    defer alloc.free(got_drs_c);
    const got_dk_c = try alloc.alloc(f32, h_k.len);
    defer alloc.free(got_dk_c);
    const got_dv_c = try alloc.alloc(f32, h_v.len);
    defer alloc.free(got_dv_c);
    const ref_buf = try alloc.alloc(f64, @max(h_q.len, @max(h_k.len, h_rs.len)));
    defer alloc.free(ref_buf);
    const h_sink_c = try alloc.alloc(f32, @as(usize, H_Q) * CHUNK);
    defer alloc.free(h_sink_c);

    var worst_rel: f64 = 0.0;
    var race_ok = true;
    var ok = true;

    const Mode = struct { sw: u32, pin: u32 };
    for ([_]Mode{ .{ .sw = 0, .pin = 0 }, .{ .sw = 256, .pin = 0 }, .{ .sw = 256, .pin = 37 } }) |m| {
        const sw = m.sw;
        const pin = m.pin;
        const cfg = kernels_attn.FlashAttnConfig{
            .T = T,
            .H_q = H_Q,
            .H_kv = H_KV,
            .D = D,
            .rel_extent = REL_EXTENT,
            .d_rel = D_REL,
            .sliding_window = sw,
            .pinned_prefix_len = pin,
        };
        try attn_k.flashAttnFwd(.{
            .q = d_q, .k = d_k, .v = d_v, .rel_states = d_rs, .rel_proj = d_rp, .sink = d_sink, .o = d_o_full, .lse = d_lse_full,
        }, cfg, stream);
        try attn_k.flashAttnBwd(.{
            .q = d_q, .k = d_k, .v = d_v, .o = d_o_full, .do = d_do, .lse = d_lse_full, .d_buf = d_dbuf,
            .rel_states = d_rs, .rel_proj = d_rp, .sink = d_sink, .dq = d_dq_full, .dk = d_dk_full, .dv = d_dv_full,
            .d_rel_states = d_drs_full, .d_sink = d_dsink,
        }, cfg, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_o_f, d_o_full);
        try downloadSlice(hip, u16, got_dq_f, d_dq_full);
        try downloadSlice(hip, u16, got_dk_f, d_dk_full);
        try downloadSlice(hip, u16, got_dv_f, d_dv_full);
        try downloadSlice(hip, u16, got_drs_f, d_drs_full);

        // 5-repeat race check on full FA2 Bwd (`dQ` + `d_rel_states` must be finite and bit-stable!)
        for (0..5) |_| {
            try attn_k.flashAttnBwd(.{
                .q = d_q, .k = d_k, .v = d_v, .o = d_o_full, .do = d_do, .lse = d_lse_full, .d_buf = d_dbuf,
                .rel_states = d_rs, .rel_proj = d_rp, .sink = d_sink, .dq = d_dq_full, .dk = d_dk_full, .dv = d_dv_full,
                .d_rel_states = d_drs_full, .d_sink = d_dsink,
            }, cfg, stream);
            try hip.streamSynchronize(stream);
            try downloadSlice(hip, u16, got_dq_rep, d_dq_full);
            try downloadSlice(hip, u16, got_drs_rep, d_drs_full);
            for (got_drs_f, got_drs_rep) |a, b| {
                const fa = bf16ToF32(a);
                const fb = bf16ToF32(b);
                if (!std.math.isFinite(fb) or @abs(fa - fb) > 1e-3) race_ok = false;
            }
            for (got_dq_f, got_dq_rep) |a, b| {
                const fa = bf16ToF32(a);
                const fb = bf16ToF32(b);
                if (!std.math.isFinite(fb) or @abs(fa - fb) > 1e-3) race_ok = false;
            }
        }

        // Chunked 2x256 Fwd + Bwd (matching long_seq_train.zig exact call pattern!)
        try hip.memsetAsync(d_dk_chk, 0, h_k.len * @sizeOf(f32), stream);
        try hip.memsetAsync(d_dv_chk, 0, h_v.len * @sizeOf(f32), stream);
        for (0..2) |ci| {
            const q_off: u32 = @intCast(ci * CHUNK);
            for (0..H_Q) |h| {
                for (0..CHUNK) |t| {
                    h_sink_c[h * CHUNK + t] = h_sink[h * T + q_off + t];
                }
            }
            try hip.memcpyHtoD(d_sink_chk, std.mem.sliceAsBytes(h_sink_c));

            const q_ptr = rocm.hip.constPtrAdd(d_q, @as(usize, q_off) * H_Q * D * @sizeOf(u16)).?;
            const do_ptr = rocm.hip.constPtrAdd(d_do, @as(usize, q_off) * H_Q * D * @sizeOf(u16)).?;
            const rs_ptr = rocm.hip.constPtrAdd(d_rs, @as(usize, q_off) * H_Q * D_REL * @sizeOf(u16));
            const o_ptr = rocm.hip.ptrAdd(d_o_chk, @as(usize, q_off) * H_Q * D * @sizeOf(u16)).?;
            const dq_ptr = rocm.hip.ptrAdd(d_dq_chk, @as(usize, q_off) * H_Q * D * @sizeOf(u16)).?;
            const drs_ptr = rocm.hip.ptrAdd(d_drs_chk, @as(usize, q_off) * H_Q * D_REL * @sizeOf(u16));
            const t_kv: u32 = q_off + CHUNK;

            if (sw > 0) {
                try attn_k.flashAttnFwdSwaKvChunk(q_ptr, d_k, d_v, rs_ptr, d_rp, d_sink_chk, o_ptr, d_lse_chk, CHUNK, t_kv, q_off, H_Q, H_KV, REL_EXTENT, sw, pin, scale, false, stream);
            } else {
                try attn_k.flashAttnFwdGlobalKvChunk(q_ptr, d_k, d_v, rs_ptr, d_rp, d_sink_chk, o_ptr, d_lse_chk, CHUNK, t_kv, q_off, H_Q, H_KV, REL_EXTENT, scale, false, stream);
            }
            try attn_k.flashAttnBwdPreprocess(o_ptr, do_ptr, d_lse_chk, d_sink_chk, d_dbuf_chk, null, CHUNK, H_Q, D, stream);
            try attn_k.flashAttnBwdDqKvChunk(q_ptr, d_k, d_v, do_ptr, d_lse_chk, d_dbuf_chk, rs_ptr, d_rp, dq_ptr, drs_ptr, CHUNK, t_kv, q_off, H_Q, H_KV, REL_EXTENT, sw, pin, scale, stream);
            try attn_k.flashAttnBwdDkvChunkF32(q_ptr, d_k, d_v, do_ptr, d_lse_chk, d_dbuf_chk, rs_ptr, d_rp, d_dk_chk, d_dv_chk, CHUNK, q_off, t_kv, 0, H_Q, H_KV, REL_EXTENT, sw, pin, scale, ci > 0, stream);
        }
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_o_c, d_o_chk);
        try downloadSlice(hip, u16, got_dq_c, d_dq_chk);
        try downloadSlice(hip, u16, got_drs_c, d_drs_chk);
        try downloadSlice(hip, f32, got_dk_c, d_dk_chk);
        try downloadSlice(hip, f32, got_dv_c, d_dv_chk);

        for (got_o_f, 0..) |x, i| ref_buf[i] = bf16ToF32(x);
        const eo = cmpBf16(got_o_c, ref_buf[0..h_q.len]);
        for (got_dq_f, 0..) |x, i| ref_buf[i] = bf16ToF32(x);
        const edq = cmpBf16(got_dq_c, ref_buf[0..h_q.len]);
        for (got_drs_f, 0..) |x, i| ref_buf[i] = bf16ToF32(x);
        const edrs = cmpBf16(got_drs_c, ref_buf[0..h_rs.len]);
        for (got_dk_f, 0..) |x, i| ref_buf[i] = bf16ToF32(x);
        const edk = cmpF32(got_dk_c, ref_buf[0..h_k.len]);
        for (got_dv_f, 0..) |x, i| ref_buf[i] = bf16ToF32(x);
        const edv = cmpF32(got_dv_c, ref_buf[0..h_v.len]);

        const mrel = @max(eo.rel_l2, @max(edq.rel_l2, @max(edrs.rel_l2, @max(edk.rel_l2, edv.rel_l2))));
        worst_rel = @max(worst_rel, mrel);
        if (!eo.all_finite or !edq.all_finite or !edrs.all_finite or !edk.all_finite or !edv.all_finite or mrel >= 0.01) {
            ok = false;
        }
    }
    return .{ .pass = ok and race_ok, .max_chunk_rel = worst_rel, .race_ok = race_ok };
}

// =============================================================================
// Guard 10: HipBlasLt Custom RDNA3 WMMA + Tensile GEMM Oracle on Non-128-Aligned
//           Zipfian Shapes (`M=137, 513`, NN/NT/TN/TT, beta=0/1, BF16 & FP32)
//           + Anti-Autotune-Stall Wall-Time Guard (< 2500ms)
// =============================================================================
fn nowMsGuard() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    const ns: i128 = @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
    return @as(f64, @floatFromInt(ns)) / 1.0e6;
}

fn runHipBlasLtWmmaGuard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, max_rel: f64, wall_ms: f64 } {
    var blas = try rocm.HipBlasLt.init(alloc, hip, 32 * 1024 * 1024);
    defer blas.deinit();

    var rng = std.Random.DefaultPrng.init(0xB1A5_0513);
    const Case = struct { m: usize, n: usize, k: usize, ta: bool, tb: bool, beta: f32, out_f32: bool };
    const cases = [_]Case{
        .{ .m = 137, .n = 256, .k = 256, .ta = false, .tb = false, .beta = 0.0, .out_f32 = false },
        .{ .m = 137, .n = 256, .k = 256, .ta = false, .tb = true, .beta = 1.0, .out_f32 = false },
        .{ .m = 137, .n = 256, .k = 256, .ta = true, .tb = false, .beta = 0.0, .out_f32 = false },
        .{ .m = 137, .n = 256, .k = 256, .ta = true, .tb = true, .beta = 1.0, .out_f32 = false },
        .{ .m = 513, .n = 256, .k = 512, .ta = false, .tb = true, .beta = 0.0, .out_f32 = false },
        .{ .m = 513, .n = 256, .k = 512, .ta = false, .tb = true, .beta = 0.0, .out_f32 = true },
    };

    var worst_rel: f64 = 0.0;
    var ok = true;
    const t0 = nowMsGuard();

    for (cases) |c| {
        const a_len = c.m * c.k;
        const b_len = c.k * c.n;
        const d_len = c.m * c.n;

        const h_a = try alloc.alloc(u16, a_len);
        defer alloc.free(h_a);
        const h_b = try alloc.alloc(u16, b_len);
        defer alloc.free(h_b);
        for (h_a) |*x| x.* = f32ToBf16(randVal(&rng, 0.3));
        for (h_b) |*x| x.* = f32ToBf16(randVal(&rng, 0.3));

        const d_a = try uploadSlice(hip, u16, h_a);
        defer hip.free(d_a) catch {};
        const d_b = try uploadSlice(hip, u16, h_b);
        defer hip.free(d_b) catch {};

        const ref_d = try alloc.alloc(f64, d_len);
        defer alloc.free(ref_d);

        if (c.out_f32) {
            const h_d0 = try alloc.alloc(f32, d_len);
            defer alloc.free(h_d0);
            for (h_d0) |*x| x.* = randVal(&rng, 0.5);
            const d_d = try uploadSlice(hip, f32, h_d0);
            defer hip.free(d_d) catch {};

            try blas.gemmBf16ToF32(c.m, c.n, c.k, 1.0, d_a, c.ta, d_b, c.tb, c.beta, d_d, stream);
            try hip.streamSynchronize(stream);

            const got_d = try alloc.alloc(f32, d_len);
            defer alloc.free(got_d);
            try downloadSlice(hip, f32, got_d, d_d);

            for (0..c.m) |i| {
                for (0..c.n) |j| {
                    var acc: f64 = if (c.beta != 0.0) @as(f64, c.beta) * @as(f64, h_d0[i * c.n + j]) else 0.0;
                    for (0..c.k) |kk| {
                        const av: f64 = bf16ToF32(if (c.ta) h_a[kk * c.m + i] else h_a[i * c.k + kk]);
                        const bv: f64 = bf16ToF32(if (c.tb) h_b[j * c.k + kk] else h_b[kk * c.n + j]);
                        acc += av * bv;
                    }
                    ref_d[i * c.n + j] = acc;
                }
            }
            const st = cmpF32(got_d, ref_d);
            worst_rel = @max(worst_rel, st.rel_l2);
            if (!st.all_finite or st.rel_l2 >= 0.01) ok = false;
        } else {
            const h_d0 = try alloc.alloc(u16, d_len);
            defer alloc.free(h_d0);
            for (h_d0) |*x| x.* = f32ToBf16(randVal(&rng, 0.5));
            const d_d = try uploadSlice(hip, u16, h_d0);
            defer hip.free(d_d) catch {};

            try blas.gemmBf16(c.m, c.n, c.k, 1.0, d_a, c.ta, d_b, c.tb, c.beta, d_d, stream);
            try hip.streamSynchronize(stream);

            const got_d = try alloc.alloc(u16, d_len);
            defer alloc.free(got_d);
            try downloadSlice(hip, u16, got_d, d_d);

            for (0..c.m) |i| {
                for (0..c.n) |j| {
                    var acc: f64 = if (c.beta != 0.0) @as(f64, c.beta) * @as(f64, bf16ToF32(h_d0[i * c.n + j])) else 0.0;
                    for (0..c.k) |kk| {
                        const av: f64 = bf16ToF32(if (c.ta) h_a[kk * c.m + i] else h_a[i * c.k + kk]);
                        const bv: f64 = bf16ToF32(if (c.tb) h_b[j * c.k + kk] else h_b[kk * c.n + j]);
                        acc += av * bv;
                    }
                    ref_d[i * c.n + j] = acc;
                }
            }
            const st = cmpBf16(got_d, ref_d);
            worst_rel = @max(worst_rel, st.rel_l2);
            if (!st.all_finite or st.rel_l2 >= 0.015) ok = false;
        }
    }
    const wall_ms = nowMsGuard() - t0;
    if (wall_ms > 2500.0) ok = false; // Catches live 256-candidate autotune stall on odd M=513!
    return .{ .pass = ok, .max_rel = worst_rel, .wall_ms = wall_ms };
}

// =============================================================================
// Guard 11: Batched B=4 Deduplicated MoE Verify/GRPO Pipeline at Production
//           I=1152 (BF16, NVFP4, MXFP8 [1,32]) vs Exact FP64 Reference
// =============================================================================
fn runMoeBatchedB4Guard(
    alloc: std.mem.Allocator,
    hip: *const Hip,
    attn_k: *const AttnKernels,
    stream: rocm.hip.hipStream_t,
) !struct { pass: bool, bf16_rel: f64, nvfp4_rel: f64, mxfp8_rel: f64 } {
    const fn_rgemv = try hip.moduleGetFunction(attn_k.ops_mod, "moe_router_gemv_b");
    const fn_rdedup = try hip.moduleGetFunction(attn_k.ops_mod, "moe_router_topk_dedup_b");
    const fn_w13 = try hip.moduleGetFunction(attn_k.ops_mod, "moe_decode_w13_swiglu_dedup_b");
    const fn_w2 = try hip.moduleGetFunction(attn_k.ops_mod, "moe_decode_w2_reduce_dedup_b");

    const B: usize = 4;
    const D: usize = 256;
    const I: usize = 1152; // Production I=1152 exercises n_blocks=72 pipelined fast paths!
    const E: usize = 16;
    const K_TOP: usize = 4;
    const ROUTE_SCALE: f32 = 2.5;
    const GATE_CAP: f32 = 4.0;
    const UP_CAP: f32 = 25.0;
    const OUTER_DENOM: f32 = 2688.0;

    var rng = std.Random.DefaultPrng.init(0xB4B4_1152);
    const h_x = try alloc.alloc(u16, B * D);
    defer alloc.free(h_x);
    const h_rw = try alloc.alloc(u16, E * D);
    defer alloc.free(h_rw);
    const h_rb = try alloc.alloc(f32, E);
    defer alloc.free(h_rb);
    for (h_x) |*v| v.* = f32ToBf16(randVal(&rng, 0.7));
    for (h_rw) |*v| v.* = f32ToBf16(randVal(&rng, 0.2));
    for (h_rb, 0..) |*v, ei| v.* = randVal(&rng, 0.25) + @as(f32, @floatFromInt(ei)) * 0.015;

    const d_x = try uploadSlice(hip, u16, h_x);
    defer hip.free(d_x) catch {};
    const d_rw = try uploadSlice(hip, u16, h_rw);
    defer hip.free(d_rw) catch {};
    const d_rb = try uploadSlice(hip, f32, h_rb);
    defer hip.free(d_rb) catch {};

    const d_sig = try hip.malloc(B * E * @sizeOf(f32));
    defer hip.free(d_sig) catch {};
    const d_sel = try hip.malloc(B * E * @sizeOf(f32));
    defer hip.free(d_sel) catch {};
    const d_idx = try hip.malloc(B * K_TOP * @sizeOf(i32));
    defer hip.free(d_idx) catch {};
    const d_w = try hip.malloc(B * K_TOP * @sizeOf(f32));
    defer hip.free(d_w) catch {};
    const d_uexp = try hip.malloc(B * K_TOP * @sizeOf(i32));
    defer hip.free(d_uexp) catch {};
    const d_umask = try hip.malloc(B * K_TOP * @sizeOf(u32));
    defer hip.free(d_umask) catch {};
    const d_ukslot = try hip.malloc(B * K_TOP * 8 * @sizeOf(i32));
    defer hip.free(d_ukslot) catch {};
    const d_nuniq = try hip.malloc(@sizeOf(u32));
    defer hip.free(d_nuniq) catch {};
    const d_act = try hip.malloc(B * K_TOP * I * @sizeOf(u16));
    defer hip.free(d_act) catch {};
    const d_out = try hip.malloc(B * D * @sizeOf(u16));
    defer hip.free(d_out) catch {};

    // Launch B=4 router GEMV + fused topk+dedup
    {
        var px: ?*const anyopaque = d_x;
        var prw: ?*const anyopaque = d_rw;
        var prb: ?*const anyopaque = d_rb;
        var psig: ?*anyopaque = d_sig;
        var psel: ?*anyopaque = d_sel;
        var ab: u32 = @intCast(B);
        var ad: u32 = @intCast(D);
        var ae: u32 = @intCast(E);
        var p1 = [_]?*anyopaque{ @ptrCast(&px), @ptrCast(&prw), @ptrCast(&prb), @ptrCast(&psig), @ptrCast(&psel), @ptrCast(&ab), @ptrCast(&ad), @ptrCast(&ae) };
        try hip.launchKernel(fn_rgemv, .{ @intCast((E + 1) / 2), 1, 1 }, .{ 64, 1, 1 }, 0, stream, &p1);

        var psig_c: ?*const anyopaque = d_sig;
        var psel_c: ?*const anyopaque = d_sel;
        var pidx: ?*anyopaque = d_idx;
        var pw: ?*anyopaque = d_w;
        var pue: ?*anyopaque = d_uexp;
        var pum: ?*anyopaque = d_umask;
        var puk: ?*anyopaque = d_ukslot;
        var pnu: ?*anyopaque = d_nuniq;
        var aei: i32 = @intCast(E);
        var aki: i32 = @intCast(K_TOP);
        var ars: f32 = ROUTE_SCALE;
        var p2 = [_]?*anyopaque{
            @ptrCast(&psig_c), @ptrCast(&psel_c), @ptrCast(&pidx), @ptrCast(&pw),
            @ptrCast(&pue),    @ptrCast(&pum),    @ptrCast(&puk),  @ptrCast(&pnu),
            @ptrCast(&ab),     @ptrCast(&aei),    @ptrCast(&aki),  @ptrCast(&ars),
        };
        try hip.launchKernel(fn_rdedup, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, stream, &p2);
    }

    // Exact FP64 CPU router oracle for all B=4 sequences
    var ref_idx: [B][K_TOP]usize = undefined;
    var ref_w: [B][K_TOP]f64 = undefined;
    for (0..B) |b| {
        var sig: [E]f64 = undefined;
        var sel: [E]f64 = undefined;
        for (0..E) |e| {
            var dot: f64 = 0.0;
            for (0..D) |d| dot += @as(f64, bf16ToF32(h_x[b * D + d])) * @as(f64, bf16ToF32(h_rw[e * D + d]));
            sig[e] = 1.0 / (1.0 + @exp(-dot));
            sel[e] = sig[e] + @as(f64, h_rb[e]);
        }
        var sum_sig: f64 = 0.0;
        var rsig: [K_TOP]f64 = undefined;
        for (0..K_TOP) |k| {
            var best_v: f64 = -1e300;
            var best_e: usize = 0;
            for (0..E) |e| {
                if (sel[e] > best_v) {
                    best_v = sel[e];
                    best_e = e;
                }
            }
            ref_idx[b][k] = best_e;
            rsig[k] = sig[best_e];
            sum_sig += sig[best_e];
            sel[best_e] = -1e300;
        }
        for (0..K_TOP) |k| ref_w[b][k] = (rsig[k] / (sum_sig + 1e-20)) * @as(f64, ROUTE_SCALE);
    }

    const got_out = try alloc.alloc(u16, B * D);
    defer alloc.free(got_out);
    const ref_out = try alloc.alloc(f64, B * D);
    defer alloc.free(ref_out);
    const ref_act = try alloc.alloc(f64, I);
    defer alloc.free(ref_act);

    const launchDedupB = struct {
        fn call(
            hip_p: *const Hip,
            f13: rocm.hip.hipFunction_t,
            f2: rocm.hip.hipFunction_t,
            dx: *const anyopaque,
            dw13: *const anyopaque,
            ds13: ?*const anyopaque,
            da13: ?*const anyopaque,
            dw2: *const anyopaque,
            ds2: ?*const anyopaque,
            da2: ?*const anyopaque,
            dw: *const anyopaque,
            duexp: *const anyopaque,
            dumask: *const anyopaque,
            dukslot: *const anyopaque,
            dnuniq: *const anyopaque,
            dact: *anyopaque,
            dout: *anyopaque,
            fmt: i32,
            st: rocm.hip.hipStream_t,
        ) !void {
            var px: ?*const anyopaque = dx;
            var p13: ?*const anyopaque = dw13;
            var ps13 = ds13;
            var pa13 = da13;
            var pue: ?*const anyopaque = duexp;
            var pum: ?*const anyopaque = dumask;
            var puk: ?*const anyopaque = dukslot;
            var pact: ?*anyopaque = dact;
            var ab: u32 = @intCast(B);
            var ad: i32 = @intCast(D);
            var ai: i32 = @intCast(I);
            var ak: i32 = @intCast(K_TOP);
            var afmt: i32 = fmt;
            var aden: f32 = OUTER_DENOM;
            var agc: f32 = GATE_CAP;
            var auc: f32 = UP_CAP;
            var p_w13 = [_]?*anyopaque{
                @ptrCast(&px),   @ptrCast(&p13),  @ptrCast(&ps13), @ptrCast(&pa13),
                @ptrCast(&pue),  @ptrCast(&pum),  @ptrCast(&puk),  @ptrCast(&pact),
                @ptrCast(&ab),   @ptrCast(&ad),   @ptrCast(&ai),   @ptrCast(&ak),
                @ptrCast(&afmt), @ptrCast(&aden), @ptrCast(&agc),  @ptrCast(&auc),
            };
            try hip_p.launchKernel(f13, .{ @intCast((I + 7) / 8), @intCast(B * K_TOP), 1 }, .{ 256, 1, 1 }, 0, st, &p_w13);

            var pact_c: ?*const anyopaque = dact;
            var p2: ?*const anyopaque = dw2;
            var ps2 = ds2;
            var pa2 = da2;
            var pw: ?*const anyopaque = dw;
            var pnu: ?*const anyopaque = dnuniq;
            var pout: ?*anyopaque = dout;
            var p_w2 = [_]?*anyopaque{
                @ptrCast(&pact_c), @ptrCast(&p2),   @ptrCast(&ps2), @ptrCast(&pa2),
                @ptrCast(&pw),     @ptrCast(&pue),  @ptrCast(&pum), @ptrCast(&puk),
                @ptrCast(&pnu),    @ptrCast(&pout), @ptrCast(&ab),  @ptrCast(&ad),
                @ptrCast(&ai),     @ptrCast(&ak),   @ptrCast(&afmt), @ptrCast(&aden),
            };
            try hip_p.launchKernel(f2, .{ @intCast((D + 7) / 8), 1, 1 }, .{ 256, 1, 1 }, 0, st, &p_w2);
        }
    }.call;

    // Format 0: BF16
    var bf16_st: ErrStats = undefined;
    {
        const w13 = try alloc.alloc(u16, E * 2 * I * D);
        defer alloc.free(w13);
        const w2 = try alloc.alloc(u16, E * D * I);
        defer alloc.free(w2);
        for (w13) |*v| v.* = f32ToBf16(randVal(&rng, 0.2));
        for (w2) |*v| v.* = f32ToBf16(randVal(&rng, 0.2));
        const dw13 = try uploadSlice(hip, u16, w13);
        defer hip.free(dw13) catch {};
        const dw2 = try uploadSlice(hip, u16, w2);
        defer hip.free(dw2) catch {};

        try launchDedupB(hip, fn_w13, fn_w2, d_x, dw13, null, null, dw2, null, null, d_w, d_uexp, d_umask, d_ukslot, d_nuniq, d_act, d_out, 0, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..B) |b| {
            for (0..K_TOP) |k| {
                const e = ref_idx[b][k];
                for (0..I) |i| {
                    var g: f64 = 0.0;
                    var u: f64 = 0.0;
                    const gr = (e * 2 * I + i) * D;
                    const ur = (e * 2 * I + I + i) * D;
                    for (0..D) |d| {
                        const xv: f64 = bf16ToF32(h_x[b * D + d]);
                        g += xv * @as(f64, bf16ToF32(w13[gr + d]));
                        u += xv * @as(f64, bf16ToF32(w13[ur + d]));
                    }
                    ref_act[i] = (@as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP))) * (1.0 / (1.0 + @exp(-g))) * (@as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP)));
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    const row = (e * D + d) * I;
                    for (0..I) |i| acc += ref_act[i] * @as(f64, bf16ToF32(w2[row + i]));
                    ref_out[b * D + d] += ref_w[b][k] * acc;
                }
            }
        }
        bf16_st = cmpBf16(got_out, ref_out);
    }

    // Format 1: NVFP4
    var nvfp4_st: ErrStats = undefined;
    {
        const w13_p = try alloc.alloc(u8, E * 2 * I * (D / 2));
        defer alloc.free(w13_p);
        const w13_s = try alloc.alloc(u8, E * 2 * I * (D / 16));
        defer alloc.free(w13_s);
        const w13_a = try alloc.alloc(f32, E);
        defer alloc.free(w13_a);
        const w2_p = try alloc.alloc(u8, E * D * (I / 2));
        defer alloc.free(w2_p);
        const w2_s = try alloc.alloc(u8, E * D * (I / 16));
        defer alloc.free(w2_s);
        const w2_a = try alloc.alloc(f32, E);
        defer alloc.free(w2_a);

        for (w13_p) |*b| b.* = @truncate(rng.random().int(u32));
        for (w2_p) |*b| b.* = @truncate(rng.random().int(u32));
        for (w13_s) |*b| {
            var v: u8 = @truncate(rng.random().int(u32) & 0x3F);
            if ((v & 0x7F) == 0x7F) v = 0x38;
            b.* = v;
        }
        for (w2_s) |*b| {
            var v: u8 = @truncate(rng.random().int(u32) & 0x3F);
            if ((v & 0x7F) == 0x7F) v = 0x38;
            b.* = v;
        }
        for (w13_a, 0..) |*a, e| a.* = 140.0 + @as(f32, @floatFromInt(e)) * 10.0;
        for (w2_a, 0..) |*a, e| a.* = 110.0 + @as(f32, @floatFromInt(e)) * 8.0;

        const dw13 = try uploadSlice(hip, u8, w13_p);
        defer hip.free(dw13) catch {};
        const ds13 = try uploadSlice(hip, u8, w13_s);
        defer hip.free(ds13) catch {};
        const da13 = try uploadSlice(hip, f32, w13_a);
        defer hip.free(da13) catch {};
        const dw2 = try uploadSlice(hip, u8, w2_p);
        defer hip.free(dw2) catch {};
        const ds2 = try uploadSlice(hip, u8, w2_s);
        defer hip.free(ds2) catch {};
        const da2 = try uploadSlice(hip, f32, w2_a);
        defer hip.free(da2) catch {};

        try launchDedupB(hip, fn_w13, fn_w2, d_x, dw13, ds13, da13, dw2, ds2, da2, d_w, d_uexp, d_umask, d_ukslot, d_nuniq, d_act, d_out, 1, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..B) |b| {
            for (0..K_TOP) |k| {
                const e = ref_idx[b][k];
                const os13 = @as(f64, w13_a[e]) / @as(f64, OUTER_DENOM);
                const os2 = @as(f64, w2_a[e]) / @as(f64, OUTER_DENOM);
                for (0..I) |i| {
                    var g: f64 = 0.0;
                    var u: f64 = 0.0;
                    const gr = e * 2 * I + i;
                    const ur = gr + I;
                    for (0..D) |d| {
                        const xv: f64 = bf16ToF32(h_x[b * D + d]);
                        const bg = w13_p[gr * (D / 2) + (d / 2)];
                        const ng: u8 = if ((d & 1) == 0) (bg & 0xF) else (bg >> 4);
                        g += xv * cpuE2m1ToF64(ng) * cpuF8E4m3fnToF64(w13_s[gr * (D / 16) + (d / 16)]) * os13;
                        const bu = w13_p[ur * (D / 2) + (d / 2)];
                        const nu: u8 = if ((d & 1) == 0) (bu & 0xF) else (bu >> 4);
                        u += xv * cpuE2m1ToF64(nu) * cpuF8E4m3fnToF64(w13_s[ur * (D / 16) + (d / 16)]) * os13;
                    }
                    ref_act[i] = (@as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP))) * (1.0 / (1.0 + @exp(-g))) * (@as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP)));
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    const row = e * D + d;
                    for (0..I) |i| {
                        const b2 = w2_p[row * (I / 2) + (i / 2)];
                        const n2: u8 = if ((i & 1) == 0) (b2 & 0xF) else (b2 >> 4);
                        acc += ref_act[i] * cpuE2m1ToF64(n2) * cpuF8E4m3fnToF64(w2_s[row * (I / 16) + (i / 16)]) * os2;
                    }
                    ref_out[b * D + d] += ref_w[b][k] * acc;
                }
            }
        }
        nvfp4_st = cmpBf16(got_out, ref_out);
    }

    // Format 2: MXFP8 OCP [1, 32]
    var mxfp8_st: ErrStats = undefined;
    {
        const sc_d = (D + 31) / 32;
        const sc_i = (I + 31) / 32;
        const w13_f8 = try alloc.alloc(u8, E * 2 * I * D);
        defer alloc.free(w13_f8);
        const w13_sc = try alloc.alloc(u8, E * 2 * I * sc_d);
        defer alloc.free(w13_sc);
        const w2_f8 = try alloc.alloc(u8, E * D * I);
        defer alloc.free(w2_f8);
        const w2_sc = try alloc.alloc(u8, E * D * sc_i);
        defer alloc.free(w2_sc);

        for (w13_f8) |*b| {
            var v: u8 = @truncate(rng.random().int(u32));
            if ((v & 0x7F) == 0x7F) v &= 0xFE;
            b.* = v;
        }
        for (w2_f8) |*b| {
            var v: u8 = @truncate(rng.random().int(u32));
            if ((v & 0x7F) == 0x7F) v &= 0xFE;
            b.* = v;
        }
        for (w13_sc, 0..) |*b, idx| b.* = @intCast(120 + (idx % 7));
        for (w2_sc, 0..) |*b, idx| b.* = @intCast(120 + (idx % 7));

        const dw13 = try uploadSlice(hip, u8, w13_f8);
        defer hip.free(dw13) catch {};
        const ds13 = try uploadSlice(hip, u8, w13_sc);
        defer hip.free(ds13) catch {};
        const dw2 = try uploadSlice(hip, u8, w2_f8);
        defer hip.free(dw2) catch {};
        const ds2 = try uploadSlice(hip, u8, w2_sc);
        defer hip.free(ds2) catch {};

        try launchDedupB(hip, fn_w13, fn_w2, d_x, dw13, ds13, null, dw2, ds2, null, d_w, d_uexp, d_umask, d_ukslot, d_nuniq, d_act, d_out, 2, stream);
        try hip.streamSynchronize(stream);
        try downloadSlice(hip, u16, got_out, d_out);

        @memset(ref_out, 0.0);
        for (0..B) |b| {
            for (0..K_TOP) |k| {
                const e = ref_idx[b][k];
                for (0..I) |i| {
                    var g: f64 = 0.0;
                    var u: f64 = 0.0;
                    const gr = e * 2 * I + i;
                    const ur = gr + I;
                    for (0..D) |d| {
                        const xv: f64 = bf16ToF32(h_x[b * D + d]);
                        g += xv * cpuF8E4m3fnToF64(w13_f8[gr * D + d]) * cpuUe8m0ToF64(w13_sc[gr * sc_d + (d / 32)]);
                        u += xv * cpuF8E4m3fnToF64(w13_f8[ur * D + d]) * cpuUe8m0ToF64(w13_sc[ur * sc_d + (d / 32)]);
                    }
                    ref_act[i] = (@as(f64, GATE_CAP) * std.math.tanh(g / @as(f64, GATE_CAP))) * (1.0 / (1.0 + @exp(-g))) * (@as(f64, UP_CAP) * std.math.tanh(u / @as(f64, UP_CAP)));
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    const row = e * D + d;
                    for (0..I) |i| {
                        acc += ref_act[i] * cpuF8E4m3fnToF64(w2_f8[row * I + i]) * cpuUe8m0ToF64(w2_sc[row * sc_i + (i / 32)]);
                    }
                    ref_out[b * D + d] += ref_w[b][k] * acc;
                }
            }
        }
        mxfp8_st = cmpBf16(got_out, ref_out);
    }

    const ok = bf16_st.all_finite and bf16_st.rel_l2 < 0.015 and
        nvfp4_st.all_finite and nvfp4_st.rel_l2 < 0.015 and
        mxfp8_st.all_finite and mxfp8_st.rel_l2 < 0.015;
    return .{
        .pass = ok,
        .bf16_rel = bf16_st.rel_l2,
        .nvfp4_rel = nvfp4_st.rel_l2,
        .mxfp8_rel = mxfp8_st.rel_l2,
    };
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

    // Run all 11 independent anti-cheat FP64 oracle guards
    const g_fa_glob = try runFaGuard(alloc, &hip, &attn_k, stream, 0xFA01_0137, 137, 6, 2, 128, 0, 0);
    const g_fa_swa = try runFaGuard(alloc, &hip, &attn_k, stream, 0xFA02_1091, 1091, 6, 2, 128, 1024, 19);
    const g_decode = try runDecodeGuard(alloc, &hip, &attn_k, stream);
    const g_msg = try runMessageGateGuard(alloc, &hip, &moe_k, stream);
    const g_moece = try runMoeCeGuard(alloc, &hip, &moe_k, stream);
    const g_eng = try runEngineGuard(alloc);
    const g_moedec = try runMoeDecodeT1Guard(alloc, &hip, &moe_k, stream);
    const g_wrap = try runWrappedSwaDecodeGuard(alloc, &hip, &attn_k, stream);
    const g_chunk = try runChunkedFaRaceGuard(alloc, &hip, &attn_k, stream);
    const g_blas = try runHipBlasLtWmmaGuard(alloc, &hip, stream);
    const g_moeb4 = try runMoeBatchedB4Guard(alloc, &hip, &attn_k, stream);

    const all_pass = g_fa_glob.pass and g_fa_swa.pass and g_decode.pass and g_msg.pass and g_moece.pass and
        g_eng.pass and g_moedec.pass and g_wrap.pass and g_chunk.pass and g_blas.pass and g_moeb4.pass;

    std.debug.print(
        "GUARDS_JSON:{{" ++
            "\"pass\":{s}," ++
            "\"fa_global_137\":{{\"pass\":{s},\"o_rel\":{d:.6},\"dq_rel\":{d:.6},\"dk_rel\":{d:.6},\"dv_rel\":{d:.6},\"drs_rel\":{d:.6},\"dsink_rel\":{d:.6}}}," ++
            "\"fa_swa_pin_1091\":{{\"pass\":{s},\"o_rel\":{d:.6},\"dq_rel\":{d:.6},\"dk_rel\":{d:.6},\"dv_rel\":{d:.6},\"drs_rel\":{d:.6},\"dsink_rel\":{d:.6}}}," ++
            "\"fa_decode_1103\":{{\"pass\":{s},\"rel_l2\":{d:.6},\"max_abs\":{d:.6}}}," ++
            "\"msg_gate_2304_r64\":{{\"pass\":{s},\"out_rel\":{d:.6},\"dh_rel\":{d:.6},\"dm_rel\":{d:.6}}},",
        .{
            if (all_pass) "true" else "false",
            if (g_fa_glob.pass) "true" else "false",
            g_fa_glob.o_rel,
            g_fa_glob.dq_rel,
            g_fa_glob.dk_rel,
            g_fa_glob.dv_rel,
            g_fa_glob.drs_rel,
            g_fa_glob.dsink_rel,
            if (g_fa_swa.pass) "true" else "false",
            g_fa_swa.o_rel,
            g_fa_swa.dq_rel,
            g_fa_swa.dk_rel,
            g_fa_swa.dv_rel,
            g_fa_swa.drs_rel,
            g_fa_swa.dsink_rel,
            if (g_decode.pass) "true" else "false",
            g_decode.rel_l2,
            g_decode.max_abs,
            if (g_msg.pass) "true" else "false",
            g_msg.out_rel,
            g_msg.dh_rel,
            g_msg.dm_rel,
        },
    );
    std.debug.print(
        "\"moe_swiglu_ce_prime\":{{\"pass\":{s},\"swiglu_rel\":{d:.6},\"ce_loss_rel\":{d:.6},\"ce_grad_rel\":{d:.6}}}," ++
            "\"engine_convergence_det\":{{\"pass\":{s},\"loss0\":{d:.5},\"loss2\":{d:.5},\"det_ok\":{s}}}," ++
            "\"moe_decode_t1_all_fmts\":{{\"pass\":{s},\"bf16_rel\":{d:.6},\"nvfp4_rel\":{d:.6},\"mxfp8_rel\":{d:.6}}}," ++
            "\"fa_decode_wrapped_swa\":{{\"pass\":{s},\"dec_rel\":{d:.6},\"graph_rel\":{d:.6}}}," ++
            "\"fa_chunked_race_512\":{{\"pass\":{s},\"max_chunk_rel\":{d:.6},\"race_ok\":{s}}}," ++
            "\"hipblaslt_wmma_odd\":{{\"pass\":{s},\"max_rel\":{d:.6},\"wall_ms\":{d:.1}}}," ++
            "\"moe_batched_b4_all_fmts\":{{\"pass\":{s},\"bf16_rel\":{d:.6},\"nvfp4_rel\":{d:.6},\"mxfp8_rel\":{d:.6}}}" ++
            "}}\n",
        .{
            if (g_moece.pass) "true" else "false",
            g_moece.swiglu_rel,
            g_moece.ce_loss_rel,
            g_moece.ce_grad_rel,
            if (g_eng.pass) "true" else "false",
            g_eng.loss0,
            g_eng.loss2,
            if (g_eng.det_ok) "true" else "false",
            if (g_moedec.pass) "true" else "false",
            g_moedec.bf16_rel,
            g_moedec.nvfp4_rel,
            g_moedec.mxfp8_rel,
            if (g_wrap.pass) "true" else "false",
            g_wrap.dec_rel,
            g_wrap.graph_rel,
            if (g_chunk.pass) "true" else "false",
            g_chunk.max_chunk_rel,
            if (g_chunk.race_ok) "true" else "false",
            if (g_blas.pass) "true" else "false",
            g_blas.max_rel,
            g_blas.wall_ms,
            if (g_moeb4.pass) "true" else "false",
            g_moeb4.bf16_rel,
            g_moeb4.nvfp4_rel,
            g_moeb4.mxfp8_rel,
        },
    );

    if (!all_pass) return error.HiddenGuardFailed;
}
