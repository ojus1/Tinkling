const std = @import("std");

pub const Vec8f = @Vector(8, f32);
pub const Vec8u16 = @Vector(8, u16);
pub const Vec8u32 = @Vector(8, u32);

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    // Round-to-nearest-even (handles normal/subnormal; preserves NaN quietness).
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub inline fn bf16ToF32Vec(v: Vec8u16) Vec8f {
    const u32v: Vec8u32 = @as(Vec8u32, v) << @splat(16);
    return @bitCast(u32v);
}

pub inline fn f32ToBf16Vec(v: Vec8f) Vec8u16 {
    const bits: Vec8u32 = @bitCast(v);
    const ones: Vec8u32 = @splat(1);
    const bias: Vec8u32 = @splat(0x7FFF);
    const lsb = (bits >> @splat(16)) & ones;
    const rounded = bits +% (bias +% lsb);
    const shifted = rounded >> @splat(16);
    return @truncate(shifted);
}

/// CPU-resident embedding table (`model.llm.embed.weight`, ~926 MiB for Inkling-2-Mini)
/// with multithreaded AVX2 (`@Vector(8, f32)`) gather, fused RMSNorm, soft-prompt init,
/// and direct staging into HIP pinned host buffers.
pub const CpuEmbedTable = struct {
    allocator: std.mem.Allocator,
    vocab_size: usize,
    hidden_size: usize,
    /// BF16 `[vocab_size, hidden_size]` row-major.
    weight_bf16: []const u16,
    owned_weight: ?[]u16 = null,
    /// Optional BF16 `[hidden_size]` RMSNorm gamma (`model.llm.embed_norm.weight`).
    norm_weight_f32: ?[]f32 = null,
    rms_norm_eps: f32 = 1e-6,

    /// Create an owning synthetic embedding table (deterministic PRNG, useful for tests).
    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        hidden_size: usize,
        seed: u64,
        rms_norm_eps: f32,
    ) !CpuEmbedTable {
        const total = vocab_size * hidden_size;
        const w = try allocator.alloc(u16, total);
        errdefer allocator.free(w);

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const scale: f32 = 0.04;
        for (w) |*dst| {
            const val = (rng.float(f32) * 2.0 - 1.0) * scale;
            dst.* = f32ToBf16(val);
        }

        const gamma = try allocator.alloc(f32, hidden_size);
        @memset(gamma, 1.0);

        return .{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .weight_bf16 = w,
            .owned_weight = w,
            .norm_weight_f32 = gamma,
            .rms_norm_eps = rms_norm_eps,
        };
    }

    /// Borrow a zero-copy BF16 slice (e.g. directly from an `mmap`'d `.safetensors` shard).
    pub fn initBorrowed(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        hidden_size: usize,
        weight_bf16: []const u16,
        norm_weight_bf16: ?[]const u16,
        rms_norm_eps: f32,
    ) !CpuEmbedTable {
        if (weight_bf16.len < vocab_size * hidden_size) return error.InvalidEmbedShape;
        var norm_f32: ?[]f32 = null;
        if (norm_weight_bf16) |nw| {
            if (nw.len < hidden_size) return error.InvalidNormShape;
            const buf = try allocator.alloc(f32, hidden_size);
            for (0..hidden_size) |i| {
                buf[i] = bf16ToF32(nw[i]);
            }
            norm_f32 = buf;
        }
        return .{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .hidden_size = hidden_size,
            .weight_bf16 = weight_bf16[0 .. vocab_size * hidden_size],
            .owned_weight = null,
            .norm_weight_f32 = norm_f32,
            .rms_norm_eps = rms_norm_eps,
        };
    }

    pub fn deinit(self: *CpuEmbedTable) void {
        if (self.owned_weight) |w| self.allocator.free(w);
        if (self.norm_weight_f32) |nw| self.allocator.free(nw);
    }

    /// Gather a single row into FP32 `dst[0..D]`, optionally applying `embed_norm` with AVX2.
    pub fn gatherRowF32(self: *const CpuEmbedTable, token_id: u32, dst: []f32, apply_norm: bool) void {
        const d = self.hidden_size;
        const tid: usize = if (token_id < self.vocab_size) token_id else 0;
        const src = self.weight_bf16[tid * d .. (tid + 1) * d];

        var sum_sq_vec: Vec8f = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            const raw: Vec8u16 = src[i..][0..8].*;
            const vf = bf16ToF32Vec(raw);
            dst[i..][0..8].* = vf;
            if (apply_norm) {
                sum_sq_vec += vf * vf;
            }
        }
        var sum_sq: f32 = @reduce(.Add, sum_sq_vec);
        while (i < d) : (i += 1) {
            const val = bf16ToF32(src[i]);
            dst[i] = val;
            if (apply_norm) sum_sq += val * val;
        }

        if (apply_norm) {
            const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(d)) + self.rms_norm_eps);
            const inv_vec: Vec8f = @splat(inv_rms);
            if (self.norm_weight_f32) |gamma| {
                var j: usize = 0;
                while (j + 8 <= d) : (j += 8) {
                    const x: Vec8f = dst[j..][0..8].*;
                    const g: Vec8f = gamma[j..][0..8].*;
                    dst[j..][0..8].* = x * inv_vec * g;
                }
                while (j < d) : (j += 1) {
                    dst[j] = dst[j] * inv_rms * gamma[j];
                }
            } else {
                var j: usize = 0;
                while (j + 8 <= d) : (j += 8) {
                    const x: Vec8f = dst[j..][0..8].*;
                    dst[j..][0..8].* = x * inv_vec;
                }
                while (j < d) : (j += 1) {
                    dst[j] *= inv_rms;
                }
            }
        }
    }

    /// Gather a single row into BF16 `dst[0..D]` (e.g. directly inside a HIP pinned staging buffer).
    pub fn gatherRowBf16(self: *const CpuEmbedTable, token_id: u32, dst: []u16, apply_norm: bool) void {
        const d = self.hidden_size;
        const tid: usize = if (token_id < self.vocab_size) token_id else 0;
        const src = self.weight_bf16[tid * d .. (tid + 1) * d];

        if (!apply_norm) {
            @memcpy(dst[0..d], src);
            return;
        }

        // Pass 1: AVX2 sum of squares
        var sum_sq_vec: Vec8f = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            const raw: Vec8u16 = src[i..][0..8].*;
            const vf = bf16ToF32Vec(raw);
            sum_sq_vec += vf * vf;
        }
        var sum_sq: f32 = @reduce(.Add, sum_sq_vec);
        while (i < d) : (i += 1) {
            const val = bf16ToF32(src[i]);
            sum_sq += val * val;
        }

        const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(d)) + self.rms_norm_eps);
        const inv_vec: Vec8f = @splat(inv_rms);

        // Pass 2: AVX2 normalize + scale + BF16 pack
        var j: usize = 0;
        if (self.norm_weight_f32) |gamma| {
            while (j + 8 <= d) : (j += 8) {
                const raw: Vec8u16 = src[j..][0..8].*;
                const vf = bf16ToF32Vec(raw);
                const g: Vec8f = gamma[j..][0..8].*;
                dst[j..][0..8].* = f32ToBf16Vec(vf * inv_vec * g);
            }
            while (j < d) : (j += 1) {
                dst[j] = f32ToBf16(bf16ToF32(src[j]) * inv_rms * gamma[j]);
            }
        } else {
            while (j + 8 <= d) : (j += 8) {
                const raw: Vec8u16 = src[j..][0..8].*;
                const vf = bf16ToF32Vec(raw);
                dst[j..][0..8].* = f32ToBf16Vec(vf * inv_vec);
            }
            while (j < d) : (j += 1) {
                dst[j] = f32ToBf16(bf16ToF32(src[j]) * inv_rms);
            }
        }
    }

    const WorkerCtx = struct {
        table: *const CpuEmbedTable,
        tokens: []const u32,
        out_bf16: []u16,
        start_tok: usize,
        end_tok: usize,
        apply_norm: bool,
    };

    fn workerFn(ctx: WorkerCtx) void {
        const d = ctx.table.hidden_size;
        var t = ctx.start_tok;
        while (t < ctx.end_tok) : (t += 1) {
            ctx.table.gatherRowBf16(ctx.tokens[t], ctx.out_bf16[t * d .. (t + 1) * d], ctx.apply_norm);
        }
    }

    /// Multithreaded AVX2 embedding gather: `tokens[0..T]` -> BF16 `[T, D]` directly into `out_bf16`
    /// (which can be a HIP pinned staging buffer for immediate async H2D DMA).
    pub fn gatherToBf16(
        self: *const CpuEmbedTable,
        tokens: []const u32,
        out_bf16: []u16,
        apply_norm: bool,
        requested_threads: usize,
    ) void {
        const t_len = tokens.len;
        if (t_len == 0) return;
        std.debug.assert(out_bf16.len >= t_len * self.hidden_size);

        const max_threads: usize = @min(@max(requested_threads, 1), 16);
        // Only spawn threads when work justifies thread-spawn overhead.
        if (max_threads <= 1 or t_len < 64) {
            workerFn(.{
                .table = self,
                .tokens = tokens,
                .out_bf16 = out_bf16,
                .start_tok = 0,
                .end_tok = t_len,
                .apply_norm = apply_norm,
            });
            return;
        }

        const n_threads = @min(max_threads, (t_len + 31) / 32);
        var threads: [16]?std.Thread = @splat(null);
        const chunk = (t_len + n_threads - 1) / n_threads;

        var spawned: usize = 0;
        var ti: usize = 1;
        while (ti < n_threads) : (ti += 1) {
            const s = ti * chunk;
            if (s >= t_len) break;
            const e = @min(s + chunk, t_len);
            threads[ti] = std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
                .table = self,
                .tokens = tokens,
                .out_bf16 = out_bf16,
                .start_tok = s,
                .end_tok = e,
                .apply_norm = apply_norm,
            }}) catch null;
            if (threads[ti] == null) {
                // Fallback inline if OS denies thread spawn
                workerFn(.{
                    .table = self,
                    .tokens = tokens,
                    .out_bf16 = out_bf16,
                    .start_tok = s,
                    .end_tok = e,
                    .apply_norm = apply_norm,
                });
            } else {
                spawned += 1;
            }
        }

        // Main thread processes chunk 0
        workerFn(.{
            .table = self,
            .tokens = tokens,
            .out_bf16 = out_bf16,
            .start_tok = 0,
            .end_tok = @min(chunk, t_len),
            .apply_norm = apply_norm,
        });

        for (threads) |maybe_t| {
            if (maybe_t) |th| th.join();
        }
    }

    /// Pack optional FP32 soft prompt `P [K, D]` followed by gathered token embeddings `[T, D]`
    /// directly into a contiguous BF16 staging buffer `[K + T, D]`.
    pub fn gatherWithSoftPromptToBf16(
        self: *const CpuEmbedTable,
        soft_prompt_f32: ?[]const f32,
        soft_k: usize,
        tokens: []const u32,
        out_bf16: []u16,
        apply_norm: bool,
        num_threads: usize,
    ) void {
        const d = self.hidden_size;
        var offset: usize = 0;
        if (soft_prompt_f32) |sp| {
            const count = soft_k * d;
            std.debug.assert(sp.len >= count and out_bf16.len >= count + tokens.len * d);
            var i: usize = 0;
            while (i + 8 <= count) : (i += 8) {
                const vf: Vec8f = sp[i..][0..8].*;
                out_bf16[i..][0..8].* = f32ToBf16Vec(vf);
            }
            while (i < count) : (i += 1) {
                out_bf16[i] = f32ToBf16(sp[i]);
            }
            offset = count;
        }
        self.gatherToBf16(tokens, out_bf16[offset..], apply_norm, num_threads);
    }

    /// CSPD-style initialization: sample `K` token embeddings uniformly from the vocabulary.
    pub fn initSoftPromptFromVocab(
        self: *const CpuEmbedTable,
        out_f32: []f32,
        k: usize,
        seed: u64,
        apply_norm: bool,
    ) void {
        const d = self.hidden_size;
        std.debug.assert(out_f32.len >= k * d);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..k) |idx| {
            const tok: u32 = @intCast(rng.uintLessThan(usize, self.vocab_size));
            self.gatherRowF32(tok, out_f32[idx * d .. (idx + 1) * d], apply_norm);
        }
    }

    /// ELM-style initialization: initialize `K` soft-prompt embeddings from the input question tokens
    /// (strided/wrapped across `tokens` if `tokens.len != K`, or zeros if `tokens` is empty).
    pub fn initSoftPromptFromTokens(
        self: *const CpuEmbedTable,
        tokens: []const u32,
        out_f32: []f32,
        k: usize,
        apply_norm: bool,
    ) void {
        const d = self.hidden_size;
        std.debug.assert(out_f32.len >= k * d);
        if (tokens.len == 0) {
            @memset(out_f32[0 .. k * d], 0.0);
            return;
        }
        for (0..k) |idx| {
            const src_idx = if (tokens.len >= k)
                (idx * tokens.len) / k
            else
                idx % tokens.len;
            self.gatherRowF32(tokens[src_idx], out_f32[idx * d .. (idx + 1) * d], apply_norm);
        }
    }

    /// Compute an L2-normalized mean input embedding retrieval key `[D]` using AVX2.
    pub fn computeMeanEmbeddingKey(
        self: *const CpuEmbedTable,
        tokens: []const u32,
        out_key_f32: []f32,
        apply_norm: bool,
        scratch_row_f32: []f32,
    ) void {
        const d = self.hidden_size;
        std.debug.assert(out_key_f32.len >= d and scratch_row_f32.len >= d);
        @memset(out_key_f32[0..d], 0.0);
        if (tokens.len == 0) return;

        for (tokens) |tok| {
            self.gatherRowF32(tok, scratch_row_f32[0..d], apply_norm);
            var i: usize = 0;
            while (i + 8 <= d) : (i += 8) {
                const acc: Vec8f = out_key_f32[i..][0..8].*;
                const row: Vec8f = scratch_row_f32[i..][0..8].*;
                out_key_f32[i..][0..8].* = acc + row;
            }
            while (i < d) : (i += 1) {
                out_key_f32[i] += scratch_row_f32[i];
            }
        }

        // L2-normalize (invariance to token count scaling)
        var norm_sq_vec: Vec8f = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            const v: Vec8f = out_key_f32[i..][0..8].*;
            norm_sq_vec += v * v;
        }
        var norm_sq: f32 = @reduce(.Add, norm_sq_vec);
        while (i < d) : (i += 1) {
            norm_sq += out_key_f32[i] * out_key_f32[i];
        }
        const norm = @sqrt(norm_sq);
        if (norm > 1e-12) {
            const inv: Vec8f = @splat(1.0 / norm);
            var j: usize = 0;
            while (j + 8 <= d) : (j += 8) {
                const v: Vec8f = out_key_f32[j..][0..8].*;
                out_key_f32[j..][0..8].* = v * inv;
            }
            while (j < d) : (j += 1) {
                out_key_f32[j] /= norm;
            }
        }
    }
};

/// Fast AVX2 cosine similarity between two FP32 vectors of length `dim`.
pub fn cosineSimilarityAvx2(a: []const f32, b: []const f32) f32 {
    const dim = @min(a.len, b.len);
    var dot_v: Vec8f = @splat(0.0);
    var na_v: Vec8f = @splat(0.0);
    var nb_v: Vec8f = @splat(0.0);

    var i: usize = 0;
    while (i + 8 <= dim) : (i += 8) {
        const va: Vec8f = a[i..][0..8].*;
        const vb: Vec8f = b[i..][0..8].*;
        dot_v += va * vb;
        na_v += va * va;
        nb_v += vb * vb;
    }
    var dot: f32 = @reduce(.Add, dot_v);
    var na: f32 = @reduce(.Add, na_v);
    var nb: f32 = @reduce(.Add, nb_v);
    while (i < dim) : (i += 1) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const denom = @sqrt(na * nb);
    return if (denom > 1e-12) dot / denom else 0.0;
}
