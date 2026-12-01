const std = @import("std");
const cpu_embed = @import("cpu_embed.zig");
const igpu_vulkan = @import("igpu_vulkan.zig");

const MAGIC: [8]u8 = "INKELM01".*;

pub const MemoryEntry = struct {
    id: []u8,
    num_tokens: u32,
    hidden_size: u32,
    /// `num_tokens * hidden_size` FP32 soft prompt parameters.
    prompt_data: []f32,
    /// `[hidden_size]` L2-normalized pooled input retrieval key.
    input_key: []f32,
    /// Optional per-layer pooled KV retrieval key `[kv_key_layers * hidden_size]`.
    kv_keys: ?[]f32 = null,
    kv_key_layers: u32 = 0,
    metadata: ?[]u8 = null,

    pub fn deinit(self: *MemoryEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.prompt_data);
        allocator.free(self.input_key);
        if (self.kv_keys) |kv| allocator.free(kv);
        if (self.metadata) |m| allocator.free(m);
    }
};

pub const RetrievalHit = struct {
    id: []const u8,
    score: f32,
    num_tokens: u32,
};

pub const ComposedSoftPrompt = struct {
    allocator: std.mem.Allocator,
    total_tokens: u32,
    hidden_size: u32,
    data: []f32,

    pub fn deinit(self: *ComposedSoftPrompt) void {
        self.allocator.free(self.data);
    }
};

/// ELM (arXiv:2606.17803) + CSPD (arXiv:2611.27376) Modular Soft-Prompt Memory Pool.
/// Stores `K x D` FP32 soft prompts + pooled retrieval keys in Tier-1 RAM and optionally persists
/// them to a Tier-2 SSD/NVMe directory. Supports fast AVX2 or Intel UHD 630 Vulkan iGPU cosine
/// Top-K retrieval (`retrieve`) and zero-training CSPD concatenation (`compose`).
pub const ElmMemoryPool = struct {
    allocator: std.mem.Allocator,
    hidden_size: u32,
    /// Optional Tier-2 SSD/NVMe directory for persistence.
    storage_dir: ?[]u8 = null,
    entries: std.ArrayList(MemoryEntry) = .empty,
    id_to_idx: std.StringHashMapUnmanaged(usize) = .{},
    /// Contiguous key matrix `[entries.len, hidden_size]` kept in sync for batch iGPU/AVX2 retrieval.
    keys_flat: std.ArrayList(f32) = .empty,
    igpu: ?*igpu_vulkan.IgpuVulkan = null,

    pub fn init(
        allocator: std.mem.Allocator,
        hidden_size: u32,
        storage_dir: ?[]const u8,
        igpu: ?*igpu_vulkan.IgpuVulkan,
    ) !ElmMemoryPool {
        var pool = ElmMemoryPool{
            .allocator = allocator,
            .hidden_size = hidden_size,
            .igpu = igpu,
        };
        if (storage_dir) |dir_path| {
            pool.storage_dir = try allocator.dupe(u8, dir_path);
            const io = std.Io.Threaded.global_single_threaded.io();
            std.Io.Dir.cwd().createDirPath(io, dir_path) catch {};
        }
        return pool;
    }

    pub fn deinit(self: *ElmMemoryPool) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.id_to_idx.deinit(self.allocator);
        self.keys_flat.deinit(self.allocator);
        if (self.storage_dir) |d| self.allocator.free(d);
    }

    pub fn count(self: *const ElmMemoryPool) usize {
        return self.entries.items.len;
    }

    pub fn get(self: *const ElmMemoryPool, id: []const u8) ?*const MemoryEntry {
        const idx = self.id_to_idx.get(id) orelse return null;
        return &self.entries.items[idx];
    }

    /// Store or update a soft-prompt memory in Tier-1 RAM and optionally flush to Tier-2 SSD/NVMe.
    pub fn put(
        self: *ElmMemoryPool,
        id: []const u8,
        num_tokens: u32,
        prompt_data: []const f32,
        input_key: []const f32,
        kv_keys: ?[]const f32,
        kv_key_layers: u32,
        metadata: ?[]const u8,
        persist_to_disk: bool,
    ) !void {
        const d: usize = self.hidden_size;
        if (prompt_data.len != @as(usize, num_tokens) * d) return error.InvalidPromptShape;
        if (input_key.len != d) return error.InvalidKeyShape;
        if (kv_keys) |kv| {
            if (kv.len != @as(usize, kv_key_layers) * d) return error.InvalidKvKeyShape;
        }

        const prompt_copy = try self.allocator.dupe(f32, prompt_data);
        errdefer self.allocator.free(prompt_copy);

        const key_copy = try self.allocator.dupe(f32, input_key);
        errdefer self.allocator.free(key_copy);
        normalizeInPlace(key_copy);

        const kv_copy: ?[]f32 = if (kv_keys) |kv| try self.allocator.dupe(f32, kv) else null;
        errdefer if (kv_copy) |kv| self.allocator.free(kv);

        const meta_copy: ?[]u8 = if (metadata) |m| try self.allocator.dupe(u8, m) else null;
        errdefer if (meta_copy) |m| self.allocator.free(m);

        if (self.id_to_idx.get(id)) |existing_idx| {
            const entry = &self.entries.items[existing_idx];
            self.allocator.free(entry.prompt_data);
            self.allocator.free(entry.input_key);
            if (entry.kv_keys) |old_kv| self.allocator.free(old_kv);
            if (entry.metadata) |old_m| self.allocator.free(old_m);

            entry.num_tokens = num_tokens;
            entry.prompt_data = prompt_copy;
            entry.input_key = key_copy;
            entry.kv_keys = kv_copy;
            entry.kv_key_layers = kv_key_layers;
            entry.metadata = meta_copy;

            @memcpy(self.keys_flat.items[existing_idx * d .. (existing_idx + 1) * d], key_copy);
            if (persist_to_disk) {
                try self.saveEntryToDisk(entry);
            }
        } else {
            const id_copy = try self.allocator.dupe(u8, id);
            errdefer self.allocator.free(id_copy);

            const new_idx = self.entries.items.len;
            try self.entries.append(self.allocator, .{
                .id = id_copy,
                .num_tokens = num_tokens,
                .hidden_size = self.hidden_size,
                .prompt_data = prompt_copy,
                .input_key = key_copy,
                .kv_keys = kv_copy,
                .kv_key_layers = kv_key_layers,
                .metadata = meta_copy,
            });
            try self.id_to_idx.put(self.allocator, id_copy, new_idx);
            try self.keys_flat.appendSlice(self.allocator, key_copy);

            if (persist_to_disk) {
                try self.saveEntryToDisk(&self.entries.items[new_idx]);
            }
        }
    }

    /// Top-K cosine similarity retrieval `Retrieve(M, q)` using Intel UHD 630 iGPU (if attached & available
    /// and batch size >= threshold) or AVX2 CPU. Caller owns the returned slice.
    pub fn retrieve(
        self: *const ElmMemoryPool,
        allocator: std.mem.Allocator,
        query_key: []const f32,
        top_k: usize,
        used_igpu_out: ?*bool,
    ) ![]RetrievalHit {
        if (used_igpu_out) |p| p.* = false;
        const n = self.entries.items.len;
        if (n == 0 or top_k == 0) return allocator.alloc(RetrievalHit, 0);
        const d: usize = self.hidden_size;
        if (query_key.len != d) return error.InvalidKeyShape;

        const scores = try allocator.alloc(f32, n);
        defer allocator.free(scores);

        var ran_igpu = false;
        if (self.igpu) |ig| {
            if (ig.available) {
                ran_igpu = ig.batchCosineSimilarity(query_key, self.keys_flat.items, n, d, scores);
            }
        }
        if (!ran_igpu) {
            for (0..n) |i| {
                scores[i] = cpu_embed.cosineSimilarityAvx2(query_key, self.keys_flat.items[i * d .. (i + 1) * d]);
            }
        }
        if (used_igpu_out) |p| p.* = ran_igpu;

        const indices = try allocator.alloc(usize, n);
        defer allocator.free(indices);
        for (0..n) |i| indices[i] = i;

        const SortCtx = struct { scores: []const f32 };
        std.mem.sort(usize, indices, SortCtx{ .scores = scores }, struct {
            fn gt(ctx: SortCtx, a: usize, b: usize) bool {
                return ctx.scores[a] > ctx.scores[b];
            }
        }.gt);

        const k = @min(top_k, n);
        const hits = try allocator.alloc(RetrievalHit, k);
        for (0..k) |i| {
            const idx = indices[i];
            hits[i] = .{
                .id = self.entries.items[idx].id,
                .score = scores[idx],
                .num_tokens = self.entries.items[idx].num_tokens,
            };
        }
        return hits;
    }

    /// Zero-training CSPD composition (arXiv:2611.27376): concatenates `[P_{id1}; P_{id2}; ...]` along
    /// the token dimension into a single `[sum(K_i), hidden_size]` FP32 soft prompt!
    pub fn compose(
        self: *const ElmMemoryPool,
        allocator: std.mem.Allocator,
        ids: []const []const u8,
    ) !ComposedSoftPrompt {
        const d: usize = self.hidden_size;
        var total_tokens: u32 = 0;
        for (ids) |id| {
            const entry = self.get(id) orelse return error.MemoryNotFound;
            total_tokens += entry.num_tokens;
        }

        const out = try allocator.alloc(f32, @as(usize, total_tokens) * d);
        var offset: usize = 0;
        for (ids) |id| {
            const entry = self.get(id).?;
            @memcpy(out[offset .. offset + entry.prompt_data.len], entry.prompt_data);
            offset += entry.prompt_data.len;
        }

        return .{
            .allocator = allocator,
            .total_tokens = total_tokens,
            .hidden_size = self.hidden_size,
            .data = out,
        };
    }

    /// Persist a single memory entry to `<storage_dir>/<id>.elm`.
    pub fn saveEntryToDisk(self: *const ElmMemoryPool, entry: *const MemoryEntry) !void {
        const dir_path = self.storage_dir orelse return;
        const filename = try std.fmt.allocPrint(self.allocator, "{s}/{s}.elm", .{ dir_path, entry.id });
        defer self.allocator.free(filename);

        const io = std.Io.Threaded.global_single_threaded.io();
        const file = try std.Io.Dir.cwd().createFile(io, filename, .{ .truncate = true });
        defer file.close(io);

        // Header: MAGIC(8) | num_tokens(u32) | hidden_size(u32) | kv_layers(u32) | id_len(u32) | meta_len(u32)
        var hdr: [28]u8 = undefined;
        @memcpy(hdr[0..8], &MAGIC);
        std.mem.writeInt(u32, hdr[8..12], entry.num_tokens, .little);
        std.mem.writeInt(u32, hdr[12..16], entry.hidden_size, .little);
        std.mem.writeInt(u32, hdr[16..20], entry.kv_key_layers, .little);
        std.mem.writeInt(u32, hdr[20..24], @intCast(entry.id.len), .little);
        const meta_len: u32 = if (entry.metadata) |m| @intCast(m.len) else 0;
        std.mem.writeInt(u32, hdr[24..28], meta_len, .little);

        var off: u64 = 0;
        try file.writePositionalAll(io, &hdr, off);
        off += hdr.len;
        try file.writePositionalAll(io, entry.id, off);
        off += entry.id.len;
        if (entry.metadata) |m| {
            try file.writePositionalAll(io, m, off);
            off += m.len;
        }
        const key_bytes = std.mem.sliceAsBytes(entry.input_key);
        try file.writePositionalAll(io, key_bytes, off);
        off += key_bytes.len;
        const prompt_bytes = std.mem.sliceAsBytes(entry.prompt_data);
        try file.writePositionalAll(io, prompt_bytes, off);
        off += prompt_bytes.len;
        if (entry.kv_keys) |kv| {
            const kv_bytes = std.mem.sliceAsBytes(kv);
            try file.writePositionalAll(io, kv_bytes, off);
        }
    }

    /// Load all `.elm` files from `storage_dir` into Tier-1 RAM.
    pub fn loadAllFromDisk(self: *ElmMemoryPool) !usize {
        const dir_path = self.storage_dir orelse return 0;
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return 0;
        defer dir.close(io);

        var loaded: usize = 0;
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".elm")) continue;
            const full_path = try std.fmt.allocPrint(self.allocator, "{s}/{s}", .{ dir_path, entry.name });
            defer self.allocator.free(full_path);

            const bytes = std.Io.Dir.cwd().readFileAlloc(io, full_path, self.allocator, .limited(256 * 1024 * 1024)) catch continue;
            defer self.allocator.free(bytes);
            if (bytes.len < 28 or !std.mem.eql(u8, bytes[0..8], &MAGIC)) continue;

            const num_tokens = std.mem.readInt(u32, bytes[8..12], .little);
            const hidden_size = std.mem.readInt(u32, bytes[12..16], .little);
            const kv_layers = std.mem.readInt(u32, bytes[16..20], .little);
            const id_len = std.mem.readInt(u32, bytes[20..24], .little);
            const meta_len = std.mem.readInt(u32, bytes[24..28], .little);
            if (hidden_size != self.hidden_size) continue;

            var pos: usize = 28;
            if (pos + id_len + meta_len > bytes.len) continue;
            const id_slice = bytes[pos .. pos + id_len];
            pos += id_len;
            const meta_slice: ?[]const u8 = if (meta_len > 0) bytes[pos .. pos + meta_len] else null;
            pos += meta_len;

            const key_bytes_len = @as(usize, hidden_size) * @sizeOf(f32);
            const prompt_bytes_len = @as(usize, num_tokens) * @as(usize, hidden_size) * @sizeOf(f32);
            const kv_bytes_len = @as(usize, kv_layers) * @as(usize, hidden_size) * @sizeOf(f32);
            if (pos + key_bytes_len + prompt_bytes_len + kv_bytes_len > bytes.len) continue;

            const key_f32 = try self.allocator.alloc(f32, hidden_size);
            defer self.allocator.free(key_f32);
            @memcpy(std.mem.sliceAsBytes(key_f32), bytes[pos .. pos + key_bytes_len]);
            pos += key_bytes_len;

            const prompt_f32 = try self.allocator.alloc(f32, @as(usize, num_tokens) * @as(usize, hidden_size));
            defer self.allocator.free(prompt_f32);
            @memcpy(std.mem.sliceAsBytes(prompt_f32), bytes[pos .. pos + prompt_bytes_len]);
            pos += prompt_bytes_len;

            var kv_f32: ?[]f32 = null;
            defer if (kv_f32) |kv| self.allocator.free(kv);
            if (kv_layers > 0) {
                const kv_buf = try self.allocator.alloc(f32, @as(usize, kv_layers) * @as(usize, hidden_size));
                @memcpy(std.mem.sliceAsBytes(kv_buf), bytes[pos .. pos + kv_bytes_len]);
                kv_f32 = kv_buf;
            }

            try self.put(id_slice, num_tokens, prompt_f32, key_f32, kv_f32, kv_layers, meta_slice, false);
            loaded += 1;
        }
        return loaded;
    }
};

fn normalizeInPlace(v: []f32) void {
    var sum_v: cpu_embed.Vec8f = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= v.len) : (i += 8) {
        const x: cpu_embed.Vec8f = v[i..][0..8].*;
        sum_v += x * x;
    }
    var sum: f32 = @reduce(.Add, sum_v);
    while (i < v.len) : (i += 1) sum += v[i] * v[i];
    const norm = @sqrt(sum);
    if (norm > 1e-12) {
        const inv: cpu_embed.Vec8f = @splat(1.0 / norm);
        var j: usize = 0;
        while (j + 8 <= v.len) : (j += 8) {
            const x: cpu_embed.Vec8f = v[j..][0..8].*;
            v[j..][0..8].* = x * inv;
        }
        while (j < v.len) : (j += 1) v[j] /= norm;
    }
}
