const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("model");

pub const SpecialTok = struct {
    text: []u8,
    id: u32,
};

const MergeVal = struct {
    rank: u32,
    merged_id: u32,
};

/// Native Zig ByteLevel BPE Tokenizer loading HuggingFace `tokenizer.json` directly
/// (with zero Python dependencies), plus a deterministic ASCII fallback for `--synthetic-test`.
pub const Tokenizer = struct {
    allocator: Allocator,
    vocab_size: usize,
    is_synthetic: bool = false,
    /// Raw decoded UTF-8/byte string per token ID (empty for special/unused IDs).
    id_to_bytes: [][]u8,
    /// Special tokens sorted longest-first for greedy matching before BPE.
    specials: []SpecialTok,
    special_by_id: std.AutoHashMapUnmanaged(u32, []const u8) = .empty,
    /// GPT-2 ByteLevel-encoded piece -> token ID.
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    /// `(id_a << 32) | id_b -> (rank, merged_id)` for allocation-free integer BPE merges.
    merges: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty,
    /// Single-byte token IDs (`byte 0..255 -> token id`).
    byte_to_id: [256]u32 = @splat(0),
    /// First-byte token buckets (`byte 0..255 -> []token_id`) for fast grammar logit masking.
    byte_buckets: [256][]u32 = undefined,

    // Cached Inkling-2 special token IDs (null if absent in vocab)
    id_endoftext: ?u32 = null,
    id_message_user: ?u32 = null,
    id_message_model: ?u32 = null,
    id_message_system: ?u32 = null,
    id_message_tool: ?u32 = null,
    id_content_text: ?u32 = null,
    id_content_thinking: ?u32 = null,
    id_content_xml: ?u32 = null,
    id_content_invoke_tool_json: ?u32 = null,
    id_end_message: ?u32 = null,
    id_model_end_sampling: ?u32 = null,

    pub fn deinit(self: *Tokenizer) void {
        for (self.id_to_bytes) |s| {
            if (s.len > 0) self.allocator.free(s);
        }
        self.allocator.free(self.id_to_bytes);

        for (self.specials) |sp| self.allocator.free(sp.text);
        self.allocator.free(self.specials);
        self.special_by_id.deinit(self.allocator);

        var pit = self.piece_to_id.keyIterator();
        while (pit.next()) |k| self.allocator.free(k.*);
        self.piece_to_id.deinit(self.allocator);

        self.merges.deinit(self.allocator);
        for (&self.byte_buckets) |b| {
            if (b.len > 0) self.allocator.free(b);
        }
    }

    /// Build a lightweight ASCII byte tokenizer for `--synthetic-test` and unit tests.
    pub fn initSynthetic(allocator: Allocator, vocab_size_in: usize) !Tokenizer {
        const vocab_size = @max(vocab_size_in, 256);
        const id_to_bytes = try allocator.alloc([]u8, vocab_size);
        @memset(id_to_bytes, &.{});

        var tok = Tokenizer{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .is_synthetic = true,
            .id_to_bytes = id_to_bytes,
            .specials = &.{},
        };
        for (&tok.byte_buckets) |*b| b.* = &.{};
        errdefer tok.deinit();

        for (0..128) |b| {
            const s = try allocator.alloc(u8, 1);
            s[0] = @intCast(b);
            tok.id_to_bytes[b] = s;
            tok.byte_to_id[b] = @intCast(b);
        }
        for (128..256) |b| {
            tok.byte_to_id[b] = @intCast(b % 128);
        }

        const spec_defs = [_]struct { name: []const u8, off: u32 }{
            .{ .name = "<|content_model_end_sampling|>", .off = 1 },
            .{ .name = "<|content_invoke_tool_json|>", .off = 2 },
            .{ .name = "<|content_thinking|>", .off = 3 },
            .{ .name = "<|message_system|>", .off = 4 },
            .{ .name = "<|message_model|>", .off = 5 },
            .{ .name = "<|message_user|>", .off = 6 },
            .{ .name = "<|message_tool|>", .off = 7 },
            .{ .name = "<|content_text|>", .off = 8 },
            .{ .name = "<|content_xml|>", .off = 9 },
            .{ .name = "<|end_message|>", .off = 10 },
            .{ .name = "<|endoftext|>", .off = 11 },
        };
        var specs = try allocator.alloc(SpecialTok, spec_defs.len);
        var built: usize = 0;
        errdefer {
            for (specs[0..built]) |sp| allocator.free(sp.text);
            allocator.free(specs);
        }
        for (spec_defs, 0..) |sd, i| {
            const id: u32 = @intCast(vocab_size - sd.off);
            const dup = try allocator.dupe(u8, sd.name);
            specs[i] = .{ .text = dup, .id = id };
            built += 1;
            try tok.special_by_id.put(allocator, id, dup);
        }
        tok.specials = specs;
        tok.cacheSpecialIds();
        try tok.buildByteBuckets();
        return tok;
    }

    /// Load a HuggingFace `tokenizer.json` from `model_dir/tokenizer.json`.
    pub fn loadFromModelDir(allocator: Allocator, io: std.Io, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(path);

        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(256 * 1024 * 1024));
        defer allocator.free(raw);

        var parse_arena = std.heap.ArenaAllocator.init(allocator);
        defer parse_arena.deinit();
        const pa = parse_arena.allocator();

        const parsed = try std.json.parseFromSlice(std.json.Value, pa, raw, .{});
        if (parsed.value != .object) return error.InvalidTokenizerJson;
        const root = parsed.value.object;
        const model_val = root.get("model") orelse return error.InvalidTokenizerJson;
        if (model_val != .object) return error.InvalidTokenizerJson;
        const vocab_val = model_val.object.get("vocab") orelse return error.InvalidTokenizerJson;
        if (vocab_val != .object) return error.InvalidTokenizerJson;

        // Determine max token ID across vocab and added_tokens
        var max_id: usize = 0;
        {
            var vit = vocab_val.object.iterator();
            while (vit.next()) |e| {
                if (e.value_ptr.* == .integer and e.value_ptr.integer >= 0) {
                    const id: usize = @intCast(e.value_ptr.integer);
                    if (id > max_id) max_id = id;
                }
            }
            if (root.get("added_tokens")) |at| {
                if (at == .array) {
                    for (at.array.items) |item| {
                        if (item == .object) {
                            if (item.object.get("id")) |idv| {
                                if (idv == .integer and idv.integer >= 0) {
                                    const id: usize = @intCast(idv.integer);
                                    if (id > max_id) max_id = id;
                                }
                            }
                        }
                    }
                }
            }
        }

        const vocab_size = max_id + 1;
        const id_to_bytes = try allocator.alloc([]u8, vocab_size);
        @memset(id_to_bytes, &.{});

        var tok = Tokenizer{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .is_synthetic = false,
            .id_to_bytes = id_to_bytes,
            .specials = &.{},
        };
        for (&tok.byte_buckets) |*b| b.* = &.{};
        errdefer tok.deinit();

        const u2b = comptime buildUnicodeToByte();
        const b2u = comptime buildByteToUnicode();

        try tok.piece_to_id.ensureTotalCapacity(allocator, @intCast(vocab_val.object.count() + 64));
        var vit = vocab_val.object.iterator();
        while (vit.next()) |e| {
            if (e.value_ptr.* != .integer or e.value_ptr.integer < 0) continue;
            const id: u32 = @intCast(e.value_ptr.integer);
            const piece = e.key_ptr.*;
            const piece_dup = try allocator.dupe(u8, piece);
            errdefer allocator.free(piece_dup);
            try tok.piece_to_id.put(allocator, piece_dup, id);

            // Decode GPT-2 ByteLevel UTF-8 piece -> raw bytes
            const decoded = try decodeByteLevelPiece(allocator, piece, &u2b);
            if (tok.id_to_bytes[id].len > 0) allocator.free(tok.id_to_bytes[id]);
            tok.id_to_bytes[id] = decoded;
        }

        // Cache single-byte token IDs
        for (0..256) |b| {
            var utf8_buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(b2u[b], &utf8_buf) catch 0;
            if (n > 0) {
                if (tok.piece_to_id.get(utf8_buf[0..n])) |tid| {
                    tok.byte_to_id[b] = tid;
                }
            }
        }

        // Load BPE merges into `(id_a << 32) | id_b -> (rank, merged_id)`
        if (model_val.object.get("merges")) |mv| {
            if (mv == .array) {
                try tok.merges.ensureTotalCapacity(allocator, @intCast(mv.array.items.len));
                var concat_buf: std.ArrayList(u8) = .empty;
                defer concat_buf.deinit(allocator);

                for (mv.array.items, 0..) |m_item, rank| {
                    var a_str: []const u8 = "";
                    var b_str: []const u8 = "";
                    if (m_item == .array and m_item.array.items.len == 2) {
                        if (m_item.array.items[0] == .string and m_item.array.items[1] == .string) {
                            a_str = m_item.array.items[0].string;
                            b_str = m_item.array.items[1].string;
                        }
                    } else if (m_item == .string) {
                        if (std.mem.indexOfScalar(u8, m_item.string, ' ')) |sp| {
                            a_str = m_item.string[0..sp];
                            b_str = m_item.string[sp + 1 ..];
                        }
                    }
                    if (a_str.len == 0 or b_str.len == 0) continue;
                    const id_a = tok.piece_to_id.get(a_str) orelse continue;
                    const id_b = tok.piece_to_id.get(b_str) orelse continue;

                    concat_buf.clearRetainingCapacity();
                    try concat_buf.appendSlice(allocator, a_str);
                    try concat_buf.appendSlice(allocator, b_str);
                    const merged_id = tok.piece_to_id.get(concat_buf.items) orelse continue;

                    const key: u64 = (@as(u64, id_a) << 32) | @as(u64, id_b);
                    if (!tok.merges.contains(key)) {
                        try tok.merges.put(allocator, key, .{
                            .rank = @intCast(rank),
                            .merged_id = merged_id,
                        });
                    }
                }
            }
        }

        // Load added/special tokens (sorted longest-first for greedy splitting)
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                var sp_list: std.ArrayList(SpecialTok) = .empty;
                errdefer {
                    for (sp_list.items) |sp| allocator.free(sp.text);
                    sp_list.deinit(allocator);
                }
                for (at.array.items) |item| {
                    if (item != .object) continue;
                    const idv = item.object.get("id") orelse continue;
                    const cv = item.object.get("content") orelse continue;
                    if (idv != .integer or idv.integer < 0 or cv != .string or cv.string.len == 0) continue;
                    const id: u32 = @intCast(idv.integer);
                    const dup = try allocator.dupe(u8, cv.string);
                    try sp_list.append(allocator, .{ .text = dup, .id = id });
                    try tok.special_by_id.put(allocator, id, dup);
                }
                std.mem.sort(SpecialTok, sp_list.items, {}, struct {
                    fn lessThan(_: void, a: SpecialTok, b: SpecialTok) bool {
                        return a.text.len > b.text.len;
                    }
                }.lessThan);
                tok.specials = try sp_list.toOwnedSlice(allocator);
            }
        }

        tok.cacheSpecialIds();
        try tok.buildByteBuckets();
        return tok;
    }

    fn cacheSpecialIds(self: *Tokenizer) void {
        for (self.specials) |sp| {
            if (std.mem.eql(u8, sp.text, "<|endoftext|>")) self.id_endoftext = sp.id;
            if (std.mem.eql(u8, sp.text, "<|message_user|>")) self.id_message_user = sp.id;
            if (std.mem.eql(u8, sp.text, "<|message_model|>")) self.id_message_model = sp.id;
            if (std.mem.eql(u8, sp.text, "<|message_system|>")) self.id_message_system = sp.id;
            if (std.mem.eql(u8, sp.text, "<|message_tool|>")) self.id_message_tool = sp.id;
            if (std.mem.eql(u8, sp.text, "<|content_text|>")) self.id_content_text = sp.id;
            if (std.mem.eql(u8, sp.text, "<|content_thinking|>")) self.id_content_thinking = sp.id;
            if (std.mem.eql(u8, sp.text, "<|content_xml|>")) self.id_content_xml = sp.id;
            if (std.mem.eql(u8, sp.text, "<|content_invoke_tool_json|>")) self.id_content_invoke_tool_json = sp.id;
            if (std.mem.eql(u8, sp.text, "<|end_message|>")) self.id_end_message = sp.id;
            if (std.mem.eql(u8, sp.text, "<|content_model_end_sampling|>")) self.id_model_end_sampling = sp.id;
        }
    }

    fn buildByteBuckets(self: *Tokenizer) !void {
        var counts: [256]usize = @splat(0);
        for (self.id_to_bytes, 0..) |bytes, tid| {
            if (bytes.len == 0 or self.special_by_id.contains(@intCast(tid))) continue;
            counts[bytes[0]] += 1;
        }
        var cursors: [256]usize = @splat(0);
        for (0..256) |b| {
            if (counts[b] > 0) {
                self.byte_buckets[b] = try self.allocator.alloc(u32, counts[b]);
            }
        }
        for (self.id_to_bytes, 0..) |bytes, tid| {
            if (bytes.len == 0 or self.special_by_id.contains(@intCast(tid))) continue;
            const fb = bytes[0];
            self.byte_buckets[fb][cursors[fb]] = @intCast(tid);
            cursors[fb] += 1;
        }
    }

    /// Returns a `model.VocabView` for fast grammar-constrained logit masking.
    pub fn vocabView(
        self: *const Tokenizer,
        stop_token_ids: []const u32,
        trigger_token_id: ?u32,
    ) model.VocabView {
        return .{
            .ctx = self,
            .vocab_size = self.vocab_size,
            .tokenBytesFn = vocabTokenBytes,
            .byteBucketFn = vocabByteBucket,
            .stop_token_ids = stop_token_ids,
            .trigger_token_id = trigger_token_id,
        };
    }

    fn vocabTokenBytes(ctx: *const anyopaque, id: u32) ?[]const u8 {
        const self: *const Tokenizer = @ptrCast(@alignCast(ctx));
        if (id >= self.id_to_bytes.len) return null;
        if (self.special_by_id.contains(id)) return null;
        const s = self.id_to_bytes[id];
        return if (s.len > 0) s else null;
    }

    fn vocabByteBucket(ctx: *const anyopaque, first_byte: u8) []const u32 {
        const self: *const Tokenizer = @ptrCast(@alignCast(ctx));
        return self.byte_buckets[first_byte];
    }

    /// Encode UTF-8 text (including Inkling special tokens like `<|message_user|>`) into token IDs.
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, text.len / 3 + 16);

        var pos: usize = 0;
        var seg_start: usize = 0;

        // First split on special tokens (`<|...|>`), greedy longest-first using SIMD memchr scan
        while (pos < text.len) {
            const tag_pos = std.mem.indexOfPos(u8, text, pos, "<|") orelse break;
            var matched: ?SpecialTok = null;
            for (self.specials) |sp| {
                if (tag_pos + sp.text.len <= text.len and std.mem.eql(u8, text[tag_pos .. tag_pos + sp.text.len], sp.text)) {
                    matched = sp;
                    break;
                }
            }
            if (matched) |sp| {
                if (tag_pos > seg_start) {
                    try self.encodePlainSegment(allocator, text[seg_start..tag_pos], &out);
                }
                try out.append(allocator, sp.id);
                pos = tag_pos + sp.text.len;
                seg_start = pos;
            } else {
                pos = tag_pos + 2;
            }
        }
        if (seg_start < text.len) {
            try self.encodePlainSegment(allocator, text[seg_start..], &out);
        }
        return try out.toOwnedSlice(allocator);
    }

    fn encodePlainSegment(self: *const Tokenizer, allocator: Allocator, seg: []const u8, out: *std.ArrayList(u32)) !void {
        if (self.is_synthetic) {
            try out.ensureUnusedCapacity(allocator, seg.len);
            for (seg) |b| out.appendAssumeCapacity(self.byte_to_id[b]);
            return;
        }

        // Pre-tokenize segment into GPT-4 / Inkling BPE chunks
        var i: usize = 0;
        var ids_buf: std.ArrayList(u32) = .empty;
        defer ids_buf.deinit(allocator);
        var stack_ids: [64]u32 = undefined;
        var stack_ranks: [64]u32 = undefined;
        var stack_merged: [64]u32 = undefined;
        const NO_MERGE: u32 = std.math.maxInt(u32);

        while (i < seg.len) {
            const chunk_end = nextPretokChunkEnd(seg, i);
            const chunk = seg[i..chunk_end];
            i = chunk_end;

            if (chunk.len == 1) {
                try out.append(allocator, self.byte_to_id[chunk[0]]);
                continue;
            }

            if (chunk.len <= stack_ids.len) {
                for (chunk, 0..) |b, ci| stack_ids[ci] = self.byte_to_id[b];
                var n = chunk.len;
                // Incremental O(n) exact BPE pair-rank cache (at most 2 hash lookups per merge instead of n-1!)
                for (0..n - 1) |j| {
                    const key: u64 = (@as(u64, stack_ids[j]) << 32) | @as(u64, stack_ids[j + 1]);
                    if (self.merges.get(key)) |mv| {
                        stack_ranks[j] = mv.rank;
                        stack_merged[j] = mv.merged_id;
                    } else {
                        stack_ranks[j] = NO_MERGE;
                    }
                }
                while (n >= 2) {
                    var best_rank: u32 = NO_MERGE;
                    var best_pos: usize = 0;
                    for (0..n - 1) |j| {
                        const r = stack_ranks[j];
                        if (r < best_rank) {
                            best_rank = r;
                            best_pos = j;
                        }
                    }
                    if (best_rank == NO_MERGE) break;

                    stack_ids[best_pos] = stack_merged[best_pos];
                    if (best_pos + 2 < n) {
                        std.mem.copyForwards(u32, stack_ids[best_pos + 1 .. n - 1], stack_ids[best_pos + 2 .. n]);
                    }
                    if (best_pos + 2 < n - 1) {
                        std.mem.copyForwards(u32, stack_ranks[best_pos + 1 .. n - 2], stack_ranks[best_pos + 2 .. n - 1]);
                        std.mem.copyForwards(u32, stack_merged[best_pos + 1 .. n - 2], stack_merged[best_pos + 2 .. n - 1]);
                    }
                    n -= 1;

                    if (best_pos > 0) {
                        const k_l: u64 = (@as(u64, stack_ids[best_pos - 1]) << 32) | @as(u64, stack_ids[best_pos]);
                        if (self.merges.get(k_l)) |mv| {
                            stack_ranks[best_pos - 1] = mv.rank;
                            stack_merged[best_pos - 1] = mv.merged_id;
                        } else {
                            stack_ranks[best_pos - 1] = NO_MERGE;
                        }
                    }
                    if (best_pos + 1 < n) {
                        const k_r: u64 = (@as(u64, stack_ids[best_pos]) << 32) | @as(u64, stack_ids[best_pos + 1]);
                        if (self.merges.get(k_r)) |mv| {
                            stack_ranks[best_pos] = mv.rank;
                            stack_merged[best_pos] = mv.merged_id;
                        } else {
                            stack_ranks[best_pos] = NO_MERGE;
                        }
                    }
                }
                try out.appendSlice(allocator, stack_ids[0..n]);
                continue;
            }

            ids_buf.clearRetainingCapacity();
            try ids_buf.ensureUnusedCapacity(allocator, chunk.len);
            for (chunk) |b| ids_buf.appendAssumeCapacity(self.byte_to_id[b]);
            const slice = ids_buf.items;

            var n = slice.len;
            while (n >= 2) {
                var best_rank: u32 = NO_MERGE;
                var best_pos: usize = 0;
                var best_merged: u32 = 0;
                var j: usize = 0;
                while (j + 1 < n) : (j += 1) {
                    const key: u64 = (@as(u64, slice[j]) << 32) | @as(u64, slice[j + 1]);
                    if (self.merges.get(key)) |mv| {
                        if (mv.rank < best_rank) {
                            best_rank = mv.rank;
                            best_pos = j;
                            best_merged = mv.merged_id;
                        }
                    }
                }
                if (best_rank == NO_MERGE) break;

                slice[best_pos] = best_merged;
                if (best_pos + 2 < n) {
                    std.mem.copyForwards(u32, slice[best_pos + 1 .. n - 1], slice[best_pos + 2 .. n]);
                }
                n -= 1;
            }

            try out.appendSlice(allocator, slice[0..n]);
        }
    }

    /// Decode a slice of token IDs back into UTF-8 text.
    pub fn decode(self: *const Tokenizer, allocator: Allocator, tokens: []const u32, skip_special_tokens: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, tokens.len * 4);

        for (tokens) |tid| {
            if (self.special_by_id.get(tid)) |sp_txt| {
                if (!skip_special_tokens) try out.appendSlice(allocator, sp_txt);
                continue;
            }
            if (tid < self.id_to_bytes.len) {
                try out.appendSlice(allocator, self.id_to_bytes[tid]);
            }
        }
        return try out.toOwnedSlice(allocator);
    }
};

/// Fast native pre-tokenizer matching Inkling / cl100k / o200k regex splits:
/// - optional single non-alnum prefix + ASCII/UTF-8 letters (+ English contractions `'s|'t|'re|'ve|'m|'ll|'d`)
/// - 1..3 digits
/// - optional space + punctuation + trailing newlines/slashes
/// - whitespace / newline runs
fn nextPretokChunkEnd(s: []const u8, start: usize) usize {
    const n = s.len;
    if (start >= n) return n;
    const c0 = s[start];

    // 1. Newlines (with optional leading spaces handled below)
    if (c0 == '\r' or c0 == '\n') {
        var j = start + 1;
        while (j < n and (s[j] == '\r' or s[j] == '\n')) : (j += 1) {}
        return j;
    }

    // 2. Digits (1..3)
    if (c0 >= '0' and c0 <= '9') {
        var j = start + 1;
        while (j < n and j < start + 3 and s[j] >= '0' and s[j] <= '9') : (j += 1) {}
        return j;
    }

    // 3. Whitespace: check if `\s*[\r\n]+`, or single space before word/punct, or trailing spaces
    if (c0 == ' ' or c0 == '\t') {
        // Check if single space followed by a letter -> include with word
        if (c0 == ' ' and start + 1 < n and isWordLead(s[start + 1])) {
            return scanWordWithContraction(s, start + 1);
        }
        // Check if single space followed by non-space non-alnum punctuation
        if (c0 == ' ' and start + 1 < n and !isSpace(s[start + 1]) and !isWordLead(s[start + 1]) and !(s[start + 1] >= '0' and s[start + 1] <= '9')) {
            return scanPunct(s, start + 1);
        }
        var j = start + 1;
        while (j < n and (s[j] == ' ' or s[j] == '\t')) : (j += 1) {}
        if (j < n and (s[j] == '\r' or s[j] == '\n')) {
            while (j < n and (s[j] == '\r' or s[j] == '\n')) : (j += 1) {}
            return j;
        }
        // `\s+(?!\S)` leaves the final space attached to the next token when followed by non-space
        if (j > start + 1 and j < n and s[j] != ' ' and s[j] != '\t') {
            return j - 1;
        }
        return j;
    }

    // 4. Letters (ASCII or UTF-8 multibyte >= 0x80)
    if (isWordLead(c0)) {
        return scanWordWithContraction(s, start);
    }

    // 5. Non-space, non-alnum prefix followed by letters (e.g. `(` + `word`? Wait: regex is `[^\r\n\p{L}\p{N}]?[\p{L}]+`!)
    // Actually in o200k/Inkling regex, punctuation before a word like `.foo` or `"hello` attaches 1 char if followed by letters,
    // EXCEPT let's match standard behavior: check if `start + 1 < n and isWordLead(s[start + 1])`!
    if (start + 1 < n and isWordLead(s[start + 1])) {
        return scanWordWithContraction(s, start + 1);
    }

    // 6. Punctuation run + trailing `/`, `\r`, `\n`
    return scanPunct(s, start);
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isWordLead(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c >= 0x80;
}

fn scanWordWithContraction(s: []const u8, letter_start: usize) usize {
    const n = s.len;
    var j = letter_start;
    while (j < n and isWordLead(s[j])) : (j += 1) {}
    // Check English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
    if (j + 1 < n and s[j] == '\'') {
        const c1 = std.ascii.toLower(s[j + 1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return j + 2;
        }
        if (j + 2 < n) {
            const c2 = std.ascii.toLower(s[j + 2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                return j + 3;
            }
        }
    }
    return j;
}

fn scanPunct(s: []const u8, start: usize) usize {
    const n = s.len;
    var j = start;
    while (j < n and !isSpace(s[j]) and !isWordLead(s[j]) and !(s[j] >= '0' and s[j] <= '9')) : (j += 1) {}
    while (j < n and (s[j] == '\r' or s[j] == '\n' or s[j] == '/')) : (j += 1) {}
    return if (j > start) j else start + 1;
}

fn buildByteToUnicode() [256]u21 {
    @setEvalBranchQuota(4000);
    var table: [256]u21 = @splat(0);
    var mapped: [256]bool = @splat(false);
    for (33..127) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    for (161..173) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    for (174..256) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    var n: u21 = 0;
    for (0..256) |b| {
        if (!mapped[b]) {
            table[b] = 256 + n;
            n += 1;
        }
    }
    return table;
}

fn buildUnicodeToByte() [324]i16 {
    const b2u = buildByteToUnicode();
    var rev: [324]i16 = @splat(-1);
    for (0..256) |b| {
        const cp = b2u[b];
        if (cp < rev.len) rev[cp] = @intCast(b);
    }
    return rev;
}

fn decodeByteLevelPiece(allocator: Allocator, piece: []const u8, u2b: *const [324]i16) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < piece.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
            try out.append(allocator, piece[i]);
            i += 1;
            continue;
        };
        if (i + seq_len > piece.len) {
            try out.append(allocator, piece[i]);
            i += 1;
            continue;
        }
        const cp = std.unicode.utf8Decode(piece[i .. i + seq_len]) catch {
            try out.append(allocator, piece[i]);
            i += 1;
            continue;
        };
        if (cp < u2b.len and u2b[cp] >= 0) {
            try out.append(allocator, @intCast(u2b[cp]));
        } else {
            try out.appendSlice(allocator, piece[i .. i + seq_len]);
        }
        i += seq_len;
    }
    return try out.toOwnedSlice(allocator);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "synthetic tokenizer round-trips text and Inkling special tokens" {
    const alloc = std.testing.allocator;
    var tok = try Tokenizer.initSynthetic(alloc, 256);
    defer tok.deinit();

    const text = "<|message_user|><|content_text|>Hello world!<|end_message|><|content_model_end_sampling|>";
    const ids = try tok.encode(alloc, text);
    defer alloc.free(ids);

    try std.testing.expectEqual(tok.id_message_user.?, ids[0]);
    try std.testing.expectEqual(tok.id_content_text.?, ids[1]);
    try std.testing.expectEqual(tok.id_model_end_sampling.?, ids[ids.len - 1]);

    const dec_keep = try tok.decode(alloc, ids, false);
    defer alloc.free(dec_keep);
    try std.testing.expectEqualStrings(text, dec_keep);

    const dec_skip = try tok.decode(alloc, ids, true);
    defer alloc.free(dec_skip);
    try std.testing.expectEqualStrings("Hello world!", dec_skip);
}
