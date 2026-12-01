const std = @import("std");

pub const MAX_NDIM: usize = 6;

pub const DType = enum {
    F64,
    F32,
    F16,
    BF16,
    F8_E4M3,
    F8_E5M2,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BOOL,

    pub fn fromString(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "BF16")) return .BF16;
        if (std.mem.eql(u8, s, "F32")) return .F32;
        if (std.mem.eql(u8, s, "F16")) return .F16;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .F8_E4M3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .F8_E5M2;
        if (std.mem.eql(u8, s, "U8")) return .U8;
        if (std.mem.eql(u8, s, "I8")) return .I8;
        if (std.mem.eql(u8, s, "U16")) return .U16;
        if (std.mem.eql(u8, s, "I16")) return .I16;
        if (std.mem.eql(u8, s, "U32")) return .U32;
        if (std.mem.eql(u8, s, "I32")) return .I32;
        if (std.mem.eql(u8, s, "U64")) return .U64;
        if (std.mem.eql(u8, s, "I64")) return .I64;
        if (std.mem.eql(u8, s, "F64")) return .F64;
        if (std.mem.eql(u8, s, "BOOL")) return .BOOL;
        return error.UnsupportedDType;
    }

    pub fn toString(self: DType) []const u8 {
        return switch (self) {
            .F64 => "F64",
            .F32 => "F32",
            .F16 => "F16",
            .BF16 => "BF16",
            .F8_E4M3 => "F8_E4M3",
            .F8_E5M2 => "F8_E5M2",
            .I64 => "I64",
            .I32 => "I32",
            .I16 => "I16",
            .I8 => "I8",
            .U64 => "U64",
            .U32 => "U32",
            .U16 => "U16",
            .U8 => "U8",
            .BOOL => "BOOL",
        };
    }

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .F64, .I64, .U64 => 8,
            .F32, .I32, .U32 => 4,
            .F16, .BF16, .I16, .U16 => 2,
            .F8_E4M3, .F8_E5M2, .I8, .U8, .BOOL => 1,
        };
    }
};

pub const TensorPlacement = enum {
    /// Kept in Host DDR4 RAM (e.g. `model.llm.embed.weight`, ~926 MiB).
    cpu_ram,
    /// Streamed directly into RX 7900 XTX VRAM (BF16/FP32/NVFP4/MXFP8 weights & scales).
    gpu_vram,
    /// Skipped by text-only training/inference engine (vision tower, MTP heads).
    skip,
};

pub fn classifyTensorPlacement(name: []const u8) TensorPlacement {
    if (std.mem.eql(u8, name, "model.llm.embed.weight") or
        std.mem.eql(u8, name, "model.language_model.embed_tokens.weight") or
        std.mem.eql(u8, name, "model.embed_tokens.weight"))
    {
        return .cpu_ram;
    }
    if (std.mem.startsWith(u8, name, "model.visual.") or
        std.mem.startsWith(u8, name, "vision_tower.") or
        std.mem.startsWith(u8, name, "mtp."))
    {
        return .skip;
    }
    return .gpu_vram;
}

pub const TensorMeta = struct {
    name: []const u8,
    dtype: DType,
    shape: [MAX_NDIM]usize = @splat(0),
    ndim: u8 = 0,
    data_start: usize,
    data_end: usize,
    shard_idx: u32 = 0,

    pub fn shapeSlice(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn byteLen(self: *const TensorMeta) usize {
        return self.data_end - self.data_start;
    }

    pub fn numElements(self: *const TensorMeta) usize {
        if (self.ndim == 0) return 1;
        var prod: usize = 1;
        for (self.shape[0..self.ndim]) |d| prod *= d;
        return prod;
    }
};

pub const TensorView = struct {
    meta: TensorMeta,
    bytes: []const u8,

    pub fn asSlice(self: TensorView, comptime T: type) []const T {
        const ptr: [*]const T = @ptrCast(@alignCast(self.bytes.ptr));
        return ptr[0 .. self.bytes.len / @sizeOf(T)];
    }
};

/// Zero-copy `mmap`-backed reader for a single `.safetensors` file.
pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    data_base: usize,
    tensors: std.StringHashMapUnmanaged(TensorMeta) = .{},
    /// Keeps owned key strings alive until `deinit`.
    owned_names: std.ArrayList([]u8) = .empty,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const io = std.Io.Threaded.global_single_threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
        defer file.close(io);

        const file_len: usize = @intCast(try file.length(io));
        if (file_len < 8) return error.InvalidSafetensorsFile;

        const mapped = try std.posix.mmap(
            null,
            file_len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        const header_len: usize = @intCast(std.mem.readInt(u64, mapped[0..8], .little));
        if (header_len == 0 or 8 + header_len > file_len) {
            return error.InvalidSafetensorsHeader;
        }
        const data_base = 8 + header_len;
        const header_json = mapped[8..data_base];

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;

        var self = SafetensorsFile{
            .allocator = allocator,
            .mapped = mapped,
            .data_base = data_base,
        };
        errdefer self.deinit();

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) continue;
            const obj = entry.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse return error.MissingDType;
            if (dtype_val != .string) return error.InvalidDType;
            const dtype = try DType.fromString(dtype_val.string);

            const shape_val = obj.get("shape") orelse return error.MissingShape;
            if (shape_val != .array) return error.InvalidShape;
            if (shape_val.array.items.len > MAX_NDIM) return error.ShapeTooManyDims;

            var shape: [MAX_NDIM]usize = @splat(0);
            for (shape_val.array.items, 0..) |dim_val, idx| {
                if (dim_val != .integer or dim_val.integer < 0) return error.InvalidShape;
                shape[idx] = @intCast(dim_val.integer);
            }

            const offsets_val = obj.get("data_offsets") orelse return error.MissingOffsets;
            if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidOffsets;
            const start_i = offsets_val.array.items[0];
            const end_i = offsets_val.array.items[1];
            if (start_i != .integer or end_i != .integer or start_i.integer < 0 or end_i.integer < start_i.integer) {
                return error.InvalidOffsets;
            }
            const data_start: usize = @intCast(start_i.integer);
            const data_end: usize = @intCast(end_i.integer);
            if (data_base + data_end > file_len) return error.TensorOutOfBounds;

            const name_copy = try allocator.dupe(u8, name);
            try self.owned_names.append(allocator, name_copy);

            try self.tensors.put(allocator, name_copy, .{
                .name = name_copy,
                .dtype = dtype,
                .shape = shape,
                .ndim = @intCast(shape_val.array.items.len),
                .data_start = data_start,
                .data_end = data_end,
                .shard_idx = 0,
            });
        }

        return self;
    }

    pub fn deinit(self: *SafetensorsFile) void {
        for (self.owned_names.items) |n| self.allocator.free(n);
        self.owned_names.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        std.posix.munmap(self.mapped);
    }

    pub fn count(self: *const SafetensorsFile) usize {
        return self.tensors.count();
    }

    pub fn get(self: *const SafetensorsFile, name: []const u8) ?TensorView {
        const meta = self.tensors.get(name) orelse return null;
        return .{
            .meta = meta,
            .bytes = self.mapped[self.data_base + meta.data_start .. self.data_base + meta.data_end],
        };
    }

    pub const StreamStats = struct {
        cpu_tensors: usize = 0,
        cpu_bytes: usize = 0,
        gpu_tensors: usize = 0,
        gpu_bytes: usize = 0,
        skipped_tensors: usize = 0,
        skipped_bytes: usize = 0,
    };

    /// Stream every tensor in zero-copy order, invoking `onTensor(ctx, view, placement)` without extra copies.
    pub fn streamAll(
        self: *const SafetensorsFile,
        ctx: anytype,
        comptime onTensor: fn (@TypeOf(ctx), TensorView, TensorPlacement) anyerror!void,
    ) !StreamStats {
        var stats = StreamStats{};
        var it = self.tensors.iterator();
        while (it.next()) |entry| {
            const meta = entry.value_ptr.*;
            const view = TensorView{
                .meta = meta,
                .bytes = self.mapped[self.data_base + meta.data_start .. self.data_base + meta.data_end],
            };
            const placement = classifyTensorPlacement(meta.name);
            switch (placement) {
                .cpu_ram => {
                    stats.cpu_tensors += 1;
                    stats.cpu_bytes += view.bytes.len;
                },
                .gpu_vram => {
                    stats.gpu_tensors += 1;
                    stats.gpu_bytes += view.bytes.len;
                },
                .skip => {
                    stats.skipped_tensors += 1;
                    stats.skipped_bytes += view.bytes.len;
                },
            }
            try onTensor(ctx, view, placement);
        }
        return stats;
    }
};

/// Multi-shard zero-copy safetensors collection (opens either a single file or a directory of `.safetensors` shards).
pub const SafetensorsCollection = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(SafetensorsFile) = .empty,
    index: std.StringHashMapUnmanaged(u32) = .{},

    pub fn openFile(allocator: std.mem.Allocator, path: []const u8) !SafetensorsCollection {
        var col = SafetensorsCollection{ .allocator = allocator };
        errdefer col.deinit();
        try col.addShard(path);
        return col;
    }

    pub fn openDir(allocator: std.mem.Allocator, dir_path: []const u8) !SafetensorsCollection {
        const io = std.Io.Threaded.global_single_threaded.io();
        var col = SafetensorsCollection{ .allocator = allocator };
        errdefer col.deinit();

        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
        defer dir.close(io);

        var filenames: std.ArrayList([]u8) = .empty;
        defer {
            for (filenames.items) |f| allocator.free(f);
            filenames.deinit(allocator);
        }

        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            const is_file_like = entry.kind == .file or entry.kind == .sym_link;
            if (is_file_like and std.mem.endsWith(u8, entry.name, ".safetensors") and !std.mem.eql(u8, entry.name, "mtp.safetensors")) {
                try filenames.append(allocator, try allocator.dupe(u8, entry.name));
            }
        }
        std.mem.sort([]u8, filenames.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);

        for (filenames.items) |fname| {
            const full_path = try std.Io.Dir.path.join(allocator, &.{ dir_path, fname });
            defer allocator.free(full_path);
            try col.addShard(full_path);
        }

        return col;
    }

    pub fn addShard(self: *SafetensorsCollection, path: []const u8) !void {
        const shard_idx: u32 = @intCast(self.shards.items.len);
        const sf = try SafetensorsFile.open(self.allocator, path);
        try self.shards.append(self.allocator, sf);
        var it = self.shards.items[shard_idx].tensors.iterator();
        while (it.next()) |entry| {
            entry.value_ptr.shard_idx = shard_idx;
            try self.index.put(self.allocator, entry.key_ptr.*, shard_idx);
        }
    }

    pub fn deinit(self: *SafetensorsCollection) void {
        self.index.deinit(self.allocator);
        for (self.shards.items) |*s| s.deinit();
        self.shards.deinit(self.allocator);
    }

    pub fn get(self: *const SafetensorsCollection, name: []const u8) ?TensorView {
        const shard_idx = self.index.get(name) orelse return null;
        return self.shards.items[shard_idx].get(name);
    }

    pub fn count(self: *const SafetensorsCollection) usize {
        return self.index.count();
    }

    pub fn streamAll(
        self: *const SafetensorsCollection,
        ctx: anytype,
        comptime onTensor: fn (@TypeOf(ctx), TensorView, TensorPlacement) anyerror!void,
    ) !SafetensorsFile.StreamStats {
        var total = SafetensorsFile.StreamStats{};
        for (self.shards.items) |*s| {
            const st = try s.streamAll(ctx, onTensor);
            total.cpu_tensors += st.cpu_tensors;
            total.cpu_bytes += st.cpu_bytes;
            total.gpu_tensors += st.gpu_tensors;
            total.gpu_bytes += st.gpu_bytes;
            total.skipped_tensors += st.skipped_tensors;
            total.skipped_bytes += st.skipped_bytes;
        }
        return total;
    }
};

pub const WriteTensorSpec = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    bytes: []const u8,
};

/// Serialize tensors to a spec-compliant `.safetensors` file (used for checkpoints & testing).
pub fn writeSafetensorsFile(allocator: std.mem.Allocator, path: []const u8, specs: []const WriteTensorSpec) !void {
    var header_buf: std.ArrayList(u8) = .empty;
    defer header_buf.deinit(allocator);

    try header_buf.append(allocator, '{');
    var offset: usize = 0;
    for (specs, 0..) |spec, idx| {
        if (idx > 0) try header_buf.append(allocator, ',');
        const start = offset;
        const end = offset + spec.bytes.len;
        offset = end;

        var tmp: [128]u8 = undefined;
        try header_buf.append(allocator, '"');
        try header_buf.appendSlice(allocator, spec.name);
        try header_buf.appendSlice(allocator, "\":{\"dtype\":\"");
        try header_buf.appendSlice(allocator, spec.dtype.toString());
        try header_buf.appendSlice(allocator, "\",\"shape\":[");
        for (spec.shape, 0..) |d, di| {
            if (di > 0) try header_buf.append(allocator, ',');
            const s = try std.fmt.bufPrint(&tmp, "{d}", .{d});
            try header_buf.appendSlice(allocator, s);
        }
        const off_str = try std.fmt.bufPrint(&tmp, "],\"data_offsets\":[{d},{d}]}}", .{ start, end });
        try header_buf.appendSlice(allocator, off_str);
    }
    try header_buf.append(allocator, '}');
    // Pad header with spaces to 8-byte alignment for clean aligned data offsets
    while ((header_buf.items.len % 8) != 0) {
        try header_buf.append(allocator, ' ');
    }

    const io = std.Io.Threaded.global_single_threaded.io();
    const file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);

    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, @intCast(header_buf.items.len), .little);

    var file_offset: u64 = 0;
    try file.writePositionalAll(io, &len_bytes, file_offset);
    file_offset += 8;
    try file.writePositionalAll(io, header_buf.items, file_offset);
    file_offset += header_buf.items.len;

    for (specs) |spec| {
        if (spec.bytes.len > 0) {
            try file.writePositionalAll(io, spec.bytes, file_offset);
            file_offset += spec.bytes.len;
        }
    }
}
