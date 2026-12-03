const std = @import("std");
const Allocator = std.mem.Allocator;
const http = std.http;
const types = @import("tinker_types.zig");
const sched_mod = @import("scheduler.zig");
const Scheduler = sched_mod.Scheduler;
const tok_mod = @import("tokenizer.zig");
const Tokenizer = tok_mod.Tokenizer;
const router_mod = @import("router.zig");
const RouteResponse = router_mod.RouteResponse;

// ============================================================================
// 1. Canonical Normalized Chat / Tool / Structured-Output Request Model
// ============================================================================

pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    parameters_json: []const u8, // raw canonical JSON object string
};

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    specific: []const u8,
};

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    args_json: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.args_json);
    }
};

pub const ParsedAssistantOutput = struct {
    thinking: ?[]u8 = null,
    text: ?[]u8 = null,
    tool_calls: []ParsedToolCall = &.{},

    pub fn deinit(self: *ParsedAssistantOutput, allocator: Allocator) void {
        if (self.thinking) |t| allocator.free(t);
        if (self.text) |t| allocator.free(t);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        if (self.tool_calls.len > 0) allocator.free(self.tool_calls);
    }
};

// ============================================================================
// 2. Inkling-2 Chat Template Renderer (1:1 with `chat_template.jinja`)
// ============================================================================

var g_next_tool_call_id: std.atomic.Value(u64) = .init(1);

fn nextToolCallId() u64 {
    return g_next_tool_call_id.fetchAdd(1, .monotonic);
}

fn appendJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.ensureUnusedCapacity(allocator, s.len + 2);
    out.appendAssumeCapacity('"');
    var start: usize = 0;
    for (s, 0..) |c, i| {
        if (c >= 0x20 and c != '"' and c != '\\') continue;
        if (i > start) try out.appendSlice(allocator, s[start..i]);
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\x08' => try out.appendSlice(allocator, "\\b"),
            '\x0c' => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                const hex = "0123456789abcdef";
                const esc = [6]u8{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0f] };
                try out.appendSlice(allocator, &esc);
            },
        }
        start = i + 1;
    }
    if (start < s.len) try out.appendSlice(allocator, s[start..]);
    try out.append(allocator, '"');
}

fn appendCanonicalJsonValue(allocator: Allocator, out: *std.ArrayList(u8), val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{i});
            try out.appendSlice(allocator, s);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            const s = try std.fmt.bufPrint(&buf, "{d}", .{f});
            try out.appendSlice(allocator, s);
        },
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .string => |s| try appendJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.append(allocator, ',');
                try appendCanonicalJsonValue(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            // Sort keys lexicographically to match `tojson(sort_keys=true, separators=(",", ":"))`
            const keys = try allocator.alloc([]const u8, obj.count());
            defer allocator.free(keys);
            var it = obj.iterator();
            var k_i: usize = 0;
            while (it.next()) |e| : (k_i += 1) keys[k_i] = e.key_ptr.*;
            std.mem.sort([]const u8, keys, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.order(u8, a, b) == .lt;
                }
            }.lt);
            for (keys, 0..) |k, idx| {
                if (idx > 0) try out.append(allocator, ',');
                try appendJsonString(allocator, out, k);
                try out.append(allocator, ':');
                try appendCanonicalJsonValue(allocator, out, obj.get(k).?);
            }
            try out.append(allocator, '}');
        },
    }
}

fn appendEffortMessage(allocator: Allocator, out: *std.ArrayList(u8), effort_str: []const u8) !void {
    try out.appendSlice(allocator, "<|message_system|><|content_text|>Thinking effort level: ");
    try out.appendSlice(allocator, effort_str);
    try out.appendSlice(allocator, "<|end_message|>");
}

fn mapReasoningEffort(effort_val: ?std.json.Value, default_eff: []const u8) []const u8 {
    const v = effort_val orelse return default_eff;
    switch (v) {
        .string => |s| {
            if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "disabled")) return "0";
            if (std.ascii.eqlIgnoreCase(s, "minimal")) return "0.1";
            if (std.ascii.eqlIgnoreCase(s, "low")) return "0.2";
            if (std.ascii.eqlIgnoreCase(s, "medium")) return "0.7";
            if (std.ascii.eqlIgnoreCase(s, "high")) return "0.9";
            if (std.ascii.eqlIgnoreCase(s, "xhigh") or std.ascii.eqlIgnoreCase(s, "max")) return "0.99";
            return default_eff;
        },
        .float => |f| {
            if (f <= 0.0) return "0";
            if (f <= 0.15) return "0.1";
            if (f <= 0.4) return "0.2";
            if (f <= 0.8) return "0.7";
            if (f <= 0.95) return "0.9";
            return "0.99";
        },
        .integer => |i| {
            if (i <= 0) return "0";
            return "0.9";
        },
        else => return default_eff,
    }
}

fn appendToolsDeclaration(allocator: Allocator, out: *std.ArrayList(u8), tools: []const ToolDef) !void {
    if (tools.len == 0) return;
    try out.appendSlice(allocator, "<|message_system|>tool_declare<|content_xml|>[");
    for (tools, 0..) |t, i| {
        if (i > 0) try out.append(allocator, ',');
        try out.appendSlice(allocator, "{\"description\":");
        try appendJsonString(allocator, out, t.description);
        try out.appendSlice(allocator, ",\"name\":");
        try appendJsonString(allocator, out, t.name);
        try out.appendSlice(allocator, ",\"parameters\":");
        try out.appendSlice(allocator, if (t.parameters_json.len > 0) t.parameters_json else "{}");
        try out.appendSlice(allocator, ",\"type\":\"function\"}");
    }
    try out.appendSlice(allocator, "]<|end_message|>");
}

/// Build a JSON Schema string that constrains an Inkling tool call object:
/// `{"name": "<tool_name>" | enum(tools), "args": <tool_parameters_schema>}`
fn buildToolCallGrammarSchema(
    allocator: Allocator,
    tools: []const ToolDef,
    specific_name: ?[]const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    if (specific_name) |sname| {
        var params_schema: []const u8 = "{\"type\":\"object\",\"additionalProperties\":true}";
        for (tools) |t| {
            if (std.mem.eql(u8, t.name, sname)) {
                if (t.parameters_json.len > 0) params_schema = t.parameters_json;
                break;
            }
        }
        try out.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"const\":");
        try appendJsonString(allocator, &out, sname);
        try out.appendSlice(allocator, "},\"args\":");
        try out.appendSlice(allocator, params_schema);
        try out.appendSlice(allocator, "},\"required\":[\"name\",\"args\"],\"additionalProperties\":false}");
        return try out.toOwnedSlice(allocator);
    }

    // Any declared tool
    try out.appendSlice(allocator, "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"enum\":[");
    for (tools, 0..) |t, i| {
        if (i > 0) try out.append(allocator, ',');
        try appendJsonString(allocator, &out, t.name);
    }
    try out.appendSlice(allocator, "]},\"args\":{\"type\":\"object\",\"additionalProperties\":true}},\"required\":[\"name\",\"args\"],\"additionalProperties\":false}");
    return try out.toOwnedSlice(allocator);
}

// ============================================================================
// 3. Inkling-2 Output Parser (Thinking / Text / Tool Calls)
// ============================================================================

pub fn parseInklingAssistantOutput(
    allocator: Allocator,
    raw_decoded: []const u8,
    prefill_prefix: []const u8,
    stop_strings: []const []const u8,
) !struct { parsed: ParsedAssistantOutput, hit_stop_seq: ?[]const u8 } {
    // Combine any assistant prefill (e.g. `<|content_invoke_tool_json|>` or `<|content_text|>`) with generated output
    var combined = try allocator.alloc(u8, prefill_prefix.len + raw_decoded.len);
    defer allocator.free(combined);
    @memcpy(combined[0..prefill_prefix.len], prefill_prefix);
    @memcpy(combined[prefill_prefix.len..], raw_decoded);

    // Strip `<|content_model_end_sampling|>` and trailing text
    var slice: []const u8 = combined;
    if (std.mem.indexOf(u8, slice, "<|content_model_end_sampling|>")) |eos_pos| {
        slice = slice[0..eos_pos];
    }
    if (std.mem.indexOf(u8, slice, "<|endoftext|>")) |eot_pos| {
        slice = slice[0..eot_pos];
    }

    var hit_stop: ?[]const u8 = null;
    for (stop_strings) |ss| {
        if (ss.len == 0) continue;
        if (std.mem.indexOf(u8, slice, ss)) |pos| {
            slice = slice[0..pos];
            hit_stop = ss;
        }
    }

    var thinking_buf: std.ArrayList(u8) = .empty;
    defer thinking_buf.deinit(allocator);
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(allocator);
    var calls: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (calls.items) |*tc| tc.deinit(allocator);
        calls.deinit(allocator);
    }

    const TAG_THINK = "<|content_thinking|>";
    const TAG_TEXT = "<|content_text|>";
    const TAG_TOOL = "<|content_invoke_tool_json|>";
    const TAG_END = "<|end_message|>";
    const TAG_MODEL = "<|message_model|>";

    const BlockKind = enum { none, thinking, text, tool };
    var cur_kind: BlockKind = .none;
    var i: usize = 0;
    var call_seq: usize = 1;

    while (i < slice.len) {
        if (std.mem.startsWith(u8, slice[i..], TAG_MODEL)) {
            i += TAG_MODEL.len;
            continue;
        }
        if (std.mem.startsWith(u8, slice[i..], TAG_THINK)) {
            cur_kind = .thinking;
            i += TAG_THINK.len;
            continue;
        }
        if (std.mem.startsWith(u8, slice[i..], TAG_TEXT)) {
            cur_kind = .text;
            i += TAG_TEXT.len;
            continue;
        }
        if (std.mem.startsWith(u8, slice[i..], TAG_TOOL)) {
            i += TAG_TOOL.len;
            const end_pos = std.mem.indexOfPos(u8, slice, i, TAG_END) orelse slice.len;
            const json_body = std.mem.trim(u8, slice[i..end_pos], " \t\r\n");
            if (try parseToolCallJson(allocator, json_body, call_seq)) |tc| {
                try calls.append(allocator, tc);
                call_seq += 1;
            }
            i = if (end_pos < slice.len) end_pos + TAG_END.len else slice.len;
            cur_kind = .none;
            continue;
        }
        if (std.mem.startsWith(u8, slice[i..], TAG_END)) {
            i += TAG_END.len;
            cur_kind = .none;
            continue;
        }

        // Plain content inside current block (default to text if model omitted tags)
        const next_tag = findNextSpecialTag(slice, i);
        const chunk = slice[i..next_tag];
        switch (cur_kind) {
            .thinking => try thinking_buf.appendSlice(allocator, chunk),
            .text, .none => try text_buf.appendSlice(allocator, chunk),
            .tool => {},
        }
        i = next_tag;
    }

    return .{
        .parsed = .{
            .thinking = if (thinking_buf.items.len > 0) try thinking_buf.toOwnedSlice(allocator) else null,
            .text = if (text_buf.items.len > 0) try text_buf.toOwnedSlice(allocator) else null,
            .tool_calls = try calls.toOwnedSlice(allocator),
        },
        .hit_stop_seq = hit_stop,
    };
}

fn findNextSpecialTag(s: []const u8, start: usize) usize {
    var pos = start;
    while (pos + 2 < s.len) {
        if (s[pos] == '<' and s[pos + 1] == '|') {
            if (std.mem.indexOfPos(u8, s, pos + 2, "|>") != null) return pos;
        }
        pos += 1;
    }
    return s.len;
}

fn parseToolCallJson(allocator: Allocator, json_body: []const u8, seq: usize) !?ParsedToolCall {
    if (json_body.len == 0) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_body, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const name_v = obj.get("name") orelse return null;
    if (name_v != .string or name_v.string.len == 0) return null;

    const args_v = obj.get("args") orelse obj.get("arguments") orelse obj.get("input");
    var args_buf: std.ArrayList(u8) = .empty;
    errdefer args_buf.deinit(allocator);
    if (args_v) |av| {
        if (av == .string) {
            try args_buf.appendSlice(allocator, av.string);
        } else {
            try appendCanonicalJsonValue(allocator, &args_buf, av);
        }
    } else {
        try args_buf.appendSlice(allocator, "{}");
    }

    _ = seq;
    return .{
        .id = try std.fmt.allocPrint(allocator, "call_{d}", .{nextToolCallId()}),
        .name = try allocator.dupe(u8, name_v.string),
        .args_json = try args_buf.toOwnedSlice(allocator),
    };
}

// ============================================================================
// 4. Shared Execution Helper (Submits to Serialized GPU Scheduler & Awaits)
// ============================================================================

const GenOutput = struct {
    tokens: []u32,
    completion_tokens_count: usize = 0,
    prompt_tokens_count: usize,
    prompt_cache_hit_tokens: u32 = 0,
    decoded_raw: []u8,
    parsed: ParsedAssistantOutput,
    hit_stop_seq: ?[]const u8,
    hit_max_tokens: bool,

    fn deinit(self: *GenOutput, allocator: Allocator) void {
        if (self.tokens.len > 0) allocator.free(self.tokens);
        if (self.decoded_raw.len > 0) allocator.free(self.decoded_raw);
        self.parsed.deinit(allocator);
    }
};

const ApiProtocol = enum { openai, anthropic };

const SseAsyncWorker = struct {
    const RING_CAP: u32 = 512;
    const RING_MASK: u32 = RING_CAP - 1;

    in_use: std.atomic.Value(bool) = .init(false),
    started: std.atomic.Value(bool) = .init(false),
    mu: std.Io.Mutex = .init,
    wake_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,

    active_sink: ?*LiveSseSink = null,
    ring: [RING_CAP]u32 = @splat(0),
    head: std.atomic.Value(u32) = .init(0),
    tail: std.atomic.Value(u32) = .init(0),
    sleeping: std.atomic.Value(bool) = .init(false),
    stop_sink: std.atomic.Value(bool) = .init(false),
    drained: std.atomic.Value(bool) = .init(false),

    fn attach(self: *SseAsyncWorker, sink: *LiveSseSink) bool {
        if (self.in_use.cmpxchgStrong(false, true, .acq_rel, .monotonic) != null) {
            return false;
        }
        if (!self.started.swap(true, .acq_rel)) {
            const t = std.Thread.spawn(.{}, run, .{self}) catch {
                self.started.store(false, .release);
                self.in_use.store(false, .release);
                return false;
            };
            t.detach();
        }
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.head.store(0, .monotonic);
        self.tail.store(0, .monotonic);
        self.stop_sink.store(false, .monotonic);
        self.drained.store(false, .monotonic);
        self.active_sink = sink;
        self.wake_cond.signal(io);
        self.mu.unlock(io);
        return true;
    }

    fn enqueueToken(self: *SseAsyncWorker, tid: u32) void {
        const h = self.head.load(.monotonic);
        while (h -% self.tail.load(.acquire) >= RING_CAP) {
            std.Thread.yield() catch {};
        }
        self.ring[h & RING_MASK] = tid;
        self.head.store(h +% 1, .seq_cst);
        if (self.sleeping.load(.seq_cst)) {
            const io = std.Io.Threaded.global_single_threaded.io();
            self.mu.lockUncancelable(io);
            self.wake_cond.signal(io);
            self.mu.unlock(io);
        }
    }

    fn detach(self: *SseAsyncWorker) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        self.stop_sink.store(true, .seq_cst);
        self.wake_cond.signal(io);
        while (!self.drained.load(.acquire)) {
            self.done_cond.waitUncancelable(io, &self.mu);
        }
        self.active_sink = null;
        self.mu.unlock(io);
        self.in_use.store(false, .release);
    }

    fn run(self: *SseAsyncWorker) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        while (true) {
            self.mu.lockUncancelable(io);
            while (self.active_sink == null or self.drained.load(.monotonic)) {
                self.wake_cond.waitUncancelable(io, &self.mu);
            }
            const sink = self.active_sink.?;
            self.mu.unlock(io);

            while (true) {
                var t = self.tail.load(.monotonic);
                var h = self.head.load(.acquire);
                if (t != h) {
                    // Brief micro-spin (~200ns) coalesces all 3-4 tokens of a DSpark speculative step
                    // into ONE contiguous TCP writeFlush() syscall while GPU immediately starts next step!
                    var spin: u32 = 0;
                    while (spin < 64) : (spin += 1) {
                        std.atomic.spinLoopHint();
                        const h2 = self.head.load(.acquire);
                        if (h2 != h) {
                            h = h2;
                            spin = 0;
                        }
                    }
                    while (t != h) : (t +%= 1) {
                        sink.processTokenBuffered(self.ring[t & RING_MASK]);
                    }
                    self.tail.store(t, .release);
                    sink.flushSseBuf();
                    continue;
                }

                if (self.stop_sink.load(.acquire)) {
                    h = self.head.load(.acquire);
                    if (t != h) {
                        while (t != h) : (t +%= 1) {
                            sink.processTokenBuffered(self.ring[t & RING_MASK]);
                        }
                        self.tail.store(t, .release);
                        sink.flushSseBuf();
                    }
                    self.mu.lockUncancelable(io);
                    self.drained.store(true, .release);
                    self.done_cond.broadcast(io);
                    self.mu.unlock(io);
                    break;
                }

                self.mu.lockUncancelable(io);
                self.sleeping.store(true, .seq_cst);
                if (self.head.load(.seq_cst) == self.tail.load(.monotonic) and !self.stop_sink.load(.seq_cst)) {
                    self.wake_cond.waitUncancelable(io, &self.mu);
                }
                self.sleeping.store(false, .release);
                self.mu.unlock(io);
            }
        }
    }
};

var g_sse_worker: SseAsyncWorker = .{};

const LiveSseSink = struct {
    allocator: Allocator,
    tok: *const Tokenizer,
    bw: *http.BodyWriter,
    protocol: ApiProtocol,
    model_name: []const u8,
    block_kind: enum { none, thinking, text, tool } = .none,
    anth_started: bool = false,
    anth_block_open: bool = false,
    anth_block_idx: usize = 0,
    oai_sent_role: bool = false,
    tool_seq: usize = 0,
    tool_json_buf: std.ArrayList(u8) = .empty,
    sse_buf: std.ArrayList(u8) = .empty,
    tool_stream_active: bool = false,
    tool_stream_done: bool = false,
    tool_stream_idx: usize = 0,
    tool_args_depth: i32 = 0,
    tool_args_in_str: bool = false,
    tool_args_esc: bool = false,
    tool_stream_pos: usize = 0,
    prompt_tokens_count: usize = 0,
    live_cache_hit: u32 = 0,
    emitted_tokens: usize = 0,
    saw_eos: bool = false,
    failed: bool = false,
    use_async: bool = false,

    fn init(
        allocator: Allocator,
        tok: *const Tokenizer,
        bw: *http.BodyWriter,
        protocol: ApiProtocol,
        model_name: []const u8,
        prefill_suffix: []const u8,
    ) LiveSseSink {
        var s = LiveSseSink{
            .allocator = allocator,
            .tok = tok,
            .bw = bw,
            .protocol = protocol,
            .model_name = model_name,
        };
        s.sse_buf.ensureTotalCapacity(allocator, 1024) catch {};
        s.tool_json_buf.ensureTotalCapacity(allocator, 256) catch {};
        if (std.mem.endsWith(u8, prefill_suffix, "<|content_text|>")) {
            s.block_kind = .text;
        } else if (std.mem.endsWith(u8, prefill_suffix, "<|content_invoke_tool_json|>")) {
            s.block_kind = .tool;
        } else if (std.mem.endsWith(u8, prefill_suffix, "<|content_thinking|>")) {
            s.block_kind = .thinking;
        }
        return s;
    }

    fn attachAsync(self: *LiveSseSink) void {
        self.use_async = g_sse_worker.attach(self);
    }

    fn detachAsync(self: *LiveSseSink) void {
        if (!self.use_async) return;
        g_sse_worker.detach();
        self.use_async = false;
    }

    fn deinit(self: *LiveSseSink) void {
        self.detachAsync();
        self.tool_json_buf.deinit(self.allocator);
        self.sse_buf.deinit(self.allocator);
    }

    fn writeFlush(self: *LiveSseSink, data: []const u8) void {
        if (self.failed or data.len == 0) return;
        self.bw.writer.writeAll(data) catch {
            self.failed = true;
            return;
        };
        self.bw.writer.flush() catch {
            self.failed = true;
            return;
        };
        self.bw.flush() catch {
            self.failed = true;
        };
    }

    fn flushSseBuf(self: *LiveSseSink) void {
        if (self.sse_buf.items.len == 0) return;
        self.writeFlush(self.sse_buf.items);
        self.sse_buf.clearRetainingCapacity();
    }

    fn closeAnthBlock(self: *LiveSseSink) void {
        if (self.protocol != .anthropic or !self.anth_block_open) return;
        var buf: [128]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{self.anth_block_idx}) catch return;
        self.sse_buf.appendSlice(self.allocator, s) catch return;
        self.anth_block_open = false;
        self.anth_block_idx += 1;
    }

    fn appendAnthMessageStart(self: *LiveSseSink, out: *std.ArrayList(u8), prompt_tokens: usize, cached_tokens: u32) void {
        if (self.protocol != .anthropic or self.anth_started) return;
        self.anth_started = true;
        out.appendSlice(self.allocator, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_inkling\",\"type\":\"message\",\"role\":\"assistant\",\"model\":") catch return;
        appendJsonString(self.allocator, out, self.model_name) catch return;
        var ubuf: [160]u8 = undefined;
        const us = std.fmt.bufPrint(&ubuf, ",\"content\":[],\"stop_reason\":null,\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":0}}}}\n\n", .{ prompt_tokens, cached_tokens }) catch return;
        out.appendSlice(self.allocator, us) catch return;
    }

    fn ensureAnthMessageStart(self: *LiveSseSink, prompt_tokens: usize, cached_tokens: u32) void {
        if (self.protocol != .anthropic or self.anth_started) return;
        self.appendAnthMessageStart(&self.sse_buf, prompt_tokens, cached_tokens);
    }

    fn emitTextOrThinkDelta(self: *LiveSseSink, is_thinking: bool, chunk: []const u8) void {
        if (chunk.len == 0 or self.failed) return;
        var out = &self.sse_buf;
        if (self.protocol == .openai) {
            out.appendSlice(self.allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":") catch return;
            appendJsonString(self.allocator, out, self.model_name) catch return;
            out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":{") catch return;
            if (!self.oai_sent_role) {
                out.appendSlice(self.allocator, "\"role\":\"assistant\",") catch return;
                self.oai_sent_role = true;
            }
            out.appendSlice(self.allocator, if (is_thinking) "\"reasoning_content\":" else "\"content\":") catch return;
            appendJsonString(self.allocator, out, chunk) catch return;
            out.appendSlice(self.allocator, "},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            if (!self.anth_started) {
                self.appendAnthMessageStart(out, self.prompt_tokens_count, self.live_cache_hit);
            }
            if (!self.anth_block_open) {
                var bbuf: [160]u8 = undefined;
                const bs = if (is_thinking)
                    std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n", .{self.anth_block_idx}) catch return
                else
                    std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n", .{self.anth_block_idx}) catch return;
                out.appendSlice(self.allocator, bs) catch return;
                self.anth_block_open = true;
            }
            var dbuf: [128]u8 = undefined;
            const ds = if (is_thinking)
                std.fmt.bufPrint(&dbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":", .{self.anth_block_idx}) catch return
            else
                std.fmt.bufPrint(&dbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":", .{self.anth_block_idx}) catch return;
            out.appendSlice(self.allocator, ds) catch return;
            appendJsonString(self.allocator, out, chunk) catch return;
            out.appendSlice(self.allocator, "}}\n\n") catch return;
        }
    }

    fn emitToolArgsDelta(self: *LiveSseSink, args_chunk: []const u8) void {
        if (args_chunk.len == 0 or self.failed) return;
        var out = &self.sse_buf;
        if (self.protocol == .openai) {
            out.appendSlice(self.allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":") catch return;
            appendJsonString(self.allocator, out, self.model_name) catch return;
            var ibuf: [256]u8 = undefined;
            const is = std.fmt.bufPrint(&ibuf, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{self.tool_stream_idx}) catch return;
            out.appendSlice(self.allocator, is) catch return;
            appendJsonString(self.allocator, out, args_chunk) catch return;
            out.appendSlice(self.allocator, "}}]},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            var bbuf: [256]u8 = undefined;
            const ds = std.fmt.bufPrint(&bbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{self.anth_block_idx}) catch return;
            out.appendSlice(self.allocator, ds) catch return;
            appendJsonString(self.allocator, out, args_chunk) catch return;
            out.appendSlice(self.allocator, "}}\n\n") catch return;
        }
    }

    fn processToolStreamArgs(self: *LiveSseSink) void {
        if (!self.tool_stream_active or self.tool_stream_done) return;
        const buf = self.tool_json_buf.items;
        if (self.tool_stream_pos >= buf.len) return;
        const start = self.tool_stream_pos;
        var end = start;
        while (end < buf.len) : (end += 1) {
            const c = buf[end];
            if (self.tool_args_in_str) {
                if (self.tool_args_esc) {
                    self.tool_args_esc = false;
                } else if (c == '\\') {
                    self.tool_args_esc = true;
                } else if (c == '"') {
                    self.tool_args_in_str = false;
                }
            } else {
                if (c == '"') {
                    self.tool_args_in_str = true;
                } else if (c == '{') {
                    self.tool_args_depth += 1;
                } else if (c == '}') {
                    self.tool_args_depth -= 1;
                    if (self.tool_args_depth <= 0) {
                        end += 1;
                        self.tool_stream_done = true;
                        break;
                    }
                }
            }
        }
        self.tool_stream_pos = end;
        if (end > start) {
            self.emitToolArgsDelta(buf[start..end]);
        }
        if (self.tool_stream_done and self.protocol == .anthropic) {
            self.closeAnthBlock();
        }
    }

    fn tryStartToolStream(self: *LiveSseSink) void {
        if (self.tool_stream_active or self.tool_stream_done) return;
        const buf = self.tool_json_buf.items;
        // Detect `{"name":"<fn>","args":{...` (tolerating optional whitespace)
        const name_key = std.mem.indexOf(u8, buf, "\"name\"") orelse return;
        const args_key = std.mem.indexOfPos(u8, buf, name_key + 6, "\"args\"") orelse return;
        // Extract tool name between quotes after `"name"`
        var p = name_key + 6;
        while (p < args_key and (buf[p] == ' ' or buf[p] == '\t' or buf[p] == '\r' or buf[p] == '\n' or buf[p] == ':')) : (p += 1) {}
        if (p >= args_key or buf[p] != '"') return;
        const nm_start = p + 1;
        var nm_end = nm_start;
        while (nm_end < args_key and buf[nm_end] != '"') : (nm_end += 1) {
            if (buf[nm_end] == '\\') nm_end += 1;
        }
        if (nm_end >= args_key or nm_end <= nm_start) return;
        const fn_name = buf[nm_start..nm_end];

        // Wait until the opening `{` of `args` has arrived
        var q = args_key + 6;
        while (q < buf.len and (buf[q] == ' ' or buf[q] == '\t' or buf[q] == '\r' or buf[q] == '\n' or buf[q] == ':')) : (q += 1) {}
        if (q >= buf.len or buf[q] != '{') return;

        // Emit header immediately (coalesced with first args delta into sse_buf!)
        const idx = self.tool_seq;
        self.tool_seq += 1;
        self.tool_stream_active = true;
        self.tool_stream_done = false;
        self.tool_stream_idx = idx;
        self.tool_args_depth = 0;
        self.tool_args_in_str = false;
        self.tool_args_esc = false;
        self.tool_stream_pos = q;

        const uid = nextToolCallId();
        if (self.protocol == .anthropic) {
            if (!self.anth_started) self.ensureAnthMessageStart(self.prompt_tokens_count, self.live_cache_hit);
            self.closeAnthBlock();
        }
        var out = &self.sse_buf;
        if (self.protocol == .openai) {
            out.appendSlice(self.allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":") catch return;
            appendJsonString(self.allocator, out, self.model_name) catch return;
            out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":{") catch return;
            if (!self.oai_sent_role) {
                out.appendSlice(self.allocator, "\"role\":\"assistant\",") catch return;
                self.oai_sent_role = true;
            }
            var ibuf: [256]u8 = undefined;
            const is = std.fmt.bufPrint(&ibuf, "\"tool_calls\":[{{\"index\":{d},\"id\":\"call_{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ idx, uid }) catch return;
            out.appendSlice(self.allocator, is) catch return;
            appendJsonString(self.allocator, out, fn_name) catch return;
            out.appendSlice(self.allocator, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            var bbuf: [256]u8 = undefined;
            const bs = std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}\",\"name\":", .{ self.anth_block_idx, uid }) catch return;
            out.appendSlice(self.allocator, bs) catch return;
            appendJsonString(self.allocator, out, fn_name) catch return;
            out.appendSlice(self.allocator, ",\"input\":{}}}\n\n") catch return;
            self.anth_block_open = true;
        }
        self.processToolStreamArgs();
    }

    fn flushBufferedToolCall(self: *LiveSseSink) void {
        if (self.tool_stream_active) {
            self.processToolStreamArgs();
            self.tool_stream_active = false;
            self.tool_stream_done = false;
            self.tool_json_buf.clearRetainingCapacity();
            self.closeAnthBlock();
            return;
        }
        if (self.tool_json_buf.items.len == 0 or self.failed) return;
        const body = std.mem.trim(u8, self.tool_json_buf.items, " \t\r\n");
        defer self.tool_json_buf.clearRetainingCapacity();

        const tc_opt = parseToolCallJson(self.allocator, body, self.tool_seq + 1) catch return;
        if (tc_opt == null) return;
        var tc = tc_opt.?;
        defer tc.deinit(self.allocator);
        const idx = self.tool_seq;
        self.tool_seq += 1;

        const uid = nextToolCallId();
        if (self.protocol == .anthropic) {
            if (!self.anth_started) self.ensureAnthMessageStart(self.prompt_tokens_count, self.live_cache_hit);
            self.closeAnthBlock();
        }
        var out = &self.sse_buf;
        if (self.protocol == .openai) {
            out.appendSlice(self.allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":") catch return;
            appendJsonString(self.allocator, out, self.model_name) catch return;
            out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":{") catch return;
            if (!self.oai_sent_role) {
                out.appendSlice(self.allocator, "\"role\":\"assistant\",") catch return;
                self.oai_sent_role = true;
            }
            var ibuf: [48]u8 = undefined;
            const is = std.fmt.bufPrint(&ibuf, "\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx}) catch return;
            out.appendSlice(self.allocator, is) catch return;
            appendJsonString(self.allocator, out, tc.id) catch return;
            out.appendSlice(self.allocator, ",\"type\":\"function\",\"function\":{\"name\":") catch return;
            appendJsonString(self.allocator, out, tc.name) catch return;
            out.appendSlice(self.allocator, ",\"arguments\":") catch return;
            appendJsonString(self.allocator, out, tc.args_json) catch return;
            out.appendSlice(self.allocator, "}}]},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            var bbuf: [160]u8 = undefined;
            const bs = std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}\",\"name\":", .{ self.anth_block_idx, uid }) catch return;
            out.appendSlice(self.allocator, bs) catch return;
            appendJsonString(self.allocator, out, tc.name) catch return;
            out.appendSlice(self.allocator, ",\"input\":{}}}\n\n") catch return;
            const ds = std.fmt.bufPrint(&bbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{self.anth_block_idx}) catch return;
            out.appendSlice(self.allocator, ds) catch return;
            appendJsonString(self.allocator, out, tc.args_json) catch return;
            out.appendSlice(self.allocator, "}}\n\n") catch return;
            const es = std.fmt.bufPrint(&bbuf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{self.anth_block_idx}) catch return;
            out.appendSlice(self.allocator, es) catch return;
            self.anth_block_idx += 1;
        }
    }

    fn processTokenBuffered(self: *LiveSseSink, tid: u32) void {
        self.emitted_tokens += 1;
        if (self.failed) return;

        if (self.tok.id_model_end_sampling != null and tid == self.tok.id_model_end_sampling.?) {
            self.saw_eos = true;
            if (self.block_kind == .tool) self.flushBufferedToolCall();
            self.closeAnthBlock();
            self.block_kind = .none;
            return;
        }
        if (self.tok.id_endoftext != null and tid == self.tok.id_endoftext.?) {
            self.saw_eos = true;
            if (self.block_kind == .tool) self.flushBufferedToolCall();
            self.closeAnthBlock();
            self.block_kind = .none;
            return;
        }
        if (self.tok.id_message_model != null and tid == self.tok.id_message_model.?) return;
        if (self.tok.id_content_thinking != null and tid == self.tok.id_content_thinking.?) {
            self.closeAnthBlock();
            self.block_kind = .thinking;
            return;
        }
        if (self.tok.id_content_text != null and tid == self.tok.id_content_text.?) {
            self.closeAnthBlock();
            self.block_kind = .text;
            return;
        }
        if (self.tok.id_content_invoke_tool_json != null and tid == self.tok.id_content_invoke_tool_json.?) {
            self.closeAnthBlock();
            self.tool_json_buf.clearRetainingCapacity();
            self.tool_stream_active = false;
            self.tool_stream_done = false;
            self.block_kind = .tool;
            return;
        }
        if (self.tok.id_end_message != null and tid == self.tok.id_end_message.?) {
            if (self.block_kind == .tool) self.flushBufferedToolCall();
            self.closeAnthBlock();
            self.block_kind = .none;
            return;
        }
        if (self.tok.special_by_id.contains(tid)) return;

        if (tid < self.tok.id_to_bytes.len) {
            const bytes = self.tok.id_to_bytes[tid];
            if (bytes.len == 0) return;
            switch (self.block_kind) {
                .thinking => self.emitTextOrThinkDelta(true, bytes),
                .text, .none => self.emitTextOrThinkDelta(false, bytes),
                .tool => {
                    self.tool_json_buf.appendSlice(self.allocator, bytes) catch {};
                    if (!self.tool_stream_active) {
                        self.tryStartToolStream();
                    } else {
                        self.processToolStreamArgs();
                    }
                },
            }
        }
    }

    fn onTokenCallback(ctx: *anyopaque, tid: u32) void {
        const self: *LiveSseSink = @ptrCast(@alignCast(ctx));
        if (self.use_async) {
            g_sse_worker.enqueueToken(tid);
            return;
        }
        self.processTokenBuffered(tid);
        self.flushSseBuf();
    }

    fn flushPending(self: *LiveSseSink) void {
        if (self.block_kind == .tool and self.tool_json_buf.items.len > 0) {
            self.flushBufferedToolCall();
        }
        self.closeAnthBlock();
    }

    fn finish(self: *LiveSseSink, gen: *const GenOutput, finish_reason: []const u8) void {
        self.flushPending();

        if (self.protocol == .anthropic and !self.anth_started) {
            self.ensureAnthMessageStart(gen.prompt_tokens_count, gen.prompt_cache_hit_tokens);
        }
        const comp_toks = if (gen.completion_tokens_count > 0) gen.completion_tokens_count else gen.tokens.len;
        var out = &self.sse_buf;
        if (self.protocol == .openai) {
            out.appendSlice(self.allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":") catch return;
            appendJsonString(self.allocator, out, self.model_name) catch return;
            out.appendSlice(self.allocator, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":") catch return;
            appendJsonString(self.allocator, out, finish_reason) catch return;
            var ubuf: [224]u8 = undefined;
            const us = std.fmt.bufPrint(&ubuf, "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}\n\ndata: [DONE]\n\n", .{
                gen.prompt_tokens_count,
                comp_toks,
                gen.prompt_tokens_count + comp_toks,
                gen.prompt_cache_hit_tokens,
            }) catch return;
            out.appendSlice(self.allocator, us) catch return;
            self.flushSseBuf();
        } else {
            out.appendSlice(self.allocator, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":") catch return;
            appendJsonString(self.allocator, out, finish_reason) catch return;
            var ubuf: [192]u8 = undefined;
            const us = std.fmt.bufPrint(&ubuf, ",\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n", .{
                gen.prompt_tokens_count,
                gen.prompt_cache_hit_tokens,
                comp_toks,
            }) catch return;
            out.appendSlice(self.allocator, us) catch return;
            self.flushSseBuf();
        }
    }
};

/// Fast check used by `http.zig` to route `stream: true` OpenAI/Anthropic requests
/// through live token-by-token chunked SSE streaming instead of full-response buffering.
pub fn wantsLiveStream(raw_target: []const u8, body: []const u8) bool {
    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;
    if (!std.mem.eql(u8, path, "/v1/chat/completions") and !std.mem.eql(u8, path, "/v1/messages")) return false;
    // Quick substring check before JSON parsing
    if (std.mem.indexOf(u8, body, "\"stream\"") == null) return false;
    return std.mem.indexOf(u8, body, "\"stream\":true") != null or std.mem.indexOf(u8, body, "\"stream\": true") != null;
}

pub fn handleStreamingHttpRequest(
    allocator: Allocator,
    scheduler: *Scheduler,
    raw_target: []const u8,
    body: []const u8,
    req: *http.Server.Request,
    keep_alive: bool,
) !void {
    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;
    var sse_buf: [8192]u8 = undefined;
    var bw = try req.respondStreaming(&sse_buf, .{
        .respond_options = .{
            .status = .ok,
            .keep_alive = keep_alive,
            .extra_headers = &.{
                .{ .name = "content-type", .value = "text/event-stream" },
                .{ .name = "cache-control", .value = "no-cache" },
                .{ .name = "x-tinker-engine", .value = "inkling-tinker-zig" },
            },
        },
    });
    if (std.mem.eql(u8, path, "/v1/chat/completions")) {
        const resp = try handleOpenAiChatCompletionsEx(allocator, scheduler, body, &bw);
        defer resp.deinit(allocator);
    } else {
        const resp = try handleAnthropicMessagesEx(allocator, scheduler, body, &bw);
        defer resp.deinit(allocator);
    }
    try bw.end();
}

fn runChatGeneration(
    allocator: Allocator,
    scheduler: *Scheduler,
    tok: *const Tokenizer,
    prompt_text: []const u8,
    prefill_suffix: []const u8,
    model_name: []const u8,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    seed: ?u64,
    grammar_kind: types.GrammarKind,
    grammar_spec: ?[]const u8,
    grammar_trigger_tok: ?u32,
    stop_strings: []const []const u8,
    live_sink: ?*LiveSseSink,
) !GenOutput {
    const prompt_ids = try tok.encode(allocator, prompt_text);
    var owns_prompt_ids = true;
    errdefer if (owns_prompt_ids) allocator.free(prompt_ids);
    const prompt_len = prompt_ids.len;
    if (live_sink) |ls| {
        ls.prompt_tokens_count = prompt_len;
        ls.live_cache_hit = 0;
    }

    // Collect Inkling stop token IDs
    var stop_ids: std.ArrayList(u32) = .empty;
    errdefer stop_ids.deinit(allocator);
    if (tok.id_model_end_sampling) |id| try stop_ids.append(allocator, id);
    if (tok.id_endoftext) |id| try stop_ids.append(allocator, id);
    if (grammar_kind != .none and grammar_trigger_tok == null) {
        if (tok.id_end_message) |id| try stop_ids.append(allocator, id);
    }

    const owned_stop_ids = try stop_ids.toOwnedSlice(allocator);
    var owns_req_fields = true;
    const base_model_dup = try allocator.dupe(u8, model_name);
    errdefer if (owns_req_fields) allocator.free(base_model_dup);
    const model_id_dup = if (scheduler.lookupModelSpec(model_name) != null) try allocator.dupe(u8, model_name) else null;
    errdefer if (owns_req_fields) if (model_id_dup) |m| allocator.free(m);
    errdefer if (owns_req_fields) allocator.free(owned_stop_ids);
    const grammar_spec_dup = if (grammar_spec) |gs| try allocator.dupe(u8, gs) else null;
    errdefer if (owns_req_fields) if (grammar_spec_dup) |g| allocator.free(g);

    const req = types.ParsedSampleRequest{
        .base_model = base_model_dup,
        .model_id = model_id_dup,
        .num_samples = 1,
        .prompt_tokens = prompt_ids,
        .max_tokens = @max(max_tokens, 1),
        .temperature = temperature,
        .top_p = top_p,
        .seed = seed,
        .stop_tokens = owned_stop_ids,
        .grammar_kind = grammar_kind,
        .grammar_spec = grammar_spec_dup,
        .grammar_trigger_token = grammar_trigger_tok,
        .on_token = if (live_sink != null) LiveSseSink.onTokenCallback else null,
        .on_token_ctx = if (live_sink) |ls| @ptrCast(ls) else null,
        .prefill_cache_hit_out = if (live_sink) |ls| &ls.live_cache_hit else null,
        .enable_prefix_cache = true,
    };

    if (live_sink) |ls| {
        ls.attachAsync();
    }
    defer if (live_sink) |ls| ls.detachAsync();

    const req_id = try scheduler.submitJob(.{ .sample = req }, null);
    // Scheduler now owns `req` (including `prompt_ids`, `owned_stop_ids`, and duped strings)
    owns_prompt_ids = false;
    owns_req_fields = false;
    defer scheduler.allocator.free(req_id);

    // When `live_sink` is active, never return while the GPU worker still holds `req.on_token_ctx = live_sink`:
    // loop until the queued job reaches a terminal state so the stack-allocated `LiveSseSink` cannot be freed early.
    var outcome = try scheduler.retrieveFutureWait(allocator, req_id, 600_000);
    while (live_sink != null and outcome == .pending) {
        allocator.free(outcome.pending);
        outcome = try scheduler.retrieveFutureWait(allocator, req_id, 600_000);
    }
    // Ensure async SSE emitter drains every token before reading `ls.emitted_tokens` / `ls.saw_eos`!
    if (live_sink) |ls| ls.detachAsync();
    const result_json = switch (outcome) {
        .completed => |j| j,
        .pending => |j| {
            allocator.free(j);
            return error.GenerationTimedOut;
        },
        .failed => |j| {
            allocator.free(j);
            return error.GenerationFailed;
        },
        .not_found => return error.GenerationFailed,
    };
    defer allocator.free(result_json);

    // Live SSE fast path: all tokens were already streamed via `onTokenCallback`, so skip
    // full `result_json` DOM parse + re-decode + assistant re-parse before sending `[DONE]`!
    if (live_sink) |ls| {
        if (stop_strings.len == 0 and ls.emitted_tokens > 0) {
            return .{
                .tokens = &.{},
                .completion_tokens_count = ls.emitted_tokens,
                .prompt_tokens_count = prompt_len,
                .prompt_cache_hit_tokens = ls.live_cache_hit,
                .decoded_raw = &.{},
                .parsed = .{},
                .hit_stop_seq = null,
                .hit_max_tokens = (ls.emitted_tokens >= max_tokens) and !ls.saw_eos,
            };
        }
    }

    var parsed_resp = try std.json.parseFromSlice(std.json.Value, allocator, result_json, .{});
    defer parsed_resp.deinit();

    var gen_toks: std.ArrayList(u32) = .empty;
    errdefer gen_toks.deinit(allocator);
    var cache_hit_toks: u32 = 0;
    if (parsed_resp.value == .object) {
        if (types.getJsonInt(parsed_resp.value.object, "prompt_cache_hit_tokens")) |ch| {
            if (ch > 0) cache_hit_toks = @intCast(ch);
        }
        if (parsed_resp.value.object.get("sequences")) |sv| {
            if (sv == .array and sv.array.items.len > 0 and sv.array.items[0] == .object) {
                if (sv.array.items[0].object.get("tokens")) |tv| {
                    if (tv == .array) {
                        for (tv.array.items) |item| {
                            if (item == .integer and item.integer >= 0) {
                                try gen_toks.append(allocator, @intCast(item.integer));
                            }
                        }
                    }
                }
            }
        }
    }

    const owned_toks = try gen_toks.toOwnedSlice(allocator);
    errdefer allocator.free(owned_toks);

    const decoded_raw = try tok.decode(allocator, owned_toks, false);
    errdefer allocator.free(decoded_raw);

    const parsed_out = try parseInklingAssistantOutput(allocator, decoded_raw, prefill_suffix, stop_strings);
    const hit_max = owned_toks.len >= max_tokens and
        (owned_toks.len == 0 or (tok.id_model_end_sampling == null or owned_toks[owned_toks.len - 1] != tok.id_model_end_sampling.?));

    return .{
        .tokens = owned_toks,
        .completion_tokens_count = owned_toks.len,
        .prompt_tokens_count = prompt_len,
        .prompt_cache_hit_tokens = cache_hit_toks,
        .decoded_raw = decoded_raw,
        .parsed = parsed_out.parsed,
        .hit_stop_seq = parsed_out.hit_stop_seq,
        .hit_max_tokens = hit_max,
    };
}

// ============================================================================
// 5. OpenAI Endpoints: `GET /v1/models` & `POST /v1/chat/completions`
// ============================================================================

pub fn handleOpenAiModels(allocator: Allocator, scheduler: *Scheduler) !RouteResponse {
    const default_m = scheduler.config.default_model_name;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":");
    try appendJsonString(allocator, &out, default_m);
    try out.appendSlice(allocator, ",\"object\":\"model\",\"created\":1764600000,\"owned_by\":\"thinkingmachines\"},{\"id\":\"thinkingmachines/Inkling-2-Mini\",\"object\":\"model\",\"created\":1764600000,\"owned_by\":\"thinkingmachines\"}]}");
    return .{
        .status = .ok,
        .body = try out.toOwnedSlice(allocator),
    };
}

pub fn handleOpenAiChatCompletions(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    return handleOpenAiChatCompletionsEx(allocator, scheduler, body, null);
}

fn handleOpenAiChatCompletionsEx(
    allocator: Allocator,
    scheduler: *Scheduler,
    body: []const u8,
    live_bw: ?*http.BodyWriter,
) !RouteResponse {
    const tok = scheduler.config.tokenizer orelse
        return errorJson(allocator, .service_unavailable, "tokenizer not initialized on server");

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch
        return errorJson(allocator, .bad_request, "invalid JSON in /v1/chat/completions");
    defer parsed.deinit();
    if (parsed.value != .object) return errorJson(allocator, .bad_request, "expected JSON object");
    const obj = parsed.value.object;

    const model_name = types.getJsonString(obj, "model") orelse scheduler.config.default_model_name;
    const msgs_val = obj.get("messages") orelse return errorJson(allocator, .bad_request, "missing messages array");
    if (msgs_val != .array) return errorJson(allocator, .bad_request, "messages must be an array");

    const max_tokens: u32 = @intCast(@max(
        types.getJsonInt(obj, "max_completion_tokens") orelse types.getJsonInt(obj, "max_tokens") orelse 512,
        1,
    ));
    const temperature: f32 = @floatCast(types.getJsonFloat(obj, "temperature") orelse 0.0);
    const top_p: f32 = @floatCast(types.getJsonFloat(obj, "top_p") orelse 1.0);
    const seed: ?u64 = if (types.getJsonInt(obj, "seed")) |s| @intCast(@max(s, 0)) else null;
    const stream = types.getJsonBool(obj, "stream") orelse false;

    // Parse stop strings
    var stop_list: std.ArrayList([]const u8) = .empty;
    defer stop_list.deinit(allocator);
    if (obj.get("stop")) |sv| {
        switch (sv) {
            .string => |s| try stop_list.append(allocator, s),
            .array => |arr| for (arr.items) |it| if (it == .string) try stop_list.append(allocator, it.string),
            else => {},
        }
    }

    // Parse OpenAI tools
    var tools_list: std.ArrayList(ToolDef) = .empty;
    defer {
        for (tools_list.items) |t| allocator.free(t.parameters_json);
        tools_list.deinit(allocator);
    }
    if (obj.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |item| {
                if (item != .object) continue;
                const fn_obj = if (item.object.get("function")) |fv| (if (fv == .object) fv.object else item.object) else item.object;
                const name = types.getJsonString(fn_obj, "name") orelse continue;
                const desc = types.getJsonString(fn_obj, "description") orelse "";
                var pbuf: std.ArrayList(u8) = .empty;
                errdefer pbuf.deinit(allocator);
                if (fn_obj.get("parameters")) |pv| {
                    try appendCanonicalJsonValue(allocator, &pbuf, pv);
                } else {
                    try pbuf.appendSlice(allocator, "{}");
                }
                try tools_list.append(allocator, .{
                    .name = name,
                    .description = desc,
                    .parameters_json = try pbuf.toOwnedSlice(allocator),
                });
            }
        }
    }

    // Parse tool_choice
    var tool_choice: ToolChoice = .auto;
    if (obj.get("tool_choice")) |tcv| {
        switch (tcv) {
            .string => |s| {
                if (std.mem.eql(u8, s, "none")) tool_choice = .none else if (std.mem.eql(u8, s, "required")) tool_choice = .required;
            },
            .object => |tco| {
                if (tco.get("function")) |fv| {
                    if (fv == .object) {
                        if (types.getJsonString(fv.object, "name")) |fn_name| {
                            tool_choice = .{ .specific = fn_name };
                        }
                    }
                } else if (types.getJsonString(tco, "name")) |fn_name| {
                    tool_choice = .{ .specific = fn_name };
                }
            },
            else => {},
        }
    }

    // Parse response_format / grammar / guided_regex
    var grammar_kind: types.GrammarKind = .none;
    var grammar_spec_owned: ?[]u8 = null;
    defer if (grammar_spec_owned) |gs| allocator.free(gs);

    if (obj.get("response_format")) |rfv| {
        if (rfv == .object) {
            if (types.getJsonString(rfv.object, "type")) |rft| {
                if (std.mem.eql(u8, rft, "json_object")) {
                    grammar_kind = .json_object;
                } else if (std.mem.eql(u8, rft, "json_schema")) {
                    grammar_kind = .json_schema;
                    var sbuf: std.ArrayList(u8) = .empty;
                    errdefer sbuf.deinit(allocator);
                    const js_obj = if (rfv.object.get("json_schema")) |jv| (if (jv == .object) jv.object else rfv.object) else rfv.object;
                    if (js_obj.get("schema")) |scv| {
                        try appendCanonicalJsonValue(allocator, &sbuf, scv);
                        grammar_spec_owned = try sbuf.toOwnedSlice(allocator);
                    } else {
                        grammar_kind = .json_object;
                    }
                }
            }
        }
    }
    if (types.getJsonString(obj, "guided_regex") orelse types.getJsonString(obj, "grammar")) |pat| {
        if (grammar_spec_owned) |gs| {
            allocator.free(gs);
            grammar_spec_owned = null;
        }
        grammar_kind = .regex;
        grammar_spec_owned = try allocator.dupe(u8, pat);
    }

    // Map reasoning_effort (default "0.2" for responsive chat/tools, "0" if explicitly "none")
    const default_eff: []const u8 = if (grammar_kind != .none and obj.get("reasoning_effort") == null) "0" else "0.2";
    const effort_str = mapReasoningEffort(obj.get("reasoning_effort"), default_eff);

    // Track tool_call_id -> tool_name incrementally in conversation order so later turns
    // with reused IDs (e.g. `call_1`) never overwrite earlier turns' tool names!
    var call_id_to_name: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer call_id_to_name.deinit(allocator);

    // Render Inkling-2 chat prompt
    var prompt_buf: std.ArrayList(u8) = .empty;
    defer prompt_buf.deinit(allocator);
    try prompt_buf.ensureTotalCapacity(allocator, body.len + 512);

    if (tools_list.items.len > 0 and tool_choice != .none) {
        try appendToolsDeclaration(allocator, &prompt_buf, tools_list.items);
    }

    var effort_emitted = false;
    for (msgs_val.array.items) |m| {
        if (m != .object) continue;
        const role = types.getJsonString(m.object, "role") orelse "user";
        if (!effort_emitted and !std.mem.eql(u8, role, "system")) {
            try appendEffortMessage(allocator, &prompt_buf, effort_str);
            effort_emitted = true;
        }
        const role_tok = if (std.mem.eql(u8, role, "system"))
            "<|message_system|>"
        else if (std.mem.eql(u8, role, "assistant"))
            "<|message_model|>"
        else if (std.mem.eql(u8, role, "tool"))
            "<|message_tool|>"
        else
            "<|message_user|>";

        // Optional tool name header
        var header_name: []const u8 = "";
        if (std.mem.eql(u8, role, "tool")) {
            if (types.getJsonString(m.object, "name")) |nm| {
                header_name = nm;
            } else if (types.getJsonString(m.object, "tool_call_id")) |cid| {
                header_name = call_id_to_name.get(cid) orelse "";
            }
        }

        if (std.mem.eql(u8, role, "assistant")) {
            if (types.getJsonString(m.object, "reasoning_content")) |rc| {
                if (rc.len > 0) {
                    try prompt_buf.appendSlice(allocator, role_tok);
                    try prompt_buf.appendSlice(allocator, "<|content_thinking|>");
                    try prompt_buf.appendSlice(allocator, rc);
                    try prompt_buf.appendSlice(allocator, "<|end_message|>");
                }
            }
        }

        // Content (string or array of parts)
        if (m.object.get("content")) |cv| {
            switch (cv) {
                .string => |s| {
                    if (s.len > 0 or !std.mem.eql(u8, role, "assistant")) {
                        try prompt_buf.appendSlice(allocator, role_tok);
                        try prompt_buf.appendSlice(allocator, header_name);
                        try prompt_buf.appendSlice(allocator, "<|content_text|>");
                        try prompt_buf.appendSlice(allocator, s);
                        try prompt_buf.appendSlice(allocator, "<|end_message|>");
                    }
                },
                .array => |parts| {
                    for (parts.items) |part| {
                        if (part == .string) {
                            try prompt_buf.appendSlice(allocator, role_tok);
                            try prompt_buf.appendSlice(allocator, header_name);
                            try prompt_buf.appendSlice(allocator, "<|content_text|>");
                            try prompt_buf.appendSlice(allocator, part.string);
                            try prompt_buf.appendSlice(allocator, "<|end_message|>");
                        } else if (part == .object) {
                            if (types.getJsonString(part.object, "text")) |t| {
                                try prompt_buf.appendSlice(allocator, role_tok);
                                try prompt_buf.appendSlice(allocator, header_name);
                                try prompt_buf.appendSlice(allocator, "<|content_text|>");
                                try prompt_buf.appendSlice(allocator, t);
                                try prompt_buf.appendSlice(allocator, "<|end_message|>");
                            }
                        }
                    }
                },
                else => {},
            }
        }

        // Assistant historical tool_calls
        if (std.mem.eql(u8, role, "assistant")) {
            if (m.object.get("tool_calls")) |tcs| {
                if (tcs == .array) {
                    for (tcs.array.items) |tc| {
                        if (tc != .object) continue;
                        const fn_v = tc.object.get("function") orelse continue;
                        if (fn_v != .object) continue;
                        const fn_name = types.getJsonString(fn_v.object, "name") orelse continue;
                        if (types.getJsonString(tc.object, "id")) |tid| {
                            try call_id_to_name.put(allocator, tid, fn_name);
                        }
                        try prompt_buf.appendSlice(allocator, role_tok);
                        try prompt_buf.appendSlice(allocator, "<|content_invoke_tool_json|>{\"name\":");
                        try appendJsonString(allocator, &prompt_buf, fn_name);
                        try prompt_buf.appendSlice(allocator, ",\"args\":");
                        if (fn_v.object.get("arguments")) |av| {
                            if (av == .string) {
                                // Parse and re-emit canonical JSON if valid object
                                if (std.json.parseFromSlice(std.json.Value, allocator, av.string, .{})) |ap| {
                                    defer ap.deinit();
                                    try appendCanonicalJsonValue(allocator, &prompt_buf, ap.value);
                                } else |_| {
                                    try prompt_buf.appendSlice(allocator, "{}");
                                }
                            } else {
                                try appendCanonicalJsonValue(allocator, &prompt_buf, av);
                            }
                        } else {
                            try prompt_buf.appendSlice(allocator, "{}");
                        }
                        try prompt_buf.appendSlice(allocator, "}<|end_message|>");
                    }
                }
            }
            try prompt_buf.appendSlice(allocator, "<|content_model_end_sampling|>");
        }
    }
    if (!effort_emitted) {
        try appendEffortMessage(allocator, &prompt_buf, effort_str);
    }

    // Handle forced tool_choice OR direct structured output prefill & grammar trigger
    var prefill_suffix: []const u8 = "";
    var grammar_trigger: ?u32 = null;

    if (tools_list.items.len > 0 and (tool_choice == .required or tool_choice == .specific)) {
        const spec_name: ?[]const u8 = switch (tool_choice) {
            .specific => |n| n,
            else => null,
        };
        if (grammar_spec_owned) |gs| {
            allocator.free(gs);
            grammar_spec_owned = null;
        }
        grammar_spec_owned = try buildToolCallGrammarSchema(allocator, tools_list.items, spec_name);
        grammar_kind = .json_schema;
        prefill_suffix = "<|message_model|><|content_invoke_tool_json|>";
        try prompt_buf.appendSlice(allocator, prefill_suffix);
    } else if (grammar_kind != .none) {
        if (std.mem.eql(u8, effort_str, "0")) {
            // Skip thinking directly into grammar-constrained text output
            prefill_suffix = "<|message_model|><|content_text|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        } else {
            // Allow free `<|content_thinking|>`, then activate grammar automatically on `<|content_text|>`!
            grammar_trigger = tok.id_content_text;
            if (tok.id_message_model != null and tok.id_content_thinking != null) {
                prefill_suffix = "<|message_model|><|content_thinking|>";
                try prompt_buf.appendSlice(allocator, prefill_suffix);
            }
        }
    } else if (std.mem.eql(u8, effort_str, "0")) {
        if ((tools_list.items.len == 0 or tool_choice == .none) and tok.id_message_model != null and tok.id_content_text != null) {
            prefill_suffix = "<|message_model|><|content_text|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        } else if (tok.id_message_model != null) {
            prefill_suffix = "<|message_model|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        }
    } else if (tok.id_message_model != null and tok.id_content_thinking != null) {
        // Prefill deterministic Inkling-2 thinking header so Token 0 emits the first visible thinking token directly from prefill (cuts 1 full DSpark verify step off TTFT!).
        prefill_suffix = "<|message_model|><|content_thinking|>";
        try prompt_buf.appendSlice(allocator, prefill_suffix);
    }

    var live_sink_opt: ?LiveSseSink = if (live_bw) |bw|
        LiveSseSink.init(allocator, tok, bw, .openai, model_name, prefill_suffix)
    else
        null;
    defer if (live_sink_opt) |*ls| ls.deinit();

    var gen = try runChatGeneration(
        allocator,
        scheduler,
        tok,
        prompt_buf.items,
        prefill_suffix,
        model_name,
        max_tokens,
        temperature,
        top_p,
        seed,
        grammar_kind,
        grammar_spec_owned,
        grammar_trigger,
        stop_list.items,
        if (live_sink_opt) |*ls| ls else null,
    );
    defer gen.deinit(allocator);

    if (live_sink_opt) |*ls| {
        ls.flushPending();
        const live_finish_reason: []const u8 = if (ls.tool_seq > 0 or gen.parsed.tool_calls.len > 0)
            "tool_calls"
        else if (gen.hit_max_tokens)
            "length"
        else
            "stop";
        ls.finish(&gen, live_finish_reason);
        return .{ .status = .ok, .body = try allocator.alloc(u8, 0), .content_type = "text/event-stream" };
    }

    const finish_reason: []const u8 = if (gen.parsed.tool_calls.len > 0)
        "tool_calls"
    else if (gen.hit_max_tokens)
        "length"
    else
        "stop";

    if (stream) {
        return formatOpenAiSse(allocator, model_name, &gen, finish_reason);
    }

    // Build standard OpenAI `chat.completion` JSON response
    var resp_buf: std.ArrayList(u8) = .empty;
    errdefer resp_buf.deinit(allocator);
    try resp_buf.appendSlice(allocator, "{\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion\",\"created\":1764600000,\"model\":");
    try appendJsonString(allocator, &resp_buf, model_name);
    try resp_buf.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (gen.parsed.text) |txt| {
        try appendJsonString(allocator, &resp_buf, txt);
    } else if (gen.parsed.tool_calls.len > 0) {
        try resp_buf.appendSlice(allocator, "null");
    } else {
        try resp_buf.appendSlice(allocator, "\"\"");
    }
    if (gen.parsed.thinking) |thk| {
        try resp_buf.appendSlice(allocator, ",\"reasoning_content\":");
        try appendJsonString(allocator, &resp_buf, thk);
    }
    if (gen.parsed.tool_calls.len > 0) {
        try resp_buf.appendSlice(allocator, ",\"tool_calls\":[");
        for (gen.parsed.tool_calls, 0..) |tc, idx| {
            if (idx > 0) try resp_buf.append(allocator, ',');
            try resp_buf.appendSlice(allocator, "{\"id\":");
            try appendJsonString(allocator, &resp_buf, tc.id);
            try resp_buf.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
            try appendJsonString(allocator, &resp_buf, tc.name);
            try resp_buf.appendSlice(allocator, ",\"arguments\":");
            try appendJsonString(allocator, &resp_buf, tc.args_json);
            try resp_buf.appendSlice(allocator, "}}");
        }
        try resp_buf.append(allocator, ']');
    }
    try resp_buf.appendSlice(allocator, "},\"finish_reason\":");
    try appendJsonString(allocator, &resp_buf, finish_reason);
    var usage_buf: [224]u8 = undefined;
    const usage_s = try std.fmt.bufPrint(&usage_buf, "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
        gen.prompt_tokens_count,
        gen.tokens.len,
        gen.prompt_tokens_count + gen.tokens.len,
        gen.prompt_cache_hit_tokens,
    });
    try resp_buf.appendSlice(allocator, usage_s);

    return .{
        .status = .ok,
        .body = try resp_buf.toOwnedSlice(allocator),
    };
}

fn formatOpenAiSse(
    allocator: Allocator,
    model_name: []const u8,
    gen: *const GenOutput,
    finish_reason: []const u8,
) !RouteResponse {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    // Chunk 1: role + reasoning/content/tool_calls delta
    try out.appendSlice(allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":");
    try appendJsonString(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"");
    if (gen.parsed.thinking) |thk| {
        try out.appendSlice(allocator, ",\"reasoning_content\":");
        try appendJsonString(allocator, &out, thk);
    }
    if (gen.parsed.text) |txt| {
        try out.appendSlice(allocator, ",\"content\":");
        try appendJsonString(allocator, &out, txt);
    }
    if (gen.parsed.tool_calls.len > 0) {
        try out.appendSlice(allocator, ",\"tool_calls\":[");
        for (gen.parsed.tool_calls, 0..) |tc, idx| {
            if (idx > 0) try out.append(allocator, ',');
            var ibuf: [32]u8 = undefined;
            const is = try std.fmt.bufPrint(&ibuf, "{{\"index\":{d},\"id\":", .{idx});
            try out.appendSlice(allocator, is);
            try appendJsonString(allocator, &out, tc.id);
            try out.appendSlice(allocator, ",\"type\":\"function\",\"function\":{\"name\":");
            try appendJsonString(allocator, &out, tc.name);
            try out.appendSlice(allocator, ",\"arguments\":");
            try appendJsonString(allocator, &out, tc.args_json);
            try out.appendSlice(allocator, "}}");
        }
        try out.append(allocator, ']');
    }
    try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");

    // Chunk 2: finish_reason
    try out.appendSlice(allocator, "data: {\"id\":\"chatcmpl-inkling\",\"object\":\"chat.completion.chunk\",\"created\":1764600000,\"model\":");
    try appendJsonString(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
    try appendJsonString(allocator, &out, finish_reason);
    try out.appendSlice(allocator, "}]}\n\ndata: [DONE]\n\n");

    return .{
        .status = .ok,
        .body = try out.toOwnedSlice(allocator),
        .content_type = "text/event-stream",
    };
}

// ============================================================================
// 6. Anthropic Endpoint: `POST /v1/messages`
// ============================================================================

pub fn handleAnthropicMessages(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    return handleAnthropicMessagesEx(allocator, scheduler, body, null);
}

fn handleAnthropicMessagesEx(
    allocator: Allocator,
    scheduler: *Scheduler,
    body: []const u8,
    live_bw: ?*http.BodyWriter,
) !RouteResponse {
    const tok = scheduler.config.tokenizer orelse
        return anthropicError(allocator, .service_unavailable, "api_error", "tokenizer not initialized on server");

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch
        return anthropicError(allocator, .bad_request, "invalid_request_error", "invalid JSON in /v1/messages");
    defer parsed.deinit();
    if (parsed.value != .object) return anthropicError(allocator, .bad_request, "invalid_request_error", "expected JSON object");
    const obj = parsed.value.object;

    const model_name = types.getJsonString(obj, "model") orelse scheduler.config.default_model_name;
    const msgs_val = obj.get("messages") orelse return anthropicError(allocator, .bad_request, "invalid_request_error", "missing messages array");
    if (msgs_val != .array) return anthropicError(allocator, .bad_request, "invalid_request_error", "messages must be an array");

    const max_tokens: u32 = @intCast(@max(types.getJsonInt(obj, "max_tokens") orelse 512, 1));
    const temperature: f32 = @floatCast(types.getJsonFloat(obj, "temperature") orelse 0.0);
    const top_p: f32 = @floatCast(types.getJsonFloat(obj, "top_p") orelse 1.0);
    const seed: ?u64 = if (types.getJsonInt(obj, "seed")) |s| @intCast(@max(s, 0)) else null;
    const stream = types.getJsonBool(obj, "stream") orelse false;

    // Parse stop_sequences
    var stop_list: std.ArrayList([]const u8) = .empty;
    defer stop_list.deinit(allocator);
    if (obj.get("stop_sequences")) |sv| {
        if (sv == .array) {
            for (sv.array.items) |it| if (it == .string) try stop_list.append(allocator, it.string);
        }
    }

    // Parse Anthropic tools (`{name, description, input_schema}`)
    var tools_list: std.ArrayList(ToolDef) = .empty;
    defer {
        for (tools_list.items) |t| allocator.free(t.parameters_json);
        tools_list.deinit(allocator);
    }
    if (obj.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |item| {
                if (item != .object) continue;
                const name = types.getJsonString(item.object, "name") orelse continue;
                const desc = types.getJsonString(item.object, "description") orelse "";
                var pbuf: std.ArrayList(u8) = .empty;
                errdefer pbuf.deinit(allocator);
                if (item.object.get("input_schema")) |pv| {
                    try appendCanonicalJsonValue(allocator, &pbuf, pv);
                } else {
                    try pbuf.appendSlice(allocator, "{}");
                }
                try tools_list.append(allocator, .{
                    .name = name,
                    .description = desc,
                    .parameters_json = try pbuf.toOwnedSlice(allocator),
                });
            }
        }
    }

    // Parse Anthropic tool_choice (`{type: "auto" | "any" | "none" | "tool", name?: ...}`)
    var tool_choice: ToolChoice = .auto;
    if (obj.get("tool_choice")) |tcv| {
        if (tcv == .object) {
            if (types.getJsonString(tcv.object, "type")) |tct| {
                if (std.mem.eql(u8, tct, "none")) {
                    tool_choice = .none;
                } else if (std.mem.eql(u8, tct, "any")) {
                    tool_choice = .required;
                } else if (std.mem.eql(u8, tct, "tool")) {
                    if (types.getJsonString(tcv.object, "name")) |fn_name| {
                        tool_choice = .{ .specific = fn_name };
                    }
                }
            }
        }
    }

    // Parse Anthropic structured outputs (`output_config.format` or `response_format` or `grammar`)
    var grammar_kind: types.GrammarKind = .none;
    var grammar_spec_owned: ?[]u8 = null;
    defer if (grammar_spec_owned) |gs| allocator.free(gs);

    if (obj.get("output_config")) |ocv| {
        if (ocv == .object) {
            if (ocv.object.get("format")) |fv| {
                if (fv == .object) {
                    if (types.getJsonString(fv.object, "type")) |ft| {
                        if (std.mem.eql(u8, ft, "json_schema")) {
                            if (fv.object.get("schema")) |scv| {
                                var sbuf: std.ArrayList(u8) = .empty;
                                errdefer sbuf.deinit(allocator);
                                try appendCanonicalJsonValue(allocator, &sbuf, scv);
                                grammar_spec_owned = try sbuf.toOwnedSlice(allocator);
                                grammar_kind = .json_schema;
                            }
                        } else if (std.mem.eql(u8, ft, "json_object")) {
                            grammar_kind = .json_object;
                        }
                    }
                }
            }
        }
    }
    if (types.getJsonString(obj, "guided_regex") orelse types.getJsonString(obj, "grammar")) |pat| {
        if (grammar_spec_owned) |gs| {
            allocator.free(gs);
            grammar_spec_owned = null;
        }
        grammar_kind = .regex;
        grammar_spec_owned = try allocator.dupe(u8, pat);
    }

    // Map Anthropic `thinking: {type: "enabled"|"disabled", budget_tokens}` to Inkling effort
    var effort_str: []const u8 = if (grammar_kind != .none) "0" else "0.2";
    if (obj.get("thinking")) |thv| {
        if (thv == .object) {
            const tt = types.getJsonString(thv.object, "type") orelse "enabled";
            if (std.mem.eql(u8, tt, "disabled")) {
                effort_str = "0";
            } else {
                const budget = types.getJsonInt(thv.object, "budget_tokens") orelse 2048;
                effort_str = if (budget >= 4096) "0.9" else if (budget >= 1024) "0.7" else "0.2";
            }
        }
    }

    // Track tool_use_id -> tool_name incrementally in conversation order so later turns
    // with reused IDs (e.g. `toolu_1`) never corrupt earlier turns' tool_result headers
    // (which previously broke Turn-3 multi-turn prefix KV cache matching at token 312!).
    var use_id_to_name: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer use_id_to_name.deinit(allocator);

    // Render Inkling-2 chat prompt
    var prompt_buf: std.ArrayList(u8) = .empty;
    defer prompt_buf.deinit(allocator);
    try prompt_buf.ensureTotalCapacity(allocator, body.len + 512);

    if (tools_list.items.len > 0 and tool_choice != .none) {
        try appendToolsDeclaration(allocator, &prompt_buf, tools_list.items);
    }

    // Top-level Anthropic `system` prompt (string or array of text blocks)
    if (obj.get("system")) |sysv| {
        switch (sysv) {
            .string => |s| {
                if (s.len > 0) {
                    try prompt_buf.appendSlice(allocator, "<|message_system|><|content_text|>");
                    try prompt_buf.appendSlice(allocator, s);
                    try prompt_buf.appendSlice(allocator, "<|end_message|>");
                }
            },
            .array => |arr| {
                for (arr.items) |blk| {
                    if (blk == .object) {
                        if (types.getJsonString(blk.object, "text")) |t| {
                            try prompt_buf.appendSlice(allocator, "<|message_system|><|content_text|>");
                            try prompt_buf.appendSlice(allocator, t);
                            try prompt_buf.appendSlice(allocator, "<|end_message|>");
                        }
                    }
                }
            },
            else => {},
        }
    }

    try appendEffortMessage(allocator, &prompt_buf, effort_str);

    for (msgs_val.array.items) |m| {
        if (m != .object) continue;
        const role = types.getJsonString(m.object, "role") orelse "user";
        const is_asst = std.mem.eql(u8, role, "assistant");
        const role_tok = if (is_asst) "<|message_model|>" else "<|message_user|>";

        if (m.object.get("content")) |cv| {
            switch (cv) {
                .string => |s| {
                    try prompt_buf.appendSlice(allocator, role_tok);
                    try prompt_buf.appendSlice(allocator, "<|content_text|>");
                    try prompt_buf.appendSlice(allocator, s);
                    try prompt_buf.appendSlice(allocator, "<|end_message|>");
                },
                .array => |blocks| {
                    for (blocks.items) |blk| {
                        if (blk != .object) continue;
                        const bt = types.getJsonString(blk.object, "type") orelse "text";
                        if (std.mem.eql(u8, bt, "text")) {
                            const t = types.getJsonString(blk.object, "text") orelse "";
                            try prompt_buf.appendSlice(allocator, role_tok);
                            try prompt_buf.appendSlice(allocator, "<|content_text|>");
                            try prompt_buf.appendSlice(allocator, t);
                            try prompt_buf.appendSlice(allocator, "<|end_message|>");
                        } else if (std.mem.eql(u8, bt, "thinking")) {
                            const t = types.getJsonString(blk.object, "thinking") orelse "";
                            try prompt_buf.appendSlice(allocator, "<|message_model|><|content_thinking|>");
                            try prompt_buf.appendSlice(allocator, t);
                            try prompt_buf.appendSlice(allocator, "<|end_message|>");
                        } else if (std.mem.eql(u8, bt, "tool_use")) {
                            const fn_name = types.getJsonString(blk.object, "name") orelse continue;
                            if (types.getJsonString(blk.object, "id")) |uid| {
                                try use_id_to_name.put(allocator, uid, fn_name);
                            }
                            try prompt_buf.appendSlice(allocator, "<|message_model|><|content_invoke_tool_json|>{\"name\":");
                            try appendJsonString(allocator, &prompt_buf, fn_name);
                            try prompt_buf.appendSlice(allocator, ",\"args\":");
                            if (blk.object.get("input")) |iv| {
                                try appendCanonicalJsonValue(allocator, &prompt_buf, iv);
                            } else {
                                try prompt_buf.appendSlice(allocator, "{}");
                            }
                            try prompt_buf.appendSlice(allocator, "}<|end_message|>");
                        } else if (std.mem.eql(u8, bt, "tool_result")) {
                            const uid = types.getJsonString(blk.object, "tool_use_id") orelse "";
                            const fn_name = use_id_to_name.get(uid) orelse "";
                            try prompt_buf.appendSlice(allocator, "<|message_tool|>");
                            try prompt_buf.appendSlice(allocator, fn_name);
                            try prompt_buf.appendSlice(allocator, "<|content_text|>");
                            if (blk.object.get("content")) |rcv| {
                                if (rcv == .string) {
                                    try prompt_buf.appendSlice(allocator, rcv.string);
                                } else {
                                    try appendCanonicalJsonValue(allocator, &prompt_buf, rcv);
                                }
                            }
                            try prompt_buf.appendSlice(allocator, "<|end_message|>");
                        }
                    }
                },
                else => {},
            }
        }
        if (is_asst) {
            try prompt_buf.appendSlice(allocator, "<|content_model_end_sampling|>");
        }
    }

    var prefill_suffix: []const u8 = "";
    var grammar_trigger: ?u32 = null;

    if (tools_list.items.len > 0 and (tool_choice == .required or tool_choice == .specific)) {
        const spec_name: ?[]const u8 = switch (tool_choice) {
            .specific => |n| n,
            else => null,
        };
        if (grammar_spec_owned) |gs| {
            allocator.free(gs);
            grammar_spec_owned = null;
        }
        grammar_spec_owned = try buildToolCallGrammarSchema(allocator, tools_list.items, spec_name);
        grammar_kind = .json_schema;
        prefill_suffix = "<|message_model|><|content_invoke_tool_json|>";
        try prompt_buf.appendSlice(allocator, prefill_suffix);
    } else if (grammar_kind != .none) {
        if (std.mem.eql(u8, effort_str, "0")) {
            prefill_suffix = "<|message_model|><|content_text|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        } else {
            grammar_trigger = tok.id_content_text;
            if (tok.id_message_model != null and tok.id_content_thinking != null) {
                prefill_suffix = "<|message_model|><|content_thinking|>";
                try prompt_buf.appendSlice(allocator, prefill_suffix);
            }
        }
    } else if (std.mem.eql(u8, effort_str, "0")) {
        if ((tools_list.items.len == 0 or tool_choice == .none) and tok.id_message_model != null and tok.id_content_text != null) {
            prefill_suffix = "<|message_model|><|content_text|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        } else if (tok.id_message_model != null) {
            prefill_suffix = "<|message_model|>";
            try prompt_buf.appendSlice(allocator, prefill_suffix);
        }
    } else if (tok.id_message_model != null and tok.id_content_thinking != null) {
        // Prefill deterministic Inkling-2 thinking header so Token 0 emits the first visible thinking token directly from prefill (cuts 1 full DSpark verify step off TTFT!).
        prefill_suffix = "<|message_model|><|content_thinking|>";
        try prompt_buf.appendSlice(allocator, prefill_suffix);
    }

    var live_sink_opt: ?LiveSseSink = if (live_bw) |bw|
        LiveSseSink.init(allocator, tok, bw, .anthropic, model_name, prefill_suffix)
    else
        null;
    defer if (live_sink_opt) |*ls| ls.deinit();

    var gen = try runChatGeneration(
        allocator,
        scheduler,
        tok,
        prompt_buf.items,
        prefill_suffix,
        model_name,
        max_tokens,
        temperature,
        top_p,
        seed,
        grammar_kind,
        grammar_spec_owned,
        grammar_trigger,
        stop_list.items,
        if (live_sink_opt) |*ls| ls else null,
    );
    defer gen.deinit(allocator);

    if (live_sink_opt) |*ls| {
        ls.flushPending();
        const live_stop_reason: []const u8 = if (ls.tool_seq > 0 or gen.parsed.tool_calls.len > 0)
            "tool_use"
        else if (gen.hit_stop_seq != null)
            "stop_sequence"
        else if (gen.hit_max_tokens)
            "max_tokens"
        else
            "end_turn";
        ls.finish(&gen, live_stop_reason);
        return .{ .status = .ok, .body = try allocator.alloc(u8, 0), .content_type = "text/event-stream" };
    }

    const stop_reason: []const u8 = if (gen.parsed.tool_calls.len > 0)
        "tool_use"
    else if (gen.hit_stop_seq != null)
        "stop_sequence"
    else if (gen.hit_max_tokens)
        "max_tokens"
    else
        "end_turn";

    if (stream) {
        return formatAnthropicSse(allocator, model_name, &gen, stop_reason);
    }

    // Build standard Anthropic `message` JSON response
    var resp_buf: std.ArrayList(u8) = .empty;
    errdefer resp_buf.deinit(allocator);
    try resp_buf.appendSlice(allocator, "{\"id\":\"msg_inkling\",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    try appendJsonString(allocator, &resp_buf, model_name);
    try resp_buf.appendSlice(allocator, ",\"content\":[");

    var emitted_blocks: usize = 0;
    if (gen.parsed.thinking) |thk| {
        try resp_buf.appendSlice(allocator, "{\"type\":\"thinking\",\"thinking\":");
        try appendJsonString(allocator, &resp_buf, thk);
        try resp_buf.append(allocator, '}');
        emitted_blocks += 1;
    }
    if (gen.parsed.text) |txt| {
        if (emitted_blocks > 0) try resp_buf.append(allocator, ',');
        try resp_buf.appendSlice(allocator, "{\"type\":\"text\",\"text\":");
        try appendJsonString(allocator, &resp_buf, txt);
        try resp_buf.append(allocator, '}');
        emitted_blocks += 1;
    }
    for (gen.parsed.tool_calls) |tc| {
        if (emitted_blocks > 0) try resp_buf.append(allocator, ',');
        var idbuf: [32]u8 = undefined;
        const tuid = try std.fmt.bufPrint(&idbuf, "toolu_{d}", .{nextToolCallId()});
        try resp_buf.appendSlice(allocator, "{\"type\":\"tool_use\",\"id\":");
        try appendJsonString(allocator, &resp_buf, tuid);
        try resp_buf.appendSlice(allocator, ",\"name\":");
        try appendJsonString(allocator, &resp_buf, tc.name);
        try resp_buf.appendSlice(allocator, ",\"input\":");
        try resp_buf.appendSlice(allocator, if (tc.args_json.len > 0) tc.args_json else "{}");
        try resp_buf.append(allocator, '}');
        emitted_blocks += 1;
    }
    if (emitted_blocks == 0) {
        try resp_buf.appendSlice(allocator, "{\"type\":\"text\",\"text\":\"\"}");
    }

    try resp_buf.appendSlice(allocator, "],\"stop_reason\":");
    try appendJsonString(allocator, &resp_buf, stop_reason);
    try resp_buf.appendSlice(allocator, ",\"stop_sequence\":");
    if (gen.hit_stop_seq) |ss| {
        try appendJsonString(allocator, &resp_buf, ss);
    } else {
        try resp_buf.appendSlice(allocator, "null");
    }
    var ubuf: [192]u8 = undefined;
    const us = try std.fmt.bufPrint(&ubuf, ",\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}}}", .{
        gen.prompt_tokens_count,
        gen.prompt_cache_hit_tokens,
        gen.tokens.len,
    });
    try resp_buf.appendSlice(allocator, us);

    return .{
        .status = .ok,
        .body = try resp_buf.toOwnedSlice(allocator),
    };
}

fn formatAnthropicSse(
    allocator: Allocator,
    model_name: []const u8,
    gen: *const GenOutput,
    stop_reason: []const u8,
) !RouteResponse {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_inkling\",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    try appendJsonString(allocator, &out, model_name);
    var ubuf: [96]u8 = undefined;
    const us = try std.fmt.bufPrint(&ubuf, ",\"content\":[],\"stop_reason\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}\n\n", .{gen.prompt_tokens_count});
    try out.appendSlice(allocator, us);

    var bidx: usize = 0;
    if (gen.parsed.text) |txt| {
        var bbuf: [64]u8 = undefined;
        const bs = try std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n", .{bidx});
        try out.appendSlice(allocator, bs);
        const ds = try std.fmt.bufPrint(&bbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":", .{bidx});
        try out.appendSlice(allocator, ds);
        try appendJsonString(allocator, &out, txt);
        try out.appendSlice(allocator, "}}\n\n");
        const es = try std.fmt.bufPrint(&bbuf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{bidx});
        try out.appendSlice(allocator, es);
        bidx += 1;
    }
    for (gen.parsed.tool_calls) |tc| {
        var bbuf: [96]u8 = undefined;
        const bs = try std.fmt.bufPrint(&bbuf, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}\",\"name\":", .{ bidx, nextToolCallId() });
        try out.appendSlice(allocator, bs);
        try appendJsonString(allocator, &out, tc.name);
        try out.appendSlice(allocator, ",\"input\":{}}}\n\n");
        const ds = try std.fmt.bufPrint(&bbuf, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{bidx});
        try out.appendSlice(allocator, ds);
        try appendJsonString(allocator, &out, tc.args_json);
        try out.appendSlice(allocator, "}}\n\n");
        const es = try std.fmt.bufPrint(&bbuf, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{bidx});
        try out.appendSlice(allocator, es);
        bidx += 1;
    }

    try out.appendSlice(allocator, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
    try appendJsonString(allocator, &out, stop_reason);
    const md = try std.fmt.bufPrint(&ubuf, ",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{d}}}}}\n\n", .{gen.tokens.len});
    try out.appendSlice(allocator, md);
    try out.appendSlice(allocator, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");

    return .{
        .status = .ok,
        .body = try out.toOwnedSlice(allocator),
        .content_type = "text/event-stream",
    };
}

fn errorJson(allocator: Allocator, status: http.Status, msg: []const u8) !RouteResponse {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":{\"message\":");
    try appendJsonString(allocator, &out, msg);
    try out.appendSlice(allocator, ",\"type\":\"invalid_request_error\"}}");
    return .{
        .status = status,
        .body = try out.toOwnedSlice(allocator),
    };
}

fn anthropicError(allocator: Allocator, status: http.Status, err_type: []const u8, msg: []const u8) !RouteResponse {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"type\":\"error\",\"error\":{\"type\":");
    try appendJsonString(allocator, &out, err_type);
    try out.appendSlice(allocator, ",\"message\":");
    try appendJsonString(allocator, &out, msg);
    try out.appendSlice(allocator, "}}");
    return .{
        .status = status,
        .body = try out.toOwnedSlice(allocator),
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseInklingAssistantOutput splits thinking, text, and tool_calls cleanly" {
    const alloc = std.testing.allocator;
    const raw =
        "<|message_model|><|content_thinking|>Let me check the weather.<|end_message|>" ++
        "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>" ++
        "<|content_model_end_sampling|>";
    var res = try parseInklingAssistantOutput(alloc, raw, "", &.{});
    defer res.parsed.deinit(alloc);

    try std.testing.expectEqualStrings("Let me check the weather.", res.parsed.thinking.?);
    try std.testing.expect(res.parsed.text == null);
    try std.testing.expectEqual(@as(usize, 1), res.parsed.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", res.parsed.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\"}", res.parsed.tool_calls[0].args_json);
}

test "OpenAI /v1/models, /v1/chat/completions and Anthropic /v1/messages work end-to-end with mock backend" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tok = try Tokenizer.initSynthetic(alloc, 256);
    defer tok.deinit();

    // Custom mock backend returning structured Inkling tool call & JSON tokens
    const ChatMock = struct {
        tok_ptr: *const Tokenizer,

        fn sampleFn(
            ctx: *anyopaque,
            a: Allocator,
            req: *const types.ParsedSampleRequest,
            _: ?[]const u8,
            _: ?types.SoftPromptSpec,
        ) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const reply_text: []const u8 = if (req.grammar_kind == .json_schema and req.grammar_spec != null and std.mem.indexOf(u8, req.grammar_spec.?, "\"args\"") != null)
                "{\"name\":\"calc_area\",\"args\":{\"base\":10,\"height\":5}}<|end_message|><|content_model_end_sampling|>"
            else if (req.grammar_kind == .json_schema)
                "{\"answer\":42}<|end_message|><|content_model_end_sampling|>"
            else
                "<|message_model|><|content_thinking|>Thinking...<|end_message|><|message_model|><|content_text|>Hello from Inkling!<|end_message|><|content_model_end_sampling|>";

            const toks = try self.tok_ptr.encode(a, reply_text);
            defer a.free(toks);
            const lps = try a.alloc(f32, toks.len);
            defer a.free(lps);
            @memset(lps, -0.1);
            const seqs = [_]types.SampledSequence{.{
                .sequence_id = "seq-0",
                .tokens = toks,
                .logprobs = lps,
            }};
            const resp: types.SampleResponse = .{ .sequences = &seqs };
            return try std.json.Stringify.valueAlloc(a, resp, .{});
        }
        fn noopCreate(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: types.SoftPromptSpec) anyerror!void {}
        fn noopFb(_: *anyopaque, a: Allocator, _: *const types.ParsedForwardBackwardRequest, _: types.SoftPromptSpec) anyerror![]u8 {
            return a.dupe(u8, "{}");
        }
        fn noopOpt(_: *anyopaque, a: Allocator, _: *const types.ParsedOptimStepRequest, _: types.SoftPromptSpec, _: u64) anyerror![]u8 {
            return a.dupe(u8, "{}");
        }
        fn noopSave(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: bool) anyerror!u64 {
            return 0;
        }
        fn noopLoad(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: bool) anyerror!void {}
        fn noopMemR(_: *anyopaque, a: Allocator, _: []const u32, _: u32, _: ?[]const u8) anyerror![]u8 {
            return a.dupe(u8, "{}");
        }
        fn noopMemC(_: *anyopaque, a: Allocator, _: []const []const u8, _: ?[]const u8, _: []const u8) anyerror![]u8 {
            return a.dupe(u8, "{}");
        }
    };

    var cm = ChatMock{ .tok_ptr = &tok };
    const backend: sched_mod.EngineBackend = .{
        .ctx = &cm,
        .vtable = &.{
            .createModel = ChatMock.noopCreate,
            .forwardBackward = ChatMock.noopFb,
            .optimStep = ChatMock.noopOpt,
            .sample = ChatMock.sampleFn,
            .saveWeights = ChatMock.noopSave,
            .loadWeights = ChatMock.noopLoad,
            .memoryRetrieve = ChatMock.noopMemR,
            .memoryCompose = ChatMock.noopMemC,
        },
    };

    const sched = try Scheduler.init(alloc, io, backend, .{ .tokenizer = &tok });
    defer sched.deinit();

    // 1. OpenAI GET /v1/models
    {
        const r = try router_mod.dispatch(alloc, sched, .GET, "/v1/models", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "TML-d24-varloop-research") != null);
    }

    // 2. OpenAI POST /v1/chat/completions with forced tool_choice
    {
        const req_body =
            \\{"model":"thinkingmachines/TML-d24-varloop-research","messages":[{"role":"user","content":"Area of triangle base 10 height 5?"}],"tools":[{"type":"function","function":{"name":"calc_area","description":"Triangle area","parameters":{"type":"object","properties":{"base":{"type":"integer"},"height":{"type":"integer"}},"required":["base","height"]}}}],"tool_choice":{"type":"function","function":{"name":"calc_area"}}}
        ;
        const r = try router_mod.dispatch(alloc, sched, .POST, "/v1/chat/completions", req_body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"tool_calls\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"name\":\"calc_area\"") != null);
    }

    // 3. OpenAI POST /v1/chat/completions with json_schema structured output
    {
        const req_body =
            \\{"model":"thinkingmachines/TML-d24-varloop-research","messages":[{"role":"user","content":"What is 6*7?"}],"response_format":{"type":"json_schema","json_schema":{"name":"ans","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}}}}
        ;
        const r = try router_mod.dispatch(alloc, sched, .POST, "/v1/chat/completions", req_body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\\\"answer\\\":42") != null);
    }

    // 4. Anthropic POST /v1/messages with tool_choice + tool_use block
    {
        const req_body =
            \\{"model":"thinkingmachines/TML-d24-varloop-research","max_tokens":128,"messages":[{"role":"user","content":"Compute triangle area"}],"tools":[{"name":"calc_area","description":"Triangle area","input_schema":{"type":"object","properties":{"base":{"type":"integer"},"height":{"type":"integer"}},"required":["base","height"]}}],"tool_choice":{"type":"tool","name":"calc_area"}}
        ;
        const r = try router_mod.dispatch(alloc, sched, .POST, "/v1/messages", req_body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"stop_reason\":\"tool_use\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"type\":\"tool_use\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"name\":\"calc_area\"") != null);
    }

    // 5. Anthropic POST /v1/messages with thinking + text response
    {
        const req_body =
            \\{"model":"thinkingmachines/TML-d24-varloop-research","max_tokens":64,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"Say hello"}]}
        ;
        const r = try router_mod.dispatch(alloc, sched, .POST, "/v1/messages", req_body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"type\":\"thinking\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Hello from Inkling!") != null);
    }
}
