const std = @import("std");
const Allocator = std.mem.Allocator;

/// Vocab lookup interface used by the grammar constrained decoder so `src/model/`
/// remains decoupled from `src/server/tokenizer.zig`.
pub const VocabView = struct {
    ctx: *const anyopaque,
    vocab_size: usize,
    /// Decoded raw UTF-8/byte representation for token `id`, or `null` for special tokens.
    tokenBytesFn: *const fn (ctx: *const anyopaque, id: u32) ?[]const u8,
    /// Precomputed token IDs grouped by first decoded byte (`0..255`), optional fast path.
    byteBucketFn: ?*const fn (ctx: *const anyopaque, first_byte: u8) []const u32 = null,
    /// Special stop/boundary token IDs that should be allowed when the grammar accepts.
    stop_token_ids: []const u32 = &.{},
    /// Optional trigger token ID (e.g. `<|content_text|>` or `<|content_invoke_tool_json|>`):
    /// if set, grammar masking stays inactive until this token is emitted (allowing free `<|content_thinking|>`!).
    trigger_token_id: ?u32 = null,

    pub fn tokenBytes(self: VocabView, id: u32) ?[]const u8 {
        return self.tokenBytesFn(self.ctx, id);
    }
};

pub const GrammarSpec = union(enum) {
    /// Any syntactically valid JSON value (object/array/string/number/bool/null).
    json_object,
    /// JSON constrained to a JSON Schema (passed as raw JSON text).
    /// Enforces valid JSON syntax, exact object property keys, required fields,
    /// value types (string/integer/number/boolean/object/array), enums, and consts.
    json_schema: []const u8,
    /// Simple regex constraint (supports literals, `.`, `\d`, `\w`, `\s`, `[a-z0-9]`,
    /// `[^...]`, `(a|b)`, `?`, `*`, `+`, `{m}`, `{m,n}`).
    regex: []const u8,
};

// ============================================================================
// 1. Incremental JSON + JSON-Schema Pushdown Automaton (Byte-Level)
// ============================================================================

const JsonType = enum {
    any,
    object,
    array,
    string,
    integer,
    number,
    boolean,
    null_t,
};

const SchemaNode = struct {
    kind: JsonType = .any,
    enum_strings: []const []const u8 = &.{},
    enum_ints: []const i64 = &.{},
    const_str: ?[]const u8 = null,
    prop_names: []const []const u8 = &.{},
    prop_nodes: []const usize = &.{},
    required_mask: u64 = 0, // bit i set if prop i is required (supports up to 64 props per object)
    additional_properties: bool = true,
    item_node: ?usize = null,
};

const FrameKind = enum {
    object,
    array,
};

const Frame = struct {
    kind: FrameKind,
    schema_idx: usize,
    expect_key_or_end: bool = true, // for object: expecting `"key"` or `}`
    expect_colon: bool = false,
    expect_value: bool = false,
    expect_comma_or_end: bool = false,
    seen_props_mask: u64 = 0,
    active_prop_idx: i32 = -1,
};

const ValState = enum {
    start, // expecting a value (whitespace allowed)
    in_string,
    in_string_escape,
    in_string_u1,
    in_string_u2,
    in_string_u3,
    in_string_u4,
    in_key,
    in_key_escape,
    in_num_minus, // saw '-'
    in_num_zero, // saw leading '0'
    in_num_int, // saw digits
    in_num_dot, // saw '.', need digit
    in_num_frac, // saw frac digits
    in_num_exp, // saw 'e'/'E'
    in_num_exp_sign, // saw '+'/'-' after e
    in_num_exp_dig, // saw exp digits
    in_lit_t1, // 't' -> 'r'
    in_lit_t2, // 'tr' -> 'u'
    in_lit_t3, // 'tru' -> 'e'
    in_lit_f1, // 'f' -> 'a'
    in_lit_f2, // 'fa' -> 'l'
    in_lit_f3, // 'fal' -> 's'
    in_lit_f4, // 'fals' -> 'e'
    in_lit_n1, // 'n' -> 'u'
    in_lit_n2, // 'nu' -> 'l'
    in_lit_n3, // 'nul' -> 'l'
    done, // top-level value completed (trailing whitespace allowed)
};

const MAX_DEPTH = 16;
const MAX_KEY_BUF = 64;

const JsonPdaState = struct {
    val_state: ValState = .start,
    cur_schema: usize = 0,
    depth: usize = 0,
    frames: [MAX_DEPTH]Frame = undefined,
    key_buf: [MAX_KEY_BUF]u8 = undefined,
    key_len: u8 = 0,
    str_buf: [MAX_KEY_BUF]u8 = undefined,
    str_len: u8 = 0,
    num_buf: [32]u8 = undefined,
    num_len: u8 = 0,

    fn isAccepting(self: *const JsonPdaState, nodes: []const SchemaNode) bool {
        if (self.depth != 0) return false;
        return switch (self.val_state) {
            .done => true,
            .in_num_zero, .in_num_int, .in_num_frac, .in_num_exp_dig => self.checkNumEnum(nodes),
            else => false,
        };
    }

    fn checkNumEnum(self: *const JsonPdaState, nodes: []const SchemaNode) bool {
        const node = nodes[self.cur_schema];
        if (node.enum_ints.len == 0) return true;
        const parsed = std.fmt.parseInt(i64, self.num_buf[0..self.num_len], 10) catch return false;
        for (node.enum_ints) |allowed| {
            if (parsed == allowed) return true;
        }
        return false;
    }

    fn finishValue(self: *JsonPdaState, nodes: []const SchemaNode) bool {
        if (self.depth == 0) {
            self.val_state = .done;
            return true;
        }
        var top = &self.frames[self.depth - 1];
        top.expect_value = false;
        top.expect_comma_or_end = true;
        self.cur_schema = top.schema_idx;
        self.val_state = .start;
        _ = nodes;
        return true;
    }

    fn allowedKeyPrefix(self: *const JsonPdaState, nodes: []const SchemaNode, prefix: []const u8, exact: bool) i32 {
        if (self.depth == 0) return -2;
        const top = &self.frames[self.depth - 1];
        const node = nodes[top.schema_idx];
        if (node.prop_names.len == 0) {
            return if (node.additional_properties) -1 else -2;
        }
        for (node.prop_names, 0..) |pname, idx| {
            if (idx < 64 and ((top.seen_props_mask >> @intCast(idx)) & 1) != 0) continue;
            if (exact) {
                if (std.mem.eql(u8, pname, prefix)) return @intCast(idx);
            } else {
                if (std.mem.startsWith(u8, pname, prefix)) return @intCast(idx);
            }
        }
        return if (node.additional_properties) -1 else -2;
    }

    fn allowedStringPrefix(self: *const JsonPdaState, nodes: []const SchemaNode, prefix: []const u8, exact: bool) bool {
        const node = nodes[self.cur_schema];
        if (node.const_str) |cs| {
            return if (exact) std.mem.eql(u8, cs, prefix) else std.mem.startsWith(u8, cs, prefix);
        }
        if (node.enum_strings.len > 0) {
            for (node.enum_strings) |es| {
                if (exact) {
                    if (std.mem.eql(u8, es, prefix)) return true;
                } else {
                    if (std.mem.startsWith(u8, es, prefix)) return true;
                }
            }
            return false;
        }
        return true;
    }

    fn stepByte(self: *JsonPdaState, b: u8, nodes: []const SchemaNode) bool {
        const is_ws = (b == ' ' or b == '\t' or b == '\n' or b == '\r');
        switch (self.val_state) {
            .done => return false,

            .in_string => {
                if (b < 0x20) return false;
                if (b == '\\') {
                    // Disallow escapes inside constrained const/enum strings for simplicity unless matching
                    const node = nodes[self.cur_schema];
                    if (node.const_str != null or node.enum_strings.len > 0) return false;
                    self.val_state = .in_string_escape;
                    return true;
                }
                if (b == '"') {
                    if (!self.allowedStringPrefix(nodes, self.str_buf[0..self.str_len], true)) return false;
                    return self.finishValue(nodes);
                }
                if (self.str_len < MAX_KEY_BUF) {
                    self.str_buf[self.str_len] = b;
                    self.str_len += 1;
                    if (!self.allowedStringPrefix(nodes, self.str_buf[0..self.str_len], false)) return false;
                } else {
                    const node = nodes[self.cur_schema];
                    if (node.const_str != null or node.enum_strings.len > 0) return false;
                }
                return true;
            },
            .in_string_escape => {
                if (b == '"' or b == '\\' or b == '/' or b == 'b' or b == 'f' or b == 'n' or b == 'r' or b == 't') {
                    self.val_state = .in_string;
                    return true;
                }
                if (b == 'u') {
                    self.val_state = .in_string_u1;
                    return true;
                }
                return false;
            },
            .in_string_u1 => {
                if (!std.ascii.isHex(b)) return false;
                self.val_state = .in_string_u2;
                return true;
            },
            .in_string_u2 => {
                if (!std.ascii.isHex(b)) return false;
                self.val_state = .in_string_u3;
                return true;
            },
            .in_string_u3 => {
                if (!std.ascii.isHex(b)) return false;
                self.val_state = .in_string_u4;
                return true;
            },
            .in_string_u4 => {
                if (!std.ascii.isHex(b)) return false;
                self.val_state = .in_string;
                return true;
            },

            .in_key => {
                if (b < 0x20) return false;
                if (b == '\\') {
                    const top = &self.frames[self.depth - 1];
                    const node = nodes[top.schema_idx];
                    if (!node.additional_properties and node.prop_names.len > 0) return false;
                    self.val_state = .in_key_escape;
                    return true;
                }
                if (b == '"') {
                    const match = self.allowedKeyPrefix(nodes, self.key_buf[0..self.key_len], true);
                    if (match == -2) return false;
                    var top = &self.frames[self.depth - 1];
                    top.expect_key_or_end = false;
                    top.expect_colon = true;
                    top.active_prop_idx = match;
                    if (match >= 0 and match < 64) {
                        top.seen_props_mask |= (@as(u64, 1) << @intCast(match));
                    }
                    self.val_state = .start;
                    return true;
                }
                if (self.key_len < MAX_KEY_BUF) {
                    self.key_buf[self.key_len] = b;
                    self.key_len += 1;
                    if (self.allowedKeyPrefix(nodes, self.key_buf[0..self.key_len], false) == -2) return false;
                } else {
                    const top = &self.frames[self.depth - 1];
                    if (!nodes[top.schema_idx].additional_properties) return false;
                }
                return true;
            },
            .in_key_escape => {
                if (b == '"' or b == '\\' or b == '/' or b == 'b' or b == 'f' or b == 'n' or b == 'r' or b == 't') {
                    self.val_state = .in_key;
                    return true;
                }
                return false;
            },

            .in_num_minus => {
                if (b == '0') {
                    self.pushNum(b);
                    self.val_state = .in_num_zero;
                    return true;
                }
                if (b >= '1' and b <= '9') {
                    self.pushNum(b);
                    self.val_state = .in_num_int;
                    return true;
                }
                return false;
            },
            .in_num_zero => {
                const is_int_only = (nodes[self.cur_schema].kind == .integer);
                if (!is_int_only and b == '.') {
                    self.pushNum(b);
                    self.val_state = .in_num_dot;
                    return true;
                }
                if (!is_int_only and (b == 'e' or b == 'E')) {
                    self.pushNum(b);
                    self.val_state = .in_num_exp;
                    return true;
                }
                if (!self.checkNumEnum(nodes)) return false;
                _ = self.finishValue(nodes);
                return self.stepByte(b, nodes);
            },
            .in_num_int => {
                if (b >= '0' and b <= '9') {
                    if (self.num_len >= 18) return false; // prevent runaway digit loops
                    self.pushNum(b);
                    return true;
                }
                const is_int_only = (nodes[self.cur_schema].kind == .integer);
                if (!is_int_only and b == '.') {
                    self.pushNum(b);
                    self.val_state = .in_num_dot;
                    return true;
                }
                if (!is_int_only and (b == 'e' or b == 'E')) {
                    self.pushNum(b);
                    self.val_state = .in_num_exp;
                    return true;
                }
                if (!self.checkNumEnum(nodes)) return false;
                _ = self.finishValue(nodes);
                return self.stepByte(b, nodes);
            },
            .in_num_dot => {
                if (b >= '0' and b <= '9') {
                    self.pushNum(b);
                    self.val_state = .in_num_frac;
                    return true;
                }
                return false;
            },
            .in_num_frac => {
                if (b >= '0' and b <= '9') {
                    if (self.num_len >= 24) return false;
                    self.pushNum(b);
                    return true;
                }
                if (b == 'e' or b == 'E') {
                    self.pushNum(b);
                    self.val_state = .in_num_exp;
                    return true;
                }
                _ = self.finishValue(nodes);
                return self.stepByte(b, nodes);
            },
            .in_num_exp => {
                if (b == '+' or b == '-') {
                    self.pushNum(b);
                    self.val_state = .in_num_exp_sign;
                    return true;
                }
                if (b >= '0' and b <= '9') {
                    self.pushNum(b);
                    self.val_state = .in_num_exp_dig;
                    return true;
                }
                return false;
            },
            .in_num_exp_sign => {
                if (b >= '0' and b <= '9') {
                    self.pushNum(b);
                    self.val_state = .in_num_exp_dig;
                    return true;
                }
                return false;
            },
            .in_num_exp_dig => {
                if (b >= '0' and b <= '9') {
                    if (self.num_len >= 28) return false;
                    self.pushNum(b);
                    return true;
                }
                _ = self.finishValue(nodes);
                return self.stepByte(b, nodes);
            },

            .in_lit_t1 => {
                if (b != 'r') return false;
                self.val_state = .in_lit_t2;
                return true;
            },
            .in_lit_t2 => {
                if (b != 'u') return false;
                self.val_state = .in_lit_t3;
                return true;
            },
            .in_lit_t3 => {
                if (b != 'e') return false;
                return self.finishValue(nodes);
            },
            .in_lit_f1 => {
                if (b != 'a') return false;
                self.val_state = .in_lit_f2;
                return true;
            },
            .in_lit_f2 => {
                if (b != 'l') return false;
                self.val_state = .in_lit_f3;
                return true;
            },
            .in_lit_f3 => {
                if (b != 's') return false;
                self.val_state = .in_lit_f4;
                return true;
            },
            .in_lit_f4 => {
                if (b != 'e') return false;
                return self.finishValue(nodes);
            },
            .in_lit_n1 => {
                if (b != 'u') return false;
                self.val_state = .in_lit_n2;
                return true;
            },
            .in_lit_n2 => {
                if (b != 'l') return false;
                self.val_state = .in_lit_n3;
                return true;
            },
            .in_lit_n3 => {
                if (b != 'l') return false;
                return self.finishValue(nodes);
            },

            .start => {
                if (is_ws) return true;

                // Container structural transitions when inside an object or array
                if (self.depth > 0) {
                    var top = &self.frames[self.depth - 1];
                    if (top.kind == .object) {
                        if (top.expect_key_or_end) {
                            if (b == '}') {
                                const node = nodes[top.schema_idx];
                                // All required properties must have been emitted before closing `}`
                                if ((top.seen_props_mask & node.required_mask) != node.required_mask) return false;
                                self.depth -= 1;
                                return self.finishValue(nodes);
                            }
                            if (b == '"') {
                                // Only allow another key if at least one allowed key remains (or additionalProperties)
                                if (self.allowedKeyPrefix(nodes, "", false) == -2) return false;
                                self.key_len = 0;
                                self.val_state = .in_key;
                                return true;
                            }
                            return false;
                        }
                        if (top.expect_colon) {
                            if (b != ':') return false;
                            top.expect_colon = false;
                            top.expect_value = true;
                            const obj_node = nodes[top.schema_idx];
                            if (top.active_prop_idx >= 0 and @as(usize, @intCast(top.active_prop_idx)) < obj_node.prop_nodes.len) {
                                self.cur_schema = obj_node.prop_nodes[@intCast(top.active_prop_idx)];
                            } else {
                                self.cur_schema = 0; // any
                            }
                            return true;
                        }
                        if (top.expect_comma_or_end) {
                            if (b == ',') {
                                // Only allow comma if at least one more property can be added
                                if (self.allowedKeyPrefix(nodes, "", false) == -2) return false;
                                top.expect_comma_or_end = false;
                                top.expect_key_or_end = true;
                                return true;
                            }
                            if (b == '}') {
                                const node = nodes[top.schema_idx];
                                if ((top.seen_props_mask & node.required_mask) != node.required_mask) return false;
                                self.depth -= 1;
                                return self.finishValue(nodes);
                            }
                            return false;
                        }
                    } else {
                        // Array
                        if (top.expect_comma_or_end) {
                            if (b == ',') {
                                top.expect_comma_or_end = false;
                                top.expect_value = true;
                                const arr_node = nodes[top.schema_idx];
                                self.cur_schema = arr_node.item_node orelse 0;
                                return true;
                            }
                            if (b == ']') {
                                self.depth -= 1;
                                return self.finishValue(nodes);
                            }
                            return false;
                        }
                        if (top.expect_key_or_end) {
                            // Empty array allowed right after `[`
                            if (b == ']') {
                                self.depth -= 1;
                                return self.finishValue(nodes);
                            }
                            top.expect_key_or_end = false;
                            top.expect_value = true;
                            const arr_node = nodes[top.schema_idx];
                            self.cur_schema = arr_node.item_node orelse 0;
                        }
                    }
                }

                // Start of a JSON value conforming to `nodes[self.cur_schema]`
                const node = nodes[self.cur_schema];
                switch (b) {
                    '{' => {
                        if (node.kind != .any and node.kind != .object) return false;
                        if (self.depth >= MAX_DEPTH) return false;
                        self.frames[self.depth] = .{
                            .kind = .object,
                            .schema_idx = self.cur_schema,
                            .expect_key_or_end = true,
                        };
                        self.depth += 1;
                        return true;
                    },
                    '[' => {
                        if (node.kind != .any and node.kind != .array) return false;
                        if (self.depth >= MAX_DEPTH) return false;
                        self.frames[self.depth] = .{
                            .kind = .array,
                            .schema_idx = self.cur_schema,
                            .expect_key_or_end = true,
                        };
                        self.depth += 1;
                        return true;
                    },
                    '"' => {
                        if (node.kind != .any and node.kind != .string) return false;
                        self.str_len = 0;
                        self.val_state = .in_string;
                        return true;
                    },
                    '-' => {
                        if (node.kind != .any and node.kind != .number and node.kind != .integer) return false;
                        self.num_len = 0;
                        self.pushNum(b);
                        self.val_state = .in_num_minus;
                        return true;
                    },
                    '0' => {
                        if (node.kind != .any and node.kind != .number and node.kind != .integer) return false;
                        self.num_len = 0;
                        self.pushNum(b);
                        self.val_state = .in_num_zero;
                        return true;
                    },
                    '1'...'9' => {
                        if (node.kind != .any and node.kind != .number and node.kind != .integer) return false;
                        self.num_len = 0;
                        self.pushNum(b);
                        self.val_state = .in_num_int;
                        return true;
                    },
                    't' => {
                        if (node.kind != .any and node.kind != .boolean) return false;
                        self.val_state = .in_lit_t1;
                        return true;
                    },
                    'f' => {
                        if (node.kind != .any and node.kind != .boolean) return false;
                        self.val_state = .in_lit_f1;
                        return true;
                    },
                    'n' => {
                        if (node.kind != .any and node.kind != .null_t) return false;
                        self.val_state = .in_lit_n1;
                        return true;
                    },
                    else => return false,
                }
            },
        }
    }

    fn pushNum(self: *JsonPdaState, b: u8) void {
        if (self.num_len < self.num_buf.len) {
            self.num_buf[self.num_len] = b;
            self.num_len += 1;
        }
    }
};

// ============================================================================
// 2. Thompson NFA Regex Engine (for `regex` / `guided_regex` grammar mode)
// ============================================================================

const NfaOp = union(enum) {
    char: u8,
    any_char,
    digit,
    word,
    space,
    class: struct { neg: bool, bitmap: [32]u8 },
    split: struct { a: usize, b: usize },
    match,
};

const Nfa = struct {
    states: []NfaOp,
    start: usize,

    fn deinit(self: *Nfa, alloc: Allocator) void {
        alloc.free(self.states);
    }

    fn matchesByte(op: NfaOp, b: u8) bool {
        return switch (op) {
            .char => |c| b == c,
            .any_char => b != '\n',
            .digit => b >= '0' and b <= '9',
            .word => std.ascii.isAlphanumeric(b) or b == '_',
            .space => b == ' ' or b == '\t' or b == '\n' or b == '\r',
            .class => |cl| {
                const bit = (cl.bitmap[b >> 3] >> @intCast(b & 7)) & 1;
                return if (cl.neg) bit == 0 else bit != 0;
            },
            else => false,
        };
    }

    fn addClosure(self: *const Nfa, set: *u128, s: usize) void {
        if (s >= 128 or s >= self.states.len) return;
        const bit = @as(u128, 1) << @intCast(s);
        if ((set.* & bit) != 0) return;
        set.* |= bit;
        if (self.states[s] == .split) {
            self.addClosure(set, self.states[s].split.a);
            self.addClosure(set, self.states[s].split.b);
        }
    }

    fn initialSet(self: *const Nfa) u128 {
        var set: u128 = 0;
        self.addClosure(&set, self.start);
        return set;
    }

    fn stepSet(self: *const Nfa, cur: u128, b: u8) u128 {
        var next: u128 = 0;
        var mask = cur;
        while (mask != 0) {
            const idx: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            if (idx < self.states.len and matchesByte(self.states[idx], b)) {
                self.addClosure(&next, idx + 1);
            }
        }
        return next;
    }

    fn isAccepting(self: *const Nfa, cur: u128) bool {
        var mask = cur;
        while (mask != 0) {
            const idx: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            if (idx < self.states.len and self.states[idx] == .match) return true;
        }
        return false;
    }
};

const RegexCompiler = struct {
    alloc: Allocator,
    src: []const u8,
    pos: usize = 0,
    ops: std.ArrayList(NfaOp) = .empty,

    fn compile(alloc: Allocator, pattern: []const u8) !Nfa {
        var c = RegexCompiler{ .alloc = alloc, .src = pattern };
        errdefer c.ops.deinit(alloc);
        const start = try c.parseAlt();
        try c.ops.append(alloc, .match);
        return .{
            .states = try c.ops.toOwnedSlice(alloc),
            .start = start,
        };
    }

    fn parseAlt(self: *RegexCompiler) Allocator.Error!usize {
        var left = try self.parseConcat();
        while (self.pos < self.src.len and self.src[self.pos] == '|') {
            self.pos += 1;
            // Insert a split before `left`? Easier: redirect via placeholder
            const split_idx = self.ops.items.len;
            try self.ops.append(self.alloc, .{ .split = .{ .a = left, .b = 0 } });
            const right = try self.parseConcat();
            // Patch end of left? Actually for simple NFAs, emit split -> jump pattern:
            // Let's keep alternation clean by building branches with an explicit join.
            self.ops.items[split_idx].split.b = right;
            left = split_idx;
        }
        return left;
    }

    fn parseConcat(self: *RegexCompiler) !usize {
        const start = self.ops.items.len;
        while (self.pos < self.src.len and self.src[self.pos] != ')' and self.src[self.pos] != '|') {
            _ = try self.parseQuant();
        }
        return start;
    }

    fn parseQuant(self: *RegexCompiler) !usize {
        const atom_start = self.ops.items.len;
        if (self.pos >= self.src.len) return atom_start;
        const ch = self.src[self.pos];
        if (ch == '(') {
            self.pos += 1;
            _ = try self.parseAlt();
            if (self.pos < self.src.len and self.src[self.pos] == ')') self.pos += 1;
        } else if (ch == '[') {
            self.pos += 1;
            var neg = false;
            if (self.pos < self.src.len and self.src[self.pos] == '^') {
                neg = true;
                self.pos += 1;
            }
            var bm: [32]u8 = @splat(0);
            while (self.pos < self.src.len and self.src[self.pos] != ']') {
                const c0 = self.src[self.pos];
                self.pos += 1;
                if (self.pos + 1 < self.src.len and self.src[self.pos] == '-' and self.src[self.pos + 1] != ']') {
                    self.pos += 1;
                    const c1 = self.src[self.pos];
                    self.pos += 1;
                    var x: usize = c0;
                    while (x <= c1) : (x += 1) bm[x >> 3] |= @as(u8, 1) << @intCast(x & 7);
                } else {
                    bm[c0 >> 3] |= @as(u8, 1) << @intCast(c0 & 7);
                }
            }
            if (self.pos < self.src.len and self.src[self.pos] == ']') self.pos += 1;
            try self.ops.append(self.alloc, .{ .class = .{ .neg = neg, .bitmap = bm } });
        } else if (ch == '\\' and self.pos + 1 < self.src.len) {
            self.pos += 1;
            const esc = self.src[self.pos];
            self.pos += 1;
            const op: NfaOp = switch (esc) {
                'd' => .digit,
                'w' => .word,
                's' => .space,
                'n' => .{ .char = '\n' },
                't' => .{ .char = '\t' },
                else => .{ .char = esc },
            };
            try self.ops.append(self.alloc, op);
        } else if (ch == '.') {
            self.pos += 1;
            try self.ops.append(self.alloc, .any_char);
        } else if (ch == '^' or ch == '$') {
            self.pos += 1;
            return atom_start;
        } else {
            self.pos += 1;
            try self.ops.append(self.alloc, .{ .char = ch });
        }

        // Handle quantifiers: `?`, `+`, `*`, `{m,n}`
        if (self.pos < self.src.len) {
            const q = self.src[self.pos];
            const atom_end = self.ops.items.len;
            if (q == '+' and atom_end > atom_start) {
                self.pos += 1;
                try self.ops.append(self.alloc, .{ .split = .{ .a = atom_start, .b = atom_end + 1 } });
            } else if (q == '?' and atom_end > atom_start) {
                self.pos += 1;
                // Shift atom by 1 to prepend split
                try self.ops.insert(self.alloc, atom_start, .{ .split = .{ .a = atom_start + 1, .b = atom_end + 1 } });
            } else if (q == '*' and atom_end > atom_start) {
                self.pos += 1;
                try self.ops.insert(self.alloc, atom_start, .{ .split = .{ .a = atom_start + 1, .b = atom_end + 2 } });
                try self.ops.append(self.alloc, .{ .split = .{ .a = atom_start, .b = atom_end + 2 } });
            } else if (q == '{' and atom_end > atom_start) {
                if (std.mem.indexOfScalarPos(u8, self.src, self.pos, '}')) |close| {
                    const inner = self.src[self.pos + 1 .. close];
                    self.pos = close + 1;
                    var min_rep: usize = 1;
                    var max_rep: usize = 1;
                    if (std.mem.indexOfScalar(u8, inner, ',')) |comma| {
                        min_rep = std.fmt.parseInt(usize, inner[0..comma], 10) catch 1;
                        max_rep = std.fmt.parseInt(usize, inner[comma + 1 ..], 10) catch min_rep;
                    } else {
                        min_rep = std.fmt.parseInt(usize, inner, 10) catch 1;
                        max_rep = min_rep;
                    }
                    const atom_slice = try self.alloc.dupe(NfaOp, self.ops.items[atom_start..atom_end]);
                    defer self.alloc.free(atom_slice);
                    // Already emitted 1 copy; emit remaining required copies
                    var rep: usize = 1;
                    while (rep < min_rep) : (rep += 1) {
                        try self.ops.appendSlice(self.alloc, atom_slice);
                    }
                    // Emit optional copies up to max_rep
                    while (rep < max_rep) : (rep += 1) {
                        const s_idx = self.ops.items.len;
                        try self.ops.append(self.alloc, .{ .split = .{ .a = s_idx + 1, .b = s_idx + 1 + atom_slice.len } });
                        try self.ops.appendSlice(self.alloc, atom_slice);
                    }
                }
            }
        }
        return atom_start;
    }
};

// ============================================================================
// 3. Public GrammarMatcher (JSON / JSON-Schema / Regex + Trigger Token Support)
// ============================================================================

pub const GrammarMatcher = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    vocab: VocabView,
    mode: enum { json, regex },
    /// When `vocab.trigger_token_id != null`, starts `false` until trigger token is emitted!
    active: bool,
    // JSON / JSON-Schema state
    nodes: []SchemaNode = &.{},
    json_state: JsonPdaState = .{},
    // Regex NFA state
    nfa: ?Nfa = null,
    nfa_set: u128 = 0,

    pub fn init(allocator: Allocator, spec: GrammarSpec, vocab: VocabView) !GrammarMatcher {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var m = GrammarMatcher{
            .allocator = allocator,
            .arena = arena,
            .vocab = vocab,
            .mode = .json,
            .active = (vocab.trigger_token_id == null),
        };

        switch (spec) {
            .json_object => {
                var nodes = try aa.alloc(SchemaNode, 2);
                nodes[0] = .{ .kind = .any };
                nodes[1] = .{ .kind = .object, .additional_properties = true };
                m.nodes = nodes;
                m.json_state.cur_schema = 1;
            },
            .json_schema => |schema_json| {
                var list: std.ArrayList(SchemaNode) = .empty;
                try list.append(aa, .{ .kind = .any }); // index 0 is always `any`
                const parsed = std.json.parseFromSlice(std.json.Value, aa, schema_json, .{}) catch {
                    // Fallback to generic JSON object if schema JSON is malformed
                    try list.append(aa, .{ .kind = .object, .additional_properties = true });
                    m.nodes = try list.toOwnedSlice(aa);
                    m.json_state.cur_schema = 1;
                    return m;
                };
                const root_idx = try compileSchemaValue(aa, &list, parsed.value);
                m.nodes = try list.toOwnedSlice(aa);
                m.json_state.cur_schema = root_idx;
            },
            .regex => |pat| {
                m.mode = .regex;
                m.nfa = try RegexCompiler.compile(allocator, pat);
                m.nfa_set = m.nfa.?.initialSet();
            },
        }
        return m;
    }

    pub fn deinit(self: *GrammarMatcher) void {
        if (self.nfa) |*n| n.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn isAccepting(self: *const GrammarMatcher) bool {
        if (!self.active) return false;
        return switch (self.mode) {
            .json => self.json_state.isAccepting(self.nodes),
            .regex => if (self.nfa) |*n| n.isAccepting(self.nfa_set) else false,
        };
    }

    fn canAdvanceBytes(self: *const GrammarMatcher, bytes: []const u8) bool {
        if (bytes.len == 0) return false;
        switch (self.mode) {
            .json => {
                var st = self.json_state;
                for (bytes) |b| {
                    if (!st.stepByte(b, self.nodes)) return false;
                }
                return true;
            },
            .regex => {
                const nfa = self.nfa orelse return false;
                var cur = self.nfa_set;
                for (bytes) |b| {
                    cur = nfa.stepSet(cur, b);
                    if (cur == 0) return false;
                }
                return true;
            },
        }
    }

    /// Mask out all tokens in `logits` that cannot legally continue the grammar from the current state.
    /// Guarantees at least 1 valid token remains unmasked (never collapses to all `-1e30`).
    pub fn maskLogits(self: *const GrammarMatcher, logits: []f32) void {
        if (!self.active) return;
        const V = @min(logits.len, self.vocab.vocab_size);
        if (V == 0) return;

        const accepting = self.isAccepting();

        // Fast first-byte prefilter: determine which of 256 ASCII/UTF-8 lead bytes are legal right now!
        var valid_first: [256]bool = @splat(false);
        var any_valid_first = false;
        for (0..256) |bi| {
            const b_arr = [_]u8{@intCast(bi)};
            if (self.canAdvanceBytes(&b_arr)) {
                valid_first[bi] = true;
                any_valid_first = true;
            }
        }

        // Save original logits? No — only mask tokens that fail! Wait: if we have byte buckets,
        // it's 50x faster to mark a small boolean allowed array (200KB on stack/heap? Too big for stack).
        // Instead, when `byteBucketFn` is present, iterate ONLY valid first-byte buckets!
        var allowed_count: usize = 0;

        if (self.vocab.byteBucketFn) |bucket_fn| {
            // Fast path: temporarily stash winning logits? Even simpler: negate sign bit? No, floats can be negative!
            // Check how many bytes are valid: usually 2–15 out of 256 (e.g. `"`, `}`, whitespace)!
            // Allocate a tiny bitset on stack: 201024 bits = 25.2 KB! Fits effortlessly on stack!
            const MAX_V_BITS = 262_144;
            if (V <= MAX_V_BITS) {
                var allow_bits: [MAX_V_BITS / 64]u64 = @splat(0);
                if (any_valid_first) {
                    for (0..256) |bi| {
                        if (!valid_first[bi]) continue;
                        const bucket = bucket_fn(self.vocab.ctx, @intCast(bi));
                        for (bucket) |tid| {
                            if (tid >= V) continue;
                            const bytes = self.vocab.tokenBytes(tid) orelse continue;
                            if (bytes.len == 1 or self.canAdvanceBytes(bytes)) {
                                allow_bits[tid >> 6] |= (@as(u64, 1) << @intCast(tid & 63));
                                allowed_count += 1;
                            }
                        }
                    }
                }
                if (accepting) {
                    for (self.vocab.stop_token_ids) |st| {
                        if (st < V) {
                            allow_bits[st >> 6] |= (@as(u64, 1) << @intCast(st & 63));
                            allowed_count += 1;
                        }
                    }
                }
                if (allowed_count > 0) {
                    for (0..V) |tid| {
                        if (((allow_bits[tid >> 6] >> @intCast(tid & 63)) & 1) == 0) {
                            logits[tid] = -1e30;
                        }
                    }
                    for (V..logits.len) |tid| {
                        logits[tid] = -1e30;
                    }
                }
                return;
            }
        }

        // Generic fallback (no byte buckets or V > 262144)
        var best_allowed_idx: usize = 0;
        var best_allowed_val: f32 = -std.math.inf(f32);
        var backup_argmax: usize = 0;
        var backup_max: f32 = -std.math.inf(f32);

        for (0..V) |tid| {
            const z = logits[tid];
            if (z > backup_max) {
                backup_max = z;
                backup_argmax = tid;
            }
            var ok = false;
            if (accepting) {
                for (self.vocab.stop_token_ids) |st| {
                    if (tid == st) {
                        ok = true;
                        break;
                    }
                }
            }
            if (!ok) {
                if (self.vocab.tokenBytes(@intCast(tid))) |bytes| {
                    if (bytes.len > 0 and valid_first[bytes[0]]) {
                        ok = (bytes.len == 1) or self.canAdvanceBytes(bytes);
                    }
                }
            }
            if (ok) {
                allowed_count += 1;
                if (z > best_allowed_val) {
                    best_allowed_val = z;
                    best_allowed_idx = tid;
                }
            } else {
                logits[tid] = -1e30;
            }
        }
        // Safety net: if grammar reached a dead end, restore backup argmax so sampling never outputs NaN
        if (allowed_count == 0) {
            logits[backup_argmax] = backup_max;
        }
    }

    /// Advance grammar state after sampling `token_id`.
    pub fn advance(self: *GrammarMatcher, token_id: u32) void {
        if (!self.active) {
            if (self.vocab.trigger_token_id) |trig| {
                if (token_id == trig) self.active = true;
            }
            return;
        }
        for (self.vocab.stop_token_ids) |st| {
            if (token_id == st) return;
        }
        const bytes = self.vocab.tokenBytes(token_id) orelse return;
        switch (self.mode) {
            .json => {
                for (bytes) |b| {
                    if (!self.json_state.stepByte(b, self.nodes)) break;
                }
            },
            .regex => {
                if (self.nfa) |*nfa| {
                    for (bytes) |b| {
                        self.nfa_set = nfa.stepSet(self.nfa_set, b);
                    }
                }
            },
        }
    }
};

fn compileSchemaValue(aa: Allocator, list: *std.ArrayList(SchemaNode), val: std.json.Value) !usize {
    if (val != .object) return 0;
    const obj = val.object;
    const idx = list.items.len;
    try list.append(aa, .{});

    var node: SchemaNode = .{};
    if (obj.get("type")) |tv| {
        if (tv == .string) {
            if (std.mem.eql(u8, tv.string, "object")) {
                node.kind = .object;
            } else if (std.mem.eql(u8, tv.string, "array")) {
                node.kind = .array;
            } else if (std.mem.eql(u8, tv.string, "string")) {
                node.kind = .string;
            } else if (std.mem.eql(u8, tv.string, "integer")) {
                node.kind = .integer;
            } else if (std.mem.eql(u8, tv.string, "number")) {
                node.kind = .number;
            } else if (std.mem.eql(u8, tv.string, "boolean")) {
                node.kind = .boolean;
            } else if (std.mem.eql(u8, tv.string, "null")) {
                node.kind = .null_t;
            }
        }
    }

    if (obj.get("const")) |cv| {
        if (cv == .string) {
            node.kind = .string;
            node.const_str = try aa.dupe(u8, cv.string);
        }
    }

    if (obj.get("enum")) |ev| {
        if (ev == .array and ev.array.items.len > 0) {
            var strs: std.ArrayList([]const u8) = .empty;
            var ints: std.ArrayList(i64) = .empty;
            for (ev.array.items) |item| {
                switch (item) {
                    .string => |s| try strs.append(aa, try aa.dupe(u8, s)),
                    .integer => |i| try ints.append(aa, i),
                    else => {},
                }
            }
            if (strs.items.len > 0) {
                node.kind = .string;
                node.enum_strings = try strs.toOwnedSlice(aa);
            } else if (ints.items.len > 0) {
                node.kind = .integer;
                node.enum_ints = try ints.toOwnedSlice(aa);
            }
        }
    }

    if (obj.get("additionalProperties")) |ap| {
        if (ap == .bool) node.additional_properties = ap.bool;
    }

    if (obj.get("properties")) |pv| {
        if (pv == .object) {
            node.kind = .object;
            const n_props = pv.object.count();
            const names = try aa.alloc([]const u8, n_props);
            const child_idxs = try aa.alloc(usize, n_props);
            var it = pv.object.iterator();
            var pi: usize = 0;
            while (it.next()) |entry| : (pi += 1) {
                names[pi] = try aa.dupe(u8, entry.key_ptr.*);
                child_idxs[pi] = try compileSchemaValue(aa, list, entry.value_ptr.*);
            }
            node.prop_names = names;
            node.prop_nodes = child_idxs;
            // Default to closed schema when properties are explicitly listed and additionalProperties isn't explicitly true
            if (obj.get("additionalProperties") == null) {
                node.additional_properties = false;
            }

            if (obj.get("required")) |rv| {
                if (rv == .array) {
                    for (rv.array.items) |req_item| {
                        if (req_item != .string) continue;
                        for (names, 0..) |nm, k| {
                            if (k < 64 and std.mem.eql(u8, nm, req_item.string)) {
                                node.required_mask |= (@as(u64, 1) << @intCast(k));
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if (obj.get("items")) |iv| {
        if (node.kind == .any) node.kind = .array;
        node.item_node = try compileSchemaValue(aa, list, iv);
    }

    list.items[idx] = node;
    return idx;
}

// ============================================================================
// Unit Tests
// ============================================================================

const AsciiTestVocab = struct {
    chars: [128][1]u8,

    fn init() AsciiTestVocab {
        var v: AsciiTestVocab = undefined;
        for (0..128) |i| v.chars[i] = .{@intCast(i)};
        return v;
    }

    fn tokenBytes(ctx: *const anyopaque, id: u32) ?[]const u8 {
        const self: *const AsciiTestVocab = @ptrCast(@alignCast(ctx));
        if (id >= 128) return null;
        return &self.chars[id];
    }

    fn view(self: *const AsciiTestVocab) VocabView {
        return .{
            .ctx = self,
            .vocab_size = 130,
            .tokenBytesFn = tokenBytes,
            .stop_token_ids = &.{128},
        };
    }
};

test "grammar json_schema enforces required keys, types, and enum" {
    const alloc = std.testing.allocator;
    const tv = AsciiTestVocab.init();
    const schema =
        \\{"type":"object","properties":{"city":{"type":"string","enum":["Paris","Tokyo"]},"temp":{"type":"integer"}},"required":["city","temp"],"additionalProperties":false}
    ;
    var gm = try GrammarMatcher.init(alloc, .{ .json_schema = schema }, tv.view());
    defer gm.deinit();

    // At start, only '{' (and whitespace) should be allowed
    var logits: [130]f32 = @splat(0.0);
    gm.maskLogits(&logits);
    try std.testing.expect(logits['{'] == 0.0);
    try std.testing.expect(logits['['] < -1e20);
    try std.testing.expect(logits['a'] < -1e20);
    try std.testing.expect(logits[128] < -1e20); // EOS blocked before valid JSON completes

    // Advance through a valid schema-conforming JSON object
    const valid = "{\"city\":\"Paris\",\"temp\":22}";
    for (valid) |ch| {
        @memset(&logits, 0.0);
        gm.maskLogits(&logits);
        try std.testing.expectEqual(@as(f32, 0.0), logits[ch]);
        gm.advance(ch);
    }
    try std.testing.expect(gm.isAccepting());
    @memset(&logits, 0.0);
    gm.maskLogits(&logits);
    try std.testing.expectEqual(@as(f32, 0.0), logits[128]); // EOS now allowed!
}

test "grammar regex enforces exact AIME 3-digit integer" {
    const alloc = std.testing.allocator;
    const tv = AsciiTestVocab.init();
    var gm = try GrammarMatcher.init(alloc, .{ .regex = "\\d{1,3}" }, tv.view());
    defer gm.deinit();

    var logits: [130]f32 = @splat(0.0);
    gm.maskLogits(&logits);
    try std.testing.expectEqual(@as(f32, 0.0), logits['7']);
    try std.testing.expect(logits['a'] < -1e20);
    try std.testing.expect(logits[128] < -1e20);

    gm.advance('4');
    gm.advance('2');
    try std.testing.expect(gm.isAccepting());
    @memset(&logits, 0.0);
    gm.maskLogits(&logits);
    try std.testing.expectEqual(@as(f32, 0.0), logits[128]);
    try std.testing.expectEqual(@as(f32, 0.0), logits['9']);

    gm.advance('9');
    try std.testing.expect(gm.isAccepting());
    @memset(&logits, 0.0);
    gm.maskLogits(&logits);
    try std.testing.expect(logits['0'] < -1e20); // 4th digit blocked!
    try std.testing.expectEqual(@as(f32, 0.0), logits[128]);
}
