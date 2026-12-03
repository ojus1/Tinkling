const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("tinker_types.zig");
const tok_mod = @import("tokenizer.zig");

/// Pluggable execution backend driven exclusively from the Scheduler's single
/// dedicated GPU worker thread (never concurrently from multiple threads).
pub const EngineBackend = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        createModel: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            model_id: []const u8,
            base_model: []const u8,
            spec: types.SoftPromptSpec,
        ) anyerror!void,

        forwardBackward: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            req: *const types.ParsedForwardBackwardRequest,
            spec: types.SoftPromptSpec,
        ) anyerror![]u8,

        optimStep: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            req: *const types.ParsedOptimStepRequest,
            spec: types.SoftPromptSpec,
            step_index: u64,
        ) anyerror![]u8,

        sample: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            req: *const types.ParsedSampleRequest,
            resolved_model_id: ?[]const u8,
            spec: ?types.SoftPromptSpec,
        ) anyerror![]u8,

        saveWeights: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            model_id: []const u8,
            tinker_path: []const u8,
            for_sampler: bool,
        ) anyerror!u64,

        loadWeights: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            model_id: []const u8,
            tinker_path: []const u8,
            load_optimizer: bool,
        ) anyerror!void,

        memoryRetrieve: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            query_tokens: []const u32,
            top_k: u32,
            mode: ?[]const u8,
        ) anyerror![]u8,

        memoryCompose: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            memory_ids: []const []const u8,
            target_model_id: ?[]const u8,
            mode: []const u8,
        ) anyerror![]u8,
    };
};

pub const FutureState = enum {
    pending,
    completed,
    failed,
};

pub const FutureEntry = struct {
    request_id: []u8,
    sampling_session_id: ?[]u8 = null,
    state: FutureState = .pending,
    result_json: ?[]u8 = null,
    error_msg: ?[]u8 = null,
    completion_seq: u64 = 0,
    uncompressed_size: usize = 0,

    pub fn deinit(self: *FutureEntry, allocator: Allocator) void {
        allocator.free(self.request_id);
        if (self.sampling_session_id) |s| allocator.free(s);
        if (self.result_json) |j| allocator.free(j);
        if (self.error_msg) |e| allocator.free(e);
    }
};

pub const SessionRecord = struct {
    session_id: []u8,
    sdk_version: []u8,
    last_heartbeat_ms: i64,

    pub fn deinit(self: *SessionRecord, allocator: Allocator) void {
        allocator.free(self.session_id);
        allocator.free(self.sdk_version);
    }
};

pub const ModelRecord = struct {
    model_id: []u8,
    session_id: []u8,
    base_model: []u8,
    adapter_name: []u8,
    spec: types.SoftPromptSpec,
    step_count: u64 = 0,

    pub fn deinit(self: *ModelRecord, allocator: Allocator) void {
        allocator.free(self.model_id);
        allocator.free(self.session_id);
        allocator.free(self.base_model);
        allocator.free(self.adapter_name);
    }
};

pub const SamplingSessionRecord = struct {
    sampling_session_id: []u8,
    session_id: []u8,
    base_model: []u8,
    model_path: ?[]u8 = null,
    model_id: ?[]u8 = null,
    client_counter: u32 = 0,

    pub fn deinit(self: *SamplingSessionRecord, allocator: Allocator) void {
        allocator.free(self.sampling_session_id);
        allocator.free(self.session_id);
        allocator.free(self.base_model);
        if (self.model_path) |p| allocator.free(p);
        if (self.model_id) |m| allocator.free(m);
    }
};

pub const CheckpointRecord = struct {
    checkpoint_id: []u8,
    checkpoint_type: []u8,
    model_id: []u8,
    tinker_path: []u8,
    time_iso: []u8,
    base_model: []u8,
    size_bytes: u64,

    pub fn deinit(self: *CheckpointRecord, allocator: Allocator) void {
        allocator.free(self.checkpoint_id);
        allocator.free(self.checkpoint_type);
        allocator.free(self.model_id);
        allocator.free(self.tinker_path);
        allocator.free(self.time_iso);
        allocator.free(self.base_model);
    }
};

pub const CompletionEvent = struct {
    seq: u64,
    request_id: []u8,
    sampling_session_id: ?[]u8,
    failed: bool,
    payload_size: usize,

    pub fn deinit(self: *CompletionEvent, allocator: Allocator) void {
        allocator.free(self.request_id);
        if (self.sampling_session_id) |s| allocator.free(s);
    }
};

pub const JobPayload = union(enum) {
    forward_backward: types.ParsedForwardBackwardRequest,
    optim_step: types.ParsedOptimStepRequest,
    sample: types.ParsedSampleRequest,
    save_weights: types.ParsedSaveWeightsRequest,
    load_weights: types.ParsedLoadWeightsRequest,

    pub fn deinit(self: *JobPayload, allocator: Allocator) void {
        switch (self.*) {
            .forward_backward => |*r| r.deinit(allocator),
            .optim_step => |*r| r.deinit(allocator),
            .sample => |*r| r.deinit(allocator),
            .save_weights => |*r| r.deinit(allocator),
            .load_weights => |*r| r.deinit(allocator),
        }
    }
};

pub const QueuedJob = struct {
    request_id: []u8,
    payload: JobPayload,

    pub fn deinit(self: *QueuedJob, allocator: Allocator) void {
        allocator.free(self.request_id);
        self.payload.deinit(allocator);
    }
};

pub const RetrieveOutcome = union(enum) {
    pending: []u8, // TryAgainResponse JSON
    completed: []u8, // Final response JSON
    failed: []u8, // RequestFailedResponse JSON
    not_found,
};

pub const SchedulerConfig = struct {
    default_pinned_prefix_swa: bool = false,
    default_loopcd: bool = false,
    synthetic_test: bool = false,
    enable_igpu: bool = false,
    retry_after_ms: u32 = 200,
    tokenizer: ?*const tok_mod.Tokenizer = null,
    default_model_name: []const u8 = "thinkingmachines/TML-d24-varloop-research",
};

/// Thread-safe FIFO GPU job scheduler + Future & session registry.
pub const Scheduler = struct {
    allocator: Allocator,
    io: std.Io,
    backend: EngineBackend,
    config: SchedulerConfig,

    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    shutdown: bool = false,
    worker_thread: ?std.Thread = null,

    next_id: u64 = 1,
    completion_cursor: u64 = 0,

    // FIFO queue implemented as ArrayList + head cursor for O(1) amortized pop.
    queue: std.ArrayList(QueuedJob) = .empty,
    queue_head: usize = 0,

    sessions: std.StringHashMapUnmanaged(SessionRecord) = .empty,
    models: std.StringHashMapUnmanaged(ModelRecord) = .empty,
    sampling_sessions: std.StringHashMapUnmanaged(SamplingSessionRecord) = .empty,
    checkpoints: std.ArrayList(CheckpointRecord) = .empty,
    futures: std.StringHashMapUnmanaged(FutureEntry) = .empty,
    completions: std.ArrayList(CompletionEvent) = .empty,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        backend: EngineBackend,
        config: SchedulerConfig,
    ) !*Scheduler {
        const self = try allocator.create(Scheduler);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .backend = backend,
            .config = config,
        };
        errdefer allocator.destroy(self);

        self.worker_thread = try std.Thread.spawn(.{}, workerLoop, .{self});
        return self;
    }

    pub fn deinit(self: *Scheduler) void {
        // Signal worker to exit and join it before freeing maps.
        self.mutex.lockUncancelable(self.io);
        self.shutdown = true;
        self.cond.broadcast(self.io);
        self.done_cond.broadcast(self.io);
        self.mutex.unlock(self.io);

        if (self.worker_thread) |t| {
            t.join();
            self.worker_thread = null;
        }

        for (self.queue.items[self.queue_head..]) |*job| {
            job.deinit(self.allocator);
        }
        self.queue.deinit(self.allocator);

        var sess_it = self.sessions.valueIterator();
        while (sess_it.next()) |s| s.deinit(self.allocator);
        self.sessions.deinit(self.allocator);

        var mod_it = self.models.valueIterator();
        while (mod_it.next()) |m| m.deinit(self.allocator);
        self.models.deinit(self.allocator);

        var samp_it = self.sampling_sessions.valueIterator();
        while (samp_it.next()) |s| s.deinit(self.allocator);
        self.sampling_sessions.deinit(self.allocator);

        for (self.checkpoints.items) |*c| c.deinit(self.allocator);
        self.checkpoints.deinit(self.allocator);

        var fut_it = self.futures.valueIterator();
        while (fut_it.next()) |f| f.deinit(self.allocator);
        self.futures.deinit(self.allocator);

        for (self.completions.items) |*ev| ev.deinit(self.allocator);
        self.completions.deinit(self.allocator);

        self.allocator.destroy(self);
    }

    fn allocIdLocked(self: *Scheduler, prefix: []const u8) ![]u8 {
        const id = self.next_id;
        self.next_id += 1;
        return std.fmt.allocPrint(self.allocator, "{s}-{d:0>6}", .{ prefix, id });
    }

    fn nowMs(self: *Scheduler) i64 {
        return std.Io.Timestamp.now(self.io, .real).toMilliseconds();
    }

    // -----------------------------------------------------------------------
    // Synchronous Metadata Endpoints (sessions, models, sampling sessions)
    // -----------------------------------------------------------------------

    pub fn createSession(self: *Scheduler, sdk_version: []const u8) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const sid = try self.allocIdLocked("sess");
        var owns_entry = true;
        errdefer if (owns_entry) self.allocator.free(sid);
        const ver = try self.allocator.dupe(u8, sdk_version);
        errdefer if (owns_entry) self.allocator.free(ver);

        try self.sessions.put(self.allocator, sid, .{
            .session_id = sid,
            .sdk_version = ver,
            .last_heartbeat_ms = self.nowMs(),
        });
        owns_entry = false;
        return self.allocator.dupe(u8, sid);
    }

    pub fn heartbeatSession(self: *Scheduler, session_id: []const u8) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.sessions.getPtr(session_id)) |sess| {
            sess.last_heartbeat_ms = self.nowMs();
            return true;
        }
        return false;
    }

    pub fn createModel(self: *Scheduler, req: types.ParsedCreateModelRequest) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const mid = try self.allocIdLocked("model");
        var owns_entry = true;
        errdefer if (owns_entry) self.allocator.free(mid);
        const sid = try self.allocator.dupe(u8, req.session_id);
        errdefer if (owns_entry) self.allocator.free(sid);
        const base = try self.allocator.dupe(u8, req.base_model);
        errdefer if (owns_entry) self.allocator.free(base);
        const adapter = try self.allocator.dupe(u8, req.spec.adapter);
        errdefer if (owns_entry) self.allocator.free(adapter);

        var spec = req.spec;
        spec.adapter = adapter;

        try self.backend.vtable.createModel(self.backend.ctx, self.allocator, mid, base, spec);

        try self.models.put(self.allocator, mid, .{
            .model_id = mid,
            .session_id = sid,
            .base_model = base,
            .adapter_name = adapter,
            .spec = spec,
            .step_count = 0,
        });
        owns_entry = false;
        return self.allocator.dupe(u8, mid);
    }

    pub fn getModelInfoJson(self: *Scheduler, allocator: Allocator, model_id: []const u8) !?[]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const m = self.models.get(model_id) orelse return null;
        const resp: types.GetInfoResponse = .{
            .model_id = m.model_id,
            .model_name = m.base_model,
            .base_model = m.base_model,
            .is_lora = true,
            .lora_rank = m.spec.lora_rank,
            .model_data = .{
                .model_name = m.base_model,
                .tokenizer_id = m.base_model,
                .adapter = m.adapter_name,
                .mode = m.spec.mode.toString(),
                .num_tokens = m.spec.num_tokens,
                .optimizer = m.spec.optimizer.toString(),
                .pinned_prefix_swa = m.spec.pinned_prefix_swa,
                .is_varloop = m.spec.is_varloop,
                .num_passes = m.spec.num_passes,
            },
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    pub fn createSamplingSession(
        self: *Scheduler,
        session_id: []const u8,
        base_model: ?[]const u8,
        model_path: ?[]const u8,
    ) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const ssid = try self.allocIdLocked("samp");
        var owns_entry = true;
        errdefer if (owns_entry) self.allocator.free(ssid);
        const sid = try self.allocator.dupe(u8, session_id);
        errdefer if (owns_entry) self.allocator.free(sid);
        const bm = try self.allocator.dupe(u8, base_model orelse "thinkingmachines/Inkling-2-Mini");
        errdefer if (owns_entry) self.allocator.free(bm);
        const mp = if (model_path) |p| try self.allocator.dupe(u8, p) else null;
        errdefer if (owns_entry) if (mp) |p| self.allocator.free(p);

        var linked_model_id: ?[]u8 = null;
        if (model_path) |p| {
            // Parse model_id out of `tinker://<model_id>/...` if present.
            if (extractModelIdFromTinkerPath(p)) |mid| {
                linked_model_id = try self.allocator.dupe(u8, mid);
            }
        }
        errdefer if (owns_entry) if (linked_model_id) |m| self.allocator.free(m);

        try self.sampling_sessions.put(self.allocator, ssid, .{
            .sampling_session_id = ssid,
            .session_id = sid,
            .base_model = bm,
            .model_path = mp,
            .model_id = linked_model_id,
            .client_counter = 0,
        });
        owns_entry = false;
        return self.allocator.dupe(u8, ssid);
    }

    pub fn joinSamplingSession(self: *Scheduler, sampling_session_id: []const u8) ?u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.sampling_sessions.getPtr(sampling_session_id)) |ss| {
            ss.client_counter += 1;
            return ss.client_counter;
        }
        return null;
    }

    pub fn copyWeights(self: *Scheduler, source_path: []const u8, session_id: ?[]const u8) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const copy_id = try self.allocIdLocked("copy");
        defer self.allocator.free(copy_id);
        const owner = session_id orelse (extractModelIdFromTinkerPath(source_path) orelse "copied");
        const dest_path = try std.fmt.allocPrint(self.allocator, "tinker://{s}/weights/{s}", .{ owner, copy_id });
        errdefer self.allocator.free(dest_path);

        var src_size: u64 = 0;
        var base_model: []const u8 = "thinkingmachines/Inkling-2-Mini";
        for (self.checkpoints.items) |c| {
            if (std.mem.eql(u8, c.tinker_path, source_path)) {
                src_size = c.size_bytes;
                base_model = c.base_model;
                break;
            }
        }

        try self.checkpoints.append(self.allocator, .{
            .checkpoint_id = try self.allocator.dupe(u8, copy_id),
            .checkpoint_type = try self.allocator.dupe(u8, "training"),
            .model_id = try self.allocator.dupe(u8, owner),
            .tinker_path = try self.allocator.dupe(u8, dest_path),
            .time_iso = try self.allocator.dupe(u8, "2026-12-01T00:00:00Z"),
            .base_model = try self.allocator.dupe(u8, base_model),
            .size_bytes = src_size,
        });
        return dest_path;
    }

    pub fn listCheckpointsJson(self: *Scheduler, allocator: Allocator, training_run_id: []const u8) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var list: std.ArrayList(types.CheckpointInfo) = .empty;
        defer list.deinit(allocator);

        for (self.checkpoints.items) |c| {
            if (training_run_id.len == 0 or std.mem.eql(u8, c.model_id, training_run_id)) {
                try list.append(allocator, .{
                    .checkpoint_id = c.checkpoint_id,
                    .checkpoint_type = c.checkpoint_type,
                    .time = c.time_iso,
                    .tinker_path = c.tinker_path,
                    .size_bytes = c.size_bytes,
                    .public = false,
                    .base_model = c.base_model,
                });
            }
        }

        const resp: types.CheckpointsListResponse = .{
            .checkpoints = list.items,
            .cursor = null,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    // -----------------------------------------------------------------------
    // Asynchronous GPU Job Submission (returns UntypedAPIFuture immediately!)
    // -----------------------------------------------------------------------

    /// Registers an already-completed future (used by synchronous endpoints that the
    /// official Tinker SDK expects to return an `UntypedAPIFuture`, e.g. `create_model`, `unload_model`).
    pub fn registerCompletedFuture(self: *Scheduler, result_json_slice: []const u8) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const req_id = try self.allocIdLocked("req");
        errdefer self.allocator.free(req_id);

        var owns_fut = true;
        const fut_key = try self.allocator.dupe(u8, req_id);
        errdefer if (owns_fut) self.allocator.free(fut_key);

        const json_owned = try self.allocator.dupe(u8, result_json_slice);
        errdefer if (owns_fut) self.allocator.free(json_owned);

        self.completion_cursor += 1;
        const seq = self.completion_cursor;

        try self.futures.put(self.allocator, fut_key, .{
            .request_id = fut_key,
            .sampling_session_id = null,
            .state = .completed,
            .result_json = json_owned,
            .completion_seq = seq,
            .uncompressed_size = json_owned.len,
        });
        owns_fut = false;

        if (self.allocator.dupe(u8, req_id)) |comp_id| {
            self.completions.append(self.allocator, .{
                .seq = seq,
                .request_id = comp_id,
                .sampling_session_id = null,
                .failed = false,
                .payload_size = json_owned.len,
            }) catch {
                self.allocator.free(comp_id);
            };
        } else |_| {}

        return req_id;
    }

    pub fn submitJob(
        self: *Scheduler,
        payload: JobPayload,
        sampling_session_id: ?[]const u8,
    ) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const req_id = try self.allocIdLocked("req");
        errdefer self.allocator.free(req_id);

        var owns_fut = true;
        const fut_key = try self.allocator.dupe(u8, req_id);
        errdefer if (owns_fut) self.allocator.free(fut_key);
        const fut_ssid = if (sampling_session_id) |s| try self.allocator.dupe(u8, s) else null;
        errdefer if (owns_fut) if (fut_ssid) |s| self.allocator.free(s);

        const job_req_id = try self.allocator.dupe(u8, req_id);
        errdefer self.allocator.free(job_req_id);

        try self.futures.ensureUnusedCapacity(self.allocator, 1);
        try self.queue.ensureUnusedCapacity(self.allocator, 1);

        self.futures.putAssumeCapacity(fut_key, .{
            .request_id = fut_key,
            .sampling_session_id = fut_ssid,
            .state = .pending,
        });
        owns_fut = false;

        self.queue.appendAssumeCapacity(.{
            .request_id = job_req_id,
            .payload = payload,
        });

        self.cond.signal(self.io);
        return req_id;
    }

    /// Non-blocking future poll used by unit tests.
    pub fn retrieveFuture(self: *Scheduler, allocator: Allocator, request_id: []const u8) !RetrieveOutcome {
        return self.retrieveFutureWait(allocator, request_id, 0);
    }

    /// Long-polling future retrieval used by HTTP `/api/v1/retrieve_future`.
    /// Waits up to `max_wait_ms` for a pending future to finish before returning `TryAgainResponse`.
    pub fn retrieveFutureWait(self: *Scheduler, allocator: Allocator, request_id: []const u8, max_wait_ms: u64) !RetrieveOutcome {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const deadline_ns: i96 = if (max_wait_ms > 0)
            std.Io.Timestamp.now(self.io, .awake).nanoseconds + @as(i96, @intCast(max_wait_ms)) * 1_000_000
        else
            0;

        while (true) {
            const entry = self.futures.get(request_id) orelse return .not_found;
            switch (entry.state) {
                .pending => {
                    if (max_wait_ms > 0 and !self.shutdown) {
                        const now_ns = std.Io.Timestamp.now(self.io, .awake).nanoseconds;
                        if (now_ns < deadline_ns) {
                            const rem_ns: i64 = @intCast(@min(deadline_ns - now_ns, 250_000_000));
                            self.done_cond.waitTimeout(self.io, &self.mutex, .{ .duration = .{ .raw = .{ .nanoseconds = rem_ns }, .clock = .awake } }) catch {};
                            continue;
                        }
                    }
                    const resp: types.TryAgainResponse = .{
                        .request_id = entry.request_id,
                        .queue_state = "active",
                        .retry_after_ms = self.config.retry_after_ms,
                    };
                    return .{ .pending = try std.json.Stringify.valueAlloc(allocator, resp, .{}) };
                },
                .completed => {
                    const json_bytes = entry.result_json orelse "{}";
                    return .{ .completed = try allocator.dupe(u8, json_bytes) };
                },
                .failed => {
                    const resp: types.RequestFailedResponse = .{
                        .@"error" = entry.error_msg orelse "internal error",
                        .category = "Server",
                    };
                    return .{ .failed = try std.json.Stringify.valueAlloc(allocator, resp, .{}) };
                },
            }
        }
    }

    /// Batch non-blocking future poll used by `/api/v1/retrieve_futures`.
    pub fn retrieveFuturesJson(
        self: *Scheduler,
        allocator: Allocator,
        sampling_session_id: ?[]const u8,
        prev_cursor: u64,
        retrieved_request_ids: []const []const u8,
    ) ![]u8 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        // Trim already-acknowledged future payloads
        for (retrieved_request_ids) |rid| {
            if (self.futures.fetchRemove(rid)) |kv| {
                var val = kv.value;
                val.deinit(self.allocator);
            }
        }

        var items: std.ArrayList(types.FutureCompletionItem) = .empty;
        defer items.deinit(allocator);

        var max_seq = prev_cursor;
        for (self.completions.items) |ev| {
            if (ev.seq <= prev_cursor) continue;
            if (sampling_session_id) |want_ss| {
                const got_ss = ev.sampling_session_id orelse continue;
                if (!std.mem.eql(u8, want_ss, got_ss)) continue;
            }
            try items.append(allocator, .{
                .state = if (ev.failed) "failed" else "finished",
                .request_id = ev.request_id,
                .response_payload_uncompressed_size = if (ev.failed) null else ev.payload_size,
            });
            if (ev.seq > max_seq) max_seq = ev.seq;
        }

        const resp: types.FuturesRetrieveResponse = .{
            .completions = items.items,
            .cursor = max_seq,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    /// Synchronous ELM/CSPD memory endpoints (CPU AVX2 / iGPU Vulkan off-critical-path).
    pub fn memoryRetrieve(
        self: *Scheduler,
        allocator: Allocator,
        query_tokens: []const u32,
        top_k: u32,
        mode: ?[]const u8,
    ) ![]u8 {
        return self.backend.vtable.memoryRetrieve(self.backend.ctx, allocator, query_tokens, top_k, mode);
    }

    pub fn memoryCompose(
        self: *Scheduler,
        allocator: Allocator,
        memory_ids: []const []const u8,
        target_model_id: ?[]const u8,
        mode: []const u8,
    ) ![]u8 {
        return self.backend.vtable.memoryCompose(self.backend.ctx, allocator, memory_ids, target_model_id, mode);
    }

    // -----------------------------------------------------------------------
    // Dedicated Single GPU Worker Thread
    // -----------------------------------------------------------------------

    fn workerLoop(self: *Scheduler) void {
        while (true) {
            var job: QueuedJob = blk: {
                self.mutex.lockUncancelable(self.io);
                defer self.mutex.unlock(self.io);

                while (self.queue_head >= self.queue.items.len and !self.shutdown) {
                    self.cond.waitUncancelable(self.io, &self.mutex);
                }
                if (self.shutdown and self.queue_head >= self.queue.items.len) {
                    return;
                }

                const popped = self.queue.items[self.queue_head];
                self.queue_head += 1;
                if (self.queue_head >= self.queue.items.len) {
                    self.queue.clearRetainingCapacity();
                    self.queue_head = 0;
                }
                break :blk popped;
            };
            defer job.deinit(self.allocator);

            const exec_res = self.executeJob(&job);
            self.finishFuture(job.request_id, exec_res);
        }
    }

    fn executeJob(self: *Scheduler, job: *QueuedJob) anyerror![]u8 {
        switch (job.payload) {
            .forward_backward => |*req| {
                const spec = self.lookupModelSpec(req.model_id) orelse return error.ModelNotFound;
                return try self.backend.vtable.forwardBackward(self.backend.ctx, self.allocator, req, spec);
            },
            .optim_step => |*req| {
                const info = self.bumpModelStep(req.model_id) orelse return error.ModelNotFound;
                return try self.backend.vtable.optimStep(self.backend.ctx, self.allocator, req, info.spec, info.step);
            },
            .sample => |*req| {
                const resolved = self.resolveSampleModel(req);
                defer if (resolved.model_id) |m| self.allocator.free(m);
                return try self.backend.vtable.sample(self.backend.ctx, self.allocator, req, resolved.model_id, resolved.spec);
            },
            .save_weights => |*req| {
                const ckpt_name = req.path orelse blk: {
                    self.mutex.lockUncancelable(self.io);
                    defer self.mutex.unlock(self.io);
                    const id = self.next_id;
                    self.next_id += 1;
                    break :blk try std.fmt.allocPrint(self.allocator, "step-{d:0>6}", .{id});
                };
                defer if (req.path == null) self.allocator.free(ckpt_name);

                const seg = if (req.for_sampler) "sampler_weights" else "weights";
                const tinker_path = if (std.mem.startsWith(u8, ckpt_name, "tinker://"))
                    try self.allocator.dupe(u8, ckpt_name)
                else
                    try std.fmt.allocPrint(self.allocator, "tinker://{s}/{s}/{s}", .{ req.model_id, seg, ckpt_name });
                defer self.allocator.free(tinker_path);

                const size_bytes = try self.backend.vtable.saveWeights(
                    self.backend.ctx,
                    self.allocator,
                    req.model_id,
                    tinker_path,
                    req.for_sampler,
                );

                // Register checkpoint and optionally sampling session
                var sampler_sid: ?[]u8 = null;
                defer if (sampler_sid) |s| self.allocator.free(s);

                {
                    self.mutex.lockUncancelable(self.io);
                    defer self.mutex.unlock(self.io);

                    const base_model = if (self.models.get(req.model_id)) |m| m.base_model else "thinkingmachines/Inkling-2-Mini";
                    const sess_id = if (self.models.get(req.model_id)) |m| m.session_id else "sess-default";

                    try self.checkpoints.append(self.allocator, .{
                        .checkpoint_id = try self.allocator.dupe(u8, ckpt_name),
                        .checkpoint_type = try self.allocator.dupe(u8, if (req.for_sampler) "sampler" else "training"),
                        .model_id = try self.allocator.dupe(u8, req.model_id),
                        .tinker_path = try self.allocator.dupe(u8, tinker_path),
                        .time_iso = try self.allocator.dupe(u8, "2026-12-01T00:00:00Z"),
                        .base_model = try self.allocator.dupe(u8, base_model),
                        .size_bytes = size_bytes,
                    });

                    if (req.for_sampler and req.sampling_session_seq_id != null) {
                        const ssid = try self.allocIdLocked("samp");
                        try self.sampling_sessions.put(self.allocator, ssid, .{
                            .sampling_session_id = ssid,
                            .session_id = try self.allocator.dupe(u8, sess_id),
                            .base_model = try self.allocator.dupe(u8, base_model),
                            .model_path = try self.allocator.dupe(u8, tinker_path),
                            .model_id = try self.allocator.dupe(u8, req.model_id),
                            .client_counter = 0,
                        });
                        sampler_sid = try self.allocator.dupe(u8, ssid);
                    }
                }

                if (req.for_sampler) {
                    const resp: types.SaveWeightsForSamplerResponse = .{
                        .path = tinker_path,
                        .sampling_session_id = sampler_sid,
                    };
                    return try std.json.Stringify.valueAlloc(self.allocator, resp, .{});
                } else {
                    const resp: types.SaveWeightsResponse = .{
                        .path = tinker_path,
                    };
                    return try std.json.Stringify.valueAlloc(self.allocator, resp, .{});
                }
            },
            .load_weights => |*req| {
                var target_mid: []u8 = undefined;
                if (req.model_id) |mid| {
                    target_mid = try self.allocator.dupe(u8, mid);
                } else if (extractModelIdFromTinkerPath(req.path)) |mid| {
                    target_mid = try self.allocator.dupe(u8, mid);
                } else {
                    self.mutex.lockUncancelable(self.io);
                    target_mid = try self.allocIdLocked("model");
                    self.mutex.unlock(self.io);
                }
                defer self.allocator.free(target_mid);

                // Ensure model record exists if loading into a fresh session/model
                if (self.lookupModelSpec(target_mid) == null) {
                    const spec: types.SoftPromptSpec = .{
                        .pinned_prefix_swa = self.config.default_pinned_prefix_swa,
                    };
                    try self.backend.vtable.createModel(
                        self.backend.ctx,
                        self.allocator,
                        target_mid,
                        req.base_model orelse "thinkingmachines/Inkling-2-Mini",
                        spec,
                    );
                    self.mutex.lockUncancelable(self.io);
                    defer self.mutex.unlock(self.io);
                    const owned_mid = try self.allocator.dupe(u8, target_mid);
                    const adapter = try self.allocator.dupe(u8, spec.adapter);
                    var stored_spec = spec;
                    stored_spec.adapter = adapter;
                    try self.models.put(self.allocator, owned_mid, .{
                        .model_id = owned_mid,
                        .session_id = try self.allocator.dupe(u8, req.session_id orelse "sess-loaded"),
                        .base_model = try self.allocator.dupe(u8, req.base_model orelse "thinkingmachines/Inkling-2-Mini"),
                        .adapter_name = adapter,
                        .spec = stored_spec,
                    });
                }

                try self.backend.vtable.loadWeights(
                    self.backend.ctx,
                    self.allocator,
                    target_mid,
                    req.path,
                    req.optimizer,
                );

                const resp: types.LoadWeightsResponse = .{
                    .path = req.path,
                    .model_id = target_mid,
                };
                return try std.json.Stringify.valueAlloc(self.allocator, resp, .{});
            },
        }
    }

    fn finishFuture(self: *Scheduler, request_id: []const u8, res: anyerror![]u8) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const entry = self.futures.getPtr(request_id) orelse {
            if (res) |bytes| self.allocator.free(bytes) else |_| {}
            return;
        };

        self.completion_cursor += 1;
        entry.completion_seq = self.completion_cursor;

        if (res) |json_bytes| {
            entry.state = .completed;
            entry.result_json = json_bytes;
            entry.uncompressed_size = json_bytes.len;
            self.completions.append(self.allocator, .{
                .seq = entry.completion_seq,
                .request_id = self.allocator.dupe(u8, request_id) catch return,
                .sampling_session_id = if (entry.sampling_session_id) |s| self.allocator.dupe(u8, s) catch null else null,
                .failed = false,
                .payload_size = json_bytes.len,
            }) catch {};
        } else |err| {
            entry.state = .failed;
            entry.error_msg = std.fmt.allocPrint(self.allocator, "{s}", .{@errorName(err)}) catch null;
            self.completions.append(self.allocator, .{
                .seq = entry.completion_seq,
                .request_id = self.allocator.dupe(u8, request_id) catch return,
                .sampling_session_id = if (entry.sampling_session_id) |s| self.allocator.dupe(u8, s) catch null else null,
                .failed = true,
                .payload_size = 0,
            }) catch {};
        }
        self.done_cond.broadcast(self.io);
    }

    pub fn lookupModelSpec(self: *Scheduler, model_id: []const u8) ?types.SoftPromptSpec {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const m = self.models.get(model_id) orelse return null;
        return m.spec;
    }

    fn bumpModelStep(self: *Scheduler, model_id: []const u8) ?struct { spec: types.SoftPromptSpec, step: u64 } {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const m = self.models.getPtr(model_id) orelse return null;
        m.step_count += 1;
        return .{ .spec = m.spec, .step = m.step_count };
    }

    fn resolveSampleModel(self: *Scheduler, req: *const types.ParsedSampleRequest) struct {
        model_id: ?[]u8,
        spec: ?types.SoftPromptSpec,
    } {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var sample_key: ?[]const u8 = null;
        var base_mid: ?[]const u8 = req.model_id;
        if (req.sampling_session_id) |ssid| {
            if (self.sampling_sessions.get(ssid)) |ss| {
                if (ss.model_path) |mp| {
                    sample_key = mp;
                }
                if (base_mid == null) base_mid = ss.model_id;
            }
        }
        if (sample_key == null) {
            if (req.model_path) |mp| {
                sample_key = mp;
                if (base_mid == null) base_mid = extractModelIdFromTinkerPath(mp);
            }
        }
        if (sample_key == null) sample_key = base_mid;

        if (sample_key) |sk| {
            const spec = if (base_mid) |bm| (if (self.models.get(bm)) |rec| rec.spec else null) else null;
            return .{
                .model_id = self.allocator.dupe(u8, sk) catch null,
                .spec = spec,
            };
        }
        return .{ .model_id = null, .spec = null };
    }
};

pub fn extractModelIdFromTinkerPath(path: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, path, "tinker://")) return null;
    const rest = path["tinker://".len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return rest;
    if (slash == 0) return null;
    return rest[0..slash];
}

// ---------------------------------------------------------------------------
// Deterministic In-Process Mock Backend (for `zig build test-server` unit tests)
// ---------------------------------------------------------------------------

pub const MockBackend = struct {
    allocator: Allocator,
    io: std.Io,
    delay_ms: u32 = 0,
    fwd_bwd_calls: usize = 0,
    optim_calls: usize = 0,
    sample_calls: usize = 0,
    memory_count: usize = 0,

    pub fn backend(self: *MockBackend) EngineBackend {
        return .{
            .ctx = self,
            .vtable = &.{
                .createModel = createModel,
                .forwardBackward = forwardBackward,
                .optimStep = optimStep,
                .sample = sample,
                .saveWeights = saveWeights,
                .loadWeights = loadWeights,
                .memoryRetrieve = memoryRetrieve,
                .memoryCompose = memoryCompose,
            },
        };
    }

    fn maybeDelay(self: *MockBackend) void {
        if (self.delay_ms > 0) {
            self.io.sleep(.fromMilliseconds(self.delay_ms), .awake) catch {};
        }
    }

    fn createModel(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: types.SoftPromptSpec) anyerror!void {}

    fn forwardBackward(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedForwardBackwardRequest,
        _: types.SoftPromptSpec,
    ) anyerror![]u8 {
        const self: *MockBackend = @ptrCast(@alignCast(ctx));
        self.maybeDelay();
        self.fwd_bwd_calls += 1;

        var outputs = try allocator.alloc(types.LossFnOutputDatum, req.data.len);
        defer {
            for (outputs) |o| {
                allocator.free(o.logprobs.data);
                allocator.free(o.elementwise_loss.data);
            }
            allocator.free(outputs);
        }

        var loss_sum: f64 = 0.0;
        var total_tokens: usize = 0;
        for (req.data, 0..) |d, i| {
            const n = d.target_tokens.len;
            const lps = try allocator.alloc(f32, n);
            const els = try allocator.alloc(f32, n);
            for (0..n) |t| {
                const lp: f32 = -1.5 + 0.05 * @as(f32, @floatFromInt(self.optim_calls));
                lps[t] = lp;
                els[t] = -lp * (if (t < d.weights.len) d.weights[t] else 1.0);
                loss_sum += els[t];
            }
            total_tokens += n;
            outputs[i] = .{
                .logprobs = .{ .data = lps, .shape = .{n} },
                .elementwise_loss = .{ .data = els, .shape = .{n} },
            };
        }
        const mean_loss = if (total_tokens > 0) loss_sum / @as(f64, @floatFromInt(total_tokens)) else 0.0;

        const out: types.ForwardBackwardOutput = .{
            .loss_fn_outputs = outputs,
            .loss = mean_loss,
            .metrics = .{
                .@"loss:sum" = loss_sum,
                .@"loss:mean" = mean_loss,
                .@"num_tokens:sum" = @floatFromInt(total_tokens),
                .@"grad_norm:mean" = 0.42,
                .@"step_time_ms:sum" = 1.5,
            },
        };
        return try std.json.Stringify.valueAlloc(allocator, out, .{});
    }

    fn optimStep(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedOptimStepRequest,
        spec: types.SoftPromptSpec,
        step_index: u64,
    ) anyerror![]u8 {
        const self: *MockBackend = @ptrCast(@alignCast(ctx));
        self.maybeDelay();
        self.optim_calls += 1;

        const opt = req.optimizer_override orelse spec.optimizer;
        const lr: f64 = if (opt == .muon or opt == .dimuon) req.muon.learning_rate else req.adam.learning_rate;
        const resp: types.OptimStepResponse = .{
            .metrics = .{
                .learning_rate = lr,
                .grad_norm = 0.42,
                .param_norm = 12.34,
                .step = @floatFromInt(step_index),
            },
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn sample(
        ctx: *anyopaque,
        allocator: Allocator,
        req: *const types.ParsedSampleRequest,
        _: ?[]const u8,
        spec: ?types.SoftPromptSpec,
    ) anyerror![]u8 {
        const self: *MockBackend = @ptrCast(@alignCast(ctx));
        self.maybeDelay();
        self.sample_calls += 1;

        const n_samp = req.num_samples;
        const max_toks = @min(req.max_tokens, 64);

        var seqs = try allocator.alloc(types.SampledSequence, n_samp);
        defer {
            for (seqs) |s| {
                allocator.free(s.sequence_id);
                allocator.free(s.tokens);
                allocator.free(s.logprobs);
            }
            allocator.free(seqs);
        }

        for (0..n_samp) |i| {
            const toks = try allocator.alloc(u32, max_toks);
            const lps = try allocator.alloc(f32, max_toks);
            for (0..max_toks) |t| {
                toks[t] = @intCast((100 + i * 17 + t * 3) % 1000);
                lps[t] = -0.75;
            }
            seqs[i] = .{
                .stop_reason = "length",
                .sequence_id = try std.fmt.allocPrint(allocator, "seq-{d}", .{i}),
                .tokens = toks,
                .logprobs = lps,
            };
        }

        const passes: u32 = if (req.num_passes > 0) req.num_passes else (if (spec) |s| s.num_passes else 3);
        const resp: types.SampleResponse = .{
            .sequences = seqs,
            .prompt_cache_hit_tokens = 0,
            .loopcd_used = req.loopcd.enabled,
            .num_passes = passes,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn saveWeights(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: bool) anyerror!u64 {
        return 256 * 2304 * @sizeOf(f32);
    }

    fn loadWeights(_: *anyopaque, _: Allocator, _: []const u8, _: []const u8, _: bool) anyerror!void {}

    fn memoryRetrieve(
        _: *anyopaque,
        allocator: Allocator,
        _: []const u32,
        top_k: u32,
        mode: ?[]const u8,
    ) anyerror![]u8 {
        const k = @min(top_k, 2);
        const entries = try allocator.alloc(types.MemoryEntryInfo, k);
        defer allocator.free(entries);
        const m_str = mode orelse "elm";
        for (0..k) |i| {
            entries[i] = .{
                .memory_id = if (i == 0) "mem-0001" else "mem-0002",
                .score = 0.95 - 0.1 * @as(f32, @floatFromInt(i)),
                .num_tokens = if (std.mem.eql(u8, m_str, "cspd")) 256 else 20,
                .mode = m_str,
                .tinker_path = if (i == 0) "tinker://mem-0001/weights/soft_prompt" else "tinker://mem-0002/weights/soft_prompt",
            };
        }
        const resp: types.MemoryRetrieveResponse = .{
            .memories = entries,
            .backend = "cpu_avx2",
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }

    fn memoryCompose(
        ctx: *anyopaque,
        allocator: Allocator,
        memory_ids: []const []const u8,
        target_model_id: ?[]const u8,
        _: []const u8,
    ) anyerror![]u8 {
        const self: *MockBackend = @ptrCast(@alignCast(ctx));
        self.memory_count += 1;
        const cid = try std.fmt.allocPrint(allocator, "mem-composed-{d}", .{self.memory_count});
        defer allocator.free(cid);
        const tpath = try std.fmt.allocPrint(allocator, "tinker://{s}/weights/composed", .{cid});
        defer allocator.free(tpath);

        const resp: types.MemoryComposeResponse = .{
            .composed_memory_id = cid,
            .tinker_path = tpath,
            .model_id = target_model_id,
            .total_tokens = @intCast(memory_ids.len * 20),
            .source_memory_ids = memory_ids,
        };
        return try std.json.Stringify.valueAlloc(allocator, resp, .{});
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "scheduler async FIFO queue returns TryAgain then Completed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock: MockBackend = .{
        .allocator = allocator,
        .io = io,
        .delay_ms = 25,
    };

    var sched = try Scheduler.init(allocator, io, mock.backend(), .{});
    defer sched.deinit();

    const sess_id = try sched.createSession("0.1.0");
    defer allocator.free(sess_id);

    const model_id = try sched.createModel(.{
        .session_id = sess_id,
        .base_model = "thinkingmachines/Inkling-2-Mini",
        .spec = .{ .mode = .cspd, .num_tokens = 256, .optimizer = .muon },
    });
    defer allocator.free(model_id);

    const fb_body = try std.fmt.allocPrint(allocator,
        \\{{"model_id":"{s}","forward_backward_input":{{"loss_fn":"cross_entropy","data":[{{"model_input":{{"chunks":[{{"tokens":[1,2,3]}}]}},"loss_fn_inputs":{{"target_tokens":[2,3,4],"weights":[1.0,1.0,1.0]}}}}]}}}}
    , .{model_id});
    defer allocator.free(fb_body);

    const fb_req = try types.parseForwardBackwardRequest(allocator, fb_body);
    const req_id = try sched.submitJob(.{ .forward_backward = fb_req }, null);
    defer allocator.free(req_id);

    // Poll until completed; should see pending initially or quickly complete without blocking.
    var saw_completed = false;
    var attempts: usize = 0;
    while (attempts < 100) : (attempts += 1) {
        const outcome = try sched.retrieveFuture(allocator, req_id);
        switch (outcome) {
            .pending => |bytes| {
                try std.testing.expect(std.mem.indexOf(u8, bytes, "\"try_again\"") != null);
                allocator.free(bytes);
                try io.sleep(.fromMilliseconds(5), .awake);
            },
            .completed => |bytes| {
                defer allocator.free(bytes);
                try std.testing.expect(std.mem.indexOf(u8, bytes, "\"loss_fn_outputs\"") != null);
                saw_completed = true;
                break;
            },
            .failed => |bytes| {
                allocator.free(bytes);
                return error.UnexpectedFailure;
            },
            .not_found => return error.FutureNotFound,
        }
    }
    try std.testing.expect(saw_completed);
    try std.testing.expectEqual(@as(usize, 1), mock.fwd_bwd_calls);
}

test "scheduler OOM unwind during session/model/job registration has no double-free or leak" {
    const io = std.testing.io;
    var mock: MockBackend = .{ .allocator = std.testing.allocator, .io = io };

    var fail_idx: usize = 0;
    while (fail_idx < 48) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        const alloc = fa.allocator();
        const sched = Scheduler.init(alloc, io, mock.backend(), .{}) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer sched.deinit();

        const sid = sched.createSession("0.1.0") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer alloc.free(sid);

        const mid = sched.createModel(.{
            .session_id = sid,
            .base_model = "thinkingmachines/Inkling-2-Mini",
            .spec = .{ .mode = .cspd, .num_tokens = 256, .optimizer = .muon },
        }) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer alloc.free(mid);

        const ssid = sched.createSamplingSession(sid, "thinkingmachines/Inkling-2-Mini", "tinker://m/w") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer alloc.free(ssid);

        const fid = sched.registerCompletedFuture("{}") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer alloc.free(fid);

        break;
    }
}
