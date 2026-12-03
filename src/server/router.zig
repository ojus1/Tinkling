const std = @import("std");
const Allocator = std.mem.Allocator;
const http = std.http;
const types = @import("tinker_types.zig");
const sched_mod = @import("scheduler.zig");
const Scheduler = sched_mod.Scheduler;
const chat_api = @import("chat_api.zig");

pub const RouteResponse = struct {
    status: http.Status = .ok,
    body: []u8,
    content_type: []const u8 = "application/json",

    pub fn deinit(self: RouteResponse, allocator: Allocator) void {
        allocator.free(self.body);
    }
};

fn jsonOk(allocator: Allocator, value: anytype) !RouteResponse {
    return .{
        .status = .ok,
        .body = try std.json.Stringify.valueAlloc(allocator, value, .{}),
    };
}

fn jsonError(allocator: Allocator, status: http.Status, msg: []const u8) !RouteResponse {
    const payload = .{
        .@"error" = msg,
        .type = "request_failed",
        .category = if (@intFromEnum(status) >= 500) "Server" else "User",
    };
    return .{
        .status = status,
        .body = try std.json.Stringify.valueAlloc(allocator, payload, .{}),
    };
}

fn stripQuery(target: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, target, '?')) |q| return target[0..q];
    return target;
}

/// Dispatches an HTTP request to the matching Tinker `/api/v1/` handler.
pub fn dispatch(
    allocator: Allocator,
    scheduler: *Scheduler,
    method: http.Method,
    raw_target: []const u8,
    body: []const u8,
) !RouteResponse {
    const path = stripQuery(raw_target);

    // -----------------------------------------------------------------------
    // GET endpoints (health, capabilities, client config, checkpoints)
    // -----------------------------------------------------------------------
    if (method == .GET) {
        if (std.mem.eql(u8, path, "/api/v1/healthz") or std.mem.eql(u8, path, "/healthz")) {
            return jsonOk(allocator, types.HealthResponse{});
        }
        if (std.mem.eql(u8, path, "/v1/models")) {
            return chat_api.handleOpenAiModels(allocator, scheduler);
        }
        if (std.mem.eql(u8, path, "/api/v1/get_server_capabilities")) {
            const models = [_]types.SupportedModel{
                .{
                    .model_name = "thinkingmachines/Inkling-2-Mini",
                    .max_context_length = 131072,
                    .trainable = true,
                    .sampleable = true,
                },
                .{
                    .model_name = "thinkingmachines/TML-d24-varloop-research",
                    .max_context_length = 131072,
                    .trainable = true,
                    .sampleable = true,
                },
            };
            return jsonOk(allocator, types.GetServerCapabilitiesResponse{
                .supported_models = &models,
            });
        }
        if (std.mem.eql(u8, path, "/api/v1/client/config")) {
            return jsonOk(allocator, types.ClientConfigResponse{});
        }
        if (std.mem.eql(u8, path, "/api/v1/client/dynamic_config")) {
            return jsonOk(allocator, types.ClientDynamicConfigResponse{});
        }

        // GET /api/v1/training_runs/{id}/checkpoints
        const runs_prefix = "/api/v1/training_runs/";
        const ckpts_suffix = "/checkpoints";
        if (std.mem.startsWith(u8, path, runs_prefix) and std.mem.endsWith(u8, path, ckpts_suffix)) {
            const mid_end = path.len - ckpts_suffix.len;
            if (mid_end >= runs_prefix.len) {
                const run_id = path[runs_prefix.len..mid_end];
                return .{
                    .status = .ok,
                    .body = try scheduler.listCheckpointsJson(allocator, run_id),
                };
            }
        }

        return jsonError(allocator, .not_found, "route not found");
    }

    // -----------------------------------------------------------------------
    // POST endpoints
    // -----------------------------------------------------------------------
    if (method == .POST) {
        if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            return chat_api.handleOpenAiChatCompletions(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/v1/messages")) {
            return chat_api.handleAnthropicMessages(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/client/config")) {
            return jsonOk(allocator, types.ClientConfigResponse{});
        }
        if (std.mem.eql(u8, path, "/api/v1/client/dynamic_config")) {
            return jsonOk(allocator, types.ClientDynamicConfigResponse{});
        }
        if (std.mem.eql(u8, path, "/api/v1/telemetry")) {
            return jsonOk(allocator, types.TelemetryResponse{});
        }
        if (std.mem.eql(u8, path, "/api/v1/create_session")) {
            return handleCreateSession(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/session_heartbeat")) {
            return handleSessionHeartbeat(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/create_model")) {
            return handleCreateModel(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/unload_model")) {
            return handleUnloadModel(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/get_info")) {
            return handleGetInfo(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/copy_weights")) {
            return handleCopyWeights(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/forward")) {
            return handleForward(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/forward_backward")) {
            return handleForwardBackward(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/optim_step")) {
            return handleOptimStep(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/retrieve_future")) {
            return handleRetrieveFuture(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/retrieve_futures")) {
            return handleRetrieveFutures(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/create_sampling_session")) {
            return handleCreateSamplingSession(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/join_sampling_session")) {
            return handleJoinSamplingSession(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/asample")) {
            return handleSample(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/save_weights")) {
            return handleSaveWeights(allocator, scheduler, body, false);
        }
        if (std.mem.eql(u8, path, "/api/v1/save_weights_for_sampler")) {
            return handleSaveWeights(allocator, scheduler, body, true);
        }
        if (std.mem.eql(u8, path, "/api/v1/load_weights")) {
            return handleLoadWeights(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/memories/retrieve")) {
            return handleMemoryRetrieve(allocator, scheduler, body);
        }
        if (std.mem.eql(u8, path, "/api/v1/memories/compose")) {
            return handleMemoryCompose(allocator, scheduler, body);
        }

        return jsonError(allocator, .not_found, "route not found");
    }

    return jsonError(allocator, .method_not_allowed, "method not allowed");
}

// ---------------------------------------------------------------------------
// Individual Route Handlers
// ---------------------------------------------------------------------------

fn handleCreateSession(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var sdk_version: []const u8 = "0.0.0";
    var parsed: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed) |*p| p.deinit();

    if (body.len > 0) {
        parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
            return jsonError(allocator, .bad_request, "invalid JSON in create_session");
        };
        if (parsed.?.value == .object) {
            if (types.getJsonString(parsed.?.value.object, "sdk_version")) |v| sdk_version = v;
        }
    }

    const sid = try scheduler.createSession(sdk_version);
    defer scheduler.allocator.free(sid);

    return jsonOk(allocator, types.CreateSessionResponse{
        .session_id = sid,
    });
}

fn handleSessionHeartbeat(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in session_heartbeat");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const sid = types.getJsonString(parsed.value.object, "session_id") orelse
        return jsonError(allocator, .bad_request, "missing session_id");

    _ = scheduler.heartbeatSession(sid);
    return jsonOk(allocator, types.SessionHeartbeatResponse{});
}

fn handleCreateModel(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in create_model");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const req = types.parseCreateModelRequest(parsed.value.object, scheduler.config.default_pinned_prefix_swa) catch {
        return jsonError(allocator, .bad_request, "invalid create_model payload (session_id required)");
    };

    const mid = scheduler.createModel(req) catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "create_model failed: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        return jsonError(allocator, .internal_server_error, msg);
    };
    defer scheduler.allocator.free(mid);

    const resolved_json = try std.json.Stringify.valueAlloc(allocator, types.CreateModelResponse{
        .model_id = mid,
    }, .{});
    defer allocator.free(resolved_json);

    const req_id = try scheduler.registerCompletedFuture(resolved_json);
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.CreateModelFutureResponse{
        .request_id = req_id,
        .model_id = mid,
    });
}

fn handleUnloadModel(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in unload_model");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const mid = types.getJsonString(parsed.value.object, "model_id") orelse
        return jsonError(allocator, .bad_request, "missing model_id");

    const resolved_json = try std.json.Stringify.valueAlloc(allocator, types.UnloadModelResponse{
        .model_id = mid,
    }, .{});
    defer allocator.free(resolved_json);

    const req_id = try scheduler.registerCompletedFuture(resolved_json);
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
        .model_id = mid,
    });
}

fn handleGetInfo(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in get_info");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const mid = types.getJsonString(parsed.value.object, "model_id") orelse
        return jsonError(allocator, .bad_request, "missing model_id");

    const info_json = (try scheduler.getModelInfoJson(allocator, mid)) orelse
        return jsonError(allocator, .not_found, "model_id not found");
    return .{ .status = .ok, .body = info_json };
}

fn handleCopyWeights(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in copy_weights");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const source_path = types.getJsonString(parsed.value.object, "source_path") orelse
        return jsonError(allocator, .bad_request, "missing source_path");
    const session_id = types.getJsonString(parsed.value.object, "session_id");

    const dest = try scheduler.copyWeights(source_path, session_id);
    defer scheduler.allocator.free(dest);

    return jsonOk(allocator, types.CopyWeightsResponse{ .tinker_path = dest });
}

fn handleForward(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var req = types.parseForwardBackwardRequest(scheduler.allocator, body) catch {
        return jsonError(allocator, .bad_request, "invalid forward payload");
    };
    req.forward_only = true;
    const model_id_copy = try allocator.dupe(u8, req.model_id);
    defer allocator.free(model_id_copy);

    const req_id = scheduler.submitJob(.{ .forward_backward = req }, null) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue forward");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
        .model_id = model_id_copy,
    });
}

fn handleForwardBackward(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var req = types.parseForwardBackwardRequest(scheduler.allocator, body) catch {
        return jsonError(allocator, .bad_request, "invalid forward_backward payload");
    };
    const model_id_copy = try allocator.dupe(u8, req.model_id);
    defer allocator.free(model_id_copy);

    const req_id = scheduler.submitJob(.{ .forward_backward = req }, null) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue forward_backward");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
        .model_id = model_id_copy,
    });
}

fn handleOptimStep(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var req = types.parseOptimStepRequest(scheduler.allocator, body) catch {
        return jsonError(allocator, .bad_request, "invalid optim_step payload");
    };
    const model_id_copy = try allocator.dupe(u8, req.model_id);
    defer allocator.free(model_id_copy);

    const req_id = scheduler.submitJob(.{ .optim_step = req }, null) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue optim_step");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
        .model_id = model_id_copy,
    });
}

fn handleRetrieveFuture(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in retrieve_future");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const request_id = types.getJsonString(parsed.value.object, "request_id") orelse
        return jsonError(allocator, .bad_request, "missing request_id");

    const outcome = try scheduler.retrieveFutureWait(allocator, request_id, 1500);
    return switch (outcome) {
        .pending => |bytes| .{ .status = .ok, .body = bytes },
        .completed => |bytes| .{ .status = .ok, .body = bytes },
        .failed => |bytes| .{ .status = .ok, .body = bytes },
        .not_found => jsonError(allocator, .not_found, "request_id not found"),
    };
}

fn handleRetrieveFutures(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in retrieve_futures");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const root = parsed.value.object;

    var sampling_session_id: ?[]const u8 = null;
    if (types.getJsonObject(root, "target")) |t| {
        sampling_session_id = types.getJsonString(t, "sampling_session_id");
    } else if (types.getJsonString(root, "sampling_session_id")) |s| {
        sampling_session_id = s;
    }

    const prev_cursor: u64 = @intCast(@max(types.getJsonInt(root, "prev_cursor") orelse 0, 0));

    var acked: std.ArrayList([]const u8) = .empty;
    defer acked.deinit(allocator);
    if (root.get("retrieved_request_ids")) |v| {
        if (v == .array) {
            for (v.array.items) |it| {
                if (it == .string) try acked.append(allocator, it.string);
            }
        }
    }

    return .{
        .status = .ok,
        .body = try scheduler.retrieveFuturesJson(allocator, sampling_session_id, prev_cursor, acked.items),
    };
}

fn handleCreateSamplingSession(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in create_sampling_session");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const root = parsed.value.object;
    const session_id = types.getJsonString(root, "session_id") orelse "sess-default";
    const base_model = types.getJsonString(root, "base_model");
    const model_path = types.getJsonString(root, "model_path");

    const ssid = try scheduler.createSamplingSession(session_id, base_model, model_path);
    defer scheduler.allocator.free(ssid);

    return jsonOk(allocator, types.CreateSamplingSessionResponse{
        .sampling_session_id = ssid,
    });
}

fn handleJoinSamplingSession(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in join_sampling_session");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const ssid = types.getJsonString(parsed.value.object, "sampling_session_id") orelse
        return jsonError(allocator, .bad_request, "missing sampling_session_id");

    const counter = scheduler.joinSamplingSession(ssid) orelse
        return jsonError(allocator, .not_found, "sampling_session_id not found");
    return jsonOk(allocator, types.JoinSamplingSessionResponse{
        .client_counter = counter,
    });
}

fn handleSample(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var req = types.parseSampleRequest(scheduler.allocator, body, scheduler.config.default_loopcd) catch {
        return jsonError(allocator, .bad_request, "invalid asample payload");
    };
    const ssid_copy: ?[]u8 = if (req.sampling_session_id) |s| try allocator.dupe(u8, s) else null;
    defer if (ssid_copy) |s| allocator.free(s);

    const req_id = scheduler.submitJob(.{ .sample = req }, ssid_copy) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue asample");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
    });
}

fn handleSaveWeights(allocator: Allocator, scheduler: *Scheduler, body: []const u8, for_sampler: bool) !RouteResponse {
    var req = types.parseSaveWeightsRequest(scheduler.allocator, body, for_sampler) catch {
        return jsonError(allocator, .bad_request, "invalid save_weights payload");
    };
    const mid_copy = try allocator.dupe(u8, req.model_id);
    defer allocator.free(mid_copy);

    const req_id = scheduler.submitJob(.{ .save_weights = req }, null) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue save_weights");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
        .model_id = mid_copy,
    });
}

fn handleLoadWeights(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var req = types.parseLoadWeightsRequest(scheduler.allocator, body) catch {
        return jsonError(allocator, .bad_request, "invalid load_weights payload");
    };

    const req_id = scheduler.submitJob(.{ .load_weights = req }, null) catch {
        req.deinit(scheduler.allocator);
        return jsonError(allocator, .internal_server_error, "failed to enqueue load_weights");
    };
    defer scheduler.allocator.free(req_id);

    return jsonOk(allocator, types.UntypedAPIFuture{
        .request_id = req_id,
    });
}

fn handleMemoryRetrieve(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in memories/retrieve");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const root = parsed.value.object;

    var query_tokens: []u32 = try allocator.alloc(u32, 0);
    defer allocator.free(query_tokens);
    if (root.get("query_tokens")) |qt| {
        allocator.free(query_tokens);
        query_tokens = try types.extractU32Array(allocator, qt);
    } else if (root.get("prompt")) |pr| {
        allocator.free(query_tokens);
        query_tokens = try types.extractModelInputTokens(allocator, pr);
    }

    const top_k: u32 = @intCast(@max(types.getJsonInt(root, "top_k") orelse 4, 1));
    const mode = types.getJsonString(root, "mode");

    const resp_json = scheduler.memoryRetrieve(allocator, query_tokens, top_k, mode) catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "memory retrieve failed: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        return jsonError(allocator, .internal_server_error, msg);
    };
    return .{ .status = .ok, .body = resp_json };
}

fn handleMemoryCompose(allocator: Allocator, scheduler: *Scheduler, body: []const u8) !RouteResponse {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        return jsonError(allocator, .bad_request, "invalid JSON in memories/compose");
    };
    defer parsed.deinit();

    if (parsed.value != .object) return jsonError(allocator, .bad_request, "expected JSON object");
    const root = parsed.value.object;

    const ids_val = root.get("memory_ids") orelse
        return jsonError(allocator, .bad_request, "missing memory_ids");
    if (ids_val != .array) return jsonError(allocator, .bad_request, "memory_ids must be an array");

    var ids: std.ArrayList([]const u8) = .empty;
    defer ids.deinit(allocator);
    for (ids_val.array.items) |it| {
        if (it == .string) try ids.append(allocator, it.string);
    }

    const target_model_id = types.getJsonString(root, "target_model_id") orelse types.getJsonString(root, "model_id");
    const mode = types.getJsonString(root, "mode") orelse "concat";

    const resp_json = scheduler.memoryCompose(allocator, ids.items, target_model_id, mode) catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "memory compose failed: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        return jsonError(allocator, .internal_server_error, msg);
    };
    return .{ .status = .ok, .body = resp_json };
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

test "router exercises all Tinker API v1 routes end-to-end" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock: sched_mod.MockBackend = .{ .allocator = allocator, .io = io };
    var sched = try Scheduler.init(allocator, io, mock.backend(), .{});
    defer sched.deinit();

    // GET healthz
    {
        const r = try dispatch(allocator, sched, .GET, "/api/v1/healthz", "");
        defer r.deinit(allocator);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"ok\"") != null);
    }
    // GET capabilities
    {
        const r = try dispatch(allocator, sched, .GET, "/api/v1/get_server_capabilities", "");
        defer r.deinit(allocator);
        try std.testing.expectEqual(http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Inkling-2-Mini") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "TML-d24-varloop-research") != null);
    }
    // POST create_session -> create_model -> get_info
    const sess_resp = try dispatch(allocator, sched, .POST, "/api/v1/create_session", "{\"tags\":[\"test\"],\"sdk_version\":\"0.5.0\"}");
    defer sess_resp.deinit(allocator);
    var sp = try std.json.parseFromSlice(std.json.Value, allocator, sess_resp.body, .{});
    defer sp.deinit();
    const sid = sp.value.object.get("session_id").?.string;

    const cm_body = try std.fmt.allocPrint(allocator, "{{\"session_id\":\"{s}\",\"model_seq_id\":0,\"base_model\":\"thinkingmachines/Inkling-2-Mini\",\"user_metadata\":{{\"mode\":\"cspd\",\"num_tokens\":256,\"optimizer\":\"muon\"}}}}", .{sid});
    defer allocator.free(cm_body);
    const cm_resp = try dispatch(allocator, sched, .POST, "/api/v1/create_model", cm_body);
    defer cm_resp.deinit(allocator);
    var mp = try std.json.parseFromSlice(std.json.Value, allocator, cm_resp.body, .{});
    defer mp.deinit();
    const mid = mp.value.object.get("model_id").?.string;

    const gi_body = try std.fmt.allocPrint(allocator, "{{\"model_id\":\"{s}\"}}", .{mid});
    defer allocator.free(gi_body);
    const gi_resp = try dispatch(allocator, sched, .POST, "/api/v1/get_info", gi_body);
    defer gi_resp.deinit(allocator);
    try std.testing.expect(std.mem.indexOf(u8, gi_resp.body, "\"muon\"") != null);

    // POST memories/retrieve and memories/compose
    const mr_resp = try dispatch(allocator, sched, .POST, "/api/v1/memories/retrieve", "{\"query_tokens\":[1,2,3],\"top_k\":2}");
    defer mr_resp.deinit(allocator);
    try std.testing.expectEqual(http.Status.ok, mr_resp.status);
    try std.testing.expect(std.mem.indexOf(u8, mr_resp.body, "mem-0001") != null);

    const mc_resp = try dispatch(allocator, sched, .POST, "/api/v1/memories/compose", "{\"memory_ids\":[\"mem-0001\",\"mem-0002\"]}");
    defer mc_resp.deinit(allocator);
    try std.testing.expectEqual(http.Status.ok, mc_resp.status);
    try std.testing.expect(std.mem.indexOf(u8, mc_resp.body, "composed_memory_id") != null);
}
