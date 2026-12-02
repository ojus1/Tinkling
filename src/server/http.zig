const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const net = Io.net;
const http = std.http;
const router = @import("router.zig");
const chat_api = @import("chat_api.zig");
const sched_mod = @import("scheduler.zig");
const Scheduler = sched_mod.Scheduler;

pub const HttpServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    max_body_bytes: usize = 64 * 1024 * 1024,
    verbose: bool = true,
};

pub const HttpServer = struct {
    allocator: Allocator,
    io: Io,
    scheduler: *Scheduler,
    config: HttpServerConfig,
    tcp_server: net.Server,
    bound_port: u16,
    running: std.atomic.Value(bool) = .init(true),

    pub fn init(
        allocator: Allocator,
        io: Io,
        scheduler: *Scheduler,
        config: HttpServerConfig,
    ) !HttpServer {
        const addr = try net.IpAddress.parse(config.host, config.port);
        const tcp_server = try addr.listen(io, .{
            .reuse_address = true,
            .kernel_backlog = 128,
        });
        const bound_port = tcp_server.socket.address.getPort();
        return .{
            .allocator = allocator,
            .io = io,
            .scheduler = scheduler,
            .config = config,
            .tcp_server = tcp_server,
            .bound_port = bound_port,
        };
    }

    pub fn deinit(self: *HttpServer) void {
        self.running.store(false, .release);
        self.tcp_server.deinit(self.io);
    }

    pub fn stop(self: *HttpServer) void {
        self.running.store(false, .release);
        // On Linux, close() alone does not unblock another thread stuck in accept();
        // shutdown + wake-up loopback connect guarantees immediate clean exit.
        _ = std.c.shutdown(self.tcp_server.socket.handle, std.posix.SHUT.RDWR);
        if (net.IpAddress.parseIp4("127.0.0.1", self.bound_port)) |wake_addr| {
            if (wake_addr.connect(self.io, .{ .mode = .stream })) |s| {
                s.close(self.io);
            } else |_| {}
        } else |_| {}
        self.tcp_server.socket.close(self.io);
    }

    /// Blocking accept loop; spawns a worker thread per incoming HTTP connection.
    pub fn serve(self: *HttpServer) void {
        while (self.running.load(.acquire)) {
            const stream = self.tcp_server.accept(self.io) catch |err| {
                if (!self.running.load(.acquire)) return;
                if (err == error.SocketNotListening or err == error.Canceled) return;
                std.log.warn("accept error: {s}", .{@errorName(err)});
                continue;
            };

            const ctx = self.allocator.create(ConnCtx) catch {
                stream.close(self.io);
                continue;
            };
            ctx.* = .{
                .allocator = self.allocator,
                .io = self.io,
                .scheduler = self.scheduler,
                .stream = stream,
                .max_body_bytes = self.config.max_body_bytes,
                .verbose = self.config.verbose,
            };

            const thread = std.Thread.spawn(.{}, handleConnection, .{ctx}) catch {
                self.allocator.destroy(ctx);
                stream.close(self.io);
                continue;
            };
            thread.detach();
        }
    }
};

const ConnCtx = struct {
    allocator: Allocator,
    io: Io,
    scheduler: *Scheduler,
    stream: net.Stream,
    max_body_bytes: usize,
    verbose: bool,
};

fn handleConnection(ctx: *ConnCtx) void {
    const allocator = ctx.allocator;
    const io = ctx.io;
    const stream = ctx.stream;
    const scheduler = ctx.scheduler;
    const max_body_bytes = ctx.max_body_bytes;
    allocator.destroy(ctx);
    defer stream.close(io);

    // Disable Nagle's algorithm so live SSE token frames flush immediately with zero 40ms TCP delay
    var nodelay: c_int = 1;
    _ = std.c.setsockopt(stream.socket.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, @ptrCast(&nodelay), @sizeOf(c_int));

    // Stack-allocated I/O buffers eliminate 3 heap malloc/free pairs (144 KB) on every incoming connection!
    var read_buf: [16 * 1024]u8 = undefined;
    var write_buf: [16 * 1024]u8 = undefined;
    var body_buf: [8 * 1024]u8 = undefined;

    var net_reader = stream.reader(io, &read_buf);
    var net_writer = stream.writer(io, &write_buf);
    var server = http.Server.init(&net_reader.interface, &net_writer.interface);

    while (true) {
        var req = server.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => return,
            else => return,
        };

        // Copy head metadata before readerExpectContinue invalidates head strings!
        const method = req.head.method;
        const keep_alive = req.head.keep_alive;
        var target_stack: [512]u8 = undefined;
        var target_heap: ?[]u8 = null;
        defer if (target_heap) |th| allocator.free(th);
        const target_copy: []const u8 = if (req.head.target.len <= target_stack.len) blk: {
            @memcpy(target_stack[0..req.head.target.len], req.head.target);
            break :blk target_stack[0..req.head.target.len];
        } else blk: {
            const dup = allocator.dupe(u8, req.head.target) catch return;
            target_heap = dup;
            break :blk dup;
        };

        const body_bytes: []u8 = blk: {
            if (method == .GET or method == .HEAD or method == .DELETE) {
                break :blk allocator.alloc(u8, 0) catch return;
            }
            const body_reader = req.readerExpectContinue(&body_buf) catch return;
            break :blk body_reader.allocRemaining(allocator, .limited(max_body_bytes)) catch |err| {
                const msg = if (err == error.StreamTooLong)
                    "{\"error\":\"request body too large\",\"type\":\"request_failed\"}"
                else
                    "{\"error\":\"failed reading request body\",\"type\":\"request_failed\"}";
                req.respond(msg, .{
                    .status = if (err == error.StreamTooLong) .payload_too_large else .bad_request,
                    .keep_alive = false,
                    .extra_headers = &.{
                        .{ .name = "content-type", .value = "application/json" },
                    },
                }) catch {};
                return;
            };
        };
        defer allocator.free(body_bytes);

        // Live token-by-token SSE streaming fast path for OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`
        if (method == .POST and chat_api.wantsLiveStream(target_copy, body_bytes)) {
            chat_api.handleStreamingHttpRequest(allocator, scheduler, target_copy, body_bytes, &req, keep_alive) catch |err| {
                std.log.warn("streaming chat error: {s}", .{@errorName(err)});
                return;
            };
            if (!keep_alive) return;
            continue;
        }

        const resp = router.dispatch(allocator, scheduler, method, target_copy, body_bytes) catch |err| {
            const err_body = std.fmt.allocPrint(
                allocator,
                "{{\"error\":\"internal error: {s}\",\"type\":\"request_failed\"}}",
                .{@errorName(err)},
            ) catch return;
            defer allocator.free(err_body);
            req.respond(err_body, .{
                .status = .internal_server_error,
                .keep_alive = keep_alive,
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "application/json" },
                },
            }) catch return;
            if (!keep_alive) return;
            continue;
        };
        defer resp.deinit(allocator);

        req.respond(resp.body, .{
            .status = resp.status,
            .keep_alive = keep_alive,
            .extra_headers = &.{
                .{ .name = "content-type", .value = resp.content_type },
                .{ .name = "x-tinker-engine", .value = "inkling-tinker-zig" },
            },
        }) catch return;

        if (!keep_alive) return;
    }
}

// ---------------------------------------------------------------------------
// Live Loopback HTTP Unit Test
// ---------------------------------------------------------------------------

test "http server serves GET /api/v1/healthz over loopback TCP" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mock: sched_mod.MockBackend = .{ .allocator = allocator, .io = io };
    var sched = try Scheduler.init(allocator, io, mock.backend(), .{});
    defer sched.deinit();

    var srv = try HttpServer.init(allocator, io, sched, .{
        .host = "127.0.0.1",
        .port = 0, // ephemeral OS-assigned port
        .verbose = false,
    });
    const port = srv.bound_port;

    const server_thread = try std.Thread.spawn(.{}, HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        server_thread.join();
    }

    const addr = try net.IpAddress.parseIp4("127.0.0.1", port);
    const client = try addr.connect(io, .{ .mode = .stream });
    defer client.close(io);

    var wbuf: [1024]u8 = undefined;
    var cw = client.writer(io, &wbuf);
    try cw.interface.writeAll("GET /api/v1/healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    try cw.interface.flush();

    var rbuf: [4096]u8 = undefined;
    var cr = client.reader(io, &rbuf);
    const resp_bytes = try cr.interface.allocRemaining(allocator, .limited(16 * 1024));
    defer allocator.free(resp_bytes);

    try std.testing.expect(std.mem.indexOf(u8, resp_bytes, "200 OK") != null);
    try std.testing.expect(std.mem.indexOf(u8, resp_bytes, "\"status\":\"ok\"") != null);
}
