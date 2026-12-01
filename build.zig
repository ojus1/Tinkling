const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Core ROCm runtime module (HIP, hipRTC, hipBLASLt, VRAM arena, 3-tier cache)
    const rocm_mod = b.createModule(.{
        .root_source_file = b.path("src/rocm/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    // Attention HIP kernels module
    const kernels_attn_mod = b.createModule(.{
        .root_source_file = b.path("src/kernels/attn.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
        },
    });

    // MoE / quantization / loop-res / loss / optimizer HIP kernels module
    const kernels_moe_mod = b.createModule(.{
        .root_source_file = b.path("src/kernels/moe_loss.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
        },
    });

    // Heterogeneous CPU AVX2 / ELM memory / Intel UHD 630 Vulkan compute module
    const hetero_mod = b.createModule(.{
        .root_source_file = b.path("src/hetero/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
        },
    });

    // Inkling-2-Mini & TML-d24-varloop model engine module
    const model_mod = b.createModule(.{
        .root_source_file = b.path("src/model/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
            .{ .name = "kernels_attn", .module = kernels_attn_mod },
            .{ .name = "kernels_moe", .module = kernels_moe_mod },
            .{ .name = "hetero", .module = hetero_mod },
        },
    });

    // Tinker HTTP server & async GPU scheduler module
    const server_mod = b.createModule(.{
        .root_source_file = b.path("src/server/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
            .{ .name = "kernels_attn", .module = kernels_attn_mod },
            .{ .name = "kernels_moe", .module = kernels_moe_mod },
            .{ .name = "hetero", .module = hetero_mod },
            .{ .name = "model", .module = model_mod },
        },
    });

    // Main executable: inkling-tinker-server
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "rocm", .module = rocm_mod },
            .{ .name = "kernels_attn", .module = kernels_attn_mod },
            .{ .name = "kernels_moe", .module = kernels_moe_mod },
            .{ .name = "hetero", .module = hetero_mod },
            .{ .name = "model", .module = model_mod },
            .{ .name = "server", .module = server_mod },
        },
    });

    const exe = b.addExecutable(.{
        .name = "inkling-tinker-server",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_exe = b.addRunArtifact(exe);
    const run_step = b.step("run", "Run inkling-tinker-server");
    run_step.dependOn(&run_exe.step);

    // Individual test suites
    const rocm_tests = b.addTest(.{
        .name = "test-rocm",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/test_rocm.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
            },
        }),
    });
    const run_rocm_tests = b.addRunArtifact(rocm_tests);
    const test_rocm_step = b.step("test-rocm", "Run ROCm runtime GPU tests");
    test_rocm_step.dependOn(&run_rocm_tests.step);

    const attn_tests = b.addTest(.{
        .name = "test-attn",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/test_attn.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
            },
        }),
    });
    const run_attn_tests = b.addRunArtifact(attn_tests);
    const test_attn_step = b.step("test-attn", "Run Inkling-2 attention GPU tests");
    test_attn_step.dependOn(&run_attn_tests.step);

    const moe_tests = b.addTest(.{
        .name = "test-moe",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/test_moe_loss.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
            },
        }),
    });
    const run_moe_tests = b.addRunArtifact(moe_tests);
    const test_moe_step = b.step("test-moe", "Run MoE / quant / loop / loss / optim GPU tests");
    test_moe_step.dependOn(&run_moe_tests.step);

    const model_tests = b.addTest(.{
        .name = "test-model",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/test_model_hetero.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
                .{ .name = "hetero", .module = hetero_mod },
                .{ .name = "model", .module = model_mod },
            },
        }),
    });
    const run_model_tests = b.addRunArtifact(model_tests);
    const test_model_step = b.step("test-model", "Run model & heterogeneous backend tests");
    test_model_step.dependOn(&run_model_tests.step);

    const server_tests = b.addTest(.{
        .name = "test-server",
        .root_module = server_mod,
    });
    const run_server_tests = b.addRunArtifact(server_tests);
    const test_server_step = b.step("test-server", "Run Tinker server unit tests");
    test_server_step.dependOn(&run_server_tests.step);

    // Aggregate test step
    const test_all_step = b.step("test", "Run all test suites");
    test_all_step.dependOn(&run_rocm_tests.step);
    test_all_step.dependOn(&run_attn_tests.step);
    test_all_step.dependOn(&run_moe_tests.step);
    test_all_step.dependOn(&run_model_tests.step);
    test_all_step.dependOn(&run_server_tests.step);

    // 64K hardware benchmark executable (owned by @verifier)
    const bench_64k = b.addExecutable(.{
        .name = "bench-64k",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/bench_64k.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
                .{ .name = "hetero", .module = hetero_mod },
                .{ .name = "model", .module = model_mod },
            },
        }),
    });
    const run_bench_64k = b.addRunArtifact(bench_64k);
    const bench_step = b.step("bench-64k", "Run 64K RX 7900 XTX hardware benchmark");
    bench_step.dependOn(&run_bench_64k.step);

    // =========================================================================
    // pi-autoresearch Benchmark & Oracle Guard Binaries (tests/*_ar.zig)
    // =========================================================================
    const bench_train_ar = b.addExecutable(.{
        .name = "bench-train-ar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/bench_train_ar.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
                .{ .name = "hetero", .module = hetero_mod },
                .{ .name = "model", .module = model_mod },
            },
        }),
    });
    const install_bench_train_ar = b.addInstallArtifact(bench_train_ar, .{});
    const run_bench_train_ar = b.addRunArtifact(bench_train_ar);
    const bench_train_ar_step = b.step("bench-train-ar", "Run 12K/64K pi-autoresearch training kernel benchmark");
    bench_train_ar_step.dependOn(&run_bench_train_ar.step);

    const bench_decode_ar = b.addExecutable(.{
        .name = "bench-decode-ar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/bench_decode_ar.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
                .{ .name = "hetero", .module = hetero_mod },
                .{ .name = "model", .module = model_mod },
            },
        }),
    });
    const install_bench_decode_ar = b.addInstallArtifact(bench_decode_ar, .{});
    const run_bench_decode_ar = b.addRunArtifact(bench_decode_ar);
    const bench_decode_ar_step = b.step("bench-decode-ar", "Run decode & real-checkpoint pi-autoresearch benchmark");
    bench_decode_ar_step.dependOn(&run_bench_decode_ar.step);

    const guards_oracle = b.addExecutable(.{
        .name = "guards-oracle",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/guards_oracle.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "rocm", .module = rocm_mod },
                .{ .name = "kernels_attn", .module = kernels_attn_mod },
                .{ .name = "kernels_moe", .module = kernels_moe_mod },
                .{ .name = "hetero", .module = hetero_mod },
                .{ .name = "model", .module = model_mod },
            },
        }),
    });
    const install_guards_oracle = b.addInstallArtifact(guards_oracle, .{});
    const run_guards_oracle = b.addRunArtifact(guards_oracle);
    const guards_oracle_step = b.step("guards-oracle", "Run independent FP64 numerical oracle guards");
    guards_oracle_step.dependOn(&run_guards_oracle.step);

    const ar_bins_step = b.step("ar-bins", "Install server + all pi-autoresearch benchmark & guard binaries");
    ar_bins_step.dependOn(b.getInstallStep());
    ar_bins_step.dependOn(&install_bench_train_ar.step);
    ar_bins_step.dependOn(&install_bench_decode_ar.step);
    ar_bins_step.dependOn(&install_guards_oracle.step);
}
