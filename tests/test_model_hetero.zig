const std = @import("std");
const rocm = @import("rocm");
const kernels_attn = @import("kernels_attn");
const kernels_moe = @import("kernels_moe");
const hetero = @import("hetero");
const model = @import("model");

test "1. config.json parsing (Inkling-2-Mini + TML-d24-varloop-research + LoopCD validation)" {
    const alloc = std.testing.allocator;

    // Parse real docs/config.json
    const cfg = try model.ModelConfig.fromJsonFile(alloc, "docs/config.json");
    try std.testing.expectEqual(@as(u32, 2304), cfg.hidden_size);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 201024), cfg.vocab_size);
    try std.testing.expectEqual(@as(u32, 200058), cfg.unpadded_vocab_size);
    try std.testing.expectEqual(@as(u32, 24), cfg.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 8), cfg.num_key_value_heads);
    try std.testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 16), cfg.d_rel);
    try std.testing.expectEqual(@as(u32, 1024), cfg.rel_extent);
    try std.testing.expectEqual(@as(u32, 1024), cfg.sliding_window_size);
    try std.testing.expectEqual(@as(u32, 128), cfg.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 8), cfg.num_experts_per_tok);
    try std.testing.expectEqual(@as(u32, 1152), cfg.intermediate_size);
    try std.testing.expectEqual(@as(u32, 6), cfg.loop_config.core_start);
    try std.testing.expectEqual(@as(u32, 18), cfg.loop_config.core_end);
    try std.testing.expectEqual(@as(u32, 3), cfg.loop_config.num_passes);
    try std.testing.expectEqual(@as(u32, 64), cfg.loop_config.gate_rank);
    try std.testing.expect(!cfg.loop_config.is_varloop);

    // 24 physical -> 48 logical visits (8 global + 40 SWA)
    try std.testing.expectEqual(@as(u32, 48), cfg.numLayerVisits(null));
    try std.testing.expectEqual(@as(u32, 8), cfg.numGlobalLogicalLayers(null));
    try std.testing.expectEqual(@as(u32, 40), cfg.numLocalLogicalLayers(null));
    try std.testing.expect(cfg.isGlobalLayer(5));
    try std.testing.expect(cfg.isGlobalLayer(11));
    try std.testing.expect(cfg.isGlobalLayer(17));
    try std.testing.expect(cfg.isGlobalLayer(23));
    try std.testing.expect(cfg.isLocalLayer(0));
    try std.testing.expect(cfg.isLocalLayer(6));

    // Fixed-loop model rejects num_passes != 3 and loop_share_cache=true
    try std.testing.expectError(model.config.LoopValidationError.FixedLoopModel, cfg.validateLoopOverride(2, null, null, false));
    try std.testing.expectError(model.config.LoopValidationError.FixedLoopModel, cfg.validateLoopOverride(null, true, null, false));

    // TML-d24-varloop-research (is_varloop=true, dynamic 1..5 passes, shared KV)
    const varloop = model.ModelConfig.varloopResearch(2, true);
    try std.testing.expect(varloop.loop_config.is_varloop);
    try std.testing.expectEqual(@as(u32, 36), varloop.numLayerVisits(2));
    try std.testing.expectEqual(@as(u32, 24), varloop.kvCacheLayerCount(2, true));
    try std.testing.expectEqual(@as(u32, 72), varloop.numLayerVisits(5));
    try std.testing.expectEqual(@as(u32, 24), varloop.kvCacheLayerCount(5, true));
    try varloop.validateLoopOverride(2, true, .{ .enabled = true, .mode = .hidden, .alpha = 0.35, .contrast_pass = 1 }, false);
    try varloop.validateLoopOverride(4, true, .{ .enabled = true, .mode = .logits, .alpha = 0.25, .contrast_pass = 1, .adaptive_margin = true, .omega_max = 0.8, .apc_beta = 0.1 }, false);
    try std.testing.expectError(
        model.config.LoopValidationError.UnsupportedAdaptiveHidden,
        varloop.validateLoopOverride(3, true, .{ .enabled = true, .mode = .hidden, .adaptive_margin = true, .contrast_pass = 1 }, false),
    );

    // Verify 64K KV Cache VRAM sizing (stock ~2.16 GiB vs varloop shared ~1.08 GiB)
    const kv_stock_64k = model.HybridKvCache.estimateVramBytes(cfg, 65536, 3, false);
    const kv_shared_64k = model.HybridKvCache.estimateVramBytes(varloop, 65536, 3, true);
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    std.debug.print("[test-model] 64K KV VRAM: stock={d:.3} GiB, varloop_shared={d:.3} GiB\n", .{
        @as(f64, @floatFromInt(kv_stock_64k)) / gib,
        @as(f64, @floatFromInt(kv_shared_64k)) / gib,
    });
    try std.testing.expect(kv_stock_64k > 2_250_000_000 and kv_stock_64k < 2_400_000_000);
    try std.testing.expect(kv_shared_64k > 1_100_000_000 and kv_shared_64k < 1_200_000_000);
}

test "2. safetensors zero-copy mmap parser & CPU/GPU placement streaming" {
    const alloc = std.testing.allocator;
    const tmp_path = "/tmp/test_inkling_model_hetero.safetensors";
    defer {
        const io = std.Io.Threaded.global_single_threaded.io();
        std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    }

    var embed_vals = [_]u16{ rocm.f32ToBf16(1.25), rocm.f32ToBf16(-0.5), rocm.f32ToBf16(2.0), rocm.f32ToBf16(0.75) };
    var gate_vals = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    var nvfp4_vals = [_]u8{ 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0 };
    var vis_vals = [_]u16{ 0x3F80, 0x3F80 };

    const specs = [_]model.safetensors.WriteTensorSpec{
        .{ .name = "model.llm.embed.weight", .dtype = .BF16, .shape = &.{ 2, 2 }, .bytes = std.mem.sliceAsBytes(&embed_vals) },
        .{ .name = "model.llm.layers.0.mlp.gate.bias", .dtype = .F32, .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&gate_vals) },
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight", .dtype = .U8, .shape = &.{ 1, 1, 8 }, .bytes = &nvfp4_vals },
        .{ .name = "model.visual.backbone.ln_pre.weight", .dtype = .BF16, .shape = &.{2}, .bytes = std.mem.sliceAsBytes(&vis_vals) },
    };
    try model.safetensors.writeSafetensorsFile(alloc, tmp_path, &specs);

    var col = try model.SafetensorsCollection.openFile(alloc, tmp_path);
    defer col.deinit();

    try std.testing.expectEqual(@as(usize, 4), col.count());

    const emb_view = col.get("model.llm.embed.weight").?;
    try std.testing.expectEqual(model.safetensors.DType.BF16, emb_view.meta.dtype);
    try std.testing.expectEqualSlices(u16, &embed_vals, emb_view.asSlice(u16));

    const gate_view = col.get("model.llm.layers.0.mlp.gate.bias").?;
    try std.testing.expectEqualSlices(f32, &gate_vals, gate_view.asSlice(f32));

    const stats = try col.streamAll({}, struct {
        fn cb(_: void, _: model.safetensors.TensorView, _: model.safetensors.TensorPlacement) !void {}
    }.cb);
    try std.testing.expectEqual(@as(usize, 1), stats.cpu_tensors);
    try std.testing.expectEqual(@as(usize, 2), stats.gpu_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.skipped_tensors);
}

test "3. AVX2 multithreaded CPU embed gather, soft-prompt init & mean key" {
    const alloc = std.testing.allocator;
    const V: usize = 256;
    const D: usize = 256;
    var embed = try hetero.CpuEmbedTable.initSynthetic(alloc, V, D, 42, 1e-6);
    defer embed.deinit();

    const T: usize = 96;
    const tokens = try alloc.alloc(u32, T);
    defer alloc.free(tokens);
    for (0..T) |i| tokens[i] = @intCast((i * 17 + 3) % V);

    const out_st = try alloc.alloc(u16, T * D);
    defer alloc.free(out_st);
    const out_mt = try alloc.alloc(u16, T * D);
    defer alloc.free(out_mt);

    embed.gatherToBf16(tokens, out_st, true, 1);
    embed.gatherToBf16(tokens, out_mt, true, 4);
    try std.testing.expectEqualSlices(u16, out_st, out_mt);

    // Verify RMSNorm unit variance on row 0
    var sum_sq: f64 = 0.0;
    for (0..D) |d| {
        const f = hetero.cpu_embed.bf16ToF32(out_mt[d]);
        sum_sq += @as(f64, f) * @as(f64, f);
    }
    const rms = @sqrt(sum_sq / @as(f64, @floatFromInt(D)));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rms, 0.02);

    // ELM input init & CSPD vocab init
    const sp_elm = try alloc.alloc(f32, 20 * D);
    defer alloc.free(sp_elm);
    embed.initSoftPromptFromTokens(tokens, sp_elm, 20, true);

    const sp_cspd = try alloc.alloc(f32, 16 * D);
    defer alloc.free(sp_cspd);
    embed.initSoftPromptFromVocab(sp_cspd, 16, 99, true);

    const key = try alloc.alloc(f32, D);
    defer alloc.free(key);
    const scratch = try alloc.alloc(f32, D);
    defer alloc.free(scratch);
    embed.computeMeanEmbeddingKey(tokens, key, true, scratch);
    const self_sim = hetero.cpu_embed.cosineSimilarityAvx2(key, key);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), self_sim, 1e-4);
}

test "4. Intel UHD 630 Vulkan 1.4 iGPU probe, batch cosine similarity & BF16->FP8 + fallback" {
    const alloc = std.testing.allocator;

    var igpu = hetero.IgpuVulkan.init(true);
    defer igpu.deinit();

    std.debug.print("[test-model] Vulkan iGPU available={} vendor=0x{x} device=0x{x} name=\"{s}\"\n", .{
        igpu.available,
        igpu.device_info.vendor_id,
        igpu.device_info.device_id,
        igpu.device_info.name(),
    });
    // This machine has Intel UHD Graphics 630 (vendorID == 0x8086)!
    try std.testing.expect(igpu.available);
    try std.testing.expectEqual(@as(u32, 0x8086), igpu.device_info.vendor_id);

    // Batch cosine similarity on Intel UHD 630 vs AVX2 CPU
    const num_keys: usize = 128;
    const dim: usize = 256;
    const query = try alloc.alloc(f32, dim);
    defer alloc.free(query);
    const keys = try alloc.alloc(f32, num_keys * dim);
    defer alloc.free(keys);
    const scores_igpu = try alloc.alloc(f32, num_keys);
    defer alloc.free(scores_igpu);
    const scores_cpu = try alloc.alloc(f32, num_keys);
    defer alloc.free(scores_cpu);

    var prng = std.Random.DefaultPrng.init(1234);
    const rng = prng.random();
    for (query) |*q| q.* = rng.float(f32) * 2.0 - 1.0;
    for (keys) |*k| k.* = rng.float(f32) * 2.0 - 1.0;
    // Plant exact match at index 73
    @memcpy(keys[73 * dim .. 74 * dim], query);

    const ran_on_igpu = igpu.batchCosineSimilarity(query, keys, num_keys, dim, scores_igpu);
    try std.testing.expect(ran_on_igpu);

    var igpu_off = hetero.IgpuVulkan.init(false);
    defer igpu_off.deinit();
    const ran_fallback = igpu_off.batchCosineSimilarity(query, keys, num_keys, dim, scores_cpu);
    try std.testing.expect(!ran_fallback);

    var max_diff: f32 = 0.0;
    for (0..num_keys) |i| {
        const diff = @abs(scores_igpu[i] - scores_cpu[i]);
        if (diff > max_diff) max_diff = diff;
    }
    std.debug.print("[test-model] Intel UHD 630 cosine max_diff vs AVX2 CPU = {e:.3}, planted[73]={d:.6}\n", .{ max_diff, scores_igpu[73] });
    try std.testing.expect(max_diff < 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), scores_igpu[73], 1e-4);

    // BF16 -> FP8 E4M3 compression on Intel UHD 630 vs CPU
    const n_elems: usize = 1024;
    const src_bf16 = try alloc.alloc(u16, n_elems);
    defer alloc.free(src_bf16);
    const dst_igpu = try alloc.alloc(u8, n_elems);
    defer alloc.free(dst_igpu);
    const dst_cpu = try alloc.alloc(u8, n_elems);
    defer alloc.free(dst_cpu);
    for (src_bf16) |*b| b.* = hetero.cpu_embed.f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 10.0);

    var scale_igpu: f32 = 0.0;
    var scale_cpu: f32 = 0.0;
    try std.testing.expect(igpu.compressBf16ToFp8E4M3(src_bf16, dst_igpu, &scale_igpu));
    try std.testing.expect(!igpu_off.compressBf16ToFp8E4M3(src_bf16, dst_cpu, &scale_cpu));
    try std.testing.expectEqualSlices(u8, dst_cpu, dst_igpu);
}

test "5. ELM + CSPD modular memory pool (Tier-1 RAM, Tier-2 disk, iGPU retrieve, compose)" {
    const alloc = std.testing.allocator;
    const mem_dir = "/tmp/test_inkling_elm_pool";
    const D: u32 = 256;

    var igpu = hetero.IgpuVulkan.init(true);
    defer igpu.deinit();

    var pool = try hetero.ElmMemoryPool.init(alloc, D, mem_dir, &igpu);
    defer pool.deinit();

    const p1 = try alloc.alloc(f32, 4 * D);
    defer alloc.free(p1);
    @memset(p1, 1.0);
    const p2 = try alloc.alloc(f32, 6 * D);
    defer alloc.free(p2);
    @memset(p2, -2.0);

    const k1 = try alloc.alloc(f32, D);
    defer alloc.free(k1);
    @memset(k1, 0.0);
    k1[0] = 1.0;
    const k2 = try alloc.alloc(f32, D);
    defer alloc.free(k2);
    @memset(k2, 0.0);
    k2[1] = 1.0;

    try pool.put("mem_math", 4, p1, k1, null, 0, "{\"domain\":\"math\"}", true);
    try pool.put("mem_code", 6, p2, k2, null, 0, "{\"domain\":\"code\"}", true);

    var used_igpu = false;
    const hits = try pool.retrieve(alloc, k2, 2, &used_igpu);
    defer alloc.free(hits);
    try std.testing.expect(used_igpu);
    try std.testing.expectEqualStrings("mem_code", hits[0].id);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), hits[0].score, 1e-4);

    // Zero-training CSPD concatenation compose([mem_math, mem_code]) -> [10, D]
    var composed = try pool.compose(alloc, &.{ "mem_math", "mem_code" });
    defer composed.deinit();
    try std.testing.expectEqual(@as(u32, 10), composed.total_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), composed.data[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), composed.data[4 * D], 1e-6);

    // Reload from Tier-2 disk into a fresh pool
    var pool2 = try hetero.ElmMemoryPool.init(alloc, D, mem_dir, null);
    defer pool2.deinit();
    const loaded = try pool2.loadAllFromDisk();
    try std.testing.expect(loaded >= 2);
    try std.testing.expect(pool2.get("mem_math") != null);
    try std.testing.expect(pool2.get("mem_code") != null);
}

test "6. End-to-end RX 7900 XTX synthetic Inkling-2: forwardBackward + AdamW/Muon + sample + LoopCD + varloop" {
    const alloc = std.testing.allocator;

    // Micro Inkling-2-Mini (D=256, L=6 -> 10 logical visits, E=8, top_k=2, varloop=true for pass tests)
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;

    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, true, null);
    defer eng.deinit();

    const tokens = [_]u32{ 5, 12, 33, 47, 88, 19, 101, 42, 7, 15, 64, 99 };
    const targets = [_]i32{ 12, 33, 47, 88, 19, 101, 42, 7, 15, 64, 99, 2 };

    // A) ELM Soft Prompt (K=8, AdamW, pinned_prefix_swa=true) -> verify loss strictly decreases!
    var sp_elm = try eng.createSoftPrompt("elm_test", .{
        .mode = .elm,
        .num_tokens = 8,
        .optimizer = .adamw,
        .pinned_prefix_swa = true,
        .init_strategy = .input_embed,
        .learning_rate = 5e-2,
    }, &tokens, 77);
    defer sp_elm.deinit();

    var loss0: f32 = 0.0;
    var loss_last: f32 = 0.0;
    for (0..4) |step| {
        var fb = try eng.forwardBackward(&tokens, &targets, null, .cross_entropy, null, &sp_elm, 3);
        defer fb.deinit();
        try std.testing.expect(std.math.isFinite(fb.loss));
        try std.testing.expect(fb.grad_norm > 0.0);
        try std.testing.expect(fb.tier_cache_bytes_offloaded > 0);
        try std.testing.expect(fb.tier_cache_bytes_prefetched > 0);
        if (step == 0) loss0 = fb.loss;
        loss_last = fb.loss;

        const opt = try eng.optimStep(&sp_elm, null, null);
        std.debug.print("[test-model] ELM-AdamW step {d}: loss={d:.4} grad_norm={d:.4} param_norm={d:.4}\n", .{
            opt.step, fb.loss, opt.grad_norm, opt.param_norm,
        });
    }
    try std.testing.expect(loss_last < loss0);

    // B) CSPD Soft Prompt (K=16, Muon 5x Newton-Schulz) + DR-GRPO RL loss!
    var sp_cspd = try eng.createSoftPrompt("cspd_test", .{
        .mode = .cspd,
        .num_tokens = 16,
        .optimizer = .muon,
        .pinned_prefix_swa = false,
        .init_strategy = .vocab_sample,
        .learning_rate = 5e-2,
    }, null, 88);
    defer sp_cspd.deinit();

    const adv = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var fb_rl = try eng.forwardBackward(&tokens, &targets, null, .dr_grpo, .{ .advantages = &adv }, &sp_cspd, 3);
    defer fb_rl.deinit();
    try std.testing.expect(std.math.isFinite(fb_rl.loss));
    try std.testing.expect(fb_rl.grad_norm > 0.0);
    const opt_muon = try eng.optimStep(&sp_cspd, null, .muon);
    std.debug.print("[test-model] CSPD-Muon DR-GRPO step {d}: loss={d:.4} grad_norm={d:.4} param_norm={d:.4}\n", .{
        opt_muon.step, fb_rl.loss, opt_muon.grad_norm, opt_muon.param_norm,
    });

    // C) Sampling: standard P=3, Varloop P=2 + shared KV + LoopCD-Hidden, and LoopCD-Logits (adaptive + APC)
    var s_base = try eng.sample(tokens[0..6], .{
        .max_tokens = 6,
        .temperature = 0.0,
        .num_passes = 3,
        .loop_share_cache = false,
        .loopcd = .{ .enabled = false },
    }, &sp_elm, null);
    defer s_base.deinit();
    try std.testing.expect(s_base.tokens.len >= 1);
    try std.testing.expect(!s_base.loopcd_applied);

    var s_hidden = try eng.sample(tokens[0..6], .{
        .max_tokens = 6,
        .temperature = 0.0,
        .num_passes = 2,
        .loop_share_cache = true,
        .loopcd = .{ .enabled = true, .mode = .hidden, .alpha = 0.35, .contrast_pass = 1 },
    }, &sp_elm, null);
    defer s_hidden.deinit();
    try std.testing.expect(s_hidden.tokens.len >= 1);
    try std.testing.expect(s_hidden.loopcd_applied);
    try std.testing.expect(s_hidden.loop_share_cache);
    try std.testing.expectEqual(@as(u32, 2), s_hidden.active_passes);

    var s_logits = try eng.sample(tokens[0..6], .{
        .max_tokens = 6,
        .temperature = 0.7,
        .seed = 42,
        .num_passes = 3,
        .loop_share_cache = true,
        .loopcd = .{
            .enabled = true,
            .mode = .logits,
            .alpha = 0.25,
            .contrast_pass = 1,
            .adaptive_margin = true,
            .omega_max = 0.8,
            .apc_beta = 0.1,
        },
    }, &sp_elm, null);
    defer s_logits.deinit();
    try std.testing.expect(s_logits.tokens.len >= 1);
    try std.testing.expect(s_logits.loopcd_applied);
    for (s_logits.logprobs) |lp| {
        try std.testing.expect(std.math.isFinite(lp) and lp <= 0.0);
    }

    std.debug.print("[test-model] Sample OK: base={d} toks, varloop+LoopCD-Hidden={d} toks, LoopCD-Logits={d} toks\n", .{
        s_base.tokens.len,
        s_hidden.tokens.len,
        s_logits.tokens.len,
    });
}

test "7. HybridKvCache prefix snapshot rewind & SoftPromptState clone" {
    const alloc = std.testing.allocator;
    const cfg = model.ModelConfig.syntheticMicro();

    var hip = try rocm.Hip.init();
    defer hip.deinit();
    try hip.initDevice(0);
    const stream = try hip.streamCreate(rocm.hip.hipStreamNonBlocking);
    defer hip.streamDestroy(stream) catch {};

    // HybridKvCache prefix snapshot & rewind
    var kvc = try model.HybridKvCache.init(alloc, &hip, cfg, 128, 3, false);
    defer kvc.deinit();
    try std.testing.expectEqual(@as(usize, 10), kvc.kv_slots.len);
    try std.testing.expectEqual(@as(usize, 10), kvc.conv_slots.len);

    kvc.seq_len = 8; // Simulate 8-token soft prompt prefilled
    try kvc.savePrefixSnapshot(stream);
    kvc.seq_len = 42; // Simulate rollout generation
    try kvc.restorePrefixSnapshot(stream);
    try std.testing.expectEqual(@as(u32, 8), kvc.seq_len);

    // Varloop shared-KV mode collapses KV slots to 6 physical layers while keeping 10 per-visit SConv slots!
    var kvc_shared = try model.HybridKvCache.init(alloc, &hip, cfg, 128, 3, true);
    defer kvc_shared.deinit();
    try std.testing.expectEqual(@as(usize, 6), kvc_shared.kv_slots.len);
    try std.testing.expectEqual(@as(usize, 10), kvc_shared.conv_slots.len);

    // SoftPromptState upload/clone/download round-trip
    var sp = try model.SoftPromptState.init(alloc, &hip, "sp_src", .{ .num_tokens = 8 }, cfg.hidden_size);
    defer sp.deinit();
    const init_vals = try alloc.alloc(f32, sp.numElements());
    defer alloc.free(init_vals);
    for (init_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.1;
    try sp.uploadFromHost(init_vals, stream);

    var sp_copy = try sp.clone("sp_dst", stream);
    defer sp_copy.deinit();
    const out_vals = try alloc.alloc(f32, sp_copy.numElements());
    defer alloc.free(out_vals);
    try sp_copy.downloadToHost(out_vals, stream);
    try std.testing.expectEqualSlices(f32, init_vals, out_vals);
}

test "8. 3-tier multi-turn PrefixKvCache (Tier-0 VRAM, Tier-1 DDR4, Tier-2 SSD) matches cold prefill" {
    const alloc = std.testing.allocator;
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;

    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    // 20-token Turn 1 prompt + 6-token Turn 2 suffix
    const turn1 = [_]u32{ 5, 12, 33, 44, 7, 19, 88, 91, 14, 27, 63, 42, 11, 55, 73, 29, 8, 99, 61, 17 };
    const turn2 = [_]u32{ 5, 12, 33, 44, 7, 19, 88, 91, 14, 27, 63, 42, 11, 55, 73, 29, 8, 99, 61, 17, 101, 202, 30, 41, 52, 63 };

    // 1. Cold reference on turn2 (no prefix cache)
    var ref = try eng.sample(&turn2, .{
        .max_tokens = 6,
        .temperature = 0.0,
        .enable_prefix_cache = false,
    }, null, null);
    defer ref.deinit();
    try std.testing.expectEqual(@as(u32, 0), ref.prompt_cache_hit_tokens);

    // 2. Turn 1 with prefix cache enabled (max_tokens = 1 so end-of-turn KV holds exact `turn1`!)
    var t1 = try eng.sample(&turn1, .{
        .max_tokens = 1,
        .temperature = 0.0,
        .enable_prefix_cache = true,
    }, null, null);
    defer t1.deinit();
    try std.testing.expectEqual(@as(u32, 0), t1.prompt_cache_hit_tokens);

    // 3. Turn 2 -> Tier-0 VRAM hit (exact match with cold ref!)
    var hit_t0 = try eng.sample(&turn2, .{
        .max_tokens = 6,
        .temperature = 0.0,
        .enable_prefix_cache = true,
    }, null, null);
    defer hit_t0.deinit();
    try std.testing.expectEqual(@as(u32, turn1.len), hit_t0.prompt_cache_hit_tokens);
    try std.testing.expect(eng.prefix_cache.stats.tier0_hits >= 1);
    try std.testing.expectEqualSlices(u32, ref.tokens, hit_t0.tokens);
    for (ref.logprobs, hit_t0.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }

    // 4. Invalidate Tier-0 VRAM -> Turn 2 hits Tier-1 Pinned DDR4!
    eng.prefix_cache.invalidateTier0();
    var hit_t1 = try eng.sample(&turn2, .{
        .max_tokens = 6,
        .temperature = 0.0,
        .enable_prefix_cache = true,
    }, null, null);
    defer hit_t1.deinit();
    try std.testing.expectEqual(@as(u32, turn1.len), hit_t1.prompt_cache_hit_tokens);
    try std.testing.expect(eng.prefix_cache.stats.tier1_hits >= 1);
    try std.testing.expectEqualSlices(u32, ref.tokens, hit_t1.tokens);
    for (ref.logprobs, hit_t1.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }

    // 5. Force Tier-2 NVMe/SSD spill & reload parity!
    try eng.configurePrefixSpillDir("/tmp/inkling_prefix_t2_test");
    eng.prefix_cache.cfg.max_tier1_bytes = eng.prefix_cache.entries.items[0].payload_bytes; // room for 1 entry only -> spills ALL prior entries including turn1 to SSD!
    const other = [_]u32{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 20, 30, 40, 50, 60, 70, 80, 90 };
    var t_other = try eng.sample(&other, .{
        .max_tokens = 1,
        .temperature = 0.0,
        .enable_prefix_cache = true,
    }, null, null);
    defer t_other.deinit();
    try std.testing.expect(eng.prefix_cache.stats.tier2_spills >= 1);

    eng.prefix_cache.invalidateTier0();
    eng.prefix_cache.cfg.max_tier1_bytes = 64 * 1024 * 1024;
    var hit_t2 = try eng.sample(&turn2, .{
        .max_tokens = 6,
        .temperature = 0.0,
        .enable_prefix_cache = true,
    }, null, null);
    defer hit_t2.deinit();
    try std.testing.expectEqual(@as(u32, turn1.len), hit_t2.prompt_cache_hit_tokens);
    try std.testing.expect(eng.prefix_cache.stats.tier2_hits >= 1);
    try std.testing.expect(eng.prefix_cache.stats.tier2_reloads >= 1);
    try std.testing.expectEqualSlices(u32, ref.tokens, hit_t2.tokens);
    for (ref.logprobs, hit_t2.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }

    std.debug.print("[test-model] PrefixKvCache 3-Tier OK: T0={d} T1={d} T2={d} spills={d} reloads={d}\n", .{
        eng.prefix_cache.stats.tier0_hits,
        eng.prefix_cache.stats.tier1_hits,
        eng.prefix_cache.stats.tier2_hits,
        eng.prefix_cache.stats.tier2_spills,
        eng.prefix_cache.stats.tier2_reloads,
    });
}

test "9. 128K Tiled forwardBackwardLongSeq exact loss + logprobs + SoftPrompt gradient parity (P=3 VarLoop, D_h=128)" {
    const alloc = std.testing.allocator;
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;
    cfg.head_dim = 128;
    cfg.swa_head_dim = 128;
    cfg.num_attention_heads = 6;
    cfg.num_key_value_heads = 2;
    cfg.swa_num_attention_heads = 6;
    cfg.swa_num_key_value_heads = 2;
    cfg.d_rel = 16;
    cfg.rel_extent = 128;
    cfg.sliding_window_size = 256;

    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    const K_sp: u32 = 8;
    const T_tok: usize = 504; // T_total = 512 -> 2 chunks of 256!
    const tokens = try alloc.alloc(u32, T_tok);
    defer alloc.free(tokens);
    const targets = try alloc.alloc(i32, T_tok);
    defer alloc.free(targets);
    for (0..T_tok) |i| {
        tokens[i] = @intCast((i * 37 + 13) % cfg.unpadded_vocab_size);
        targets[i] = @intCast((i * 53 + 7) % cfg.unpadded_vocab_size);
    }

    var sp_ref = try model.SoftPromptState.init(alloc, &eng.hip_ctx, "sp_ref", .{ .num_tokens = K_sp, .pinned_prefix_swa = false }, cfg.hidden_size);
    defer sp_ref.deinit();
    var sp_long = try sp_ref.clone("sp_long", eng.compute_stream);
    defer sp_long.deinit();

    // 1. Standard full-sequence P=3 forward+backward reference
    var ref = try eng.forwardBackwardEx(tokens, targets, null, .cross_entropy, null, &sp_ref, 3, false);
    defer ref.deinit();

    // 2. Tiled 128K forwardBackwardLongSeq with T_chunk = 256 (crosses chunk boundaries for SConv, SWA-256, Global, and P=3!)
    var long = try eng.forwardBackwardLongSeq(tokens, targets, null, .cross_entropy, null, &sp_long, 3, false, 256);
    defer long.deinit();

    const loss_diff = @abs(ref.loss - long.loss);
    var max_lp_diff: f32 = 0.0;
    for (ref.logprobs, long.logprobs) |a, b| {
        const d = @abs(a - b);
        if (d > max_lp_diff) max_lp_diff = d;
    }

    const g_ref = try alloc.alloc(f32, sp_ref.numElements());
    defer alloc.free(g_ref);
    const g_long = try alloc.alloc(f32, sp_long.numElements());
    defer alloc.free(g_long);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(g_ref), sp_ref.grad_f32);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(g_long), sp_long.grad_f32);

    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var max_g_diff: f32 = 0.0;
    for (g_ref, g_long) |a, b| {
        const d = @abs(a - b);
        if (d > max_g_diff) max_g_diff = d;
        diff_sq += @as(f64, a - b) * @as(f64, a - b);
        ref_sq += @as(f64, a) * @as(f64, a);
    }
    const grad_rel_l2: f64 = @sqrt(diff_sq) / (@sqrt(ref_sq) + 1e-12);

    std.debug.print("[test-model] 128K LongSeq P=3 Parity: loss_diff={e:.3} max_lp_diff={e:.3} grad_rel_l2={e:.3} max_g_diff={e:.3} gnorm_ref={d:.4} gnorm_long={d:.4}\n", .{
        loss_diff, max_lp_diff, grad_rel_l2, max_g_diff, ref.grad_norm, long.grad_norm,
    });
    try std.testing.expect(loss_diff < 5e-3);
    try std.testing.expect(max_lp_diff < 5e-2);
    try std.testing.expect(grad_rel_l2 < 1e-2);
}

test "10. Signed-weight CE (DPO) + Immutable SoftPrompt Snapshot + Multi-Length owned_kv<->cached_kv Cycle" {
    const alloc = std.testing.allocator;
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;
    cfg.sliding_window_size = 256;

    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    // 10a. Signed-weight CE (DPO/RL negative weights): grad(+w) == -grad(-w) and loss(+w) == -loss(-w)
    const toks = [_]u32{ 11, 23, 37, 51, 67, 83, 97, 109, 127, 139, 151, 163 };
    const tgts = [_]i32{ 23, 37, 51, 67, 83, 97, 109, 127, 139, 151, 163, 7 };
    const w_pos = [_]f32{ 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    const w_neg = [_]f32{ 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0 };

    var sp_pos = try eng.createSoftPrompt("sp_pos", .{
        .mode = .elm,
        .num_tokens = 4,
        .optimizer = .adamw,
        .init_strategy = .input_embed,
        .learning_rate = 5e-2,
    }, &toks, 101);
    defer sp_pos.deinit();
    var sp_neg = try sp_pos.clone("sp_neg", eng.compute_stream);
    defer sp_neg.deinit();
    var sp_snap = try sp_pos.clone("sp_snap", eng.compute_stream);
    defer sp_snap.deinit();

    const no_norm_rl = model.RlLossInputs{ .normalize_ce_weights = false };
    var fb_pos = try eng.forwardBackward(&toks, &tgts, &w_pos, .cross_entropy, no_norm_rl, &sp_pos, 3);
    defer fb_pos.deinit();
    var fb_neg = try eng.forwardBackward(&toks, &tgts, &w_neg, .cross_entropy, no_norm_rl, &sp_neg, 3);
    defer fb_neg.deinit();

    try std.testing.expect(std.math.isFinite(fb_pos.loss) and fb_pos.loss > 0.0);
    try std.testing.expect(std.math.isFinite(fb_neg.loss) and fb_neg.loss < 0.0);
    try std.testing.expect(@abs(fb_pos.loss + fb_neg.loss) < 1e-2);

    const gp = try alloc.alloc(f32, sp_pos.numElements());
    defer alloc.free(gp);
    const gn = try alloc.alloc(f32, sp_neg.numElements());
    defer alloc.free(gn);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(gp), sp_pos.grad_f32);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(gn), sp_neg.grad_f32);

    var dot_pn: f64 = 0.0;
    var norm_p: f64 = 0.0;
    var norm_n: f64 = 0.0;
    for (gp, gn) |a, b| {
        try std.testing.expect(std.math.isFinite(a) and std.math.isFinite(b));
        dot_pn += @as(f64, a) * @as(f64, b);
        norm_p += @as(f64, a) * @as(f64, a);
        norm_n += @as(f64, b) * @as(f64, b);
    }
    const cos_pn = dot_pn / (@sqrt(norm_p * norm_n) + 1e-12);
    try std.testing.expect(cos_pn < -0.99);

    // 10b. Immutable SoftPrompt Snapshot Isolation across optimStep on source
    const snap_before = try alloc.alloc(f32, sp_snap.numElements());
    defer alloc.free(snap_before);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(snap_before), sp_snap.params_f32);
    _ = try eng.optimStep(&sp_pos, null, null);
    const snap_after = try alloc.alloc(f32, sp_snap.numElements());
    defer alloc.free(snap_after);
    const pos_after = try alloc.alloc(f32, sp_pos.numElements());
    defer alloc.free(pos_after);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(snap_after), sp_snap.params_f32);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(pos_after), sp_pos.params_f32);

    var max_snap_drift: f32 = 0.0;
    var max_pos_delta: f32 = 0.0;
    for (snap_before, snap_after, pos_after) |b, a, p| {
        max_snap_drift = @max(max_snap_drift, @abs(a - b));
        max_pos_delta = @max(max_pos_delta, @abs(p - b));
    }
    try std.testing.expect(max_snap_drift == 0.0);
    try std.testing.expect(max_pos_delta > 1e-4);

    // 10c. Multi-Length cached_kv (T=12) -> chunked owned_kv (T=1280 > PREFILL_CHUNK=1024) -> cached_kv (T=12)
    var s_before = try eng.sample(&toks, .{ .max_tokens = 6, .temperature = 0.0, .seed = 42, .num_passes = 3 }, null, null);
    defer s_before.deinit();

    const long_prompt = try alloc.alloc(u32, 1280);
    defer alloc.free(long_prompt);
    for (long_prompt, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % cfg.unpadded_vocab_size);
    var s_long = try eng.sample(long_prompt, .{ .max_tokens = 6, .temperature = 0.0, .seed = 42, .num_passes = 3 }, null, null);
    defer s_long.deinit();
    try std.testing.expect(s_long.tokens.len == 6);
    for (s_long.logprobs) |lp| try std.testing.expect(std.math.isFinite(lp));

    var s_after = try eng.sample(&toks, .{ .max_tokens = 6, .temperature = 0.0, .seed = 42, .num_passes = 3 }, null, null);
    defer s_after.deinit();
    try std.testing.expectEqual(s_before.tokens.len, s_after.tokens.len);
    for (s_before.tokens, s_after.tokens) |a, b| try std.testing.expectEqual(a, b);
    for (s_before.logprobs, s_after.logprobs) |a, b| try std.testing.expect(@abs(a - b) < 1e-3);

    std.debug.print("[test-model] Guard10 OK: cos(g+,g-)={d:.4} snap_drift={e:.1} pos_delta={e:.2} owned_kv_cycle=exact\n", .{
        cos_pn, max_snap_drift, max_pos_delta,
    });
}

test "11. OOM Double-Free Guard (HybridKvCache/BatchDecodeState) & 4K+ owned_kv Tier-1 Prefix Parity" {
    const alloc = std.testing.allocator;
    const cfg = model.ModelConfig.syntheticMicro();

    var hip_ctx = try rocm.Hip.init();
    defer hip_ctx.deinit();

    // 11a. Host OOM unwind in HybridKvCache.init & BatchDecodeState.init (zero double-free, zero leak)
    for (0..2) |fi| {
        var fa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fi });
        try std.testing.expectError(error.OutOfMemory, model.HybridKvCache.init(fa.allocator(), &hip_ctx, cfg, 64, 3, false));
        var fa2 = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fi });
        try std.testing.expectError(error.OutOfMemory, model.kv_cache.BatchDecodeState.init(fa2.allocator(), &hip_ctx, cfg, 2, 16, 3, false));
    }
    // 11b. Deliberate GPU OOM inside HybridKvCache.init must unwind cleanly without double-freeing kv_slots/conv_slots
    if (model.HybridKvCache.init(alloc, &hip_ctx, cfg, 200_000_000, 3, false)) |*kv_ok| {
        var kv = kv_ok.*;
        kv.deinit();
    } else |_| {}

    // 11c. Crossing max_seq > 4096 (cached_kv -> owned_kv) with enable_prefix_cache=true must
    //      invalidate Tier-0 VRAM, restore from Tier-1 DDR4 into owned_kv, and match cold uncached parity!
    var eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    const p4k = try alloc.alloc(u32, 4100);
    defer alloc.free(p4k);
    for (p4k, 0..) |*t, i| t.* = @intCast((i * 19 + 3) % cfg.unpadded_vocab_size);

    // Cold reference with prefix cache disabled
    var s_ref = try eng.sample(p4k, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 99,
        .num_passes = 3,
        .enable_prefix_cache = false,
    }, null, null);
    defer s_ref.deinit();

    // Warm Tier-0 + Tier-1 with short prefix (p4k[0..32]) inside cached_kv
    var s_short = try eng.sample(p4k[0..32], .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 99,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, null, null);
    defer s_short.deinit();

    // Now cross max_seq > 4096 (owned_kv): must NOT blindly reuse empty owned_kv as Tier-0!
    var s_cross = try eng.sample(p4k, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 99,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, null, null);
    defer s_cross.deinit();

    try std.testing.expectEqualSlices(u32, s_ref.tokens, s_cross.tokens);
    for (s_ref.logprobs, s_cross.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }
    std.debug.print("[test-model] Guard11 OK: OOM unwind clean + 4K+ owned_kv prefix hit={d} exact parity\n", .{
        s_cross.prompt_cache_hit_tokens,
    });
}

test "14. RL Unnormalized Weights Scaling & Distinct ref_logprobs KL in CISPO/PPO" {
    const alloc = std.testing.allocator;
    const cfg = model.ModelConfig.syntheticMicro();
    var eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    var sp_cfg = model.SoftPromptConfig.elmDefault();
    sp_cfg.num_tokens = 8;
    var sp = try eng.createSoftPrompt("rl-guard12", sp_cfg, null, 777);
    defer sp.deinit();

    const toks = [_]u32{ 5, 11, 17, 23, 29, 31, 37, 41 };
    const tgts = [_]i32{ 11, 17, 23, 29, 31, 37, 41, 43 };
    const w_full = [_]f32{ 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    const w_quarter = [_]f32{ 0.0, 0.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 };
    const adv = [_]f32{ 0.0, 0.0, 0.5, -0.5, 0.8, -0.3, 0.4, 0.6 };

    // Forward-only to get exact current policy logprobs (`old_lp = lp`)
    var fb0 = try eng.forwardBackwardEx(&toks, &tgts, &w_full, .cross_entropy, .{ .normalize_ce_weights = false }, &sp, 3, true);
    defer fb0.deinit();

    const ref_lp = try alloc.alloc(f32, toks.len);
    defer alloc.free(ref_lp);
    for (fb0.logprobs, 0..) |lp, i| ref_lp[i] = lp - 0.5; // distinct frozen ref != old_lp

    // 12a. Unnormalized CISPO: pre-dividing weights by 4 must scale grad_norm by exact 1/4 (not cancelled!)
    try sp.zeroGrad(eng.compute_stream);
    var fb_full = try eng.forwardBackwardEx(&toks, &tgts, &w_full, .cispo, .{
        .old_logprobs = fb0.logprobs,
        .advantages = &adv,
        .kl_beta = 0.0,
        .normalize_ce_weights = false,
    }, &sp, 3, false);
    defer fb_full.deinit();

    try sp.zeroGrad(eng.compute_stream);
    var fb_qtr = try eng.forwardBackwardEx(&toks, &tgts, &w_quarter, .cispo, .{
        .old_logprobs = fb0.logprobs,
        .advantages = &adv,
        .kl_beta = 0.0,
        .normalize_ce_weights = false,
    }, &sp, 3, false);
    defer fb_qtr.deinit();

    const ratio = fb_full.grad_norm / (fb_qtr.grad_norm + 1e-12);
    try std.testing.expect(@abs(ratio - 4.0) < 2e-2);

    // 12b. CISPO with adv=0, old_lp=lp, distinct ref_lp != lp, kl_beta=0.1 must yield nonzero KL grad!
    const zero_adv: [toks.len]f32 = @splat(0.0);
    try sp.zeroGrad(eng.compute_stream);
    var fb_kl = try eng.forwardBackwardEx(&toks, &tgts, &w_full, .cispo, .{
        .old_logprobs = fb0.logprobs,
        .ref_logprobs = ref_lp,
        .advantages = &zero_adv,
        .kl_beta = 0.1,
        .normalize_ce_weights = false,
    }, &sp, 3, false);
    defer fb_kl.deinit();
    try std.testing.expect(fb_kl.loss > 1e-3);
    try std.testing.expect(fb_kl.grad_norm > 1e-5);

    std.debug.print("[test-model] Guard14 OK: cispo weight-scale ratio={d:.3} (exp 4.0), kl_grad_norm={e:.3}\n", .{
        ratio, fb_kl.grad_norm,
    });
}

test "12. Soft-Prompt 3-Tier Prefix KV Cache Parity, Isolation & Step Invalidation" {
    const alloc = std.testing.allocator;
    const cfg = model.ModelConfig.syntheticMicro();

    var eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    var sp = try eng.createSoftPrompt("sp-cache-test", .{
        .mode = .cspd,
        .num_tokens = 8,
        .optimizer = .muon,
        .pinned_prefix_swa = false,
    }, null, 123);
    defer sp.deinit();

    var p_turn1: [32]u32 = undefined;
    for (&p_turn1, 0..) |*t, i| t.* = @intCast((i * 11 + 5) % cfg.unpadded_vocab_size);
    // Turn 1 with soft prompt + prefix cache enabled (warms Tier-0 + Tier-1 with `[sp, p_turn1, gen[0..3]]`)
    var s_t1 = try eng.sample(&p_turn1, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 77,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, &sp, null);
    defer s_t1.deinit();

    // Multi-turn Turn 2 extends `p_turn1 ++ s_t1.tokens[0..3]` (exact cached prefix, like chat history!)
    var p_turn2: [48]u32 = undefined;
    @memcpy(p_turn2[0..32], &p_turn1);
    const fed_gen = if (s_t1.tokens.len > 0) s_t1.tokens.len - 1 else 0;
    for (0..fed_gen) |gi| p_turn2[32 + gi] = s_t1.tokens[gi];
    for (p_turn2[32 + fed_gen ..], 0..) |*t, i| t.* = @intCast((i * 7 + 13) % cfg.unpadded_vocab_size);

    // Base model on Turn 2 must NOT hit soft-prompt cache (soft_prompt_hash isolation)
    var s_base = try eng.sample(&p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 77,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, null, null);
    defer s_base.deinit();
    try std.testing.expectEqual(@as(u32, 0), s_base.prompt_cache_hit_tokens);

    // Turn 2 with soft prompt must hit Tier-1 DDR4 (Base evicted Tier-0) and match cold ref!
    var s_t2_cached = try eng.sample(&p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 77,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, &sp, null);
    defer s_t2_cached.deinit();
    try std.testing.expectEqual(@as(u32, @intCast(32 + fed_gen)), s_t2_cached.prompt_cache_hit_tokens);

    // Cold uncached reference on Turn 2 with soft prompt (must match cached Turn 2!)
    var s_ref = try eng.sample(&p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 77,
        .num_passes = 3,
        .enable_prefix_cache = false,
    }, &sp, null);
    defer s_ref.deinit();
    try std.testing.expectEqualSlices(u32, s_ref.tokens, s_t2_cached.tokens);
    for (s_ref.logprobs, s_t2_cached.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }

    // Bumping soft_prompt.step (simulating optim_step) must invalidate cache key cleanly
    sp.step += 1;
    var s_after_step = try eng.sample(&p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 77,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, &sp, null);
    defer s_after_step.deinit();
    try std.testing.expectEqual(@as(u32, 0), s_after_step.prompt_cache_hit_tokens);

    std.debug.print("[test-model] Guard12 OK: Soft-prompt prefix cache hit={d}, isolation + step-invalidation + exact parity verified\n", .{
        s_t2_cached.prompt_cache_hit_tokens,
    });
}

test "13. Pinned-Prefix SWA Long-Seq Training Parity & Expanded SWA KV Capacity" {
    const alloc = std.testing.allocator;
    var cfg = model.ModelConfig.syntheticMicro();
    cfg.loop_config.is_varloop = true;
    cfg.head_dim = 128;
    cfg.swa_head_dim = 128;
    cfg.num_attention_heads = 6;
    cfg.num_key_value_heads = 2;
    cfg.swa_num_attention_heads = 6;
    cfg.swa_num_key_value_heads = 2;
    cfg.d_rel = 16;
    cfg.rel_extent = 128;
    cfg.sliding_window_size = 256;

    const eng = try model.Inkling2Engine.initSynthetic(alloc, cfg, false, null);
    defer eng.deinit();

    // 13a. Expanded SWA KV capacity: `slot.capacity = min(max_seq_len, sliding_window + pin)`
    //      preserves the full 256-token local ring alongside K=37 pinned soft-prompt rows!
    {
        var kvc_pin = try model.HybridKvCache.initWithPinned(alloc, &eng.hip_ctx, cfg, 512, 3, false, 37);
        defer kvc_pin.deinit();
        try std.testing.expectEqual(@as(u32, 37), kvc_pin.pinned_prefix_len);
        var saw_local = false;
        var saw_global = false;
        for (kvc_pin.kv_slots) |slot| {
            if (slot.is_local) {
                saw_local = true;
                try std.testing.expectEqual(@as(u32, 256 + 37), slot.capacity);
            } else {
                saw_global = true;
                try std.testing.expectEqual(@as(u32, 512), slot.capacity);
            }
        }
        try std.testing.expect(saw_local and saw_global);
    }

    // 13b. Long-sequence training with `pinned_prefix_swa=true` and non-tile-aligned K=37 (`T_total = 417 > 256 + 37`)
    const K_sp: u32 = 37;
    const T_tok: usize = 380;
    const tokens = try alloc.alloc(u32, T_tok);
    defer alloc.free(tokens);
    const targets = try alloc.alloc(i32, T_tok);
    defer alloc.free(targets);
    for (0..T_tok) |i| {
        tokens[i] = @intCast((i * 29 + 11) % cfg.unpadded_vocab_size);
        targets[i] = @intCast((i * 43 + 5) % cfg.unpadded_vocab_size);
    }

    var sp_ref = try model.SoftPromptState.init(alloc, &eng.hip_ctx, "sp_pin_ref", .{
        .num_tokens = K_sp,
        .pinned_prefix_swa = true,
    }, cfg.hidden_size);
    defer sp_ref.deinit();
    var sp_long = try sp_ref.clone("sp_pin_long", eng.compute_stream);
    defer sp_long.deinit();

    var ref = try eng.forwardBackwardEx(tokens, targets, null, .cross_entropy, null, &sp_ref, 3, false);
    defer ref.deinit();
    var long = try eng.forwardBackwardLongSeq(tokens, targets, null, .cross_entropy, null, &sp_long, 3, false, 256);
    defer long.deinit();

    const loss_diff = @abs(ref.loss - long.loss);
    var max_lp_diff: f32 = 0.0;
    for (ref.logprobs, long.logprobs) |a, b| {
        const d = @abs(a - b);
        if (d > max_lp_diff) max_lp_diff = d;
    }

    const g_ref = try alloc.alloc(f32, sp_ref.numElements());
    defer alloc.free(g_ref);
    const g_long = try alloc.alloc(f32, sp_long.numElements());
    defer alloc.free(g_long);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(g_ref), sp_ref.grad_f32);
    try eng.hip_ctx.memcpyDtoH(std.mem.sliceAsBytes(g_long), sp_long.grad_f32);

    var dot: f64 = 0.0;
    var n_ref: f64 = 0.0;
    var n_long: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (g_ref, g_long) |a, b| {
        const da: f64 = a;
        const db: f64 = b;
        dot += da * db;
        n_ref += da * da;
        n_long += db * db;
        err_sq += (da - db) * (da - db);
    }
    const cos_sim = dot / (@sqrt(n_ref) * @sqrt(n_long) + 1e-12);
    const rel_l2 = @sqrt(err_sq) / (@sqrt(n_ref) + 1e-12);
    std.debug.print("[test-model] Guard13a LongSeq pinned_prefix_swa=true (K=37, T=417, swa=256): loss_diff={e:.3} max_lp={e:.3} cos={d:.6} rel_l2={e:.3}\n", .{
        loss_diff, max_lp_diff, cos_sim, rel_l2,
    });
    try std.testing.expect(n_ref > 1e-6);
    try std.testing.expect(loss_diff < 5e-3);
    try std.testing.expect(max_lp_diff < 5e-2);
    try std.testing.expect(cos_sim > 0.999);
    try std.testing.expect(rel_l2 < 5e-2);

    // 13c. Inference past SWA wrap (`pos > swa + pin = 293`) with expanded SWA KV capacity + prefix cache
    const p_turn1 = tokens[0..300];
    var s_t1 = try eng.sample(p_turn1, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 42,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, &sp_ref, null);
    defer s_t1.deinit();

    var p_turn2 = try alloc.alloc(u32, 320);
    defer alloc.free(p_turn2);
    @memcpy(p_turn2[0..300], p_turn1);
    const fed = if (s_t1.tokens.len > 0) s_t1.tokens.len - 1 else 0;
    for (0..fed) |gi| p_turn2[300 + gi] = s_t1.tokens[gi];
    for (p_turn2[300 + fed ..], 0..) |*t, i| t.* = @intCast((i * 17 + 3) % cfg.unpadded_vocab_size);

    var s_cached = try eng.sample(p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 42,
        .num_passes = 3,
        .enable_prefix_cache = true,
    }, &sp_ref, null);
    defer s_cached.deinit();
    var s_cold = try eng.sample(p_turn2, .{
        .max_tokens = 4,
        .temperature = 0.0,
        .seed = 42,
        .num_passes = 3,
        .enable_prefix_cache = false,
    }, &sp_ref, null);
    defer s_cold.deinit();

    try std.testing.expectEqual(@as(u32, @intCast(300 + fed)), s_cached.prompt_cache_hit_tokens);
    try std.testing.expectEqualSlices(u32, s_cold.tokens, s_cached.tokens);
    for (s_cold.logprobs, s_cached.logprobs) |a, b| {
        try std.testing.expect(@abs(a - b) < 5e-2);
    }
    std.debug.print("[test-model] Guard13b OK: Expanded SWA KV wrap inference (K=37, pos=361 > 293) hit={d} exact parity\n", .{
        s_cached.prompt_cache_hit_tokens,
    });
}



