const std = @import("std");
const tok = @import("tokenizer");
const template = @import("template");
const engine_mod = @import("vk_engine.zig");
const chat_prompt = @import("chat_prompt.zig");
const dense_chat = @import("vk_dense_chat.zig");
const minicpm5_chat = @import("vk_minicpm5_chat.zig");
const inkling2_chat = @import("vk_inkling2_chat.zig");
const labstate = @import("labstate.zig");

threadlocal var tls_anchor: u8 align(64) = 0;
const handoff = @import("handoff.zig");
const stopped = &handoff.parent;
threadlocal var armed = false;
export fn lf_arm() void {
    handoff.layer.store(0, .release);
    stopped.store(false,.release);
    armed = true;
}
var cached_engine: ?*engine_mod.VkQwen4Engine = null;
var pending_archive_cache: ?[:0]u8 = null;

fn clearPendingArchiveCache() void {
    if (pending_archive_cache) |path| std.heap.c_allocator.free(path);
    pending_archive_cache = null;
}

const Callback = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const RenderedPrompt = chat_prompt.RenderedPrompt;
const renderMessages = chat_prompt.renderMessages;

// JNI calls this only between completed requests under EngineBridge.LOCK.
export fn lf_shrink_experts() i64 {
    const eng = cached_engine orelse return -1;
    const freed = eng.shared_chat.pressure();
    if (freed > 0 and (eng.want_cache_mb orelse 0) != 2048) return @intCast(freed);
    return eng.shrinkExperts();
}

export fn tf_chat_stop() void {
    stopped.store(true, .release);
}

export fn tf_vk_chat_stop() void {
    stopped.store(true, .release);
}

export fn tf_vk_chat_reset() void {
    stopped.store(false, .release);
    clearPendingArchiveCache();
    if (cached_engine) |existing| {
        existing.deinit();
        cached_engine = null;
    }
    dense_chat.drop();
    minicpm5_chat.drop();
    inkling2_chat.drop();
}

/// Queue a serialized per-chat KV checkpoint. It is consumed by the next compatible Qwen4 request.
export fn tf_vk_chat_queue_cache(path: [*:0]const u8) c_int {
    clearPendingArchiveCache();
    pending_archive_cache = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(path), 0) catch return -1;
    return 1;
}

/// Stream the current live checkpoint to a private file without allocating another KV-sized buffer.
export fn tf_vk_chat_export_cache(path: [*:0]const u8) c_int {
    const eng = cached_engine orelse return 0;
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return -1;
    defer _ = std.c.close(fd);
    const written = labstate.State.writeSnapshot(eng, fd) catch return -1;
    if (written == 0 or std.c.fsync(fd) != 0) return -1;
    return 1;
}

export fn tf_chat_generate(model: [*:0]const u8, prompt: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateEntry(model, prompt[0..len], &.{}, callback, ctx, false);
}

export fn tf_chat_generate_messages(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateMessagesEntry(model, messages, len, callback, ctx, false);
}

export fn tf_vk_chat_generate_messages(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque) c_int {
    return generateMessagesEntry(model, messages, len, callback, ctx, true);
}

extern fn lf_read_bytes() i64;
threadlocal var decode_trial: ?u8 = null;
threadlocal var think_budget: i32 = 0;
threadlocal var raw_forward: bool = false;
threadlocal var lab_choice: bool = false;
threadlocal var lab_cut: i32 = 0;
threadlocal var lab_gpu: bool = false;
threadlocal var lab_pf: usize = 2;
extern fn lf_mode(plain: c_int) void;
threadlocal var lab_hot: usize = 0;
threadlocal var lab_ahead: usize = 0;
threadlocal var trial_io: u8 = 0;
threadlocal var verify_route: bool = false;
threadlocal var lab_unique: bool = false;
threadlocal var lab_probe: bool = false;
threadlocal var hidden_probe: u8 = 0;
threadlocal var hidden_case: u8 = 0;
threadlocal var lab_variant: u8 = 0;
threadlocal var lab_threshold: usize = 0;
threadlocal var lab_plain: bool = false;
threadlocal var lab_decay: u64 = 98;
threadlocal var lab_agree: bool = false;
threadlocal var lab_short: bool = false;
threadlocal var lab_tools: bool = false;
extern fn tf_lab_vk_bytes(ctx: *anyopaque) u64;
extern fn tf_lab_hmx_bytes() u64;
fn generateMessagesEntry(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque, silent_on_vk_fail: bool) c_int {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    lab_choice = std.mem.startsWith(u8, messages[0..len], "[{\"lab_choice\":true,");
    defer lab_choice = false;
    defer raw_forward = false;
    defer think_budget = 0;
    const marker = "[{\"lab_decode\":";
    defer decode_trial = null;
    if (std.mem.startsWith(u8, messages[0..len], marker)) {
        const tail = messages[marker.len..len];
        const end = std.mem.indexOfScalar(u8,tail,',') orelse return 1;
        if (end == 0 or end > 2) return 1;
        for (tail[0..end]) |ch| if (ch < '0' or ch > '9') return 1;
        const mode = std.fmt.parseInt(u8,tail[0..end],10) catch return 1;
        if (mode > 19) return 1;
        decode_trial = mode;
    }
    lab_tools = std.mem.indexOf(u8, messages[0..len], "\"lab_tools\"") != null;
    defer lab_tools = false;
    if (lab_choice) {
        const data = std.json.parseFromSlice(std.json.Value, a, messages[0..len], .{}) catch return 1;
        defer data.deinit();
        const obj = data.value.array.items[0].object;
        const forward = obj.get("calloForward") orelse std.json.Value{ .bool = false };
        raw_forward = forward == .bool and forward.bool;
        const budget = obj.get("calloBudget") orelse std.json.Value{ .integer = 0 };
        if (budget != .integer or budget.integer < -1 or budget.integer > 32) return 1;
        if (raw_forward) think_budget = @intCast(budget.integer);
        const cut = obj.get("cut") orelse std.json.Value{ .integer = 0 };
        if (cut != .integer or cut.integer < -240 or cut.integer > 240) return 1;
        lab_cut = @intCast(cut.integer);
        const gpu = obj.get("gpu") orelse std.json.Value{ .bool = false };
        lab_gpu = gpu == .bool and gpu.bool;
        const pf = obj.get("pf") orelse std.json.Value{ .integer = 2 };
        const decay = obj.get("decay") orelse std.json.Value{ .integer = 98 };
        const hot = obj.get("hot") orelse std.json.Value{ .integer = 0 };
        const ahead = obj.get("ahead") orelse std.json.Value{ .integer = 0 };
        const variant = obj.get("variant") orelse std.json.Value{ .integer = 0 };
        if (variant != .integer or variant.integer < 0 or variant.integer > 7) return 1;
        lab_variant = @intCast(variant.integer);
        const unique = obj.get("uniqueCredit") orelse std.json.Value{ .bool = false };
        lab_unique = unique == .bool and unique.bool;
        const test_io = obj.get("trialIO") orelse std.json.Value{ .integer = 0 };
        if (test_io != .integer or test_io.integer < 0 or test_io.integer > 7) return 1;
        trial_io = @intCast(test_io.integer);
        const verify = obj.get("verifyRoute") orelse std.json.Value{ .bool = false };
        verify_route = verify == .bool and verify.bool;
        const probe = obj.get("layerProbe") orelse std.json.Value{ .bool = false };
        lab_probe = probe == .bool and probe.bool;
        const hidden = obj.get("hiddenProbe") orelse std.json.Value{ .integer = 0 };
        if (hidden != .integer or hidden.integer < 0 or hidden.integer > 12) return 1;
        hidden_probe = @intCast(hidden.integer);
        const calibration = obj.get("hiddenCase") orelse std.json.Value{ .integer = 0 };
        if (calibration != .integer or calibration.integer < 0 or calibration.integer > 3) return 1;
        hidden_case = @intCast(calibration.integer);
        if (hidden_case != 0 and hidden_probe == 0) return 1;
        const threshold = obj.get("threshold") orelse std.json.Value{ .integer = 0 };
        const plain = obj.get("plain") orelse std.json.Value{ .bool = false };
        if(hot!=.integer or hot.integer<0 or hot.integer>25 or ahead!=.integer or ahead.integer<0 or ahead.integer>8 or threshold!=.integer or threshold.integer<0 or threshold.integer>240) return 1;
        lab_hot=@intCast(hot.integer);
        lab_ahead=@intCast(ahead.integer);
        lab_threshold=@intCast(threshold.integer);
        lab_plain=plain==.bool and plain.bool;
        const agree = obj.get("agree") orelse std.json.Value{ .bool = false };
        if (pf != .integer or pf.integer < 0 or pf.integer > 4 or decay != .integer or decay.integer < 50 or decay.integer > 99) return 1;
        lab_pf = @intCast(pf.integer);
        lab_decay = @intCast(decay.integer);
        lab_agree = agree == .bool and agree.bool;
        const short = obj.get("short_hmx") orelse std.json.Value{ .bool = false };
        lab_short = short == .bool and short.bool;
    }
    var prompt = chat_prompt.renderMode(a, threaded.io(), std.mem.span(model), messages[0..len], think_budget != 0) catch |err| {
        const name = @errorName(err);
        std.debug.print("VK_CHAT_TEMPLATE_ERROR {s}\n", .{name});
        if (!silent_on_vk_fail) callback(ctx, name.ptr, name.len);
        return 1;
    };
    defer prompt.deinit(a);
    return generateEntry(model, prompt.s, prompt.spans, callback, ctx, silent_on_vk_fail);
}

fn generateEntry(model: [*:0]const u8, prompt: []const u8, spans: []const template.Span, callback: Callback, ctx: ?*anyopaque, silent_on_vk_fail: bool) c_int {
    const tls: *volatile u8 = &tls_anchor;
    tls.* = 1;
    if (!armed) stopped.store(false, .release);
    armed = false;
    defer handoff.layer.store(0, .release);
    if (stopped.load(.acquire)) return 0;
    run(std.mem.span(model), prompt, spans, callback, ctx) catch |err| {
        const name = @errorName(err);
        if (err == error.Cancelled) {
            if (!lab_choice) if (cached_engine) |eng| {
                eng.reset();
            };
            return 0;
        }
        std.debug.print("VK_CHAT_ERROR {s}\n", .{name});
        if (cached_engine) |existing| {
            if (err == error.HmxGemmFailed or err == error.VkSubmitFailed or err == error.VkBeginFailed) {
                existing.deinit();
                cached_engine = null;
            } else if (!lab_choice) {
                existing.stepped_len = 0;
                existing.reset();
            }
        }
        dense_chat.drop();
        minicpm5_chat.drop();
        inkling2_chat.drop();
        if (!lab_choice and silent_on_vk_fail and (err == error.VkOpenFailed or err == error.VkAllocFailed)) return -2;
        callback(ctx, name.ptr, name.len);
        return 1;
    };
    return 0;
}

// The owning thread services one fast readout after a whole prefill chunk or
// verified MTP step. The draft, next token and output cursor stay on this stack.
fn serveDecision(eng: *engine_mod.VkQwen4Engine, io: std.Io, model: []const u8, phase: u8) !bool {
    if (stopped.load(.acquire)) return false;
    const wire = handoff.take() orelse return false;
    handoff.window(false); // No second preemption can starve this owner.
    const start = nowNs();
    var buf: [16384]u8 = undefined;
    const result = inlineScore(eng, io, model, wire, buf[1..]) catch |err| {
        handoff.complete("");
        if (std.c.getenv("TF_VK_PROFILE") != null) std.debug.print("LAB_YIELD error={s}\n", .{@errorName(err)});
        if (err == error.VkSubmitFailed or err == error.HmxGemmFailed or err == error.VkBeginFailed) return err;
        return true;
    };
    buf[0] = phase;
    handoff.complete(buf[0 .. result.len + 1]);
    if (std.c.getenv("TF_VK_PROFILE") != null)
        std.debug.print("LAB_YIELD phase={c} pos={d} mtp={d} bytes={d} ns={d}\n", .{phase,eng.pos,eng.mtp_pos,eng.temp_checkpoint,nowNs()-start});
    return true;
}
fn inlineScore(eng: *engine_mod.VkQwen4Engine, io: std.Io, model: []const u8, wire: []const u8, buf: []u8) ![]const u8 {
    const a = std.heap.c_allocator;
    var prompt = try chat_prompt.renderMode(a, io, model, wire, false);
    defer prompt.deinit(a);
    const tokenizer = eng.lab_tokenizer.?;
    const ids = try tokenizer.encodeMasked(a, prompt.s, prompt.spans);
    defer a.free(ids);
    if (ids.len <= 59 or ids.len > 240) return error.InvalidDecisionLength;
    const saved = .{eng.beta_arm,eng.beta_stats,eng.ec.decode_stats,eng.ec.gate,eng.ec.evict_lfu,eng.pf_max,eng.lab_short,eng.lab_direct};
    eng.beta_arm = 0;
    eng.beta_stats = null;
    eng.ec.decode_stats = null;
    eng.ec.gate = 0;
    eng.ec.evict_lfu = true;
    eng.pf_max = 2;
    eng.lab_short = ids.len-59 >= 14;
    eng.interrupting = true;
    const State = @import("labstate.zig").State;
    std.mem.swap(State, &eng.lab_question, &eng.lab_prefix);
    defer {
        std.mem.swap(State, &eng.lab_question, &eng.lab_prefix);
        eng.interrupting = false;
        eng.beta_arm = saved[0];
        eng.beta_stats = saved[1];
        eng.ec.decode_stats = saved[2];
        eng.ec.gate = saved[3];
        eng.ec.evict_lfu = saved[4];
        eng.pf_max = saved[5];
        eng.lab_short = saved[6];
        eng.lab_direct = saved[7];
    }
    return @import("labdecision.zig").evaluate(eng, ids, 59, 1, !eng.lab_short, tokenizer.specialTokenId("<|im_end|>"), tokenizer.specialTokenId("<|endoftext|>"), &handoff.child, true, 0, buf);
}

fn run(model: []const u8, prompt: []const u8, spans: []const template.Span, callback: Callback, ctx: ?*anyopaque) !void {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    // Small dense checkpoints (Llama architecture such as MiniCPM5-2B, LFM3) run on their own engine; only one
    // engine holds GPU memory at a time.
    if (dense_chat.isDenseModel(a, io, model)) {
        if (cached_engine) |existing| {
            existing.deinit();
            cached_engine = null;
        }
        minicpm5_chat.drop();
        inkling2_chat.drop();
        return dense_chat.run(a, io, model, prompt, spans, callback, ctx, stopped);
    }
    dense_chat.drop();

    if (minicpm5_chat.isMiniCpm5Model(a, io, model)) {
        if (cached_engine) |existing| {
            existing.deinit();
            cached_engine = null;
        }
        inkling2_chat.drop();
        return minicpm5_chat.run(a, io, model, prompt, spans, callback, ctx, stopped);
    }
    minicpm5_chat.drop();

    if (inkling2_chat.isInkling2Model(a, io, model)) {
        if (cached_engine) |existing| {
            existing.deinit();
            cached_engine = null;
        }
        return inkling2_chat.run(a, io, model, prompt, spans, callback, ctx, stopped);
    }
    inkling2_chat.drop();

    const want_max_ctx: u32 = blk: {
        if (std.c.getenv("TF_VK_MAX_CTX")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 65536;
            break :blk @max(@as(u32, 256), @min(@as(u32, 65536), parsed));
        }
        break :blk 65536;
    };
    const want_exp_bits: u8 = engine_mod.envExpBits();
    const want_hmx: bool = engine_mod.envHmxPrefill();
    const want_chunk: u32 = engine_mod.envPrefillChunk();
    const want_cache_mb: ?usize = engine_mod.envCacheMb();
    const t_load0 = nowNs();
    const eng = blk: {
        if (cached_engine) |existing| {
            if (std.mem.eql(u8, existing.model_dir, model) and
                existing.MAX_CTX == want_max_ctx and
                existing.ec.exp_bits == want_exp_bits and
                existing.want_hmx_prefill == want_hmx and
                existing.want_prefill_chunk == want_chunk and
                existing.want_cache_mb == want_cache_mb)
            {
                break :blk existing;
            }
            existing.deinit();
            cached_engine = null;
        }
        const created = try engine_mod.VkQwen4Engine.open(a, io, model, want_max_ctx);
        cached_engine = created;
        break :blk created;
    };
    const t_loaded = nowNs();
    const shared_policy = if (std.c.getenv("TF_LF_SHARED")) |z| std.mem.span(z) else "on";
    const pool = &eng.shared_chat;
    pool.configure(eng.want_cache_mb, std.mem.eql(u8, shared_policy, "single"));
    eng.temp_checkpoint = 0;
    var restore_ns: u64 = 0;
    var save_ns: u64 = 0;
    var source: []const u8 = if (lab_choice) "decision" else "miss";
    defer if (std.c.getenv("TF_VK_PROFILE") != null) {
        std.debug.print("LAB_POOL source={s} entries={d} bytes={d} cap={d} decisions={d} temporary={d} evictions={d} save_ns={d} restore_ns={d}\n", .{ source, pool.count, pool.bytes, pool.budget, eng.lab_prefix.data.len + eng.lab_question.data.len, eng.temp_checkpoint, pool.evictions, save_ns, restore_ns });
    };

    if (std.c.getenv("TF_VK_PROFILE") != null) {
        const ec = &eng.ec;
        const expert_bytes = ec.b_w0.len + ec.b_w1.len + ec.b_s.len + ec.b_gs_gate.len + ec.b_gs_up.len + ec.b_gs_down.len;
        std.debug.print("LAB_ALLOC budgetMiB={d} vkKiB={d} expertSubsetKiB={d} rpcKiB={d} slots={d} prefixReservedKiB={d} traceBytes={d}\n", .{ eng.want_cache_mb orelse 0, tf_lab_vk_bytes(eng.vk) / 1024, expert_bytes / 1024, tf_lab_hmx_bytes() / 1024, ec.slots, (eng.lab_prefix.data.len + eng.lab_question.data.len) / 1024, if (ec.lab_trace != null) @as(usize, @sizeOf(@import("labcache.zig").Trace)) else 0 });
    }
    if (eng.lab_tokenizer == null) eng.lab_tokenizer = try tok.loadTokenizer(io, a, model);
    const tokenizer = &eng.lab_tokenizer.?;
    const ids = try tokenizer.encodeMasked(a, prompt, spans);
    defer a.free(ids);
    const markers: tok.Tokenizer.ChatMarkers = .{
        .tools = lab_tools,
        .prefilled_think = ids.len > 0 and tokenizer.specialTokenId("<think>") == ids[ids.len - 1],
    };
    if (lab_choice) {
        var buf: [16384]u8 = undefined;
        if (think_budget != 0) {
            if ((tokenizer.specialTokenId("</think>") orelse return error.NoThinkTag) != 248069 or
                ids.len == 0 or ids[ids.len - 1] != 248068) return error.InvalidThinkFrame;
            if (think_budget == -1) {
                var out = std.Io.Writer.fixed(&buf);
                try out.writeAll("CALLO");
                for (ids) |id| try out.print(" {d}", .{id});
                try out.print("|{s}", .{prompt});
                callback(ctx, buf[0..].ptr, out.buffered().len);
                return;
            }
        }
        const previous = eng.ec.evict_lfu;
        const previous_pf = eng.pf_max;
        eng.ec.evict_lfu = true;
        eng.pf_max = lab_pf;
        eng.ec.lab_agree = lab_agree;
        eng.ec.lab_decay = lab_decay;
        eng.ec.lab_unique = lab_unique;
        // Full questions and verification share a second exact-token cache.
        // Drop it on leaving the routing suite. Restore ownership on error too.
        if (lab_cut != 59 and lab_cut != 87) eng.lab_question.free();
        // Fast decisions use lab_question. Deliberate decisions use lab_prefix.
        const question = lab_cut == 59 and think_budget == 0;
        const State = @import("labstate.zig").State;
        if (question) std.mem.swap(State, &eng.lab_question, &eng.lab_prefix);
        defer if (question) {
            std.mem.swap(State, &eng.lab_question, &eng.lab_prefix);
        };
        const limit: usize = if (trial_io & 4 == 0) eng.ec.n_bg + 1 else if (lab_threshold <= 14) 4 else 6;
        eng.ec.io_limit.store(limit, .release);
        eng.ec.io_mode = trial_io;
        eng.ec.vectored.store(0,.monotonic);
        eng.ec.retried.store(0,.monotonic);
        defer {
            eng.ec.io_mode = 0;
            eng.ec.io_limit.store(16, .release);
        }
        defer eng.ec.lab_unique = false;
        eng.ec.lab_hot = lab_hot;
        eng.ec.lab_ahead = lab_ahead;
        lf_mode(@intFromBool(lab_plain));
        defer lf_mode(0);
        defer {
            eng.pf_max = previous_pf;
            eng.ec.lab_agree = false;
            eng.ec.lab_decay = 90;
            eng.ec.lab_count = 0;
            eng.ec.lab_hot = 0;
            eng.ec.lab_ahead = 0;
            eng.ec.lab_n = 0;
        }
        defer eng.ec.evict_lfu = previous;
        const suffix = if (lab_cut<0) @as(usize,@abs(lab_cut)) else ids.len -| @as(usize,@intCast(lab_cut));
        const adaptive = lab_threshold != 0;
        eng.lab_short = if(adaptive) suffix>=lab_threshold else lab_short;
        const force_gpu = if(adaptive) suffix<lab_threshold else lab_gpu;
        defer eng.lab_short = false;
        eng.lab_probe = lab_probe and ((suffix == 38 and lab_cut == 58) or ((suffix == 17 or suffix == 15) and lab_cut == 75));
        defer eng.lab_probe = false;
        defer eng.lab_hidden = 0;
        if (hidden_probe != 0) {
            if (!eng.lab_probe or !eng.has_mtp or !eng.hmx_prefill or eng.ck == null or !eng.ck.?.hmx_on or
                eng.D != 2048 or eng.S != 4 or !eng.layers[0].is_linear or eng.layers[0].has_ple or
                (hidden_probe != 1 and lab_variant != 1) or (hidden_probe == 4 and suffix % 2 == 0) or
                (force_gpu and hidden_probe != 1 and hidden_probe != 4)) return error.UnsupportedHiddenProbe;
            const Capture = @import("labhidden.zig").Capture;
            if (eng.lab_capture == null) {
                eng.lab_capture = try eng.a.create(Capture);
                eng.lab_capture.?.* = .{};
            }
            if (hidden_case != 0) {
                // Calibration changes exactly the final real token, never
                // the checkpoint or prompt length. Do not grade these labels.
                const endings = [_]u32{32,16,10000};
                ids[ids.len-1] = endings[hidden_case-1];
            }
            try eng.lab_capture.?.start(hidden_probe, ids);
            eng.lab_hidden = hidden_probe;
        }
        const response = try @import("labdecision.zig").evaluate(eng, ids, lab_cut, lab_variant, force_gpu, tokenizer.specialTokenId("<|im_end|>"), tokenizer.specialTokenId("<|endoftext|>"), stopped, raw_forward, @intCast(think_budget), &buf);
        if (raw_forward) {
            callback(ctx, response.ptr, response.len);
            return;
        }
        const info = try std.fmt.bufPrint(buf[response.len..], " hot={d} protected={d} ahead={d} threshold={d} plain={d} variant={d} direct={d} pad={d} merged={d} overlap={d} asyncLoads={d} replay={d} uniqueCredit={d} ioMode={d} ioCap={d} vectored={d} retried={d} verification={d} questionKiB={d}", .{lab_hot,eng.ec.lab_count,lab_ahead,lab_threshold,@intFromBool(lab_plain),lab_variant,@intFromBool(eng.lab_direct),eng.lab_pad,eng.lab_saved,eng.lab_overlap,eng.lab_async_loads,@intFromBool(eng.lab_replay),@intFromBool(eng.ec.lab_unique),trial_io,limit,eng.ec.vectored.load(.acquire),eng.ec.retried.load(.acquire),@intFromBool(verify_route),(if (question) eng.lab_prefix.data.len else eng.lab_question.data.len) / 1024});
        callback(ctx, response.ptr, response.len+info.len);
        return;
    }
    // The prefix owns a detached checkpoint. Keep checkpoints across chat turns.
    // State.matches checks the exact token sequence before any restoration.
    // Engine replacement/reset frees it. Release the per-call trace here.
    if (eng.ec.lab_trace) |t| {
        eng.a.destroy(t);
        eng.ec.lab_trace = null;
    }
    const prompt_cap: usize = @as(usize, want_max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;

    const max_tokens_req: usize = if (std.c.getenv("TF_VK_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else if (std.c.getenv("TF_CPU_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        256;
    if (max_tokens_req == 0 or max_tokens_req > 16384) return error.InvalidSteps;
    const ctx_room: usize = if (@as(usize, want_max_ctx) > ids.len + 2) @as(usize, want_max_ctx) - ids.len - 2 else 1;
    // Keep prefill and MTP allocation identical. Arm 4 suppresses only drafting
    // and uses the engine's existing single-token step on the paired pipeline.
    const draft = decode_trial != 4;
    if (decode_trial != null and !eng.has_mtp) return error.MissingMtp;
    defer if (!draft) { eng.reset(); };
    const max_tokens: usize = @min(max_tokens_req, ctx_room);

    // Multi-turn KV/GDN prefix reuse: if the new prompt extends the exact stepped token history,
    // skip reset() and only prefill the new suffix tokens!
    var prefill_start: usize = 0;
    if (decode_trial == null and pending_archive_cache != null) {
        const path = pending_archive_cache.?;
        defer std.heap.c_allocator.free(path);
        pending_archive_cache = null;
        var restored = false;
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd >= 0) {
            const bytes = labstate.State.readSnapshot(eng, fd) catch 0;
            _ = std.c.close(fd);
            const n: usize = eng.stepped_len;
            if (bytes > 0 and n > 0 and n < ids.len and n <= eng.stepped_ids.len and
                std.mem.eql(u32, ids[0..n], eng.stepped_ids[0..n]) and (!eng.has_mtp or eng.mtp_pos + 1 == eng.stepped_len)) {
                prefill_start = n;
                source = "archive";
                restored = true;
                if (eng.has_mtp) try eng.mtpAbsorbSaved(ids[prefill_start]);
            }
        }
        if (!restored) eng.reset();
    }
    // MTP absorbs the first token beyond a chunk. Include it in the key.
    const split = decode_trial == null and eng.has_mtp and eng.mtp != null and
        eng.prefillChunkTokens() > 0 and ids.len >= 272 and !std.mem.eql(u8, shared_policy, "off");
    const cut_chat: usize = if (split) @min(1024, (ids.len - 16) / 64 * 64) else 0;
    const prev_len: usize = eng.stepped_len;
    const disable_reuse = blk: {
        if (std.c.getenv("TF_VK_DISABLE_PREFIX_REUSE")) |v| break :blk std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1';
        break :blk false;
    };
    if (prefill_start > 0) {
        // The compatible imported checkpoint already restored this exact prompt prefix.
    } else if (decode_trial == null and !disable_reuse and prev_len > 0 and ids.len > prev_len and std.mem.eql(u32, ids[0..prev_len], eng.stepped_ids[0..prev_len]) and (!eng.has_mtp or eng.mtp_pos + 1 == prev_len)) {
        source = "live";
        prefill_start = prev_len;
        if (eng.has_mtp) {
            try eng.mtpAbsorbSaved(ids[prefill_start]);
        }
    } else {
        const start = nowNs();
        const saved = if (split and !disable_reuse and !std.mem.eql(u8, shared_policy, "seed")) pool.lookup(ids) else null;
        if (saved) |snapshot| {
            snapshot.restore(eng);
            restore_ns = nowNs() - start;
            source = "shared";
            prefill_start = snapshot.len;
        } else {
            eng.reset();
        }
    }

    const eos_im_end = tokenizer.specialTokenId("<|im_end|>");
    const eos_eot = tokenizer.specialTokenId("<|endoftext|>");
    const isEos = struct {
        fn check(t: u32, e1: ?u32, e2: ?u32) bool {
            if (e1) |v| if (t == v) return true;
            if (e2) |v| if (t == v) return true;
            return false;
        }
    }.check;

    // Optional teacher-forced prefill+decode quality gate: prefill first 128 ids via prefillChunk,
    // then step remaining ids[128..] with want_logits=true and write BF16 logits to TF_VK_TEACHER_LOGITS_OUT.
    if (std.c.getenv("TF_VK_TEACHER_IDS")) |ep_t| {
        if (std.c.getenv("TF_VK_TEACHER_LOGITS_OUT")) |ep_out| {
            var tids: [256]u32 = undefined;
            var tlen: usize = 0;
            var tit = std.mem.splitScalar(u8, std.mem.span(ep_t), ',');
            while (tit.next()) |tok_s| {
                const tr = std.mem.trim(u8, tok_s, " \t\r\n");
                if (tr.len == 0) continue;
                if (tlen < tids.len) {
                    tids[tlen] = std.fmt.parseInt(u32, tr, 10) catch 0;
                    tlen += 1;
                }
            }
            if (tlen >= 130) {
                const pf_n: usize = 128;
                try eng.prefillChunk(tids[0..pf_n], tids[pf_n]);
                const out_path = std.mem.span(ep_out);
                const fd = std.c.open(out_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                if (fd < 0) return error.TeacherOutOpenFailed;
                defer _ = std.c.close(fd);
                var i: usize = pf_n;
                while (i + 1 < tlen) : (i += 2) {
                    _ = try eng.stepPair(tids[i], tids[i + 1], true, true);
                    const bytes = std.mem.sliceAsBytes(eng.b_logits.asU16()[0 .. 2 * eng.VOCAB]);
                    var off: usize = 0;
                    while (off < bytes.len) {
                        const nw = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
                        if (nw <= 0) return error.TeacherOutWriteFailed;
                        off += @intCast(nw);
                    }
                }
                std.debug.print("VK_TEACHER_GATE_DONE prefill={d} eval={d} hmx={d}\n", .{ pf_n, tlen - pf_n, @intFromBool(eng.hmx_prefill) });
                return;
            }
        }
    }

    // Prefill new prompt tokens (2 per pass when MTP is active; skipping lm_head until final token!).
    var next_tok: u32 = 0;
    var last_stream_idx: u32 = 0;
    var draft_tok: u32 = 0;
    var has_draft = false;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const do_sha: bool = blk: {
        if (std.c.getenv("TF_VK_LOGITS_SHA")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };

    // Layer-major chunks (TF_VK_PREFILL_CHUNK) cover every prompt token except the final step, which
    // still goes through stepPair/step below for its logits; the chunk leaves the same state behind.
    const allow_yield = decode_trial == null and eng.has_mtp and eng.mtp != null and eng.hmx_prefill;
    var served = false;
    handoff.window(allow_yield);
    defer handoff.window(false);
    const loads_pre = eng.ec.loads;
    var chunked_tokens: usize = 0;
    // Bound latency when another client can arrive. Keep allocation and engine
    // identity unchanged and use identical slices for both interruption arms.
    const interactive = if (std.c.getenv("TF_LF_SLICE")) |v| v[0] == '1' else false;
    const chunk_max: usize = if (interactive and allow_yield) @min(128,eng.prefillChunkTokens()) else eng.prefillChunkTokens();
    var ck_i: usize = prefill_start;
    if (chunk_max > 0 and ids.len > prefill_start) {
        const n_new = ids.len - prefill_start;
        const body = if (eng.has_mtp) 2 * ((n_new - 1) / 2) else n_new - 1;
        const body_end = prefill_start + body;
        while (ck_i < body_end) {
            if (stopped.load(.acquire)) return error.Cancelled;
            const seed = prefill_start == 0 and cut_chat > ck_i and !disable_reuse;
            const n = @min(chunk_max, (if (seed) cut_chat else body_end) - ck_i);
            try eng.prefillChunk(ids[ck_i .. ck_i + n], ids[ck_i + n]);
            ck_i += n;
            if (stopped.load(.acquire)) return error.Cancelled;
            if (allow_yield and !served) served = try serveDecision(eng,io,model,'P');
            if (seed and ck_i == cut_chat and eng.pos == ck_i and eng.mtp_pos == ck_i and eng.stepped_len == ck_i) {
                const started = nowNs();
                source = if (pool.insert(eng, ids) catch false) "saved" else "skipped";
                save_ns = nowNs() - started;
            }
        }
        chunked_tokens = body;
    }

    if (eng.has_mtp) {
        var i: usize = ck_i;
        while (i < ids.len) {
            if (stopped.load(.acquire)) return error.Cancelled;
            if (i + 1 < ids.len) {
                const is_last = (i + 2 == ids.len);
                const pr = try eng.stepPair(ids[i], ids[i + 1], true, is_last);
                try eng.mtpAbsorb(0, ids[i + 1]);
                if (is_last) {
                    next_tok = pr.id1;
                    last_stream_idx = 1;
                    if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[eng.VOCAB .. 2 * eng.VOCAB]));
                } else {
                    try eng.mtpAbsorb(1, ids[i + 2]);
                }
                i += 2;
            } else {
                const pr = try eng.stepPair(ids[i], ids[i], false, true);
                next_tok = pr.id0;
                last_stream_idx = 0;
                if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
                i += 1;
            }
        }
        if (draft and !isEos(next_tok, eos_im_end, eos_eot) and max_tokens > 1) {
            draft_tok = try eng.mtpDraft(last_stream_idx, next_tok);
            has_draft = true;
        } else {
            eng.mtpSaveLastStreams(last_stream_idx);
        }
    } else {
        for (ids[ck_i..], ck_i..) |pid, i| {
            if (stopped.load(.acquire)) return error.Cancelled;
            const is_last = (i + 1 == ids.len);
            next_tok = try eng.step(pid, is_last);
        }
        if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
    }
    const t_prefilled = nowNs();
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(ids.len - prefill_start)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    std.debug.print("VK_CHAT_PROFILE load_ms={d} prefill_tokens={d} prefix_reused={d} prefill_ms={d} prefill_tps={d:.2} mtp={d} prefill_chunk={d} chunked_tokens={d} prefill_expert_loads={d}\n", .{
        (t_loaded - t_load0) / 1_000_000,
        ids.len - prefill_start,
        prefill_start,
        prefill_ms,
        prefill_tps,
        @intFromBool(eng.has_mtp),
        chunk_max,
        chunked_tokens,
        eng.ec.loads - loads_pre,
    });

    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(a);

    var t_first: u64 = 0;
    var t_last: u64 = 0;
    var tok_ns: [2049]u64 = undefined;
    var n_tok_ns: usize = 0;
    const acc0 = eng.mtp_accepted;
    const rej0 = eng.mtp_rejected;

    var stats: @import("labdecode.zig").Stats = .{};
    const pf0 = eng.pf_max;
    const lfu0 = eng.ec.evict_lfu;
    const hits0 = eng.ec.hits;
    const misses0 = eng.ec.misses;
    const loads0 = eng.ec.loads;
    var census: @import("lab17.zig").Census = undefined;
    const compatible = eng.has_mtp and eng.D == 2048 and eng.TK == 8 and eng.S == 4 and eng.NE == 256 and eng.mc.layers == 40;
    var policy = decode_trial;
    if (policy == null and compatible) {
        if (std.c.getenv("TF_LF_BETA")) |v| policy = @import("lab18.zig").chatPolicy(std.mem.span(v));
    }
    var beta_stats: @import("lab18.zig").Stats = .{};
    if (policy) |arm| {
        if (arm >= 14) {
            if (!compatible) return error.UnsupportedBeta;
            eng.beta_arm = arm;
            beta_stats.measure = decode_trial != null;
            if (beta_stats.measure or arm == 16 or arm == 18) eng.beta_stats = &beta_stats;
        }
        if (arm == 12 or arm == 13) {
            if (eng.ck == null or eng.ck.?.max_units < 3 or eng.ck.?.unit_tok != 2 or
                eng.D != 2048 or eng.S != 4 or eng.mc.layers != 40) return error.UnsupportedStreamCensus;
            census = .{};
            eng.census = &census;
        }
        eng.skip_equal = arm == 10 or arm == 11 or arm == 13;
        const depths = [_]usize{2,0,1,4,2,2,4,4,4,4,4,4,4,4};
        eng.pf_max = if (arm >= 14) 4 else depths[arm];
        eng.ec.evict_lfu = arm != 5;
        eng.ec.gate = if (arm == 9 or arm == 11) 4 else if (arm >= 8) 3 else if (arm >= 6) arm-5 else 0;
        stats.learning = arm >= 8;
        eng.ec.decode_stats = &stats;
    }
    defer {
        eng.pf_max = pf0;
        eng.ec.evict_lfu = lfu0;
        eng.ec.gate = 0;
        eng.ec.decode_stats = null;
        eng.census = null;
        eng.beta_stats = null;
        eng.beta_arm = 0;
        eng.skip_equal = false;
    }
    const io0 = if (decode_trial != null) lf_read_bytes() else -1;
    if (eng.has_mtp and draft) {
        while (generated.items.len < max_tokens) {
            handoff.layer.store(100,.release);
            if (allow_yield and !served) served = try serveDecision(eng,io,model,'D');
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text0 = try tokenizer.decodeForChat(a, generated.items, true, markers);
            defer a.free(text0);
            callback(ctx, text0.ptr, text0.len);
            t_last = nowNs();
            if (stopped.load(.acquire)) { eng.stepped_len = 0; break; }
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            if (generated.items.len >= max_tokens) break;
            if (eng.pos + 2 >= eng.MAX_CTX) break;

            const can_spec = has_draft and !isEos(draft_tok, eos_im_end, eos_eot) and (generated.items.len + 1 < max_tokens);
            const pr = if (can_spec)
                try eng.stepPair(next_tok, draft_tok, null, true)
            else
                try eng.stepPair(next_tok, next_tok, false, true);

            const logits_all = eng.b_logits.asU16();
            if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[0..eng.VOCAB]));

            if (pr.accepted) {
                // draft_tok == pr.id0 (already verified non-EOS and within max_tokens!)
                try generated.append(a, pr.id0);
                const text1 = try tokenizer.decodeForChat(a, generated.items, true, markers);
                defer a.free(text1);
                callback(ctx, text1.ptr, text1.len);
                t_last = nowNs();
                if (stopped.load(.acquire)) { eng.stepped_len = 0; break; }
                if (n_tok_ns < tok_ns.len) {
                    tok_ns[n_tok_ns] = t_last;
                    n_tok_ns += 1;
                }
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[eng.VOCAB .. 2 * eng.VOCAB]));
                next_tok = pr.id1;
                try eng.mtpAbsorb(0, pr.id0);
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpDraft(1, next_tok);
                    has_draft = true;
                } else {
                    eng.mtpSaveLastStreams(1);
                    has_draft = false;
                }
            } else {
                next_tok = pr.id0;
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    draft_tok = try eng.mtpDraft(0, next_tok);
                    has_draft = true;
                } else {
                    eng.mtpSaveLastStreams(0);
                    has_draft = false;
                }
            }
        }
    } else {
        for (0..max_tokens) |step_idx| {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text = try tokenizer.decodeForChat(a, generated.items, true, markers);
            defer a.free(text);
            callback(ctx, text.ptr, text.len);
            t_last = nowNs();
            if (stopped.load(.acquire)) { eng.stepped_len = 0; break; }
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            if (step_idx + 1 == max_tokens) break;
            if (eng.pos + 1 >= eng.MAX_CTX) break;
            next_tok = try eng.step(next_tok, true);
            if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
        }
    }
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    if (std.c.getenv("TF_VK_PRINT_IDS")) |ep| {
        if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') std.debug.print("VK_CHAT_IDS {any}\n", .{generated.items});
    }
    const gen_n = generated.items.len;
    const dec_ms = if (t_last > t_first) (t_last - t_first) / 1_000_000 else 0;
    const dec_tps: f64 = if (gen_n > 1 and dec_ms > 0) @as(f64, @floatFromInt(gen_n - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0.0;
    const t_acc = eng.mtp_accepted - acc0;
    const t_rej = eng.mtp_rejected - rej0;
    if (decode_trial) |arm| {
        const io1 = lf_read_bytes();
        if (eng.census) |profile| profile.report();
        const bytes: i64 = if (io0 >= 0 and io1 >= io0) io1-io0 else -1;
        std.debug.print("LAB_DECODE arm={d} gate={d} layers={d} limited={d} skipped={d} probes={d} pf={d} draft={d} lru={d} hits={d} misses={d} loads={d} issued={d} used={d} evicted={d} pending={d} readBytes={d} accepted={d} rejected={d} outputHash={x} reordered={d} skipEqual={d} lanes={d} kept={d} swaps={d} routeHash={x}\n", .{
            arm,eng.ec.gate,stats.layers,stats.limited,stats.skipped,stats.probes,eng.pf_max,@intFromBool(draft),@intFromBool(!eng.ec.evict_lfu),
            eng.ec.hits-hits0,eng.ec.misses-misses0,eng.ec.loads-loads0,
            stats.issued,stats.consumed,stats.discarded,stats.pending.count(),bytes,t_acc,t_rej,
            std.hash.Wyhash.hash(0,std.mem.sliceAsBytes(generated.items)),stats.reordered,@intFromBool(eng.skip_equal),
            beta_stats.lanes,beta_stats.kept,beta_stats.swaps,beta_stats.route,
        });
    }
    if (n_tok_ns >= 512) {
        const dt_first = @as(f64, @floatFromInt(tok_ns[255] -| tok_ns[0])) / 1e9;
        const dt_last = @as(f64, @floatFromInt(tok_ns[n_tok_ns - 1] -| tok_ns[n_tok_ns - 256])) / 1e9;
        const f256_tps = if (dt_first > 0) 255.0 / dt_first else 0.0;
        const l256_tps = if (dt_last > 0) 255.0 / dt_last else 0.0;
        std.debug.print("VK_CHAT_WINDOW first256_tps={d:.2} last256_tps={d:.2} n={d}\n", .{ f256_tps, l256_tps, n_tok_ns });
    }
    std.debug.print("VK_CHAT_DONE generated={d} decode_ms={d} ({d:.2} tok/s) mtp_acc={d}/{d} hits={d} misses={d} logits_sha={x}\n", .{
        gen_n, dec_ms, dec_tps, t_acc, t_acc + t_rej, eng.ec.hits, eng.ec.misses, digest[0..8],
    });
}
