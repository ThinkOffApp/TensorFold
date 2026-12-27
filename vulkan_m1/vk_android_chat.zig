const std = @import("std");
const tok = @import("tokenizer");
const template = @import("template");
const engine_mod = @import("vk_engine.zig");
const chat_prompt = @import("chat_prompt.zig");
const dense_chat = @import("vk_dense_chat.zig");
const minicpm5_chat = @import("vk_minicpm5_chat.zig");
const inkling2_chat = @import("vk_inkling2_chat.zig");

threadlocal var tls_anchor: u8 align(64) = 0;
var stopped = std.atomic.Value(bool).init(false);
var cached_engine: ?*engine_mod.VkQwen4Engine = null;
var cached_snap: ?engine_mod.VkQwen4Engine.PrefixSnapshot = null;

fn dropCachedEngine(a: std.mem.Allocator) void {
    if (cached_snap) |*s| {
        s.deinit(a);
        cached_snap = null;
    }
    if (cached_engine) |existing| {
        existing.deinit();
        cached_engine = null;
    }
}

/// Length of the chunk that holds token i when tokens base..end are read `chunk` at a time.
fn chunkLen(i: usize, base: usize, chunk: usize, end: usize) usize {
    const first = i - (i - base) % chunk;
    return @min(chunk, end - first);
}

/// Whether a prompt of n_ids tokens may be cut at `at` for a snapshot without changing its results. On the GPU always.
/// The NPU reads chunks of 16 tokens and more, the GPU shorter ones, and they round differently: if the prompt ends so
/// soon after `at` that its last chunk is a short one, the snapshot would hold tokens from the other side.
fn canCut(eng: *engine_mod.VkQwen4Engine, n_ids: usize, at: usize) bool {
    const chunk: usize = eng.prefillChunkTokens();
    if (!eng.hmx_prefill or !eng.has_mtp or chunk < 16) return true;
    // TF_VK_GDN_4TOK is read at every chunk and rounds differently too.
    if (std.c.getenv("TF_VK_GDN_4TOK")) |v| if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') return false;
    return chunk % 4 == 0 and at % 4 == 0 and chunkLen(at - 1, 0, chunk, 2 * ((n_ids - 1) / 2)) >= 16;
}

const Callback = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) void;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const RenderedPrompt = chat_prompt.RenderedPrompt;
const renderMessages = chat_prompt.renderMessages;

export fn tf_chat_stop() void {
    stopped.store(true, .release);
}

export fn tf_vk_chat_stop() void {
    stopped.store(true, .release);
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

fn generateMessagesEntry(model: [*:0]const u8, messages: [*]const u8, len: usize, callback: Callback, ctx: ?*anyopaque, silent_on_vk_fail: bool) c_int {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    var prompt = renderMessages(a, threaded.io(), std.mem.span(model), messages[0..len]) catch |err| {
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
    stopped.store(false, .release);
    run(std.mem.span(model), prompt, spans, callback, ctx) catch |err| {
        const name = @errorName(err);
        std.debug.print("VK_CHAT_ERROR {s}\n", .{name});
        dropCachedEngine(std.heap.c_allocator);
        dense_chat.drop();
        minicpm5_chat.drop();
        inkling2_chat.drop();
        if (silent_on_vk_fail and (err == error.VkOpenFailed or err == error.VkAllocFailed)) return -2;
        callback(ctx, name.ptr, name.len);
        return 1;
    };
    return 0;
}

fn run(model: []const u8, prompt: []const u8, spans: []const template.Span, callback: Callback, ctx: ?*anyopaque) !void {
    const a = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    // Small dense checkpoints (Llama architecture such as MiniCPM5-2B, LFM3) run on their own engine; only one
    // engine holds GPU memory at a time.
    if (dense_chat.isDenseModel(a, io, model)) {
        dropCachedEngine(a);
        minicpm5_chat.drop();
        inkling2_chat.drop();
        return dense_chat.run(a, io, model, prompt, spans, callback, ctx, &stopped);
    }
    dense_chat.drop();

    if (minicpm5_chat.isMiniCpm5Model(a, io, model)) {
        dropCachedEngine(a);
        inkling2_chat.drop();
        return minicpm5_chat.run(a, io, model, prompt, spans, callback, ctx, &stopped);
    }
    minicpm5_chat.drop();

    if (inkling2_chat.isInkling2Model(a, io, model)) {
        dropCachedEngine(a);
        return inkling2_chat.run(a, io, model, prompt, spans, callback, ctx, &stopped);
    }
    inkling2_chat.drop();

    var tokenizer = try tok.loadTokenizer(io, a, model);
    defer tokenizer.deinit();
    const ids = if (spans.len == 0) try tokenizer.encode(a, prompt) else try tokenizer.encodeMasked(a, prompt, spans);
    defer a.free(ids);
    const want_max_ctx: u32 = blk: {
        if (std.c.getenv("TF_VK_MAX_CTX")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2048;
            break :blk @max(@as(u32, 256), @min(@as(u32, 16384), parsed));
        }
        break :blk 2048;
    };
    const prompt_cap: usize = @as(usize, want_max_ctx) -| 256;
    if (ids.len == 0 or ids.len > prompt_cap) return error.PromptTooLong;

    const max_tokens_req: usize = if (std.c.getenv("TF_VK_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else if (std.c.getenv("TF_CPU_CHAT_MAX_TOKENS")) |v|
        try std.fmt.parseInt(usize, std.mem.span(v), 10)
    else
        256;
    if (max_tokens_req == 0 or max_tokens_req > want_max_ctx) return error.InvalidSteps;
    const ctx_room: usize = if (@as(usize, want_max_ctx) > ids.len + 2) @as(usize, want_max_ctx) - ids.len - 2 else 1;
    const max_tokens: usize = @min(max_tokens_req, ctx_room);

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
            dropCachedEngine(a);
        }
        const created = try engine_mod.VkQwen4Engine.open(a, io, model, want_max_ctx);
        cached_engine = created;
        break :blk created;
    };
    const t_loaded = nowNs();

    const eos_im_end = tokenizer.specialTokenId("<|im_end|>");
    const eos_eot = tokenizer.specialTokenId("<|endoftext|>");

    // Multi-turn KV/GDN prefix reuse + single-slot system-message snapshot cache.
    var prefill_start: usize = 0;
    var snap_status: []const u8 = "off";
    var snap_mb: usize = 0;
    var want_save_snap_at: usize = 0;
    const prev_len: usize = eng.stepped_len;
    const prefix_budget_bytes: usize = engine_mod.envPrefixCacheMb() *| (1024 * 1024);
    const disable_reuse = blk: {
        if (std.c.getenv("TF_VK_DISABLE_PREFIX_REUSE")) |v| break :blk std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1';
        break :blk false;
    };
    // Token pairs with the draft head; the NPU path works in groups of four.
    const unit_tok: usize = if (!eng.has_mtp) 1 else if (eng.hmx_prefill) 4 else 2;
    const sys_end: usize = blk: {
        if (prefix_budget_bytes == 0 or disable_reuse) break :blk 0;
        const im_end = eos_im_end orelse break :blk 0;
        // Qwen4's template emits a leading "<|im_start|>system\nReasoning effort..." block before the
        // caller's own "<|im_start|>system\n..." block. Count consecutive leading system blocks in
        // `prompt` so we snapshot after the last system+tools <|im_end|>, not after the tiny header.
        const sys_hdr = "<|im_start|>system";
        const end_tag = "<|im_end|>";
        var sys_blocks: usize = 0;
        var p_cur: usize = 0;
        while (std.mem.startsWith(u8, prompt[p_cur..], sys_hdr)) {
            const close = std.mem.indexOfPos(u8, prompt, p_cur + sys_hdr.len, end_tag) orelse break;
            sys_blocks += 1;
            p_cur = close + end_tag.len;
            while (p_cur < prompt.len and (prompt[p_cur] == '\n' or prompt[p_cur] == '\r')) p_cur += 1;
        }
        if (sys_blocks == 0) break :blk 0;
        var seen_ends: usize = 0;
        var raw_end: usize = 0;
        for (ids, 0..) |t, idx| {
            if (t == im_end) {
                seen_ends += 1;
                if (seen_ends == sys_blocks) {
                    raw_end = idx + 1;
                    if (raw_end < ids.len) {
                        const next_t = ids[raw_end];
                        if (next_t == 198 or next_t == 271) raw_end += 1;
                    }
                    break;
                }
            }
        }
        const aligned = (raw_end / unit_tok) * unit_tok;
        if (aligned >= 64 and aligned + 1 < ids.len) break :blk aligned;
        break :blk 0;
    };

    // Switched off, or the budget was lowered below what the snapshot takes.
    if (cached_snap) |*old| {
        if (old.total_bytes > prefix_budget_bytes) {
            old.deinit(a);
            cached_snap = null;
        }
    }
    var grid0: usize = 0; // chunks count from here; also after a snapshot, so they end where a cold read's do

    if (!disable_reuse and prev_len > 0 and ids.len > prev_len and std.mem.eql(u32, ids[0..prev_len], eng.stepped_ids[0..prev_len]) and (!eng.has_mtp or eng.mtp_pos + 1 == prev_len)) {
        prefill_start = prev_len;
        grid0 = prev_len;
        snap_status = "live";
        if (eng.has_mtp) {
            try eng.mtpAbsorbSaved(ids[prefill_start]);
        }
    } else if (!disable_reuse and prefix_budget_bytes > 0 and cached_snap != null and cached_snap.?.engine_ptr == eng and ids.len > cached_snap.?.len + 1 and std.mem.eql(u32, ids[0 .. cached_snap.?.len + 1], cached_snap.?.ids) and canCut(eng, ids.len, cached_snap.?.len)) {
        eng.restoreSnapshot(&cached_snap.?);
        prefill_start = cached_snap.?.len;
        snap_mb = cached_snap.?.total_bytes / (1024 * 1024);
        snap_status = "hit";
        // These system messages go on after the saved ones (a tool list, say): save the longer state in its place.
        if (sys_end > prefill_start and canCut(eng, ids.len, sys_end) and eng.snapshotBytes(sys_end) <= prefix_budget_bytes) {
            want_save_snap_at = sys_end;
        }
    } else {
        eng.reset();
        if (sys_end >= 64) {
            if (eng.prefillChunkTokens() == 0) {
                snap_status = "needs_chunk";
            } else if (!canCut(eng, ids.len, sys_end)) {
                snap_status = "npu_rounding";
            } else if (eng.snapshotBytes(sys_end) > prefix_budget_bytes) {
                snap_status = "over_budget"; // the snapshot of another prompt stays
            } else {
                want_save_snap_at = sys_end;
                snap_status = "miss";
            }
        }
    }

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
    var drafts: [3]u32 = .{ 0, 0, 0 };
    var n_drafts: usize = 0;
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const do_sha: bool = blk: {
        if (std.c.getenv("TF_VK_LOGITS_SHA")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };
    // TF_VK_PAIR_TRACE=1: one line per emitted token with where its logits came from (s0/s1 of the pair pass, or
    // the single step) and the gap between the top two logits, to tell near-ties from real differences.
    const do_trace: bool = blk: {
        if (std.c.getenv("TF_VK_PAIR_TRACE")) |ep| break :blk std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1';
        break :blk false;
    };

    // Layer-major chunks (TF_VK_PREFILL_CHUNK) cover every prompt token except the final step, which
    // still goes through stepPair/step below for its logits; the chunk leaves the same state behind.
    const loads_pre = eng.ec.loads;
    var chunked_tokens: usize = 0;
    const chunk_max: usize = eng.prefillChunkTokens();
    var ck_i: usize = prefill_start;
    if (chunk_max > 0 and ids.len > prefill_start) {
        const n_new = ids.len - prefill_start;
        const body = if (eng.has_mtp) 2 * ((n_new - 1) / 2) else n_new - 1;
        const body_end = prefill_start + body;
        while (ck_i < body_end) {
            if (stopped.load(.acquire)) return;
            const whole = chunkLen(ck_i, grid0, chunk_max, body_end);
            var n = @min(chunk_max - (ck_i - grid0) % chunk_max, body_end - ck_i);
            if (want_save_snap_at > ck_i) n = @min(n, want_save_snap_at - ck_i);
            eng.hmx_any_len = whole >= 16;
            try eng.prefillChunk(ids[ck_i .. ck_i + n], ids[ck_i + n]);
            ck_i += n;
            if (ck_i != want_save_snap_at) continue;
            if (eng.hmx_fell_back) {
                snap_status = "npu_rounding"; // read on the GPU: later prompts would differ from ones read on the NPU
                continue;
            }
            if (cached_snap) |*old| {
                old.deinit(a);
                cached_snap = null;
            }
            if (eng.saveSnapshot(a, ids, want_save_snap_at, prefix_budget_bytes)) |maybe_snap| {
                if (maybe_snap) |new_snap| {
                    cached_snap = new_snap;
                    snap_mb = new_snap.total_bytes / (1024 * 1024);
                    snap_status = "saved";
                } else {
                    snap_status = "over_budget";
                }
            } else |_| {
                snap_status = "oom";
            }
        }
        chunked_tokens = body;
    }

    if (eng.has_mtp) {
        var i: usize = ck_i;
        while (i < ids.len) {
            if (stopped.load(.acquire)) return;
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
        if (!isEos(next_tok, eos_im_end, eos_eot) and max_tokens > 1) {
            if (eng.mtp_depth > 1) {
                const base_mp = eng.mtp_pos;
                drafts[0] = try eng.mtpDraft(last_stream_idx, next_tok);
                n_drafts = 1;
                while (n_drafts < eng.mtp_depth and n_drafts + 1 < max_tokens and !isEos(drafts[n_drafts - 1], eos_im_end, eos_eot)) : (n_drafts += 1) {
                    if (eng.mtp_pos >= eng.MAX_CTX) break;
                    drafts[n_drafts] = try eng.mtpDraftSelf(drafts[n_drafts - 1]);
                }
                eng.mtp_pos = base_mp + 1;
            } else {
                draft_tok = try eng.mtpDraft(last_stream_idx, next_tok);
                has_draft = true;
            }
        } else {
            eng.mtpSaveLastStreams(last_stream_idx);
        }
    } else {
        for (ids[ck_i..], ck_i..) |pid, i| {
            if (stopped.load(.acquire)) return;
            const is_last = (i + 1 == ids.len);
            next_tok = try eng.step(pid, is_last);
        }
        if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
    }
    const t_prefilled = nowNs();
    const prefill_ms = (t_prefilled - t_loaded) / 1_000_000;
    const prefill_tps: f64 = if (prefill_ms > 0) @as(f64, @floatFromInt(ids.len - prefill_start)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0.0;
    std.debug.print("VK_CHAT_PROFILE load_ms={d} prefill_tokens={d} prefix_reused={d} prefix_snap={s} prefix_snap_mb={d} prefill_ms={d} prefill_tps={d:.2} mtp={d} prefill_chunk={d} chunked_tokens={d} prefill_expert_loads={d}\n", .{
        (t_loaded - t_load0) / 1_000_000,
        ids.len - prefill_start,
        prefill_start,
        snap_status,
        snap_mb,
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

    if (eng.has_mtp and eng.mtp_depth > 1) {
        while (generated.items.len < max_tokens) {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text0 = try tokenizer.decode(a, generated.items, true);
            defer a.free(text0);
            callback(ctx, text0.ptr, text0.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            if (generated.items.len >= max_tokens) break;
            if (eng.pos + 2 >= eng.MAX_CTX) break;

            var batch: [4]u32 = undefined;
            batch[0] = next_tok;
            var m: usize = 1;
            for (0..n_drafts) |k| {
                if (isEos(drafts[k], eos_im_end, eos_eot)) break;
                if (generated.items.len + m >= max_tokens) break;
                if (eng.pos + m + 1 > eng.MAX_CTX) break;
                batch[m] = drafts[k];
                m += 1;
            }

            if (m >= 2) {
                const pr = try eng.stepMulti(batch[0..m], true);
                const logits_all = eng.b_logits.asU16();
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[0..eng.VOCAB]));

                for (0..pr.n_acc) |k| {
                    try generated.append(a, pr.ids[k]);
                    const text_k = try tokenizer.decode(a, generated.items, true);
                    defer a.free(text_k);
                    callback(ctx, text_k.ptr, text_k.len);
                    t_last = nowNs();
                    if (n_tok_ns < tok_ns.len) {
                        tok_ns[n_tok_ns] = t_last;
                        n_tok_ns += 1;
                    }
                    if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[(k + 1) * eng.VOCAB .. (k + 2) * eng.VOCAB]));
                    try eng.mtpAbsorb(@intCast(k), pr.ids[k]);
                }

                next_tok = pr.ids[pr.n_acc];
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    const base_mp = eng.mtp_pos;
                    drafts[0] = try eng.mtpDraft(pr.n_acc, next_tok);
                    n_drafts = 1;
                    while (n_drafts < eng.mtp_depth and generated.items.len + 1 + n_drafts < max_tokens and !isEos(drafts[n_drafts - 1], eos_im_end, eos_eot)) : (n_drafts += 1) {
                        if (eng.mtp_pos >= eng.MAX_CTX) break;
                        drafts[n_drafts] = try eng.mtpDraftSelf(drafts[n_drafts - 1]);
                    }
                    eng.mtp_pos = base_mp + 1;
                } else {
                    eng.mtpSaveLastStreams(pr.n_acc);
                    n_drafts = 0;
                }
            } else {
                const pr = try eng.stepPair(next_tok, next_tok, false, true);
                const logits_all = eng.b_logits.asU16();
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[0..eng.VOCAB]));
                next_tok = pr.id0;
                if (!isEos(next_tok, eos_im_end, eos_eot) and generated.items.len + 1 < max_tokens) {
                    const base_mp = eng.mtp_pos;
                    drafts[0] = try eng.mtpDraft(0, next_tok);
                    n_drafts = 1;
                    while (n_drafts < eng.mtp_depth and generated.items.len + 1 + n_drafts < max_tokens and !isEos(drafts[n_drafts - 1], eos_im_end, eos_eot)) : (n_drafts += 1) {
                        if (eng.mtp_pos >= eng.MAX_CTX) break;
                        drafts[n_drafts] = try eng.mtpDraftSelf(drafts[n_drafts - 1]);
                    }
                    eng.mtp_pos = base_mp + 1;
                } else {
                    eng.mtpSaveLastStreams(0);
                    n_drafts = 0;
                }
            }
        }
    } else if (eng.has_mtp) {
        while (generated.items.len < max_tokens) {
            if (stopped.load(.acquire)) break;
            if (isEos(next_tok, eos_im_end, eos_eot)) break;

            try generated.append(a, next_tok);
            const text0 = try tokenizer.decode(a, generated.items, true);
            defer a.free(text0);
            callback(ctx, text0.ptr, text0.len);
            t_last = nowNs();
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
            if (do_trace) pairTrace(generated.items.len, "s0", logits_all[0..eng.VOCAB]);

            if (pr.accepted) {
                // draft_tok == pr.id0 (already verified non-EOS and within max_tokens!)
                try generated.append(a, pr.id0);
                const text1 = try tokenizer.decode(a, generated.items, true);
                defer a.free(text1);
                callback(ctx, text1.ptr, text1.len);
                t_last = nowNs();
                if (n_tok_ns < tok_ns.len) {
                    tok_ns[n_tok_ns] = t_last;
                    n_tok_ns += 1;
                }
                if (do_sha) sha.update(std.mem.sliceAsBytes(logits_all[eng.VOCAB .. 2 * eng.VOCAB]));
                if (do_trace) pairTrace(generated.items.len, "s1", logits_all[eng.VOCAB .. 2 * eng.VOCAB]);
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
            const text = try tokenizer.decode(a, generated.items, true);
            defer a.free(text);
            callback(ctx, text.ptr, text.len);
            t_last = nowNs();
            if (t_first == 0) t_first = t_last;
            if (n_tok_ns < tok_ns.len) {
                tok_ns[n_tok_ns] = t_last;
                n_tok_ns += 1;
            }
            if (step_idx + 1 == max_tokens) break;
            if (eng.pos + 1 >= eng.MAX_CTX) break;
            next_tok = try eng.step(next_tok, true);
            if (do_sha) sha.update(std.mem.sliceAsBytes(eng.b_logits.asU16()[0..eng.VOCAB]));
            if (do_trace) pairTrace(step_idx + 1, "single", eng.b_logits.asU16()[0..eng.VOCAB]);
        }
    }
    if (std.c.getenv("TF_VK_PRINT_IDS")) |ep| {
        if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') std.debug.print("VK_CHAT_IDS {any}\n", .{generated.items});
    }
    const gen_n = generated.items.len;
    const dec_ms = if (t_last > t_first) (t_last - t_first) / 1_000_000 else 0;
    const dec_tps: f64 = if (gen_n > 1 and dec_ms > 0) @as(f64, @floatFromInt(gen_n - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0.0;
    const t_acc = eng.mtp_accepted - acc0;
    const t_rej = eng.mtp_rejected - rej0;
    if (n_tok_ns >= 512) {
        const dt_first = @as(f64, @floatFromInt(tok_ns[255] -| tok_ns[0])) / 1e9;
        const dt_last = @as(f64, @floatFromInt(tok_ns[n_tok_ns - 1] -| tok_ns[n_tok_ns - 256])) / 1e9;
        const f256_tps = if (dt_first > 0) 255.0 / dt_first else 0.0;
        const l256_tps = if (dt_last > 0) 255.0 / dt_last else 0.0;
        std.debug.print("VK_CHAT_WINDOW first256_tps={d:.2} last256_tps={d:.2} n={d}\n", .{ f256_tps, l256_tps, n_tok_ns });
    }
    if (do_sha) {
        var digest: [32]u8 = undefined;
        sha.final(&digest);
        std.debug.print("VK_CHAT_DONE generated={d} decode_ms={d} ({d:.2} tok/s) mtp_acc={d}/{d} hits={d} misses={d} logits_sha={x}\n", .{
            gen_n, dec_ms, dec_tps, t_acc, t_acc + t_rej, eng.ec.hits, eng.ec.misses, digest[0..8],
        });
    } else {
        std.debug.print("VK_CHAT_DONE generated={d} decode_ms={d} ({d:.2} tok/s) mtp_acc={d}/{d} hits={d} misses={d} logits_sha=off\n", .{
            gen_n, dec_ms, dec_tps, t_acc, t_acc + t_rej, eng.ec.hits, eng.ec.misses,
        });
    }
}

fn pairTrace(idx: usize, src: []const u8, logits: []const u16) void {
    var b1: f32 = -std.math.inf(f32);
    var b2: f32 = -std.math.inf(f32);
    var top_i: usize = 0;
    var sec_i: usize = 0;
    for (logits, 0..) |h, i| {
        const v: f32 = @bitCast(@as(u32, h) << 16);
        if (v > b1) {
            b2 = b1;
            sec_i = top_i;
            b1 = v;
            top_i = i;
        } else if (v > b2) {
            b2 = v;
            sec_i = i;
        }
    }
    std.debug.print("VK_PAIR_TRACE n={d} src={s} top={d} {d:.4} second={d} {d:.4} gap={d:.4}\n", .{ idx, src, top_i, b1, sec_i, b2, b1 - b2 });
}
