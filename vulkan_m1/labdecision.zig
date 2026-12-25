const std = @import("std");
const Engine = @import("vk_engine.zig").VkQwen4Engine;
const State = @import("labstate.zig").State;
const row = @import("labrow.zig");
extern fn ATrace_beginSection(name: [*:0]const u8) void;
extern fn ATrace_endSection() void;
extern fn lf_keys(data: [*]const u16, count: u32) void;
extern fn lab_gpu_ns() u64;
extern fn lab_rpc_ns() u64;
const Stop = std.atomic.Value(bool);
fn ns() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

// Prefix and tail use the same position-aware decode path. No draft head is
// needed to classify, and no MTP KV or saved last stream is written.
const Tail = struct { start: u64 = 0, tokens: usize = 0 };
fn feed(tail: ?*Tail, e: *Engine, ids: []const u32, begin: usize, end: usize, final: bool, stop: *Stop) !u32 {
    var i = begin;
    const unit: usize = if (e.has_mtp) 2 else 1;
    const cap = e.prefillChunkTokens();
    if (tail != null and final and e.lab_variant & 1 != 0 and e.has_mtp) {
        const n = end - begin;
        const padded = n + (n & 1);
        if (padded <= cap and padded <= @import("labstate.zig").limit) {
            if (stop.load(.acquire)) return error.Cancelled;
            var batch: [@import("labstate.zig").limit]u32 = undefined;
            @memcpy(batch[0..n], ids[begin..end]);
            // The last causal lane is unused on odd requests. Never continue from it.
            if (padded > n) {
                batch[n] = batch[n - 1];
                if (e.lab_hidden == 4) {
                    batch[n] = if (batch[n-1] == 0) 1 else 0;
                    std.debug.print("LAB_PAD changed=1 real={d} padded={d}\n", .{n,padded});
                }
            }
            try e.prefillChunk(batch[0..padded], 0);
            tail.?.* = .{ .start = ns(), .tokens = 0 };
            ATrace_beginSection("LF prefill head");
            defer ATrace_endSection();
            try e.projectLastPair(padded / 2);
            e.lab_direct = true;
            e.lab_pad = padded - n;
            return if (padded > n) 0 else 1;
        }
    }
    while (cap >= unit and end - i >= unit + 1) {
        if (stop.load(.acquire)) return error.Cancelled;
        const n = @min(cap, (end - i - 1) / unit * unit);
        try e.prefillChunk(ids[i .. i + n], ids[i + n]);
        i += n;
    }
    if (tail) |t| {
        t.* = .{ .start = ns(), .tokens = end - i };
        ATrace_beginSection("LF final step");
    }
    defer if (tail != null) ATrace_endSection();
    var stream: u32 = 0;
    while (i < end) {
        if (stop.load(.acquire)) return error.Cancelled;
        if (e.has_mtp and i + 1 < end) {
            _ = try e.stepPair(ids[i], ids[i + 1], true, final and i + 2 == end);
            stream = 1;
            i += 2;
        } else {
            _ = try e.step(ids[i], final and i + 1 == end);
            stream = 0;
            i += 1;
        }
    }
    return stream;
}

pub fn evaluate(e: *Engine, ids: []const u32, cut: i32, variant: u8, gpu: bool, eos: ?u32, eot: ?u32, stop: *Stop, raw_forward: bool, budget: usize, buf: []u8) ![]const u8 {
    if (ids.len == 0 or ids.len > @import("labstate.zig").limit or ids.len + 10 >= e.MAX_CTX) return error.InvalidDecisionLength;
    if (budget != 0 and (!raw_forward or budget > 32 or variant != 0 or
        ids.len + budget + 1 > @import("labstate.zig").limit or ids.len + budget + 16 >= e.MAX_CTX))
        return error.InvalidThinkBudget;
    const split: usize = if (cut < 0) ids.len -| @abs(cut) else @intCast(cut);
    if (split >= ids.len) return error.InvalidCut;
    if (e.ec.lab_trace == null) {
        const tcache = try e.a.create(@import("labcache.zig").Trace);
        tcache.init(e.ec.w_stride + e.ec.s_stride + 12);
        e.ec.lab_trace = tcache;
    }
    const trace = e.ec.lab_trace.?;
    trace.begin();
    const gpu_before = lab_gpu_ns();
    const rpc_before = lab_rpc_ns();
    e.ec.lab_record = !raw_forward;
    defer e.ec.lab_record = false;
    const t = ns();
    e.ec.protectHot();
    const old_hits = e.ec.hits;
    const old_miss = e.ec.misses;
    const old_loads = e.ec.loads;
    var chat: State = .{};
    defer chat.free();
    {
        ATrace_beginSection("LF save chat");
        defer ATrace_endSection();
        try chat.save(e);
        e.temp_checkpoint = chat.data.len;
    }
    const t1 = ns();
    var restored = false;
    defer {
        e.decision_only = false;
        e.lab_gpu = false;
        e.lab_variant = 0;
        if (!restored) chat.restore(e);
    }
    e.decision_only = true;
    const hit = e.lab_prefix.matches(ids[0..split]);
    {
        ATrace_beginSection("LF decision prefix");
        defer ATrace_endSection();
        if (hit) {
            e.lab_prefix.restore(e);
        } else {
            e.reset();
            if (split != 0) {
                _ = try feed(null, e, ids, 0, split, false, stop);
                try e.lab_prefix.save(e);
            }
        }
    }
    const t2 = ns();
    const before = e.lab_hmx;
    const fallback = e.lab_fallback;
    e.lab_gpu = gpu;
    e.lab_variant = variant;
    e.lab_direct = false;
    e.lab_replay = false;
    e.lab_pad = 0;
    e.lab_saved = 0;
    e.lab_overlap = 0;
    e.lab_async_loads = 0;
    var tail: Tail = .{};
    var stream = blk: {
        ATrace_beginSection(if (gpu) "LF suffix GPU" else if (e.lab_short) "LF suffix short HMX" else "LF suffix auto");
        defer ATrace_endSection();
        break :blk try feed(&tail, e, ids, split, ids.len, true, stop);
    };
    if (raw_forward) {
        if (stop.load(.acquire)) return error.Cancelled;
        if (budget > 0) {
            // Only an exact, unpadded state can be continued. Return the actual
            // scored prefix so Callo can verify its own readout_prefix against it.
            var prefix: [@import("labstate.zig").limit]u32 = undefined;
            @memcpy(prefix[0..ids.len], ids);
            var sampled: [32]u32 = undefined;
            var count: usize = 0;
            var end = ids.len;
            var reason: []const u8 = "limit";
            while (count < budget) {
                if (stop.load(.acquire)) return error.Cancelled;
                const token = (try row.readRow(e.b_logits.asU16(), e.VOCAB, stream)).top;
                sampled[count] = token;
                count += 1;
                if (token == 248069) {
                    reason = "word";
                    break;
                }
                if (token == eos or token == eot) {
                    reason = "eos";
                    break;
                }
                prefix[end] = token;
                end += 1;
                _ = try e.step(token, true);
                stream = 0;
            }
            if (stop.load(.acquire)) return error.Cancelled;
            prefix[end] = 248069;
            _ = try e.step(248069, true);
            const result = try row.forward(buf, prefix[0 .. end + 1], e.b_logits.asU16(), e.VOCAB, 0, if (hit) split else 0);
            var out = std.Io.Writer.fixed(buf[result.len..]);
            try out.print("|{s}", .{reason});
            for (sampled[0..count]) |token| try out.print(" {d}", .{token});
            return buf[0 .. result.len + out.buffered().len];
        }
        return row.forward(buf, ids, e.b_logits.asU16(), e.VOCAB, stream, if (hit) split else 0);
    }
    const t3 = ns();
    var depth: usize = 0;
    while (!stop.load(.acquire)) {
        const r = blk: {
            ATrace_beginSection("LF read logits");
            defer ATrace_endSection();
            break :blk try row.readRow(e.b_logits.asU16(), e.VOCAB, stream);
        };
        const end = (eos != null and r.top == eos.?) or (eot != null and r.top == eot.?);
        if (e.lab_hidden != 0 or r.mass >= 0.10 or r.top_probability < 0.5 or depth >= 8 or end) {
            const t4 = ns();
            ATrace_beginSection("LF restore chat");
            chat.restore(e);
            ATrace_endSection();
            restored = true;
            const t5 = ns();
            const first = try std.fmt.bufPrint(buf, "LAB {d:.7} {d:.7} {d:.7} mass={d:.7} bounded={d} depth={d} tokens={d} reuse={d} suffix={d} top={d} p={d:.6} hmx={d} fallback={d} gpuForced={d} hits={d} misses={d} loads={d} savedChat={d} stateKiB={d} save_us={d} prefix_us={d} suffix_us={d} read_us={d} restore_us={d} native_us={d} refs={d} sim512={d} sim1024={d} sim2048={d} slots={d}", .{ r.probabilities[0], r.probabilities[1], r.probabilities[2], r.mass, r.bounded, depth, ids.len, if (hit) split else 0, ids.len - split, r.top, r.top_probability, e.lab_hmx -% before, e.lab_fallback -% fallback, @intFromBool(gpu), e.ec.hits - old_hits, e.ec.misses - old_miss, e.ec.loads - old_loads, chat.len, (chat.used + e.lab_prefix.used) / 1024, (t1 - t) / 1000, (t2 - t1) / 1000, (t3 - t2) / 1000, (t4 - t3) / 1000, (t5 - t4) / 1000, (t5 - t) / 1000, trace.refs, trace.models[0].misses, trace.models[1].misses, trace.models[2].misses, e.ec.slots });
            const extra = try std.fmt.bufPrint(buf[first.len..], " prefixUsedKiB={d} prefixReservedKiB={d} tempChatKiB={d} shortHmx={d} lru={d} tailTokens={d} tail_us={d} chunk_us={d}", .{ e.lab_prefix.used / 1024, e.lab_prefix.data.len / 1024, chat.data.len / 1024, @intFromBool(e.lab_short), @intFromBool(!e.ec.evict_lfu), tail.tokens, (t3 - tail.start) / 1000, (tail.start - t2) / 1000 });
            const offset = first.len + extra.len;
            const perf = try std.fmt.bufPrint(buf[offset..], " pf={d} agree={d} decay={d} pfIssued={d} pfUsed={d} pfUnusedNext={d} pf_us={d} fence_us={d} rpc_us={d}", .{e.pf_max,@intFromBool(e.ec.lab_agree),e.ec.lab_decay,trace.issued,trace.used,trace.issued-trace.used,trace.pf_ns/1000,(lab_gpu_ns()-gpu_before)/1000,(lab_rpc_ns()-rpc_before)/1000});
            if(trace.refs>trace.keys.len) return error.TraceOverflow;
            lf_keys(&trace.keys,trace.refs);
            const look = try std.fmt.bufPrint(buf[offset+perf.len..], " aheadIssued={d} aheadUsed={d} ahead_us={d}", .{trace.chunk_sent,trace.chunk_used,trace.chunk_ns/1000});
            return buf[0 .. offset + perf.len + look.len];
        }
        if (depth == 0 and e.lab_pad != 0 and !e.lab_replay) {
            // Restore a real last-token state before any bounded continuation.
            e.lab_replay = true;
            e.lab_variant &= 6;
            if (split == 0) e.reset() else e.lab_prefix.restore(e);
            stream = try feed(null, e, ids, split, ids.len, true, stop);
            continue;
        }
        _ = try e.step(r.top, true);
        stream = 0;
        depth += 1;
    }
    return error.Cancelled;
}
