//! macOS twin of the Inkling 2 Mini iOS test app.
//! Usage:
//!   inkling2-app-check MODEL_DIR [N] [PROMPT_TOKEN_ID]
//!   inkling2-app-check MODEL_DIR chat
const std = @import("std");
const app = @import("app");

fn show(_: ?*anyopaque, bytes: [*]const u8, len: usize) callconv(.c) c_int {
    std.debug.print("{s}", .{bytes[0..len]});
    return 0;
}

fn runChat(dir: [:0]const u8, custom_prompt: ?[]const u8, custom_max: usize) !void {
    var stats: app.Stats = .{};
    const s = app.tf_inkling2_open(dir, 4096, &stats) orelse {
        std.debug.print("open failed: {s}\n", .{std.mem.sliceTo(&stats.error_name, 0)});
        return error.OpenFailed;
    };
    defer app.tf_inkling2_close(s);
    std.debug.print("loaded in {d:.2} s (resident {d:.1} MiB)\n", .{ stats.load_seconds, @as(f64, @floatFromInt(stats.resident_bytes)) / (1024.0 * 1024.0) });
    if (custom_prompt) |q| {
        var ts: app.Stats = .{};
        std.debug.print("TFI2 reply: ", .{});
        const rc = app.tf_inkling2_chat(s, q.ptr, q.len, custom_max, 0, show, null, &ts);
        std.debug.print("\n[rc={d} error={s} prompt={d} prefill={d:.2}s ({d:.1} tok/s) gen={d} decode={d:.2} tok/s ctx={d}]\n", .{
            rc, std.mem.sliceTo(&ts.error_name, 0), ts.prompt_tokens, ts.prefill_seconds, ts.prefill_tokens_per_second, ts.generated, ts.decode_tokens_per_second, ts.context_tokens,
        });
        if (rc != 0) return error.ChatFailed;
        return;
    }
    for ([_][]const u8{ "Say hello in five words.", "Now say the same in Finnish." }, [_]usize{ 48, 32 }) |q, max_new| {
        var ts: app.Stats = .{};
        std.debug.print("\n>>> {s}\n<<< ", .{q});
        const rc = app.tf_inkling2_chat(s, q.ptr, q.len, max_new, 0, show, null, &ts);
        std.debug.print("\n[rc={d} error={s} prompt={d} prefill={d:.2}s ({d:.1} tok/s) gen={d} decode={d:.2} tok/s ctx={d}]\n", .{
            rc,
            std.mem.sliceTo(&ts.error_name, 0),
            ts.prompt_tokens,
            ts.prefill_seconds,
            ts.prefill_tokens_per_second,
            ts.generated,
            ts.decode_tokens_per_second,
            ts.context_tokens,
        });
        if (rc != 0) return error.ChatFailed;
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.Usage;
    const dir: [:0]const u8 = args[1];
    if (args.len > 2 and std.mem.eql(u8, args[2], "chat")) {
        const prompt_arg: ?[]const u8 = if (args.len > 3) args[3] else null;
        const max_arg: usize = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 512;
        return runChat(dir, prompt_arg, max_arg);
    }
    const n = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 32;
    const tok: u32 = if (args.len > 3) try std.fmt.parseInt(u32, args[3], 10) else 9419;
    const out = try init.gpa.alloc(u32, n);
    defer init.gpa.free(out);
    var stats: app.Stats = .{};
    const prompt = [_]u32{tok};
    const rc = app.tf_inkling2_greedy(dir, &prompt, prompt.len, out.ptr, n, 4096, &stats);
    std.debug.print("rc={d} error={s} load_s={d:.2} resident_mb={d:.1} prefill_s={d:.3} decode_tok_s={d:.2} generated={d}\nids=[", .{
        rc,
        std.mem.sliceTo(&stats.error_name, 0),
        stats.load_seconds,
        @as(f64, @floatFromInt(stats.resident_bytes)) / (1024.0 * 1024.0),
        stats.prefill_seconds,
        stats.decode_tokens_per_second,
        stats.generated,
    });
    for (out[0..stats.generated], 0..) |t, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ", ", t });
    std.debug.print("]\n", .{});
    if (rc != 0) return error.GreedyFailed;
}
