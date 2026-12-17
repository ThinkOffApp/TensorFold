//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
        pub const VisionSpan = struct { at: u32, n: u32, row: u32 };
        pub const Vision = struct {
            rows: B.Buffer,
            spans: []const VisionSpan,
            pos3: []const i32,
            frame_end: u32,
            delta: i32,
            pub fn atPos(v: *const Vision, pos: usize) [3]i32 {
                return if (pos < v.frame_end) v.pos3[pos * 3 ..][0..3].* else @splat(@as(i32, @intCast(pos)) + v.delta);
            }
        };
        const Phase = enum { empty, ready, working, verified, poisoned };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        tokens: []u32,
        window: usize,
        bytes: usize,
        /// Three frames only (or `lean_rows + 2` when `lean_rows > 1`): rows are written collapsed into frame 2 during
        /// unbanked prefill, see admission.Options.lean.
        lean: bool = false,
        lean_rows: usize = 1,
        /// A lean stream decoding with drafted rows (`bank`): with `lean_rows == 1` (depth 1), one or two rows
        /// ping-pong across the three frames with zero copies; with `lean_rows > 1` (depth > 1), rows write into
        /// contiguous frames `2..rows+1` and `keep(k)` copies frame `k+1` back to frame 0.
        banked: bool = false,
        cur: usize = 0,
        row_frames: [2]usize = .{ 2, 2 },
        pos: usize = 0,
        base_pos: usize = 0,
        rows: usize = 0,
        phase: Phase = .empty,
        base_valid: bool = false,
        vision: ?Vision = null,
        recorded: [cfg.max_layers]bool = @splat(false),
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            return openWith(a, backend, c, capacity, window, budget, false);
        }
        pub fn openWith(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64, lean: bool) !Self {
            return openWithRows(a, backend, c, capacity, window, budget, lean, 1);
        }
        pub fn openWithRows(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64, lean: bool, lean_rows: usize) !Self {
            const layout = try layout_.Layout.of(c, capacity);
            const eff_rows = @max(@as(usize, 1), lean_rows);
            const n = try layout.deviceBytes(if (lean) eff_rows else window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, capacity);
            errdefer a.free(tokens);
            return .{ .a = a, .backend = backend, .c = c, .layout = layout, .buffer = try backend.allocate(n), .tokens = tokens, .window = window, .bytes = n, .lean = lean, .lean_rows = eff_rows };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            try s.backend.zero(s.buffer, 0, s.bytes);
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.base_valid = false;
            s.vision = null;
            s.banked = false;
            s.cur = 0;
            s.phase = .ready;
        }
        /// From the next forward on, rows keep a frame each and nothing is copied (see `banked`). Lean streams
        /// between forwards only.
        pub fn bank(s: *Self) !void {
            if (!s.lean or s.phase != .ready) return error.Qwen4StatePhase;
            s.banked = true;
        }
        /// Ends `bank`: the current frame is frame 0 again (one copy unless it already is).
        pub fn settle(s: *Self) !void {
            if (!s.banked) return;
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (s.cur != 0) {
                s.poison();
                try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.cur * s.layout.state_bytes, s.layout.state_bytes);
                s.phase = .ready;
            }
            s.cur = 0;
            s.banked = false;
        }
        /// Whether this forward's rows share one frame, so that only the last row's may be written.
        pub fn collapsed(s: *const Self) bool {
            return s.lean and !(s.banked and s.rows > 1);
        }
        /// Bytes from one row's frame to the next row's.
        pub fn rowStride(s: *const Self) usize {
            return if (s.banked and s.lean_rows == 1 and s.rows > 1) (s.row_frames[1] - s.row_frames[0]) * s.layout.state_bytes else s.layout.state_bytes;
        }
        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }
        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }
        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            const max_slot = if (s.lean) s.lean_rows + 1 else s.window + 1;
            if (slot > max_slot or range.offset > s.layout.state_bytes or range.bytes > s.layout.state_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.layout.kv_bytes + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(s.cur, range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(1, range);
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
            if (s.banked) {
                if (s.lean_rows == 1) return s.frame(s.row_frames[index], range);
                return s.frame(index + 2, range);
            }
            if (s.lean) return if (index + 1 == s.rows) s.frame(2, range) else error.Qwen4StateLeanRow;
            return s.frame(index + 2, range);
        }
        /// One layer's outputs occupy the same range in each complete kept frame, separated by the frame stride.
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            // Lean: the one kept frame; its writers collapse every row onto it and must write only the last.
            if (s.lean and !s.banked) return s.row(s.rows - 1, range);
            var out = try s.row(0, range);
            out.len = try std.math.add(usize, try std.math.mul(usize, s.rows - 1, s.rowStride()), range.bytes);
            if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }
        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
        pub fn canBegin(s: *const Self, rows: usize) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or rows > s.window or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }
        pub fn begin(s: *Self, rows: usize) !void {
            try s.canBegin(rows);
            if (s.banked) {
                if (s.lean_rows == 1) {
                    // The current frame is its own base (a forward only reads it); the rows get the other two frames,
                    // the lower one first.
                    if (rows > 2) return error.Qwen4StateBankRows;
                    s.row_frames = switch (s.cur) {
                        0 => .{ 1, 2 },
                        1 => .{ 0, 2 },
                        else => .{ 0, 1 },
                    };
                    s.base_pos = s.pos;
                    s.rows = rows;
                    s.base_valid = true;
                    s.recorded = @splat(false);
                    s.phase = .working;
                    return;
                }
                if (rows > s.lean_rows) return error.Qwen4StateBankRows;
            }
            s.base_valid = false;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.buffer, s.layout.kv_bytes, s.layout.state_bytes);
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        pub fn admit(s: *const Self, rows: usize) !void {
            if (s.phase != .working or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }
        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (s.phase != .working or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
            s.recorded[layer] = true;
        }
        pub fn advanced(s: *Self, tokens: []const u32) !void {
            try s.admit(tokens.len);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if ((layer.conv.bytes != 0 or layer.ple.bytes != 0) and !s.recorded[i]) return error.Qwen4StateMissingRow;
            }
            for (tokens) |token| if (token >= s.c.vocab) return error.TokenOutOfRange;
            @memcpy(s.tokens[s.base_pos..][0..tokens.len], tokens);
            s.pos = s.base_pos + tokens.len;
            s.phase = .verified;
        }
        /// The shared lane verifier passes a prefix count; no discarded row's recurrent state is replayed or reused.
        pub fn keep(s: *Self, count: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            if (s.banked and s.lean_rows == 1) {
                if (count != 0) s.cur = s.row_frames[count - 1];
                s.pos = s.base_pos + count;
                s.rows = 0;
                s.base_valid = false;
                s.phase = .ready;
                return;
            }
            if (s.lean and !s.banked and count != 0 and count != s.rows) return error.Qwen4StateLeanRow;
            const source = if (count == 0) @as(usize, 1) else if (s.lean and !s.banked) @as(usize, 2) else count + 1;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + source * s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            if (s.banked and s.lean_rows == 1) {
                s.pos = s.base_pos;
                s.rows = 0;
                s.base_valid = false;
                s.phase = .ready;
                return;
            }
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos;
            s.rows = 0;
            s.base_valid = false;
            s.phase = .ready;
        }
    };
}
