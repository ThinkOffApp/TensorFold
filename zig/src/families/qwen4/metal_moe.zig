//! Metal indexed NVFP4 expert kernel (with optional FSR pool-slot indirection) + CUDA-exact Qwen4 route/combine.
const std = @import("std");

pub const ExpertsArgs = extern struct {
    slots: i32,
    n: i32,
    k: i32,
    group: i32,
    repeat: i32,
    use_map: i32,
    use_gs_buf: i32,
    /// An unmapped slot's output is left as it is instead of zeroed (not for the grouped kernel).
    keep: i32 = 0,
    w_stride_bytes: u64,
    s_stride_bytes: u64,
    global_scale: f32 = 1.0,
    /// qwen4_nvfp4_experts_serial: threads a column (set by the encoder).
    parts: i32 = 0,
};

/// Which kernel computes the indexed experts; `serial`: its threads a column (1, 2 or 4). fast32 and serial32 are
/// fast and serial with one thread a column on threadgroups of one simdgroup (moe_nvfp4_tg32.metal).
pub const Form = union(enum) { reference, fast, serial: i32, fast32, serial32 };

/// The form for a projection of `n` columns of `k`, `fast` saying whether the fast kernels take it. TF_QWEN4_TG32
/// bit 2 turns fast into fast32 (n a multiple of 4) and a one-thread-a-column serial into serial32.
pub fn form(n: i32, k: i32, fast: bool) Form {
    if (!fast) return .reference;
    const narrow = @import("metal_tg32.zig").bits() & 2 != 0;
    const parts = serialParts(n, k);
    if (parts == 1 and narrow) return .serial32;
    if (parts != 0) return .{ .serial = parts };
    return if (narrow and @rem(n, 4) == 0) .fast32 else .fast;
}

/// TF_QWEN4_MOE_SERIAL (default off; bit 1: projections of 1024 columns or more, the experts' down; bit 2: the
/// narrower ones, gate and up) picks qwen4_nvfp4_experts_serial, with one thread a column for bit 1 and
/// TF_QWEN4_MOE_SERIAL_T threads a column (1, 2 or 4; default 4) for bit 2. 0: not chosen.
pub fn serialParts(n: i32, k: i32) i32 {
    if (k > 2048 or @rem(k, 64) != 0) return 0;
    const raw = std.c.getenv("TF_QWEN4_MOE_SERIAL") orelse return 0;
    const bits = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch return 0;
    if (n >= 1024) return @intFromBool(bits & 1 != 0);
    if (bits & 2 == 0) return 0;
    const t = if (std.c.getenv("TF_QWEN4_MOE_SERIAL_T")) |ptr| std.fmt.parseInt(i32, std.mem.span(ptr), 10) catch 4 else 4;
    return if (t == 1 or t == 2) t else 4;
}

pub const RouteArgs = extern struct {
    experts: i32,
    topk: i32,
    ld: i32,
    has_shared_gate: i32,
};

pub const CombineArgs = extern struct {
    hidden: i32,
    topk: i32,
    shared_in_out: i32,
    pad: i32 = 0,
};

pub const CombineWbArgs = extern struct {
    hidden: i32,
    topk: i32,
    streams: i32,
    round_mid: i32,
};

pub const ExpertTile = extern struct {
    eid: u32,
    count: u32,
    row: [32]u32,
    out_idx: [32]u32,
};

pub const GateUpSgArgs = extern struct {
    n_tiles: i32,
    n: i32,
    k: i32,
    use_map: i32,
    use_gs_buf: i32,
    pad0: i32 = 0,
    wg_stride: u64,
    sg_stride: u64,
    wu_stride: u64,
    su_stride: u64,
    gs_g: f32 = 1.0,
    gs_u: f32 = 1.0,
};

pub const DownSgArgs = extern struct {
    n_tiles: i32,
    n: i32,
    k: i32,
    use_map: i32,
    use_gs_buf: i32,
    pad0: i32 = 0,
    w_stride: u64,
    s_stride: u64,
    gs: f32 = 1.0,
    pad1: f32 = 0.0,
};

pub const unmapped_slot: u32 = 0xffff_ffff;

pub fn source(a: std.mem.Allocator) ![]u8 {
    return sourceOf(a, false);
}

/// `q2`: the text with TF_QWEN4_Q2 defined, whose expert kernels read the cache's 2-bit codes (TF_QWEN4_EXPERT_Q2,
/// expert_q2.zig) instead of NVFP4's; without it the text is `source`'s.
pub fn sourceOf(a: std.mem.Allocator, q2: bool) ![]u8 {
    const header = @embedFile("../../../kernels/metal/core/weight_only.h");
    const template = @embedFile("../../../kernels/metal/qwen4/moe_nvfp4.metal");
    const marker = "// TF_WEIGHT_ONLY_HEADER";
    if (std.mem.count(u8, template, marker) != 1) return error.Qwen4MoeSourceMarker;
    const body = try std.mem.replaceOwned(u8, a, template, marker, header);
    defer a.free(body);
    return std.mem.concat(a, u8, &.{ if (q2) "#define TF_QWEN4_Q2 1\n" else "", body, @embedFile("../../../kernels/metal/qwen4/moe_nvfp4_tg32.metal"), @embedFile("../../../kernels/metal/qwen4/moe_q2_wide.metal") });
}

/// TF_QWEN4_Q2_WIDE (default 0; bits): 1 computes the 2-bit expert projections with qwen4_q2_experts_wide
/// (moe_q2_wide.metal: 16-byte code loads, 8 lanes a column, the same values bit for bit as
/// qwen4_nvfp4_experts_serial_tg32 and the other fast forms) where its shape and alignment allow; 2 (with 1) puts
/// a slot pass's expert gate and up in one dispatch of it.
pub fn q2Wide() u32 {
    const S = struct {
        var v: ?u32 = null;
    };
    if (S.v == null) S.v = if (std.c.getenv("TF_QWEN4_Q2_WIDE")) |raw| std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0 else 0;
    return S.v.?;
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: metal.Buffer, offset: usize = 0 };

        const max_group_slots: i32 = 512;
        const group_header_bytes: usize = 16;
        const group_task_bytes: usize = 32;
        const group_buf_bytes: usize = group_header_bytes + @as(usize, @intCast(max_group_slots)) * group_task_bytes;

        device: metal.Device,
        experts: metal.Pipeline,
        experts_fast: metal.Pipeline,
        experts_serial: metal.Pipeline,
        experts_tg32: metal.Pipeline,
        experts_serial_tg32: metal.Pipeline,
        group_slots: metal.Pipeline,
        experts_grouped: metal.Pipeline,
        experts_gate_up_sg: ?metal.Pipeline = null,
        experts_down_sg: ?metal.Pipeline = null,
        group_buf: metal.Buffer,
        route: metal.Pipeline,
        combine: metal.Pipeline,
        combine_wb: metal.Pipeline,
        /// TF_QWEN4_EXPERT_Q2: the fast forms over 2-bit codes (`loadQ2`); the reference form has none.
        q2: ?Q2 = null,

        pub const Q2 = struct {
            fast: metal.Pipeline,
            serial: metal.Pipeline,
            tg32: metal.Pipeline,
            serial_tg32: metal.Pipeline,
            grouped: metal.Pipeline,
            wide: metal.Pipeline,
            wide_grouped: metal.Pipeline,
            gate_up_sg: ?metal.Pipeline = null,
            down_sg: ?metal.Pipeline = null,

            fn deinit(q: *Q2) void {
                if (q.down_sg) |p| p.deinit();
                if (q.gate_up_sg) |p| p.deinit();
                q.wide_grouped.deinit();
                q.wide.deinit();
                q.grouped.deinit();
                q.serial_tg32.deinit();
                q.tg32.deinit();
                q.serial.deinit();
                q.fast.deinit();
            }
        };

        pub fn load(a: std.mem.Allocator, device: metal.Device) !Self {
            const text = try source(a);
            defer a.free(text);
            const lib = try metal.Library.fromSource(device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const experts = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts", false);
            errdefer experts.deinit();
            const experts_fast = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer experts_fast.deinit();
            const experts_serial = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_serial", false);
            errdefer experts_serial.deinit();
            const experts_tg32 = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_tg32", false);
            errdefer experts_tg32.deinit();
            const experts_serial_tg32 = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_serial_tg32", false);
            errdefer experts_serial_tg32.deinit();
            const group_slots = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_group_slots", false);
            errdefer group_slots.deinit();
            const experts_grouped = try metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer experts_grouped.deinit();
            var experts_gate_up_sg: ?metal.Pipeline = null;
            if (metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_gate_up_swiglu_sg", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) experts_gate_up_sg = p else p.deinit();
            } else |_| {}
            errdefer if (experts_gate_up_sg) |p| p.deinit();
            var experts_down_sg: ?metal.Pipeline = null;
            if (metal.Pipeline.init(device, lib, "qwen4_nvfp4_experts_down_sg", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) experts_down_sg = p else p.deinit();
            } else |_| {}
            errdefer if (experts_down_sg) |p| p.deinit();
            const group_buf = try device.buffer(group_buf_bytes, metal.ResourceOptions.private);
            errdefer group_buf.deinit();
            const route = try metal.Pipeline.init(device, lib, "qwen4_route", false);
            errdefer route.deinit();
            const combine = try metal.Pipeline.init(device, lib, "qwen4_combine", false);
            errdefer combine.deinit();
            const combine_wb = try metal.Pipeline.init(device, lib, "qwen4_combine_writeback", false);
            errdefer combine_wb.deinit();
            if (experts.maxThreads() < 128 or experts.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (experts_fast.maxThreads() < 128 or experts_fast.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (experts_serial.maxThreads() < 128) return error.Qwen4MoeThreads;
            if (experts_tg32.maxThreads() < 32 or experts_tg32.simdWidth() != 32 or experts_serial_tg32.maxThreads() < 32) return error.Qwen4MoeThreads;
            if (group_slots.maxThreads() < 256 or experts_grouped.maxThreads() < 128 or experts_grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            return .{
                .device = device,
                .experts = experts,
                .experts_fast = experts_fast,
                .experts_serial = experts_serial,
                .experts_tg32 = experts_tg32,
                .experts_serial_tg32 = experts_serial_tg32,
                .group_slots = group_slots,
                .experts_grouped = experts_grouped,
                .experts_gate_up_sg = experts_gate_up_sg,
                .experts_down_sg = experts_down_sg,
                .group_buf = group_buf,
                .route = route,
                .combine = combine,
                .combine_wb = combine_wb,
            };
        }

        /// The 2-bit forms (TF_QWEN4_EXPERT_Q2), compiled from `sourceOf(q2)`.
        pub fn loadQ2(self: *Self, a: std.mem.Allocator) !void {
            if (self.q2 != null) return;
            const text = try sourceOf(a, true);
            defer a.free(text);
            const lib = try metal.Library.fromSource(self.device, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            const fast = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_fast", false);
            errdefer fast.deinit();
            const serial = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_serial", false);
            errdefer serial.deinit();
            const tg32 = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_tg32", false);
            errdefer tg32.deinit();
            const serial_tg32 = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_serial_tg32", false);
            errdefer serial_tg32.deinit();
            const grouped = try metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_grouped", false);
            errdefer grouped.deinit();
            const wide = try metal.Pipeline.init(self.device, lib, "qwen4_q2_experts_wide", false);
            errdefer wide.deinit();
            const wide_grouped = try metal.Pipeline.init(self.device, lib, "qwen4_q2_experts_wide_grouped", false);
            errdefer wide_grouped.deinit();
            var gate_up_sg: ?metal.Pipeline = null;
            if (metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_gate_up_swiglu_sg", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) gate_up_sg = p else p.deinit();
            } else |_| {}
            errdefer if (gate_up_sg) |p| p.deinit();
            var down_sg: ?metal.Pipeline = null;
            if (metal.Pipeline.init(self.device, lib, "qwen4_nvfp4_experts_down_sg", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) down_sg = p else p.deinit();
            } else |_| {}
            errdefer if (down_sg) |p| p.deinit();
            if (fast.maxThreads() < 128 or fast.simdWidth() != 32 or serial.maxThreads() < 128) return error.Qwen4MoeThreads;
            if (tg32.maxThreads() < 32 or tg32.simdWidth() != 32 or serial_tg32.maxThreads() < 32) return error.Qwen4MoeThreads;
            if (grouped.maxThreads() < 128 or grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (wide.maxThreads() < 128 or wide.simdWidth() != 32) return error.Qwen4MoeThreads;
            if (wide_grouped.maxThreads() < 128 or wide_grouped.simdWidth() != 32) return error.Qwen4MoeThreads;
            self.q2 = .{ .fast = fast, .serial = serial, .tg32 = tg32, .serial_tg32 = serial_tg32, .grouped = grouped, .wide = wide, .wide_grouped = wide_grouped, .gate_up_sg = gate_up_sg, .down_sg = down_sg };
        }

        pub fn deinit(self: *Self) void {
            if (self.q2) |*q| q.deinit();
            self.combine_wb.deinit();
            self.combine.deinit();
            self.route.deinit();
            self.group_buf.deinit();
            if (self.experts_down_sg) |p| p.deinit();
            if (self.experts_gate_up_sg) |p| p.deinit();
            self.experts_grouped.deinit();
            self.group_slots.deinit();
            self.experts_fast.deinit();
            self.experts_serial_tg32.deinit();
            self.experts_tg32.deinit();
            self.experts_serial.deinit();
            self.experts.deinit();
            self.* = undefined;
        }

        pub fn hasSgGemm(self: *const Self) bool {
            return self.experts_gate_up_sg != null and self.experts_down_sg != null;
        }

        pub fn encodeGateUpSg(
            self: *const Self,
            e: metal.ComputeEncoder,
            x: Buf,
            wg: Buf,
            sg_buf: Buf,
            gsg: Buf,
            wu: Buf,
            su_buf: Buf,
            gsu: Buf,
            tiles: Buf,
            slot_map: Buf,
            act: Buf,
            args: GateUpSgArgs,
            q2: bool,
        ) !void {
            const pipe = if (q2) ((if (self.q2) |k| k.gate_up_sg else return error.Qwen4ExpertQ2Kernels) orelse return error.Qwen4MoeSgUnavailable) else (self.experts_gate_up_sg orelse return error.Qwen4MoeSgUnavailable);
            if (args.n_tiles <= 0 or args.n <= 0 or args.k <= 0 or @rem(args.k, 32) != 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(pipe);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(wg.buffer, wg.offset, 1);
            e.setBuffer(sg_buf.buffer, sg_buf.offset, 2);
            e.setBuffer(gsg.buffer, gsg.offset, 3);
            e.setBuffer(wu.buffer, wu.offset, 4);
            e.setBuffer(su_buf.buffer, su_buf.offset, 5);
            e.setBuffer(gsu.buffer, gsu.offset, 6);
            e.setBuffer(tiles.buffer, tiles.offset, 7);
            e.setBuffer(slot_map.buffer, slot_map.offset, 8);
            e.setBuffer(act.buffer, act.offset, 9);
            e.setBytes(std.mem.asBytes(&args), 10);
            e.dispatchGroups(metal.Size.of(@intCast(args.n_tiles), @intCast(@divTrunc(args.n + 63, 64)), 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }

        pub fn encodeDownSg(
            self: *const Self,
            e: metal.ComputeEncoder,
            act: Buf,
            w: Buf,
            s: Buf,
            gs: Buf,
            tiles: Buf,
            slot_map: Buf,
            ys: Buf,
            args: DownSgArgs,
            q2: bool,
        ) !void {
            const pipe = if (q2) ((if (self.q2) |k| k.down_sg else return error.Qwen4ExpertQ2Kernels) orelse return error.Qwen4MoeSgUnavailable) else (self.experts_down_sg orelse return error.Qwen4MoeSgUnavailable);
            if (args.n_tiles <= 0 or args.n <= 0 or args.k <= 0 or @rem(args.k, 32) != 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(pipe);
            e.setBuffer(act.buffer, act.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(gs.buffer, gs.offset, 3);
            e.setBuffer(tiles.buffer, tiles.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(ys.buffer, ys.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            e.dispatchGroups(metal.Size.of(@intCast(args.n_tiles), @intCast(@divTrunc(args.n + 63, 64)), 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }

        /// Indexed NVFP4 expert projection: slot i reads expert `ids[i]` (mapped via `slot_map` if `use_map != 0`)
        /// on input row `i / repeat`, bit-exact with `tf_weight_only_projection` at format=4.
        pub fn encodeExperts(self: *const Self, e: metal.ComputeEncoder, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, args: ExpertsArgs) !void {
            return self.encodeExpertsOf(e, x, w, s, global_scales, ids, slot_map, out, args, true, false);
        }
        /// The same; `may_group` false keeps more than 10 slots off the grouped kernel (the slots are two decode
        /// rows', not a prompt's). `q2`: `w` holds 2-bit codes (TF_QWEN4_EXPERT_Q2; `loadQ2`), which only the fast
        /// forms read: the reference form (TF_QWEN4_MOE_FAST=0, or a group or K the fast forms do not take) is refused.
        pub fn encodeExpertsOf(
            self: *const Self,
            e: metal.ComputeEncoder,
            x: Buf,
            w: Buf,
            s: Buf,
            global_scales: Buf,
            ids: Buf,
            slot_map: Buf,
            out: Buf,
            args: ExpertsArgs,
            may_group: bool,
            q2: bool,
        ) !void {
            if (args.slots <= 0 or args.n <= 0 or args.k <= 0 or args.group <= 0 or args.repeat <= 0) return error.InvalidQwen4MoeArgs;
            if (@rem(args.k, 16) != 0) return error.InvalidQwen4MoeArgs;
            const use_fast = args.group == 64 and @rem(args.k, 64) == 0 and blk: {
                const raw = std.c.getenv("TF_QWEN4_MOE_FAST");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            const use_grouped = may_group and use_fast and args.keep == 0 and args.slots > 10 and args.slots <= max_group_slots and blk: {
                const raw = std.c.getenv("TF_QWEN4_MOE_GROUPED");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            const two: ?*const Q2 = if (!q2) null else if (self.q2) |*k| k else return error.Qwen4ExpertQ2Kernels;
            if (two != null and !use_fast) return error.Qwen4ExpertQ2NeedsFastForms;
            if (use_grouped) {
                e.setPipeline(self.group_slots);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(slot_map.buffer, slot_map.offset, 1);
                e.setBuffer(self.group_buf, 0, 2);
                e.setBuffer(self.group_buf, group_header_bytes, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
                e.barrier();

                e.setPipeline(if (two) |k| k.grouped else self.experts_grouped);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(w.buffer, w.offset, 1);
                e.setBuffer(s.buffer, s.offset, 2);
                e.setBuffer(global_scales.buffer, global_scales.offset, 3);
                e.setBuffer(self.group_buf, 0, 4);
                e.setBuffer(self.group_buf, group_header_bytes, 5);
                e.setBuffer(out.buffer, out.offset, 6);
                e.setBytes(std.mem.asBytes(&args), 7);
                const gx: usize = @intCast(@divTrunc(args.n + 15, 16));
                const gy: usize = @intCast(args.slots);
                e.dispatchGroups(metal.Size.of(gx, gy, 1), metal.Size.of(128, 1, 1));
                return;
            }
            if (two != null and q2Wide() & 1 != 0 and wideFits(args, x, w, s)) return self.encodeWide(e, x, .{ .w = w, .s = s, .gs = global_scales, .out = out }, null, ids, slot_map, args);
            self.encodeFormOf(e, form(args.n, args.k, use_fast), x, w, s, global_scales, ids, slot_map, out, args, two);
        }

        /// One projection's buffers for `encodeWide`.
        pub const Projection = struct { w: Buf, s: Buf, gs: Buf, out: Buf };
        /// Whether qwen4_q2_experts_wide takes these arguments: its shape (N % 16, K % 512, K <= 2048) and its
        /// 16-byte code and 4-byte scale loads (and the 16-byte input rows its staging reads).
        pub fn wideFits(args: ExpertsArgs, x: Buf, w: Buf, s: Buf) bool {
            if (@rem(args.n, 16) != 0 or @rem(args.k, 512) != 0 or args.k > 2048 or args.group != 64) return false;
            return w.offset % 16 == 0 and args.w_stride_bytes % 16 == 0 and s.offset % 4 == 0 and args.s_stride_bytes % 4 == 0 and x.offset % 2 == 0;
        }
        /// qwen4_q2_experts_wide (TF_QWEN4_Q2_WIDE): `a` and, when given, `b` (a second projection of the same shape
        /// on the same input, as the expert gate and up) in one dispatch. The caller has checked `wideFits` for each.
        /// When `args.slots > 10` (multi-row verify, 2..4 rows) and `args.slots <= max_group_slots`, groups slots by
        /// physical expert slot (`qwen4_nvfp4_group_slots` + `qwen4_q2_experts_wide_grouped`) so shared experts load
        /// their 2-bit weights once across up to 4 verify rows (opt-out: TF_QWEN4_Q2_WIDE_GROUPED=0).
        pub fn encodeWide(self: *const Self, e: metal.ComputeEncoder, x: Buf, a: Projection, b: ?Projection, ids: Buf, slot_map: Buf, args: ExpertsArgs) void {
            const second = b orelse a;
            const use_wide_grouped = args.slots > 10 and args.slots <= max_group_slots and blk: {
                const raw = std.c.getenv("TF_QWEN4_Q2_WIDE_GROUPED");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            if (use_wide_grouped) {
                e.setPipeline(self.group_slots);
                e.setBuffer(ids.buffer, ids.offset, 0);
                e.setBuffer(slot_map.buffer, slot_map.offset, 1);
                e.setBuffer(self.group_buf, 0, 2);
                e.setBuffer(self.group_buf, group_header_bytes, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(metal.Size.of(1, 1, 1), metal.Size.of(256, 1, 1));
                e.barrier();

                e.setPipeline(self.q2.?.wide_grouped);
                e.setBuffer(x.buffer, x.offset, 0);
                e.setBuffer(a.w.buffer, a.w.offset, 1);
                e.setBuffer(a.s.buffer, a.s.offset, 2);
                e.setBuffer(a.gs.buffer, a.gs.offset, 3);
                e.setBuffer(self.group_buf, 0, 4);
                e.setBuffer(self.group_buf, group_header_bytes, 5);
                e.setBuffer(a.out.buffer, a.out.offset, 6);
                e.setBytes(std.mem.asBytes(&args), 7);
                e.setBuffer(second.w.buffer, second.w.offset, 8);
                e.setBuffer(second.s.buffer, second.s.offset, 9);
                e.setBuffer(second.gs.buffer, second.gs.offset, 10);
                e.setBuffer(second.out.buffer, second.out.offset, 11);
                e.dispatchGroups(metal.Size.of(@intCast(@divTrunc(args.n, 16)), @intCast(args.slots), if (b != null) 2 else 1), metal.Size.of(128, 1, 1));
                return;
            }
            e.setPipeline(self.q2.?.wide);
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(a.w.buffer, a.w.offset, 1);
            e.setBuffer(a.s.buffer, a.s.offset, 2);
            e.setBuffer(a.gs.buffer, a.gs.offset, 3);
            e.setBuffer(ids.buffer, ids.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(a.out.buffer, a.out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            e.setBuffer(second.w.buffer, second.w.offset, 8);
            e.setBuffer(second.s.buffer, second.s.offset, 9);
            e.setBuffer(second.gs.buffer, second.gs.offset, 10);
            e.setBuffer(second.out.buffer, second.out.offset, 11);
            e.dispatchGroups(metal.Size.of(@intCast(@divTrunc(args.n, 16)), @intCast(args.slots), if (b != null) 2 else 1), metal.Size.of(128, 1, 1));
        }

        /// One dispatch of the indexed experts by the kernel `which` names (the caller has checked the arguments).
        pub fn encodeForm(self: *const Self, e: metal.ComputeEncoder, which: Form, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, base: ExpertsArgs) void {
            self.encodeFormOf(e, which, x, w, s, global_scales, ids, slot_map, out, base, null);
        }

        /// The same by the 2-bit kernels `two` when given (`which` not the reference form).
        pub fn encodeFormOf(self: *const Self, e: metal.ComputeEncoder, which: Form, x: Buf, w: Buf, s: Buf, global_scales: Buf, ids: Buf, slot_map: Buf, out: Buf, base: ExpertsArgs, two: ?*const Q2) void {
            var args = base;
            if (which == .serial) args.parts = which.serial;
            e.setPipeline(if (two) |k| switch (which) {
                .reference => unreachable,
                .fast => k.fast,
                .serial => k.serial,
                .fast32 => k.tg32,
                .serial32 => k.serial_tg32,
            } else switch (which) {
                .reference => self.experts,
                .fast => self.experts_fast,
                .serial => self.experts_serial,
                .fast32 => self.experts_tg32,
                .serial32 => self.experts_serial_tg32,
            });
            e.setBuffer(x.buffer, x.offset, 0);
            e.setBuffer(w.buffer, w.offset, 1);
            e.setBuffer(s.buffer, s.offset, 2);
            e.setBuffer(global_scales.buffer, global_scales.offset, 3);
            e.setBuffer(ids.buffer, ids.offset, 4);
            e.setBuffer(slot_map.buffer, slot_map.offset, 5);
            e.setBuffer(out.buffer, out.offset, 6);
            e.setBytes(std.mem.asBytes(&args), 7);
            const per: i32 = switch (which) {
                .reference, .fast32 => 4,
                .fast => 16,
                .serial, .serial32 => 32,
            };
            const threads: usize = switch (which) {
                .reference, .fast => 128,
                .serial => |parts| @intCast(32 * parts),
                .fast32, .serial32 => 32,
            };
            e.dispatchGroups(metal.Size.of(@intCast(@divTrunc(args.n + per - 1, per)), @intCast(args.slots), 1), metal.Size.of(threads, 1, 1));
        }

        /// CUDA route_rows.cu exact parity: fp32 logits [rows, ld], top-k softmax only, single bf16 round.
        pub fn encodeRoute(
            self: *const Self,
            e: metal.ComputeEncoder,
            logits: Buf,
            pick: Buf,
            weight: Buf,
            rows: usize,
            args: RouteArgs,
        ) !void {
            if (rows == 0 or args.experts <= 0 or args.experts > 1024 or args.topk <= 0 or args.topk > 16) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.route);
            e.setBuffer(logits.buffer, logits.offset, 0);
            e.setBuffer(pick.buffer, pick.offset, 1);
            e.setBuffer(weight.buffer, weight.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const tg: usize = @max(@as(usize, 32), (@as(usize, @intCast(args.experts)) + 31) / 32 * 32);
            e.dispatchGroups(metal.Size.of(rows, 1, 1), metal.Size.of(tg, 1, 1));
        }

        /// CUDA flashnext_hc.cu exact parity: fp32 FMA chain 0..topk ascending, shared last, single bf16 round.
        pub fn encodeCombine(
            self: *const Self,
            e: metal.ComputeEncoder,
            y: Buf,
            weight: Buf,
            out: Buf,
            rows: usize,
            args: CombineArgs,
        ) !void {
            if (rows == 0 or args.hidden <= 0 or args.topk <= 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.combine);
            e.setBuffer(y.buffer, y.offset, 0);
            e.setBuffer(weight.buffer, weight.offset, 1);
            e.setBuffer(out.buffer, out.offset, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            const hidden: usize = @intCast(args.hidden);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(@min(hidden, 256), 1, 1));
        }

        /// Bit-exact fusion of encodeCombine(shared_in_out=1) + branch writeback into h.
        pub fn encodeCombineWriteback(
            self: *const Self,
            e: metal.ComputeEncoder,
            y: Buf,
            weight: Buf,
            shared: Buf,
            inj: Buf,
            h: Buf,
            rows: usize,
            args: CombineWbArgs,
        ) !void {
            if (rows == 0 or args.hidden <= 0 or args.topk <= 0 or args.streams <= 0) return error.InvalidQwen4MoeArgs;
            e.setPipeline(self.combine_wb);
            e.setBuffer(y.buffer, y.offset, 0);
            e.setBuffer(weight.buffer, weight.offset, 1);
            e.setBuffer(shared.buffer, shared.offset, 2);
            e.setBuffer(inj.buffer, inj.offset, 3);
            e.setBuffer(h.buffer, h.offset, 4);
            e.setBytes(std.mem.asBytes(&args), 5);
            const hidden: usize = @intCast(args.hidden);
            e.dispatchThreads(metal.Size.of(hidden, rows, 1), metal.Size.of(@min(hidden, 256), 1, 1));
            e.barrier();
        }
    };
}
