//! Flash Next's maintained Metal recurrence with model-specific heads, F32 weight views and per-row kept states.
const std = @import("std");
const gdn = @import("cuda_gdn.zig");
const wo = @import("core").weight_only;
pub const Control = @import("gdn_control_source.zig").Control;
pub fn source(a: std.mem.Allocator, keys: usize, values: usize, gate: gdn.Gate) ![]u8 {
    return @import("../flashnext/hybrid_sources.zig").Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), keys, values, gate == .sigmoid);
}
pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        device: metal.Device,
        pipe: metal.Pipeline,
        prefill_pipe: ?metal.Pipeline = null,
        keys: usize,
        values: usize,
        gate: gdn.Gate,
        control: Control = .production,
        pub fn load(device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate) !Self {
            return loadControl(std.heap.page_allocator, device, text, keys, values, gate, .production);
        }
        const prefill_kernel_sig =
            \\[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void qwen4_gdn_prefill(
            \\    const device bfloat* P [[buffer(0)]], const device bfloat* CS [[buffer(1)]],
            \\    const device float* S [[buffer(2)]], const device float* CW [[buffer(3)]],
            \\    const device float* ALOG [[buffer(4)]], const device float* DT [[buffer(5)]],
            \\    const device float* NW [[buffer(6)]], const constant float* eps [[buffer(7)]],
            \\    const constant int* rows [[buffer(8)]], device bfloat* OUT [[buffer(9)]],
            \\    device bfloat* CSO [[buffer(10)]], device float* SO [[buffer(11)]],
            \\    constant uint& H0 [[buffer(12)]], constant ulong& STATE_STRIDE [[buffer(14)]],
            \\    constant uint& NORM_ROUND [[buffer(15)]], constant uint& CONV_ROUND [[buffer(16)]],
            \\    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
            \\    uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
            \\  constexpr int NK = GDN_NK, NV = GDN_NV, DK = GDN_DK, DV = GDN_DV, TAPS = GDN_TAPS, C = GDN_C, PW = GDN_PW;
            \\  constexpr int RPS = DV / 32;
            \\  const int hv = int(tg) + int(H0), hk = hv / (NV / NK), R_total = rows[0];
            \\  threadgroup bfloat xq[GDN_MAXR][DK], xk[GDN_MAXR][DK], xv[GDN_MAXR][DV], ys[GDN_MAXR][DV];
            \\  threadgroup float inv[GDN_MAXR][2], gates[GDN_MAXR][2], red[GDN_MAXR];
            \\  float state[RPS][4];
            \\  const device float4* S4 = (const device float4*)S;
            \\  for (int j = 0; j < RPS; j++) {
            \\    const float4 v = S4[((size_t(hv) * DV + sg * RPS + j) * DK) / 4 + lane];
            \\    state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
            \\  }
            \\  const bool writes_qk = (hv % (NV / NK)) == 0;
            \\  for (int blk = 0; blk < R_total; blk += GDN_MAXR) {
            \\    const int R = min(GDN_MAXR, R_total - blk);
            \\    if (int(t) >= 1024 - GDN_MAXR && int(t) - (1024 - GDN_MAXR) < R) {
            \\      const int r = int(t) - (1024 - GDN_MAXR);
            \\      const int ra = blk + r;
            \\      const float b = float(P[size_t(ra) * PW + C + NV * DV + hv]);
            \\      const float a = float(P[size_t(ra) * PW + C + NV * DV + NV + hv]);
            \\      gates[r][0] = metal::exp(-metal::exp(float(ALOG[hv])) * fsoftplus(a + float(DT[hv])));
            \\      gates[r][1] = bsig(b);
            \\    }
            \\    for (int i = int(t); i < R * (2 * DK + DV); i += 1024) {
            \\      const int r = i / (2 * DK + DV), j = i % (2 * DK + DV);
            \\      const int ra = blk + r;
            \\      const int c = j < DK ? hk * DK + j : j < 2 * DK ? NK * DK + hk * DK + j - DK : 2 * NK * DK + hv * DV + j - 2 * DK;
            \\      float conv = 0.0f;
            \\      for (int tap = 0; tap < TAPS; tap++) {
            \\        const int at = ra + tap;
            \\        const float x = at < TAPS - 1 ? float(CS[at * C + c]) : float(P[size_t(at - (TAPS - 1)) * PW + c]);
            \\        conv = fma(float(CW[c * TAPS + tap]), x, conv);
            \\      }
            \\      const bfloat act = bfloat(bsilu((CONV_ROUND & 1u) ? float(bfloat(conv)) : conv));
            \\      if (j < DK) xq[r][j] = act; else if (j < 2 * DK) xk[r][j - DK] = act; else xv[r][j - 2 * DK] = act;
            \\      if (ra == R_total - 1 && (j < 2 * DK ? writes_qk : true)) {
            \\        for (int q = 0; q < TAPS - 1; q++) {
            \\          const int at = ra + 1 + q;
            \\          CSO[size_t(q) * C + c] = at < TAPS - 1 ? CS[at * C + c] : P[size_t(at - (TAPS - 1)) * PW + c];
            \\        }
            \\      }
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if (int(sg) < 2 * R) {
            \\      const int r = int(sg) / 2;
            \\      const bool isq = int(sg) % 2 == 0;
            \\      threadgroup bfloat* x = isq ? xq[r] : xk[r];
            \\      float ss = 0.0f;
            \\      for (int i = 0; i < DK / 32; i++) {
            \\        const float v = float(x[lane * (DK / 32) + i]);
            \\        ss = fma(v, v, ss);
            \\      }
            \\      ss = simd_sum(ss);
            \\      if (lane == 0) inv[r][isq ? 0 : 1] = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (int r = 0; r < R; r++) {
            \\      const float g = gates[r][0], beta = gates[r][1], iq = inv[r][0], ik = inv[r][1];
            \\      float kk[4], qq[4], kv[RPS], out[RPS];
            \\      for (int i = 0; i < 4; i++) { kk[i] = float(xk[r][lane * 4 + i]) * ik; qq[i] = float(xq[r][lane * 4 + i]) * iq; }
            \\      for (int j = 0; j < RPS; j++) {
            \\        kv[j] = 0.0f;
            \\        for (int i = 0; i < 4; i++) {
            \\          state[j][i] = state[j][i] * g;
            \\          kv[j] += state[j][i] * kk[i];
            \\        }
            \\      }
            \\      for (int j = 0; j < RPS; j++) kv[j] = simd_sum(kv[j]);
            \\      for (int j = 0; j < RPS; j++) {
            \\        const float delta = (float(xv[r][int(sg) * RPS + j]) - kv[j]) * beta;
            \\        out[j] = 0.0f;
            \\        for (int i = 0; i < 4; i++) {
            \\          state[j][i] = state[j][i] + kk[i] * delta;
            \\          out[j] += state[j][i] * qq[i];
            \\        }
            \\      }
            \\      for (int j = 0; j < RPS; j++) out[j] = simd_sum(out[j]);
            \\      if (lane == 0) for (int j = 0; j < RPS; j++) ys[r][int(sg) * RPS + j] = bfloat(out[j]);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if (int(sg) < R) {
            \\      float ss = 0.0f;
            \\      for (int i = 0; i < DV / 32; i++) { const float v = float(ys[sg][lane * (DV / 32) + i]); ss = fma(v, v, ss); }
            \\      ss = simd_sum(ss);
            \\      if (lane == 0) red[sg] = metal::rsqrt(ss / float(DV) + eps[0]);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (int i = int(t); i < R * DV; i += 1024) {
            \\      const int r = i / DV, d = i % DV;
            \\      const int ra = blk + r;
            \\      const float weighted = float(NW[d]) * float(bfloat(float(ys[r][d]) * red[r]));
            \\      const float y = NORM_ROUND ? float(bfloat(weighted)) : weighted;
            \\      const float z = float(P[size_t(ra) * PW + C + hv * DV + d]);
            \\      OUT[size_t(ra) * NV * DV + hv * DV + d] = bfloat(y * GDN_GATE_FN(z));
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  }
            \\  device float4* SO4 = (device float4*)SO;
            \\  for (int j = 0; j < RPS; j++) SO4[((size_t(hv) * DV + sg * RPS + j) * DK) / 4 + lane] = float4(state[j][0], state[j][1], state[j][2], state[j][3]);
            \\}
        ;
        pub fn loadControl(a: std.mem.Allocator, device: metal.Device, text: []const u8, keys: usize, values: usize, gate: gdn.Gate, control: Control) !Self {
            _ = try gdn.sizes(.{ .rows = 1, .keys = keys, .values = values, .eps = 1e-6 });
            if (values > std.math.maxInt(i32) / (16 * 514)) return error.Qwen4GdnShape;
            const controlled = try @import("gdn_control_source.zig").metal(a, text, control);
            defer a.free(controlled);
            const full_src = if (control == .production) try std.mem.concat(a, u8, &.{
                controlled,
                if (gate == .sigmoid) "\n#define GDN_GATE_FN fsig\n" else "\n#define GDN_GATE_FN fsilu\n",
                prefill_kernel_sig,
                "\n",
            }) else try a.dupe(u8, controlled);
            defer a.free(full_src);
            const lib = try metal.Library.fromSource(device, full_src, metal.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try metal.Pipeline.init(device, lib, "qwen4_gdn_chain", false);
            errdefer pipe.deinit();
            if (pipe.maxThreads() < 1024 or pipe.simdWidth() != 32) return error.Qwen4GdnThreads;
            var prefill_pipe: ?metal.Pipeline = null;
            if (control == .production) {
                if (metal.Pipeline.init(device, lib, "qwen4_gdn_prefill", false)) |pp| {
                    if (pp.maxThreads() >= 1024 and pp.simdWidth() == 32) prefill_pipe = pp else pp.deinit();
                } else |_| {}
            }
            return .{ .device = device, .pipe = pipe, .prefill_pipe = prefill_pipe, .keys = keys, .values = values, .gate = gate, .control = control };
        }
        /// The owner drains its queue before releasing a recurrence used by queued work.
        pub fn deinit(self: *Self) void {
            if (self.prefill_pipe) |pp| pp.deinit();
            self.pipe.deinit();
            self.* = undefined;
        }
        pub fn encode(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View) !void {
            return self.testEncode(encoder, p, views, 0);
        }
        pub fn testEncode(self: *Self, encoder: metal.ComputeEncoder, p: gdn.Params, views: [10]View, repeat: u32) !void {
            const use_prefill = p.rows > 16 and p.rows <= 256 and p.last_only and p.collapse and self.prefill_pipe != null;
            if ((!use_prefill and p.rows > 16) or p.weight_flags & 3 != 3 or p.keys != self.keys or p.values != self.values or p.gate != self.gate) return error.Qwen4GdnShape;
            const sizes = try gdn.sizes(p);
            if (encoder.deviceId() != self.device.id) return error.Qwen4GdnContext;
            // Collapse (lean state): every row's snapshot index is 0, so only the last row may write one.
            var kept = p;
            if (p.collapse) kept.rows = 1;
            const needs = [_]usize{ sizes.projection, sizes.conv_state, sizes.state, sizes.conv_weight, sizes.scalar, sizes.scalar, sizes.norm, sizes.output, try gdn.extent(kept, sizes.conv_state), try gdn.extent(kept, sizes.state) };
            var ranges: [10]wo.Range = undefined;
            for (views, needs, 0..) |view, need, i| {
                if (view.buffer.deviceId() != self.device.id) return error.Qwen4GdnContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < need) return error.Qwen4GdnBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                const alignment: usize = if (i == 2 or i == 9) 16 else if (i == 0 or i == 1 or i == 7 or i == 8) 2 else 4;
                if (address == 0 or address % alignment != 0) return error.Qwen4GdnAlignment;
                _ = try std.math.add(usize, address, view.len);
                ranges[i] = .{ .address = address, .len = view.len };
            }
            for (7..10) |i| for (0..i) |j| {
                const x = ranges[i];
                const y = ranges[j];
                if (i == 9 and j == 8 and p.row_stride != 0) {
                    // Conv and recurrent outputs share complete frames, but their actual per-row writes are disjoint.
                    for (0..kept.rows) |sr| for (0..kept.rows) |cr| {
                        const sa = x.address + sr * p.row_stride;
                        const ca = y.address + cr * p.row_stride;
                        if (if (sa <= ca) ca - sa < sizes.state else sa - ca < sizes.conv_state) return error.Qwen4GdnAlias;
                    };
                    continue;
                }
                if (i >= 8 and (j == 1 or j == 2) and p.row_stride != 0 and kept.rows > 1) {
                    // The rows' frames may lie on both sides of the frame that is read (state.zig, `banked`): what
                    // each row writes is checked against it, not the span from the first row's frame to the last's.
                    const size = if (i == 8) sizes.conv_state else sizes.state;
                    for (0..kept.rows) |r| {
                        const wa = x.address + r * p.row_stride;
                        if (if (wa <= y.address) y.address - wa < size else wa - y.address < y.len) return error.Qwen4GdnAlias;
                    }
                    continue;
                }
                const overlap = if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len;
                if (overlap) return error.Qwen4GdnAlias;
            };
            encoder.setPipeline(if (use_prefill) self.prefill_pipe.? else self.pipe);
            if (self.control == .repeat) @import("metal_control.zig").bind(encoder, repeat);
            for (views[0..7], 0..) |view, i| encoder.setBuffer(view.buffer, view.offset, i);
            encoder.setBytes(std.mem.asBytes(&p.eps), 7);
            const rows: c_int = @intCast(p.rows);
            encoder.setBytes(std.mem.asBytes(&rows), 8);
            for (views[7..], 9..) |view, i| encoder.setBuffer(view.buffer, view.offset, i);
            const head_offset: c_int = 0;
            encoder.setBytes(std.mem.asBytes(&head_offset), 12);
            const stride: u64 = @intCast(p.row_stride);
            encoder.setBytes(std.mem.asBytes(&stride), 14);
            const norm_round: u32 = if (p.weight_flags & 4 == 0) 1 else 0;
            encoder.setBytes(std.mem.asBytes(&norm_round), 15);
            const last_only = p.last_only and blk: {
                const raw = std.c.getenv("TF_QWEN4_GDN_LAST_ONLY");
                break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
            };
            if (p.collapse and p.rows > 1 and !last_only) return error.Qwen4GdnLeanRows;
            const conv_round: u32 = @as(u32, @intFromBool(p.weight_flags & 8 != 0)) | (@as(u32, @intFromBool(last_only)) << 1) | (@as(u32, @intFromBool(p.collapse)) << 2);
            encoder.setBytes(std.mem.asBytes(&conv_round), 16);
            encoder.dispatchGroups(metal.Size.of(p.values, 1, 1), metal.Size.of(1024, 1, 1));
            encoder.barrier();
        }
    };
}
