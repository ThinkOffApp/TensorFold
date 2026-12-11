//! Shared launch adapter instantiated in its owning core or native family module.
const std = @import("std");
pub fn Adapter(comptime wo: type, comptime mtl: type) type {
    return struct {
        pub const Control = enum(u3) { production, nan, repeat, tail, sums };
        pub const names = [_][]const u8{
            "tf_weight_only_projection",          "tf_weight_only_projection_bad_nan",  "tf_weight_only_projection_bad_repeat",
            "tf_weight_only_projection_bad_tail", "tf_weight_only_projection_bad_sums",
        };
        pub const View = struct {
            buffer: mtl.Buffer,
            offset: usize = 0,
            len: usize,
            fn range(v: View, device: mtl.Device) !wo.Range {
                if (v.buffer.deviceId() != device.id) return error.WeightOnlyContext;
                if (v.offset > v.buffer.length() or v.len > v.buffer.length() - v.offset) return error.WeightOnlyBuffer;
                return .{ .address = try std.math.add(usize, @intCast(v.buffer.gpuAddress()), v.offset), .len = v.len };
            }
        };
        pub fn source(a: std.mem.Allocator, header: []const u8, wrapper: []const u8, controls: bool) ![]u8 {
            const marker = "// TF_WEIGHT_ONLY_HEADER";
            if (std.mem.count(u8, wrapper, marker) != 1) return error.WeightOnlySource;
            const defined = try std.mem.concat(a, u8, &.{ if (controls) "#define TF_KERNEL_CONTRACT 1\n" else "", header });
            defer a.free(defined);
            return std.mem.replaceOwned(u8, a, wrapper, marker, defined);
        }
        pub const Kernels = struct {
            device: mtl.Device,
            pipes: [names.len]mtl.Pipeline = undefined,
            count: usize = 0,
            bf16_wide: ?mtl.Pipeline = null,
            bf16_deepk: ?mtl.Pipeline = null,
            bf16_wide_4r: ?mtl.Pipeline = null,
            bf16_deepk_4r: ?mtl.Pipeline = null,
            bf16_gemm_sg: ?mtl.Pipeline = null,
            bf16_gemm_sg32: ?mtl.Pipeline = null,
            mlx8_wide: ?mtl.Pipeline = null,
            mlx8_deepk: ?mtl.Pipeline = null,
            mlx8_wide_4r: ?mtl.Pipeline = null,
            mlx8_gemm_sg: ?mtl.Pipeline = null,
            mlx8_gemm_sg32: ?mtl.Pipeline = null,
            mlx8_gemm_sg64: ?mtl.Pipeline = null,
            mlx4_wide: ?mtl.Pipeline = null,
            mlx4_deepk: ?mtl.Pipeline = null,
            mlx4_wide_4r: ?mtl.Pipeline = null,
            mlx4_gemm_sg: ?mtl.Pipeline = null,
            mlx4_gemm_sg32: ?mtl.Pipeline = null,
            mlx4_gemm_sg64: ?mtl.Pipeline = null,
            pub fn load(device: mtl.Device, text: []const u8, controls: bool) !Kernels {
                const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
                defer lib.deinit();
                var out: Kernels = .{ .device = device };
                errdefer out.deinit();
                for (names[0..if (controls) names.len else 1]) |name| {
                    const pipe = try mtl.Pipeline.init(device, lib, name, false);
                    out.pipes[out.count] = pipe;
                    out.count += 1;
                    if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.WeightOnlyThreads;
                }
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemv_wide", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_wide = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemv_deepk", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.bf16_deepk = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemm_wide_4r", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_wide_4r = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemm_deepk_4r", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.bf16_deepk_4r = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemm_sg", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_gemm_sg = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_bf16_gemm_sg32", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.bf16_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemv_wide", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_wide = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemv_deepk", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx8_deepk = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemm_wide_4r", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_wide_4r = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemm_sg", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_gemm_sg = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemm_sg32", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx8_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx8_gemm_sg64", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx8_gemm_sg64 = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemv_wide", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_wide = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemv_deepk", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx4_deepk = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemm_wide_4r", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_wide_4r = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemm_sg", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_gemm_sg = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemm_sg32", false)) |p| {
                    if (p.maxThreads() >= 128 and p.simdWidth() == 32) out.mlx4_gemm_sg32 = p else p.deinit();
                } else |_| {}
                if (mtl.Pipeline.init(device, lib, "tf_wo_mlx4_gemm_sg64", false)) |p| {
                    if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.mlx4_gemm_sg64 = p else p.deinit();
                } else |_| {}
                return out;
            }
            /// The owner must drain its command buffers before releasing these pipelines.
            pub fn deinit(k: *Kernels) void {
                if (k.mlx4_gemm_sg64) |p| p.deinit();
                if (k.mlx4_gemm_sg32) |p| p.deinit();
                if (k.mlx4_gemm_sg) |p| p.deinit();
                if (k.mlx4_wide_4r) |p| p.deinit();
                if (k.mlx4_deepk) |p| p.deinit();
                if (k.mlx4_wide) |p| p.deinit();
                if (k.mlx8_gemm_sg64) |p| p.deinit();
                if (k.mlx8_gemm_sg32) |p| p.deinit();
                if (k.mlx8_gemm_sg) |p| p.deinit();
                if (k.mlx8_wide_4r) |p| p.deinit();
                if (k.mlx8_deepk) |p| p.deinit();
                if (k.mlx8_wide) |p| p.deinit();
                if (k.bf16_gemm_sg32) |p| p.deinit();
                if (k.bf16_gemm_sg) |p| p.deinit();
                if (k.bf16_deepk_4r) |p| p.deinit();
                if (k.bf16_wide_4r) |p| p.deinit();
                if (k.bf16_deepk) |p| p.deinit();
                if (k.bf16_wide) |p| p.deinit();
                for (k.pipes[0..k.count]) |pipe| pipe.deinit();
                k.* = undefined;
            }
            pub fn encode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View) !void {
                return k.testEncode(enc, p, x, w, s, b, out, .production, 0);
            }
            pub fn testEncode(k: *const Kernels, enc: mtl.ComputeEncoder, p: wo.Params, x: View, w: View, s: View, b: View, out: View, control: Control, repetition: c_int) !void {
                if (@backingInt(control) >= k.count) return error.WeightOnlyControl;
                if (enc.deviceId() != k.device.id) return error.WeightOnlyContext;
                const views = [_]View{ x, w, s, b, out };
                const ranges = [_]wo.Range{ try x.range(k.device), try w.range(k.device), try s.range(k.device), try b.range(k.device), try out.range(k.device) };
                try wo.buffers(p, ranges[0], ranges[1], ranges[2], ranges[3], ranges[4]);
                const fast_ok = control == .production and p.format == .bf16 and p.group == 64 and
                    @rem(p.k, 64) == 0 and ranges[1].address % 2 == 0 and blk: {
                    const raw = std.c.getenv("TF_WO_BF16_FAST");
                    break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
                };
                if (fast_ok) {
                    const n_u: usize = @intCast(p.n);
                    const k_u: usize = @intCast(p.k);
                    const rows_u: usize = @intCast(p.rows);
                    const use_sg = rows_u >= 16 and blk: {
                        // Opt-in (not bit-exact with the scalar path): unset keeps the reference replies.
                        const raw = std.c.getenv("TF_WO_BF16_SG");
                        break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else false;
                    };
                    if (use_sg) {
                        if (rows_u >= 32) if (k.bf16_gemm_sg32) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        };
                        if (k.bf16_gemm_sg) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    const use_tiled = rows_u > 1 and blk: {
                        const raw = std.c.getenv("TF_WO_BF16_TILED");
                        break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
                    };
                    if (k_u >= 1024 and k_u <= 16384 and n_u <= 512) {
                        if (use_tiled and n_u >= 64) {
                            if (k.bf16_deepk_4r) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of(n_u, (rows_u + 3) / 4, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (k.bf16_deepk) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of(n_u, rows_u, 1), mtl.Size.of(256, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    if (use_tiled) {
                        if (k.bf16_wide_4r) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                    if (k.bf16_wide) |pipe| {
                        enc.setPipeline(pipe);
                        for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                        enc.setBytes(std.mem.asBytes(&p), 5);
                        enc.setBytes(std.mem.asBytes(&repetition), 6);
                        enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, rows_u, 1), mtl.Size.of(128, 1, 1));
                        enc.barrier();
                        return;
                    }
                }
                // mlx8 (8-bit affine, BF16 scale/bias per 64): bit-exact multi-row tiled GEMM for prefill (rows > 1)
                // and multi-column GEMV for decode (rows == 1).
                if (control == .production and (p.format == .mlx8 or p.format == .mlx4) and p.group == 64 and p.scale_kind == .bf16 and
                    @rem(p.k, 64) == 0 and ranges[2].address % 2 == 0 and ranges[3].address % 2 == 0)
                {
                    const fast = if (std.c.getenv("TF_WO_MLX8_FAST")) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
                    if (fast) {
                        const four = p.format == .mlx4;
                        const n_u: usize = @intCast(p.n);
                        const k_u: usize = @intCast(p.k);
                        const rows_u: usize = @intCast(p.rows);
                        const use_tiled = rows_u > 1 and blk: {
                            const raw = std.c.getenv("TF_WO_MLX8_TILED");
                            break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else true;
                        };
                        if (rows_u == 1 and k_u >= 1024 and k_u <= 16384 and n_u <= 512) {
                            if (if (four) k.mlx4_deepk else k.mlx8_deepk) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of(n_u, rows_u, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        const use_sg = rows_u >= 16 and blk: {
                            // Opt-in (not bit-exact with the scalar path): unset keeps the reference replies.
                            const raw = std.c.getenv("TF_WO_MLX8_SG");
                            break :blk if (raw) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else false;
                        };
                        if (use_sg) {
                            const use_sg64 = rows_u >= 64 and blk64: {
                                const raw64 = std.c.getenv("TF_WO_MLX8_SG64");
                                break :blk64 if (raw64) |ptr| !std.mem.eql(u8, std.mem.span(ptr), "0") else false;
                            };
                            if (use_sg64) if (if (four) k.mlx4_gemm_sg64 else k.mlx8_gemm_sg64) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 63) / 64, 1), mtl.Size.of(256, 1, 1));
                                enc.barrier();
                                return;
                            };
                            if (rows_u >= 32) if (if (four) k.mlx4_gemm_sg32 else k.mlx8_gemm_sg32) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 31) / 32, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            };
                            if (if (four) k.mlx4_gemm_sg else k.mlx8_gemm_sg) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 63) / 64, (rows_u + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (use_tiled) {
                            if (if (four) k.mlx4_wide_4r else k.mlx8_wide_4r) |pipe| {
                                enc.setPipeline(pipe);
                                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                                enc.setBytes(std.mem.asBytes(&p), 5);
                                enc.setBytes(std.mem.asBytes(&repetition), 6);
                                enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, (rows_u + 3) / 4, 1), mtl.Size.of(128, 1, 1));
                                enc.barrier();
                                return;
                            }
                        }
                        if (if (four) k.mlx4_wide else k.mlx8_wide) |pipe| {
                            enc.setPipeline(pipe);
                            for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                            enc.setBytes(std.mem.asBytes(&p), 5);
                            enc.setBytes(std.mem.asBytes(&repetition), 6);
                            enc.dispatchGroups(mtl.Size.of((n_u + 15) / 16, rows_u, 1), mtl.Size.of(128, 1, 1));
                            enc.barrier();
                            return;
                        }
                    }
                }
                enc.setPipeline(k.pipes[@backingInt(control)]);
                for (views, 0..) |v, i| enc.setBuffer(v.buffer, v.offset, i);
                enc.setBytes(std.mem.asBytes(&p), 5);
                enc.setBytes(std.mem.asBytes(&repetition), 6);
                enc.dispatchGroups(mtl.Size.of((@as(usize, @intCast(p.n)) + 3) / 4, @intCast(p.rows), 1), mtl.Size.of(128, 1, 1));
                enc.barrier();
            }
        };
    };
}
