//! Metal kernels for MiniCPM5-15B-A2.5B (iPhone & macOS Apple Silicon GPU).
const std = @import("std");

pub const source: []const u8 = @embedFile("../../../kernels/metal/minicpm5/minicpm5.metal");

pub const RouteArgs = extern struct {
    experts: i32 = 160,
    topk: i32 = 16,
    ld: i32 = 160,
    round_bf16: i32 = 1,
    routed_scaling_factor: f32 = 3.66,
    eps: f32 = 1e-20,
};

pub const PrepArgs = extern struct {
    nq: u32 = 32,
    nkv: u32 = 2,
    hd: u32 = 128,
    start: u32 = 0,
    rows: u32 = 1,
    pw: u32 = 8704,
};

pub const AttnArgs = extern struct {
    nq: u32 = 32,
    nkv: u32 = 2,
    hd: u32 = 128,
    start: u32 = 0,
    rows: u32 = 1,
    pw: u32 = 8704,
    parts: u32 = 16,
    scale: f32 = 0.08838834764831845, // 1 / sqrt(128)
};

pub const EmbedArgs = extern struct {
    hidden: u32 = 2048,
    rows: u32 = 1,
};

pub const NormArgs = extern struct {
    hidden: u32 = 2048,
    rows: u32 = 1,
    eps: f32 = 1e-6,
};

pub const LinearArgs = extern struct {
    rows: u32 = 1,
    n: u32 = 2048,
    k: u32 = 2048,
    add_residual: u32 = 0,
    weight_q8: u32 = 0,
};

pub const CombineArgs = extern struct {
    hidden: u32 = 2048,
    topk: u32 = 16,
    rows: u32 = 1,
};

pub const default_parts: u32 = 16;

/// Compute full-RoPE inverse frequencies `1 / theta^(2i / hd)` in f32 (matches transformers).
pub fn fillInvFreq(out: []f32, theta: f64) void {
    const half = out.len;
    const hd_f: f64 = @floatFromInt(half * 2);
    for (0..half) |i| {
        const exp_val = @as(f64, @floatFromInt(i * 2)) / hd_f;
        out[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp_val));
    }
}

pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Buf = struct { buffer: metal.Buffer, offset: usize = 0 };

        device: metal.Device,
        route_pipe: metal.Pipeline,
        prep_pipe: metal.Pipeline,
        decode_fused_pipe: metal.Pipeline,
        decode_parts_pipe: metal.Pipeline,
        decode_merge_pipe: metal.Pipeline,
        prefill_flash16_pipe: metal.Pipeline,
        embed_pipe: metal.Pipeline,
        rms_norm_pipe: metal.Pipeline,
        linear_pipe: metal.Pipeline,
        linear_gemm_pipe: metal.Pipeline,
        linear_f32_pipe: metal.Pipeline,
        swiglu_pipe: metal.Pipeline,
        add_res_pipe: metal.Pipeline,
        combine_add_pipe: metal.Pipeline,

        pub fn load(device: metal.Device) !Self {
            const lib = try metal.Library.fromSource(device, source, metal.CompileOptions.mlx());
            defer lib.deinit();

            const route_pipe = try metal.Pipeline.init(device, lib, "minicpm5_route", false);
            errdefer route_pipe.deinit();
            const prep_pipe = try metal.Pipeline.init(device, lib, "minicpm5_attn_prep", false);
            errdefer prep_pipe.deinit();
            const decode_fused_pipe = try metal.Pipeline.init(device, lib, "minicpm5_attn_decode_fused", false);
            errdefer decode_fused_pipe.deinit();
            const decode_parts_pipe = try metal.Pipeline.init(device, lib, "minicpm5_attn_decode_parts", false);
            errdefer decode_parts_pipe.deinit();
            const decode_merge_pipe = try metal.Pipeline.init(device, lib, "minicpm5_attn_decode_merge_gate", false);
            errdefer decode_merge_pipe.deinit();
            const prefill_flash16_pipe = try metal.Pipeline.init(device, lib, "minicpm5_attn_prefill_flash16_sg", false);
            errdefer prefill_flash16_pipe.deinit();
            const embed_pipe = try metal.Pipeline.init(device, lib, "minicpm5_embed", false);
            errdefer embed_pipe.deinit();
            const rms_norm_pipe = try metal.Pipeline.init(device, lib, "minicpm5_rms_norm", false);
            errdefer rms_norm_pipe.deinit();
            const linear_pipe = try metal.Pipeline.init(device, lib, "minicpm5_bf16_linear", false);
            errdefer linear_pipe.deinit();
            const linear_gemm_pipe = try metal.Pipeline.init(device, lib, "minicpm5_linear_gemm", false);
            errdefer linear_gemm_pipe.deinit();
            const linear_f32_pipe = try metal.Pipeline.init(device, lib, "minicpm5_bf16_linear_f32", false);
            errdefer linear_f32_pipe.deinit();
            const swiglu_pipe = try metal.Pipeline.init(device, lib, "minicpm5_swiglu", false);
            errdefer swiglu_pipe.deinit();
            const add_res_pipe = try metal.Pipeline.init(device, lib, "minicpm5_add_residual", false);
            errdefer add_res_pipe.deinit();
            const combine_add_pipe = try metal.Pipeline.init(device, lib, "minicpm5_combine_add", false);
            errdefer combine_add_pipe.deinit();

            return .{
                .device = device,
                .route_pipe = route_pipe,
                .prep_pipe = prep_pipe,
                .decode_fused_pipe = decode_fused_pipe,
                .decode_parts_pipe = decode_parts_pipe,
                .decode_merge_pipe = decode_merge_pipe,
                .prefill_flash16_pipe = prefill_flash16_pipe,
                .embed_pipe = embed_pipe,
                .rms_norm_pipe = rms_norm_pipe,
                .linear_pipe = linear_pipe,
                .linear_gemm_pipe = linear_gemm_pipe,
                .linear_f32_pipe = linear_f32_pipe,
                .swiglu_pipe = swiglu_pipe,
                .add_res_pipe = add_res_pipe,
                .combine_add_pipe = combine_add_pipe,
            };
        }

        pub fn deinit(self: *Self) void {
            self.combine_add_pipe.deinit();
            self.add_res_pipe.deinit();
            self.swiglu_pipe.deinit();
            self.linear_f32_pipe.deinit();
            self.linear_gemm_pipe.deinit();
            self.linear_pipe.deinit();
            self.rms_norm_pipe.deinit();
            self.embed_pipe.deinit();
            self.prefill_flash16_pipe.deinit();
            self.decode_merge_pipe.deinit();
            self.decode_parts_pipe.deinit();
            self.decode_fused_pipe.deinit();
            self.prep_pipe.deinit();
            self.route_pipe.deinit();
            self.* = undefined;
        }

        pub fn encodeRoute(
            self: *const Self,
            enc: metal.ComputeEncoder,
            logits: Buf,
            bias: Buf,
            pick: Buf,
            weight: Buf,
            rows: u32,
            args: RouteArgs,
        ) void {
            enc.setPipeline(self.route_pipe);
            enc.setBuffer(logits.buffer, logits.offset, 0);
            enc.setBuffer(bias.buffer, bias.offset, 1);
            enc.setBuffer(pick.buffer, pick.offset, 2);
            enc.setBuffer(weight.buffer, weight.offset, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(metal.Size.of(rows, 1, 1), metal.Size.of(256, 1, 1));
        }

        pub fn encodeAttnPrep(
            self: *const Self,
            enc: metal.ComputeEncoder,
            proj: Buf,
            inv_freq: Buf,
            q_out: Buf,
            k_cache: Buf,
            v_cache: Buf,
            args: PrepArgs,
        ) void {
            enc.setPipeline(self.prep_pipe);
            enc.setBuffer(proj.buffer, proj.offset, 0);
            enc.setBuffer(inv_freq.buffer, inv_freq.offset, 1);
            enc.setBuffer(q_out.buffer, q_out.offset, 2);
            enc.setBuffer(k_cache.buffer, k_cache.offset, 3);
            enc.setBuffer(v_cache.buffer, v_cache.offset, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(metal.Size.of(args.nq + args.nkv, args.rows, 1), metal.Size.of(128, 1, 1));
        }

        pub fn encodeAttnDecodeFused(
            self: *const Self,
            enc: metal.ComputeEncoder,
            q: Buf,
            proj: Buf,
            k_cache: Buf,
            v_cache: Buf,
            out: Buf,
            args: AttnArgs,
        ) void {
            enc.setPipeline(self.decode_fused_pipe);
            enc.setBuffer(q.buffer, q.offset, 0);
            enc.setBuffer(proj.buffer, proj.offset, 1);
            enc.setBuffer(k_cache.buffer, k_cache.offset, 2);
            enc.setBuffer(v_cache.buffer, v_cache.offset, 3);
            enc.setBuffer(out.buffer, out.offset, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(metal.Size.of(args.nq, args.rows, 1), metal.Size.of(128, 1, 1));
        }

        pub fn encodeAttnDecodeSplit(
            self: *const Self,
            enc: metal.ComputeEncoder,
            q: Buf,
            proj: Buf,
            k_cache: Buf,
            v_cache: Buf,
            part_out: Buf,
            part_ml: Buf,
            out: Buf,
            args: AttnArgs,
        ) void {
            enc.setPipeline(self.decode_parts_pipe);
            enc.setBuffer(q.buffer, q.offset, 0);
            enc.setBuffer(k_cache.buffer, k_cache.offset, 1);
            enc.setBuffer(v_cache.buffer, v_cache.offset, 2);
            enc.setBuffer(part_out.buffer, part_out.offset, 3);
            enc.setBuffer(part_ml.buffer, part_ml.offset, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(metal.Size.of(args.parts, args.nq, args.rows), metal.Size.of(128, 1, 1));
            enc.barrier();

            enc.setPipeline(self.decode_merge_pipe);
            enc.setBuffer(part_out.buffer, part_out.offset, 0);
            enc.setBuffer(part_ml.buffer, part_ml.offset, 1);
            enc.setBuffer(proj.buffer, proj.offset, 2);
            enc.setBuffer(out.buffer, out.offset, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(metal.Size.of(args.nq, args.rows, 1), metal.Size.of(128, 1, 1));
        }

        pub fn encodeAttnPrefillFlash16(
            self: *const Self,
            enc: metal.ComputeEncoder,
            q: Buf,
            proj: Buf,
            k_cache: Buf,
            v_cache: Buf,
            out: Buf,
            args: AttnArgs,
        ) void {
            enc.setPipeline(self.prefill_flash16_pipe);
            enc.setBuffer(q.buffer, q.offset, 0);
            enc.setBuffer(proj.buffer, proj.offset, 1);
            enc.setBuffer(k_cache.buffer, k_cache.offset, 2);
            enc.setBuffer(v_cache.buffer, v_cache.offset, 3);
            enc.setBuffer(out.buffer, out.offset, 4);
            enc.setBytes(std.mem.asBytes(&args), 5);
            enc.dispatchGroups(metal.Size.of((args.rows + 15) / 16, args.nq, 1), metal.Size.of(128, 1, 1));
        }

        pub fn encodeEmbed(self: *const Self, enc: metal.ComputeEncoder, table: Buf, token_ids: Buf, out: Buf, args: EmbedArgs) void {
            enc.setPipeline(self.embed_pipe);
            enc.setBuffer(table.buffer, table.offset, 0);
            enc.setBuffer(token_ids.buffer, token_ids.offset, 1);
            enc.setBuffer(out.buffer, out.offset, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(metal.Size.of((args.hidden + 255) / 256, args.rows, 1), metal.Size.of(256, 1, 1));
        }

        pub fn encodeRmsNorm(self: *const Self, enc: metal.ComputeEncoder, x: Buf, w: Buf, out: Buf, args: NormArgs) void {
            enc.setPipeline(self.rms_norm_pipe);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(w.buffer, w.offset, 1);
            enc.setBuffer(out.buffer, out.offset, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(metal.Size.of(args.rows, 1, 1), metal.Size.of(256, 1, 1));
        }

        pub fn encodeLinear(self: *const Self, enc: metal.ComputeEncoder, x: Buf, w: Buf, res: Buf, out: Buf, args: LinearArgs) void {
            if (args.rows >= 2) {
                enc.setPipeline(self.linear_gemm_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(w.buffer, w.offset, 1);
                enc.setBuffer(res.buffer, res.offset, 2);
                enc.setBuffer(out.buffer, out.offset, 3);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(metal.Size.of((args.n + 31) / 32, (args.rows + 31) / 32, 1), metal.Size.of(128, 1, 1));
            } else {
                enc.setPipeline(self.linear_pipe);
                enc.setBuffer(x.buffer, x.offset, 0);
                enc.setBuffer(w.buffer, w.offset, 1);
                enc.setBuffer(res.buffer, res.offset, 2);
                enc.setBuffer(out.buffer, out.offset, 3);
                enc.setBytes(std.mem.asBytes(&args), 4);
                enc.dispatchGroups(metal.Size.of((args.n + 3) / 4, args.rows, 1), metal.Size.of(32, 1, 1));
            }
        }

        pub fn encodeLinearF32(self: *const Self, enc: metal.ComputeEncoder, x: Buf, w: Buf, out: Buf, args: LinearArgs) void {
            enc.setPipeline(self.linear_f32_pipe);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(w.buffer, w.offset, 1);
            enc.setBuffer(out.buffer, out.offset, 2);
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(metal.Size.of((args.n + 3) / 4, args.rows, 1), metal.Size.of(32, 1, 1));
        }

        pub fn encodeSwiGlu(self: *const Self, enc: metal.ComputeEncoder, gate: Buf, up: Buf, out: Buf, count: u32) void {
            enc.setPipeline(self.swiglu_pipe);
            enc.setBuffer(gate.buffer, gate.offset, 0);
            enc.setBuffer(up.buffer, up.offset, 1);
            enc.setBuffer(out.buffer, out.offset, 2);
            enc.setBytes(std.mem.asBytes(&count), 3);
            enc.dispatchGroups(metal.Size.of((count + 255) / 256, 1, 1), metal.Size.of(256, 1, 1));
        }

        pub fn encodeAddResidual(self: *const Self, enc: metal.ComputeEncoder, x: Buf, y: Buf, count: u32) void {
            enc.setPipeline(self.add_res_pipe);
            enc.setBuffer(x.buffer, x.offset, 0);
            enc.setBuffer(y.buffer, y.offset, 1);
            enc.setBytes(std.mem.asBytes(&count), 2);
            enc.dispatchGroups(metal.Size.of((count + 255) / 256, 1, 1), metal.Size.of(256, 1, 1));
        }

        pub fn encodeCombineAdd(self: *const Self, enc: metal.ComputeEncoder, y: Buf, weight: Buf, shared_y: Buf, x: Buf, args: CombineArgs) void {
            enc.setPipeline(self.combine_add_pipe);
            enc.setBuffer(y.buffer, y.offset, 0);
            enc.setBuffer(weight.buffer, weight.offset, 1);
            enc.setBuffer(shared_y.buffer, shared_y.offset, 2);
            enc.setBuffer(x.buffer, x.offset, 3);
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchGroups(metal.Size.of((args.hidden + 255) / 256, args.rows, 1), metal.Size.of(256, 1, 1));
        }
    };
}
