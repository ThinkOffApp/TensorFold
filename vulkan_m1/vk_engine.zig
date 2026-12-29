const std = @import("std");
const builtin = @import("builtin");
const qwen4 = @import("qwen4");
const cfg = qwen4.config;
const reader_mod = qwen4.reader;
const tensor_bytes = @import("tensor_bytes.zig");
const ngram = @import("hybrid_ngram");

const c = struct {
    pub const VK_PIPE_HC_WB_NORM: u32 = 0;
    pub const VK_PIPE_Q8_GEMV: u32 = 1;
    pub const VK_PIPE_BF16_GEMV: u32 = 2;
    pub const VK_PIPE_HC_UP_MIX: u32 = 3;
    pub const VK_PIPE_GDN_FRONT: u32 = 4;
    pub const VK_PIPE_GDN_RECUR: u32 = 5;
    pub const VK_PIPE_WRITEBACK: u32 = 6;
    pub const VK_PIPE_ROUTER_ROUTE: u32 = 7;
    pub const VK_PIPE_MOE_NVFP4: u32 = 8;
    pub const VK_PIPE_SWIGLU: u32 = 9;
    pub const VK_PIPE_SHARED_GUA: u32 = 10;
    pub const VK_PIPE_MOE_COMBINE: u32 = 11;
    pub const VK_PIPE_QSA_PREP: u32 = 12;
    pub const VK_PIPE_QSA_ATTN: u32 = 13;
    pub const VK_PIPE_PLE_GATE: u32 = 14;
    pub const VK_PIPE_PLE_CONV: u32 = 15;
    pub const VK_PIPE_ROUTER_LOGITS: u32 = 16;
    pub const VK_PIPE_ROUTE_TOPK: u32 = 17;
    pub const VK_PIPE_MOE_GATE_UP_SILU: u32 = 18;
    pub const VK_PIPE_ARGMAX_P1: u32 = 19;
    pub const VK_PIPE_ARGMAX_P2: u32 = 20;
    pub const VK_PIPE_Q8_GEMV_SN: u32 = 21;
    pub const VK_PIPE_Q8_GEMV_M2: u32 = 22;
    pub const VK_PIPE_Q8_GEMV_SN_M2: u32 = 23;
    pub const VK_PIPE_GDN_FRONT_M2: u32 = 24;
    pub const VK_PIPE_GDN_RECUR_M2: u32 = 25;
    pub const VK_PIPE_PLE_CONV_M2: u32 = 26;
    pub const VK_PIPE_MTP_PRE_NORM: u32 = 27;
    pub const VK_PIPE_MTP_ADD_FE: u32 = 28;
    pub const VK_PIPE_Q4_GEMV: u32 = 29;
    pub const VK_PIPE_Q4_GEMV_SN: u32 = 30;
    pub const VK_PIPE_Q4_GEMV_M2: u32 = 31;
    pub const VK_PIPE_Q4_GEMV_SN_M2: u32 = 32;
    pub const VK_PIPE_MOE_GATE_UP_SILU_M2: u32 = 33;
    pub const VK_PIPE_MOE_NVFP4_M2: u32 = 34;
    pub const VK_PIPE_SHARED_GUA_Q4: u32 = 35;
    pub const VK_PIPE_SHARED_GUA_Q4_M2: u32 = 36;
    pub const VK_PIPE_HC_UP_MIX_Q4: u32 = 37;
    pub const VK_PIPE_HC_UP_MIX_Q4_M2: u32 = 38;
    pub const VK_PIPE_ROUTER_LOGITS_M2: u32 = 39;
    pub const VK_PIPE_HC_WB_NORM_M2: u32 = 40;
    pub const VK_PIPE_BF16_GEMV_M2: u32 = 41;
    pub const VK_PIPE_MOE_COMBINE_M2: u32 = 42;
    pub const VK_PIPE_WRITEBACK_M2: u32 = 43;
    pub const VK_PIPE_COPY_U32: u32 = 44;
    pub const VK_PIPE_MOE_GATE_UP_SILU_MB: u32 = 45;
    pub const VK_PIPE_MOE_DOWN_MB: u32 = 46;
    pub const VK_PIPE_QSA_PREP_MB: u32 = 47;
    pub const VK_PIPE_QSA_ATTN_MB: u32 = 48;
    pub const VK_PIPE_Q4_GEMV_SN_MB: u32 = 49;
    pub const VK_PIPE_BF16_GEMV_MB: u32 = 50;
    pub const VK_PIPE_HC_UP_MIX_Q4_MB: u32 = 51;
    pub const VK_PIPE_ROUTER_LOGITS_MB: u32 = 52;
    pub const VK_PIPE_ROUTE_TOPK_MB: u32 = 53;
    pub const VK_PIPE_GDN_FRONT_MB: u32 = 54;
    pub const VK_PIPE_GDN_RECUR_MB: u32 = 55;
    pub const VK_PIPE_SHARED_GUA_Q4_MB: u32 = 56;
    pub const VK_PIPE_HEAD1B_PREP: u32 = 57;
    pub const VK_PIPE_HEAD1B_SCAN: u32 = 58;
    pub const VK_PIPE_HEAD1B_RESCORE: u32 = 59;
    pub const VK_PIPE_HEAD1B_ARGMAX: u32 = 60;
    pub const VK_PIPE_Q4_GEMV_SN4_MB: u32 = 61;
    pub const VK_PIPE_MOE_GATE_UP_SILU_MB_P1: u32 = 62;
    pub const VK_PIPE_MOE_GATE_UP_SILU_MB_P24: u32 = 63;
    pub const VK_PIPE_MOE_DOWN_MB_P1: u32 = 64;
    pub const VK_PIPE_MOE_DOWN_MB_P24: u32 = 65;

    pub const TfVkSpv = extern struct {
        words: [*]const u32,
        byte_len: usize,
        binding_count: u32,
        pc_bytes: u32,
    };

    pub extern "c" fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_open_arrays(pipes: [*]const TfVkSpv, pipe_count: u32, array_masks: [*]const u32, array_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_probe_limits(max_range: *u64, offset_align: *u64) i32;
    pub extern "c" fn tf_vk_l0_set_array(ctx: *anyopaque, pipe_id: u32, set_id: i32, binding: u32, buf_ids: [*]const i32, offsets: ?[*]const u64, ranges: ?[*]const u64, n: u32) i32;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_alloc_dedicated(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_alloc_placeholder(ctx: *anyopaque, bytes: usize, fallback_buf_id: i32) i32;
    pub extern "c" fn tf_vk_l0_release_buf(ctx: *anyopaque, buf_id: i32, fallback_buf_id: i32) c_int;
    pub extern "c" fn tf_vk_l0_restore_buf(ctx: *anyopaque, buf_id: i32, out_mapped: *?*anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_resize_buf(ctx: *anyopaque, buf_id: i32, new_bytes: usize, copy_bytes: usize, out_mapped: *?*anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_make_set_ranged(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, offsets: [*]const u64, ranges: [*]const u64, count: u32) i32;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_begin_aux(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_async(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_nowait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait_idle(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_thermal_status() c_int;
    pub extern "c" fn tf_hmx_init() c_int;
    pub extern "c" fn tf_hmx_ready() c_int;
    pub extern "c" fn tf_hmx_shutdown() void;
    pub extern "c" fn tf_hmx_pack_q4_from_vk(w_q4: [*]const u8, sc_bf16: [*]const u16, bi_bf16: [*]const u16, n_out: u32, k_in: u32) ?*anyopaque;
    pub extern "c" fn tf_hmx_free_weight(ptr: ?*anyopaque) void;
    pub extern "c" fn tf_hmx_gemm_q4_bf16(a_bf16: [*]const u16, a_stride: u32, b_q4: ?*const anyopaque, c_bf16: [*]u16, c_stride: u32, c_col_off: u32, m: u32, k: u32, n: u32) c_int;
};

const spv_hc_wb_norm align(4) = @embedFile("shaders/spv/hc_wb_norm.spv").*;
const spv_q8_gemv align(4) = @embedFile("shaders/spv/q8_gemv.spv").*;
const spv_bf16_gemv align(4) = @embedFile("shaders/spv/bf16_gemv.spv").*;
const spv_hc_up_mix align(4) = @embedFile("shaders/spv/hc_up_mix.spv").*;
const spv_gdn_front align(4) = @embedFile("shaders/spv/gdn_front.spv").*;
const spv_gdn_recur align(4) = @embedFile("shaders/spv/gdn_recur.spv").*;
const spv_writeback align(4) = @embedFile("shaders/spv/writeback.spv").*;
const spv_router_route align(4) = @embedFile("shaders/spv/router_route.spv").*;
const spv_moe_nvfp4 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32.spv").*;
const spv_moe_q2 align(4) = @embedFile("shaders/spv/moe_q2_tg32.spv").*;
const spv_moe_q2_4b align(4) = @embedFile("shaders/spv/moe_q2_tg32_4b.spv").*;
const spv_moe_q3 align(4) = @embedFile("shaders/spv/moe_q3_tg32.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/swiglu.spv").*;
const spv_shared_gua align(4) = @embedFile("shaders/spv/shared_gate_up_act.spv").*;
const spv_moe_combine align(4) = @embedFile("shaders/spv/moe_combine_shared.spv").*;
const spv_qsa_prep align(4) = @embedFile("shaders/spv/qsa_prep.spv").*;
const spv_qsa_attn align(4) = @embedFile("shaders/spv/qsa_attn.spv").*;
const spv_ple_gate align(4) = @embedFile("shaders/spv/ple_gate.spv").*;
const spv_ple_conv align(4) = @embedFile("shaders/spv/ple_conv.spv").*;
const spv_router_logits align(4) = @embedFile("shaders/spv/router_logits.spv").*;
const spv_route_topk align(4) = @embedFile("shaders/spv/route_topk.spv").*;
const spv_moe_gate_up_silu align(4) = @embedFile("shaders/spv/moe_gate_up_silu.spv").*;
const spv_moe_gate_up_silu_q2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2.spv").*;
const spv_moe_gate_up_silu_q2_4b align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_4b.spv").*;
const spv_moe_gate_up_silu_q3 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3.spv").*;
const spv_argmax_p1 align(4) = @embedFile("shaders/spv/argmax_p1.spv").*;
const spv_argmax_p2 align(4) = @embedFile("shaders/spv/argmax_p2.spv").*;
const spv_q8_gemv_sn align(4) = @embedFile("shaders/spv/q8_gemv_sn.spv").*;
const spv_q8_gemv_m2 align(4) = @embedFile("shaders/spv/q8_gemv_m2.spv").*;
const spv_q8_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q8_gemv_sn_m2.spv").*;
const spv_gdn_front_m2 align(4) = @embedFile("shaders/spv/gdn_front_m2.spv").*;
const spv_gdn_recur_m2 align(4) = @embedFile("shaders/spv/gdn_recur_m2.spv").*;
const spv_ple_conv_m2 align(4) = @embedFile("shaders/spv/ple_conv_m2.spv").*;
const spv_mtp_pre_norm align(4) = @embedFile("shaders/spv/mtp_pre_norm.spv").*;
const spv_mtp_add_fe align(4) = @embedFile("shaders/spv/mtp_add_fe.spv").*;
const spv_q4_gemv align(4) = @embedFile("shaders/spv/q4_gemv.spv").*;
const spv_q4_gemv_sn align(4) = @embedFile("shaders/spv/q4_gemv_sn.spv").*;
const spv_q4_gemv_m2 align(4) = @embedFile("shaders/spv/q4_gemv_m2.spv").*;
const spv_q4_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q4_gemv_sn_m2.spv").*;
const spv_moe_gate_up_silu_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_m2.spv").*;
const spv_moe_gate_up_silu_q2_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_m2.spv").*;
const spv_moe_gate_up_silu_q2_m2_4b align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_m2_4b.spv").*;
const spv_moe_gate_up_silu_q3_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3_m2.spv").*;
const spv_moe_nvfp4_m2 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32_m2.spv").*;
const spv_moe_q2_m2 align(4) = @embedFile("shaders/spv/moe_q2_tg32_m2.spv").*;
const spv_moe_q2_m2_4b align(4) = @embedFile("shaders/spv/moe_q2_tg32_m2_4b.spv").*;
const spv_moe_q3_m2 align(4) = @embedFile("shaders/spv/moe_q3_tg32_m2.spv").*;
const spv_shared_gua_q4 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4.spv").*;
const spv_shared_gua_q4_m2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_m2.spv").*;
const spv_hc_up_mix_q4 align(4) = @embedFile("shaders/spv/hc_up_mix_q4.spv").*;
const spv_hc_up_mix_q4_m2 align(4) = @embedFile("shaders/spv/hc_up_mix_q4_m2.spv").*;
const spv_router_logits_m2 align(4) = @embedFile("shaders/spv/router_logits_m2.spv").*;
const spv_hc_wb_norm_m2 align(4) = @embedFile("shaders/spv/hc_wb_norm_m2.spv").*;
const spv_bf16_gemv_m2 align(4) = @embedFile("shaders/spv/bf16_gemv_m2.spv").*;
const spv_moe_combine_m2 align(4) = @embedFile("shaders/spv/moe_combine_shared_m2.spv").*;
const spv_writeback_m2 align(4) = @embedFile("shaders/spv/writeback_m2.spv").*;
const spv_copy_u32 align(4) = @embedFile("shaders/spv/copy_u32.spv").*;
const spv_moe_gate_up_silu_q2_mb align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb.spv").*;
const spv_moe_gate_up_silu_q2_mb_4b align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb_4b.spv").*;
const spv_moe_gate_up_silu_q2_mb_4b_p1 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb_4b_p1.spv").*;
const spv_moe_gate_up_silu_q2_mb_4b_p24 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb_4b_p24.spv").*;
const spv_moe_q2_down_mb align(4) = @embedFile("shaders/spv/moe_q2_down_mb.spv").*;
const spv_moe_q2_down_mb_4b align(4) = @embedFile("shaders/spv/moe_q2_down_mb_4b.spv").*;
const spv_moe_q2_down_mb_4b_p1 align(4) = @embedFile("shaders/spv/moe_q2_down_mb_4b_p1.spv").*;
const spv_moe_q2_down_mb_4b_p24 align(4) = @embedFile("shaders/spv/moe_q2_down_mb_4b_p24.spv").*;
const spv_qsa_prep_mb align(4) = @embedFile("shaders/spv/qsa_prep_mb.spv").*;
const spv_qsa_attn_mb align(4) = @embedFile("shaders/spv/qsa_attn_mb.spv").*;
const spv_q4_gemv_sn_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn_mb.spv").*;
const spv_bf16_gemv_mb align(4) = @embedFile("shaders/spv/bf16_gemv_mb.spv").*;
const spv_hc_up_mix_q4_mb align(4) = @embedFile("shaders/spv/hc_up_mix_q4_mb.spv").*;
const spv_router_logits_mb align(4) = @embedFile("shaders/spv/router_logits_mb.spv").*;
const spv_route_topk_mb align(4) = @embedFile("shaders/spv/route_topk_mb.spv").*;
const spv_gdn_front_mb align(4) = @embedFile("shaders/spv/gdn_front_mb.spv").*;
const spv_gdn_recur_mb align(4) = @embedFile("shaders/spv/gdn_recur_mb.spv").*;
const spv_shared_gua_q4_mb align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_mb.spv").*;
const spv_head1b_prep align(4) = @embedFile("shaders/spv/head1b_prep.spv").*;
const spv_head1b_scan align(4) = @embedFile("shaders/spv/head1b_scan.spv").*;
const spv_head1b_rescore align(4) = @embedFile("shaders/spv/head1b_rescore.spv").*;
const spv_head1b_argmax align(4) = @embedFile("shaders/spv/head1b_argmax.spv").*;
const spv_q4_gemv_sn4_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn4_mb.spv").*;

// *_p: the same programs with the expert cache (and the output head) bound as arrays of parts, for phones whose
// maxStorageBufferRange is too small for the usual two or four banks (Adreno 750: 128 MB).
const spv_moe_nvfp4_p align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32_p.spv").*;
const spv_moe_nvfp4_m2_p align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32_m2_p.spv").*;
const spv_moe_q2_p align(4) = @embedFile("shaders/spv/moe_q2_tg32_p.spv").*;
const spv_moe_q2_m2_p align(4) = @embedFile("shaders/spv/moe_q2_tg32_m2_p.spv").*;
const spv_moe_q3_p align(4) = @embedFile("shaders/spv/moe_q3_tg32_p.spv").*;
const spv_moe_q3_m2_p align(4) = @embedFile("shaders/spv/moe_q3_tg32_m2_p.spv").*;
const spv_moe_gate_up_silu_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_p.spv").*;
const spv_moe_gate_up_silu_m2_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_m2_p.spv").*;
const spv_moe_gate_up_silu_q2_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_p.spv").*;
const spv_moe_gate_up_silu_q2_m2_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_m2_p.spv").*;
const spv_moe_gate_up_silu_q3_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3_p.spv").*;
const spv_moe_gate_up_silu_q3_m2_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3_m2_p.spv").*;
const spv_moe_gate_up_silu_q2_mb_p align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb_p.spv").*;
const spv_moe_q2_down_mb_p align(4) = @embedFile("shaders/spv/moe_q2_down_mb_p.spv").*;
const spv_head1b_rescore_p align(4) = @embedFile("shaders/spv/head1b_rescore_p.spv").*;

/// Elements of an array binding (TF_CACHE_PARTS in shaders/common.glsl).
const CACHE_PARTS: u32 = 32;

fn spv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

inline fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn roundBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

inline fn fp8E4M3(code: u8) f32 {
    const e: u32 = (code >> 3) & 15;
    const m: u32 = code & 7;
    if (e == 15 and m == 7) return @bitCast(@as(u32, 0x7fc0_0000));
    const sign: u32 = @as(u32, code & 128) << 24;
    if (e == 0) {
        const v: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
        return @bitCast(@as(u32, @bitCast(v)) | sign);
    }
    return @bitCast(sign | ((e + 120) << 23) | (m << 20));
}

fn quantizeQ8Rows(src_bf16: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const groups_per_row = k / 64;
    const total_groups = rows * groups_per_row;
    for (0..total_groups) |g| {
        const base = g * 64;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf(std.mem.readInt(u16, src_bf16[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 255.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..64) |i| {
            const qf = @round((vals[i] - bi_f) * inv);
            const clamped = @min(@max(qf, 0.0), 255.0);
            w_out[base + i] = @intFromFloat(clamped);
        }
    }
}

const VkBuf = struct {
    id: i32,
    ptr: [*]u8,
    len: usize,

    fn alloc(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, bytes, &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }
    fn allocDedicated(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc_dedicated(vk, bytes, &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }
    fn allocPlaceholder(vk: *anyopaque, bytes: usize, fallback_id: i32) !VkBuf {
        const id = c.tf_vk_l0_alloc_placeholder(vk, bytes, fallback_id);
        if (id < 0) return error.VkAllocFailed;
        return .{ .id = id, .ptr = undefined, .len = bytes };
    }
    pub fn asU16(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asF32(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asU32(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

const Q8Mat = struct { n: u32, k: u32, w: VkBuf, s: VkBuf, b: VkBuf };

/// The output head: one binding of the whole matrix, or row chunks that each fit a small maxStorageBufferRange.
const LmSets = struct {
    const MAX = 16;
    count: u32 = 0,
    /// Rows per chunk (the last one may have fewer).
    per: u32 = 0,
    set: [MAX]i32 = @splat(-1),

    /// `limit` 0: one binding.
    fn make(vk: *anyopaque, pipe: u32, x_id: i32, m: Q8Mat, y_id: i32, limit: usize, off_align: usize) !LmSets {
        const ids = [_]i32{ x_id, m.w.id, m.s.id, m.b.id, y_id };
        var out: LmSets = .{};
        if (limit == 0) {
            out.count = 1;
            out.per = m.n;
            out.set[0] = c.tf_vk_l0_make_set(vk, pipe, &ids, 5);
            return out;
        }
        const w_row: usize = m.w.len / m.n;
        const s_row: usize = m.s.len / m.n;
        // Whole workgroups (16 rows) and aligned offsets.
        var per: usize = (limit / @max(w_row, s_row)) / 256 * 256;
        while (per > 0 and ((per * w_row) % off_align != 0 or (per * s_row) % off_align != 0)) per -= 256;
        if (per == 0 or (m.n + per - 1) / per > MAX) return error.VkBindingLimit;
        out.per = @intCast(per);
        var row0: usize = 0;
        while (row0 < m.n) : (row0 += per) {
            const rows = @min(per, m.n - row0);
            const offs = [_]u64{ 0, row0 * w_row, row0 * s_row, row0 * s_row, 0 };
            const rngs = [_]u64{ 0, rows * w_row, rows * s_row, rows * s_row, 0 };
            const sid = c.tf_vk_l0_make_set_ranged(vk, pipe, &ids, &offs, &rngs, 5);
            if (sid < 0) return error.VkAllocFailed;
            out.set[out.count] = sid;
            out.count += 1;
        }
        return out;
    }

    /// Dispatches the first pc.n rows (gy token groups), then one barrier.
    fn dispatch(l: *const LmSets, vk: *anyopaque, pipe: u32, pc: anytype, gy: u32) void {
        const bytes: u32 = @sizeOf(@TypeOf(pc));
        if (l.count == 1) return c.tf_vk_l0_dispatch(vk, pipe, l.set[0], &pc, bytes, (pc.n + 15) / 16, gy, 1);
        for (0..l.count) |i| {
            const row0: u32 = @as(u32, @intCast(i)) * l.per;
            if (row0 >= pc.n) break;
            var p = pc;
            p.n = @min(l.per, pc.n - row0);
            p.out_off = pc.out_off + row0;
            c.tf_vk_l0_dispatch_nb(vk, pipe, l.set[i], &p, bytes, (p.n + 15) / 16, gy, 1);
        }
        c.tf_vk_l0_barrier(vk);
    }
};

fn loadQ8Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    const drop_mid = elems >= 16 * 1024 * 1024;
    var row: usize = 0;
    var chunk_i: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        quantizeQ8Rows(raw, wb.ptr[row * k ..][0 .. take * k], sb.asU16()[row * gpr ..][0 .. take * gpr], bb.asU16()[row * gpr ..][0 .. take * gpr], take, k);
        row += take;
        chunk_i += 1;
        if (drop_mid and (chunk_i & 3) == 0) {
            for (r.checkpoint.files.items) |*f| f.release(std.heap.page_allocator);
        }
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadBf16(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, scratch: []u8) !VkBuf {
    const bytes = elems * 2;
    const b = try VkBuf.alloc(vk, bytes);
    const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
    @memcpy(b.ptr[0..bytes], raw);
    return b;
}

fn loadQ4Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems / 2);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    const drop_mid = elems >= 16 * 1024 * 1024;
    var row: usize = 0;
    var chunk_i: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        const ng = take * gpr;
        const w_out = wb.ptr[row * (k / 2) ..][0 .. take * (k / 2)];
        const sc_out = sb.asU16()[row * gpr ..][0..ng];
        const bi_out = bb.asU16()[row * gpr ..][0..ng];
        for (0..ng) |g| {
            const base = g * 64;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            var vals: [64]f32 = undefined;
            for (0..64) |i| {
                const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
                vals[i] = v;
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            const span = hi - lo;
            const scale = if (span > 0) span / 15.0 else 0.0;
            const sc_bf = roundBf16(scale);
            const bi_bf = roundBf16(lo);
            sc_out[g] = sc_bf;
            bi_out[g] = bi_bf;
            const sc_f = bf(sc_bf);
            const bi_f = bf(bi_bf);
            const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
            const wbase = base / 2;
            var i: usize = 0;
            while (i < 64) : (i += 2) {
                const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
                const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
                w_out[wbase + (i / 2)] = q0 | (q1 << 4);
            }
        }
        row += take;
        chunk_i += 1;
        if (drop_mid and (chunk_i & 3) == 0) {
            for (r.checkpoint.files.items) |*f| f.release(std.heap.page_allocator);
        }
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseChunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (use_q4) return loadQ4Chunked(vk, r, name, n, k, scratch);
    return loadQ8Chunked(vk, r, name, n, k, scratch);
}

fn loadF32Vec(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, add_one: bool, scratch: []u8) !VkBuf {
    const entry = r.header.get(name) orelse return error.MissingTensor;
    const b = try VkBuf.alloc(vk, elems * 4);
    const dst = b.asF32();
    if (entry.dtype == .f32) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 4, scratch[0 .. elems * 4]);
        for (0..elems) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else if (entry.dtype == .bf16) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 2, scratch[0 .. elems * 2]);
        for (0..elems) |i| {
            const v = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else return error.UnsupportedDtype;
    return b;
}

fn lookupPleRow(r: *reader_mod.Reader, stem: []const u8, row_in: usize, out: []u16, weight_scale: f32) !void {
    var name_buf: [200]u8 = undefined;
    var id = row_in;
    const first_name = try std.fmt.bufPrint(&name_buf, "{s}.shard_0.weight", .{stem});
    const first = r.header.get(first_name) orelse return error.MissingTensor;
    var shard = id / first.shape[0];
    id -= shard * first.shape[0];
    var wn = try std.fmt.bufPrint(&name_buf, "{s}.shard_{d}.weight", .{ stem, shard });
    var t = r.header.get(wn) orelse return error.TokenOutOfRange;
    while (id >= t.shape[0]) {
        id -= t.shape[0];
        shard += 1;
        wn = try std.fmt.bufPrint(&name_buf, "{s}.shard_{d}.weight", .{ stem, shard });
        t = r.header.get(wn) orelse return error.TokenOutOfRange;
    }
    var tmp: [512]u8 = undefined;
    const raw = try tensor_bytes.slice(r, wn, id * out.len, out.len, tmp[0..out.len]);
    for (out, 0..) |*dst, i| {
        dst.* = roundBf16(fp8E4M3(raw[i]) * weight_scale);
    }
}

const ProjLoc = struct {
    file_idx: u16 = 0xffff,
    w_off: u64 = 0,
    s_off: u64 = 0,
    g_off: u64 = 0,
    gs_val: f32 = 0.0,
    has_gs: bool = false,
};

const MissProj = struct { layer: usize, eid: u32, pslot: usize, proj_idx: u8, chunk_idx: u8 = 0, is_stage: bool = false };
const PleShardLoc = struct { fd: std.c.fd_t = -1, use_odirect: bool = false, base: u64 = 0, rows: usize = 0 };
const PleJob = struct { fd: std.c.fd_t = -1, use_odirect: bool = false, is_raw: bool = false, off: u64 = 0, len: u32 = 0, dst: [*]u8 = undefined };

fn futexWait(ptr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime builtin.os.tag.isDarwin()) {
        // Host test builds (MoltenVK); the phone build takes the Linux branch.
        _ = std.c.__ulock_wait(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &ptr.raw, expected, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall4(.futex, @intFromPtr(&ptr.raw), 128, expected, 0); // FUTEX_WAIT_PRIVATE
}

fn futexWakeAll(ptr: *std.atomic.Value(u32)) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .WAKE_ALL = true, .NO_ERRNO = true }, &ptr.raw, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall3(.futex, @intFromPtr(&ptr.raw), 129, 0x7fffffff); // FUTEX_WAKE_PRIVATE
}

// O_DIRECT open; -1 where the platform has no O_DIRECT (macOS host builds) or where direct reads return
// wrong data (checked at open), which falls back to pread.
const openDirect = @import("vk_direct_io.zig").openDirect;

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pwriteAll(fd: std.c.fd_t, src: []const u8, off: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const n = std.c.pwrite(fd, src.ptr + done, src.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

const Q2_PACK_MAGIC = "TFVQ2PK1".*;
const Q2_PACK_VERSION: u32 = 1;
const Q2_PACK_HEADER_BYTES: usize = 4096;

fn envBoolQ2Pack() bool {
    if (std.c.getenv("TF_VK_Q2_PACK")) |ep| {
        const sv = std.mem.span(ep);
        return sv.len > 0 and sv[0] != '0';
    }
    return false;
}

fn preadAligned(fd: std.c.fd_t, dst: []u8, off: u64, scratch: []align(4096) u8) bool {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + dst.len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return false;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) {
            if (done >= need) break;
            return false;
        }
        done += @intCast(n);
    }
    @memcpy(dst, scratch[lead..][0..dst.len]);
    return true;
}

const FP4_BYTE_TO_Q2_NIB: [256]u8 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]u8 = undefined;
    for (0..256) |b| {
        const lo: u8 = @intCast(b & 0xF);
        const hi: u8 = @intCast((b >> 4) & 0xF);
        const q_lo: u8 = if (lo < 8) (if (lo < 5) 0 else 1) else (if (lo < 13) 2 else 3);
        const q_hi: u8 = if (hi < 8) (if (hi < 5) 0 else 1) else (if (hi < 13) 2 else 3);
        t[b] = q_lo | (q_hi << 2);
    }
    break :blk t;
};

const FP4_NIB_TO_Q3 = [16]u32{ 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 6, 6, 7 };

fn transcodeFp4ToQ3(dst: []u8, src: []const u8) void {
    const groups = dst.len / 3;
    for (0..groups) |g| {
        const s = src[g * 4 ..];
        const v: u32 = FP4_NIB_TO_Q3[s[0] & 0xF] |
            (FP4_NIB_TO_Q3[s[0] >> 4] << 3) |
            (FP4_NIB_TO_Q3[s[1] & 0xF] << 6) |
            (FP4_NIB_TO_Q3[s[1] >> 4] << 9) |
            (FP4_NIB_TO_Q3[s[2] & 0xF] << 12) |
            (FP4_NIB_TO_Q3[s[2] >> 4] << 15) |
            (FP4_NIB_TO_Q3[s[3] & 0xF] << 18) |
            (FP4_NIB_TO_Q3[s[3] >> 4] << 21);
        dst[g * 3] = @truncate(v);
        dst[g * 3 + 1] = @truncate(v >> 8);
        dst[g * 3 + 2] = @truncate(v >> 16);
    }
}

pub fn envExpBits() u8 {
    if (std.c.getenv("TF_VK_EXP_BITS")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0) {
            if (sv[0] == '2') return 2;
            if (sv[0] == '3') return 3;
            return 4;
        }
    }
    if (std.c.getenv("TF_VK_EXP_Q3")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 3;
    }
    if (std.c.getenv("TF_VK_EXP_Q2")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 2;
    }
    return 4;
}

fn transcodeFp4ToQ2(dst: []u8, src: []const u8) void {
    for (0..dst.len) |i| {
        dst[i] = FP4_BYTE_TO_Q2_NIB[src[i * 2]] | (FP4_BYTE_TO_Q2_NIB[src[i * 2 + 1]] << 4);
    }
}

fn preadAlignedIntoScratch(fd: std.c.fd_t, len: usize, off: u64, scratch: []align(4096) u8) ?[]const u8 {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return null;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return null;
        }
        if (n == 0) {
            if (done >= need) break;
            return null;
        }
        done += @intCast(n);
    }
    return scratch[lead..][0..len];
}

const ExpertCache = struct {
    const max_bg_workers: usize = 15;
    const max_shards: usize = 64;
    const max_stage_slots: usize = 4;
    const scratch_bytes: usize = 540 * 1024;

    slots: u32,
    full_slots: u32,
    half_slots: u32,
    n_banks: u32 = 2,
    shrunk: bool = false,
    /// Not 0: the weights are in n_parts buffers of half_slots slots, each within the phone's maxStorageBufferRange.
    n_parts: u32 = 0,
    w_parts: [CACHE_PARTS]VkBuf = undefined,
    exp_bits: u8 = 4,
    w_stride: u32,
    s_stride: u32,
    gate_w: u32,
    up_w: u32,
    down_w: u32,
    gate_s: u32,
    up_s: u32,
    down_s: u32,
    b_w0: VkBuf,
    b_w1: VkBuf,
    b_w2: VkBuf,
    b_w3: VkBuf,
    b_s: VkBuf,
    b_gs_gate: VkBuf,
    b_gs_up: VkBuf,
    b_gs_down: VkBuf,
    b_slot_map: VkBuf,
    b_union: VkBuf,
    last_protected_m2: [32]i32 = @splat(-1),
    last_protected_m2_cnt: usize = 0,
    key_to_slot: [41 * 256]i32,
    heat: [41 * 256]u32 = @splat(0),
    heat_here: usize = 0,
    evict_lfu: bool = true,
    pin_l40: bool = false,
    /// Percent of an expert's use count kept per round (TF_VK_HEAT_KEEP, 0-99).
    heat_keep: u64 = 90,
    /// TF_VK_ROUTE_TRACE=<file>: every expert request in order, for replaying cache rules off the phone.
    trace_fd: std.c.fd_t = -1,
    trace_wts: ?[*]const f32 = null,
    mtp_sidecar_fd: std.c.fd_t = -1,
    has_mtp_sidecar: bool = false,
    slot_key: []i32,
    lru_prev: []i32,
    lru_next: []i32,
    lru_head: i32,
    lru_tail: i32,
    hits: u64 = 0,
    misses: u64 = 0,
    l40_hits: u64 = 0,
    l40_misses: u64 = 0,
    // Experts read from flash by any path (demand, union, prefetch, staging, chunk).
    loads: u64 = 0,
    stage_w: []u8 = &.{},
    stage_s: []u8 = &.{},
    stage_gs: [max_stage_slots][3]f32 = @splat(.{ 0, 0, 0 }),
    stage_key: [max_stage_slots]i32 = @splat(-1),
    stage_count: usize = 0,
    r_ptr: ?*reader_mod.Reader = null,
    n_shards: usize = 0,
    buf_fds: [max_shards]std.c.fd_t = @splat(-1),
    dir_fds: [max_shards]std.c.fd_t = @splat(-1),
    use_odirect: [max_shards]bool = @splat(false),
    q2_pack_buf_fd: std.c.fd_t = -1,
    q2_pack_dir_fd: std.c.fd_t = -1,
    q2_pack_odirect: bool = false,
    q2_pack_rec_stride: u32 = 0,
    q2_pack_layers: u32 = 0,
    proj_locs: []ProjLoc = &.{},
    worker_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    pack_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    miss_jobs: [512]MissProj = undefined,
    pf_jobs: [96]MissProj = undefined,
    ple_jobs: [96]PleJob = undefined,
    ple_lut: [256]u16 = @splat(0),
    job_kind: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    io_chunks: usize = 2,
    n_jobs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    job_state: std.atomic.Value(u64) = std.atomic.Value(u64).init(0xFFFF_FFFF),
    cur_gen: u32 = 0,
    done_cnt: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    io_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    n_bg: usize = 7,
    // Decoupled async prefetch state (TF_VK_ASYNC_PF=1):
    pf_active: bool = false,
    pf_count: usize = 0,
    pf_n_jobs: usize = 0,
    pf_keys: [8]usize = @splat(0),
    pf_old_keys: [8]i32 = @splat(-1),
    pf_slots: [8]i32 = @splat(-1),
    pf_job_start: [8]u32 = @splat(0),
    pf_job_end: [8]u32 = @splat(0),
    pf_published: [8]bool = @splat(false),
    pf_needed: [8]bool = @splat(false),
    pf_job_owner: [96]u8 = @splat(0),
    // 0 = QUEUED, 1 = RUNNING (worker writing slot), 2 = CANCELLED_CLEAN (slot untouched, old_key restored)
    pf_state: [8]std.atomic.Value(u8) = .{
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
    },
    pf_cancel: [8]std.atomic.Value(u8) = .{
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
    },
    pf_jobs_done: [8]std.atomic.Value(u8) = .{
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
        std.atomic.Value(u8).init(0), std.atomic.Value(u8).init(0),
    },
    pf_jobs_ok: [8]std.atomic.Value(u8) = .{
        std.atomic.Value(u8).init(1), std.atomic.Value(u8).init(1),
        std.atomic.Value(u8).init(1), std.atomic.Value(u8).init(1),
        std.atomic.Value(u8).init(1), std.atomic.Value(u8).init(1),
        std.atomic.Value(u8).init(1), std.atomic.Value(u8).init(1),
    },
    pf_stat_ready: u64 = 0,
    pf_stat_inflight: u64 = 0,
    pf_stat_cancelled: u64 = 0,
    pf_stat_join_ns: u64 = 0,
    pf_stat_retry_ok: u64 = 0,
    pf_stat_retry_fail: u64 = 0,
    test_fail_pf_left: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    test_fail_pf_retry: bool = false,
    // Slots the chunked prefill holds for the current layer; eviction skips them. Empty when chunking is off.
    pinned: []bool = &.{},
    workers: [max_bg_workers]?std.Thread = @splat(null),

    fn startWorkers(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, r: *reader_mod.Reader) !void {
        ec.r_ptr = r;
        if (std.c.getenv("TF_VK_TEST_FAIL_PF")) |e| {
            const n = std.fmt.parseInt(u32, std.mem.span(e), 10) catch 0;
            ec.test_fail_pf_left.store(n, .release);
        }
        if (std.c.getenv("TF_VK_TEST_FAIL_PF_RETRY")) |e| {
            ec.test_fail_pf_retry = (e[0] == '1');
        }
        var total_th: usize = 8;
        if (std.c.getenv("TF_VK_IO_THREADS")) |e| {
            total_th = @max(@as(usize, 1), @min(@as(usize, 16), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 8));
        }
        var want_odirect = true;
        if (std.c.getenv("TF_VK_IO_MODE")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "pread")) want_odirect = false;
        }
        if (std.c.getenv("TF_VK_ROUTE_TRACE")) |e| ec.trace_fd = std.c.open(e, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (std.c.getenv("TF_VK_HEAT_KEEP")) |e| ec.heat_keep = @min(@as(u64, 99), std.fmt.parseInt(u64, std.mem.span(e), 10) catch 90);
        if (std.c.getenv("TF_VK_EVICT")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "lru")) ec.evict_lfu = false;
        }
        if (std.c.getenv("TF_VK_PIN_L40")) |e| {
            const s = std.mem.span(e);
            if (s.len > 0 and s[0] != '0') ec.pin_l40 = true;
        }
        if (std.c.getenv("TF_VK_IO_CHUNKS")) |e| {
            ec.io_chunks = @max(@as(usize, 1), @min(@as(usize, 2), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 2));
        }
        const files = r.checkpoint.files.items;
        ec.n_shards = @min(files.len, max_shards);
        var any_odirect = false;
        for (0..ec.n_shards) |i| {
            ec.buf_fds[i] = files[i].file.handle;
            if (want_odirect) {
                const fd = openDirect(files[i].path.ptr);
                if (fd >= 0) {
                    ec.dir_fds[i] = fd;
                    ec.use_odirect[i] = true;
                    any_odirect = true;
                } else {
                    ec.dir_fds[i] = ec.buf_fds[i];
                }
            }
        }
        ec.proj_locs = try a.alloc(ProjLoc, 41 * 256 * 3);
        @memset(ec.proj_locs, .{});
        var name_buf: [160]u8 = undefined;
        const pnames = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
        for (0..40) |L| {
            for (0..256) |eid| {
                for (0..3) |pidx| {
                    const wn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ L, eid, pnames[pidx] }) catch continue;
                    var loc: ProjLoc = .{};
                    for (0..ec.n_shards) |fi| {
                        if (files[fi].names.get(wn)) |ew| {
                            loc.file_idx = @intCast(fi);
                            loc.w_off = files[fi].data + ew.begin;
                            const sn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ L, eid, pnames[pidx] }) catch break;
                            if (files[fi].names.get(sn)) |es| loc.s_off = files[fi].data + es.begin;
                            const gn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ L, eid, pnames[pidx] }) catch break;
                            if (files[fi].names.get(gn)) |eg| loc.g_off = files[fi].data + eg.begin;
                            break;
                        }
                    }
                    ec.proj_locs[(L * 256 + eid) * 3 + pidx] = loc;
                }
            }
        }
        // Optional layer 40: mtp_experts_nvfp4.safetensors sidecar
        if (ec.n_shards < max_shards) {
            const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch null;
            defer if (sc_path) |p| a.free(p);
            if (sc_path) |p| {
                const bfd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY });
                if (bfd >= 0) {
                    var hdr_len_buf: [8]u8 = undefined;
                    if (preadAll(bfd, &hdr_len_buf, 0)) {
                        const hlen = std.mem.readInt(u64, &hdr_len_buf, .little);
                        const base_off: u64 = 8 + hlen;
                        const fi = ec.n_shards;
                        ec.n_shards += 1;
                        ec.buf_fds[fi] = bfd;
                        ec.mtp_sidecar_fd = bfd;
                        if (want_odirect) {
                            const dfd = openDirect(p.ptr);
                            if (dfd >= 0) {
                                ec.dir_fds[fi] = dfd;
                                ec.use_odirect[fi] = true;
                                any_odirect = true;
                            } else {
                                ec.dir_fds[fi] = bfd;
                            }
                        }
                        const w_sz: u64 = (@as(u64, ec.gate_w) * 4) / @as(u64, ec.exp_bits);
                        const s_sz: u64 = ec.gate_s;
                        const p_stride: u64 = w_sz + s_sz + 4;
                        const e_stride: u64 = 3 * p_stride;
                        for (0..256) |eid| {
                            for (0..3) |pidx| {
                                const poff = base_off + @as(u64, eid) * e_stride + @as(u64, pidx) * p_stride;
                                ec.proj_locs[(40 * 256 + eid) * 3 + pidx] = .{
                                    .file_idx = @intCast(fi),
                                    .w_off = poff,
                                    .s_off = poff + w_sz,
                                    .g_off = poff + w_sz + s_sz,
                                };
                            }
                        }
                        ec.has_mtp_sidecar = true;
                    } else {
                        _ = std.c.close(bfd);
                    }
                }
            }
        }
        if (any_odirect or ec.exp_bits != 4) {
            for (0..total_th) |ti| {
                ec.worker_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), scratch_bytes);
            }
        }
        if (ec.exp_bits == 2 and envBoolQ2Pack()) {
            ec.tryOpenOrBuildQ2Pack(a, dir, total_th, want_odirect);
        }
        ec.stage_w = try a.alloc(u8, max_stage_slots * ec.w_stride);
        ec.stage_s = try a.alloc(u8, max_stage_slots * ec.s_stride);
        ec.n_bg = total_th - 1;
        for (0..ec.n_bg) |i| {
            ec.workers[i] = try std.Thread.spawn(.{}, workerMain, .{ ec, i + 1 });
        }
    }

    fn computeQ2PackSourceSig(ec: *const ExpertCache) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const mix = struct {
            fn f(state: *u64, bytes: []const u8) void {
                for (bytes) |b| {
                    state.* ^= b;
                    state.* *%= 0x100000001b3;
                }
            }
        }.f;
        var meta: [24]u8 = undefined;
        std.mem.writeInt(u32, meta[0..4], @intCast(ec.n_shards), .little);
        std.mem.writeInt(u32, meta[4..8], if (ec.has_mtp_sidecar) 1 else 0, .little);
        std.mem.writeInt(u32, meta[8..12], ec.gate_w, .little);
        std.mem.writeInt(u32, meta[12..16], ec.down_w, .little);
        std.mem.writeInt(u32, meta[16..20], ec.gate_s, .little);
        std.mem.writeInt(u32, meta[20..24], ec.down_s, .little);
        mix(&h, &meta);
        var sample_buf: [4096]u8 = undefined;
        var sz_buf: [8]u8 = undefined;
        for (0..ec.n_shards) |i| {
            const fd = ec.buf_fds[i];
            const sz_raw = std.c.lseek(fd, 0, std.c.SEEK.END);
            const sz: u64 = if (sz_raw > 0) @intCast(sz_raw) else 0;
            std.mem.writeInt(u64, &sz_buf, sz, .little);
            mix(&h, &sz_buf);
            // Sample 16 evenly-spaced 4 KB slices across the full shard (header, interior weights, tail)
            // so same-size shard replacements (e.g. abliterated weights) always invalidate stale packs.
            if (sz > 0) {
                const n_samples: u64 = 16;
                for (0..n_samples) |si| {
                    const max_off: u64 = if (sz > sample_buf.len) sz - sample_buf.len else 0;
                    const off: u64 = if (n_samples > 1) (max_off * si) / (n_samples - 1) else 0;
                    const want: usize = @intCast(@min(@as(u64, sample_buf.len), sz - off));
                    if (preadAll(fd, sample_buf[0..want], off)) mix(&h, sample_buf[0..want]);
                }
            }
        }
        return h;
    }

    fn tryOpenOrBuildQ2Pack(ec: *ExpertCache, a: std.mem.Allocator, model_dir: []const u8, total_th: usize, want_odirect: bool) void {
        // TF_VK_Q2_PACK_DIR: a folder for the packed file other than the model's. On Android the model is on shared
        // storage (FUSE), where direct reads may return zeros and are then off; the app's internal storage has them.
        const dir: []const u8 = if (std.c.getenv("TF_VK_Q2_PACK_DIR")) |ep| (if (std.mem.span(ep).len > 0) std.mem.span(ep) else model_dir) else model_dir;
        const n_layers: u32 = if (ec.has_mtp_sidecar) 41 else 40;
        const rec_stride: u32 = (ec.w_stride + ec.s_stride + 12 + 4095) & ~@as(u32, 4095);
        const expected_size: u64 = Q2_PACK_HEADER_BYTES + @as(u64, n_layers) * 256 * @as(u64, rec_stride);
        const sig = ec.computeQ2PackSourceSig();

        const pack_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin", .{dir}, 0) catch return;
        defer a.free(pack_path);

        var need_build = true;
        var bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
        if (bfd >= 0) {
            var hdr: [40]u8 = undefined;
            const fsz_raw = std.c.lseek(bfd, 0, std.c.SEEK.END);
            const fsz: u64 = if (fsz_raw > 0) @intCast(fsz_raw) else 0;
            if (fsz == expected_size and preadAll(bfd, &hdr, 0)) {
                const ok = std.mem.eql(u8, hdr[0..8], &Q2_PACK_MAGIC) and
                    std.mem.readInt(u32, hdr[8..12], .little) == Q2_PACK_VERSION and
                    std.mem.readInt(u32, hdr[12..16], .little) == n_layers and
                    std.mem.readInt(u32, hdr[16..20], .little) == 256 and
                    std.mem.readInt(u32, hdr[20..24], .little) == ec.w_stride and
                    std.mem.readInt(u32, hdr[24..28], .little) == ec.s_stride and
                    std.mem.readInt(u32, hdr[28..32], .little) == rec_stride and
                    std.mem.readInt(u64, hdr[32..40], .little) == sig;
                if (ok) {
                    need_build = false;
                } else {
                    std.debug.print("[vk_q2_pack] existing experts_q2.bin header/sig mismatch, rebuilding...\n", .{});
                }
            } else {
                std.debug.print("[vk_q2_pack] existing experts_q2.bin size mismatch ({d} vs {d}), rebuilding...\n", .{ fsz, expected_size });
            }
            if (need_build) {
                _ = std.c.close(bfd);
                bfd = -1;
            }
        }

        if (need_build) {
            if (!ec.buildQ2Pack(a, dir, pack_path, n_layers, rec_stride, sig, total_th)) {
                return;
            }
            bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
            if (bfd < 0) return;
        }

        for (0..total_th) |ti| {
            ec.pack_scratch[ti] = a.alignedAlloc(u8, .fromByteUnits(4096), rec_stride) catch {
                for (0..ti) |j| {
                    if (ec.pack_scratch[j]) |s| a.free(s);
                    ec.pack_scratch[j] = null;
                }
                _ = std.c.close(bfd);
                return;
            };
        }

        ec.q2_pack_buf_fd = bfd;
        ec.q2_pack_rec_stride = rec_stride;
        ec.q2_pack_layers = n_layers;
        if (want_odirect) {
            const dfd = openDirect(pack_path.ptr);
            if (dfd >= 0) {
                ec.q2_pack_dir_fd = dfd;
                ec.q2_pack_odirect = true;
            }
        }
        std.debug.print("[vk_q2_pack] active: {s} ({d} layers, rec={d}B, odirect={})\n", .{
            pack_path, n_layers, rec_stride, ec.q2_pack_odirect,
        });
    }

    fn buildQ2Pack(
        ec: *ExpertCache,
        a: std.mem.Allocator,
        dir: []const u8,
        pack_path: [:0]const u8,
        n_layers: u32,
        rec_stride: u32,
        sig: u64,
        total_th: usize,
    ) bool {
        const tmp_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin.tmp", .{dir}, 0) catch return false;
        defer a.free(tmp_path);

        const t0 = nowNs();
        const tmp_fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (tmp_fd < 0) {
            std.debug.print("[vk_q2_pack] cannot create {s} (errno={d}), falling back to safetensors\n", .{ tmp_path, std.c._errno().* });
            return false;
        }

        const total_experts: u32 = n_layers * 256;
        const n_workers: usize = @max(@as(usize, 1), @min(total_th, @as(usize, 8)));

        const PackCtx = struct {
            ec: *ExpertCache,
            tmp_fd: std.c.fd_t,
            rec_stride: u32,
            total_experts: u32,
            next_idx: std.atomic.Value(u32),
            err_flag: std.atomic.Value(u32),
            alloc: std.mem.Allocator,

            fn run(ctx: *@This()) void {
                const max_w: usize = @max(ctx.ec.gate_w, ctx.ec.down_w);
                const raw_buf = ctx.alloc.alloc(u8, max_w * 2) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(raw_buf);
                const rec_buf = ctx.alloc.alloc(u8, ctx.rec_stride) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(rec_buf);
                @memset(rec_buf, 0);

                while (true) {
                    if (ctx.err_flag.load(.acquire) != 0) return;
                    const idx = ctx.next_idx.fetchAdd(1, .acq_rel);
                    if (idx >= ctx.total_experts) return;
                    const layer: usize = idx / 256;
                    const eid: usize = idx % 256;
                    const w_offs = [3]usize{ 0, ctx.ec.gate_w, ctx.ec.gate_w + ctx.ec.up_w };
                    const w_lens = [3]usize{ ctx.ec.gate_w, ctx.ec.up_w, ctx.ec.down_w };
                    const s_offs = [3]usize{ 0, ctx.ec.gate_s, ctx.ec.gate_s + ctx.ec.up_s };
                    const s_lens = [3]usize{ ctx.ec.gate_s, ctx.ec.up_s, ctx.ec.down_s };
                    for (0..3) |pidx| {
                        const loc = &ctx.ec.proj_locs[(layer * 256 + eid) * 3 + pidx];
                        if (loc.file_idx >= ctx.ec.n_shards) {
                            ctx.err_flag.store(2, .release);
                            return;
                        }
                        const bfd = ctx.ec.buf_fds[loc.file_idx];
                        const src_len = w_lens[pidx] * 2;
                        if (!preadAll(bfd, raw_buf[0..src_len], loc.w_off)) {
                            ctx.err_flag.store(3, .release);
                            return;
                        }
                        transcodeFp4ToQ2(rec_buf[w_offs[pidx]..][0..w_lens[pidx]], raw_buf[0..src_len]);
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + s_offs[pidx] ..][0..s_lens[pidx]], loc.s_off)) {
                            ctx.err_flag.store(4, .release);
                            return;
                        }
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + ctx.ec.s_stride + pidx * 4 ..][0..4], loc.g_off)) {
                            ctx.err_flag.store(5, .release);
                            return;
                        }
                    }
                    const file_off: u64 = Q2_PACK_HEADER_BYTES + @as(u64, idx) * @as(u64, ctx.rec_stride);
                    if (!pwriteAll(ctx.tmp_fd, rec_buf, file_off)) {
                        ctx.err_flag.store(6, .release);
                        return;
                    }
                }
            }
        };

        var ctx = PackCtx{
            .ec = ec,
            .tmp_fd = tmp_fd,
            .rec_stride = rec_stride,
            .total_experts = total_experts,
            .next_idx = std.atomic.Value(u32).init(0),
            .err_flag = std.atomic.Value(u32).init(0),
            .alloc = a,
        };

        var threads: [8]?std.Thread = @splat(null);
        for (1..n_workers) |i| {
            threads[i] = std.Thread.spawn(.{}, PackCtx.run, .{&ctx}) catch null;
        }
        ctx.run();
        for (1..n_workers) |i| {
            if (threads[i]) |th| th.join();
        }

        if (ctx.err_flag.load(.acquire) != 0) {
            std.debug.print("[vk_q2_pack] build failed (code={d}, errno={d}), removing tmp and falling back\n", .{
                ctx.err_flag.load(.acquire), std.c._errno().*,
            });
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }

        var hdr: [Q2_PACK_HEADER_BYTES]u8 = @splat(0);
        @memcpy(hdr[0..8], &Q2_PACK_MAGIC);
        std.mem.writeInt(u32, hdr[8..12], Q2_PACK_VERSION, .little);
        std.mem.writeInt(u32, hdr[12..16], n_layers, .little);
        std.mem.writeInt(u32, hdr[16..20], 256, .little);
        std.mem.writeInt(u32, hdr[20..24], ec.w_stride, .little);
        std.mem.writeInt(u32, hdr[24..28], ec.s_stride, .little);
        std.mem.writeInt(u32, hdr[28..32], rec_stride, .little);
        std.mem.writeInt(u64, hdr[32..40], sig, .little);
        if (!pwriteAll(tmp_fd, &hdr, 0) or std.c.fsync(tmp_fd) != 0) {
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        _ = std.c.close(tmp_fd);
        if (std.c.rename(tmp_path.ptr, pack_path.ptr) != 0) {
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        const elapsed_ms: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        const mb: f64 = @as(f64, @floatFromInt(Q2_PACK_HEADER_BYTES + @as(u64, total_experts) * @as(u64, rec_stride))) / (1024.0 * 1024.0);
        std.debug.print("[vk_q2_pack] built {s} ({d:.0} MB, {d} layers) in {d:.2} s\n", .{
            pack_path, mb, n_layers, elapsed_ms / 1000.0,
        });
        return true;
    }

    fn stopWorkers(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stop.store(true, .release);
        _ = ec.gen.fetchAdd(1, .release);
        futexWakeAll(&ec.gen);
        for (0..ec.n_bg) |i| {
            if (ec.workers[i]) |th| {
                th.join();
                ec.workers[i] = null;
            }
        }
        for (0..ec.n_shards) |i| {
            if (ec.use_odirect[i] and ec.dir_fds[i] >= 0) {
                _ = std.c.close(ec.dir_fds[i]);
                ec.dir_fds[i] = -1;
                ec.use_odirect[i] = false;
            }
        }
        if (ec.mtp_sidecar_fd >= 0) {
            _ = std.c.close(ec.mtp_sidecar_fd);
            ec.mtp_sidecar_fd = -1;
        }
        if (ec.q2_pack_dir_fd >= 0) {
            _ = std.c.close(ec.q2_pack_dir_fd);
            ec.q2_pack_dir_fd = -1;
            ec.q2_pack_odirect = false;
        }
        if (ec.q2_pack_buf_fd >= 0) {
            _ = std.c.close(ec.q2_pack_buf_fd);
            ec.q2_pack_buf_fd = -1;
        }
        for (0..max_bg_workers + 1) |ti| {
            if (ec.worker_scratch[ti]) |s| {
                a.free(s);
                ec.worker_scratch[ti] = null;
            }
            if (ec.pack_scratch[ti]) |s| {
                a.free(s);
                ec.pack_scratch[ti] = null;
            }
        }
        if (ec.proj_locs.len > 0) {
            a.free(ec.proj_locs);
            ec.proj_locs = &.{};
        }
        if (ec.stage_w.len > 0) {
            a.free(ec.stage_w);
            ec.stage_w = &.{};
        }
        if (ec.stage_s.len > 0) {
            a.free(ec.stage_s);
            ec.stage_s = &.{};
        }
    }

    fn consumeTestPfFail(ec: *ExpertCache) bool {
        var cur = ec.test_fail_pf_left.load(.monotonic);
        while (cur > 0) {
            if (ec.test_fail_pf_left.cmpxchgWeak(cur, cur - 1, .acq_rel, .monotonic)) |actual| {
                cur = actual;
            } else {
                return true;
            }
        }
        return false;
    }

    fn loadOneProj(ec: *ExpertCache, r: *reader_mod.Reader, m: MissProj, tid: usize, set_global_err: bool, allow_test_fail: bool) bool {
        if (allow_test_fail and ec.consumeTestPfFail()) {
            std.debug.print("VK_PF_TEST_INJECT_ERR layer={d} eid={d} proj={d} chunk={d}\n", .{ m.layer, m.eid, m.proj_idx, m.chunk_idx });
            if (set_global_err) ec.io_err.store(1, .release);
            return false;
        }
        const sl = m.pslot;
        if (m.chunk_idx == 254) {
            const pbuf = ec.pack_scratch[tid].?;
            const off: u64 = Q2_PACK_HEADER_BYTES + (@as(u64, m.layer) * 256 + m.eid) * @as(u64, ec.q2_pack_rec_stride);
            var ok = false;
            if (ec.q2_pack_odirect) {
                ok = preadAll(ec.q2_pack_dir_fd, pbuf, off);
            }
            if (!ok) ok = preadAll(ec.q2_pack_buf_fd, pbuf, off);
            if (!ok) {
                std.debug.print("FATAL: packed q2 expert pread failed layer={d} eid={d}\n", .{ m.layer, m.eid });
                if (set_global_err) ec.io_err.store(1, .release);
                return false;
            }
            const wdst: []u8 = if (m.is_stage)
                ec.stage_w[sl * ec.w_stride ..][0..ec.w_stride]
            else
                ec.weightSlice(sl);
            const sdst: []u8 = if (m.is_stage)
                ec.stage_s[sl * ec.s_stride ..][0..ec.s_stride]
            else
                ec.b_s.ptr[sl * ec.s_stride ..][0..ec.s_stride];
            @memcpy(wdst, pbuf[0..ec.w_stride]);
            @memcpy(sdst, pbuf[ec.w_stride..][0..ec.s_stride]);
            const gs_bytes = pbuf[ec.w_stride + ec.s_stride ..][0..12];
            const g0: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[0..4], .little));
            const g1: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[4..8], .little));
            const g2: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[8..12], .little));
            if (m.is_stage) {
                ec.stage_gs[sl] = .{ g0, g1, g2 };
            } else {
                ec.b_gs_gate.asF32()[sl] = g0;
                ec.b_gs_up.asF32()[sl] = g1;
                ec.b_gs_down.asF32()[sl] = g2;
            }
            return true;
        }
        const w_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_w,
            else => ec.gate_w + ec.up_w,
        };
        const w_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_w,
            1 => ec.up_w,
            else => ec.down_w,
        };
        const s_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_s,
            else => ec.gate_s + ec.up_s,
        };
        const s_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_s,
            1 => ec.up_s,
            else => ec.down_s,
        };
        const gs_buf_vk = switch (m.proj_idx) {
            0 => ec.b_gs_gate,
            1 => ec.b_gs_up,
            else => ec.b_gs_down,
        };
        const wdst: []u8 = if (m.is_stage)
            ec.stage_w[sl * ec.w_stride + w_off ..][0..w_len]
        else
            ec.weightSlice(sl)[w_off..][0..w_len];
        const sdst: []u8 = if (m.is_stage)
            ec.stage_s[sl * ec.s_stride + s_off ..][0..s_len]
        else
            ec.b_s.ptr[sl * ec.s_stride + s_off ..][0..s_len];
        const gs_ptr: *f32 = if (m.is_stage) &ec.stage_gs[sl][m.proj_idx] else &gs_buf_vk.asF32()[sl];

        const loc = &ec.proj_locs[(m.layer * 256 + m.eid) * 3 + m.proj_idx];
        if (loc.file_idx < ec.n_shards) {
            const bfd = ec.buf_fds[loc.file_idx];
            if (m.chunk_idx == 255) {
                var ok_s = false;
                if (ec.use_odirect[loc.file_idx]) {
                    ok_s = preadAligned(ec.dir_fds[loc.file_idx], sdst, loc.s_off, ec.worker_scratch[tid].?);
                }
                if (!ok_s) ok_s = preadAll(bfd, sdst, loc.s_off);
                var ok_g = loc.has_gs;
                if (!ok_g) {
                    var gbuf: [4]u8 = undefined;
                    ok_g = preadAll(bfd, &gbuf, loc.g_off);
                    if (ok_g) {
                        loc.gs_val = @bitCast(std.mem.readInt(u32, &gbuf, .little));
                        loc.has_gs = true;
                    }
                }
                if (ok_s and ok_g) {
                    gs_ptr.* = loc.gs_val;
                    return true;
                }
                std.debug.print("FATAL: expert scale pread failed layer={d} eid={d} proj={d} ok=({},{})\n", .{ m.layer, m.eid, m.proj_idx, ok_s, ok_g });
                if (set_global_err) ec.io_err.store(1, .release);
                return false;
            }
            const c_len = w_len / ec.io_chunks;
            const c_off = c_len * @as(usize, m.chunk_idx);
            const w_slice = wdst[c_off .. c_off + c_len];
            if (ec.exp_bits != 4) {
                const src_len = (c_len * 4) / @as(usize, ec.exp_bits);
                const w_file_off = loc.w_off + (c_off * 4) / @as(usize, ec.exp_bits);
                const scratch = ec.worker_scratch[tid].?;
                var ok_w = false;
                if (ec.use_odirect[loc.file_idx]) {
                    if (preadAlignedIntoScratch(ec.dir_fds[loc.file_idx], src_len, w_file_off, scratch)) |raw| {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (!ok_w) {
                    const raw = scratch[0..src_len];
                    if (preadAll(bfd, raw, w_file_off)) {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (ok_w) return true;
                std.debug.print("FATAL: expert q{d} weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ ec.exp_bits, m.layer, m.eid, m.proj_idx, m.chunk_idx });
                if (set_global_err) ec.io_err.store(1, .release);
                return false;
            }
            const w_file_off = loc.w_off + c_off;
            var ok_w = false;
            if (ec.use_odirect[loc.file_idx]) {
                ok_w = preadAligned(ec.dir_fds[loc.file_idx], w_slice, w_file_off, ec.worker_scratch[tid].?);
            }
            if (!ok_w) ok_w = preadAll(bfd, w_slice, w_file_off);
            if (ok_w) return true;
            std.debug.print("FATAL: expert weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ m.layer, m.eid, m.proj_idx, m.chunk_idx });
            if (set_global_err) ec.io_err.store(1, .release);
            return false;
        }
        std.debug.print("FATAL: missing expert shard index layer={d} eid={d} proj={d}\n", .{ m.layer, m.eid, m.proj_idx });
        if (set_global_err) ec.io_err.store(1, .release);
        _ = r;
        return false;
    }

    fn loadOnePleJob(ec: *ExpertCache, j: PleJob, tid: usize) void {
        var stack_buf: [4096]u8 = undefined;
        if (j.use_odirect) {
            if (ec.worker_scratch[tid]) |sc| {
                const aligned_off = j.off & ~@as(u64, 4095);
                const lead: usize = @intCast(j.off - aligned_off);
                const aligned_len: usize = (lead + j.len + 4095) & ~@as(usize, 4095);
                if (aligned_len <= sc.len) {
                    var got: usize = 0;
                    while (got < aligned_len) {
                        const n = std.c.pread(j.fd, sc.ptr + got, aligned_len - got, @intCast(aligned_off + got));
                        if (n <= 0) {
                            if (got >= lead + j.len) break;
                            ec.io_err.store(1, .release);
                            return;
                        }
                        got += @intCast(n);
                    }
                    const src = sc[lead .. lead + j.len];
                    if (j.is_raw) {
                        @memcpy(j.dst[0..j.len], src);
                    } else {
                        const dst16: [*]u16 = @ptrCast(@alignCast(j.dst));
                        for (src, 0..) |b, i| dst16[i] = ec.ple_lut[b];
                    }
                    return;
                }
            }
        }
        const buf: []u8 = if (ec.worker_scratch[tid]) |sc| sc[0..j.len] else stack_buf[0..j.len];
        var got: usize = 0;
        while (got < j.len) {
            const n = std.c.pread(j.fd, buf.ptr + got, j.len - got, @intCast(j.off + got));
            if (n <= 0) {
                ec.io_err.store(1, .release);
                return;
            }
            got += @intCast(n);
        }
        if (j.is_raw) {
            @memcpy(j.dst[0..j.len], buf[0..j.len]);
        } else {
            const dst16: [*]u16 = @ptrCast(@alignCast(j.dst));
            for (buf[0..j.len], 0..) |b, i| dst16[i] = ec.ple_lut[b];
        }
    }

    fn workerMain(ec: *ExpertCache, tid: usize) void {
        var last_gen: u32 = 0;
        while (true) {
            var cur = ec.gen.load(.acquire);
            var spins: u32 = 0;
            while (cur == last_gen) {
                if (ec.stop.load(.acquire)) return;
                spins += 1;
                if (spins > 400) {
                    futexWait(&ec.gen, last_gen);
                    spins = 0;
                } else {
                    std.atomic.spinLoopHint();
                }
                cur = ec.gen.load(.acquire);
            }
            if (ec.stop.load(.acquire)) return;
            last_gen = cur;
            const r = ec.r_ptr.?;
            const jk = ec.job_kind.load(.acquire);
            while (true) {
                const s = ec.job_state.load(.acquire);
                const g: u32 = @intCast(s >> 32);
                const idx: u32 = @truncate(s);
                if (g != cur or idx == 0xFFFF_FFFF) break;
                const nj = ec.n_jobs.load(.acquire);
                if (idx >= nj) break;
                if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                    if (jk == 1) {
                        ec.loadOnePleJob(ec.ple_jobs[idx], tid);
                    } else if (jk == 2) {
                        const owner = ec.pf_job_owner[idx];
                        var can_run = false;
                        if (ec.pf_cancel[owner].load(.acquire) == 0) {
                            var st = ec.pf_state[owner].load(.acquire);
                            while (st == 0) {
                                if (ec.pf_state[owner].cmpxchgWeak(0, 1, .acq_rel, .acquire)) |actual| {
                                    st = actual;
                                } else {
                                    st = 1;
                                    break;
                                }
                            }
                            if (st == 1) can_run = true;
                        }
                        if (can_run) {
                            if (!ec.loadOneProj(r, ec.pf_jobs[idx], tid, false, true)) {
                                ec.pf_jobs_ok[owner].store(0, .release);
                            }
                        } else {
                            ec.pf_jobs_ok[owner].store(0, .release);
                        }
                        _ = ec.pf_jobs_done[owner].fetchAdd(1, .release);
                    } else if (jk == 3) {
                        _ = ec.loadOneProj(r, ec.miss_jobs[idx], tid, true, true);
                    } else {
                        _ = ec.loadOneProj(r, ec.miss_jobs[idx], tid, true, false);
                    }
                    _ = ec.done_cnt.fetchAdd(1, .release);
                }
            }
        }
    }

    fn weightSlice(ec: *const ExpertCache, sl: usize) []u8 {
        const bank = sl / ec.half_slots;
        const local_sl = sl - bank * ec.half_slots;
        if (ec.n_parts > 0) return ec.w_parts[bank].ptr[local_sl * ec.w_stride ..][0..ec.w_stride];
        const wbuf = switch (bank) {
            0 => ec.b_w0,
            1 => ec.b_w1,
            2 => ec.b_w2,
            else => ec.b_w3,
        };
        return wbuf.ptr[local_sl * ec.w_stride ..][0..ec.w_stride];
    }

    const Plan = struct {
        gate_w: u32,
        up_w: u32,
        down_w: u32,
        w_stride: u32,
        gate_s: u32,
        up_s: u32,
        down_s: u32,
        s_stride: u32,
        slots: u32,
        half_slots: u32,
        n_banks: u32,
        n_parts: u32 = 0,

        /// Today's layout when every binding fits `limit`; otherwise parts that do.
        fn fit(pl: Plan, cache_mb: usize, lm_bytes: usize, limit: usize, off_align: usize) !Plan {
            const largest = @max(@as(usize, pl.half_slots) * pl.w_stride, @max(@as(usize, pl.slots) * pl.s_stride, lm_bytes));
            if (largest <= limit) return pl;
            var part: usize = @min(limit / pl.w_stride, limit / pl.s_stride);
            while (part > 0 and (part * pl.s_stride) % off_align != 0) part -= 1;
            if (part == 0) return error.VkBindingLimit;
            const per_slot: usize = @as(usize, pl.w_stride) + @as(usize, pl.s_stride) + 12;
            const slots = @min(@max(@as(usize, 16), (cache_mb * 1024 * 1024) / per_slot), part * CACHE_PARTS);
            var out = pl;
            out.slots = @intCast(slots);
            out.half_slots = @intCast(part);
            out.n_banks = 2;
            out.n_parts = @intCast((slots + part - 1) / part);
            return out;
        }
    };

    fn plan(cache_mb: usize, mi: u32, d: u32, exp_bits: u8) Plan {
        const gate_w: u32 = (mi * (d / 8)) * @as(u32, exp_bits);
        const up_w: u32 = gate_w;
        const down_w: u32 = (d * (mi / 8)) * @as(u32, exp_bits);
        const w_stride: u32 = gate_w + up_w + down_w;
        const gate_s: u32 = mi * (d / 16);
        const up_s: u32 = gate_s;
        const down_s: u32 = d * (mi / 16);
        const s_stride: u32 = gate_s + up_s + down_s;
        const per_slot: usize = @as(usize, w_stride) + @as(usize, s_stride) + 12;
        const max_per_ssbo: u32 = @intCast((@as(usize, 2040) * 1024 * 1024) / w_stride);
        const want_slots: u32 = @intCast(@max(@as(usize, 16), (cache_mb * 1024 * 1024) / per_slot));
        // Use 4 banks for Q2 only when TF_VK_BG_BANKS=1 (app opt-in for background shrink) or when > 2 SSBOs are required.
        const want_bg_banks: bool = blk: {
            if (std.c.getenv("TF_VK_BG_BANKS")) |ep| {
                const s = std.mem.span(ep);
                if (s.len > 0 and s[0] != '0') break :blk true;
            }
            break :blk false;
        };
        const n_banks: u32 = if (exp_bits == 2 and (want_slots > max_per_ssbo * 2 or (want_bg_banks and want_slots > 1365))) 4 else 2;
        const max_slots: u32 = max_per_ssbo * n_banks;
        const slots = @min(want_slots, max_slots);
        const half_slots: u32 = (slots + n_banks - 1) / n_banks;
        return .{
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .w_stride = w_stride,
            .gate_s = gate_s,
            .up_s = up_s,
            .down_s = down_s,
            .s_stride = s_stride,
            .slots = slots,
            .half_slots = half_slots,
            .n_banks = n_banks,
        };
    }

    /// In parts mode, points a MoE set's arrays at the parts: binding 1 their weights, binding 2 their scales.
    fn bindParts(ec: *const ExpertCache, vk: *anyopaque, pipe: u32, set: i32) !i32 {
        if (ec.n_parts == 0) return set;
        if (set < 0) return error.VkAllocFailed;
        var w_ids: [CACHE_PARTS]i32 = undefined;
        var s_ids: [CACHE_PARTS]i32 = undefined;
        var s_off: [CACHE_PARTS]u64 = undefined;
        var s_rng: [CACHE_PARTS]u64 = undefined;
        for (0..ec.n_parts) |p| {
            const first: u64 = @as(u64, p) * ec.half_slots;
            w_ids[p] = ec.w_parts[p].id;
            s_ids[p] = ec.b_s.id;
            s_off[p] = first * ec.s_stride;
            s_rng[p] = @min(@as(u64, ec.half_slots), ec.slots - first) * ec.s_stride;
        }
        if (c.tf_vk_l0_set_array(vk, pipe, set, 1, &w_ids, null, null, ec.n_parts) != 0) return error.VkAllocFailed;
        if (c.tf_vk_l0_set_array(vk, pipe, set, 2, &s_ids, &s_off, &s_rng, ec.n_parts) != 0) return error.VkAllocFailed;
        return set;
    }

    fn init(a: std.mem.Allocator, vk: *anyopaque, pl: Plan, exp_bits: u8) !ExpertCache {
        const gate_w = pl.gate_w;
        const up_w = pl.up_w;
        const down_w = pl.down_w;
        const w_stride = pl.w_stride;
        const gate_s = pl.gate_s;
        const up_s = pl.up_s;
        const down_s = pl.down_s;
        const s_stride = pl.s_stride;
        const n_banks = pl.n_banks;
        const use_4bank = n_banks == 4;
        const can_bg = use_4bank and pl.n_parts == 0;
        const open_shrunk = can_bg;
        const slots = pl.slots;
        const half_slots = pl.half_slots;
        const active_slots: u32 = if (open_shrunk) half_slots else slots;
        const b0_slots: u32 = @min(half_slots, slots);
        const b1_slots: u32 = @max(@as(u32, 1), if (slots > half_slots) @min(half_slots, slots - half_slots) else 0);
        const b2_slots: u32 = if (use_4bank) @max(@as(u32, 1), if (slots > half_slots * 2) @min(half_slots, slots - half_slots * 2) else 0) else 0;
        const b3_slots: u32 = if (use_4bank) @max(@as(u32, 1), if (slots > half_slots * 3) slots - half_slots * 3 else 0) else 0;

        var w_parts: [CACHE_PARTS]VkBuf = undefined;
        for (0..pl.n_parts) |p| w_parts[p] = try VkBuf.alloc(vk, @min(half_slots, slots - p * half_slots) * @as(usize, w_stride));
        const b_w0 = if (pl.n_parts > 0) w_parts[0] else try VkBuf.alloc(vk, @as(usize, b0_slots) * w_stride);
        const b_w1 = if (pl.n_parts > 0)
            w_parts[@min(1, pl.n_parts - 1)]
        else if (open_shrunk)
            try VkBuf.allocPlaceholder(vk, @as(usize, b1_slots) * w_stride, b_w0.id)
        else
            try VkBuf.alloc(vk, @as(usize, b1_slots) * w_stride);
        const b_w2 = if (open_shrunk)
            try VkBuf.allocPlaceholder(vk, @as(usize, b2_slots) * w_stride, b_w0.id)
        else if (use_4bank)
            try VkBuf.alloc(vk, @as(usize, b2_slots) * w_stride)
        else
            b_w0;
        const b_w3 = if (open_shrunk)
            try VkBuf.allocPlaceholder(vk, @as(usize, b3_slots) * w_stride, b_w0.id)
        else if (use_4bank)
            try VkBuf.alloc(vk, @as(usize, b3_slots) * w_stride)
        else
            b_w1;
        const b_s = if (can_bg)
            try VkBuf.allocDedicated(vk, @as(usize, active_slots) * s_stride)
        else
            try VkBuf.alloc(vk, @as(usize, slots) * s_stride);
        const b_gs_gate = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_up = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_down = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_slot_map = try VkBuf.alloc(vk, 257 * 4);
        const b_union = try VkBuf.alloc(vk, 16 * 16);
        const slot_key = try a.alloc(i32, slots);
        const lru_prev = try a.alloc(i32, slots);
        const lru_next = try a.alloc(i32, slots);
        @memset(slot_key, -1);
        @memset(lru_prev, -1);
        @memset(lru_next, -1);
        for (0..active_slots) |i| {
            lru_prev[i] = if (i == 0) -1 else @intCast(i - 1);
            lru_next[i] = if (i + 1 == active_slots) -1 else @intCast(i + 1);
        }
        if (open_shrunk) {
            std.debug.print("VK_BG_OPEN_SHRUNK slots={d}/{d} banks=1/4\n", .{ active_slots, slots });
        }
        return .{
            .slots = active_slots,
            .full_slots = slots,
            .half_slots = half_slots,
            .n_banks = n_banks,
            .shrunk = open_shrunk,
            .n_parts = pl.n_parts,
            .w_parts = w_parts,
            .exp_bits = exp_bits,
            .w_stride = w_stride,
            .s_stride = s_stride,
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .gate_s = gate_s,
            .up_s = up_s,
            .down_s = down_s,
            .b_w0 = b_w0,
            .b_w1 = b_w1,
            .b_w2 = b_w2,
            .b_w3 = b_w3,
            .b_s = b_s,
            .b_gs_gate = b_gs_gate,
            .b_gs_up = b_gs_up,
            .b_gs_down = b_gs_down,
            .b_slot_map = b_slot_map,
            .b_union = b_union,
            .key_to_slot = @splat(-1),
            .slot_key = slot_key,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .lru_head = 0,
            .lru_tail = @intCast(active_slots - 1),
        };
    }

    fn deinit(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stopWorkers(a);
        if (ec.pinned.len > 0) a.free(ec.pinned);
        a.free(ec.slot_key);
        a.free(ec.lru_prev);
        a.free(ec.lru_next);
    }

    inline fn touchLru(ec: *ExpertCache, s: i32) void {
        if (s == ec.lru_head) return;
        const su: usize = @intCast(s);
        const pr = ec.lru_prev[su];
        const nx = ec.lru_next[su];
        if (pr >= 0) ec.lru_next[@intCast(pr)] = nx;
        if (nx >= 0) ec.lru_prev[@intCast(nx)] = pr else ec.lru_tail = pr;
        ec.lru_prev[su] = -1;
        ec.lru_next[su] = ec.lru_head;
        if (ec.lru_head >= 0) ec.lru_prev[@intCast(ec.lru_head)] = s;
        ec.lru_head = s;
    }

    fn rebuildLruShrink(ec: *ExpertCache) void {
        const lim: i32 = @intCast(ec.slots);
        var head: i32 = -1;
        var tail: i32 = -1;
        var cur = ec.lru_head;
        while (cur >= 0) {
            const nxt = ec.lru_next[@intCast(cur)];
            if (cur < lim) {
                ec.lru_prev[@intCast(cur)] = tail;
                ec.lru_next[@intCast(cur)] = -1;
                if (tail >= 0) ec.lru_next[@intCast(tail)] = cur else head = cur;
                tail = cur;
            } else {
                ec.lru_prev[@intCast(cur)] = -1;
                ec.lru_next[@intCast(cur)] = -1;
            }
            cur = nxt;
        }
        ec.lru_head = head;
        ec.lru_tail = tail;
    }

    fn rebuildLruRestore(ec: *ExpertCache) void {
        var tail = ec.lru_tail;
        for (ec.half_slots..ec.full_slots) |i| {
            const si: i32 = @intCast(i);
            ec.lru_prev[i] = tail;
            ec.lru_next[i] = -1;
            if (tail >= 0) ec.lru_next[@intCast(tail)] = si else ec.lru_head = si;
            tail = si;
        }
        ec.lru_tail = tail;
    }

    fn evictLru(ec: *ExpertCache, prot: []const i32) i32 {
        var cur = ec.lru_tail;
        while (cur >= 0) {
            var is_prot = ec.pinned.len > 0 and ec.pinned[@intCast(cur)];
            for (prot) |ps| if (ps == cur) {
                is_prot = true;
                break;
            };
            if (!is_prot) {
                ec.touchLru(cur);
                return cur;
            }
            cur = ec.lru_prev[@intCast(cur)];
        }
        return 0;
    }

    /// Record: kind, layer, rows, ids per row, then the ids and their router weights (chunk: how many tokens picked each).
    /// Kinds: 1 = decode, 2 = prefill chunk, 3 = read-ahead candidates for `layer`.
    fn trace(ec: *ExpertCache, kind: u32, layer: usize, rows: []const []const u32, vals: ?[]const f32) void {
        if (ec.trace_fd < 0) return;
        var buf: [4 + 2 * 256]u32 = undefined;
        const n = rows[0].len;
        if (rows.len * n > 256) return;
        buf[0] = kind;
        buf[1] = @intCast(layer);
        buf[2] = @intCast(rows.len);
        buf[3] = @intCast(n);
        var k: usize = 4;
        for (rows) |row| for (row) |e| {
            buf[k] = e;
            k += 1;
        };
        for (0..rows.len) |t| for (0..n) |i| {
            const v: f32 = if (vals) |x| x[t * n + i] else if (kind == 1 and ec.trace_wts != null) ec.trace_wts.?[t * (PICKS_STRIDE_B / 4) + i] else 0;
            buf[k] = @bitCast(v);
            k += 1;
        };
        _ = std.c.write(ec.trace_fd, std.mem.sliceAsBytes(buf[0..k]).ptr, k * 4);
    }

    fn ageHeat(ec: *ExpertCache, layer: usize) void {
        if (!ec.evict_lfu) return;
        if (layer < ec.heat_here) {
            for (&ec.heat) |*x| {
                if (x.* != 0) x.* = @intCast((@as(u64, x.*) * ec.heat_keep) / 100);
            }
        }
        ec.heat_here = layer;
    }

    fn evictVictim(ec: *ExpertCache, prot: []const i32) i32 {
        if (!ec.evict_lfu) return ec.evictLru(prot);
        const groups: u64 = 41;
        const here: u64 = ec.heat_here;
        var wait_lut: [41]u64 = undefined;
        for (0..41) |lk| {
            wait_lut[lk] = groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
        }
        var best: i32 = -1;
        var best_heat: u64 = 0;
        var best_wait: u64 = 1;
        var best_l40: i32 = -1;
        var best_l40_heat: u64 = 0;
        const pin_l40_active = ec.pin_l40 and ec.slots >= 1024;
        const has_pinned = ec.pinned.len > 0;
        for (0..ec.slots) |i| {
            const k = ec.slot_key[i];
            if (k < 0) {
                const si: i32 = @intCast(i);
                if (has_pinned and ec.pinned[i]) continue;
                var is_prot = false;
                for (prot) |ps| if (ps == si) {
                    is_prot = true;
                    break;
                };
                if (!is_prot) return si;
                continue;
            }
            const ku: usize = @intCast(k);
            const h: u64 = ec.heat[ku];
            const lk: usize = ku >> 8;
            if (pin_l40_active and lk == 40) {
                if (best_l40 < 0 or h < best_l40_heat) {
                    const si: i32 = @intCast(i);
                    if (has_pinned and ec.pinned[i]) continue;
                    var is_prot = false;
                    for (prot) |ps| if (ps == si) {
                        is_prot = true;
                        break;
                    };
                    if (!is_prot) {
                        best_l40 = si;
                        best_l40_heat = h;
                    }
                }
                continue;
            }
            const wait: u64 = wait_lut[lk];
            if (best < 0 or h * best_wait < best_heat * wait) {
                const si: i32 = @intCast(i);
                if (has_pinned and ec.pinned[i]) continue;
                var is_prot = false;
                for (prot) |ps| if (ps == si) {
                    is_prot = true;
                    break;
                };
                if (!is_prot) {
                    best = si;
                    best_heat = h;
                    best_wait = wait;
                }
            }
        }
        return if (best >= 0) best else if (best_l40 >= 0) best_l40 else 0;
    }

    inline fn enqueuePfExpert(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, owner: u8, n_jobs: *usize) void {
        if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) {
            ec.pf_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = 0, .chunk_idx = 254, .is_stage = false };
            ec.pf_job_owner[n_jobs.*] = owner;
            n_jobs.* += 1;
            return;
        }
        inline for (0..3) |pidx| {
            for (0..ec.io_chunks) |cidx| {
                ec.pf_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = @intCast(cidx), .is_stage = false };
                ec.pf_job_owner[n_jobs.*] = owner;
                n_jobs.* += 1;
            }
            ec.pf_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = 255, .is_stage = false };
            ec.pf_job_owner[n_jobs.*] = owner;
            n_jobs.* += 1;
        }
    }

    inline fn enqueueExpert(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, is_stage: bool, n_jobs: *usize) void {
        if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) {
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = 0, .chunk_idx = 254, .is_stage = is_stage };
            n_jobs.* += 1;
            return;
        }
        inline for (0..3) |pidx| {
            for (0..ec.io_chunks) |cidx| {
                ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = @intCast(cidx), .is_stage = is_stage };
                n_jobs.* += 1;
            }
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = 255, .is_stage = is_stage };
            n_jobs.* += 1;
        }
    }

    fn demand8(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks: []const u32) !void {
        ec.ageHeat(layer);
        ec.trace(1, layer, &.{picks}, null);
        var protected: [8]i32 = @splat(-1);
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                if (layer == 40) ec.l40_hits += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (if (layer == 40) (@as(u32, 8) << 16) else (@as(u32, 1) << 16));
            }
        }
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_jobs: usize = 0;
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                var st_idx: ?usize = null;
                for (0..ec.stage_count) |si| {
                    if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                        st_idx = si;
                        break;
                    }
                }
                pslot = ec.evictVictim(&protected);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                if (st_idx) |si| {
                    @memcpy(ec.weightSlice(psu), ec.stage_w[si * ec.w_stride ..][0..ec.w_stride]);
                    @memcpy(ec.b_s.ptr[psu * ec.s_stride ..][0..ec.s_stride], ec.stage_s[si * ec.s_stride ..][0..ec.s_stride]);
                    ec.b_gs_gate.asF32()[psu] = ec.stage_gs[si][0];
                    ec.b_gs_up.asF32()[psu] = ec.stage_gs[si][1];
                    ec.b_gs_down.asF32()[psu] = ec.stage_gs[si][2];
                    ec.stage_key[si] = -1;
                    ec.hits += 1;
                    if (layer == 40) ec.l40_hits += 1;
                } else {
                    ec.misses += 1;
                    if (layer == 40) ec.l40_misses += 1;
                    ec.loads += 1;
                    ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
                }
                if (ec.evict_lfu) ec.heat[key] +|= (if (layer == 40) (@as(u32, 8) << 16) else (@as(u32, 1) << 16));
            }
            smap[eid] = @intCast(pslot);
            umap[i * 4 + 0] = @intCast(pslot);
            umap[i * 4 + 1] = @intCast(i);
            umap[i * 4 + 2] = 0xffffffff;
            umap[i * 4 + 3] = 0;
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
        }
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
    }

    fn demandUnionM2(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks0: []const u32, picks1: []const u32) !usize {
        ec.ageHeat(layer);
        ec.trace(1, layer, &.{ picks0, picks1 }, null);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
        for (picks0, 0..) |eid, si| {
            uniq_eids[n_uniq] = eid;
            uniq_s0[n_uniq] = @intCast(si);
            n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                if (layer == 40) ec.l40_hits += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (if (layer == 40) (@as(u32, 8) << 16) else (@as(u32, 1) << 16));
            }
        }
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_jobs: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictim(protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
            }
            smap[eid] = @intCast(pslot);
            umap[i * 4 + 0] = @intCast(pslot);
            umap[i * 4 + 1] = uniq_s0[i];
            umap[i * 4 + 2] = uniq_s1[i];
            umap[i * 4 + 3] = 0;
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
        return n_uniq;
    }

    const SplitUnionM2 = struct {
        n_hits: usize,
        n_misses: usize,
        n_jobs: usize,
        miss_umap: [16][4]u32,
    };

    fn prepareUnionM2Split(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) SplitUnionM2 {
        ec.ageHeat(layer);
        ec.trace(1, layer, &.{ picks0, picks1 }, null);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
        for (picks0, 0..) |eid, si| {
            uniq_eids[n_uniq] = eid;
            uniq_s0[n_uniq] = @intCast(si);
            n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_hits: usize = 0;
        var miss_idx: [16]usize = undefined;
        var n_misses: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                smap[eid] = @intCast(s);
                umap[n_hits * 4 + 0] = @intCast(s);
                umap[n_hits * 4 + 1] = uniq_s0[i];
                umap[n_hits * 4 + 2] = uniq_s1[i];
                umap[n_hits * 4 + 3] = 0;
                n_hits += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
            } else {
                miss_idx[n_misses] = i;
                n_misses += 1;
            }
        }
        // Sort misses by ascending expert ID for sequential flash pread offsets
        if (n_misses > 1) {
            for (1..n_misses) |j| {
                const mi = miss_idx[j];
                const me = uniq_eids[mi];
                var k = j;
                while (k > 0 and uniq_eids[miss_idx[k - 1]] > me) : (k -= 1) {
                    miss_idx[k] = miss_idx[k - 1];
                }
                miss_idx[k] = mi;
            }
        }
        var res: SplitUnionM2 = .{ .n_hits = n_hits, .n_misses = n_misses, .n_jobs = 0, .miss_umap = undefined };
        for (0..n_misses) |m| {
            const i = miss_idx[m];
            const eid = uniq_eids[i];
            const key: usize = layer * 256 + eid;
            const pslot = ec.evictVictim(protected[0..n_uniq]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            protected[i] = pslot;
            ec.misses += 1;
            ec.loads += 1;
            ec.enqueueExpert(layer, eid, psu, false, &res.n_jobs);
            smap[eid] = @intCast(pslot);
            res.miss_umap[m] = .{ @intCast(pslot), uniq_s0[i], uniq_s1[i], 0 };
            if (ec.evict_lfu) ec.heat[key] +|= (1 << 16);
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        return res;
    }

    // Chunked prefill: makes every expert in `eids` (one layer, unique ids) resident at the same time and
    // pins its slot until unpin(). `counts[eid]` is how many tokens of the chunk picked it (heat only).
    // Reads go out in batches that fit miss_jobs, so one call can load the whole layer union.
    fn demandChunk(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, eids: []const u32, counts: []const u16, pin_list: []i32) !usize {
        ec.ageHeat(layer);
        if (ec.trace_fd >= 0) {
            var cv: [256]f32 = undefined;
            for (eids, 0..) |e, i| cv[i] = @floatFromInt(counts[e]);
            ec.trace(2, layer, &.{eids}, cv[0..eids.len]);
        }
        ec.stage_count = 0;
        var n_pin: usize = 0;
        errdefer ec.unpin(pin_list[0..n_pin]);
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                ec.pinned[@intCast(s)] = true;
                pin_list[n_pin] = s;
                n_pin += 1;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const per_exp: usize = if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) 1 else 3 * (ec.io_chunks + 1);
        const max_batch: usize = ec.miss_jobs.len / per_exp;
        var n_jobs: usize = 0;
        var in_batch: usize = 0;
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            if (ec.evict_lfu) ec.heat[key] +|= @as(u32, counts[eid]) << 16;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(&.{});
            const psu: usize = @intCast(pslot);
            if (ec.pinned[psu]) return error.ExpertCacheTooSmall;
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            ec.pinned[psu] = true;
            pin_list[n_pin] = pslot;
            n_pin += 1;
            ec.misses += 1;
            ec.loads += 1;
            ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
            in_batch += 1;
            if (in_batch == max_batch) {
                try ec.runJobs(r, n_jobs);
                n_jobs = 0;
                in_batch = 0;
            }
        }
        try ec.runJobs(r, n_jobs);
        return n_pin;
    }

    fn unpin(ec: *ExpertCache, pin_list: []const i32) void {
        for (pin_list) |s| ec.pinned[@intCast(s)] = false;
    }

    fn prefetchNextM2(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pf0: []const u32, pf1: []const u32, max_pf: usize) void {
        ec.trace(3, next_layer, &.{ pf0, pf1 }, null);
        if (max_pf == 0) return;
        var pf_prot: [32]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
        var cands: [16]u32 = undefined;
        var nc: usize = 0;
        for (pf0) |e0| {
            for (pf1) |e1| {
                if (e0 == e1 and nc < 16) {
                    var dup = false;
                    for (cands[0..nc]) |c0| {
                        if (c0 == e0) { dup = true; break; }
                    }
                    if (!dup) {
                        cands[nc] = e0;
                        nc += 1;
                    }
                    break;
                }
            }
        }
        const mlen = @max(pf0.len, pf1.len);
        for (0..mlen) |i| {
            if (i < pf0.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf0[i]) { dup = true; break; }
                }
                if (!dup) {
                    cands[nc] = pf0[i];
                    nc += 1;
                }
            }
            if (i < pf1.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf1[i]) { dup = true; break; }
                }
                if (!dup) {
                    cands[nc] = pf1[i];
                    nc += 1;
                }
            }
        }
        var pend_keys: [16]usize = undefined;
        var pend_slots: [16]i32 = undefined;
        var n_jobs: usize = 0;
        var n_pf: usize = 0;
        for (cands[0..nc]) |eid| {
            if (n_pf >= max_pf or n_pf >= pend_keys.len or eid >= 256) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                ec.slot_key[psu] = -1;
            }
            if (pcnt < 32) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
            ec.enqueueExpert(next_layer, eid, psu, false, &n_jobs);
            pend_keys[n_pf] = key;
            pend_slots[n_pf] = pslot;
            n_pf += 1;
            ec.loads += 1;
        }
        if (ec.runJobsKind(r, n_jobs, 3)) |_| {
            for (0..n_pf) |i| {
                const key = pend_keys[i];
                const pslot = pend_slots[i];
                const psu: usize = @intCast(pslot);
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                ec.touchLru(pslot);
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            }
        } else |_| {}
    }
    const SplitUnionMb = struct {
        n_hits: usize,
        n_hits_c1: usize,
        n_misses: usize,
        n_misses_c1: usize,
        n_jobs: usize,
        cnt_hist: [4]u32,
        miss_tiles: [32][4]u32,
    };

    fn prepareUnionMbSplit(
        ec: *ExpertCache,
        layer: usize,
        picks_all: []const u32,
        n_tok: usize,
        tk: usize,
        tiles_out: []u32,
        pairs_out: []u32,
    ) SplitUnionMb {
        ec.ageHeat(layer);
        if (ec.trace_fd >= 0) {
            var tr: [4][]const u32 = undefined;
            for (0..n_tok) |t| tr[t] = picks_all[t * (PICKS_STRIDE_B / 4) ..][0..tk];
            ec.trace(1, layer, tr[0..n_tok], null);
        }
        var uniq_eids: [32]u32 = undefined;
        var uniq_cnt: [32]u32 = @splat(0);
        var uniq_toks: [32][4]u32 = undefined;
        var uniq_slots: [32][4]u32 = undefined;
        var n_uniq: usize = 0;
        for (0..n_tok) |t| {
            const pbase = t * (PICKS_STRIDE_B / 4);
            for (0..tk) |si| {
                const eid = picks_all[pbase + si];
                var found = false;
                for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                    if (u == eid) {
                        const cidx = uniq_cnt[ui];
                        if (cidx < 4) {
                            uniq_toks[ui][cidx] = @intCast(t);
                            uniq_slots[ui][cidx] = @intCast(t * tk + si);
                            uniq_cnt[ui] = cidx + 1;
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    uniq_eids[n_uniq] = eid;
                    uniq_toks[n_uniq][0] = @intCast(t);
                    uniq_slots[n_uniq][0] = @intCast(t * tk + si);
                    uniq_cnt[n_uniq] = 1;
                    n_uniq += 1;
                }
            }
        }
        var inflight_pf_idx: [32]i8 = @splat(-1);
        if (ec.pf_active) {
            for (0..ec.pf_count) |pi| {
                const pkey = ec.pf_keys[pi];
                var match_ui: ?usize = null;
                for (uniq_eids[0..n_uniq], 0..) |eid, ui| {
                    if (layer * 256 + eid == pkey) {
                        match_ui = ui;
                        break;
                    }
                }
                if (match_ui) |ui| {
                    ec.pf_needed[pi] = true;
                    const want_j = ec.pf_job_end[pi] - ec.pf_job_start[pi];
                    if (ec.pf_jobs_done[pi].load(.acquire) == want_j and
                        ec.pf_jobs_ok[pi].load(.acquire) == 1)
                    {
                        const pslot = ec.pf_slots[pi];
                        const psu: usize = @intCast(pslot);
                        ec.slot_key[psu] = @intCast(pkey);
                        ec.key_to_slot[pkey] = pslot;
                        ec.pf_published[pi] = true;
                        ec.pf_stat_ready += 1;
                    } else {
                        inflight_pf_idx[ui] = @intCast(pi);
                        ec.pf_stat_inflight += 1;
                    }
                } else {
                    ec.pf_needed[pi] = false;
                    ec.pf_cancel[pi].store(1, .release);
                    // If no worker has started writing pslot yet (0 -> 2), restore old resident with zero eviction loss!
                    if (ec.pf_state[pi].cmpxchgStrong(0, 2, .acq_rel, .acquire) == null) {
                        const old_k = ec.pf_old_keys[pi];
                        const pslot = ec.pf_slots[pi];
                        const psu: usize = @intCast(pslot);
                        if (old_k >= 0 and ec.key_to_slot[@intCast(old_k)] < 0) {
                            ec.slot_key[psu] = old_k;
                            ec.key_to_slot[@intCast(old_k)] = pslot;
                        }
                        ec.pf_published[pi] = true;
                    }
                    ec.pf_stat_cancelled += 1;
                }
            }
        }
        var protected: [40]i32 = @splat(-1);
        const smap = ec.b_slot_map.asU32();
        var n_hits: usize = 0;
        var miss_idx: [32]usize = undefined;
        var n_misses: usize = 0;
        var pair_cursor: u32 = 0;
        var uniq_poff: [32]u32 = undefined;
        for (0..n_uniq) |i| {
            uniq_poff[i] = pair_cursor;
            for (0..uniq_cnt[i]) |j| {
                pairs_out[(pair_cursor + j) * 2 + 0] = uniq_toks[i][j];
                pairs_out[(pair_cursor + j) * 2 + 1] = uniq_slots[i][j];
            }
            pair_cursor += uniq_cnt[i];
        }
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                smap[eid] = @intCast(s);
                tiles_out[n_hits * 4 + 0] = @intCast(s);
                tiles_out[n_hits * 4 + 1] = uniq_poff[i];
                tiles_out[n_hits * 4 + 2] = uniq_cnt[i];
                tiles_out[n_hits * 4 + 3] = 0;
                n_hits += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (uniq_cnt[i] << 16);
            } else {
                miss_idx[n_misses] = i;
                n_misses += 1;
            }
        }
        var n_prot: usize = n_uniq;
        if (ec.pf_active) {
            for (0..ec.pf_count) |pi| {
                if (n_prot < protected.len) {
                    protected[n_prot] = ec.pf_slots[pi];
                    n_prot += 1;
                }
            }
        }
        if (n_misses > 1) {
            for (1..n_misses) |j| {
                const mi = miss_idx[j];
                const me = uniq_eids[mi];
                var k = j;
                while (k > 0 and uniq_eids[miss_idx[k - 1]] > me) : (k -= 1) {
                    miss_idx[k] = miss_idx[k - 1];
                }
                miss_idx[k] = mi;
            }
        }
        var res: SplitUnionMb = .{ .n_hits = n_hits, .n_hits_c1 = 0, .n_misses = n_misses, .n_misses_c1 = 0, .n_jobs = 0, .cnt_hist = .{ 0, 0, 0, 0 }, .miss_tiles = undefined };
        for (0..n_uniq) |i| {
            const cidx: usize = @min(@as(usize, uniq_cnt[i]), 4) - 1;
            res.cnt_hist[cidx] += 1;
        }
        if (n_hits > 0) {
            var hit_tmp: [32][4]u32 = undefined;
            var h1: usize = 0;
            for (0..n_hits) |hi| {
                const t = [4]u32{ tiles_out[hi * 4 + 0], tiles_out[hi * 4 + 1], tiles_out[hi * 4 + 2], tiles_out[hi * 4 + 3] };
                hit_tmp[hi] = t;
                if (t[2] == 1) h1 += 1;
            }
            res.n_hits_c1 = h1;
            var p1: usize = 0;
            var p24: usize = h1;
            for (0..n_hits) |hi| {
                const dst = if (hit_tmp[hi][2] == 1) blk: {
                    const d = p1;
                    p1 += 1;
                    break :blk d;
                } else blk: {
                    const d = p24;
                    p24 += 1;
                    break :blk d;
                };
                tiles_out[dst * 4 + 0] = hit_tmp[hi][0];
                tiles_out[dst * 4 + 1] = hit_tmp[hi][1];
                tiles_out[dst * 4 + 2] = hit_tmp[hi][2];
                tiles_out[dst * 4 + 3] = hit_tmp[hi][3];
            }
        }
        for (0..n_misses) |m| {
            const i = miss_idx[m];
            const eid = uniq_eids[i];
            const key: usize = layer * 256 + eid;
            if (inflight_pf_idx[i] >= 0) {
                const pi: usize = @intCast(inflight_pf_idx[i]);
                const pslot = ec.pf_slots[pi];
                protected[i] = pslot;
                ec.misses += 1;
                smap[eid] = @intCast(pslot);
                res.miss_tiles[m] = .{ @intCast(pslot), uniq_poff[i], uniq_cnt[i], 0 };
                if (ec.evict_lfu) ec.heat[key] +|= (uniq_cnt[i] << 16);
                continue;
            }
            const pslot = ec.evictVictim(protected[0..n_prot]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            protected[i] = pslot;
            ec.misses += 1;
            ec.loads += 1;
            ec.enqueueExpert(layer, eid, psu, false, &res.n_jobs);
            smap[eid] = @intCast(pslot);
            res.miss_tiles[m] = .{ @intCast(pslot), uniq_poff[i], uniq_cnt[i], 0 };
            if (ec.evict_lfu) ec.heat[key] +|= (uniq_cnt[i] << 16);
        }
        if (n_misses > 0) {
            var miss_tmp: [32][4]u32 = undefined;
            var m1: usize = 0;
            for (0..n_misses) |mi| {
                miss_tmp[mi] = res.miss_tiles[mi];
                if (miss_tmp[mi][2] == 1) m1 += 1;
            }
            res.n_misses_c1 = m1;
            var p1: usize = 0;
            var p24: usize = m1;
            for (0..n_misses) |mi| {
                if (miss_tmp[mi][2] == 1) {
                    res.miss_tiles[p1] = miss_tmp[mi];
                    p1 += 1;
                } else {
                    res.miss_tiles[p24] = miss_tmp[mi];
                    p24 += 1;
                }
            }
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        return res;
    }

    fn prefetchNextMb(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pf_saved: *const [4][8]u32, n_tok: usize, tk: usize, max_pf: usize) void {
        if (ec.trace_fd >= 0) {
            var tr: [4][]const u32 = undefined;
            for (0..n_tok) |t| tr[t] = pf_saved[t][0..tk];
            ec.trace(3, next_layer, tr[0..n_tok], null);
        }
        if (max_pf == 0) return;
        var pf_prot: [48]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
        // Prioritize experts shared across >=2 tokens in the batch, then top-k by rank.
        var cands: [32]u32 = undefined;
        var counts: [32]u8 = undefined;
        var nc: usize = 0;
        for (0..tk) |si| {
            for (0..n_tok) |t| {
                const eid = pf_saved[t][si];
                if (eid >= 256) continue;
                var found = false;
                for (cands[0..nc], 0..) |c0, ci| {
                    if (c0 == eid) {
                        counts[ci] +|= 1;
                        found = true;
                        break;
                    }
                }
                if (!found and nc < 32) {
                    cands[nc] = eid;
                    counts[nc] = 1;
                    nc += 1;
                }
            }
        }
        // Stable sort descending by frequency (multi-token hits first!)
        if (nc > 1) {
            for (1..nc) |j| {
                const ce = cands[j];
                const cc = counts[j];
                var k = j;
                while (k > 0 and counts[k - 1] < cc) : (k -= 1) {
                    cands[k] = cands[k - 1];
                    counts[k] = counts[k - 1];
                }
                cands[k] = ce;
                counts[k] = cc;
            }
        }
        var pend_keys: [32]usize = undefined;
        var pend_slots: [32]i32 = undefined;
        var n_jobs: usize = 0;
        var n_pf: usize = 0;
        for (cands[0..nc]) |eid| {
            if (n_pf >= max_pf or n_pf >= pend_keys.len) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                ec.slot_key[psu] = -1;
            }
            if (pcnt < 48) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
            ec.enqueueExpert(next_layer, eid, psu, false, &n_jobs);
            pend_keys[n_pf] = key;
            pend_slots[n_pf] = pslot;
            n_pf += 1;
            ec.loads += 1;
        }
        if (ec.runJobsKind(r, n_jobs, 3)) |_| {
            for (0..n_pf) |i| {
                const key = pend_keys[i];
                const pslot = pend_slots[i];
                const psu: usize = @intCast(pslot);
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                ec.touchLru(pslot);
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            }
        } else |_| {}
    }

    fn beginPrefetchNextMb(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pf_saved: *const [4][8]u32, n_tok: usize, tk: usize, max_pf: usize) void {
        if (ec.pf_active) ec.finishPrefetch(r) catch {};
        if (max_pf == 0) return;
        if (ec.n_bg == 0) {
            ec.prefetchNextMb(r, next_layer, pf_saved, n_tok, tk, max_pf);
            return;
        }
        if (ec.trace_fd >= 0) {
            var tr: [4][]const u32 = undefined;
            for (0..n_tok) |t| tr[t] = pf_saved[t][0..tk];
            ec.trace(3, next_layer, tr[0..n_tok], null);
        }
        var pf_prot: [48]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
        var cands: [32]u32 = undefined;
        var counts: [32]u8 = undefined;
        var nc: usize = 0;
        for (0..tk) |si| {
            for (0..n_tok) |t| {
                const eid = pf_saved[t][si];
                if (eid >= 256) continue;
                var found = false;
                for (cands[0..nc], 0..) |c0, ci| {
                    if (c0 == eid) {
                        counts[ci] +|= 1;
                        found = true;
                        break;
                    }
                }
                if (!found and nc < 32) {
                    cands[nc] = eid;
                    counts[nc] = 1;
                    nc += 1;
                }
            }
        }
        if (nc > 1) {
            for (1..nc) |j| {
                const ce = cands[j];
                const cc = counts[j];
                var k = j;
                while (k > 0 and counts[k - 1] < cc) : (k -= 1) {
                    cands[k] = cands[k - 1];
                    counts[k] = counts[k - 1];
                }
                cands[k] = ce;
                counts[k] = cc;
            }
        }
        const min_cnt: u8 = blk: {
            if (std.c.getenv("TF_VK_PF_MIN_CNT")) |ep| {
                const v = std.fmt.parseInt(u8, std.mem.span(ep), 10) catch 1;
                break :blk if (v < 1) 1 else v;
            }
            break :blk 1;
        };
        const cap = @min(max_pf, @as(usize, 8));
        var n_jobs: usize = 0;
        var n_pf: usize = 0;
        for (cands[0..nc], 0..) |eid, ci| {
            if (n_pf >= cap) break;
            if (counts[ci] < min_cnt) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictim(pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            const old_k = ec.slot_key[psu];
            if (old_k >= 0) {
                ec.key_to_slot[@intCast(old_k)] = -1;
                ec.slot_key[psu] = -1;
            }
            if (pcnt < 48) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
            const j0: u32 = @intCast(n_jobs);
            ec.enqueuePfExpert(next_layer, eid, psu, @intCast(n_pf), &n_jobs);
            ec.pf_keys[n_pf] = key;
            ec.pf_old_keys[n_pf] = old_k;
            ec.pf_slots[n_pf] = pslot;
            ec.pf_job_start[n_pf] = j0;
            ec.pf_job_end[n_pf] = @intCast(n_jobs);
            ec.pf_published[n_pf] = false;
            ec.pf_needed[n_pf] = false;
            ec.pf_state[n_pf].store(0, .release);
            ec.pf_cancel[n_pf].store(0, .release);
            ec.pf_jobs_done[n_pf].store(0, .release);
            ec.pf_jobs_ok[n_pf].store(1, .release);
            n_pf += 1;
            ec.loads += 1;
        }
        if (n_jobs == 0) return;
        ec.pf_count = n_pf;
        ec.pf_n_jobs = n_jobs;
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.job_kind.store(2, .release);
        ec.n_jobs.store(@intCast(n_jobs), .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        ec.pf_active = true;
    }

    fn finishPrefetch(ec: *ExpertCache, r: ?*reader_mod.Reader) !void {
        if (!ec.pf_active) return;
        const t0 = nowNs();
        while (ec.done_cnt.load(.acquire) < ec.pf_n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.pf_stat_join_ns += nowNs() - t0;
        ec.job_state.store((@as(u64, ec.cur_gen) << 32) | 0xFFFF_FFFF, .release);
        ec.pf_active = false;
        var needed_err = false;
        for (0..ec.pf_count) |pi| {
            if (ec.pf_published[pi]) continue;
            const pslot = ec.pf_slots[pi];
            const psu: usize = @intCast(pslot);
            const key = ec.pf_keys[pi];
            var ok = (ec.pf_jobs_ok[pi].load(.acquire) == 1);
            if (!ok and ec.pf_needed[pi]) {
                if (r) |reader| {
                    var retry_ok = true;
                    const j0 = ec.pf_job_start[pi];
                    const j1 = ec.pf_job_end[pi];
                    for (j0..j1) |ji| {
                        if (!ec.loadOneProj(reader, ec.pf_jobs[ji], 0, false, ec.test_fail_pf_retry)) {
                            retry_ok = false;
                            break;
                        }
                    }
                    if (retry_ok) {
                        ok = true;
                        ec.pf_stat_retry_ok += 1;
                        std.debug.print("VK_PF_RETRY_OK key={d} slot={d}\n", .{ key, pslot });
                    } else {
                        ec.pf_stat_retry_fail += 1;
                        std.debug.print("VK_PF_RETRY_FAIL key={d} slot={d}\n", .{ key, pslot });
                    }
                } else {
                    ec.pf_stat_retry_fail += 1;
                }
            }
            if (ok) {
                if (ec.key_to_slot[key] < 0) {
                    ec.slot_key[psu] = @intCast(key);
                    ec.key_to_slot[key] = pslot;
                    ec.touchLru(pslot);
                    if (ec.evict_lfu and ec.pf_needed[pi]) ec.heat[key] +|= (1 << 14);
                }
            } else if (ec.pf_needed[pi]) {
                ec.slot_key[psu] = -1;
                if (ec.key_to_slot[key] == pslot) ec.key_to_slot[key] = -1;
                needed_err = true;
            }
        }
        ec.pf_count = 0;
        ec.pf_n_jobs = 0;
        if (needed_err) return error.ExpertReadFailed;
    }

    fn runJobs(ec: *ExpertCache, r: *reader_mod.Reader, n_jobs: usize) !void {
        return ec.runJobsKind(r, n_jobs, 0);
    }

    fn runJobsKind(ec: *ExpertCache, r: *reader_mod.Reader, n_jobs: usize, kind: u8) !void {
        if (n_jobs == 0) return;
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_jobs == 1) {
            for (0..n_jobs) |i| _ = ec.loadOneProj(r, ec.miss_jobs[i], 0, true, kind == 3);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_jobs);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.job_kind.store(kind, .release);
        ec.n_jobs.store(nj32, .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                _ = ec.loadOneProj(r, ec.miss_jobs[idx], 0, true, kind == 3);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    fn runPleJobs(ec: *ExpertCache, n_jobs: usize) !void {
        if (n_jobs == 0) return;
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_jobs == 1) {
            for (0..n_jobs) |i| ec.loadOnePleJob(ec.ple_jobs[i], 0);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_jobs);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.job_kind.store(1, .release);
        ec.n_jobs.store(nj32, .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                ec.loadOnePleJob(ec.ple_jobs[idx], 0);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    fn prefetchStaging(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pred_picks: []const u32, max_st: usize) void {
        ec.stage_count = 0;
        if (max_st == 0) return;
        const cap = @min(max_st, max_stage_slots);
        var n_jobs: usize = 0;
        for (pred_picks) |eid| {
            if (ec.stage_count >= cap) break;
            if (eid >= 256) continue;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            var dup = false;
            for (0..ec.stage_count) |si| if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                dup = true;
                break;
            };
            if (dup) continue;
            const si = ec.stage_count;
            ec.stage_key[si] = @intCast(key);
            ec.stage_count += 1;
            ec.loads += 1;
            ec.enqueueExpert(next_layer, eid, si, true, &n_jobs);
        }
        ec.runJobs(r, n_jobs) catch {
            ec.stage_count = 0;
        };
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const LayerSets = struct {
    is_linear: bool,
    has_ple: bool,
    s_ple_key: i32 = -1,
    s_ple_val: i32 = -1,
    s_ple_gate: i32 = -1,
    s_ple_conv: i32 = -1,
    s_attn_norm: i32 = -1,
    s_attn_down: i32 = -1,
    s_attn_inj: i32 = -1,
    s_attn_up: i32 = -1,
    s_qkv: i32 = -1,
    s_z: i32 = -1,
    s_b: i32 = -1,
    s_a: i32 = -1,
    s_gdn_front: i32 = -1,
    s_gdn_recur: i32 = -1,
    s_q: i32 = -1,
    s_k: i32 = -1,
    s_v: i32 = -1,
    s_qsa_prep: i32 = -1,
    s_qsa_attn: i32 = -1,
    s_wout: i32 = -1,
    s_mlp_wbnorm: i32 = -1,
    s_mlp_down: i32 = -1,
    s_mlp_inj: i32 = -1,
    s_mlp_up: i32 = -1,
    s_router_logits: i32 = -1,
    s_pf_router_logits: i32 = -1,
    s_sh_gua: i32 = -1,
    s_sh_down: i32 = -1,
    s_ple_gate_t1: i32 = -1,
    s_attn_norm_t1: i32 = -1,
    s_attn_inj_t1: i32 = -1,
    s_attn_up_t1: i32 = -1,
    s_qsa_prep_t1: i32 = -1,
    s_qsa_attn_t1: i32 = -1,
    s_mlp_wbnorm_t1: i32 = -1,
    s_mlp_inj_t1: i32 = -1,
    s_mlp_up_t1: i32 = -1,
    s_router_logits_t1: i32 = -1,
    s_sh_gua_t1: i32 = -1,
    b_conv: ?VkBuf = null,
    b_state: ?VkBuf = null,
    hmx_qkv: ?*anyopaque = null,
    hmx_z: ?*anyopaque = null,
    hmx_wout: ?*anyopaque = null,
    hmx_q: ?*anyopaque = null,
    hmx_k: ?*anyopaque = null,
    hmx_v: ?*anyopaque = null,
    b_kc_id: i32 = -1,
    b_vc_id: i32 = -1,
    b_qn_id: i32 = -1,
    b_kn_id: i32 = -1,
    s_qsa_prep_mb: i32 = -1,
    s_qsa_attn_mb: i32 = -1,
    s_attn_norm_mb: i32 = -1,
    s_attn_down_mb: i32 = -1,
    s_attn_inj_mb: i32 = -1,
    s_attn_up_mb: i32 = -1,
    s_mlp_wbnorm_mb: i32 = -1,
    s_mlp_down_mb: i32 = -1,
    s_mlp_inj_mb: i32 = -1,
    s_mlp_up_mb: i32 = -1,
    s_router_logits_mb: i32 = -1,
    wb_w_id: i32 = -1,
    wb_s_id: i32 = -1,
    wb_b_id: i32 = -1,
    wa_w_id: i32 = -1,
    wa_s_id: i32 = -1,
    wa_b_id: i32 = -1,
    cw_id: i32 = -1,
    alog_id: i32 = -1,
    dt_id: i32 = -1,
    gnorm_id: i32 = -1,
    s_b_mb: i32 = -1,
    s_a_mb: i32 = -1,
    s_gdn_front_mb: i32 = -1,
    s_gdn_recur_mb: i32 = -1,
    sg_w_id: i32 = -1,
    sg_s_id: i32 = -1,
    sg_b_id: i32 = -1,
    su_w_id: i32 = -1,
    su_s_id: i32 = -1,
    su_b_id: i32 = -1,
    sd_w_id: i32 = -1,
    sd_s_id: i32 = -1,
    sd_b_id: i32 = -1,
    s_sh_gua_mb: i32 = -1,
    s_sh_down_mb: i32 = -1,
    // 4-token speculative verify (MTP depth > 1) descriptor sets bound to decode scratch buffers
    s_ple_key_d4: i32 = -1,
    s_ple_val_d4: i32 = -1,
    s_ple_gate_d4: [4]i32 = @splat(-1),
    s_attn_down_d4: i32 = -1,
    s_attn_inj_d4: i32 = -1,
    s_attn_up_d4: i32 = -1,
    s_qkv_d4: i32 = -1,
    s_z_d4: i32 = -1,
    s_b_d4: i32 = -1,
    s_a_d4: i32 = -1,
    s_gdn_front_d4: i32 = -1,
    s_gdn_recur_d4: i32 = -1,
    s_q_d4: i32 = -1,
    s_k_d4: i32 = -1,
    s_v_d4: i32 = -1,
    s_qsa_prep_d4: i32 = -1,
    s_qsa_attn_d4: i32 = -1,
    s_wout_d4: i32 = -1,
    s_mlp_down_d4: i32 = -1,
    s_mlp_inj_d4: i32 = -1,
    s_mlp_up_d4: i32 = -1,
    s_router_logits_d4: i32 = -1,
    s_pf_router_logits_d4: i32 = -1,
    s_sh_gua_d4: i32 = -1,
    s_sh_down_d4: i32 = -1,
};

const MtpSets = struct {
    b_emb: VkBuf,
    b_saved_h: VkBuf,
    s_pre_norm0: i32,
    s_pre_norm1: i32,
    s_pre_norm: [4]i32,
    s_pre_norm_self: i32,
    s_pre_norm_saved: i32,
    s_fc_emb: i32,
    s_fc_hid: [4]i32,
    s_add_fe: i32,
    s_attn_norm: i32,
    s_attn_down: i32,
    s_attn_inj: i32,
    s_attn_up: i32,
    s_q: i32,
    s_k: i32,
    s_v: i32,
    s_qsa_prep: i32,
    s_qsa_attn: i32,
    s_wout: i32,
    s_mlp_wbnorm: i32,
    s_mlp_down: i32,
    s_mlp_inj: i32,
    s_mlp_up: i32,
    s_router_logits: i32,
    s_sh_gua: i32,
    s_sh_down: i32,
    s_wb: i32,
    s_final_norm: i32,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: LmSets,
    s_lm_head_tail: i32 = -1,
};

const PcWbNorm = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32 };
const PcQ8 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32 };
const PcBf16 = extern struct { n: u32, k: u32, act: u32, streams: u32 };
const PcUpMix = extern struct { hidden: u32, streams: u32, k: u32 };
const PcGdnFront = extern struct { keys: u32, values: u32, conv_bf16: u32 };
const PcGdnRecur = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32 };
const PcRouterLogits = extern struct { k: u32, experts: u32 };
const PcRouteTopk = extern struct { experts: u32, topk: u32 };
const PcMoe = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGus = extern struct { slots: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcArgmax = extern struct { vocab: u32 };
const PcHead1bPrep = extern struct { d: u32, n_tok: u32 };
const PcHead1bScan = extern struct { vocab: u32, n_tok: u32 };
const PcHead1bRescore = extern struct { k: u32, n_cand: u32 };
const PcHead1bRescoreP = extern struct { k: u32, n_cand: u32, part_rows: u32 };
const PcHead1bArgmax = extern struct { n_cand: u32 };

fn head1bWorker(w_u32: [*]const u32, sc_u16: [*]const u16, bi_u16: [*]const u16, out_bits: [*]u32, out_scale: [*]u16, row0: usize, row1: usize) void {
    const D: usize = 2048;
    const K8: usize = D / 8; // 256 u32s per row
    const G: usize = D / 64; // 32 groups per row
    var buf: [D]f32 = undefined;
    var row: usize = row0;
    while (row < row1) : (row += 1) {
        const wr = w_u32 + row * K8;
        const sr = sc_u16 + row * G;
        const br = bi_u16 + row * G;
        for (0..G) |g| {
            const sc = bf(sr[g]);
            const bi = bf(br[g]);
            const wbase = g * 8;
            const dbase = g * 64;
            for (0..8) |u| {
                const w8 = wr[wbase + u];
                inline for (0..8) |b| {
                    const nib: f32 = @floatFromInt((w8 >> @intCast(b * 4)) & 15);
                    buf[dbase + u * 8 + b] = @mulAdd(f32, nib, sc, bi);
                }
            }
        }
        // 11-stage in-place FWHT-2048 (unnormalized; constant 1/sqrt(2048) cancels in argmax/top-K)
        var h: usize = 1;
        while (h < D) : (h <<= 1) {
            const h2 = h << 1;
            var i: usize = 0;
            while (i < D) : (i += h2) {
                for (0..h) |j| {
                    const a = buf[i + j];
                    const b = buf[i + j + h];
                    buf[i + j] = a + b;
                    buf[i + j + h] = a - b;
                }
            }
        }
        var sum_abs: f32 = 0.0;
        const dst_b = out_bits + row * 64;
        for (0..64) |wi| {
            var bits: u32 = 0;
            const base = wi * 32;
            for (0..32) |b| {
                const v = buf[base + b];
                sum_abs += @abs(v);
                if (v >= 0.0) bits |= (@as(u32, 1) << @intCast(b));
            }
            dst_b[wi] = bits;
        }
        out_scale[row] = roundBf16(sum_abs / 2048.0);
    }
}

fn buildHead1bFromQ4(w_lm: Q8Mat, out_bits: []u32, out_scale: []u16, vocab: u32) void {
    const w_u32 = w_lm.w.asU32().ptr;
    const sc_u16 = w_lm.s.asU16().ptr;
    const bi_u16 = w_lm.b.asU16().ptr;
    const n_threads: usize = 4;
    const total: usize = vocab;
    const chunk: usize = (total + n_threads - 1) / n_threads;
    var threads: [n_threads]?std.Thread = @splat(null);
    for (0..n_threads) |ti| {
        const r0 = ti * chunk;
        const r1 = @min(total, r0 + chunk);
        if (r0 >= r1) continue;
        threads[ti] = std.Thread.spawn(.{}, head1bWorker, .{ w_u32, sc_u16, bi_u16, out_bits.ptr, out_scale.ptr, r0, r1 }) catch null;
        if (threads[ti] == null) {
            head1bWorker(w_u32, sc_u16, bi_u16, out_bits.ptr, out_scale.ptr, r0, r1);
        }
    }
    for (threads) |mt| {
        if (mt) |th| th.join();
    }
}
const PcShGua = extern struct { n: u32, k: u32 };
const PcComb = extern struct { hidden: u32, topk: u32 };
const PcWb = extern struct { hidden: u32, streams: u32, round_hf: u32 };
const PcQsaPrep = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos: u32, eps: f32, log2base: f32 };
const PcQsaAttn = extern struct { nq: u32, nkv: u32, hd: u32, ntok: u32, scale: f32 };
const PcPleGate = extern struct { hidden: u32, streams: u32, eps: f32 };
const PcPleConv = extern struct { wide: u32, taps: u32, dil: u32 };
const PcQ8M2 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32 };
const PcGdnFrontM2 = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32 };
const PcGdnRecurM2 = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32 };
const PcPleConvM2 = extern struct { wide: u32, taps: u32, dil: u32, cur_bank: u32 };
const PcMtpPreNorm = extern struct { hidden: u32, wide: u32, eps: f32 };
const PcMtpAddFe = extern struct { hidden: u32 };
const PcMoeGusM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGusMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeGusMbSplit = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32, tile_off: u32 };
const PcMoeDownMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeDownMbSplit = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32, tile_off: u32 };
const PcQsaPrepMb = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, eps: f32, log2base: f32, tok_off: u32 = 0 };
const PcQsaAttnMb = extern struct { nq: u32, nkv: u32, hd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, scale: f32, tok_off: u32 = 0 };
const PcQ4SnMb = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcBf16Mb = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcUpMixMb = extern struct { hidden: u32, streams: u32, k: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouterLogitsMb = extern struct { k: u32, experts: u32, out_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouteTopkMb = extern struct { experts: u32, topk: u32, log_stride: u32, pick_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnFrontMb = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnRecurMb = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcShGuaMb = extern struct { n: u32, k: u32, n_tok: u32 };
const PcRouterLogitsM2 = extern struct { k: u32, experts: u32, out_stride: u32 };
const PcWbNormM2 = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32, inj_stride: u32, tok_off: u32 = 0 };
const PcBf16M2 = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32 };
const PcCombM2 = extern struct { hidden: u32, topk: u32, wt_stride: u32 };
const PcWbM2 = extern struct { hidden: u32, streams: u32, round_hf: u32, inj_stride: u32 };

const PcCopy = extern struct { src_off: u32, dst_off: u32, n: u32 };

const INJ_STRIDE_B: usize = 256;
const RLOG_STRIDE_B: usize = 1280;

/// TF_VK_RLOG_TRACE=<pos>: for the token at that position, print each layer's router logits summary (top expert,
/// its logit, the sum and the sum of squares over all experts), so the single step and the pair pass can be
/// compared layer by layer. The router logits are a fixed linear function of the hidden state entering the MoE.
fn rlogTraceTarget() ?usize {
    const ep = std.c.getenv("TF_VK_RLOG_TRACE") orelse return null;
    return std.fmt.parseInt(usize, std.mem.span(ep), 10) catch null;
}

fn rlogTrace(path: []const u8, pos: usize, layer: usize, rl: []const f32) void {
    var top: usize = 0;
    var sum: f64 = 0;
    var sq: f64 = 0;
    for (rl, 0..) |v, e| {
        if (v > rl[top]) top = e;
        sum += v;
        sq += @as(f64, v) * v;
    }
    std.debug.print("VK_RLOG_TRACE path={s} pos={d} L={d} top={d} {d:.5} sum={d:.5} sq={d:.5}\n", .{ path, pos, layer, top, rl[top], sum, sq });
}

/// Next-layer expert prediction corrected by history (TF_VK_PF_HIST=1, default off until measured on the phones).
/// The early router pass (layer L's hidden state through layer L+1's router) misses experts the real router keeps
/// picking. This keeps, per (layer, expert), a running mean of (real logit - early logit): an exact mean over the
/// first 16 decode steps, then a 1/16 moving average. The corrected scores pick which experts are read ahead; the
/// real routing is untouched, so the output does not change.
const PfHistory = struct {
    layers: usize,
    experts: usize,
    bias: []f32,
    prev_pred: []f32,
    has_prev: []bool,
    seen: []u16,

    const window: u16 = 16;

    fn init(a: std.mem.Allocator, layers: usize, experts: usize) !PfHistory {
        const n = layers * experts;
        const bias = try a.alloc(f32, n);
        errdefer a.free(bias);
        const prev_pred = try a.alloc(f32, n);
        errdefer a.free(prev_pred);
        const has_prev = try a.alloc(bool, layers);
        errdefer a.free(has_prev);
        const seen = try a.alloc(u16, layers);
        @memset(bias, 0);
        @memset(prev_pred, 0);
        @memset(has_prev, false);
        @memset(seen, 0);
        return .{ .layers = layers, .experts = experts, .bias = bias, .prev_pred = prev_pred, .has_prev = has_prev, .seen = seen };
    }

    fn deinit(h: *PfHistory, a: std.mem.Allocator) void {
        a.free(h.bias);
        a.free(h.prev_pred);
        a.free(h.has_prev);
        a.free(h.seen);
    }

    /// The real router logits of `layer` arrived: move its bias toward (real - saved early prediction).
    fn observe(h: *PfHistory, layer: usize, real: []const f32) void {
        if (layer >= h.layers or real.len < h.experts or !h.has_prev[layer]) return;
        h.has_prev[layer] = false;
        if (h.seen[layer] < window) h.seen[layer] += 1;
        const alpha: f32 = 1.0 / @as(f32, @floatFromInt(h.seen[layer]));
        const b = h.bias[layer * h.experts ..][0..h.experts];
        const p = h.prev_pred[layer * h.experts ..][0..h.experts];
        for (b, p, real[0..h.experts]) |*bv, pv, rv| bv.* += alpha * ((rv - pv) - bv.*);
    }

    /// Top `out.len` experts of `layer` by early logit plus bias, best first. `remember` saves the early logits so
    /// the next observe() of that layer can learn from them (one position per step does).
    fn pick(h: *PfHistory, layer: usize, early: []const f32, out: []u32, remember: bool) void {
        if (layer >= h.layers or early.len < h.experts or out.len == 0) return;
        const b = h.bias[layer * h.experts ..][0..h.experts];
        if (remember) {
            @memcpy(h.prev_pred[layer * h.experts ..][0..h.experts], early[0..h.experts]);
            h.has_prev[layer] = true;
        }
        var best_val: [16]f32 = @splat(-std.math.inf(f32));
        var best_idx: [16]u32 = @splat(0);
        const k = @min(out.len, best_val.len);
        for (0..h.experts) |e| {
            const v = early[e] + b[e];
            if (v <= best_val[k - 1]) continue;
            var pos = k - 1;
            while (pos > 0 and v > best_val[pos - 1]) : (pos -= 1) {
                best_val[pos] = best_val[pos - 1];
                best_idx[pos] = best_idx[pos - 1];
            }
            best_val[pos] = v;
            best_idx[pos] = @intCast(e);
        }
        @memcpy(out[0..k], best_idx[0..k]);
    }
};

test "PfHistory learns a steady router offset and re-ranks the read-ahead" {
    const a = std.testing.allocator;
    var h = try PfHistory.init(a, 4, 6);
    defer h.deinit(a);
    const early = [_]f32{ 1.0, 0.8, 0.6, 0.1, 0.0, -0.5 };
    const real = [_]f32{ 0.5, 0.8, 0.6, 0.1, 3.0, -0.5 };
    var out: [3]u32 = undefined;
    h.pick(2, &early, &out, true);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &out);
    h.observe(2, &real);
    h.pick(2, &early, &out, true);
    try std.testing.expectEqualSlices(u32, &.{ 4, 1, 2 }, &out);
    // Without a saved prediction, observe() learns nothing.
    h.observe(1, &real);
    h.pick(1, &early, &out, false);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &out);
}
const PICKS_STRIDE_B: usize = 256;

/// TF_VK_MTP_DEPTH=1|2|3: speculative draft depth when MTP head + Q4 + Q2 experts are active.
/// Default 1 (2-token stepPair; fastest sustained throughput on UFS flash & 100% bit-exact with upstream).
/// Set to 2 or 3 to opt into multi-token stepMulti experiments.
pub fn envMtpDepth() u32 {
    if (std.c.getenv("TF_VK_MTP_DEPTH")) |ep| {
        const v = std.fmt.parseInt(u32, std.mem.span(ep), 10) catch 1;
        return @max(@as(u32, 1), @min(v, 3));
    }
    return 1;
}

/// TF_VK_PREFILL_CHUNK=N: prefill N prompt tokens per layer pass (layer-major), so each layer's routed
/// experts are read once per chunk instead of once per token pair. 0 or unset = off (token-major path).
pub fn envPrefillChunk() u32 {
    const ep = std.c.getenv("TF_VK_PREFILL_CHUNK") orelse return 0;
    const v = std.fmt.parseInt(u32, std.mem.span(ep), 10) catch return 0;
    if (v == 0) return 0;
    return @max(@as(u32, 2), @min(v, 1024));
}

pub fn envHmxPrefill() bool {
    const ep = std.c.getenv("TF_VK_HMX_PREFILL") orelse return false;
    const s = std.mem.span(ep);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

/// Enable grouped-by-expert batched 2-bit MoE GEMM in chunked prefill.
/// Controlled by TF_VK_PREFILL_MOE_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_MOE_MB=0).
pub fn envPrefillMoeMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_MOE_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched QSA prep+attn (4 query tokens/WG, 4x KV reuse, subgroupAdd) in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_QSA_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_QSA_MB=0).
pub fn envPrefillQsaMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_QSA_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched A1/A5 HC + router kernels in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_HC_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_HC_MB=0).
pub fn envPrefillHcMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_HC_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched GDN conv1d + L2-hot recurrence in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_GDN_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_GDN_MB=0).
pub fn envPrefillGdnMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_GDN_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Layer-major prefill state. A "unit" is what one decode pass carries: a token pair when the draft head
/// is loaded (M2 kernels), one token otherwise. Each unit's activations live here between layers and are
/// copied in and out of the fixed scratch buffers, so every unit runs the exact decode kernels.
const ChunkPrefill = struct {
    max_tok: u32,
    unit_tok: u32,
    max_units: u32,
    h_bytes: u32, // b_h per unit
    ple_bytes: u32, // b_ple_emb per unit
    snap_stride: u32,
    off_mixed: u32,
    off_picks: u32,
    off_wts: u32,
    off_inj: u32,
    sz_mixed: u32,
    sz_picks: u32,
    sz_inj: u32,
    b_h: VkBuf,
    b_snap: VkBuf,
    b_ple: VkBuf,
    b_umap: VkBuf,
    s_h_in: i32,
    s_h_out: i32,
    s_ple_in: i32,
    s_snap_h: i32,
    s_snap_mixed: i32,
    s_snap_picks: i32,
    s_snap_wts: i32,
    s_snap_inj: i32,
    s_rest_h: i32,
    s_rest_mixed: i32,
    s_rest_picks: i32,
    s_rest_wts: i32,
    s_rest_inj: i32,
    s_umap_in: i32,
    pin_list: []i32,
    n_uniq: []u32,
    flash_loads: u64 = 0,
    // Optional Hexagon v81 HMX dense-prefill staging (allocated only when TF_VK_HMX_PREFILL=1).
    hmx_on: bool = false,
    b_hmx_mixed: VkBuf = undefined,
    b_hmx_gdn_in: VkBuf = undefined,
    b_hmx_qsa_in: VkBuf = undefined,
    b_hmx_attn_out: VkBuf = undefined,
    b_hmx_branch: VkBuf = undefined,
    b_hmx_inj: VkBuf = undefined,
    s_hmx_mixed_out: i32 = -1,
    s_hmx_mixed_in: i32 = -1,
    s_hmx_gdn_in: i32 = -1,
    s_hmx_qsa_in: i32 = -1,
    s_hmx_gdn_out: i32 = -1,
    s_hmx_qsa_out: i32 = -1,
    s_hmx_branch_in: i32 = -1,
    s_hmx_inj_out: i32 = -1,
    s_hmx_inj_in: i32 = -1,
    // Optional grouped-by-expert batched 2-bit MoE prefill buffers (TF_VK_PREFILL_MOE_MB=1 / TF_VK_PREFILL_MB=1).
    moe_mb_on: bool = false,
    b_moe_x_mb: VkBuf = undefined,
    b_moe_act_mb: VkBuf = undefined,
    b_moe_ys_mb: VkBuf = undefined,
    b_moe_tiles: VkBuf = undefined,
    b_moe_tiles_alt: VkBuf = undefined,
    b_moe_pairs: VkBuf = undefined,
    s_moe_gus_mb: i32 = -1,
    s_moe_gus_mb_alt: i32 = -1,
    s_moe_down_mb: i32 = -1,
    s_moe_down_mb_alt: i32 = -1,
    s_moe_ys_in: i32 = -1,
    // Optional batched QSA prefill (TF_VK_PREFILL_QSA_MB=1 / TF_VK_PREFILL_MB=1).
    qsa_mb_on: bool = false,
    b_qsa_q_mb: VkBuf = undefined,
    // Optional batched GDN prefill (TF_VK_PREFILL_GDN_MB=1 / TF_VK_PREFILL_MB=1).
    gdn_mb_on: bool = false,
    b_gdn_front_mb: VkBuf = undefined,
    // Single-submit MTP absorb staging (allocated when mtp != null).
    b_mtp_emb_ck: VkBuf = undefined,
    s_mtp_emb_in: i32 = -1,
    // Optional batched A1/A5 HC + router prefill (TF_VK_PREFILL_HC_MB=1 / TF_VK_PREFILL_MB=1).
    hc_mb_on: bool = false,
    b_hc_normed: VkBuf = undefined,
    b_hc_low: VkBuf = undefined,
    b_mlp_mixed_mb: VkBuf = undefined,
    b_mlp_inj_mb: VkBuf = undefined,
    b_rlog_mb: VkBuf = undefined,
    b_picks_mb: VkBuf = undefined,
    b_wts_mb: VkBuf = undefined,
    s_route_topk_mb: i32 = -1,
    // Batched c_moe rest (shared MLP + combine + writeback) when hc_mb_on & moe_mb_on.
    b_sh_act_mb: VkBuf = undefined,
    b_sh_out_mb: VkBuf = undefined,
    s_combine_mb: i32 = -1,
    s_wb_mb: i32 = -1,
};

pub fn envMtpAdapt() bool {
    if (std.c.getenv("TF_VK_MTP_ADAPT")) |ep| {
        const s = std.mem.span(ep);
        return s.len > 0 and s[0] == '1';
    }
    return false;
}

fn envF32(name: [*:0]const u8, def: f32) f32 {
    if (std.c.getenv(name)) |ep| {
        return std.fmt.parseFloat(f32, std.mem.span(ep)) catch def;
    }
    return def;
}

pub fn envCacheMb() ?usize {
    if (std.c.getenv("TF_VK_CACHE_MB")) |env| {
        if (std.fmt.parseInt(usize, std.mem.span(env), 10)) |v| return @max(@as(usize, 256), @min(v, 7680)) else |_| {}
    }
    return null;
}

fn pickSafeCacheMb(_: std.Io, _: std.mem.Allocator, q4_mode: bool, hmx_prefill: bool, exp_q2: bool) usize {
    if (envCacheMb()) |v| return v;
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return 1280;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    var used: usize = 0;
    while (used < buf.len) {
        const n = std.c.read(fd, buf[used..].ptr, buf.len - used);
        if (n <= 0) break;
        used += @intCast(n);
    }
    var total_mb: usize = 0;
    var avail_mb: usize = 0;
    var it = std.mem.splitScalar(u8, buf[0..used], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemTotal:".len..], ' ');
            if (tok_it.next()) |kb_s| total_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemAvailable:".len..], ' ');
            if (tok_it.next()) |kb_s| avail_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        }
    }
    if (avail_mb > 0) {
        // With Q4_ALL dense (~1.1 GB) + 2048-ctx KV (~180 MB) + tokenizer (~80 MB), 16 GB phones fit 4608 MB cleanly.
        // On 12 GB phones (total_mb < 13500) with HMX (+860 MB ION weights), cap expert cache at 3584 MB
        // so Android kswapd/zram never evicts engine RSS into swap and causes thermal spikes.
        // On 8 GB phones (total_mb < 9500, e.g. Galaxy S24), cap expert cache at 1280 MB and leave a larger reserve
        // so Android's LMK does not kill the process under memory pressure.
        const is_8gb = total_mb > 0 and total_mb < 9500;
        const cap: usize = if (is_8gb) (if (q4_mode) @as(usize, 1280) else 512) else if (total_mb >= 13500) (if (q4_mode and exp_q2) @as(usize, 7680) else 4608) else if (hmx_prefill) 3584 else if (q4_mode) 4608 else 2560;
        // The NPU's ~860 MB of ION weights are there whenever HMX prefill is on, whatever the phone's size.
        const hmx_res: usize = if (hmx_prefill) 900 else 0;
        const base_res: usize = if (is_8gb) (if (q4_mode) @as(usize, 1600) else 2500) else (if (q4_mode) @as(usize, 1200) else 2500);
        const reserve: usize = base_res + hmx_res;
        const floor_mb: usize = if (is_8gb) 384 else 512;
        if (avail_mb <= reserve + floor_mb) return floor_mb;
        return @min(cap, avail_mb - reserve);
    }
    return 1280;
}

pub const VkQwen4Engine = struct {
    a: std.mem.Allocator,
    model_dir: []u8,
    vk: *anyopaque,
    mc: cfg.Config,
    r: reader_mod.Reader,
    ec: ExpertCache,
    ple_policy: ngram.Policy,
    ple_weight_scale: f32,
    ple_tail_toks: [2]u32,
    layers: [40]LayerSets,

    D: u32,
    S: u32,
    W: u32,
    LR: u32,
    CH: u32,
    VW: u32,
    VH: u32,
    NQ: u32,
    NKV: u32,
    HD: u32,
    RD: u32,
    MI: u32,
    NE: u32,
    TK: u32,
    VOCAB: u32,
    MAX_CTX: u32,
    PW_STRIDE: u32,
    QSA_PW: u32,
    conv_bf16: bool,
    norm_mid_bf16: bool,
    log2_theta: f32,

    has_mtp: bool = false,
    mtp_depth: u32 = 0,
    mtp_adapt: bool = false,
    mtp_margin1: f32 = 0.6,
    mtp_margin2: f32 = 1.4,
    last_draft_margin: f32 = 0.0,
    q4_mode: bool = true,
    p_gemv: u32 = c.VK_PIPE_Q4_GEMV,
    p_gemv_sn: u32 = c.VK_PIPE_Q4_GEMV_SN,
    p_gemv_m2: u32 = c.VK_PIPE_Q4_GEMV_M2,
    p_gemv_sn_m2: u32 = c.VK_PIPE_Q4_GEMV_SN_M2,
    q4_sn_max_n: u32 = 4096,
    p_lm: u32 = c.VK_PIPE_Q8_GEMV,
    p_lm_m2: u32 = c.VK_PIPE_Q8_GEMV_M2,
    p_sh_gua: u32 = c.VK_PIPE_SHARED_GUA_Q4,
    p_sh_gua_m2: u32 = c.VK_PIPE_SHARED_GUA_Q4_M2,
    p_hc_up: u32 = c.VK_PIPE_HC_UP_MIX_Q4,
    p_hc_up_m2: u32 = c.VK_PIPE_HC_UP_MIX_Q4_M2,
    pf_max: usize = 2,
    async_pf: bool = false,
    pf_hist: ?PfHistory = null,
    mtp: ?MtpSets = null,
    ck: ?ChunkPrefill = null,
    cur_bank: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_accepted: u64 = 0,
    mtp_rejected: u64 = 0,

    b_h: VkBuf,
    b_picks: VkBuf,
    b_ple_emb: VkBuf,
    b_ple_tail: VkBuf,
    b_logits: VkBuf,
    b_am_out: VkBuf,
    b_pf_logs: VkBuf,
    b_rlog_host: VkBuf,
    b_pf_picks: VkBuf,

    s_route_topk: i32,
    s_pf_topk: i32 = -1,
    s_pf_topk_t1: i32 = -1,
    s_moe_gus: i32,
    s_moe_down: i32,
    s_moe_gus_m2: i32 = -1,
    s_moe_down_m2: i32 = -1,
    s_combine: i32,
    s_wb: i32,
    s_final_norm: i32,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: LmSets,
    s_argmax_p1: i32,
    s_argmax_p2: i32,

    s_route_topk_t1: i32 = -1,
    s_moe_gus_t1: i32 = -1,
    s_moe_down_t1: i32 = -1,
    s_combine_t1: i32 = -1,
    s_wb_t1: i32 = -1,
    s_combine_m2: i32 = -1,
    s_wb_m2: i32 = -1,
    s_final_norm_t1: i32 = -1,
    s_final_up_t1: i32 = -1,
    s_argmax_p1_t1: i32 = -1,
    s_argmax_p2_t1: i32 = -1,

    // 4-token speculative verify (MTP depth > 1) buffers & sets
    b_dec_tiles: VkBuf = undefined,
    b_miss_tiles: VkBuf = undefined,
    b_dec_pairs: VkBuf = undefined,
    s_route_topk_d4: i32 = -1,
    s_pf_topk_d4: i32 = -1,
    s_moe_gus_d4: i32 = -1,
    s_moe_gus_p1_d4: i32 = -1,
    s_moe_gus_p24_d4: i32 = -1,
    s_moe_down_d4: i32 = -1,
    s_moe_down_p1_d4: i32 = -1,
    s_moe_down_p24_d4: i32 = -1,
    s_moe_gus_miss_d4: i32 = -1,
    s_moe_gus_p1_miss_d4: i32 = -1,
    s_moe_gus_p24_miss_d4: i32 = -1,
    s_moe_down_miss_d4: i32 = -1,
    s_moe_down_p1_miss_d4: i32 = -1,
    s_moe_down_p24_miss_d4: i32 = -1,
    moe_gus_split: bool = false,
    moe_down_split: u8 = 0, // 0=off, 1=p1+p24, 2=old(1-row)+p24(2..4-row)
    batch_submit: bool = false,
    s_final_down_d4: i32 = -1,
    s_final_up_d4: i32 = -1,
    s_lm_head_d4: LmSets = .{},
    s_argmax_p1_d4: [4]i32 = @splat(-1),
    s_argmax_p2_d4: [4]i32 = @splat(-1),

    // HEAD1B (1-bit Hadamard lm_head shortlist + exact Q4 top-512 rescore, opt-in via TF_VK_HEAD1B=1|2)
    head1b_mode: u8 = 0,
    s_h1b_prep: i32 = -1,
    s_h1b_scan: i32 = -1,
    s_h1b_rescore: i32 = -1,
    s_h1b_argmax: i32 = -1,
    h1b_part_rows: u32 = 0,

    spec_topk: usize = 8,
    spec_max: usize = 2,
    spec_margin: f32 = 0.10,
    hmx_prefill: bool = false,
    want_hmx_prefill: bool = false,
    want_prefill_chunk: u32 = 0,
    want_cache_mb: ?usize = null,
    thermal_st: c_int = 0,
    step_count: u64 = 0,
    pos: u32 = 0,
    stepped_ids: [16384]u32 = undefined,
    stepped_len: u32 = 0,
    emb_loc: PleShardLoc = .{},
    ple_locs: [256]PleShardLoc = @splat(.{}),
    n_ple_shards: usize = 0,
    fast_decode_ple: bool = false,
    split_moe: bool = true,
    mtp_draft_vocab: u32 = 0,
    restore_failed_this_turn: bool = false,

    pub var bg_want = std.atomic.Value(bool).init(false);

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, max_ctx_in: u32) !*VkQwen4Engine {
        const exp_bits: u8 = envExpBits();
        var p: cfg.Problem = .{};
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 24));
        defer a.free(cfg_txt);
        var mc = try cfg.parse(a, cfg_txt, &p);
        errdefer mc.deinit();

        const q4_mode: bool = blk: {
            if (std.c.getenv("TF_VK_Q4")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            break :blk true;
        };
        const cache_mb = pickSafeCacheMb(io, a, q4_mode, envHmxPrefill() and envPrefillChunk() > 0, exp_bits == 2);
        const q4_lm: bool = blk: {
            if (std.c.getenv("TF_VK_Q4_LM")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') break :blk true;
            }
            break :blk q4_mode;
        };
        var ssbo_max: u64 = 0;
        var ssbo_align: u64 = 0;
        if (c.tf_vk_l0_probe_limits(&ssbo_max, &ssbo_align) != 0) return error.VkOpenFailed;
        ssbo_align = @max(ssbo_align, 1);
        const lm_bytes: usize = mc.vocab * mc.hidden / @as(usize, if (q4_lm) 2 else 1);
        const ec_plan = try ExpertCache.plan(cache_mb, @intCast(mc.intermediate), @intCast(mc.hidden), exp_bits).fit(cache_mb, lm_bytes, ssbo_max, ssbo_align);
        const use_parts = ec_plan.n_parts > 0;
        const lm_limit: usize = if (use_parts) ssbo_max else 0;
        const use_4bank: bool = ec_plan.n_banks == 4;

        var pipes = [_]c.TfVkSpv{
            spv(&spv_hc_wb_norm, 5, 20),
            spv(&spv_q8_gemv, 5, 20),
            spv(&spv_bf16_gemv, 3, 16),
            spv(&spv_hc_up_mix, 6, 12),
            spv(&spv_gdn_front, 4, 12),
            spv(&spv_gdn_recur, 7, 20),
            spv(&spv_writeback, 3, 12),
            spv(&spv_router_route, 5, 12),
            if (use_4bank) spv(&spv_moe_q2_4b, 10, 36) else if (exp_bits == 2) spv(&spv_moe_q2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_q3, 8, 36) else spv(&spv_moe_nvfp4, 8, 36),
            spv(&spv_swiglu, 3, 4),
            spv(&spv_shared_gua, 8, 8),
            spv(&spv_moe_combine, 3, 8),
            spv(&spv_qsa_prep, 6, 28),
            spv(&spv_qsa_attn, 5, 20),
            spv(&spv_ple_gate, 7, 12),
            spv(&spv_ple_conv, 5, 12),
            spv(&spv_router_logits, 4, 8),
            spv(&spv_route_topk, 3, 8),
            if (use_4bank) spv(&spv_moe_gate_up_silu_q2_4b, 11, 32) else if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2, 9, 32) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3, 9, 32) else spv(&spv_moe_gate_up_silu, 9, 32),
            spv(&spv_argmax_p1, 4, 4),
            spv(&spv_argmax_p2, 4, 0),
            spv(&spv_q8_gemv_sn, 5, 20),
            spv(&spv_q8_gemv_m2, 5, 24),
            spv(&spv_q8_gemv_sn_m2, 5, 24),
            spv(&spv_gdn_front_m2, 4, 20),
            spv(&spv_gdn_recur_m2, 7, 28),
            spv(&spv_ple_conv_m2, 5, 16),
            spv(&spv_mtp_pre_norm, 6, 12),
            spv(&spv_mtp_add_fe, 2, 4),
            spv(&spv_q4_gemv, 5, 20),
            spv(&spv_q4_gemv_sn, 5, 20),
            spv(&spv_q4_gemv_m2, 5, 24),
            spv(&spv_q4_gemv_sn_m2, 5, 24),
            if (use_4bank) spv(&spv_moe_gate_up_silu_q2_m2_4b, 10, 36) else if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2_m2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3_m2, 8, 36) else spv(&spv_moe_gate_up_silu_m2, 8, 36),
            if (use_4bank) spv(&spv_moe_q2_m2_4b, 9, 36) else if (exp_bits == 2) spv(&spv_moe_q2_m2, 7, 36) else if (exp_bits == 3) spv(&spv_moe_q3_m2, 7, 36) else spv(&spv_moe_nvfp4_m2, 7, 36),
            spv(&spv_shared_gua_q4, 8, 8),
            spv(&spv_shared_gua_q4_m2, 8, 8),
            spv(&spv_hc_up_mix_q4, 6, 12),
            spv(&spv_hc_up_mix_q4_m2, 6, 12),
            spv(&spv_router_logits_m2, 4, 12),
            spv(&spv_hc_wb_norm_m2, 5, 28),
            spv(&spv_bf16_gemv_m2, 3, 20),
            spv(&spv_moe_combine_m2, 3, 12),
            spv(&spv_writeback_m2, 3, 16),
            spv(&spv_copy_u32, 2, 12),
            if (use_4bank) spv(&spv_moe_gate_up_silu_q2_mb_4b, 11, 32) else spv(&spv_moe_gate_up_silu_q2_mb, 9, 32),
            if (use_4bank) spv(&spv_moe_q2_down_mb_4b, 10, 32) else spv(&spv_moe_q2_down_mb, 8, 32),
            spv(&spv_qsa_prep_mb, 6, 40),
            spv(&spv_qsa_attn_mb, 5, 32),
            spv(&spv_q4_gemv_sn_mb, 5, 32),
            spv(&spv_bf16_gemv_mb, 3, 28),
            spv(&spv_hc_up_mix_q4_mb, 6, 20),
            spv(&spv_router_logits_mb, 4, 20),
            spv(&spv_route_topk_mb, 3, 24),
            spv(&spv_gdn_front_mb, 4, 28),
            spv(&spv_gdn_recur_mb, 7, 36),
            spv(&spv_shared_gua_q4_mb, 8, 12),
            spv(&spv_head1b_prep, 2, 8),
            spv(&spv_head1b_scan, 4, 8),
            spv(&spv_head1b_rescore, 6, 8),
            spv(&spv_head1b_argmax, 3, 4),
            spv(&spv_q4_gemv_sn4_mb, 5, 32),
            spv(&spv_moe_gate_up_silu_q2_mb_4b_p1, 11, 36),
            spv(&spv_moe_gate_up_silu_q2_mb_4b_p24, 11, 36),
            spv(&spv_moe_q2_down_mb_4b_p1, 10, 36),
            spv(&spv_moe_q2_down_mb_4b_p24, 10, 36),
        };
        const vk = (if (!use_parts) c.tf_vk_l0_open(&pipes, pipes.len) else blk: {
            pipes[c.VK_PIPE_MOE_NVFP4] = if (exp_bits == 2) spv(&spv_moe_q2_p, 8, 36) else if (exp_bits == 3) spv(&spv_moe_q3_p, 8, 36) else spv(&spv_moe_nvfp4_p, 8, 36);
            pipes[c.VK_PIPE_MOE_GATE_UP_SILU] = if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2_p, 9, 32) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3_p, 9, 32) else spv(&spv_moe_gate_up_silu_p, 9, 32);
            pipes[c.VK_PIPE_MOE_GATE_UP_SILU_M2] = if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2_m2_p, 8, 36) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3_m2_p, 8, 36) else spv(&spv_moe_gate_up_silu_m2_p, 8, 36);
            pipes[c.VK_PIPE_MOE_NVFP4_M2] = if (exp_bits == 2) spv(&spv_moe_q2_m2_p, 7, 36) else if (exp_bits == 3) spv(&spv_moe_q3_m2_p, 7, 36) else spv(&spv_moe_nvfp4_m2_p, 7, 36);
            pipes[c.VK_PIPE_MOE_GATE_UP_SILU_MB] = spv(&spv_moe_gate_up_silu_q2_mb_p, 9, 32);
            pipes[c.VK_PIPE_MOE_DOWN_MB] = spv(&spv_moe_q2_down_mb_p, 8, 32);
            pipes[c.VK_PIPE_HEAD1B_RESCORE] = spv(&spv_head1b_rescore_p, 6, @sizeOf(PcHead1bRescoreP));
            var masks: [pipes.len]u32 = @splat(0);
            for ([_]u32{ c.VK_PIPE_MOE_NVFP4, c.VK_PIPE_MOE_GATE_UP_SILU, c.VK_PIPE_MOE_GATE_UP_SILU_M2, c.VK_PIPE_MOE_NVFP4_M2, c.VK_PIPE_MOE_GATE_UP_SILU_MB, c.VK_PIPE_MOE_DOWN_MB }) |pi| masks[pi] = (1 << 1) | (1 << 2);
            masks[c.VK_PIPE_HEAD1B_RESCORE] = 1 << 1;
            std.debug.print("VK_PARTS cache_parts={d} slots_per_part={d} binding_limit_mb={d}\n", .{ ec_plan.n_parts, ec_plan.half_slots, ssbo_max >> 20 });
            break :blk c.tf_vk_l0_open_arrays(&pipes, pipes.len, &masks, CACHE_PARTS);
        }) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(vk);

        var r = try reader_mod.Reader.open(a, io, dir, &mc, &p);
        errdefer r.close();

        const p_gemv: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_gemv_sn: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN else c.VK_PIPE_Q8_GEMV_SN;
        const p_gemv_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_gemv_sn_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN_M2 else c.VK_PIPE_Q8_GEMV_SN_M2;
        const p_lm: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_lm_m2: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_sh_gua: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4 else c.VK_PIPE_SHARED_GUA;
        const p_sh_gua_m2: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4_M2 else c.VK_PIPE_SHARED_GUA;
        const p_hc_up: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4 else c.VK_PIPE_HC_UP_MIX;
        const p_hc_up_m2: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4_M2 else c.VK_PIPE_HC_UP_MIX;
        var pf_max: usize = 2;
        if (std.c.getenv("TF_VK_PF_MAX")) |ep| pf_max = @min(@as(usize, 8), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var async_pf: bool = false;
        if (std.c.getenv("TF_VK_ASYNC_PF")) |ep| {
            const sv = std.mem.span(ep);
            if (sv.len > 0 and sv[0] != '0') async_pf = true;
        }
        var pf_hist: ?PfHistory = null;
        if (std.c.getenv("TF_VK_PF_HIST")) |ep| {
            if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') {
                pf_hist = PfHistory.init(std.heap.page_allocator, mc.layers, mc.experts) catch null;
            }
        }

        const D: u32 = @intCast(mc.hidden);
        const S: u32 = @intCast(mc.streams);
        const W: u32 = D * S;
        const LR: u32 = @intCast(mc.lowrank);
        const CH: u32 = @intCast(mc.convWidth());
        const VW: u32 = @intCast(mc.valueWidth());
        const VH: u32 = @intCast(mc.value_heads);
        const PW: u32 = CH + VW + 2 * VH;
        const NQ: u32 = @intCast(mc.heads);
        const NKV: u32 = @intCast(mc.kv_heads);
        const HD: u32 = @intCast(mc.head_dim);
        const RD: u32 = @intCast(mc.rotary);
        const QSA_PW: u32 = NQ * 2 * HD + 2 * NKV * HD;
        const MI: u32 = @intCast(mc.intermediate);
        const NE: u32 = @intCast(mc.experts);
        const TK: u32 = @intCast(mc.top_k);
        const VOCAB: u32 = @intCast(mc.vocab);
        const MAX_CTX: u32 = @max(@as(u32, 256), max_ctx_in);
        const centered = mc.norm_weights == .hf_gamma;
        const conv_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.conv1d.weight") orelse return error.MissingTensor).dtype == .bf16;
        const norm_mid_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.norm.weight") orelse return error.MissingTensor).dtype == .bf16;
        const log2_theta: f32 = @floatCast(@log2(mc.theta));

        const PW_STRIDE: u32 = ((PW + 127) / 128) * 128;
        const want_mtp: bool = blk: {
            if (std.c.getenv("TF_VK_MTP")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch break :blk false;
            defer a.free(sc_path);
            const fd = std.c.open(sc_path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd >= 0) {
                _ = std.c.close(fd);
                break :blk true;
            }
            break :blk false;
        };
        const want_d4: bool = want_mtp and (envMtpDepth() > 1) and q4_mode and q4_lm and (exp_bits == 2);
        const mtp_depth: u32 = if (!want_mtp) 0 else if (want_d4) envMtpDepth() else 1;
        const m2_mult: usize = if (want_d4) 4 else if (want_mtp) 2 else 1;

        const ck_tok_pre = envPrefillChunk();
        const req_hmx_prefill: bool = envHmxPrefill();
        const want_hmx_prefill: bool = (ck_tok_pre > 0 and q4_mode and req_hmx_prefill and c.tf_hmx_init() == 0);

        const b_h = try VkBuf.alloc(vk, m2_mult * W * 2);
        const b_normed = try VkBuf.alloc(vk, m2_mult * W * 2);
        const b_low = try VkBuf.alloc(vk, m2_mult * LR * 2);
        const b_inj = try VkBuf.alloc(vk, if (want_mtp) m2_mult * INJ_STRIDE_B else S * 2);
        const b_mixed = try VkBuf.alloc(vk, m2_mult * D * 2);
        const b_gdn_in = try VkBuf.alloc(vk, if (want_mtp) m2_mult * PW_STRIDE * 2 else PW * 2);
        const b_gdn_front = try VkBuf.alloc(vk, m2_mult * CH * 4);
        const b_gdn_out = try VkBuf.alloc(vk, m2_mult * VW * 2);
        const b_qsa_in = try VkBuf.alloc(vk, m2_mult * QSA_PW * 2);
        const b_qsa_q = try VkBuf.alloc(vk, m2_mult * NQ * HD * 2);
        const b_qsa_out = try VkBuf.alloc(vk, m2_mult * NQ * HD * 2);
        const b_branch = try VkBuf.alloc(vk, m2_mult * D * 2);
        const b_rlog = try VkBuf.alloc(vk, if (want_mtp) m2_mult * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_picks = try VkBuf.alloc(vk, if (want_mtp) m2_mult * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_wts = try VkBuf.alloc(vk, if (want_mtp) m2_mult * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_am_pv = try VkBuf.alloc(vk, m2_mult * 256 * 4);
        const b_am_pi = try VkBuf.alloc(vk, m2_mult * 256 * 4);
        const b_am_pnf = try VkBuf.alloc(vk, m2_mult * 256 * 4);
        const b_am_out = try VkBuf.alloc(vk, if (want_mtp) m2_mult * 256 else 16);
        const b_pf_logs = try VkBuf.alloc(vk, if (want_mtp) m2_mult * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_pf_picks = try VkBuf.alloc(vk, if (want_mtp) m2_mult * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_pf_wts = try VkBuf.alloc(vk, if (want_mtp) m2_mult * PICKS_STRIDE_B else (TK + 1) * 4);
        var wr_ids: [40]i32 = @splat(-1);
        var wg_ids: [40]i32 = @splat(-1);
        var an_ids: [40]i32 = @splat(-1);
        var ad_w_ids: [40]i32 = @splat(-1);
        var ad_s_ids: [40]i32 = @splat(-1);
        var ad_b_ids: [40]i32 = @splat(-1);
        var ai_ids: [40]i32 = @splat(-1);
        var au_w_ids: [40]i32 = @splat(-1);
        var au_s_ids: [40]i32 = @splat(-1);
        var au_b_ids: [40]i32 = @splat(-1);
        var mn_ids: [40]i32 = @splat(-1);
        var md_w_ids: [40]i32 = @splat(-1);
        var md_s_ids: [40]i32 = @splat(-1);
        var md_b_ids: [40]i32 = @splat(-1);
        var mi_ids: [40]i32 = @splat(-1);
        var mu_w_ids: [40]i32 = @splat(-1);
        var mu_s_ids: [40]i32 = @splat(-1);
        var mu_b_ids: [40]i32 = @splat(-1);
        const b_moe_act = try VkBuf.alloc(vk, m2_mult * TK * MI * 2);
        const b_moe_ys = try VkBuf.alloc(vk, m2_mult * TK * D * 2);
        const b_sh_act = try VkBuf.alloc(vk, m2_mult * MI * 2);
        const b_mlp_out = try VkBuf.alloc(vk, m2_mult * D * 2);
        const b_ple_emb = try VkBuf.alloc(vk, m2_mult * mc.ple_dim * 2);
        const b_ple_kv = try VkBuf.alloc(vk, m2_mult * (W + D) * 2);
        const b_ple_gated = try VkBuf.alloc(vk, m2_mult * W * 2);
        const b_ple_normed = try VkBuf.alloc(vk, m2_mult * W * 2);
        const b_ple_tail = try VkBuf.alloc(vk, m2_mult * (mc.ple_conv - 1) * mc.ngram * W * 2);
        @memset(b_ple_tail.asU16(), 0);
        const b_logits = try VkBuf.alloc(vk, m2_mult * VOCAB * 2);

        var ec = try ExpertCache.init(a, vk, ec_plan, exp_bits);
        const load_scratch = try a.alloc(u8, 34 * 1024 * 1024);
        defer a.free(load_scratch);

        var ple_policy = try ngram.Policy.init(a, mc.ngram, mc.ngram_heads, mc.vocab, mc.ple_eos, mc.ngram_vocab, mc.seed, 0);
        errdefer ple_policy.deinit();
        var ple_scale_buf: [4]u8 = undefined;
        const ple_scale_raw = try tensor_bytes.slice(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", 0, 4, &ple_scale_buf);
        const ple_weight_scale: f32 = @bitCast(std.mem.readInt(u32, ple_scale_raw[0..4], .little));

        var layers: [40]LayerSets = undefined;
        var nb: [200]u8 = undefined;
        for (0..mc.layers) |L| {
            const is_lin = mc.kinds[L] == .linear_attention;
            const has_ple = mc.ple[L];
            var ls: LayerSets = .{ .is_linear = is_lin, .has_ple = has_ple };

            if (has_ple) {
                const pk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj.weight", .{L}), W, @intCast(mc.ple_dim), load_scratch, q4_mode);
                const pv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj.weight", .{L}), D, @intCast(mc.ple_dim), load_scratch, q4_mode);
                const pks = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{L}), W, centered, load_scratch);
                const pqs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{L}), W, centered, load_scratch);
                const pcs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{L}), W, centered, load_scratch);
                const pcw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{L}), W * mc.ple_conv, false, load_scratch);
                ls.s_ple_key = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pk.w.id, pk.s.id, pk.b.id, b_ple_kv.id }, 5);
                ls.s_ple_val = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_ple_emb.id, pv.w.id, pv.s.id, pv.b.id, b_ple_kv.id }, 5);
                ls.s_ple_gate = c.tf_vk_l0_make_set(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, 7);
                ls.s_ple_conv = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_PLE_CONV_M2 else c.VK_PIPE_PLE_CONV, &[_]i32{ b_ple_tail.id, b_ple_normed.id, pcw.id, b_ple_gated.id, b_h.id }, 5);
                if (want_mtp) {
                    const o_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    const r_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    ls.s_ple_gate_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg, &r_pg, 7);
                }
                if (want_d4) {
                    ls.s_ple_key_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_ple_emb.id, pk.w.id, pk.s.id, pk.b.id, b_ple_kv.id }, 5);
                    ls.s_ple_val_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_ple_emb.id, pv.w.id, pv.s.id, pv.b.id, b_ple_kv.id }, 5);
                    for (0..4) |ti| {
                        const o_pg_t = [_]u64{ ti * (W + D) * 2, ti * W * 2, 0, 0, 0, ti * W * 2, ti * W * 2 };
                        const r_pg_t = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                        ls.s_ple_gate_d4[ti] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg_t, &r_pg_t, 7);
                    }
                }
            }

            const an = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
            const ad = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
            const au = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{L}), W, LR, load_scratch, q4_mode);
            const ai = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            an_ids[L] = an.id;
            ad_w_ids[L] = ad.w.id; ad_s_ids[L] = ad.s.id; ad_b_ids[L] = ad.b.id;
            ai_ids[L] = ai.id;
            au_w_ids[L] = au.w.id; au_s_ids[L] = au.s.id; au_b_ids[L] = au.b.id;
            ls.s_attn_norm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, 5);
            ls.s_attn_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, ad.w.id, ad.s.id, ad.b.id, b_low.id }, 5);
            ls.s_attn_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3);
            ls.s_attn_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, 6);
            if (want_mtp) {
                const o_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                const r_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                ls.s_attn_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, &o_an, &r_an, 5);
                const o_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                const r_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                ls.s_attn_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, &o_ai, &r_ai, 3);
                const o_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                const r_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                ls.s_attn_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, &o_au, &r_au, 6);
            }
            if (want_d4) {
                ls.s_attn_down_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_normed.id, ad.w.id, ad.s.id, ad.b.id, b_low.id }, 5);
                ls.s_attn_inj_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3);
                ls.s_attn_up_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, 6);
            }

            if (is_lin) {
                const wqkv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{L}), CH, D, load_scratch, q4_mode);
                const wz = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{L}), VW, D, load_scratch, q4_mode);
                const wb = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{L}), VH, D, load_scratch, q4_mode);
                const wa = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{L}), VH, D, load_scratch, q4_mode);
                const wout = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{L}), D, VW, load_scratch, q4_mode);
                const cw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{L}), CH * 4, false, load_scratch);
                const alog = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{L}), VH, false, load_scratch);
                const dt = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{L}), VH, false, load_scratch);
                const gnorm = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{L}), 128, false, load_scratch);
                const b_conv = try VkBuf.alloc(vk, m2_mult * 3 * CH * 2);
                const b_state = try VkBuf.alloc(vk, m2_mult * VH * 128 * 128 * 4);
                @memset(b_conv.asU16(), 0);
                @memset(b_state.asF32(), 0);
                ls.b_conv = b_conv;
                ls.b_state = b_state;
                ls.wb_w_id = wb.w.id;
                ls.wb_s_id = wb.s.id;
                ls.wb_b_id = wb.b.id;
                ls.wa_w_id = wa.w.id;
                ls.wa_s_id = wa.s.id;
                ls.wa_b_id = wa.b.id;
                ls.cw_id = cw.id;
                ls.alog_id = alog.id;
                ls.dt_id = dt.id;
                ls.gnorm_id = gnorm.id;
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                ls.s_qkv = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_gdn_in.id }, 5);
                ls.s_z = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wz.w.id, wz.s.id, wz.b.id, b_gdn_in.id }, 5);
                ls.s_b = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
                ls.s_a = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
                ls.s_gdn_front = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_GDN_FRONT_M2 else c.VK_PIPE_GDN_FRONT, &[_]i32{ b_gdn_in.id, b_conv.id, cw.id, b_gdn_front.id }, 4);
                ls.s_gdn_recur = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_GDN_RECUR_M2 else c.VK_PIPE_GDN_RECUR, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id }, 7);
                ls.s_wout = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_gdn_out.id, wout.w.id, wout.s.id, wout.b.id, b_branch.id }, 5);
                if (want_d4) {
                    ls.s_qkv_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_gdn_in.id }, 5);
                    ls.s_z_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wz.w.id, wz.s.id, wz.b.id, b_gdn_in.id }, 5);
                    ls.s_b_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
                    ls.s_a_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
                    ls.s_gdn_front_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_FRONT_MB, &[_]i32{ b_gdn_in.id, b_conv.id, cw.id, b_gdn_front.id }, 4);
                    ls.s_gdn_recur_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_MB, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id }, 7);
                    ls.s_wout_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_gdn_out.id, wout.w.id, wout.s.id, wout.b.id, b_branch.id }, 5);
                }
                if (want_hmx_prefill) {
                    ls.hmx_qkv = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr, wqkv.s.asU16().ptr, wqkv.b.asU16().ptr, wqkv.n, wqkv.k);
                    ls.hmx_z = c.tf_hmx_pack_q4_from_vk(wz.w.ptr, wz.s.asU16().ptr, wz.b.asU16().ptr, wz.n, wz.k);
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wout.w.ptr, wout.s.asU16().ptr, wout.b.asU16().ptr, wout.n, wout.k);
                }
            } else {
                const wq = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{L}), NQ * 2 * HD, D, load_scratch, q4_mode);
                const wk = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
                const wv = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{L}), NKV * HD, D, load_scratch, q4_mode);
                const wo = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{L}), D, NQ * HD, load_scratch, q4_mode);
                const qn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{L}), HD, centered, load_scratch);
                const kn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{L}), HD, centered, load_scratch);
                const b_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                const b_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                ls.b_kc_id = b_kc.id;
                ls.b_vc_id = b_vc.id;
                ls.b_qn_id = qn.id;
                ls.b_kn_id = kn.id;
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                const q8s = if (want_mtp) p_gemv_sn_m2 else p_gemv_sn;
                ls.s_q = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wq.w.id, wq.s.id, wq.b.id, b_qsa_in.id }, 5);
                ls.s_k = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wk.w.id, wk.s.id, wk.b.id, b_qsa_in.id }, 5);
                ls.s_v = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_mixed.id, wv.w.id, wv.s.id, wv.b.id, b_qsa_in.id }, 5);
                ls.s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                ls.s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
                ls.s_wout = c.tf_vk_l0_make_set(vk, q8s, &[_]i32{ b_qsa_out.id, wo.w.id, wo.s.id, wo.b.id, b_branch.id }, 5);
                if (want_hmx_prefill) {
                    ls.hmx_q = c.tf_hmx_pack_q4_from_vk(wq.w.ptr, wq.s.asU16().ptr, wq.b.asU16().ptr, wq.n, wq.k);
                    ls.hmx_k = c.tf_hmx_pack_q4_from_vk(wk.w.ptr, wk.s.asU16().ptr, wk.b.asU16().ptr, wk.n, wk.k);
                    ls.hmx_v = c.tf_hmx_pack_q4_from_vk(wv.w.ptr, wv.s.asU16().ptr, wv.b.asU16().ptr, wv.n, wv.k);
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wo.w.ptr, wo.s.asU16().ptr, wo.b.asU16().ptr, wo.n, wo.k);
                }
                if (want_mtp) {
                    const o_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                    const r_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                    ls.s_qsa_prep_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, &o_qp, &r_qp, 6);
                    const o_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                    const r_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                    ls.s_qsa_attn_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, &o_qa, &r_qa, 5);
                }
                if (want_d4) {
                    ls.s_q_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wq.w.id, wq.s.id, wq.b.id, b_qsa_in.id }, 5);
                    ls.s_k_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wk.w.id, wk.s.id, wk.b.id, b_qsa_in.id }, 5);
                    ls.s_v_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mixed.id, wv.w.id, wv.s.id, wv.b.id, b_qsa_in.id }, 5);
                    ls.s_qsa_prep_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                    ls.s_qsa_attn_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
                    ls.s_wout_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_qsa_out.id, wo.w.id, wo.s.id, wo.b.id, b_branch.id }, 5);
                }
            }

            const mn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
            const md = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
            const mu = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{L}), W, LR, load_scratch, q4_mode);
            const mi = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            const wr = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}), NE * D, load_scratch);
            const wg = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{L}), D, load_scratch);
            const sg = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const su = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const sd = try loadDenseChunked(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{L}), D, MI, load_scratch, q4_mode);

            ls.s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, 5);
            ls.s_mlp_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_normed.id, md.w.id, md.s.id, md.b.id, b_low.id }, 5);
            ls.s_mlp_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3);
            ls.s_mlp_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, 6);
            ls.s_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4);
            wr_ids[L] = wr.id;
            wg_ids[L] = wg.id;
            mn_ids[L] = mn.id;
            md_w_ids[L] = md.w.id; md_s_ids[L] = md.s.id; md_b_ids[L] = md.b.id;
            mi_ids[L] = mi.id;
            mu_w_ids[L] = mu.w.id; mu_s_ids[L] = mu.s.id; mu_b_ids[L] = mu.b.id;
            ls.s_sh_gua = c.tf_vk_l0_make_set(vk, if (want_mtp) p_sh_gua_m2 else p_sh_gua, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, 8);
            ls.s_sh_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, &[_]i32{ b_sh_act.id, sd.w.id, sd.s.id, sd.b.id, b_mlp_out.id }, 5);
            ls.sg_w_id = sg.w.id;
            ls.sg_s_id = sg.s.id;
            ls.sg_b_id = sg.b.id;
            ls.su_w_id = su.w.id;
            ls.su_s_id = su.s.id;
            ls.su_b_id = su.b.id;
            ls.sd_w_id = sd.w.id;
            ls.sd_s_id = sd.s.id;
            ls.sd_b_id = sd.b.id;
            if (want_mtp) {
                const o_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                const r_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                ls.s_mlp_wbnorm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, &o_mn, &r_mn, 5);
                const o_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                const r_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                ls.s_mlp_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, &o_mi, &r_mi, 3);
                const o_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                const r_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                ls.s_mlp_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, &o_mu, &r_mu, 6);
                const o_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
                const r_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
                ls.s_router_logits_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, &o_rl, &r_rl, 4);
                const o_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
                const r_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
                ls.s_sh_gua_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_SHARED_GUA, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, &o_sg, &r_sg, 8);
            }
            if (want_d4) {
                ls.s_mlp_down_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_normed.id, md.w.id, md.s.id, md.b.id, b_low.id }, 5);
                ls.s_mlp_inj_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3);
                ls.s_mlp_up_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, 6);
                ls.s_router_logits_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_MB, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4);
                ls.s_sh_gua_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, 8);
                ls.s_sh_down_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_sh_act.id, sd.w.id, sd.s.id, sd.b.id, b_mlp_out.id }, 5);
            }
            layers[L] = ls;
            if ((L & 3) == 3) {
                for (r.checkpoint.files.items) |*f| f.release(a);
            }
        }
        for (0..mc.layers - 1) |L| {
            layers[L].s_pf_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 4);
            if (want_d4) {
                layers[L].s_pf_router_logits_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_MB, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 4);
            }
        }

        const fn_norm = try loadF32Vec(vk, &r, "model.language_model.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
        const fn_down = try loadDenseChunked(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const fn_up = try loadDenseChunked(vk, &r, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
        const w_lm = try loadDenseChunked(vk, &r, "lm_head.weight", VOCAB, D, load_scratch, q4_lm);
        for (r.checkpoint.files.items) |*f| f.release(a);

        // Opt-in HEAD1B (1-bit Hadamard lm_head shortlist, 61.1 MiB):
        //   TF_VK_HEAD1B=1 -> main decode + MTP draft (Fast Mode)
        //   TF_VK_HEAD1B=2 -> MTP draft only (main decode stays 100% full Q4 exact)
        var head1b_mode: u8 = 0;
        var s_h1b_prep: i32 = -1;
        var s_h1b_scan: i32 = -1;
        var s_h1b_rescore: i32 = -1;
        var s_h1b_argmax: i32 = -1;
        var h1b_part_rows: u32 = 0;
        if (q4_lm and D == 2048) {
            if (std.c.getenv("TF_VK_HEAD1B")) |ep| {
                const sv = std.mem.span(ep);
                if (sv.len > 0 and (sv[0] == '1' or sv[0] == '2')) {
                    head1b_mode = sv[0] - '0';
                }
            }
        }
        if (head1b_mode != 0) {
            const t_h1b0 = nowNs();
            const b_h1b_bits = try VkBuf.alloc(vk, @as(usize, VOCAB) * 64 * 4);
            const b_h1b_scale = try VkBuf.alloc(vk, @as(usize, VOCAB) * 2);
            const max_h1b_tok: usize = if (want_mtp) @max(@as(usize, m2_mult), 4) else 1;
            const b_h1b_x = try VkBuf.alloc(vk, max_h1b_tok * 260 * 4);
            const b_h1b_cand = try VkBuf.alloc(vk, max_h1b_tok * 512 * 4);
            const b_h1b_res = try VkBuf.alloc(vk, max_h1b_tok * 512 * 4);
            buildHead1bFromQ4(w_lm, b_h1b_bits.asU32()[0 .. @as(usize, VOCAB) * 64], b_h1b_scale.asU16()[0..VOCAB], VOCAB);
            s_h1b_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HEAD1B_PREP, &[_]i32{ b_mixed.id, b_h1b_x.id }, 2);
            s_h1b_scan = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HEAD1B_SCAN, &[_]i32{ b_h1b_x.id, b_h1b_bits.id, b_h1b_scale.id, b_h1b_cand.id }, 4);
            s_h1b_rescore = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HEAD1B_RESCORE, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_h1b_cand.id, b_h1b_res.id }, 6);
            if (use_parts) {
                const w_row: u64 = w_lm.w.len / VOCAB;
                const per: u64 = (ssbo_max / w_row) / 256 * 256;
                const n_h: usize = @intCast((VOCAB + per - 1) / per);
                if (n_h > CACHE_PARTS) return error.VkBindingLimit;
                var h_ids: [CACHE_PARTS]i32 = @splat(w_lm.w.id);
                var h_off: [CACHE_PARTS]u64 = undefined;
                var h_rng: [CACHE_PARTS]u64 = undefined;
                for (0..n_h) |hi| {
                    h_off[hi] = hi * per * w_row;
                    h_rng[hi] = @min(per, VOCAB - hi * per) * w_row;
                }
                if (c.tf_vk_l0_set_array(vk, c.VK_PIPE_HEAD1B_RESCORE, s_h1b_rescore, 1, &h_ids, &h_off, &h_rng, @intCast(n_h)) != 0) return error.VkAllocFailed;
                h1b_part_rows = @intCast(per);
            }
            s_h1b_argmax = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HEAD1B_ARGMAX, &[_]i32{ b_h1b_cand.id, b_h1b_res.id, b_am_out.id }, 3);
            std.debug.print("VK_HEAD1B mode={d} vocab={d} mb={d} build_ms={d}\n", .{
                head1b_mode,
                VOCAB,
                (@as(usize, VOCAB) * 258) >> 20,
                (nowNs() - t_h1b0) / 1_000_000,
            });
        }

        var s_final_norm_t1: i32 = -1;
        var s_final_up_t1: i32 = -1;
        var s_argmax_p1_t1: i32 = -1;
        var s_argmax_p2_t1: i32 = -1;
        var s_route_topk_t1: i32 = -1;
        var s_pf_topk_t1: i32 = -1;
        var s_moe_gus_t1: i32 = -1;
        var s_moe_down_t1: i32 = -1;
        var s_moe_gus_m2: i32 = -1;
        var s_moe_down_m2: i32 = -1;
        var s_combine_t1: i32 = -1;
        var s_wb_t1: i32 = -1;
        var s_combine_m2: i32 = -1;
        var s_wb_m2: i32 = -1;
        var b_dec_tiles: VkBuf = undefined;
        var b_miss_tiles: VkBuf = undefined;
        var b_dec_pairs: VkBuf = undefined;
        var s_route_topk_d4: i32 = -1;
        var s_pf_topk_d4: i32 = -1;
        var s_moe_gus_d4: i32 = -1;
        var s_moe_gus_p1_d4: i32 = -1;
        var s_moe_gus_p24_d4: i32 = -1;
        var s_moe_down_d4: i32 = -1;
        var s_moe_down_p1_d4: i32 = -1;
        var s_moe_down_p24_d4: i32 = -1;
        var s_moe_gus_miss_d4: i32 = -1;
        var s_moe_gus_p1_miss_d4: i32 = -1;
        var s_moe_gus_p24_miss_d4: i32 = -1;
        var s_moe_down_miss_d4: i32 = -1;
        var s_moe_down_p1_miss_d4: i32 = -1;
        var s_moe_down_p24_miss_d4: i32 = -1;
        const moe_gus_split: bool = blk: {
            if (!use_4bank) break :blk false;
            if (std.c.getenv("TF_VK_MOE_GUS_SPLIT")) |ep| {
                const s = std.mem.span(ep);
                if (s.len > 0 and s[0] != '0') break :blk true;
            }
            break :blk false;
        };
        const moe_down_split: u8 = blk: {
            if (!use_4bank) break :blk 0;
            if (std.c.getenv("TF_VK_MOE_DOWN_SPLIT")) |ep| {
                const s = std.mem.span(ep);
                if (s.len > 0) {
                    if (s[0] == '2') break :blk 2;
                    if (s[0] != '0') break :blk 1;
                }
            }
            break :blk 0;
        };
        const batch_submit: bool = if (std.c.getenv("TF_VK_BATCH_SUBMIT")) |ep|
            std.mem.eql(u8, std.mem.span(ep), "1")
        else
            false;
        var s_final_down_d4: i32 = -1;
        var s_final_up_d4: i32 = -1;
        var s_lm_head_d4: LmSets = .{};
        var s_argmax_p1_d4: [4]i32 = @splat(-1);
        var s_argmax_p2_d4: [4]i32 = @splat(-1);
        var mtp_sets: ?MtpSets = null;

        if (want_mtp) {
            const o_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const r_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            s_final_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, &o_fn, &r_fn, 5);
            const o_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            const r_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
            s_final_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, &o_fu, &r_fu, 6);
            const o_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
            const r_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
            s_argmax_p1_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1, &r_a1, 4);
            const o_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
            const r_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
            s_argmax_p2_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2, &r_a2, 4);
            const o_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
            const r_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
            s_route_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, &o_rt, &r_rt, 3);
            s_pf_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, &o_rt, &r_rt, 3);
            const o_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0, 0, 0 };
            const r_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0, 0, 0 };
            s_moe_gus_t1 = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU, c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, &o_mg, &r_mg, if (use_4bank) 11 else 9));
            const o_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0, 0, 0 };
            const r_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0, 0, 0 };
            s_moe_down_t1 = try ec.bindParts(vk, c.VK_PIPE_MOE_NVFP4, c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, &o_md, &r_md, if (use_4bank) 10 else 8));
            s_moe_gus_m2 = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, ec.b_union.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8));
            s_moe_down_m2 = try ec.bindParts(vk, c.VK_PIPE_MOE_NVFP4_M2, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4_M2, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, ec.b_union.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 9 else 7));
            const o_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            const r_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            s_combine_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, &o_cb, &r_cb, 3);
            const o_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            const r_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, &o_wb, &r_wb, 3);
            s_combine_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
            s_wb_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);

            if (want_d4 or use_4bank) {
                b_dec_tiles = try VkBuf.alloc(vk, 32 * 16);
                b_dec_pairs = try VkBuf.alloc(vk, 32 * 8);
                if (use_4bank) {
                    s_moe_gus_p1_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P1, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 11);
                    s_moe_gus_p24_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P24, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 11);
                }
            }
            if (want_d4) {
                b_miss_tiles = try VkBuf.alloc(vk, 32 * 16);
                s_route_topk_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3);
                s_pf_topk_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3);
                s_moe_gus_d4 = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 11 else 9));
                s_moe_down_d4 = try ec.bindParts(vk, c.VK_PIPE_MOE_DOWN_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8));
                s_moe_gus_miss_d4 = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 11 else 9));
                s_moe_down_miss_d4 = try ec.bindParts(vk, c.VK_PIPE_MOE_DOWN_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8));
                if (use_4bank) {
                    s_moe_gus_p1_miss_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P1, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 11);
                    s_moe_gus_p24_miss_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P24, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 11);
                    s_moe_down_p1_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB_P1, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 10);
                    s_moe_down_p24_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB_P24, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_dec_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 10);
                    s_moe_down_p1_miss_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB_P1, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 10);
                    s_moe_down_p24_miss_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB_P24, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_miss_tiles.id, b_dec_pairs.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, 10);
                }
                s_final_down_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_normed.id, fn_down.w.id, fn_down.s.id, fn_down.b.id, b_low.id }, 5);
                s_final_up_d4 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, 6);
                s_lm_head_d4 = try LmSets.make(vk, c.VK_PIPE_Q4_GEMV_SN_MB, b_mixed.id, w_lm, b_logits.id, lm_limit, ssbo_align);
                for (0..4) |ti| {
                    const o_a1_t = [_]u64{ ti * VOCAB * 2, ti * 256 * 4, ti * 256 * 4, ti * 256 * 4 };
                    const r_a1_t = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
                    s_argmax_p1_d4[ti] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1_t, &r_a1_t, 4);
                    const o_a2_t = [_]u64{ ti * 256 * 4, ti * 256 * 4, ti * 256 * 4, ti * 256 };
                    const r_a2_t = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
                    s_argmax_p2_d4[ti] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2_t, &r_a2_t, 4);
                }
            }

            // Load MTP-1 head dense weights + KV cache
            const b_mtp_emb = try VkBuf.alloc(vk, D * 2);
            const b_mtp_saved_h = try VkBuf.alloc(vk, W * 2);
            const b_mtp_enorm = try VkBuf.alloc(vk, D * 2);
            const b_mtp_hnorm = try VkBuf.alloc(vk, W * 2);
            const b_mtp_fe = try VkBuf.alloc(vk, D * 2);
            const b_mtp_h = try VkBuf.alloc(vk, W * 2);
            const b_mtp_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
            const b_mtp_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);

            const ne_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_embedding.weight", D, centered, load_scratch);
            const nh_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_hidden.weight", W, centered, load_scratch);
            const fc_emb = try loadDenseChunked(vk, &r, "mtp.fc_embedding.weight", D, D, load_scratch, q4_mode);
            const fc_hid = try loadDenseChunked(vk, &r, "mtp.fc_hidden.weight", D, D, load_scratch, q4_mode);
            const m_an = try loadF32Vec(vk, &r, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_ad = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_au = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
            const m_ai = try loadBf16(vk, &r, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_wq = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.q_proj.weight", NQ * 2 * HD, D, load_scratch, q4_mode);
            const m_wk = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.k_proj.weight", NKV * HD, D, load_scratch, q4_mode);
            const m_wv = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.v_proj.weight", NKV * HD, D, load_scratch, q4_mode);
            const m_wo = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.o_proj.weight", D, NQ * HD, load_scratch, q4_mode);
            const m_qn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.q_norm.weight", HD, centered, load_scratch);
            const m_kn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.k_norm.weight", HD, centered, load_scratch);
            const m_mn = try loadF32Vec(vk, &r, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_md = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_mu = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);
            const m_mi = try loadBf16(vk, &r, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_wr = try loadBf16(vk, &r, "mtp.layers.0.mlp.gate.weight", NE * D, load_scratch);
            const m_wg = try loadBf16(vk, &r, "mtp.layers.0.mlp.shared_expert_gate.weight", D, load_scratch);
            const m_sg = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", MI, D, load_scratch, q4_mode);
            const m_su = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.up_proj.weight", MI, D, load_scratch, q4_mode);
            const m_sd = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.down_proj.weight", D, MI, load_scratch, q4_mode);
            const m_fn = try loadF32Vec(vk, &r, "mtp.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
            const m_fd = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_fu = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", W, LR, load_scratch, q4_mode);

            const o_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
            const r_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
            var pre_norm_sets: [4]i32 = @splat(-1);
            const s_pn0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6);
            const s_pn1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6);
            pre_norm_sets[0] = s_pn0;
            pre_norm_sets[1] = s_pn1;
            if (want_d4) {
                for (2..4) |ti| {
                    const o_pnt = [_]u64{ 0, ti * W * 2, 0, 0, 0, 0 };
                    const r_pnt = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
                    pre_norm_sets[ti] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pnt, &r_pnt, 6);
                }
            }
            const s_pn_self = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6);
            var fc_hid_sets: [4]i32 = undefined;
            for (0..4) |s_idx| {
                const off_b: u64 = @as(u64, s_idx) * D * 2;
                const o_fh = [_]u64{ off_b, 0, 0, 0, off_b };
                const r_fh = [_]u64{ D * 2, 0, 0, 0, D * 2 };
                fc_hid_sets[s_idx] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, &o_fh, &r_fh, 5);
            }
            mtp_sets = .{
                .b_emb = b_mtp_emb,
                .b_saved_h = b_mtp_saved_h,
                .s_pre_norm0 = s_pn0,
                .s_pre_norm1 = s_pn1,
                .s_pre_norm = pre_norm_sets,
                .s_pre_norm_self = s_pn_self,
                .s_pre_norm_saved = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_saved_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_fc_emb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
                .s_fc_hid = fc_hid_sets,
                .s_add_fe = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, 2),
                .s_attn_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_an.id, b_normed.id }, 5),
                .s_attn_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_normed.id, m_ad.w.id, m_ad.s.id, m_ad.b.id, b_low.id }, 5),
                .s_attn_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, m_ai.id, b_inj.id }, 3),
                .s_attn_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, m_au.w.id, m_au.s.id, m_au.b.id, b_normed.id, b_mixed.id }, 6),
                .s_q = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_mixed.id, m_wq.w.id, m_wq.s.id, m_wq.b.id, b_qsa_in.id }, 5),
                .s_k = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_mixed.id, m_wk.w.id, m_wk.s.id, m_wk.b.id, b_qsa_in.id }, 5),
                .s_v = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_mixed.id, m_wv.w.id, m_wv.s.id, m_wv.b.id, b_qsa_in.id }, 5),
                .s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, m_qn.id, m_kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
                .s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, 5),
                .s_wout = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_qsa_out.id, m_wo.w.id, m_wo.s.id, m_wo.b.id, b_branch.id }, 5),
                .s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_mn.id, b_normed.id }, 5),
                .s_mlp_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_normed.id, m_md.w.id, m_md.s.id, m_md.b.id, b_low.id }, 5),
                .s_mlp_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, m_mi.id, b_inj.id }, 3),
                .s_mlp_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, m_mu.w.id, m_mu.s.id, m_mu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_router_logits = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, m_wr.id, m_wg.id, b_rlog.id }, 4),
                .s_sh_gua = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA, &[_]i32{ b_mixed.id, m_sg.w.id, m_sg.s.id, m_sg.b.id, m_su.w.id, m_su.s.id, m_su.b.id, b_sh_act.id }, 8),
                .s_sh_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_sh_act.id, m_sd.w.id, m_sd.s.id, m_sd.b.id, b_mlp_out.id }, 5),
                .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, 3),
                .s_final_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_fn.id, b_normed.id }, 5),
                .s_final_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV_SN, &[_]i32{ b_normed.id, m_fd.w.id, m_fd.s.id, m_fd.b.id, b_low.id }, 5),
                .s_final_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, m_fu.w.id, m_fu.s.id, m_fu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_lm_head = try LmSets.make(vk, p_lm, b_mixed.id, w_lm, b_logits.id, lm_limit, ssbo_align),
                .s_lm_head_tail = if (!use_parts and q4_lm and VOCAB >= 248320) blk_tail: {
                    const tail_row: u64 = 248032;
                    const tail_cnt: u64 = VOCAB - 248032;
                    const w_row_b: u64 = @as(u64, D) / 2;
                    const s_row_b: u64 = (@as(u64, D) / 64) * 2;
                    const o_lt = [_]u64{ 0, tail_row * w_row_b, tail_row * s_row_b, tail_row * s_row_b, 0 };
                    const r_lt = [_]u64{ 0, tail_cnt * w_row_b, tail_cnt * s_row_b, tail_cnt * s_row_b, 0 };
                    break :blk_tail c.tf_vk_l0_make_set_ranged(vk, p_lm, &[_]i32{ b_mixed.id, w_lm.w.id, w_lm.s.id, w_lm.b.id, b_logits.id }, &o_lt, &r_lt, 5);
                } else -1,
            };
        }

        var ck: ?ChunkPrefill = null;
        var ck_pinned: []bool = &.{};
        const ck_tok = envPrefillChunk();
        if (ck_tok > 0 and ec.slots < 256 + 64) {
            std.debug.print("VK_PREFILL_CHUNK off: expert cache has {d} slots, needs >= 320\n", .{ec.slots});
        } else if (ck_tok > 0) {
            const ut: u32 = if (want_mtp) 2 else 1;
            const units: u32 = @max(@as(u32, 1), ck_tok / ut);
            const h_bytes: u32 = ut * W * 2;
            const sz_mixed: u32 = ut * D * 2;
            const sz_picks: u32 = if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4;
            const sz_inj: u32 = if (want_mtp) 2 * INJ_STRIDE_B else S * 2;
            const off_mixed: u32 = h_bytes;
            const off_picks: u32 = off_mixed + sz_mixed;
            const off_wts: u32 = off_picks + sz_picks;
            const off_inj: u32 = off_wts + sz_picks;
            const snap_stride: u32 = ((off_inj + sz_inj + 255) / 256) * 256;
            const ple_bytes: u32 = ut * @as(u32, @intCast(mc.ple_dim)) * 2;
            const ck_h = try VkBuf.alloc(vk, @as(usize, units) * h_bytes);
            const ck_snap = try VkBuf.alloc(vk, @as(usize, units) * snap_stride);
            const ck_ple = try VkBuf.alloc(vk, @as(usize, units) * ple_bytes);
            const ck_umap = try VkBuf.alloc(vk, @as(usize, units) * 256);
            const P = c.VK_PIPE_COPY_U32;
            ck = .{
                .max_tok = units * ut,
                .unit_tok = ut,
                .max_units = units,
                .h_bytes = h_bytes,
                .ple_bytes = ple_bytes,
                .snap_stride = snap_stride,
                .off_mixed = off_mixed,
                .off_picks = off_picks,
                .off_wts = off_wts,
                .off_inj = off_inj,
                .sz_mixed = sz_mixed,
                .sz_picks = sz_picks,
                .sz_inj = sz_inj,
                .b_h = ck_h,
                .b_snap = ck_snap,
                .b_ple = ck_ple,
                .b_umap = ck_umap,
                .s_h_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_h.id, b_h.id }, 2),
                .s_h_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_h.id }, 2),
                .s_ple_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_ple.id, b_ple_emb.id }, 2),
                .s_snap_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_snap.id }, 2),
                .s_snap_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, ck_snap.id }, 2),
                .s_snap_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_picks.id, ck_snap.id }, 2),
                .s_snap_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_wts.id, ck_snap.id }, 2),
                .s_snap_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, ck_snap.id }, 2),
                .s_rest_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_h.id }, 2),
                .s_rest_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_mixed.id }, 2),
                .s_rest_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_picks.id }, 2),
                .s_rest_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_wts.id }, 2),
                .s_rest_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_inj.id }, 2),
                .s_umap_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_umap.id, ec.b_union.id }, 2),
                .pin_list = try a.alloc(i32, 256),
                .n_uniq = try a.alloc(u32, units),
            };
            if (mtp_sets) |ms_ck| {
                const max_t_mtp: usize = @as(usize, units) * ut;
                const b_mec = try VkBuf.alloc(vk, max_t_mtp * D * 2);
                ck.?.b_mtp_emb_ck = b_mec;
                ck.?.s_mtp_emb_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mec.id, ms_ck.b_emb.id }, 2);
            }
            if (want_hmx_prefill and units * ut <= 1024) {
                const max_t: usize = @as(usize, units) * ut;
                const gdn_stride: usize = if (want_mtp) PW_STRIDE else PW;
                const attn_dim: usize = @max(@as(usize, VW), @as(usize, NQ * HD));
                const b_hm = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hg = try VkBuf.alloc(vk, max_t * gdn_stride * 2);
                const b_hq = try VkBuf.alloc(vk, max_t * QSA_PW * 2);
                const b_ha = try VkBuf.alloc(vk, max_t * attn_dim * 2);
                const b_hb = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hi = try VkBuf.alloc(vk, @as(usize, units) * sz_inj);
                ck.?.hmx_on = true;
                ck.?.b_hmx_mixed = b_hm;
                ck.?.b_hmx_gdn_in = b_hg;
                ck.?.b_hmx_qsa_in = b_hq;
                ck.?.b_hmx_attn_out = b_ha;
                ck.?.b_hmx_branch = b_hb;
                ck.?.b_hmx_inj = b_hi;
                ck.?.s_hmx_mixed_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, b_hm.id }, 2);
                ck.?.s_hmx_mixed_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hm.id, b_mixed.id }, 2);
                ck.?.s_hmx_gdn_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hg.id, b_gdn_in.id }, 2);
                ck.?.s_hmx_qsa_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hq.id, b_qsa_in.id }, 2);
                ck.?.s_hmx_gdn_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gdn_out.id, b_ha.id }, 2);
                ck.?.s_hmx_qsa_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_qsa_out.id, b_ha.id }, 2);
                ck.?.s_hmx_branch_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hb.id, b_branch.id }, 2);
                ck.?.s_hmx_inj_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, b_hi.id }, 2);
                ck.?.s_hmx_inj_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hi.id, b_inj.id }, 2);
                if (envPrefillQsaMb()) {
                    const b_qm = try VkBuf.alloc(vk, max_t * NQ * HD * 2);
                    ck.?.qsa_mb_on = true;
                    ck.?.b_qsa_q_mb = b_qm;
                    for (&layers) |*ls_q| {
                        if (!ls_q.is_linear) {
                            ls_q.s_qsa_prep_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_hq.id, ls_q.b_qn_id, ls_q.b_kn_id, b_qm.id, ls_q.b_kc_id, ls_q.b_vc_id }, 6);
                            ls_q.s_qsa_attn_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qm.id, b_hq.id, ls_q.b_kc_id, ls_q.b_vc_id, b_ha.id }, 5);
                        }
                    }
                    std.debug.print("VK_PREFILL_QSA_MB on: max_tok={d} (4-tok KV-reuse + subgroupAdd)\n", .{max_t});
                }
                if (q4_mode and envPrefillGdnMb()) {
                    const b_gfm = try VkBuf.alloc(vk, max_t * CH * 4);
                    ck.?.gdn_mb_on = true;
                    ck.?.b_gdn_front_mb = b_gfm;
                    for (&layers) |*ls_g| {
                        if (ls_g.is_linear) {
                            ls_g.s_b_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wb_w_id, ls_g.wb_s_id, ls_g.wb_b_id, b_hg.id }, 5);
                            ls_g.s_a_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wa_w_id, ls_g.wa_s_id, ls_g.wa_b_id, b_hg.id }, 5);
                            ls_g.s_gdn_front_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_FRONT_MB, &[_]i32{ b_hg.id, ls_g.b_conv.?.id, ls_g.cw_id, b_gfm.id }, 4);
                            ls_g.s_gdn_recur_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_MB, &[_]i32{ b_hg.id, b_gfm.id, ls_g.b_state.?.id, ls_g.alog_id, ls_g.dt_id, ls_g.gnorm_id, b_ha.id }, 7);
                        }
                    }
                    std.debug.print("VK_PREFILL_GDN_MB on: max_tok={d} (batched GDN conv + L2-hot recurrence)\n", .{max_t});
                }
                if (q4_mode and envPrefillHcMb()) {
                    const b_hcn = try VkBuf.alloc(vk, max_t * W * 2);
                    const b_hcl = try VkBuf.alloc(vk, max_t * LR * 2);
                    const b_mmx = try VkBuf.alloc(vk, max_t * D * 2);
                    const b_minj = try VkBuf.alloc(vk, max_t * INJ_STRIDE_B);
                    const b_mrl = try VkBuf.alloc(vk, max_t * RLOG_STRIDE_B);
                    const b_mpk = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    const b_mwt = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    ck.?.hc_mb_on = true;
                    ck.?.b_hc_normed = b_hcn;
                    ck.?.b_hc_low = b_hcl;
                    ck.?.b_mlp_mixed_mb = b_mmx;
                    ck.?.b_mlp_inj_mb = b_minj;
                    ck.?.b_rlog_mb = b_mrl;
                    ck.?.b_picks_mb = b_mpk;
                    ck.?.b_wts_mb = b_mwt;
                    ck.?.s_route_topk_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_mrl.id, b_mpk.id, b_mwt.id }, 3);
                    for (0..mc.layers) |Li| {
                        layers[Li].s_attn_norm_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ ck_h.id, b_hb.id, b_hi.id, an_ids[Li], b_hcn.id }, 5);
                        layers[Li].s_attn_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hcn.id, ad_w_ids[Li], ad_s_ids[Li], ad_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_attn_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, ai_ids[Li], b_hi.id }, 3);
                        layers[Li].s_attn_up_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, au_w_ids[Li], au_s_ids[Li], au_b_ids[Li], b_hcn.id, b_hm.id }, 6);
                        layers[Li].s_mlp_wbnorm_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ ck_h.id, b_hb.id, b_hi.id, mn_ids[Li], b_hcn.id }, 5);
                        layers[Li].s_mlp_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hcn.id, md_w_ids[Li], md_s_ids[Li], md_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_mlp_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, mi_ids[Li], b_minj.id }, 3);
                        layers[Li].s_mlp_up_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, mu_w_ids[Li], mu_s_ids[Li], mu_b_ids[Li], b_hcn.id, b_mmx.id }, 6);
                        layers[Li].s_router_logits_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_MB, &[_]i32{ b_mmx.id, wr_ids[Li], wg_ids[Li], b_mrl.id }, 4);
                    }
                    std.debug.print("VK_PREFILL_HC_MB on: max_tok={d} (batched A1/A5 HC + router)\n", .{max_t});
                }
            }
            if (exp_bits == 2 and envPrefillMoeMb()) {
                const max_t: usize = @as(usize, units) * ut;
                const b_mx = try VkBuf.alloc(vk, max_t * D * 2);
                const b_ma = try VkBuf.alloc(vk, max_t * TK * MI * 2);
                const b_my = try VkBuf.alloc(vk, max_t * TK * D * 2);
                const b_mt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mt_alt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mp = try VkBuf.alloc(vk, max_t * TK * 8);
                ck.?.moe_mb_on = true;
                ck.?.b_moe_x_mb = b_mx;
                ck.?.b_moe_act_mb = b_ma;
                ck.?.b_moe_ys_mb = b_my;
                ck.?.b_moe_tiles = b_mt;
                ck.?.b_moe_tiles_alt = b_mt_alt;
                ck.?.b_moe_pairs = b_mp;
                ck.?.s_moe_gus_mb = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt.id, b_mp.id, b_ma.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 11 else 9));
                ck.?.s_moe_gus_mb_alt = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt_alt.id, b_mp.id, b_ma.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 11 else 9));
                ck.?.s_moe_down_mb = try ec.bindParts(vk, c.VK_PIPE_MOE_DOWN_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt.id, b_mp.id, b_my.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8));
                ck.?.s_moe_down_mb_alt = try ec.bindParts(vk, c.VK_PIPE_MOE_DOWN_MB, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt_alt.id, b_mp.id, b_my.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8));
                ck.?.s_moe_ys_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_my.id, b_moe_ys.id }, 2);
                if (ck.?.hc_mb_on and q4_mode) {
                    const b_sact = try VkBuf.alloc(vk, max_t * MI * 2);
                    const b_sout = try VkBuf.alloc(vk, max_t * D * 2);
                    ck.?.b_sh_act_mb = b_sact;
                    ck.?.b_sh_out_mb = b_sout;
                    ck.?.s_combine_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_my.id, ck.?.b_wts_mb.id, b_sout.id }, 3);
                    ck.?.s_wb_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ ck_h.id, b_sout.id, ck.?.b_mlp_inj_mb.id }, 3);
                    for (0..mc.layers) |Li| {
                        layers[Li].s_sh_gua_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, &[_]i32{ ck.?.b_mlp_mixed_mb.id, layers[Li].sg_w_id, layers[Li].sg_s_id, layers[Li].sg_b_id, layers[Li].su_w_id, layers[Li].su_s_id, layers[Li].su_b_id, b_sact.id }, 8);
                        layers[Li].s_sh_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_sact.id, layers[Li].sd_w_id, layers[Li].sd_s_id, layers[Li].sd_b_id, b_sout.id }, 5);
                    }
                }
                std.debug.print("VK_PREFILL_MOE_MB on: max_tok={d} (grouped-by-expert Q2 BM<=4)\n", .{max_t});
            }
            ck_pinned = try a.alloc(bool, ec.full_slots);
            @memset(ck_pinned, false);
        }

        var spec_topk: usize = 8;
        if (std.c.getenv("TF_VK_SPEC_TOPK")) |ep| spec_topk = @min(@as(usize, 12), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 8);
        var spec_max: usize = 2;
        if (std.c.getenv("TF_VK_SPEC_MAX")) |ep| spec_max = @min(@as(usize, 4), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var spec_margin: f32 = 0.10;
        if (std.c.getenv("TF_VK_SPEC_MARGIN")) |ep| spec_margin = std.fmt.parseFloat(f32, std.mem.span(ep)) catch 0.10;

        const eng = try a.create(VkQwen4Engine);
        eng.* = .{
            .a = a,
            .model_dir = try a.dupe(u8, dir),
            .vk = vk,
            .mc = mc,
            .r = r,
            .ec = ec,
            .ple_policy = ple_policy,
            .ple_weight_scale = ple_weight_scale,
            .ple_tail_toks = .{ @intCast(mc.ple_eos), @intCast(mc.ple_eos) },
            .layers = layers,
            .D = D,
            .S = S,
            .W = W,
            .LR = LR,
            .CH = CH,
            .VW = VW,
            .VH = VH,
            .NQ = NQ,
            .NKV = NKV,
            .HD = HD,
            .RD = RD,
            .MI = MI,
            .NE = NE,
            .TK = TK,
            .VOCAB = VOCAB,
            .MAX_CTX = MAX_CTX,
            .PW_STRIDE = PW_STRIDE,
            .QSA_PW = QSA_PW,
            .conv_bf16 = conv_bf16,
            .norm_mid_bf16 = norm_mid_bf16,
            .log2_theta = log2_theta,
            .has_mtp = want_mtp,
            .mtp_depth = mtp_depth,
            .mtp_adapt = envMtpAdapt(),
            .mtp_margin1 = envF32("TF_VK_MTP_M1", 0.6),
            .mtp_margin2 = envF32("TF_VK_MTP_M2", 1.4),
            .q4_mode = q4_mode,
            .p_gemv = p_gemv,
            .p_gemv_sn = p_gemv_sn,
            .p_gemv_m2 = p_gemv_m2,
            .p_gemv_sn_m2 = p_gemv_sn_m2,
            .p_lm = p_lm,
            .p_lm_m2 = p_lm_m2,
            .p_sh_gua = p_sh_gua,
            .p_sh_gua_m2 = p_sh_gua_m2,
            .p_hc_up = p_hc_up,
            .p_hc_up_m2 = p_hc_up_m2,
            .pf_max = pf_max,
            .async_pf = async_pf,
            .pf_hist = pf_hist,
            .mtp = mtp_sets,
            .ck = ck,
            .b_h = b_h,
            .b_picks = b_picks,
            .b_ple_emb = b_ple_emb,
            .b_ple_tail = b_ple_tail,
            .b_logits = b_logits,
            .b_am_out = b_am_out,
            .b_pf_logs = b_pf_logs,
            .b_rlog_host = b_rlog,
            .b_pf_picks = b_pf_picks,
            .s_route_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3),
            .s_pf_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3),
            .s_pf_topk_t1 = s_pf_topk_t1,
            .s_moe_gus = try ec.bindParts(vk, c.VK_PIPE_MOE_GATE_UP_SILU, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 11 else 9)),
            .s_moe_down = try ec.bindParts(vk, c.VK_PIPE_MOE_NVFP4, c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id }, if (use_4bank) 10 else 8)),
            .s_moe_gus_m2 = s_moe_gus_m2,
            .s_moe_down_m2 = s_moe_down_m2,
            .s_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3),
            .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3),
            .s_final_norm = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, 5),
            .s_final_down = c.tf_vk_l0_make_set(vk, if (want_mtp) p_gemv_m2 else p_gemv, &[_]i32{ b_normed.id, fn_down.w.id, fn_down.s.id, fn_down.b.id, b_low.id }, 5),
            .s_final_up = c.tf_vk_l0_make_set(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, 6),
            .s_lm_head = try LmSets.make(vk, if (want_mtp) p_lm_m2 else p_lm, b_mixed.id, w_lm, b_logits.id, lm_limit, ssbo_align),
            .s_argmax_p1 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, 4),
            .s_argmax_p2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, 4),
            .s_route_topk_t1 = s_route_topk_t1,
            .s_moe_gus_t1 = s_moe_gus_t1,
            .s_moe_down_t1 = s_moe_down_t1,
            .s_combine_t1 = s_combine_t1,
            .s_wb_t1 = s_wb_t1,
            .s_combine_m2 = s_combine_m2,
            .s_wb_m2 = s_wb_m2,
            .s_final_norm_t1 = s_final_norm_t1,
            .s_final_up_t1 = s_final_up_t1,
            .s_argmax_p1_t1 = s_argmax_p1_t1,
            .s_argmax_p2_t1 = s_argmax_p2_t1,
            .b_dec_tiles = b_dec_tiles,
            .b_miss_tiles = b_miss_tiles,
            .b_dec_pairs = b_dec_pairs,
            .s_route_topk_d4 = s_route_topk_d4,
            .s_pf_topk_d4 = s_pf_topk_d4,
            .s_moe_gus_d4 = s_moe_gus_d4,
            .s_moe_gus_p1_d4 = s_moe_gus_p1_d4,
            .s_moe_gus_p24_d4 = s_moe_gus_p24_d4,
            .s_moe_down_d4 = s_moe_down_d4,
            .s_moe_down_p1_d4 = s_moe_down_p1_d4,
            .s_moe_down_p24_d4 = s_moe_down_p24_d4,
            .s_moe_gus_miss_d4 = s_moe_gus_miss_d4,
            .s_moe_gus_p1_miss_d4 = s_moe_gus_p1_miss_d4,
            .s_moe_gus_p24_miss_d4 = s_moe_gus_p24_miss_d4,
            .s_moe_down_miss_d4 = s_moe_down_miss_d4,
            .s_moe_down_p1_miss_d4 = s_moe_down_p1_miss_d4,
            .s_moe_down_p24_miss_d4 = s_moe_down_p24_miss_d4,
            .moe_gus_split = moe_gus_split,
            .moe_down_split = moe_down_split,
            .batch_submit = batch_submit,
            .s_final_down_d4 = s_final_down_d4,
            .s_final_up_d4 = s_final_up_d4,
            .s_lm_head_d4 = s_lm_head_d4,
            .s_argmax_p1_d4 = s_argmax_p1_d4,
            .s_argmax_p2_d4 = s_argmax_p2_d4,
            .head1b_mode = head1b_mode,
            .s_h1b_prep = s_h1b_prep,
            .s_h1b_scan = s_h1b_scan,
            .s_h1b_rescore = s_h1b_rescore,
            .s_h1b_argmax = s_h1b_argmax,
            .h1b_part_rows = h1b_part_rows,
            .spec_topk = spec_topk,
            .spec_max = spec_max,
            .spec_margin = spec_margin,
            .hmx_prefill = want_hmx_prefill and (ck != null) and ck.?.hmx_on,
            .want_hmx_prefill = req_hmx_prefill,
            .want_prefill_chunk = ck_tok_pre,
            .want_cache_mb = envCacheMb(),
        };
        eng.ec.pinned = ck_pinned;
        eng.ec.trace_wts = b_wts.asF32().ptr;
        // Drop mapped safetensor shard pages before startWorkers (and any Q2 pack build) so Pss_File stays low during load.
        for (eng.r.checkpoint.files.items) |*f| f.release(a);
        try eng.ec.startWorkers(a, dir, &eng.r);
        // Drop again after startWorkers so dead RssFile pages do not inflate process VmRSS.
        for (eng.r.checkpoint.files.items) |*f| f.release(a);
        var rss_mb: usize = 0;
        var swap_mb: usize = 0;
        {
            const sfd = std.c.open("/proc/self/status", .{ .ACCMODE = .RDONLY });
            if (sfd >= 0) {
                defer _ = std.c.close(sfd);
                var sbuf: [4096]u8 = undefined;
                var sused: usize = 0;
                while (sused < sbuf.len) {
                    const sn = std.c.read(sfd, sbuf[sused..].ptr, sbuf.len - sused);
                    if (sn <= 0) break;
                    sused += @intCast(sn);
                }
                var sit = std.mem.splitScalar(u8, sbuf[0..sused], '\n');
                while (sit.next()) |line| {
                    if (std.mem.startsWith(u8, line, "VmRSS:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmRSS:".len..], " \t");
                        if (ti.next()) |kb| rss_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    } else if (std.mem.startsWith(u8, line, "VmSwap:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmSwap:".len..], " \t");
                        if (ti.next()) |kb| swap_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    }
                }
            }
        }
        for (0..256) |b| {
            eng.ec.ple_lut[b] = roundBf16(fp8E4M3(@intCast(b)) * eng.ple_weight_scale);
        }
        const want_decode_fast_ple: bool = blk_dfp: {
            if (std.c.getenv("TF_VK_DECODE_FAST_PLE")) |v| {
                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk_dfp false;
            }
            break :blk_dfp true;
        };
        const want_ple_od_init: bool = blk_pod: {
            if (std.c.getenv("TF_VK_PLE_ODIRECT")) |v| {
                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk_pod false;
            }
            break :blk_pod true;
        };
        if (want_decode_fast_ple) {
            const files = eng.r.checkpoint.files.items;
            for (files, 0..) |*f, fi| {
                if (f.names.get("model.language_model.embed_tokens.weight")) |ew| {
                    const use_od = want_ple_od_init and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                    const dfd = if (use_od) eng.ec.dir_fds[fi] else f.file.handle;
                    eng.emb_loc = .{ .fd = dfd, .use_odirect = use_od, .base = f.data + ew.begin, .rows = 0 };
                    break;
                }
            }
            var ok = (eng.emb_loc.fd >= 0);
            if (ok and eng.mc.ple[1]) {
                var nb_ple: [200]u8 = undefined;
                for (0..256) |si| {
                    const wn = std.fmt.bufPrint(&nb_ple, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}) catch break;
                    const t_hdr = eng.r.header.get(wn) orelse break;
                    var loc: PleShardLoc = .{};
                    for (files, 0..) |*f, fi| {
                        if (f.names.get(wn)) |ew| {
                            const use_od = want_ple_od_init and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                            const dfd = if (use_od) eng.ec.dir_fds[fi] else f.file.handle;
                            loc = .{ .fd = dfd, .use_odirect = use_od, .base = f.data + ew.begin, .rows = t_hdr.shape[0] };
                            break;
                        }
                    }
                    if (loc.fd < 0) {
                        ok = false;
                        break;
                    }
                    eng.ple_locs[si] = loc;
                    eng.n_ple_shards += 1;
                }
                if (eng.n_ple_shards == 0) ok = false;
            }
            eng.fast_decode_ple = ok;
        }
        if (std.c.getenv("TF_VK_SPLIT_MOE")) |sp_env| {
            const sp_s = std.mem.span(sp_env);
            eng.split_moe = !std.mem.eql(u8, sp_s, "0");
        }
        if (std.c.getenv("TF_VK_MTP_DRAFT_VOCAB")) |dv_env| {
            eng.mtp_draft_vocab = std.fmt.parseInt(u32, std.mem.span(dv_env), 10) catch 65536;
        }
        if (std.c.getenv("TF_VK_Q4_SN_MAX_N")) |sn_env| {
            eng.q4_sn_max_n = std.fmt.parseInt(u32, std.mem.span(sn_env), 10) catch 4096;
        }
        std.debug.print("VK_ENGINE_READY layers={d} cache_slots={d} banks={d} cache_mb={d} rss_mb={d} swap_mb={d} max_ctx={d} mtp={d} q4={d} exp_bits={d} pf={d} chunks={d} evict={s} prefill_chunk={d} hmx_prefill={d} q4_sn_max_n={d}\n", .{ eng.mc.layers, eng.ec.slots, eng.ec.n_banks, cache_mb, rss_mb, swap_mb, MAX_CTX, @intFromBool(want_mtp), @intFromBool(q4_mode), exp_bits, pf_max, eng.ec.io_chunks, if (eng.ec.evict_lfu) "lfu" else "lru", if (eng.ck) |k| k.max_tok else 0, @intFromBool(eng.hmx_prefill), eng.q4_sn_max_n });
        return eng;
    }

    pub fn setBackground(eng: *VkQwen4Engine, on: bool) void {
        if (eng.ec.n_banks != 4 or eng.ec.n_parts > 0) return;
        if (on == eng.ec.shrunk) return;
        if (!on and eng.restore_failed_this_turn) return;

        // Always drain in-flight prefetch workers and GPU queue before touching Vulkan buffers or descriptor sets.
        if (eng.ec.pf_active) eng.ec.finishPrefetch(&eng.r) catch {};
        c.tf_vk_l0_wait_idle(eng.vk);

        const small_s_bytes: usize = @as(usize, eng.ec.half_slots) * eng.ec.s_stride;
        const full_s_bytes: usize = @as(usize, eng.ec.full_slots) * eng.ec.s_stride;

        if (on) {
            // Invalidate all experts resident in banks 1..3 while keeping their LFU heat intact.
            for (eng.ec.half_slots..eng.ec.full_slots) |sl| {
                const k = eng.ec.slot_key[sl];
                if (k >= 0) {
                    eng.ec.key_to_slot[@intCast(k)] = -1;
                    eng.ec.slot_key[sl] = -1;
                }
                if (eng.ec.pinned.len > sl) eng.ec.pinned[sl] = false;
            }
            eng.ec.last_protected_m2_cnt = 0;
            eng.ec.pf_count = 0;
            eng.ec.pf_active = false;
            eng.ec.stage_count = 0;

            const fail_rb_test: bool = blk: {
                if (std.c.getenv("TF_VK_TEST_FAIL_SHRINK_ROLLBACK")) |ep| {
                    const s = std.mem.span(ep);
                    if (s.len > 0 and s[0] != '0') break :blk true;
                }
                break :blk false;
            };
            const r1 = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w1.id, eng.ec.b_w0.id);
            const r2 = if (fail_rb_test) @as(c_int, -1) else c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w2.id, eng.ec.b_w0.id);
            const r3 = if (fail_rb_test) @as(c_int, -1) else c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w3.id, eng.ec.b_w0.id);
            if (r1 != 0 or r2 != 0 or r3 != 0) {
                var m1: ?*anyopaque = null;
                var m2: ?*anyopaque = null;
                var m3: ?*anyopaque = null;
                const ok1 = !fail_rb_test and (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w1.id, &m1) == 0 and m1 != null);
                const ok2 = !fail_rb_test and (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w2.id, &m2) == 0 and m2 != null);
                const ok3 = !fail_rb_test and (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w3.id, &m3) == 0 and m3 != null);
                if (ok1 and ok2 and ok3) {
                    eng.ec.b_w1.ptr = @ptrCast(m1.?);
                    eng.ec.b_w2.ptr = @ptrCast(m2.?);
                    eng.ec.b_w3.ptr = @ptrCast(m3.?);
                    std.debug.print("VK_BG_SHRINK_FAIL_ROLLED_BACK r={d}/{d}/{d}\n", .{ r1, r2, r3 });
                    return;
                }
                // Rollback incomplete: release all remaining non-bank0 banks and enter consistent small-cache state.
                _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w1.id, eng.ec.b_w0.id);
                _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w2.id, eng.ec.b_w0.id);
                _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w3.id, eng.ec.b_w0.id);
                eng.ec.b_w1.ptr = undefined;
                eng.ec.b_w2.ptr = undefined;
                eng.ec.b_w3.ptr = undefined;
                var ms_fb: ?*anyopaque = null;
                if (c.tf_vk_l0_resize_buf(eng.vk, eng.ec.b_s.id, small_s_bytes, small_s_bytes, &ms_fb) == 0 and ms_fb != null) {
                    eng.ec.b_s.ptr = @ptrCast(ms_fb.?);
                    eng.ec.b_s.len = small_s_bytes;
                }
                eng.ec.slots = eng.ec.half_slots;
                eng.ec.shrunk = true;
                eng.restore_failed_this_turn = false;
                eng.ec.rebuildLruShrink();
                std.debug.print("VK_BG_SHRINK_ROLLBACK_FORCED_SMALL r={d}/{d}/{d} slots={d} bs_mb={d}\n", .{ r1, r2, r3, eng.ec.slots, eng.ec.b_s.len / (1024 * 1024) });
                return;
            }
            eng.ec.b_w1.ptr = undefined;
            eng.ec.b_w2.ptr = undefined;
            eng.ec.b_w3.ptr = undefined;

            // Shrink b_s (scales) from full_slots to half_slots, keeping 0..half_slots intact.
            var ms: ?*anyopaque = null;
            if (c.tf_vk_l0_resize_buf(eng.vk, eng.ec.b_s.id, small_s_bytes, small_s_bytes, &ms) == 0 and ms != null) {
                eng.ec.b_s.ptr = @ptrCast(ms.?);
                eng.ec.b_s.len = small_s_bytes;
            } else {
                std.debug.print("VK_BG_SHRINK_BS_FAIL keeping_full_bs=1\n", .{});
            }

            eng.ec.slots = eng.ec.half_slots;
            eng.ec.shrunk = true;
            eng.restore_failed_this_turn = false;
            eng.ec.rebuildLruShrink();
            std.debug.print("VK_BG_SHRINK slots={d}->{d} banks=4->1 bs_mb={d}\n", .{ eng.ec.full_slots, eng.ec.slots, eng.ec.b_s.len / (1024 * 1024) });
        } else {
            const t_res0 = nowNs();
            var m1: ?*anyopaque = null;
            var m2: ?*anyopaque = null;
            var m3: ?*anyopaque = null;
            var ms: ?*anyopaque = null;
            const ok1 = (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w1.id, &m1) == 0 and m1 != null);
            const ok2 = ok1 and (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w2.id, &m2) == 0 and m2 != null);
            const ok3 = ok2 and (c.tf_vk_l0_restore_buf(eng.vk, eng.ec.b_w3.id, &m3) == 0 and m3 != null);
            const oks = ok3 and (c.tf_vk_l0_resize_buf(eng.vk, eng.ec.b_s.id, full_s_bytes, small_s_bytes, &ms) == 0 and ms != null);
            if (!oks) {
                if (ok1) _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w1.id, eng.ec.b_w0.id);
                if (ok2) _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w2.id, eng.ec.b_w0.id);
                if (ok3) _ = c.tf_vk_l0_release_buf(eng.vk, eng.ec.b_w3.id, eng.ec.b_w0.id);
                eng.ec.b_w1.ptr = undefined;
                eng.ec.b_w2.ptr = undefined;
                eng.ec.b_w3.ptr = undefined;
                eng.restore_failed_this_turn = true;
                std.debug.print("VK_BG_RESTORE_FAIL staying_small=1 slots={d}\n", .{eng.ec.slots});
                return;
            }
            eng.ec.b_w1.ptr = @ptrCast(m1.?);
            eng.ec.b_w2.ptr = @ptrCast(m2.?);
            eng.ec.b_w3.ptr = @ptrCast(m3.?);
            eng.ec.b_s.ptr = @ptrCast(ms.?);
            eng.ec.b_s.len = full_s_bytes;
            eng.ec.slots = eng.ec.full_slots;
            eng.ec.shrunk = false;
            eng.ec.rebuildLruRestore();
            std.debug.print("VK_BG_RESTORE slots={d}->{d} banks=1->4 bs_mb={d} ms={d}\n", .{ eng.ec.half_slots, eng.ec.slots, eng.ec.b_s.len / (1024 * 1024), (nowNs() - t_res0) / 1_000_000 });
        }
    }

    pub fn deinit(eng: *VkQwen4Engine) void {
        if (eng.pf_hist) |*h| h.deinit(std.heap.page_allocator);
        if (eng.hmx_prefill) {
            for (eng.layers) |ls| {
                c.tf_hmx_free_weight(ls.hmx_qkv);
                c.tf_hmx_free_weight(ls.hmx_z);
                c.tf_hmx_free_weight(ls.hmx_wout);
                c.tf_hmx_free_weight(ls.hmx_q);
                c.tf_hmx_free_weight(ls.hmx_k);
                c.tf_hmx_free_weight(ls.hmx_v);
            }
            c.tf_hmx_shutdown();
        }
        if (eng.ck) |k| {
            eng.a.free(k.pin_list);
            eng.a.free(k.n_uniq);
        }
        eng.ec.deinit(eng.a);
        eng.ple_policy.deinit();
        eng.r.close();
        eng.mc.deinit();
        c.tf_vk_l0_close(eng.vk);
        eng.a.free(eng.model_dir);
        eng.a.destroy(eng);
    }

    pub fn reset(eng: *VkQwen4Engine) void {
        for (0..eng.mc.layers) |L| {
            if (eng.layers[L].b_conv) |b| @memset(b.asU16(), 0);
            if (eng.layers[L].b_state) |b| @memset(b.asF32(), 0);
        }
        @memset(eng.b_ple_tail.asU16(), 0);
        eng.ple_tail_toks = .{ @intCast(eng.mc.ple_eos), @intCast(eng.mc.ple_eos) };
        eng.ec.stage_count = 0;
        eng.pos = 0;
        eng.cur_bank = 0;
        eng.mtp_pos = 0;
        eng.stepped_len = 0;
    }

    fn recordFront(eng: *VkQwen4Engine, ls: LayerSets, do_spec: bool) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            const pc_pk: PcQ8 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8), (eng.W + 15) / 16, 1, 1);
            const pc_pv: PcQ8 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8), (eng.D + 15) / 16, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            const pc_pc: PcPleConv = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConv), eng.W / 256, 1, 1);
        }

        const pc_an: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        if (ls.is_linear) {
            const pc_qkv: PcQ8 = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_qkv, &pc_qkv, @sizeOf(PcQ8), (eng.CH + 15) / 16, 1, 1);
            const pc_z: PcQ8 = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_z, &pc_z, @sizeOf(PcQ8), (eng.VW + 15) / 16, 1, 1);
            const pc_b: PcQ8 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_b, &pc_b, @sizeOf(PcQ8), (eng.VH + 15) / 16, 1, 1);
            const pc_a: PcQ8 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_a, &pc_a, @sizeOf(PcQ8), (eng.VH + 15) / 16, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFront = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFront), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecur = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecur), eng.VH, 1, 1);
            const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        } else {
            const pc_q: PcQ8 = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ls.s_q, &pc_q, @sizeOf(PcQ8), (eng.NQ * 2 * eng.HD + 15) / 16, 1, 1);
            const pc_k: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_k, &pc_k, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            const pc_v: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_v, &pc_v, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
            const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
            const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ls.s_wout, &pc_wo, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        }

        const pc_mn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        if (do_spec and ls.s_pf_router_logits >= 0) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_pf_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
    }

    // Routed + shared expert MLP and the hidden writeback for one token (s_moe_* read b_picks/b_slot_map).
    fn recordMoe(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        c.tf_vk_l0_barrier(eng.vk);
        const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        c.tf_vk_l0_barrier(eng.vk);
        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
    }

    inline fn dispatchGemvM2(eng: *VkQwen4Engine, set_id: i32, pc: *const PcQ8M2, n: u32, with_barrier: bool) void {
        const use_sn = eng.q4_mode and n <= eng.q4_sn_max_n;
        const pipe = if (use_sn) eng.p_gemv_sn_m2 else eng.p_gemv_m2;
        const gx: u32 = if (use_sn) (n + 3) / 4 else (n + 15) / 16;
        if (with_barrier) {
            c.tf_vk_l0_dispatch(eng.vk, pipe, set_id, pc, @sizeOf(PcQ8M2), gx, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, pipe, set_id, pc, @sizeOf(PcQ8M2), gx, 1, 1);
        }
    }

    inline fn dispatchGemvMb(eng: *VkQwen4Engine, set_id: i32, pc: *const PcQ4SnMb, n: u32, y_grp: u32, with_barrier: bool) void {
        const use_sn4 = n <= eng.q4_sn_max_n;
        const pipe: u32 = if (use_sn4) c.VK_PIPE_Q4_GEMV_SN4_MB else c.VK_PIPE_Q4_GEMV_SN_MB;
        const gx: u32 = if (use_sn4) (n + 3) / 4 else (n + 15) / 16;
        if (with_barrier) {
            c.tf_vk_l0_dispatch(eng.vk, pipe, set_id, pc, @sizeOf(PcQ4SnMb), gx, y_grp, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, pipe, set_id, pc, @sizeOf(PcQ4SnMb), gx, y_grp, 1);
        }
    }

    fn fillTilesFromUnionM2(eng: *VkQwen4Engine, n_uniq: usize) usize {
        const umap = eng.ec.b_union.asU32();
        const tiles = eng.b_dec_tiles.asU32();
        const pairs = eng.b_dec_pairs.asU32();
        var n_c1: usize = 0;
        for (0..n_uniq) |u| {
            const has0 = (umap[u * 4 + 1] != 0xffffffff);
            const has1 = (umap[u * 4 + 2] != 0xffffffff);
            if (!(has0 and has1)) n_c1 += 1;
        }
        var p1: usize = 0;
        var p2: usize = n_c1;
        var pair_cur: u32 = 0;
        for (0..n_uniq) |u| {
            const pslot = umap[u * 4 + 0];
            const s0 = umap[u * 4 + 1];
            const s1 = umap[u * 4 + 2];
            const has0 = (s0 != 0xffffffff);
            const has1 = (s1 != 0xffffffff);
            const cnt: u32 = @as(u32, @intFromBool(has0)) + @as(u32, @intFromBool(has1));
            const poff = pair_cur;
            if (has0) {
                pairs[pair_cur * 2 + 0] = 0;
                pairs[pair_cur * 2 + 1] = s0;
                pair_cur += 1;
            }
            if (has1) {
                pairs[pair_cur * 2 + 0] = 1;
                pairs[pair_cur * 2 + 1] = eng.TK + s1;
                pair_cur += 1;
            }
            const dst = if (cnt == 1) blk: {
                const d = p1;
                p1 += 1;
                break :blk d;
            } else blk: {
                const d = p2;
                p2 += 1;
                break :blk d;
            };
            tiles[dst * 4 + 0] = pslot;
            tiles[dst * 4 + 1] = poff;
            tiles[dst * 4 + 2] = cnt;
            tiles[dst * 4 + 3] = 0;
        }
        return n_c1;
    }

    // Same for a token pair (M2 kernels, expert union in ec.b_union).
    fn recordMoeM2(eng: *VkQwen4Engine, ls: LayerSets, n_uniq: usize, gus_c1: ?usize) void {
        if (gus_c1) |c1| {
            eng.dispatchMoeGusMb(n_uniq, c1, false, false);
        } else {
            const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, @intCast(n_uniq), 1);
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
        c.tf_vk_l0_barrier(eng.vk);
        const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, @intCast(n_uniq), 1);
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        eng.dispatchGemvM2(ls.s_sh_down, &pc_sd, eng.D, false);
        c.tf_vk_l0_barrier(eng.vk);
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, 2, 1);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    fn recordMoeM2HitsAndShared(eng: *VkQwen4Engine, ls: LayerSets, n_hits: usize, gus_c1: ?usize) void {
        if (n_hits > 0) {
            if (gus_c1) |c1| {
                eng.dispatchMoeGusMb(n_hits, c1, false, false);
            } else {
                const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(n_hits), .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, @intCast(n_hits), 1);
            }
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
        c.tf_vk_l0_barrier(eng.vk);
        if (n_hits > 0) {
            const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(n_hits), .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, @intCast(n_hits), 1);
        }
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        eng.dispatchGemvM2(ls.s_sh_down, &pc_sd, eng.D, false);
        c.tf_vk_l0_barrier(eng.vk);
    }

    fn recordMoeM2MissesAndCombine(eng: *VkQwen4Engine, n_misses: usize, gus_c1: ?usize) void {
        if (gus_c1) |c1| {
            eng.dispatchMoeGusMb(n_misses, c1, false, true);
        } else {
            const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(n_misses), .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, @intCast(n_misses), 1);
        }
        const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(n_misses), .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, @intCast(n_misses), 1);
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, 2, 1);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    // Shared expert MLP + combine + writeback only (when routed expert outputs are precomputed in b_moe_ys).
    fn recordSharedCombineWb(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch(eng.vk, eng.p_sh_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv_sn, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
    }

    fn recordSharedCombineWbM2(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
        c.tf_vk_l0_barrier(eng.vk);
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        eng.dispatchGemvM2(ls.s_sh_down, &pc_sd, eng.D, true);
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, 2, 1);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    pub fn step(eng: *VkQwen4Engine, tok: u32, want_logits: bool) !u32 {
        if (eng.has_mtp) {
            const res = try eng.stepPair(tok, tok, false, want_logits);
            return res.id0;
        }
        if (eng.pos >= eng.MAX_CTX) return error.ContextOverflow;
        if (eng.step_count % 24 == 0) {
            eng.thermal_st = c.tf_vk_thermal_status();
        }
        eng.step_count += 1;
        const step_spec = (eng.spec_topk > 0 and eng.thermal_st == 0);
        var emb_row: [4096]u8 = undefined;
        const raw_emb = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * eng.D * 2, eng.D * 2, emb_row[0 .. eng.D * 2]);
        for (0..eng.S) |s_idx| {
            @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw_emb);
        }
        if (eng.mc.ple[1]) {
            var ple_ids: [16]usize = undefined;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
            const head_w = eng.mc.ple_dim / ple_ids.len;
            const ple_dst = eng.b_ple_emb.asU16();
            for (ple_ids, 0..) |pid, j| {
                try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_weight_scale);
            }
        }

        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFront(eng.layers[0], step_spec);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;

        const rl_target = rlogTraceTarget();
        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            if (rl_target != null and rl_target.? == eng.pos) rlogTrace("single", eng.pos, L, eng.b_rlog_host.asF32()[0..eng.NE]);
            try eng.ec.demand8(&eng.r, L, eng.b_picks.asU32()[0..eng.TK]);

            var spec_ids: [12]u32 = undefined;
            var spec_n: usize = 0;
            const do_spec = (step_spec and L + 1 < eng.mc.layers);
            if (do_spec) {
                const logs = eng.b_pf_logs.asF32()[0..eng.NE];
                const need = @max(eng.spec_topk, 9);
                var used: [256]bool = @splat(false);
                var top_id: [12]u32 = undefined;
                var top_val: [12]f32 = undefined;
                for (0..need) |k| {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = 0;
                    for (0..eng.NE) |e| {
                        if (!used[e] and logs[e] > bv) {
                            bv = logs[e];
                            bi = @intCast(e);
                        }
                    }
                    used[bi] = true;
                    top_id[k] = bi;
                    top_val[k] = bv;
                }
                const s9 = top_val[8];
                for (0..eng.spec_topk) |k| {
                    if (top_val[k] - s9 >= eng.spec_margin) {
                        spec_ids[spec_n] = top_id[k];
                        spec_n += 1;
                    }
                }
            }

            if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
            eng.recordMoe(ls);

            if (L + 1 < eng.mc.layers) {
                eng.recordFront(eng.layers[L + 1], step_spec);
            } else if (want_logits) {
                const pc_fn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
                const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_gemv, eng.s_final_down, &pc_fd, @sizeOf(PcQ8), (eng.LR + 15) / 16, 1, 1);
                const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                c.tf_vk_l0_dispatch(eng.vk, eng.p_hc_up, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                if (eng.head1b_mode == 1) {
                    eng.dispatchHead1b(1);
                } else {
                    const pc_lm: PcQ8 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
                    eng.s_lm_head.dispatch(eng.vk, eng.p_lm, pc_lm, 1);
                    const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
                }
            }

            if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
            if (do_spec and spec_n > 0) {
                eng.ec.prefetchStaging(&eng.r, L + 1, spec_ids[0..spec_n], eng.spec_max);
            }
            if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
        }
        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;

        if (!want_logits) return 0;
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        return am_out[0];
    }

    fn dispatchHead1b(eng: *VkQwen4Engine, n_tok: u32) void {
        const pc_p: PcHead1bPrep = .{ .d = eng.D, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HEAD1B_PREP, eng.s_h1b_prep, &pc_p, @sizeOf(PcHead1bPrep), n_tok, 1, 1);
        const pc_s: PcHead1bScan = .{ .vocab = eng.VOCAB, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HEAD1B_SCAN, eng.s_h1b_scan, &pc_s, @sizeOf(PcHead1bScan), 256, 1, 1);
        if (eng.h1b_part_rows > 0) {
            const pc_r: PcHead1bRescoreP = .{ .k = eng.D, .n_cand = 512, .part_rows = eng.h1b_part_rows };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HEAD1B_RESCORE, eng.s_h1b_rescore, &pc_r, @sizeOf(PcHead1bRescoreP), 512, n_tok, 1);
        } else {
            const pc_r: PcHead1bRescore = .{ .k = eng.D, .n_cand = 512 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HEAD1B_RESCORE, eng.s_h1b_rescore, &pc_r, @sizeOf(PcHead1bRescore), 512, n_tok, 1);
        }
        const pc_a: PcHead1bArgmax = .{ .n_cand = 512 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HEAD1B_ARGMAX, eng.s_h1b_argmax, &pc_a, @sizeOf(PcHead1bArgmax), n_tok, 1, 1);
    }

    fn recordFrontM2(eng: *VkQwen4Engine, ls: LayerSets) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            const pc_pk: PcQ8M2 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
            eng.dispatchGemvM2(ls.s_ple_key, &pc_pk, eng.W, false);
            const pc_pv: PcQ8M2 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
            eng.dispatchGemvM2(ls.s_ple_val, &pc_pv, eng.D, false);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
        }
        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_attn_up_t1, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }

        if (ls.is_linear) {
            const pc_qkv: PcQ8M2 = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            eng.dispatchGemvM2(ls.s_qkv, &pc_qkv, eng.CH, false);
            const pc_z: PcQ8M2 = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            eng.dispatchGemvM2(ls.s_z, &pc_z, eng.VW, false);
            const pc_b: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            eng.dispatchGemvM2(ls.s_b, &pc_b, eng.VH, false);
            const pc_a: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            eng.dispatchGemvM2(ls.s_a, &pc_a, eng.VH, false);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            eng.dispatchGemvM2(ls.s_wout, &pc_wo, eng.D, true);
        } else {
            const pc_q: PcQ8M2 = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
            eng.dispatchGemvM2(ls.s_q, &pc_q, eng.NQ * 2 * eng.HD, false);
            const pc_k: PcQ8M2 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_k, &pc_k, @sizeOf(PcQ8M2), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            const pc_v: PcQ8M2 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_v, &pc_v, @sizeOf(PcQ8M2), (eng.NKV * eng.HD + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
            const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            eng.dispatchGemvM2(ls.s_wout, &pc_wo, eng.D, true);
        }

        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (eng.q4_mode) {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_HC_UP_MIX, ls.s_mlp_up_t1, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }
        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
        const pf_this = (eng.pf_max > 0 and ls.s_pf_router_logits >= 0);
        if (pf_this) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
        if (pf_this) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
        }
    }

    pub fn normalizeBankFor2Bank(eng: *VkQwen4Engine) void {
        if (eng.cur_bank < 2) return;
        const cb: usize = eng.cur_bank;
        const conv_elems: usize = 3 * eng.CH;
        const state_elems: usize = eng.VH * 128 * 128;
        for (0..eng.mc.layers) |L| {
            if (eng.layers[L].b_conv) |b| {
                const s = b.asU16();
                @memcpy(s[0..conv_elems], s[cb * conv_elems ..][0..conv_elems]);
            }
            if (eng.layers[L].b_state) |b| {
                const s = b.asF32();
                @memcpy(s[0..state_elems], s[cb * state_elems ..][0..state_elems]);
            }
        }
        const ple_elems: usize = (eng.mc.ple_conv - 1) * eng.mc.ngram * eng.W;
        const pt = eng.b_ple_tail.asU16();
        @memcpy(pt[0..ple_elems], pt[cb * ple_elems ..][0..ple_elems]);
        eng.cur_bank = 0;
    }

    pub fn stepPair(eng: *VkQwen4Engine, tok0: u32, tok1: u32, force_accept: ?bool, want_logits: bool) !struct { id0: u32, id1: u32, accepted: bool } {
        eng.normalizeBankFor2Bank();
        if (eng.pos + 1 >= eng.MAX_CTX) return error.ContextOverflow;
        if (want_logits) {
            const TestNonNpuFail = struct {
                var fired: bool = false;
            };
            if (!TestNonNpuFail.fired) {
                if (std.c.getenv("TF_VK_TEST_NON_NPU_FAIL")) |v| {
                    if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') {
                        TestNonNpuFail.fired = true;
                        std.debug.print("VK_TEST_INJECT_NON_NPU_FAIL pos={d}\n", .{eng.pos});
                        return error.NonfiniteLogit;
                    }
                }
            }
        }
        const do_dprof = want_logits and (std.c.getenv("TF_VK_DECODE_PROFILE") != null);
        const t_step0: u64 = if (do_dprof) nowNs() else 0;
        var saved_ple_tail = eng.ple_tail_toks;
        if (eng.fast_decode_ple) {
            var n_pj: usize = 0;
            const d_bytes: u32 = eng.D * 2;
            eng.ec.ple_jobs[n_pj] = .{
                .fd = eng.emb_loc.fd,
                .use_odirect = eng.emb_loc.use_odirect,
                .is_raw = true,
                .off = eng.emb_loc.base + @as(u64, tok0) * d_bytes,
                .len = d_bytes,
                .dst = eng.b_h.ptr,
            };
            n_pj += 1;
            eng.ec.ple_jobs[n_pj] = .{
                .fd = eng.emb_loc.fd,
                .use_odirect = eng.emb_loc.use_odirect,
                .is_raw = true,
                .off = eng.emb_loc.base + @as(u64, tok1) * d_bytes,
                .len = d_bytes,
                .dst = eng.b_h.ptr + eng.W * 2,
            };
            n_pj += 1;
            if (eng.mc.ple[1]) {
                var ple_ids0: [16]usize = undefined;
                var ple_ids1: [16]usize = undefined;
                try eng.ple_policy.step(&eng.ple_tail_toks, tok0, &ple_ids0);
                saved_ple_tail = eng.ple_tail_toks;
                try eng.ple_policy.step(&eng.ple_tail_toks, tok1, &ple_ids1);
                const head_w = eng.mc.ple_dim / ple_ids0.len;
                const first_rows = eng.ple_locs[0].rows;
                const ple_dst0 = eng.b_ple_emb.asU16()[0..eng.mc.ple_dim];
                const ple_dst1 = eng.b_ple_emb.asU16()[eng.mc.ple_dim .. 2 * eng.mc.ple_dim];
                for (ple_ids0, 0..) |pid, j| {
                    var sh = pid / first_rows;
                    var rid = pid - sh * first_rows;
                    while (sh < eng.n_ple_shards and rid >= eng.ple_locs[sh].rows) {
                        rid -= eng.ple_locs[sh].rows;
                        sh += 1;
                    }
                    if (sh >= eng.n_ple_shards) return error.TokenOutOfRange;
                    const loc = eng.ple_locs[sh];
                    eng.ec.ple_jobs[n_pj] = .{
                        .fd = loc.fd,
                        .use_odirect = loc.use_odirect,
                        .is_raw = false,
                        .off = loc.base + @as(u64, rid) * head_w,
                        .len = @intCast(head_w),
                        .dst = @ptrCast(&ple_dst0[j * head_w]),
                    };
                    n_pj += 1;
                }
                for (ple_ids1, 0..) |pid, j| {
                    var sh = pid / first_rows;
                    var rid = pid - sh * first_rows;
                    while (sh < eng.n_ple_shards and rid >= eng.ple_locs[sh].rows) {
                        rid -= eng.ple_locs[sh].rows;
                        sh += 1;
                    }
                    if (sh >= eng.n_ple_shards) return error.TokenOutOfRange;
                    const loc = eng.ple_locs[sh];
                    eng.ec.ple_jobs[n_pj] = .{
                        .fd = loc.fd,
                        .use_odirect = loc.use_odirect,
                        .is_raw = false,
                        .off = loc.base + @as(u64, rid) * head_w,
                        .len = @intCast(head_w),
                        .dst = @ptrCast(&ple_dst1[j * head_w]),
                    };
                    n_pj += 1;
                }
            }
            try eng.ec.runPleJobs(n_pj);
            const raw0_s = eng.b_h.ptr[0..d_bytes];
            const raw1_s = eng.b_h.ptr[eng.W * 2 ..][0..d_bytes];
            for (1..eng.S) |s_idx| {
                @memcpy(eng.b_h.ptr[s_idx * d_bytes ..][0..d_bytes], raw0_s);
                @memcpy(eng.b_h.ptr[eng.W * 2 + s_idx * d_bytes ..][0..d_bytes], raw1_s);
            }
        } else {
            var emb0: [4096]u8 = undefined;
            var emb1: [4096]u8 = undefined;
            const raw0 = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok0) * eng.D * 2, eng.D * 2, emb0[0 .. eng.D * 2]);
            const raw1 = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok1) * eng.D * 2, eng.D * 2, emb1[0 .. eng.D * 2]);
            for (0..eng.S) |s_idx| {
                @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw0);
                @memcpy(eng.b_h.ptr[eng.W * 2 + s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw1);
            }
            if (eng.mc.ple[1]) {
                var ple_ids0: [16]usize = undefined;
                var ple_ids1: [16]usize = undefined;
                try eng.ple_policy.step(&eng.ple_tail_toks, tok0, &ple_ids0);
                saved_ple_tail = eng.ple_tail_toks;
                try eng.ple_policy.step(&eng.ple_tail_toks, tok1, &ple_ids1);
                const head_w = eng.mc.ple_dim / ple_ids0.len;
                const ple_dst0 = eng.b_ple_emb.asU16()[0..eng.mc.ple_dim];
                const ple_dst1 = eng.b_ple_emb.asU16()[eng.mc.ple_dim .. 2 * eng.mc.ple_dim];
                for (ple_ids0, 0..) |pid, j| {
                    try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst0[j * head_w ..][0..head_w], eng.ple_weight_scale);
                }
                for (ple_ids1, 0..) |pid, j| {
                    try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst1[j * head_w ..][0..head_w], eng.ple_weight_scale);
                }
            }
        }
        const t_emb_ple: u64 = if (do_dprof) nowNs() else 0;

        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFrontM2(eng.layers[0]);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        const t_front0: u64 = if (do_dprof) nowNs() else 0;

        var demand_ns: u64 = 0;
        var rec_ns: u64 = 0;
        var pf_ns: u64 = 0;
        var wait_ns: u64 = 0;
        var l39_ns: u64 = 0;
        const hits_before = eng.ec.hits;
        const misses_before = eng.ec.misses;

        const picks_u32 = eng.b_picks.asU32();
        const picks1_u32 = picks_u32[PICKS_STRIDE_B / 4 ..];
        const pf_picks_u32 = eng.b_pf_picks.asU32();
        const pf_picks1_u32 = pf_picks_u32[PICKS_STRIDE_B / 4 ..];
        var saved_pf0: [8]u32 = undefined;
        var saved_pf1: [8]u32 = undefined;
        const rl_target = rlogTraceTarget();
        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            if (rl_target) |t| {
                const rl = eng.b_rlog_host.asF32();
                if (t == eng.pos) rlogTrace("pair-s0", eng.pos, L, rl[0..eng.NE]);
                if (t == eng.pos + 1) rlogTrace("pair-s1", eng.pos + 1, L, rl[RLOG_STRIDE_B / 4 ..][0..eng.NE]);
            }
            const do_pf_l = (eng.pf_max > 0 and L + 1 < eng.mc.layers);
            if (do_pf_l) {
                @memcpy(&saved_pf0, pf_picks_u32[0..eng.TK]);
                @memcpy(&saved_pf1, pf_picks1_u32[0..eng.TK]);
            }
            if (eng.pf_hist) |*h| {
                // b_rlog holds layer L's real router logits; b_pf_logs holds the early guess for layer L + 1.
                const rl = eng.b_rlog_host.asF32();
                h.observe(L, rl[0..eng.NE]);
                if (do_pf_l) {
                    const pl = eng.b_pf_logs.asF32();
                    h.pick(L + 1, pl[0..eng.NE], saved_pf0[0..eng.TK], true);
                    h.pick(L + 1, pl[RLOG_STRIDE_B / 4 ..][0..eng.NE], saved_pf1[0..eng.TK], false);
                }
            }
            const t_d0: u64 = if (do_dprof) nowNs() else 0;
            var t_d1: u64 = t_d0;
            const use_m2_gus_split = eng.moe_gus_split and (eng.s_moe_gus_p1_d4 >= 0);
            if (eng.split_moe) {
                const sp = eng.ec.prepareUnionM2Split(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                if (sp.n_misses == 0) {
                    const hit_c1: ?usize = if (use_m2_gus_split) eng.fillTilesFromUnionM2(sp.n_hits) else null;
                    t_d1 = if (do_dprof) nowNs() else 0;
                    if (do_dprof) demand_ns += t_d1 - t_d0;
                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    eng.recordMoeM2(ls, sp.n_hits, hit_c1);
                } else {
                    // Overlap GPU execution of cached HIT experts + shared expert with async flash pread of MISSes
                    const hit_c1: ?usize = if (use_m2_gus_split and sp.n_hits > 0) eng.fillTilesFromUnionM2(sp.n_hits) else null;
                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    eng.recordMoeM2HitsAndShared(ls, sp.n_hits, hit_c1);
                    if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                    try eng.ec.runJobs(&eng.r, sp.n_jobs);
                    if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
                    const umap = eng.ec.b_union.asU32();
                    for (0..sp.n_misses) |m| {
                        umap[m * 4 + 0] = sp.miss_umap[m][0];
                        umap[m * 4 + 1] = sp.miss_umap[m][1];
                        umap[m * 4 + 2] = sp.miss_umap[m][2];
                        umap[m * 4 + 3] = sp.miss_umap[m][3];
                    }
                    const miss_c1: ?usize = if (use_m2_gus_split) eng.fillTilesFromUnionM2(sp.n_misses) else null;
                    t_d1 = if (do_dprof) nowNs() else 0;
                    if (do_dprof) demand_ns += t_d1 - t_d0;
                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    eng.recordMoeM2MissesAndCombine(sp.n_misses, miss_c1);
                }
            } else {
                const n_uniq = try eng.ec.demandUnionM2(&eng.r, L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                const all_c1: ?usize = if (use_m2_gus_split) eng.fillTilesFromUnionM2(n_uniq) else null;
                t_d1 = if (do_dprof) nowNs() else 0;
                if (do_dprof) demand_ns += t_d1 - t_d0;
                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                eng.recordMoeM2(ls, n_uniq, all_c1);
            }

            if (L + 1 < eng.mc.layers) {
                eng.recordFrontM2(eng.layers[L + 1]);
            } else if (want_logits) {
                const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_M2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                const pc_fd: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                eng.dispatchGemvM2(eng.s_final_down, &pc_fd, eng.LR, true);
                const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                if (eng.q4_mode) {
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                } else {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, eng.s_final_up_t1, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                    c.tf_vk_l0_barrier(eng.vk);
                }
                if (eng.head1b_mode == 1) {
                    eng.dispatchHead1b(2);
                } else {
                    const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
                    eng.s_lm_head.dispatch(eng.vk, eng.p_lm_m2, pc_lm, 1);
                    const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    c.tf_vk_l0_barrier(eng.vk);
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_t1, &pc_am, 0, 1, 1, 1);
                }
            }
            const t_r1: u64 = if (do_dprof) nowNs() else 0;
            if (do_dprof) rec_ns += t_r1 - t_d1;
            if (do_pf_l) {
                if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                eng.ec.prefetchNextM2(&eng.r, L + 1, saved_pf0[0..eng.TK], saved_pf1[0..eng.TK], @min(eng.pf_max, @as(usize, 2)));
                const t_p1: u64 = if (do_dprof) nowNs() else 0;
                if (do_dprof) pf_ns += t_p1 - t_r1;
                if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
                if (do_dprof) wait_ns += nowNs() - t_p1;
            } else {
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
                if (do_dprof) {
                    const dt = nowNs() - t_r1;
                    wait_ns += dt;
                    if (L + 1 == eng.mc.layers) l39_ns = dt;
                }
            }
        }
        if (do_dprof) {
            const total_us = (nowNs() - t_step0) / 1000;
            std.debug.print("VK_DECODE_PROF pos={d} total={d}us emb_ple={d}us f0={d}us demand={d}us rec={d}us pf={d}us wait={d}us l39={d}us hits={d} misses={d}\n", .{
                eng.pos,
                total_us,
                (t_emb_ple - t_step0) / 1000,
                (t_front0 - t_emb_ple) / 1000,
                demand_ns / 1000,
                rec_ns / 1000,
                pf_ns / 1000,
                wait_ns / 1000,
                l39_ns / 1000,
                eng.ec.hits - hits_before,
                eng.ec.misses - misses_before,
            });
        }

        const am_out0 = eng.b_am_out.asU32();
        const am_out1 = am_out0[256 / 4 ..];
        var id0: u32 = 0;
        var id1: u32 = 0;
        if (want_logits) {
            if (am_out0[1] != 0 or am_out1[1] != 0) return error.NonfiniteLogit;
            id0 = am_out0[0];
            id1 = am_out1[0];
        }

        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok0;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;

        const is_accept = if (force_accept) |fa| fa else (tok1 == id0);
        if (is_accept) {
            eng.cur_bank ^= 1;
            if (eng.pos < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos] = tok1;
                eng.stepped_len = eng.pos + 1;
            }
            eng.pos += 1;
            if (force_accept == null) eng.mtp_accepted += 1;
        } else {
            eng.ple_tail_toks = saved_ple_tail;
            if (force_accept == null) eng.mtp_rejected += 1;
        }
        return .{ .id0 = id0, .id1 = id1, .accepted = is_accept };
    }

    fn recordFrontMb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32) void {
        const vk = eng.vk;
        const y_grp: u32 = (n_tok + 3) / 4;
        if (ls.has_ple) {
            const pc_pk: PcQ4SnMb = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_ple_key_d4, &pc_pk, eng.W, y_grp, false);
            const pc_pv: PcQ4SnMb = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_ple_val_d4, &pc_pv, eng.D, y_grp, false);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            for (0..n_tok) |ti| {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_d4[ti], &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            }
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = (n_tok << 4) | (eng.cur_bank & 3) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
        }
        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
        const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
        eng.dispatchGemvMb(ls.s_attn_down_d4, &pc_ad, eng.LR, y_grp, false);
        const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj_d4, &pc_ai, @sizeOf(PcBf16Mb), eng.S, y_grp, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_attn_up_d4, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, y_grp, 1);

        if (ls.is_linear) {
            const pc_qkv: PcQ4SnMb = .{ .n = eng.CH, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_qkv_d4, &pc_qkv, eng.CH, y_grp, false);
            const pc_z: PcQ4SnMb = .{ .n = eng.VW, .k = eng.D, .out_off = eng.CH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_z_d4, &pc_z, eng.VW, y_grp, false);
            const pc_b: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_b_d4, &pc_b, eng.VH, y_grp, false);
            const pc_a: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_a_d4, &pc_a, eng.VH, y_grp, false);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @as(u32, @intFromBool(eng.conv_bf16)) | 2, .cur_bank = eng.cur_bank & 3, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_d4, &pc_gf, @sizeOf(PcGdnFrontMb), eng.CH / 128, 1, 1);
            const pc_gr: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @as(u32, @intFromBool(eng.mc.gate == .sigmoid)) | 4, .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank & 3, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_MB, ls.s_gdn_recur_d4, &pc_gr, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
            const pc_wo: PcQ4SnMb = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_wout_d4, &pc_wo, eng.D, y_grp, true);
        } else {
            const pc_q: PcQ4SnMb = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_q_d4, &pc_q, eng.NQ * 2 * eng.HD, y_grp, false);
            const pc_k: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_k_d4, &pc_k, eng.NKV * eng.HD, y_grp, false);
            const pc_v: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_v_d4, &pc_v, eng.NKV * eng.HD, y_grp, false);
            c.tf_vk_l0_barrier(vk);
            const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_d4, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .scale = sc };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_d4, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, y_grp, 1);
            const pc_wo: PcQ4SnMb = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
            eng.dispatchGemvMb(ls.s_wout_d4, &pc_wo, eng.D, y_grp, true);
        }

        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
        const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
        eng.dispatchGemvMb(ls.s_mlp_down_d4, &pc_md, eng.LR, y_grp, false);
        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_d4, &pc_mi, @sizeOf(PcBf16Mb), eng.S, y_grp, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_d4, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, y_grp, 1);

        const pc_rl: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_d4, &pc_rl, @sizeOf(PcRouterLogitsMb), r_wg, y_grp, 1);
        const pf_this = (eng.pf_max > 0 and ls.s_pf_router_logits_d4 >= 0);
        if (pf_this) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_pf_router_logits_d4, &pc_rl, @sizeOf(PcRouterLogitsMb), r_wg, y_grp, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_d4, &pc_tk, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
        if (pf_this) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_pf_topk_d4, &pc_tk, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
        }
    }

    fn dispatchMoeGusMb(eng: *VkQwen4Engine, n_tiles: usize, n_c1: usize, use_miss_buf: bool, barrier_after: bool) void {
        if (n_tiles == 0) return;
        const vk = eng.vk;
        const gx: u32 = (eng.MI + 3) / 4;
        if (eng.moe_gus_split) {
            const s_p1 = if (use_miss_buf) eng.s_moe_gus_p1_miss_d4 else eng.s_moe_gus_p1_d4;
            const s_p24 = if (use_miss_buf) eng.s_moe_gus_p24_miss_d4 else eng.s_moe_gus_p24_d4;
            if (n_c1 > 0) {
                const pc1: PcMoeGusMbSplit = .{ .n_tiles = @intCast(n_c1), .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots, .tile_off = 0 };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P1, s_p1, &pc1, @sizeOf(PcMoeGusMbSplit), gx, @intCast(n_c1), 1);
            }
            const n_c24 = n_tiles - n_c1;
            if (n_c24 > 0) {
                const pc24: PcMoeGusMbSplit = .{ .n_tiles = @intCast(n_c24), .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots, .tile_off = @intCast(n_c1) };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB_P24, s_p24, &pc24, @sizeOf(PcMoeGusMbSplit), gx, @intCast(n_c24), 1);
            }
            if (barrier_after) c.tf_vk_l0_barrier(vk);
        } else {
            const s_gus = if (use_miss_buf) eng.s_moe_gus_miss_d4 else eng.s_moe_gus_d4;
            const pc_gus: PcMoeGusMb = .{ .n_tiles = @intCast(n_tiles), .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            if (barrier_after) {
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, s_gus, &pc_gus, @sizeOf(PcMoeGusMb), gx, @intCast(n_tiles), 1);
            } else {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, s_gus, &pc_gus, @sizeOf(PcMoeGusMb), gx, @intCast(n_tiles), 1);
            }
        }
    }

    fn dispatchMoeDownMb(eng: *VkQwen4Engine, n_tiles: usize, n_c1: usize, use_miss_buf: bool, barrier_after: bool) void {
        if (n_tiles == 0) return;
        const vk = eng.vk;
        const gx: u32 = (eng.D + 3) / 4;
        if (eng.moe_down_split != 0) {
            if (n_c1 > 0) {
                if (eng.moe_down_split == 2) {
                    const s_old = if (use_miss_buf) eng.s_moe_down_miss_d4 else eng.s_moe_down_d4;
                    const pc1: PcMoeDownMb = .{ .n_tiles = @intCast(n_c1), .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_DOWN_MB, s_old, &pc1, @sizeOf(PcMoeDownMb), gx, @intCast(n_c1), 1);
                } else {
                    const s_p1 = if (use_miss_buf) eng.s_moe_down_p1_miss_d4 else eng.s_moe_down_p1_d4;
                    const pc1: PcMoeDownMbSplit = .{ .n_tiles = @intCast(n_c1), .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots, .tile_off = 0 };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_DOWN_MB_P1, s_p1, &pc1, @sizeOf(PcMoeDownMbSplit), gx, @intCast(n_c1), 1);
                }
            }
            const n_c24 = n_tiles - n_c1;
            if (n_c24 > 0) {
                const s_p24 = if (use_miss_buf) eng.s_moe_down_p24_miss_d4 else eng.s_moe_down_p24_d4;
                const pc24: PcMoeDownMbSplit = .{ .n_tiles = @intCast(n_c24), .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots, .tile_off = @intCast(n_c1) };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_DOWN_MB_P24, s_p24, &pc24, @sizeOf(PcMoeDownMbSplit), gx, @intCast(n_c24), 1);
            }
            if (barrier_after) c.tf_vk_l0_barrier(vk);
        } else {
            const s_dn = if (use_miss_buf) eng.s_moe_down_miss_d4 else eng.s_moe_down_d4;
            const pc_md: PcMoeDownMb = .{ .n_tiles = @intCast(n_tiles), .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            if (barrier_after) {
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, s_dn, &pc_md, @sizeOf(PcMoeDownMb), gx, @intCast(n_tiles), 1);
            } else {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_DOWN_MB, s_dn, &pc_md, @sizeOf(PcMoeDownMb), gx, @intCast(n_tiles), 1);
            }
        }
    }

    fn recordMoeMb(eng: *VkQwen4Engine, ls: LayerSets, n_tiles: usize, n_c1: usize, n_tok: u32) void {
        const vk = eng.vk;
        const y_grp: u32 = (n_tok + 3) / 4;
        eng.dispatchMoeGusMb(n_tiles, n_c1, false, false);
        const pc_sg: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_d4, &pc_sg, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, y_grp, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchMoeDownMb(n_tiles, n_c1, false, false);
        const pc_sd: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
        eng.dispatchGemvMb(ls.s_sh_down_d4, &pc_sd, eng.D, y_grp, false);
        c.tf_vk_l0_barrier(vk);
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
    }

    fn recordMoeMbHitsAndShared(eng: *VkQwen4Engine, ls: LayerSets, n_hits: usize, n_hits_c1: usize, n_tok: u32) void {
        const vk = eng.vk;
        const y_grp: u32 = (n_tok + 3) / 4;
        eng.dispatchMoeGusMb(n_hits, n_hits_c1, false, false);
        const pc_sg: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_d4, &pc_sg, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, y_grp, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchMoeDownMb(n_hits, n_hits_c1, false, false);
        const pc_sd: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
        eng.dispatchGemvMb(ls.s_sh_down_d4, &pc_sd, eng.D, y_grp, false);
    }

    fn recordMoeMbMissesAndCombine(eng: *VkQwen4Engine, n_misses: usize, n_misses_c1: usize, n_tok: u32, use_miss_buf: bool) void {
        const vk = eng.vk;
        if (n_misses > 0) {
            eng.dispatchMoeGusMb(n_misses, n_misses_c1, use_miss_buf, true);
            eng.dispatchMoeDownMb(n_misses, n_misses_c1, use_miss_buf, true);
        } else if (use_miss_buf) {
            c.tf_vk_l0_barrier(vk);
        }
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
    }

    pub fn stepMulti(eng: *VkQwen4Engine, toks: []const u32, want_logits: bool) !struct { ids: [4]u32, n_acc: u32 } {
        const n_tok: usize = toks.len;
        if (n_tok < 2 or n_tok > 4) return error.InvalidSteps;
        if (eng.pos + n_tok > eng.MAX_CTX) return error.ContextOverflow;
        const do_dprof = want_logits and (std.c.getenv("TF_VK_DECODE_PROFILE") != null);
        const t_step0: u64 = if (do_dprof) nowNs() else 0;

        var saved_ple_tails: [4][2]u32 = undefined;
        const d_bytes: u32 = eng.D * 2;
        if (eng.fast_decode_ple) {
            var n_pj: usize = 0;
            for (0..n_tok) |t| {
                eng.ec.ple_jobs[n_pj] = .{
                    .fd = eng.emb_loc.fd,
                    .use_odirect = eng.emb_loc.use_odirect,
                    .is_raw = true,
                    .off = eng.emb_loc.base + @as(u64, toks[t]) * d_bytes,
                    .len = d_bytes,
                    .dst = eng.b_h.ptr + t * eng.W * 2,
                };
                n_pj += 1;
            }
            if (eng.mc.ple[1]) {
                const head_w = eng.mc.ple_dim / 16;
                const first_rows = eng.ple_locs[0].rows;
                for (0..n_tok) |t| {
                    var ple_ids: [16]usize = undefined;
                    try eng.ple_policy.step(&eng.ple_tail_toks, toks[t], &ple_ids);
                    saved_ple_tails[t] = eng.ple_tail_toks;
                    const ple_dst = eng.b_ple_emb.asU16()[t * eng.mc.ple_dim ..][0..eng.mc.ple_dim];
                    for (ple_ids, 0..) |pid, j| {
                        var sh = pid / first_rows;
                        var rid = pid - sh * first_rows;
                        while (sh < eng.n_ple_shards and rid >= eng.ple_locs[sh].rows) {
                            rid -= eng.ple_locs[sh].rows;
                            sh += 1;
                        }
                        if (sh >= eng.n_ple_shards) return error.TokenOutOfRange;
                        const loc = eng.ple_locs[sh];
                        eng.ec.ple_jobs[n_pj] = .{
                            .fd = loc.fd,
                            .use_odirect = loc.use_odirect,
                            .is_raw = false,
                            .off = loc.base + @as(u64, rid) * head_w,
                            .len = @intCast(head_w),
                            .dst = @ptrCast(&ple_dst[j * head_w]),
                        };
                        n_pj += 1;
                    }
                }
            }
            try eng.ec.runPleJobs(n_pj);
            for (0..n_tok) |t| {
                const raw_s = eng.b_h.ptr[t * eng.W * 2 ..][0..d_bytes];
                for (1..eng.S) |s_idx| {
                    @memcpy(eng.b_h.ptr[t * eng.W * 2 + s_idx * d_bytes ..][0..d_bytes], raw_s);
                }
            }
        } else {
            var emb_tmp: [4096]u8 = undefined;
            for (0..n_tok) |t| {
                const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, toks[t]) * d_bytes, d_bytes, emb_tmp[0..d_bytes]);
                for (0..eng.S) |s_idx| {
                    @memcpy(eng.b_h.ptr[t * eng.W * 2 + s_idx * d_bytes ..][0..d_bytes], raw);
                }
            }
            if (eng.mc.ple[1]) {
                const head_w = eng.mc.ple_dim / 16;
                for (0..n_tok) |t| {
                    var ple_ids: [16]usize = undefined;
                    try eng.ple_policy.step(&eng.ple_tail_toks, toks[t], &ple_ids);
                    saved_ple_tails[t] = eng.ple_tail_toks;
                    const ple_dst = eng.b_ple_emb.asU16()[t * eng.mc.ple_dim ..][0..eng.mc.ple_dim];
                    for (ple_ids, 0..) |pid, j| {
                        try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_weight_scale);
                    }
                }
            }
        }
        const t_emb_ple: u64 = if (do_dprof) nowNs() else 0;

        const n_tok_u32: u32 = @intCast(n_tok);
        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFrontMb(eng.layers[0], n_tok_u32);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        const t_front0: u64 = if (do_dprof) nowNs() else 0;

        var demand_ns: u64 = 0;
        var rec_ns: u64 = 0;
        var pf_ns: u64 = 0;
        var wait_ns: u64 = 0;
        var l39_ns: u64 = 0;
        const hits_before = eng.ec.hits;
        const misses_before = eng.ec.misses;
        const pf_rdy_before = eng.ec.pf_stat_ready;
        const pf_inf_before = eng.ec.pf_stat_inflight;
        const pf_can_before = eng.ec.pf_stat_cancelled;
        const pf_join_before = eng.ec.pf_stat_join_ns;

        const picks_u32 = eng.b_picks.asU32();
        const pf_picks_u32 = eng.b_pf_picks.asU32();
        const tiles_u32 = eng.b_dec_tiles.asU32();
        const pairs_u32 = eng.b_dec_pairs.asU32();
        var saved_pf: [4][8]u32 = undefined;
        var tile_hist: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            const do_pf_l = (eng.pf_max > 0 and L + 1 < eng.mc.layers);
            if (do_pf_l) {
                for (0..n_tok) |t| {
                    @memcpy(saved_pf[t][0..eng.TK], pf_picks_u32[t * (PICKS_STRIDE_B / 4) ..][0..eng.TK]);
                }
            }
            const t_d0: u64 = if (do_dprof) nowNs() else 0;
            const sp = eng.ec.prepareUnionMbSplit(L, picks_u32, n_tok, eng.TK, tiles_u32, pairs_u32);
            if (do_dprof) {
                for (0..4) |ci| tile_hist[ci] += sp.cnt_hist[ci];
            }
            var t_d1: u64 = t_d0;
            if (sp.n_misses == 0) {
                t_d1 = if (do_dprof) nowNs() else 0;
                if (do_dprof) demand_ns += t_d1 - t_d0;
                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                eng.recordMoeMb(ls, sp.n_hits, sp.n_hits_c1, n_tok_u32);
            } else if (eng.batch_submit) {
                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                eng.recordMoeMbHitsAndShared(ls, sp.n_hits, sp.n_hits_c1, n_tok_u32);
                if (c.tf_vk_l0_submit_nowait(eng.vk) != 0) return error.VkSubmitFailed;
                if (eng.ec.pf_active) eng.ec.finishPrefetch(&eng.r) catch |err| {
                    c.tf_vk_l0_wait_idle(eng.vk);
                    return err;
                };
                eng.ec.runJobs(&eng.r, sp.n_jobs) catch |err| {
                    c.tf_vk_l0_wait_idle(eng.vk);
                    return err;
                };
                const miss_u32 = eng.b_miss_tiles.asU32();
                for (0..sp.n_misses) |m| {
                    miss_u32[m * 4 + 0] = sp.miss_tiles[m][0];
                    miss_u32[m * 4 + 1] = sp.miss_tiles[m][1];
                    miss_u32[m * 4 + 2] = sp.miss_tiles[m][2];
                    miss_u32[m * 4 + 3] = sp.miss_tiles[m][3];
                }
                t_d1 = if (do_dprof) nowNs() else 0;
                if (do_dprof) demand_ns += t_d1 - t_d0;
                if (c.tf_vk_l0_begin_aux(eng.vk) != 0) {
                    c.tf_vk_l0_wait_idle(eng.vk);
                    return error.VkBeginFailed;
                }
                eng.recordMoeMbMissesAndCombine(sp.n_misses, sp.n_misses_c1, n_tok_u32, true);
            } else {
                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                eng.recordMoeMbHitsAndShared(ls, sp.n_hits, sp.n_hits_c1, n_tok_u32);
                if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                if (eng.ec.pf_active) try eng.ec.finishPrefetch(&eng.r);
                try eng.ec.runJobs(&eng.r, sp.n_jobs);
                if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
                for (0..sp.n_misses) |m| {
                    tiles_u32[m * 4 + 0] = sp.miss_tiles[m][0];
                    tiles_u32[m * 4 + 1] = sp.miss_tiles[m][1];
                    tiles_u32[m * 4 + 2] = sp.miss_tiles[m][2];
                    tiles_u32[m * 4 + 3] = sp.miss_tiles[m][3];
                }
                t_d1 = if (do_dprof) nowNs() else 0;
                if (do_dprof) demand_ns += t_d1 - t_d0;
                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                eng.recordMoeMbMissesAndCombine(sp.n_misses, sp.n_misses_c1, n_tok_u32, false);
            }

            if (L + 1 < eng.mc.layers) {
                eng.recordFrontMb(eng.layers[L + 1], n_tok_u32);
            } else if (want_logits) {
                const y_grp: u32 = (n_tok_u32 + 3) / 4;
                const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_M2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), eng.S, n_tok_u32, 1);
                const pc_fd: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok_u32 };
                eng.dispatchGemvMb(eng.s_final_down_d4, &pc_fd, eng.LR, y_grp, true);
                const pc_fu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok_u32 };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, eng.s_final_up_d4, &pc_fu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, y_grp, 1);
                if (eng.head1b_mode == 1) {
                    eng.dispatchHead1b(n_tok_u32);
                } else {
                    const pc_lm: PcQ4SnMb = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB, .n_tok = n_tok_u32 };
                    eng.s_lm_head_d4.dispatch(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, pc_lm, y_grp);
                    const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                    for (0..n_tok) |t| {
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_d4[t], &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                    }
                    c.tf_vk_l0_barrier(eng.vk);
                    for (0..n_tok) |t| {
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_d4[t], &pc_am, 0, 1, 1, 1);
                    }
                }
            }
            const t_r1: u64 = if (do_dprof) nowNs() else 0;
            if (do_dprof) rec_ns += t_r1 - t_d1;
            if (do_pf_l) {
                if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                if (eng.async_pf) {
                    eng.ec.beginPrefetchNextMb(&eng.r, L + 1, &saved_pf, n_tok, eng.TK, eng.pf_max);
                } else {
                    eng.ec.prefetchNextMb(&eng.r, L + 1, &saved_pf, n_tok, eng.TK, eng.pf_max);
                }
                const t_p1: u64 = if (do_dprof) nowNs() else 0;
                if (do_dprof) pf_ns += t_p1 - t_r1;
                if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
                if (do_dprof) wait_ns += nowNs() - t_p1;
            } else {
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
                if (do_dprof) {
                    const dt = nowNs() - t_r1;
                    wait_ns += dt;
                    if (L + 1 == eng.mc.layers) l39_ns = dt;
                }
            }
        }
        if (eng.ec.pf_active) try eng.ec.finishPrefetch(&eng.r);
        if (do_dprof) {
            std.debug.print("VK_TILE_HIST pos={d} m={d} c1={d} c2={d} c3={d} c4={d}\n", .{
                eng.pos, n_tok, tile_hist[0], tile_hist[1], tile_hist[2], tile_hist[3],
            });
            const total_us = (nowNs() - t_step0) / 1000;
            if (eng.async_pf) {
                std.debug.print("VK_DECODE_PROF pos={d} m={d} total={d}us emb_ple={d}us f0={d}us demand={d}us rec={d}us pf={d}us wait={d}us l39={d}us hits={d} misses={d} pf_rdy={d} pf_inf={d} pf_can={d} pf_join={d}us\n", .{
                    eng.pos,
                    n_tok,
                    total_us,
                    (t_emb_ple - t_step0) / 1000,
                    (t_front0 - t_emb_ple) / 1000,
                    demand_ns / 1000,
                    rec_ns / 1000,
                    pf_ns / 1000,
                    wait_ns / 1000,
                    l39_ns / 1000,
                    eng.ec.hits - hits_before,
                    eng.ec.misses - misses_before,
                    eng.ec.pf_stat_ready - pf_rdy_before,
                    eng.ec.pf_stat_inflight - pf_inf_before,
                    eng.ec.pf_stat_cancelled - pf_can_before,
                    (eng.ec.pf_stat_join_ns - pf_join_before) / 1000,
                });
            } else {
                std.debug.print("VK_DECODE_PROF pos={d} m={d} total={d}us emb_ple={d}us f0={d}us demand={d}us rec={d}us pf={d}us wait={d}us l39={d}us hits={d} misses={d}\n", .{
                    eng.pos,
                    n_tok,
                    total_us,
                    (t_emb_ple - t_step0) / 1000,
                    (t_front0 - t_emb_ple) / 1000,
                    demand_ns / 1000,
                    rec_ns / 1000,
                    pf_ns / 1000,
                    wait_ns / 1000,
                    l39_ns / 1000,
                    eng.ec.hits - hits_before,
                    eng.ec.misses - misses_before,
                });
            }
        }

        const am_all = eng.b_am_out.asU32();
        var ids: [4]u32 = .{ 0, 0, 0, 0 };
        if (want_logits) {
            for (0..n_tok) |t| {
                const am_t = am_all[t * (256 / 4) ..];
                if (am_t[1] != 0) return error.NonfiniteLogit;
                ids[t] = am_t[0];
            }
        }

        // Verify drafts sequentially: toks[1] == ids[0], toks[2] == ids[1], ...
        var n_acc: u32 = 0;
        for (0..n_tok - 1) |k| {
            if (toks[k + 1] == ids[k]) {
                n_acc += 1;
            } else {
                break;
            }
        }
        const n_committed: usize = 1 + @as(usize, n_acc);
        for (0..n_committed) |k| {
            if (eng.pos < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos] = toks[k];
                eng.stepped_len = eng.pos + 1;
            }
            eng.pos += 1;
        }
        // Advance 4-bank ring buffer directly to S_{1 + n_acc} (ZERO rollback replay!)
        eng.cur_bank = (eng.cur_bank + @as(u32, @intCast(n_committed))) & 3;
        if (eng.mc.ple[1]) {
            eng.ple_tail_toks = saved_ple_tails[n_acc];
        }
        eng.mtp_accepted += n_acc;
        eng.mtp_rejected += @as(u32, @intCast(n_tok - 1)) - n_acc;
        return .{ .ids = ids, .n_acc = n_acc };
    }

    fn copyBytes(eng: *VkQwen4Engine, set: i32, src_off: usize, dst_off: usize, bytes: usize) void {
        const pc: PcCopy = .{ .src_off = @intCast(src_off / 4), .dst_off = @intCast(dst_off / 4), .n = @intCast(bytes / 4) };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_COPY_U32, set, &pc, @sizeOf(PcCopy), (pc.n + 255) / 256, 1, 1);
    }

    pub fn prefillChunkTokens(eng: *VkQwen4Engine) u32 {
        return if (eng.ck) |k| k.max_tok else 0;
    }

    /// Layer-major prefill of `toks` (no logits). Leaves the engine exactly where the token-major loop
    /// would: same KV / GDN / PLE state, pos, cur_bank and stepped ids; with the draft head loaded it also
    /// runs the same mtpAbsorb calls (stream 0 with the pair's second token, stream 1 with the token after
    /// the pair, `mtp_next` for the last pair). Every unit (pair with the draft head, token without) runs
    /// the identical decode kernels with identical inputs, so results are bit-identical to stepPair/step;
    /// only the expert reads change: per layer, the union of the chunk's picks is loaded once.
    /// toks.len must be a multiple of the unit size and <= prefillChunkTokens().
    pub fn prefillChunk(eng: *VkQwen4Engine, toks: []const u32, mtp_next: u32) !void {
        eng.normalizeBankFor2Bank();
        const ck: *ChunkPrefill = if (eng.ck) |*k| k else return error.PrefillChunkOff;
        if (toks.len == 0) return;
        const ut: usize = ck.unit_tok;
        if (toks.len % ut != 0 or toks.len > ck.max_tok) return error.BadPrefillChunk;
        if (eng.pos + toks.len >= eng.MAX_CTX) return error.ContextOverflow;
        const n_units = toks.len / ut;
        const pos0 = eng.pos;
        const bank0 = eng.cur_bank;
        const D2: usize = @as(usize, eng.D) * 2;
        const W2: usize = @as(usize, eng.W) * 2;
        const ple_dim: usize = eng.mc.ple_dim;

        const do_prof = (std.c.getenv("TF_VK_PROFILE") != null);
        const t_ple0: u64 = if (do_prof) nowNs() else 0;
        var t_ple_io_ns: u64 = 0;

        // Host side: compute sequential PLE n-gram IDs first, then load all embeddings + PLE rows in parallel.
        const n_tok_all: usize = toks.len;
        const max_ple_shards = 256;
        const want_ple_odirect: bool = blk: {
            if (std.c.getenv("TF_VK_PLE_ODIRECT")) |v| {
                const s = std.mem.span(v);
                if (s.len > 0 and s[0] == '0') break :blk false;
                if (s.len > 0 and s[0] == '1') break :blk true;
            }
            break :blk true;
        };
        const ple_threads_req: usize = blk: {
            if (std.c.getenv("TF_VK_PLE_THREADS")) |v| {
                const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16;
                break :blk @max(@as(usize, 1), @min(@as(usize, 16), n));
            }
            break :blk if (want_ple_odirect) 16 else 1;
        };
        const ShardLoc = struct { fd: std.c.fd_t = -1, dir_fd: std.c.fd_t = -1, use_odirect: bool = false, base: u64 = 0, rows: usize = 0 };
        var emb_loc: ShardLoc = .{};
        var ple_locs: [max_ple_shards]ShardLoc = @splat(.{});
        var n_ple_shards: usize = 0;
        var ple_uniq_dbg: usize = 0;
        var ple_nth_dbg: usize = 0;
        var can_fast_pread = true;
        if (can_fast_pread) {
            const files = eng.r.checkpoint.files.items;
            for (files, 0..) |*f, fi| {
                if (f.names.get("model.language_model.embed_tokens.weight")) |ew| {
                    const use_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                    const dfd = if (use_od) eng.ec.dir_fds[fi] else f.file.handle;
                    emb_loc = .{ .fd = f.file.handle, .dir_fd = dfd, .use_odirect = use_od, .base = f.data + ew.begin, .rows = 0 };
                    break;
                }
            }
            if (emb_loc.fd < 0) can_fast_pread = false;
            if (can_fast_pread and eng.mc.ple[1]) {
                var nb_ple: [200]u8 = undefined;
                for (0..max_ple_shards) |si| {
                    const wn = std.fmt.bufPrint(&nb_ple, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}) catch break;
                    const t_hdr = eng.r.header.get(wn) orelse break;
                    var found_fd: std.c.fd_t = -1;
                    var found_dfd: std.c.fd_t = -1;
                    var found_od: bool = false;
                    var found_base: u64 = 0;
                    for (files, 0..) |*f, fi| {
                        if (f.names.get(wn)) |ew| {
                            found_fd = f.file.handle;
                            found_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                            found_dfd = if (found_od) eng.ec.dir_fds[fi] else f.file.handle;
                            found_base = f.data + ew.begin;
                            break;
                        }
                    }
                    if (found_fd < 0) {
                        can_fast_pread = false;
                        break;
                    }
                    ple_locs[si] = .{ .fd = found_fd, .dir_fd = found_dfd, .use_odirect = found_od, .base = found_base, .rows = t_hdr.shape[0] };
                    n_ple_shards += 1;
                }
                if (n_ple_shards == 0) can_fast_pread = false;
            }
        }

        if (can_fast_pread) {
            const has_mtp_stage = (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0);

            // 1. Embeddings: sort unique token IDs? Even simpler, read each tok once and reuse for mtp_emb[ti - 1].
            const EmbReq = struct { tok: u32, ti: u16, is_mtp_tail: bool };
            var emb_reqs: [1025]EmbReq = undefined;
            var n_emb_reqs: usize = 0;
            for (0..n_tok_all) |ti| {
                emb_reqs[n_emb_reqs] = .{ .tok = toks[ti], .ti = @intCast(ti), .is_mtp_tail = false };
                n_emb_reqs += 1;
            }
            if (has_mtp_stage) {
                emb_reqs[n_emb_reqs] = .{ .tok = mtp_next, .ti = @intCast(n_tok_all - 1), .is_mtp_tail = true };
                n_emb_reqs += 1;
            }
            std.mem.sortUnstable(EmbReq, emb_reqs[0..n_emb_reqs], {}, struct {
                fn lt(_: void, a: EmbReq, b: EmbReq) bool {
                    return a.tok < b.tok;
                }
            }.lt);
            var emb: [4096]u8 = undefined;
            var last_tok: u32 = 0xFFFF_FFFF;
            for (emb_reqs[0..n_emb_reqs]) |er| {
                if (er.tok != last_tok) {
                    const tio0: u64 = if (do_prof) nowNs() else 0;
                    if (!preadAll(emb_loc.fd, emb[0..D2], emb_loc.base + @as(u64, er.tok) * D2)) return error.ShortRead;
                    if (do_prof) t_ple_io_ns += nowNs() - tio0;
                    last_tok = er.tok;
                }
                if (er.is_mtp_tail) {
                    @memcpy(ck.b_mtp_emb_ck.ptr[@as(usize, er.ti) * D2 ..][0..D2], emb[0..D2]);
                } else {
                    const ti: usize = er.ti;
                    const u = ti / ut;
                    const j = ti % ut;
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], emb[0..D2]);
                    if (has_mtp_stage and ti > 0) {
                        @memcpy(ck.b_mtp_emb_ck.ptr[(ti - 1) * D2 ..][0..D2], emb[0..D2]);
                    }
                }
            }

            // 2. PLE n-gram rows: compute sequential IDs, deduplicate + sort by pid, and load via
            // O_DIRECT + multi-thread QD=8 (bypasses Android /sdcard FUSE page-cache lock) with a
            // 512-byte FP8->BF16 LUT (100% bit-exact).
            if (eng.mc.ple[1]) {
                const PleReq = struct { pid: usize, ti: u16, jj: u8 };
                const ple_reqs = try eng.a.alloc(PleReq, n_tok_all * 16);
                defer eng.a.free(ple_reqs);
                var n_ple_reqs: usize = 0;
                for (0..n_tok_all) |ti| {
                    var ple_ids: [16]usize = undefined;
                    try eng.ple_policy.step(&eng.ple_tail_toks, toks[ti], &ple_ids);
                    for (ple_ids, 0..) |pid, jj| {
                        ple_reqs[n_ple_reqs] = .{ .pid = pid, .ti = @intCast(ti), .jj = @intCast(jj) };
                        n_ple_reqs += 1;
                    }
                }
                std.mem.sortUnstable(PleReq, ple_reqs[0..n_ple_reqs], {}, struct {
                    fn lt(_: void, a: PleReq, b: PleReq) bool {
                        return a.pid < b.pid;
                    }
                }.lt);
                const uniq_off = try eng.a.alloc(u16, n_ple_reqs + 1);
                defer eng.a.free(uniq_off);
                var n_uniq: usize = 0;
                for (0..n_ple_reqs) |i| {
                    if (i == 0 or ple_reqs[i].pid != ple_reqs[i - 1].pid) {
                        uniq_off[n_uniq] = @intCast(i);
                        n_uniq += 1;
                    }
                }
                uniq_off[n_uniq] = @intCast(n_ple_reqs);

                var ple_lut: [256]u16 = undefined;
                for (0..256) |b| {
                    ple_lut[b] = roundBf16(fp8E4M3(@intCast(b)) * eng.ple_weight_scale);
                }
                const head_w = ple_dim / 16;
                const rows0 = ple_locs[0].rows;

                const PleCtx = struct {
                    ple_reqs: []const PleReq,
                    uniq_off: []const u16,
                    ple_locs: []const ShardLoc,
                    ple_lut: *const [256]u16,
                    b_ple_ptr: [*]u8,
                    ple_bytes: usize,
                    ple_dim: usize,
                    head_w: usize,
                    rows0: usize,
                    ut: usize,
                    do_prof: bool,
                    io_ns: std.atomic.Value(u64),
                    err_flag: std.atomic.Value(u32),

                    fn run(self: *@This(), lo: usize, hi: usize) void {
                        var conv_row: [512]u16 = undefined;
                        var page_buf: [8192]u8 align(4096) = undefined;
                        var page_fd: std.c.fd_t = -1;
                        var page_off: u64 = std.math.maxInt(u64);
                        var page_valid: usize = 0;
                        var tmp_raw: [512]u8 = undefined;
                        for (lo..hi) |ui| {
                            const r0: usize = self.uniq_off[ui];
                            const r1: usize = self.uniq_off[ui + 1];
                            const pid = self.ple_reqs[r0].pid;
                            var shard = pid / self.rows0;
                            var row = pid - shard * self.rows0;
                            while (shard < self.ple_locs.len and row >= self.ple_locs[shard].rows) {
                                row -= self.ple_locs[shard].rows;
                                shard += 1;
                            }
                            if (shard >= self.ple_locs.len) {
                                self.err_flag.store(1, .release);
                                return;
                            }
                            const sloc = self.ple_locs[shard];
                            const byte_off: u64 = sloc.base + @as(u64, row) * self.head_w;
                            const pg_off: u64 = byte_off & ~@as(u64, 4095);
                            const in_pg: usize = @intCast(byte_off - pg_off);
                            const need_len: usize = if (in_pg + self.head_w <= 4096) 4096 else 8192;
                            const rfd = if (sloc.use_odirect) sloc.dir_fd else sloc.fd;
                            var raw_slice: []const u8 = undefined;
                            if (rfd == page_fd and pg_off == page_off and need_len <= page_valid) {
                                raw_slice = page_buf[in_pg..][0..self.head_w];
                            } else if (rfd == page_fd and page_valid == 8192 and pg_off == page_off + 4096 and need_len == 4096) {
                                raw_slice = page_buf[4096 + in_pg ..][0..self.head_w];
                            } else {
                                const tio0: u64 = if (self.do_prof) nowNs() else 0;
                                if (preadAll(rfd, page_buf[0..need_len], pg_off)) {
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    page_fd = rfd;
                                    page_off = pg_off;
                                    page_valid = need_len;
                                    raw_slice = page_buf[in_pg..][0..self.head_w];
                                } else {
                                    if (!preadAll(sloc.fd, tmp_raw[0..self.head_w], byte_off)) {
                                        self.err_flag.store(2, .release);
                                        return;
                                    }
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    raw_slice = tmp_raw[0..self.head_w];
                                }
                            }
                            for (0..self.head_w) |k| {
                                conv_row[k] = self.ple_lut[raw_slice[k]];
                            }
                            for (self.ple_reqs[r0..r1]) |pr| {
                                const ti: usize = pr.ti;
                                const u = ti / self.ut;
                                const j = ti % self.ut;
                                const pbytes: []align(2) u8 = @alignCast(self.b_ple_ptr[u * self.ple_bytes + j * self.ple_dim * 2 ..][0 .. self.ple_dim * 2]);
                                const pd = std.mem.bytesAsSlice(u16, pbytes);
                                @memcpy(pd[@as(usize, pr.jj) * self.head_w ..][0..self.head_w], conv_row[0..self.head_w]);
                            }
                        }
                    }
                };

                var pctx: PleCtx = .{
                    .ple_reqs = ple_reqs[0..n_ple_reqs],
                    .uniq_off = uniq_off[0 .. n_uniq + 1],
                    .ple_locs = ple_locs[0..n_ple_shards],
                    .ple_lut = &ple_lut,
                    .b_ple_ptr = ck.b_ple.ptr,
                    .ple_bytes = ck.ple_bytes,
                    .ple_dim = ple_dim,
                    .head_w = head_w,
                    .rows0 = rows0,
                    .ut = ut,
                    .do_prof = do_prof,
                    .io_ns = std.atomic.Value(u64).init(0),
                    .err_flag = std.atomic.Value(u32).init(0),
                };
                const n_th: usize = if (n_uniq >= 32) @min(ple_threads_req, n_uniq) else 1;
                ple_uniq_dbg = n_uniq;
                ple_nth_dbg = n_th;
                if (n_th <= 1) {
                    pctx.run(0, n_uniq);
                } else {
                    var threads: [16]?std.Thread = @splat(null);
                    for (1..n_th) |t| {
                        const lo = (t * n_uniq) / n_th;
                        const hi = ((t + 1) * n_uniq) / n_th;
                        threads[t] = std.Thread.spawn(.{}, PleCtx.run, .{ &pctx, lo, hi }) catch null;
                        if (threads[t] == null) pctx.run(lo, hi);
                    }
                    pctx.run(0, n_uniq / n_th);
                    for (1..n_th) |t| {
                        if (threads[t]) |th| th.join();
                    }
                }
                const ef = pctx.err_flag.load(.acquire);
                if (ef == 1) return error.TokenOutOfRange;
                if (ef == 2) return error.ShortRead;
                if (do_prof) t_ple_io_ns += pctx.io_ns.load(.monotonic);
            }
        } else {
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const ti = u * ut + j;
                    const tok = toks[ti];
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    var emb: [4096]u8 = undefined;
                    const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * D2, D2, emb[0..D2]);
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], raw);
                    if (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0) {
                        const next_t = if (ti + 1 < toks.len) toks[ti + 1] else mtp_next;
                        const mdst = ck.b_mtp_emb_ck.ptr[ti * D2 ..][0..D2];
                        const mraw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, next_t) * D2, D2, mdst);
                        if (mraw.ptr != mdst.ptr) @memcpy(mdst, mraw);
                    }
                    if (eng.mc.ple[1]) {
                        var ple_ids: [16]usize = undefined;
                        try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
                        const head_w = ple_dim / ple_ids.len;
                        const pbytes: []align(2) u8 = @alignCast(ck.b_ple.ptr[u * ck.ple_bytes + j * ple_dim * 2 ..][0 .. ple_dim * 2]);
                        const pd = std.mem.bytesAsSlice(u16, pbytes);
                        for (ple_ids, 0..) |pid, jj| {
                            try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, pd[jj * head_w ..][0..head_w], eng.ple_weight_scale);
                        }
                    }
                }
            }
        }
        const t_ple_ns: u64 = if (do_prof) nowNs() - t_ple0 else 0;

        const saved_pf = eng.pf_max;
        eng.pf_max = 0; // no next-layer prefetch inside a chunk (it only warms the cache)
        defer eng.pf_max = saved_pf;
        const vk = eng.vk;
        const tk: usize = eng.TK;
        const picks_tok_stride: usize = if (ut == 2) PICKS_STRIDE_B else 0;

        var t_a1_ns: u64 = 0;
        var t_a2_ns: u64 = 0;
        var t_a3_ns: u64 = 0;
        var t_a4_ns: u64 = 0;
        var t_a5_ns: u64 = 0;
        var t_b_ns: u64 = 0;
        var t_b_load_ns: u64 = 0;
        var t_b_gpu_wait_ns: u64 = 0;
        var t_c_ns: u64 = 0;
        var t_c_routed_ns: u64 = 0;

        var use_hmx_chunk: bool = eng.hmx_prefill and ck.hmx_on and ut == 2 and n_units >= 8;
        var L: usize = 0;
        layer_loop: while (L < eng.mc.layers) {
            eng.setBackground(VkQwen4Engine.bg_want.load(.acquire));
            const ls = eng.layers[L];
            const tp0: u64 = if (do_prof) nowNs() else 0;

            // Phase A: attention / GDN half of layer L for every unit, in order (the recurrent state, the
            // KV cache and the conv banks advance unit by unit), then snapshot what the MLP half reads.
            if (use_hmx_chunk) {
                const n_tok: u32 = @intCast(n_units * 2);
                // A1 (GPU): PLE + Attn HC mix -> b_hmx_mixed[n_tok, D]
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm_mb, &pc_an, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_attn_down_mb, &pc_ad, @sizeOf(PcQ4SnMb), (eng.LR + 15) / 16, (n_tok + 3) / 4, 1);
                    const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj_mb, &pc_ai, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_attn_up_mb, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                } else {
                    for (0..n_units) |u| {
                        eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                        if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                        c.tf_vk_l0_barrier(vk);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.has_ple) {
                            const pc_pk: PcQ8M2 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8M2), (eng.W + 15) / 16, 1, 1);
                            const pc_pv: PcQ8M2 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8M2), (eng.D + 15) / 16, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
                        }
                        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), (eng.LR + 3) / 4, 1, 1);
                        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, u * ck.snap_stride, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_out, 0, u * ck.sz_inj, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_mixed_out, 0, u * ck.sz_mixed, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                const tp1: u64 = if (do_prof) nowNs() else 0;
                t_a1_ns += tp1 - tp0;

                // A2 (Hexagon v81 HMX) + A3 (Adreno GPU): pipeline in 128-token stripes so CDSP A2(s+1)
                // runs concurrently with GPU A3(s) (100% bit-exact, zero extra VRAM).
                const want_a23_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A23_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a23_pipe = want_a23_pipe and n_tok > 128 and ((ls.is_linear and ck.gdn_mb_on) or (!ls.is_linear and ck.qsa_mb_on));
                if (can_a23_pipe) {
                    const gdn_4tok = if (std.c.getenv("TF_VK_GDN_4TOK")) |v| (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') else false;
                    const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA23 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail: bool = blk_tf: {
                        if (!TestFailA23.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') break :blk_tf true;
                            }
                        }
                        break :blk_tf false;
                    };
                    var stripe_bank: u32 = bank0;
                    if (ls.is_linear) {
                        // Launch a/b projections for all n_tok tokens on GPU in parallel with CDSP stripe 0.
                        const ta3_0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 15) / 16, (n_tok + 3) / 4, 1);
                        const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 15) / 16, (n_tok + 3) / 4, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                        if (do_prof) t_a3_ns += nowNs() - ta3_0;
                        gpu_in_flight = true;
                    }
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail and r0 == 128 and gpu_in_flight) {
                            TestFailA23.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a23 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta2_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_mixed.asU16().ptr + @as(usize, r0) * eng.D;
                        var hmx_rc: c_int = 0;
                        if (ls.is_linear) {
                            const c_ptr = ck.b_hmx_gdn_in.asU16().ptr + @as(usize, r0) * eng.PW_STRIDE;
                            hmx_rc = c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_qkv, c_ptr, eng.PW_STRIDE, 0, m, eng.D, eng.CH);
                            if (hmx_rc == 0) hmx_rc = c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_z, c_ptr, eng.PW_STRIDE, eng.CH, m, eng.D, eng.VW);
                        } else {
                            const c_ptr = ck.b_hmx_qsa_in.asU16().ptr + @as(usize, r0) * eng.QSA_PW;
                            hmx_rc = c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_q, c_ptr, eng.QSA_PW, 0, m, eng.D, eng.NQ * 2 * eng.HD);
                            if (hmx_rc == 0) hmx_rc = c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_k, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, m, eng.D, eng.NKV * eng.HD);
                            if (hmx_rc == 0) hmx_rc = c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_v, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, m, eng.D, eng.NKV * eng.HD);
                        }
                        if (hmx_rc != 0) {
                            if (gpu_in_flight) {
                                _ = c.tf_vk_l0_wait(vk);
                                gpu_in_flight = false;
                            }
                            if (L == 0 and r0 == 0 and !ls.has_ple) {
                                std.debug.print("VK_HMX_FALLBACK_GPU chunk_toks={d} rc={d} (running prompt on GPU)\n", .{ n_tok, hmx_rc });
                                use_hmx_chunk = false;
                                eng.pos = pos0;
                                eng.cur_bank = bank0;
                                continue :layer_loop;
                            }
                            return error.HmxGemmFailed;
                        }
                        const ta3_1: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a2_ns += ta3_1 - ta2_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        if (ls.is_linear) {
                            const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, 1, 1);
                            const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @as(u32, @intFromBool(eng.mc.gate == .sigmoid)) | (if (gdn_4tok) @as(u32, 2) else 0), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_MB, ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                            stripe_bank ^= @as(u32, @intCast((m / 2) & 1));
                        } else {
                            const pc_qp_mb: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = pos0 + r0, .n_tok = m, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, m, 1);
                            const pc_qa_mb: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = pos0 + r0, .n_tok = m, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ, (m + 3) / 4, 1);
                        }
                        if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                        gpu_in_flight = true;
                        if (do_prof) t_a3_ns += nowNs() - ta3_1;
                    }
                    const ta3_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                    }
                    if (ls.is_linear) {
                        eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                    }
                    if (do_prof) t_a3_ns += nowNs() - ta3_end0;
                } else {
                // A2 (Hexagon v81 HMX Q4->FP16): batched qkv/z (GDN) or q/k/v (QSA)
                var hmx_rc2: c_int = 0;
                if (ls.is_linear) {
                    hmx_rc2 = c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_qkv, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, 0, n_tok, eng.D, eng.CH);
                    if (hmx_rc2 == 0) hmx_rc2 = c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_z, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, eng.CH, n_tok, eng.D, eng.VW);
                } else {
                    hmx_rc2 = c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_q, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, 0, n_tok, eng.D, eng.NQ * 2 * eng.HD);
                    if (hmx_rc2 == 0) hmx_rc2 = c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_k, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, n_tok, eng.D, eng.NKV * eng.HD);
                    if (hmx_rc2 == 0) hmx_rc2 = c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_v, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, n_tok, eng.D, eng.NKV * eng.HD);
                }
                if (hmx_rc2 != 0) {
                    if (L == 0 and !ls.has_ple) {
                        std.debug.print("VK_HMX_FALLBACK_GPU chunk_toks={d} rc={d} (running prompt on GPU)\n", .{ n_tok, hmx_rc2 });
                        use_hmx_chunk = false;
                        eng.pos = pos0;
                        eng.cur_bank = bank0;
                        continue :layer_loop;
                    }
                    return error.HmxGemmFailed;
                }

                // A3 (GPU): sequential Conv1D + GDN recurrence or QSA prep + attn -> b_hmx_attn_out
                const tp2: u64 = if (do_prof) nowNs() else 0;
                t_a2_ns += tp2 - tp1;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ls.is_linear and ck.gdn_mb_on) {
                    const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 15) / 16, (n_tok + 3) / 4, 1);
                    const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 15) / 16, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, 1, 1);
                    const gdn_4tok = if (std.c.getenv("TF_VK_GDN_4TOK")) |v| (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') else false;
                    const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @as(u32, @intFromBool(eng.mc.gate == .sigmoid)) | (if (gdn_4tok) @as(u32, 2) else 0), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_MB, ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                    eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                    eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                } else if (!ls.is_linear and ck.qsa_mb_on) {
                    const pc_qp_mb: PcQsaPrepMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .rd = eng.RD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .eps = eng.mc.eps,
                        .log2base = eng.log2_theta,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
                    const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                    const pc_qa_mb: PcQsaAttnMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .scale = sc,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ, (n_tok + 3) / 4, 1);
                } else {
                    for (0..n_units) |u| {
                        eng.pos = @intCast(pos0 + u * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.is_linear) {
                            const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                            const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                            eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                            eng.copyBytes(ck.s_hmx_mixed_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                            c.tf_vk_l0_barrier(vk);
                            const pc_b: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_b, &pc_b, @sizeOf(PcQ8M2), (eng.VH + 15) / 16, 1, 1);
                            const pc_a: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_a, &pc_a, @sizeOf(PcQ8M2), (eng.VH + 15) / 16, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                        } else {
                            const qsa_in_b: usize = 2 * @as(usize, eng.QSA_PW) * 2;
                            const qsa_out_b: usize = 2 * @as(usize, eng.NQ * eng.HD) * 2;
                            eng.copyBytes(ck.s_hmx_qsa_in, u * qsa_in_b, 0, qsa_in_b);
                            c.tf_vk_l0_barrier(vk);
                            const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                            const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                            const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_qsa_out, 0, u * qsa_out_b, qsa_out_b);
                        }
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                const tp3: u64 = if (do_prof) nowNs() else 0;
                t_a3_ns += tp3 - tp2;
                }
                const tp3: u64 = if (do_prof) nowNs() else 0;

                // A4 (Hexagon v81 HMX) + A5 (Adreno GPU): pipeline in 128-token stripes so CDSP A4(s+1)
                // runs concurrently with GPU A5(s) (100% bit-exact, zero extra VRAM).
                const out_k: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
                const want_a45_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A45_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a45_pipe = want_a45_pipe and n_tok > 128 and !ls.has_ple and ck.hc_mb_on;
                if (can_a45_pipe) {
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA45 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail_a45: bool = blk_tf2: {
                        if (!TestFailA45.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '2') break :blk_tf2 true;
                            }
                        }
                        break :blk_tf2 false;
                    };
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail_a45 and r0 == 128 and gpu_in_flight) {
                            TestFailA45.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a45 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta4_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_attn_out.asU16().ptr + @as(usize, r0) * out_k;
                        const c_ptr = ck.b_hmx_branch.asU16().ptr + @as(usize, r0) * eng.D;
                        if (c.tf_hmx_gemm_q4_bf16(a_ptr, out_k, ls.hmx_wout, c_ptr, eng.D, 0, m, out_k, eng.D) != 0) return error.HmxGemmFailed;
                        const ta5_0: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a4_ns += ta5_0 - ta4_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, m, 1);
                        const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 15) / 16, (m + 3) / 4, 1);
                        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (m + 3) / 4, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (m + 3) / 4, 1);
                        const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (m + 3) / 4, 1);
                        const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), m, 1, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                        gpu_in_flight = true;
                        if (do_prof) t_a5_ns += nowNs() - ta5_0;
                    }
                    const ta5_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                    }
                    if (do_prof) t_a5_ns += nowNs() - ta5_end0;
                } else {
                // A4 (Hexagon v81 HMX Q4->FP16): batched out_proj -> b_hmx_branch[n_tok, D]
                if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_attn_out.asU16().ptr, out_k, ls.hmx_wout, ck.b_hmx_branch.asU16().ptr, eng.D, 0, n_tok, out_k, eng.D) != 0) return error.HmxGemmFailed;

                // A5 (GPU): Attn writeback + MLP HC mix + Router -> snapshot
                const tp4: u64 = if (do_prof) nowNs() else 0;
                t_a4_ns += tp4 - tp3;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 15) / 16, (n_tok + 3) / 4, 1);
                    const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (n_tok + 3) / 4, 1);
                    const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_in, u * ck.sz_inj, 0, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_branch_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), (eng.LR + 3) / 4, 1, 1);
                        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
                        const r_wg: u32 = (eng.NE + 2) / 2;
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                        eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                        eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                if (do_prof) t_a5_ns += nowNs() - tp4;
                }
            } else {
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                    c.tf_vk_l0_barrier(vk);
                    eng.pos = @intCast(pos0 + u * ut);
                    if (ut == 2) {
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        eng.recordFrontM2(ls);
                    } else {
                        eng.recordFront(ls, false);
                    }
                    c.tf_vk_l0_barrier(vk);
                    const sb = u * ck.snap_stride;
                    eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                    eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                    eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                    c.tf_vk_l0_barrier(vk);
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            }

            // Phase B: union of the chunk's routed experts for layer L, loaded once and pinned.
            const tpb0: u64 = if (do_prof) nowNs() else 0;
            const fast_a5 = use_hmx_chunk and !ls.has_ple and ck.hc_mb_on;
            var counts: [256]u16 = @splat(0);
            var order: [256]u32 = undefined;
            var n_u: usize = 0;
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const pb: []align(4) u8 = if (fast_a5)
                        @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4])
                    else
                        @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                    for (std.mem.bytesAsSlice(u32, pb)) |e| {
                        if (e >= 256) return error.BadExpertPick;
                        if (counts[e] == 0) {
                            order[n_u] = e;
                            n_u += 1;
                        }
                        counts[e] += 1;
                    }
                }
            }
            const use_overlap = ck.moe_mb_on and fast_a5 and ck.s_combine_mb >= 0 and n_u >= 16;
            if (fast_a5 and !use_overlap) {
                for (0..n_units) |u| {
                    const sb = u * ck.snap_stride;
                    @memcpy(ck.b_snap.ptr[sb..][0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_mixed ..][0..ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_picks ..][0..ck.sz_picks], ck.b_picks_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_wts ..][0..ck.sz_picks], ck.b_wts_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_inj ..][0..ck.sz_inj], ck.b_mlp_inj_mb.ptr[u * ck.sz_inj ..][0..ck.sz_inj]);
                }
            }
            const misses0 = eng.ec.misses;
            const k2s = eng.ec.key_to_slot[L * 256 ..][0..256];
            if (use_overlap) {
                // Overlapped 4-batch ping-pong Phase B + Phase C (100% bit-exact):
                // Step 0: Launch shared MLP async on GPU while CPU+UFS loads Batch 0 experts.
                // Step b (0..3): Wait previous GPU batch, launch Batch b routed MoE async while loading Batch b+1.
                // Final batch appends combine_mb + wb_mb and waits.
                const n_tok_c: u32 = @intCast(n_units * 2);
                var exp_off: [256]u32 = @splat(0);
                var exp_cur: [256]u32 = @splat(0);
                var running: u32 = 0;
                for (order[0..n_u]) |e| {
                    exp_off[e] = running;
                    exp_cur[e] = running;
                    running += counts[e];
                }
                const pairs_u32 = ck.b_moe_pairs.asU32();
                @memcpy(ck.b_moe_x_mb.ptr[0 .. n_units * ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[0 .. n_units * ck.sz_mixed]);
                for (0..n_units) |u| {
                    for (0..ut) |j| {
                        const tok_idx: u32 = @intCast(u * ut + j);
                        const pb: []align(4) u8 = @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                        for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                            const idx = exp_cur[e];
                            exp_cur[e] = idx + 1;
                            pairs_u32[idx * 2 + 0] = tok_idx;
                            pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                        }
                    }
                }

                // Launch shared MLP async before Batch 0 b_io starts!
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                const pc_sg_mb: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok_c };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_mb, &pc_sg_mb, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, (n_tok_c + 3) / 4, 1);
                const pc_sd_mb: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok_c };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down_mb, &pc_sd_mb, @sizeOf(PcQ4SnMb), (eng.D + 15) / 16, (n_tok_c + 3) / 4, 1);
                if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;

                var total_pin: usize = 0;
                defer eng.ec.unpin(ck.pin_list[0..total_pin]);
                var gpu_in_flight = true;
                errdefer if (gpu_in_flight) {
                    _ = c.tf_vk_l0_wait(vk);
                };

                const n_batches: usize = blk: {
                    if (std.c.getenv("TF_VK_OVERLAP_BATCHES")) |v| {
                        const nb = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4;
                        break :blk @max(@as(usize, 2), @min(@as(usize, 16), nb));
                    }
                    break :blk 4;
                };
                for (0..n_batches) |bi| {
                    const b0 = (bi * n_u) / n_batches;
                    const b1 = ((bi + 1) * n_u) / n_batches;
                    const tbl0: u64 = if (do_prof) nowNs() else 0;
                    const np = try eng.ec.demandChunk(&eng.r, L, order[b0..b1], &counts, ck.pin_list[total_pin..]);
                    if (do_prof) t_b_load_ns += nowNs() - tbl0;
                    total_pin += np;

                    const use_alt = (bi & 1) == 1;
                    const tiles_u32 = if (use_alt) ck.b_moe_tiles_alt.asU32() else ck.b_moe_tiles.asU32();
                    const s_gus = if (use_alt) ck.s_moe_gus_mb_alt else ck.s_moe_gus_mb;
                    const s_down = if (use_alt) ck.s_moe_down_mb_alt else ck.s_moe_down_mb;
                    var nb_tiles: u32 = 0;
                    for (order[b0..b1]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, 4);
                            tiles_u32[nb_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[nb_tiles * 4 + 1] = pos_e;
                            tiles_u32[nb_tiles * 4 + 2] = cnt;
                            tiles_u32[nb_tiles * 4 + 3] = 0;
                            nb_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }

                    if (gpu_in_flight) {
                        const tgw0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_wait(vk) != 0) return error.VkSubmitFailed;
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw0;
                        gpu_in_flight = false;
                    }
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    if (nb_tiles > 0) {
                        const pc_gus_mb: PcMoeGusMb = .{
                            .n_tiles = nb_tiles,
                            .n = eng.MI,
                            .k = eng.D,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .up_w_off = eng.ec.gate_w,
                            .up_s_off = eng.ec.gate_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, s_gus, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, nb_tiles, 1);
                        const pc_md_mb: PcMoeDownMb = .{
                            .n_tiles = nb_tiles,
                            .n = eng.D,
                            .k = eng.MI,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .w_off = eng.ec.gate_w + eng.ec.up_w,
                            .s_off = eng.ec.gate_s + eng.ec.up_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, s_down, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, nb_tiles, 1);
                    }
                    if (bi + 1 < n_batches) {
                        if (c.tf_vk_l0_submit_async(vk) != 0) return error.VkSubmitFailed;
                        gpu_in_flight = true;
                    } else {
                        const pc_cb_mb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE_M2, ck.s_combine_mb, &pc_cb_mb, @sizeOf(PcCombM2), eng.D / 128, n_tok_c, 1);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                        const tgw1: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw1;
                    }
                }
                ck.flash_loads += eng.ec.misses - misses0;
                if (do_prof) t_b_ns += nowNs() - tpb0;
            } else {
                const n_pin = try eng.ec.demandChunk(&eng.r, L, order[0..n_u], &counts, ck.pin_list);
                defer eng.ec.unpin(ck.pin_list[0..n_pin]);
                ck.flash_loads += eng.ec.misses - misses0;
                var n_moe_tiles: u32 = 0;
                if (ck.moe_mb_on) {
                    // Group all (tok_idx, out_row = tok_idx * tk + slot) pairs across the chunk by expert id,
                    // then split each expert's list into tiles of <= 8 tokens so weights are read once per tile.
                    var exp_off: [256]u32 = @splat(0);
                    var exp_cur: [256]u32 = @splat(0);
                    var running: u32 = 0;
                    for (order[0..n_u]) |e| {
                        exp_off[e] = running;
                        exp_cur[e] = running;
                        running += counts[e];
                    }
                    const pairs_u32 = ck.b_moe_pairs.asU32();
                    for (0..n_units) |u| {
                        @memcpy(ck.b_moe_x_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed], ck.b_snap.ptr[u * ck.snap_stride + ck.off_mixed ..][0..ck.sz_mixed]);
                        for (0..ut) |j| {
                            const tok_idx: u32 = @intCast(u * ut + j);
                            const pb: []align(4) u8 = @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                            for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                                const idx = exp_cur[e];
                                exp_cur[e] = idx + 1;
                                pairs_u32[idx * 2 + 0] = tok_idx;
                                pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                            }
                        }
                    }
                    const tiles_u32 = ck.b_moe_tiles.asU32();
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, 4);
                            tiles_u32[n_moe_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[n_moe_tiles * 4 + 1] = pos_e;
                            tiles_u32[n_moe_tiles * 4 + 2] = cnt;
                            tiles_u32[n_moe_tiles * 4 + 3] = 0;
                            n_moe_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }
                } else if (ut == 2) {
                    // Per pair: the same unique-expert table demandUnionM2 builds (tok0 picks in order, then
                    // tok1's new ones), staged per unit and copied into ec.b_union before its MoE.
                    for (0..n_units) |u| {
                        const base = ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks ..];
                        const p0 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[0 .. tk * 4])));
                        const p1 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[PICKS_STRIDE_B..][0 .. tk * 4])));
                        var ue: [16]u32 = undefined;
                        var us0: [16]u32 = @splat(0xffffffff);
                        var us1: [16]u32 = @splat(0xffffffff);
                        var nu: usize = 0;
                        for (p0, 0..) |eid, si| {
                            ue[nu] = eid;
                            us0[nu] = @intCast(si);
                            nu += 1;
                        }
                        for (p1, 0..) |eid, si| {
                            var found = false;
                            for (ue[0..nu], 0..) |x, ui| {
                                if (x == eid) {
                                    us1[ui] = @intCast(si);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                ue[nu] = eid;
                                us1[nu] = @intCast(si);
                                nu += 1;
                            }
                        }
                        const um = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(ck.b_umap.ptr[u * 256 ..][0..256])));
                        for (0..nu) |i| {
                            const sl = k2s[ue[i]];
                            if (sl < 0) return error.ExpertNotResident;
                            um[i * 4 + 0] = @intCast(sl);
                            um[i * 4 + 1] = us0[i];
                            um[i * 4 + 2] = us1[i];
                            um[i * 4 + 3] = 0;
                        }
                        ck.n_uniq[u] = @intCast(nu);
                    }
                } else {
                    // Single-token kernels look experts up by id, so one map covers the whole chunk.
                    const smap = eng.ec.b_slot_map.asU32();
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        smap[e] = @intCast(sl);
                    }
                }

                // Phase C: MLP half of layer L for every unit from its snapshot; the new hidden goes back.
                const tpc0: u64 = if (do_prof) nowNs() else 0;
                t_b_ns += tpc0 - tpb0;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ck.moe_mb_on) {
                    const pc_gus_mb: PcMoeGusMb = .{
                        .n_tiles = n_moe_tiles,
                        .n = eng.MI,
                        .k = eng.D,
                        .w_stride = eng.ec.w_stride,
                        .s_stride = eng.ec.s_stride,
                        .up_w_off = eng.ec.gate_w,
                        .up_s_off = eng.ec.gate_s,
                        .half_slots = eng.ec.half_slots,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, ck.s_moe_gus_mb, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, n_moe_tiles, 1);
                    const pc_md_mb: PcMoeDownMb = .{
                        .n_tiles = n_moe_tiles,
                        .n = eng.D,
                        .k = eng.MI,
                        .w_stride = eng.ec.w_stride,
                        .s_stride = eng.ec.s_stride,
                        .w_off = eng.ec.gate_w + eng.ec.up_w,
                        .s_off = eng.ec.gate_s + eng.ec.up_s,
                        .half_slots = eng.ec.half_slots,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, ck.s_moe_down_mb, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                    if (do_prof) {
                        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                        t_c_routed_ns += nowNs() - tpc0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    }
                    if (ck.hc_mb_on and !ls.has_ple and ck.s_combine_mb >= 0 and use_hmx_chunk) {
                        const n_tok_c: u32 = @intCast(n_units * 2);
                        const pc_sg_mb: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok_c };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, ls.s_sh_gua_mb, &pc_sg_mb, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, (n_tok_c + 3) / 4, 1);
                        const pc_sd_mb: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok_c };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_sh_down_mb, &pc_sd_mb, @sizeOf(PcQ4SnMb), (eng.D + 15) / 16, (n_tok_c + 3) / 4, 1);
                        const pc_cb_mb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE_M2, ck.s_combine_mb, &pc_cb_mb, @sizeOf(PcCombM2), eng.D / 128, n_tok_c, 1);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                    } else {
                        const unit_ys_bytes: usize = ut * @as(usize, eng.TK) * @as(usize, eng.D) * 2;
                        for (0..n_units) |u| {
                            const sb = u * ck.snap_stride;
                            eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                            eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                            eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                            eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                            eng.copyBytes(ck.s_moe_ys_in, u * unit_ys_bytes, 0, unit_ys_bytes);
                            c.tf_vk_l0_barrier(vk);
                            if (ut == 2) eng.recordSharedCombineWbM2(ls) else eng.recordSharedCombineWb(ls);
                            eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                            c.tf_vk_l0_barrier(vk);
                        }
                    }
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                        eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                        eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                        if (ut == 2) {
                            eng.copyBytes(ck.s_umap_in, u * 256, 0, 256);
                        } else {
                            eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                        }
                        c.tf_vk_l0_barrier(vk);
                        if (ut == 2) eng.recordMoeM2(ls, ck.n_uniq[u], null) else eng.recordMoe(ls);
                        eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                if (do_prof) t_c_ns += nowNs() - tpc0;
            }
            L += 1;
        }
        eng.pos = @intCast(pos0 + toks.len);
        if (ut == 2) eng.cur_bank = bank0 ^ @as(u32, @intCast(n_units & 1));
        for (toks, 0..) |t, k| {
            const p = pos0 + k;
            if (p < eng.stepped_ids.len) {
                eng.stepped_ids[p] = t;
                eng.stepped_len = @intCast(p + 1);
            }
        }

        const t_mtp0: u64 = if (do_prof) nowNs() else 0;
        if (ut == 2 and eng.mtp != null) {
            if (ck.s_mtp_emb_in >= 0) {
                const ms = eng.mtp.?;
                if (eng.mtp_pos + toks.len > eng.MAX_CTX) return error.ContextOverflow;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm0);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u + 1) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm1);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            } else {
                for (0..n_units) |u| {
                    @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    try eng.mtpAbsorb(0, toks[2 * u + 1]);
                    try eng.mtpAbsorb(1, if (2 * u + 2 < toks.len) toks[2 * u + 2] else mtp_next);
                }
            }
        } else if (ut == 1) {
            @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[(n_units - 1) * ck.h_bytes ..][0..ck.h_bytes]);
        }
        if (do_prof) {
            const t_mtp_ns: u64 = nowNs() - t_mtp0;
            std.debug.print("VK_PREFILL_PROF tok={d} ple={d}ms (fast={d} shards={d} uniq={d} th={d} od={d} io_sum={d}ms) a1_gpu={d}ms a2_hmx={d}ms a3_gpu={d}ms a4_hmx={d}ms a5_gpu={d}ms b_io={d}ms (b_load={d}ms b_gpu_wait={d}ms) c_moe={d}ms (routed={d}ms rest={d}ms) mtp={d}ms\n", .{
                toks.len,
                t_ple_ns / 1_000_000,
                @as(u32, if (can_fast_pread) 1 else 0),
                n_ple_shards,
                ple_uniq_dbg,
                ple_nth_dbg,
                @as(u32, if (want_ple_odirect) 1 else 0),
                t_ple_io_ns / 1_000_000,
                t_a1_ns / 1_000_000,
                t_a2_ns / 1_000_000,
                t_a3_ns / 1_000_000,
                t_a4_ns / 1_000_000,
                t_a5_ns / 1_000_000,
                t_b_ns / 1_000_000,
                t_b_load_ns / 1_000_000,
                t_b_gpu_wait_ns / 1_000_000,
                t_c_ns / 1_000_000,
                t_c_routed_ns / 1_000_000,
                (t_c_ns -| t_c_routed_ns) / 1_000_000,
                t_mtp_ns / 1_000_000,
            });
        }
    }

    pub fn mtpSaveLastStreams(eng: *VkQwen4Engine, stream_idx: u32) void {
        const ms = eng.mtp orelse return;
        const off: usize = @as(usize, stream_idx) * eng.W * 2;
        @memcpy(ms.b_saved_h.ptr[0 .. eng.W * 2], eng.b_h.ptr[off..][0 .. eng.W * 2]);
    }

    fn recordMtpAbsorb(eng: *VkQwen4Engine, pre_set: i32) void {
        const ms = eng.mtp orelse return;
        const vk = eng.vk;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_PRE_NORM, pre_set, &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        const pc_fc: PcQ8 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_fc_emb, &pc_fc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        for (0..4) |si| {
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_fc_hid[si], &pc_fc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);

        const pc_an: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_k: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_k, &pc_k, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
        const pc_v: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_v, &pc_v, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.mtp_pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ms.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
    }

    fn mtpRun(eng: *VkQwen4Engine, pre_set: i32, next_tok: u32, do_draft: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        if (eng.mtp_pos >= eng.MAX_CTX) return error.ContextOverflow;
        const do_mprof = (std.c.getenv("TF_VK_DECODE_PROFILE") != null);
        const tm0: u64 = if (do_mprof) nowNs() else 0;
        if (eng.fast_decode_ple and eng.emb_loc.fd >= 0) {
            const d_bytes: u32 = eng.D * 2;
            eng.ec.io_err.store(0, .release);
            eng.ec.loadOnePleJob(.{
                .fd = eng.emb_loc.fd,
                .use_odirect = eng.emb_loc.use_odirect,
                .is_raw = true,
                .off = eng.emb_loc.base + @as(u64, next_tok) * d_bytes,
                .len = d_bytes,
                .dst = ms.b_emb.ptr,
            }, 0);
            if (eng.ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
        } else {
            const raw_e = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, next_tok) * eng.D * 2, eng.D * 2, ms.b_emb.ptr[0 .. eng.D * 2]);
            if (raw_e.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0 .. eng.D * 2], raw_e);
        }
        const tm_emb: u64 = if (do_mprof) nowNs() else 0;

        const vk = eng.vk;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_PRE_NORM, pre_set, &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        const pc_fc: PcQ8 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_fc_emb, &pc_fc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        for (0..4) |si| {
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_fc_hid[si], &pc_fc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);

        const pc_an: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        if (do_draft) {
            const pc_q: PcQ8 = .{ .n = eng.NQ * 2 * eng.HD, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_q, &pc_q, @sizeOf(PcQ8), (eng.NQ * 2 * eng.HD + 15) / 16, 1, 1);
        }
        const pc_k: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_k, &pc_k, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
        const pc_v: PcQ8 = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_v, &pc_v, @sizeOf(PcQ8), (eng.NKV * eng.HD + 3) / 4, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.mtp_pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ms.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);

        if (!do_draft) {
            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            eng.mtp_pos += 1;
            if (do_mprof) {
                const tm_end = nowNs();
                std.debug.print("VK_MTP_PROF mode=absorb total={d}us emb={d}us gpu={d}us\n", .{ (tm_end - tm0) / 1000, (tm_emb - tm0) / 1000, (tm_end - tm_emb) / 1000 });
            }
            return 0;
        }

        const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.mtp_pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
        const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ms.s_wout, &pc_wo, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        const pc_mn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ms.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        const tm_p1: u64 = if (do_mprof) nowNs() else 0;

        try eng.ec.demand8(&eng.r, 40, eng.b_picks.asU32()[0..eng.TK]);
        const tm_d40: u64 = if (do_mprof) nowNs() else 0;

        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        if (eng.s_moe_gus_m2 >= 0 and eng.s_moe_down_m2 >= 0) {
            const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = eng.TK, .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, eng.TK, 1);
        } else {
            const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        c.tf_vk_l0_barrier(vk);
        if (eng.s_moe_gus_m2 >= 0 and eng.s_moe_down_m2 >= 0) {
            const pc_md_m2: PcMoeM2 = .{ .n_uniq = eng.TK, .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, eng.TK, 1);
        } else {
            const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
        }
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK, ms.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
        const pc_fn: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, ms.s_final_norm, &pc_fn, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        // TF_VK_MTP_TRIM=1 drafts from a trimmed vocabulary (opt-in). Off by default: on the Fold8 (21 Dec 2026) the
        // trim changed which drafts are accepted, and since the pair pass and the single step round differently, the
        // reply then differed from the 0.6 engine's (Norway prompt, logits sha 82ae6699 vs 966701d0) for ~3% speed.
        const use_trim: bool = (ms.s_lm_head_tail >= 0 and eng.mtp_draft_vocab == 0 and blk_tr: {
            if (std.c.getenv("TF_VK_MTP_TRIM")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') break :blk_tr true;
            }
            break :blk_tr false;
        });
        const trim_head: u32 = 98304;
        const trim_tail_start: u32 = 248032;
        const trim_tail_cnt: u32 = eng.VOCAB - trim_tail_start;
        if (eng.head1b_mode >= 1) {
            eng.dispatchHead1b(1);
        } else if (use_trim) {
            const pc_lm0: PcQ8 = .{ .n = trim_head, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_lm, ms.s_lm_head.set[0], &pc_lm0, @sizeOf(PcQ8), (trim_head + 15) / 16, 1, 1);
            const pc_lm1: PcQ8 = .{ .n = trim_tail_cnt, .k = eng.D, .out_off = trim_head, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch_nb(vk, eng.p_lm, ms.s_lm_head_tail, &pc_lm1, @sizeOf(PcQ8), (trim_tail_cnt + 15) / 16, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_am: PcArgmax = .{ .vocab = trim_head + trim_tail_cnt };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
        } else {
            const draft_vocab: u32 = if (eng.mtp_draft_vocab > 0 and eng.mtp_draft_vocab < eng.VOCAB) (eng.mtp_draft_vocab & ~@as(u32, 1)) else eng.VOCAB;
            const pc_lm: PcQ8 = .{ .n = draft_vocab, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            ms.s_lm_head.dispatch(vk, eng.p_lm, pc_lm, 1);
            const pc_am: PcArgmax = .{ .vocab = draft_vocab };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
        }
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        eng.mtp_pos += 1;
        if (do_mprof) {
            const tm_end = nowNs();
            std.debug.print("VK_MTP_PROF mode=draft total={d}us emb={d}us p1={d}us d40={d}us p2={d}us\n", .{
                (tm_end - tm0) / 1000,
                (tm_emb - tm0) / 1000,
                (tm_p1 - tm_emb) / 1000,
                (tm_d40 - tm_p1) / 1000,
                (tm_end - tm_d40) / 1000,
            });
        }
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        if (eng.head1b_mode == 0 and use_trim and am_out[0] >= trim_head) return trim_tail_start + (am_out[0] - trim_head);
        return am_out[0];
    }

    pub fn mtpAbsorb(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(ms.s_pre_norm[stream_idx], next_tok, false);
    }

    pub fn mtpAbsorbSaved(eng: *VkQwen4Engine, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(ms.s_pre_norm_saved, next_tok, false);
    }

    pub fn mtpDraft(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !u32 {
        const ms = eng.mtp orelse return 0;
        return try eng.mtpRun(ms.s_pre_norm[stream_idx], next_tok, true);
    }

    pub fn mtpDraftSelf(eng: *VkQwen4Engine, next_tok: u32) !u32 {
        const ms = eng.mtp orelse return 0;
        return try eng.mtpRun(ms.s_pre_norm_self, next_tok, true);
    }
};
