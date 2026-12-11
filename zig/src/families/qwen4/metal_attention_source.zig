//! QSA geometry changes retain the maintained norm, score, selection and softmax operation order.
const std = @import("std");
const edit = @import("../flashnext/geometry_source.zig");
const qsa = @import("cuda_attention.zig");
const root = "../../../kernels/metal/flashnext/";
pub const parts: usize = 16;
pub const names = [_][]const u8{ "qwen4_attn_prep", "qwen4_idx_pool", "qwen4_idx_scores", "qwen4_idx_select", "qwen4_attn_parts", "qwen4_attn_merge", "qwen4_attn_kv_copy" };
const files = [_][]const u8{
    @embedFile(root ++ "q4_attn_prep_63a42a6cd8e0434a.metal"),
    @embedFile(root ++ "q4_idx_pool_6d826f5ebecec197.metal"),
    @embedFile(root ++ "q4_idx_scores_44c714a153f460b5.metal"),
    @embedFile(root ++ "q4_idx_select_4092b8bd389cc7ed.metal"),
    @embedFile(root ++ "q4_attn_parts_f6b4ffe8e2609998.metal"),
    @embedFile(root ++ "q4_attn_merge_gate_7070840cd3c22e98.metal"),
};
const old_names = [_][]const u8{
    "custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t",
    "custom_kernel_q4_idx_pool_6d826f5ebecec197_bfloat16_t_int32_tc_float_floatc_floatc_bfloat16_t",
    "custom_kernel_q4_idx_scores_44c714a153f460b5_bfloat16_t_bfloat16_t_int32_t_float",
    "custom_kernel_q4_idx_select_4092b8bd389cc7ed_float_int32_t_int32_t_int32_t",
    "custom_kernel_q4_attn_parts_f6b4ffe8e2609998_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_float_float",
    "custom_kernel_q4_attn_merge_gate_7070840cd3c22e98_float_float_bfloat16_t_bfloat16_t",
};
pub fn validate(g: qsa.Geometry) !void {
    try g.validate();
    if (g.top > 512) return error.Qwen4MetalIndexBudget;
}
fn integer(a: std.mem.Allocator, text: []const u8, name: []const u8, old: usize, new: usize) ![]u8 {
    return edit.once(a, text, try std.fmt.allocPrint(a, "constexpr int {s} = {d};", .{ name, old }), try std.fmt.allocPrint(a, "constexpr int {s} = {d};", .{ name, new }));
}
pub fn source(a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    return from(a, g, files);
}
pub fn from(a: std.mem.Allocator, g: qsa.Geometry, texts: [6][]const u8) ![]u8 {
    try validate(g);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var body: [6][]const u8 = undefined;
    for (texts, old_names, names[0..6], 0..) |text, old, name, i| {
        const threads: usize = if (i == 3) 1024 else if (i == 1) 128 else 256;
        body[i] = try edit.once(mem, try edit.reservedFunction(mem, text, old, "[[kernel]]", threads), old, name);
    }
    body[0] = try integer(mem, body[0], "NQ", 24, g.heads);
    body[0] = try integer(mem, body[0], "NKV", 2, g.kv);
    body[0] = try integer(mem, body[0], "RD", 64, g.rotary);
    body[0] = try integer(mem, body[0], "PW", 13952, g.projectionWidth());
    body[0] = try integer(mem, body[0], "NI", 4, g.index_heads);
    body[1] = try integer(mem, body[1], "RD", 64, g.rotary);
    const pool_edits = [_][2][]const u8{
        .{ "size_t(4 * b)", "size_t(RATIO * b)" }, .{ "k < 4;", "k < RATIO;" },
        .{ "m * 0.25f", "m / float(RATIO)" },      .{ "tf_rotary_scalar(i, 4 * b,", "tf_rotary_scalar(i, RATIO * b," },
    };
    for (pool_edits) |e| body[1] = try edit.once(mem, body[1], e[0], e[1]);
    body[1] = try std.mem.concat(mem, u8, &.{ try std.fmt.allocPrint(mem, "constant constexpr int RATIO = {d};\n", .{g.ratio}), body[1] });
    body[2] = try integer(mem, body[2], "HI", 4, g.index_heads);
    body[2] = try integer(mem, body[2], "TOP", 512, g.top);
    body[3] = try integer(mem, body[3], "TOP", 512, g.top);
    body[3] = try integer(mem, body[3], "KW", 2051, try g.ids());
    const select_edits = [_][2][]const u8{
        .{ "j < 4;", "j < RATIO;" },                                                         .{ "keys[out * 4 + j] = 4 * (cid[i]) + j;", "keys[out * RATIO + j] = RATIO * (cid[i]) + j;" },
        .{ "keys[out * 4 + j] = 4 * (i) + j;", "keys[out * RATIO + j] = RATIO * (i) + j;" }, .{ "int k = 4 * nb;", "int k = RATIO * nb;" },
        .{ "keys[4 * TOP + (k - 4 * nb)]", "keys[RATIO * TOP + (k - RATIO * nb)]" },
    };
    // The two branch-local loops have the same bound; all other edits must occur exactly once.
    if (std.mem.count(u8, body[3], select_edits[0][0]) != 2) return error.HybridGeometrySourceChanged;
    body[3] = try std.mem.replaceOwned(u8, mem, body[3], select_edits[0][0], select_edits[0][1]);
    for (select_edits[1..]) |e| body[3] = try edit.once(mem, body[3], e[0], e[1]);
    body[4] = try integer(mem, body[4], "H", 24, g.heads);
    body[4] = try integer(mem, body[4], "KVH", 2, g.kv);
    // Token-major caches share the state and snapshot layout with CUDA; only address strides change.
    body[4] = try edit.once(mem, body[4], "Kc + size_t(kvh) * cap * D + lane * PER", "Kc + size_t(kvh) * D + lane * PER");
    body[4] = try edit.once(mem, body[4], "Vc + size_t(kvh) * cap * D + lane * PER", "Vc + size_t(kvh) * D + lane * PER");
    body[4] = try edit.once(mem, body[4], "size_t(sparse ? ids[j] : j) * D", "size_t(sparse ? ids[j] : j) * KVH * D");
    body[4] = try edit.once(mem, body[4], "  const size_t cap = size_t(Kc_shape[2]);\n", "");
    body[5] = try integer(mem, body[5], "H", 24, g.heads);
    body[5] = try integer(mem, body[5], "PW", 13952, g.projectionWidth());
    body[5] = try edit.once(mem, body[5], try std.fmt.allocPrint(mem, "  constexpr int PW = {d};\n", .{g.projectionWidth()}), "");
    body[5] = try edit.once(mem, body[5], "  const float g = float(GP[r * PW + h * 2 * D + D + d]);\n  OUT[(size_t(r) * H + h) * D + d] = bfloat(float(bfloat(acc / total)) * bsig(g));", "  OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);");
    // Output gating uses the same explicit rounding-policy operator on both backends.
    const rotary = try edit.once(mem, try edit.function(texts[0], "inline TF_RotaryScalar tf_rotary_scalar("), "(float(i) / 32.0f)", try std.fmt.allocPrint(mem, "(float(i) / {d}.0f)", .{@max(@as(usize, 1), g.rotary / 2)}));
    return std.mem.concat(a, u8, &.{
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\nstruct TF_RotaryScalar { float frequency, angle, cosine, sine, co, si; };\n",
        rotary,
        "\n",
        try edit.function(texts[3], "inline uint tf_key("),
        "\n",
        try edit.function(texts[3], "inline void cut_bin("),
        "\n",
        body[0],
        "\n",
        body[1],
        "\n",
        body[2],
        "\n",
        body[3],
        "\n",
        body[4],
        "\n",
        body[5],
        "\n",
        try std.fmt.allocPrint(mem,
            \\struct Qwen4KvCopyArgs {{ uint rows, start; }};
            \\[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_attn_kv_copy(
            \\    const device ushort* P [[buffer(0)]],
            \\    const device ushort* K_rot [[buffer(1)]],
            \\    device ushort* K_cache [[buffer(2)]],
            \\    device ushort* V_cache [[buffer(3)]],
            \\    device ushort* K_idx_cache [[buffer(4)]],
            \\    constant Qwen4KvCopyArgs& a [[buffer(5)]],
            \\    uint lid [[thread_index_in_threadgroup]],
            \\    uint r [[threadgroup_position_in_grid]]) {{
            \\  if (r >= a.rows) return;
            \\  constexpr uint KV = {d};
            \\  constexpr uint IDIM = {d};
            \\  constexpr uint PW = {d};
            \\  constexpr uint V_OFF = {d};
            \\  constexpr uint IDX_OFF = {d};
            \\  const size_t dst_row = size_t(a.start + r);
            \\  const device ushort* pr = P + size_t(r) * PW;
            \\  for (uint d = lid; d < KV; d += 256) {{
            \\    K_cache[dst_row * KV + d] = K_rot[size_t(r) * KV + d];
            \\    V_cache[dst_row * KV + d] = pr[V_OFF + d];
            \\  }}
            \\  for (uint d = lid; d < IDIM; d += 256) {{
            \\    K_idx_cache[dst_row * IDIM + d] = pr[IDX_OFF + d];
            \\  }}
            \\}}
            \\
            \\struct Qwen4Flash16Args {{ int rows; float scale; }};
            \\[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_attn_flash16_sg(
            \\    const device bfloat* Q [[buffer(0)]],
            \\    const device bfloat* Kc [[buffer(1)]],
            \\    const device bfloat* Vc [[buffer(2)]],
            \\    constant int* keys [[buffer(3)]],
            \\    device bfloat* OUT [[buffer(4)]],
            \\    constant Qwen4Flash16Args& a [[buffer(5)]],
            \\    uint lid [[thread_index_in_threadgroup]],
            \\    uint2 group [[threadgroup_position_in_grid]]) {{
            \\  constexpr int H = {d};
            \\  constexpr int KVH = {d};
            \\  constexpr int GQA = H / KVH;
            \\  constexpr int D = 256;
            \\  const int r0 = int(group.x) * 16;
            \\  const int h = int(group.y);
            \\  if (r0 >= a.rows || h >= H) return;
            \\  const int kvh = h / GQA;
            \\  const int m_cnt = min(16, a.rows - r0);
            \\  const int max_k = keys[r0 + m_cnt - 1];
            \\  const int sg = int(lid >> 5);
            \\
            \\  threadgroup union {{
            \\    struct {{
            \\      half Qs[16][72];
            \\      half Ks[16][72];
            \\    }} qk;
            \\    struct {{
            \\      half Ps[16][24];
            \\      half Vs[16][264];
            \\    }} pv;
            \\    float Os[16][128];
            \\  }} tg;
            \\  threadgroup float S0[16][16];
            \\  threadgroup float S1[16][16];
            \\  threadgroup float D0[8][8];
            \\  threadgroup float D1[8][8];
            \\  threadgroup float row_m[16];
            \\  threadgroup float row_l[16];
            \\
            \\  if (lid < 16u) {{ row_m[lid] = -1e30f; row_l[lid] = 0.0f; }}
            \\  if (lid < 64u) {{ D0[lid >> 3][lid & 7u] = 0.0f; D1[lid >> 3][lid & 7u] = 0.0f; }}
            \\
            \\  simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\  simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\
            \\  const int ld_r = int(lid >> 4);
            \\  const int ld_c = int(lid & 15u) * 4;
            \\  const int half_id = sg >> 2;
            \\  const int sub = sg & 3;
            \\  const int sm = (sub >> 1) * 8;
            \\  const int sn = (sub & 1) * 8;
            \\  const int ks_off = half_id * 32;
            \\  const int v_r = int(lid >> 4);
            \\  const int v_d = int(lid & 15u) * 16;
            \\  const int d_sg = sg * 32;
            \\
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
            \\  for (int k0 = 0; k0 < max_k; k0 += 16) {{
            \\    simdgroup_float8x8 sacc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            \\    for (int d0 = 0; d0 < D; d0 += 64) {{
            \\      if (ld_r < m_cnt) {{
            \\        const device bfloat* qp = Q + (size_t(r0 + ld_r) * H + h) * D + d0 + ld_c;
            \\        #pragma unroll
            \\        for (int j = 0; j < 4; ++j) tg.qk.Qs[ld_r][ld_c + j] = half(float(qp[j]));
            \\      }} else {{
            \\        #pragma unroll
            \\        for (int j = 0; j < 4; ++j) tg.qk.Qs[ld_r][ld_c + j] = half(0.0f);
            \\      }}
            \\      if (k0 + ld_r < max_k) {{
            \\        const device bfloat* kp = Kc + (size_t(k0 + ld_r) * KVH + kvh) * D + d0 + ld_c;
            \\        #pragma unroll
            \\        for (int j = 0; j < 4; ++j) tg.qk.Ks[ld_r][ld_c + j] = half(float(kp[j]));
            \\      }} else {{
            \\        #pragma unroll
            \\        for (int j = 0; j < 4; ++j) tg.qk.Ks[ld_r][ld_c + j] = half(0.0f);
            \\      }}
            \\      threadgroup_barrier(mem_flags::mem_threadgroup);
            \\      #pragma unroll
            \\      for (int ks = 0; ks < 32; ks += 8) {{
            \\        simdgroup_half8x8 qm, km;
            \\        simdgroup_load(qm, &tg.qk.Qs[sm][ks_off + ks], 72);
            \\        simdgroup_load(km, &tg.qk.Ks[sn][ks_off + ks], 72, ulong2(0, 0), true);
            \\        simdgroup_multiply_accumulate(sacc, qm, km, sacc);
            \\      }}
            \\      threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    }}
            \\    if (half_id == 0) simdgroup_store(sacc, &S0[sm][sn], 16);
            \\    else simdgroup_store(sacc, &S1[sm][sn], 16);
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
            \\    if (lid < 16u) {{
            \\      const int r = int(lid);
            \\      const int n_valid = (r < m_cnt) ? keys[r0 + r] : 0;
            \\      float sv[16];
            \\      float mb = -1e30f;
            \\      #pragma unroll
            \\      for (int j = 0; j < 16; ++j) {{
            \\        const float val = (k0 + j < n_valid) ? (S0[r][j] + S1[r][j]) * a.scale : -1e30f;
            \\        sv[j] = val;
            \\        mb = max(mb, val);
            \\      }}
            \\      const float m_old = row_m[r];
            \\      const float m_new = max(m_old, mb);
            \\      const float corr = (row_l[r] > 0.0f) ? exp(m_old - m_new) : 0.0f;
            \\      float lb = 0.0f;
            \\      #pragma unroll
            \\      for (int j = 0; j < 16; ++j) {{
            \\        const float p = (k0 + j < n_valid) ? exp(sv[j] - m_new) : 0.0f;
            \\        tg.pv.Ps[r][j] = half(p);
            \\        lb += p;
            \\      }}
            \\      row_m[r] = m_new;
            \\      row_l[r] = row_l[r] * corr + lb;
            \\      if (r < 8) D0[r][r] = corr;
            \\      else D1[r - 8][r - 8] = corr;
            \\    }}
            \\    if (k0 + v_r < max_k) {{
            \\      const device bfloat* vp = Vc + (size_t(k0 + v_r) * KVH + kvh) * D + v_d;
            \\      #pragma unroll
            \\      for (int j = 0; j < 16; ++j) tg.pv.Vs[v_r][v_d + j] = half(float(vp[j]));
            \\    }} else {{
            \\      #pragma unroll
            \\      for (int j = 0; j < 16; ++j) tg.pv.Vs[v_r][v_d + j] = half(0.0f);
            \\    }}
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
            \\    simdgroup_float8x8 dm0, dm1;
            \\    simdgroup_load(dm0, &D0[0][0], 8);
            \\    simdgroup_load(dm1, &D1[0][0], 8);
            \\    simdgroup_multiply(o00, dm0, o00);
            \\    simdgroup_multiply(o01, dm0, o01);
            \\    simdgroup_multiply(o02, dm0, o02);
            \\    simdgroup_multiply(o03, dm0, o03);
            \\    simdgroup_multiply(o10, dm1, o10);
            \\    simdgroup_multiply(o11, dm1, o11);
            \\    simdgroup_multiply(o12, dm1, o12);
            \\    simdgroup_multiply(o13, dm1, o13);
            \\
            \\    #pragma unroll
            \\    for (int ks = 0; ks < 16; ks += 8) {{
            \\      simdgroup_half8x8 p0, p1, v0, v1, v2, v3;
            \\      simdgroup_load(p0, &tg.pv.Ps[0][ks], 24);
            \\      simdgroup_load(p1, &tg.pv.Ps[8][ks], 24);
            \\      simdgroup_load(v0, &tg.pv.Vs[ks][d_sg + 0], 264);
            \\      simdgroup_load(v1, &tg.pv.Vs[ks][d_sg + 8], 264);
            \\      simdgroup_load(v2, &tg.pv.Vs[ks][d_sg + 16], 264);
            \\      simdgroup_load(v3, &tg.pv.Vs[ks][d_sg + 24], 264);
            \\      simdgroup_multiply_accumulate(o00, p0, v0, o00);
            \\      simdgroup_multiply_accumulate(o01, p0, v1, o01);
            \\      simdgroup_multiply_accumulate(o02, p0, v2, o02);
            \\      simdgroup_multiply_accumulate(o03, p0, v3, o03);
            \\      simdgroup_multiply_accumulate(o10, p1, v0, o10);
            \\      simdgroup_multiply_accumulate(o11, p1, v1, o11);
            \\      simdgroup_multiply_accumulate(o12, p1, v2, o12);
            \\      simdgroup_multiply_accumulate(o13, p1, v3, o13);
            \\    }}
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  }}
            \\
            \\  if (lid < 16u) {{
            \\    const float inv = (row_l[lid] > 0.0f) ? (1.0f / row_l[lid]) : 0.0f;
            \\    if (lid < 8u) D0[lid][lid] = inv;
            \\    else D1[lid - 8u][lid - 8u] = inv;
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  simdgroup_float8x8 iv0, iv1;
            \\  simdgroup_load(iv0, &D0[0][0], 8);
            \\  simdgroup_load(iv1, &D1[0][0], 8);
            \\  simdgroup_multiply(o00, iv0, o00);
            \\  simdgroup_multiply(o01, iv0, o01);
            \\  simdgroup_multiply(o02, iv0, o02);
            \\  simdgroup_multiply(o03, iv0, o03);
            \\  simdgroup_multiply(o10, iv1, o10);
            \\  simdgroup_multiply(o11, iv1, o11);
            \\  simdgroup_multiply(o12, iv1, o12);
            \\  simdgroup_multiply(o13, iv1, o13);
            \\
            \\  const int out_r = int(lid >> 4);
            \\  const int out_c = int(lid & 15u) * 8;
            \\  if (sg < 4) {{
            \\    const int c0 = sg * 32;
            \\    simdgroup_store(o00, &tg.Os[0][c0 + 0], 128);
            \\    simdgroup_store(o01, &tg.Os[0][c0 + 8], 128);
            \\    simdgroup_store(o02, &tg.Os[0][c0 + 16], 128);
            \\    simdgroup_store(o03, &tg.Os[0][c0 + 24], 128);
            \\    simdgroup_store(o10, &tg.Os[8][c0 + 0], 128);
            \\    simdgroup_store(o11, &tg.Os[8][c0 + 8], 128);
            \\    simdgroup_store(o12, &tg.Os[8][c0 + 16], 128);
            \\    simdgroup_store(o13, &tg.Os[8][c0 + 24], 128);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  if (out_r < m_cnt) {{
            \\    device bfloat* dst = OUT + (size_t(r0 + out_r) * H + h) * D + out_c;
            \\    #pragma unroll
            \\    for (int j = 0; j < 8; ++j) dst[j] = bfloat(tg.Os[out_r][out_c + j]);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  if (sg >= 4) {{
            \\    const int c0 = (sg - 4) * 32;
            \\    simdgroup_store(o00, &tg.Os[0][c0 + 0], 128);
            \\    simdgroup_store(o01, &tg.Os[0][c0 + 8], 128);
            \\    simdgroup_store(o02, &tg.Os[0][c0 + 16], 128);
            \\    simdgroup_store(o03, &tg.Os[0][c0 + 24], 128);
            \\    simdgroup_store(o10, &tg.Os[8][c0 + 0], 128);
            \\    simdgroup_store(o11, &tg.Os[8][c0 + 8], 128);
            \\    simdgroup_store(o12, &tg.Os[8][c0 + 16], 128);
            \\    simdgroup_store(o13, &tg.Os[8][c0 + 24], 128);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  if (out_r < m_cnt) {{
            \\    device bfloat* dst = OUT + (size_t(r0 + out_r) * H + h) * D + 128 + out_c;
            \\    #pragma unroll
            \\    for (int j = 0; j < 8; ++j) dst[j] = bfloat(tg.Os[out_r][out_c + j]);
            \\  }}
            \\}}
            \\
        , .{ g.kv * 256, g.index_dim, g.projectionWidth(), (2 * g.heads + g.kv) * 256, 2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim, g.heads, g.kv }),
    });
}
pub fn mropeSource(a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    const base = try source(a, g);
    defer a.free(base);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const axis_expr = "((i % 3 == 1 && i < 33) ? 1 : ((i % 3 == 2 && i < 30) ? 2 : 0))";
    const rotary = try edit.function(base, "inline TF_RotaryScalar tf_rotary_scalar(");
    var prep = try edit.function(base, "void qwen4_attn_prep(");
    prep = try edit.once(mem, prep, "void qwen4_attn_prep(", "void qwen4_attn_prep_mrope(");
    prep = try edit.once(mem, prep, "tf_rotary_scalar(i, POS[r], LOG2BASE)", "tf_rotary_scalar(i, POS[r * 3 + " ++ axis_expr ++ "], LOG2BASE)");
    var pool = try edit.function(base, "void qwen4_idx_pool(");
    pool = try edit.once(mem, pool, "void qwen4_idx_pool(", "void qwen4_idx_pool_mrope(");
    pool = try edit.once(mem, pool, "device bfloat16_t* OUT [[buffer(5)]],", "device bfloat16_t* OUT [[buffer(5)]],\n  const constant int32_t* BPOS [[buffer(6)]],");
    pool = try edit.once(mem, pool, "tf_rotary_scalar(i, RATIO * b, LOG2BASE)", "tf_rotary_scalar(i, BPOS[j * 3 + " ++ axis_expr ++ "], LOG2BASE)");
    return std.mem.concat(a, u8, &.{
        "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\nstruct TF_RotaryScalar { float frequency, angle, cosine, sine, co, si; };\n",
        try std.fmt.allocPrint(mem, "constant constexpr int RATIO = {d};\n", .{g.ratio}),
        rotary,
        "\n",
        prep,
        "\n",
        pool,
        "\n",
    });
}
