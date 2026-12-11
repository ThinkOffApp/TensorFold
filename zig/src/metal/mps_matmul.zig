//! Dynamic-loaded MetalPerformanceShaders FP16 matrix multiplication (MPSMatrixMultiplication).
//! Zero build-system framework dependency: loads MetalPerformanceShaders from the dyld shared cache
//! on both macOS and iOS and encodes directly onto an existing MTLCommandBuffer.
const std = @import("std");
const objc = @import("objc.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("device.zig").Buffer;
const CommandBuffer = @import("command.zig").CommandBuffer;

extern "c" fn dlopen(path: [*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn objc_getClass(name: [*:0]const u8) ?objc.Class;

const MPSDataTypeFloat16: u32 = 0x10000010;

var loaded: bool = false;
var available: bool = false;
var cls_desc: ?objc.Class = null;
var cls_mat: ?objc.Class = null;
var cls_mm: ?objc.Class = null;

pub fn ensureLoaded() bool {
    if (loaded) return available;
    loaded = true;
    _ = dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", 1);
    cls_desc = objc_getClass("MPSMatrixDescriptor");
    cls_mat = objc_getClass("MPSMatrix");
    cls_mm = objc_getClass("MPSMatrixMultiplication");
    available = cls_desc != null and cls_mat != null and cls_mm != null;
    return available;
}

/// Encode Y [m, n] = X [m, k] @ W [n, k]^T (all FP16) directly onto `cb` (compute encoder must be ended).
pub fn encodeFp16TransposeRight(
    device: Device,
    cb: CommandBuffer,
    x_buf: Buffer,
    x_off: usize,
    w_buf: Buffer,
    w_off: usize,
    y_buf: Buffer,
    y_off: usize,
    m: usize,
    n: usize,
    k: usize,
) bool {
    if (!ensureLoaded()) return false;
    const c_desc = cls_desc.?;
    const c_mat = cls_mat.?;
    const c_mm = cls_mm.?;

    const x_desc = objc.msg(?objc.Id, c_desc, "matrixDescriptorWithRows:columns:rowBytes:dataType:", .{ m, k, k * 2, MPSDataTypeFloat16 }) orelse return false;
    const w_desc = objc.msg(?objc.Id, c_desc, "matrixDescriptorWithRows:columns:rowBytes:dataType:", .{ n, k, k * 2, MPSDataTypeFloat16 }) orelse return false;
    const y_desc = objc.msg(?objc.Id, c_desc, "matrixDescriptorWithRows:columns:rowBytes:dataType:", .{ m, n, n * 2, MPSDataTypeFloat16 }) orelse return false;

    const x_alloc = objc.msg(?objc.Id, c_mat, "alloc", .{}) orelse return false;
    const x_mat = objc.msg(?objc.Id, x_alloc, "initWithBuffer:offset:descriptor:", .{ x_buf.id, x_off, x_desc }) orelse return false;
    defer objc.release(x_mat);

    const w_alloc = objc.msg(?objc.Id, c_mat, "alloc", .{}) orelse return false;
    const w_mat = objc.msg(?objc.Id, w_alloc, "initWithBuffer:offset:descriptor:", .{ w_buf.id, w_off, w_desc }) orelse return false;
    defer objc.release(w_mat);

    const y_alloc = objc.msg(?objc.Id, c_mat, "alloc", .{}) orelse return false;
    const y_mat = objc.msg(?objc.Id, y_alloc, "initWithBuffer:offset:descriptor:", .{ y_buf.id, y_off, y_desc }) orelse return false;
    defer objc.release(y_mat);

    const mm_alloc = objc.msg(?objc.Id, c_mm, "alloc", .{}) orelse return false;
    const mm = objc.msg(
        ?objc.Id,
        mm_alloc,
        "initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:",
        .{ device.id, false, true, m, n, k, @as(f64, 1.0), @as(f64, 0.0) },
    ) orelse return false;
    defer objc.release(mm);

    objc.msg(void, mm, "encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:", .{ cb.id, x_mat, w_mat, y_mat });
    return true;
}
