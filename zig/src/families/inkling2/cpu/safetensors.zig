//! Minimal zero-mmap safetensors pread loader for Inkling 2 Mini CPU (works on macOS and Linux/Android).
const std = @import("std");

pub const DType = enum { bf16, f32, u8, f8_e4m3 };

pub const TensorEntry = struct {
    shard: u16,
    dtype: DType,
    offset: u64, // absolute byte offset inside shard file
    bytes: usize,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    rank: u8 = 0,
};

pub const Store = struct {
    gpa: std.mem.Allocator,
    fds: std.ArrayList(std.posix.fd_t) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorEntry) = .empty,
    names: std.ArrayList([]u8) = .empty,

    pub fn open(gpa: std.mem.Allocator, dir: []const u8) !Store {
        var s: Store = .{ .gpa = gpa };
        errdefer s.deinit();

        // Collect all *.safetensors files in dir (sorted for determinism).
        var c_dir_buf: [1024]u8 = undefined;
        const c_dir = try std.fmt.bufPrint(&c_dir_buf, "{s}\x00", .{dir});
        const dp = std.c.opendir(@ptrCast(c_dir.ptr)) orelse return error.OpenDirFailed;
        defer _ = std.c.closedir(dp);

        var file_names: std.ArrayList([]u8) = .empty;
        defer {
            for (file_names.items) |n| gpa.free(n);
            file_names.deinit(gpa);
        }
        while (std.c.readdir(dp)) |ent| {
            const name_z: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(name_z);
            if (std.mem.endsWith(u8, name, ".safetensors")) {
                try file_names.append(gpa, try gpa.dupe(u8, name));
            }
        }
        if (file_names.items.len == 0) return error.NoSafetensorsFiles;
        std.mem.sort([]u8, file_names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        for (file_names.items, 0..) |fname, shard_idx| {
            var path_buf: [2048]u8 = undefined;
            const path_z = try std.fmt.bufPrint(&path_buf, "{s}/{s}\x00", .{ dir, fname });
            const fd = std.c.open(@ptrCast(path_z.ptr), .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.OpenShardFailed;
            try s.fds.append(gpa, @intCast(fd));

            // Disable OS page cache on macOS if desired for large files; on Linux we use pread directly.
            try s.parseHeader(@intCast(fd), @intCast(shard_idx));
        }
        return s;
    }

    pub fn deinit(s: *Store) void {
        for (s.fds.items) |fd| _ = std.c.close(fd);
        s.fds.deinit(s.gpa);
        s.tensors.deinit(s.gpa);
        for (s.names.items) |n| s.gpa.free(n);
        s.names.deinit(s.gpa);
    }

    pub fn setNoCache(s: *Store) void {
        if (@import("builtin").os.tag == .macos) {
            for (s.fds.items) |fd| _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        }
    }

    fn parseHeader(s: *Store, fd: std.posix.fd_t, shard: u16) !void {
        var hdr_len_bytes: [8]u8 = undefined;
        try preadExact(fd, &hdr_len_bytes, 0);
        const hdr_len = std.mem.readInt(u64, &hdr_len_bytes, .little);
        if (hdr_len == 0 or hdr_len > 64 * 1024 * 1024) return error.InvalidSafetensorsHeader;
        const hdr = try s.gpa.alloc(u8, @intCast(hdr_len));
        defer s.gpa.free(hdr);
        try preadExact(fd, hdr, 8);
        const data_base: u64 = 8 + hdr_len;

        var parsed = try std.json.parseFromSlice(std.json.Value, s.gpa, hdr, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensorsHeader;

        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) continue;
            const obj = kv.value_ptr.object;
            const dt_val = obj.get("dtype") orelse continue;
            if (dt_val != .string) continue;
            const dtype: DType = if (std.mem.eql(u8, dt_val.string, "BF16"))
                .bf16
            else if (std.mem.eql(u8, dt_val.string, "F32"))
                .f32
            else if (std.mem.eql(u8, dt_val.string, "U8"))
                .u8
            else if (std.mem.eql(u8, dt_val.string, "F8_E4M3"))
                .f8_e4m3
            else
                continue;

            const offs = obj.get("data_offsets") orelse continue;
            if (offs != .array or offs.array.items.len != 2) continue;
            const start: u64 = @intCast(offs.array.items[0].integer);
            const end: u64 = @intCast(offs.array.items[1].integer);

            var shape: [4]usize = .{ 0, 0, 0, 0 };
            var rank: u8 = 0;
            if (obj.get("shape")) |sh| if (sh == .array) {
                rank = @intCast(@min(sh.array.items.len, 4));
                for (0..rank) |i| shape[i] = @intCast(sh.array.items[i].integer);
            };

            const dup = try s.gpa.dupe(u8, name);
            try s.names.append(s.gpa, dup);
            try s.tensors.put(s.gpa, dup, .{
                .shard = shard,
                .dtype = dtype,
                .offset = data_base + start,
                .bytes = @intCast(end - start),
                .shape = shape,
                .rank = rank,
            });
        }
    }

    pub fn get(s: *const Store, name: []const u8) !TensorEntry {
        return s.tensors.get(name) orelse error.MissingTensor;
    }

    pub fn has(s: *const Store, name: []const u8) bool {
        return s.tensors.contains(name);
    }

    pub fn readSlice(s: *const Store, entry: TensorEntry, rel_off: u64, dst: []u8) !void {
        try preadExact(s.fds.items[entry.shard], dst, entry.offset + rel_off);
    }

    pub fn loadAlloc(s: *const Store, comptime T: type, name: []const u8) ![]T {
        const entry = try s.get(name);
        if (entry.bytes % @sizeOf(T) != 0) return error.TensorSizeMismatch;
        const count = entry.bytes / @sizeOf(T);
        const buf = try s.gpa.alloc(T, count);
        errdefer s.gpa.free(buf);
        try preadExact(s.fds.items[entry.shard], std.mem.sliceAsBytes(buf), entry.offset);
        return buf;
    }

    pub fn loadFmt(s: *const Store, comptime T: type, comptime fmt: []const u8, args: anytype) ![]T {
        var nbuf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&nbuf, fmt, args);
        return s.loadAlloc(T, name);
    }

    pub fn getFmt(s: *const Store, comptime fmt: []const u8, args: anytype) !TensorEntry {
        var nbuf: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&nbuf, fmt, args);
        return s.get(name);
    }
};

pub fn preadExact(fd: std.posix.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (n < 0) return error.PreadFailed;
        if (n == 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}
