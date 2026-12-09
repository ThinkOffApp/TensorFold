//! Where a forward leaves its rows' residual streams as they are before the final mixer, for a reader on the host
//! (the MTP head reads them: TF_QWEN4_MTP, TF_QWEN4_MTP_MEASURE). An engine has none unless asked; with one, each forward adds
//! one device copy of rows x streams x hidden BF16 values and no kernel changes what it computes.
pub fn Tap(comptime B: type) type {
    return struct {
        const Self = @This();
        buffer: B.Buffer,
        /// Rows the buffer holds, and one row's bytes.
        capacity: usize,
        row_bytes: usize,
        /// Rows appended since the reader last set this to 0; they are the reader's after the backend drains.
        rows: usize = 0,

        pub fn open(b: *B, capacity: usize, row_bytes: usize) !Self {
            return .{ .buffer = try b.allocate(capacity * row_bytes), .capacity = capacity, .row_bytes = row_bytes };
        }
        /// Queues the copy of `rows` rows at `offset` of `from` behind what already computes them.
        pub fn append(t: *Self, b: *B, from: B.Buffer, offset: usize, rows: usize) !void {
            if (rows > t.capacity - t.rows) return error.Qwen4StreamsTapFull;
            try b.copy(t.buffer, t.rows * t.row_bytes, from, offset, rows * t.row_bytes);
            t.rows += rows;
        }
    };
}
