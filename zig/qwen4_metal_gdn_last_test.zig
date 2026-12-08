//! Root entry for `zig build test-qwen4-metal-gdn-last` (package root at `zig/`).
test {
    _ = @import("tests/qwen4/metal_gdn_last_test.zig");
}
