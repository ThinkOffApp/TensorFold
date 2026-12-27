//! The chat prompt from a JSON array of {"role", "content"} messages: the model folder's chat_template.jinja (or
//! tokenizer-compat/chat_template.jinja) rendered with the tokenizer's special tokens and per-request options.
const std = @import("std");
const template = @import("template");

pub const Span = template.Span;

fn resolveThinking(default: bool, option: ?std.json.Value) !bool {
    const value = option orelse return default;
    if (value != .bool) return error.InvalidChatMessages;
    return value.bool;
}

pub const RenderedPrompt = struct {
    s: []u8,
    spans: []template.Span,
    pub fn deinit(p: *RenderedPrompt, a: std.mem.Allocator) void {
        a.free(p.s);
        a.free(p.spans);
    }
};

pub fn renderMessages(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    return renderMode(a, io, dir, json, false);
}

pub fn renderMode(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8, thinking: bool) !RenderedPrompt {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const messages = try std.json.parseFromSlice(std.json.Value, temp, json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    const text = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(temp, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, temp, .limited(16 << 20))) |v| break :blk v else |_| {}
        }
        return error.NoChatTemplate;
    };
    const config_path = try std.fs.path.join(temp, &.{ dir, "tokenizer_config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, temp, .limited(16 << 20));
    const specials = try std.json.parseFromSlice(std.json.Value, temp, config, .{ .allocate = .alloc_always });
    var compiled = try template.compile(temp, text, null);
    defer compiled.deinit();
    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    // Inkling 2 turns thinking off with reasoning_effort "none". Qwen4's template refuses that value (xhigh, high, low
    // or off only) and every message failed with TemplateFailed, so only Inkling's template gets it.
    if (std.mem.indexOf(u8, text, "Thinking effort level") != null)
        try context.put(temp, "reasoning_effort", .{ .string = "none" });
    var tools: std.json.Value = .null;
    var enable_thinking = thinking;
    if (messages.value.array.items.len > 0) {
        const first = messages.value.array.items[0];
        if (first == .object) {
            tools = first.object.get("lab_tools") orelse .null;
            // The app omits this field for the original High and Off defaults.
            if (first.object.get("lab_reasoning_effort")) |effort| {
                if (effort != .string or
                    !(std.mem.eql(u8, effort.string, "low") or std.mem.eql(u8, effort.string, "xhigh")) or
                    std.mem.indexOf(u8, text, "reasoning_effort") == null or
                    std.mem.indexOf(u8, text, "Thinking effort level") != null)
                    return error.InvalidChatMessages;
                try context.put(temp, "reasoning_effort", effort);
            }
            // An explicit per-request false must override the engine's default. OR made a
            // recovery request unable to turn thinking off after a runaway thought.
            enable_thinking = try resolveThinking(enable_thinking, first.object.get("enable_thinking"));
        }
    }
    // The Qwen template renders reasoning_content itself, once, before content and tool_calls.
    try context.put(temp, "enable_thinking", .{ .bool = enable_thinking });
    const result = try template.renderMarked(temp, &compiled, messages.value, tools, .{ .object = context }, specials.value, true, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{ .s = own, .spans = try a.dupe(template.Span, result.spans) };
}

test "an explicit request can disable default thinking" {
    try std.testing.expect(try resolveThinking(true, .{ .bool = false }) == false);
    try std.testing.expect(try resolveThinking(false, .{ .bool = true }) == true);
    try std.testing.expect(try resolveThinking(true, null) == true);
}
