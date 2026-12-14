//! The prompt Barbet is called on, as pure bytes: the release's `chat_template.jinja` rendered the way V2 renders it
//! (`renderer-v5/engine.py:225,269`) — bos, the optional system turn, the user turn, then the assistant channel that
//! `add_generation_prompt=True` appends. No MLX and no weights, so `zig build test` can run these tests.
//!
//! The template is one line of jinja:
//! `{{ bos_token }}{% for m in messages %}{{role_marker}}{{ m.content }}{% if m.role == 'assistant' %}{{ eos_token }}{% else %}{{ '\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant_channel|>' }}{% endif %}`

const std = @import("std");

/// `<s>[<|system|>description\n]<|user_channel|>text\n<|assistant_channel|>`. An empty description is no
/// description: the engine's `if description:` (`renderer-v5/engine.py:700`) is a truthiness test. The text is
/// inserted verbatim — the template escapes nothing. The caller owns the bytes.
pub fn renderPrompt(a: std.mem.Allocator, description: ?[]const u8, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "<s>");
    if (description) |d| if (d.len != 0) {
        try out.appendSlice(a, "<|system|>");
        try out.appendSlice(a, d);
        try out.appendSlice(a, "\n");
    };
    try out.appendSlice(a, "<|user_channel|>");
    try out.appendSlice(a, text);
    try out.appendSlice(a, "\n<|assistant_channel|>");
    return out.toOwnedSlice(a);
}

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "tts_bluemagpie_v2 barbet_plan: renderPrompt reproduces the release chat template" {
    const a = testing.allocator;
    const plain = try renderPrompt(a, null, "你好");
    defer a.free(plain);
    try testing.expectEqualStrings("<s><|user_channel|>你好\n<|assistant_channel|>", plain);
    const described = try renderPrompt(a, "低沉男聲", "你好");
    defer a.free(described);
    try testing.expectEqualStrings("<s><|system|>低沉男聲\n<|user_channel|>你好\n<|assistant_channel|>", described);
    const empty = try renderPrompt(a, "", "你好");
    defer a.free(empty);
    try testing.expectEqualStrings(plain, empty);
}

test "tts_bluemagpie_v2 barbet_plan: every prompt the fixture recorded is what renderPrompt makes" {
    const z = getenv("BLUEMAGPIE_V2_BARBET_FIXTURE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const file = std.Io.Dir.openFileAbsolute(io, std.mem.span(z), .{}) catch return error.SkipZigTest;
    defer file.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = file.reader(io, &rb);
    const body = try rs.interface.allocRemaining(a, .limited(1 << 30));
    defer a.free(body);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{});
    const cases = switch (root.object.get("cases") orelse return error.BadFixture) {
        .array => |items| items,
        else => return error.BadFixture,
    };
    var seen: usize = 0;
    for (cases.items) |case| {
        const obj = case.object;
        const desc: ?[]const u8 = switch (obj.get("description") orelse return error.BadFixture) {
            .null => null,
            .string => |s| s,
            else => return error.BadFixture,
        };
        const want = try string(obj, "prompt");
        const got = try renderPrompt(a, desc, try string(obj, "text"));
        defer a.free(got);
        try testing.expectEqualStrings(want, got);
        seen += 1;
    }
    try testing.expect(seen >= 7);
}

fn string(obj: std.json.ObjectMap, name: []const u8) ![]const u8 {
    return switch (obj.get(name) orelse return error.BadFixture) {
        .string => |s| s,
        else => error.BadFixture,
    };
}
