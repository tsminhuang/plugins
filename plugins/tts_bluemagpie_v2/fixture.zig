//! The fixture reader of the tests: a fixture file of `tools/fixtures_*.py` is one JSON object whose tensors are
//! nested lists. Pure Zig with no MLX, so every file can replay one under `zig build test`.

const std = @import("std");

pub const Error = error{ OutOfMemory, BadFixture };

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// The path in `BLUEMAGPIE_V2_<NAME>_FIXTURE`, when a test has its fixture.
pub fn fixturePath(comptime name: []const u8) ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_" ++ name ++ "_FIXTURE") orelse return null;
    return std.mem.span(z);
}

/// A tensor of a fixture: its numbers row-major and its shape.
pub const Tensor = struct {
    data: []const f32,
    shape: []const usize,

    pub fn size(t: Tensor) usize {
        var n: usize = 1;
        for (t.shape) |d| n *= d;
        return n;
    }
};

/// A parsed fixture. `tensor` reads a nested list of the root object, or of the object under `section`
/// (`"inputs"`, `"outputs"`) when one is given.
pub const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    root: std.json.Value,

    pub fn parse(parent: std.mem.Allocator, json: []const u8) Error!Fixture {
        var fx = Fixture{ .arena = std.heap.ArenaAllocator.init(parent), .root = .null };
        errdefer fx.arena.deinit();
        fx.root = try decode(fx.arena.allocator(), json);
        return fx;
    }

    pub fn open(parent: std.mem.Allocator, path: []const u8) Error!Fixture {
        var fx = Fixture{ .arena = std.heap.ArenaAllocator.init(parent), .root = .null };
        errdefer fx.arena.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadFixture;
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        const body = rs.interface.allocRemaining(fx.arena.allocator(), .limited(1 << 30)) catch return error.BadFixture;
        fx.root = try decode(fx.arena.allocator(), body);
        return fx;
    }

    fn decode(a: std.mem.Allocator, json: []const u8) Error!std.json.Value {
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.BadFixture;
        if (v != .object) return error.BadFixture;
        return v;
    }

    pub fn deinit(fx: *Fixture) void {
        fx.arena.deinit();
    }

    pub fn tensor(fx: *Fixture, section: ?[]const u8, name: []const u8) Error!Tensor {
        return flatten(fx.arena.allocator(), try fx.member(section, name));
    }

    pub fn number(fx: *const Fixture, section: ?[]const u8, name: []const u8) Error!f32 {
        return switch (try fx.member(section, name)) {
            .integer => |i| @floatFromInt(i),
            .float => |f| @floatCast(f),
            else => error.BadFixture,
        };
    }

    pub fn integer(fx: *const Fixture, section: ?[]const u8, name: []const u8) Error!i64 {
        return switch (try fx.member(section, name)) {
            .integer => |i| i,
            .float => |f| if (@floor(f) == f) @intFromFloat(f) else error.BadFixture,
            else => error.BadFixture,
        };
    }

    /// The string `name` of the root object, or of the object under `section` when given.
    pub fn text(fx: *const Fixture, section: ?[]const u8, name: []const u8) Error![]const u8 {
        return switch (try fx.member(section, name)) {
            .string => |s| s,
            else => error.BadFixture,
        };
    }

    /// The array `name` of the root object, or of the object under `section` when given: for a list of cases.
    pub fn list(fx: *const Fixture, section: ?[]const u8, name: []const u8) Error![]std.json.Value {
        return switch (try fx.member(section, name)) {
            .array => |items| items.items,
            else => error.BadFixture,
        };
    }

    /// The value `key` of an object, for a case of a list.
    pub fn at(v: std.json.Value, key: []const u8) Error!std.json.Value {
        if (v != .object) return error.BadFixture;
        return v.object.get(key) orelse error.BadFixture;
    }

    fn member(fx: *const Fixture, section: ?[]const u8, key: []const u8) Error!std.json.Value {
        var v = fx.root;
        if (section) |s| v = try at(v, s);
        return at(v, key);
    }
};

/// A nested list read row-major, its shape taken from the first element at each depth and checked on the rest.
/// Integers are tensors too (token ids), stored as f32.
pub fn flatten(a: std.mem.Allocator, v: std.json.Value) Error!Tensor {
    var shape: std.ArrayList(usize) = .empty;
    var data: std.ArrayList(f32) = .empty;
    var depth: usize = 0;
    try walk(a, &shape, &data, &depth, v);
    return .{ .data = try data.toOwnedSlice(a), .shape = try shape.toOwnedSlice(a) };
}

fn walk(a: std.mem.Allocator, shape: *std.ArrayList(usize), data: *std.ArrayList(f32), depth: *usize, v: std.json.Value) Error!void {
    switch (v) {
        .integer => |i| try data.append(a, @floatFromInt(i)),
        .float => |f| try data.append(a, @floatCast(f)),
        .array => |items| {
            if (depth.* == shape.items.len) {
                try shape.append(a, items.items.len);
            } else if (shape.items[depth.*] != items.items.len) {
                return error.BadFixture; // ragged
            }
            depth.* += 1;
            for (items.items) |item| try walk(a, shape, data, depth, item);
            depth.* -= 1;
        },
        else => return error.BadFixture,
    }
}

pub fn maxAbs(x: []const f32, y: []const f32) f32 {
    std.debug.assert(x.len == y.len);
    var m: f32 = 0;
    for (x, y) |a_, b_| m = @max(m, @abs(a_ - b_));
    return m;
}

pub fn peak(x: []const f32) f32 {
    var m: f32 = 0;
    for (x) |v| m = @max(m, @abs(v));
    return m;
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 fixture: a tensor is read row-major with its shape; a ragged or missing one is refused" {
    const a = testing.allocator;
    var fx = try Fixture.parse(a, "{\"inputs\":{\"x\":[[1,2,3],[4,5,6]],\"ids\":[7,8]},\"steps\":8,\"rate\":2.5,\"name\":\"flow\",\"cases\":[{\"k\":1},{\"k\":2}]}");
    defer fx.deinit();
    const x = try fx.tensor("inputs", "x");
    try testing.expectEqualSlices(usize, &.{ 2, 3 }, x.shape);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, x.data);
    try testing.expectEqual(@as(usize, 6), x.size());
    const ids = try fx.tensor("inputs", "ids");
    try testing.expectEqualSlices(f32, &.{ 7, 8 }, ids.data);
    const t = try fx.tensor(null, "rate");
    try testing.expectEqual(@as(usize, 0), t.shape.len);
    try testing.expectEqual(@as(f32, 2.5), t.data[0]);
    try testing.expectEqual(@as(i64, 8), try fx.integer(null, "steps"));
    try testing.expectEqualStrings("flow", try fx.text(null, "name"));
    const cases = try fx.list(null, "cases");
    try testing.expectEqual(@as(usize, 2), cases.len);
    try testing.expectEqual(@as(i64, 2), switch (try Fixture.at(cases[1], "k")) {
        .integer => |i| i,
        else => return error.TestUnexpectedResult,
    });
    try testing.expectEqual(@as(f32, 0), maxAbs(&.{ 1, -2 }, &.{ 1, -2 }));
    try testing.expectEqual(@as(f32, 4), peak(&.{ 1, -4, 2 }));
    try testing.expectError(error.BadFixture, fx.tensor("inputs", "nope"));
    try testing.expectError(error.BadFixture, fx.tensor("outputs", "x"));
    var ragged = try Fixture.parse(a, "{\"x\":[[1,2],[3]]}");
    defer ragged.deinit();
    try testing.expectError(error.BadFixture, ragged.tensor(null, "x"));
    try testing.expectError(error.BadFixture, Fixture.parse(a, "[1,2]"));
    var typed = try Fixture.parse(a, "{\"x\":\"a\"}");
    defer typed.deinit();
    try testing.expectError(error.BadFixture, typed.tensor(null, "x"));
}
