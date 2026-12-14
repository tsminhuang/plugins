//! The flow renderer's guidance plan: everything the release decides about a step before a tensor is touched.
//!
//! `model_v2.parse_guidance` and `guidance_at` (`renderer-v2/model_v2.py:164-196`) read a number, a
//! `linear:START:END` or an `interval:SCALE:LO:HI` schedule into one guidance per Euler step; `tail_weights`
//! (`renderer-v5/engine.py:141-155`) marks the last `TAIL_GUIDANCE[1]` seconds of speech before a phrase end and
//! the first `TAIL_AFTER` of that pause, and `Engine.guide` (`:849-855`) lowers the guidance on the frames it
//! marks (`TAIL_GUIDANCE = (scale, seconds)`, `:66-73`). `plan` composes the two into one guidance row per step:
//! a scalar, or one value per latent frame.
//!
//! No MLX here: this file is imported by `flow.zig` and tested on its own, with and without the fixture.

const std = @import("std");

/// What `model_v2.parse_guidance` accepts (`renderer-v2/model_v2.py:164-176`): a number, `linear:START:END` or
/// `interval:SCALE:LO:HI`; a list is one value per step (`guidance_at`'s fourth form, `:193-195`).
pub const Guidance = union(enum) {
    constant: f32,
    linear: struct { from: f32, to: f32 },
    interval: struct { scale: f32, lo: f32, hi: f32 },
    list: []const f32,
};

pub const GuidanceError = error{BadGuidance};

/// `parse_guidance` (`renderer-v2/model_v2.py:164-176`): a number, `linear:START:END`, or `interval:SCALE:LO:HI`.
pub fn parseGuidance(text: []const u8) GuidanceError!Guidance {
    const s = std.mem.trim(u8, text, " \t\r\n");
    var it = std.mem.splitScalar(u8, s, ':');
    const kind = it.next() orelse return error.BadGuidance;
    var rest: [3][]const u8 = undefined;
    var n: usize = 0;
    while (it.next()) |part| {
        if (n == rest.len) return error.BadGuidance;
        rest[n] = part;
        n += 1;
    }
    if (n == 0) return .{ .constant = try number(kind) };
    if (std.mem.eql(u8, kind, "linear")) {
        if (n != 2) return error.BadGuidance;
        return .{ .linear = .{ .from = try number(rest[0]), .to = try number(rest[1]) } };
    }
    if (std.mem.eql(u8, kind, "interval")) {
        if (n != 3) return error.BadGuidance;
        return .{ .interval = .{ .scale = try number(rest[0]), .lo = try number(rest[1]), .hi = try number(rest[2]) } };
    }
    return error.BadGuidance;
}

fn number(text: []const u8) GuidanceError!f32 {
    return std.fmt.parseFloat(f32, std.mem.trim(u8, text, " \t\r\n")) catch error.BadGuidance;
}

/// The guidance of Euler step `k` of `steps` (`guidance_at`, `renderer-v2/model_v2.py:178-196`), the step starting
/// at `t = k / steps`: a constant; `linear` interpolates from the first step to the last; `interval` is `scale` on
/// the steps with `lo <= t < hi` and 1 elsewhere. Arithmetic in f64 as the reference's, rounded to the f32 a
/// tensor scalar carries.
pub fn guidanceAt(spec: Guidance, k: usize, steps: usize) GuidanceError!f32 {
    if (steps == 0) return error.BadGuidance;
    switch (spec) {
        .constant => |v| return v,
        .linear => |l| {
            if (steps < 2) return l.from;
            const from: f64 = l.from;
            const to: f64 = l.to;
            const kf: f64 = @floatFromInt(k);
            return @floatCast(from + (to - from) * kf / @as(f64, @floatFromInt(steps - 1)));
        },
        .interval => |iv| {
            const t = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(steps));
            return if (iv.lo <= t and t < iv.hi) iv.scale else 1.0;
        },
        .list => |xs| return if (k < xs.len) xs[k] else error.BadGuidance,
    }
}

/// One unit of the timing plan as `tail_weights` reads it (`renderer-v5/engine.py:145-151`): its length in 10 ms
/// ticks and whether it is a pause.
pub const Unit = struct { ticks: i32, silence: bool };

/// `TAIL_GUIDANCE` and its constants (`renderer-v5/engine.py:66-73`). The defaults are the Mandarin release's;
/// Taiwanese sets the rule off with `tail = null` in `plan` (`TAIL_GUIDANCE_NAN = None`, `:71`).
pub const TailRule = struct {
    seconds: f64 = 0.2,
    after_ticks: i32 = 10,
    ramp_ticks: i32 = 4,
    min_pause_ticks: i32 = 12,
};

/// `tail_weights` (`renderer-v5/engine.py:141-155`): 1 on the last `seconds` of speech before a phrase end and the
/// first `after_ticks` of that pause, ramped over `ramp_ticks`, averaged from the 100 Hz tick grid to `frames`
/// 50 Hz frames. A phrase end is a pause of at least `min_pause_ticks` ticks, the pause that ends the chunk, or
/// the chunk's end; a chunk that ends in a tail stays at 1 (the reference's edge padding).
pub fn tailWeights(a: std.mem.Allocator, units: []const Unit, frames: usize, rule: TailRule) error{OutOfMemory}![]f32 {
    var total: usize = 0;
    for (units) |u| total += @intCast(@max(u.ticks, 0));

    const ticks = try a.alloc(f32, total);
    defer a.free(ticks);
    @memset(ticks, 0);
    // `round(seconds * 100)`; a .5 tie is not reachable from the 0.01 s grid the engine passes.
    const lead: i32 = @intFromFloat(@round(rule.seconds * 100.0));
    const n: i64 = @intCast(units.len);
    var end: i64 = 0;
    for (units, 0..) |u, i| {
        end += u.ticks;
        if (u.silence) continue;
        if (i + 1 < units.len and !units[i + 1].silence) continue;
        const ends_chunk = @as(i64, @intCast(i)) + 1 >= n - 1;
        const long_pause = i + 1 < units.len and units[i + 1].ticks >= rule.min_pause_ticks;
        if (!(ends_chunk or long_pause)) continue;
        const lo: usize = @intCast(@max(0, end - lead));
        const hi: usize = @intCast(@min(@as(i64, @intCast(total)), end + rule.after_ticks));
        if (hi > lo) @memset(ticks[lo..hi], 1);
    }

    // `np.convolve(np.pad(m, ramp, 'edge'), ones(ramp) / ramp, 'same')[ramp:-ramp]`: a box of `ramp` taps of the
    // full convolution, which 'same' centres at `(ramp - 1) / 2`.
    var boxed: []f32 = &.{};
    defer if (boxed.len > 0) a.free(boxed);
    var ramp: []const f32 = ticks;
    const r: usize = @intCast(@max(rule.ramp_ticks, 0));
    if (r > 1 and total > 0) {
        boxed = try a.alloc(f32, total);
        const shift = (r - 1) / 2;
        const scale = 1.0 / @as(f32, @floatFromInt(r));
        for (boxed, 0..) |*v, i| {
            var acc: f32 = 0;
            for (0..r) |d| {
                const j: usize = shift + i + 1 + d;
                acc += ticks[if (j < r) 0 else @min(j - r, total - 1)];
            }
            v.* = acc * scale;
        }
        ramp = boxed;
    }

    const out = try a.alloc(f32, frames);
    for (out, 0..) |*v, i| {
        const lo = if (2 * i < ramp.len) ramp[2 * i] else 0;
        const hi = if (2 * i + 1 < ramp.len) ramp[2 * i + 1] else 0;
        v.* = 0.5 * (lo + hi);
    }
    return out;
}

/// One Euler step's guidance: the same value on every frame, or one value per latent frame with the tail rule
/// (`renderer-v5/engine.py:849-855`: `g + (min(tail scale, g) - g) * w`).
pub const Row = union(enum) {
    uniform: f32,
    frames: []const f32,
};

/// `TAIL_GUIDANCE`: the lowered scale and the per-frame weights of `tailWeights`.
pub const Tail = struct { scale: f32, frames: []const f32 };

/// One guidance row per Euler step, the tail rule applied to that step's guidance. `tail = null` is the release
/// default (`TAIL_GUIDANCE = None`, `renderer-v5/engine.py:71`) and gives uniform rows.
pub fn plan(a: std.mem.Allocator, spec: Guidance, steps: usize, tail: ?Tail) (GuidanceError || error{OutOfMemory})![]Row {
    const rows = try a.alloc(Row, steps);
    errdefer a.free(rows);
    var built: usize = 0;
    errdefer for (rows[0..built]) |row| switch (row) {
        .frames => |w| a.free(w),
        .uniform => {},
    };
    while (built < steps) : (built += 1) {
        const scale = try guidanceAt(spec, built, steps);
        if (tail) |t| {
            const low = @min(t.scale, scale);
            if (low != scale) {
                const frames = try a.alloc(f32, t.frames.len);
                for (frames, t.frames) |*v, w| v.* = scale + (low - scale) * w;
                rows[built] = .{ .frames = frames };
                continue;
            }
        }
        rows[built] = .{ .uniform = scale };
    }
    return rows;
}

/// Frees the rows `plan` built, including their per-frame slices.
pub fn planDeinit(a: std.mem.Allocator, rows: []Row) void {
    for (rows) |row| switch (row) {
        .frames => |w| a.free(w),
        .uniform => {},
    };
    a.free(rows);
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 flow_plan: the guidance strings, their steps and the tail rule" {
    const a = testing.allocator;
    const constant = try parseGuidance(" 2.5 ");
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(constant, 0, 8));
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(constant, 7, 8));

    // `linear:2.5:1.1` is 2.5 at step 0 and 1.1 at the last step, linear in between (`model_v2.py:185-187`).
    const linear = try parseGuidance("linear:2.5:1.1");
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(linear, 0, 8));
    try testing.expectEqual(@as(f32, 1.1), try guidanceAt(linear, 7, 8));
    try testing.expectApproxEqAbs(@as(f32, 2.5 + (1.1 - 2.5) * 3.0 / 7.0), try guidanceAt(linear, 3, 8), 1e-6);
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(linear, 5, 1));

    // `interval:2.5:0.25:0.75`: 2.5 on the steps with 0.25 <= t < 0.75 and 1 elsewhere (`:189-191`).
    const interval = try parseGuidance("interval:2.5:0.25:0.75");
    try testing.expectEqual(@as(f32, 1.0), try guidanceAt(interval, 1, 8)); // t = 0.125
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(interval, 2, 8)); // t = 0.25
    try testing.expectEqual(@as(f32, 2.5), try guidanceAt(interval, 5, 8)); // t = 0.625
    try testing.expectEqual(@as(f32, 1.0), try guidanceAt(interval, 6, 8)); // t = 0.75

    try testing.expectError(error.BadGuidance, parseGuidance("linear:2.5"));
    try testing.expectError(error.BadGuidance, parseGuidance("interval:2.5:0.25"));
    try testing.expectError(error.BadGuidance, parseGuidance("cubic:1:2"));
    try testing.expectError(error.BadGuidance, parseGuidance("two"));

    // 60 tick vowel, 14 tick pause, 30 tick vowel, 12 tick pause, 8 tick vowel, 40 tick silence (the chunk end).
    const units = [_]Unit{
        .{ .ticks = 60, .silence = false }, .{ .ticks = 14, .silence = true },
        .{ .ticks = 30, .silence = false }, .{ .ticks = 12, .silence = true },
        .{ .ticks = 8, .silence = false },  .{ .ticks = 40, .silence = true },
    };
    const w = try tailWeights(a, &units, 82, .{});
    defer a.free(w);
    // 164 ticks of 10 ms over 82 frames of 20 ms. The pauses are at least 12 ticks, so every vowel before one ends
    // a phrase, and the last vowel ends the chunk: the tail starts 20 ticks (10 frames) before each pause.
    // Each phrase end keeps guidance on its last 20 ticks (10 frames) and 10 ticks of the pause; the 4-tick box
    // ramps both edges, so the last frame of a marked run and the first frame after it are partial.
    try testing.expectEqual(@as(f32, 0), w[0]);
    try testing.expectEqual(@as(f32, 1), w[30]);
    try testing.expectEqual(@as(f32, 0), w[38]);
    try testing.expectEqual(@as(f32, 1), w[60]);
    try testing.expectEqual(@as(f32, 0), w[81]);

    // With the tail rule rows are per frame only where the weights lower the guidance.
    const rows = try plan(a, constant, 2, .{ .scale = 1.0, .frames = w });
    defer planDeinit(a, rows);
    try testing.expectEqual(std.meta.activeTag(rows[0]), .frames);
    switch (rows[0]) {
        .frames => |f| {
            try testing.expectEqual(@as(f32, 2.5), f[0]);
            var low: f32 = 2.5;
            for (f) |v| low = @min(low, v);
            try testing.expectEqual(@as(f32, 1.0), low);
        },
        .uniform => unreachable,
    }
    // A tail scale at or above the guidance leaves every row uniform (`engine.py:853`).
    const same = try plan(a, constant, 2, .{ .scale = 2.5, .frames = w });
    defer planDeinit(a, same);
    try testing.expectEqual(std.meta.activeTag(same[0]), .uniform);
}

// ── the fixture (a case list of the reference's own numbers), read with std.json only ──

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn fixturePath() ?[]const u8 {
    const z = getenv("BLUEMAGPIE_V2_FLOW_FIXTURE") orelse return null;
    return std.mem.span(z);
}

const Json = struct {
    arena: std.heap.ArenaAllocator,
    root: std.json.Value,

    fn open(a: std.mem.Allocator, path: []const u8) !Json {
        var j = Json{ .arena = std.heap.ArenaAllocator.init(a), .root = .null };
        errdefer j.arena.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadFixture;
        defer f.close(io);
        var buf: [1 << 16]u8 = undefined;
        var r = f.reader(io, &buf);
        const body = r.interface.allocRemaining(j.arena.allocator(), .limited(1 << 30)) catch return error.BadFixture;
        j.root = std.json.parseFromSliceLeaky(std.json.Value, j.arena.allocator(), body, .{}) catch return error.BadFixture;
        if (j.root != .object) return error.BadFixture;
        return j;
    }

    fn deinit(j: *Json) void {
        j.arena.deinit();
    }

    fn cases(j: *const Json, key: []const u8) ![]std.json.Value {
        return arrayOf(try at(j.root, key));
    }
};

fn at(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn arrayOf(v: std.json.Value) ![]std.json.Value {
    return switch (v) {
        .array => |a| a.items,
        else => error.BadFixture,
    };
}

fn numberAt(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => error.BadFixture,
    };
}

fn numberOf(v: std.json.Value, key: []const u8) !f64 {
    return numberAt(try at(v, key));
}

fn integerOf(v: std.json.Value, key: []const u8) !i64 {
    return switch (try at(v, key)) {
        .integer => |i| i,
        .float => |x| if (@floor(x) == x) @intFromFloat(x) else error.BadFixture,
        else => error.BadFixture,
    };
}

fn textOf(v: std.json.Value, key: []const u8) ![]const u8 {
    return switch (try at(v, key)) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

/// A flat number list, as the fixture writes a tensor of one row or a schedule.
fn numbers(a: std.mem.Allocator, v: std.json.Value) ![]f32 {
    const list = try arrayOf(v);
    const out = try a.alloc(f32, list.len);
    for (out, list) |*o, x| o.* = @floatCast(try numberAt(x));
    return out;
}

// BLUEMAGPIE_V2_FLOW_FIXTURE=<a directory made by tools/fixtures_flow.py>/flow.json
test "tts_bluemagpie_v2 flow_plan: the schedules and the tail rule replay the reference's cases" {
    const path = fixturePath() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try Json.open(a, path);
    defer fx.deinit();

    for (try fx.cases("guidance")) |case| {
        const spec = try parseGuidance(try textOf(case, "spec"));
        const steps: usize = @intCast(try integerOf(case, "steps"));
        const want = try numbers(a, try at(case, "values"));
        defer a.free(want);
        try testing.expectEqual(steps, want.len);
        for (want, 0..) |v, k| try testing.expectApproxEqAbs(v, try guidanceAt(spec, k, steps), 1e-6);
    }

    for (try fx.cases("tail")) |case| {
        const ticks = try numbers(a, try at(case, "ticks"));
        defer a.free(ticks);
        const silence = try numbers(a, try at(case, "silence"));
        defer a.free(silence);
        try testing.expectEqual(ticks.len, silence.len);
        const units = try a.alloc(Unit, ticks.len);
        defer a.free(units);
        for (units, ticks, silence) |*u, t, s| u.* = .{ .ticks = @intFromFloat(t), .silence = s != 0 };
        const frames: usize = @intCast(try integerOf(case, "frames"));
        const rule = TailRule{
            .seconds = try numberOf(case, "seconds"),
            .after_ticks = @intFromFloat(try numberOf(case, "after_ticks")),
            .ramp_ticks = @intFromFloat(try numberOf(case, "ramp")),
            .min_pause_ticks = @intFromFloat(try numberOf(case, "min_pause")),
        };
        const got = try tailWeights(a, units, frames, rule);
        defer a.free(got);
        const want = try numbers(a, try at(case, "weights"));
        defer a.free(want);
        try testing.expectEqual(frames, got.len);
        try testing.expectEqual(want.len, got.len);
        var worst: f32 = 0;
        for (got, want) |x, y| worst = @max(worst, @abs(x - y));
        try testing.expect(worst <= 1e-6);
    }

    for (try fx.cases("plans")) |case| {
        const spec = try parseGuidance(try textOf(case, "spec"));
        const steps: usize = @intCast(try integerOf(case, "steps"));
        var tail: ?Tail = null;
        var weights: []f32 = &.{};
        defer a.free(weights);
        if (case != .object) return error.BadFixture;
        if (case.object.get("tail") != null) {
            weights = try numbers(a, try at(case, "tail"));
            tail = .{ .scale = @floatCast(try numberOf(case, "tail_scale")), .frames = weights };
        }
        const rows = try plan(a, spec, steps, tail);
        defer planDeinit(a, rows);
        const want = try arrayOf(try at(case, "rows"));
        try testing.expectEqual(steps, want.len);
        for (want, rows) |v, row| switch (v) {
            .integer, .float => switch (row) {
                .uniform => |u| try testing.expectApproxEqAbs(@as(f32, @floatCast(try numberAt(v))), u, 1e-6),
                .frames => return error.BadFixture,
            },
            .array => |list| switch (row) {
                .frames => |w| {
                    try testing.expectEqual(list.items.len, w.len);
                    for (list.items, w) |x, y| try testing.expectApproxEqAbs(@as(f32, @floatCast(try numberAt(x))), y, 1e-6);
                },
                .uniform => return error.BadFixture,
            },
            else => return error.BadFixture,
        };
    }
}
