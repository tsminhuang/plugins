//! The 100 Hz control cells of a BlueMagpie-TTS V2 timing plan, MLX-free (`renderer-v5/gen_v5.py:37-48`).
//!
//! One cell per 10 ms: the phone's row id, its language id (1 zh-TW, 2 nan-TW sound unit, 3 en), tone, stress, the
//! unit it belongs to, and 8 scalars — phase inside the unit, elapsed s, remaining s, last-cell flag, pressure+/-, and
//! two validity flags that inference leaves at zero (`gen_v5.py:41-42`). `score.zig` turns the cells into the
//! renderer's `hard`; the file is separate so its replay runs with no device under `zig build test`.

const std = @import("std");

pub const Error = error{ OutOfMemory, BadControls };

/// One unit of the timing plan: a phone symbol, its length in 10 ms ticks, and its stress label (0 = unspecified).
pub const Unit = struct { symbol: []const u8, ticks: u32, stress: u32 = 0 };

/// `symbol -> phone row`. The release's 614-row table ships in the pack; only ids are needed here.
pub const Vocab = std.StringHashMapUnmanaged(u32);

/// One utterance's control batch, flat (`[T]`, `[T*8]`): what `gen_v5.controls` returns as `[1, T]` tensors.
pub const Cells = struct {
    /// Cells at 100 Hz; 37 ticks means 19 flow frames (the odd cell is padded inside the score stack's fold).
    ticks: usize,
    phones: []i32,
    languages: []i32,
    tones: []i32,
    stress: []i32,
    /// `[ticks, 8]`: phase in the unit, elapsed s, remaining s, last-cell flag, then pressure+/- and 2 flags.
    scalars: []f32,
    /// Unit index of each cell, the bridge's plan before it is subsampled to 50 Hz.
    units: []i32,
    /// Every cell of a plan is real; `latent` is `ticks / 2` long (`gen_v5.py:45-46`).
    mask: []u8,
    latent: []u8,
    /// `barbet_lengths`: the states are one row per unit (`gen_v5.py:46`).
    barbet_units: u32,

    pub fn deinit(self: *Cells, a: std.mem.Allocator) void {
        a.free(self.phones);
        a.free(self.languages);
        a.free(self.tones);
        a.free(self.stress);
        a.free(self.scalars);
        a.free(self.units);
        a.free(self.mask);
        a.free(self.latent);
    }
};

/// `gen_v5.controls`: units of ticks -> one cell per 10 ms with the values the score encoder reads. Tones stay 0 and
/// scalars 4-7 stay 0 because inference fills pressure and validity with zeros (`gen_v5.py:43`).
pub fn cells(a: std.mem.Allocator, units: []const Unit, vocab: *const Vocab) Error!Cells {
    var n: usize = 0;
    for (units) |u| n += u.ticks;

    var out = Cells{
        .ticks = n,
        .phones = try a.alloc(i32, n),
        .languages = try a.alloc(i32, n),
        .tones = try a.alloc(i32, n),
        .stress = try a.alloc(i32, n),
        .scalars = try a.alloc(f32, n * 8),
        .units = try a.alloc(i32, n),
        .mask = try a.alloc(u8, n),
        .latent = try a.alloc(u8, n / 2),
        .barbet_units = @intCast(units.len),
    };
    errdefer out.deinit(a);
    @memset(out.mask, 1);
    @memset(out.latent, 1);
    @memset(out.tones, 0);

    var at: usize = 0;
    for (units, 0..) |u, ui| {
        if (u.stress > 3) return error.BadControls; // score.stress.weight has 4 rows
        const id = vocab.get(u.symbol) orelse return error.BadControls;
        const language: i32 = if (std.mem.startsWith(u8, u.symbol, "en_"))
            3
        else if (std.mem.startsWith(u8, u.symbol, "nan_"))
            2
        else
            1;
        const d: f64 = @floatFromInt(u.ticks);
        for (0..u.ticks) |k| {
            const j: f64 = @floatFromInt(k);
            out.phones[at] = @intCast(id);
            out.languages[at] = language;
            out.stress[at] = @intCast(u.stress);
            out.units[at] = @intCast(ui);
            // numpy computes the scalars in f64 (`sc` is float32) and stores the rounded value.
            out.scalars[at * 8 + 0] = @floatCast((j + 0.5) / d);
            out.scalars[at * 8 + 1] = @floatCast((j + 0.5) * 0.01);
            out.scalars[at * 8 + 2] = @floatCast((d - j - 0.5) * 0.01);
            out.scalars[at * 8 + 3] = if (k + 1 == u.ticks) 1 else 0;
            out.scalars[at * 8 + 4] = 0;
            out.scalars[at * 8 + 5] = 0;
            out.scalars[at * 8 + 6] = 0;
            out.scalars[at * 8 + 7] = 0;
            at += 1;
        }
    }
    return out;
}

/// The fixture's `controls` section: the units of one plan and the symbol -> row table that maps them. The symbols
/// and keys borrow the JSON tree, which must outlive the plan; only the list and the map are owned here.
pub const Plan = struct {
    a: std.mem.Allocator,
    units: []Unit,
    vocab: Vocab,

    pub fn deinit(self: *Plan) void {
        self.a.free(self.units);
        self.vocab.deinit(self.a);
    }
};

pub fn parse(a: std.mem.Allocator, root: std.json.Value) !Plan {
    const controls = root.object.get("controls") orelse return error.BadFixture;
    const items = controls.object.get("units").?.array.items;
    const units = try a.alloc(Unit, items.len);
    errdefer a.free(units);
    for (items, units) |item, *u| {
        const v = item.array.items;
        if (v.len < 2) return error.BadFixture;
        u.* = .{
            .symbol = v[0].string,
            .ticks = @intCast(v[1].integer),
            .stress = if (v.len > 2) @intCast(v[2].integer) else 0,
        };
    }
    var vocab: Vocab = .empty;
    errdefer vocab.deinit(a);
    var it = controls.object.get("vocab").?.object.iterator();
    while (it.next()) |entry| try vocab.put(a, entry.key_ptr.*, @intCast(entry.value_ptr.integer));
    return .{ .a = a, .units = units, .vocab = vocab };
}

// ── tests ──

const testing = std.testing;

/// The fixture, read with the standard library: this file must not import ops.zig, whose live tests reach MLX, because
/// this test's binary is linked without it.
fn open(a: std.mem.Allocator, path: []const u8) !std.json.Parsed(std.json.Value) {
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    const body = try rs.interface.allocRemaining(a, .limited(1 << 30));
    defer a.free(body);
    return std.json.parseFromSlice(std.json.Value, a, body, .{});
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// `ops.fixturePath`, copied: importing ops.zig here would pull its MLX live test into an MLX-free binary.
fn fixturePath() ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_SCORE_FIXTURE") orelse return null;
    return std.mem.span(z);
}

fn number(v: std.json.Value) f32 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| @floatCast(x),
        else => unreachable,
    };
}

fn section(root: std.json.Value, name: []const u8) []std.json.Value {
    return root.object.get(name).?.array.items;
}

// BLUEMAGPIE_V2_SCORE_FIXTURE=<the directory tools/fixtures_score.py wrote>/score.json
test "tts_bluemagpie_v2 score: controls builds the 100 Hz cells of a plan" {
    const path = fixturePath() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try open(a, path);
    defer fx.deinit();
    const controls = fx.value.object.get("controls").?;

    var plan = try parse(a, fx.value);
    defer plan.deinit();

    var c = try cells(a, plan.units, &plan.vocab);
    defer c.deinit(a);

    const row = section(controls, "phones")[0].array.items;
    try testing.expectEqual(row.len, c.phones.len);
    for (row, 0..) |v, i| try testing.expectEqual(@as(i32, @intFromFloat(number(v))), c.phones[i]);
    for (section(controls, "languages")[0].array.items, 0..) |v, i| try testing.expectEqual(@as(i32, @intFromFloat(number(v))), c.languages[i]);
    for (section(controls, "tones")[0].array.items, 0..) |v, i| try testing.expectEqual(@as(i32, @intFromFloat(number(v))), c.tones[i]);
    for (section(controls, "stress")[0].array.items, 0..) |v, i| try testing.expectEqual(@as(i32, @intFromFloat(number(v))), c.stress[i]);
    for (section(controls, "phone_units")[0].array.items, 0..) |v, i| try testing.expectEqual(@as(i32, @intFromFloat(number(v))), c.units[i]);
    // numpy rounds its f64 scalars once into f32: bit-identical here, not approximate.
    for (section(controls, "scalars")[0].array.items, 0..) |cell, t| {
        for (cell.array.items, 0..) |v, k| try testing.expectEqual(number(v), c.scalars[t * 8 + k]);
    }
    for (section(controls, "control_mask")[0].array.items, 0..) |v, i| {
        try testing.expectEqual(@as(f32, 1), number(v));
        try testing.expectEqual(@as(u8, 1), c.mask[i]);
    }
    for (section(controls, "latent_mask")[0].array.items) |v| try testing.expectEqual(@as(f32, 1), number(v));
    for (c.latent) |v| try testing.expectEqual(@as(u8, 1), v);
    // The plan's own sizes: 37 cells / 18 frames / 7 units on the scratch recording, 108 / 54 / 19 on the real one.
    try testing.expectEqual(row.len, c.ticks);
    try testing.expectEqual(section(controls, "latent_mask")[0].array.items.len, c.latent.len);
    try testing.expectEqual(plan.units.len, c.barbet_units);
}
