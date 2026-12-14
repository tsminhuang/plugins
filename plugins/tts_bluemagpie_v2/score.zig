//! The frozen conditioning stack of BlueMagpie-TTS V2 (OpenFormosa, 458703a485): the 100 Hz control cells of a timing
//! plan, folded to the flow's 50 Hz frames as `hard` and `context`.
//!
//!   units (symbol, ticks) -> 100 Hz cells            `renderer-v5/gen_v5.py:37-48`     (`score_plan.zig`, MLX-free)
//!     phone id, language id, tone, stress, 8 scalars, unit id, cell mask
//!   -> `ScoreEncoder`, 7 causal `SequenceBlock`s      `src/barbet_speech/models/score_encoder.py:8-38`
//!   -> `MicroTimingEncoder`, two cells per frame      `microtiming.py:7-24`
//!   -> `hard [B, T50, C]`
//!   Barbet states [B, L, 1536] -> `BarbetConditioner` `barbet_conditioner.py:25-68`
//!   -> one row per 50 Hz frame (`phone_units[:, ::2]`) -> `AcousticBridge` -> `context [B, T50, C]`
//!                                                     `training/system.py:50-81`, `acoustic_bridge.py:6-19`,
//!                                                     `renderer-v2/model_v2.py:158-161`
//!
//! C is `flow.score_width`. In the release that is 768, depth 7 (`src/barbet_speech/models/__init__.py:33`,
//! `ModelScale.base`), not the 32 of the `Config` dataclass default (`src/barbet_speech/config.py:97`): the released
//! acoustic module is 3.91e8 parameters and only the 768-wide score encoder (33.6 M at 614 phone rows) brings the
//! 353 M flow up to it.
//!
//! Deterministic and MLX-free: no window, table or noise is built here; every weight comes from the pack under the
//! reference's own state-dict keys (`score.phone.weight`, `microtiming.project.2.weight`, `bridge.projection.3.weight`,
//! `conditioner.adapter.2.weight`), so a pack is read, never renamed. `conditionsUnconditional` is the engine's
//! classifier-free-guidance pass: masks false, both conditions zeroed (`renderer-v5/engine.py:778-782`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");

const Array = ops.Array;

pub const Error = ops.Error || error{
    BadShape,
    BadControls,
};

/// torch's `nn.LayerNorm` default, the only eps the reference builds these blocks with.
const eps: f32 = 1e-5;

fn shapeOf(x: Array) []const c_int {
    return kit.mlx_ops.shape(x);
}

fn dims(x: Array, n: usize) ?[4]c_int {
    const s = shapeOf(x);
    if (s.len != n) return null;
    var out = [4]c_int{ 0, 0, 0, 0 };
    @memcpy(out[0..n], s);
    return out;
}

fn key(buf: []u8, comptime fmt: []const u8, args: anytype) Error![]const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch error.BadShape;
}

/// `x * mask[..., None]` with the reference's boolean cell mask carried as 1/0 f32.
fn applyMask(g: *ops.Graph, x: Array, mask: Array) Error!Array {
    return g.mul(x, try g.expandDims(mask, -1));
}

// The cells are pure logic and live in their own MLX-free file, so `zig build test` replays them with no device.
const cells_file = @import("score_plan.zig");
pub const Unit = cells_file.Unit;
pub const Vocab = cells_file.Vocab;
pub const Cells = cells_file.Cells;
pub const cells = cells_file.cells;

/// The cell batch as MLX arrays of one utterance: `[1, T]` ids and mask, `[1, T, 8]` scalars (`gen_v5.py:44-46`).
/// `barbet_states` is the caller's, from the text encoder's rows for the units.
pub fn batch(g: *ops.Graph, c: *const Cells) Error!Batch {
    const t: c_int = @intCast(c.ticks);
    const one = [_]c_int{ 1, t };
    return .{
        .phones = try int32Array(g, c.phones, &one),
        .languages = try int32Array(g, c.languages, &one),
        .tones = try int32Array(g, c.tones, &one),
        .stress = try int32Array(g, c.stress, &one),
        .scalars = try f32Array(g, c.scalars, &.{ 1, t, 8 }),
        .control_mask = try maskArray(g, c.mask, &one),
        .phone_units = try int32Array(g, c.units, &one),
        .barbet_lengths = try int32Array(g, &.{@intCast(c.barbet_units)}, &.{1}),
    };
}

// ── the modules ──

/// A typed cell batch at 100 Hz. `barbet_states` are the frozen text model's states of the tokens the units bind to,
/// already selected one row per unit (`gen_v5.py:47`).
pub const Batch = struct {
    phones: Array, // [B, T100] int32
    languages: Array,
    tones: Array,
    stress: Array,
    scalars: Array, // [B, T100, 8] f32
    control_mask: Array, // [B, T100] f32, 1 = a real cell
    phone_units: Array, // [B, T100] int32
    /// The frozen text model's rows, one per unit; `Cells.batch` leaves it to the caller, which has just run Barbet.
    barbet_states: ?Array = null, // [B, U, 1536] f32
    barbet_lengths: ?Array = null, // [B] int32
};

fn checkCells(b: Batch) Error!void {
    const p = dims(b.phones, 2) orelse return error.BadShape;
    for ([_]Array{ b.languages, b.tones, b.stress, b.control_mask, b.phone_units }) |x| {
        const s = dims(x, 2) orelse return error.BadShape;
        if (s[0] != p[0] or s[1] != p[1]) return error.BadShape;
    }
    const sc = dims(b.scalars, 3) orelse return error.BadShape;
    if (sc[0] != p[0] or sc[1] != p[1] or sc[2] != 8) return error.BadShape;
}

/// `ScoreEncoder`: four embedding tables and a scalar projection, then `depth` `SequenceBlock`s, each
/// `x + ff(conv_dw(norm(x)))` with a causal depthwise k=3 convolution and dilation `1 + i % 3` (`layers.py:76-88`).
pub const ScoreEncoder = struct {
    w: *const ops.Weights,
    width: usize,
    depth: usize,
    phone_rows: usize,

    pub fn init(w: *const ops.Weights) Error!ScoreEncoder {
        const phone = try ops.weight(w, "score.phone.weight");
        const ps = dims(phone, 2) orelse return error.BadShape;
        if (ps[0] <= 0 or ps[1] <= 0) return error.BadShape;
        for ([_][]const u8{ "score.language.weight", "score.tone.weight", "score.stress.weight" }) |name| {
            const s = dims(try ops.weight(w, name), 2) orelse return error.BadShape;
            if (s[1] != ps[1]) return error.BadShape;
        }
        const sw = dims(try ops.weight(w, "score.scalars.weight"), 2) orelse return error.BadShape;
        if (sw[0] != ps[1] or sw[1] != 8) return error.BadShape;

        var buf: [96]u8 = undefined;
        var depth: usize = 0;
        while (w.get(try key(&buf, "score.blocks.{d}.norm.weight", .{depth})) != null) : (depth += 1) {
            const cw = dims(try ops.weight(w, try key(&buf, "score.blocks.{d}.conv.weight", .{depth})), 3) orelse
                return error.BadShape;
            const f0 = dims(try ops.weight(w, try key(&buf, "score.blocks.{d}.ff.0.weight", .{depth})), 2) orelse
                return error.BadShape;
            if (cw[0] != ps[1] or cw[1] != 1 or cw[2] != 3 or f0[1] != ps[1] or f0[0] != 4 * ps[1])
                return error.BadShape;
        }
        if (depth == 0) return error.BadShape;
        return .{ .w = w, .width = @intCast(ps[1]), .depth = depth, .phone_rows = @intCast(ps[0]) };
    }

    fn block(self: ScoreEncoder, g: *ops.Graph, i: usize, x: Array, mask: Array) Error!Array {
        var buf: [96]u8 = undefined;
        const w = self.w;
        const norm_w = try ops.weight(w, try key(&buf, "score.blocks.{d}.norm.weight", .{i}));
        const norm_b = try ops.weight(w, try key(&buf, "score.blocks.{d}.norm.bias", .{i}));
        const conv_w = try ops.weight(w, try key(&buf, "score.blocks.{d}.conv.weight", .{i}));
        const conv_b = try ops.weight(w, try key(&buf, "score.blocks.{d}.conv.bias", .{i}));
        const f0_w = try ops.weight(w, try key(&buf, "score.blocks.{d}.ff.0.weight", .{i}));
        const f0_b = try ops.weight(w, try key(&buf, "score.blocks.{d}.ff.0.bias", .{i}));
        const f2_w = try ops.weight(w, try key(&buf, "score.blocks.{d}.ff.2.weight", .{i}));
        const f2_b = try ops.weight(w, try key(&buf, "score.blocks.{d}.ff.2.bias", .{i}));
        const h = try ops.causalDwConv(g, try g.layerNorm(x, norm_w, norm_b, eps), conv_w, conv_b, @intCast(1 + i % 3));
        const f = try g.linear(try g.silu(try g.linear(h, f0_w, f0_b)), f2_w, f2_b);
        return applyMask(g, try g.add(x, f), mask);
    }

    pub fn forward(self: ScoreEncoder, g: *ops.Graph, b: Batch) Error!Array {
        try checkCells(b);
        const w = self.w;
        var x = try g.add(
            try g.add(
                try g.take(try ops.weight(w, "score.phone.weight"), b.phones, 0),
                try g.take(try ops.weight(w, "score.language.weight"), b.languages, 0),
            ),
            try g.add(
                try g.take(try ops.weight(w, "score.tone.weight"), b.tones, 0),
                try g.take(try ops.weight(w, "score.stress.weight"), b.stress, 0),
            ),
        );
        x = try g.add(x, try g.linear(b.scalars, try ops.weight(w, "score.scalars.weight"), try ops.weight(w, "score.scalars.bias")));
        x = try applyMask(g, x, b.control_mask);
        for (0..self.depth) |i| x = try self.block(g, i, x, b.control_mask);
        return x;
    }
};

/// `MicroTimingEncoder`: consecutive 100 Hz cells concatenated into one 50 Hz frame, with the two cell flags appended,
/// then `Linear(2C+2 -> C) -> SiLU -> Linear(C -> C)`. An odd cell count is padded with one zero cell and the frame
/// survives only if either cell is real (`microtiming.py:19-24`).
pub const MicroTiming = struct {
    w: *const ops.Weights,
    width: usize,

    pub fn init(w: *const ops.Weights) Error!MicroTiming {
        const p0 = dims(try ops.weight(w, "microtiming.project.0.weight"), 2) orelse return error.BadShape;
        const p2 = dims(try ops.weight(w, "microtiming.project.2.weight"), 2) orelse return error.BadShape;
        if (p0[0] <= 0 or p0[1] != 2 * p0[0] + 2 or p2[0] != p0[0] or p2[1] != p0[0]) return error.BadShape;
        return .{ .w = w, .width = @intCast(p0[0]) };
    }

    pub fn forward(self: MicroTiming, g: *ops.Graph, controls: Array, mask: Array) Error!Array {
        const s = dims(controls, 3) orelse return error.BadShape;
        if (s[2] != self.width) return error.BadShape;
        const ms = dims(mask, 2) orelse return error.BadShape;
        if (ms[0] != s[0] or ms[1] != s[1]) return error.BadShape;

        var x = try g.mul(controls, try g.expandDims(mask, -1));
        var m = mask;
        if (@mod(s[1], 2) != 0) {
            x = try g.padAxis(x, 1, 0, 1);
            m = try g.padAxis(m, 1, 0, 1);
        }
        const pairs_t = @divExact(s[1] + @mod(s[1], 2), 2);
        const pairs = try g.reshape(x, &.{ s[0], pairs_t, 2 * s[2] });
        const cell_mask = try g.reshape(m, &.{ s[0], pairs_t, 2 });
        const flags = try g.concat(&.{ pairs, cell_mask }, 2);
        const y = try g.linear(
            try g.silu(try g.linear(flags, try ops.weight(self.w, "microtiming.project.0.weight"), try ops.weight(self.w, "microtiming.project.0.bias"))),
            try ops.weight(self.w, "microtiming.project.2.weight"),
            try ops.weight(self.w, "microtiming.project.2.bias"),
        );
        return g.mul(y, try g.expandDims(try g.max(cell_mask, 2, false), -1));
    }
};

/// `AcousticBridge`: `LayerNorm(1536) -> Linear(1536 -> C) -> SiLU -> Linear(C -> C)`, then one output row per plan
/// index, then the mask (`acoustic_bridge.py:6-19`). The reference projects every Barbet row and gathers afterwards;
/// the projection is row-wise, so this gathers first and projects the rows the frames read.
pub const Bridge = struct {
    w: *const ops.Weights,
    width: usize,
    hidden: usize,

    pub fn init(w: *const ops.Weights) Error!Bridge {
        const ln = dims(try ops.weight(w, "bridge.projection.0.weight"), 1) orelse return error.BadShape;
        const p1 = dims(try ops.weight(w, "bridge.projection.1.weight"), 2) orelse return error.BadShape;
        const p3 = dims(try ops.weight(w, "bridge.projection.3.weight"), 2) orelse return error.BadShape;
        if (p1[1] != ln[0] or p3[0] != p1[0] or p3[1] != p1[0]) return error.BadShape;
        return .{ .w = w, .width = @intCast(p1[0]), .hidden = @intCast(ln[0]) };
    }

    pub fn forward(self: Bridge, g: *ops.Graph, states: Array, index: Array, mask: ?Array) Error!Array {
        const ss = dims(states, 3) orelse return error.BadShape;
        if (ss[2] != self.hidden) return error.BadShape;
        const is = dims(index, 2) orelse return error.BadShape;
        if (is[0] != ss[0]) return error.BadShape;
        // MLX's `take` keeps the index axis: `[B, U, H]` taken by a `[B, T]` index is `[B, 1, T, H]`, while
        // `AcousticBridge` (`acoustic_bridge.py:6-19`) returns `[B, T, C]`. The gather's axis is dropped here.
        const rows = try g.reshape(try g.take(states, index, 1), &.{ is[0], is[1], @intCast(ss[2]) });
        const y = try g.linear(
            try g.silu(try g.linear(
                try g.layerNorm(rows, try ops.weight(self.w, "bridge.projection.0.weight"), try ops.weight(self.w, "bridge.projection.0.bias"), eps),
                try ops.weight(self.w, "bridge.projection.1.weight"),
                try ops.weight(self.w, "bridge.projection.1.bias"),
            )),
            try ops.weight(self.w, "bridge.projection.3.weight"),
            try ops.weight(self.w, "bridge.projection.3.bias"),
        );
        return if (mask) |m| applyMask(g, y, m) else y;
    }
};

/// `BarbetConditioner`: `x + adapter(x)`, a bias-free 1536 -> 1024 -> 1536 adapter, and rows past an independent
/// length zeroed (`barbet_conditioner.py:49-54`).
pub const Conditioner = struct {
    w: *const ops.Weights,
    hidden: usize,
    adapter: usize,

    pub fn init(w: *const ops.Weights) Error!Conditioner {
        const a0 = dims(try ops.weight(w, "conditioner.adapter.0.weight"), 2) orelse return error.BadShape;
        const a2 = dims(try ops.weight(w, "conditioner.adapter.2.weight"), 2) orelse return error.BadShape;
        if (a0[1] != a2[0] or a2[1] != a0[0]) return error.BadShape;
        return .{ .w = w, .hidden = @intCast(a0[1]), .adapter = @intCast(a0[0]) };
    }

    pub fn forward(self: Conditioner, g: *ops.Graph, states: Array, lengths: ?Array) Error!Array {
        const s = dims(states, 3) orelse return error.BadShape;
        if (s[2] != self.hidden) return error.BadShape;
        const delta = try g.linear(
            try g.silu(try g.linear(states, try ops.weight(self.w, "conditioner.adapter.0.weight"), null)),
            try ops.weight(self.w, "conditioner.adapter.2.weight"),
            null,
        );
        var y = try g.add(states, delta);
        if (lengths) |len| {
            if ((dims(len, 1) orelse return error.BadShape)[0] != s[0]) return error.BadShape;
            const positions = try g.expandDims(try g.arange(0, @floatFromInt(s[1]), 1, .float32), 0);
            const keep = try g.astype(try g.less(positions, try g.expandDims(try g.astype(len, .float32), 1)), .float32);
            y = try g.mul(y, try g.expandDims(keep, -1));
        }
        return y;
    }
};

// ── the stack ──

pub const Conditions = struct { hard: Array, context: Array };

/// The frozen stack as the renderer receives it: `hard` and `context`, both `[1, T50, C]`.
pub const Stack = struct {
    score: ScoreEncoder,
    microtiming: MicroTiming,
    bridge: Bridge,
    conditioner: Conditioner,

    pub fn init(w: *const ops.Weights) Error!Stack {
        const stack = Stack{
            .score = try ScoreEncoder.init(w),
            .microtiming = try MicroTiming.init(w),
            .bridge = try Bridge.init(w),
            .conditioner = try Conditioner.init(w),
        };
        if (stack.microtiming.width != stack.score.width or stack.bridge.width != stack.score.width or
            stack.conditioner.hidden != stack.bridge.hidden or stack.score.phone_rows == 0)
            return error.BadShape;
        return stack;
    }

    pub fn width(self: Stack) usize {
        return self.score.width;
    }

    /// `system.py:50-81`: fold the cells, then expand the Barbet states by the plan subsampled to 50 Hz
    /// (`phone_units[:, hop_samples // 480]`, hop 960 => every second cell).
    pub fn conditions(self: Stack, g: *ops.Graph, b: Batch) Error!Conditions {
        const hard = try self.microtiming.forward(g, try self.score.forward(g, b), b.control_mask);
        const states_in = b.barbet_states orelse return error.BadShape; // never a random stand-in for missing states
        const states = try self.conditioner.forward(g, states_in, b.barbet_lengths);
        const t50: usize = @intCast(dims(hard, 3).?[1]);
        const t100: usize = @intCast(dims(b.phone_units, 2).?[1]);
        const stride = try g.astype(try g.arange(0, @floatFromInt(t100), 2, .float32), .int32);
        const index = try g.take(b.phone_units, stride, 1);
        if (dims(index, 2).?[1] != t50) return error.BadShape;
        return .{ .hard = hard, .context = try self.bridge.forward(g, states, index, null) };
    }

    /// `engine.py:778-782`: the unconditional pass of classifier-free guidance. The false cell mask already leaves
    /// `hard` at zero; the engine replaces both conditions with their zero tensors, so this returns those shapes.
    pub fn conditionsUnconditional(self: Stack, g: *ops.Graph, b: Batch) Error!Conditions {
        const c = dims(b.control_mask, 2) orelse return error.BadShape;
        const t50: c_int = @divExact(c[1] + @mod(c[1], 2), 2);
        const sh = [_]c_int{ c[0], t50, @intCast(self.width()) };
        return .{
            .hard = try g.zeros(&sh, .float32),
            .context = try g.zeros(&sh, .float32),
        };
    }
};

// ── host tensors ──

fn int32Array(g: *ops.Graph, data: []const i32, sh: []const c_int) Error!Array {
    return g.fromSlice(i32, data, sh);
}

fn f32Array(g: *ops.Graph, data: []const f32, sh: []const c_int) Error!Array {
    return g.fromSlice(f32, data, sh);
}

fn maskArray(g: *ops.Graph, data: []const u8, sh: []const c_int) Error!Array {
    const floats = try g.a.alloc(f32, data.len);
    defer g.a.free(floats);
    for (data, floats) |v, *f| f.* = if (v == 0) 0 else 1;
    return f32Array(g, floats, sh);
}

// ── tests ──

const testing = std.testing;

fn caseTensor(fx: *ops.Fixture, section: []const u8, comptime fmt: []const u8, args: anytype) ops.Error!ops.Tensor {
    var buf: [96]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.BadFixture;
    return fx.tensor(section, name);
}

/// `fx.cases.<which>`, or `fallback` for a fixture written before the names were recorded.
fn caseName(fx: *ops.Fixture, which: []const u8, fallback: []const u8) ![]const u8 {
    const cases = fx.root.object.get("cases") orelse return fallback;
    if (cases != .object) return error.BadFixture;
    const v = cases.object.get(which) orelse return fallback;
    return switch (v) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn caseBatch(g: *ops.Graph, fx: *ops.Fixture, name: []const u8, mask: ?ops.Tensor) Error!Batch {
    const mask_t = mask orelse try caseTensor(fx, "inputs", "{s}.control_mask", .{name});
    return .{
        .phones = try ops.array(g, try caseTensor(fx, "inputs", "{s}.phones", .{name}), .int32),
        .languages = try ops.array(g, try caseTensor(fx, "inputs", "{s}.languages", .{name}), .int32),
        .tones = try ops.array(g, try caseTensor(fx, "inputs", "{s}.tones", .{name}), .int32),
        .stress = try ops.array(g, try caseTensor(fx, "inputs", "{s}.stress", .{name}), .int32),
        .scalars = try ops.array(g, try caseTensor(fx, "inputs", "{s}.scalars", .{name}), .float32),
        .control_mask = try ops.array(g, mask_t, .float32),
        .phone_units = try ops.array(g, try caseTensor(fx, "inputs", "{s}.phone_units", .{name}), .int32),
        .barbet_states = try ops.array(g, try caseTensor(fx, "inputs", "{s}.barbet_states", .{name}), .float32),
        .barbet_lengths = try ops.array(g, try caseTensor(fx, "inputs", "{s}.barbet_lengths", .{name}), .int32),
    };
}

fn compare(g: *ops.Graph, fx: *ops.Fixture, name: []const u8, part: []const u8, got: Array) !f32 {
    const a = g.a;
    const host = try ops.readF32(g, got);
    defer a.free(host);
    const want = try caseTensor(fx, "outputs", "{s}.{s}", .{ name, part });
    try testing.expectEqual(want.size(), host.len);
    const shape = mlx.getShape(got);
    try testing.expectEqual(want.shape.len, shape.len);
    for (want.shape, shape) |w, s| try testing.expectEqual(@as(c_int, @intCast(w)), s);
    const d = ops.maxAbs(host, want.data);
    std.debug.print("[score] {s}.{s} {d}: max|d| {e:.3} (peak {d:.4})\n", .{ name, part, host.len, d, ops.peak(want.data) });
    return d;
}

// BLUEMAGPIE_V2_SCORE_FIXTURE=<the directory tools/fixtures_score.py wrote>/score.json
test "tts_bluemagpie_v2 score: the frozen stack matches torch on the fixture" {
    const path = ops.fixturePath("SCORE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    var w = try ops.loadFile(a, path[0..std.mem.lastIndexOfScalar(u8, path, '/').?], try fx.text(null, "weights"));
    defer w.deinit();
    var stack = try Stack.init(&w);
    const s = mlx.mlx_default_gpu_stream_new();
    var g = ops.Graph.init(a, s);
    defer g.deinit();

    // The fixture names its own cases so one recording shape serves both the scratch geometry and the release's real
    // sentence: `served` goes through the plan (`cells` + `batch`), `direct` is loaded as tensors, `uncond` is the
    // false-mask pass. The scratch fixture's served plan is 37 cells (odd, the micro-timing fold pads the last frame);
    // the real plan is 108 (even) with a 107-cell (odd) twin, so both branches run on real weights.
    const served_name = try caseName(&fx, "served", "odd37");
    const direct_name = try caseName(&fx, "direct", "even40");
    const uncond_name = try caseName(&fx, "uncond", "uncond40");
    var plan = try cells_file.parse(a, fx.root);
    defer plan.deinit();
    var oc = try cells_file.cells(a, plan.units, &plan.vocab);
    defer oc.deinit(a);
    var odd = try batch(&g, &oc);
    odd.barbet_states = try ops.array(&g, try caseTensor(&fx, "inputs", "{s}.barbet_states", .{served_name}), .float32);
    const odd_c = try stack.conditions(&g, odd);
    const d_odd = @max(try compare(&g, &fx, served_name, "hard", odd_c.hard), try compare(&g, &fx, served_name, "context", odd_c.context));

    const even = try caseBatch(&g, &fx, direct_name, null);
    const even_c = try stack.conditions(&g, even);
    const d_even = @max(try compare(&g, &fx, direct_name, "hard", even_c.hard), try compare(&g, &fx, direct_name, "context", even_c.context));

    // The unconditional pass: a false cell mask leaves `hard` at exactly zero, the bridge's context untouched, and
    // the engine then zeroes both.
    const off = try caseBatch(&g, &fx, direct_name, try caseTensor(&fx, "inputs", "{s}.control_mask", .{uncond_name}));
    const off_c = try stack.conditions(&g, off);
    const un_c = try stack.conditionsUnconditional(&g, off);
    const d_off = @max(
        @max(try compare(&g, &fx, uncond_name, "masked_hard", off_c.hard), try compare(&g, &fx, uncond_name, "masked_context", off_c.context)),
        @max(try compare(&g, &fx, uncond_name, "hard", un_c.hard), try compare(&g, &fx, uncond_name, "context", un_c.context)),
    );

    // The bridge's gather on the time axis, with repeated and skipped unit rows and one masked frame.
    const bridge_out = try stack.bridge.forward(&g, try ops.array(&g, try caseTensor(&fx, "inputs", "bridge.states", .{}), .float32), try ops.array(&g, try caseTensor(&fx, "inputs", "bridge.index", .{}), .int32), try ops.array(&g, try caseTensor(&fx, "inputs", "bridge.mask", .{}), .float32));
    const d_bridge = try compare(&g, &fx, "bridge", "output", bridge_out);

    // The adapter with an independent length: rows past it are zeroed, its second Linear is not an identity.
    const cond_out = try stack.conditioner.forward(&g, try ops.array(&g, try caseTensor(&fx, "inputs", "conditioner.states", .{}), .float32), try ops.array(&g, try caseTensor(&fx, "inputs", "conditioner.lengths", .{}), .int32));
    const d_cond = try compare(&g, &fx, "conditioner", "output", cond_out);

    // Measured on the fixture (f32 on the M-series GPU, peaks 1.72 and 0.80): the deepest path is 7 residual blocks
    // plus a 1538 -> 768 projection, and it differs from torch by 1.9e-6 at most, 1.1e-6 of the peak. The bound is
    // five times that, for a driver whose f32 rounding lands differently.
    try testing.expect(@max(@max(d_odd, d_even), @max(@max(d_off, d_bridge), d_cond)) <= 1e-5);
    try testing.expect(stack.width() == 768 and stack.score.depth == 7 and stack.score.phone_rows == 614 and stack.conditioner.adapter == 1024);
}
