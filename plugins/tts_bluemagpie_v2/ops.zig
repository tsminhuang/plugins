//! What the kit's `mlx_ops.Graph` leaves to a plugin and every speech module of this one needs the same way: a pack
//! file's tensors by the names the reference's state dict uses, the exact GELU, a causal depthwise convolution on the
//! time axis of a `[B, T, C]` tensor, the Fourier features of an ODE time, host read-back, and the fixture reader of
//! the live tests.
//!
//! Layouts: the reference's speech modules are `nn.Conv1d` over `[B, C, T]` and `nn.Linear` over `[B, T, C]` and
//! transpose between them; here a sequence is `[B, T, C]` throughout (MLX's own layout for `conv1d`), and only a
//! torch-shaped `[C, 1, K]` kernel is transposed on its way in.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

pub const Graph = kit.mlx_ops.Graph;
pub const Array = kit.mlx_ops.Array;
pub const Stream = kit.mlx_ops.Stream;
pub const Dtype = kit.mlx_ops.Dtype;
pub const Error = error{ MlxError, OutOfMemory, MissingTensor, BadFixture };

pub fn free(x: Array) void {
    _ = mlx.mlx_array_free(x);
}

// ── weights ──

/// One safetensors file of the pack. The speech checkpoints keep separate key spaces (`score.phone.weight` in the
/// renderer, `phone.weight` in the timing model), so each file is a map of its own and nothing is renamed on the
/// way in; an array keeps the dtype it is stored with.
pub const Weights = kit.weights.load.Weights;

/// `dir/file` through the kit's reader; the tensors stay lazy until an op or `touch` reads them.
pub fn loadFile(a: std.mem.Allocator, dir: []const u8, file: []const u8) Error!Weights {
    return kit.weights.load.loadWeightsFile(a, dir, file) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.MlxError;
}

/// A tensor by name: a handle that lives as long as the map, or a named error when the pack lacks it.
pub fn weight(w: *const Weights, name: []const u8) Error!Array {
    return w.get(name) orelse error.MissingTensor;
}

/// Reads every tensor once, here, so the first request does not fault the file's pages in.
pub fn touch(w: *Weights) Error!void {
    var it = w.map.iterator();
    while (it.next()) |entry| try mlx.check(mlx.mlx_array_eval(entry.value_ptr.*));
}

// ── ops ──

/// `x * (1 + erf(x / sqrt 2)) / 2`: torch's `nn.GELU()` with its default `approximate='none'`.
pub fn gelu(g: *Graph, x: Array) Error!Array {
    const scaled = try g.mulScalar(x, 0.70710678118654752);
    const phi = try g.addScalar(try g.erf(scaled), 1.0);
    return g.mulScalar(try g.mul(x, phi), 0.5);
}

/// A depthwise `nn.Conv1d(C, C, K, groups=C)` with no padding, run causally over the time axis of `x [B, T, C]`:
/// `y[t] = bias + sum_k w[c, 0, k] * x[t - dilation * (K - 1 - k), c]`, zeros before the start. `w` is torch's
/// `[C, 1, K]` (`CausalConv1d`, `src/barbet_speech/models/layers.py:15-23`).
pub fn causalDwConv(g: *Graph, x: Array, w: Array, b: ?Array, dilation: c_int) Error!Array {
    const k: c_int = mlx.mlx_array_shape(w)[2];
    const c: c_int = mlx.mlx_array_shape(w)[0];
    const padded = try g.padAxis(x, 1, dilation * (k - 1), 0);
    const kernel = try g.transpose(w, &.{ 0, 2, 1 });
    const y = try g.conv1d(padded, kernel, 1, 0, dilation, c);
    return if (b) |bias| g.add(y, bias) else y;
}

/// The Fourier features of an ODE time `t [...]`: `freq_i = exp(-ln(theta) * i / (half - 1))` for `i < half`,
/// `phase = t * freq * scale`, `[sin(phase), cos(phase)]` on a new last axis, `2 * half` wide. The renderer passes
/// `(16, 10000, 1000)` (`renderer-v2/model_v2.py:70-73`), the voice prior `(32, 1000, 1000)`
/// (`renderer-v5/voice_prior.py:47`), the timing flow `(d / 2, 10000, 1000)` (`renderer-v6/timing_flow.py:38-39`).
pub fn fourier(g: *Graph, t: Array, half: usize, theta: f32, scale: f32) Error!Array {
    const freqs = try g.a.alloc(f32, half);
    defer g.a.free(freqs);
    for (freqs, 0..) |*f, i| {
        f.* = @exp(-@log(theta) * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(half - 1)));
    }
    const freq = try g.fromSlice(f32, freqs, &.{@intCast(half)});
    const phase = try g.mulScalar(try g.mul(try g.expandDims(t, -1), freq), scale);
    const sn = try g.sin(phase);
    const cs = try g.cos(phase);
    return g.concat(&.{ sn, cs }, -1);
}

/// `x` as host f32, row-major: evaluates it, narrows a wider dtype.
pub fn readF32(g: *Graph, x: Array) Error![]f32 {
    const w = try g.astype(x, .float32);
    try mlx.check(mlx.mlx_array_eval(w));
    const n: usize = @intCast(mlx.mlx_array_size(w));
    const d = mlx.mlx_array_data_float32(w) orelse return error.MlxError;
    const out = try g.a.alloc(f32, n);
    @memcpy(out, d[0..n]);
    return out;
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

// ── fixtures ──

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// The path in `BLUEMAGPIE_V2_<NAME>_FIXTURE`, when a live test has its fixture.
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

/// A fixture file of `tools/fixtures_*.py`: one JSON object; a tensor is a nested list, read with `tensor`.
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

    /// The tensor `name` of the root object, or of the object under `section` (`"inputs"`, `"outputs"`) when given.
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

    fn member(fx: *const Fixture, section: ?[]const u8, key: []const u8) Error!std.json.Value {
        var v = fx.root;
        if (section) |s| v = try at(v, s);
        return at(v, key);
    }
};

fn at(v: std.json.Value, key: []const u8) Error!std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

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

/// `t` on the device as `dt`.
pub fn array(g: *Graph, t: Tensor, dt: Dtype) Error!Array {
    const sh = try g.a.alloc(c_int, t.shape.len);
    defer g.a.free(sh);
    for (sh, t.shape) |*d, n| d.* = @intCast(n);
    const host = try g.fromSlice(f32, t.data, sh);
    return g.astype(host, dt);
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 ops: a fixture tensor is read row-major with its shape; a ragged or missing one is refused" {
    const a = testing.allocator;
    var fx = try Fixture.parse(a, "{\"inputs\":{\"x\":[[1,2,3],[4,5,6]],\"ids\":[7,8]},\"steps\":8,\"rate\":2.5,\"name\":\"flow\"}");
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

// BLUEMAGPIE_V2_OPS_FIXTURE=<a directory made by tools/fixtures_ops.py>/ops.json
test "tts_bluemagpie_v2 ops: the helpers and the pack loader match torch on the fixture" {
    const path = fixturePath("OPS") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try Fixture.open(a, path);
    defer fx.deinit();
    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const x = try array(&g, try fx.tensor("inputs", "x"), .float32);
    const got_gelu = try readF32(&g, try gelu(&g, x));
    defer a.free(got_gelu);
    const want_gelu = try fx.tensor("outputs", "gelu");
    const d_gelu = maxAbs(got_gelu, want_gelu.data);

    const cx = try array(&g, try fx.tensor("inputs", "conv_x"), .float32);
    const cw = try array(&g, try fx.tensor("inputs", "conv_w"), .float32);
    const cb = try array(&g, try fx.tensor("inputs", "conv_b"), .float32);
    const dilation: c_int = @intCast(try fx.integer("inputs", "conv_dilation"));
    const got_conv = try readF32(&g, try causalDwConv(&g, cx, cw, cb, dilation));
    defer a.free(got_conv);
    const want_conv = try fx.tensor("outputs", "conv");
    const d_conv = maxAbs(got_conv, want_conv.data);

    const t_flow = try array(&g, try fx.tensor("inputs", "t_flow"), .float32);
    const got_flow = try readF32(&g, try fourier(&g, t_flow, 16, 10000.0, 1000.0));
    defer a.free(got_flow);
    const want_flow = try fx.tensor("outputs", "fourier_flow");
    const d_flow = maxAbs(got_flow, want_flow.data);

    const t_prior = try array(&g, try fx.tensor("inputs", "t_prior"), .float32);
    const got_prior = try readF32(&g, try fourier(&g, t_prior, 32, 1000.0, 1000.0));
    defer a.free(got_prior);
    const want_prior = try fx.tensor("outputs", "fourier_prior");
    const d_prior = maxAbs(got_prior, want_prior.data);

    // The safetensors beside the fixture loads through the pack's own reader and keeps its stored dtypes.
    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try testing.expectEqual(@as(u32, 3), w.count());
    try testing.expect(w.get("nope.weight") == null);
    try testing.expectError(error.MissingTensor, weight(&w, "nope.weight"));
    const lw = try weight(&w, "lin.weight");
    const bias = try weight(&w, "lin.bias");
    const emb = try weight(&w, "emb.weight");
    try testing.expectEqual(2, mlx.mlx_array_ndim(lw));
    try testing.expectEqualSlices(c_int, &.{ 4, 3 }, mlx.mlx_array_shape(lw)[0..2]);
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(lw));
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(emb));
    try touch(&w);
    const lx = try array(&g, try fx.tensor("inputs", "lin_x"), .float32);
    const got_lin = try readF32(&g, try g.linear(lx, lw, bias));
    defer a.free(got_lin);
    const want_lin = try fx.tensor("outputs", "lin");
    const d_lin = maxAbs(got_lin, want_lin.data);

    std.debug.print("\n[ops] gelu {d}: max|d| {d:.7}; causal dwconv {d}: {d:.7}; fourier {d}: {d:.7}, {d}: {d:.7}; loaded linear {d}: {d:.7}\n", .{
        got_gelu.len, d_gelu, got_conv.len, d_conv, got_flow.len, d_flow, got_prior.len, d_prior, got_lin.len, d_lin,
    });
    try testing.expectEqual(want_gelu.size(), got_gelu.len);
    try testing.expectEqual(want_conv.size(), got_conv.len);
    try testing.expectEqual(want_flow.size(), got_flow.len);
    try testing.expectEqual(want_prior.size(), got_prior.len);
    try testing.expectEqual(want_lin.size(), got_lin.len);
    // The Fourier features are sines of phases up to 1000 rad: the device keeps about 1e-4 there, against torch's own
    // rounding; the features lie in [-1, 1].
    try testing.expect(d_gelu <= 2e-6 and d_conv <= 1e-5 and d_flow <= 1e-4 and d_prior <= 1e-4 and d_lin <= 2e-6);
}
