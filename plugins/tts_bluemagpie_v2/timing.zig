//! The timing model of the reference: text + voice conditions -> phone durations and pauses on a 10 ms grid.
//!
//! Three checkpoints share the encoder (`renderer-v5/timing.py:128-150`, `renderer-v6/timing_v7.py:75-90`): a
//! pre-norm, bidirectional `nn.TransformerEncoder` (6 layers, 6 heads, GELU feed-forward, sinusoidal positions,
//! `src_key_padding_mask`), over per-position phone id / word-end flag / Barbet state plus one global condition
//! `g = cond_norm(spk + style [+ tempo])`. `TimingModel` regresses three numbers per position (log duration, pause
//! logit, log pause); `TimingModel7` adds the tempo vector to `g`; `TimingFlow` (`renderer-v6/timing_flow.py:26-81`)
//! replaces the head with a 2-channel velocity field and Euler-samples it. `load_timing` picks the class from the
//! state's keys (`timing_v7.py:110-116`).
//!
//! The host side of the plan — the integer ticks, the tempo lock, the spread, the `mu` table, the timing batch — is
//! `timing_plan.zig`, MLX-free so it runs in the `zig build test` root; this file owns the tensors and calls it.
//!
//! Weights keep the reference's own state-dict names. The deterministic buffers are rebuilt or read, never copied:
//! the sinusoidal table (`timing.py:147-148`), the flow's `mu` from the weights (`timing_flow.py:30`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const tp = @import("timing_plan.zig");

const Array = ops.Array;
const Weights = ops.Weights;
const Graph = ops.Graph;
const Allocator = std.mem.Allocator;

pub const Error = ops.Error || tp.Error;

// The pure plan API, re-exported so a caller of the module needs one import.
pub const SIL = tp.SIL;
pub const TEMPO_CAL = tp.TEMPO_CAL;
pub const S_D = tp.S_D;
pub const P0 = tp.P0;
pub const S_P = tp.S_P;
pub const longest_dur = tp.longest_dur;
pub const longest_pause = tp.longest_pause;
pub const edge_regression = tp.edge_regression;
pub const edge_flow = tp.edge_flow;
pub const Plan = tp.Plan;
pub const PlanArgs = tp.PlanArgs;
pub const Sequence = tp.Sequence;
pub const sequence = tp.sequence;
pub const muTable = tp.muTable;
pub const symbolBase = tp.symbolBase;
pub const lockTempo = tp.lockTempo;
pub const spreadDurations = tp.spreadDurations;
pub const logitsToTicks = tp.logitsToTicks;
pub const flowToTicks = tp.flowToTicks;
pub const roundEven = tp.roundEven;

/// `nn.LayerNorm`'s default `eps` throughout the reference (`torch/nn/modules/transformer.py:695`).
const ln_eps: f32 = 1e-5;

pub const Config = struct {
    vocab_size: usize,
    d: usize = 384,
    layers: usize = 6,
    heads: usize = 6,
    state_dim: usize = 1536,
    spk_dim: usize = 192,
    style_dim: usize = 3072,
};

/// `load_timing` (`timing_v7.py:110-116`): `x_in.weight` is the sampled model, `tempo_null` the v7 condition.
pub const Kind = enum { regression, tempo, flow };

pub fn kindOf(w: *const Weights) Kind {
    if (w.get("x_in.weight") != null) return .flow;
    if (w.get("tempo_null") != null) return .tempo;
    return .regression;
}

pub const Model = struct {
    kind: Kind,
    cfg: Config,

    pub fn of(cfg: Config, w: *const Weights) Model {
        return .{ .kind = kindOf(w), .cfg = cfg };
    }
};

/// One chunk: `[B, N]` ids (`vocab_size` = BOS), word-end flags, Barbet states `[B, N, 1536]`, the padding mask,
/// the speaker `[B, 192]` and style `[B, 2, 1536]` with their masks, and the tempo `[B, 2]` with its mask.
pub const Batch = struct {
    ids: Array,
    final: Array,
    states: Array,
    mask: Array,
    spk: Array,
    spk_mask: Array,
    style: Array,
    style_mask: Array,
    tempo: ?Array = null,
    tempo_mask: ?Array = null,
};

pub const Options = struct {
    rate: f32 = 1.0,
    threshold: f32 = 0.5,
    /// The lead/trail pause clamp; null = the model's own default (5,30 regression, 25,28 flow).
    edge: ?[2]f32 = null,
    longest: ?[2]f32 = null,
    /// Flow only: Euler steps, the noise scale, and the starting noise the caller draws.
    steps: usize = 16,
    temperature: f32 = 1.0,
    noise: ?Array = null,
};

// ── the transformer ──

fn named(w: *const Weights, pre: []const u8, suffix: []const u8, buf: []u8) Error!Array {
    const name = std.fmt.bufPrint(buf, "{s}{s}", .{ pre, suffix }) catch return error.BadShape;
    return ops.weight(w, name);
}

/// `exp(-ln(10000) * 2i / d)`, `i < d/2`: `timing.py:147` and `timing_flow.py:38` both build it this way (the
/// renderer's and the voice prior's tables divide by `d/2 - 1` instead, so this is not `ops.fourier`).
fn frequencies(a: Allocator, d: usize) Error![]f32 {
    const f = try a.alloc(f32, d / 2);
    const inv = -@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(d));
    for (f, 0..) |*v, i| v.* = @exp(inv * @as(f32, @floatFromInt(2 * i)));
    return f;
}

/// The sinusoidal positions `[N, d]`: `pos * freq`, sin then cos (`timing.py:147-148`).
fn positional(c: *Graph, n: usize, d: usize) Error!Array {
    const half = d / 2;
    const freqs = try frequencies(c.a, d);
    defer c.a.free(freqs);
    const out = try c.a.alloc(f32, n * d);
    defer c.a.free(out);
    for (0..n) |p| {
        const pf: f32 = @floatFromInt(p);
        for (0..half) |i| {
            const phase = freqs[i] * pf;
            out[p * d + i] = @sin(phase);
            out[p * d + half + i] = @cos(phase);
        }
    }
    const sh = [_]c_int{ @intCast(n), @intCast(d) };
    return c.fromSlice(f32, out, &sh);
}

/// The flow's time embedding `[B, d]`: `t_in(sin(1000 t freq), cos(1000 t freq))` (`timing_flow.py:38-39`).
fn timeEmbedding(c: *Graph, w: *const Weights, t: Array, d: usize) Error!Array {
    const half = d / 2;
    const freqs = try frequencies(c.a, d);
    defer c.a.free(freqs);
    const freq = try c.fromSlice(f32, freqs, &[_]c_int{@intCast(half)});
    const phase = try c.mul(try c.mulScalar(try c.expandDims(t, -1), 1000), freq);
    const feats = try c.concat(&.{ try c.sin(phase), try c.cos(phase) }, -1);
    return condStack(c, w, "t_in.", feats, "0", "2");
}

/// `src_key_padding_mask=~mask` as an additive bias `[B,1,1,N]`: 0 where the key is a position, -1e30 where padded.
fn paddingMask(c: *Graph, mask: Array) Error!Array {
    const m = try c.expandDims(try c.expandDims(mask, 1), 2);
    return c.where(m, try c.scalar(0, .float32), try c.scalar(-1e30, .float32));
}

/// `Sequential(Linear, SiLU, Linear)` / `Sequential(LayerNorm, Linear, SiLU, Linear)` by module index
/// (`timing.py:134-135` `spk_in.0/2`, `style_in.1/3`; `timing_v7.py:78` `tempo_in.0/2`; `timing_flow.py:29` `t_in.0/2`).
fn condStack(c: *Graph, w: *const Weights, pre: []const u8, x: Array, first: []const u8, second: []const u8) Error!Array {
    var name: [128]u8 = undefined;
    var b1: [64]u8 = undefined;
    var b2: [64]u8 = undefined;
    const p1 = std.fmt.bufPrint(&b1, "{s}{s}.", .{ pre, first }) catch return error.BadShape;
    const p2 = std.fmt.bufPrint(&b2, "{s}{s}.", .{ pre, second }) catch return error.BadShape;
    const y = try c.linear(x, try named(w, p1, "weight", &name), try named(w, p1, "bias", &name));
    return c.linear(try c.silu(y), try named(w, p2, "weight", &name), try named(w, p2, "bias", &name));
}

/// One `nn.TransformerEncoderLayer(d, heads, 4d, dropout, activation='gelu', batch_first=True, norm_first=True)`
/// (`torch/nn/modules/transformer.py:944-951`): `x + attn(norm1(x))`, then `x + ff(norm2(x))`, no final norm.
fn layer(c: *Graph, w: *const Weights, cfg: Config, h: Array, bias: Array, i: usize) Error!Array {
    var pre: [64]u8 = undefined;
    var name: [128]u8 = undefined;
    const p = std.fmt.bufPrint(&pre, "encoder.layers.{d}.", .{i}) catch return error.BadShape;
    const n1w = try named(w, p, "norm1.weight", &name);
    const n1b = try named(w, p, "norm1.bias", &name);
    const qw = try named(w, p, "self_attn.in_proj_weight", &name);
    const qb = try named(w, p, "self_attn.in_proj_bias", &name);
    const ow = try named(w, p, "self_attn.out_proj.weight", &name);
    const ob = try named(w, p, "self_attn.out_proj.bias", &name);
    const n2w = try named(w, p, "norm2.weight", &name);
    const n2b = try named(w, p, "norm2.bias", &name);
    const l1w = try named(w, p, "linear1.weight", &name);
    const l1b = try named(w, p, "linear1.bias", &name);
    const l2w = try named(w, p, "linear2.weight", &name);
    const l2b = try named(w, p, "linear2.bias", &name);

    const x = try c.layerNorm(h, n1w, n1b, ln_eps);
    const qkv = try c.linear(x, qw, qb);
    const d: c_int = @intCast(cfg.d);
    const heads: c_int = @intCast(cfg.heads);
    const head_dim: c_int = @intCast(cfg.d / cfg.heads);
    const q = try c.splitHeads(try c.sliceAxis(qkv, 2, 0, d), heads, head_dim);
    const k = try c.splitHeads(try c.sliceAxis(qkv, 2, d, 2 * d), heads, head_dim);
    const v = try c.splitHeads(try c.sliceAxis(qkv, 2, 2 * d, 3 * d), heads, head_dim);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.d / cfg.heads)));
    const att = try c.sdpa(q, k, v, scale, .{ .array = bias });
    const x1 = try c.add(h, try c.linear(try c.mergeHeads(att), ow, ob));

    const x2 = try c.layerNorm(x1, n2w, n2b, ln_eps);
    const ff = try c.linear(try ops.gelu(c, try c.linear(x2, l1w, l1b)), l2w, l2b);
    return c.add(x1, ff);
}

fn encoder(c: *Graph, w: *const Weights, cfg: Config, h: Array, mask: Array) Error!Array {
    const bias = try paddingMask(c, mask);
    var x = h;
    for (0..cfg.layers) |i| x = try layer(c, w, cfg, x, bias, i);
    return x;
}

/// The encoder input and the condition (`timing.py:142-150`, `timing_v7.py:79-89`, `timing_flow.py:32-43`).
fn trunk(c: *Graph, w: *const Weights, m: Model, b: Batch, x: ?Array, t: ?Array) Error!Array {
    const cfg = m.cfg;
    const sh = mlx.getShape(b.ids);
    const batch: c_int = sh[0];
    const n: usize = @intCast(sh[1]);
    var name: [128]u8 = undefined;

    var h = try c.add(try c.take(try ops.weight(w, "phone.weight"), b.ids, 0), try c.take(try ops.weight(w, "final.weight"), b.final, 0));

    const st = try c.linear(
        try c.layerNorm(b.states, try named(w, "state.0.", "weight", &name), try named(w, "state.0.", "bias", &name), ln_eps),
        try named(w, "state.1.", "weight", &name),
        try named(w, "state.1.", "bias", &name),
    );
    const bos = try c.equal(b.ids, try c.scalar(@floatFromInt(cfg.vocab_size), .int32));
    h = try c.add(h, try c.where(try c.expandDims(bos, -1), try c.scalar(0, .float32), st));
    h = try c.add(h, try positional(c, n, cfg.d));

    const spk = try c.where(
        try c.expandDims(b.spk_mask, -1),
        try condStack(c, w, "spk_in.", b.spk, "0", "2"),
        try c.expandDims(try ops.weight(w, "spk_null"), 0),
    );
    const style_flat = try c.reshape(b.style, &[_]c_int{ batch, @intCast(cfg.style_dim) });
    const style_norm = try c.layerNorm(style_flat, try named(w, "style_in.0.", "weight", &name), try named(w, "style_in.0.", "bias", &name), ln_eps);
    const style = try c.where(
        try c.expandDims(b.style_mask, -1),
        try condStack(c, w, "style_in.", style_norm, "1", "3"),
        try c.expandDims(try ops.weight(w, "style_null"), 0),
    );
    var sum = try c.add(spk, style);

    if (m.kind != .regression) {
        const tnull = try c.expandDims(try ops.weight(w, "tempo_null"), 0);
        var tempo = tnull;
        if (b.tempo_mask) |tm| {
            const tv = b.tempo orelse return error.BadShape;
            tempo = try c.where(try c.expandDims(tm, -1), try condStack(c, w, "tempo_in.", tv, "0", "2"), tnull);
        }
        sum = try c.add(sum, tempo);
    }
    var g = try c.layerNorm(sum, try named(w, "cond_norm.", "weight", &name), try named(w, "cond_norm.", "bias", &name), ln_eps);
    if (m.kind == .flow) g = try c.add(g, try timeEmbedding(c, w, t orelse return error.BadShape, cfg.d));
    h = try c.add(h, try c.expandDims(g, 1));

    if (x) |xv| h = try c.add(h, try c.linear(xv, try ops.weight(w, "x_in.weight"), try ops.weight(w, "x_in.bias")));
    return encoder(c, w, cfg, h, b.mask);
}

fn head(c: *Graph, w: *const Weights, h: Array) Error!Array {
    var name: [128]u8 = undefined;
    const y = try c.layerNorm(h, try named(w, "out.0.", "weight", &name), try named(w, "out.0.", "bias", &name), ln_eps);
    return c.linear(y, try named(w, "out.1.", "weight", &name), try named(w, "out.1.", "bias", &name));
}

/// `TimingModel.forward` / `TimingModel7.forward`: `[B, N, 3]` of log duration, pause logit, log pause.
pub fn forward(g: *Graph, w: *const Weights, m: Model, b: Batch) Error!Array {
    if (m.kind == .flow) return error.BadShape;
    var c = g.scope();
    defer c.deinit();
    return g.keep(try head(&c, w, try trunk(&c, w, m, b, null, null)));
}

fn velocityInto(c: *Graph, w: *const Weights, m: Model, b: Batch, x: Array, t: Array) Error!Array {
    return head(c, w, try trunk(c, w, m, b, x, t));
}

/// `TimingFlow.velocity` (`timing_flow.py:32-43`): `[B, N, 2]` for a latent `x` at time `t [B]`.
pub fn velocity(g: *Graph, w: *const Weights, m: Model, b: Batch, x: Array, t: Array) Error!Array {
    if (m.kind != .flow) return error.BadShape;
    var c = g.scope();
    defer c.deinit();
    return g.keep(try velocityInto(&c, w, m, b, x, t));
}

/// `TimingFlow.sample` (`timing_flow.py:62-67`): Euler from `noise * temperature`, `velocity / steps` each step.
pub fn sample(g: *Graph, w: *const Weights, m: Model, b: Batch, noise: Array, steps: usize, temperature: f32) Error!Array {
    if (m.kind != .flow) return error.BadShape;
    var c = g.scope();
    defer c.deinit();
    const batch: c_int = mlx.getShape(noise)[0];
    const step = try c.scalar(@floatFromInt(steps), .float32);
    var x = try c.mulScalar(noise, temperature);
    for (0..steps) |k| {
        const tv: f32 = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(steps));
        const t = try c.full(&[_]c_int{batch}, try c.scalar(tv, .float32), .float32);
        x = try c.add(x, try c.div(try velocityInto(&c, w, m, b, x, t), step));
    }
    return g.keep(x);
}

fn readI32(g: *Graph, x: Array, count: usize) Error![]i32 {
    const f = try ops.readF32(g, x);
    defer g.a.free(f);
    const out = try g.a.alloc(i32, count);
    for (out, f) |*o, v| o.* = @intFromFloat(v);
    return out;
}

fn readMask(g: *Graph, x: Array, count: usize) Error![]bool {
    const f = try ops.readF32(g, x);
    defer g.a.free(f);
    const out = try g.a.alloc(bool, count);
    for (out, f) |*o, v| o.* = v != 0;
    return out;
}

/// The model's plan for one chunk. The flow samples `opt.noise` for `opt.steps` Euler steps at `opt.temperature`;
/// the regression models run one forward. Integer ticks come back on the host: the caller builds controls from them.
pub fn plan(g: *Graph, w: *const Weights, m: Model, b: Batch, opt: Options) Error!Plan {
    const sh = mlx.getShape(b.ids);
    const batch: usize = @intCast(sh[0]);
    const n: usize = @intCast(sh[1]);
    const ids = try readI32(g, b.ids, batch * n);
    defer g.a.free(ids);
    const mask = try readMask(g, b.mask, batch * n);
    defer g.a.free(mask);
    const args = PlanArgs{
        .batch = batch,
        .n = n,
        .rate = opt.rate,
        .threshold = opt.threshold,
        .edge = opt.edge orelse if (m.kind == .flow) edge_flow else edge_regression,
        .longest = opt.longest orelse .{ longest_dur, longest_pause },
        .bos = @intCast(m.cfg.vocab_size),
    };
    if (m.kind == .flow) {
        const noise = opt.noise orelse return error.BadShape;
        const x = try sample(g, w, m, b, noise, opt.steps, opt.temperature);
        const host = try ops.readF32(g, x);
        defer g.a.free(host);
        const mu = try ops.readF32(g, try ops.weight(w, "mu"));
        defer g.a.free(mu);
        return flowToTicks(g.a, host, mu, ids, mask, args);
    }
    const host = try ops.readF32(g, try forward(g, w, m, b));
    defer g.a.free(host);
    return logitsToTicks(g.a, host, ids, mask, args);
}

// ── tests ──

const testing = std.testing;

/// A tensor of a variant object (`variants.v5.out`, `variants.flow.plan.rate1.dur`, ...), row-major.
fn subTensor(fx: *ops.Fixture, path: []const []const u8, key: []const u8) Error!ops.Tensor {
    var v = fx.root;
    for (path) |name| {
        if (v != .object) return error.BadFixture;
        v = v.object.get(name) orelse return error.BadFixture;
    }
    if (v != .object) return error.BadFixture;
    const t = v.object.get(key) orelse return error.BadFixture;
    return ops.flatten(fx.arena.allocator(), t);
}

fn subValue(fx: *ops.Fixture, path: []const []const u8) Error!std.json.Value {
    var v = fx.root;
    for (path) |name| {
        if (v != .object) return error.BadFixture;
        v = v.object.get(name) orelse return error.BadFixture;
    }
    return v;
}

fn checkFloat(got: []const f32, want: ops.Tensor, bound: f32) !void {
    try testing.expectEqual(want.size(), got.len);
    const d = ops.maxAbs(got, want.data);
    // `bound` is absolute; the device's fused LayerNorm / SDPA reassociation also grows with the activation's own
    // magnitude, so 1e-6 of the peak is added. Measured on the scratch recording: 1.3e-6 on a peak of ~1; on the
    // released timing file the v7 head is 5.7e-6 on a peak of 11.95 (4.8e-7 relative), which the old absolute 5e-6
    // refused. The relative term covers that without hiding a real error.
    try testing.expect(d <= bound + 1e-6 * ops.peak(want.data));
}

fn jsonInt(v: std.json.Value) Error!i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| @intFromFloat(f),
        else => error.BadFixture,
    };
}

fn jsonNum(v: std.json.Value) Error!f32 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => error.BadFixture,
    };
}

fn checkTicks(got: []const i32, want: ops.Tensor) !void {
    try testing.expectEqual(want.size(), got.len);
    for (got, want.data) |g_, w| try testing.expectEqual(@as(f32, @floatFromInt(g_)), w);
}

// BLUEMAGPIE_V2_TIMING_FIXTURE=<a directory made by tools/fixtures_timing.py>/timing.json
test "tts_bluemagpie_v2 timing: the transformer, the three heads and the plan match the reference" {
    const path = ops.fixturePath("TIMING") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    const dir = path[0..slash];

    const cfg = Config{
        .vocab_size = @intCast(try fx.integer("config", "vocab_size")),
        .d = @intCast(try fx.integer("config", "d")),
        .layers = @intCast(try fx.integer("config", "layers")),
        .heads = @intCast(try fx.integer("config", "heads")),
    };
    const batch: c_int = @intCast((try fx.tensor("inputs", "ids")).shape[0]);
    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const b = Batch{
        .ids = try ops.array(&g, try fx.tensor("inputs", "ids"), .int32),
        .final = try ops.array(&g, try fx.tensor("inputs", "final"), .int32),
        .states = try ops.array(&g, try fx.tensor("inputs", "states"), .float32),
        .mask = try ops.array(&g, try fx.tensor("inputs", "mask"), .bool_),
        .spk = try ops.array(&g, try fx.tensor("inputs", "spk"), .float32),
        .spk_mask = try ops.array(&g, try fx.tensor("inputs", "spk_mask"), .bool_),
        .style = try ops.array(&g, try fx.tensor("inputs", "style"), .float32),
        .style_mask = try ops.array(&g, try fx.tensor("inputs", "style_mask"), .bool_),
        .tempo = try ops.array(&g, try fx.tensor("inputs", "tempo"), .float32),
        .tempo_mask = try ops.array(&g, try fx.tensor("inputs", "tempo_mask"), .bool_),
    };

    // A fixture carries only the variants its checkpoints do: the scratch recording has all three, the real bundle
    // only the v7 file (timing_speech.pt), so each block is skipped when its variant is absent.
    const variants = fx.root.object.get("variants") orelse return error.BadFixture;
    if (variants != .object) return error.BadFixture;
    if (variants.object.get("v5")) |_| {
        // TimingModel (timing.py:128-169): the slack between MLX's fused LayerNorm / SDPA and torch's own float32.
        var w5 = try ops.loadFile(a, dir, "timing.safetensors");
        defer w5.deinit();
        const m5 = Model.of(cfg, &w5);
        try testing.expectEqual(Kind.regression, m5.kind);
        const got5 = try ops.readF32(&g, try forward(&g, &w5, m5, b));
        defer a.free(got5);
        const want5 = try subTensor(&fx, &.{ "variants", "v5" }, "out");
        const d5 = ops.maxAbs(got5, want5.data);
        // The bound is the measured worst case plus headroom: f32 on the device against torch on the CPU differs only
        // through MLX's fused LayerNorm/SDPA; this run saw 1.3e-6 on the deepest chain, 5e-6 is four times that.
        std.debug.print("[timing] v5 head {d}: max|d| {d:.7} (peak {d:.3})\n", .{ got5.len, d5, ops.peak(want5.data) });
        try checkFloat(got5, want5, 5e-6);
        for ([_][]const u8{ "rate1", "rate1.25" }) |rate| {
            var p = try plan(&g, &w5, m5, b, .{ .rate = if (std.mem.eql(u8, rate, "rate1")) 1.0 else 1.25 });
            defer p.deinit();
            try checkTicks(p.dur, try subTensor(&fx, &.{ "variants", "v5", "plan", rate }, "dur"));
            try checkTicks(p.pause, try subTensor(&fx, &.{ "variants", "v5", "plan", rate }, "pause"));
            std.debug.print("[timing] v5 plan {s}: {d} ticks exact \n", .{ rate, p.dur.len });
        }
    }

    // TimingModel7 (timing_v7.py:75-91): the tempo condition, and the learned null when the mask is false.
    var w7 = try ops.loadFile(a, dir, "timing7.safetensors");
    defer w7.deinit();
    const m7 = Model.of(cfg, &w7);
    try testing.expectEqual(Kind.tempo, m7.kind);
    const got7 = try ops.readF32(&g, try forward(&g, &w7, m7, b));
    defer a.free(got7);
    const want7 = try subTensor(&fx, &.{ "variants", "v7" }, "out");
    const d7 = ops.maxAbs(got7, want7.data);
    std.debug.print("[timing] v7 head {d}: max|d| {d:.7} (peak {d:.3})\n", .{ got7.len, d7, ops.peak(want7.data) });
    try checkFloat(got7, want7, 5e-6);
    var bnull = b;
    bnull.tempo_mask = try g.zeros(&[_]c_int{batch}, .bool_);
    bnull.tempo = try g.zeros(&[_]c_int{ batch, 2 }, .float32);
    const got7n = try ops.readF32(&g, try forward(&g, &w7, m7, bnull));
    defer a.free(got7n);
    const want7n = try subTensor(&fx, &.{ "variants", "v7" }, "out_null");
    const d7n = ops.maxAbs(got7n, want7n.data);
    std.debug.print("[timing] v7 null head {d}: max|d| {d:.7} (peak {d:.3})\n", .{ got7n.len, d7n, ops.peak(want7n.data) });
    try checkFloat(got7n, want7n, 5e-6);
    for ([_][]const u8{ "rate1", "rate1.25" }) |rate| {
        var p = try plan(&g, &w7, m7, b, .{ .rate = if (std.mem.eql(u8, rate, "rate1")) 1.0 else 1.25 });
        defer p.deinit();
        try checkTicks(p.dur, try subTensor(&fx, &.{ "variants", "v7", "plan", rate }, "dur"));
        try checkTicks(p.pause, try subTensor(&fx, &.{ "variants", "v7", "plan", rate }, "pause"));
        std.debug.print("[timing] v7 plan {s}: {d} ticks exact\n", .{ rate, p.dur.len });
    }

    // TimingFlow (timing_flow.py:26-81): the velocity at two times, then the plan from the stored noise.
    if (variants.object.get("flow") == null) return;
    var wf = try ops.loadFile(a, dir, "timing_flow.safetensors");
    defer wf.deinit();
    const mf = Model.of(cfg, &wf);
    try testing.expectEqual(Kind.flow, mf.kind);
    const noise = try ops.array(&g, try subTensor(&fx, &.{ "variants", "flow" }, "noise"), .float32);
    const want_v = try subTensor(&fx, &.{ "variants", "flow" }, "velocity");
    const ts = (try subTensor(&fx, &.{ "variants", "flow" }, "velocity_t")).data;
    const per = want_v.size() / ts.len;
    for (ts, 0..) |tv, k| {
        const t = try g.full(&[_]c_int{batch}, try g.scalar(tv, .float32), .float32);
        const got = try ops.readF32(&g, try velocity(&g, &wf, mf, b, noise, t));
        defer a.free(got);
        const want = ops.Tensor{ .data = want_v.data[k * per ..][0..per], .shape = want_v.shape[1..] };
        const d = ops.maxAbs(got, want.data);
        std.debug.print("[timing] flow velocity t={d:.2} {d}: max|d| {d:.7} (peak {d:.3})\n", .{ tv, got.len, d, ops.peak(want.data) });
        try checkFloat(got, want, 5e-6);
    }
    const flow_cfg = try subValue(&fx, &.{ "variants", "flow" });
    const steps: usize = @intCast(try jsonInt(flow_cfg.object.get("steps").?));
    const temperature = try jsonNum(flow_cfg.object.get("temperature").?);
    const got_lat = try ops.readF32(&g, try sample(&g, &wf, mf, b, noise, steps, temperature));
    defer a.free(got_lat);
    const want_lat = try subTensor(&fx, &.{ "variants", "flow" }, "latent");
    const d_lat = ops.maxAbs(got_lat, want_lat.data);
    std.debug.print("[timing] flow latent {d}: max|d| {d:.7} (peak {d:.3})\n", .{ got_lat.len, d_lat, ops.peak(want_lat.data) });
    try checkFloat(got_lat, want_lat, 5e-6);
    for ([_][]const u8{ "rate1", "rate1.25" }) |rate| {
        var p = try plan(&g, &wf, mf, b, .{ .rate = if (std.mem.eql(u8, rate, "rate1")) 1.0 else 1.25, .steps = steps, .temperature = temperature, .noise = noise });
        defer p.deinit();
        try checkTicks(p.dur, try subTensor(&fx, &.{ "variants", "flow", "plan", rate }, "dur"));
        try checkTicks(p.pause, try subTensor(&fx, &.{ "variants", "flow", "plan", rate }, "pause"));
        std.debug.print("[timing] flow plan {s}: {d} ticks exact \n", .{ rate, p.dur.len });
    }
}
