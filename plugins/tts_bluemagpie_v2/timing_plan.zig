//! The timing plan, MLX-free: the reference's host-side numbers, pure Zig so they run under `zig build test`.
//!
//! `timing.sequence` (`renderer-v5/timing.py:30-42`) builds one chunk's ids / word ends / states; `TimingModel.plan`
//! and `TimingFlow.plan` (`timing.py:160-169`, `renderer-v6/timing_flow.py:76-81`) turn the head into integer ticks;
//! `Engine.lock_tempo` (`engine.py:642-661`) fixes the tempo and `Engine._prepare`'s spread (`engine.py:731-733`)
//! restores the duration variance; `timing_v7.mu_table` (`timing_v7.py:52-57`) is the per-symbol log-duration table.
//!
//! Nothing here touches a device: the floats arrive as host slices and the integers leave as host slices, which is
//! what the plugin's planner needs (it folds the ticks into 100 Hz control cells). The module that runs the model
//! owns the tensors and calls in here.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const Error = error{ OutOfMemory, BadShape, UnknownSymbol, BadFixture };

/// `prosody.SIL`; a silence unit folds its ticks into the pause before it (`timing.py:34-35`).
pub const SIL = "<silence>";

/// `engine.py:101`: the log length added to every phone when the plan is read as a tempo (`Engine.lock_tempo`).
pub const TEMPO_CAL: f64 = 0.075;

/// The flow's decoding constants (`timing_flow.py:23`).
pub const S_D: f32 = 0.5;
pub const P0: f32 = 1.0;
pub const S_P: f32 = 1.5;

/// `timing.py:165-168`, `timing_flow.py:70,76`: phone and pause clamps, and the lead/trail pause by model.
pub const longest_dur: f32 = 80;
pub const longest_pause: f32 = 150;
pub const edge_regression = [2]f32{ 5, 30 };
pub const edge_flow = [2]f32{ 25, 28 };

/// Integer ticks per position: `dur` and `pause` are `[B, N]`, 0 on BOS and on padding.
pub const Plan = struct {
    dur: []i32,
    pause: []i32,
    batch: usize,
    n: usize,
    a: Allocator,

    pub fn deinit(self: *Plan) void {
        self.a.free(self.dur);
        self.a.free(self.pause);
    }
};

/// numpy's and torch's `round`: half to even, unlike `@round` (`np.round`, `Tensor.round`).
pub fn roundEven(x: f64) f64 {
    const f = @floor(x);
    const frac = x - f;
    if (frac > 0.5) return f + 1;
    if (frac < 0.5) return f;
    return if (@mod(f, 2.0) == 0) f else f + 1;
}

/// `np.clip(np.round(x), lo, hi).astype(int)`.
fn clampRound(x: f64, lo: f32, hi: f32) i32 {
    const r = roundEven(x);
    return @intFromFloat(@min(@max(r, @as(f64, lo)), @as(f64, hi)));
}

fn sigmoid(x: f32) f64 {
    return 1.0 / (1.0 + @exp(-@as(f64, x)));
}

pub const PlanArgs = struct {
    batch: usize,
    n: usize,
    rate: f32,
    threshold: f32,
    edge: [2]f32,
    longest: [2]f32,
    bos: i32,
};

fn newPlan(a: Allocator, p: PlanArgs) Error!Plan {
    const dur = try a.alloc(i32, p.batch * p.n);
    errdefer a.free(dur);
    const pause = try a.alloc(i32, p.batch * p.n);
    return .{ .dur = dur, .pause = pause, .batch = p.batch, .n = p.n, .a = a };
}

/// `TimingModel.plan` (`timing.py:160-169`) over the float head: `dur` 0 on BOS, `pause` where the logit wins, both
/// zeroed on padding and the lead/trail pauses clamped to `edge`.
pub fn logitsToTicks(a: Allocator, o: []const f32, ids: []const i32, mask: []const bool, p: PlanArgs) Error!Plan {
    var plan = try newPlan(a, p);
    for (0..p.batch) |j| {
        var last: usize = 0;
        for (0..p.n) |k| {
            if (mask[j * p.n + k]) last = k;
        }
        for (0..p.n) |k| {
            const ix = j * p.n + k;
            const dur: i32 = if (ids[ix] == p.bos) 0 else clampRound(@exp(o[ix * 3]) / p.rate, 2, p.longest[0]);
            const pause: i32 = if (sigmoid(o[ix * 3 + 1]) > p.threshold) clampRound(@exp(o[ix * 3 + 2]) / p.rate, 3, p.longest[1]) else 0;
            plan.dur[ix] = if (mask[ix]) dur else 0;
            plan.pause[ix] = if (mask[ix]) pause else 0;
        }
        for ([_]usize{ 0, last }) |k| {
            const ix = j * p.n + k;
            plan.pause[ix] = @intFromFloat(@min(@max(@as(f32, @floatFromInt(plan.pause[ix])), p.edge[0]), p.edge[1]));
        }
    }
    return plan;
}

/// `TimingFlow.plan` (`timing_flow.py:76-81`) over the sampled latent: `exp(x0 S_D + mu[id])` ticks, a pause when
/// `expm1(min(x1 S_P + P0, 6)) >= 2` (the `threshold` is not used: the draw says whether there is a pause).
pub fn flowToTicks(a: Allocator, x: []const f32, mu: []const f32, ids: []const i32, mask: []const bool, p: PlanArgs) Error!Plan {
    var plan = try newPlan(a, p);
    for (0..p.batch) |j| {
        var last: usize = 0;
        for (0..p.n) |k| {
            if (mask[j * p.n + k]) last = k;
        }
        for (0..p.n) |k| {
            const ix = j * p.n + k;
            const id: usize = @intCast(ids[ix]);
            const dur: i32 = if (ids[ix] == p.bos) 0 else clampRound(@exp(x[ix * 2] * S_D + mu[id]) / p.rate, 2, p.longest[0]);
            const secs = std.math.expm1(@min(x[ix * 2 + 1] * S_P + P0, 6.0));
            const pause: i32 = if (secs >= 2.0) clampRound(secs / p.rate, 3, p.longest[1]) else 0;
            plan.dur[ix] = if (mask[ix]) dur else 0;
            plan.pause[ix] = if (mask[ix]) pause else 0;
        }
        for ([_]usize{ 0, last }) |k| {
            const ix = j * p.n + k;
            plan.pause[ix] = @intFromFloat(@min(@max(@as(f32, @floatFromInt(plan.pause[ix])), p.edge[0]), p.edge[1]));
        }
    }
    return plan;
}

// ── the engine's corrections ──

/// `timing_v7.mu_table` (`timing_v7.py:52-57`): per-id mean log duration, `len(vocab) + 1` rows, the last (BOS)
/// and every missing symbol at 1.8; a stressed English row falls back to its plain row (`timing_v7.py:56`).
pub fn muTable(a: Allocator, vocab: *const std.StringHashMapUnmanaged(u32), table: *const std.StringHashMapUnmanaged(f32)) Error![]f32 {
    var rows: usize = 1;
    var it = vocab.iterator();
    while (it.next()) |e| rows = @max(rows, e.value_ptr.* + 2);
    const mu = try a.alloc(f32, rows);
    @memset(mu, 1.8);
    var it2 = vocab.iterator();
    while (it2.next()) |e| {
        const name = e.key_ptr.*;
        mu[e.value_ptr.*] = table.get(name) orelse table.get(symbolBase(name)) orelse 1.8;
    }
    return mu;
}

/// `english_stress.base` (`english_stress.py:27-29`): `en_AA1` -> `en_AA`, anything else unchanged.
pub fn symbolBase(symbol: []const u8) []const u8 {
    if (symbol.len > 4 and std.mem.startsWith(u8, symbol, "en_") and symbol[symbol.len - 1] == '1') return symbol[0 .. symbol.len - 1];
    return symbol;
}

/// `Engine.lock_tempo` (`engine.py:642-661`): without a tempo condition, every phone grows by `exp(tempo_cal)` and
/// the chunk slows by `rate`; with one, durations are scaled until `tau` matches (x0.8..1.25), inner pauses until
/// `pi` does (x0.7..1.5), then `rate` applies.
///
/// The rows are the model's own, BOS first: `ids`, `dur` and `pause` are all `n + 1` long, `dur[0]` stays 0,
/// `pause[0]` is the lead and `pause[n]` the trail (`engine.py:722-726` calls this on the model's plan and
/// `engine.py:745` hands `dur[1:]` to `plan_chunk`); `d[sp]` with `sp = arange(1, len(d))` is that slice.
pub fn lockTempo(a: Allocator, ids: []const i32, dur: []i32, pause: []i32, rate: f64, tempo: ?[2]f64, tau: [2]f64, pi: [2]f64, mu: []const f32, tempo_cal: f64) Error!void {
    std.debug.assert(ids.len == dur.len and pause.len == dur.len);
    if (tempo == null) {
        const cal = @exp(tempo_cal);
        for (1..dur.len) |k| dur[k] = clampRound(@as(f64, @floatFromInt(dur[k])) * cal / rate, 2, longest_dur);
        for (pause) |*p| {
            if (p.* > 0) p.* = clampRound(@as(f64, @floatFromInt(p.*)) / rate, 3, longest_pause);
        }
        return;
    }
    const t = tempo.?;
    const tau_req: f64 = tau[0] + tau[1] * t[0] + tempo_cal;
    const pi_req: f64 = std.math.clamp(pi[0] + pi[1] * t[1], 0.0, 0.45);

    const d = try a.alloc(f64, dur.len);
    defer a.free(d);
    const p = try a.alloc(f64, pause.len);
    defer a.free(p);
    for (dur, 0..) |v, k| d[k] = @floatFromInt(v);
    for (pause, 0..) |v, k| p[k] = @floatFromInt(v);

    var mean: f64 = 0;
    for (1..d.len) |k| mean += @log(@max(d[k], 1.0)) - @as(f64, mu[@intCast(ids[k])]);
    if (d.len > 1) mean /= @as(f64, @floatFromInt(d.len - 1));
    const dur_scale = std.math.clamp(@exp(tau_req - mean), 0.8, 1.25);
    var dsum: f64 = 0;
    for (1..d.len) |k| {
        d[k] *= dur_scale;
        dsum += d[k];
    }
    if (p.len > 2) {
        var inner: f64 = 0;
        for (p[1 .. p.len - 1]) |v| inner += v;
        if (inner > 0) {
            const p_scale = std.math.clamp(pi_req / (1.0 - pi_req) * dsum / inner, 0.7, 1.5);
            for (p[1 .. p.len - 1]) |*v| v.* *= p_scale;
        }
    }
    for (1..dur.len) |k| dur[k] = clampRound(d[k] / rate, 2, longest_dur);
    for (pause, 0..) |*v, k| v.* = if (p[k] > 0) clampRound(p[k] / rate, 3, longest_pause) else 0;
}

/// `Engine._prepare`'s spread (`engine.py:731-733`): each phone's deviation from `mu` is multiplied by `spread`,
/// the total phone time preserved (2..80). Run after `lockTempo`.
pub fn spreadDurations(a: Allocator, ids: []const i32, dur: []i32, mu: []const f32, spread: f64) Error!void {
    if (dur.len < 2 or spread == 1.0) return;
    const count = dur.len - 1;
    var total: f64 = 0;
    var mean: f64 = 0;
    for (dur[1..], 0..) |v, i| {
        total += @as(f64, @floatFromInt(v));
        mean += @log(@max(@as(f64, @floatFromInt(v)), 1.0)) - @as(f64, mu[@intCast(ids[i + 1])]);
    }
    mean /= @as(f64, @floatFromInt(count));
    const xs = try a.alloc(f64, count);
    defer a.free(xs);
    var sum_x: f64 = 0;
    for (dur[1..], 0..) |v, i| {
        const m = @as(f64, mu[@intCast(ids[i + 1])]);
        const r = @log(@max(@as(f64, @floatFromInt(v)), 1.0)) - m;
        xs[i] = @exp(m + mean + spread * (r - mean));
        sum_x += xs[i];
    }
    for (dur[1..], 0..) |*v, i| v.* = clampRound(xs[i] * total / sum_x, 2, longest_dur);
}

// ── the timing batch ──

pub const Sequence = struct {
    ids: []i32,
    final: []i32,
    dur: []f32,
    pause: []f32,
    states: []f32,
    n: usize,
    state_dim: usize,
    a: Allocator,

    pub fn deinit(self: *Sequence) void {
        self.a.free(self.ids);
        self.a.free(self.final);
        self.a.free(self.dur);
        self.a.free(self.pause);
        self.a.free(self.states);
    }
};

/// `timing.sequence` (`timing.py:30-42`): BOS + the spoken units, each `<silence>` folded into the pause of the
/// position before it; `final` is 1 at BOS, at the last position and wherever the bound token changes. `states` is
/// `[units, state_dim]` indexed by the unit, BOS carrying zeros.
pub fn sequence(a: Allocator, phones: []const []const u8, dur: []const f32, token: []const i32, states: []const f32, state_dim: usize, vocab: *const std.StringHashMapUnmanaged(u32)) Error!Sequence {
    std.debug.assert(dur.len == phones.len and token.len == phones.len and states.len == phones.len * state_dim);
    var spoken: usize = 0;
    for (phones) |p| {
        if (!std.mem.eql(u8, p, SIL)) spoken += 1;
    }
    if (spoken == 0) return error.BadShape;
    const n = spoken + 1;
    var seq = Sequence{
        .ids = try a.alloc(i32, n),
        .final = try a.alloc(i32, n),
        .dur = try a.alloc(f32, n),
        .pause = try a.alloc(f32, n),
        .states = try a.alloc(f32, n * state_dim),
        .n = n,
        .state_dim = state_dim,
        .a = a,
    };
    errdefer seq.deinit();
    const tok = try a.alloc(i32, n);
    defer a.free(tok);
    @memset(seq.states[0..state_dim], 0);
    seq.ids[0] = @intCast(vocab.count());
    tok[0] = -1;
    seq.dur[0] = 0;
    seq.pause[0] = 0;
    var pos: usize = 1;
    for (phones, 0..) |p, u| {
        if (std.mem.eql(u8, p, SIL)) {
            seq.pause[pos - 1] += dur[u];
            continue;
        }
        const id = vocab.get(p) orelse return error.UnknownSymbol;
        seq.ids[pos] = @intCast(id);
        tok[pos] = token[u];
        seq.dur[pos] = @max(dur[u], 1.0);
        seq.pause[pos] = 0;
        @memcpy(seq.states[pos * state_dim ..][0..state_dim], states[u * state_dim ..][0..state_dim]);
        pos += 1;
    }
    for (seq.final) |*f| f.* = 1;
    for (1..n - 1) |i| seq.final[i] = @intFromBool(tok[i] != tok[i + 1]);
    return seq;
}

// ── tests (MLX-free; the fixture is the one `tools/fixtures_timing.py` writes) ──

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// The reader below is `ops.Fixture`'s shape (the integrated tree re-exports it as `fixture.zig`); this file stays
/// import-free of the device, so its tests can be added to the `config.zig` test root.
const Tensor = struct { data: []f32, shape: []usize };

fn get(v: std.json.Value, key: []const u8) Error!std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn descends(v: std.json.Value, path: []const []const u8) Error!std.json.Value {
    var out = v;
    for (path) |name| out = try get(out, name);
    return out;
}

fn flatten(a: Allocator, v: std.json.Value) Error!Tensor {
    var shape: std.ArrayList(usize) = .empty;
    var data: std.ArrayList(f32) = .empty;
    var depth: usize = 0;
    try walk(a, &shape, &data, &depth, v);
    return .{ .data = try data.toOwnedSlice(a), .shape = try shape.toOwnedSlice(a) };
}

fn walk(a: Allocator, shape: *std.ArrayList(usize), data: *std.ArrayList(f32), depth: *usize, v: std.json.Value) Error!void {
    switch (v) {
        .integer => |i| try data.append(a, @floatFromInt(i)),
        .float => |f| try data.append(a, @floatCast(f)),
        .array => |items| {
            if (depth.* == shape.items.len) {
                try shape.append(a, items.items.len);
            } else if (shape.items[depth.*] != items.items.len) {
                return error.BadFixture;
            }
            depth.* += 1;
            for (items.items) |item| try walk(a, shape, data, depth, item);
            depth.* -= 1;
        },
        else => return error.BadFixture,
    }
}

fn ints(a: Allocator, v: std.json.Value) Error![]i32 {
    const t = try flatten(a, v);
    const out = try a.alloc(i32, t.data.len);
    for (out, t.data) |*o, f| o.* = @intFromFloat(f);
    return out;
}

fn number(v: std.json.Value) Error!f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadFixture,
    };
}

fn open(a: Allocator, path: []const u8) Error!std.json.Value {
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadFixture;
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    const body = rs.interface.allocRemaining(a, .limited(1 << 30)) catch return error.BadFixture;
    return std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch error.BadFixture;
}

test "tts_bluemagpie_v2 timing_plan: round is half to even, as numpy's" {
    try testing.expectEqual(@as(f64, 2), roundEven(2.5));
    try testing.expectEqual(@as(f64, 4), roundEven(3.5));
    try testing.expectEqual(@as(f64, -2), roundEven(-2.5));
    try testing.expectEqual(@as(f64, 3), roundEven(2.51));
    try testing.expectEqualStrings("en_AA", symbolBase("en_AA1"));
    try testing.expectEqualStrings("en_AA2", symbolBase("en_AA2"));
    try testing.expectEqualStrings("zh_017", symbolBase("zh_017"));
}

test "tts_bluemagpie_v2 timing_plan: sequence, mu_table, lock_tempo and spread replay the reference" {
    const z = getenv("BLUEMAGPIE_V2_TIMING_FIXTURE") orelse return error.SkipZigTest;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const root = try open(a, std.mem.span(z));

    // The symbol table, id = its index (timing_v7.vocabulary_of, timing_v7.py:119-123).
    var vocab: std.StringHashMapUnmanaged(u32) = .empty;
    for ((try get(root, "vocabulary")).array.items, 0..) |item, i| try vocab.put(a, item.string, @intCast(i));

    var table: std.StringHashMapUnmanaged(f32) = .empty;
    const stats_mu = try descends(root, &.{ "stats", "mu" });
    var it = stats_mu.object.iterator();
    while (it.next()) |e| try table.put(a, e.key_ptr.*, @floatCast(e.value_ptr.float));

    const mu = try muTable(a, &vocab, &table);
    const want_mu = try flatten(a, try get(try get(root, "outputs"), "mu"));
    try testing.expectEqual(want_mu.data.len, mu.len);
    for (mu, want_mu.data) |got, want| try testing.expectEqual(want, got);

    for ((try get(root, "sequence")).array.items) |case| {
        const ph = (try get(case, "phones")).array.items;
        const phones = try a.alloc([]const u8, ph.len);
        for (ph, 0..) |p, i| phones[i] = p.string;
        const dur = (try flatten(a, try get(case, "dur"))).data;
        const token = try ints(a, try get(case, "token"));
        const st = (try flatten(a, try get(case, "states"))).data;
        const seq = try sequence(a, phones, dur, token, st, 1536, &vocab);
        const out_ids = try ints(a, try get(case, "out_ids"));
        const out_final = try ints(a, try get(case, "out_final"));
        const out_dur = (try flatten(a, try get(case, "out_dur"))).data;
        const out_pause = (try flatten(a, try get(case, "out_pause"))).data;
        const out_states = (try flatten(a, try get(case, "out_states"))).data;
        try testing.expectEqualSlices(i32, out_ids, seq.ids);
        try testing.expectEqualSlices(i32, out_final, seq.final);
        try testing.expectEqualSlices(f32, out_dur, seq.dur);
        try testing.expectEqualSlices(f32, out_pause, seq.pause);
        try testing.expectEqualSlices(f32, out_states, seq.states);
    }

    const lt = try get(root, "lock_tempo");
    const tau_j = (try get(lt, "tau")).array.items;
    const pi_j = (try get(lt, "pi")).array.items;
    const tau = [2]f64{ try number(tau_j[0]), try number(tau_j[1]) };
    const pi = [2]f64{ try number(pi_j[0]), try number(pi_j[1]) };
    for ((try get(lt, "cases")).array.items) |case| {
        const ids = try ints(a, try get(case, "ids"));
        const dur = try ints(a, try get(case, "dur"));
        const pause = try ints(a, try get(case, "pause"));
        const want_dur = try ints(a, try get(try get(case, "expected"), "dur"));
        const want_pause = try ints(a, try get(try get(case, "expected"), "pause"));
        var tempo: ?[2]f64 = null;
        if (try get(case, "tempo") != .null) {
            const tv = (try flatten(a, try get(case, "tempo"))).data;
            tempo = .{ tv[0], tv[1] };
        }
        try lockTempo(a, ids, dur, pause, try number(try get(case, "rate")), tempo, tau, pi, mu, try number(try get(case, "tempo_cal")));
        try testing.expectEqualSlices(i32, want_dur, dur);
        try testing.expectEqualSlices(i32, want_pause, pause);
    }

    for ((try get(try get(root, "spread"), "cases")).array.items) |case| {
        const ids = try ints(a, try get(case, "ids"));
        const dur = try ints(a, try get(case, "dur"));
        const want = try ints(a, try get(case, "expected"));
        try spreadDurations(a, ids, dur, mu, try number(try get(case, "spread")));
        try testing.expectEqualSlices(i32, want, dur);
    }
}
