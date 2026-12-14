//! The flow renderer: the velocity at one ODE time, and the Euler sampler the release runs.
//!
//! `FlowV6f` (`renderer-v6/model_v6.py:30-46`) is `FlowV4d` (`renderer-v5/model_v4d.py:16-47`) is `FlowV2`
//! (`renderer-v2/model_v2.py:38-93`) is `AcousticFlow.forward`
//! (`src/barbet_speech/models/acoustic_flow.py:33-111`): a causal multiscale ConvNet over the `[1, T50, 32]`
//! latent, conditioned per frame on `hard` and `context`, globally on speaker, style and the measured recording
//! condition, and on one scalar ODE time `t`. There is no attention anywhere; every mixing op is a causal
//! depthwise `Conv1d(k=3, dilation=1+i%3)` plus a per-frame MLP.
//!
//! `hard` (the score encoder's output, 768 wide) and `context` (the acoustic bridge's) arrive at 50 Hz; `known`
//! is the latent prefix a continuation chunk carries (`renderer-v5/engine.py:791-800`), masked by its own region;
//! `rec` is the clip's 17 measured columns (`renderer-v6/model_v6.py:25-27`). The last three are optional
//! arguments: a pack without `flow.rec_in.*` is a v4d and is reached with `rec = null`.
//!
//! The release samples with `fast_flow.sample` (`renderer-v5/fast_flow.py:19-86`), not with the step-by-step
//! `model_v2.sample`: `fast_flow.supported` (`:19-21`) asks only for the v2 global condition, which every
//! released renderer has, and `init` here refuses a pack that lacks it. That sampler computes `base` (hard,
//! context, known) and `inject` (the per-block projections of the global condition) once per chunk and runs the
//! unconditional and conditional passes as one batch.
//!
//! The guidance of a step is a pure function of the step and the per-frame tail weights
//! (`renderer-v2/model_v2.py:164-196`, `renderer-v5/engine.py:66-73,141-155,849-867`): `plan` turns a constant,
//! a `linear:START:END` or an `interval:SCALE:LO:HI` schedule plus the tail rule into one guidance row per step.
//! They live in `flow_plan.zig`, which imports no MLX, so their tests need neither a device nor a pack.
//!
//! Weights are the reference's own state-dict keys under `flow.` (`renderer_config.json` and
//! `renderer.safetensors`), float32 as the renderer ships (`brief-models.md` §6). A sequence is `[B, T, C]`.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const ops = @import("ops.zig");

const Graph = ops.Graph;
const Array = ops.Array;

/// The guidance plan is pure Zig over the schedule and the tail weights; it lives in its own file so that its tests
/// run without MLX (`flow_plan.zig`).
const planner = @import("flow_plan.zig");
pub const Guidance = planner.Guidance;
pub const Row = planner.Row;
pub const Tail = planner.Tail;
pub const Unit = planner.Unit;
pub const TailRule = planner.TailRule;
pub const parseGuidance = planner.parseGuidance;
pub const guidanceAt = planner.guidanceAt;
pub const tailWeights = planner.tailWeights;
pub const plan = planner.plan;
pub const planDeinit = planner.planDeinit;

/// Torch's LayerNorm and both renderer norms (`model_v2.py:40,51`, `layers.py:76`) keep torch's default eps.
const ln_eps: f32 = 1e-5;

/// `renderer_config.json`'s `flow.{width,depth,score_width}` and the codec's latent width: 1024 / 12 / 768 / 32
/// (`brief-models.md` §1.6). `rec_cols` is `len(REC_COLS)` (`renderer-v6/model_v6.py:25-27`).
pub const Geometry = struct {
    latent_dim: usize = 32,
    width: usize = 1024,
    depth: usize = 12,
    condition_dim: usize = 768,
    rec_cols: usize = 17,
};

/// The conditions of one velocity call. Every tensor is float32; masks are 0/1 and widened with `>`.
/// `hard` and `context` are `[B, T, condition_dim]`, `valid` and `known_mask` are `[B, T]`, `known` is
/// `[B, T, latent_dim]`, `style` is the reference's `[B, 2, 1536]` flattened to `[B, 3072]`
/// (`model_v2.py:58`), and `rec` with `rec_mask` is `[B, rec_cols]`.
pub const Conditions = struct {
    hard: Array,
    context: ?Array = null,
    valid: ?Array = null,
    known: ?Array = null,
    known_mask: ?Array = null,
    speaker: ?Array = null,
    speaker_mask: ?Array = null,
    style: ?Array = null,
    style_mask: ?Array = null,
    rec: ?Array = null,
    rec_mask: ?Array = null,
};

pub const Flow = struct {
    a: std.mem.Allocator,
    w: *const ops.Weights,
    geo: Geometry,

    /// Refuses a pack that does not carry every tensor the velocity always reads: the release's `FlowV6f`
    /// layout, which is what `fast_flow.supported` tests for (`renderer-v5/fast_flow.py:19-21`).
    pub fn init(a: std.mem.Allocator, w: *const ops.Weights, geo: Geometry) !Flow {
        if (geo.width == 0 or geo.depth == 0 or geo.latent_dim == 0 or geo.condition_dim == 0) return error.BadConfig;
        const f = Flow{ .a = a, .w = w, .geo = geo };
        try f.check();
        return f;
    }

    fn check(f: *const Flow) !void {
        for ([_][]const u8{
            "flow.input.weight",    "flow.input.bias",        "flow.hard.weight",     "flow.hard.bias",
            "flow.context.weight",  "flow.time.0.weight",     "flow.time.0.bias",     "flow.time.2.weight",
            "flow.time.2.bias",     "flow.down.weight",       "flow.down.bias",       "flow.up.weight",
            "flow.up.bias",         "flow.output.0.weight",   "flow.output.0.bias",   "flow.output.1.weight",
            "flow.output.1.bias",   "flow.spk_in.0.weight",   "flow.spk_in.0.bias",   "flow.spk_in.2.weight",
            "flow.spk_in.2.bias",   "flow.style_in.0.weight", "flow.style_in.0.bias", "flow.style_in.1.weight",
            "flow.style_in.1.bias", "flow.style_in.3.weight", "flow.style_in.3.bias", "flow.spk_null",
            "flow.style_null",      "flow.cond_norm.weight",  "flow.cond_norm.bias",
        }) |name| try f.require(name);
        inline for ([_][]const u8{ "fine", "coarse", "refine" }) |stage| {
            for (0..f.geo.depth) |i| {
                inline for ([_][]const u8{
                    "norm.weight", "norm.bias", "conv.weight", "conv.bias", "ff.0.weight", "ff.0.bias", "ff.2.weight", "ff.2.bias",
                }) |suffix| {
                    try f.requireOwned(try std.fmt.allocPrint(f.a, "flow." ++ stage ++ ".{d}." ++ suffix, .{i}));
                }
            }
        }
        for (0..3 * f.geo.depth) |k| {
            try f.requireOwned(try std.fmt.allocPrint(f.a, "flow.cond_blocks.{d}.weight", .{k}));
            try f.requireOwned(try std.fmt.allocPrint(f.a, "flow.cond_blocks.{d}.bias", .{k}));
        }
    }

    /// The tensor `name` of the pack, or the named error `MissingTensor` with a log line.
    fn require(f: *const Flow, name: []const u8) !void {
        _ = ops.weight(f.w, name) catch |err| {
            log.err("[tts_bluemagpie_v2] flow: {s}: {s}\n", .{ name, @errorName(err) });
            return err;
        };
    }

    fn requireOwned(f: *const Flow, name: []const u8) !void {
        defer f.a.free(name);
        return f.require(name);
    }

    fn tensor(f: *const Flow, name: []const u8) !Array {
        return ops.weight(f.w, name) catch |err| {
            log.err("[tts_bluemagpie_v2] flow: {s}: {s}\n", .{ name, @errorName(err) });
            return err;
        };
    }

    /// `x @ weight.T (+ bias)` for the pack's `prefix.weight` and `prefix.bias`.
    fn projectAt(f: *const Flow, g: *Graph, comptime fmt: []const u8, args: anytype, x: Array, bias: bool) !Array {
        const wname = try std.fmt.allocPrint(f.a, fmt ++ ".weight", args);
        defer f.a.free(wname);
        const w = try f.tensor(wname);
        if (!bias) return g.linear(x, w, null);
        const bname = try std.fmt.allocPrint(f.a, fmt ++ ".bias", args);
        defer f.a.free(bname);
        return g.linear(x, w, try f.tensor(bname));
    }

    fn project(f: *const Flow, g: *Graph, prefix: []const u8, x: Array, bias: bool) !Array {
        return f.projectAt(g, "{s}", .{prefix}, x, bias);
    }

    fn normalizeAt(f: *const Flow, g: *Graph, comptime fmt: []const u8, args: anytype, x: Array) !Array {
        const wname = try std.fmt.allocPrint(f.a, fmt ++ ".weight", args);
        defer f.a.free(wname);
        const bname = try std.fmt.allocPrint(f.a, fmt ++ ".bias", args);
        defer f.a.free(bname);
        return g.layerNorm(x, try f.tensor(wname), try f.tensor(bname), ln_eps);
    }

    fn normalize(f: *const Flow, g: *Graph, prefix: []const u8, x: Array) !Array {
        return f.normalizeAt(g, "{s}", .{prefix}, x);
    }

    /// The global condition `g = cond_norm(spk + style [+ rec])` (`renderer-v2/model_v2.py:51-62`,
    /// `renderer-v6/model_v6.py:32-46`), `[B, W]`. An absent input stays at the learned null vector, and a mask of
    /// 0 selects the null for that row (`torch.where`).
    fn globalCondition(f: *const Flow, g: *Graph, c: Conditions, b: usize) !Array {
        const sh = [_]c_int{ @intCast(b), @intCast(f.geo.width) };

        var spk = try g.broadcast(try f.tensor("flow.spk_null"), &sh);
        if (c.speaker) |e| {
            const h = try f.project(g, "flow.spk_in.0", e, true);
            const o = try f.project(g, "flow.spk_in.2", try g.silu(h), true);
            spk = if (c.speaker_mask) |m| try g.where(try positive(g, m), o, spk) else o;
        }
        var style = try g.broadcast(try f.tensor("flow.style_null"), &sh);
        if (c.style) |e| {
            // `conditions.style.reshape(b, -1)` (`model_v2.py:59`): the style is `[B, 2, 1536]` from the engine and
            // one 3072-wide vector to the flow.
            const flat = try g.reshape(e, &.{ @intCast(b), -1 });
            const h = try f.project(g, "flow.style_in.1", try f.normalize(g, "flow.style_in.0", flat), true);
            const o = try f.project(g, "flow.style_in.3", try g.silu(h), true);
            style = if (c.style_mask) |m| try g.where(try positive(g, m), o, style) else o;
        }
        var cond = try g.add(spk, style);
        if (c.rec) |r| cond = try g.add(cond, try f.recording(g, c, r));
        return f.normalize(g, "flow.cond_norm", cond);
    }

    /// The recording term of `FlowV6f.global_condition` (`renderer-v6/model_v6.py:42-44`): the columns
    /// standardised by the pack's `rec_mean`/`rec_sd`, clamped to ±3, NaNs zeroed, the mask concatenated as more
    /// columns, through `rec_in`, and gated by `any(rec_mask)` (`m.amax(-1, keepdim=True)`), so a clip without a
    /// recording adds nothing.
    fn recording(f: *const Flow, g: *Graph, c: Conditions, rec: Array) !Array {
        const mask = c.rec_mask orelse return error.BadConfig;
        const z = try g.div(try g.sub(rec, try f.tensor("flow.rec_mean")), try f.tensor("flow.rec_sd"));
        const clamped = try g.minimum(try g.maximum(z, try g.scalarLike(z, -3)), try g.scalarLike(z, 3));
        // `clamp` keeps a NaN and `nan_to_num(0.0)` (`:44`) then clears it; after the clamp only NaN is non-finite.
        const finite = try g.call(mlx.mlx_isfinite, .{clamped});
        const clean = try g.mul(try g.where(finite, clamped, try g.scalarLike(clamped, 0)), mask);
        const h = try f.project(g, "flow.rec_in.0", try g.concat(&.{ clean, mask }, -1), true);
        const o = try f.project(g, "flow.rec_in.2", try g.silu(h), true);
        return g.mul(o, try g.max(mask, -1, true));
    }
};

/// `x > 0.5` on a `[...]` 0/1 mask: the boolean `torch.where` takes.
fn positive(g: *Graph, m: Array) !Array {
    return g.greater(m, try g.scalarLike(m, 0.5));
}

/// `time = MLP(concat(sin(phase), cos(phase)))` for `phase = t * exp(-ln(1e4)/15 * i) * 1000`
/// (`renderer-v2/model_v2.py:70-73`), `[N, 1, W]` so it broadcasts over frames.
fn timeEmbed(f: *const Flow, g: *Graph, t: Array) !Array {
    const h = try f.project(g, "flow.time.0", try ops.fourier(g, t, 16, 10000.0, 1000.0), true);
    return g.expandDims(try f.project(g, "flow.time.2", try g.silu(h), true), 1);
}

/// `paired_mask = pad(valid, frames % 2).reshape(B, -1, 2).any(-1)` (`acoustic_flow.py:101-106`): one row per pair
/// of frames, 1 when either frame of the pair is valid. An odd frame count pads one false frame at the end.
fn pairedMask(g: *Graph, valid: Array, frames: usize) !Array {
    const b = mlx.getShape(valid)[0];
    const padded = try g.padAxis(valid, 1, 0, @intCast(frames % 2));
    const pairs = try g.reshape(padded, &[_]c_int{ b, -1, 2 });
    const any = try g.greater(try g.sum(pairs, -1, false), try g.scalar(0, .float32));
    return g.astype(any, .float32);
}

/// `SequenceBlock` (`src/barbet_speech/models/layers.py:76-88`): `x + ff(conv_dw(norm(x)))`, masked at the end;
/// the convolution is causal with dilation `1 + i % 3`, the kernel exactly as torch stores it.
fn sequenceBlock(f: *const Flow, g: *Graph, comptime stage: []const u8, i: usize, x: Array, mask: Array) !Array {
    const norm = try f.normalizeAt(g, "flow." ++ stage ++ ".{d}.norm", .{i}, x);
    const wname = try std.fmt.allocPrint(f.a, "flow." ++ stage ++ ".{d}.conv.weight", .{i});
    defer f.a.free(wname);
    const bname = try std.fmt.allocPrint(f.a, "flow." ++ stage ++ ".{d}.conv.bias", .{i});
    defer f.a.free(bname);
    const conv = try ops.causalDwConv(g, norm, try f.tensor(wname), try f.tensor(bname), @intCast(1 + i % 3));
    const up = try f.projectAt(g, "flow." ++ stage ++ ".{d}.ff.0", .{i}, conv, true);
    const ff = try f.projectAt(g, "flow." ++ stage ++ ".{d}.ff.2", .{i}, try g.silu(up), true);
    return g.mul(try g.add(x, ff), try g.expandDims(mask, -1));
}

/// `base` and the per-block `inject` of `fast_flow._constants` (`renderer-v5/fast_flow.py:24-35`), for one or two
/// condition sets: `base` is `[N, T, W]` (hard + context + known, already masked) and `inject[k]` is the `k`-th
/// `cond_blocks` projection of the global condition as `[N, 1, W]`, broadcast over frames before its block.
pub const Constants = struct {
    base: Array,
    inject: []Array,

    /// Frees the block list; the arrays themselves belong to the Graph.
    pub fn deinit(c: Constants, a: std.mem.Allocator) void {
        a.free(c.inject);
    }
};

/// `fast_flow._constants` over `conds`: the terms of the velocity that depend on neither `z` nor `t`. The batch of
/// `base` and of every `inject` row follows the order of `conds`, which is how the sampler stacks the conditional
/// pass in front of the unconditional one (`renderer-v5/fast_flow.py:71-73`).
pub fn constants(f: *const Flow, g: *Graph, conds: []const Conditions) !Constants {
    if (conds.len == 0) return error.BadConfig;
    const a = g.a;
    var bases: std.ArrayList(Array) = .empty;
    defer bases.deinit(a);
    const injects = try a.alloc([]Array, conds.len);
    defer a.free(injects);
    var built: usize = 0;
    errdefer for (injects[0..built]) |list| a.free(list);
    for (conds) |c| {
        const one = try conditionConstants(f, g, c);
        injects[built] = one.inject;
        built += 1;
        try bases.append(a, one.base);
    }
    defer for (injects) |list| a.free(list);

    var rows: std.ArrayList(Array) = .empty;
    defer rows.deinit(a);
    for (0..3 * f.geo.depth) |k| {
        var row: std.ArrayList(Array) = .empty;
        defer row.deinit(a);
        for (injects) |list| try row.append(a, list[k]);
        try rows.append(a, if (row.items.len == 1) row.items[0] else try g.concat(row.items, 0));
    }
    return .{
        .base = if (bases.items.len == 1) bases.items[0] else try g.concat(bases.items, 0),
        .inject = try rows.toOwnedSlice(a),
    };
}

const ConditionConstants = struct { base: Array, inject: []Array };

fn conditionConstants(f: *const Flow, g: *Graph, c: Conditions) !ConditionConstants {
    const sh = mlx.getShape(c.hard);
    if (sh.len != 3 or @as(usize, @intCast(sh[2])) != f.geo.condition_dim) return error.BadConfig;
    const b: usize = @intCast(sh[0]);
    const v3 = try g.expandDims(c.valid orelse try g.ones(&[_]c_int{ sh[0], sh[1] }, .float32), -1);

    var base = try f.project(g, "flow.hard", try g.mul(c.hard, v3), true);
    if (c.context) |ctx| base = try g.add(base, try f.project(g, "flow.context", try g.mul(ctx, v3), false));
    if (c.known) |kn| {
        const km = c.known_mask orelse return error.BadConfig;
        base = try g.add(base, try f.project(g, "flow.known", try g.mul(kn, try g.expandDims(km, -1)), false));
    }

    const cond = try f.globalCondition(g, c, b);
    const inject = try g.a.alloc(Array, 3 * f.geo.depth);
    errdefer g.a.free(inject);
    for (inject, 0..) |*slot, k| {
        slot.* = try g.expandDims(try f.projectAt(g, "flow.cond_blocks.{d}", .{k}, cond, true), 1);
    }
    return .{ .base = base, .inject = inject };
}

/// One velocity evaluation (`renderer-v5/fast_flow.py:38-55`): the arithmetic of `AcousticFlow.forward` under the
/// `v2`/`v4d`/`v6f` conditions. `z` is `[B, T, latent]`, `t` is `[B]`, `c` the constants of that batch.
pub fn velocity(f: *const Flow, g: *Graph, z: Array, t: Array, c: Constants, valid: Array) !Array {
    const sh = mlx.getShape(z);
    if (sh.len != 3 or @as(usize, @intCast(sh[2])) != f.geo.latent_dim) return error.BadConfig;
    const b: usize = @intCast(sh[0]);
    const frames: usize = @intCast(sh[1]);
    if (frames == 0) return error.BadConfig;
    const v3 = try g.expandDims(valid, -1);

    var h = try g.add(try g.add(try f.project(g, "flow.input", try g.mul(z, v3), true), c.base), try timeEmbed(f, g, t));
    h = try g.mul(h, v3);

    const depth = f.geo.depth;
    for (0..depth) |i| h = try sequenceBlock(f, g, "fine", i, try g.add(h, c.inject[i]), valid);
    const skip = h;
    const paired = try pairedMask(g, valid, frames);
    const pair = try g.reshape(try g.padAxis(h, 1, 0, @intCast(frames % 2)), &[_]c_int{ @intCast(b), -1, @intCast(2 * f.geo.width) });
    var coarse = try g.mul(try f.project(g, "flow.down", pair, true), try g.expandDims(paired, -1));
    for (0..depth) |i| coarse = try sequenceBlock(f, g, "coarse", i, try g.add(coarse, c.inject[depth + i]), paired);
    const up = try g.reshape(try f.project(g, "flow.up", coarse, true), &[_]c_int{ @intCast(b), -1, @intCast(f.geo.width) });
    h = try g.add(skip, try g.sliceAxis(up, 1, 0, @intCast(frames)));
    for (0..depth) |i| h = try sequenceBlock(f, g, "refine", i, try g.add(h, c.inject[2 * depth + i]), valid);

    const out = try f.project(g, "flow.output.1", try f.normalize(g, "flow.output.0", h), true);
    return g.mul(out, v3);
}

/// `fast_flow.sample` (`renderer-v5/fast_flow.py:58-86`): Euler with `t = k / steps`, classifier-free guidance
/// `u + g * (v - u)`, and the two passes as one batch. `z0` is the starting noise, already masked by the caller
/// (`renderer-v5/engine.py:879`); `plan` is one guidance row per step. A plan of rows equal to 1 everywhere, as
/// when `guidance == 1`, skips the unconditional pass, exactly as `cfg = guidance != 1.0`.
pub fn sample(f: *const Flow, g: *Graph, cond: Conditions, uncond: ?Conditions, rows: []const Row, valid: Array, z0: Array) !Array {
    const sh = mlx.getShape(valid);
    const b: usize = @intCast(sh[0]);
    const frames: usize = @intCast(sh[1]);
    const steps = rows.len;
    if (steps == 0) return z0;

    var cfg = false;
    for (rows) |row| switch (row) {
        .uniform => |s| cfg = cfg or s != 1.0,
        .frames => cfg = true,
    };
    var conds: [2]Conditions = undefined;
    conds[0] = cond;
    if (cfg) conds[1] = uncond orelse return error.BadConfig;
    const c = try constants(f, g, if (cfg) conds[0..2] else conds[0..1]);
    defer c.deinit(g.a);
    const vm = if (cfg) try g.concat(&.{ valid, valid }, 0) else valid;
    const batch: usize = if (cfg) 2 * b else b;

    // One Euler step at a time: the step's tensors live in a child scope, its result is materialised before that
    // scope ends, and the previous latent is released once nothing needs it. MLX is lazy, so one graph for all eight
    // steps keeps every step's intermediates alive together.
    var z = z0;
    var owned = false;
    for (rows, 0..) |row, k| {
        var sc = g.scope();
        const next = step(f, &sc, z, c, valid, vm, b, frames, row, k, steps, cfg, batch) catch |err| {
            sc.deinit();
            return err;
        };
        const r = g.keep(next) catch |err| {
            sc.deinit();
            return err;
        };
        mlx.check(mlx.mlx_array_eval(r)) catch |err| {
            sc.deinit();
            return err;
        };
        sc.deinit();
        if (owned) g.drop(z);
        z = r;
        owned = true;
    }
    return z;
}

/// One Euler step on `g` (the step's own scope): the guided velocity and the latent it advances to.
fn step(f: *const Flow, g: *Graph, z: Array, c: Constants, valid: Array, vm: Array, b: usize, frames: usize, row: Row, k: usize, steps: usize, cfg: bool, batch: usize) !Array {
    const at = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(steps));
    const time = try g.full(&[_]c_int{@intCast(batch)}, try g.scalar(at, .float32), .float32);
    const v = if (cfg) blk: {
        const out = try velocity(f, g, try g.concat(&.{ z, z }, 0), time, c, vm);
        const lo = try g.sliceAxis(out, 0, 0, @intCast(b));
        const hi = try g.sliceAxis(out, 0, @intCast(b), @intCast(2 * b));
        break :blk switch (row) {
            .uniform => |s| try blend(g, lo, hi, try g.scalarLike(hi, s)),
            .frames => |w| try blend(g, lo, hi, try g.fromSlice(f32, w, &[_]c_int{ 1, @intCast(frames), 1 })),
        };
    } else try velocity(f, g, z, time, c, valid);
    const delta = try g.div(v, try g.scalarLike(v, @floatFromInt(steps)));
    return g.mul(try g.add(z, delta), try g.expandDims(valid, -1));
}

/// `u + g * (v - u)` with `v` the conditional pass (`lo` in the batched layout) and `u` the unconditional one;
/// `guidance` is a scalar or a `[1, T, 1]` per-frame row.
fn blend(g: *Graph, lo: Array, hi: Array, guidance: Array) !Array {
    return g.add(hi, try g.mul(guidance, try g.sub(lo, hi)));
}

// ── the fixture's JSON: a small reader for the nested objects the tests walk ──

const testing = std.testing;

fn field(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn items(v: std.json.Value, key: []const u8) ![]std.json.Value {
    return switch (try field(v, key)) {
        .array => |a| a.items,
        else => error.BadFixture,
    };
}

fn textOf(v: std.json.Value, key: []const u8) ![]const u8 {
    return switch (try field(v, key)) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn numberOf(v: std.json.Value, key: []const u8) !f64 {
    return switch (try field(v, key)) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => error.BadFixture,
    };
}

fn integerOf(v: std.json.Value, key: []const u8) !i64 {
    return switch (try field(v, key)) {
        .integer => |i| i,
        .float => |x| if (@floor(x) == x) @intFromFloat(x) else error.BadFixture,
        else => error.BadFixture,
    };
}

fn tensorOf(fx: *ops.Fixture, v: std.json.Value, key: []const u8) !ops.Tensor {
    return ops.flatten(fx.arena.allocator(), try field(v, key));
}

fn numberAt(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => error.BadFixture,
    };
}

// ── tests ──

// BLUEMAGPIE_V2_FLOW_FIXTURE=<a directory made by tools/fixtures_flow.py>/flow.json
test "tts_bluemagpie_v2 flow: the release velocity and the Euler sampler match torch on the fixture" {
    const path = ops.fixturePath("FLOW") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();

    const geo = Geometry{
        .latent_dim = @intCast(try integerOf(try field(fx.root, "geometry"), "latent_dim")),
        .width = @intCast(try integerOf(try field(fx.root, "geometry"), "width")),
        .depth = @intCast(try integerOf(try field(fx.root, "geometry"), "depth")),
        .condition_dim = @intCast(try integerOf(try field(fx.root, "geometry"), "condition_dim")),
        .rec_cols = @intCast(try integerOf(try field(fx.root, "geometry"), "rec_cols")),
    };
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadFixture;
    var w = try ops.loadFile(a, path[0..slash], try textOf(fx.root, "weights"));
    defer w.deinit();
    const flow = try Flow.init(a, &w, geo);
    try ops.touch(&w);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    var vel_worst: f32 = 0;
    var vel_peak: f32 = 0;
    var lat_worst: f32 = 0;
    var lat_peak: f32 = 0;
    for (try items(fx.root, "cases")) |case| {
        const inputs = try field(case, "inputs");
        const valid = try ops.array(&g, try tensorOf(&fx, inputs, "valid"), .float32);
        const cond = Conditions{
            .hard = try ops.array(&g, try tensorOf(&fx, inputs, "hard"), .float32),
            .context = if (inputs.object.get("context") != null) try ops.array(&g, try tensorOf(&fx, inputs, "context"), .float32) else null,
            .valid = valid,
            .known = if (inputs.object.get("known") != null) try ops.array(&g, try tensorOf(&fx, inputs, "known"), .float32) else null,
            .known_mask = if (inputs.object.get("known_mask") != null) try ops.array(&g, try tensorOf(&fx, inputs, "known_mask"), .float32) else null,
            .speaker = if (inputs.object.get("speaker") != null) try ops.array(&g, try tensorOf(&fx, inputs, "speaker"), .float32) else null,
            .speaker_mask = if (inputs.object.get("speaker_mask") != null) try ops.array(&g, try tensorOf(&fx, inputs, "speaker_mask"), .float32) else null,
            .style = if (inputs.object.get("style") != null) try ops.array(&g, try tensorOf(&fx, inputs, "style"), .float32) else null,
            .style_mask = if (inputs.object.get("style_mask") != null) try ops.array(&g, try tensorOf(&fx, inputs, "style_mask"), .float32) else null,
            .rec = if (inputs.object.get("rec") != null) try ops.array(&g, try tensorOf(&fx, inputs, "rec"), .float32) else null,
            .rec_mask = if (inputs.object.get("rec_mask") != null) try ops.array(&g, try tensorOf(&fx, inputs, "rec_mask"), .float32) else null,
        };
        const z = try ops.array(&g, try tensorOf(&fx, inputs, "z"), .float32);
        const consts = try constants(&flow, &g, &.{cond});
        defer consts.deinit(a);
        for (try items(case, "t"), try items(case, "velocity")) |tv, wantv| {
            const t = try g.full(&[_]c_int{1}, try g.scalar(@floatCast(try numberAt(tv)), .float32), .float32);
            const got = try ops.readF32(&g, try velocity(&flow, &g, z, t, consts, valid));
            defer a.free(got);
            const want = try ops.flatten(fx.arena.allocator(), wantv);
            try testing.expectEqual(want.size(), got.len);
            const d = ops.maxAbs(got, want.data);
            std.debug.print("[flow] {s} t={d:.3} {d}: max|d| {d:.7} (peak {d:.3})\n", .{
                try textOf(case, "name"), try numberAt(tv), got.len, d, ops.peak(got),
            });
            vel_worst = @max(vel_worst, d);
            vel_peak = @max(vel_peak, ops.peak(got));
        }

        if (case.object.get("samples") == null) continue;
        for (try items(case, "samples")) |sc| {
            const steps: usize = @intCast(try integerOf(sc, "steps"));
            const spec = try parseGuidance(try textOf(sc, "guidance"));
            var tail: ?Tail = null;
            var weights: []f32 = &.{};
            defer a.free(weights);
            if (sc.object.get("tail") != null) {
                const rule = TailRule{
                    .seconds = try numberOf(sc, "seconds"),
                    .after_ticks = @intFromFloat(try numberOf(sc, "after_ticks")),
                    .ramp_ticks = @intFromFloat(try numberOf(sc, "ramp")),
                    .min_pause_ticks = @intFromFloat(try numberOf(sc, "min_pause")),
                };
                const ticks = try tensorOf(&fx, sc, "ticks");
                const silence = try tensorOf(&fx, sc, "silence");
                const units = try a.alloc(Unit, ticks.data.len);
                defer a.free(units);
                for (units, ticks.data, silence.data) |*u, tv, sv| u.* = .{ .ticks = @intFromFloat(tv), .silence = sv != 0 };
                weights = try tailWeights(a, units, @intCast(mlx.getShape(valid)[1]), rule);
                tail = .{ .scale = @floatCast(try numberOf(sc, "tail")), .frames = weights };
            }
            const rows = try plan(a, spec, steps, tail);
            defer planDeinit(a, rows);
            // The unconditional pass of `engine.py:781-782`: the same batch with both masks false and hard/context zero.
            const uncond = Conditions{
                .hard = try g.zeros(&[_]c_int{ 1, mlx.getShape(valid)[1], @intCast(geo.condition_dim) }, .float32),
                .context = try g.zeros(&[_]c_int{ 1, mlx.getShape(valid)[1], @intCast(geo.condition_dim) }, .float32),
                .valid = valid,
                .speaker = cond.speaker,
                .speaker_mask = try g.zeros(&[_]c_int{1}, .float32),
                .style = cond.style,
                .style_mask = try g.zeros(&[_]c_int{1}, .float32),
            };
            const z0 = try ops.array(&g, try tensorOf(&fx, sc, "z0"), .float32);
            const got = try ops.readF32(&g, try sample(&flow, &g, cond, uncond, rows, valid, z0));
            defer a.free(got);
            const want = try tensorOf(&fx, sc, "latent");
            try testing.expectEqual(want.size(), got.len);
            const d = ops.maxAbs(got, want.data);
            std.debug.print("[flow] {s} {s} ({d} steps) {d}: max|d| {d:.7} (peak {d:.3})\n", .{
                try textOf(case, "name"), try textOf(sc, "name"), steps, got.len, d, ops.peak(got),
            });
            lat_worst = @max(lat_worst, d);
            lat_peak = @max(lat_peak, ops.peak(got));
        }
    }
    // torch computes the reference in f32 on the CPU; the device reassociates every matmul and the depthwise convs.
    // Measured here: max|d| 2.6e-6 on a velocity peak of 2.02 and on a sampled-latent peak of 6.40, i.e. 1.3e-6 and
    // 4e-7 relative; the 8-step Euler chain adds nothing the single evaluations did not already show. The bound keeps
    // about 20x of headroom for another GPU's reassociation order.
    try testing.expect(vel_worst <= 5e-5);
    try testing.expect(lat_worst <= 5e-5);
    std.debug.print("[flow] velocity max|d| {d:.7} (peak {d:.3}); latent max|d| {d:.7} (peak {d:.3})\n", .{ vel_worst, vel_peak, lat_worst, lat_peak });
}
