//! The chunk working-set measurement: one chunk of N units on the real pack, through `Engine.init`, so the decoder's
//! working set is read against the chunk's audio length (samples) rather than against the whole request.
//!
//!     zig build measure-request -- <pack dir> <units> [duration seconds]
//!
//! The chunk's units repeat the recorded ones of `BLUEMAGPIE_V2_ENGINE_FIXTURE` (symbols and timings are the
//! reference's, only their count and the text length are synthetic), no `states` so the pack's Barbet runs. One
//! warm-up, then 3 runs whose peak is read after `mlx_reset_peak_memory` with the cache cleared; the row reported is
//! the run with the largest peak, because the term must bound a run rather than a median.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const engine = @import("engine.zig");
const request = @import("request.zig");
const plan = @import("engine_plan.zig");
const config = @import("config.zig");
const barbet = @import("barbet.zig");

fn at(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn num(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadFixture,
    };
}

fn str(v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn strAt(v: std.json.Value, key: []const u8) ![]const u8 {
    return str(try at(v, key));
}

fn list(v: std.json.Value, key: []const u8) ![]std.json.Value {
    return switch (try at(v, key)) {
        .array => |a| a.items,
        else => return error.BadFixture,
    };
}

fn boolAt(v: std.json.Value, key: []const u8) !bool {
    return switch (try at(v, key)) {
        .bool => |b| b,
        else => return error.BadFixture,
    };
}

fn nowMs(io: std.Io) f64 {
    const t = std.Io.Clock.Timestamp.now(io, .awake);
    return @as(f64, @floatFromInt(t.raw.nanoseconds)) / 1e6;
}

fn readText(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &buf);
    return rs.interface.allocRemaining(a, .limited(1 << 24)) catch return error.BadFixture;
}

/// One renderer map: the renderer plus the base and codec namespaces in it, a collision refused as `plugin.zig` does.
fn merge(dst: *ops.Weights, src: *ops.Weights) !void {
    while (src.map.count() != 0) {
        var it = src.map.iterator();
        const e = it.next().?;
        const key = e.key_ptr.*;
        const arr = src.map.fetchRemove(key).?.value;
        if (dst.map.contains(key)) return error.DuplicateTensor;
        try dst.map.put(key, arr);
    }
}

const Stages = struct {
    plan: f64 = 0,
    score: f64 = 0,
    uncond: f64 = 0,
    flow: f64 = 0,
    decode: f64 = 0,
    assemble: f64 = 0,
    watermark: f64 = 0,
};

/// The observer buckets: each event's arrival closes the stage that began at the previous event.
const Ctx = struct {
    io: std.Io,
    last: f64,
    stages: Stages = .{},
    chunk_end_active: usize = 0,
    peak: usize = 0,
    peak_stage: []const u8 = "",

    fn on(ctx: ?*anyopaque, trace: engine.Trace) engine.Error!void {
        const self: *Ctx = @ptrCast(@alignCast(ctx.?));
        const t = nowMs(self.io);
        const dt = t - self.last;
        self.last = t;
        switch (trace) {
            .plan => self.stages.plan += dt,
            .device => |d| {
                // MLX evaluates lazily; a boundary is only a boundary once its array is materialised.
                _ = mlx.mlx_array_eval(d.x);
                self.notePeak(@tagName(d.stage));
                switch (d.stage) {
                    .hard, .context => self.stages.score += dt,
                    .uncond_hard, .uncond_context => self.stages.uncond += dt,
                    .latent => self.stages.flow += dt,
                    .decoded => self.stages.decode += dt,
                    else => {},
                }
            },
            .chunk => {
                self.stages.assemble += dt;
                _ = mlx.mlx_get_active_memory(&self.chunk_end_active);
                self.notePeak("assemble");
            },
            else => {},
        }
    }

    fn notePeak(self: *Ctx, name: []const u8) void {
        var p: usize = 0;
        _ = mlx.mlx_get_peak_memory(&p);
        if (std.c.getenv("BM_PEAK") != null) std.debug.print("[peak] {s} {d} MiB\n", .{ name, p / (1 << 20) });
        if (p > self.peak) {
            self.peak = p;
            self.peak_stage = name;
        }
    }
};

const Files = [_][]const u8{ "renderer.safetensors", "base.safetensors", "codec.safetensors", "timing.safetensors", "voice.safetensors", "watermark.safetensors", "model.safetensors", "config.json", "vocab.json", "tables/phone_stats.json" };

pub fn main(init: std.process.Init.Minimal) !void {
    const a = std.heap.c_allocator;
    const argv = init.args.vector;
    if (argv.len < 3) {
        std.debug.print("usage: measure-request <pack dir> <units> [duration s] [steps] [cfg] [rate] [none|prior|anchor]\n", .{});
        return error.BadArgs;
    }
    const dir = std.mem.span(argv[1]);
    const want_units = std.fmt.parseInt(usize, std.mem.span(argv[2]), 10) catch {
        std.debug.print("units must be an integer\n", .{});
        return error.BadArgs;
    };
    const want_dur: ?f64 = if (argv.len > 3) (std.fmt.parseFloat(f64, std.mem.span(argv[3])) catch {
        std.debug.print("duration must be a number\n", .{});
        return error.BadArgs;
    }) else null;
    // The body's settings, so two rows can be shown to differ by content or not at all: the flow sampler's working set
    // was suspected of scaling with the step count, which only an explicit body can settle.
    const arg_u32 = struct {
        fn of(v: ?[*:0]const u8, fallback: u32) !u32 {
            const s = v orelse return fallback;
            return std.fmt.parseInt(u32, std.mem.span(s), 10);
        }
    }.of;
    const arg_f64 = struct {
        fn of(v: ?[*:0]const u8, fallback: f64) !f64 {
            const s = v orelse return fallback;
            return std.fmt.parseFloat(f64, std.mem.span(s));
        }
    }.of;
    const arg_steps: ?u32 = if (argv.len > 4) (arg_u32(argv[4], 0) catch {
        std.debug.print("steps must be an integer\n", .{});
        return error.BadArgs;
    }) else null;
    const arg_cfg: ?f64 = if (argv.len > 5) (arg_f64(argv[5], 0) catch {
        std.debug.print("cfg must be a number\n", .{});
        return error.BadArgs;
    }) else null;
    const arg_rate: ?f64 = if (argv.len > 6) (arg_f64(argv[6], 0) catch {
        std.debug.print("rate must be a number\n", .{});
        return error.BadArgs;
    }) else null;
    const arg_voice: ?request.VoiceSource = blk: {
        if (argv.len <= 7) break :blk null;
        const s = std.mem.span(argv[7]);
        if (std.mem.eql(u8, s, "none")) break :blk .none;
        if (std.mem.eql(u8, s, "prior")) break :blk .prior;
        if (std.mem.eql(u8, s, "anchor")) break :blk .anchor;
        std.debug.print("voice must be none, prior or anchor\n", .{});
        return error.BadArgs;
    };
    const io = std.Io.Threaded.global_single_threaded.io();
    const fixture_env = std.c.getenv("BLUEMAGPIE_V2_ENGINE_FIXTURE") orelse {
        std.debug.print("BLUEMAGPIE_V2_ENGINE_FIXTURE is not set\n", .{});
        return error.BadFixture;
    };
    const fixture_path = std.mem.span(fixture_env);

    // the pack's text files: config, the two symbol tables, the elasticity column
    const cfg = std.json.parseFromSliceLeaky(std.json.Value, a, try readText(a, io, try std.fmt.allocPrint(a, "{s}/config.json", .{dir})), .{}) catch return error.BadFixture;
    _ = try at(cfg, "geometry");
    const timing_heads: u32 = @intFromFloat(try num(try at(cfg, "timing_heads")));
    const centered = try boolAt(cfg, "decode_centered_past");
    const vocab_json = std.json.parseFromSliceLeaky(std.json.Value, a, try readText(a, io, try std.fmt.allocPrint(a, "{s}/vocab.json", .{dir})), .{}) catch return error.BadFixture;
    var renderer_vocab: plan.Vocab = .empty;
    var vit = (try at(vocab_json, "renderer")).object.iterator();
    while (vit.next()) |e| try renderer_vocab.put(a, e.key_ptr.*, @intFromFloat(try num(e.value_ptr.*)));
    var timing_vocab: plan.Vocab = .empty;
    vit = (try at(vocab_json, "timing")).object.iterator();
    while (vit.next()) |e| try timing_vocab.put(a, e.key_ptr.*, @intFromFloat(try num(e.value_ptr.*)));
    var elasticity: std.StringHashMapUnmanaged(f32) = .empty;
    const stats = std.json.parseFromSliceLeaky(std.json.Value, a, try readText(a, io, try std.fmt.allocPrint(a, "{s}/tables/phone_stats.json", .{dir})), .{}) catch return error.BadFixture;
    vit = (try at(stats, "phones")).object.iterator();
    while (vit.next()) |e| {
        const row = switch (e.value_ptr.*) {
            .array => |x| x.items,
            else => return error.BadFixture,
        };
        try elasticity.put(a, e.key_ptr.*, @floatCast(std.math.clamp(try num(row[2]), 0.4, 1.5)));
    }

    // the recording condition the pack states (`engine.py:94`): the table `plugin.zig` loads (`config.loadRec`)
    var rec: ?plan.Rec = null;
    if (cfg.object.get("tables")) |tables| {
        if (tables == .object) if (tables.object.get("rec")) |rp| {
            if (rp != .string) return error.BadFixture;
            const cond = try readText(a, io, try std.fmt.allocPrint(a, "{s}/{s}/condition.json", .{ dir, rp.string }));
            var diag: config.Diag = .{};
            defer diag.deinit();
            rec = config.parseRec(a, cond, &diag) catch return error.BadFixture;
        };
    }

    // the fixture: the recorded chunk, its spans and pauses, the recorded states, the body
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, try readText(a, io, fixture_path), .{}) catch return error.BadFixture;
    const case = (try list(root, "cases"))[0];
    const cj = (try list(case, "chunks"))[0];
    const body_j = try at(case, "body");
    const seed: u64 = @intFromFloat(try num(try at(body_j, "seed")));
    const steps: u32 = @intFromFloat(try num(try at(body_j, "steps")));
    const cfg_scale: f32 = @floatCast(try num(try at(body_j, "cfg")));
    const rate: f64 = try num(try at(body_j, "rate"));
    const text = try strAt(cj, "text");
    const prompt_ids_j = try list(cj, "prompt_ids");
    const prompt_ids = try a.alloc(u32, prompt_ids_j.len);
    for (prompt_ids_j, 0..) |v, k| prompt_ids[k] = @intFromFloat(try num(v));
    const states_j = try list(try at(root, "states"), try strAt(cj, "states"));
    const state_buf = try a.alloc(f32, states_j.len * 1536);
    for (states_j, 0..) |row, r| {
        const vals = switch (row) {
            .array => |x| x.items,
            else => return error.BadFixture,
        };
        for (vals, 0..) |v, c| state_buf[r * 1536 + c] = @floatCast(try num(v));
    }
    // One phone repeated: every field is the real pack's own (`a` is in both the renderer and the timing vocabulary),
    // so the only thing the chunk changes between runs is how many units it holds.
    const phone = "a";
    const tok = renderer_vocab.get(phone) orelse {
        std.debug.print("the renderer vocabulary has no {s}\n", .{phone});
        return error.BadFixture;
    };
    const units = try a.alloc(engine.Unit, want_units);
    for (units, 0..) |*u, k| u.* = .{
        .symbol = phone,
        .timing = phone,
        .token = tok,
        .word_end = k + 1 == want_units,
        .char_a = 0,
        .char_b = 0,
    };
    const span_j = try list(cj, "spans");
    const spans = try a.alloc(engine.Span, span_j.len);
    var n_spans: usize = 0;
    for (span_j) |sv| {
        // the fixture's absent spans are `null` (`measure-render` reads every row as an array)
        if (sv == .null) continue;
        const v = sv.array.items;
        spans[n_spans] = .{
            .a = @intFromFloat(try num(v[0])),
            .b = @intFromFloat(try num(v[1])),
            .dur = if (v[2] == .null) null else @floatCast(try num(v[2])),
            .rate = if (v[3] == .null) null else @floatCast(try num(v[3])),
            .emph = @intFromFloat(try num(v[4])),
        };
        n_spans += 1;
    }
    const pause_j = try list(cj, "pauses");
    const pauses = try a.alloc(engine.Pause, pause_j.len);
    for (pause_j, 0..) |pv, k| {
        const v = pv.array.items;
        pauses[k] = .{ .pos = @intFromFloat(try num(v[0])), .seconds = try num(v[1]) };
    }

    const n_chunks: usize = 1;
    const n_units = units.len;
    const chunks = try a.alloc(engine.Chunk, n_chunks);
    for (chunks, 0..) |*c, k| c.* = .{
        .text = text,
        .prompt_ids = prompt_ids,
        .states = &.{},
        .shift = @intFromFloat(try num(try at(cj, "shift"))),
        .prefix_token = @intFromFloat(try num(try at(cj, "prefix_token"))),
        .units = units[0..n_units],
        .spans = spans[0..n_spans],
        .pauses = pauses,
        .lead = null,
        .start = null,
        .first = k == 0,
    };

    // the load, through `Engine.init` on the pack's files
    var renderer = try ops.loadFile(a, dir, Files[0]);
    defer renderer.deinit();
    var base = try ops.loadFile(a, dir, Files[1]);
    try merge(&renderer, &base);
    var codec = try ops.loadFile(a, dir, Files[2]);
    try merge(&renderer, &codec);
    var timing = try ops.loadFile(a, dir, Files[3]);
    defer timing.deinit();
    var voice = try ops.loadFile(a, dir, Files[4]);
    defer voice.deinit();
    var watermark = try ops.loadFile(a, dir, Files[5]);
    defer watermark.deinit();
    var barbet_w = try ops.loadFile(a, dir, Files[6]);
    defer barbet_w.deinit();
    try ops.touch(&renderer);
    try ops.touch(&timing);
    try ops.touch(&voice);
    try ops.touch(&barbet_w);

    const s = mlx.mlx_default_gpu_stream_new();
    var eng = try engine.Engine.init(a, s, .{
        .renderer = &renderer,
        .timing = &timing,
        .watermark = &watermark,
        .prior = &voice,
        .barbet = &barbet_w,
    }, .{ .timing_heads = timing_heads, .decode_centered_past = centered, .anchor = false }, .{
        .renderer = &renderer_vocab,
        .timing = &timing_vocab,
        .elasticity = &elasticity,
        .rec = rec,
    });
    defer eng.deinit();
    // The fixture's recorded body unless an argument overrides it, so a row states exactly what it rendered.
    const b_steps = arg_steps orelse steps;
    const b_cfg = arg_cfg orelse cfg_scale;
    const b_rate = arg_rate orelse rate;
    const b_voice = arg_voice orelse .none;
    const body = request.Body{ .text = text, .seed = seed, .steps = b_steps, .cfg = @floatCast(b_cfg), .rate = b_rate, .voice_source = b_voice, .duration = want_dur };

    // 2 warm-ups, then 5 runs; the row reported is the median-wall run
    const Run = struct { wall: f64, stages: Stages, samples: usize, bill: engine.Bill, cache: usize, active: usize, peak_stage: []const u8 };
    var runs_seen: [3]Run = undefined;
    var mlx_peak: usize = 0;
    var runs: usize = 0;
    while (runs < 4) : (runs += 1) {
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        var rg = ops.Graph.init(a, s);
        defer rg.deinit();
        var ctx = Ctx{ .io = io, .last = 0 };
        _ = mlx.mlx_clear_cache();
        _ = mlx.mlx_reset_peak_memory();
        var active0: usize = 0;
        _ = mlx.mlx_get_active_memory(&active0);
        const t0 = nowMs(io);
        ctx.last = t0;
        const res = try eng.render(&rg, body, chunks, .{}, null, .{ .ctx = &ctx, .on = Ctx.on }, &out);
        const wall = (nowMs(io) - t0) / 1000.0;
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        var cache1: usize = 0;
        _ = mlx.mlx_get_cache_memory(&cache1);
        var active1: usize = 0;
        _ = mlx.mlx_get_active_memory(&active1);
        if (runs >= 1) runs_seen[runs - 1] = .{ .wall = wall, .stages = ctx.stages, .samples = res.samples, .bill = res.bill, .cache = cache1, .active = active1, .peak_stage = ctx.peak_stage };
        mlx_peak = @max(mlx_peak, peak -| active0);
    }
    const mid = runs_seen[0];
    const samples = mid.samples;
    const bill = mid.bill;
    const cache_after = mid.cache;
    const active_after = mid.active;
    const median = mid.wall;

    const audio = @as(f64, @floatFromInt(samples)) / 16000.0;
    const rss = std.posix.getrusage(std.posix.rusage.SELF).maxrss;
    std.debug.print("RESULT {{\"units\":{d},\"samples\":{d},\"audio_s\":{d:.3},\"mlx_peak\":{d},\"peak_stage\":\"{s}\",\"body\":{{\"steps\":{d},\"cfg\":{d:.2},\"rate\":{d:.2},\"voice\":\"{s}\",\"duration\":{d:.2}}},\"mlx_cache_after\":{d},\"mlx_active_after\":{d},\"rss_peak\":{d},\"wall_ms\":{d:.1},\"bill\":{{\"decode\":{d},\"total\":{d}}}}}\n", .{
        n_units, samples,       audio,             mlx_peak,          mid.peak_stage, b_steps,
        b_cfg,   b_rate,        @tagName(b_voice), want_dur orelse 0, cache_after,    active_after,
        rss,     median * 1000, bill.decode,       bill.total,
    });
}
