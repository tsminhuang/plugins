//! The render path of one request: units in, one mono 16 kHz waveform out, on top of the modules this plugin already
//! carries. Every stage is the reference's default request (`renderer-v5/engine.py:947-1068`), in its order:
//!
//!   chunk: Barbet states of the prompt (`:698`), the timing plan (`:719-733`), `plan_chunk` and the END_PAUSE fade
//!   (`:744-761`), the 100 Hz cells and the Barbet rows (`:769-785`), the frozen conditions and their zero twin
//!   (`:779-782`), the flow sampler with the guidance rows and the seeded noise (`:857-893`), the decoder, the fade
//!   and the pad or trim (`:884-893`); then `synth`'s placement, the duration pad or trim and the watermark
//!   (`:1047-1068`, `watermark.py:31-48`). The voice is `anchor`, `prior` or `none` (`:961-979`).
//!
//! Everything random is the stream of `engine_plan.zig`, instantiated per draw site with the reference's seed. The
//! host's own arrays are: the plan's slices (freed with the chunk), the assembled waveform (`out`), and the weights
//! (the host's `bill_load`). Every device array of a chunk lives in a `Graph.scope()` that ends with the chunk.
//!
//! Refusals are named errors with a `log.err` line, never a crash or a fallback (`CLAUDE.md` rule 6): a unit outside
//! a vocabulary, a token outside the prompt, an empty request, `steps == 0`, a voice source the pack does not carry,
//! a checkpoint trained with word anchors (the layout is not ported), and a client that leaves.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;

const ops = @import("ops.zig");
const plan = @import("engine_plan.zig");
const barbet = @import("barbet.zig");
const timing = @import("timing.zig");
const timing_plan = @import("timing_plan.zig");
const control = @import("control.zig");
const score = @import("score.zig");
const flow = @import("flow.zig");
const decode = @import("decode.zig");
const voice = @import("voice.zig");
const watermark = @import("watermark.zig");
const request = @import("request.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Weights = ops.Weights;

// The contract with the front end and the token stage, defined beside its validation (MLX-free).
pub const Unit = plan.Unit;
pub const Span = plan.Span;
pub const Pause = plan.Pause;
pub const Chunk = plan.Chunk;
pub const Fit = plan.Fit;
pub const Knobs = plan.Knobs;

pub const Error = error{
    OutOfMemory,
    MlxError,
    MissingTensor,
    BadFixture,
    BadShape,
    BadConfig,
    BadLayout,
    BadControls,
    UnsupportedGeometry,
    UnsupportedLayout,
    UnknownSymbol,
    TooLong,
    BadGuidance,
    BadUnit,
    UnknownUnit,
    TokenOutOfRange,
    EmptyRequest,
    BadSteps,
    NoVoicePrior,
    NoSpeaker,
    ClientLeft,
};

/// What the engine needs from the host besides the weights: the timing model's head count (an
/// `nn.TransformerEncoderLayer` does not store it), the decoder's window mode (`decoder/model.py:47`), and the
/// checkpoint's anchor flag (`engine.py:187`; true is refused, that layout is not ported). Everything else is read
/// off the tensors.
pub const Settings = struct {
    timing_heads: u32,
    decode_centered_past: bool = true,
    anchor: bool = false,
};

/// The pack's weight maps, one per file it ships (the speech, timing, voice-prior, watermark and text-encoder
/// checkpoints keep separate key spaces).
pub const Pack = struct {
    renderer: *const Weights,
    timing: *const Weights,
    watermark: *const Weights,
    prior: ?*const Weights = null,
    barbet: ?*const Weights = null,
};

/// The tables the pack carries beside its weights: the two symbol tables and `phone_stats.json`'s elasticity column
/// (`prosody.py:48-50`, `engine.py:207`), and the recording condition when the renderer carries one
/// (`engine.py:94,198`; absent, the flow is a v4d's and runs without it).
pub const Tables = struct {
    renderer: *const score.Vocab,
    timing: *const plan.Vocab,
    elasticity: *const std.StringHashMapUnmanaged(f32),
    rec: ?plan.Rec = null,
};

/// A request's progress: a stage and step over `total`, and the client's presence.
pub const Progress = struct {
    ctx: ?*anyopaque = null,
    report: *const fn (?*anyopaque, stage: []const u8, step: u32, total: u32) void = noReport,
    left: *const fn (?*anyopaque) bool = neverLeft,

    fn noReport(_: ?*anyopaque, _: []const u8, _: u32, _: u32) void {}
    fn neverLeft(_: ?*anyopaque) bool {
        return false;
    }
};

/// The anchor voice's speaker encoder, wired by the host to `voice.Fbank` and the CAM++ module
/// (`engine.py:444-448,977`).
pub const Speaker = struct {
    ctx: ?*anyopaque = null,
    of: *const fn (?*anyopaque, wav: []const f32) Error![192]f32,
};

pub const Stage = enum { hard, context, uncond_hard, uncond_context, tail, noise, latent, decoded };

/// Instrumentation for the live test: each stage exactly as the composition produced it. A device array belongs to
/// the engine's per-chunk scope and is valid until the callback returns; the host views point into arrays that the
/// engine frees after the callback.
pub const Trace = union(enum) {
    plan: struct { dur: []const i64, pause: []const i64, stress: []const i64, ticks: i64, fade: usize },
    /// Whether the conditional pass was given the recording condition (`engine.py:783-785`); a `[台語]` request is
    /// not (`:1024`).
    rec: bool,
    cells: struct {
        phones: []const i32,
        languages: []const i32,
        tones: []const i32,
        stress: []const i32,
        scalars: []const f32,
        units: []const i32,
        mask: []const u8,
    },
    device: struct { stage: Stage, x: Array },
    chunk: []const f32,
};

pub const Observer = struct {
    ctx: ?*anyopaque,
    on: *const fn (?*anyopaque, trace: Trace) Error!void,
};

/// The request's memory bill: each term an upper bound over the request, in bytes, from what the engine allocates
/// on the device or the host, read off the shapes it built. The pack's bytes are the host's `bill_load` term.
/// Measured against MLX's own peak counter at two chunk lengths in the live test's comments.
pub const Bill = struct {
    /// `L * 1536 * 4`: the frozen text model's rows of the longest prompt (`engine.py:698`).
    prompt_rows: u64,
    /// `2 * U * 1536 * 4`: the per-unit rows of the longest chunk, gathered once for the timing model and once for
    /// the conditioner (`engine.py:719,779`); the two lives do not overlap, so one is the bound.
    unit_rows: u64,
    /// `4 * T * C * 4`: `hard`, `context` and their two zero twins (`engine.py:780-782`).
    conditions: u64,
    /// `6 * T * 32 * 4`: the noise, the latent, a velocity and the next state at one Euler step.
    latent: u64,
    /// `2 * T * W * 4`: the sampler's batched input terms (`fast_flow.py:24-35`), the widest device term of a chunk.
    flow_constants: u64,
    /// `2 * T * 320 * 4 + 2 * T * 3072 * 4`: the decoder's output and one 3072-wide block intermediate
    /// (`decoder/model.py:39-41`, scoped per block).
    decode: u64,
    /// `(samples + one chunk) * 4` on the host: the time line being built (`engine.py:1054-1059`).
    assembly: u64,
    /// The sum of the terms above.
    total: u64 = 0,
};

pub const Result = struct {
    samples: usize,
    bill: Bill,
};

const latent_dim = 32;

/// The composition: the frozen stack, the timing model, the renderer flow and the decoder on the pack's maps; the
/// text encoder and the voice prior are optional (the token stage may hand states over, `Chunk.states`).
pub const Engine = struct {
    a: std.mem.Allocator,
    stack: score.Stack,
    flow: flow.Flow,
    flow_geo: flow.Geometry,
    timing_model: timing.Model,
    timing_weights: *const Weights,
    timing_state_dim: usize,
    prior: ?voice.VoicePrior,
    decoder: *const Weights,
    decode_geo: decode.Geometry,
    wm: watermark.Generator,
    barbet: ?barbet.Barbet,
    settings: Settings,
    renderer_vocab: *const score.Vocab,
    timing_vocab: *const plan.Vocab,
    elasticity: *const std.StringHashMapUnmanaged(f32),
    /// The release's `pristine` recording condition, copied from the pack's table; null on a v4d renderer
    /// (`engine.py:94,198`).
    rec: ?plan.Rec,
    tempo_cal: f64,

    pub fn init(a: std.mem.Allocator, s: ops.Stream, pack: Pack, settings: Settings, tables: Tables) Error!Engine {
        if (settings.anchor) {
            log.err("[tts_bluemagpie_v2] engine: the checkpoint was trained with word anchors (engine.py:776-778); that layout is not ported", .{});
            return error.UnsupportedLayout;
        }
        const stack = score.Stack.init(pack.renderer) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: the conditioning stack: {s}", .{@errorName(err)});
            return err;
        };
        const geo = flowGeometry(pack.renderer, stack.width()) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: the renderer's geometry: {s}", .{@errorName(err)});
            return err;
        };
        var self = Engine{
            .a = a,
            .stack = stack,
            .flow = undefined,
            .flow_geo = geo,
            .timing_model = undefined,
            .timing_weights = pack.timing,
            .timing_state_dim = 1536,
            .prior = null,
            .decoder = pack.renderer,
            .decode_geo = undefined,
            .wm = undefined,
            .barbet = null,
            .settings = settings,
            .renderer_vocab = tables.renderer,
            .timing_vocab = tables.timing,
            .elasticity = tables.elasticity,
            .rec = tables.rec,
            .tempo_cal = plan.tempoCal(timing.kindOf(pack.timing) == .flow),
        };
        self.flow = flow.Flow.init(a, pack.renderer, geo) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: the renderer flow: {s}", .{@errorName(err)});
            return err;
        };
        // The table is the renderer's own condition made explicit: a pack that states one but carries no
        // `flow.rec_in.*` would be rendered with a term its flow has no input for.
        if (self.rec != null and self.flow.geo.rec_cols == 0) {
            log.err("[tts_bluemagpie_v2] engine: the pack states a recording condition but its renderer carries no flow.rec_in.* (engine.py:198)", .{});
            return error.UnsupportedLayout;
        }
        self.decode_geo = decodeGeometry(pack.renderer) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: the decoder's geometry: {s}", .{@errorName(err)});
            return err;
        };
        self.wm = watermark.Generator.load(a, s, pack.watermark) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: the watermark generator: {s}", .{@errorName(err)});
            return err;
        };
        errdefer self.wm.deinit();

        const phone = try ops.weight(pack.timing, "phone.weight");
        const ph: []const c_int = mlx.getShape(phone);
        if (ph.len != 2 or ph[0] < 2 or ph[1] < 2) return error.BadShape;
        var depth: u32 = 0;
        var buf: [64]u8 = undefined;
        while (pack.timing.get(std.fmt.bufPrint(&buf, "encoder.layers.{d}.norm1.weight", .{depth}) catch return error.BadConfig) != null) : (depth += 1) {}
        if (depth == 0) return error.BadConfig;
        if (settings.timing_heads == 0 or @as(u32, @intCast(ph[1])) % settings.timing_heads != 0) return error.BadConfig;
        const cfg = timing.Config{
            .vocab_size = @intCast(ph[0] - 1),
            .d = @intCast(ph[1]),
            .layers = depth,
            .heads = settings.timing_heads,
            .state_dim = 1536,
        };
        self.timing_model = timing.Model.of(cfg, pack.timing);
        if (pack.prior) |w| {
            const inp = try ops.weight(w, "inp.weight");
            const ps: []const c_int = mlx.getShape(inp);
            if (ps.len != 2 or ps[1] != 192) return error.BadShape;
            var pd: u32 = 0;
            while (w.get(std.fmt.bufPrint(&buf, "blocks.{d}.norm.weight", .{pd}) catch return error.BadConfig) != null) : (pd += 1) {}
            self.prior = try voice.VoicePrior.init(w, @intCast(ps[0]), pd);
        }
        if (pack.barbet) |w| {
            self.barbet = barbet.Barbet.init(w) catch |err| return mapBarbet(err);
        }
        try ops.touch(@constCast(pack.renderer));
        try ops.touch(@constCast(pack.timing));
        if (pack.prior) |w| try ops.touch(@constCast(w));
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.wm.deinit();
    }

    /// One request: the front end's chunks in, the 16 kHz waveform appended to `out` (`engine.py:1017-1068`).
    /// `speaker` is only read for `no_reference = .anchor`; `observer` only by tests.
    /// `out` is the host's list, empty on entry: it is filled with the request's waveform and the watermark is
    /// applied in place (`engine.py:1064-1068`), so the last sample is the one the client hears.
    pub fn render(self: *Engine, g: *Graph, body: request.Body, chunks: []const Chunk, progress: Progress, speaker: ?Speaker, observer: ?Observer, out: *std.ArrayList(f32)) Error!Result {
        if (out.items.len != 0) {
            log.err("[tts_bluemagpie_v2] engine: the output list must be empty, it holds {d} samples", .{out.items.len});
            return error.BadShape;
        }
        plan.validate(chunks, body.steps, self.renderer_vocab, self.timing_vocab) catch |err| {
            log.err("[tts_bluemagpie_v2] engine: {s}", .{@errorName(err)});
            return err;
        };
        const knobs = Knobs.of(body);
        const total = @as(u32, @intCast(chunks.len)) * 3 + 2;

        var max_l: usize = 0;
        var max_u: usize = 0;
        var max_t: usize = 0;

        // ── the voice (`engine.py:961-979`) ──
        var emb: ?[192]f32 = null;
        switch (body.voice_source) {
            .none => {},
            .prior => {
                const vp = self.prior orelse {
                    log.err("[tts_bluemagpie_v2] engine: no_reference='prior' but the pack carries no voice prior", .{});
                    return error.NoVoicePrior;
                };
                var sc = g.scope();
                defer sc.deinit();
                const c0 = chunks[0];
                const hs = try self.chunkStates(&sc, c0);
                max_l = @max(max_l, c0.prompt_ids.len);
                const style = try self.chunkStyle(&sc, hs, c0.shift);
                const noise_host = try g.a.alloc(f32, 192);
                defer g.a.free(noise_host);
                var r = plan.Rng.init(plan.seedPrior(body.seed));
                r.fill(noise_host);
                for (noise_host) |*v| v.* *= plan.PRIOR_TEMPERATURE;
                const noise = try g.fromSlice(f32, noise_host, &.{ 1, 192 });
                const e = try vp.sample(&sc, noise, style, plan.PRIOR_GUIDANCE, plan.PRIOR_STEPS);
                const host = try ops.readF32(&sc, e);
                defer g.a.free(host);
                if (host.len != 192) return error.BadShape;
                var e192: [192]f32 = undefined;
                @memcpy(&e192, host[0..192]);
                emb = e192;
                progress.report(progress.ctx, "voice", 0, total);
            },
            .anchor => {
                const sp = speaker orelse {
                    log.err("[tts_bluemagpie_v2] engine: no_reference='anchor' but the host wired no speaker encoder", .{});
                    return error.NoSpeaker;
                };
                // The anchor render runs with TAIL_GUIDANCE and END_PAUSE off and no window (`engine.py:971-977`). It
                // is also rendered before `_layout` hands chunk 0 the time line's control (`engine.py:1004`), so it
                // carries no `lead`: a chunk that starts at a cue keeps the model's own leading pause, where a
                // windowed chunk is cut to the 3-tick edge (`control.py:203`). With the lead in, the anchor's plan
                // opens on 3 ticks instead of the model's pause (27 short on the 1 s first cue of k_cue0).
                var c0 = chunks[0];
                c0.lead = null;
                var k0 = knobs;
                k0.tail = null;
                k0.end_pause = null;
                const y = try self.renderPipeline(g, c0, null, k0, null, null, body.seed, 0, progress, null, &max_l, &max_u, &max_t);
                defer self.a.free(y);
                emb = sp.of(sp.ctx, y) catch |err| {
                    log.err("[tts_bluemagpie_v2] engine: the speaker encoder failed: {s}", .{@errorName(err)});
                    return err;
                };
            },
        }
        var emb_dev: ?Array = null;
        if (emb) |e| emb_dev = try g.fromSlice(f32, &e, &.{ 1, 192 });
        const emb_mask = if (emb_dev != null) try g.ones(&.{1}, .float32) else try g.zeros(&.{1}, .float32);

        // ── the plan of every chunk, windows included (`engine.py:988-1002`, `:744-761`) ──
        var segs: std.ArrayList(plan.Segment) = .empty;
        defer segs.deinit(self.a);
        var any_window = false;
        for (chunks) |c| {
            any_window = any_window or c.window != null;
            while (segs.items.len <= c.seg) try segs.append(self.a, .{});
            segs.items[c.seg] = .{ .window = c.window, .fill = c.fill };
        }
        // A request with only `duration` has `_layout`'s one leading segment filled to it (`engine.py:986-987`); a
        // host that builds chunks itself (the engine fixture) carries no segment, so it is made here.
        if (!any_window and knobs.duration != null) {
            segs.clearRetainingCapacity();
            try segs.append(self.a, .{ .window = knobs.duration, .fill = true });
        }
        var timeline = try self.planTimeline(g, body, chunks, segs.items, progress, emb_dev, emb_mask, &max_u);
        defer timeline.deinit();

        // ── the chunks, placed on the time line (`engine.py:1047-1068`) ──
        var cursor: usize = 0;
        for (chunks, 0..) |c, k| {
            if (progress.left(progress.ctx)) return error.ClientLeft;
            const y = blk: {
                var sc = g.scope();
                defer sc.deinit();
                const hs = try self.chunkStates(&sc, c);
                max_l = @max(max_l, c.prompt_ids.len);
                const style = try self.chunkStyle(&sc, hs, c.shift);
                const cp = timeline.plans[k];
                if (observer) |o| try o.on(o.ctx, .{ .plan = .{ .dur = cp.plan.dur, .pause = cp.plan.pause, .stress = cp.plan.stress, .ticks = cp.plan.ticks, .fade = cp.fade } });
                break :blk try self.renderChunk(&sc, c, hs, emb_dev, emb_mask, style, knobs, cp, body.seed, k, progress, observer, &max_t);
            };
            defer self.a.free(y);
            cursor = try plan.place(self.a, out, cursor, y, if (c.first) c.start else null);
            progress.report(progress.ctx, "chunk", @intCast(k + 1), @intCast(chunks.len));
        }
        try plan.finish(self.a, out, cursor, knobs.duration);

        // ── the watermark, once, on the whole output (`watermark.py:31-48`) ──
        if (out.items.len > 0) {
            // Its own scope, like every chunk: the stamped waveform is read out before the scope ends, so none of
            // the generator's tensors reach the caller's graph (6.8 GB of active memory for 62 s before this).
            var wsc = g.scope();
            defer wsc.deinit();
            const n: c_int = @intCast(out.items.len);
            const x = try wsc.fromSlice(f32, out.items, &.{n});
            const stamped = try self.wm.apply(&wsc, x, watermark.MODEL_ID);
            const host = try ops.readF32(&wsc, stamped);
            defer wsc.a.free(host);
            if (host.len != out.items.len) return error.BadShape;
            @memcpy(out.items, host);
        }
        progress.report(progress.ctx, "watermark", 1, total);
        return .{ .samples = out.items.len, .bill = self.billFor(max_l, max_u, max_t, out.items.len) };
    }

    // ── the pieces ──

    /// `control.planChunk`'s refusals (`control.zig`): an infeasible plan is a bad control, a bad argument a bad unit.
    fn mapControl(err: anyerror) Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Refused => error.BadControls,
            error.BadArgument => error.BadUnit,
            error.BadUtf8 => error.BadFixture,
            error.BadFixture => error.BadFixture,
            else => error.BadControls,
        };
    }

    /// The text encoder's errors folded into this module's (it has a table-size error of its own, `barbet.zig`).
    fn mapBarbet(err: anyerror) Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.MlxError => error.MlxError,
            error.MissingTensor => error.MissingTensor,
            error.BadShape => error.BadShape,
            error.TooLong => error.TooLong,
            error.BadFixture => error.BadFixture,
            error.UnsupportedGeometry => error.UnsupportedGeometry,
            else => error.BadLayout,
        };
    }

    const ModelPlan = struct {
        dur: []i32,
        pause: []i32,
        a: std.mem.Allocator,
        fn deinit(self: *const ModelPlan, a: std.mem.Allocator) void {
            a.free(self.dur);
            a.free(self.pause);
        }
    };

    const ChunkPlan = struct {
        plan: control.Plan,
        /// END_FADE in samples (`engine.py:761`)
        fade: usize,
        pub fn deinit(self: *ChunkPlan) void {
            self.plan.deinit();
        }
    };

    /// `Barbet.forward` of the prompt (`engine.py:698`), or the states the token stage already produced.
    fn chunkStates(self: *Engine, g: *ops.Graph, c: Chunk) Error!Array {
        if (c.states.len != 0) return g.fromSlice(f32, c.states, &.{ @intCast(c.prompt_ids.len), 1536 });
        const b = self.barbet orelse {
            log.err("[tts_bluemagpie_v2] engine: a chunk without states needs the text encoder's weights", .{});
            return error.MissingTensor;
        };
        return b.forward(g, c.prompt_ids) catch |err| return mapBarbet(err);
    }

    /// `style = stack([hs[1:shift+1].mean(0), hs[shift]])[None]`, null without a description (`engine.py:699`).
    fn chunkStyle(_: *Engine, g: *ops.Graph, hs: Array, shift: u32) Error!?Array {
        if (shift == 0) return null;
        const rows = try g.sliceAxis(hs, 0, 1, @intCast(shift + 1));
        const mean = try g.mean(rows, 0, true); // [1, 1536]
        const last = try g.sliceAxis(hs, 0, @intCast(shift), @intCast(shift + 1));
        return @as(?Array, try g.concat(&.{ try g.expandDims(mean, 1), try g.expandDims(last, 1) }, 1)); // [1, 2, 1536]
    }

    /// The timing model and `lock_tempo` (`engine.py:719-733`): integer phones and pauses of one chunk, before the
    /// chunk plan. `dur`/`pause` are `n` / `n + 1` long on `a`.
    fn modelPlan(self: *Engine, g: *ops.Graph, c: Chunk, hs: Array, emb: ?Array, emb_mask: Array, style: ?Array, knobs: Knobs, max_u: *usize) Error!ModelPlan {
        const tw = self.timing_weights;
        const n = c.units.len;
        if (n == 0) {
            log.err("[tts_bluemagpie_v2] engine: a chunk with no unit", .{});
            return error.EmptyRequest;
        }
        const nn = n + 1;
        const ta = g.a;
        const ids = try ta.alloc(i32, nn);
        defer ta.free(ids);
        const final = try ta.alloc(i32, nn);
        defer ta.free(final);
        const toks = try ta.alloc(i32, n);
        defer ta.free(toks);
        ids[0] = @intCast(self.timing_vocab.count());
        final[0] = 1;
        for (c.units, 0..) |u, k| {
            ids[k + 1] = @intCast(self.timing_vocab.get(u.timing) orelse return error.UnknownUnit);
            toks[k] = @intCast(u.token);
        }
        for (toks, 0..) |t, k| final[k + 1] = if (k + 1 == n or toks[k + 1] != t) 1 else 0;
        for (c.units, 0..) |u, k| {
            const expected = k + 1 == n or toks[k + 1] != toks[k];
            if (u.word_end != expected) {
                log.err("[tts_bluemagpie_v2] engine: unit {d}: word_end {d} but the next bound token says {d} (timing.py:38)", .{ k, @intFromBool(u.word_end), @intFromBool(expected) });
                return error.BadUnit;
            }
        }

        const taken = try g.take(hs, try g.fromSlice(i32, toks, &.{@intCast(n)}), 0); // [n, 1536]
        const zero = try g.zeros(&.{ 1, 1536 }, .float32);
        const states = try g.reshape(try g.concat(&.{ zero, taken }, 0), &.{ 1, @intCast(nn), 1536 });
        max_u.* = @max(max_u.*, n);

        const one = [_]c_int{ 1, @intCast(nn) };
        var batch = timing.Batch{
            .ids = try g.fromSlice(i32, ids, &one),
            .final = try g.fromSlice(i32, final, &one),
            .states = states,
            .mask = try g.ones(&one, .float32),
            .spk = emb orelse try g.zeros(&.{ 1, 192 }, .float32),
            .spk_mask = emb_mask,
            .style = style orelse try g.zeros(&.{ 1, 2, 1536 }, .float32),
            .style_mask = if (style == null) try g.zeros(&.{1}, .float32) else try g.ones(&.{1}, .float32),
        };
        if (self.timing_model.kind != .regression) {
            batch.tempo = try g.zeros(&.{ 1, 2 }, .float32);
            batch.tempo_mask = try g.zeros(&.{1}, .float32);
        }
        var opt = timing.Options{ .rate = if (self.timing_model.kind == .regression) @floatCast(knobs.rate) else 1.0 };
        if (self.timing_model.kind == .flow) {
            const host = try ta.alloc(f32, nn * 2);
            defer ta.free(host);
            var r = plan.Rng.init(plan.seedTiming(c.text));
            r.fill(host);
            opt.noise = try g.fromSlice(f32, host, &[_]c_int{ 1, @intCast(nn), 2 });
            opt.steps = plan.TIMING_STEPS;
            opt.temperature = plan.TIMING_TEMPERATURE;
        }
        var tp = try timing.plan(g, tw, self.timing_model, batch, opt);
        defer tp.deinit();
        // `lock_tempo` takes the model's own rows, BOS first (`engine.py:722-726`): `dur[0]` stays 0 and
        // `pause[0]`/`pause[n]` are the lead and trail pauses.
        const dur = try ta.alloc(i32, nn);
        errdefer ta.free(dur);
        const pause = try ta.alloc(i32, nn);
        errdefer ta.free(pause);
        @memcpy(dur, tp.dur[0..nn]);
        @memcpy(pause, tp.pause[0..nn]);
        if (self.timing_model.kind != .regression) {
            try timing_plan.lockTempo(ta, ids, dur, pause, knobs.rate, null, .{ 0, 0 }, .{ 0, 0 }, &.{}, self.tempo_cal);
        }
        return .{ .dur = dur, .pause = pause, .a = ta };
    }

    /// `plan_chunk` over the model's plan (`control.py:149-212`), the odd tick (`engine.py:759-760`) and the end fade
    /// (`:761`). The returned plan owns its arena.
    fn chunkPlan(self: *Engine, a: std.mem.Allocator, c: Chunk, dur: []const i32, pause: []const i32, knobs: Knobs, total: ?i64, end_ticks: ?i64) Error!ChunkPlan {
        _ = knobs;
        const n = c.units.len;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ta = arena.allocator();
        const natural = try ta.alloc(f64, n);
        for (natural, 0..) |*v, k| v.* = @floatFromInt(dur[k + 1]);
        const pauses_model = try ta.alloc(f64, n + 1);
        for (pauses_model, 0..) |*v, k| v.* = @floatFromInt(pause[k]);
        const elasticity = try ta.alloc(f64, n);
        for (c.units, 0..) |u, k| elasticity[k] = @floatCast(self.elasticity.get(u.symbol) orelse 1.0);

        var spans: std.ArrayList(control.PlanSpan) = .empty;
        for (c.spans) |sp| {
            var idx: std.ArrayList(usize) = .empty;
            for (c.units, 0..) |u, k| {
                if (u.char_a < sp.b and u.char_b > sp.a) try idx.append(ta, k);
            }
            if (idx.items.len == 0) continue;
            if (sp.dur == null and sp.rate == null and sp.emph == 0) continue;
            try spans.append(ta, .{
                .idx = try idx.toOwnedSlice(ta),
                .dur = if (sp.dur) |d| @floatCast(d) else null,
                .rate = if (sp.rate) |r| @floatCast(r) else null,
                .emph = sp.emph,
            });
        }
        var pauses: std.ArrayList(control.PlanPause) = .empty;
        for (c.pauses) |q| {
            var k: i64 = -1;
            for (c.units, 0..) |u, kk| {
                if (u.char_b <= q.pos) k = @intCast(kk);
            }
            try pauses.append(ta, .{ .k = k, .ticks = timing_plan.roundEven(q.seconds * 100.0) });
        }
        if (c.lead) |lead| {
            var has = false;
            for (pauses.items) |q| has = has or q.k == -1;
            if (!has) try pauses.append(ta, .{ .k = -1, .ticks = @floatFromInt(lead) });
        }
        var own = false;
        for (pauses.items) |q| own = own or q.k == @as(i64, @intCast(n - 1));
        const punct = try ta.alloc(bool, n);
        for (0..n) |k| {
            const u = c.units[k];
            punct[k] = k + 1 < n and !(u.char_a == c.units[k + 1].char_a and u.char_b == c.units[k + 1].char_b) and
                plan.punctBetween(c.text, u.char_b, c.units[k + 1].char_a);
        }
        var p = control.planChunk(a, natural, pauses_model, elasticity, spans.items, pauses.items, punct, total, .fill, 3, end_ticks) catch |err| return mapControl(err);
        errdefer p.deinit();
        control.oddTickPatch(p.dur, p.pause);
        // `engine.py:760` sums after the patch: a spare tick went to the trail pause, so the chunk is that much longer.
        p.ticks = 0;
        for (p.dur) |x| p.ticks += x;
        for (p.pause) |x| p.ticks += x;
        const fade = plan.endFadeSamples(p.pause[n], end_ticks, total, own);
        return .{ .plan = p, .fade = fade };
    }

    /// One chunk from its units to its clipped waveform: `modelPlan`, `chunkPlan`, then `renderChunk`. A chunk the
    /// caller already planned (a natural plan reused for a window-less segment) does not come through here.
    fn renderPipeline(self: *Engine, g: *ops.Graph, c: Chunk, emb: ?Array, knobs: Knobs, total: ?i64, style_override: ?Array, seed: u64, k: usize, progress: Progress, observer: ?Observer, max_l: *usize, max_u: *usize, max_t: *usize) Error![]f32 {
        var sc = g.scope();
        defer sc.deinit();
        const hs = try self.chunkStates(&sc, c);
        max_l.* = @max(max_l.*, c.prompt_ids.len);
        const style = style_override orelse try self.chunkStyle(&sc, hs, c.shift);
        const kk = knobs.forChunk(c);
        const mp = try self.modelPlan(&sc, c, hs, emb, if (emb != null) try g.ones(&.{1}, .float32) else try g.zeros(&.{1}, .float32), style, kk, max_u);
        defer mp.deinit(sc.a);
        var cp = try self.chunkPlan(self.a, c, mp.dur, mp.pause, kk, total, kk.endTicks());
        defer cp.deinit();
        if (observer) |o| try o.on(o.ctx, .{ .plan = .{ .dur = cp.plan.dur, .pause = cp.plan.pause, .stress = cp.plan.stress, .ticks = cp.plan.ticks, .fade = cp.fade } });
        const mask = if (emb != null) try sc.ones(&.{1}, .float32) else try sc.zeros(&.{1}, .float32);
        return self.renderChunk(&sc, c, hs, emb, mask, style, kk, cp, seed, k, progress, observer, max_t);
    }

    /// `chunk_once` (`engine.py:869-893`): the cells, the conditions and their zero twin, the sampler, the decoder,
    /// the fade and the clip. `hs`/`emb`/`style` are the caller's scope's.
    /// The plan of every chunk, without rendering: each chunk's natural plan, `_layout`'s per-segment totals
    /// (`engine.py:988-1002`) and the totals applied (`_prepare`'s `plan_chunk(..., total, fit)`). `render` draws
    /// from these plans, so there is one plan path and a corpus test can compare the plan alone.
    pub const Timeline = struct {
        arena: std.heap.ArenaAllocator,
        plans: []ChunkPlan,
        /// `info['natural_ticks']` per chunk: the model's `dur.sum() + pause.sum()` before any window
        /// (`engine.py:762`).
        naturals: []i64,
        /// `_layout`'s total per chunk (`engine.py:998`), null = natural.
        totals: []?i64,

        pub fn deinit(self: *Timeline) void {
            for (self.plans) |*p| p.deinit();
            self.arena.deinit();
        }

        /// `info['ticks']`: the chunk's own length after its total was applied (`engine.py:761`).
        pub fn ticks(self: *const Timeline, k: usize) i64 {
            return self.plans[k].plan.ticks;
        }
    };

    pub fn planTimeline(
        self: *Engine,
        g: *ops.Graph,
        body: request.Body,
        chunks: []const Chunk,
        segments: []const plan.Segment,
        progress: Progress,
        emb: ?Array,
        emb_mask: Array,
        max_u: *usize,
    ) Error!Timeline {
        var arena = std.heap.ArenaAllocator.init(self.a);
        errdefer arena.deinit();
        const ta = arena.allocator();
        const knobs = Knobs.of(body);
        const plans = try ta.alloc(ChunkPlan, chunks.len);
        const naturals = try ta.alloc(i64, chunks.len);
        @memset(naturals, 0);
        var made: usize = 0;
        errdefer for (plans[0..made]) |*p| p.deinit();

        // Each chunk's natural plan, and the raw natural length the window split reads (`engine.py:992-993`: the
        // naturals are needed whenever a segment has a window; they are also the final plan when it has none).
        for (chunks, 0..) |c, k| {
            if (progress.left(progress.ctx)) return error.ClientLeft;
            var sc = g.scope();
            defer sc.deinit();
            const hs = try self.chunkStates(&sc, c);
            const style = try self.chunkStyle(&sc, hs, c.shift);
            const kk = knobs.forChunk(c);
            const mp = try self.modelPlan(&sc, c, hs, emb, emb_mask, style, kk, max_u);
            defer mp.deinit(sc.a);
            plans[k] = try self.chunkPlan(self.a, c, mp.dur, mp.pause, kk, null, kk.endTicks());
            made = k + 1;
            var sum: i64 = 0;
            for (mp.dur) |v| sum += v;
            for (mp.pause) |v| sum += v;
            naturals[k] = sum;
        }

        // `_layout` sums each chunk's **ticks** for the window split (`engine.py:994`: `_prepare(plan_only=True)`'s
        // `info['ticks']`, after spans, the odd-tick patch and END_PAUSE), not the model's raw natural length.
        const split = try ta.alloc(i64, chunks.len);
        for (plans, 0..) |p, k| split[k] = p.plan.ticks;
        const seg_of = try ta.alloc(usize, chunks.len);
        for (chunks, 0..) |c, k| seg_of[k] = c.seg;
        var totals = try plan.segmentTotals(self.a, split, seg_of, segments, knobs.fit);
        defer totals.deinit();

        // A chunk a window reaches is planned again with its total (`control.py:202-209`); one it does not is final.
        for (chunks, 0..) |c, k| {
            const t = totals.values[k] orelse continue;
            if (progress.left(progress.ctx)) return error.ClientLeft;
            plans[k].deinit();
            var sc = g.scope();
            defer sc.deinit();
            const hs = try self.chunkStates(&sc, c);
            const style = try self.chunkStyle(&sc, hs, c.shift);
            const kk = knobs.forChunk(c);
            const mp = try self.modelPlan(&sc, c, hs, emb, emb_mask, style, kk, max_u);
            defer mp.deinit(sc.a);
            plans[k] = try self.chunkPlan(self.a, c, mp.dur, mp.pause, kk, t, kk.endTicks());
        }
        return .{ .arena = arena, .plans = plans, .naturals = naturals, .totals = try ta.dupe(?i64, totals.values) };
    }

    fn renderChunk(self: *Engine, g: *ops.Graph, c: Chunk, hs: Array, emb: ?Array, emb_mask: Array, style: ?Array, knobs: Knobs, cp: ChunkPlan, seed: u64, k: usize, progress: Progress, observer: ?Observer, max_t: *usize) Error![]f32 {
        var arena = std.heap.ArenaAllocator.init(g.a);
        defer arena.deinit();
        const ta = arena.allocator();

        // `gen_v5.controls` (`engine.py:769-779`): the phones and their silences, cell by cell.
        var units: std.ArrayList(score.Unit) = .empty;
        var silences: std.ArrayList(flow.Unit) = .empty;
        var token_rows: std.ArrayList(i32) = .empty;
        if (cp.plan.pause[0] > 0) {
            try units.append(ta, .{ .symbol = timing_plan.SIL, .ticks = @intCast(cp.plan.pause[0]) });
            try silences.append(ta, .{ .ticks = @intCast(cp.plan.pause[0]), .silence = true });
            try token_rows.append(ta, @intCast(c.prefix_token));
        }
        for (c.units, 0..) |u, j| {
            try units.append(ta, .{ .symbol = u.symbol, .ticks = @intCast(cp.plan.dur[j]), .stress = @intCast(cp.plan.stress[j]) });
            try silences.append(ta, .{ .ticks = @intCast(cp.plan.dur[j]), .silence = false });
            try token_rows.append(ta, @intCast(u.token));
            if (cp.plan.pause[j + 1] > 0) {
                try units.append(ta, .{ .symbol = timing_plan.SIL, .ticks = @intCast(cp.plan.pause[j + 1]) });
                try silences.append(ta, .{ .ticks = @intCast(cp.plan.pause[j + 1]), .silence = true });
                try token_rows.append(ta, @intCast(u.token));
            }
        }
        var cells = try score.cells(ta, units.items, self.renderer_vocab);
        defer cells.deinit(ta);
        if (observer) |o| try o.on(o.ctx, .{ .cells = .{
            .phones = cells.phones,
            .languages = cells.languages,
            .tones = cells.tones,
            .stress = cells.stress,
            .scalars = cells.scalars,
            .units = cells.units,
            .mask = cells.mask,
        } });

        var batch = try score.batch(g, &cells);
        const u = units.items.len;
        const rows = try g.take(hs, try g.fromSlice(i32, token_rows.items, &.{@intCast(u)}), 0);
        batch.barbet_states = try g.reshape(rows, &.{ 1, @intCast(u), 1536 });
        batch.barbet_lengths = try g.fromSlice(i32, &[_]i32{@intCast(u)}, &.{1});
        const cond = try self.stack.conditions(g, batch);
        if (observer) |o| {
            try o.on(o.ctx, .{ .device = .{ .stage = .hard, .x = cond.hard } });
            try o.on(o.ctx, .{ .device = .{ .stage = .context, .x = cond.context } });
        }
        const zero = try self.stack.conditionsUnconditional(g, batch);
        const uncond = flow.Conditions{
            .hard = zero.hard,
            .context = zero.context,
            .valid = null,
            .speaker = emb,
            .speaker_mask = try g.zeros(&.{1}, .float32),
            .style = style,
            .style_mask = try g.zeros(&.{1}, .float32),
        };
        if (observer) |o| {
            try o.on(o.ctx, .{ .device = .{ .stage = .uncond_hard, .x = zero.hard } });
            try o.on(o.ctx, .{ .device = .{ .stage = .uncond_context, .x = zero.context } });
        }

        const t: usize = cells.ticks / 2;
        max_t.* = @max(max_t.*, t);
        const valid = try g.ones(&[_]c_int{ 1, @intCast(t) }, .float32);
        var conds = flow.Conditions{
            .hard = cond.hard,
            .context = cond.context,
            .valid = valid,
            .speaker = emb,
            .speaker_mask = emb_mask,
            .style = style,
            .style_mask = if (style == null) try g.zeros(&.{1}, .float32) else try g.ones(&.{1}, .float32),
        };
        // `engine.py:783-785` adds the condition to the conditional set only; the unconditional pass is the zero
        // condition without it. `set_rec`'s vector and mask (`engine.py:266`) are `[1, 17]`. A `[台語]` request
        // renders with none: `synth` sets `rec` to None before its chunks (`engine.py:1024`).
        const rec = if (c.phone_tw) null else self.rec;
        if (observer) |o| try o.on(o.ctx, .{ .rec = rec != null });
        if (rec) |r| {
            const sh = [_]c_int{ 1, plan.rec_cols };
            conds.rec = try g.fromSlice(f32, &r.values, &sh);
            conds.rec_mask = try g.fromSlice(f32, &r.mask, &sh);
        }
        var unconds = uncond;
        unconds.valid = valid;

        var rows_guide: []flow.Row = &.{};
        const kn = knobs.forChunk(c);
        if (kn.tail) |ts| {
            const rule = flow.TailRule{ .seconds = ts.seconds, .after_ticks = 10, .ramp_ticks = 4, .min_pause_ticks = 12 };
            const w = try flow.tailWeights(ta, silences.items, t, rule);
            const wdev = try g.fromSlice(f32, w, &.{ 1, @intCast(t), 1 });
            if (observer) |o| try o.on(o.ctx, .{ .device = .{ .stage = .tail, .x = wdev } });
            rows_guide = try flow.plan(ta, .{ .constant = knobs.cfg }, knobs.steps, .{ .scale = ts.scale, .frames = w });
        } else {
            rows_guide = try flow.plan(ta, .{ .constant = knobs.cfg }, knobs.steps, null);
        }
        defer flow.planDeinit(ta, rows_guide);

        const z0_host = try ta.alloc(f32, t * latent_dim);
        var rng = plan.Rng.init(plan.seedFlow(seed, k));
        rng.fill(z0_host);
        const z0 = try g.fromSlice(f32, z0_host, &.{ 1, @intCast(t), latent_dim });
        const masked0 = try g.mul(z0, try g.expandDims(valid, -1));
        if (observer) |o| try o.on(o.ctx, .{ .device = .{ .stage = .noise, .x = masked0 } });
        const z = try sampleFlow(self, g, conds, unconds, rows_guide, valid, masked0, progress);
        if (observer) |o| try o.on(o.ctx, .{ .device = .{ .stage = .latent, .x = z } });

        const decoded = try decode.CausalVocosDecoder.decode(g, self.decoder, z, self.decode_geo);
        if (observer) |o| try o.on(o.ctx, .{ .device = .{ .stage = .decoded, .x = decoded } });
        const host = try ops.readF32(g, decoded);
        defer g.a.free(host);
        const want: usize = @intCast(cp.plan.ticks * 160);
        const y = try self.a.alloc(f32, want);
        errdefer self.a.free(y);
        const copy = @min(want, host.len);
        @memcpy(y[0..copy], host[0..copy]);
        @memset(y[copy..], 0);
        plan.fadeEnd(y, cp.fade);
        for (y) |*v| v.* = @min(@max(v.*, -1.0), 1.0);
        if (observer) |o| try o.on(o.ctx, .{ .chunk = y });
        return y;
    }

    /// `fast_flow.sample` (`renderer-v5/fast_flow.py:58-86`) with the client checked between Euler steps: the release
    /// sampler has no per-step hook, so the loop lives here over the module's `constants` and `velocity`.
    fn sampleFlow(self: *Engine, g: *ops.Graph, cond: flow.Conditions, uncond: flow.Conditions, rows: []const flow.Row, valid: Array, z0: Array, progress: Progress) Error!Array {
        var cfg = false;
        for (rows) |row| switch (row) {
            .uniform => |s| cfg = cfg or s != 1.0,
            .frames => cfg = true,
        };
        var both = [_]flow.Conditions{ cond, uncond };
        const consts = try flow.constants(&self.flow, g, if (cfg) both[0..2] else both[0..1]);
        defer consts.deinit(g.a);
        const sh: []const c_int = mlx.getShape(valid);
        const b: usize = @intCast(sh[0]);
        const frames: usize = @intCast(sh[1]);
        const vm = if (cfg) try g.concat(&.{ valid, valid }, 0) else valid;
        const batch: usize = if (cfg) 2 * b else b;
        // One Euler step at a time: the step's tensors live in a child scope, its result is materialised before that
        // scope ends, and the previous latent is released once nothing needs it. MLX is lazy, so without the eval all
        // eight steps' intermediates would stay alive until the chunk is: the chunk's peak was the whole trajectory's.
        var z = z0;
        var owned = false;
        for (rows, 0..) |row, kk| {
            if (progress.left(progress.ctx)) return error.ClientLeft;
            var sc = g.scope();
            const next = self.flowStep(&sc, z, consts, valid, vm, b, frames, row, kk, rows.len, cfg, batch) catch |err| {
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

    /// One Euler step of `fast_flow.sample` (`renderer-v5/fast_flow.py:58-86`) on `g`: the guided velocity and the
    /// latent it advances to. `g` is the step's own scope, so everything but the returned latent dies with it.
    fn flowStep(self: *Engine, g: *ops.Graph, z: Array, consts: flow.Constants, valid: Array, vm: Array, b: usize, frames: usize, row: flow.Row, kk: usize, steps: usize, cfg: bool, batch: usize) Error!Array {
        const at = @as(f32, @floatFromInt(kk)) / @as(f32, @floatFromInt(steps));
        const time = try g.full(&[_]c_int{@intCast(batch)}, try g.scalar(at, .float32), .float32);
        const v = if (cfg) blk: {
            const out = try flow.velocity(&self.flow, g, try g.concat(&.{ z, z }, 0), time, consts, vm);
            const lo = try g.sliceAxis(out, 0, 0, @intCast(b));
            const hi = try g.sliceAxis(out, 0, @intCast(b), @intCast(2 * b));
            break :blk switch (row) {
                .uniform => |s| try g.add(hi, try g.mul(try g.scalarLike(hi, s), try g.sub(lo, hi))),
                .frames => |w| try g.add(hi, try g.mul(try g.fromSlice(f32, w, &[_]c_int{ 1, @intCast(frames), 1 }), try g.sub(lo, hi))),
            };
        } else try flow.velocity(&self.flow, g, z, time, consts, valid);
        const step = try g.div(v, try g.scalarLike(v, @as(f32, @floatFromInt(steps))));
        return g.mul(try g.add(z, step), try g.expandDims(valid, -1));
    }

    fn billFor(self: *Engine, l: usize, u: usize, t: usize, samples: usize) Bill {
        const C = self.stack.width();
        const W = self.flow_geo.width;
        var b = Bill{
            .prompt_rows = @as(u64, l) * 1536 * 4,
            .unit_rows = 2 * @as(u64, u) * 1536 * 4,
            .conditions = 4 * @as(u64, t) * C * 4,
            .latent = 6 * @as(u64, t) * 32 * 4,
            .flow_constants = 2 * @as(u64, t) * W * 4,
            .decode = 2 * @as(u64, t) * 320 * 4 + 2 * @as(u64, t) * 3072 * 4,
            .assembly = (@as(u64, samples) + @as(u64, t) * 320) * 4,
        };
        b.total = b.prompt_rows + b.unit_rows + b.conditions + b.latent + b.flow_constants + b.decode + b.assembly;
        return b;
    }
};

fn flowGeometry(w: *const Weights, condition_dim: usize) Error!flow.Geometry {
    const input = try ops.weight(w, "flow.input.weight");
    const is: []const c_int = mlx.getShape(input);
    if (is.len != 2 or is[1] != latent_dim) return error.BadShape;
    const hardw = try ops.weight(w, "flow.hard.weight");
    const hs: []const c_int = mlx.getShape(hardw);
    if (hs.len != 2 or hs[1] != @as(c_int, @intCast(condition_dim)) or hs[0] != is[0]) return error.BadShape;
    var depth: usize = 0;
    var buf: [64]u8 = undefined;
    while (w.get(std.fmt.bufPrint(&buf, "flow.fine.{d}.norm.weight", .{depth}) catch return error.BadConfig) != null) : (depth += 1) {}
    if (depth == 0) return error.BadConfig;
    // `FlowV6f` (`renderer-v6/model_v6.py:30-46`): `rec_in` takes the 17 standardised values and the 17 mask columns
    // (`engine.py:266`, `model_v6.py:45`), and `rec_mean`/`rec_sd` are one 17-vector each. Another count is another
    // release's `REC_COLS`, which this port does not read.
    var rec_cols: usize = 0;
    if (w.get("flow.rec_in.0.weight") != null) {
        const riw = try ops.weight(w, "flow.rec_in.0.weight");
        const ris: []const c_int = mlx.getShape(riw);
        const mean = try ops.weight(w, "flow.rec_mean");
        const sd = try ops.weight(w, "flow.rec_sd");
        const ms: []const c_int = mlx.getShape(mean);
        const ss: []const c_int = mlx.getShape(sd);
        if (ris.len != 2 or ris[1] != 2 * plan.rec_cols or ris[0] != is[0] or
            ms.len != 1 or ms[0] != plan.rec_cols or ss.len != 1 or ss[0] != plan.rec_cols)
            return error.BadConfig;
        rec_cols = plan.rec_cols;
    }
    return .{
        .latent_dim = latent_dim,
        .width = @intCast(is[0]),
        .depth = depth,
        .condition_dim = condition_dim,
        .rec_cols = rec_cols,
    };
}

fn decodeGeometry(w: *const Weights) Error!decode.Geometry {
    const stem = try ops.weight(w, "decoder.stem.weight");
    const sh: []const c_int = mlx.getShape(stem);
    if (sh.len != 3 or sh[1] != latent_dim or sh[2] != 7) return error.BadShape;
    var n50: usize = 0;
    var n100: usize = 0;
    var buf: [64]u8 = undefined;
    while (w.get(std.fmt.bufPrint(&buf, "decoder.blocks50.{d}.norm.weight", .{n50}) catch return error.BadConfig) != null) : (n50 += 1) {}
    while (w.get(std.fmt.bufPrint(&buf, "decoder.blocks100.{d}.norm.weight", .{n100}) catch return error.BadConfig) != null) : (n100 += 1) {}
    if (n50 == 0 or n100 == 0) return error.BadConfig;
    const pw1 = try ops.weight(w, "decoder.blocks50.0.pw1.weight");
    const p1: []const c_int = mlx.getShape(pw1);
    if (p1.len != 2 or p1[1] != sh[0]) return error.BadShape;
    return .{
        .latent_dim = latent_dim,
        .dim = @intCast(sh[0]),
        .inter = @intCast(p1[0]),
        .n50 = n50,
        .n100 = n100,
        .n_fft = 640,
        .hop = 160,
        .centered_past = true,
    };
}

fn copyPlan(a: std.mem.Allocator, p: control.Plan) Error!control.Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const ar = arena.allocator();
    const dur = try ar.dupe(i64, p.dur);
    const pause = try ar.dupe(i64, p.pause);
    const stress = try ar.dupe(i64, p.stress);
    const inf = try ar.dupe(control.Infeasible, p.infeasible);
    return .{ .arena = arena, .dur = dur, .pause = pause, .stress = stress, .natural_ticks = p.natural_ticks, .ticks = p.ticks, .infeasible = inf };
}

// ── tests ──

const testing = std.testing;

fn jfield(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn jitems(v: std.json.Value, key: []const u8) ![]std.json.Value {
    return switch (try jfield(v, key)) {
        .array => |a| a.items,
        else => error.BadFixture,
    };
}

fn jnum(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => error.BadFixture,
    };
}

fn jint(v: std.json.Value) !i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |x| if (@floor(x) == x) @intFromFloat(x) else error.BadFixture,
        .bool => |b| if (b) 1 else 0,
        else => error.BadFixture,
    };
}

fn jstr(v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn jnullable(v: std.json.Value) ?std.json.Value {
    return if (v == .null) null else v;
}

/// The submaps of one safetensors file whose keys the fixture namespaced: `prior.*` and `wm.*` share a map with
/// the renderer and the timing model, which the host's pack keeps in files of their own.
fn subWeights(a: std.mem.Allocator, src: *const Weights, prefix: []const u8) !Weights {
    var w = Weights.init(a);
    errdefer w.deinit();
    var it = src.map.iterator();
    while (it.next()) |e| {
        const k = e.key_ptr.*;
        if (!std.mem.startsWith(u8, k, prefix)) continue;
        var r = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&r, e.value_ptr.*) != 0) return error.MlxError;
        try w.put(k[prefix.len..], r);
    }
    return w;
}

const Ctx = struct {
    fx: *ops.Fixture,
    case_name: []const u8,
    expected: []std.json.Value,
    chunk: usize = 0,
    worst: f32 = 0,
    bad: usize = 0,
    /// True when the voice is the prior's: its 32-step sampler runs in float32 on another backend, so the speaker
    /// vector it yields differs in its last bits and the flow's classifier-free guidance carries that through. On the
    /// random-weight fixture the reference's own noise (`fixtures_rng.py`) and this host's agree to one f32 ulp of
    /// `log`/`cos`/`sin`, and the prior plus the flow amplify that to 6.2e-3 in the latent and 2.2e-4 in the waveform
    /// (measured 2026-12-14); the released checkpoint's fixture, whose weights are the trained ones, stays at 3.4e-5.
    loose: bool = false,
    /// True for the released checkpoint's fixture. Its flow reads the recording condition (`engine.py:783-785`), a
    /// per-frame global term: the sampler's latent then agrees to ~8.7e-6 and the decoder's twelve blocks turn that
    /// into ~1.0e-4 of waveform on a 0.34 peak (measured on the release, `fxr/engine`, 2026-12-14), five times the
    /// latent's own share, so the waveform bounds are the decoder's gain and not the sampler's.
    checkpoint: bool = false,
    graph: *Graph,
    a: std.mem.Allocator,
    chunk_waves: std.ArrayList([]f32),

    fn cmp(self: *Ctx, want_value: std.json.Value, got: []const f32, stage: []const u8, bound: f32) !void {
        const want = try ops.flatten(self.fx.arena.allocator(), want_value);
        if (want.size() != got.len) {
            std.debug.print("[engine] {s} {s}: {d} against {d} values\n", .{ self.case_name, stage, got.len, want.size() });
            self.bad += 1;
            return;
        }
        const d = ops.maxAbs(got, want.data);
        std.debug.print("[engine] {s} {s} {d}: max|d| {e:.3} (peak {d:.3})\n", .{ self.case_name, stage, got.len, d, ops.peak(want.data) });
        if (!(d <= bound)) self.bad += 1;
        self.worst = @max(self.worst, d);
    }

    fn cmpInts(self: *Ctx, want_value: std.json.Value, got: []const i64, stage: []const u8) !void {
        const want = try ops.flatten(self.fx.arena.allocator(), want_value);
        var bad: usize = if (want.size() != got.len) 1 else 0;
        var shown: usize = 0;
        for (want.data, got, 0..) |w, g, ix| if (@as(i64, @intFromFloat(w)) != g) {
            bad += 1;
            if (shown < 4) {
                shown += 1;
                std.debug.print("[engine] {s} {s}[{d}]: {d} against {d}\n", .{ self.case_name, stage, ix, g, @as(i64, @intFromFloat(w)) });
            }
        };
        std.debug.print("[engine] {s} {s} {d}: mismatches {d}\n", .{ self.case_name, stage, got.len, bad });
        self.bad += bad;
    }

    fn current(self: *Ctx) !std.json.Value {
        if (self.chunk >= self.expected.len) return error.BadFixture;
        return self.expected[self.chunk];
    }
};

fn onTrace(ctx: ?*anyopaque, trace: Trace) Error!void {
    const self: *Ctx = @ptrCast(@alignCast(ctx.?));
    switch (trace) {
        .plan => |p| {
            std.debug.print("[engine] {s} plan ticks {d} fade {d}\n", .{ self.case_name, p.ticks, p.fade });
            const e = try self.current();
            try self.cmpInts(try jfield(e, "dur"), p.dur, "dur");
            try self.cmpInts(try jfield(e, "pause"), p.pause, "pause");
            try self.cmpInts(try jfield(e, "stress"), p.stress, "stress");
            if (try jint(try jfield(e, "ticks")) != p.ticks) self.bad += 1;
            if (@as(usize, @intFromFloat(try jnum(try jfield(e, "fade")))) != p.fade) self.bad += 1;
        },
        .cells => |c| {
            const e = try self.current();
            const cells_v = try jfield(e, "cells");
            const arena = self.fx.arena.allocator();
            try self.cmp(try jfield(cells_v, "phones"), floatFromIntSlice(c.phones, arena), "cells.phones", 0);
            try self.cmp(try jfield(cells_v, "languages"), floatFromIntSlice(c.languages, arena), "cells.languages", 0);
            try self.cmp(try jfield(cells_v, "tones"), floatFromIntSlice(c.tones, arena), "cells.tones", 0);
            try self.cmp(try jfield(cells_v, "stress"), floatFromIntSlice(c.stress, arena), "cells.stress", 0);
            try self.cmp(try jfield(cells_v, "scalars"), c.scalars, "cells.scalars", 0);
            try self.cmp(try jfield(cells_v, "phone_units"), floatFromIntSlice(c.units, arena), "cells.units", 0);
            if (cells_v.object.get("control_mask")) |want_mask| {
                const mask = try arena.alloc(f32, c.mask.len);
                for (c.mask, mask) |m, *v| v.* = @floatFromInt(m);
                try self.cmp(want_mask, mask, "cells.mask", 0);
            }
        },
        .rec => {}, // not part of the fixture's record: the recorder saw the reference's own `self.rec`
        .device => |dev| {
            const e = try self.current();
            const host = try ops.readF32(self.graph, dev.x);
            defer self.a.free(host);
            const key = switch (dev.stage) {
                .hard => "hard",
                .context => "context",
                .uncond_hard => "uncond_hard",
                .uncond_context => "uncond_context",
                .tail => "tail",
                .noise => "z0",
                .latent => "latent",
                .decoded => "decoded",
            };
            const wave: f32 = if (self.loose) 4e-4 else if (self.checkpoint) 2e-4 else 5e-5;
            const bound: f32 = switch (dev.stage) {
                .uncond_hard, .uncond_context => 0,
                .tail => 1e-6,
                .noise => 2e-6,
                .decoded => wave,
                .latent => if (self.loose) 1e-2 else 5e-5,
                else => if (self.loose) 4e-4 else 5e-5,
            };
            try self.cmp(try jfield(e, key), host, key, bound);
        },
        .chunk => |y| {
            const e = try self.current();
            try self.cmp(try jfield(e, "chunk"), y, "chunk", if (self.loose) 4e-4 else if (self.checkpoint) 2e-4 else 5e-5);
            try self.chunk_waves.append(self.a, try self.a.dupe(f32, y));
            self.chunk += 1;
        },
    }
}

fn floatsOf(a: std.mem.Allocator, v: std.json.Value) ![]f32 {
    const t = try ops.flatten(a, v);
    return @constCast(t.data);
}

fn u32sOf(a: std.mem.Allocator, v: std.json.Value) ![]u32 {
    const t = try ops.flatten(a, v);
    const out = try a.alloc(u32, t.size());
    for (out, t.data) |*o, x| o.* = @intFromFloat(x);
    return out;
}

fn floatFromIntSlice(xs: []const i32, a: std.mem.Allocator) []f32 {
    const out = a.alloc(f32, xs.len) catch return &.{};
    for (out, xs) |*o, x| o.* = @floatFromInt(x);
    return out;
}

// BLUEMAGPIE_V2_ENGINE_FIXTURE=<the directory tools/fixtures_engine.py wrote>/engine.json
test "tts_bluemagpie_v2 engine: the composition matches torch" {
    const path = ops.fixturePath("ENGINE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadFixture;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    var prior_w = try subWeights(a, &w, "prior.");
    defer prior_w.deinit();
    var wm_w = try subWeights(a, &w, "wm.");
    defer wm_w.deinit();

    var renderer: plan.Vocab = .empty;
    defer renderer.deinit(a);
    var timing_vocab: plan.Vocab = .empty;
    defer timing_vocab.deinit(a);
    var elasticity: std.StringHashMapUnmanaged(f32) = .empty;
    defer elasticity.deinit(a);
    var it = (try jfield(fx.root, "renderer_vocab")).object.iterator();
    while (it.next()) |e| try renderer.put(a, e.key_ptr.*, @intCast(try jint(e.value_ptr.*)));
    it = (try jfield(fx.root, "timing_vocab")).object.iterator();
    while (it.next()) |e| try timing_vocab.put(a, e.key_ptr.*, @intCast(try jint(e.value_ptr.*)));
    it = (try jfield(fx.root, "elasticity")).object.iterator();
    while (it.next()) |e| try elasticity.put(a, e.key_ptr.*, @floatCast(try jnum(e.value_ptr.*)));
    const geo = try jfield(fx.root, "geometry");

    // The recording condition the fixture's pack carries, when it is a FlowV6f (`model_v6.py:25-27`).
    var rec: ?plan.Rec = null;
    if (fx.root.object.get("rec")) |rv| {
        const vals = try ops.flatten(a, try jfield(rv, "values"));
        defer {
            a.free(@constCast(vals.data));
            a.free(@constCast(vals.shape));
        }
        const marks = try ops.flatten(a, try jfield(rv, "mask"));
        defer {
            a.free(@constCast(marks.data));
            a.free(@constCast(marks.shape));
        }
        if (vals.data.len != plan.rec_cols or marks.data.len != plan.rec_cols) return error.BadFixture;
        var r: plan.Rec = undefined;
        @memcpy(&r.values, vals.data);
        @memcpy(&r.mask, marks.data);
        rec = r;
    }

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var engine = try Engine.init(a, s, .{ .renderer = &w, .timing = &w, .watermark = &wm_w, .prior = &prior_w }, .{
        .timing_heads = @intFromFloat(try jnum(try jfield(geo, "timing_heads"))),
    }, .{ .renderer = &renderer, .timing = &timing_vocab, .elasticity = &elasticity, .rec = rec });
    defer engine.deinit();

    var g = Graph.init(a, s);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const states_obj = try jfield(fx.root, "states");

    for (try jitems(fx.root, "cases")) |case| {
        const name = try jstr(try jfield(case, "name"));
        const body_j = try jfield(case, "body");
        const voice_src = try jstr(try jfield(case, "voice"));
        const body = request.Body{
            .seed = @intFromFloat(try jnum(try jfield(body_j, "seed"))),
            .steps = @intFromFloat(try jnum(try jfield(body_j, "steps"))),
            .cfg = @floatCast(try jnum(try jfield(body_j, "cfg"))),
            .rate = @floatCast(try jnum(try jfield(body_j, "rate"))),
            .voice_source = std.meta.stringToEnum(request.VoiceSource, voice_src) orelse return error.BadFixture,
            .duration = if (jnullable(try jfield(body_j, "duration"))) |d| @floatCast(try jnum(d)) else null,
            .fit = std.meta.stringToEnum(request.Fit, try jstr(try jfield(body_j, "fit"))) orelse return error.BadFixture,
            .tail = blk: {
                const t = try jstr(try jfield(body_j, "tail"));
                if (std.ascii.eqlIgnoreCase(t, "off")) break :blk null;
                var parts = std.mem.splitScalar(u8, t, ':');
                const scale = std.fmt.parseFloat(f32, parts.next().?) catch return error.BadFixture;
                const seconds = std.fmt.parseFloat(f32, parts.next() orelse return error.BadFixture) catch return error.BadFixture;
                break :blk request.Tail{ .scale = scale, .seconds = seconds };
            },
            .end_pause = blk: {
                const e = try jfield(body_j, "end_pause");
                if (e == .string) break :blk null;
                break :blk @floatCast(try jnum(e));
            },
        };
        const chunk_js = try jitems(case, "chunks");
        const expected = try ta.alloc(std.json.Value, chunk_js.len);
        for (chunk_js, expected) |cj, *e| e.* = try jfield(cj, "expected");
        const chunks = try ta.alloc(Chunk, chunk_js.len);
        for (chunk_js, chunks) |cj, *chunk| {
            const ids = try u32sOf(ta, try jfield(cj, "prompt_ids"));
            const st = try floatsOf(ta, try jfield(states_obj, try jstr(try jfield(cj, "states"))));
            const unit_js = try jitems(cj, "units");
            const units = try ta.alloc(Unit, unit_js.len);
            for (unit_js, units) |uv, *u| {
                const v = uv.array.items;
                u.* = .{
                    .symbol = try jstr(v[0]),
                    .timing = try jstr(v[1]),
                    .token = @intFromFloat(try jnum(v[2])),
                    .word_end = (try jint(v[3])) != 0,
                    .char_a = @intFromFloat(try jnum(v[4])),
                    .char_b = @intFromFloat(try jnum(v[5])),
                };
            }
            const span_js = try jitems(cj, "spans");
            const spans = try ta.alloc(Span, span_js.len);
            for (span_js, spans) |sv, *sp| {
                const v = sv.array.items;
                sp.* = .{
                    .a = @intFromFloat(try jnum(v[0])),
                    .b = @intFromFloat(try jnum(v[1])),
                    .dur = if (v[2] == .null) null else @floatCast(try jnum(v[2])),
                    .rate = if (v[3] == .null) null else @floatCast(try jnum(v[3])),
                    .emph = @intFromFloat(try jnum(v[4])),
                };
            }
            const pause_js = try jitems(cj, "pauses");
            const pauses = try ta.alloc(Pause, pause_js.len);
            for (pause_js, pauses) |pv, *q| {
                const v = pv.array.items;
                q.* = .{ .pos = @intFromFloat(try jnum(v[0])), .seconds = try jnum(v[1]) };
            }
            chunk.* = .{
                .text = try jstr(try jfield(cj, "text")),
                .prompt_ids = ids,
                .states = st,
                .shift = @intFromFloat(try jnum(try jfield(cj, "shift"))),
                .prefix_token = @intFromFloat(try jnum(try jfield(cj, "prefix_token"))),
                .units = units,
                .spans = spans,
                .pauses = pauses,
                .lead = if (jnullable(try jfield(cj, "lead"))) |l| @intFromFloat(try jnum(l)) else null,
                .start = if (jnullable(try jfield(cj, "start"))) |v| try jnum(v) else null,
                .first = (try jint(try jfield(cj, "first"))) != 0,
            };
        }

        const checkpoint = if (fx.root.object.get("weight_source")) |ws|
            ws == .string and std.mem.eql(u8, ws.string, "checkpoint")
        else
            false;
        var ctx = Ctx{ .fx = &fx, .case_name = name, .expected = expected, .graph = &g, .a = a, .chunk_waves = .empty, .loose = body.voice_source == .prior, .checkpoint = checkpoint };
        defer {
            for (ctx.chunk_waves.items) |yw| a.free(yw);
            ctx.chunk_waves.deinit(a);
        }
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        _ = mlx.mlx_reset_peak_memory();
        var active0: usize = 0;
        _ = mlx.mlx_get_active_memory(&active0);
        const t0 = nowNs();
        const res = try engine.render(&g, body, chunks, .{}, .{ .of = anchorSpeaker }, .{ .ctx = &ctx, .on = onTrace }, &out);
        const ms = (nowNs() - t0) / 1_000_000;
        var peak: usize = 0;
        _ = mlx.mlx_get_peak_memory(&peak);
        std.debug.print("[engine] {s} wall {d} ms, samples {d}, working peak {d} KiB, bill {d} bytes\n", .{
            name, ms, res.samples, (peak -| active0) / 1024, res.bill.total,
        });
        // the assembled (pre-watermark) waveform from the chunks the observer saw
        var assembled: std.ArrayList(f32) = .empty;
        defer assembled.deinit(a);
        var cursor: usize = 0;
        for (chunks, ctx.chunk_waves.items) |c, yw| cursor = try plan.place(a, &assembled, cursor, yw, if (c.first) c.start else null);
        try plan.finish(a, &assembled, cursor, if (body.duration) |d| @as(f64, @floatCast(d)) else null);
        try ctx.cmp(try jfield(case, "out_before_watermark"), assembled.items, "assembled", if (ctx.loose) 4e-4 else if (ctx.checkpoint) 2e-4 else 5e-5);
        // the engine's own waveform, watermark included, is the fixture's `out`
        try ctx.cmp(try jfield(case, "out"), out.items, "out", if (ctx.loose) 4e-4 else if (ctx.checkpoint) 2e-4 else 5e-5);
        std.debug.print("[engine] {s} out {d} samples\n", .{ name, res.samples });
        try testing.expectEqual(@as(usize, 0), ctx.bad);
        const overall: f32 = if (ctx.loose) 1e-2 else if (ctx.checkpoint) 2e-4 else 5e-5;
        try testing.expect(ctx.worst <= overall);
    }

    // the same seed and the same units give the same waveform, bit for bit
    {
        const case = (try jitems(fx.root, "cases"))[0];
        const body_j = try jfield(case, "body");
        const body = request.Body{
            .seed = @intFromFloat(try jnum(try jfield(body_j, "seed"))),
            .steps = @intFromFloat(try jnum(try jfield(body_j, "steps"))),
            .cfg = @floatCast(try jnum(try jfield(body_j, "cfg"))),
            .rate = @floatCast(try jnum(try jfield(body_j, "rate"))),
            .voice_source = .none,
        };
        const chunk_js = try jitems(case, "chunks");
        const expected = try ta.alloc(std.json.Value, chunk_js.len);
        for (chunk_js, expected) |cj, *e| e.* = try jfield(cj, "expected");
        const chunks = try ta.alloc(Chunk, chunk_js.len);
        for (chunk_js, chunks) |cj, *chunk| {
            const unit_js = try jitems(cj, "units");
            const units = try ta.alloc(Unit, unit_js.len);
            for (unit_js, units) |uv, *u| {
                const v = uv.array.items;
                u.* = .{ .symbol = try jstr(v[0]), .timing = try jstr(v[1]), .token = @intFromFloat(try jnum(v[2])), .word_end = true, .char_a = @intFromFloat(try jnum(v[4])), .char_b = @intFromFloat(try jnum(v[5])) };
            }
            const span_js = try jitems(cj, "spans");
            const spans = try ta.alloc(Span, span_js.len);
            for (span_js, spans) |sv, *sp| {
                const v = sv.array.items;
                sp.* = .{ .a = @intFromFloat(try jnum(v[0])), .b = @intFromFloat(try jnum(v[1])), .dur = if (v[2] == .null) null else @floatCast(try jnum(v[2])), .rate = if (v[3] == .null) null else @floatCast(try jnum(v[3])), .emph = @intFromFloat(try jnum(v[4])) };
            }
            const pause_js = try jitems(cj, "pauses");
            const pauses = try ta.alloc(Pause, pause_js.len);
            for (pause_js, pauses) |pv, *q| {
                const v = pv.array.items;
                q.* = .{ .pos = @intFromFloat(try jnum(v[0])), .seconds = try jnum(v[1]) };
            }
            chunk.* = .{
                .text = try jstr(try jfield(cj, "text")),
                .prompt_ids = try u32sOf(ta, try jfield(cj, "prompt_ids")),
                .states = try floatsOf(ta, try jfield(states_obj, try jstr(try jfield(cj, "states")))),
                .shift = @intFromFloat(try jnum(try jfield(cj, "shift"))),
                .prefix_token = @intFromFloat(try jnum(try jfield(cj, "prefix_token"))),
                .units = units,
                .spans = spans,
                .pauses = pauses,
                .lead = null,
                .start = null,
                .first = true,
            };
        }
        var o1: std.ArrayList(f32) = .empty;
        defer o1.deinit(a);
        var o2: std.ArrayList(f32) = .empty;
        defer o2.deinit(a);
        _ = try engine.render(&g, body, chunks, .{}, .{ .of = anchorSpeaker }, null, &o1);
        _ = try engine.render(&g, body, chunks, .{}, .{ .of = anchorSpeaker }, null, &o2);
        var third: std.ArrayList(f32) = .empty;
        defer third.deinit(a);
        _ = try engine.render(&g, body, chunks, .{}, .{ .of = anchorSpeaker }, null, &third);
        try testing.expectEqualSlices(f32, o1.items, o2.items);
        try testing.expectEqualSlices(f32, o1.items, third.items);
    }

    // the named refusals
    {
        const chunks = try ta.alloc(Chunk, 1);
        const ids = try ta.alloc(u32, 2);
        ids[0] = 1;
        ids[1] = 2;
        const text = "aa";
        // A symbol both tables carry: `zh_001` in the scratch fixture's six, `a` in the released 614/316.
        const sym = if (renderer.get("a") != null and timing_vocab.get("a") != null) "a" else "zh_001";
        const good = [_]Unit{.{ .symbol = sym, .timing = sym, .token = 1, .word_end = true, .char_a = 0, .char_b = 1 }};
        chunks[0] = .{ .text = text, .prompt_ids = ids, .shift = 0, .prefix_token = 1, .units = &good };
        const b = request.Body{ .text = "x", .steps = 8, .voice_source = .none };
        var outr: std.ArrayList(f32) = .empty;
        defer outr.deinit(a);
        try testing.expectError(error.BadSteps, engine.render(&g, .{ .steps = 0 }, chunks, .{}, null, null, &outr));
        try testing.expectError(error.EmptyRequest, engine.render(&g, b, &.{}, .{}, null, null, &outr));
        var bad = chunks;
        const bad_units = [_]Unit{.{ .symbol = "zh_001", .timing = "zh_001", .token = 9, .word_end = true, .char_a = 0, .char_b = 1 }};
        bad[0].units = &bad_units;
        try testing.expectError(error.TokenOutOfRange, engine.render(&g, b, bad, .{}, null, null, &outr));
        const unknown = [_]Unit{.{ .symbol = "nope", .timing = "zh_001", .token = 1, .word_end = true, .char_a = 0, .char_b = 1 }};
        bad[0].units = &unknown;
        try testing.expectError(error.UnknownUnit, engine.render(&g, b, bad, .{}, null, null, &outr));
        bad[0].units = &good;
        try testing.expectError(error.ClientLeft, engine.render(&g, b, chunks, .{ .left = leftTrue }, null, null, &outr));
    }
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn leftTrue(_: ?*anyopaque) bool {
    return true;
}

/// The live test's stand-in for CAM++ (`speakerOf`): the same deterministic 192-d vector
/// `tools/fixtures_engine.py:anchor_embedding` records for the anchor chunk.
fn anchorSpeaker(_: ?*anyopaque, wav: []const f32) Error![192]f32 {
    var e: [192]f64 = undefined;
    var norm: f64 = 0;
    if (wav.len == 0) return error.BadShape;
    for (&e, 0..) |*v, i| {
        const y: f64 = wav[(i * 7) % wav.len];
        v.* = y;
        norm += y * y;
    }
    norm = @sqrt(norm);
    var out: [192]f32 = undefined;
    for (&e, out[0..]) |v, *o| o.* = @floatCast(if (norm > 0) v / norm else v);
    return out;
}
