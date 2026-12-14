//! `tts_bluemagpie_v2` on the media table: a BlueMagpie-TTS V2 pack is claimed by its `model_type`, its files are
//! billed, and a request runs the front end (`frontend.zig`) then the render path (`engine.zig`) to one 16 kHz mono
//! WAV. `notes/plan.md` holds the composition; this file is only the host frame.
//!
//! # Loading a pack
//!
//! Every file the config names is read here, in the reference's load order: the two symbol tables and the elasticity
//! column, the weights (the renderer's map is merged with the base and codec namespaces, whose names the renderer's
//! own tensors reference), the Barbet release and its tokenizer, the tables of the four front ends (pkuseg, Mandarin,
//! English, Taiwanese, the zh G2P) and the speaker encoder with its sidecar. A missing or unreadable file is a named
//! refusal with its own `log.err` line (`CLAUDE.md` rule 6); nothing falls back.
//!
//! # One request
//!
//! A `Graph` and an arena per request, both freed on every path (`errdefer`/`defer`): the front end lays the chunks
//! out on the arena, the render path owns every device array in the graph's scopes, and the waveform grows in `out`
//! and is copied into the WAV at `encode`. The client's leave is checked between chunks and between flow steps
//! (`engine.Progress`), never inside a device op.

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const log = kit.log;
const mlx = kit.mlx;

const ops = @import("ops.zig");
pub const config = @import("config.zig");
const request = @import("request.zig");
const engine = @import("engine.zig");
const frontend = @import("frontend.zig");
const plan = @import("engine_plan.zig");
const control = @import("control.zig");
const pkuseg = @import("pkuseg.zig");
const mandarin = @import("mandarin.zig");
const english = @import("english.zig");
const taiwanese = @import("taiwanese.zig");
const g2p_zh = @import("g2p_zh.zig");
const campplus = @import("campplus.zig");
const voice = @import("voice.zig");
const barbet = @import("barbet.zig");

pub const plugin = config.plugin;

pub const table = abi.MediaTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .required_file = abi.Str.of(config.required_file),
    .modality = .audio,
    .caps = &config.caps,
    .bill_load = &config.billLoad,
    .bill_request = &config.billRequest,
    .load = &load,
    .unload = &unload,
    .step = &step,
    .encode = &encode,
};

const gpa = std.heap.c_allocator;

/// The pack, loaded once: the config's own arena, then every table and weight.
const Engine = struct {
    a: std.mem.Allocator,
    stream: ops.Stream,
    cfg: config.Config,
    vocab: config.Vocabs,
    elasticity: config.Elasticity,
    simplify: config.Simplify,
    vowels: []const []const u8,

    renderer: ops.Weights,
    timing: ops.Weights,
    watermark: ops.Weights,
    prior: ops.Weights,
    heads: ops.Weights,
    barbet_w: ops.Weights,
    barbet_model: barbet.Barbet,
    campplus_w: ops.Weights,
    cam_geo: campplus.Geometry,
    cam: campplus.CamPlus,
    fbank: voice.Fbank,

    tok: kit.tokenizer.Tokenizer,
    segmenter: pkuseg.Segmenter,
    zh: frontend.Mandarin,
    lex: english.Lexicon,
    tl: taiwanese.Frontend,
    g2p: g2p_zh.Table,
    render: engine.Engine,

    /// The body's scratch (`request.Body.text` points into it) and the last request's WAV, valid until the next step.
    scratch: []u8,
    wav: std.ArrayList(u8),
    result: ?engine.Result = null,

    fn deps(self: *const Engine) frontend.Deps {
        return .{
            .tok = &self.tok,
            .segmenter = &self.segmenter,
            .mandarin = &self.zh.frontend,
            .english = &self.lex,
            .taiwanese = &self.tl,
            .g2p = &self.g2p,
            .heads = &self.heads,
            .barbet = &self.barbet_model,
            .renderer = &self.vocab.renderer,
            .timing = &self.vocab.timing,
            .vowels = self.vowels,
            .english_trained = self.cfg.english,
            .split_words = self.cfg.split_words,
            .tl_ok = self.tlOk(),
            .number_head = self.cfg.number_head,
            .g2p_head = self.cfg.g2p_head,
        };
    }

    /// `self.tl_ok` (`engine.py:218`): the renderer and the timing model both carry `nan_u321`.
    fn tlOk(self: *const Engine) bool {
        return self.vocab.renderer.get("nan_u321") != null and self.vocab.timing.get("nan_u321") != null;
    }
};

fn readPack(dir: *const abi.PackDir, rel: []const u8, buf: []u8) ?[]u8 {
    var why: abi.Verdict = .{};
    const body = dir.readFile(rel, buf, &why) orelse {
        log.err("[tts_bluemagpie_v2] pack: {s} does not read ({s})", .{ rel, @tagName(why.code) });
        return null;
    };
    return body;
}

fn join(a: std.mem.Allocator, root: []const u8, rel: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}/{s}", .{ root, rel });
}

fn loadWeights(a: std.mem.Allocator, root: []const u8, rel: []const u8, what: []const u8) ?ops.Weights {
    return ops.loadFile(a, root, rel) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the {s} weights ({s}): {s}", .{ what, rel, @errorName(err) });
        return null;
    };
}

/// The base and codec namespaces into the renderer's map: the renderer's own tensors reference them by name, and
/// `engine.zig` reads one map. A name that both files carry is a converter bug, refused with the name.
fn merge(a: std.mem.Allocator, dst: *ops.Weights, src: *ops.Weights, what: []const u8) !void {
    while (src.map.count() != 0) {
        var it = src.map.iterator();
        const e = it.next().?;
        const name = e.key_ptr.*;
        const arr = src.map.fetchRemove(name).?.value;
        if (dst.map.contains(name)) {
            log.err("[tts_bluemagpie_v2] pack: {s} and the renderer both name the tensor {s}", .{ what, name });
            _ = mlx.mlx_array_free(arr);
            a.free(name);
            return error.BadPack;
        }
        try dst.map.put(name, arr);
    }
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    _ = out;
    const dir = ctx.dir;
    const root = ctx.model_dir.slice();
    const a = gpa;
    const io = std.Io.Threaded.global_single_threaded.io();
    log.info("[tts_bluemagpie_v2] loading {s}", .{root});

    var cbuf: [256 << 10]u8 = undefined;
    var diag: config.Diag = .{};
    defer diag.deinit();
    const cfg_json = readPack(dir, "config.json", &cbuf) orelse return refuseLoad("config.json does not read");
    var cfg = config.parseConfig(a, cfg_json, &diag) catch |err| {
        log.err("[tts_bluemagpie_v2] config.json: {s} ({s})", .{ diag.message, @errorName(err) });
        return refuseLoad("config.json is not a pack config this plugin runs");
    };
    errdefer cfg.deinit();

    var vbuf: [256 << 10]u8 = undefined;
    const vocab_json = readPack(dir, cfg.vocab, &vbuf) orelse return null;
    var vocab = config.parseVocab(a, vocab_json, &diag) catch |err| {
        log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ cfg.vocab, diag.message, @errorName(err) });
        return refuseLoad("the pack's vocab.json is not the two symbol tables");
    };
    errdefer vocab.deinit();
    if (vocab.renderer.count() != 614) log.warn("[tts_bluemagpie_v2] vocab: {d} renderer rows, the reference's 614", .{vocab.renderer.count()});

    var sbuf: [512 << 10]u8 = undefined;
    var el: config.Elasticity = undefined;
    if (readPack(dir, cfg.tables.phone_stats, &sbuf)) |json| {
        el = config.parseElasticity(a, json, &diag) catch |err| {
            log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ cfg.tables.phone_stats, diag.message, @errorName(err) });
            return refuseLoad("the pack's phone_stats.json is not the elasticity column");
        };
    } else return null;
    errdefer el.deinit();

    // The hanziconv map the Mandarin front end takes at load (`Deps.simplify`).
    var simplify: config.Simplify = undefined;
    {
        var sbuf2: [4 << 20]u8 = undefined;
        const mdir = join(a, root, cfg.tables.mandarin) catch return outOfMemory();
        defer a.free(mdir);
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const file = std.fmt.bufPrint(&pbuf, "{s}/simplify.json", .{mdir}) catch return outOfMemory();
        const body = readPack(dir, file, &sbuf2) orelse return null;
        simplify = config.parseSimplify(a, body, &diag) catch |err| {
            log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ file, diag.message, @errorName(err) });
            return refuseLoad("the pack's simplify.json is not hanziconv's map");
        };
    }
    errdefer simplify.deinit();

    var renderer = loadWeights(a, root, cfg.renderer, "renderer") orelse return null;
    errdefer renderer.deinit();
    inline for (.{ .{ "base", cfg.base }, .{ "codec", cfg.codec } }) |which| {
        var w = loadWeights(a, root, which[1], which[0]) orelse return null;
        defer w.deinit();
        merge(a, &renderer, &w, which[0]) catch |err| {
            log.err("[tts_bluemagpie_v2] pack: merging the {s} weights: {s}", .{ which[0], @errorName(err) });
            return refuseLoad("the pack's base and codec namespaces collide with the renderer's");
        };
    }

    var timing_w = loadWeights(a, root, cfg.timing, "timing") orelse return null;
    errdefer timing_w.deinit();
    var watermark_w = loadWeights(a, root, cfg.watermark, "watermark") orelse return null;
    errdefer watermark_w.deinit();
    var prior_w = loadWeights(a, root, cfg.voice, "voice prior") orelse return null;
    errdefer prior_w.deinit();
    var heads_w = loadWeights(a, root, cfg.heads, "heads") orelse return null;
    errdefer heads_w.deinit();
    var barbet_w = loadWeights(a, root, cfg.barbet, "Barbet") orelse return null;
    errdefer barbet_w.deinit();
    var campplus_w = loadWeights(a, root, cfg.campplus, "speaker encoder") orelse return null;
    errdefer campplus_w.deinit();

    const cam_geo = campplusGeometry(dir, root, cfg.campplus_sidecar) orelse return null;
    const cam = campplus.CamPlus.init(&campplus_w, cam_geo) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the speaker encoder's structure: {s}", .{@errorName(err)});
        return refuseLoad("the pack's speaker encoder does not match its sidecar");
    };
    const barbet_model = barbet.Barbet.init(&barbet_w) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the Barbet release: {s}", .{@errorName(err)});
        return refuseLoad("the pack's Barbet release does not load");
    };

    var tok = kit.tokenizer.loadTokenizer(io, a, root) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tokenizer, @errorName(err) });
        return refuseLoad("the pack's tokenizer.json does not load");
    };
    errdefer tok.deinit();

    const segpath = join(a, root, cfg.tables.pkuseg) catch return outOfMemory();
    defer a.free(segpath);
    var segmenter = pkuseg.Segmenter.load(a, segpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.pkuseg, @errorName(err) });
        return refuseLoad("the pack's segmenter tables do not load");
    };
    errdefer segmenter.deinit();

    const enpath = join(a, root, cfg.tables.english) catch return outOfMemory();
    defer a.free(enpath);
    var lex = english.Lexicon.load(a, enpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.english, @errorName(err) });
        return refuseLoad("the pack's English lexicon does not load");
    };
    errdefer lex.deinit();

    const twpath = join(a, root, cfg.tables.taiwanese) catch return outOfMemory();
    defer a.free(twpath);
    var tl = taiwanese.Frontend.load(a, twpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.taiwanese, @errorName(err) });
        return refuseLoad("the pack's Taiwanese tables do not load");
    };
    errdefer tl.deinit();

    const g2ppath = join(a, root, cfg.tables.g2p_zh) catch return outOfMemory();
    defer a.free(g2ppath);
    var g2p = g2p_zh.Table.load(a, g2ppath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.g2p_zh, @errorName(err) });
        return refuseLoad("the pack's zh G2P table does not load");
    };
    errdefer g2p.deinit();

    const zhpath = join(a, root, cfg.tables.mandarin) catch return outOfMemory();
    defer a.free(zhpath);
    var zh = frontend.loadMandarin(a, zhpath, &segmenter, &lex, .{ .pairs = simplify.pairs }, null) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.mandarin, @errorName(err) });
        return refuseLoad("the pack's Mandarin tables do not load");
    };
    errdefer zh.deinit(a);

    const vowels = vowelSet(a, &vocab.renderer) catch return outOfMemory();
    errdefer a.free(vowels);

    const stream = ops.Stream{ .ctx = ctx.stream.ctx };
    var render = engine.Engine.init(a, stream, .{
        .renderer = &renderer,
        .timing = &timing_w,
        .watermark = &watermark_w,
        .prior = &prior_w,
        .barbet = &barbet_w,
    }, .{
        .timing_heads = cfg.timing_heads,
        .decode_centered_past = cfg.decode_centered_past,
        .anchor = cfg.anchor,
    }, .{
        .renderer = &vocab.renderer,
        .timing = &vocab.timing,
        .elasticity = &el.map,
    }) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the render stack: {s}", .{@errorName(err)});
        return null;
    };
    errdefer render.deinit();

    const e = a.create(Engine) catch return outOfMemory();
    e.* = .{
        .a = a,
        .stream = stream,
        .cfg = cfg,
        .vocab = vocab,
        .elasticity = el,
        .simplify = simplify,
        .vowels = vowels,
        .renderer = renderer,
        .timing = timing_w,
        .watermark = watermark_w,
        .prior = prior_w,
        .heads = heads_w,
        .barbet_w = barbet_w,
        .barbet_model = barbet_model,
        .campplus_w = campplus_w,
        .cam_geo = cam_geo,
        .cam = cam,
        .fbank = voice.Fbank.init(80) catch |err| {
            log.err("[tts_bluemagpie_v2] pack: the fbank: {s}", .{@errorName(err)});
            a.destroy(e);
            return null;
        },
        .tok = tok,
        .segmenter = segmenter,
        .zh = zh,
        .lex = lex,
        .tl = tl,
        .g2p = g2p,
        .render = render,
        .scratch = a.alloc(u8, 256 << 10) catch return outOfMemory(),
        .wav = .empty,
    };
    log.info("[tts_bluemagpie_v2] loaded: {d} renderer rows, {d} timing rows, {d} vowels", .{ vocab.renderer.count(), vocab.timing.count(), vowels.len });
    return e;
}

fn campplusGeometry(dir: *const abi.PackDir, root: []const u8, sidecar: []const u8) ?campplus.Geometry {
    var buf: [256 << 10]u8 = undefined;
    const json = readPack(dir, sidecar, &buf) orelse return null;
    var fx = ops.Fixture.parse(gpa, json) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ sidecar, @errorName(err) });
        return null;
    };
    defer fx.deinit();
    _ = root;
    return campplus.sidecarGeometry(gpa, &fx) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ sidecar, @errorName(err) });
        return null;
    };
}

fn vowelSet(a: std.mem.Allocator, vocab: *const plan.Vocab) ![]const []const u8 {
    const symbols = try a.alloc([]const u8, vocab.count());
    var i: usize = 0;
    var it = vocab.iterator();
    while (it.next()) |e| : (i += 1) symbols[i] = e.key_ptr.*;
    defer a.free(symbols);
    const vowels = control.vowelSet(a, symbols) catch return error.OutOfMemory;
    return vowels;
}

fn refuseLoad(comptime why: []const u8) ?*anyopaque {
    log.err("[tts_bluemagpie_v2] {s}", .{why});
    return null;
}

fn outOfMemory() ?*anyopaque {
    log.err("[tts_bluemagpie_v2] load: out of memory", .{});
    return null;
}

fn unload(env: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(env));
    const a = e.a;
    e.render.deinit();
    e.wav.deinit(a);
    a.free(e.scratch);
    e.g2p.deinit();
    e.tl.deinit();
    e.lex.deinit();
    e.zh.deinit(a);
    e.segmenter.deinit();
    e.tok.deinit();
    e.campplus_w.deinit();
    e.barbet_w.deinit();
    e.heads.deinit();
    e.prior.deinit();
    e.watermark.deinit();
    e.timing.deinit();
    e.renderer.deinit();
    e.simplify.deinit();
    e.elasticity.deinit();
    e.vocab.deinit();
    e.cfg.deinit();
    a.destroy(e);
}

// ── one request ──

fn step(env: *anyopaque, req: *const abi.Request, progress: *const abi.Progress) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(env));
    e.result = null;
    e.wav.clearRetainingCapacity();

    const parsed = request.parse(e.scratch, req.body.slice(), .{});
    switch (parsed.case) {
        .ok => {},
        .unsupported_field => {
            log.err("[tts_bluemagpie_v2] request: {s} is not this plugin's", .{parsed.field});
            return req.refuseFmt(.unsupported, "this plugin does not run the recording path", "{s} is not supported: this plugin synthesizes from text alone", .{parsed.field});
        },
        .unknown_key => {
            log.err("[tts_bluemagpie_v2] request: unknown key {s}", .{parsed.field});
            return req.refuseFmt(.unsupported, "unknown request field", "the field {s} is not one this plugin knows", .{parsed.field});
        },
        else => {
            log.err("[tts_bluemagpie_v2] request: {s} ({s})", .{ @tagName(parsed.case), parsed.field });
            return req.refuseFmt(.unsupported, "the request body is not a JSON object of this plugin's fields", "{s}: {s}", .{ @tagName(parsed.case), parsed.field });
        },
    }
    const body = parsed.body;

    var arena = std.heap.ArenaAllocator.init(e.a);
    defer arena.deinit();
    const aa = arena.allocator();
    var g = ops.Graph.init(aa, e.stream);
    defer g.deinit();

    var prog = Progress{ .p = progress };
    const deps = e.deps();
    var fe = frontend.planRequest(&g, deps, body) catch |err| {
        log.err("[tts_bluemagpie_v2] front end: {s}", .{@errorName(err)});
        return refuse(err);
    };
    defer fe.deinit();
    for (fe.chunks) |c| if (c.units.len == 0) {
        log.err("[tts_bluemagpie_v2] front end: the text has nothing to speak", .{});
        return req.refuseFmt(.unsupported, "no text to speak", "the text has nothing to speak after the markup", .{});
    };

    var spk = frontend.SpeakerCtx{ .a = aa, .stream = e.stream, .fbank = e.fbank, .cam = &e.cam };
    const y = &e.wav;
    var samples = std.ArrayList(f32).empty;
    defer samples.deinit(aa);
    const speaker: ?engine.Speaker = if (body.voice_source == .anchor) spk.speaker() else null;
    const result = e.render.render(&g, body, fe.chunks, prog.progress(), speaker, null, &samples) catch |err| {
        log.err("[tts_bluemagpie_v2] render: {s}", .{@errorName(err)});
        return refuse(err);
    };
    log.info("[tts_bluemagpie_v2] rendered {d} samples in {d} samples' time; peak bill {d} B", .{ samples.items.len, samples.items.len, result.bill.total });
    encodeWav(e.a, e, samples.items) catch |err| {
        log.err("[tts_bluemagpie_v2] wav: {s}", .{@errorName(err)});
        return req.refuseFmt(.failed, "the waveform does not encode", "the waveform does not encode: {s}", .{@errorName(err)});
    };
    e.result = result;
    _ = y;
    return .{};
}

const Progress = struct {
    p: *const abi.Progress,

    fn progress(self: *const Progress) engine.Progress {
        return .{ .ctx = @ptrCast(@constCast(self)), .report = report, .left = left };
    }

    fn report(ctx: ?*anyopaque, stage: []const u8, n: u32, total: u32) void {
        const self: *const Progress = @ptrCast(@alignCast(ctx.?));
        self.p.report(self.p.ctx, abi.Str.of(stage), n, total);
    }

    fn left(ctx: ?*anyopaque) bool {
        const self: *const Progress = @ptrCast(@alignCast(ctx.?));
        return self.p.boundary(self.p.ctx);
    }
};

fn refuse(err: anyerror) abi.Verdict {
    return switch (err) {
        error.OutOfMemory => abi.Verdict.refuse(.failed, "out of memory"),
        error.ClientLeft => abi.Verdict.refuse(.failed, "the client left"),
        error.Refused, error.Unsupported, error.NoTaiwaneseRows, error.NoTranslation => abi.Verdict.refuse(.unsupported, "the text is not one this pack reads"),
        error.UnknownUnit, error.BadTokens, error.UnknownSymbol => abi.Verdict.refuse(.unsupported, "a phone or token is outside the pack's vocabularies"),
        error.TooLong => abi.Verdict.refuse(.too_large, "the text is longer than the pack's prompt"),
        error.BadSteps => abi.Verdict.refuse(.unsupported, "steps must be an integer in 1..64"),
        error.NoVoicePrior => abi.Verdict.refuse(.unsupported, "the pack carries no voice prior"),
        error.NoSpeaker => abi.Verdict.refuse(.unsupported, "the pack carries no speaker encoder"),
        error.UnsupportedLayout, error.BadConfig, error.BadLayout, error.BadControls => abi.Verdict.refuse(.unsupported, "the pack's layout is not one this engine runs"),
        error.CliError => abi.Verdict.refuse(.failed, "the device failed"),
        else => abi.Verdict.refuse(.failed, "the render failed"),
    };
}

fn encodeWav(a: std.mem.Allocator, e: *Engine, samples: []const f32) !void {
    const data = samples.len * 2;
    if (data > 0xFFFFFFFF - 36) return error.TooLong;
    try e.wav.ensureTotalCapacity(a, 44 + data);
    var h: [44]u8 = undefined;
    std.mem.writeInt(u32, h[0..4], 0x46464952, .little); // "RIFF"
    std.mem.writeInt(u32, h[4..8], @intCast(36 + data), .little);
    std.mem.writeInt(u32, h[8..12], 0x45564157, .little); // "WAVE"
    std.mem.writeInt(u32, h[12..16], 0x20746d66, .little); // "fmt "
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, h[22..24], 1, .little); // mono
    std.mem.writeInt(u32, h[24..28], config.sample_rate, .little);
    std.mem.writeInt(u32, h[28..32], config.sample_rate * 2, .little);
    std.mem.writeInt(u16, h[32..34], 2, .little);
    std.mem.writeInt(u16, h[34..36], 16, .little);
    std.mem.writeInt(u32, h[36..40], 0x61746164, .little); // "data"
    std.mem.writeInt(u32, h[40..44], @intCast(data), .little);
    e.wav.appendSliceAssumeCapacity(&h);
    for (samples) |s| {
        const v = std.math.clamp(s, -1.0, 1.0);
        const i: i16 = @intFromFloat(@round(v * 32767.0));
        var b: [2]u8 = undefined;
        std.mem.writeInt(i16, &b, i, .little);
        e.wav.appendSliceAssumeCapacity(&b);
    }
}

fn encode(env: *anyopaque, out: *abi.Str) callconv(.c) abi.Verdict {
    const e: *Engine = @ptrCast(@alignCast(env));
    if (e.result == null or e.wav.items.len == 0) return abi.Verdict.refuse(.failed, "no WAV is ready: encode follows a successful step");
    out.* = abi.Str.of(e.wav.items);
    return .{};
}

/// The conformance suite asks for a tiny pack the plugin can load with no files on disk. This family's smallest
/// loadable pack is the real renderer, decoder, timing model and Barbet release — gigabytes of tensors, and the
/// released weights are gated — so the manifest says `"fixture": "none"` and `scripts/check.sh` runs this plugin's
/// own tests (and `--model`, which claims and parses a real pack) instead.
pub fn conformanceFixture(_: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    if (builtin.is_test) return error.SkipZigTest;
    return error.NoConformanceFixture;
}
