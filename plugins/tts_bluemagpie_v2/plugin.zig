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

/// Shown at install and in Settings.
pub const version = "0.1.0";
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
const tokens = @import("tokens.zig");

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
    /// The pack's recording condition, the release's `pristine` (`engine.py:94,254-266`); absent, the renderer is a
    /// v4d and the flow runs without one. A field, not a load local: the render stack keeps the values by copy, and
    /// `assertOutsideTheLoadStack` refuses anything the engine keeps that lives in the load's dead frame.
    rec: ?plan.Rec,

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

    tok: tokens.kit_tokenizer.Tokenizer,
    /// Heap boxes, not fields: `frontend.loadMandarin` keeps these two addresses for the front end's whole life
    /// (`frontend.zig:480-501`), so a by-value field's address would end with `loadPack`'s frame.
    segmenter: *pkuseg.Segmenter,
    zh: frontend.Mandarin,
    lex: *english.Lexicon,
    tl: taiwanese.Frontend,
    g2p: g2p_zh.Table,
    render: engine.Engine,
    /// The pack's own widths, copied out of the parsed `config.json` at load: the request bill sizes its condition and
    /// flow terms from them. Values, not the pack directory: `LoadCtx` is valid during `load` only
    /// (`abi/media.zig:66`), and a `PackDir` kept past it is the host's dead memory (SIGBUS on the first request).
    score_width: u32,
    flow_width: u32,

    /// The body's scratch (`request.Body.text` points into it) and the last request's WAV, valid until the next step.
    scratch: []u8,
    wav: std.ArrayList(u8),
    result: ?engine.Result = null,

    fn deps(self: *const Engine) frontend.Deps {
        return .{
            .tok = &self.tok,
            .segmenter = self.segmenter,
            .mandarin = &self.zh.frontend,
            .english = self.lex,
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

/// The load's refusals, one name per way a pack can be wrong; `refusal` gives each the host's `Verdict`, so a
/// refused pack reaches the client by name. A `load` that returned `null` left `out` unset (the host read `.ok`
/// with no engine) and never ran an `errdefer`, so a half-loaded pack kept its arena, its tables and its weights
/// (`CLAUDE.md` rule 6).
const LoadError = error{
    OutOfMemory,
    ListingOverflow,
    ListingFailed,
    FoldersTooDeep,
    ConfigUnreadable,
    ConfigInvalid,
    VocabUnreadable,
    VocabInvalid,
    ElasticityUnreadable,
    ElasticityInvalid,
    SimplifyUnreadable,
    SimplifyInvalid,
    RendererUnreadable,
    BaseUnreadable,
    CodecUnreadable,
    NamespaceCollision,
    TimingUnreadable,
    WatermarkUnreadable,
    VoiceUnreadable,
    HeadsUnreadable,
    BarbetUnreadable,
    CampplusUnreadable,
    SidecarUnreadable,
    SidecarInvalid,
    TokenizerInvalid,
    SegmenterInvalid,
    EnglishInvalid,
    TaiwaneseInvalid,
    G2pInvalid,
    MandarinInvalid,
    RenderInvalid,
    GeometryMismatch,
    RecInvalid,
    RecMismatch,
};

/// The text of each refusal, and the code the host shows: static strings, so the host may read `why` after `load`
/// returns (`abi/common.zig:25-45`).
fn refusal(err: LoadError) abi.Verdict {
    return switch (err) {
        error.OutOfMemory => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: out of memory"),
        error.ListingOverflow => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's folders hold more names than the reader can list"),
        error.ListingFailed => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's folders do not read"),
        error.FoldersTooDeep => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's folders nest deeper than this family's"),
        error.ConfigUnreadable => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack has no readable config.json"),
        error.ConfigInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: config.json is not a config this plugin runs"),
        error.VocabUnreadable => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack has no readable vocab.json"),
        error.VocabInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: vocab.json is not the two symbol tables"),
        error.ElasticityUnreadable => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack has no readable phone_stats.json"),
        error.ElasticityInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: phone_stats.json is not the elasticity column"),
        error.SimplifyUnreadable => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack has no readable simplify.json"),
        error.SimplifyInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: simplify.json is not hanziconv's map"),
        error.RendererUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's renderer weights do not load"),
        error.BaseUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's base weights do not load"),
        error.CodecUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's codec weights do not load"),
        error.NamespaceCollision => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the base and codec namespaces collide with the renderer's"),
        error.TimingUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's timing weights do not load"),
        error.WatermarkUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's watermark weights do not load"),
        error.VoiceUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's voice prior does not load"),
        error.HeadsUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's heads do not load"),
        error.BarbetUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's Barbet release does not load"),
        error.CampplusUnreadable => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's speaker encoder does not load"),
        error.SidecarUnreadable => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack has no readable speaker-encoder sidecar"),
        error.SidecarInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the speaker-encoder sidecar does not describe its weights"),
        error.TokenizerInvalid => abi.Verdict.refuse(.failed, "tts_bluemagpie_v2: the pack's tokenizer.json does not load"),
        error.SegmenterInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's segmenter tables do not load"),
        error.EnglishInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's English lexicon does not load"),
        error.TaiwaneseInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's Taiwanese tables do not load"),
        error.G2pInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's zh G2P table does not load"),
        error.MandarinInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's Mandarin tables do not load"),
        error.RenderInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's weights do not compose the render stack"),
        error.GeometryMismatch => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: config.json's geometry is not the renderer's"),
        error.RecInvalid => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's recording condition table does not read or is not the release's pristine condition"),
        error.RecMismatch => abi.Verdict.refuse(.unsupported, "tts_bluemagpie_v2: the pack's recording condition table and its renderer disagree"),
    };
}

fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const e = loadPack(gpa, ctx) catch |err| {
        out.* = refusal(err);
        return null;
    };
    return e;
}

/// Debug-only, at the end of `loadPack`: nothing the engine keeps may point into the stack between this walk's
/// own frame and the load's frame top. That memory is the load's own locals (megabytes of them in a Debug build:
/// a local sat 5 MB below the frame pointer) and its callees' frames, all dead at return. The load built three
/// such pointers (the render stack, the front end's ports, the speaker encoder's map), and every request of a
/// ReleaseFast build then read a dead frame while Debug survived by luck. Every field is read by value and a
/// pointer is followed two levels deep; the host's own frames are above the load's frame and are not looked at.
/// A byte range a kept pointer may not fall in: the load's dead stack, and the load context and its own bytes.
const DeadRange = struct { lo: usize, hi: usize };

fn inDead(addr: usize, stack_top: usize, dead: []const DeadRange) bool {
    const dead_below = stack_top -| (1 << 20);
    if (addr >= dead_below and addr < stack_top) return true;
    for (dead) |r| if (addr >= r.lo and addr < r.hi) return true;
    return false;
}

/// Debug-only, and testable: the first address the walk finds inside a dead range, or null. `assertOutsideTheLoadStack`
/// is the panic around it.
fn deadAt(comptime T: type, ptr: *const T, stack_top: usize, hops: usize, dead: []const DeadRange) ?usize {
    switch (@typeInfo(T)) {
        .pointer => |p| {
            if (p.size == .one and @typeInfo(p.child) == .@"fn") return null;
            const addr = if (p.size == .slice) @intFromPtr(ptr.*.ptr) else @intFromPtr(ptr.*);
            if (inDead(addr, stack_top, dead)) return addr;
            const follow = hops != 0 and p.size == .one and switch (@typeInfo(p.child)) {
                .@"struct", .@"union", .array, .optional, .error_union => true,
                else => false,
            };
            if (follow) return deadAt(p.child, ptr.*, stack_top, hops - 1, dead);
            if (p.size == .slice and ptr.*.len != 0) {
                if (comptime holdsPointers(p.child)) for (ptr.*) |*el| if (deadAt(p.child, el, stack_top, hops, dead)) |bad| return bad;
            }
        },
        .array => |a| if (comptime holdsPointers(a.child)) {
            for (ptr) |*el| if (deadAt(a.child, el, stack_top, hops, dead)) |bad| return bad;
        },
        .optional => |o| if (comptime holdsPointers(o.child)) {
            if (ptr.*) |*some| if (deadAt(o.child, some, stack_top, hops, dead)) |bad| return bad;
        },
        .@"struct" => |s| {
            inline for (s.field_names, s.field_types, s.field_attrs) |name, ft, attrs| {
                if (!attrs.@"comptime" and comptime holdsPointers(ft)) if (deadAt(ft, &@field(ptr.*, name), stack_top, hops, dead)) |bad| return bad;
            }
        },
        .@"union" => |u| if (u.tag_type != null) {
            switch (ptr.*) {
                inline else => |*active| return deadAt(@TypeOf(active.*), active, stack_top, hops, dead),
            }
        },
        .error_union => |e| if (comptime holdsPointers(e.payload)) {
            if (ptr.*) |*ok| {
                if (deadAt(e.payload, ok, stack_top, hops, dead)) |bad| return bad;
            } else |_| {}
        },
        else => {},
    }
    return null;
}

fn assertOutsideTheLoadStack(comptime T: type, ptr: *const T, stack_top: usize, hops: usize, dead: []const DeadRange) void {
    if (deadAt(T, ptr, stack_top, hops, dead)) |addr| deadFrame(T, addr);
}

fn deadFrame(comptime T: type, addr: usize) noreturn {
    std.debug.print("[tts_bluemagpie_v2] a pointer held by {s} points into the load's dead memory at 0x{x}\n", .{ @typeName(T), addr });
    @panic("tts_bluemagpie_v2: a pointer held by " ++ @typeName(T) ++ " points into the load's dead frame");
}

/// Whether a value of `T` can hold an address.
fn holdsPointers(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => true,
        .array => |a| holdsPointers(a.child),
        .optional => |o| holdsPointers(o.child),
        .@"struct" => |s| blk: {
            for (s.field_types) |ft| if (holdsPointers(ft)) break :blk true;
            break :blk false;
        },
        .@"union" => |u| blk: {
            for (u.field_types) |ft| if (holdsPointers(ft)) break :blk true;
            break :blk false;
        },
        .error_union => |e| holdsPointers(e.payload),
        else => false,
    };
}

/// The pack, loaded once. Every allocation is a local owned by an `errdefer` until it moves into `Engine` at the
/// end, so a refusal anywhere frees what the steps before it took.
fn loadPack(a: std.mem.Allocator, ctx: *const abi.LoadCtx) LoadError!*Engine {
    const dir = ctx.dir;
    const root = ctx.model_dir.slice();
    const io = std.Io.Threaded.global_single_threaded.io();
    log.info("[tts_bluemagpie_v2] loading {s}", .{root});

    // The folders first: `billLoad` reserved for exactly this walk (`config.zig:packBytes`), and a pack whose
    // folders cannot be listed has a bill this plugin cannot stand behind.
    _ = config.packBytes(dir) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the folder walk: {s}", .{@errorName(err)});
        return switch (err) {
            error.ListingOverflow => error.ListingOverflow,
            error.ListingFailed => error.ListingFailed,
            error.TooDeep => error.FoldersTooDeep,
        };
    };

    var diag: config.Diag = .{};
    defer diag.deinit();

    var cbuf: [256 << 10]u8 = undefined;
    const cfg_json = readPack(dir, "config.json", &cbuf) orelse return error.ConfigUnreadable;
    var cfg = config.parseConfig(a, cfg_json, &diag) catch |err| {
        log.err("[tts_bluemagpie_v2] config.json: {s} ({s})", .{ diag.message, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.ConfigInvalid;
    };
    errdefer cfg.deinit();

    var vbuf: [256 << 10]u8 = undefined;
    const vocab_json = readPack(dir, cfg.vocab, &vbuf) orelse return error.VocabUnreadable;
    var vocab = config.parseVocab(a, vocab_json, &diag) catch |err| {
        log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ cfg.vocab, diag.message, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.VocabInvalid;
    };
    errdefer vocab.deinit();

    var sbuf: [512 << 10]u8 = undefined;
    const stats = readPack(dir, cfg.tables.phone_stats, &sbuf) orelse return error.ElasticityUnreadable;
    var el = config.parseElasticity(a, stats, &diag) catch |err| {
        log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ cfg.tables.phone_stats, diag.message, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.ElasticityInvalid;
    };
    errdefer el.deinit();

    // The hanziconv map the Mandarin front end takes at load (`Deps.simplify`, `mandarin.zig`). `dir` reads paths
    // relative to the pack root (`abi/common.zig:76-114`), so the name is the config's table folder, never the model
    // directory joined with it.
    var simplify: config.Simplify = undefined;
    {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const file = std.fmt.bufPrint(&pbuf, "{s}/simplify.json", .{cfg.tables.mandarin}) catch return error.SimplifyUnreadable;
        var sbuf2: [4 << 20]u8 = undefined;
        const body = readPack(dir, file, &sbuf2) orelse return error.SimplifyUnreadable;
        simplify = config.parseSimplify(a, body, &diag) catch |err| {
            log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ file, diag.message, @errorName(err) });
            return if (err == error.OutOfMemory) error.OutOfMemory else error.SimplifyInvalid;
        };
    }
    errdefer simplify.deinit();

    // The recording condition, when the config names one: the release renders every pack with `rec_in` under
    // `REC = 'pristine'` (`engine.py:94,198`), and the table is that condition resolved (`tools/pack_rec.py`). The
    // renderer's own `flow.rec_in.*` must agree with it; the two checks are below, after the weights load.
    var rec: ?plan.Rec = null;
    if (cfg.tables.rec) |path| {
        rec = config.loadRec(a, dir, path, &diag) catch |err| {
            log.err("[tts_bluemagpie_v2] {s}: {s} ({s})", .{ path, diag.message, @errorName(err) });
            return if (err == error.OutOfMemory) error.OutOfMemory else error.RecInvalid;
        };
    }

    var renderer = try loadWeights(a, root, cfg.renderer, .renderer);
    errdefer renderer.deinit();
    inline for (.{ .{ "base", cfg.base, Weight.base }, .{ "codec", cfg.codec, Weight.codec } }) |which| {
        var w = try loadWeights(a, root, which[1], which[2]);
        defer w.deinit();
        merge(a, &renderer, &w, which[0]) catch |err| {
            log.err("[tts_bluemagpie_v2] pack: merging the {s} weights: {s}", .{ which[0], @errorName(err) });
            return if (err == error.OutOfMemory) error.OutOfMemory else error.NamespaceCollision;
        };
    }

    // The rule of `engine.py:94,198`: `Engine.has_rec = hasattr(flow, 'rec_in')`, and `set_rec(REC)` then always
    // builds the condition. A pack whose renderer carries `flow.rec_in.*` without the table cannot be rendered the
    // way the reference renders it; a table on a v4d renderer would make one up.
    const has_rec = renderer.get("flow.rec_in.0.weight") != null;
    if (has_rec != (rec != null)) {
        if (has_rec) {
            log.err("[tts_bluemagpie_v2] pack: the renderer carries the recording condition (flow.rec_in.*) but config.json's tables.rec names no table; the release renders it with `pristine` (engine.py:94,198), so this pack cannot be rendered as the reference renders it", .{});
        } else {
            log.err("[tts_bluemagpie_v2] pack: config.json's tables.rec names a condition but the renderer carries no flow.rec_in.*; a v4d pack is rendered without one (engine.py:198)", .{});
        }
        return error.RecMismatch;
    }

    var timing_w = try loadWeights(a, root, cfg.timing, .timing);
    errdefer timing_w.deinit();
    var watermark_w = try loadWeights(a, root, cfg.watermark, .watermark);
    errdefer watermark_w.deinit();
    var prior_w = try loadWeights(a, root, cfg.voice, .voice);
    errdefer prior_w.deinit();
    var heads_w = try loadWeights(a, root, cfg.heads, .heads);
    errdefer heads_w.deinit();
    var barbet_w = try loadWeights(a, root, cfg.barbet, .barbet);
    errdefer barbet_w.deinit();
    var campplus_w = try loadWeights(a, root, cfg.campplus, .campplus);
    errdefer campplus_w.deinit();

    var cam_geo = try campplusGeometry(a, dir, cfg.campplus_sidecar);
    errdefer cam_geo.deinit(a);
    var tok = tokens.kit_tokenizer.loadTokenizer(io, a, root) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tokenizer, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.TokenizerInvalid;
    };
    errdefer tok.deinit();

    const segpath = try join(a, root, cfg.tables.pkuseg);
    defer a.free(segpath);
    const segmenter = try a.create(pkuseg.Segmenter);
    errdefer a.destroy(segmenter);
    segmenter.* = pkuseg.Segmenter.load(a, segpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.pkuseg, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.SegmenterInvalid;
    };
    errdefer segmenter.deinit();

    const enpath = try join(a, root, cfg.tables.english);
    defer a.free(enpath);
    const lex = try a.create(english.Lexicon);
    errdefer a.destroy(lex);
    lex.* = english.Lexicon.load(a, enpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.english, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.EnglishInvalid;
    };
    errdefer lex.deinit();

    const twpath = try join(a, root, cfg.tables.taiwanese);
    defer a.free(twpath);
    var tl = taiwanese.Frontend.load(a, twpath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.taiwanese, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.TaiwaneseInvalid;
    };
    errdefer tl.deinit();

    const g2ppath = try join(a, root, cfg.tables.g2p_zh);
    defer a.free(g2ppath);
    var g2p = g2p_zh.Table.load(a, g2ppath) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.g2p_zh, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.G2pInvalid;
    };
    errdefer g2p.deinit();

    const zhpath = try join(a, root, cfg.tables.mandarin);
    defer a.free(zhpath);
    var zh = frontend.loadMandarin(a, zhpath, segmenter, lex, .{ .pairs = simplify.pairs }, null) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ cfg.tables.mandarin, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.MandarinInvalid;
    };
    errdefer zh.deinit(a);

    const vowels = vowelSet(a, &vocab.renderer) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the vowel set: {s}", .{@errorName(err)});
        return error.OutOfMemory;
    };
    errdefer a.free(vowels);

    const stream = ops.Stream{ .ctx = ctx.stream.ctx };

    const fbank = voice.Fbank.init(80) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the fbank: {s}", .{@errorName(err)});
        return error.RenderInvalid;
    };

    const scratch = try a.alloc(u8, 256 << 10);
    errdefer a.free(scratch);

    const e = try a.create(Engine);
    // A refusal from here on destroys the struct; the maps' own `errdefer`s free them, as before.
    errdefer a.destroy(e);
    e.* = .{
        .a = a,
        .stream = stream,
        .cfg = cfg,
        .vocab = vocab,
        .elasticity = el,
        .simplify = simplify,
        .vowels = vowels,
        .rec = rec,
        .renderer = renderer,
        .timing = timing_w,
        .watermark = watermark_w,
        .prior = prior_w,
        .heads = heads_w,
        .barbet_w = barbet_w,
        .barbet_model = undefined,
        .campplus_w = campplus_w,
        .cam_geo = cam_geo,
        .cam = undefined,
        .fbank = fbank,
        .tok = tok,
        .segmenter = segmenter,
        .zh = zh,
        .lex = lex,
        .tl = tl,
        .g2p = g2p,
        .render = undefined,
        .score_width = cfg.geometry.score_width,
        .flow_width = cfg.geometry.flow_width,
        .scratch = scratch,
        .wav = .empty,
    };
    // The stack keeps pointers, so it is built from the heap engine's own fields, never from this frame's locals: a
    // ReleaseFast build read a dead `Weights` here and reported `barbet: the pack has no model.embed_tokens.weight`
    // (`plugin.zig:390-396` before this change; `abi/media.zig:107` keeps `dir` alive for the engine's lifetime).
    e.render = engine.Engine.init(a, stream, .{
        .renderer = &e.renderer,
        .timing = &e.timing,
        .watermark = &e.watermark,
        .prior = &e.prior,
        .barbet = &e.barbet_w,
    }, .{
        .timing_heads = e.cfg.timing_heads,
        .decode_centered_past = e.cfg.decode_centered_past,
        .anchor = e.cfg.anchor,
    }, .{
        .renderer = &e.vocab.renderer,
        .timing = &e.vocab.timing,
        .elasticity = &e.elasticity.map,
        .rec = e.rec,
    }) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the render stack: {s}", .{@errorName(err)});
        return if (err == error.OutOfMemory) error.OutOfMemory else error.RenderInvalid;
    };
    errdefer e.render.deinit();
    // Both models keep their map's address (`campplus.zig:108`, `barbet.zig:103`), so they are built from the
    // engine's own maps: built from this frame's locals before the move, a ReleaseFast request read a dead map.
    e.cam = campplus.CamPlus.init(&e.campplus_w, e.cam_geo) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the speaker encoder's structure: {s}", .{@errorName(err)});
        return if (err == error.OutOfMemory) error.OutOfMemory else error.SidecarInvalid;
    };
    e.barbet_model = barbet.Barbet.init(&e.barbet_w) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the Barbet release: {s}", .{@errorName(err)});
        return if (err == error.OutOfMemory) error.OutOfMemory else error.RenderInvalid;
    };
    // `geometry` sizes `billRequest` and the weights state the same widths: a config that disagrees bills a lower
    // bound than the render allocates, so it is refused here, by name (`config.zig:checkGeometry`).
    config.checkGeometry(e.cfg.geometry, @intCast(e.render.stack.width()), @intCast(e.render.flow_geo.width), &diag, a) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s} ({s})", .{ diag.message, @errorName(err) });
    };
    if (std.debug.runtime_safety) {
        // The load context and everything it names die with `load` (`abi/media.zig:66`); a pointer into any of them is
        // the SIGBUS the server hit on its first request. `Engine.dir` held exactly that.
        var dead: [4]DeadRange = undefined;
        var n: usize = 0;
        dead[n] = .{ .lo = @intFromPtr(ctx), .hi = @intFromPtr(ctx) + @sizeOf(abi.LoadCtx) };
        n += 1;
        dead[n] = .{ .lo = @intFromPtr(ctx.dir), .hi = @intFromPtr(ctx.dir) + @sizeOf(abi.PackDir) };
        n += 1;
        for ([_][]const u8{ ctx.model_dir.slice(), ctx.settings_json.slice() }) |bytes| {
            if (bytes.len == 0 or n == dead.len) continue;
            dead[n] = .{ .lo = @intFromPtr(bytes.ptr), .hi = @intFromPtr(bytes.ptr) + bytes.len };
            n += 1;
        }
        assertOutsideTheLoadStack(Engine, e, @frameAddress(), 2, dead[0..n]);
    }
    log.info("[tts_bluemagpie_v2] loaded: {d} renderer rows, {d} timing rows, {d} vowels", .{ vocab.renderer.count(), vocab.timing.count(), vowels.len });
    return e;
}

/// The weight files, one per map: `ops.loadFile`'s error is this plugin's refusal for that part of the pack.
const Weight = enum { renderer, base, codec, timing, watermark, voice, heads, barbet, campplus };

fn loadWeights(a: std.mem.Allocator, root: []const u8, rel: []const u8, which: Weight) LoadError!ops.Weights {
    return ops.loadFile(a, root, rel) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: the {s} weights ({s}): {s}", .{ @tagName(which), rel, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else switch (which) {
            .renderer => error.RendererUnreadable,
            .base => error.BaseUnreadable,
            .codec => error.CodecUnreadable,
            .timing => error.TimingUnreadable,
            .watermark => error.WatermarkUnreadable,
            .voice => error.VoiceUnreadable,
            .heads => error.HeadsUnreadable,
            .barbet => error.BarbetUnreadable,
            .campplus => error.CampplusUnreadable,
        };
    };
}

fn campplusGeometry(a: std.mem.Allocator, dir: *const abi.PackDir, sidecar: []const u8) LoadError!campplus.Geometry {
    var buf: [256 << 10]u8 = undefined;
    const json = readPack(dir, sidecar, &buf) orelse return error.SidecarUnreadable;
    var fx = ops.Fixture.parse(a, json) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ sidecar, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.SidecarInvalid;
    };
    defer fx.deinit();
    return campplus.sidecarGeometry(a, &fx) catch |err| {
        log.err("[tts_bluemagpie_v2] pack: {s}: {s}", .{ sidecar, @errorName(err) });
        return if (err == error.OutOfMemory) error.OutOfMemory else error.SidecarInvalid;
    };
}

fn vowelSet(a: std.mem.Allocator, vocab: *const plan.Vocab) error{OutOfMemory}![]const []const u8 {
    const symbols = try a.alloc([]const u8, vocab.count());
    var i: usize = 0;
    var it = vocab.iterator();
    while (it.next()) |e| : (i += 1) symbols[i] = e.key_ptr.*;
    defer a.free(symbols);
    return control.vowelSet(a, symbols) catch return error.OutOfMemory;
}

fn unload(env: *anyopaque) callconv(.c) void {
    const e: *Engine = @ptrCast(@alignCast(env));
    const a = e.a;
    e.render.deinit();
    e.wav.deinit(a);
    a.free(e.scratch);
    // `vowelSet`'s slice: its strings belong to the vocab's arena, freed below with it.
    a.free(e.vowels);
    // The sidecar's own conv lists; `e.cam.geo` is a copy that aliases these.
    e.cam_geo.deinit(a);
    e.g2p.deinit();
    e.tl.deinit();
    e.lex.deinit();
    e.a.destroy(e.lex);
    e.zh.deinit(a);
    e.segmenter.deinit();
    e.a.destroy(e.segmenter);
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

    // A request whose reserved peak is past what the machine grants is refused here, by name, before any GPU work:
    // the ABI puts that refusal in `step` (`abi/media.zig:174-175`), and the bill is the number the scheduler reserved.
    if (req.machine) |m| {
        const grant = config.grant(m);
        if (grant != 0) {
            const need = config.billRequestBody(e.score_width, e.flow_width, abi.Str.of(req.body.slice()));
            if (need > grant) {
                log.err("[tts_bluemagpie_v2] request: needs {d} B, the machine grants {d} B", .{ need, grant });
                return req.refuseFmt(.unsupported, "the request is past this machine's memory", "this request would need {d} bytes at its peak; this machine can take {d}", .{ need, grant });
            }
        }
    }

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

// ── tests ──
//
// `zig build test` is rooted at `config.zig` and links nothing but libSystem, so this file's test runs in the live
// binary, which imports it (`live_tests.zig`): a refused load still allocates through the host allocator and maps
// weight files, and only a test with the kit's MLX open can see that.

const testing = std.testing;

/// A `PackDir` over a real directory: the load reads its configs through `dir` and its weights through paths under
/// `ctx.model_dir`, so both point at this root (`abi/common.zig:77-114`).
pub const FsDir = struct {
    root: []const u8,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    fn path(self: *const FsDir, rel: []const u8, buf: []u8) ?[]const u8 {
        if (rel.len == 0) return self.root;
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ self.root, rel }) catch null;
    }

    pub fn packDir(self: *const FsDir) abi.PackDir {
        return .{ .ctx = @constCast(self), .exists = exists, .read = read, .safetensors_header = header, .list = list, .file_bytes = fileBytes };
    }

    fn exists(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) bool {
        const self: *const FsDir = @ptrCast(@alignCast(ctx.?));
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p = self.path(rel.slice(), &buf) orelse return false;
        _ = std.Io.Dir.cwd().statFile(io(), p, .{}) catch return false;
        return true;
    }

    fn read(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const self: *const FsDir = @ptrCast(@alignCast(ctx.?));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const p = self.path(rel.slice(), &pbuf) orelse return abi.Verdict.refuse(.failed, "no such file in the pack");
        const body = std.Io.Dir.cwd().readFileAlloc(io(), p, std.heap.c_allocator, .limited(cap)) catch |err|
            return abi.Verdict.refuse(if (err == error.StreamTooLong) .too_large else .failed, "the file does not read");
        defer std.heap.c_allocator.free(body);
        @memcpy(buf[0..body.len], body);
        len.* = body.len;
        return .{};
    }

    /// This plugin never reads a header through `dir` (its weights come through `ops.loadFile`), so the entry exists
    /// only to complete the table.
    fn header(_: ?*anyopaque, _: abi.Str, _: [*]u8, _: usize, _: *usize) callconv(.c) abi.Verdict {
        return abi.Verdict.refuse(.failed, "this plugin reads no safetensors header through the pack directory");
    }

    fn list(ctx: ?*anyopaque, rel: abi.Str, buf: [*]u8, cap: usize, len: *usize) callconv(.c) abi.Verdict {
        const self: *const FsDir = @ptrCast(@alignCast(ctx.?));
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const p = self.path(rel.slice(), &pbuf) orelse return abi.Verdict.refuse(.failed, "no such folder in the pack");
        var d = std.Io.Dir.cwd().openDir(io(), p, .{ .iterate = true }) catch
            return abi.Verdict.refuse(.failed, "no such folder in the pack");
        defer d.close(io());
        var n: usize = 0;
        var it = d.iterate();
        while ((it.next(io()) catch return abi.Verdict.refuse(.failed, "the folder does not list"))) |ent| {
            const folder = ent.kind == .directory;
            if (n + ent.name.len + 1 + @intFromBool(folder) > cap)
                return abi.Verdict.refuse(.too_large, "listing larger than the read bound");
            @memcpy(buf[n..][0..ent.name.len], ent.name);
            n += ent.name.len;
            if (folder) {
                buf[n] = '/';
                n += 1;
            }
            buf[n] = 0;
            n += 1;
        }
        len.* = n;
        return .{};
    }

    fn fileBytes(ctx: ?*anyopaque, rel: abi.Str) callconv(.c) u64 {
        const self: *const FsDir = @ptrCast(@alignCast(ctx.?));
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p = self.path(rel.slice(), &buf) orelse return 0;
        const st = std.Io.Dir.cwd().statFile(io(), p, .{}) catch return 0;
        return if (st.kind == .file) st.size else 0;
    }
};

/// `config.json` of the smallest pack this plugin claims (the fields `config.zig` requires, at the reference's
/// values).
const minimal_config =
    \\{"model_type":"bluemagpie_tts_v2",
    \\ "weights":{"renderer":"renderer.safetensors","base":"base.safetensors","codec":"codec.safetensors",
    \\  "timing":"timing.safetensors","voice":"voice.safetensors","watermark":"watermark.safetensors",
    \\  "heads":"heads.safetensors","barbet":"model.safetensors","campplus":"campplus.safetensors",
    \\  "campplus_sidecar":"campplus.json","tokenizer":"tokenizer.json","vocab":"vocab.json"},
    \\ "geometry":{"score_width":768,"flow_width":1024,"latent_dim":32,"state_dim":1536},
    \\ "timing_heads":4,"decode_centered_past":true,"anchor":false,"english":true,"split_words":true,
    \\ "number_head":true,"g2p_head":true,
    \\ "tables":{"pkuseg":"tables/pkuseg","mandarin":"tables/mandarin","english":"tables/english",
    \\  "taiwanese":"tables/taiwanese","g2p_zh":"tables/g2p_zh","phone_stats":"tables/phone_stats.json"},
    \\ "voice":{"prior_guidance":2.0,"prior_temperature":0.6}}
;

/// A `vocab.json` of the reference's two sizes (the parsers refuse any other), `<silence>` at row 0.
fn vocabJson(a: std.mem.Allocator, renderer: u32, timing: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"renderer\":{\"<silence>\":0");
    var i: u32 = 1;
    while (i < renderer) : (i += 1) try out.print(a, ",\"r{d}\":{d}", .{ i, i });
    try out.appendSlice(a, "},\"timing\":{");
    i = 0;
    while (i < timing) : (i += 1) try out.print(a, "{s}\"t{d}\":{d}", .{ if (i == 0) "" else ",", i, i });
    try out.appendSlice(a, "}}");
    return out.toOwnedSlice(a);
}

test "tts_bluemagpie_v2 plugin: a load refused after the weights are mapped frees every piece" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/pack", .{tmp.sub_path[0..]});
    defer a.free(root);
    try tmp.dir.createDirPath(io, "pack/tables/mandarin");

    const vocab = try vocabJson(a, config.renderer_rows, config.timing_rows);
    defer a.free(vocab);
    const renderer = try kit.sdk.fixture.safetensors(a, &.{.{
        .name = "score.phone.weight",
        .shape = &.{ 2, 2 },
        .data = &.{ 1, 2, 3, 4 },
    }});
    defer a.free(renderer);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = minimal_config });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/vocab.json", .data = vocab });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/tables/phone_stats.json", .data = "{\"phones\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/tables/mandarin/simplify.json", .data = "[[13427,13383]]" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/renderer.safetensors", .data = renderer });

    var fs = FsDir{ .root = root };
    const dir = fs.packDir();
    var ctx = abi.LoadCtx{ .model_dir = abi.Str.of(root), .dir = &dir };
    // mlx-c's default error handler exits the process (`sdk/host_process.zig:113-121`); the kit's latch turns a
    // missing weight file into `error.MlxError`, which is the refusal this test runs on.
    kit.mlx.installErrorHandler();

    // `base.safetensors` is absent. By then the config's arena, the two vocabularies, the elasticity column, the
    // hanziconv map and the renderer's map are all owned, and `return null` used to leave every one of them behind
    // (`testing.allocator` notices a leak at the end of this test).
    try testing.expectError(error.BaseUnreadable, loadPack(a, &ctx));
    try testing.expectEqual(abi.Verdict.Code.failed, refusal(error.BaseUnreadable).code);
    try testing.expect(std.mem.indexOf(u8, refusal(error.BaseUnreadable).why.slice(), "base weights") != null);

    // A base file that renames one of the renderer's tensors refuses after both maps are mapped: the collision frees
    // the moved tensor and its name, and the `errdefer`s free both maps.
    const colliding = try kit.sdk.fixture.safetensors(a, &.{.{
        .name = "score.phone.weight",
        .shape = &.{ 2, 2 },
        .data = &.{ 5, 6, 7, 8 },
    }});
    defer a.free(colliding);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/base.safetensors", .data = colliding });
    try testing.expectError(error.NamespaceCollision, loadPack(a, &ctx));

    // The same pack with the colliding half renamed gets as far as the codec: the merge freed the base map and the
    // renderer's, and the codec's absence is the next named refusal.
    const merged = try kit.sdk.fixture.safetensors(a, &.{.{
        .name = "base.norm",
        .shape = &.{2},
        .data = &.{ 5, 6 },
    }});
    defer a.free(merged);
    try tmp.dir.writeFile(io, .{ .sub_path = "pack/base.safetensors", .data = merged });
    try testing.expectError(error.CodecUnreadable, loadPack(a, &ctx));

    // `load` answers the host with the refusal instead of the bare null the host read as success (`plugin.zig:load`).
    var verdict: abi.Verdict = .{};
    try testing.expectEqual(@as(?*anyopaque, null), load(&ctx, &verdict));
    try testing.expectEqual(abi.Verdict.Code.failed, verdict.code);
    try testing.expect(std.mem.indexOf(u8, verdict.why.slice(), "codec weights") != null);

    // The three failures latched three MLX errors; leave none behind for the tests after this one.
    var msg: [512]u8 = undefined;
    while (kit.mlx.takeError(&msg)) |_| {}
}

test "tts_bluemagpie_v2 plugin: the render stack points into the engine, never into the load's frame" {
    // A ReleaseFast build read a dead `Weights` from `loadPack`'s frame after it returned: `barbet: the pack has no
    // model.embed_tokens.weight`, `missing decoder.blocks50.0.pw2.weight (map 320655320)`. Debug survived on luck, so
    // the structure is asserted instead: every map pointer the stack holds lies inside the `Engine` it belongs to.
    const env = std.c.getenv("BLUEMAGPIE_V2_PACK") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const root = std.mem.span(env);
    var fs = FsDir{ .root = root };
    const dir = fs.packDir();
    // The stack allocates on a stream (`Engine.init`), as the host gives one on every load.
    const gpu = kit.mlx.mlx_default_gpu_stream_new();
    var ctx = abi.LoadCtx{ .model_dir = abi.Str.of(root), .dir = &dir, .stream = .{ .ctx = gpu.ctx } };
    kit.mlx.installErrorHandler();
    const e = try loadPack(a, &ctx);
    defer unload(e);
    // The four pointers the engine keeps: the text encoder's map, the timing map the model reads, and the three
    // tables. Each one was a local's address before the change, so each assertion fails on the old shape.
    try testing.expectEqual(@intFromPtr(&e.barbet_w), @intFromPtr(e.render.barbet.?.w));
    try testing.expectEqual(@intFromPtr(&e.timing), @intFromPtr(e.render.timing_weights));
    try testing.expectEqual(@intFromPtr(&e.vocab.renderer), @intFromPtr(e.render.renderer_vocab));
    try testing.expectEqual(@intFromPtr(&e.vocab.timing), @intFromPtr(e.render.timing_vocab));
    try testing.expectEqual(@intFromPtr(&e.elasticity.map), @intFromPtr(e.render.elasticity));
    // The front end's two ports (`frontend.zig:492-501`): heap boxes, because `loadMandarin` keeps the addresses.
    try testing.expectEqual(@intFromPtr(e.segmenter), @intFromPtr(e.zh.ctx.segmenter));
    try testing.expectEqual(@intFromPtr(e.lex), @intFromPtr(e.zh.ctx.english.?));
}

test "tts_bluemagpie_v2 plugin: the walk finds a pointer into the load context, not a heap box" {
    // `Engine.dir` held `ctx.dir`, whose memory the host reuses once `load` returns (`abi/media.zig:66`): the server
    // died with SIGBUS reading `config.json` through it on the first request. The ranges the walk now takes cover the
    // context itself and what it names; `stack_top: 0` switches its own dead-frame range off, so this test is about
    // those ranges alone.
    const Hold = struct { p: *const u8, n: usize };
    var context_bytes: [@sizeOf(abi.LoadCtx)]u8 = undefined;
    const dead = [_]DeadRange{.{ .lo = @intFromPtr(&context_bytes), .hi = @intFromPtr(&context_bytes) + context_bytes.len }};
    var held = Hold{ .p = @ptrCast(&context_bytes), .n = 1 };
    try testing.expectEqual(@intFromPtr(&context_bytes), deadAt(Hold, &held, 0, 2, &dead).?);
    // The load's own stack range still works when it is on.
    try testing.expectEqual(@intFromPtr(&context_bytes), deadAt(Hold, &held, @frameAddress(), 2, &.{}).?);
    // A heap box the engine owns is not dead.
    const box = try testing.allocator.create(u8);
    defer testing.allocator.destroy(box);
    held = .{ .p = box, .n = 1 };
    try testing.expectEqual(@as(?usize, null), deadAt(Hold, &held, @frameAddress(), 2, &dead));
}
