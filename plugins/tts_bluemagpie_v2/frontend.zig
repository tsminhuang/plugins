//! The front end of one request, on the device only where the number head and the letter-to-phone n-best need it:
//! the reference's `_layout` (`renderer-v5/engine.py:947-1006`), `_prepare`'s front-end half (`:663-761`), the three
//! dispatch paths (`:678-685`: the `[台語]` phone front end, a Mandarin sentence with Tâi-lô stretches, the ordinary
//! Mandarin + English code-switch front end), `synth`'s tag and place handling (`:1022-1030`) and the anchor voice's
//! speaker encoder (`:444-448`).
//!
//! Every step is a call into a module ported on its own — `control.zig` (markup), `frontend_plan.zig` (layout, the
//! number rules, unit assembly), `pkuseg.zig`, `mandarin.zig`, `english.zig`, `taiwanese.zig`, `g2p_zh.zig`,
//! `heads.zig`, `tokens.zig` — and the composition is the reference's own order. The result is the `Chunk` list
//! `engine.zig` renders: prompt ids, the token binding, the units, the markup and the time line.
//!
//! Two heads are consulted only when the reference consults them: the number-reading head on a sentence with an
//! integer of two or more digits (`reading/num_reader.py:70-127`), and the G2P n-best only when the English tables
//! hold nothing for a word (`renderer-v6/english_g2p.py:69-71`, decided in `english.zig` and asked through
//! `english.Source`). Both run in a `Graph` scope of their own that ends before the chunk is built.
//!
//! Offsets: `control` counts code points (as Python does); the engine's `Chunk` and `Unit` carry byte offsets into
//! the chunk's UTF-8 text, because `engine_plan.punctBetween` and the pack's bounds are byte-wise. The words the
//! front end answers are kept in code points (they index both the chunk text and the language model's text, whose
//! code-point counts are equal) and are converted once, at the end.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

const ops = @import("ops.zig");
const plan = @import("engine_plan.zig");
const fplan = @import("frontend_plan.zig");
const control = @import("control.zig");
const request = @import("request.zig");
const config = @import("config.zig");
const tokens = @import("tokens.zig");
const tokens_plan = @import("tokens_plan.zig");
const barbet_plan = @import("barbet_plan.zig");
const pkuseg = @import("pkuseg.zig");
const mandarin = @import("mandarin.zig");
const english = @import("english.zig");
const taiwanese = @import("taiwanese.zig");
const g2p_zh = @import("g2p_zh.zig");
const heads = @import("heads.zig");
const barbet = @import("barbet.zig");
const voice = @import("voice.zig");
const campplus = @import("campplus.zig");
const engine = @import("engine.zig");
const testing = std.testing;

const Allocator = std.mem.Allocator;
const Phones = mandarin.Phones;
const Prons = mandarin.Prons;
const Graph = ops.Graph;
const Weights = ops.Weights;

pub const Error = error{
    OutOfMemory,
    MlxError,
    BadUtf8,
    BadShape,
    MissingTensor,
    /// The markup, or a forced reading, is outside what the reference reads (`control.Diag` says why).
    Refused,
    /// The front end cannot read this text (the reference's `Unsupported` / serve-path `ValueError`).
    Unsupported,
    /// A `[台語]` text whose pack has no Tâi-lô rows: the reference's unit path (`engine.py:1031-1037`) is not
    /// ported, and no fallback is taken.
    NoTaiwaneseRows,
    /// A `[台語]` sentence the pack's translation table does not hold (`Engine.tw_text` would ask `ZH2TW_URL`).
    NoTranslation,
    /// The front end's answer does not fit the prompt (`engine.py:688-696`'s assertions).
    BadTokens,
    /// A phone outside both vocabularies (`engine.py:718`'s `sequence` would raise).
    UnknownUnit,
};

/// What a request runs on: the loaded tables and weights, then the switches the pack states.
pub const Deps = struct {
    tok: *const tokens.kit_tokenizer.Tokenizer,
    segmenter: *const pkuseg.Segmenter,
    mandarin: *const mandarin.Frontend,
    english: ?*const english.Lexicon = null,
    taiwanese: ?*const taiwanese.Frontend = null,
    g2p: ?*const g2p_zh.Table = null,
    heads: ?*const Weights = null,
    barbet: ?*const barbet.Barbet = null,
    renderer: *const plan.Vocab,
    timing: *const plan.Vocab,
    vowels: []const []const u8,
    /// `self.english`: the checkpoint has the English rows (`engine.py:189`).
    english_trained: bool,
    /// `self.split_words`: the G2P reader is loaded (`engine.py:229,239`).
    split_words: bool,
    /// Both vocabularies carry `nan_u321` (`engine.py:218`).
    tl_ok: bool,
    /// The pack carries the number head (`engine.py:419-424`).
    number_head: bool,
    /// The pack carries the letter-to-phone model.
    g2p_head: bool,
};

pub const Result = struct {
    arena: std.heap.ArenaAllocator,
    chunks: []const plan.Chunk,
    /// The description the prompts use: a `[台語]` description's accent words rewritten to the training wording.
    description: ?[]const u8,
    /// The place a `[台語]` description names (`engine.py:1023`).
    place: ?[]const u8,

    /// `_layout`'s segments (`engine.py:981-987`), indexed by `Chunk.seg`.
    segments: []const plan.Segment = &.{},

    pub fn deinit(self: *Result) void {
        self.arena.deinit();
    }
};

// ── the request ──

/// One request's text to the engine's chunks (`engine.py:947-1006`, `_prepare`'s first half).
///
/// Nothing below frees into the request's arena. A chunk keeps slices of what its steps built: its text is the
/// layout's, its units name the front ends' phones, its prompt ids are a tokenizer's output, and the Taiwanese
/// front end's description goes to the prompt. `Allocator.free` writes `undefined` over a slice before the
/// arena sees it, so one of those frees would corrupt the chunk; `Result.deinit` releases the whole arena.
pub fn planRequest(g: *Graph, deps: Deps, body: request.Body) Error!Result {
    var arena = std.heap.ArenaAllocator.init(g.a);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var text = body.text;
    var tag: ?[]const u8 = null;
    if (fplan.tagEnd(text)) |end| {
        if (!deps.tl_ok) {
            kit.log.err("[tts_bluemagpie_v2] frontend: '[台語]' needs the Tâi-lô rows; this pack has none (engine.py:1031-1037 is not ported)", .{});
            return error.NoTaiwaneseRows;
        }
        const tw = deps.taiwanese orelse {
            kit.log.err("[tts_bluemagpie_v2] frontend: the pack has no Taiwanese tables", .{});
            return error.NoTaiwaneseRows;
        };
        tag = fplan.NAN_TAG;
        text = tw.translate(aa, text[end..]) catch |err| switch (err) {
            error.NoTranslation => {
                kit.log.err("[tts_bluemagpie_v2] frontend: a sentence of the [台語] text has no translation in the pack (Engine.tw_text would ask ZH2TW_URL)", .{});
                return error.NoTranslation;
            },
            error.OutOfMemory => return error.OutOfMemory,
            error.BadUtf8 => return error.BadUtf8,
            else => {
                kit.log.err("[tts_bluemagpie_v2] frontend: the Taiwanese translation table: {s}", .{@errorName(err)});
                return error.Unsupported;
            },
        };
    } else if (fplan.tlMark(text) and !deps.tl_ok) {
        kit.log.err("[tts_bluemagpie_v2] frontend: Tâi-lô stretches need the Tâi-lô rows; this pack has none", .{});
        return error.NoTaiwaneseRows;
    }

    // ── the markup (`engine.py:950-954`) ──
    var diag: control.Diag = .{};
    var num = NumberHook{ .g = g, .deps = deps };
    var split = SplitHook{ .deps = deps };
    const pre: ?control.Hook = if (deps.number_head and deps.heads != null and deps.barbet != null)
        .{ .ctx = &num, .apply = NumberHook.apply }
    else
        null;
    const rewrite: ?control.Hook = if (deps.split_words and deps.english != null and deps.g2p_head)
        .{ .ctx = &split, .apply = SplitHook.apply }
    else
        null;
    const parsed = control.parse(aa, text, .{ .latin = deps.english_trained, .pre = pre, .rewrite = rewrite, .diag = &diag }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadUtf8 => return error.BadUtf8,
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: markup: {s}", .{diag.message});
            return error.Refused;
        },
    };

    const lay = fplan.layout(aa, parsed.text, parsed.spans, parsed.pauses, parsed.anchors, body.max_chars, body.duration) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadUtf8 => return error.BadUtf8,
        error.NoSpeakableText => {
            kit.log.err("[tts_bluemagpie_v2] frontend: the markup leaves nothing to speak", .{});
            return error.Refused;
        },
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: the layout: {s}", .{@errorName(err)});
            return error.Unsupported;
        },
    };

    const chunks = try aa.alloc(plan.Chunk, lay.chunks.len);
    var description = body.description;
    var place: ?[]const u8 = null;
    for (lay.chunks, 0..) |c, k| {
        chunks[k] = try prepareChunk(g, aa, deps, c, tag, body.description, &description, &place);
        const sg = lay.segments[c.seg];
        chunks[k].window = sg.window;
        chunks[k].fill = sg.fill;
    }
    const segments = try aa.alloc(plan.Segment, lay.segments.len);
    for (lay.segments, 0..) |sg, j| segments[j] = .{ .start = sg.start, .window = sg.window, .fill = sg.fill };
    return .{ .arena = arena, .chunks = chunks, .segments = segments, .description = description, .place = place };
}

// ── one chunk's front-end pass (`engine.py:663-761`) ──

fn prepareChunk(
    g: *Graph,
    aa: Allocator,
    deps: Deps,
    c: fplan.Chunk,
    tag: ?[]const u8,
    description: ?[]const u8,
    description_out: *?[]const u8,
    place_out: *?[]const u8,
) Error!plan.Chunk {
    const text = c.text;
    const offs = fplan.Offsets.build(aa, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadUtf8,
    };

    var overrides: std.ArrayList(mandarin.Override) = .empty;
    var tl_spans: std.ArrayList(taiwanese.Span) = .empty;
    var keep: std.ArrayList(control.Range) = .empty;
    for (c.spans) |sp| {
        if (sp.pron) |syl| try overrides.append(aa, .{ .span = .{ sp.a, sp.b }, .syllables = syl });
        if (sp.tl) |tl| {
            try tl_spans.append(aa, .{ .a = sp.a, .b = sp.b, .tl = tl });
            try keep.append(aa, .{ .a = offs.cpAt(sp.a) orelse offs.count(), .b = offs.cpAt(sp.b) orelse offs.count() });
        }
    }

    var words: []fplan.Word = &.{};
    var lm_text: []const u8 = text;
    var tsh: usize = 0;
    // The transcript prompt's ids and the words' tokens against them (`frontend.py:157-164`).
    var plain_ids: []const u32 = &.{};
    var word_tokens: []u32 = &.{};
    var prefix_token: u32 = 0;
    // #8: a `[台語]` description that names a place is rewritten before the prompt (`engine.py:1023-1027`).
    var prompt_description = description;

    if (tag != null) {
        // The phone path (`engine.py:561-587`): Tâi-Lô syllables from the Taiwanese front end.
        const tw = deps.taiwanese.?;
        var boundary: std.ArrayList(taiwanese.Word) = .empty;
        {
            // Word boundaries come from the Mandarin front end (`engine.py:569-572`); a failure lets the Taiwanese
            // front end decide alone.
            const fe = runMandarin(g, aa, deps, text, &.{}) catch null;
            // `mandarin.Unit.span` and `taiwanese.Word` are both byte offsets (`mandarin.zig:219`,
            // `engine.py:569-572`); converting to code points here made every `[台語]` text `BadSpan`.
            if (fe) |f| for (f.units) |u| {
                try boundary.append(aa, .{ .a = u.span[0], .b = u.span[1] });
            };
        }
        const tw_res = tw.run(aa, text, tl_spans.items, boundary.items, description) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoReading => {
                kit.log.err("[tts_bluemagpie_v2] frontend: no Taiwanese reading for {s}", .{text[0..@min(text.len, 60)]});
                return error.Unsupported;
            },
            else => {
                kit.log.err("[tts_bluemagpie_v2] frontend: the Taiwanese front end: {s}", .{@errorName(err)});
                return error.Unsupported;
            },
        };
        place_out.* = tw_res.place;
        if (tw_res.place != null) {
            description_out.* = tw_res.description;
            prompt_description = tw_res.description;
        }

        const bytes = barbet_plan.renderPrompt(aa, null, text) catch return error.Unsupported;
        const enc = tokens.encode(aa, deps.tok, bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidUtf8 => return error.BadUtf8,
            else => {
                kit.log.err("[tts_bluemagpie_v2] frontend: the prompt does not tokenize ({s})", .{@errorName(err)});
                return error.Unsupported;
            },
        };
        const lm_off = tokens_plan.lmOffset(bytes, text) catch {
            kit.log.err("[tts_bluemagpie_v2] frontend: the prompt does not hold the text exactly once", .{});
            return error.BadTokens;
        };
        var list: std.ArrayList(fplan.Word) = .empty;
        for (tw_res.groups, tw_res.rows, 0..) |grp, rows, gi| {
            _ = gi;
            const a_cp = offs.cpAt(grp.a) orelse return error.BadTokens;
            const b_cp = offs.cpAt(grp.b) orelse return error.BadTokens;
            if (b_cp - a_cp == grp.syl.len) {
                for (rows, 0..) |per, j| {
                    var syms: std.ArrayList([]const u8) = .empty;
                    for (per) |row| try syms.append(aa, try rowName(aa, row));
                    try list.append(aa, .{
                        .span = .{ a_cp + j, a_cp + j + 1 },
                        .phones = try syms.toOwnedSlice(aa),
                        .lang = "nan",
                        .token = tokenAt(enc, lm_off, a_cp + j) orelse {
                            kit.log.err("[tts_bluemagpie_v2] frontend: no prompt token covers character {d}", .{a_cp + j});
                            return error.BadTokens;
                        },
                    });
                }
            } else {
                var syms: std.ArrayList([]const u8) = .empty;
                for (rows) |per| for (per) |row| try syms.append(aa, try rowName(aa, row));
                try list.append(aa, .{
                    .span = .{ a_cp, b_cp },
                    .phones = try syms.toOwnedSlice(aa),
                    .lang = "nan",
                    .token = tokenAt(enc, lm_off, a_cp) orelse return error.BadTokens,
                });
            }
        }
        if (list.items.len == 0) return error.Unsupported;
        words = try list.toOwnedSlice(aa);
        plain_ids = enc.ids;
        word_tokens = try aa.alloc(u32, words.len);
        for (words, 0..) |w, i| word_tokens[i] = w.token;
        prefix_token = (tokens_plan.bind(aa, .{ .ids = enc.ids, .offsets = enc.offsets }, lm_off, &.{}) catch return error.BadTokens).prefix_token;
    } else {
        // ── the ordinary front end, or its Tâi-Lô splice (`engine.py:678-685`) ──
        var base: mandarin.Result = undefined;
        if (tl_spans.items.len != 0) {
            base = try spliceFrontEnd(g, aa, deps, text, offs, keep.items, tl_spans.items, overrides.items);
        } else {
            const zh = control.zhText(aa, text, keep.items) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.BadUtf8,
            };
            base = try runMandarin(g, aa, deps, zh, overrides.items);
        }
        lm_text = base.lm_text;

        // The words as the front end answered them, their spans in code points of the text it was given.
        var list: std.ArrayList(fplan.Word) = .empty;
        var spans: std.ArrayList(tokens_plan.Span) = .empty;
        for (base.units) |u| {
            const a = offs.cpAt(u.span[0]) orelse {
                kit.log.err("[tts_bluemagpie_v2] frontend: unit start {d} is not a boundary", .{u.span[0]});
                return error.BadTokens;
            };
            const b = offs.cpAt(u.span[1]) orelse {
                kit.log.err("[tts_bluemagpie_v2] frontend: unit end {d} is not a boundary", .{u.span[1]});
                return error.BadTokens;
            };
            var syms: std.ArrayList([]const u8) = .empty;
            for (u.phones) |p| try syms.append(aa, p);
            try list.append(aa, .{ .span = .{ a, b }, .phones = try syms.toOwnedSlice(aa), .lang = u.lang, .token = 0 });
            try spans.append(aa, .{ .start = a, .end = b });
        }
        const bound = bindWords(aa, deps, lm_text, spans.items) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                kit.log.err("[tts_bluemagpie_v2] frontend: the prompt does not bind the front end's words ({s})", .{@errorName(err)});
                return error.BadTokens;
            },
        };
        plain_ids = try aa.dupe(u32, bound.ids);
        word_tokens = try aa.dupe(u32, bound.binding.tokens);
        prefix_token = bound.binding.prefix_token;
        for (list.items, word_tokens) |*w, t| w.token = t;

        if (tl_spans.items.len != 0) {
            const spliced = try splice(g, aa, deps, text, offs, list.items, tl_spans.items);
            words = spliced.words;
            // The splice keeps the front end's words outside the stretches; their tokens were bound above.
            for (words) |*w| {
                if (w.token == 0 and w.span[0] < w.span[1]) w.token = tokenOfWords(list.items, w.span[0]);
            }
        } else words = try list.toOwnedSlice(aa);
    }

    // ── the prompt (`engine.py:687-699`) ──
    var tagged: []const u8 = lm_text;
    if (tag) |t| {
        tagged = try std.mem.concat(aa, u8, &.{ t, lm_text });
        const it = tokens.prompt(aa, deps.tok, null, tagged) catch return error.Unsupported;
        if (it.ids.len < plain_ids.len) return error.BadTokens;
        tsh = it.ids.len - plain_ids.len;
        // `assert it[first + tsh:] == iu[first:]` (`engine.py:691-692`): the tag only shifts the tokens.
        const first = firstToken(word_tokens);
        if (!std.mem.eql(u32, it.ids[first + tsh ..], plain_ids[first..])) {
            kit.log.err("[tts_bluemagpie_v2] frontend: the [台語] tag changes the tokens of the text", .{});
            return error.BadTokens;
        }
    }
    var prompt_ids: []const u32 = undefined;
    var shift: u32 = 0;
    if (prompt_description) |desc| {
        const enc = tokens.prompt(aa, deps.tok, desc, tagged) catch return error.Unsupported;
        prompt_ids = enc.ids;
        const base_len = plain_ids.len + tsh;
        if (enc.ids.len < base_len) return error.BadTokens;
        shift = @intCast(enc.ids.len - base_len);
    } else if (tag != null) {
        const enc = tokens.prompt(aa, deps.tok, null, tagged) catch return error.Unsupported;
        prompt_ids = enc.ids;
    } else prompt_ids = plain_ids;
    const shift_tok: u32 = shift + @as(u32, @intCast(tsh));

    // ── the English stress pass (`engine.py:705-711`) ──
    try stressEnglish(aa, deps, text, @constCast(words));

    // ── units (`engine.py:702-718`) ──
    const assembly = fplan.assemble(aa, text, words, deps.vowels, deps.renderer, deps.timing) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnknownUnit => {
            kit.log.err("[tts_bluemagpie_v2] frontend: a phone of the chunk is in neither vocabulary", .{});
            return error.UnknownUnit;
        },
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: the unit stream: {s}", .{@errorName(err)});
            return error.BadTokens;
        },
    };
    for (assembly.units) |*u| u.token += shift_tok;

    // ── the markup in the engine's byte offsets (`engine.py:744-751`) ──
    var spans_out: std.ArrayList(plan.Span) = .empty;
    for (c.spans) |sp| {
        if (sp.dur == null and sp.rate == null and sp.emph == 0) continue;
        try spans_out.append(aa, .{
            .a = @intCast(sp.a),
            .b = @intCast(sp.b),
            .dur = if (sp.dur) |d| @floatCast(d) else null,
            .rate = if (sp.rate) |r| @floatCast(r) else null,
            .emph = sp.emph,
        });
    }
    var pauses_out: std.ArrayList(plan.Pause) = .empty;
    for (c.pauses) |q| try pauses_out.append(aa, .{ .pos = @intCast(q.pos), .seconds = q.seconds });

    return .{
        .text = text,
        .phone_tw = tag != null,
        .prompt_ids = prompt_ids,
        .shift = shift,
        .prefix_token = prefix_token + shift,
        .units = assembly.units,
        .spans = try spans_out.toOwnedSlice(aa),
        .pauses = try pauses_out.toOwnedSlice(aa),
        .lead = c.lead,
        .start = c.start,
        .first = c.first,
        .seg = c.seg,
    };
}

fn rowName(aa: Allocator, row: u16) ![]const u8 {
    var buf: [8]u8 = undefined;
    return aa.dupe(u8, taiwanese.rowId(row, &buf));
}

fn firstToken(tokens_of_words: []const u32) usize {
    var first: u32 = std.math.maxInt(u32);
    for (tokens_of_words) |t| first = @min(first, t);
    return first;
}

fn tokenOfWords(words: []const fplan.Word, cp: usize) u32 {
    for (words) |w| if (w.span[0] <= cp and cp < w.span[1]) return w.token;
    return words[0].token;
}

fn tokenAt(enc: tokens.Encoded, lm_offset: usize, cp: usize) ?u32 {
    const pos = lm_offset + cp;
    // the reference's phone front end takes the first token containing the character (`engine.py:573`)
    for (enc.offsets, 0..) |o, i| if (o.start <= pos and pos < o.end) return @intCast(i);
    return null;
}

const Bound = struct {
    ids: []u32,
    binding: tokens_plan.Binding,
};

fn bindWords(aa: Allocator, deps: Deps, lm_text: []const u8, spans: []const tokens_plan.Span) !Bound {
    const bytes = barbet_plan.renderPrompt(aa, null, lm_text) catch return error.Unsupported;
    const enc = tokens.encode(aa, deps.tok, bytes) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.Unsupported,
    };
    const lm = tokens_plan.lmOffset(bytes, lm_text) catch return error.BadTokens;
    const binding = tokens_plan.bind(aa, .{ .ids = enc.ids, .offsets = enc.offsets }, lm, spans) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return err,
    };
    return .{ .ids = enc.ids, .binding = binding };
}

// ── the Mandarin front end's ports ──

const PortCtx = struct {
    segmenter: *const pkuseg.Segmenter,
    english: ?*const english.Lexicon,
};

pub const Mandarin = struct {
    frontend: mandarin.Frontend,
    ctx: *const PortCtx,

    pub fn deinit(self: *Mandarin, a: Allocator) void {
        self.frontend.deinit();
        a.destroy(@constCast(self.ctx));
    }
};

/// The Mandarin front end's load, with its English and segmenter ports installed: the ports live here, beside the
/// callbacks, and the caller keeps `segmenter` and `lexicon` at stable addresses for the front end's lifetime.
pub fn loadMandarin(a: Allocator, dir: []const u8, segmenter: *const pkuseg.Segmenter, lexicon: ?*const english.Lexicon, simplify: mandarin.Simplify, diag: ?*mandarin.Diag) mandarin.Error!Mandarin {
    const ctx = try a.create(PortCtx);
    ctx.* = .{ .segmenter = segmenter, .english = lexicon };
    errdefer a.destroy(ctx);
    const fe = try mandarin.load(a, dir, .{
        .simplify = simplify,
        .english = .{ .port = .{ .ctx = ctx, .phones = englishPhones, .spell = englishSpell } },
    }, diag);
    return .{ .frontend = fe, .ctx = ctx };
}

/// `english.Lexicon.phones` for the front end (`frontend_cs.py:29-37`), in the ARPAbet spelling `mandarin.zig`
/// prefixes with `en_` (`english.zig:1072-1090`).
fn englishPhones(ctx: ?*anyopaque, a: Allocator, word: []const u8) mandarin.Error!?mandarin.Pron {
    const c: *PortCtx = @ptrCast(@alignCast(ctx.?));
    const lex = c.english orelse return null;
    const r = lex.lookup(a, word) catch return error.OutOfMemory;
    defer r.deinit(a);
    if (r.how == .unknown or r.phones.len == 0) return null;
    const phones = a.alloc([]const u8, r.phones.len) catch return error.OutOfMemory;
    for (r.phones, phones) |p, *dst| dst.* = a.dupe(u8, english.base[p.code]) catch return error.OutOfMemory;
    return .{ .phones = phones, .how = @tagName(r.how) };
}

/// `Lexicon.spell` for a word the lexicon cannot read (`frontend_cs.py:31-33`, `spell_unknown=True`).
fn englishSpell(ctx: ?*anyopaque, a: Allocator, word: []const u8) mandarin.Error![]const []const u8 {
    const c: *PortCtx = @ptrCast(@alignCast(ctx.?));
    const lex = c.english orelse return &.{};
    const phones = lex.spelling(a, word) catch return error.OutOfMemory;
    defer a.free(phones);
    const out = a.alloc([]const u8, phones.len) catch return error.OutOfMemory;
    for (phones, out) |p, *dst| dst.* = a.dupe(u8, english.base[p.code]) catch return error.OutOfMemory;
    return out;
}

/// `frontend.py:127-136`'s `self.words(segment, offset)`: the caller's segmenter over one stretch, as tokens with
/// the byte span each covers in it (`mfa_frontend.prepare`'s `ordinary`).
fn portTokens(ctx: ?*anyopaque, a: Allocator, stretch: []const u8) mandarin.Error![]const mandarin.Token {
    const c: *PortCtx = @ptrCast(@alignCast(ctx.?));
    var units: std.ArrayList(pkuseg.Unit) = .empty;
    defer units.deinit(a);
    var skipped: std.ArrayList([]const u8) = .empty;
    defer skipped.deinit(a);
    c.segmenter.units(a, stretch, &units, &skipped) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidUtf8 => return error.BadUtf8,
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: the segmenter: {s}", .{@errorName(err)});
            return error.Refused;
        },
    };
    const out = a.alloc(mandarin.Token, units.items.len) catch return error.OutOfMemory;
    for (units.items, out) |u, *t| t.* = .{ .text = u.text, .span = .{ u.begin, u.end } };
    return out;
}

/// `MandarinFrontend.generated` (`mfa_frontend.py:179-190`) through the pack's G2P tables.
fn g2pWords(ctx: *anyopaque, arena: Allocator, msg: Allocator, word: []const u8, diag: *mandarin.Diag) mandarin.Error!Prons {
    const t: *const g2p_zh.Table = @ptrCast(@alignCast(ctx));
    var list: std.ArrayList(g2p_zh.Pron) = .empty;
    defer list.deinit(arena);
    g2p_zh.word(t, arena, word, &list) catch |err| {
        diag.code = .cannot_read_pronunciation;
        diag.message = std.fmt.allocPrint(msg, "cannot read the word {s} ({s})", .{ word, @errorName(err) }) catch &.{};
        return error.Refused;
    };
    const out = arena.alloc(Phones, list.items.len) catch return error.OutOfMemory;
    for (list.items, out) |p, *dst| dst.* = p.phones;
    return out;
}

/// `frontend.py:90-96`'s `rewriter`: the accented tone-1 syllable `numberedToAccented` builds, read as phones.
/// `g2p_zh` writes the tone on the nucleus itself; the caller strips every tone mark (`stripPhone`).
fn g2pRewrite(ctx: *anyopaque, arena: Allocator, msg: Allocator, accented: []const u8, diag: *mandarin.Diag) mandarin.Error!?Prons {
    const t: *const g2p_zh.Table = @ptrCast(@alignCast(ctx));
    const toneless = deaccent(arena, accented) catch |err| {
        diag.code = .cannot_read_pronunciation;
        diag.message = std.fmt.allocPrint(msg, "cannot read the pronunciation {s} ({s})", .{ accented, @errorName(err) }) catch &.{};
        return error.Refused;
    };
    var phones: std.ArrayList([]const u8) = .empty;
    defer phones.deinit(arena);
    g2p_zh.syllable(t, arena, toneless, 1, &phones) catch |err| {
        diag.code = .cannot_read_pronunciation;
        diag.message = std.fmt.allocPrint(msg, "cannot read the pronunciation {s} ({s})", .{ accented, @errorName(err) }) catch &.{};
        return error.Refused;
    };
    const out = arena.alloc(Phones, 1) catch return error.OutOfMemory;
    out[0] = arena.dupe([]const u8, phones.items) catch return error.OutOfMemory;
    return out;
}

const accent_base = [_][2][]const u8{
    .{ "ā", "a" },
    .{ "á", "a" },
    .{ "ǎ", "a" },
    .{ "à", "a" },
    .{ "ē", "e" },
    .{ "é", "e" },
    .{ "ě", "e" },
    .{ "è", "e" },
    .{ "ī", "i" },
    .{ "í", "i" },
    .{ "ǐ", "i" },
    .{ "ì", "i" },
    .{ "ō", "o" },
    .{ "ó", "o" },
    .{ "ǒ", "o" },
    .{ "ò", "o" },
    .{ "ū", "u" },
    .{ "ú", "u" },
    .{ "ǔ", "u" },
    .{ "ù", "u" },
    .{ "ǖ", "ü" },
    .{ "ǘ", "ü" },
    .{ "ǚ", "ü" },
    .{ "ǜ", "ü" },
};

fn deaccent(a: Allocator, s: []const u8) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < s.len) {
        var hit: ?[]const u8 = null;
        for (accent_base) |pair| {
            if (std.mem.startsWith(u8, s[i..], pair[0])) {
                hit = pair[1];
                i += pair[0].len;
                break;
            }
        }
        if (hit) |b| {
            try out.appendSlice(a, b);
            continue;
        }
        try out.append(a, s[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

fn runMandarin(g: *Graph, aa: Allocator, deps: Deps, text: []const u8, overrides: []const mandarin.Override) Error!mandarin.Result {
    _ = g;
    var ctx = PortCtx{ .segmenter = deps.segmenter, .english = deps.english };
    const req = mandarin.Request{
        .text = text,
        .segment = .{ .port = .{ .ctx = &ctx, .tokens = portTokens } },
        .g2p = if (deps.g2p) |t|
            .{ .port = .{ .ctx = @ptrCast(@constCast(t)), .words = g2pWords, .rewrite = g2pRewrite } }
        else
            .{ .record = .{} },
        .overrides = overrides,
    };
    var diag: mandarin.Diag = .{};
    return mandarin.call(deps.mandarin, aa, req, &diag) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.BadUtf8 => error.BadUtf8,
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: {s} ({s})", .{ diag.message, @errorName(err) });
            return error.Unsupported;
        },
    };
}

// ── the Tâi-lô splice (`engine.py:609-640`) ──

fn spliceFrontEnd(
    g: *Graph,
    aa: Allocator,
    deps: Deps,
    text: []const u8,
    offs: fplan.Offsets,
    keep: []const control.Range,
    tls: []const taiwanese.Span,
    overrides: []const mandarin.Override,
) Error!mandarin.Result {
    const zh = control.zhText(aa, text, keep) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadUtf8,
    };
    return runMandarin(g, aa, deps, zh, overrides) catch |first| {
        if (first != error.Unsupported) return first;
        // The front end cannot read the Taiwanese characters: the stretch is shown to it as 的, same length
        // (`engine.py:618-622`), and that is also what the prompt says.
        const safe = try safeText(aa, text, offs, tls);
        const zsafe = control.zhText(aa, safe, keep) catch return error.BadUtf8;
        return runMandarin(g, aa, deps, zsafe, overrides);
    };
}

fn safeText(aa: Allocator, text: []const u8, offs: fplan.Offsets, tls: []const taiwanese.Span) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadUtf8;
        const cp = std.unicode.utf8Decode(text[i..][0..n]) catch return error.BadUtf8;
        var in_tl = false;
        for (tls) |sp| if (i >= sp.a and i < sp.b) {
            in_tl = true;
        };
        if (in_tl and !isPunctOrSpace(cp)) try out.appendSlice(aa, "的") else try out.appendSlice(aa, text[i..][0..n]);
        i += n;
    }
    _ = offs;
    return out.toOwnedSlice(aa);
}

fn isPunctOrSpace(cp: u21) bool {
    return switch (cp) {
        '，', '、', ',', ':', '：', '；', ';', '。', '！', '？', '!', '?', ' ', '\t', '\n', '\r' => true,
        else => false,
    };
}

const Spliced = struct {
    words: []fplan.Word,
};

/// The final word list of a spliced chunk: the front end's words outside the Tâi-lô stretches, and the groups the
/// Taiwanese front end gives each stretch, with its Tâi-lô phones and the token of the word it replaced.
///
/// The front end decides the sandhi link inside the stretch (`engine.py:523-643`): a hyphenated reading says it
/// itself (`tl_links`), a plain one takes the word list's links over the stretch's Han characters, and the group is
/// one word per character when the syllables and the characters count the same, one word for the stretch otherwise
/// (`tl_links`, `symbols_of(x, l)` at `:634-637`). Running it over the whole chunk keeps every byte span in the
/// chunk's own offsets; the plain groups it also returns stay the Mandarin front end's words and are dropped here.
fn splice(
    g: *Graph,
    aa: Allocator,
    deps: Deps,
    text: []const u8,
    offs: fplan.Offsets,
    base: []const fplan.Word,
    tls: []const taiwanese.Span,
) Error!Spliced {
    _ = g;
    const tw = deps.taiwanese orelse return error.NoTaiwaneseRows;
    const res = tw.run(aa, text, tls, &.{}, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NoReading => {
            for (tls) |sp| kit.log.err("[tts_bluemagpie_v2] frontend: not Tâi-Lô syllables: {s}", .{sp.tl});
            return error.Unsupported;
        },
        else => {
            kit.log.err("[tts_bluemagpie_v2] frontend: the Tâi-Lô splice: {s}", .{@errorName(err)});
            return error.Unsupported;
        },
    };
    var out: std.ArrayList(fplan.Word) = .empty;
    var emitted: usize = 0;
    for (base) |w| {
        const inside = blk: {
            for (tls, 0..) |sp, j| {
                const a = offs.cpAt(sp.a) orelse continue;
                const b = offs.cpAt(sp.b) orelse continue;
                if (w.span[0] < b and w.span[1] > a) break :blk j;
            }
            break :blk null;
        };
        if (inside == null) {
            try out.append(aa, w);
            continue;
        }
        // The front end's groups of that stretch, once, at the first base word inside it.
        if (emitted > 0) continue;
        emitted = 1;
        const sp = tls[inside.?];
        for (res.groups, res.rows) |grp, rows| {
            if (grp.a < sp.a or grp.b > sp.b) continue;
            const ca = offs.cpAt(grp.a) orelse {
                kit.log.err("[tts_bluemagpie_v2] frontend: splice: the group start {d} is not a boundary", .{grp.a});
                return error.BadTokens;
            };
            const cb = offs.cpAt(grp.b) orelse {
                kit.log.err("[tts_bluemagpie_v2] frontend: splice: the group end {d} is not a boundary", .{grp.b});
                return error.BadTokens;
            };
            if (grp.syl.len == 1) {
                for (rows, 0..) |row, ri| {
                    var syms: std.ArrayList([]const u8) = .empty;
                    for (row) |part| try syms.append(aa, try rowName(aa, part));
                    const at_cp = ca + ri;
                    try out.append(aa, .{
                        .span = .{ at_cp, at_cp + 1 },
                        .phones = try syms.toOwnedSlice(aa),
                        .lang = "nan",
                        .token = tokenIn(base, at_cp),
                    });
                }
            } else {
                var syms: std.ArrayList([]const u8) = .empty;
                for (rows) |row| for (row) |part| try syms.append(aa, try rowName(aa, part));
                try out.append(aa, .{
                    .span = .{ ca, cb },
                    .phones = try syms.toOwnedSlice(aa),
                    .lang = "nan",
                    .token = tokenIn(base, ca),
                });
            }
        }
    }
    return .{ .words = try out.toOwnedSlice(aa) };
}

fn tokenIn(words: []const fplan.Word, cp: usize) u32 {
    for (words) |w| if (w.span[0] <= cp and cp < w.span[1]) return w.token;
    return words[0].token;
}

fn spokenCps(aa: Allocator, text: []const u8, offs: fplan.Offsets, a: usize, b: usize) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    var i = a;
    while (i < b) : (i += 1) {
        const cp = std.unicode.utf8Decode(text[offs.byteAt(i)..offs.byteAt(i + 1)]) catch continue;
        if (fplan.spoken(cp)) try out.append(aa, i);
    }
    return out.toOwnedSlice(aa);
}

// ── the number reader (`reading/num_reader.py:70-127`) ──

const NumberHook = struct {
    g: *Graph,
    deps: Deps,

    fn apply(ctx: ?*anyopaque, a: Allocator, text: []const u8) control.Error![]u8 {
        const self: *NumberHook = @ptrCast(@alignCast(ctx.?));
        return self.run(a, text) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => {
                kit.log.err("[tts_bluemagpie_v2] frontend: the number reader: {s}", .{@errorName(err)});
                return error.Refused;
            },
        };
    }

    fn run(self: *NumberHook, a: Allocator, text: []const u8) Error![]u8 {
        // `if not re.search(r'\d', text): return text` (`num_reader.py:110-111`).
        if (!hasDigit(text)) return a.dupe(u8, text);
        const ruled = control.rules(a, text) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.BadUtf8,
        };
        defer a.free(ruled);
        var out: std.ArrayList(u8) = .empty;
        var sents = fplan.Sentences{ .text = ruled };
        while (sents.next()) |sentence| {
            const runs = fplan.ints(a, sentence) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.Unsupported,
            };
            defer a.free(runs);
            var chosen: []bool = &.{};
            defer if (chosen.len != 0) a.free(chosen);
            if (runs.len != 0) chosen = try self.decide(a, sentence, runs);
            const one = fplan.rewriteSentence(a, sentence, chosen) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.Unsupported,
            };
            defer a.free(one);
            try out.appendSlice(a, one);
        }
        return out.toOwnedSlice(a);
    }

    /// `NumberReader.decide` (`num_reader.py:70-86`): the prompt's states at [last digit, +1, +2, prompt last],
    /// and the head's probability that the digit-by-digit class wins, above 0.5.
    fn decide(self: *NumberHook, a: Allocator, sentence: []const u8, runs: []const fplan.Int) Error![]bool {
        const store = self.deps.heads orelse return error.Unsupported;
        const bp = self.deps.barbet orelse return error.Unsupported;
        const bytes = barbet_plan.renderPrompt(a, null, sentence) catch return error.Unsupported;
        defer a.free(bytes);
        const enc = tokens.encode(a, self.deps.tok, bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.Unsupported,
        };
        defer a.free(enc.offsets);
        const lm = tokens_plan.lmOffset(bytes, sentence) catch return error.BadTokens;
        const n = enc.ids.len;

        var rows: std.ArrayList(i32) = .empty;
        defer rows.deinit(a);
        var digits: std.ArrayList(i32) = .empty;
        defer digits.deinit(a);
        for (runs) |r| {
            const pos = lm + cpIndexAt(sentence, r.end - 1);
            var t: usize = 0;
            for (enc.offsets, 0..) |o, i| if (o.start <= pos and pos < o.end) {
                t = i;
            };
            for ([_]usize{ t, @min(t + 1, n - 1), @min(t + 2, n - 1), n - 1 }) |row| try rows.append(a, @intCast(row));
            try digits.append(a, r.digits);
        }

        var sc = self.g.scope();
        defer sc.deinit();
        const hs = bp.forward(&sc, enc.ids[0..n]) catch |err| return mapMlx(err);
        const idx = try sc.fromSlice(i32, rows.items, &.{ @intCast(runs.len), 4 });
        const picked = try sc.take(hs, idx, 0);
        const states = try sc.reshape(picked, &.{ @intCast(runs.len), 4 * 1536 });
        const mean = ops.weight(store, "mean") catch |err| return mapMlx(err);
        const sd = ops.weight(store, "sd") catch |err| return mapMlx(err);
        const norm = heads.NumberReader.normalise(&sc, states, mean, sd) catch |err| return mapMlx(err);
        const darr = try sc.fromSlice(i32, digits.items, &.{@intCast(digits.items.len)});
        const logits = heads.NumberReader.forward(&sc, store, norm, darr) catch |err| return mapMlx(err);
        const host = ops.readF32(&sc, logits) catch |err| return mapMlx(err);
        defer a.free(host);
        const out = try a.alloc(bool, runs.len);
        for (runs, 0..) |_, i| {
            const l0 = host[i * 2];
            const l1 = host[i * 2 + 1];
            const m = @max(l0, l1);
            const p1 = @exp(l1 - m) / (@exp(l0 - m) + @exp(l1 - m));
            out[i] = p1 > 0.5;
        }
        return out;
    }
};

fn mapMlx(err: anyerror) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.MissingTensor, error.BadFixture => error.MissingTensor,
        error.BadShape => error.BadShape,
        else => error.MlxError,
    };
}

fn hasDigit(text: []const u8) bool {
    var it = (std.unicode.Utf8View.init(text) catch return false).iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp >= '0' and cp <= '9') return true;
        if (cp >= 0xFF10 and cp <= 0xFF19) return true;
    }
    return false;
}

fn cpIndexAt(s: []const u8, byte: usize) usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < byte and i < s.len) : (n += 1) i += std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
    return n;
}

// ── the English compound split (`engine.py:426-431`) ──

const SplitHook = struct {
    deps: Deps,

    fn apply(ctx: ?*anyopaque, a: Allocator, text: []const u8) control.Error![]u8 {
        const self: *SplitHook = @ptrCast(@alignCast(ctx.?));
        return self.run(a, text) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.Refused,
        };
    }

    fn run(self: *SplitHook, a: Allocator, text: []const u8) Error![]u8 {
        const lex = self.deps.english orelse return a.dupe(u8, text);
        var src = HeadSource{ .deps = self.deps };
        var out: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            if (!isLatin(text[i])) {
                try out.append(a, text[i]);
                i += 1;
                continue;
            }
            var j = i + 1;
            while (j < text.len and (isLatin(text[j]) or text[j] == '\'')) j += 1;
            const word = text[i..j];
            // `re.sub(r"[A-Za-z][A-Za-z']{5,}", sub, text)`.
            const k = if (word.len >= 6) lex.splitAtWith(word, .{ .ctx = @ptrCast(&src), .ask = HeadSource.ask }) catch null else null;
            if (k) |at| {
                try out.appendSlice(a, word[0..at]);
                try out.append(a, ' ');
                try out.appendSlice(a, word[at..]);
            } else try out.appendSlice(a, word);
            i = j;
        }
        return out.toOwnedSlice(a);
    }
};

fn isLatin(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or (b >= 'a' and b <= 'z');
}

/// `Reader.nbest` through the G2P head (`english_g2p.py:69-71`): `english.zig` calls `ask` only when its tables hold
/// nothing for the key, at most once per cascade.
const HeadSource = struct {
    deps: Deps,

    fn ask(ctx: *anyopaque, a: Allocator, key: []const u8) english.Error!english.Nbest {
        const self: *HeadSource = @ptrCast(@alignCast(ctx));
        const store = self.deps.heads orelse return &.{};
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var g = Graph.init(a, s);
        defer g.deinit();
        const alts = heads.nbest(&g, store, key, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return &.{},
        };
        defer heads.freeAlts(a, alts);
        const out = a.alloc([]const []const u8, alts.len) catch return error.OutOfMemory;
        for (alts, out) |alt, *dst| {
            const row = a.alloc([]const u8, alt.tokens.len) catch return error.OutOfMemory;
            for (alt.tokens, row) |t, *sym| {
                const idx: usize = @intCast(t);
                sym.* = if (idx < heads.PHONES.len) heads.PHONES[idx] else "AH";
            }
            dst.* = row;
        }
        return out;
    }
};

// ── the English stress pass (`engine.py:705-711`) ──

/// An English word's phones take the G2P reader's first candidate when the reader answered outside the lexicon
/// (`extra`, `g2p`, `voted`, `split`), else the stress lexicon's reading when its unstressed form is exactly the
/// front end's phones. The reference runs this per word before `syllabify`; a word the lexicon compares unequal to
/// keeps the front end's phones.
fn stressEnglish(aa: Allocator, deps: Deps, text: []const u8, words: []fplan.Word) Error!void {
    const lex = deps.english orelse return;
    var offs = fplan.Offsets.build(aa, text) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadUtf8,
    };
    defer offs.deinit();
    var src = HeadSource{ .deps = deps };
    const reader = deps.split_words and deps.g2p_head;
    for (words) |*w| {
        const lang = w.lang orelse continue;
        if (!std.mem.eql(u8, lang, "en")) continue;
        if (w.span[1] > offs.count()) continue;
        const word = text[offs.byteAt(w.span[0])..offs.byteAt(w.span[1])];
        if (reader) {
            if (lex.altsWith(aa, word, .{ .ctx = @ptrCast(&src), .ask = HeadSource.ask }) catch null) |alts| {
                defer alts.deinit(aa);
                switch (alts.how) {
                    .extra, .g2p, .voted, .split => if (alts.list.len != 0) {
                        w.phones = try prefixed(aa, alts.list[0]);
                        continue;
                    },
                    else => {},
                }
            }
        }
        const sp = (lex.stressed(aa, word) catch null) orelse continue;
        if (sp.len != w.phones.len) continue;
        var same = true;
        for (sp, w.phones) |x, p| {
            const bare = english.base[x.code];
            const unstressed = if (bare.len != 0 and bare[bare.len - 1] == '1') bare[0 .. bare.len - 1] else bare;
            if (p.len < 3 or !std.mem.eql(u8, unstressed, p[3..])) {
                same = false;
                break;
            }
        }
        if (same) w.phones = try prefixed(aa, sp);
    }
}

fn prefixed(aa: Allocator, phones: []const english.Phone) Error![]const []const u8 {
    const out = aa.alloc([]const u8, phones.len) catch return error.OutOfMemory;
    // `'en_' + x` keeps the `1` of a stressed phone (`engine.py:707`); the table's symbol is already prefixed.
    for (phones, out) |p, *dst| dst.* = aa.dupe(u8, p.symbol()) catch return error.OutOfMemory;
    return out;
}

// ── the anchor voice (`engine.py:444-448,977`) ──

/// The speaker encoder the engine's `anchor` voice calls: the Kaldi fbank of the rendered chunk (`voice.Fbank`,
/// mean-subtracted), then CAM++ to the L2-normalised 192-vector (`spk.py:15-30`).
pub const SpeakerCtx = struct {
    a: Allocator,
    stream: mlx.mlx_stream,
    fbank: voice.Fbank,
    cam: *const campplus.CamPlus,

    pub fn speaker(self: *SpeakerCtx) engine.Speaker {
        return .{ .ctx = self, .of = of };
    }

    fn of(ctx: ?*anyopaque, wav: []const f32) engine.Error![192]f32 {
        const self: *SpeakerCtx = @ptrCast(@alignCast(ctx.?));
        var g = Graph.init(self.a, self.stream);
        defer g.deinit();
        var sc = g.scope();
        defer sc.deinit();
        const x = sc.fromSlice(f32, wav, &.{@intCast(wav.len)}) catch return error.OutOfMemory;
        const fb = self.fbank.forward(&sc, x) catch return error.BadShape;
        const sh = mlx.getShape(fb);
        const f3 = sc.reshape(fb, &.{ 1, sh[0], sh[1] }) catch return error.BadShape;
        const e = self.cam.forward(&sc, f3) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.MlxError,
        };
        const host = ops.readF32(&sc, e) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.MlxError,
        };
        defer g.a.free(host);
        if (host.len != 192) return error.BadShape;
        var out: [192]f32 = undefined;
        @memcpy(&out, host[0..192]);
        return out;
    }
};

// ── the pack a live test serves from ──

/// One file of the pack, read whole into `aa`.
fn packFile(aa: Allocator, io: std.Io, path: []const u8) ![]u8 {
    const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(aa, .limited(64 << 20));
}

fn packPath(aa: Allocator, pack: []const u8, rel: []const u8) ![]const u8 {
    return std.fmt.allocPrint(aa, "{s}/{s}", .{ pack, rel });
}

/// The serve configuration a live test builds from the real pack, in one arena: `plugin.zig`'s load of the config,
/// the pack's own `vocab.json` and simplified-Chinese table, the six front ends and the vowel set (`:436-509`).
/// The segmenter and the lexicon are heap cells because the Mandarin front end's ports keep their addresses
/// (`loadMandarin`); the arena's `deinit` is the whole teardown.
const Serve = struct {
    cfg: config.Config,
    vocab: config.Vocabs,
    simplify: config.Simplify,
    tok: tokens.kit_tokenizer.Tokenizer,
    segmenter: *pkuseg.Segmenter,
    lex: *english.Lexicon,
    tl: taiwanese.Frontend,
    g2p: g2p_zh.Table,
    zh: Mandarin,
    vowels: []const []const u8,

    fn open(aa: Allocator, io: std.Io, pack: []const u8, tokdir: []const u8) !Serve {
        var diag: config.Diag = .{};
        const cfg = try config.parseConfig(aa, try packFile(aa, io, try packPath(aa, pack, "config.json")), &diag);
        const vocab = try config.parseVocab(aa, try packFile(aa, io, try packPath(aa, pack, cfg.vocab)), &diag);
        const simplify_path = try std.fmt.allocPrint(aa, "{s}/simplify.json", .{cfg.tables.mandarin});
        const simplify = try config.parseSimplify(aa, try packFile(aa, io, try packPath(aa, pack, simplify_path)), &diag);
        const tok = try tokens.kit_tokenizer.loadTokenizer(io, aa, tokdir);
        const segmenter = try aa.create(pkuseg.Segmenter);
        segmenter.* = try pkuseg.Segmenter.load(aa, try packPath(aa, pack, cfg.tables.pkuseg));
        const lex = try aa.create(english.Lexicon);
        lex.* = try english.Lexicon.load(aa, try packPath(aa, pack, cfg.tables.english));
        const tl = try taiwanese.Frontend.load(aa, try packPath(aa, pack, cfg.tables.taiwanese));
        const g2p = try g2p_zh.Table.load(aa, try packPath(aa, pack, cfg.tables.g2p_zh));
        const zh = try loadMandarin(aa, try packPath(aa, pack, cfg.tables.mandarin), segmenter, lex, .{ .pairs = simplify.pairs }, null);
        const symbols = try aa.alloc([]const u8, vocab.renderer.count());
        var i: usize = 0;
        var it = vocab.renderer.iterator();
        while (it.next()) |e| : (i += 1) symbols[i] = e.key_ptr.*;
        return .{
            .cfg = cfg,
            .vocab = vocab,
            .simplify = simplify,
            .tok = tok,
            .segmenter = segmenter,
            .lex = lex,
            .tl = tl,
            .g2p = g2p,
            .zh = zh,
            .vowels = try control.vowelSet(aa, symbols),
        };
    }

    /// The front end's inputs, with the switches the pack states (as `plugin.zig` gives them). `barbet` is the
    /// frozen text encoder, absent when the test only plans.
    fn deps(self: *Serve, barbet_w: ?*const barbet.Barbet) Deps {
        return .{
            .tok = &self.tok,
            .segmenter = self.segmenter,
            .mandarin = &self.zh.frontend,
            .english = self.lex,
            .taiwanese = &self.tl,
            .g2p = &self.g2p,
            .barbet = barbet_w,
            .renderer = &self.vocab.renderer,
            .timing = &self.vocab.timing,
            .vowels = self.vowels,
            .english_trained = self.cfg.english,
            .split_words = self.cfg.split_words,
            .tl_ok = self.vocab.renderer.get("nan_u321") != null and self.vocab.timing.get("nan_u321") != null,
            .number_head = self.cfg.number_head,
            .g2p_head = self.cfg.g2p_head,
        };
    }
};

/// `SpeakerCtx` that also keeps the waveform it was handed: the anchor's length and the voice it picked.
const AnchorProbe = struct {
    ctx: SpeakerCtx,
    samples: usize = 0,
    vec: ?[192]f32 = null,

    fn speaker(self: *AnchorProbe) engine.Speaker {
        return .{ .ctx = self, .of = of };
    }

    fn of(ctx: ?*anyopaque, wav: []const f32) engine.Error![192]f32 {
        const self: *AnchorProbe = @ptrCast(@alignCast(ctx.?));
        self.samples = wav.len;
        const e = try SpeakerCtx.of(&self.ctx, wav);
        self.vec = e;
        return e;
    }
};

fn cosine(x: []const f32, y: []const f32) f64 {
    var dot: f64 = 0;
    var xx: f64 = 0;
    var yy: f64 = 0;
    for (x, y) |p, q| {
        dot += @as(f64, p) * q;
        xx += @as(f64, p) * p;
        yy += @as(f64, q) * q;
    }
    return dot / (@sqrt(xx) * @sqrt(yy));
}

// BLUEMAGPIE_V2_FRONTEND_PACK (default /tmp/bm/v2/pack) and BLUEMAGPIE_V2_TOKENS_DIR.
// The trigger: `[你好]{台:tsi̍t-khùn-á}` — a hyphenated reading says its syllables join, so `tl_links`/`symbols_of`
// give the sandhi rows (`tl_*s`). Before #7 the splice called `phones(s, false)` and produced citation tones only.
test "tts_bluemagpie_v2 frontend: a hyphenated Tâi-lô reading takes its sandhi rows" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = env("BLUEMAGPIE_V2_FRONTEND_PACK") orelse "/tmp/bm/v2/pack";
    const tokdir = env("BLUEMAGPIE_V2_TOKENS_DIR") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var serve = try Serve.open(aa, io, pack, tokdir);
    var g = Graph.init(aa, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();
    var got = try planRequest(&g, serve.deps(null), .{ .text = "[你好]{台:tsi̍t-khùn-á}" });
    defer got.deinit();
    // A joined Tâi-lô row is `nan_u322`..`nan_u419` (`taiwanese.sandhi_base`); an unjoined one is 200..321.
    var sandhi = false;
    for (got.chunks) |c| for (c.units) |u| {
        if (!std.mem.startsWith(u8, u.symbol, "nan_u")) continue;
        if ((std.fmt.parseInt(u16, u.symbol[5..], 10) catch 0) >= taiwanese.sandhi_base) sandhi = true;
    };
    try testing.expect(sandhi);
}

// BLUEMAGPIE_V2_ANCHOR_FIXTURE (tools/fixtures_anchor.py), BLUEMAGPIE_V2_PACK (default /tmp/bm/v2/pack) and
// BLUEMAGPIE_V2_TOKENS_DIR. The reference renders chunk 0 for the voice before `_layout` gives it the time line's
// `lead` (`engine.py:970-977` against `:1004`), so a chunk that starts at a cue keeps the model's own leading pause
// in the anchor. With the lead folded in, the anchor is the cue window's plan and the voice it picks is another
// (measured before this test: 29120 and 25920 samples for the reference's 33600 and 30080, CAM++ cosine 0.654 and
// 0.515).
test "tts_bluemagpie_v2 engine: the anchor pass draws a cue chunk at its natural length" {
    const path = ops.fixturePath("ANCHOR") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = env("BLUEMAGPIE_V2_PACK") orelse "/tmp/bm/v2/pack";
    const tokdir = env("BLUEMAGPIE_V2_TOKENS_DIR") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var serve = try Serve.open(aa, io, pack, tokdir);
    var pe = try PlanEngine.open(a, pack, &serve.vocab.renderer, &serve.vocab.timing, io);
    defer pe.deinit();
    const bm = try barbet.Barbet.init(&pe.weights.barbet);
    // The speaker encoder the host wires for `no_reference='anchor'` (`plugin.zig:745`): the pack's CAM++ over the
    // fbank of the rendered chunk.
    var cam_w = try ops.loadFile(a, pack, serve.cfg.campplus);
    defer cam_w.deinit();
    const sidecar = try packFile(aa, io, try packPath(aa, pack, serve.cfg.campplus_sidecar));
    var cfx = try ops.Fixture.parse(aa, sidecar);
    var cam = try campplus.CamPlus.init(&cam_w, try campplus.sidecarGeometry(aa, &cfx));
    const spk_stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(spk_stream);
    var g = Graph.init(aa, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();

    const Fx = struct {
        cases: []const struct {
            id: []const u8,
            text: []const u8,
            description: ?[]const u8 = null,
            seed: u64,
            steps: u32,
            cfg: f32,
            anchor_samples: usize,
            spk: [192]f32,
        },
    };
    const fx = try std.json.parseFromSliceLeaky(Fx, aa, try packFile(aa, io, path), .{ .ignore_unknown_fields = true });
    for (fx.cases) |case| {
        const body = request.Body{ .text = case.text, .description = case.description, .seed = case.seed, .steps = case.steps, .cfg = case.cfg };
        var fe = try planRequest(&g, serve.deps(&bm), body);
        defer fe.deinit();
        var probe = AnchorProbe{ .ctx = .{ .a = aa, .stream = spk_stream, .fbank = try voice.Fbank.init(80), .cam = &cam } };
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        _ = try pe.eng.render(&g, body, fe.chunks, .{}, probe.speaker(), null, &out);
        const cos = cosine(probe.vec.?[0..], case.spk[0..]);
        std.debug.print("[anchor] {s}: {d} samples (reference {d}), spk cos {d:.4}\n", .{ case.id, probe.samples, case.anchor_samples, cos });
        try testing.expectEqual(case.anchor_samples, probe.samples);
        try testing.expect(cos >= 0.99);
    }
}

// ── the plan's engine, for the corpus (`Engine.planTimeline`) ──

/// A test engine over the pack, for the corpus's plan comparison: the config's settings, the elasticity table and
/// the speech weights, kept alive because `Engine.init` keeps pointers.
const PlanEngine = struct {
    weights: PlanWeights,
    elasticity: config.Elasticity,
    eng: engine.Engine,

    fn open(a: Allocator, pack: []const u8, renderer: *const plan.Vocab, timing: *const plan.Vocab, io: std.Io) !PlanEngine {
        const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{pack});
        defer a.free(cfg_path);
        var diag: config.Diag = .{};
        defer diag.deinit();
        var cfg = blk: {
            const f = try std.Io.Dir.openFileAbsolute(io, cfg_path, .{});
            defer f.close(io);
            var rb: [1 << 16]u8 = undefined;
            var rs = f.reader(io, &rb);
            const body = try rs.interface.allocRemaining(a, .limited(1 << 18));
            defer a.free(body);
            break :blk try config.parseConfig(a, body, &diag);
        };
        defer cfg.deinit();
        const stats_path = try std.fmt.allocPrint(a, "{s}/tables/phone_stats.json", .{pack});
        defer a.free(stats_path);
        var el = el: {
            const f = try std.Io.Dir.openFileAbsolute(io, stats_path, .{});
            defer f.close(io);
            var rb: [1 << 16]u8 = undefined;
            var rs = f.reader(io, &rb);
            const body = try rs.interface.allocRemaining(a, .limited(1 << 22));
            defer a.free(body);
            break :el try config.parseElasticity(a, body, &diag);
        };
        errdefer el.deinit();
        var weights = try PlanWeights.open(a, pack);
        errdefer weights.deinit();
        // The recording condition the pack states (`engine.py:94`) is part of the renderer's input; `plugin.zig`
        // hands it to the engine, so a test engine that renders must too (`config.zig:596` reads it the same way).
        var rec: ?plan.Rec = null;
        if (cfg.tables.rec) |r| {
            const cond_path = try std.fmt.allocPrint(a, "{s}/{s}/condition.json", .{ pack, r });
            defer a.free(cond_path);
            const cond = try packFile(a, io, cond_path);
            defer a.free(cond);
            rec = try config.parseRec(a, cond, &diag);
        }
        const eng = try engine.Engine.init(a, mlx.mlx_default_gpu_stream_new(), .{
            .renderer = &weights.renderer,
            .timing = &weights.timing,
            .watermark = &weights.watermark,
            .prior = &weights.voice,
            .barbet = &weights.barbet,
        }, .{
            .timing_heads = cfg.timing_heads,
            .decode_centered_past = cfg.decode_centered_past,
            .anchor = cfg.anchor,
        }, .{
            .renderer = renderer,
            .timing = timing,
            .elasticity = &el.map,
            .rec = rec,
        });
        return .{ .weights = weights, .elasticity = el, .eng = eng };
    }

    fn deinit(self: *PlanEngine) void {
        self.eng.deinit();
        self.elasticity.deinit();
        self.weights.deinit();
    }
};

/// The pack's speech weights for a test engine, alive as long as the engine: `Engine.init` keeps pointers.
const PlanWeights = struct {
    renderer: ops.Weights,
    timing: ops.Weights,
    voice: ops.Weights,
    watermark: ops.Weights,
    barbet: ops.Weights,
    a: Allocator,

    fn open(a: Allocator, dir: []const u8) !PlanWeights {
        var self: PlanWeights = .{
            .renderer = try ops.loadFile(a, dir, "renderer.safetensors"),
            .timing = try ops.loadFile(a, dir, "timing.safetensors"),
            .voice = try ops.loadFile(a, dir, "voice.safetensors"),
            .watermark = try ops.loadFile(a, dir, "watermark.safetensors"),
            .barbet = try ops.loadFile(a, dir, "model.safetensors"),
            .a = a,
        };
        errdefer self.deinit();
        var base = try ops.loadFile(a, dir, "base.safetensors");
        defer base.deinit();
        var codec = try ops.loadFile(a, dir, "codec.safetensors");
        defer codec.deinit();
        try mergeMap(a, &self.renderer, &base, "base");
        try mergeMap(a, &self.renderer, &codec, "codec");
        return self;
    }

    fn deinit(self: *PlanWeights) void {
        self.renderer.deinit();
        self.timing.deinit();
        self.voice.deinit();
        self.watermark.deinit();
        self.barbet.deinit();
    }
};

/// `plugin.zig`'s merge of the namespaced files into one map: a name twice is a pack error, never a silent override.
fn mergeMap(a: Allocator, dst: *ops.Weights, src: *ops.Weights, what: []const u8) !void {
    while (src.map.count() != 0) {
        var it = src.map.iterator();
        const e = it.next().?;
        const name = e.key_ptr.*;
        const arr = src.map.fetchRemove(name).?.value;
        if (dst.map.contains(name)) {
            kit.log.err("[tts_bluemagpie_v2] test: {s} and the renderer both name the tensor {s}", .{ what, name });
            _ = mlx.mlx_array_free(arr);
            a.free(name);
            return error.BadPack;
        }
        try dst.map.put(name, arr);
    }
}

// ── the fixture (`tools/fixtures_frontend.py`) ──

// BLUEMAGPIE_V2_FRONTEND_FIXTURE=<out>/frontend.json, with the packs under BLUEMAGPIE_V2_{PKUSEG,MANDARIN,ENGLISH,
// TAIWANESE,G2P_ZH}_PACK and the Barbet release at BLUEMAGPIE_V2_TOKENS_DIR. The corpus is the reference's serve
// configuration (`g2p`, the number head, `split_words`, the timing checkpoint), so this test loads the pack's heads
// and Barbet too; the plan itself is recorded in the same rows (`ticks`, `natural_ticks`, `total`, `end_ticks`, `seg`).
test "tts_bluemagpie_v2 frontend: the reference's 188 serve-configuration chunks, field by field, and its five refusals" {
    const path = ops.fixturePath("FRONTEND") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    // The corpus is parsed into this test's own arena, which never moves: `Fixture` carries its arena by value, so
    // values parsed by the copy inside a returned `Fixture` outlive an allocator whose address changed.
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const fx = blk: {
        const f = try std.Io.Dir.openFileAbsolute(io, path, .{});
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        const body = try rs.interface.allocRemaining(aa, .limited(64 << 20));
        break :blk try std.json.parseFromSliceLeaky(std.json.Value, aa, body, .{});
    };

    // The table packs the plugin serves from: the real pack's directories (`BLUEMAGPIE_V2_FRONTEND_PACK`,
    // default /tmp/bm/v2/pack); Barbet's tokenizer comes from the public release.
    const pack = env("BLUEMAGPIE_V2_FRONTEND_PACK") orelse "/tmp/bm/v2/pack";
    const segdir = try std.fmt.allocPrint(a, "{s}/tables/pkuseg", .{pack});
    const zhdia = try std.fmt.allocPrint(a, "{s}/tables/mandarin", .{pack});
    const endia = try std.fmt.allocPrint(a, "{s}/tables/english", .{pack});
    const twdir = try std.fmt.allocPrint(a, "{s}/tables/taiwanese", .{pack});
    const g2pdir = try std.fmt.allocPrint(a, "{s}/tables/g2p_zh", .{pack});
    defer a.free(segdir);
    defer a.free(zhdia);
    defer a.free(endia);
    defer a.free(twdir);
    defer a.free(g2pdir);
    const tokdir = env("BLUEMAGPIE_V2_TOKENS_DIR") orelse return error.SkipZigTest;

    // the reference's own vocabulary, vowels and simplification table, recorded beside the corpus
    var renderer: plan.Vocab = .empty;
    var timing: plan.Vocab = .empty;
    {
        inline for (.{ "renderer", "timing" }) |which| {
            const obj = fx.object.get("vocab").?.object.get(which).?.object;
            var it = obj.iterator();
            while (it.next()) |e| try (if (std.mem.eql(u8, which, "renderer")) &renderer else &timing).put(aa, e.key_ptr.*, @intCast(e.value_ptr.*.integer));
        }
    }
    var vowels: std.ArrayList([]const u8) = .empty;
    for (fx.object.get("vowels").?.array.items) |v| try vowels.append(aa, v.string);
    var pairs: std.ArrayList([2]u21) = .empty;
    for (fx.object.get("simplify").?.array.items) |p| {
        try pairs.append(aa, .{ @intCast(p.array.items[0].integer), @intCast(p.array.items[1].integer) });
    }

    var tok = try tokens.kit_tokenizer.loadTokenizer(io, a, tokdir);
    defer tok.deinit();
    var segmenter = try pkuseg.Segmenter.load(a, segdir);
    defer segmenter.deinit();
    var lex = try english.Lexicon.load(a, endia);
    defer lex.deinit();
    var tl = try taiwanese.Frontend.load(a, twdir);
    defer tl.deinit();
    var g2p = try g2p_zh.Table.load(a, g2pdir);
    defer g2p.deinit();
    var zh = try loadMandarin(a, zhdia, &segmenter, &lex, .{ .pairs = pairs.items }, null);
    defer zh.deinit(a);
    // The serve configuration's models (`config.zig`: split_words, the number head, the letter-to-phone head).
    var heads_w = try ops.loadFile(a, pack, "heads.safetensors");
    defer heads_w.deinit();
    var barbet_w = try ops.loadFile(a, pack, "model.safetensors");
    defer barbet_w.deinit();
    const bm = try barbet.Barbet.init(&barbet_w);

    const deps = Deps{
        .tok = &tok,
        .segmenter = &segmenter,
        .mandarin = &zh.frontend,
        .english = &lex,
        .taiwanese = &tl,
        .g2p = &g2p,
        .heads = &heads_w,
        .barbet = &bm,
        .renderer = &renderer,
        .timing = &timing,
        .vowels = vowels.items,
        .english_trained = true,
        .split_words = true,
        .tl_ok = renderer.get("nan_u321") != null and timing.get("nan_u321") != null,
        .number_head = true,
        .g2p_head = true,
    };

    var g = Graph.init(aa, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();

    // The plan, without rendering (`Engine.planTimeline`): the same engine the host builds from this pack. A pack
    // without the speech weights skips the plan fields rather than the front end.
    var plan_engine: ?PlanEngine = PlanEngine.open(a, pack, &renderer, &timing, io) catch |err| blk: {
        std.debug.print("plan: no engine ({s}); the ticks and totals are not compared\n", .{@errorName(err)});
        break :blk null;
    };
    defer if (plan_engine) |*pe| pe.deinit();
    var timeline: ?engine.Engine.Timeline = null;
    defer if (timeline) |*t| t.deinit();

    // The corpus also comes as one line per chunk (`prepare.tsv`): plain slices, no JSON tree to outlive.
    const tsv_path = blk: {
        const dir = std.fs.path.dirname(path) orelse ".";
        break :blk try std.fmt.allocPrint(aa, "{s}/prepare.tsv", .{dir});
    };
    const tsv = blk: {
        const f = try std.Io.Dir.openFileAbsolute(io, tsv_path, .{});
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        break :blk try rs.interface.allocRemaining(aa, .limited(64 << 20));
    };

    var chunks_seen: usize = 0;
    var body = request.Body{};
    var case_chunks: usize = 0;
    var seen_in_case: usize = 0;
    var want_units: std.ArrayList(WantUnit) = .empty;
    // `eqlUnits` appends with `std.testing.allocator`, so the list is not arena memory.
    defer want_units.deinit(std.testing.allocator);
    var got: Result = undefined;
    var got_live = false;
    var it = std.mem.splitScalar(u8, tsv, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        var fields: [22][]const u8 = undefined;
        var fit = std.mem.splitScalar(u8, line, '\t');
        var nf: usize = 0;
        while (fit.next()) |f| : (nf += 1) fit_fields: {
            if (nf == 22) break :fit_fields;
            fields[nf] = f;
        }
        if (nf != 22) return error.BadFixture;
        if (seen_in_case == 0) {
            body = .{
                .text = try unb64(aa, fields[14]),
                .duration = if (fields[20].len == 0) null else try std.fmt.parseFloat(f64, fields[20]),
                .max_chars = try std.fmt.parseInt(u32, fields[4], 10),
                .fit = std.meta.stringToEnum(request.Fit, fields[21]) orelse return error.BadFixture,
            };
            const desc = try unb64(aa, fields[3]);
            body.description = if (desc.len == 0) null else desc;
            case_chunks = try std.fmt.parseInt(usize, fields[1], 10);
            want_units.clearRetainingCapacity();
            got = try planRequest(&g, deps, body);
            got_live = true;
            errdefer if (got_live) got.deinit();
            try testing.expectEqual(case_chunks, got.chunks.len);
            if (timeline) |*t| t.deinit();
            timeline = null;
            if (plan_engine) |*pe| {
                const no_emb = try g.zeros(&.{1}, .float32);
                var max_u: usize = 0;
                timeline = pe.eng.planTimeline(&g, body, got.chunks, got.segments, .{}, null, no_emb, &max_u) catch null;
            }
        }
        const c = got.chunks[seen_in_case];
        try testing.expectEqualStrings(try unb64(aa, fields[2]), c.text);
        try eqlCsv(fields[5], c.prompt_ids);
        try testing.expectEqual(try std.fmt.parseInt(u32, fields[6], 10), c.shift);
        // The chunk's leading silence goes to the token before the first word (`engine.py:771` with
        // `f['prefix_token']`); the generator records it in the engine prompt's coordinates (`+ shift_tok`), as the
        // words' tokens are (`:715`), so it is compared number for number.
        try testing.expectEqual(try std.fmt.parseInt(u32, fields[7], 10), c.prefix_token);
        try eqlUnits(fields[13], c.units, &want_units, body.text);
        if (fields[8].len != 0 and c.spans.len == 0) std.debug.print("case {s} chunk {s}: recorded spans {s}\n", .{ body.text, c.text, fields[8] });
        try eqlSpans(fields[8], c.spans);
        if (fields[9].len != 0 and c.pauses.len == 0) std.debug.print("pauses differ: case {s} chunk {s} recorded {s}\n", .{ body.text, c.text, fields[9] });
        try eqlPauses(fields[9], c.pauses);
        if (timeline) |*t| {
            // The oracle: the reference's own `_prepare` on the same chunk. Its plan is the checkpoint's
            // deterministic one (`timing.py:161-169`), and the integers are compared; the states under it come from
            // Barbet on MLX here and on torch bf16 in the reference, so a duration can round one tick either way
            // (measured over this corpus: at most 2 ticks on a chunk's sum). A window is exact.
            const rt = try std.fmt.parseInt(i64, fields[15], 10);
            const rn = try std.fmt.parseInt(i64, fields[16], 10);
            const dt: i64 = t.ticks(seen_in_case) - rt;
            const dn: i64 = t.naturals[seen_in_case] - rn;
            if (@abs(dt) > 2 or @abs(dn) > 2) std.debug.print("plan {s}: ticks {d} vs {d}, natural {d} vs {d}, total {?d}\n", .{ body.text, t.ticks(seen_in_case), rt, t.naturals[seen_in_case], rn, t.totals[seen_in_case] });
            try testing.expect(@abs(dt) <= 2);
            try testing.expect(@abs(dn) <= 2);
            const want_total: ?i64 = if (fields[17].len == 0) null else try std.fmt.parseInt(i64, fields[17], 10);
            try testing.expectEqual(want_total, t.totals[seen_in_case]);
            if (want_total) |w| try testing.expectEqual(w, t.ticks(seen_in_case));
        }
        try testing.expectEqual(fields[11][0] == '1', c.first);
        try testing.expectEqual(if (fields[12].len == 0) null else try std.fmt.parseFloat(f64, fields[12]), c.start);
        chunks_seen += 1;
        seen_in_case += 1;
        if (seen_in_case == case_chunks) {
            seen_in_case = 0;
            got.deinit();
            got_live = false;
        }
    }
    if (got_live) got.deinit();
    try testing.expect(chunks_seen >= 183);

    // the five refusals, by class name: the fixture records the reference's own exception
    const rpath = std.fmt.allocPrint(aa, "{s}/raises.tsv", .{std.fs.path.dirname(path) orelse "."}) catch return error.OutOfMemory;
    const raises = blk: {
        const f = try std.Io.Dir.openFileAbsolute(io, rpath, .{});
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        break :blk try rs.interface.allocRemaining(aa, .limited(1 << 20));
    };
    var refused: usize = 0;
    var rt = std.mem.splitScalar(u8, raises, '\n');
    while (rt.next()) |line| {
        if (line.len == 0) continue;
        var rf = std.mem.splitScalar(u8, line, '\t');
        const text = try unb64(aa, rf.next() orelse return error.BadFixture);
        const why = rf.next() orelse return error.BadFixture;
        if (why.len == 0) continue;
        if (planRequest(&g, deps, .{ .text = text })) |ok| {
            var owned = ok;
            owned.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try testing.expectEqual(Error.Refused, err);
            refused += 1;
        }
    }
    try testing.expectEqual(@as(usize, 5), refused);
}

const WantUnit = struct { symbol: []const u8, timing: []const u8, token: u32, word_end: bool, a: usize, b: usize };

fn unb64(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    const dec = std.base64.standard.Decoder;
    const n = try dec.calcSizeForSlice(s);
    const out = try a.alloc(u8, n);
    try dec.decode(out, s);
    return out;
}

fn eqlCsv(want: []const u8, got: []const u32) !void {
    var it = std.mem.splitScalar(u8, want, ',');
    var i: usize = 0;
    while (it.next()) |f| {
        if (f.len == 0) continue;
        if (i >= got.len) return error.TestUnexpectedResult;
        try testing.expectEqual(try std.fmt.parseInt(u32, f, 10), got[i]);
        i += 1;
    }
    try testing.expectEqual(got.len, i);
}

fn eqlUnits(want: []const u8, got: []const plan.Unit, scratch: *std.ArrayList(WantUnit), text: []const u8) !void {
    scratch.clearRetainingCapacity();
    var it = std.mem.splitScalar(u8, want, ';');
    while (it.next()) |u| {
        if (u.len == 0) continue;
        var f = std.mem.splitScalar(u8, u, 0x1f);
        const sym = f.next() orelse return error.BadFixture;
        const tim = f.next() orelse return error.BadFixture;
        const ts = f.next() orelse return error.BadFixture;
        const tok = std.fmt.parseInt(u32, ts, 10) catch |e| {
            std.debug.print("bad token {s} for unit {s}: {s}\n", .{ ts, sym, @errorName(e) });
            return e;
        };
        const wend = (f.next() orelse return error.BadFixture)[0] == '1';
        const as = f.next() orelse return error.BadFixture;
        const a = std.fmt.parseInt(usize, as, 10) catch |e| {
            std.debug.print("bad char {s} for unit {s} of {s}: {s}\n", .{ as, sym, text, @errorName(e) });
            return e;
        };
        const bs = f.next() orelse return error.BadFixture;
        const b = std.fmt.parseInt(usize, bs, 10) catch |e| {
            std.debug.print("bad char {s} for unit {s} of {s}: {s}\n", .{ bs, sym, text, @errorName(e) });
            return e;
        };
        try scratch.append(std.testing.allocator, .{ .symbol = sym, .timing = tim, .token = tok, .word_end = wend, .a = a, .b = b });
    }
    if (scratch.items.len != got.len) std.debug.print("unit count {d} vs {d}: case {s}\n", .{ scratch.items.len, got.len, text });
    try testing.expectEqual(scratch.items.len, got.len);
    for (scratch.items, got, 0..) |x, u, i| {
        if (!std.mem.eql(u8, x.symbol, u.symbol) or !std.mem.eql(u8, x.timing, u.timing))
            std.debug.print("unit {d} of {s}: recorded {s}/{s} plugin {s}/{s}\n", .{ i, text, x.symbol, x.timing, u.symbol, u.timing });
        try testing.expectEqualStrings(x.symbol, u.symbol);
        try testing.expectEqualStrings(x.timing, u.timing);
        // The front end numbers a word by the last character's token in the user-only prompt; `_prepare` moves it
        // past the description block (`engine.py:695`, `shift_tok`) and the generator records it shifted, so this is
        // the index `hs[tk]` takes (`:773`).
        try testing.expectEqual(x.token, u.token);
        try testing.expectEqual(x.word_end, u.word_end);
        try testing.expectEqual(x.a, u.char_a);
        try testing.expectEqual(x.b, u.char_b);
    }
}

fn eqlSpans(want: []const u8, got: []const plan.Span) !void {
    var it = std.mem.splitScalar(u8, want, ';');
    var i: usize = 0;
    while (it.next()) |s| {
        if (s.len == 0) continue;
        if (i >= got.len) return error.TestUnexpectedResult;
        var f = std.mem.splitScalar(u8, s, ':');
        try testing.expectEqual(try std.fmt.parseInt(usize, f.next() orelse return error.BadFixture, 10), got[i].a);
        try testing.expectEqual(try std.fmt.parseInt(usize, f.next() orelse return error.BadFixture, 10), got[i].b);
        i += 1;
    }
    try testing.expectEqual(got.len, i);
}

fn eqlPauses(want: []const u8, got: []const plan.Pause) !void {
    var it = std.mem.splitScalar(u8, want, ';');
    var i: usize = 0;
    while (it.next()) |p| {
        if (p.len == 0) continue;
        if (i >= got.len) return error.TestUnexpectedResult;
        var f = std.mem.splitScalar(u8, p, ':');
        try testing.expectEqual(try std.fmt.parseInt(usize, f.next() orelse return error.BadFixture, 10), got[i].pos);
        try testing.expectEqual(try std.fmt.parseFloat(f64, f.next() orelse return error.BadFixture), got[i].seconds);
        i += 1;
    }
    try testing.expectEqual(got.len, i);
}

fn env(name: [:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name.ptr) orelse return null;
    return std.mem.span(raw);
}

fn eqlIds(want: []const std.json.Value, got: []const u32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |x, id| try testing.expectEqual(@as(u32, @intCast(x.integer)), id);
}

// ── the phone path's knobs on the flow's inputs and on the plan (`engine.py:1022-1030,308-311`) ──

/// What the conditional pass was given, per chunk: the recording condition (`engine.py:783-785`) and the tail
/// guidance (`:786-789`, the `.tail` stage only when `TAIL_GUIDANCE` is on). `synth` clears both plus the end pause
/// for a `[台語]` text (`:1024-1025`, `END_PAUSE_NAN` at `:83`).
const FlowInputs = struct {
    idx: usize = 0,
    chunks: usize = 0,
    rec: [4]bool = @splat(false),
    tail: [4]bool = @splat(false),

    fn on(ctx: ?*anyopaque, trace: engine.Trace) engine.Error!void {
        const self: *FlowInputs = @ptrCast(@alignCast(ctx.?));
        switch (trace) {
            .plan => {
                self.idx = @min(self.chunks, self.rec.len - 1);
                self.chunks += 1;
            },
            .rec => |r| self.rec[self.idx] = r,
            .device => |d| {
                if (d.stage == .tail) self.tail[self.idx] = true;
            },
            else => {},
        }
    }
};

// BLUEMAGPIE_V2_PACK (default /tmp/bm/v2/pack) and BLUEMAGPIE_V2_TOKENS_DIR.
test "tts_bluemagpie_v2 engine: a [台語] chunk reaches the flow with no recording condition and no tail guidance" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = env("BLUEMAGPIE_V2_PACK") orelse "/tmp/bm/v2/pack";
    const tokdir = env("BLUEMAGPIE_V2_TOKENS_DIR") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var serve = try Serve.open(aa, io, pack, tokdir);
    var pe = try PlanEngine.open(a, pack, &serve.vocab.renderer, &serve.vocab.timing, io);
    defer pe.deinit();
    const bm = try barbet.Barbet.init(&pe.weights.barbet);
    // The pack states a recording condition (`engine.py:94`); without one the phone path's absence of it would not
    // show. The release's is `pristine`.
    try testing.expect(pe.eng.rec != null);
    var g = Graph.init(aa, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();

    // The corpus's `t_tag_short` body, and a Mandarin one of the same shape.
    for ([_][]const u8{ "[台語]逐家好，今仔日欲來講機器學習。", "今天天氣很好。" }) |text| {
        const body = request.Body{ .text = text, .voice_source = .none };
        var fe = try planRequest(&g, serve.deps(&bm), body);
        defer fe.deinit();
        var in = FlowInputs{};
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        _ = try pe.eng.render(&g, body, fe.chunks, .{}, null, .{ .ctx = &in, .on = FlowInputs.on }, &out);
        const tw = fe.chunks[0].phone_tw;
        std.debug.print("[phone] {s}: {d} chunks, mark {d}, rec {d}, tail {d}\n", .{ text, fe.chunks.len, @intFromBool(tw), @intFromBool(in.rec[0]), @intFromBool(in.tail[0]) });
        try testing.expectEqual(@as(usize, 1), fe.chunks.len);
        try testing.expectEqual(@as(usize, 1), in.chunks);
        try testing.expectEqual(!tw, in.rec[0]); // the phone path renders without the condition, the Mandarin one with it
        try testing.expectEqual(!tw, in.tail[0]); // ... and without the tail guidance
    }
}

/// The plan of every rendered chunk (`Trace.plan`); the anchor pass renders with no observer.
const PlanProbe = struct {
    ticks: [4]i64 = @splat(0),
    fade: [4]usize = @splat(0),
    last: [4]i64 = @splat(0),
    idx: usize = 0,
    chunks: usize = 0,

    fn on(ctx: ?*anyopaque, trace: engine.Trace) engine.Error!void {
        const self: *PlanProbe = @ptrCast(@alignCast(ctx.?));
        switch (trace) {
            .plan => |p| {
                self.idx = @min(self.chunks, self.ticks.len - 1);
                if (p.pause.len != 0) self.last[self.idx] = p.pause[p.pause.len - 1];
                self.ticks[self.idx] = p.ticks;
                self.fade[self.idx] = p.fade;
                self.chunks += 1;
            },
            else => {},
        }
    }
};

// BLUEMAGPIE_V2_TWPLAN_FIXTURE (tools/fixtures_tw_plan.py), BLUEMAGPIE_V2_PACK and BLUEMAGPIE_V2_TOKENS_DIR.
// The phone path's plan for the two `[台語]` corpus cases: the reference's own 360 and 534 ticks, its model's
// trailing pause and no end fade (`engine.py:1022-1030,308-311,83`). With END_PAUSE's 0.3 s on this tree's pack the
// same two plans are 374 and 548 ticks, the last pause 31 and 30, `plan.fade` 1600 (368/518 when phase 2D ran).
test "tts_bluemagpie_v2 engine: a [台語] request plans at the reference's ticks, with no end fade" {
    const path = ops.fixturePath("TWPLAN") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = env("BLUEMAGPIE_V2_PACK") orelse "/tmp/bm/v2/pack";
    const tokdir = env("BLUEMAGPIE_V2_TOKENS_DIR") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var serve = try Serve.open(aa, io, pack, tokdir);
    var pe = try PlanEngine.open(a, pack, &serve.vocab.renderer, &serve.vocab.timing, io);
    defer pe.deinit();
    const bm = try barbet.Barbet.init(&pe.weights.barbet);
    var cam_w = try ops.loadFile(a, pack, serve.cfg.campplus);
    defer cam_w.deinit();
    const sidecar = try packFile(aa, io, try packPath(aa, pack, serve.cfg.campplus_sidecar));
    var cfx = try ops.Fixture.parse(aa, sidecar);
    var cam = try campplus.CamPlus.init(&cam_w, try campplus.sidecarGeometry(aa, &cfx));
    const spk_stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(spk_stream);
    var g = Graph.init(aa, mlx.mlx_default_gpu_stream_new());
    defer g.deinit();

    const Fx = struct {
        cases: []const struct {
            id: []const u8,
            tag_text: []const u8,
            seed: u64,
            steps: u32,
            cfg: f32,
            ticks: i64,
            fade: usize,
            pauses: []const i64,
        },
    };
    const fx = try std.json.parseFromSliceLeaky(Fx, aa, try packFile(aa, io, path), .{ .ignore_unknown_fields = true });
    for (fx.cases) |case| {
        const body = request.Body{ .text = case.tag_text, .seed = case.seed, .steps = case.steps, .cfg = case.cfg };
        var fe = try planRequest(&g, serve.deps(&bm), body);
        defer fe.deinit();
        var probe = AnchorProbe{ .ctx = .{ .a = aa, .stream = spk_stream, .fbank = try voice.Fbank.init(80), .cam = &cam } };
        var plans = PlanProbe{};
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        _ = try pe.eng.render(&g, body, fe.chunks, .{}, probe.speaker(), .{ .ctx = &plans, .on = PlanProbe.on }, &out);
        try testing.expectEqual(fe.chunks.len, plans.chunks);
        for (0..plans.chunks) |k| {
            std.debug.print("[twplan] {s} chunk {d}: {d} ticks (the reference's {d}), last pause {d}, fade {d} samples\n", .{
                case.id, k, plans.ticks[k], case.ticks, plans.last[k], plans.fade[k],
            });
            // Measured: `t_tag_short` 358 (−2 against the reference's 360) and `t_tag_long` 544 (+10 against 534).
            // Both are the ±1-2 per-unit redistributions of phase 2E §4, not this knob: with `END_PAUSE` on this
            // tree's pack, the same two plans are 374 and 548 (the last pause 31 and 30, `fade` 1600).
            const tol: i64 = if (std.mem.eql(u8, case.id, "t_tag_short")) 2 else 10;
            try testing.expect(@abs(plans.ticks[k] - case.ticks) <= tol);
            try testing.expectEqual(@as(usize, 0), plans.fade[k]); // no END_FADE: `END_PAUSE_NAN` is off
            try testing.expect(plans.last[k] < case.pauses[case.pauses.len - 1] + 2); // no 0.3 s floor on the last pause
        }
    }
}
