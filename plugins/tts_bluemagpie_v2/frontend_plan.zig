//! The front end's host-side decisions, MLX-free: `renderer-v5/engine.py:947-1006` (`_layout`) and the parts of
//! `_prepare` (`:663-761`) that are text work — the chunks and their local markup, the time line's segments, the
//! number reader's rule pass, the Taiwanese tag and Tâi-lô detection, the word-to-phone assembly with the symbol
//! fallbacks, and the rule that binds a phone to its prompt token.
//!
//! What needs a table or the device stays in `frontend.zig`: the Mandarin/Taiwanese front ends, the English
//! lexicon, the G2P head and the number head. This file holds the arithmetic those results go through and the
//! fixture-checked layout, so `zig build test` runs it with no model.
//!
//! Offsets: the reference counts code points everywhere (Python strings). The engine's `Chunk` and `Unit` carry
//! byte offsets into the chunk's UTF-8 text instead, because `engine_plan.punctBetween` and the pack's `char_a/b`
//! bounds are byte-wise; this file converts every position once, at the boundary, so a chunk's spans, pauses and
//! character spans are all in the same (byte) space.

const std = @import("std");
const control = @import("control.zig");
const plan = @import("engine_plan.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{
    /// The markup left nothing to speak (the reference's `Unsupported('no speakable text')`, `engine.py:955-956`).
    NoSpeakableText,
    OutOfMemory,
    BadUtf8,
    /// A span or pause outside the text it belongs to.
    BadLayout,
    /// A unit outside the pack's vocabulary after every fallback (`engine.py:718`); the caller names it.
    UnknownUnit,
};

// ── text positions ──

/// Code-point index -> byte offset, one table per text; `offs[cps] = text.len`.
pub const Offsets = struct {
    offs: []usize,
    a: Allocator,

    pub fn build(a: Allocator, text: []const u8) Error!Offsets {
        var list: std.ArrayList(usize) = .empty;
        errdefer list.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            try list.append(a, i);
            const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadUtf8;
            if (i + n > text.len) return error.BadUtf8;
            i += n;
        }
        try list.append(a, text.len);
        return .{ .offs = try list.toOwnedSlice(a), .a = a };
    }

    pub fn deinit(self: *Offsets) void {
        self.a.free(self.offs);
    }

    pub fn count(self: Offsets) usize {
        return self.offs.len - 1;
    }

    pub fn byteAt(self: Offsets, cp: usize) usize {
        if (cp >= self.offs.len) return self.offs[self.offs.len - 1];
        return self.offs[cp];
    }

    /// The code point whose bytes contain `byte`, or null on a non-boundary.
    pub fn cpAt(self: Offsets, byte: usize) ?usize {
        if (byte > self.offs[self.offs.len - 1]) return null;
        var lo: usize = 0;
        var hi: usize = self.offs.len - 1;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.offs[mid] < byte) lo = mid + 1 else hi = mid;
        }
        return if (self.offs[lo] == byte) lo else null;
    }
};

/// The characters `SPOKEN` matches (`engine.py:104`, `[一-鿿]`): the CJK Unified Ideographs block only.
pub fn spoken(cp: u21) bool {
    return cp >= 0x4E00 and cp <= 0x9FFF;
}

/// `TL_HAN` (`engine.py:106`): the characters the Taiwanese front end reads.
pub fn tlHan(cp: u21) bool {
    return (cp >= 0x3400 and cp <= 0x9FFF) or (cp >= 0x20000 and cp <= 0x3FFFF);
}

pub const NAN_TAG = "[台語]";

/// `text.lstrip().startswith(NAN_TAG)` (`engine.py:1022`): the tag's end in the original text, or null.
pub fn tagEnd(text: []const u8) ?usize {
    var i: usize = 0;
    while (i < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return null;
        const cp = std.unicode.utf8Decode(text[i..][0..n]) catch return null;
        if (!isSpaceCp(cp)) break;
        i += n;
    }
    return if (std.mem.startsWith(u8, text[i..], NAN_TAG)) i + NAN_TAG.len else null;
}

fn isSpaceCp(cp: u21) bool {
    return switch (cp) {
        ' ', 0x09...0x0D, 0x1C...0x1F, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// `TL_MARK.search(text)` (`engine.py:99`): `]{`, then a body with no brace, then one of 台羅/臺羅/台/臺/tl and a
/// colon. Byte-wise over the UTF-8 text.
pub fn tlMark(text: []const u8) bool {
    const alts = [_][]const u8{ "台羅", "臺羅", "台", "臺", "tl" };
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, text, i, "]{")) |at| {
        var j = at + 2;
        while (j < text.len and text[j] != '}' and text[j] != '{') : (j += 1) {}
        if (j < text.len and text[j] == '}') {
            const body = text[at + 2 .. j];
            for (body, 0..) |_, k| {
                for (alts) |alt| {
                    if (!std.mem.startsWith(u8, body[k..], alt)) continue;
                    const c = k + alt.len;
                    if (c < body.len and (std.mem.startsWith(u8, body[c..], ":") or std.mem.startsWith(u8, body[c..], "："))) return true;
                }
            }
        }
        i = at + 2;
    }
    return false;
}

// ── `_layout` (`engine.py:947-1006`) ──

/// One markup span of a chunk, in byte offsets of the chunk text (`engine.py:957-959`).
pub const Span = struct {
    a: usize,
    b: usize,
    dur: ?f64 = null,
    rate: ?f64 = null,
    emph: u8 = 0,
    /// `[行]{hang2 重}`'s forced syllables (`control.Span.pron`), byte offsets in the chunk.
    pron: ?[]const []const u8 = null,
    /// `[字]{say}`'s replacement (`control.Span.say`).
    say: ?[]const u8 = null,
    /// A `[台語]` span's Tâi-lô (`control.Span.tl`).
    tl: ?[]const u8 = null,
};
/// One markup pause of a chunk, in byte offsets of the chunk text (`engine.py:959`).
pub const Pause = struct { pos: usize, seconds: f64 };

/// One chunk of a request before its front-end pass: its text, its local markup, and its place on the time line.
pub const Chunk = struct {
    /// The chunk's text as a slice of the parsed text (owned by the caller's parsed copy).
    text: []const u8,
    /// Byte offset of `text` in the parsed text (the timing seed reads `text`, not this).
    at: usize,
    spans: []Span,
    pauses: []Pause,
    /// `ctl['lead']`: 3 ticks for a chunk that opens a segment at a known start (`engine.py:1005`).
    lead: ?u32 = null,
    /// The segment start in seconds; null when the time line is unknown (`engine.py:986`).
    start: ?f64 = null,
    /// The chunk opens its segment (`engine.py:1004`).
    first: bool = true,
    /// The segment index, for tests and for `first`.
    seg: usize = 0,
};

pub const Layout = struct {
    arena: std.heap.ArenaAllocator,
    chunks: []Chunk,
    /// `(start, window)` per segment (`engine.py:981-987`); the front end never fills a window (the engine's
    /// `duration` window is `plan.totals`' one segment).
    segments: []Segment,

    /// `_layout`'s segment: where it starts, its window in seconds, and whether a plain `duration` fills it
    /// (`engine.py:987-1002`: `fill = not cues and duration is not None`, on the leading segment only).
    pub const Segment = struct { start: ?f64, window: ?f64, fill: bool = false };

    pub fn deinit(self: *Layout) void {
        self.arena.deinit();
    }
};

/// `_layout` from a parsed request (`engine.py:947-1006`) with the phone path's `tw = false`: the anchors are the
/// only hard cuts, `max_chars` is not clamped to 30, and a Tâi-lô span is never cut. `duration` only decides whether
/// the leading segment is known to start at 0 (`engine.py:986`) and whether a first chunk gets a lead.
pub fn layout(
    a: Allocator,
    text: []const u8,
    spans: []const control.Span,
    pauses: []const control.Pause,
    anchors: []const control.Anchor,
    max_chars: usize,
    duration: ?f64,
) Error!Layout {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    var offs = try Offsets.build(aa, text);
    defer offs.deinit();

    var hard: std.ArrayList(usize) = .empty;
    for (anchors) |an| {
        if (an.pos > 0 and an.pos < offs.count()) try hard.append(aa, an.pos);
    }
    // `hard = [h for h in hard if not any(sp.a < h < sp.b for sp in spans if sp.tl)]` (`engine.py:953`).
    {
        var w: usize = 0;
        for (hard.items) |h| {
            var inside = false;
            for (spans) |sp| {
                if (sp.tl != null and sp.a < h and h < sp.b) inside = true;
            }
            if (!inside) {
                hard.items[w] = h;
                w += 1;
            }
        }
        hard.items.len = w;
    }
    var protect: std.ArrayList(control.Range) = .empty;
    for (spans) |sp| {
        if (sp.dur != null or sp.pron != null or sp.say != null or sp.tl != null) try protect.append(aa, .{ .a = sp.a, .b = sp.b });
    }
    const cuts = control.splitSpans(aa, text, max_chars, hard.items, protect.items) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadUtf8 => return error.BadUtf8,
        else => return error.BadLayout,
    };

    const chunks = try aa.alloc(Chunk, cuts.len);
    for (cuts, 0..) |cut, k| {
        const a0 = cut.a;
        const b0 = cut.b;
        if (a0 >= b0 or b0 > offs.count()) return error.BadLayout;
        var local_spans: std.ArrayList(Span) = .empty;
        for (spans) |sp| {
            if (!(sp.a < b0 and sp.b > a0)) continue;
            try local_spans.append(aa, .{
                .a = offs.byteAt(@max(sp.a, a0)) - offs.byteAt(a0),
                .b = offs.byteAt(@min(sp.b, b0)) - offs.byteAt(a0),
                .dur = sp.dur,
                .rate = sp.rate,
                .emph = sp.emph,
                .pron = sp.pron,
                .say = sp.say,
                .tl = sp.tl,
            });
        }
        var local_pauses: std.ArrayList(Pause) = .empty;
        for (pauses) |q| {
            if ((a0 < q.pos and q.pos <= b0) or (q.pos == a0 and a0 == 0)) {
                try local_pauses.append(aa, .{ .pos = offs.byteAt(q.pos) - offs.byteAt(a0), .seconds = q.seconds });
            }
        }
        chunks[k] = .{
            .text = text[offs.byteAt(a0)..offs.byteAt(b0)],
            .at = offs.byteAt(a0),
            .spans = try local_spans.toOwnedSlice(aa),
            .pauses = try local_pauses.toOwnedSlice(aa),
        };
    }

    // The time line (`engine.py:980-987`): one segment per cue, and a leading one when the text starts before the
    // first cue.
    var segs: std.ArrayList(Layout.Segment) = .empty;
    var seg_pos: std.ArrayList(usize) = .empty;
    for (anchors, 0..) |an, j| {
        const nxt: ?f64 = if (j + 1 < anchors.len) anchors[j + 1].start else duration;
        const end: ?f64 = an.end orelse nxt;
        const window: ?f64 = if (end) |e| e - an.start else null;
        try segs.append(aa, .{ .start = an.start, .window = window });
        try seg_pos.append(aa, an.pos);
    }
    // `no speakable text` (`engine.py:955-956`): an anchored or punctuation-only text can plan to nothing.
    if (cuts.len == 0) return error.NoSpeakableText;
    if (anchors.len == 0 or anchors[0].pos > cuts[0].a) {
        const start: ?f64 = if (duration != null or anchors.len > 0) 0.0 else null;
        const window: ?f64 = if (anchors.len > 0) anchors[0].start else duration;
        try segs.insert(aa, 0, .{ .start = start, .window = window, .fill = anchors.len == 0 and duration != null });
        try seg_pos.insert(aa, 0, 0);
    }
    if (segs.items.len == 0) {
        try segs.append(aa, .{ .start = null, .window = null });
        try seg_pos.append(aa, 0);
    }

    for (chunks, 0..) |*c, k| {
        const cp = offs.cpAt(c.at) orelse return error.BadLayout;
        var best: usize = 0;
        for (seg_pos.items, 0..) |p, j| {
            if (p <= cp) best = j;
        }
        c.seg = best;
        c.first = k == 0 or chunks[k - 1].seg != best;
        const s = segs.items[best];
        c.start = s.start;
        c.lead = if (c.first and s.start != null and (anchors.len > 0 or duration == null)) 3 else null;
    }
    return .{ .arena = arena, .chunks = chunks, .segments = try segs.toOwnedSlice(aa) };
}

// ── the number reader's text pass (`reading/num_reader.py:39-127`) ──

pub const cjk_digits = [_]u21{ '零', '一', '二', '三', '四', '五', '六', '七', '八', '九' };

fn decimal(cp: u21) ?u8 {
    if (cp >= '0' and cp <= '9') return @intCast(cp - '0');
    if (cp >= 0xFF10 and cp <= 0xFF19) return @intCast(cp - 0xFF10);
    return null;
}

fn cpAt(s: []const u8, i: usize) struct { cp: u21, len: usize } {
    const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .cp = s[i], .len = 1 };
    if (i + n > s.len) return .{ .cp = s[i], .len = 1 };
    return .{ .cp = std.unicode.utf8Decode(s[i..][0..n]) catch s[i], .len = n };
}

/// `SENT = r'[^。！？!?\n]+[。！？!?\n]*'` (`num_reader.py:16`) as byte ranges: every match keeps the punctuation
/// that follows its body, and a leading run of punctuation is dropped, as `re.findall` drops it.
pub const Sentences = struct {
    text: []const u8,
    at: usize = 0,

    fn isEnd(cp: u21) bool {
        return cp == 0x3002 or cp == 0xFF01 or cp == 0xFF1F or cp == '!' or cp == '?' or cp == '\n';
    }

    pub fn next(self: *Sentences) ?[]const u8 {
        const t = self.text;
        var i = self.at;
        while (i < t.len) {
            const c = cpAt(t, i);
            if (!isEnd(c.cp)) break;
            i += c.len;
        }
        if (i >= t.len) {
            self.at = t.len;
            return null;
        }
        const start = i;
        while (i < t.len) {
            const c = cpAt(t, i);
            i += c.len;
            if (isEnd(c.cp)) break;
        }
        while (i < t.len) {
            const c = cpAt(t, i);
            if (!isEnd(c.cp)) break;
            i += c.len;
        }
        self.at = i;
        return t[start..i];
    }
};

/// One integer the head decides on: its byte range in the sentence and its digit count, capped at 8
/// (`num_reader.py:62-65`). `INT = r'(?<![\d.])\d{2,}(?![\d.%％]|\s*[%％])'`, and a run that starts with `0` is
/// left to the front end's rules (`:57`).
pub const Int = struct { start: usize, end: usize, digits: u8 };

pub fn ints(a: Allocator, sentence: []const u8) Error![]Int {
    var out: std.ArrayList(Int) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0; // byte
    while (i < sentence.len) {
        const c = cpAt(sentence, i);
        if (decimal(c.cp) == null) {
            i += c.len;
            continue;
        }
        var j = i;
        var n: usize = 0;
        var first: u8 = 0;
        while (j < sentence.len) {
            const d = cpAt(sentence, j);
            const v = decimal(d.cp) orelse break;
            if (n == 0) first = v;
            n += 1;
            j += d.len;
        }
        const before_ok = i == 0 or !(decimal(cpAt(sentence, i - cpPrevLen(sentence, i)).cp) != null or sentence[i - 1] == '.');
        var after_ok = true;
        if (j < sentence.len) {
            const d = cpAt(sentence, j);
            if (decimal(d.cp) != null or d.cp == '.' or d.cp == '%' or d.cp == 0xFF05) {
                after_ok = false;
            } else {
                var k = j;
                while (k < sentence.len) {
                    const s = cpAt(sentence, k);
                    if (!isSpaceCp(s.cp)) break;
                    k += s.len;
                }
                if (k < sentence.len) {
                    const s = cpAt(sentence, k);
                    if (s.cp == '%' or s.cp == 0xFF05) after_ok = false;
                }
            }
        }
        if (n >= 2 and first != 0 and before_ok and after_ok) {
            try out.append(a, .{ .start = i, .end = j, .digits = @intCast(@min(n, 8)) });
        }
        i = j;
    }
    return out.toOwnedSlice(a);
}

fn cpPrevLen(s: []const u8, i: usize) usize {
    var k: usize = 1;
    while (k < 4 and k <= i and (s[i - k] & 0xC0) == 0x80) k += 1;
    return k;
}

/// The digit-by-digit reading of one run (`num_reader.py:118-121`: `''.join(CARD[int(c)] ...)`) into `out`.
pub fn appendDigits(out: *std.ArrayList(u21), a: Allocator, sentence: []const u8, run: Int) Error!void {
    var i = run.start;
    while (i < run.end) {
        const c = cpAt(sentence, i);
        const v = decimal(c.cp) orelse return error.BadUtf8;
        try out.append(a, cjk_digits[v]);
        i += c.len;
    }
}

/// `NumberReader.__call__`'s text arithmetic once `decide` has answered: `digits[k]` is run `ints[k]`'s decision.
/// Returns the rewritten sentence.
pub fn rewriteSentence(a: Allocator, sentence: []const u8, chosen: []const bool) Error![]u8 {
    const runs = try ints(a, sentence);
    defer a.free(runs);
    if (runs.len != chosen.len) return error.BadLayout;
    var out: std.ArrayList(u21) = .empty;
    defer out.deinit(a);
    var cursor: usize = 0;
    for (runs, chosen) |run, digit| {
        if (!digit) continue;
        try appendCps(a, &out, sentence[cursor..run.start]);
        try appendDigits(&out, a, sentence, run);
        cursor = run.end;
    }
    try appendCps(a, &out, sentence[cursor..]);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(a);
    for (out.items) |cp| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
        try bytes.appendSlice(a, buf[0..n]);
    }
    return bytes.toOwnedSlice(a);
}

fn appendCps(a: Allocator, out: *std.ArrayList(u21), s: []const u8) Error!void {
    var it = (std.unicode.Utf8View.init(s) catch return error.BadUtf8).iterator();
    while (it.nextCodepoint()) |cp| try out.append(a, cp);
}

// ── the symbol fallbacks (`engine.py:718`) ──

/// `BASE_OF` (`nan/tl_phones.py:23`) in row arithmetic: a sandhi row `nan_u322..419` is the plain row 105 below it
/// (the 98 sandhi rows sit after the 122 plain ones).
pub fn tlBase(name: []const u8) ?u32 {
    const prefix = "nan_u";
    if (!std.mem.startsWith(u8, name, prefix) or name.len != prefix.len + 3) return null;
    const n = std.fmt.parseInt(u32, name[prefix.len..], 10) catch return null;
    if (n < 322 or n > 419) return null;
    return n - 105;
}

/// `english_stress.base`: a trailing stress digit dropped.
pub fn unstressed(name: []const u8) ?[]const u8 {
    if (name.len == 0) return null;
    const last = name[name.len - 1];
    if (last < '0' or last > '9') return null;
    return name[0 .. name.len - 1];
}

/// The symbol a model is given for one phone (`engine.py:718`): the phone itself, else its plain Tâi-lô row, else
/// its unstressed row. `null` means neither model has a row for it.
pub fn fallback(phone: []const u8, vocab: *const plan.Vocab) ?[]const u8 {
    if (vocab.get(phone) != null) return phone;
    if (tlBase(phone)) |row| {
        var buf: [8]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "nan_u{d:0>3}", .{row}) catch return null;
        // The map's own key: `buf` is this frame's.
        if (vocab.getEntry(name)) |e| return e.key_ptr.*;
        // The reference's `tl_base.get(x) or unstressed(x)` does not re-check the row; a pack that lacks it
        // would fail in `sequence`, so this file treats it as absent.
        return null;
    }
    if (unstressed(phone)) |u| if (vocab.get(u) != null) return u;
    return null;
}

// ── words to units (`engine.py:702-716`) ──

/// One word of a chunk as its front end answered it (`frontend.py:164`): its span in the *language model's* text
/// (bytes), its phones as renderer symbols, its language, and its token index against the chunk's prompt.
pub const Word = struct {
    span: [2]usize,
    phones: []const []const u8,
    lang: ?[]const u8 = null,
    token: u32,
};

pub const Assembly = struct {
    units: []plan.Unit,
    a: Allocator,

    pub fn deinit(self: *Assembly) void {
        self.a.free(self.units);
    }
};

/// `_prepare`'s loop (`engine.py:702-718`): one unit per phone, the word's token on each, the character span from
/// `char_of` (`:713-715`), and the two vocabularies' fallbacks. `text` is the chunk's text; `spoken_cps` are the
/// elements `SPOKEN` matches in it, in order (the reference's `chars`); `vowels` is `prosody.vowel_set`.
pub fn assemble(
    a: Allocator,
    text: []const u8,
    words: []const Word,
    vowels: []const []const u8,
    renderer: *const plan.Vocab,
    timing_vocab: *const plan.Vocab,
) Error!Assembly {
    var offs = try Offsets.build(a, text);
    defer offs.deinit();
    var out: std.ArrayList(plan.Unit) = .empty;
    errdefer out.deinit(a);
    // `chars = [i for i in range(a, b) if SPOKEN.match(text[i])]` per word (`engine.py:704`), in code points.
    var spoken_list: std.ArrayList(usize) = .empty;
    defer spoken_list.deinit(a);
    var k: usize = 0;
    while (k < offs.count()) : (k += 1) {
        const cp = std.unicode.utf8Decode(text[offs.byteAt(k)..offs.byteAt(k + 1)]) catch return error.BadUtf8;
        if (spoken(cp)) try spoken_list.append(a, k);
    }

    for (words) |w| {
        // `Word.span` is code points (`engine.py:704`, `tokens_plan.bind`); every byte offset below comes from
        // `Offsets.byteAt`, never from `cpAt` (which is byte -> code point).
        if (w.span[0] >= w.span[1] or w.span[1] > offs.count()) return error.BadLayout;
        const ca = w.span[0];
        const cb = w.span[1];
        var chars: std.ArrayList(usize) = .empty;
        defer chars.deinit(a);
        for (spoken_list.items) |cp| {
            if (cp >= ca and cp < cb) try chars.append(a, cp);
        }
        const syl = control.syllabify(a, w.phones, vowels) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.BadUtf8 => return error.BadUtf8,
            else => return error.BadLayout,
        };
        defer a.free(syl);
        var max_syl: i64 = -1;
        for (syl) |s| max_syl = @max(max_syl, s);
        const exact = @as(usize, @intCast(max_syl + 1)) == chars.items.len;
        for (w.phones, syl) |phone, s| {
            const symbol = fallback(phone, renderer) orelse {
                std.debug.print("[tts_bluemagpie_v2] frontend: the renderer has no row for {s}\n", .{phone});
                return error.UnknownUnit;
            };
            const tname = fallback(phone, timing_vocab) orelse {
                std.debug.print("[tts_bluemagpie_v2] frontend: the timing model has no row for {s}\n", .{phone});
                return error.UnknownUnit;
            };
            var char_a: usize = undefined;
            var char_b: usize = undefined;
            if (exact and s >= 0) {
                const cp = chars.items[@intCast(s)];
                char_a = offs.byteAt(cp);
                char_b = offs.byteAt(cp + 1);
            } else {
                char_a = offs.byteAt(w.span[0]);
                char_b = offs.byteAt(w.span[1]);
            }
            try out.append(a, .{
                .symbol = symbol,
                .timing = tname,
                .token = w.token,
                .word_end = false,
                .char_a = @intCast(char_a),
                .char_b = @intCast(char_b),
            });
        }
    }
    const units = try out.toOwnedSlice(a);
    for (units, 0..) |u, i| {
        units[i].word_end = i + 1 == units.len or units[i + 1].token != u.token;
    }
    return .{ .units = units, .a = a };
}

// ── tests ──

const testing = std.testing;
const fxm = @import("fixture.zig");

fn fixturePath() ?[:0]const u8 {
    const raw = std.c.getenv("BLUEMAGPIE_V2_FRONTEND_FIXTURE") orelse return null;
    return std.mem.span(raw);
}

test "tts_bluemagpie_v2 frontend_plan: an anchored text with nothing to speak is refused, not indexed" {
    var diag: control.Diag = .{};
    defer diag.deinit(testing.allocator);
    var parsed = try control.parse(testing.allocator, "{@0-1s}!!!", .{ .latin = true, .diag = &diag });
    defer parsed.deinit();
    try testing.expectError(error.NoSpeakableText, layout(testing.allocator, parsed.text, parsed.spans, parsed.pauses, parsed.anchors, 60, null));
}

test "tts_bluemagpie_v2 frontend_plan: the tag, the Tâi-lô marker and the symbol fallbacks" {
    try testing.expectEqual(@as(?usize, 8), tagEnd("[台語]你好"));
    try testing.expectEqual(@as(?usize, 10), tagEnd("  [台語] 你好"));
    try testing.expect(tagEnd("[台語") == null);
    try testing.expect(tlMark("好]{台:to-siā}"));
    try testing.expect(tlMark("好]{tl:to1}"));
    try testing.expect(tlMark("好]{臺羅:tai5}"));
    try testing.expect(!tlMark("好]{2.5s}"));
    try testing.expect(!tlMark("好]{hang2}"));
    try testing.expectEqual(@as(?u32, 217), tlBase("nan_u322"));
    try testing.expectEqual(@as(?u32, 314), tlBase("nan_u419"));
    try testing.expect(tlBase("nan_u321") == null);
    try testing.expectEqualStrings("en_AA", unstressed("en_AA1").?);
    try testing.expect(unstressed("a˥") == null);

    var v: plan.Vocab = .empty;
    defer v.deinit(testing.allocator);
    try v.put(testing.allocator, "nan_u217", 0);
    try v.put(testing.allocator, "en_AA", 1);
    try testing.expectEqualStrings("nan_u217", fallback("nan_u322", &v).?);
    try testing.expectEqualStrings("en_AA", fallback("en_AA1", &v).?);
    try testing.expect(fallback("x", &v) == null);
}

test "tts_bluemagpie_v2 frontend_plan: a fallback's name outlives the call that found it" {
    var v: plan.Vocab = .empty;
    defer v.deinit(testing.allocator);
    try v.put(testing.allocator, "nan_u217", 0);

    const name = fallback("nan_u322", &v).?;
    overwriteTheFrameBelow();
    try testing.expectEqualStrings("nan_u217", name);
}

/// Writes over the stack a returned call's frame occupied.
fn overwriteTheFrameBelow() void {
    var pad: [512]u8 = undefined;
    @memset(&pad, 0x55);
    std.mem.doNotOptimizeAway(&pad);
}

test "tts_bluemagpie_v2 frontend_plan: the number reader's integer scan and its sentences" {
    const a = testing.allocator;
    const runs = try ints(a, "2022 年有 3 個，118 萬，1.5 和 30% 還有 05。");
    defer a.free(runs);
    // 2022 and 118 qualify; 3 is one digit; 1.5 is a decimal; 30% carries a percent; 05 starts with 0.
    try testing.expectEqual(@as(usize, 2), runs.len);
    try testing.expectEqualStrings("2022", "2022 年有 3 個，118 萬，1.5 和 30% 還有 05。"[runs[0].start..runs[0].end]);
    try testing.expectEqualStrings("118", "2022 年有 3 個，118 萬，1.5 和 30% 還有 05。"[runs[1].start..runs[1].end]);
    try testing.expectEqual(@as(u8, 4), runs[0].digits);

    var s = Sentences{ .text = "。一二。三四" };
    try testing.expectEqualStrings("一二。", s.next().?);
    try testing.expectEqualStrings("三四", s.next().?);
    try testing.expect(s.next() == null);

    const got = try rewriteSentence(a, "第 2022 年", &.{true});
    defer a.free(got);
    try testing.expectEqualStrings("第 二零二二 年", got);
}

test "tts_bluemagpie_v2 frontend_plan: assemble maps words to phones, characters and word ends" {
    const a = testing.allocator;
    var renderer: plan.Vocab = .empty;
    defer renderer.deinit(a);
    var timing: plan.Vocab = .empty;
    defer timing.deinit(a);
    for ([_][]const u8{ "n", "i˨˩˦", "m̩˧", "en_AA", "en_AA1", "<silence>" }, 0..) |s, i| {
        try renderer.put(a, s, @intCast(i));
        try timing.put(a, s, @intCast(i));
    }
    const vowels = [_][]const u8{"i˨˩˦"};
    const words = [_]Word{
        .{ .span = .{ 0, 1 }, .phones = &.{ "n", "i˨˩˦" }, .token = 4 },
    };
    var assembly = try assemble(a, "你", &words, &vowels, &renderer, &timing);
    defer assembly.deinit();
    try testing.expectEqual(@as(usize, 2), assembly.units.len);
    try testing.expectEqualStrings("n", assembly.units[0].symbol);
    try testing.expectEqualStrings("i˨˩˦", assembly.units[1].symbol);
    try testing.expect(assembly.units[1].word_end);
    try testing.expectEqual(@as(u32, 0), assembly.units[1].char_a);
    try testing.expectEqual(@as(u32, 3), assembly.units[1].char_b);

    // A sandhi row the renderer lacks falls back to its plain row; a phone neither has is refused.
    const word2 = [_]Word{.{ .span = .{ 0, 1 }, .phones = &.{"n"}, .token = 1 }};
    var one = try assemble(a, "你", &word2, &vowels, &renderer, &timing);
    defer one.deinit();
    try testing.expectEqualStrings("n", one.units[0].symbol);
    const bad = [_]Word{.{ .span = .{ 0, 1 }, .phones = &.{"q"}, .token = 1 }};
    try testing.expectError(error.UnknownUnit, assemble(a, "你", &bad, &vowels, &renderer, &timing));
}

// The fixture's layout cases: text, max_chars, duration, and the reference's chunks.
test "tts_bluemagpie_v2 frontend_plan: the layout is the fixture's" {
    const path = fixturePath() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fixture = try fxm.Fixture.open(a, path);
    defer fixture.deinit();
    const cases = (try fxm.Fixture.at(fixture.root, "layout")).array.items;
    try testing.expect(cases.len >= 30);
    for (cases) |case| {
        const text = case.object.get("text").?.string;
        const max_chars: usize = switch (case.object.get("max_chars").?) {
            .integer => |i| @intCast(i),
            .float => |x| @intFromFloat(x),
            else => return error.BadFixture,
        };
        const duration: ?f64 = if (case.object.get("duration")) |d| switch (d) {
            .null => null,
            .float => |x| x,
            else => null,
        } else null;
        var diag: control.Diag = .{};
        defer diag.deinit(a);
        var parsed = try control.parse(a, text, .{ .latin = true, .diag = &diag });
        defer parsed.deinit();
        var lay = try layout(a, parsed.text, parsed.spans, parsed.pauses, parsed.anchors, max_chars, duration);
        defer lay.deinit();
        const want = case.object.get("chunks").?.array.items;
        try testing.expectEqual(want.len, lay.chunks.len);
        for (want, lay.chunks) |w, got| {
            const ws = w.object.get("text").?.string;
            try testing.expectEqualStrings(ws, got.text);
            const wlead = w.object.get("lead");
            try testing.expectEqual(@as(?u32, if (wlead != null and wlead.? != .null) @intCast(wlead.?.integer) else null), got.lead);
            const wfirst = switch (w.object.get("first").?) {
                .bool => |b| b,
                .integer => |i| i != 0,
                else => return error.BadFixture,
            };
            try testing.expectEqual(wfirst, got.first);
            const wstart = w.object.get("start");
            const start: ?f64 = if (wstart != null and wstart.? != .null) wstart.?.float else null;
            try testing.expectEqual(start, got.start);
            const wp = w.object.get("pauses").?.array.items;
            try testing.expectEqual(wp.len, got.pauses.len);
            for (wp, got.pauses) |x, gq| {
                try testing.expectEqual(@as(usize, @intCast(x.array.items[0].integer)), gq.pos);
                try testing.expectEqual(x.array.items[1].float, gq.seconds);
            }
            const ws2 = w.object.get("spans").?.array.items;
            try testing.expectEqual(ws2.len, got.spans.len);
            for (ws2, got.spans) |x, gs| {
                try testing.expectEqual(@as(usize, @intCast(x.object.get("a").?.integer)), gs.a);
                try testing.expectEqual(@as(usize, @intCast(x.object.get("b").?.integer)), gs.b);
            }
        }
    }
}
