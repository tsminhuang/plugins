//! The deterministic text side of the renderer, ported from OpenFormosa/BlueMagpie-TTS-v2 at 458703a485.
//!
//! `renderer-v5/control.py`: the inline control markup (`control.py:3-21`), `normalise_plain` (`control.py:35-42`),
//! `parse` and its attribute helper (`control.py:45-128`), `split_spans` (`control.py:131-146`) and `plan_chunk`
//! (`control.py:149-212`) with its constants (`control.py:27-28`). `renderer-v5/prosody.py`: `vowel_set` (`15-18`),
//! `syllabify` (`21-45`), `elastic_fit` (`53-80`).
//! `renderer-v5/engine.py`: `READ_AS` and `zh_text` (`91,313-319`), `lock_tempo` (`642-661`), the variance `spread`
//! (`731-733`) and the odd-tick patch (`759-760`). `reading/num_reader.py:39-54`: the number-reading rules that stand
//! ahead of the frozen head. `renderer-v5/mfa_frontend.py:42-92`: the integer reading lattice. `reading/num_pairs.py:4-63`:
//! the Taiwan Mandarin cardinal and the digit-by-digit spelling.
//!
//! What the reference takes from a gated table is an argument here: `elasticity` per phone (`tables/phone_stats.json`
//! via `prosody.py:48-50`), `Tempo.tmu`, `Tempo.tau_fit` and `Tempo.pi_fit` (`tables/logdur_v7.json`, `engine.py:213,222`).
//! What needs the Barbet head (`num_reader.py:56-68`) or the segmenter is not here: `rules` is the rule half of
//! `NumberReader.__call__`, and `integer_readings` is the lattice the reading choice selects from.
//!
//! Errors carry the reference's own wording (`MarkupError` and `UnsupportedInput`) in `Diag`, so the plugin can refuse
//! by name; `Diag.code` names the raising site.

const std = @import("std");

pub const Error = error{ Refused, OutOfMemory, BadUtf8, BadFixture, BadArgument };

/// The reference `raise` sites, one code each.
pub const Code = enum {
    /// `control.py:103`: `"]" must close a "[" and be followed by {attributes}`
    must_close,
    /// `control.py:105`
    empty_span,
    /// `control.py:110`
    standalone,
    /// `control.py:121`
    unclosed,
    /// `control.py:124`
    cue_times,
    /// `control.py:127`
    pron_overlap,
    /// `control.py:79`
    unknown_attr,
    /// `control.py:83`
    no_tailo,
    /// `control.py:81`
    bad_duration,
    /// `control.py:40`
    latin,
    /// `mfa_frontend.py:44`
    cardinal_bound,
    /// `mfa_frontend.py:78`
    digits_bound,
    /// `mfa_frontend.py:76`: a character `unicodedata.decimal` cannot read
    digits_not_decimal,
};

/// The reference's exception text, and which site raised it.
pub const Diag = struct {
    code: Code = .must_close,
    message: []u8 = &.{},

    pub fn deinit(self: *Diag, a: std.mem.Allocator) void {
        if (self.message.len != 0) a.free(self.message);
        self.message = &.{};
    }
};

fn refuse(a: std.mem.Allocator, diag: ?*Diag, code: Code, message: []const u8) Error {
    if (diag) |d| {
        d.code = code;
        d.message = a.dupe(u8, message) catch return error.OutOfMemory;
    }
    return error.Refused;
}

fn refuseFmt(a: std.mem.Allocator, diag: ?*Diag, code: Code, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| {
        d.code = code;
        d.message = std.fmt.allocPrint(a, fmt, args) catch return error.OutOfMemory;
    }
    return error.Refused;
}

// ── constants ──

pub const cjk_digits = [_][]const u8{ "零", "一", "二", "三", "四", "五", "六", "七", "八", "九" };
pub const cjk_digit_cps = [_]u21{ 0x96F6, 0x4E00, 0x4E8C, 0x4E09, 0x56DB, 0x4E94, 0x516D, 0x4E03, 0x516B, 0x4E5D };
pub const zero_cp: u21 = 0x96F6;
const zhuyin = "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦˊˇˋ˙";

/// `control.py:27`: how much longer an emphasised syllable is.
pub const emph_scale = [3]f64{ 1.0, 1.25, 1.5 };
/// `control.py:28`: pauses absorb more of a stretch, and the pause opened at a comma.
pub const pause_elasticity: f64 = 2.0;
pub const comma_pause: f64 = 12.0;

/// `prosody.py:10-12`.
pub const SIL = "<silence>";
const tone = "˥˦˧˨˩";
const coda = [_][]const u8{ "n", "ŋ", "ɻ" };

/// `engine.py:91`: characters the Mandarin front end reads wrongly, shown to it as another character of the same length.
pub const read_as = [_][2]u21{.{ 0x5538, 0x5FF5 }}; // 唸 -> 念

pub const Range = struct { a: usize, b: usize };

// ── utf8 ──

const Cp = struct { cp: u21, len: usize };

fn cpAt(s: []const u8, i: usize) Cp {
    const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return .{ .cp = s[i], .len = 1 };
    if (i + n > s.len) return .{ .cp = s[i], .len = 1 };
    return .{ .cp = std.unicode.utf8Decode(s[i..][0..n]) catch s[i], .len = n };
}

fn decodeAll(a: std.mem.Allocator, s: []const u8) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var it = (std.unicode.Utf8View.init(s) catch return error.BadUtf8).iterator();
    while (it.nextCodepoint()) |cp| try out.append(a, cp);
    return out.toOwnedSlice(a);
}

fn encodeAll(a: std.mem.Allocator, cps: []const u21) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var buf: [4]u8 = undefined;
    for (cps) |cp| {
        const n = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
        try out.appendSlice(a, buf[0..n]);
    }
    return out.toOwnedSlice(a);
}

fn appendStr(a: std.mem.Allocator, out: *std.ArrayList(u21), s: []const u8) Error!void {
    var it = std.unicode.Utf8View.init(s) catch return error.BadUtf8;
    var i = it.iterator();
    while (i.nextCodepoint()) |cp| try out.append(a, cp);
}

fn appendDigit(a: std.mem.Allocator, out: *std.ArrayList(u21), d: u8) Error!void {
    try out.append(a, cjk_digit_cps[d]);
}

fn isAsciiDigit(cp: u21) bool {
    return cp >= '0' and cp <= '9';
}

/// Python's `\s` over `str`: the ASCII set plus the Unicode spaces a text can carry.
fn isSpace(cp: u21) bool {
    return switch (cp) {
        ' ', 0x09...0x0D, 0x1C...0x1F, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn inZhuyin(cp: u21) bool {
    var it = std.unicode.Utf8View.initUnchecked(zhuyin).iterator();
    while (it.nextCodepoint()) |c| if (c == cp) return true;
    return false;
}

// ── normalise_plain (control.py:35-42) ──

/// `\d` of `re` on `str` as far as Chinese text carries it: ASCII and the fullwidth forms NFKC folds to them.
/// Other decimal scripts (the reference's `\d` accepts every Nd block) are read as text.
fn decimalOf(cp: u21) ?u8 {
    if (cp >= '0' and cp <= '9') return @intCast(cp - '0');
    if (cp >= 0xFF10 and cp <= 0xFF19) return @intCast(cp - 0xFF10);
    return null;
}

fn digitRunEnd(cps: []const u21, i: usize) usize {
    var j = i;
    while (j < cps.len and decimalOf(cps[j]) != null) j += 1;
    return j;
}

fn percentLen(cps: []const u21, i: usize) usize {
    if (i < cps.len and cps[i] == '%') return 1;
    if (i < cps.len and cps[i] == 0xFF05) return 1;
    return 0;
}

fn skipSpaceCps(cps: []const u21, i: usize) usize {
    var k = i;
    while (k < cps.len and isSpace(cps[k])) k += 1;
    return k;
}

/// `(\d+)\.(\d+)\s*[%％]` -> `百分之<g1>點<digits>` (`control.py:37`).
fn subDecimalPercent(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        if (decimalOf(in[i]) != null) {
            const j = digitRunEnd(in, i);
            if (j < in.len and in[j] == '.') {
                const k = digitRunEnd(in, j + 1);
                if (k > j + 1) {
                    const m = skipSpaceCps(in, k);
                    const pct = percentLen(in, m);
                    if (pct != 0) {
                        try appendStr(a, &out, "百分之");
                        try out.appendSlice(a, in[i..j]);
                        try appendStr(a, &out, "點");
                        for (in[j + 1 .. k]) |cp| try appendDigit(a, &out, decimalOf(cp).?);
                        i = m + pct;
                        continue;
                    }
                }
            }
        }
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `(\d+)\s*[%％]` -> `百分之<g1>` (`control.py:38`).
fn subPercent(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        if (decimalOf(in[i]) != null) {
            const j = digitRunEnd(in, i);
            const m = skipSpaceCps(in, j);
            const pct = percentLen(in, m);
            if (pct != 0) {
                try appendStr(a, &out, "百分之");
                try out.appendSlice(a, in[i..j]);
                i = m + pct;
                continue;
            }
        }
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `(\d+)\.(\d+)` -> `<g1>點<digits>` (`control.py:39`).
fn subDecimal(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        if (decimalOf(in[i]) != null) {
            const j = digitRunEnd(in, i);
            if (j < in.len and in[j] == '.') {
                const k = digitRunEnd(in, j + 1);
                if (k > j + 1) {
                    try out.appendSlice(a, in[i..j]);
                    try appendStr(a, &out, "點");
                    for (in[j + 1 .. k]) |cp| try appendDigit(a, &out, decimalOf(cp).?);
                    i = k;
                    continue;
                }
            }
        }
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

fn firstLatin(cps: []const u21) ?usize {
    for (cps, 0..) |cp, i| {
        if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return i;
    }
    return null;
}

/// `control.py:35-42`: percentages and decimals become Mandarin, Latin is refused unless `latin`, newlines become `。`.
pub fn normalisePlain(a: std.mem.Allocator, text: []const u8, latin: bool, diag: ?*Diag) Error![]u8 {
    const t0 = try decodeAll(a, text);
    const t1 = try subDecimalPercent(a, t0);
    const t2 = try subPercent(a, t1);
    const t3 = try subDecimal(a, t2);
    if (!latin) {
        if (firstLatin(t3)) |at| {
            const end = @min(t3.len, at + 60); // `text[:60]`, by characters
            return refuseFmt(a, diag, .latin, "Latin letters are not supported (the renderer was trained on Taiwan Mandarin only): {s}", .{try encodeAll(a, t3[0..end])});
        }
    }
    var out: std.ArrayList(u21) = .empty;
    for (t3) |cp| {
        if (cp == '\n') try appendStr(a, &out, "。") else try out.append(a, cp);
    }
    return encodeAll(a, out.items);
}

// ── parse (control.py:45-128) ──

pub const Span = struct {
    a: usize,
    b: usize,
    dur: ?f64 = null,
    rate: ?f64 = null,
    emph: u8 = 0,
    pron: ?[]const []const u8 = null,
    say: ?[]const u8 = null,
    tl: ?[]const u8 = null,
};

pub const Pause = struct { pos: usize, seconds: f64 };
pub const Anchor = struct { pos: usize, start: f64, end: ?f64 = null };

const Attrs = struct {
    dur: ?f64 = null,
    rate: ?f64 = null,
    emph: u8 = 0,
    pron: ?[]const []const u8 = null,
    say: ?[]const u8 = null,
    tl: ?[]const u8 = null,
};

fn isSepCp(cp: u21) bool {
    return isSpace(cp) or cp == ',' or cp == 0xFF0C;
}

fn nextToken(s: []const u8, i: *usize) ?[]const u8 {
    while (i.* < s.len) {
        const c = cpAt(s, i.*);
        if (!isSepCp(c.cp)) break;
        i.* += c.len;
    }
    if (i.* >= s.len) return null;
    const start = i.*;
    while (i.* < s.len) {
        const c = cpAt(s, i.*);
        if (isSepCp(c.cp)) break;
        i.* += c.len;
    }
    return s[start..i.*];
}

/// `\d+(\.\d+)?s`: the body without the `s` (`control.py:65`).
fn numberRunEnd(tok: []const u8, i: usize) usize {
    var j = i;
    while (j < tok.len) {
        const c = cpAt(tok, j);
        if (decimalOf(c.cp) == null) break;
        j += c.len;
    }
    return j;
}

fn durationBody(tok: []const u8) ?[]const u8 {
    var j = numberRunEnd(tok, 0);
    if (j == 0) return null;
    if (j < tok.len and tok[j] == '.') {
        const k = numberRunEnd(tok, j + 1);
        if (k == j + 1) return null;
        j = k;
    }
    if (j + 1 != tok.len or tok[j] != 's') return null;
    return tok[0..j];
}

/// `x\d+(\.\d+)?`: the body without the `x` (`control.py:67`).
fn rateBody(tok: []const u8) ?[]const u8 {
    if (tok.len < 2 or tok[0] != 'x') return null;
    var j = numberRunEnd(tok, 1);
    if (j == 1) return null;
    if (j < tok.len and tok[j] == '.') {
        const k = numberRunEnd(tok, j + 1);
        if (k == j + 1) return null;
        j = k;
    }
    if (j != tok.len) return null;
    return tok[1..];
}

/// `float(tok)` of the reference: the decimal digits `\d` accepts here, folded to ASCII for the parser.
fn parseNumber(tok: []const u8) ?f64 {
    var buf: [64]u8 = undefined;
    var n: usize = 0;
    var i: usize = 0;
    while (i < tok.len) {
        const c = cpAt(tok, i);
        const ch: u8 = if (c.cp == '.') '.' else if (decimalOf(c.cp)) |d| '0' + d else return null;
        if (n >= buf.len) return null;
        buf[n] = ch;
        n += 1;
        i += c.len;
    }
    return std.fmt.parseFloat(f64, buf[0..n]) catch null;
}

fn emphOf(tok: []const u8) ?u8 {
    const one = [_][]const u8{ "重", "!", "！", "emph" };
    const two = [_][]const u8{ "重重", "!!", "！！", "emph2" };
    for (one) |t| {
        if (std.mem.eql(u8, tok, t)) return 1;
    }
    for (two) |t| {
        if (std.mem.eql(u8, tok, t)) return 2;
    }
    return null;
}

/// The tokens that stop a Tâi-lô reading (`control.py:60`).
fn isAttrLike(tok: []const u8) bool {
    if (durationBody(tok) != null or rateBody(tok) != null or emphOf(tok) != null) return true;
    return tok.len > 1 and tok[0] == '=';
}

/// `(?:台羅|台|臺羅|臺|tl)[:：]`, returning what follows (`control.py:58`).
fn tailoRest(tok: []const u8) ?[]const u8 {
    const prefixes = [_][]const u8{ "台羅", "台", "臺羅", "臺", "tl" };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, tok, p)) {
            const rest = tok[p.len..];
            if (std.mem.startsWith(u8, rest, ":")) return rest[1..];
            if (std.mem.startsWith(u8, rest, "：")) return rest[3..];
            return null;
        }
    }
    return null;
}

/// `[a-zü:]+[0-5]` (`control.py:73`).
fn isPinyin(tok: []const u8) bool {
    if (tok.len == 0) return false;
    var it = std.unicode.Utf8View.init(tok) catch return false;
    var i = it.iterator();
    var last: ?u21 = null;
    while (i.nextCodepoint()) |cp| {
        if (last) |l| {
            const ok = (l >= 'a' and l <= 'z') or l == ':' or l == 0xFC;
            if (!ok) return false;
        }
        last = cp;
    }
    const l = last.?;
    return l >= '0' and l <= '5';
}

fn allZhuyin(tok: []const u8) bool {
    if (tok.len == 0) return false;
    var it = std.unicode.Utf8View.init(tok) catch return false;
    var i = it.iterator();
    while (i.nextCodepoint()) |cp| if (!inZhuyin(cp)) return false;
    return true;
}

fn joinTokens(a: std.mem.Allocator, toks: []const []const u8) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (toks, 0..) |t, i| {
        if (i != 0) try out.append(a, ' ');
        try out.appendSlice(a, t);
    }
    return out.toOwnedSlice(a);
}

/// `_attrs` (`control.py:53-83`).
fn parseAttrs(a: std.mem.Allocator, body: []const u8, diag: ?*Diag) Error!Attrs {
    var out = Attrs{};
    var pron: std.ArrayList([]const u8) = .empty;
    var tl: ?std.ArrayList([]const u8) = null;
    var i: usize = 0;
    while (nextToken(body, &i)) |tok| {
        if (tailoRest(tok)) |rest| {
            tl = .empty;
            if (rest.len != 0) try tl.?.append(a, rest);
            continue;
        }
        if (tl != null and !isAttrLike(tok)) {
            try tl.?.append(a, tok);
            continue;
        }
        if (tok.len > 1 and tok[0] == '=') {
            out.say = tok[1..];
        } else if (durationBody(tok)) |b| {
            out.dur = parseNumber(b) orelse return refuseFmt(a, diag, .bad_duration, "bad duration / rate in {{{s}}}", .{body});
        } else if (rateBody(tok)) |b| {
            out.rate = parseNumber(b) orelse return refuseFmt(a, diag, .bad_duration, "bad duration / rate in {{{s}}}", .{body});
        } else if (emphOf(tok)) |e| {
            out.emph = e;
        } else if (isPinyin(tok) or allZhuyin(tok)) {
            try pron.append(a, tok);
        } else {
            return refuseFmt(a, diag, .unknown_attr, "unknown attribute '{s}' in {{{s}}}", .{ tok, body });
        }
    }
    if (pron.items.len != 0) out.pron = try pron.toOwnedSlice(a);
    if (tl) |list| {
        if (list.items.len == 0) return refuseFmt(a, diag, .no_tailo, "no Tâi-lô after 台: in {{{s}}}", .{body});
        out.tl = try joinTokens(a, list.items);
    }
    if ((out.dur != null and out.dur.? <= 0) or (out.rate != null and !(out.rate.? >= 0.3 and out.rate.? <= 3)))
        return refuseFmt(a, diag, .bad_duration, "bad duration / rate in {{{s}}}", .{body});
    return out;
}

pub const Parsed = struct {
    arena: std.heap.ArenaAllocator,
    text: []const u8,
    spans: []const Span,
    pauses: []const Pause,
    anchors: []const Anchor,

    pub fn deinit(self: *Parsed) void {
        self.arena.deinit();
    }
};

/// A plain-text rewrite on its way into `Parsed.text` (`control.py:86-87`: `pre`, then `normalise_plain`, `rewrite`).
pub const Hook = struct {
    ctx: ?*anyopaque = null,
    apply: *const fn (ctx: ?*anyopaque, a: std.mem.Allocator, text: []const u8) Error![]u8,
};

pub const Options = struct {
    latin: bool = false,
    pre: ?Hook = null,
    rewrite: ?Hook = null,
    diag: ?*Diag = null,
};

const Standalone = struct { at: bool, start: f64, end: ?f64, next: usize };

fn numberValue(r: []const u21, from: usize, to: usize) ?f64 {
    var buf: [64]u8 = undefined;
    if (to - from > buf.len) return null;
    for (r[from..to], 0..) |cp, k| {
        buf[k] = if (cp == '.') '.' else if (decimalOf(cp)) |d| '0' + d else return null;
    }
    return std.fmt.parseFloat(f64, buf[0 .. to - from]) catch null;
}

fn scanNumber(r: []const u21, j: *usize) ?f64 {
    const from = j.*;
    var k = from;
    if (k >= r.len or decimalOf(r[k]) == null) return null;
    while (k < r.len and decimalOf(r[k]) != null) k += 1;
    if (k + 1 < r.len and r[k] == '.' and decimalOf(r[k + 1]) != null) {
        var m = k + 1;
        while (m < r.len and decimalOf(r[m]) != null) m += 1;
        k = m;
    }
    const v = numberValue(r, from, k) orelse return null;
    j.* = k;
    return v;
}

/// `\{(@?)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?s\}` matched at `i` (`control.py:108`).
fn scanStandalone(r: []const u21, i: usize) ?Standalone {
    var j = i + 1;
    var at = false;
    if (j < r.len and r[j] == '@') {
        at = true;
        j += 1;
    }
    const start = scanNumber(r, &j) orelse return null;
    var end: ?f64 = null;
    if (j < r.len and r[j] == '-') {
        var k = j + 1;
        end = scanNumber(r, &k) orelse return null;
        j = k;
    }
    if (j + 1 >= r.len or r[j] != 's' or r[j + 1] != '}') return null;
    return .{ .at = at, .start = start, .end = end, .next = j + 2 };
}

pub fn parse(a: std.mem.Allocator, raw: []const u8, opt: Options) Error!Parsed {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const ar = arena.allocator();

    const r = try decodeAll(ar, raw);
    var text: std.ArrayList(u21) = .empty;
    var spans: std.ArrayList(Span) = .empty;
    var pauses: std.ArrayList(Pause) = .empty;
    var anchors: std.ArrayList(Anchor) = .empty;
    var stack: std.ArrayList(usize) = .empty;
    var buf: std.ArrayList(u21) = .empty;

    const F = struct {
        ar: std.mem.Allocator,
        text: *std.ArrayList(u21),
        buf: *std.ArrayList(u21),
        opt: Options,

        fn flush(self: @This()) Error!void {
            if (self.buf.items.len == 0) return;
            var s = try encodeAll(self.ar, self.buf.items);
            if (self.opt.pre) |h| s = try h.apply(h.ctx, self.ar, s);
            s = try normalisePlain(self.ar, s, self.opt.latin, self.opt.diag);
            if (self.opt.rewrite) |h| s = try h.apply(h.ctx, self.ar, s);
            const cps = try decodeAll(self.ar, s);
            try self.text.appendSlice(self.ar, cps);
            self.buf.clearRetainingCapacity();
        }
    };
    const f = F{ .ar = ar, .text = &text, .buf = &buf, .opt = opt };

    var i: usize = 0;
    while (i < r.len) {
        const c = r[i];
        if (c == '[') {
            try f.flush();
            try stack.append(ar, text.items.len);
            i += 1;
        } else if (c == ']') {
            if (i + 1 >= r.len or r[i + 1] != '{') return mustClose(ar, opt.diag, r, i);
            var j = i + 2;
            while (j < r.len and r[j] != '}' and r[j] != '{') j += 1;
            if (j >= r.len or r[j] != '}') return mustClose(ar, opt.diag, r, i);
            if (stack.items.len == 0) return mustClose(ar, opt.diag, r, i);
            try f.flush();
            const a0 = stack.items[stack.items.len - 1];
            stack.items.len -= 1;
            const b0 = text.items.len;
            if (b0 <= a0) return refuse(ar, opt.diag, .empty_span, "empty [] span");
            const body = try encodeAll(ar, r[i + 2 .. j]);
            const att = try parseAttrs(ar, body, opt.diag);
            try spans.append(ar, .{ .a = a0, .b = b0, .dur = att.dur, .rate = att.rate, .emph = att.emph, .pron = att.pron, .say = att.say, .tl = att.tl });
            i = j + 1;
        } else if (c == '{') {
            const m = scanStandalone(r, i) orelse return standaloneError(ar, opt.diag, r, i);
            if (m.end != null and !m.at) return standaloneError(ar, opt.diag, r, i);
            try f.flush();
            if (m.at) {
                try anchors.append(ar, .{ .pos = text.items.len, .start = m.start, .end = m.end });
            } else {
                try pauses.append(ar, .{ .pos = text.items.len, .seconds = m.start });
            }
            i = m.next;
        } else {
            try buf.append(ar, c);
            i += 1;
        }
    }
    try f.flush();
    if (stack.items.len != 0) return refuse(ar, opt.diag, .unclosed, "\"[\" without \"]{..}\"");

    var last: ?f64 = null;
    for (anchors.items) |an| {
        if (last) |l| if (!(an.start > l)) return refuse(ar, opt.diag, .cue_times, "cue times {@..s} must increase");
        if (an.end) |e| if (!(e > an.start)) return refuse(ar, opt.diag, .cue_times, "cue times {@..s} must increase");
        last = an.start;
    }
    for (spans.items, 0..) |s, si| {
        if (s.pron == null) continue;
        for (spans.items, 0..) |s2, sj| {
            if (sj == si or s2.pron == null) continue;
            if (s2.a < s.b and s.a < s2.b) return refuse(ar, opt.diag, .pron_overlap, "pronunciation spans must not overlap");
        }
    }

    const text_bytes = try encodeAll(ar, text.items);
    const span_slice = try spans.toOwnedSlice(ar);
    const pause_slice = try pauses.toOwnedSlice(ar);
    const anchor_slice = try anchors.toOwnedSlice(ar);
    const out = Parsed{ .arena = arena, .text = text_bytes, .spans = span_slice, .pauses = pause_slice, .anchors = anchor_slice };
    return out;
}

fn mustClose(a: std.mem.Allocator, diag: ?*Diag, r: []const u21, i: usize) Error {
    const lo = if (i > 10) i - 10 else 0;
    const hi = @min(r.len, i + 10);
    const detail = try encodeAll(a, r[lo..hi]);
    return refuseFmt(a, diag, .must_close, "\"]\" must close a \"[\" and be followed by {{attributes}}: {s}", .{detail});
}

fn standaloneError(a: std.mem.Allocator, diag: ?*Diag, r: []const u21, i: usize) Error {
    const hi = @min(r.len, i + 16);
    const detail = try encodeAll(a, r[i..hi]);
    return refuseFmt(a, diag, .standalone, "a standalone {{..}} must be a pause {{0.5s}} or a cue {{@3.2s}} / {{@3.2-5.0s}}: {s}", .{detail});
}

// ── split_spans (control.py:131-146) ──

fn isStrong(cp: u21) bool {
    return cp == 0x3002 or cp == 0xFF01 or cp == 0xFF1F or cp == '!' or cp == '?' or cp == 0xFF1B or cp == ';';
}

fn isWeak(cp: u21) bool {
    return cp == 0xFF0C or cp == 0x3001 or cp == ',' or cp == 0xFF1A or cp == ':';
}

fn isSpeakable(cp: u21) bool {
    return (cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= '0' and cp <= '9') or (cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z');
}

fn runEnds(a: std.mem.Allocator, cps: []const u21, comptime pred: fn (u21) bool) Error![]usize {
    var out: std.ArrayList(usize) = .empty;
    var i: usize = 0;
    while (i < cps.len) {
        if (pred(cps[i])) {
            var j = i;
            while (j < cps.len and pred(cps[j])) j += 1;
            try out.append(a, j);
            i = j;
        } else i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `control.py:131-146`: chunks of at most `max_chars`, cut after strong then weak punctuation, never inside a
/// protected span, always at a hard position; a chunk with nothing speakable is dropped.
pub fn splitSpans(a: std.mem.Allocator, text: []const u8, max_chars: usize, hard: []const usize, protect: []const Range) Error![]Range {
    const cps = try decodeAll(a, text);
    const n = cps.len;
    const strong = try runEnds(a, cps, isStrong);
    const weak = try runEnds(a, cps, isWeak);
    const ok = struct {
        fn f(c: usize, spans: []const Range) bool {
            for (spans) |s| {
                if (s.a < c and c < s.b) return false;
            }
            return true;
        }
    }.f;

    var ends: std.ArrayList(usize) = .empty;
    for (hard) |h| {
        if (h > 0 and h < n) try ends.append(a, h);
    }
    try ends.append(a, n);
    std.sort.insertion(usize, ends.items, {}, struct {
        fn less(_: void, x: usize, y: usize) bool {
            return x < y;
        }
    }.less);
    var u: usize = 0;
    for (ends.items) |e| {
        if (u == 0 or e != ends.items[u - 1]) {
            ends.items[u] = e;
            u += 1;
        }
    }
    ends.items.len = u;

    var out: std.ArrayList(Range) = .empty;
    var start: usize = 0;
    for (ends.items) |end| {
        var s = start;
        while (end - s > max_chars) {
            var c: ?usize = null;
            for (strong) |p| {
                if (p > s and p <= s + max_chars and p < end and ok(p, protect)) c = p;
            }
            if (c == null) {
                for (weak) |p| {
                    if (p > s and p <= s + max_chars and p < end and ok(p, protect)) c = p;
                }
            }
            if (c == null) {
                var p = s + max_chars;
                while (p < end) : (p += 1) {
                    if (ok(p, protect)) {
                        c = p;
                        break;
                    }
                }
            }
            const cc = c orelse end;
            if (cc >= end) break;
            try out.append(a, .{ .a = s, .b = cc });
            s = cc;
        }
        try out.append(a, .{ .a = s, .b = end });
        start = end;
    }
    var kept: std.ArrayList(Range) = .empty;
    for (out.items) |r| {
        for (cps[r.a..r.b]) |cp| {
            if (isSpeakable(cp)) {
                try kept.append(a, r);
                break;
            }
        }
    }
    return kept.toOwnedSlice(a);
}

// ── prosody (prosody.py) ──

fn stripTone(a: std.mem.Allocator, s: []const u8) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        const c = cpAt(s, i);
        const tone_cp = blk: {
            var it = std.unicode.Utf8View.initUnchecked(tone).iterator();
            while (it.nextCodepoint()) |t| if (t == c.cp) break :blk true;
            break :blk false;
        };
        if (!tone_cp) try out.appendSlice(a, s[i..][0..c.len]);
        i += c.len;
    }
    return out.toOwnedSlice(a);
}

fn hasTone(s: []const u8) bool {
    var i: usize = 0;
    while (i < s.len) {
        const c = cpAt(s, i);
        var it = std.unicode.Utf8View.initUnchecked(tone).iterator();
        while (it.nextCodepoint()) |t| if (t == c.cp) return true;
        i += c.len;
    }
    return false;
}

/// `prosody.py:15-18`: the symbols that can be a syllable nucleus, from the phone vocabulary.
pub fn vowelSet(a: std.mem.Allocator, vocab: []const []const u8) Error![]const []const u8 {
    var bases: std.ArrayList([]const u8) = .empty;
    defer {
        for (bases.items) |b| a.free(b);
        bases.deinit(a);
    }
    for (vocab) |s| {
        if (!hasTone(s)) continue;
        const base = try stripTone(a, s);
        errdefer a.free(base);
        try bases.append(a, base);
    }
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    for (vocab) |s| {
        const st = try stripTone(a, s);
        defer a.free(st);
        for (bases.items) |b| if (std.mem.eql(u8, b, st)) {
            try out.append(a, s);
            break;
        };
    }
    return out.toOwnedSlice(a);
}

fn contains(list: []const []const u8, s: []const u8) bool {
    for (list) |x| {
        if (std.mem.eql(u8, x, s)) return true;
    }
    return false;
}

/// `prosody.py:21-45`: syllable index per phone, -1 for `<silence>`; onset-maximal, `ŋ` always a coda.
pub fn syllabify(a: std.mem.Allocator, phones: []const []const u8, vowels: []const []const u8) Error![]i64 {
    const n = phones.len;
    const out = try a.alloc(i64, n);
    @memset(out, -1);
    var syl: i64 = -1;
    var i: usize = 0;
    while (i < n) {
        if (std.mem.eql(u8, phones[i], SIL)) {
            i += 1;
            continue;
        }
        var j = i;
        while (j < n and !std.mem.eql(u8, phones[j], SIL)) j += 1;
        var nuc: std.ArrayList(usize) = .empty;
        defer nuc.deinit(a);
        for (i..j) |k| {
            if (contains(vowels, phones[k])) try nuc.append(a, k);
        }
        if (nuc.items.len == 0) {
            syl += 1;
            for (i..j) |k| out[k] = syl;
        } else {
            var start = i;
            for (nuc.items, 0..) |k, ai| {
                syl += 1;
                var end = j;
                if (ai + 1 < nuc.items.len) {
                    const next = nuc.items[ai + 1];
                    const first = k + 1;
                    const cons_len = next - first;
                    var take: usize = 0;
                    if (cons_len != 0 and contains(&coda, phones[first]) and (cons_len >= 2 or std.mem.eql(u8, phones[first], "ŋ")))
                        take = 1;
                    end = k + 1 + take;
                }
                for (start..end) |k2| out[k2] = syl;
                start = end;
            }
        }
        i = j;
    }
    return out;
}

pub const Elastic = struct { dur: []i64, feasible: bool };

const KeyCtx = struct {
    frac: []const f64,
    desc: bool,

    fn less(ctx: KeyCtx, x: usize, y: usize) bool {
        return if (ctx.desc) ctx.frac[x] > ctx.frac[y] else ctx.frac[x] < ctx.frac[y];
    }
};

/// `prosody.py:53-80`: `d_i = natural_i * exp(λ * elasticity_i)` clipped to `[lo_i, hi_i]`, bisected so the sum
/// reaches `total`, then floored with a largest-remainder pass inside the bounds. Equal fractional parts are ordered by
/// index: numpy's tie order is its sort routine's, which differs by build and CPU.
pub fn elasticFit(a: std.mem.Allocator, natural_in: []const f64, elasticity: []const f64, lo: []const f64, hi: []const f64, total: i64) Error!Elastic {
    const n = natural_in.len;
    for ([_][]const f64{ elasticity, lo, hi }) |sl| {
        if (sl.len != n) return error.BadArgument;
    }
    const nat = try a.alloc(f64, n);
    const d = try a.alloc(f64, n);
    for (natural_in, nat) |x, *o| o.* = @max(x, 1e-3);

    var lo_sum: f64 = 0;
    var hi_sum: f64 = 0;
    for (lo) |x| lo_sum += x;
    for (hi) |x| hi_sum += x;
    const t: f64 = @floatFromInt(total);
    const feasible = lo_sum <= t and t <= hi_sum;

    const fill = struct {
        fn f(nat_: []const f64, e: []const f64, l: []const f64, h: []const f64, lam: f64, out: []f64) void {
            for (nat_, e, l, h, out) |x, ex, lx, hx, *o| o.* = @min(@max(x * @exp(lam * ex), lx), hx);
        }
    }.f;

    if (!feasible) {
        if (t < lo_sum) @memcpy(d, lo) else @memcpy(d, hi);
    } else {
        var lo_lam: f64 = -20.0;
        var hi_lam: f64 = 20.0;
        var it: usize = 0;
        while (it < 80) : (it += 1) {
            const m = (lo_lam + hi_lam) / 2;
            fill(nat, elasticity, lo, hi, m, d);
            var s: f64 = 0;
            for (d) |x| s += x;
            if (s < t) lo_lam = m else hi_lam = m;
        }
        fill(nat, elasticity, lo, hi, (lo_lam + hi_lam) / 2, d);
    }

    const r = try a.alloc(i64, n);
    for (d, lo, hi, r) |x, l, h, *o| {
        const fl: i64 = @intFromFloat(@floor(x));
        const lc: i64 = @intFromFloat(@ceil(l));
        const hc: i64 = @intFromFloat(@floor(h));
        o.* = @min(@max(fl, lc), hc);
    }
    var ok = feasible;
    if (feasible and n == 0) return .{ .dur = r, .feasible = feasible };
    if (feasible) {
        var sum: i64 = 0;
        for (r) |x| sum += x;
        var need: i64 = total - sum;
        const frac = try a.alloc(f64, n);
        for (d, frac) |x, *o| o.* = x - @floor(x);
        const order = try a.alloc(usize, n);
        for (order, 0..) |*o, k| o.* = k;
        std.sort.insertion(usize, order, KeyCtx{ .frac = frac, .desc = need > 0 }, KeyCtx.less);
        var k: usize = 0;
        while (need != 0 and k < 10 * n) : (k += 1) {
            const idx = order[k % n];
            const step: i64 = if (need > 0) 1 else -1;
            const v: f64 = @floatFromInt(r[idx] + step);
            if (lo[idx] <= v and v <= hi[idx]) {
                r[idx] += step;
                need -= step;
            }
        }
        ok = need == 0;
    }
    return .{ .dur = r, .feasible = ok };
}

// ── plan_chunk (control.py:149-212) ──

pub const PlanSpan = struct { idx: []const usize, dur: ?f64 = null, rate: ?f64 = null, emph: u8 = 0 };
pub const PlanPause = struct { k: i64, ticks: f64 };
pub const Fit = enum { fill, max };
pub const Infeasible = union(enum) { span: f64, total: i64 };

pub const Plan = struct {
    arena: std.heap.ArenaAllocator,
    dur: []i64,
    pause: []i64,
    stress: []i64,
    natural_ticks: f64,
    ticks: i64,
    infeasible: []const Infeasible,

    pub fn deinit(self: *Plan) void {
        self.arena.deinit();
    }
};

/// Python's `round` on a float: half to even.
fn roundEven(x: f64) f64 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1;
    if (diff < 0.5) return f;
    return if (@mod(f, 2.0) == 0.0) f else f + 1;
}

fn roundEvenInt(x: f64) i64 {
    return @intFromFloat(roundEven(x));
}

const FitCtx = struct {
    a: std.mem.Allocator,
    d: []f64,
    p: []f64,
    fixed_d: []bool,
    fixed_p: []bool,
    elasticity: []const f64,
    punct_after: []const bool,

    fn sumOf(_: @This(), vals: []const f64, which: []const bool, idx: []const usize) f64 {
        var s: f64 = 0;
        for (idx) |i| {
            if (which[i]) s += vals[i];
        }
        return s;
    }

    fn run(self: @This(), all_d: []const usize, all_p: []const usize, di_in: []const usize, pi_in: []const usize, target: i64) Error!bool {
        const a = self.a;
        var rest: f64 = @floatFromInt(target);
        rest -= self.sumOf(self.d, self.fixed_d, all_d);
        rest -= self.sumOf(self.p, self.fixed_p, all_p);

        var di: std.ArrayList(usize) = .empty;
        for (di_in) |i| {
            if (!self.fixed_d[i]) try di.append(a, i);
        }
        var pi: std.ArrayList(usize) = .empty;
        for (pi_in) |i| {
            if (!self.fixed_p[i]) try pi.append(a, i);
        }

        var sd: f64 = 0;
        for (di.items) |i| sd += self.d[i];
        var sp: f64 = 0;
        for (pi.items) |i| sp += self.p[i];
        const nat = sd + sp;
        if (nat > 0 and rest / nat > 1.25) {
            for (pi.items) |i| {
                if (self.p[i] == 0 and i >= 1 and self.punct_after[i - 1]) self.p[i] = comma_pause;
            }
        }
        var act: std.ArrayList(usize) = .empty;
        for (pi.items) |i| {
            if (self.p[i] > 0) try act.append(a, i);
        }

        var ok = false;
        var r: []i64 = &.{};
        var it: usize = 0;
        while (it < 4) : (it += 1) {
            const n = di.items.len + act.items.len;
            const x = try a.alloc(f64, n);
            const e = try a.alloc(f64, n);
            const lo = try a.alloc(f64, n);
            const hi = try a.alloc(f64, n);
            for (di.items, 0..) |i, k| {
                x[k] = self.d[i];
                e[k] = self.elasticity[i];
                lo[k] = @max(2.0, 0.35 * self.d[i]);
                hi[k] = @max(4.0 * self.d[i], self.d[i] + 4.0);
            }
            for (act.items, 0..) |i, j| {
                const k = di.items.len + j;
                x[k] = self.p[i];
                e[k] = pause_elasticity;
                lo[k] = 0.0;
                hi[k] = @max(6.0 * self.p[i], 150.0);
            }
            const res = try elasticFit(a, x, e, lo, hi, roundEvenInt(rest));
            r = res.dur;
            ok = res.feasible;

            var tiny: std.ArrayList(usize) = .empty;
            for (act.items, 0..) |_, j| {
                const v = r[di.items.len + j];
                if (v > 0 and v < 3) try tiny.append(a, j);
            }
            if (tiny.items.len == 0) break;
            for (tiny.items) |j| self.p[act.items[j]] = 0;
            var next: std.ArrayList(usize) = .empty;
            for (act.items) |i| {
                if (self.p[i] > 0) try next.append(a, i);
            }
            act = next;
        }
        for (di.items, 0..) |i, j| {
            self.d[i] = @floatFromInt(r[j]);
            self.fixed_d[i] = true;
        }
        for (pi.items) |i| {
            var found: ?usize = null;
            for (act.items, 0..) |v, j| if (v == i) {
                found = j;
                break;
            };
            self.p[i] = if (found) |j| @floatFromInt(r[di.items.len + j]) else 0;
            self.fixed_p[i] = true;
        }
        return ok;
    }
};

fn rangeIdx(a: std.mem.Allocator, from: usize, to: usize) Error![]const usize {
    const out = try a.alloc(usize, to - from);
    for (out, 0..) |*o, k| o.* = from + k;
    return out;
}

/// `control.py:149-212`: the final integer plan of one chunk. `char_of` is not an input: the reference passes it but
/// never reads it (`control.py:160`).
pub fn planChunk(a: std.mem.Allocator, natural: []const f64, pause: []const f64, elasticity: []const f64, spans: []const PlanSpan, pauses: []const PlanPause, punct_after: []const bool, total: ?i64, fit: Fit, edge: i64, tail: ?i64) Error!Plan {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const ar = arena.allocator();

    const n = natural.len;
    if (pause.len != n + 1 or elasticity.len != n or punct_after.len != n) return error.BadArgument;

    const d = try ar.alloc(f64, n);
    const p = try ar.alloc(f64, n + 1);
    @memcpy(d, natural);
    @memcpy(p, pause);
    const fixed_d = try ar.alloc(bool, n);
    const fixed_p = try ar.alloc(bool, n + 1);
    @memset(fixed_d, false);
    @memset(fixed_p, false);
    const stress = try ar.alloc(i64, n);
    @memset(stress, 0);

    var dn: f64 = 0;
    for (d) |x| dn += x;
    var pn: f64 = 0;
    for (p) |x| pn += x;
    var infeasible: std.ArrayList(Infeasible) = .empty;

    for (spans) |s| {
        if (s.emph != 0) {
            if (s.emph > 2) return error.BadArgument;
            for (s.idx) |i| {
                if (i >= n) return error.BadArgument;
                stress[i] = @max(stress[i], @as(i64, s.emph));
                d[i] *= emph_scale[@as(usize, s.emph)];
            }
        }
        if (s.rate) |rate| {
            for (s.idx) |i| {
                if (i >= n) return error.BadArgument;
                d[i] *= rate;
            }
            if (s.idx.len == 0) continue;
            for (s.idx[0 .. s.idx.len - 1]) |i| {
                if (i + 1 > n) return error.BadArgument;
                p[i + 1] *= rate;
            }
        }
    }
    for (pauses) |q| {
        const slot: i64 = q.k + 1;
        if (slot < 0 or slot > @as(i64, @intCast(n))) return error.BadArgument;
        const k: usize = @intCast(slot);
        p[k] = q.ticks;
        fixed_p[k] = true;
    }
    if (tail) |t| {
        if (total == null and !fixed_p[n]) p[n] = @max(p[n], @as(f64, @floatFromInt(t)));
    }

    const ctx = FitCtx{ .a = ar, .d = d, .p = p, .fixed_d = fixed_d, .fixed_p = fixed_p, .elasticity = elasticity, .punct_after = punct_after };

    // Exact spans, shortest first (stable among equals, as Python's sort is).
    var exact: std.ArrayList(PlanSpan) = .empty;
    for (spans) |s| {
        if (s.dur != null) try exact.append(ar, s);
    }
    var k: usize = 1;
    while (k < exact.items.len) : (k += 1) {
        const v = exact.items[k];
        var j = k;
        while (j > 0 and exact.items[j - 1].idx.len > v.idx.len) : (j -= 1) exact.items[j] = exact.items[j - 1];
        exact.items[j] = v;
    }
    for (exact.items) |s| {
        const inner = try ar.alloc(usize, s.idx.len -| 1);
        for (inner, 0..) |*o, t| {
            if (s.idx[t] + 1 > n) return error.BadArgument;
            o.* = s.idx[t] + 1;
        }
        const ok = try ctx.run(s.idx, inner, s.idx, inner, roundEvenInt(s.dur.? * 100));
        if (!ok) try infeasible.append(ar, .{ .span = s.dur.? });
    }

    if (total) |tt| {
        if (!fixed_p[0]) p[0] = @min(p[0], @as(f64, @floatFromInt(edge)));
        if (!fixed_p[n]) p[n] = @min(p[n], @as(f64, @floatFromInt(edge)));
        fixed_p[0] = true;
        fixed_p[n] = true;
        var now: f64 = 0;
        for (d) |x| now += x;
        for (p) |x| now += x;
        if (fit == .fill or now > @as(f64, @floatFromInt(tt))) {
            const all_d = try rangeIdx(ar, 0, n);
            const all_p = try rangeIdx(ar, 0, n + 1);
            const phones = try rangeIdx(ar, 0, n);
            const inner = try rangeIdx(ar, 1, n);
            const ok = try ctx.run(all_d, all_p, phones, inner, tt);
            if (!ok) try infeasible.append(ar, .{ .total = tt });
        }
    }

    const out_dur = try ar.alloc(i64, n);
    for (d, out_dur) |x, *o| o.* = @max(@as(i64, @intFromFloat(roundEven(x))), 1);
    const out_pause = try ar.alloc(i64, n + 1);
    for (p, out_pause) |x, *o| o.* = @intFromFloat(roundEven(x));
    var ticks: i64 = 0;
    for (out_dur) |x| ticks += x;
    for (out_pause) |x| ticks += x;
    const inf = try infeasible.toOwnedSlice(ar);
    const plan = Plan{ .arena = arena, .dur = out_dur, .pause = out_pause, .stress = stress, .natural_ticks = dn + pn, .ticks = ticks, .infeasible = inf };
    return plan;
}

// ── engine.py: READ_AS, zh_text, tempo, spread, the odd tick ──

/// `engine.py:313-319`: the text as the Mandarin front end is given it, `READ_AS` applied outside `keep` spans
/// (character offsets, as everywhere in the markup).
pub fn zhText(a: std.mem.Allocator, text: []const u8, keep: []const Range) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var idx: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (idx += 1) {
        const c = cpAt(text, i);
        var keep_it = false;
        for (keep) |r| if (r.a <= idx and idx < r.b) {
            keep_it = true;
            break;
        };
        var cp = c.cp;
        if (!keep_it) {
            for (read_as) |pair| {
                if (pair[0] == cp) {
                    cp = pair[1];
                    break;
                }
            }
        }
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
        try out.appendSlice(a, buf[0..len]);
        i += c.len;
    }
    return out.toOwnedSlice(a);
}

pub const Tempo = struct {
    /// `self.tempo`, the `(tau, pi)` the timing model is asked for (`engine.py:654`), or null when none was given.
    spec: ?[2]f64 = null,
    /// `TEMPO_CAL` (`engine.py:101,211`).
    cal: f64 = 0.075,
    /// `tables/logdur_v7.json`'s linear fits (the `st['tau']` and `st['pi']` pairs, `engine.py:654`).
    tau_fit: [2]f64 = .{ 0, 0 },
    pi_fit: [2]f64 = .{ 0, 0 },
    /// Per phone id: the mean log duration (`self.tmu`, `engine.py:213`).
    tmu: []const f64 = &.{},
};

pub const TempoPlan = struct { dur: []i64, pause: []i64 };

fn meanOf(xs: []const f64) f64 {
    var s: f64 = 0;
    for (xs) |x| s += x;
    return s / @as(f64, @floatFromInt(xs.len));
}

/// `engine.py:642-661`: scale the planned phone durations until the model's own tempo features are the requested
/// `(tau, pi)` (clamped x0.8..x1.25 and x0.7..x1.5), then apply `rate`; then clamp and round (2..80 and 3..150).
pub fn lockTempo(a: std.mem.Allocator, ids: []const i64, dur: []const i64, pause: []const i64, rate: f64, t: Tempo) Error!TempoPlan {
    if (ids.len != dur.len) return error.BadArgument;
    const out_d = try a.alloc(i64, dur.len);
    const out_p = try a.alloc(i64, pause.len);
    if (t.spec == null) {
        for (out_d, dur) |*o, x| o.* = @intFromFloat(@min(@max(roundEven(@as(f64, @floatFromInt(x)) * @exp(t.cal) / rate), 2), 80));
        // The reference leaves d[0] alone (`d[sp]` starts at 1, engine.py:652).
        if (dur.len != 0) out_d[0] = dur[0];
        for (out_p, pause) |*o, x| o.* = if (x > 0) @intFromFloat(@min(@max(roundEven(@as(f64, @floatFromInt(x)) / rate), 3), 150)) else 0;
        return .{ .dur = out_d, .pause = out_p };
    }
    const spec = t.spec.?;
    const tau = t.tau_fit[0] + t.tau_fit[1] * spec[0] + t.cal;
    const pi = @min(@max(t.pi_fit[0] + t.pi_fit[1] * spec[1], 0.0), 0.45);
    const d = try a.alloc(f64, dur.len);
    const p = try a.alloc(f64, pause.len);
    for (d, dur) |*o, x| o.* = @floatFromInt(x);
    for (p, pause) |*o, x| o.* = @floatFromInt(x);
    if (dur.len > 1) {
        var logsum: f64 = 0;
        for (1..dur.len) |i| {
            if (ids[i] < 0 or ids[i] >= t.tmu.len) return error.BadArgument;
            logsum += @log(@max(d[i], 1.0)) - t.tmu[@intCast(ids[i])];
        }
        const m = logsum / @as(f64, @floatFromInt(dur.len - 1));
        const scale = @min(@max(@exp(tau - m), 0.8), 1.25);
        for (d[1..]) |*x| x.* *= scale;
    }
    if (p.len > 2) {
        var inner: f64 = 0;
        for (p[1 .. p.len - 1]) |x| inner += x;
        if (inner > 0) {
            var sum: f64 = 0;
            for (d[1..]) |x| sum += x;
            const f = @min(@max(pi / (1 - pi) * sum / inner, 0.7), 1.5);
            for (p[1 .. p.len - 1]) |*x| x.* *= f;
        }
    }
    for (d, 0..) |x, i| {
        // `d[0]` is not scaled and not clamped (`engine.py:656,660` fits `d[sp]` only).
        out_d[i] = if (i == 0) @intFromFloat(roundEven(x)) else @intFromFloat(@min(@max(roundEven(x / rate), 2), 80));
    }
    for (p, out_p) |x, *o| o.* = if (x > 0) @intFromFloat(@min(@max(roundEven(x / rate), 3), 150)) else 0;
    return .{ .dur = out_d, .pause = out_p };
}

/// `engine.py:731-733`: restore duration variance around the phone's mean log duration, keeping the chunk's total
/// time on phones fixed; then clamp and round.
pub fn spread(a: std.mem.Allocator, dur: []const i64, ids: []const i64, tmu: []const f64, s: f64) Error![]i64 {
    if (ids.len != dur.len) return error.BadArgument;
    const out = try a.alloc(i64, dur.len);
    @memcpy(out, dur);
    if (dur.len < 2) return out;
    const n = dur.len - 1;
    const mu = try a.alloc(f64, n);
    const r = try a.alloc(f64, n);
    for (1..dur.len, 0..) |i, k| {
        if (ids[i] < 0 or ids[i] >= tmu.len) return error.BadArgument;
        mu[k] = tmu[@intCast(ids[i])];
        r[k] = @log(@max(@as(f64, @floatFromInt(dur[i])), 1.0)) - mu[k];
    }
    const rm = meanOf(r);
    var sum_d: f64 = 0;
    for (dur[1..]) |x| sum_d += @floatFromInt(x);
    var sum_x: f64 = 0;
    const x = try a.alloc(f64, n);
    for (x, 0..) |*o, k| {
        o.* = @exp(mu[k] + rm + s * (r[k] - rm));
        sum_x += o.*;
    }
    for (1..dur.len, 0..) |i, k| out[i] = @intFromFloat(@min(@max(roundEven(x[k] * sum_d / sum_x), 2), 80));
    return out;
}

/// `engine.py:759-760`: the plan must span an even number of ticks; a spare one goes to the final pause.
pub fn oddTickPatch(dur: []const i64, pause: []i64) void {
    var sum: i64 = 0;
    for (dur) |x| sum += x;
    for (pause) |x| sum += x;
    if (@mod(sum, 2) != 0 and pause.len != 0) pause[pause.len - 1] += 1;
}

// ── numbers: num_pairs.py:37-63, mfa_frontend.py:42-92, num_reader.py:39-54 ──

fn below10k(out: *std.ArrayList(u8), a: std.mem.Allocator, x: u32, lead: bool, liang: bool) Error!void {
    var local: std.ArrayList(u8) = .empty;
    var zero = false;
    const units = [_]struct { unit: u32, name: []const u8 }{ .{ .unit = 1000, .name = "千" }, .{ .unit = 100, .name = "百" }, .{ .unit = 10, .name = "十" }, .{ .unit = 1, .name = "" } };
    for (units) |u| {
        const d = x / u.unit % 10;
        if (d == 0) {
            zero = local.items.len != 0 or lead;
            continue;
        }
        if (zero and (local.items.len != 0 or lead)) try local.appendSlice(a, "零");
        zero = false;
        if (u.unit == 10 and d == 1 and local.items.len == 0 and !lead) {
            try local.appendSlice(a, "十");
        } else if (liang and d == 2 and u.unit >= 100) {
            try local.appendSlice(a, "兩");
            try local.appendSlice(a, u.name);
        } else {
            try local.appendSlice(a, cjk_digits[d]);
            try local.appendSlice(a, u.name);
        }
    }
    try out.appendSlice(a, local.items);
}

/// `num_pairs.py:41-63`: Taiwan Mandarin cardinal of a non-negative integer below 10^12, `兩` before 百/千/萬/億.
pub fn cardinal(a: std.mem.Allocator, n: u64, liang: bool) Error![]u8 {
    if (n >= 1000000000000) return error.BadArgument;
    var out: std.ArrayList(u8) = .empty;
    if (n == 0) {
        try out.appendSlice(a, "零");
        return out.toOwnedSlice(a);
    }
    var lead = false;
    var wrote = false;
    const groups = [_]struct { unit: u64, name: []const u8 }{ .{ .unit = 100000000, .name = "億" }, .{ .unit = 10000, .name = "萬" }, .{ .unit = 1, .name = "" } };
    for (groups) |g| {
        const x: u32 = @intCast(n / g.unit % 10000);
        if (x != 0) {
            if (liang and x == 2 and g.name.len != 0) try out.appendSlice(a, "兩") else try below10k(&out, a, x, lead and x < 1000, liang);
            try out.appendSlice(a, g.name);
            lead = true;
            wrote = true;
        } else if (wrote) {
            lead = true;
        }
    }
    return out.toOwnedSlice(a);
}

fn digitValue(cp: u21) ?u8 {
    return switch (cp) {
        0x96F6, 0x3007 => 0,
        0x4E00 => 1,
        0x4E8C, 0x5169 => 2,
        0x4E09 => 3,
        0x56DB => 4,
        0x4E94 => 5,
        0x516D => 6,
        0x4E03 => 7,
        0x516B => 8,
        0x4E5D => 9,
        else => null,
    };
}

/// `num_pairs.py:59-60`: a run of digit characters read digit by digit, or null.
pub fn digitwise(a: std.mem.Allocator, s: []const u8) Error!?[]u8 {
    const cps = try decodeAll(a, s);
    if (cps.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    for (cps) |cp| {
        const d = digitValue(cp) orelse return null;
        try out.append(a, '0' + d);
    }
    return try out.toOwnedSlice(a);
}

fn smallCardinal(out: *std.ArrayList(u8), a: std.mem.Allocator, x0: u32) Error!void {
    var x = x0;
    var local: std.ArrayList(u8) = .empty;
    var zero = false;
    const units = [_]struct { d: u32, name: []const u8 }{ .{ .d = 1000, .name = "千" }, .{ .d = 100, .name = "百" }, .{ .d = 10, .name = "十" }, .{ .d = 1, .name = "" } };
    for (units) |u| {
        const digit = x / u.d;
        x %= u.d;
        if (digit != 0) {
            if (zero) try local.appendSlice(a, "零");
            try local.appendSlice(a, cjk_digits[digit]);
            try local.appendSlice(a, u.name);
            zero = false;
        } else if (local.items.len != 0 and x != 0) {
            zero = true;
        }
    }
    try out.appendSlice(a, local.items);
}

/// `mfa_frontend.py:42-72`: the lattice's cardinal, no `兩`, a leading `一十` dropped.
pub fn integerCardinal(a: std.mem.Allocator, number: i64, diag: ?*Diag) Error![]u8 {
    if (number < 0 or number >= 1000000000000)
        return refuse(a, diag, .cardinal_bound, "integer_cardinal_outside_declared_bound: ");
    var out: std.ArrayList(u8) = .empty;
    if (number == 0) {
        try out.appendSlice(a, "零");
        return out.toOwnedSlice(a);
    }
    var n: u64 = @intCast(number);
    var groups: [3]struct { x: u32, name: []const u8 } = undefined;
    const names = [_][]const u8{ "", "萬", "億" };
    for (0..3) |i| {
        groups[i] = .{ .x = @intCast(n % 10000), .name = names[i] };
        n /= 10000;
    }
    var gap = false;
    var i: usize = 3;
    while (i > 0) {
        i -= 1;
        const g = groups[i];
        if (g.x == 0) {
            gap = out.items.len != 0;
            continue;
        }
        if (out.items.len != 0 and (gap or g.x < 1000)) try out.appendSlice(a, "零");
        try smallCardinal(&out, a, g.x);
        try out.appendSlice(a, g.name);
        gap = false;
    }
    const s = out.items;
    const start: usize = if (std.mem.startsWith(u8, s, "一十")) 3 else 0;
    const result = try a.dupe(u8, s[start..]);
    return result;
}

pub const Reading = struct { kind: []const u8, verbalization: []const u8 };

/// `mfa_frontend.py:75-92`: the candidate spellings of a digit literal, in the reference's order.
pub fn integerReadings(a: std.mem.Allocator, literal: []const u8, diag: ?*Diag) Error![]const Reading {
    const cps = try decodeAll(a, literal);
    var value: std.ArrayList(u8) = .empty;
    for (cps) |cp| {
        const d: u8 = if (isAsciiDigit(cp)) @intCast(cp - '0') else if (cp >= 0xFF10 and cp <= 0xFF19) @intCast(cp - 0xFF10) else return refuseFmt(a, diag, .digits_not_decimal, "not a decimal digit sequence: {s}", .{literal});
        try value.append(a, '0' + d);
    }
    if (value.items.len > 12)
        return refuseFmt(a, diag, .digits_bound, "integer_outside_declared_12digit_scope: {s}", .{literal});

    var out: std.ArrayList(Reading) = .empty;
    {
        var s: std.ArrayList(u8) = .empty;
        for (value.items) |c| try s.appendSlice(a, cjk_digits[c - '0']);
        try out.append(a, .{ .kind = "digit_sequence", .verbalization = try s.toOwnedSlice(a) });
    }
    if (value.items.len == 1 or (value.items.len != 0 and value.items[0] != '0')) {
        var num: i64 = 0;
        for (value.items) |c| num = num * 10 + (c - '0');
        const card = try integerCardinal(a, num, diag);
        var seen = false;
        for (out.items) |r| if (std.mem.eql(u8, r.verbalization, card)) {
            seen = true;
            break;
        };
        if (!seen) try out.append(a, .{ .kind = "integer_cardinal", .verbalization = card });
        var alt: std.ArrayList(u8) = .empty;
        var k: usize = 0;
        while (k < card.len) {
            const c = cpAt(card, k);
            const next = k + c.len;
            if (c.cp == 0x4E8C and next < card.len) {
                const nc = cpAt(card, next);
                if (nc.cp == 0x767E or nc.cp == 0x5343 or nc.cp == 0x842C or nc.cp == 0x5104) {
                    try alt.appendSlice(a, "兩");
                    k = next;
                    continue;
                }
            }
            try alt.appendSlice(a, card[k..][0..c.len]);
            k = next;
        }
        if (!std.mem.eql(u8, alt.items, card)) {
            var alt2 = false;
            for (out.items) |r| if (std.mem.eql(u8, r.verbalization, alt.items)) {
                alt2 = true;
                break;
            };
            if (!alt2) try out.append(a, .{ .kind = "integer_cardinal_liang_variant", .verbalization = try alt.toOwnedSlice(a) });
        }
    }
    return out.toOwnedSlice(a);
}

// ── num_reader.py rules (39-54) ──

/// `f'{v}'` for a run of digits: the int form, which drops leading zeros (`num_reader.py:41-44`).
fn appendInt(a: std.mem.Allocator, out: *std.ArrayList(u21), v: i64) Error!void {
    const s = try std.fmt.allocPrint(a, "{d}", .{v});
    try appendStr(a, out, s);
}

fn digitsToInt(in: []const u21, from: usize, to: usize) i64 {
    var v: i64 = 0;
    for (in[from..to]) |cp| v = v * 10 + @as(i64, decimalOf(cp).?);
    return v;
}

fn thousands(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        if (in[i] == ',' and i >= 1 and decimalOf(in[i - 1]) != null and i + 3 < in.len and
            decimalOf(in[i + 1]) != null and decimalOf(in[i + 2]) != null and decimalOf(in[i + 3]) != null and
            (i + 4 >= in.len or decimalOf(in[i + 4]) == null))
        {
            i += 1;
            continue;
        }
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `(?<![\d.:：])`
fn isClockBefore(cp: u21) bool {
    return decimalOf(cp) != null or cp == '.' or cp == ':' or cp == 0xFF1A;
}

/// `(?![\d:：])`
fn isClockAfter(cp: u21) bool {
    return decimalOf(cp) != null or cp == ':' or cp == 0xFF1A;
}

fn clock(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        var matched = false;
        if (i == 0 or !isClockBefore(in[i - 1])) {
            var k: usize = 2;
            while (k >= 1) : (k -= 1) {
                if (i + k + 2 < in.len) {
                    var ok = true;
                    for (in[i .. i + k]) |c| if (decimalOf(c) == null) {
                        ok = false;
                        break;
                    };
                    if (ok and (in[i + k] == ':' or in[i + k] == 0xFF1A) and decimalOf(in[i + k + 1]) != null and
                        decimalOf(in[i + k + 2]) != null and (i + k + 3 >= in.len or !isClockAfter(in[i + k + 3])))
                    {
                        const h = digitsToInt(in, i, i + k);
                        const mm = digitsToInt(in, i + k + 1, i + k + 3);
                        if (h > 24 or mm > 59) {
                            try out.appendSlice(a, in[i .. i + k + 3]);
                        } else {
                            try appendInt(a, &out, h);
                            try appendStr(a, &out, "點");
                            if (mm == 30) {
                                try appendStr(a, &out, "半");
                            } else if (mm != 0) {
                                if (mm < 10) try appendStr(a, &out, "零");
                                try appendStr(a, &out, try cardinal(a, @intCast(mm), true));
                                try appendStr(a, &out, "分");
                            }
                        }
                        i = i + k + 3;
                        matched = true;
                        break;
                    }
                }
                if (k == 1) break;
            }
        }
        if (matched) continue;
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `(?<![\d./／])`
fn isSlashBefore(cp: u21) bool {
    return decimalOf(cp) != null or cp == '.' or cp == '/' or cp == 0xFF0F;
}

/// `(?![\d/／])`
fn isSlashAfter(cp: u21) bool {
    return decimalOf(cp) != null or cp == '/' or cp == 0xFF0F;
}

fn slash(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        var matched = false;
        if (i == 0 or !isSlashBefore(in[i - 1])) {
            var ka: usize = 2;
            while (ka >= 1) : (ka -= 1) {
                if (i + ka < in.len) {
                    var okd = true;
                    for (in[i .. i + ka]) |c| if (decimalOf(c) == null) {
                        okd = false;
                        break;
                    };
                    if (okd and (in[i + ka] == '/' or in[i + ka] == 0xFF0F)) {
                        var kb: usize = 2;
                        while (kb >= 1) : (kb -= 1) {
                            const s0 = i + ka + 1;
                            if (s0 + kb <= in.len) {
                                var okd2 = true;
                                for (in[s0 .. s0 + kb]) |c| if (decimalOf(c) == null) {
                                    okd2 = false;
                                    break;
                                };
                                const after = s0 + kb;
                                if (okd2 and (after >= in.len or !isSlashAfter(in[after]))) {
                                    // `\s*[日號]?` is part of the match.
                                    var end = after;
                                    while (end < in.len and isSpace(in[end])) end += 1;
                                    if (end < in.len and (in[end] == 0x65E5 or in[end] == 0x865F)) end += 1;
                                    const av = digitsToInt(in, i, i + ka);
                                    const bv = digitsToInt(in, s0, s0 + kb);
                                    var guard = false;
                                    var e2 = end;
                                    while (e2 < in.len and isSpace(in[e2])) e2 += 1;
                                    if (e2 < in.len and (in[e2] == 0x65E5 or in[e2] == 0x865F)) guard = true;
                                    if (av < bv and bv <= 10 and !guard) {
                                        try appendStr(a, &out, try cardinal(a, @intCast(bv), true));
                                        try appendStr(a, &out, "分之");
                                        try appendStr(a, &out, try cardinal(a, @intCast(av), true));
                                    } else if (av >= 1 and av <= 12 and bv >= 1 and bv <= 31) {
                                        try appendInt(a, &out, av);
                                        try appendStr(a, &out, "月");
                                        try appendInt(a, &out, bv);
                                        try appendStr(a, &out, "號");
                                    } else {
                                        try out.appendSlice(a, in[i..end]);
                                    }
                                    i = end;
                                    matched = true;
                                    break;
                                }
                            }
                            if (kb == 1) break;
                        }
                    }
                }
                if (matched or ka == 1) break;
            }
        }
        if (matched) continue;
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

fn rangeRule(a: std.mem.Allocator, in: []const u21) Error![]u21 {
    var out: std.ArrayList(u21) = .empty;
    var i: usize = 0;
    while (i < in.len) {
        if ((i == 0 or (decimalOf(in[i - 1]) == null and in[i - 1] != '.')) and decimalOf(in[i]) != null) {
            var j = i;
            while (j < in.len and decimalOf(in[j]) != null) j += 1;
            var k = j;
            while (k < in.len and isSpace(in[k])) k += 1;
            if (k < in.len and (in[k] == '-' or in[k] == '~' or in[k] == 0xFF5E)) {
                var m = k + 1;
                while (m < in.len and isSpace(in[m])) m += 1;
                var e = m;
                while (e < in.len and decimalOf(in[e]) != null) e += 1;
                if (e > m and (e >= in.len or (decimalOf(in[e]) == null and in[e] != '.'))) {
                    try out.appendSlice(a, in[i..j]);
                    try appendStr(a, &out, "到");
                    try out.appendSlice(a, in[m..e]);
                    i = e;
                    continue;
                }
            }
        }
        try out.append(a, in[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

/// `num_reader.py:39-54`: thousands separators, clock times, dates and fractions, ranges; the head's
/// place-value/digit decision is not here.
pub fn rules(a: std.mem.Allocator, text: []const u8) Error![]u8 {
    var t = try decodeAll(a, text);
    t = try thousands(a, t);
    t = try clock(a, t);
    t = try slash(a, t);
    t = try rangeRule(a, t);
    return encodeAll(a, t);
}

// ── tests: the reference's corpus, replayed ──

const testing = std.testing;

fn fixtureEnv() ?[]const u8 {
    const raw = std.c.getenv("BLUEMAGPIE_V2_CONTROL_FIXTURE") orelse return null;
    return std.mem.span(raw);
}

fn fixtureBody(a: std.mem.Allocator) ![]u8 {
    const path = fixtureEnv() orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(1 << 30));
}

fn fixtureRoot(a: std.mem.Allocator) !struct { std.json.Value, std.heap.ArenaAllocator } {
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const body = try fixtureBody(arena.allocator());
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), body, .{}) catch return error.BadFixture;
    if (root != .object) return error.BadFixture;
    return .{ root, arena };
}

fn field(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn atIndex(v: std.json.Value, i: usize) !std.json.Value {
    if (v != .array or i >= v.array.items.len) return error.BadFixture;
    return v.array.items[i];
}

fn maybeIndex(v: std.json.Value, i: usize) ?std.json.Value {
    if (v != .array or i >= v.array.items.len) return null;
    const x = v.array.items[i];
    return if (x == .null) null else x;
}

fn maybeOf(v: std.json.Value, key: []const u8) ?std.json.Value {
    if (v != .object) return null;
    const x = v.object.get(key) orelse return null;
    return if (x == .null) null else x;
}

fn elems(v: std.json.Value) ![]std.json.Value {
    if (v != .array) return error.BadFixture;
    return v.array.items;
}

fn textOf(v: std.json.Value) ![]const u8 {
    if (v != .string) return error.BadFixture;
    return v.string;
}

fn fOf(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.BadFixture,
    };
}

fn iOf(v: std.json.Value) !i64 {
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (@floor(f) == f) @intFromFloat(f) else error.BadFixture,
        else => error.BadFixture,
    };
}

fn bOf(v: std.json.Value) !bool {
    if (v != .bool) return error.BadFixture;
    return v.bool;
}

fn usizes(a: std.mem.Allocator, v: std.json.Value) ![]usize {
    const src = try elems(v);
    const out = try a.alloc(usize, src.len);
    for (src, out) |x, *o| o.* = @intCast(try iOf(x));
    return out;
}

fn i64s(a: std.mem.Allocator, v: std.json.Value) ![]i64 {
    const src = try elems(v);
    const out = try a.alloc(i64, src.len);
    for (src, out) |x, *o| o.* = try iOf(x);
    return out;
}

fn f64s(a: std.mem.Allocator, v: std.json.Value) ![]f64 {
    const src = try elems(v);
    const out = try a.alloc(f64, src.len);
    for (src, out) |x, *o| o.* = try fOf(x);
    return out;
}

fn bools(a: std.mem.Allocator, v: std.json.Value) ![]bool {
    const src = try elems(v);
    const out = try a.alloc(bool, src.len);
    for (src, out) |x, *o| o.* = try bOf(x);
    return out;
}

fn codeByName(name: []const u8) !Code {
    inline for (@typeInfo(Code).@"enum".field_names) |f| {
        if (std.mem.eql(u8, f, name)) return @field(Code, f);
    }
    return error.BadFixture;
}

fn expectRefusal(want: std.json.Value, got: anyerror, diag: *const Diag) !void {
    try testing.expectEqual(error.Refused, got);
    try testing.expectEqual(try codeByName(try textOf(try field(want, "code"))), diag.code);
    try testing.expectEqualStrings(try textOf(try field(want, "message")), diag.message);
}

fn compareRanges(got: []const Range, want: std.json.Value) !void {
    const src = try elems(want);
    try testing.expectEqual(src.len, got.len);
    for (src, got) |w, g| {
        try testing.expectEqual(@as(usize, @intCast(try iOf(try atIndex(w, 0)))), g.a);
        try testing.expectEqual(@as(usize, @intCast(try iOf(try atIndex(w, 1)))), g.b);
    }
}

fn preHook(_: ?*anyopaque, a: std.mem.Allocator, text: []const u8) Error![]u8 {
    return rules(a, text);
}

fn rewriteHook(_: ?*anyopaque, a: std.mem.Allocator, text: []const u8) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const c = cpAt(text, i);
        try out.appendSlice(a, text[i..][0..c.len]);
        if (c.cp == 0x3002) try out.append(a, ' ');
        i += c.len;
    }
    return out.toOwnedSlice(a);
}

test "tts_bluemagpie_v2 control: markup, normalisation and the chunk split replay the reference corpus" {
    var fixture = try fixtureRoot(testing.allocator);
    defer fixture[1].deinit();
    const root = fixture[0];
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    var n_norm: usize = 0;
    var n_parse: usize = 0;
    var n_err: usize = 0;
    var n_split: usize = 0;

    for (try elems(try field(root, "normalise"))) |c| {
        const text = try textOf(try field(c, "text"));
        const latin = try bOf(try field(c, "latin"));
        var diag = Diag{};
        const res = normalisePlain(ar, text, latin, &diag);
        if (maybeOf(c, "error")) |e| {
            if (res) |_| return error.BadFixture else |err| try expectRefusal(e, err, &diag);
            n_err += 1;
        } else {
            try testing.expectEqualStrings(try textOf(try field(c, "out")), try res);
        }
        n_norm += 1;
    }

    for (try elems(try field(root, "parse"))) |c| {
        const raw = try textOf(try field(c, "raw"));
        var diag = Diag{};
        var opt = Options{
            .latin = try bOf(try field(c, "latin")),
            .diag = &diag,
        };
        if (try bOf(try field(c, "pre"))) opt.pre = .{ .apply = preHook };
        if (try bOf(try field(c, "rewrite"))) opt.rewrite = .{ .apply = rewriteHook };
        const res = parse(ar, raw, opt);
        if (maybeOf(c, "error")) |e| {
            if (res) |_| return error.BadFixture else |err| try expectRefusal(e, err, &diag);
            n_err += 1;
            n_parse += 1;
            continue;
        }
        var P = try res;
        try testing.expectEqualStrings(try textOf(try field(c, "text")), P.text);
        const spans = try elems(try field(c, "spans"));
        try testing.expectEqual(spans.len, P.spans.len);
        for (spans, P.spans) |w, g| {
            try testing.expectEqual(@as(usize, @intCast(try iOf(try field(w, "a")))), g.a);
            try testing.expectEqual(@as(usize, @intCast(try iOf(try field(w, "b")))), g.b);
            if (maybeOf(w, "dur")) |x| try testing.expectEqual(try fOf(x), g.dur.?) else try testing.expect(g.dur == null);
            if (maybeOf(w, "rate")) |x| try testing.expectEqual(try fOf(x), g.rate.?) else try testing.expect(g.rate == null);
            try testing.expectEqual(@as(u8, @intCast(try iOf(try field(w, "emph")))), g.emph);
            if (maybeOf(w, "pron")) |pv| {
                const ps = try elems(pv);
                const gp = g.pron orelse return error.BadFixture;
                try testing.expectEqual(ps.len, gp.len);
                for (ps, gp) |pw, pg| try testing.expectEqualStrings(try textOf(pw), pg);
            } else try testing.expect(g.pron == null);
            if (maybeOf(w, "say")) |x| try testing.expectEqualStrings(try textOf(x), g.say.?) else try testing.expect(g.say == null);
            if (maybeOf(w, "tl")) |x| try testing.expectEqualStrings(try textOf(x), g.tl.?) else try testing.expect(g.tl == null);
        }
        const pauses = try elems(try field(c, "pauses"));
        try testing.expectEqual(pauses.len, P.pauses.len);
        for (pauses, P.pauses) |w, g| {
            try testing.expectEqual(@as(usize, @intCast(try iOf(try atIndex(w, 0)))), g.pos);
            try testing.expectEqual(try fOf(try atIndex(w, 1)), g.seconds);
        }
        const anchors = try elems(try field(c, "anchors"));
        try testing.expectEqual(anchors.len, P.anchors.len);
        for (anchors, P.anchors) |w, g| {
            try testing.expectEqual(@as(usize, @intCast(try iOf(try atIndex(w, 0)))), g.pos);
            try testing.expectEqual(try fOf(try atIndex(w, 1)), g.start);
            if (maybeIndex(w, 2)) |x| try testing.expectEqual(try fOf(x), g.end.?) else try testing.expect(g.end == null);
        }
        P.deinit();
        n_parse += 1;
    }

    for (try elems(try field(root, "split"))) |c| {
        const text = try textOf(try field(c, "text"));
        const max_chars: usize = @intCast(try iOf(try field(c, "max_chars")));
        const hard = try usizes(ar, try field(c, "hard"));
        const prot = try elems(try field(c, "protect"));
        const protect = try ar.alloc(Range, prot.len);
        for (prot, protect) |w, *g| {
            g.* = .{ .a = @intCast(try iOf(try atIndex(w, 0))), .b = @intCast(try iOf(try atIndex(w, 1))) };
        }
        const got = try splitSpans(ar, text, max_chars, hard, protect);
        try compareRanges(got, try field(c, "out"));
        n_split += 1;
    }

    std.debug.print("\n[control] markup {d} parses ({d} errors), {d} normalisations, {d} splits: all match\n", .{ n_parse, n_err, n_norm, n_split });
    try testing.expect(n_parse >= 150 and n_norm >= 20 and n_split >= 10);
}

test "tts_bluemagpie_v2 control: the prosody helpers and the tick plan replay the reference corpus" {
    var fixture = try fixtureRoot(testing.allocator);
    defer fixture[1].deinit();
    const root = fixture[0];
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();

    var n_syl: usize = 0;
    var n_elastic: usize = 0;
    var n_plan: usize = 0;

    for (try elems(try field(root, "syllabify"))) |c| {
        const vocab_v = try elems(try field(c, "vocab"));
        const vocab = try ar.alloc([]const u8, vocab_v.len);
        for (vocab_v, vocab) |x, *o| o.* = try textOf(x);
        const phones_v = try elems(try field(c, "phones"));
        const phones = try ar.alloc([]const u8, phones_v.len);
        for (phones_v, phones) |x, *o| o.* = try textOf(x);
        const vowels = try vowelSet(ar, vocab);
        const got = try syllabify(ar, phones, vowels);
        const want = try elems(try field(c, "out"));
        try testing.expectEqual(want.len, got.len);
        for (want, got) |w, g| try testing.expectEqual(try iOf(w), g);
        n_syl += 1;
    }

    for (try elems(try field(root, "elastic"))) |c| {
        const got = try elasticFit(ar, try f64s(ar, try field(c, "natural")), try f64s(ar, try field(c, "elasticity")), try f64s(ar, try field(c, "lo")), try f64s(ar, try field(c, "hi")), try iOf(try field(c, "total")));
        const want = try elems(try field(c, "d"));
        try testing.expectEqual(want.len, got.dur.len);
        for (want, got.dur) |w, g| try testing.expectEqual(try iOf(w), g);
        try testing.expectEqual(try bOf(try field(c, "feasible")), got.feasible);
        n_elastic += 1;
    }

    for (try elems(try field(root, "plan"))) |c| {
        var plan = try planChunkFrom(ar, c);
        defer plan.deinit();
        const want_dur = try elems(try field(c, "dur"));
        const want_pause = try elems(try field(c, "pause_out"));
        const want_stress = try elems(try field(c, "stress"));
        try testing.expectEqual(want_dur.len, plan.dur.len);
        try testing.expectEqual(want_pause.len, plan.pause.len);
        try testing.expectEqual(want_stress.len, plan.stress.len);
        for (want_dur, plan.dur) |w, g| try testing.expectEqual(try iOf(w), g);
        for (want_pause, plan.pause) |w, g| try testing.expectEqual(try iOf(w), g);
        for (want_stress, plan.stress) |w, g| try testing.expectEqual(try iOf(w), g);
        try testing.expectEqual(try fOf(try field(c, "natural_ticks")), plan.natural_ticks);
        try testing.expectEqual(try iOf(try field(c, "ticks")), plan.ticks);
        const inf = try elems(try field(c, "infeasible"));
        try testing.expectEqual(inf.len, plan.infeasible.len);
        for (inf, plan.infeasible) |w, g| {
            if (std.mem.eql(u8, try textOf(try field(w, "kind")), "span")) {
                try testing.expect(g == .span);
                try testing.expectEqual(try fOf(try field(w, "seconds")), g.span);
            } else {
                try testing.expect(g == .total);
                try testing.expectEqual(try iOf(try field(w, "ticks")), g.total);
            }
        }
        n_plan += 1;
    }

    std.debug.print("\n[control] prosody {d} syllabifications, {d} elastic fits, {d} plans: all match\n", .{ n_syl, n_elastic, n_plan });
    try testing.expect(n_syl >= 10 and n_elastic >= 10 and n_plan >= 30);
}

fn planChunkFrom(ar: std.mem.Allocator, c: std.json.Value) Error!Plan {
    const spans_v = try elems(try field(c, "spans"));
    const spans = try ar.alloc(PlanSpan, spans_v.len);
    for (spans_v, spans) |w, *g| {
        g.* = .{
            .idx = try usizes(ar, try field(w, "idx")),
            .dur = if (maybeOf(w, "dur")) |x| try fOf(x) else null,
            .rate = if (maybeOf(w, "rate")) |x| try fOf(x) else null,
            .emph = @intCast(try iOf(try field(w, "emph"))),
        };
    }
    const pauses_v = try elems(try field(c, "pauses"));
    const pauses = try ar.alloc(PlanPause, pauses_v.len);
    for (pauses_v, pauses) |w, *g| {
        g.* = .{ .k = try iOf(try atIndex(w, 0)), .ticks = try fOf(try atIndex(w, 1)) };
    }
    return planChunk(ar, try f64s(ar, try field(c, "natural")), try f64s(ar, try field(c, "pause")), try f64s(ar, try field(c, "elasticity")), spans, pauses, try bools(ar, try field(c, "punct_after")), if (maybeOf(c, "total")) |x| try iOf(x) else null, if (std.mem.eql(u8, try textOf(try field(c, "fit")), "fill")) .fill else .max, try iOf(try field(c, "edge")), if (maybeOf(c, "tail")) |x| try iOf(x) else null);
}

test "tts_bluemagpie_v2 control: the number readings replay the reference corpus" {
    var fixture = try fixtureRoot(testing.allocator);
    defer fixture[1].deinit();
    const root = fixture[0];
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    const nums = try field(root, "numbers");
    var n: usize = 0;
    var n_err: usize = 0;

    for (try elems(try field(nums, "rules"))) |c| {
        try testing.expectEqualStrings(try textOf(try field(c, "out")), try rules(ar, try textOf(try field(c, "inp"))));
        n += 1;
    }
    for (try elems(try field(nums, "cardinal"))) |c| {
        const got = try cardinal(ar, @intCast(try iOf(try field(c, "n"))), try bOf(try field(c, "liang")));
        try testing.expectEqualStrings(try textOf(try field(c, "out")), got);
        n += 1;
    }
    for (try elems(try field(nums, "digitwise"))) |c| {
        const got = try digitwise(ar, try textOf(try field(c, "inp")));
        if (maybeOf(c, "out")) |x| try testing.expectEqualStrings(try textOf(x), got.?) else try testing.expect(got == null);
        n += 1;
    }
    for (try elems(try field(nums, "integer_cardinal"))) |c| {
        var diag = Diag{};
        const res = integerCardinal(ar, try iOf(try field(c, "n")), &diag);
        if (maybeOf(c, "error")) |e| {
            if (res) |_| return error.BadFixture else |err| try expectRefusal(e, err, &diag);
            n_err += 1;
        } else try testing.expectEqualStrings(try textOf(try field(c, "out")), try res);
        n += 1;
    }
    for (try elems(try field(nums, "readings"))) |c| {
        var diag = Diag{};
        const res = integerReadings(ar, try textOf(try field(c, "literal")), &diag);
        if (maybeOf(c, "error")) |e| {
            if (res) |_| return error.BadFixture else |err| try expectRefusal(e, err, &diag);
            n_err += 1;
        } else {
            const want = try elems(try field(c, "out"));
            const rs = try res;
            try testing.expectEqual(want.len, rs.len);
            for (want, rs) |w, g| {
                try testing.expectEqualStrings(try textOf(try field(w, "kind")), g.kind);
                try testing.expectEqualStrings(try textOf(try field(w, "verbalization")), g.verbalization);
            }
        }
        n += 1;
    }
    std.debug.print("\n[control] numbers {d} cases ({d} refusals): all match\n", .{ n, n_err });
    try testing.expect(n >= 150);
}

test "tts_bluemagpie_v2 control: the tempo corrections and the bias table replay the reference corpus" {
    var fixture = try fixtureRoot(testing.allocator);
    defer fixture[1].deinit();
    const root = fixture[0];
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ar = arena.allocator();
    var n: usize = 0;

    for (try elems(try field(root, "tempo"))) |c| {
        const spec_v = maybeOf(c, "tempo");
        const tempo = if (spec_v) |x| [2]f64{ try fOf(try atIndex(x, 0)), try fOf(try atIndex(x, 1)) } else null;
        const t = Tempo{
            .spec = tempo,
            .cal = try fOf(try field(c, "cal")),
            .tau_fit = .{ try fOf(try atIndex(try field(c, "tau"), 0)), try fOf(try atIndex(try field(c, "tau"), 1)) },
            .pi_fit = .{ try fOf(try atIndex(try field(c, "pi"), 0)), try fOf(try atIndex(try field(c, "pi"), 1)) },
            .tmu = try f64s(ar, try field(c, "tmu")),
        };
        const got = try lockTempo(ar, try i64s(ar, try field(c, "ids")), try i64s(ar, try field(c, "dur")), try i64s(ar, try field(c, "pause")), try fOf(try field(c, "rate")), t);
        const wd = try elems(try field(c, "dur_out"));
        const wp = try elems(try field(c, "pause_out"));
        try testing.expectEqual(wd.len, got.dur.len);
        try testing.expectEqual(wp.len, got.pause.len);
        for (wd, got.dur) |w, g| try testing.expectEqual(try iOf(w), g);
        for (wp, got.pause) |w, g| try testing.expectEqual(try iOf(w), g);
        n += 1;
    }
    for (try elems(try field(root, "spread"))) |c| {
        const got = try spread(ar, try i64s(ar, try field(c, "dur")), try i64s(ar, try field(c, "ids")), try f64s(ar, try field(c, "tmu")), try fOf(try field(c, "s")));
        const want = try elems(try field(c, "out"));
        try testing.expectEqual(want.len, got.len);
        for (want, got) |w, g| try testing.expectEqual(try iOf(w), g);
        n += 1;
    }
    for (try elems(try field(root, "odd_tick"))) |c| {
        const dur = try i64s(ar, try field(c, "dur"));
        const pause = try i64s(ar, try field(c, "pause"));
        oddTickPatch(dur, pause);
        const want = try elems(try field(c, "out"));
        try testing.expectEqual(want.len, pause.len);
        for (want, pause) |w, g| try testing.expectEqual(try iOf(w), g);
        n += 1;
    }
    for (try elems(try field(root, "zh_text"))) |c| {
        const keep_v = try elems(try field(c, "keep"));
        const keep = try ar.alloc(Range, keep_v.len);
        for (keep_v, keep) |w, *g| g.* = .{ .a = @intCast(try iOf(try atIndex(w, 0))), .b = @intCast(try iOf(try atIndex(w, 1))) };
        try testing.expectEqualStrings(try textOf(try field(c, "out")), try zhText(ar, try textOf(try field(c, "text")), keep));
        n += 1;
    }
    std.debug.print("\n[control] engine {d} tempo/spread/bias cases: all match\n", .{n});
    try testing.expect(n >= 10);
}
