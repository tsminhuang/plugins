//! English words to renderer phones: the reference's lexicon (`renderer-v6/english.py:24-83`), the same cascade with
//! the primary-stress digit (`renderer-v6/english_stress.py:32-97`) and the out-of-vocabulary reader
//! (`renderer-v6/english_g2p.py:52-140`) without the neural net.
//!
//! `lookup` is `english.Lexicon.phones`, the unstressed reading the front end writes into a word; `alts` is
//! `english_g2p.Reader.alts`, the stressed reading the engine re-reads a word for plus the n-best order (the
//! reference's cascade: lexicon -> `extra.dict` -> n-best table -> letter names -> the compound referee); `splitAt`
//! is `Reader.split_at`, the two-word rewrite of `Engine.split_compounds` (`renderer-v5/engine.py:426-431`).
//! `alts` and `splitAt` take the letter-to-phone model's n-best as an input (candidates best first, each a list of
//! ARPAbet symbols with a primary-stress `1`): the reference falls back to `G2P.nbest` only for a word no table
//! carries (`english_g2p.py:69-71`), and that model is `heads.zig`'s, not this file's.
//!
//! Symbols are the renderer's: `en_` + ARPAbet, `1` on a primary-stressed vowel (`english.py:21`,
//! `english_stress.py:17,27-29`). Case folding is the calls the reference makes on a word — `str.lower()` for the
//! dictionary lookup and `key()`, `str.isupper()` for letter spelling (`english.py:36`), `str.upper()` inside
//! `spell` (`english.py:38`) — mirrored with Unicode's own tables for the classification and the four code points
//! whose lowercase form is observable here. The pack is `tools/pack_english.py`'s `english.bin`; no table is read
//! unless a `Lexicon` is loaded, and this file links nothing but libSystem.

const std = @import("std");

pub const Error = error{
    OutOfMemory,
    /// The pack is truncated, unsorted, or states something the format does not allow.
    BadPack,
    /// No `english.bin` under the pack directory.
    MissingTable,
    PathTooLong,
    /// An n-best input holds a symbol outside the 39 ARPAbet phones, or a digit other than a final `1`.
    BadNbest,
};

/// `sorted(PROXY)` of `english.py:21`: the 39 ARPAbet phones of the renderer vocabulary.
pub const base = [_][]const u8{
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F",
    "G",  "HH", "IH", "IY", "JH", "K",  "L", "M",  "N", "NG", "OW", "OY", "P",  "R",
    "S",  "SH", "T",  "TH", "UH", "UW", "V", "W",  "Y", "Z",  "ZH",
};

/// One phone: the renderer symbol is `Phone.symbol`, `en_AA` or `en_AA1` (`english.py:21`, `english_stress.py:17`).
pub const Phone = struct {
    code: u8,
    stressed: bool = false,

    pub fn symbol(p: Phone) []const u8 {
        return symbols[p.code][@intFromBool(p.stressed)];
    }

    /// A symbol as the G2P emits it: `AA` or `AA1`.
    pub fn parse(s: []const u8) Error!Phone {
        var body = s;
        var stressed = false;
        if (body.len > 1 and body[body.len - 1] == '1') {
            stressed = true;
            body = body[0 .. body.len - 1];
        }
        for (base, 0..) |name, i| if (std.mem.eql(u8, name, body)) return .{ .code = @intCast(i), .stressed = stressed };
        return error.BadNbest;
    }
};

const symbols: [base.len][2][]const u8 = blk: {
    var out: [base.len][2][]const u8 = undefined;
    for (base, 0..) |name, i| {
        out[i][0] = "en_" ++ name;
        out[i][1] = "en_" ++ name ++ "1";
    }
    break :blk out;
};

/// How the reference reached a reading: `phones`/`stressed`'s second element, or the reader's own
/// (`english_g2p.py:116-135`).
pub const How = enum { dict, suffix, camel, compound, letters, extra, split, g2p, voted, unknown };

/// One reading. `phones.len == 0` with `how == .unknown` is the reference's `(None, 'unknown')`; the letter branch
/// can return no phones for a word whose uppercase form has no ASCII letter (`ＡＢＣ`).
pub const Reading = struct {
    phones: []Phone,
    how: How,

    pub fn deinit(self: Reading, a: std.mem.Allocator) void {
        a.free(self.phones);
    }
};

/// `Reader.alts`: every candidate the aligner may pick, best first, and how the first was reached.
pub const Alternatives = struct {
    list: [][]Phone,
    how: How,

    pub fn deinit(self: Alternatives, a: std.mem.Allocator) void {
        for (self.list) |p| a.free(p);
        a.free(self.list);
    }
};

/// The out-of-vocabulary model's n-best: candidates best first, each a list of `AA` / `AA1` symbols.
pub const Nbest = []const []const []const u8;

/// The out-of-vocabulary model behind `Reader.nbest` (`english_g2p.py:69-71`). `ask` returns its candidates for `key`,
/// the word's table key (`english_g2p.py:32-33`), which is what the reference hands the model. A reading asks at most
/// once, and only when its cascade reaches `nbest` and the tables hold nothing for the word: a dictionary word, a
/// name in `extra.dict` or a tabled word never runs the model. `a` is the reading's arena, freed when it returns: the
/// candidates are allocated there, and `key` lives for the call only.
pub const Source = struct {
    ctx: *anyopaque,
    ask: *const fn (ctx: *anyopaque, a: std.mem.Allocator, key: []const u8) Error!Nbest,
};

// ── static tables ───────────────────────────────────────────────────────────────────────────────────────────────

/// `english.py:15-16`: the letter names, unstressed. `LETTERS1` (`english_stress.py:19-24`) puts `1` on the first
/// vowel of each name.
const letter_names = [26][]const []const u8{
    &.{"EY"},             &.{ "B", "IY" },  &.{ "S", "IY" },                            &.{ "D", "IY" },
    &.{"IY"},             &.{ "EH", "F" },  &.{ "JH", "IY" },                           &.{ "EY", "CH" },
    &.{"AY"},             &.{ "JH", "EY" }, &.{ "K", "EY" },                            &.{ "EH", "L" },
    &.{ "EH", "M" },      &.{ "EH", "N" },  &.{"OW"},                                   &.{ "P", "IY" },
    &.{ "K", "Y", "UW" }, &.{ "AA", "R" },  &.{ "EH", "S" },                            &.{ "T", "IY" },
    &.{ "Y", "UW" },      &.{ "V", "IY" },  &.{ "D", "AH", "B", "AH", "L", "Y", "UW" }, &.{ "EH", "K", "S" },
    &.{ "W", "AY" },      &.{ "Z", "IY" },
};

/// `VOWELS` of `english.py:17`: the phones a stress digit can mark.
const vowel_names = [_][]const u8{ "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW" };
/// `VOICELESS` of `english.py:18`.
const voiceless_names = [_][]const u8{ "P", "T", "K", "F", "TH", "S", "SH", "CH" };
/// The last phones after which a plural is `IH Z` (`english.py:38`).
const sibilant_names = [_][]const u8{ "S", "Z", "SH", "ZH", "CH", "JH" };

/// `english_g2p.py:40`: two-letter prefixes the lexicon's own split never tries.
const prefix_names = [_][]const u8{ "re", "un", "de", "co" };

fn symbolCode(name: []const u8) ?u8 {
    for (base, 0..) |b, i| if (std.mem.eql(u8, b, name)) return @intCast(i);
    return null;
}

fn containsName(haystack: []const []const u8, name: []const u8) bool {
    for (haystack) |h| if (std.mem.eql(u8, h, name)) return true;
    return false;
}

fn isVowelName(name: []const u8) bool {
    return containsName(&vowel_names, name);
}

fn isVoicelessName(name: []const u8) bool {
    return containsName(&voiceless_names, name);
}

/// The tail a suffix appends, as packed phone codes: one static array per `Tail`.
const tails = struct {
    const ih = symbolCode("IH").?;
    const z = symbolCode("Z").?;
    const s = symbolCode("S").?;
    const er = symbolCode("ER").?;
    const ng = symbolCode("NG").?;
    const d = symbolCode("D").?;
    const t = symbolCode("T").?;
    const l = symbolCode("L").?;
    const iy = symbolCode("IY").?;
    const table = [_][]const u8{
        &[_]u8{ ih, z }, &[_]u8{s}, &[_]u8{z}, &[_]u8{ er, z }, &[_]u8{ ih, ng },
        &[_]u8{ ih, d }, &[_]u8{t}, &[_]u8{d}, &[_]u8{er},      &[_]u8{ l, iy },
    };
};

fn prefixCodes(index: usize) []const u8 {
    const S = struct {
        const re = [_]u8{ symbolCode("R").?, symbolCode("IY").? };
        const un = [_]u8{ symbolCode("AH").?, symbolCode("N").? };
        const de = [_]u8{ symbolCode("D").?, symbolCode("IY").? };
        const co = [_]u8{ symbolCode("K").?, symbolCode("OW").? };
    };
    return switch (index) {
        0 => &S.re,
        1 => &S.un,
        2 => &S.de,
        else => &S.co,
    };
}

/// The phones a suffix contributes, given the last phone of the stem read without stress (`english.py:38-42`).
const Tail = enum { ih_z, s, z, er_z, ih_ng, ih_d, t, d, er, l_iy };

// ── case folding: the calls the reference makes on a word ────────────────────────────────────────────────────────

/// `str.isupper()` of Python 3.12 (`english.py:36`, `english_stress.py:72`): every cased character is uppercase and
/// there is one. The two range tables are Python's own classification of every code point.
fn isUpper(word: []const u8) bool {
    var has_upper = false;
    var it: []const u8 = word;
    while (it.len > 0) {
        const next = utf8Step(it);
        const cp = next.cp;
        if (inRanges(&lower_ranges, cp)) return false; // a lowercase or titlecase character
        if (inRanges(&upper_ranges, cp)) has_upper = true;
        it = next.rest;
    }
    return has_upper;
}

const Step = struct { cp: u21, rest: []const u8 };

fn utf8Step(it: []const u8) Step {
    const len = std.unicode.utf8ByteSequenceLength(it[0]) catch 1;
    if (len > it.len) return .{ .cp = 0xFFFD, .rest = it[1..] };
    const cp = std.unicode.utf8Decode(it[0..len]) catch 0xFFFD;
    return .{ .cp = cp, .rest = it[len..] };
}

fn inRanges(ranges: []const [2]u21, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid][0]) {
            hi = mid;
        } else if (cp > ranges[mid][1]) {
            lo = mid + 1;
        } else return true;
    }
    return false;
}

/// `str.lower()` as far as anything here can observe it: ASCII, plus the three code points whose lowercase form is
/// ASCII or changes the code point count (`K` KELVIN SIGN, `İ` LATIN CAPITAL I WITH DOT, `ẞ` CAPITAL SHARP S).
/// Every other non-ASCII mapping stays non-ASCII, which no dictionary key, suffix or `key()` filter can tell apart.
fn lowerInto(list: *std.ArrayList(u8), a: std.mem.Allocator, cp: u21) Error!void {
    switch (cp) {
        'A'...'Z' => try list.append(a, @intCast(cp - 'A' + 'a')),
        0x212A => try list.append(a, 'k'),
        0x0130 => try list.appendSlice(a, "i\u{307}"),
        0x1E9E => try list.appendSlice(a, "\u{DF}"),
        else => {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch return;
            try list.appendSlice(a, buf[0..n]);
        },
    }
}

/// `word.lower()`, then `strip("'")` (`english.py:35`): the word the dictionary and the suffix rules see.
const Lowered = struct {
    bytes: []const u8,
    /// Byte offset of every code point; one entry more than the code point count.
    offs: []const u32,

    fn cps(self: Lowered) usize {
        return self.offs.len - 1;
    }
};

fn lower(a: std.mem.Allocator, word: []const u8, strip: bool) Error![]const u8 {
    var list: std.ArrayList(u8) = .empty;
    var it: []const u8 = word;
    while (it.len > 0) {
        const next = utf8Step(it);
        try lowerInto(&list, a, next.cp);
        it = next.rest;
    }
    return if (strip) std.mem.trim(u8, list.items, "'") else list.items;
}

fn lowered(a: std.mem.Allocator, word: []const u8) Error!Lowered {
    return loweredOf(a, word, true);
}

/// A lowered view with or without `strip("'")`; a word that is already `key()` keeps its apostrophes.
fn loweredOf(a: std.mem.Allocator, word: []const u8, strip: bool) Error!Lowered {
    const bytes = try lower(a, word, strip);
    var offs: std.ArrayList(u32) = .empty;
    var it: []const u8 = bytes;
    while (it.len > 0) {
        try offs.append(a, @intCast(bytes.len - it.len));
        it = utf8Step(it).rest;
    }
    try offs.append(a, @intCast(bytes.len));
    return .{ .bytes = bytes, .offs = offs.items };
}

/// `english_g2p.py:32-33`: lowercased, only `[a-z']` kept, cut at 40 characters.
fn keyOf(a: std.mem.Allocator, word: []const u8) Error![]const u8 {
    const lowered_word = try lower(a, word, false);
    var out: std.ArrayList(u8) = .empty;
    var it: []const u8 = lowered_word;
    while (it.len > 0 and out.items.len < 40) {
        const next = utf8Step(it);
        if (next.cp < 128 and ((next.cp >= 'a' and next.cp <= 'z') or next.cp == '\'')) {
            try out.append(a, @intCast(next.cp));
        }
        it = next.rest;
    }
    return out.items;
}

/// `english.py:38` over the lowered word: `word.upper()` keeps its ASCII letters, and a lowercase sharp S (reachable
/// through `ẞ`, an uppercase word) spells two S's. Every other non-ASCII letter uppercases to itself, not in
/// `LETTERS`.
fn spell(a: std.mem.Allocator, w: Lowered, stress: bool) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var it: []const u8 = w.bytes;
    while (it.len > 0) {
        const next = utf8Step(it);
        const cp = next.cp;
        if (cp >= 'a' and cp <= 'z') {
            try appendLetter(&out, a, @intCast(cp - 'a'), stress);
        } else if (cp == 0xDF) {
            try appendLetter(&out, a, 's' - 'a', stress);
            try appendLetter(&out, a, 's' - 'a', stress);
        }
        it = next.rest;
    }
    return out.items;
}

fn appendLetter(out: *std.ArrayList(u8), a: std.mem.Allocator, letter: u8, stress: bool) Error!void {
    var marked = false;
    for (letter_names[letter]) |name| {
        const say = stress and !marked and isVowelName(name);
        marked = marked or say;
        try out.append(a, symbolCode(name).? | (if (say) @as(u8, 0x80) else 0));
    }
}

/// The code points whose uppercase form holds ASCII letters besides the ASCII letters, and those letters: the simple
/// mappings of `UnicodeData.txt` (`ı`, `ſ`) and the Latin expansions of `SpecialCasing.txt` (`ß`, the ligatures, `ŉ`,
/// `ǰ`, `ẚ`, whose apostrophes and caron are not letters).
const upper_letters = [_]struct { cp: u21, letters: []const u8 }{
    .{ .cp = 0xDF, .letters = "ss" },
    .{ .cp = 0x131, .letters = "i" },
    .{ .cp = 0x149, .letters = "n" },
    .{ .cp = 0x17F, .letters = "s" },
    .{ .cp = 0x1F0, .letters = "j" },
    .{ .cp = 0x1E9A, .letters = "a" },
    .{ .cp = 0xFB00, .letters = "ff" },
    .{ .cp = 0xFB01, .letters = "fi" },
    .{ .cp = 0xFB02, .letters = "fl" },
    .{ .cp = 0xFB03, .letters = "ffi" },
    .{ .cp = 0xFB04, .letters = "ffl" },
    .{ .cp = 0xFB05, .letters = "st" },
    .{ .cp = 0xFB06, .letters = "st" },
};

/// `[p for c in word.upper() if c in LETTERS for p in LETTERS[c].split()]` (`english.py:33`, `english_stress.py:90`)
/// over the word as given. Unlike `spell`, which reads the lowered word the cascades work on, this keeps what
/// uppercasing loses or expands (`ẞ` gives nothing, `ß` two S's, `İstanbul` no I).
fn spellUpper(a: std.mem.Allocator, word: []const u8, stress: bool) Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var it: []const u8 = word;
    while (it.len > 0) {
        const next = utf8Step(it);
        if (next.cp >= 'a' and next.cp <= 'z') {
            try appendLetter(&out, a, @intCast(next.cp - 'a'), stress);
        } else if (next.cp >= 'A' and next.cp <= 'Z') {
            try appendLetter(&out, a, @intCast(next.cp - 'A'), stress);
        } else for (upper_letters) |e| {
            if (e.cp == next.cp) for (e.letters) |c| try appendLetter(&out, a, c - 'a', stress);
        }
        it = next.rest;
    }
    return out.items;
}

// ── CamelCase (`english.py:52-56`) ──────────────────────────────────────────────────────────────────────────────

/// `re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+', word)`: the parts a CamelCase word is read as, byte offsets into
/// `word`. Non-ASCII bytes never match an ASCII class, so a part starts on a code point boundary.
fn camelParts(a: std.mem.Allocator, word: []const u8, out: *std.ArrayList([]const u8)) Error!void {
    var i: usize = 0;
    while (i < word.len) {
        if (upperRunEnd(word, i)) |e| {
            try out.append(a, word[i..e]);
            i = e;
        } else if (capitalizedEnd(word, i)) |e| {
            try out.append(a, word[i..e]);
            i = e;
        } else i += 1;
    }
}

fn isLowerByte(c: u8) bool {
    return c >= 'a' and c <= 'z';
}

fn isUpperByte(c: u8) bool {
    return c >= 'A' and c <= 'Z';
}

/// `[A-Z]+(?![a-z])`: a run of capitals, one shorter when a lowercase letter follows.
fn upperRunEnd(word: []const u8, start: usize) ?usize {
    var e = start;
    while (e < word.len and isUpperByte(word[e])) e += 1;
    if (e == start) return null;
    if (e < word.len and isLowerByte(word[e])) e -= 1;
    return if (e > start) e else null;
}

/// `[A-Z]?[a-z]+`.
fn capitalizedEnd(word: []const u8, start: usize) ?usize {
    var e = start;
    if (isUpperByte(word[e])) {
        e += 1;
        if (e >= word.len or !isLowerByte(word[e])) return null;
    }
    if (e >= word.len or !isLowerByte(word[e])) return null;
    while (e < word.len and isLowerByte(word[e])) e += 1;
    return e;
}

// ── the suffix rules (`english.py:32-42`, `english_stress.py:40-55`) ──────────────────────────────────────────────

const Suffix = enum { possessive, ers, es, s, ing, ed, er, ly };

/// The reference's order (`english.py:33`), which decides when two endings match.
const suffix_order = [_]struct { text: []const u8, kind: Suffix }{
    .{ .text = "'s", .kind = .possessive },
    .{ .text = "ers", .kind = .ers },
    .{ .text = "es", .kind = .es },
    .{ .text = "s", .kind = .s },
    .{ .text = "ing", .kind = .ing },
    .{ .text = "ed", .kind = .ed },
    .{ .text = "er", .kind = .er },
    .{ .text = "ly", .kind = .ly },
};

/// The endings for which the reference also tries `stem + "e"`.
fn addE(kind: Suffix) bool {
    return switch (kind) {
        .ing, .ed, .er, .ers => true,
        else => false,
    };
}

/// `english.py:38-42`: the tail a suffix appends, from the stem's last phone read without stress.
fn suffixTail(kind: Suffix, last: u8) []const u8 {
    const name = base[last];
    const tail_kind = switch (kind) {
        .possessive, .s, .es => if (containsName(&sibilant_names, name)) Tail.ih_z else if (isVoicelessName(name)) Tail.s else Tail.z,
        .ers => Tail.er_z,
        .ing => Tail.ih_ng,
        .ed => if (std.mem.eql(u8, name, "T") or std.mem.eql(u8, name, "D")) Tail.ih_d else if (isVoicelessName(name)) Tail.t else Tail.d,
        .er => Tail.er,
        .ly => Tail.l_iy,
    };
    return tails.table[@backingInt(tail_kind)];
}

// ── the pack ────────────────────────────────────────────────────────────────────────────────────────────────────

const Format = enum { phones, alts, count };

/// A compound candidate: the two words and the lexicon's stressed reading of the pair (`english_g2p.py:76`).
const Split = struct { x: []const u8, y: []const u8, phones: []const u8 };

const Candidate = struct { common: bool, dist: usize, weight: i64, phones: []const u8 };

fn lessCandidate(_: void, x: Candidate, y: Candidate) bool {
    if (x.common != y.common) return x.common; // a split of two common words comes first
    if (x.dist != y.dist) return x.dist < y.dist;
    if (x.weight != y.weight) return x.weight < y.weight;
    return lessSymbols(x.phones, y.phones);
}

/// Python compares the fourth tuple element (a list of phone strings) element by element.
fn lessSymbols(x: []const u8, y: []const u8) bool {
    const n = @min(x.len, y.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const xs = symbols[x[i] & 0x7F][@intFromBool(x[i] & 0x80 != 0)];
        const ys = symbols[y[i] & 0x7F][@intFromBool(y[i] & 0x80 != 0)];
        switch (std.mem.order(u8, xs, ys)) {
            .lt => return true,
            .gt => return false,
            .eq => {},
        }
    }
    return x.len < y.len;
}

fn validateSection(s: []const u8, format: Format) Error!void {
    if (s.len < 4) return error.BadPack;
    const n = u32at(s, 0);
    const head = 4 + 4 * n;
    if (head > s.len) return error.BadPack;
    var prev: ?[]const u8 = null;
    var end: usize = head;
    for (0..n) |i| {
        if (u32at(s, 4 + 4 * i) != end) return error.BadPack;
        const next = if (i + 1 < n) u32at(s, 4 + 4 * (i + 1)) else s.len;
        if (next <= end or next > s.len) return error.BadPack;
        const e = s[end..next];
        if (e.len < 2) return error.BadPack;
        const wlen = e[0];
        if (wlen == 0 or 1 + wlen > e.len) return error.BadPack;
        const w = e[1 .. 1 + wlen];
        for (w) |c| if (c < 0x21 or c > 0x7E) return error.BadPack;
        if (prev) |p| if (std.mem.order(u8, p, w) != .lt) return error.BadPack;
        prev = w;
        try validatePayload(e[1 + wlen ..], format);
        end = next;
    }
    if (end != s.len) return error.BadPack; // trailing bytes
}

fn validatePayload(p: []const u8, format: Format) Error!void {
    switch (format) {
        .phones => try validatePhones(p),
        .count => if (p.len != 4) return error.BadPack,
        .alts => {
            if (p.len < 1) return error.BadPack;
            const n = p[0];
            var i: usize = 1;
            for (0..n) |_| {
                if (i >= p.len) return error.BadPack;
                const k = p[i];
                if (i + 1 + k > p.len) return error.BadPack;
                try validatePhones(p[i .. i + 1 + k]);
                i += 1 + k;
            }
            if (i != p.len) return error.BadPack;
        },
    }
}

fn validatePhones(p: []const u8) Error!void {
    if (p.len < 2 or p[0] == 0 or 1 + p[0] != p.len) return error.BadPack;
    for (p[1..]) |c| if ((c & 0x7F) >= base.len) return error.BadPack;
}

/// The payload of `word` in `s`, or null: binary search over the sorted, contiguous entries.
fn find(s: []const u8, word: []const u8) ?[]const u8 {
    var lo: usize = 0;
    var hi: usize = u32at(s, 0);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const e = entry(s, mid);
        const w = e[1 .. 1 + e[0]];
        switch (std.mem.order(u8, word, w)) {
            .lt => hi = mid,
            .gt => lo = mid + 1,
            .eq => return e[1 + e[0] ..],
        }
    }
    return null;
}

fn entry(s: []const u8, i: usize) []const u8 {
    const n = u32at(s, 0);
    const start = u32at(s, 4 + 4 * i);
    const end = if (i + 1 < n) u32at(s, 4 + 4 * (i + 1)) else s.len;
    return s[start..end];
}

pub const Lexicon = struct {
    a: std.mem.Allocator,
    file: []u8,
    cmudict: []const u8,
    extra: []const u8,
    nbest: []const u8,
    voted: []const u8,
    common: []const u8,

    /// The four tables of `english.bin`, read once. Every check the format allows happens here: a truncated,
    /// unsorted or inconsistent file is `error.BadPack`, before any word is read.
    pub fn load(a: std.mem.Allocator, dir: []const u8) Error!Lexicon {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&buf, "{s}/english.bin", .{dir}) catch return error.PathTooLong;
        const io = std.Io.Threaded.global_single_threaded.io();
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.MissingTable;
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        const body = rs.interface.allocRemaining(a, .limited(64 << 20)) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.BadPack;
        errdefer a.free(body);
        if (body.len < 12 or !std.mem.eql(u8, body[0..4], "BENG")) return error.BadPack;
        if (u32at(body, 4) != 1 or u32at(body, 8) != 5) return error.BadPack;
        if (body.len < 12 + 8 * 5) return error.BadPack;
        var secs: [5][]const u8 = undefined;
        for (0..5) |i| {
            const off = u32at(body, 12 + 8 * i);
            const len = u32at(body, 16 + 8 * i);
            if (off < 12 + 8 * 5 or off > body.len or len > body.len - off) return error.BadPack;
            secs[i] = body[off .. off + len];
        }
        const lex = Lexicon{
            .a = a,
            .file = body,
            .cmudict = secs[0],
            .extra = secs[1],
            .nbest = secs[2],
            .voted = secs[3],
            .common = secs[4],
        };
        try validateSection(secs[0], .phones);
        try validateSection(secs[1], .phones);
        try validateSection(secs[2], .alts);
        try validateSection(secs[3], .phones);
        try validateSection(secs[4], .count);
        return lex;
    }

    pub fn deinit(self: *Lexicon) void {
        self.a.free(self.file);
    }

    /// The bytes the pack keeps in memory: the whole file, read once.
    pub fn bytes(self: *const Lexicon) u64 {
        return self.file.len;
    }

    /// How many words each table carries, for the pack receipt.
    pub fn cmudictWords(self: *const Lexicon) usize {
        return u32at(self.cmudict, 0);
    }

    pub fn extraWords(self: *const Lexicon) usize {
        return u32at(self.extra, 0);
    }

    pub fn nbestWords(self: *const Lexicon) usize {
        return u32at(self.nbest, 0);
    }

    pub fn votedWords(self: *const Lexicon) usize {
        return u32at(self.voted, 0);
    }

    pub fn commonWords(self: *const Lexicon) usize {
        return u32at(self.common, 0);
    }

    fn dictPhones(self: *const Lexicon, word: []const u8) ?[]const u8 {
        const p = find(self.cmudict, word) orelse return null;
        return p[1 .. 1 + p[0]];
    }

    fn extraPhones(self: *const Lexicon, w: []const u8) ?[]const u8 {
        const p = find(self.extra, w) orelse return null;
        return p[1 .. 1 + p[0]];
    }

    fn votedPhones(self: *const Lexicon, w: []const u8) ?[]const u8 {
        const p = find(self.voted, w) orelse return null;
        return p[1 .. 1 + p[0]];
    }

    fn commonCount(self: *const Lexicon, w: []const u8) ?i64 {
        const p = find(self.common, w) orelse return null;
        return u32at(p, 0);
    }

    // ── the cascade ──

    const Variant = enum { plain, stressed };
    const R = struct { phones: []const u8, how: How };

    /// `Lexicon.phones` (plain) and `StressLexicon.stressed` (stressed): one cascade, two phone tables.
    fn read(self: *const Lexicon, a: std.mem.Allocator, word: []const u8, variant: Variant, depth: u8) Error!?R {
        const w = try lowered(a, word);
        if (w.cps() == 0) return null;
        if (isUpper(word) and (w.cps() <= 3 or self.dictPhones(w.bytes) == null)) {
            return .{ .phones = try spell(a, w, variant == .stressed), .how = .letters };
        }
        if (self.dictPhones(w.bytes)) |p| return .{ .phones = try asVariant(a, p, variant), .how = .dict };
        if (try self.suffix(a, w, variant)) |p| return .{ .phones = p, .how = .suffix };
        if (depth < 4) {
            var parts: std.ArrayList([]const u8) = .empty;
            try camelParts(a, word, &parts);
            if (parts.items.len > 1) {
                var whole: std.ArrayList(u8) = .empty;
                var ok = true;
                for (parts.items) |part| {
                    const r = try self.read(a, part, variant, depth + 1);
                    if (r == null or r.?.phones.len == 0) {
                        ok = false; // `all(o[0] ...)`: an empty reading is falsy too
                        break;
                    }
                    try whole.appendSlice(a, r.?.phones);
                }
                if (ok) return .{ .phones = whole.items, .how = .camel };
            }
        }
        if (w.cps() >= 6) {
            if (try self.segment(a, w, variant)) |p| return .{ .phones = p, .how = .compound };
        }
        return null;
    }

    /// `english.py:32-42`: the first ending (in the reference's order) whose stem, or stem + `e`, is a word.
    fn suffix(self: *const Lexicon, a: std.mem.Allocator, w: Lowered, variant: Variant) Error!?[]const u8 {
        const n = w.cps();
        for (suffix_order) |suf| {
            if (!std.mem.endsWith(u8, w.bytes, suf.text)) continue;
            const stem = w.bytes[0 .. w.bytes.len - suf.text.len]; // the ending is ASCII
            const stem_cps = n - suf.text.len;
            var candidates: [2][]const u8 = undefined;
            var count: usize = 1;
            candidates[0] = stem;
            if (addE(suf.kind)) {
                candidates[1] = try std.mem.concat(a, u8, &.{ stem, "e" });
                count = 2;
            }
            for (candidates[0..count], 0..) |cand, which| {
                if (stem_cps + which < 3) continue; // `len(s) >= 3` per candidate: the `e` form is one longer
                const stem_phones = self.dictPhones(cand) orelse continue;
                var out: std.ArrayList(u8) = .empty;
                try out.appendSlice(a, try asVariant(a, stem_phones, variant));
                try out.appendSlice(a, suffixTail(suf.kind, stem_phones[stem_phones.len - 1] & 0x7F));
                return out.items;
            }
        }
        return null;
    }

    /// `english.py:43-49`: the fewest dictionary words that spell `w`, the longest first word among equals. The
    /// reference recurses on suffixes; this fills the same search bottom-up so a long word cannot exhaust the stack.
    fn segment(self: *const Lexicon, a: std.mem.Allocator, w: Lowered, variant: Variant) Error!?[]const u8 {
        const Best = struct { words: usize, first: usize, whole_tail: bool };
        const n = w.cps();
        const best = try a.alloc(?Best, n + 1);
        @memset(best, null);
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            if (n - i < 5) continue; // `range(len(w) - 2, 2, -1)` needs at least one k >= 3
            var k = n - i - 2;
            while (k >= 3) : (k -= 1) {
                if (self.dictPhones(w.bytes[w.offs[i]..w.offs[i + k]]) == null) continue;
                const rest_cps = n - i - k;
                const whole_tail = rest_cps >= 2 and self.dictPhones(w.bytes[w.offs[i + k]..w.offs[n]]) != null;
                const total: ?usize = if (whole_tail)
                    2
                else if (rest_cps >= 6 and best[i + k] != null)
                    1 + best[i + k].?.words
                else
                    null;
                if (total) |t| {
                    if (best[i] == null or t < best[i].?.words) best[i] = .{ .words = t, .first = k, .whole_tail = whole_tail };
                }
            }
        }
        if (best[0] == null) return null;
        var out: std.ArrayList(u8) = .empty;
        var j: usize = 0;
        while (j < n) {
            const b = best[j] orelse return null;
            const head = self.dictPhones(w.bytes[w.offs[j]..w.offs[j + b.first]]) orelse return null;
            try out.appendSlice(a, try asVariant(a, head, variant));
            const tail_start = j + b.first;
            if (b.whole_tail) {
                const rest = self.dictPhones(w.bytes[w.offs[tail_start]..w.offs[n]]) orelse return null;
                try out.appendSlice(a, try asVariant(a, rest, variant));
                j = n;
            } else j = tail_start;
        }
        return out.items;
    }

    // ── the out-of-vocabulary reader (`english_g2p.py:52-140`) ──

    /// `english_g2p.py:73-77`: every split of `w` into two dictionary words, the first of >= 3 letters or a prefix,
    /// ascending by the first word's length.
    fn splits(self: *const Lexicon, a: std.mem.Allocator, w: Lowered, out: *std.ArrayList(Split)) Error!void {
        const n = w.cps();
        if (n < 4) return;
        var k: usize = 2;
        while (k <= n - 2) : (k += 1) {
            const y = w.bytes[w.offs[k]..];
            const y_phones = self.dictPhones(y) orelse continue;
            const x = w.bytes[0..w.offs[k]];
            if (k >= 3) {
                if (self.dictPhones(x)) |x_phones| {
                    try out.append(a, .{ .x = x, .y = y, .phones = try std.mem.concat(a, u8, &.{ x_phones, y_phones }) });
                }
            } else if (prefixIndex(x)) |p| {
                if (n - k >= 4) try out.append(a, .{ .x = x, .y = y, .phones = try std.mem.concat(a, u8, &.{ prefixCodes(p), y_phones }) });
            }
        }
    }

    fn prefixIndex(x: []const u8) ?usize {
        for (prefix_names, 0..) |name, i| if (std.mem.eql(u8, name, x)) return i;
        return null;
    }

    /// `english_g2p.py:69-71`: at most four candidates, the table's when it has any, else the model's.
    fn nbestOf(self: *const Lexicon, a: std.mem.Allocator, w: []const u8, src: Source) Error![]const []const u8 {
        var out: std.ArrayList([]const u8) = .empty;
        if (find(self.nbest, w)) |payload| {
            const count = payload[0];
            var i: usize = 1;
            for (0..@min(count, 4)) |_| {
                const len = payload[i];
                try out.append(a, payload[i + 1 .. i + 1 + len]);
                i += 1 + len;
            }
        }
        if (out.items.len == 0) { // `out if out or self.g2p is None else ...`
            const input = try src.ask(src.ctx, a, w);
            for (input[0..@min(input.len, 4)]) |cand| {
                var codes: std.ArrayList(u8) = .empty;
                for (cand) |symbol| try codes.append(a, try packedCode(symbol));
                try out.append(a, codes.items);
            }
        }
        return out.items;
    }

    fn packedCode(symbol: []const u8) Error!u8 {
        const p = try Phone.parse(symbol);
        return p.code | (if (p.stressed) @as(u8, 0x80) else 0);
    }

    /// The reader's answer before conversion to `Phone`s: packed phone codes, as the pack and the cascade hold them.
    const Packed = struct { list: [][]const u8, how: How };

    /// `english_g2p.py:79-100`: the compound referee. `ph` is the lexicon's own reading of the pair.
    fn compound(self: *const Lexicon, a: std.mem.Allocator, w: []const u8, ph: []const u8, src: Source) Error!Packed {
        if (self.extraPhones(w)) |p| return .{ .list = try onePhones(a, p), .how = .extra };
        const nb = try self.nbestOf(a, w, src);
        if (nb.len == 0) return .{ .list = try onePhones(a, ph), .how = .compound };
        const lw = try loweredOf(a, w, false);
        const top = try unstress(a, nb[0]);

        var split_list: std.ArrayList(Split) = .empty;
        try self.splits(a, lw, &split_list);

        var cands: std.ArrayList(Candidate) = .empty;
        for (split_list.items) |s| {
            const weight = try self.both(a, s);
            const common = weight >= 20;
            const dist = distance(try unstress(a, s.phones), top);
            if (!common and dist > 1) continue;
            try cands.append(a, .{ .common = common, .dist = dist, .weight = -weight, .phones = s.phones });
        }
        std.mem.sort(Candidate, cands.items, {}, lessCandidate);

        if (cands.items.len > 0 and cands.items[0].common) { // two common words: one reading, the aligner has no say
            const chosen = cands.items[0].phones;
            return .{ .list = try onePhones(a, chosen), .how = if (std.mem.eql(u8, chosen, ph)) .compound else .split };
        }
        var first: []const u8 = if (cands.items.len > 0) cands.items[0].phones else nb[0];
        const voted = self.votedPhones(w);
        if (voted) |v| first = v;

        var out: std.ArrayList([]const u8) = .empty;
        try out.append(a, first);
        if (cands.items.len > 0 and !std.mem.eql(u8, cands.items[0].phones, first)) try out.append(a, cands.items[0].phones);
        for (nb) |p| if (!containsPhone(out.items, p)) try out.append(a, p);
        if (!containsPhone(out.items, ph)) try out.append(a, ph);

        var has_ph = false;
        for (out.items[0..@min(5, out.items.len)]) |p| has_ph = has_ph or std.mem.eql(u8, p, ph);
        if (!has_ph) {
            const keep = @min(4, out.items.len);
            out.shrinkRetainingCapacity(keep);
            try out.append(a, ph);
        }
        const how: How = if (voted != null) .voted else if (std.mem.eql(u8, first, ph)) .compound else .g2p;
        return .{ .list = out.items[0..@min(5, out.items.len)], .how = how };
    }

    fn containsPhone(list: []const []const u8, p: []const u8) bool {
        for (list) |q| if (std.mem.eql(u8, q, p)) return true;
        return false;
    }

    fn both(self: *const Lexicon, a: std.mem.Allocator, s: Split) Error!i64 {
        if (prefixIndex(s.x) != null) return @max(try self.freq(a, s.y), 20);
        return @min(try self.freq(a, s.x), try self.freq(a, s.y));
    }

    /// `english_g2p.py:87`: a hand prefix is always common; a word that is only its letter names never is.
    fn freq(self: *const Lexicon, a: std.mem.Allocator, w: []const u8) Error!i64 {
        if (prefixIndex(w) != null) return 1_000_000;
        const raw = self.dictPhones(w) orelse return 0;
        const l = try lowered(a, w);
        if (l.cps() < 3) return 0;
        if (std.mem.eql(u8, try unstress(a, raw), try spell(a, l, false))) return 0;
        return self.commonCount(w) orelse 0;
    }

    /// `english_g2p.py:116-135`.
    fn altsImpl(self: *const Lexicon, a: std.mem.Allocator, word: []const u8, src: Source) Error!Packed {
        if (try self.read(a, word, .stressed, 0)) |r| {
            if (r.how != .compound) return .{ .list = try onePhones(a, r.phones), .how = r.how };
            return self.compound(a, try keyOf(a, word), r.phones, src);
        }
        const w = try keyOf(a, word);
        if (self.extraPhones(w)) |p| return .{ .list = try onePhones(a, p), .how = .extra };
        const lw = try loweredOf(a, w, false);
        if (lw.cps() >= 6) {
            var pre: std.ArrayList(Split) = .empty;
            try self.splits(a, lw, &pre);
            for (pre.items) |s| {
                if (prefixIndex(s.x) != null) return .{ .list = try onePhones(a, s.phones), .how = .split };
            }
        }
        var out: std.ArrayList([]const u8) = .empty;
        var how: How = .g2p;
        const nb = try self.nbestOf(a, w, src);
        if (self.votedPhones(w)) |v| {
            try out.append(a, v);
            for (nb) |p| if (!std.mem.eql(u8, p, v)) try out.append(a, p);
            how = .voted;
        } else {
            try out.appendSlice(a, nb);
        }
        if (lw.cps() <= 5) {
            const sp = try spell(a, lw, true);
            if (sp.len > 0 and !hasVowelLetter(w) and how != .voted) {
                var head: std.ArrayList([]const u8) = .empty;
                try head.append(a, sp);
                for (out.items) |p| if (!std.mem.eql(u8, p, sp)) try head.append(a, p);
                out = head;
            } else if (sp.len > 0 and !containsPhone(out.items, sp)) {
                try out.append(a, sp);
            }
        }
        return if (out.items.len > 0) .{ .list = out.items, .how = how } else .{ .list = &.{}, .how = .unknown };
    }

    // ── the public surface ──

    /// `english.Lexicon.phones`: the word's phones without stress digits, or `.unknown` with no phones.
    pub fn lookup(self: *const Lexicon, a: std.mem.Allocator, word: []const u8) Error!Reading {
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        const r = try self.read(arena_state.allocator(), word, .plain, 0) orelse
            return .{ .phones = &.{}, .how = .unknown };
        return .{ .phones = try convert(a, r.phones), .how = r.how };
    }

    /// `english.Lexicon.spell` (`english.py:32-33`): the word's letter names, unstressed, as `frontend_cs.py:33` reads
    /// a word the cascade cannot (`spell_unknown=True`, the serve path's setting). No phone when the word's uppercase
    /// form has no ASCII letter, which the front end refuses as `unreadable_latin_token`.
    pub fn spelling(self: *const Lexicon, a: std.mem.Allocator, word: []const u8) Error![]Phone {
        var arena_state = std.heap.ArenaAllocator.init(self.a);
        defer arena_state.deinit();
        return convert(a, try spellUpper(arena_state.allocator(), word, false));
    }

    /// `StressLexicon.read(word, spell_unknown=True)` (`english_stress.py:92-97`): the stressed reading, its letter
    /// names when the cascade cannot, which `engine.py:708-711` compares with the front end's phones; null when
    /// neither gives a phone (`ph or None`).
    pub fn stressed(self: *const Lexicon, a: std.mem.Allocator, word: []const u8) Error!?[]Phone {
        var arena_state = std.heap.ArenaAllocator.init(self.a);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const r = (try self.read(arena, word, .stressed, 0)) orelse
            R{ .phones = try spellUpper(arena, word, true), .how = .unknown };
        const phones = try convert(a, r.phones);
        if (phones.len == 0) {
            a.free(phones);
            return null;
        }
        return phones;
    }

    /// `Reader.alts` (`english_g2p.py:116-135`): the stressed readings the engine may use, best first, and how the
    /// reference reached the first. `src` is the out-of-vocabulary model, asked only where the reference's would run.
    pub fn altsWith(self: *const Lexicon, a: std.mem.Allocator, word: []const u8, src: Source) Error!Alternatives {
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        const r = try self.altsImpl(arena_state.allocator(), word, src);
        const list = try a.alloc([]Phone, r.list.len);
        var done: usize = 0;
        errdefer {
            for (list[0..done]) |p| a.free(p);
            a.free(list);
        }
        for (r.list, 0..) |p, i| {
            list[i] = try convert(a, p);
            done = i + 1;
        }
        return .{ .list = list, .how = r.how };
    }

    /// `alts` on a recorded n-best.
    pub fn alts(self: *const Lexicon, a: std.mem.Allocator, word: []const u8, nbest: Nbest) Error!Alternatives {
        const recorded = Recorded{ .input = nbest };
        return self.altsWith(a, word, .{ .ctx = @ptrCast(@constCast(&recorded)), .ask = Recorded.ask });
    }

    /// `Reader.split_at` (`english_g2p.py:102-114`): the byte where a real compound the reader splits differently
    /// becomes two words, or null. `src` as in `altsWith`.
    pub fn splitAtWith(self: *const Lexicon, word: []const u8, src: Source) Error!?usize {
        var arena_state = std.heap.ArenaAllocator.init(self.a);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const r = try self.read(a, word, .stressed, 0) orelse return null;
        if (r.how != .compound) return null;
        const w = try keyOf(a, word);
        const plain_lower = try lower(a, word, false);
        if (!std.mem.eql(u8, w, plain_lower)) return null;
        if (self.extraPhones(w) != null) return null;
        const alternatives = try self.compound(a, w, r.phones, src);
        if (alternatives.how != .split) return null;
        const lw = try loweredOf(a, w, false);
        var split_list: std.ArrayList(Split) = .empty;
        try self.splits(a, lw, &split_list);
        for (split_list.items) |s| {
            if (std.mem.eql(u8, s.phones, alternatives.list[0]) and prefixIndex(s.x) == null and cpLen(s.y) >= 3)
                return s.x.len;
        }
        return null;
    }

    /// `splitAt` on a recorded n-best.
    pub fn splitAt(self: *const Lexicon, word: []const u8, nbest: Nbest) Error!?usize {
        const recorded = Recorded{ .input = nbest };
        return self.splitAtWith(word, .{ .ctx = @ptrCast(@constCast(&recorded)), .ask = Recorded.ask });
    }

    /// A `Source` that answers every key with the same candidates.
    const Recorded = struct {
        input: Nbest,

        fn ask(ctx: *anyopaque, _: std.mem.Allocator, _: []const u8) Error!Nbest {
            const self: *const Recorded = @ptrCast(@alignCast(ctx));
            return self.input;
        }
    };
};

// ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────

/// A phone sequence as the variant wants it: the pack's own bytes when stressed, an unstressed copy otherwise.
fn asVariant(a: std.mem.Allocator, phones: []const u8, variant: Lexicon.Variant) Error![]const u8 {
    return if (variant == .stressed) phones else unstress(a, phones);
}

fn unstress(a: std.mem.Allocator, phones: []const u8) Error![]const u8 {
    const out = try a.alloc(u8, phones.len);
    for (out, phones) |*o, p| o.* = p & 0x7F;
    return out;
}

fn hasVowelLetter(w: []const u8) bool {
    for (w) |c| if (c == 'a' or c == 'e' or c == 'i' or c == 'o' or c == 'u' or c == 'y') return true;
    return false;
}

/// `english_g2p.py:43-49`, over unstressed phone codes.
fn distance(x: []const u8, y: []const u8) usize {
    var prev: [1024]usize = undefined;
    var row: [1024]usize = undefined;
    const n = @min(x.len, 1023);
    const m = @min(y.len, 1023);
    for (0..m + 1) |j| prev[j] = j;
    for (1..n + 1) |i| {
        row[0] = i;
        for (1..m + 1) |j| {
            const differ: usize = @intFromBool(x[i - 1] != y[j - 1]);
            row[j] = @min(@min(row[j - 1] + 1, prev[j] + 1), prev[j - 1] + differ);
        }
        @memcpy(prev[0 .. m + 1], row[0 .. m + 1]);
    }
    return prev[m];
}

fn u32at(s: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, s[i..][0..4], .little);
}

fn onePhones(a: std.mem.Allocator, phones: []const u8) Error![][]const u8 {
    const out = try a.alloc([]const u8, 1);
    out[0] = phones;
    return out;
}

fn cpLen(s: []const u8) usize {
    return std.unicode.utf8CountCodepoints(s) catch s.len;
}

fn convert(a: std.mem.Allocator, codes: []const u8) Error![]Phone {
    const out = try a.alloc(Phone, codes.len);
    for (out, codes) |*p, c| p.* = .{ .code = c & 0x7F, .stressed = c & 0x80 != 0 };
    return out;
}

// ── tests ──

const testing = std.testing;
const fxm = @import("fixture.zig");

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn packPath() ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_ENGLISH_PACK") orelse return null;
    return std.mem.span(z);
}

fn textAt(case: std.json.Value, key: []const u8) ![]const u8 {
    return switch (try fxm.Fixture.at(case, key)) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn stringsOf(a: std.mem.Allocator, v: std.json.Value) ![][]const u8 {
    if (v != .array) return error.BadFixture;
    const out = try a.alloc([]const u8, v.array.items.len);
    for (v.array.items, 0..) |item, i| {
        if (item != .string) return error.BadFixture;
        out[i] = item.string;
    }
    return out;
}

fn nestOf(a: std.mem.Allocator, v: std.json.Value) ![][]const []const u8 {
    if (v != .array) return error.BadFixture;
    const out = try a.alloc([]const []const u8, v.array.items.len);
    for (v.array.items, 0..) |item, i| out[i] = try stringsOf(a, item);
    return out;
}

/// `"en_AA en_AY1"`: one packet of symbols, or nothing when the reference read no phones.
fn packedString(a: std.mem.Allocator, symbols_in: []const []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (symbols_in, 0..) |s, i| {
        if (i > 0) try out.append(a, ' ');
        try out.appendSlice(a, "en_");
        try out.appendSlice(a, s);
    }
    return out.items;
}

fn listString(a: std.mem.Allocator, list: []const []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (list, 0..) |alt, i| {
        if (i > 0) try out.appendSlice(a, " | ");
        try out.appendSlice(a, alt);
    }
    return out.items;
}

fn phoneString(a: std.mem.Allocator, phones: []const Phone) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (phones, 0..) |p, i| {
        if (i > 0) try out.append(a, ' ');
        try out.appendSlice(a, p.symbol());
    }
    return out.items;
}

fn symbolNames(a: std.mem.Allocator, codes: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (codes, 0..) |c, i| {
        if (i > 0) try out.append(a, ' ');
        try out.appendSlice(a, base[c & 0x7F]);
        if (c & 0x80 != 0) try out.append(a, '1');
    }
    return out.items;
}

test "tts_bluemagpie_v2 english: the reference's readings on the corpus" {
    const path = fxm.fixturePath("ENGLISH") orelse return error.SkipZigTest;
    const dir = packPath() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var lex = try Lexicon.load(a, dir);
    defer lex.deinit();
    var fixture = try fxm.Fixture.open(a, path);
    defer fixture.deinit();
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();

    var checked: usize = 0;
    for (try fixture.list(null, "cases")) |case| {
        const word = try textAt(case, "word");
        const want_phones_value = try fxm.Fixture.at(case, "phones");
        const want_phones: []const []const u8 = if (want_phones_value == .null) &.{} else try stringsOf(ar, want_phones_value);
        const want_phone_text = try packedString(ar, want_phones);
        const want_how = try textAt(case, "how");

        const got = try lex.lookup(a, word);
        defer got.deinit(a);
        const got_phones = try phoneString(ar, got.phones);
        if (!std.mem.eql(u8, got_phones, want_phone_text) or !std.mem.eql(u8, @tagName(got.how), want_how))
            std.debug.print("english lookup {s}: got [{s}] {s}, want [{s}] {s}\n", .{ word, got_phones, @tagName(got.how), want_phone_text, want_how });
        try testing.expectEqualStrings(want_phone_text, got_phones);
        try testing.expectEqualStrings(want_how, @tagName(got.how));

        const got_stressed = try lex.stressed(a, word);
        defer if (got_stressed) |p| a.free(p);
        const want_stressed = try fxm.Fixture.at(case, "stressed");
        if (want_stressed == .null) {
            try testing.expect(got_stressed == null);
        } else {
            const got_text = try phoneString(ar, got_stressed orelse return error.TestUnexpectedResult);
            const want_text = try packedString(ar, try stringsOf(ar, want_stressed));
            if (!std.mem.eql(u8, got_text, want_text))
                std.debug.print("english stressed {s}: got [{s}], want [{s}]\n", .{ word, got_text, want_text });
            try testing.expectEqualStrings(want_text, got_text);
        }
        const got_spelled = try lex.spelling(a, word);
        defer a.free(got_spelled);
        const got_spelled_text = try phoneString(ar, got_spelled);
        const want_spelled_text = try packedString(ar, try stringsOf(ar, try fxm.Fixture.at(case, "spelled")));
        if (!std.mem.eql(u8, got_spelled_text, want_spelled_text))
            std.debug.print("english spelling {s}: got [{s}], want [{s}]\n", .{ word, got_spelled_text, want_spelled_text });
        try testing.expectEqualStrings(want_spelled_text, got_spelled_text);

        const nbest = try nestOf(ar, try fxm.Fixture.at(case, "nbest"));
        var nbest_in: std.ArrayList([]const []const u8) = .empty;
        for (nbest) |cand| {
            var symbols_in: std.ArrayList([]const u8) = .empty;
            for (cand) |s| try symbols_in.append(ar, s);
            try nbest_in.append(ar, symbols_in.items);
        }
        const alternatives = try lex.alts(a, word, nbest_in.items);
        defer alternatives.deinit(a);

        var got_alt_list: std.ArrayList([]const u8) = .empty;
        for (alternatives.list) |p| try got_alt_list.append(ar, try phoneString(ar, p));
        const got_alt_text = try listString(ar, got_alt_list.items);
        const want_alts_value = try fxm.Fixture.at(case, "alts");
        const want_alt_list: []const []const []const u8 = if (want_alts_value == .null) &.{} else try nestOf(ar, want_alts_value);
        var want_alts: std.ArrayList([]const u8) = .empty;
        for (want_alt_list) |alt| try want_alts.append(ar, try packedString(ar, alt));
        const want_alt_text = try listString(ar, want_alts.items);
        const want_alts_how = try textAt(case, "alts_how");
        if (!std.mem.eql(u8, got_alt_text, want_alt_text) or !std.mem.eql(u8, @tagName(alternatives.how), want_alts_how))
            std.debug.print("english alts {s}: got [{s}] {s}, want [{s}] {s}\n", .{ word, got_alt_text, @tagName(alternatives.how), want_alt_text, want_alts_how });
        try testing.expectEqualStrings(want_alt_text, got_alt_text);
        try testing.expectEqualStrings(want_alts_how, @tagName(alternatives.how));

        const want_split: ?usize = switch (try fxm.Fixture.at(case, "split_at")) {
            .integer => |i| @intCast(i),
            .null => null,
            else => return error.BadFixture,
        };
        const got_split = try lex.splitAt(word, nbest_in.items);
        if (want_split != got_split) std.debug.print("english splitAt {s}: got {?}, want {?}\n", .{ word, got_split, want_split });
        try testing.expectEqual(want_split, got_split);

        // Behind a `Source` the readings are the same, and the model is asked exactly where the reference's `Reader` asked its stub.
        var ask = Ask{ .a = a, .answer = nbest_in.items };
        defer ask.deinit();
        const lazy = try lex.altsWith(a, word, .{ .ctx = &ask, .ask = Ask.ask });
        var lazy_list: std.ArrayList([]const u8) = .empty;
        for (lazy.list) |p| try lazy_list.append(ar, try phoneString(ar, p));
        const lazy_text = try listString(ar, lazy_list.items);
        const lazy_how = @tagName(lazy.how);
        lazy.deinit(a);
        const lazy_asked = try stringsOf(ar, try fxm.Fixture.at(case, "asked"));
        if (!std.mem.eql(u8, lazy_text, want_alt_text) or !std.mem.eql(u8, lazy_how, want_alts_how) or lazy_asked.len != ask.asked.items.len)
            std.debug.print("english altsWith {s}: got [{s}] {s} asked {d}, want [{s}] {s} asked {d}\n", .{ word, lazy_text, lazy_how, ask.asked.items.len, want_alt_text, want_alts_how, lazy_asked.len });
        try testing.expectEqualStrings(want_alt_text, lazy_text);
        try testing.expectEqualStrings(want_alts_how, lazy_how);
        try expectKeys(ask.asked.items, lazy_asked);
        ask.clear();
        const lazy_split = try lex.splitAtWith(word, .{ .ctx = &ask, .ask = Ask.ask });
        if (want_split != lazy_split) std.debug.print("english splitAtWith {s}: got {?}, want {?}\n", .{ word, lazy_split, want_split });
        try testing.expectEqual(want_split, lazy_split);
        const split_asked = try stringsOf(ar, try fxm.Fixture.at(case, "split_asked"));
        if (split_asked.len != ask.asked.items.len)
            std.debug.print("english splitAtWith {s}: asked {d}, the reference {d}\n", .{ word, ask.asked.items.len, split_asked.len });
        try expectKeys(ask.asked.items, split_asked);
        checked += 1;
    }
    try testing.expect(checked >= 300);
}

test "tts_bluemagpie_v2 english: the model is asked only where the reference's would run" {
    const a = testing.allocator;
    // Four sections in memory, in the file's layout: `cat` and `dog` in the dictionary, `xx` in `extra.dict`, `twn` in
    // the n-best table, and nothing voted or counted.
    const S = struct {
        const Entry = struct { word: []const u8, lists: []const []const []const u8 };

        fn build(out: []u8, entries: []const Entry, kind: Format) []const u8 {
            var off = 4 + 4 * entries.len;
            for (entries, 0..) |e, i| {
                std.mem.writeInt(u32, out[4 + 4 * i ..][0..4], @intCast(off), .little);
                out[off] = @intCast(e.word.len);
                off += 1;
                @memcpy(out[off..][0..e.word.len], e.word);
                off += e.word.len;
                const lists = if (kind == .phones) e.lists[0..1] else e.lists;
                out[off] = @intCast(lists.len);
                off += 1;
                for (lists) |l| {
                    if (kind == .alts) {
                        out[off] = @intCast(l.len);
                        off += 1;
                    }
                    for (l, 0..) |s, k| out[off + k] = symbolCode(s).?;
                    off += l.len;
                }
            }
            std.mem.writeInt(u32, out[0..4], @intCast(entries.len), .little);
            return out[0..off];
        }
    };
    var buf: [4][256]u8 = undefined;
    var no_file = [_]u8{};
    const empty = S.build(&buf[3], &.{}, .phones);
    const lex = Lexicon{
        .a = a,
        .file = &no_file,
        .cmudict = S.build(&buf[0], &.{ .{ .word = "cat", .lists = &.{&.{ "K", "AE", "T" }} }, .{ .word = "dog", .lists = &.{&.{ "D", "AO", "G" }} } }, .phones),
        .extra = S.build(&buf[1], &.{.{ .word = "xx", .lists = &.{&.{"Z"}} }}, .phones),
        .nbest = S.build(&buf[2], &.{.{ .word = "twn", .lists = &.{ &.{"T"}, &.{"UW"} } }}, .alts),
        .voted = empty,
        .common = empty,
    };
    var ask = Ask{ .a = a, .answer = &.{&.{ "Z", "IY" }} };
    defer ask.deinit();
    const src = Source{ .ctx = &ask, .ask = Ask.ask };
    for ([_][]const u8{ "cat", "twn", "xx", "catdog", "zzzz" }) |word| {
        const alternatives = try lex.altsWith(a, word, src);
        alternatives.deinit(a);
    }
    // A dictionary word, a tabled word and a name in `extra.dict` never reach the model; a compound and an unseen word do.
    try testing.expectEqual(@as(usize, 2), ask.asked.items.len);
    try testing.expectEqualStrings("catdog", ask.asked.items[0]);
    try testing.expectEqualStrings("zzzz", ask.asked.items[1]);
    try testing.expect((try lex.splitAtWith("cat", src)) == null);
    try testing.expectEqual(@as(usize, 2), ask.asked.items.len);
    _ = try lex.splitAtWith("catdog", src);
    try testing.expectEqual(@as(usize, 3), ask.asked.items.len);
    try testing.expectEqualStrings("catdog", ask.asked.items[2]);
}

/// A `Source` that notes every key it is asked for and answers each with the same candidates.
const Ask = struct {
    a: std.mem.Allocator,
    answer: Nbest = &.{},
    asked: std.ArrayList([]const u8) = .empty,

    fn ask(ctx: *anyopaque, _: std.mem.Allocator, key: []const u8) Error!Nbest {
        const self: *Ask = @ptrCast(@alignCast(ctx));
        try self.asked.append(self.a, try self.a.dupe(u8, key));
        return self.answer;
    }

    fn clear(self: *Ask) void {
        for (self.asked.items) |key| self.a.free(key);
        self.asked.clearRetainingCapacity();
    }

    fn deinit(self: *Ask) void {
        self.clear();
        self.asked.deinit(self.a);
    }
};

fn expectKeys(got: []const []const u8, want: []const []const u8) !void {
    try testing.expectEqual(want.len, got.len);
    for (got, want) |g, w| try testing.expectEqualStrings(w, g);
}

test "tts_bluemagpie_v2 english: a truncated, unsorted or inconsistent table is refused by name" {
    // Two one-phone words, "aa" = AA and "ab" = AE: `u32 n`, `n` offsets, then the records.
    var buf: [64]u8 = undefined;
    std.mem.writeInt(u32, buf[0..4], 2, .little);
    std.mem.writeInt(u32, buf[4..8], 12, .little);
    std.mem.writeInt(u32, buf[8..12], 17, .little);
    @memcpy(buf[12..17], &[_]u8{ 2, 'a', 'a', 1, 0 });
    @memcpy(buf[17..22], &[_]u8{ 2, 'a', 'b', 1, 1 });
    const good = buf[0..22];
    try validateSection(good, .phones);
    try testing.expectEqual(@as(u8, 0), find(good, "aa").?[1]);
    try testing.expectEqual(@as(u8, 1), find(good, "ab").?[1]);
    try testing.expect(find(good, "ac") == null);
    try testing.expectError(error.BadPack, validateSection(good[0 .. good.len - 1], .phones));
    var copy: [64]u8 = undefined;
    @memcpy(copy[0..22], good);
    copy[16] = 39; // a phone code outside the 39 symbols
    try testing.expectError(error.BadPack, validateSection(copy[0..22], .phones));
    @memcpy(copy[0..22], good);
    std.mem.writeInt(u32, copy[8..12], 16, .little); // an entry offset that skips a byte
    try testing.expectError(error.BadPack, validateSection(copy[0..22], .phones));
    @memcpy(copy[0..22], good);
    @memcpy(copy[12..17], &[_]u8{ 2, 'a', 'b', 1, 0 }); // the words must ascend
    try testing.expectError(error.BadPack, validateSection(copy[0..22], .phones));
    @memcpy(copy[0..22], good);
    copy[12] = 0; // an empty word
    try testing.expectError(error.BadPack, validateSection(copy[0..22], .phones));
    // An alternatives entry: one candidate of one phone, then an alternative cut short.
    var alts: [32]u8 = undefined;
    std.mem.writeInt(u32, alts[0..4], 1, .little);
    std.mem.writeInt(u32, alts[4..8], 8, .little);
    @memcpy(alts[8..13], &[_]u8{ 1, 'x', 1, 1, 0 }); // one alternative of one phone (AA)
    try validateSection(alts[0..13], .alts);
    alts[10] = 2; // the alternative claims two phones where one is stored
    try testing.expectError(error.BadPack, validateSection(alts[0..13], .alts));
    // A count entry is exactly four bytes.
    var counts: [16]u8 = undefined;
    std.mem.writeInt(u32, counts[0..4], 1, .little);
    std.mem.writeInt(u32, counts[4..8], 8, .little);
    @memcpy(counts[8..14], &[_]u8{ 1, 'x', 7, 0, 0, 0 });
    try validateSection(counts[0..14], .count);
    try testing.expectError(error.BadPack, validateSection(counts[0..13], .count));
}

test "tts_bluemagpie_v2 english: case folding is the interpreter's" {
    try testing.expect(isUpper("HELLO") and isUpper("ÉCOLE") and isUpper("ＡＢＣ") and isUpper("ΑΒΓ"));
    try testing.expect(isUpper("İ") and isUpper("\u{212A}") and isUpper("ẞ") and isUpper("Ⅰ"));
    try testing.expect(!isUpper("Hello") and !isUpper("café") and !isUpper("école") and !isUpper("日本語"));
    try testing.expect(!isUpper("123") and !isUpper("😀") and !isUpper("ａｂｃ") and !isUpper("Привет"));
    try testing.expect(isUpper("Ǆ") and !isUpper("ǅ"));
}

test "tts_bluemagpie_v2 english: the CamelCase split is `re.findall`'s" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const expect = struct {
        fn parts(alloc: std.mem.Allocator, w: []const u8, want: []const []const u8) !void {
            var list: std.ArrayList([]const u8) = .empty;
            try camelParts(alloc, w, &list);
            try testing.expectEqual(@as(usize, want.len), list.items.len);
            for (list.items, want) |got, expected| try testing.expectEqualStrings(expected, got);
        }
    };
    try expect.parts(ar, "ChatGPT", &.{ "Chat", "GPT" });
    try expect.parts(ar, "iPhone", &.{ "i", "Phone" });
    try expect.parts(ar, "YouTube", &.{ "You", "Tube" });
    try expect.parts(ar, "McDonald", &.{ "Mc", "Donald" });
    try expect.parts(ar, "Hello", &.{"Hello"});
    try expect.parts(ar, "hello.", &.{"hello"});
    try expect.parts(ar, "ＡＢＣ", &.{});
    try expect.parts(ar, "ABCdef", &.{ "AB", "Cdef" });
    try expect.parts(ar, "aBC", &.{ "a", "BC" });
    try expect.parts(ar, "ABC", &.{"ABC"});
}

test "tts_bluemagpie_v2 english: the suffix rules' endings" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const nameOf = struct {
        fn of(alloc: std.mem.Allocator, kind: Suffix, last: []const u8) ![]const u8 {
            return symbolNames(alloc, suffixTail(kind, symbolCode(last).?));
        }
    };
    try testing.expectEqualStrings("IH Z", try nameOf.of(arena_state.allocator(), .s, "S"));
    try testing.expectEqualStrings("IH Z", try nameOf.of(arena_state.allocator(), .es, "CH"));
    try testing.expectEqualStrings("S", try nameOf.of(arena_state.allocator(), .s, "T"));
    try testing.expectEqualStrings("S", try nameOf.of(arena_state.allocator(), .possessive, "K"));
    try testing.expectEqualStrings("Z", try nameOf.of(arena_state.allocator(), .s, "G"));
    try testing.expectEqualStrings("IH D", try nameOf.of(arena_state.allocator(), .ed, "D"));
    try testing.expectEqualStrings("T", try nameOf.of(arena_state.allocator(), .ed, "P"));
    try testing.expectEqualStrings("D", try nameOf.of(arena_state.allocator(), .ed, "L"));
    try testing.expectEqualStrings("ER Z", try nameOf.of(arena_state.allocator(), .ers, "N"));
    try testing.expectEqualStrings("IH NG", try nameOf.of(arena_state.allocator(), .ing, "N"));
    try testing.expectEqualStrings("ER", try nameOf.of(arena_state.allocator(), .er, "N"));
    try testing.expectEqualStrings("L IY", try nameOf.of(arena_state.allocator(), .ly, "N"));
    try testing.expect(addE(.ing) and addE(.ed) and addE(.er) and addE(.ers));
    try testing.expect(!addE(.s) and !addE(.es) and !addE(.ly) and !addE(.possessive));
}

test "tts_bluemagpie_v2 english: a letter name is stressed on its first vowel" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    const spelled = struct {
        fn of(alloc: std.mem.Allocator, w: []const u8, stress: bool, want: []const u8) !void {
            const l = try lowered(alloc, w);
            const out = try spell(alloc, l, stress);
            try testing.expectEqualStrings(want, try symbolNames(alloc, out));
        }
    };
    try spelled.of(ar, "W", true, "D AH1 B AH L Y UW");
    try spelled.of(ar, "W", false, "D AH B AH L Y UW");
    try spelled.of(ar, "A", true, "EY1");
    try spelled.of(ar, "Q", true, "K Y UW1");
    try spelled.of(ar, "gpt", true, "JH IY1 P IY1 T IY1");
    try spelled.of(ar, "ÉCOLE", true, "S IY1 OW1 EH1 L IY1");
    try spelled.of(ar, "ＡＢＣ", true, "");
    try spelled.of(ar, "ß", true, "EH1 S EH1 S");
}
/// 651 ranges.
const upper_ranges = [_][2]u21{
    .{ 0x41, 0x5A },       .{ 0xC0, 0xD6 },       .{ 0xD8, 0xDE },
    .{ 0xD8, 0xDE },       .{ 0x100, 0x100 },     .{ 0x102, 0x102 },
    .{ 0x102, 0x102 },     .{ 0x104, 0x104 },     .{ 0x106, 0x106 },
    .{ 0x106, 0x106 },     .{ 0x108, 0x108 },     .{ 0x10A, 0x10A },
    .{ 0x10A, 0x10A },     .{ 0x10C, 0x10C },     .{ 0x10E, 0x10E },
    .{ 0x10E, 0x10E },     .{ 0x110, 0x110 },     .{ 0x112, 0x112 },
    .{ 0x112, 0x112 },     .{ 0x114, 0x114 },     .{ 0x116, 0x116 },
    .{ 0x116, 0x116 },     .{ 0x118, 0x118 },     .{ 0x11A, 0x11A },
    .{ 0x11A, 0x11A },     .{ 0x11C, 0x11C },     .{ 0x11E, 0x11E },
    .{ 0x11E, 0x11E },     .{ 0x120, 0x120 },     .{ 0x122, 0x122 },
    .{ 0x122, 0x122 },     .{ 0x124, 0x124 },     .{ 0x126, 0x126 },
    .{ 0x126, 0x126 },     .{ 0x128, 0x128 },     .{ 0x12A, 0x12A },
    .{ 0x12A, 0x12A },     .{ 0x12C, 0x12C },     .{ 0x12E, 0x12E },
    .{ 0x12E, 0x12E },     .{ 0x130, 0x130 },     .{ 0x132, 0x132 },
    .{ 0x132, 0x132 },     .{ 0x134, 0x134 },     .{ 0x136, 0x136 },
    .{ 0x136, 0x136 },     .{ 0x139, 0x139 },     .{ 0x13B, 0x13B },
    .{ 0x13B, 0x13B },     .{ 0x13D, 0x13D },     .{ 0x13F, 0x13F },
    .{ 0x13F, 0x13F },     .{ 0x141, 0x141 },     .{ 0x143, 0x143 },
    .{ 0x143, 0x143 },     .{ 0x145, 0x145 },     .{ 0x147, 0x147 },
    .{ 0x147, 0x147 },     .{ 0x14A, 0x14A },     .{ 0x14C, 0x14C },
    .{ 0x14C, 0x14C },     .{ 0x14E, 0x14E },     .{ 0x150, 0x150 },
    .{ 0x150, 0x150 },     .{ 0x152, 0x152 },     .{ 0x154, 0x154 },
    .{ 0x154, 0x154 },     .{ 0x156, 0x156 },     .{ 0x158, 0x158 },
    .{ 0x158, 0x158 },     .{ 0x15A, 0x15A },     .{ 0x15C, 0x15C },
    .{ 0x15C, 0x15C },     .{ 0x15E, 0x15E },     .{ 0x160, 0x160 },
    .{ 0x160, 0x160 },     .{ 0x162, 0x162 },     .{ 0x164, 0x164 },
    .{ 0x164, 0x164 },     .{ 0x166, 0x166 },     .{ 0x168, 0x168 },
    .{ 0x168, 0x168 },     .{ 0x16A, 0x16A },     .{ 0x16C, 0x16C },
    .{ 0x16C, 0x16C },     .{ 0x16E, 0x16E },     .{ 0x170, 0x170 },
    .{ 0x170, 0x170 },     .{ 0x172, 0x172 },     .{ 0x174, 0x174 },
    .{ 0x174, 0x174 },     .{ 0x176, 0x176 },     .{ 0x178, 0x179 },
    .{ 0x178, 0x179 },     .{ 0x17B, 0x17B },     .{ 0x17D, 0x17D },
    .{ 0x17D, 0x17D },     .{ 0x181, 0x182 },     .{ 0x184, 0x184 },
    .{ 0x184, 0x184 },     .{ 0x186, 0x187 },     .{ 0x189, 0x18B },
    .{ 0x189, 0x18B },     .{ 0x18E, 0x191 },     .{ 0x193, 0x194 },
    .{ 0x193, 0x194 },     .{ 0x196, 0x198 },     .{ 0x19C, 0x19D },
    .{ 0x19C, 0x19D },     .{ 0x19F, 0x1A0 },     .{ 0x1A2, 0x1A2 },
    .{ 0x1A2, 0x1A2 },     .{ 0x1A4, 0x1A4 },     .{ 0x1A6, 0x1A7 },
    .{ 0x1A6, 0x1A7 },     .{ 0x1A9, 0x1A9 },     .{ 0x1AC, 0x1AC },
    .{ 0x1AC, 0x1AC },     .{ 0x1AE, 0x1AF },     .{ 0x1B1, 0x1B3 },
    .{ 0x1B1, 0x1B3 },     .{ 0x1B5, 0x1B5 },     .{ 0x1B7, 0x1B8 },
    .{ 0x1B7, 0x1B8 },     .{ 0x1BC, 0x1BC },     .{ 0x1C4, 0x1C4 },
    .{ 0x1C4, 0x1C4 },     .{ 0x1C7, 0x1C7 },     .{ 0x1CA, 0x1CA },
    .{ 0x1CA, 0x1CA },     .{ 0x1CD, 0x1CD },     .{ 0x1CF, 0x1CF },
    .{ 0x1CF, 0x1CF },     .{ 0x1D1, 0x1D1 },     .{ 0x1D3, 0x1D3 },
    .{ 0x1D3, 0x1D3 },     .{ 0x1D5, 0x1D5 },     .{ 0x1D7, 0x1D7 },
    .{ 0x1D7, 0x1D7 },     .{ 0x1D9, 0x1D9 },     .{ 0x1DB, 0x1DB },
    .{ 0x1DB, 0x1DB },     .{ 0x1DE, 0x1DE },     .{ 0x1E0, 0x1E0 },
    .{ 0x1E0, 0x1E0 },     .{ 0x1E2, 0x1E2 },     .{ 0x1E4, 0x1E4 },
    .{ 0x1E4, 0x1E4 },     .{ 0x1E6, 0x1E6 },     .{ 0x1E8, 0x1E8 },
    .{ 0x1E8, 0x1E8 },     .{ 0x1EA, 0x1EA },     .{ 0x1EC, 0x1EC },
    .{ 0x1EC, 0x1EC },     .{ 0x1EE, 0x1EE },     .{ 0x1F1, 0x1F1 },
    .{ 0x1F1, 0x1F1 },     .{ 0x1F4, 0x1F4 },     .{ 0x1F6, 0x1F8 },
    .{ 0x1F6, 0x1F8 },     .{ 0x1FA, 0x1FA },     .{ 0x1FC, 0x1FC },
    .{ 0x1FC, 0x1FC },     .{ 0x1FE, 0x1FE },     .{ 0x200, 0x200 },
    .{ 0x200, 0x200 },     .{ 0x202, 0x202 },     .{ 0x204, 0x204 },
    .{ 0x204, 0x204 },     .{ 0x206, 0x206 },     .{ 0x208, 0x208 },
    .{ 0x208, 0x208 },     .{ 0x20A, 0x20A },     .{ 0x20C, 0x20C },
    .{ 0x20C, 0x20C },     .{ 0x20E, 0x20E },     .{ 0x210, 0x210 },
    .{ 0x210, 0x210 },     .{ 0x212, 0x212 },     .{ 0x214, 0x214 },
    .{ 0x214, 0x214 },     .{ 0x216, 0x216 },     .{ 0x218, 0x218 },
    .{ 0x218, 0x218 },     .{ 0x21A, 0x21A },     .{ 0x21C, 0x21C },
    .{ 0x21C, 0x21C },     .{ 0x21E, 0x21E },     .{ 0x220, 0x220 },
    .{ 0x220, 0x220 },     .{ 0x222, 0x222 },     .{ 0x224, 0x224 },
    .{ 0x224, 0x224 },     .{ 0x226, 0x226 },     .{ 0x228, 0x228 },
    .{ 0x228, 0x228 },     .{ 0x22A, 0x22A },     .{ 0x22C, 0x22C },
    .{ 0x22C, 0x22C },     .{ 0x22E, 0x22E },     .{ 0x230, 0x230 },
    .{ 0x230, 0x230 },     .{ 0x232, 0x232 },     .{ 0x23A, 0x23B },
    .{ 0x23A, 0x23B },     .{ 0x23D, 0x23E },     .{ 0x241, 0x241 },
    .{ 0x241, 0x241 },     .{ 0x243, 0x246 },     .{ 0x248, 0x248 },
    .{ 0x248, 0x248 },     .{ 0x24A, 0x24A },     .{ 0x24C, 0x24C },
    .{ 0x24C, 0x24C },     .{ 0x24E, 0x24E },     .{ 0x370, 0x370 },
    .{ 0x370, 0x370 },     .{ 0x372, 0x372 },     .{ 0x376, 0x376 },
    .{ 0x376, 0x376 },     .{ 0x37F, 0x37F },     .{ 0x386, 0x386 },
    .{ 0x386, 0x386 },     .{ 0x388, 0x38A },     .{ 0x38C, 0x38C },
    .{ 0x38C, 0x38C },     .{ 0x38E, 0x38F },     .{ 0x391, 0x3A1 },
    .{ 0x391, 0x3A1 },     .{ 0x3A3, 0x3AB },     .{ 0x3CF, 0x3CF },
    .{ 0x3CF, 0x3CF },     .{ 0x3D2, 0x3D4 },     .{ 0x3D8, 0x3D8 },
    .{ 0x3D8, 0x3D8 },     .{ 0x3DA, 0x3DA },     .{ 0x3DC, 0x3DC },
    .{ 0x3DC, 0x3DC },     .{ 0x3DE, 0x3DE },     .{ 0x3E0, 0x3E0 },
    .{ 0x3E0, 0x3E0 },     .{ 0x3E2, 0x3E2 },     .{ 0x3E4, 0x3E4 },
    .{ 0x3E4, 0x3E4 },     .{ 0x3E6, 0x3E6 },     .{ 0x3E8, 0x3E8 },
    .{ 0x3E8, 0x3E8 },     .{ 0x3EA, 0x3EA },     .{ 0x3EC, 0x3EC },
    .{ 0x3EC, 0x3EC },     .{ 0x3EE, 0x3EE },     .{ 0x3F4, 0x3F4 },
    .{ 0x3F4, 0x3F4 },     .{ 0x3F7, 0x3F7 },     .{ 0x3F9, 0x3FA },
    .{ 0x3F9, 0x3FA },     .{ 0x3FD, 0x42F },     .{ 0x460, 0x460 },
    .{ 0x460, 0x460 },     .{ 0x462, 0x462 },     .{ 0x464, 0x464 },
    .{ 0x464, 0x464 },     .{ 0x466, 0x466 },     .{ 0x468, 0x468 },
    .{ 0x468, 0x468 },     .{ 0x46A, 0x46A },     .{ 0x46C, 0x46C },
    .{ 0x46C, 0x46C },     .{ 0x46E, 0x46E },     .{ 0x470, 0x470 },
    .{ 0x470, 0x470 },     .{ 0x472, 0x472 },     .{ 0x474, 0x474 },
    .{ 0x474, 0x474 },     .{ 0x476, 0x476 },     .{ 0x478, 0x478 },
    .{ 0x478, 0x478 },     .{ 0x47A, 0x47A },     .{ 0x47C, 0x47C },
    .{ 0x47C, 0x47C },     .{ 0x47E, 0x47E },     .{ 0x480, 0x480 },
    .{ 0x480, 0x480 },     .{ 0x48A, 0x48A },     .{ 0x48C, 0x48C },
    .{ 0x48C, 0x48C },     .{ 0x48E, 0x48E },     .{ 0x490, 0x490 },
    .{ 0x490, 0x490 },     .{ 0x492, 0x492 },     .{ 0x494, 0x494 },
    .{ 0x494, 0x494 },     .{ 0x496, 0x496 },     .{ 0x498, 0x498 },
    .{ 0x498, 0x498 },     .{ 0x49A, 0x49A },     .{ 0x49C, 0x49C },
    .{ 0x49C, 0x49C },     .{ 0x49E, 0x49E },     .{ 0x4A0, 0x4A0 },
    .{ 0x4A0, 0x4A0 },     .{ 0x4A2, 0x4A2 },     .{ 0x4A4, 0x4A4 },
    .{ 0x4A4, 0x4A4 },     .{ 0x4A6, 0x4A6 },     .{ 0x4A8, 0x4A8 },
    .{ 0x4A8, 0x4A8 },     .{ 0x4AA, 0x4AA },     .{ 0x4AC, 0x4AC },
    .{ 0x4AC, 0x4AC },     .{ 0x4AE, 0x4AE },     .{ 0x4B0, 0x4B0 },
    .{ 0x4B0, 0x4B0 },     .{ 0x4B2, 0x4B2 },     .{ 0x4B4, 0x4B4 },
    .{ 0x4B4, 0x4B4 },     .{ 0x4B6, 0x4B6 },     .{ 0x4B8, 0x4B8 },
    .{ 0x4B8, 0x4B8 },     .{ 0x4BA, 0x4BA },     .{ 0x4BC, 0x4BC },
    .{ 0x4BC, 0x4BC },     .{ 0x4BE, 0x4BE },     .{ 0x4C0, 0x4C1 },
    .{ 0x4C0, 0x4C1 },     .{ 0x4C3, 0x4C3 },     .{ 0x4C5, 0x4C5 },
    .{ 0x4C5, 0x4C5 },     .{ 0x4C7, 0x4C7 },     .{ 0x4C9, 0x4C9 },
    .{ 0x4C9, 0x4C9 },     .{ 0x4CB, 0x4CB },     .{ 0x4CD, 0x4CD },
    .{ 0x4CD, 0x4CD },     .{ 0x4D0, 0x4D0 },     .{ 0x4D2, 0x4D2 },
    .{ 0x4D2, 0x4D2 },     .{ 0x4D4, 0x4D4 },     .{ 0x4D6, 0x4D6 },
    .{ 0x4D6, 0x4D6 },     .{ 0x4D8, 0x4D8 },     .{ 0x4DA, 0x4DA },
    .{ 0x4DA, 0x4DA },     .{ 0x4DC, 0x4DC },     .{ 0x4DE, 0x4DE },
    .{ 0x4DE, 0x4DE },     .{ 0x4E0, 0x4E0 },     .{ 0x4E2, 0x4E2 },
    .{ 0x4E2, 0x4E2 },     .{ 0x4E4, 0x4E4 },     .{ 0x4E6, 0x4E6 },
    .{ 0x4E6, 0x4E6 },     .{ 0x4E8, 0x4E8 },     .{ 0x4EA, 0x4EA },
    .{ 0x4EA, 0x4EA },     .{ 0x4EC, 0x4EC },     .{ 0x4EE, 0x4EE },
    .{ 0x4EE, 0x4EE },     .{ 0x4F0, 0x4F0 },     .{ 0x4F2, 0x4F2 },
    .{ 0x4F2, 0x4F2 },     .{ 0x4F4, 0x4F4 },     .{ 0x4F6, 0x4F6 },
    .{ 0x4F6, 0x4F6 },     .{ 0x4F8, 0x4F8 },     .{ 0x4FA, 0x4FA },
    .{ 0x4FA, 0x4FA },     .{ 0x4FC, 0x4FC },     .{ 0x4FE, 0x4FE },
    .{ 0x4FE, 0x4FE },     .{ 0x500, 0x500 },     .{ 0x502, 0x502 },
    .{ 0x502, 0x502 },     .{ 0x504, 0x504 },     .{ 0x506, 0x506 },
    .{ 0x506, 0x506 },     .{ 0x508, 0x508 },     .{ 0x50A, 0x50A },
    .{ 0x50A, 0x50A },     .{ 0x50C, 0x50C },     .{ 0x50E, 0x50E },
    .{ 0x50E, 0x50E },     .{ 0x510, 0x510 },     .{ 0x512, 0x512 },
    .{ 0x512, 0x512 },     .{ 0x514, 0x514 },     .{ 0x516, 0x516 },
    .{ 0x516, 0x516 },     .{ 0x518, 0x518 },     .{ 0x51A, 0x51A },
    .{ 0x51A, 0x51A },     .{ 0x51C, 0x51C },     .{ 0x51E, 0x51E },
    .{ 0x51E, 0x51E },     .{ 0x520, 0x520 },     .{ 0x522, 0x522 },
    .{ 0x522, 0x522 },     .{ 0x524, 0x524 },     .{ 0x526, 0x526 },
    .{ 0x526, 0x526 },     .{ 0x528, 0x528 },     .{ 0x52A, 0x52A },
    .{ 0x52A, 0x52A },     .{ 0x52C, 0x52C },     .{ 0x52E, 0x52E },
    .{ 0x52E, 0x52E },     .{ 0x531, 0x556 },     .{ 0x10A0, 0x10C5 },
    .{ 0x10A0, 0x10C5 },   .{ 0x10C7, 0x10C7 },   .{ 0x10CD, 0x10CD },
    .{ 0x10CD, 0x10CD },   .{ 0x13A0, 0x13F5 },   .{ 0x1C90, 0x1CBA },
    .{ 0x1C90, 0x1CBA },   .{ 0x1CBD, 0x1CBF },   .{ 0x1E00, 0x1E00 },
    .{ 0x1E00, 0x1E00 },   .{ 0x1E02, 0x1E02 },   .{ 0x1E04, 0x1E04 },
    .{ 0x1E04, 0x1E04 },   .{ 0x1E06, 0x1E06 },   .{ 0x1E08, 0x1E08 },
    .{ 0x1E08, 0x1E08 },   .{ 0x1E0A, 0x1E0A },   .{ 0x1E0C, 0x1E0C },
    .{ 0x1E0C, 0x1E0C },   .{ 0x1E0E, 0x1E0E },   .{ 0x1E10, 0x1E10 },
    .{ 0x1E10, 0x1E10 },   .{ 0x1E12, 0x1E12 },   .{ 0x1E14, 0x1E14 },
    .{ 0x1E14, 0x1E14 },   .{ 0x1E16, 0x1E16 },   .{ 0x1E18, 0x1E18 },
    .{ 0x1E18, 0x1E18 },   .{ 0x1E1A, 0x1E1A },   .{ 0x1E1C, 0x1E1C },
    .{ 0x1E1C, 0x1E1C },   .{ 0x1E1E, 0x1E1E },   .{ 0x1E20, 0x1E20 },
    .{ 0x1E20, 0x1E20 },   .{ 0x1E22, 0x1E22 },   .{ 0x1E24, 0x1E24 },
    .{ 0x1E24, 0x1E24 },   .{ 0x1E26, 0x1E26 },   .{ 0x1E28, 0x1E28 },
    .{ 0x1E28, 0x1E28 },   .{ 0x1E2A, 0x1E2A },   .{ 0x1E2C, 0x1E2C },
    .{ 0x1E2C, 0x1E2C },   .{ 0x1E2E, 0x1E2E },   .{ 0x1E30, 0x1E30 },
    .{ 0x1E30, 0x1E30 },   .{ 0x1E32, 0x1E32 },   .{ 0x1E34, 0x1E34 },
    .{ 0x1E34, 0x1E34 },   .{ 0x1E36, 0x1E36 },   .{ 0x1E38, 0x1E38 },
    .{ 0x1E38, 0x1E38 },   .{ 0x1E3A, 0x1E3A },   .{ 0x1E3C, 0x1E3C },
    .{ 0x1E3C, 0x1E3C },   .{ 0x1E3E, 0x1E3E },   .{ 0x1E40, 0x1E40 },
    .{ 0x1E40, 0x1E40 },   .{ 0x1E42, 0x1E42 },   .{ 0x1E44, 0x1E44 },
    .{ 0x1E44, 0x1E44 },   .{ 0x1E46, 0x1E46 },   .{ 0x1E48, 0x1E48 },
    .{ 0x1E48, 0x1E48 },   .{ 0x1E4A, 0x1E4A },   .{ 0x1E4C, 0x1E4C },
    .{ 0x1E4C, 0x1E4C },   .{ 0x1E4E, 0x1E4E },   .{ 0x1E50, 0x1E50 },
    .{ 0x1E50, 0x1E50 },   .{ 0x1E52, 0x1E52 },   .{ 0x1E54, 0x1E54 },
    .{ 0x1E54, 0x1E54 },   .{ 0x1E56, 0x1E56 },   .{ 0x1E58, 0x1E58 },
    .{ 0x1E58, 0x1E58 },   .{ 0x1E5A, 0x1E5A },   .{ 0x1E5C, 0x1E5C },
    .{ 0x1E5C, 0x1E5C },   .{ 0x1E5E, 0x1E5E },   .{ 0x1E60, 0x1E60 },
    .{ 0x1E60, 0x1E60 },   .{ 0x1E62, 0x1E62 },   .{ 0x1E64, 0x1E64 },
    .{ 0x1E64, 0x1E64 },   .{ 0x1E66, 0x1E66 },   .{ 0x1E68, 0x1E68 },
    .{ 0x1E68, 0x1E68 },   .{ 0x1E6A, 0x1E6A },   .{ 0x1E6C, 0x1E6C },
    .{ 0x1E6C, 0x1E6C },   .{ 0x1E6E, 0x1E6E },   .{ 0x1E70, 0x1E70 },
    .{ 0x1E70, 0x1E70 },   .{ 0x1E72, 0x1E72 },   .{ 0x1E74, 0x1E74 },
    .{ 0x1E74, 0x1E74 },   .{ 0x1E76, 0x1E76 },   .{ 0x1E78, 0x1E78 },
    .{ 0x1E78, 0x1E78 },   .{ 0x1E7A, 0x1E7A },   .{ 0x1E7C, 0x1E7C },
    .{ 0x1E7C, 0x1E7C },   .{ 0x1E7E, 0x1E7E },   .{ 0x1E80, 0x1E80 },
    .{ 0x1E80, 0x1E80 },   .{ 0x1E82, 0x1E82 },   .{ 0x1E84, 0x1E84 },
    .{ 0x1E84, 0x1E84 },   .{ 0x1E86, 0x1E86 },   .{ 0x1E88, 0x1E88 },
    .{ 0x1E88, 0x1E88 },   .{ 0x1E8A, 0x1E8A },   .{ 0x1E8C, 0x1E8C },
    .{ 0x1E8C, 0x1E8C },   .{ 0x1E8E, 0x1E8E },   .{ 0x1E90, 0x1E90 },
    .{ 0x1E90, 0x1E90 },   .{ 0x1E92, 0x1E92 },   .{ 0x1E94, 0x1E94 },
    .{ 0x1E94, 0x1E94 },   .{ 0x1E9E, 0x1E9E },   .{ 0x1EA0, 0x1EA0 },
    .{ 0x1EA0, 0x1EA0 },   .{ 0x1EA2, 0x1EA2 },   .{ 0x1EA4, 0x1EA4 },
    .{ 0x1EA4, 0x1EA4 },   .{ 0x1EA6, 0x1EA6 },   .{ 0x1EA8, 0x1EA8 },
    .{ 0x1EA8, 0x1EA8 },   .{ 0x1EAA, 0x1EAA },   .{ 0x1EAC, 0x1EAC },
    .{ 0x1EAC, 0x1EAC },   .{ 0x1EAE, 0x1EAE },   .{ 0x1EB0, 0x1EB0 },
    .{ 0x1EB0, 0x1EB0 },   .{ 0x1EB2, 0x1EB2 },   .{ 0x1EB4, 0x1EB4 },
    .{ 0x1EB4, 0x1EB4 },   .{ 0x1EB6, 0x1EB6 },   .{ 0x1EB8, 0x1EB8 },
    .{ 0x1EB8, 0x1EB8 },   .{ 0x1EBA, 0x1EBA },   .{ 0x1EBC, 0x1EBC },
    .{ 0x1EBC, 0x1EBC },   .{ 0x1EBE, 0x1EBE },   .{ 0x1EC0, 0x1EC0 },
    .{ 0x1EC0, 0x1EC0 },   .{ 0x1EC2, 0x1EC2 },   .{ 0x1EC4, 0x1EC4 },
    .{ 0x1EC4, 0x1EC4 },   .{ 0x1EC6, 0x1EC6 },   .{ 0x1EC8, 0x1EC8 },
    .{ 0x1EC8, 0x1EC8 },   .{ 0x1ECA, 0x1ECA },   .{ 0x1ECC, 0x1ECC },
    .{ 0x1ECC, 0x1ECC },   .{ 0x1ECE, 0x1ECE },   .{ 0x1ED0, 0x1ED0 },
    .{ 0x1ED0, 0x1ED0 },   .{ 0x1ED2, 0x1ED2 },   .{ 0x1ED4, 0x1ED4 },
    .{ 0x1ED4, 0x1ED4 },   .{ 0x1ED6, 0x1ED6 },   .{ 0x1ED8, 0x1ED8 },
    .{ 0x1ED8, 0x1ED8 },   .{ 0x1EDA, 0x1EDA },   .{ 0x1EDC, 0x1EDC },
    .{ 0x1EDC, 0x1EDC },   .{ 0x1EDE, 0x1EDE },   .{ 0x1EE0, 0x1EE0 },
    .{ 0x1EE0, 0x1EE0 },   .{ 0x1EE2, 0x1EE2 },   .{ 0x1EE4, 0x1EE4 },
    .{ 0x1EE4, 0x1EE4 },   .{ 0x1EE6, 0x1EE6 },   .{ 0x1EE8, 0x1EE8 },
    .{ 0x1EE8, 0x1EE8 },   .{ 0x1EEA, 0x1EEA },   .{ 0x1EEC, 0x1EEC },
    .{ 0x1EEC, 0x1EEC },   .{ 0x1EEE, 0x1EEE },   .{ 0x1EF0, 0x1EF0 },
    .{ 0x1EF0, 0x1EF0 },   .{ 0x1EF2, 0x1EF2 },   .{ 0x1EF4, 0x1EF4 },
    .{ 0x1EF4, 0x1EF4 },   .{ 0x1EF6, 0x1EF6 },   .{ 0x1EF8, 0x1EF8 },
    .{ 0x1EF8, 0x1EF8 },   .{ 0x1EFA, 0x1EFA },   .{ 0x1EFC, 0x1EFC },
    .{ 0x1EFC, 0x1EFC },   .{ 0x1EFE, 0x1EFE },   .{ 0x1F08, 0x1F0F },
    .{ 0x1F08, 0x1F0F },   .{ 0x1F18, 0x1F1D },   .{ 0x1F28, 0x1F2F },
    .{ 0x1F28, 0x1F2F },   .{ 0x1F38, 0x1F3F },   .{ 0x1F48, 0x1F4D },
    .{ 0x1F48, 0x1F4D },   .{ 0x1F59, 0x1F59 },   .{ 0x1F5B, 0x1F5B },
    .{ 0x1F5B, 0x1F5B },   .{ 0x1F5D, 0x1F5D },   .{ 0x1F5F, 0x1F5F },
    .{ 0x1F5F, 0x1F5F },   .{ 0x1F68, 0x1F6F },   .{ 0x1FB8, 0x1FBB },
    .{ 0x1FB8, 0x1FBB },   .{ 0x1FC8, 0x1FCB },   .{ 0x1FD8, 0x1FDB },
    .{ 0x1FD8, 0x1FDB },   .{ 0x1FE8, 0x1FEC },   .{ 0x1FF8, 0x1FFB },
    .{ 0x1FF8, 0x1FFB },   .{ 0x2102, 0x2102 },   .{ 0x2107, 0x2107 },
    .{ 0x2107, 0x2107 },   .{ 0x210B, 0x210D },   .{ 0x2110, 0x2112 },
    .{ 0x2110, 0x2112 },   .{ 0x2115, 0x2115 },   .{ 0x2119, 0x211D },
    .{ 0x2119, 0x211D },   .{ 0x2124, 0x2124 },   .{ 0x2126, 0x2126 },
    .{ 0x2126, 0x2126 },   .{ 0x2128, 0x2128 },   .{ 0x212A, 0x212D },
    .{ 0x212A, 0x212D },   .{ 0x2130, 0x2133 },   .{ 0x213E, 0x213F },
    .{ 0x213E, 0x213F },   .{ 0x2145, 0x2145 },   .{ 0x2160, 0x216F },
    .{ 0x2160, 0x216F },   .{ 0x2183, 0x2183 },   .{ 0x24B6, 0x24CF },
    .{ 0x24B6, 0x24CF },   .{ 0x2C00, 0x2C2F },   .{ 0x2C60, 0x2C60 },
    .{ 0x2C60, 0x2C60 },   .{ 0x2C62, 0x2C64 },   .{ 0x2C67, 0x2C67 },
    .{ 0x2C67, 0x2C67 },   .{ 0x2C69, 0x2C69 },   .{ 0x2C6B, 0x2C6B },
    .{ 0x2C6B, 0x2C6B },   .{ 0x2C6D, 0x2C70 },   .{ 0x2C72, 0x2C72 },
    .{ 0x2C72, 0x2C72 },   .{ 0x2C75, 0x2C75 },   .{ 0x2C7E, 0x2C80 },
    .{ 0x2C7E, 0x2C80 },   .{ 0x2C82, 0x2C82 },   .{ 0x2C84, 0x2C84 },
    .{ 0x2C84, 0x2C84 },   .{ 0x2C86, 0x2C86 },   .{ 0x2C88, 0x2C88 },
    .{ 0x2C88, 0x2C88 },   .{ 0x2C8A, 0x2C8A },   .{ 0x2C8C, 0x2C8C },
    .{ 0x2C8C, 0x2C8C },   .{ 0x2C8E, 0x2C8E },   .{ 0x2C90, 0x2C90 },
    .{ 0x2C90, 0x2C90 },   .{ 0x2C92, 0x2C92 },   .{ 0x2C94, 0x2C94 },
    .{ 0x2C94, 0x2C94 },   .{ 0x2C96, 0x2C96 },   .{ 0x2C98, 0x2C98 },
    .{ 0x2C98, 0x2C98 },   .{ 0x2C9A, 0x2C9A },   .{ 0x2C9C, 0x2C9C },
    .{ 0x2C9C, 0x2C9C },   .{ 0x2C9E, 0x2C9E },   .{ 0x2CA0, 0x2CA0 },
    .{ 0x2CA0, 0x2CA0 },   .{ 0x2CA2, 0x2CA2 },   .{ 0x2CA4, 0x2CA4 },
    .{ 0x2CA4, 0x2CA4 },   .{ 0x2CA6, 0x2CA6 },   .{ 0x2CA8, 0x2CA8 },
    .{ 0x2CA8, 0x2CA8 },   .{ 0x2CAA, 0x2CAA },   .{ 0x2CAC, 0x2CAC },
    .{ 0x2CAC, 0x2CAC },   .{ 0x2CAE, 0x2CAE },   .{ 0x2CB0, 0x2CB0 },
    .{ 0x2CB0, 0x2CB0 },   .{ 0x2CB2, 0x2CB2 },   .{ 0x2CB4, 0x2CB4 },
    .{ 0x2CB4, 0x2CB4 },   .{ 0x2CB6, 0x2CB6 },   .{ 0x2CB8, 0x2CB8 },
    .{ 0x2CB8, 0x2CB8 },   .{ 0x2CBA, 0x2CBA },   .{ 0x2CBC, 0x2CBC },
    .{ 0x2CBC, 0x2CBC },   .{ 0x2CBE, 0x2CBE },   .{ 0x2CC0, 0x2CC0 },
    .{ 0x2CC0, 0x2CC0 },   .{ 0x2CC2, 0x2CC2 },   .{ 0x2CC4, 0x2CC4 },
    .{ 0x2CC4, 0x2CC4 },   .{ 0x2CC6, 0x2CC6 },   .{ 0x2CC8, 0x2CC8 },
    .{ 0x2CC8, 0x2CC8 },   .{ 0x2CCA, 0x2CCA },   .{ 0x2CCC, 0x2CCC },
    .{ 0x2CCC, 0x2CCC },   .{ 0x2CCE, 0x2CCE },   .{ 0x2CD0, 0x2CD0 },
    .{ 0x2CD0, 0x2CD0 },   .{ 0x2CD2, 0x2CD2 },   .{ 0x2CD4, 0x2CD4 },
    .{ 0x2CD4, 0x2CD4 },   .{ 0x2CD6, 0x2CD6 },   .{ 0x2CD8, 0x2CD8 },
    .{ 0x2CD8, 0x2CD8 },   .{ 0x2CDA, 0x2CDA },   .{ 0x2CDC, 0x2CDC },
    .{ 0x2CDC, 0x2CDC },   .{ 0x2CDE, 0x2CDE },   .{ 0x2CE0, 0x2CE0 },
    .{ 0x2CE0, 0x2CE0 },   .{ 0x2CE2, 0x2CE2 },   .{ 0x2CEB, 0x2CEB },
    .{ 0x2CEB, 0x2CEB },   .{ 0x2CED, 0x2CED },   .{ 0x2CF2, 0x2CF2 },
    .{ 0x2CF2, 0x2CF2 },   .{ 0xA640, 0xA640 },   .{ 0xA642, 0xA642 },
    .{ 0xA642, 0xA642 },   .{ 0xA644, 0xA644 },   .{ 0xA646, 0xA646 },
    .{ 0xA646, 0xA646 },   .{ 0xA648, 0xA648 },   .{ 0xA64A, 0xA64A },
    .{ 0xA64A, 0xA64A },   .{ 0xA64C, 0xA64C },   .{ 0xA64E, 0xA64E },
    .{ 0xA64E, 0xA64E },   .{ 0xA650, 0xA650 },   .{ 0xA652, 0xA652 },
    .{ 0xA652, 0xA652 },   .{ 0xA654, 0xA654 },   .{ 0xA656, 0xA656 },
    .{ 0xA656, 0xA656 },   .{ 0xA658, 0xA658 },   .{ 0xA65A, 0xA65A },
    .{ 0xA65A, 0xA65A },   .{ 0xA65C, 0xA65C },   .{ 0xA65E, 0xA65E },
    .{ 0xA65E, 0xA65E },   .{ 0xA660, 0xA660 },   .{ 0xA662, 0xA662 },
    .{ 0xA662, 0xA662 },   .{ 0xA664, 0xA664 },   .{ 0xA666, 0xA666 },
    .{ 0xA666, 0xA666 },   .{ 0xA668, 0xA668 },   .{ 0xA66A, 0xA66A },
    .{ 0xA66A, 0xA66A },   .{ 0xA66C, 0xA66C },   .{ 0xA680, 0xA680 },
    .{ 0xA680, 0xA680 },   .{ 0xA682, 0xA682 },   .{ 0xA684, 0xA684 },
    .{ 0xA684, 0xA684 },   .{ 0xA686, 0xA686 },   .{ 0xA688, 0xA688 },
    .{ 0xA688, 0xA688 },   .{ 0xA68A, 0xA68A },   .{ 0xA68C, 0xA68C },
    .{ 0xA68C, 0xA68C },   .{ 0xA68E, 0xA68E },   .{ 0xA690, 0xA690 },
    .{ 0xA690, 0xA690 },   .{ 0xA692, 0xA692 },   .{ 0xA694, 0xA694 },
    .{ 0xA694, 0xA694 },   .{ 0xA696, 0xA696 },   .{ 0xA698, 0xA698 },
    .{ 0xA698, 0xA698 },   .{ 0xA69A, 0xA69A },   .{ 0xA722, 0xA722 },
    .{ 0xA722, 0xA722 },   .{ 0xA724, 0xA724 },   .{ 0xA726, 0xA726 },
    .{ 0xA726, 0xA726 },   .{ 0xA728, 0xA728 },   .{ 0xA72A, 0xA72A },
    .{ 0xA72A, 0xA72A },   .{ 0xA72C, 0xA72C },   .{ 0xA72E, 0xA72E },
    .{ 0xA72E, 0xA72E },   .{ 0xA732, 0xA732 },   .{ 0xA734, 0xA734 },
    .{ 0xA734, 0xA734 },   .{ 0xA736, 0xA736 },   .{ 0xA738, 0xA738 },
    .{ 0xA738, 0xA738 },   .{ 0xA73A, 0xA73A },   .{ 0xA73C, 0xA73C },
    .{ 0xA73C, 0xA73C },   .{ 0xA73E, 0xA73E },   .{ 0xA740, 0xA740 },
    .{ 0xA740, 0xA740 },   .{ 0xA742, 0xA742 },   .{ 0xA744, 0xA744 },
    .{ 0xA744, 0xA744 },   .{ 0xA746, 0xA746 },   .{ 0xA748, 0xA748 },
    .{ 0xA748, 0xA748 },   .{ 0xA74A, 0xA74A },   .{ 0xA74C, 0xA74C },
    .{ 0xA74C, 0xA74C },   .{ 0xA74E, 0xA74E },   .{ 0xA750, 0xA750 },
    .{ 0xA750, 0xA750 },   .{ 0xA752, 0xA752 },   .{ 0xA754, 0xA754 },
    .{ 0xA754, 0xA754 },   .{ 0xA756, 0xA756 },   .{ 0xA758, 0xA758 },
    .{ 0xA758, 0xA758 },   .{ 0xA75A, 0xA75A },   .{ 0xA75C, 0xA75C },
    .{ 0xA75C, 0xA75C },   .{ 0xA75E, 0xA75E },   .{ 0xA760, 0xA760 },
    .{ 0xA760, 0xA760 },   .{ 0xA762, 0xA762 },   .{ 0xA764, 0xA764 },
    .{ 0xA764, 0xA764 },   .{ 0xA766, 0xA766 },   .{ 0xA768, 0xA768 },
    .{ 0xA768, 0xA768 },   .{ 0xA76A, 0xA76A },   .{ 0xA76C, 0xA76C },
    .{ 0xA76C, 0xA76C },   .{ 0xA76E, 0xA76E },   .{ 0xA779, 0xA779 },
    .{ 0xA779, 0xA779 },   .{ 0xA77B, 0xA77B },   .{ 0xA77D, 0xA77E },
    .{ 0xA77D, 0xA77E },   .{ 0xA780, 0xA780 },   .{ 0xA782, 0xA782 },
    .{ 0xA782, 0xA782 },   .{ 0xA784, 0xA784 },   .{ 0xA786, 0xA786 },
    .{ 0xA786, 0xA786 },   .{ 0xA78B, 0xA78B },   .{ 0xA78D, 0xA78D },
    .{ 0xA78D, 0xA78D },   .{ 0xA790, 0xA790 },   .{ 0xA792, 0xA792 },
    .{ 0xA792, 0xA792 },   .{ 0xA796, 0xA796 },   .{ 0xA798, 0xA798 },
    .{ 0xA798, 0xA798 },   .{ 0xA79A, 0xA79A },   .{ 0xA79C, 0xA79C },
    .{ 0xA79C, 0xA79C },   .{ 0xA79E, 0xA79E },   .{ 0xA7A0, 0xA7A0 },
    .{ 0xA7A0, 0xA7A0 },   .{ 0xA7A2, 0xA7A2 },   .{ 0xA7A4, 0xA7A4 },
    .{ 0xA7A4, 0xA7A4 },   .{ 0xA7A6, 0xA7A6 },   .{ 0xA7A8, 0xA7A8 },
    .{ 0xA7A8, 0xA7A8 },   .{ 0xA7AA, 0xA7AE },   .{ 0xA7B0, 0xA7B4 },
    .{ 0xA7B0, 0xA7B4 },   .{ 0xA7B6, 0xA7B6 },   .{ 0xA7B8, 0xA7B8 },
    .{ 0xA7B8, 0xA7B8 },   .{ 0xA7BA, 0xA7BA },   .{ 0xA7BC, 0xA7BC },
    .{ 0xA7BC, 0xA7BC },   .{ 0xA7BE, 0xA7BE },   .{ 0xA7C0, 0xA7C0 },
    .{ 0xA7C0, 0xA7C0 },   .{ 0xA7C2, 0xA7C2 },   .{ 0xA7C4, 0xA7C7 },
    .{ 0xA7C4, 0xA7C7 },   .{ 0xA7C9, 0xA7C9 },   .{ 0xA7D0, 0xA7D0 },
    .{ 0xA7D0, 0xA7D0 },   .{ 0xA7D6, 0xA7D6 },   .{ 0xA7D8, 0xA7D8 },
    .{ 0xA7D8, 0xA7D8 },   .{ 0xA7F5, 0xA7F5 },   .{ 0xFF21, 0xFF3A },
    .{ 0xFF21, 0xFF3A },   .{ 0x10400, 0x10427 }, .{ 0x104B0, 0x104D3 },
    .{ 0x104B0, 0x104D3 }, .{ 0x10570, 0x1057A }, .{ 0x1057C, 0x1058A },
    .{ 0x1057C, 0x1058A }, .{ 0x1058C, 0x10592 }, .{ 0x10594, 0x10595 },
    .{ 0x10594, 0x10595 }, .{ 0x10C80, 0x10CB2 }, .{ 0x118A0, 0x118BF },
    .{ 0x118A0, 0x118BF }, .{ 0x16E40, 0x16E5F }, .{ 0x1D400, 0x1D419 },
    .{ 0x1D400, 0x1D419 }, .{ 0x1D434, 0x1D44D }, .{ 0x1D468, 0x1D481 },
    .{ 0x1D468, 0x1D481 }, .{ 0x1D49C, 0x1D49C }, .{ 0x1D49E, 0x1D49F },
    .{ 0x1D49E, 0x1D49F }, .{ 0x1D4A2, 0x1D4A2 }, .{ 0x1D4A5, 0x1D4A6 },
    .{ 0x1D4A5, 0x1D4A6 }, .{ 0x1D4A9, 0x1D4AC }, .{ 0x1D4AE, 0x1D4B5 },
    .{ 0x1D4AE, 0x1D4B5 }, .{ 0x1D4D0, 0x1D4E9 }, .{ 0x1D504, 0x1D505 },
    .{ 0x1D504, 0x1D505 }, .{ 0x1D507, 0x1D50A }, .{ 0x1D50D, 0x1D514 },
    .{ 0x1D50D, 0x1D514 }, .{ 0x1D516, 0x1D51C }, .{ 0x1D538, 0x1D539 },
    .{ 0x1D538, 0x1D539 }, .{ 0x1D53B, 0x1D53E }, .{ 0x1D540, 0x1D544 },
    .{ 0x1D540, 0x1D544 }, .{ 0x1D546, 0x1D546 }, .{ 0x1D54A, 0x1D550 },
    .{ 0x1D54A, 0x1D550 }, .{ 0x1D56C, 0x1D585 }, .{ 0x1D5A0, 0x1D5B9 },
    .{ 0x1D5A0, 0x1D5B9 }, .{ 0x1D5D4, 0x1D5ED }, .{ 0x1D608, 0x1D621 },
    .{ 0x1D608, 0x1D621 }, .{ 0x1D63C, 0x1D655 }, .{ 0x1D670, 0x1D689 },
    .{ 0x1D670, 0x1D689 }, .{ 0x1D6A8, 0x1D6C0 }, .{ 0x1D6E2, 0x1D6FA },
    .{ 0x1D6E2, 0x1D6FA }, .{ 0x1D71C, 0x1D734 }, .{ 0x1D756, 0x1D76E },
    .{ 0x1D756, 0x1D76E }, .{ 0x1D790, 0x1D7A8 }, .{ 0x1D7CA, 0x1D7CA },
    .{ 0x1D7CA, 0x1D7CA }, .{ 0x1E900, 0x1E921 }, .{ 0x1F130, 0x1F149 },
    .{ 0x1F130, 0x1F149 }, .{ 0x1F150, 0x1F169 }, .{ 0x1F170, 0x1F189 },
    .{ 0x1F170, 0x1F189 },
};
/// 671 ranges.
const lower_ranges = [_][2]u21{
    .{ 0x61, 0x7A },       .{ 0xAA, 0xAA },       .{ 0xB5, 0xB5 },
    .{ 0xB5, 0xB5 },       .{ 0xBA, 0xBA },       .{ 0xDF, 0xF6 },
    .{ 0xDF, 0xF6 },       .{ 0xF8, 0xFF },       .{ 0x101, 0x101 },
    .{ 0x101, 0x101 },     .{ 0x103, 0x103 },     .{ 0x105, 0x105 },
    .{ 0x105, 0x105 },     .{ 0x107, 0x107 },     .{ 0x109, 0x109 },
    .{ 0x109, 0x109 },     .{ 0x10B, 0x10B },     .{ 0x10D, 0x10D },
    .{ 0x10D, 0x10D },     .{ 0x10F, 0x10F },     .{ 0x111, 0x111 },
    .{ 0x111, 0x111 },     .{ 0x113, 0x113 },     .{ 0x115, 0x115 },
    .{ 0x115, 0x115 },     .{ 0x117, 0x117 },     .{ 0x119, 0x119 },
    .{ 0x119, 0x119 },     .{ 0x11B, 0x11B },     .{ 0x11D, 0x11D },
    .{ 0x11D, 0x11D },     .{ 0x11F, 0x11F },     .{ 0x121, 0x121 },
    .{ 0x121, 0x121 },     .{ 0x123, 0x123 },     .{ 0x125, 0x125 },
    .{ 0x125, 0x125 },     .{ 0x127, 0x127 },     .{ 0x129, 0x129 },
    .{ 0x129, 0x129 },     .{ 0x12B, 0x12B },     .{ 0x12D, 0x12D },
    .{ 0x12D, 0x12D },     .{ 0x12F, 0x12F },     .{ 0x131, 0x131 },
    .{ 0x131, 0x131 },     .{ 0x133, 0x133 },     .{ 0x135, 0x135 },
    .{ 0x135, 0x135 },     .{ 0x137, 0x138 },     .{ 0x13A, 0x13A },
    .{ 0x13A, 0x13A },     .{ 0x13C, 0x13C },     .{ 0x13E, 0x13E },
    .{ 0x13E, 0x13E },     .{ 0x140, 0x140 },     .{ 0x142, 0x142 },
    .{ 0x142, 0x142 },     .{ 0x144, 0x144 },     .{ 0x146, 0x146 },
    .{ 0x146, 0x146 },     .{ 0x148, 0x149 },     .{ 0x14B, 0x14B },
    .{ 0x14B, 0x14B },     .{ 0x14D, 0x14D },     .{ 0x14F, 0x14F },
    .{ 0x14F, 0x14F },     .{ 0x151, 0x151 },     .{ 0x153, 0x153 },
    .{ 0x153, 0x153 },     .{ 0x155, 0x155 },     .{ 0x157, 0x157 },
    .{ 0x157, 0x157 },     .{ 0x159, 0x159 },     .{ 0x15B, 0x15B },
    .{ 0x15B, 0x15B },     .{ 0x15D, 0x15D },     .{ 0x15F, 0x15F },
    .{ 0x15F, 0x15F },     .{ 0x161, 0x161 },     .{ 0x163, 0x163 },
    .{ 0x163, 0x163 },     .{ 0x165, 0x165 },     .{ 0x167, 0x167 },
    .{ 0x167, 0x167 },     .{ 0x169, 0x169 },     .{ 0x16B, 0x16B },
    .{ 0x16B, 0x16B },     .{ 0x16D, 0x16D },     .{ 0x16F, 0x16F },
    .{ 0x16F, 0x16F },     .{ 0x171, 0x171 },     .{ 0x173, 0x173 },
    .{ 0x173, 0x173 },     .{ 0x175, 0x175 },     .{ 0x177, 0x177 },
    .{ 0x177, 0x177 },     .{ 0x17A, 0x17A },     .{ 0x17C, 0x17C },
    .{ 0x17C, 0x17C },     .{ 0x17E, 0x180 },     .{ 0x183, 0x183 },
    .{ 0x183, 0x183 },     .{ 0x185, 0x185 },     .{ 0x188, 0x188 },
    .{ 0x188, 0x188 },     .{ 0x18C, 0x18D },     .{ 0x192, 0x192 },
    .{ 0x192, 0x192 },     .{ 0x195, 0x195 },     .{ 0x199, 0x19B },
    .{ 0x199, 0x19B },     .{ 0x19E, 0x19E },     .{ 0x1A1, 0x1A1 },
    .{ 0x1A1, 0x1A1 },     .{ 0x1A3, 0x1A3 },     .{ 0x1A5, 0x1A5 },
    .{ 0x1A5, 0x1A5 },     .{ 0x1A8, 0x1A8 },     .{ 0x1AA, 0x1AB },
    .{ 0x1AA, 0x1AB },     .{ 0x1AD, 0x1AD },     .{ 0x1B0, 0x1B0 },
    .{ 0x1B0, 0x1B0 },     .{ 0x1B4, 0x1B4 },     .{ 0x1B6, 0x1B6 },
    .{ 0x1B6, 0x1B6 },     .{ 0x1B9, 0x1BA },     .{ 0x1BD, 0x1BF },
    .{ 0x1BD, 0x1BF },     .{ 0x1C5, 0x1C6 },     .{ 0x1C8, 0x1C9 },
    .{ 0x1C8, 0x1C9 },     .{ 0x1CB, 0x1CC },     .{ 0x1CE, 0x1CE },
    .{ 0x1CE, 0x1CE },     .{ 0x1D0, 0x1D0 },     .{ 0x1D2, 0x1D2 },
    .{ 0x1D2, 0x1D2 },     .{ 0x1D4, 0x1D4 },     .{ 0x1D6, 0x1D6 },
    .{ 0x1D6, 0x1D6 },     .{ 0x1D8, 0x1D8 },     .{ 0x1DA, 0x1DA },
    .{ 0x1DA, 0x1DA },     .{ 0x1DC, 0x1DD },     .{ 0x1DF, 0x1DF },
    .{ 0x1DF, 0x1DF },     .{ 0x1E1, 0x1E1 },     .{ 0x1E3, 0x1E3 },
    .{ 0x1E3, 0x1E3 },     .{ 0x1E5, 0x1E5 },     .{ 0x1E7, 0x1E7 },
    .{ 0x1E7, 0x1E7 },     .{ 0x1E9, 0x1E9 },     .{ 0x1EB, 0x1EB },
    .{ 0x1EB, 0x1EB },     .{ 0x1ED, 0x1ED },     .{ 0x1EF, 0x1F0 },
    .{ 0x1EF, 0x1F0 },     .{ 0x1F2, 0x1F3 },     .{ 0x1F5, 0x1F5 },
    .{ 0x1F5, 0x1F5 },     .{ 0x1F9, 0x1F9 },     .{ 0x1FB, 0x1FB },
    .{ 0x1FB, 0x1FB },     .{ 0x1FD, 0x1FD },     .{ 0x1FF, 0x1FF },
    .{ 0x1FF, 0x1FF },     .{ 0x201, 0x201 },     .{ 0x203, 0x203 },
    .{ 0x203, 0x203 },     .{ 0x205, 0x205 },     .{ 0x207, 0x207 },
    .{ 0x207, 0x207 },     .{ 0x209, 0x209 },     .{ 0x20B, 0x20B },
    .{ 0x20B, 0x20B },     .{ 0x20D, 0x20D },     .{ 0x20F, 0x20F },
    .{ 0x20F, 0x20F },     .{ 0x211, 0x211 },     .{ 0x213, 0x213 },
    .{ 0x213, 0x213 },     .{ 0x215, 0x215 },     .{ 0x217, 0x217 },
    .{ 0x217, 0x217 },     .{ 0x219, 0x219 },     .{ 0x21B, 0x21B },
    .{ 0x21B, 0x21B },     .{ 0x21D, 0x21D },     .{ 0x21F, 0x21F },
    .{ 0x21F, 0x21F },     .{ 0x221, 0x221 },     .{ 0x223, 0x223 },
    .{ 0x223, 0x223 },     .{ 0x225, 0x225 },     .{ 0x227, 0x227 },
    .{ 0x227, 0x227 },     .{ 0x229, 0x229 },     .{ 0x22B, 0x22B },
    .{ 0x22B, 0x22B },     .{ 0x22D, 0x22D },     .{ 0x22F, 0x22F },
    .{ 0x22F, 0x22F },     .{ 0x231, 0x231 },     .{ 0x233, 0x239 },
    .{ 0x233, 0x239 },     .{ 0x23C, 0x23C },     .{ 0x23F, 0x240 },
    .{ 0x23F, 0x240 },     .{ 0x242, 0x242 },     .{ 0x247, 0x247 },
    .{ 0x247, 0x247 },     .{ 0x249, 0x249 },     .{ 0x24B, 0x24B },
    .{ 0x24B, 0x24B },     .{ 0x24D, 0x24D },     .{ 0x24F, 0x293 },
    .{ 0x24F, 0x293 },     .{ 0x295, 0x2B8 },     .{ 0x2C0, 0x2C1 },
    .{ 0x2C0, 0x2C1 },     .{ 0x2E0, 0x2E4 },     .{ 0x345, 0x345 },
    .{ 0x345, 0x345 },     .{ 0x371, 0x371 },     .{ 0x373, 0x373 },
    .{ 0x373, 0x373 },     .{ 0x377, 0x377 },     .{ 0x37A, 0x37D },
    .{ 0x37A, 0x37D },     .{ 0x390, 0x390 },     .{ 0x3AC, 0x3CE },
    .{ 0x3AC, 0x3CE },     .{ 0x3D0, 0x3D1 },     .{ 0x3D5, 0x3D7 },
    .{ 0x3D5, 0x3D7 },     .{ 0x3D9, 0x3D9 },     .{ 0x3DB, 0x3DB },
    .{ 0x3DB, 0x3DB },     .{ 0x3DD, 0x3DD },     .{ 0x3DF, 0x3DF },
    .{ 0x3DF, 0x3DF },     .{ 0x3E1, 0x3E1 },     .{ 0x3E3, 0x3E3 },
    .{ 0x3E3, 0x3E3 },     .{ 0x3E5, 0x3E5 },     .{ 0x3E7, 0x3E7 },
    .{ 0x3E7, 0x3E7 },     .{ 0x3E9, 0x3E9 },     .{ 0x3EB, 0x3EB },
    .{ 0x3EB, 0x3EB },     .{ 0x3ED, 0x3ED },     .{ 0x3EF, 0x3F3 },
    .{ 0x3EF, 0x3F3 },     .{ 0x3F5, 0x3F5 },     .{ 0x3F8, 0x3F8 },
    .{ 0x3F8, 0x3F8 },     .{ 0x3FB, 0x3FC },     .{ 0x430, 0x45F },
    .{ 0x430, 0x45F },     .{ 0x461, 0x461 },     .{ 0x463, 0x463 },
    .{ 0x463, 0x463 },     .{ 0x465, 0x465 },     .{ 0x467, 0x467 },
    .{ 0x467, 0x467 },     .{ 0x469, 0x469 },     .{ 0x46B, 0x46B },
    .{ 0x46B, 0x46B },     .{ 0x46D, 0x46D },     .{ 0x46F, 0x46F },
    .{ 0x46F, 0x46F },     .{ 0x471, 0x471 },     .{ 0x473, 0x473 },
    .{ 0x473, 0x473 },     .{ 0x475, 0x475 },     .{ 0x477, 0x477 },
    .{ 0x477, 0x477 },     .{ 0x479, 0x479 },     .{ 0x47B, 0x47B },
    .{ 0x47B, 0x47B },     .{ 0x47D, 0x47D },     .{ 0x47F, 0x47F },
    .{ 0x47F, 0x47F },     .{ 0x481, 0x481 },     .{ 0x48B, 0x48B },
    .{ 0x48B, 0x48B },     .{ 0x48D, 0x48D },     .{ 0x48F, 0x48F },
    .{ 0x48F, 0x48F },     .{ 0x491, 0x491 },     .{ 0x493, 0x493 },
    .{ 0x493, 0x493 },     .{ 0x495, 0x495 },     .{ 0x497, 0x497 },
    .{ 0x497, 0x497 },     .{ 0x499, 0x499 },     .{ 0x49B, 0x49B },
    .{ 0x49B, 0x49B },     .{ 0x49D, 0x49D },     .{ 0x49F, 0x49F },
    .{ 0x49F, 0x49F },     .{ 0x4A1, 0x4A1 },     .{ 0x4A3, 0x4A3 },
    .{ 0x4A3, 0x4A3 },     .{ 0x4A5, 0x4A5 },     .{ 0x4A7, 0x4A7 },
    .{ 0x4A7, 0x4A7 },     .{ 0x4A9, 0x4A9 },     .{ 0x4AB, 0x4AB },
    .{ 0x4AB, 0x4AB },     .{ 0x4AD, 0x4AD },     .{ 0x4AF, 0x4AF },
    .{ 0x4AF, 0x4AF },     .{ 0x4B1, 0x4B1 },     .{ 0x4B3, 0x4B3 },
    .{ 0x4B3, 0x4B3 },     .{ 0x4B5, 0x4B5 },     .{ 0x4B7, 0x4B7 },
    .{ 0x4B7, 0x4B7 },     .{ 0x4B9, 0x4B9 },     .{ 0x4BB, 0x4BB },
    .{ 0x4BB, 0x4BB },     .{ 0x4BD, 0x4BD },     .{ 0x4BF, 0x4BF },
    .{ 0x4BF, 0x4BF },     .{ 0x4C2, 0x4C2 },     .{ 0x4C4, 0x4C4 },
    .{ 0x4C4, 0x4C4 },     .{ 0x4C6, 0x4C6 },     .{ 0x4C8, 0x4C8 },
    .{ 0x4C8, 0x4C8 },     .{ 0x4CA, 0x4CA },     .{ 0x4CC, 0x4CC },
    .{ 0x4CC, 0x4CC },     .{ 0x4CE, 0x4CF },     .{ 0x4D1, 0x4D1 },
    .{ 0x4D1, 0x4D1 },     .{ 0x4D3, 0x4D3 },     .{ 0x4D5, 0x4D5 },
    .{ 0x4D5, 0x4D5 },     .{ 0x4D7, 0x4D7 },     .{ 0x4D9, 0x4D9 },
    .{ 0x4D9, 0x4D9 },     .{ 0x4DB, 0x4DB },     .{ 0x4DD, 0x4DD },
    .{ 0x4DD, 0x4DD },     .{ 0x4DF, 0x4DF },     .{ 0x4E1, 0x4E1 },
    .{ 0x4E1, 0x4E1 },     .{ 0x4E3, 0x4E3 },     .{ 0x4E5, 0x4E5 },
    .{ 0x4E5, 0x4E5 },     .{ 0x4E7, 0x4E7 },     .{ 0x4E9, 0x4E9 },
    .{ 0x4E9, 0x4E9 },     .{ 0x4EB, 0x4EB },     .{ 0x4ED, 0x4ED },
    .{ 0x4ED, 0x4ED },     .{ 0x4EF, 0x4EF },     .{ 0x4F1, 0x4F1 },
    .{ 0x4F1, 0x4F1 },     .{ 0x4F3, 0x4F3 },     .{ 0x4F5, 0x4F5 },
    .{ 0x4F5, 0x4F5 },     .{ 0x4F7, 0x4F7 },     .{ 0x4F9, 0x4F9 },
    .{ 0x4F9, 0x4F9 },     .{ 0x4FB, 0x4FB },     .{ 0x4FD, 0x4FD },
    .{ 0x4FD, 0x4FD },     .{ 0x4FF, 0x4FF },     .{ 0x501, 0x501 },
    .{ 0x501, 0x501 },     .{ 0x503, 0x503 },     .{ 0x505, 0x505 },
    .{ 0x505, 0x505 },     .{ 0x507, 0x507 },     .{ 0x509, 0x509 },
    .{ 0x509, 0x509 },     .{ 0x50B, 0x50B },     .{ 0x50D, 0x50D },
    .{ 0x50D, 0x50D },     .{ 0x50F, 0x50F },     .{ 0x511, 0x511 },
    .{ 0x511, 0x511 },     .{ 0x513, 0x513 },     .{ 0x515, 0x515 },
    .{ 0x515, 0x515 },     .{ 0x517, 0x517 },     .{ 0x519, 0x519 },
    .{ 0x519, 0x519 },     .{ 0x51B, 0x51B },     .{ 0x51D, 0x51D },
    .{ 0x51D, 0x51D },     .{ 0x51F, 0x51F },     .{ 0x521, 0x521 },
    .{ 0x521, 0x521 },     .{ 0x523, 0x523 },     .{ 0x525, 0x525 },
    .{ 0x525, 0x525 },     .{ 0x527, 0x527 },     .{ 0x529, 0x529 },
    .{ 0x529, 0x529 },     .{ 0x52B, 0x52B },     .{ 0x52D, 0x52D },
    .{ 0x52D, 0x52D },     .{ 0x52F, 0x52F },     .{ 0x560, 0x588 },
    .{ 0x560, 0x588 },     .{ 0x10D0, 0x10FA },   .{ 0x10FC, 0x10FF },
    .{ 0x10FC, 0x10FF },   .{ 0x13F8, 0x13FD },   .{ 0x1C80, 0x1C88 },
    .{ 0x1C80, 0x1C88 },   .{ 0x1D00, 0x1DBF },   .{ 0x1E01, 0x1E01 },
    .{ 0x1E01, 0x1E01 },   .{ 0x1E03, 0x1E03 },   .{ 0x1E05, 0x1E05 },
    .{ 0x1E05, 0x1E05 },   .{ 0x1E07, 0x1E07 },   .{ 0x1E09, 0x1E09 },
    .{ 0x1E09, 0x1E09 },   .{ 0x1E0B, 0x1E0B },   .{ 0x1E0D, 0x1E0D },
    .{ 0x1E0D, 0x1E0D },   .{ 0x1E0F, 0x1E0F },   .{ 0x1E11, 0x1E11 },
    .{ 0x1E11, 0x1E11 },   .{ 0x1E13, 0x1E13 },   .{ 0x1E15, 0x1E15 },
    .{ 0x1E15, 0x1E15 },   .{ 0x1E17, 0x1E17 },   .{ 0x1E19, 0x1E19 },
    .{ 0x1E19, 0x1E19 },   .{ 0x1E1B, 0x1E1B },   .{ 0x1E1D, 0x1E1D },
    .{ 0x1E1D, 0x1E1D },   .{ 0x1E1F, 0x1E1F },   .{ 0x1E21, 0x1E21 },
    .{ 0x1E21, 0x1E21 },   .{ 0x1E23, 0x1E23 },   .{ 0x1E25, 0x1E25 },
    .{ 0x1E25, 0x1E25 },   .{ 0x1E27, 0x1E27 },   .{ 0x1E29, 0x1E29 },
    .{ 0x1E29, 0x1E29 },   .{ 0x1E2B, 0x1E2B },   .{ 0x1E2D, 0x1E2D },
    .{ 0x1E2D, 0x1E2D },   .{ 0x1E2F, 0x1E2F },   .{ 0x1E31, 0x1E31 },
    .{ 0x1E31, 0x1E31 },   .{ 0x1E33, 0x1E33 },   .{ 0x1E35, 0x1E35 },
    .{ 0x1E35, 0x1E35 },   .{ 0x1E37, 0x1E37 },   .{ 0x1E39, 0x1E39 },
    .{ 0x1E39, 0x1E39 },   .{ 0x1E3B, 0x1E3B },   .{ 0x1E3D, 0x1E3D },
    .{ 0x1E3D, 0x1E3D },   .{ 0x1E3F, 0x1E3F },   .{ 0x1E41, 0x1E41 },
    .{ 0x1E41, 0x1E41 },   .{ 0x1E43, 0x1E43 },   .{ 0x1E45, 0x1E45 },
    .{ 0x1E45, 0x1E45 },   .{ 0x1E47, 0x1E47 },   .{ 0x1E49, 0x1E49 },
    .{ 0x1E49, 0x1E49 },   .{ 0x1E4B, 0x1E4B },   .{ 0x1E4D, 0x1E4D },
    .{ 0x1E4D, 0x1E4D },   .{ 0x1E4F, 0x1E4F },   .{ 0x1E51, 0x1E51 },
    .{ 0x1E51, 0x1E51 },   .{ 0x1E53, 0x1E53 },   .{ 0x1E55, 0x1E55 },
    .{ 0x1E55, 0x1E55 },   .{ 0x1E57, 0x1E57 },   .{ 0x1E59, 0x1E59 },
    .{ 0x1E59, 0x1E59 },   .{ 0x1E5B, 0x1E5B },   .{ 0x1E5D, 0x1E5D },
    .{ 0x1E5D, 0x1E5D },   .{ 0x1E5F, 0x1E5F },   .{ 0x1E61, 0x1E61 },
    .{ 0x1E61, 0x1E61 },   .{ 0x1E63, 0x1E63 },   .{ 0x1E65, 0x1E65 },
    .{ 0x1E65, 0x1E65 },   .{ 0x1E67, 0x1E67 },   .{ 0x1E69, 0x1E69 },
    .{ 0x1E69, 0x1E69 },   .{ 0x1E6B, 0x1E6B },   .{ 0x1E6D, 0x1E6D },
    .{ 0x1E6D, 0x1E6D },   .{ 0x1E6F, 0x1E6F },   .{ 0x1E71, 0x1E71 },
    .{ 0x1E71, 0x1E71 },   .{ 0x1E73, 0x1E73 },   .{ 0x1E75, 0x1E75 },
    .{ 0x1E75, 0x1E75 },   .{ 0x1E77, 0x1E77 },   .{ 0x1E79, 0x1E79 },
    .{ 0x1E79, 0x1E79 },   .{ 0x1E7B, 0x1E7B },   .{ 0x1E7D, 0x1E7D },
    .{ 0x1E7D, 0x1E7D },   .{ 0x1E7F, 0x1E7F },   .{ 0x1E81, 0x1E81 },
    .{ 0x1E81, 0x1E81 },   .{ 0x1E83, 0x1E83 },   .{ 0x1E85, 0x1E85 },
    .{ 0x1E85, 0x1E85 },   .{ 0x1E87, 0x1E87 },   .{ 0x1E89, 0x1E89 },
    .{ 0x1E89, 0x1E89 },   .{ 0x1E8B, 0x1E8B },   .{ 0x1E8D, 0x1E8D },
    .{ 0x1E8D, 0x1E8D },   .{ 0x1E8F, 0x1E8F },   .{ 0x1E91, 0x1E91 },
    .{ 0x1E91, 0x1E91 },   .{ 0x1E93, 0x1E93 },   .{ 0x1E95, 0x1E9D },
    .{ 0x1E95, 0x1E9D },   .{ 0x1E9F, 0x1E9F },   .{ 0x1EA1, 0x1EA1 },
    .{ 0x1EA1, 0x1EA1 },   .{ 0x1EA3, 0x1EA3 },   .{ 0x1EA5, 0x1EA5 },
    .{ 0x1EA5, 0x1EA5 },   .{ 0x1EA7, 0x1EA7 },   .{ 0x1EA9, 0x1EA9 },
    .{ 0x1EA9, 0x1EA9 },   .{ 0x1EAB, 0x1EAB },   .{ 0x1EAD, 0x1EAD },
    .{ 0x1EAD, 0x1EAD },   .{ 0x1EAF, 0x1EAF },   .{ 0x1EB1, 0x1EB1 },
    .{ 0x1EB1, 0x1EB1 },   .{ 0x1EB3, 0x1EB3 },   .{ 0x1EB5, 0x1EB5 },
    .{ 0x1EB5, 0x1EB5 },   .{ 0x1EB7, 0x1EB7 },   .{ 0x1EB9, 0x1EB9 },
    .{ 0x1EB9, 0x1EB9 },   .{ 0x1EBB, 0x1EBB },   .{ 0x1EBD, 0x1EBD },
    .{ 0x1EBD, 0x1EBD },   .{ 0x1EBF, 0x1EBF },   .{ 0x1EC1, 0x1EC1 },
    .{ 0x1EC1, 0x1EC1 },   .{ 0x1EC3, 0x1EC3 },   .{ 0x1EC5, 0x1EC5 },
    .{ 0x1EC5, 0x1EC5 },   .{ 0x1EC7, 0x1EC7 },   .{ 0x1EC9, 0x1EC9 },
    .{ 0x1EC9, 0x1EC9 },   .{ 0x1ECB, 0x1ECB },   .{ 0x1ECD, 0x1ECD },
    .{ 0x1ECD, 0x1ECD },   .{ 0x1ECF, 0x1ECF },   .{ 0x1ED1, 0x1ED1 },
    .{ 0x1ED1, 0x1ED1 },   .{ 0x1ED3, 0x1ED3 },   .{ 0x1ED5, 0x1ED5 },
    .{ 0x1ED5, 0x1ED5 },   .{ 0x1ED7, 0x1ED7 },   .{ 0x1ED9, 0x1ED9 },
    .{ 0x1ED9, 0x1ED9 },   .{ 0x1EDB, 0x1EDB },   .{ 0x1EDD, 0x1EDD },
    .{ 0x1EDD, 0x1EDD },   .{ 0x1EDF, 0x1EDF },   .{ 0x1EE1, 0x1EE1 },
    .{ 0x1EE1, 0x1EE1 },   .{ 0x1EE3, 0x1EE3 },   .{ 0x1EE5, 0x1EE5 },
    .{ 0x1EE5, 0x1EE5 },   .{ 0x1EE7, 0x1EE7 },   .{ 0x1EE9, 0x1EE9 },
    .{ 0x1EE9, 0x1EE9 },   .{ 0x1EEB, 0x1EEB },   .{ 0x1EED, 0x1EED },
    .{ 0x1EED, 0x1EED },   .{ 0x1EEF, 0x1EEF },   .{ 0x1EF1, 0x1EF1 },
    .{ 0x1EF1, 0x1EF1 },   .{ 0x1EF3, 0x1EF3 },   .{ 0x1EF5, 0x1EF5 },
    .{ 0x1EF5, 0x1EF5 },   .{ 0x1EF7, 0x1EF7 },   .{ 0x1EF9, 0x1EF9 },
    .{ 0x1EF9, 0x1EF9 },   .{ 0x1EFB, 0x1EFB },   .{ 0x1EFD, 0x1EFD },
    .{ 0x1EFD, 0x1EFD },   .{ 0x1EFF, 0x1F07 },   .{ 0x1F10, 0x1F15 },
    .{ 0x1F10, 0x1F15 },   .{ 0x1F20, 0x1F27 },   .{ 0x1F30, 0x1F37 },
    .{ 0x1F30, 0x1F37 },   .{ 0x1F40, 0x1F45 },   .{ 0x1F50, 0x1F57 },
    .{ 0x1F50, 0x1F57 },   .{ 0x1F60, 0x1F67 },   .{ 0x1F70, 0x1F7D },
    .{ 0x1F70, 0x1F7D },   .{ 0x1F80, 0x1FB4 },   .{ 0x1FB6, 0x1FB7 },
    .{ 0x1FB6, 0x1FB7 },   .{ 0x1FBC, 0x1FBC },   .{ 0x1FBE, 0x1FBE },
    .{ 0x1FBE, 0x1FBE },   .{ 0x1FC2, 0x1FC4 },   .{ 0x1FC6, 0x1FC7 },
    .{ 0x1FC6, 0x1FC7 },   .{ 0x1FCC, 0x1FCC },   .{ 0x1FD0, 0x1FD3 },
    .{ 0x1FD0, 0x1FD3 },   .{ 0x1FD6, 0x1FD7 },   .{ 0x1FE0, 0x1FE7 },
    .{ 0x1FE0, 0x1FE7 },   .{ 0x1FF2, 0x1FF4 },   .{ 0x1FF6, 0x1FF7 },
    .{ 0x1FF6, 0x1FF7 },   .{ 0x1FFC, 0x1FFC },   .{ 0x2071, 0x2071 },
    .{ 0x2071, 0x2071 },   .{ 0x207F, 0x207F },   .{ 0x2090, 0x209C },
    .{ 0x2090, 0x209C },   .{ 0x210A, 0x210A },   .{ 0x210E, 0x210F },
    .{ 0x210E, 0x210F },   .{ 0x2113, 0x2113 },   .{ 0x212F, 0x212F },
    .{ 0x212F, 0x212F },   .{ 0x2134, 0x2134 },   .{ 0x2139, 0x2139 },
    .{ 0x2139, 0x2139 },   .{ 0x213C, 0x213D },   .{ 0x2146, 0x2149 },
    .{ 0x2146, 0x2149 },   .{ 0x214E, 0x214E },   .{ 0x2170, 0x217F },
    .{ 0x2170, 0x217F },   .{ 0x2184, 0x2184 },   .{ 0x24D0, 0x24E9 },
    .{ 0x24D0, 0x24E9 },   .{ 0x2C30, 0x2C5F },   .{ 0x2C61, 0x2C61 },
    .{ 0x2C61, 0x2C61 },   .{ 0x2C65, 0x2C66 },   .{ 0x2C68, 0x2C68 },
    .{ 0x2C68, 0x2C68 },   .{ 0x2C6A, 0x2C6A },   .{ 0x2C6C, 0x2C6C },
    .{ 0x2C6C, 0x2C6C },   .{ 0x2C71, 0x2C71 },   .{ 0x2C73, 0x2C74 },
    .{ 0x2C73, 0x2C74 },   .{ 0x2C76, 0x2C7D },   .{ 0x2C81, 0x2C81 },
    .{ 0x2C81, 0x2C81 },   .{ 0x2C83, 0x2C83 },   .{ 0x2C85, 0x2C85 },
    .{ 0x2C85, 0x2C85 },   .{ 0x2C87, 0x2C87 },   .{ 0x2C89, 0x2C89 },
    .{ 0x2C89, 0x2C89 },   .{ 0x2C8B, 0x2C8B },   .{ 0x2C8D, 0x2C8D },
    .{ 0x2C8D, 0x2C8D },   .{ 0x2C8F, 0x2C8F },   .{ 0x2C91, 0x2C91 },
    .{ 0x2C91, 0x2C91 },   .{ 0x2C93, 0x2C93 },   .{ 0x2C95, 0x2C95 },
    .{ 0x2C95, 0x2C95 },   .{ 0x2C97, 0x2C97 },   .{ 0x2C99, 0x2C99 },
    .{ 0x2C99, 0x2C99 },   .{ 0x2C9B, 0x2C9B },   .{ 0x2C9D, 0x2C9D },
    .{ 0x2C9D, 0x2C9D },   .{ 0x2C9F, 0x2C9F },   .{ 0x2CA1, 0x2CA1 },
    .{ 0x2CA1, 0x2CA1 },   .{ 0x2CA3, 0x2CA3 },   .{ 0x2CA5, 0x2CA5 },
    .{ 0x2CA5, 0x2CA5 },   .{ 0x2CA7, 0x2CA7 },   .{ 0x2CA9, 0x2CA9 },
    .{ 0x2CA9, 0x2CA9 },   .{ 0x2CAB, 0x2CAB },   .{ 0x2CAD, 0x2CAD },
    .{ 0x2CAD, 0x2CAD },   .{ 0x2CAF, 0x2CAF },   .{ 0x2CB1, 0x2CB1 },
    .{ 0x2CB1, 0x2CB1 },   .{ 0x2CB3, 0x2CB3 },   .{ 0x2CB5, 0x2CB5 },
    .{ 0x2CB5, 0x2CB5 },   .{ 0x2CB7, 0x2CB7 },   .{ 0x2CB9, 0x2CB9 },
    .{ 0x2CB9, 0x2CB9 },   .{ 0x2CBB, 0x2CBB },   .{ 0x2CBD, 0x2CBD },
    .{ 0x2CBD, 0x2CBD },   .{ 0x2CBF, 0x2CBF },   .{ 0x2CC1, 0x2CC1 },
    .{ 0x2CC1, 0x2CC1 },   .{ 0x2CC3, 0x2CC3 },   .{ 0x2CC5, 0x2CC5 },
    .{ 0x2CC5, 0x2CC5 },   .{ 0x2CC7, 0x2CC7 },   .{ 0x2CC9, 0x2CC9 },
    .{ 0x2CC9, 0x2CC9 },   .{ 0x2CCB, 0x2CCB },   .{ 0x2CCD, 0x2CCD },
    .{ 0x2CCD, 0x2CCD },   .{ 0x2CCF, 0x2CCF },   .{ 0x2CD1, 0x2CD1 },
    .{ 0x2CD1, 0x2CD1 },   .{ 0x2CD3, 0x2CD3 },   .{ 0x2CD5, 0x2CD5 },
    .{ 0x2CD5, 0x2CD5 },   .{ 0x2CD7, 0x2CD7 },   .{ 0x2CD9, 0x2CD9 },
    .{ 0x2CD9, 0x2CD9 },   .{ 0x2CDB, 0x2CDB },   .{ 0x2CDD, 0x2CDD },
    .{ 0x2CDD, 0x2CDD },   .{ 0x2CDF, 0x2CDF },   .{ 0x2CE1, 0x2CE1 },
    .{ 0x2CE1, 0x2CE1 },   .{ 0x2CE3, 0x2CE4 },   .{ 0x2CEC, 0x2CEC },
    .{ 0x2CEC, 0x2CEC },   .{ 0x2CEE, 0x2CEE },   .{ 0x2CF3, 0x2CF3 },
    .{ 0x2CF3, 0x2CF3 },   .{ 0x2D00, 0x2D25 },   .{ 0x2D27, 0x2D27 },
    .{ 0x2D27, 0x2D27 },   .{ 0x2D2D, 0x2D2D },   .{ 0xA641, 0xA641 },
    .{ 0xA641, 0xA641 },   .{ 0xA643, 0xA643 },   .{ 0xA645, 0xA645 },
    .{ 0xA645, 0xA645 },   .{ 0xA647, 0xA647 },   .{ 0xA649, 0xA649 },
    .{ 0xA649, 0xA649 },   .{ 0xA64B, 0xA64B },   .{ 0xA64D, 0xA64D },
    .{ 0xA64D, 0xA64D },   .{ 0xA64F, 0xA64F },   .{ 0xA651, 0xA651 },
    .{ 0xA651, 0xA651 },   .{ 0xA653, 0xA653 },   .{ 0xA655, 0xA655 },
    .{ 0xA655, 0xA655 },   .{ 0xA657, 0xA657 },   .{ 0xA659, 0xA659 },
    .{ 0xA659, 0xA659 },   .{ 0xA65B, 0xA65B },   .{ 0xA65D, 0xA65D },
    .{ 0xA65D, 0xA65D },   .{ 0xA65F, 0xA65F },   .{ 0xA661, 0xA661 },
    .{ 0xA661, 0xA661 },   .{ 0xA663, 0xA663 },   .{ 0xA665, 0xA665 },
    .{ 0xA665, 0xA665 },   .{ 0xA667, 0xA667 },   .{ 0xA669, 0xA669 },
    .{ 0xA669, 0xA669 },   .{ 0xA66B, 0xA66B },   .{ 0xA66D, 0xA66D },
    .{ 0xA66D, 0xA66D },   .{ 0xA681, 0xA681 },   .{ 0xA683, 0xA683 },
    .{ 0xA683, 0xA683 },   .{ 0xA685, 0xA685 },   .{ 0xA687, 0xA687 },
    .{ 0xA687, 0xA687 },   .{ 0xA689, 0xA689 },   .{ 0xA68B, 0xA68B },
    .{ 0xA68B, 0xA68B },   .{ 0xA68D, 0xA68D },   .{ 0xA68F, 0xA68F },
    .{ 0xA68F, 0xA68F },   .{ 0xA691, 0xA691 },   .{ 0xA693, 0xA693 },
    .{ 0xA693, 0xA693 },   .{ 0xA695, 0xA695 },   .{ 0xA697, 0xA697 },
    .{ 0xA697, 0xA697 },   .{ 0xA699, 0xA699 },   .{ 0xA69B, 0xA69D },
    .{ 0xA69B, 0xA69D },   .{ 0xA723, 0xA723 },   .{ 0xA725, 0xA725 },
    .{ 0xA725, 0xA725 },   .{ 0xA727, 0xA727 },   .{ 0xA729, 0xA729 },
    .{ 0xA729, 0xA729 },   .{ 0xA72B, 0xA72B },   .{ 0xA72D, 0xA72D },
    .{ 0xA72D, 0xA72D },   .{ 0xA72F, 0xA731 },   .{ 0xA733, 0xA733 },
    .{ 0xA733, 0xA733 },   .{ 0xA735, 0xA735 },   .{ 0xA737, 0xA737 },
    .{ 0xA737, 0xA737 },   .{ 0xA739, 0xA739 },   .{ 0xA73B, 0xA73B },
    .{ 0xA73B, 0xA73B },   .{ 0xA73D, 0xA73D },   .{ 0xA73F, 0xA73F },
    .{ 0xA73F, 0xA73F },   .{ 0xA741, 0xA741 },   .{ 0xA743, 0xA743 },
    .{ 0xA743, 0xA743 },   .{ 0xA745, 0xA745 },   .{ 0xA747, 0xA747 },
    .{ 0xA747, 0xA747 },   .{ 0xA749, 0xA749 },   .{ 0xA74B, 0xA74B },
    .{ 0xA74B, 0xA74B },   .{ 0xA74D, 0xA74D },   .{ 0xA74F, 0xA74F },
    .{ 0xA74F, 0xA74F },   .{ 0xA751, 0xA751 },   .{ 0xA753, 0xA753 },
    .{ 0xA753, 0xA753 },   .{ 0xA755, 0xA755 },   .{ 0xA757, 0xA757 },
    .{ 0xA757, 0xA757 },   .{ 0xA759, 0xA759 },   .{ 0xA75B, 0xA75B },
    .{ 0xA75B, 0xA75B },   .{ 0xA75D, 0xA75D },   .{ 0xA75F, 0xA75F },
    .{ 0xA75F, 0xA75F },   .{ 0xA761, 0xA761 },   .{ 0xA763, 0xA763 },
    .{ 0xA763, 0xA763 },   .{ 0xA765, 0xA765 },   .{ 0xA767, 0xA767 },
    .{ 0xA767, 0xA767 },   .{ 0xA769, 0xA769 },   .{ 0xA76B, 0xA76B },
    .{ 0xA76B, 0xA76B },   .{ 0xA76D, 0xA76D },   .{ 0xA76F, 0xA778 },
    .{ 0xA76F, 0xA778 },   .{ 0xA77A, 0xA77A },   .{ 0xA77C, 0xA77C },
    .{ 0xA77C, 0xA77C },   .{ 0xA77F, 0xA77F },   .{ 0xA781, 0xA781 },
    .{ 0xA781, 0xA781 },   .{ 0xA783, 0xA783 },   .{ 0xA785, 0xA785 },
    .{ 0xA785, 0xA785 },   .{ 0xA787, 0xA787 },   .{ 0xA78C, 0xA78C },
    .{ 0xA78C, 0xA78C },   .{ 0xA78E, 0xA78E },   .{ 0xA791, 0xA791 },
    .{ 0xA791, 0xA791 },   .{ 0xA793, 0xA795 },   .{ 0xA797, 0xA797 },
    .{ 0xA797, 0xA797 },   .{ 0xA799, 0xA799 },   .{ 0xA79B, 0xA79B },
    .{ 0xA79B, 0xA79B },   .{ 0xA79D, 0xA79D },   .{ 0xA79F, 0xA79F },
    .{ 0xA79F, 0xA79F },   .{ 0xA7A1, 0xA7A1 },   .{ 0xA7A3, 0xA7A3 },
    .{ 0xA7A3, 0xA7A3 },   .{ 0xA7A5, 0xA7A5 },   .{ 0xA7A7, 0xA7A7 },
    .{ 0xA7A7, 0xA7A7 },   .{ 0xA7A9, 0xA7A9 },   .{ 0xA7AF, 0xA7AF },
    .{ 0xA7AF, 0xA7AF },   .{ 0xA7B5, 0xA7B5 },   .{ 0xA7B7, 0xA7B7 },
    .{ 0xA7B7, 0xA7B7 },   .{ 0xA7B9, 0xA7B9 },   .{ 0xA7BB, 0xA7BB },
    .{ 0xA7BB, 0xA7BB },   .{ 0xA7BD, 0xA7BD },   .{ 0xA7BF, 0xA7BF },
    .{ 0xA7BF, 0xA7BF },   .{ 0xA7C1, 0xA7C1 },   .{ 0xA7C3, 0xA7C3 },
    .{ 0xA7C3, 0xA7C3 },   .{ 0xA7C8, 0xA7C8 },   .{ 0xA7CA, 0xA7CA },
    .{ 0xA7CA, 0xA7CA },   .{ 0xA7D1, 0xA7D1 },   .{ 0xA7D3, 0xA7D3 },
    .{ 0xA7D3, 0xA7D3 },   .{ 0xA7D5, 0xA7D5 },   .{ 0xA7D7, 0xA7D7 },
    .{ 0xA7D7, 0xA7D7 },   .{ 0xA7D9, 0xA7D9 },   .{ 0xA7F2, 0xA7F4 },
    .{ 0xA7F2, 0xA7F4 },   .{ 0xA7F6, 0xA7F6 },   .{ 0xA7F8, 0xA7FA },
    .{ 0xA7F8, 0xA7FA },   .{ 0xAB30, 0xAB5A },   .{ 0xAB5C, 0xAB69 },
    .{ 0xAB5C, 0xAB69 },   .{ 0xAB70, 0xABBF },   .{ 0xFB00, 0xFB06 },
    .{ 0xFB00, 0xFB06 },   .{ 0xFB13, 0xFB17 },   .{ 0xFF41, 0xFF5A },
    .{ 0xFF41, 0xFF5A },   .{ 0x10428, 0x1044F }, .{ 0x104D8, 0x104FB },
    .{ 0x104D8, 0x104FB }, .{ 0x10597, 0x105A1 }, .{ 0x105A3, 0x105B1 },
    .{ 0x105A3, 0x105B1 }, .{ 0x105B3, 0x105B9 }, .{ 0x105BB, 0x105BC },
    .{ 0x105BB, 0x105BC }, .{ 0x10780, 0x10780 }, .{ 0x10783, 0x10785 },
    .{ 0x10783, 0x10785 }, .{ 0x10787, 0x107B0 }, .{ 0x107B2, 0x107BA },
    .{ 0x107B2, 0x107BA }, .{ 0x10CC0, 0x10CF2 }, .{ 0x118C0, 0x118DF },
    .{ 0x118C0, 0x118DF }, .{ 0x16E60, 0x16E7F }, .{ 0x1D41A, 0x1D433 },
    .{ 0x1D41A, 0x1D433 }, .{ 0x1D44E, 0x1D454 }, .{ 0x1D456, 0x1D467 },
    .{ 0x1D456, 0x1D467 }, .{ 0x1D482, 0x1D49B }, .{ 0x1D4B6, 0x1D4B9 },
    .{ 0x1D4B6, 0x1D4B9 }, .{ 0x1D4BB, 0x1D4BB }, .{ 0x1D4BD, 0x1D4C3 },
    .{ 0x1D4BD, 0x1D4C3 }, .{ 0x1D4C5, 0x1D4CF }, .{ 0x1D4EA, 0x1D503 },
    .{ 0x1D4EA, 0x1D503 }, .{ 0x1D51E, 0x1D537 }, .{ 0x1D552, 0x1D56B },
    .{ 0x1D552, 0x1D56B }, .{ 0x1D586, 0x1D59F }, .{ 0x1D5BA, 0x1D5D3 },
    .{ 0x1D5BA, 0x1D5D3 }, .{ 0x1D5EE, 0x1D607 }, .{ 0x1D622, 0x1D63B },
    .{ 0x1D622, 0x1D63B }, .{ 0x1D656, 0x1D66F }, .{ 0x1D68A, 0x1D6A5 },
    .{ 0x1D68A, 0x1D6A5 }, .{ 0x1D6C2, 0x1D6DA }, .{ 0x1D6DC, 0x1D6E1 },
    .{ 0x1D6DC, 0x1D6E1 }, .{ 0x1D6FC, 0x1D714 }, .{ 0x1D716, 0x1D71B },
    .{ 0x1D716, 0x1D71B }, .{ 0x1D736, 0x1D74E }, .{ 0x1D750, 0x1D755 },
    .{ 0x1D750, 0x1D755 }, .{ 0x1D770, 0x1D788 }, .{ 0x1D78A, 0x1D78F },
    .{ 0x1D78A, 0x1D78F }, .{ 0x1D7AA, 0x1D7C2 }, .{ 0x1D7C4, 0x1D7C9 },
    .{ 0x1D7C4, 0x1D7C9 }, .{ 0x1D7CB, 0x1D7CB }, .{ 0x1DF00, 0x1DF09 },
    .{ 0x1DF00, 0x1DF09 }, .{ 0x1DF0B, 0x1DF1E }, .{ 0x1DF25, 0x1DF2A },
    .{ 0x1DF25, 0x1DF2A }, .{ 0x1E030, 0x1E06D }, .{ 0x1E922, 0x1E943 },
    .{ 0x1E922, 0x1E943 },
};
