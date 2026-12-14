//! The Mandarin unit path of BlueMagpie-TTS V2's text front end, MLX-free: the words of one text with their source
//! spans, the pronunciation candidates of each in the reference's order, the reading the reference chooses, the
//! integer-reading lattice, the forced readings of `control.parse`'s pronunciation spans, and the code-switched
//! English words `frontend_cs.py` adds on the serve path.
//!
//! `renderer-v5/mfa_frontend.py:112-230`: `MandarinFrontend.__init__` (the dictionary, the pronunciation memo, the
//! allowed phone inventory, the G2P rewriter; the bundle pins re-checked at `:127-157`), `normalized` (`:169-177`,
//! per-character NFKC, hanziconv toSimplified, lower case, punctuation/space dropped, the char-to-source map),
//! `generated` (`:180-190`, the G2P rewriter's up to 2 paths, the grapheme and inventory checks) and `prepare`
//! (`:192-230`, one word per tokenizer token with its span, the tokenized-word span check, the punctuation-only
//! tokens, the `\d+` runs as one integer lattice). `renderer-v5/frontend.py:24-164`: `best` (`:37-50`, the corpus
//! reading statistics first, then the dictionary's probability), `syllable_table` (`:52-76`, a vote over single
//! characters), `pinyin_phones` (`:78-113`, "['hang2'] or ['ㄏㄤˊ'] -> MFA phones with the tone on the last nucleus"),
//! `homophone` (`:115-125`), `words` (`:127-136`) and `__call__` (`:138-164`, the overrides and `lm_text`).
//! `renderer-v6/frontend_cs.py:20-68`: the two proxy patterns (`:23-26`) and `__call__`'s Latin pieces and ordering
//! (`:41-67`), which `engine.py:285-306` starts between `frontend_cs.py --serve` and `engine.py:685` calls.
//!
//! What the reference reads from a gated table or a trained model is an argument here. The MFA dictionary, the
//! pronunciation memo, the corpus statistics, the acoustic inventory, the bundle pins, dragonmapper's hanzi->pinyin
//! and zhuyin tables and Python 15.0's NFKC/lower/category tables are the pack `tools/pack_mandarin.py` writes; the
//! pins are re-checked at load as named refusals. hanziconv's traditional->simplified map is `Deps.simplify`, the G2P
//! FST and its rewriter are `Request.g2p`, the segmenter is `Request.segment`, and the English lexicon is
//! `Deps.english`. Every span this module returns is a byte offset into the text.
//!
//! Not here: the Barbet token binding (`frontend.py:159-164`; `timing.py:41`'s per-phone `final` follows from it, one
//! token per word), the integer lattice's arithmetic and number rules (`control.integerReadings` is called), and the
//! English pronunciation itself (`english.py`).

const std = @import("std");

const control = @import("control.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{ Refused, OutOfMemory, BadUtf8, BadFixture, BadArgument };

/// The reference's raise sites and this module's own refusals, one code each.
pub const Code = enum {
    /// `mfa_frontend.py:129`
    pinned_asset,
    /// `mfa_frontend.py:147`
    memo_pin,
    /// `mfa_frontend.py:149`
    memo_assets,
    /// `mfa_frontend.py:149`
    memo_revision,
    /// `mfa_frontend.py:153`
    invalid_memo,
    /// `mfa_frontend.py:203`
    tokenized_word_original_span_mismatch,
    /// `mfa_frontend.py:208`
    dictionary_phone_outside_acoustic_inventory,
    /// `mfa_frontend.py:183`
    g2p_uncovered_graphemes,
    /// `mfa_frontend.py:186`
    g2p_no_pronunciation,
    /// `mfa_frontend.py:189`
    g2p_phone_outside_acoustic_inventory,
    /// `mfa_frontend.py:214`
    original_characters_not_fully_mapped,
    /// `mfa_frontend.py:227`, `frontend.py:154`, `frontend_cs.py:56`
    no_spoken_word_units,
    /// `mfa_frontend.py:64-76` through `control.integerReadings`
    integer_lattice,
    /// `frontend.py:99`
    cannot_read_pronunciation,
    /// `frontend.py:103`
    no_nucleus,
    /// `frontend.py:111`
    pronunciation_outside_inventory,
    /// `dragonmapper.transcriptions._parse_zhuyin_syllable`'s `ValueError`
    invalid_syllable,
    /// `frontend_cs.py:35`
    unreadable_latin_token,
    /// `frontend_cs.py:37` (`PROXY[p]`'s `KeyError`)
    english_phone_outside_proxy,
    /// `frontend_cs.py:26`'s assert
    proxy_phone_outside_inventory,
    /// this module's pack: a header, a length, a hash or an order that does not hold
    pack,
    /// this module's replay: an input the fixture did not record
    unrecorded,
    /// this module's interface: the caller's spans, overrides or segment groups do not hold
    interface,
};

/// The reference's exception text; the caller frees `message` with the allocator it passed to `call`.
pub const Diag = struct {
    code: Code = .pack,
    message: []u8 = &.{},

    pub fn deinit(self: *Diag, a: Allocator) void {
        if (self.message.len != 0) a.free(self.message);
        self.message = &.{};
    }
};

/// `mfa_frontend.py:17`: the MFA asset revision the memo must declare.
pub const MODEL_REVISION = "cfbee14002d514fcf411c16676877a96b7afe6ff";

/// `mfa_frontend.py:23`: the only tokens that may be omitted as lexical units.
const nonlexical_punctuation = [_]u21{
    '.', ',',
    '、',
    '。',
    '!', '?',
    ';', ':',
    '，',
    '！',
    '？',
    '；',
    '：',
    '"', '\'',
    '“',
    '”',
    '‘',
    '’',
    '「',
    '」',
    '『',
    '』',
    '(', ')',
    '（',
    '）',
    '[', ']',
    '【',
    '】',
    '〔',
    '〕',
    '〈',
    '〉',
    '《',
    '》',
    '…',
    '⋯',
    '—',
    '–',
    '-',
};

/// `frontend.py:82`: the tone marks of a phone, and the mark of each tone.
const tone_marks = "˥˦˧˨˩";
const tone_mark = [5][]const u8{ "", "˥", "˧˥", "˨˩˦", "˥˩" };

/// `frontend.py:84`: the zhuyin letters (no tone mark; `zhon.zhuyin.characters`) and the tone marks after them.
const zhuyin_letters = "ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ";
const zhuyin_chars = zhuyin_letters ++ "ˊˇˋ˙";

/// `renderer-v6/english.py:17`: every ARPAbet symbol and its Mandarin proxy (`:22`).
const english_proxy = [_]struct { arpa: []const u8, proxy: []const u8 }{
    .{ .arpa = "P", .proxy = "pʰ" },
    .{ .arpa = "B", .proxy = "p" },
    .{ .arpa = "T", .proxy = "tʰ" },
    .{ .arpa = "D", .proxy = "t" },
    .{ .arpa = "K", .proxy = "kʰ" },
    .{ .arpa = "G", .proxy = "k" },
    .{ .arpa = "CH", .proxy = "tɕʰ" },
    .{ .arpa = "JH", .proxy = "tɕ" },
    .{ .arpa = "F", .proxy = "f" },
    .{ .arpa = "V", .proxy = "f" },
    .{ .arpa = "TH", .proxy = "s" },
    .{ .arpa = "DH", .proxy = "t" },
    .{ .arpa = "S", .proxy = "s" },
    .{ .arpa = "Z", .proxy = "ts" },
    .{ .arpa = "SH", .proxy = "ʂ" },
    .{ .arpa = "ZH", .proxy = "ʐ" },
    .{ .arpa = "HH", .proxy = "x" },
    .{ .arpa = "M", .proxy = "m" },
    .{ .arpa = "N", .proxy = "n" },
    .{ .arpa = "NG", .proxy = "ŋ" },
    .{ .arpa = "L", .proxy = "l" },
    .{ .arpa = "R", .proxy = "ɻ" },
    .{ .arpa = "W", .proxy = "w" },
    .{ .arpa = "Y", .proxy = "j" },
    .{ .arpa = "AA", .proxy = "a" },
    .{ .arpa = "AE", .proxy = "a" },
    .{ .arpa = "AH", .proxy = "ə" },
    .{ .arpa = "AO", .proxy = "o" },
    .{ .arpa = "AW", .proxy = "aw" },
    .{ .arpa = "AY", .proxy = "aj" },
    .{ .arpa = "EH", .proxy = "e" },
    .{ .arpa = "ER", .proxy = "ə" },
    .{ .arpa = "EY", .proxy = "ej" },
    .{ .arpa = "IH", .proxy = "i" },
    .{ .arpa = "IY", .proxy = "i" },
    .{ .arpa = "OW", .proxy = "ow" },
    .{ .arpa = "OY", .proxy = "o" },
    .{ .arpa = "UH", .proxy = "u" },
    .{ .arpa = "UW", .proxy = "u" },
};

/// `english.py:21`: the ARPAbet vowels, the symbols whose proxy takes the tone.
const arpa_vowels = [_][]const u8{ "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW" };

/// `transcriptions.py:23-53`: dragonmapper's numbered<->accented table, one row per base vowel.
const vowel_rows = [_]struct { base: []const u8, accented: [5][]const u8 }{
    .{ .base = "a", .accented = .{ "ā", "á", "ǎ", "à", "a" } },
    .{ .base = "e", .accented = .{ "ē", "é", "ě", "è", "e" } },
    .{ .base = "i", .accented = .{ "ī", "í", "ǐ", "ì", "i" } },
    .{ .base = "o", .accented = .{ "ō", "ó", "ǒ", "ò", "o" } },
    .{ .base = "u", .accented = .{ "ū", "ú", "ǔ", "ù", "u" } },
    .{ .base = "ü", .accented = .{ "ǖ", "ǘ", "ǚ", "ǜ", "ü" } },
};

// ── the shape of the units ──

/// One pronunciation: its phone strings.
pub const Phones = []const []const u8;
/// The pronunciations of a word, in the reference's order.
pub const Prons = []const []const []const u8;

pub const Kind = enum { ordinary, integer, forced, english };

pub const Span = [2]usize;

/// One word unit: what the token stage binds to `span[1] - 1` (`frontend.py:159-164`, not here) and the aligner may
/// choose from (`frontend.py:41-42`, `frontend_cs.py:33`).
pub const Unit = struct {
    /// Byte offsets into the input text.
    span: Span,
    kind: Kind,
    /// Ordinary: the token's text (`normalized_word`); forced: the override's text; English: the Latin word;
    /// integer: none (`frontend.py:131-132`).
    word: ?[]const u8 = null,
    /// Integer only: the digit run (`mfa_frontend.py:199`).
    literal: ?[]const u8 = null,
    phones: Phones,
    /// The candidates in the reference's order; empty when the reference serves none (forced words).
    candidates: []const Phones = &.{},
    /// Integer only: the reading kind of each candidate (`mfa_frontend.py:196`).
    candidate_readings: []const ?[]const u8 = &.{},
    /// The index of the first candidate equal to `phones`, ordinary and integer words only.
    chosen: ?usize = null,
    /// The reference's own count (`frontend.py:136`); the English lexicon reports 1 with two proxy candidates.
    n_candidates: usize,
    lang: ?[]const u8 = null,
    how: ?[]const u8 = null,
};

pub const Result = struct {
    arena: std.heap.ArenaAllocator,
    units: []const Unit,
    /// `frontend.py:157`: the text with each forced reading's character replaced by a homophone (`:150-153`).
    lm_text: []const u8,

    pub fn deinit(self: *Result) void {
        self.arena.deinit();
    }
};

// ── the caller's arguments ──

pub const Token = struct {
    text: []const u8,
    /// The part-of-speech tag the caller's segmenter dropped; the reference never reads it (`mfa_lite/__init__.py:351-398`).
    tag: []const u8 = "",
    /// The caller's byte span in the stretch; when given it must equal the one the reference derives.
    span: ?Span = null,
};

/// One group of tokens per stretch `prepare` is handed (`mfa_frontend.py:194`): the caller splits on the same
/// boundaries (`frontend_cs.py:44-66`) and hands the words over.
pub const Segment = union(enum) {
    record: []const []const Token,
    port: Port,

    pub const Port = struct {
        ctx: *anyopaque,
        tokens: *const fn (ctx: *anyopaque, a: Allocator, stretch: []const u8) Error![]const Token,
    };
};

pub const Override = struct {
    /// Byte offsets into the input text.
    span: Span,
    syllables: []const []const u8,
};

pub const Pron = struct { phones: Phones, how: []const u8 };

/// `english.py:98-113` and `:36-37`; the serve path spells an unknown word (`frontend_cs.py:71-73`).
pub const English = union(enum) {
    port: Port,
    record: Recorded,

    pub const Port = struct {
        ctx: *anyopaque,
        phones: *const fn (ctx: *anyopaque, a: Allocator, word: []const u8) Error!?Pron,
        spell: *const fn (ctx: *anyopaque, a: Allocator, word: []const u8) Error!Phones,
    };

    pub const Recorded = struct {
        phones: []const Answer = &.{},
        spell: []const Spell = &.{},

        pub const Answer = struct { word: []const u8, phones: Phones, how: []const u8 };
        pub const Spell = struct { word: []const u8, phones: Phones };
    };

    fn lookup(self: English, word: []const u8) ?Pron {
        switch (self) {
            .record => |r| for (r.phones) |x| {
                if (std.mem.eql(u8, x.word, word)) return .{ .phones = x.phones, .how = x.how };
            },
            else => {},
        }
        return null;
    }
};

/// The G2P contract. `arena` holds the returned strings, `msg` is the caller's allocator for a refusal message.
/// `words` is `mfa_frontend.py:180-190`'s `generated`; `rewrite` is `frontend.py:90-96`'s fallback on one accented
/// syllable, null when the graphemes do not cover it or it produces nothing.
pub const G2P = union(enum) {
    port: Port,
    record: Recorded,

    pub const Port = struct {
        ctx: *anyopaque,
        words: *const fn (ctx: *anyopaque, arena: Allocator, msg: Allocator, word: []const u8, diag: *Diag) Error!Prons,
        rewrite: *const fn (ctx: *anyopaque, arena: Allocator, msg: Allocator, accented: []const u8, diag: *Diag) Error!?Prons,
    };

    pub const ErrorEntry = struct { word: []const u8, message: []const u8 };

    pub const Recorded = struct {
        words: []const Entry = &.{},
        word_errors: []const ErrorEntry = &.{},
        rewrites: []const Rewrite = &.{},
        rewrite_errors: []const ErrorEntry = &.{},

        pub const Entry = struct { word: []const u8, prons: Prons };
        pub const Rewrite = struct { accented: []const u8, prons: Prons };
    };
};

/// hanziconv's traditional->simplified map, one codepoint each (`charmap.py:20-30`), sorted by the first codepoint.
/// A codepoint the table does not hold maps to itself; the binary search bounds-checks the caller's table.
pub const Simplify = struct {
    pairs: []const [2]u21,

    pub fn to(self: Simplify, cp: u21) u21 {
        var lo: usize = 0;
        var hi: usize = self.pairs.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.pairs[mid][0] < cp) lo = mid + 1 else hi = mid;
        }
        if (lo < self.pairs.len and self.pairs[lo][0] == cp) return self.pairs[lo][1];
        return cp;
    }

    pub fn validate(self: Simplify) Error!void {
        for (self.pairs, 0..) |p, i| {
            if (i != 0 and self.pairs[i - 1][0] >= p[0]) return error.BadArgument;
        }
    }
};

pub const Deps = struct {
    simplify: Simplify,
    english: English = .{ .record = .{} },
};

pub const Request = struct {
    text: []const u8,
    segment: Segment,
    g2p: G2P,
    overrides: []const Override = &.{},
};

// ── refusals ──

fn refuse(a: Allocator, diag: ?*Diag, code: Code, message: []const u8) Error {
    if (diag) |d| {
        d.code = code;
        d.message = a.dupe(u8, message) catch return error.OutOfMemory;
    }
    return error.Refused;
}

fn refuseFmt(a: Allocator, diag: ?*Diag, code: Code, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| {
        d.code = code;
        d.message = std.fmt.allocPrint(a, fmt, args) catch return error.OutOfMemory;
    }
    return error.Refused;
}

const Ctx = struct {
    /// Per-request arena: every string the result or a candidate points at.
    arena: Allocator,
    /// The caller's allocator: `Diag.message`.
    msg: Allocator,
    diag: *Diag,

    fn refuse(self: *Ctx, code: Code, comptime fmt: []const u8, args: anytype) Error {
        return refuseFmt(self.msg, self.diag, code, fmt, args);
    }
};

// ── the pack ──

const magic = "TBMZMAN1";
const version: u16 = 1;

const Table = struct { body: []const u8, source: [32]u8 };

const Reader = struct {
    b: []const u8,
    i: usize = 0,

    fn take(self: *Reader, n: usize) Error![]const u8 {
        if (n > self.b.len -| self.i) return error.Refused;
        const s = self.b[self.i..][0..n];
        self.i += n;
        return s;
    }

    fn u8v(self: *Reader) Error!u8 {
        return (try self.take(1))[0];
    }

    fn u16v(self: *Reader) Error!u16 {
        return std.mem.readInt(u16, (try self.take(2))[0..2], .little);
    }

    fn u32v(self: *Reader) Error!u32 {
        return std.mem.readInt(u32, (try self.take(4))[0..4], .little);
    }

    fn f64v(self: *Reader) Error!f64 {
        return @bitCast(std.mem.readInt(u64, (try self.take(8))[0..8], .little));
    }

    fn str16(self: *Reader) Error![]const u8 {
        return self.take(try self.u16v());
    }

    fn hash(self: *Reader) Error![32]u8 {
        return (try self.take(32))[0..32].*;
    }

    fn done(self: *const Reader) bool {
        return self.i == self.b.len;
    }
};

fn readTable(ctx: *Ctx, dir: []const u8, name: []const u8, kind: u16) Error!Table {
    const path = std.fmt.allocPrint(ctx.arena, "{s}{c}{s}.bin", .{ dir, std.fs.path.sep, name }) catch return error.OutOfMemory;
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch
        return ctx.refuse(.pack, "pack table {s}: cannot open {s}", .{ name, path });
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    const bytes = rs.interface.allocRemaining(ctx.arena, .limited(1 << 28)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => ctx.refuse(.pack, "pack table {s}: cannot read {s}", .{ name, path }),
    };
    if (bytes.len < 80 or !std.mem.eql(u8, bytes[0..8], magic))
        return ctx.refuse(.pack, "pack table {s}: not a {s} table", .{ name, magic });
    if (std.mem.readInt(u16, bytes[8..10], .little) != version)
        return ctx.refuse(.pack, "pack table {s}: version is not {d}", .{ name, version });
    if (std.mem.readInt(u16, bytes[10..12], .little) != kind)
        return ctx.refuse(.pack, "pack table {s}: kind is not {d}", .{ name, kind });
    const body_len = std.mem.readInt(u32, bytes[44..48], .little);
    const body = bytes[80..];
    if (body.len != body_len)
        return ctx.refuse(.pack, "pack table {s}: body is {d} bytes, header says {d}", .{ name, body.len, body_len });
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(body, &want, .{});
    if (!std.mem.eql(u8, &want, bytes[48..80]))
        return ctx.refuse(.pack, "pack table {s}: sha256 does not match its header", .{name});
    return .{ .body = body, .source = bytes[12..44].* };
}

// ── the tables ──

const PronRow = struct {
    phones: Phones,
    /// The dictionary's field 1 (`frontend.py:34-35`); zero for a memo pronunciation.
    prob: f64,
};

const DictEntry = struct { name: []const u8, prons: []const PronRow };

const StatPron = struct { pron: []const u8, count: f64 };
const Stats = struct { name: []const u8, prons: []const StatPron };

const Nfkc = struct { cp: u21, cps: []const u32 };
const Lower = struct { cp: u21, s: []const u8 };
const Range = struct { lo: u21, hi: u21 };
const Pinyin = struct { cp: u21, reading: []const u8 };
const Zhuyin = struct { zh: []const u8, pinyin: []const u8 };

// ── the front end ──

pub const Frontend = struct {
    arena: std.heap.ArenaAllocator,
    kept: usize,
    simplify: Simplify,
    english: English,
    /// Every distinct dictionary phone, interned once; a `Pron` names its phones through the dictionary body's ids.
    pool: Phones,
    /// The dictionary in the reference's first-occurrence order, then the memo words it lacked (`:151-157`).
    entries: []const DictEntry,
    /// Indices into `entries` sorted by `name`, for lookup.
    sorted: []const u32,
    /// Entries `[0, raw)` came from the dictionary file; the probability map is built from those only.
    raw: usize,
    stats: []const Stats,
    stats_index: std.StringHashMapUnmanaged(u32),
    /// `frontend.py:52-76`: a toneless syllable -> toneless MFA phones, the vote's winner.
    syllables: std.StringHashMapUnmanaged(Phones),
    /// `frontend.py:115-125`: a joined phone sequence -> the corpus's most frequent single character.
    homophones: std.StringHashMapUnmanaged(u21),
    inventory: Phones,
    pinyin: []const Pinyin,
    zhuyin: []const Zhuyin,
    nfkc: []const Nfkc,
    lower: []const Lower,
    pz: []const Range,
    space: []const Range,
    nd: []const Range,
    /// `frontend_cs.py:23-26`: ARPAbet index -> proxy phone, one row per tone pattern.
    proxy: [2]Phones,

    pub fn deinit(self: *Frontend) void {
        self.arena.deinit();
    }

    /// The bytes this front end keeps: its pack bodies, the index arrays it builds over them, and the lookup maps.
    pub fn bytes(self: *const Frontend) usize {
        return self.kept;
    }

    /// A word exact match (`mfa_frontend.py:206`).
    fn find(self: *const Frontend, name: []const u8) ?u32 {
        var lo: usize = 0;
        var hi: usize = self.sorted.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const e = &self.entries[self.sorted[mid]];
            switch (std.mem.order(u8, e.name, name)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return self.sorted[mid],
            }
        }
        return null;
    }

    fn inInventory(self: *const Frontend, phone: []const u8) bool {
        var lo: usize = 0;
        var hi: usize = self.inventory.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, self.inventory[mid], phone)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return true,
            }
        }
        return false;
    }

    fn nfkcRow(self: *const Frontend, cp: u21) ?[]const u32 {
        var lo: usize = 0;
        var hi: usize = self.nfkc.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.nfkc[mid].cp < cp) lo = mid + 1 else hi = mid;
        }
        if (lo < self.nfkc.len and self.nfkc[lo].cp == cp) return self.nfkc[lo].cps;
        return null;
    }

    fn lowerRow(self: *const Frontend, cp: u21) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.lower.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.lower[mid].cp < cp) lo = mid + 1 else hi = mid;
        }
        if (lo < self.lower.len and self.lower[lo].cp == cp) return self.lower[lo].s;
        return null;
    }

    fn inRanges(rs: []const Range, cp: u21) bool {
        var lo: usize = 0;
        var hi: usize = rs.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const r = rs[mid];
            if (cp < r.lo) hi = mid else if (cp > r.hi) lo = mid + 1 else return true;
        }
        return false;
    }

    /// `unicodedata.category(c)[0] in "PZ"` of `mfa_frontend.py:173`.
    fn isPunctOrSep(self: *const Frontend, cp: u21) bool {
        return inRanges(self.pz, cp);
    }

    /// `c.isspace()` of `mfa_frontend.py:173`.
    fn isSpace(self: *const Frontend, cp: u21) bool {
        return inRanges(self.space, cp);
    }

    /// The value of an Nd codepoint, the digits `re`'s `\d` and Python's `int()` accept.
    fn decimal(self: *const Frontend, cp: u21) ?u8 {
        var lo: usize = 0;
        var hi: usize = self.nd.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const r = self.nd[mid];
            if (cp < r.lo) hi = mid else if (cp > r.hi) lo = mid + 1 else return @intCast(cp - r.lo);
        }
        return null;
    }

    fn pinyinRow(self: *const Frontend, cp: u21) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.pinyin.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.pinyin[mid].cp < cp) lo = mid + 1 else hi = mid;
        }
        if (lo < self.pinyin.len and self.pinyin[lo].cp == cp) return self.pinyin[lo].reading;
        return null;
    }

    fn zhuyinRow(self: *const Frontend, zh: []const u8) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.zhuyin.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, self.zhuyin[mid].zh, zh)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return self.zhuyin[mid].pinyin,
            }
        }
        return null;
    }

    fn statsFor(self: *const Frontend, name: []const u8) ?[]const StatPron {
        const i = self.stats_index.get(name) orelse return null;
        return self.stats[i].prons;
    }

    /// `mfa_frontend.py:172`'s `hanzi.toSimplified` on a whole word.
    fn simplifyWord(self: *const Frontend, a: Allocator, word: []const u8) Error![]const u8 {
        var out = std.ArrayList(u8).empty;
        var it = (std.unicode.Utf8View.init(word) catch return error.BadUtf8).iterator();
        while (it.nextCodepointSlice()) |slice| {
            const cp = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
            const s = self.simplify.to(cp);
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(s, &buf) catch return error.BadUtf8;
            out.appendSlice(a, buf[0..n]) catch return error.OutOfMemory;
        }
        return out.toOwnedSlice(a) catch error.OutOfMemory;
    }
};

// ── load ──

pub fn load(a: Allocator, dir: []const u8, deps: Deps, diag: ?*Diag) Error!Frontend {
    var local: Diag = .{};
    const d = diag orelse &local;
    d.* = .{};
    defer if (diag == null) local.deinit(a);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    var ctx = Ctx{ .arena = arena.allocator(), .msg = a, .diag = d };
    try deps.simplify.validate();

    var body_bytes: usize = 0;
    const pins_t = try readTable(&ctx, dir, "pins", 5);
    body_bytes += pins_t.body.len;
    var pr = Reader{ .b = pins_t.body };
    const memo_pin = pr.hash() catch return ctx.refuse(.pack, "pack table pins: truncated", .{});
    const n_pins = pr.u32v() catch return ctx.refuse(.pack, "pack table pins: truncated", .{});
    const pin_paths = ctx.arena.alloc([]const u8, n_pins) catch return error.OutOfMemory;
    const pin_hash = ctx.arena.alloc([32]u8, n_pins) catch return error.OutOfMemory;
    for (0..n_pins) |i| {
        pin_paths[i] = pr.str16() catch return ctx.refuse(.pack, "pack table pins: truncated asset pin {d}", .{i});
        pin_hash[i] = pr.hash() catch return ctx.refuse(.pack, "pack table pins: truncated asset pin {d}", .{i});
    }
    if (!pr.done()) return ctx.refuse(.pack, "pack table pins: {d} trailing bytes", .{pr.b.len - pr.i});

    const memo_t = try readTable(&ctx, dir, "memo", 2);
    body_bytes += memo_t.body.len;
    var mr = Reader{ .b = memo_t.body };
    const revision = mr.str16() catch return ctx.refuse(.pack, "pack table memo: truncated revision", .{});
    if (!std.mem.eql(u8, revision, MODEL_REVISION)) return ctx.refuse(.memo_revision, "Pronunciation memo does not come from the same original MFA assets", .{});
    const n_assets = mr.u32v() catch return ctx.refuse(.pack, "pack table memo: truncated asset list", .{});
    const memo_paths = ctx.arena.alloc([]const u8, n_assets) catch return error.OutOfMemory;
    const memo_hash = ctx.arena.alloc([32]u8, n_assets) catch return error.OutOfMemory;
    for (0..n_assets) |i| {
        memo_paths[i] = mr.str16() catch return ctx.refuse(.pack, "pack table memo: truncated asset {d}", .{i});
        memo_hash[i] = mr.hash() catch return ctx.refuse(.pack, "pack table memo: truncated asset {d}", .{i});
    }
    if (!sameAssets(memo_paths, memo_hash, pin_paths, pin_hash)) return ctx.refuse(.memo_assets, "Pronunciation memo does not come from the same original MFA assets", .{});
    if (!std.mem.eql(u8, &memo_t.source, &memo_pin)) return ctx.refuse(.memo_pin, "Pinned pronunciation memo changed", .{});
    const n_memo = mr.u32v() catch return ctx.refuse(.pack, "pack table memo: truncated word count", .{});
    var memo_words = std.ArrayList(struct { name: []const u8, prons: [][]const []const u8 }).empty;
    for (0..n_memo) |_| {
        const name = mr.str16() catch return ctx.refuse(.pack, "pack table memo: truncated word", .{});
        const n = mr.u16v() catch return ctx.refuse(.pack, "pack table memo: truncated pronunciation count", .{});
        if (n == 0) return ctx.refuse(.invalid_memo, "Invalid memoized pronunciation", .{});
        const prons = ctx.arena.alloc([]const []const u8, n) catch return error.OutOfMemory;
        for (prons, 0..) |*pron, j| {
            const len = mr.u16v() catch return ctx.refuse(.pack, "pack table memo: truncated pronunciation", .{});
            if (len == 0) return ctx.refuse(.invalid_memo, "Invalid memoized pronunciation", .{});
            const phones = ctx.arena.alloc([]const u8, len) catch return error.OutOfMemory;
            for (phones) |*ph| ph.* = mr.str16() catch return ctx.refuse(.pack, "pack table memo: truncated phone", .{});
            pron.* = phones;
            _ = j;
        }
        memo_words.append(ctx.arena, .{ .name = name, .prons = prons }) catch return error.OutOfMemory;
    }
    if (!mr.done()) return ctx.refuse(.pack, "pack table memo: {d} trailing bytes", .{mr.b.len - mr.i});

    const inventory_t = try readTable(&ctx, dir, "inventory", 4);
    body_bytes += inventory_t.body.len;
    if (pinIndex(pin_paths, "acoustic/meta.json")) |k| {
        if (!std.mem.eql(u8, &inventory_t.source, &pin_hash[k])) return ctx.refuse(.pinned_asset, "Pinned MFA asset changed: acoustic/meta.json", .{});
    }
    var ir = Reader{ .b = inventory_t.body };
    const n_inv = ir.u32v() catch return ctx.refuse(.pack, "pack table inventory: truncated count", .{});
    const inventory = ctx.arena.alloc([]const u8, n_inv) catch return error.OutOfMemory;
    for (inventory, 0..) |*p, i| {
        p.* = ir.str16() catch return ctx.refuse(.pack, "pack table inventory: truncated phone", .{});
        if (i != 0 and std.mem.order(u8, inventory[i - 1], p.*) != .lt)
            return ctx.refuse(.pack, "pack table inventory: not strictly sorted", .{});
    }
    if (!ir.done()) return ctx.refuse(.pack, "pack table inventory: {d} trailing bytes", .{ir.b.len - ir.i});

    const dict_t = try readTable(&ctx, dir, "dictionary", 1);
    body_bytes += dict_t.body.len;
    if (pinIndex(pin_paths, "dictionary/mandarin_taiwan_mfa.dict")) |k| {
        if (!std.mem.eql(u8, &dict_t.source, &pin_hash[k])) return ctx.refuse(.pinned_asset, "Pinned MFA asset changed: dictionary/mandarin_taiwan_mfa.dict", .{});
    }
    var dr = Reader{ .b = dict_t.body };
    const n_words = dr.u32v() catch return ctx.refuse(.pack, "pack table dictionary: truncated word count", .{});
    const n_phones = dr.u32v() catch return ctx.refuse(.pack, "pack table dictionary: truncated phone count", .{});
    if (n_phones > std.math.maxInt(u16)) return ctx.refuse(.pack, "pack table dictionary: more than 65535 phones", .{});
    const pool = ctx.arena.alloc([]const u8, n_phones) catch return error.OutOfMemory;
    for (pool) |*p| p.* = dr.str16() catch return ctx.refuse(.pack, "pack table dictionary: truncated phone pool", .{});
    const entries = ctx.arena.alloc(DictEntry, n_words) catch return error.OutOfMemory;
    var n_prons: usize = 0;
    for (entries) |*e| {
        const name = dr.str16() catch return ctx.refuse(.pack, "pack table dictionary: truncated word", .{});
        const np = dr.u16v() catch return ctx.refuse(.pack, "pack table dictionary: truncated pronunciation count", .{});
        if (np == 0) return ctx.refuse(.pack, "pack table dictionary: no pronunciation for {s}", .{name});
        const prons = ctx.arena.alloc(PronRow, np) catch return error.OutOfMemory;
        for (prons) |*p| {
            const ids = dr.take(@as(usize, try dr.u16v()) * 2) catch return ctx.refuse(.pack, "pack table dictionary: truncated phone ids", .{});
            if (ids.len == 0) return ctx.refuse(.pack, "pack table dictionary: empty pronunciation for {s}", .{name});
            const phones = ctx.arena.alloc([]const u8, ids.len / 2) catch return error.OutOfMemory;
            for (phones, 0..) |*ph, j| {
                const id = std.mem.readInt(u16, ids[2 * j ..][0..2], .little);
                if (id >= pool.len) return ctx.refuse(.pack, "pack table dictionary: phone id out of range", .{});
                ph.* = pool[id];
            }
            p.* = .{ .phones = phones, .prob = dr.f64v() catch return ctx.refuse(.pack, "pack table dictionary: truncated probability", .{}) };
        }
        n_prons += np;
        e.* = .{ .name = name, .prons = prons };
    }
    const n_sorted = dr.u32v() catch return ctx.refuse(.pack, "pack table dictionary: truncated sorted ids", .{});
    if (n_sorted != n_words) return ctx.refuse(.pack, "pack table dictionary: sorted ids {d}, words {d}", .{ n_sorted, n_words });
    const sorted = ctx.arena.alloc(u32, n_sorted) catch return error.OutOfMemory;
    for (sorted) |*s| {
        s.* = dr.u32v() catch return ctx.refuse(.pack, "pack table dictionary: truncated sorted ids", .{});
        if (s.* >= n_words) return ctx.refuse(.pack, "pack table dictionary: sorted id out of range", .{});
    }
    if (!dr.done()) return ctx.refuse(.pack, "pack table dictionary: {d} trailing bytes", .{dr.b.len - dr.i});
    for (sorted, 0..) |s, i| {
        if (i != 0 and std.mem.order(u8, entries[sorted[i - 1]].name, entries[s].name) != .lt)
            return ctx.refuse(.pack, "pack table dictionary: sorted ids are not strictly sorted", .{});
    }

    const raw = entries.len;
    // The memo's words the dictionary lacked become entries of their own (`mfa_frontend.py:151-157`), their phone
    // strings checked against the same inventory.
    var more = std.ArrayList(DictEntry).empty;
    for (memo_words.items) |mw| {
        if (findIn(entries, sorted, mw.name) != null) continue;
        for (mw.prons) |p| for (p) |ph| {
            if (!hasPhone(inventory, ph)) return ctx.refuse(.invalid_memo, "Invalid memoized pronunciation", .{});
        };
        const prons = ctx.arena.alloc(PronRow, mw.prons.len) catch return error.OutOfMemory;
        for (prons, mw.prons) |*p, phones| p.* = .{ .phones = phones, .prob = 0 };
        more.append(ctx.arena, .{ .name = mw.name, .prons = prons }) catch return error.OutOfMemory;
    }
    const all = ctx.arena.alloc(DictEntry, raw + more.items.len) catch return error.OutOfMemory;
    @memcpy(all[0..raw], entries);
    @memcpy(all[raw..], more.items);
    const sorted_all = ctx.arena.alloc(u32, all.len) catch return error.OutOfMemory;
    @memcpy(sorted_all[0..raw], sorted);
    for (more.items, 0..) |_, j| insertSorted(all, sorted_all[0 .. raw + j + 1], @intCast(raw + j));

    const stats_t = try readTable(&ctx, dir, "stats", 3);
    body_bytes += stats_t.body.len;
    var sr = Reader{ .b = stats_t.body };
    const n_stats = sr.u32v() catch return ctx.refuse(.pack, "pack table stats: truncated count", .{});
    const stats = ctx.arena.alloc(Stats, n_stats) catch return error.OutOfMemory;
    var stats_index = std.StringHashMapUnmanaged(u32).empty;
    for (stats, 0..) |*s, i| {
        const name = sr.str16() catch return ctx.refuse(.pack, "pack table stats: truncated word", .{});
        const n = sr.u16v() catch return ctx.refuse(.pack, "pack table stats: truncated count", .{});
        const prons = ctx.arena.alloc(StatPron, n) catch return error.OutOfMemory;
        for (prons) |*p| {
            p.* = .{
                .pron = sr.str16() catch return ctx.refuse(.pack, "pack table stats: truncated pronunciation", .{}),
                .count = sr.f64v() catch return ctx.refuse(.pack, "pack table stats: truncated count", .{}),
            };
        }
        s.* = .{ .name = name, .prons = prons };
        const gop = stats_index.getOrPut(ctx.arena, name) catch return error.OutOfMemory;
        if (gop.found_existing) return ctx.refuse(.pack, "pack table stats: duplicated word {s}", .{name});
        gop.value_ptr.* = @intCast(i);
    }
    if (!sr.done()) return ctx.refuse(.pack, "pack table stats: {d} trailing bytes", .{sr.b.len - sr.i});

    const pinyin_t = try readTable(&ctx, dir, "pinyin", 6);
    body_bytes += pinyin_t.body.len;
    var pyr = Reader{ .b = pinyin_t.body };
    const n_py = pyr.u32v() catch return ctx.refuse(.pack, "pack table pinyin: truncated count", .{});
    const pinyin = ctx.arena.alloc(Pinyin, n_py) catch return error.OutOfMemory;
    for (pinyin, 0..) |*row, i| {
        const cp = pyr.u32v() catch return ctx.refuse(.pack, "pack table pinyin: truncated codepoint", .{});
        if (cp > std.math.maxInt(u21)) return ctx.refuse(.pack, "pack table pinyin: codepoint out of range", .{});
        row.* = .{ .cp = @intCast(cp), .reading = pyr.str16() catch return ctx.refuse(.pack, "pack table pinyin: truncated reading", .{}) };
        if (i != 0 and pinyin[i - 1].cp >= row.cp) return ctx.refuse(.pack, "pack table pinyin: not strictly sorted", .{});
    }
    if (!pyr.done()) return ctx.refuse(.pack, "pack table pinyin: {d} trailing bytes", .{pyr.b.len - pyr.i});

    const zhuyin_t = try readTable(&ctx, dir, "zhuyin", 7);
    body_bytes += zhuyin_t.body.len;
    var zr = Reader{ .b = zhuyin_t.body };
    const n_zh = zr.u32v() catch return ctx.refuse(.pack, "pack table zhuyin: truncated count", .{});
    const zhuyin = ctx.arena.alloc(Zhuyin, n_zh) catch return error.OutOfMemory;
    for (zhuyin, 0..) |*row, i| {
        row.* = .{
            .zh = zr.str16() catch return ctx.refuse(.pack, "pack table zhuyin: truncated syllable", .{}),
            .pinyin = zr.str16() catch return ctx.refuse(.pack, "pack table zhuyin: truncated pinyin", .{}),
        };
        if (i != 0 and std.mem.order(u8, zhuyin[i - 1].zh, row.zh) != .lt)
            return ctx.refuse(.pack, "pack table zhuyin: not strictly sorted", .{});
    }
    if (!zr.done()) return ctx.refuse(.pack, "pack table zhuyin: {d} trailing bytes", .{zr.b.len - zr.i});

    const uni_t = try readTable(&ctx, dir, "unicode", 8);
    body_bytes += uni_t.body.len;
    var ur = Reader{ .b = uni_t.body };
    const n_nfkc = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated count", .{});
    const nfkc = ctx.arena.alloc(Nfkc, n_nfkc) catch return error.OutOfMemory;
    for (nfkc, 0..) |*row, i| {
        const cp = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated codepoint", .{});
        if (cp > std.math.maxInt(u21)) return ctx.refuse(.pack, "pack table unicode: codepoint out of range", .{});
        const len = ur.u8v() catch return ctx.refuse(.pack, "pack table unicode: truncated length", .{});
        const cps = ctx.arena.alloc(u32, len) catch return error.OutOfMemory;
        for (cps) |*c| {
            c.* = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated NFKC codepoint", .{});
            if (c.* > std.math.maxInt(u21)) return ctx.refuse(.pack, "pack table unicode: NFKC codepoint out of range", .{});
        }
        row.* = .{ .cp = @intCast(cp), .cps = cps };
        if (i != 0 and nfkc[i - 1].cp >= row.cp) return ctx.refuse(.pack, "pack table unicode: NFKC rows are not strictly sorted", .{});
    }
    const n_lower = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated count", .{});
    const lower = ctx.arena.alloc(Lower, n_lower) catch return error.OutOfMemory;
    for (lower, 0..) |*row, i| {
        const cp = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated codepoint", .{});
        if (cp > std.math.maxInt(u21)) return ctx.refuse(.pack, "pack table unicode: codepoint out of range", .{});
        const low_len = ur.u8v() catch return ctx.refuse(.pack, "pack table unicode: truncated length", .{});
        row.* = .{ .cp = @intCast(cp), .s = ur.take(low_len) catch return ctx.refuse(.pack, "pack table unicode: truncated lower row", .{}) };
        if (i != 0 and lower[i - 1].cp >= row.cp) return ctx.refuse(.pack, "pack table unicode: lower rows are not strictly sorted", .{});
    }
    var ranges: [3][]const Range = undefined;
    for (&ranges) |*rs| {
        const n = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated ranges", .{});
        const list = ctx.arena.alloc(Range, n) catch return error.OutOfMemory;
        for (list, 0..) |*r, i| {
            const lo = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated range", .{});
            const hi = ur.u32v() catch return ctx.refuse(.pack, "pack table unicode: truncated range", .{});
            if (lo > hi or hi > std.math.maxInt(u21)) return ctx.refuse(.pack, "pack table unicode: bad range", .{});
            r.* = .{ .lo = @intCast(lo), .hi = @intCast(hi) };
            if (i != 0 and list[i - 1].hi >= r.lo) return ctx.refuse(.pack, "pack table unicode: ranges are not strictly sorted", .{});
        }
        rs.* = list;
    }
    if (!ur.done()) return ctx.refuse(.pack, "pack table unicode: {d} trailing bytes", .{ur.b.len - ur.i});

    var fe = Frontend{
        .arena = undefined,
        .kept = 0,
        .simplify = deps.simplify,
        .english = deps.english,
        .pool = pool,
        .entries = all,
        .sorted = sorted_all,
        .raw = raw,
        .stats = stats,
        .stats_index = stats_index,
        .syllables = .empty,
        .homophones = .empty,
        .inventory = inventory,
        .pinyin = pinyin,
        .zhuyin = zhuyin,
        .nfkc = nfkc,
        .lower = lower,
        .pz = ranges[0],
        .space = ranges[1],
        .nd = ranges[2],
        .proxy = .{ &.{}, &.{} },
    };
    try buildProxy(&ctx, &fe);
    try buildSyllables(&ctx, &fe);
    try buildHomophones(&ctx, &fe);
    fe.arena = arena;
    fe.kept = body_bytes + keptBytes(&fe, n_prons);
    return fe;
}

fn keptBytes(fe: *const Frontend, n_prons: usize) usize {
    var n: usize = fe.entries.len * @sizeOf(DictEntry) + n_prons * @sizeOf(PronRow) + fe.sorted.len * @sizeOf(u32);
    n += fe.stats.len * @sizeOf(Stats);
    for (fe.stats) |s| n += s.prons.len * @sizeOf(StatPron);
    n += fe.pinyin.len * @sizeOf(Pinyin) + fe.zhuyin.len * @sizeOf(Zhuyin);
    n += fe.nfkc.len * @sizeOf(Nfkc) + fe.lower.len * @sizeOf(Lower);
    n += (fe.pz.len + fe.space.len + fe.nd.len) * @sizeOf(Range);
    // A map slot: the key, the value and one metadata byte; the key and value strings live in the bodies counted above.
    n += fe.stats_index.capacity() * (@sizeOf([]const u8) + @sizeOf(u32) + 1);
    n += fe.syllables.capacity() * (@sizeOf([]const u8) * 2 + 1);
    n += fe.homophones.capacity() * (@sizeOf([]const u8) + @sizeOf(u21) + 1);
    var si = fe.syllables.iterator();
    while (si.next()) |e| n += e.value_ptr.*.len * @sizeOf([]const u8);
    return n;
}

fn hasPhone(inventory: []const []const u8, p: []const u8) bool {
    var lo: usize = 0;
    var hi: usize = inventory.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (std.mem.order(u8, inventory[mid], p)) {
            .lt => lo = mid + 1,
            .gt => hi = mid,
            .eq => return true,
        }
    }
    return false;
}

fn findIn(entries: []const DictEntry, sorted: []const u32, name: []const u8) ?u32 {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (std.mem.order(u8, entries[sorted[mid]].name, name)) {
            .lt => lo = mid + 1,
            .gt => hi = mid,
            .eq => return sorted[mid],
        }
    }
    return null;
}

/// Insert `id` into the sorted prefix `sorted` (byte order of the names), which has one free tail slot each call.
fn insertSorted(entries: []const DictEntry, sorted: []u32, id: u32) void {
    const filled = sorted.len - 1;
    var pos: usize = 0;
    while (pos < filled and std.mem.order(u8, entries[sorted[pos]].name, entries[id].name) == .lt) pos += 1;
    var j = filled;
    while (j > pos) : (j -= 1) sorted[j] = sorted[j - 1];
    sorted[pos] = id;
}

fn sameAssets(ap: []const []const u8, ah: []const [32]u8, bp: []const []const u8, bh: []const [32]u8) bool {
    if (ap.len != bp.len) return false;
    for (ap, ah) |p, h| {
        const k = pinIndex(bp, p) orelse return false;
        if (!std.mem.eql(u8, &h, &bh[k])) return false;
    }
    return true;
}

fn pinIndex(paths: []const []const u8, want: []const u8) ?usize {
    for (paths, 0..) |p, i| if (std.mem.eql(u8, p, want)) return i;
    return null;
}

// ── the tables the front end votes and rewrites with ──

/// `frontend_cs.py:23-26`: the Mandarin PROXY table, each vowel under the tone pattern the inventory carries.
fn buildProxy(ctx: *Ctx, fe: *Frontend) Error!void {
    for (&fe.proxy, 0..) |*row, t| {
        const tone = if (t == 0) "˥" else "˥˩";
        const list = ctx.arena.alloc([]const u8, english_proxy.len) catch return error.OutOfMemory;
        for (english_proxy, 0..) |e, i| {
            if (!isArpaVowel(e.arpa)) {
                list[i] = e.proxy;
                continue;
            }
            var got: ?[]const u8 = null;
            if (inPair(fe, e.proxy, tone)) got = try pair(ctx, e.proxy, tone) else if (inPair(fe, e.proxy, "˥")) got = try pair(ctx, e.proxy, "˥") else if (inPair(fe, e.proxy, "˥˩")) got = try pair(ctx, e.proxy, "˥˩");
            if (got == null) return ctx.refuse(.proxy_phone_outside_inventory, "proxy phone {s}{s} is outside the acoustic inventory", .{ e.proxy, tone });
            list[i] = got.?;
        }
        for (list) |p| if (!fe.inInventory(p)) return ctx.refuse(.proxy_phone_outside_inventory, "proxy phone {s} is outside the acoustic inventory", .{p});
        row.* = list;
    }
}

fn isArpaVowel(s: []const u8) bool {
    for (arpa_vowels) |v| if (std.mem.eql(u8, v, s)) return true;
    return false;
}

fn pair(ctx: *Ctx, p: []const u8, tone: []const u8) Error![]const u8 {
    return std.fmt.allocPrint(ctx.arena, "{s}{s}", .{ p, tone }) catch error.OutOfMemory;
}

/// Whether `p ++ tone` is a phone of the inventory.
fn inPair(fe: *const Frontend, p: []const u8, tone: []const u8) bool {
    var buf: [96]u8 = undefined;
    if (p.len + tone.len > buf.len) return false;
    @memcpy(buf[0..p.len], p);
    @memcpy(buf[p.len..][0..tone.len], tone);
    return fe.inInventory(buf[0 .. p.len + tone.len]);
}

/// `frontend.py:52-76`: one vote per single character — its most frequent corpus pronunciation, or each of its
/// dictionary pronunciations at `1/len` — for the toneless reading.
fn buildSyllables(ctx: *Ctx, fe: *Frontend) Error!void {
    var votes = std.StringHashMapUnmanaged(std.ArrayList(Counter)).empty;
    var seen = std.StringHashMapUnmanaged(void).empty;

    for (fe.stats) |s| {
        if (cpCount(s.name) != 1) continue;
        var total: f64 = 0;
        for (s.prons) |p| total += p.count;
        if (total < 5) continue;
        const read = (try readingOf(ctx, fe, cpFirst(s.name))) orelse continue;
        var best: ?[]const u8 = null;
        var best_n: f64 = -1;
        for (s.prons) |p| if (p.count > best_n) {
            best_n = p.count;
            best = p.pron;
        };
        if (best) |pron| try vote(ctx, fe, &votes, read, pron, 1.0);
        const simp = try cpString(ctx.arena, fe.simplify.to(cpFirst(s.name)));
        seen.put(ctx.arena, simp, {}) catch return error.OutOfMemory;
    }
    for (fe.entries) |e| {
        if (cpCount(e.name) != 1) continue;
        if (seen.contains(e.name)) continue;
        const read = (try readingOf(ctx, fe, cpFirst(e.name))) orelse continue;
        for (e.prons) |p| {
            const pron = try joinPhones(ctx, p.phones);
            try vote(ctx, fe, &votes, read, pron, 1.0 / @as(f64, @floatFromInt(e.prons.len)));
        }
    }
    var it = votes.iterator();
    while (it.next()) |kv| {
        const counters = kv.value_ptr.items;
        if (counters.len == 0) continue;
        var best = counters[0];
        for (counters[1..]) |c| if (c.count > best.count) {
            best = c;
        };
        const phones = try splitKey(ctx, best.key);
        fe.syllables.put(ctx.arena, kv.key_ptr.*, phones) catch return error.OutOfMemory;
    }
}

const Counter = struct { key: []const u8, count: f64 };

fn vote(ctx: *Ctx, fe: *Frontend, votes: *std.StringHashMapUnmanaged(std.ArrayList(Counter)), read: []const u8, pron: []const u8, weight: f64) Error!void {
    const key = try stripPron(ctx, fe, &.{pron});
    const gop = votes.getOrPut(ctx.arena, read) catch return error.OutOfMemory;
    if (!gop.found_existing) gop.value_ptr.* = .empty;
    for (gop.value_ptr.items) |*c| {
        if (std.mem.eql(u8, c.key, key)) {
            c.count += weight;
            return;
        }
    }
    gop.value_ptr.append(ctx.arena, .{ .key = key, .count = weight }) catch return error.OutOfMemory;
}

fn splitKey(ctx: *Ctx, key: []const u8) Error!Phones {
    var list = std.ArrayList([]const u8).empty;
    var it = std.mem.splitScalar(u8, key, ' ');
    while (it.next()) |p| list.append(ctx.arena, p) catch return error.OutOfMemory;
    return list.toOwnedSlice(ctx.arena) catch error.OutOfMemory;
}

/// `frontend.py:52`'s `strip` on a pronunciation: its phones without tone marks, space-joined.
fn stripPron(ctx: *Ctx, fe: *const Frontend, phones: Phones) Error![]const u8 {
    var out = std.ArrayList(u8).empty;
    for (phones, 0..) |p, i| {
        if (i != 0) out.append(ctx.arena, ' ') catch return error.OutOfMemory;
        out.appendSlice(ctx.arena, try stripPhone(ctx, fe, p)) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(ctx.arena) catch error.OutOfMemory;
}

fn stripPhone(ctx: *Ctx, fe: *const Frontend, p: []const u8) Error![]const u8 {
    _ = fe;
    var dirty = false;
    var it = (std.unicode.Utf8View.init(p) catch return error.BadUtf8).iterator();
    while (it.nextCodepoint()) |cp| if (inToneMark(cp)) {
        dirty = true;
    };
    if (!dirty) return p;
    var out = std.ArrayList(u8).empty;
    var it2 = (std.unicode.Utf8View.init(p) catch return error.BadUtf8).iterator();
    while (it2.nextCodepointSlice()) |slice| {
        const cp = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
        if (inToneMark(cp)) continue;
        out.appendSlice(ctx.arena, slice) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(ctx.arena) catch error.OutOfMemory;
}

fn inToneMark(cp: u21) bool {
    var it = (std.unicode.Utf8View.initUnchecked(tone_marks)).iterator();
    while (it.nextCodepoint()) |c| if (c == cp) return true;
    return false;
}

fn joinPhones(ctx: *Ctx, phones: Phones) Error![]const u8 {
    var out = std.ArrayList(u8).empty;
    for (phones, 0..) |p, i| {
        if (i != 0) out.append(ctx.arena, ' ') catch return error.OutOfMemory;
        out.appendSlice(ctx.arena, p) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(ctx.arena) catch error.OutOfMemory;
}

/// `frontend.py:115-125`: the corpus's most frequent single character whose usual pronunciation is exactly `phones`
/// (count >= 20).
fn buildHomophones(ctx: *Ctx, fe: *Frontend) Error!void {
    const Best = struct { word: []const u8, count: f64 };
    var best = std.StringHashMapUnmanaged(Best).empty;
    for (fe.stats) |s| {
        if (cpCount(s.name) != 1) continue;
        const cp = cpFirst(s.name);
        if (cp < 0x4E00 or cp > 0x9FFF) continue;
        var top: ?[]const u8 = null;
        var top_n: f64 = -1;
        var total: f64 = 0;
        for (s.prons) |p| {
            total += p.count;
            if (p.count > top_n) {
                top_n = p.count;
                top = p.pron;
            }
        }
        const pron = top orelse continue;
        const cur = best.get(pron);
        if (cur == null or total > cur.?.count) {
            best.put(ctx.arena, pron, .{ .word = s.name, .count = total }) catch return error.OutOfMemory;
        }
    }
    var it = best.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.count < 20) continue;
        fe.homophones.put(ctx.arena, kv.key_ptr.*, cpFirst(kv.value_ptr.word)) catch return error.OutOfMemory;
    }
}

/// `frontend.py:59-64`: the toneless reading of one character, through dragonmapper's accented table.
fn readingOf(ctx: *Ctx, fe: *const Frontend, cp: u21) Error!?[]const u8 {
    const acc = fe.pinyinRow(cp) orelse return null;
    const num = (try accentedToNumbered(ctx.arena, acc)) orelse return null;
    if (!pinyinSyllable(num)) return null;
    return rstripDigits(num);
}

/// `re.fullmatch(r'[a-zü]+[1-5]?', s)`.
fn pinyinSyllable(s: []const u8) bool {
    var it = (std.unicode.Utf8View.init(s) catch return false).iterator();
    var n: usize = 0;
    var digit_seen = false;
    while (it.nextCodepoint()) |cp| {
        if (digit_seen) return false;
        if ((cp >= 'a' and cp <= 'z') or cp == 0x00FC) {
            n += 1;
        } else if (cp >= '1' and cp <= '5') {
            digit_seen = true;
        } else return false;
    }
    return n > 0;
}

fn rstripDigits(s: []const u8) []const u8 {
    var end = s.len;
    while (end != 0) {
        const c = s[end - 1];
        if (c < '0' or c > '5') break;
        end -= 1;
    }
    return s[0..end];
}

fn rstrip012345(s: []const u8) []const u8 {
    var end = s.len;
    while (end != 0) {
        const c = s[end - 1];
        if (c < '0' or c > '5') break;
        end -= 1;
    }
    return s[0..end];
}

/// `transcriptions.py:233-241` through `_parse_accented_syllable` (`:119-138`) on one lower-case syllable: the
/// numbered form, its tone digit appended. String-level `_convert` segmentation differs only for inputs that are not
/// syllables (the module only hands it one), so this is the syllable-level table.
pub fn accentedToNumbered(a: Allocator, acc: []const u8) Error!?[]const u8 {
    if (acc.len == 0) return null;
    var it = (std.unicode.Utf8View.init(acc) catch return error.BadUtf8).iterator();
    const first = it.nextCodepoint() orelse return null;
    if (first == 0x00B7) {
        const st = nextAt(acc, 0);
        return std.fmt.allocPrint(a, "{s}5", .{acc[st..]}) catch error.OutOfMemory;
    }
    // dragonmapper's `_accented_vowel_to_numbered` (`transcriptions.py:172-196`): an accented vowel carries the
    // tone; a plain vowel is not a tone-5 answer, or the first plain vowel of `qiú` would end the scan before its
    // `ú`. With no accented vowel the syllable is neutral (tone 5).
    var scan = (std.unicode.Utf8View.init(acc) catch return error.BadUtf8).iterator();
    while (scan.nextCodepointSlice()) |slice| {
        const cp = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
        for (vowel_rows) |row| {
            for (row.accented[0..4], 0..) |ac, k| {
                if (!cpEq(ac, cp)) continue;
                const num = try replaceAll(a, acc, ac, row.base);
                return std.fmt.allocPrint(a, "{s}{d}", .{ num, k + 1 }) catch error.OutOfMemory;
            }
        }
    }
    return std.fmt.allocPrint(a, "{s}5", .{acc}) catch error.OutOfMemory;
}

fn cpEq(s: []const u8, cp: u21) bool {
    var it = (std.unicode.Utf8View.init(s) catch return false).iterator();
    const c = it.nextCodepoint() orelse return false;
    return c == cp and it.nextCodepoint() == null;
}

fn nextAt(s: []const u8, from: usize) usize {
    const n = std.unicode.utf8ByteSequenceLength(s[from]) catch return @min(from + 1, s.len);
    return @min(from + n, s.len);
}

/// `transcriptions.py:198-231` through `_parse_numbered_syllable` (`:105-117`) on one lower-case syllable. The tone
/// digit is ASCII: every caller appends '1' or strips the syllable table's ASCII tone digit.
pub fn numberedToAccented(a: Allocator, s: []const u8) Error![]const u8 {
    // Every allocation comes from `a`; the request path passes an arena, the tests one too.
    if (std.mem.eql(u8, s, "r5")) return a.dupe(u8, "r") catch error.OutOfMemory;
    var tone: u8 = 5;
    var syl = s;
    if (lastCodepointAt(s)) |st| {
        const cp = std.unicode.utf8Decode(s[st..]) catch return error.BadUtf8;
        if (cp >= '0' and cp <= '9') {
            if (cp == '0') {
                tone = 5;
                syl = s[0..st];
            } else if (cp <= '5') {
                tone = @intCast(cp - '0');
                syl = s[0..st];
            } else return error.BadArgument;
        }
    }
    const expanded = try replaceAll(a, syl, "v", "ü");
    var has_vowel = false;
    var vi = (std.unicode.Utf8View.init(expanded) catch return error.BadUtf8).iterator();
    while (vi.nextCodepoint()) |cp| {
        if (cp == 'a' or cp == 'e' or cp == 'i' or cp == 'o' or cp == 'u' or cp == 0x00FC) has_vowel = true;
    }
    if (!has_vowel) return a.dupe(u8, s) catch error.OutOfMemory;
    for ("aeo") |v| {
        if (std.mem.indexOfScalar(u8, expanded, v) != null) {
            const acc = try accentedVowel(a, v, tone);
            return replaceAll(a, expanded, &.{v}, acc);
        }
    }
    var best_pos: isize = -1;
    var best_v: u21 = 0;
    const order = [_]u21{ 'a', 'e', 'i', 'o', 'u', 0x00FC };
    for (order) |v| {
        const p = lastIndexOf(expanded, v);
        if (p > best_pos) {
            best_pos = p;
            best_v = v;
        }
    }
    var buf: [8]u8 = undefined;
    const n = std.unicode.utf8Encode(best_v, &buf) catch return error.BadUtf8;
    const acc = try accentedVowel(a, best_v, tone);
    return replaceAll(a, expanded, buf[0..n], acc);
}

fn lastCodepointAt(s: []const u8) ?usize {
    var last: ?usize = null;
    var it = (std.unicode.Utf8View.init(s) catch return null).iterator();
    var at: usize = 0;
    while (it.nextCodepointSlice()) |slice| {
        last = at;
        at += slice.len;
    }
    return last;
}

fn lastIndexOf(s: []const u8, cp: u21) isize {
    var it = (std.unicode.Utf8View.init(s) catch return -1).iterator();
    var n: isize = 0;
    var found: isize = -1;
    while (it.nextCodepointSlice()) |slice| {
        const c = std.unicode.utf8Decode(slice) catch 0;
        if (c == cp) found = n;
        n += 1;
    }
    return found;
}

fn accentedVowel(a: Allocator, base: u21, tone: u8) Error![]const u8 {
    for (vowel_rows) |row| {
        var bit = (std.unicode.Utf8View.initUnchecked(row.base)).iterator();
        const cp = bit.nextCodepoint() orelse continue;
        if (cp != base) continue;
        const k: usize = if (tone >= 1 and tone <= 5) tone - 1 else 4;
        return a.dupe(u8, row.accented[k]) catch error.OutOfMemory;
    }
    var buf: [8]u8 = undefined;
    const n = std.unicode.utf8Encode(base, &buf) catch return error.BadUtf8;
    return a.dupe(u8, buf[0..n]) catch error.OutOfMemory;
}

fn replaceAll(a: Allocator, s: []const u8, from: []const u8, to: []const u8) Error![]const u8 {
    if (from.len == 0 or std.mem.indexOf(u8, s, from) == null) return a.dupe(u8, s) catch error.OutOfMemory;
    var out = std.ArrayList(u8).empty;
    var i: usize = 0;
    while (i < s.len) {
        if (std.mem.startsWith(u8, s[i..], from)) {
            out.appendSlice(a, to) catch return error.OutOfMemory;
            i += from.len;
        } else {
            out.append(a, s[i]) catch return error.OutOfMemory;
            i += 1;
        }
    }
    return out.toOwnedSlice(a) catch error.OutOfMemory;
}

// ── one text ──

pub fn call(self: *const Frontend, a: Allocator, req: Request, diag: ?*Diag) Error!Result {
    var local: Diag = .{};
    const d = diag orelse &local;
    d.* = .{};
    defer if (diag == null) local.deinit(a);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    var ctx = Ctx{ .arena = arena.allocator(), .msg = a, .diag = d };

    const cps = try decode(ctx.arena, req.text);
    const at = ctx.arena.alloc(usize, cps.len + 1) catch return error.OutOfMemory;
    for (cps, at[0..cps.len]) |c, *o| o.* = c.at;
    at[cps.len] = req.text.len;

    // `frontend.py:143`: the overrides sorted, in codepoint space; their byte spans stay the caller's.
    const ov = ctx.arena.alloc(Ov, req.overrides.len) catch return error.OutOfMemory;
    for (req.overrides, ov) |o, *dst| {
        if (o.span[0] > o.span[1] or o.span[1] > req.text.len)
            return ctx.refuse(.interface, "override span {d}..{d} is not inside the text", .{ o.span[0], o.span[1] });
        const s = cpIndexOf(at, o.span[0]) orelse return ctx.refuse(.interface, "override span {d} is not a codepoint boundary", .{o.span[0]});
        const e = cpIndexOf(at, o.span[1]) orelse return ctx.refuse(.interface, "override span {d} is not a codepoint boundary", .{o.span[1]});
        dst.* = .{ .start = s, .end = e, .syllables = o.syllables, .span = o.span };
    }
    sortOv(ov);

    // `frontend_cs.py:44-46`: the overrides and every Latin match that overlaps none of them, by start.
    var pieces = std.ArrayList(Piece).empty;
    for (ov, 0..) |o, i| pieces.append(ctx.arena, .{ .start = o.start, .end = o.end, .kind = .forced, .index = i }) catch return error.OutOfMemory;
    {
        var oi: usize = 0;
        var i: usize = 0;
        while (i < cps.len) {
            if (!isLatinFirst(cps[i].cp)) {
                i += 1;
                continue;
            }
            var j = i + 1;
            while (j < cps.len and (isLatinFirst(cps[j].cp) or cps[j].cp == '\'')) j += 1;
            while (oi < ov.len and ov[oi].end <= i) oi += 1;
            const overlaps = oi < ov.len and ov[oi].start < j;
            if (!overlaps) pieces.append(ctx.arena, .{ .start = i, .end = j, .kind = .latin, .index = 0 }) catch return error.OutOfMemory;
            i = j;
        }
    }
    sortPieces(pieces.items);

    const lm = ctx.arena.alloc(u21, cps.len) catch return error.OutOfMemory;
    for (cps, lm) |c, *o| o.* = c.cp;

    var units = std.ArrayList(Unit).empty;
    var cursor: usize = 0;
    var group: usize = 0;
    for (pieces.items) |p| {
        // `frontend.py:143-164` hands `prepare` the stretch before every piece, empty ones included.
        if (p.start >= cursor) {
            try plainStretch(&ctx, self, req, &group, &units, req.text, cps, at, cursor, p.start);
        } else {
            try plainStretch(&ctx, self, req, &group, &units, req.text, cps, at, cursor, cursor);
        }
        cursor = p.end;
        switch (p.kind) {
            .forced => {
                const o = ov[p.index];
                const span = [2]usize{ at[o.start], at[o.end] };
                const word = req.text[span[0]..span[1]];
                const phones = try pinyinPhones(&ctx, self, req.g2p, o.syllables);
                units.append(ctx.arena, .{
                    .span = span,
                    .kind = .forced,
                    .word = word,
                    .phones = phones,
                    .n_candidates = 1,
                }) catch return error.OutOfMemory;
                // `frontend.py:148-153`: a same-length override lets the character model see a homophone instead.
                if (cpCount(word) == o.syllables.len) {
                    for (o.syllables, 0..) |syl, k| {
                        const one = [1][]const u8{syl};
                        const p1 = try pinyinPhones(&ctx, self, req.g2p, &one);
                        if (try homophone(&ctx, self, p1)) |h| {
                            if (o.start + k < lm.len) lm[o.start + k] = h;
                        }
                    }
                }
            },
            .latin => {
                const span = [2]usize{ at[p.start], at[p.end] };
                const word = req.text[span[0]..span[1]];
                try englishUnit(&ctx, self, &units, word, span);
            },
        }
    }
    try plainStretch(&ctx, self, req, &group, &units, req.text, cps, at, @min(cursor, cps.len), cps.len);
    if (units.items.len == 0) return ctx.refuse(.no_spoken_word_units, "no_spoken_word_units", .{});

    // Allocate everything the result keeps before the arena is copied into the result: a copy taken first would
    // not see a chunk grown afterwards, and `deinit` would leak it (three long texts of the real corpus did).
    const units_out = units.toOwnedSlice(ctx.arena) catch return error.OutOfMemory;
    const lm_text = try encode(ctx.arena, lm);
    return .{ .arena = arena, .units = units_out, .lm_text = lm_text };
}

const Ov = struct { start: usize, end: usize, syllables: []const []const u8, span: Span };

const Piece = struct { start: usize, end: usize, kind: enum { forced, latin }, index: usize };

fn sortOv(items: []Ov) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const x = items[i];
        var j = i;
        while (j > 0 and (items[j - 1].start > x.start or (items[j - 1].start == x.start and items[j - 1].end > x.end))) : (j -= 1) items[j] = items[j - 1];
        items[j] = x;
    }
}

fn sortPieces(items: []Piece) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const x = items[i];
        var j = i;
        while (j > 0 and items[j - 1].start > x.start) : (j -= 1) items[j] = items[j - 1];
        items[j] = x;
    }
}

/// The codepoint index of a byte offset in `at`, which holds the start of every codepoint and the text's length.
fn cpIndexOf(at: []const usize, byte_at: usize) ?usize {
    var lo: usize = 0;
    var hi: usize = at.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (at[mid] < byte_at) lo = mid + 1 else hi = mid;
    }
    if (lo < at.len and at[lo] == byte_at) return lo;
    return null;
}

fn isLatinFirst(cp: u21) bool {
    return (cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z');
}

/// `mfa_frontend.py:192-230`: digit runs split the text; each digit-free stretch is tokenized, each token is a word
/// with the span its characters came from.
fn plainStretch(ctx: *Ctx, fe: *const Frontend, req: Request, group: *usize, units: *std.ArrayList(Unit), text: []const u8, cps: []const Cp, at: []const usize, start: usize, end: usize) Error!void {
    var i = start;
    var last = start;
    while (i < end) {
        if (fe.decimal(cps[i].cp) == null) {
            i += 1;
            continue;
        }
        try tokensOf(ctx, fe, req, group, units, text, cps, at, last, i);
        var j = i;
        while (j < end and fe.decimal(cps[j].cp) != null) j += 1;
        const span = [2]usize{ at[i], at[j] };
        try lattice(ctx, fe, req.g2p, units, text[span[0]..span[1]], span);
        i = j;
        last = j;
    }
    try tokensOf(ctx, fe, req, group, units, text, cps, at, last, end);
}

fn tokensOf(ctx: *Ctx, fe: *const Frontend, req: Request, group: *usize, units: *std.ArrayList(Unit), text: []const u8, cps: []const Cp, at: []const usize, start: usize, end: usize) Error!void {
    _ = cps;
    // `frontend.py:128-136` hands each stretch to `prepare`; a stretch with no word is not an error.
    const piece_text = text[at[start]..at[end]];
    const tokens: []const Token = switch (req.segment) {
        .record => |groups| blk: {
            if (group.* >= groups.len) return ctx.refuse(.interface, "segmentation: no token group for stretch {d}", .{group.*});
            const g = groups[group.*];
            group.* += 1;
            break :blk g;
        },
        .port => |p| try p.tokens(p.ctx, ctx.arena, piece_text),
    };
    var norm = try normalize(ctx, fe, piece_text);
    defer norm.cps.deinit(ctx.arena);
    defer norm.byte.deinit(ctx.arena);

    var cursor: usize = 0;
    for (tokens) |tok| {
        var tn = try normalize(ctx, fe, tok.text);
        defer tn.cps.deinit(ctx.arena);
        defer tn.byte.deinit(ctx.arena);
        if (tn.cps.items.len == 0) {
            if (try punctuationOnly(ctx, fe, tok.text)) continue;
            return ctx.refuse(.tokenized_word_original_span_mismatch, "tokenized_word_original_span_mismatch: {s}", .{tok.text});
        }
        if (cursor + tn.cps.items.len > norm.cps.items.len or
            !std.mem.eql(u21, norm.cps.items[cursor..][0..tn.cps.items.len], tn.cps.items))
            return ctx.refuse(.tokenized_word_original_span_mismatch, "tokenized_word_original_span_mismatch: {s}", .{tok.text});
        const first = norm.byte.items[cursor];
        const lastb = norm.byte.items[cursor + tn.cps.items.len - 1];
        const span = [2]usize{ at[start] + first, at[start] + lastb + cpLenAt(piece_text, lastb) };
        if (tok.span) |claimed| {
            if (claimed[0] != span[0] - at[start] or claimed[1] != span[1] - at[start])
                return ctx.refuse(.tokenized_word_original_span_mismatch, "tokenized_word_original_span_mismatch: {s}", .{tok.text});
        }
        try wordUnit(ctx, fe, req.g2p, units, tok.text, span);
        cursor += tn.cps.items.len;
    }
    if (cursor != norm.cps.items.len)
        return ctx.refuse(.original_characters_not_fully_mapped, "original_characters_not_fully_mapped: {s}", .{piece_text});
}

fn cpLenAt(s: []const u8, at: usize) usize {
    if (at >= s.len) return 0;
    return std.unicode.utf8ByteSequenceLength(s[at]) catch 1;
}

const Norm = struct {
    cps: std.ArrayList(u21),
    /// Byte offset in the stretch of the original character each normalised codepoint came from.
    byte: std.ArrayList(usize),
};

/// `mfa_frontend.py:169-177`: per-character NFKC, hanziconv toSimplified, space/P/Z dropped, lower case.
fn normalize(ctx: *Ctx, fe: *const Frontend, text: []const u8) Error!Norm {
    var cps = std.ArrayList(u21).empty;
    errdefer cps.deinit(ctx.arena);
    var byte = std.ArrayList(usize).empty;
    errdefer byte.deinit(ctx.arena);
    var it = (std.unicode.Utf8View.init(text) catch return error.BadUtf8).iterator();
    var at: usize = 0;
    while (it.nextCodepointSlice()) |slice| {
        const cp0 = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
        const one = [_]u32{cp0};
        const row: []const u32 = fe.nfkcRow(cp0) orelse one[0..];
        for (row) |c| try emitChar(ctx, fe, @intCast(c), at, &cps, &byte);
        at += slice.len;
    }
    return .{ .cps = cps, .byte = byte };
}

fn emitChar(ctx: *Ctx, fe: *const Frontend, cp: u21, at: usize, cps: *std.ArrayList(u21), byte: *std.ArrayList(usize)) Error!void {
    const c = fe.simplify.to(cp);
    if (fe.isSpace(c) or fe.isPunctOrSep(c)) return;
    if (fe.lowerRow(c)) |low| {
        var it = (std.unicode.Utf8View.init(low) catch return error.BadUtf8).iterator();
        while (it.nextCodepoint()) |lc| {
            cps.append(ctx.arena, lc) catch return error.OutOfMemory;
            byte.append(ctx.arena, at) catch return error.OutOfMemory;
        }
        return;
    }
    cps.append(ctx.arena, c) catch return error.OutOfMemory;
    byte.append(ctx.arena, at) catch return error.OutOfMemory;
}

/// `mfa_frontend.py:201`: a token with no character left is skipped only if NFKC leaves nothing but punctuation.
fn punctuationOnly(ctx: *Ctx, fe: *const Frontend, text: []const u8) Error!bool {
    _ = ctx;
    var it = (std.unicode.Utf8View.init(text) catch return error.BadUtf8).iterator();
    while (it.nextCodepointSlice()) |slice| {
        const cp = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
        const one = [_]u32{cp};
        const row: []const u32 = fe.nfkcRow(cp) orelse one[0..];
        for (row) |c| {
            const ch: u21 = @intCast(c);
            var found = false;
            for (nonlexical_punctuation) |p| if (p == ch) {
                found = true;
            };
            if (!found) return false;
        }
    }
    return true;
}

fn cpFirst(s: []const u8) u21 {
    var it = (std.unicode.Utf8View.init(s) catch return 0).iterator();
    return it.nextCodepoint() orelse 0;
}

fn cpCount(s: []const u8) usize {
    var it = (std.unicode.Utf8View.init(s) catch return 0).iterator();
    var n: usize = 0;
    while (it.nextCodepoint()) |_| n += 1;
    return n;
}

fn cpString(a: Allocator, cp: u21) Error![]const u8 {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
    return a.dupe(u8, buf[0..n]) catch error.OutOfMemory;
}

// ── the words of a stretch ──

fn wordUnit(ctx: *Ctx, fe: *const Frontend, g2p: G2P, units: *std.ArrayList(Unit), word: []const u8, span: Span) Error!void {
    var phones: Prons = undefined;
    if (fe.find(word)) |idx| {
        const e = &fe.entries[idx];
        const prons = ctx.arena.alloc([]const []const u8, e.prons.len) catch return error.OutOfMemory;
        for (e.prons, 0..) |p, i| prons[i] = p.phones;
        phones = prons;
    } else phones = try generated(ctx, fe, g2p, word);
    for (phones) |p| {
        var ok = p.len != 0;
        if (ok) for (p) |ph| if (!fe.inInventory(ph)) {
            ok = false;
        };
        if (!ok) return ctx.refuse(.dictionary_phone_outside_acoustic_inventory, "dictionary_phone_outside_acoustic_inventory: {s}", .{word});
    }
    const cands = ctx.arena.alloc(Phones, phones.len) catch return error.OutOfMemory;
    @memcpy(cands, phones);
    const picked = bestOrdinary(ctx, fe, word, cands);
    units.append(ctx.arena, .{
        .span = span,
        .kind = .ordinary,
        .word = word,
        .phones = cands[picked],
        .candidates = cands,
        .chosen = firstEqual(cands, cands[picked]),
        .n_candidates = cands.len,
    }) catch return error.OutOfMemory;
}

fn firstEqual(cands: []const Phones, want: Phones) usize {
    for (cands, 0..) |c, i| if (phonesEql(c, want)) return i;
    return 0;
}

fn phonesEql(x: Phones, y: Phones) bool {
    if (x.len != y.len) return false;
    for (x, y) |p, q| if (!std.mem.eql(u8, p, q)) return false;
    return true;
}

/// `frontend.py:37-50`: the corpus's most frequent pronunciation of the word, else the dictionary's most probable.
fn bestOrdinary(ctx: *Ctx, fe: *const Frontend, word: []const u8, cands: []const Phones) usize {
    if (fe.statsFor(word)) |seen| {
        var pick: ?usize = null;
        var best: f64 = -1;
        for (cands, 0..) |c, i| {
            for (seen) |s| {
                if (phonesEqual(s.pron, c) and s.count > best) {
                    best = s.count;
                    pick = i;
                }
            }
        }
        if (pick) |p| return p;
    }
    const simp = fe.simplifyWord(ctx.arena, word) catch word;
    var pick: usize = 0;
    var best: f64 = lastProb(fe, simp, cands[0]);
    for (cands[1..], 1..) |c, i| {
        const p = lastProb(fe, simp, c);
        if (p > best) {
            best = p;
            pick = i;
        }
    }
    return pick;
}

/// Whether a space-joined pronunciation string names exactly `phones`.
fn phonesEqual(joined: []const u8, phones: Phones) bool {
    var i: usize = 0;
    for (phones, 0..) |p, k| {
        if (k != 0) {
            if (i >= joined.len or joined[i] != ' ') return false;
            i += 1;
        }
        if (joined.len - i < p.len or !std.mem.eql(u8, joined[i..][0..p.len], p)) return false;
        i += p.len;
    }
    return i == joined.len;
}

/// The last probability the dictionary file wrote for this (simplified) word and pronunciation (`frontend.py:34-35`).
fn lastProb(fe: *const Frontend, simp: []const u8, phones: Phones) f64 {
    var found: f64 = 0;
    const sorted = fe.sorted;
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (std.mem.order(u8, fe.entries[sorted[mid]].name, simp) == .lt) lo = mid + 1 else hi = mid;
    }
    while (lo < sorted.len) : (lo += 1) {
        const e = fe.entries[sorted[lo]];
        if (!std.mem.eql(u8, e.name, simp)) break;
        for (e.prons) |p| {
            if (p.phones.len != phones.len) continue;
            var eq = true;
            for (p.phones, phones) |x, y| if (!std.mem.eql(u8, x, y)) {
                eq = false;
            };
            if (eq) found = p.prob;
        }
    }
    return found;
}

/// `mfa_frontend.py:180-190`: the G2P's up to two pronunciations, checked against the inventory.
fn generated(ctx: *Ctx, fe: *const Frontend, g2p: G2P, word: []const u8) Error!Prons {
    const prons: Prons = switch (g2p) {
        .port => |p| try p.words(p.ctx, ctx.arena, ctx.msg, word, ctx.diag),
        .record => |r| try recordedWords(ctx, r, word),
    };
    if (prons.len == 0) return ctx.refuse(.g2p_no_pronunciation, "G2P_no_pronunciation: {s}", .{word});
    for (prons) |p| {
        var ok = p.len != 0;
        for (p) |ph| if (!fe.inInventory(ph)) {
            ok = false;
        };
        if (!ok) return ctx.refuse(.g2p_phone_outside_acoustic_inventory, "G2P_phone_outside_acoustic_inventory: {s}", .{word});
    }
    return prons;
}

fn recordedWords(ctx: *Ctx, r: G2P.Recorded, word: []const u8) Error!Prons {
    for (r.word_errors) |e| {
        if (std.mem.eql(u8, e.word, word)) {
            ctx.diag.code = codeForG2P(e.message);
            ctx.diag.message = ctx.msg.dupe(u8, e.message) catch return error.OutOfMemory;
            return error.Refused;
        }
    }
    for (r.words) |e| if (std.mem.eql(u8, e.word, word)) return e.prons;
    return ctx.refuse(.unrecorded, "the fixture holds no G2P answer for {s}", .{word});
}

fn codeForG2P(message: []const u8) Code {
    if (std.mem.startsWith(u8, message, "G2P_uncovered_graphemes")) return .g2p_uncovered_graphemes;
    if (std.mem.startsWith(u8, message, "G2P_no_pronunciation")) return .g2p_no_pronunciation;
    if (std.mem.startsWith(u8, message, "G2P_phone_outside_acoustic_inventory")) return .g2p_phone_outside_acoustic_inventory;
    return .unrecorded;
}

/// `mfa_frontend.py:196-200`: one candidate per (reading, G2P path), the cardinal first for `best`.
fn lattice(ctx: *Ctx, fe: *const Frontend, g2p: G2P, units: *std.ArrayList(Unit), literal: []const u8, span: Span) Error!void {
    var cdiag: control.Diag = .{};
    const readings = control.integerReadings(ctx.arena, literal, &cdiag) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadUtf8 => return error.BadUtf8,
        else => {
            if (cdiag.message.len != 0) {
                ctx.diag.code = .integer_lattice;
                ctx.diag.message = ctx.msg.dupe(u8, cdiag.message) catch return error.OutOfMemory;
                cdiag.deinit(ctx.arena);
            }
            return error.Refused;
        },
    };
    var cands = std.ArrayList(Phones).empty;
    var labels = std.ArrayList(?[]const u8).empty;
    for (readings) |r| {
        const prons = try generated(ctx, fe, g2p, r.verbalization);
        for (prons) |p| {
            cands.append(ctx.arena, p) catch return error.OutOfMemory;
            labels.append(ctx.arena, r.kind) catch return error.OutOfMemory;
        }
    }
    if (cands.items.len == 0) return ctx.refuse(.no_spoken_word_units, "no_spoken_word_units", .{});
    var k: usize = 0;
    for (labels.items, 0..) |l, i| {
        if (l) |kind| if (std.mem.eql(u8, kind, "integer_cardinal")) {
            k = i;
            break;
        };
    }
    const list = cands.toOwnedSlice(ctx.arena) catch return error.OutOfMemory;
    const labs = labels.toOwnedSlice(ctx.arena) catch return error.OutOfMemory;
    units.append(ctx.arena, .{
        .span = span,
        .kind = .integer,
        .literal = literal,
        .phones = list[k],
        .candidates = list,
        .candidate_readings = labs,
        .chosen = firstEqual(list, list[k]),
        .n_candidates = list.len,
    }) catch return error.OutOfMemory;
}

/// `frontend_cs.py:29-38`: the English lexicon's phones (or its spelling), `en_`-prefixed, and the two proxy rows.
fn englishUnit(ctx: *Ctx, fe: *const Frontend, units: *std.ArrayList(Unit), word: []const u8, span: Span) Error!void {
    var pron: ?Pron = null;
    switch (fe.english) {
        .port => |p| {
            if (try p.phones(p.ctx, ctx.arena, word)) |x| {
                pron = x;
            } else {
                const sp = try p.spell(p.ctx, ctx.arena, word);
                if (sp.len == 0) return ctx.refuse(.unreadable_latin_token, "unreadable_latin_token: {s}", .{word});
                pron = .{ .phones = sp, .how = "spelled" };
            }
        },
        .record => |r| {
            if (fe.english.lookup(word)) |x| {
                pron = x;
            } else {
                for (r.spell) |sp| {
                    if (std.mem.eql(u8, sp.word, word)) {
                        pron = .{ .phones = sp.phones, .how = "spelled" };
                        break;
                    }
                }
                if (pron == null) return ctx.refuse(.unreadable_latin_token, "unreadable_latin_token: {s}", .{word});
            }
        },
    }
    const p = pron.?;
    if (p.phones.len == 0) return ctx.refuse(.unreadable_latin_token, "unreadable_latin_token: {s}", .{word});
    const phones = ctx.arena.alloc([]const u8, p.phones.len) catch return error.OutOfMemory;
    for (p.phones, phones) |ph, *dst| dst.* = std.fmt.allocPrint(ctx.arena, "en_{s}", .{ph}) catch return error.OutOfMemory;
    const rows = ctx.arena.alloc([]const []const u8, 2) catch return error.OutOfMemory;
    for (fe.proxy, rows) |row, *dst| {
        const mapped = ctx.arena.alloc([]const u8, p.phones.len) catch return error.OutOfMemory;
        for (p.phones, mapped) |ph, *m| {
            const idx = proxyIndex(ph) orelse return ctx.refuse(.english_phone_outside_proxy, "english_phone_outside_proxy: {s}", .{ph});
            m.* = row[idx];
        }
        dst.* = mapped;
    }
    units.append(ctx.arena, .{
        .span = span,
        .kind = .english,
        .word = word,
        .phones = phones,
        .candidates = rows,
        .n_candidates = 1,
        .lang = "en",
        .how = p.how,
    }) catch return error.OutOfMemory;
}

fn proxyIndex(arpa: []const u8) ?usize {
    for (english_proxy, 0..) |e, i| if (std.mem.eql(u8, e.arpa, arpa)) return i;
    return null;
}

/// `frontend.py:115-125`: the joined phone string's most frequent character, if the corpus established one.
fn homophone(ctx: *Ctx, fe: *const Frontend, phones: Phones) Error!?u21 {
    return fe.homophones.get(try joinPhones(ctx, phones));
}

// ── `pinyin_phones` ──

/// `frontend.py:78-113`: one numbered or zhuyin syllable -> MFA phones, the tone on the last nucleus.
fn pinyinPhones(ctx: *Ctx, fe: *const Frontend, g2p: G2P, syllables: []const []const u8) Error!Phones {
    var out = std.ArrayList([]const u8).empty;
    for (syllables) |syl| {
        var num: []const u8 = undefined;
        if (allZhuyin(syl)) {
            num = try zhuyinNumbered(ctx, fe, syl);
        } else {
            num = try replaceAll(ctx.arena, try replaceAll(ctx.arena, syl, "v", "ü"), "u:", "ü");
        }
        var tone: u8 = 5;
        {
            const st = lastCodepointAt(num) orelse return ctx.refuse(.invalid_syllable, "Invalid syllable: {s}", .{syl});
            const cp = std.unicode.utf8Decode(num[st..]) catch return error.BadUtf8;
            if (fe.decimal(cp)) |d| {
                if (d == 0) {
                    tone = 5;
                } else if (d <= 5) {
                    tone = d;
                } else return ctx.refuse(.invalid_syllable, "Invalid syllable: {s}", .{syl});
            }
        }
        const base = rstrip012345(num);
        const phones = fe.syllables.get(base) orelse try fallbackPhones(ctx, fe, g2p, base, syl);
        var nucleus: ?usize = null;
        for (phones, 0..) |p, k| {
            for (tone_mark[1..]) |m| {
                if (inPair(fe, p, m)) nucleus = k;
            }
        }
        const k = nucleus orelse return ctx.refuse(.no_nucleus, "no nucleus in the pronunciation of '{s}'", .{syl});
        const fixed = ctx.arena.alloc([]const u8, phones.len) catch return error.OutOfMemory;
        @memcpy(fixed, phones);
        if (tone == 5) {
            const p = if (std.mem.eql(u8, phones[k], "o") and std.mem.endsWith(u8, base, "e")) "ə" else phones[k];
            var chosen: ?[]const u8 = null;
            if (inPair(fe, p, "")) chosen = try pair(ctx, p, "") else if (inPair(fe, p, "˩")) chosen = try pair(ctx, p, "˩") else if (inPair(fe, p, "˧")) chosen = try pair(ctx, p, "˧");
            fixed[k] = chosen orelse (std.fmt.allocPrint(ctx.arena, "{s}˥", .{phones[k]}) catch return error.OutOfMemory);
        } else {
            fixed[k] = std.fmt.allocPrint(ctx.arena, "{s}{s}", .{ phones[k], tone_mark[tone] }) catch return error.OutOfMemory;
        }
        for (fixed) |p| if (!fe.inInventory(p)) return ctx.refuse(.pronunciation_outside_inventory, "no pronunciation for '{s}' in the phone inventory", .{syl});
        out.appendSlice(ctx.arena, fixed) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(ctx.arena) catch error.OutOfMemory;
}

fn allZhuyin(syl: []const u8) bool {
    var it = (std.unicode.Utf8View.init(syl) catch return false).iterator();
    while (it.nextCodepoint()) |cp| {
        var found = false;
        var zi = (std.unicode.Utf8View.initUnchecked(zhuyin_chars)).iterator();
        while (zi.nextCodepoint()) |z| if (z == cp) {
            found = true;
        };
        if (!found) return false;
    }
    return true;
}

/// `transcriptions.py:264-272`: `zhuyin_to_pinyin(syl, accented=False)` on one syllable.
fn zhuyinNumbered(ctx: *Ctx, fe: *const Frontend, syl: []const u8) Error![]const u8 {
    const st = lastCodepointAt(syl) orelse return ctx.refuse(.invalid_syllable, "Invalid syllable: {s}", .{syl});
    const cp = std.unicode.utf8Decode(syl[st..]) catch return error.BadUtf8;
    var tone: u8 = 1;
    var base = syl;
    if (inZhuyinLetters(cp)) {
        tone = 1;
    } else if (cp == 0x02CA) {
        tone = 2;
        base = syl[0..st];
    } else if (cp == 0x02C7) {
        tone = 3;
        base = syl[0..st];
    } else if (cp == 0x02CB) {
        tone = 4;
        base = syl[0..st];
    } else if (cp == 0x02D9) {
        tone = 5;
        base = syl[0..st];
    } else return ctx.refuse(.invalid_syllable, "Invalid syllable: {s}", .{syl});
    const py = fe.zhuyinRow(base) orelse return ctx.refuse(.invalid_syllable, "Not a valid syllable: {s}", .{syl});
    return std.fmt.allocPrint(ctx.arena, "{s}{d}", .{ py, tone }) catch error.OutOfMemory;
}

fn inZhuyinLetters(cp: u21) bool {
    var it = (std.unicode.Utf8View.initUnchecked(zhuyin_letters)).iterator();
    while (it.nextCodepoint()) |z| if (z == cp) return true;
    return false;
}

/// `frontend.py:90-97`: the syllable table's free fall, the rewriter on the numbered syllable's tone-1 accented form.
fn fallbackPhones(ctx: *Ctx, fe: *const Frontend, g2p: G2P, base: []const u8, syl: []const u8) Error!Phones {
    const v = try replaceAll(ctx.arena, base, "ü", "v");
    const numbered = std.fmt.allocPrint(ctx.arena, "{s}1", .{v}) catch return error.OutOfMemory;
    const acc = numberedToAccented(ctx.arena, numbered) catch |e| return e;
    const values: ?Prons = switch (g2p) {
        .port => |p| try p.rewrite(p.ctx, ctx.arena, ctx.msg, acc, ctx.diag),
        .record => |r| try recordedRewrite(ctx, r, acc),
    };
    if (values == null or values.?.len == 0) return ctx.refuse(.cannot_read_pronunciation, "cannot read the pronunciation '{s}'", .{syl});
    const prons = values.?[0];
    const out = ctx.arena.alloc([]const u8, prons.len) catch return error.OutOfMemory;
    for (prons, out) |p, *dst| dst.* = try stripPhone(ctx, fe, p);
    return out;
}

fn recordedRewrite(ctx: *Ctx, r: G2P.Recorded, acc: []const u8) Error!?Prons {
    for (r.rewrite_errors) |e| {
        if (std.mem.eql(u8, e.word, acc)) {
            ctx.diag.code = .cannot_read_pronunciation;
            ctx.diag.message = ctx.msg.dupe(u8, e.message) catch return error.OutOfMemory;
            return error.Refused;
        }
    }
    for (r.rewrites) |e| if (std.mem.eql(u8, e.accented, acc)) return e.prons;
    return null;
}

// ── utf8 ──

const Cp = struct { cp: u21, at: usize };

fn decode(a: Allocator, text: []const u8) Error![]Cp {
    var out = std.ArrayList(Cp).empty;
    var it = (std.unicode.Utf8View.init(text) catch return error.BadUtf8).iterator();
    var at: usize = 0;
    while (it.nextCodepointSlice()) |slice| {
        const cp = std.unicode.utf8Decode(slice) catch return error.BadUtf8;
        out.append(a, .{ .cp = cp, .at = at }) catch return error.OutOfMemory;
        at += slice.len;
    }
    return out.toOwnedSlice(a) catch error.OutOfMemory;
}

fn encode(a: Allocator, cps: []const u21) Error![]const u8 {
    var out = std.ArrayList(u8).empty;
    for (cps) |cp| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &buf) catch return error.BadUtf8;
        out.appendSlice(a, buf[0..n]) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(a) catch error.OutOfMemory;
}

// ── tests ──

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn envPath(comptime name: [:0]const u8) ?[:0]const u8 {
    const z = getenv(name.ptr) orelse return null;
    return std.mem.span(z);
}

fn field(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn array(v: std.json.Value) []std.json.Value {
    return v.array.items;
}

fn strs(a: Allocator, v: std.json.Value) !Phones {
    const list = array(v);
    const out = try a.alloc([]const u8, list.len);
    for (list, out) |x, *dst| dst.* = x.string;
    return out;
}

fn phoneCands(a: Allocator, v: std.json.Value) !Prons {
    const list = array(v);
    const out = try a.alloc([]const []const u8, list.len);
    for (list, out) |x, *dst| dst.* = try strs(a, x);
    return out;
}

fn eqPhones(x: Phones, y: Phones) bool {
    if (x.len != y.len) return false;
    for (x, y) |p, q| if (!std.mem.eql(u8, p, q)) return false;
    return true;
}

fn mergeEnglish(a: Allocator, eng: *std.ArrayList(English.Recorded.Answer), spell: *std.ArrayList(English.Recorded.Spell), case: std.json.Value) !void {
    if (case.object.get("english")) |doc| {
        var it = doc.object.iterator();
        while (it.next()) |e| {
            const two = array(e.value_ptr.*);
            const phones = try strs(a, two[0]);
            var known = false;
            for (eng.items) |x| if (std.mem.eql(u8, x.word, e.key_ptr.*)) {
                known = true;
            };
            if (!known) try eng.append(a, .{ .word = e.key_ptr.*, .phones = phones, .how = two[1].string });
        }
    }
    if (case.object.get("spell")) |doc| {
        var it = doc.object.iterator();
        while (it.next()) |e| {
            var known = false;
            for (spell.items) |x| if (std.mem.eql(u8, x.word, e.key_ptr.*)) {
                known = true;
            };
            if (!known) try spell.append(a, .{ .word = e.key_ptr.*, .phones = try strs(a, e.value_ptr.*) });
        }
    }
}

fn g2pFrom(a: Allocator, case: std.json.Value) !G2P {
    var words = std.ArrayList(G2P.Recorded.Entry).empty;
    var errors = std.ArrayList(G2P.ErrorEntry).empty;
    var rewrites = std.ArrayList(G2P.Recorded.Rewrite).empty;
    var rerrors = std.ArrayList(G2P.ErrorEntry).empty;
    var it = (try field(case, "g2p")).object.iterator();
    while (it.next()) |e| try words.append(a, .{ .word = e.key_ptr.*, .prons = try phoneCands(a, e.value_ptr.*) });
    var it2 = (try field(case, "g2p_error")).object.iterator();
    while (it2.next()) |e| try errors.append(a, .{ .word = e.key_ptr.*, .message = e.value_ptr.*.string });
    var it3 = (try field(case, "pinyin")).object.iterator();
    while (it3.next()) |e| try rewrites.append(a, .{ .accented = e.key_ptr.*, .prons = try phoneCands(a, e.value_ptr.*) });
    var it4 = (try field(case, "pinyin_error")).object.iterator();
    while (it4.next()) |e| try rerrors.append(a, .{ .word = e.key_ptr.*, .message = e.value_ptr.*.string });
    return .{ .record = .{ .words = words.items, .word_errors = errors.items, .rewrites = rewrites.items, .rewrite_errors = rerrors.items } };
}

fn segments(a: Allocator, case: std.json.Value) ![]const []const Token {
    const groups_json = array(try field(case, "tokens"));
    const groups = try a.alloc([]const Token, groups_json.len);
    for (groups_json, groups) |g, *dst| {
        const toks = try a.alloc(Token, array(g).len);
        for (array(g), toks) |t, *dt| dt.* = .{ .text = (try field(t, "text")).string, .tag = (try field(t, "tag")).string };
        dst.* = toks;
    }
    return groups;
}

test "tts_bluemagpie_v2 mandarin: the corpus replays the reference's words, spans, readings and lattice order" {
    const fixture_path = envPath("BLUEMAGPIE_V2_MANDARIN_FIXTURE") orelse return error.SkipZigTest;
    const pack_path = envPath("BLUEMAGPIE_V2_MANDARIN_PACK") orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, fixture_path, .{}) catch return error.SkipZigTest;
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    const body = rs.interface.allocRemaining(a, .limited(1 << 30)) catch return error.BadFixture;
    f.close(io);
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch return error.BadFixture;

    const pairs_json = array(try field(root, "simplify"));
    const pairs = try a.alloc([2]u21, pairs_json.len);
    for (pairs_json, pairs) |p, *dst| {
        const two = array(p);
        dst.* = .{ @intCast(two[0].integer), @intCast(two[1].integer) };
    }
    const simplify = Simplify{ .pairs = pairs };

    var eng = std.ArrayList(English.Recorded.Answer).empty;
    var spelling = std.ArrayList(English.Recorded.Spell).empty;
    {
        const doc = try field(root, "english");
        var it = (try field(doc, "phones")).object.iterator();
        while (it.next()) |e| {
            const two = array(e.value_ptr.*);
            try eng.append(a, .{ .word = e.key_ptr.*, .phones = try strs(a, two[0]), .how = two[1].string });
        }
        var it2 = (try field(doc, "spell")).object.iterator();
        while (it2.next()) |e| try spelling.append(a, .{ .word = e.key_ptr.*, .phones = try strs(a, e.value_ptr.*) });
    }
    // The English answers the corpus's own cases recorded; the reference's lexicon never varies.
    const all_cases = array(try field(root, "cases"));
    const all_raises = array(try field(root, "raises"));
    for (all_cases) |case| try mergeEnglish(a, &eng, &spelling, case);
    for (all_raises) |case| try mergeEnglish(a, &eng, &spelling, case);
    const english: English = .{ .record = .{ .phones = eng.items, .spell = spelling.items } };

    var fe = try load(a, pack_path, .{ .simplify = simplify, .english = english }, null);
    defer fe.deinit();

    const cases = array(try field(root, "cases"));
    var matched: usize = 0;
    for (cases) |case| {
        const text = (try field(case, "text")).string;
        const ov_json = array(try field(case, "overrides"));
        const ovs = try a.alloc(Override, ov_json.len);
        for (ov_json, ovs) |o, *dst| {
            const span = array(try field(o, "span"));
            dst.* = .{ .span = .{ @intCast(span[0].integer), @intCast(span[1].integer) }, .syllables = try strs(a, try field(o, "syllables")) };
        }
        var diag: Diag = .{};
        defer diag.deinit(std.testing.allocator);
        var res = call(&fe, std.testing.allocator, .{
            .text = text,
            .segment = .{ .record = try segments(a, case) },
            .g2p = try g2pFrom(a, case),
            .overrides = ovs,
        }, &diag) catch |e| {
            std.debug.print("case {s}: {s} ({s})\n", .{ text, diag.message, @errorName(e) });
            return e;
        };
        defer res.deinit();
        const want = try field(case, "expected");
        const want_words = array(try field(want, "words"));
        if (want_words.len != res.units.len) {
            std.debug.print("case {s}: {d} words, want {d}\n", .{ text, res.units.len, want_words.len });
            return error.BadFixture;
        }
        for (want_words, res.units) |w, u| {
            const span = array(try field(w, "span"));
            if (u.span[0] != @as(usize, @intCast(span[0].integer)) or u.span[1] != @as(usize, @intCast(span[1].integer))) {
                std.debug.print("case {s}: span {d}..{d}, want {d}..{d}\n", .{ text, u.span[0], u.span[1], span[0].integer, span[1].integer });
                return error.BadFixture;
            }
            const kind = (try field(w, "kind")).string;
            if (!std.mem.eql(u8, kind, @tagName(u.kind))) {
                std.debug.print("case {s}: kind {s}, want {s}\n", .{ text, @tagName(u.kind), kind });
                return error.BadFixture;
            }
            const want_word = try field(w, "word");
            if (want_word != .null) {
                if (u.word == null or !std.mem.eql(u8, u.word.?, want_word.string)) {
                    std.debug.print("case {s}: word {?s}, want {s}\n", .{ text, u.word, want_word.string });
                    return error.BadFixture;
                }
            }
            const want_phones = try strs(a, try field(w, "phones"));
            if (!eqPhones(want_phones, u.phones)) {
                std.debug.print("case {s}: phones {any}, want {any}\n", .{ text, u.phones, want_phones });
                return error.BadFixture;
            }
            const want_cands = try field(w, "candidates");
            if (want_cands == .null) {
                if (u.candidates.len != 0) {
                    std.debug.print("case {s}: candidates present, want none\n", .{text});
                    return error.BadFixture;
                }
            } else {
                const cs = try phoneCands(a, want_cands);
                if (cs.len != u.candidates.len) {
                    std.debug.print("case {s}: {d} candidates, want {d}\n", .{ text, u.candidates.len, cs.len });
                    return error.BadFixture;
                }
                for (cs, u.candidates) |c, uc| if (!eqPhones(c, uc)) {
                    std.debug.print("case {s}: candidate {any}, want {any}\n", .{ text, uc, c });
                    return error.BadFixture;
                };
            }
            const want_chosen = try field(w, "chosen");
            if (want_chosen == .null) {
                if (u.chosen != null) {
                    std.debug.print("case {s}: chosen {d}, want none\n", .{ text, u.chosen.? });
                    return error.BadFixture;
                }
            } else if (u.chosen == null or u.chosen.? != @as(usize, @intCast(want_chosen.integer))) {
                std.debug.print("case {s}: chosen {?d}, want {d}\n", .{ text, u.chosen, want_chosen.integer });
                return error.BadFixture;
            }
            const want_n = @as(usize, @intCast((try field(w, "n_candidates")).integer));
            if (u.n_candidates != want_n) {
                std.debug.print("case {s}: n_candidates {d}, want {d}\n", .{ text, u.n_candidates, want_n });
                return error.BadFixture;
            }
            const want_lang = try field(w, "lang");
            if (want_lang == .null) {
                if (u.lang != null) return error.BadFixture;
            } else if (u.lang == null or !std.mem.eql(u8, u.lang.?, want_lang.string)) {
                std.debug.print("case {s}: lang {?s}, want {s}\n", .{ text, u.lang, want_lang.string });
                return error.BadFixture;
            }
            const want_how = try field(w, "how");
            if (want_how != .null) {
                if (u.how == null or !std.mem.eql(u8, u.how.?, want_how.string)) {
                    std.debug.print("case {s}: how {?s}, want {s}\n", .{ text, u.how, want_how.string });
                    return error.BadFixture;
                }
            }
        }
        const want_lm = (try field(want, "lm_text")).string;
        if (!std.mem.eql(u8, res.lm_text, want_lm)) {
            std.debug.print("case {s}: lm_text {s}, want {s}\n", .{ text, res.lm_text, want_lm });
            return error.BadFixture;
        }
        matched += 1;
    }
    try std.testing.expectEqual(cases.len, matched);

    // Every input that makes the reference raise is a named refusal with the reference's message.
    const raises = array(try field(root, "raises"));
    var refused: usize = 0;
    for (raises) |case| {
        const text = (try field(case, "text")).string;
        const ov_json = array(try field(case, "overrides"));
        const ovs = try a.alloc(Override, ov_json.len);
        for (ov_json, ovs) |o, *dst| {
            const span = array(try field(o, "span"));
            dst.* = .{ .span = .{ @intCast(span[0].integer), @intCast(span[1].integer) }, .syllables = try strs(a, try field(o, "syllables")) };
        }
        var diag: Diag = .{};
        defer diag.deinit(std.testing.allocator);
        var res = call(&fe, std.testing.allocator, .{
            .text = text,
            .segment = .{ .record = try segments(a, case) },
            .g2p = try g2pFrom(a, case),
            .overrides = ovs,
        }, &diag) catch |e| {
            if (e != error.Refused) {
                std.debug.print("case {s}: {s}\n", .{ text, @errorName(e) });
                return e;
            }
            const want = (try field(case, "error")).string;
            const colon = std.mem.indexOfScalar(u8, want, ':') orelse return error.BadFixture;
            var message = want[colon + 1 ..];
            while (message.len != 0 and message[0] == ' ') message = message[1..];
            if (!std.mem.eql(u8, diag.message, message)) {
                std.debug.print("case {s}: refusal {s}, want {s}\n", .{ text, diag.message, message });
                return error.BadFixture;
            }
            refused += 1;
            continue;
        };
        res.deinit();
        std.debug.print("case {s}: no refusal, want {s}\n", .{ text, (try field(case, "error")).string });
        return error.BadFixture;
    }
    try std.testing.expectEqual(raises.len, refused);
}

test "tts_bluemagpie_v2 mandarin: the accented/numbered conversions mirror dragonmapper" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const to_num = [_]struct { in: []const u8, out: []const u8 }{
        .{ .in = "zhòng", .out = "zhong4" },
        .{ .in = "lǜ", .out = "lü4" },
        .{ .in = "yī", .out = "yi1" },
        .{ .in = "ǎi", .out = "ai3" },
        .{ .in = "ma", .out = "ma5" },
        .{ .in = "ā", .out = "a1" },
        .{ .in = "qiú", .out = "qiu2" },
        .{ .in = "biàn", .out = "bian4" },
        .{ .in = "duì", .out = "dui4" },
        .{ .in = "jiǒng", .out = "jiong3" },
        .{ .in = "huā", .out = "hua1" },
        .{ .in = "lüè", .out = "lüe4" },
    };
    for (to_num) |c| {
        const got = (try accentedToNumbered(a, c.in)).?;
        try std.testing.expectEqualStrings(c.out, got);
    }
    const to_acc = [_]struct { in: []const u8, out: []const u8 }{
        .{ .in = "zhong4", .out = "zhòng" },
        .{ .in = "lv4", .out = "lǜ" },
        .{ .in = "yi1", .out = "yī" },
        .{ .in = "ai3", .out = "ǎi" },
        .{ .in = "ma5", .out = "ma" },
        .{ .in = "ma1", .out = "mā" },
        .{ .in = "r5", .out = "r" },
        .{ .in = "n2", .out = "n2" },
    };
    for (to_acc) |c| {
        const got = try numberedToAccented(a, c.in);
        try std.testing.expectEqualStrings(c.out, got);
    }
    try std.testing.expect(pinyinSyllable("zhong4"));
    try std.testing.expect(!pinyinSyllable("zhong44"));
    try std.testing.expect(!pinyinSyllable("ㄏㄤ"));
    try std.testing.expectEqualStrings("zhong", rstripDigits("zhong4"));
}
