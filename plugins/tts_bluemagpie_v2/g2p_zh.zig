//! The Mandarin G2P fallback of OpenFormosa/BlueMagpie-TTS-v2 at 458703a485, as two tables built once by the
//! model's own OpenFst and a small composition — no OpenFst at request time.
//!
//! What the reference does, and what each piece here mirrors:
//!
//! * `MandarinFrontend.generated` (`renderer-v5/mfa_frontend.py:179-190`): a Han word to at most two phone
//!   strings, best first. `to_pinyin(text).lower()` (`dragonmapper/hanzi.py:87-168`) turns each character into
//!   its accented reading (the first reading of its CC-CEDICT word entry for a single-character word, otherwise
//!   the first character reading) and inserts an apostrophe before a reading that starts with a vowel letter
//!   when the previous reading ended in a lower-case letter (`hanzi.py:153-160`). The reference then refuses, by
//!   name, a pinyin with a character outside `g2p/mandarin_taiwan_mfa/meta.json`'s `graphemes`
//!   (`G2P_uncovered_graphemes`), an empty rewrite (`G2P_no_pronunciation`), and a phone outside the acoustic
//!   inventory. The rewrite is one composition of the whole pinyin string with `model.fst`, two shortest unique
//!   paths (`mfa_lite/__init__.py:113-134,273-308`).
//! * `Frontend.pinyin_phones` (`renderer-v5/frontend.py:91-111`): the fallback for a markup reading whose
//!   toneless syllable the dictionary table lacks. It accents the toneless syllable with tone 1
//!   (`transcriptions.py:198-240`), takes the first hypothesis, strips the tone letters, finds the last phone
//!   that can carry a mark in the acoustic inventory, writes the requested tone on it (tone 5 is the neutral
//!   special: `o` before a final `e` is `ə`, and the plain/short/neutral mark is the first one the inventory
//!   has), and refuses a missing nucleus or a phone outside the inventory.
//!
//! The tables are `g2p_zh_syllables.bin` (every toned syllable of the model's input domain, its two hypotheses
//! and their tropical weights, plus the tone-1 forms the tone-writing path looks up) and `g2p_zh_chars.bin`
//! (dragonmapper's Han character to accented pinyin). `tools/pack_g2p_zh.py` writes them; `g2p_zh.json` beside
//! them records the versions, the reference revision and the SHA256 of every source. The syllable table's
//! auxiliary block also carries the model's input graphemes (`g2p/mandarin_taiwan_mfa/meta.json`) and the
//! bundle's acoustic phone inventory (`acoustic/meta.json`): the reference searches nuclei and checks its
//! tone-written result against exactly those phones (`frontend.py:93-112`), and refuses a word pronunciation
//! outside them (`mfa_frontend.py:188-190`). The bundle is gated; the copy of its MFA files the tables were
//! built from is byte-identical to `tables/mfa_asset_pins.json` (all four G2P files, the dictionary and
//! `acoustic/meta.json`), and the sidecar records their SHA256.
//!
//! The tables are not the reference at a syllable boundary: the reference hands `model.fst` the whole accented
//! string, so a path can cross a boundary and its second-best hypothesis can be one no per-syllable product
//! contains (`qiūtiàn` -> `tʰ a˥ n` for `tiàn`). `word` composes the per-syllable candidates instead, best
//! first by summed weight: on the fixtures 1,013 of 1,129 plain words match the reference in their top-1
//! phones and 423 in the whole list, and 290 of 320 apostrophe words match in top-1. A context table keyed by
//! the previous syllable's last one (or two) letters closed 5 (4) of the 20 misses on 200 apostrophe words,
//! short of the 99-in-100 bar, so the plain rule ships. Both fixtures record their difference sets and the
//! tests assert each is exactly the live one.

const std = @import("std");
const fixture = @import("fixture.zig");

pub const Error = error{ OutOfMemory, BadPack };
pub const WordError = error{ OutOfMemory, BadPack, UncoveredGraphemes, NoPronunciation, OutsideInventory };
pub const SyllableError = error{ OutOfMemory, BadPack, BadTone, Unreadable, NoNucleus, OutsideInventory };

/// One phone string of a word, and the per-syllable tropical weight it was composed from (`word`). The caller
/// frees `phones` with the same allocator it passed to `word`.
pub const Pron = struct { phones: []const []const u8, score: f64 };

const magic = "G2Z1";
const table_version: u16 = 2;
const kind_syllable: u16 = 1;
const kind_character: u16 = 2;
const max_phones_per_hypothesis = 12;
const max_hypotheses = 2;

/// The tone letters of `frontend.py:94`, and the marks it writes on a nucleus (`frontend.py:93`).
const tone_letters = "˥˦˧˨˩";
const marks = [_][]const u8{ "˥", "˧˥", "˨˩˦", "˥˩" };

const upper_accented = "AĀÀÁǍEĒÉĚÈIĪÍǏÌOŌÓǑÒUŪÚǓÙVÜǕǗǙǛ";
const lower_accented = "aāàáǎeēéěèiīíǐìoōóǒòuūúǔùvüǖǘǚǜ";

// ── the packed files ──

const Entry = struct { key_off: u32, key_len: u16, rec_off: u32, rec_len: u16 };

const Packed = struct {
    body: []u8,
    kind: u16,
    count: u32,
    aux_len: u32,
    data_off: u32,
    data_len: u32,
    index_off: u32,

    fn aux(self: *const Packed) []const u8 {
        return self.body[32 .. 32 + self.aux_len];
    }
    fn data(self: *const Packed) []const u8 {
        return self.body[self.data_off .. self.data_off + self.data_len];
    }
    fn entry(self: *const Packed, i: u32) Entry {
        const p = self.body[self.index_off + i * 12 ..][0..12];
        return .{
            .key_off = std.mem.readInt(u32, p[0..4], .little),
            .key_len = std.mem.readInt(u16, p[4..6], .little),
            .rec_off = std.mem.readInt(u32, p[6..10], .little),
            .rec_len = std.mem.readInt(u16, p[10..12], .little),
        };
    }
    fn key(self: *const Packed, e: Entry) []const u8 {
        return self.data()[e.key_off..][0..e.key_len];
    }
    fn record(self: *const Packed, e: Entry) []const u8 {
        return self.data()[e.rec_off..][0..e.rec_len];
    }
    fn find(self: *const Packed, needle: []const u8) ?[]const u8 {
        var lo: u32 = 0;
        var hi: u32 = self.count;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const e = self.entry(mid);
            switch (std.mem.order(u8, self.key(e), needle)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return self.record(e),
            }
        }
        return null;
    }
    fn findCp(self: *const Packed, cp: u21) ?[]const u8 {
        var lo: u32 = 0;
        var hi: u32 = self.count;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const p = self.body[self.index_off + mid * 12 ..][0..12];
            const at = std.mem.readInt(u32, p[0..4], .little);
            if (at < cp) {
                lo = mid + 1;
            } else if (at > cp) {
                hi = mid;
            } else {
                const off = std.mem.readInt(u32, p[4..8], .little);
                const len = std.mem.readInt(u16, p[8..10], .little);
                const rec = self.data()[off..][0..len];
                return if (rec.len < 2) null else rec[2..];
            }
        }
        return null;
    }
};

// ── the table ──

pub const Table = struct {
    gpa: std.mem.Allocator,
    syll: Packed,
    chars: Packed,
    graphemes: []const u8,
    allowed: []const []const u8,
    allocated: u64,

    /// `dir` is the pack folder holding the two `.bin` files. Every header field and every record is
    /// bounds-checked; a truncated or inconsistent file is `error.BadPack`, never a partial table.
    pub fn load(a: std.mem.Allocator, dir: []const u8) Error!Table {
        const io = std.Io.Threaded.global_single_threaded.io();
        var d = if (std.fs.path.isAbsolute(dir))
            (std.Io.Dir.openDirAbsolute(io, dir, .{}) catch return error.BadPack)
        else
            (std.Io.Dir.cwd().openDir(io, dir, .{}) catch return error.BadPack);
        defer d.close(io);
        return loadIn(a, io, d);
    }

    fn loadIn(a: std.mem.Allocator, io: std.Io, d: std.Io.Dir) Error!Table {
        const syl_body = try readAll(io, a, d, "g2p_zh_syllables.bin");
        errdefer a.free(syl_body);
        const char_body = try readAll(io, a, d, "g2p_zh_chars.bin");
        errdefer a.free(char_body);
        var t = Table{
            .gpa = a,
            .syll = try parsePacked(syl_body, kind_syllable),
            .chars = try parsePacked(char_body, kind_character),
            .graphemes = &.{},
            .allowed = &.{},
            .allocated = syl_body.len + char_body.len,
        };
        errdefer if (t.allowed.len != 0) a.free(t.allowed);
        try t.validate();
        return t;
    }

    pub fn deinit(self: *Table) void {
        const a = self.gpa;
        a.free(self.syll.body);
        a.free(self.chars.body);
        if (self.allowed.len != 0) a.free(self.allowed);
        self.* = undefined;
    }

    /// The bytes this table keeps: the two file bodies and the inventory-slice index parsed out of the first.
    pub fn bytes(self: *const Table) u64 {
        return self.allocated;
    }

    fn validate(self: *Table) Error!void {
        // The syllable file's auxiliary block is the grapheme set followed by the acoustic phone inventory
        // (`frontend.py:93-112` reads it from the bundle's `acoustic/meta.json`).
        const aux = self.syll.aux();
        if (aux.len < 2) return error.BadPack;
        const glen = std.mem.readInt(u16, aux[0..2], .little);
        if (2 + @as(usize, glen) > aux.len) return error.BadPack;
        self.graphemes = aux[2 .. 2 + glen];
        if (glen == 0) return error.BadPack;
        var gview = std.unicode.Utf8View.init(self.graphemes) catch return error.BadPack;
        var git = gview.iterator();
        while (git.nextCodepoint()) |cp| {
            var seen: usize = 0;
            var other = std.unicode.Utf8View.initUnchecked(self.graphemes).iterator();
            while (other.nextCodepoint()) |ocp| {
                if (ocp == cp) {
                    seen += 1;
                    if (seen > 1) return error.BadPack;
                }
            }
        }
        const ph = aux[2 + glen ..];
        var count: usize = 0;
        if (ph.len != 0) {
            var it = std.mem.splitScalar(u8, ph, ' ');
            while (it.next()) |p| {
                if (p.len == 0 or !std.unicode.utf8ValidateSlice(p)) return error.BadPack;
                count += 1;
            }
        }
        if (count == 0) return error.BadPack;
        const inventory = self.gpa.alloc([]const u8, count) catch return error.OutOfMemory;
        var i: usize = 0;
        var it2 = std.mem.splitScalar(u8, ph, ' ');
        while (it2.next()) |p| : (i += 1) inventory[i] = p;
        self.allowed = inventory;
        self.allocated += @as(u64, count) * @sizeOf([]const u8);

        // Syllable records: keys are graphemes only, records 1-2 hypotheses of 1..12 non-empty phones.
        var prev: []const u8 = &.{};
        var e_i: u32 = 0;
        while (e_i < self.syll.count) : (e_i += 1) {
            const e = self.syll.entry(e_i);
            if (e.key_len == 0) return error.BadPack;
            if (@as(u64, e.key_off) + e.key_len > @as(u64, self.syll.data_len)) return error.BadPack;
            if (@as(u64, e.rec_off) + e.rec_len > @as(u64, self.syll.data_len)) return error.BadPack;
            const key = self.syll.key(e);
            if (!std.unicode.utf8ValidateSlice(key)) return error.BadPack;
            if (std.mem.order(u8, prev, key) != .lt) return error.BadPack;
            prev = key;
            try self.validateGraphemeText(key);
            try validatePronRecord(&self.syll, e);
        }

        // Character records: strictly increasing scalar values, a non-empty lower-case reading with no space.
        var prev_cp: u32 = 0;
        var ci: u32 = 0;
        while (ci < self.chars.count) : (ci += 1) {
            const p = self.chars.body[self.chars.index_off + ci * 12 ..][0..12];
            const cp = std.mem.readInt(u32, p[0..4], .little);
            if (cp <= prev_cp or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF)) return error.BadPack;
            prev_cp = cp;
            const off = std.mem.readInt(u32, p[4..8], .little);
            const len = std.mem.readInt(u16, p[8..10], .little);
            if (@as(u64, off) + len > @as(u64, self.chars.data_len) or len < 3) return error.BadPack;
            const rec = self.chars.data()[off..][0..len];
            const n = std.mem.readInt(u16, rec[0..2], .little);
            if (n == 0 or 2 + @as(u32, n) != @as(u32, len)) return error.BadPack;
            const reading = rec[2..];
            if (!std.unicode.utf8ValidateSlice(reading)) return error.BadPack;
            for (reading) |b| {
                if (b == ' ') return error.BadPack;
                if (b >= 'A' and b <= 'Z') return error.BadPack;
            }
            var rv = std.unicode.Utf8View.initUnchecked(reading).iterator();
            while (rv.nextCodepoint()) |rcp| if (isUpperAccented(rcp)) return error.BadPack;
        }
    }

    fn validateGraphemeText(self: *const Table, s: []const u8) Error!void {
        if (s.len == 0) return error.BadPack;
        var v = std.unicode.Utf8View.init(s) catch return error.BadPack;
        var it = v.iterator();
        while (it.nextCodepoint()) |cp| if (!self.isGrapheme(cp)) return error.BadPack;
    }

    pub fn isGrapheme(self: *const Table, cp: u21) bool {
        var it = std.unicode.Utf8View.initUnchecked(self.graphemes).iterator();
        while (it.nextCodepoint()) |g| if (g == cp) return true;
        return false;
    }

    fn hasPhone(self: *const Table, phone: []const u8) bool {
        for (self.allowed) |p| if (std.mem.eql(u8, p, phone)) return true;
        return false;
    }
};

fn readAll(io: std.Io, a: std.mem.Allocator, d: std.Io.Dir, name: []const u8) Error![]u8 {
    return d.readFileAlloc(io, name, a, .limited(1 << 26)) catch |e| switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.BadPack,
    };
}

fn parsePacked(body: []u8, expected_kind: u16) Error!Packed {
    if (body.len < 32) return error.BadPack;
    if (!std.mem.eql(u8, body[0..4], magic)) return error.BadPack;
    const kind = std.mem.readInt(u16, body[4..6], .little);
    const version = std.mem.readInt(u16, body[6..8], .little);
    const count = std.mem.readInt(u32, body[8..12], .little);
    const aux_len = std.mem.readInt(u32, body[12..16], .little);
    const data_off = std.mem.readInt(u32, body[16..20], .little);
    const data_len = std.mem.readInt(u32, body[20..24], .little);
    const index_off = std.mem.readInt(u32, body[24..28], .little);
    const file_len = std.mem.readInt(u32, body[28..32], .little);
    if (kind != expected_kind or version != table_version or count == 0) return error.BadPack;
    if (@as(u64, data_off) != 32 + @as(u64, aux_len)) return error.BadPack;
    if (@as(u64, index_off) != @as(u64, data_off) + data_len) return error.BadPack;
    if (@as(usize, file_len) != body.len) return error.BadPack;
    if (@as(u64, file_len) != @as(u64, index_off) + @as(u64, count) * 12) return error.BadPack;
    return .{ .body = body, .kind = kind, .count = count, .aux_len = aux_len, .data_off = data_off, .data_len = data_len, .index_off = index_off };
}

fn validatePronRecord(p: *const Packed, e: Entry) Error!void {
    const rec = p.record(e);
    if (rec.len < 1) return error.BadPack;
    const n = rec[0];
    if (n == 0 or n > max_hypotheses) return error.BadPack;
    var off: usize = 1;
    var h: usize = 0;
    while (h < n) : (h += 1) {
        if (off + 6 > rec.len) return error.BadPack;
        const len = std.mem.readInt(u16, rec[off + 4 ..][0..2], .little);
        off += 6;
        if (off + len > rec.len) return error.BadPack;
        const text = rec[off..][0..len];
        off += len;
        if (text.len == 0 or !std.unicode.utf8ValidateSlice(text)) return error.BadPack;
        var tokens = std.mem.splitScalar(u8, text, ' ');
        var phones: usize = 0;
        while (tokens.next()) |token| {
            if (token.len == 0) return error.BadPack;
            phones += 1;
        }
        if (phones > max_phones_per_hypothesis) return error.BadPack;
    }
    if (off != rec.len) return error.BadPack;
}

// ── word: `generated()` ──

/// The reference's `generated(han_word)` for a tokenized, simplified Han word: at most two phone strings, best
/// first, from per-syllable hypotheses composed in the order the table's weights rank them. `out`'s existing
/// items are left alone; the appended `Pron`s' `phones` are allocated with `a` and freed by the caller with it.
pub fn word(t: *const Table, a: std.mem.Allocator, han_word: []const u8, out: *std.ArrayList(Pron)) WordError!void {
    var readings: std.ArrayList([]const u8) = .empty;
    defer readings.deinit(a);
    {
        var view = std.unicode.Utf8View.init(han_word) catch return error.UncoveredGraphemes;
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            const reading = t.chars.findCp(cp) orelse return error.UncoveredGraphemes;
            var rv = std.unicode.Utf8View.init(reading) catch return error.UncoveredGraphemes;
            var ri = rv.iterator();
            while (ri.nextCodepoint()) |rc| if (!t.isGrapheme(rc)) return error.UncoveredGraphemes;
            readings.append(a, reading) catch return error.OutOfMemory;
        }
    }
    if (readings.items.len == 0) return error.UncoveredGraphemes;

    var current: std.ArrayList(Pron) = .empty;
    var current_owned = true;
    defer if (current_owned) freeProns(a, &current);
    current.append(a, .{ .phones = &.{}, .score = 0 }) catch return error.OutOfMemory;

    var block: [max_hypotheses][max_phones_per_hypothesis][]const u8 = undefined;
    var hyps: [max_hypotheses]Pron = undefined;
    for (readings.items) |reading| {
        const record = t.syll.find(reading) orelse return error.NoPronunciation;
        const n = try parseProns(record, &block, &hyps);

        var next: std.ArrayList(Pron) = .empty;
        errdefer freeProns(a, &next);
        for (current.items) |p| {
            for (hyps[0..n]) |h| {
                const phones = a.alloc([]const u8, p.phones.len + h.phones.len) catch return error.OutOfMemory;
                @memcpy(phones[0..p.phones.len], p.phones);
                @memcpy(phones[p.phones.len..], h.phones);
                next.append(a, .{ .phones = phones, .score = p.score + h.score }) catch {
                    a.free(phones);
                    return error.OutOfMemory;
                };
            }
        }
        freeProns(a, &current);
        current_owned = false;
        sortStable(next.items);
        dedup(a, &next);
        if (next.items.len > max_hypotheses) {
            for (next.items[max_hypotheses..]) |p| a.free(p.phones);
            next.shrinkRetainingCapacity(max_hypotheses);
        }
        current = next;
        current_owned = true;
    }

    for (current.items) |p| for (p.phones) |phone| if (!t.hasPhone(phone)) return error.OutsideInventory;

    out.appendSlice(a, current.items) catch return error.OutOfMemory;
    current_owned = false;
    current.deinit(a);
    current = .empty;
}

fn parseProns(rec: []const u8, block: *[max_hypotheses][max_phones_per_hypothesis][]const u8, hyps: *[max_hypotheses]Pron) error{BadPack}!usize {
    if (rec.len < 1) return error.BadPack;
    const n = rec[0];
    if (n == 0 or n > max_hypotheses) return error.BadPack;
    var off: usize = 1;
    var h: usize = 0;
    while (h < n) : (h += 1) {
        if (off + 6 > rec.len) return error.BadPack;
        const bits = std.mem.readInt(u32, rec[off..][0..4], .little);
        const score: f32 = @bitCast(bits);
        const len = std.mem.readInt(u16, rec[off + 4 ..][0..2], .little);
        off += 6;
        if (off + len > rec.len) return error.BadPack;
        const text = rec[off..][0..len];
        off += len;
        var tokens = std.mem.splitScalar(u8, text, ' ');
        var count: usize = 0;
        while (tokens.next()) |token| {
            if (count == max_phones_per_hypothesis or token.len == 0) return error.BadPack;
            block[h][count] = token;
            count += 1;
        }
        if (count == 0) return error.BadPack;
        hyps[h] = .{ .phones = block[h][0..count], .score = score };
    }
    if (off != rec.len) return error.BadPack;
    return n;
}

fn freeProns(a: std.mem.Allocator, list: *std.ArrayList(Pron)) void {
    for (list.items) |p| if (p.phones.len != 0) a.free(p.phones);
    list.deinit(a);
    list.* = .empty;
}

fn sortStable(items: []Pron) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const x = items[i];
        var j = i;
        while (j > 0 and items[j - 1].score > x.score) : (j -= 1) items[j] = items[j - 1];
        items[j] = x;
    }
}

fn samePhones(a: []const []const u8, b: []const []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (!std.mem.eql(u8, x, y)) return false;
    return true;
}

/// Drop duplicates by phone string, keeping the first (cheapest, the list is sorted) — `unique=True` of
/// `pynini.shortestpath` (`mfa_lite/__init__.py:113-134`).
fn dedup(a: std.mem.Allocator, list: *std.ArrayList(Pron)) void {
    var w: usize = 0;
    var r: usize = 0;
    while (r < list.items.len) : (r += 1) {
        var dup = false;
        for (list.items[0..w]) |kept| if (samePhones(kept.phones, list.items[r].phones)) {
            dup = true;
            break;
        };
        if (dup) {
            a.free(list.items[r].phones);
            continue;
        }
        list.items[w] = list.items[r];
        w += 1;
    }
    list.shrinkRetainingCapacity(w);
}

// ── syllable: `pinyin_phones`' FST fallback ──

/// The reference's fallback for a toneless pinyin syllable the dictionary table lacks (`frontend.py:96-111`):
/// the syllable's phones with `tone` written on the nucleus. `toneless` is the base the reference builds
/// (`num.rstrip('012345')`, `v`/`u:` already `ü`), `tone` 1-5 (0 is the reference's neutral `5`). Appended
/// strings are allocated with `a`; the caller owns and frees them.
pub fn syllable(t: *const Table, a: std.mem.Allocator, toneless: []const u8, tone_in: u8, out: *std.ArrayList([]const u8)) SyllableError!void {
    var tone = tone_in;
    if (tone == 0) tone = 5;
    if (tone > 5) return error.BadTone;
    const acc = try accent1(a, toneless);
    defer a.free(acc);
    if (!allGraphemes(t, acc)) return error.Unreadable;
    const rec = t.syll.find(acc) orelse return error.Unreadable;
    var block: [max_hypotheses][max_phones_per_hypothesis][]const u8 = undefined;
    var hyps: [max_hypotheses]Pron = undefined;
    const n = try parseProns(rec, &block, &hyps);
    if (n == 0) return error.Unreadable;

    var phones: std.ArrayList([]const u8) = .empty;
    defer freeStrings(a, &phones);
    for (hyps[0].phones) |p| phones.append(a, try stripTone(a, p)) catch return error.OutOfMemory;

    var nucleus: ?usize = null;
    for (phones.items, 0..) |p, i| if (canTakeMark(t, p)) {
        nucleus = i;
    };
    const k = nucleus orelse return error.NoNucleus;

    var fixed: std.ArrayList([]const u8) = .empty;
    var fixed_owned = true;
    errdefer if (fixed_owned) freeStrings(a, &fixed);
    for (phones.items, 0..) |p, i| {
        if (i != k) {
            fixed.append(a, a.dupe(u8, p) catch return error.OutOfMemory) catch return error.OutOfMemory;
        } else if (tone == 5) {
            try neutralPhone(t, a, p, toneless, &fixed);
        } else {
            const bytes = std.mem.concat(a, u8, &.{ p, marks[tone - 1] }) catch return error.OutOfMemory;
            fixed.append(a, bytes) catch {
                a.free(bytes);
                return error.OutOfMemory;
            };
        }
    }
    for (fixed.items) |p| if (!t.hasPhone(p)) return error.OutsideInventory;
    out.appendSlice(a, fixed.items) catch return error.OutOfMemory;
    fixed_owned = false;
    fixed.deinit(a);
}

fn freeStrings(a: std.mem.Allocator, list: *std.ArrayList([]const u8)) void {
    for (list.items) |s| a.free(s);
    list.deinit(a);
    list.* = .empty;
}

fn allGraphemes(t: *const Table, s: []const u8) bool {
    var v = std.unicode.Utf8View.init(s) catch return false;
    var it = v.iterator();
    while (it.nextCodepoint()) |cp| if (!t.isGrapheme(cp)) return false;
    return true;
}

fn canTakeMark(t: *const Table, phone: []const u8) bool {
    var buf: [64]u8 = undefined;
    for (marks) |m| {
        if (phone.len + m.len > buf.len) continue;
        @memcpy(buf[0..phone.len], phone);
        @memcpy(buf[phone.len..][0..m.len], m);
        if (t.hasPhone(buf[0 .. phone.len + m.len])) return true;
    }
    return false;
}

/// `frontend.py:106-109`: the neutral tone's phone (`o` before a final `e` is `ə`) and the first of plain,
/// `˩`, `˧` the inventory has, else `˥` appended.
fn neutralPhone(t: *const Table, a: std.mem.Allocator, phone: []const u8, toneless: []const u8, out: *std.ArrayList([]const u8)) SyllableError!void {
    const p: []const u8 = if (std.mem.eql(u8, phone, "o") and std.mem.endsWith(u8, toneless, "e")) "ə" else phone;
    if (t.hasPhone(p)) return dupeInto(a, out, p);
    var buf: [64]u8 = undefined;
    for ([_][]const u8{ "˩", "˧" }) |mark| {
        if (p.len + mark.len > buf.len) return error.OutsideInventory;
        @memcpy(buf[0..p.len], p);
        @memcpy(buf[p.len..][0..mark.len], mark);
        if (t.hasPhone(buf[0 .. p.len + mark.len])) return dupeInto(a, out, buf[0 .. p.len + mark.len]);
    }
    if (p.len + "˥".len > buf.len) return error.OutsideInventory;
    @memcpy(buf[0..p.len], p);
    @memcpy(buf[p.len..][0.."˥".len], "˥");
    return dupeInto(a, out, buf[0 .. p.len + "˥".len]);
}

fn dupeInto(a: std.mem.Allocator, out: *std.ArrayList([]const u8), s: []const u8) SyllableError!void {
    const bytes = a.dupe(u8, s) catch return error.OutOfMemory;
    out.append(a, bytes) catch {
        a.free(bytes);
        return error.OutOfMemory;
    };
}

fn stripTone(a: std.mem.Allocator, phone: []const u8) SyllableError![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var it = std.unicode.Utf8View.initUnchecked(phone).iterator();
    while (it.nextCodepoint()) |cp| {
        if (inSet(tone_letters, cp)) continue;
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(cp, &buf) catch return error.Unreadable;
        out.appendSlice(a, buf[0..@as(usize, len)]) catch return error.OutOfMemory;
    }
    if (out.items.len == 0) return error.Unreadable;
    return out.toOwnedSlice(a) catch return error.OutOfMemory;
}

/// `transcriptions.py:198-240` (`numbered_syllable_to_accented` with tone 1) after `frontend.py:94` lower-cases:
/// `ü` and `v` are the same vowel; a syllable without a vowel is returned as it was (with the tone digit, which
/// the grapheme check then refuses); otherwise the mark goes on `a`, else `e`, else `o`, else the last vowel.
fn accent1(a: std.mem.Allocator, toneless: []const u8) SyllableError![]u8 {
    var norm: std.ArrayList(u8) = .empty;
    defer norm.deinit(a);
    var vform: std.ArrayList(u8) = .empty;
    defer vform.deinit(a);
    var it = std.unicode.Utf8View.init(toneless) catch return error.Unreadable;
    var iter = it.iterator();
    while (iter.nextCodepoint()) |raw| {
        const cp = lowerCp(raw);
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(if (cp == 'v') @as(u21, 'ü') else cp, &buf) catch return error.Unreadable;
        norm.appendSlice(a, buf[0..@as(usize, len)]) catch return error.OutOfMemory;
        const vlen = std.unicode.utf8Encode(if (cp == 'ü') @as(u21, 'v') else cp, &buf) catch return error.Unreadable;
        vform.appendSlice(a, buf[0..@as(usize, vlen)]) catch return error.OutOfMemory;
    }
    var has_vowel = false;
    var it2 = std.unicode.Utf8View.initUnchecked(norm.items).iterator();
    while (it2.nextCodepoint()) |cp| if (isVowelCp(cp)) {
        has_vowel = true;
    };
    if (!has_vowel) {
        vform.append(a, '1') catch return error.OutOfMemory;
        return vform.toOwnedSlice(a) catch return error.OutOfMemory;
    }
    const target: u21 = if (hasCp(norm.items, 'a')) 'a' else if (hasCp(norm.items, 'e')) 'e' else if (hasCp(norm.items, 'o')) 'o' else lastVowel(norm.items);
    const accented: u21 = switch (target) {
        'a' => 'ā',
        'e' => 'ē',
        'i' => 'ī',
        'o' => 'ō',
        'u' => 'ū',
        else => 'ǖ',
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var it3 = std.unicode.Utf8View.initUnchecked(norm.items).iterator();
    while (it3.nextCodepoint()) |cp| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(if (cp == target) accented else cp, &buf) catch return error.Unreadable;
        out.appendSlice(a, buf[0..@as(usize, len)]) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(a) catch return error.OutOfMemory;
}

fn isVowelCp(cp: u21) bool {
    return cp == 'a' or cp == 'e' or cp == 'i' or cp == 'o' or cp == 'u' or cp == 'ü';
}

fn inSet(set: []const u8, cp: u21) bool {
    var it = std.unicode.Utf8View.initUnchecked(set).iterator();
    while (it.nextCodepoint()) |c| if (c == cp) return true;
    return false;
}

fn hasCp(s: []const u8, needle: u21) bool {
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    while (it.nextCodepoint()) |cp| if (cp == needle) return true;
    return false;
}

fn lastVowel(s: []const u8) u21 {
    var last: u21 = 'a';
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    while (it.nextCodepoint()) |cp| if (isVowelCp(cp)) {
        last = cp;
    };
    return last;
}

fn lowerCp(cp: u21) u21 {
    if (cp >= 'A' and cp <= 'Z') return cp + ('a' - 'A');
    if (cp < 0x80) return cp;
    var i: usize = 0;
    var it = std.unicode.Utf8View.initUnchecked(upper_accented).iterator();
    while (it.nextCodepoint()) |u| : (i += 1) {
        if (u == cp) {
            var j: usize = 0;
            var lit = std.unicode.Utf8View.initUnchecked(lower_accented).iterator();
            while (lit.nextCodepoint()) |l| : (j += 1) if (j == i) return l;
            break;
        }
    }
    return cp;
}

fn isUpperAccented(cp: u21) bool {
    var it = std.unicode.Utf8View.initUnchecked(upper_accented).iterator();
    while (it.nextCodepoint()) |u| if (u == cp) return true;
    return false;
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 g2p_zh: tone-1 accenting mirrors dragonmapper" {
    const a = testing.allocator;
    const cases = [_][2][]const u8{
        .{ "ma", "mā" },
        .{ "de", "dē" },
        .{ "er", "ēr" },
        .{ "nv", "nǖ" },
        .{ "lü", "lǖ" },
        .{ "nüe", "nüē" },
        .{ "lve", "lüē" },
        .{ "uang", "uāng" },
        .{ "wei", "wēi" },
        .{ "r", "r1" },
        .{ "ng", "ng1" },
        .{ "MA", "mā" },
        .{ "ü", "ǖ" },
    };
    for (cases) |case| {
        const got = try accent1(a, case[0]);
        defer a.free(got);
        try testing.expectEqualStrings(case[1], got);
    }
}

test "tts_bluemagpie_v2 g2p_zh: tone stripping removes only the tone letters" {
    const a = testing.allocator;
    const got = try stripTone(a, "tɕʰa˧˥");
    defer a.free(got);
    try testing.expectEqualStrings("tɕʰa", got);
    const plain = try stripTone(a, "ʂ");
    defer a.free(plain);
    try testing.expectEqualStrings("ʂ", plain);
}

fn appendText(a: std.mem.Allocator, data: *std.ArrayList(u8), index: *std.ArrayList(u8), key: []const u8, rec: []const u8) !void {
    var e: [12]u8 = undefined;
    std.mem.writeInt(u32, e[0..4], @intCast(data.items.len), .little);
    try data.appendSlice(a, key);
    std.mem.writeInt(u32, e[6..10], @intCast(data.items.len), .little);
    try data.appendSlice(a, rec);
    std.mem.writeInt(u16, e[4..6], @intCast(key.len), .little);
    std.mem.writeInt(u16, e[10..12], @intCast(rec.len), .little);
    try index.appendSlice(a, &e);
}

fn writeHeader(hdr: *[32]u8, kind: u16, count: u32, aux_len: u32, data_len: u32, entries: u32) void {
    @memcpy(hdr[0..4], "G2Z1");
    std.mem.writeInt(u16, hdr[4..6], kind, .little);
    std.mem.writeInt(u16, hdr[6..8], table_version, .little);
    std.mem.writeInt(u32, hdr[8..12], count, .little);
    std.mem.writeInt(u32, hdr[12..16], aux_len, .little);
    std.mem.writeInt(u32, hdr[16..20], 32 + aux_len, .little);
    std.mem.writeInt(u32, hdr[20..24], data_len, .little);
    std.mem.writeInt(u32, hdr[24..28], 32 + aux_len + data_len, .little);
    std.mem.writeInt(u32, hdr[28..32], 32 + aux_len + data_len + entries * 12, .little);
}

/// A minimal pack: one syllable, three characters. Enough to drive every `word`/`syllable` refusal without a
/// fixture, and the bad-header test truncates it.
fn writeMiniPack(d: std.Io.Dir, io: std.Io) !void {
    const a = testing.allocator;
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    var rec: [1 + 6 + 3]u8 = undefined;
    rec[0] = 1;
    std.mem.writeInt(u32, rec[1..5], @bitCast(@as(f32, 0)), .little);
    std.mem.writeInt(u16, rec[5..7], 3, .little);
    @memcpy(rec[7..10], "m a");
    try appendText(a, &data, &index, "ma", &rec);
    const aux = "\x04\x00maz'" ++ "m a a˥ ˥";
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var hdr: [32]u8 = undefined;
    writeHeader(&hdr, kind_syllable, 1, aux.len, @intCast(data.items.len), 1);
    try out.appendSlice(a, &hdr);
    try out.appendSlice(a, aux);
    try out.appendSlice(a, data.items);
    try out.appendSlice(a, index.items);
    try d.writeFile(io, .{ .sub_path = "g2p_zh_syllables.bin", .data = out.items });

    // Y -> ma, X -> zzz (a grapheme-clean syllable the table lacks), Z -> ń (not in the grapheme set)
    const chars = [_][2][]const u8{ .{ "X", "zzz" }, .{ "Y", "ma" }, .{ "Z", "ń" } };
    data.clearRetainingCapacity();
    index.clearRetainingCapacity();
    for (chars) |entry| {
        var lenb: [2]u8 = undefined;
        std.mem.writeInt(u16, &lenb, @intCast(entry[1].len), .little);
        const off: u32 = @intCast(data.items.len);
        try data.appendSlice(a, &lenb);
        try data.appendSlice(a, entry[1]);
        var e: [12]u8 = undefined;
        std.mem.writeInt(u32, e[0..4], entry[0][0], .little);
        std.mem.writeInt(u32, e[4..8], off, .little);
        std.mem.writeInt(u16, e[8..10], @intCast(2 + entry[1].len), .little);
        std.mem.writeInt(u16, e[10..12], 0, .little);
        try index.appendSlice(a, &e);
    }
    out.clearRetainingCapacity();
    writeHeader(&hdr, kind_character, 3, 0, @intCast(data.items.len), 3);
    try out.appendSlice(a, &hdr);
    try out.appendSlice(a, data.items);
    try out.appendSlice(a, index.items);
    try d.writeFile(io, .{ .sub_path = "g2p_zh_chars.bin", .data = out.items });
}

test "tts_bluemagpie_v2 g2p_zh: a truncated or foreign file is a named error" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "g2p_zh_syllables.bin", .data = "G2Z1" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "g2p_zh_chars.bin", .data = "G2Z1" });
    try testing.expectError(error.BadPack, Table.loadIn(testing.allocator, std.testing.io, tmp.dir));
}

test "tts_bluemagpie_v2 g2p_zh: the three refusals of a word, and a good one" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeMiniPack(tmp.dir, std.testing.io);
    var t = try Table.loadIn(a, std.testing.io, tmp.dir);
    defer t.deinit();
    try testing.expectEqual(@as(usize, 4), t.allowed.len);

    var out: std.ArrayList(Pron) = .empty;
    defer {
        for (out.items) |p| a.free(p.phones);
        out.deinit(a);
    }
    try word(&t, a, "Y", &out);
    try testing.expectEqual(@as(usize, 1), out.items.len);
    try testing.expectEqual(@as(usize, 2), out.items[0].phones.len);
    try testing.expectEqualStrings("m", out.items[0].phones[0]);
    try testing.expectEqualStrings("a", out.items[0].phones[1]);

    for (out.items) |p| a.free(p.phones);
    out.clearRetainingCapacity();
    try testing.expectError(error.UncoveredGraphemes, word(&t, a, "Z", &out)); // reading outside the graphemes
    try testing.expectError(error.UncoveredGraphemes, word(&t, a, "W", &out)); // character outside the pinyin table
    try testing.expectError(error.NoPronunciation, word(&t, a, "X", &out)); // syllable with no hypothesis
}

test "tts_bluemagpie_v2 g2p_zh: a syllable outside the table is a named error" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeMiniPack(tmp.dir, std.testing.io);
    var t = try Table.loadIn(a, std.testing.io, tmp.dir);
    defer t.deinit();
    var out: std.ArrayList([]const u8) = .empty;
    defer {
        for (out.items) |p| a.free(p);
        out.deinit(a);
    }
    try testing.expectError(error.Unreadable, syllable(&t, a, "biang", 2, &out));
    try testing.expectError(error.BadTone, syllable(&t, a, "ma", 6, &out));
}

// ── fixtures ──

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn packDir() ?[]const u8 {
    const z = getenv("BLUEMAGPIE_V2_G2P_ZH_PACK") orelse return null;
    return std.mem.span(z);
}

fn objectGet(v: std.json.Value, key: []const u8) ?std.json.Value {
    return switch (v) {
        .object => |o| o.get(key),
        else => null,
    };
}

fn intAt(v: std.json.Value, key: []const u8) !i64 {
    return switch (try fixture.Fixture.at(v, key)) {
        .integer => |i| i,
        else => error.BadFixture,
    };
}

fn stringAt(v: std.json.Value, key: []const u8) ![]const u8 {
    return switch (try fixture.Fixture.at(v, key)) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn listStrings(a: std.mem.Allocator, items: []const std.json.Value) ![]const []const u8 {
    const out = try a.alloc([]const u8, items.len);
    for (items, 0..) |item, i| out[i] = switch (item) {
        .string => |s| s,
        else => return error.BadFixture,
    };
    return out;
}

fn pronList(a: std.mem.Allocator, v: std.json.Value) ![]const []const []const u8 {
    const items = switch (v) {
        .array => |items| items.items,
        else => return error.BadFixture,
    };
    const out = try a.alloc([]const []const u8, items.len);
    for (items, 0..) |item, i| out[i] = try listStrings(a, switch (item) {
        .array => |in| in.items,
        else => return error.BadFixture,
    });
    return out;
}

fn freePronList(a: std.mem.Allocator, list: []const []const []const u8) void {
    for (list) |phones| a.free(phones);
    a.free(list);
}

fn printPhones(phones: []const []const u8) void {
    std.debug.print("[", .{});
    for (phones, 0..) |p, i| std.debug.print("{s}{s}", .{ if (i == 0) "" else ", ", p });
    std.debug.print("]", .{});
}

fn freePronsForTest(a: std.mem.Allocator, out: *std.ArrayList(Pron)) void {
    for (out.items) |p| a.free(p.phones);
    out.deinit(a);
}

test "tts_bluemagpie_v2 g2p_zh: every word is the table's composition and the difference sets are the recorded ones" {
    const path = fixture.fixturePath("G2P_ZH") orelse return error.SkipZigTest;
    const dir = packDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try fixture.Fixture.open(a, path);
    defer fx.deinit();
    var t = try Table.load(a, dir);
    defer t.deinit();
    const words = try fx.list(null, "words");
    try testing.expect(words.len >= 1200);
    const spaces = try listStrings(a, try fx.list(null, "differences"));
    defer a.free(spaces);
    const plain_spaces = try listStrings(a, try fx.list(null, "plain_differences"));
    defer a.free(plain_spaces);

    var our_plain: std.ArrayList([]const u8) = .empty;
    defer our_plain.deinit(a);
    var our_spaces: std.ArrayList([]const u8) = .empty;
    defer our_spaces.deinit(a);
    var plain: usize = 0;
    var apostrophe: usize = 0;
    for (words) |v| {
        const pinyin = try stringAt(v, "pinyin");
        const han = try stringAt(v, "simplified");
        const expected = try pronList(a, try fixture.Fixture.at(v, "prons"));
        defer freePronList(a, expected);
        const composed = try pronList(a, try fixture.Fixture.at(v, "composed"));
        defer freePronList(a, composed);
        var out: std.ArrayList(Pron) = .empty;
        defer freePronsForTest(a, &out);
        word(&t, a, han, &out) catch |e| {
            std.debug.print("g2p_zh: {s} ({s}) failed: {s}\n", .{ han, pinyin, @errorName(e) });
            return e;
        };
        if (out.items.len != composed.len) {
            std.debug.print("g2p_zh: {s} ({s}) has {d} hypotheses, the table's composition {d}\n", .{ han, pinyin, out.items.len, composed.len });
            return error.TestUnexpectedResult;
        }
        for (out.items, composed) |got, want| {
            if (samePhones(got.phones, want)) continue;
            std.debug.print("g2p_zh: {s} ({s}) phones ", .{ han, pinyin });
            printPhones(got.phones);
            std.debug.print(", the table's composition ", .{});
            printPhones(want);
            std.debug.print("\n", .{});
            return error.TestUnexpectedResult;
        }
        if (expected.len == 0) return error.BadFixture;
        const ours = if (out.items.len == 0) &.{} else out.items[0].phones;
        const differs = !samePhones(ours, expected[0]);
        if (std.mem.indexOfScalar(u8, pinyin, '\'') == null) {
            plain += 1;
            if (differs) our_plain.append(a, han) catch return error.OutOfMemory;
        } else {
            apostrophe += 1;
            if (differs) our_spaces.append(a, han) catch return error.OutOfMemory;
        }
    }
    try testing.expect(plain >= 1000);
    try testing.expect(apostrophe >= 200);
    try expectSameSet(a, plain_spaces, our_plain.items, "plain");
    try expectSameSet(a, spaces, our_spaces.items, "apostrophe");
    std.debug.print("g2p_zh: {d} plain, {d} with an apostrophe; {d} + {d} top-1 differences\n", .{ plain, apostrophe, our_plain.items.len, our_spaces.items.len });
}

/// The recorded difference list and the live one are the same multiset: a regression in either direction fails.
fn expectSameSet(a: std.mem.Allocator, recorded: []const []const u8, live: []const []const u8, what: []const u8) !void {
    try testing.expectEqual(recorded.len, live.len);
    const tmp = try a.alloc([]const u8, recorded.len);
    defer a.free(tmp);
    @memcpy(tmp, recorded);
    std.mem.sort([]const u8, tmp, {}, lessThanString);
    const live_sorted = try a.alloc([]const u8, live.len);
    defer a.free(live_sorted);
    @memcpy(live_sorted, live);
    std.mem.sort([]const u8, live_sorted, {}, lessThanString);
    for (tmp, live_sorted) |want, got| {
        if (std.mem.eql(u8, want, got)) continue;
        std.debug.print("g2p_zh: {s} differences record {s}, live result {s}\n", .{ what, want, got });
        return error.TestUnexpectedResult;
    }
}

fn lessThanString(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

test "tts_bluemagpie_v2 g2p_zh: every syllable and tone is the reference's" {
    const path = fixture.fixturePath("G2P_ZH") orelse return error.SkipZigTest;
    const dir = packDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try fixture.Fixture.open(a, path);
    defer fx.deinit();
    var t = try Table.load(a, dir);
    defer t.deinit();
    const cases = try fx.list(null, "syllables");
    try testing.expect(cases.len > 1000);
    var ok: usize = 0;
    var refused: usize = 0;
    for (cases) |v| {
        const base = try stringAt(v, "base");
        const tone: u8 = @intCast(try intAt(v, "tone"));
        var out: std.ArrayList([]const u8) = .empty;
        defer {
            for (out.items) |p| a.free(p);
            out.deinit(a);
        }
        if (objectGet(v, "refusal")) |refusal_value| {
            const want = switch (refusal_value) {
                .string => |s| s,
                else => return error.BadFixture,
            };
            const expected: anyerror = if (std.mem.eql(u8, want, "Unreadable")) error.Unreadable else if (std.mem.eql(u8, want, "NoNucleus")) error.NoNucleus else if (std.mem.eql(u8, want, "OutsideInventory")) error.OutsideInventory else return error.BadFixture;
            try testing.expectError(expected, syllable(&t, a, base, tone, &out));
            refused += 1;
            continue;
        }
        const want = try listStrings(a, switch (try fixture.Fixture.at(v, "phones")) {
            .array => |in| in.items,
            else => return error.BadFixture,
        });
        defer a.free(want);
        syllable(&t, a, base, tone, &out) catch |e| {
            std.debug.print("g2p_zh: syllable {s}/{d} failed: {s}\n", .{ base, tone, @errorName(e) });
            return e;
        };
        if (!samePhones(out.items, want)) {
            std.debug.print("g2p_zh: syllable {s}/{d} phones ", .{ base, tone });
            printPhones(out.items);
            std.debug.print(", the reference ", .{});
            printPhones(want);
            std.debug.print("\n", .{});
            return error.TestUnexpectedResult;
        }
        ok += 1;
    }
    std.debug.print("g2p_zh: {d} syllables matched, {d} refused as the reference refused\n", .{ ok, refused });
}

test "tts_bluemagpie_v2 g2p_zh: the fixture's refusals are refused by name" {
    const path = fixture.fixturePath("G2P_ZH") orelse return error.SkipZigTest;
    const dir = packDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try fixture.Fixture.open(a, path);
    defer fx.deinit();
    var t = try Table.load(a, dir);
    defer t.deinit();
    const refusals = try fx.list(null, "refusals");
    try testing.expect(refusals.len >= 2);
    for (refusals) |v| {
        const han = try stringAt(v, "han");
        const reason = try stringAt(v, "reason");
        const expected: anyerror = if (std.mem.eql(u8, reason, "G2P_uncovered_graphemes"))
            error.UncoveredGraphemes
        else if (std.mem.eql(u8, reason, "G2P_no_pronunciation"))
            error.NoPronunciation
        else
            return error.BadFixture;
        var out: std.ArrayList(Pron) = .empty;
        defer freePronsForTest(a, &out);
        try testing.expectError(expected, word(&t, a, han, &out));
    }
}
