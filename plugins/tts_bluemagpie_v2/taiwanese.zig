//! Taiwanese (Tâi-lô) as the phone path of BlueMagpie-TTS V2 reads it: a syllable -> its `nan_u*` rows, and a
//! text (+ spans, word boundaries, description) -> the syllables, sandhi joins, rows, unknown characters and
//! accent words. Pure Zig with no MLX: every table is a file of the pack, built by `tools/pack_taiwanese.py`.
//!
//! The reference, in this order: `nan/tl_phones.py:12-73` (the symbol set, the rows it builds into, the tone
//! rules and the sandhi rows), `nan/tailo_text.py:9-46` (the user's Tâi-lô -> syllables with tone digits, and the
//! hyphen joins), `nan/tl_front.py:17-85` (Han stretches -> Tâi-lô: the caller's `{台:...}` readings, the
//! hand-written Mandarin-word map, the reading table; the written-Taiwanese switch), `nan/tl_words.py:14-27` (the
//! word list that says which syllables sit inside a word), `nan/accent.py:11-37` (the two general accent rules),
//! `nan/accent_region.py:20-100` (the place named in the description, its readings, the accent words), and the
//! engine glue `renderer-v5/engine.py:523-559` (`tl_links`) and `:597-607` (`place_readings`).
//!
//! Shapes, as the reference builds them: a group is `(a, b, [syllables])` in text order with byte spans (the
//! reference uses code-point indices; the plugin's contract is byte offsets, and every index below is converted at
//! the boundary); `links[group][syllable]` is the reference's `joined` flag (tl_phones.symbols_of's `link`);
//! `rows[group][syllable]` is the rows of its symbols in symbol order; `unknown` is every Han character without a
//! reading, in text order; `description` is the description the model gets, with the place replaced by the accent
//! words. `translate` is the reference's `tw_text` cache (`engine.py:506-521`) with the network server removed: a
//! sentence the cache does not have is `error.NoTranslation`, never a connection and never a fallback rewrite; it
//! returns a new string for every input (the caller frees it). `run` refuses a text the front end reads nothing of
//! with `error.NoReading` (the engine raises Unsupported there); the characters it did not know are lost with it.

const std = @import("std");
const fixture = @import("fixture.zig");
const ods = @import("taiwanese_ods.zig");

pub const Error = error{ OutOfMemory, BadTable, BadSpan, BadUtf8, NoReading, NoTranslation };

// ── the phone set (nan/tl_phones.py:19-30) ──

const INITIALS = [_][]const u8{ "p", "ph", "b", "m", "t", "th", "n", "l", "k", "kh", "g", "ng", "h", "ts", "tsh", "s", "j" };
const VOWELS = [_][]const u8{ "a", "e", "i", "o", "u", "oo" };
const TONES = "1234578";
const CODAS = [_][]const u8{ "m", "n", "ng", "p", "t", "k", "h" };

/// The tokens `_parts` (tl_phones.py:32-60) tries at each position, in its order.
const TOKENS = [_][]const u8{ "oo", "ng", "a", "e", "i", "o", "u", "m", "n", "p", "t", "k", "h" };

/// `tailo_text.split` (tailo_text.py:31-38) tries the initials in this order, longest first among the conflicts
/// (tsh before ts, th before t, kh before k).
const SPLIT_INITIALS = [_][]const u8{ "tsh", "ph", "th", "kh", "ts", "ng", "p", "b", "m", "t", "n", "l", "k", "g", "h", "s", "j" };

/// `BASE = 200` and the two runs (tl_phones.py:20-24): 122 plain rows at 200, 98 sandhi rows at 322.
pub const row_base: u16 = 200;
pub const plain_rows: u16 = 122;
pub const sandhi_base: u16 = 322;

pub const Kind = enum { initial, vowel, coda, syllabic };

/// One symbol of a syllable: the row it goes to and its name (`tl_a1`, `tl_a1s`, `tl_nc`, ...).
pub const Part = struct {
    kind: Kind,
    name: [10]u8 = undefined,
    len: u8 = 0,
    row: u16 = 0,

    pub fn slice(p: *const Part) []const u8 {
        return p.name[0..p.len];
    }
};

pub const Phones = struct {
    parts: [6]Part = undefined,
    len: u8 = 0,

    pub fn slice(p: *const Phones) []const Part {
        return p.parts[0..p.len];
    }
};

/// `nan_u%03d` of a row number (200 .. 419). No formatter: this runs once per symbol of every request.
pub fn rowId(row: u16, buf: *[8]u8) []const u8 {
    buf[0] = 'n';
    buf[1] = 'a';
    buf[2] = 'n';
    buf[3] = '_';
    buf[4] = 'u';
    buf[5] = '0' + @as(u8, @intCast(row / 100));
    buf[6] = '0' + @as(u8, @intCast((row / 10) % 10));
    buf[7] = '0' + @as(u8, @intCast(row % 10));
    return buf[0..8];
}

/// The name of a symbol, assembled from its pieces (`tl_`, the vowel, `~`, the tone, `s`).
fn partName(p: *Part, pieces: []const []const u8) bool {
    var n: usize = 0;
    for (pieces) |s| {
        if (n + s.len > p.name.len) return false;
        @memcpy(p.name[n..][0..s.len], s);
        n += s.len;
    }
    p.len = @intCast(n);
    return true;
}

const Seg = struct { kind: Kind, text: []const u8 };
const Split = struct { ini: []const u8, seg: [5]Seg, nseg: u8, tone: []const u8, nasal: bool };

/// `tailo_text.split` with the syllabic nasal kept whole (tl_phones.py:27-30).
fn split(syl: []const u8) struct { ini: []const u8, fin: []const u8, tone: []const u8 } {
    var k = syl.len;
    while (k > 0 and syl[k - 1] >= '0' and syl[k - 1] <= '9') k -= 1;
    const base = syl[0..k];
    if (std.mem.eql(u8, base, "ng") or std.mem.eql(u8, base, "m")) {
        return .{ .ini = base[0..0], .fin = base, .tone = syl[k..] };
    }
    for (SPLIT_INITIALS) |ini| {
        if (base.len > ini.len and std.mem.startsWith(u8, base, ini)) {
            return .{ .ini = base[0..ini.len], .fin = base[ini.len..], .tone = syl[k..] };
        }
    }
    return .{ .ini = base[0..0], .fin = base, .tone = syl[k..] };
}

/// `_parts` (tl_phones.py:32-60): the initial, the segments in order, the tone as written.
fn parts(syl: []const u8) ?Split {
    const sp = split(syl);
    const nasal = std.mem.indexOf(u8, sp.fin, "nn") != null;
    var fin_buf: [16]u8 = undefined;
    var fin: []const u8 = sp.fin;
    if (nasal) {
        if (sp.fin.len > fin_buf.len) return null;
        var w: usize = 0;
        var r: usize = 0;
        while (r < sp.fin.len) {
            if (r + 1 < sp.fin.len and sp.fin[r] == 'n' and sp.fin[r + 1] == 'n') {
                r += 2;
                continue;
            }
            fin_buf[w] = sp.fin[r];
            w += 1;
            r += 1;
        }
        fin = fin_buf[0..w];
    }
    var out = Split{ .ini = sp.ini, .seg = undefined, .nseg = 0, .tone = sp.tone, .nasal = nasal };
    if (std.mem.eql(u8, fin, "m") or std.mem.eql(u8, fin, "ng")) {
        if (out.nseg == 2) return null;
        out.seg[0] = .{ .kind = .syllabic, .text = fin };
        out.nseg = 1;
        return out;
    }
    var i: usize = 0;
    var vowel = false;
    var vowels: u8 = 0;
    var codas: u8 = 0;
    while (i < fin.len) {
        var took = false;
        for (TOKENS) |t| {
            if (!std.mem.startsWith(u8, fin[i..], t)) continue;
            took = true;
            if (isVowel(t)) {
                if (out.nseg > 0 and out.seg[out.nseg - 1].kind == .coda) return null; // a vowel after a coda
                if (out.nseg == out.seg.len) return null;
                out.seg[out.nseg] = .{ .kind = .vowel, .text = t };
                out.nseg += 1;
                vowels += 1;
                vowel = true;
            } else {
                if (!vowel) return null;
                if (out.nseg == out.seg.len) return null;
                out.seg[out.nseg] = .{ .kind = .coda, .text = t };
                out.nseg += 1;
                codas += 1;
            }
            i += t.len;
            break;
        }
        if (!took) return null;
    }
    if (!vowel or vowels > 3 or codas > 2) return null;
    return out;
}

fn isVowel(t: []const u8) bool {
    for (VOWELS) |v| if (std.mem.eql(u8, v, t)) return true;
    return false;
}

fn indexOf(list: []const []const u8, s: []const u8) ?usize {
    for (list, 0..) |x, i| if (std.mem.eql(u8, x, s)) return i;
    return null;
}

/// `tone_of` (tl_phones.py:62-64): 6 -> 2, 9 -> 5, a tone the set has stays, anything else is 4 on a checked
/// syllable (a final p t k h) and 1 otherwise.
pub fn toneOf(tone: []const u8, checked: bool) u8 {
    if (std.mem.eql(u8, tone, "6")) return '2';
    if (std.mem.eql(u8, tone, "9")) return '5';
    if (tone.len == 1 and std.mem.indexOfScalar(u8, TONES, tone[0]) != null) return tone[0];
    return if (checked) '4' else '1';
}

/// `symbols_of` (tl_phones.py:66-73): None for a syllable that is not Tâi-lô; otherwise the symbols in order,
/// each with the row `tl_phones.ROW` / `tl_phones.ROW_S` gives it.
pub fn phones(syllable: []const u8, joined: bool) ?Phones {
    const p = parts(syllable) orelse return null;
    var checked = false;
    for (p.seg[0..p.nseg]) |s| {
        if (s.kind == .coda and s.text.len == 1 and std.mem.indexOfScalar(u8, "ptkh", s.text[0]) != null) checked = true;
    }
    const tone = toneOf(p.tone, checked);
    var out = Phones{};
    var plain: u16 = 0;
    if (p.ini.len > 0) {
        const idx = indexOf(&INITIALS, p.ini) orelse return null;
        plain = @intCast(idx);
        var part = Part{ .kind = .initial, .row = row_base + plain };
        if (!partName(&part, &.{ "tl_", p.ini })) return null;
        out.parts[out.len] = part;
        out.len += 1;
    }
    const tone_idx: u16 = @intCast(std.mem.indexOfScalar(u8, TONES, tone) orelse return null);
    for (p.seg[0..p.nseg]) |s| {
        var part = Part{ .kind = s.kind };
        switch (s.kind) {
            .vowel => {
                const vi: u16 = @intCast(indexOf(&VOWELS, s.text) orelse return null);
                plain = 17 + (vi * 2 + @as(u16, if (p.nasal) 1 else 0)) * 7 + tone_idx;
                const tb = [1]u8{tone};
                if (!partName(&part, &.{ "tl_", s.text, if (p.nasal) "~" else "", &tb, if (joined) "s" else "" })) return null;
            },
            .syllabic => {
                const si: u16 = if (std.mem.eql(u8, s.text, "m")) 0 else 1;
                plain = 101 + si * 7 + tone_idx;
                const tb = [1]u8{tone};
                if (!partName(&part, &.{ "tl_", s.text, &tb, if (joined) "s" else "" })) return null;
            },
            .coda => {
                const ci: u16 = @intCast(indexOf(&CODAS, s.text) orelse return null);
                plain = 115 + ci;
                if (!partName(&part, &.{ "tl_", s.text, "c" })) return null;
            },
            .initial => unreachable,
        }
        part.row = if (joined and plain >= 17 and plain <= 114) sandhi_base + (plain - 17) else row_base + plain;
        out.parts[out.len] = part;
        out.len += 1;
    }
    return out;
}

// ── Tâi-lô text (nan/tailo_text.py) ──

/// The NFD of every Latin letter whose first decomposition character is an ASCII letter, packed: cp(13) |
/// base-a(5) << 13 | marks(2) << 18 | mark0-0x300(6) << 20 | mark1-0x300(6) << 26. `python -c
/// "unicodedata.normalize('NFD', ...)"` over U+00C0..U+024F and U+1E00..U+1EFF, sorted by cp.
const DECOMP = [_]u32{
    0x000400C0, 0x001400C1, 0x002400C2, 0x003400C3, 0x008400C4, 0x00A400C5, 0x027440C7, 0x000480C8, 0x001480C9, 0x002480CA,
    0x008480CB, 0x000500CC, 0x001500CD, 0x002500CE, 0x008500CF, 0x0035A0D1, 0x0005C0D2, 0x0015C0D3, 0x0025C0D4, 0x0035C0D5,
    0x0085C0D6, 0x000680D9, 0x001680DA, 0x002680DB, 0x008680DC, 0x001700DD, 0x000400E0, 0x001400E1, 0x002400E2, 0x003400E3,
    0x008400E4, 0x00A400E5, 0x027440E7, 0x000480E8, 0x001480E9, 0x002480EA, 0x008480EB, 0x000500EC, 0x001500ED, 0x002500EE,
    0x008500EF, 0x0035A0F1, 0x0005C0F2, 0x0015C0F3, 0x0025C0F4, 0x0035C0F5, 0x0085C0F6, 0x000680F9, 0x001680FA, 0x002680FB,
    0x008680FC, 0x001700FD, 0x008700FF, 0x00440100, 0x00440101, 0x00640102, 0x00640103, 0x02840104, 0x02840105, 0x00144106,
    0x00144107, 0x00244108, 0x00244109, 0x0074410A, 0x0074410B, 0x00C4410C, 0x00C4410D, 0x00C4610E, 0x00C4610F, 0x00448112,
    0x00448113, 0x00648114, 0x00648115, 0x00748116, 0x00748117, 0x02848118, 0x02848119, 0x00C4811A, 0x00C4811B, 0x0024C11C,
    0x0024C11D, 0x0064C11E, 0x0064C11F, 0x0074C120, 0x0074C121, 0x0274C122, 0x0274C123, 0x0024E124, 0x0024E125, 0x00350128,
    0x00350129, 0x0045012A, 0x0045012B, 0x0065012C, 0x0065012D, 0x0285012E, 0x0285012F, 0x00750130, 0x00252134, 0x00252135,
    0x02754136, 0x02754137, 0x00156139, 0x0015613A, 0x0275613B, 0x0275613C, 0x00C5613D, 0x00C5613E, 0x0015A143, 0x0015A144,
    0x0275A145, 0x0275A146, 0x00C5A147, 0x00C5A148, 0x0045C14C, 0x0045C14D, 0x0065C14E, 0x0065C14F, 0x00B5C150, 0x00B5C151,
    0x00162154, 0x00162155, 0x02762156, 0x02762157, 0x00C62158, 0x00C62159, 0x0016415A, 0x0016415B, 0x0026415C, 0x0026415D,
    0x0276415E, 0x0276415F, 0x00C64160, 0x00C64161, 0x02766162, 0x02766163, 0x00C66164, 0x00C66165, 0x00368168, 0x00368169,
    0x0046816A, 0x0046816B, 0x0066816C, 0x0066816D, 0x00A6816E, 0x00A6816F, 0x00B68170, 0x00B68171, 0x02868172, 0x02868173,
    0x0026C174, 0x0026C175, 0x00270176, 0x00270177, 0x00870178, 0x00172179, 0x0017217A, 0x0077217B, 0x0077217C, 0x00C7217D,
    0x00C7217E, 0x01B5C1A0, 0x01B5C1A1, 0x01B681AF, 0x01B681B0, 0x00C401CD, 0x00C401CE, 0x00C501CF, 0x00C501D0, 0x00C5C1D1,
    0x00C5C1D2, 0x00C681D3, 0x00C681D4, 0x108A81D5, 0x108A81D6, 0x048A81D7, 0x048A81D8, 0x308A81D9, 0x308A81DA, 0x008A81DB,
    0x008A81DC, 0x108801DE, 0x108801DF, 0x107801E0, 0x107801E1, 0x00C4C1E6, 0x00C4C1E7, 0x00C541E8, 0x00C541E9, 0x0285C1EA,
    0x0285C1EB, 0x1289C1EC, 0x1289C1ED, 0x00C521F0, 0x0014C1F4, 0x0014C1F5, 0x0005A1F8, 0x0005A1F9, 0x04A801FA, 0x04A801FB,
    0x00F40200, 0x00F40201, 0x01140202, 0x01140203, 0x00F48204, 0x00F48205, 0x01148206, 0x01148207, 0x00F50208, 0x00F50209,
    0x0115020A, 0x0115020B, 0x00F5C20C, 0x00F5C20D, 0x0115C20E, 0x0115C20F, 0x00F62210, 0x00F62211, 0x01162212, 0x01162213,
    0x00F68214, 0x00F68215, 0x01168216, 0x01168217, 0x02664218, 0x02664219, 0x0266621A, 0x0266621B, 0x00C4E21E, 0x00C4E21F,
    0x00740226, 0x00740227, 0x02748228, 0x02748229, 0x1089C22A, 0x1089C22B, 0x1039C22C, 0x1039C22D, 0x0075C22E, 0x0075C22F,
    0x1079C230, 0x1079C231, 0x00470232, 0x00470233, 0x02541E00, 0x02541E01, 0x00743E02, 0x00743E03, 0x02343E04, 0x02343E05,
    0x03143E06, 0x03143E07, 0x06785E08, 0x06785E09, 0x00747E0A, 0x00747E0B, 0x02347E0C, 0x02347E0D, 0x03147E0E, 0x03147E0F,
    0x02747E10, 0x02747E11, 0x02D47E12, 0x02D47E13, 0x00489E14, 0x00489E15, 0x04489E16, 0x04489E17, 0x02D49E18, 0x02D49E19,
    0x03049E1A, 0x03049E1B, 0x1A789E1C, 0x1A789E1D, 0x0074BE1E, 0x0074BE1F, 0x0044DE20, 0x0044DE21, 0x0074FE22, 0x0074FE23,
    0x0234FE24, 0x0234FE25, 0x0084FE26, 0x0084FE27, 0x0274FE28, 0x0274FE29, 0x02E4FE2A, 0x02E4FE2B, 0x03051E2C, 0x03051E2D,
    0x04891E2E, 0x04891E2F, 0x00155E30, 0x00155E31, 0x02355E32, 0x02355E33, 0x03155E34, 0x03155E35, 0x02357E36, 0x02357E37,
    0x12397E38, 0x12397E39, 0x03157E3A, 0x03157E3B, 0x02D57E3C, 0x02D57E3D, 0x00159E3E, 0x00159E3F, 0x00759E40, 0x00759E41,
    0x02359E42, 0x02359E43, 0x0075BE44, 0x0075BE45, 0x0235BE46, 0x0235BE47, 0x0315BE48, 0x0315BE49, 0x02D5BE4A, 0x02D5BE4B,
    0x0439DE4C, 0x0439DE4D, 0x2039DE4E, 0x2039DE4F, 0x0049DE50, 0x0049DE51, 0x0449DE52, 0x0449DE53, 0x0015FE54, 0x0015FE55,
    0x0075FE56, 0x0075FE57, 0x00763E58, 0x00763E59, 0x02363E5A, 0x02363E5B, 0x123A3E5C, 0x123A3E5D, 0x03163E5E, 0x03163E5F,
    0x00765E60, 0x00765E61, 0x02365E62, 0x02365E63, 0x1C1A5E64, 0x1C1A5E65, 0x1CCA5E66, 0x1CCA5E67, 0x1E3A5E68, 0x1E3A5E69,
    0x00767E6A, 0x00767E6B, 0x02367E6C, 0x02367E6D, 0x03167E6E, 0x03167E6F, 0x02D67E70, 0x02D67E71, 0x02469E72, 0x02469E73,
    0x03069E74, 0x03069E75, 0x02D69E76, 0x02D69E77, 0x043A9E78, 0x043A9E79, 0x204A9E7A, 0x204A9E7B, 0x0036BE7C, 0x0036BE7D,
    0x0236BE7E, 0x0236BE7F, 0x0006DE80, 0x0006DE81, 0x0016DE82, 0x0016DE83, 0x0086DE84, 0x0086DE85, 0x0076DE86, 0x0076DE87,
    0x0236DE88, 0x0236DE89, 0x0076FE8A, 0x0076FE8B, 0x0086FE8C, 0x0086FE8D, 0x00771E8E, 0x00771E8F, 0x00273E90, 0x00273E91,
    0x02373E92, 0x02373E93, 0x03173E94, 0x03173E95, 0x0314FE96, 0x00867E97, 0x00A6DE98, 0x00A71E99, 0x02341EA0, 0x02341EA1,
    0x00941EA2, 0x00941EA3, 0x04281EA4, 0x04281EA5, 0x00281EA6, 0x00281EA7, 0x24281EA8, 0x24281EA9, 0x0C281EAA, 0x0C281EAB,
    0x0A381EAC, 0x0A381EAD, 0x04681EAE, 0x04681EAF, 0x00681EB0, 0x00681EB1, 0x24681EB2, 0x24681EB3, 0x0C681EB4, 0x0C681EB5,
    0x1A381EB6, 0x1A381EB7, 0x02349EB8, 0x02349EB9, 0x00949EBA, 0x00949EBB, 0x00349EBC, 0x00349EBD, 0x04289EBE, 0x04289EBF,
    0x00289EC0, 0x00289EC1, 0x24289EC2, 0x24289EC3, 0x0C289EC4, 0x0C289EC5, 0x0A389EC6, 0x0A389EC7, 0x00951EC8, 0x00951EC9,
    0x02351ECA, 0x02351ECB, 0x0235DECC, 0x0235DECD, 0x0095DECE, 0x0095DECF, 0x0429DED0, 0x0429DED1, 0x0029DED2, 0x0029DED3,
    0x2429DED4, 0x2429DED5, 0x0C29DED6, 0x0C29DED7, 0x0A39DED8, 0x0A39DED9, 0x05B9DEDA, 0x05B9DEDB, 0x01B9DEDC, 0x01B9DEDD,
    0x25B9DEDE, 0x25B9DEDF, 0x0DB9DEE0, 0x0DB9DEE1, 0x8DB9DEE2, 0x8DB9DEE3, 0x02369EE4, 0x02369EE5, 0x00969EE6, 0x00969EE7,
    0x05BA9EE8, 0x05BA9EE9, 0x01BA9EEA, 0x01BA9EEB, 0x25BA9EEC, 0x25BA9EED, 0x0DBA9EEE, 0x0DBA9EEF, 0x8DBA9EF0, 0x8DBA9EF1,
    0x00071EF2, 0x00071EF3, 0x02371EF4, 0x02371EF5, 0x00971EF6, 0x00971EF7, 0x00371EF8, 0x00371EF9,
};
const MARK = [_]struct { cp: u21, digit: u8 }{
    .{ .cp = 0x0301, .digit = '2' }, .{ .cp = 0x0300, .digit = '3' }, .{ .cp = 0x0302, .digit = '5' },
    .{ .cp = 0x030C, .digit = '6' }, .{ .cp = 0x0304, .digit = '7' }, .{ .cp = 0x030D, .digit = '8' },
    .{ .cp = 0x030B, .digit = '9' },
};

const Decomposed = struct { base: u8, marks: [2]u21, n: u8 };

fn decompose(cp: u21) ?Decomposed {
    var lo: usize = 0;
    var hi: usize = DECOMP.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const v = DECOMP[mid];
        const c: u21 = @intCast(v & 0x1FFF);
        if (c < cp) lo = mid + 1 else if (c > cp) hi = mid else {
            const n: u8 = @intCast((v >> 18) & 3);
            return .{
                .base = 'a' + @as(u8, @intCast((v >> 13) & 0x1F)),
                .n = n,
                .marks = .{
                    @intCast(0x300 + ((v >> 20) & 0x3F)),
                    if (n > 1) @intCast(0x300 + ((v >> 26) & 0x3F)) else 0,
                },
            };
        }
    }
    return null;
}

fn isSylChar(cp: u21) bool {
    if ((cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z')) return true;
    if (cp >= 0x00C0 and cp <= 0x024F) return true;
    if (cp >= 0x0300 and cp <= 0x036F) return true;
    return cp == 0x207F;
}

/// `tailo_text.syllable` (tailo_text.py:19-28) on one already-normalized match: base + tone digit, or null.
fn syllableOf(a: std.mem.Allocator, m: []const u8) Error!?[]const u8 {
    var end = m.len;
    var digit: u8 = 0;
    if (end > 0 and m[end - 1] >= '1' and m[end - 1] <= '9') {
        digit = m[end - 1];
        end -= 1;
    }
    const body = m[0..end];
    var tone: u8 = 0;
    var i: usize = 0;
    while (i < body.len) {
        const n = std.unicode.utf8ByteSequenceLength(body[i]) catch return error.BadUtf8;
        const cp = std.unicode.utf8Decode(body[i..][0..n]) catch return error.BadUtf8;
        for (MARK) |mk| if (mk.cp == cp) {
            if (tone == 0) tone = mk.digit;
        };
        i += n;
    }
    var base: std.ArrayList(u8) = .empty;
    defer base.deinit(a);
    for (body) |c| if (c >= 'a' and c <= 'z') try base.append(a, c);
    if (base.items.len == 0) return null;
    const last = base.items[base.items.len - 1];
    const t: u8 = if (digit != 0) digit else if (tone != 0) tone else if (std.mem.indexOfScalar(u8, "ptkh", last) != null) '4' else '1';
    const out = try a.alloc(u8, base.items.len + 1);
    @memcpy(out[0..base.items.len], base.items);
    out[base.items.len] = t;
    return out;
}

/// `tailo_text.parse` and `parse_links` (tailo_text.py:30-46): NFD, lowercased, `'͘'` -> `o`, `'ⁿ'` -> `nn`; a
/// match of `SYL` that has no letters is not a syllable. With `want_links`, the flag of a single hyphen between
/// it and the next match (the sandhi marker).
pub const Tailo = struct {
    syllables: [][]const u8,
    links: []bool,

    pub fn deinit(self: Tailo, a: std.mem.Allocator) void {
        for (self.syllables) |s| a.free(s);
        a.free(self.syllables);
        a.free(self.links);
    }
};

pub fn parseTailo(a: std.mem.Allocator, text: []const u8, want_links: bool) Error!Tailo {
    var norm: std.ArrayList(u8) = .empty;
    defer norm.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadUtf8;
        const cp = std.unicode.utf8Decode(text[i..][0..n]) catch return error.BadUtf8;
        if (cp == 0x0358) {
            try norm.append(a, 'o');
        } else if (cp == 0x207F) {
            try norm.appendSlice(a, "nn");
        } else if (cp >= 0x0300 and cp <= 0x036F) {
            try norm.appendSlice(a, text[i..][0..n]);
        } else if (decompose(cp)) |d| {
            try norm.append(a, d.base);
            for (d.marks[0..d.n]) |mk| {
                var buf: [4]u8 = undefined;
                const len = std.unicode.utf8Encode(mk, &buf) catch return error.BadUtf8;
                try norm.appendSlice(a, buf[0..len]);
            }
        } else if (cp >= 'A' and cp <= 'Z') {
            try norm.append(a, @intCast(cp + 32));
        } else {
            try norm.appendSlice(a, text[i..][0..n]);
        }
        i += n;
    }
    const s = norm.items;

    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(a);
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(a);
    i = 0;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch return error.BadUtf8;
        const cp = std.unicode.utf8Decode(s[i..][0..n]) catch return error.BadUtf8;
        if (!isSylChar(cp)) {
            i += n;
            continue;
        }
        const start = i;
        while (i < s.len) {
            const k = std.unicode.utf8ByteSequenceLength(s[i]) catch return error.BadUtf8;
            const c = std.unicode.utf8Decode(s[i..][0..k]) catch return error.BadUtf8;
            if (!isSylChar(c)) break;
            i += k;
        }
        if (i < s.len and s[i] >= '1' and s[i] <= '9') i += 1;
        try starts.append(a, start);
        try ends.append(a, i);
    }

    var syllables: std.ArrayList([]const u8) = .empty;
    errdefer syllables.deinit(a);
    var links: std.ArrayList(bool) = .empty;
    errdefer links.deinit(a);
    for (starts.items, ends.items, 0..) |start, end, k| {
        const syl = try syllableOf(a, s[start..end]);
        if (syl == null) {
            if (want_links and links.items.len > 0) links.items[links.items.len - 1] = false;
            continue;
        }
        try syllables.append(a, syl.?);
        if (want_links) {
            var linked = false;
            if (k + 1 < starts.items.len) {
                const next = try syllableOf(a, s[starts.items[k + 1]..ends.items[k + 1]]);
                if (next) |n| a.free(n);
                linked = next != null and std.mem.eql(u8, s[end..starts.items[k + 1]], "-");
            }
            try links.append(a, linked);
        }
    }
    return .{ .syllables = try syllables.toOwnedSlice(a), .links = try links.toOwnedSlice(a) };
}

// ── the tables of the pack ──

/// A sorted table of `key -> bytes`: `magic`, u32 version 1, u32 count, then per entry u16 key length, u16 value
/// length, key, value; then the trailer magic. Nothing truncated or out of order loads.
const Table = struct {
    bytes: []const u8,
    offs: []const u32,
    count: u32,

    fn load(a: std.mem.Allocator, dir: []const u8, name: []const u8, magic: *const [8]u8, trailer: *const [8]u8) Error!Table {
        const bytes = try readFile(a, dir, name);
        errdefer a.free(bytes);
        if (bytes.len < 24) return error.BadTable;
        if (!std.mem.eql(u8, bytes[0..8], magic)) return error.BadTable;
        if (std.mem.readInt(u32, bytes[8..12], .little) != 1) return error.BadTable;
        const count = std.mem.readInt(u32, bytes[12..16], .little);
        if (!std.mem.eql(u8, bytes[bytes.len - 8 ..], trailer)) return error.BadTable;
        const offs = try a.alloc(u32, @as(usize, count) + 1);
        errdefer a.free(offs);
        var p: usize = 16;
        var prev: []const u8 = "";
        var have_prev = false;
        var k: usize = 0;
        while (k < count) : (k += 1) {
            offs[k] = @intCast(p);
            if (p + 4 > bytes.len - 8) return error.BadTable;
            const kl = std.mem.readInt(u16, bytes[p..][0..2], .little);
            const vl = std.mem.readInt(u16, bytes[p + 2 ..][0..2], .little);
            p += 4;
            if (p + kl + vl > bytes.len - 8) return error.BadTable;
            const key = bytes[p..][0..kl];
            if (key.len == 0) return error.BadTable;
            if (have_prev and std.mem.order(u8, prev, key) != .lt) return error.BadTable;
            prev = key;
            have_prev = true;
            p += kl + vl;
        }
        offs[count] = @intCast(p);
        if (p != bytes.len - 8) return error.BadTable;
        return .{ .bytes = bytes, .offs = offs, .count = count };
    }

    fn entry(self: *const Table, k: usize) struct { key: []const u8, val: []const u8 } {
        const p: usize = self.offs[k];
        const kl = std.mem.readInt(u16, self.bytes[p..][0..2], .little);
        const vl = std.mem.readInt(u16, self.bytes[p + 2 ..][0..2], .little);
        return .{ .key = self.bytes[p + 4 ..][0..kl], .val = self.bytes[p + 4 + kl ..][0..vl] };
    }

    fn get(self: *const Table, key: []const u8) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.count;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            const e = self.entry(mid);
            switch (std.mem.order(u8, e.key, key)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return e.val,
            }
        }
        return null;
    }

    fn has(self: *const Table, key: []const u8) bool {
        return self.get(key) != null;
    }
};

fn readFile(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error![]u8 {
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name }) catch return error.BadTable;
    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadTable;
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(1 << 30)) catch error.BadTable;
}

// ── accents (nan/accent.py, nan/accent_region.py) ──

pub const PLACES = [_][]const u8{ "鹿港", "三峽", "臺北", "宜蘭", "臺南", "高雄", "金門", "馬公", "新竹", "臺中" };

/// The accent table's types: a place (index in `PLACES`) and its reading of a character.
pub const Pair = struct { place: u8, syl: []const u8 };
pub const Region = struct { ch: []const u8, rows: []const []const Pair };

/// The rows of a character, from the sorted regions (`taiwanese_ods.zig`).
fn findRegion(list: []const Region, ch: []const u8) ?[]const []const Pair {
    var lo: usize = 0;
    var hi: usize = list.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        switch (std.mem.order(u8, list[mid].ch, ch)) {
            .lt => lo = mid + 1,
            .gt => hi = mid,
            .eq => return list[mid].rows,
        }
    }
    return null;
}

/// `accent_region.ALIAS` (accent_region.py:24-26): places the dictionary does not list, mapped by hand.
const ALIAS = [_]struct { from: []const u8, to: []const u8 }{
    .{ .from = "台北", .to = "臺北" },
    .{ .from = "台南", .to = "臺南" },
    .{ .from = "台中", .to = "臺中" },
    .{ .from = "北部", .to = "臺北" },
    .{ .from = "中部", .to = "臺中" },
    .{ .from = "南部", .to = "高雄" },
    .{ .from = "海口", .to = "鹿港" },
    .{ .from = "澎湖", .to = "馬公" },
    .{ .from = "彰化", .to = "鹿港" },
    .{ .from = "新北", .to = "三峽" },
    .{ .from = "基隆", .to = "臺北" },
    .{ .from = "桃園", .to = "宜蘭" },
    .{ .from = "嘉義", .to = "臺南" },
    .{ .from = "屏東", .to = "高雄" },
    .{ .from = "臺東", .to = "高雄" },
    .{ .from = "台東", .to = "高雄" },
    .{ .from = "雲林", .to = "臺中" },
    .{ .from = "南投", .to = "臺中" },
    .{ .from = "苗栗", .to = "新竹" },
    .{ .from = "花蓮", .to = "宜蘭" },
    .{ .from = "通行腔", .to = "高雄" },
    .{ .from = "優勢腔", .to = "高雄" },
};

/// `accent_region.FEATURE` (accent_region.py:28-30): the accent type each place is told as.
fn feature(place: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, place, "宜蘭") or std.mem.eql(u8, place, "臺中") or std.mem.eql(u8, place, "臺南") or std.mem.eql(u8, place, "高雄")) return "偏漳、日字讀j";
    for (PLACES) |p| if (std.mem.eql(u8, p, place)) return "偏泉、日字讀l";
    return null;
}

/// `accent.E_CLASS` (accent.py:11-14): the e / ue class.
const E_CLASS = [_]struct { ch: []const u8, syl: []const u8 }{
    .{ .ch = "買", .syl = "be2" },
    .{ .ch = "賣", .syl = "be7" },
    .{ .ch = "濟", .syl = "tse7" },
    .{ .ch = "細", .syl = "se3" },
    .{ .ch = "底", .syl = "te2" },
    .{ .ch = "雞", .syl = "ke1" },
    .{ .ch = "八", .syl = "peh4" },
    .{ .ch = "會", .syl = "e7" },
    .{ .ch = "鞋", .syl = "e5" },
    .{ .ch = "街", .syl = "ke1" },
    .{ .ch = "洗", .syl = "se2" },
    .{ .ch = "題", .syl = "te5" },
    .{ .ch = "矮", .syl = "e2" },
    .{ .ch = "初", .syl = "tshe1" },
    .{ .ch = "批", .syl = "phe1" },
    .{ .ch = "溪", .syl = "khe1" },
    .{ .ch = "袂", .syl = "be7" },
    .{ .ch = "替", .syl = "the3" },
    .{ .ch = "節", .syl = "tseh4" },
    .{ .ch = "藝", .syl = "ge7" },
};

/// The two general rules' `_ue` (accent.py:17-18): `be2 -> bue2`, `peh4 -> pueh4`, `e7 -> ue7`; other -> itself.
fn ueOf(a: std.mem.Allocator, s: []const u8) Error![]const u8 {
    if (s.len < 2 or s[s.len - 1] < '0' or s[s.len - 1] > '9') return s;
    var body = s[0 .. s.len - 1];
    var h = false;
    if (body.len > 0 and body[body.len - 1] == 'h') {
        h = true;
        body = body[0 .. body.len - 1];
    }
    if (body.len == 0 or body[body.len - 1] != 'e') return s;
    for (body[0 .. body.len - 1]) |c| if (c < 'a' or c > 'z') return s;
    const out = try a.alloc(u8, body.len + 2 + @as(usize, if (h) 1 else 0));
    var w: usize = 0;
    @memcpy(out[w..][0 .. body.len - 1], body[0 .. body.len - 1]);
    w += body.len - 1;
    @memcpy(out[w..][0..2], "ue");
    w += 2;
    if (h) {
        out[w] = 'h';
        w += 1;
    }
    out[w] = s[s.len - 1];
    return out;
}

/// `accent._e` (accent.py:21-22): `bue2 -> be2`, `pueh4 -> peh4`, `ue7 -> e7`; other -> itself.
fn eOf(a: std.mem.Allocator, s: []const u8) Error![]const u8 {
    if (s.len < 3 or s[s.len - 1] < '0' or s[s.len - 1] > '9') return s;
    var body = s[0 .. s.len - 1];
    var h = false;
    if (body.len > 0 and body[body.len - 1] == 'h') {
        h = true;
        body = body[0 .. body.len - 1];
    }
    if (body.len < 2 or !std.mem.endsWith(u8, body, "ue")) return s;
    for (body[0 .. body.len - 2]) |c| if (c < 'a' or c > 'z') return s;
    const out = try a.alloc(u8, body.len - 1 + @as(usize, if (h) 1 else 0) + 1);
    var w: usize = 0;
    @memcpy(out[w..][0 .. body.len - 2], body[0 .. body.len - 2]);
    w += body.len - 2;
    out[w] = 'e';
    w += 1;
    if (h) {
        out[w] = 'h';
        w += 1;
    }
    out[w] = s[s.len - 1];
    return out;
}

/// `accent.rewrite` (accent.py:25-32) for one character: only when it is one of the e-class characters and the
/// reading is that class, and by the place's type; j -> l for `日字讀l`.
fn rewriteOne(a: std.mem.Allocator, ch: []const u8, syl: []const u8, zhang: bool, jl_l: bool) Error![]const u8 {
    var s = syl;
    var e_class: ?[]const u8 = null;
    for (E_CLASS) |e| {
        if (std.mem.eql(u8, e.ch, ch)) e_class = e.syl;
    }
    if (e_class) |want| {
        const plain = try eOf(a, s);
        const plain_owned = plain.ptr != s.ptr;
        defer if (plain_owned) a.free(plain);
        if (std.mem.eql(u8, plain, want)) s = if (zhang) try eOf(a, s) else try ueOf(a, plain);
    }
    if (jl_l and s.len > 0 and s[0] == 'j') {
        const out = try a.dupe(u8, s);
        out[0] = 'l';
        s = out;
    }
    return s;
}

/// `accent.accent_desc` (accent.py:35-37): the words the model was trained with, or null.
pub fn accentDesc(a: std.mem.Allocator, zhang: ?bool, jl_l: ?bool) Error!?[]const u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "腔調：");
    var first = true;
    if (zhang) |p| {
        try out.appendSlice(a, if (p) "偏漳" else "偏泉");
        first = false;
    }
    if (jl_l) |l| {
        if (!first) try out.appendSlice(a, "、");
        try out.appendSlice(a, if (l) "日字讀l" else "日字讀j");
    }
    if (out.items.len == "腔調：".len) {
        out.deinit(a);
        return null;
    }
    const s: ?[]const u8 = try out.toOwnedSlice(a);
    return s;
}

fn isSep(cp: u21) bool {
    return switch (cp) {
        '，', ',', '、', '。', '；', ';', '：', ':', ' ' => true,
        else => false,
    };
}

/// Python's `str.isspace()`: the code points `\s` matches.
fn isSpace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x1F, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        0x2000...0x200A => true,
        else => false,
    };
}

const Cp = struct { start: u32, len: u8, cp: u21 };

const Cps = struct {
    text: []const u8,
    at: []const Cp,

    fn decode(a: std.mem.Allocator, text: []const u8) Error!Cps {
        var list: std.ArrayList(Cp) = .empty;
        errdefer list.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadUtf8;
            if (i + n > text.len) return error.BadUtf8;
            const cp = std.unicode.utf8Decode(text[i..][0..n]) catch return error.BadUtf8;
            try list.append(a, .{ .start = @intCast(i), .len = n, .cp = cp });
            i += n;
        }
        return .{ .text = text, .at = try list.toOwnedSlice(a) };
    }

    fn deinit(self: *Cps, a: std.mem.Allocator) void {
        a.free(self.at);
    }
};

fn aliasTo(name: []const u8) []const u8 {
    for (ALIAS) |x| if (std.mem.eql(u8, x.from, name)) return x.to;
    return name;
}

// ── the place in the description (nan/accent_region.py) ──

const PlaceResult = struct { place: ?[]const u8, rest: ?[]const u8 };

const Name = struct { name: []const u8, len: usize };

/// The names `place_of` tries, in `sorted(list(ALIAS) + PLACES, key=len, reverse=True)` order: by code point
/// length, longest first, ties in the source order (the sort is stable).
fn placeNames(a: std.mem.Allocator) Error![]Name {
    const list = try a.alloc(Name, ALIAS.len + PLACES.len);
    errdefer a.free(list);
    var w: usize = 0;
    for (ALIAS) |x| {
        list[w] = .{ .name = x.from, .len = 0 };
        w += 1;
    }
    for (PLACES) |p| {
        list[w] = .{ .name = p, .len = 0 };
        w += 1;
    }
    for (list) |*nm| {
        var k: usize = 0;
        var cp_count: usize = 0;
        while (k < nm.name.len) {
            k += std.unicode.utf8ByteSequenceLength(nm.name[k]) catch return error.BadUtf8;
            cp_count += 1;
        }
        nm.len = cp_count;
    }
    std.mem.sort(Name, list, {}, struct {
        fn lessThan(_: void, x: Name, y: Name) bool {
            return x.len > y.len;
        }
    }.lessThan);
    return list;
}

fn isTrailSep(cp: u21) bool {
    return cp == '，' or cp == ',' or cp == '、' or cp == '。' or cp == '；' or cp == ';';
}

/// `name` at code point `i`; -> the code point index after it.
fn matchName(cps: Cps, i: usize, name: []const u8) ?usize {
    var k: usize = 0;
    var j = i;
    while (k < name.len) {
        if (j >= cps.at.len) return null;
        const n = std.unicode.utf8ByteSequenceLength(name[k]) catch return null;
        if (k + n > name.len) return null;
        if (!std.mem.startsWith(u8, cps.text[cps.at[j].start..], name[k..][0..n])) return null;
        k += n;
        j += 1;
    }
    return j;
}

/// `(?:腔調[:：]\s*|[用講說以]\s*)` at `i`; -> the code point index after it.
fn matchPrefix(cps: Cps, i: usize) ?usize {
    if (i >= cps.at.len) return null;
    if (cps.at[i].cp == '腔' and i + 2 <= cps.at.len and matchName(cps, i + 1, "調") != null) {
        var j = i + 2;
        if (j < cps.at.len and (cps.at[j].cp == ':' or cps.at[j].cp == '：')) {
            j += 1;
            while (j < cps.at.len and isSpace(cps.at[j].cp)) j += 1;
            return j;
        }
    }
    const cp = cps.at[i].cp;
    if (cp == '用' or cp == '講' or cp == '說' or cp == '以') {
        var j = i + 1;
        while (j < cps.at.len and isSpace(cps.at[j].cp)) j += 1;
        return j;
    }
    return null;
}

fn matchOneOf(cps: Cps, i: usize, list: []const []const u8) ?usize {
    for (list) |lit| {
        if (matchName(cps, i, lit)) |e| return e;
    }
    return null;
}

const accent_words = [_][]const u8{ "偏泉腔", "偏漳腔", "混合腔", "腔調", "腔", "口音" };
const accent_words_person = [_][]const u8{ "口音", "腔調", "腔" };

/// `的?(?:偏[泉漳]腔|混合腔|腔調|腔|口音)|人(?:的(?:口音|腔調|腔))?(?=$|[SEP]的)` after the name.
fn matchSuffix(cps: Cps, name_end: usize) ?usize {
    const n = cps.at.len;
    if (name_end < n and cps.at[name_end].cp == '的') {
        if (matchOneOf(cps, name_end + 1, &accent_words)) |e| return e;
    }
    if (matchOneOf(cps, name_end, &accent_words)) |e| return e;
    if (name_end < n and cps.at[name_end].cp == '人') {
        if (name_end + 1 < n and cps.at[name_end + 1].cp == '的') {
            if (matchOneOf(cps, name_end + 2, &accent_words_person)) |e| {
                if (e >= n or isSep(cps.at[e].cp) or cps.at[e].cp == '的') return e;
            }
        }
        const e = name_end + 1;
        if (e >= n or isSep(cps.at[e].cp) or cps.at[e].cp == '的') return e;
    }
    return null;
}

/// p1: `(?:A)?K(?:B)`, the prefix tried first and then its absence.
fn matchP1(cps: Cps, start: usize, name: []const u8) ?usize {
    if (matchPrefix(cps, start)) |pe| {
        if (matchName(cps, pe, name)) |ne| {
            if (matchSuffix(cps, ne)) |e| return e;
        }
    }
    if (matchName(cps, start, name)) |ne| {
        if (matchSuffix(cps, ne)) |e| return e;
    }
    return null;
}

fn removeSpan(a: std.mem.Allocator, description: []const u8, cps: Cps, start: usize, stop: usize) Error!?[]const u8 {
    const before = description[0..cps.at[start].start];
    const after = description[cps.at[stop - 1].start + cps.at[stop - 1].len ..];
    const joined = try std.mem.concat(a, u8, &.{ before, after });
    const rest = trimWhile(joined, isSep);
    return if (rest.len == 0) null else rest;
}

/// `str.strip(chars)` trims code points, not bytes: a byte set would eat the last byte of a character that
/// shares it (`，` and `和` both end in 0x8C).
fn trimWhile(s: []const u8, comptime pred: fn (u21) bool) []const u8 {
    var start: usize = 0;
    while (start < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[start]) catch break;
        const cp = std.unicode.utf8Decode(s[start..][0..n]) catch break;
        if (!pred(cp)) break;
        start += n;
    }
    var end = s.len;
    while (end > start) {
        var k = end - 1;
        while (k > start and (s[k] & 0xC0) == 0x80) k -= 1;
        const n = end - k;
        const cp = std.unicode.utf8Decode(s[k..][0..n]) catch break;
        if (!pred(cp)) break;
        end = k;
    }
    return s[start..end];
}

fn finishPlace(a: std.mem.Allocator, description: []const u8, cps: Cps, name: []const u8, start: usize, end: usize) Error!PlaceResult {
    const stop = if (end < cps.at.len and isTrailSep(cps.at[end].cp)) end + 1 else end;
    return .{ .place = aliasTo(name), .rest = try removeSpan(a, description, cps, start, stop) };
}

/// `accent_region.place_of` (accent_region.py:75-87): the three patterns, in order, for each name in turn.
pub fn placeOf(a: std.mem.Allocator, description: []const u8) Error!PlaceResult {
    var cps = try Cps.decode(a, description);
    defer cps.deinit(a);
    if (cps.at.len == 0) return .{ .place = null, .rest = description };
    const names = try placeNames(a);
    defer a.free(names);
    for (names) |nm| {
        var start: usize = 0;
        while (start < cps.at.len) : (start += 1) {
            if (matchP1(cps, start, nm.name)) |e| return finishPlace(a, description, cps, nm.name, start, e);
        }
        start = 0;
        while (start < cps.at.len) : (start += 1) {
            const pe = matchPrefix(cps, start) orelse continue;
            if (matchName(cps, pe, nm.name)) |e| return finishPlace(a, description, cps, nm.name, start, e);
        }
        start = 0;
        while (start < cps.at.len) : (start += 1) {
            if (!(start == 0 or isSep(cps.at[start - 1].cp))) continue;
            const e = matchName(cps, start, nm.name) orelse continue;
            if (e >= cps.at.len or isSep(cps.at[e].cp)) return finishPlace(a, description, cps, nm.name, start, e);
        }
    }
    return .{ .place = null, .rest = description };
}

/// `accent_region.reading` (accent_region.py:90-100): the table's reading for the place when a row of the
/// character carries the ordinary reading, else the two general rules of the place's accent type.
fn accentReading(a: std.mem.Allocator, front: *const Frontend, ch: []const u8, syl: []const u8, place: []const u8) Error![]const u8 {
    if (findRegion(front.regions, ch)) |rows| {
        for (rows) |row| {
            var found_syl = false;
            var found_place: ?[]const u8 = null;
            for (row) |q| {
                if (std.mem.eql(u8, q.syl, syl)) found_syl = true;
                if (std.mem.eql(u8, PLACES[q.place], place)) found_place = q.syl;
            }
            if (found_syl and found_place != null) return found_place.?;
        }
    }
    const f = feature(place) orelse return syl;
    return rewriteOne(a, ch, syl, std.mem.indexOf(u8, f, "偏漳") != null, std.mem.indexOf(u8, f, "讀l") != null);
}

// ── the front end ──

pub const Span = struct { a: usize, b: usize, tl: []const u8 };
pub const Word = struct { a: usize, b: usize };
pub const Group = struct { a: usize, b: usize, syl: []const []const u8 };

pub const Result = struct {
    arena: std.heap.ArenaAllocator,
    groups: []const Group,
    links: []const []const bool,
    rows: []const []const []const u16,
    unknown: []const []const u8,
    place: ?[]const u8,
    description: ?[]const u8,

    pub fn deinit(self: *Result) void {
        self.arena.deinit();
    }
};

/// The tables, loaded once: the reading table, the word list and the translation cache (`tables/*.json`), each a
/// sorted binary table of the pack (`tools/pack_taiwanese.py`), and the place accents, built from the dictionary's
/// own `tables/kautian.ods` (`taiwanese_ods.zig`, the reference's `nan/accent_region.py:41-73`).
pub const Frontend = struct {
    arena: std.heap.ArenaAllocator,
    han2tl: Table,
    words: Table,
    regions: []const Region,
    zh2tw: Table,

    pub fn load(a: std.mem.Allocator, dir: []const u8) Error!Frontend {
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const aa = arena.allocator();
        const han2tl = try Table.load(aa, dir, "han2tl.bin", "BMHAN2TL", "LTH2NAMB");
        const words = try Table.load(aa, dir, "tl_words.bin", "BMTAILOW", "WOLIATMB");
        var buf: [4096]u8 = undefined;
        const ods_path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, "kautian.ods" }) catch return error.BadTable;
        const regions = try ods.regions(aa, .{ .path = ods_path });
        const zh2tw = try Table.load(aa, dir, "zh2tw.bin", "BMZH2TW1", "1WT2HZMB");
        return .{ .arena = arena, .han2tl = han2tl, .words = words, .regions = regions, .zh2tw = zh2tw };
    }

    pub fn deinit(self: *Frontend) void {
        self.arena.deinit();
    }

    /// The bytes of the four files, and the entry offsets kept beside them.
    pub fn bytes(self: *const Frontend) usize {
        return self.han2tl.bytes.len + self.words.bytes.len + self.zh2tw.bytes.len +
            4 * (@as(usize, self.han2tl.count) + self.words.count + self.zh2tw.count + 4) +
            ods.bytes(self.regions) + @sizeOf([]const Region);
    }

    /// The reference's `TLFront()(text, spans, words)` then `place_readings` then `tl_links` then `symbols_of`
    /// (`tl_front.py:56-85`, `engine.py:561-587,597-607,523-559`). Text is the `[台語]` text with the tag
    /// removed (the engine strips it at `engine.py:1026`); spans and words are byte offsets.
    pub fn run(self: *const Frontend, a: std.mem.Allocator, text: []const u8, spans: []const Span, words: []const Word, description: ?[]const u8) Error!Result {
        var result = Result{
            .arena = std.heap.ArenaAllocator.init(a),
            .groups = &.{},
            .links = &.{},
            .rows = &.{},
            .unknown = &.{},
            .place = null,
            .description = description,
        };
        errdefer result.arena.deinit();
        const aa = result.arena.allocator();

        var cps = try Cps.decode(aa, text);
        defer cps.deinit(aa);
        const ncp = cps.at.len;
        try validate(text, cps, spans, words);

        // the place first: it rewrites the description the model gets, and place_readings uses it
        var place: ?[]const u8 = null;
        if (description) |d| {
            const pr = try placeOf(aa, d);
            if (pr.place) |p| {
                place = p;
                result.place = p;
                const f = feature(p).?;
                result.description = if (pr.rest) |rest| try std.mem.concat(aa, u8, &.{ rest, "，腔調：", f }) else try std.mem.concat(aa, u8, &.{ "腔調：", f });
            }
        }

        const marked = try aa.dupe(Span, spans);
        std.mem.sort(Span, marked, {}, struct {
            fn lessThan(_: void, x: Span, y: Span) bool {
                if (x.a != y.a) return x.a < y.a;
                return x.b < y.b;
            }
        }.lessThan);
        var last_b: usize = 0;
        for (marked) |s| {
            if (s.a < last_b) return error.BadSpan;
            last_b = s.b;
        }

        var b = Builder{
            .a = aa,
            .front = self,
            .text = text,
            .cps = cps.at,
            .groups = .empty,
            .unknown = .empty,
            .zh_spans = .empty,
            .han_mode = false,
            .cut = try aa.alloc(bool, ncp),
        };
        @memset(b.cut, false);
        const tw = "上个予仔佇佮倒傷呢呷咧咱啉啥喙囡媠彼徛恁才按攏敢暗暝曉會欲毋濟煞爾睏矣竟著蓋袂誠足跤踅蹛較逐遐遮閣阮𣍐𪜶𬦰";
        const tw_common = "毋袂佇咧矣仔閣攏啥遮遐佮欲予阮恁逐蹛个濟媠";
        b.han_mode = containsAny(text, tw) and containsAny(text, tw_common);
        if (!b.han_mode) {
            for (words) |w| {
                const ka = byteToCp(cps, w.a);
                const kb = byteToCp(cps, w.b);
                b.cut[ka] = true;
                if (kb < ncp) b.cut[kb] = true;
            }
        }

        // TLFront.__call__
        var pos: usize = 0;
        for (marked) |sp| {
            const a_cp = byteToCp(cps, sp.a);
            const b_cp = byteToCp(cps, sp.b);
            try b.plain(pos, a_cp);
            var ch: std.ArrayList(usize) = .empty;
            defer ch.deinit(aa);
            var i = a_cp;
            while (i < b_cp) : (i += 1) {
                if (isHan(cps.at[i].cp)) try ch.append(aa, i);
            }
            const parsed = try parseTailo(aa, sp.tl, false);
            if (parsed.syllables.len > 0) {
                if (ch.items.len == parsed.syllables.len) {
                    for (ch.items, parsed.syllables) |ci, s| {
                        const one = try aa.alloc([]const u8, 1);
                        one[0] = s;
                        try b.groups.append(aa, .{ .a = cps.at[ci].start, .b = cps.at[ci].start + cps.at[ci].len, .syl = one });
                    }
                } else {
                    try b.groups.append(aa, .{ .a = sp.a, .b = sp.b, .syl = parsed.syllables });
                }
            }
            pos = b_cp;
        }
        try b.plain(pos, ncp);

        if (b.groups.items.len == 0) return error.NoReading;

        var groups: []const Group = try b.groups.toOwnedSlice(aa);
        if (place) |p| groups = try placeReadings(aa, self, groups, p, spans, cps);

        const links = try sandhiLinks(aa, self, groups, marked, b.zh_spans.items, cps);
        const rows = try aa.alloc([]const []const u16, groups.len);
        for (groups, 0..) |g, gi| {
            const per = try aa.alloc([]const u16, g.syl.len);
            for (g.syl, 0..) |s, si| {
                const ph = phones(s, links[gi][si]) orelse return error.BadTable;
                const ids = try aa.alloc(u16, ph.len);
                for (ph.slice(), 0..) |part, k| ids[k] = part.row;
                per[si] = ids;
            }
            rows[gi] = per;
        }
        result.groups = groups;
        result.links = links;
        result.rows = rows;
        result.unknown = try b.unknown.toOwnedSlice(aa);
        return result;
    }

    /// `Engine.tw_text` (`engine.py:506-521`) over a `[台語]` text, without the server: a sentence the cache does
    /// not have is `error.NoTranslation` (the reference asks `ZH2TW_URL` there; this plugin never opens one).
    pub fn translate(self: *const Frontend, a: std.mem.Allocator, text: []const u8) Error![]const u8 {
        if (std.mem.indexOfScalar(u8, text, '{') != null) return a.dupe(u8, text);
        const tw_only = "毋袂佇咧矣閣攏啥遮遐佮欲予阮恁逐蹛个濟媠𪜶𣍐囡";
        const whole = self.zh2tw.get(trimWhile(text, isSpace));
        if (whole != null and !containsAny(text, tw_only)) return a.dupe(u8, whole.?);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            const n = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadUtf8;
            i += n;
            const cp = std.unicode.utf8Decode(text[i - n ..][0..n]) catch return error.BadUtf8;
            if (cp != '。' and cp != '！' and cp != '？' and cp != '!' and cp != '?') continue;
            try self.translatePart(a, &out, text[start..i], tw_only);
            start = i;
        }
        if (start < text.len) try self.translatePart(a, &out, text[start..], tw_only);
        return out.toOwnedSlice(a);
    }

    fn translatePart(self: *const Frontend, a: std.mem.Allocator, out: *std.ArrayList(u8), part: []const u8, tw_only: []const u8) Error!void {
        const t = trimWhile(part, isSpace);
        if (t.len == 0 or containsAny(part, tw_only)) {
            try out.appendSlice(a, part);
            return;
        }
        try out.appendSlice(a, self.zh2tw.get(t) orelse return error.NoTranslation);
    }
};

fn isHan(cp: u21) bool {
    return (cp >= 0x3400 and cp <= 0x9FFF) or (cp >= 0x20000 and cp <= 0x3FFFF);
}

/// A character of `set` (a UTF-8 string of characters) occurs in `text`.
fn containsAny(text: []const u8, set: []const u8) bool {
    var i: usize = 0;
    while (i < set.len) {
        const n = std.unicode.utf8ByteSequenceLength(set[i]) catch return false;
        if (std.mem.indexOf(u8, text, set[i..][0..n]) != null) return true;
        i += n;
    }
    return false;
}

fn byteToCp(cps: Cps, off: usize) usize {
    var lo: usize = 0;
    var hi: usize = cps.at.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cps.at[mid].start < off) lo = mid + 1 else hi = mid;
    }
    return lo;
}

fn atBoundary(cps: Cps, off: usize) bool {
    if (off == cps.text.len) return true;
    const k = byteToCp(cps, off);
    return k < cps.at.len and cps.at[k].start == off;
}

fn validate(text: []const u8, cps: Cps, spans: []const Span, words: []const Word) Error!void {
    for (spans) |s| {
        if (s.a > s.b or s.b > text.len or !atBoundary(cps, s.a) or !atBoundary(cps, s.b)) return error.BadSpan;
    }
    for (words) |w| {
        if (w.a > w.b or w.b > text.len or !atBoundary(cps, w.a) or !atBoundary(cps, w.b)) return error.BadSpan;
    }
}

const Builder = struct {
    a: std.mem.Allocator,
    front: *const Frontend,
    text: []const u8,
    cps: []const Cp,
    groups: std.ArrayList(Group),
    unknown: std.ArrayList([]const u8),
    zh_spans: std.ArrayList([2]usize),
    han_mode: bool,
    cut: []bool,

    fn zhReading(self: *const Builder, key: []const u8) ?[]const u8 {
        if (self.han_mode) {
            return if (std.mem.eql(u8, key, "大家")) "tai7 ke1" else null;
        }
        for (ZH) |e| if (std.mem.eql(u8, e.key, key)) return e.val;
        return null;
    }

    fn slice(self: *const Builder, chars: []const usize, i: usize, j: usize) []const u8 {
        return self.text[self.cps[chars[i]].start .. self.cps[chars[j - 1]].start + self.cps[chars[j - 1]].len];
    }

    fn guardBlocks(self: *const Builder, chars: []const usize, i: usize, m: usize) bool {
        const n = chars.len;
        var j = i + 1;
        while (j < i + m) : (j += 1) {
            var l = i + m - j + 1;
            while (l <= 4) : (l += 1) {
                if (j + l <= n and self.front.words.has(self.slice(chars, j, j + l))) return true;
            }
        }
        return false;
    }

    /// `TLFront.read` (`tl_front.py:40-54`): a run of Han characters -> readings, longest first; a dictionary word
    /// that starts inside a stretch and runs past its end blocks it.
    fn readAppend(self: *Builder, chars: []const usize) Error!void {
        const n = chars.len;
        var i: usize = 0;
        while (i < n) {
            var m: usize = 4;
            var matched = false;
            while (m >= 1) : (m -= 1) {
                if (i + m > n) continue;
                const key = self.slice(chars, i, i + m);
                const zh = self.zhReading(key);
                const r: ?[]const u8 = zh orelse self.front.han2tl.get(key);
                const reading = r orelse continue;
                // `tl_front.py:48`: a stretch that is itself a word of the word list is never blocked by a word
                // that starts inside it (`茶杯` + `仔` must not hide the word `茶杯`).
                if (m > 1 and zh == null and !self.front.words.has(key) and self.guardBlocks(chars, i, m)) continue;
                if (zh != null) {
                    try self.zh_spans.append(self.a, .{ chars[i], chars[i + m - 1] + 1 });
                }
                var syl: std.ArrayList([]const u8) = .empty;
                var it = std.mem.tokenizeAny(u8, reading, " \t\n\r");
                while (it.next()) |s| try syl.append(self.a, s);
                try self.groups.append(self.a, .{
                    .a = self.cps[chars[i]].start,
                    .b = self.cps[chars[i + m - 1]].start + self.cps[chars[i + m - 1]].len,
                    .syl = try syl.toOwnedSlice(self.a),
                });
                i += m;
                matched = true;
                break;
            }
            if (!matched) {
                const c = self.cps[chars[i]];
                try self.unknown.append(self.a, self.text[c.start .. c.start + c.len]);
                i += 1;
            }
        }
    }

    /// `TLFront.__call__`'s `plain` (`tl_front.py:63-75`): maximal runs of Han characters, cut at the segmenter's
    /// boundaries unless the text is written Taiwanese.
    fn plain(self: *Builder, start: usize, end: usize) Error!void {
        var run: std.ArrayList(usize) = .empty;
        defer run.deinit(self.a);
        var i = start;
        while (i <= end) : (i += 1) {
            const h = i < end and isHan(self.cps[i].cp);
            if (h and !(run.items.len > 0 and self.cut[i])) {
                try run.append(self.a, i);
                continue;
            }
            if (run.items.len > 0) try self.readAppend(run.items);
            run.clearRetainingCapacity();
            if (h) try run.append(self.a, i);
        }
    }
};

/// `Engine.place_readings` (`engine.py:597-607`): the place's reading of every character of a stretch the front
/// end read itself (one syllable per character), except where the caller gave a reading.
fn placeReadings(a: std.mem.Allocator, front: *const Frontend, groups: []const Group, place: []const u8, spans: []const Span, cps: Cps) Error![]Group {
    const out = try a.alloc(Group, groups.len);
    for (groups, 0..) |g, gi| {
        var syl = g.syl;
        const a_cp = byteToCp(cps, g.a);
        const b_cp = byteToCp(cps, g.b);
        var overlapped = false;
        for (spans) |sp| {
            if (sp.a < g.b and g.a < sp.b) overlapped = true;
        }
        if (b_cp - a_cp == g.syl.len and !overlapped) {
            const copy = try a.alloc([]const u8, g.syl.len);
            for (g.syl, 0..) |s, k| {
                const c = cps.at[a_cp + k];
                const ch = cps.text[c.start .. c.start + c.len];
                const r = try accentReading(a, front, ch, s, place);
                copy[k] = if (phones(r, false) != null) r else s;
            }
            syl = copy;
        }
        out[gi] = .{ .a = g.a, .b = g.b, .syl = syl };
    }
    return out;
}

/// `Engine.tl_links` (`engine.py:523-559`): per group, per syllable, whether it is joined to the next one. A
/// `{台:...}` reading written with hyphens says so itself; otherwise the word list over the Han characters.
fn sandhiLinks(a: std.mem.Allocator, front: *const Frontend, groups: []const Group, spans: []const Span, zh_spans: []const [2]usize, cps: Cps) Error![]const []const bool {
    const n = cps.at.len;
    var blocked = try a.alloc(bool, n);
    @memset(blocked, false);
    for (zh_spans) |r| for (r[0]..r[1]) |i| {
        blocked[i] = true;
    };
    for (spans) |sp| {
        var i = byteToCp(cps, sp.a);
        const e = byteToCp(cps, sp.b);
        while (i < e) : (i += 1) blocked[i] = true;
    }
    var joined = try a.alloc(bool, n);
    @memset(joined, false);
    var run: std.ArrayList(usize) = .empty;
    defer run.deinit(a);
    var i: usize = 0;
    while (i <= n) : (i += 1) {
        const h = i < n and isHan(cps.at[i].cp) and !blocked[i];
        if (h) {
            try run.append(a, i);
            continue;
        }
        if (run.items.len > 0) {
            const bits = try linker(a, front, cps, run.items);
            for (run.items, bits) |j, bit| joined[j] = bit;
        }
        run.clearRetainingCapacity();
    }
    var own_char = try a.alloc(?bool, n);
    @memset(own_char, null);
    var own_group = try a.alloc(?[]const bool, spans.len);
    @memset(own_group, null);
    for (spans, 0..) |sp, k| {
        const parsed = try parseTailo(a, sp.tl, true);
        var ch: std.ArrayList(usize) = .empty;
        defer ch.deinit(a);
        var c = byteToCp(cps, sp.a);
        const e = byteToCp(cps, sp.b);
        while (c < e) : (c += 1) if (isHan(cps.at[c].cp)) try ch.append(a, c);
        const hyphen = std.mem.indexOfScalar(u8, sp.tl, '-') != null;
        if (ch.items.len == parsed.syllables.len) {
            if (hyphen) {
                for (ch.items, parsed.links) |ci, bit| own_char[ci] = bit;
            } else {
                const bits = try linker(a, front, cps, ch.items);
                for (ch.items, bits) |ci, bit| own_char[ci] = bit;
            }
        } else if (hyphen) {
            own_group[k] = parsed.links;
        }
    }
    const out = try a.alloc([]bool, groups.len);
    for (groups, 0..) |g, gi| {
        const a_cp = byteToCp(cps, g.a);
        const b_cp = byteToCp(cps, g.b);
        var zh = false;
        for (zh_spans) |r| if (r[0] == a_cp and r[1] == b_cp) {
            zh = true;
        };
        var links = try a.alloc(bool, g.syl.len);
        if (zh) {
            @memset(links, true);
            if (links.len > 0) links[links.len - 1] = false;
        } else if (b_cp - a_cp == g.syl.len) {
            for (links, 0..) |*l, k| l.* = own_char[a_cp + k] orelse joined[a_cp + k];
        } else {
            var from_span: ?[]const bool = null;
            for (spans, 0..) |sp, k| {
                if (sp.a == g.a and sp.b == g.b) from_span = own_group[k];
            }
            if (from_span) |f| {
                if (f.len == g.syl.len) {
                    @memcpy(links, f);
                } else {
                    @memset(links, true);
                    if (links.len > 0) links[links.len - 1] = false;
                }
            } else {
                @memset(links, true);
                if (links.len > 0) links[links.len - 1] = false;
            }
        }
        out[gi] = links;
    }
    for (out, 0..) |links, k| {
        if (k + 1 < out.len and links.len > 0 and links[links.len - 1] and groups[k + 1].a != groups[k].b) {
            links[links.len - 1] = false;
        }
    }
    if (out.len > 0 and out[out.len - 1].len > 0) out[out.len - 1][out[out.len - 1].len - 1] = false;
    const res = try a.alloc([]const bool, out.len);
    for (out, 0..) |m, k| res[k] = m;
    return res;
}

const LONGEST = 6;

/// `tl_words.Linker.__call__` (`tl_words.py:20-27`): longest match over the word list, left to right.
fn linker(a: std.mem.Allocator, front: *const Frontend, cps: Cps, chars: []const usize) Error![]bool {
    const n = chars.len;
    const out = try a.alloc(bool, n);
    @memset(out, false);
    var i: usize = 0;
    while (i < n) {
        var m: usize = @min(LONGEST, n - i);
        var done = false;
        while (m > 1) : (m -= 1) {
            const key = cps.text[cps.at[chars[i]].start .. cps.at[chars[i + m - 1]].start + cps.at[chars[i + m - 1]].len];
            if (front.words.get(key)) |bits| {
                if (bits.len != m) return error.BadTable;
                for (0..m) |k| out[i + k] = bits[k] == '1';
                i += m;
                done = true;
                break;
            }
        }
        if (!done) i += 1;
    }
    return out;
}

/// `nan/tl_front.py:17-28` verbatim: Mandarin words that Taiwanese says with another word. A Mandarin word said with
/// other Taiwanese words is one word of its own (the engine's `tl_links`); the map is tried before the reading table.
const ZH = [_]struct { key: []const u8, val: []const u8 }{
    .{ .key = "不", .val = "m7" },
    .{ .key = "不是", .val = "m7 si7" },
    .{ .key = "沒有", .val = "bo5" },
    .{ .key = "沒", .val = "bo5" },
    .{ .key = "在", .val = "ti7" },
    .{ .key = "很", .val = "tsin1" },
    .{ .key = "非常", .val = "tsiok4" },
    .{ .key = "也", .val = "ma7" },
    .{ .key = "和", .val = "kap4" },
    .{ .key = "跟", .val = "kap4" },
    .{ .key = "與", .val = "kap4" },
    .{ .key = "這", .val = "tse1" },
    .{ .key = "那", .val = "he1" },
    .{ .key = "這個", .val = "tsit4 e5" },
    .{ .key = "那個", .val = "hit4 e5" },
    .{ .key = "這些", .val = "tsia1 e5" },
    .{ .key = "那些", .val = "hia1 e5" },
    .{ .key = "這裡", .val = "tsia1" },
    .{ .key = "那裡", .val = "hia1" },
    .{ .key = "這樣", .val = "an2 ne1" },
    .{ .key = "那樣", .val = "an2 ne1" },
    .{ .key = "他", .val = "i1" },
    .{ .key = "她", .val = "i1" },
    .{ .key = "它", .val = "i1" },
    .{ .key = "妳", .val = "li2" },
    .{ .key = "您", .val = "li2" },
    .{ .key = "我們", .val = "guan2" },
    .{ .key = "你們", .val = "lin2" },
    .{ .key = "他們", .val = "in1" },
    .{ .key = "她們", .val = "in1" },
    .{ .key = "咱們", .val = "lan2" },
    .{ .key = "自己", .val = "ka1 ki7" },
    .{ .key = "什麼", .val = "siann2 mih4" },
    .{ .key = "甚麼", .val = "siann2 mih4" },
    .{ .key = "怎麼", .val = "an2 tsuann2" },
    .{ .key = "怎樣", .val = "an2 tsuann2" },
    .{ .key = "怎麼樣", .val = "an2 tsuann2" },
    .{ .key = "為什麼", .val = "ui7 siann2 mih4" },
    .{ .key = "誰", .val = "siang2" },
    .{ .key = "哪裡", .val = "to2 ui7" },
    .{ .key = "哪", .val = "to2" },
    .{ .key = "多少", .val = "gua7 tse7" },
    .{ .key = "現在", .val = "tsit4 ma2" },
    .{ .key = "今天", .val = "kin1 a2 jit8" },
    .{ .key = "明天", .val = "bin5 a2 tsai3" },
    .{ .key = "昨天", .val = "tsa1 hng1" },
    .{ .key = "後天", .val = "au7 jit8" },
    .{ .key = "早上", .val = "tsa2 khi2" },
    .{ .key = "中午", .val = "tiong1 tau3" },
    .{ .key = "下午", .val = "e7 poo1" },
    .{ .key = "晚上", .val = "am3 si5" },
    .{ .key = "小孩", .val = "gin2 a2" },
    .{ .key = "孩子", .val = "gin2 a2" },
    .{ .key = "東西", .val = "mih8 kiann7" },
    .{ .key = "喜歡", .val = "kah4 i3" },
    .{ .key = "知道", .val = "tsai1 iann2" },
    .{ .key = "不知道", .val = "m7 tsai1" },
    .{ .key = "漂亮", .val = "sui2" },
    .{ .key = "吃", .val = "tsiah8" },
    .{ .key = "喝", .val = "lim1" },
    .{ .key = "說", .val = "kong2" },
    .{ .key = "給", .val = "hoo7" },
    .{ .key = "要", .val = "beh4" },
    .{ .key = "不要", .val = "mai3" },
    .{ .key = "想", .val = "siunn7" },
    .{ .key = "會", .val = "e7" },
    .{ .key = "不會", .val = "be7" },
    .{ .key = "可以", .val = "e7 sai2" },
    .{ .key = "不可以", .val = "be7 sai2" },
    .{ .key = "能", .val = "e7 tang3" },
    .{ .key = "不能", .val = "be7 tang3" },
    .{ .key = "謝謝", .val = "to1 sia7" },
    .{ .key = "對不起", .val = "phainn2 se3" },
    .{ .key = "沒關係", .val = "bo5 iau3 kin2" },
    .{ .key = "一起", .val = "tso3 hue2" },
    .{ .key = "還", .val = "iau2" },
    .{ .key = "都", .val = "long2" },
    .{ .key = "就", .val = "to7" },
    .{ .key = "才", .val = "tsiah4" },
    .{ .key = "再", .val = "koh4" },
    .{ .key = "又", .val = "koh4" },
    .{ .key = "被", .val = "hoo7" },
    .{ .key = "把", .val = "ka7" },
    .{ .key = "嗎", .val = "bo5" },
    .{ .key = "呢", .val = "ne1" },
    .{ .key = "吧", .val = "lah4" },
    .{ .key = "了", .val = "ah4" },
    .{ .key = "回家", .val = "tng2 khi3 tshu3" },
    .{ .key = "高興", .val = "huann1 hi2" },
    .{ .key = "時候", .val = "si5 tsun7" },
    .{ .key = "事情", .val = "tai7 tsi3" },
    .{ .key = "工作", .val = "khang1 khue3" },
    .{ .key = "睡覺", .val = "khun3" },
    .{ .key = "下雨", .val = "loh8 hoo7" },
    .{ .key = "太陽", .val = "jit8 thau5" },
    .{ .key = "月亮", .val = "gueh8 niu5" },
    .{ .key = "大家", .val = "tak8 ke1" },
    .{ .key = "今年", .val = "kin1 ni5" },
    .{ .key = "明年", .val = "me5 ni5" },
    .{ .key = "去年", .val = "ku7 ni5" },
    .{ .key = "一個", .val = "tsit8 e5" },
    .{ .key = "兩個", .val = "nng7 e5" },
    .{ .key = "一下", .val = "tsit8 e7" },
    .{ .key = "起來", .val = "khi2 lai5" },
    .{ .key = "回來", .val = "tng2 lai5" },
    .{ .key = "出去", .val = "tshut4 khi3" },
    .{ .key = "進來", .val = "jip8 lai5" },
    .{ .key = "裡面", .val = "lai7 te2" },
    .{ .key = "外面", .val = "gua7 khau2" },
    .{ .key = "前面", .val = "thau5 tsing5" },
    .{ .key = "後面", .val = "au7 piah4" },
    .{ .key = "每天", .val = "tak8 kang1" },
    .{ .key = "已經", .val = "i2 king1" },
    .{ .key = "因為", .val = "in1 ui7" },
    .{ .key = "所以", .val = "soo2 i2" },
    .{ .key = "但是", .val = "tan7 si7" },
    .{ .key = "可是", .val = "m7 koh4" },
    .{ .key = "如果", .val = "na7 si7" },
    .{ .key = "還是", .val = "iah8 si7" },
    .{ .key = "或是", .val = "iah8 si7" },
    .{ .key = "一定", .val = "it4 ting7" },
    .{ .key = "真的", .val = "tsin1 e5" },
    .{ .key = "房子", .val = "tshu3" },
    .{ .key = "車子", .val = "tshia1" },
    .{ .key = "衣服", .val = "sann1" },
    .{ .key = "鞋子", .val = "e5" },
    .{ .key = "眼睛", .val = "bak8 tsiu1" },
    .{ .key = "頭髮", .val = "thau5 mng5" },
    .{ .key = "肚子", .val = "pak4 too2" },
    .{ .key = "太太", .val = "thai3 thai3" },
    .{ .key = "先生", .val = "sian1 sinn1" },
    .{ .key = "醫生", .val = "i1 sing1" },
    .{ .key = "便宜", .val = "siok8" },
    .{ .key = "貴", .val = "kui3" },
    .{ .key = "地方", .val = "soo2 tsai7" },
    .{ .key = "一樣", .val = "kang5 khuan2" },
    .{ .key = "聊天", .val = "khai1 kang2" },
    .{ .key = "玩", .val = "tshit4 tho5" },
    .{ .key = "走", .val = "kiann5" },
    .{ .key = "找", .val = "tshue7" },
    .{ .key = "拿", .val = "theh8" },
    .{ .key = "站", .val = "khia7" },
    .{ .key = "哭", .val = "khau3" },
    .{ .key = "笑", .val = "tshio3" },
    .{ .key = "怕", .val = "kiann1" },
    .{ .key = "累", .val = "thiam2" },
    .{ .key = "熱", .val = "juah8" },
    .{ .key = "冷", .val = "kuann5" },
};

// ── tests ──

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn packPath() ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_TAIWANESE_PACK") orelse return null;
    return std.mem.span(z);
}

fn openFixture(a: std.mem.Allocator) !?fixture.Fixture {
    const path = fixture.fixturePath("TAIWANESE") orelse return null;
    return try fixture.Fixture.open(a, path);
}

fn item(v: std.json.Value, i: usize) std.json.Value {
    return v.array.items[i];
}

fn str(v: std.json.Value) []const u8 {
    return v.string;
}

fn int(v: std.json.Value) i64 {
    return v.integer;
}

/// "tl_tsh <vowel> <coda>" into a caller buffer; a syllable is at most 6 parts.
fn namesInto(buf: []u8, list: []const Part) []const u8 {
    var n: usize = 0;
    for (list, 0..) |p, k| {
        if (k > 0) {
            buf[n] = ' ';
            n += 1;
        }
        const s = p.slice();
        @memcpy(buf[n..][0..s.len], s);
        n += s.len;
    }
    return buf[0..n];
}

fn rowsInto(buf: []u8, ids: []const u16) []const u8 {
    var n: usize = 0;
    var one: [8]u8 = undefined;
    for (ids, 0..) |id, k| {
        if (k > 0) {
            buf[n] = ' ';
            n += 1;
        }
        const s = rowId(id, &one);
        @memcpy(buf[n..][0..s.len], s);
        n += s.len;
    }
    return buf[0..n];
}

test "tts_bluemagpie_v2 taiwanese: the tone rules against the syllables they rewrite" {
    try testing.expectEqual(@as(u8, '2'), toneOf("6", false));
    try testing.expectEqual(@as(u8, '5'), toneOf("9", false));
    try testing.expectEqual(@as(u8, '3'), toneOf("3", false));
    try testing.expectEqual(@as(u8, '1'), toneOf("0", false));
    try testing.expectEqual(@as(u8, '4'), toneOf("0", true));
    // the tone rides on every vowel; 6 -> 2, a checked final gets 4, no tone digit gets 1
    const a6 = phones("a6", false).?;
    const a2 = phones("a2", false).?;
    try testing.expectEqual(a2.slice()[0].row, a6.slice()[0].row);
    try testing.expectEqualStrings("tl_a2", a6.slice()[0].slice());
    const ah = phones("ah", false).?;
    try testing.expectEqualStrings("tl_a4", ah.slice()[0].slice());
    try testing.expectEqualStrings("tl_hc", ah.slice()[1].slice());
    const plain = phones("a", false).?;
    try testing.expectEqualStrings("tl_a1", plain.slice()[0].slice());
    try testing.expectEqual(@as(u16, 217), plain.slice()[0].row);
    // the syllabic nasals and the codas
    const hng = phones("hng5", false).?;
    try testing.expectEqualStrings("tl_h", hng.slice()[0].slice());
    try testing.expectEqualStrings("tl_ng5", hng.slice()[1].slice());
    try testing.expectEqualStrings("tl_ngc", phones("ang1", false).?.slice()[1].slice());
    try testing.expectEqualStrings("tl_m7", phones("m7", false).?.slice()[0].slice());
    // nasal vowels nest inside the 122 symbols
    try testing.expectEqualStrings("tl_a~1", phones("ann1", false).?.slice()[0].slice());
    try testing.expectEqualStrings("tl_oo~8", phones("oonn8", false).?.slice()[0].slice());
    // not Tâi-lô
    try testing.expect(phones("xyz", false) == null);
    try testing.expect(phones("aaaa", false) == null);
    try testing.expect(phones("anng1", false) == null); // 'nn' removed leaves 'ag'
    try testing.expect(phones("ai4a", false) == null);
    try testing.expect(phones("", false) == null);
    var buf: [8]u8 = undefined;
    try testing.expectEqualStrings("nan_u200", rowId(200, &buf));
    try testing.expectEqualStrings("nan_u419", rowId(419, &buf));
}

test "tts_bluemagpie_v2 taiwanese: a joined syllable takes its sandhi row, and only a tone-bearing symbol moves" {
    const plain = phones("tsit8", false).?;
    const joined = phones("tsit8", true).?;
    for (plain.slice(), joined.slice()) |p, j| {
        if (p.row >= 217 and p.row <= 314) {
            try testing.expectEqual(p.row + sandhi_base - row_base - 17, j.row);
        } else {
            try testing.expectEqual(p.row, j.row);
        }
        if (p.row >= 217 and p.row <= 314) {
            const want = try std.fmt.allocPrint(testing.allocator, "{s}s", .{p.slice()});
            defer testing.allocator.free(want);
            try testing.expectEqualStrings(want, j.slice());
        } else {
            try testing.expectEqualStrings(p.slice(), j.slice());
        }
    }
    try testing.expectEqualStrings("tl_i8s", joined.slice()[1].slice());
    try testing.expectEqualStrings("tl_tc", joined.slice()[2].slice());
    try testing.expectEqual(@as(u16, 322), phones("a1", true).?.slice()[0].row);
    try testing.expectEqual(@as(u16, 419), phones("ng8", true).?.slice()[0].row);
}

test "tts_bluemagpie_v2 taiwanese: Tâi-lô text parses with tone marks, digits, hyphens and the alternates" {
    const ta = try parseTailo(testing.allocator, "hó-tsia̍h tsi̍t-khùn-á", true);
    defer ta.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 5), ta.syllables.len);
    try testing.expectEqualStrings("ho2", ta.syllables[0]);
    try testing.expectEqualStrings("tsiah8", ta.syllables[1]);
    try testing.expectEqualStrings("tsit8", ta.syllables[2]);
    try testing.expectEqualStrings("khun3", ta.syllables[3]);
    try testing.expectEqualStrings("a2", ta.syllables[4]);
    try testing.expectEqualSlices(bool, &.{ true, false, true, true, false }, ta.links);
    const up = try parseTailo(testing.allocator, "HÓ-TSIA̍H8", true);
    defer up.deinit(testing.allocator);
    try testing.expectEqualStrings("ho2", up.syllables[0]);
    try testing.expectEqualStrings("tsiah8", up.syllables[1]);
    const oo = try parseTailo(testing.allocator, "mo͘", false);
    defer oo.deinit(testing.allocator);
    try testing.expectEqualStrings("moo1", oo.syllables[0]);
    const nasal = try parseTailo(testing.allocator, "moⁿ", false);
    defer nasal.deinit(testing.allocator);
    try testing.expectEqualStrings("monn1", nasal.syllables[0]);
    const none = try parseTailo(testing.allocator, "。，", false);
    defer none.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), none.syllables.len);
}

test "tts_bluemagpie_v2 taiwanese: the two general accent rules and their words" {
    const a = testing.allocator;
    const bue = try rewriteOne(a, "買", "be2", false, false);
    defer if (bue.ptr != "be2".ptr) a.free(bue);
    try testing.expectEqualStrings("bue2", bue);
    const bue_in = try rewriteOne(a, "買", "bue2", false, false);
    defer if (bue_in.ptr != "bue2".ptr) a.free(bue_in);
    try testing.expectEqualStrings("bue2", bue_in);
    const be = try rewriteOne(a, "買", "be2", true, false);
    try testing.expectEqualStrings("be2", be);
    const lit = try rewriteOne(a, "日", "jit8", true, true);
    defer a.free(lit);
    try testing.expectEqualStrings("lit8", lit);
    const jit = try rewriteOne(a, "日", "jit8", true, false);
    try testing.expectEqualStrings("jit8", jit);
    const desc = (try accentDesc(a, true, true)).?;
    defer a.free(desc);
    try testing.expectEqualStrings("腔調：偏漳、日字讀l", desc);
    const only = (try accentDesc(a, false, null)).?;
    defer a.free(only);
    try testing.expectEqualStrings("腔調：偏泉", only);
    try testing.expect((try accentDesc(a, null, null)) == null);
}

test "tts_bluemagpie_v2 taiwanese: the place in the description, its patterns and the words it leaves" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { d: []const u8, place: ?[]const u8, rest: ?[]const u8 }{
        .{ .d = "臺北腔，語氣溫和", .place = "臺北", .rest = "語氣溫和" },
        .{ .d = "用宜蘭口音", .place = "宜蘭", .rest = null },
        .{ .d = "宜蘭，語氣溫和", .place = "宜蘭", .rest = "語氣溫和" },
        .{ .d = "南部", .place = "高雄", .rest = null },
        .{ .d = "來自新竹的工程師", .place = null, .rest = "來自新竹的工程師" },
        .{ .d = "台北腔", .place = "臺北", .rest = null },
        .{ .d = "通行腔", .place = "高雄", .rest = null },
        .{ .d = "腔調：臺北", .place = "臺北", .rest = null },
        .{ .d = "臺北的人", .place = null, .rest = "臺北的人" },
        .{ .d = "鹿港腔，語氣溫和", .place = "鹿港", .rest = "語氣溫和" },
    };
    for (cases) |c| {
        const got = try placeOf(a, c.d);
        try testing.expectEqual(c.place != null, got.place != null);
        if (c.place) |p| try testing.expectEqualStrings(p, got.place.?);
        try testing.expectEqual(c.rest == null, got.rest == null);
        if (c.rest) |r| try testing.expectEqualStrings(r, got.rest.?);
    }
}

test "tts_bluemagpie_v2 taiwanese: every hand-written Mandarin word reads with the Tâi-lô phones" {
    for (ZH) |e| {
        var it = std.mem.tokenizeAny(u8, e.val, " \t\n\r");
        while (it.next()) |s| try testing.expect(phones(s, false) != null);
    }
}

test "tts_bluemagpie_v2 taiwanese: phones against the reference on every enumerated syllable, joined and unjoined" {
    var fx = (try openFixture(testing.allocator)) orelse return error.SkipZigTest;
    defer fx.deinit();
    const cases = try fx.list(null, "phones");
    var bad: usize = 0;
    for (cases) |c| {
        if (c != .array) return error.BadFixture;
        const syl = str(item(c, 0));
        const joined = int(item(c, 1)) != 0;
        const want_syms = str(item(c, 2));
        const want_rows = str(item(c, 3));
        const got = phones(syl, joined) orelse {
            std.debug.print("taiwanese phones: {s} ({s}) refused\n", .{ syl, if (joined) "joined" else "plain" });
            bad += 1;
            continue;
        };
        var sym_buf: [96]u8 = undefined;
        var row_buf: [96]u8 = undefined;
        const syms = namesInto(&sym_buf, got.slice());
        var ids: [6]u16 = undefined;
        for (got.slice(), 0..) |p, k| ids[k] = p.row;
        const row_ids = rowsInto(&row_buf, ids[0..got.len]);
        if (!std.mem.eql(u8, syms, want_syms) or !std.mem.eql(u8, row_ids, want_rows)) {
            std.debug.print("taiwanese phones: {s} ({s}):\n  symbols {s}\n  expected {s}\n  rows {s}\n  expected {s}\n", .{
                syl, if (joined) "joined" else "plain", syms, want_syms, row_ids, want_rows,
            });
            bad += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), bad);
    // The enumeration's own count; the real bundle's fixture appends its recorded syllable inventory on top.
    try testing.expect(cases.len >= 42352);
}

fn spansOf(v: std.json.Value) ![]Span {
    var out = std.ArrayList(Span).empty;
    for (v.array.items) |s| {
        try out.append(testing.allocator, .{ .a = @intCast(int(item(s, 0))), .b = @intCast(int(item(s, 1))), .tl = str(item(s, 2)) });
    }
    return out.toOwnedSlice(testing.allocator);
}

fn wordsOf(v: std.json.Value) ![]Word {
    var out = std.ArrayList(Word).empty;
    for (v.array.items) |w| {
        try out.append(testing.allocator, .{ .a = @intCast(int(item(w, 0))), .b = @intCast(int(item(w, 1))) });
    }
    return out.toOwnedSlice(testing.allocator);
}

fn groupsOf(v: std.json.Value) ![]Group {
    var out = std.ArrayList(Group).empty;
    for (v.array.items) |g| {
        const syl_v = item(g, 2);
        const syl = try testing.allocator.alloc([]const u8, syl_v.array.items.len);
        for (syl_v.array.items, 0..) |s, k| syl[k] = str(s);
        try out.append(testing.allocator, .{ .a = @intCast(int(item(g, 0))), .b = @intCast(int(item(g, 1))), .syl = syl });
    }
    return out.toOwnedSlice(testing.allocator);
}

fn freeGroups(groups: []Group) void {
    for (groups) |g| testing.allocator.free(g.syl);
    testing.allocator.free(groups);
}

fn optString(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |s| s,
        .null => null,
        else => null,
    };
}

test "tts_bluemagpie_v2 taiwanese: the front end against the reference on the text bank" {
    var fx = (try openFixture(testing.allocator)) orelse return error.SkipZigTest;
    defer fx.deinit();
    const pp = packPath() orelse return error.SkipZigTest;
    var front = try Frontend.load(testing.allocator, pp);
    defer front.deinit();
    const cases = try fx.list(null, "texts");
    var run_cases: usize = 0;
    var errors_seen: usize = 0;
    for (cases) |c| {
        const text = str(try fixture.Fixture.at(c, "text"));
        const spans = try spansOf(try fixture.Fixture.at(c, "spans"));
        defer testing.allocator.free(spans);
        const words = try wordsOf(try fixture.Fixture.at(c, "words"));
        defer testing.allocator.free(words);
        const description = optString(try fixture.Fixture.at(c, "description"));
        const want_groups = try groupsOf(try fixture.Fixture.at(c, "groups"));
        defer freeGroups(want_groups);
        const want_unknown = try fixture.Fixture.at(c, "unknown");
        const want_place = optString(try fixture.Fixture.at(c, "place"));
        const want_desc = optString(try fixture.Fixture.at(c, "description_out"));
        const has_error = fixture.Fixture.at(c, "error") != error.BadFixture;

        if (has_error) {
            errors_seen += 1;
            try testing.expectError(error.NoReading, front.run(testing.allocator, text, spans, words, description));
            continue;
        }
        var res = front.run(testing.allocator, text, spans, words, description) catch |err| {
            std.debug.print("taiwanese front end: {s}: {s}\n", .{ text, @errorName(err) });
            return err;
        };
        defer res.deinit();
        run_cases += 1;
        if (want_groups.len != res.groups.len)
            std.debug.print("taiwanese front end: {s}: {d} groups, want {d}\n", .{ text, res.groups.len, want_groups.len });
        try testing.expectEqual(want_groups.len, res.groups.len);
        for (want_groups, res.groups, 0..) |wg, rg, gi| {
            if (wg.a != rg.a or wg.b != rg.b or wg.syl.len != rg.syl.len) {
                std.debug.print("taiwanese front end: {s}: group {d}: span {d}..{d} {d} syllables, want {d}..{d} {d}\n", .{
                    text, gi, rg.a, rg.b, rg.syl.len, wg.a, wg.b, wg.syl.len,
                });
                return error.TestUnexpectedResult;
            }
            try testing.expectEqual(wg.a, rg.a);
            try testing.expectEqual(wg.b, rg.b);
            try testing.expectEqual(wg.syl.len, rg.syl.len);
            for (wg.syl, rg.syl) |w, r| {
                if (!std.mem.eql(u8, w, r)) {
                    std.debug.print("taiwanese front end: {s}: group {d}: syllable {s} != {s}\n", .{ text, gi, r, w });
                    return error.TestUnexpectedResult;
                }
            }
        }
        try testing.expectEqual(want_unknown.array.items.len, res.unknown.len);
        for (want_unknown.array.items, res.unknown) |w, r| try testing.expectEqualStrings(str(w), r);
        try testing.expectEqual(want_place != null, res.place != null);
        if (want_place) |p| try testing.expectEqualStrings(p, res.place.?);
        try testing.expectEqual(want_desc != null, res.description != null);
        if (want_desc) |d| try testing.expectEqualStrings(d, res.description.?);

        const want_links = try fixture.Fixture.at(c, "links");
        const want_rows = try fixture.Fixture.at(c, "rows");
        for (want_links.array.items, res.links, 0..) |wl, rl, gi| {
            try testing.expectEqual(wl.array.items.len, rl.len);
            for (wl.array.items, rl) |w, r| {
                const wb = switch (w) {
                    .bool => |b| b,
                    .integer => |i| i != 0,
                    else => return error.BadFixture,
                };
                if (wb != r) {
                    std.debug.print("taiwanese front end: {s}: group {d}: {any} has link {any} (want {any})\n", .{ text, gi, rl, r, wb });
                    return error.TestUnexpectedResult;
                }
            }
        }
        for (want_rows.array.items, res.rows, 0..) |wr, rr, gi| {
            try testing.expectEqual(wr.array.items.len, rr.len);
            for (wr.array.items, rr) |ws, rs| {
                var got_buf: [96]u8 = undefined;
                var want_buf: [96]u8 = undefined;
                const got = rowsInto(&got_buf, rs);
                var wn: usize = 0;
                for (ws.array.items, 0..) |wi, k| {
                    if (k > 0) {
                        want_buf[wn] = ' ';
                        wn += 1;
                    }
                    const w = str(wi);
                    @memcpy(want_buf[wn..][0..w.len], w);
                    wn += w.len;
                }
                const want = want_buf[0..wn];
                if (!std.mem.eql(u8, want, got)) {
                    std.debug.print("taiwanese front end: {s}: group {d} rows {s} != {s}\n", .{ text, gi, got, want });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
    try testing.expect(run_cases >= 150);
    std.debug.print("\n[taiwanese] {d} texts, {d} refused by name\n", .{ run_cases, errors_seen });
}

test "tts_bluemagpie_v2 taiwanese: the translation cache, a hit or a named miss" {
    var fx = (try openFixture(testing.allocator)) orelse return error.SkipZigTest;
    defer fx.deinit();
    const pp = packPath() orelse return error.SkipZigTest;
    var front = try Frontend.load(testing.allocator, pp);
    defer front.deinit();
    const cases = try fx.list(null, "translations");
    for (cases) |c| {
        const text = str(try fixture.Fixture.at(c, "text"));
        const miss = fixture.Fixture.at(c, "miss") != error.BadFixture;
        if (miss) {
            try testing.expectError(error.NoTranslation, front.translate(testing.allocator, text));
        } else {
            const want = str(try fixture.Fixture.at(c, "out"));
            const got = try front.translate(testing.allocator, text);
            defer testing.allocator.free(got);
            try testing.expectEqualStrings(want, got);
        }
    }
}

test "tts_bluemagpie_v2 taiwanese: the place table is built from the dictionary's ODS exactly as the reference builds it" {
    const a = testing.allocator;
    var fx = (try openFixture(a)) orelse return error.SkipZigTest;
    defer fx.deinit();
    const ods_v = try fixture.Fixture.at(fx.root, "ods");
    const pack = packPath() orelse return error.SkipZigTest;
    var buf: [4096]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/kautian.ods", .{pack});
    var sha: [32]u8 = undefined;
    {
        const io = std.Io.Threaded.global_single_threaded.io();
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadFixture;
        defer f.close(io);
        var rb: [1 << 16]u8 = undefined;
        var rs = f.reader(io, &rb);
        const body = try rs.interface.allocRemaining(a, .limited(16 << 20));
        defer a.free(body);
        std.crypto.hash.sha2.Sha256.hash(body, &sha, .{});
    }
    const hex = std.fmt.bytesToHex(sha, .lower);
    try testing.expectEqualStrings(str(fixture.Fixture.at(ods_v, "sha256") catch return error.BadFixture), &hex);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const got = try ods.regions(arena.allocator(), .{ .path = path });
    const want = fixture.Fixture.at(ods_v, "regions") catch return error.BadFixture;
    try testing.expectEqual(want.object.count(), got.len);
    for (got) |r| {
        const rows_v = want.object.get(r.ch) orelse {
            std.debug.print("taiwanese ods: unexpected character {s}\n", .{r.ch});
            return error.TestUnexpectedResult;
        };
        try testing.expectEqual(rows_v.array.items.len, r.rows.len);
        for (rows_v.array.items, r.rows) |row_v, row| {
            try testing.expectEqual(row_v.object.count(), row.len);
            for (row) |q| {
                const syl = row_v.object.get(PLACES[q.place]) orelse {
                    std.debug.print("taiwanese ods: {s}: unexpected place {s}\n", .{ r.ch, PLACES[q.place] });
                    return error.TestUnexpectedResult;
                };
                try testing.expectEqualStrings(syl.string, q.syl);
            }
        }
    }

    const bad = fixture.Fixture.at(ods_v, "bad") catch return error.BadFixture;
    var it = bad.object.iterator();
    while (it.next()) |e| {
        const b64 = e.value_ptr.string;
        const Decoder = std.base64.standard.Decoder;
        const n = Decoder.calcSizeForSlice(b64) catch return error.BadFixture;
        const bytes = try a.alloc(u8, n);
        defer a.free(bytes);
        Decoder.decode(bytes, b64) catch return error.BadFixture;
        if (ods.regions(arena.allocator(), .{ .bytes = bytes })) |_| {
            std.debug.print("taiwanese ods: {s} was accepted\n", .{e.key_ptr.*});
            return error.TestUnexpectedResult;
        } else |err| {
            if (err != error.BadTable and err != error.BadUtf8) {
                std.debug.print("taiwanese ods: {s}: {any}\n", .{ e.key_ptr.*, err });
                return error.TestUnexpectedResult;
            }
        }
    }
}
