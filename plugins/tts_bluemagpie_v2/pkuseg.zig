//! pkuseg 1.0.2 (spacy-pkuseg, MIT) as a media plugin needs it: the character CRF of `spacy_ontonotes` with its
//! 35-tag `postag` pass (`spacy_pkuseg/__init__.py:300-336`, `postag/__init__.py:28-57`), then the token pipeline
//! BlueMagpie-TTS V2 builds on it (`renderer-v5/mfa_lite/__init__.py:348-410`) and the source spans its front end
//! derives from the tokens (`renderer-v5/mfa_frontend.py:169-230`, minus the dictionary and G2P lookups).
//!
//! Reference revision 458703a485. Third-party code: `spacy_pkuseg/{__init__,feature_extractor,inference,config}.py`,
//! `postag/{__init__,feature_extractor}.py`, `hanziconv/{hanziconv,charmap}.py`, read as installed.
//!
//! Nothing here needs MLX: the pack (`tools/pack_pkuseg.py`) carries both weight vectors, both sorted feature tables,
//! the unigram, the Postprocesser dictionary, the tag names, hanziconv's two character tables and the Unicode tables
//! the front end reads from Python (`unicodedata.normalize('NFKC', ...)`, `str.lower`, category P/Z, category Nd).
//! Everything is little-endian and every table starts with a header carrying its counts; a short or inconsistent
//! file is `error.BadPack`, never a walk past the end.
//!
//! The port is exact where the reference is: f32 weight rows accumulated in f64 (the brief measured f32 lossless on
//! 30 sentences and the corpus test replays it), Viterbi run right to left with the two tie rules of
//! `inference.pyx:81-96`, `get_slice_str`'s off-by-one, the `**Num`/`**Letter` substitution, the `unigram` gate on
//! word features, the drop-then-split-then-join order of the token pipeline and the hanziconv round trip.

const std = @import("std");

pub const Error = error{
    OutOfMemory,
    BadPack,
    InvalidUtf8,
    /// `mfa_frontend.py:202-203`: a token does not map back onto the next original characters.
    TokenizedWordOriginalSpanMismatch,
    /// `mfa_frontend.py:205`: the tokens did not cover every original character.
    OriginalCharactersNotFullyMapped,
    /// Python indexes `positions[cursor]` at `mfa_frontend.py:204`; that index is out of range (only reachable when
    /// U+0130 is present, whose lowercase is two codepoints but one `positions` entry).
    SpanOutOfRange,
};

/// One word of `cut`: its bytes in the cut input, the `postag` tag name, and its byte span in that input.
pub const Word = struct {
    text: []const u8,
    tag: []const u8,
    begin: usize,
    end: usize,
};

pub const Kind = enum { ordinary_word, number };

/// One unit of `mfa_frontend.prepare`: a token with the span of the original characters it came from, or a run of
/// Unicode decimal digits, which the front end keeps as its own unit.
pub const Unit = struct {
    text: []const u8,
    begin: usize,
    end: usize,
    kind: Kind,
};

// ── byte helpers ──

fn u32At(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[i..][0..4], .little);
}

fn f32At(bytes: []const u8, i: usize) f32 {
    return @bitCast(u32At(bytes, i));
}

fn cpLenByte(b: u8) u3 {
    return std.unicode.utf8ByteSequenceLength(b) catch 1;
}

fn cpAt(s: []const u8, i: usize) u21 {
    return switch (cpLenByte(s[i])) {
        1 => s[i],
        2 => std.unicode.utf8Decode2(s[i..][0..2].*) catch 0,
        3 => std.unicode.utf8Decode3(s[i..][0..3].*) catch 0,
        else => std.unicode.utf8Decode4(s[i..][0..4].*) catch 0,
    };
}

fn encodeCp(cp: u21, out: *[4]u8) []const u8 {
    const n = std.unicode.utf8Encode(cp, out) catch return "";
    return out[0..n];
}

fn cpCount(s: []const u8) usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < s.len) : (n += 1) i += cpLenByte(s[i]);
    return n;
}

/// The byte length of the first `k` codepoints, or null when `s` is shorter.
fn byteAfterCp(s: []const u8, k: usize) ?usize {
    var i: usize = 0;
    var n: usize = 0;
    while (n < k) : (n += 1) {
        if (i >= s.len) return null;
        i += cpLenByte(s[i]);
    }
    return i;
}

/// The byte offset of the last `k` codepoints, or null when `s` is shorter.
fn byteBeforeCp(s: []const u8, k: usize) ?usize {
    const total = cpCount(s);
    if (k > total) return null;
    return byteAfterCp(s, total - k);
}

fn isSpaceCp(cp: u21) bool {
    // Python str.isspace(): the characters `str.strip()`/`str.split()` use (`spacy_pkuseg/__init__.py:303,311`).
    return switch (cp) {
        0x09...0x0d, 0x1c...0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

fn isOpenBracket(cp: u21) bool {
    return cp == '<' or cp == '(' or cp == '{' or cp == '[';
}

/// `renderer-v5/mfa_frontend.py:23`.
fn isNonlexical(cp: u21) bool {
    return switch (cp) {
        0x2e, 0x2c, 0x3001, 0x3002, 0x21, 0x3f, 0x3b, 0x3a, 0xff0c, 0xff01, 0xff1f, 0xff1b, 0xff1a => true,
        0x22, 0x27, 0x201c, 0x201d, 0x2018, 0x2019, 0x300c, 0x300d, 0x300e, 0x300f => true,
        0x28, 0x29, 0xff08, 0xff09, 0x5b, 0x5d, 0x3010, 0x3011, 0x3014, 0x3015 => true,
        0x3008, 0x3009, 0x300a, 0x300b, 0x2026, 0x22ef, 0x2014, 0x2013, 0x2d => true,
        else => false,
    };
}

fn startsWithAny(s: []const u8, comptime set: []const u21) bool {
    if (s.len == 0) return false;
    const cp = cpAt(s, 0);
    inline for (set) |c| if (cp == c) return true;
    return false;
}

fn endsWithAny(s: []const u8, comptime set: []const u21) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    var last: usize = 0;
    while (i < s.len) : (i += cpLenByte(s[i])) last = i;
    const cp = cpAt(s, last);
    inline for (set) |c| if (cp == c) return true;
    return false;
}

const open_set = [_]u21{ '<', '(', '{', '[' };
const close_set = [_]u21{ '>', ')', '}', ']' };
const join_set = [_]u21{ '-', '_', '~' };

/// A feature-key buffer. A key longer than the buffer sets `over`: the postag table's longest key is 40 bytes, so
/// such a key cannot match and the lookup is skipped instead of truncating.
const Buf = struct {
    b: [160]u8 = undefined,
    n: usize = 0,
    over: bool = false,

    fn reset(self: *Buf) void {
        self.n = 0;
        self.over = false;
    }
    fn put(self: *Buf, s: []const u8) void {
        if (self.n + s.len > self.b.len) {
            self.over = true;
            return;
        }
        @memcpy(self.b[self.n..][0..s.len], s);
        self.n += s.len;
    }
    fn putDigit(self: *Buf, d: u8) void {
        if (self.n + 1 > self.b.len) {
            self.over = true;
            return;
        }
        self.b[self.n] = d;
        self.n += 1;
    }
    fn slice(self: *const Buf) []const u8 {
        return self.b[0..self.n];
    }
};

/// `get_slice_str` (`feature_extractor.pyx:18-23`): the first `length` nodes from `start`, or null when
/// `start < 0`, `start >= all_len`, or `start + length > all_len`. The last case is the off-by-one the brief names:
/// a slice that ends exactly at `all_len` is kept, one starting at `all_len` is not.
fn joinSlice(nodes: []const []const u8, start: isize, length: usize, all_len: usize, out: []u8) ?usize {
    if (start < 0 or start >= @as(isize, @intCast(all_len))) return null;
    const s: usize = @intCast(start);
    if (s + length > all_len) return null;
    var n: usize = 0;
    var i = s;
    while (i < s + length) : (i += 1) {
        const node = nodes[i];
        @memcpy(out[n..][0..node.len], node);
        n += node.len;
    }
    return n;
}

/// `_num_letter_normalize_char` (`feature_extractor.pyx:200-206`): `config.num` wins over `config.letter`, and any
/// other character keeps its own bytes.
fn substituteCp(num: *const CpSet, letter: *const CpSet, cp: u21, raw: []const u8) []const u8 {
    if (num.has(cp)) return "**Num";
    if (letter.has(cp)) return "**Letter";
    return raw;
}

// ── the pack's tables ──

fn checkHeader(bytes: []const u8, comptime magic: []const u8, count: *u32, aux: *u32) Error!void {
    if (bytes.len < 16) return error.BadPack;
    if (!std.mem.eql(u8, bytes[0..4], magic)) return error.BadPack;
    if (u32At(bytes, 4) != 1) return error.BadPack;
    count.* = u32At(bytes, 8);
    aux.* = u32At(bytes, 12);
}

/// A sorted string table: (count+1) u32 offsets, then the key blob. Lookup is a binary search over the blob, which
/// is what the reference's `feature_to_idx` dict does in one hash (`feature_extractor.pyx:30-190`).
const Strings = struct {
    bytes: []u8,
    n: usize,
    blob_at: usize,

    fn load(bytes: []u8) Error!Strings {
        var n: u32 = undefined;
        var blob: u32 = undefined;
        try checkHeader(bytes, "PKS1", &n, &blob);
        const off_at: usize = 16;
        const count: usize = n;
        if (bytes.len != off_at + 4 * (count + 1) + blob) return error.BadPack;
        if (u32At(bytes, off_at) != 0) return error.BadPack;
        if (u32At(bytes, off_at + 4 * count) != blob) return error.BadPack;
        const blob_at = off_at + 4 * (count + 1);
        var prev: []const u8 = "";
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const s = u32At(bytes, off_at + 4 * i);
            const e = u32At(bytes, off_at + 4 * (i + 1));
            if (e <= s) return error.BadPack;
            const cur = bytes[blob_at + s .. blob_at + e];
            if (i > 0 and std.mem.order(u8, prev, cur) != .lt) return error.BadPack;
            prev = cur;
        }
        return .{ .bytes = bytes, .n = count, .blob_at = blob_at };
    }

    fn deinit(self: *Strings, a: std.mem.Allocator) void {
        a.free(self.bytes);
    }

    fn at(self: *const Strings, i: usize) []const u8 {
        const s = u32At(self.bytes, 16 + 4 * i);
        const e = u32At(self.bytes, 16 + 4 * (i + 1));
        return self.bytes[self.blob_at + s .. self.blob_at + e];
    }

    fn get(self: *const Strings, key: []const u8) ?u32 {
        var lo: usize = 0;
        var hi: usize = self.n;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, self.at(mid), key)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return @intCast(mid),
            }
        }
        return null;
    }
};

/// `weights.npz`: f32 rows, node block then the tag-to-tag block (`inference.pyx:106-125`).
const Weights = struct {
    bytes: []u8,
    n: usize,

    fn load(bytes: []u8) Error!Weights {
        var n: u32 = undefined;
        var aux: u32 = undefined;
        try checkHeader(bytes, "PKW1", &n, &aux);
        if (bytes.len != 16 + 4 * @as(usize, n)) return error.BadPack;
        return .{ .bytes = bytes, .n = @as(usize, n) };
    }

    fn deinit(self: *Weights, a: std.mem.Allocator) void {
        a.free(self.bytes);
    }

    fn at(self: *const Weights, i: usize) f32 {
        return f32At(self.bytes, 16 + 4 * i);
    }
};

/// Tag names in index order: the reference builds `idx_to_tag` from `tag_to_idx`
/// (`spacy_pkuseg/__init__.py:238-241`, `postag/__init__.py:19-21`).
const Tags = struct {
    bytes: []u8,
    n: usize,

    fn load(bytes: []u8) Error!Tags {
        var n: u32 = undefined;
        var aux: u32 = undefined;
        try checkHeader(bytes, "PKT1", &n, &aux);
        var off: usize = 16;
        var i: usize = 0;
        const count: usize = n;
        while (i < count) : (i += 1) {
            if (off + 4 > bytes.len) return error.BadPack;
            const len = @as(usize, u32At(bytes, off));
            off += 4 + len;
            if (off > bytes.len) return error.BadPack;
        }
        if (off != bytes.len) return error.BadPack;
        return .{ .bytes = bytes, .n = count };
    }

    fn deinit(self: *Tags, a: std.mem.Allocator) void {
        a.free(self.bytes);
    }

    fn at(self: *const Tags, i: usize) []const u8 {
        var off: usize = 16;
        var k: usize = 0;
        while (k < i) : (k += 1) off += 4 + @as(usize, u32At(self.bytes, off));
        const len = @as(usize, u32At(self.bytes, off));
        return self.bytes[off + 4 .. off + 4 + len];
    }
};

const Pair = struct {
    cp: u32,
    to: u32,
};

/// hanziconv's two 2704-codepoint tables. `HanziConv.__convert` looks a character up with `str.find` on one table
/// and reads the same index of the other, so the first occurrence of a repeated character wins
/// (`hanziconv/hanziconv.py:47-67`).
const Hanzi = struct {
    bytes: []u8,
    to_simplified: []Pair,
    to_traditional: []Pair,

    fn load(a: std.mem.Allocator, bytes: []u8) Error!Hanzi {
        var n: u32 = undefined;
        var aux: u32 = undefined;
        try checkHeader(bytes, "PKH1", &n, &aux);
        if (bytes.len != 16 + 8 * @as(usize, n)) return error.BadPack;
        const count: usize = n;
        const simplified = try a.alloc(Pair, count);
        errdefer a.free(simplified);
        const traditional = try a.alloc(Pair, count);
        errdefer a.free(traditional);
        var i: usize = 0;
        while (i < count) : (i += 1) {
            simplified[i] = .{ .cp = u32At(bytes, 16 + 8 * i), .to = u32At(bytes, 16 + 8 * i + 4) };
            traditional[i] = .{ .cp = u32At(bytes, 16 + 8 * i + 4), .to = u32At(bytes, 16 + 8 * i) };
        }
        defer a.free(simplified);
        defer a.free(traditional);
        return fromPairs(a, bytes, simplified, traditional);
    }

    /// The same tables built from character strings, for the unit tests: `simplified[i]` and `traditional[i]` are
    /// one pair.
    fn fromStrings(a: std.mem.Allocator, simplified: []const u8, traditional: []const u8) Error!Hanzi {
        const n = cpCount(simplified);
        if (n != cpCount(traditional)) return error.BadPack;
        const s = try a.alloc(Pair, n);
        defer a.free(s);
        const t = try a.alloc(Pair, n);
        defer a.free(t);
        const bytes = try a.alloc(u8, 0);
        errdefer a.free(bytes);
        var i: usize = 0;
        var j: usize = 0;
        var k: usize = 0;
        while (i < simplified.len) : (k += 1) {
            s[k] = .{ .cp = cpAt(simplified, i), .to = cpAt(traditional, j) };
            t[k] = .{ .cp = cpAt(traditional, j), .to = cpAt(simplified, i) };
            i += cpLenByte(simplified[i]);
            j += cpLenByte(traditional[j]);
        }
        return fromPairs(a, bytes, s, t);
    }

    fn fromPairs(a: std.mem.Allocator, bytes: []u8, simplified: []Pair, traditional: []Pair) Error!Hanzi {
        // A pair's `cp` is the character read from that table; `to` is the character at the same index of the other.
        const sorted_s = try firstOccurrences(a, simplified);
        errdefer a.free(sorted_s);
        const sorted_t = try firstOccurrences(a, traditional);
        return .{ .bytes = bytes, .to_simplified = sorted_t, .to_traditional = sorted_s };
    }

    fn firstOccurrences(a: std.mem.Allocator, pairs: []Pair) Error![]Pair {
        // Sort by codepoint, keeping the earliest table index for a repeated codepoint.
        const Indexed = struct { cp: u32, to: u32, idx: usize };
        const items = try a.alloc(Indexed, pairs.len);
        defer a.free(items);
        for (pairs, 0..) |p, i| items[i] = .{ .cp = p.cp, .to = p.to, .idx = i };
        std.mem.sort(Indexed, items, {}, struct {
            fn lt(_: void, x: Indexed, y: Indexed) bool {
                if (x.cp != y.cp) return x.cp < y.cp;
                return x.idx < y.idx;
            }
        }.lt);
        var out: std.ArrayList(Pair) = .empty;
        defer out.deinit(a);
        var last: ?u32 = null;
        for (items) |it| {
            if (last != null and last.? == it.cp) continue;
            last = it.cp;
            try out.append(a, .{ .cp = it.cp, .to = it.to });
        }
        return out.toOwnedSlice(a);
    }

    fn deinit(self: *Hanzi, a: std.mem.Allocator) void {
        a.free(self.bytes);
        a.free(self.to_simplified);
        a.free(self.to_traditional);
    }

    fn lookup(pairs: []const Pair, cp: u21) ?u32 {
        var lo: usize = 0;
        var hi: usize = pairs.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (pairs[mid].cp == cp) return pairs[mid].to;
            if (pairs[mid].cp < cp) lo = mid + 1 else hi = mid;
        }
        return null;
    }

    fn toSimplified(self: *const Hanzi, cp: u21) u21 {
        return @intCast(lookup(self.to_simplified, cp) orelse cp);
    }

    fn toTraditional(self: *const Hanzi, cp: u21) u21 {
        return @intCast(lookup(self.to_traditional, cp) orelse cp);
    }

    fn convert(self: *const Hanzi, a: std.mem.Allocator, text: []const u8, comptime traditional: bool) Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            const n = cpLenByte(text[i]);
            const cp = cpAt(text, i);
            const mapped = if (traditional) self.toTraditional(cp) else self.toSimplified(cp);
            if (mapped == cp) {
                try out.appendSlice(a, text[i .. i + n]);
            } else {
                var tmp: [4]u8 = undefined;
                try out.appendSlice(a, encodeCp(mapped, &tmp));
            }
            i += n;
        }
        return out.toOwnedSlice(a);
    }
};

/// A sorted codepoint map: `PKU1` entries of (codepoint, blob offset, blob length).
const CpMap = struct {
    bytes: []u8,
    n: usize,
    data_at: usize,

    fn load(bytes: []u8) Error!CpMap {
        var n: u32 = undefined;
        var blob: u32 = undefined;
        try checkHeader(bytes, "PKU1", &n, &blob);
        if (bytes.len != 16 + 12 * @as(usize, n) + blob) return error.BadPack;
        const count: usize = n;
        const data_at = 16 + 12 * count;
        var last: ?u32 = null;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const cp = u32At(bytes, 16 + 12 * i);
            const off = u32At(bytes, 16 + 12 * i + 4);
            const len = u32At(bytes, 16 + 12 * i + 8);
            if (@as(u64, off) + @as(u64, len) > blob) return error.BadPack;
            if (last != null and cp <= last.?) return error.BadPack;
            last = cp;
        }
        return .{ .bytes = bytes, .n = count, .data_at = data_at };
    }

    fn deinit(self: *CpMap, a: std.mem.Allocator) void {
        a.free(self.bytes);
    }

    fn get(self: *const CpMap, cp: u21) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.n;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const at = 16 + 12 * mid;
            const c = u32At(self.bytes, at);
            if (c == cp) {
                const off = @as(usize, u32At(self.bytes, at + 4));
                const len = @as(usize, u32At(self.bytes, at + 8));
                return self.bytes[self.data_at + off .. self.data_at + off + len];
            }
            if (c < cp) lo = mid + 1 else hi = mid;
        }
        return null;
    }
};

/// A sorted, disjoint codepoint range set: `PKR1`.
const Ranges = struct {
    bytes: []u8,
    n: usize,

    fn load(bytes: []u8) Error!Ranges {
        var n: u32 = undefined;
        var aux: u32 = undefined;
        try checkHeader(bytes, "PKR1", &n, &aux);
        if (bytes.len != 16 + 8 * @as(usize, n)) return error.BadPack;
        const count: usize = n;
        var last: ?u32 = null;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const lo = u32At(bytes, 16 + 8 * i);
            const hi = u32At(bytes, 16 + 8 * i + 4);
            if (hi < lo) return error.BadPack;
            if (last != null and lo <= last.?) return error.BadPack;
            last = hi;
        }
        return .{ .bytes = bytes, .n = count };
    }

    fn deinit(self: *Ranges, a: std.mem.Allocator) void {
        a.free(self.bytes);
    }

    fn has(self: *const Ranges, cp: u21) bool {
        var lo: usize = 0;
        var hi: usize = self.n;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const a_ = u32At(self.bytes, 16 + 8 * mid);
            const b_ = u32At(self.bytes, 16 + 8 * mid + 4);
            if (cp < a_) {
                hi = mid;
            } else if (cp > b_) {
                lo = mid + 1;
            } else return true;
        }
        return false;
    }
};

/// A codepoint set built from one of the model's own strings (`config.num`, `config.letter`, the keyword list).
const CpSet = struct {
    cps: []u32,

    fn fromString(a: std.mem.Allocator, s: []const u8) Error!CpSet {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(a);
        var i: usize = 0;
        while (i < s.len) {
            try list.append(a, cpAt(s, i));
            i += cpLenByte(s[i]);
        }
        std.mem.sort(u32, list.items, {}, std.sort.asc(u32));
        var n: usize = 0;
        for (list.items) |cp| {
            if (n == 0 or list.items[n - 1] != cp) {
                list.items[n] = cp;
                n += 1;
            }
        }
        list.shrinkRetainingCapacity(n);
        return .{ .cps = try list.toOwnedSlice(a) };
    }

    fn deinit(self: *CpSet, a: std.mem.Allocator) void {
        a.free(self.cps);
    }

    fn has(self: *const CpSet, cp: u21) bool {
        var lo: usize = 0;
        var hi: usize = self.cps.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.cps[mid] == cp) return true;
            if (self.cps[mid] < cp) lo = mid + 1 else hi = mid;
        }
        return false;
    }
};

// ── the segmenter ──

pub const Segmenter = struct {
    alloc: std.mem.Allocator,
    seg_w: Weights,
    seg_feat: Strings,
    seg_unigram: Strings,
    seg_dict: Strings,
    seg_tags: Tags,
    postag_w: Weights,
    postag_feat: Strings,
    postag_tags: Tags,
    hanzi: Hanzi,
    nfkc: CpMap,
    lower: CpMap,
    pz: Ranges,
    nd: Ranges,
    num: CpSet,
    letter: CpSet,
    keywords: CpSet,
    word_max: usize,
    word_min: usize,
    /// The longest `postag` feature key in the table: a longer key cannot be in it, so the lookup is skipped
    /// instead of building an unbounded string.
    postag_key_max: usize,

    /// The tables are read once, at load: each file is checked against its header, and its keys against sortedness,
    /// so a truncated or reordered pack is refused instead of searched.
    pub fn load(a: std.mem.Allocator, dir: []const u8) Error!Segmenter {
        const meta_bytes = try loadFile(a, dir, "meta.json");
        defer a.free(meta_bytes);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const Meta = struct {
            format: u32,
            n_tag: u32,
            n_feature: u32,
            n_tag_postag: u32,
            n_feature_postag: u32,
            word_max: u32,
            word_min: u32,
            num: []const u8,
            letter: []const u8,
            keywords: []const u8,
        };
        const meta = std.json.parseFromSliceLeaky(Meta, arena.allocator(), meta_bytes, .{ .ignore_unknown_fields = true }) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.BadPack;
        if (meta.format != 1 or meta.word_min < 2 or meta.word_max < meta.word_min or meta.word_max - meta.word_min + 1 > 8)
            return error.BadPack;

        var num = try CpSet.fromString(a, meta.num);
        errdefer num.deinit(a);
        var letter = try CpSet.fromString(a, meta.letter);
        errdefer letter.deinit(a);
        var keywords = try CpSet.fromString(a, meta.keywords);
        errdefer keywords.deinit(a);

        var seg_w = try loadWeights(a, dir, "seg/weights.bin");
        errdefer seg_w.deinit(a);
        var seg_feat = try loadStrings(a, dir, "seg/feat.bin");
        errdefer seg_feat.deinit(a);
        var seg_unigram = try loadStrings(a, dir, "seg/unigram.bin");
        errdefer seg_unigram.deinit(a);
        var seg_dict = try loadStrings(a, dir, "seg/dict.bin");
        errdefer seg_dict.deinit(a);
        var seg_tags = try loadTags(a, dir, "seg/tag.bin");
        errdefer seg_tags.deinit(a);
        var postag_w = try loadWeights(a, dir, "postag/weights.bin");
        errdefer postag_w.deinit(a);
        var postag_feat = try loadStrings(a, dir, "postag/feat.bin");
        errdefer postag_feat.deinit(a);
        var postag_tags = try loadTags(a, dir, "postag/tag.bin");
        errdefer postag_tags.deinit(a);
        var hanzi = try loadHanzi(a, dir);
        errdefer hanzi.deinit(a);
        var nfkc = try loadCpMap(a, dir, "unicode/nfkc.bin");
        errdefer nfkc.deinit(a);
        var lower = try loadCpMap(a, dir, "unicode/lower.bin");
        errdefer lower.deinit(a);
        var pz = try loadRanges(a, dir, "unicode/pz.bin");
        errdefer pz.deinit(a);
        var nd = try loadRanges(a, dir, "unicode/nd.bin");
        errdefer nd.deinit(a);

        if (seg_tags.n == 0 or postag_tags.n == 0) return error.BadPack;
        if (seg_w.n < seg_tags.n * seg_tags.n or seg_w.n % seg_tags.n != 0) return error.BadPack;
        const seg_feature = seg_w.n / seg_tags.n - seg_tags.n;
        if (seg_tags.n != meta.n_tag or seg_feature != meta.n_feature) return error.BadPack;
        if (postag_w.n < postag_tags.n * postag_tags.n or postag_w.n % postag_tags.n != 0) return error.BadPack;
        const postag_feature = postag_w.n / postag_tags.n - postag_tags.n;
        if (postag_tags.n != meta.n_tag_postag or postag_feature != meta.n_feature_postag) return error.BadPack;

        var postag_key_max: usize = 0;
        var ki: usize = 0;
        while (ki < postag_feat.n) : (ki += 1) postag_key_max = @max(postag_key_max, postag_feat.at(ki).len);

        return .{
            .alloc = a,
            .seg_w = seg_w,
            .seg_feat = seg_feat,
            .seg_unigram = seg_unigram,
            .seg_dict = seg_dict,
            .seg_tags = seg_tags,
            .postag_w = postag_w,
            .postag_feat = postag_feat,
            .postag_tags = postag_tags,
            .hanzi = hanzi,
            .nfkc = nfkc,
            .lower = lower,
            .pz = pz,
            .nd = nd,
            .num = num,
            .letter = letter,
            .keywords = keywords,
            .word_max = meta.word_max,
            .word_min = meta.word_min,
            .postag_key_max = postag_key_max,
        };
    }

    pub fn deinit(self: *Segmenter) void {
        const a = self.alloc;
        self.seg_w.deinit(a);
        self.seg_feat.deinit(a);
        self.seg_unigram.deinit(a);
        self.seg_dict.deinit(a);
        self.seg_tags.deinit(a);
        self.postag_w.deinit(a);
        self.postag_feat.deinit(a);
        self.postag_tags.deinit(a);
        self.hanzi.deinit(a);
        self.nfkc.deinit(a);
        self.lower.deinit(a);
        self.pz.deinit(a);
        self.nd.deinit(a);
        self.num.deinit(a);
        self.letter.deinit(a);
        self.keywords.deinit(a);
    }

    /// What the segmenter allocated: every table's bytes.
    pub fn bytes(self: *const Segmenter) usize {
        return self.seg_w.bytes.len + self.seg_feat.bytes.len + self.seg_unigram.bytes.len + self.seg_dict.bytes.len +
            self.seg_tags.bytes.len + self.postag_w.bytes.len + self.postag_feat.bytes.len + self.postag_tags.bytes.len +
            self.hanzi.bytes.len + self.hanzi.to_simplified.len * @sizeOf(Pair) + self.hanzi.to_traditional.len * @sizeOf(Pair) +
            self.nfkc.bytes.len + self.lower.bytes.len + self.pz.bytes.len + self.nd.bytes.len +
            (self.num.cps.len + self.letter.cps.len + self.keywords.cps.len) * @sizeOf(u32);
    }

    // ── cut ──

    /// `spacy_pkuseg.pkuseg.cut` with `postag=True`, no user dictionary: strip, split on whitespace, cut each chunk,
    /// merge with the Postprocesser dictionary (`__init__.py:123-186`), then one 35-tag pass over every word.
    pub fn cut(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(Word)) Error!void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        const base = out.items.len;
        const txt = stripSpace(text);
        const txt_off = @intFromPtr(txt.ptr) - @intFromPtr(text.ptr);
        var i: usize = 0;
        while (i < txt.len) {
            const n = cpLenByte(txt[i]);
            if (isSpaceCp(cpAt(txt, i))) {
                i += n;
                continue;
            }
            const start = i;
            while (i < txt.len and !isSpaceCp(cpAt(txt, i))) i += cpLenByte(txt[i]);
            const from = out.items.len;
            try self.segCut(a, text, txt_off + start, txt[start..i], out);
            try self.postprocess(a, text, out, from);
        }
        try self.postag(a, out.items[base..]);
    }

    fn segCut(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, chunk_off: usize, chunk: []const u8, out: *std.ArrayList(Word)) Error!void {
        const nt = self.seg_tags.n;
        const n_cp = cpCount(chunk);
        if (n_cp == 0) return;
        const nodes = try a.alloc([]const u8, n_cp);
        defer a.free(nodes);
        const offsets = try a.alloc(usize, n_cp + 1);
        defer a.free(offsets);
        var i: usize = 0;
        var k: usize = 0;
        while (i < chunk.len) : (k += 1) {
            offsets[k] = i;
            const n = cpLenByte(chunk[i]);
            nodes[k] = self.nodeText(cpAt(chunk, i), chunk[i .. i + n]);
            i += n;
        }
        offsets[n_cp] = chunk.len;

        const node = try a.alloc(f64, n_cp * nt);
        defer a.free(node);
        @memset(node, 0);
        var row: usize = 0;
        while (row < n_cp) : (row += 1) {
            self.segNodeScores(nodes, row, node[row * nt ..][0..nt]);
        }
        const tags = try a.alloc(u32, n_cp);
        defer a.free(tags);
        const edge = try edgeScores(a, &self.seg_w, nt);
        defer a.free(edge);
        try viterbi(a, nt, node, edge, tags);
        // The tag walk (`spacy_pkuseg/__init__.py:286-296`) is over the raw characters: a tag containing "B" opens
        // a word, both `B` and `B_single`.
        var start: u32 = 0;
        var idx: u32 = 1;
        while (idx < tags.len) : (idx += 1) {
            if (std.mem.indexOfScalar(u8, self.seg_tags.at(tags[idx]), 'B') != null) {
                try out.append(a, .{
                    .text = text[chunk_off + offsets[start] .. chunk_off + offsets[idx]],
                    .tag = "",
                    .begin = chunk_off + offsets[start],
                    .end = chunk_off + offsets[idx],
                });
                start = idx;
            }
        }
        try out.append(a, .{
            .text = text[chunk_off + offsets[start] .. chunk_off + offsets[n_cp]],
            .tag = "",
            .begin = chunk_off + offsets[start],
            .end = chunk_off + offsets[n_cp],
        });
    }

    /// `normalize_text` (`feature_extractor.pyx:187-215`): the eight keyword characters become `&`, then any
    /// character of `config.num` is `**Num` and any of `config.letter` is `**Letter`.
    fn nodeText(self: *const Segmenter, cp: u21, raw: []const u8) []const u8 {
        if (self.keywords.has(cp)) return "&";
        return substituteCp(&self.num, &self.letter, cp, raw);
    }

    fn segNodeScores(self: *const Segmenter, nodes: []const []const u8, idx: usize, row: []f64) void {
        var buf: Buf = .{};
        // `$$` is feature index 0 itself, not a lookup.
        self.addSegIdx(row, 0);
        const c = nodes[idx];
        buf.reset();
        buf.put("c.");
        buf.put(c);
        self.addSeg(row, &buf);
        if (idx > 0) {
            const prev = nodes[idx - 1];
            buf.reset();
            buf.put("c-1.");
            buf.put(prev);
            self.addSeg(row, &buf);
            buf.reset();
            buf.put("c-1c.");
            buf.put(prev);
            buf.put(".");
            buf.put(c);
            self.addSeg(row, &buf);
        }
        if (idx + 1 < nodes.len) {
            const next = nodes[idx + 1];
            buf.reset();
            buf.put("c1.");
            buf.put(next);
            self.addSeg(row, &buf);
            buf.reset();
            buf.put("cc1.");
            buf.put(c);
            buf.put(".");
            buf.put(next);
            self.addSeg(row, &buf);
        }
        if (idx > 1) {
            const pp = nodes[idx - 2];
            buf.reset();
            buf.put("c-2.");
            buf.put(pp);
            self.addSeg(row, &buf);
            buf.reset();
            buf.put("c-2c-1.");
            buf.put(pp);
            buf.put(".");
            buf.put(nodes[idx - 1]);
            self.addSeg(row, &buf);
        }
        if (idx + 2 < nodes.len) {
            buf.reset();
            buf.put("c2.");
            buf.put(nodes[idx + 2]);
            self.addSeg(row, &buf);
        }
        var pre_in: WordSlices = .{};
        var post_in: WordSlices = .{};
        var pre_ex: WordSlices = .{};
        var post_ex: WordSlices = .{};
        var j: usize = 0;
        var l = self.word_max;
        while (l >= self.word_min) : (l -= 1) {
            const start: isize = @as(isize, @intCast(idx)) - @as(isize, @intCast(l)) + 1;
            self.fillSlice(nodes, start, l, &pre_in, j);
            if (pre_in.ok[j]) {
                buf.reset();
                buf.put("w-1.");
                buf.put(pre_in.at(j));
                self.addSeg(row, &buf);
            }
            self.fillSlice(nodes, @intCast(idx), l, &post_in, j);
            if (post_in.ok[j]) {
                buf.reset();
                buf.put("w1.");
                buf.put(post_in.at(j));
                self.addSeg(row, &buf);
            }
            self.fillSlice(nodes, @as(isize, @intCast(idx)) - @as(isize, @intCast(l)), l, &pre_ex, j);
            self.fillSlice(nodes, @as(isize, @intCast(idx)) + 1, l, &post_ex, j);
            j += 1;
        }
        j = 0;
        while (j < self.word_max - self.word_min + 1) : (j += 1) {
            var k: usize = 0;
            while (k < self.word_max - self.word_min + 1) : (k += 1) {
                buf.reset();
                buf.put("ww.l.");
                buf.put(pre_ex.part(j));
                buf.put("*");
                buf.put(post_in.part(k));
                self.addSeg(row, &buf);
            }
        }
        j = 0;
        while (j < self.word_max - self.word_min + 1) : (j += 1) {
            var k: usize = 0;
            while (k < self.word_max - self.word_min + 1) : (k += 1) {
                buf.reset();
                buf.put("ww.r.");
                buf.put(pre_in.part(j));
                buf.put("*");
                buf.put(post_ex.part(k));
                self.addSeg(row, &buf);
            }
        }
    }

    fn fillSlice(self: *const Segmenter, nodes: []const []const u8, start: isize, l: usize, ws: *WordSlices, j: usize) void {
        if (joinSlice(nodes, start, l, nodes.len, ws.buf[j][0..])) |len| {
            ws.len[j] = len;
            ws.ok[j] = self.seg_unigram.get(ws.buf[j][0..len]) != null;
        } else {
            ws.len[j] = 0;
            ws.ok[j] = false;
        }
    }

    fn addSegIdx(self: *const Segmenter, row: []f64, idx: usize) void {
        const nt = row.len;
        const at = idx * nt;
        var s: usize = 0;
        while (s < nt) : (s += 1) row[s] += @as(f64, self.seg_w.at(at + s));
    }

    fn addSeg(self: *const Segmenter, row: []f64, buf: *const Buf) void {
        if (buf.over) return;
        if (self.seg_feat.get(buf.slice())) |idx| self.addSegIdx(row, idx);
    }

    /// The Postprocesser merge (`spacy_pkuseg/__init__.py:157-175`): for runs of 7 down to 2 words whose
    /// concatenation is in `dicts/default.pkl`, merge unless every part is also in it. `common_words` is empty for
    /// this model (`config.models_with_dict` has no `spacy_ontonotes`), so the first branch never fires.
    fn postprocess(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(Word), from: usize) Error!void {
        var m: usize = 7;
        while (m >= 2) : (m -= 1) {
            if (out.items.len - from < m) continue;
            var end: isize = @as(isize, @intCast(out.items.len - from)) - @as(isize, @intCast(m));
            var i: usize = 0;
            while (@as(isize, @intCast(i)) < end + 1) {
                const first = out.items[from + i];
                const last = out.items[from + i + m - 1];
                const merged = text[first.begin..last.end];
                var do_merge = false;
                if (self.seg_dict.get(merged) != null) {
                    var separated = true;
                    var k: usize = 0;
                    while (k < m) : (k += 1) {
                        if (self.seg_dict.get(out.items[from + i + k].text) == null) {
                            separated = false;
                            break;
                        }
                    }
                    do_merge = !separated;
                }
                if (do_merge) {
                    const tail = out.items.len - (from + i + m);
                    std.mem.copyForwards(Word, out.items[from + i ..][0..tail], out.items[from + i + m ..][0..tail]);
                    out.items.len -= m;
                    try out.insert(a, from + i, .{ .text = merged, .tag = "", .begin = first.begin, .end = last.end });
                    i += 1;
                    end = @as(isize, @intCast(out.items.len - from)) - @as(isize, @intCast(m));
                } else i += 1;
            }
        }
    }

    /// `Postag._cut` (`postag/__init__.py:28-57`) with `postag/feature_extractor.pyx:27-93`'s features and
    /// `112-122`'s collapse of an all-`num` word to `**Num`.
    fn postag(self: *const Segmenter, a: std.mem.Allocator, words: []Word) Error!void {
        if (words.len == 0) return;
        var total: usize = 0;
        for (words) |w| total += w.text.len;
        total += 5 * words.len;
        const buf = try a.alloc(u8, total);
        defer a.free(buf);
        const norm = try a.alloc([]const u8, words.len);
        defer a.free(norm);
        var k: usize = 0;
        for (words, 0..) |w, i| norm[i] = self.postagWord(w.text, buf, &k);
        const nt = self.postag_tags.n;
        const node = try a.alloc(f64, words.len * nt);
        defer a.free(node);
        @memset(node, 0);
        for (0..norm.len) |i| self.postagNodeScores(norm, i, node[i * nt ..][0..nt]);
        const tags = try a.alloc(u32, words.len);
        defer a.free(tags);
        const edge = try edgeScores(a, &self.postag_w, nt);
        defer a.free(edge);
        try viterbi(a, nt, node, edge, tags);
        for (words, tags) |*w, t| w.tag = self.postag_tags.at(t);
    }

    fn postagWord(self: *const Segmenter, w: []const u8, buf: []u8, k: *usize) []const u8 {
        var renamed = false;
        var i: usize = 0;
        while (i < w.len) {
            if (self.keywords.has(cpAt(w, i))) renamed = true;
            i += cpLenByte(w[i]);
        }
        const start = k.*;
        const source = if (renamed) blk: {
            i = 0;
            while (i < w.len) {
                const n = cpLenByte(w[i]);
                if (self.keywords.has(cpAt(w, i))) {
                    buf[k.*] = '&';
                    k.* += 1;
                } else {
                    @memcpy(buf[k.*..][0..n], w[i .. i + n]);
                    k.* += n;
                }
                i += n;
            }
            break :blk buf[start..k.*];
        } else w;
        var all_num = source.len > 0;
        i = 0;
        while (i < source.len) {
            if (!self.num.has(cpAt(source, i))) all_num = false;
            i += cpLenByte(source[i]);
        }
        if (all_num) return "**Num";
        return source;
    }

    fn postagNodeScores(self: *const Segmenter, words: []const []const u8, idx: usize, row: []f64) void {
        var buf: Buf = .{};
        self.addPostagIdx(row, 0);
        const w = words[idx];
        buf.reset();
        buf.put("w.");
        buf.put(w);
        self.addPostag(row, &buf);
        var j: usize = 1;
        while (j <= 3) : (j += 1) {
            const d: u8 = '0' + @as(u8, @intCast(j));
            if (byteAfterCp(w, j)) |prefix_len| {
                buf.reset();
                buf.put("tr1.pre.");
                buf.putDigit(d);
                buf.put(".");
                buf.put(w[0..prefix_len]);
                self.addPostag(row, &buf);
                const suffix_at = byteBeforeCp(w, j) orelse w.len;
                buf.reset();
                buf.put("tr1.post.");
                buf.putDigit(d);
                buf.put(".");
                buf.put(w[suffix_at..]);
                self.addPostag(row, &buf);
            }
        }
        buf.reset();
        if (idx > 0) {
            buf.put("tr1.w-1.");
            buf.put(words[idx - 1]);
        } else buf.put("tr1.w-1.BOS");
        self.addPostag(row, &buf);
        buf.reset();
        if (idx + 1 < words.len) {
            buf.put("tr1.w1.");
            buf.put(words[idx + 1]);
        } else buf.put("tr1.w1.EOS");
        self.addPostag(row, &buf);
        buf.reset();
        if (idx > 1) {
            buf.put("tr1.w-2.");
            buf.put(words[idx - 2]);
        } else buf.put("tr1.w-2.BOS");
        self.addPostag(row, &buf);
        buf.reset();
        if (idx + 2 < words.len) {
            buf.put("tr1.w2.");
            buf.put(words[idx + 2]);
        } else buf.put("tr1.w2.EOS");
        self.addPostag(row, &buf);
        buf.reset();
        if (idx > 0) {
            buf.put("tr1.w_-1_0.");
            buf.put(words[idx - 1]);
            buf.put(".");
            buf.put(w);
        } else buf.put("tr1.w_-1_0.BOS");
        self.addPostag(row, &buf);
        buf.reset();
        if (idx + 1 < words.len) {
            buf.put("tr1.w_0_1.");
            buf.put(w);
            buf.put(".");
            buf.put(words[idx + 1]);
        } else buf.put("tr1.w_0_1.EOS");
        self.addPostag(row, &buf);
    }

    fn addPostagIdx(self: *const Segmenter, row: []f64, idx: usize) void {
        const nt = row.len;
        const at = idx * nt;
        var s: usize = 0;
        while (s < nt) : (s += 1) row[s] += @as(f64, self.postag_w.at(at + s));
    }

    fn addPostag(self: *const Segmenter, row: []f64, buf: *const Buf) void {
        if (buf.over or buf.n > self.postag_key_max) return;
        if (self.postag_feat.get(buf.slice())) |idx| self.addPostagIdx(row, idx);
    }

    // ── the token pipeline and its spans ──

    /// `renderer-v5/mfa_lite/__init__.py:348-410` without pinyin: the words whose `normalized_text.split()` the
    /// front end's dictionary lookup consumes, in order, already traditional (when the input changed) and lowercased.
    /// Each word is allocated with `a`; the caller frees them (an arena is what a request should use).
    pub fn tokenize(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList([]const u8)) Error!void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        const replaced = try self.replacePunctuation(a, text);
        defer a.free(replaced);
        const simplified = try self.hanzi.convert(a, replaced, false);
        defer a.free(simplified);
        const is_traditional = !std.mem.eql(u8, simplified, replaced);

        var words: std.ArrayList(Word) = .empty;
        defer words.deinit(a);
        try self.cut(a, simplified, &words);

        var frags: std.ArrayList([]const u8) = .empty;
        defer {
            for (frags.items) |f| a.free(f);
            frags.deinit(a);
        }
        for (words.items) |w| {
            const normalized = w.text;
            if (std.mem.eql(u8, w.tag, "w") and !(normalized.len == 1 and isOpenBracket(normalized[0]))) continue;
            var join = false;
            var cur = normalized;
            var split = false;
            if (frags.items.len > 0) {
                if (bracketPair(normalized)) |pair| {
                    const cut_at = byteAfterCp(normalized, pair + 1) orelse normalized.len;
                    const last = frags.items.len - 1;
                    const old = frags.items[last];
                    frags.items[last] = try concat(a, old, normalized[0..cut_at]);
                    a.free(old);
                    cur = normalized[cut_at..];
                    split = true;
                }
            }
            if (!split and frags.items.len > 0) {
                const last = frags.items[frags.items.len - 1];
                if (startsWithAny(last, &open_set)) {
                    join = true;
                } else if (endsWithAny(last, &join_set)) {
                    join = true;
                } else if (endsWithAny(cur, &close_set)) {
                    join = true;
                } else if (startsWithAny(cur, &join_set)) {
                    join = true;
                }
            }
            if (frags.items.len > 0 and endsWithAny(frags.items[frags.items.len - 1], &close_set)) join = false;
            if (join) {
                const last = frags.items.len - 1;
                const old = frags.items[last];
                frags.items[last] = try concat(a, old, cur);
                a.free(old);
                continue;
            }
            if (std.mem.eql(u8, w.tag, "m")) {
                var i: usize = 0;
                while (i < cur.len) {
                    const n = cpLenByte(cur[i]);
                    try frags.append(a, try a.dupe(u8, cur[i .. i + n]));
                    i += n;
                }
                continue;
            }
            try frags.append(a, try a.dupe(u8, cur));
        }
        for (frags.items) |f| try out.append(a, try self.finalText(a, f, is_traditional));
    }

    /// `mfa_frontend.prepare`'s ordinary and digit-run units (the integer lattice's readings are another slice):
    /// each token with the span of the original characters behind it, `skipped_punctuation` collected as the
    /// reference does (`mfa_frontend.py:197-206`). Every `Unit.text` and every skipped word is allocated with `a`;
    /// free each, or hand an arena.
    pub fn units(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(Unit), skipped: *std.ArrayList([]const u8)) Error!void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var cursor: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (!self.nd.has(cpAt(text, i))) {
                i += cpLenByte(text[i]);
                continue;
            }
            const start = i;
            while (i < text.len and self.nd.has(cpAt(text, i))) i += cpLenByte(text[i]);
            try self.ordinary(a, text, cursor, start, out, skipped);
            try out.append(a, .{ .text = try a.dupe(u8, text[start..i]), .begin = start, .end = i, .kind = .number });
            cursor = i;
        }
        try self.ordinary(a, text, cursor, text.len, out, skipped);
    }

    fn ordinary(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, from: usize, to: usize, out: *std.ArrayList(Unit), skipped: *std.ArrayList([]const u8)) Error!void {
        const segment = text[from..to];
        var spell = try self.normalize(a, segment, from);
        defer spell.deinit(a);
        var tokens: std.ArrayList([]const u8) = .empty;
        defer {
            for (tokens.items) |t| a.free(t);
            tokens.deinit(a);
        }
        try self.tokenize(a, segment, &tokens);
        var cursor: usize = 0;
        for (tokens.items) |word| {
            var norm = try self.normalize(a, word, 0);
            defer norm.deinit(a);
            if (norm.spelling.len == 0) {
                if (self.allNonlexical(word)) {
                    try skipped.append(a, try a.dupe(u8, word));
                    continue;
                }
                return error.TokenizedWordOriginalSpanMismatch;
            }
            const n = norm.cp_count;
            if (cursor + n > spell.cp_count) return error.TokenizedWordOriginalSpanMismatch;
            const have = spell.spelling[spell.cp_byte[cursor]..spell.cp_byte[cursor + n]];
            if (!std.mem.eql(u8, have, norm.spelling)) return error.TokenizedWordOriginalSpanMismatch;
            if (cursor >= spell.positions.len or cursor + n - 1 >= spell.positions.len) return error.SpanOutOfRange;
            const begin = spell.positions[cursor];
            const last = spell.positions[cursor + n - 1];
            const end = last + cpLenByte(text[last]);
            try out.append(a, .{ .text = try a.dupe(u8, word), .begin = begin, .end = end, .kind = .ordinary_word });
            cursor += n;
        }
        if (cursor != spell.cp_count) return error.OriginalCharactersNotFullyMapped;
    }

    fn allNonlexical(self: *const Segmenter, word: []const u8) bool {
        var i: usize = 0;
        while (i < word.len) {
            const n = cpLenByte(word[i]);
            const expanded = self.nfkc.get(cpAt(word, i)) orelse word[i .. i + n];
            var j: usize = 0;
            while (j < expanded.len) {
                if (!isNonlexical(cpAt(expanded, j))) return false;
                j += cpLenByte(expanded[j]);
            }
            i += n;
        }
        return word.len > 0;
    }

    /// `mfa_frontend.normalized` (`169-177`): per character, NFKC, toSimplified, drop spaces and category P/Z,
    /// lowercase; `positions` is the source byte offset of each surviving character, `cp_byte` indexes the spelling
    /// by codepoint. Python appends one position per surviving NFKC character, not per lowercase codepoint, and its
    /// `positions[cursor]` at `204` then relies on the two counts agreeing except for U+0130.
    const Norm = struct {
        spelling: []u8,
        positions: []usize,
        cp_byte: []usize,
        cp_count: usize,

        fn deinit(self: *Norm, a: std.mem.Allocator) void {
            a.free(self.spelling);
            a.free(self.positions);
            a.free(self.cp_byte);
        }
    };

    fn normalize(self: *const Segmenter, a: std.mem.Allocator, text: []const u8, offset: usize) Error!Norm {
        var spelling: std.ArrayList(u8) = .empty;
        errdefer spelling.deinit(a);
        var positions: std.ArrayList(usize) = .empty;
        errdefer positions.deinit(a);
        var cp_byte: std.ArrayList(usize) = .empty;
        errdefer cp_byte.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            const n = cpLenByte(text[i]);
            const cp = cpAt(text, i);
            const expanded = self.nfkc.get(cp) orelse text[i .. i + n];
            var j: usize = 0;
            while (j < expanded.len) {
                const en = cpLenByte(expanded[j]);
                const ecp = cpAt(expanded, j);
                const scp = self.hanzi.toSimplified(ecp);
                j += en;
                if (isSpaceCp(scp) or self.pz.has(scp)) continue;
                var tmp: [4]u8 = undefined;
                const lowered = self.lower.get(scp) orelse encodeCp(scp, &tmp);
                const at_start = spelling.items.len;
                try spelling.appendSlice(a, lowered);
                var at: usize = 0;
                while (at < lowered.len) : (at += cpLenByte(lowered[at])) {
                    try cp_byte.append(a, at_start + at);
                }
                try positions.append(a, offset + i);
            }
            i += n;
        }
        const cp_count = cp_byte.items.len;
        try cp_byte.append(a, spelling.items.len);
        return .{
            .spelling = try spelling.toOwnedSlice(a),
            .positions = try positions.toOwnedSlice(a),
            .cp_byte = try cp_byte.toOwnedSlice(a),
            .cp_count = cp_count,
        };
    }

    /// The eight characters `mfa_lite/__init__.py:349-359` turns into a space before pkuseg sees the text.
    fn replacePunctuation(self: *const Segmenter, a: std.mem.Allocator, text: []const u8) Error![]u8 {
        _ = self;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            const n = cpLenByte(text[i]);
            const cp = cpAt(text, i);
            const spaced = switch (cp) {
                0xb7, 0x2c, 0x21, 0x22, 0xff5e, 0x3f, 0x2022, 0x2027 => true,
                else => false,
            };
            if (spaced) try out.append(a, ' ') else try out.appendSlice(a, text[i .. i + n]);
            i += n;
        }
        return out.toOwnedSlice(a);
    }

    /// toTraditional when the input changed, then `str.lower` (`mfa_lite/__init__.py:405-408`).
    fn finalText(self: *const Segmenter, a: std.mem.Allocator, s: []const u8, to_traditional: bool) Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < s.len) {
            const n = cpLenByte(s[i]);
            const cp = cpAt(s, i);
            const mapped = if (to_traditional) self.hanzi.toTraditional(cp) else cp;
            var tmp: [4]u8 = undefined;
            const one = encodeCp(mapped, &tmp);
            if (self.lower.get(mapped)) |lowered| {
                try out.appendSlice(a, lowered);
            } else {
                try out.appendSlice(a, one);
            }
            i += n;
        }
        return out.toOwnedSlice(a);
    }
};

/// The five (or `word_max - word_min + 1`) joined slices of one feature-list build: a word of up to eight nodes,
/// each node at most `**Letter`'s eight bytes.
const WordSlices = struct {
    buf: [8][64]u8 = undefined,
    len: [8]usize = undefined,
    ok: [8]bool = undefined,

    fn at(self: *const WordSlices, j: usize) []const u8 {
        return self.buf[j][0..self.len[j]];
    }
    fn part(self: *const WordSlices, j: usize) []const u8 {
        return if (self.ok[j]) self.at(j) else "**noWord";
    }
};

/// Python `str.strip()` under `str.split()`'s whitespace table (`spacy_pkuseg/__init__.py:303`).
fn stripSpace(text: []const u8) []const u8 {
    var start: usize = 0;
    while (start < text.len and isSpaceCp(cpAt(text, start))) start += cpLenByte(text[start]);
    var i = start;
    var end = start;
    while (i < text.len) {
        if (!isSpaceCp(cpAt(text, i))) end = i + cpLenByte(text[i]);
        i += cpLenByte(text[i]);
    }
    return text[start..end];
}

/// The first `)` followed by one of `<({[`, as `re.search(r"[]})>][<({[]", word)` behaves (the pattern is two
/// adjacent character classes, so it matches the two-character sequence, not a single bracket). Returns the
/// codepoint index of the `)`.
fn bracketPair(word: []const u8) ?usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < word.len) : (n += 1) {
        const len = cpLenByte(word[i]);
        if (cpAt(word, i) == ')') {
            const next = i + len;
            if (next < word.len and isOpenBracket(cpAt(word, next))) return n;
        }
        i += len;
    }
    return null;
}

/// The token pipeline's `new_text[-1] += word`.
fn concat(a: std.mem.Allocator, x: []const u8, y: []const u8) Error![]const u8 {
    const out = try a.alloc(u8, x.len + y.len);
    @memcpy(out[0..x.len], x);
    @memcpy(out[x.len..], y);
    return out;
}

/// `getLogYY`'s edge table: `edge[s_pre][s] = 1 + w[backoff + s*n_tag + s_pre]` (`inference.pyx:121-124`).
fn edgeScores(a: std.mem.Allocator, w: *const Weights, nt: usize) Error![]f64 {
    const edge = try a.alloc(f64, nt * nt);
    const backoff = w.n - nt * nt;
    var s_pre: usize = 0;
    while (s_pre < nt) : (s_pre += 1) {
        var s: usize = 0;
        while (s < nt) : (s += 1) {
            edge[s_pre * nt + s] = 1.0 + @as(f64, w.at(backoff + s * nt + s_pre));
        }
    }
    return edge;
}

/// `run_viterbi` (`inference.pyx:68-101`): the path is built right to left; the first `y_pre` initialises, a later
/// one replaces on `>=`; the start position takes the lowest index on a tie (`<`).
fn viterbi(a: std.mem.Allocator, nt: usize, node: []const f64, edge: []const f64, tags: []u32) Error!void {
    const n_nodes = tags.len;
    if (n_nodes == 0) return;
    const max_score = try a.alloc(f64, n_nodes * nt);
    defer a.free(max_score);
    const pre_tag = try a.alloc(i32, n_nodes * nt);
    defer a.free(pre_tag);
    var y: usize = 0;
    while (y < nt) : (y += 1) max_score[(n_nodes - 1) * nt + y] = node[(n_nodes - 1) * nt + y];
    var i: usize = n_nodes - 1;
    while (i > 0) : (i -= 1) {
        const at = i - 1;
        y = 0;
        while (y < nt) : (y += 1) {
            var init = false;
            var y_pre: usize = 0;
            while (y_pre < nt) : (y_pre += 1) {
                const sc = max_score[(at + 1) * nt + y_pre] + node[at * nt + y] + edge[y * nt + y_pre];
                if (!init or sc >= max_score[at * nt + y]) {
                    max_score[at * nt + y] = sc;
                    pre_tag[at * nt + y] = @intCast(y_pre);
                    init = true;
                }
            }
        }
    }
    var ma = max_score[0];
    var tag: u32 = 0;
    y = 1;
    while (y < nt) : (y += 1) {
        if (ma < max_score[y]) {
            ma = max_score[y];
            tag = @intCast(y);
        }
    }
    tags[0] = tag;
    i = 1;
    while (i < n_nodes) : (i += 1) {
        tag = @intCast(pre_tag[(i - 1) * nt + tag]);
        tags[i] = tag;
    }
}

// ── loading ──

fn loadFile(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error![]u8 {
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name }) catch return error.BadPack;
    return readPath(a, path);
}

fn readPath(a: std.mem.Allocator, path: []const u8) Error![]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var file = if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| return mapIo(err)
    else
        std.Io.Dir.cwd().openFile(io, path, .{}) catch |err| return mapIo(err);
    defer file.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = file.reader(io, &rb);
    return rs.interface.allocRemaining(a, .limited(1 << 28)) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.BadPack,
    };
}

fn mapIo(err: anyerror) Error {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.BadPack;
}

fn loadStrings(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error!Strings {
    const bytes = try loadFile(a, dir, name);
    return Strings.load(bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

fn loadWeights(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error!Weights {
    const bytes = try loadFile(a, dir, name);
    return Weights.load(bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

fn loadTags(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error!Tags {
    const bytes = try loadFile(a, dir, name);
    return Tags.load(bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

fn loadHanzi(a: std.mem.Allocator, dir: []const u8) Error!Hanzi {
    const bytes = try loadFile(a, dir, "hanzi/tables.bin");
    return Hanzi.load(a, bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

fn loadCpMap(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error!CpMap {
    const bytes = try loadFile(a, dir, name);
    return CpMap.load(bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

fn loadRanges(a: std.mem.Allocator, dir: []const u8, name: []const u8) Error!Ranges {
    const bytes = try loadFile(a, dir, name);
    return Ranges.load(bytes) catch |err| {
        a.free(bytes);
        return err;
    };
}

// ── tests ──

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn nowNs() u64 {
    const io = std.Io.Threaded.global_single_threaded.io();
    return @intCast(@max(std.Io.Clock.now(.awake, io).nanoseconds, 0));
}

/// The codepoint offset of `byte` in `s`.
fn cpIndex(s: []const u8, byte: usize) usize {
    var i: usize = 0;
    var n: usize = 0;
    while (i < byte) : (n += 1) i += cpLenByte(s[i]);
    return n;
}

fn dumpWords(label: []const u8, words: []const Word, source: []const u8) void {
    std.debug.print("  {s}:", .{label});
    for (words) |w| std.debug.print(" {s}/{s}[{d},{d}]", .{ w.text, w.tag, cpIndex(source, w.begin), cpIndex(source, w.end) });
    std.debug.print("\n", .{});
}

test "tts_bluemagpie_v2 pkuseg: a slice that leaves the sentence is empty; one that ends with it is kept" {
    const nodes = [_][]const u8{ "a", "b", "c" };
    var out: [64]u8 = undefined;
    try testing.expectEqual(@as(?usize, 3), joinSlice(&nodes, 0, 3, 3, &out));
    try testing.expectEqualStrings("abc", out[0..3]);
    try testing.expectEqual(@as(?usize, 2), joinSlice(&nodes, 1, 2, 3, &out));
    try testing.expectEqualStrings("bc", out[0..2]);
    try testing.expectEqual(@as(?usize, 1), joinSlice(&nodes, 2, 1, 3, &out));
    try testing.expectEqualStrings("c", out[0..1]);
    try testing.expectEqual(@as(?usize, null), joinSlice(&nodes, 1, 3, 3, &out));
    try testing.expectEqual(@as(?usize, null), joinSlice(&nodes, -1, 2, 3, &out));
    try testing.expectEqual(@as(?usize, null), joinSlice(&nodes, 3, 1, 3, &out));
}

test "tts_bluemagpie_v2 pkuseg: a num or letter character is substituted, the keyword rename comes first" {
    const a = testing.allocator;
    var num = try CpSet.fromString(a, "0123456789几１２％");
    defer num.deinit(a);
    var letter = try CpSet.fromString(a, "ＡＢｂ／");
    defer letter.deinit(a);
    try testing.expectEqualStrings("**Num", substituteCp(&num, &letter, '１', "１"));
    try testing.expectEqualStrings("**Num", substituteCp(&num, &letter, '几', "几"));
    try testing.expectEqualStrings("**Letter", substituteCp(&num, &letter, 'Ａ', "Ａ"));
    try testing.expectEqualStrings("**Letter", substituteCp(&num, &letter, '／', "／"));
    try testing.expectEqualStrings("一", substituteCp(&num, &letter, '一', "一"));
    try testing.expectEqualStrings("a", substituteCp(&num, &letter, 'a', "a"));
}

test "tts_bluemagpie_v2 pkuseg: the start takes the lowest tag on a tie, the interior the highest predecessor" {
    const a = testing.allocator;
    // Two positions, two tags, everything zero: the start position's argmax keeps tag 0 (`<`, inference.pyx:81-88);
    // the interior replaces on `>=` (96), so the last predecessor wins.
    const node = [_]f64{ 0, 0, 0, 0 };
    const edge = [_]f64{ 0, 0, 0, 0 };
    var tags: [2]u32 = undefined;
    try viterbi(a, 2, &node, &edge, &tags);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, &tags);
    // A strictly better second tag at the start is taken.
    const node2 = [_]f64{ 0, 1, 0, 0 };
    try viterbi(a, 2, &node2, &edge, &tags);
    try testing.expectEqualSlices(u32, &.{ 1, 1 }, &tags);
}

test "tts_bluemagpie_v2 pkuseg: hanziconv's tables take the first occurrence of a repeated character" {
    const a = testing.allocator;
    var h = try Hanzi.fromStrings(a, "aba", "XYZ");
    defer h.deinit(a);
    try testing.expectEqual(@as(u21, 'X'), h.toTraditional('a'));
    try testing.expectEqual(@as(u21, 'Y'), h.toTraditional('b'));
    try testing.expectEqual(@as(u21, 'a'), h.toSimplified('X'));
    try testing.expectEqual(@as(u21, 'b'), h.toSimplified('Y'));
    try testing.expectEqual(@as(u21, 'q'), h.toTraditional('q'));
}

test "tts_bluemagpie_v2 pkuseg: the bracket search is the reference pattern, the two-character sequence" {
    // `re.search(r"[]})>][<({[]", word)` is two adjacent classes, so it matches `)` followed by `<({[`.
    try testing.expectEqual(@as(?usize, 0), bracketPair(")(x"));
    try testing.expectEqual(@as(?usize, 1), bracketPair("a)["));
    try testing.expectEqual(@as(?usize, null), bracketPair("a)b"));
    try testing.expectEqual(@as(?usize, null), bracketPair("a)]"));
    try testing.expectEqual(@as(?usize, null), bracketPair("(a)"));
}

test "tts_bluemagpie_v2 pkuseg: a table shorter than its header claims is refused, not searched" {
    var empty: [20]u8 = undefined;
    @memcpy(empty[0..4], "PKS1");
    std.mem.writeInt(u32, empty[4..8], 1, .little);
    std.mem.writeInt(u32, empty[8..12], 0, .little);
    std.mem.writeInt(u32, empty[12..16], 0, .little);
    std.mem.writeInt(u32, empty[16..20], 0, .little);
    const strings = try Strings.load(&empty);
    try testing.expectEqual(@as(?u32, null), strings.get("x"));
    try testing.expectError(error.BadPack, Strings.load(empty[0..19]));
    // One key whose offsets do not grow: the file claims a blob it does not have.
    var short: [24]u8 = undefined;
    @memcpy(short[0..4], "PKS1");
    std.mem.writeInt(u32, short[4..8], 1, .little);
    std.mem.writeInt(u32, short[8..12], 1, .little);
    std.mem.writeInt(u32, short[12..16], 5, .little);
    std.mem.writeInt(u32, short[16..20], 0, .little);
    std.mem.writeInt(u32, short[20..24], 0, .little);
    try testing.expectError(error.BadPack, Strings.load(&short));
    var weights: [20]u8 = undefined;
    @memcpy(weights[0..4], "PKW1");
    std.mem.writeInt(u32, weights[4..8], 1, .little);
    std.mem.writeInt(u32, weights[8..12], 2, .little);
    std.mem.writeInt(u32, weights[12..16], 0, .little);
    try testing.expectError(error.BadPack, Weights.load(&weights));
    try testing.expectError(error.BadPack, Tags.load(&empty));
    try testing.expectError(error.BadPack, CpMap.load(&empty));
    try testing.expectError(error.BadPack, Ranges.load(&empty));
}

test "tts_bluemagpie_v2 pkuseg: the reference corpus replays word for word" {
    const pack = if (getenv("BLUEMAGPIE_V2_PKUSEG_PACK")) |p| std.mem.span(p) else return error.SkipZigTest;
    const corpus_path = if (getenv("BLUEMAGPIE_V2_PKUSEG_CORPUS")) |p| std.mem.span(p) else return error.SkipZigTest;
    const a = testing.allocator;
    var seg = try Segmenter.load(a, pack);
    defer seg.deinit();
    try testing.expect(seg.bytes() > 0);
    try testing.expectEqual(@as(usize, 6), seg.word_max);
    // The lossy round trip the reference relies on: 臺 is simplified to 台, and 台 goes back to 颱.
    {
        var tok: std.ArrayList([]const u8) = .empty;
        defer {
            for (tok.items) |t| a.free(t);
            tok.deinit(a);
        }
        try seg.tokenize(a, "臺", &tok);
        try testing.expectEqual(@as(usize, 1), tok.items.len);
        try testing.expectEqualStrings("颱", tok.items[0]);
        // Nothing in, nothing out; bytes that are not UTF-8 are refused by name.
        a.free(tok.items[0]);
        tok.clearRetainingCapacity();
        try seg.tokenize(a, "", &tok);
        try testing.expectEqual(@as(usize, 0), tok.items.len);
        try testing.expectError(error.InvalidUtf8, seg.tokenize(a, "\xff", &tok));
    }
    var empty_words: std.ArrayList(Word) = .empty;
    defer empty_words.deinit(a);
    try seg.cut(a, "  \t ", &empty_words);
    try testing.expectEqual(@as(usize, 0), empty_words.items.len);

    const json_bytes = try readPath(a, corpus_path);
    defer a.free(json_bytes);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json_bytes, .{}) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.TestUnexpectedResult;
    const rows = root.object.get("sentences").?.array.items;

    var times: std.ArrayList(u64) = .empty;
    defer times.deinit(a);
    var checked: usize = 0;
    var reference_errors: usize = 0;
    var units_total: usize = 0;
    for (rows) |row| {
        const text = row.object.get("text").?.string;
        const simplified = row.object.get("simplified").?.string;

        var words: std.ArrayList(Word) = .empty;
        defer words.deinit(a);
        const started = nowNs();
        try seg.cut(a, simplified, &words);
        try times.append(a, nowNs() - started);

        const expected = row.object.get("pkuseg").?.array.items;
        if (expected.len != words.items.len) {
            std.debug.print("pkuseg: {s}\n  expected {d} words, got {d}\n", .{ text, expected.len, words.items.len });
            dumpWords("got", words.items, simplified);
            try testing.expect(false);
        }
        for (expected, words.items) |entry, w| {
            const word = entry.array.items[0].string;
            const tag = entry.array.items[1].string;
            if (!std.mem.eql(u8, word, w.text) or !std.mem.eql(u8, tag, w.tag)) {
                std.debug.print("pkuseg: {s}\n  expected {s}/{s}, got {s}/{s}\n", .{ text, word, tag, w.text, w.tag });
                dumpWords("got", words.items, simplified);
                try testing.expect(false);
            }
        }
        const spans = row.object.get("pkuseg_spans").?.array.items;
        if (spans.len != words.items.len) {
            std.debug.print("pkuseg spans: {s}\n", .{text});
            dumpWords("got", words.items, simplified);
            try testing.expect(false);
        }
        for (spans, words.items) |span, w| {
            const begin: usize = @intCast(span.array.items[0].integer);
            const end: usize = @intCast(span.array.items[1].integer);
            if (cpIndex(simplified, w.begin) != begin or cpIndex(simplified, w.end) != end) {
                std.debug.print("pkuseg span: {s}\n  expected [{d},{d}], got [{d},{d}] for {s}\n", .{ text, begin, end, cpIndex(simplified, w.begin), cpIndex(simplified, w.end), w.text });
                dumpWords("got", words.items, simplified);
                try testing.expect(false);
            }
        }

        var units: std.ArrayList(Unit) = .empty;
        defer {
            for (units.items) |u| a.free(u.text);
            units.deinit(a);
        }
        var skipped: std.ArrayList([]const u8) = .empty;
        defer {
            for (skipped.items) |w| a.free(w);
            skipped.deinit(a);
        }
        const outcome = seg.units(a, text, &units, &skipped);
        const has_error = if (row.object.get("reference_error")) |e| e != .null else false;
        if (outcome) |_| {
            if (has_error) {
                std.debug.print("pkuseg units: {s}\n  the reference refuses this sentence, the port accepted it\n", .{text});
                try testing.expect(false);
            }
        } else |err| {
            if (!has_error) {
                std.debug.print("pkuseg units: {s}\n  the port refused with {s}, the reference accepts it\n", .{ text, @errorName(err) });
                try testing.expect(false);
            }
            reference_errors += 1;
            try testing.expect(err == error.TokenizedWordOriginalSpanMismatch or err == error.OriginalCharactersNotFullyMapped or err == error.SpanOutOfRange);
            continue;
        }
        const ref_units = row.object.get("reference_units").?.array.items;
        if (ref_units.len != units.items.len) {
            std.debug.print("pkuseg units: {s}\n  expected {d} units, got {d}\n", .{ text, ref_units.len, units.items.len });
            dumpUnits(units.items, text);
            try testing.expect(false);
        }
        for (ref_units, units.items) |ru, u| {
            const word = ru.object.get("word").?.string;
            const kind = if (ru.object.get("kind")) |k| k.string else "ordinary_word";
            const span = ru.object.get("span").?.array.items;
            const begin: usize = @intCast(span[0].integer);
            const end: usize = @intCast(span[1].integer);
            const want: Kind = if (std.mem.eql(u8, kind, "number")) .number else .ordinary_word;
            if (!std.mem.eql(u8, word, u.text) or u.kind != want or cpIndex(text, u.begin) != begin or cpIndex(text, u.end) != end) {
                std.debug.print("pkuseg unit: {s}\n  expected {s} {s} [{d},{d}], got {s} {s} [{d},{d}]\n", .{
                    text,             kind,   @tagName(want),         begin,                end,
                    @tagName(u.kind), u.text, cpIndex(text, u.begin), cpIndex(text, u.end),
                });
                dumpUnits(units.items, text);
                try testing.expect(false);
            }
        }
        const ref_skipped = row.object.get("skipped_punctuation").?.array.items;
        if (ref_skipped.len != skipped.items.len) {
            std.debug.print("pkuseg skipped: {s}\n", .{text});
            try testing.expect(false);
        }
        for (ref_skipped, skipped.items) |rs, s| {
            if (!std.mem.eql(u8, rs.string, s)) {
                std.debug.print("pkuseg skipped: {s}: expected {s}, got {s}\n", .{ text, rs.string, s });
                try testing.expect(false);
            }
        }
        units_total += units.items.len;
        checked += 1;
    }
    try testing.expect(checked > 0);
    std.mem.sort(u64, times.items, {}, std.sort.asc(u64));
    std.debug.print("pkuseg corpus: {d} sentences ({d} refuse), {d} units; cut median {d} ns, max {d} ns; pack {d} bytes\n", .{
        rows.len, reference_errors, units_total, times.items[times.items.len / 2], times.items[times.items.len - 1], seg.bytes(),
    });
}

fn dumpUnits(units: []const Unit, source: []const u8) void {
    std.debug.print("  got:", .{});
    for (units) |u| std.debug.print(" {s}/{s}[{d},{d}]", .{ u.text, @tagName(u.kind), cpIndex(source, u.begin), cpIndex(source, u.end) });
    std.debug.print("\n", .{});
}
