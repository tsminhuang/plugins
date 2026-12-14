//! The parts of the two heads that need no device: the symbol tables the letter-to-phone net indexes, its
//! n-best search, and the argmax of the number head. Nothing here imports the kit, so these tests link nothing but
//! libSystem and run in the `config.zig` test binary; the model and its parity tests are in `heads.zig`.
//!
//! The tables are code, not data (`renderer-v6/g2p.py:24-26`, `renderer-v6/english.py:17` at 458703a485): `CHARS`
//! is a literal with `<pad>` first, `PHONES` is `<pad>`, BOS, EOS, the 24 consonants of `CONS`, `sorted(VOWELS)`
//! and each vowel with the primary-stress `1`. The shipped `g2p.pt` is a bare state dict with no table in it.
//!
//! The search is `G2P.nbest`'s loop (`g2p.py:76-103`) with the decode replaced by one row of log probabilities per
//! live beam per step. `advance` is its per-step expansion, `finished` its stop test, `collect` its ordering and
//! filter; Python's stable sort shows up here as a total order over the insertion index.

const std = @import("std");

pub const CHARS = [_][]const u8{
    "<pad>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n",     "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'",
};

pub const PHONES = [_][]const u8{
    "<pad>", "<s>", "</s>", "B",   "CH",  "D",   "DH",  "F",   "G",   "HH",  "JH",  "K",   "L",   "M",   "N",
    "NG",    "P",   "R",    "S",   "SH",  "T",   "TH",  "V",   "W",   "Y",   "Z",   "ZH",  "AA",  "AE",  "AH",
    "AO",    "AW",  "AY",   "EH",  "ER",  "EY",  "IH",  "IY",  "OW",  "OY",  "UH",  "UW",  "AA1", "AE1", "AH1",
    "AO1",   "AW1", "AY1",  "EH1", "ER1", "EY1", "IH1", "IY1", "OW1", "OY1", "UH1", "UW1",
};

pub const bos: i32 = 1;
pub const eos: i32 = 2;
pub const max_letters: usize = 40;

/// `C2I[c]` (`g2p.py:26`), or null when the character is not in `CHARS`.
pub fn charId(c: u8) ?u32 {
    if (c >= 'a' and c <= 'z') return c - 'a' + 1;
    return if (c == '\'') 27 else null;
}

/// `G2P.letters(word)` into `out`: lower case, characters outside `C2I` dropped, at most 40 (`g2p.py:72-73`).
/// Returns the count.
pub fn letters(word: []const u8, out: *[max_letters]u32) usize {
    var n: usize = 0;
    for (word) |c| {
        const id = charId(std.ascii.toLower(c)) orelse continue;
        if (n == max_letters) break;
        out[n] = id;
        n += 1;
    }
    return n;
}

/// `softmax(logits)[:, 1] > 0.5` per integer over `[N, 2]` row-major logits — digit-by-digit over place value
/// (`reading/num_reader.py:63-68`); an exact tie is not digit-by-digit, as in the reference.
pub fn digitByDigit(logits: []const f32, out: []bool) void {
    for (0..out.len) |i| out[i] = logits[2 * i + 1] > logits[2 * i];
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// `ops.fixturePath`'s variable, read with the process's own environment (this file links no kit).
fn fixturePath() ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_HEADS_FIXTURE") orelse return null;
    return std.mem.span(z);
}

const Hit = struct { token: i32, score: f32 };

/// One hypothesis: token ids from BOS to the current last token, and its log probability.
pub const Beam = struct {
    tokens: std.ArrayList(i32) = .empty,
    score: f32 = 0,

    pub fn deinit(self: *Beam, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
    }

    pub fn clone(self: *const Beam, a: std.mem.Allocator) !Beam {
        return .{ .tokens = try self.tokens.clone(a), .score = self.score };
    }
};

/// One finished pronunciation: the ids between BOS and EOS, and the score the reference rounds to 3 decimals.
pub const Alt = struct {
    tokens: []i32,
    score: f32,
};

pub fn freeAlts(a: std.mem.Allocator, alts: []Alt) void {
    for (alts) |alt| a.free(alt.tokens);
    a.free(alts);
}

/// `G2P.nbest(word, k, beam, maxlen)`'s bookkeeping (`g2p.py:76-103`).
pub const Search = struct {
    beam: usize = 8,
    k: usize = 4,
    maxlen: usize = 48,
    vocab: usize = PHONES.len,

    pub fn stepCount(self: Search, n_letters: usize) usize {
        return @min(self.maxlen, 3 * n_letters + 4);
    }

    const Cand = struct { beam: usize, token: i32, score: f32, seq: usize };

    /// `for i, (b, s) in enumerate(beams): cand += [(b + [t], s + v) for v, t in topk(lp[i], beam)]`, then a
    /// stable sort by score, then the best `beam` either finish (last token EOS) or live on.
    pub fn advance(self: Search, a: std.mem.Allocator, live: []const Beam, lp: []const f32, next: *std.ArrayList(Beam), done: *std.ArrayList(Beam)) !void {
        std.debug.assert(lp.len == live.len * self.vocab);
        std.debug.assert(self.beam <= 32);
        var cands: std.ArrayList(Cand) = .empty;
        defer cands.deinit(a);

        var top: [32]Hit = undefined;
        const k = @min(self.beam, top.len);
        for (live, 0..) |b, i| {
            const row = lp[i * self.vocab ..][0..self.vocab];
            for (top[0..topK(row, k, top[0..k])]) |hit| {
                try cands.append(a, .{ .beam = i, .token = hit.token, .score = b.score + hit.score, .seq = cands.items.len });
            }
        }
        std.mem.sort(Cand, cands.items, {}, struct {
            fn less(_: void, x: Cand, y: Cand) bool {
                if (x.score != y.score) return x.score > y.score;
                return x.seq < y.seq;
            }
        }.less);

        for (cands.items[0..@min(self.beam, cands.items.len)]) |cand| {
            var b = try live[cand.beam].clone(a);
            errdefer b.deinit(a);
            try b.tokens.append(a, cand.token);
            b.score = cand.score;
            if (cand.token == eos) try done.append(a, b) else try next.append(a, b);
        }
    }

    /// `not beams or (len(done) >= beam and max(live) < sorted(done)[-min(k, len(done))])` (`g2p.py:91`).
    pub fn finished(self: Search, live: []const Beam, done: []const Beam) bool {
        if (live.len == 0) return true;
        if (done.len < self.beam) return false;
        var best: f32 = -std.math.inf(f32);
        for (live) |b| best = @max(best, b.score);
        return best < kthLargest(done, @min(self.k, done.len));
    }

    /// `done.sort(key=lambda c: -c[1])`, then drop an empty phone list, one holding a special symbol, a duplicate,
    /// and everything past `k` (`g2p.py:99-103`). Scores stay unrounded.
    pub fn collect(self: Search, a: std.mem.Allocator, done: []const Beam) ![]Alt {
        const order = try a.alloc(usize, done.len);
        defer a.free(order);
        for (order, 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order, done, struct {
            fn less(beams: []const Beam, i: usize, j: usize) bool {
                if (beams[i].score != beams[j].score) return beams[i].score > beams[j].score;
                return i < j;
            }
        }.less);

        var alts: std.ArrayList(Alt) = .empty;
        errdefer {
            for (alts.items) |alt| a.free(alt.tokens);
            alts.deinit(a);
        }
        for (order) |i| {
            const tokens = done[i].tokens.items;
            if (tokens.len < 3) continue;
            const phones = tokens[1 .. tokens.len - 1];
            var special = false;
            for (phones) |tok| special = special or tok <= eos;
            if (special) continue;
            var dup = false;
            for (alts.items) |alt| dup = dup or std.mem.eql(i32, alt.tokens, phones);
            if (dup) continue;
            try alts.append(a, .{ .tokens = try a.dupe(i32, phones), .score = done[i].score });
            if (alts.items.len == self.k) break;
        }
        return alts.toOwnedSlice(a);
    }
};

/// `torch.topk(row, k)`: descending score, ties in ascending index order. torch leaves ties to the kernel and they
/// are a measure-zero event for this classifier; the fixture records whatever the reference returned.
fn topK(row: []const f32, k: usize, out: []Hit) usize {
    var n: usize = 0;
    for (row, 0..) |v, i| {
        var at: usize = 0;
        while (at < n and out[at].score >= v) : (at += 1) {}
        if (at >= k) continue;
        if (n < k) n += 1;
        var j = n - 1;
        while (j > at) : (j -= 1) out[j] = out[j - 1];
        out[at] = .{ .token = @intCast(i), .score = v };
    }
    return n;
}

/// The `m`-th largest score, `1 <= m <= n`: the reference indexes `sorted(done)[-m]`.
fn kthLargest(beams: []const Beam, m: usize) f32 {
    var threshold: f32 = std.math.inf(f32);
    var taken: usize = 0;
    while (true) {
        var best: f32 = -std.math.inf(f32);
        for (beams) |b| {
            if (b.score < threshold) best = @max(best, b.score);
        }
        var count: usize = 0;
        for (beams) |b| {
            if (b.score == best) count += 1;
        }
        if (taken + count >= m) return best;
        taken += count;
        threshold = best;
    }
}

/// `F.log_softmax(row, -1)` in f32, in place: what the reference applies to the last decoder position before its
/// `topk` (`g2p.py:85-86`).
pub fn logSoftmax(row: []f32) void {
    var m: f32 = -std.math.inf(f32);
    for (row) |v| m = @max(m, v);
    var s: f32 = 0;
    for (row) |v| s += @exp(v - m);
    const shift = m + @log(s);
    for (row) |*v| v.* -= shift;
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 heads: the symbol tables are the reference's code tables" {
    try testing.expectEqual(@as(usize, 28), CHARS.len);
    try testing.expectEqual(@as(usize, 57), PHONES.len);
    try testing.expectEqualStrings("a", CHARS[1]);
    try testing.expectEqualStrings("z", CHARS[26]);
    try testing.expectEqualStrings("'", CHARS[27]);
    try testing.expectEqualStrings("CH", PHONES[4]);
    try testing.expectEqualStrings("ZH", PHONES[26]);
    try testing.expectEqualStrings("AA", PHONES[27]);
    try testing.expectEqualStrings("AA1", PHONES[42]);
    try testing.expectEqualStrings("UW1", PHONES[56]);

    // `C2I` of the reference on mixed case, an apostrophe, digits and a word past the 40-letter cut.
    var buf: [max_letters]u32 = undefined;
    try testing.expectEqual(@as(usize, 6), letters("TikTok!", &buf));
    try testing.expectEqualSlices(u32, &.{ 20, 9, 11, 20, 15, 11 }, buf[0..6]);
    try testing.expectEqual(@as(usize, 7), letters("O'Neill", &buf));
    try testing.expectEqualSlices(u32, &.{ 15, 27, 14, 5, 9, 12 }, buf[0..6]);
    try testing.expectEqual(@as(usize, 0), letters("123", &buf));
    const long: [45]u8 = @splat('x');
    try testing.expectEqual(@as(usize, 40), letters(&long, &buf));

    // The search's horizon: `min(maxlen, 3·letters + 4)`.
    const defaults: Search = .{};
    try testing.expectEqual(@as(usize, 22), defaults.stepCount(6));
    try testing.expectEqual(@as(usize, 48), defaults.stepCount(20));

    // The number head takes the larger logit: class 1 means digit-by-digit.
    var up: [2]bool = undefined;
    digitByDigit(&.{ -1, 1, 1, -1 }, &up);
    try testing.expectEqualSlices(bool, &.{ true, false }, &up);
}

// The order `nbest` returns, on score tensors alone: hand-built rows pin the rules (per-beam top-k, ties by
// insertion, EOS out of the live set, the stop test, the duplicate and special-symbol filter), and the fixture's
// recorded rows pin them again against the reference's own arithmetic when BLUEMAGPIE_V2_HEADS_FIXTURE is set.
test "tts_bluemagpie_v2 heads: the beam search keeps the reference's order" {
    const a = testing.allocator;
    const V = PHONES.len;
    const search: Search = .{ .beam = 2, .k = 2, .maxlen = 6 };

    var live: std.ArrayList(Beam) = .empty;
    var done: std.ArrayList(Beam) = .empty;
    var next: std.ArrayList(Beam) = .empty;
    defer {
        for (live.items) |*b| b.deinit(a);
        for (done.items) |*b| b.deinit(a);
        for (next.items) |*b| b.deinit(a);
        live.deinit(a);
        done.deinit(a);
        next.deinit(a);
    }
    var start: Beam = .{};
    try start.tokens.append(a, bos);
    try live.append(a, start);

    // One live beam at BOS, ranking phone 5 above 6 above EOS: the two candidates become the two live beams.
    var rows: [V]f32 = @splat(-10);
    rows[5] = -0.5;
    rows[6] = -1;
    rows[eos] = -2;
    rows[bos] = -20;
    rows[0] = -20;

    try search.advance(a, live.items, &rows, &next, &done);
    try testing.expectEqual(@as(usize, 2), next.items.len);
    try testing.expectEqualSlices(i32, &.{ bos, 5 }, next.items[0].tokens.items);
    try testing.expectEqualSlices(i32, &.{ bos, 6 }, next.items[1].tokens.items);
    try testing.expect(done.items.len == 0);

    for (live.items) |*b| b.deinit(a);
    live.clearRetainingCapacity();
    try live.appendSlice(a, next.items);
    next.clearRetainingCapacity();

    // Both beams now have EOS as their best token: everything finishes, no beam survives, and the stop test says so
    // because there is nothing left to expand. The two finished hypotheses tie at -0.6, so only the insertion order
    // — beam 0 first, then beam 1 — separates them.
    var rows2: [2 * V]f32 = @splat(-10);
    for (0..2) |i| rows2[i * V + eos] = -0.1;
    try search.advance(a, live.items, &rows2, &next, &done);
    try testing.expectEqual(@as(usize, 0), next.items.len);
    try testing.expectEqual(@as(usize, 2), done.items.len);
    try testing.expect(search.finished(next.items, done.items));

    // A duplicate and a sentence that ended on its first token are both dropped, and equal scores keep the order
    // they were appended in.
    try done.append(a, try done.items[0].clone(a));
    var empty: Beam = .{ .score = 0 };
    try empty.tokens.appendSlice(a, &.{ bos, eos });
    try done.append(a, empty);

    const alts = try search.collect(a, done.items);
    defer freeAlts(a, alts);
    try testing.expectEqual(@as(usize, 2), alts.len);
    try testing.expectEqualSlices(i32, &.{5}, alts[0].tokens);
    try testing.expectEqualSlices(i32, &.{6}, alts[1].tokens);
    try testing.expectEqual(@as(f32, -0.6), alts[0].score);

    // The stop test needs `beam` finished hypotheses before it compares scores.
    const strict: Search = .{ .beam = 8, .k = 4 };
    try testing.expect(!strict.finished(live.items, done.items));
}

/// A numeric list of the fixture (`trace.lp`, `trace.beams`, `outputs.scores:*`, `inputs.letters:*`).
fn numbers(a: std.mem.Allocator, v: std.json.Value) ![]f32 {
    if (v != .array) return error.BadFixture;
    const out = try a.alloc(f32, v.array.items.len);
    for (v.array.items, 0..) |item, i| {
        out[i] = switch (item) {
            .integer => |n| @floatFromInt(n),
            .float => |x| @floatCast(x),
            else => return error.BadFixture,
        };
    }
    return out;
}

fn member(v: std.json.Value, name: []const u8) !std.json.Value {
    const obj = switch (v) {
        .object => |o| o,
        else => return error.BadFixture,
    };
    return obj.get(name) orelse error.BadFixture;
}

test "tts_bluemagpie_v2 heads: the fixture's recorded scores give the reference's n-best list and letters" {
    const path = fixturePath() orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var reader_buf: [1 << 16]u8 = undefined;
    var reader = file.reader(io, &reader_buf);
    const text = try reader.interface.allocRemaining(a, .limited(64 << 20));
    defer a.free(text);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer parsed.deinit();
    const root = parsed.value;

    // `C2I` as the reference maps it (`G2P.letters`), for the samples the generator recorded.
    var ids: [max_letters]u32 = undefined;
    const samples = [_]struct { name: []const u8, word: []const u8 }{
        .{ .name = "mixed", .word = "TikTok!" },
        .{ .name = "apostrophe", .word = "O'Neill" },
        .{ .name = "long", .word = &@as([45]u8, @splat('x')) },
    };
    inline for (samples) |s| {
        const want = try numbers(a, try member(try member(root, "inputs"), "letters:" ++ s.name));
        defer a.free(want);
        const got = letters(s.word, &ids);
        try testing.expectEqual(want.len, got);
        for (want, ids[0..got]) |v, id| try testing.expectEqual(@as(f32, @floatFromInt(id)), v);
    }

    const inputs = try member(root, "inputs");
    const search: Search = .{
        .beam = @intFromFloat(switch (try member(inputs, "nbest_beam")) {
            .integer => |n| @as(f32, @floatFromInt(n)),
            else => return error.BadFixture,
        }),
        .k = @intFromFloat(switch (try member(inputs, "nbest_k")) {
            .integer => |n| @as(f32, @floatFromInt(n)),
            else => return error.BadFixture,
        }),
        .maxlen = @intFromFloat(switch (try member(inputs, "nbest_maxlen")) {
            .integer => |n| @as(f32, @floatFromInt(n)),
            else => return error.BadFixture,
        }),
    };
    const trace = try member(root, "trace");
    const lp_all = try numbers(a, try member(trace, "lp"));
    defer a.free(lp_all);
    const counts = try numbers(a, try member(trace, "beams"));
    defer a.free(counts);

    var live: std.ArrayList(Beam) = .empty;
    var done: std.ArrayList(Beam) = .empty;
    var next: std.ArrayList(Beam) = .empty;
    defer {
        for (live.items) |*b| b.deinit(a);
        for (done.items) |*b| b.deinit(a);
        for (next.items) |*b| b.deinit(a);
        live.deinit(a);
        done.deinit(a);
        next.deinit(a);
    }
    var start: Beam = .{};
    try start.tokens.append(a, bos);
    try live.append(a, start);

    var at: usize = 0;
    var stepped: usize = 0;
    while (stepped < counts.len) : (stepped += 1) {
        const beams: usize = @intFromFloat(counts[stepped]);
        try testing.expectEqual(live.items.len, beams);
        const lp = lp_all[at..][0 .. beams * PHONES.len];
        at += beams * PHONES.len;
        try search.advance(a, live.items, lp, &next, &done);
        for (live.items) |*b| b.deinit(a);
        live.clearRetainingCapacity();
        try live.appendSlice(a, next.items);
        next.clearRetainingCapacity();
        if (search.finished(live.items, done.items)) break;
    }
    // The reference stopped on the step it recorded last: one entry per decode call.
    try testing.expectEqual(counts.len - 1, stepped);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    const alts = try search.collect(a, done.items);
    defer freeAlts(a, alts);
    for (alts, 0..) |alt, i| {
        if (i > 0) try buf.appendSlice(a, " | ");
        for (alt.tokens, 0..) |tok, j| {
            if (j > 0) try buf.append(a, ' ');
            try buf.appendSlice(a, PHONES[@intCast(tok)]);
        }
    }
    const want = switch (try member(try member(root, "outputs"), "nbest:tiktok")) {
        .string => |s| s,
        else => return error.BadFixture,
    };
    try testing.expectEqualStrings(want, buf.items);

    const want_scores = try numbers(a, try member(try member(root, "outputs"), "scores:tiktok"));
    defer a.free(want_scores);
    try testing.expectEqual(want_scores.len, alts.len);
    for (alts, want_scores) |alt, score| {
        // The reference rounds to 3 decimals before it returns.
        try testing.expect(@abs(alt.score - score) < 6e-4);
    }
}
