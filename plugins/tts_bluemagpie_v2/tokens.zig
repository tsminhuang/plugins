//! The prompt's tokens with the code-point range each covers: what `renderer-v5/frontend.py:155-164` asks the
//! `tokenizers` library for (`Encoding.ids`, `Encoding.offsets`) and the release's `tokenizer.json` answers.
//!
//! The kit's tokenizer gives ids (`barbet.zig`'s `Tokenizer.encode`) but no offsets, so this file rebuilds them from
//! the same pieces the kit's `encodeFrom` walks: the added tokens split the text (their ranges are their own text),
//! and each remaining segment is pre-tokenized, byte-mapped and merged exactly as the reference's `ByteLevel`
//! pre-tokenizer and `BPE` model do. The kit's own pre-tokenizer (`pretokenize.zig:65`, `gpt2PreTokenize`) is not
//! this one: it splits every digit into its own piece (`digit_group` 1) and folds `\p{M}` into the letter class,
//! while `tokenizers`' `ByteLevel` uses the GPT-2 pattern with ` ?\p{N}+` and no mark class
//! (`tokenizers-0.23.2/src/pre_tokenizers/byte_level.rs:44`); "2024" is one token to the reference and four to the
//! kit. The ids here are the reference's, and the fixture's ids prove it.
//!
//! Offsets are code-point indices, the Python binding's convention: several tokens of one character (its UTF-8 bytes
//! split over tokens) all carry the whole character's range, as `𠀀` → 4 tokens at (0,1) does in the reference. The
//! `trim_offsets: true` of the release's pre-tokenizer trims nothing here: it is a `PostProcessor` (`byte_level.rs:205`)
//! and the release's post-processor is `TemplateProcessing`, and no token of this vocabulary starts with a space
//! except `Ġ` itself. The fixture covers that too (leading spaces, tabs, newlines, runs of spaces).

const std = @import("std");
const kit = @import("mlx_serve");
const plan = @import("tokens_plan.zig");
const barbet_plan = @import("barbet_plan.zig");

pub const Offset = plan.Offset;

/// The kit's tokenizer. It is `kit.tokenizer` at the repo's `MLX_SERVE_REF`, and one namespace deeper in the 26.12.2
/// release kit (`kit.tokenizer.tokenizer`); `sdk/tokenizer/` is the same code in both.
const tokenizer_ns = kit.tokenizer;
pub const kit_tokenizer = if (@hasDecl(tokenizer_ns, "Tokenizer")) tokenizer_ns else tokenizer_ns.tokenizer;

pub const Error = error{
    OutOfMemory,
    /// A prompt that is not UTF-8.
    InvalidUtf8,
    /// A tokenizer.json layout this file does not serve. The release's is ByteLevel + BPE with no normalizer,
    /// byte fallback, merge cache or isolated runs; anything else would be encoded by rules this file does not have.
    UnsupportedTokenizer,
    /// A merged piece that the vocabulary does not hold; the release's BPE cannot produce one (every single-byte
    /// spelling is in the vocabulary and merges only form existing tokens), so this is a broken pack, not text.
    UnknownSymbol,
    /// No rule of the pre-tokenizer matched a string position (unreachable for valid text: every character is a
    /// letter, a number, whitespace or punctuation).
    UnmatchedPosition,
};

/// A prompt's tokens: the ids in order and the half-open code-point range each covers.
pub const Encoded = struct {
    ids: []u32,
    offsets: []Offset,

    pub fn deinit(self: *Encoded, a: std.mem.Allocator) void {
        a.free(self.ids);
        a.free(self.offsets);
    }
};

/// The token side of one chunk, as `frontend.py:164` returns it: the transcript-only prompt's ids and, against
/// them, the binding of every word and of the leading silence.
pub const Chunk = struct {
    ids: []u32,
    binding: plan.Binding,

    pub fn deinit(self: *Chunk, a: std.mem.Allocator) void {
        a.free(self.ids);
        self.binding.deinit(a);
    }
};

/// The style prompt of `sample_voice` (`renderer-v5/engine.py:279-282`): `user_ids` is `render_ids([user '好'])` and
/// `ids` is `render_ids([system description, user '好'])`; `shift = len(ids) - len(iu)` and the style vector's two
/// rows are `hs[1:shift+1].mean(0)` and `hs[shift]` over `states(ids[:shift + 1])`. An empty description renders no
/// system turn (`renderer-v5/engine.py:279`, `if description:`), so `ids == user_ids` and `shift == 0`; the engine
/// then keeps the style at zeros (`engine.py:699`).
pub const Style = struct {
    user_ids: []u32,
    ids: []u32,
    shift: u32,

    pub fn deinit(self: *Style, a: std.mem.Allocator) void {
        a.free(self.user_ids);
        a.free(self.ids);
    }
};

/// `render_ids` of one prompt (`renderer-v5/engine.py:268-269`): the template's bytes, then the ids and offsets.
pub fn prompt(a: std.mem.Allocator, tok: *const kit_tokenizer.Tokenizer, description: ?[]const u8, text: []const u8) !Encoded {
    const bytes = try barbet_plan.renderPrompt(a, description, text);
    defer a.free(bytes);
    return encode(a, tok, bytes);
}

/// `encode(prompt, add_special_tokens=False)` with offsets (`frontend.py:158`).
pub fn encode(a: std.mem.Allocator, tok: *const kit_tokenizer.Tokenizer, text: []const u8) !Encoded {
    try checkLayout(tok);
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;

    // Code-point starts: `starts[k]` is the byte offset of code point k, and the last entry is `text.len`. Every
    // token range is read out of this table, so a byte position maps to the character that contains it.
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(a);
    {
        var at: usize = 0;
        while (at < text.len) {
            try starts.append(a, at);
            at += cpLen(text, at);
        }
        try starts.append(a, text.len);
    }

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(a);
    var offsets: std.ArrayList(Offset) = .empty;
    errdefer offsets.deinit(a);

    // The added tokens split the text first, as the reference's added vocabulary does; each one is one token over
    // its own bytes. The scan is the kit's (`tokenizer.zig:330-353`), longest match at the earliest position.
    var index = try kit_tokenizer.Tokenizer.SpecialIndex.init(a, &tok.special_tokens);
    defer index.deinit(a);
    var pos: usize = 0;
    var segment: usize = 0;
    while (pos < text.len) {
        const hit: ?kit_tokenizer.Tokenizer.SpecialIndex.Cand = for (index.candidates(text[pos])) |c| {
            if (std.mem.startsWith(u8, text[pos..], c.bytes)) break c;
        } else null;
        if (hit) |m| {
            if (pos > segment) try encodeSegment(a, tok, text[segment..pos], segment, starts.items, &ids, &offsets);
            try ids.append(a, m.id);
            try offsets.append(a, .{ .start = cpFloor(starts.items, pos), .end = cpCeil(starts.items, pos + m.bytes.len) });
            pos += m.bytes.len;
            segment = pos;
        } else pos += 1;
    }
    if (segment < text.len) try encodeSegment(a, tok, text[segment..], segment, starts.items, &ids, &offsets);

    const id_slice = try ids.toOwnedSlice(a);
    errdefer a.free(id_slice);
    return .{ .ids = id_slice, .offsets = try offsets.toOwnedSlice(a) };
}

/// `frontend.py:155-164` end to end: the transcript-only prompt, its tokens, `off = prompt.index(lm_text)` and the
/// binding. The ids are the prompt's, which is what the Barbet forward takes (`engine.py:689`), and every token index
/// in `binding` is against them.
pub fn chunk(a: std.mem.Allocator, tok: *const kit_tokenizer.Tokenizer, lm_text: []const u8, words: []const plan.Span) !Chunk {
    const bytes = try barbet_plan.renderPrompt(a, null, lm_text);
    defer a.free(bytes);
    const enc = try encode(a, tok, bytes);
    defer a.free(enc.offsets);
    errdefer a.free(enc.ids);
    const lm_offset = try plan.lmOffset(bytes, lm_text);
    const binding = try plan.bind(a, .{ .ids = enc.ids, .offsets = enc.offsets }, lm_offset, words);
    return .{ .ids = enc.ids, .binding = binding };
}

/// `sample_voice`'s two id lists and their difference (`renderer-v5/engine.py:268-283`).
pub fn styleIds(a: std.mem.Allocator, tok: *const kit_tokenizer.Tokenizer, description: ?[]const u8) !Style {
    const user = try prompt(a, tok, null, "好");
    defer a.free(user.offsets);
    errdefer a.free(user.ids);
    const described = try prompt(a, tok, description, "好");
    defer a.free(described.offsets);
    errdefer a.free(described.ids);
    if (described.ids.len < user.ids.len) return error.UnsupportedTokenizer; // the system turn only adds tokens
    return .{
        .user_ids = user.ids,
        .ids = described.ids,
        .shift = @intCast(described.ids.len - user.ids.len),
    };
}

// ── the pieces ──

/// Refuses a tokenizer.json whose encoding rules this file does not implement.
fn checkLayout(tok: *const kit_tokenizer.Tokenizer) Error!void {
    if (tok.tok_type != .byte_level_bpe or tok.ignore_merges or tok.byte_fallback or tok.nfc or
        tok.metaspace_prepend != .never or tok.metaspace_split or
        tok.pretok_style != .gpt2 or tok.isolated_runs.digits or tok.isolated_runs.cjk)
    {
        kit.log.err("tts_bluemagpie_v2 tokens: a tokenizer this file does not serve (ByteLevel + BPE, no normalizer, no isolated runs)", .{});
        return error.UnsupportedTokenizer;
    }
}

/// One segment (no added tokens in it) to ids and offsets.
fn encodeSegment(
    a: std.mem.Allocator,
    tok: *const kit_tokenizer.Tokenizer,
    segment: []const u8,
    base: usize,
    starts: []const usize,
    ids: *std.ArrayList(u32),
    offsets: *std.ArrayList(Offset),
) !void {
    var uni: std.ArrayList(u8) = .empty;
    defer uni.deinit(a);
    var cp_starts: std.ArrayList(u32) = .empty;
    defer cp_starts.deinit(a);
    var nodes: std.ArrayList(Node) = .empty;
    defer nodes.deinit(a);
    var syms: std.ArrayList(Sym) = .empty;
    defer syms.deinit(a);

    var i: usize = 0;
    while (i < segment.len) {
        const end = try pieceEnd(segment, i);
        uni.clearRetainingCapacity();
        cp_starts.clearRetainingCapacity();
        syms.clearRetainingCapacity();
        // One byte of the piece is one code point of the byte-level spelling, so a symbol's code-point ordinal in
        // `uni` is the piece's byte index: `cp_starts` maps back the other way for the split characters.
        for (segment[i..end]) |byte| {
            try cp_starts.append(a, @intCast(uni.items.len));
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(tok.byte_to_unicode[byte], &buf) catch unreachable;
            try uni.appendSlice(a, buf[0..n]);
        }
        try cp_starts.append(a, @intCast(uni.items.len));

        try bpe(a, tok, uni.items, cp_starts.items.len - 1, &nodes, &syms);
        for (syms.items) |s| {
            const cp_lo = cpFloor(starts, base + i + cpIndex(cp_starts.items, s.start));
            const cp_hi = cpCeil(starts, base + i + cpIndex(cp_starts.items, s.end));
            const spelling = uni.items[s.start..s.end];
            const id = tok.vocab.get(spelling) orelse {
                kit.log.err("tts_bluemagpie_v2 tokens: the vocabulary has no token for {d} byte-level characters", .{spelling.len});
                return error.UnknownSymbol;
            };
            try ids.append(a, id);
            try offsets.append(a, .{ .start = cp_lo, .end = cp_hi });
        }
        i = end;
    }
}

/// The half-open byte range of the piece starting at `i`, from the `tokenizers` ByteLevel pattern
/// (`tokenizers-0.23.2/src/pre_tokenizers/byte_level.rs:44`):
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
/// The alternation's order is the pattern's: the contractions first, then an optional ASCII space with a letter run
/// (or a digit run, or a punctuation run), and whitespace last; the digit run is `\p{N}+`, not one piece per digit.
fn pieceEnd(text: []const u8, i: usize) Error!usize {
    if (text[i] == '\'') {
        if (i + 1 < text.len) {
            switch (text[i + 1]) {
                's', 't', 'm', 'd' => return i + 2,
                'r' => if (i + 2 < text.len and text[i + 2] == 'e') return i + 3,
                'v' => if (i + 2 < text.len and text[i + 2] == 'e') return i + 3,
                'l' => if (i + 2 < text.len and text[i + 2] == 'l') return i + 3,
                else => {},
            }
        }
    }
    if (try runAfterSpace(text, i, kit_tokenizer.isLetter)) |end| return end;
    if (try runAfterSpace(text, i, kit_tokenizer.isDigit)) |end| return end;
    if (try runAfterSpace(text, i, isOther)) |end| return end;

    // `\s+(?!\S)` then `\s+`: the whole run when nothing non-whitespace follows, else the run's first `n - 1`
    // characters, leaving the last one to the next piece (so `   word` keeps ` word` together).
    const run = wsEnd(text, i);
    if (run == i) return error.UnmatchedPosition;
    if (run == text.len) return run;
    const last = cpLenAt(text, run);
    return if (run - last > i) run - last else run;
}

/// ` ?X+` for a character class X: one optional ASCII space, then at least one X.
fn runAfterSpace(text: []const u8, i: usize, comptime class: fn (u21) bool) Error!?usize {
    var j = i;
    if (text[j] == ' ') {
        if (j + 1 >= text.len or !class(cpAt(text, j + 1))) return null;
        j += 1;
    } else if (!class(cpAt(text, j))) return null;
    var end = j;
    while (end < text.len and class(cpAt(text, end))) end += cpLen(text, end);
    return if (end > j) end else null;
}

fn isOther(cp: u21) bool {
    return !kit_tokenizer.isWhitespaceCp(cp) and !kit_tokenizer.isLetter(cp) and !kit_tokenizer.isDigit(cp);
}

fn wsEnd(text: []const u8, from: usize) usize {
    var end = from;
    while (end < text.len) {
        const cp = cpAt(text, end);
        if (!kit_tokenizer.isWhitespaceCp(cp)) break;
        end += cpLen(text, end);
    }
    return end;
}

// ── BPE ──

const Sym = struct { start: u32, end: u32 };

const Node = struct { start: u32, end: u32, prev: i32, next: i32, ver: u32 };

/// A candidate pair, ordered by merge rank and then by the left node: the kit's `bpeMerge` ordering
/// (`tokenizer.zig:849-872`), which is the reference's lowest rank first, leftmost on a tie.
const Cand = struct {
    rank: u32,
    left: u32,
    right: u32,
    lver: u32,
    rver: u32,

    fn order(_: void, x: Cand, y: Cand) std.math.Order {
        if (x.rank != y.rank) return std.math.order(x.rank, y.rank);
        return std.math.order(x.left, y.left);
    }
};

const Heap = std.PriorityQueue(Cand, void, Cand.order);

/// Greedy BPE over one pre-token's byte-level spelling, in code points: every node is a run of whole characters,
/// and a merge extends the left node over the right (`tokenizer.zig:879-955` without its per-byte fallback, which
/// this vocabulary cannot need). The surviving nodes come out as half-open byte ranges into `uni`.
fn bpe(
    a: std.mem.Allocator,
    tok: *const kit_tokenizer.Tokenizer,
    uni: []const u8,
    n_chars: usize,
    nodes: *std.ArrayList(Node),
    syms: *std.ArrayList(Sym),
) !void {
    nodes.clearRetainingCapacity();
    var at: usize = 0;
    while (at < uni.len) {
        const len = std.unicode.utf8ByteSequenceLength(uni[at]) catch unreachable;
        const end = at + len;
        try nodes.append(a, .{
            .start = @intCast(at),
            .end = @intCast(end),
            .prev = @as(i32, @intCast(nodes.items.len)) - 1,
            .next = if (end < uni.len) @as(i32, @intCast(nodes.items.len)) + 1 else -1,
            .ver = 0,
        });
        at = end;
    }
    std.debug.assert(nodes.items.len == n_chars);

    var heap: Heap = .initContext({});
    defer heap.deinit(a);
    if (nodes.items.len > 1) {
        for (0..nodes.items.len - 1) |j| try push(a, tok, &heap, nodes.items, uni, @intCast(j), @intCast(j + 1));
    }
    while (heap.pop()) |c| {
        const ns = nodes.items;
        if (ns[c.left].ver != c.lver or ns[c.right].ver != c.rver) continue;
        ns[c.left].end = ns[c.right].end;
        ns[c.left].ver += 1;
        ns[c.right].ver += 1;
        ns[c.left].next = ns[c.right].next;
        if (ns[c.right].next >= 0) ns[@intCast(ns[c.right].next)].prev = @intCast(c.left);
        if (ns[c.left].prev >= 0) try push(a, tok, &heap, ns, uni, @intCast(ns[c.left].prev), c.left);
        if (ns[c.left].next >= 0) try push(a, tok, &heap, ns, uni, c.left, @intCast(ns[c.left].next));
    }

    var cur: i32 = if (nodes.items.len > 0) 0 else -1;
    while (cur >= 0) : (cur = nodes.items[@intCast(cur)].next) {
        const n = nodes.items[@intCast(cur)];
        try syms.append(a, .{ .start = n.start, .end = n.end });
    }
}

fn push(a: std.mem.Allocator, tok: *const kit_tokenizer.Tokenizer, heap: *Heap, nodes: []const Node, uni: []const u8, l: u32, r: u32) !void {
    const pair = kit_tokenizer.Tokenizer.MergePair{
        .left = uni[nodes[l].start..nodes[l].end],
        .right = uni[nodes[r].start..nodes[r].end],
    };
    if (tok.merge_ranks.get(pair)) |rank| {
        try heap.push(a, .{ .rank = rank, .left = l, .right = r, .lver = nodes[l].ver, .rver = nodes[r].ver });
    }
}

// ── UTF-8 and code-point tables ──

fn cpLenAt(text: []const u8, at: usize) usize {
    // The byte before `at` starts the last character of the run ending there.
    var back: usize = 1;
    while (back <= 4 and at >= back and text[at - back] & 0xC0 == 0x80) back += 1;
    return back;
}

fn cpLen(text: []const u8, at: usize) usize {
    return std.unicode.utf8ByteSequenceLength(text[at]) catch unreachable;
}

fn cpAt(text: []const u8, at: usize) u21 {
    const n = cpLen(text, at);
    return std.unicode.utf8Decode(text[at .. at + n]) catch unreachable;
}

/// The code point that contains byte `at` (floor of a table of code-point starts).
fn cpFloor(starts: []const usize, at: usize) usize {
    var lo: usize = 0;
    var hi: usize = starts.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (starts[mid] <= at) lo = mid + 1 else hi = mid;
    }
    return lo - 1;
}

/// The first code point that starts at or after byte `at`: a character split over tokens ends at its end, not in it.
fn cpCeil(starts: []const usize, at: usize) usize {
    var lo: usize = 0;
    var hi: usize = starts.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (starts[mid] < at) lo = mid + 1 else hi = mid;
    }
    return lo;
}

/// The ordinal of the character containing byte `at` in a table of character starts with a `len` sentinel.
fn cpIndex(starts: []const u32, at: u32) usize {
    var lo: usize = 0;
    var hi: usize = starts.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (starts[mid] <= at) lo = mid + 1 else hi = mid;
    }
    return lo - 1;
}

// ── tests ──

const testing = std.testing;
const fixture = @import("fixture.zig");

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn tokensDir() ?[]const u8 {
    const z = getenv("BLUEMAGPIE_V2_TOKENS_DIR") orelse return null;
    return std.mem.span(z);
}

fn str(obj: std.json.ObjectMap, name: []const u8) ![]const u8 {
    return switch (obj.get(name) orelse return error.BadFixture) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn optionalStr(obj: std.json.ObjectMap, name: []const u8) !?[]const u8 {
    return switch (obj.get(name) orelse return error.BadFixture) {
        .null => null,
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn optionalInt(obj: std.json.ObjectMap, name: []const u8) !?i64 {
    return switch (obj.get(name) orelse return error.BadFixture) {
        .null => null,
        .integer => |i| i,
        else => error.BadFixture,
    };
}

test "tts_bluemagpie_v2 tokens: the tokenizer's load time and bytes, for the plugin's load bill" {
    const dir = tokensDir() orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var gpa: std.heap.DebugAllocator(.{ .enable_memory_limit = true }) = .init;
    defer _ = gpa.deinit();
    const a = gpa.allocator();
    const rss_before = std.posix.getrusage(0).maxrss;
    const t0 = std.Io.Clock.awake.now(io).nanoseconds;
    var tok = try kit_tokenizer.loadTokenizer(io, a, dir);
    const ns = std.Io.Clock.awake.now(io).nanoseconds - t0;
    const bytes = gpa.total_requested_bytes;
    const rss_after = std.posix.getrusage(0).maxrss;
    std.debug.print("\n[tokens] tokenizer.json loaded in {d:.1} ms, {d} bytes allocated, maxrss {d} -> {d} MiB\n", .{
        @as(f64, @floatFromInt(ns)) / 1e6,
        bytes,
        @divTrunc(rss_before, 1 << 20),
        @divTrunc(rss_after, 1 << 20),
    });
    try testing.expect(bytes > 1 << 20);
    tok.deinit();
}

test "tts_bluemagpie_v2 tokens: every recorded text encodes as tokenizers does and binds as the front end does" {
    const path = fixture.fixturePath("TOKENS") orelse return error.SkipZigTest;
    const dir = tokensDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try fixture.Fixture.open(a, path);
    defer fx.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = try kit_tokenizer.loadTokenizer(io, a, dir);
    defer tok.deinit();

    const cases = try fx.list(null, "cases");
    try testing.expect(cases.len >= 300);
    var bound: usize = 0;
    for (cases) |case| {
        const obj = case.object;
        const text = try str(obj, "text");
        const want_prompt = try str(obj, "prompt");

        // The prompt the reference encoded is the one this plugin renders.
        const mine = try barbet_plan.renderPrompt(a, null, text);
        defer a.free(mine);
        try testing.expectEqualStrings(want_prompt, mine);

        var enc = try encode(a, &tok, want_prompt);
        defer enc.deinit(a);
        const want_ids = try fixture.flatten(a, obj.get("ids") orelse return error.BadFixture);
        defer a.free(want_ids.data);
        defer a.free(want_ids.shape);
        try testing.expectEqual(want_ids.data.len, enc.ids.len);
        for (want_ids.data, enc.ids) |w, g| try testing.expectEqual(@as(u32, @intFromFloat(w)), g);

        const want_offsets = try fixture.flatten(a, obj.get("offsets") orelse return error.BadFixture);
        defer a.free(want_offsets.data);
        defer a.free(want_offsets.shape);
        try testing.expectEqual(@as(usize, 2), want_offsets.shape.len);
        try testing.expectEqual(enc.offsets.len, want_offsets.shape[0]);
        for (enc.offsets, 0..) |o, i| {
            try testing.expectEqual(@as(usize, @intFromFloat(want_offsets.data[2 * i])), o.start);
            try testing.expectEqual(@as(usize, @intFromFloat(want_offsets.data[2 * i + 1])), o.end);
        }

        // The words of the case, then the binding the reference answered (or the error it raised).
        const want_words = try fixture.flatten(a, obj.get("words") orelse return error.BadFixture);
        defer a.free(want_words.data);
        defer a.free(want_words.shape);
        const spans = try a.alloc(plan.Span, want_words.shape[0]);
        defer a.free(spans);
        for (spans, 0..) |*s, i| s.* = .{
            .start = @intFromFloat(want_words.data[2 * i]),
            .end = @intFromFloat(want_words.data[2 * i + 1]),
        };

        const want_error = try optionalStr(obj, "error");
        if (want_error) |name| {
            // The reference's two refusals: the prompt does not hold the text exactly once, or a position is
            // covered by no token. The corpus only reaches the first (there is no normalizer, so no character is
            // dropped); `tokens_plan.zig`'s hand-made encodings cover the second.
            if (std.mem.eql(u8, name, "AssertionError")) {
                try testing.expectError(error.PromptTextNotUnique, chunk(a, &tok, text, spans));
            } else {
                try testing.expectEqualStrings("IndexError", name);
                try testing.expectError(error.NoPrefixToken, chunk(a, &tok, text, spans));
            }
            continue;
        }
        var c = try chunk(a, &tok, text, spans);
        defer c.deinit(a);
        const want_offset = try optionalInt(obj, "lm_offset") orelse return error.BadFixture;
        try testing.expectEqual(@as(usize, @intCast(want_offset)), try plan.lmOffset(want_prompt, text));
        try testing.expectEqual(@as(u32, @intCast(try optionalInt(obj, "n_tokens") orelse return error.BadFixture)), c.binding.n_tokens);
        try testing.expectEqual(@as(usize, c.ids.len), @as(usize, c.binding.n_tokens));
        try testing.expectEqual(@as(u32, @intCast(try optionalInt(obj, "prefix_token") orelse return error.BadFixture)), c.binding.prefix_token);
        const want_tokens = try fixture.flatten(a, obj.get("tokens") orelse return error.BadFixture);
        defer a.free(want_tokens.data);
        defer a.free(want_tokens.shape);
        try testing.expectEqual(want_tokens.data.len, c.binding.tokens.len);
        for (want_tokens.data, c.binding.tokens) |w, g| try testing.expectEqual(@as(u32, @intFromFloat(w)), g);
        bound += 1;
    }
    try testing.expect(bound >= 300);
}

test "tts_bluemagpie_v2 tokens: every recorded style prompt is sample_voice's" {
    const path = fixture.fixturePath("TOKENS") orelse return error.SkipZigTest;
    const dir = tokensDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try fixture.Fixture.open(a, path);
    defer fx.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = try kit_tokenizer.loadTokenizer(io, a, dir);
    defer tok.deinit();

    const styles = try fx.list(null, "styles");
    try testing.expect(styles.len >= 40);
    for (styles) |case| {
        const obj = case.object;
        const description = try str(obj, "description");
        var got = try styleIds(a, &tok, description);
        defer got.deinit(a);

        const want_user = try fixture.flatten(a, obj.get("user_ids") orelse return error.BadFixture);
        defer a.free(want_user.data);
        defer a.free(want_user.shape);
        try testing.expectEqual(want_user.data.len, got.user_ids.len);
        for (want_user.data, got.user_ids) |w, g| try testing.expectEqual(@as(u32, @intFromFloat(w)), g);

        const want_ids = try fixture.flatten(a, obj.get("ids") orelse return error.BadFixture);
        defer a.free(want_ids.data);
        defer a.free(want_ids.shape);
        try testing.expectEqual(want_ids.data.len, got.ids.len);
        for (want_ids.data, got.ids) |w, g| try testing.expectEqual(@as(u32, @intFromFloat(w)), g);
        const shift = switch (obj.get("shift") orelse return error.BadFixture) {
            .integer => |i| i,
            else => return error.BadFixture,
        };
        try testing.expectEqual(@as(u32, @intCast(shift)), got.shift);
    }
}
