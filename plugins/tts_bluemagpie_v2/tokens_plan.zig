//! The token binding of the reference front end, as pure logic: each word of a chunk is bound to the token that
//! holds its last character, and the chunk's leading silence to the last token of the role prefix
//! (`renderer-v5/frontend.py:159-163`). No kit and no MLX, so `zig build test` runs these rules without a tokenizer:
//! the encoder that produces the ids and offsets is `tokens.zig`, and `bind` does not care where they came from.
//!
//! A position is a code-point index into the prompt, and an offset is the half-open code-point range a token covers —
//! the `tokenizers` library's own convention (`Encoding.offsets` in Python), not bytes. Several tokens may cover the
//! same position (a character split into its UTF-8 bytes is one range on every token that carries a part of it), and
//! the reference takes the last of them (`frontend.py:160`, the `[-1]`).

const std = @import("std");

pub const Error = error{
    OutOfMemory,
    /// A word span that is empty or reversed; the front end's own words never are.
    BadSpan,
    /// Ids and offsets of different lengths, or more tokens than a `u32` token id count.
    BadEncoding,
    /// The prompt does not hold the text exactly once (`frontend.py:156`, `assert prompt.count(lm_text) == 1`).
    PromptTextNotUnique,
    /// A prompt that is not UTF-8.
    InvalidUtf8,
    /// No token ends at or before the text's first character (`frontend.py:161`, the `[-1]` of an empty list).
    NoPrefixToken,
    /// The word's last character is covered by no token (`frontend.py:160`, `IndexError`).
    UncoveredPosition,
};

/// A word of the chunk: its half-open code-point range in the language model's text.
pub const Span = struct { start: usize, end: usize };

/// The half-open code-point range a token covers.
pub const Offset = struct { start: usize, end: usize };

/// One prompt's tokens: the ids in order and the range each covers.
pub const Encoding = struct { ids: []const u32, offsets: []const Offset };

/// `dict(words=..., prefix_token=..., n_tokens=...)` (`frontend.py:164`).
pub const Binding = struct {
    /// The index of the token the leading silence binds to, against this encoding.
    prefix_token: u32,
    /// `len(enc.ids)`: the reference's `n_tokens`, which the engine checks against the transcript-only prompt's own
    /// count (`renderer-v5/engine.py:690`, `assert len(iu) == f['n_tokens']`).
    n_tokens: u32,
    /// One token per word, in the words' order.
    tokens: []u32,

    pub fn deinit(self: *Binding, a: std.mem.Allocator) void {
        a.free(self.tokens);
    }
};

/// `w['token'] = token_at(w['span'][1] - 1)` for every word, and `prefix = ...[-1]` (`frontend.py:159-163`).
pub fn bind(a: std.mem.Allocator, enc: Encoding, lm_offset: usize, words: []const Span) Error!Binding {
    if (enc.ids.len != enc.offsets.len or enc.ids.len > std.math.maxInt(u32)) return error.BadEncoding;

    // `[i for i, (a, b) in enumerate(enc.offsets) if a < b <= off][-1]`: the last non-empty range ending at or
    // before the text. A zero-width range (a trimmed space, an added token's own text) ends at or before `off` too,
    // but `a < b` leaves it out, and so does this.
    var prefix: ?u32 = null;
    for (enc.offsets, 0..) |o, i| {
        if (o.start < o.end and o.end <= lm_offset) prefix = @intCast(i);
    }
    const prefix_token = prefix orelse return error.NoPrefixToken;

    const tokens = try a.alloc(u32, words.len);
    errdefer a.free(tokens);
    for (words, tokens) |w, *t| {
        if (w.start >= w.end) return error.BadSpan;
        const pos = std.math.add(usize, lm_offset, w.end - 1) catch return error.BadSpan;
        var found: ?u32 = null;
        for (enc.offsets, 0..) |o, i| {
            if (o.start <= pos and pos < o.end) found = @intCast(i);
        }
        t.* = found orelse return error.UncoveredPosition;
    }
    return .{ .prefix_token = prefix_token, .n_tokens = @intCast(enc.ids.len), .tokens = tokens };
}

/// `off = prompt.index(lm_text)` guarded by `assert prompt.count(lm_text) == 1` (`frontend.py:156-157`), in code
/// points. `std.mem.indexOfPos` is the same search over this text: UTF-8 is self-synchronizing, so a valid needle
/// matches only at character boundaries. Python's `count` of an empty string is `len + 1`, never 1, so an empty text
/// is refused here as the assertion refuses it.
pub fn lmOffset(prompt: []const u8, text: []const u8) Error!usize {
    if (text.len == 0) return error.PromptTextNotUnique;
    var count: usize = 0;
    var first: usize = 0;
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, prompt, from, text)) |at| {
        if (count == 0) first = at;
        count += 1;
        from = at + text.len;
    }
    if (count != 1) return error.PromptTextNotUnique;
    return std.unicode.utf8CountCodepoints(prompt[0..first]) catch error.InvalidUtf8;
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 tokens_plan: overlapping ranges take the last token, and a word that ends the text is bound" {
    const a = testing.allocator;
    // The prompt's role prefix ends at 3; the text is code points 3..7.
    const enc = Encoding{
        .ids = &.{ 10, 11, 12, 13, 14 },
        .offsets = &.{
            .{ .start = 0, .end = 3 }, // the prefix token
            .{ .start = 3, .end = 4 }, // a character as two tokens: both cover it
            .{ .start = 3, .end = 4 },
            .{ .start = 4, .end = 6 },
            .{ .start = 6, .end = 7 },
        },
    };
    var b = try bind(a, enc, 3, &.{ .{ .start = 0, .end = 1 }, .{ .start = 1, .end = 4 } });
    defer b.deinit(a);
    try testing.expectEqual(@as(u32, 0), b.prefix_token);
    try testing.expectEqual(@as(u32, 5), b.n_tokens);
    try testing.expectEqualSlices(u32, &.{ 2, 4 }, b.tokens); // the last of the two, and the word that ends the text

    // A word whose last character sits inside a token that also covers earlier text.
    var one = try bind(a, enc, 3, &.{.{ .start = 3, .end = 4 }});
    defer one.deinit(a);
    try testing.expectEqualSlices(u32, &.{4}, one.tokens);
}

test "tts_bluemagpie_v2 tokens_plan: the prefix is the last token ending at or before the text, and its absence is named" {
    const a = testing.allocator;
    const enc = Encoding{
        .ids = &.{ 1, 2, 3, 4 },
        // A zero-width range (start == end) is not a prefix token, and neither is one that reaches into the text.
        .offsets = &.{ .{ .start = 0, .end = 2 }, .{ .start = 2, .end = 2 }, .{ .start = 2, .end = 4 }, .{ .start = 4, .end = 5 } },
    };
    var b = try bind(a, enc, 2, &.{.{ .start = 0, .end = 2 }});
    defer b.deinit(a);
    try testing.expectEqual(@as(u32, 0), b.prefix_token);

    try testing.expectError(error.NoPrefixToken, bind(a, enc, 0, &.{.{ .start = 0, .end = 1 }}));
    // A word whose last character no token covers: the gap at 5 is covered by nothing.
    try testing.expectError(error.UncoveredPosition, bind(a, enc, 2, &.{.{ .start = 3, .end = 4 }}));
    // An empty word is not the reference's input.
    try testing.expectError(error.BadSpan, bind(a, enc, 2, &.{.{ .start = 1, .end = 1 }}));
    const short = Encoding{ .ids = &.{1}, .offsets = &.{} };
    try testing.expectError(error.BadEncoding, bind(a, short, 0, &.{}));
}

test "tts_bluemagpie_v2 tokens_plan: lmOffset is prompt.index under the count assertion, in code points" {
    try testing.expectEqual(@as(usize, 19), try lmOffset("<s><|user_channel|>abc\n", "abc"));
    try testing.expectEqual(@as(usize, 1), try lmOffset("⿻x", "x")); // a three-byte character counts as one
    try testing.expectError(error.PromptTextNotUnique, lmOffset("asa", "a"));
    try testing.expectError(error.PromptTextNotUnique, lmOffset("abc", "z"));
    try testing.expectError(error.PromptTextNotUnique, lmOffset("abc", ""));
    try testing.expectError(error.PromptTextNotUnique, lmOffset("aaaa", "aa")); // non-overlapping, like Python
    try testing.expectEqual(@as(usize, 0), try lmOffset("aaa", "aa"));
}
