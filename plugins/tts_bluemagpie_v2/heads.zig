//! The two trained heads of V2's text front end, outside the Barbet LM and the renderer.
//!
//! 1. The English letter-to-phone transformer (`renderer-v6/g2p.py:38-103` at 458703a485): a 256-wide
//!    encoder–decoder with 4+4 pre-norm layers, 4 heads, ReLU feed-forward at 4·256, learned positional
//!    embeddings of 64 rows and a 57-row phone classifier. `renderer-v6/english_g2p.py:52-67` builds it with no
//!    configuration at all — `Net()`, then a bare state dict — so every dimension here is a reference default and
//!    a checkpoint that disagrees with them is refused by name (`G2P.check`).
//! 2. The number-reading head (`reading/num_reader.py:23-29, 56-68`): an embedding of the digit count (9 × 32)
//!    concatenated after four stacked Barbet states (4 · 1536 = 6144), then 6176 → 512 → SiLU → 512 → 2 and an
//!    argmax. `decide` normalises the states with `mean`/`sd` read from the checkpoint (`num_reader.py:35-37,
//!    63-64`), so `normalise` is a separate step and those statistics are arguments, never constants here. The
//!    head never runs the LM: its states arrive as an input.
//!
//! The symbol tables and the n-best search need no device, and they live in `heads_plan.zig` so their tests run
//! in the MLX-free binary; this file carries them, the model code and the parity tests.
//!
//! Layouts: a sequence is `[B, T, C]` and ids are int32 `[B, T]`; every tensor is f32, as the reference ships it.

const std = @import("std");
const ops = @import("ops.zig");
const plan = @import("heads_plan.zig");
const mlx = @import("mlx_serve").mlx;

const Graph = ops.Graph;
const Array = ops.Array;
const Weights = ops.Weights;

pub const Error = ops.Error || error{ BadShape, VocabularyMismatch };

pub const CHARS = plan.CHARS;
pub const PHONES = plan.PHONES;
pub const bos = plan.bos;
pub const eos = plan.eos;
pub const max_letters = plan.max_letters;
pub const charId = plan.charId;
pub const letters = plan.letters;
pub const Beam = plan.Beam;
pub const Alt = plan.Alt;
pub const freeAlts = plan.freeAlts;
pub const Search = plan.Search;
pub const digitByDigit = plan.digitByDigit;

/// `Net`'s defaults, the only geometry the release constructs (`g2p.py:38-46`).
pub const d: usize = 256;
pub const layers: usize = 4;
pub const heads: usize = 4;
pub const ff: usize = 4 * d;
pub const pos_rows: usize = 64;
const eps: f32 = 1e-5;

// ── array helpers ──

fn dims(x: Array) []const c_int {
    return mlx.getShape(x);
}

fn nrows(x: Array) usize {
    return @intCast(dims(x)[0]);
}

fn relu(g: *Graph, x: Array) Error!Array {
    return g.maximum(x, try g.scalarLike(x, 0));
}

/// `{prefix}.{suffix}` for one weight name; the reference's own keys, resolved at call time.
fn key(buf: []u8, prefix: []const u8, suffix: []const u8) Error![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ prefix, suffix }) catch error.BadShape;
}

fn weight(store: *const Weights, prefix: []const u8, suffix: []const u8) Error!Array {
    var buf: [192]u8 = undefined;
    return ops.weight(store, try key(&buf, prefix, suffix));
}

/// `0` where `ids != 0`, `-inf` where they are 0, shaped `[B, 1, 1, T]`: what `src_key_padding_mask=x == 0` and
/// `tgt_key_padding_mask=y == 0` do to torch's attention (`g2p.py:50-64`).
pub fn padMask(g: *Graph, ids: Array) Error!Array {
    const sh = dims(ids);
    const pad = try g.equal(ids, try g.scalar(0, .int32));
    const add = try g.where(pad, try g.scalar(-std.math.inf(f32), .float32), try g.scalar(0, .float32));
    return g.reshape(add, &.{ sh[0], 1, 1, sh[1] });
}

/// `torch.triu(ones(L, L), 1)` as an additive mask, plus the target key padding of `y` (`g2p.py:56-58`).
fn causalMask(g: *Graph, y: Array) Error!Array {
    const l: usize = @intCast(dims(y)[1]);
    const buf = try g.a.alloc(f32, l * l);
    defer g.a.free(buf);
    for (0..l) |i| {
        for (0..l) |j| buf[i * l + j] = if (j > i) -std.math.inf(f32) else 0;
    }
    const causal = try g.fromSlice(f32, buf, &.{ 1, 1, @intCast(l), @intCast(l) });
    return g.add(causal, try padMask(g, y));
}

// ── the letter-to-phone transformer ──

pub const G2P = struct {
    /// `Net.encode`: `ce(x)·sqrt(d) + pos(0…T-1)`, four pre-norm encoder layers, a final LayerNorm. `mask` is
    /// `padMask(x)`, and the caller keeps it for `decode`.
    pub fn encode(g: *Graph, store: *const Weights, x: Array, mask: Array) Error!Array {
        var buf: [160]u8 = undefined;
        const t = dims(x)[1];
        var c = g.scope();
        defer c.deinit();

        var h = try c.mulScalar(try c.take(try ops.weight(store, "ce.weight"), x, 0), @sqrt(@as(f32, @floatFromInt(d))));
        const pos = try c.take(try ops.weight(store, "pos.weight"), try c.arange(0, @floatFromInt(t), 1, .int32), 0);
        h = try c.add(h, try c.broadcast(pos, &.{ 1, t, d }));

        for (0..layers) |i| {
            const p = std.fmt.bufPrint(&buf, "tf.encoder.layers.{d}", .{i}) catch return error.BadShape;
            h = try block(&c, store, h, p, mask, null, null);
        }
        return g.keep(try c.layerNorm(h, try ops.weight(store, "tf.encoder.norm.weight"), try ops.weight(store, "tf.encoder.norm.bias"), eps));
    }

    /// `Net.decode`: `pe(y)·sqrt(d) + pos(0…L-1)` into self-attention under the causal and target-padding mask,
    /// cross-attention on `mem` under `src_mask` (the encoder's key padding, or null when the batch has none, as
    /// in the search), then the classifier.
    pub fn decode(g: *Graph, store: *const Weights, mem: Array, y: Array, src_mask: ?Array) Error!Array {
        var buf: [160]u8 = undefined;
        const l = dims(y)[1];
        var c = g.scope();
        defer c.deinit();

        const tgt_mask = try causalMask(&c, y);
        var h = try c.mulScalar(try c.take(try ops.weight(store, "pe.weight"), y, 0), @sqrt(@as(f32, @floatFromInt(d))));
        const pos = try c.take(try ops.weight(store, "pos.weight"), try c.arange(0, @floatFromInt(l), 1, .int32), 0);
        h = try c.add(h, try c.broadcast(pos, &.{ 1, l, d }));

        for (0..layers) |i| {
            const p = std.fmt.bufPrint(&buf, "tf.decoder.layers.{d}", .{i}) catch return error.BadShape;
            h = try block(&c, store, h, p, tgt_mask, mem, src_mask);
        }
        const final = try c.layerNorm(h, try ops.weight(store, "tf.decoder.norm.weight"), try ops.weight(store, "tf.decoder.norm.bias"), eps);
        return g.keep(try c.linear(final, try ops.weight(store, "out.weight"), try ops.weight(store, "out.bias")));
    }

    /// `Net.forward`: `decode(encode(x), x == 0, y)` (`g2p.py:44-45, 72-74`).
    pub fn forward(g: *Graph, store: *const Weights, x: Array, y: Array) Error!Array {
        var c = g.scope();
        defer c.deinit();
        const mask = try padMask(&c, x);
        return g.keep(try decode(&c, store, try encode(&c, store, x, mask), y, mask));
    }

    /// The checkpoint's rows are the tables in `heads_plan.zig` and the reference's own widths. A `g2p.pt` from
    /// another vocabulary or another `Net(...)` geometry is a named refusal, never a silently wrong phone string.
    pub fn check(store: *const Weights) Error!void {
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        const ce = try ops.weight(store, "ce.weight");
        const pe = try ops.weight(store, "pe.weight");
        const out = try ops.weight(store, "out.weight");
        if (nrows(ce) != CHARS.len or dims(ce)[1] != d) return error.VocabularyMismatch;
        if (nrows(pe) != PHONES.len or dims(pe)[1] != d) return error.VocabularyMismatch;
        if (nrows(out) != PHONES.len or dims(out)[1] != d) return error.VocabularyMismatch;
        const pos = try ops.weight(store, "pos.weight");
        if (nrows(pos) != pos_rows or dims(pos)[1] != d) return error.VocabularyMismatch;
        for (0..layers) |i| {
            const enc = std.fmt.bufPrint(&b1, "tf.encoder.layers.{d}", .{i}) catch return error.BadShape;
            const dec = std.fmt.bufPrint(&b2, "tf.decoder.layers.{d}", .{i}) catch return error.BadShape;
            for ([_][]const u8{ enc, dec }) |p| {
                if (dims(try weight(store, p, "linear1.weight"))[0] != ff) return error.VocabularyMismatch;
                if (dims(try weight(store, p, "self_attn.in_proj_weight"))[0] != 3 * d) return error.VocabularyMismatch;
            }
        }
    }
};

/// One layer of `nn.Transformer(norm_first=True)`: a pre-norm attention residual, the cross-attention residual
/// between them in the decoder (`mem` set), and a pre-norm feed-forward residual.
fn block(g: *Graph, store: *const Weights, h: Array, prefix: []const u8, mask: Array, mem: ?Array, src_mask: ?Array) Error!Array {
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    var c = g.scope();
    defer c.deinit();

    var x = try c.add(h, try attn(&c, store, try norm(&c, store, prefix, "norm1", h), try key(&b1, prefix, "self_attn"), null, mask));
    if (mem) |m| {
        const cross = try key(&b2, prefix, "multihead_attn");
        x = try c.add(x, try attn(&c, store, try norm(&c, store, prefix, "norm2", x), cross, m, src_mask));
    }
    const h2 = try norm(&c, store, prefix, if (mem != null) "norm3" else "norm2", x);
    return g.keep(try c.add(x, try ffBlock(&c, store, prefix, h2)));
}

fn norm(g: *Graph, store: *const Weights, prefix: []const u8, which: []const u8, x: Array) Error!Array {
    var buf: [160]u8 = undefined;
    const n = try key(&buf, prefix, which);
    return g.layerNorm(x, try weight(store, n, "weight"), try weight(store, n, "bias"), eps);
}

fn ffBlock(g: *Graph, store: *const Weights, prefix: []const u8, x: Array) Error!Array {
    var buf: [160]u8 = undefined;
    const l1 = try key(&buf, prefix, "linear1");
    const h = try relu(g, try g.linear(x, try weight(store, l1, "weight"), try weight(store, l1, "bias")));
    const l2 = try key(&buf, prefix, "linear2");
    return g.linear(h, try weight(store, l2, "weight"), try weight(store, l2, "bias"));
}

/// `nn.MultiheadAttention` as `g2p.py` uses it: one `in_proj_weight`/`in_proj_bias` cut into q, k, v, `out_proj`
/// after the head merge, `scale = 1/sqrt(head_dim)` as torch's default.
fn attn(g: *Graph, store: *const Weights, x: Array, prefix: []const u8, mem: ?Array, mask: ?Array) Error!Array {
    const in_w = try weight(store, prefix, "in_proj_weight");
    const in_b = try weight(store, prefix, "in_proj_bias");
    const dh: c_int = @intCast(d / heads);
    const dw: c_int = @intCast(d);
    const src = mem orelse x;

    const q = try g.splitHeads(try g.linear(x, try g.sliceAxis(in_w, 0, 0, dw), try g.sliceAxis(in_b, 0, 0, dw)), heads, dh);
    const k = try g.splitHeads(try g.linear(src, try g.sliceAxis(in_w, 0, dw, 2 * dw), try g.sliceAxis(in_b, 0, dw, 2 * dw)), heads, dh);
    const v = try g.splitHeads(try g.linear(src, try g.sliceAxis(in_w, 0, 2 * dw, 3 * dw), try g.sliceAxis(in_b, 0, 2 * dw, 3 * dw)), heads, dh);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(dh)));
    const o = if (mask) |m| try g.sdpa(q, k, v, scale, .{ .array = m }) else try g.sdpa(q, k, v, scale, .none);
    return g.linear(try g.mergeHeads(o), try weight(store, prefix, "out_proj.weight"), try weight(store, prefix, "out_proj.bias"));
}

// ── n-best through the net ──

/// `G2P.nbest` (`g2p.py:76-103`): one encode, then one decode per step for every live beam; the device only
/// supplies the final position's log probabilities to `Search`. Allocates from the graph's allocator; release with
/// `freeAlts`.
pub fn nbest(g: *Graph, store: *const Weights, word: []const u8, search: Search) Error![]Alt {
    const a = g.a;
    var ids: [max_letters]u32 = undefined;
    const n = letters(word, &ids);
    if (n == 0) return a.alloc(Alt, 0);

    var ibuf: [max_letters]i32 = undefined;
    for (ids[0..n], 0..) |id, i| ibuf[i] = @intCast(id);
    const x = try g.fromSlice(i32, ibuf[0..n], &.{ 1, @intCast(n) });
    const t = dims(x)[1];
    const mem = try G2P.encode(g, store, x, try padMask(g, x));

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

    var first: Beam = .{};
    try first.tokens.append(a, bos);
    try live.append(a, first);

    for (0..search.stepCount(n)) |_| {
        if (live.items.len == 0) break;
        const b: c_int = @intCast(live.items.len);
        const l: usize = live.items[0].tokens.items.len;
        const ybuf = try a.alloc(i32, @as(usize, @intCast(b)) * l);
        defer a.free(ybuf);
        for (live.items, 0..) |hyp, i| @memcpy(ybuf[i * l ..][0..l], hyp.tokens.items);
        const y = try g.fromSlice(i32, ybuf, &.{ b, @intCast(l) });

        var c = g.scope();
        defer c.deinit();
        const logits = try G2P.decode(&c, store, try c.broadcast(mem, &.{ b, t, @intCast(d) }), y, null);
        const lp = try ops.readF32(&c, try c.sliceAxis(logits, 1, @intCast(l - 1), @intCast(l)));
        defer a.free(lp);
        for (0..@intCast(b)) |i| plan.logSoftmax(lp[i * PHONES.len ..][0..PHONES.len]);

        try search.advance(a, live.items, lp, &next, &done);
        for (live.items) |*old| old.deinit(a);
        live.clearRetainingCapacity();
        try live.appendSlice(a, next.items);
        next.clearRetainingCapacity();
        if (search.finished(live.items, done.items)) break;
    }
    return search.collect(a, done.items);
}

// ── the number-reading head ──

pub const NumberReader = struct {
    /// `Head.forward` (`num_reader.py:26-29`): `[states, e(digits)] → 6176 → 512 → SiLU → 512 → 2`. Dropout is an
    /// identity in `eval`, so it does not appear. `states` is `[N, 6144]`, the four stacked Barbet states in the
    /// order `decide` gathers them — last digit's token, +1, +2, and the prompt's last token — and `digits` is
    /// `[N]` with the count capped at 8 (`num_reader.py:62-65`).
    pub fn forward(g: *Graph, store: *const Weights, states: Array, digits: Array) Error!Array {
        const sh = dims(states);
        const n = sh[0];
        if (dims(states).len != 2 or dims(digits).len != 1 or dims(digits)[0] != n) return error.BadShape;
        if (sh[1] != 4 * 1536) return error.BadShape;

        const e = try ops.weight(store, "e.weight");
        const rows = nrows(e);
        const host = try ops.readF32(g, digits);
        defer g.a.free(host);
        for (host) |v| {
            if (v < 0 or v >= @as(f32, @floatFromInt(rows))) return error.BadShape;
        }

        var c = g.scope();
        defer c.deinit();
        const h = try c.concat(&.{ states, try c.take(e, digits, 0) }, 1);
        const hid = try c.silu(try c.linear(h, try ops.weight(store, "net.1.weight"), try ops.weight(store, "net.1.bias")));
        return g.keep(try c.linear(hid, try ops.weight(store, "net.4.weight"), try ops.weight(store, "net.4.bias")));
    }

    /// `e.weight` is 9 rows for digit counts 0…8 and the linear rows are the reference's 6176 = 4 · 1536 + 32:
    /// a pack trained with another geometry is a named refusal, like `G2P.check`.
    pub fn check(store: *const Weights) Error!void {
        const e = try ops.weight(store, "e.weight");
        if (nrows(e) != 9 or dims(e)[1] != 32) return error.VocabularyMismatch;
        if (dims(try ops.weight(store, "net.1.weight"))[1] != 4 * 1536 + 32) return error.VocabularyMismatch;
        if (nrows(try ops.weight(store, "net.4.weight")) != 2) return error.VocabularyMismatch;
    }

    /// `(stack(xs) - mean) / sd` before the head (`num_reader.py:63-64`). `mean`/`sd` are the checkpoint's own
    /// tensors, broadcast over `[N, 6144]` whatever shape the pack stores them in.
    pub fn normalise(g: *Graph, states: Array, mean: Array, sd: Array) Error!Array {
        return g.div(try g.sub(states, mean), sd);
    }
};

// ── tests ──

const testing = std.testing;

fn joined(a: std.mem.Allocator, alts: []const Alt) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    for (alts, 0..) |alt, i| {
        if (i > 0) try buf.appendSlice(a, " | ");
        for (alt.tokens, 0..) |tok, j| {
            if (j > 0) try buf.append(a, ' ');
            try buf.appendSlice(a, PHONES[@intCast(tok)]);
        }
    }
    return buf.toOwnedSlice(a);
}

// BLUEMAGPIE_V2_HEADS_FIXTURE=<a directory made by tools/fixtures_heads.py>/heads.json
test "tts_bluemagpie_v2 heads: the letter-to-phone net matches torch and its n-best lists are the reference's" {
    const path = ops.fixturePath("HEADS") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try ops.touch(&w);
    try G2P.check(&w);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const x = try ops.array(&g, try fx.tensor("inputs", "encode_x"), .int32);
    const enc = try ops.readF32(&g, try G2P.encode(&g, &w, x, try padMask(&g, x)));
    defer a.free(enc);
    const want_enc = try fx.tensor("outputs", "encode");
    const d_enc = ops.maxAbs(enc, want_enc.data);
    std.debug.print("[heads] encode {d}: max|d| {e:.2} (peak {e:.2})\n", .{ want_enc.size(), d_enc, ops.peak(want_enc.data) });

    const y = try ops.array(&g, try fx.tensor("inputs", "decode_y"), .int32);
    const logits = try ops.readF32(&g, try G2P.forward(&g, &w, x, y));
    defer a.free(logits);
    const want_logits = try fx.tensor("outputs", "decode");
    const d_logits = ops.maxAbs(logits, want_logits.data);
    std.debug.print("[heads] forward {d}: max|d| {e:.2} (peak {e:.2})\n", .{ want_logits.size(), d_logits, ops.peak(want_logits.data) });

    // The search: one encode and one decode per step, against the phone strings and the scores it returned.
    // The fixture's scores are rounded to 3 decimals (`g2p.py:102`), so their max|d| against the f32 search is
    // the rounding and not float drift: 4.7e-4 was measured, and the bound is one half-thousandth plus a margin.
    const search: Search = .{
        .beam = @intCast(try fx.integer("inputs", "nbest_beam")),
        .k = @intCast(try fx.integer("inputs", "nbest_k")),
        .maxlen = @intCast(try fx.integer("inputs", "nbest_maxlen")),
    };
    for ([_][]const u8{ "tiktok", "elon", "uniqlo", "chatgpt", "zzyzx" }) |word| {
        const alts = try nbest(&g, &w, word, search);
        defer freeAlts(a, alts);
        const got = try joined(a, alts);
        defer a.free(got);
        var name_buf: [32]u8 = undefined;
        try testing.expectEqualStrings(try fx.text("outputs", std.fmt.bufPrint(&name_buf, "nbest:{s}", .{word}) catch unreachable), got);
        const want_scores = try fx.tensor("outputs", std.fmt.bufPrint(&name_buf, "scores:{s}", .{word}) catch unreachable);
        try testing.expectEqual(want_scores.size(), alts.len);
        var got_scores: [8]f32 = undefined;
        for (alts, 0..) |alt, i| got_scores[i] = alt.score;
        const d_scores = ops.maxAbs(got_scores[0..alts.len], want_scores.data);
        std.debug.print("[heads] nbest {s} {d}: max|score d| {e:.2} (peak {e:.2}) {s}\n", .{
            word, alts.len, d_scores, ops.peak(want_scores.data), got,
        });
        try testing.expect(d_scores < 6e-4);
    }

    // f32 on the device against torch's f32: encode was 1.7e-6 and forward 1.1e-6 here (peaks 3.9 and 1.9), so the
    // bound keeps about a hundredfold margin over a deep stack the device evaluates in a different order.
    try testing.expect(d_enc <= 2e-4);
    try testing.expect(d_logits <= 2e-4);
}

// BLUEMAGPIE_V2_HEADS_FIXTURE=<a directory made by tools/fixtures_heads.py>/heads.json
test "tts_bluemagpie_v2 heads: the number-reading head matches torch" {
    const path = ops.fixturePath("HEADS") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try ops.touch(&w);
    try NumberReader.check(&w);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const states = try ops.array(&g, try fx.tensor("inputs", "num_x"), .float32);
    const mean = try ops.array(&g, try fx.tensor("inputs", "num_mean"), .float32);
    const sd = try ops.array(&g, try fx.tensor("inputs", "num_sd"), .float32);
    const digits = try ops.array(&g, try fx.tensor("inputs", "num_n"), .int32);
    const logits = try ops.readF32(&g, try NumberReader.forward(&g, &w, try NumberReader.normalise(&g, states, mean, sd), digits));
    defer a.free(logits);
    const want = try fx.tensor("outputs", "num_logits");
    const d_num = ops.maxAbs(logits, want.data);
    std.debug.print("[heads] number {d}: max|d| {e:.2} (peak {e:.2})\n", .{ want.size(), d_num, ops.peak(want.data) });
    // 7.9e-7 was measured against a peak of 0.25: two linears and one SiLU, bounded as above.
    try testing.expect(d_num <= 2e-4);

    const ups = try a.alloc(bool, want.shape[0]);
    defer a.free(ups);
    digitByDigit(logits, ups);
    for (ups, 0..) |up, i| try testing.expectEqual(want.data[2 * i + 1] > want.data[2 * i], up);
}
