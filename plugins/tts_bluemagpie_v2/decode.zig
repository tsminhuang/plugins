//! The waveform decoder: a 50 Hz x 32 latent becomes 16 kHz mono audio through a causal ConvNeXt trunk and an
//! inverse-STFT head, 320 samples per latent frame (`decoder/model.py:68-96`).  The latent is standardised by the
//! checkpoint's own `latent_mean`/`latent_std` buffers, a causal `Conv1d(32 -> dim, k=7)` stems it, four
//! `ConvNeXtBlock`s run at 50 Hz, a `ConvTranspose1d(dim, dim, 2, stride 2)` doubles the frame rate, twelve more
//! blocks run at 100 Hz, and a `LayerNorm` + `Linear(dim, 2*321)` head emits 321 log-magnitudes and 321 phases.
//! `torch.polar(exp(clamp(logmag, 8)), phase)` makes the spectrum, and `CausalISTFT` turns one frame per 100 Hz
//! step into 160 samples: `irfft(n=640)`, a periodic Hann multiply, a `F.fold` overlap-add with stride 160 divided
//! by the folded window envelope (clamped at 1e-5), then the first `n_fft - hop = 480` samples dropped because
//! 'centered-past' frame j covers `[hop*j - (n_fft-hop), hop*j + hop)` (`decoder/model.py:44-65`).
//!
//! Every convolution is causal by left padding only (`decoder/model.py:15-27`); the ConvNeXt block is depthwise
//! causal conv, LayerNorm(eps 1e-6), GELU, two pointwise linears, a layer-scale gamma initialised at 1e-2, and a
//! residual (`decoder/model.py:29-41`).  `Engine.decode` appends three copies of the last latent frame and cuts the
//! waveform back to `T * 320` samples, because the inverse STFT has no later window to overlap with at the very end
//! and without the padding the last 10-20 ms came out about 17 dB too loud (`renderer-v5/engine.py:437-442`).
//!
//! Weights keep the reference's own state-dict names under the decoder's prefix in `SemVAE` (`decoder.*`), e.g.
//! `decoder.blocks50.0.gamma` (`renderer-v4/semvae.py:56-70`); the Hann window and the overlap-add envelope are
//! rebuilt here, not read from the pack (the reference registers the window with `persistent=False`,
//! `decoder/model.py:53`).  Layout is `[B, T, C]` (`nn.Conv1d`'s `[B, C, T]` transposed), dtypes as shipped: f32.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const plan = @import("decode_plan.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Weights = ops.Weights;

pub const Error = ops.Error || error{BadLayout};

/// The geometry the checkpoint's `args` carries (`decoder/codec_io.py:20`, `renderer-v4/semvae.py:57`); the
/// decoder class's own defaults are the 128-d 768/2304/4+8 variant, which this release does not use.
pub const Geometry = struct {
    latent_dim: usize = 32,
    dim: usize = 1024,
    inter: usize = 3072,
    n50: usize = 4,
    n100: usize = 12,
    n_fft: usize = 640,
    hop: usize = 160,
    /// `window='centered-past'`: drop `n_fft - hop` leading samples; `'strict'` keeps 0 lookahead
    /// (`decoder/model.py:47-48,63-65`).  Read from the checkpoint's `args.window` at load time.
    centered_past: bool = true,

    /// 2 x hop samples per latent frame: 50 latent frames = 16 kHz (`decoder/model.py:82`).
    pub fn samplesPerLatent(self: Geometry) usize {
        return 2 * self.hop;
    }
};

/// The release geometry (`renderer-v4/semvae.py:57`: latent_dim 32, dim 1024, inter 3072, n50 4, n100 12).
pub const release = Geometry{};

const prefix = "decoder.";

fn shape(x: Array) []const c_int {
    return mlx.getShape(x);
}

// ── weights ──

fn weight(g: *Graph, w: *const Weights, parts: []const []const u8) Error!Array {
    var total: usize = 0;
    for (parts) |p| total += p.len;
    const name = try g.a.alloc(u8, total);
    defer g.a.free(name);
    var at: usize = 0;
    for (parts) |p| {
        @memcpy(name[at..][0..p.len], p);
        at += p.len;
    }
    return ops.weight(w, name);
}

/// `decoder.<group>.<i><suffix>`, the reference's own key (`decoder.blocks100.11.pw2.weight`).
fn blockWeight(g: *Graph, w: *const Weights, group: []const u8, i: usize, suffix: []const u8) Error!Array {
    var buf: [16]u8 = undefined;
    const idx = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable;
    return weight(g, w, &.{ prefix, group, ".", idx, suffix });
}

// ── layers ──

/// `CausalConv1d` (`decoder/model.py:15-23`): `nn.Conv1d` with `k - 1` zeros on the left.  `w` is torch's
/// `[C_out, C_in/groups, K]`; MLX's channel-last conv wants `[C_out, K, C_in/groups]`.
fn causalConv(g: *Graph, x: Array, w: Array, b: Array, dilation: c_int) Error!Array {
    var c = g.scope();
    defer c.deinit();
    const k = shape(w)[2];
    const padded = try c.padAxis(x, 1, dilation * (k - 1), 0);
    return g.keep(try c.add(try c.conv1d(padded, try c.transpose(w, &.{ 0, 2, 1 }), 1, 0, dilation, 1), b));
}

/// `ConvNeXtBlock.forward` (`decoder/model.py:39-41`) over `[B, T, C]`.  The block's own intermediates (three
/// `[B, T, inter]` tensors at 3072 wide) live in a child graph and are freed on return; only the residual sum is
/// kept, so a 30 s decode holds one block's working set at a time rather than all sixteen.
fn convNextBlock(g: *Graph, w: *const Weights, group: []const u8, i: usize, x: Array) Error!Array {
    var c = g.scope();
    defer c.deinit();
    // `CausalConv1d(dim, dim, 7, groups=dim)` (`decoder/model.py:31`).
    const y = try ops.causalDwConv(&c, x, try blockWeight(g, w, group, i, ".dw.weight"), try blockWeight(g, w, group, i, ".dw.bias"), 1);
    const n = try c.layerNorm(y, try blockWeight(g, w, group, i, ".norm.weight"), try blockWeight(g, w, group, i, ".norm.bias"), 1e-6);
    const h1 = try c.linear(n, try blockWeight(g, w, group, i, ".pw1.weight"), try blockWeight(g, w, group, i, ".pw1.bias"));
    const h2 = try c.linear(try ops.gelu(&c, h1), try blockWeight(g, w, group, i, ".pw2.weight"), try blockWeight(g, w, group, i, ".pw2.bias"));
    return g.keep(try c.add(x, try c.mul(h2, try blockWeight(g, w, group, i, ".gamma"))));
}

// ── the decoder ──

pub const CausalVocosDecoder = struct {
    /// The trunk and the head up to the split of `decoder/model.py:92`: `[B, T, latent]` -> `[B, 2T, 2*321]`,
    /// the first 321 entries of each frame a log-magnitude clamped at 8, the rest a phase.
    pub fn head(g: *Graph, w: *const Weights, z: Array, geo: Geometry) Error!Array {
        const zsh = shape(z);
        if (zsh.len != 3 or zsh[2] != @as(c_int, @intCast(geo.latent_dim))) return error.BadLayout;
        var c = g.scope();
        defer c.deinit();
        // `(z - latent_mean) / latent_std` over the channel axis (`decoder/model.py:86`).
        var x = try c.div(try c.sub(z, try weight(&c, w, &.{prefix ++ "latent_mean"})), try weight(&c, w, &.{prefix ++ "latent_std"}));
        x = try causalConv(&c, x, try weight(&c, w, &.{prefix ++ "stem.weight"}), try weight(&c, w, &.{prefix ++ "stem.bias"}), 1);
        for (0..geo.n50) |i| {
            const next = try convNextBlock(&c, w, "blocks50", i, x);
            // MLX is lazy: without a boundary here every block's intermediates live until the chunk is evaluated.
            try mlx.check(mlx.mlx_array_eval(next));
            c.drop(x);
            x = next;
        }
        // `nn.ConvTranspose1d(dim, dim, 2, stride=2)`: torch `[in, out, K]` -> MLX `[out, K, in]`
        // (`decoder/model.py:76`).
        const up = try c.convTranspose1d(x, try c.transpose(try weight(&c, w, &.{prefix ++ "up.weight"}), &.{ 1, 2, 0 }), 2, 0, 1, 0, 1);
        x = try c.add(up, try weight(&c, w, &.{prefix ++ "up.bias"}));
        try mlx.check(mlx.mlx_array_eval(x));
        for (0..geo.n100) |i| {
            const next = try convNextBlock(&c, w, "blocks100", i, x);
            try mlx.check(mlx.mlx_array_eval(next));
            c.drop(x);
            x = next;
        }
        x = try c.layerNorm(x, try weight(&c, w, &.{prefix ++ "norm.weight"}), try weight(&c, w, &.{prefix ++ "norm.bias"}), 1e-6);
        return g.keep(try c.linear(x, try weight(&c, w, &.{prefix ++ "head.weight"}), try weight(&c, w, &.{prefix ++ "head.bias"})));
    }

    /// `CausalVocosDecoder.forward` (`decoder/model.py:86-96`): `[B, T, latent]` -> `[B, 320*T]` samples, the
    /// 100 Hz frame count `Fr = 2T` at 160 samples each.
    pub fn forward(g: *Graph, w: *const Weights, z: Array, geo: Geometry) Error!Array {
        var c = g.scope();
        defer c.deinit();
        const x = try head(&c, w, z, geo);
        const bins = geo.n_fft / 2 + 1;
        const logmag = try c.sliceAxis(x, 2, 0, @intCast(bins));
        const phase = try c.sliceAxis(x, 2, @intCast(bins), @intCast(2 * bins));
        const mag = try c.exp(try c.minimum(logmag, try c.scalarLike(logmag, 8.0)));
        // `torch.polar(mag, phase)` = `mag*cos + i*mag*sin`; mlx-c has no polar, so the spectrum is assembled as
        // `re + im * (0 + 1i)` with a complex scalar, which promotes float32 to complex64.
        const re = try c.mul(mag, try c.cos(phase));
        const im = try c.mul(mag, try c.sin(phase));
        const i = try c.adopt(mlx.mlx_array_new_complex(0.0, 1.0));
        const spec = try c.add(re, try c.call(mlx.mlx_multiply, .{ im, i }));
        return g.keep(try istft(&c, try c.transpose(spec, &.{ 0, 2, 1 }), geo));
    }

    /// `Engine.decode` (`renderer-v5/engine.py:437-442`): append three copies of the last latent frame, decode, and
    /// keep the first `T * 320` samples (the padding only gives the final windows something to overlap with).
    pub fn decode(g: *Graph, w: *const Weights, z: Array, geo: Geometry) Error!Array {
        const t = shape(z)[1];
        if (t < 1) return error.BadLayout;
        var c = g.scope();
        defer c.deinit();
        const last = try c.sliceAxis(z, 1, t - 1, t);
        const padded = try c.concat(&.{ z, last, last, last }, 1);
        const y = try forward(&c, w, padded, geo);
        return g.keep(try c.sliceAxis(y, 1, 0, @intCast(@as(usize, @intCast(t)) * geo.samplesPerLatent())));
    }
};

/// `CausalISTFT.forward` (`decoder/model.py:51-65`): `[B, n_fft/2+1, Fr]` complex -> `[B, Fr*hop]`.
fn istft(g: *Graph, spec: Array, geo: Geometry) Error!Array {
    var c = g.scope();
    defer c.deinit();
    const sh = shape(spec);
    if (sh.len != 3 or sh[1] != @as(c_int, @intCast(geo.n_fft / 2 + 1))) return error.BadLayout;
    if (geo.n_fft % geo.hop != 0) return error.BadLayout;
    const b = sh[0];
    const fr: usize = @intCast(sh[2]);
    const n_fft: usize = geo.n_fft;
    const hop = geo.hop;
    const blocks = n_fft / hop;

    const frames = try c.call(mlx.mlx_fft_irfft, .{ spec, @as(c_int, @intCast(n_fft)), @as(c_int, 1), mlx.MLX_FFT_NORM_BACKWARD });
    const w = try plan.hannWindow(c.a, n_fft);
    defer c.a.free(w);
    const windowed = try c.mul(frames, try c.fromSlice(f32, w, &.{ 1, @intCast(n_fft), 1 }));

    // fold with kernel n_fft and stride hop = `blocks` folds of kernel hop: frame j's slice t lands at hop*(j + k)
    // for t = hop*k + s, so the k-th fold is the frames flattened frame-major and shifted by hop*k.
    var acc: ?Array = null;
    const view = try c.reshape(windowed, &.{ b, @intCast(blocks), @intCast(hop), @intCast(fr) });
    for (0..blocks) |k| {
        const lo: c_int = @intCast(k);
        const sub = try c.reshape(try c.sliceAxis(view, 1, lo, lo + 1), &.{ b, @intCast(hop), @intCast(fr) });
        const flat = try c.reshape(try c.transpose(sub, &.{ 0, 2, 1 }), &.{ b, @intCast(fr * hop) });
        const placed = try c.padAxis(flat, 1, lo * @as(c_int, @intCast(hop)), (@as(c_int, @intCast(n_fft - hop))) - lo * @as(c_int, @intCast(hop)));
        acc = if (acc) |a| try c.add(a, placed) else placed;
    }

    const env = try plan.envelope(c.a, w, hop, fr);
    defer c.a.free(env);
    const envc = try c.maximum(try c.fromSlice(f32, env, &.{ 1, @intCast(env.len) }), try c.scalar(1e-5, .float32));
    const y = try c.div(acc.?, envc);
    const start: c_int = if (geo.centered_past) @intCast(n_fft - hop) else 0;
    return g.keep(try c.sliceAxis(y, 1, start, start + @as(c_int, @intCast(fr * hop))));
}

// ── tests ──

const testing = std.testing;

/// One live case: compare against the fixture's waveform and print the measured `max|d|` and its peak.
fn checkWave(g: *Graph, fx: *ops.Fixture, label: []const u8, got: Array, want_name: []const u8, rel: f32) !void {
    const a = testing.allocator;
    const host = try ops.readF32(g, got);
    defer a.free(host);
    const want = try fx.tensor("outputs", want_name);
    const d = ops.maxAbs(host, want.data);
    const peak = ops.peak(want.data);
    std.debug.print("\n[decode] {s} {d}: max|d| {e:.3} (peak {e:.3})", .{ label, host.len, d, peak });
    try testing.expectEqual(want.size(), host.len);
    try testing.expect(d <= rel * (1.0 + peak));
}

// BLUEMAGPIE_V2_DECODE_FIXTURE=<a directory made by tools/fixtures_decode.py>/decode.json
test "tts_bluemagpie_v2 decode: the waveform decoder matches torch" {
    const path = ops.fixturePath("DECODE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    // Against torch f32 at the release geometry (103.9 M parameters, random weights) the device saw max|d|
    // 1.8e-7 and 2.0e-7 on the two padded decoder calls (peak 0.114), 2.4e-6 on the head output (peak 2.32,
    // relative 1.0e-6 over 16 ConvNeXt blocks), and 7.1e-5 / 7.7e-5 on the unpadded calls whose last 480
    // samples divide a near-zero frame by the envelope clamped at 1e-5 (peaks 12.6 and 20.5, relative 5.6e-6).
    // 2e-5 relative to the peak is the bound, about 4x the worst ratio measured.
    const rel: f32 = 2e-5;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const geo = Geometry{
        .latent_dim = @intCast(try fx.integer("geometry", "latent_dim")),
        .dim = @intCast(try fx.integer("geometry", "dim")),
        .inter = @intCast(try fx.integer("geometry", "inter")),
        .n50 = @intCast(try fx.integer("geometry", "n50")),
        .n100 = @intCast(try fx.integer("geometry", "n100")),
        .centered_past = (try fx.integer("geometry", "centered_past")) != 0,
    };
    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try ops.touch(&w);

    // `Engine.decode`'s path: three copies of the last frame appended, cut back to T*320 (`engine.py:437-442`).
    const Case = struct { latent: []const u8, want: []const u8 };
    for ([_]Case{ .{ .latent = "latent9", .want = "wave9" }, .{ .latent = "latent10", .want = "wave10" } }) |case| {
        const z = try ops.array(&g, try fx.tensor("inputs", case.latent), .float32);
        try checkWave(&g, &fx, case.latent, try CausalVocosDecoder.decode(&g, &w, z, geo), case.want, rel);
    }

    // The decoder proper, no tail: same length as wave9 but the final 960 samples unpadded.
    const z9 = try ops.array(&g, try fx.tensor("inputs", "latent9"), .float32);
    try checkWave(&g, &fx, "wave9_raw", try CausalVocosDecoder.forward(&g, &w, z9, geo), "wave9_raw", rel);
    // The trunk and head before the split: pins the normalisation, stem, both block groups and the head.
    try checkWave(&g, &fx, "head9", try CausalVocosDecoder.head(&g, &w, z9, geo), "head9", rel);

    // 'strict' keeps the same fold and drops nothing (`decoder/model.py:63-65`).
    const z10 = try ops.array(&g, try fx.tensor("inputs", "latent10"), .float32);
    var strict = geo;
    strict.centered_past = false;
    try checkWave(&g, &fx, "wave10_strict", try CausalVocosDecoder.forward(&g, &w, z10, strict), "wave10_strict", rel);
    std.debug.print("\n", .{});
}
