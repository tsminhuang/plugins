//! The voice prior and the speaker front end's Kaldi fbank.
//!
//! `VoicePrior` (`OpenFormosa/BlueMagpie-TTS-v2`, `renderer-v5/voice_prior.py:37-78`) samples a CAM++ speaker
//! embedding for a request without reference audio: flow matching in the 192-d unit-vector space, conditioned on a
//! 2x1536 style vector (or on the learned `null` vector), Euler 32 steps with classifier-free guidance 2.0
//! (`engine.py:103,275-283`). The module is the MLP stack only; the noise the sampler starts from is an input, and
//! the caller applies the reference's temperature 0.6 to it (`voice_prior.py:65`).
//!
//! `Fbank` is the feature front end of the CAM++ encoder (`renderer-v2/spk.py:15-30`, called at `engine.py:444-448`):
//! torchaudio's Kaldi `fbank` with 80 bins and dither 0 at 16 kHz (`spk.py:27`), then the per-utterance column-mean
//! subtraction (`spk.py:28`). The recipe — dc-offset removal, pre-emphasis with the first sample replicated, the
//! Povey window, a 512-point rFFT of the 400-sample frame, the power spectrum against the mel bank, the float32
//! epsilon floor and the log — is torchaudio 2.11's `compliance/kaldi.py` at its defaults, which is what the call
//! site passes implicitly: `high_freq=0` (offset from Nyquist, so 8000 Hz, not the brief's -400), `low_freq=20`,
//! `use_power=True`, `energy_floor` unread because `use_energy=False`.
//!
//! Both are f32; weights are the checkpoint's own `ema` keys, unrenamed. The mel bank table is rebuilt, not stored
//! (torchaudio computes it in code, `kaldi.get_mel_banks`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const plan = @import("voice_plan.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Weights = ops.Weights;
const shapeOf = kit.mlx_ops.shape;

pub const Error = ops.Error || error{ BadShape, UnsupportedGeometry };

/// `nn.LayerNorm`'s default epsilon.
const ln_eps: f32 = 1e-5;

/// The prior's embedding width (`voice_prior.py:38,41`: `nn.Linear(192, width)`).
const embedding: u32 = 192;

// ── the voice prior ──

pub const VoicePrior = struct {
    w: *const Weights,
    width: u32,
    depth: u32,

    /// `depth` blocks of `width` (`voice_prior.py:39-45`); the checkpoint's `config` gives both.
    pub fn init(w: *const Weights, width: u32, depth: u32) Error!VoicePrior {
        if (width == 0 or depth == 0) return error.UnsupportedGeometry;
        const inp = try ops.weight(w, "inp.weight");
        const sh = mlx.mlx_array_shape(inp);
        if (mlx.mlx_array_ndim(inp) != 2 or sh[0] != @as(c_int, @intCast(width)) or sh[1] != @as(c_int, @intCast(embedding)))
            return error.UnsupportedGeometry;
        return .{ .w = w, .width = width, .depth = depth };
    }

    /// `VoicePrior.forward` (`voice_prior.py:46-53`): `x [B,192]`, `t [B]`, the style read `[B,2,1536]`, or null for
    /// the unconditioned branch (`has` false at every row; both call sites are uniform, `voice_prior.py:66`).
    pub fn forward(self: *const VoicePrior, g: *Graph, x: Array, t: Array, style: ?Array) Error!Array {
        const w = self.w;
        const width: c_int = @intCast(self.width);

        // The time embedding is the same 32 Fourier features the renderer uses with theta 1000 (`voice_prior.py:47`).
        var cond = try dense(g, w, "time.0", try ops.fourier(g, t, 32, 1000.0, 1000.0));
        cond = try g.silu(cond);
        cond = try dense(g, w, "time.2", cond);

        if (style) |s| {
            // The style is `[B,2,1536]` (mean of the system-block states, last system token); the reference flattens
            // it per row and casts to f32 before the LayerNorm (`voice_prior.py:49`).
            const b = shapeOf(x)[0];
            var e = try layerNorm(g, w, "style.0", try g.reshape(try g.astype(s, .float32), &.{ b, 2 * 1536 }));
            e = try g.silu(try dense(g, w, "style.1", e));
            cond = try g.add(cond, try dense(g, w, "style.3", e));
        } else {
            cond = try g.add(cond, try ops.weight(w, "null"));
        }

        var h = try dense(g, w, "inp", x);
        var nb: [64]u8 = undefined;
        var nc: [64]u8 = undefined;
        var na: [64]u8 = undefined;
        var nbb: [64]u8 = undefined;
        for (0..self.depth) |i| {
            const d: u32 = @intCast(i);
            // h + b(silu(a(norm(h) * (1 + scale) + shift)))  (`voice_prior.py:29-35`)
            const normed = try layerNorm(g, w, try blockName(&nb, d, "norm"), h);
            const cg = try dense(g, w, try blockName(&nc, d, "c"), cond);
            const scale = try g.addScalar(try g.sliceAxis(cg, 1, 0, width), 1.0);
            const shift = try g.sliceAxis(cg, 1, width, 2 * width);
            const scaled = try g.add(try g.mul(normed, scale), shift);
            const act = try dense(g, w, try blockName(&na, d, "a"), scaled);
            const y = try dense(g, w, try blockName(&nbb, d, "b"), try g.silu(act));
            h = try g.add(h, y);
        }
        return dense(g, w, "out.1", try layerNorm(g, w, "out.0", h));
    }

    /// `VoicePrior.sample` (`voice_prior.py:60-73`) from an injected `noise [B,192]`: Euler `steps` times with
    /// guidance, then L2-normalised. The reference draws the noise at temperature < 1 from narrower gaussian, so the
    /// caller scales it; guidance 2.0 and 32 steps are the engine's (`engine.py:103,276-283`).
    pub fn sample(self: *const VoicePrior, g: *Graph, noise: Array, style: ?Array, guidance: f32, steps: u32) Error!Array {
        const b = shapeOf(noise)[0];
        // `style.expand(n, -1, -1)` (`voice_prior.py:66`): one style over a batch of noise.
        const st: ?Array = if (style) |s|
            if (shapeOf(s)[0] == 1 and b > 1) try g.broadcast(s, &.{ b, 2, 1536 }) else s
        else
            null;
        var x = noise;
        var k: u32 = 0;
        while (k < steps) : (k += 1) {
            const frac = @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(steps));
            const tv = try g.full(&.{b}, try g.scalar(frac, .float32), .float32);
            var v = try self.forward(g, x, tv, st);
            // Classifier-free guidance: the null pass, then u + guidance * (v - u) (`voice_prior.py:68-69`).
            if (guidance != 1.0 and st != null) {
                const u = try self.forward(g, x, tv, null);
                v = try g.add(u, try g.mulScalar(try g.sub(v, u), guidance));
            }
            x = try g.add(x, try g.mulScalar(v, 1.0 / @as(f32, @floatFromInt(steps))));
        }
        // L2 over the embedding, `torch.nn.functional.normalize(x, dim=-1)` (`voice_prior.py:73`).
        const norm = try g.sqrt(try g.sum(try g.square(x), -1, true));
        return g.div(x, try g.maximum(norm, try g.scalar(1e-12, .float32)));
    }
};

fn dense(g: *Graph, w: *const Weights, name: []const u8, x: Array) Error!Array {
    var wb: [96]u8 = undefined;
    var bb: [96]u8 = undefined;
    const wn = std.fmt.bufPrint(&wb, "{s}.weight", .{name}) catch return error.MissingTensor;
    const bn = std.fmt.bufPrint(&bb, "{s}.bias", .{name}) catch return error.MissingTensor;
    return g.linear(x, try ops.weight(w, wn), try ops.weight(w, bn));
}

fn layerNorm(g: *Graph, w: *const Weights, name: []const u8, x: Array) Error!Array {
    var wb: [96]u8 = undefined;
    var bb: [96]u8 = undefined;
    const wn = std.fmt.bufPrint(&wb, "{s}.weight", .{name}) catch return error.MissingTensor;
    const bn = std.fmt.bufPrint(&bb, "{s}.bias", .{name}) catch return error.MissingTensor;
    return g.layerNorm(x, try ops.weight(w, wn), try ops.weight(w, bn), ln_eps);
}

fn blockName(buf: []u8, d: u32, part: []const u8) Error![]const u8 {
    return std.fmt.bufPrint(buf, "blocks.{d}.{s}", .{ d, part }) catch error.MissingTensor;
}

// ── the speaker front end's fbank ──

pub const Fbank = struct {
    bins: u32,

    /// 80 bins at the call site (`spk.py:27`); the frame, hop and FFT geometry live in `voice_plan.zig`.
    pub fn init(bins: u32) Error!Fbank {
        if (bins < 4 or bins > 512) return error.UnsupportedGeometry;
        return .{ .bins = bins };
    }

    /// The Kaldi log mel bank of a 16 kHz mono f32 `wav [N]`, after the per-utterance mean subtraction
    /// (`spk.py:27-28`); `[T, bins]`, `T = 1 + (N - frame) / hop` (snip_edges).
    pub fn forward(self: *const Fbank, g: *Graph, wav: Array) Error!Array {
        if (mlx.mlx_array_ndim(wav) != 1) return error.BadShape;
        const n = shapeOf(wav)[0];
        if (n < @as(c_int, @intCast(plan.frame))) return error.BadShape;
        const frames = 1 + @divTrunc(n - @as(c_int, @intCast(plan.frame)), @as(c_int, @intCast(plan.hop)));
        const x = try g.astype(wav, .float32);

        // The overlapping frames are a stride view, not a copy (`kaldi.py` `_get_strided`, snip_edges).
        const shape = [2]c_int{ frames, plan.frame };
        const strides = [2]i64{ plan.hop, 1 };
        var f = try g.call(mlx.mlx_as_strided, .{ x, &shape, @as(usize, 2), &strides, @as(usize, 2), @as(usize, 0) });

        // `_get_window` in order: dc offset, pre-emphasis with the first sample replicated, the Povey window.
        f = try g.sub(f, try g.mean(f, 1, true));
        const first = try g.sliceAxis(f, 1, 0, 1);
        const body = try g.sliceAxis(f, 1, 0, @intCast(plan.frame - 1));
        const prev = try g.concat(&.{ first, body }, 1);
        f = try g.sub(f, try g.mulScalar(prev, 0.97));

        const win = try plan.window(g.a, plan.frame);
        defer g.a.free(win);
        f = try g.mul(f, try g.fromSlice(f32, win, &.{@intCast(plan.frame)}));

        // Zero-pad to the FFT length, then |rFFT|^2 (`use_power=True`).
        f = try g.padAxis(f, 1, 0, @intCast(plan.fft_len - plan.frame));
        const spec = try g.call(mlx.mlx_fft_rfft, .{ f, @as(c_int, plan.fft_len), @as(c_int, -1), mlx.MLX_FFT_NORM_BACKWARD });
        const power = try g.square(try g.abs(spec));

        const banks = try plan.melBanks(g.a, self.bins);
        defer g.a.free(banks);
        const mel = try g.matmul(power, try g.fromSlice(f32, banks, &.{ @intCast(plan.fft_bins + 1), @intCast(self.bins) }));

        // torchaudio floors at the dtype's epsilon before the log (1.1920929e-07 for f32, `kaldi.py` `fbank`).
        const floored = try g.maximum(mel, try g.scalar(1.1920928955078125e-7, .float32));
        const logged = try g.log(floored);
        return g.sub(logged, try g.mean(logged, 0, true));
    }
};

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 voice: the prior matches torch and the fbank matches torchaudio" {
    const path = ops.fixturePath("VOICE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();

    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try ops.touch(&w);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();

    const width: u32 = @intCast(try fx.integer("geometry", "width"));
    const depth: u32 = @intCast(try fx.integer("geometry", "depth"));
    const prior = try VoicePrior.init(&w, width, depth);

    const x = try ops.array(&g, try fx.tensor("inputs", "x"), .float32);
    const t = try ops.array(&g, try fx.tensor("inputs", "t"), .float32);
    const style = try ops.array(&g, try fx.tensor("inputs", "style"), .float32);

    // f32 on the device against torch's CPU: the 1024-wide dot products drift by ~1e-6 of the peak (seen 1.8e-6
    // and 2.1e-6 over 960 values); the 32-step Euler loop damps that, its normalised result lands within 5e-8, and
    // the fbank's rFFT against Accelerate's stays under 1.5e-4 on features of up to 13.2.
    const cases = [_]struct { name: []const u8, style: ?Array, key: []const u8, bound: f32 }{
        .{ .name = "velocity", .style = style, .key = "velocity", .bound = 2e-5 },
        .{ .name = "velocity_null", .style = null, .key = "velocity_null", .bound = 2e-5 },
    };
    for (cases) |case| {
        const got = try ops.readF32(&g, try prior.forward(&g, x, t, case.style));
        defer a.free(got);
        const want = try fx.tensor("outputs", case.key);
        try report(case.name, got, want.data, case.bound);
    }

    const noise = try ops.array(&g, try fx.tensor("inputs", "noise"), .float32);
    const sample_style = try ops.array(&g, try fx.tensor("inputs", "sample_style"), .float32);
    const guidance = try fx.number("inputs", "guidance");
    const steps: u32 = @intCast(try fx.integer("inputs", "steps"));
    const got_styled = try ops.readF32(&g, try prior.sample(&g, noise, sample_style, guidance, steps));
    defer a.free(got_styled);
    try report("sample_style", got_styled, (try fx.tensor("outputs", "sample_style")).data, 1e-6);
    const got_null = try ops.readF32(&g, try prior.sample(&g, noise, null, guidance, steps));
    defer a.free(got_null);
    try report("sample_null", got_null, (try fx.tensor("outputs", "sample_null")).data, 1e-6);

    const fbank = try Fbank.init(80);
    for ([_][2][]const u8{ .{ "fbank_wav_a", "fbank_a" }, .{ "fbank_wav_b", "fbank_b" } }) |key| {
        const wav = try ops.array(&g, try fx.tensor("inputs", key[0]), .float32);
        const got = try ops.readF32(&g, try fbank.forward(&g, wav));
        defer a.free(got);
        try report(key[1], got, (try fx.tensor("outputs", key[1])).data, 4e-4);
    }
}

fn report(name: []const u8, got: []const f32, want: []const f32, bound: f32) !void {
    try testing.expectEqual(want.len, got.len);
    const d = ops.maxAbs(got, want);
    std.debug.print("[voice] {s} {d}: max|d| {e:.3} (peak {d:.4})\n", .{ name, got.len, d, ops.peak(want) });
    try testing.expect(d <= bound);
}
