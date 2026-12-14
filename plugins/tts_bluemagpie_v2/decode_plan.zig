//! The decoder's deterministic tables, MLX-free: the periodic Hann window and the overlap-add envelope the inverse
//! STFT divides by.  Both are rebuilt from the reference, not read from the pack, because torch registers the
//! window with `persistent=False` (`decoder/model.py:53`).  This file imports no MLX, so `zig build test` can run
//! its tests with the plugin's MLX-free root; `decode.zig` calls it and is device-only.

const std = @import("std");

pub const Error = error{ OutOfMemory, BadLayout };

/// `torch.hann_window(n, periodic=True)` (`decoder/model.py:53`): `0.5 - 0.5 cos(2 pi i / n)`, which torch
/// computes in float64 and stores as float32.
pub fn hannWindow(a: std.mem.Allocator, n: usize) Error![]f32 {
    const out = try a.alloc(f32, n);
    const width: f64 = @floatFromInt(n);
    for (out, 0..) |*v, i| {
        v.* = @floatCast(0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / width));
    }
    return out;
}

/// `F.fold(window.square() repeated over every frame)` (`decoder/model.py:58-60`): sample `s` collects `w[t]^2`
/// from each frame `j` whose `[hop*j, hop*j + n_fft)` window covers it.
pub fn envelope(a: std.mem.Allocator, w: []const f32, hop: usize, frames: usize) Error![]f32 {
    if (frames == 0) return error.BadLayout;
    const n_fft = w.len;
    const out = try a.alloc(f32, (frames - 1) * hop + n_fft);
    @memset(out, 0);
    for (0..frames) |j| {
        for (w, 0..) |v, t| out[j * hop + t] += v * v;
    }
    return out;
}

const testing = std.testing;

test "tts_bluemagpie_v2 decode_plan: the periodic Hann and its overlap-add envelope" {
    const a = testing.allocator;
    const w = try hannWindow(a, 640);
    defer a.free(w);
    try testing.expectEqual(@as(f32, 0), w[0]);
    try testing.expectApproxEqAbs(@as(f32, 1.0), w[320], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.5 - 0.5 * @cos(2.0 * std.math.pi / 640.0)), w[1], 1e-7);
    const env = try envelope(a, w, 160, 5);
    defer a.free(env);
    try testing.expectEqual(@as(usize, 4 * 160 + 640), env.len);
    // Where four frames overlap the squared window sums to 1.5 exactly: sin^4(x) = (3 - 4 cos 2x + cos 4x)/8, and
    // both cosine sums vanish over the three pi/4 shifts.
    for (480..800) |s| try testing.expectApproxEqAbs(@as(f32, 1.5), env[s], 1e-5);
    // The edges are covered by fewer frames; the last sample by the 640th window tap alone.
    try testing.expect(env[0] < 1e-6 and env[env.len - 1] < 1e-6);
    try testing.expectError(error.BadLayout, envelope(a, w, 160, 0));
}
