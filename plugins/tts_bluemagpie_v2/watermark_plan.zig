//! The watermark's pure arithmetic, no MLX: the message's 16 bits (`renderer-v5/watermark.py:19-20`) and the
//! zero padding a `StreamingConv1d`/`StreamingConvTranspose1d` applies (`libs/moshi/modules/conv.py:54-61,
//! 236-271,334-357`). `watermark.zig` runs the network on top of it; the tests here run under `zig build test`.

const std = @import("std");

/// The reference's message and its width (`watermark.py:14,19-20,35`).
pub const MODEL_ID: u16 = 0xB202;
pub const nbits: usize = 16;

/// The 16 bits of `message`, most significant first (`watermark.py:19-20`).
pub fn bits(message: u16) [nbits]u8 {
    var out: [nbits]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = @intCast((message >> @intCast(nbits - 1 - i)) & 1);
    return out;
}

/// What one side of a conv loses to padding, or keeps when the transpose trims.
pub const Pad = struct { left: c_int, right: c_int };

/// `padding_total = k - stride` split the reference's way: the right takes `total / 2` rounded down, the
/// left the odd sample (`conv.py:237-238,262-263,353-356`). `dilation` is 1 at this geometry.
pub fn split(k: c_int, stride: c_int) Pad {
    const total = k - stride;
    const right = @divTrunc(total, 2);
    return .{ .left = total - right, .right = right };
}

/// `StreamingConv1d`'s zero padding for an input of `len` samples: the split above plus the extra samples
/// `get_extra_padding_for_conv1d` adds on the right so the last stride window is full (`conv.py:54-61`).
/// The convolution then runs with its own padding off.
pub fn paddings(len: c_int, k: c_int, stride: c_int) Pad {
    const base = split(k, stride);
    // The reference's `n_frames = (len - k + total) / stride + 1` is `len / stride`: its extra padding
    // rounds the input up to a whole number of stride windows.
    const frames = ceilDiv(len, stride);
    return .{ .left = base.left, .right = base.right + frames * stride - len };
}

/// `StreamingConvTranspose1d`'s trim: the same split, samples dropped after upsampling (`conv.py:341-357`).
pub fn trim(k: c_int, stride: c_int) Pad {
    return split(k, stride);
}

/// `ceil(a / b)` for `b > 0`, the way the reference's float division then `math.ceil` rounds.
pub fn ceilDiv(a: c_int, b: c_int) c_int {
    return -@divFloor(-a, b);
}

// ── tests ──

const testing = std.testing;

test "tts_bluemagpie_v2 watermark: the message's 16 bits are most significant first" {
    // The fixture's two messages, from tools/fixtures_watermark.py.
    try testing.expectEqualSlices(u8, &.{ 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0 }, &bits(0xB202));
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0 }, &bits(0x1234));
    var m: u32 = 0;
    while (m <= 0xFFFF) : (m += 1) {
        var back: u32 = 0;
        for (bits(@intCast(m)), 0..) |b, i| back |= @as(u32, b) << @intCast(nbits - 1 - i);
        try testing.expectEqual(m, back);
    }
}

test "tts_bluemagpie_v2 watermark: the strided padding rebuilds the input length the reference needs" {
    // The reference's encode/decode route: four strided convs down (ratios 2, 4, 5, 8; kernels twice the
    // stride), one conv of k=7 at each end, then four transposed convs back (`seanet.py:192-225,426-445`).
    // `AudioSealWM.get_watermark` only trims the decoder's output to the input (`models.py:340`), so every
    // length must come back at least as long as it went in.
    const down = [_]struct { k: c_int, stride: c_int }{
        .{ .k = 7, .stride = 1 },
        .{ .k = 4, .stride = 2 },
        .{ .k = 8, .stride = 4 },
        .{ .k = 10, .stride = 5 },
        .{ .k = 16, .stride = 8 },
    };
    const up = [_]struct { k: c_int, stride: c_int }{
        .{ .k = 16, .stride = 8 },
        .{ .k = 10, .stride = 5 },
        .{ .k = 8, .stride = 4 },
        .{ .k = 4, .stride = 2 },
        .{ .k = 7, .stride = 1 },
    };
    for ([_]c_int{ 8000, 8001, 1, 320 }) |samples| {
        var frames = samples;
        for (down) |c| {
            const pad = paddings(frames, c.k, c.stride);
            frames = @divTrunc(frames + pad.left + pad.right - c.k, c.stride) + 1;
        }
        try testing.expectEqual(ceilDiv(samples, 320), frames); // one frame per 320 samples, rounded up
        var back = frames;
        for (up) |c| {
            const t = trim(c.k, c.stride);
            back = (back - 1) * c.stride + c.k - (t.left + t.right);
        }
        try testing.expect(back >= samples);
        if (@mod(samples, 320) == 0) try testing.expectEqual(samples, back);
    }
}
