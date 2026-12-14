//! The two tables of the speaker front end's Kaldi fbank (`renderer-v2/spk.py:27`, torchaudio 2.11
//! `compliance/kaldi.py` at its defaults): the Povey window and the mel filterbank. Pure Zig, no MLX: the module
//! file rebuilds nothing itself and its test runs without a device.
//!
//! `melBanks` is `get_mel_banks(bins, 512, 16000, 20, 0, 100, -500, 1.0)`: `high_freq=0` means Nyquist (8000 Hz),
//! the mel scale is `1127 * ln(1 + f / 700)`, the bank has `fft_len/2` rows at its own bin width and fbank pads one
//! zero row for the Nyquist bin (`fbank`: `F.pad(mel_energies, (0, 1))`). `window` is
//! `hann_window(400, periodic=False).pow(0.85)` (`_feature_window_function`, `POVEY`).

const std = @import("std");

pub const Error = error{ OutOfMemory, BadFixture, BadShape };

/// The call site's frame (25 ms) and shift (10 ms) at `sample_frequency=16000` (`kaldi.py`
/// `_get_waveform_and_window_properties`), rounded up to a power of two for the FFT.
pub const frame: u32 = 400;
pub const hop: u32 = 160;
pub const fft_len: u32 = 512;
/// `num_fft_bins = fft_len / 2`; the bank rows plus the zero Nyquist row is `fft_bins + 1`.
pub const fft_bins: u32 = fft_len / 2;

pub const rate: f32 = 16000;
pub const low_hz: f32 = 20;
/// `high_freq <= 0` is an offset from Nyquist (`get_mel_banks`).
pub const high_hz: f32 = 0;
pub const nyquist: f32 = rate / 2;

/// The Povey window, `hann_window(size, periodic=False).pow(0.85)` (`_feature_window_function`).
pub fn window(a: std.mem.Allocator, size: u32) Error![]f32 {
    if (size < 2) return error.BadShape;
    const out = try a.alloc(f32, size);
    const width: f32 = @floatFromInt(size - 1);
    for (out, 0..) |*v, i| {
        const angle = 2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / width;
        v.* = std.math.pow(f32, 0.5 - 0.5 * @cos(angle), 0.85);
    }
    return out;
}

/// The mel bank `[fft_bins + 1, bins]`, row-major, reading a `[T, fft_bins + 1]` power spectrum on its right.
pub fn melBanks(a: std.mem.Allocator, bins: u32) Error![]f32 {
    if (bins < 4 or bins > 512) return error.BadShape;
    const rows: usize = fft_bins + 1;
    const out = try a.alloc(f32, rows * bins);
    errdefer a.free(out);
    @memset(out, 0);
    var high = high_hz;
    if (high <= 0.0) high += nyquist;
    const low: f64 = melScale(low_hz);
    const delta: f32 = @floatCast((melScale(high) - low) / @as(f64, @floatFromInt(bins + 1)));
    const low32: f32 = @floatCast(low);
    const bin_width: f32 = rate / @as(f32, @floatFromInt(fft_len));
    const mel = try a.alloc(f32, rows);
    defer a.free(mel);
    for (mel, 0..) |*m, j| m.* = @floatCast(melScale(bin_width * @as(f32, @floatFromInt(j))));
    for (0..bins) |i| {
        const i_f: f32 = @floatFromInt(i);
        const left = low32 + i_f * delta;
        const center = low32 + (i_f + 1.0) * delta;
        const right = low32 + (i_f + 2.0) * delta;
        for (0..rows) |j| {
            const up = (mel[j] - left) / (center - left);
            const down = (right - mel[j]) / (right - center);
            out[j * bins + i] = @max(0.0, @min(up, down));
        }
    }
    return out;
}

fn melScale(freq: f32) f64 {
    return 1127.0 * @log(1.0 + @as(f64, freq) / 700.0);
}

// ── tests ──

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

// BLUEMAGPIE_V2_VOICE_FIXTURE=<a directory made by tools/fixtures_voice.py>/voice.json
test "tts_bluemagpie_v2 voice_plan: the Povey window and the mel filterbank are torchaudio's tables" {
    const z = getenv("BLUEMAGPIE_V2_VOICE_FIXTURE") orelse return error.SkipZigTest;
    const path = std.mem.span(z);
    const a = testing.allocator;

    const io = std.Io.Threaded.global_single_threaded.io();
    const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadFixture;
    defer f.close(io);
    var rb: [1 << 16]u8 = undefined;
    var rs = f.reader(io, &rb);
    const body = rs.interface.allocRemaining(a, .limited(1 << 30)) catch return error.BadFixture;
    defer a.free(body);
    var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return error.BadFixture;
    defer parsed.deinit();
    const root = parsed.value;

    const want_win = try floats(a, root, "povey_window");
    defer a.free(want_win);
    const got_win = try window(a, frame);
    defer a.free(got_win);
    try testing.expectEqual(want_win.len, got_win.len);
    const d_win = maxAbs(got_win, want_win);

    const want_banks = try floats(a, root, "mel_banks");
    defer a.free(want_banks);
    const got_banks = try melBanks(a, 80);
    defer a.free(got_banks);
    try testing.expectEqual(want_banks.len, got_banks.len);
    const d_banks = maxAbs(got_banks, want_banks);

    std.debug.print("\n[voice_plan] povey_window {d}: max|d| {e:.3}; mel_banks {d}: max|d| {e:.3}\n", .{ got_win.len, d_win, got_banks.len, d_banks });
    // Both tables are f32 cosines, logarithms and divisions against torch's: seen 4.2e-7 on the window and 7.1e-6 on
    // a bank entry of up to 0.99.
    try testing.expect(d_win <= 1e-6);
    try testing.expect(d_banks <= 1e-4);
}

/// `outputs.<key>` of the fixture, flattened (the test needs nothing else from it).
fn floats(a: std.mem.Allocator, root: std.json.Value, key: []const u8) Error![]f32 {
    const obj = switch (root) {
        .object => |o| o,
        else => return error.BadFixture,
    };
    const section = switch (obj.get("outputs") orelse return error.BadFixture) {
        .object => |o| o,
        else => return error.BadFixture,
    };
    var out: std.ArrayList(f32) = .empty;
    try walk(a, &out, section.get(key) orelse return error.BadFixture);
    return out.toOwnedSlice(a);
}

fn walk(a: std.mem.Allocator, out: *std.ArrayList(f32), v: std.json.Value) Error!void {
    switch (v) {
        .integer => |i| try out.append(a, @floatFromInt(i)),
        .float => |f| try out.append(a, @floatCast(f)),
        .array => |items| for (items.items) |item| try walk(a, out, item),
        else => return error.BadFixture,
    }
}

fn maxAbs(x: []const f32, y: []const f32) f32 {
    var m: f32 = 0;
    for (x, y) |p, q| m = @max(m, @abs(p - q));
    return m;
}
