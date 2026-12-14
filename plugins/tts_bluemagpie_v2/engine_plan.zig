//! The engine's host-side decisions, MLX-free: everything `renderer-v5/engine.py` settles before a tensor is written.
//!
//! The seeded noise (`section 10` of `/tmp/bm/v2/brief-pipeline.md`, `engine.py:725,879,1051`, `engine.py:283`), the
//! timeline `_layout` builds (`engine.py:980-1005`) and `synth` fills (`:1047-1068`), the raised-cosine end fade
//! (`engine.py:122-138`), the timing seed's CRC (`engine.py:725`), and the mapping from a request body to the
//! reference's arguments (`engine.py:1017-1018`, `scripts/synth.py:41-45`).
//!
//! One generator type, instantiated per draw site with the reference's own seed, exactly as `engine.py` makes one
//! `torch.Generator(...).manual_seed(...)` per draw: the flow's `seed + 7919*k` per chunk, the timing flow's
//! `timing_seed*1000003 + crc32(text) % 1000003`, the voice prior's `seed % 2**31`. PCG64 (XSL RR 128/64) is the
//! bit stream; the normal is Box-Muller from two 53-bit uniforms, computed in f64 and stored f32 as torch's
//! `randn` is consumed by the models. `tools/fixtures_engine.py` mirrors this file bit for bit and feeds the draws
//! to the reference composition, so the live test compares the same numbers the engine makes.

const std = @import("std");
const control = @import("control.zig");
const request = @import("request.zig");
const timing_plan = @import("timing_plan.zig");

const Allocator = std.mem.Allocator;

/// `symbol -> row`, the shape both tables have (`gen_v5.controls` and `timing.sequence` take a dict).
pub const Vocab = std.StringHashMapUnmanaged(u32);

pub const Error = error{ OutOfMemory, BadUnit, UnknownUnit, TokenOutOfRange, EmptyRequest, BadSteps };

// ── the reference's constants (`engine.py:66-111`) ──

pub const TAIL_AFTER: f64 = 0.1;
pub const TAIL_RAMP: i32 = 4;
pub const TAIL_PAUSE: i32 = 12;
pub const END_FADE: f64 = 0.1;
pub const END_RELEASE: f64 = 0.2;
pub const PRIOR_GUIDANCE: f32 = 2.0;
pub const PRIOR_TEMPERATURE: f32 = 0.6;
pub const PRIOR_STEPS: u32 = 32;
pub const TIMING_STEPS: u32 = 16;
pub const TIMING_TEMPERATURE: f32 = 0.8;
pub const TEMPO_CAL: f64 = timing_plan.TEMPO_CAL;
pub const sample_rate: u64 = 16000;

/// `TEMPO_CAL * (1 - min(temperature, 1)**2)` when the timing plan is sampled (`engine.py:211`).
pub fn tempoCal(timing_flow: bool) f64 {
    const t: f64 = @min(TIMING_TEMPERATURE, 1.0);
    return if (timing_flow) TEMPO_CAL * (1.0 - t * t) else TEMPO_CAL;
}

// ── the recording condition (`engine.py:94,254-266`) ──

/// `REC_COLS` (`renderer-v6/model_v6.py:25-27`): the recording, the delivery and the three optional columns, in the
/// order `flow.rec_mean`/`flow.rec_sd` index them.
pub const rec_cols = 17;
pub const rec_columns = [rec_cols][]const u8{
    "utmos",  "sig",   "bak",      "ovrl",     "floor",   "b4_8", "b6_8",
    "f0_med", "f0_sd", "f0_final", "f0_slope", "peak_sd", "e_sd", "hnr",
    "bgm",    "happy", "angry",
};

/// `Engine.set_rec`'s tensor and mask (`engine.py:254-266`) as `renderer-v6/model_v6.py:42-46` reads them: raw column
/// values and `isfinite` as 0/1, a false column carrying the 0.0 `nan_to_num` writes for an unspecified one.
pub const Rec = struct {
    values: [rec_cols]f32,
    mask: [rec_cols]f32,
};

/// The reference's default preset name (`engine.py:94`): the one condition the pack's table may state.
pub const rec_preset = "pristine";

// ── the seeded stream ──

/// `torch.Generator(device='cpu')` — Mersenne Twister 19937 as `ATen/core/MT19937RNGEngine.h:132-206` implements it
/// (32-bit words, `left_`/`next_` cursor, the 624-word twist) — and `torch.randn` over float32 as
/// `ATen/native/cpu/DistributionTemplates.h:169-235` fills it. Bit-exact against torch 2.15 on this machine, which is
/// what `tools/fixtures_rng.py` records.
///
/// Every draw of the reference's request path is a *fresh* generator over a contiguous float32 tensor, in this order
/// of the request:
///
///   anchor voice (`no_reference='anchor'`, `engine.py:977`): `chunk(chunks[0].text, …, seed)`, so the renderer's
///     noise is `randn((1, T, 32), manual_seed(seed))` (`engine.py:879`, or `:861` through `sample_scaled`; `:915` in
///     `chunk_stream`) — the embedding it yields drives the plan and the audio of every chunk.
///   voice prior (`'prior'`, `engine.py:283` → `voice_prior.py:63-64`): `randn((1, 192), manual_seed(seed % 2**31))
///     * temperature`.
///   each chunk (`engine.py:1053`): the same `randn((1, T_k, 32), manual_seed(seed + 7919*k))`; `T_k` is the chunk's
///     latent frames, so the length is known before the draw and the stream always starts at word 0.
///   the sampled timing model only (`timing_flow`, `engine.py:725` → `timing_flow.py:64`): `randn((1, n_ids, 2),
///     manual_seed(timing_seed * 1000003 + crc32(text) % 1000003))`; the v7 regression draws nothing.
///
/// The kernel: a tensor of 16 or more elements takes `normal_fill` — every uniform first (24 bits from one word,
/// `TransformationHelper.h:85-90`), then Box-Muller in place over 16-element blocks as pairs `(j, j + 8)`; when the
/// count is not a multiple of 16 the *last* 16 elements are redrawn from fresh uniforms and transformed again. Fewer
/// than 16 take the per-element `normal_distribution<double>` (`DistributionsHelper.h:173-198`): two 53-bit uniforms
/// per pair, `sqrt(-2 * log1p(-u2))`, `2*pi*u1`, the sine cached in the generator for the next element.
pub const Rng = struct {
    st: [624]u32,
    left: i32,
    next: usize,
    cached: ?f64,

    const matrix_a: u32 = 0x9908b0df;

    pub fn init(seed: u64) Rng {
        var r = Rng{ .st = undefined, .left = 1, .next = 0, .cached = null };
        r.st[0] = @truncate(seed);
        var j: usize = 1;
        while (j < 624) : (j += 1) {
            const prev = r.st[j - 1];
            r.st[j] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(j));
        }
        return r;
    }

    fn twist(u: u32, v: u32) u32 {
        return ((u & 0x80000000) | (v & 0x7fffffff)) >> 1 ^ (if (v & 1 != 0) matrix_a else 0);
    }

    fn nextState(r: *Rng) void {
        var p: usize = 0;
        r.left = 624;
        r.next = 0;
        while (p < 624 - 397) : (p += 1) r.st[p] = r.st[p + 397] ^ twist(r.st[p], r.st[p + 1]);
        while (p < 623) : (p += 1) r.st[p] = r.st[p + 397 - 624] ^ twist(r.st[p], r.st[p + 1]);
        r.st[623] = r.st[396] ^ twist(r.st[623], r.st[0]);
    }

    pub fn nextU32(r: *Rng) u32 {
        r.left -= 1;
        if (r.left == 0) r.nextState();
        var y = r.st[r.next];
        r.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        return y;
    }

    /// `uniform_real<float>`: the low 24 bits over 2**24 (`CPUGeneratorImpl::random`).
    pub fn uniformF32(r: *Rng) f32 {
        const x: f32 = @floatFromInt(r.nextU32() & 0xffffff);
        return x * 0x1.0p-24;
    }

    /// `uniform_real<double>`: `random64` joins two words and keeps 53 bits.
    pub fn uniformF64(r: *Rng) f64 {
        const v = (@as(u64, r.nextU32()) << 32) | r.nextU32();
        const u: f64 = @floatFromInt(v & ((@as(u64, 1) << 53) - 1));
        return u * 0x1.0p-53;
    }

    /// One `normal_fill` block of 16 in place: `u1 = 1 - data[j]` (a uniform in (0, 1]) feeds `log`, `data[j + 8]` the angle.
    fn boxMuller16(data: *[16]f32) void {
        for (0..8) |j| {
            const lo: f32 = 1.0 - data[j];
            const hi = data[j + 8];
            const radius: f32 = @sqrt(@as(f32, -2.0) * @log(lo));
            const theta: f32 = @floatCast(2.0 * std.math.pi * @as(f64, hi)); // `2.0f * c10::pi<double> * u2` is double
            data[j] = radius * @cos(theta);
            data[j + 8] = radius * @sin(theta);
        }
    }

    /// `normal_distribution<double>`'s pair, the second value kept for the next element.
    fn boxMullerPair(r: *Rng) f32 {
        const a1 = r.uniformF64();
        const a2 = r.uniformF64();
        const radius = @sqrt(-2.0 * std.math.log1p(-a2));
        const theta = 2.0 * std.math.pi * a1;
        r.cached = radius * @sin(theta);
        return @floatCast(radius * @cos(theta));
    }

    /// `torch.randn(out.len, generator=Generator(cpu).manual_seed(seed))` into a contiguous float32 buffer.
    pub fn fill(r: *Rng, out: []f32) void {
        if (out.len < 16) {
            for (out) |*v| {
                if (r.cached) |x| {
                    v.* = @floatCast(x);
                    r.cached = null;
                } else v.* = r.boxMullerPair();
            }
            return;
        }
        for (out) |*v| v.* = r.uniformF32();
        var i: usize = 0;
        while (i < out.len - 15) : (i += 16) boxMuller16(out[i..][0..16]);
        if (out.len % 16 != 0) { // the last 16 are redrawn, not reused (`DistributionTemplates.h:190-196`)
            const at = out.len - 16;
            for (out[at..]) |*v| v.* = r.uniformF32();
            boxMuller16(out[at..][0..16]);
        }
    }
};

/// The reference's draw sites (`brief-pipeline.md` §10).
pub const seed_flow_stride: u64 = 7919;
pub fn seedFlow(seed: u64, chunk: usize) u64 {
    return seed +% seed_flow_stride *% @as(u64, @intCast(chunk));
}
pub fn seedPrior(seed: u64) u64 {
    return seed % (1 << 31);
}
/// `timing_seed * 1000003 + zlib.crc32(text) % 1000003` (`engine.py:725`); no request knob sets `timing_seed`.
pub fn seedTiming(text: []const u8) u64 {
    return @as(u64, crc32(text)) % 1000003;
}

/// `zlib.crc32` of the UTF-8 bytes: reflected 0xEDB88320, init 0xFFFFFFFF, final complement.
pub fn crc32(bytes: []const u8) u32 {
    var c: u32 = 0xFFFFFFFF;
    for (bytes) |b| {
        c ^= b;
        var k: u4 = 0;
        while (k < 8) : (k += 1) c = if (c & 1 != 0) (c >> 1) ^ 0xEDB88320 else c >> 1;
    }
    return ~c;
}

// ── the timing seed's text map (engine.py:719-730) ──

/// `_prepare`'s plan of one chunk after `lock_tempo`, `spread` and `plan_chunk`: integers on the 100 Hz grid, the
/// longest `n + 1` pauses around `n` phones.
pub const Plan = struct {
    dur: []i64, // n phones
    pause: []i64, // n + 1: lead, then after each phone
    stress: []i64, // n
    ticks: i64,
    fade: usize, // samples, `end_fade_ticks(...) * 160`
    a: Allocator,

    pub fn deinit(self: *Plan) void {
        self.a.free(self.dur);
        self.a.free(self.pause);
        self.a.free(self.stress);
    }
};

/// The knobs of a request that reach the reference's arguments (`engine.py:1017`, `scripts/synth.py:41-45`).
pub const Knobs = struct {
    rate: f64 = 1.0,
    steps: u32 = 8,
    cfg: f32 = 2.5,
    duration: ?f64 = null,
    fit: Fit = .auto,
    tail: ?TailSpec = .{ .scale = 1.0, .seconds = 0.2 },
    end_pause: ?f64 = 0.3,

    pub fn of(body: request.Body) Knobs {
        return .{
            .rate = body.rate,
            .steps = body.steps,
            .cfg = body.cfg,
            .duration = if (body.duration) |d| d else null,
            .fit = switch (body.fit) {
                .auto => .auto,
                .fill => .fill,
                .max => .max,
            },
            .tail = if (body.tail) |t| .{ .scale = t.scale, .seconds = t.seconds } else null,
            .end_pause = if (body.end_pause) |e| e else null,
        };
    }

    /// `end_ticks` (`engine.py:308-311`): `round(END_PAUSE * 100)`, or null when the plan is left alone.
    pub fn endTicks(k: Knobs) ?i64 {
        const e = k.end_pause orelse return null;
        return @intFromFloat(timing_plan.roundEven(e * 100.0));
    }

    /// The knobs a chunk renders with. `synth` swaps `tail_guidance` and `end_pause` for their Taiwanese values for a
    /// `[台語]` text (`engine.py:1022-1030`): `TAIL_GUIDANCE_NAN` and `END_PAUSE_NAN`, both off (`:71-72,83`), and no
    /// request field reaches either, so such a chunk renders with neither.
    pub fn forChunk(k: Knobs, c: Chunk) Knobs {
        if (!c.phone_tw) return k;
        var out = k;
        out.tail = null;
        out.end_pause = null;
        return out;
    }
};

pub const Fit = enum { auto, fill, max };
pub const TailSpec = struct { scale: f32, seconds: f64 };

/// `TAIL_GUIDANCE` as `tail_weights` reads it (`engine.py:66-73`).
pub fn tailRule(spec: ?TailSpec) ?struct { seconds: f64, after_ticks: i32, ramp_ticks: i32, min_pause_ticks: i32 } {
    const s = spec orelse return null;
    return .{ .seconds = s.seconds, .after_ticks = @intFromFloat(TAIL_AFTER * 100.0), .ramp_ticks = TAIL_RAMP, .min_pause_ticks = TAIL_PAUSE };
}

// ── `_layout`'s time windows and `synth`'s timeline ──

/// `_layout`'s segment decision for one window (`engine.py:992-1002`), with no cues: every chunk shares the one
/// segment whose window is `duration` (or none). With no window every total is null and the chunks play at their
/// natural length.
pub const Totals = struct {
    values: []?i64,
    a: Allocator,
    pub fn deinit(self: *Totals) void {
        self.a.free(self.values);
    }
};

/// `_layout`'s segment (`engine.py:981-987`); the cue segments carry no `fill`, the leading one does when the
/// request gave a plain `duration` (`engine.py:987`).
pub const Segment = struct { start: ?f64 = null, window: ?f64 = null, fill: bool = false };

pub fn totals(a: Allocator, naturals: []const i64, window_seconds: ?f64, fill_window: bool, fit: Fit) Error!Totals {
    const seg = [_]Segment{.{ .window = window_seconds, .fill = fill_window }};
    const seg_of = try a.alloc(usize, naturals.len);
    defer a.free(seg_of);
    @memset(seg_of, 0);
    return segmentTotals(a, naturals, seg_of, &seg, fit);
}

/// The per-chunk totals of every segment (`engine.py:988-1002`): a segment whose natural length exceeds its window,
/// or one the request fills, takes the window, split over its chunks by natural share (all but the last on an even
/// tick, the last taking the remainder); every other segment leaves its chunks at their natural length.
pub fn segmentTotals(a: Allocator, naturals: []const i64, seg_of: []const usize, segments: []const Segment, fit: Fit) Error!Totals {
    if (naturals.len != seg_of.len) return error.BadSteps;
    const values = try a.alloc(?i64, naturals.len);
    errdefer a.free(values);
    @memset(values, null);
    for (segments, 0..) |seg, j| {
        const w_sec = seg.window orelse continue;
        var nat_sum: i64 = 0;
        var any = false;
        for (naturals, seg_of) |n, sj| if (sj == j) {
            nat_sum += n;
            any = true;
        };
        if (!any) continue;
        const w: i64 = @intFromFloat(timing_plan.roundEven(w_sec * 100.0));
        const mode: Fit = if (seg.fill and fit == .auto) .fill else fit;
        const nat: f64 = @floatFromInt(nat_sum);
        const wf: f64 = @floatFromInt(w);
        const take = nat_sum > w or mode == .fill or (mode == .auto and nat >= 0.8 * wf);
        if (!take) continue;
        var left = w - @mod(w, 2);
        var last: ?usize = null;
        for (seg_of, 0..) |sj, k| if (sj == j) {
            last = k;
        };
        for (naturals, seg_of, 0..) |n, sj, k| {
            if (sj != j) continue;
            const total: i64 = if (k == last.?) left else blk: {
                const share = timing_plan.roundEven(wf * @as(f64, @floatFromInt(n)) / nat / 2.0);
                break :blk @as(i64, @intFromFloat(share)) * 2;
            };
            values[k] = total;
            left -= total;
        }
    }
    return .{ .values = values, .a = a };
}

/// `synth`'s chunk placement (`engine.py:1054-1059`) onto one flat buffer: a chunk that starts a segment at a known
/// time moves the cursor there (never back), then the samples overwrite from the cursor and extend it.
pub fn place(a: Allocator, out: *std.ArrayList(f32), cursor_in: usize, y: []const f32, start: ?f64) Error!usize {
    var cursor = cursor_in;
    if (start) |s| {
        const at_f = timing_plan.roundEven(s * 16000.0);
        if (at_f > @as(f64, @floatFromInt(cursor))) cursor = @intFromFloat(at_f);
    }
    if (cursor > out.items.len) {
        const zeros = cursor - out.items.len;
        try out.appendNTimes(a, 0, zeros);
    }
    const end = cursor + y.len;
    if (end > out.items.len) {
        try out.resize(a, end);
    }
    @memcpy(out.items[cursor..end], y);
    return end;
}

/// `synth`'s duration pad and trim (`engine.py:1063-1065`): pad with silence to `duration`, and keep the whole
/// speech when it overflows. `cursor` is the placed length.
pub fn finish(a: Allocator, out: *std.ArrayList(f32), cursor: usize, duration_seconds: ?f64) Error!void {
    _ = cursor;
    const seconds = duration_seconds orelse return;
    const want: usize = @intFromFloat(timing_plan.roundEven(seconds * 16000.0));
    if (out.items.len < want) try out.appendNTimes(a, 0, want - out.items.len);
}

/// `end_fade_ticks` (`engine.py:122-127`) in samples: 0 when END_PAUSE is off, the chunk fills a window, or the
/// text set the final pause; otherwise `min(10 ticks, last pause - 20 ticks)` of a raised-cosine release.
pub fn endFadeSamples(last_pause: i64, end_ticks: ?i64, total: ?i64, own_pause: bool) usize {
    const end = end_ticks orelse return 0;
    if (total != null or own_pause) return 0;
    const fade = @min(timing_plan.roundEven(END_FADE * 100.0), @max(0.0, @as(f64, @floatFromInt(last_pause)) - timing_plan.roundEven(END_RELEASE * 100.0)));
    _ = end;
    return @as(usize, @intFromFloat(fade)) * 160;
}

/// `fade_end(y, 0, len, n)` (`engine.py:130-138`): the last `n` samples ramped by `0.5 + 0.5 cos(pi (k+1) / n)`.
pub fn fadeEnd(y: []f32, n: usize) void {
    if (n == 0 or y.len == 0) return;
    // `a = max(start, end - n)` with `start = 0` and `end = y.len`; `k = i - (end - n)` keeps the reference's
    // phase even when `n` is longer than the buffer (`engine.py:130-138`).
    const off: isize = @as(isize, @intCast(y.len)) - @as(isize, @intCast(n));
    const from: usize = @intCast(@max(0, off));
    const fn_: f64 = @floatFromInt(n);
    for (y[from..], from..) |*v, i| {
        const k: f64 = @floatFromInt(@as(isize, @intCast(i)) - off);
        v.* *= @floatCast(0.5 + 0.5 * @cos(std.math.pi * (k + 1.0) / fn_));
    }
}

// ── the punctuation that opens a comma pause (control.py:152-155, `engine.py:752`) ──

const punct = [_]u21{ '，', '、', ',', '：', ':', '；', ';', '。', '！', '？', '!', '?' };

fn isPunct(cp: u21) bool {
    for (punct) |p| if (cp == p) return true;
    return false;
}

/// `bool(PUNCT.search(text[char_of[k][1]:char_of[k+1][0]]))`: a comma-like mark between two units' characters.
pub fn punctBetween(text: []const u8, a: usize, b: usize) bool {
    if (b <= a or b > text.len) return false;
    var view = std.unicode.Utf8View.init(text[a..b]) catch return false;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| if (isPunct(cp)) return true;
    return false;
}

// ── the contract with the front end and the token stage (`engine.py:663-801`) ──

/// One phone of a chunk's timing sequence: what `_prepare`'s front-end loop reads per phone (`engine.py:702-716`).
/// The renderer and the timing model have separate symbol tables (`engine.py:718`); the token index is the row of
/// the chunk's prompt states the phone binds to (`engine.py:715`), and the character span is the `char_of` pair the
/// markup's spans and pauses are resolved against (`engine.py:713-715,745-749`).
pub const Unit = struct {
    /// The renderer's row symbol, after the sandhi fallback (`engine.py:718`, `phones[k]`).
    symbol: []const u8,
    /// The timing model's row symbol (`engine.py:718`, `tphones[k]`).
    timing: []const u8,
    /// Index into `Chunk.prompt_ids` of the token the phone binds to (`engine.py:715`: `w['token'] + shift_tok`).
    token: u32,
    /// The front end's word-end flag; the timing model's `final` input (`timing.py:38`). It must equal
    /// `token != next.token`, which `sequence` derives instead (`timing.py:36-38`).
    word_end: bool,
    /// The characters of the chunk text this phone belongs to (`engine.py:715`: `(chars[s], chars[s] + 1)` when the
    /// syllables line up with the characters, else the whole word's `(a, b)`).
    char_a: u32,
    char_b: u32,
};

/// A markup span of one chunk in chunk coordinates (`engine.py:957-959`): character offsets into `Chunk.text`, and
/// the attributes `plan_chunk` reads. The engine resolves the offsets to phone indices against the units' character
/// spans, exactly as `_prepare` does (`engine.py:745-748`).
pub const Span = struct {
    a: u32,
    b: u32,
    /// Exact seconds for the span (`plan_chunk`'s `s['dur']`, `control.py:200`).
    dur: ?f32 = null,
    /// Relative rate on the span's phones and inner pauses (`control.py:183-186`).
    rate: ?f32 = null,
    /// 0, 1 or 2: the emphasis label (`control.py:27,180-182`).
    emph: u8 = 0,
};

/// A markup pause in chunk coordinates (`control.py:70`, `engine.py:749`): a character position and its seconds.
pub const Pause = struct { pos: u32, seconds: f64 };

/// One chunk of a request: the prompt the token stage built, the unit stream the front end built, the markup that
/// belongs to it, and where it starts on the timeline (`_layout`, `engine.py:947-1006`).
pub const Chunk = struct {
    /// The chunk's text, the source span `P.text[a:b]` (`engine.py:960`); the timing flow's seed reads it (`:725`).
    /// `units` carries no silence rows: the reference's `_prepare` inserts a `<silence>` unit for the leading pause
    /// and after every phone with one (`renderer-v5/engine.py:769-774`), while the engine plans that silence from the
    /// chunk's own plan (`engine.py:988-1002`, `control.plan_chunk`), so one row per phone is the whole contract.
    text: []const u8,
    /// Whether this chunk is a `[台語]` text on the phone path (`engine.py:1022-1030`): the front end sets it when it
    /// strips the tag. That request renders with no recording condition (`:1024`), `TAIL_GUIDANCE_NAN` (`:1025`) and
    /// `END_PAUSE_NAN` (`:308-311`), all three off.
    phone_tw: bool = false,
    /// The chat prompt's token ids, `render_ids` of `engine.py:687-695`.
    prompt_ids: []const u32 = &.{},
    /// The frozen text model's states `[prompt_ids.len, 1536]` f32, row-major, when the host already has them.
    /// Empty: the engine runs Barbet on `prompt_ids` (`engine.py:698`).
    states: []const f32 = &.{},
    /// The number of prompt tokens before the user text: 0 without a description (`engine.py:695-699`).
    shift: u32,
    /// The token the leading silence binds to: the role prefix's last token (`engine.py:771`, `frontend.py:161`).
    prefix_token: u32,
    /// The phones of the chunk, in order.
    units: []const Unit = &.{},
    /// The markup's spans and pauses inside this chunk (`engine.py:744-751`).
    spans: []const Span = &.{},
    pauses: []const Pause = &.{},
    /// `ctl['lead']`: a 3-tick pause for a chunk that starts at a cue (`engine.py:750-751,1005`); null otherwise.
    lead: ?u32 = null,
    /// The segment start in seconds when the chunk opens a segment (`engine.py:1054-1057`); null = append.
    start: ?f64 = null,
    /// Whether the chunk starts a segment (`engine.py:1004`); with one segment only chunk 0 does.
    first: bool = true,
    /// The segment the chunk belongs to (`engine.py:997`), indexing the request's segment list.
    seg: usize = 0,
    /// The segment's window in seconds (`engine.py:981-987`), null when the time line is unknown.
    window: ?f64 = null,
    /// Whether the segment was opened by a plain `duration` and fills it (`engine.py:987`).
    fill: bool = false,
};

/// Refuse a request the models cannot be run on, by name (`CLAUDE.md` rule 6), before any device work.
pub fn validate(chunks: []const Chunk, steps: u32, renderer: *const Vocab, timing_vocab: *const Vocab) Error!void {
    if (chunks.len == 0) return error.EmptyRequest;
    if (steps == 0) return error.BadSteps;
    for (chunks) |c| {
        if (c.prompt_ids.len == 0) return error.EmptyRequest;
        if (c.states.len != 0 and c.states.len != c.prompt_ids.len * 1536) return error.BadUnit;
        if (c.prefix_token >= c.prompt_ids.len) return error.TokenOutOfRange;
        for (c.units) |u| {
            if (u.token >= c.prompt_ids.len) return error.TokenOutOfRange;
            if (u.char_a > u.char_b or u.char_b > c.text.len) return error.BadUnit;
            if (renderer.get(u.symbol) == null) return error.UnknownUnit;
            if (timing_vocab.get(u.timing) == null) return error.UnknownUnit;
        }
        for (c.spans) |sp| {
            if (sp.a >= sp.b or sp.b > c.text.len or sp.emph > 2) return error.BadUnit;
        }
        for (c.pauses) |q| {
            if (q.pos > c.text.len) return error.BadUnit;
        }
    }
}

// ── tests ──

const testing = std.testing;
const ops_fixture = @import("fixture.zig");

/// The fixture, read with the standard library: this file must not import `ops.zig` (its live tests reach MLX).
fn fixturePath() ?[:0]const u8 {
    return ops_fixture.fixturePath("ENGINE");
}

fn field(v: std.json.Value, key: []const u8) !std.json.Value {
    if (v != .object) return error.BadFixture;
    return v.object.get(key) orelse error.BadFixture;
}

fn items(v: std.json.Value, key: []const u8) ![]std.json.Value {
    return switch (try field(v, key)) {
        .array => |a| a.items,
        else => error.BadFixture,
    };
}

fn numberOf(v: std.json.Value, key: []const u8) !f64 {
    return switch (try field(v, key)) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => error.BadFixture,
    };
}

fn textOf(v: std.json.Value, key: []const u8) ![]const u8 {
    return switch (try field(v, key)) {
        .string => |s| s,
        else => error.BadFixture,
    };
}

fn intsOf(a: Allocator, v: std.json.Value, key: []const u8) ![]i64 {
    const xs = try items(v, key);
    const out = try a.alloc(i64, xs.len);
    for (xs, out) |x, *o| o.* = switch (x) {
        .integer => |i| i,
        .float => |f| @intFromFloat(f),
        else => return error.BadFixture,
    };
    return out;
}

fn floats(a: Allocator, v: std.json.Value) ![]const f32 {
    const t = try ops_fixture.flatten(a, v);
    return t.data;
}

/// `tools/fixtures_rng.py`: torch's own draws, not a mirror of this file (`CLAUDE.md` rule 8).
fn rngFixturePath() ?[:0]const u8 {
    return ops_fixture.fixturePath("RNG");
}

test "tts_bluemagpie_v2 engine_plan: the noise is torch's CPU stream, bit for bit" {
    const path = rngFixturePath() orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try ops_fixture.Fixture.open(a, path);
    defer fx.deinit();
    var cases: usize = 0;
    var worst: f32 = 0;
    for (try items(fx.root, "cases")) |case| {
        const seed: u64 = @intFromFloat(try numberOf(case, "seed"));
        const count: usize = @intFromFloat(try numberOf(case, "count"));
        const want = try floats(a, try field(case, "normal"));
        var r = Rng.init(seed);
        const got = try a.alloc(f32, count);
        r.fill(got);
        try testing.expectEqual(want.len, got.len);
        const d = ops_fixture.maxAbs(got, want);
        worst = @max(worst, d);
        try testing.expect(d <= 2e-6);
        cases += 1;
    }
    for (try items(fx.root, "uniforms")) |u| {
        const seed: u64 = @intFromFloat(try numberOf(u, "seed"));
        const singles = try floats(a, try field(u, "float32"));
        const doubles = try items(u, "float64");
        var r = Rng.init(seed);
        for (singles) |want| try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(r.uniformF32())));
        r = Rng.init(seed);
        for (doubles) |v| try testing.expectEqual(v.float, r.uniformF64());
    }
    std.debug.print("[engine_plan] rng: {d} cases, max|d| {e:.3} (uniforms bit-exact)\n", .{ cases, worst });
    try testing.expectEqual(@as(usize, 28), cases);
    try testing.expectEqual(@as(u32, 0xCBF43926), crc32("123456789"));
    try testing.expectEqual(@as(u64, 0), seedTiming("") % 1);
}

test "tts_bluemagpie_v2 engine_plan: the timeline, the fades and the knobs are the fixture's" {
    const path = fixturePath() orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try ops_fixture.Fixture.open(a, path);
    defer fx.deinit();
    const assembly = try field(fx.root, "assemble");
    for (try items(assembly, "cases")) |case| {
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(a);
        var cursor: usize = 0;
        for (try items(case, "chunks")) |c| {
            const y = try floats(a, try field(c, "wav"));
            const start: ?f64 = switch (try field(c, "start")) {
                .null => null,
                .float => |x| x,
                .integer => |i| @floatFromInt(i),
                else => return error.BadFixture,
            };
            cursor = try place(a, &out, cursor, y, start);
        }
        const duration: ?f64 = switch (try field(case, "duration")) {
            .null => null,
            .float => |x| x,
            else => return error.BadFixture,
        };
        try finish(a, &out, cursor, duration);
        const want = try floats(a, try field(case, "out"));
        try testing.expectEqual(want.len, out.items.len);
        const d = ops_fixture.maxAbs(out.items, want);
        std.debug.print("[engine_plan] assemble {s} {d}: max|d| {e:.3} (peak {d:.3})\n", .{ try textOf(case, "name"), out.items.len, d, ops_fixture.peak(want) });
        try testing.expect(d <= 1e-7);
    }
    const fades = try field(fx.root, "fade");
    for (try items(fades, "cases")) |case| {
        const n: usize = @intFromFloat(try numberOf(case, "samples"));
        const y = try a.dupe(f32, try floats(a, try field(case, "wav")));
        fadeEnd(y, n);
        const want = try floats(a, try field(case, "out"));
        try testing.expectEqual(want.len, y.len);
        try testing.expect(ops_fixture.maxAbs(y, want) <= 1e-6);
    }
    // The totals decision of `_layout` (`engine.py:992-1002`) and the end fade (`:122-127`).
    const knobs = try field(fx.root, "knobs");
    for (try items(knobs, "cases")) |case| {
        const naturals = try intsOf(a, case, "natural");
        const window: ?f64 = switch (try field(case, "window")) {
            .null => null,
            .float => |x| x,
            .integer => |i| @floatFromInt(i),
            else => return error.BadFixture,
        };
        const fill = (try field(case, "fill")) == .bool and (try field(case, "fill")).bool;
        const fit: Fit = std.meta.stringToEnum(Fit, try textOf(case, "fit")) orelse return error.BadFixture;
        var t = try totals(a, naturals, window, fill, fit);
        defer t.deinit();
        const want = try items(case, "totals");
        try testing.expectEqual(want.len, t.values.len);
        for (want, t.values) |w, got| {
            const want_v: ?i64 = switch (w) {
                .null => null,
                .integer => |i| i,
                else => return error.BadFixture,
            };
            try testing.expectEqual(want_v, got);
        }
        const fade_s = try numberOf(case, "fade_samples");
        const last_pause = try numberOf(case, "last_pause");
        const end_ticks: ?i64 = if (case.object.get("end_ticks")) |e| switch (e) {
            .null => null,
            .integer => |i| i,
            else => null,
        } else null;
        const total: ?i64 = if (case.object.get("total")) |x| switch (x) {
            .null => null,
            .integer => |i| i,
            else => null,
        } else null;
        try testing.expectEqual(@as(usize, @intFromFloat(fade_s)), endFadeSamples(@intFromFloat(last_pause), end_ticks, total, false));
    }
    // `Knobs.of`: the body's knobs land on the reference's arguments.
    const bodies = try field(fx.root, "bodies");
    for (try items(bodies, "cases")) |case| {
        const scratch = try a.alloc(u8, 256 << 10);
        const parsed = request.parse(scratch, try textOf(case, "json"), .{});
        try testing.expectEqual(request.Case.ok, parsed.case);
        const k = Knobs.of(parsed.body);
        try testing.expectApproxEqAbs(@as(@TypeOf(k.rate), @floatCast(try numberOf(case, "rate"))), k.rate, 1e-6);
        try testing.expectEqual(@as(u32, @intFromFloat(try numberOf(case, "steps"))), k.steps);
        try testing.expectApproxEqAbs(@as(@TypeOf(k.cfg), @floatCast(try numberOf(case, "cfg"))), k.cfg, 1e-6);
        const duration_json: f64 = switch (try field(case, "duration")) {
            .null => -1.0,
            .integer, .float => try numberOf(case, "duration"),
            else => return error.BadFixture,
        };
        try testing.expectEqual(duration_json, if (k.duration) |d| d else -1.0);
        if (k.tail) |t| {
            try testing.expectEqual(@as(f32, @floatCast(try numberOf(case, "tail_scale"))), t.scale);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(try numberOf(case, "tail_seconds"))), t.seconds, 1e-6);
        }
        try testing.expectEqual(@as(i64, @intFromFloat(try numberOf(case, "end_ticks"))), k.endTicks().?);
    }
}

test "tts_bluemagpie_v2 engine_plan: a bad unit stream is refused by name" {
    var renderer: Vocab = .empty;
    defer renderer.deinit(testing.allocator);
    try renderer.put(testing.allocator, "zh_001", 0);
    var timing_vocab: Vocab = .empty;
    defer timing_vocab.deinit(testing.allocator);
    try timing_vocab.put(testing.allocator, "zh_001", 0);
    const ids = [_]u32{ 1, 2 };
    const good = Unit{ .symbol = "zh_001", .timing = "zh_001", .token = 1, .word_end = true, .char_a = 0, .char_b = 1 };
    var chunks = [_]Chunk{.{ .text = "好", .prompt_ids = &ids, .shift = 0, .prefix_token = 1, .units = &.{good} }};
    try validate(&chunks, 8, &renderer, &timing_vocab);
    const tok = [_]Unit{.{ .symbol = "zh_001", .timing = "zh_001", .token = 9, .word_end = true, .char_a = 0, .char_b = 1 }};
    chunks[0].units = &tok;
    try testing.expectError(error.TokenOutOfRange, validate(&chunks, 8, &renderer, &timing_vocab));
    const bad = [_]Unit{.{ .symbol = "nope", .timing = "zh_001", .token = 1, .word_end = true, .char_a = 0, .char_b = 1 }};
    chunks[0].units = &bad;
    try testing.expectError(error.UnknownUnit, validate(&chunks, 8, &renderer, &timing_vocab));
    const bad_timing = [_]Unit{.{ .symbol = "zh_001", .timing = "nope", .token = 1, .word_end = true, .char_a = 0, .char_b = 1 }};
    chunks[0].units = &bad_timing;
    try testing.expectError(error.UnknownUnit, validate(&chunks, 8, &renderer, &timing_vocab));
    chunks[0].units = &.{good};
    try testing.expectError(error.BadSteps, validate(&chunks, 0, &renderer, &timing_vocab));
    try testing.expectError(error.EmptyRequest, validate(&.{}, 8, &renderer, &timing_vocab));
    const wide = [_]Unit{.{ .symbol = "zh_001", .timing = "zh_001", .token = 1, .word_end = true, .char_a = 0, .char_b = 9 }};
    chunks[0].units = &wide;
    try testing.expectError(error.BadUnit, validate(&chunks, 8, &renderer, &timing_vocab));
}

/// `tools/fixtures_tw_plan.py`: the reference's own plan of the two `[台語]` corpus cases, which `synth` renders
/// through the phone path (`engine.py:1022-1030`).
fn twPlanPath() ?[:0]const u8 {
    return ops_fixture.fixturePath("TWPLAN");
}

/// The byte offset of every code point of `text`, then the text's length: a fixture's character indices are code
/// points, `Chunk`'s are bytes (`frontend_plan.zig:11`).
fn codePointBytes(a: Allocator, text: []const u8) ![]usize {
    var at: std.ArrayList(usize) = .empty;
    defer at.deinit(a);
    var i: usize = 0;
    try at.append(a, i);
    while (i < text.len) {
        i += std.unicode.utf8ByteSequenceLength(text[i]) catch return error.BadFixture;
        try at.append(a, i);
    }
    return at.toOwnedSlice(a);
}

/// `chunkPlan`'s call into `plan_chunk` (`engine.py:754`) over a fixture's model plan, with the end pause
/// `end_ticks` asks for; the odd tick and the sum follow in the test, as `chunkPlan` does them (`:759-761`).
fn planOver(a: Allocator, natural: []const i64, pauses: []const i64, end_ticks: ?i64) !control.Plan {
    const n = natural.len;
    const nat = try a.alloc(f64, n);
    for (natural, nat) |d, *v| v.* = @floatFromInt(d);
    const pz = try a.alloc(f64, n + 1);
    for (pauses, pz) |q, *v| v.* = @floatFromInt(q);
    return control.planChunk(a, nat, pz, try a.alloc(f64, n), &.{}, &.{}, try a.alloc(bool, n), null, .fill, 3, end_ticks);
}

test "tts_bluemagpie_v2 engine_plan: a [台語] chunk is planned without the end pause" {
    const path = twPlanPath() orelse return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try ops_fixture.Fixture.open(a, path);
    defer fx.deinit();
    for (try items(fx.root, "cases")) |case| {
        const text = try textOf(case, "text");
        const durs = try intsOf(a, case, "durs");
        const pauses = try intsOf(a, case, "pauses");
        const chars = try intsOf(a, case, "chars");
        const n = durs.len;
        try testing.expectEqual(n + 1, pauses.len);
        try testing.expectEqual(n, chars.len);

        // The chunk the front end hands the engine (`frontend.zig`'s `prepareChunk`): the tag is stripped and the
        // chunk carries the request's mark.
        const at = try codePointBytes(a, text);
        var units: std.ArrayList(Unit) = .empty;
        for (chars) |ch| {
            if (ch < 0 or @as(usize, @intCast(ch)) + 1 >= at.len) return error.BadFixture;
            const i: usize = @intCast(ch);
            try units.append(a, .{ .symbol = "nan_u0", .timing = "nan_u0", .token = 0, .word_end = true, .char_a = @intCast(at[i]), .char_b = @intCast(at[i + 1]) });
        }
        const body = request.Body{ .text = try textOf(case, "tag_text") }; // the request's own 0.3 s end pause
        const k = Knobs.of(body);
        const tw = Chunk{ .text = text, .phone_tw = true, .prompt_ids = &.{ 0, 1 }, .shift = 0, .prefix_token = 0, .units = units.items };
        const md = Chunk{ .text = text, .prompt_ids = &.{ 0, 1 }, .shift = 0, .prefix_token = 0, .units = units.items };
        try testing.expectEqual(@as(i64, 30), k.endTicks().?);
        try testing.expect(k.forChunk(tw).endTicks() == null);
        try testing.expectEqual(@as(?i64, 30), k.forChunk(md).endTicks());

        const want_ticks: i64 = @intFromFloat(try numberOf(case, "ticks"));
        var p = try planOver(a, durs, pauses, k.forChunk(tw).endTicks());
        defer p.deinit();
        control.oddTickPatch(p.dur, p.pause);
        var ticks: i64 = 0;
        for (p.dur) |x| ticks += x;
        for (p.pause) |x| ticks += x;
        std.debug.print("[engine_plan] {s}: {d} ticks (the reference's {d}), last pause {d}, fade {d} samples\n", .{
            try textOf(case, "id"), ticks, want_ticks, p.pause[n], endFadeSamples(p.pause[n], k.forChunk(tw).endTicks(), null, false),
        });
        try testing.expectEqual(want_ticks, ticks);
        try testing.expectEqual(pauses[n], p.pause[n]);
        try testing.expectEqual(@as(usize, 0), endFadeSamples(p.pause[n], k.forChunk(tw).endTicks(), null, false));

        // The same plan with the request's end pause: only the trailing pause moves, to the 0.3 s, and the end fade
        // that goes with it comes back.
        var m = try planOver(a, durs, pauses, k.forChunk(md).endTicks());
        defer m.deinit();
        control.oddTickPatch(m.dur, m.pause);
        try testing.expectEqual(@as(i64, 30), m.pause[n]);
        try testing.expectEqual(@as(usize, 1600), endFadeSamples(m.pause[n], k.forChunk(md).endTicks(), null, false));
        var moved: i64 = 0;
        for (m.dur) |x| moved += x;
        for (m.pause) |x| moved += x;
        try testing.expectEqual(want_ticks + 30 - pauses[n], moved);
    }
}
