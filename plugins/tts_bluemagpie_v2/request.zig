//! The request body, parsed into the caller's scratch: the media step keeps that buffer alive until the WAV is
//! encoded, so `Body.text` and `Body.description` point into it.
//!
//! One flat JSON body. The knobs are the reference's `Engine.synth` arguments (`renderer-v5/engine.py:1017`) and
//! its two engine options: `seed`, `steps`, `cfg`, `rate`, `max_chars`, `no_reference`, `duration`, `fit`,
//! `tail_guidance`, `end_pause` (`scripts/synth.py:41-45`), and `description` — the reference's name for a voice
//! described in words; `instruction` or `instructions`, the other speech plugins' name for it, mean the same. The
//! host's own keys are `model` and `stream`, which this plugin only tolerates, and `speed` and `response_format`,
//! whose values it checks. A key this plugin does not know is refused by name, never ignored; so is every key of
//! the reference's recording path (`reference`, `voice`, `continuity`, `prompt`, `tempo`), which this plugin does
//! not run.

const std = @import("std");

pub const VoiceSource = enum { anchor, prior, none };
pub const Fit = enum { auto, fill, max };

/// `TAIL_GUIDANCE` of `engine.py:66-73`: flow guidance on the last `seconds` of speech before every pause and
/// before the end of a chunk.
pub const Tail = struct { scale: f32, seconds: f32 };

/// What a body becomes; every default is the reference's (`engine.py:61-64,74,1017`).
pub const Body = struct {
    text: []const u8 = "",
    description: ?[]const u8 = null,
    seed: u64 = 0,
    steps: u32 = 8,
    cfg: f32 = 2.5,
    /// Seconds and rates are f64: the reference parses Python floats and rounds ticks in float64 (`control.py:149`),
    /// and an f32 `0.8` lands on the other side of a half tick.
    rate: f64 = 1.0,
    max_chars: u32 = 60,
    voice_source: VoiceSource = .anchor,
    /// Seconds: the exact length of the whole output (`fit` then fills it).
    duration: ?f64 = null,
    fit: Fit = .auto,
    /// Null: `cfg` everywhere.
    tail: ?Tail = .{ .scale = 1.0, .seconds = 0.2 },
    /// The least silence after the last phone of a chunk with natural timing; null: the plan as it is.
    end_pause: ?f64 = 0.3,
};

/// The bounds of the knobs: request JSON is untrusted, so every field has one.
pub const Limits = struct {
    text_code_points: usize = 1000,
    description_code_points: usize = 200,
    steps: u32 = 64,
    cfg: f32 = 20.0,
    rate_min: f64 = 0.5,
    rate_max: f64 = 2.0,
    max_chars: u32 = 200,
    duration_max: f64 = 300.0,
    tail: f32 = 5.0,
    end_pause: f64 = 10.0,
};

/// What a body becomes. `ok` carries `body`; every other case names the field it refused, when it has one.
pub const Case = enum {
    ok,
    /// The body is not JSON, or a documented field has the wrong type.
    bad_body,
    /// JSON that is not an object.
    not_an_object,
    /// Two keys of one name in the body.
    duplicate_key,
    /// The scratch ran out before the parse ended, on valid JSON or not.
    body_too_large,
    missing_text,
    text_too_long,
    bad_description,
    /// `description` beside `instruction` or `instructions`.
    two_descriptions,
    bad_seed,
    bad_steps,
    bad_cfg,
    bad_rate,
    bad_speed,
    bad_chars,
    bad_voice_source,
    bad_duration,
    bad_fit,
    bad_tail,
    bad_end_pause,
    bad_response_format,
    /// A key this plugin does not know: refused by name.
    unknown_key,
    unsupported_field,
};

pub const Parsed = struct {
    body: Body = .{},
    /// The refused field's name, as it appears in the body: a slice of the body or of the scratch, both alive for
    /// the whole request.
    field: []const u8 = "",
    case: Case = .ok,
};

/// The keys the host consumes for routing, which this plugin neither reads nor refuses.
const host_keys = [_][]const u8{ "model", "stream" };

/// The keys this plugin knows and refuses by name, with the reason `plugin.step` gives: the reference's recording
/// path (a reference clip, a saved embedding, the acoustic prefix and continuation, the tempo of a reference).
pub const unsupported_keys = [_][]const u8{ "voice", "ref_audio", "ref_text", "reference", "continuity", "prompt", "embedding", "tempo" };

const description_keys = [_][]const u8{ "description", "instruction", "instructions" };

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn isUnsupportedKey(key: []const u8) bool {
    for (unsupported_keys) |k| if (eql(k, key)) return true;
    return false;
}

fn knownKey(key: []const u8) bool {
    for ([_][]const u8{ "input", "text", "seed", "steps", "cfg", "rate", "speed", "max_chars", "no_reference", "duration", "fit", "tail_guidance", "end_pause", "response_format" }) |k| {
        if (eql(k, key)) return true;
    }
    for (description_keys) |k| if (eql(k, key)) return true;
    for (host_keys) |k| if (eql(k, key)) return true;
    return isUnsupportedKey(key);
}

/// A JSON number that fits an f32.
fn number(v: std.json.Value) ?f64 {
    const x: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    return if (std.math.isFinite(x) and @abs(x) <= std.math.floatMax(f32)) x else null;
}

/// `in` when it lies in `lo ..= hi`, else null.
fn within(x: f64, lo: f64, hi: f64) ?f64 {
    return if (x >= lo and x <= hi) x else null;
}

fn codePoints(s: []const u8) ?usize {
    return std.unicode.utf8CountCodepoints(s) catch null;
}

pub fn parse(scratch: []u8, raw: []const u8, caps: Limits) Parsed {
    var fba = std.heap.FixedBufferAllocator.init(scratch);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), raw, .{ .duplicate_field_behavior = .@"error" }) catch |err| return switch (err) {
        error.OutOfMemory => .{ .case = .body_too_large },
        error.DuplicateField => .{ .case = .duplicate_key },
        else => .{ .case = .bad_body },
    };
    if (v != .object) return .{ .case = .not_an_object };
    const o = v.object;

    // Every key first, so an unknown one is named even when a known one is also wrong.
    var it = o.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (!knownKey(key)) return .{ .case = .unknown_key, .field = key };
        if (isUnsupportedKey(key)) return .{ .case = .unsupported_field, .field = key };
    }

    var out = Parsed{};
    const t = o.get("input") orelse o.get("text") orelse return .{ .case = .missing_text };
    const text_field: []const u8 = if (o.get("input") != null) "input" else "text";
    if (t != .string) return .{ .case = .bad_body, .field = text_field };
    if (t.string.len == 0) return .{ .case = .bad_body, .field = text_field };
    const n_text = codePoints(t.string) orelse return .{ .case = .bad_body, .field = text_field };
    if (n_text > caps.text_code_points) return .{ .case = .text_too_long, .field = text_field };
    out.body.text = t.string;

    var description_key: ?[]const u8 = null;
    for (description_keys) |k| {
        if (o.get(k) == null) continue;
        if (description_key != null) return .{ .case = .two_descriptions, .field = k };
        description_key = k;
    }
    if (description_key) |k| {
        const d = o.get(k).?;
        if (d != .string) return .{ .case = .bad_description, .field = k };
        const n = codePoints(d.string) orelse return .{ .case = .bad_description, .field = k };
        if (n > caps.description_code_points) return .{ .case = .bad_description, .field = k };
        // An empty description is no description, as in the reference's `if description` (`engine.py:694-699`).
        out.body.description = if (d.string.len == 0) null else d.string;
    }

    if (o.get("seed")) |sv| {
        if (sv != .integer or sv.integer < 0) return .{ .case = .bad_seed, .field = "seed" };
        out.body.seed = @intCast(sv.integer);
    }
    if (o.get("steps")) |sv| {
        // A non-integer number is wrong; an integer above the bound is refused, as on the reference's command line.
        const n = number(sv) orelse return .{ .case = .bad_steps, .field = "steps" };
        if (n < 1 or n > @as(f64, @floatFromInt(caps.steps)) or @floor(n) != n) return .{ .case = .bad_steps, .field = "steps" };
        out.body.steps = @intFromFloat(n);
    }
    if (o.get("cfg")) |cv| {
        // A number only: the reference's guidance schedules (`model_v2.py:164-196`) are not taken here.
        const cf = number(cv) orelse return .{ .case = .bad_cfg, .field = "cfg" };
        if (!(cf > 0) or cf > @as(f64, @floatCast(caps.cfg))) return .{ .case = .bad_cfg, .field = "cfg" };
        out.body.cfg = @floatCast(cf);
    }
    if (o.get("rate")) |rv| {
        const r = number(rv) orelse return .{ .case = .bad_rate, .field = "rate" };
        out.body.rate = within(r, caps.rate_min, caps.rate_max) orelse return .{ .case = .bad_rate, .field = "rate" };
    }
    if (o.get("max_chars")) |mv| {
        if (mv != .integer or mv.integer < 1 or mv.integer > @as(i64, @intCast(caps.max_chars))) return .{ .case = .bad_chars, .field = "max_chars" };
        out.body.max_chars = @intCast(mv.integer);
    }
    if (o.get("no_reference")) |nv| {
        if (nv != .string) return .{ .case = .bad_voice_source, .field = "no_reference" };
        out.body.voice_source = if (eql(nv.string, "anchor"))
            .anchor
        else if (eql(nv.string, "prior"))
            .prior
        else if (eql(nv.string, "none"))
            .none
        else
            return .{ .case = .bad_voice_source, .field = "no_reference" };
    }
    if (o.get("duration")) |dv| {
        const d = number(dv) orelse return .{ .case = .bad_duration, .field = "duration" };
        if (!(d > 0) or d > caps.duration_max) return .{ .case = .bad_duration, .field = "duration" };
        out.body.duration = d;
    }
    if (o.get("fit")) |fv| {
        if (fv != .string) return .{ .case = .bad_fit, .field = "fit" };
        out.body.fit = if (eql(fv.string, "auto"))
            .auto
        else if (eql(fv.string, "fill"))
            .fill
        else if (eql(fv.string, "max"))
            .max
        else
            return .{ .case = .bad_fit, .field = "fit" };
    }
    if (o.get("tail_guidance")) |tv| {
        // `parse_tail` (`engine.py:141-146`): '1.0:0.2' is (scale, seconds), 'off' or 'none' is none.
        if (tv != .string) return .{ .case = .bad_tail, .field = "tail_guidance" };
        const s = tv.string;
        const off = std.ascii.eqlIgnoreCase(std.mem.trim(u8, s, " \t"), "off") or std.ascii.eqlIgnoreCase(std.mem.trim(u8, s, " \t"), "none");
        if (off) {
            out.body.tail = null;
        } else {
            const colon = std.mem.indexOfScalar(u8, s, ':') orelse return .{ .case = .bad_tail, .field = "tail_guidance" };
            const scale = std.fmt.parseFloat(f32, std.mem.trim(u8, s[0..colon], " \t")) catch return .{ .case = .bad_tail, .field = "tail_guidance" };
            const seconds = std.fmt.parseFloat(f32, std.mem.trim(u8, s[colon + 1 ..], " \t")) catch return .{ .case = .bad_tail, .field = "tail_guidance" };
            if (!(scale > 0 and scale <= caps.cfg and seconds >= 0 and seconds <= caps.tail)) return .{ .case = .bad_tail, .field = "tail_guidance" };
            out.body.tail = .{ .scale = scale, .seconds = seconds };
        }
    }
    if (o.get("end_pause")) |ev| {
        const off = ev == .string and (std.ascii.eqlIgnoreCase(ev.string, "off") or std.ascii.eqlIgnoreCase(ev.string, "none"));
        if (off) {
            out.body.end_pause = null;
        } else {
            const e = number(ev) orelse return .{ .case = .bad_end_pause, .field = "end_pause" };
            out.body.end_pause = within(e, 0, caps.end_pause) orelse return .{ .case = .bad_end_pause, .field = "end_pause" };
        }
    }
    if (o.get("speed")) |sv| {
        const sp = number(sv) orelse return .{ .case = .bad_speed, .field = "speed" };
        if (sp != 1.0) return .{ .case = .bad_speed, .field = "speed" };
    }
    if (o.get("response_format")) |rv| {
        if (rv != .string or !eql(rv.string, "wav")) return .{ .case = .bad_response_format, .field = "response_format" };
    }
    return out;
}

// ── tests ──

const testing = std.testing;

/// One scratch per test, the size the media step gives the parse.
fn testScratch() *[256 << 10]u8 {
    const S = struct {
        var buf: [256 << 10]u8 = undefined;
    };
    return &S.buf;
}

const limits = Limits{};

fn bad(json: []const u8, case: Case, field: []const u8) !void {
    const p = parse(testScratch(), json, limits);
    try testing.expectEqual(case, p.case);
    try testing.expectEqualStrings(field, p.field);
}

test "tts_bluemagpie_v2 request: the defaults are the reference's synthesis defaults" {
    const p = parse(testScratch(), "{\"input\":\"hello\"}", limits);
    try testing.expectEqual(Case.ok, p.case);
    try testing.expectEqualStrings("hello", p.body.text);
    try testing.expect(p.body.description == null);
    try testing.expectEqual(@as(u64, 0), p.body.seed);
    try testing.expectEqual(@as(u32, 8), p.body.steps);
    try testing.expectEqual(@as(f32, 2.5), p.body.cfg);
    try testing.expectEqual(@as(f64, 1.0), p.body.rate);
    try testing.expectEqual(@as(u32, 60), p.body.max_chars);
    try testing.expectEqual(VoiceSource.anchor, p.body.voice_source);
    try testing.expect(p.body.duration == null);
    try testing.expectEqual(Fit.auto, p.body.fit);
    try testing.expectEqual(Tail{ .scale = 1.0, .seconds = 0.2 }, p.body.tail.?);
    try testing.expectEqual(@as(f64, 0.3), p.body.end_pause.?);
}

test "tts_bluemagpie_v2 request: the decoded text outlives the stack the parse ran on" {
    // Escaped, so the decoded bytes live in the scratch and not in the body literal.
    const body = "{\"text\":\"\\u4f60\\u597d\\uff0c\\u4e16\\u754c\\u3002\",\"steps\":4,\"cfg\":1.5,\"rate\":1.25}";
    const p = parse(testScratch(), body, limits);
    try testing.expectEqual(Case.ok, p.case);
    clobberStack();
    try testing.expectEqualStrings("你好，世界。", p.body.text);
    try testing.expectEqual(@as(u32, 4), p.body.steps);
    try testing.expectEqual(@as(f32, 1.5), p.body.cfg);
    try testing.expectEqual(@as(f64, 1.25), p.body.rate);
}

/// Overwrites the stack where `parse`'s frame was, so text that still pointed into the parser's own buffer reads
/// the 0xAA.
noinline fn clobberStack() void {
    var junk: [1 << 20]u8 = undefined;
    @memset(&junk, 0xAA);
    std.mem.doNotOptimizeAway(&junk);
}

test "tts_bluemagpie_v2 request: the description goes by its three names, one at a time, within its bound" {
    for ([_][]const u8{ "description", "instruction", "instructions" }) |key| {
        var body_buf: [256]u8 = undefined;
        const body = std.fmt.bufPrint(&body_buf, "{{\"input\":\"x\",\"{s}\":\"\\u5e74\\u8f15\\u5973\\u6027\"}}", .{key}) catch unreachable;
        const p = parse(testScratch(), body, limits);
        try testing.expectEqual(Case.ok, p.case);
        try testing.expectEqualStrings("年輕女性", p.body.description.?);
    }
    try bad("{\"input\":\"x\",\"description\":\"a\",\"instruction\":\"b\"}", .two_descriptions, "instruction");
    try bad("{\"input\":\"x\",\"instructions\":\"a\",\"description\":\"b\"}", .two_descriptions, "instructions");
    try bad("{\"input\":\"x\",\"description\":3}", .bad_description, "description");
    try testing.expect(parse(testScratch(), "{\"input\":\"x\",\"description\":\"\"}", limits).body.description == null);
    var long_buf: [1024]u8 = undefined;
    @memset(&long_buf, 'a');
    var body_buf: [1200]u8 = undefined;
    const at_bound = std.fmt.bufPrint(&body_buf, "{{\"input\":\"x\",\"description\":\"{s}\"}}", .{long_buf[0..limits.description_code_points]}) catch unreachable;
    try testing.expectEqual(Case.ok, parse(testScratch(), at_bound, limits).case);
    const over = std.fmt.bufPrint(&body_buf, "{{\"input\":\"x\",\"description\":\"{s}\"}}", .{long_buf[0 .. limits.description_code_points + 1]}) catch unreachable;
    try bad(over, .bad_description, "description");
}

test "tts_bluemagpie_v2 request: an unknown key is refused by name" {
    try bad("{\"input\":\"x\",\"max_tokens\":12}", .unknown_key, "max_tokens");
}

test "tts_bluemagpie_v2 request: every key of the recording path is refused by name" {
    var body_buf: [256]u8 = undefined;
    for (unsupported_keys) |key| {
        const body = std.fmt.bufPrint(&body_buf, "{{\"input\":\"x\",\"{s}\":\"y\"}}", .{key}) catch unreachable;
        const p = parse(testScratch(), body, limits);
        try testing.expectEqual(Case.unsupported_field, p.case);
        try testing.expectEqualStrings(key, p.field);
    }
}

test "tts_bluemagpie_v2 request: speed must be 1 and the format must be wav" {
    try testing.expectEqual(Case.ok, parse(testScratch(), "{\"input\":\"x\",\"speed\":1,\"response_format\":\"wav\"}", limits).case);
    try testing.expectEqual(Case.ok, parse(testScratch(), "{\"input\":\"x\",\"speed\":1.0}", limits).case);
    try bad("{\"input\":\"x\",\"speed\":0.5}", .bad_speed, "speed");
    try bad("{\"input\":\"x\",\"speed\":\"1\"}", .bad_speed, "speed");
    try bad("{\"input\":\"x\",\"response_format\":\"mp3\"}", .bad_response_format, "response_format");
}

test "tts_bluemagpie_v2 request: seed and steps take their ranges" {
    try bad("{\"input\":\"x\",\"seed\":-1}", .bad_seed, "seed");
    try bad("{\"input\":\"x\",\"seed\":\"1\"}", .bad_seed, "seed");
    try bad("{\"input\":\"x\",\"seed\":1.5}", .bad_seed, "seed");
    try testing.expectEqual(@as(u64, 5), parse(testScratch(), "{\"input\":\"x\",\"seed\":5}", limits).body.seed);
    try bad("{\"input\":\"x\",\"steps\":0}", .bad_steps, "steps");
    try bad("{\"input\":\"x\",\"steps\":65}", .bad_steps, "steps");
    try bad("{\"input\":\"x\",\"steps\":2.5}", .bad_steps, "steps");
    try bad("{\"input\":\"x\",\"steps\":\"8\"}", .bad_steps, "steps");
    try testing.expectEqual(@as(u32, 1), parse(testScratch(), "{\"input\":\"x\",\"steps\":1}", limits).body.steps);
    try testing.expectEqual(@as(u32, 64), parse(testScratch(), "{\"input\":\"x\",\"steps\":64}", limits).body.steps);
}

test "tts_bluemagpie_v2 request: cfg is a number above 0, rate lies in its range" {
    try bad("{\"input\":\"x\",\"cfg\":0}", .bad_cfg, "cfg");
    try bad("{\"input\":\"x\",\"cfg\":-1}", .bad_cfg, "cfg");
    try bad("{\"input\":\"x\",\"cfg\":\"linear:2.5:1.1\"}", .bad_cfg, "cfg");
    try bad("{\"input\":\"x\",\"cfg\":1e300}", .bad_cfg, "cfg");
    try testing.expectEqual(@as(f32, 3), parse(testScratch(), "{\"input\":\"x\",\"cfg\":3}", limits).body.cfg);
    try bad("{\"input\":\"x\",\"rate\":0}", .bad_rate, "rate");
    try bad("{\"input\":\"x\",\"rate\":2.5}", .bad_rate, "rate");
    try bad("{\"input\":\"x\",\"rate\":\"1\"}", .bad_rate, "rate");
    try testing.expectEqual(@as(f64, 0.5), parse(testScratch(), "{\"input\":\"x\",\"rate\":0.5}", limits).body.rate);
    try testing.expectEqual(@as(f64, 2), parse(testScratch(), "{\"input\":\"x\",\"rate\":2}", limits).body.rate);
    // Bit for bit the float64 the reference parses, not the float32 nearest to it.
    try testing.expectEqual(@as(f64, 0.8), parse(testScratch(), "{\"input\":\"x\",\"rate\":0.8}", limits).body.rate);
    try testing.expectEqual(@as(f64, 3.3), parse(testScratch(), "{\"input\":\"x\",\"duration\":3.3}", limits).body.duration.?);
}

test "tts_bluemagpie_v2 request: max_chars is an integer from 1 to its bound" {
    try bad("{\"input\":\"x\",\"max_chars\":0}", .bad_chars, "max_chars");
    try bad("{\"input\":\"x\",\"max_chars\":-1}", .bad_chars, "max_chars");
    try bad("{\"input\":\"x\",\"max_chars\":201}", .bad_chars, "max_chars");
    try bad("{\"input\":\"x\",\"max_chars\":40.5}", .bad_chars, "max_chars");
    try testing.expectEqual(@as(u32, 1), parse(testScratch(), "{\"input\":\"x\",\"max_chars\":1}", limits).body.max_chars);
    try testing.expectEqual(@as(u32, 200), parse(testScratch(), "{\"input\":\"x\",\"max_chars\":200}", limits).body.max_chars);
}

test "tts_bluemagpie_v2 request: the voice source, the duration and the fit are checked by name" {
    try testing.expectEqual(VoiceSource.prior, parse(testScratch(), "{\"input\":\"x\",\"no_reference\":\"prior\"}", limits).body.voice_source);
    try testing.expectEqual(VoiceSource.none, parse(testScratch(), "{\"input\":\"x\",\"no_reference\":\"none\"}", limits).body.voice_source);
    try bad("{\"input\":\"x\",\"no_reference\":\"random\"}", .bad_voice_source, "no_reference");
    try bad("{\"input\":\"x\",\"no_reference\":1}", .bad_voice_source, "no_reference");
    try testing.expectEqual(@as(f64, 3), parse(testScratch(), "{\"input\":\"x\",\"duration\":3.0}", limits).body.duration.?);
    try bad("{\"input\":\"x\",\"duration\":0}", .bad_duration, "duration");
    try bad("{\"input\":\"x\",\"duration\":-2}", .bad_duration, "duration");
    try bad("{\"input\":\"x\",\"duration\":301}", .bad_duration, "duration");
    try testing.expectEqual(Fit.fill, parse(testScratch(), "{\"input\":\"x\",\"fit\":\"fill\"}", limits).body.fit);
    try testing.expectEqual(Fit.max, parse(testScratch(), "{\"input\":\"x\",\"fit\":\"max\"}", limits).body.fit);
    try bad("{\"input\":\"x\",\"fit\":\"stretch\"}", .bad_fit, "fit");
}

test "tts_bluemagpie_v2 request: tail guidance is SCALE:SECONDS or off, the end pause a number or off" {
    const t = parse(testScratch(), "{\"input\":\"x\",\"tail_guidance\":\"1.4:0.35\"}", limits);
    try testing.expectEqual(Case.ok, t.case);
    try testing.expectEqual(Tail{ .scale = 1.4, .seconds = 0.35 }, t.body.tail.?);
    try testing.expect(parse(testScratch(), "{\"input\":\"x\",\"tail_guidance\":\"OFF\"}", limits).body.tail == null);
    try testing.expect(parse(testScratch(), "{\"input\":\"x\",\"tail_guidance\":\"none\"}", limits).body.tail == null);
    try bad("{\"input\":\"x\",\"tail_guidance\":\"1.0\"}", .bad_tail, "tail_guidance");
    try bad("{\"input\":\"x\",\"tail_guidance\":\"0:0.2\"}", .bad_tail, "tail_guidance");
    try bad("{\"input\":\"x\",\"tail_guidance\":\"1.0:-1\"}", .bad_tail, "tail_guidance");
    try bad("{\"input\":\"x\",\"tail_guidance\":\"1.0:s\"}", .bad_tail, "tail_guidance");
    try bad("{\"input\":\"x\",\"tail_guidance\":1}", .bad_tail, "tail_guidance");
    try testing.expectEqual(@as(f64, 0.5), parse(testScratch(), "{\"input\":\"x\",\"end_pause\":0.5}", limits).body.end_pause.?);
    try testing.expectEqual(@as(f64, 0), parse(testScratch(), "{\"input\":\"x\",\"end_pause\":0}", limits).body.end_pause.?);
    try testing.expect(parse(testScratch(), "{\"input\":\"x\",\"end_pause\":\"off\"}", limits).body.end_pause == null);
    try bad("{\"input\":\"x\",\"end_pause\":-1}", .bad_end_pause, "end_pause");
    try bad("{\"input\":\"x\",\"end_pause\":\"0.5\"}", .bad_end_pause, "end_pause");
}

test "tts_bluemagpie_v2 request: the text is counted in code points and capped" {
    const a = testing.allocator;
    const unit = "字";
    const text = try a.alloc(u8, unit.len * (limits.text_code_points + 1));
    defer a.free(text);
    var body_buf: [8192]u8 = undefined;
    for (0..2) |over| {
        const n = limits.text_code_points + over;
        for (0..n) |i| @memcpy(text[i * unit.len ..][0..unit.len], unit);
        const body = std.fmt.bufPrint(&body_buf, "{{\"input\":\"{s}\"}}", .{text[0 .. n * unit.len]}) catch unreachable;
        const p = parse(testScratch(), body, limits);
        if (over == 0) try testing.expectEqual(Case.ok, p.case) else try bad(body, .text_too_long, "input");
    }
}

test "tts_bluemagpie_v2 request: missing or empty text is a bad body" {
    try testing.expectEqual(Case.missing_text, parse(testScratch(), "{}", limits).case);
    try bad("{\"text\":\"\"}", .bad_body, "text");
    try bad("{\"input\":\"\"}", .bad_body, "input");
    try bad("{\"input\":7}", .bad_body, "input");
    try testing.expectEqual(Case.not_an_object, parse(testScratch(), "[1,2]", limits).case);
    try testing.expectEqual(Case.not_an_object, parse(testScratch(), "\"x\"", limits).case);
    try testing.expectEqual(Case.bad_body, parse(testScratch(), "not json", limits).case);
    try testing.expectEqual(Case.duplicate_key, parse(testScratch(), "{\"input\":\"a\",\"input\":\"b\"}", limits).case);
}

test "tts_bluemagpie_v2 request: a body that fills the scratch is refused as too large, not as malformed" {
    const a = testing.allocator;
    const big = try a.alloc(u8, (300 << 10) + 24);
    defer a.free(big);
    const head = "{\"input\":\"";
    @memcpy(big[0..head.len], head);
    @memset(big[head.len .. big.len - 2], 'a');
    @memcpy(big[big.len - 2 ..], "\"}");
    try testing.expectEqual(Case.body_too_large, parse(testScratch(), big, limits).case);
}

test "tts_bluemagpie_v2 request: the host's routing keys are accepted and not read as text" {
    const p = parse(testScratch(), "{\"model\":\"x\",\"stream\":false,\"input\":\"hello\"}", limits);
    try testing.expectEqual(Case.ok, p.case);
    try testing.expectEqualStrings("hello", p.body.text);
}
