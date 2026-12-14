//! `tts_bluemagpie_v2` claims, caps, both bills, and the pack's `config.json` and `vocab.json`: MLX-free, so
//! discovery and admission run them with no device and no model.
//!
//! # The pack
//!
//! `model_type` is `bluemagpie_tts_v2`; the pack is incomplete until `renderer.safetensors` lands. Every weight file
//! keeps the reference's own state-dict keys per namespace:
//!
//!   renderer.safetensors  the renderer flow and the score encoder (`renderer-v6/model_v6.py`'s `ema` keys:
//!                         `score.*`, `microtiming.*`, `bridge.*`, `flow.*`)
//!   base.safetensors      the frozen base parts the renderer reuses (`base/frozen_parts.pt`'s keys)
//!   codec.safetensors     the semantic VAE decoder (`decoder.*`, `codec32_semantic_vae.pt`)
//!   timing.safetensors    the timing model (`timing_speech.pt`: `phone.weight`, `encoder.layers.*`, ...)
//!   voice.safetensors     the voice prior (`voice_prior.pt`)
//!   watermark.safetensors the AudioSeal generator (`watermark/generator.pth`, unchanged)
//!   heads.safetensors     the letter-to-phone net and the number head (`g2p_en.pt`, `number_reading_head.pt`,
//!                         plus the head's `mean`/`sd` statistics)
//!   model.safetensors     the public Barbet release, unchanged, with `tokenizer.json` beside it
//!   campplus.safetensors  the CAM++ speaker encoder (ONNX initializers, unchanged names) and its `.json` sidecar
//!                         (the geometry the weights no longer state; `tools/onnx_to_safetensors.py`)
//!
//! and the tables under `tables/`: `pkuseg/` (the segmenter), `mandarin/` (the MFA dictionary and lookups),
//! `english/english.bin`, `taiwanese/`, `g2p_zh/`, and `phone_stats.json` (the per-phone elasticity column,
//! `prosody.py:48-50`). `logdur_v7.json` (the tempo statistics) is copied for completeness; no ported module reads
//! it yet, because `engine.zig` never takes the tempo path (`request.zig` refuses `tempo`).
//!
//! # `config.json`
//!
//! What the modules need at load and the weights do not state, every field read with a bound here:
//!
//! ```
//! {
//!   "model_type": "bluemagpie_tts_v2",
//!   "weights": {"renderer": "...", "base": "...", "codec": "...", "timing": "...", "voice": "...",
//!               "watermark": "...", "heads": "...", "barbet": "model.safetensors",
//!               "campplus": "...", "campplus_sidecar": "...", "tokenizer": "tokenizer.json",
//!               "vocab": "vocab.json"},
//!   "geometry": {"score_width": 768, "flow_width": 1024, "latent_dim": 32, "state_dim": 1536},
//!   "timing_heads": 4,
//!   "decode_centered_past": true,
//!   "anchor": false,
//!   "english": true,
//!   "split_words": true,
//!   "number_head": true,
//!   "g2p_head": true,
//!   "tables": {"pkuseg": "tables/pkuseg", "mandarin": "tables/mandarin", "english": "tables/english",
//!              "taiwanese": "tables/taiwanese", "g2p_zh": "tables/g2p_zh",
//!              "phone_stats": "tables/phone_stats.json"},
//!   "voice": {"prior_guidance": 2.0, "prior_temperature": 0.6}
//! }
//! ```
//!
//! `geometry.score_width` is the conditioner's condition width (`engine.py:180`, the renderer's score output) and
//! `flow_width` the flow's hidden width; both are read off the checkpoint by the converter and only size this
//! file's request bill (`engine.zig` reads them off the tensors themselves). `timing_heads` is the timing model's
//! attention head count (a `nn.TransformerEncoderLayer` does not store it, `engine.zig` takes it). `anchor` must be
//! false: the released renderer is trained without word anchors, and the anchored layout is not ported.
//! `english`/`split_words`/`number_head`/`g2p_head` say which optional parts the pack carries; the plugin refuses a
//! request that needs an absent part by name. `voice.prior_guidance`/`prior_temperature` must be the reference's
//! `PRIOR_GUIDANCE`/`PRIOR_TEMPERATURE` (`engine.py:103`), which `engine.zig` pins; a pack that states another
//! value is refused rather than silently rendered differently.
//!
//! # `vocab.json`
//!
//! `{"renderer": {"<symbol>": row, ...}, "timing": {"<symbol>": row, ...}}`: the renderer's 614 rows
//! (`build_system_v6`'s `<silence>`, the 140 base phones, `en_*`, `en_*1`, `nan_u000`..`nan_u419`) and the timing
//! model's 316 (`vocabulary_of`, no `nan_u` sandhi rows), each a contiguous 0-based mapping.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const plan = @import("engine_plan.zig");
const request = @import("request.zig");

pub const plugin = kit.sdk.Plugin{
    .name = "tts_bluemagpie_v2",
    .kind = .media,
    .claims = &model_types,
    .gate_models = &.{},
};

pub const model_types = [_][]const u8{"bluemagpie_tts_v2"};

/// `model_type` is the converter's key, so a pack is claimed by type alone: nothing built in serves this family,
/// and a foreign pack with the same type would be refused at parse by its missing fields.
pub const claims = kit.sdk.mediaClaimsByType(&model_types);

/// The file whose presence makes the pack complete; every other file is checked at load.
pub const required_file = "renderer.safetensors";

// The files whose MLX-free tests run under `zig build test`, whose root this file is. That test binary links
// nothing but libSystem, so a file listed here must not reach MLX from any of its tests.
comptime {
    _ = @import("fixture.zig");
    _ = @import("request.zig");
    _ = @import("decode_plan.zig");
    _ = @import("score_plan.zig");
    _ = @import("voice_plan.zig");
    _ = @import("barbet_plan.zig");
    _ = @import("flow_plan.zig");
    _ = @import("timing_plan.zig");
    _ = @import("watermark_plan.zig");
    _ = @import("heads_plan.zig");
    _ = @import("control.zig");
    _ = @import("pkuseg.zig");
    _ = @import("taiwanese.zig");
    _ = @import("english.zig");
    _ = @import("tokens_plan.zig");
    _ = @import("tokens.zig");
    _ = @import("engine_plan.zig");
    _ = @import("mandarin.zig");
    _ = @import("g2p_zh.zig");
    _ = @import("frontend_plan.zig");
}

pub const sample_rate = 16000;

pub const Geometry = struct {
    score_width: u32,
    flow_width: u32,
    latent_dim: u32,
    state_dim: u32,
};

pub const Voices = struct {
    prior_guidance: f32,
    prior_temperature: f32,
};

pub const Tables = struct {
    pkuseg: []const u8,
    mandarin: []const u8,
    english: []const u8,
    taiwanese: []const u8,
    g2p_zh: []const u8,
    phone_stats: []const u8,
};

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    renderer: []const u8,
    base: []const u8,
    codec: []const u8,
    timing: []const u8,
    voice: []const u8,
    watermark: []const u8,
    heads: []const u8,
    barbet: []const u8,
    campplus: []const u8,
    campplus_sidecar: []const u8,
    tokenizer: []const u8,
    vocab: []const u8,
    geometry: Geometry = .{ .score_width = 0, .flow_width = 0, .latent_dim = 0, .state_dim = 0 },
    timing_heads: u32,
    decode_centered_past: bool,
    anchor: bool,
    english: bool,
    split_words: bool,
    number_head: bool,
    g2p_head: bool,
    tables: Tables,
    voices: Voices,

    pub fn deinit(self: *Config) void {
        self.arena.deinit();
    }
};

pub const Diag = struct {
    /// The JSON path of the field the parse refused, e.g. `geometry.score_width`.
    field: []const u8 = "",
    message: []u8 = &.{},
    a: std.mem.Allocator = undefined,

    pub fn deinit(self: *Diag) void {
        if (self.message.len != 0) self.a.free(self.message);
        self.message = &.{};
    }
};

pub const Error = error{
    OutOfMemory,
    /// `config.json` is not a JSON object, or a field has the wrong type.
    BadConfig,
    /// A field the loader needs is absent.
    MissingField,
    /// A path field is absolute, empty, or climbs out of the pack.
    BadPath,
    /// A numeric field is outside the range the engine runs.
    UnsupportedGeometry,
    /// A value the converter must copy from the reference disagrees with it.
    UnsupportedValue,
};

/// A parse's entry: the previous refusal is let go, so one caller may reuse a Diag.
fn resetDiag(diag: ?*Diag) void {
    if (diag) |d| {
        if (d.message.len != 0) d.a.free(d.message);
        d.message = &.{};
        d.field = "";
    }
}

fn fail(diag: ?*Diag, a: std.mem.Allocator, err: Error, comptime fmt: []const u8, args: anytype) Error {
    if (diag) |d| {
        // A caller that reuses one Diag across fields keeps only the last message.
        if (d.message.len != 0) d.a.free(d.message);
        d.a = a;
        d.message = std.fmt.allocPrint(a, fmt, args) catch &.{};
    }
    return err;
}

fn value(o: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    return o.get(name);
}

fn str(diag: ?*Diag, a: std.mem.Allocator, o: std.json.ObjectMap, name: []const u8) Error![]const u8 {
    const v = value(o, name) orelse return fail(diag, a, error.MissingField, "{s} is missing", .{name});
    if (v != .string) return fail(diag, a, error.BadConfig, "{s} must be a string", .{name});
    const s = v.string;
    if (s.len == 0 or s.len > 4096) return fail(diag, a, error.BadPath, "{s} must be a non-empty path of at most 4096 bytes", .{name});
    if (s[0] == '/' or std.mem.indexOf(u8, s, "..") != null) return fail(diag, a, error.BadPath, "{s} must be a path inside the pack", .{name});
    return s;
}

fn object(diag: ?*Diag, a: std.mem.Allocator, o: std.json.ObjectMap, name: []const u8) Error!std.json.ObjectMap {
    const v = value(o, name) orelse return fail(diag, a, error.MissingField, "{s} is missing", .{name});
    return switch (v) {
        .object => |m| m,
        else => fail(diag, a, error.BadConfig, "{s} must be an object", .{name}),
    };
}

fn flag(diag: ?*Diag, a: std.mem.Allocator, o: std.json.ObjectMap, name: []const u8) Error!bool {
    const v = value(o, name) orelse return fail(diag, a, error.MissingField, "{s} is missing", .{name});
    return switch (v) {
        .bool => |b| b,
        else => fail(diag, a, error.BadConfig, "{s} must be true or false", .{name}),
    };
}

fn uint(diag: ?*Diag, a: std.mem.Allocator, o: std.json.ObjectMap, name: []const u8, lo: u32, hi: u32) Error!u32 {
    const v = value(o, name) orelse return fail(diag, a, error.MissingField, "{s} is missing", .{name});
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return fail(diag, a, error.BadConfig, "{s} must be a number", .{name}),
    };
    if (!std.math.isFinite(x) or x != @floor(x) or x < @as(f64, @floatFromInt(lo)) or x > @as(f64, @floatFromInt(hi)))
        return fail(diag, a, error.UnsupportedGeometry, "{s} must be an integer in {d}..{d}", .{ name, lo, hi });
    return @intFromFloat(x);
}

fn float(diag: ?*Diag, a: std.mem.Allocator, o: std.json.ObjectMap, name: []const u8, lo: f32, hi: f32) Error!f32 {
    const v = value(o, name) orelse return fail(diag, a, error.MissingField, "{s} is missing", .{name});
    const x: f64 = switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => return fail(diag, a, error.BadConfig, "{s} must be a number", .{name}),
    };
    if (!std.math.isFinite(x) or x < lo or x > hi)
        return fail(diag, a, error.UnsupportedGeometry, "{s} must lie in {d}..{d}", .{ name, lo, hi });
    return @floatCast(x);
}

/// The reference's own voice defaults (`engine.py:103`), which `engine.zig` pins.
pub const prior_guidance: f32 = plan.PRIOR_GUIDANCE;
pub const prior_temperature: f32 = plan.PRIOR_TEMPERATURE;

/// `config.json` into `Config`, which owns an arena with every string; every field is bounded.
pub fn parseConfig(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!Config {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(diag, a, error.BadConfig, "config.json does not parse", .{}),
    };
    if (root != .object) return fail(diag, a, error.BadConfig, "config.json must be an object", .{});
    const o = root.object;

    const mt = str(diag, a, o, "model_type") catch |err| return err;
    if (!std.mem.eql(u8, mt, "bluemagpie_tts_v2")) return fail(diag, a, error.BadConfig, "model_type must be bluemagpie_tts_v2", .{});
    const w = object(diag, a, o, "weights") catch |err| return err;
    const g = object(diag, a, o, "geometry") catch |err| return err;
    const t = object(diag, a, o, "tables") catch |err| return err;
    const v = object(diag, a, o, "voice") catch |err| return err;

    var cfg = Config{
        .arena = undefined,
        .renderer = try str(diag, a, w, "renderer"),
        .base = try str(diag, a, w, "base"),
        .codec = try str(diag, a, w, "codec"),
        .timing = try str(diag, a, w, "timing"),
        .voice = try str(diag, a, w, "voice"),
        .watermark = try str(diag, a, w, "watermark"),
        .heads = try str(diag, a, w, "heads"),
        .barbet = try str(diag, a, w, "barbet"),
        .campplus = try str(diag, a, w, "campplus"),
        .campplus_sidecar = try str(diag, a, w, "campplus_sidecar"),
        .tokenizer = try str(diag, a, w, "tokenizer"),
        .vocab = try str(diag, a, w, "vocab"),
        .geometry = .{
            .score_width = try uint(diag, a, g, "score_width", 1, 8192),
            .flow_width = try uint(diag, a, g, "flow_width", 1, 8192),
            .latent_dim = try uint(diag, a, g, "latent_dim", 1, 256),
            .state_dim = try uint(diag, a, g, "state_dim", 256, 8192),
        },
        .timing_heads = try uint(diag, a, o, "timing_heads", 1, 64),
        .decode_centered_past = try flag(diag, a, o, "decode_centered_past"),
        .anchor = try flag(diag, a, o, "anchor"),
        .english = try flag(diag, a, o, "english"),
        .split_words = try flag(diag, a, o, "split_words"),
        .number_head = try flag(diag, a, o, "number_head"),
        .g2p_head = try flag(diag, a, o, "g2p_head"),
        .tables = .{
            .pkuseg = try str(diag, a, t, "pkuseg"),
            .mandarin = try str(diag, a, t, "mandarin"),
            .english = try str(diag, a, t, "english"),
            .taiwanese = try str(diag, a, t, "taiwanese"),
            .g2p_zh = try str(diag, a, t, "g2p_zh"),
            .phone_stats = try str(diag, a, t, "phone_stats"),
        },
        .voices = .{
            .prior_guidance = try float(diag, a, v, "prior_guidance", 0.1, 10),
            .prior_temperature = try float(diag, a, v, "prior_temperature", 0.01, 5),
        },
    };
    if (cfg.geometry.state_dim != 1536) return fail(diag, a, error.UnsupportedGeometry, "geometry.state_dim must be 1536 (the frozen text model's width)", .{});
    if (cfg.geometry.latent_dim != 32) return fail(diag, a, error.UnsupportedGeometry, "geometry.latent_dim must be 32 (the flow's latent width)", .{});
    if (cfg.anchor) return fail(diag, a, error.UnsupportedValue, "anchor must be false: the anchored layout is not ported (engine.py:776-778)", .{});
    if (cfg.voices.prior_guidance != prior_guidance or cfg.voices.prior_temperature != prior_temperature)
        return fail(diag, a, error.UnsupportedValue, "voice must state the reference's prior guidance {d} and temperature {d}", .{ prior_guidance, prior_temperature });
    cfg.arena = arena;
    return cfg;
}

// ── vocab.json ──

pub const Vocabs = struct {
    arena: std.heap.ArenaAllocator,
    renderer: plan.Vocab,
    timing: plan.Vocab,

    pub fn deinit(self: *Vocabs) void {
        self.renderer.deinit(self.arena.allocator());
        self.timing.deinit(self.arena.allocator());
        self.arena.deinit();
    }
};

/// `vocab.json`: the two symbol tables, each a contiguous 0-based row map, names at most 64 bytes.
pub fn parseVocab(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!Vocabs {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(diag, a, error.BadConfig, "vocab.json does not parse", .{}),
    };
    if (root != .object) return fail(diag, a, error.BadConfig, "vocab.json must be an object", .{});
    var out = Vocabs{ .arena = undefined, .renderer = .empty, .timing = .empty };
    inline for ([_][]const u8{ "renderer", "timing" }) |which| {
        const v = root.object.get(which) orelse return fail(diag, a, error.MissingField, "{s} is missing from vocab.json", .{which});
        if (v != .object) return fail(diag, a, error.BadConfig, "vocab.json's {s} must be an object", .{which});
        var map: plan.Vocab = .empty;
        errdefer map.deinit(aa);
        const items = v.object;
        if (items.count() == 0 or items.count() > 4096) return fail(diag, a, error.UnsupportedGeometry, "vocab.json's {s} must hold 1..4096 symbols", .{which});
        var seen = try aa.alloc(bool, items.count());
        @memset(seen, false);
        var it = items.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            const rowv = e.value_ptr.*;
            if (name.len == 0 or name.len > 64) return fail(diag, a, error.BadConfig, "vocab.json {s}: a symbol name must be 1..64 bytes", .{which});
            const row: u32 = switch (rowv) {
                .integer => |i| if (i >= 0 and i < @as(i64, @intCast(items.count()))) @intCast(i) else return fail(diag, a, error.UnsupportedGeometry, "vocab.json {s}: row of {s} outside 0..{d}", .{ which, name, items.count() - 1 }),
                else => return fail(diag, a, error.BadConfig, "vocab.json {s}: row of {s} must be an integer", .{ which, name }),
            };
            if (seen[row]) return fail(diag, a, error.BadConfig, "vocab.json {s}: row {d} is used twice", .{ which, row });
            seen[row] = true;
            try map.put(aa, name, row);
        }
        var got: u32 = 0;
        for (seen) |s| got += @intFromBool(s);
        if (got != items.count()) return fail(diag, a, error.BadConfig, "vocab.json {s}: rows are not contiguous", .{which});
        if (std.mem.eql(u8, which, "renderer")) {
            if (map.get("<silence>") == null) return fail(diag, a, error.BadConfig, "vocab.json renderer: <silence> is missing", .{});
            out.renderer = map;
        } else out.timing = map;
    }
    out.arena = arena;
    return out;
}

// ── phone_stats.json ──

pub const Elasticity = struct {
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(f32),

    pub fn deinit(self: *Elasticity) void {
        self.arena.deinit();
    }
};

/// `prosody.phone_stats()`'s elasticity column (`prosody.py:48-50`): the third number of each row, clipped to
/// `0.4..1.5`; a symbol the table lacks is 1.0 at the call site (`engine.py:207`).
pub fn parseElasticity(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!Elasticity {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(diag, a, error.BadConfig, "phone_stats.json does not parse", .{}),
    };
    if (root != .object) return fail(diag, a, error.BadConfig, "phone_stats.json must be an object", .{});
    const phones = root.object.get("phones") orelse return fail(diag, a, error.MissingField, "phone_stats.json has no phones", .{});
    if (phones != .object) return fail(diag, a, error.BadConfig, "phone_stats.json's phones must be an object", .{});
    var out = Elasticity{ .arena = undefined, .map = .empty };
    var it = phones.object.iterator();
    while (it.next()) |e| {
        const row = e.value_ptr.*;
        if (row != .array or row.array.items.len < 3 or row.array.items.len > 8)
            return fail(diag, a, error.BadConfig, "phone_stats row of {s} must hold 3..8 numbers", .{e.key_ptr.*});
        const x: f64 = switch (row.array.items[2]) {
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => return fail(diag, a, error.BadConfig, "phone_stats row of {s}: elasticity must be a number", .{e.key_ptr.*}),
        };
        if (!std.math.isFinite(x)) return fail(diag, a, error.BadConfig, "phone_stats row of {s}: elasticity is not finite", .{e.key_ptr.*});
        const clipped: f32 = @floatCast(std.math.clamp(x, 0.4, 1.5));
        try out.map.put(aa, e.key_ptr.*, clipped);
    }
    out.arena = arena;
    return out;
}

// ── simplify.json ──

pub const Simplify = struct {
    arena: std.heap.ArenaAllocator,
    pairs: []const [2]u21,

    pub fn deinit(self: *Simplify) void {
        self.arena.deinit();
    }
};

/// hanziconv's traditional->simplified map, one codepoint each (`charmap.py:20-30`): `[[trad, simp], ...]` sorted by
/// `trad`, which `mandarin.Simplify.validate` re-checks at load.
pub fn parseSimplify(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!Simplify {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return fail(diag, a, error.BadConfig, "simplify.json does not parse", .{}),
    };
    if (root != .array) return fail(diag, a, error.BadConfig, "simplify.json must be an array of pairs", .{});
    const items = root.array.items;
    if (items.len == 0 or items.len > 1 << 20) return fail(diag, a, error.UnsupportedGeometry, "simplify.json must hold 1..1048576 pairs", .{});
    const pairs = arena.allocator().alloc([2]u21, items.len) catch return error.OutOfMemory;
    for (items, pairs, 0..) |item, *dst, i| {
        if (item != .array or item.array.items.len != 2) return fail(diag, a, error.BadConfig, "simplify.json pair {d} must be [trad, simp]", .{i});
        inline for (0..2) |k| {
            const v = item.array.items[k];
            const cp: i64 = switch (v) {
                .integer => |x| x,
                else => return fail(diag, a, error.BadConfig, "simplify.json pair {d} must be two integers", .{i}),
            };
            if (cp <= 0 or cp > 0x10FFFF) return fail(diag, a, error.BadConfig, "simplify.json pair {d}: not a codepoint", .{i});
            dst[k] = @intCast(cp);
        }
        if (i != 0 and pairs[i - 1][0] >= dst[0]) return fail(diag, a, error.BadConfig, "simplify.json is not sorted by the traditional codepoint", .{});
    }
    return .{ .arena = arena, .pairs = pairs };
}

// ── caps and the bills ──

/// The route: synthesized speech, one voice, 16 kHz mono.
pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true } };
}

/// Every file the pack keeps: the weight files, the tokenizer and the two configs, the campplus sidecar, and every
/// table under `tables/`. Plus `headroom`, the loaded structures' own bytes (documented beside it).
pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    return packBytes(dir);
}

/// The pack's bytes by walking its root and `tables/` (one level below it: `tables/<lang>/<file>`), plus the
/// plugins' bookkeeping. A walk, not a list of names, so a converter that adds a shard is still billed.
fn packBytes(dir: *const abi.PackDir) u64 {
    var total: u64 = 0;
    var root_buf: [8 * 1024]u8 = undefined;
    var root = dir.entries("", &root_buf) orelse return 0;
    while (root.next()) |name| {
        if (std.mem.endsWith(u8, name, "/")) {
            const folder = name[0 .. name.len - 1];
            if (std.mem.eql(u8, folder, "tables")) {
                var mid_buf: [8 * 1024]u8 = undefined;
                var mid = dir.entries(folder, &mid_buf) orelse continue;
                while (mid.next()) |inner| {
                    if (!std.mem.endsWith(u8, inner, "/")) {
                        total +|= fileUnder(dir, folder, inner);
                        continue;
                    }
                    var leaf_buf: [8 * 1024]u8 = undefined;
                    var leaf = dir.entries(inner[0 .. inner.len - 1], &leaf_buf) orelse continue;
                    while (leaf.next()) |leaf_name| {
                        if (std.mem.endsWith(u8, leaf_name, "/")) continue;
                        total +|= fileUnder(dir, inner[0 .. inner.len - 1], leaf_name);
                    }
                }
            }
            continue;
        }
        total +|= dir.fileBytes(name);
    }
    return total;
}

fn fileUnder(dir: *const abi.PackDir, folder: []const u8, name: []const u8) u64 {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    return dir.fileBytes(std.fmt.bufPrint(&buf, "{s}/{s}", .{ folder, name }) catch return 0);
}

/// One request's whole peak above the load, as the scheduler reserves it: `engine.Bill`'s terms for the longest
/// chunk of the request, its assembled waveform, and the front end's own arrays.
///
/// The body's own numbers bound the rest: `max_chars` the chunk length, `duration` the output length, and without
/// it 40 ticks (0.4 s) per code point of text — measured on the tiny pack at 26 ticks per Mandarin character and
/// 37 per spelled English letter, so 40 covers both with the pauses. The token bound is four tokens per code point
/// (a byte-level BPE never produces more) plus the role prefix; units eight per code point (a one-letter English
/// word is at most seven letter-name phones). The geometry's widths come from the pack's `config.json`, which the
/// converter reads off the checkpoints, so the bill needs no device and no weights.
pub fn billRequest(dir: *const abi.PackDir, _: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    return requestBill(hints(dir, body.slice()));
}

const Hints = struct {
    text_cp: u64 = 0,
    per_chunk_cp: u64 = 60,
    chunks: u64 = 1,
    duration: ?f64 = null,
    score_width: u32 = 1024,
    flow_width: u32 = 1024,
};

fn hints(dir: *const abi.PackDir, body: []const u8) Hints {
    var buf: [64 << 10]u8 = undefined;
    var h = Hints{};
    // The caps bound a body that does not parse: the host refuses it before allocating anything, and this bill is
    // the reservation the refusal is judged against.
    const lim = request.Limits{};
    h.text_cp = lim.text_code_points;
    h.per_chunk_cp = lim.max_chars;
    const parsed = request.parse(&buf, body, .{});
    if (parsed.case == .ok) {
        h.duration = parsed.body.duration;
        h.text_cp = std.unicode.utf8CountCodepoints(parsed.body.text) catch 0;
        h.per_chunk_cp = parsed.body.max_chars;
    }
    // Two neighbouring pieces are at most `max_chars` each, so a text of `n` code points is at most `2n/m+1` chunks.
    h.chunks = @min(2 * h.text_cp / @max(1, h.per_chunk_cp) + 1, 4096);
    // The pack's widths, for the condition and flow terms: the converter reads them off the checkpoints.
    var cbuf: [64 << 10]u8 = undefined;
    var why: abi.Verdict = .{};
    if (dir.readFile("config.json", &cbuf, &why)) |json| {
        var diag: Diag = .{};
        defer diag.deinit();
        if (parseConfig(std.heap.c_allocator, json, &diag)) |cfg| {
            h.score_width = cfg.geometry.score_width;
            h.flow_width = cfg.geometry.flow_width;
            var owned = cfg;
            owned.deinit();
        } else |_| {}
    }
    return h;
}

fn requestBill(h: Hints) u64 {
    const max_l: u64 = 4 * (h.per_chunk_cp + 1) + 32;
    const max_u: u64 = 8 * (h.per_chunk_cp + 1);
    const ticks: u64 = if (h.duration) |d| @intFromFloat(d * 100 + 0.5) else 40 * h.text_cp + 40;
    const max_t: u64 = ticks / 2 + 2;
    const samples: u64 = @max(ticks * 160, if (h.duration) |d| @as(u64, @intFromFloat(d * 16000 + 0.5)) else 0);
    const C: u64 = h.score_width;
    const W: u64 = h.flow_width;
    const prompt_rows = max_l * 1536 * 4;
    const unit_rows = 2 * max_u * 1536 * 4;
    const conditions = 4 * max_t * C * 4;
    const latent = 6 * max_t * 32 * 4;
    const flow_constants = 2 * max_t * W * 4;
    const decode = 2 * max_t * 320 * 4 + 2 * max_t * 3072 * 4;
    const assembly = (samples + max_t * 320) * 4;
    // The front end keeps the prompt ids, the units and the markup per chunk: four bytes each, twice over for the
    // growing lists.
    const frontend = h.chunks * (max_l + max_u) * 4 * 2;
    return prompt_rows + unit_rows + conditions + latent + flow_constants + decode + assembly + frontend;
}

// ── tests ──

const testing = std.testing;

const minimal =
    \\{"model_type":"bluemagpie_tts_v2",
    \\ "weights":{"renderer":"renderer.safetensors","base":"base.safetensors","codec":"codec.safetensors",
    \\  "timing":"timing.safetensors","voice":"voice.safetensors","watermark":"watermark.safetensors",
    \\  "heads":"heads.safetensors","barbet":"model.safetensors","campplus":"campplus.safetensors",
    \\  "campplus_sidecar":"campplus.json","tokenizer":"tokenizer.json","vocab":"vocab.json"},
    \\ "geometry":{"score_width":768,"flow_width":1024,"latent_dim":32,"state_dim":1536},
    \\ "timing_heads":4,"decode_centered_past":true,"anchor":false,"english":true,"split_words":true,
    \\ "number_head":true,"g2p_head":true,
    \\ "tables":{"pkuseg":"tables/pkuseg","mandarin":"tables/mandarin","english":"tables/english",
    \\  "taiwanese":"tables/taiwanese","g2p_zh":"tables/g2p_zh","phone_stats":"tables/phone_stats.json"},
    \\ "voice":{"prior_guidance":2.0,"prior_temperature":0.6}}
;

test "tts_bluemagpie_v2 config: the pack's fields parse, and every out-of-bound field is refused by name" {
    var d: Diag = .{};
    defer d.deinit();
    var cfg = try parseConfig(testing.allocator, minimal, &d);
    defer cfg.deinit();
    try testing.expectEqualStrings("renderer.safetensors", cfg.renderer);
    try testing.expectEqual(@as(u32, 768), cfg.geometry.score_width);
    try testing.expectEqual(@as(u32, 4), cfg.timing_heads);
    try testing.expect(cfg.english and cfg.number_head and !cfg.anchor);

    const cases = [_]struct { from: []const u8, to: []const u8, err: Error }{
        .{ .from = "\"score_width\":768", .to = "\"score_width\":0", .err = error.UnsupportedGeometry },
        .{ .from = "\"latent_dim\":32", .to = "\"latent_dim\":33", .err = error.UnsupportedGeometry },
        .{ .from = "\"state_dim\":1536", .to = "\"state_dim\":1024", .err = error.UnsupportedGeometry },
        .{ .from = "\"timing_heads\":4", .to = "\"timing_heads\":0", .err = error.UnsupportedGeometry },
        .{ .from = "\"anchor\":false", .to = "\"anchor\":true", .err = error.UnsupportedValue },
        .{ .from = "\"english\":true", .to = "\"english\":1", .err = error.BadConfig },
        .{ .from = "\"renderer\":\"renderer.safetensors\"", .to = "\"renderer\":\"../x\"", .err = error.BadPath },
        .{ .from = "\"prior_guidance\":2.0", .to = "\"prior_guidance\":3.0", .err = error.UnsupportedValue },
    };
    for (cases) |case| {
        const json = try replace(testing.allocator, minimal, case.from, case.to);
        defer testing.allocator.free(json);
        d.deinit();
        try testing.expectError(case.err, parseConfig(testing.allocator, json, &d));
        try testing.expect(d.message.len != 0);
    }
    var missing: Diag = .{};
    defer missing.deinit();
    const without = try replace(testing.allocator, minimal, "\"timing_heads\":4,", "");
    defer testing.allocator.free(without);
    try testing.expectError(error.MissingField, parseConfig(testing.allocator, without, &missing));
    try testing.expectEqualStrings("timing_heads is missing", missing.message);
}

fn replace(a: std.mem.Allocator, s: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, s, from) orelse return error.BadTest;
    return std.mem.concat(a, u8, &.{ s[0..at], to, s[at + from.len ..] });
}

test "tts_bluemagpie_v2 config: the vocabularies are contiguous, and a hole or a duplicate is refused" {
    var d: Diag = .{};
    defer d.deinit();
    var v = try parseVocab(testing.allocator,
        \\{"renderer":{"<silence>":1,"a":0},"timing":{"a":0,"b":1}}
    , &d);
    defer v.deinit();
    try testing.expectEqual(@as(u32, 1), v.renderer.get("<silence>").?);
    try testing.expectEqual(@as(u32, 1), v.timing.get("b").?);

    try testing.expectError(error.BadConfig, parseVocab(testing.allocator,
        \\{"renderer":{"<silence>":0,"a":0},"timing":{"a":0}}
    , &d));
    try testing.expectError(error.UnsupportedGeometry, parseVocab(testing.allocator,
        \\{"renderer":{"<silence>":0},"timing":{"a":5}}
    , &d));
    try testing.expectError(error.BadConfig, parseVocab(testing.allocator,
        \\{"renderer":{"a":0},"timing":{"a":0}}
    , &d));
}

test "tts_bluemagpie_v2 config: the elasticity column is clipped, and a malformed row is refused" {
    var d: Diag = .{};
    defer d.deinit();
    var e = try parseElasticity(testing.allocator, "{\"phones\":{\"a\":[1.9,0.5,2.4,10],\"b\":[1.9,0.5,0.1,10]}}", &d);
    defer e.deinit();
    try testing.expectEqual(@as(f32, 1.5), e.map.get("a").?);
    try testing.expectEqual(@as(f32, 0.4), e.map.get("b").?);
    try testing.expectError(error.BadConfig, parseElasticity(testing.allocator, "{\"phones\":{\"a\":[1,2]}}", &d));
    try testing.expectError(error.MissingField, parseElasticity(testing.allocator, "{}", &d));
}

test "tts_bluemagpie_v2 config: the simplify map must be sorted and bounded" {
    var d: Diag = .{};
    defer d.deinit();
    var s = try parseSimplify(testing.allocator, "[[13427,13383],[13850,13838]]", &d);
    defer s.deinit();
    try testing.expectEqual(@as(u21, 13383), s.pairs[0][1]);
    try testing.expectError(error.BadConfig, parseSimplify(testing.allocator, "[[13850,1],[13427,13383]]", &d));
    try testing.expectError(error.BadConfig, parseSimplify(testing.allocator, "[[0,1]]", &d));
    try testing.expectError(error.BadConfig, parseSimplify(testing.allocator, "{\"a\":1}", &d));
}

test "tts_bluemagpie_v2 config: the request bill grows with the text, the duration and the steps" {
    const short = requestBill(.{ .text_cp = 4, .per_chunk_cp = 60, .chunks = 1 });
    const long = requestBill(.{ .text_cp = 400, .per_chunk_cp = 60, .chunks = 14 });
    try testing.expect(long > short);
    const timed = requestBill(.{ .text_cp = 4, .per_chunk_cp = 60, .chunks = 1, .duration = 2.0 });
    try testing.expect(timed > 0 and short > 0);
}
