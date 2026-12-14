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
//! and the tables under `tables/` this file names, each a folder a module reads whole (except `phone_stats.json`):
//!
//!   pkuseg/       `meta.json` and the `seg/`, `postag/`, `unicode/` and `hanzi/` boards (`pkuseg.zig:624-676`)
//!   mandarin/     `dictionary.bin`, `pinyin.bin`, `stats.bin`, `memo.bin`, `unicode.bin`, `zhuyin.bin`,
//!                 `inventory.bin`, `pins.bin` and `simplify.json` (`frontend.loadMandarin`, `parseSimplify`)
//!   english/      `english.bin` (`english.Lexicon.load`)
//!   taiwanese/    `zh2tw.bin`, `han2tl.bin`, `tl_words.bin` and `kautian.ods` (`taiwanese.zig:988-997`)
//!   g2p_zh/       the G2P tables (`g2p_zh.Table.load`)
//!   phone_stats.json  the per-phone elasticity column (`prosody.py:48-50`, `engine.py:207`)
//!   rec/          `condition.json`: the release's recording condition, `Engine.set_rec('pristine')` over the 17
//!                 `REC_COLS` (`renderer-v5/engine.py:94,254-266`; `tools/pack_rec.py`), present exactly when the
//!                 renderer carries `flow.rec_in.*`
//!
//! A file no module opens is carried for provenance and never named here: `tables/taiwanese/tailo_syllables.json`,
//! `tables/taiwanese/tl_logdur.json`, every folder's `PROVENANCE.json`, and the tempo statistics (`logdur_v7.json`),
//! which no port reads because `engine.zig` never takes the tempo path (`request.zig` refuses `tempo`). `billLoad`
//! walks the folders, so those files are billed even though no code names them.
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
//!              "phone_stats": "tables/phone_stats.json", "rec": "tables/rec"},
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
//! request that needs an absent part by name. `tables.rec` is optional: a renderer with `flow.rec_in.*` is always
//! rendered under the reference's default `REC = 'pristine'` (it is an engine option there, not a request field), so
//! a pack with the input and no table is refused by name, and a table on a v4d renderer too (`engine.py:94,198`).
//! `voice.prior_guidance`/`prior_temperature` must be the reference's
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
    /// A pack whose renderer carries `flow.rec_in.*` must name the recording condition's table here
    /// (`renderer-v5/engine.py:94,198`); a v4d renderer has none and leaves it out.
    rec: ?[]const u8 = null,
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
            .rec = if (value(t, "rec") != null) try str(diag, a, t, "rec") else null,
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

/// `geometry.score_width` and `flow_width` size `billRequest`'s condition and flow terms, while the loaded weights
/// state those widths themselves (`score.Stack.width`, `flow.Geometry.width`). A `config.json` that states another
/// number would bill a lower bound for every request, so `load` compares them and refuses the pack by name
/// (`plugin.zig:loadPack`); `latent_dim` and `state_dim` are pinned to the reference's by `parseConfig` above.
pub fn checkGeometry(geo: Geometry, score_width: u64, flow_width: u64, diag: *Diag, a: std.mem.Allocator) Error!void {
    resetDiag(diag);
    if (score_width != geo.score_width)
        return fail(diag, a, error.UnsupportedGeometry, "geometry.score_width is {d} but the renderer's score output is {d} wide", .{ geo.score_width, score_width });
    if (flow_width != geo.flow_width)
        return fail(diag, a, error.UnsupportedGeometry, "geometry.flow_width is {d} but the renderer's flow is {d} wide", .{ geo.flow_width, flow_width });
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

/// The reference's two table sizes (`vocab.json` below): `build_system_v6`'s 614 renderer rows and `vocabulary_of`'s
/// 316 timing rows. A pack that states another size cannot be the release this engine was ported from: the rows are
/// addressed arithmetically (`taiwanese.zig:44-46`, `frontend_plan.zig:455-463`), so a short table is a wrong table.
pub const renderer_rows: u32 = 614;
pub const timing_rows: u32 = 316;

/// `vocab.json`: the two symbol tables, each a contiguous 0-based row map, names at most 64 bytes.
pub fn parseVocab(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!Vocabs {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => return fail(diag, a, error.BadConfig, "vocab.json names a symbol twice", .{}),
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
        const want: usize = if (std.mem.eql(u8, which, "renderer")) renderer_rows else timing_rows;
        if (items.count() != want)
            return fail(diag, a, error.UnsupportedGeometry, "vocab.json's {s} must hold the reference's {d} rows, not {d}", .{ which, want, items.count() });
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
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => return fail(diag, a, error.BadConfig, "phone_stats.json names a phone twice", .{}),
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
    // `duplicate_field_behavior` as in the other two parsers: a pair is an array, so an object anywhere in this file
    // is refused below, but a duplicated key must not be resolved by "the last one wins" anywhere in a pack.
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => return fail(diag, a, error.BadConfig, "simplify.json names a key twice", .{}),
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

// ── tables/rec: the recording condition ──

/// `condition.json` (`tools/pack_rec.py`): the recording condition `Engine.set_rec('pristine')` builds
/// (`renderer-v5/engine.py:94,254-266`), as `renderer-v6/model_v6.py:42-46` reads it. `flow.rec_mean` indexes the
/// reference's 17 `REC_COLS` (`model_v6.py:25-27`), so the parse pins the names and their order; a column the mask
/// leaves false carries the 0.0 `set_rec` writes there, never another value.
pub fn parseRec(a: std.mem.Allocator, json: []const u8, diag: *Diag) Error!plan.Rec {
    resetDiag(diag);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const root = std.json.parseFromSliceLeaky(std.json.Value, aa, json, .{ .duplicate_field_behavior = .@"error" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.DuplicateField => return fail(diag, a, error.BadConfig, "condition.json names a field twice", .{}),
        else => return fail(diag, a, error.BadConfig, "condition.json does not parse", .{}),
    };
    if (root != .object) return fail(diag, a, error.BadConfig, "condition.json must be an object", .{});
    const o = root.object;
    const preset = o.get("preset") orelse return fail(diag, a, error.MissingField, "condition.json has no preset", .{});
    if (preset != .string or preset.string.len == 0 or preset.string.len > 64)
        return fail(diag, a, error.BadConfig, "condition.json's preset must be a name of 1..64 bytes", .{});
    // The release renders with `REC = 'pristine'` (`engine.py:94`); a table of another preset would render the pack
    // differently from the reference this port was proved against.
    if (!std.mem.eql(u8, preset.string, plan.rec_preset))
        return fail(diag, a, error.UnsupportedValue, "condition.json's preset is {s}; the release's default is {s} (engine.py:94)", .{ preset.string, plan.rec_preset });
    const cols = o.get("columns") orelse return fail(diag, a, error.MissingField, "condition.json has no columns", .{});
    if (cols != .array or cols.array.items.len != plan.rec_cols)
        return fail(diag, a, error.UnsupportedGeometry, "condition.json's columns must be the reference's {d}", .{plan.rec_cols});
    for (cols.array.items, plan.rec_columns, 0..) |item, want, i| {
        if (item != .string or !std.mem.eql(u8, item.string, want))
            return fail(diag, a, error.BadConfig, "condition.json column {d} must be {s} (model_v6.py:25-27)", .{ i, want });
    }
    const vals = o.get("values") orelse return fail(diag, a, error.MissingField, "condition.json has no values", .{});
    const masks = o.get("mask") orelse return fail(diag, a, error.MissingField, "condition.json has no mask", .{});
    if (vals != .array or vals.array.items.len != plan.rec_cols or masks != .array or masks.array.items.len != plan.rec_cols)
        return fail(diag, a, error.UnsupportedGeometry, "condition.json's values and mask must be {d} numbers each", .{plan.rec_cols});
    var out: plan.Rec = .{ .values = undefined, .mask = undefined };
    var specified: u32 = 0;
    for (masks.array.items, 0..) |item, i| {
        const m: f64 = switch (item) {
            .integer => |x| @floatFromInt(x),
            .float => |x| x,
            else => return fail(diag, a, error.BadConfig, "condition.json's mask of {s} must be 0 or 1", .{plan.rec_columns[i]}),
        };
        if (m != 0 and m != 1) return fail(diag, a, error.BadConfig, "condition.json's mask of {s} must be 0 or 1", .{plan.rec_columns[i]});
        out.mask[i] = @floatCast(m);
        specified += @intFromFloat(m);
    }
    if (specified == 0) return fail(diag, a, error.UnsupportedValue, "condition.json's mask specifies no column: the flow would add nothing (model_v6.py:45)", .{});
    for (vals.array.items, 0..) |item, i| {
        const v: f64 = switch (item) {
            .integer => |x| @floatFromInt(x),
            .float => |x| x,
            else => return fail(diag, a, error.BadConfig, "condition.json's value of {s} must be a number", .{plan.rec_columns[i]}),
        };
        if (!std.math.isFinite(v) or @abs(v) > 1e4)
            return fail(diag, a, error.UnsupportedGeometry, "condition.json's value of {s} is not finite or past the reference's scale", .{plan.rec_columns[i]});
        // `set_rec` writes 0.0 where the mask is false (`model_v6.py:44`); another value would be a table that does
        // not state the vector the reference builds, even though the gate would hide it.
        if (out.mask[i] == 0 and v != 0) return fail(diag, a, error.UnsupportedValue, "condition.json sets {s} to {d} while its mask is 0; set_rec writes 0.0 for an unspecified column", .{ plan.rec_columns[i], v });
        out.values[i] = @floatCast(v);
    }
    return out;
}

/// `tables/<rec>/condition.json` through the pack's own reader. The table the converter writes is about 0.6 KiB; 4 KiB
/// is the bound a crafted one must stay inside.
pub fn loadRec(a: std.mem.Allocator, dir: *const abi.PackDir, path: []const u8, diag: *Diag) Error!plan.Rec {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const file = std.fmt.bufPrint(&pbuf, "{s}/condition.json", .{path}) catch return fail(diag, a, error.BadPath, "the recording table's path is too long", .{});
    var buf: [4 << 10]u8 = undefined;
    var why: abi.Verdict = .{};
    const body = dir.readFile(file, &buf, &why) orelse return fail(diag, a, error.BadConfig, "{s} does not read ({s})", .{ file, @tagName(why.code) });
    return parseRec(a, body, diag);
}

// ── caps and the bills ──

/// The route: synthesized speech, one voice, 16 kHz mono.
pub fn caps(_: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    out.* = .{ .routes = .{ .speech = true } };
}

/// The structures a load keeps above the pack's files, measured on the real pack (`/tmp/bm/v2/pack`,
/// 4,791,630,386 B of files): a release build that calls `plugin.table.load`, evaluates every weight with
/// `ops.touch`, and reads `getrusage(RUSAGE_SELF).maxrss` (Darwin, bytes) reached 3,995,222,016 B with every tensor
/// resident and 2,669,674,496 B without evaluating one, so the files cover both and this term is headroom; the same
/// probe with the earlier G2P reader (which copied the 38,615,011 B `model.fst` and the 5,137,194 B word table rather
/// than mapping them) reached 4,977,836,032..4,978,459,968 B, 186,205,646..186,828,238 B above the files (Apple
/// M1 Max, 64 GiB, macOS 26.6.1, 2026-12-13). 224 MiB is the upper bound over those measurements: what sits above the
/// files is the tokenizer's parsed form (23,521,340 B for a 9,356,673 B `tokenizer.json`), the sheet's `content.xml`
/// (70,267,959 B from a 4,473,888 B `.ods`), the segmenter's and the G2P table's indexes, and the symbol maps.
pub const structures: u64 = 224 << 20;

/// Every file the pack keeps, walked recursively: the weight files, the tokenizer and the two configs, the campplus
/// sidecar, and every table under `tables/` at any depth (`tables/pkuseg/seg/weights.bin` is three folders down,
/// `pkuseg.zig:652-677`), plus `structures`. A walk, not a list of names, so a converter that adds a shard is still
/// billed.
pub fn billLoad(dir: *const abi.PackDir, _: *const abi.Machine) callconv(.c) u64 {
    var total: u64 = 0;
    walk(dir, "", 0, &total) catch |err| {
        // The host reads 0 as "this pack costs nothing" and refuses such a bill, and a partial walk is a lower
        // bound on a pack whose files cannot be listed. `load` refuses this pack by name (`plugin.zig:loadPack`),
        // so no request ever runs against the number; meanwhile the answer is "more than the machine has".
        kit.log.err("[tts_bluemagpie_v2] bill_load: {s}", .{@errorName(err)});
        return std.math.maxInt(u64);
    };
    return total +| structures;
}

pub const Listing = error{
    /// A folder's listing does not fit the reader's buffer (`PackDir.list` answered `too_large`).
    ListingOverflow,
    /// A folder the parent listed does not read.
    ListingFailed,
    /// The tree nests deeper than any pack this family writes.
    TooDeep,
};

/// A pack's tables sit at most two folders below `tables/` (`tables/pkuseg/seg/`); the bound keeps a crafted tree
/// from choosing this walk's stack depth.
const max_depth = 4;

/// Every file the pack keeps, in bytes: `billLoad` reserves it, and `load` walks it once so a pack whose folders
/// the reader cannot list is refused by name before anything is allocated (`plugin.zig:loadPack`).
pub fn packBytes(dir: *const abi.PackDir) Listing!u64 {
    var total: u64 = 0;
    try walk(dir, "", 0, &total);
    return total;
}

/// `rel` ("" is the pack root) into `total` recursively, entry by entry, following the folder markers `list` writes.
fn walk(dir: *const abi.PackDir, rel: []const u8, depth: u8, total: *u64) Listing!void {
    if (depth > max_depth) return error.TooDeep;
    var buf: [8 * 1024]u8 = undefined;
    var len: usize = 0;
    const v = dir.list(dir.ctx, abi.Str.of(rel), &buf, buf.len, &len);
    if (!v.isOk()) return if (v.code == .too_large) error.ListingOverflow else error.ListingFailed;
    var rest = buf[0..len];
    while (rest.len != 0) {
        const end = std.mem.indexOfScalar(u8, rest, 0) orelse return error.ListingFailed;
        const name = rest[0..end];
        rest = rest[end + 1 ..];
        if (name.len == 0) continue;
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const sep = if (rel.len == 0) "" else "/";
        if (std.mem.endsWith(u8, name, "/")) {
            const child = std.fmt.bufPrint(&path, "{s}{s}{s}", .{ rel, sep, name[0 .. name.len - 1] }) catch
                return error.ListingOverflow;
            try walk(dir, child, depth + 1, total);
        } else {
            const file = std.fmt.bufPrint(&path, "{s}{s}{s}", .{ rel, sep, name }) catch return error.ListingOverflow;
            total.* +|= dir.fileBytes(file);
        }
    }
}

/// One request's whole peak above the load, as the scheduler reserves it: `engine.Bill`'s terms for the longest
/// chunk of the request, its assembled waveform, the front end's own arrays and the number reader's pass.
///
/// The body's own numbers bound the time line: `duration` is the output length, and without it 40 ticks (0.4 s) per
/// code point of text — measured on the tiny pack at 26 ticks per Mandarin character and 37 per spelled English
/// letter, so 40 covers both with the pauses. They do not bound the front end: `max_chars` splits the text, but
/// `splitSpans` never cuts inside a protected span (`control.zig:740-756`), so one `[X]{2.0}` attribute makes a
/// chunk as long as the text; the description and the Tâi-lô attributes are front-end work the caps do not see.
/// Both are sized from the raw text below, and the loaded pack's geometry is checked against its weights at load
/// (`checkGeometry`), so a `config.json` that understates a width cannot under-bill a pack that stays loaded.
pub fn billRequest(dir: *const abi.PackDir, _: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    return requestBill(hints(dir, body.slice()));
}

/// The bill `step` computes: the body's numbers and the two widths the engine kept at load, no directory. A request
/// body reaches this on every call, and the load context that a directory would come from is dead (`abi/media.zig:66`);
/// the request's own `dir` (`abi/media.zig:105`) is not read here because nothing else in it is needed.
pub fn billRequestBody(score_width: u32, flow_width: u32, body: abi.Str) u64 {
    var h = hintsBody(body.slice());
    h.score_width = score_width;
    h.flow_width = flow_width;
    return requestBill(h);
}

const Hints = struct {
    text_cp: u64 = 0,
    desc_cp: u64 = 0,
    max_chars: u64 = 60,
    chunks: u64 = 1,
    duration: ?f64 = null,
    score_width: u32 = 1024,
    flow_width: u32 = 1024,
};

/// The body's own numbers. No pack, no directory: `step` calls this at request time, and the load context it would
/// otherwise read through is dead by then (`abi/media.zig:66`).
fn hintsBody(body: []const u8) Hints {
    var buf: [64 << 10]u8 = undefined;
    const lim = request.Limits{};
    // A body that does not parse is reserved at the caps' maxima, one code point per chunk: the host reserves
    // before the plugin reads the body, and this bill is the reservation the refusal is judged against.
    var h = Hints{ .text_cp = lim.text_code_points, .desc_cp = lim.description_code_points, .max_chars = 1 };
    const parsed = request.parse(&buf, body, .{});
    if (parsed.case == .ok) {
        h.duration = parsed.body.duration;
        h.text_cp = std.unicode.utf8CountCodepoints(parsed.body.text) catch 0;
        h.max_chars = parsed.body.max_chars;
        if (parsed.body.description) |d| h.desc_cp = std.unicode.utf8CountCodepoints(d) catch 0;
    }
    // Every chunk holds at least one code point, so a text of `n` is at most `n` chunks; `max_chars` is where the
    // front end aims, so `2n/m+1` bounds the chunks an unprotected text makes.
    h.chunks = @min(2 * h.text_cp / @max(1, h.max_chars) + 1, 4096);
    return h;
}

/// `hintsBody` plus the pack's own widths, for the condition and flow terms: the converter reads them off the
/// checkpoints, and `plugin.zig` refuses a pack whose weights disagree. The host calls this with a directory of its
/// own while it reserves, so this path may read; the engine's request path may not (`billRequestBody`).
fn hints(dir: *const abi.PackDir, body: []const u8) Hints {
    var h = hintsBody(body);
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

/// What the machine grants one request: Metal's recommended working set, else the host RAM it reports. 0 = the host
/// stated neither, and a request is never refused on a number it did not give.
pub fn grant(m: *const abi.Machine) u64 {
    if (m.gpu_working_set != 0) return m.gpu_working_set;
    return m.ram_total;
}

fn requestBill(h: Hints) u64 {
    // The longest chunk is the whole text: a protected span can wrap it, and the text is what the front end reads.
    const text = h.text_cp;
    // Prompt tokens: a byte-level BPE emits at most one token per byte and a code point is at most four bytes, the
    // number reader rewrites a digit to one Chinese digit (three bytes, one code point, `frontend_plan.zig:412-420`)
    // and the English split adds one space per word of six letters or more (`frontend.zig:974-980`): five bytes,
    // hence five tokens, per code point. `renderPrompt` adds four special tokens.
    const l_text = 5 * text + 32;
    // The description is tokenized into every chunk's prompt beside that chunk's own text (`frontend.zig:365-380`).
    const l_desc = 4 * h.desc_cp + 8;
    const max_l = l_text + l_desc;
    // Units: a one-letter English word is at most seven letter-name phones, and a Tâi-lô syllable's parts are
    // disjoint pieces of its own bytes (`taiwanese.zig:196-243`), so a reading of any length yields at most one
    // phone per byte of it — eight per code point covers both, and the text's bytes cover a whole attribute.
    const max_u = 8 * text + 8;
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
    // The request's working set above the loaded model, measured through the host's own path (`measure-step`:
    // `table.load` then `table.step`, ReleaseFast, the real pack, Apple M1 Max 64 GiB, macOS 26.6.1, 2026-12-14;
    // MLX peak minus the active memory after load): 2,569,547,216 B at 1.10 s (你好, anchor), 2,508,903,077 at 0.98
    // (你好, prior), 4,321,914,984 at 8.30 (40 code points, one chunk), 4,409,853,128 at 12.38 (台×100, anchor),
    // 4,409,706,642 at 14.98 (台×100, prior), 5,575,775,183 at 87.08 (420 code points, seven chunks). It is a fixed
    // part every request pays and a part per audio second that saturates: 0.243 GB/s from 1 s to 8 s, 0.025 GB/s over
    // the 87 s request, so the two below are an upper bound of both.
    const fixed = 2_600_000_000;
    // The longest chunk's own audio, before rendering: `max_chars` code points at the time line's 40 ticks each. The
    // per-second figure is `measure-request`'s one-chunk curve (0.800 s 0.220 GB .. 14.680 s 3.547 GB, 0.242 GB/s,
    // flat in the step count in that tool: 2/8/30 steps at 3.08 s were 820.12/820.12/820.13 MB); 16,000 B per sample
    // is 1.76 GB/s, and the margin over the measurement is that 40 ticks per code point is 2x what the front end
    // produced for the texts above (8.30 s in 40 code points, 20.8 ticks each).
    const chunk_ticks: u64 = @min(ticks, 40 * h.max_chars + 40);
    const chunk_ws = 16_000 * chunk_ticks * 160;
    // What grows with the whole request: the watermark after its scope fix, 2,341 MB at 87 s in the run above while
    // the longest chunk held the rest, and 61.6 s in 20 chunks on `measure-render`; 2,000 B per sample (0.032 GB/s)
    // is that slope.
    const watermark = 2_000 * samples;
    const assembly = (samples + max_t * 320) * 4;
    // The front end keeps the prompt ids, the units and the markup per chunk: four bytes each, twice over for the
    // growing lists. The chunks' own tokens sum to the text's; the description's tokens repeat in every chunk.
    const frontend = (h.chunks * l_desc + l_text + max_u) * 4 * 2;
    // The number reader's pass (`frontend.zig:880-905`): a Barbet forward over a sentence's prompt (as many rows as
    // the whole text's tokens), four guard rows per integer run (at most one run per code point), and the encoded
    // ids and offsets of that prompt.
    const number_pass = l_text * 1536 * 4 + 4 * text * 1536 * 4 + l_text * (4 + 2 * @sizeOf(usize));
    return prompt_rows + unit_rows + conditions + latent + flow_constants + decode + fixed + chunk_ws +
        assembly + watermark + frontend + number_pass;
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
    // The recording table is optional: absent, the pack is a v4d (`engine.py:198`); named, it is checked like a path.
    try testing.expectEqual(@as(?[]const u8, null), cfg.tables.rec);
    const with_rec = try replace(testing.allocator, minimal, "\"phone_stats\":\"tables/phone_stats.json\"", "\"phone_stats\":\"tables/phone_stats.json\",\"rec\":\"tables/rec\"");
    defer testing.allocator.free(with_rec);
    var rc = try parseConfig(testing.allocator, with_rec, &d);
    defer rc.deinit();
    try testing.expectEqualStrings("tables/rec", rc.tables.rec.?);

    const cases = [_]struct { from: []const u8, to: []const u8, err: Error }{
        .{ .from = "\"score_width\":768", .to = "\"score_width\":0", .err = error.UnsupportedGeometry },
        .{ .from = "\"latent_dim\":32", .to = "\"latent_dim\":33", .err = error.UnsupportedGeometry },
        .{ .from = "\"state_dim\":1536", .to = "\"state_dim\":1024", .err = error.UnsupportedGeometry },
        .{ .from = "\"timing_heads\":4", .to = "\"timing_heads\":0", .err = error.UnsupportedGeometry },
        .{ .from = "\"anchor\":false", .to = "\"anchor\":true", .err = error.UnsupportedValue },
        .{ .from = "\"english\":true", .to = "\"english\":1", .err = error.BadConfig },
        .{ .from = "\"renderer\":\"renderer.safetensors\"", .to = "\"renderer\":\"../x\"", .err = error.BadPath },
        .{ .from = "\"prior_guidance\":2.0", .to = "\"prior_guidance\":3.0", .err = error.UnsupportedValue },
        .{ .from = "\"phone_stats\":\"tables/phone_stats.json\"", .to = "\"phone_stats\":\"tables/phone_stats.json\",\"rec\":\"../rec\"", .err = error.BadPath },
        .{ .from = "\"phone_stats\":\"tables/phone_stats.json\"", .to = "\"phone_stats\":\"tables/phone_stats.json\",\"rec\":1", .err = error.BadConfig },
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

/// A `vocab.json` holding the two tables of `renderer` and `timing` rows, contiguous and 0-based, `<silence>` at
/// row 0. The other names are `r<row>` and `t<row>`: the parser reads the row from the value.
fn vocabJson(a: std.mem.Allocator, renderer: u32, timing: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"renderer\":{\"<silence>\":0");
    var i: u32 = 1;
    while (i < renderer) : (i += 1) try out.print(a, ",\"r{d}\":{d}", .{ i, i });
    try out.appendSlice(a, "},\"timing\":{");
    i = 0;
    while (i < timing) : (i += 1) try out.print(a, "{s}\"t{d}\":{d}", .{ if (i == 0) "" else ",", i, i });
    try out.appendSlice(a, "}}");
    return out.toOwnedSlice(a);
}

test "tts_bluemagpie_v2 config: the vocabularies are contiguous and the reference's own two sizes" {
    var d: Diag = .{};
    defer d.deinit();
    const json = try vocabJson(testing.allocator, renderer_rows, timing_rows);
    defer testing.allocator.free(json);
    var v = try parseVocab(testing.allocator, json, &d);
    defer v.deinit();
    try testing.expectEqual(@as(u32, 0), v.renderer.get("<silence>").?);
    try testing.expectEqual(renderer_rows, v.renderer.count());
    try testing.expectEqual(timing_rows, v.timing.count());

    // A table of another size is a pack from another release: `taiwanese.zig` addresses the sandhi rows by
    // arithmetic, so 613 renderer rows or 317 timing rows would read the wrong tensor (`vocab.json` above).
    const short = try vocabJson(testing.allocator, renderer_rows - 1, timing_rows);
    defer testing.allocator.free(short);
    try testing.expectError(error.UnsupportedGeometry, parseVocab(testing.allocator, short, &d));
    try testing.expect(std.mem.indexOf(u8, d.message, "614") != null);
    const long = try vocabJson(testing.allocator, renderer_rows, timing_rows + 1);
    defer testing.allocator.free(long);
    try testing.expectError(error.UnsupportedGeometry, parseVocab(testing.allocator, long, &d));
    try testing.expect(std.mem.indexOf(u8, d.message, "316") != null);

    // Contiguity, duplicates and the silence row are still refused, at the reference's size.
    const dup = try replace(testing.allocator, json, "\"r1\":1", "\"r1\":0");
    defer testing.allocator.free(dup);
    try testing.expectError(error.BadConfig, parseVocab(testing.allocator, dup, &d));
    const hole = try replace(testing.allocator, json, "\"r1\":1", "\"r1\":4095");
    defer testing.allocator.free(hole);
    try testing.expectError(error.UnsupportedGeometry, parseVocab(testing.allocator, hole, &d));
    const quiet = try replace(testing.allocator, json, "\"<silence>\":0", "\"quiet\":0");
    defer testing.allocator.free(quiet);
    try testing.expectError(error.BadConfig, parseVocab(testing.allocator, quiet, &d));
    const twice = try replace(testing.allocator, json, "\"t0\":0", "\"t0\":0,\"t0\":0");
    defer testing.allocator.free(twice);
    try testing.expectError(error.BadConfig, parseVocab(testing.allocator, twice, &d));
}

test "tts_bluemagpie_v2 config: the elasticity column is clipped, and a row or a name twice is refused" {
    var d: Diag = .{};
    defer d.deinit();
    var e = try parseElasticity(testing.allocator, "{\"phones\":{\"a\":[1.9,0.5,2.4,10],\"b\":[1.9,0.5,0.1,10]}}", &d);
    defer e.deinit();
    try testing.expectEqual(@as(f32, 1.5), e.map.get("a").?);
    try testing.expectEqual(@as(f32, 0.4), e.map.get("b").?);
    try testing.expectError(error.BadConfig, parseElasticity(testing.allocator, "{\"phones\":{\"a\":[1,2]}}", &d));
    try testing.expectError(error.MissingField, parseElasticity(testing.allocator, "{}", &d));
    // `use_last` would let a pack state an elasticity twice and hide which one the engine uses.
    try testing.expectError(error.BadConfig, parseElasticity(testing.allocator, "{\"phones\":{\"a\":[1.9,0.5,2.4,10],\"a\":[1.9,0.5,0.9,10]}}", &d));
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

/// The release's `pristine` vector as `tools/pack_rec.py` writes it: `Engine.set_rec('pristine')` over the 17
/// `REC_COLS`, the columns it does not name at NaN -> 0.0 with mask 0 (`engine.py:94,254-266`).
const rec_json =
    \\{"preset":"pristine",
    \\ "columns":["utmos","sig","bak","ovrl","floor","b4_8","b6_8","f0_med","f0_sd","f0_final","f0_slope",
    \\            "peak_sd","e_sd","hnr","bgm","happy","angry"],
    \\ "values":[3.9,3.75,4.25,3.55,-60,-18.6,-24.694,0,0,0,0,0,0,0,0,0,0],
    \\ "mask":[1,1,1,1,1,1,1,0,0,0,0,0,0,0,1,0,0]}
;

test "tts_bluemagpie_v2 config: the recording condition is the release's pristine vector or a named refusal" {
    var d: Diag = .{};
    defer d.deinit();
    const r = try parseRec(testing.allocator, rec_json, &d);
    try testing.expectEqual(@as(f32, 3.9), r.values[0]);
    try testing.expectEqual(@as(f32, -60.0), r.values[4]);
    try testing.expectEqual(@as(f32, 0.0), r.values[7]);
    // `pristine` names the recording columns (utmos..b6_8) and `bgm` (index 14); the delivery and the two emotions
    // are unspecified (`engine.py:94`, `tables/rec_presets.json`).
    try testing.expectEqual(@as(f32, 0.0), r.mask[7]);
    try testing.expectEqual(@as(f32, 1.0), r.mask[14]);

    const cases = [_]struct { from: []const u8, to: []const u8, err: Error }{
        .{ .from = "\"preset\":\"pristine\"", .to = "\"preset\":\"studio\"", .err = error.UnsupportedValue },
        .{ .from = "\"sig\",\"bak\"", .to = "\"bak\",\"sig\"", .err = error.BadConfig },
        .{ .from = ",\"angry\"]", .to = "]", .err = error.UnsupportedGeometry },
        .{ .from = "\"mask\":[1,1", .to = "\"mask\":[2,1", .err = error.BadConfig },
        .{ .from = "\"values\":[3.9,3.75,4.25,3.55,-60,-18.6,-24.694,0,", .to = "\"values\":[3.9,3.75,4.25,3.55,-60,-18.6,-24.694,0.5,", .err = error.UnsupportedValue },
        .{ .from = "\"mask\":[1,1,1,1,1,1,1,0,0,0,0,0,0,0,1,0,0]", .to = "\"mask\":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]", .err = error.UnsupportedValue },
        .{ .from = "\"values\":", .to = "\"valx\":", .err = error.MissingField },
    };
    for (cases) |case| {
        const json = try replace(testing.allocator, rec_json, case.from, case.to);
        defer testing.allocator.free(json);
        d.deinit();
        try testing.expectError(case.err, parseRec(testing.allocator, json, &d));
        try testing.expect(d.message.len != 0);
    }
}

test "tts_bluemagpie_v2 config: the recording table is read through the pack's reader, and past 4 KiB is refused" {
    const files = [_]kit.sdk.fixture.File{
        .{ .name = "tables/rec/condition.json", .bytes = rec_json },
    };
    var mem: kit.sdk.fixture.MemDir = undefined;
    const dir = memPack(&files, &mem);
    var d: Diag = .{};
    defer d.deinit();
    const r = try loadRec(testing.allocator, &dir, "tables/rec", &d);
    try testing.expectEqual(@as(f32, 3.75), r.values[1]);
    try testing.expectError(error.BadConfig, loadRec(testing.allocator, &dir, "tables/none", &d));
    try testing.expect(std.mem.indexOf(u8, d.message, "does not read") != null);

    const big = try testing.allocator.alloc(u8, 5 << 10);
    defer testing.allocator.free(big);
    @memset(big, 'x');
    const grown = [_]kit.sdk.fixture.File{.{ .name = "tables/rec/condition.json", .bytes = big }};
    var mem2: kit.sdk.fixture.MemDir = undefined;
    const dir2 = memPack(&grown, &mem2);
    try testing.expectError(error.BadConfig, loadRec(testing.allocator, &dir2, "tables/rec", &d));
    try testing.expect(std.mem.indexOf(u8, d.message, "too_large") != null);
}

/// A `PackDir` over a few named files, for the bill tests: the kit's in-memory reader, MLX-free.
fn memPack(files: []const kit.sdk.fixture.File, mem: *kit.sdk.fixture.MemDir) abi.PackDir {
    mem.* = .{ .files = files };
    return mem.packDir();
}

/// `c` repeated `n` times, a test pack's file body.
fn fill(comptime c: u8, comptime n: usize) []const u8 {
    return comptime blk: {
        const arr: [n]u8 = @splat(c);
        break :blk &arr;
    };
}

/// `s` repeated `n` times, caller frees.
fn repeatAlloc(a: std.mem.Allocator, s: []const u8, n: usize) ![]u8 {
    const out = try a.alloc(u8, s.len * n);
    for (0..n) |i| @memcpy(out[i * s.len ..][0..s.len], s);
    return out;
}

test "tts_bluemagpie_v2 config: the load bill walks every folder, so a nested table is billed" {
    const files = [_]kit.sdk.fixture.File{
        .{ .name = "renderer.safetensors", .bytes = fill('x', 100) },
        .{ .name = "config.json", .bytes = minimal },
        .{ .name = "tables/phone_stats.json", .bytes = fill('y', 10) },
        // `pkuseg.Segmenter.load` reads `tables/pkuseg/seg/weights.bin`, three folders down; a one-level walk billed
        // none of these (`config.zig:501-521` before this test).
        .{ .name = "tables/pkuseg/seg/weights.bin", .bytes = fill('z', 1000) },
        .{ .name = "tables/pkuseg/seg/dict.bin", .bytes = fill('w', 500) },
        .{ .name = "tables/mandarin/dictionary.bin", .bytes = fill('v', 50) },
        .{ .name = "tables/rec/condition.json", .bytes = fill('r', 700) },
    };
    var mem: kit.sdk.fixture.MemDir = undefined;
    const dir = memPack(&files, &mem);
    var machine: abi.Machine = .{};
    try testing.expectEqual(@as(u64, 100 + minimal.len + 10 + 1000 + 500 + 50 + 700) + structures, billLoad(&dir, &machine));
}

test "tts_bluemagpie_v2 config: a folder whose listing the reader cannot hold is refused, never billed at zero" {
    // 700 names of 15 bytes are past the reader's 8 KiB listing bound (`walk`), and the host reads a zero bill as
    // "this pack costs nothing" (`conformance.zig:650`): the answer is "more than the machine has".
    var names: [700][]u8 = undefined;
    var files: [700]kit.sdk.fixture.File = undefined;
    for (&files, 0..) |*f, i| {
        names[i] = try std.fmt.allocPrint(testing.allocator, "tables/x/file_{d:0>6}.bin", .{i});
        f.* = .{ .name = names[i], .bytes = "q" };
    }
    defer for (names) |n| testing.allocator.free(n);
    var mem: kit.sdk.fixture.MemDir = undefined;
    const dir = memPack(&files, &mem);
    var machine: abi.Machine = .{};
    try testing.expectEqual(std.math.maxInt(u64), billLoad(&dir, &machine));
    var total: u64 = 0;
    try testing.expectError(error.ListingOverflow, walk(&dir, "tables/x", 0, &total));
}

test "tts_bluemagpie_v2 config: the bill's geometry is the weights' own, or the pack is refused" {
    var d: Diag = .{};
    defer d.deinit();
    const geo = Geometry{ .score_width = 768, .flow_width = 1024, .latent_dim = 32, .state_dim = 1536 };
    try checkGeometry(geo, 768, 1024, &d, testing.allocator);
    try testing.expectEqual(@as(usize, 0), d.message.len);
    // `config.zig:305-310` accepts any width in 1..8192, so a config stating 1 passed the bound and under-billed
    // every request against the weights' 768 (`plugin.zig` now refuses it at load).
    try testing.expectError(error.UnsupportedGeometry, checkGeometry(geo, 1, 1024, &d, testing.allocator));
    try testing.expect(std.mem.indexOf(u8, d.message, "768") != null);
    try testing.expectError(error.UnsupportedGeometry, checkGeometry(geo, 768, 1, &d, testing.allocator));
    try testing.expect(std.mem.indexOf(u8, d.message, "1024") != null);
}

test "tts_bluemagpie_v2 config: the request bill covers a protected span of the whole text" {
    // `[X×990]{2.0}` with `max_chars: 1` is one 997-code-point chunk: `splitSpans` never cuts inside a protected
    // span (`control.zig:740-756`). Sizing that chunk from `max_chars` billed L=40 and U=16 — 245,760 bytes of
    // prompt states against the 990 phones' 6,082,560, and 196,608 bytes of unit rows against twice that — while a
    // short `duration` keeps the timeline from hiding the shortfall.
    const xs = try repeatAlloc(testing.allocator, "X", 990);
    defer testing.allocator.free(xs);
    const body = try std.fmt.allocPrint(testing.allocator, "{{\"text\":\"[{s}]{{2.0}}\",\"max_chars\":1,\"duration\":3}}", .{xs});
    defer testing.allocator.free(body);
    const files = [_]kit.sdk.fixture.File{.{ .name = "config.json", .bytes = minimal }};
    var mem: kit.sdk.fixture.MemDir = undefined;
    const dir = memPack(&files, &mem);
    var machine: abi.Machine = .{};
    const bill = billRequest(&dir, &machine, abi.Str.of(body));
    try testing.expect(bill >= 990 * 1536 * 4 + 2 * 990 * 1536 * 4);
}

test "tts_bluemagpie_v2 config: the worst request the caps allow is billed to the formulas" {
    // The caps' maxima: 1000 code points of text wrapping one Tâi-lô attribute, a 200-code-point description,
    // `max_chars: 1` (the most chunks) and `duration: 300` (the longest timeline).
    const head = "[";
    const tail = "]{台羅:";
    const tl = try repeatAlloc(testing.allocator, "tshiang8 ", 11);
    defer testing.allocator.free(tl);
    const han = try repeatAlloc(testing.allocator, "台", 894);
    defer testing.allocator.free(han);
    const text = try std.mem.concat(testing.allocator, u8, &.{ head, han, tail, tl, "}" });
    defer testing.allocator.free(text);
    try testing.expectEqual(@as(usize, 1000), try std.unicode.utf8CountCodepoints(text));
    const desc = try repeatAlloc(testing.allocator, "低", 200);
    defer testing.allocator.free(desc);
    const body = try std.fmt.allocPrint(testing.allocator, "{{\"text\":\"{s}\",\"description\":\"{s}\",\"max_chars\":1,\"duration\":300}}", .{ text, desc });
    defer testing.allocator.free(body);

    const files = [_]kit.sdk.fixture.File{.{ .name = "config.json", .bytes = minimal }};
    var mem: kit.sdk.fixture.MemDir = undefined;
    const dir = memPack(&files, &mem);
    var machine: abi.Machine = .{};
    const bill = billRequest(&dir, &machine, abi.Str.of(body));

    // The formulas of `requestBill`, in bytes, with this body's numbers: the longest chunk is all 1000 code points,
    // its prompt is 5 tokens per code point (`barbet_plan.renderPrompt`'s template adds four special tokens) plus
    // the description's 4 per code point, its units 8 per code point, and 2001 chunks of one code point each.
    const cp: u64 = 1000;
    const l_text: u64 = 5 * cp + 32;
    const l_desc: u64 = 4 * 200 + 8;
    const max_l: u64 = l_text + l_desc;
    const max_u: u64 = 8 * cp + 8;
    const max_t: u64 = 30000 / 2 + 2;
    const samples: u64 = 300 * 16000;
    const chunks: u64 = 2 * cp + 1;
    // The fixed part, then the longest chunk the caps give at `max_chars: 1`.
    const chunk_ticks: u64 = 40 * 1 + 40;
    const expected = max_l * 1536 * 4 +
        2 * max_u * 1536 * 4 +
        4 * max_t * 768 * 4 +
        6 * max_t * 32 * 4 +
        2 * max_t * 1024 * 4 +
        2 * max_t * 320 * 4 + 2 * max_t * 3072 * 4 +
        2_600_000_000 +
        16_000 * chunk_ticks * 160 +
        (samples + max_t * 320) * 4 +
        2_000 * samples +
        (chunks * l_desc + l_text + max_u) * 4 * 2 +
        l_text * 1536 * 4 + 4 * cp * 1536 * 4 + l_text * (4 + 2 * @sizeOf(usize));
    try testing.expectEqual(expected, bill);
    // The parts the caps do not bound: the number reader's pass over the sentence (its Barbet forward is a whole
    // prompt) and the description's tokens in each of the 2001 chunks.
    try testing.expect(bill >= l_text * 1536 * 4 and bill >= chunks * l_desc * 4);
}
test "tts_bluemagpie_v2 config: a 420-code-point request fits the machine and the sampler's steps do not bill" {
    // The measured trap: `body_ws` was 14,000 B x steps x sample, so 30 steps at a 420-code-point text billed 309 GB
    // against this machine's 62,259 MiB grant and was refused although `measure-step` rendered it at 5.58 GB. The
    // sampler's per-step evaluation made the working set flat in `steps` (2/8/30 steps at 3.08 s: 820.12/820.12/
    // 820.13 MB on `measure-request`), so the bill must not read the body's steps at all.
    const text = try repeatAlloc(testing.allocator, "台", 420);
    defer testing.allocator.free(text);
    const at = struct {
        fn bill(t: []const u8, steps: u32) !u64 {
            const body = try std.fmt.allocPrint(testing.allocator, "{{\"text\":\"{s}\",\"steps\":{d}}}", .{ t, steps });
            defer testing.allocator.free(body);
            const files = [_]kit.sdk.fixture.File{.{ .name = "config.json", .bytes = minimal }};
            var mem: kit.sdk.fixture.MemDir = undefined;
            const dir = memPack(&files, &mem);
            var machine: abi.Machine = .{};
            return billRequest(&dir, &machine, abi.Str.of(body));
        }
    }.bill;
    const many = try at(text, 30);
    const eight = try at(text, 8);
    try testing.expect(many < 62_259 << 20);
    // Under 1%: the per-chunk and per-sample terms carry no step count, so the difference is the caps' rounding only.
    try testing.expect(many <= eight + eight / 100);
}

test "tts_bluemagpie_v2 config: the grant is the working set, else the host RAM, and never invented" {
    try testing.expectEqual(@as(u64, 48 << 30), grant(&.{ .gpu_working_set = 48 << 30, .ram_total = 64 << 30 }));
    try testing.expectEqual(@as(u64, 64 << 30), grant(&.{ .ram_total = 64 << 30 }));
    try testing.expectEqual(@as(u64, 0), grant(&.{}));
}
