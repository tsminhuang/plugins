//! Barbet, the frozen text encoder BlueMagpie V2 conditions on: 29 pre-norm layers at 1536 wide — global GQA
//! attention on 22 of them and a Mamba2 mixer on 3,7,…,27 — then one RMSNorm, `[L, 1536]` in f32. Encoder only:
//! one full forward over the prompt with no cache, which is all V2 executes
//! (`renderer-v5/engine.py:268-273`: `model.model(ids, attention_mask=ones, use_cache=False).last_hidden_state[0].float()`;
//! an all-ones mask is dropped, `modeling_barbet.py:1348-1352`). `lm_head` is tied and never called.
//!
//! `sliding_window_size: 8192` is dead in this release. `config.json` lists every non-Mamba layer in
//! `global_attention_layers` (0..28 minus 3,7,…,27), so `BarbetConfig.layer_type` (`configuration_barbet.py:191-198`)
//! never returns `sliding_attention`; the attention modules are built with `sliding_window=False` →
//! `self.sliding_window_size = None` (`modeling_barbet.py:493`), and the prefill mask is plain causal
//! (`modeling_barbet.py:796-810`). No length makes the window apply.
//!
//! Numerics: the shipped checkpoint is bf16 except `model.layers.{3..27 step 4}.mixer.{A_log,D}` in f32
//! (`checkpoint_adapter.py:33-36`, `_keep_in_fp32_modules_strict` at `modeling_barbet.py:1261`), and V2 loads and
//! keeps it that way (`barbet_speech/config.py:44,208-212`, `engine.py:224`). Activations are bf16; every RMSNorm,
//! the attention softmax and the SSM recurrence run in f32, as `BarbetRMSNorm` upcasts (`modeling_barbet.py:339-342`)
//! and as the scan reads `A_log`, `D` and `dt_bias` f32 (`modeling_barbet.py:1042-1064`).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const plan = @import("barbet_plan.zig");

pub const Error = ops.Error || error{
    /// A layout this file does not serve (never a fallback).
    UnsupportedGeometry,
    BadShape,
    TooLong,
    /// A tensor name longer than this file's 96-byte buffer, which the release's names never are.
    NoSpaceLeft,
};

// The release's geometry: `config.json`, pinned by `checkpoint_adapter.py:25-32`.
const hidden = 1536;
const layers = 29;
const ff = 5120;
const heads = 16;
const kv_heads = 2;
const head_dim = 128;
const vocab = 114944;
const rms_eps: f32 = 1e-6;
const rope_theta: f32 = 1e7;
const m_inner = hidden * 2; // mamba_expand
const m_heads = m_inner / head_dim; // 24
const m_groups = kv_heads; // 2
const m_group_size = m_inner / m_groups; // 1536
const m_state = 64;
const m_conv = 4;
const m_eps: f32 = 1e-5;

/// The longest prompt this encoder takes. V2 cuts text into chunks of at most 60 characters
/// (`renderer-v5/engine.py:1017`), so a real prompt sits far below; the cap is here because the scan is one graph
/// slice per position.
pub const max_tokens: u32 = 4096;

const Kind = enum { attn, mamba };

const Shape = struct { suffix: []const u8, dims: []const c_int, f32: bool = false };

/// The tensors every layer carries, whatever its mixer.
const layer_shapes = [_]Shape{
    .{ .suffix = ".input_layernorm.weight", .dims = &.{hidden} },
    .{ .suffix = ".post_attention_layernorm.weight", .dims = &.{hidden} },
    .{ .suffix = ".mlp.gate_proj.weight", .dims = &.{ ff, hidden } },
    .{ .suffix = ".mlp.up_proj.weight", .dims = &.{ ff, hidden } },
    .{ .suffix = ".mlp.down_proj.weight", .dims = &.{ hidden, ff } },
};

/// `BarbetAttention` (`modeling_barbet.py:485-505`).
const attn_shapes = [_]Shape{
    .{ .suffix = ".q_proj.weight", .dims = &.{ heads * head_dim, hidden } },
    .{ .suffix = ".k_proj.weight", .dims = &.{ kv_heads * head_dim, hidden } },
    .{ .suffix = ".v_proj.weight", .dims = &.{ kv_heads * head_dim, hidden } },
    .{ .suffix = ".o_proj.weight", .dims = &.{ hidden, heads * head_dim } },
    .{ .suffix = ".q_norm.weight", .dims = &.{head_dim} },
    .{ .suffix = ".k_norm.weight", .dims = &.{head_dim} },
};

/// `BarbetMambaMixer` (`modeling_barbet.py:902-956`). `A_log` and `D` are the release's 336 f32 values; `dt_bias`
/// ships bf16 and the scan reads it in f32 (`modeling_barbet.py:1063`).
const mamba_shapes = [_]Shape{
    .{ .suffix = ".in_proj_z.weight", .dims = &.{ m_inner, hidden } },
    .{ .suffix = ".in_proj_x.weight", .dims = &.{ m_inner, hidden } },
    .{ .suffix = ".in_proj_b.weight", .dims = &.{ m_groups * m_state, hidden } },
    .{ .suffix = ".in_proj_c.weight", .dims = &.{ m_groups * m_state, hidden } },
    .{ .suffix = ".in_proj_dt.weight", .dims = &.{ m_heads, hidden } },
    .{ .suffix = ".out_proj.weight", .dims = &.{ hidden, m_inner } },
    .{ .suffix = ".norm.weight", .dims = &.{m_inner} },
    .{ .suffix = ".conv_x.weight", .dims = &.{ m_inner, 1, m_conv } },
    .{ .suffix = ".conv_x.bias", .dims = &.{m_inner} },
    .{ .suffix = ".conv_b.weight", .dims = &.{ m_groups * m_state, 1, m_conv } },
    .{ .suffix = ".conv_b.bias", .dims = &.{m_groups * m_state} },
    .{ .suffix = ".conv_c.weight", .dims = &.{ m_groups * m_state, 1, m_conv } },
    .{ .suffix = ".conv_c.bias", .dims = &.{m_groups * m_state} },
    .{ .suffix = ".A_log", .dims = &.{m_heads}, .f32 = true },
    .{ .suffix = ".D", .dims = &.{m_heads}, .f32 = true },
    .{ .suffix = ".dt_bias", .dims = &.{m_heads} },
};

/// The released checkpoint, borrowed from the kit's weight map under its own state-dict names, never copied.
/// `init` validates every tensor once, so a foreign or quantised pack is refused by name at load.
pub const Barbet = struct {
    w: *const ops.Weights,
    kinds: [layers]Kind,

    pub fn init(w: *const ops.Weights) Error!Barbet {
        var self = Barbet{ .w = w, .kinds = @splat(.attn) };
        try self.check("model.embed_tokens.weight", &.{ vocab, hidden }, false);
        try self.check("model.norm.weight", &.{hidden}, false);
        var attn: u32 = 0;
        var mamba_layers_seen: u32 = 0;
        for (0..layers) |i| {
            var buf: [96]u8 = undefined;
            for (layer_shapes) |t| try self.checkLayer(i, "", t);
            if (w.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.mixer.q_proj.weight", .{i})) != null) {
                self.kinds[i] = .attn;
                attn += 1;
                for (attn_shapes) |t| try self.checkLayer(i, ".mixer", t);
            } else if (w.get(try std.fmt.bufPrint(&buf, "model.layers.{d}.mixer.in_proj_x.weight", .{i})) != null) {
                self.kinds[i] = .mamba;
                mamba_layers_seen += 1;
                for (mamba_shapes) |t| try self.checkLayer(i, ".mixer", t);
            } else {
                kit.log.err("tts_bluemagpie_v2 barbet: model.layers.{d}.mixer has neither q_proj nor in_proj_x", .{i});
                return error.UnsupportedGeometry;
            }
        }
        // `config.json`: 22 attention layers, 7 Mamba2 layers, and no sliding-window layer at all.
        if (attn != 22 or mamba_layers_seen != 7) {
            kit.log.err("tts_bluemagpie_v2 barbet: {d} attention and {d} Mamba2 layers; the release has 22 and 7", .{ attn, mamba_layers_seen });
            return error.UnsupportedGeometry;
        }
        return self;
    }

    fn checkLayer(self: *const Barbet, i: usize, prefix: []const u8, t: Shape) Error!void {
        var buf: [96]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "model.layers.{d}{s}{s}", .{ i, prefix, t.suffix });
        try self.check(full, t.dims, t.f32);
    }

    fn check(self: *const Barbet, full: []const u8, want: []const c_int, want_f32: bool) Error!void {
        const t = self.w.get(full) orelse {
            kit.log.err("tts_bluemagpie_v2 barbet: the pack has no {s}", .{full});
            return error.MissingTensor;
        };
        const sh = kit.mlx_ops.shape(t);
        if (!std.mem.eql(c_int, sh, want)) {
            kit.log.err("tts_bluemagpie_v2 barbet: {s} is {any}, the release's layout is {any}", .{ full, sh, want });
            return error.UnsupportedGeometry;
        }
        // The released file is bf16 throughout except the 336 f32 `A_log`/`D` values; a quantised or upcast pack is
        // not this module's to serve (`checkpoint_adapter.py:31-36`).
        const dt: kit.mlx_ops.Dtype = kit.mlx_ops.dtype(t);
        if (dt != (if (want_f32) kit.mlx_ops.Dtype.float32 else .bfloat16)) {
            kit.log.err("tts_bluemagpie_v2 barbet: {s} is stored as {s}, the release ships {s}", .{ full, @tagName(dt), @tagName(if (want_f32) kit.mlx_ops.Dtype.float32 else .bfloat16) });
            return error.UnsupportedGeometry;
        }
    }

    /// A tensor by its state-dict name; the map outlives every call, so the handle does too.
    fn tensor(self: *const Barbet, comptime fmt: []const u8, args: anytype) Error!ops.Array {
        var buf: [96]u8 = undefined;
        const full = std.fmt.bufPrint(&buf, fmt, args) catch return error.BadShape;
        return self.w.get(full) orelse {
            kit.log.err("tts_bluemagpie_v2 barbet: the pack has no {s}", .{full});
            return error.MissingTensor;
        };
    }

    /// Token ids -> the final hidden states `[L, 1536]` in f32, one full forward.
    pub fn forward(self: *const Barbet, g: *ops.Graph, ids: []const u32) Error!ops.Array {
        if (ids.len == 0 or ids.len > max_tokens) {
            kit.log.err("tts_bluemagpie_v2 barbet: {d} tokens; this encoder takes 1 through {d}", .{ ids.len, max_tokens });
            return error.TooLong;
        }
        for (ids) |id| if (id >= vocab) {
            kit.log.err("tts_bluemagpie_v2 barbet: token id {d} is outside the release's {d}-row embedding", .{ id, vocab });
            return error.BadShape;
        };
        const t: c_int = @intCast(ids.len);
        const idx = try g.a.alloc(i32, ids.len);
        defer g.a.free(idx);
        for (ids, idx) |id, *i| i.* = @intCast(id);
        var h = try g.reshape(
            try g.take(try self.tensor("model.embed_tokens.weight", .{}), try g.fromSlice(i32, idx, &.{t}), 0),
            &.{ 1, t, @intCast(hidden) },
        );

        const rope = try ropeTables(g, ids.len);
        for (0..layers) |i| {
            var c = g.scope();
            defer c.deinit();
            const n1 = try Barbet.rms(&c, h, try self.tensor("model.layers.{d}.input_layernorm.weight", .{i}), .bfloat16);
            const mixed = switch (self.kinds[i]) {
                .attn => try self.attention(&c, n1, i, rope),
                .mamba => try self.mamba(&c, n1, i),
            };
            const h2 = try c.add(h, mixed);
            const n2 = try Barbet.rms(&c, h2, try self.tensor("model.layers.{d}.post_attention_layernorm.weight", .{i}), .bfloat16);
            const gate = try c.linear(n2, try self.tensor("model.layers.{d}.mlp.gate_proj.weight", .{i}), null);
            const up = try c.linear(n2, try self.tensor("model.layers.{d}.mlp.up_proj.weight", .{i}), null);
            const down = try c.linear(try c.mul(try silu(&c, gate), up), try self.tensor("model.layers.{d}.mlp.down_proj.weight", .{i}), null);
            h = try g.keep(try c.add(h2, down));
        }
        const normed = try rms(g, h, try self.tensor("model.norm.weight", .{}), .bfloat16);
        return g.reshape(try g.astype(normed, .float32), &.{ t, @intCast(hidden) });
    }

    /// `BarbetRMSNorm` (`modeling_barbet.py:339-342`): variance and scale in f32, the product cast to the weight's
    /// dtype, then multiplied by the weight in that dtype.
    fn rms(g: *ops.Graph, x: ops.Array, w: ops.Array, dt: kit.mlx_ops.Dtype) Error!ops.Array {
        const xf = try g.astype(x, .float32);
        const v = try g.mean(try g.mul(xf, xf), -1, true);
        const scaled = try g.mul(xf, try g.rsqrt(try g.addScalar(v, rms_eps)));
        return g.mul(try g.astype(scaled, dt), w);
    }

    /// `BarbetAttention.forward` on the prefill path (`modeling_barbet.py:743-810`): q/k per-head RMSNorm, RoPE,
    /// causal SDPA with GQA (16 q heads over 2 kv heads), then `o_proj`.
    fn attention(self: *const Barbet, g: *ops.Graph, x: ops.Array, i: usize, rope: Rope) Error!ops.Array {
        const q = try rotated(g, try self.headNorm(g, x, i, "q", heads), rope);
        const k = try rotated(g, try self.headNorm(g, x, i, "k", kv_heads), rope);
        const v = try g.splitHeads(
            try g.linear(x, try self.tensor("model.layers.{d}.mixer.v_proj.weight", .{i}), null),
            @intCast(kv_heads),
            @intCast(head_dim),
        );
        // torch divides the scores by sqrt(head_dim) (`modeling_barbet.py:583`).
        const a = try g.sdpa(q, k, v, 1.0 / @sqrt(@as(f32, head_dim)), .causal);
        return g.linear(try g.mergeHeads(a), try self.tensor("model.layers.{d}.mixer.o_proj.weight", .{i}), null);
    }

    fn headNorm(self: *const Barbet, g: *ops.Graph, x: ops.Array, i: usize, comptime which: []const u8, n: u32) Error!ops.Array {
        var buf: [96]u8 = undefined;
        const full = try std.fmt.bufPrint(&buf, "model.layers.{d}.mixer." ++ which ++ "_proj.weight", .{i});
        const heads_x = try g.splitHeads(try g.linear(x, try self.tensor("{s}", .{full}), null), @intCast(n), @intCast(head_dim));
        var wbuf: [96]u8 = undefined;
        const wn = try std.fmt.bufPrint(&wbuf, "model.layers.{d}.mixer." ++ which ++ "_norm.weight", .{i});
        return rms(g, heads_x, try self.tensor("{s}", .{wn}), .bfloat16);
    }

    /// `BarbetMambaMixer.forward` without a cache (`modeling_barbet.py:1089-1198`): the three causal depthwise
    /// convolutions (kernel 4) with SiLU, the selective scan one position at a time, then the gated group RMSNorm
    /// and `out_proj`. The state and its decay are f32.
    fn mamba(self: *const Barbet, g: *ops.Graph, x: ops.Array, i: usize) Error!ops.Array {
        const t: c_int = kit.mlx_ops.shape(x)[1];
        const z = try g.linear(x, try self.tensor("model.layers.{d}.mixer.in_proj_z.weight", .{i}), null);
        const xc = try silu(g, try self.conv(g, try g.linear(x, try self.tensor("model.layers.{d}.mixer.in_proj_x.weight", .{i}), null), i, "x"));
        const bc = try silu(g, try self.conv(g, try g.linear(x, try self.tensor("model.layers.{d}.mixer.in_proj_b.weight", .{i}), null), i, "b"));
        const cc = try silu(g, try self.conv(g, try g.linear(x, try self.tensor("model.layers.{d}.mixer.in_proj_c.weight", .{i}), null), i, "c"));
        const dt = try g.add(
            try g.astype(try g.linear(x, try self.tensor("model.layers.{d}.mixer.in_proj_dt.weight", .{i}), null), .float32),
            try g.astype(try self.tensor("model.layers.{d}.mixer.dt_bias", .{i}), .float32),
        );
        // `a = -exp(A_log)` and `D` in f32, as the stored dtypes and the fused scan have them.
        const a = try g.neg(try g.exp(try self.tensor("model.layers.{d}.mixer.A_log", .{i})));
        const dskip = try self.tensor("model.layers.{d}.mixer.D", .{i});

        const group = comptime blk: {
            var table: [m_heads]i32 = undefined;
            for (&table, 0..) |*v, h| v.* = @intCast(h / (m_heads / m_groups));
            break :blk table;
        };
        const group_of_head = try g.fromSlice(i32, &group, &.{@intCast(m_heads)});

        const xs = try g.astype(xc, .float32);
        const bs = try g.astype(bc, .float32);
        const cs = try g.astype(cc, .float32);

        var state = try g.zeros(&.{ @intCast(m_heads), @intCast(head_dim), @intCast(m_state) }, .float32);
        var rows: std.ArrayList(ops.Array) = .empty;
        defer rows.deinit(g.a);
        try rows.ensureTotalCapacity(g.a, @intCast(t));
        for (0..@intCast(t)) |pos| {
            const dtp = try softplus(g, try row(g, dt, pos));
            const decay = try g.reshape(try g.exp(try g.mul(dtp, a)), &.{ @intCast(m_heads), 1, 1 });
            // `b_proj.view(B, T, G, Ds)` then the group of each head (`modeling_barbet.py:994,1013`).
            const bpos = try g.take(try g.reshape(try row(g, bs, pos), &.{ m_groups, m_state }), group_of_head, 0);
            const cpos = try g.take(try g.reshape(try row(g, cs, pos), &.{ m_groups, m_state }), group_of_head, 0);
            const xpos = try g.reshape(try row(g, xs, pos), &.{ @intCast(m_heads), @intCast(head_dim) });
            const dtb = try g.mul(
                try g.reshape(dtp, &.{ @intCast(m_heads), 1, 1 }),
                try g.reshape(bpos, &.{ @intCast(m_heads), 1, @intCast(m_state) }),
            );
            const inp = try g.mul(dtb, try g.reshape(xpos, &.{ @intCast(m_heads), @intCast(head_dim), 1 }));
            state = try g.add(try g.mul(state, decay), inp);
            const y = try g.sum(
                try g.mul(state, try g.reshape(cpos, &.{ @intCast(m_heads), 1, @intCast(m_state) })),
                2,
                false,
            );
            const dy = try g.mul(xpos, try g.reshape(dskip, &.{ @intCast(m_heads), 1 }));
            rows.appendAssumeCapacity(try g.reshape(try g.add(y, dy), &.{@intCast(m_inner)}));
        }
        const y = try g.reshape(try g.concat(rows.items, 0), &.{ 1, t, @intCast(m_inner) });

        // `_rmsnorm_gated` (`modeling_barbet.py:964-980`): gate in bf16, the group variance in f32 over the last
        // axis of `[T, groups, group_size]`, the weight in bf16.
        const hg = try g.mul(try g.astype(y, .bfloat16), try silu(g, z));
        const grouped = try g.reshape(hg, &.{ 1, t, @intCast(m_groups), @intCast(m_group_size) });
        const gf = try g.astype(grouped, .float32);
        const var_ = try g.mean(try g.mul(gf, gf), -1, true);
        const scaled = try g.astype(try g.mul(gf, try g.rsqrt(try g.addScalar(var_, m_eps))), .bfloat16);
        const nw = try self.tensor("model.layers.{d}.mixer.norm.weight", .{i});
        const normed = try g.mul(scaled, try g.reshape(nw, &.{ 1, 1, @intCast(m_groups), @intCast(m_group_size) }));
        return g.linear(try g.reshape(normed, &.{ 1, t, @intCast(m_inner) }), try self.tensor("model.layers.{d}.mixer.out_proj.weight", .{i}), null);
    }

    /// One causal depthwise `nn.Conv1d(C, C, 4, groups=C)` (`modeling_barbet.py:958-962`): left-padded by
    /// `d_conv - 1`, so a position sees only itself and the three before it.
    fn conv(self: *const Barbet, g: *ops.Graph, x: ops.Array, i: usize, comptime which: []const u8) Error!ops.Array {
        const w = try self.tensor("model.layers.{d}.mixer.conv_" ++ which ++ ".weight", .{i});
        const b = try self.tensor("model.layers.{d}.mixer.conv_" ++ which ++ ".bias", .{i});
        return ops.causalDwConv(g, x, w, b, 1);
    }
};

/// Row `pos` of `[1, T, C]` as `[C]`.
fn row(g: *ops.Graph, x: ops.Array, pos: usize) Error!ops.Array {
    const c: c_int = kit.mlx_ops.shape(x)[2];
    const p: c_int = @intCast(pos);
    return g.reshape(try g.sliceAxis(x, 1, p, p + 1), &.{c});
}

/// `F.softplus` at beta 1, threshold 20: `x` above the threshold, else `log1p(exp(x))`.
fn softplus(g: *ops.Graph, x: ops.Array) Error!ops.Array {
    const e = try g.call(mlx.mlx_log1p, .{try g.exp(x)});
    const over = try g.greater(x, try g.scalar(20.0, .float32));
    return g.where(over, x, e);
}

/// `F.silu` as torch's bf16 kernel computes it: sigmoid and the product in f32, rounded to bf16 once.
fn silu(g: *ops.Graph, x: ops.Array) Error!ops.Array {
    const xf = try g.astype(x, .float32);
    return g.astype(try g.mul(xf, try g.sigmoid(xf)), .bfloat16);
}

/// The RoPE angles of positions `0..t` at head width 128 and theta 1e7 (`modeling_barbet.py:431-477`), f32 then
/// rounded to bf16 as `emb.cos().to(dtype=dtype)` does, plus the `rotate_half` gather (`(i + 64) % 128`, line 345-347).
const Rope = struct { cos: ops.Array, sin: ops.Array, perm: ops.Array };

fn ropeTables(g: *ops.Graph, t: usize) Error!Rope {
    const half = head_dim / 2;
    const cos = try g.a.alloc(f32, t * head_dim);
    defer g.a.free(cos);
    const sin = try g.a.alloc(f32, t * head_dim);
    defer g.a.free(sin);
    for (0..t) |p| {
        for (0..half) |j| {
            const inv = std.math.pow(f32, rope_theta, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(head_dim)));
            const angle = @as(f32, @floatFromInt(p)) * inv;
            cos[p * head_dim + j] = @cos(angle);
            cos[p * head_dim + half + j] = @cos(angle);
            sin[p * head_dim + j] = -@sin(angle);
            sin[p * head_dim + half + j] = @sin(angle);
        }
    }
    var perm: [head_dim]i32 = undefined;
    for (&perm, 0..) |*v, i| v.* = @intCast((i + half) % head_dim);
    return .{
        .cos = try g.astype(try g.fromSlice(f32, cos, &.{ @intCast(t), @intCast(head_dim) }), .bfloat16),
        .sin = try g.astype(try g.fromSlice(f32, sin, &.{ @intCast(t), @intCast(head_dim) }), .bfloat16),
        .perm = try g.fromSlice(i32, &perm, &.{@intCast(head_dim)}),
    };
}

/// `apply_rotary_pos_emb` (`modeling_barbet.py:480-481`): `x * cos + rotate_half(x) * sin`, all in bf16.
fn rotated(g: *ops.Graph, x: ops.Array, rope: Rope) Error!ops.Array {
    const sh = kit.mlx_ops.shape(x); // [1, heads, t, head_dim]
    const c = try g.reshape(rope.cos, &.{ 1, 1, sh[2], sh[3] });
    const s = try g.reshape(rope.sin, &.{ 1, 1, sh[2], sh[3] });
    return g.add(try g.mul(x, c), try g.mul(try g.take(x, rope.perm, 3), s));
}

// ── the prompt ──

/// `chat_template.jinja` over one user turn plus an optional system turn (`barbet_plan.zig`): the bytes
/// `renderer-v5/engine.py:225,269` hands the tokenizer.
pub const renderPrompt = plan.renderPrompt;

/// The pack's `tokenizer.json` through the kit's reader (`/tmp/bm/conventions.md` §2).
pub const Tokenizer = struct {
    tok: kit.tokenizer.Tokenizer,

    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8) !Tokenizer {
        return .{ .tok = try kit.tokenizer.loadTokenizer(io, a, dir) };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.tok.deinit();
    }

    /// The ids of `text`, no special token added — engine.py:269 encodes with `add_special_tokens=False`.
    pub fn encode(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.tok.encode(a, text);
    }

    /// `renderPrompt` then `encode`: the prompt ids one Barbet forward takes. The caller owns the slice.
    pub fn promptIds(self: *const Tokenizer, a: std.mem.Allocator, description: ?[]const u8, text: []const u8) ![]u32 {
        const prompt = try renderPrompt(a, description, text);
        defer a.free(prompt);
        return self.encode(a, prompt);
    }
};

// ── tests ──

const testing = std.testing;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

/// `BLUEMAGPIE_V2_BARBET_DIR`: the release's own folder (model.safetensors, tokenizer.json).
fn barbetDir() ?[:0]const u8 {
    const z = getenv("BLUEMAGPIE_V2_BARBET_DIR") orelse return null;
    return std.mem.span(z);
}

test "tts_bluemagpie_v2 barbet: the kit tokenizer's ids equal tokenizers' on every recorded prompt" {
    const path = ops.fixturePath("BARBET") orelse return error.SkipZigTest;
    const dir = barbetDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    var tok = try Tokenizer.load(io, a, dir);
    defer tok.deinit();
    const cases = try fixtureCases(&fx);
    for (cases.items) |case| {
        const obj = case.object;
        const desc: ?[]const u8 = switch (obj.get("description") orelse return error.BadFixture) {
            .null => null,
            .string => |s| s,
            else => return error.BadFixture,
        };
        const want = try ops.flatten(a, obj.get("ids") orelse return error.BadFixture);
        defer a.free(want.data);
        defer a.free(want.shape);
        const got = try tok.promptIds(a, desc, try fixtureString(obj, "text"));
        defer a.free(got);
        try testing.expectEqual(want.data.len, got.len);
        for (want.data, got) |w, g| try testing.expectEqual(@as(u32, @intFromFloat(w)), g);
    }
}

// V1's live test of the same family (`plugins/tts_bluemagpie/barbet.zig` at add-tts_bluemagpie, "the reference
// fixture, layer by layer") bounds only its f32 run, at 1e-4 relative per layer and per tensor, and prints the
// shipped bf16 numbers with no bound. This file is bf16 end to end, so it bounds what bf16 allows.
//
// BLUEMAGPIE_V2_BARBET_FIXTURE=/tmp/bm/v2/fx/barbet/barbet.json BLUEMAGPIE_V2_BARBET_DIR=~/tmp/bluemagpie-v2/barbet
test "tts_bluemagpie_v2 barbet: the released checkpoint's hidden states match the reference" {
    const path = ops.fixturePath("BARBET") orelse return error.SkipZigTest;
    const dir = barbetDir() orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    const states = (fx.root.object.get("states") orelse return error.BadFixture).object;

    var w = try ops.loadFile(a, dir, try fx.text(null, "weights"));
    defer w.deinit();
    const barbet = try Barbet.init(&w);
    const s = mlx.mlx_default_gpu_stream_new();
    var g = ops.Graph.init(a, s);
    defer g.deinit();

    var it = states.iterator();
    var cases: usize = 0;
    while (it.next()) |entry| : (cases += 1) {
        const e = entry.value_ptr.object;
        const ids = try ops.flatten(a, e.get("ids") orelse return error.BadFixture);
        defer a.free(ids.data);
        defer a.free(ids.shape);
        const host = try a.alloc(u32, ids.data.len);
        defer a.free(host);
        for (ids.data, host) |v, *id| id.* = @intFromFloat(v);

        const got = try ops.readF32(&g, try barbet.forward(&g, host));
        defer a.free(got);
        const shipped = try ops.flatten(a, e.get("hidden") orelse return error.BadFixture);
        defer a.free(shipped.data);
        defer a.free(shipped.shape);
        const wide = try ops.flatten(a, e.get("hidden_f32") orelse return error.BadFixture);
        defer a.free(wide.data);
        defer a.free(wide.shape);
        try testing.expectEqual(shipped.data.len, got.len);
        try testing.expectEqual(wide.data.len, got.len);

        // The bf16 checkpoint and this port are two different bf16 engines: they part company wherever a rounding
        // tie lands the other way, so the distance to measure is theirs against the reference's own bf16 noise.
        const dim = shipped.shape[1];
        const d_bf16 = ops.maxAbs(got, shipped.data);
        const d_f32 = ops.maxAbs(got, wide.data);
        const floor = ops.maxAbs(shipped.data, wide.data);
        const cos_bf16 = minRowCosine(got, shipped.data, dim);
        const cos_f32 = minRowCosine(got, wide.data, dim);
        std.debug.print(
            "\n[barbet] {s} {d} rows: max|d| {d:.4} vs bf16 (peak {d:.3}, cos {d:.5}), {d:.4} vs f32 (cos {d:.5}), " ++
                "reference's own bf16-f32 {d:.4}\n",
            .{ entry.key_ptr.*, host.len, d_bf16, ops.peak(shipped.data), cos_bf16, d_f32, cos_f32, floor },
        );
        // Measured 2026-12-13 on the released file: 1.01/1.44/0.51 from the bf16 recording and 1.14/2.70/1.82 from the
        // f32 one, while the reference's own bf16 run sits 0.78/1.26/2.32 from its f32 run — the checkpoint's bf16
        // noise, not a port error: the residual stream carries elements up to 1.5e3, whose bf16 ulp is 8. The row
        // cosine is the structural claim: 0.9994/0.9990/0.9997 against bf16 and 0.9987/0.9971/0.9981 against f32,
        // the same floor the reference's bf16-vs-f32 pair shows (0.9996/0.9993/0.9971); a wrong head, mask or
        // rotation collapses it far below that.
        try testing.expect(d_bf16 <= 4.0 and d_f32 <= 4.0);
        try testing.expect(cos_bf16 >= 0.995 and cos_f32 >= 0.995);
    }
    try testing.expectEqual(@as(usize, 3), cases);
}

/// The smallest cosine between a row of `x` and the same row of `y`, `dim` wide.
fn minRowCosine(x: []const f32, y: []const f32, dim: usize) f32 {
    var worst: f32 = 1;
    var start: usize = 0;
    while (start < x.len) : (start += dim) {
        var dot: f32 = 0;
        var nx: f32 = 0;
        var ny: f32 = 0;
        for (x[start..][0..dim], y[start..][0..dim]) |a, b| {
            dot += a * b;
            nx += a * a;
            ny += b * b;
        }
        worst = @min(worst, dot / @sqrt(nx * ny));
    }
    return worst;
}

fn fixtureCases(fx: *const ops.Fixture) !std.json.Array {
    return switch (fx.root.object.get("cases") orelse return error.BadFixture) {
        .array => |items| items,
        else => error.BadFixture,
    };
}

fn fixtureString(obj: std.json.ObjectMap, name: []const u8) ![]const u8 {
    return switch (obj.get(name) orelse return error.BadFixture) {
        .string => |s| s,
        else => error.BadFixture,
    };
}
