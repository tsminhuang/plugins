//! The watermark every waveform the reference returns carries, before it reaches the caller: an AudioSeal
//! generator at 16 bits with the message `0xB202`, added sample-wise at 16 kHz and clamped
//! (`renderer-v5/watermark.py:12-14,19-22,31-48`). The reference loads it as
//! `AudioSeal.load_generator('watermark/generator.pth', nbits=16)` (`watermark.py:31-36`), i.e. the released
//! `audioseal` package (Meta, `facebookresearch/audioseal` 0.2.1). This repo vendors no third-party code, so
//! this file is a clean-room port of the published architecture, not a copy: every structure below cites the
//! line it reproduces, and the plugin's NOTICE still owes the MIT attribution.
//!
//! The network is `AudioSealWM.get_watermark` (`audioseal/models.py:296-347`): a SEANet encoder
//! (`libs/moshi/modules/seanet.py:134-252`), the message added to every encoder frame
//! (`models.py:39-72`), and a SEANet decoder trimmed to the input length (`seanet.py:363-489`,
//! `models.py:340`). Both stacks close with two LSTM layers whose output is added to their input
//! (`seanet.py:230-232,422-424`, `libs/moshi/modules/lstm.py:34-65`). Convolutions are `StreamingConv1d`
//! with `pad_mode="constant"`: zero padding split by the reference's own formula, left = total -
//! total//2, extra padding so the last stride window is full (`conv.py:54-78,236-271`), and
//! `StreamingConvTranspose1d` trims the same way after upsampling (`conv.py:334-357`). The geometry is the
//! stock checkpoint's `xp.cfg`: `n_filters` 32, `dimension` 128, `ratios` [8,5,4,2], one residual layer per
//! scale, `lstm` 2, `compress` 2, `kernel_size`/`last_kernel_size` 7, `residual_kernel_size` 3,
//! `dilation_base` 2, `true_skip`, norm off (`AudioSeal.parse_config` disables weight norm,
//! `audioseal/loader.py:290-293`). The stock checkpoint stores that norm as `weight_g`/`weight_v`, which the
//! reference removes as it loads (`loader.py:227-260`); `unweightNorm` does the same arithmetic.
//!
//! Numbers: f32 throughout (the reference runs the generator at f32), the LSTM recurrence in f32.
//! An empty input is returned untouched (`watermark.py:41-42`) rather than refused.
//!
//! The message's bits and the padding arithmetic are `watermark_plan.zig`, which imports no MLX, so their
//! tests run under `zig build test`.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const plan = @import("watermark_plan.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const log = kit.log;
const shape = kit.mlx_ops.shape;

/// The reference's message and its width (`watermark_plan.zig`).
pub const MODEL_ID = plan.MODEL_ID;
pub const nbits = plan.nbits;

pub const Error = ops.Error || error{UnsupportedGeometry};

/// One `StreamingConv1d`/`StreamingConvTranspose1d`: `w` in MLX's `[out, k, in]` kernel layout (torch stores
/// `[out, in, k]` for a conv and `[in, out, k]` for a transposed one), `b` the bias.
const Conv = struct {
    /// The reference's module path, e.g. `encoder.model.1.block.1`.
    name: []const u8,
    in: c_int,
    out: c_int,
    k: c_int,
    stride: c_int,
    w: Array = .{},
    b: Array = .{},
};

/// A `SEANetResnetBlock` (`seanet.py:26-99`): ELU, conv k=3 (dilation 1 at this geometry), ELU, conv
/// k=1 from the block's width back to it (`hidden = dim // compress`, `seanet.py:63`), plus the identity
/// shortcut.
const Res = struct {
    first: Conv,
    second: Conv,
};

/// A `RawStreamingLSTM` (`lstm.py:34-65`): `layers` stacked `nn.LSTM` layers of width `hidden`, `skip` on,
/// so the block returns `y + x`.
const Lstm = struct {
    name: []const u8,
    hidden: c_int,
    layers: usize,
    w_ih: [2]Array = .{ .{}, .{} },
    w_hh: [2]Array = .{ .{}, .{} },
    /// `bias_ih + bias_hh`: torch adds both, one add per gate stack.
    b: [2]Array = .{ .{}, .{} },
};

/// One item of the reference's `StreamingSequential` (`seanet.py:248,484`).
const Step = union(enum) {
    conv: Conv,
    tr: Conv,
    res: Res,
    elu,
    lstm: Lstm,
};

/// The channels an encoder frame ends with (`dimension`) and what the message vector is added to.
const dim: c_int = 128;

/// `SEANetEncoder` (`seanet.py:178-248`): the input conv, then per scale one residual block, an ELU and a
/// strided conv (`ratios` reversed: 2, 4, 5, 8), then the LSTM stack, an ELU and the output conv.
const enc_plan = [16]Step{
    .{ .conv = .{ .name = "encoder.model.0", .in = 1, .out = 32, .k = 7, .stride = 1 } },
    .{ .res = .{
        .first = .{ .name = "encoder.model.1.block.1", .in = 32, .out = 16, .k = 3, .stride = 1 },
        .second = .{ .name = "encoder.model.1.block.3", .in = 16, .out = 32, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .conv = .{ .name = "encoder.model.3", .in = 32, .out = 64, .k = 4, .stride = 2 } },
    .{ .res = .{
        .first = .{ .name = "encoder.model.4.block.1", .in = 64, .out = 32, .k = 3, .stride = 1 },
        .second = .{ .name = "encoder.model.4.block.3", .in = 32, .out = 64, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .conv = .{ .name = "encoder.model.6", .in = 64, .out = 128, .k = 8, .stride = 4 } },
    .{ .res = .{
        .first = .{ .name = "encoder.model.7.block.1", .in = 128, .out = 64, .k = 3, .stride = 1 },
        .second = .{ .name = "encoder.model.7.block.3", .in = 64, .out = 128, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .conv = .{ .name = "encoder.model.9", .in = 128, .out = 256, .k = 10, .stride = 5 } },
    .{ .res = .{
        .first = .{ .name = "encoder.model.10.block.1", .in = 256, .out = 128, .k = 3, .stride = 1 },
        .second = .{ .name = "encoder.model.10.block.3", .in = 128, .out = 256, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .conv = .{ .name = "encoder.model.12", .in = 256, .out = 512, .k = 16, .stride = 8 } },
    .{ .lstm = .{ .name = "encoder.model.13", .hidden = 512, .layers = 2 } },
    .elu,
    .{ .conv = .{ .name = "encoder.model.15", .in = 512, .out = dim, .k = 7, .stride = 1 } },
};

/// `SEANetDecoder` (`seanet.py:406-484`): the input conv, the LSTM stack, then per scale an ELU, a
/// transposed conv (`ratios` in order: 8, 5, 4, 2) and a residual block, then an ELU and the output conv.
const dec_plan = [16]Step{
    .{ .conv = .{ .name = "decoder.model.0", .in = dim, .out = 512, .k = 7, .stride = 1 } },
    .{ .lstm = .{ .name = "decoder.model.1", .hidden = 512, .layers = 2 } },
    .elu,
    .{ .tr = .{ .name = "decoder.model.3", .in = 512, .out = 256, .k = 16, .stride = 8 } },
    .{ .res = .{
        .first = .{ .name = "decoder.model.4.block.1", .in = 256, .out = 128, .k = 3, .stride = 1 },
        .second = .{ .name = "decoder.model.4.block.3", .in = 128, .out = 256, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .tr = .{ .name = "decoder.model.6", .in = 256, .out = 128, .k = 10, .stride = 5 } },
    .{ .res = .{
        .first = .{ .name = "decoder.model.7.block.1", .in = 128, .out = 64, .k = 3, .stride = 1 },
        .second = .{ .name = "decoder.model.7.block.3", .in = 64, .out = 128, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .tr = .{ .name = "decoder.model.9", .in = 128, .out = 64, .k = 8, .stride = 4 } },
    .{ .res = .{
        .first = .{ .name = "decoder.model.10.block.1", .in = 64, .out = 32, .k = 3, .stride = 1 },
        .second = .{ .name = "decoder.model.10.block.3", .in = 32, .out = 64, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .tr = .{ .name = "decoder.model.12", .in = 64, .out = 32, .k = 4, .stride = 2 } },
    .{ .res = .{
        .first = .{ .name = "decoder.model.13.block.1", .in = 32, .out = 16, .k = 3, .stride = 1 },
        .second = .{ .name = "decoder.model.13.block.3", .in = 16, .out = 32, .k = 1, .stride = 1 },
    } },
    .elu,
    .{ .conv = .{ .name = "decoder.model.15", .in = 32, .out = 1, .k = 7, .stride = 1 } },
};

/// The generator's weights, resolved once. `own` holds everything this file computed at load (torch's
/// weight norm, the LSTM bias sums); the tensors it borrows stay in the caller's `ops.Weights`, which must
/// outlive the generator.
pub const Generator = struct {
    own: Graph,
    enc: [enc_plan.len]Step,
    dec: [dec_plan.len]Step,
    msg: Array,

    pub fn load(a: std.mem.Allocator, s: ops.Stream, w: *const ops.Weights) Error!Generator {
        var self = Generator{ .own = Graph.init(a, s), .enc = enc_plan, .dec = dec_plan, .msg = .{} };
        errdefer self.own.deinit();
        for (&self.enc) |*step| try resolve(&self.own, w, step);
        for (&self.dec) |*step| try resolve(&self.own, w, step);
        const emb = try ops.weight(w, "msg_processor.msg_processor.weight");
        const sh = shape(emb);
        if (sh.len != 2 or sh[0] != 2 * @as(c_int, nbits) or sh[1] != dim) return refuse("msg_processor");
        self.msg = emb;
        try self.evaluate();
        return self;
    }

    pub fn deinit(self: *Generator) void {
        self.own.deinit();
    }

    /// The watermark alone for `x` (`get_watermark`, `models.py:296-347`): `x` is `[T]` or `[1, T]` mono
    /// samples at 16 kHz, the result `[1, T]`.
    pub fn generate(self: *const Generator, g: *Graph, x: Array, message: u16) Error!Array {
        const in = try asBatch(g, x);
        const t: c_int = shape(in)[1];
        if (t == 0) return in; // watermark.py:41-42: an empty clip comes back untouched
        const frames = try run(g, &self.enc, try g.expandDims(in, -1));
        const stamped = try addMessage(g, frames, self.msg, message);
        const wm = try run(g, &self.dec, stamped);
        const length: c_int = shape(wm)[1];
        if (length < t) {
            log.err("watermark: the decoder gave {d} samples for {d}\n", .{ length, t });
            return error.UnsupportedGeometry;
        }
        return g.reshape(try g.sliceAxis(wm, 1, 0, t), &.{ 1, t }); // models.py:340
    }

    /// `x` with the watermark added and clamped to [-1, 1] (`watermark.py:44`): the waveform the reference
    /// hands back. `x` is `[T]` or `[1, T]`, the result `[1, T]`.
    pub fn apply(self: *const Generator, g: *Graph, x: Array, message: u16) Error!Array {
        const batch = try asBatch(g, x);
        const sum = try g.add(batch, try self.generate(g, batch, message));
        return g.minimum(try g.maximum(sum, try g.scalarLike(sum, -1)), try g.scalarLike(sum, 1));
    }

    /// Reads every resolved tensor once, so a bad pack fails here and not in a request.
    fn evaluate(self: *Generator) Error!void {
        try touchPlan(&self.enc);
        try touchPlan(&self.dec);
        try touch(&.{self.msg});
    }
};

fn touchPlan(steps: []const Step) Error!void {
    for (steps) |step| switch (step) {
        .conv, .tr => |c| try touch(&.{ c.w, c.b }),
        .res => |r| try touch(&.{ r.first.w, r.first.b, r.second.w, r.second.b }),
        .elu => {},
        .lstm => |l| {
            for (0..l.layers) |i| try touch(&.{ l.w_ih[i], l.w_hh[i], l.b[i] });
        },
    };
}

fn touch(xs: []const Array) Error!void {
    for (xs) |x| try mlx.check(mlx.mlx_array_eval(x));
}

fn asBatch(g: *Graph, x: Array) Error!Array {
    return switch (shape(x).len) {
        1 => g.reshape(x, &.{ 1, shape(x)[0] }),
        2 => x,
        else => {
            log.err("watermark: a {d}-D input, not mono samples\n", .{shape(x).len});
            return error.UnsupportedGeometry;
        },
    };
}

/// One layer at a time: the step's tensors live in a child scope of `g`, its result is materialised before that scope
/// ends, and the previous result is released once nothing needs it. MLX is lazy, so without the eval a whole stack's
/// intermediates would stay alive until the request ends: 6.8 GB of active memory for a 62 s waveform (measured).
fn run(g: *Graph, steps: []const Step, start: Array) Error!Array {
    var x = start;
    var owned = false;
    for (steps) |step| {
        var sc = g.scope();
        const y = applyStep(&sc, step, x) catch |err| {
            sc.deinit();
            return err;
        };
        // A reference the parent keeps: it outlives the child, which frees the step's own tensors below.
        const r = g.keep(y) catch |err| {
            sc.deinit();
            return err;
        };
        try mlx.check(mlx.mlx_array_eval(r));
        sc.deinit();
        if (owned) g.drop(x);
        x = r;
        owned = true;
    }
    return x;
}

fn applyStep(g: *Graph, step: Step, x: Array) Error!Array {
    return switch (step) {
        .conv => |c| conv1d(g, x, c),
        .tr => |c| convTranspose1d(g, x, c),
        .res => |r| residual(g, x, r),
        .elu => elu(g, x),
        .lstm => |l| lstm(g, x, l),
    };
}

// ── the layers ──

/// `StreamingConv1d.forward` at dilation 1 (`conv.py:249-271`): pad `left` before and `right + extra`
/// after so every stride window is full, then convolve with no padding.
fn conv1d(g: *Graph, x: Array, c: Conv) Error!Array {
    const pad = plan.paddings(shape(x)[1], c.k, c.stride);
    const padded = try g.padAxis(x, 1, pad.left, pad.right);
    return g.add(try g.conv1d(padded, c.w, c.stride, 0, 1, 1), c.b);
}

/// `StreamingConvTranspose1d.forward` outside streaming (`conv.py:334-357`): upsample with no padding, then
/// drop `padding_total` samples, half from each side (the left takes the odd one).
fn convTranspose1d(g: *Graph, x: Array, c: Conv) Error!Array {
    const y = try g.convTranspose1d(x, c.w, c.stride, 0, 1, 0, 1);
    const t = plan.trim(c.k, c.stride);
    return g.add(try g.sliceAxis(y, 1, t.left, shape(y)[1] - t.right), c.b);
}

fn residual(g: *Graph, x: Array, r: Res) Error!Array {
    var s = g.scope();
    defer s.deinit();
    const hidden = try conv1d(&s, try elu(&s, x), r.first);
    const out = try conv1d(&s, try elu(&s, hidden), r.second);
    return g.add(x, try g.keep(out)); // the identity shortcut (seanet.py:84-85,97-99)
}

/// `nn.ELU(alpha=1)`: `max(x, 0) + min(exp(x) - 1, 0)`.
fn elu(g: *Graph, x: Array) Error!Array {
    const zero = try g.scalarLike(x, 0);
    const pos = try g.maximum(x, zero);
    const neg = try g.minimum(try g.sub(try g.exp(x), try g.scalarLike(x, 1)), zero);
    return g.add(pos, neg);
}

/// `RawStreamingLSTM` (`lstm.py:47-65`): two `nn.LSTM` layers over `[1, T, H]`, gates in torch's order
/// i, f, g, o, `c = f*c + i*g`, `h = o*tanh(c)`, then `y + x` (the skip). A layer's input projection runs
/// once over the whole sequence; only the recurrent term iterates, one row at a time.
fn lstm(g: *Graph, x: Array, l: Lstm) Error!Array {
    const t: c_int = shape(x)[1];
    var rows = try g.reshape(x, &.{ t, l.hidden });
    for (0..l.layers) |layer| {
        const pre = try g.linear(rows, l.w_ih[layer], l.b[layer]); // [T, 4H] = x W_ih^T + b
        var h = try g.zeros(&.{ 1, l.hidden }, .float32);
        var c = try g.zeros(&.{ 1, l.hidden }, .float32);
        var ys: std.ArrayList(Array) = .empty;
        defer ys.deinit(g.a);
        try ys.ensureTotalCapacity(g.a, @intCast(t));
        var i: c_int = 0;
        while (i < t) : (i += 1) {
            var s = g.scope();
            defer s.deinit();
            const gates = try s.add(try s.sliceAxis(pre, 0, i, i + 1), try s.linear(h, l.w_hh[layer], null));
            const ig = try s.sigmoid(try s.sliceAxis(gates, 1, 0, l.hidden));
            const fg = try s.sigmoid(try s.sliceAxis(gates, 1, l.hidden, 2 * l.hidden));
            const gg = try s.tanh(try s.sliceAxis(gates, 1, 2 * l.hidden, 3 * l.hidden));
            const og = try s.sigmoid(try s.sliceAxis(gates, 1, 3 * l.hidden, 4 * l.hidden));
            const ct = try s.add(try s.mul(fg, c), try s.mul(ig, gg));
            h = try g.keep(try s.mul(og, try s.tanh(ct)));
            c = try g.keep(ct);
            ys.appendAssumeCapacity(h);
        }
        rows = try g.concat(ys.items, 0); // [T, H] into the next layer
    }
    return g.add(x, try g.reshape(rows, &.{ 1, t, l.hidden }));
}

/// `MsgProcessor.forward` (`models.py:54-72`): row `2 i + bit_i` of the table per bit, summed into one
/// vector and added to every frame.
fn addMessage(g: *Graph, x: Array, table: Array, message: u16) Error!Array {
    var ids: [nbits]i32 = undefined;
    const b = plan.bits(message);
    for (&ids, 0..) |*id, i| id.* = @intCast(2 * i + b[i]);
    const rows = try g.take(table, try g.fromSlice(i32, &ids, &.{nbits}), 0);
    const vec = try g.sum(rows, 0, true); // [16, H] -> [1, H]
    return g.add(x, try g.expandDims(vec, 1)); // [1, d, H] against [1, T, H]
}

// ── loading ──

fn resolve(g: *Graph, w: *const ops.Weights, step: *Step) Error!void {
    switch (step.*) {
        .conv => |*c| try resolveConv(g, w, c, "conv"),
        .tr => |*c| try resolveConv(g, w, c, "convtr"),
        .res => |*r| {
            try resolveConv(g, w, &r.first, "conv");
            try resolveConv(g, w, &r.second, "conv");
        },
        .elu => {},
        .lstm => |*l| try resolveLstm(g, w, l),
    }
}

/// A conv's weight under either spelling the reference loads: the state dict `load_generator` leaves behind
/// (`…conv.conv.inner_conv.weight`, weight norm already removed, `loader.py:227-260`) and the shipped
/// checkpoint's (`…conv.conv.weight`, or torch's weight-norm pair `weight_v`/`weight_g`,
/// `loader.py:180-215,243-260`). The result is `[out, k, in]`, MLX's kernel layout for both directions.
fn resolveConv(g: *Graph, w: *const ops.Weights, c: *Conv, comptime leaf: []const u8) Error!void {
    var nb: [128]u8 = undefined;
    var pb0: [96]u8 = undefined;
    var pb1: [96]u8 = undefined;
    const prefixes = [2][]const u8{
        try name(&pb0, "{s}.{s}.{s}.inner_conv", .{ c.name, leaf, leaf }),
        try name(&pb1, "{s}.{s}.{s}", .{ c.name, leaf, leaf }),
    };
    for (prefixes) |p| {
        const bias = w.get(try name(&nb, "{s}.bias", .{p})) orelse continue;
        const torch_layout = if (w.get(try name(&nb, "{s}.weight", .{p}))) |plain|
            plain
        else if (w.get(try name(&nb, "{s}.weight_v", .{p}))) |v|
            try unweightNorm(g, v, w.get(try name(&nb, "{s}.weight_g", .{p})) orelse continue)
        else
            continue;
        const axes: []const c_int = if (comptime std.mem.eql(u8, leaf, "conv")) &.{ 0, 2, 1 } else &.{ 1, 2, 0 };
        // Packed once here: a strided kernel makes every conv re-pack it on the device.
        c.w = try g.contiguous(try g.transpose(torch_layout, axes));
        c.b = bias;
        const sh = shape(c.w);
        if (sh.len != 3 or sh[0] != c.out or sh[1] != c.k or sh[2] != c.in or mlx.mlx_array_size(bias) != @as(usize, @intCast(c.out))) {
            log.err("watermark: {s}: a kernel that is not [{d}, {d}, {d}]\n", .{ c.name, c.out, c.k, c.in });
            return error.UnsupportedGeometry;
        }
        return;
    }
    log.err("watermark: {s}: no weight and bias under {s}\n", .{ c.name, prefixes[1] });
    return error.MissingTensor;
}

fn resolveLstm(g: *Graph, w: *const ops.Weights, l: *Lstm) Error!void {
    var nb: [160]u8 = undefined;
    for (0..l.layers) |i| {
        const ih = w.get(try name(&nb, "{s}.lstm.weight_ih_l{d}", .{ l.name, i })) orelse return refuse(l.name);
        const hh = w.get(try name(&nb, "{s}.lstm.weight_hh_l{d}", .{ l.name, i })) orelse return refuse(l.name);
        const bih = w.get(try name(&nb, "{s}.lstm.bias_ih_l{d}", .{ l.name, i })) orelse return refuse(l.name);
        const bhh = w.get(try name(&nb, "{s}.lstm.bias_hh_l{d}", .{ l.name, i })) orelse return refuse(l.name);
        const si = shape(ih);
        const sh = shape(hh);
        const gates: usize = 4 * @as(usize, @intCast(l.hidden));
        if (si.len != 2 or sh.len != 2 or si[0] != sh[0] or @as(usize, @intCast(si[0])) != gates or
            si[1] != l.hidden or sh[1] != l.hidden or
            mlx.mlx_array_size(bih) != gates or mlx.mlx_array_size(bhh) != gates) return refuse(l.name);
        l.w_ih[i] = ih;
        l.w_hh[i] = hh;
        l.b[i] = try g.add(bih, bhh);
    }
}

/// torch's weight norm as `load_state_dict` removes it (`loader.py:243-260`): `w[j] = g[j] * v[j] /
/// ||v[j]||` over the axes after the first, in torch's layout.
fn unweightNorm(g: *Graph, v: Array, gain: Array) Error!Array {
    const sh = shape(v);
    if (sh.len != 3 or mlx.mlx_array_size(gain) != @as(usize, @intCast(sh[0]))) {
        log.err("watermark: a weight of shape {d} against a gain of {d}\n", .{ sh.len, mlx.mlx_array_size(gain) });
        return error.UnsupportedGeometry;
    }
    var s = g.scope();
    defer s.deinit();
    const flat = try s.reshape(v, &.{ sh[0], sh[1] * sh[2] });
    const norm = try s.sqrt(try s.sum(try s.square(flat), 1, true));
    const scale = try s.div(try s.reshape(gain, &.{sh[0]}), try s.reshape(norm, &.{sh[0]}));
    return g.keep(try s.reshape(try s.mul(flat, try s.expandDims(scale, 1)), &.{ sh[0], sh[1], sh[2] }));
}

fn name(buf: []u8, comptime f: []const u8, args: anytype) Error![]const u8 {
    return std.fmt.bufPrint(buf, f, args) catch error.UnsupportedGeometry; // a name longer than its buffer
}

fn refuse(what: []const u8) Error {
    log.err("watermark: {s}: a geometry this file does not serve\n", .{what});
    return error.UnsupportedGeometry;
}

// ── tests ──

const testing = std.testing;

// BLUEMAGPIE_V2_WATERMARK_FIXTURE=<a directory made by tools/fixtures_watermark.py>/watermark.json
test "tts_bluemagpie_v2 watermark: the generator matches audioseal on the fixture" {
    const path = ops.fixturePath("WATERMARK") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    var pack = try ops.loadFile(a, std.fs.path.dirname(path) orelse ".", try fx.text(null, "weights"));
    defer pack.deinit();
    try testing.expectEqual(@as(i64, MODEL_ID), try fx.integer(null, "message_model"));

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();
    var gen = try Generator.load(a, s, &pack);
    defer gen.deinit();

    const stamps = [_]struct { tag: []const u8, message: u16 }{
        .{ .tag = "model", .message = @intCast(try fx.integer(null, "message_model")) },
        .{ .tag = "other", .message = @intCast(try fx.integer(null, "message_other")) },
    };
    for ([_][]const u8{ "noise", "tones", "clicks" }) |case| {
        const x = try ops.array(&g, try fx.tensor("inputs", case), .float32);
        for (stamps) |stamp| {
            const label = try std.fmt.allocPrint(a, "{s}_{s}", .{ case, stamp.tag });
            defer a.free(label);
            const wm_label = try std.fmt.allocPrint(a, "{s}_wm", .{label});
            defer a.free(wm_label);

            const wm = try ops.readF32(&g, try gen.generate(&g, x, stamp.message));
            defer a.free(wm);
            const want_wm = try fx.tensor("inputs", wm_label);
            const d_wm = ops.maxAbs(wm, want_wm.data);

            const out = try ops.readF32(&g, try gen.apply(&g, x, stamp.message));
            defer a.free(out);
            const want = try fx.tensor("outputs", label);
            const d_out = ops.maxAbs(out, want.data);
            std.debug.print("[watermark] {s} {d}: max|d| wm {e:.3} out {e:.3} (peak {e:.3})\n", .{ label, want.size(), d_wm, d_out, ops.peak(want.data) });

            // f32 on the device against torch's f32: four strided convs down, two 2-layer LSTM stacks and
            // four transposed convs back up, at output peaks up to 0.9. The measured worst case here is
            // 8.6e-7 (`tones_other`, the watermark), about one part in 1e6 of the peak; the same test against
            // the model-state-dict spelling of the weights peaks at 9.1e-7. The bound is twice the worst.
            try testing.expect(d_wm <= 2e-6 and d_out <= 2e-6);
        }
    }
}
