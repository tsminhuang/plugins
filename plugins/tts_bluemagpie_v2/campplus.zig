//! The CAM++ speaker encoder of `renderer-v2/spk.py:15-30` (`OpenFormosa/BlueMagpie-TTS-v2` at `458703a485`),
//! 192-d, the 3D-Speaker zh-cn 200k checkpoint the reference runs on ONNX Runtime's CPU. `Engine.embed` calls it
//! for a reference waveform (`renderer-v5/engine.py:444-448`) and for the self-anchor whose embedding becomes the
//! voice of every chunk (`engine.py:970-977`); its output is the 192-d unit vector the voice prior samples in
//! (`voice.zig`).
//!
//! The graph is `campplus.onnx` itself (`FunAudioLLM/CosyVoice2-0.5B`, byte-identical to the reference's
//! `third_party/campplus.onnx`, sha256 `a6ac6a63…`, `NOTICE.md:9`; converted by `tools/onnx_to_safetensors.py`),
//! whose readable form is the 3D-Speaker module it was exported from: `FCM` and `CAMPPlus`
//! (`speakerlab/models/campplus/DTDNN.py:13-48,50-115`) over `TDNNLayer`, `CAMDenseTDNNLayer`, `CAMLayer`,
//! `TransitLayer`, `DenseLayer` and `StatsPool` (`speakerlab/models/campplus/layers.py:26-215`).
//!
//! Two facts about the file drive the code. Its BatchNorms are inference statistics, so each is a per-channel
//! affine at `bn_eps` (1e-5) over the stored running mean and variance — nothing is folded here. And the exporter
//! already folded other BatchNorms into the conv in front of them (the whole frequency-channel stack, each dense
//! layer's `nonlinear2` into `linear1`, the last transit into the projection's `out_nonlinear`), so those convs
//! carry a bias and have no BatchNorm after them; being exporter placeholders (`onnx::Conv_*`), their names come
//! from `Geometry` by role.
//!
//! Layouts: a sequence is `[B, T, C]` and a weight `[C_out, K, C_in]`, MLX's own `conv1d`; the frequency-channel
//! module is the one 2-D stage, `[B, 80, T, 1]` channels-last with a torch `[C_out, C_in, 3, 3]` kernel transposed
//! on the way in. `fbank` is `[1, T, 80]` after `spk.py:28`'s per-utterance mean subtraction (the caller subtracts
//! it, as `voice.Fbank.forward` already does); the result is `[192]`, `spk.py:29-30`'s L2 normalisation with its
//! 1e-8 floor.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = @import("ops.zig");
const voice = @import("voice.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Weights = ops.Weights;
const shapeOf = kit.mlx_ops.shape;

pub const Error = ops.Error || error{ BadShape, UnsupportedGeometry };

/// The CAM blocks of `DTDNN.py:80-83`: 12/24/16 dense layers at dilations 1/2/2.
const blocks = 3;

/// The frequency-channel module's twelve convs (`DTDNN.py:13-48`), in the order its forward applies them.
const fcm_convs = 12;

/// `embedding_size` of the exported checkpoint (`DTDNN.py:52`) and `DIM` of the reference (`spk.py:16`).
const dim = 192;

pub const Conv = struct { weight: []const u8, bias: []const u8 };

/// What a forward needs that the weights do not state, as `tools/onnx_to_safetensors.py` derives it from the ONNX
/// graph beside the safetensors it writes.
pub const Geometry = struct {
    /// The `epsilon` of every `BatchNormalization` node (`get_nonlinear`, `layers.py:10-24`, at torch's default).
    bn_eps: f32,
    /// `seg_len` of `CAMLayer.seg_pooling` (`layers.py:100-110`).
    seg_len: u32,
    /// Per CAM block, the dilation of its `linear_local` convs (`DTDNN.py:80-83`).
    dilations: [blocks]i32,
    /// Per CAM block, its layer count (`CAMDenseTDNNBlock`, `layers.py:152-180`).
    splits: [blocks]u32,
    /// The frequency-channel module's kernels and the biases its folded BatchNorms left, in apply order.
    fcm: []const Conv,
    /// The TDNN, folded with its `nonlinear`'s BatchNorm (`layers.py:64-67`).
    tdnn: Conv,
    /// Every dense layer's `linear1`, folded with its `nonlinear2`'s BatchNorm, block-major
    /// (`layers.py:140-149`).
    layers: []const Conv,
    /// The last transit, folded with the projection's `out_nonlinear` BatchNorm (`DTDNN.py:88-95`).
    transit3: Conv,

    /// Every name the sidecar stated, which `geometry` copies and `plugin.zig`'s `unload` releases, together with
    /// the two lists: the fixture the sidecar was parsed from is gone by the time `CamPlus.init` or a forward reads a
    /// name, so the names cannot alias it. `CamPlus.geo` is a copy of this struct and aliases the same allocations.
    pub fn deinit(self: *Geometry, a: std.mem.Allocator) void {
        freeConvs(a, self.fcm);
        freeConvs(a, self.layers);
        freeConv(a, self.tdnn);
        freeConv(a, self.transit3);
        self.fcm = &.{};
        self.layers = &.{};
        self.tdnn = .{ .weight = "", .bias = "" };
        self.transit3 = .{ .weight = "", .bias = "" };
    }
};

/// The kernel of one frequency-channel conv (`DTDNN.py:21-27,39-47`): stride along the frequency axis, square
/// kernel, symmetric padding.
const FcmConv = struct { stride: c_int, kernel: c_int, pad: c_int };

/// `Geometry.fcm`'s order: `conv1`, then per layer and block `conv1`/`conv2` and, on block 0, the 1x1 shortcut,
/// then the closing `conv2`.
const fcm_kind = [fcm_convs]FcmConv{
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // conv1
    .{ .stride = 2, .kernel = 3, .pad = 1 }, // layer1.0.conv1
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer1.0.conv2
    .{ .stride = 2, .kernel = 1, .pad = 0 }, // layer1.0.shortcut
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer1.1.conv1
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer1.1.conv2
    .{ .stride = 2, .kernel = 3, .pad = 1 }, // layer2.0.conv1
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer2.0.conv2
    .{ .stride = 2, .kernel = 1, .pad = 0 }, // layer2.0.shortcut
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer2.1.conv1
    .{ .stride = 1, .kernel = 3, .pad = 1 }, // layer2.1.conv2
    .{ .stride = 2, .kernel = 3, .pad = 1 }, // conv2
};

pub const CamPlus = struct {
    w: *const Weights,
    geo: Geometry,
    /// The fbank width the frequency-channel module expects (80).
    feat: u32,
    /// The flattened fan-in of the TDNN (`m_channels * feat / 8`, 320).
    tdnn_in: u32,

    /// The checkpoint's tensors by the roles `geo` names, every shape checked against the structure the forward
    /// derives: a missing tensor is `MissingTensor`, a disagreeing shape `UnsupportedGeometry`.
    pub fn init(w: *const Weights, geo: Geometry) Error!CamPlus {
        if (!(geo.bn_eps > 0) or geo.bn_eps >= 1) return error.UnsupportedGeometry;
        if (geo.seg_len < 2 or geo.seg_len > 1 << 14) return error.UnsupportedGeometry;
        if (geo.fcm.len != fcm_convs) return error.UnsupportedGeometry;
        var split_sum: usize = 0;
        for (geo.splits) |s| {
            if (s == 0 or s > 512) return error.UnsupportedGeometry;
            split_sum += s;
        }
        if (geo.layers.len != split_sum) return error.UnsupportedGeometry;
        for (geo.dilations) |d| if (d < 1 or d > 64) return error.UnsupportedGeometry;

        // The frequency-channel module: `m` channels, 3x3 kernels except the two 1x1 shortcuts.
        const m = (try rank(w, geo.fcm[0].weight, 4))[0];
        if (m <= 0) return error.UnsupportedGeometry;
        for (geo.fcm, 0..) |conv, i| {
            const kind = fcm_kind[i];
            if ((kind.kernel == 1) != (i == 3 or i == 8)) return error.UnsupportedGeometry;
            const sh = try rank(w, conv.weight, 4);
            if (sh[0] != m or sh[1] != (if (i == 0) @as(c_int, 1) else m) or sh[2] != kind.kernel or sh[3] != kind.kernel)
                return error.UnsupportedGeometry;
            try widthOf(w, conv.bias, m);
        }

        // The TDNN folds the frequency axis into channels: `m * feat / 8` in, after three stride-2 frequency pools.
        const tw = try rank(w, geo.tdnn.weight, 3);
        if (@rem(tw[1], m) != 0 or tw[2] != 5) return error.UnsupportedGeometry;
        const feat = @as(u32, @intCast(@divTrunc(tw[1], m))) * 8;
        if (feat == 0 or feat > 4096) return error.UnsupportedGeometry;
        try widthOf(w, geo.tdnn.bias, tw[0]);

        var ch: c_int = tw[0];
        var growth: c_int = 0;
        var bn_channels: c_int = 0;
        var reduction: c_int = 0;
        var li: usize = 0;
        var pre: [96]u8 = undefined;
        var name: [128]u8 = undefined;
        for (0..blocks) |b| {
            var i: u32 = 0;
            while (i < geo.splits[b]) : (i += 1) {
                const folded = geo.layers[li];
                li += 1;
                const dense: []const u8 = std.fmt.bufPrint(&pre, "xvector.block{d}.tdnnd{d}", .{ b + 1, i + 1 }) catch return error.MissingTensor;
                const base: []const u8 = std.fmt.bufPrint(&name, "{s}.cam_layer", .{dense}) catch return error.MissingTensor;
                // `nonlinear1`: an affine BatchNorm on this layer's input (`layers.py:132-136`).
                var act: [128]u8 = undefined;
                inline for (.{ "running_mean", "running_var", "weight", "bias" }) |part| {
                    try widthOf(w, std.fmt.bufPrint(&act, "{s}.nonlinear1.batchnorm.{s}", .{ dense, part }) catch return error.MissingTensor, ch);
                }
                // `linear1`, folded with `nonlinear2` (`layers.py:137-139`).
                const lin = try rank(w, folded.weight, 3);
                if (lin[1] != ch or lin[2] != 1) return error.UnsupportedGeometry;
                try widthOf(w, folded.bias, lin[0]);
                // `cam_layer`: the local conv and the two squeeze-excitation convs (`layers.py:70-110`).
                var cb: [128]u8 = undefined;
                const local = try rank(w, try fmt(&cb, "{s}.linear_local.weight", .{base}), 3);
                if (local[2] != 3) return error.UnsupportedGeometry;
                const se = try rank(w, try fmt(&cb, "{s}.linear1.weight", .{base}), 3);
                if (se[1] != local[1] or se[2] != 1) return error.UnsupportedGeometry;
                try widthOf(w, try fmt(&cb, "{s}.linear1.bias", .{base}), se[0]);
                const out = try rank(w, try fmt(&cb, "{s}.linear2.weight", .{base}), 3);
                if (out[0] != local[0] or out[1] != se[0] or out[2] != 1) return error.UnsupportedGeometry;
                try widthOf(w, try fmt(&cb, "{s}.linear2.bias", .{base}), out[0]);
                if (local[0] <= 0 or local[1] <= 0 or se[0] <= 0) return error.UnsupportedGeometry;
                if (i == 0) {
                    growth = local[0];
                    bn_channels = local[1];
                    if (@rem(bn_channels, se[0]) != 0) return error.UnsupportedGeometry;
                    reduction = @divTrunc(bn_channels, se[0]);
                } else if (local[0] != growth or local[1] != bn_channels or @divTrunc(bn_channels, se[0]) != reduction) {
                    return error.UnsupportedGeometry;
                }
                if (lin[0] != bn_channels) return error.UnsupportedGeometry;
                ch += growth;
            }
            // `TransitLayer`: a BatchNorm, then a 1x1 conv that halves the channels (`layers.py:183-196`). The last
            // one also carries the projection's `out_nonlinear` BatchNorm, folded (`DTDNN.py:88-92`).
            var tb: [128]u8 = undefined;
            const transit: []const u8 = std.fmt.bufPrint(&tb, "xvector.transit{d}", .{b + 1}) catch return error.MissingTensor;
            var bn: [128]u8 = undefined;
            inline for (.{ "running_mean", "running_var", "weight", "bias" }) |part| {
                try widthOf(w, std.fmt.bufPrint(&bn, "{s}.nonlinear.batchnorm.{s}", .{ transit, part }) catch return error.MissingTensor, ch);
            }
            const folded = if (b + 1 == blocks) geo.transit3 else Conv{
                .weight = try fmt(&bn, "{s}.linear.weight", .{transit}),
                .bias = "",
            };
            const lw = try rank(w, folded.weight, 3);
            if (lw[1] != ch or lw[2] != 1) return error.UnsupportedGeometry;
            if (folded.bias.len != 0) try widthOf(w, folded.bias, lw[0]);
            if (@rem(lw[0], 2) != 0) return error.UnsupportedGeometry;
            ch = lw[0];
        }

        // The projection: the pooled statistics into `embedding_size`, then a non-affine BatchNorm (`layers.py:199-215`).
        const dw = try rank(w, "xvector.dense.linear.weight", 3);
        if (dw[0] != dim or dw[1] != 2 * ch or dw[2] != 1) return error.UnsupportedGeometry;
        try widthOf(w, "xvector.dense.nonlinear.batchnorm.running_mean", dim);
        try widthOf(w, "xvector.dense.nonlinear.batchnorm.running_var", dim);
        return .{ .w = w, .geo = geo, .feat = feat, .tdnn_in = @intCast(tw[1]) };
    }

    /// `[1, T, 80]` of the mean-normalised fbank to the L2-normalised `[192]` (`spk.py:24-30`).
    pub fn forward(self: *const CamPlus, g: *Graph, fbank: Array) Error!Array {
        var c = g.scope();
        defer c.deinit();
        const pooled = try statsPool(&c, try xvector(&c, self, try freqChannel(&c, self, fbank)));
        const norm = try normalise(&c, try project(&c, self, pooled));
        return g.keep(try c.reshape(norm, &.{@as(c_int, dim)}));
    }
};

/// `FCM.forward` (`DTDNN.py:39-48`): `[1, T, 80]` → `[1, T, 320]`, the frequency axis pooled 80 → 40 → 20 → 10 and
/// flattened into channels.
fn freqChannel(parent: *Graph, self: *const CamPlus, fbank: Array) Error!Array {
    var g = parent.scope();
    defer g.deinit();
    const sh = shapeOf(fbank);
    if (sh.len != 3 or sh[0] != 1 or sh[2] != @as(c_int, @intCast(self.feat)) or sh[1] < 2)
        return error.BadShape;
    const x = if (mlx.mlx_array_dtype(fbank) == .float32) fbank else try g.astype(fbank, .float32);

    // The map is [B, 80, T, 1]: frequency is the 2-D kernel's first axis, time the second (`DTDNN.py:23-27`).
    var h = try g.expandDims(try g.transpose(x, &.{ 0, 2, 1 }), -1);
    h = try relu(&g, try fcmConv(&g, self, h, 0));
    var idx: usize = 1;
    for (0..2) |_| {
        for (0..2) |block| {
            const skip = h;
            h = try relu(&g, try fcmConv(&g, self, h, idx));
            idx += 1;
            h = try fcmConv(&g, self, h, idx);
            idx += 1;
            // `out += self.shortcut(x)` (`DTDNN.py:248-253`): block 0's 1x1 conv, else the empty `nn.Sequential`
            // that is the identity, so the residual is added on both blocks.
            if (block == 0) {
                h = try g.add(h, try fcmConv(&g, self, skip, idx));
                idx += 1;
            } else {
                h = try g.add(h, skip);
            }
            h = try relu(&g, h);
        }
    }
    h = try relu(&g, try fcmConv(&g, self, h, idx));
    idx += 1;
    if (idx != fcm_convs) return error.UnsupportedGeometry;

    // `out.reshape(shape[0], shape[1] * shape[2], shape[3])` (`DTDNN.py:45-47`), channel-major like the torch
    // tensor: `[B, F, T, C]` → `[B, T, C, F]` → `[B, T, C * F]`.
    const map = shapeOf(h);
    if (map[1] * map[3] != @as(c_int, @intCast(self.tdnn_in))) return error.BadShape;
    return parent.keep(try g.reshape(try g.transpose(h, &.{ 0, 2, 3, 1 }), &.{ map[0], map[2], map[1] * map[3] }));
}

/// One frequency-channel conv, its folded BatchNorm's bias added (`DTDNN.py:21-27,39-47`).
fn fcmConv(g: *Graph, self: *const CamPlus, x: Array, i: usize) Error!Array {
    const kind = fcm_kind[i];
    const kernel = try g.transpose(try ops.weight(self.w, self.geo.fcm[i].weight), &.{ 0, 2, 3, 1 });
    const y = try g.call(mlx.mlx_conv2d, .{
        x, kernel, kind.stride, @as(c_int, 1), kind.pad, kind.pad, @as(c_int, 1), @as(c_int, 1), @as(c_int, 1),
    });
    return g.add(y, try ops.weight(self.w, self.geo.fcm[i].bias));
}

/// The TDNN and the three dense blocks with their transits (`CAMPPlus.forward`, `DTDNN.py:111-115`):
/// `[1, T, tdnn_in]` → `[1, T', 512]`.
fn xvector(parent: *Graph, self: *const CamPlus, x: Array) Error!Array {
    var g = parent.scope();
    defer g.deinit();
    var pre: [96]u8 = undefined;
    var name: [128]u8 = undefined;
    var h = try relu(&g, try conv1(&g, x, try ops.weight(self.w, self.geo.tdnn.weight), try ops.weight(self.w, self.geo.tdnn.bias), 2, 2, 1));
    var li: usize = 0;
    for (0..blocks) |b| {
        var i: u32 = 0;
        while (i < self.geo.splits[b]) : (i += 1) {
            const dense: []const u8 = std.fmt.bufPrint(&pre, "xvector.block{d}.tdnnd{d}", .{ b + 1, i + 1 }) catch return error.MissingTensor;
            const folded = self.geo.layers[li];
            li += 1;
            const bn: []const u8 = std.fmt.bufPrint(&name, "{s}.nonlinear1.batchnorm", .{dense}) catch return error.MissingTensor;
            var z = try relu(&g, try batchNorm(&g, self.w, bn, h, self.geo.bn_eps, true));
            z = try relu(&g, try pointwise(&g, z, try ops.weight(self.w, folded.weight), try ops.weight(self.w, folded.bias)));
            h = try g.concat(&.{ h, try cam(&g, self, dense, b, z) }, -1);
        }
        const transit: []const u8 = std.fmt.bufPrint(&pre, "xvector.transit{d}", .{b + 1}) catch return error.MissingTensor;
        const bn: []const u8 = std.fmt.bufPrint(&name, "{s}.nonlinear.batchnorm", .{transit}) catch return error.MissingTensor;
        var z = try relu(&g, try batchNorm(&g, self.w, bn, h, self.geo.bn_eps, true));
        if (b + 1 == blocks) {
            z = try relu(&g, try pointwise(&g, z, try ops.weight(self.w, self.geo.transit3.weight), try ops.weight(self.w, self.geo.transit3.bias)));
        } else {
            const lw = try ops.weight(self.w, try fmt(&name, "{s}.linear.weight", .{transit}));
            z = try pointwise(&g, z, lw, null);
        }
        h = z;
    }
    return parent.keep(h);
}

/// `CAMDenseTDNNLayer.forward` (`layers.py:143-149`) through `CAMLayer` (`layers.py:93-98`): the local 3x3 conv
/// gated by a sigmoid over the utterance mean plus the segment means.
fn cam(parent: *Graph, self: *const CamPlus, dense: []const u8, block: usize, x: Array) Error!Array {
    var g = parent.scope();
    defer g.deinit();
    var name: [128]u8 = undefined;
    const d = self.geo.dilations[block];
    const pad: c_int = @divTrunc(3 - 1, 2) * d; // `(kernel - 1) // 2 * dilation`, `layers.py:137`
    const local_w = try ops.weight(self.w, try fmt(&name, "{s}.cam_layer.linear_local.weight", .{dense}));
    const local = try conv1(&g, x, local_w, null, 1, pad, d);
    const context = try g.add(try g.mean(x, 1, true), try segmentPool(&g, x, self.geo.seg_len));
    const hidden = try relu(&g, try pointwise(
        &g,
        context,
        try ops.weight(self.w, try fmt(&name, "{s}.cam_layer.linear1.weight", .{dense})),
        try ops.weight(self.w, try fmt(&name, "{s}.cam_layer.linear1.bias", .{dense})),
    ));
    const gate = try g.sigmoid(try pointwise(
        &g,
        hidden,
        try ops.weight(self.w, try fmt(&name, "{s}.cam_layer.linear2.weight", .{dense})),
        try ops.weight(self.w, try fmt(&name, "{s}.cam_layer.linear2.bias", .{dense})),
    ));
    return parent.keep(try g.mul(local, gate));
}

/// `CAMLayer.seg_pooling` (`layers.py:100-110`): `F.avg_pool1d(x, seg_len, seg_len, ceil_mode=True)` with each
/// block's mean repeated over its `seg_len` positions; the last block averages only the frames it has, so a short
/// utterance is not diluted by padding.
fn segmentPool(g: *Graph, x: Array, seg_len: u32) Error!Array {
    const sh = shapeOf(x);
    const frames: c_int = sh[1];
    const seg: c_int = @intCast(seg_len);
    if (frames < 2) return error.BadShape;
    const full = @divTrunc(frames, seg);
    const tail = @rem(frames, seg);
    var means: Array = undefined;
    if (full == 0) {
        means = try g.mean(x, 1, true);
    } else {
        const body = try g.reshape(try g.sliceAxis(x, 1, 0, full * seg), &.{ sh[0], full, seg, sh[2] });
        means = try g.reshape(try g.mean(body, 2, true), &.{ sh[0], full, sh[2] });
        if (tail > 0) {
            const rest = try g.mean(try g.sliceAxis(x, 1, full * seg, frames), 1, true);
            means = try g.concat(&.{ means, rest }, 1);
        }
    }
    return g.sliceAxis(try g.repeat(means, seg, 1), 1, 0, frames);
}

/// `StatsPool` (`layers.py:26-37`): the mean and the unbiased standard deviation over time, concatenated.
fn statsPool(parent: *Graph, x: Array) Error!Array {
    var g = parent.scope();
    defer g.deinit();
    const sh = shapeOf(x);
    if (sh.len != 3 or sh[1] < 2) return error.BadShape;
    const mean = try g.mean(x, 1, false);
    const deviation = try g.mean(try g.square(try g.sub(x, try g.expandDims(mean, 1))), 1, false);
    const n: f32 = @floatFromInt(sh[1]);
    const spread = try g.sqrt(try g.mulScalar(deviation, n / (n - 1.0)));
    return parent.keep(try g.concat(&.{ mean, spread }, -1));
}

/// `DenseLayer.forward` (`layers.py:209-215`) with `config_str='batchnorm_'`: the 1x1 projection to `dim`, then a
/// BatchNorm without scale or bias (`layers.py:10-24`).
fn project(parent: *Graph, self: *const CamPlus, x: Array) Error!Array {
    var g = parent.scope();
    defer g.deinit();
    const dw = try ops.weight(self.w, "xvector.dense.linear.weight");
    const sh = shapeOf(dw);
    const y = try g.linear(x, try g.reshape(dw, &.{ sh[0], sh[1] }), null);
    return parent.keep(try batchNorm(&g, self.w, "xvector.dense.nonlinear.batchnorm", y, self.geo.bn_eps, false));
}

/// `torch.nn.functional.normalize(x, dim=-1)` with the reference's 1e-8 floor (`spk.py:30`).
fn normalise(g: *Graph, x: Array) Error!Array {
    const norm = try g.sqrt(try g.sum(try g.square(x), -1, true));
    return g.div(x, try g.maximum(norm, try g.scalarLike(x, 1e-8)));
}

// ── helpers ──

/// A BatchNorm at inference: `(x - mean) / sqrt(var + eps) * scale + bias`, the stored statistics and the graph's
/// epsilon (`layers.py:10-24`); `affine` false is `config_str='batchnorm_'`.
fn batchNorm(g: *Graph, w: *const Weights, base: []const u8, x: Array, eps: f32, affine: bool) Error!Array {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [160]u8 = undefined;
    var b3: [160]u8 = undefined;
    const mean = try ops.weight(w, try fmt(&b0, "{s}.running_mean", .{base}));
    const variance = try ops.weight(w, try fmt(&b1, "{s}.running_var", .{base}));
    const inv = try g.div(try g.scalarLike(x, 1.0), try g.sqrt(try g.addScalar(variance, eps)));
    const scale = if (affine) try g.mul(try ops.weight(w, try fmt(&b2, "{s}.weight", .{base})), inv) else inv;
    const shift = if (affine)
        try g.sub(try ops.weight(w, try fmt(&b3, "{s}.bias", .{base})), try g.mul(mean, scale))
    else
        try g.neg(try g.mul(mean, scale));
    return g.add(try g.mul(x, scale), shift);
}

/// `nn.Conv1d` over `[B, T, C]`, a torch `[C_out, C_in, K]` kernel transposed to MLX's `[C_out, K, C_in]`.
fn conv1(g: *Graph, x: Array, w: Array, b: ?Array, stride: c_int, padding: c_int, dilation: c_int) Error!Array {
    const y = try g.conv1d(x, try g.transpose(w, &.{ 0, 2, 1 }), stride, padding, dilation, 1);
    return if (b) |bias| g.add(y, bias) else y;
}

/// A 1x1 conv, which is `nn.Linear` over the last axis: a torch `[C_out, C_in, 1]` weight read as `[C_out, C_in]`.
fn pointwise(g: *Graph, x: Array, w: Array, b: ?Array) Error!Array {
    const sh = shapeOf(w);
    if (sh.len != 3 or sh[2] != 1) return error.BadShape;
    return g.linear(x, try g.reshape(w, &.{ sh[0], sh[1] }), b);
}

fn relu(g: *Graph, x: Array) Error!Array {
    return g.maximum(x, try g.scalarLike(x, 0.0));
}

fn fmt(buf: []u8, comptime layout: []const u8, args: anytype) Error![]const u8 {
    return std.fmt.bufPrint(buf, layout, args) catch error.MissingTensor;
}

// ── the weights ──

fn rank(w: *const Weights, name: []const u8, r: usize) Error![]const c_int {
    const sh = shapeOf(try ops.weight(w, name));
    return if (sh.len == r) sh else error.UnsupportedGeometry;
}

fn widthOf(w: *const Weights, name: []const u8, n: c_int) Error!void {
    const sh = try rank(w, name, 1);
    if (sh[0] != n) return error.UnsupportedGeometry;
}

// ── tests ──

const testing = std.testing;

fn report(name: []const u8, got: []const f32, want: []const f32, bound: f32) !void {
    try testing.expectEqual(want.len, got.len);
    const d = ops.maxAbs(got, want);
    std.debug.print("[campplus] {s} {d}: max|d| {e:.3} (peak {d:.4})\n", .{ name, got.len, d, ops.peak(want) });
    try testing.expect(d <= bound);
}

/// A nested `[weight, bias]` of names, copied into `a`: the fixture the sidecar was parsed from does not outlive
/// the geometry (`plugin.zig`'s `campplusGeometry` deinits it on return, and `fcmConv` reads the names per forward).
fn convValue(a: std.mem.Allocator, v: std.json.Value) Error!Conv {
    const pair = switch (v) {
        .array => |it| it.items,
        else => return error.BadFixture,
    };
    if (pair.len != 2) return error.BadFixture;
    const weight = switch (pair[0]) {
        .string => |s| s,
        else => return error.BadFixture,
    };
    const bias = switch (pair[1]) {
        .string => |s| s,
        else => return error.BadFixture,
    };
    return .{ .weight = try a.dupe(u8, weight), .bias = try a.dupe(u8, bias) };
}

fn convList(a: std.mem.Allocator, v: std.json.Value) Error![]Conv {
    const items = switch (v) {
        .array => |it| it.items,
        else => return error.BadFixture,
    };
    const out = try a.alloc(Conv, items.len);
    for (items, 0..) |item, i| {
        out[i] = convValue(a, item) catch |err| {
            freeConvs(a, out[0..i]);
            a.free(out);
            return err;
        };
    }
    return out;
}

/// One copied pair back to `a` (an empty bias is the empty slice, never an allocation).
fn freeConv(a: std.mem.Allocator, c: Conv) void {
    if (c.weight.len != 0) a.free(@constCast(c.weight));
    if (c.bias.len != 0) a.free(@constCast(c.bias));
}

fn freeConvs(a: std.mem.Allocator, convs: []const Conv) void {
    for (convs) |c| freeConv(a, c);
    a.free(convs);
}

fn intValue(v: std.json.Value) Error!u32 {
    return switch (v) {
        .integer => |i| if (i < 0) error.BadFixture else @intCast(i),
        .float => |f| if (f < 0 or @floor(f) != f) error.BadFixture else @intFromFloat(f),
        else => error.BadFixture,
    };
}

/// The converter's sidecar (`tools/onnx_to_safetensors.py`'s `geometry`), read from the same JSON shape as a fixture,
/// for the plugin's load (`plugin.zig`).
pub fn sidecarGeometry(a: std.mem.Allocator, fx: *ops.Fixture) Error!Geometry {
    return geometry(a, fx);
}

/// The fixture's `geometry` object, the converter's sidecar under another name.
fn geometry(a: std.mem.Allocator, fx: *ops.Fixture) Error!Geometry {
    const obj = switch (try ops.Fixture.at(fx.root, "geometry")) {
        .object => |o| o,
        else => return error.BadFixture,
    };
    // The two lists and the two folded convs are copied before anything else can refuse, so a sidecar that fails
    // after them frees them here instead of leaving them to a caller that never receives the geometry.
    const fcm = try convList(a, obj.get("fcm") orelse return error.BadFixture);
    errdefer freeConvs(a, fcm);
    const layers = try convList(a, obj.get("layers") orelse return error.BadFixture);
    errdefer freeConvs(a, layers);
    var geo = Geometry{
        .bn_eps = try fx.number("geometry", "bn_eps"),
        .seg_len = try intValue(obj.get("seg_len") orelse return error.BadFixture),
        .dilations = undefined,
        .splits = undefined,
        .fcm = fcm,
        .tdnn = try convValue(a, obj.get("tdnn") orelse return error.BadFixture),
        .layers = layers,
        .transit3 = try convValue(a, obj.get("transit3") orelse return error.BadFixture),
    };
    errdefer {
        freeConv(a, geo.tdnn);
        freeConv(a, geo.transit3);
    }
    const dils = switch (obj.get("dilations") orelse return error.BadFixture) {
        .array => |it| it.items,
        else => return error.BadFixture,
    };
    const splits = switch (obj.get("splits") orelse return error.BadFixture) {
        .array => |it| it.items,
        else => return error.BadFixture,
    };
    if (dils.len != blocks or splits.len != blocks) return error.BadFixture;
    for (dils, 0..) |d, i| geo.dilations[i] = @intCast(try intValue(d));
    for (splits, 0..) |s, i| geo.splits[i] = try intValue(s);
    return geo;
}

// BLUEMAGPIE_V2_CAMPPLUS_FIXTURE=<a directory made by tools/fixtures_campplus.py>/campplus.json
test "tts_bluemagpie_v2 campplus: the encoder matches onnxruntime stage by stage and end to end" {
    const path = ops.fixturePath("CAMPPLUS") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var fx = try ops.Fixture.open(a, path);
    defer fx.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const geo = try geometry(arena.allocator(), &fx);

    const slash = std.mem.lastIndexOfScalar(u8, path, '/').?;
    var w = try ops.loadFile(a, path[0..slash], try fx.text(null, "weights"));
    defer w.deinit();
    try ops.touch(&w);
    const model = try CamPlus.init(&w, geo);

    var params: usize = 0;
    var it = w.map.iterator();
    while (it.next()) |e| params += @intCast(mlx.mlx_array_size(e.value_ptr.*));
    var name: [64]u8 = undefined;
    const weights_path = try std.fmt.bufPrint(&name, "{s}/{s}", .{ path[0..slash], try fx.text(null, "weights") });
    const file = try std.Io.Dir.openFileAbsolute(io, weights_path, .{});
    const weight_bytes = (try file.stat(io)).size;
    file.close(io);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();
    var key: [64]u8 = undefined;

    // f32 on the device against onnxruntime's CPU f32 through 56 BatchNorms and 52 gated dense layers: every unit
    // vector below lands within 2.1e-6 of the reference's, so 1e-5 is the measured spread with headroom and still
    // far under a wrong op (a missing residual cost 0.26 on a unit vector).
    const cases = [_][]const u8{ "w030", "w100", "w300", "w1000", "w300_silent" };
    for (cases) |label| {
        const f = try ops.array(&g, try fx.tensor("inputs", try fmt(&key, "fbank_{s}", .{label})), .float32);
        const sh = shapeOf(f);
        const x = try g.reshape(f, &.{ 1, sh[0], sh[1] });
        const got = try ops.readF32(&g, try model.forward(&g, x));
        defer a.free(got);
        const want = try fx.tensor("outputs", try fmt(&key, "embedding_{s}", .{label}));
        try report(label, got, want.data, 1e-5);
    }

    // The 1 s case stage by stage, in the module's layouts: the frequency-channel map [T, 320], the pooled
    // statistics [1024], and the 192-vector before `spk.py:30`'s normalisation.
    {
        var stage = g.scope();
        defer stage.deinit();
        const f = try ops.array(&g, try fx.tensor("inputs", "fbank_w100"), .float32);
        const sh = shapeOf(f);
        const fcm = try freqChannel(&stage, &model, try g.reshape(f, &.{ 1, sh[0], sh[1] }));
        const stats = try statsPool(&stage, try xvector(&stage, &model, fcm));
        const pre = try project(&stage, &model, stats);
        const got_fcm = try ops.readF32(&g, fcm);
        defer a.free(got_fcm);
        try report("fcm", got_fcm, (try fx.tensor("outputs", "fcm")).data, 5e-5);
        const got_stats = try ops.readF32(&g, stats);
        defer a.free(got_stats);
        try report("pooled", got_stats, (try fx.tensor("outputs", "pooled")).data, 5e-5);
        const got_pre = try ops.readF32(&g, pre);
        defer a.free(got_pre);
        try report("pre_norm", got_pre, (try fx.tensor("outputs", "pre_norm")).data, 1e-4);
    }

    // The composed path from the waveform, the fbank's own error included.
    {
        const wav = try ops.array(&g, try fx.tensor("inputs", "wav_w300"), .float32);
        const fbank = try voice.Fbank.init(80);
        const got = try ops.readF32(&g, try model.forward(&g, try g.expandDims(try fbank.forward(&g, wav), 0)));
        defer a.free(got);
        try report("w300 via Fbank", got, (try fx.tensor("outputs", "embedding_w300")).data, 1e-5);
    }

    std.debug.print("[campplus] weights {d}: {d} params, {d} bytes\n", .{ w.count(), params, weight_bytes });

    // Latency after warm-up, 20 runs each, one fresh Graph a run so the freed intermediates do not accumulate.
    for ([_]struct { name: []const u8, label: []const u8 }{
        .{ .name = "1s", .label = "w100" },
        .{ .name = "3s", .label = "w300" },
    }) |c| {
        const f = try ops.array(&g, try fx.tensor("inputs", try fmt(&key, "fbank_{s}", .{c.label})), .float32);
        const sh = shapeOf(f);
        const x = try g.reshape(f, &.{ 1, sh[0], sh[1] });
        var runs: [20]f64 = undefined;
        for (0..runs.len + 3) |r| {
            var run = Graph.init(a, s);
            const t0 = std.Io.Clock.awake.now(io);
            try kit.mlx_ops.eval(try model.forward(&run, x));
            const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            run.deinit();
            if (r >= 3) runs[r - 3] = ms;
        }
        std.mem.sort(f64, &runs, {}, std.sort.asc(f64));
        std.debug.print("[campplus] forward {s}: median {d:.3} ms over {d} runs\n", .{ c.name, (runs[9] + runs[10]) / 2, runs.len });
    }

    // A weight of the wrong rank where the TDNN kernel belongs, and one tensor gone, are refused by name.
    {
        const old = w.map.get(geo.tdnn.weight).?;
        const bad = mlx.mlx_array_new_float(0);
        try w.map.put(geo.tdnn.weight, bad);
        try testing.expectError(error.UnsupportedGeometry, CamPlus.init(&w, geo));
        try w.map.put(geo.tdnn.weight, old);
        ops.free(bad);
    }
    {
        const kv = w.map.fetchRemove(geo.tdnn.bias) orelse return error.MissingTensor;
        ops.free(kv.value);
        a.free(kv.key);
        try testing.expectError(error.MissingTensor, CamPlus.init(&w, geo));
    }
}

// The load's own pattern (`plugin.zig`'s `campplusGeometry`): the sidecar is parsed into a `Fixture` that is freed on
// return, so the geometry has to own the names a forward looks up. The pack's real chunk waveforms come from the
// reference beside the engine fixture: `wav_anchor` is a first chunk (3.08 s, rendered once with no voice and then
// embedded, `engine.py:970-977`), `wav_long` is that chunk four times over (12.3 s, near the default `max_chars` 60).
// `tools/fixtures_campplus.py --engine <an engine fixture's engine.json>` writes them; `live-real-weights.env` points
// `BLUEMAGPIE_V2_CAMPPLUS_FIXTURE` at that directory, and a fixture from before that run skips this test.
test "tts_bluemagpie_v2 campplus: the geometry outlives its fixture, and a real chunk embeds" {
    const path = ops.fixturePath("CAMPPLUS") orelse return error.SkipZigTest;
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var fx = try ops.Fixture.open(a, path);
    var fx_open = true;
    // The fixture holds the whole pack's waveforms: every exit after the read frees it, the skip below included.
    defer if (fx_open) fx.deinit();
    if (!hasAnchorCases(&fx)) return error.SkipZigTest;
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadFixture;
    const wname = try aa.dupe(u8, try fx.text(null, "weights"));
    var geo = try geometry(aa, &fx);
    defer geo.deinit(aa);

    const labels = [_][]const u8{ "anchor", "long" };
    var wavs: [labels.len][]f32 = undefined;
    var wants: [labels.len][]f32 = undefined;
    var key: [64]u8 = undefined;
    for (labels, 0..) |label, i| {
        wavs[i] = try aa.dupe(f32, (try fx.tensor("inputs", try fmt(&key, "wav_{s}", .{label}))).data);
        wants[i] = try aa.dupe(f32, (try fx.tensor("outputs", try fmt(&key, "embedding_{s}", .{label}))).data);
    }
    // The fixture dies here, as it does when `campplusGeometry` returns; then the load allocates the tables it keeps,
    // which is where the freed sidecar's arena gets handed out again.
    fx.deinit();
    fx_open = false;
    {
        const churn = try a.alloc(u8, 16 << 20);
        defer a.free(churn);
        @memset(churn, 0xaa);
    }

    var w = try ops.loadFile(a, path[0..slash], wname);
    defer w.deinit();
    try ops.touch(&w);
    const model = try CamPlus.init(&w, geo);

    const s = mlx.mlx_default_gpu_stream_new();
    var g = Graph.init(a, s);
    defer g.deinit();
    const fbank = try voice.Fbank.init(80);
    for (labels, 0..) |label, i| {
        const wav = try g.fromSlice(f32, wavs[i], &.{@intCast(wavs[i].len)});
        const got = try ops.readF32(&g, try model.forward(&g, try g.expandDims(try fbank.forward(&g, wav), 0)));
        defer a.free(got);
        try report(label, got, wants[i], 1e-5);
    }
}

/// Whether `--engine` recorded the two real chunks (a fixture from before that run has only `w0…`).
fn hasAnchorCases(fx: *const ops.Fixture) bool {
    const want = [_]struct { section: []const u8, name: []const u8 }{
        .{ .section = "inputs", .name = "wav_anchor" },
        .{ .section = "inputs", .name = "wav_long" },
        .{ .section = "outputs", .name = "embedding_anchor" },
        .{ .section = "outputs", .name = "embedding_long" },
    };
    inline for (want) |w| {
        const obj = switch (fx.root) {
            .object => |o| o,
            else => return false,
        };
        const sec = obj.get(w.section) orelse return false;
        const entries = switch (sec) {
            .object => |o| o,
            else => return false,
        };
        if (entries.get(w.name) == null) return false;
    }
    return true;
}
