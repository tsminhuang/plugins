#!/usr/bin/env python3
"""The CAM++ speaker encoder's ONNX initializers as a safetensors file, plus the sidecar the loader needs.

    onnx_to_safetensors.py <campplus.onnx> <out.safetensors>

Every initializer keeps its ONNX name and its stored dtype; nothing is renamed, fused or folded here (the folded
frequency-channel convolutions are folded in the file already, so the code must not apply a BatchNorm where the
epoch's graph does not, and <out>.json records which those are indirectly by naming the FCM convs in node order).
The model is `FunAudioLLM/CosyVoice2-0.5B`'s `campplus.onnx`, byte-identical to the reference's
`third_party/campplus.onnx` (`NOTICE.md:9`); the graph is the ground truth, its readable form the 3D-Speaker
`CAMPPlus` module the file was exported from.

The sidecar carries what the weights do not: the source's sha256, its repository and the reference's NOTICE line,
then the geometry — BatchNorm epsilon, the CAM blocks' layer counts and dilations, the segment-pooling window, and
the frequency-channel module's conv kernels and biases in node order (their names are the exporter's `onnx::Conv_*`
placeholders, so they cannot be derived from the model's own key space).
"""

import sys


def main(argv):
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    import onnx
    from onnx import numpy_helper
    from safetensors.numpy import save_file

    if len(argv) != 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    source, out = Path(argv[0]), Path(argv[1])

    model = onnx.load(str(source))
    graph = model.graph
    init = {i.name: i for i in graph.initializer}
    values = {name: numpy_helper.to_array(i) for name, i in init.items()}
    if len(values) != len(graph.initializer):
        raise SystemExit("duplicate initializer name")
    if {str(i.data_type) for i in graph.initializer} != {"1"}:
        raise SystemExit("an initializer is not float32: the loader reads f32 only")

    def attr(node, name):
        for a in node.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return None

    by_name = {n.name: n for n in graph.node}

    def conv_io(node_name):
        n = by_name.get(node_name)
        if n is None or n.op_type != "Conv":
            raise SystemExit(f"missing Conv node {node_name}")
        if n.input[1] not in values or n.input[2] not in values:
            raise SystemExit(f"{node_name}: weight or bias not an initializer")
        return n.input[1], n.input[2]

    # The frequency-channel module in the order its forward applies it: conv1, then per layer per block conv1,
    # conv2 and (block 0 only) the 1x1 shortcut, then conv2 (`DTDNN.py`, `FCM`).
    fcm = ["/head/conv1/Conv"]
    for layer in (1, 2):
        for block in (0, 1):
            fcm += [f"/head/layer{layer}/layer{layer}.{block}/conv1/Conv", f"/head/layer{layer}/layer{layer}.{block}/conv2/Conv"]
            if block == 0:
                fcm.append(f"/head/layer{layer}/layer{layer}.{block}/shortcut/shortcut.0/Conv")
    fcm.append("/head/conv2/Conv")
    fcm = [conv_io(n) for n in fcm]

    def spans(nodes, axis):
        "The one value `axis` takes over `nodes`."
        seen = {tuple(attr(n, "dilations") or (1,)) if axis == "dilations" else tuple(attr(n, "kernel_shape")) for n in nodes}
        if len(seen) != 1:
            raise SystemExit(f"nodes disagree on {axis}: {sorted(seen)}")
        return seen.pop()

    blocks = []
    splits = []
    for b in (1, 2, 3):
        layers = [n for n in graph.node if n.name.startswith(f"/xvector/block{b}/tdnnd") and n.name.endswith("/nonlinear1/batchnorm/BatchNormalization")]
        if not layers:
            raise SystemExit(f"block{b} has no layers")
        splits.append(len(layers))
        local = [n for n in graph.node if n.name.startswith(f"/xvector/block{b}/") and n.name.endswith("/cam_layer/linear_local/Conv")]
        if len(local) != len(layers):
            raise SystemExit(f"block{b}: {len(layers)} layers but {len(local)} CAM convs")
        dils = spans(local, "dilations")
        if len(dils) != 1:
            raise SystemExit(f"block{b}: a 1-D conv with {len(dils)} dilations")
        blocks.append(dils[0])

    pools = [n for n in graph.node if n.op_type == "AveragePool"]
    seg = spans(pools, "kernel_shape")
    if len(seg) != 1:
        raise SystemExit("the segment pool is not one window")

    bns = [n for n in graph.node if n.op_type == "BatchNormalization"]
    eps = {float(attr(n, "epsilon")) for n in bns}
    if len(eps) != 1:
        raise SystemExit(f"BatchNorm epsilons disagree: {eps}")

    m_channels = int(values[fcm[0][0]].shape[0])
    tdnn_in = int(values[conv_io("/xvector/tdnn/linear/Conv")[0]].shape[1])
    growth = int(values["xvector.block1.tdnnd1.cam_layer.linear_local.weight"].shape[0])
    bn_channels = int(values["xvector.block1.tdnnd1.cam_layer.linear_local.weight"].shape[1])
    reduction = bn_channels // int(values["xvector.block1.tdnnd1.cam_layer.linear1.weight"].shape[0])
    embedding = int(values["xvector.dense.linear.weight"].shape[0])
    if tdnn_in % m_channels:
        raise SystemExit("the frequency-channel output does not divide into the TDNN")
    feat_dim = 8 * tdnn_in // m_channels

    # The layers whose BatchNorm the exporter folded into the conv (no BN node follows them): their weights carry
    # the geometry and have only placeholder names, so the sidecar lists them by role.
    folded = {
        "tdnn": conv_io("/xvector/tdnn/linear/Conv"),
        "transit3": conv_io("/xvector/transit3/linear/Conv"),
        "layers": [conv_io(f"/xvector/block{b}/tdnnd{i}/linear1/Conv") for b in (1, 2, 3) for i in range(1, splits[b - 1] + 1)],
    }
    for role, pair in [("tdnn", folded["tdnn"]), ("transit3", folded["transit3"])] + [("layers", p) for p in folded["layers"]]:
        if not all(name in values for name in pair):
            raise SystemExit(f"{role}: a folded conv is not an initializer: {pair}")

    out.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: np.ascontiguousarray(a) for name, a in values.items()}, str(out))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    sidecar = {
        "source": {"file": source.name, "sha256": digest, "bytes": source.stat().st_size},
        "repository": "FunAudioLLM/CosyVoice2-0.5B",
        "reference": {
            "repo": "OpenFormosa/BlueMagpie-TTS-v2",
            "rev": "458703a485",
            "path": "third_party/campplus.onnx",
            "notice": "NOTICE.md:9: the ONNX file distributed with FunAudioLLM/CosyVoice, unchanged",
        },
        "graph": {"ir_version": model.ir_version, "opset": [o.version for o in model.opset_import]},
        "tensors": len(values),
        "params": int(sum(a.size for a in values.values())),
        "geometry": {
            "bn_eps": eps.pop(),
            "dilations": blocks,
            "splits": splits,
            "seg_len": seg[0],
            "feat_dim": feat_dim,
            "m_channels": m_channels,
            "growth_rate": growth,
            "bn_channels": bn_channels,
            "reduction": reduction,
            "embedding": embedding,
            "fcm": [list(p) for p in fcm],
            "tdnn": list(folded["tdnn"]),
            "layers": [list(p) for p in folded["layers"]],
            "transit3": list(folded["transit3"]),
        },
    }
    sidecar_path = out.with_name(out.name + ".json")
    sidecar_path.write_text(json.dumps(sidecar, separators=(",", ":")) + "\n")
    print(f"{out}: {len(values)} tensors, {sidecar['params']} params; {sidecar_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
