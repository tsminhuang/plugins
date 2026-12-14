#!/usr/bin/env python3
"""The fixture of `campplus.zig`: the CAM++ encoder end to end against ONNX Runtime, and its stages.

    fixtures_campplus.py <out directory> [--onnx <campplus.onnx>] [--converter <tools/onnx_to_safetensors.py>]
                         [--engine <engine.json>]

The reference is `renderer-v2/spk.py:15-30` at `458703a485`: a 16 kHz mono f32 waveform through torchaudio's Kaldi
fbank (80 bins, dither 0), the per-utterance column mean subtracted, ONNX Runtime on the CPU, then the embedding
L2-normalised with a 1e-8 floor. Five speech-like waveforms: 0.3 s (the reference's 0.2 s minimum plus a frame),
1.0 s, 3.0 s, 10.0 s, and 3.0 s with a silent stretch that reaches the fbank's power floor.

`outputs` holds each embedding; for the 1.0 s case it also holds three stage outputs, read by running the same graph
with `/head/Reshape_output_0` (the frequency-channel module's `[320,T]`), `/xvector/stats/Concat_output_0` (the
pooled mean and unbiased standard deviation, `[1024]`) and the graph's own `output` (the 192-vector before the
L2 normalisation) appended as outputs. The weights are the converter's file, named by `weights`; the geometry the
code cannot read from the weights is copied from its sidecar.
"""

import sys


def main(argv):
    import argparse
    import hashlib
    import json
    import subprocess
    from pathlib import Path

    import numpy as np
    import onnx
    import torch
    import torchaudio
    from onnx import TensorProto, helper
    from onnx import numpy_helper

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--onnx", type=Path, default=Path("/tmp/bm/v2/campplus/campplus.onnx"))
    ap.add_argument("--converter", type=Path, default=Path(__file__).with_name("onnx_to_safetensors.py"))
    ap.add_argument("--engine", type=Path, default=None, help="an engine fixture's engine.json, for the anchor chunk")
    a = ap.parse_args(argv)

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "campplus.safetensors"
    subprocess.run([sys.executable, str(a.converter), str(a.onnx), str(weights)], check=True)
    sidecar = json.loads((out / "campplus.safetensors.json").read_text())
    digest = hashlib.sha256(a.onnx.read_bytes()).hexdigest()
    if sidecar["source"]["sha256"] != digest:
        raise SystemExit("the converter's sidecar describes another file")

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(a.onnx), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # The same graph with three intermediates appended as outputs. `output` is already one: the 192-vector
    # after the projection's BatchNorm and before `spk.py:30`'s normalisation.
    staged = onnx.load(str(a.onnx))
    for name in ("/head/Reshape_output_0", "/xvector/stats/Concat_output_0"):
        staged.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    stage_session = ort.InferenceSession(staged.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])

    def waveform(seed, seconds, quiet=None):
        g = torch.Generator().manual_seed(seed)
        n = int(round(seconds * 16000))
        t = torch.arange(n, dtype=torch.float32) / 16000
        wav = 0.06 * torch.sin(2 * torch.pi * 120 * t) + 0.03 * torch.sin(2 * torch.pi * 240 * t)
        wav = wav + 0.02 * torch.sin(2 * torch.pi * 1800 * t) + 0.01 * torch.sin(2 * torch.pi * 3500 * t)
        wav = wav * (0.5 + 0.5 * torch.sin(2 * torch.pi * 3 * t))  # syllable-rate envelope
        wav = wav + 0.004 * torch.randn(n, generator=g)
        if quiet is not None:
            wav[quiet[0] : quiet[1]] = 0.0
        return wav

    def fbank(wav):
        import torchaudio.compliance.kaldi as kaldi

        f = kaldi.fbank(wav[None], num_mel_bins=80, dither=0, sample_frequency=16000)
        return f - f.mean(0, keepdim=True)

    def embed(f):
        e = session.run(None, {input_name: f[None].numpy()})[0].reshape(-1).astype(np.float32)
        return e / max(float(np.linalg.norm(e)), 1e-8)

    cases = [
        ("w030", waveform(20261213, 0.3), None),
        ("w100", waveform(20261214, 1.0), None),
        ("w300", waveform(20261215, 3.0), None),
        ("w1000", waveform(20261216, 10.0), None),
        ("w300_silent", waveform(20261217, 3.0), (8000, 16000)),
    ]
    # The two waveforms a real request embeds, from the reference's own recording beside the engine fixture.
    if a.engine is not None:
        recorded = np.asarray(json.loads(a.engine.read_text())["cases"][0]["out_before_watermark"], np.float32)
        cases.append(("anchor", torch.from_numpy(recorded), None))
        cases.append(("long", torch.from_numpy(np.tile(recorded, 4)), None))

    inputs, outputs = {}, {}
    for name, wav, _quiet in cases:
        f = fbank(wav)
        inputs[f"wav_{name}"] = wav.tolist()
        inputs[f"fbank_{name}"] = f.tolist()
        outputs[f"embedding_{name}"] = embed(f).tolist()

    # The 1.0 s case's stages, in the layout the module's own tensors have: [T, 320] after the channel/frequency
    # flattening (the ONNX keeps [320, T]), [1024] pooled, [192] before normalisation.
    name = "w100"
    f = fbank(cases[1][1])
    got = stage_session.run(None, {input_name: f[None].numpy()})
    outputs["pre_norm"] = np.asarray(got[0], np.float32).reshape(-1).tolist()
    outputs["fcm"] = np.transpose(np.asarray(got[1], np.float32)[0], (1, 0)).tolist()
    outputs["pooled"] = np.asarray(got[2], np.float32).reshape(-1).tolist()

    (out / "campplus.json").write_text(
        json.dumps(
            {
                "module": "campplus",
                "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "rev": "458703a485", "file": "renderer-v2/spk.py:15-30"},
                "source": sidecar["source"],
                "weights": weights.name,
                "geometry": sidecar["geometry"],
                "inputs": inputs,
                "outputs": outputs,
                "versions": {
                    "torch": torch.__version__,
                    "torchaudio": torchaudio.__version__,
                    "onnxruntime": ort.__version__,
                    "onnx": onnx.__version__,
                    "numpy": np.__version__,
                    "python": sys.version.split()[0],
                },
            },
            separators=(",", ":"),
        )
        + "\n"
    )
    print(f"wrote {out / 'campplus.json'} ({weights.name}: {sidecar['params']} params, {weights.stat().st_size} bytes)")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
