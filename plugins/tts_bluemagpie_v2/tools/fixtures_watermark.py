#!/usr/bin/env python3
"""The fixture of watermark.zig: the AudioSeal generator's watermark for short 16 kHz waveforms.

    fixtures_watermark.py <out directory>      writes watermark.json and watermark.safetensors there

Unlike the other fixtures of this plugin, the weights are the real ones: the public stock checkpoint of the
network the reference loads (`facebook/audioseal` → `generator_base.pth`), because `watermark/generator.pth`
ships inside the (gated) speech bundle. The checkpoint is written to safetensors with its own key names and
torch's weight-norm pair (`weight_g`, `weight_v`) intact, so the Zig loader resolves them the way the
reference's `load_state_dict` does.

torch is the reference for every number in watermark.json:

    AudioSeal.load_generator(<checkpoint>, nbits=16).eval().get_watermark(x, 16000, message=bits)

is `renderer-v5/watermark.py:31-44` (`generator` and `apply`), the only part of that file the plugin ports.

    python3 fixtures_watermark.py /tmp/bm/v2/fx/watermark
"""

import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path("/tmp/bm/v2/py-watermark")))  # audioseal 0.2.1, installed with --target

from audioseal import AudioSeal  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

SR = 16000
MODEL_ID = 0xB202  # watermark.py:14
OTHER_ID = 0x1234
CHECKPOINT = Path("/tmp/bm/v2/audioseal/generator_base.pth")
SEED = 20261213


def bits(value, n=16):
    """watermark.py:19-20."""
    return torch.tensor([[(value >> (n - 1 - i)) & 1 for i in range(n)]], dtype=torch.int32)


def signals():
    g = torch.Generator().manual_seed(SEED)
    n = 8000  # half a second: 25 encoder frames after the SEANet's padding

    noise = 0.15 * torch.randn(n, generator=g)
    t = torch.arange(n, dtype=torch.float32) / SR
    tones = 0.4 * (
        torch.sin(2 * torch.pi * 220 * t)
        + 0.5 * torch.sin(2 * torch.pi * 660 * t + 0.7)
        + 0.25 * torch.sin(2 * torch.pi * 1500 * t + 1.9)
    )
    clicks = torch.zeros(n)
    for k in range(0, n, 997):
        span = min(n - k, 160)
        clicks[k : k + span] += torch.linspace(0.9, 0.0, span)
    return {"noise": noise, "tones": tones, "clicks": clicks}


def main(out: Path, checkpoint_path: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    checkpoint = torch.load(checkpoint_path or CHECKPOINT, map_location="cpu", weights_only=False)
    state = checkpoint["model"]

    save_file({k: v.contiguous() for k, v in state.items()}, str(out / "watermark.safetensors"))

    generator = AudioSeal.load_generator(str(checkpoint_path or CHECKPOINT), nbits=16).eval()
    assert generator.normalizer is None, "the reference leaves the normalizer off (builder.py:119-121)"

    inputs, outputs = {}, {}
    with torch.no_grad():
        for name, x in signals().items():
            sig = x.view(1, 1, -1)
            inputs[name] = x.tolist()
            for tag, value in (("model", MODEL_ID), ("other", OTHER_ID)):
                wm = generator.get_watermark(sig, SR, message=bits(value))
                inputs[f"{name}_{tag}_wm"] = wm.view(-1).tolist()
                outputs[f"{name}_{tag}"] = (sig + wm).clamp_(-1, 1).view(-1).tolist()

    (out / "watermark.json").write_text(
        json.dumps(
            {
                "module": "watermark",
                "weights": "watermark.safetensors",
                "inputs": {**inputs, "message_model": bits(MODEL_ID).view(-1).tolist(), "message_other": bits(OTHER_ID).view(-1).tolist()},
                "outputs": outputs,
                "message_model": MODEL_ID,
                "message_other": OTHER_ID,
                "reference": {
                    "package": "audioseal 0.2.1 (PyPI, Meta facebookresearch/audioseal)",
                    "entry": "AudioSeal.load_generator(checkpoint, nbits=16).eval().get_watermark(x, 16000, message)",
                    "checkpoint": "facebook/audioseal generator_base.pth",
                    "sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                    "sample_rate": SR,
                    "message_model": MODEL_ID,
                    "message_other": OTHER_ID,
                    "nbits": 16,
                    "weight_norm": "weight_g/weight_v as shipped; the loader resolves them",
                },
                "seed": SEED,
            }
        )
    )
    print(f"wrote {out / 'watermark.json'} and watermark.safetensors")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", type=Path, default=None, help="the bundle's watermark/generator.pth")
    a = ap.parse_args()
    main(a.out, a.weights)
