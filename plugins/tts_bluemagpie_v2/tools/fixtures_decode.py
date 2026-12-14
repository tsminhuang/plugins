#!/usr/bin/env python3
"""The fixture of decode.zig: torch's own waveforms from the reference decoder at the release geometry.

    tools/fixtures_decode.py <out directory> [--repo <BlueMagpie-TTS-v2 checkout>] [--weights <codec32_semantic_vae.pt>]

Writes `<out>/decode.json` and `<out>/decode.safetensors`.  The speech weights are gated, so without `--weights`
the module is built by the reference constructor (default init) under a fixed seed, entirely at the release
geometry: latent_dim 32, dim 1024, inter 3072, n50 4, n100 12 (`renderer-v4/semvae.py:57`), 103,897,730
parameters.  The same generator reruns with the checkpoint once it lands: `--weights` reads `args` and `G`/`G_ema`
the way `renderer-v4/semvae.py:113-118` does and keeps the checkpoint's own `latent_mean`/`latent_std`.

Every number in the JSON comes from the reference: `CausalVocosDecoder.forward` (`decoder/model.py:86-96`) for the
raw waveform and the head output, and `Engine.decode`'s rule (`renderer-v5/engine.py:437-442`) for the padded
ones.  The latents are seeded random `[1, T, 32]` at unit scale, as the flow hands them over.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

SEED = 20261213
REFERENCE_REVISION = "458703a485"


def load_reference(repo: Path):
    sys.path.insert(0, str(repo / "decoder"))
    from model import CausalVocosDecoder  # noqa: PLC0415

    return CausalVocosDecoder


def main(out: Path, repo: Path, weights: Path | None, flow: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    CausalVocosDecoder = load_reference(repo)

    args = {"latent_dim": 32, "dim": 1024, "inter": 3072, "n50": 4, "n100": 12, "window": "centered-past"}
    mean = std = None
    if weights is not None:
        blob = torch.load(weights, map_location="cpu", weights_only=False)
        state = blob["G_ema"] if "G_ema" in blob else blob["G"]
        # The checkpoint nests the decoder under `decoder.`; the pack and the Zig reader keep that prefix, the
        # module's own state_dict does not.
        state = {k[len("decoder."):]: v.float() for k, v in state.items() if k.startswith("decoder.")}
        args = {**args, **{k: v for k, v in blob["args"].items() if k in ("latent_dim", "dim", "inter", "n50", "n100", "window")}}
        mean, std = state["latent_mean"], state["latent_std"]
    else:
        # Buffers the checkpoint carries as data; non-identity so the normalisation is exercised.
        mean, std = 0.25 * torch.randn(args["latent_dim"]), torch.exp(0.3 * torch.randn(args["latent_dim"]))

    dec = CausalVocosDecoder(
        latent_dim=args["latent_dim"], dim=args["dim"], inter=args["inter"], n50=args["n50"], n100=args["n100"],
        latent_mean=mean, latent_std=std, window=args["window"],
    )
    if weights is not None:
        dec.load_state_dict(state)
    dec.eval().requires_grad_(False)

    if flow is not None:
        # The real latents the released flow produced for the real sentence: its Euler sample and its own noise.
        import json

        recorded = json.loads((flow / "flow.json").read_text())["cases"][0]["samples"]
        z9 = torch.tensor(recorded[0]["latent"], dtype=torch.float32)
        z10 = torch.tensor(recorded[0]["z0"], dtype=torch.float32)
    else:
        z9, z10 = torch.randn(1, 9, args["latent_dim"]), torch.randn(1, 10, args["latent_dim"])
    inputs = {"latent9": z9, "latent10": z10}
    outputs = {}
    captured = {}

    def grab_head(_module, _inputs, output):
        captured["head9"] = output.detach()

    handle = dec.head.register_forward_hook(grab_head)
    with torch.no_grad():
        outputs["wave9_raw"] = dec(z9.transpose(1, 2))[0].float()
    handle.remove()
    outputs["head9"] = captured["head9"][0].float()

    def engine_decode(z):
        # renderer-v5/engine.py:437-442
        T = z.shape[1]
        padded = torch.cat([z, z[:, -1:].expand(-1, 3, -1)], 1)
        with torch.no_grad():
            return dec(padded.transpose(1, 2))[0].float()[: T * 320]

    outputs["wave9"] = engine_decode(z9)
    outputs["wave10"] = engine_decode(z10)

    dec.istft.mode = "strict"
    with torch.no_grad():
        outputs["wave10_strict"] = dec(z10.transpose(1, 2))[0].float()
    dec.istft.mode = args["window"]

    state = {f"decoder.{k}": v.detach().float().contiguous() for k, v in dec.state_dict().items()}
    save_file(state, str(out / "decode.safetensors"), metadata={"format": "pt"})
    params = sum(v.numel() for v in state.values())

    try:
        revision = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        revision = ""

    doc = {
        "module": "decode",
        "weights": "decode.safetensors",
        "reference": f"OpenFormosa/BlueMagpie-TTS-v2 @ {REFERENCE_REVISION}",
        "reference_head": revision,
        "seed": SEED,
        "weight_source": "checkpoint" if weights is not None else "reference constructor, default init, seeded",
        "latent_source": "the released flow's own sample and noise" if flow is not None else "seeded random",
        "parameters": params,
        "geometry": {**args, "centered_past": 1 if args["window"] == "centered-past" else 0, "n_fft": 640, "hop": 160},
        "inputs": {k: v.tolist() for k, v in inputs.items()},
        "outputs": {k: v.tolist() for k, v in outputs.items()},
    }
    with open(out / "decode.json", "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    sizes = {k: tuple(v.shape) for k, v in outputs.items()}
    print(f"{out/'decode.json'}: {params:,} parameters; " + ", ".join(f"{k}{s}" for k, s in sizes.items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--repo", type=Path, default=Path.home() / "tmp/bluemagpie-v2/repo")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--flow", type=Path, default=None)
    a = p.parse_args()
    main(a.out, a.repo, a.weights, a.flow)
