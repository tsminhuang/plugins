#!/usr/bin/env python3
"""The fixture of voice.zig: the voice prior's velocity and sample, and the speaker front end's Kaldi fbank.

    fixtures_voice.py <out directory> [--repo <BlueMagpie-TTS-v2 checkout>] [--weights <voice_prior.pt>]

Without `--weights` the prior is the reference `VoicePrior` (`renderer-v5/voice_prior.py:37-58`) at the release
geometry (width 1024, depth 8) with every Linear and LayerNorm at torch's default initialization and the same
seeded RNG for all of it; the reference's constructor zero-initializes the residual `b` of every block
(`voice_prior.py:33-34`), which would make the blocks dead weight at random init, so they are reset too. With
`--weights` the checkpoint's `ema` is loaded instead (`voice_prior.py:76-78`), for the rerun on the real bundle.

Every number is the reference's own: the velocity is `VoicePrior.forward` at five ODE times, the samples are
`sample`'s Euler loop (`voice_prior.py:60-73`) with its random draw replaced by an injected noise (the caller
supplies it; the reference multiplies it by the temperature at the draw, `voice_prior.py:65`), guidance 2.0 and
32 steps as `engine.py:103,275-283` call it. The fbank is `renderer-v2/spk.py:26-28`: torchaudio's Kaldi fbank
(80 bins, dither 0, 16 kHz) then the per-utterance mean subtraction; its Povey window and mel bank table are dumped
too (`_feature_window_function`, `get_mel_banks(80, 512, 16000, 20, 0, 100, -500, 1.0)` padded with one zero
column), the two `voice_plan.zig` rebuilds.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torchaudio
from safetensors.torch import save_file

REF_REV = "458703a485"


def load_reference(repo: Path, rel: str, name: str):
    """The reference folder has a hyphen, so the file is imported by path (`renderer-v5/voice_prior.py`)."""
    path = repo / rel
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ref_fbank(wav: torch.Tensor) -> torch.Tensor:
    """`renderer-v2/spk.py:26-28` verbatim, with the ONNX call left out."""
    import torchaudio.compliance.kaldi as kaldi

    x = wav[None]
    f = kaldi.fbank(x, num_mel_bins=80, dither=0, sample_frequency=16000)
    return f - f.mean(0, keepdim=True)


def sample_with_noise(prior, x0: torch.Tensor, style: torch.Tensor | None, guidance: float, steps: int) -> torch.Tensor:
    """`VoicePrior.sample` (`voice_prior.py:60-73`) with the drawn noise replaced by `x0`."""
    n = x0.shape[0]
    has = torch.full((n,), style is not None)
    style = style.expand(n, -1, -1) if style is not None else torch.zeros(n, 2, 1536)
    x = x0
    for k in range(steps):
        t = torch.full((n,), k / steps)
        v = prior(x, t, style, has)
        if guidance != 1.0 and has.any():
            u = prior(x, t, style, torch.zeros_like(has))
            v = u + guidance * (v - u)
        x = x + v / steps
    return torch.nn.functional.normalize(x, dim=-1)


def waveform(seed: int, length: int, quiet: slice | None) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(length, dtype=torch.float32) / 16000
    wav = 0.08 * torch.sin(2 * torch.pi * 220 * t) + 0.04 * torch.sin(2 * torch.pi * 733 * t)
    wav = wav + 0.02 * torch.randn(length, generator=g)
    wav = wav * (0.4 + 0.6 * torch.linspace(0, 1, length))
    if quiet is not None:
        wav[quiet] = 0.0
    return wav


def main(out: Path, repo: Path, weights: Path | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seed = 20261213
    width, depth = 1024, 8

    ref = load_reference(repo, "renderer-v5/voice_prior.py", "voice_prior_ref")
    torch.manual_seed(seed)
    prior = ref.VoicePrior(width=width, depth=depth).eval()
    if weights is not None:
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        assert (ck["config"]["width"], ck["config"]["depth"]) == (width, depth), ck["config"]
        prior.load_state_dict(ck["ema"])
    else:
        prior.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)

    inputs, outputs = {}, {}
    with torch.no_grad():
        # Velocity at five ODE times, conditioned on a style and on the null vector (`has` false).
        x = torch.randn(5, 192) * ref.SCALE
        t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
        style = torch.randn(5, 2, 1536)
        inputs["x"], inputs["t"], inputs["style"] = x.tolist(), t.tolist(), style.tolist()
        outputs["velocity"] = prior(x, t, style, torch.ones(5, dtype=torch.bool)).tolist()
        outputs["velocity_null"] = prior(x, t, torch.zeros(5, 2, 1536), torch.zeros(5, dtype=torch.bool)).tolist()

        # One sample with the engine's guidance and steps, one without a style (the null path), both from an
        # injected noise already scaled by the temperature (`voice_prior.py:65`).
        gen = torch.Generator().manual_seed(seed)
        noise = (0.6 * torch.randn(1, 192, generator=gen)).tolist()
        sample_style = torch.randn(1, 2, 1536)
        inputs["noise"], inputs["sample_style"], inputs["guidance"], inputs["steps"] = noise, sample_style.tolist(), 2.0, 32
        n0 = torch.tensor(noise)
        outputs["sample_style"] = sample_with_noise(prior, n0, sample_style, 2.0, 32).tolist()
        outputs["sample_null"] = sample_with_noise(prior, n0, None, 2.0, 32).tolist()

    # The fbank of two short waveforms: plain, and one with a silent stretch where the log floor applies.
    wav_a = waveform(seed + 1, 4800, None)
    wav_b = waveform(seed + 2, 11200, slice(4000, 6000))
    inputs["fbank_wav_a"], inputs["fbank_wav_b"] = wav_a.tolist(), wav_b.tolist()
    outputs["fbank_a"], outputs["fbank_b"] = ref_fbank(wav_a).tolist(), ref_fbank(wav_b).tolist()

    import torchaudio.compliance.kaldi as kaldi

    outputs["povey_window"] = kaldi._feature_window_function(kaldi.POVEY, 400, 0.42, torch.device("cpu"), torch.float32).tolist()
    banks, _ = kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
    # Transposed to [fft bins + 1, mel bins], the layout `power [T,257] @ bank` reads (the Nyquist row is zero).
    outputs["mel_banks"] = torch.nn.functional.pad(banks, (0, 1), mode="constant", value=0).T.contiguous().tolist()

    save_file(
        {k: v.detach().float().contiguous() for k, v in prior.state_dict().items()},
        str(out / "voice.safetensors"),
    )
    (out / "voice.json").write_text(
        json.dumps(
            {
                "module": "voice",
                "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "rev": REF_REV, "torchaudio": torchaudio.__version__},
                "weights": "voice.safetensors",
                "weight_source": "checkpoint" if weights is not None else "seeded random init (default init, blocks live)",
                "seed": seed,
                "geometry": {"width": width, "depth": depth},
                "recipe": {"bins": 80, "rate": 16000, "frame_length": 25, "frame_shift": 10, "low_freq": 20, "high_freq": 0, "dither": 0},
                "inputs": inputs,
                "outputs": outputs,
            },
            separators=(",", ":"),
        )
    )
    print(f"wrote {out / 'voice.json'} and voice.safetensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--repo", type=Path, default=Path.home() / "tmp/bluemagpie-v2/repo")
    ap.add_argument("--weights", type=Path, default=None)
    a = ap.parse_args()
    main(a.out, a.repo, a.weights)
