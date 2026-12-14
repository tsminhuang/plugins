#!/usr/bin/env python3
"""The real inputs the `--bundle` modes of the fixtures share: one Mandarin sentence's phones and timing plan.

    import it by path (`fixtures_*.py` already import each other this way)

The sentence is `今天天氣真好` (the real prompt of the recorded Barbet run `/tmp/bm/v2/fx/barbet/barbet.json`,
case `plain_zh`, 16 hidden rows). Its phone sequence is the bundle's Mandarin MFA dictionary's own reading of the
longest word starting at each character (`third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict`, first entry
whose phones all sit in the renderer's vocabulary); the durations and the leading/trailing pause are the real
`timing_speech.pt` model's `plan` (`renderer-v5/timing.py:161-173`) with no speaker, no style and no tempo, the
defaults `Engine` uses when no reference audio is given. The Barbet states are the recorded f32 hidden rows of the
real bf16 release for that prompt, one row per unit (silences take the row after the neighbouring phone).

Nothing here is fabricated except the mapping "unit i -> hidden row i+1": the recording has 16 token rows and the
plan has fewer units, so the binding is only positional. Every value the modules see is a real model's.
"""

from __future__ import annotations

import types
import sys
from pathlib import Path

import torch

SENTENCE = "今天天氣真好"
BARBET_FIXTURE = Path("/tmp/bm/v2/fx/barbet/barbet.json")


def bootstrap(repo: Path) -> None:
    """The import paths and the torchaudio stand-ins `timing`/`engine` import at module level."""
    for part in reversed(("renderer-v5", "renderer-v6", "renderer-v2", "nan", "src")):
        sys.path.insert(0, str(repo / part))
    for name in ("torchaudio", "torchaudio.compliance"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torchaudio"].compliance = sys.modules["torchaudio.compliance"]
    sys.modules["torchaudio.compliance.kaldi"] = types.ModuleType("torchaudio.compliance.kaldi")


def dictionary(bundle: Path, vocab: dict) -> dict[str, list[str]]:
    """`word -> first reading whose phones are all in the renderer's vocabulary`."""
    out: dict[str, list[str]] = {}
    path = bundle / "third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict"
    for line in path.read_text().splitlines():
        word, *rest = line.split("\t")
        phones = rest[-1].split()
        if word not in out and all(p in vocab for p in phones):
            out[word] = phones
    return out


def phones_of(sentence: str, dict_: dict[str, list[str]]) -> list[str]:
    out, i = [], 0
    while i < len(sentence):
        for n in range(min(4, len(sentence) - i), 0, -1):
            if sentence[i:i + n] in dict_:
                out += dict_[sentence[i:i + n]]
                i += n
                break
        else:
            raise SystemExit(f"{sentence[i]} has no reading in the Mandarin dictionary")
    return out


def barbet_hidden(path: Path = BARBET_FIXTURE, case: str = "plain_zh") -> torch.Tensor:
    import json

    doc = json.loads(path.read_text())
    return torch.tensor(doc["states"][case]["hidden"], dtype=torch.float32)


def timing_model(bundle: Path):
    """The real `TimingModel7` (`load_timing`, timing_v7.py:110-116)."""
    from timing_v7 import TimingModel7

    ck = torch.load(bundle / "timing_speech.pt", map_location="cpu", weights_only=True)
    model = TimingModel7(ck["ema"]["phone.weight"].shape[0] - 1, **ck["config"])
    model.load_state_dict(ck["ema"])
    return model.eval().requires_grad_(False)


def plan(bundle: Path, pack: Path, sentence: str = SENTENCE, hidden: torch.Tensor | None = None) -> dict:
    """The real phone plan: units `[symbol, ticks, stress]` with silences, the per-unit Barbet states, and the
    timing model's own forward batch and answer."""
    import json

    vocab = json.loads((pack / "vocab.json").read_text())["renderer"]
    phones = phones_of(sentence, dictionary(bundle, vocab))
    hidden = barbet_hidden() if hidden is None else hidden
    model = timing_model(bundle)
    states = torch.stack([hidden[min(i + 1, len(hidden) - 1)] for i in range(len(phones))])
    ids = [model.vocab_size] + [vocab[p] for p in phones]
    batch = {
        "ids": torch.tensor([ids]),
        "final": torch.zeros(1, len(ids), dtype=torch.long),
        "states": torch.cat([torch.zeros(1, 1536), states])[None],
        "mask": torch.ones(1, len(ids), dtype=torch.bool),
        "spk": torch.zeros(1, 192),
        "spk_mask": torch.tensor([False]),
        "style": torch.zeros(1, 2, 1536),
        "style_mask": torch.tensor([False]),
        "tempo": torch.zeros(1, 2),
        "tempo_mask": torch.tensor([False]),
    }
    with torch.no_grad():
        dur, pause = model.plan(batch)
    dur, pause = dur[0].tolist(), pause[0].tolist()
    units, rows = [], []
    lead = int(pause[0])
    if lead > 0:
        units.append(["<silence>", lead, 0])
        rows.append(0)
    for k, p in enumerate(phones):
        units.append([p, int(dur[k + 1]), 0])
        rows.append(min(k + 1, len(hidden) - 1))
        trail = int(pause[k + 1])
        if trail > 0 and k + 1 < len(phones):
            units.append(["<silence>", trail, 0])
            rows.append(min(k + 2, len(hidden) - 1))
    tail = int(pause[len(phones)])
    if tail > 0:
        units.append(["<silence>", tail, 0])
        rows.append(len(hidden) - 1)
    return {
        "sentence": sentence,
        "phones": phones,
        "units": units,
        "states": torch.stack([hidden[r] for r in rows]),
        "rows": rows,
        "ids": ids,
        "dur": dur,
        "pause": pause,
        "batch": {k: ((v.int().tolist() if v.dtype == torch.bool else v.tolist()) if isinstance(v, torch.Tensor) else v)
                  for k, v in batch.items()},
    }


def style() -> torch.Tensor:
    """`engine.py:699`: a prompt without a description keeps the style at zeros."""
    return torch.zeros(2, 1536)
