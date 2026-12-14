#!/usr/bin/env python3
"""The timing model's fixture: the reference classes with seeded random weights at the release geometry.

    fixtures_timing.py <out directory>     writes timing.json, timing.safetensors, timing7.safetensors,
                                           timing_flow.safetensors

Reference: OpenFormosa/BlueMagpie-TTS-v2 @ 458703a485, `renderer-v5/timing.py` (TimingModel, sequence, plan),
`renderer-v6/timing_v7.py` (TimingModel7, mu_table, load_timing) and `renderer-v6/timing_flow.py` (TimingFlow).
The checkpoint decides the class (`load_timing`, timing_v7.py:110-116): a `TimingModel`, a `TimingModel7` when
`tempo_null` is in the state, a `TimingFlow` when `x_in.weight` is. One file per class, because the three states
share key names.

Every weight and every expected number comes from the reference code; the only fabricated inputs are the ones the
gated bundle owns: the 140-symbol Mandarin table and the log-duration statistics. The base table is read from
`assets/BlueMagpie-TTS-v2/base/model_config.json` when it is present, so the same generator reruns with the real
bundle; without it a documented stand-in of the same size is used (the names only have to be unique). `stats` is
fabricated the same way: the fixture feeds it through `timing_v7.mu_table` (timing_v7.py:52-57), it never pretends
to be the release's table.

`engine.Engine.lock_tempo` (engine.py:642-661) is bound to a stand-in object, so the expected integers are the
reference method's own; `spread` (engine.py:731-733) has no method, so its expression is copied and cited.
`TimingFlow.sample` is replaced by the same Euler loop (timing_flow.py:63-67) over a stored noise tensor, because the
noise has to be an input of the plugin's function (contract).
"""

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

REF = Path(os.environ.get("BLUEMAGPIE_V2_REPO", Path.home() / "tmp/bluemagpie-v2/repo"))
SEED = 20261213
D, LAYERS, HEADS = 384, 6, 6
STATE = 1536

for part in ("renderer-v5", "renderer-v6", "renderer-v2", "nan", "src"):
    sys.path.insert(0, str(REF / part))

# engine.py imports soundfile / soxr / torchaudio at module level for the renderer, which this fixture never runs.
for name in ("torchaudio", "torchaudio.compliance"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["torchaudio"].compliance = sys.modules["torchaudio.compliance"]
sys.modules["torchaudio.compliance.kaldi"] = types.ModuleType("torchaudio.compliance.kaldi")

import timing  # noqa: E402
import timing_v7  # noqa: E402
import timing_flow  # noqa: E402
import engine  # noqa: E402
from english import SYMBOLS as EN_SYMBOLS  # noqa: E402
from english_stress import STRESS_SYMBOLS  # noqa: E402
from tl_phones import SYMBOLS as TL_SYMBOLS, ROW as TL_ROW  # noqa: E402


def base_vocabulary():
    """The 140 rows of `model_config.json` (gated); a documented stand-in of the same size without the bundle."""
    path = REF / "assets/BlueMagpie-TTS-v2/base/model_config.json"
    if path.exists():
        return json.loads(path.read_text())["phone_vocabulary"]
    v = {"<silence>": 0}
    v.update({f"zh_{i:03d}": i + 1 for i in range(139)})
    return v


def vocabulary():
    """`timing_v7.vocabulary_v8` (timing_v7.py:38-42) over the base table: 140 + 39 English + 15 stressed + 122 Tâi-lô."""
    v = base_vocabulary()
    v.update({s: len(v) + k for k, s in enumerate(EN_SYMBOLS + STRESS_SYMBOLS)})
    v.update({TL_ROW[s]: len(v) + k for k, s in enumerate(TL_SYMBOLS)})
    return v


def stats(vocab):
    """A stand-in for `tables/logdur_v7.json`: per-symbol mean log durations and the (tau, pi) mean/sd it carries.
    `en_AA1` is left out so `mu_table`'s `base()` fallback (timing_v7.py:56) is exercised; one zh row is left out so
    the 1.8 default is too."""
    rng = np.random.default_rng([SEED, 1])
    mu = {s: round(float(rng.uniform(1.2, 2.6)), 4) for s in vocab if s != "en_AA1" and s != "zh_017"}
    return {"mu": mu, "tau": [1.93, 0.21], "pi": [0.18, 0.06]}


def pack_batch(seqs):
    """The [B, N, ...] batch of the timing forward, padded to the longest row."""
    b, nmax = len(seqs), max(len(s["ids"]) for s in seqs)
    ids = np.zeros((b, nmax), np.int64)
    final = np.ones((b, nmax), np.int64)
    mask = np.zeros((b, nmax), np.bool_)
    states = np.zeros((b, nmax, STATE), np.float32)
    for j, s in enumerate(seqs):
        k = len(s["ids"])
        ids[j, :k], final[j, :k], states[j, :k] = s["ids"], s["final"], s["states"]
        mask[j, :k] = True
    a = np.random.default_rng([SEED, 2])
    return {
        "ids": ids.tolist(),
        "final": final.tolist(),
        "states": states.tolist(),
        "mask": mask.astype(np.int64).tolist(),
        "spk": a.standard_normal((b, 192)).astype(np.float32).tolist(),
        "spk_mask": [1, 0][:b],
        "style": a.standard_normal((b, 2, STATE)).astype(np.float32).tolist(),
        "style_mask": [0, 1][:b],
        "tempo": np.asarray([[0.7, -0.5], [0.0, 0.0]][:b], np.float32).tolist(),
        "tempo_mask": [1, 0][:b],
    }


def batch(inputs, tempo=None, tempo_mask=None):
    b = {
        "ids": torch.as_tensor(inputs["ids"]),
        "final": torch.as_tensor(inputs["final"]),
        "states": torch.as_tensor(inputs["states"]),
        "mask": torch.as_tensor(inputs["mask"]).bool(),
        "spk": torch.as_tensor(inputs["spk"]),
        "spk_mask": torch.as_tensor(inputs["spk_mask"]).bool(),
        "style": torch.as_tensor(inputs["style"]),
        "style_mask": torch.as_tensor(inputs["style_mask"]).bool(),
    }
    if tempo is not None:
        b["tempo"] = torch.as_tensor(tempo)
        b["tempo_mask"] = torch.as_tensor(tempo_mask).bool()
    return b


def plans(model, b, rates):
    out = {}
    for rate in rates:
        dur, pause = model.plan(b, rate=rate)
        out[f"rate{rate:g}"] = {"dur": dur.tolist(), "pause": pause.tolist()}
    return out


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary()
    V = len(vocab)
    assert V == 316, V
    st = stats(vocab)
    mu = timing_v7.mu_table(vocab, st)
    assert len(mu) == V + 1 and mu.dtype == np.float32

    # Two utterances through `timing.sequence` (timing.py:30-42): BOS + spoken phones, each silence folded into the
    # preceding pause, `final` = the bound token changed.
    sources = (
        (["zh_001", timing.SIL, "zh_002", "en_AH", "en_AA1", "nan_u200", "zh_003"],
         [6.0, 4.0, 7.0, 5.0, 8.0, 6.0, 9.0], [0, 0, 0, 1, 1, 2, 2]),
        (["nan_u201", "nan_u202", timing.SIL, timing.SIL, "zh_004", "en_B"], [4.0, 5.0, 3.0, 2.0, 6.0, 7.0], [0, 0, 0, 0, 1, 1]),
    )
    a = np.random.default_rng([SEED, 3])
    seqs, sequence_cases = [], []
    for phones, dur, token in sources:
        states = a.standard_normal((len(phones), STATE)).astype(np.float32)
        seq = timing.sequence(phones, np.asarray(dur, np.float64), np.asarray(token, np.int64), states, vocab)
        seq["states"] = np.asarray(seq["states"], np.float32)
        seqs.append(seq)
        sequence_cases.append({
            "phones": phones, "dur": dur, "token": token, "states": states.tolist(),
            "out_ids": seq["ids"].tolist(), "out_final": seq["final"].tolist(),
            "out_dur": seq["dur"].tolist(), "out_pause": seq["pause"].tolist(),
            "out_states": seq["states"].tolist(),
        })
    inputs = pack_batch(seqs)

    doc = {
        "config": {"vocab_size": V, "d": D, "layers": LAYERS, "heads": HEADS, "state_dim": STATE, "spk_dim": 192, "style_dim": 2 * STATE},
        "module": "timing",
        "reference": "OpenFormosa/BlueMagpie-TTS-v2@458703a485",
        "seed": SEED,
        "vocabulary": list(vocab),
        "stats": st,
        "weights": "timing.safetensors",
        "inputs": inputs,
        "sequence": sequence_cases,
        "outputs": {"mu": mu.tolist()},
        "variants": {},
    }

    # TimingModel (timing.py:128-169).
    torch.manual_seed(SEED)
    tm = timing.TimingModel(V, d=D, layers=LAYERS, heads=HEADS).eval()
    b5 = batch(inputs)
    with torch.no_grad():
        out5 = tm(b5)
    save_file({k: v.contiguous() for k, v in tm.state_dict().items()}, str(out / "timing.safetensors"))
    v5 = {"weights": "timing.safetensors", "out": out5.tolist(), "plan": plans(tm, b5, (1.0, 1.25))}

    # TimingModel7 (timing_v7.py:75-91): the same forward with the tempo condition summed into g.
    torch.manual_seed(SEED)
    tm7 = timing_v7.TimingModel7(V, d=D, layers=LAYERS, heads=HEADS).eval()
    b7 = batch(inputs, inputs["tempo"], inputs["tempo_mask"])
    with torch.no_grad():
        out7 = tm7(b7)
        out7_null = tm7(batch(inputs, np.zeros((2, 2), np.float32), [False, False]))
    save_file({k: v.contiguous() for k, v in tm7.state_dict().items()}, str(out / "timing7.safetensors"))
    v7 = {"weights": "timing7.safetensors", "out": out7.tolist(), "out_null": out7_null.tolist(), "plan": plans(tm7, b7, (1.0, 1.25))}

    # TimingFlow (timing_flow.py:26-81): the same encoder, a 2-channel velocity field, Euler sampling.
    torch.manual_seed(SEED)
    flow = timing_flow.TimingFlow(V, d=D, layers=LAYERS, heads=HEADS, mu=mu).eval()
    bf = batch(inputs, inputs["tempo"], inputs["tempo_mask"])
    noise = torch.as_tensor(np.random.default_rng([SEED, 4]).standard_normal((2, len(inputs["ids"][0]), 2)).astype(np.float32))

    def sample(b, steps=16, temperature=1.0, generator=None):
        # timing_flow.py:63-67, with the draw replaced by the stored noise so it can be an input of the port.
        shape = (*b["ids"].shape, 2)
        x = noise * temperature
        for k in range(steps):
            t = torch.full((shape[0],), k / steps, device=x.device)
            x = x + flow.velocity(b, x, t).float() / steps
        return x

    flow.sample = sample
    with torch.no_grad():
        vel = [flow.velocity(bf, noise, torch.full((2,), tv)).float().tolist() for tv in (0.0, 0.5)]
        latent = sample(bf, steps=16, temperature=0.8).float().tolist()
        flow_plan = {}
        for rate in (1.0, 1.25):
            dur, pause = flow.plan(bf, rate=rate, steps=16, temperature=0.8)
            flow_plan[f"rate{rate:g}"] = {"dur": dur.tolist(), "pause": pause.tolist()}
    save_file({k: v.contiguous() for k, v in flow.state_dict().items()}, str(out / "timing_flow.safetensors"))
    vf = {"weights": "timing_flow.safetensors", "steps": 16, "temperature": 0.8, "edge": [25, 28], "noise": noise.tolist(),
          "velocity_t": [0.0, 0.5], "velocity": vel, "latent": latent, "plan": flow_plan}

    doc["variants"] = {"v5": v5, "v7": v7, "flow": vf}

    # lock_tempo (engine.py:642-661) bound to a stand-in: no Engine is built (it would load the gated pack). Its
    # input is the flow's plan, whose durations land inside 2..80: the regression head of a random-weight model
    # predicts exp(o0) ~ 1, so every tick clamps and the rescaling branches would never run.
    plan0 = flow_plan["rate1"]
    lock_cases = []
    for tempo, cal in ((None, engine.TEMPO_CAL), (np.asarray([[0.7, -0.5]], np.float32), engine.TEMPO_CAL),
                       (np.asarray([[-1.1, 0.9]], np.float32), engine.TEMPO_CAL * (1 - 0.8 ** 2))):
        for rate in (0.9, 1.0, 1.3):
            fake = types.SimpleNamespace(tempo=tempo, tempo_cal=cal, tempo_stats=st, tmu=mu)
            lock = engine.Engine.lock_tempo.__get__(fake)
            dur = np.asarray(plan0["dur"][0], np.int64)
            pause = np.asarray(plan0["pause"][0], np.int64)
            d, p = lock(np.asarray(seqs[0]["ids"]), dur.copy(), pause.copy(), rate)
            lock_cases.append({
                "ids": [int(x) for x in seqs[0]["ids"]], "dur": dur.tolist(), "pause": pause.tolist(),
                "rate": rate, "tempo": None if tempo is None else tempo[0].tolist(), "tempo_cal": cal,
                "expected": {"dur": d.tolist(), "pause": p.tolist()},
            })

    # spread (engine.py:731-733), copied: it is three lines inside Engine._prepare, not a method.
    spread_cases = []
    for spread in (1.0, 1.45, 0.8):
        dur = np.asarray(lock_cases[0]["expected"]["dur"], np.int64)
        ix = np.arange(1, len(dur))
        m = mu[np.asarray(seqs[0]["ids"])[ix]]
        r = np.log(np.maximum(dur[ix], 1.0)) - m
        x = np.exp(m + r.mean() + spread * (r - r.mean()))
        outd = dur.copy()
        outd[ix] = np.clip(np.round(x * dur[ix].sum() / x.sum()), 2, 80)
        spread_cases.append({"ids": [int(x) for x in seqs[0]["ids"]], "dur": dur.tolist(), "spread": spread,
                             "expected": outd.tolist()})

    doc["lock_tempo"] = {"tau": st["tau"], "pi": st["pi"], "cases": lock_cases}
    doc["spread"] = {"cases": spread_cases}

    (out / "timing.json").write_text(json.dumps(doc))
    print(f"wrote {out / 'timing.json'} and the three safetensors files, {V} symbols, d={D}")


# ── the real weights ──


def real(out: Path, bundle: Path, weights: Path) -> None:
    """`timing_speech.pt` (TimingModel7) on the real sentence plan; `variants.v7` only, because the bundle carries no
    v5 or flow timing checkpoint."""
    import fixtures_real

    fixtures_real.bootstrap(REF)
    plan = fixtures_real.plan(bundle, weights)
    ck = torch.load(bundle / "timing_speech.pt", map_location="cpu", weights_only=True)
    model = timing_v7.TimingModel7(ck["ema"]["phone.weight"].shape[0] - 1, **ck["config"]).eval()
    model.load_state_dict(ck["ema"])
    vocab = timing_v7.vocabulary_of(model)
    V = len(vocab)
    st = json.loads((bundle / "tables/logdur_v7.json").read_text())
    st["mu"].update(json.loads((bundle / "tables/tl_logdur.json").read_text())["mu"])
    mu = timing_v7.mu_table(vocab, st)

    raw = plan["batch"]
    inputs = {
        "ids": raw["ids"], "final": raw["final"], "states": raw["states"], "mask": raw["mask"],
        "spk": raw["spk"], "spk_mask": raw["spk_mask"], "style": raw["style"], "style_mask": raw["style_mask"],
        "tempo": [[0.0, 0.0]], "tempo_mask": [1],
    }
    b = batch(inputs, inputs["tempo"], inputs["tempo_mask"])
    b_null = batch(inputs, [[0.0, 0.0]], [False])
    with torch.no_grad():
        out7 = model(b)
        out7_null = model(b_null)
    v7 = {"weights": "timing7.safetensors", "out": out7.tolist(), "out_null": out7_null.tolist(),
          "plan": plans(model, b, (1.0, 1.25))}

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "timing7.safetensors"))

    plan0 = v7["plan"]["rate1"]
    lock_cases = []
    for tempo, cal in ((None, engine.TEMPO_CAL), (np.asarray([[0.7, -0.5]], np.float32), engine.TEMPO_CAL)):
        for rate in (0.9, 1.0, 1.3):
            fake = types.SimpleNamespace(tempo=tempo, tempo_cal=cal, tempo_stats=st, tmu=mu)
            lock = engine.Engine.lock_tempo.__get__(fake)
            dur = np.asarray(plan0["dur"][0], np.int64)
            pause = np.asarray(plan0["pause"][0], np.int64)
            d, p = lock(np.asarray(inputs["ids"][0]), dur.copy(), pause.copy(), rate)
            lock_cases.append({"ids": [int(x) for x in inputs["ids"][0]], "dur": dur.tolist(),
                               "pause": pause.tolist(), "rate": rate,
                               "tempo": None if tempo is None else tempo[0].tolist(), "tempo_cal": cal,
                               "expected": {"dur": d.tolist(), "pause": p.tolist()}})
    spread_cases = []
    for spread in (1.0, 1.45, 0.8):
        dur = np.asarray(lock_cases[0]["expected"]["dur"], np.int64)
        ix = np.arange(1, len(dur))
        m = mu[np.asarray(inputs["ids"][0])[ix]]
        r = np.log(np.maximum(dur[ix], 1.0)) - m
        x = np.exp(m + r.mean() + spread * (r - r.mean()))
        outd = dur.copy()
        outd[ix] = np.clip(np.round(x * dur[ix].sum() / x.sum()), 2, 80)
        spread_cases.append({"ids": [int(x_) for x_ in inputs["ids"][0]], "dur": dur.tolist(),
                             "spread": spread, "expected": outd.tolist()})

    doc = {
        "config": {"vocab_size": V, "d": ck["config"]["d"], "layers": ck["config"]["layers"],
                   "heads": ck["config"]["heads"], "state_dim": STATE, "spk_dim": 192, "style_dim": 2 * STATE},
        "module": "timing",
        "reference": "OpenFormosa/BlueMagpie-TTS-v2@458703a485",
        "weight_source": "checkpoint",
        "weights": "timing7.safetensors",
        "vocabulary": list(vocab),
        "stats": st,
        "inputs": inputs,
        "sequence": [],
        "outputs": {"mu": mu.tolist()},
        "variants": {"v7": v7},
        "lock_tempo": {"tau": st["tau"], "pi": st["pi"], "cases": lock_cases},
        "spread": {"cases": spread_cases},
    }
    (out / "timing.json").write_text(json.dumps(doc))
    print(f"wrote {out / 'timing.json'} and timing7.safetensors, {V} symbols, "
          f"d={ck['config']['d']} heads={ck['config']['heads']}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    args = ap.parse_args()
    if args.weights is not None:
        if args.bundle is None:
            raise SystemExit("--weights needs --bundle")
        real(args.out, args.bundle, args.weights)
    else:
        main(args.out)
