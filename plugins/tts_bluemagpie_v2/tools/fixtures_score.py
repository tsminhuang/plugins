#!/usr/bin/env python3
"""The fixture of score.zig: the frozen 100 Hz->50 Hz conditioning stack at the release geometry.

    fixtures_score.py <out directory>          writes score.json and score.safetensors there

Reference: OpenFormosa/BlueMagpie-TTS-v2 at 458703a485 — `src/barbet_speech/models/score_encoder.py:8-38`,
`microtiming.py:7-24`, `acoustic_bridge.py:6-19`, `barbet_conditioner.py:25-68`, and the glue it runs under,
`src/barbet_speech/training/system.py:50-81` and `renderer-v2/model_v2.py:158-161`; the control cells come from
`renderer-v5/gen_v5.py:37-48`, the unconditional pass from `renderer-v5/engine.py:769-789`.

The speech weights are gated, so every number here is a seeded random tensor at the release geometry, produced by the
reference's own constructors and forward passes: score width 768, score depth 7, 614 phone rows
(`src/barbet_speech/models/__init__.py:33` ModelScale.base; the 614 is the v6 renderer's 140 + 39 English + 15 stressed
+ 420 Taiwanese unit rows, `renderer-v6/model_v6.py:82-105`), adapter width 1024 (`training/system.py:35`,
`max(4, flow.width)`), bridge/conditioner hidden 1536. The generator reruns with the real weights by loading the
converted renderer instead of making these modules; nothing below depends on the values.

`BarbetConditioner.__init__` zeroes its last adapter layer (`barbet_conditioner.py:37`), which would make the adapter an
identity and leave its second Linear untested; every adapter weight is refilled from the seed, as the trained file is.
"""

import json
from dataclasses import replace
import sys
import types
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file

REPO = Path.home() / 'tmp/bluemagpie-v2/repo'
REVISION = '458703a485'
SEED = 20261213

# The reference's import graph pulls librosa's stack (spk.py -> torchaudio) that no number here uses.
for _name in ('torchaudio', 'torchaudio.compliance', 'torchaudio.compliance.kaldi'):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules['torchaudio'].compliance = sys.modules['torchaudio.compliance']
sys.modules['torchaudio.compliance'].kaldi = sys.modules['torchaudio.compliance.kaldi']

sys.path.insert(0, str(REPO / 'renderer-v5'))
sys.path.insert(0, str(REPO / 'renderer-v2'))
sys.path.insert(0, str(REPO / 'src'))

import gen_v5  # noqa: E402
import model_v2  # noqa: E402
from barbet_speech.config import Config  # noqa: E402
from barbet_speech.models.acoustic_bridge import AcousticBridge  # noqa: E402
from barbet_speech.models.barbet_conditioner import BarbetConditioner  # noqa: E402
from barbet_speech.models.microtiming import MicroTimingEncoder  # noqa: E402
from barbet_speech.models.score_encoder import ScoreEncoder  # noqa: E402
from barbet_speech.training.system import SpeechSystem  # noqa: E402

WIDTH, DEPTH, PHONES, ADAPTER, HIDDEN = 768, 7, 614, 1024, 1536

# Cell symbols only name ids: the release's 614-row table has its own order. The `en_` / `nan_` prefixes pick the
# language id (`gen_v5.py:44`), so one of each is here.
VOCAB = {'<silence>': 0, 'pʰ': 5, 'tʰ': 6, 'a': 20, 'i': 30, 'u': 35, 'ə': 40, 's': 45, 'm': 50, 'n': 52,
         'l': 60, 'ɻ': 61, 'en_AA': 140, 'en_IY': 141, 'nan_u000': 179}

ODD = [('<silence>', 4, 0), ('pʰ', 7, 0), ('a', 6, 2), ('s', 5, 0), ('i', 4, 1), ('en_AA', 6, 0), ('<silence>', 5, 0)]
EVEN = [('<silence>', 5, 0), ('tʰ', 8, 0), ('a', 7, 2), ('nan_u000', 6, 0), ('u', 5, 0), ('<silence>', 9, 0)]


def config():
    c = Config()
    c.flow.width, c.flow.score_width, c.flow.score_depth = 1024, WIDTH, DEPTH
    return c.validate()


def models(seed=SEED):
    torch.manual_seed(seed)
    score = ScoreEncoder(phone_vocab=PHONES, width=WIDTH, depth=DEPTH)
    micro = MicroTimingEncoder(WIDTH, WIDTH)
    bridge = AcousticBridge(HIDDEN, WIDTH)
    cond = BarbetConditioner(HIDDEN, ADAPTER)
    with torch.no_grad():
        for m in cond.adapter:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
    for m in (score, micro, bridge, cond):
        m.eval().requires_grad_(False)
    return score, micro, bridge, cond


class System:
    """`SpeechSystem` shell: the frozen modules and the attributes `conditions` reads (`training/system.py:50-81`)."""

    def __init__(self, cfg, score, micro, bridge, cond):
        self.config = cfg
        self.score, self.microtiming, self.bridge, self.conditioner = score, micro, bridge, cond
        self.codec = types.SimpleNamespace(hop_samples=960)  # 48 kHz / 960 = 50 Hz; the bridge factor is 960//480

    def conditions(self, batch):
        return SpeechSystem.conditions(self, batch)


def bits(t):
    """A bool mask as 0/1 integers: the fixture reader parses numbers, and a mask is a number to the stack."""
    return t.to(torch.uint8).tolist()


def case(name, units, system, seed, out_inputs, out_outputs, states=None, vocab=None):
    batch = gen_v5.controls(units, VOCAB if vocab is None else vocab, 'cpu')
    ticks = batch['phone_units'].shape[1]
    if states is None:
        g = torch.Generator().manual_seed(seed)
        states = torch.randn(1, len(units), HIDDEN, generator=g) * 0.5
    rb = dict(batch, barbet_states=states, barbet_lengths=torch.tensor([len(units)]))
    c = model_v2.conditions_v2(system, rb)
    assert c.hard.shape == (1, (ticks + 1) // 2, WIDTH) and c.context.shape == c.hard.shape

    for k in ('phones', 'languages', 'tones', 'stress', 'scalars', 'phone_units', 'control_mask'):
        out_inputs[f'{name}.{k}'] = bits(batch[k]) if k == 'control_mask' else batch[k].tolist()
    out_inputs[f'{name}.barbet_states'] = states.tolist()
    out_inputs[f'{name}.barbet_lengths'] = [len(units)]
    out_outputs[f'{name}.hard'] = c.hard.tolist()
    out_outputs[f'{name}.context'] = c.context.tolist()
    print(f'{name}: T100 {ticks} -> T50 {c.hard.shape[1]}, peaks {c.hard.abs().max():.6f} {c.context.abs().max():.6f}')
    return rb


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cfg = config()
    score, micro, bridge, cond = models()
    system = System(cfg, score, micro, bridge, cond)
    assert [sum(p.numel() for p in m.parameters()) for m in (score, micro, bridge, cond)] == [33582336, 1772544, 1774080, 3145728]

    inputs, outputs = {}, {}

    odd_rb = case('odd37', ODD, system, 101, inputs, outputs)          # 37 ticks: microtiming pads one cell
    even_rb = case('even40', EVEN, system, 102, inputs, outputs)       # 40 ticks: no padding

    # The unconditional pass (`renderer-v5/engine.py:778-782`): masks false, then hard and context zeroed. The
    # pre-zeroing stack output is kept too: a false control mask must leave `hard` at zero and only `context` alive.
    false_mask = torch.zeros_like(even_rb['control_mask'])
    rb = dict(even_rb, control_mask=false_mask)
    c = model_v2.conditions_v2(system, rb)
    assert torch.equal(c.hard, torch.zeros_like(c.hard))
    un = replace(c, hard=torch.zeros_like(c.hard), context=torch.zeros_like(c.context))
    inputs['uncond40.control_mask'] = bits(false_mask)
    inputs['uncond40.phone_units'] = even_rb['phone_units'].tolist()
    inputs['uncond40.barbet_states'] = even_rb['barbet_states'].tolist()
    inputs['uncond40.barbet_lengths'] = even_rb['barbet_lengths'].tolist()
    outputs['uncond40.hard'] = un.hard.tolist()
    outputs['uncond40.context'] = un.context.tolist()
    outputs['uncond40.masked_hard'] = c.hard.tolist()
    outputs['uncond40.masked_context'] = c.context.tolist()

    # The bridge's gather on the time axis (`acoustic_bridge.py:18`): repeated and skipped unit rows, one masked frame.
    torch.manual_seed(303)
    states = torch.randn(1, 5, HIDDEN) * 0.5
    index = torch.tensor([[0, 0, 2, 1, 4, 3, 3]], dtype=torch.long)
    mask = torch.tensor([[True, True, False, True, True, True, True]])
    with torch.no_grad():
        b_out = bridge(states, index, mask)
    inputs['bridge.states'], inputs['bridge.index'], inputs['bridge.mask'] = states.tolist(), index.tolist(), bits(mask)
    outputs['bridge.output'] = b_out.tolist()

    # The adapter with an independent length (`barbet_conditioner.py:49-54`): rows past it are zeroed.
    torch.manual_seed(404)
    cstates = torch.randn(1, 6, HIDDEN) * 0.5
    lengths = torch.tensor([4])
    with torch.no_grad():
        c_out = cond(cstates, lengths)
    inputs['conditioner.states'], inputs['conditioner.lengths'] = cstates.tolist(), lengths.tolist()
    outputs['conditioner.output'] = c_out.tolist()

    ctl = gen_v5.controls(ODD, VOCAB, 'cpu')
    controls = {
        'units': [[s, t, st] for s, t, st in ODD],
        'vocab': VOCAB,
        'phones': ctl['phones'].tolist(), 'languages': ctl['languages'].tolist(), 'tones': ctl['tones'].tolist(),
        'stress': ctl['stress'].tolist(), 'scalars': ctl['scalars'].tolist(), 'phone_units': ctl['phone_units'].tolist(),
        'control_mask': bits(ctl['control_mask']), 'latent_mask': bits(ctl['latent_mask']),
        'barbet_lengths': ctl['barbet_lengths'].tolist(),
    }

    state = {}
    for prefix, module in (('score', score), ('microtiming', micro), ('bridge', bridge)):
        state.update({f'{prefix}.{k}': v.contiguous() for k, v in module.state_dict().items()})
    state.update({f'conditioner.adapter.{k}': v.contiguous() for k, v in cond.adapter.state_dict().items()})
    save_file(state, str(out / 'score.safetensors'))

    (out / 'score.json').write_text(json.dumps({
        'module': 'score',
        'reference': f'OpenFormosa/BlueMagpie-TTS-v2@{REVISION}',
        'seed': SEED,
        'weights': 'score.safetensors',
        'geometry': {'score_width': WIDTH, 'score_depth': DEPTH, 'phone_rows': PHONES, 'adapter_width': ADAPTER,
                     'hidden': HIDDEN, 'tick_hz': 100, 'latent_hz': 50, 'unit_stride': 2},
        'inputs': inputs,
        'outputs': outputs,
        'controls': controls,
        'cases': {'served': 'odd37', 'direct': 'even40', 'uncond': 'uncond40'},
    }))
    print(f'wrote {out / "score.json"} and score.safetensors ({len(state)} tensors)')


# ── the real weights ──


def real_models(weights: Path):
    """The released modules: the renderer file's `score.*`/`microtiming.*`/`bridge.*` and the base file's
    `conditioner.adapter.*`, at the release geometry (768 / 7 / 614 / 1024 / 1536)."""
    from safetensors.torch import load_file

    c = config()
    score = ScoreEncoder(phone_vocab=PHONES, width=WIDTH, depth=DEPTH)
    micro = MicroTimingEncoder(WIDTH, WIDTH)
    bridge = AcousticBridge(HIDDEN, WIDTH)
    cond = BarbetConditioner(HIDDEN, ADAPTER)
    renderer = load_file(str(weights / 'renderer.safetensors'))
    base = load_file(str(weights / 'base.safetensors'))
    for prefix, module in (('score.', score), ('microtiming.', micro), ('bridge.', bridge)):
        state = {k[len(prefix):]: v for k, v in renderer.items() if k.startswith(prefix)}
        module.load_state_dict(state)
    cond.adapter.load_state_dict({k[len('conditioner.adapter.'):]: v for k, v in base.items()
                                  if k.startswith('conditioner.adapter.')})
    for m in (score, micro, bridge, cond):
        m.eval().requires_grad_(False)
    return c, score, micro, bridge, cond


def real(out: Path, bundle: Path, weights: Path) -> None:
    """The same recording on the released weights: a real sentence's phone plan and the real Barbet states."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fixtures_real  # noqa: PLC0415

    fixtures_real.bootstrap(REPO)
    plan = fixtures_real.plan(bundle, weights)
    vocab = json.loads((weights / 'vocab.json').read_text())['renderer']
    cfg, score, micro, bridge, cond = real_models(weights)
    system = System(cfg, score, micro, bridge, cond)
    units = [tuple(u) for u in plan['units']]
    inputs, outputs = {}, {}
    case('real', units, system, 0, inputs, outputs, states=plan['states'][None], vocab=vocab)
    # A second pass through the cells with the trailing silence one tick shorter: an odd cell count, so the
    # micro-timing fold's padding branch runs on the real plan.
    odd = [list(u) for u in units]
    if odd[-1][0] == '<silence>' and odd[-1][1] > 1:
        odd[-1][1] -= 1
    case('realodd', [tuple(u) for u in odd], system, 0, inputs, outputs, states=plan['states'][None], vocab=vocab)

    # The false-mask pass on the same 107-cell twin the Zig test loads directly, so the masks line up.
    false_mask = torch.zeros_like(torch.as_tensor(inputs['realodd.control_mask']))
    rb = dict(gen_v5.controls([tuple(u) for u in odd], vocab, 'cpu'),
              barbet_states=plan['states'][None], barbet_lengths=torch.tensor([len(units)]))
    rb['control_mask'] = false_mask
    c = model_v2.conditions_v2(system, rb)
    un = replace(c, hard=torch.zeros_like(c.hard), context=torch.zeros_like(c.context))
    inputs['uncond.control_mask'] = bits(false_mask)
    inputs['uncond.phone_units'] = rb['phone_units'].tolist()
    inputs['uncond.barbet_states'] = plan['states'][None].tolist()
    inputs['uncond.barbet_lengths'] = [len(odd)]
    outputs['uncond.hard'] = un.hard.tolist()
    outputs['uncond.context'] = un.context.tolist()
    outputs['uncond.masked_hard'] = c.hard.tolist()
    outputs['uncond.masked_context'] = c.context.tolist()

    torch.manual_seed(303)
    states = plan['states'][:5][None]
    index = torch.tensor([[0, 0, 2, 1, 4, 3, 3]], dtype=torch.long)
    mask = torch.tensor([[True, True, False, True, True, True, True]])
    with torch.no_grad():
        b_out = bridge(states, index, mask)
    inputs['bridge.states'], inputs['bridge.index'], inputs['bridge.mask'] = states.tolist(), index.tolist(), bits(mask)
    outputs['bridge.output'] = b_out.tolist()

    cstates = plan['states'][:6][None]
    lengths = torch.tensor([4])
    with torch.no_grad():
        c_out = cond(cstates, lengths)
    inputs['conditioner.states'], inputs['conditioner.lengths'] = cstates.tolist(), lengths.tolist()
    outputs['conditioner.output'] = c_out.tolist()

    ctl = gen_v5.controls(units, vocab, 'cpu')
    controls = {
        'units': [[s_, t, st] for s_, t, st in units],
        'vocab': vocab,
        'phones': ctl['phones'].tolist(), 'languages': ctl['languages'].tolist(), 'tones': ctl['tones'].tolist(),
        'stress': ctl['stress'].tolist(), 'scalars': ctl['scalars'].tolist(), 'phone_units': ctl['phone_units'].tolist(),
        'control_mask': bits(ctl['control_mask']), 'latent_mask': bits(ctl['latent_mask']),
        'barbet_lengths': ctl['barbet_lengths'].tolist(),
    }

    state = {}
    for prefix, module in (('score', score), ('microtiming', micro), ('bridge', bridge)):
        state.update({f'{prefix}.{k}': v.contiguous() for k, v in module.state_dict().items()})
    state.update({f'conditioner.adapter.{k}': v.contiguous() for k, v in cond.adapter.state_dict().items()})
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / 'score.safetensors'))
    (out / 'score.json').write_text(json.dumps({
        'module': 'score',
        'reference': f'OpenFormosa/BlueMagpie-TTS-v2@{REVISION}',
        'weight_source': 'checkpoint',
        'sentence': plan['sentence'],
        'weights': 'score.safetensors',
        'geometry': {'score_width': WIDTH, 'score_depth': DEPTH, 'phone_rows': PHONES, 'adapter_width': ADAPTER,
                     'hidden': HIDDEN, 'tick_hz': 100, 'latent_hz': 50, 'unit_stride': 2},
        'inputs': inputs,
        'outputs': outputs,
        'controls': controls,
        'cases': {'served': 'real', 'direct': 'realodd', 'uncond': 'uncond'},
    }))
    print(f'wrote {out / "score.json"} and score.safetensors ({len(state)} tensors); {len(units)} units, '
          f'{ctl["phones"].numel()} cells, sentence {plan["sentence"]!r}')


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path, nargs='?', default=Path('/tmp/bm/v2/fx/score'))
    ap.add_argument('--bundle', type=Path, default=None)
    ap.add_argument('--weights', type=Path, default=None)
    a = ap.parse_args()
    if a.weights is not None:
        if a.bundle is None:
            raise SystemExit('--weights needs --bundle for the dictionary and the timing model')
        real(a.out, a.bundle, a.weights)
    else:
        main(a.out)
