#!/usr/bin/env python3
"""The recording condition table of `tables/rec/`: the release's own `pristine` preset, resolved the way
`Engine.set_rec` resolves it.

The reference defaults to `REC = 'pristine'` (`renderer-v5/engine.py:94`), the constructor takes `rec=REC` (`:173`),
and `set_rec` (`:254-266`) reads the preset from the bundle's `tables/rec_presets.json`, lays it over the 17 columns
`flow.rec_mean` indexes in `REC_COLS` order (`renderer-v6/model_v6.py:25-27`), leaves a column the preset does not
name at NaN, and turns the vector into `(nan_to_num(x), isfinite(x))`: the value 0.0 where the mask is false, which
is what `FlowV6f.global_condition` reads (`renderer-v6/model_v6.py:42-46`). `pristine` names the eight columns
`utmos`..`bgm`; the nine others (the delivery's `f0_*`..`hnr` and `happy`/`angry`) are unspecified.

    tools/pack_rec.py <out dir> [--bundle <BlueMagpie-TTS-v2 bundle>]

`<out dir>` is `tables/rec/` in the pack: it receives `condition.json` and `PROVENANCE.json`.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open

REVISION = '7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0'
REC = 'pristine'
# `REC_COLS` (`renderer-v6/model_v6.py:25-27`); the released `flow.rec_mean` states the count.
COLUMNS = ['utmos', 'sig', 'bak', 'ovrl', 'floor', 'b4_8', 'b6_8',
           'f0_med', 'f0_sd', 'f0_final', 'f0_slope', 'peak_sd', 'e_sd', 'hnr',
           'bgm', 'happy', 'angry']


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sums_result(bundle):
    """The bundle's own `SHA256SUMS`, re-checked file by file; one listed file differs upstream (a document)."""
    listed, verified, mismatched = 0, 0, {}
    for line in (bundle / 'SHA256SUMS').read_text().splitlines():
        if not line.strip():
            continue
        recorded, rel = line.split('  ', 1)
        listed += 1
        actual = sha256_file(bundle / rel)
        if actual == recorded:
            verified += 1
        else:
            mismatched[rel] = {'recorded': recorded, 'actual': actual}
    note = None
    if 'README.md' in mismatched:
        note = 'README.md differs from its recorded sum upstream (a document, not a weight)'
    return {'files': listed, 'verified': verified, 'mismatched': mismatched, 'note': note}


def vectors(bundle):
    """The preset over the columns the released `flow.rec_mean` indexes: `(values, mask, n)` as `set_rec` builds them."""
    with safe_open(str(bundle / 'renderer.safetensors'), 'np') as f:
        mean = f.get_tensor('flow.rec_mean')
        sd = f.get_tensor('flow.rec_sd')
    if mean.shape != sd.shape or mean.ndim != 1 or mean.shape[0] > len(COLUMNS):
        raise SystemExit(f'flow.rec_mean/rec_sd are {mean.shape}/{sd.shape}, not one vector of <= {len(COLUMNS)}')
    n = int(mean.shape[0])
    if not (np.isfinite(mean).all() and np.isfinite(sd).all()) or (sd <= 0).any():
        raise SystemExit('flow.rec_mean/rec_sd hold a non-finite value or a non-positive scale')
    presets = json.loads((bundle / 'tables/rec_presets.json').read_text())
    preset = presets[REC]
    unknown = set(preset) - set(COLUMNS[:n])
    if unknown:
        raise SystemExit(f'{REC} names {sorted(unknown)}, which flow.rec_mean does not index')
    for name, v in preset.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise SystemExit(f'{REC} gives {name} a non-number: {v!r}')
    values = [float(preset[c]) if c in preset else 0.0 for c in COLUMNS[:n]]
    mask = [1 if c in preset else 0 for c in COLUMNS[:n]]
    return values, mask, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--bundle', default=str(Path.home() / 'tmp/bluemagpie-v2/torch'))
    a = ap.parse_args()
    bundle = Path(a.bundle)
    presets = bundle / 'tables/rec_presets.json'
    values, mask, n = vectors(bundle)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {'preset': REC, 'columns': COLUMNS[:n], 'values': values, 'mask': mask}
    (out / 'condition.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    prov = {
        'tool': 'tools/pack_rec.py',
        'reference': {'repo': 'OpenFormosa/BlueMagpie-TTS-v2', 'revision': REVISION},
        'bundle': str(bundle),
        'sha256sums': sums_result(bundle),
        'preset': REC,
        'sources': {str(p.relative_to(bundle)): {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
                    for p in (presets, bundle / 'renderer.safetensors')},
        'outputs': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256_file(p)} for p in (out / 'condition.json',)},
        'note': "the columns pristine does not name are left at NaN by set_rec and reach the flow as value 0.0, mask 0 "
                "(renderer-v6/model_v6.py:42-46)",
    }
    (out / 'PROVENANCE.json').write_text(json.dumps(prov, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"condition.json: {n} columns, mask {sum(mask)} specified; preset {REC}")
    print(f"  {prov['outputs']['condition.json']['sha256']}  condition.json")


if __name__ == '__main__':
    main()
