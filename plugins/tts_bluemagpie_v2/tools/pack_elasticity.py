#!/usr/bin/env python3
"""The pack of `config.parseElasticity`: the bundle's `tables/phone_stats.json`, copied unchanged.

    pack_elasticity.py <out dir> [--bundle DIR]

`prosody.phone_stats()` builds `{phones: {symbol: [mean, sd, elasticity, count]}}` from the duration corpus
(`prosody.py:48-50`); `engine.py:207` reads the third number per phone and clips it to `0.4..1.5`, which is what
`config.parseElasticity` does at load. The pack keeps the bundle's bytes as they are: the file is small, the clip
belongs to the parser, and a re-serialised copy would only differ in formatting. The file is checked against the
parser's bounds here (an object with a `phones` object, each row 3..8 finite numbers) so a malformed source fails
in the packer, and `PROVENANCE.json` records the bundle revision, its own `SHA256SUMS` re-checked, and the hashes.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

REVISION = '7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0'


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sums_result(bundle):
    """The bundle's own `SHA256SUMS`, re-checked file by file."""
    path = bundle / 'SHA256SUMS'
    if not path.exists():
        raise SystemExit(f'{path} is missing; every bundle records one')
    listed, verified, mismatched = 0, 0, {}
    for line in path.read_text().splitlines():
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


def check(doc, where):
    if not isinstance(doc, dict) or not isinstance(doc.get('phones'), dict):
        raise SystemExit(f'{where}: not the reference\'s {{phones: {{...}}}}: `config.parseElasticity` reads `phones`')
    for phone, row in doc['phones'].items():
        if not isinstance(row, list) or not 3 <= len(row) <= 8:
            raise SystemExit(f'{where}: row of {phone!r} must hold 3..8 numbers, got {row!r}')
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise SystemExit(f'{where}: row of {phone!r} holds a non-finite or non-numeric value')
    return len(doc['phones']), doc.get('rows')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', nargs='?', type=Path)
    ap.add_argument('--out', dest='out_opt', type=Path, default=None)
    ap.add_argument('--bundle', type=Path, default=Path.home() / 'tmp/bluemagpie-v2/torch')
    a = ap.parse_args()
    out = a.out_opt or a.out
    if out is None:
        raise SystemExit('pack_elasticity.py <out dir>')
    bundle = a.bundle
    src = bundle / 'tables/phone_stats.json'
    if not src.exists():
        raise SystemExit(f'{src} is missing (the weight bundle carries it)')
    doc = json.loads(src.read_text(encoding='utf-8'))
    phones, rows = check(doc, str(src))
    out.mkdir(parents=True, exist_ok=True)
    dst = out / 'phone_stats.json'
    dst.write_bytes(src.read_bytes())
    prov = {
        'reference': {'repo': 'OpenFormosa/BlueMagpie-TTS-v2', 'revision': REVISION},
        'bundle': str(bundle),
        'sha256sums': sums_result(bundle),
        'sources': {str(src): {'bytes': src.stat().st_size, 'sha256': sha256_file(src)}},
        'outputs': {dst.name: {'bytes': dst.stat().st_size, 'sha256': sha256_file(dst)}},
        'note': 'copied unchanged; `config.parseElasticity` clips the third number to 0.4..1.5',
    }
    (out / 'PROVENANCE.json').write_text(json.dumps(prov, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{dst}: {dst.stat().st_size} bytes, {phones} phones ({rows} duration rows); unchanged from the bundle')


if __name__ == '__main__':
    main()
