#!/usr/bin/env python3
"""Pack the Taiwanese front end's tables for `plugins/tts_bluemagpie_v2/taiwanese.zig`.

    pack_taiwanese.py <out directory> [--bundle DIR]

Sources, all from the weight bundle (`AF_BUNDLE`, default `<repo>/assets/BlueMagpie-TTS-v2`):
  tables/han2tl.json   the reading table, {stretch of 1-4 characters: 'syllable syllable ...'}
  tables/tl_words.json the word list, {word: '110'}, one '0'/'1' per character
  tables/zh2tw.json    the translation cache, {Mandarin sentence: written Taiwanese}
  tables/kautian.ods   the Ministry of Education dictionary's open-data file, unchanged (CC BY-ND 3.0 TW); the
                       plugin reads its 語音差異 sheet at load (`taiwanese_ods.zig`, the reference's
                       `nan/accent_region.py build`), so the pack carries the ODS itself rather than a table
                       built from it here.
  tables/tailo_syllables.json, tables/tl_logdur.json  copied unchanged for the record: `tailo_text.inventory()`
                       returns the first and no ported module reads either (the reference's engine reads neither on
                       the serve path; `tl_logdur.json` feeds `timing_v7.py`'s Tâi-lô tempo arm, which
                       `config.zig` states is not taken).

Three sorted binary tables, read by one loader each: magic, u32 version 1, u32 count, entries, trailer magic.
  han2tl.bin   BMHAN2TL ... LTH2NAMB   u16 key length, u16 reading length, key, reading
  tl_words.bin BMTAILOW ... WOLIATMB   u16 key length, u16 bits length, key, '0'/'1' bits
  zh2tw.bin    BMZH2TW1 ... 1WT2HZMB   u16 key length, u16 rewrite length, key, rewrite
`sources.sha256` records the sha256 of every source file. Writes nowhere but <out directory>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

def table(path, magic, trailer, entries):
    out = bytearray()
    out += magic.encode()
    out += struct.pack('<II', 1, len(entries))
    for key, val in entries:
        kb, vb = key.encode('utf-8'), val.encode('utf-8')
        if not kb or len(kb) > 0xFFFF or len(vb) > 0xFFFF:
            raise SystemExit(f'{path}: key or value out of bounds: {key!r}')
        out += struct.pack('<HH', len(kb), len(vb)) + kb + vb
    out += trailer.encode()
    return bytes(out)


def json_object(path, what):
    try:
        v = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise SystemExit(f'{path}: not JSON ({what}): {exc}')
    if not isinstance(v, dict):
        raise SystemExit(f'{path}: {what} must be a JSON object')
    for k, val in v.items():
        if not isinstance(k, str) or not isinstance(val, str):
            raise SystemExit(f'{path}: {what} must map strings to strings ({k!r})')
    return v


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


def relative(bundle, path):
    try:
        return str(Path(path).resolve().relative_to(Path(bundle).resolve()))
    except ValueError:
        return str(path)


def provenance(bundle, sources, outputs):
    return {
        'reference': {'repo': 'OpenFormosa/BlueMagpie-TTS-v2', 'revision': REVISION},
        'bundle': str(bundle),
        'sha256sums': sums_result(bundle),
        'sources': {relative(bundle, p): {'bytes': Path(p).stat().st_size, 'sha256': sha256_file(p)}
                    for p in sources},
        'outputs': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256_file(p)} for p in outputs},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', nargs='?', type=Path)
    ap.add_argument('--out', dest='out_opt', type=Path, default=None)
    ap.add_argument('--bundle', type=Path, default=os.environ.get('AF_BUNDLE'))
    a = ap.parse_args()
    out = a.out_opt or a.out
    if out is None:
        raise SystemExit('pack_taiwanese.py <out directory>')
    bundle = a.bundle
    if bundle is None:
        raise SystemExit('no bundle: pass --bundle or set AF_BUNDLE')

    def source(rel):
        p = bundle / rel
        if not p.exists():
            raise SystemExit(f'{p} is missing (the weight bundle carries it)')
        return p

    han2tl_path = source('tables/han2tl.json')
    words_path = source('tables/tl_words.json')
    zh2tw_path = source('tables/zh2tw.json')
    ods_path = source('tables/kautian.ods')
    tailo_path = source('tables/tailo_syllables.json')
    logdur_path = source('tables/tl_logdur.json')
    han2tl = json_object(han2tl_path, 'the reading table')
    words = json_object(words_path, 'the word list')
    zh2tw = json_object(zh2tw_path, 'the translation cache')

    for k, v in words.items():
        if len(v) != len(k) or set(v) - {'0', '1'}:
            raise SystemExit(f'tl_words.json: {k!r} needs one 0/1 per character, got {v!r}')

    out.mkdir(parents=True, exist_ok=True)
    entries = {
        'han2tl.bin': table('han2tl', 'BMHAN2TL', 'LTH2NAMB', sorted(han2tl.items())),
        'tl_words.bin': table('tl_words', 'BMTAILOW', 'WOLIATMB', sorted(words.items())),
        'zh2tw.bin': table('zh2tw', 'BMZH2TW1', '1WT2HZMB', sorted(zh2tw.items())),
    }
    for name, body in entries.items():
        (out / name).write_bytes(body)
    # Copied, not converted: nothing ported reads them, but the pack stays the bundle's own bytes for these two.
    for src, name in ((ods_path, 'kautian.ods'), (tailo_path, 'tailo_syllables.json'), (logdur_path, 'tl_logdur.json')):
        (out / name).write_bytes(src.read_bytes())
    written = [out / n for n in (*entries, 'kautian.ods', 'tailo_syllables.json', 'tl_logdur.json')]
    doc = provenance(bundle, [han2tl_path, words_path, zh2tw_path, ods_path, tailo_path, logdur_path], written)
    (out / 'PROVENANCE.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    total = sum(p.stat().st_size for p in written)
    print(f'{out}: {len(han2tl)} readings, {len(words)} words, {len(zh2tw)} rewrites, '
          f'the dictionary table ({ods_path.stat().st_size} bytes); {total} bytes in {len(written)} files')


if __name__ == '__main__':
    main()
