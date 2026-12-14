#!/usr/bin/env python3
"""Pack the Taiwanese front end's tables for `plugins/tts_bluemagpie_v2/taiwanese.zig`.

    pack_taiwanese.py <out directory> [--bundle DIR]

Sources, all from the weight bundle (`AF_BUNDLE`, default `<repo>/assets/BlueMagpie-TTS-v2`):
  tables/han2tl.json   the reading table, {stretch of 1-4 characters: 'syllable syllable ...'}
  tables/tl_words.json the word list, {word: '110'}, one '0'/'1' per character
  tables/zh2tw.json    the translation cache, {Mandarin sentence: written Taiwanese}
  tables/kautian.ods   the Ministry of Education dictionary's open-data file, unchanged; the plugin reads its
                       語音差異 sheet at load (`taiwanese_ods.zig`, the reference's `nan/accent_region.py build`),
                       so the pack carries the ODS itself rather than a table built from it here.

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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path)
    ap.add_argument('--bundle', type=Path, default=os.environ.get('AF_BUNDLE'))
    a = ap.parse_args()
    bundle = a.bundle
    if bundle is None:
        raise SystemExit('no bundle: pass --bundle or set AF_BUNDLE')

    assets = {}

    def source(rel):
        p = bundle / rel
        if not p.exists():
            raise SystemExit(f'{p} is missing (the weight bundle carries it)')
        assets[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        return p

    han2tl = json_object(source('tables/han2tl.json'), 'the reading table')
    words = json_object(source('tables/tl_words.json'), 'the word list')
    zh2tw_path = bundle / 'tables/zh2tw.json'
    zh2tw = json_object(zh2tw_path, 'the translation cache') or {}
    if zh2tw_path.exists():
        assets[str(zh2tw_path)] = hashlib.sha256(zh2tw_path.read_bytes()).hexdigest()

    ods_path = source('tables/kautian.ods')

    for k, v in words.items():
        if len(v) != len(k) or set(v) - {'0', '1'}:
            raise SystemExit(f'tl_words.json: {k!r} needs one 0/1 per character, got {v!r}')

    entries = {
        'han2tl.bin': table('han2tl', 'BMHAN2TL', 'LTH2NAMB', sorted(han2tl.items())),
        'tl_words.bin': table('tl_words', 'BMTAILOW', 'WOLIATMB', sorted(words.items())),
        'zh2tw.bin': table('zh2tw', 'BMZH2TW1', '1WT2HZMB', sorted(zh2tw.items())),
        'kautian.ods': ods_path.read_bytes(),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    for name, body in entries.items():
        (a.out / name).write_bytes(body)
    (a.out / 'sources.sha256').write_text(json.dumps(assets, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    total = sum(len(v) for v in entries.values())
    print(f'{a.out}: {len(han2tl)} readings, {len(words)} words, {len(zh2tw)} rewrites, '
          f'the dictionary table ({len(entries["kautian.ods"])} bytes); {total} bytes in {len(entries)} files')


if __name__ == '__main__':
    main()
