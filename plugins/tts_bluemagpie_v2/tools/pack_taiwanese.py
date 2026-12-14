#!/usr/bin/env python3
"""Pack the Taiwanese front end's tables for `plugins/tts_bluemagpie_v2/taiwanese.zig`.

    pack_taiwanese.py <out directory> [--bundle DIR] [--accents FILE] [--repo DIR]

Sources, all from the weight bundle (`AF_BUNDLE`, default `<repo>/assets/BlueMagpie-TTS-v2`):
  tables/han2tl.json            the reading table, {stretch of 1-4 characters: 'syllable syllable ...'}
  tables/tl_words.json          the word list, {word: '110'}, one '0'/'1' per character
  tables/zh2tw.json             the translation cache, {Mandarin sentence: written Taiwanese}
  nan/models/accent_regions.json  the place table: {character: [{place: syllable}, ...]}, built from the bundle's
                                 tables/kautian.ods by the reference `nan/accent_region.py build` (install_assets.py
                                 runs it); the file is not part of the bundle. With --repo and the ODS present but
                                 no file it is built here into a temporary directory; without either, the pack
                                 carries no place rows and only the two general rules apply.

Four sorted binary tables, read by one loader each: magic, u32 version 1, u32 count, entries, trailer magic.
  han2tl.bin   BMHAN2TL ... LTH2NAMB   u16 key length, u16 reading length, key, reading
  tl_words.bin BMTAILOW ... WOLIATMB   u16 key length, u16 bits length, key, '0'/'1' bits
  zh2tw.bin    BMZH2TW1 ... 1WT2HZMB   u16 key length, u16 rewrite length, key, rewrite
  accent_regions.bin BMACCENT ... TNECCAMM
               u16 character length, character, u8 rows; per row: u8 pairs, and per pair u8 place (the order of
               `taiwanese.PLACES`) and u16 length + syllable.
`sources.sha256` records the sha256 of every source file. Writes nowhere but <out directory>.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

PLACES = ['鹿港', '三峽', '臺北', '宜蘭', '臺南', '高雄', '金門', '馬公', '新竹', '臺中']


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


def read_accent_file(path, what):
    v = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(v, dict):
        raise SystemExit(f'{path}: {what} must be a JSON object')
    for ch, rows in v.items():
        if not isinstance(ch, str) or len(ch) != 1 or not isinstance(rows, list) or not rows:
            raise SystemExit(f'{path}: a character must map to a non-empty list of rows ({ch!r})')
        for row in rows:
            if not isinstance(row, dict) or not row:
                raise SystemExit(f'{path}: empty or non-object row for {ch!r}')
            for place, syl in row.items():
                if place not in PLACES or not isinstance(syl, str) or not syl:
                    raise SystemExit(f'{path}: {ch!r}: bad place or reading {place!r}: {syl!r}')
    return v


def build_accents(repo, bundle):
    """`nan/accent_region.py build <kautian.ods>` when the ODS is in the bundle and the reference is available."""
    ods = bundle / 'tables/kautian.ods'
    if not ods.exists() or repo is None:
        return None
    sys.path.insert(0, str(repo / 'nan'))
    try:
        import accent_region  # the reference's builder
    except Exception as exc:  # noqa: BLE001 - any import failure means no table
        raise SystemExit(f'--repo {repo}: cannot import nan/accent_region.py: {exc!r}')
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'accent_regions.json'
        n, rows, _bad = accent_region.build(ods, out)
        print(f'place accents: {n} characters, {rows} rows with readings that differ by place (from {ods})')
        return json.loads(out.read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out', type=Path)
    ap.add_argument('--bundle', type=Path, default=os.environ.get('AF_BUNDLE'))
    ap.add_argument('--accents', type=Path, help='nan/models/accent_regions.json built on this machine')
    ap.add_argument('--repo', type=Path, help='the BlueMagpie-TTS-v2 checkout, to build accents from the bundle ODS')
    a = ap.parse_args()
    repo = a.repo
    if repo is None and (Path(__file__).resolve().parents[3] / 'nan/accent_region.py').exists():
        repo = Path(__file__).resolve().parents[3]
    bundle = a.bundle
    if bundle is None:
        if repo is None:
            raise SystemExit('no bundle: pass --bundle or set AF_BUNDLE')
        bundle = repo / 'assets/BlueMagpie-TTS-v2'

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

    accent_path = a.accents
    accents = None
    if accent_path is not None:
        assets[str(accent_path)] = hashlib.sha256(accent_path.read_bytes()).hexdigest()
        accents = read_accent_file(accent_path, 'the place table')
    else:
        if repo is not None:
            p = repo / 'nan/models/accent_regions.json'
            if p.exists():
                assets[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
                accents = read_accent_file(p, 'the place table')
        if accents is None:
            accents = build_accents(repo, bundle)
    if accents is None:
        accents = {}
        print('place accents: no table; only the two general rules will apply')

    for k, v in words.items():
        if len(v) != len(k) or set(v) - {'0', '1'}:
            raise SystemExit(f'tl_words.json: {k!r} needs one 0/1 per character, got {v!r}')

    entries = {
        'han2tl.bin': table('han2tl', 'BMHAN2TL', 'LTH2NAMB', sorted(han2tl.items())),
        'tl_words.bin': table('tl_words', 'BMTAILOW', 'WOLIATMB', sorted(words.items())),
        'zh2tw.bin': table('zh2tw', 'BMZH2TW1', '1WT2HZMB', sorted(zh2tw.items())),
    }
    acc = bytearray(b'BMACCENT' + struct.pack('<II', 1, len(accents)))
    for ch in sorted(accents):
        rows = accents[ch]
        cb = ch.encode('utf-8')
        acc += struct.pack('<H', len(cb)) + cb + bytes([len(rows)])
        for row in rows:
            pairs = sorted((PLACES.index(p), s) for p, s in row.items())
            acc += bytes([len(pairs)])
            for pl, syl in pairs:
                sb = syl.encode('utf-8')
                acc += bytes([pl]) + struct.pack('<H', len(sb)) + sb
    acc += b'TNECCAMM'
    entries['accent_regions.bin'] = bytes(acc)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, body in entries.items():
        (a.out / name).write_bytes(body)
    (a.out / 'sources.sha256').write_text(json.dumps(assets, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    total = sum(len(v) for v in entries.values())
    print(f'{a.out}: {len(han2tl)} readings, {len(words)} words, {len(zh2tw)} rewrites, {len(accents)} characters by place; '
          f'{total} bytes in {len(entries)} tables')


if __name__ == '__main__':
    main()
