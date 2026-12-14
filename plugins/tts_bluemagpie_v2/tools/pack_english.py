#!/usr/bin/env python3
"""The pack of english.zig: CMUdict and the four out-of-vocabulary tables as one sorted binary, plus its sources.

    pack_english.py <out dir> [--bundle DIR] [--cmudict FILE]

Sources, all read the way the reference reads them:

* `third_party/cmudict.dict` of the bundle: `line.split('#')[0].split()`, an entry with one field or a `(` in its first
  field skipped, each phone's digit dropped except a primary-stress `1` (`english.py:25-30`, `english_stress.py:34-38`).
* `tables/extra.dict`: the same line shape (`english_g2p.py:54-58`).
* `tables/g2p_words.json` then `tables/g2p_words_compound.json`: `{word: [[phones], ...]}`, merged as `Reader` merges
  them — within the first table the file's last spelling of a `key()` wins (`english_g2p.py:59` builds it with a
  dict comprehension), and the second table only fills keys the first lacks (`:60-61`) — under `key()` (lowercased,
  `[a-z']` only, 40 characters).
* `tables/g2p_lexicon.json`: `{word: [phones]}` (`english_g2p.py:62`).
* `tables/en_common.json`: `{word: count}` (`english_g2p.py:63`).

`english.bin`: little-endian, magic `BENG`, version 1, a table of five (offset, length) sections. Each section is
`u32 n`, `n` `u32` offsets of the entries relative to the section start, then the entries; entry `i` ends where entry
`i+1` begins and entry `n-1` at the section end. Entry records: a word's length and bytes, then its payload — phone
codes (`u8`, `0x80` = primary stress) with their count, a count of alternatives each with its own count, or a `u32`
count. Words are sorted by bytes; the loader refuses anything that is not, or that is truncated.

`--case-ranges` prints the two Unicode case tables `english.zig` carries: which code points Python 3.12 reports as
uppercase (`str.isupper`) and as lowercase or titlecase. The reference decides letter spelling with `word.isupper()`
(`english.py:36`), so the module must classify a code point the way that call does.
"""
import argparse
import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path

BASE = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'B', 'CH', 'D', 'DH', 'EH', 'ER', 'EY', 'F', 'G', 'HH', 'IH', 'IY',
        'JH', 'K', 'L', 'M', 'N', 'NG', 'OW', 'OY', 'P', 'R', 'S', 'SH', 'T', 'TH', 'UH', 'UW', 'V', 'W', 'Y', 'Z',
        'ZH']  # sorted(PROXY) of english.py:21
CODE = {p: i for i, p in enumerate(BASE)}
LETTERS = "abcdefghijklmnopqrstuvwxyz'"


def key(word):
    """`english_g2p.py:32-33`: lowercased, letters and apostrophes only, 40 characters."""
    return ''.join(c for c in word.lower() if c in LETTERS)[:40]


def phones(p, where):
    out = bytearray()
    for x in p:
        stress = x.endswith('1')
        if not stress and x[-1:].isdigit() and x[-1] not in '02':
            raise SystemExit(f'{where}: phone {x!r} carries a stress digit other than 0, 1 or 2')
        base = x[:-1] if x[-1:].isdigit() else x
        if base not in CODE:
            raise SystemExit(f'{where}: phone {x!r} is not one of the 39 ARPAbet symbols')
        out.append(CODE[base] | (0x80 if stress else 0))
    if not out:
        raise SystemExit(f'{where}: an empty pronunciation')
    return bytes(out)


def dict_entries(path, where):
    """A CMUdict-shaped file: `word phones...`, `#` comments, variant `word(1)` lines skipped (`english.py:26-30`)."""
    d = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        f = line.split('#')[0].split()
        if len(f) > 1 and '(' not in f[0]:
            d[f[0]] = phones(f[1:], f'{where}:{f[0]}')
    return d


def record(word, payload):
    w = word.encode()
    if not 1 <= len(w) <= 64 or not all(0x21 <= b <= 0x7E for b in w):
        raise SystemExit(f'{word!r}: not a short printable ASCII word')
    return bytes([len(w)]) + w + payload


def section(entries):
    """`u32 n`, `n` entry offsets relative to the section start, then the records."""
    n = len(entries)
    head = 4 + 4 * n
    offsets, blob = [], bytearray()
    for rec in entries:
        offsets.append(head + len(blob))
        blob += rec
    out = struct.pack('<I', n) + b''.join(struct.pack('<I', o) for o in offsets) + bytes(blob)
    assert struct.unpack('<I', out[:4])[0] == n
    return out


def build(bundle, cmudict):
    cmu = dict_entries(cmudict, str(cmudict))
    extra = dict_entries(bundle / 'tables/extra.dict', 'extra.dict')
    table = {}
    for name, overwrite in (('g2p_words.json', True), ('g2p_words_compound.json', False)):
        for w, alts in json.loads((bundle / 'tables' / name).read_text()).items():
            k = key(w)
            if overwrite or k not in table:
                table[k] = [phones(a, f'{name}:{w}') for a in alts]
    # `Reader` looks these two up by `key(word)` but stores the file's own keys (`english_g2p.py:55-58,62-63`): a
    # table written with another spelling is simply never found, as in the reference. The n-best tables are keyed
    # by the reader itself (`english_g2p.py:59-61`), so those keys go through `key()` here.
    voted = {w: phones(p, f'g2p_lexicon.json:{w}')
             for w, p in json.loads((bundle / 'tables/g2p_lexicon.json').read_text()).items()}
    common = {w: int(c) for w, c in json.loads((bundle / 'tables/en_common.json').read_text()).items()}
    cmu, extra = dict(sorted(cmu.items())), dict(sorted(extra.items()))
    voted, common = dict(sorted(voted.items())), dict(sorted(common.items()))
    nb = dict(sorted((k, v) for k, v in table.items() if v))
    sections = [
        section([record(w, bytes([len(p)]) + p) for w, p in cmu.items()]),
        section([record(w, bytes([len(p)]) + p) for w, p in extra.items()]),
        section([record(w, bytes([len(a)]) + b''.join(bytes([len(p)]) + p for p in a))
                 for w, a in nb.items()]),
        section([record(w, bytes([len(p)]) + p) for w, p in voted.items()]),
        section([record(w, struct.pack('<I', c)) for w, c in common.items()]),
    ]
    head = 12 + 8 * len(sections)
    offs, pos = [], head
    for s in sections:
        offs.append((pos, len(s)))
        pos += len(s)
    out = b'BENG' + struct.pack('<II', 1, len(sections))
    out += b''.join(struct.pack('<II', o, n) for o, n in offs)
    out += b''.join(sections)
    sources = [cmudict, *(bundle / 'tables' / n for n in
               ('extra.dict', 'g2p_words.json', 'g2p_words_compound.json', 'g2p_lexicon.json', 'en_common.json'))]
    return out, sources, len(cmu), len(extra), len(nb), len(voted), len(common)


def case_ranges():
    """The same maximal ranges `english.zig` carries, as Zig source."""
    def runs(pred):
        out, start = [], None
        for c in range(0x110000):
            v = pred(chr(c))
            if v and start is None:
                start = c
            elif not v and start is not None:
                out.append((start, c - 1))
                start = None
        if start is not None:
            out.append((start, 0x10FFFF))
        return out

    up = runs(lambda ch: ch.isupper())
    lo = runs(lambda ch: (ch.islower() or unicodedata.category(ch) == 'Lt') and not ch.isupper())
    for name, rs in (('upper_ranges', up), ('lower_ranges', lo)):
        print(f'/// {len(rs)} ranges.')
        print(f'const {name} = [_][2]u21{{')
        for i in range(0, len(rs), 2):
            print('    ' + ' '.join(f'.{{ 0x{a:X}, 0x{b:X} }},' for a, b in rs[i:i + 3]))
        print('};')


REVISION = '7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0'


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sums_result(bundle):
    """The bundle's own `SHA256SUMS`, re-checked file by file; one listed file differs upstream (a document)."""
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
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?')
    ap.add_argument('--bundle', default='/tmp/bm/v2/fe-bundle-english')
    ap.add_argument('--cmudict', default=None)
    ap.add_argument('--case-ranges', action='store_true', help='print the Unicode case tables english.zig carries')
    a = ap.parse_args()
    if a.case_ranges:
        case_ranges()
        return
    if not a.out:
        raise SystemExit('pack_english.py <out dir>')
    bundle = Path(a.bundle)
    cmudict = Path(a.cmudict or bundle / 'third_party/cmudict.dict')
    blob, sources, n_cmu, n_extra, n_nb, n_voted, n_common = build(bundle, cmudict)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'english.bin').write_bytes(blob)
    doc = provenance(bundle, sources, [out / 'english.bin'])
    (out / 'PROVENANCE.json').write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'english.bin: {len(blob)} bytes; cmudict {n_cmu} words, extra {n_extra}, n-best {n_nb}, '
          f'voted {n_voted}, common {n_common}')
    for rel, h in doc['sources'].items():
        print(f"  {h['sha256']}  {rel}")


if __name__ == '__main__':
    main()
