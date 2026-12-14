#!/usr/bin/env python3
"""The pack of mandarin.zig: the reference's MFA tables as bounded binary tables, plus the lookup tables the
Mandarin path reads.

    pack_mandarin.py [bundle] [out directory]     defaults: /tmp/bm/v2/fe-bundle-mandarin /tmp/bm/v2/mandarin/pack

Sources (all public, or tables the fixture script writes into the scratch bundle in the reference's own schema):
the MFA `mandarin_taiwan_mfa.dict` (`mfa_frontend.py:138-143`, six tab fields, field 1 probability, field 5 phones),
`acoustic/meta.json['phones']` (`mfa_frontend.py:137`), `tables/pronunciation_memo.json` (`:144-157`),
`tables/pron_stats.json` (`frontend.py:21,32`), `tables/mfa_asset_pins.json` (`frontend.py:20,29`), dragonmapper's
hanzi->pinyin and zhuyin->pinyin tables (`frontend.py:59-70,84-100`; `mfa_frontend.py:114,181`) and Python's
`unicodedata` 15.0 (the per-codepoint NFKC, lower case, P/Z category and whitespace/decimal classes that
`mfa_frontend.normalized` uses, `:169-177`). Every source's sha256 is written to sources.json; the tables' own header
carries the sha256 of the source it was built from, so the plugin re-checks the bundle's pins at load
(`mfa_frontend.py:127-157`) instead of trusting the pack.

Nothing is written into the repository. Every table begins with an 80-byte header: magic, version, kind, the source
sha256, the body length and the body's sha256, so a truncated or hand-edited file is a named refusal at load.
"""

import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path

MAGIC = b"TBMZMAN1"
VERSION = 1
KINDS = {"dictionary": 1, "memo": 2, "stats": 3, "inventory": 4, "pins": 5,
         "pinyin": 6, "zhuyin": 7, "unicode": 8}
MODEL_REVISION = "cfbee14002d514fcf411c16676877a96b7afe6ff"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def u8(v):
    return struct.pack("<B", v)


def u16(v):
    return struct.pack("<H", v)


def u32(v):
    return struct.pack("<I", v)


def f64(v):
    return struct.pack("<d", v)


def s16(b):
    return u16(len(b)) + b


class Body:
    def __init__(self):
        self.parts = []
        self.size = 0

    def add(self, b):
        self.parts.append(b)
        self.size += len(b)

    def bytes(self):
        return b"".join(self.parts)


def write_table(out, name, kind, source_sha, body):
    payload = body.bytes() if isinstance(body, Body) else body
    header = MAGIC + u16(VERSION) + u16(kind) + source_sha + u32(len(payload)) + hashlib.sha256(payload).digest()
    path = out / f"{name}.bin"
    path.write_bytes(header + payload)
    return path


def read_dictionary(path):
    words, order = {}, []
    for line in Path(path).read_text().splitlines():
        fields = line.split("\t")
        if len(fields) != 6:
            raise SystemExit(f"{path}: a line has {len(fields)} fields, not the reference's 6: {line!r}")
        word, prob, phones = fields[0], float(fields[1]), fields[-1].split()
        if not phones:
            raise SystemExit(f"{path}: no phones on {line!r}")
        if word not in words:
            words[word] = []
            order.append(word)
        words[word].append((phones, prob))
    return words, order


def pack_dictionary(out, path):
    words, order = read_dictionary(path)
    phones = sorted({p for prons in words.values() for pr in prons for p in pr[0]})
    ids = {p: i for i, p in enumerate(phones)}
    body = Body()
    body.add(u32(len(order)))
    body.add(u32(len(phones)))
    for p in phones:
        body.add(s16(p.encode()))
    for word in order:
        body.add(s16(word.encode()))
        prons = words[word]
        body.add(u16(len(prons)))
        for pr, prob in prons:
            body.add(u16(len(pr)))
            for p in pr:
                body.add(u16(ids[p]))
            body.add(f64(prob))
    sorted_ids = sorted(range(len(order)), key=lambda i: order[i].encode())
    body.add(u32(len(sorted_ids)))
    for i in sorted_ids:
        body.add(u32(i))
    return write_table(out, "dictionary", KINDS["dictionary"], bytes.fromhex(digest(path)), body), \
        len(order), sum(len(v) for v in words.values()), len(phones)


def asset_map(doc):
    return {k: bytes.fromhex(v) for k, v in doc.items()}


def pack_memo(out, path):
    doc = json.loads(Path(path).read_text())
    if doc.get("source_MFA_revision") != MODEL_REVISION:
        raise SystemExit(f"{path}: source_MFA_revision is not the reference's {MODEL_REVISION}")
    body = Body()
    body.add(s16(doc["source_MFA_revision"].encode()))
    assets = doc["source_MFA_asset_sha256"]
    body.add(u32(len(assets)))
    for rel, sha in assets.items():
        body.add(s16(rel.encode()))
        body.add(bytes.fromhex(sha))
    words = doc["words"]
    body.add(u32(len(words)))
    for word, prons in words.items():
        body.add(s16(word.encode()))
        body.add(u16(len(prons)))
        for pr in prons:
            body.add(u16(len(pr)))
            for p in pr:
                body.add(s16(p.encode()))
    return write_table(out, "memo", KINDS["memo"], bytes.fromhex(digest(path)), body), len(words)


def pack_stats(out, path):
    doc = json.loads(Path(path).read_text())
    words = doc["words"]
    body = Body()
    body.add(u32(len(words)))
    for word, prons in words.items():
        body.add(s16(word.encode()))
        body.add(u16(len(prons)))
        for pron, count in prons.items():
            if not isinstance(count, (int, float)):
                raise SystemExit(f"{path}: count of {word!r}/{pron!r} is not a number")
            body.add(s16(pron.encode()))
            body.add(f64(float(count)))
    return write_table(out, "stats", KINDS["stats"], bytes.fromhex(digest(path)), body), len(words)


def pack_inventory(out, path):
    doc = json.loads(Path(path).read_text())
    phones = doc["phones"]
    body = Body()
    body.add(u32(len(phones)))
    for p in phones:
        body.add(s16(p.encode()))
    return write_table(out, "inventory", KINDS["inventory"], bytes.fromhex(digest(path)), body), len(phones)


def pack_pins(out, path):
    doc = json.loads(Path(path).read_text())
    body = Body()
    body.add(bytes.fromhex(doc["memo_sha256"]))
    assets = doc["assets"]
    body.add(u32(len(assets)))
    for rel, sha in assets.items():
        body.add(s16(rel.encode()))
        body.add(bytes.fromhex(sha))
    return write_table(out, "pins", KINDS["pins"], bytes.fromhex(digest(path)), body), len(assets)


def pack_pinyin(out, dictionary, order, stats, memo):
    """dragonmapper's hanzi->pinyin, restricted to the characters the syllable vote reads (`frontend.py:59-70`):
    single-codepoint stats words, dictionary words and memo words. `to_pinyin` returns the accented first reading
    (or the character itself when dragonmapper does not know it, which the loader's `reading()` then drops)."""
    from dragonmapper.hanzi import to_pinyin
    chars = set()
    for word in list(stats) + list(order) + list(memo):
        if len(word) == 1:
            chars.add(word)
    rows = []
    for ch in sorted(chars, key=ord):
        rows.append((ord(ch), to_pinyin(ch).lower().encode()))
    body = Body()
    body.add(u32(len(rows)))
    for cp, reading in rows:
        body.add(u32(cp))
        body.add(s16(reading))
    return write_table(out, "pinyin", KINDS["pinyin"], hashlib.sha256(b"").digest(), body), len(rows)


def pack_zhuyin(out):
    """dragonmapper's transcriptions.csv rows (`transcriptions.py:67-80`), the zhuyin syllable without its tone and
    the numbered pinyin syllable without its tone (`frontend.py:84-85`)."""
    from dragonmapper import transcriptions as T
    rows = sorted(((z.encode(), T._ZHUYIN_MAP[z]["Pinyin"].encode()) for z in T._ZHUYIN_MAP), key=lambda r: r[0])
    body = Body()
    body.add(u32(len(rows)))
    for z, p in rows:
        body.add(s16(z))
        body.add(s16(p))
    return write_table(out, "zhuyin", KINDS["zhuyin"], hashlib.sha256(b"").digest(), body), len(rows)


def ranges(predicate):
    out, start, prev = [], None, None
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            ok = False
        else:
            ok = predicate(chr(cp))
        if ok:
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            out.append((start, prev))
            start = None
    if start is not None:
        out.append((start, prev))
    return out


def pack_unicode(out):
    nfkc = []
    lower = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        n = unicodedata.normalize("NFKC", ch)
        if n != ch:
            nfkc.append((cp, [ord(c) for c in n]))
        low = ch.lower()
        if low != ch:
            lower.append((cp, low.encode()))
    pz = ranges(lambda c: unicodedata.category(c)[0] in "PZ")
    space = ranges(lambda c: c.isspace())
    nd = ranges(lambda c: unicodedata.category(c) == "Nd")
    body = Body()
    body.add(u32(len(nfkc)))
    for cp, cps in nfkc:
        body.add(u32(cp))
        body.add(u8(len(cps)))
        for c in cps:
            body.add(u32(c))
    body.add(u32(len(lower)))
    for cp, low in lower:
        body.add(u32(cp))
        body.add(u8(len(low)))
        body.add(low)
    for rs in (pz, space, nd):
        body.add(u32(len(rs)))
        for lo, hi in rs:
            body.add(u32(lo))
            body.add(u32(hi))
    return write_table(out, "unicode", KINDS["unicode"], hashlib.sha256(b"").digest(), body), \
        (len(nfkc), len(lower), len(pz), len(space), len(nd))


def main():
    bundle = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bm/v2/fe-bundle-mandarin")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/bm/v2/mandarin/pack")
    out.mkdir(parents=True, exist_ok=True)
    root = bundle / "third_party/mfa_mandarin"
    tables = bundle / "tables"
    dictionary_path = root / "dictionary/mandarin_taiwan_mfa.dict"
    inventory_path = root / "acoustic/meta.json"
    memo_path = tables / "pronunciation_memo.json"
    stats_path = tables / "pron_stats.json"
    pins_path = tables / "mfa_asset_pins.json"

    pins = json.loads(pins_path.read_text())
    memo = json.loads(memo_path.read_text())
    if memo["source_MFA_revision"] != MODEL_REVISION:
        raise SystemExit("the memo does not come from the pinned MFA revision")
    if memo["source_MFA_asset_sha256"] != pins["assets"]:
        raise SystemExit("the memo's asset pins differ from tables/mfa_asset_pins.json")
    if digest(memo_path) != pins["memo_sha256"]:
        raise SystemExit("the memo does not match its pin in tables/mfa_asset_pins.json")
    for rel, path in (("dictionary/mandarin_taiwan_mfa.dict", dictionary_path), ("acoustic/meta.json", inventory_path)):
        if rel in pins["assets"] and digest(path) != pins["assets"][rel]:
            raise SystemExit(f"{path} does not match its pin {pins['assets'][rel]} (mfa_frontend.py:127-129)")

    written = []
    path, nwords, nentries, nphones = pack_dictionary(out, dictionary_path)
    written.append(path)
    print(f"[pack] dictionary: {nwords} words, {nentries} entries, {nphones} distinct phones")
    path, nmemo = pack_memo(out, memo_path)
    written.append(path)
    print(f"[pack] memo: {nmemo} words")
    stats = json.loads(stats_path.read_text())["words"]
    path, nstats = pack_stats(out, stats_path)
    written.append(path)
    print(f"[pack] stats: {nstats} words")
    path, ninv = pack_inventory(out, inventory_path)
    written.append(path)
    print(f"[pack] inventory: {ninv} phones")
    path, npins = pack_pins(out, pins_path)
    written.append(path)
    print(f"[pack] pins: {npins} assets, memo {pins['memo_sha256'][:12]}…")
    words, order = read_dictionary(dictionary_path)
    path, npinyin = pack_pinyin(out, words, order, stats, memo["words"])
    written.append(path)
    print(f"[pack] pinyin: {npinyin} characters (dragonmapper {__import__('dragonmapper').__version__})")
    path, nzhuyin = pack_zhuyin(out)
    written.append(path)
    print(f"[pack] zhuyin: {nzhuyin} syllables")
    path, counts = pack_unicode(out)
    written.append(path)
    print(f"[pack] unicode {unicodedata.unidata_version}: nfkc {counts[0]}, lower {counts[1]}, "
          f"P/Z {counts[2]}, space {counts[3]}, Nd {counts[4]}")

    sums = "".join(f"{digest(p)}  {p.name}\n" for p in written)
    (out / "SHA256SUMS").write_text(sums)
    sources = {
        "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "commit": "458703a48557e323c15956ba1819e5e9877a9567",
                      "frontend_revision_constant": MODEL_REVISION},
        "bundle": {"dictionary": digest(dictionary_path), "inventory": digest(inventory_path),
                   "memo": digest(memo_path), "stats": digest(stats_path), "pins": digest(pins_path),
                   "pins_document": pins},
        "libraries": {"unicodedata": unicodedata.unidata_version,
                      "dragonmapper": __import__("dragonmapper").__version__},
        "pack": {p.name: digest(p) for p in written},
    }
    (out / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))
    total = sum(p.stat().st_size for p in written)
    print(f"[pack] {len(written)} tables, {total} bytes -> {out}")


if __name__ == "__main__":
    main()
