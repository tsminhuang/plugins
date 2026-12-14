#!/usr/bin/env python3
"""Build the two tables `g2p_zh.zig` reads: the model's toned syllables and dragonmapper's Han readings.

    tools/pack_g2p_zh.py <out dir> [--cache PATH] [--workers N]

Every table value is the reference's own output: a syllable's phone hypotheses come from the G2P model's FST
(`renderer-v5/mfa_lite/__init__.py:225-308`, `num_pronunciations=2`), a character's reading from dragonmapper
0.3.0's `to_pinyin` (`dragonmapper/hanzi.py:87-168`). No FST runs at inference; the packer is the only place
Pynini/OpenFst is needed.

The tables are written exactly as `g2p_zh.zig` reads them; `g2p_zh.json` next to them records the versions run,
the reference revision and the SHA256 of every source.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time

MAGIC = b"G2Z1"
KIND_SYLLABLE = 1
KIND_CHARACTER = 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def revision(repo):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def openfst_version():
    try:
        out = subprocess.run(["brew", "list", "--versions", "openfst"], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.split()[-1]
    except Exception:
        pass
    found = sorted(glob.glob("/opt/homebrew/Cellar/openfst/*"))
    return os.path.basename(found[-1]) if found else None


def package_version(name):
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", None)
    except Exception:
        return None


# ── the FST, once per worker ──

_FST = None


def _load_fst(model_dir):
    import pynini
    import pywrapfst
    from mfa_lite import PhonetisaurusRewriter
    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    return PhonetisaurusRewriter(
        pynini.Fst.read(os.path.join(model_dir, "model.fst")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "graphemes.sym")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "phones.sym")),
        num_pronunciations=2, grapheme_order=meta["grapheme_order"], graphemes=meta["graphemes"],
        unicode_decomposition=meta["unicode_decomposition"])


_INIT = {}


def _init(model_dir):
    _INIT["rw"] = _load_fst(model_dir)


def _work(text):
    try:
        return text, [[x.pronunciation, x.score] for x in _INIT["rw"](text)]
    except Exception:  # the reference's rewrite can fail to compose; `generated` never sees these inputs
        return text, []


def run_fst(model_dir, texts, cache_path, workers, log):
    """text -> [[phone string, score]...]; a disk cache makes a rebuild a rerun of the same answers."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = json.load(open(cache_path))
    todo = sorted(set(texts) - set(cache))
    if todo:
        t0 = time.time()
        import multiprocessing as mp
        with mp.Pool(min(workers, len(todo)), initializer=_init, initargs=(model_dir,)) as pool:
            for i, (text, value) in enumerate(pool.imap_unordered(_work, todo, chunksize=8)):
                cache[text] = value
                if cache_path and (i + 1) % 500 == 0:
                    json.dump(cache, open(cache_path, "w"))
        log("  %d FST calls in %.0f s" % (len(todo), time.time() - t0))
    if cache_path:
        json.dump(cache, open(cache_path, "w"))
    return {t: [(p.split(), s) for p, s in cache[t]] for t in texts}


# ── the binary tables ──


TABLE_VERSION = 2  # 2: the syllable aux carries the acoustic phone inventory, not the model's phone.sym


def header(kind, count, aux_len, data_len):
    data_off = 32 + aux_len
    index_off = data_off + data_len
    file_len = index_off + count * 12
    return struct.pack("<4sHHIIIIII", MAGIC, kind, TABLE_VERSION, count, aux_len, data_off, data_len, index_off,
                       file_len)


def write_text_table(path, kind, entries, aux=b""):
    data = bytearray()
    index = bytearray()
    for key, record in entries:
        key_off = len(data)
        data += key
        rec_off = len(data)
        data += record
        index += struct.pack("<IHIH", key_off, len(key), rec_off, len(record))
    body = header(kind, len(entries), len(aux), len(data)) + aux + bytes(data) + bytes(index)
    open(path, "wb").write(body)
    return len(body)


def write_char_table(path, entries):
    data = bytearray()
    index = bytearray()
    for cp, reading in entries:
        rec_off = len(data)
        data += struct.pack("<H", len(reading)) + reading
        index += struct.pack("<IIHH", cp, rec_off, len(reading) + 2, 0)
    body = header(KIND_CHARACTER, len(entries), 0, len(data)) + bytes(data) + bytes(index)
    open(path, "wb").write(body)
    return len(body)


def pronoun_record(prons):
    out = bytearray([len(prons)])
    for phones, score in prons:
        text = " ".join(phones).encode()
        out += struct.pack("<fH", score, len(text)) + text
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model-dir", default="/tmp/bm/v2/fst/mandarin_taiwan_mfa")
    ap.add_argument("--dict", default="/tmp/bm/v2/fst/mandarin_taiwan_mfa.dict")
    ap.add_argument("--acoustic", required=True,
                    help="the bundle's acoustic/meta.json; `frontend.py:93-112` checks against its phones")
    ap.add_argument("--repo", default=os.path.expanduser("~/tmp/bluemagpie-v2/repo"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    start = time.time()

    def log(msg):
        print(msg, flush=True)

    sys.path.insert(0, os.path.join(args.repo, "renderer-v5"))
    from dragonmapper import transcriptions as T
    from dragonmapper.hanzi import _CHARACTERS, _WORDS, to_pinyin

    meta = json.load(open(os.path.join(args.model_dir, "meta.json")))
    graphemes = set(meta["graphemes"])
    model_phones = [line.rstrip("\n").split("\t")[0]
                    for line in open(os.path.join(args.model_dir, "phones.sym"))]
    model_phones = [p for p in model_phones if p != "<eps>"]
    allowed = json.load(open(args.acoustic))["phones"]
    assert all(" " not in p for p in allowed), "acoustic phone with a space"
    outside = sorted(set(model_phones) - set(allowed))
    assert not outside, "phones.sym outside the acoustic inventory: %s" % outside
    log("inventory: %d model phones, all inside the acoustic %d" % (len(model_phones), len(allowed)))

    # 1. every character dragonmapper reads: the union of its character table and its single-character words.
    chars = {}
    for c in sorted(set(_CHARACTERS) | {w for w in _WORDS if len(w) == 1}):
        p = to_pinyin(c)
        if p and p != c:
            chars[ord(c)] = p
    log("characters: %d" % len(chars))
    readings = sorted({p for p in chars.values()})
    assert all(" " not in p for p in readings), "dragonmapper reading with a space"
    assert all("'" not in p for p in readings), "a multi-syllable single-character reading"
    assert all(p == p.lower() for p in readings), "dragonmapper reading with an uppercase letter"

    # 2. the FST's input domain: every syllable of every reading, plus the tone-1 accented form `pinyin_phones`
    # asks for (`frontend.py:96-99`), so the tone-writing fallback is a table lookup too.
    syllables = sorted({s for p in readings for s in p.split("'") if all(c in graphemes for c in s)})
    bad_syllables = sorted({s for p in readings for s in p.split("'") if not all(c in graphemes for c in s)})
    bases = set()
    for s in syllables:
        try:
            numbered = T.accented_to_numbered(s)
        except Exception:
            continue
        if re.fullmatch(r"[a-zü]+[1-5]?", numbered):
            bases.add(numbered.rstrip("012345"))
    tone1 = set()
    for base in bases:
        acc = T.numbered_to_accented(base.replace("ü", "v") + "1").lower()
        if all(c in graphemes for c in acc):
            tone1.add(acc)
    extra = sorted(tone1 - set(syllables))
    log("syllables: %d from readings (%d not in the grapheme set), %d tone-1 forms added, %d bases"
        % (len(syllables), len(bad_syllables), len(extra), len(bases)))

    # 3. run the model on every input
    inputs = syllables + extra
    results = run_fst(args.model_dir, inputs, args.cache, args.workers, log)

    # 4. the syllable table (a dropped empty result is the reference's G2P_no_pronunciation branch)
    syll_entries = []
    dropped = 0
    for s in syllables + extra:
        prons = results[s]
        if not prons:
            dropped += 1
            continue
        syll_entries.append((s.encode(), pronoun_record(prons)))
    syll_entries.sort()
    log("syllable table: %d entries (%d inputs without a hypothesis)" % (len(syll_entries), dropped))

    aux = struct.pack("<H", sum(len(c.encode()) for c in graphemes))
    aux += "".join(sorted(graphemes)).encode()
    aux += " ".join(allowed).encode()

    os.makedirs(args.out, exist_ok=True)
    sizes = {}
    sizes["g2p_zh_syllables.bin"] = write_text_table(
        os.path.join(args.out, "g2p_zh_syllables.bin"), KIND_SYLLABLE, syll_entries, aux)
    sizes["g2p_zh_chars.bin"] = write_char_table(
        os.path.join(args.out, "g2p_zh_chars.bin"),
        [(cp, reading.encode()) for cp, reading in sorted(chars.items())])

    dragonmapper_data = os.path.join(os.path.dirname(__import__("dragonmapper").__file__), "data")
    sources = {
        "mandarin_taiwan_mfa/model.fst": os.path.join(args.model_dir, "model.fst"),
        "mandarin_taiwan_mfa/graphemes.sym": os.path.join(args.model_dir, "graphemes.sym"),
        "mandarin_taiwan_mfa/phones.sym": os.path.join(args.model_dir, "phones.sym"),
        "mandarin_taiwan_mfa/meta.json": os.path.join(args.model_dir, "meta.json"),
        "mandarin_taiwan_mfa.dict": args.dict,
        "acoustic/meta.json": args.acoustic,
        "dragonmapper/hanzi_pinyin_characters.tsv": os.path.join(dragonmapper_data, "hanzi_pinyin_characters.tsv"),
        "dragonmapper/hanzi_pinyin_words.tsv": os.path.join(dragonmapper_data, "hanzi_pinyin_words.tsv"),
    }
    sidecar = {
        "tool": "tools/pack_g2p_zh.py",
        "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "revision": revision(args.repo)},
        "model_revision": "cfbee14002d514fcf411c16676877a96b7afe6ff",
        "versions": {
            "python": sys.version.split()[0],
            "pynini": package_version("pynini"),
            "openfst": openfst_version(),
            "dragonmapper": package_version("dragonmapper"),
        },
        "sources": {name: {"sha256": sha256(path), "bytes": os.path.getsize(path)}
                    for name, path in sources.items()},
        "counts": {
            "characters": len(chars),
            "syllables_from_readings": len(syllables),
            "syllable_keys": len(syll_entries),
            "tone1_added": len(syll_entries) - (len(syllables) - dropped),
            "syllables_without_hypothesis": dropped,
            "toneless_bases": len(bases),
            "non_grapheme_syllables": bad_syllables,
            "acoustic_phones": len(allowed),
        },
        "files": sizes,
        "build_seconds": round(time.time() - start, 1),
    }
    json.dump(sidecar, open(os.path.join(args.out, "g2p_zh.json"), "w"), indent=1, sort_keys=True)
    log(json.dumps({"files": sizes, "counts": sidecar["counts"], "build_seconds": sidecar["build_seconds"]},
                   sort_keys=True))


if __name__ == "__main__":
    main()
