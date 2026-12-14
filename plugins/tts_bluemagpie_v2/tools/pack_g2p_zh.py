#!/usr/bin/env python3
"""The tables `g2p_zh.zig` reads: dragonmapper's readings and the model FST, copied unchanged.

    tools/pack_g2p_zh.py <out dir> --model-dir <bundle>/third_party/mfa_mandarin/g2p/mandarin_taiwan_mfa \
        --acoustic <bundle>/third_party/mfa_mandarin/acoustic/meta.json

Writes `g2p_zh_chars.bin` (dragonmapper `_CHARACTERS`: a character to its first reading, case preserved),
`g2p_zh_words.bin` (`_WORDS`: a CC-CEDICT word to its first reading) and copies `model.fst` unchanged; the
character file's auxiliary block carries `meta.json`'s grapheme set and `acoustic/meta.json`'s phone inventory.
`g2p_zh.json` beside them records the versions, the reference revision and the SHA256 of every source.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time

MAGIC = b"G2Z1"
VERSION = 3
KIND_CHARS = 1
KIND_WORDS = 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def header(kind, count, aux_len, data_len):
    data_off = 32 + aux_len
    index_off = data_off + data_len
    return struct.pack("<4sHHIIIIII", MAGIC, kind, VERSION, count, aux_len, data_off, data_len, index_off,
                       index_off + count * 12)


def write_text_table(path, kind, entries, aux=b""):
    data = bytearray()
    index = bytearray()
    for key, rec in entries:
        ko = len(data)
        data += key
        ro = len(data)
        data += rec
        index += struct.pack("<IHIH", ko, len(key), ro, len(rec))
    body = header(kind, len(entries), len(aux), len(data)) + aux + bytes(data) + bytes(index)
    with open(path, "wb") as f:
        f.write(body)
    return len(body)


def write_char_table(path, entries):
    data = bytearray()
    index = bytearray()
    for cp, reading in entries:
        ro = len(data)
        rec = struct.pack("<H", len(reading)) + reading
        data += rec
        index += struct.pack("<IIH2x", cp, ro, len(rec))
    body = header(KIND_CHARS, len(entries), 0, len(data)) + bytes(data) + bytes(index)
    with open(path, "wb") as f:
        f.write(body)
    return len(body)


def package_version(name):
    try:
        return __import__(name).__version__
    except Exception:
        return None


def openfst_version():
    try:
        from pynini import __version__ as pynini_version
        out = subprocess.run(["pynini"], capture_output=True, text=True)
        return pynini_version, out.stdout.splitlines()[:3]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model-dir", default="/tmp/bm/v2/fst/mandarin_taiwan_mfa")
    ap.add_argument("--acoustic", required=True)
    ap.add_argument("--repo", default=os.path.expanduser("~/tmp/bluemagpie-v2/repo"))
    args = ap.parse_args()
    start = time.time()
    sys.path.insert(0, os.path.join(args.repo, "renderer-v5"))
    from dragonmapper.hanzi import _CHARACTERS, _WORDS

    meta = json.load(open(os.path.join(args.model_dir, "meta.json")))
    graphemes = sorted(set(meta["graphemes"]))
    allowed = json.load(open(args.acoustic))["phones"]
    assert all(" " not in p for p in allowed), "acoustic phone with a space"
    char_entries = [(ord(c), _CHARACTERS[c][0].encode()) for c in sorted(_CHARACTERS) if len(c) == 1]
    word_entries = [(w.encode(), _WORDS[w][0].encode()) for w in sorted(_WORDS)]
    assert all(isinstance(c, int) for c, _ in char_entries)
    pass
    aux = struct.pack("<H", sum(len(g.encode()) for g in graphemes))
    aux += "".join(graphemes).encode()
    aux += " ".join(allowed).encode()

    os.makedirs(args.out, exist_ok=True)
    sizes = {}
    sizes["g2p_zh_chars.bin"] = write_char_table(os.path.join(args.out, "g2p_zh_chars.bin"), char_entries)
    sizes["g2p_zh_words.bin"] = write_text_table(os.path.join(args.out, "g2p_zh_words.bin"), KIND_WORDS,
                                                 word_entries)
    # the character file's auxiliary block goes in its header; rewrite with the aux in place
    body = open(os.path.join(args.out, "g2p_zh_chars.bin"), "rb").read()
    data_len = struct.unpack_from("<I", body, 20)[0]
    body = header(KIND_CHARS, len(char_entries), len(aux), data_len) + aux + body[32:]
    open(os.path.join(args.out, "g2p_zh_chars.bin"), "wb").write(body)
    sizes["g2p_zh_chars.bin"] = len(body)

    fst_path = os.path.join(args.model_dir, "model.fst")
    shutil.copyfile(fst_path, os.path.join(args.out, "model.fst"))
    sizes["model.fst"] = os.path.getsize(fst_path)

    sources = {
        "g2p/mandarin_taiwan_mfa/model.fst": fst_path,
        "g2p/mandarin_taiwan_mfa/graphemes.sym": os.path.join(args.model_dir, "graphemes.sym"),
        "g2p/mandarin_taiwan_mfa/phones.sym": os.path.join(args.model_dir, "phones.sym"),
        "g2p/mandarin_taiwan_mfa/meta.json": os.path.join(args.model_dir, "meta.json"),
        "acoustic/meta.json": args.acoustic,
        "dragonmapper/hanzi_pinyin_characters.tsv": os.path.join(
            os.path.dirname(__import__("dragonmapper").__file__), "data", "hanzi_pinyin_characters.tsv"),
        "dragonmapper/hanzi_pinyin_words.tsv": os.path.join(
            os.path.dirname(__import__("dragonmapper").__file__), "data", "hanzi_pinyin_words.tsv"),
    }
    sidecar = {
        "tool": "tools/pack_g2p_zh.py",
        "reference": {
            "repo": "OpenFormosa/BlueMagpie-TTS-v2",
            "revision": subprocess.run(["git", "-C", args.repo, "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(),
        },
        "model_revision": "cfbee14002d514fcf411c16676877a96b7afe6ff",
        "versions": {
            "python": sys.version.split()[0],
            "pynini": package_version("pynini"),
            "dragonmapper": package_version("dragonmapper"),
        },
        "sources": {name: {"sha256": sha256(path), "bytes": os.path.getsize(path)}
                    for name, path in sources.items()},
        "counts": {"characters": len(char_entries), "words": len(word_entries),
                   "graphemes": len(graphemes), "acoustic_phones": len(allowed)},
        "files": sizes,
        "build_seconds": round(time.time() - start, 1),
    }
    json.dump(sidecar, open(os.path.join(args.out, "g2p_zh.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps({"files": sizes, "counts": sidecar["counts"], "build_seconds": sidecar["build_seconds"]}))


if __name__ == "__main__":
    main()
