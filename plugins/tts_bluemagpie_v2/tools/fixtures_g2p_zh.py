#!/usr/bin/env python3
"""The fixture of `g2p_zh.zig`: the reference's own answers for the Mandarin G2P fallback.

    tools/fixtures_g2p_zh.py [out directory] [--pack /tmp/bm/v2/g2p_zh/pack]

Every expected value is produced by OpenFormosa/BlueMagpie-TTS-v2 at 458703a485 with its own methods, bound to a
stand-in `self` that supplies only the attributes those methods read (the full front end needs the gated bundle):
`MandarinFrontend.generated` (`renderer-v5/mfa_frontend.py:179-190`) and `Frontend.pinyin_phones`
(`renderer-v5/frontend.py:91-111`, its `syllable_table` forced empty so the FST fallback is exercised). The
acoustic inventory is the gated bundle's `acoustic/meta.json`, whose SHA256 matches `tables/mfa_asset_pins.json`
(the G2P model files and the dictionary are byte-identical to that pinned copy too). The tables `g2p_zh.zig` reads are parsed
to record the set of apostrophe words whose word-level top-1 the plain per-syllable rule misses.

The word corpus is the pkuseg `spacy_ontonotes` unigram list (`features.msgpack`), restricted to 2-3 character
Han words absent from the pinned dictionary and from dragonmapper's CC-CEDICT word map, plus 2- and 3-character
names, rare characters and traditional spellings (whose simplified form is what is fed to the G2P).
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from collections import Counter


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_version(name):
    try:
        return getattr(__import__(name), "__version__", None)
    except Exception:
        return None


# ── the tables the plugin reads ──


def parse_prons(rec):
    n = rec[0]
    off, out = 1, []
    for _ in range(n):
        score, length = struct.unpack_from("<fH", rec, off)
        off += 6
        out.append((rec[off:off + length].decode().split(), score))
        off += length
    return out


def read_text_table(path):
    b = open(path, "rb").read()
    magic, kind, version, count, aux_len, _, data_len, index_off, file_len = struct.unpack_from(
        "<4sHHIIIIII", b, 0)
    assert magic == b"G2Z1" and version == 2 and file_len == len(b)
    data = b[32 + aux_len:32 + aux_len + data_len]
    aux = b[32:32 + aux_len]
    table = {}
    for i in range(count):
        ko, kl, ro, rl = struct.unpack_from("<IHIH", b, index_off + i * 12)
        table[data[ko:ko + kl].decode()] = parse_prons(data[ro:ro + rl])
    return table, aux


def read_char_table(path):
    b = open(path, "rb").read()
    magic, kind, version, count, aux_len, _, data_len, index_off, file_len = struct.unpack_from(
        "<4sHHIIIIII", b, 0)
    assert magic == b"G2Z1" and version == 2 and kind == 2 and file_len == len(b)
    data = b[32 + aux_len:32 + aux_len + data_len]
    table = {}
    for i in range(count):
        cp, off, length, _ = struct.unpack_from("<IIHH", b, index_off + i * 12)
        table[cp] = data[off + 2:off + length].decode()
    return table


class Pack:
    def __init__(self, directory):
        self.syll, aux = read_text_table(os.path.join(directory, "g2p_zh_syllables.bin"))
        self.chars = read_char_table(os.path.join(directory, "g2p_zh_chars.bin"))
        glen = struct.unpack_from("<H", aux, 0)[0]
        self.graphemes = aux[2:2 + glen].decode()
        self.phones = aux[2 + glen:].decode().split()


def our_word(pack, word):
    """The plain rule of `g2p_zh.zig`: each character's syllable, the best two compositions by summed weight."""
    prefixes = [([], 0.0)]
    for c in word:
        reading = pack.chars[ord(c)]
        combos = []
        for phones, score in prefixes:
            for more, weight in pack.syll.get(reading, []):
                combos.append((phones + more, score + weight))
        combos.sort(key=lambda x: x[1])
        seen, unique = set(), []
        for phones, score in combos:
            key = tuple(phones)
            if key in seen:
                continue
            seen.add(key)
            unique.append((phones, score))
        prefixes = unique[:2]
    return [phones for phones, _ in prefixes]


# ── the reference, once per worker ──

_W = {}


def _init(repo, model_dir, acoustic):
    sys.path.insert(0, os.path.join(repo, "renderer-v5"))
    import pynini
    import pywrapfst
    from mfa_lite import PhonetisaurusRewriter
    from dragonmapper.hanzi import to_pinyin
    import mfa_frontend
    import frontend

    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    rewriter = PhonetisaurusRewriter(
        pynini.Fst.read(os.path.join(model_dir, "model.fst")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "graphemes.sym")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "phones.sym")),
        num_pronunciations=2, grapheme_order=meta["grapheme_order"], graphemes=meta["graphemes"],
        unicode_decomposition=meta["unicode_decomposition"])
    allowed = set(json.load(open(acoustic))["phones"])

    class GeneratedSelf:
        pass

    gself = GeneratedSelf()
    gself.to_pinyin = to_pinyin
    gself.g2p_meta = meta
    gself.rewriter = rewriter
    gself.allowed_phones = allowed

    class F:
        pass

    class PinyinSelf:
        pass

    f = F()
    f.allowed_phones = allowed
    f.rewriter = rewriter
    f.g2p_meta = meta
    s = PinyinSelf()
    s.f = f
    s.syllable_table = lambda: {}
    _W.update(mfa=mfa_frontend, frontend=frontend, gself=gself, pinyin_self=s)


def _word(word):
    try:
        prons = _W["mfa"].MandarinFrontend.generated.__wrapped__(_W["gself"], word)
        return word, {"prons": [list(p) for p in prons]}
    except _W["mfa"].UnsupportedInput as e:
        return word, {"refusal": e.reason}
    except Exception as e:  # a composition failure `generated` does not catch
        return word, {"error": type(e).__name__ + ": " + str(e)[:200]}


def _syllable(task):
    base, tone = task
    try:
        phones = _W["frontend"].Frontend.pinyin_phones(_W["pinyin_self"], [base + str(tone)])
        return base, tone, {"phones": phones}
    except ValueError as e:
        text = str(e)
        kind = ("Unreadable" if "cannot read the pronunciation" in text else
                "NoNucleus" if "no nucleus" in text else
                "OutsideInventory" if "in the phone inventory" in text else "Other")
        return base, tone, {"refusal": kind, "message": text}
    except Exception as e:
        return base, tone, {"error": type(e).__name__ + ": " + str(e)[:200]}


def run(work, tasks, workers, initargs):
    import multiprocessing as mp
    with mp.Pool(min(workers, max(1, len(tasks))), initializer=_init, initargs=initargs) as pool:
        return list(pool.imap_unordered(work, tasks, chunksize=8))


# ── the corpus ──


def char_join(word, to_pinyin, vowels, lower):
    out = ""
    for c in word:
        r = to_pinyin(c)
        if out and r[0] in vowels and out[-1] in lower:
            out += "'"
        out += r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="/tmp/bm/v2/fx/g2p_zh")
    ap.add_argument("--pack", default="/tmp/bm/v2/g2p_zh/pack")
    ap.add_argument("--model-dir", default="/tmp/bm/v2/fst/mandarin_taiwan_mfa")
    ap.add_argument("--dict", default="/tmp/bm/v2/fst/mandarin_taiwan_mfa.dict")
    ap.add_argument("--repo", default=os.path.expanduser("~/tmp/bluemagpie-v2/repo"))
    ap.add_argument("--acoustic", default=os.path.expanduser(
        "~/tmp/bluemagpie-v2/torch/third_party/mfa_mandarin/acoustic/meta.json"))
    ap.add_argument("--features", default="/tmp/bm/v2/pkuseg/home/spacy_ontonotes/features.msgpack")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    initargs = (args.repo, args.model_dir, args.acoustic)

    sys.path.insert(0, os.path.join(args.repo, "renderer-v5"))
    sys.path.insert(0, "/tmp/bm/v2/py-pkuseg")
    import srsly
    from dragonmapper import transcriptions as T
    from dragonmapper.hanzi import _WORDS, to_pinyin
    from hanziconv import HanziConv
    import zhon.pinyin

    pack = Pack(args.pack)
    graphemes = set(pack.graphemes)
    vowels = set(zhon.pinyin.vowels.lower())
    lower = set(zhon.pinyin.lowercase)
    dictwords = {line.split("\t")[0] for line in open(args.dict)}

    def usable(word):
        """A word the G2P accepts, read character by character (no CC-CEDICT word reading, no dictionary entry)."""
        if not word or word in dictwords or word in _WORDS:
            return None
        if any(ord(c) not in pack.chars for c in word):
            return None
        pinyin = to_pinyin(word).lower()
        if not pinyin or any(c not in graphemes for c in pinyin):
            return None
        if char_join(word, to_pinyin, vowels, lower).lower() != pinyin:
            return None
        return pinyin

    unigram = [w for w in srsly.msgpack_loads(open(args.features, "rb").read())["unigram"]
               if isinstance(w, str) and 2 <= len(w) <= 3
               and all("\u3400" <= c <= "\u4dbf" or "\u4e00" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff"
                       for c in w)]
    words = {}
    for w in unigram:
        p = usable(w)
        if p:
            words[w] = p
    apostrophe = sorted(w for w, p in words.items() if "'" in p)
    plain = sorted(w for w, p in words.items() if "'" not in p)
    print("pkuseg: %d usable, %d with an apostrophe, %d plain" % (len(words), len(apostrophe), len(plain)))

    selected = {}
    for w in apostrophe:
        selected[w] = "apostrophe"
    stride = max(1, len(plain) // 1000)
    for w in plain[::stride][:1000]:
        selected.setdefault(w, "plain")

    surnames = "王李张刘陈杨黄赵周吴徐孙马朱胡林郭何高罗郑梁谢宋唐许邓冯韩曹曾彭萧蔡潘田董袁于余叶蒋杜苏魏程吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛阎段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔汤"
    given = "伟芳娜秀英敏静丽强磊军洋勇艳杰娟涛明超霞平刚桂华建国志小晓海燕春梅红玲文"
    names = []
    for s in surnames:
        for g in given[:6]:
            for w in (s + g, s + g + given[0]):
                p = usable(w) if w not in selected else None
                if p:
                    names.append(w)
                    words[w] = p
                if len(names) >= 80:
                    break
            if len(names) >= 80:
                break
        if len(names) >= 80:
            break
    for w in names:
        selected[w] = "name"

    rare_pool = sorted(cp for cp in pack.chars if 0x3400 <= cp <= 0x4dbf or cp >= 0x20000)
    rare = []
    for i in range(0, len(rare_pool) - 1, max(1, len(rare_pool) // 100)):
        w = chr(rare_pool[i]) + chr(rare_pool[i + 1])
        p = usable(w) if w not in selected else None
        if p:
            rare.append(w)
            words[w] = p
        if len(rare) >= 50:
            break
    for w in rare:
        selected[w] = "rare"

    traditional = []
    for w in plain[::max(1, len(plain) // 400)]:
        if w in selected:
            continue
        t = HanziConv.toTraditional(w)
        if t != w and t not in dictwords and usable(w):
            traditional.append((t, w))
        if len(traditional) >= 50:
            break

    word_tasks = sorted(selected)
    results = run(_word, word_tasks, args.workers, initargs)
    word_results = {w: r for w, r in results}
    cases = []
    refused = 0
    for w in word_tasks:
        r = word_results[w]
        if "prons" not in r:
            refused += 1
            continue
        cases.append({"han": w, "simplified": w, "pinyin": words[w], "kind": selected[w],
                      "prons": r["prons"]})
    for t, w in traditional:
        r = word_results.get(w)
        if not r or "prons" not in r:
            continue
        cases.append({"han": t, "simplified": w, "pinyin": words[w], "kind": "traditional",
                      "prons": r["prons"]})
    print("word cases: %d (%d refused, %d traditional)" % (len(cases), refused, len(traditional)))

    differences = []
    plain_differences = []
    plain_full = 0
    for case in cases:
        theirs = our_word(pack, case["simplified"])
        case["composed"] = theirs
        if "'" in case["pinyin"]:
            if not theirs or theirs[0] != case["prons"][0]:
                differences.append(case["han"])
        else:
            if theirs == case["prons"]:
                plain_full += 1
            elif not theirs or theirs[0] != case["prons"][0]:
                plain_differences.append(case["han"])
    print("apostrophe top-1 differences: %d; plain top-1 differences: %d; plain full-list equal: %d/%d"
          % (len(differences), len(plain_differences), plain_full,
             sum(1 for c in cases if "'" not in c["pinyin"])))
    differences.sort()
    plain_differences.sort()

    # every toneless syllable of the domain, under every tone
    bases = set()
    for reading in set(pack.chars.values()):
        if not all(c in graphemes for c in reading):
            continue
        try:
            numbered = T.accented_to_numbered(reading)
        except Exception:
            continue
        if numbered and numbered[-1].isdigit() and len(numbered) > 1:
            bases.add(numbered.rstrip("012345"))
    base_list = sorted(bases)
    syll_tasks = [(b, t) for b in base_list for t in (1, 2, 3, 4, 5)]
    syll_results = run(_syllable, syll_tasks, args.workers, initargs)
    syllables = []
    for base, tone, r in sorted(syll_results):
        acc = T.numbered_to_accented(base.replace("ü", "v") + "1").lower()
        case = {"base": base, "tone": tone, "accented": acc}
        if "phones" in r:
            case["phones"] = r["phones"]
        elif "refusal" in r:
            case["refusal"] = r["refusal"]
            case["message"] = r.get("message", "")
        else:
            case["refusal"] = "Other"
            case["message"] = r.get("error", "")
        syllables.append(case)
    counts = Counter(c.get("refusal", "ok") for c in syllables)
    print("syllable cases: %d %s" % (len(syllables), dict(counts)))

    # the refusals of a Han word: a character outside the table, and two readings outside the grapheme set
    outside = next(c for c in (chr(cp) for cp in range(0x20000, 0x2A6E0))
                   if ord(c) not in pack.chars and to_pinyin(c) == c)
    probe = run(_word, [outside, "\u55ef", "\u3563"], 3, initargs)
    refusals = [{"han": w, "reason": r["refusal"]} for w, r in probe if r.get("refusal")]
    print("refusal probes: %s" % [(r["han"], r["reason"]) for r in refusals])

    sources = {
        "g2p/mandarin_taiwan_mfa/model.fst": os.path.join(args.model_dir, "model.fst"),
        "g2p/mandarin_taiwan_mfa/graphemes.sym": os.path.join(args.model_dir, "graphemes.sym"),
        "g2p/mandarin_taiwan_mfa/phones.sym": os.path.join(args.model_dir, "phones.sym"),
        "g2p/mandarin_taiwan_mfa/meta.json": os.path.join(args.model_dir, "meta.json"),
        "dictionary/mandarin_taiwan_mfa.dict": args.dict,
        "acoustic/meta.json": args.acoustic,
    }
    fixture = {
        "reference": {
            "repo": "OpenFormosa/BlueMagpie-TTS-v2",
            "revision": subprocess.run(["git", "-C", args.repo, "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip(),
            "model_revision": "cfbee14002d514fcf411c16676877a96b7afe6ff",
            "dragonmapper": "0.3.0",
            "pynini": package_version("pynini"),
        },
        "assets": {name: sha256(path) for name, path in sources.items()},
        "allowed_phones": json.load(open(args.acoustic))["phones"],
        "words": cases,
        "differences": differences,
        "plain_differences": plain_differences,
        "syllables": syllables,
        "refusals": refusals,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "g2p_zh.json")
    json.dump(fixture, open(path, "w"), ensure_ascii=False)
    print("wrote %s: %d words, %d+%d differences, %d syllables, %d refusals, %.1f MB"
          % (path, len(cases), len(differences), len(plain_differences), len(syllables), len(refusals),
             os.path.getsize(path) / 1e6))


if __name__ == "__main__":
    main()
