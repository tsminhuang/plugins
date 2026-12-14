#!/usr/bin/env python3
"""The fixture of `g2p_zh.zig`: the reference's own answers for the Mandarin G2P.

    tools/fixtures_g2p_zh.py [out directory] [--pack /tmp/bm/v2/g2p_zh/pack2]

Every expected value comes from OpenFormosa/BlueMagpie-TTS-v2 at 458703a485: `MandarinFrontend.generated` bound to
a stand-in `self` (the vendored `mfa_lite.PhonetisaurusRewriter` built as `mfa_frontend.py:160-164` builds it),
and `Frontend.best` over the bundle's `tables/pron_stats.json` and dictionary. The corpus is at least 5,000
words: pkuseg unigrams (2-4 characters) absent from the MFA dictionary and the memo, names, 2-4 character
compounds, and dictionary words the memo would shadow. The fixture also records the words whose two top weights
tie, the words whose tie below the top changes candidate 2, and the words whose pronunciation `best` selects
differs between the reference's order and this module's (phone-label) tie order.
"""

import argparse
import hashlib
import json
import os
import random
import struct
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PACK = "/tmp/bm/v2/g2p_zh/pack2"
BUNDLE = os.path.expanduser("~/tmp/bluemagpie-v2/torch")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pack(pack):
    body = open(os.path.join(pack, "g2p_zh_chars.bin"), "rb").read()
    version = struct.unpack_from("<H", body, 6)[0]
    assert body[:4] == b"G2Z1" and version == 3
    glen = struct.unpack_from("<H", body, 32)[0]
    graphemes = body[34:34 + glen].decode()
    allowed = body[34 + glen:32 + struct.unpack_from("<I", body, 12)[0]].decode().split()
    return graphemes, allowed


def read_text_table(path, kind):
    body = open(path, "rb").read()
    assert body[:4] == b"G2Z1" and struct.unpack_from("<H", body, 6)[0] == 3
    count, aux_len, data_off, data_len, index_off = struct.unpack_from("<IIIII", body, 8)
    assert struct.unpack_from("<H", body, 4)[0] == kind
    data = body[data_off:data_off + data_len]
    out = {}
    for i in range(count):
        ko, kl, ro, rl = struct.unpack_from("<IHIH", body, index_off + i * 12)
        out[data[ko:ko + kl].decode()] = data[ro:ro + rl].decode()
    return out


_W = {}


def _init(initargs):
    repo, model_dir, acoustic = initargs
    sys.path.insert(0, os.path.join(repo, "renderer-v5"))
    sys.path.insert(0, "/tmp/bm/v2/fst")
    import pynini
    import pywrapfst
    from mfa_lite import PhonetisaurusRewriter
    from dragonmapper.hanzi import to_pinyin
    import dec2
    meta = json.load(open(os.path.join(model_dir, "meta.json")))
    _W["rewriter"] = PhonetisaurusRewriter(
        pynini.Fst.read(os.path.join(model_dir, "model.fst")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "graphemes.sym")),
        pywrapfst.SymbolTable.read_text(os.path.join(model_dir, "phones.sym")),
        num_pronunciations=2, grapheme_order=meta["grapheme_order"], graphemes=meta["graphemes"],
        unicode_decomposition=meta["unicode_decomposition"])
    _W["meta"] = meta
    _W["allowed"] = set(json.load(open(acoustic))["phones"])
    _W["to_pinyin"] = to_pinyin
    _W["dec2"] = dec2


def _work(word):
    meta = _W["meta"]
    pinyin = _W["to_pinyin"](word).lower()
    r = {"pinyin": pinyin}
    mine = None
    if not pinyin or any(c not in meta["graphemes"] and not c.isspace() for c in pinyin):
        r["refusal"] = "G2P_uncovered_graphemes"
        return word, r, mine
    try:
        values = _W["rewriter"](pinyin)
    except Exception as e:
        r["error"] = type(e).__name__ + ": " + str(e)[:120]
        return word, r, mine
    prons = [v.pronunciation.split() for v in values]
    if not prons:
        r["refusal"] = "G2P_no_pronunciation"
        return word, r, None
    if any(not p or not set(p) <= _W["allowed"] for p in prons):
        r["refusal"] = "G2P_phone_outside_acoustic_inventory"
        return word, r, None
    r["prons"] = [{"phones": p, "score": float(v.score)} for p, v in zip(prons, values)]
    dec2 = _W["dec2"]
    labels, _ = dec2.decode(pinyin)
    mine = [(" ".join(dec2.outsym[ol] for ol in ls), w) for ls, w in labels]
    return word, r, mine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="/tmp/bm/v2/fx/g2p_zh")
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--model-dir", default=os.path.join(BUNDLE, "third_party/mfa_mandarin/g2p/mandarin_taiwan_mfa"))
    ap.add_argument("--dict", default=os.path.join(BUNDLE, "third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict"))
    ap.add_argument("--acoustic", default=os.path.join(BUNDLE, "third_party/mfa_mandarin/acoustic/meta.json"))
    ap.add_argument("--repo", default=os.path.expanduser("~/tmp/bluemagpie-v2/repo"))
    ap.add_argument("--features", default="/tmp/bm/v2/pkuseg/home/spacy_ontonotes/features.msgpack")
    ap.add_argument("--stats", default=os.path.join(BUNDLE, "tables/pron_stats.json"))
    ap.add_argument("--memo", default=os.path.join(BUNDLE, "tables/pronunciation_memo.json"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.repo, "renderer-v5"))
    sys.path.insert(0, os.path.join(HERE))
    sys.path.insert(0, "/tmp/bm/v2/py-pkuseg")
    import pynini
    import pywrapfst
    from mfa_lite import PhonetisaurusRewriter
    from dragonmapper.hanzi import to_pinyin, _WORDS
    import srsly

    meta = json.load(open(os.path.join(args.model_dir, "meta.json")))
    rewriter = PhonetisaurusRewriter(
        pynini.Fst.read(os.path.join(args.model_dir, "model.fst")),
        pywrapfst.SymbolTable.read_text(os.path.join(args.model_dir, "graphemes.sym")),
        pywrapfst.SymbolTable.read_text(os.path.join(args.model_dir, "phones.sym")),
        num_pronunciations=2, grapheme_order=meta["grapheme_order"], graphemes=meta["graphemes"],
        unicode_decomposition=meta["unicode_decomposition"])
    allowed = json.load(open(args.acoustic))["phones"]
    graphemes, pack_allowed = load_pack(args.pack)
    assert pack_allowed == allowed, "the pack's inventory is not the acoustic one"
    assert set(graphemes) == set(meta["graphemes"])

    dictwords = set()
    for line in open(args.dict):
        dictwords.add(line.split("\t")[0])
    memo = json.load(open(args.memo))
    memo_words = set(memo["words"])
    stats = json.load(open(args.stats))["words"]
    prob = defaultdict(dict)
    for line in open(args.dict):
        p = line.rstrip("\n").split("\t")
        prob[p[0]][p[-1]] = float(p[1])

    def usable(word):
        p = to_pinyin(word)
        if not p or p == word or " " in p:
            return None
        if any(c not in meta["graphemes"] and not c.isspace() for c in p.lower()):
            return None
        return p

    features = srsly.msgpack_loads(open(args.features, "rb").read())
    pool = []
    for w in features["unigram"]:
        if not isinstance(w, str) or not 2 <= len(w) <= 4:
            continue
        if any(not ("\u3400" <= c <= "\u9fff" or "\U00020000" <= c <= "\U0002a6df") for c in w):
            continue
        if w in dictwords:
            continue
        p = usable(w)
        if p:
            pool.append(w)
    random.seed(20261213)
    random.shuffle(pool)
    keras = []
    seen = set()
    # 4,000 OOV words, half of them with an apostrophe in the pinyin
    apostrophe = [w for w in pool if "'" in usable(w)]
    plain = [w for w in pool if "'" not in usable(w)]
    keras += apostrophe[:400] + plain[:4000]
    # 300 3-4 character compounds not in the dictionary
    long_words = [w for w in pool if len(w) >= 3][:300]
    keras += long_words
    # names: surname + two given characters, and 2-character names
    surnames = "王李張劉陳楊黃趙周吳徐孫馬朱胡郭何高林羅鄭樑謝宋唐許韓馮鄧曹彭曾蕭田董袁潘於蔣蔡餘杜葉程蘇魏呂丁任沈姚盧姜崔鍾譚陸汪範金石廖賈夏韋付方白鄒孟熊秦邱江尹薛閆段雷侯龍史陶黎賀顧毛郝龔邵萬錢嚴覃武戴莫孔向湯"
    given = [g for g in "偉芳娜秀英華慧巧美娟豔麗強磊洋勇軍傑濤明超秀蘭霞平剛桂英玉蘭萍紅娥玲芬燕彬鵬浩宇軒子涵欣怡雅婷志明俊傑家豪建宏文雄金龍" if g in _WORDS or True]
    for s in surnames[:40]:
        for g in given[:20]:
            w = s + g + random.choice(given)
            if w not in dictwords and usable(w):
                keras.append(w)
    # dictionary words the memo would shadow
    shadowed = [w for w in dictwords if w in memo_words and usable(w)]
    keras += shadowed[:300]
    # dedupe, keep order
    corpus = []
    for w in keras:
        if w in seen:
            continue
        seen.add(w)
        corpus.append(w)
    assert len(corpus) >= 5000, len(corpus)
    print("corpus", len(corpus))

    def generated(word):
        pinyin = to_pinyin(word).lower()
        if not pinyin or any(c not in meta["graphemes"] and not c.isspace() for c in pinyin):
            return {"pinyin": pinyin, "refusal": "G2P_uncovered_graphemes"}
        try:
            values = rewriter(pinyin)
        except Exception as e:  # a composition failure `generated` does not convert to UnsupportedInput
            return {"pinyin": pinyin, "error": type(e).__name__ + ": " + str(e)[:120]}
        prons = [value.pronunciation.split() for value in values]
        if not prons:
            return {"pinyin": pinyin, "refusal": "G2P_no_pronunciation"}
        if any(not p or not set(p) <= set(allowed) for p in prons):
            return {"pinyin": pinyin, "refusal": "G2P_phone_outside_acoustic_inventory"}
        return {"pinyin": pinyin,
                "prons": [{"phones": p, "score": float(v.score)} for p, v in zip(prons, values)]}

    cases = []
    our = {}
    import multiprocessing as mp
    tasks = [(word, args.repo, args.model_dir, args.acoustic) for word in corpus]
    with mp.Pool(min(args.workers, 8), initializer=_init, initargs=(tuple(tasks[0][1:]),)) as pool:
        for word, r, mine in pool.imap_unordered(_work, [t[0] for t in tasks], chunksize=4):
            r["han"] = word
            r["kind"] = ("apostrophe" if "'" in r["pinyin"] else "plain")
            cases.append(r)
            if mine is not None:
                our[word] = mine
    cases.sort(key=lambda c: c["han"])

    def joined(p):
        return " ".join(p["phones"])

    def best_of(cands, word):
        seen = stats.get(word)
        if seen:
            known = [x for x in cands if x["joined"] in seen]
            if known:
                return max(known, key=lambda x: seen[x["joined"]])
        pr = prob.get(word, {})
        return max(cands, key=lambda x: pr.get(x["joined"], 0.0))

    ties_top = 0
    ties_below = 0
    best_diff = 0
    tie_words = []
    below_words = []
    diff_words = []
    for c in cases:
        if "prons" not in c:
            continue
        ref = c["prons"]
        mine = our.get(c["han"], [])
        assert len(mine) == len(ref), (c["han"], mine, ref)
        # tie at the top
        if len(ref) == 2 and abs(ref[0]["score"] - ref[1]["score"]) < 1e-6:
            ties_top += 1
            tie_words.append(c["han"])
        # tie below the top that changes candidate 2: the second candidate's string differs
        if len(ref) == 2 and mine and mine[1][0] != joined(ref[1]):
            ties_below += 1
            below_words.append(c["han"])
        ref_cands = [{"joined": joined(p), "phones": p["phones"]} for p in ref]
        mine_cands = [{"joined": s, "phones": s.split()} for s, _ in mine]
        rb = best_of(ref_cands, c["han"])["joined"]
        mb = best_of(mine_cands, c["han"])["joined"]
        if rb != mb:
            best_diff += 1
            diff_words.append({"han": c["han"], "ref": rb, "ours": mb})
    print("ties at top %d; tie below top changing #2 %d; best() differs %d"
          % (ties_top, ties_below, best_diff))
    print("ties sample", tie_words[:8])
    print("below sample", below_words[:8])
    print("best differs sample", diff_words[:8])

    sources = {
        "g2p/mandarin_taiwan_mfa/model.fst": os.path.join(args.model_dir, "model.fst"),
        "g2p/mandarin_taiwan_mfa/graphemes.sym": os.path.join(args.model_dir, "graphemes.sym"),
        "g2p/mandarin_taiwan_mfa/phones.sym": os.path.join(args.model_dir, "phones.sym"),
        "acoustic/meta.json": args.acoustic,
        "tables/pron_stats.json": args.stats,
        "tables/pronunciation_memo.json": args.memo,
        "dictionary/mandarin_taiwan_mfa.dict": args.dict,
    }
    fixture = {
        "reference": {
            "repo": "OpenFormosa/BlueMagpie-TTS-v2",
            "revision": __import__("subprocess").run(["git", "-C", args.repo, "rev-parse", "HEAD"],
                                                     capture_output=True, text=True).stdout.strip(),
            "model_revision": "cfbee14002d514fcf411c16676877a96b7afe6ff",
        },
        "assets": {name: sha256(path) for name, path in sources.items()},
        "words": cases,
        "ties_at_top": tie_words,
        "tie_below_top": below_words,
        "best_differs": diff_words,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "g2p_zh.json")
    json.dump(fixture, open(path, "w"), ensure_ascii=False)
    print("wrote %s: %d words, %d ties, %d below, %d best-differs, %.1f MB"
          % (path, len(cases), ties_top, ties_below, best_diff, os.path.getsize(path) / 1e6))


if __name__ == "__main__":
    main()
