#!/usr/bin/env python3
"""The fixture of mandarin.zig: the reference's own answers for the Mandarin unit path.

    fixtures_mandarin.py [out directory]        writes <out>/mandarin.json (default /tmp/bm/v2/fx/mandarin)

Every expected value is produced by OpenFormosa/BlueMagpie-TTS-v2 at 458703a485: `mfa_frontend.MandarinFrontend`
(`normalized`, `prepare`, `generated`), `frontend.Frontend` (`best`, `syllable_table`, `pinyin_phones`, `homophone`,
`words`, `__call__`) and `renderer-v6/frontend_cs.CSFrontend` (`__call__`, `english`), run on the serve path
(`engine.py:285-306` starts `frontend_cs.py --serve`; `spell_unknown=True` is what `serve()` builds).

The bundle is gated, so this script builds a scratch one under /tmp/bm/v2/fe-bundle-mandarin/ in the reference's own
schema: the public MFA dictionary and G2P model copied in, and `tables/pronunciation_memo.json`,
`tables/pron_stats.json`, `acoustic/meta.json` and `tables/mfa_asset_pins.json` written here (`mfa_frontend.py:127-157`,
`frontend.py:20-35`). The expected outputs are the reference's, taken after those tables are written.

The tokens the caller's segmenter would produce are recorded too: the reference's `ChineseTokenizer`
(`mfa_lite/__init__.py:348-410`) is wrapped, and the pkuseg part-of-speech tag it discards is recovered by transcribing
its own loop (asserted equal to the adapter's output). The Mandarin G2P, the syllable rewriter, the English lexicon and
its spelling fallback are wrapped so every call the port makes is replayed from the reference.

    /tmp/bm/venv-convert/bin/python tools/fixtures_mandarin.py /tmp/bm/v2/fx/mandarin
    PYTHONPATH=/tmp/bm/v2/py-mandarin (dragonmapper, hanziconv, pynini, spacy-pkuseg installed there)
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

REF_REV = "458703a48557e323c15956ba1819e5e9877a9567"
MODEL_REVISION = "cfbee14002d514fcf411c16676877a96b7afe6ff"
TOKENIZER_SHA = "f84754e42cc4b08d5573a6b7306635e86ed04fff68ee707662d76d7044917176"
TEMPLATE_SHA = "479cc1312a0870e3e20ffe97f834ba64b4237b28ac326983ffddbb37f14453df"
REF = Path.home() / "tmp/bluemagpie-v2/repo"
NATIVE = Path.home() / "tmp/bluemagpie-v2/barbet"
FST = Path("/tmp/bm/v2/fst")
BUNDLE = Path("/tmp/bm/v2/fe-bundle-mandarin")
CMUDICT = Path("/tmp/bm/v2/mandarin/cmudict.dict")
CMUDICT_SHA = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utf8_len(text, i):
    """Byte offset of the codepoint index `i` (the reference counts codepoints, the port counts bytes)."""
    return len(text[:i].encode("utf-8"))


def cp_len(s):
    return len(s)


# ── the scratch bundle ──


def build_bundle(stats, memo, inventory=None):
    root = BUNDLE / "third_party/mfa_mandarin"
    (root / "dictionary").mkdir(parents=True, exist_ok=True)
    (root / "acoustic").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FST / "mandarin_taiwan_mfa.dict", root / "dictionary/mandarin_taiwan_mfa.dict")
    if not (root / "g2p/mandarin_taiwan_mfa/model.fst").exists():
        shutil.copytree(FST / "mandarin_taiwan_mfa", root / "g2p/mandarin_taiwan_mfa")
    if inventory is None:
        phones = set()
        for line in (root / "dictionary/mandarin_taiwan_mfa.dict").read_text().splitlines():
            phones.update(line.split("\t")[-1].split())
        for line in (root / "g2p/mandarin_taiwan_mfa/phones.sym").read_text().splitlines():
            if line.strip():
                phones.add(line.split("\t")[0])
        sys.path.insert(0, str(REF / "renderer-v6"))
        from english import PROXY, VOWELS
        for p in PROXY.values():
            phones.add(p)
            if p in VOWELS:
                for tone in ("˥", "˥˩", "˩", "˧"):
                    phones.add(p + tone)
        inventory = sorted(phones)
    (root / "acoustic/meta.json").write_text(json.dumps({"phones": inventory}, ensure_ascii=False))
    tables = BUNDLE / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    assets = {}
    for rel in ("acoustic/meta.json", "dictionary/mandarin_taiwan_mfa.dict",
                "g2p/mandarin_taiwan_mfa/graphemes.sym", "g2p/mandarin_taiwan_mfa/meta.json",
                "g2p/mandarin_taiwan_mfa/model.fst", "g2p/mandarin_taiwan_mfa/phones.sym"):
        assets[rel] = digest(root / rel)
    memo_doc = {"source_MFA_revision": MODEL_REVISION, "source_MFA_asset_sha256": assets, "words": memo}
    (tables / "pronunciation_memo.json").write_text(json.dumps(memo_doc, ensure_ascii=False))
    (tables / "pron_stats.json").write_text(json.dumps({"words": stats}, ensure_ascii=False))
    pins = {"assets": assets, "memo_sha256": digest(tables / "pronunciation_memo.json")}
    (tables / "mfa_asset_pins.json").write_text(json.dumps(pins, ensure_ascii=False))


def make_english_lexicon(scratch_cmudict):
    sys.path.insert(0, str(REF / "renderer-v6"))
    import english
    english.Lexicon.__init__.__defaults__ = (scratch_cmudict,)
    return english


# ── the tokenizer's tags ──


def adapter_tags(pkuseg_obj, to_pinyin, hanzi, stretch):
    """`mfa_lite/__init__.py:348-410` transcribed, keeping the pkuseg tag of every appended token; the caller's
    adapter discards it. The token text list is asserted equal to the reference's output by the caller."""
    from hanziconv import HanziConv
    text = stretch
    for t in ["·", ",", "!", '"', "～", "?", "•", "‧"]:
        text = text.replace(t, " ")
    simplified = HanziConv.toSimplified(text)
    is_traditional = simplified != text
    out, tags = [], []
    for normalized, pos in pkuseg_obj.cut(simplified):
        join = False
        if pos in {"w"} and normalized not in {"<", "(", "{", "["}:
            continue
        m = re.search(r"[]})>][<({[]", normalized)
        p = to_pinyin(normalized)
        if out and m:
            out[-1] += normalized[: m.start() + 1]
            normalized = normalized[m.end() - 1:]
        elif out and re.match(r"^[<({\[].*", out[-1]):
            join = True
        elif out and re.match(r".*[-_~]$", out[-1]):
            join = True
        elif out and re.match(r".*[>)}\]]$", normalized):
            join = True
        elif out and re.match(r"^[-_~].*", normalized):
            join = True
        if out and any(out[-1].endswith(x) for x in {">", ")", "}", "]"}):
            join = False
        if join:
            out[-1] += normalized
            continue
        if pos == "m":
            for c in normalized:
                out.append(c)
                tags.append("m")
            continue
        out.append(normalized)
        tags.append(pos)
    if is_traditional:
        out = [HanziConv.toTraditional(x) for x in out]
    out = [x.lower() for x in out]
    tags = [t for t in tags]
    return list(zip(out, tags))


class Tokens:
    """`ChineseTokenizer.__call__` wrapped: records the stretch and its tokens, and the tags the adapter discards."""

    def __init__(self, real, pkuseg_obj, to_pinyin, hanzi):
        self.real = real
        self.pkuseg = pkuseg_obj
        self.to_pinyin = to_pinyin
        self.hanzi = hanzi
        self.calls = []          # (stretch, [{text, tag}])

    def __call__(self, text):
        t = self.real(text)
        want = t.normalized_text.split()
        pairs = adapter_tags(self.pkuseg, self.to_pinyin, self.hanzi, text)
        if [a for a, _ in pairs] != want:
            raise AssertionError(f"transcribed adapter differs on {text!r}: {pairs} != {want}")
        self.calls.append((text, [{"text": a, "tag": b} for a, b in pairs]))
        return t


class Recorder:
    def __init__(self):
        self.reset()

    def reset(self):
        self.g2p = {}
        self.g2p_error = {}
        self.pinyin = {}
        self.pinyin_error = {}
        self.english = {}
        self.spell = {}

    def wrap(self, fe, cs, tokens, pkuseg_obj):
        rec = self
        original_generated = fe.f.generated
        original_rewriter = fe.f.rewriter
        original_phones = cs.lex.phones
        original_spell = cs.lex.spell
        to_pinyin, hanzi = fe.f.to_pinyin, fe.f.hanzi

        def generated(text):
            try:
                out = original_generated(text)
            except Exception as exc:
                rec.g2p_error[text] = str(exc)
                raise
            rec.g2p[text] = [list(p) for p in out]
            return out

        def rewriter(acc):
            try:
                out = original_rewriter(acc)
            except Exception as exc:
                rec.pinyin_error[acc] = str(exc)
                raise
            rec.pinyin[acc] = [list(out[0].pronunciation.split())] if out else []
            return out

        def phones(word):
            out = original_phones(word)
            if out[0] is not None:
                rec.english[word] = [list(out[0]), out[1]]
            return out

        def spell(word):
            out = original_spell(word)
            rec.spell[word] = [list(out)]
            return out

        fe.f.generated = generated
        fe.f.rewriter = rewriter
        cs.lex.phones = phones
        cs.lex.spell = spell
        wrapper = Tokens(fe.f.tokenizer, pkuseg_obj, to_pinyin, hanzi)
        fe.f.tokenizer = wrapper
        return wrapper


# ── the corpus ──


def corpus():
    cases = []

    def add(text, overrides=()):
        cases.append({"text": text, "overrides": [list(x) for x in overrides]})

    # polyphones: 重 行 長 了 得, alone and in words the dictionary and the segmenter split differently
    for t in ["重", "很重的行李", "重要的事情", "重新開始", "重複一次", "體重增加了", "重量不輕", "輕重緩急", "一次重來"]:
        add(t)
    for t in ["行", "銀行", "行走", "行業", "不行", "一行白鷺", "行動電話", "發行股票", "行行出狀元"]:
        add(t)
    for t in ["長", "長大", "很長", "校長", "成長", "長度", "生長", "一技之長", "長江大橋"]:
        add(t)
    for t in ["了", "了解", "好了", "為了", "算了", "受不了了", "明白了", "知道了", "了結"]:
        add(t)
    for t in ["得", "得到", "覺得", "心得", "跑得快", "得獎", "記得", "不得要領", "得了"]:
        add(t)

    # numerals: every lattice form
    for lit in ["0", "1", "2", "6", "9", "10", "11", "12", "19", "20", "21", "99", "100", "101", "110",
                "1000", "1001", "10000", "10001", "100000", "1000000", "10000000", "100000000", "100000001",
                "123456789", "100000000000", "00", "0123", "007", "000"]:
        add(lit)
    for lit in ["０", "０１２３", "５", "９９", "２０２４"]:
        add(lit)
    for t in ["第3名", "20歲", "1990年", "價格12元", "3個", "12點30分", "第100號", "他40歲了", "123abc", "abc123"]:
        add(t)

    # names and place names
    for t in ["台北", "台北市", "臺北", "臺灣", "高雄", "花蓮", "澎湖", "金門", "台中", "台南",
              "小明", "大同", "美玲", "王小明", "李大同", "陳美玲", "高雄85大樓", "台北101", "新竹科學園區", "日月潭"]:
        add(t)

    # Latin words, mixed text
    for t in ["OpenAI", "ChatGPT", "iPhone", "iPad", "YouTube", "COVID", "AI", "ML", "Python", "hello",
              "world", "don't", "'quoted'", "ABC", "XYZ", "xyzzy", "Qwerty", "e-mail", "Wi-Fi", "3D列印",
              "5G網路", "我用iPhone", "OpenAI在台北", "AI與ML", "hello世界", "404 not found", "COVID-19"]:
        add(t)

    # punctuation, including the nonlexical set and markup-like brackets
    for t in ["你好，世界。", "「你好」", "（測試）", "你好！", "真的嗎？", "一二三、四五六", "測試；完成：好",
              "《書名》", "【標題】", "〔註〕", "〈小〉", "你好…", "等等——", "一二三-四五六", '"引號"',
              "'single'", "逗號,句號.", "「雙」『夾』", "前（中）後", "[方]括號"]:
        add(t)

    # traditional input
    for t in ["臺灣", "輕輕", "後來", "頭髮", "乾杯", "著急", "瞭解", "颱風", "國際", "電腦",
              "學生", "謝謝", "對不起", "沒關係", "這是測試"]:
        add(t)

    # NFKC forms, combining marks, non-BMP
    for t in ["ＡＢＣ", "１２３", "ﬁle", "①②③", "㈱", "Ⅻ", "x²", "⁵", "⼀", "神",
              "你\u00a0好", "你　好", "e\u0301", "😀你好", "𠀀", "你好，", "（全形）", "㍿", "½", "Ａ１"]:
        add(t)

    # single characters
    for t in ["重", "行", "長", "了", "得", "好", "差", "還", "著", "乾", "台", "臺", "一", "十"]:
        add(t)

    # long sentences
    add("今天天氣很好，我們一起去台北市立動物園看熊貓，然後到附近的餐廳吃飯，晚上再搭捷運回家。")
    add("這是一個很長的中文句子，用來測試前端在長句上的行為：它應該把每個詞都唸出來，並且保留原本的來源位置。")
    add("1990年出生的王小明，在2024年3月12日搬到高雄85大樓附近，他說：「這裡的房價比台北便宜很多。」")
    add("OpenAI的ChatGPT在2022年底推出之後，AI這個詞就變成大家都在討論的話題，很多人開始學Python。")
    add("輕輕的我走了，正如我輕輕的來；我輕輕的招手，作別西天的雲彩。")
    add("第一重：重量的重；第二重：重複的重；第三重：重要的重；同一個字有三種讀法，端看上下文決定。")
    add("１２３４５６７８９０１２３４５６７８９０，這是一串全形數字，應該被當成整數或逐位唸出來。")
    add("中華民國一百一十三年的國慶日，臺北的天空很藍，總統府前面擠滿了人，大家都很開心。")

    # pronunciation overrides: numbered pinyin, zhuyin, neutral tone, v/u: forms, a length mismatch,
    # a digit run, a Latin word, and a syllable the table lacks
    add("行", [(0, 1, ["xing2"])])
    add("銀行", [(1, 2, ["hang2"])])
    add("重複", [(0, 1, ["chong2"])])
    add("重複", [(1, 2, ["fu4"])])
    add("長", [(0, 1, ["zhang3"])])
    add("長", [(0, 1, ["chang2"])])
    add("了", [(0, 1, ["le5"])])
    add("了", [(0, 1, ["le0"])])
    add("得", [(0, 1, ["de5"])])
    add("行", [(0, 1, ["ㄒㄧㄥˊ"])])
    add("行", [(0, 1, ["ㄏㄤˊ"])])
    add("女", [(0, 1, ["nv3"])])
    add("綠", [(0, 1, ["lu:4"])])
    add("銀行行員", [(1, 2, ["xing2"])])
    add("一二三", [(0, 3, ["yi1", "er4", "san1"])])
    add("一二三", [(0, 3, ["yi1"])])
    add("123", [(0, 3, ["yi1", "er4", "san1"])])
    add("abc", [(0, 3, ["a1", "bi4", "si4"])])
    add("重行長", [(0, 1, ["zhong4"]), (1, 2, ["xing2"]), (2, 3, ["chang2"])])
    add("好好", [(0, 2, ["hao3", "hao3"])])
    add("走", [(0, 1, ["xing2"])])
    add("走", [(0, 1, ["le5"])])
    add("走", [(0, 1, ["zhong4"])])
    add("走走", [(0, 1, ["xing2"])])
    add("走走", [(0, 2, ["xing2"])])
    add("重行", [(0, 1, ["zhong4"]), (1, 2, ["xing2"])])

    seen, unique = set(), []
    for case in cases:
        key = (case["text"], json.dumps(case["overrides"], ensure_ascii=False))
        if key not in seen:
            seen.add(key)
            unique.append(case)
    return unique


def pieces(text, overrides):
    """`engine.py:285-306`'s text for the front end: overrides first, then the ASCII-letter runs not inside one."""
    lat = re.compile(r"[A-Za-z][A-Za-z']*")
    out = [(a, b, "o", syl) for a, b, syl in overrides]
    for m in lat.finditer(text):
        if not any(a < m.end() and m.start() < b for a, b, _ in overrides):
            out.append((m.start(), m.end(), "e", None))
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return out


def stretches_of(text, overrides):
    """The digit-free stretches of every gap, in the order `prepare` tokenizes them (`mfa_frontend.py:192-225`)."""
    ps = pieces(text, overrides)
    out, cursor = [], 0
    for a, b, kind, _ in ps:
        out += split_digits(text, cursor, a)
        cursor = b
    out += split_digits(text, cursor, len(text))
    return out


def split_digits(text, a, b):
    out, cursor = [], a
    for m in re.finditer(r"\d+", text[a:b]):
        out.append((cursor, a + m.start()))
        cursor = a + m.end()
    out.append((cursor, b))
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stride(seq, n):
    seq = list(seq)
    if len(seq) <= n:
        return seq
    return seq[::max(1, len(seq) // n)][:n]


def read_dictionary_words(path):
    """The reference's dictionary (`mfa_frontend.py:138-143`): word -> its pronunciation rows."""
    words = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) != 6:
            raise SystemExit(f"{path}: a line has {len(f)} fields, not 6")
        words.setdefault(f[0], []).append(f[-1].split())
    return words


def hanziconv_pairs():
    from hanziconv.charmap import simplified_charmap, traditional_charmap
    pairs, seen = [], set()
    for tc, sc in zip(traditional_charmap, simplified_charmap):
        if ord(tc) not in seen:
            seen.add(ord(tc))
            pairs.append([ord(tc), ord(sc)])
    pairs.sort()
    return pairs


def check_pack(pack, bundle):
    prov = json.loads((pack / "PROVENANCE.json").read_text(encoding="utf-8"))
    if prov["reference"]["revision"] != "7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0":
        raise SystemExit(f"{pack}: sidecar revision {prov['reference']['revision']} is not the bundle's")
    for rel, info in prov["sources"].items():
        got = sha256(bundle / rel)
        if got != info["sha256"]:
            raise SystemExit(f"{pack}: source {rel} is {got}, the sidecar records {info['sha256']}")
    for name, info in prov["outputs"].items():
        got = sha256(pack / name)
        if got != info["sha256"]:
            raise SystemExit(f"{pack}: {name} is {got}, the sidecar records {info['sha256']}")


# Sentences where a particle or function word lands sentence-final and mid-sentence, plus the words whose real
# `pron_stats.json`/dictionary rows carry a toneless pronunciation (了 的 得 地 著 們, 東西 朋友 時候 先生 …).
NEUTRAL = [
    "今天天氣很好，我們去公園散步吧。",
    "我們走吧。",
    "好吧，我們明天再來。",
    "你先吃吧，我不餓。",
    "是嗎？",
    "真的嗎，我怎麼不知道。",
    "這樣嗎，我再想想。",
    "你呢？",
    "我很好，你呢，最近忙嗎？",
    "好啊！",
    "好啊，那就這樣吧。",
    "啊，我忘了帶鑰匙。",
    "他來了。",
    "他來了，我們就開始吧。",
    "我吃飽了，你呢？",
    "這是我的書。",
    "這是我的，那是你的。",
    "我的手機沒電了。",
    "他慢慢地走。",
    "他慢慢地，走了過來。",
    "慢慢地來，不要急。",
    "他跑得快。",
    "他跑得快，我追不上。",
    "你說得對。",
    "他看著我。",
    "他看著我，一句話也沒說。",
    "我看著窗外的雨。",
    "我們，是最好的朋友。",
    "你們先去，我們隨後就來。",
    "他來說了幾句話。",
    "你來，我告訴你一件事。",
    "你去哪裡？",
    "你去，我就去。",
    "你先去，我馬上到。",
    "我的朋友來了。",
    "這些東西多少錢？",
    "你什麼時候來？",
    "先生，請問車站在哪裡？",
    "學生們都在教室裡。",
    "小孩子在公園玩。",
    "媽媽，我回來了。",
    "謝謝你，麻煩你了。",
    "對不起，我來晚了。",
    "沒關係，我們慢慢來。",
]


def real_corpus(bundle, repo, cs):
    """The reference's own Taiwanese-Mandarin text (`eval/zh_tw_300.txt`, `eval/cs_100.txt`) plus cases the real
    tables decide: memo-only words, the statistics' multi-reading words, the dictionary's polyphonic words, the G2P
    fallback's words, and every override reading kind."""
    cases = []
    corpus_files = []
    for rel in ("eval/zh_tw_300.txt", "eval/cs_100.txt"):
        path = repo / rel
        lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        corpus_files.append((rel, len(lines)))
        for line in lines:
            cases.append({"text": line, "overrides": [], "corpus": True})

    # Sentence-final particles and words the real statistics or dictionary read toneless, in both positions: the
    # reading is `frontend.py:37-50`'s stats-then-dictionary choice, which the 400 corpus lines rarely exercise.
    neutral = NEUTRAL
    corpus_files.append(("tools/fixtures_mandarin.py NEUTRAL", len(neutral)))
    for line in neutral:
        cases.append({"text": line, "overrides": [], "corpus": True})

    dictionary = read_dictionary_words(bundle / "third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict")
    memo = json.loads((bundle / "tables/pronunciation_memo.json").read_text(encoding="utf-8"))["words"]
    stats = json.loads((bundle / "tables/pron_stats.json").read_text(encoding="utf-8"))["words"]

    def add(text, overrides=()):
        cases.append({"text": text, "overrides": [list(x) for x in overrides], "corpus": False})

    han_memo = re.compile(r"[\u3400-\u9fff]{1,4}")
    for w in stride(sorted(w for w in memo if w not in dictionary and han_memo.fullmatch(w)), 30):
        add(w)
    for w in stride(sorted(w for w in memo if w in dictionary), 10):
        add(w)
    han = re.compile(r"[\u3400-\u9fff]{1,4}")
    for w in stride(sorted(w for w, v in stats.items() if len(v) >= 2 and han.fullmatch(w)), 40):
        add(w)
    han_word = re.compile(r"[\u3400-\u9fff]{1,4}")
    for w in stride(sorted(w for w, v in dictionary.items() if len(v) >= 3 and han_word.fullmatch(w)), 20):
        add(w)
    g2p_words = sorted(w for w in stats if w not in dictionary and w not in memo and re.fullmatch(r"[\u3400-\u9fff]{1,3}", w))
    for w in stride(g2p_words, 25):
        add(w)

    # The override readings: numbered, accented, zhuyin, the neutral tone, v/u:, a length mismatch, a digit run and a
    # Latin word; the numbered syllables cover the real syllable vote's own entries.
    from dragonmapper import transcriptions as T
    from dragonmapper.hanzi import to_pinyin
    singles = stride(sorted(w for w in stats if len(w) == 1 and re.fullmatch(r"[\u3400-\u9fff]", w)), 25)
    for ch in singles:
        numbered = T.accented_to_numbered(to_pinyin(ch).lower())
        if re.fullmatch(r"[a-zü]+[1-5]?", numbered):
            add(ch, [(0, 1, [numbered])])
            try:
                add(ch, [(0, 1, [T.pinyin_to_zhuyin(numbered)])])
            except Exception:
                pass
    add("行", [(0, 1, ["ㄒㄧㄥˊ"])])
    add("了", [(0, 1, ["le0"])])
    add("女", [(0, 1, ["nv3"])])
    add("綠", [(0, 1, ["lu:4"])])
    add("一二三", [(0, 3, ["yi1"])])
    add("123", [(0, 3, ["yi1", "er4", "san1"])])
    add("abc", [(0, 3, ["a1", "bi4", "si4"])])
    for lit in ("0", "10", "100", "1000", "10000", "100000000", "0123", "第3名", "20歲"):
        add(lit)
    return cases, corpus_files


def record_real_cases(fe, rec, tokens, cases):
    out_cases, raises = [], []
    for case in cases:
        text, overrides = case["text"], [tuple(x) for x in case["overrides"]]
        rec.reset()
        tokens.calls = []
        want = [text[a:b] for a, b in stretches_of(text, overrides)]
        got = []
        try:
            o = fe(text, overrides, align=True)
            got = [seg for seg, _ in tokens.calls]
            if got != want:
                raise SystemExit(f"stretch order differs for {text!r}: {got} != {want}")
            words = []
            for w in o["words"]:
                a, b = w["span"]
                kind = ("integer" if w["word"] is None else "forced" if w.get("forced")
                        else "english" if w.get("lang") == "en" else "ordinary")
                cand = w.get("candidates")
                chosen = None
                if kind in ("ordinary", "integer"):
                    chosen = next((i for i, c in enumerate(cand) if c == w["phones"]), None)
                    if chosen is None:
                        raise SystemExit(f"chosen phones not among candidates for {text!r} {w}")
                words.append({"span": [utf8_len(text, a), utf8_len(text, b)], "kind": kind,
                              "word": w.get("word"), "phones": w["phones"],
                              "candidates": cand, "chosen": chosen,
                              "n_candidates": w["n_candidates"], "lang": w.get("lang"), "how": w.get("how")})
            out_cases.append({
                "text": text,
                "corpus": case.get("corpus", False),
                "overrides": [{"a": a, "b": b, "span": [utf8_len(text, a), utf8_len(text, b)], "syllables": s}
                              for a, b, s in overrides],
                "tokens": [group for _, group in tokens.calls],
                "g2p": rec.g2p, "g2p_error": rec.g2p_error, "pinyin": rec.pinyin,
                "pinyin_error": rec.pinyin_error, "english": rec.english, "spell": rec.spell,
                "expected": {"words": words, "lm_text": o["lm_text"]},
            })
        except SystemExit:
            raise
        except Exception as exc:
            raises.append({"text": text, "corpus": case.get("corpus", False),
                           "overrides": [{"span": [utf8_len(text, a), utf8_len(text, b)], "syllables": s}
                                          for a, b, s in overrides],
                           "error": type(exc).__name__ + ": " + str(exc)[:300],
                           "tokens": [group for _, group in tokens.calls],
                           "g2p": rec.g2p, "g2p_error": rec.g2p_error, "pinyin": rec.pinyin,
                           "pinyin_error": rec.pinyin_error, "english": rec.english, "spell": rec.spell})
            continue
    return out_cases, raises


def real_main(a):
    if digest(CMUDICT) != CMUDICT_SHA:
        raise SystemExit(f"{CMUDICT}: sha256 {digest(CMUDICT)} is not the pinned public CMUdict")
    bundle = a.bundle.resolve()
    check_pack(a.pack.resolve(), bundle)
    os.environ["AF_BUNDLE"] = str(bundle)
    os.environ["AF_TEXT_LM"] = str(NATIVE)
    os.environ.pop("NO_LM_SUBST", None)
    sys.path.insert(0, str(REF / "renderer-v5"))
    sys.path.insert(0, str(REF / "renderer-v6"))
    import mfa_frontend
    import frontend
    import frontend_cs
    make_english_lexicon(CMUDICT)

    cs = frontend_cs.CSFrontend(spell_unknown=True)
    pkuseg_obj = cs.f.tokenizer.tokenizer
    rec = Recorder()
    tokens = rec.wrap(cs, cs, None, pkuseg_obj)
    cases, corpus_files = real_corpus(bundle, REF, cs)
    print(f"[fixtures] {len(cases)} cases from {corpus_files} and the real tables")
    out_cases, raises = record_real_cases(cs, rec, tokens, cases)

    english_map, spell_map = {}, {}
    for c in out_cases + raises:
        for w, v in c["english"].items():
            if w in english_map and english_map[w] != v:
                raise SystemExit(f"nondeterministic lexicon answer for {w!r}")
            english_map[w] = v
        for w, v in c["spell"].items():
            spell_map[w] = v[0]
    pairs = hanziconv_pairs()
    pack_pairs = json.loads((a.pack.resolve() / "simplify.json").read_text(encoding="utf-8"))
    if pack_pairs != pairs:
        raise SystemExit("the pack's simplify.json is not hanziconv's map")

    # The path each corpus word took, and the refusals' names.
    dictionary = read_dictionary_words(bundle / "third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict")
    memo = json.loads((bundle / "tables/pronunciation_memo.json").read_text(encoding="utf-8"))["words"]
    counts = {"dictionary": 0, "memo": 0, "g2p": 0, "integer": 0, "english": 0, "forced": 0}
    refused = {}
    for c in out_cases:
        if not c["corpus"]:
            continue
        for w in c["expected"]["words"]:
            kind = w["kind"]
            if kind == "ordinary":
                word = w["word"]
                counts["dictionary" if word in dictionary else "memo" if word in memo else "g2p"] += 1
            else:
                counts[kind] += 1
    for r in raises:
        if r["corpus"]:
            refused[r["error"].split(":")[0]] = refused.get(r["error"].split(":")[0], 0) + 1
    sources = {
        "dictionary": {"origin": "the bundle's MFA dictionary (CC BY 4.0)", "sha256": sha256(bundle / "third_party/mfa_mandarin/dictionary/mandarin_taiwan_mfa.dict")},
        "inventory": {"sha256": sha256(bundle / "third_party/mfa_mandarin/acoustic/meta.json")},
        "memo": {"sha256": sha256(bundle / "tables/pronunciation_memo.json")},
        "stats": {"sha256": sha256(bundle / "tables/pron_stats.json")},
        "pins": {"sha256": sha256(bundle / "tables/mfa_asset_pins.json")},
        "cmudict": {"url": CMUDICT_URL, "sha256": CMUDICT_SHA},
        "tokenizer": {"sha256": TOKENIZER_SHA}, "template": {"sha256": TEMPLATE_SHA},
    }
    doc = {
        "reference": {"commit": REF_REV, "python": sys.version.split()[0],
                      "unicodedata": unicodedata.unidata_version,
                      "frontend_revision": mfa_frontend.FRONTEND_REVISION},
        "real": True,
        "corpus": [{"file": name, "sentences": n} for name, n in corpus_files],
        "path_counts": counts,
        "refusals": refused,
        "sources": sources,
        "simplify": pairs,
        "english": {"phones": english_map, "spell": spell_map},
        "cases": out_cases,
        "raises": raises,
    }
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "mandarin.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    print(f"[fixtures] {len(out_cases)} cases, {len(raises)} raises, {len(english_map)} english words, "
          f"{len(spell_map)} spelled; {len(pairs)} simplify pairs -> {path}")
    print(f"[fixtures] corpus words by path: {counts}")
    print(f"[fixtures] corpus refusals by name: {refused}")
    for r in raises:
        print("  raise:", r["error"], "|", r["text"][:40])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="/tmp/bm/v2/fx/mandarin")
    ap.add_argument("--out", dest="out_opt", default=None)
    ap.add_argument("--bundle", type=Path, default=None, help="the real bundle: generate from it")
    ap.add_argument("--pack", type=Path, default=None, help="the pack's mandarin/ directory, checked against the bundle")
    a = ap.parse_args()
    a.out = a.out_opt or a.out
    if a.bundle is not None:
        if a.pack is None:
            raise SystemExit("--bundle needs --pack")
        return real_main(a)
    out_dir = Path(a.out)
    if digest(CMUDICT) != CMUDICT_SHA:
        raise SystemExit(f"{CMUDICT}: sha256 {digest(CMUDICT)} is not the pinned public CMUdict {CMUDICT_SHA}")
    os.environ["AF_BUNDLE"] = str(BUNDLE)
    os.environ["AF_TEXT_LM"] = str(NATIVE)
    os.environ.pop("NO_LM_SUBST", None)
    sys.path.insert(0, str(REF / "renderer-v5"))
    sys.path.insert(0, str(REF / "renderer-v6"))
    import mfa_frontend
    import frontend
    import frontend_cs
    english = make_english_lexicon(CMUDICT)

    # v1 stats: what the dictionary alone says, plus the readings the corpus is meant to pick
    stats = {
        "重": {"ʈʂʰ u˧˥ ŋ": 60, "ʈʂ u˥˩ ŋ": 10},
        "行": {"ɕ i˧˥ ŋ": 50, "x a˧˥ ŋ": 20, "ɕ i˥˩ ŋ": 15},
        "長": {"ʈʂ a˨˩˦ ŋ": 40, "ʈʂʰ a˧˥ ŋ": 25},
        "了": {"l ə": 30},
        "得": {"t ə": 30},
        "好": {"x aw˨˩˦": 40},
        "臺": {"tʰ aj˧˥": 25},
        "台": {"tʰ aj˧˥": 25},
        "灣": {"w a˥ n": 22},
        "女": {"n y˨˩˦": 21},
        "綠": {"l u˥˩": 21},
    }
    build_bundle(stats, {})
    pins = json.loads((BUNDLE / "tables/mfa_asset_pins.json").read_text())
    root = BUNDLE / "third_party/mfa_mandarin"

    def new_frontends():
        cs = frontend_cs.CSFrontend(spell_unknown=True)
        pkuseg_obj = cs.f.tokenizer.tokenizer
        recorder = Recorder()
        wrapper = recorder.wrap(cs, cs, None, pkuseg_obj)
        return cs, recorder, wrapper

    # pass 1: discover the tokens, the G2P-only words and a syllable the table lacks
    fe, rec, tokens = new_frontends()
    base = corpus()
    seen_tokens = set()
    for case in base:
        rec.reset()
        try:
            fe(case["text"], [tuple(x) for x in case["overrides"]], align=True)
        except Exception:
            pass
        for _, group in tokens.calls:
            for tok in group:
                seen_tokens.add(tok["text"])
    table = fe.syllable_table()
    missing = None
    for syl in ["yo", "hm", "hng", "ng", "n", "m", "r", "ê", "ei", "ong", "iai", "uai", "uan", "ün"]:
        if syl in table:
            continue
        try:
            fe.pinyin_phones([syl + "1"])
            missing = syl + "1"
            break
        except Exception:
            continue
    print(f"[fixtures] dictionary words={len(fe.f.dictionary)}; table={len(table)}; missing syllable={missing!r}")
    memo_words = {}
    for word in sorted(seen_tokens):
        if word in fe.f.dictionary or not re.fullmatch(r"[\u3400-\u9fff]{2,3}", word):
            continue
        try:
            prons = fe.f.generated(word)
        except Exception:
            continue
        if len(prons) >= 2 and word not in memo_words:
            memo_words[word] = [list(p) for p in prons]
        if len(memo_words) >= 2:
            break
    # a memo entry for a word the dictionary already has: it must be ignored
    memo_words["重"] = [["ʈʂ", "u˧˥", "ŋ"]]
    print(f"[fixtures] memo words: {list(memo_words)}")
    stats2 = dict(stats)
    for word in sorted(seen_tokens):
        if word in fe.f.dictionary or word in memo_words or not re.fullmatch(r"[\u3400-\u9fff]{1,3}", word):
            continue
        try:
            prons = fe.f.generated(word)
        except Exception:
            continue
        if len(prons) >= 2:
            stats2[word] = {" ".join(prons[1]): 7}
            print(f"[fixtures] stats word not in the dictionary: {word}")
            break
    for word in memo_words:
        if word in fe.f.dictionary:
            continue
        mem = memo_words[word]
        if len(mem) >= 2:
            stats2[word] = {" ".join(mem[1]): 7}
            print(f"[fixtures] memo word in the stats: {word}")
    build_bundle(stats2, memo_words)

    # pass 2: the recorded corpus
    fe, rec, tokens = new_frontends()
    if missing:
        cases = corpus() + [{"text": "行", "overrides": [[0, 1, [missing]]]}]
    else:
        cases = corpus()
    out_cases, raises = [], []
    for case in cases:
        text, overrides = case["text"], [tuple(x) for x in case["overrides"]]
        rec.reset()
        tokens.calls = []
        want = [text[a:b] for a, b in stretches_of(text, overrides)]
        got = []
        try:
            o = fe(text, overrides, align=True)
            got = [seg for seg, _ in tokens.calls]
            if got != want:
                raise SystemExit(f"stretch order differs for {text!r}: {got} != {want}")
            words = []
            for w in o["words"]:
                a, b = w["span"]
                kind = ("integer" if w["word"] is None else "forced" if w.get("forced")
                        else "english" if w.get("lang") == "en" else "ordinary")
                cand = w.get("candidates")
                chosen = None
                if kind in ("ordinary", "integer"):
                    chosen = next((i for i, c in enumerate(cand) if c == w["phones"]), None)
                    if chosen is None:
                        raise SystemExit(f"chosen phones not among candidates for {text!r} {w}")
                words.append({"span": [utf8_len(text, a), utf8_len(text, b)], "kind": kind,
                              "word": w.get("word"), "phones": w["phones"],
                              "candidates": cand, "chosen": chosen,
                              "n_candidates": w["n_candidates"], "lang": w.get("lang"), "how": w.get("how")})
            out_cases.append({
                "text": text,
                "overrides": [{"a": a, "b": b, "span": [utf8_len(text, a), utf8_len(text, b)], "syllables": s}
                              for a, b, s in overrides],
                "tokens": [group for _, group in tokens.calls],
                "g2p": rec.g2p, "g2p_error": rec.g2p_error, "pinyin": rec.pinyin,
                "pinyin_error": rec.pinyin_error, "english": rec.english, "spell": rec.spell,
                "expected": {"words": words, "lm_text": o["lm_text"]},
            })
        except SystemExit:
            raise
        except Exception as exc:
            raises.append({"text": text, "overrides": [{"span": [utf8_len(text, a), utf8_len(text, b)], "syllables": s}
                                                       for a, b, s in overrides],
                           "error": type(exc).__name__ + ": " + str(exc)[:300],
                           "tokens": [group for _, group in tokens.calls],
                           "g2p": rec.g2p, "g2p_error": rec.g2p_error, "pinyin": rec.pinyin,
                           "pinyin_error": rec.pinyin_error, "english": rec.english, "spell": rec.spell})
            continue

    # the English lexicon's replay for the frontend's shared port: the union over the corpus
    english_map, spell_map = {}, {}
    for c in out_cases:
        for w, v in c["english"].items():
            if w in english_map and english_map[w] != v:
                raise SystemExit(f"nondeterministic lexicon answer for {w!r}")
            english_map[w] = v
        for w, v in c["spell"].items():
            spell_map[w] = v[0]
    # the simplification table the caller passes: hanziconv's traditional->simplified map, one codepoint each
    from hanziconv.charmap import simplified_charmap, traditional_charmap
    pairs, seen = [], set()
    for tc, sc in zip(traditional_charmap, simplified_charmap):
        if ord(tc) not in seen:
            seen.add(ord(tc))
            pairs.append([ord(tc), ord(sc)])
    pairs.sort()

    doc = {
        "reference": {"commit": REF_REV, "python": sys.version.split()[0],
                      "unicodedata": unicodedata.unidata_version,
                      "frontend_revision": mfa_frontend.FRONTEND_REVISION},
        "sources": {
            "dictionary": {"origin": "MFA mandarin_taiwan_mfa.dict (CC BY 4.0), /tmp/bm/v2/fst",
                           "sha256": digest(root / "dictionary/mandarin_taiwan_mfa.dict")},
            "g2p": {"origin": "MFA mandarin_taiwan_mfa G2P model (CC BY 4.0), /tmp/bm/v2/fst",
                    "sha256": digest(root / "g2p/mandarin_taiwan_mfa/model.fst")},
            "inventory": {"origin": "scratch bundle acoustic/meta.json (dictionary + G2P + proxy phones)",
                          "sha256": digest(root / "acoustic/meta.json")},
            "memo": {"origin": "scratch bundle tables/pronunciation_memo.json (written by this script)",
                     "sha256": digest(BUNDLE / "tables/pronunciation_memo.json")},
            "pins": {"origin": "scratch bundle tables/mfa_asset_pins.json (written by this script)",
                     "sha256": digest(BUNDLE / "tables/mfa_asset_pins.json"),
                     "model_revision": MODEL_REVISION, "assets": pins["assets"]},
            "stats": {"origin": "scratch bundle tables/pron_stats.json (written by this script)",
                      "sha256": digest(BUNDLE / "tables/pron_stats.json")},
            "cmudict": {"url": CMUDICT_URL, "sha256": CMUDICT_SHA,
                        "note": "the reference's third_party/cmudict.dict is still to be compared with this public release"},
            "tokenizer": {"sha256": TOKENIZER_SHA}, "template": {"sha256": TEMPLATE_SHA},
        },
        "simplify": pairs,
        "english": {"phones": english_map, "spell": spell_map},
        "cases": out_cases,
        "raises": raises,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mandarin.json").write_text(json.dumps(doc, ensure_ascii=False))
    print(f"[fixtures] {len(out_cases)} cases, {len(raises)} raises, {len(english_map)} english words, "
          f"{len(spell_map)} spelled; {len(pairs)} simplify pairs -> {out_dir / 'mandarin.json'}")
    for r in raises:
        print("  raise:", r["error"], "|", r["text"][:40])


if __name__ == "__main__":
    main()
