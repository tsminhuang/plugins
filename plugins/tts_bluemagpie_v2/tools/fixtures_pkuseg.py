#!/usr/bin/env python3
"""The reference tokenizer's output for the pkuseg corpus: words, tags, spans and the front end's units.

    fixtures_pkuseg.py [out.json] [--home DIR] [--pkg DIR]

Every number and every word in the file comes from `spacy_pkuseg` 1.0.2 and `renderer-v5/mfa_lite.ChineseTokenizer`
run on the sentences below; nothing is written by hand. A sentence the reference refuses (`reference_error`) is kept
only if it is in `KNOWN_REFUSALS`, and reported either way: the corpus is the set of inputs the port must match, and a
refusal is a finding for a human, not a test case. The row layout is the one `make_corpus.py` writes, so the Zig test
reads either file.
"""

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
import types
import unicodedata

PKG_DEFAULT = "/tmp/bm/v2/py-pkuseg"
HOME_DEFAULT = "/tmp/bm/v2/pkuseg/home"

# Sentences that crash the reference are findings, not corpus entries. This one is kept to exercise the refusal path
# the port reproduces: `tokenized_word_original_span_mismatch` at mfa_frontend.py:202.
KNOWN_REFUSALS = {"請把文件寄到 service@example.com 這個信箱。"}

SENTENCES = [
    # The 30 sentences `make_corpus.py` measured: ordinary Taiwan Mandarin with digits, Latin and brackets.
    "台北今天下雨，記得帶傘。",
    "我明天想去九份老街逛一逛。",
    "這家牛肉麵店一碗要兩百八十元。",
    "請問捷運板南線要到第幾月台搭車？",
    "他昨天在誠品書店買了三本小說。",
    "我們下午三點在台北車站東三門碰面。",
    "這支 iPhone 15 Pro 的電池續航力還不錯。",
    "那個 model 在 GitHub 上有 open source。",
    "請幫我訂一張明天早上八點到高雄的高鐵票。",
    "颱風明天可能登陸，公司決定放假一天。",
    "阿嬤煮的滷肉飯是全台灣最好吃的。",
    "我下個月要去日本大阪玩五天四夜。",
    "這個問題我們再討論一下，好嗎？",
    "實驗數據顯示準確率提升了 3.7 個百分點。",
    "機車停在騎樓會被開罰單，要注意。",
    "他考試考了 95 分，全班第一名。",
    "這部電影的票房已經突破十億台幣。",
    "麻煩你幫我叫一輛計程車到松山機場。",
    "台灣的夜市小吃真的很有特色。",
    "我媽媽每天早上都會去公園運動。",
    "這個周末要不要一起去爬山？",
    "公司的年度營收成長了百分之十二。",
    "醫生說我要多喝水、多休息。",
    "這款遊戲在 Steam 上特價只要 299 元。",
    "請把文件寄到 service@example.com 這個信箱。",
    "我們家的狗昨天生病了，帶去看獸醫。",
    "會議改到下週二下午兩點半舉行。",
    "你在 LINE 上傳的那張照片很好看。",
    "台積電的股價今天漲了 15 塊。",
    "他說：「沒問題，交給我吧！」",
    # Numerals: different digit forms and their measure words.
    "這裡有一百二十三個人。",
    "百分之十二的學生請假。",
    "這件衣服要兩百八十塊。",
    "從這裡走 3.5公里就到了。",
    "10月1日開始放假。",
    "二零二五年的夏天很熱。",
    "他是第3名。",
    "2026年12月13日要考試。",
    "這台電腦要三千五百元。",
    "這個村莊有十二萬人。",
    "成長率是百分之三點五。",
    "比分是一比二。",
    "我每天走 5公里。",
    "一小時30分鐘的車程。",
    "早上9點半開會。",
    "下午3:30開始。",
    "溫度是36.5度。",
    "他的身高170公分。",
    "體重60公斤剛剛好。",
    "薪水一個月四萬五千元。",
    "這本書有五百二十頁。",
    "人數從三百增加到五百。",
    "我買了兩袋米。",
    "兩人同行一人免費。",
    "三隻小豬的故事。",
    "一片蛋糕要八十元。",
    "半小時之後見。",
    "第七課的内容很難。",
    "四年二班的老師。",
    "他要坐三號公車。",
    "這棟樓有二十層。",
    "百分之七十的人同意。",
    "一千兩百三十四元的帳單。",
    "一點五倍的成長。",
    "負三度的天氣。",
    "十五分鐘就到了。",
    "這條路有八百公尺。",
    "參加人數超過一萬人。",
    "台灣人口大約兩千三百萬。",
    # Latin words and mixed text.
    "我用 Python 寫程式。",
    "請寄 email 給我。",
    "這是一個 open source 專案。",
    "這個 API 回傳 JSON。",
    "台北 101 大樓很高。",
    "這是 USB 隨身碟。",
    "COVID-19 疫情改變了生活。",
    "用 Wi-Fi 上網比較快。",
    "手機的 battery 沒電了。",
    "請更新 driver 版本。",
    "這種 code 很難懂。",
    "我的 password 忘記了。",
    "按下 Enter 鍵送出。",
    "使用 Chrome 瀏覽器。",
    "這台 server 掛掉了。",
    "資料存在 database 裡。",
    "請看 README 檔案。",
    "這個 bug 還沒修好。",
    "安裝最新的 package。",
    "執行 test 之前先備份。",
    "我用 Mac 做報告。",
    "打開 Word 檔案。",
    "請打 0800-000-123 客服專線。",
    "電話號碼是02-2345-6789。",
    "我的 ID 是 A123456789。",
    "按 F5 重新整理。",
    "用 Ctrl+C 複製。",
    "版本是 v2.0.1。",
    "日期填 2025-12-13。",
    "時間寫 09:45。",
    "分數是 95.5 分。",
    "這是 B2B 模式。",
    "5G 網路很快。",
    "A4 紙張不夠大。",
    "3C 產品很貴。",
    "50% 的人口住在城市。",
    "1,000,000 元的獎金。",
    "12/25 是聖誕節。",
    # E-mail and URLs: kept as one pkuseg word, the reference maps them without a lookup.
    "https://example.com",
    "請上 https://example.com 查詢。",
    "我的 email 是 abc@gmail.com。",
    "網址 www.google.com。",
    "寄到 abc@def.com 就好。",
    # Punctuation from both lists.
    "「你好」他說。",
    "（這是括號）。",
    "【重點】請注意。",
    "《紅樓夢》很好看。",
    "他走了……我還在等。",
    "哇！真的嗎？",
    "價格：100元。",
    "甲、乙、丙三個選項。",
    "小明—小華—小美都來了。",
    "用逗號, 跟頓號、還有分號；",
    "全形標點！？；：都在這裡。",
    "引號“測試”與‘單引號’。",
    "括號[方括號]和(圓括號)。",
    "書名〈小王子〉與《西遊記》。",
    "連字號 - 與破折號 —— 的差別。",
    "問號? 驚嘆號! 逗號, 句號. 都有。",
    "『引號裡面的引號』。",
    "數字〔一〕〔二〕〔三〕。",
    "隔線 | 分隔符 / 斜線。",
    "星號 * 與井號 # 不是標點。",
    "冒號: 分號; 問號? 驚嘆號!",
    # Repeated characters and short words.
    "哈哈哈哈大笑。",
    "一步一步慢慢走。",
    "你看看這個。",
    "好好好，我馬上做。",
    "謝謝謝謝你的幫忙。",
    "快快快，要遲到了。",
    "慢慢地走過去。",
    "他想想又想想。",
    "風吹過來又吹過去。",
    "一天一天變老。",
    # Traditional and simplified.
    "臺灣的風景很美。",
    "台湾的风景很美。",
    "我們都是中國人。",
    "汉字与繁体字都要会。",
    "這個東西很貴。",
    "这个东西很贵。",
    "簡體字與繁體字的對照。",
    "学习中文需要耐心。",
    "臺灣臺北的天氣。",
    "台中的天氣很好。",
    "歷史課本裡的故事。",
    "历史课本里的故事。",
    "圖書館的書很多。",
    "图书馆的书很多。",
    "電腦與網路的時代。",
    "电脑与网络的时代。",
    "經濟成長率上升。",
    "经济成长率上升。",
    "藝術與文化的交流。",
    "艺术与文化的交流。",
    # NFKC forms that the reference accepts.
    "㈠㈡㈢依序排列。",
    "房間有30㎡。",
    "體重50㎏。",
    "長度是20㎝。",
    "㍿是一家公司。",
    "羅馬數字Ⅲ與Ⅳ。",
    "樓層是Ⅱ樓。",
    "file 這個字。",
    "café 的發音。",
    "naïve 的拼法。",
    "ＡＢＣ１２３全形。",
    "價格是３００元。",
    "第５名得獎。",
    "２０２５年到了。",
    "這是ＵＳＢ線。",
    # Emoji and symbols.
    "我好開心😀。",
    "請給我愛心❤。",
    "👍👍👍讚。",
    "天氣☀️很好。",
    "下雨了☔。",
    # Longer sentences.
    "今天早上我搭捷運到公司上班，路上遇到大學同學，我們一起去吃早餐，聊了很多以前的事情，然後才各自去上班。",
    "這本書描述一個小男孩在山上迷路，靠著勇氣和機智找到回家的路，故事很感人，我推薦大家都去看看。",
    "為了準備明天的報告，我昨天熬夜整理資料，把所有的圖表重新做了一遍，希望主管會滿意這個版本。",
    "週末我們全家一起去郊外踏青，爸爸負責開車，媽媽準備了好多食物，弟弟帶著他的相機沿途拍照。",
    "這間餐廳的招牌菜是紅燒牛肉麵，湯頭濃郁、麵條有嚼勁，小菜也很不錯，價錢又合理，難怪每天都大排長龍。",
    "如果明天天氣好的話，我們就去海邊玩水，記得帶防曬油和換洗的衣服，還要準備一些零食在路上吃。",
    "學校下個月要舉辦運動會，我們班報名了大隊接力和拔河比賽，大家每天放學後都留下來練習，希望能拿到好成績。",
    "這台機器用了十年都沒壞，只要定期保養、更換零件，應該還可以再撐好幾年，暫時不需要買新的。",
    "他從小就喜歡畫畫，長大以後成為一位插畫家，作品曾經在國外展出，也出版了好幾本繪本。",
    "請你下班回家的時候順便幫我買兩瓶牛奶和一包吐司，如果超市有特價的話，再多買一些雞蛋回來。",
    # More boundary movers: verbs, names, measure words.
    "他去銀行領錢。",
    "她把門關上。",
    "老師叫我們安靜。",
    "飛機快要起飛了。",
    "火車誤點二十分鐘。",
    "公車司機很親切。",
    "警察在路口指揮交通。",
    "護士幫我量血壓。",
    "廚師正在切菜。",
    "郵差送來一封信。",
    "客人點了兩碗麵。",
    "老闆娘算錢算得很快。",
    "學生在圖書館讀書。",
    "工程師在寫程式。",
    "設計師畫了一張圖。",
    "記者訪問了市長。",
    "運動員每天練習。",
    "音樂家彈了一首曲子。",
    "畫家用了很多藍色。",
    "作家寫了一本新書。",
    # More mixed numerals and quantifiers.
    "大約三十分鐘。",
    "差不多兩百塊。",
    "至少五個人。",
    "最多十分鐘。",
    "再等一下子。",
    "剩下一點點。",
    "全部加起來。",
    "每個人都要。",
    "有些人不同意。",
    "什麼都沒有。",
    # Strings that stress the word-feature strings.
    "一二三四五六七八九十。",
    "甲乙丙丁戊己庚辛。",
    "春夏秋冬四季分明。",
    "東西南北四個方向。",
    "金木水火土五行。",
    "貓狗鳥魚都是動物。",
    "紅橙黃綠藍靛紫。",
    "酸甜苦辣各種滋味。",
    "喜怒哀樂人之常情。",
    "筆墨紙硯文房四寶。",
]


def normalized(text):
    """renderer-v5/mfa_frontend.py:169-177"""
    chars, positions = [], []
    for i, char in enumerate(text):
        for c in HANZI.toSimplified(unicodedata.normalize("NFKC", char)):
            if c.isspace() or unicodedata.category(c).startswith(("P", "Z")):
                continue
            chars.append(c.lower())
            positions.append(i)
    return "".join(chars), positions


def reference_units(text):
    """renderer-v5/mfa_frontend.py:192-230, digits kept as ordinary text"""
    words, skipped = [], []

    def ordinary(segment, offset):
        spelling, positions = normalized(segment)
        cursor = 0
        for word in TOK(segment).normalized_text.split():
            norm, _ = normalized(word)
            if not norm and all(c in NONLEXICAL_PUNCTUATION for c in unicodedata.normalize("NFKC", word)):
                skipped.append(word)
                continue
            if not norm or spelling[cursor : cursor + len(norm)] != norm:
                raise SystemExit("span mismatch %r in %r" % (word, segment))
            span = [offset + positions[cursor], offset + positions[cursor + len(norm) - 1] + 1]
            cursor += len(norm)
            words.append(dict(word=word, span=span))
        if cursor != len(spelling):
            raise SystemExit("not fully mapped: %r" % segment)

    ordinary(text, 0)
    return words, skipped


def frontend_units(text):
    """renderer-v5/mfa_frontend.py:192-230: each digit run is its own unit"""
    out, skipped, cursor = [], [], 0
    for m in re.finditer(r"\d+", text):
        try:
            units, sk = reference_units(text[cursor : m.start()])
        except SystemExit as exc:
            return out, skipped, str(exc)
        for u in units:
            u["span"] = [u["span"][0] + cursor, u["span"][1] + cursor]
            u["kind"] = "ordinary_word"
        out += units
        skipped += sk
        out.append(dict(word=m.group(), span=[m.start(), m.end()], kind="number"))
        cursor = m.end()
    try:
        units, sk = reference_units(text[cursor:])
    except SystemExit as exc:
        return out, skipped, str(exc)
    for u in units:
        u["span"] = [u["span"][0] + cursor, u["span"][1] + cursor]
        u["kind"] = "ordinary_word"
    out += units
    skipped += sk
    return out, skipped, None


def spans_of(sentence, words):
    out, i = [], 0
    for w in words:
        while i < len(sentence) and sentence[i].isspace():
            i += 1
        if not sentence.startswith(w, i):
            return None
        out.append([i, i + len(w)])
        i += len(w)
    if sentence[i:].strip():
        return None
    return out


def raw_cut(text):
    t = text
    for p in ["·", ",", "!", '"', "～", "?", "•", "‧"]:
        t = t.replace(p, " ")
    simp = HANZI.toSimplified(t)
    return t, simp, [[w, p] for w, p in TOK.tokenizer.cut(simp)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="/tmp/bm/v2/pkuseg/corpus2.json")
    ap.add_argument("--home", default=HOME_DEFAULT)
    ap.add_argument("--pkg", default=PKG_DEFAULT)
    args = ap.parse_args()

    global TOK, HANZI, NONLEXICAL_PUNCTUATION
    sys.path.insert(0, args.pkg)
    sys.path.insert(0, os.path.expanduser("~/tmp/bluemagpie-v2/repo/renderer-v5"))
    for name in ("pynini", "pynini.lib", "pywrapfst"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["pynini"].Fst = object
    sys.modules["pynini"].TokenType = object
    sys.modules["pynini.lib"].rewrite = lambda *a, **k: None
    sys.modules["pywrapfst"].SymbolTable = object
    import mfa_lite
    from hanziconv import HanziConv

    TOK = mfa_lite.ChineseTokenizer()
    HANZI = HanziConv
    NONLEXICAL_PUNCTUATION = frozenset(".,、。!?;:，！？；：\"'“”‘’「」『』()（）[]【】〔〕〈〉《》…⋯—–-")
    files = (
        "spacy_ontonotes.zip",
        "spacy_ontonotes/weights.npz",
        "spacy_ontonotes/features.msgpack",
        "postag.zip",
        "postag/weights.npz",
        "postag/features.pkl",
    )

    rows, refusals = [], []
    for text in SENTENCES:
        t, simp, cut = raw_cut(text)
        units, skipped, err = frontend_units(text)
        rows.append(
            dict(
                text=text,
                simplified_seg_input=t,
                simplified=simp,
                pkuseg=[[w, p] for w, p in cut],
                pkuseg_spans=spans_of(simp, [w for w, _ in cut]),
                reference_units=units,
                skipped_punctuation=skipped,
                reference_error=err,
            )
        )
        if err is not None and text not in KNOWN_REFUSALS:
            refusals.append((text, err))
    kept = [r for r in rows if r["reference_error"] is None or r["text"] in KNOWN_REFUSALS]

    def key(rel):
        return hashlib.sha256(open(os.path.join(args.home, rel), "rb").read()).hexdigest()

    corpus = dict(
        pkuseg_package="spacy-pkuseg 1.0.2 (MIT)",
        model="spacy_ontonotes + postag",
        model_sha256={f: key(f) for f in files},
        reproduce="PKUSEG_HOME=%s PYTHONPATH=%s /tmp/bm/venv-convert/bin/python %s %s" % (args.home, args.pkg, os.path.abspath(__file__), args.out),
        note="reference_units spans index into `text`; pkuseg list is the raw (word, pos) output for `simplified`; rows the reference refuses are kept only from the original 30-sentence corpus",
        sentences=kept,
        corpus_stats=dict(
            sentences=len(kept),
            chars=sum(len(r["text"]) for r in kept),
            reference_word_units=sum(len(r["reference_units"]) for r in kept),
            reference_errors=sum(1 for r in kept if r["reference_error"] is not None),
            refused_and_dropped=len(refusals),
        ),
    )
    with open(args.out, "w") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("fixtures_pkuseg: %d rows, %d chars, %d units -> %s" % (len(kept), corpus["corpus_stats"]["chars"], corpus["corpus_stats"]["reference_word_units"], args.out))
    for text, err in refusals:
        print("  refused by the reference, dropped: %r (%s)" % (text, err))


if __name__ == "__main__":
    main()
