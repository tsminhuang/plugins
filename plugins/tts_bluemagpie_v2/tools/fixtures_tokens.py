#!/usr/bin/env python3
"""The fixture of tokens.zig: the `tokenizers` library's ids and offsets for the Barbet tokenizer, and the
reference's token binding (`renderer-v5/frontend.py:155-164`) and style prompt (`renderer-v5/engine.py:268-269,276-283`).

    tools/fixtures_tokens.py [out directory]        writes <out>/tokens.json (default /tmp/bm/v2/fx/tokens)

The binding lines are not transcribed: `bind` below is the body of `Frontend.__call__` from its `prompt = ...` line
through its `return`, compiled as a function with `ast`, run on a stand-in front end (a jinja template and a
`tokenizers.Tokenizer` over the release's `tokenizer.json`). The style prompt is the same: `Engine.render_ids` and
the three statements of `sample_voice` that build the ids, compiled out of `engine.py`; the `states` call is not
needed for ids and is left out.

What a case records: `prompt` (the rendered transcript-only prompt), `ids` and `offsets` (`tokenizers`' answer over
the whole prompt, offsets in Python character indices), `lm_offset` (`prompt.index(lm_text)`, the prefix length in
code points), then the binding: `prefix_token`, `n_tokens`, `tokens` (one per word). `error` names the reference's
exception when it refuses a text (its `assert prompt.count(lm_text) == 1` or an `IndexError` from an uncovered
position); the binding fields are then null. An empty description records the engine's own path (`engine.py:279`,
`if description:` is false, so no system turn is rendered) as well as the description list it is one of.

Words, for the binding only: every CJK ideograph is one word, and every run of Latin letters or digits (ASCII or
fullwidth) is one word; punctuation, marks and everything else are not words. The Mandarin front end's real
segmentation replaces this later; the binding is the same.

    /tmp/bm/venv-convert/bin/python tools/fixtures_tokens.py /tmp/bm/v2/fx/tokens
"""

import ast
import hashlib
import json
import sys
from pathlib import Path

from jinja2 import Environment, StrictUndefined
from tokenizers import Tokenizer

REF_REV = "458703a48557e323c15956ba1819e5e9877a9567"
DEFAULT_REF = Path.home() / "tmp/bluemagpie-v2/repo"
DEFAULT_BARBET = Path.home() / "tmp/bluemagpie-v2/barbet"
DEFAULT_OUT = Path("/tmp/bm/v2/fx/tokens")


# ── the reference, compiled out of its own source ──


def _function(node, name, args):
    """A module-level function `name(args)` whose body is `node`'s statements."""
    return ast.Module(
        body=[ast.FunctionDef(
            name=name,
            args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in args],
                               vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
            body=node.body, decorator_list=[], returns=None, typeparams=[],
        )],
        type_ignores=[],
    )


def _positions(node):
    """Line numbers for a synthesized function: unparse reads them, and the source's own are on its statements."""
    for n in ast.walk(node):
        if hasattr(n, "_attributes") and "lineno" in n._attributes and not hasattr(n, "lineno"):
            n.lineno, n.col_offset, n.end_lineno, n.end_col_offset = 1, 0, 1, 0
    return node


def _method(tree, cls, name):
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name)


def binding_function(repo):
    """`Frontend.__call__`'s token lines, from the prompt render to the return, as `bind(f, lm_text, out)`."""
    tree = ast.parse((repo / "renderer-v5/frontend.py").read_text())
    body = _method(tree, "Frontend", "__call__").body
    start = next(i for i, n in enumerate(body)
                 if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "prompt" for t in n.targets))
    end = next(i for i, n in enumerate(body) if isinstance(n, ast.Return)) + 1
    ns = {}
    exec(ast.unparse(_positions(_function(ast.Module(body=body[start:end], type_ignores=[]), "bind", ("f", "lm_text", "out")))), ns)
    return ns["bind"]


def style_functions(repo):
    """`Engine.render_ids` and the three id-building statements of `sample_voice`, compiled separately."""
    tree = ast.parse((repo / "renderer-v5/engine.py").read_text())
    render = _function(ast.Module(body=_method(tree, "Engine", "render_ids").body, type_ignores=[]),
                       "render_ids", ("self", "messages"))
    body = _method(tree, "Engine", "sample_voice").body
    cond = next(n for n in body if isinstance(n, ast.If))
    stmts = cond.body[:next(i for i, n in enumerate(cond.body) if isinstance(n, ast.Assign)
                            and any(getattr(t, "id", None) == "hs" for t in n.targets))]
    style = _function(ast.Module(body=stmts, type_ignores=[]), "style_ids", ("self", "description"))
    ns = {}
    exec(ast.unparse(_positions(ast.Module(body=[render, style], type_ignores=[]))), ns)
    return ns["render_ids"], ns["style_ids"]


# ── the corpus ──

MANDARIN = [
    "歡迎收聽今天的節目。", "我們下週同一時間再見。", "今天天氣很好，適合出門散步。", "這是一段用來測試語音合成的句子。",
    "他昨天在圖書館讀了一整天的書。", "請你把窗戶關上，外面風很大。", "我想知道這台機器怎麼操作。", "老師說明天要交作業。",
    "台北捷運的班次很密集。", "這家餐廳的牛肉麵很有名。", "小孩子在公園裡跑來跑去。", "會議將在下午三點開始。",
    "請幫我查一下火車時刻表。", "颱風明天可能從東部登陸。", "溫度降到十度以下就要注意保暖。", "她彈鋼琴的樣子很專注。",
    "這本書的內容非常精彩。", "山路彎彎曲曲，開車要小心。", "醫生建議他多運動、少吃油炸。", "我們的社區最近新開了一間咖啡店。",
]
TAIWANESE = [
    "[台語]阮阿母逐日去菜市仔買雞肉。", "[台語]今仔日天氣真好。", "[台語]你食飽未？", "[台語]這款果子真甜。",
    "[台語]伊佇厝裡看電視。", "[台語]火車欲到站矣。", "[台語]多謝你的幫忙。", "[台語]囡仔人愛去公園耍。",
    "[台語]明仔載仝款時間見面。", "[台語]膨風水雞刣無肉。", "[台語]一枝草，一點露。", "[台語]食果子拜樹頭。",
]
MIXED = [
    "請把 config.json 裡的 model 參數改成 8-bit。", "我們用 PyTorch 和 MLX 做推論。", "這個 API 回傳 16 kHz 的 WAV 檔。",
    "GPU 的記憶體不夠，改用 CPU 跑。", "BlueMagpie 是一個 TTS 模型。", "把 batch size 設成 4 再試一次。",
    "這段 code 在 macOS 上可以編譯。", "請安裝 ffmpeg 之後重新執行。", "Neural Network 的訓練需要很多資料。",
    "用 Zig 寫的外掛直接載入 dylib。", "Tokenizer 會把「你好」切成兩個 token。", "測試結果是 CER 1.79%。",
]
DIGITS = [
    "2024 年 12 月 13 日", "價格是 1,299 元。", "電話：02-2345-6789", "第 3 章第 12 節。", "比例約為 3.14159。",
    "溫度 -6.5 度，濕度 85%。", "訂單編號 A123456789。", "倒數 3、2、1，開始！", "車次 1234 在 7 號月台。",
    "12.5% 的折扣，省 250 元。", "版本 0.17.0 剛發布。", "序號 0042 已出貨。", "總共 100000 元整。",
    "（1）第一點；（2）第二點。", "A/B 測試的結果是 50:50。",
]
EMOJI = [
    "今天好開心😀", "太棒了👍👍", "天氣☀️很好", "我愛你❤️", "🎉🎊 恭喜發財", "這是測試🚀",
    "聲音🔊要清楚", "𠀀𠀁 是罕用字。", "數學符號 𝕏 和 𝔸。", "音樂符號 𝄞 開始。", "古代文字 𓀀𓀁。",
]
COMBINING = [
    "e\u0301 是帶重音的 e", "cafe\u0301 好喝", "ng\u0303 的發音", "\u4f60\u0301\u597d", "a\u0308\u0304 兩個附加符號",
    "Z\u0336 是刪除線", "한\u0301국 不是中文", "e\u0301e\u0301e\u0301 重複",
]
FULLWIDTH = [
    "ＡＢＣＤＥ", "１２３４５", "全形標點：，。！？", "（全形括號）", "Ｈｅｌｌｏ　Ｗｏｒｌｄ",
    "ａｂｃ１２３", "﹏﹏波浪線", "～～～"
]
WHITESPACE_TEXTS = [
    "\t製表符", "換行\n第二行", "兩行\r\n第三行", "連續   空白", "多重\n\n換行\n\n", " 開頭空白", "結尾空白 ",
    "  前後都有  ", "a\tb\tc", "x  y   z    w", "　全角空白　", " \t\n\r 混合空白 \n "
]
EDGE = [
    "", "好", "𠀀", "。", "a", " ", "  ", "\n", "｜", "s", "<s>", "|", "abc", "你好",
    "a<|user_channel|>b", "<|system|>x", "don't stop", "it's 5 o'clock", "  's  ", "word—word",
]
PUNCT = [
    "「你好」，他說。", "（測試）【結果】", "第一，第二；第三。", "Hello, world!", "word(word)word", "值：3.14。",
    "email@example.com", "https://example.com/path?q=1", "a-b_c/d", "『引號』“雙引號”", "句點.逗點,問號?",
]

CHUNKS = [
    "這是一段剛好六十個字的段落用來測試切塊邊界是否正確並且確認每一個字都能被詞彙表覆蓋住沒有任何遺漏的地方謝謝大家",
    "歡迎大家收聽今天的節目我們今天要討論的是語音合成技術的最新進展以及它在日常生活中的各種應用場景希望你們喜歡",
    "請注意這段文字包含英文 mixed English words and digits 12345 以及中文標點符號，用來測試混合語言的情況。",
    "台語的聲調變化很複雜，這一段用中文和 [台語] 標籤混合，測試六十個字以上的長句在切塊後仍然可以正確綁定。",
    "123456789012345678901234567890123456789012345678901234567890",
    "。，、；：！？「」『』（）【】《》〈〉—…·　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　",
]


def corpus():
    """(category, text) pairs; the categories name what each case is for."""
    out = []
    out += [("mandarin", t) for t in MANDARIN]
    out += [("taiwanese", t) for t in TAIWANESE]
    out += [("mixed", t) for t in MIXED]
    out += [("digits", t) for t in DIGITS]
    out += [("emoji", t) for t in EMOJI]
    out += [("combining", t) for t in COMBINING]
    out += [("fullwidth", t) for t in FULLWIDTH]
    out += [("whitespace", t) for t in WHITESPACE_TEXTS]
    out += [("edge", t) for t in EDGE]
    out += [("punct", t) for t in PUNCT]
    out += [("chunk", t) for t in CHUNKS]
    # words next to markup-free punctuation, and the prefix/suffix combinations: spaces, digits, emoji, markup
    suffixes = ["，下一句。", " 多一個空格", "123", "😀", " English", "\n換行", "（註）", "  ", "…", ".", "𠀀", " 結尾"]
    prefixes = ["開頭 ", "  ", "123", "😀", "English ", "\t", "「", "…", "𠀀", "無"]
    for t in MANDARIN[:12]:
        out += [("suffix", t + s) for s in suffixes]
    for t in MANDARIN[:8]:
        out += [("prefix", p + t) for p in prefixes]
    return out


def words_of(text):
    """Every CJK ideograph is a word; every Latin-letter / digit run (ASCII or fullwidth) is a word."""
    out = []
    start = None
    for i, c in enumerate(text):
        cp = ord(c)
        cjk = (0x3400 <= cp <= 0x4DBF or 0x4E00 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x3FFFF)
        word = (
            (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A) or (0x30 <= cp <= 0x39)      # ASCII letter or digit
            or (0xFF21 <= cp <= 0xFF3A) or (0xFF41 <= cp <= 0xFF5A) or (0xFF10 <= cp <= 0xFF19)  # fullwidth
        )
        if cjk:
            if start is not None:
                out.append([start, i]); start = None
            out.append([i, i + 1])
        elif word:
            if start is None:
                start = i
        elif start is not None:
            out.append([start, i]); start = None
    if start is not None:
        out.append([start, len(text)])
    return out


# ── the run ──


def main(argv):
    out_dir = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    repo = Path(argv[2]) if len(argv) > 2 else DEFAULT_REF
    barbet = Path(argv[3]) if len(argv) > 3 else DEFAULT_BARBET
    tokenizer_path = barbet / "tokenizer.json"

    native = Tokenizer.from_file(str(tokenizer_path))
    template = Environment(undefined=StrictUndefined).from_string((barbet / "chat_template.jinja").read_text())
    fake = type("Frontend", (), {})()
    fake.template = template
    fake.native_tokenizer = native
    bind = binding_function(repo)
    render_ids, style_ids = style_functions(repo)
    fake.render_ids = lambda messages: render_ids(fake, messages)
    fake.tmpl = template
    fake.tok = native

    cases = []
    categories = {}
    errors = {}
    for category, text in corpus():
        want = words_of(text)
        assert all(0 <= a < b <= len(text) for a, b in want), (text, want)
        enc = native.encode(template.render(messages=[{"role": "user", "content": text}],
                                            add_generation_prompt=True, bos_token="<s>", eos_token="</s>"),
                            add_special_tokens=False)
        assert len(enc.ids) == len(enc.offsets)
        case = {
            "category": category,
            "text": text,
            "prompt": template.render(messages=[{"role": "user", "content": text}],
                                      add_generation_prompt=True, bos_token="<s>", eos_token="</s>"),
            "words": want,
            "ids": enc.ids,
            "offsets": [list(o) for o in enc.offsets],
            "lm_offset": None,
            "prefix_token": None,
            "n_tokens": None,
            "tokens": None,
            "error": None,
        }
        try:
            r = bind(fake, text, [{"span": span} for span in want])
        except Exception as exc:  # the reference refuses: record which
            case["error"] = type(exc).__name__
            errors[type(exc).__name__] = errors.get(type(exc).__name__, 0) + 1
        else:
            assert len(r["words"]) == len(want)
            case["prefix_token"] = r["prefix_token"]
            case["n_tokens"] = r["n_tokens"]
            case["tokens"] = [w["token"] for w in r["words"]]
            case["lm_offset"] = case["prompt"].index(text)
        categories[category] = categories.get(category, 0) + 1
        cases.append(case)

    style_texts = [
        "",
        "語氣溫和",
        "低沉男聲",
        "活潑輕快、語速偏快、帶點笑意",
        "聲音明亮、咬字清楚、播報式語調",
        "嚴肅低沉、語速緩慢",
        "沉穩的中年男性，播報新聞的語氣。",
        "聲音溫和、說故事的語氣",
        "說話者聲音：音高偏高，音色明亮清晰，咬字清楚。說話方式：播報式語調。情緒：愉快。",
        "說話者聲音：音高中等，音色明亮清晰，咬字清楚，語速適中。說話方式：自然的敘述語氣，語調輕鬆。情緒：愉快。",
        "說話者聲音：音高偏低，音色低沉厚實，咬字清楚，語速緩慢。說話方式：沉穩的敘述語氣，語調平穩。情緒：平靜。",
        "說話者聲音：音高偏高，音色清脆，咬字清晰，語速偏快。說話方式：活潑的交談語氣，語調上揚。情緒：開心。",
        "說話者聲音：音高中等，音色溫暖，咬字清楚，語速適中。說話方式：親切的解說語氣，語調自然。情緒：溫和。",
        "說話者聲音：音高偏低，音色沙啞，咬字略鬆，語速緩慢。說話方式：說故事的語氣，語調起伏。情緒：懷舊。",
        "說話者聲音：音高中等，音色明亮，咬字清楚，語速適中。說話方式：專業的播報語氣。情緒：認真。",
        "說話者聲音：音高偏高，音色甜美，咬字清楚。說話方式：撒嬌的語氣。情緒：愉快。",
        "臺北腔，語氣溫和",
        "用宜蘭口音",
        "南部腔",
        "臺灣國語，語速中等",
        "像新聞主播",
        "像是在說悄悄話",
        "錄音室品質，乾淨清楚",
        "接近電話錄音的音質",
        "帶有輕微的背景音樂",
        "聲音很大，像在喊叫",
        "低聲細語、緩慢",
        "老人家的聲音，顫抖",
        "小朋友的聲音，活潑",
        "機器人般的語調",
        "廣播電台的 DJ 語氣",
        "教學影片的口氣",
        "有聲書的朗讀語氣",
        "遊戲角色的配音",
        "Mix 中英夾雜的口氣",
        "中文和English 混合的描述",
        "帶點 emoji 😀 的描述",
        "長度剛好、內容完整的描述，包含音高、音色、咬字、語速、說話方式與情緒。",
        "音高：低；音色：厚；語速：慢",
        "情緒：愉快；說話方式：自然",
        "  前後有空白  ",
        "喘氣聲、停頓很多",
        "描述裡有數字 123 和 English words",
        "ＡＢＣ 全形字母的描述",
        "換行\n在描述裡",
        "This is a description in English.",
    ]
    styles = []
    for d in style_texts:
        iu = fake.render_ids([{"role": "user", "content": "好"}])
        if d:
            ids = fake.render_ids([{"role": "system", "content": d}, {"role": "user", "content": "好"}])
        else:
            ids = iu  # `if description:` is false: the engine never renders the system turn (engine.py:279)
        styles.append({"description": d, "user_ids": list(iu), "ids": list(ids), "shift": len(ids) - len(iu)})

    payload = {
        "reference": REF_REV,
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "tokenizers": __import__("tokenizers").__version__,
        "categories": categories,
        "errors": errors,
        "cases": cases,
        "styles": styles,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokens.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(json.dumps(dict(cases=len(cases), styles=len(styles), categories=categories, errors=errors,
                          bytes=(out_dir / "tokens.json").stat().st_size), ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv)
