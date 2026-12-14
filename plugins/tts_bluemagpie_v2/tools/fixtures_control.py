#!/usr/bin/env python3
"""The fixture of control.zig: the reference's own answers for the deterministic text side.

    fixtures_control.py [out directory]        writes <out>/control.json (default /tmp/bm/v2/fx/control)

Every expected value is produced by OpenFormosa/BlueMagpie-TTS-v2 at 458703a485: `control.parse`,
`control.normalise_plain`, `control.split_spans`, `control.plan_chunk`, `prosody.vowel_set`, `prosody.syllabify`,
`prosody.elastic_fit`, `num_reader.NumberReader.rules`, `num_pairs.cardinal` / `digitwise`,
`mfa_frontend.integer_cardinal` / `integer_readings`, and `Engine.lock_tempo` / `Engine.zh_text` (their definitions
are read out of `engine.py` and run on a stand-in `self`; that module's own import needs the whole renderer). The three lines of `Engine._prepare` that are not a method (`engine.py:731-733` spread, `759-760` the odd
tick) are transcribed here, marked at each site. `num_reader`'s Barbet head and the segmenter are not used.

`plan_chunk` asks `prosody.elastic_fit` for a largest-remainder distribution; numpy's order among equal fractional
parts comes from its sort routine (a SIMD sort on arm64), so a tied case would not reproduce even between two numpy
builds. Every call is checked against a stable-order recomputation and the generator stops if a case depends on the
tie order. `control.zig` breaks ties by index.

    /tmp/bm/venv-convert/bin/python tools/fixtures_control.py /tmp/bm/v2/fx/control
"""

import ast
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

REF_REV = "458703a48557e323c15956ba1819e5e9877a9567"
SEED = 20261213
DEFAULT_REF = Path.home() / "tmp/bluemagpie-v2/repo"


def load_reference(repo: Path):
    sys.path.insert(0, str(repo / "renderer-v5"))
    sys.path.insert(0, str(repo / "renderer-v4"))
    sys.path.insert(0, str(repo / "renderer-v6"))
    sys.path.insert(0, str(repo / "reading"))
    import control
    import prosody
    import num_pairs
    import num_reader
    import mfa_frontend

    return control, prosody, num_pairs, num_reader, mfa_frontend


def engine_bits(repo: Path):
    """`Engine.lock_tempo`, `Engine.zh_text` and `READ_AS` taken from `renderer-v5/engine.py` as source and run
    here: importing that module needs the renderer's whole dependency set, and these three pieces are self-contained
    (`lock_tempo` reads numpy and its `self` fields only)."""
    src = (repo / "renderer-v5/engine.py").read_text()
    tree = ast.parse(src)
    want = {"lock_tempo", "zh_text"}
    defs, read_as = {}, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "READ_AS" for t in node.targets):
            read_as = ast.literal_eval(node.value)
        if isinstance(node, ast.ClassDef) and node.name == "Engine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in want:
                    defs[item.name] = item
    if set(defs) != want or read_as is None:
        raise AssertionError("renderer-v5/engine.py no longer has lock_tempo, zh_text and READ_AS")
    ns = {"np": np, "READ_AS": read_as}  # `zh_text`'s getattr default is the module global
    for name, node in defs.items():
        exec(compile(ast.Module(body=[node], type_ignores=[]), "engine.py", "exec"), ns)
    return ns["lock_tempo"], ns["zh_text"], read_as


def stable_elastic_fit(natural, elasticity, lo, hi, total):
    """`prosody.elastic_fit` with stable tie order, for the order-dependence check only."""
    natural = np.maximum(np.asarray(natural, np.float64), 1e-3)
    e = np.asarray(elasticity, np.float64)
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    f = lambda lam: np.clip(natural * np.exp(lam * e), lo, hi)
    feasible = lo.sum() <= total <= hi.sum()
    if not feasible:
        d = lo.copy() if total < lo.sum() else hi.copy()
    else:
        a, b = -20.0, 20.0
        for _ in range(80):
            m = (a + b) / 2
            a, b = (m, b) if f(m).sum() < total else (a, m)
        d = f((a + b) / 2)
    r = np.floor(d).astype(np.int64)
    r = np.clip(r, np.ceil(lo).astype(np.int64), np.floor(hi).astype(np.int64))
    if feasible and len(r):
        need = int(total - r.sum())
        frac = d - np.floor(d)
        order = np.argsort(-frac, kind="stable") if need > 0 else np.argsort(frac, kind="stable")
        k = 0
        while need != 0 and k < 10 * len(r):
            i = order[k % len(r)]
            step = 1 if need > 0 else -1
            if lo[i] <= r[i] + step <= hi[i]:
                r[i] += step
                need -= step
            k += 1
        feasible = need == 0
    else:
        feasible = bool(feasible) and len(r) == 0 and total == 0
    return r, feasible


def install_tie_check(control):
    orig = control.elastic_fit

    def checked(natural, elasticity, lo, hi, total):
        got = orig(natural, elasticity, lo, hi, total)
        want = stable_elastic_fit(natural, elasticity, lo, hi, total)
        if not (np.array_equal(got[0], want[0]) and bool(got[1]) == bool(want[1])):
            raise AssertionError(
                "elastic_fit depends on numpy's tie order: natural=%r lo=%r hi=%r total=%r"
                % (np.asarray(natural).tolist(), np.asarray(lo).tolist(), np.asarray(hi).tolist(), total)
            )
        return got

    control.elastic_fit = checked


# ── markup ──

CODES = (
    ('"]"', "must_close"),
    ("empty [] span", "empty_span"),
    ("a standalone", "standalone"),
    ('"["', "unclosed"),
    ("cue times", "cue_times"),
    ("pronunciation spans", "pron_overlap"),
    ("unknown attribute", "unknown_attr"),
    ("no Tâi-lô", "no_tailo"),
    ("bad duration", "bad_duration"),
    ("Latin letters", "latin"),
)


def code_of(message):
    for prefix, code in CODES:
        if message.startswith(prefix):
            return code
    raise AssertionError("unmapped MarkupError: %r" % message)


def rewrite(t):
    """The fixture's `rewrite` hook: one space after each full stop, so offsets move."""
    return t.replace("。", "。 ")


def parse_cases(control, num_reader):
    out = []
    rules = num_reader.NumberReader.rules
    for raw, latin, pre, rw in MARKUP:
        kw = dict(latin=latin)
        if pre:
            kw["pre"] = rules
        if rw:
            kw["rewrite"] = rewrite
        case = dict(raw=raw, latin=latin, pre=pre, rewrite=rw)
        try:
            P = control.parse(raw, **kw)
        except control.MarkupError as e:
            case["error"] = dict(code=code_of(str(e)), message=str(e))
            out.append(case)
            continue
        case["text"] = P.text
        case["spans"] = [
            dict(
                a=s["a"],
                b=s["b"],
                dur=s["dur"],
                rate=s["rate"],
                emph=s["emph"],
                pron=s["pron"],
                say=s.get("say"),
                tl=s.get("tl"),
            )
            for s in P.spans
        ]
        case["pauses"] = [[p, t] for p, t in P.pauses]
        case["anchors"] = [[p, a, b] for p, a, b in P.anchors]
        out.append(case)
    return out


def normalise_cases(control, texts):
    out = []
    for text, latin in texts:
        case = dict(text=text, latin=latin)
        try:
            case["out"] = control.normalise_plain(text, latin)
        except control.MarkupError as e:
            case["error"] = dict(code=code_of(str(e)), message=str(e))
        out.append(case)
    return out


def split_cases(control, cases):
    out = []
    for text, max_chars, hard, protect in cases:
        r = control.split_spans(text, max_chars, hard, protect)
        out.append(dict(text=text, max_chars=max_chars, hard=list(hard), protect=[list(p) for p in protect],
                        out=[list(x) for x in r]))
    return out


# ── prosody ──

def syllabify_cases(prosody, cases):
    out = []
    for vocab, phones in cases:
        vowels = prosody.vowel_set(vocab)
        idx = prosody.syllabify(phones, vowels)
        out.append(dict(vocab=vocab, phones=phones, out=[int(x) for x in idx]))
    return out


def elastic_cases(prosody, cases):
    out = []
    for natural, elasticity, lo, hi, total in cases:
        d, ok = prosody.elastic_fit(natural, elasticity, lo, hi, total)
        out.append(dict(natural=list(map(float, natural)), elasticity=list(map(float, elasticity)),
                        lo=list(map(float, lo)), hi=list(map(float, hi)), total=total,
                        d=[int(x) for x in d], feasible=bool(ok)))
    return out


# ── the plan ──

def plan_cases(control, cases):
    out = []
    for c in cases:
        d, p, stress, rep = control.plan_chunk(
            list(range(len(c["natural"]))), None, c["natural"], c["pause"], c["elasticity"],
            c["spans"], c["pauses"], c["punct_after"], c["total"], c["fit"], c["edge"], c["tail"],
        )
        case = dict(c)
        case["dur"] = [int(x) for x in d]
        case["pause_out"] = [int(x) for x in p]
        case["stress"] = [int(x) for x in stress]
        case["natural_ticks"] = float(rep["natural_ticks"])
        case["ticks"] = int(rep["ticks"])
        case["infeasible"] = rep["infeasible"]
        out.append(case)
    return out


# ── numbers ──

def number_cases(num_pairs, num_reader, mfa):
    rules_out = []
    for text in RULE_TEXTS:
        rules_out.append(dict(inp=text, out=num_reader.NumberReader.rules(text)))

    cardinal = []
    for n in CARDINALS:
        for liang in (True, False):
            cardinal.append(dict(n=n, liang=liang, out=num_pairs.cardinal(n, liang)))

    digitwise = []
    for s in ["二零二二", "兩百", "一百零五", "〇", "123", "", "二萬", "十"]:
        digitwise.append(dict(inp=s, out=num_pairs.digitwise(s)))

    ints = []
    for n in CARDINALS + [1000000000000, -1]:
        case = dict(n=n)
        try:
            case["out"] = mfa.integer_cardinal(n)
        except mfa.UnsupportedInput as e:
            case["error"] = dict(code="cardinal_bound", message=str(e))
        ints.append(case)

    readings = []
    for lit in ["0", "2", "10", "105", "200", "2022", "007", "000", "123456789012",
                "1234567890123", "１１"]:
        case = dict(literal=lit)
        try:
            case["out"] = [dict(kind=r["kind"], verbalization=r["verbalization"])
                           for r in mfa.integer_readings(lit)]
        except mfa.UnsupportedInput as e:
            code = "digits_bound" if str(e).startswith("integer_outside") else "digits_not_decimal"
            case["error"] = dict(code=code, message=str(e))
        except ValueError as e:
            case["error"] = dict(code="digits_not_decimal", message=str(e))
        readings.append(case)

    return dict(rules=rules_out, cardinal=cardinal, digitwise=digitwise,
                integer_cardinal=ints, readings=readings)


RULE_TEXTS = [
    "2,118", "12,345,678", "1,234,567", "1,23", "1,2345", "1,234,56",
    "3:30", "9:05", "23:59", "3:00", "3:5", "25:00", "123:45", "03:07", "12：05", "7:60",
    "11/16", "1/3", "2/3", "12/31", "13/40", "1/3日", "11/16日", "0/3", "1/11", "5/5號", "1/3 日",
    "3-5", "3~5", "3～5", "13-5", "1-2-3", "3 - 5", "1.5-2", "a3-5",
    "3:30 到 5:00", "2,118 元的 1/3", "9:05，11/16，3-5",
    "3:30.5", "1/3.5", "9:05.0", "1/2.5", "3:30:45", "12:05x",
    "2022年", "0.5", "12.5%", "3.5", "沒有數字", "",
]

CARDINALS = [0, 1, 2, 3, 4, 5, 10, 11, 15, 20, 21, 100, 101, 105, 110, 200, 201, 250, 999,
             1000, 1001, 1010, 1100, 2000, 1234, 5070, 10000, 10001, 10010, 10100, 20000, 25000,
             100000, 100001, 100100, 101000, 1000000, 1000001, 1000100, 21180000, 100000000,
             100000001, 200000000, 123456789, 999999999999]


# ── engine.py methods ──

def tempo_cases(lock_tempo_fn, rng):
    out = []
    for tempo, rate, cal, tau, pi, tmu, ids, dur, pause in TEMPO_CASES:
        self = type("Self", (), {})()
        self.tempo = None if tempo is None else np.asarray([tempo], np.float64)
        self.tempo_cal = cal
        self.tempo_stats = dict(tau=np.asarray(tau, np.float64), pi=np.asarray(pi, np.float64))
        self.tmu = np.asarray(tmu, np.float64)
        d, p = lock_tempo_fn(self, np.asarray(ids, np.int64), np.asarray(dur, np.int64),
                             np.asarray(pause, np.int64), rate)
        out.append(dict(ids=ids, dur=dur, pause=pause, rate=rate, tempo=tempo, cal=cal, tau=tau, pi=pi,
                        tmu=tmu, dur_out=[int(x) for x in d], pause_out=[int(x) for x in p]))
    return out


def spread_cases(rng):
    out = []
    for dur, ids, tmu, s in SPREAD_CASES:
        # engine.py:731-733, the block of `_prepare`, with the self fields it reads.
        d = np.asarray(dur, np.int64)
        ix = np.arange(1, len(d))
        mu = np.asarray(tmu, np.float64)[np.asarray(ids, np.int64)[ix]]
        r = np.log(np.maximum(d[ix], 1.0)) - mu
        x = np.exp(mu + r.mean() + s * (r - r.mean()))
        dur2 = d.copy()
        dur2[ix] = np.clip(np.round(x * d[ix].sum() / x.sum()), 2, 80)
        out.append(dict(dur=dur, ids=ids, tmu=tmu, s=s, out=[int(v) for v in dur2]))
    return out


def odd_tick_cases(control, rng):
    out = []
    for dur, pause in ODD_TICK_CASES:
        d = np.asarray(dur, np.int64)
        p = np.asarray(pause, np.int64).copy()
        if (d.sum() + p.sum()) % 2:  # engine.py:759-760
            p[-1] += 1
        out.append(dict(dur=dur, pause=pause, out=[int(v) for v in p]))
    return out


TEMPO_CASES = [
    # tempo None: only the calibration and the rate.
    (None, 1.0, 0.075, [0, 0], [0, 0], [0.0], [0, 1, 2, 3, 0, 1], [0, 20, 30, 15, 8, 40], [5, 0, 12, 0, 0, 0, 30]),
    (None, 1.3, 0.0, [0, 0], [0, 0], [0.0], [0, 1, 2, 2, 1, 0], [0, 12, 24, 9, 6, 18], [0, 0, 20, 0, 0, 0, 0]),
    # a requested tempo: the check moves tau and pi, then the rate divides.
    ((0.5, 0.1), 1.0, 0.075, [0.0, 2.0], [0.10, 0.20],
     [3.1, 2.8, 3.3, 3.0, 3.2, 2.9], [0, 1, 2, 3, 4, 5], [0, 20, 30, 15, 8, 40], [5, 0, 12, 0, 0, 0, 30]),
    ((-0.8, 0.0), 1.1, 0.075, [0.0, 2.0], [0.10, 0.20],
     [3.1, 2.8, 3.3, 3.0, 3.2, 2.9], [0, 1, 2, 2, 1, 0], [0, 12, 24, 9, 6, 18], [0, 0, 20, 0, 0, 0, 0]),
    ((2.0, -0.3), 1.0, 0.075, [0.1, 1.5], [0.05, 0.30],
     [3.0, 3.0, 3.0, 3.0, 3.0, 3.0], [0, 0, 1, 1, 2, 2], [0, 10, 10, 10, 10, 10], [0, 15, 0, 25, 0, 0, 10]),
]

SPREAD_CASES = [
    ([0, 20, 30, 15, 8, 40], [0, 1, 2, 3, 4, 5], [3.1, 2.8, 3.3, 3.0, 3.2, 2.9], 1.3),
    ([0, 12, 24, 9, 6, 18], [0, 2, 1, 0, 2, 1], [3.1, 2.8, 3.3, 3.0, 3.2, 2.9], 0.7),
    ([0, 10, 10, 10, 10], [0, 1, 1, 2, 2], [3.0, 3.0, 3.0], 1.0),
]

ODD_TICK_CASES = [
    ([5, 7, 3], [3, 0, 0, 0]),
    ([4, 6, 2], [2, 0, 0, 4]),
    ([1], [1, 1]),
]


def zh_text_cases(zh_text_fn, read_as):
    out = []
    for text, keep in [("唸書", []), ("唸書", [[0, 1]]), ("他說唸書", [[0, 2]]),
                       ("念書", []), ("唸唸", [[1, 2]]), ("沒有", [])]:
        self = type("Self", (), {})()
        self.read_as = read_as
        got = zh_text_fn(self, text, keep)
        out.append(dict(text=text, keep=keep, out=got))
    return out


# ── the corpus ──

MARKUP = [
    # plain text
    ("你好世界", False, False, False),
    ("今天天氣很好。", False, False, False),
    ("他說\n好。", False, False, False),
    # percentages and decimals
    ("折扣 12.5%", False, False, False),
    ("折扣 12.5％", False, False, False),
    ("漲 12%", False, False, False),
    ("漲 12 %", False, False, False),
    ("3.5", False, False, False),
    ("12.5% 與 3%", False, False, False),
    ("1.2.3", False, False, False),
    ("0.5%", False, False, False),
    ("3.5% off", False, False, False),
    ("Hello 你好", False, False, False),
    ("Hello 你好", True, False, False),
    ("e-mail", True, False, False),
    # exact durations
    ("[文字]{1.5s}", False, False, False),
    ("前[文字]{0.5s}後", False, False, False),
    ("[文字]{2s}", False, False, False),
    ("[一]{1.5s}[二]{2.5s}", False, False, False),
    # rates
    ("[文字]{x1.3}", False, False, False),
    ("[文字]{x0.8}", False, False, False),
    ("[文字]{x0.3}", False, False, False),
    ("[文字]{x3}", False, False, False),
    # emphasis, every spelling
    ("[字]{重}", False, False, False),
    ("[字]{!}", False, False, False),
    ("[字]{！}", False, False, False),
    ("[字]{emph}", False, False, False),
    ("[字]{重重}", False, False, False),
    ("[字]{!!}", False, False, False),
    ("[字]{！！}", False, False, False),
    ("[字]{emph2}", False, False, False),
    ("[字]{重}與[字]{重重}", False, False, False),
    # readings
    ("[行]{hang2}", False, False, False),
    ("[銀行]{yin2 hang2}", False, False, False),
    ("[女]{nü3}", False, False, False),
    ("[女]{nu:3}", False, False, False),
    ("[行]{ㄏㄤˊ}", False, False, False),
    ("[行]{ㄏㄤ}", False, False, False),
    ("[行]{ㄏㄤˊ 重}", False, False, False),
    ("[銀行]{yin2 hang2，重}", False, False, False),
    ("[銀行]{yin2 hang2,emph2}", False, False, False),
    # Tâi-lô
    ("[多謝]{台:to-siā}", False, False, False),
    ("[多謝]{臺:to-siā}", False, False, False),
    ("[多謝]{台羅:to-siā}", False, False, False),
    ("[多謝]{臺羅:to-siā}", False, False, False),
    ("[多謝]{tl:to1-sia7}", False, False, False),
    ("[多謝]{tl：to1-sia7}", False, False, False),
    ("[逐家]{台:ta̍k-ke，hó}", False, False, False),
    ("[逐家]{台:ta̍k-ke hó}", False, False, False),
    ("[逐家]{台:ta̍k-ke 重}", False, False, False),
    ("[便當]{=飯包}", False, False, False),
    ("[便當]{台:pian-tong =便當}", False, False, False),
    # pauses, cues
    ("前{0.5s}後", False, False, False),
    ("前{@3.2s}後", False, False, False),
    ("前{@3.2-5.0s}後", False, False, False),
    ("{@1s}一{@2s}二{@2.5-4s}三", False, False, False),
    ("{0.5s}開始", False, False, False),
    ("[一]{1s}{0.3s}[二]{x1.2}{@4s}[三]", False, False, False),
    # nesting and adjacency
    ("[外[內]{1s}]{x1.2}", False, False, False),
    ("[外[內]{重}]{x1.2}", False, False, False),
    ("[一]{重}[二]{重重}", False, False, False),
    ("[一]{重}中間[二]{1s}後", False, False, False),
    ("[外[內[深]{x1.1}]{重}]{1s}", False, False, False),
    # attribute spacing
    ("[字]{ hang2 }", False, False, False),
    ("[字]{}", False, False, False),
    ("[字]{1.5s 重}", False, False, False),
    ("[字]{1.5s，重}", False, False, False),
    # numbers through pre
    ("他說 3:30 見", False, True, False),
    ("[他]{重}說 11/16 見", False, True, False),
    ("2,118 元", False, True, False),
    ("1/3 的 人", False, True, False),
    ("3-5 個", False, True, False),
    ("9:05", False, True, False),
    ("23:59", False, True, False),
    ("25:00", False, True, False),
    ("1/3日", False, True, False),
    ("13/40", False, True, False),
    ("折扣 12.5%", False, True, False),
    # rewrite moves offsets
    ("好。[字]{重}再見。", False, False, True),
    ("[字]{1s}。{0.5s}後", False, False, True),
    ("他說 3:30。[他]{重}", False, True, True),
    # errors
    ("]", False, False, False),
    ("a]", False, False, False),
    ("[a]", False, False, False),
    ("[字]{", False, False, False),
    ("[]{}", False, False, False),
    ("[文字", False, False, False),
    ("[字{重}", False, False, False),
    ("{3.2-5.0s}", False, False, False),
    ("{abc}", False, False, False),
    ("{}", False, False, False),
    ("[@1s]", False, False, False),
    ("[字]{bogus}", False, False, False),
    ("[字]{1.5s 重 bogus}", False, False, False),
    ("[字]{台：}", False, False, False),
    ("[字]{0s}", False, False, False),
    ("[字]{1.5S}", False, False, False),
    ("[字]{x0.2}", False, False, False),
    ("[字]{x3.1}", False, False, False),
    ("[字]{x}", False, False, False),
    ("[字]{=}", False, False, False),
    ("{@1s}一{@1s}二", False, False, False),
    ("{@2s}一{@1s}二", False, False, False),
    ("{@1s}一{@1-1s}二", False, False, False),
    ("[外[內]{hang2}]{yin2}", False, False, False),
    ("拉丁 Latin", False, False, False),
    ("[字]{x1.5}]", False, False, False),
    ("[字]{1s}{b}", False, False, False),
    ("[唸]{dian4}", False, False, False),
    ("[字]{１.５s}", False, False, False),
    ("前{１.５s}後", False, False, False),
    ("前{@１.５s}後", False, False, False),
    ("[字]{x１.２}", False, False, False),
    ("１２.５", False, False, False),
    ("１２.５%", False, False, False),
    ("１２%", False, False, False),
    # more plain texts
    ("早安。", False, False, False),
    ("一，二、三；四：五！六？", False, False, False),
    ("123", False, False, False),
    ("abc", True, False, False),
    ("ABC def", True, False, False),
    ("Mixed 中文 and English", True, False, False),
    ("123.456", False, False, False),
    ("0.0%", False, False, False),
    ("100%", False, False, False),
    ("１２３.４５６", False, False, False),
    ("一整段沒有任何標點的文字", False, False, False),
    # exact durations near the bounds
    ("[字]{0.01s}", False, False, False),
    ("[字]{99s}", False, False, False),
    ("[字]{1s}", False, False, False),
    ("[字]{1.s}", False, False, False),
    ("[字]{.5s}", False, False, False),
    # rates near the bounds
    ("[字]{x0.5}", False, False, False),
    ("[字]{x2}", False, False, False),
    ("[字]{x1}", False, False, False),
    ("[字]{x01.2}", False, False, False),
    # pronunciations with several tokens and odd ones
    ("[行]{hang2, xing2}", False, False, False),
    ("[女]{nv3}", False, False, False),
    ("[女]{nü3:}", False, False, False),
    ("[行]{ㄏㄤˊㄏㄤˊ}", False, False, False),
    ("[行]{hang2 hang2 hang2}", False, False, False),
    ("[行]{Hang2}", False, False, False),
    ("[行]{hang6}", False, False, False),
    # Tâi-lô edge forms
    ("[台語]{台:tai5-gi2}", False, False, False),
    ("[食飯]{台:tsia̍h-pn̄g，好}", False, False, False),
    ("[好]{tl:}", False, False, False),
    ("[好]{台: 重}", False, False, False),
    ("[好]{台：hó 1.5s}", False, False, False),
    ("[好]{台：hó x1.2}", False, False, False),
    ("[好]{台：hó =好}", False, False, False),
    # cues and pauses next to each other
    ("{0.5s}{0.5s}好", False, False, False),
    ("{@1s}{0.2s}好{@2s}", False, False, False),
    ("{@1.5s}好{@1.5-3s}", False, False, False),
    ("好{@9.99s}", False, False, False),
    ("好{0s}", False, False, False),
    # nesting and attribute mixing
    ("[外[內]{1s 重}]{x1.5}", False, False, False),
    ("[口[內]{台:hó}]{重}", False, False, False),
    ("[口[文字]{hang2}]{1s}", False, False, False),
    ("[[字]]", False, False, False),
    ("[字]]", False, False, False),
    # more errors
    ("[字{重}}]", False, False, False),
    ("[[a]{1s}", False, False, False),
    ("{@}x", False, False, False),
    ("{@1}x", False, False, False),
    ("{1-2s}", False, False, False),
    ("{@1-2}x", False, False, False),
    ("[字]{1.5s}{@2s}{@1s}", False, False, False),
    ("[字]{台：hó}[字]{台：hó}", False, False, False),
    ("[字]{hang2}[字]{hang2}", False, False, False),
    ("[外[內]{hang2}]{1s}", False, False, False),
    ("[外[內]{台：hó}]{hang2}", False, False, False),
    ('"quoted"', False, False, False),
    ("😊😊", False, False, False),
]

NORMALISE = [
    ("12.5%", False), ("12.5％", False), ("12%", False), ("12 %", False), ("3.5", False),
    ("1.2.3", False), ("12.5% 與 3%", False), ("3.5% off", False), ("文字\n一行", False), ("\n\n", False),
    ("Hello", False), ("Hello", True), ("a1.5b", True), ("99.9%", False), ("0.5", False), ("", False),
    ("3.", False), (".5", False), ("3.5.7", False), ("１２３", False),
]

SPLITS = [
    ("１２３。４５６", 3, [], []),
    ("。".join(["一二三四五六七八九十"] * 8), 60, [], []),
    ("一二三四五六七八九十，" * 7, 30, [], []),
    ("短句。長句" * 12, 20, [], []),
    ("甲" * 25 + "。" + "乙" * 25, 12, [], []),
    ("開場" + "字" * 70, 60, [8], []),
    ("字" * 70, 60, [10, 20, 30], []),
    ("字" * 70, 60, [10, 20, 30], [[25, 55]]),
    ("。".join(["啊"] * 15), 10, [], [[3, 9]]),
    ("沒有可說的…", 60, [], []),
    ("abc123。你好", 4, [], []),
    ("一二三。四五六。七八九。", 6, [4, 8], []),
]

SYLLABLES = [
    (["<silence>", "t˥", "a˥", "n", "i˧˥", "k", "ŋ", "ɻ", "s", "o˥", "u˥", "ə˥", "a", "n˥", "ai˥"],
     ["<silence>", "t˥", "a˥", "n", "<silence>", "s", "i˧˥"]),
    (["<silence>", "a˥", "n", "t", "a˥", "ŋ", "a˥", "ɻ", "a˥"], ["a˥", "n", "t", "a˥"]),
    (["<silence>", "a˥", "n", "t", "a˥", "ŋ", "a˥", "ɻ", "a˥"], ["a˥", "ŋ", "a˥"]),
    (["<silence>", "a˥", "n", "t", "a˥", "ŋ", "a˥", "ɻ", "a˥"], ["a˥", "ɻ", "a˥"]),
    (["<silence>", "a˥", "n", "t", "a˥", "ŋ", "a˥", "ɻ", "a˥"], ["a˥", "n", "a˥"]),
    (["<silence>", "s", "<silence>"], ["<silence>", "s", "<silence>"]),
    (["<silence>", "s", "s"], ["s", "s"]),
    (["<silence>", "a˥", "i˧˥", "n"], ["a˥", "i˧˥", "n"]),
    (["<silence>", "k", "u˥", "ai˥", "ə˥"], ["k", "u˥", "ai˥", "ə˥"]),
    (["<silence>", "n˥", "a"], ["n˥", "a"]),
    (["<silence>", "a˥", "<silence>", "a˥"], ["<silence>", "a˥", "<silence>", "a˥"]),
]

ELASTICS = [
    ([20, 30, 15, 8], [1.0, 0.8, 1.2, 0.5], [2, 2, 2, 2], [80, 120, 60, 32], 73),
    ([20, 30, 15, 8], [1.0, 0.8, 1.2, 0.5], [2, 2, 2, 2], [80, 120, 60, 32], 200),
    ([20, 30, 15, 8], [1.0, 0.8, 1.2, 0.5], [2, 2, 2, 2], [80, 120, 60, 32], 40),
    ([20, 30, 15, 8], [1.0, 0.8, 1.2, 0.5], [2, 2, 2, 2], [80, 120, 60, 32], 500),
    ([11, 12, 13], [1.0, 1.0, 1.0], [2, 2, 2], [44, 48, 52], 40),
    ([5, 5, 5], [0.4, 0.9, 1.5], [2, 2, 2], [20, 20, 20], 12),
    ([5, 5, 5], [0.4, 0.9, 1.5], [2, 2, 2], [20, 20, 20], 9),
    ([7, 9, 11, 13], [0.6, 0.7, 1.4, 1.1], [1, 1, 1, 1], [28, 36, 44, 52], 45),
    ([3, 4], [1.0, 1.0], [1, 1], [12, 16], 7),
    ([1, 1, 1, 1], [1.0, 1.0, 1.0, 1.0], [1, 1, 1, 1], [4, 4, 4, 4], 9),
]


def plan_corpus(rng):
    cases = []

    def case(natural, pause, elasticity, spans=(), pauses=(), punct=None, total=None, fit="fill", edge=3, tail=None):
        if punct is None:
            punct = [False] * len(natural)
        cases.append(dict(natural=list(map(float, natural)), pause=list(map(float, pause)),
                          elasticity=list(map(float, elasticity)),
                          spans=[dict(idx=list(s[0]), dur=s[1], rate=s[2], emph=s[3] or 0) for s in spans],
                          pauses=[list(p) for p in pauses], punct_after=list(punct),
                          total=total, fit=fit, edge=edge, tail=tail))

    nat = [20, 30, 15, 8, 12, 25, 9, 18]
    pause = [5, 0, 12, 0, 0, 20, 0, 0, 30]
    elast = [1.0, 0.8, 1.2, 0.5, 0.9, 1.1, 0.6, 1.4]
    case(nat, pause, elast)
    case(nat, pause, elast, spans=[((1, 2, 3), None, None, 1)])
    case(nat, pause, elast, spans=[((0, 1, 2), None, None, 2)])
    case(nat, pause, elast, spans=[((4, 5), None, 1.3, None)])
    case(nat, pause, elast, spans=[((4, 5), None, 0.7, 1)])
    case(nat, pause, elast, spans=[((0, 1, 2, 3), 1.0, None, None)])
    case(nat, pause, elast, spans=[((0, 1, 2, 3), 0.6, None, None)])
    case(nat, pause, elast, spans=[((2, 3), 0.3, None, None)])
    case(nat, pause, elast, spans=[((0, 1, 2), 0.4, None, 1), ((4, 5, 6), None, 1.2, 2)])
    case(nat, pause, elast, spans=[((0, 1, 2, 3), 1.2, None, None), ((1, 2), 0.5, None, None)])
    case(nat, pause, elast, pauses=[(-1, 3), (3, 40)], tail=30)
    case(nat, pause, elast, pauses=[(7, 50)], tail=25)
    case(nat, pause, elast, total=200)
    case(nat, pause, elast, total=200, fit="max")
    case(nat, pause, elast, total=120)
    case(nat, pause, elast, total=400)
    case(nat, pause, elast, total=60)
    case(nat, pause, elast, total=264)
    case(nat, pause, elast, total=264, fit="max")
    case(nat, pause, elast, spans=[((1, 2, 3), 0.8, None, None)], total=264)
    case(nat, pause, elast, spans=[((1, 2, 3), 0.8, None, None)], total=None, tail=30)
    case(nat, pause, elast, total=200, edge=10)
    case(nat, pause, elast, pauses=[(-1, 3)], total=200)
    case(nat, pause, elast, punct=[False, True, False, True, False, False, True, False], total=320)
    case(nat, pause, elast, spans=[((0, 1, 2, 3), None, None, 1), ((5, 6), None, None, 2)], total=300)
    case([2, 2, 2], [0, 3, 3, 3], [1.0, 1.0, 1.0])
    case([80, 80], [2, 0, 0], [1.0, 1.0])
    case([3], [1, 0], [1.0], total=100, tail=20)
    case([20, 30, 15], [0, 100, 150, 40], [1.0, 1.0, 1.0], total=500)
    case([20, 30, 15], [0, 100, 150, 40], [1.0, 1.0, 1.0], total=150)
    case([20, 30, 15], [0, 100, 150, 40], [1.0, 1.0, 1.0], total=150, fit="max")
    return cases


def main(out: Path) -> None:
    repo = Path(os.environ.get("BLUEMAGPIE_V2_REF", DEFAULT_REF))
    control, prosody, num_pairs, num_reader, mfa = load_reference(repo)
    lock_tempo_fn, zh_text_fn, read_as = engine_bits(repo)
    install_tie_check(control)
    rng = random.Random(SEED)

    fixture = {
        "module": "control",
        "reference": "OpenFormosa/BlueMagpie-TTS-v2@" + REF_REV,
        "seed": SEED,
        "normalise": normalise_cases(control, NORMALISE),
        "parse": parse_cases(control, num_reader),
        "split": split_cases(control, SPLITS),
        "syllabify": syllabify_cases(prosody, SYLLABLES),
        "elastic": elastic_cases(prosody, ELASTICS),
        "plan": plan_cases(control, plan_corpus(rng)),
        "numbers": number_cases(num_pairs, num_reader, mfa),
        "tempo": tempo_cases(lock_tempo_fn, rng),
        "spread": spread_cases(rng),
        "odd_tick": odd_tick_cases(control, rng),
        "zh_text": zh_text_cases(zh_text_fn, read_as),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / "control.json"
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n")
    print("wrote %s (%d parse cases, %.1f KiB)" % (path, len(fixture["parse"]), path.stat().st_size / 1024))


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/bm/v2/fx/control"))
