#!/usr/bin/env python3
"""The fixture of the front end: the reference's `_layout` and the front half of `_prepare`, exactly.

    tools/fixtures_frontend.py <out directory> --bundle <pack directory> [--repo <checkout>] [--barbet <release>]

`_layout` (`renderer-v5/engine.py:947-1006`) and `split_compounds` (`:426-431`) are compiled out of the reference's
`engine.py` with `ast`; `_prepare` (`:663-801`) likewise, with one injected assignment that captures the per-chunk
front-end values (`char_of`, `token`, `phones`, `tphones`, `lm_text`, the prompt ids and their shift). The pieces
`_prepare` needs that are not front-end code are the reference's own where they are pure (`parse`, `split_spans`,
`syllabify`, `unstressed`, `plan_chunk`, `sequence`, `controls`) and stubs where they are models (`self.tm`,
`conditions_v2`): no speech weight is loaded, and the timing plan is zero, so the `total`/`ticks` fields are the only
ones not comparable.

The CS front end (`renderer-v6/frontend_cs.py`) is started the way `engine.py:285-306` starts it, in-process
(`CSFrontend(spell_unknown=True)`, the serve path's setting), on a run directory built beside the output: the code is
a copy of the checkout, the assets are links into `--bundle`, and `scripts/install_assets.py` links them where the
code reads them. Every table, including the Mandarin pronounce/pron-stats tables, comes from `--bundle`: the corpus
is the corpus of that bundle and of nothing else.

The rest of the serve configuration is the reference's own: the English reader with its corpus model (`g2p=True`,
`engine.py:229`), the number head on Barbet (`engine.py:419-424`), `split_words` (`:237-239`), Barbet's states
(`:224`, the public release at `--barbet`) and the timing checkpoint (`timing_speech.pt`, `:208`). The timing plan is
the checkpoint's own and deterministic (`timing.py:161-169`: no noise, no temperature), so its integers are recorded
and comparable; the plan is a `TimingModel7`, so `lock_tempo`'s calibration runs (`engine.py:656`, tempo null).

The vocabulary is the engine's own expression (`engine.py:206`): `vocabulary_v6` over the bundle's
`base/model_config.json`, with the stressed English rows and 200 unit rows its `renderer_config.json` asks for.

    PYTHONPATH=/tmp/bm/v2/fst/venv/lib/python3.12/site-packages:/tmp/bm/v2/py-host:/tmp/bm/v2/py-pkuseg \
        /tmp/bm/venv-convert/bin/python tools/fixtures_frontend.py /tmp/bm/v2/fx/frontend \
        --bundle ~/tmp/bluemagpie-v2/torch
    (the FST/pynini/pkuseg packages come from the front-end venv's site-packages, torch from venv-convert, and
    jinja2/tokenizers from /tmp/bm/v2/py-host; `uv pip install --python /tmp/bm/v2/fst/venv/bin/python
    --target /tmp/bm/v2/py-host jinja2 tokenizers` put the last two there)

Writes `<out>/frontend.json`:

    layout  [{text, max_chars, duration, chunks: [{text, lead, first, start, spans: [{a,b}], pauses: [[pos, sec]]}]}]
            the Zig `frontend_plan.layout` comparison; byte offsets, `duration` null (a window needs the timing model)
    prepare [{text, description, rate, max_chars, chunks: [{text, prompt_ids, shift, prefix_token, units: [{symbol,
            timing, token, word_end, char_a, char_b}], spans, pauses, lead, first, start}]}]
            the whole front end, for the live test that runs `frontend.planRequest`
    raise   [{text, error}] the texts the reference refuses, by the exception's class name
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

SEED = 20261213


# ── the run directory ──


def run_dir(out: Path, repo: Path, bundle: Path, barbet: Path) -> Path:
    """The checkout's code, the bundle's assets as links, and the assets installed where the code reads them."""
    run = out / "ref"
    run.mkdir(parents=True, exist_ok=True)
    for name in ("renderer-v2", "renderer-v4", "renderer-v5", "renderer-v6", "nan", "reading", "decoder", "scripts"):
        dst = run / name
        if not dst.exists():
            shutil.copytree(repo / name, dst, ignore=shutil.ignore_patterns("__pycache__", "models", "data"))
    b = run / "bundle"
    b.mkdir(exist_ok=True)
    for sub in ("base", "tables", "third_party"):
        (b / sub).mkdir(exist_ok=True)
        for src in (bundle / sub).iterdir():
            if src.is_file() or src.is_dir():
                link = b / sub / src.name
                # A re-run replaces every link, so an older link to another bundle never survives.
                link.unlink(missing_ok=True)
                link.symlink_to(src)
    for name in ("g2p_en.pt", "number_reading_head.pt", "codec128_normalization.pt"):
        if (bundle / name).exists():
            (b / name).unlink(missing_ok=True)
            (b / name).symlink_to(bundle / name)
    (run / "assets").mkdir(exist_ok=True)
    (run / "assets" / "BlueMagpie-TTS-v2").unlink(missing_ok=True)
    (run / "assets" / "BlueMagpie-TTS-v2").symlink_to(b)
    (run / "assets" / "barbet-1b-structured-sft").unlink(missing_ok=True)
    (run / "assets" / "barbet-1b-structured-sft").symlink_to(barbet)
    os.environ["AF_BUNDLE"] = str(b)
    os.environ["AF_TEXT_LM"] = str(barbet)
    if not (run / "renderer-v6" / "models" / "cmudict.dict").exists():
        import subprocess

        subprocess.run([sys.executable, str(run / "scripts" / "install_assets.py"), "--bundle", str(b)],
                       check=True, capture_output=True)
    return run


def reference(run: Path):
    """The reference modules the compiled methods read, plus the CS front end's template and tokenizer."""
    import importlib.machinery
    import types

    for stub in ("soundfile", "soxr", "onnxruntime", "librosa"):
        if stub not in sys.modules:
            m = types.ModuleType(stub)
            m.__spec__ = importlib.machinery.ModuleSpec(stub, None)
            m.__path__ = []
            sys.modules[stub] = m
    for p in (run / "renderer-v6", run / "renderer-v5", run / "renderer-v4", run / "renderer-v2"):
        sys.path.insert(0, str(p))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import control
    import english_stress
    import english_g2p
    import frontend_cs
    import prosody
    import timing

    fe = frontend_cs.CSFrontend(spell_unknown=True)
    return dict(control=control, stress=english_stress, fe=fe,
                prosody=prosody, timing=timing)


# ── the compiled methods ──


CAPTURE = """        self._capture = dict(char_of=char_of, token=token, phones=phones, tphones=tphones, lm_text=lm_text,
                            shift_tok=shift_tok, ids=ids, words=f['words'], prefix_token=f['prefix_token'])"""


def methods(repo: Path, mods) -> dict:
    """`_layout`, `_prepare` and `split_compounds`, compiled from `engine.py` with the capture injected, plus the
    constants they close over."""
    tree = ast.parse((repo / "renderer-v5" / "engine.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Engine")
    funcs = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    prep = funcs["_prepare"]
    cap_node = ast.parse(CAPTURE.strip()).body[0]

    def splice(block) -> bool:
        for i, stmt in enumerate(block):
            if isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "s" for t in stmt.targets) and isinstance(stmt.value, ast.Call) \
                    and getattr(stmt.value.func, "id", "") == "sequence":
                block.insert(i + 1, cap_node)
                return True
        for stmt in block:
            for field, value in ast.iter_fields(stmt):
                if isinstance(value, list) and value and isinstance(value[0], ast.stmt) and splice(value):
                    return True
                if isinstance(value, ast.stmt) and hasattr(value, "body"):
                    if splice(value.body):
                        return True
        return False

    assert splice(prep.body), "the units block was not found in _prepare"

    wanted = {"LAYOUT": funcs["_layout"], "SPLIT": funcs["split_compounds"], "PREPARE": prep}
    consts = {"END_PAUSE", "END_PAUSE_NAN", "END_FADE", "END_RELEASE", "NAN_TAG", "SPOKEN", "PUNCT", "TL_MARK"}
    kbody = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = []
            for t in node.targets:
                names += [t] if isinstance(t, ast.Name) else [x for x in getattr(t, "elts", []) if isinstance(x, ast.Name)]
            if any(t.id in consts for t in names):
                kbody.append(node)
                for t in names:
                    if t.id in consts:
                        wanted[t.id] = node
    ns = {
        "np": mods["np"], "torch": mods["torch"], "re": re, "zlib": __import__("zlib"), "os": os, "sys": sys,
        "SIL": mods["timing"].SIL,
        "parse": mods["control"].parse, "split_spans": mods["control"].split_spans,
        "plan_chunk": mods["control"].plan_chunk, "syllabify": mods["prosody"].syllabify,
        "unstressed": mods["stress"].base, "sequence": mods["timing"].sequence, "controls": mods["controls"],
        "Unsupported": mods["control"].MarkupError, "conditions_v2": mods["conditions_v2"],
        "replace": mods["replace"], "with_rec": mods["with_rec"], "tail_weights": mods["tail_weights"],
        "torch": mods["torch"],
    }
    # the engine's own module-level constants (`re` is all `SPOKEN`/`PUNCT`/`TL_MARK` need)
    kns = {"re": re}
    exec(compile(ast.Module(body=kbody, type_ignores=[]), "engine.py", "exec"), kns)
    for name in consts:
        if name in kns:
            ns[name] = kns[name]
    # the reference's own fade helpers, compiled by the engine fixture's builder
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("fixtures_engine", Path(__file__).resolve().parent / "fixtures_engine.py")
    fe_mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(fe_mod)
    fns, _lock = fe_mod.engine_functions(repo)
    ns.update({k: v for k, v in fns.items() if not k.startswith("__")})
    # the functions close over each other by name; `_layout` calls `self.split_compounds` and `self._prepare`
    for key in ("SPLIT", "LAYOUT", "PREPARE"):
        exec(compile(ast.Module(body=[wanted[key]], type_ignores=[]), "engine.py", "exec"), ns)
    return ns


def vocabulary_v6(repo: Path) -> dict:
    """`model_v6.vocabulary_v6` and the tables it closes over, compiled out of the module: importing it loads
    `model_v4` and with it the speech package."""
    import english
    import english_stress

    tree = ast.parse((repo / "renderer-v6" / "model_v6.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "vocabulary_v6")
    en = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "EN_VOWELS" for t in node.targets):
            en = node
    ns = {"SYMBOLS": english.SYMBOLS, "STRESS_SYMBOLS": english_stress.STRESS_SYMBOLS}
    if en is not None:
        exec(compile(ast.Module(body=[en], type_ignores=[]), "model_v6.py", "exec"), ns)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "model_v6.py", "exec"), ns)
    ns.setdefault("EN_VOWELS", english.VOWELS)
    return ns


# ── the reference object the compiled methods run on ──


class Stub:
    """What a model would answer, for the uniforms of the front half: the timing plan (zeros) and the style
    conditions (unused shapes)."""

    class Plan:
        def plan(self, b, rate=1.0, temperature=0.0, generator=None):
            import numpy as np
            import torch

            n = b["ids"].shape[1]
            return (torch.zeros(1, n, dtype=torch.long), torch.zeros(1, n, dtype=torch.long))

    class Cond:
        hard = None
        context = None

    def __init__(self):
        import torch

        self.hard = torch.zeros(1, 1, 1)
        self.context = torch.zeros(1, 1, 1)


def build(run: Path, mods, repo: Path, bundle: Path, barbet: Path):
    import torch
    sys.path.insert(0, str(repo / "src"))

    v6 = vocabulary_v6(mods["repo"])
    base = json.loads((bundle / "base" / "model_config.json").read_text())["phone_vocabulary"]
    args = json.loads((bundle / "renderer_config.json").read_text())["args"]
    units = int(args.get("nan_units", 0))
    stress = bool(args.get("en_stress")) or units > 0
    vocab = v6["vocabulary_v6"](base, stress=stress, units=units)
    vowels = mods["prosody"].vowel_set([s for s in vocab if not s.startswith("en_")]) | {
        s for s in vocab if s.startswith("en_") and mods["stress"].base(s)[3:] in v6["EN_VOWELS"]}
    stats = json.loads((bundle / "tables" / "phone_stats.json").read_text())["phones"]
    elasticity = {p: float(min(max(stats[p][2], 0.4), 1.5)) if p in stats else 1.0 for p in vocab}
    fe = mods["fe"]

    class Ref:
        pass

    r = Ref()
    r.dev = "cpu"
    r.vocab = vocab
    r.tvocab = vocab
    r.vowels = vowels
    r.elasticity = elasticity
    r.tl_base = {}
    r.tl_ok = False
    r.tl_tag = None
    r.nan_mode = False
    r.nan_base = "zh"
    r.english = True
    r.numbers = None
    r.nan_numerals = lambda t: t
    r.lex = mods["stress"].StressLexicon()
    # The serve configuration (`engine.py:208-239`): the reader with its corpus model, split_words, and the number
    # head on Barbet, which also supplies the states the timing model and the number head read.
    from english_g2p import Reader
    r.reader = Reader(model=True)
    r.split_words = True
    r.numbers = True
    r.has_stress = True
    # The serve engine has the tempo model (`engine.py:213`: `has_tempo = isinstance(self.tm, TimingModel7)`), so a
    # request without a reference still passes through `lock_tempo`'s calibration (`:656`). Its tempo is null here.
    r.has_tempo = True
    r.tempo = None
    r.tempo_stats = None
    r.tmu = None
    r.tempo_cal = 0.075  # `engine.py:211`, `TEMPO_CAL`, with no sampled plan to damp it
    r.timing_flow = False
    r.spread = 1.0
    r.en_pauses = "keep"
    r.auto_prominence = 0.0
    r.anchor = False
    r.has_known = False
    r.rec = None
    r.tail_guidance = None
    r.prior = None
    from barbet_speech.checkpoint_adapter import load_release
    lm, tok_lm = load_release(str(barbet))
    lm.eval()
    hidden = {}

    def states(ids):
        key = tuple(int(x) for x in ids)
        if key not in hidden:
            with torch.no_grad():
                hidden[key] = lm.model(input_ids=torch.tensor([list(key)]), attention_mask=torch.ones(1, len(key), dtype=torch.long),
                                       use_cache=False, return_dict=True).last_hidden_state[0].float()
        return hidden[key]

    r.lm, r.tok, r.states = lm, tok_lm, states
    from timing_v7 import load_timing, mu_table, stats as tempo_stats, vocabulary_of
    r.tm, _tm_step = load_timing(str(bundle / "timing_speech.pt"), "cpu")
    # The timing model reads its own rows (`engine.py:210`): a phone the checkpoint lacks falls back in `_prepare`
    # (`engine.py:718`), so the two tables are kept apart.
    r.tvocab = {name: i for i, name in enumerate(vocabulary_of(r.tm))}
    r.system = Stub()
    r.cam = lambda y: None
    r.prominence = lambda phones, syl_of, d: __import__("numpy").zeros(len(phones), bool)
    r.fe_cache = {}

    def frontend(text, overrides=()):
        key = (text, json.dumps(overrides, ensure_ascii=False))
        if key not in r.fe_cache:
            r.fe_cache[key] = fe(text, overrides)
        return r.fe_cache[key]

    tmpl, tok = fe.f.template, fe.f.native_tokenizer

    def render_ids(messages):
        return tok.encode(tmpl.render(messages=messages, add_generation_prompt=True, bos_token="<s>", eos_token="</s>"),
                          add_special_tokens=False).ids

    r.frontend = frontend
    r.render_ids = render_ids

    def number_reader():
        # `Engine.number_reader` (`engine.py:419-424`); the head's path is linked by install_assets.py.
        if r.numbers is True:
            sys.path.insert(0, str(run / "reading"))
            from num_reader import NumberReader
            r.numbers = NumberReader(r) if (run / "reading" / "models" / "num_head.pt").exists() else False
        return r.numbers or None

    r.number_reader = number_reader

    def lock_tempo(ids, dur, pause, rate=1.0):
        # `Engine.lock_tempo` (`engine.py:642-660`) on a stand-in: only `tempo`, `tempo_cal`, `tempo_stats`, `tmu`.
        import types as _types
        if r.tempo_stats is None:
            from timing_v7 import mu_table, stats as _stats
            r.tempo_stats = _stats()
            r.tmu = mu_table(r.tvocab, r.tempo_stats)
        fake = _types.SimpleNamespace(tempo=None, tempo_cal=r.tempo_cal, tempo_stats=r.tempo_stats, tmu=r.tmu)
        return mods["lock_tempo"].__get__(fake)(ids, dur, pause, rate)

    r.lock_tempo = lock_tempo
    r.zh_text = lambda text: text
    r.end_ticks = lambda: None if (r.nan_mode or r.tl_tag) else int(round(0.3 * 100))
    return r


# ── the corpus ──

LAYOUT = [
    ("你好世界", 60), ("你好，世界。", 60), ("今天天氣很好，我們去公園散步吧。", 60), ("臺灣的夜市很有名，小吃種類很多。", 60),
    ("他說話的速度[快]{x1.5}，我聽不清楚。", 60), ("停頓[停]{0.8s}一下再說。", 60),
    ("這句要強調[非]{!}常重要。", 60), ("[行]{hang2 重}這個字有兩個讀音。", 60),
    ("中華民國一一三年十月十日", 60), ("abcdefghijklmnopqrstuvwxyz", 8), ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 5),
    ("我喜歡吃蘋果香蕉和橘子", 5), ("他說：「今天不上班。」", 60), ("嗯，好的！", 60),
    ("一二三四五六七八九十", 4), ("這是一段沒有任何標點的很長的中文句子用來測試切分是否正確", 6),
    ("Mixed 中文 and English words 在一起", 7), ("餒餒餒，這個字很少見。", 60),
    ("[你好]{ni3 hao3}世界", 60), ("學而時習之，不亦說乎？", 60), ("長江後浪推前浪，一代新人換舊人。", 60),
    ("請把門關上，謝謝。", 60), ("下雨了，記得帶傘。", 60), ("我們明天見。", 60),
    ("這是一部很好看的電影。", 60), ("我每天早上六點起床。", 60), ("他最喜歡的顏色是藍色。", 60),
    ("手機沒電了，怎麼辦？", 60), ("請稍等一下", 3), ("台灣大學資訊工程學系", 4),
    ("風吹過稻田，發出沙沙的聲音。", 60), ("小孩子在公園裡玩耍。", 60),
]


def _engine_method(run: Path, repo: Path):
    """`engine.Engine.lock_tempo` of the run directory's own copy, with the renderer's audio packages stubbed."""
    import types as _types
    import importlib.machinery as _mach
    for name in ("torchaudio", "torchaudio.compliance", "torchaudio.compliance.kaldi"):
        m = sys.modules.setdefault(name, _types.ModuleType(name))
        m.__spec__ = _mach.ModuleSpec(name, None)
        m.__path__ = []
    sys.modules["torchaudio"].compliance = sys.modules["torchaudio.compliance"]
    sys.modules["torchaudio.compliance"].kaldi = sys.modules["torchaudio.compliance.kaldi"]
    # By file, so the run directory's copies stay first on `sys.path`: the g2p model is read relative to its module.
    import importlib.util as _ilu
    sys.path.append(str(repo / "src"))  # `barbet_speech`, which `model_v2` imports; the run copies stay first
    spec = _ilu.spec_from_file_location("engine_ref", run / "renderer-v5" / "engine.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Engine.lock_tempo


def layout_cases(ref, run: Path, mods) -> list:
    out = []
    cases = [(t[0], t[1], None, "auto") for t in LAYOUT] + LAYOUT_TIMED
    for text, max_chars, duration, fit in cases:
        chunks, segs, _emb, _src = ref._layout(text, None, None, 0, 8, 2.5, 1.0, max_chars, "none", None, duration, fit)
        P = mods["control"].parse(text, True, None, None)
        rec = []
        for c in chunks:
            a, b = c["a"], c["b"]
            base = len(P.text[:a].encode())
            ctl = c["ctl"]
            # `_layout` keeps every span; the reference's filter on duration/rate/emphasis is `_prepare`'s.
            spans = [dict(a=len(P.text[:max(s["a"], a)].encode()) - base,
                          b=len(P.text[:min(s["b"], b)].encode()) - base) for s in ctl["spans"]]
            pauses = [[len(P.text[:max(0, p)].encode()) - base, sec] for p, sec in ctl["pauses"]]
            seg = segs[c["seg"]]
            rec.append(dict(text=c["text"], lead=ctl.get("lead"), first=bool(c["first"]),
                            start=seg["start"], seg=c["seg"], total=c.get("total"), natural=c.get("natural"),
                            spans=spans, pauses=pauses))
        out.append(dict(text=text, max_chars=max_chars, duration=duration, fit=fit,
                        segs=[{k: v for k, v in s_.items()} for s_ in segs], chunks=rec))
    return out


# A window and a fit, on the same text with and without cues (`engine.py:947-1001`). `{@0-1s}` is a cue.
LAYOUT_TIMED = [
    ("你好世界", 60, 2.5, "auto"), ("你好世界", 60, 2.5, "fill"), ("你好世界", 60, 2.5, "max"),
    ("今天天氣很好，我們去公園散步吧。", 60, 1.0, "fill"),
    ("{@0-1s}你好世界", 60, None, "auto"), ("{@0-0.6s}你好世界", 60, None, "auto"),
    ("{@0-1s}你好世界{@1-2s}再見", 60, None, "auto"),
]
PREPARE_TIMED = [
    ("你好世界", None, 2.5, "auto", 60),
    ("你好世界", None, 2.5, "fill", 60),
    ("你好世界", None, 2.5, "max", 60),
    ("{@0-1s}你好世界", None, None, "auto", 60),
    ("{@0-1s}你好世界{@1-2s}再見", None, None, "auto", 60),
]

PREPARE = [
    ("你好世界", None), ("你好，世界。", None), ("今天天氣很好，我們去公園散步吧。", None),
    ("臺灣的夜市很有名，小吃種類很多。", None), ("他說話的速度[快]{x1.5}，我聽不清楚。", None),
    ("停頓[停]{0.8s}一下再說。", None), ("這句要強調[非]{!}常重要。", None),
    ("[行]{hang2 重}這個字有兩個讀音。", None), ("[你好]{ni3 hao3}世界", None),
    ("我喜歡吃蘋果香蕉和橘子", None), ("他說：「今天不上班。」", None), ("嗯，好的！", None),
    ("中華民國一一三年十月十日", None), ("請把門關上，謝謝。", None), ("下雨了，記得帶傘。", None),
    ("hello", None), ("hello world", None), ("Hello World", None), ("the quick brown fox jumps over the lazy dog", None),
    ("I love you", None), ("openai", None), ("ChatGPT", None), ("nvidia", None), ("kubernetes", None),
    ("我先用 Python 寫一個 script", None), ("這個 API 的 latency 很高", None), ("請 install 這個 package", None),
    ("GPU 的記憶體不夠", None), ("hello 世界", None), ("這是一部很好看的電影。", "低沉的女聲"),
    ("我們明天見。", "輕快的男聲"), ("請稍等一下", "溫柔的女聲"),
    ("長江後浪推前浪，一代新人換舊人。", None), ("學而時習之，不亦說乎？", None),
    ("手機沒電了，怎麼辦？", None), ("小孩子在公園裡玩耍。", None), ("風吹過稻田，發出沙沙的聲音。", None),
    ("我最喜歡的顏色是藍色。", None), ("每天早上六點起床。", None), ("台灣大學資訊工程學系", None),
    ("abcdefghijklmnopqrstuvwxyz", None), ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", None), ("abc123", None),
    ("ok", None), ("yes no maybe", None), ("a b c d e f", None), ("x", None),
    ("你好 hello 世界 world", None), ("3.14", None), ("100%", None), ("一二三四五", None),
    ("嗯嗯嗯", None), ("哈哈哈哈哈", None), ("謝謝你", None), ("不客氣", None), ("對不起", None),
    ("沒關係", None), ("再見", None), ("早安", None), ("晚安", None), ("生日快樂", None),
    ("新年快樂", None), ("恭喜發財", None), ("紅包拿來", None), ("吃飽了嗎", None), ("我吃飽了", None),
    ("你叫什麼名字", None), ("我叫小明", None), ("這多少錢", None), ("太貴了吧", None), ("便宜一點", None),
    ("我要這個", None), ("不要那個", None), ("走吧", None), ("等一下", None), ("快一點", None),
    ("慢慢來", None), ("小心", None), ("危險", None), ("注意安全", None), ("路上小心", None),

    # English of both stress outcomes: a dictionary word whose primary stress the lexicon restates, a word the
    # cascade reads by rules (no stress row), and words the G2P reader answers for (extra / voted / split).
    ("dictionary", None), ("computer", None), ("beautiful", None), ("university", None), ("information", None),
    ("photograph", None), ("understand", None), ("development", None), ("experience", None), ("environment", None),
    ("pretrain", None), ("fine-tune", None), ("open-source", None), ("state-of-the-art", None),
    ("TensorFlow", None), ("PyTorch", None), ("JavaScript", None), ("Wi-Fi", None), ("iPhone", None),
    ("McDonald", None), ("blueprint", None), ("bookkeeper", None), ("rainbow", None), ("sunflower", None),
    ("maplestory", None), ("zzzyxw", None), ("qwerty", None), ("xyzzy", None), ("google", None),
    # multi-chunk (max_chars small): the layout split, each chunk's words, tokens and units
    ("我喜歡吃蘋果香蕉和橘子", None, 4), ("今天天氣很好，我們去公園散步吧。", None, 5),
    ("這是一部很好看的電影。", None, 3), ("台灣大學資訊工程學系", None, 4),
    ("hello world this is a long english sentence", None, 10),
    ("我先用 Python 寫一個 script 然後再 debug", None, 6),
    # every markup attribute, on a word and on a phrase
    ("這句話要念得[慢]{0.5s}一點。", None), ("[重要]{!}的事情要先說。", None),
    ("[非常]{!!}感謝你的幫忙。", None), ("請[重複]{chong2 fu4}一次。", None),
    ("這個字念[行]{hang2}。", None), ("[便當]{=飯包}很好吃。", None),
    ("[台灣]{tai2 wan1}很美。", None), ("[你]{ni3}[好]{hao3}", None),
    # punctuation and whitespace the parser folds
    ("你好！！", None), ("真的嗎？？", None), ("嗯……好吧。", None), ("一二三。四五六。", None),
    ("  前面有空白", None), ("後面有空白  ", None), ("中間    很多空白", None),
    ("《書名》與「引號」", None), ("（括號）裡的文字", None), ("3C 產品", None),
    # Mandarin phrases of one to six words
    ("早安您好", None), ("今天星期幾", None), ("現在幾點", None), ("天氣如何", None),
    ("你從哪裡來", None), ("我從台北來", None), ("這是我的名片", None), ("請多多指教", None),
    ("歡迎光臨", None), ("請問洗手間在哪裡", None), ("直走然後左轉", None), ("大概五分鐘", None),
    ("總共多少錢", None), ("可以刷卡嗎", None), ("我要結帳", None), ("謝謝惠顧", None),
    ("請慢用", None), ("味道不錯", None), ("我有點餓", None), ("一起去吃飯", None),
    ("明天見", None), ("後會有期", None), ("保持聯絡", None), ("祝你順利", None),
    ("生日快樂", None), ("恭喜恭喜", None), ("新年新希望", None), ("歲歲平安", None),
    # a description in each of the three shapes
    ("你好", ""), ("你好", "a calm male voice"), ("你好", "沉穩的男聲，語速偏慢"),
]


def prepare_cases(ref, run: Path, mods, sil) -> list:
    out = []
    cases = [(t[0], t[1], None, "auto", t[2] if len(t) > 2 else 60) for t in PREPARE] + PREPARE_TIMED
    for text, desc, duration, fit, max_chars in cases:
        try:
            chunks, segs, _emb, _src = ref._layout(text, desc, None, 0, 8, 2.5, 1.0, max_chars, "none", None, duration, fit)
        except Exception:
            continue
        recs = []
        for c in chunks:
            info, _rb, _cond, _un = ref._prepare(c["text"], desc, None, 1.0, c["ctl"], c.get("total"), "fill")
            cap = ref._capture
            P = mods["control"].parse(text, True, None, None)
            a = c["a"]
            base = len(P.text[:a].encode())
            spans = [dict(a=len(P.text[:max(s["a"], a)].encode()) - base,
                          b=len(P.text[:min(s["b"], a + len(c["text"]))].encode()) - base)
                     for s in c["ctl"]["spans"] if s.get("dur") or s.get("rate") or s.get("emph")]
            pauses = [[len(P.text[:max(0, p)].encode()) - base, sec] for p, sec in c["ctl"]["pauses"]]
            tok = [int(t) for t in cap["token"]]
            # `_prepare` ran on this chunk's own text, so its character positions are already chunk-relative.
            char_of = [(len(c["text"][:x].encode()), len(c["text"][:y].encode())) for x, y in cap["char_of"]]
            units = []
            phone_units = [u for u in info["units"] if u[0] != sil]
            for k, (sym, _dur, _stress, _ch) in enumerate(phone_units):
                units.append(dict(symbol=sym, timing=cap["tphones"][k], token=tok[k],
                                  word_end=(k + 1 == len(tok) or tok[k + 1] != tok[k]),
                                  char_a=char_of[k][0], char_b=char_of[k][1]))
            seg = segs[c["seg"]]
            recs.append(dict(ticks=int(info["ticks"]), natural_ticks=int(info["natural_ticks"]), lead_ticks=int(info["lead_ticks"]),
                             total=None if c.get("total") is None else int(c["total"]), end_ticks=ref.end_ticks(),
                             seg=int(c["seg"]),
                             text=c["text"], prompt_ids=[int(x) for x in cap["ids"]], shift=int(cap["shift_tok"]),
                             # The front end numbers its words against the user-only prompt (`frontend_cs.py:59-62`);
                             # `_prepare` moves them past the description block (`engine.py:695`, `shift_tok`) and the
                             # leading silence too (`:771`), so the recorded number is in the engine prompt's coordinates.
                             prefix_token=int(cap["prefix_token"]) + int(cap["shift_tok"]),
                             lm_text=cap["lm_text"], units=units, spans=spans, pauses=pauses,
                             lead=c["ctl"].get("lead"), first=bool(c["first"]), start=seg["start"]))
        out.append(dict(text=text, description=desc, rate=1.0, max_chars=max_chars, duration=duration, fit=fit,
                        segs=[{k: v for k, v in s_.items()} for s_ in segs], chunks=recs))
    return out


RAISES = ["", "   ", "[停]{bogus}", "hello [x]{bad=1}", "\u0000"]


def b64(text):
    import base64

    return base64.b64encode((text or "").encode("utf-8")).decode("ascii")


def write_tsv(path: Path, prepare: list) -> None:
    """One line per chunk, tab separated, so the live test reads plain slices instead of the JSON tree:
    case, case_chunks, text, description, max_chars, prompt_ids, shift, prefix_token, spans, pauses, lead, first,
    start, units, request, ticks, natural_ticks, total, end_ticks, seg, duration, fit.  `request` is the case's text as it was asked (markup included), so a case whose
    reference spans or pauses come from markup is replayed with that markup.  `units` is `symbol US timing US token US word_end US char_a US char_b` joined by `;`; a missing
    optional is empty."""
    lines = []
    for i, case in enumerate(prepare):
        for chunk in case["chunks"]:
            units = ";".join(f"{u['symbol']}\x1f{u['timing']}\x1f{u['token']}\x1f{int(u['word_end'])}\x1f{u['char_a']}\x1f{u['char_b']}"
                             for u in chunk["units"])
            spans = ";".join(f"{x['a']}:{x['b']}" for x in chunk["spans"])
            pauses = ";".join(f"{x[0]}:{x[1]}" for x in chunk["pauses"])
            lead = "" if chunk["lead"] is None else str(chunk["lead"])
            start = "" if chunk["start"] is None else repr(chunk["start"])
            total = "" if chunk["total"] is None else str(int(chunk["total"]))
            end = "" if chunk["end_ticks"] is None else str(int(chunk["end_ticks"]))
            lines.append("\t".join([str(i), str(len(case["chunks"])), b64(chunk["text"]), b64(case["description"]),
                                     str(case["max_chars"]), ",".join(str(t) for t in chunk["prompt_ids"]),
                                     str(chunk["shift"]), str(chunk["prefix_token"]), spans, pauses, lead,
                                     "1" if chunk["first"] else "0", start, units, b64(case["text"]),
                                     str(int(chunk["ticks"])), str(int(chunk["natural_ticks"])), total, end,
                                     str(int(chunk.get("seg", 0))),
                                     "" if case["duration"] is None else repr(case["duration"]), case["fit"]]))
    path.write_text("\n".join(lines) + "\n")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--bundle", type=Path, default=Path.home() / "tmp/bluemagpie-v2/torch")
    ap.add_argument("--barbet", type=Path, default=Path.home() / "tmp/bluemagpie-v2/barbet")
    ap.add_argument("--repo", type=Path, default=Path.home() / "tmp/bluemagpie-v2/repo")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run = run_dir(out, a.repo.resolve(), a.bundle.resolve(), a.barbet.resolve())

    import numpy as np
    import torch

    mods = reference(run)
    mods.update(np=np, torch=torch, repo=a.repo.resolve())
    def replace(obj, **kw):
        for k, v in kw.items():
            setattr(obj, k, v)
        return obj

    mods["replace"] = replace
    mods["conditions_v2"] = lambda system, rb: Stub()
    # gen_v5.controls only turns the unit list into tensors neither stub reads; the units are captured instead.
    mods["controls"] = lambda units, vocab, dev: {}
    mods["lock_tempo"] = _engine_method(run, a.repo.resolve())
    mods["with_rec"] = lambda cond, *rec: cond
    mods["tail_weights"] = lambda units, frames, sec: np.zeros(frames, np.float32)
    ns = methods(a.repo.resolve(), mods)
    ref = build(run, mods, a.repo.resolve(), a.bundle.resolve(), a.barbet.resolve())
    ref._layout = ns["_layout"].__get__(ref)
    ref._prepare = ns["_prepare"].__get__(ref)
    ref.split_compounds = ns["split_compounds"].__get__(ref)

    from hanziconv.charmap import simplified_charmap, traditional_charmap

    pairs, seen = [], set()
    for tc, sc in zip(traditional_charmap, simplified_charmap):
        if ord(tc) not in seen:
            seen.add(ord(tc))
            pairs.append([ord(tc), ord(sc)])
    pairs.sort()
    doc = dict(reference=dict(commit="458703a485", python=sys.version.split()[0]),
               vocab=dict(renderer=ref.vocab, timing=ref.tvocab), vowels=sorted(ref.vowels), simplify=pairs,
               vocabulary=dict(rows=len(ref.vocab), units=int(json.loads((a.bundle / "renderer_config.json").read_text())["args"].get("nan_units", 0))),
               layout=layout_cases(ref, run, mods), prepare=prepare_cases(ref, run, mods, ns["SIL"]), raises=[])
    for text in RAISES:
        try:
            ref._layout(text, None, None, 0, 8, 2.5, 1.0, 60, "none", None, None, "auto")
            doc["raises"].append(dict(text=text, error=None))
        except Exception as exc:  # the reference's own class name
            doc["raises"].append(dict(text=text, error=type(exc).__name__))
    (out / "frontend.json").write_text(json.dumps(doc, ensure_ascii=False))
    write_tsv(out / "prepare.tsv", doc["prepare"])
    (out / "raises.tsv").write_text("".join(f"{b64(r['text'])}\t{r['error'] or ''}\n" for r in doc["raises"]))
    print(f"[frontend] {len(doc['layout'])} layout cases, {len(doc['prepare'])} prepare texts, "
          f"{sum(len(c['chunks']) for c in doc['prepare'])} chunks, {len(doc['raises'])} refusals -> {out / 'frontend.json'}")

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
