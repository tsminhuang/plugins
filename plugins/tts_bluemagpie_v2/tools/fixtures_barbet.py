#!/usr/bin/env python3
"""The fixture of barbet.zig: the released Barbet run by its own runtime, prompt by prompt.

    fixtures_barbet.py <out directory>        writes barbet.json there

The weights are the release's own `model.safetensors` (OpenFormosa/barbet-1b-structured-sft at 25f6d3f1, the file
`checkpoint_adapter.py:25-36` pins), which the pack carries unchanged, so this JSON holds no weights: the live test
reads the same file through `ops.loadFile`. Every number here is the reference's own output.

`hidden` is the shipped bf16 checkpoint through the call the engine makes (renderer-v5/engine.py:268-273: one full
forward, `use_cache=False`, `.last_hidden_state[0].float()`); `hidden_f32` is the same model in f32, so a port's own
bf16 rounding can be separated from a wrong layer. The prompt strings are `chat_template.jinja` rendered by jinja2
exactly as engine.py:225,269 renders it (bos `<s>`, eos `</s>`, `add_generation_prompt=True`), and the ids are
`tokenizers`' own with `add_special_tokens=False`.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path

import jinja2
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

BARBET_COMMIT = "25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521"
V2_COMMIT = "458703a485"
# The engine's defaults for this template (renderer-v5/engine.py:225,269).
BOS, EOS = "<s>", "</s>"

# (name, system description, user text). Every case is a prompt the front end can produce; the tag cases carry the
# leading `[台語]` in the user text, which is how engine.py:693 renders a phone-path chunk.
CASES = [
    ("plain_zh", None, "你好，今天天氣真好。我們去公園散步吧。"),
    ("described", "溫暖的女聲，語速稍慢，帶一點笑意。", "歡迎收聽今天的節目，我們先來談談這座城市。"),
    ("zh_question", None, "請問最近的捷運站在哪裡？"),
    ("mixed_en", None, "我们用 Python 做 TTS，速度很快，品質也不錯。"),
    ("taigi_tag", None, "[台語] 逐家好，今仔日天氣真好。"),
    ("punctuation", None, "（驚！）「你……真的要走？」——他問。？！"),
    (
        "long_80",
        None,
        "台灣的夜市從傍晚開始熱鬧起來，攤位一攤接著一攤，空氣裡是蚵仔煎、鹽酥雞和珍珠奶茶的味道。"
        "我們一邊走一邊聊，說著明天要去哪裡玩，也想起小時候跟著家人逛夜市的樣子。"
        "The voice should stay warm and unhurried, the way a friend tells a story on a slow evening.",
    ),
    ("described_taigi", "年輕男聲，語氣輕鬆。", "[台語] 多謝逐家，後擺閣來。"),
]


def barbet_dir() -> Path:
    return Path(os.environ.get("BLUEMAGPIE_V2_BARBET_DIR", "~/tmp/bluemagpie-v2/barbet")).expanduser()


def load_runtime(folder: Path):
    """`modeling_barbet.py` as a package member, so its `from .configuration_barbet import ...` resolves."""
    pkg = types.ModuleType("barbet_release")
    pkg.__path__ = [str(folder)]
    sys.modules["barbet_release"] = pkg
    return importlib.import_module("barbet_release.modeling_barbet")


def load_model(folder: Path, modeling):
    """`load_barbet.py` without the device move: the stored dtypes stay (`A_log`/`D` f32, the rest bf16)."""
    config = modeling.BarbetForCausalLM.config_class.from_pretrained(str(folder), local_files_only=True)
    state = load_file(str(folder / "model.safetensors"), device="cpu")
    with torch.device("meta"):
        model = modeling.BarbetForCausalLM(config)
    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys or set(result.missing_keys) - {"lm_head.weight"}:
        raise ValueError(str(result))
    model.lm_head.weight = model.model.embed_tokens.weight
    census = {"torch.bfloat16": 0, "torch.float32": 0}
    for name, p in model.named_parameters():
        if name not in state or p.dtype != state[name].dtype:
            raise ValueError(f"unexpected parameter or precision: {name}")
        census[str(p.dtype)] += p.numel()
    if census != {"torch.bfloat16": 1118798760, "torch.float32": 336}:
        raise ValueError(f"checkpoint dtype census differs: {census}")
    model.requires_grad_(False).eval()
    return model


@torch.inference_mode()
def states(model, ids: list[int]) -> tuple[torch.Tensor, float]:
    """engine.py:268-273: one full forward, no cache, the first row in f32."""
    t = torch.tensor([ids], device="cpu", dtype=torch.long)
    out = model.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, return_dict=True)
    hs = out.last_hidden_state[0].float()
    return hs, float(hs.abs().max())


def main(out: Path) -> None:
    folder = barbet_dir()
    modeling = load_runtime(folder)
    template = jinja2.Environment(undefined=jinja2.StrictUndefined).from_string(
        (folder / "chat_template.jinja").read_text()
    )
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))

    cases = []
    for name, description, text in CASES:
        messages = [{"role": "user", "content": text}]
        if description:
            messages.insert(0, {"role": "system", "content": description})
        prompt = template.render(
            messages=messages, add_generation_prompt=True, bos_token=BOS, eos_token=EOS
        )
        ids = tok.encode(prompt, add_special_tokens=False).ids
        cases.append(
            dict(
                name=name,
                description=description,
                text=text,
                prompt=prompt,
                ids=ids,
                tokens=len(ids),
            )
        )
        print(f"{name:16s} {len(ids):4d} tokens")

    model = load_model(folder, modeling)

    short = sorted((c for c in cases if c["tokens"] <= 40), key=lambda c: c["tokens"])[:3]
    if len(short) != 3:
        raise SystemExit(f"need 3 prompts of <= 40 tokens for the hidden states, have {len(short)}")
    hidden = {}
    for c in short:
        hs, peak = states(model, c["ids"])
        hidden[c["name"]] = dict(ids=c["ids"], peak=peak, hidden=[[round(v, 6) for v in row] for row in hs.tolist()])
        print(f"[bf16] {c['name']:16s} h {hs.shape} peak {peak:.4f}")

    f32 = model.float()
    for c in short:
        hs, peak = states(f32, c["ids"])
        hidden[c["name"]]["hidden_f32"] = [[round(v, 6) for v in row] for row in hs.tolist()]
        hidden[c["name"]]["peak_f32"] = peak
        print(f"[f32 ] {c['name']:16s} h {hs.shape} peak {peak:.4f}")

    out.mkdir(parents=True, exist_ok=True)
    file = out / "barbet.json"
    doc = dict(
        module="barbet",
        reference=dict(
            repo=f"OpenFormosa/BlueMagpie-TTS-v2@{V2_COMMIT}",
            barbet=f"OpenFormosa/barbet-1b-structured-sft@{BARBET_COMMIT}",
            files=["renderer-v5/engine.py:225,268-273,693", "chat_template.jinja", "tokenizer.json"],
        ),
        weights="model.safetensors",
        weights_env="BLUEMAGPIE_V2_BARBET_DIR",
        seed=0,  # nothing on this path is random: real weights, one greedy-free forward
        device="cpu",
        barbet_dtype="bfloat16",
        cases=cases,
        states=hidden,
    )
    file.write_text(json.dumps(doc, ensure_ascii=False))
    print(f"wrote {file} ({file.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
