#!/usr/bin/env python3
"""The fixture of engine.zig: the reference's render path from a chunk's units to the watermarked 16 kHz waveform.

    tools/fixtures_engine.py <out directory> [--repo <BlueMagpie-TTS-v2 checkout>] [--barbet <fixture>]

The speech bundle is gated, so every model is the reference class with seeded random weights at a small geometry
that the plugin's modules accept (condition width 32, score depth 2, flow width 64 depth 1, timing d 32 layers 1,
voice prior width 64 depth 2, decoder dim 32 / inter 64 / 1 + 1 blocks; the watermark generator is the real public
AudioSeal checkpoint, because `watermark.zig` is already tested against it and a random one would not be the
reference's waveform). Barbet is not in the file: the frozen states come from the recorded run
`/tmp/bm/v2/fx/barbet/barbet.json` (its `hidden` rows: the shipped bf16 model's f32 output), so the reference
composition here and the engine's run start from identical states.

Every number is the reference's own code at `458703a485`:

    timing.sequence / TimingFlow (overridden only where it draws)     renderer-v5/timing.py, renderer-v6/timing_flow.py
    Engine.lock_tempo (its source, compiled alone)                    renderer-v5/engine.py:642-661
    control.plan_chunk                                                renderer-v5/control.py:149-212
    gen_v5.controls                                                   renderer-v5/gen_v5.py:37-48
    SpeechSystem.conditions + model_v2.conditions_v2                  renderer-v2/model_v2.py:158-161
    Engine.set_rec('pristine') + model_v6.with_rec                    renderer-v5/engine.py:94,254-266, renderer-v6/model_v6.py:60-65
    fast_flow.sample                                                  renderer-v5/fast_flow.py:58-86
    Engine.decode, end_fade_ticks, fade_end, tail_weights, end_ticks   renderer-v5/engine.py:122-155,308-311,437-442
    VoicePrior.sample (noise injected)                                renderer-v5/voice_prior.py:60-73
    CausalVocosDecoder                                                decoder/model.py:68-96
    AudioSeal.get_watermark                                           renderer-v5/watermark.py:31-48

The noise is the Zig generator's stream, mirrored here bit for bit (`engine_plan.zig`): PCG64 XSL RR 128/64 seeded
through SplitMix64, normal by Box-Muller from two 53-bit uniforms. The reference sampler consumes exactly those
tensors, so the live test compares the engine's draws with the same numbers the reference ran on.

    BLUEMAGPIE_V2_ENGINE_FIXTURE=<out>/engine.json
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

SEED = 20261213
REF_REV = "458703a485"
REC = "pristine"        # `engine.py:94`: the reference's own default; `Engine(rec=None)` is the unspecified one
# `REC_COLS` (`renderer-v6/model_v6.py:25-27`), the order `flow.rec_mean` indexes.
REC_COLUMNS = ["utmos", "sig", "bak", "ovrl", "floor", "b4_8", "b6_8",
               "f0_med", "f0_sd", "f0_final", "f0_slope", "peak_sd", "e_sd", "hnr", "bgm", "happy", "angry"]


def rec_condition(bundle: Path):
    """`Engine.set_rec('pristine')` (`engine.py:94,254-266`) as the `(values, mask)` `with_rec` takes: the preset over
    `REC_COLS` in order, a column it does not name left at NaN -> 0.0 (`nan_to_num`), the mask `isfinite`."""
    preset = json.loads((Path(bundle) / "tables/rec_presets.json").read_text())[REC]
    x = torch.tensor([[preset.get(c, float("nan")) for c in REC_COLUMNS]], dtype=torch.float32)
    return torch.nan_to_num(x), torch.isfinite(x)

# ── the fixture's geometry ──
COND = 32            # flow / score condition width
SCORE_DEPTH = 2
ADAPTER = 16
FLOW_WIDTH, FLOW_DEPTH = 64, 1
TIMING_D, TIMING_LAYERS, TIMING_HEADS = 32, 1, 2
PRIOR_WIDTH, PRIOR_DEPTH = 64, 2
DEC_DIM, DEC_INTER, DEC_N50, DEC_N100 = 32, 64, 1, 1
STATE = 1536

SYMS = ["zh_001", "zh_002", "en_AA", "en_IY", "nan_u000", "zh_017"]
VOCAB = {s: k for k, s in enumerate(SYMS)}         # the timing model's table: phones only, no silence row
RENDERER = {"<silence>": 0, **{s: k + 1 for k, s in enumerate(SYMS)}}
ELASTICITY = {"zh_001": 1.3, "zh_002": 0.9, "en_AA": 1.1, "en_IY": 0.7, "nan_u000": 1.0, "zh_017": 1.4}
FLOW_NOISE_SCALE = 1.0   # engine.py:219


# ── the seeded stream, mirrored from engine_plan.zig ──

MULT = 47026247687942121848144207491837523525
MASK128 = (1 << 128) - 1
MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


class Rng:
    def __init__(self, seed: int):
        lo = _splitmix64(seed ^ 0xD1B54A32D192ED03)
        hi = _splitmix64((seed + 0x8CB92BA72F3D8DD7) & MASK64)
        ilo = _splitmix64((seed + 0xA0761D6478BD642F) & MASK64)
        ihi = _splitmix64(seed ^ 0xE7037ED1A0B428DB)
        self.state = (hi << 64) | lo
        self.inc = ((ihi << 64) | ilo) | 1
        self.next_u64()

    def next_u64(self) -> int:
        old = self.state
        self.state = (old * MULT + self.inc) & MASK128
        high = old >> 64
        rot = old >> 122
        return ((high >> rot) | (high << ((64 - rot) & 63))) & MASK64

    def uniform(self) -> float:
        return ((self.next_u64() >> 11) + 0.5) * 2.0**-53

    def normal(self) -> float:
        u1, u2 = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def normal_array(self, shape):
        n = int(np.prod(shape))
        values = [self.normal() for _ in range(n)]
        return np.asarray(values, np.float32).reshape(shape)


def seed_flow(seed: int, chunk: int) -> int:
    return (seed + 7919 * chunk) & MASK64


def seed_prior(seed: int) -> int:
    return seed % (1 << 31)


def seed_timing(text: str) -> int:
    import zlib

    return zlib.crc32(text.encode("utf-8")) % 1000003


# ── the reference, imported by path ──


def load_tools(plugin: Path, repo: Path):
    """The earlier generators' builders, reused: their bootstrap (paths, torchaudio stubs), their reference
    compilers for the host-side functions of engine.py, and the audioseal install path."""
    import importlib.machinery

    for stub in ("soundfile", "soxr", "onnxruntime"):
        if stub not in sys.modules:
            m = types.ModuleType(stub)
            m.__spec__ = importlib.machinery.ModuleSpec(stub, None)
            m.__path__ = []
            sys.modules[stub] = m
    out = {}
    for name in ("fixtures_flow", "fixtures_score", "fixtures_timing"):
        path = plugin / "tools" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        out[name] = mod
    return out


def engine_functions(repo: Path):
    """`end_fade_ticks`, `fade_end`, `tail_weights` and `Engine.lock_tempo` with the constants they close over,
    compiled alone: engine.py imports soxr, onnxruntime and the front end at module level."""
    tree = ast.parse((repo / "renderer-v5/engine.py").read_text())
    wanted_consts = {"TAIL_AFTER", "TAIL_RAMP", "TAIL_PAUSE", "END_FADE", "END_RELEASE", "TEMPO_CAL"}
    names = {"end_fade_ticks", "fade_end", "tail_weights"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = []
            for t in node.targets:
                targets += [t] if isinstance(t, ast.Name) else getattr(t, "elts", [])
            if any(getattr(t, "id", None) in wanted_consts for t in targets):
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
    sil = "<silence>"
    ns = {"np": np, "SIL": sil}
    exec(compile(ast.Module(body=body, type_ignores=[]), "engine.py", "exec"), ns)

    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Engine")
    lock = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "lock_tempo")
    ns_lock = {"np": np}
    exec(compile(ast.Module(body=[lock], type_ignores=[]), "engine.py", "exec"), ns_lock)
    return ns, ns_lock["lock_tempo"]


def decode_reference(repo: Path):
    sys.path.insert(0, str(repo / "decoder"))
    from model import CausalVocosDecoder  # noqa: PLC0415

    return CausalVocosDecoder


def voice_reference(repo: Path):
    path = repo / "renderer-v5/voice_prior.py"
    sys.path.insert(0, str(path.parent))
    sys.modules.setdefault("common", types.ModuleType("common"))
    spec = importlib.util.spec_from_file_location("voice_prior_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audio_seal():
    sys.path.insert(0, "/tmp/bm/v2/py-campplus")  # onnxruntime's install path, shared with campplus
    sys.path.insert(0, "/tmp/bm/v2/py-watermark")  # audioseal 0.2.1, `--target`
    from audioseal import AudioSeal  # noqa: PLC0415

    return AudioSeal  # the class


def bits(value: int, n: int = 16) -> torch.Tensor:
    return torch.tensor([[(value >> (n - 1 - i)) & 1 for i in range(n)]], dtype=torch.int32)


MODEL_ID = 0xB202


# ── the modules ──


def score_modules():
    from barbet_speech.config import Config
    from barbet_speech.models.acoustic_bridge import AcousticBridge
    from barbet_speech.models.barbet_conditioner import BarbetConditioner
    from barbet_speech.models.microtiming import MicroTimingEncoder
    from barbet_speech.models.score_encoder import ScoreEncoder

    cfg = Config()
    cfg.flow.width, cfg.flow.score_width, cfg.flow.score_depth = COND, COND, SCORE_DEPTH
    cfg.validate()
    torch.manual_seed(SEED)
    score = ScoreEncoder(phone_vocab=len(RENDERER), width=COND, depth=SCORE_DEPTH)
    micro = MicroTimingEncoder(COND, COND)
    bridge = AcousticBridge(STATE, COND)
    cond = BarbetConditioner(STATE, ADAPTER)
    with torch.no_grad():
        for m in cond.adapter:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=0.02)
    for m in (score, micro, bridge, cond):
        m.eval().requires_grad_(False)
    return cfg, score, micro, bridge, cond


def timing_flow_module(mu):
    import timing_flow

    torch.manual_seed(SEED + 1)
    m = timing_flow.TimingFlow(len(SYMS), d=TIMING_D, layers=TIMING_LAYERS, heads=TIMING_HEADS, mu=mu)
    return m.eval().requires_grad_(False)


def flow_module(FlowV6f):
    from model_v6 import enable_rec

    torch.manual_seed(SEED + 2)
    flow = FlowV6f(latent_dim=32, width=FLOW_WIDTH, depth=FLOW_DEPTH, condition_dim=COND,
                   identity_dim=192, history_frames=32, history_injection="late")
    with torch.no_grad():
        # `enable_rec` (`model_v6.py:49-57`) is what makes the release's renderer a `FlowV6f` on a pack with
        # `flow.rec_in.*`: mean 0 and sd 1 here, so the preset's own values are what the model reads (the release's
        # per-column statistics come from its training data, not the bundle).
        enable_rec(flow, mean=[0.0] * len(REC_COLUMNS), sd=[1.0] * len(REC_COLUMNS))
        # The zero-initialised projections, redrawn as the trained file has them (`cond_blocks`, `rec_in[-1]`).
        for layer in flow.cond_blocks:
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.normal_(layer.bias, std=0.02)
        nn.init.normal_(flow.rec_in[2].weight, std=0.02)
        nn.init.normal_(flow.rec_in[2].bias, std=0.02)
    return flow.eval().requires_grad_(False)


def prior_module(voice_ref):
    torch.manual_seed(SEED + 3)
    m = voice_ref.VoicePrior(width=PRIOR_WIDTH, depth=PRIOR_DEPTH)
    m.apply(lambda mod: mod.reset_parameters() if hasattr(mod, "reset_parameters") else None)
    return m.eval().requires_grad_(False)


def decoder_module(CausalVocosDecoder):
    torch.manual_seed(SEED + 4)
    mean = 0.25 * torch.randn(32)
    std = torch.exp(0.3 * torch.randn(32))
    dec = CausalVocosDecoder(latent_dim=32, dim=DEC_DIM, inter=DEC_INTER, n50=DEC_N50, n100=DEC_N100,
                             latent_mean=mean, latent_std=std, window="centered-past")
    return dec.eval().requires_grad_(False)


def watermark_module():
    checkpoint = Path("/tmp/bm/v2/audioseal/generator_base.pth")
    gen = audio_seal().load_generator(str(checkpoint), nbits=16).eval()
    assert gen.normalizer is None
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    return gen, state


# ── the composition ──


class Composer:
    def __init__(self, mods, fn_ns, lock_tempo, states, prior, dec, wm, rec=None):
        self.rec = rec      # `Engine.set_rec`'s output: (values [1, 17], mask [1, 17]), or None for `rec=None`
        self.cfg, self.score, self.micro, self.bridge, self.cond = mods[:5]
        self.tf = mods[5]
        self.flow = mods[6]
        self.sys = mods[7]
        self.dec = dec
        self.wm = wm
        self.ns = fn_ns
        self.lock = lock_tempo
        self.states = states  # name -> float32 [L, 1536] tensor
        self.prior = prior
        self.fast_flow = mods[8]
        self.sil = "<silence>"
        self.mu = mods[9]
        self.renderer = RENDERER

    # `_prepare`'s plan: timing model -> lock_tempo -> plan_chunk -> odd tick patch -> fade
    def plan(self, chunk, emb, style, style_mask, rate, end_ticks, total, fit="fill"):
        hs = self.states[chunk["states"]]
        units = chunk["units"]
        tok = np.array([u[2] for u in units], np.int64)
        seq = None
        import timing as timing_ref

        seq = timing_ref.sequence([u[1] for u in units], np.ones(len(units)), tok,
                                  hs[torch.as_tensor(tok)].cpu().numpy(), self.tvocab)
        ids = np.asarray(seq["ids"], np.int64)
        n_pos = len(ids)
        b = {
            "ids": torch.as_tensor(seq["ids"])[None],
            "final": torch.as_tensor(seq["final"])[None],
            "states": torch.as_tensor(np.asarray(seq["states"], np.float32))[None],
            "mask": torch.ones(1, n_pos, dtype=torch.bool),
            "spk": emb if emb is not None else torch.zeros(1, 192),
            "spk_mask": torch.tensor([emb is not None]),
            "style": style,
            "style_mask": torch.tensor([style_mask]),
            "tempo": torch.zeros(1, 2),
            "tempo_mask": torch.tensor([False]),
        }
        text = chunk["text"]
        if getattr(self, "tm", None) is not None:
            with torch.no_grad():
                dur_t, pause_t = self.tm.plan(b)
            dur = dur_t[0].numpy()
            pause = pause_t[0].numpy()
        else:
            noise = Rng(seed_timing(text)).normal_array((1, n_pos, 2))
            x = torch.as_tensor(noise * 0.8)
            steps = 16
            with torch.no_grad():
                for k in range(steps):
                    t = torch.full((1,), k / steps)
                    x = x + self.tf.velocity(b, x, t).float() / steps
            import timing_flow as tf_ref

            dur = ((x[..., 0] * tf_ref.S_D + torch.as_tensor(self.mu)[b["ids"].clamp_max(len(self.mu) - 1)]).exp() / 1.0).round().clamp(2, 80).long() * (b["ids"] != len(SYMS))
            p_ = torch.expm1((x[..., 1] * tf_ref.S_P + tf_ref.P0).clamp(max=6.0))
            pause = torch.where(p_ >= 2.0, (p_ / 1.0).round().clamp(3, 150), torch.zeros_like(p_)).long()
            last = int(b["mask"].sum(1) - 1)
            pause[0, 0] = pause[0, 0].clamp(25, 28)
            pause[0, last] = pause[0, last].clamp(25, 28)
            dur = (dur * b["mask"]).numpy()[0]
            pause = (pause * b["mask"]).numpy()[0]

        tempo_cal = self.tempo_cal if getattr(self, "tm", None) is not None else 0.075 * (1 - 0.8**2)
        standin = types.SimpleNamespace(tempo=None, tempo_cal=tempo_cal,
                                        tempo_stats=getattr(self, "stats", None), tmu=getattr(self, "mu_real", None))
        dur, pause = self.lock(standin, ids, dur.astype(np.int64), pause.astype(np.int64), rate)

        phones = [u[0] for u in units]
        char_of = [(u[4], u[5]) for u in units]
        elasticity = [ELASTICITY.get(p, 1.0) for p in phones]
        spans = []
        for sp in chunk.get("spans", []):
            idx = [k for k, (ca, cb) in enumerate(char_of) if ca < sp[1] and cb > sp[0]]
            if idx and (sp[2] is not None or sp[3] is not None or sp[4]):
                spans.append(dict(idx=idx, dur=sp[2], rate=sp[3], emph=sp[4]))
        pauses = [(max([k for k, (ca, cb) in enumerate(char_of) if cb <= pos], default=-1), round(sec * 100.0))
                  for pos, sec in chunk.get("pauses", [])]
        if chunk.get("lead") is not None and not any(k == -1 for k, _ in pauses):
            pauses.append((-1, chunk["lead"]))
        punct = [k + 1 < len(phones) and char_of[k] != char_of[k + 1] and bool(re.search(r"[，、,：:；;。！？!?]", text[char_of[k][1]:char_of[k + 1][0]]))
                 for k in range(len(phones))]
        import control

        d, p, stress, rep = control.plan_chunk(phones, char_of, dur[1:].astype(np.float64), pause.astype(np.float64),
                                               elasticity, spans, pauses, punct, total, fit, tail=end_ticks)
        if (d.sum() + p.sum()) % 2:
            p[-1] += 1
        fade = self.ns["end_fade_ticks"](int(p[-1]), end_ticks, total, any(k == len(phones) - 1 for k, _ in pauses)) * 160
        return dict(dur=d, pause=p, stress=stress, ticks=int(d.sum() + p.sum()), fade=int(fade), dur_model=dur, pause_model=pause)

    def units_list(self, chunk, plan):
        units = []
        if plan["pause"][0]:
            units.append((self.sil, int(plan["pause"][0]), 0, chunk["prefix_token"]))
        for k, u in enumerate(chunk["units"]):
            units.append((u[0], int(plan["dur"][k]), int(plan["stress"][k]), u[2]))
            if plan["pause"][k + 1]:
                units.append((self.sil, int(plan["pause"][k + 1]), 0, u[2]))
        return units

    def render_chunk(self, chunk, emb, style, style_mask, knobs, plan, z0):
        hs = self.states[chunk["states"]]
        ulist = self.units_list(chunk, plan)
        import gen_v5

        rb = gen_v5.controls(ulist, self.renderer, "cpu")
        tk = [u[3] for u in ulist]
        states = hs[torch.as_tensor(tk)][None]
        batch = dict(rb, barbet_states=states, barbet_lengths=torch.tensor([len(ulist)]),
                     spk=emb if emb is not None else torch.zeros(1, 192),
                     spk_mask=torch.tensor([emb is not None]),
                     style=style, style_mask=torch.tensor([style_mask]))
        import model_v2

        cond = model_v2.conditions_v2(self.sys, batch)
        if self.rec is not None:
            import model_v6
            cond = model_v6.with_rec(cond, *self.rec)      # engine.py:783-785: the conditional set only
        un = model_v2.conditions_v2(self.sys, dict(batch, style_mask=torch.tensor([False]), spk_mask=torch.tensor([False])))
        un = types.SimpleNamespace(hard=torch.zeros_like(un.hard), context=torch.zeros_like(un.context),
                                   speaker=un.speaker, speaker_mask=un.speaker_mask, style=un.style, style_mask=un.style_mask)
        valid = rb["latent_mask"]
        tail_w = None
        guide = knobs["cfg"]
        if knobs.get("tail") is not None:
            w = self.ns["tail_weights"](ulist, valid.shape[1], knobs["tail"][1])
            tail_w = w
            guide = knobs["cfg"] + (min(knobs["tail"][0], knobs["cfg"]) - knobs["cfg"]) * torch.as_tensor(w, dtype=torch.float32)[None, :, None]
        with torch.no_grad():
            z = self.fast_flow.sample(self.flow, cond, un, valid, knobs["steps"], guide, z0)
        T = z.shape[1]
        with torch.no_grad():
            padded = torch.cat([z, z[:, -1:].expand(-1, 3, -1)], 1)
            y = self.dec(padded.transpose(1, 2))[0].float()[: T * 320].numpy()
        want = plan["ticks"] * 160
        y = np.pad(y, (0, max(0, want - len(y))))[:want]
        decoded = y
        y = self.ns["fade_end"](y, 0, want, plan["fade"])
        y = np.clip(y, -1, 1)
        stages = dict(hard=cond.hard[0].numpy(), context=cond.context[0].numpy(),
                      uncond_hard=un.hard[0].numpy(), uncond_context=un.context[0].numpy(),
                      latent=z[0].numpy(), decoded=decoded, chunk=y)
        stages["cells"] = {k: (rb[k][0].numpy() if k in ("phones", "languages", "tones", "stress", "phone_units") else
                               rb[k][0].numpy() if k == "scalars" else None) for k in ("phones", "languages", "tones", "stress", "scalars", "phone_units")}
        stages["cells"]["control_mask"] = rb["control_mask"][0].numpy().astype(np.uint8)
        if tail_w is not None:
            stages["tail"] = np.asarray(tail_w, np.float32)
        return y, stages


def anchor_embedding(y: np.ndarray) -> np.ndarray:
    """The live test's stand-in for CAM++ (`speakerOf`): a deterministic 192-d vector from the chunk's samples,
    L2-normalised like the reference's embedding. `engine.zig`'s test callback computes the same numbers."""
    n = len(y)
    v = np.array([float(y[(i * 7) % n]) for i in range(192)], np.float64) if n else np.zeros(192)
    norm = math.sqrt(float((v * v).sum()))
    return (v / norm if norm > 0 else v).astype(np.float32)


def style_of(states: torch.Tensor, shift: int):
    if shift == 0:
        return torch.zeros(1, 2, STATE), False
    hs = states
    return torch.stack([hs[1:shift + 1].mean(0), hs[shift]])[None], True


def main(out: Path, repo: Path, barbet_fixture: Path, plugin: Path, bundle: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tools = load_tools(plugin, repo)
    FlowConditionsV2, guidance_at, FlowV6f, with_rec, fast_flow, tail_weights, sil = tools["fixtures_flow"].reference(repo)
    fn_ns, lock_tempo = engine_functions(repo)
    CausalVocosDecoder = decode_reference(repo)
    voice_ref = voice_reference(repo)
    import timing as timing_ref  # noqa: E402  (paths from fixtures_timing's bootstrap)
    import timing_flow  # noqa: E402

    mu = np.linspace(1.4, 2.4, len(SYMS) + 1).astype(np.float32)

    cfg, score, micro, bridge, cond = score_modules()
    class System:
        def __init__(self):
            self.config = cfg
            self.score, self.microtiming, self.bridge, self.conditioner = score, micro, bridge, cond
            self.codec = types.SimpleNamespace(hop_samples=960)
        def conditions(self, batch):
            from barbet_speech.training.system import SpeechSystem
            return SpeechSystem.conditions(self, batch)
    system = System()
    tf = timing_flow_module(mu)
    flow = flow_module(FlowV6f)
    prior = prior_module(voice_ref)
    dec = decoder_module(CausalVocosDecoder)
    wm, wm_state = watermark_module()

    # ── the weights: one file, the reference's key spaces; the voice prior is filed under `prior.` because its
    # `out.0.*` and the timing model's share a name and one safetensors map cannot hold both.
    tensors = {}
    for prefix, module in (("score.", score), ("microtiming.", micro), ("bridge.", bridge), ("conditioner.", cond)):
        for k, v in module.state_dict().items():
            tensors[prefix + k] = v.detach().float().contiguous()
    for k, v in flow.state_dict().items():
        tensors["flow." + k] = v.detach().float().contiguous()
    for k, v in tf.state_dict().items():
        tensors[k] = v.detach().float().contiguous()
    for k, v in prior.state_dict().items():
        tensors["prior." + k] = v.detach().float().contiguous()
    for k, v in dec.state_dict().items():
        tensors["decoder." + k] = v.detach().float().contiguous()
    for k, v in wm_state.items():
        tensors["wm." + k] = v.detach().float().contiguous()
    save_file(tensors, str(out / "engine.safetensors"))

    # ── the recorded Barbet states ──
    barbet = json.loads(barbet_fixture.read_text())
    states = {name: torch.tensor(v["hidden"], dtype=torch.float32) for name, v in barbet["states"].items()}
    state_ids = {name: v["ids"] for name, v in barbet["states"].items()}

    composer = Composer((cfg, score, micro, bridge, cond, tf, flow, system, fast_flow, mu), fn_ns, lock_tempo,
                        states, prior, dec, wm, rec_condition(bundle))
    composer.tvocab = VOCAB
    composer.sil = sil

    # ── the cases ──
    plain = "plain_zh"
    ids = state_ids[plain]
    text_a = "aa, bb. cc"      # ASCII: byte offsets are character offsets on both sides
    text_b = "dd ee"           # no punctuation
    unit_syms = ["zh_001", "zh_002", "en_AA", "en_IY", "nan_u000", "zh_017"]

    def units_for(text: str, tokens: list[int], start_char: int = 0):
        us = []
        for k, ch in enumerate(text):
            if ch == " ":
                continue
            sym = unit_syms[k % len(unit_syms)]
            us.append([sym, sym, tokens[min(k, len(tokens) - 1)], True, start_char + k, start_char + k + 1])
        return us

    def chunk_case(text, shift, tokens_off=2):
        toks = [tokens_off + k for k in range(len(text))]
        return {
            "states": plain,
            "text": text,
            "shift": shift,
            "prefix_token": 1,
            "units": units_for(text, toks),
            "spans": [],
            "pauses": [],
            "lead": None,
            "first": True,
            "start": None,
        }

    def styled(chunk):
        chunk = dict(chunk)
        chunk["shift"] = 9
        return chunk

    base_knobs = dict(steps=8, cfg=2.5, rate=1.0, tail=[1.0, 0.2], end_pause=0.3)
    cases = []

    def add(name, body, voice, chunks):
        cases.append({"name": name, "body": body, "voice": voice, "chunks": chunks})

    # 1. one chunk, everything default (tail guidance on, END_PAUSE on).
    add("single", dict(seed=0, steps=8, cfg=2.5, rate=1.0, tail="1.0:0.2", end_pause=0.3, duration=None, fit="auto"),
        "none", [chunk_case(text_a, 0)])
    # 2. rate 0.8 with a pause, a lead pause and an emphasised exact span.
    c2 = chunk_case(text_a, 0)
    c2["pauses"] = [[5, 0.25]]
    c2["lead"] = 3
    c2["spans"] = [[7, 9, None, None, 1], [8, 10, 0.4, None, 0]]
    add("slow", dict(seed=1, steps=8, cfg=2.5, rate=0.75, tail="1.0:0.2", end_pause=0.3, duration=None, fit="auto"),
        "none", [c2])
    # 3. rate 1.25, END_PAUSE off (no end fade), tail off.
    add("fast", dict(seed=2, steps=8, cfg=2.5, rate=1.25, tail="off", end_pause="off", duration=None, fit="auto"),
        "none", [chunk_case(text_b, 0)])
    # 4. duration: the window is filled (`auto` + natural >= 0.8 w).
    add("fill", dict(seed=3, steps=8, cfg=2.0, rate=1.0, tail="1.0:0.2", end_pause=0.3, duration=1.2, fit="auto"),
        "none", [chunk_case(text_a, 0)])
    # 5. two chunks with the anchor voice; the style prefix is a cut of the recorded prompt.
    add("anchor", dict(seed=4, steps=8, cfg=2.5, rate=1.0, tail="1.0:0.5", end_pause=0.3, duration=None, fit="auto"),
        "anchor", [styled(chunk_case(text_a, 0)), dict(chunk_case(text_b, 0), first=False)])
    # 6. the voice prior, conditioned on the same style prefix (no speaker).
    add("prior", dict(seed=5, steps=8, cfg=2.5, rate=1.0, tail="1.0:0.2", end_pause=0.3, duration=None, fit="auto"),
        "prior", [styled(chunk_case(text_a, 0))])
    # 7. fit max with a window shorter than the speech: compress only.
    add("max", dict(seed=6, steps=8, cfg=2.5, rate=1.0, tail="1.0:0.2", end_pause=0.3, duration=0.45, fit="max"),
        "none", [chunk_case(text_a, 0)])
    # 8. two chunks appended, no window, different rates of the same text.
    add("pair", dict(seed=7, steps=8, cfg=3.0, rate=1.0, tail="1.0:0.2", end_pause=0.3, duration=None, fit="auto"),
        "none", [chunk_case(text_b, 0), dict(chunk_case(text_a, 0), first=False)])

    rng_cases = [{"seed": s, "count": 400, "normal": Rng(s).normal_array(400).tolist()} for s in
                 (0, 7, 12345, seed_prior(5), seed_timing("aa, bb. cc"))]

    out_cases = []
    for case in cases:
        body = case["body"]
        knobs = dict(steps=body["steps"], cfg=body["cfg"], rate=body["rate"],
                     tail=None if body["tail"] in ("off", "none") else [float(x) for x in body["tail"].split(":")],
                     end_pause=None if body["end_pause"] in ("off", "none") else float(body["end_pause"]))
        duration = body["duration"]
        fit = body["fit"]
        end_ticks = None if knobs["end_pause"] is None else int(round(knobs["end_pause"] * 100))

        emb = None
        prior_emb = None
        if case["voice"] == "prior":
            style, mask = style_of(states[plain], case["chunks"][0]["shift"])
            x0 = torch.as_tensor(Rng(seed_prior(body["seed"])).normal_array((1, 192)) * 0.6)
            has = torch.full((1,), mask)
            x = x0
            with torch.no_grad():
                for k in range(32):
                    t = torch.full((1,), k / 32)
                    v = prior(x, t, style.expand(1, -1, -1), has)
                    if mask:
                        v = v + 2.0 * (v - prior(x, t, style.expand(1, -1, -1), torch.zeros(1, dtype=torch.bool)))
                    x = x + v / 32
            emb = torch.nn.functional.normalize(x, dim=-1)
            prior_emb = emb[0].numpy()

        # natural plans, then `_layout`'s totals when a duration is given
        plans = []
        for c in case["chunks"]:
            style, mask = style_of(states[plain], c["shift"])
            plans.append(composer.plan(c, emb, style, mask, knobs["rate"], end_ticks, None))
        naturals = [p["ticks"] for p in plans]
        if duration is not None:
            w = int(round(duration * 100))
            mode = "fill" if fit == "auto" else fit
            nat = sum(naturals)
            if nat > w or mode == "fill" or (mode == "auto" and nat >= 0.8 * w):
                left = w - w % 2
                totals = []
                for k, n in enumerate(naturals):
                    total = left if k == len(naturals) - 1 else int(round(w * n / nat / 2)) * 2
                    totals.append(total)
                    left -= total
            else:
                totals = [None] * len(naturals)
        else:
            totals = [None] * len(naturals)

        # the anchor voice: chunk 0 with no speaker, tail off and END_PAUSE off (`engine.py:970-977`)
        if case["voice"] == "anchor":
            c0 = case["chunks"][0]
            style, mask = style_of(states[plain], c0["shift"])
            plan0 = composer.plan(c0, None, style, mask, knobs["rate"], None, totals[0])
            z0 = torch.as_tensor(Rng(seed_flow(body["seed"], 0)).normal_array((1, plan0["ticks"] // 2, 32)))
            y0, _ = composer.render_chunk(c0, None, style, mask, dict(knobs, tail=None), plan0, z0 * 1.0)
            emb = torch.as_tensor(anchor_embedding(y0))[None]

        rendered = []
        timeline_stages = []
        out_np = np.zeros(0, np.float32)
        cursor = 0
        for k, c in enumerate(case["chunks"]):
            style, mask = style_of(states[plain], c["shift"])
            plan = composer.plan(c, emb, style, mask, knobs["rate"], end_ticks, totals[k])
            T = plan["ticks"] // 2
            z0 = torch.as_tensor(Rng(seed_flow(body["seed"], k)).normal_array((1, T, 32)))
            valid = torch.ones(1, T, dtype=torch.bool)
            z0 = z0 * valid[..., None] * FLOW_NOISE_SCALE
            y, stages = composer.render_chunk(c, emb, style, mask, knobs, plan, z0)
            stages.update(dur=plan["dur"].tolist(), pause=plan["pause"].tolist(), stress=plan["stress"].tolist(),
                          ticks=plan["ticks"], fade=plan["fade"], z0=z0[0].numpy())
            rendered.append(y)
            at = None
            if c.get("first") and (duration is not None):
                at = 0
            if at is not None and at > cursor:
                cursor = at
            if cursor > len(out_np):
                out_np = np.pad(out_np, (0, cursor - len(out_np)))
            out_np = np.concatenate([out_np[:cursor], y])
            cursor += len(y)
            timeline_stages.append(stages)
        if duration is not None:
            want = int(round(duration * 16000))
            out_np = np.pad(out_np, (0, max(0, want - len(out_np))))
            out_np = out_np[:max(want, cursor)]
        before_wm = out_np.copy()
        with torch.no_grad():
            x = torch.as_tensor(before_wm, dtype=torch.float32).view(1, 1, -1)
            wm_arr = wm.get_watermark(x, 16000, message=bits(MODEL_ID)) if x.shape[-1] else torch.zeros_like(x)
            out_np = (x + wm_arr).clamp_(-1, 1).view(-1).numpy() if x.shape[-1] else before_wm
        out_cases.append({
            "name": case["name"], "body": body, "voice": case["voice"],
            "chunks": [{
                "prompt_ids": ids, "states": c["states"], "shift": c["shift"], "prefix_token": c["prefix_token"],
                "text": c["text"], "units": c["units"], "spans": c["spans"], "pauses": c["pauses"],
                "lead": c["lead"], "first": c["first"], "start": None,
                "expected": st,
            } for c, st in zip(case["chunks"], timeline_stages)],
            "voice_expected": {"emb": None if emb is None else (prior_emb if case["voice"] == "prior" else emb[0].numpy()).tolist()},
            "out_before_watermark": before_wm.tolist(),
            "out": out_np.tolist(),
        })
        print(f"{case['name']:8s} chunks {len(case['chunks'])} out {len(out_np)} samples")

    # the assemble / fade / knobs sections (host-side rules, replayed under `zig build test`)
    g = torch.Generator().manual_seed(SEED + 9)
    assemble = {"cases": [
        {"name": "append", "chunks": [{"wav": (0.1 * torch.randn(50, generator=g)).tolist(), "start": None},
                                      {"wav": (0.1 * torch.randn(70, generator=g)).tolist(), "start": None}], "duration": None},
        {"name": "pad", "chunks": [{"wav": (0.1 * torch.randn(40, generator=g)).tolist(), "start": None}], "duration": 0.01},
        {"name": "overwrite", "chunks": [{"wav": [0.5] * 30, "start": None},
                                         {"wav": (0.2 * torch.randn(10, generator=g)).tolist(), "start": 0.0005}], "duration": None},
    ]}
    for c in assemble["cases"]:
        out_np = np.zeros(0, np.float32)
        cursor = 0
        for ch in c["chunks"]:
            y = np.asarray(ch["wav"], np.float32)
            if ch["start"] is not None:
                cursor = max(cursor, int(round(ch["start"] * 16000)))
            if cursor > len(out_np):
                out_np = np.pad(out_np, (0, cursor - len(out_np)))
            out_np = np.concatenate([out_np[:cursor], y])
            cursor += len(y)
        if c["duration"] is not None:
            want = int(round(c["duration"] * 16000))
            out_np = np.pad(out_np, (0, max(0, want - len(out_np))))
            out_np = out_np[:max(want, cursor)]
        c["out"] = out_np.tolist()

    wav = (0.3 * np.cos(np.arange(400) * 0.05)).astype(np.float32)
    fade_cases = []
    for n in (0, 160, 5000):
        y = wav.copy()
        fade_cases.append({"samples": n, "wav": wav.tolist(),
                           "out": fn_ns["fade_end"](y, 0, len(y), n).tolist()})
    knobs_cases = []
    fit_choices = [("auto", [30, 40], 1.2, False), ("fill", [30, 40], 1.2, False),
                   ("max", [100, 100], 1.0, False), ("auto", [100, 100], 1.0, False),
                   ("auto", [30, 40], None, False)]
    for fit, naturals, window, fill in fit_choices:
        w = None if window is None else int(round(window * 100))
        nat = sum(naturals)
        totals = [None] * len(naturals)
        if window is not None:
            mode = "fill" if fill and fit == "auto" else fit
            if nat > w or mode == "fill" or (mode == "auto" and nat >= 0.8 * w):
                left = w - w % 2
                for k, n in enumerate(naturals):
                    totals[k] = left if k + 1 == len(naturals) else int(round(w * n / nat / 2)) * 2
                    left -= totals[k]
        knobs_cases.append({"natural": naturals, "window": window, "fill": fill, "fit": fit, "totals": totals,
                            "last_pause": 30, "end_ticks": 30, "total": None, "fade_samples": 1600})
    bodies = []
    for body in ({"input": "x"}, {"input": "x", "seed": 2, "steps": 4, "cfg": 1.5, "rate": 0.8,
                                   "tail_guidance": "1.0:0.5", "end_pause": 0.2, "duration": 1.5, "fit": "max"}):
        k = {"json": json.dumps(body), "rate": body.get("rate", 1.0), "steps": body.get("steps", 8),
             "cfg": body.get("cfg", 2.5), "tail_scale": 1.0 if "tail_guidance" not in body else 1.0,
             "tail_seconds": 0.2 if "tail_guidance" not in body else 0.5,
             "end_ticks": 30 if "end_pause" not in body else 20, "duration": body.get("duration")}
        bodies.append(k)

    doc = {
        "module": "engine",
        "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "rev": REF_REV, "barbet": str(barbet_fixture)},
        "seed": SEED,
        "rec": {"preset": REC, "values": composer.rec[0][0].tolist(), "mask": composer.rec[1][0].int().tolist()},
        "weights": "engine.safetensors",
        "geometry": {"condition_dim": COND, "score_depth": SCORE_DEPTH, "phone_rows": len(RENDERER), "adapter": ADAPTER,
                     "flow_width": FLOW_WIDTH, "flow_depth": FLOW_DEPTH, "latent_dim": 32,
                     "timing_vocab": len(SYMS), "timing_d": TIMING_D, "timing_layers": TIMING_LAYERS, "timing_heads": TIMING_HEADS,
                     "prior_width": PRIOR_WIDTH, "prior_depth": PRIOR_DEPTH,
                     "decode": {"dim": DEC_DIM, "inter": DEC_INTER, "n50": DEC_N50, "n100": DEC_N100, "n_fft": 640, "hop": 160}},
        "timing_flow": True,
        "timing_temperature": 0.8,
        "renderer_vocab": RENDERER,
        "timing_vocab": VOCAB,
        "elasticity": ELASTICITY,
        "states": {name: v["hidden"] for name, v in barbet["states"].items()},
        "rng": {"cases": rng_cases},
        "assemble": assemble,
        "fade": {"cases": fade_cases},
        "knobs": {"cases": knobs_cases},
        "bodies": {"cases": bodies},
        "cases": out_cases,
    }
    write_json(out / "engine.json", doc)
    print(f"wrote {out/'engine.json'} ({(out/'engine.json').stat().st_size >> 20} MiB) and engine.safetensors "
          f"({(out/'engine.safetensors').stat().st_size >> 20} MiB)")


def write_json(path: Path, obj) -> None:
    """9 significant digits: an exact round trip for float32, about half the bytes of repr."""
    with open(path, "w", encoding="utf-8") as fh:
        _write(fh, obj)


def _write(fh, o) -> None:
    if isinstance(o, dict):
        fh.write("{")
        for i, (k, v) in enumerate(o.items()):
            if i:
                fh.write(",")
            _write(fh, k)
            fh.write(":")
            _write(fh, v)
        fh.write("}")
    elif isinstance(o, (list, tuple)):
        fh.write("[")
        for i, v in enumerate(o):
            if i:
                fh.write(",")
            _write(fh, v)
        fh.write("]")
    elif isinstance(o, np.ndarray):
        _write(fh, o.tolist())
    elif isinstance(o, (np.floating, np.integer)):
        _write(fh, o.item())
    elif isinstance(o, bool):
        fh.write("true" if o else "false")
    elif isinstance(o, int):
        fh.write(str(o))
    elif isinstance(o, float):
        fh.write(f"{o:.9g}")
    elif o is None:
        fh.write("null")
    elif isinstance(o, str):
        fh.write(json.dumps(o))
    else:
        raise TypeError(type(o))




def real(out: Path, repo: Path, bundle: Path, weights: Path, plugin: Path) -> None:
    """The released system end to end on the real sentence: real score stack, flow, v7 timing, voice prior, decoder
    and AudioSeal, two Euler steps. The watermark and Barbet states are the released files and the recorded run."""
    import importlib.util as _ilu
    import json

    tools = load_tools(plugin, repo)
    fn_ns, lock_tempo = engine_functions(repo)
    CausalVocosDecoder = decode_reference(repo)
    voice_ref = voice_reference(repo)
    sys.path.insert(0, str(plugin / "tools"))
    import fixtures_real

    fixtures_real.bootstrap(repo)
    import timing as timing_ref  # noqa: E402
    from timing_v7 import TimingModel7, mu_table, vocabulary_of  # noqa: E402
    from model_v6 import build_system_v6  # noqa: E402
    from safetensors.torch import load_file  # noqa: E402

    renderer = load_file(str(weights / "renderer.safetensors"))
    system, meta, vocab = build_system_v6({k: v for k, v in renderer.items()})
    system.eval().requires_grad_(False)
    flow = system.flow

    ck = torch.load(bundle / "timing_speech.pt", map_location="cpu", weights_only=True)
    tm = TimingModel7(ck["ema"]["phone.weight"].shape[0] - 1, **ck["config"]).eval()
    tm.load_state_dict(ck["ema"])
    tvocab = vocabulary_of(tm)
    st = json.loads((bundle / "tables/logdur_v7.json").read_text())
    st["mu"].update(json.loads((bundle / "tables/tl_logdur.json").read_text())["mu"])
    mu = mu_table(tvocab, st)

    po = voice_ref.VoicePrior(width=1024, depth=8).eval()
    po.load_state_dict(torch.load(bundle / "voice_prior.pt", map_location="cpu", weights_only=True)["ema"])
    po.requires_grad_(False)

    ccodec = torch.load(bundle / "codec32_semantic_vae.pt", map_location="cpu", weights_only=False, mmap=True)
    da = ccodec["args"]
    dec_state = {k[len("decoder."):]: v.float() for k, v in ccodec["G_ema"].items() if k.startswith("decoder.")}
    dec = CausalVocosDecoder(latent_dim=da["latent_dim"], dim=da["dim"], inter=da["inter"], n50=da["n50"],
                            n100=da["n100"], latent_mean=dec_state["latent_mean"], latent_std=dec_state["latent_std"],
                            window=da.get("window", "centered-past"))
    dec.load_state_dict(dec_state)
    dec.eval().requires_grad_(False)

    wm_gen = audio_seal().load_generator(str(bundle / "watermark/generator.pth"), nbits=16).eval()
    wm_state = torch.load(bundle / "watermark/generator.pth", map_location="cpu", weights_only=False)["model"]

    hidden = fixtures_real.barbet_hidden()
    plan = fixtures_real.plan(bundle, weights)
    states = {plan["sentence"]: hidden}
    phone_stats = json.loads((bundle / "tables/phone_stats.json").read_text())["phones"]
    elasticity = {s: float(np.clip(phone_stats[s][2], 0.4, 1.5)) if s in phone_stats else 1.0 for s in vocab}

    composer = Composer((None, system.score, system.microtiming, system.bridge, system.conditioner, None, flow,
                         system, tools["fixtures_flow"].reference(repo)[4], mu), fn_ns, lock_tempo, states, po, dec,
                        wm_gen, rec_condition(bundle))
    composer.tvocab = tvocab
    composer.sil = "<silence>"
    composer.tm = tm
    composer.renderer = vocab
    composer.stats = st
    composer.mu_real = mu
    composer.tempo_cal = 0.075

    sentence = plan["sentence"]
    units, rows = [], []
    for (sym, ticks, _), row in zip(plan["units"], plan["rows"]):
        if sym == "<silence>":
            continue
        units.append([sym, sym, 1 + (len(units) % (len(hidden) - 1)), True, 0, len(sentence)])
        rows.append(row)
    # `engine.py`/timing.py:38: a unit ends a word exactly when its bound token differs from the next one.
    for k, u in enumerate(units):
        u[3] = 1 if k + 1 == len(units) or units[k + 1][2] != u[2] else 0
    chunk = {"states": sentence, "text": sentence, "shift": 0, "prefix_token": 1, "units": units,
             "spans": [], "pauses": [], "lead": None, "first": True, "start": None}

    body = dict(seed=0, steps=2, cfg=2.5, rate=1.0, tail="off", end_pause=0.3, duration=None, fit="auto")
    knobs = dict(steps=2, cfg=2.5, rate=1.0, tail=None, end_pause=0.3)
    p = composer.plan(chunk, None, torch.zeros(1, 2, STATE), False, knobs["rate"], 30, None)
    T = p["ticks"] // 2
    z0 = torch.as_tensor(Rng(seed_flow(0, 0)).normal_array((1, T, 32)))
    y, stages = composer.render_chunk(chunk, None, torch.zeros(1, 2, STATE), False, knobs, p, z0 * 1.0)
    stages.update(dur=p["dur"].tolist(), pause=p["pause"].tolist(), stress=p["stress"].tolist(),
                  ticks=p["ticks"], fade=p["fade"], z0=z0[0].numpy())
    before = np.asarray(y, np.float32)
    with torch.no_grad():
        x = torch.as_tensor(before, dtype=torch.float32).view(1, 1, -1)
        wm_arr = wm_gen.get_watermark(x, 16000, message=bits(MODEL_ID))
        after = (x + wm_arr).clamp_(-1, 1).view(-1).numpy()

    tensors = {}
    for prefix, module in (("score.", system.score), ("microtiming.", system.microtiming),
                           ("bridge.", system.bridge), ("conditioner.", system.conditioner)):
        for k, v in module.state_dict().items():
            tensors[prefix + k] = v.detach().float().contiguous()
    for k, v in flow.state_dict().items():
        tensors["flow." + k] = v.detach().float().contiguous()
    for k, v in tm.state_dict().items():
        tensors[k] = v.detach().float().contiguous()
    for k, v in po.state_dict().items():
        tensors["prior." + k] = v.detach().float().contiguous()
    for k, v in dec.state_dict().items():
        tensors["decoder." + k] = v.detach().float().contiguous()
    for k, v in wm_state.items():
        tensors["wm." + k] = v.detach().float().contiguous()
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "engine.safetensors"))

    # The host-side sections (seeded stream, assembly, fades, knobs), the same rules the MLX-free replay reads.
    rng_cases = [{"seed": sd, "count": 400, "normal": Rng(sd).normal_array(400).tolist()}
                 for sd in (0, 7, 12345, seed_prior(0), seed_timing(sentence))]
    g = torch.Generator().manual_seed(SEED + 9)
    assemble = {"cases": [
        {"name": "append", "chunks": [{"wav": (0.1 * torch.randn(50, generator=g)).tolist(), "start": None},
                                      {"wav": (0.1 * torch.randn(70, generator=g)).tolist(), "start": None}], "duration": None},
        {"name": "pad", "chunks": [{"wav": (0.1 * torch.randn(40, generator=g)).tolist(), "start": None}], "duration": 0.01},
        {"name": "overwrite", "chunks": [{"wav": [0.5] * 30, "start": None},
                                         {"wav": (0.2 * torch.randn(10, generator=g)).tolist(), "start": 0.0005}], "duration": None},
    ]}
    for c in assemble["cases"]:
        arr, cursor = np.zeros(0, np.float32), 0
        for ch in c["chunks"]:
            yy = np.asarray(ch["wav"], np.float32)
            if ch["start"] is not None:
                cursor = max(cursor, int(round(ch["start"] * 16000)))
            if cursor > len(arr):
                arr = np.pad(arr, (0, cursor - len(arr)))
            arr = np.concatenate([arr[:cursor], yy])
            cursor += len(yy)
        if c["duration"] is not None:
            want = int(round(c["duration"] * 16000))
            arr = np.pad(arr, (0, max(0, want - len(arr))))[:max(want, cursor)]
        c["out"] = arr.tolist()
    wav = (0.3 * np.cos(np.arange(400) * 0.05)).astype(np.float32)
    fade_cases = [{"samples": n, "wav": wav.tolist(), "out": fn_ns["fade_end"](wav.copy(), 0, len(wav), n).tolist()}
                  for n in (0, 160, 5000)]
    knobs_cases = []
    for fit, naturals, window, fill in (("auto", [30, 40], 1.2, False), ("fill", [30, 40], 1.2, False),
                                        ("max", [100, 100], 1.0, False), ("auto", [100, 100], 1.0, False),
                                        ("auto", [30, 40], None, False)):
        w = None if window is None else int(round(window * 100))
        nat = sum(naturals)
        totals = [None] * len(naturals)
        if window is not None:
            mode = "fill" if fill and fit == "auto" else fit
            if nat > w or mode == "fill" or (mode == "auto" and nat >= 0.8 * w):
                left = w - w % 2
                for k, n in enumerate(naturals):
                    totals[k] = left if k + 1 == len(naturals) else int(round(w * n / nat / 2)) * 2
                    left -= totals[k]
        knobs_cases.append({"natural": naturals, "window": window, "fill": fill, "fit": fit, "totals": totals,
                            "last_pause": 30, "end_ticks": 30, "total": None, "fade_samples": 1600})
    bodies = []
    for bb in ({"input": "x"}, {"input": "x", "seed": 2, "steps": 4, "cfg": 1.5, "rate": 0.8,
                                "tail_guidance": "1.0:0.5", "end_pause": 0.2, "duration": 1.5, "fit": "max"}):
        bodies.append({"json": json.dumps(bb), "rate": bb.get("rate", 1.0), "steps": bb.get("steps", 8),
                       "cfg": bb.get("cfg", 2.5), "tail_scale": 1.0, "tail_seconds": 0.2 if "tail_guidance" not in bb else 0.5,
                       "end_ticks": 30 if "end_pause" not in bb else 20, "duration": bb.get("duration")})

    doc = {
        "module": "engine",
        "reference": {"repo": "OpenFormosa/BlueMagpie-TTS-v2", "rev": REF_REV,
                      "barbet": str(Path.home() / "tmp/bluemagpie-v2/barbet")},
        "weight_source": "checkpoint",
        "weights": "engine.safetensors",
        "geometry": {"condition_dim": 768, "score_depth": 7, "phone_rows": len(vocab), "adapter": 1024,
                     "flow_width": 1024, "flow_depth": 12, "latent_dim": 32,
                     "timing_vocab": len(tvocab), "timing_d": 384, "timing_layers": 6, "timing_heads": 6,
                     "prior_width": 1024, "prior_depth": 8,
                     "decode": {"dim": 1024, "inter": 3072, "n50": 4, "n100": 12, "n_fft": 640, "hop": 160}},
        "timing_flow": False,
        "timing_temperature": 1.0,
        "rec": {"preset": REC, "values": composer.rec[0][0].tolist(), "mask": composer.rec[1][0].int().tolist()},
        "renderer_vocab": vocab,
        "timing_vocab": tvocab,
        "elasticity": elasticity,
        "states": {sentence: hidden.tolist()},
        "rng": {"cases": rng_cases},
        "assemble": assemble,
        "fade": {"cases": fade_cases},
        "knobs": {"cases": knobs_cases},
        "bodies": {"cases": bodies},
        "cases": [{
            "name": "real", "body": body, "voice": "none",
            "chunks": [{"prompt_ids": json.loads((Path("/tmp/bm/v2/fx/barbet/barbet.json")).read_text())["states"]["plain_zh"]["ids"],
                        "states": sentence, "shift": 0, "prefix_token": 1, "text": sentence, "units": units,
                        "spans": [], "pauses": [], "lead": None, "first": True, "start": None,
                        "expected": stages}],
            "voice_expected": {"emb": None},
            "out_before_watermark": before.tolist(),
            "out": after.tolist(),
        }],
    }
    write_json(out / "engine.json", doc)
    print(f"wrote {out/'engine.json'} and engine.safetensors: {len(units)} units, {p['ticks']} ticks, "
          f"{len(after)} samples, {len(tensors)} tensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--repo", type=Path, default=Path.home() / "tmp/bluemagpie-v2/repo")
    ap.add_argument("--barbet", type=Path, default=Path("/tmp/bm/v2/fx/barbet/barbet.json"))
    ap.add_argument("--plugin", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    a = ap.parse_args()
    if a.weights is not None:
        if a.bundle is None:
            raise SystemExit("--weights needs --bundle")
        real(a.out, a.repo, a.bundle, a.weights, a.plugin)
    else:
        main(a.out, a.repo, a.barbet, a.plugin, a.bundle or Path.home() / "tmp/bluemagpie-v2/torch")
