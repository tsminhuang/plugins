#!/usr/bin/env python3
"""The fixture of flow.zig: the release flow renderer's velocity, its Euler sampler and its guidance plan.

    tools/fixtures_flow.py <out directory> [--repo <BlueMagpie-TTS-v2 checkout>]

The speech checkpoint is gated (`brief-models.md` §9), so the weights are the reference's own modules with seeded
random tensors at the release geometry (`renderer_config.json`: flow.width 1024, flow.depth 12, score_width 768,
codec latent 32), not the trained values: every class is the reference class at `OpenFormosa/BlueMagpie-TTS-v2`
`458703a485`, and the same script reruns on the real checkpoint once the bundle lands.

Two layers of the release model are zero-initialised on purpose (`FlowV2.cond_blocks`, `FlowV6f.rec_in[-1]`,
`renderer-v2/model_v2.py:42-49`, `renderer-v6/model_v6.py:51-56`): they start as the warm-start renderer and only
train later. A fixture with them at zero would not exercise the global condition at all, so they are redrawn from
a normal here; every other weight keeps the constructor's own initialisation.

depth is 4, not the release's 12: at width 1024 the file would be about 1.4 GB (the 36 SequenceBlocks are 302 M
of the flow's 353 M parameters) against a ceiling of about 500 MB, and 4 keeps 12 of them.

Every number in flow.json is the reference's: `model_v6.FlowV6f.forward` for the velocity, `fast_flow.sample` for
the sampler, `model_v2.guidance_at` for a schedule, `engine.tail_weights` (its own source, compiled alone because
engine.py imports the whole front end) for the tail rule.

    BLUEMAGPIE_V2_FLOW_FIXTURE=<out>/flow.json
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

SEED = 20261213
WIDTH, DEPTH, LATENT, COND, IDENT, REC = 1024, 4, 32, 768, 192, 17
STEPS = 8
CFG = 2.5
TAIL_SCALE = 1.0
TAIL_SECONDS, TAIL_AFTER, TAIL_RAMP, TAIL_PAUSE = 0.2, 0.1, 4, 12  # renderer-v5/engine.py:66-73


def reference(repo: Path):
    """The reference modules, and `tail_weights` with its SIL constant compiled on its own: engine.py imports soxr,
    onnx and the whole front end, none of which this fixture needs."""
    sys.path.insert(0, str(repo / "src"))
    for d in ("renderer-v2", "renderer-v5", "renderer-v6"):
        sys.path.insert(0, str(repo / d))
    from model_v2 import FlowConditionsV2, guidance_at  # noqa: E402
    from model_v6 import FlowV6f, with_rec  # noqa: E402
    import fast_flow  # noqa: E402

    tree = ast.parse((repo / "renderer-v5/engine.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "tail_weights")
    timing = ast.parse((repo / "renderer-v5/timing.py").read_text())
    sil = next(
        n.value.value for n in timing.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SIL" for t in n.targets)
    )
    wanted = {"TAIL_AFTER", "TAIL_RAMP", "TAIL_PAUSE"}
    def assigns(node):
        for t in getattr(node, "targets", []):
            for name in ([t] if isinstance(t, ast.Name) else getattr(t, "elts", [])):
                if getattr(name, "id", None) in wanted:
                    return True
        return False

    consts = [n for n in tree.body if isinstance(n, ast.Assign) and assigns(n)]
    assert consts, "the tail constants of engine.py moved"
    ns = {"np": np, "SIL": sil}
    exec(compile(ast.Module(body=consts + [fn], type_ignores=[]), "engine.py", "exec"), ns)
    return FlowConditionsV2, guidance_at, FlowV6f, with_rec, fast_flow, ns["tail_weights"], sil


def build_flow(FlowV6f):
    """`FlowV6f` at the fixture geometry with the two zero-initialised layers redrawn (see the module docstring)."""
    flow = FlowV6f(
        latent_dim=LATENT, width=WIDTH, depth=DEPTH, condition_dim=COND,
        identity_dim=IDENT, history_frames=32, history_injection="late",
    )
    flow.rec_in = nn.Sequential(nn.Linear(2 * REC, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
    flow.register_buffer("rec_mean", torch.randn(REC) * 0.5)
    flow.register_buffer("rec_sd", torch.rand(REC) * 0.5 + 0.5)
    for layer in flow.cond_blocks:
        nn.init.normal_(layer.weight, std=0.02)
        nn.init.normal_(layer.bias, std=0.02)
    nn.init.normal_(flow.rec_in[2].weight, std=0.02)
    nn.init.normal_(flow.rec_in[2].bias, std=0.02)
    return flow.eval()


def units_for(frames: int, silence: str) -> list[tuple[str, int]]:
    """A timing plan of `frames` latent frames (two 10 ms ticks each): speech stretches split by short pauses, two
    pauses long enough to end a phrase (> TAIL_PAUSE), and a silent chunk end."""
    pattern = [(18, 4), (22, 4), (26, 16), (14, 4), (20, 14)]
    plan, left, i = [], 2 * frames, 0
    while left > 80:
        speech, gap = pattern[i % len(pattern)]
        plan += [("p", speech), (silence, gap)]
        left -= speech + gap
        i += 1
    plan += [("p", left - 40), (silence, 40)]
    return plan


def parse_spec(text: str):
    """model_v2.parse_guidance's forms, as model_v2.guidance_at receives them."""
    kind, *rest = text.split(":")
    return float(kind) if not rest else (kind, *map(float, rest))


def main(out: Path, repo: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    FlowConditionsV2, guidance_at, FlowV6f, with_rec, fast_flow, tail_weights, silence = reference(repo)
    flow = build_flow(FlowV6f)
    save_file({f"flow.{k}": v.detach().contiguous() for k, v in flow.state_dict().items()},
              str(out / "flow.safetensors"))

    def speaker():
        e = torch.randn(1, IDENT)
        return e / e.norm(dim=-1, keepdim=True)

    style = lambda g: torch.randn(1, 2, 1536, generator=g)  # noqa: E731
    full_voice = dict(speaker=speaker(), speaker_mask=torch.ones(1, dtype=torch.bool),
                      style=style(None), style_mask=torch.ones(1, dtype=torch.bool))
    rec = torch.randn(1, REC) * 2
    rec[0, 2] = 1e4  # clamps to 3 (`renderer-v6/model_v6.py:44`)
    rec_mask = torch.tensor([[1] * 12 + [0] * 5], dtype=torch.bool)

    cases = []
    for name, frames, voice, use_known in (
        ("even", 120, full_voice, False),
        ("odd", 101, dict(speaker=None, speaker_mask=None,
                          style=style(torch.Generator().manual_seed(SEED + 1)), style_mask=torch.ones(1, dtype=torch.bool)), False),
        ("known", 120, full_voice, True),
    ):
        use_rec = voice is full_voice
        valid = torch.ones(1, frames, dtype=torch.bool)
        if name == "even":
            valid[:, -3:] = False
        z = torch.randn(1, frames, LATENT) * valid[..., None]
        hard = torch.randn(1, frames, COND)
        ctx = torch.randn(1, frames, COND)
        cond = FlowConditionsV2(hard=hard, context=ctx, **voice)
        inputs = {"z": z.tolist(), "hard": hard.tolist(), "context": ctx.tolist(), "valid": valid.int().tolist()}
        for key, value in voice.items():
            if value is not None:
                inputs[key] = (value.reshape(1, -1) if key == "style" else (value.int() if value.dtype == torch.bool else value)).tolist()
        if use_rec:
            cond = with_rec(cond, rec, rec_mask)
            inputs["rec"], inputs["rec_mask"] = rec.tolist(), rec_mask.int().tolist()
        if use_known:
            k = 24
            known = torch.cat([torch.randn(1, k, LATENT), torch.zeros(1, frames - k, LATENT)], 1)
            known_mask = torch.cat([torch.ones(1, k, dtype=torch.bool), torch.zeros(1, frames - k, dtype=torch.bool)], 1)
            cond = dataclasses.replace(cond, known=known, known_mask=known_mask)
            inputs["known"], inputs["known_mask"] = known.tolist(), known_mask.int().tolist()
        t_values = (0.0, 0.375, 0.75)
        with torch.no_grad():
            case = {"name": name, "frames": frames, "t": list(t_values), "inputs": inputs,
                    "velocity": [flow(z, torch.tensor([t]), cond, valid).tolist() for t in t_values]}

        if name == "even":
            # engine.py:781-782: the same batch with both masks false and the frame conditions zeroed.
            un = FlowConditionsV2(hard=torch.zeros_like(hard), context=torch.zeros_like(ctx),
                                  speaker=voice["speaker"], speaker_mask=torch.zeros(1, dtype=torch.bool),
                                  style=voice["style"], style_mask=torch.zeros(1, dtype=torch.bool))
            case["samples"] = []
            for label in ("euler", "tail"):
                z0 = torch.randn(1, frames, LATENT) * valid[..., None]
                sample = {"name": label, "steps": STEPS, "guidance": str(CFG)}
                guidance = CFG
                if label == "tail":
                    units = units_for(frames, silence)
                    w = tail_weights(units, frames, TAIL_SECONDS)
                    gv = torch.tensor(w, dtype=torch.float32)[None, :, None]
                    guidance = CFG + (min(TAIL_SCALE, CFG) - CFG) * gv
                    sample.update(tail=TAIL_SCALE, seconds=TAIL_SECONDS, after_ticks=round(TAIL_AFTER * 100),
                                  ramp=TAIL_RAMP, min_pause=TAIL_PAUSE,
                                  ticks=[u[1] for u in units],
                                  silence=[1 if u[0] == silence else 0 for u in units])
                with torch.no_grad():
                    zt = fast_flow.sample(flow, cond, un, valid, STEPS, guidance, z0)
                sample.update(z0=z0.tolist(), latent=zt.tolist())
                case["samples"].append(sample)
        cases.append(case)

    specs = (str(CFG), "linear:2.5:1.1", "interval:2.5:0.25:0.75")
    guidance = [{"spec": s, "steps": STEPS, "values": [guidance_at(parse_spec(s), k, STEPS) for k in range(STEPS)]}
                for s in specs]
    plans = [{"spec": s, "steps": STEPS, "rows": [guidance_at(parse_spec(s), k, STEPS) for k in range(STEPS)]}
             for s in specs]
    long_units = units_for(120, silence)
    w120 = tail_weights(long_units, 120, TAIL_SECONDS)
    plans.append({"spec": str(CFG), "steps": STEPS, "tail": w120.tolist(), "tail_scale": TAIL_SCALE,
                  "rows": [(CFG + (min(TAIL_SCALE, CFG) - CFG) * np.asarray(w120, np.float32)).tolist()
                           for _ in range(STEPS)]})
    short = [("p", 14), (silence, 4), ("p", 20), (silence, 16), ("p", 6)]  # 60 ticks, no ramp, cut to 20 frames
    tails = [
        {"ticks": [u[1] for u in long_units], "silence": [1 if u[0] == silence else 0 for u in long_units],
         "frames": 120, "seconds": TAIL_SECONDS, "after_ticks": round(TAIL_AFTER * 100),
         "ramp": TAIL_RAMP, "min_pause": TAIL_PAUSE,
         "weights": w120},
        {"ticks": [u[1] for u in short], "silence": [1 if u[0] == silence else 0 for u in short],
         "frames": 20, "seconds": 0.1, "after_ticks": 5, "ramp": 1, "min_pause": 3,
         "weights": tail_weights(short, 20, 0.1, after=0.05, ramp=1, min_pause=3).tolist()},
    ]
    tails[0]["weights"] = w120.tolist()

    fixture = {
        "module": "flow",
        "reference": "OpenFormosa/BlueMagpie-TTS-v2@458703a485",
        "seed": SEED,
        "weights": "flow.safetensors",
        "geometry": {"latent_dim": LATENT, "width": WIDTH, "depth": DEPTH, "condition_dim": COND,
                     "identity_dim": IDENT, "rec_cols": REC},
        "cases": cases,
        "guidance": guidance,
        "tail": tails,
        "plans": plans,
    }
    write_json(out / "flow.json", fixture)
    size = (out / "flow.safetensors").stat().st_size >> 20
    print(f"wrote {out / 'flow.json'} ({(out / 'flow.json').stat().st_size >> 20} MiB) and flow.safetensors ({size} MiB)")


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
    elif isinstance(o, bool):
        fh.write("true" if o else "false")
    elif isinstance(o, int):
        fh.write(str(o))
    elif isinstance(o, float):
        fh.write(f"{o:.9g}")
    elif isinstance(o, str):
        fh.write(json.dumps(o))
    else:
        raise TypeError(type(o))


def real(out: Path, repo: Path, bundle: Path, weights: Path, score_dir: Path) -> None:
    """The released flow (FlowV6f, 1024 / 12 / 768 / 32) on the released score stack's own `hard`/`context` for the
    real sentence plan (`fixtures_score.py --weights`, case `real`)."""
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fixtures_real

    fixtures_real.bootstrap(repo)
    FlowConditionsV2, guidance_at, FlowV6f, with_rec, fast_flow, tail_weights, silence = reference(repo)
    state = load_file(str(weights / "renderer.safetensors"))
    flow_state = {k[len("flow."):]: v for k, v in state.items() if k.startswith("flow.")}
    flow = FlowV6f(latent_dim=32, width=1024, depth=12, condition_dim=768,
                   identity_dim=256, history_frames=32, history_injection="late")
    flow.rec_in = nn.Sequential(nn.Linear(2 * REC, 1024), nn.SiLU(), nn.Linear(1024, 1024))
    flow.register_buffer("rec_mean", torch.zeros(REC))
    flow.register_buffer("rec_sd", torch.ones(REC))
    flow.load_state_dict(flow_state)
    flow.eval().requires_grad_(False)
    save_file({f"flow.{k}": v.detach().contiguous() for k, v in flow.state_dict().items()},
              str(out / "flow.safetensors"))

    recorded = json.loads((score_dir / "score.json").read_text())
    hard = torch.tensor(recorded["outputs"]["real.hard"])
    ctx = torch.tensor(recorded["outputs"]["real.context"])
    frames = hard.shape[1]
    valid = torch.ones(1, frames, dtype=torch.bool)
    z = torch.randn(1, frames, 32, generator=torch.Generator().manual_seed(SEED))
    style = fixtures_real.style()[None]
    cond = FlowConditionsV2(hard=hard, context=ctx, style=style, style_mask=torch.ones(1, dtype=torch.bool))
    inputs = {"z": z.tolist(), "hard": hard.tolist(), "context": ctx.tolist(), "valid": valid.int().tolist(),
              "style": style.reshape(1, -1).tolist(), "style_mask": [1]}
    t_values = (0.0, 0.5)
    with torch.no_grad():
        case = {"name": "real", "frames": frames, "t": list(t_values), "inputs": inputs,
                "velocity": [flow(z, torch.tensor([t]), cond, valid).tolist() for t in t_values]}

    un = FlowConditionsV2(hard=torch.zeros_like(hard), context=torch.zeros_like(ctx), style=style,
                          style_mask=torch.zeros(1, dtype=torch.bool))
    case["samples"] = []
    for label in ("euler", "tail"):
        z0 = torch.randn(1, frames, 32, generator=torch.Generator().manual_seed(SEED + 7))
        extra = {}
        guidance = CFG
        if label == "tail":
            units = [(u[0], u[1]) for u in fixtures_real.plan(bundle, weights)["units"]]
            w = tail_weights(units, frames, TAIL_SECONDS)
            gv = torch.tensor(w, dtype=torch.float32)[None, :, None]
            guidance = CFG + (min(TAIL_SCALE, CFG) - CFG) * gv
            extra = dict(tail=TAIL_SCALE, seconds=TAIL_SECONDS, after_ticks=round(TAIL_AFTER * 100),
                         ramp=TAIL_RAMP, min_pause=TAIL_PAUSE, ticks=[u[1] for u in units],
                         silence=[1 if u[0] == silence else 0 for u in units])
        with torch.no_grad():
            zt = fast_flow.sample(flow, cond, un, valid, 2, guidance, z0)
        case["samples"].append({"name": label, "steps": 2, "guidance": str(CFG), **extra,
                                "z0": z0.tolist(), "latent": zt.tolist()})

    specs = (str(CFG), "linear:2.5:1.1", "interval:2.5:0.25:0.75")
    guidance_plans = [{"spec": s_, "steps": 2,
                       "values": [guidance_at(parse_spec(s_), k, 2) for k in range(2)],
                       "rows": [guidance_at(parse_spec(s_), k, 2) for k in range(2)]}
                      for s_ in specs]
    fixture = {
        "module": "flow",
        "reference": "OpenFormosa/BlueMagpie-TTS-v2@458703a485",
        "weight_source": "checkpoint",
        "weights": "flow.safetensors",
        "geometry": {"latent_dim": 32, "width": 1024, "depth": 12, "condition_dim": 768,
                     "identity_dim": 192, "rec_cols": REC},
        "cases": [case],
        "guidance": guidance_plans,
        "tail": [],
        "plans": guidance_plans,
    }
    write_json(out / "flow.json", fixture)
    print(f"wrote {out / 'flow.json'}: {frames} frames, {len(flow_state)} flow tensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--repo", type=Path, default=Path.home() / "tmp/bluemagpie-v2/repo")
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--score", type=Path, default=Path("/tmp/bm/v2/fxr/score"))
    args = ap.parse_args()
    if args.weights is not None:
        if args.bundle is None:
            raise SystemExit("--weights needs --bundle")
        args.out.mkdir(parents=True, exist_ok=True)
        real(args.out, args.repo, args.bundle, args.weights, args.score)
    else:
        main(args.out, args.repo)
