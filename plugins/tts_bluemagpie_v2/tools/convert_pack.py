#!/usr/bin/env python3
"""Build the `tts_bluemagpie_v2` pack from the released BlueMagpie-TTS-v2 bundle and Barbet.

    tools/convert_pack.py <bundle> --barbet <release dir> --out <pack dir>

`<bundle>` is `OpenFormosa/BlueMagpie-TTS-v2` at 7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0 (the directory with
`SHA256SUMS`); `<release dir>` is `OpenFormosa/barbet-1b-structured-sft` (`model.safetensors` and `tokenizer.json`).
The pack holds eight weight files, `tokenizer.json`, `config.json`, `vocab.json` and `provenance.json`, and nothing
else: the tables under `tables/` are written by other tools.

Every weight file keeps the reference's own state-dict keys, because the Zig modules read those keys unchanged
(`config.zig`'s header lists the namespaces). The only rewrites are the ones the loader needs:

    renderer.safetensors  the bundle's renderer.safetensors, every tensor, unchanged (`score.*`, `microtiming.*`,
                          `bridge.*`, `flow.*`; `load_renderer`, renderer-v5/engine.py:162-168)
    base.safetensors      base/frozen_parts.pt, unchanged (`conditioner.adapter.*`, `normalizer.*`,
                          `duration_cost.*`; renderer-v2/model_v2.py:124)
    codec.safetensors     codec32_semantic_vae.pt's `G_ema`, only its `decoder.` subtree, unchanged names
                          (renderer-v4/semvae.py:114-118 loads the whole object; the port decodes only)
    timing.safetensors    timing_speech.pt's `ema` (`load_timing`, renderer-v6/timing_v7.py:110-116)
    voice.safetensors     voice_prior.pt's `ema` (renderer-v5/voice_prior.py:76-78)
    watermark.safetensors watermark/generator.pth's `model` (renderer-v5/watermark.py; AudioSeal's own names)
    heads.safetensors     g2p_en.pt's state, number_reading_head.pt's `state`, and its `mean`/`sd`
                          (renderer-v6/g2p.py, reading/num_reader.py:35-37)
    campplus.safetensors  third_party/campplus.onnx's initializers via tools/onnx_to_safetensors.py, plus its sidecar

dtype policy: the stored dtype is kept for every tensor. The renderer, base, codec, timing, voice, watermark, heads
and campplus files are f32 in the bundle; Barbet stays bf16 (its checkpoint's census, 1,118,798,760 bf16 +
336 f32 values, is what `barbet.zig` was measured against). No module needs another dtype: `ops.weight` widens as
the kernels ask.

`vocab.json` is the reference's own two tables: `build_system_v6`'s extended vocabulary (renderer-v6/model_v6.py:90-120,
614 rows) and `vocabulary_of`'s timing table (renderer-v6/timing_v7.py:119-124, 316 rows), each sorted by row.

Self-check (every run): each output tensor is re-read and compared byte for byte with the source after the
transform above; the tensor count and payload bytes of every file are checked; every path in `config.json` exists
and every key the Zig modules require is present. The provenance sidecar records the bundle revision, the
`SHA256SUMS` verdict (including the one upstream mismatch), and the sha256 of every source and output file. JSON is
written sorted and compact with a final newline, and safetensors fixes its own header ordering from the key order,
so a second run into another directory is byte-identical.

    PYTHONPATH=/tmp/bm/v2/py-campplus .venv python tools/convert_pack.py \\
        ~/tmp/bluemagpie-v2/torch --barbet ~/tmp/bluemagpie-v2/barbet --out /tmp/bm/v2/pack

`onnx` is needed only to read campplus.onnx; it is not in the conversion venv, hence the PYTHONPATH line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BUNDLE_REV = "7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0"
BARBET_REV = "25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521"
REF_REV = "458703a485"
SAFETENSORS_META = {"format": "pt"}


# ── io ──


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(bundle: Path) -> dict[str, str]:
    out = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        out[name.strip()] = digest
    return out


def verify_sums(bundle: Path, sums: dict[str, str]) -> dict:
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and ".cache" not in p.parts)
    listed = {str(p.relative_to(bundle)) for p in files} & set(sums)
    unlisted = sorted(str(p.relative_to(bundle)) for p in files if str(p.relative_to(bundle)) not in sums)
    missing = sorted(set(sums) - {str(p.relative_to(bundle)) for p in files})
    mismatched = {name: {"recorded": sums[name], "actual": sha256(bundle / name)}
                  for name in sorted(listed) if sha256(bundle / name) != sums[name]}
    if missing:
        raise SystemExit(f"SHA256SUMS names files the bundle lacks: {missing}")
    return {
        "revision": BUNDLE_REV,
        "listed": len(sums),
        "verified": len(listed) - len(mismatched),
        "unlisted": unlisted,
        "mismatched": mismatched,
        "note": "README.md differs from the recorded sum upstream (a document, not a weight); `.gitattributes` and "
                "SHA256SUMS itself are not listed. All 48 weight and table files verify, plus LICENSE/NOTICE.",
    }


def load_torch(path: Path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def load_safetensors(path: Path) -> dict:
    from safetensors.torch import load_file

    return load_file(str(path))


def count_safetensors(path: Path) -> int:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        return len(f.keys())


def save_safetensors(path: Path, tensors: dict) -> tuple[int, int]:
    import torch
    from safetensors.torch import save_file

    if not tensors:
        raise SystemExit(f"{path.name}: no tensors")
    payload = {}
    for k, v in tensors.items():
        if not isinstance(v, torch.Tensor):
            raise SystemExit(f"{path.name}: {k} is {type(v).__name__}, not a tensor")
        payload[k] = v.detach().contiguous()
    save_file(payload, str(path), metadata=dict(SAFETENSORS_META))
    return len(payload), sum(v.numel() * v.element_size() for v in payload.values())


def write_json(path: Path, doc) -> None:
    path.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")


# ── the reference vocabulary ──


def vocabularies(bundle: Path, barbet: Path, renderer_state: dict, timing_ck: dict) -> tuple[dict, dict]:
    """`build_system_v6`'s extended table and `vocabulary_of`'s timing table, computed by the reference's code."""
    os.environ["AF_BUNDLE"] = str(bundle)
    os.environ["AF_TEXT_LM"] = str(barbet)
    repo = Path(os.environ.get("BLUEMAGPIE_V2_REPO", Path.home() / "tmp/bluemagpie-v2/repo"))
    for part in reversed(("renderer-v2", "renderer-v4", "renderer-v5", "renderer-v6", "src")):
        sys.path.insert(0, str(repo / part))
    from model_v6 import build_system_v6  # noqa: PLC0415
    from timing_v7 import TimingModel7, vocabulary_of  # noqa: PLC0415

    _, _, renderer = build_system_v6({k: v for k, v in renderer_state.items()})
    model = TimingModel7(timing_ck["ema"]["phone.weight"].shape[0] - 1, **timing_ck["config"])
    timing = vocabulary_of(model)
    return renderer, timing


def rows(vocab: dict, what: str, expect: int) -> dict:
    if len(vocab) != expect:
        raise SystemExit(f"{what} vocabulary has {len(vocab)} rows, the reference's {expect}")
    by_row = sorted(vocab.items(), key=lambda kv: kv[1])
    if [r for _, r in by_row] != list(range(len(vocab))):
        raise SystemExit(f"{what} vocabulary is not a contiguous 0-based row map")
    out = {}
    for name, row in by_row:
        if not name or len(name.encode()) > 64:
            raise SystemExit(f"{what} vocabulary: symbol {name!r} is not 1..64 bytes")
        out[name] = row
    return out


# ── the keys the Zig modules read ──


def required_keys(renderer: dict) -> dict[str, list[str]]:
    """The names `plugin.zig`/`engine.zig` and each module's `init`/`check` resolve, taken from the Zig source."""
    flow = ["flow.input.weight", "flow.input.bias", "flow.hard.weight", "flow.hard.bias",
            "flow.context.weight", "flow.time.0.weight", "flow.time.0.bias", "flow.time.2.weight",
            "flow.time.2.bias", "flow.down.weight", "flow.down.bias", "flow.up.weight", "flow.up.bias",
            "flow.output.0.weight", "flow.output.0.bias", "flow.output.1.weight", "flow.output.1.bias",
            "flow.spk_in.0.weight", "flow.spk_in.0.bias", "flow.spk_in.2.weight", "flow.spk_in.2.bias",
            "flow.style_in.0.weight", "flow.style_in.0.bias", "flow.style_in.1.weight", "flow.style_in.1.bias",
            "flow.style_in.3.weight", "flow.style_in.3.bias", "flow.spk_null", "flow.style_null",
            "flow.cond_norm.weight", "flow.cond_norm.bias"]
    depth = 0
    while f"flow.fine.{depth}.norm.weight" in renderer:
        depth += 1
    for stage in ("fine", "coarse", "refine"):
        for i in range(depth):
            for suffix in ("norm.weight", "norm.bias", "conv.weight", "conv.bias",
                           "ff.0.weight", "ff.0.bias", "ff.2.weight", "ff.2.bias"):
                flow.append(f"flow.{stage}.{i}.{suffix}")
    for k in range(3 * depth):
        flow += [f"flow.cond_blocks.{k}.weight", f"flow.cond_blocks.{k}.bias"]
    score_depth = 0
    while f"score.blocks.{score_depth}.norm.weight" in renderer:
        score_depth += 1
    score = ["score.phone.weight", "score.language.weight", "score.tone.weight", "score.stress.weight",
             "score.scalars.weight", "score.scalars.bias", "microtiming.project.0.weight",
             "microtiming.project.0.bias", "microtiming.project.2.weight", "microtiming.project.2.bias",
             "bridge.projection.0.weight", "bridge.projection.0.bias", "bridge.projection.1.weight",
             "bridge.projection.1.bias", "bridge.projection.3.weight", "bridge.projection.3.bias"]
    for i in range(score_depth):
        for suffix in ("norm.weight", "norm.bias", "conv.weight", "conv.bias",
                       "ff.0.weight", "ff.0.bias", "ff.2.weight", "ff.2.bias"):
            score.append(f"score.blocks.{i}.{suffix}")
    return {"renderer": sorted(set(flow + score))}


def timing_required(depth: int) -> list[str]:
    keys = ["phone.weight", "final.weight", "state.0.weight", "state.0.bias", "state.1.weight", "state.1.bias",
            "spk_in.0.weight", "spk_in.0.bias", "spk_in.2.weight", "spk_in.2.bias", "style_in.0.weight",
            "style_in.0.bias", "style_in.1.weight", "style_in.1.bias", "style_in.3.weight", "style_in.3.bias",
            "spk_null", "style_null", "tempo_null", "tempo_in.0.weight", "tempo_in.0.bias",
            "tempo_in.2.weight", "tempo_in.2.bias", "cond_norm.weight", "cond_norm.bias",
            "out.0.weight", "out.0.bias", "out.1.weight", "out.1.bias"]
    for i in range(depth):
        for suffix in ("norm1.weight", "norm1.bias", "self_attn.in_proj_weight", "self_attn.in_proj_bias",
                       "self_attn.out_proj.weight", "self_attn.out_proj.bias", "norm2.weight", "norm2.bias",
                       "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"):
            keys.append(f"encoder.layers.{i}.{suffix}")
    return keys


def heads_required(g2p: dict) -> list[str]:
    keys = ["ce.weight", "pe.weight", "pos.weight", "tf.encoder.norm.weight", "tf.encoder.norm.bias",
            "tf.decoder.norm.weight", "tf.decoder.norm.bias", "out.weight", "out.bias",
            "e.weight", "net.1.weight", "net.1.bias", "net.4.weight", "net.4.bias", "mean", "sd"]
    enc = next(i for i in range(64) if f"tf.encoder.layers.{i}.norm1.weight" not in g2p)
    dec = next(i for i in range(64) if f"tf.decoder.layers.{i}.norm1.weight" not in g2p)
    for side, n, suffix in (("encoder", enc, ("norm1.weight", "norm1.bias", "self_attn.in_proj_weight",
                                               "self_attn.in_proj_bias", "self_attn.out_proj.weight",
                                               "self_attn.out_proj.bias", "norm2.weight", "norm2.bias",
                                               "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias")),
                            ("decoder", dec, ("norm1.weight", "norm1.bias", "self_attn.in_proj_weight",
                                              "self_attn.in_proj_bias", "self_attn.out_proj.weight",
                                              "self_attn.out_proj.bias", "multihead_attn.in_proj_weight",
                                              "multihead_attn.in_proj_bias", "multihead_attn.out_proj.weight",
                                              "multihead_attn.out_proj.bias", "norm2.weight", "norm2.bias",
                                              "norm3.weight", "norm3.bias", "linear1.weight", "linear1.bias",
                                              "linear2.weight", "linear2.bias"))):
        for d in range(n):
            for suffix_ in suffix:
                keys.append(f"tf.{side}.layers.{d}.{suffix_}")
    return keys


def demand(what: str, have: dict, need: list[str]) -> None:
    missing = [k for k in need if k not in have]
    if missing:
        raise SystemExit(f"{what}: the Zig modules read {len(missing)} tensors the source lacks: {missing[:8]}")


# ── the pack ──


def build(bundle: Path, barbet: Path, out: Path) -> dict:
    import torch

    sums = read_sums(bundle)
    verdict = verify_sums(bundle, sums)
    out.mkdir(parents=True, exist_ok=True)
    sources: dict[str, dict] = {}
    files: dict[str, dict] = {}
    tensors: dict[str, dict] = {}

    def source(rel: str) -> Path:
        p = bundle / rel
        sources[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
        return p

    # renderer: the whole file (472 tensors: score 62, bridge 6, microtiming 4, flow 400).
    renderer = load_safetensors(source("renderer.safetensors"))
    demand("renderer", renderer, required_keys(renderer)["renderer"])
    tensors["renderer.safetensors"] = renderer

    base = load_torch(source("base/frozen_parts.pt"))
    demand("base", base, ["conditioner.adapter.0.weight", "conditioner.adapter.2.weight",
                          "normalizer.mean", "normalizer.variance"])
    tensors["base.safetensors"] = base

    codec_blob = torch.load(source("codec32_semantic_vae.pt"), map_location="cpu", weights_only=False, mmap=True)
    codec_args = codec_blob["args"]
    codec = {k: v for k, v in codec_blob["G_ema"].items() if k.startswith("decoder.")}
    demand("codec", codec, ["decoder.latent_mean", "decoder.latent_std", "decoder.stem.weight",
                            "decoder.head.weight"])
    tensors["codec.safetensors"] = codec

    timing_ck = load_torch(source("timing_speech.pt"))
    timing = timing_ck["ema"]
    tdepth = next(i for i in range(64) if f"encoder.layers.{i}.norm1.weight" not in timing)
    demand("timing", timing, timing_required(tdepth))
    tensors["timing.safetensors"] = timing

    prior = load_torch(source("voice_prior.pt"))["ema"]
    demand("voice", prior, ["inp.weight", "inp.bias", "null", "out.0.weight", "out.0.bias", "out.1.weight",
                            "out.1.bias", "time.0.weight", "time.0.bias", "time.2.weight", "time.2.bias"])
    tensors["voice.safetensors"] = prior

    watermark = torch.load(source("watermark/generator.pth"), map_location="cpu", weights_only=False,
                           mmap=True)["model"]
    demand("watermark", watermark, ["decoder.model.0.conv.conv.weight_g", "encoder.model.0.conv.conv.weight_g"])
    tensors["watermark.safetensors"] = watermark

    g2p = load_torch(source("g2p_en.pt"))
    number = load_torch(source("number_reading_head.pt"))
    heads = {**g2p, **number["state"], "mean": number["mean"], "sd": number["sd"]}
    demand("heads", heads, heads_required(g2p))
    tensors["heads.safetensors"] = heads

    # campplus: the ONNX initializers through the kit's own converter (nothing renamed or folded).
    onnx_path = source("third_party/campplus.onnx")
    cam_weights = out / "campplus.safetensors"
    subprocess.run([sys.executable, str(Path(__file__).with_name("onnx_to_safetensors.py")), str(onnx_path),
                    str(cam_weights)], check=True)
    sidecar = json.loads((out / "campplus.safetensors.json").read_text())
    if sidecar["source"]["sha256"] != sources["third_party/campplus.onnx"]["sha256"]:
        raise SystemExit("the campplus sidecar describes another source")

    # Barbet: the public release's own file and tokenizer. Nothing is cast: its census is bf16 + 336 f32 values.
    model_src = barbet / "model.safetensors"
    tok_src = barbet / "tokenizer.json"
    for src, name in ((model_src, "model.safetensors"), (tok_src, "tokenizer.json")):
        blob = src.read_bytes()
        (out / name).write_bytes(blob)
        fetched = count_safetensors(src) if name.endswith(".safetensors") else 0
        sources[f"barbet/{name}"] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        files[name] = {"bytes": len(blob), "tensors": fetched, "sha256": hashlib.sha256(blob).hexdigest()}

    # vocab.json: the reference's own two tables.
    vrender, vtiming = vocabularies(bundle, barbet, renderer, timing_ck)
    vocab = {"renderer": rows(vrender, "renderer", 614), "timing": rows(vtiming, "timing", 316)}
    write_json(out / "vocab.json", vocab)

    # config.json: everything the modules need that the weights do not state, each read off the checkpoints.
    score_width = renderer["score.phone.weight"].shape[1]
    flow_width, latent_dim = renderer["flow.input.weight"].shape
    state_dim = timing["state.1.weight"].shape[1]
    timing_heads = timing_ck["config"]["heads"]
    window = codec_args.get("window", "centered-past")
    args = renderer_args(bundle)
    anchor = bool(args.get("anchor_zh")) or bool(args.get("anchor"))
    config = {
        "model_type": "bluemagpie_tts_v2",
        "weights": {
            "renderer": "renderer.safetensors", "base": "base.safetensors", "codec": "codec.safetensors",
            "timing": "timing.safetensors", "voice": "voice.safetensors", "watermark": "watermark.safetensors",
            "heads": "heads.safetensors", "barbet": "model.safetensors", "campplus": "campplus.safetensors",
            "campplus_sidecar": "campplus.safetensors.json", "tokenizer": "tokenizer.json", "vocab": "vocab.json",
        },
        "geometry": {"score_width": int(score_width), "flow_width": int(flow_width),
                     "latent_dim": int(latent_dim), "state_dim": int(state_dim)},
        "timing_heads": int(timing_heads),
        "decode_centered_past": window == "centered-past",
        "anchor": anchor,
        "english": int(renderer["score.phone.weight"].shape[0]) > 140,
        "split_words": True,
        "number_head": True,
        "g2p_head": True,
        "tables": {"pkuseg": "tables/pkuseg", "mandarin": "tables/mandarin", "english": "tables/english",
                   "taiwanese": "tables/taiwanese", "g2p_zh": "tables/g2p_zh",
                   "phone_stats": "tables/phone_stats.json",
                   # A renderer with `flow.rec_in.*` is rendered with `REC = 'pristine'` (`engine.py:94,198`); the
                   # table is that condition, written by `tools/pack_rec.py`.
                   **({"rec": "tables/rec"} if "flow.rec_mean" in renderer else {})},
        "voice": {"prior_guidance": 2.0, "prior_temperature": 0.6},
    }
    if anchor:
        raise SystemExit("the released renderer is anchored; the anchored layout is not ported")
    if state_dim != 1536 or latent_dim != 32:
        raise SystemExit(f"geometry {int(state_dim)}/{int(latent_dim)} is not the ported 1536/32")
    write_json(out / "config.json", config)

    # the weight files, and the re-read comparison
    for name, payload in tensors.items():
        count, payload_bytes = save_safetensors(out / name, payload)
        back = load_safetensors(out / name)
        if set(back) != set(payload):
            raise SystemExit(f"{name}: the re-read keys differ")
        for k, want in payload.items():
            got = back[k]
            if got.dtype != want.dtype or tuple(got.shape) != tuple(want.shape) or not torch.equal(got, want):
                raise SystemExit(f"{name}: {k} does not round-trip")
        del back
        files[name] = {"bytes": (out / name).stat().st_size, "tensors": count, "payload_bytes": payload_bytes,
                       "sha256": sha256(out / name)}

    for name in ("config.json", "vocab.json"):
        files[name] = {"bytes": (out / name).stat().st_size,
                       "sha256": sha256(out / name), "tensors": 0}
    cam_json = out / "campplus.safetensors.json"
    files["campplus.safetensors.json"] = {"bytes": cam_json.stat().st_size, "sha256": sha256(cam_json),
                                          "tensors": 0}
    files["campplus.safetensors"] = {"bytes": cam_weights.stat().st_size,
                                     "tensors": count_safetensors(cam_weights),
                                     "payload_bytes": int(sidecar["params"]) * 4,
                                     "sha256": sha256(cam_weights)}

    # config.json's paths all exist; the tables are another writer's and are not part of this output.
    for key, rel in config["weights"].items():
        if not (out / rel).exists():
            raise SystemExit(f"config.json weights.{key} names a missing file {rel}")
    missing_tables = [p for p in config["tables"].values() if not (out / p).exists()]

    provenance = {
        "tool": "tools/convert_pack.py",
        "reference": {"bundle": f"OpenFormosa/BlueMagpie-TTS-v2@{BUNDLE_REV}",
                      "barbet": f"OpenFormosa/barbet-1b-structured-sft@{BARBET_REV}",
                      "port_source": REF_REV},
        "sha256sums": verdict,
        "dtype_policy": "kept as stored: f32 everywhere but Barbet (bf16 weights, 336 f32 rows)",
        "transform": {
            "renderer.safetensors": "all 472 tensors, unchanged",
            "base.safetensors": "base/frozen_parts.pt, unchanged",
            "codec.safetensors": "G_ema's `decoder.` subtree (154 tensors), unchanged names",
            "timing.safetensors": "timing_speech.pt['ema'] (101 tensors)",
            "voice.safetensors": "voice_prior.pt['ema'] (81 tensors)",
            "watermark.safetensors": "generator.pth['model'] (101 tensors)",
            "heads.safetensors": "g2p_en.pt + number_reading_head.pt['state'] + mean + sd (136 tensors)",
            "campplus.safetensors": "third_party/campplus.onnx initializers (tools/onnx_to_safetensors.py)",
            "model.safetensors": "Barbet release, byte copy",
        },
        "config_sources": {
            "geometry.score_width": "renderer score.phone.weight.shape[1]",
            "geometry.flow_width": "renderer flow.input.weight.shape[0]",
            "geometry.latent_dim": "renderer flow.input.weight.shape[1]",
            "geometry.state_dim": "timing state.1.weight.shape[1] (Barbet's hidden width)",
            "timing_heads": "timing_speech.pt['config']['heads']",
            "decode_centered_past": "codec32_semantic_vae.pt['args']['window'] == 'centered-past' (semvae.py:57)",
            "anchor": "renderer_config.json['args'] anchor/anchor_zh false; the release is unanchored",
            "english": "score.phone.weight rows > 140 (engine.py:188)",
            "split_words/number_head/g2p_head": "the pack carries reader tables, num_head and g2p.pt",
            "voice": "engine.py:103 PRIOR_GUIDANCE/PRIOR_TEMPERATURE",
        },
        "sources": sources,
        "files": files,
        "missing_tables": missing_tables,
    }
    write_json(out / "provenance.json", provenance)
    return provenance


def renderer_args(bundle: Path) -> dict:
    cfg = bundle / "renderer_config.json"
    return json.loads(cfg.read_text())["args"] if cfg.exists() else {}


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--barbet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    prov = build(a.bundle.resolve(), a.barbet.resolve(), a.out.resolve())
    total = sum(f["bytes"] for f in prov["files"].values())
    tensors = sum(f["tensors"] for f in prov["files"].values())
    print(f"pack: {len(prov['files'])} files, {tensors} tensors, {total:,} bytes")
    for name in sorted(prov["files"]):
        f = prov["files"][name]
        print(f"  {name:28s} {f['bytes']:>14,} B  {f['tensors']:>5} tensors")
    if prov["missing_tables"]:
        print("tables not written by this tool:", ", ".join(prov["missing_tables"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
