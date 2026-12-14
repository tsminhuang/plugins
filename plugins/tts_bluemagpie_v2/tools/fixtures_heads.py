#!/usr/bin/env python3
"""The fixture of heads.zig: the English letter-to-phone transformer and the number-reading head.

    fixtures_heads.py <out directory>          writes heads.json and heads.safetensors there

The speech bundle is gated, so nothing here is a trained weight: `Net()` and `Head()` from the reference are
constructed unchanged and seeded, giving its release geometry at random f32. The same script reruns with the real
checkpoints once `renderer-v6/models/g2p.pt` and `reading/models/num_head.pt` exist. The one thing the real files
settle and this fixture cannot is the shape of `mean`/`sd` in `num_head.pt` (`num_reader.py:35-37` reads them as
stored); they are written here as one value per state dimension (4 * 1536 = 6144 as `decide` stacks them), which is the shape
`decide` divides by before the 32-row digit embedding is concatenated.

Every number in heads.json comes from reference code at 458703a485: `Net.encode`, `Net.decode`, `G2P.nbest` run
through `G2P`'s own loader, and `Head.forward`. The two key spaces do not collide (`ce/pe/pos/tf/out` against
`e/net/mean/sd`), so one safetensors file carries both, with the reference's own names.

    BLUEMAGPIE_V2_REPO=<a BlueMagpie-TTS-v2 checkout> fixtures_heads.py /tmp/bm/v2/fx/heads
"""

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

REPO = Path(os.environ.get("BLUEMAGPIE_V2_REPO", Path.home() / "tmp/bluemagpie-v2/repo"))
REFERENCE = "OpenFormosa/BlueMagpie-TTS-v2@458703a485"
SEED = 20261234   # chosen so the untrained search ends sentences (`nbest` needs EOS to fill its n-best list)
WORDS = ["tiktok", "elon", "uniqlo", "chatgpt", "zzyzx"]


def load_reference():
    """g2p.py and num_reader.py import their siblings by a plain import, so their folders go on the path."""
    sys.path.insert(0, str(REPO / "renderer-v6"))
    sys.path.insert(0, str(REPO / "reading"))
    import g2p
    import num_reader

    return g2p, num_reader


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    g2p, num_reader = load_reference()
    torch.manual_seed(SEED)

    net = g2p.Net().eval()
    head = num_reader.Head().eval()
    weights = {k: v.detach().float().contiguous() for k, v in net.state_dict().items()}
    weights |= {k: v.detach().float().contiguous() for k, v in head.state_dict().items()}
    # The checkpoint's own normalisation (`num_reader.py:35-37`); the real shape is unknown until the bundle lands.
    weights["mean"] = torch.randn(4 * 1536) * 0.5
    weights["sd"] = torch.rand(4 * 1536) + 0.5
    save_file(weights, str(out / "heads.safetensors"))

    inputs, outputs = {}, {}

    # A padded batch through the whole net: `forward` = `decode(encode(x), x == 0, y)` (`g2p.py:72-74`).
    words = ["tiktok", "elon"]
    x = torch.zeros(len(words), max(len(w) for w in words), dtype=torch.long)
    for i, w in enumerate(words):
        x[i, : len(w)] = torch.tensor([g2p.C2I[c] for c in w])
    phones = [["T", "IH1", "K", "T", "AA", "K"], ["EH1", "L", "AH", "N"]]
    y = torch.zeros(len(words), max(len(p) for p in phones) + 2, dtype=torch.long)
    for i, p in enumerate(phones):
        y[i, : len(p) + 2] = torch.tensor([1] + [g2p.P2I[q] for q in p] + [2])
    with torch.no_grad():
        enc = net.encode(x)
        logits = net(x, y)
    inputs["encode_x"] = x.tolist()
    outputs["encode"] = enc.tolist()
    inputs["decode_x"], inputs["decode_y"] = x.tolist(), y.tolist()
    outputs["decode"] = logits.tolist()

    # The number head: four stacked Barbet states per integer, an embedding of the digit count, argmax over two
    # classes (`num_reader.py:23-29, 63-68`).
    states = torch.randn(3, 4 * 1536)
    digits = torch.tensor([2, 3, 8])   # `decide` caps the count at 8 (`num_reader.py:65`)
    mean, sd = weights["mean"], weights["sd"]
    with torch.no_grad():
        num_logits = head((states - mean) / sd, digits)
    inputs["num_x"] = states.tolist()
    inputs["num_n"] = digits.tolist()
    inputs["num_mean"], inputs["num_sd"] = mean.tolist(), sd.tolist()
    outputs["num_logits"] = num_logits.tolist()

    # `G2P.nbest` through its own loader, so the search is the reference's loop verbatim.
    tmp = out / "_g2p.pt"
    torch.save(net.state_dict(), tmp)
    try:
        model = g2p.G2P(tmp, device="cpu")
    finally:
        tmp.unlink()

    # The letter table as the reference maps it, and `G2P.letters` on mixed case, an apostrophe and an
    # over-long word (`g2p.py:72-73`: lower case, C2I only, at most 40).
    for name, sample in {"mixed": "TikTok!", "apostrophe": "O'Neill", "long": "x" * 45}.items():
        inputs[f"letters:{name}"] = [g2p.C2I[c] for c in g2p.G2P.letters(sample)]
    inputs["nbest_words"] = WORDS
    inputs["nbest_k"], inputs["nbest_beam"], inputs["nbest_maxlen"] = 4, 8, 48
    words_out = {}
    for w in WORDS:
        alts = model.nbest(w, 4)
        words_out[w] = [(" ".join(p), round(s, 3)) for p, s in alts]
        outputs[f"nbest:{w}"] = " | ".join(" ".join(p) for p, _ in alts)
        outputs[f"scores:{w}"] = [s for _, s in alts]

    # The score tensor the search saw, one step at a time, for the MLX-free replay of its order. `nbest` calls
    # `F.log_softmax` and `net.decode` by attribute, so wrapping them records exactly what the loop consumed.
    trace_word = "tiktok"
    steps, beams_per_step = [], []

    def rec_decode(mem, xmask, y):
        beams_per_step.append(y)
        return original_decode(mem, xmask, y)

    original_decode, original_log_softmax = model.net.decode, F.log_softmax

    def rec_log_softmax(v, dim):
        rows = original_log_softmax(v, dim)
        steps.append(rows.reshape(-1).tolist())
        return rows

    model.net.decode = rec_decode
    F.log_softmax = rec_log_softmax
    try:
        model.cache.clear()
        replayed = [(" ".join(p), round(s, 3)) for p, s in model.nbest(trace_word, 4)]
    finally:
        F.log_softmax = original_log_softmax
        del model.net.decode
    assert replayed == words_out[trace_word], f"{trace_word}: the traced search disagrees with nbest"

    (out / "heads.json").write_text(
        json.dumps(
            {
                "module": "heads",
                "weights": "heads.safetensors",
                "reference": REFERENCE,
                "seed": SEED,
                "tables": {"chars": g2p.CHARS, "phones": g2p.PHONES},
                "geometry": {
                    "chars": len(g2p.CHARS),
                    "phones": len(g2p.PHONES),
                    "d": 256,
                    "layers": 4,
                    "heads": 4,
                    "pos": 64,
                    "digit_rows": 9,
                    "digit_dim": 32,
                    "hidden": 512,
                    "states": 4 * 1536,
                },
                "inputs": inputs,
                "outputs": outputs,
                "trace": {
                    "word": trace_word,
                    "beams": [len(b) for b in beams_per_step],
                    "width": [b.shape[1] for b in beams_per_step],
                    "tokens": [t for b in beams_per_step for row in b.tolist() for t in row],
                    "lp": [v for row in steps for v in row],
                },
            }
        )
    )
    print(f"wrote {out / 'heads.json'} and heads.safetensors; {len(steps)} search steps of {trace_word}")


def real(out: Path, bundle: Path, weights: Path) -> None:
    """The released `g2p_en.pt` and `number_reading_head.pt`, on real words and real Barbet states."""
    import fixtures_real
    from safetensors.torch import load_file

    fixtures_real.bootstrap(REPO)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    g2p, num_reader = load_reference()

    net = g2p.Net().eval()
    g2p_state = {k: v.float() for k, v in load_file(str(weights / "heads.safetensors")).items()
                 if not k.startswith(("e.", "net.", "mean", "sd"))}
    net.load_state_dict(g2p_state)
    head = num_reader.Head().eval()
    head.load_state_dict({k: v.float() for k, v in load_file(str(weights / "heads.safetensors")).items()
                          if k.startswith(("e.", "net."))})
    all_weights = load_file(str(weights / "heads.safetensors"))
    mean, sd = all_weights["mean"], all_weights["sd"]
    save_file({**{k: v.contiguous() for k, v in net.state_dict().items()},
               **{k: v.contiguous() for k, v in head.state_dict().items()},
               "mean": mean.contiguous(), "sd": sd.contiguous()}, str(out / "heads.safetensors"))

    inputs, outputs = {}, {}
    words = ["tiktok", "elon"]
    x = torch.zeros(len(words), max(len(w) for w in words), dtype=torch.long)
    for i, w in enumerate(words):
        x[i, : len(w)] = torch.tensor([g2p.C2I[c] for c in w])
    phones = [["T", "IH1", "K", "T", "AA", "K"], ["EH1", "L", "AH", "N"]]
    y = torch.zeros(len(words), max(len(p) for p in phones) + 2, dtype=torch.long)
    for i, p in enumerate(phones):
        y[i, : len(p) + 2] = torch.tensor([1] + [g2p.P2I[q] for q in p] + [2])
    with torch.no_grad():
        enc = net.encode(x)
        logits = net(x, y)
    inputs["encode_x"] = x.tolist()
    outputs["encode"] = enc.tolist()
    inputs["decode_x"], inputs["decode_y"] = x.tolist(), y.tolist()
    outputs["decode"] = logits.tolist()

    hidden = fixtures_real.barbet_hidden()
    states = torch.stack([hidden[1:5], hidden[5:9], hidden[9:13]]).reshape(3, 4 * 1536)
    digits = torch.tensor([4, 4, 4])
    with torch.no_grad():
        num_logits = head((states - mean) / sd, digits)
    inputs["num_x"] = states.tolist()
    inputs["num_n"] = digits.tolist()
    inputs["num_mean"], inputs["num_sd"] = mean.tolist(), sd.tolist()
    outputs["num_logits"] = num_logits.tolist()

    tmp = out / "_g2p.pt"
    torch.save(net.state_dict(), tmp)
    try:
        model = g2p.G2P(tmp, device="cpu")
    finally:
        tmp.unlink()
    for name, sample in {"mixed": "TikTok!", "apostrophe": "O'Neill", "long": "x" * 45}.items():
        inputs[f"letters:{name}"] = [g2p.C2I[c] for c in g2p.G2P.letters(sample)]
    inputs["nbest_words"] = WORDS
    inputs["nbest_k"], inputs["nbest_beam"], inputs["nbest_maxlen"] = 4, 8, 48
    for w in WORDS:
        alts = model.nbest(w, 4)
        outputs[f"nbest:{w}"] = " | ".join(" ".join(p) for p, _ in alts)
        outputs[f"scores:{w}"] = [s for _, s in alts]

    trace_word = "tiktok"
    steps, beams_per_step = [], []

    def rec_decode(mem, xmask, yy):
        beams_per_step.append(yy)
        return original_decode(mem, xmask, yy)

    original_decode, original_log_softmax = model.net.decode, F.log_softmax

    def rec_log_softmax(v, dim):
        rows = original_log_softmax(v, dim)
        steps.append(rows.reshape(-1).tolist())
        return rows

    model.net.decode = rec_decode
    F.log_softmax = rec_log_softmax
    try:
        model.cache.clear()
        replayed = [(" ".join(p), round(s, 3)) for p, s in model.nbest(trace_word, 4)]
    finally:
        F.log_softmax = original_log_softmax
        del model.net.decode
    assert replayed == [(" ".join(p), round(s, 3)) for p, s in model.nbest(trace_word, 4)]

    out.mkdir(parents=True, exist_ok=True)
    (out / "heads.json").write_text(json.dumps({
        "module": "heads",
        "weights": "heads.safetensors",
        "reference": REFERENCE,
        "weight_source": "checkpoint",
        "tables": {"chars": g2p.CHARS, "phones": g2p.PHONES},
        "geometry": {"chars": len(g2p.CHARS), "phones": len(g2p.PHONES), "d": 256, "layers": 4, "heads": 4,
                     "pos": 64, "digit_rows": 9, "digit_dim": 32, "hidden": 512, "states": 4 * 1536},
        "inputs": inputs,
        "outputs": outputs,
        "trace": {"word": trace_word, "beams": [len(b) for b in beams_per_step],
                  "width": [b.shape[1] for b in beams_per_step],
                  "tokens": [t for b in beams_per_step for row in b.tolist() for t in row],
                  "lp": [v for row in steps for v in row]},
    }))
    print(f"wrote {out / 'heads.json'} and heads.safetensors; {len(steps)} search steps of {trace_word}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    a = ap.parse_args()
    if a.weights is not None:
        real(a.out, a.bundle or Path.home() / "tmp/bluemagpie-v2/torch", a.weights)
    else:
        main(a.out)
