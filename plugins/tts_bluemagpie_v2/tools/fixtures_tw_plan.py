#!/usr/bin/env python3
"""The reference's plan of the two `[台語]` corpus cases, for `engine_plan.zig`'s and `frontend.zig`'s tests.

`engine.synth` routes a text that starts with `[台語]` through the phone path and swaps three things for that
request (`renderer-v5/engine.py:1022-1030,308-311`): no recording condition, `TAIL_GUIDANCE_NAN` and
`END_PAUSE_NAN`, both off, so `plan_chunk` gets `tail=None` and the model's own trailing pause stands. The corpus
renders `t_tag_short` at 360 ticks and `t_tag_long` at 534; the plugin's plan had the 0.3 s end pause instead.

The recorded run is `run_case.py`'s render mode (`/tmp/bm/v2/parity/ref/<id>/prepares.json`): every `_prepare` of
the request. The entry this keeps is the chunk's own render, the one full prepare with a speaker mask (the anchor
pass before it renders without a speaker, and `_layout`'s natural plan is `plan_only`).

    /tmp/bm/venv-convert/bin/python tools/fixtures_tw_plan.py
      writes /tmp/bm/v2/fx/twplan/twplan.json (BLUEMAGPIE_V2_TWPLAN_FIXTURE points at it)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IDS = ["t_tag_short", "t_tag_long"]
REF_REV = "458703a485"


def one(units):
    """The planned unit rows -> per-phone ticks, the n + 1 pauses, and the phones' characters. A silence row is the
    pause after the phone before it (the first row's pause is the lead), so the slots follow the phones in order."""
    durs, pauses, chars = [], [0], []
    for symbol, ticks, _stress, char in units:
        if symbol == "<silence>":
            pauses[-1] += ticks
            continue
        durs.append(ticks)
        chars.append(char)
        pauses.append(0)
    return durs, pauses, chars


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parity", default="/tmp/bm/v2/parity", help="the corpus and the recorded reference plans")
    ap.add_argument("--out", default="/tmp/bm/v2/fx/twplan/twplan.json")
    args = ap.parse_args()
    parity = Path(args.parity)
    corpus = {c["id"]: c for c in json.loads((parity / "corpus.json").read_text())}
    cases = []
    for cid in IDS:
        prepares = json.loads((parity / "ref" / cid / "prepares.json").read_text())
        full = [p for p in prepares if not p["plan_only"] and p.get("units") and p["masks"]["spk_mask"]]
        if len(full) != 1:
            raise SystemExit(f"{cid}: {len(full)} chunk prepares, not 1")
        p = full[0]
        durs, pauses, chars = one(p["units"])
        info = p["info"]
        if sum(durs) + sum(pauses) != info["ticks"]:
            raise SystemExit(f"{cid}: {sum(durs) + sum(pauses)} ticks, the record says {info['ticks']}")
        cases.append(dict(id=cid, tag_text=corpus[cid]["text"], text=p["text"], seed=corpus[cid]["seed"],
                          steps=corpus[cid]["steps"], cfg=corpus[cid]["cfg"], durs=durs, pauses=pauses,
                          chars=chars, ticks=info["ticks"], fade=info["fade"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"reference": REF_REV, "cases": cases}, ensure_ascii=False))
    print(f"[twplan] {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
