#!/usr/bin/env python3
"""The reference anchor pass of the cue cases, for `frontend.zig`'s live test.

`Engine._layout` renders chunk 0 once to pick the voice (`renderer-v5/engine.py:970-977`) before the time line
attaches a `lead` to the chunk's control (`:1004`). The plugin's anchor pass must render the same waveform, so the
test renders the two cue texts through the real pack and compares the anchor it hands the speaker encoder with
the reference's own: its length in samples, and the CAM++ embedding of it (the voice the chunks then use).

The recorded run is probe_all_anchor.py's (`/tmp/bm/v2/parity/ref_anchor2d`), one engine load on CPU, the first
`eng.cam` call of each corpus case. The two ids below are the corpus cases whose first chunk starts at a cue, so
the reference and the plugin both assign it `lead=3` while the reference's anchor is rendered without one.

    /tmp/bm/venv-convert/bin/python tools/fixtures_anchor.py
      writes /tmp/bm/v2/fx/anchor/anchor.json (BLUEMAGPIE_V2_ANCHOR_FIXTURE points at it)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IDS = ["k_cue0", "k_cue_mid"]
REF_REV = "458703a485"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parity", default="/tmp/bm/v2/parity", help="the corpus and the recorded reference anchors")
    ap.add_argument("--out", default="/tmp/bm/v2/fx/anchor/anchor.json")
    args = ap.parse_args()
    parity = Path(args.parity)
    corpus = {c["id"]: c for c in json.loads((parity / "corpus.json").read_text())}
    cases = []
    for cid in IDS:
        c = corpus[cid]
        anchor = np.load(parity / "ref_anchor2d" / f"{cid}.anchor.npy")
        spk = np.load(parity / "ref_anchor2d" / f"{cid}.spk.npy").astype(np.float32).reshape(-1)
        if spk.size != 192:
            raise SystemExit(f"{cid}: spk is {spk.size} values, not 192")
        cases.append(dict(id=cid, text=c["text"], description=c.get("description"), seed=c["seed"],
                          steps=c["steps"], cfg=c["cfg"], anchor_samples=int(anchor.size),
                          spk=[float(x) for x in spk]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"reference": REF_REV, "cases": cases}, ensure_ascii=False))
    print(f"[anchor] {len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
