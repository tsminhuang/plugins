#!/usr/bin/env python3
"""Record torch's CPU standard-normal stream for the shapes this plugin draws.

Every draw of the request path is a fresh `torch.Generator(device='cpu').manual_seed(seed)` over a contiguous
float32 tensor (`renderer-v5/voice_prior.py:63-64`, `renderer-v5/engine.py:861,876,879,915`, `renderer-v6/timing_flow.py:64`),
so a case is a seed and a length. The lengths cover both kernels of `ATen/native/cpu/DistributionTemplates.h:169-235`:
fewer than 16 elements take the per-element Box-Muller of `DistributionsHelper.h:173-198`, 16 and more take the
16-wide fill whose last block is redrawn from fresh uniforms when the count is not a multiple of 16.

    /tmp/bm/venv-convert/bin/python tools/fixtures_rng.py
      writes /tmp/bm/v2/fx/rng/rng.json (BLUEMAGPIE_V2_RNG_FIXTURE points at it)

The uniform streams are recorded too, so a mismatch says whether the word sequence or the Box-Muller moved:
`rand` float32 is the low 24 bits of one word times 2**-24 (`TransformationHelper.h:85-90`); float64 is two words
joined and masked to 53 bits (`CPUGeneratorImpl::random64`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

SEEDS = [0, 1, 2, 4294967295]
COUNTS = [15, 16, 17, 33, 192, 146 * 32, 4675]


def draws(seed: int, count: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(count, generator=g, dtype=torch.float32)


def uniforms(seed: int, count: int = 40) -> tuple[list[float], list[float]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    f32 = torch.rand(count, generator=g, dtype=torch.float32).tolist()
    g = torch.Generator(device="cpu").manual_seed(seed)
    f64 = torch.rand(count, generator=g, dtype=torch.float64).tolist()
    return f32, f64


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="/tmp/bm/v2/fx/rng/rng.json")
    args = ap.parse_args()
    cases = [{"seed": s, "count": n, "normal": draws(s, n).tolist()} for s in SEEDS for n in COUNTS]
    uni = []
    for s in SEEDS:
        f32, f64 = uniforms(s)
        uni.append({"seed": s, "float32": f32, "float64": f64})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"torch": torch.__version__, "cases": cases, "uniforms": uni}))
    print(f"[rng] {len(cases)} cases, {len(uni)} uniform streams -> {out}")


if __name__ == "__main__":
    main()
