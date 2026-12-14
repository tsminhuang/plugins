#!/usr/bin/env python3
"""The fixture of ops.zig and store.zig: torch's own results for the shared helpers and a small safetensors file.

    fixtures_ops.py <out directory>            writes ops.json and ops.safetensors there

No trained weight is involved: the inputs and the safetensors are seeded random tensors, so this fixture is the same
before and after the speech bundle is converted. torch is the reference for every number in ops.json.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261213)

    inputs, outputs = {}, {}

    x = torch.randn(3, 7)
    inputs["x"] = x.tolist()
    outputs["gelu"] = F.gelu(x).tolist()

    # A causal depthwise Conv1d(k=3, dilation=2, groups=5) over the time axis of [B, T, C]: CausalConv1d pads left.
    cx = torch.randn(2, 11, 5)
    w = torch.randn(5, 1, 3) * 0.5
    b = torch.randn(5) * 0.5
    dilation = 2
    inputs["conv_x"], inputs["conv_w"], inputs["conv_b"] = cx.tolist(), w.tolist(), b.tolist()
    inputs["conv_dilation"] = dilation
    outputs["conv"] = F.conv1d(
        F.pad(cx.transpose(1, 2), (dilation * 2, 0)), w, b, dilation=dilation, groups=5
    ).transpose(1, 2).tolist()

    # The renderer's time embedding (renderer-v2/model_v2.py:70-73) and the voice prior's (voice_prior.py:47).
    t = torch.tensor([[0.375]])
    phase = t * torch.exp(torch.arange(16) * (-math.log(10000) / 15))[None] * 1000
    inputs["t_flow"] = t.tolist()
    outputs["fourier_flow"] = torch.cat([phase.sin(), phase.cos()], -1).tolist()
    t2 = torch.tensor([0.2, 0.9])
    phase2 = t2[:, None] * 1000 * torch.exp(torch.arange(32) * (-math.log(1000.0) / 31))[None]
    inputs["t_prior"] = t2.tolist()
    outputs["fourier_prior"] = torch.cat([phase2.sin(), phase2.cos()], -1).tolist()

    # The store: an f32 weight and bias under one prefix, a bf16 table under another.
    lin_w, lin_b = torch.randn(4, 3), torch.randn(4)
    lx = torch.randn(2, 5, 3)
    inputs["lin_x"] = lx.tolist()
    outputs["lin"] = F.linear(lx, lin_w, lin_b).tolist()
    save_file(
        {
            "lin.weight": lin_w.contiguous(),
            "lin.bias": lin_b.contiguous(),
            "emb.weight": torch.randn(6, 3).to(torch.bfloat16).contiguous(),
        },
        str(out / "ops.safetensors"),
    )

    (out / "ops.json").write_text(
        json.dumps(
            {
                "module": "ops",
                "weights": "ops.safetensors",
                "inputs": inputs,
                "outputs": outputs,
            }
        )
    )
    print(f"wrote {out / 'ops.json'} and ops.safetensors")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
