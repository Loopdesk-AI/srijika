"""Tile <-> tensor conventions shared by every Srijika component.

Tiles are uint8 [128,128], white ink on black. The diffusion UNet consumes
them in [-1,1]; the Lipika style encoder consumes recognizer-style
[3,224,224] crops in [0,1], black ink on white.
"""

from __future__ import annotations

import numpy as np
import torch

CANVAS = 128
REF_SIZE = 224
_PAD = (REF_SIZE - CANVAS) // 2


def to_unit_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 white-on-black [128,128] -> float [1,128,128] in [-1,1]."""
    return torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0).unsqueeze(0)


def to_ref_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 white-on-black [128,128] -> recognizer-style [3,224,224] in [0,1]:
    invert to black-on-white, paste centered on white canvas (no resize)."""
    canvas = np.full((REF_SIZE, REF_SIZE), 255, dtype=np.uint8)
    canvas[_PAD:_PAD + CANVAS, _PAD:_PAD + CANVAS] = 255 - img
    t = torch.from_numpy(canvas.astype(np.float32) / 255.0)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def to_u8(x: torch.Tensor) -> np.ndarray:
    """[1,128,128] or [128,128] tensor in [-1,1] -> uint8 tile."""
    if x.dim() == 3:
        x = x[0]
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
