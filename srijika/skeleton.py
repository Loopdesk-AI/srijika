"""Medial-axis skeleton channel for v4 structure conditioning.

Why: the UNet conditions on the template raster, so structure and stroke
weight arrive entangled in one channel. On ultra-bold donors the model
must fatten strokes while preserving identity read from thin strokes --
it overshoots (AlfaSlab: styled tiles locked at ~2.8x template weight,
54% content-gate fallback, any guidance). A skeleton channel hands the
model structure explicitly, weight-invariant, so style tokens can carry
weight without erasing identity.

Zhang-Suen thinning, pure numpy (no scipy/skimage dependency), same
vectorized-neighbourhood style as harmonize.hole_area. Template strokes
are ~6-12px so it converges in <10 sweeps.
"""
from __future__ import annotations

import numpy as np

INK_THR = 64  # matches harmonize/content blank checks


def skeletonize(tile: np.ndarray, thr: int = INK_THR,
                max_iter: int = 64) -> np.ndarray:
    """uint8 [H,W] white-on-black glyph -> uint8 {0,255} 1px skeleton.

    Zhang-Suen: alternately delete south-east then north-west boundary
    pixels that have 2..6 ink neighbours and exactly one 0->1 transition
    around them (removal keeps connectivity), until stable.
    """
    img = (np.asarray(tile) > thr).astype(np.uint8)
    if img.sum() == 0:
        return np.zeros(img.shape, np.uint8)
    p = np.pad(img, 1)
    for _ in range(max_iter):
        changed = False
        for phase in (0, 1):
            P2 = p[:-2, 1:-1]
            P3 = p[:-2, 2:]
            P4 = p[1:-1, 2:]
            P5 = p[2:, 2:]
            P6 = p[2:, 1:-1]
            P7 = p[2:, :-2]
            P8 = p[1:-1, :-2]
            P9 = p[:-2, :-2]
            core = p[1:-1, 1:-1]
            ring = [P2, P3, P4, P5, P6, P7, P8, P9]
            B = sum(x.astype(np.int16) for x in ring)
            A = sum(((ring[k] == 0) & (ring[(k + 1) % 8] == 1))
                    for k in range(8)).astype(np.int16)
            if phase == 0:
                c1 = (P2 & P4 & P6) == 0
                c2 = (P4 & P6 & P8) == 0
            else:
                c1 = (P2 & P4 & P8) == 0
                c2 = (P2 & P6 & P8) == 0
            m = (core == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if m.any():
                core[m] = 0  # view into p: updates propagate
                changed = True
        if not changed:
            break
    return (p[1:-1, 1:-1] * 255).astype(np.uint8)


def skeleton_tensor(tile_u8: np.ndarray) -> "torch.Tensor":  # noqa: F821
    """uint8 [H,W] -> [1,H,W] float tensor in [-1,1] (dataset convention)."""
    import torch

    sk = skeletonize(tile_u8).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(sk)[None]


def append_skeleton(content: "torch.Tensor") -> "torch.Tensor":  # noqa: F821
    """[N,1,H,W] content in [-1,1] -> [N,2,H,W] with skeleton channel.

    Inference-side helper: lets 1-channel call sites feed a skeleton-
    conditioned model without changing their interface.
    """
    import torch

    u8 = ((content.detach().cpu() + 1) * 127.5).round().byte().numpy()
    sks = [skeleton_tensor(u8[i, 0]) for i in range(u8.shape[0])]
    return torch.cat([content, torch.stack(sks).to(content.device,
                                                   content.dtype)], dim=1)
