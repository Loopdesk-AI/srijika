"""Style-from-image: segment letterforms out of a logo/poster crop -> ref tiles.

    refs = refs_from_logo("logo.png")            # [K,3,224,224] for StyleEncoder
    refs_from_logo("logo.png", debug="dbg.png")  # also writes tile montage

Pipeline: grayscale -> polarity via border median -> Otsu threshold ->
connected components (union-find) -> letter-sized blobs -> shrink-fit each
onto a 128px pack-convention tile (white ink on black).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

MAX_SIDE = 1200
TARGET_H = 50          # median letter ink height in the pack tiles
BASELINE_Y = 92        # pack convention: ink bottom sits on the baseline
CANVAS = 128


def _otsu(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = (np.arange(256) * hist).sum()
    sum_b = w_b = 0.0
    best_t, best_var = 127, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0 or w_b == total:
            continue
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / (total - w_b)
        var = w_b * (total - w_b) * (m_b - m_f) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected components via two-pass union-find."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nxt = 1
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            up = labels[y - 1, x] if y else 0
            left = labels[y, x - 1] if x else 0
            if up and left:
                ru, rl = find(up), find(left)
                labels[y, x] = ru
                if ru != rl:
                    parent[max(ru, rl)] = min(ru, rl)
            elif up or left:
                labels[y, x] = up or left
            else:
                parent.append(nxt)
                labels[y, x] = nxt
                nxt += 1
    remap = {}
    out = np.zeros_like(labels)
    n = 0
    for y in range(h):
        for x in range(w):
            l0 = labels[y, x]
            if not l0:
                continue
            r = find(l0)
            if r not in remap:
                n += 1
                remap[r] = n
            out[y, x] = remap[r]
    return out, n


def _split_wide(crop: np.ndarray) -> list[np.ndarray]:
    """Split a connected blob at weak-ink columns until letter-ish.

    Devanagari words hang off a continuous shirorekha, so for very wide
    blobs we force a cut at the weakest column even when no clean valley
    exists (the headline contributes roughly constant ink per column).
    """
    out, queue = [], [crop]
    while queue:
        c = queue.pop()
        h0, w0 = c.shape
        if w0 <= 1.2 * h0 or w0 < 24:
            out.append(c)
            continue
        col = c.astype(np.float32).sum(0)
        lo, hi = int(w0 * 0.25), int(w0 * 0.75)
        seg = col[lo:hi]
        cut = lo + int(seg.argmin())
        clean = seg.min() <= 0.35 * np.median(col[col > 0])
        if not clean and w0 <= 1.8 * h0:
            out.append(c)          # mildly wide, no valley; keep merged
            continue
        queue.append(c[:, :cut])
        queue.append(c[:, cut:])
    return out


def _trim(c: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(c)
    if len(ys) < 30:
        return None
    return c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]



def letter_tiles_from_image(path: str, k: int = 6,
                            debug: str | None = None) -> list[np.ndarray]:
    """Segment up to K letter-sized blobs -> 128px white-on-black tiles."""
    img = Image.open(path).convert("L")
    if max(img.size) > MAX_SIDE:
        r = MAX_SIDE / max(img.size)
        img = img.resize((int(img.width * r), int(img.height * r)),
                         Image.LANCZOS)
    g = np.asarray(img)

    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    bg = np.median(border)
    ink_is_dark = bg > 127
    t = _otsu(g)
    mask = (g < t) if ink_is_dark else (g > t)

    labels, n = _label(mask)
    if n == 0:
        raise ValueError("no ink found in the image")

    H = g.shape[0]
    blobs = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        bh, bw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        area = len(ys)
        if bh < 0.08 * H or bh > 0.95 * H:      # too small / whole-image
            continue
        if bw > 12.0 * bh or bh > 6.0 * bw:     # rules/strokes, not letters
            continue
        if area < 0.08 * bh * bw:               # frames / sparse noise
            continue
        blobs.append((xs.min(), ys.min(), xs.max(), ys.max(), i, area))
    if not blobs:
        raise ValueError("no letter-sized shapes found in the image")

    # prefer big blobs, keep left-to-right reading order
    blobs.sort(key=lambda b: -b[5])
    blobs = sorted(blobs[: k], key=lambda b: b[0])

    crops = []
    for x0, y0, x1, y1, i, _ in blobs:
        comp = (labels[y0:y1 + 1, x0:x1 + 1] == i)
        # anti-alias: use original grayscale ink where the component is
        sub = g[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
        ink = (255 - sub) if ink_is_dark else sub
        crop = np.where(comp, ink, 0).astype(np.uint8)
        for piece in _split_wide(crop):         # connected scripts
            piece = _trim(piece)
            if piece is not None and piece.shape[0] >= 0.06 * H:
                crops.append((x0, piece))
    crops = [c for _, c in sorted(crops[: k + 4], key=lambda t: t[0])][: k]

    tiles = []
    if crops:
        # one shared scale (median height -> TARGET_H) keeps relative letter
        # sizes; ink bottoms sit on the pack baseline like rendered refs
        med_h = float(np.median([c.shape[0] for c in crops]))
        for crop in crops:
            h0, w0 = crop.shape
            s = min(TARGET_H / med_h, (CANVAS - 16) / w0, 100 / h0)
            nh, nw = max(1, round(h0 * s)), max(1, round(w0 * s))
            small = np.asarray(Image.fromarray(crop).resize((nw, nh),
                                                            Image.LANCZOS))
            tile = np.zeros((CANVAS, CANVAS), np.uint8)
            oy = min(max(BASELINE_Y - nh, 0), CANVAS - nh)
            ox = (CANVAS - nw) // 2
            tile[oy:oy + nh, ox:ox + nw] = small
            m = int(tile.max())
            if 0 < m < 255:      # colored ink -> full-contrast like pack refs
                tile = (tile.astype(np.float32) * (255.0 / m)).round().astype(
                    np.uint8)
            tiles.append(tile)

    if debug:
        Image.fromarray(np.hstack(tiles)).save(debug)
    return tiles


def refs_from_logo(path: str, k: int = 6,
                   debug: str | None = None):
    import torch

    from .tensors import to_ref_tensor as _to_ref_tensor

    tiles = letter_tiles_from_image(path, k, debug)
    if len(tiles) < 2:
        raise ValueError(f"only {len(tiles)} letters found; need 2+")
    return torch.stack([_to_ref_tensor(t) for t in tiles])
