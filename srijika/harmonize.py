"""Post-generation harmonization: fix per-glyph inconsistencies the
diffusion model introduces because every tile is sampled independently.

Designer feedback: within one word some letters sit
higher/lower than others, and some letters look bolder than others.

Two passes, both comparing each generated tile against its content tile
(the template render in the SAME 128px frame, baseline at a fixed row):

1. baseline snap   - row-profile cross-correlation gives each glyph's
                     vertical drift; the font-wide median drift is style
                     (donor proportions) and is kept, the residual is
                     jitter and is cancelled by adjusting the trace dy.
2. weight snap     - erosion-depth stroke width gives each glyph a
                     gen/content thickness ratio; log-space outliers vs
                     the font median get regenerated best-of-N (content
                     gate must pass) and the closest-to-median candidate
                     wins.

Pure numpy; no scipy/cv2 dependency.
"""
from __future__ import annotations

import numpy as np
import torch

from .tensors import to_u8

INK_THR = 64          # tile > thr counts as ink (matches blank checks)
MAX_SHIFT = 10        # px search window for vertical drift
MAX_RESIDUAL = 6.0    # px clamp on applied per-glyph correction
MIN_INK_ROWS = 6      # skip drift fix for tiny marks (noisy profiles)
MIN_INK_PX = 40       # skip weight check for tiny marks
WEIGHT_TOL = 0.15     # |log ratio dev| above max(this, 4*MAD) = outlier
REGEN_CANDIDATES = 4  # best-of-N for weight outliers
HOLE_MIN_PX = 12      # template hole area (px) worth protecting
HOLE_KEEP_FRAC = 0.35  # gen must keep this fraction of template hole area
CAP_RATIO_LOG = 0.30  # hard cap: log(1.35) over the blended font median
CAP_MAX_FRAC = 0.25   # cap may flag at most this fraction of styled tiles


# --------------------------------------------------------------------------
# pass 1: baseline snap
# --------------------------------------------------------------------------

def _row_profile(tile: np.ndarray) -> np.ndarray:
    return (tile.astype(np.float32) / 255.0).sum(axis=1)


def _xcorr_shift(gen: np.ndarray, content: np.ndarray,
                 max_shift: int = MAX_SHIFT) -> float | None:
    """How many rows the gen ink sits BELOW the content ink (subpixel).

    Positive = drifted down. None if either profile is too small to trust.
    """
    pg, pc = _row_profile(gen), _row_profile(content)
    if (pg > 0.5).sum() < MIN_INK_ROWS or (pc > 0.5).sum() < MIN_INK_ROWS:
        return None
    pg = pg - pg.mean()
    pc = pc - pc.mean()
    denom = np.sqrt((pg * pg).sum() * (pc * pc).sum())
    if denom < 1e-6:
        return None
    shifts = np.arange(-max_shift, max_shift + 1)
    scores = np.array([
        (np.roll(pg, -k) * pc)[max_shift:-max_shift].sum() for k in shifts
    ]) / denom
    i = int(scores.argmax())
    best = float(shifts[i])
    # parabolic subpixel refinement around the integer peak
    if 0 < i < len(shifts) - 1:
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        d = y0 - 2 * y1 + y2
        if abs(d) > 1e-9:
            best += 0.5 * float(y0 - y2) / float(d)
    return best


def snap_transforms(tiles: dict[str, np.ndarray],
                    content: dict[str, np.ndarray],
                    transforms: dict[str, tuple],
                    ) -> tuple[dict[str, tuple], dict]:
    """Cancel per-glyph vertical jitter, keep the font-wide style offset.

    raster.py maps row = canvas - (s*y + dy): ink drifted DOWN by r px
    traces r/s units too low; dy' = dy - r cancels it exactly.
    """
    drifts: dict[str, float] = {}
    for n, t in tiles.items():
        if n not in content or n not in transforms:
            continue
        d = _xcorr_shift(t, content[n])
        if d is not None:
            drifts[n] = d
    if not drifts:
        return transforms, {"snapped": 0, "median_px": 0.0,
                            "max_residual_px": 0.0}
    med = float(np.median(list(drifts.values())))
    out = dict(transforms)
    snapped, max_res = 0, 0.0
    for n, d in drifts.items():
        res = float(np.clip(d - med, -MAX_RESIDUAL, MAX_RESIDUAL))
        max_res = max(max_res, abs(res))
        if abs(res) < 0.25:  # below trace noise, leave alone
            continue
        s, dx, dy = out[n]
        out[n] = (s, dx, dy - res)
        snapped += 1
    return out, {"snapped": snapped, "median_px": round(med, 2),
                 "max_residual_px": round(max_res, 2)}


# --------------------------------------------------------------------------
# pass 2: weight snap
# --------------------------------------------------------------------------

def _erode(m: np.ndarray) -> np.ndarray:
    """4-neighbourhood binary erosion with False border."""
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = False
    return e


def stroke_width(tile: np.ndarray) -> float | None:
    """Mean stroke width proxy: 2 * mean erosion depth over ink pixels."""
    m = tile > INK_THR
    n_ink = int(m.sum())
    if n_ink < MIN_INK_PX:
        return None
    depth = np.zeros(m.shape, np.float32)
    cur = m.copy()
    for _ in range(64):
        if not cur.any():
            break
        depth += cur
        cur = _erode(cur)
    return float(2.0 * depth[m].mean())


def hole_area(tile: np.ndarray) -> int:
    """Total px of enclosed background (counters). Flood-fill from the
    border over background; what background remains is holes."""
    bg = tile <= INK_THR
    reach = np.zeros_like(bg)
    reach[0, :] = bg[0, :]
    reach[-1, :] = bg[-1, :]
    reach[:, 0] = bg[:, 0]
    reach[:, -1] = bg[:, -1]
    while True:
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= bg
        if (grown == reach).all():
            break
        reach = grown
    return int((bg & ~reach).sum())


def weight_outliers(tiles: dict[str, np.ndarray],
                    content: dict[str, np.ndarray],
                    n_template: int = 0,
                    ) -> tuple[dict[str, str], dict]:
    """Glyphs whose gen/content thickness ratio strays from the font norm.

    Returns {glyph: "thick"|"thin"} so the fix can steer guidance the
    right way, plus stats. A glyph whose template counters are filled in
    by the gen tile is flagged "thick" even when its stroke-width stats
    pass (blobbed conjuncts hide inside the tolerance on bold donors).

    n_template = glyphs already reverted to template outlines (content
    gate fallbacks). They render at exactly template weight (log ratio 0)
    and are blended into the font median, so on fallback-heavy fonts the
    norm sits between template and styled weight and lone ultra-black
    glyphs cannot hide behind a styled-only median. Any glyph more than
    CAP_RATIO_LOG above the blended median is thick regardless of MAD.

    Bounded authority: if blended stats flag more than CAP_MAX_FRAC of
    the styled tiles, the heaviness is the STYLE, not a defect tail
    (AlfaSlab: 448 fallbacks vs 377 uniformly-black styled tiles ->
    blended median 0 -> everything flagged -> whole font dropped to
    template = plain Mukta wearing the donor's name). In that case fall
    back to styled-only stats and disable the cap ("declined_systemic");
    coherence-by-deletion only trims minority tails."""
    logr: dict[str, float] = {}
    for n, t in tiles.items():
        if n not in content:
            continue
        sg, sc = stroke_width(t), stroke_width(content[n])
        if sg is None or sc is None or sc <= 0:
            continue
        logr[n] = float(np.log(max(sg, 1e-3) / sc))
    if len(logr) < 8:
        return {}, {"checked": len(logr), "median_ratio": 1.0, "tol": 0.0,
                    "cap_mode": "n/a"}

    def flag(with_template: bool) -> tuple[dict[str, str], float, float]:
        pad = [0.0] * max(n_template, 0) if with_template else []
        vals = np.array(list(logr.values()) + pad)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        tol = max(WEIGHT_TOL, 4.0 * mad)
        b: dict[str, str] = {}
        for n, v in logr.items():
            if abs(v - med) > tol:
                b[n] = "thick" if v > med else "thin"
            elif with_template and v - med > CAP_RATIO_LOG:
                b[n] = "thick"
        return b, med, tol

    cap_mode = "n/a" if n_template <= 0 else "applied"
    bad, med, tol = flag(with_template=n_template > 0)
    if (cap_mode == "applied"
            and len(bad) > CAP_MAX_FRAC * len(logr)):
        cap_mode = "declined_systemic"
        bad, med, tol = flag(with_template=False)
    # counter-fill guard: filled-in holes read as extreme weight even
    # when erosion stats agree with the font median
    for n in logr:
        if n in bad:
            continue
        ha_c = hole_area(content[n])
        if ha_c >= HOLE_MIN_PX and hole_area(tiles[n]) < HOLE_KEEP_FRAC * ha_c:
            bad[n] = "thick"
    return bad, {"checked": len(logr),
                 "median_ratio": round(float(np.exp(med)), 3),
                 "tol": round(tol, 3), "target_log": med,
                 "cap_mode": cap_mode}


def harmonize_weights(make_gen, gate,
                      content: dict[str, torch.Tensor],
                      anchors: dict[str, np.ndarray],
                      refs: torch.Tensor,
                      tiles: dict[str, np.ndarray],
                      guidance: float, seed: int,
                      n_template: int = 0,
                      can_gen=None) -> tuple[dict, dict]:
    """Regenerate weight outliers best-of-N; keep the candidate that the
    content gate accepts and whose thickness lands closest to the font
    median. Never trades content correctness for weight: if no candidate
    passes the gate the original tile stays.

    Direction-aware: thin outliers (ladder retries at low guidance) are
    regenerated at full/0.8x guidance to thicken back; thick outliers
    (bold donors overshooting) are regenerated DOWN the guidance scale,
    since high guidance is what fattens strokes. Thick candidates must
    also keep the template's counters open (hole check).

    n_template blends content-gate template fallbacks into the weight
    median (see weight_outliers). Thick glyphs that even after regen sit
    more than CAP_RATIO_LOG above that blended median are dropped to the
    template outline: on fallback-heavy fonts a lone ultra-black glyph
    reads as a defect, and coherence beats boldness. The cap only trims
    minority tails -- when weight_outliers reports cap_mode
    "declined_systemic" (heaviness IS the style) nothing is dropped.

    make_gen(g) -> generator, same contract as content.gated_generate;
    refs is [K,3,224,224], shared by every glyph.
    can_gen(n) -> False skips the remaining candidate rounds (time budget).
    """
    bad, rep = weight_outliers(tiles, anchors, n_template=n_template)
    report = {"outliers": len(bad), "regenerated": 0,
              "thick": sum(1 for d in bad.values() if d == "thick"),
              "thin": sum(1 for d in bad.values() if d == "thin"),
              "median_ratio": rep["median_ratio"],
              "n_template": n_template,
              "cap_mode": rep.get("cap_mode", "n/a"),
              "fixed": [], "capped_dropped": []}
    if not bad:
        return tiles, report
    target = rep["target_log"]
    ladders = {
        "thin": [guidance, guidance,
                 round(guidance * 0.8, 2), round(guidance * 0.8, 2)],
        "thick": [round(guidance * 0.75, 2), round(guidance * 0.6, 2),
                  round(guidance * 0.5, 2), round(guidance * 0.4, 2)],
    }
    cands: dict[str, list[np.ndarray]] = {n: [tiles[n]] for n in bad}
    cand_ok: dict[str, list[bool]] = {n: [True] for n in bad}
    for direction in ("thin", "thick"):
        group = [n for n, d in bad.items() if d == direction]
        if not group:
            continue
        guidances = ladders[direction][:REGEN_CANDIDATES]
        c = torch.stack([content[n] for n in group])
        for k, gg in enumerate(guidances):
            if can_gen is not None and not can_gen(len(group)):
                report["skipped_rounds"] = (report.get("skipped_rounds", 0)
                                            + len(guidances) - k)
                break
            g = make_gen(gg).generate(c, refs, seed=seed + 7000 + 131 * k)
            trial = dict(tiles)
            added = []
            for j, n in enumerate(group):
                t = to_u8(g[j])
                if (t > INK_THR).mean() < 1e-4:
                    continue
                if direction == "thick":
                    ha_c = hole_area(anchors[n])
                    if (ha_c >= HOLE_MIN_PX
                            and hole_area(t) < HOLE_KEEP_FRAC * ha_c):
                        continue  # still blobbed, not a valid candidate
                cands[n].append(t)
                trial[n] = t
                added.append(n)
            if not added:
                continue
            # gate against the FULL anchor set (subset checks are too easy)
            wrong = {w["glyph"] for w in gate.check(trial, anchors)["wrong"]}
            for n in added:
                cand_ok[n].append(n not in wrong)
    for n in bad:
        pool = cands[n]
        ok = cand_ok[n]
        sc = stroke_width(anchors[n])
        best_i, best_dev = 0, None
        for i, p in enumerate(pool):
            if not ok[i]:
                continue
            sg = stroke_width(p)
            if sg is None or sc in (None, 0):
                continue
            dev = abs(float(np.log(max(sg, 1e-3) / sc)) - target)
            if bad[n] == "thick" and i == 0:
                dev = float("inf")  # hole-flagged originals never win ties
            if best_dev is None or dev < best_dev:
                best_i, best_dev = i, dev
        chosen = pool[best_i]
        # coherence cap: a thick glyph that still lands far above the
        # blended median after regen reads as a scattered defect next to
        # its template-weight neighbours -- drop it to the template
        # outline instead of shipping it (minority tails only)
        if (report["cap_mode"] == "applied"
                and bad[n] == "thick" and sc not in (None, 0)):
            sg = stroke_width(chosen)
            if (sg is not None
                    and float(np.log(max(sg, 1e-3) / sc)) - target
                    > CAP_RATIO_LOG):
                del tiles[n]
                report["capped_dropped"].append(n)
                continue
        if best_i != 0:
            tiles[n] = chosen
            report["regenerated"] += 1
            report["fixed"].append(n)
    return tiles, report
