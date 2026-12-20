"""FANGCUN-style parametric post-axes: cheap geometric transforms on a
finished (generated) TTF — no model, no retraining.

Axes:
  --weight  W   outline offset in font units (+bolder / -lighter),
                skia stroke + union/difference, round joins
  --counter C   scale each counter (inner contour) about its own
                centroid; <1 tightens (blacker), >1 opens
  --emfill  F   scale all outlines + advances about the vertical em
                center; >1 fills more of the em box

    python -m srijika.parametric \
        --font SrijikaFont.ttf \
        --weight 40 --counter 0.9 \
        --out /tmp/AbrilMukta_w40c90.ttf --preview /tmp/param.png

Order: emfill -> weight -> counter (weight/counter act in final units).
GPOS kern values are not rescaled by emfill (prototype limitation).

Safe ranges (validated on gen-v3.6 presets, UPM 1000):
  weight   +80 fine; light side bounded by thinnest stroke — an area
           floor keeps the original outline when erosion would (nearly)
           empty a glyph (reported as weight_kept_original). Practical:
           -40..+80 for normal-contrast presets, -30 floor for the
           thin-stroked ones (AlfaSlabMukta).
  counter  0.8 .. 1.2 tested (0.85/0.9/1.1/1.15 all clean).
  emfill   0.95 .. 1.06 tested; linear, safe by construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pathops
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from .assemble import rename


# ---------------------------------------------------------------- weight

def _offset_path(path: pathops.Path, delta: float) -> pathops.Path:
    """Grow (delta>0) or shrink (delta<0) a filled outline by |delta|."""
    stroked = pathops.Path(path)
    stroked.stroke(2.0 * abs(delta), pathops.LineCap.ROUND_CAP,
                   pathops.LineJoin.ROUND_JOIN, 4.0)
    stroked.convertConicsToQuads()  # stroke() emits CONICs; op() rejects them
    merged = pathops.op(
        path, stroked,
        pathops.PathOp.UNION if delta > 0 else pathops.PathOp.DIFFERENCE,
        fix_winding=True)
    merged.simplify(fix_winding=True)
    merged.convertConicsToQuads()
    return merged


def offset_glyphs(font: TTFont, delta: float, max_err: float = 1.0) -> int:
    """Re-outline every contour glyph offset by delta font units.

    Returns the number of glyphs left unchanged because the offset
    emptied them (hairline strokes thinner than |delta|).
    """
    glyf = font["glyf"]
    glyphset = font.getGlyphSet()
    kept = 0
    for name in font.getGlyphOrder():
        g = glyf[name]
        if g.numberOfContours == 0:
            continue
        sk = pathops.Path()
        glyphset[name].draw(sk.getPen(glyphSet=glyphset))
        if not list(sk):
            continue
        try:
            merged = _offset_path(sk, delta)
            if delta < 0 and abs(merged.area) < 0.05 * abs(sk.area):
                kept += 1
                continue  # shrink (nearly) ate the glyph; keep original
            tpen = TTGlyphPen(None)
            merged.draw(Cu2QuPen(tpen, max_err=max_err))
        except (pathops.PathOpsError, pathops.UnsupportedVerbError):
            kept += 1
            continue  # keep original outline on failure
        glyf[name] = tpen.glyph()
    return kept


# --------------------------------------------------------------- counter

def _contours(glyph) -> list[tuple[int, int]]:
    """[(start, end_inclusive)] point index ranges per contour."""
    out, start = [], 0
    for end in glyph.endPtsOfContours:
        out.append((start, end))
        start = end + 1
    return out


def _area_centroid_bbox(coords, span) -> tuple[float, float, float, tuple]:
    """Signed polygon area, centroid, bbox over a contour's points."""
    s, e = span
    pts = [coords[i] for i in range(s, e + 1)]
    n = len(pts)
    a = cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    a *= 0.5
    if abs(a) < 1e-6:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return 0.0, sum(xs) / n, sum(ys) / n, (min(xs), min(ys),
                                               max(xs), max(ys))
    cx /= 6.0 * a
    cy /= 6.0 * a
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return a, cx, cy, (min(xs), min(ys), max(xs), max(ys))


def _inside(inner: tuple, outer: tuple) -> bool:
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def scale_counters(font: TTFont, factor: float) -> int:
    """Scale inner contours about their centroids. Returns #contours."""
    glyf = font["glyf"]
    n_scaled = 0
    for name in font.getGlyphOrder():
        g = glyf[name]
        if g.numberOfContours <= 1:  # composites/empties/single-contour
            continue
        spans = _contours(g)
        info = [_area_centroid_bbox(g.coordinates, sp) for sp in spans]
        outer_i = max(range(len(info)), key=lambda i: abs(info[i][0]))
        outer_sign = 1 if info[outer_i][0] > 0 else -1
        outer_boxes = [b for (a, _x, _y, b) in info
                       if (1 if a > 0 else -1) == outer_sign]
        for sp, (a, cx, cy, box) in zip(spans, info):
            if a == 0 or (1 if a > 0 else -1) == outer_sign:
                continue
            if not any(_inside(box, ob) for ob in outer_boxes):
                continue
            for i in range(sp[0], sp[1] + 1):
                x, y = g.coordinates[i]
                g.coordinates[i] = (round(cx + (x - cx) * factor),
                                    round(cy + (y - cy) * factor))
            n_scaled += 1
    return n_scaled


# ---------------------------------------------------------------- emfill

def scale_emfill(font: TTFont, factor: float) -> None:
    """Scale outlines + advances about the vertical em center."""
    hhea = font["hhea"]
    anchor = (hhea.ascent + hhea.descent) / 2.0
    glyf = font["glyf"]
    for name in font.getGlyphOrder():
        g = glyf[name]
        if g.numberOfContours > 0:
            for i in range(len(g.coordinates)):
                x, y = g.coordinates[i]
                g.coordinates[i] = (round(x * factor),
                                    round(anchor + (y - anchor) * factor))
    hmtx = font["hmtx"]
    for name in font.getGlyphOrder():
        aw, lsb = hmtx[name]
        hmtx[name] = (round(aw * factor), lsb)


# --------------------------------------------------------------- helpers

def _sync_lsb(font: TTFont) -> None:
    glyf = font["glyf"]
    hmtx = font["hmtx"]
    for name in font.getGlyphOrder():
        g = glyf[name]
        aw, _ = hmtx[name]
        if g.numberOfContours > 0:
            g.recalcBounds(glyf)
            hmtx[name] = (aw, g.xMin)


def apply_axes(font: TTFont, weight: float = 0.0, counter: float = 1.0,
               emfill: float = 1.0) -> dict:
    """Apply the three axes in-place. Returns a small report."""
    report = {}
    if emfill != 1.0:
        scale_emfill(font, emfill)
        report["emfill"] = emfill
    if weight:
        kept = offset_glyphs(font, weight)
        report["weight_units"] = weight
        if kept:
            report["weight_kept_original"] = kept
    if counter != 1.0:
        report["counters_scaled"] = scale_counters(font, counter)
        report["counter"] = counter
    _sync_lsb(font)
    return report


# ---------------------------------------------------------------- CLI

def axis_suffix(weight: float = 0.0, counter: float = 1.0,
                emfill: float = 1.0) -> str:
    bits = []
    if weight:
        bits.append(f"W{weight:+.0f}")
    if counter != 1.0:
        bits.append(f"C{counter * 100:.0f}")
    if emfill != 1.0:
        bits.append(f"E{emfill * 100:.0f}")
    return " ".join(bits)


def adjust_bytes(data: bytes, weight: float = 0.0, counter: float = 1.0,
                 emfill: float = 1.0) -> tuple[bytes, dict]:
    """Apply axes to an in-memory TTF; returns (ttf_bytes, report)."""
    import io

    font = TTFont(io.BytesIO(data))
    report = apply_axes(font, weight, counter, emfill)
    sfx = axis_suffix(weight, counter, emfill)
    if sfx:
        base = font["name"].getDebugName(1) or "Srijika"
        rename(font, f"{base} {sfx}", base)
    buf = io.BytesIO()
    font.save(buf)
    return buf.getvalue(), report


def _preview(paths: list[tuple[str, Path]], text: str, out: Path) -> None:
    """Stacked before/after strips rendered with GlyphRasterizer."""
    from PIL import Image, ImageDraw

    from .raster import GlyphRasterizer

    strips = []
    for label, p in paths:
        im = GlyphRasterizer(p, canvas=420).cluster_image(text)
        if im is None:
            continue
        strips.append((label, im))
    if not strips:
        return
    w = max(im.width for _, im in strips) + 240
    h = sum(im.height + 16 for _, im in strips)
    canvas = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(canvas)
    y = 8
    for label, im in strips:
        d.text((8, y + im.height // 2 - 6), label, fill=0)
        canvas.paste(im, (230, y))
        y += im.height + 16
    canvas.save(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--weight", type=float, default=0.0,
                    help="outline offset in font units (+bold/-light)")
    ap.add_argument("--counter", type=float, default=1.0,
                    help="counter scale factor (0.8..1.2 sensible)")
    ap.add_argument("--emfill", type=float, default=1.0,
                    help="em-fill scale factor")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suffix", default=None,
                    help="family name suffix (default from axes)")
    ap.add_argument("--preview", type=Path, default=None)
    ap.add_argument("--text", default="देवनागरी अआइई कखगघ")
    args = ap.parse_args(argv)

    font = TTFont(args.font)
    report = apply_axes(font, args.weight, args.counter, args.emfill)

    bits = axis_suffix(args.weight, args.counter, args.emfill)
    suffix = args.suffix or bits or "Param"
    base = font["name"].getDebugName(1) or args.font.stem
    rename(font, f"{base} {suffix}", base)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    font.save(args.out)
    print(f"saved {args.out}  axes={report}")

    if args.preview:
        _preview([("base", args.font), (suffix, args.out)],
                 args.text, args.preview)
        print(f"preview {args.preview}")


if __name__ == "__main__":
    main()
