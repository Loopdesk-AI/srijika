"""Assembler: replace template glyph outlines -> new installable TTF.

The template's cmap/GSUB/GPOS/metrics are inherited wholesale; only glyf
outlines (and lsb) change. Output is renamed per OFL (no Reserved Font
Names), stays OFL-licensed.

Roundtrip fidelity test (no model needed):
    python -m srijika.assemble --template Mukta-Regular.ttf \
        --self-trace --out restyled.ttf --name "Srijika Test"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

from .raster import GlyphRasterizer
from .vector import trace_tile

OFL_NOTICE = (
    "This Font Software is licensed under the SIL Open Font License, "
    "Version 1.1."
)


def replaceable_glyphs(font: TTFont) -> list[str]:
    """Simple-contour glyphs worth restyling (skip empties/.notdef)."""
    glyf = font["glyf"]
    out = []
    for name in font.getGlyphOrder():
        if name == ".notdef":
            continue
        g = glyf[name]
        if g.numberOfContours != 0:  # composites (<0) get decomposed via trace
            out.append(name)
    return out


# cp ranges whose glyph closure we restyle, per script
SCRIPT_UNICODES = {
    "deva": {*range(0x0900, 0x0980), *range(0xA8E0, 0xA900),
             *range(0x1CD0, 0x1D00), 0x20B9},
    "tamil": {*range(0x0B80, 0x0C00), 0x20B9},
    "bengali": {*range(0x0980, 0x0A00), 0x20B9},
    "telugu": {*range(0x0C00, 0x0C80), 0x20B9},
    "kannada": {*range(0x0C80, 0x0D00), 0x20B9},
    "malayalam": {*range(0x0D00, 0x0D80), 0x20B9},
    "gujarati": {*range(0x0A80, 0x0B00), 0x20B9},
    "gurmukhi": {*range(0x0A00, 0x0A80), 0x20B9},
    "odia": {*range(0x0B00, 0x0B80), 0x20B9},
}


def script_glyphs(font: TTFont, script: str = "deva") -> set[str]:
    """Glyph closure of a script's blocks (incl. GSUB conjunct forms)."""
    from fontTools.subset import Options, Subsetter

    cps = SCRIPT_UNICODES[script]
    ss = Subsetter(Options(layout_closure=True))
    ss.populate(unicodes=sorted(cps))
    ss._closure_glyphs(font)
    shared = {gn for cp, gn in font.getBestCmap().items() if cp not in cps}
    return (set(ss.glyphs_retained) - shared) - {".notdef"}


def deva_glyphs(font: TTFont) -> set[str]:
    """Glyph closure of the Devanagari block (incl. GSUB conjunct forms)."""
    return script_glyphs(font, "deva")


def rename(font: TTFont, family: str, original: str) -> None:
    """OFL-compliant rename: new family, keep license, credit original."""
    name = font["name"]
    subfamily = name.getDebugName(2) or "Regular"
    ps = family.replace(" ", "")
    version = name.getDebugName(5) or "Version 1.000"
    credit = (f"{family} is a derivative of {original} "
              f"(SIL OFL 1.1). Restyled by Srijika (Loopdesk).")
    old_copyright = name.getDebugName(0) or ""

    def set_all(nid: int, value: str) -> None:
        name.setName(value, nid, 3, 1, 0x409)
        name.setName(value, nid, 1, 0, 0)

    set_all(0, f"{old_copyright}\n{credit}".strip())
    set_all(1, family)
    set_all(3, f"{version.split(';')[0]};LPKG;{ps}-{subfamily}")
    set_all(4, f"{family} {subfamily}")
    set_all(6, f"{ps}-{subfamily}")
    set_all(9, "Srijika (style); original designers credited in license")
    set_all(11, "https://github.com/Loopdesk-AI/srijika")
    set_all(16, family)
    if name.getDebugName(13) is None:
        set_all(13, OFL_NOTICE)
    # drop stale/trademark records (7 removed entirely: no empty records);
    # keep font-specific IDs (>=256): STAT/fvar axis names reference them
    keep = {0, 1, 2, 3, 4, 5, 6, 9, 11, 13, 14, 16, 17}
    name.names = [n for n in name.names if n.nameID in keep or n.nameID >= 256]


def strip_hinting(font: TTFont) -> None:
    for tag in ("fpgm", "cvt ", "hdmx", "LTSH", "VDMX"):
        if tag in font:
            del font[tag]
    # minimal prep enabling smart dropout control (gftools convention)
    from fontTools.ttLib import newTable
    from fontTools.ttLib.tables import ttProgram
    prep = font.get("prep") or newTable("prep")
    prog = ttProgram.Program()
    prog.fromBytecode(b"\xb8\x01\xff\x85\xb0\x04\x8d")
    prep.program = prog
    font["prep"] = prep
    if "gasp" in font:
        font["gasp"].gaspRange = {0xFFFF: 15}  # smooth + gridfit everywhere


def fix_vertical_metrics(font: TTFont) -> None:
    """Ensure usWinAscent/Descent cover the (possibly grown) new outlines."""
    font.recalcBBoxes = True
    head = font["head"]
    os2 = font["OS/2"]
    ymax = max((g.yMax for g in _iter_bounded(font)), default=head.yMax)
    ymin = min((g.yMin for g in _iter_bounded(font)), default=head.yMin)
    os2.usWinAscent = max(os2.usWinAscent, ymax)
    os2.usWinDescent = max(os2.usWinDescent, -ymin)


def _iter_bounded(font: TTFont):
    glyf = font["glyf"]
    for name in font.getGlyphOrder():
        g = glyf[name]
        if g.numberOfContours > 0:
            yield g


def _shift_anchors(font: TTFont, shifts: dict[str, int]) -> int:
    """Move GPOS mark-attachment anchors of shifted base glyphs by +dx.

    Only mark-to-base (4) and mark-to-lig (5) carry absolute x-coords for
    *base* glyphs; marks keep zero advance and are never shifted. Kern
    (2) and single-pos (1) values are relative — untouched.
    """
    if "GPOS" not in font or not shifts:
        return 0
    moved = 0

    def bump(anchor, dx):
        nonlocal moved
        if anchor is not None:
            anchor.XCoordinate += dx
            moved += 1

    for lookup in font["GPOS"].table.LookupList.Lookup:
        for st in lookup.SubTable:
            lt = lookup.LookupType
            if lt == 9:
                lt, st = st.ExtensionLookupType, st.ExtSubTable
            if lt == 4:
                for g, rec in zip(st.BaseCoverage.glyphs,
                                  st.BaseArray.BaseRecord):
                    if g in shifts:
                        for a in rec.BaseAnchor:
                            bump(a, shifts[g])
            elif lt == 5:
                for g, lig in zip(st.LigatureCoverage.glyphs,
                                  st.LigatureArray.LigatureAttach):
                    if g in shifts:
                        for cr in lig.ComponentRecord:
                            for a in cr.LigatureAnchor:
                                bump(a, shifts[g])
    return moved


def assemble(template: str | Path, tiles: dict[str, np.ndarray],
             transforms: dict[str, tuple[float, float, float]],
             out_path: str | Path, family: str) -> dict:
    """Replace `tiles` glyphs in template; returns stats."""
    font = TTFont(str(template))
    upem = font["head"].unitsPerEm
    glyf, hmtx = font["glyf"], font["hmtx"]
    original = font["name"].getDebugName(1) or Path(template).stem

    n_ok = n_blank = 0
    failed: list[str] = []
    shifts: dict[str, int] = {}
    for gname, tile in tiles.items():
        s, dx, dy = transforms[gname]
        try:
            glyph = trace_tile(tile, s, dx, dy, upem)
        except Exception:
            failed.append(gname)
            continue
        if glyph is None:
            n_blank += 1
            continue
        adv, _ = hmtx[gname]
        old = glyf[gname]
        has_old = old.numberOfContours and hasattr(old, "xMax")
        rsb = (adv - old.xMax) if has_old else 0
        glyph.recalcBounds(glyf)
        # fat styles (slab/display donors) bleed left of the template ink;
        # negative-LSB ink collides with the previous glyph. Shift the
        # outline right to the template's own LSB floor, widen the advance,
        # and move this glyph's GPOS anchors by the same amount.
        if adv > 0 and glyph.numberOfContours > 0:
            floor = min(old.xMin if has_old else 0, 0)
            if glyph.xMin < floor:
                shift = floor - glyph.xMin
                glyph.coordinates.translate((shift, 0))
                glyph.recalcBounds(glyf)
                shifts[gname] = shift
        glyf[gname] = glyph
        # widen advance if the restyled outline is fatter than the template
        # (never narrow: keeps template rhythm, GPOS anchors stay usable);
        # zero-width combining marks must stay zero-width
        new_adv = (max(adv + shifts.get(gname, 0), glyph.xMax + max(rsb, 0))
                   if adv > 0 else 0)
        hmtx[gname] = (new_adv, glyph.xMin)
        n_ok += 1

    n_anchors = _shift_anchors(font, shifts)
    if shifts:
        print(f"lsb fix: shifted {len(shifts)} glyphs right "
              f"(max {max(shifts.values())} units), {n_anchors} anchors moved")

    rename(font, family, original)
    strip_hinting(font)
    fix_vertical_metrics(font)
    font["head"].modified = int(time.time() - 2082844800)  # mac epoch
    font.save(str(out_path))
    return {"replaced": n_ok, "blank": n_blank, "failed": failed,
            "total_requested": len(tiles)}


def self_trace_tiles(template: str | Path, limit: int | None = None
                     ) -> tuple[dict, dict]:
    """Render every replaceable glyph from the template itself (roundtrip)."""
    font = TTFont(str(template), lazy=True)
    names = replaceable_glyphs(font)
    if limit:
        names = names[:limit]
    r = GlyphRasterizer(template)
    tiles, transforms = {}, {}
    for n in names:
        img = r.glyph_image(n)
        if img is None:
            continue
        tiles[n] = np.asarray(img)
        transforms[n] = r.last_t
    return tiles, transforms


def roundtrip_iou(template: str | Path, restyled: str | Path,
                  names: list[str]) -> dict:
    a, b = GlyphRasterizer(template), GlyphRasterizer(restyled)
    ious = {}
    for n in names:
        ia, ib = a.glyph_image(n), b.glyph_image(n)
        if ia is None or ib is None:
            continue
        pa = np.asarray(ia) > 128
        pb = np.asarray(ib) > 128
        union = (pa | pb).sum()
        ious[n] = float((pa & pb).sum() / union) if union else 1.0
    v = np.array(list(ious.values()))
    worst = sorted(ious, key=ious.get)[:8]
    return {"mean_iou": float(v.mean()), "p5_iou": float(np.percentile(v, 5)),
            "min_iou": float(v.min()), "n": len(v),
            "worst": {k: round(ious[k], 3) for k in worst}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Srijika Test")
    ap.add_argument("--self-trace", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    if not args.self_trace:
        raise SystemExit("only --self-trace mode is available from this CLI")

    t0 = time.time()
    tiles, transforms = self_trace_tiles(args.template, args.limit)
    print(f"tiles: {len(tiles)} ({time.time()-t0:.1f}s)")
    t0 = time.time()
    stats = assemble(args.template, tiles, transforms, args.out, args.name)
    print(f"assemble: {stats['replaced']} replaced, {stats['blank']} blank, "
          f"{len(stats['failed'])} failed ({time.time()-t0:.1f}s)")
    if stats["failed"]:
        print("  failed:", stats["failed"][:10])
    iou = roundtrip_iou(args.template, args.out, list(tiles))
    print("roundtrip:", iou)


if __name__ == "__main__":
    main()
