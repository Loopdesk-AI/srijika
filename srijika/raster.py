"""Per-glyph and per-cluster rasterization, em-normalized.

Frame convention (identical across all fonts — geometry consistency is what
makes template-injection viable):
  - square canvas CANVAS px, grayscale, ink=255 on black
  - font em scaled to EM_FRACTION * CANVAS regardless of the font's UPM
  - baseline fixed at BASELINE_Y = BASELINE_FRACTION * CANVAS from the top
  - glyph horizontally centered on its advance width

Ascent room above baseline ~1.2 em (Devanagari stacks + reph), descent room
~0.47 em (vattu, below-base matras). Clipping is counted, not silently eaten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from fontTools.misc.transform import Transform
from fontTools.pens.freetypePen import FreeTypePen
from fontTools.ttLib import TTFont
from PIL import Image

from .shaping import HBShaper, get_shaper

CANVAS = 128
EM_FRACTION = 0.60
BASELINE_FRACTION = 0.72  # baseline y from top


@dataclass
class RasterStats:
    rendered: int = 0
    empty: int = 0
    clipped: int = 0
    shrunk: int = 0
    errors: list[str] = field(default_factory=list)


class GlyphRasterizer:
    """Renders individual glyphs (by name) or shaped clusters for one font."""

    def __init__(self, font_path: str | Path, canvas: int = CANVAS):
        self.path = str(font_path)
        self.canvas = canvas
        self.font = TTFont(self.path, lazy=True, fontNumber=0)
        self.upem: int = self.font["head"].unitsPerEm
        self.glyph_set = self.font.getGlyphSet()
        self.scale = canvas * EM_FRACTION / self.upem
        self.baseline_y = canvas * BASELINE_FRACTION  # px from top
        self.stats = RasterStats()

    # -- single glyph ------------------------------------------------------

    def glyph_image(self, glyph_name: str) -> Image.Image | None:
        """128px L image of one glyph, advance-centered, baseline-fixed."""
        try:
            glyph = self.glyph_set[glyph_name]
        except KeyError:
            self.stats.errors.append(f"no-glyph:{glyph_name}")
            return None
        pen = FreeTypePen(self.glyph_set)
        try:
            glyph.draw(pen)
        except Exception as e:  # broken outlines exist in the wild
            self.stats.errors.append(f"draw:{glyph_name}:{e}")
            return None
        adv = getattr(glyph, "width", self.upem) or 0
        return self._render_fit(pen, adv)

    # -- shaped cluster ----------------------------------------------------

    def cluster_image(self, text: str) -> Image.Image | None:
        """128px L image of HarfBuzz-shaped text (marks positioned exactly)."""
        shaper = get_shaper(self.path)
        placements = shaper.shape(text)
        if not placements or any(p.gid == 0 for p in placements):
            self.stats.errors.append(f"notdef:{text}")
            return None
        pen = FreeTypePen(self.glyph_set)
        order = shaper._glyph_order
        x = 0.0
        try:
            for p in placements:
                glyph = self.glyph_set[order[p.gid]]
                t = Transform(1, 0, 0, 1, x + p.x_offset, p.y_offset)
                glyph.draw(_TransformShim(pen, t))
                x += p.x_advance
        except Exception as e:
            self.stats.errors.append(f"draw:{text}:{e}")
            return None
        return self._render_fit(pen, x)

    # -- shared ------------------------------------------------------------

    def _render_fit(self, pen: FreeTypePen, advance: float) -> Image.Image:
        """Place ink: fixed em scale + baseline, advance-centered; shrink to
        fit for the ~1% of glyphs (wide conjuncts, long i-matras, tall
        stacks) whose ink exceeds the frame. Baseline never moves."""
        margin = 2.0
        bbox = pen.bbox  # font units (xMin, yMin, xMax, yMax); (0,0,0,0) if empty
        s = self.scale
        has_ink = bbox and bbox[2] > bbox[0]
        if has_ink:
            ink_w = bbox[2] - bbox[0]
            fit = (self.canvas - 2 * margin) / (ink_w * s) if ink_w else 1.0
            room_up = self.baseline_y - margin
            room_down = self.canvas - self.baseline_y - margin
            if bbox[3] > 0:
                fit = min(fit, room_up / (bbox[3] * s))
            if bbox[1] < 0:
                fit = min(fit, room_down / (-bbox[1] * s))
            if fit < 1.0:
                s *= fit
                self.stats.shrunk += 1
        dx = (self.canvas - advance * s) / 2.0
        if has_ink and (advance == 0 or self._would_clip_x(bbox, dx, s)):
            dx = self.canvas / 2.0 - (bbox[0] + bbox[2]) / 2.0 * s
        dy = self.canvas - self.baseline_y
        self.last_t = (s, dx, dy)  # px = (s*x+dx, canvas-(s*y+dy)); inverted by vector.py
        return self._render(pen, s, dx, dy)

    def _would_clip_x(self, bbox, dx: float, s: float, margin: float = 1.0) -> bool:
        x0 = bbox[0] * s + dx
        x1 = bbox[2] * s + dx
        return x0 < margin or x1 > self.canvas - margin

    def _render(self, pen: FreeTypePen, s: float, dx: float, dy: float) -> Image.Image:
        img = pen.image(
            width=self.canvas,
            height=self.canvas,
            transform=Transform(s, 0, 0, s, dx, dy),
        )
        arr = np.asarray(img)
        if arr.ndim == 3:  # RGBA from FreeTypePen -> take alpha
            arr = arr[..., -1]
        if arr.max() == 0:
            self.stats.empty += 1
        elif _touches_border(arr):
            self.stats.clipped += 1
        self.stats.rendered += 1
        return Image.fromarray(arr, mode="L")

    def inventory(self) -> list[str]:
        """All drawable glyph names (the restyle workload for this font)."""
        skip = {".notdef", ".null", "NULL", "nonmarkingreturn", "CR"}
        return [g for g in self.font.getGlyphOrder() if g not in skip]

    def close(self) -> None:
        self.font.close()


class _TransformShim:
    """Pen wrapper applying an affine transform (for positioned cluster parts)."""

    def __init__(self, pen, t: Transform):
        self.pen, self.t = pen, t

    def moveTo(self, pt):
        self.pen.moveTo(self.t.transformPoint(pt))

    def lineTo(self, pt):
        self.pen.lineTo(self.t.transformPoint(pt))

    def curveTo(self, *pts):
        self.pen.curveTo(*self.t.transformPoints(pts))

    def qCurveTo(self, *pts):
        self.pen.qCurveTo(
            *[self.t.transformPoint(p) if p is not None else None for p in pts]
        )

    def closePath(self):
        self.pen.closePath()

    def endPath(self):
        self.pen.endPath()

    def addComponent(self, name, transformation):
        self.pen.addComponent(name, self.t.transform(transformation))


def _touches_border(arr: np.ndarray, thresh: int = 32) -> bool:
    return bool(
        (arr[0] > thresh).any()
        or (arr[-1] > thresh).any()
        or (arr[:, 0] > thresh).any()
        or (arr[:, -1] > thresh).any()
    )


@lru_cache(maxsize=32)
def get_rasterizer(font_path: str, canvas: int = CANVAS) -> GlyphRasterizer:
    return GlyphRasterizer(font_path, canvas)
