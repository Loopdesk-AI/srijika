"""Vectorizer: 128px glyph tile -> quadratic TTGlyph in font units.

Chain: upscale x4 -> potrace (SVG splines) -> parse+transform to font units
       -> skia-pathops simplify (winding/overlap fix) -> cu2qu -> TTGlyphPen.
"""

from __future__ import annotations

import io
import re
import subprocess

import numpy as np
from fontTools.cu2qu.ufo import DEFAULT_MAX_ERR
from fontTools.misc.transform import Transform
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import SVGPath
from fontTools.ttLib.tables._g_l_y_f import Glyph
from PIL import Image
from pathops import Path as SkiaPath

UPSCALE = 8
_G_RE = re.compile(
    r'transform="translate\(([-\d.]+),([-\d.]+)\)\s+scale\(([-\d.]+),([-\d.]+)\)"'
)


def trace_svg(tile: np.ndarray, threshold: int = 128) -> str:
    """tile [128,128] uint8 white-ink-on-black -> potrace SVG string."""
    img = Image.fromarray(tile, mode="L").resize(
        (tile.shape[1] * UPSCALE, tile.shape[0] * UPSCALE), Image.LANCZOS)
    ink = np.asarray(img) > threshold
    buf = io.BytesIO()
    # PIL '1' True saves as PBM white; potrace traces black -> invert
    Image.fromarray(~ink).save(buf, "PPM")
    out = subprocess.run(
        ["potrace", "--backend", "svg", "--alphamax", "1.0",
         "--opttolerance", "0.2", "--turdsize", "32", "-o", "-", "-"],
        input=buf.getvalue(), capture_output=True, check=True)
    return out.stdout.decode()


def svg_to_skia(svg: str, px_to_font: Transform) -> SkiaPath:
    """Parse potrace SVG (honoring its group transform) into a skia path
    already expressed in font units."""
    m = _G_RE.search(svg)
    if not m:
        raise ValueError("potrace group transform not found")
    tx, ty, sx, sy = map(float, m.groups())
    # svg user coords -> px:  (tx + sx*u, ty + sy*v)
    g = Transform(sx, 0, 0, sy, tx, ty)
    total = px_to_font.transform(g)
    path = SkiaPath()
    SVGPath.fromstring(svg.encode()).draw(TransformPen(path.getPen(), total))
    path.simplify(fix_winding=True)
    return path


def tile_transform(s: float, dx: float, dy: float, canvas: int = 128) -> Transform:
    """Inverse of raster.py placement: 512-px trace coords -> font units.

    Forward (raster.py): col = s*x + dx ; row = canvas - (s*y + dy)
    with trace upscale: col512 = col*UPSCALE.
    """
    u = UPSCALE
    return Transform(1 / (s * u), 0, 0, -1 / (s * u), -dx / s, (canvas * u - dy * u) / (s * u))


def skia_to_ttglyph(path: SkiaPath, max_err: float | None = None,
                    upem: int = 1000) -> Glyph:
    """Cubic skia path -> quadratic TrueType glyph."""
    tt = TTGlyphPen(None)
    path.draw(Cu2QuPen(tt, max_err or (upem * DEFAULT_MAX_ERR)))
    return tt.glyph()


def trace_tile(tile: np.ndarray, s: float, dx: float, dy: float,
               upem: int, canvas: int = 128) -> Glyph | None:
    """Full chain. Returns None for blank tiles."""
    if tile.max() <= 16:
        return None
    svg = trace_svg(tile)
    if "<path" not in svg:
        return None
    path = svg_to_skia(svg, tile_transform(s, dx, dy, canvas))
    return skia_to_ttglyph(path, upem=upem)
