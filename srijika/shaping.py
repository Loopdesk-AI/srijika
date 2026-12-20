"""HarfBuzz shaping introspection (cluster-exact, independent of Pillow/Raqm).

Used for:
  - mapping text units (aksharas/conjuncts) -> glyph sequences a font produces
  - positioned glyph placements for cluster-exact rendering (raster.py)
  - shaping-regression comparisons (template vs generated font)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import uharfbuzz as hb
from fontTools.ttLib import TTFont


@dataclass(frozen=True)
class GlyphPlacement:
    gid: int
    name: str
    cluster: int
    x_advance: float  # font units
    y_advance: float
    x_offset: float
    y_offset: float


class HBShaper:
    """Shapes text with HarfBuzz for one font file; positions in font units."""

    def __init__(self, font_path: str | Path):
        self.path = str(font_path)
        blob = hb.Blob.from_file_path(self.path)
        face = hb.Face(blob)
        self.upem: int = face.upem
        self.font = hb.Font(face)
        self.font.scale = (self.upem, self.upem)
        tt = TTFont(self.path, lazy=True, fontNumber=0)
        self._glyph_order = tt.getGlyphOrder()
        tt.close()

    def shape(self, text: str, features: dict | None = None) -> list[GlyphPlacement]:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.font, buf, features or {})
        out = []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            gid = info.codepoint
            name = (
                self._glyph_order[gid]
                if gid < len(self._glyph_order)
                else f"gid{gid}"
            )
            out.append(
                GlyphPlacement(
                    gid=gid,
                    name=name,
                    cluster=info.cluster,
                    x_advance=pos.x_advance,
                    y_advance=pos.y_advance,
                    x_offset=pos.x_offset,
                    y_offset=pos.y_offset,
                )
            )
        return out

    def glyph_names(self, text: str) -> list[str]:
        return [p.name for p in self.shape(text)]

    def has_notdef(self, text: str) -> bool:
        return any(p.gid == 0 for p in self.shape(text))

    def advance(self, text: str) -> float:
        return sum(p.x_advance for p in self.shape(text))


@lru_cache(maxsize=64)
def _get_shaper(font_path: str, sig: tuple) -> HBShaper:
    return HBShaper(font_path)


def get_shaper(font_path: str) -> HBShaper:
    st = Path(font_path).stat()  # key on identity: rewritten files re-shape
    return _get_shaper(str(font_path), (st.st_mtime_ns, st.st_size))
