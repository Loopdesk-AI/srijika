"""Style references: donor font / logo image / letter crops -> ref tensors."""

from __future__ import annotations

import numpy as np
import torch
from fontTools.ttLib import TTFont
from PIL import Image

from .raster import GlyphRasterizer
from .tensors import to_ref_tensor

SCRIPTS = ("devanagari", "tamil", "bengali", "telugu", "kannada",
           "malayalam", "gujarati", "gurmukhi", "odia")

# Ka-like letter per script: sniffing by it (not by block ranges) avoids
# false positives from shared marks, e.g. the Devanagari danda U+0964 that
# Bengali and Tamil fonts also carry.
KA = {"devanagari": "क", "bengali": "ক", "tamil": "க", "telugu": "క",
      "kannada": "ಕ", "malayalam": "ക", "gujarati": "ક", "gurmukhi": "ਕ",
      "odia": "କ"}

REF_GLYPHS = {
    "devanagari": ["क", "म", "र", "स", "ब", "ठ"],
    "tamil": ["க", "ம", "ர", "ச", "ப", "ழ"],
    "bengali": ["ক", "ম", "র", "স", "ব", "ঠ"],
    "telugu": ["క", "మ", "ర", "స", "బ", "ఠ"],
    "kannada": ["ಕ", "ಮ", "ರ", "ಸ", "ಬ", "ಠ"],
    "malayalam": ["ക", "മ", "ര", "സ", "ബ", "ഠ"],
    "gujarati": ["ક", "મ", "ર", "સ", "બ", "ઠ"],
    "gurmukhi": ["ਕ", "ਮ", "ਰ", "ਸ", "ਬ", "ਠ"],
    "odia": ["କ", "ମ", "ର", "ସ", "ବ", "ଠ"],
}
LATIN_REF_CHARS = ["a", "e", "g", "n", "R", "d"]

# order matters: first hit wins (matches the reference implementation)
_REF_ORDER = ("devanagari", "bengali", "tamil", "telugu", "kannada",
              "malayalam", "gujarati", "gurmukhi", "odia")
_TEMPLATE_ORDER = ("tamil", "bengali", "telugu", "kannada", "malayalam",
                   "gujarati", "gurmukhi", "odia")


def template_script(cmap: dict[int, str]) -> str:
    """Script a template font restyles (defaults to devanagari)."""
    for s in _TEMPLATE_ORDER:
        if ord(KA[s]) in cmap:
            return s
    return "devanagari"


def font_script(cmap: dict[int, str]) -> str | None:
    """Primary Indic script of a donor font, or None (Latin-only)."""
    for s in _REF_ORDER:
        if ord(KA[s]) in cmap:
            return s
    return None


def refs_from_font(path: str, k: int = 6) -> torch.Tensor:
    """Render K reference tiles from a donor font (Indic if present, else
    Latin) -> [K,3,224,224]."""
    r = GlyphRasterizer(path)
    cmap = TTFont(path, lazy=True).getBestCmap()
    s = font_script(cmap)
    texts = REF_GLYPHS[s] if s else LATIN_REF_CHARS
    tiles = []
    for t in texts[:k]:
        img = r.cluster_image(t)
        if img is not None and np.asarray(img).max() > 16:
            tiles.append(to_ref_tensor(np.asarray(img)))
    if len(tiles) < 3:
        raise ValueError("could not render enough reference glyphs "
                         "from this font")
    return torch.stack(tiles)


def refs_from_images(paths: list[str]) -> torch.Tensor:
    """Pre-cropped single-letter images (either polarity) -> refs."""
    tiles = []
    for p in paths:
        a = np.asarray(Image.open(p).convert("L").resize((128, 128),
                                                         Image.LANCZOS))
        if a.mean() > 127:  # dark ink on light bg -> invert
            a = 255 - a
        tiles.append(to_ref_tensor(a))
    return torch.stack(tiles)


def refs_from_logo(path: str, k: int = 6) -> torch.Tensor:
    """Logo/poster image -> letters auto-segmented -> refs."""
    from .logo import letter_tiles_from_image

    tiles = letter_tiles_from_image(path, k=k)
    if len(tiles) < 2:
        raise ValueError(f"only {len(tiles)} letters found in the image; "
                         "need at least 2")
    return torch.stack([to_ref_tensor(t) for t in tiles])


def donor_precheck(refs: torch.Tensor) -> dict:
    """Density-hull pre-check on donor ref tiles.

    Median bbox-ink density of the refs, banded against measured donors:
    Mukta-Bold 0.51 / Lobster 0.56 (11% fallback) / Modak 0.75 (21%,
    blackest real Indic font) / AlfaSlab 0.765 (54%, beyond the training
    hull). The model interpolates within the corpus density hull; warn
    instead of failing silently.
    """
    ds = []
    for t in refs:  # [3,224,224] black-on-white [0,1]
        a = t[0].cpu().numpy()
        ink = a < 0.5
        ys, xs = np.where(ink)
        if len(xs) == 0:
            continue
        area = (ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)
        ds.append(float(ink.sum()) / float(area))
    d = float(np.median(ds)) if ds else 0.0
    if d >= 0.755:
        band, fb, warn = "beyond-hull", "50%+", (
            "donor is heavier than any known Indic design; expect half "
            "the glyphs to keep the template outline")
    elif d >= 0.70:
        band, fb, warn = "hull-edge", "20-30%", (
            "donor is at the boundary of known Indic weights (Modak-class)")
    elif d >= 0.55:
        band, fb, warn = "heavy", "10-25%", ""
    else:
        band, fb, warn = "normal", "5-15%", ""
    return {"density": round(d, 3), "band": band,
            "expected_fallback": fb, "warning": warn}
