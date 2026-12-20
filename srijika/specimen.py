"""Specimen cards and parametric-axis helpers (CPU only)."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .raster import GlyphRasterizer

SAMPLES = {
    "devanagari": ["देवनागरी लिपि", "कखगघङ चछजझ", "अआइईउऊ ऋए"],
    "tamil": ["தமிழ் எழுத்து", "கஙசஞடண தநப", "அஆஇஈஉஊ எஏ"],
    "bengali": ["বাংলা অক্ষর", "কখগঘঙ চছজঝ", "অআইঈউঊ এঐ"],
    "telugu": ["తెలుగు లిపి", "కఖగఘఙ చఛజఝ", "అఆఇఈఉఊ ఎఏ"],
    "kannada": ["ಕನ್ನಡ ಲಿಪಿ", "ಕಖಗಘಙ ಚಛಜಝ", "ಅಆಇಈಉಊ ಎಏ"],
    "malayalam": ["മലയാളം ലിപി", "കഖഗഘങ ചഛജഝ", "അആഇഈഉഊ എഏ"],
    "gujarati": ["ગુજરાતી લિપિ", "કખગઘઙ ચછજઝ", "અઆઇઈઉઊ એઐ"],
    "gurmukhi": ["ਗੁਰਮੁਖੀ ਲਿਪੀ", "ਕਖਗਘਙ ਚਛਜਝ", "ਅਆਇਈਉਊ ਏਐ"],
    "odia": ["ଓଡ଼ିଆ ଲିପି", "କଖଗଘଙ ଚଛଜଝ", "ଅଆଇଈଉଊ ଏଐ"],
}

AXIS_RANGES = {"weight": (-80.0, 80.0), "counter": (0.7, 1.3),
               "emfill": (0.85, 1.15)}


def check_axes(weight: float = 0.0, counter: float = 1.0,
               emfill: float = 1.0) -> bool:
    """Validate axis ranges; True if any axis is non-default."""
    for name, v in (("weight", weight), ("counter", counter),
                    ("emfill", emfill)):
        lo, hi = AXIS_RANGES[name]
        if not lo <= v <= hi:
            raise ValueError(f"{name} out of range [{lo}, {hi}]")
    return bool(weight) or counter != 1.0 or emfill != 1.0


def apply_axes(ttf: bytes, weight: float = 0.0, counter: float = 1.0,
               emfill: float = 1.0) -> tuple[bytes, dict | None]:
    if not check_axes(weight, counter, emfill):
        return ttf, None
    from .parametric import adjust_bytes
    return adjust_bytes(ttf, weight, counter, emfill)


def axes_filename(fname: str, weight: float = 0.0, counter: float = 1.0,
                  emfill: float = 1.0) -> str:
    if not check_axes(weight, counter, emfill):
        return fname
    from .parametric import axis_suffix
    sfx = axis_suffix(weight, counter, emfill)
    return (fname.removesuffix(".ttf") + "_"
            + sfx.replace(" ", "_").replace("+", "") + ".ttf")


def _crop(im: Image.Image, pad: int) -> Image.Image:
    a = np.asarray(im)
    ys, xs = np.where(a < 240)
    if not ys.size:
        return im
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad),
                    min(a.shape[1], xs.max() + pad),
                    min(a.shape[0], ys.max() + pad)))


def specimen_png(ttf: bytes, script: str, weight: float = 0.0,
                 counter: float = 1.0, emfill: float = 1.0) -> bytes:
    """Three-line specimen card (black on white) for a TTF."""
    ttf, _ = apply_axes(ttf, weight, counter, emfill)
    with tempfile.NamedTemporaryFile(suffix=".ttf") as tf:
        tf.write(ttf)
        tf.flush()
        lines = []
        for text, canvas in zip(SAMPLES.get(script, SAMPLES["devanagari"]),
                                (620, 430, 430)):
            im = GlyphRasterizer(tf.name, canvas=canvas).cluster_image(text)
            if im is None:
                continue
            lines.append(_crop(ImageOps.invert(im.convert("L")), 10))
    if not lines:
        raise ValueError("could not render a specimen for this font")
    width, margin, gap = 900, 42, 26
    scale = min(1.0, (width - 2 * margin) / max(ln.width for ln in lines))
    lines = [ln.resize((max(1, int(ln.width * scale)),
                        max(1, int(ln.height * scale)))) for ln in lines]
    h = 2 * margin + sum(ln.height for ln in lines) + gap * (len(lines) - 1)
    card = Image.new("L", (width, h), 255)
    y = margin
    for ln in lines:
        card.paste(ln, (margin, y))
        y += ln.height + gap
    buf = io.BytesIO()
    card.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def donor_preview_png(path: str | Path, script: str = "devanagari") -> bytes:
    """One-line render of a donor font (falls back to any script it has)."""
    im = None
    rr = GlyphRasterizer(str(path), canvas=380)
    for s in [script] + [s for s in SAMPLES if s != script]:
        im = rr.cluster_image(SAMPLES.get(s, SAMPLES["devanagari"])[0])
        if im is not None:
            break
    if im is None:
        raise ValueError("could not render this donor font")
    im = _crop(ImageOps.invert(im.convert("L")), 8)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()
