"""Srijika (सृजिका): style-conditioned glyph diffusion for Indic fonts.

Inference code only. The model weights are not distributed; use the
hosted Space (https://huggingface.co/spaces/anilpai/srijika) or its API.
"""

__version__ = "1.0.0"

from .refs import (REF_GLYPHS, SCRIPTS, donor_precheck, refs_from_font,
                   refs_from_images, refs_from_logo)

__all__ = ["REF_GLYPHS", "SCRIPTS", "Pipeline", "donor_precheck",
           "refs_from_font", "refs_from_images", "refs_from_logo"]


def __getattr__(name):
    if name == "Pipeline":
        from .pipeline import Pipeline
        return Pipeline
    raise AttributeError(name)
