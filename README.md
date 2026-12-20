# Srijika (सृजिका)

**Style-conditioned glyph diffusion for Indic fonts.** Give Srijika a style
(a text description, a donor font, or a logo) and it redraws an OFL template
font in that style for Devanagari, Tamil, Bengali, Telugu, Kannada,
Malayalam, Gujarati, Gurmukhi or Odia. The output is an installable TTF with
working shaping: conjuncts, matras and mark positioning.

- **Try it:** [huggingface.co/spaces/anilpai/srijika](https://huggingface.co/spaces/anilpai/srijika) (ZeroGPU)
- **Model card:** [huggingface.co/loopdesk-ai/srijika](https://huggingface.co/loopdesk-ai/srijika)
- **Paper:** [Srijika: OpenType-Layout-Reusing Font Restyling for Nine Indic Scripts](https://arxiv.org/abs/2609.05661) (arXiv:2609.05661)
- **Companion models:** [Lipika](https://huggingface.co/loopdesk-ai/lipika) (font
  recognition, style backbone), [Lipika-FontCLIP](https://huggingface.co/loopdesk-ai/lipika-fontclip)
  (text ↔ font retrieval)

> **The model weights are not distributed.** This repository contains the
> inference pipeline only. Use the hosted Space or its API to generate fonts.
> For commercial use or weight access, contact **anil@loopdesk.ai**.

## Pipeline

```
description ──FontCLIP──▶ donor font ─┐
donor font / logo ────────────────────┴─▶ 6 style reference tiles
                                              │  Lipika ConvNeXt-V2 (frozen) + attention pool
template glyph tile (128 px) ──────────▶ UNet diffusion (v-pred, DDIM 50, CFG 4.5)
                                              │
            content gate (ContentNet) ── retry ladder ── template fallback
            harmonize: stroke-weight regen + baseline snap
            critic: style match · novelty · legibility
                                              │
     potrace ▶ skia-pathops ▶ cu2qu ▶ glyf ── assemble into template (GSUB/GPOS kept)
     HarfBuzz shaped-cluster verify ── revert glyphs that break clusters ──▶ TTF
```

| module | role |
|---|---|
| `srijika/pipeline.py` | `Pipeline.restyle()` = `draw()` (GPU stages) + `build()` (CPU stages) |
| `srijika/generator.py`, `model.py` | diffusion UNet + style encoder, DDIM sampler |
| `srijika/content.py` | content-identity gate, gated generation, cluster verify/repair |
| `srijika/harmonize.py` | stroke-weight and baseline harmonization |
| `srijika/critic.py` | style match / novelty / legibility report |
| `srijika/refs.py`, `logo.py` | style references from a font, images or a logo |
| `srijika/vector.py`, `assemble.py` | tracing and font assembly |
| `srijika/search.py` | text → donor retrieval (Lipika-FontCLIP) |
| `srijika/specimen.py`, `parametric.py` | specimens and weight/counter/em-fill axes |
| `space/` | the Hugging Face ZeroGPU Space |

`Pipeline.draw()` holds every GPU stage (diffusion, content gate, harmonize,
critic) and returns plain arrays; `Pipeline.build()` traces, assembles and
cluster-checks on CPU. The Space runs `draw()` as a single ZeroGPU
`@spaces.GPU` task per request, sized to the glyph count. A deadline makes
optional refinement (gate retries, weight regeneration) stop early rather
than overrun, and `build()` runs outside the GPU task so CPU work is not
billed as GPU time.

## Using the hosted model

```python
# pip install "gradio_client>=2"
from gradio_client import Client

client = Client("anilpai/srijika")  # token="hf_..." uses your ZeroGPU quota
donor, status, specimen, ttf = client.predict(
    "a heavy rounded poster font", "devanagari", "Draft", 4.5, 7,
    api_name="/generate")
```

`"Full font"` instead of `"Draft"` renders every glyph: roughly 5–25 GPU
minutes depending on the script, billed to your ZeroGPU quota (PRO).

## Running locally (weight holders only)

Requires the private weights (`loopdesk-ai/srijika-weights`), Python ≥ 3.11
and the `potrace` binary (`brew install potrace` / `apt install potrace`).

```bash
pip install -e ".[search]"
export SRIJIKA_WEIGHTS=/path/to/srijika-weights   # or a Hub token with access
python -m srijika --donor-font Brand.ttf --script tamil --out BrandTamil.ttf
python -m srijika --text "thin elegant serif" --script bengali --out out.ttf  # needs SRIJIKA_ASSETS
python -m srijika --logo logo.png --script devanagari --out out.ttf --limit 30
```

Artifact lookup: an explicit path, then `$SRIJIKA_WEIGHTS` / `$SRIJIKA_ASSETS`,
then the `/weights` / `/assets` Space mounts, then `snapshot_download` of the
private repos. Public dependencies (the Lipika backbone and FontCLIP) are
pinned to exact Hub revisions.

## Tests

```bash
pip install -e ".[test]"
pytest tests            # unit tests; weight tests run when SRIJIKA_WEIGHTS is set
```

## License

- **Code:** [PolyForm Noncommercial 1.0.0](LICENSE). Free for non-commercial
  use. **Commercial use requires permission: contact anil@loopdesk.ai.**
- **Model and hosted Space:** CC BY-NC 4.0, with the same commercial contact.
- **Generated fonts** are modified versions of SIL Open Font License 1.1
  template fonts and remain under the OFL (Reserved Font Names are dropped
  and the original notices are kept).

## Citation

```bibtex
@misc{pai2026srijika,
  title         = {Srijika: OpenType-Layout-Reusing Font Restyling for Nine Indic Scripts},
  author        = {Pai, Anil},
  year          = {2026},
  eprint        = {2609.05661},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.05661}
}
```

Copyright 2026 Loopdesk AI.
