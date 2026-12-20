---
title: Srijika — Indic Font Generator
emoji: ✒️
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
hf_oauth: true
models:
  - loopdesk-ai/srijika
  - loopdesk-ai/lipika
  - loopdesk-ai/lipika-fontclip
short_description: Describe a font in words; AI draws it in 9 Indic scripts
---

# Srijika · सृजिका: text to Indic font

Type *"a heavy rounded poster font"* and get an installable **TTF** in
Devanagari, Tamil, Bengali, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi
or Odia, drawn glyph by glyph by a diffusion model.

- **Text → Font**: [Lipika-FontCLIP](https://huggingface.co/loopdesk-ai/lipika-fontclip)
  retrieves the closest real Indic font for your description. Srijika then
  redraws an OFL template font in that style and rebuilds a working font
  (shaping, conjuncts and matras preserved).
- **Draft or full font**: a draft restyles 30 glyphs in about a GPU minute.
  A full font (210–1150 glyphs depending on script) takes roughly 5–25 GPU
  minutes and runs as one GPU task, so it needs a Hugging Face PRO quota.
- **Parametric axes**: weight, counter and em-fill give a small family
  from one generation.
- **Preset gallery** and **donor search** for exploring the corpus.

Runs on ZeroGPU. GPU time counts against the visitor's daily ZeroGPU quota
(anonymous 2 min, free 5 min, PRO 40 min). ZeroGPU only charges the time a
job actually uses, but a job starts only if your remaining quota covers its
reserved maximum (up to ~38 min for the largest full fonts).

## API

```python
# pip install "gradio_client>=2"
from gradio_client import Client

client = Client("anilpai/srijika")  # pass token="hf_..." to use your quota
donor, status, specimen, ttf = client.predict(
    "a heavy rounded poster font", "devanagari", "Draft", 4.5, 7,
    api_name="/generate")
print(status, ttf)  # ttf = local path of the downloaded font
```

Pass `"Full font"` instead of `"Draft"` for a complete font; it is billed
to the token's ZeroGPU quota (PRO recommended). In the browser, sign in to
render a full font.

## License

- **Model and this Space:** free for **non-commercial** use under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  **Commercial use requires permission: contact
  [anil@loopdesk.ai](mailto:anil@loopdesk.ai).**
- **Code:** [PolyForm Noncommercial 1.0.0](https://github.com/Loopdesk-AI/srijika/blob/main/LICENSE).
- **Generated fonts** are modified versions of SIL Open Font License 1.1
  template fonts and stay under the OFL.

The model weights are not distributed. Model card:
[loopdesk-ai/srijika](https://huggingface.co/loopdesk-ai/srijika) ·
Paper: [arXiv:2609.05661](https://huggingface.co/papers/2609.05661).
