"""Srijika · सृजिका — Indic font restyling on ZeroGPU.

Describe a style (or pick a preset) and Srijika redraws a template font's
glyphs in that style with a diffusion model, then builds an installable
TTF. Model weights are mounted read-only from a private repo and are never
served by this app.
"""

import spaces  # must come before torch initialises CUDA
import spaces.config
from spaces.zero.errors import ZeroGPUClientError, ZeroGPUTaskAborted

import functools
import io
import logging
import os
import re
import tempfile
import time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from srijika.pipeline import Pipeline, safe_family
from srijika.refs import SCRIPTS, refs_from_font, refs_from_logo, template_script
from srijika.search import DonorSearch
from srijika.specimen import (AXIS_RANGES, apply_axes, axes_filename,
                              donor_preview_png, specimen_png)

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("srijika")
log.setLevel(logging.INFO)


def _guard_parent_cuda_queries() -> None:
    """Transformers asks `torch.cuda.is_current_stream_capturing()` during
    CPU inference (the FontCLIP text search). In the GPU-less ZeroGPU parent
    that runtime query leaves the process unable to fork a working GPU
    worker ("No CUDA GPUs are available"). Answer it in the parent only;
    GPU workers (CUDA_VISIBLE_DEVICES set) keep the real call."""
    if not spaces.config.Config.zero_gpu:
        return
    real = torch.cuda.is_current_stream_capturing

    def is_current_stream_capturing():
        if not os.environ.get("CUDA_VISIBLE_DEVICES"):
            return False
        return real()

    torch.cuda.is_current_stream_capturing = is_current_stream_capturing


_guard_parent_cuda_queries()

DRAFT_GLYPHS = 30
STEPS = 50
UPLOADERS = {u.strip().lower() for u in
             os.environ.get("SRIJIKA_UPLOADERS", "anilpai").split(",")
             if u.strip()}


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# A restyle is ONE @spaces.GPU task: ZeroGPU's per-request proxy token
# expires within minutes, so later GPU calls in the same request would be
# refused. Its duration is an upper bound that must fit in the caller's
# remaining quota (ZeroGPU only charges the time actually used). Measured
# on a half RTX Pro 6000: ~16 ms per glyph per DDIM step (CFG, bf16).
GPU_FIXED_S = _env_float("SRIJIKA_GPU_FIXED_S", 36)  # warm-up, critic, slack
SEC_PER_GLYPH_STEP = _env_float("SRIJIKA_SEC_PER_GLYPH_STEP", 0.016)
REFINE_FACTOR = _env_float("SRIJIKA_REFINE_FACTOR", 1.7)  # gate retries, regen
GPU_MAX_S = _env_float("SRIJIKA_GPU_MAX_S", 1500)  # PRO tasks cap at 40 min
GPU_SAFETY_S = _env_float("SRIJIKA_GPU_SAFETY_S", 10)

PIPE = Pipeline.load(device=os.environ.get("SRIJIKA_DEVICE", "cuda"))
SEARCH = DonorSearch(PIPE.assets, device="cpu")
PRESETS_DIR = PIPE.assets / "presets" if PIPE.assets else None
for _run_name in PIPE.gates:  # cluster checks run on CPU, outside the GPU task
    PIPE.gate_on(_run_name, "cpu")


def _draw_duration(refs, template, guidance, seed, limit, donor,
                   progress=None) -> int:
    n = PIPE.glyph_count(template, limit)
    est = GPU_FIXED_S + n * STEPS * SEC_PER_GLYPH_STEP * REFINE_FACTOR
    return int(min(est, GPU_MAX_S))


@spaces.GPU(duration=_draw_duration)
def _draw(refs, template, guidance, seed, limit, donor, progress=None):
    budget = _draw_duration(refs, template, guidance, seed, limit, donor)
    t = time.monotonic()
    out = PIPE.draw(
        refs, template=template, guidance=guidance, steps=STEPS, seed=seed,
        limit=limit, donor=donor, log=log.info,
        progress=(lambda f, m: progress(f, desc=m)) if progress else None,
        deadline=t + budget - GPU_SAFETY_S)
    log.info("draw: %d glyphs in %.0fs of %ds", out["glyphs"],
             time.monotonic() - t, budget)
    return out


# ------------------------------------------------------------------ UI text
EXAMPLES = [
    ["a heavy rounded poster font", "devanagari"],
    ["thin elegant headline serif", "devanagari"],
    ["playful comic lettering for kids", "bengali"],
    ["clean geometric UI font", "tamil"],
    ["warm rounded friendly font", "kannada"],
    ["sharp modern tech branding", "telugu"],
    ["traditional elegant bookish serif", "malayalam"],
    ["bold cinematic display font", "gujarati"],
    ["clean geometric sans", "gurmukhi"],
    ["warm rounded friendly font", "odia"],
    ["brush calligraphy with dramatic strokes", "devanagari"],
]

CSS = """
.gradio-container {max-width: 1080px !important; margin: 0 auto;}
#hero {text-align:center; padding: 26px 10px 6px;}
#hero h1 {font-size: 2.5em; margin: 0;
  background: linear-gradient(90deg,#f59e0b,#ef4444,#a855f7);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
#hero p {color:#6b7280; margin-top:6px; font-size:1.05em;}
.badge {display:inline-block; background:#111827; color:#e5e7eb;
  border-radius:999px; padding:3px 12px; margin:2px; font-size:.8em;}
#donorcard {border:1px solid #e5e7eb; border-radius:14px; padding:14px;
  background:linear-gradient(180deg,#fffbeb,#ffffff);}
footer {display:none !important;}
"""

HERO = """
<div id="hero">
  <h1>Srijika · सृजिका</h1>
  <p>Describe a font in plain words &rarr; a diffusion model draws it,
     glyph by glyph, for Devanagari, Tamil, Bengali, Telugu, Kannada,
     Malayalam, Gujarati, Gurmukhi &amp; Odia.</p>
  <span class="badge">text &rarr; font</span>
  <span class="badge">glyph diffusion</span>
  <span class="badge">FontCLIP retrieval</span>
  <span class="badge">parametric axes</span>
  <span class="badge">ZeroGPU</span>
</div>
"""

ABOUT = """
**How it works.** [Lipika-FontCLIP](https://huggingface.co/loopdesk-ai/lipika-fontclip)
embeds your description and retrieves the closest real Indic font from the
donor corpus. Srijika encodes a few of that font's glyphs into a style
embedding and redraws every glyph of an OFL template font in that style
(DDIM, 50 steps). A content gate rejects glyphs that lost their identity,
stroke weight and baselines are harmonized, and the outlines are traced and
assembled into the template, so shaping (conjuncts, matras) keeps working.
Glyphs that break a shaped cluster stay as the template's.

**Draft vs full font.** A draft restyles the first 30 glyphs (about a GPU
minute). A full font takes roughly 5–25 GPU minutes depending on the
script, so it needs sign-in and a Hugging Face PRO quota. GPU time is
counted against *your* daily ZeroGPU quota.

**Parametric axes.** Weight, counter and em-fill are geometric transforms
applied to the finished font, so one generation gives a small family.

**Licensing.** The model and this Space are free for **non-commercial**
use (CC BY-NC 4.0). For commercial use, contact
**[anil@loopdesk.ai](mailto:anil@loopdesk.ai)**. Generated fonts are
modified versions of SIL OFL 1.1 template fonts and remain under the OFL.

Model card: [loopdesk-ai/srijika](https://huggingface.co/loopdesk-ai/srijika) ·
Code: [github.com/Loopdesk-AI/srijika](https://github.com/Loopdesk-AI/srijika) ·
Paper: [arXiv:2609.05661](https://huggingface.co/papers/2609.05661).
The model weights are not distributed.
"""


# ------------------------------------------------------------------ helpers
def _user(profile):
    return (profile.username or "").lower() if profile else ""


def _png(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def _ttf_file(data: bytes, name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "", name).strip(".")[:80] or "Srijika"
    path = Path(tempfile.mkdtemp(prefix="srj-")) / f"{name}.ttf"
    path.write_bytes(data)
    return str(path)


def _status(res: dict) -> str:
    c, s = res["critic"], res["stats"]
    acc = (c.get("cluster") or {}).get("acc")
    bits = [f"**{s['replaced']} glyphs drawn** of {s['glyphs']}",
            f"style match {c['match_cos']:.2f}" if "match_cos" in c else "",
            f"legible {c['legible_frac']:.2f}" if "legible_frac" in c else "",
            f"cluster acc {acc:.2f}" if acc is not None else "",
            f"{s['seconds']} s"]
    return "✅ " + " · ".join(b for b in bits if b)


def _from_ui(request) -> bool:
    """The browser UI marks its calls; gradio_client / API calls don't."""
    return (request is not None
            and request.headers.get("x-gradio-user") == "app")


def _run(refs, script, family, mode, guidance, seed, donor, profile,
         request, progress):
    full = mode == "Full font"
    # Full fonts take several GPU minutes of the caller's ZeroGPU quota.
    # ZeroGPU enforces that per caller (API callers pass their HF token);
    # this check only stops anonymous browser visitors from starting a
    # render their small quota can't cover.
    if full and profile is None and _from_ui(request):
        raise gr.Error("Sign in with Hugging Face to render a full font.")
    drawn = _draw(refs, PIPE.template_for(script), float(guidance),
                  int(seed), 0 if full else DRAFT_GLYPHS, donor, progress)
    res = PIPE.build(drawn, family, log=log.info, gate_device="cpu",
                     progress=lambda f, m: progress(f, desc=m))
    state = {"ttf": res["ttf"], "script": res["params"]["script"],
             "family": res["params"]["family"]}
    return (_status(res), _png(specimen_png(res["ttf"], state["script"])),
            _ttf_file(res["ttf"], state["family"].replace(" ", "")), state)


def _guard(fn):
    """Show user errors; hide internals (paths, tracebacks) for the rest.
    functools.wraps keeps the signature Gradio inspects for OAuth/progress."""
    @functools.wraps(fn)
    def wrapped(*a, **kw):
        try:
            return fn(*a, **kw)
        except gr.Error:
            raise
        except ZeroGPUClientError:
            raise  # quota / duration / queue messages meant for the user
        except ZeroGPUTaskAborted:
            log.warning("%s: GPU task aborted", fn.__name__)
            raise gr.Error("The GPU task ran past its time limit. "
                           "Please retry, or try a draft.")
        except ValueError as e:
            raise gr.Error(str(e)[:300])
        except Exception:
            log.exception("%s failed", fn.__name__)
            raise gr.Error("Something went wrong on our side. Please retry.")
    return wrapped


# ----------------------------------------------------------------- handlers
@_guard
def do_search(query, script):
    if not (query or "").strip():
        raise gr.Error("Type a description first.")
    d = SEARCH.search(query[:300], k=6, script=script or None)
    rows, gallery = [], []
    for r in d["results"]:
        rows.append(f"**{r['family']}** · score {r['score']:.3f}")
        p = SEARCH.path(r["file"])
        if p is not None:
            try:
                gallery.append((_png(donor_preview_png(
                    p, script or "devanagari")), r["family"]))
            except Exception:
                log.warning("donor preview failed for %s", r["family"])
    md = (f"**{d.get('n_candidates', len(d['results']))} candidate faces "
          f"searched**. Top matches:\n\n" + "\n\n".join(rows))
    return md, gr.update(value=gallery, visible=bool(gallery))


@_guard
def do_generate(text, script, mode, guidance, seed,
                profile: gr.OAuthProfile | None = None,
                request: gr.Request = None,
                progress=gr.Progress()):
    if not (text or "").strip():
        raise gr.Error("Type a description first.")
    if script not in SCRIPTS:
        raise gr.Error(f"Pick a script: {', '.join(SCRIPTS)}")
    progress(0.01, desc="Finding the closest real font")
    hits = SEARCH.search(text[:300], k=5, script=script)
    top = next((r for r in hits["results"] if r["available"]), None)
    if top is None:
        raise gr.Error("No donor font matched; try another description.")
    donor_md = (f"### 🎯 Donor: **{top['family']}**\n"
                f"score {top['score']:.3f} · "
                f"{hits.get('n_candidates', '?')} faces searched")
    refs = refs_from_font(str(SEARCH.path(top["file"])))
    family = safe_family(f"Srijika {top['family']}")
    out = _run(refs, script, family, mode, guidance, seed,
               Path(top["file"]).stem, profile, request, progress)
    return (donor_md,) + out + (gr.update(visible=True),)


@_guard
def do_restyle_upload(file, script, mode, guidance, seed,
                      profile: gr.OAuthProfile | None = None,
                      progress=gr.Progress()):
    if _user(profile) not in UPLOADERS:
        raise gr.Error("Uploading your own font or logo is invite-only "
                       "for now. Contact anil@loopdesk.ai.")
    if file is None:
        raise gr.Error("Upload a .ttf/.otf font or a .png/.jpg logo.")
    ext = Path(file).suffix.lower()
    if ext in (".ttf", ".otf"):
        refs, donor = refs_from_font(file), Path(file).stem
    elif ext in (".png", ".jpg", ".jpeg"):
        refs, donor = refs_from_logo(file), None
    else:
        raise gr.Error("Unsupported file type; use ttf/otf or png/jpg.")
    family = safe_family(f"Srijika {donor or 'Logo'}")
    return _run(refs, script, family, mode, guidance, seed, donor, profile,
                None, progress)


@_guard
def do_axes(state, weight, counter, emfill):
    if not state:
        raise gr.Error("Generate a font first.")
    data, _ = apply_axes(state["ttf"], weight, counter, emfill)
    fname = axes_filename(state["family"].replace(" ", "") + ".ttf",
                          weight, counter, emfill)
    return (_png(specimen_png(data, state["script"])),
            _ttf_file(data, fname.removesuffix(".ttf")))


def _preset_choices():
    if PRESETS_DIR is None or not PRESETS_DIR.is_dir():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.ttf"))


PRESETS = _preset_choices()


@_guard
def do_preset(pid, weight, counter, emfill):
    if pid not in PRESETS:
        raise gr.Error("Pick a preset.")
    from fontTools.ttLib import TTFont

    data = (PRESETS_DIR / f"{pid}.ttf").read_bytes()
    script = template_script(TTFont(io.BytesIO(data), lazy=True)
                             .getBestCmap())
    data, _ = apply_axes(data, weight, counter, emfill)
    fname = axes_filename(f"{pid}.ttf", weight, counter, emfill)
    return (_png(specimen_png(data, script)),
            _ttf_file(data, fname.removesuffix(".ttf")))


# ----------------------------------------------------------------------- UI
def _axes_sliders():
    w = gr.Slider(-40, AXIS_RANGES["weight"][1], 0, step=5, label="Weight")
    c = gr.Slider(0.8, 1.2, 1.0, step=0.05, label="Counter")
    e = gr.Slider(0.95, 1.06, 1.0, step=0.01, label="Em-fill")
    return w, c, e


def _gen_controls():
    with gr.Row():
        mode = gr.Radio(["Draft", "Full font"], value="Draft",
                        label="Size",
                        info=f"Draft = first {DRAFT_GLYPHS} glyphs. "
                             "Full font: 5–25 GPU min, needs PRO.")
    with gr.Accordion("Advanced", open=False):
        with gr.Row():
            guidance = gr.Slider(1.0, 8.0, 4.5, step=0.5,
                                 label="Style guidance")
            seed = gr.Number(7, precision=0, minimum=0, maximum=2**31 - 1,
                             label="Seed")
    return mode, guidance, seed


with gr.Blocks(title="Srijika: text to Indic font") as demo:
    gr.HTML(HERO)
    with gr.Row():
        gr.LoginButton(size="sm")

    with gr.Tab("✨ Text → Font"):
        with gr.Row():
            txt = gr.Textbox(label="Describe your font", max_length=300,
                             placeholder="e.g. a heavy rounded poster font "
                                         "with warm friendly curves",
                             scale=4)
            scr = gr.Dropdown(list(SCRIPTS), value="devanagari",
                              label="Script", scale=1)
        mode, guidance, seed = _gen_controls()
        gen_btn = gr.Button("Generate font", variant="primary")
        gr.Examples(EXAMPLES, inputs=[txt, scr], label="Try one of these")
        donor_card = gr.Markdown(elem_id="donorcard")
        status = gr.Markdown()
        preview = gr.Image(label="Specimen", type="pil", interactive=False)
        ttf_out = gr.File(label="Download TTF")
        state = gr.State(None)
        with gr.Group(visible=False) as axes_grp:
            gr.Markdown("#### 🎛 Parametric axes: restyle without "
                        "re-generating")
            with gr.Row():
                w, c, e = _axes_sliders()
            ax_btn = gr.Button("Apply axes")
        # start jobs promptly so the GPU task is requested while the
        # caller's ZeroGPU token is fresh; ZeroGPU itself queues for GPUs
        gen_btn.click(do_generate, [txt, scr, mode, guidance, seed],
                      [donor_card, status, preview, ttf_out, state, axes_grp],
                      api_name="generate", concurrency_limit=16)
        ax_btn.click(do_axes, [state, w, c, e], [preview, ttf_out],
                     api_name=False)

    with gr.Tab("🎨 Preset gallery"):
        gr.Markdown("Pre-generated Srijika families: instant download, "
                    "same parametric axes.")
        pre_dd = gr.Dropdown(PRESETS, value=PRESETS[0] if PRESETS else None,
                             label=f"Preset ({len(PRESETS)} available)")
        with gr.Row():
            pw, pc, pe = _axes_sliders()
        pre_btn = gr.Button("Render specimen", variant="primary")
        pre_img = gr.Image(label="Specimen", type="pil", interactive=False)
        pre_file = gr.File(label="Download TTF")
        pre_btn.click(do_preset, [pre_dd, pw, pc, pe], [pre_img, pre_file],
                      api_name="preset")

    with gr.Tab("🔎 Donor search"):
        gr.Markdown("Which **real** Indic fonts best match a description "
                    "(Lipika-FontCLIP fc-v7).")
        with gr.Row():
            sq = gr.Textbox(label="Description", max_length=300,
                            placeholder="thin elegant headline serif",
                            scale=4)
            ss = gr.Dropdown([""] + list(SCRIPTS), value="",
                             label="Script filter", scale=1)
        s_btn = gr.Button("Search corpus", variant="primary")
        s_md = gr.Markdown()
        s_gal = gr.Gallery(label="Top donor faces", columns=3, height=420,
                           visible=False)
        s_btn.click(do_search, [sq, ss], [s_md, s_gal], api_name="search")

    with gr.Tab("🖋 Your font / logo"):
        gr.Markdown("Restyle from your own font or logo (**invite-only**; "
                    "sign in first). The image needs 2+ separate letters.")
        up = gr.File(label="Font (.ttf/.otf) or logo (.png/.jpg)",
                     file_types=[".ttf", ".otf", ".png", ".jpg", ".jpeg"])
        up_scr = gr.Dropdown(list(SCRIPTS), value="devanagari",
                             label="Script")
        up_mode, up_guid, up_seed = _gen_controls()
        up_btn = gr.Button("Restyle", variant="primary")
        up_status = gr.Markdown()
        up_img = gr.Image(label="Specimen", type="pil", interactive=False)
        up_file = gr.File(label="Download TTF")
        up_state = gr.State(None)
        up_btn.click(do_restyle_upload,
                     [up, up_scr, up_mode, up_guid, up_seed],
                     [up_status, up_img, up_file, up_state],
                     api_name=False, concurrency_limit=2)

    with gr.Tab("ℹ️ About"):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.queue(max_size=32, default_concurrency_limit=8).launch(
        css=CSS, theme=gr.themes.Soft(primary_hue="amber"),
        blocked_paths=["/weights", "/assets", str(PIPE.weights)]
        + ([str(PIPE.assets)] if PIPE.assets else []),
        max_file_size="10mb", show_error=False, ssr_mode=False)
