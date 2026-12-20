"""End-to-end Srijika pipeline: style refs -> restyled, installable TTF.

    pipe = Pipeline.load(device="cuda")          # needs weights access
    refs = refs_from_font("BrandFont.ttf")
    res = pipe.restyle(refs, script="devanagari", family="Brand Deva")
    open("BrandDeva.ttf", "wb").write(res["ttf"])

Stages (per job):
  1. rasterize the template's script closure into 128 px content tiles
  2. diffusion: style refs + content tile -> styled tile          [GPU]
  3. content gate + guidance-ladder retries                       [GPU embed]
  4. harmonize stroke weight (best-of-N regen) and baselines      [GPU]
  5. critic report (style match, novelty, legibility)             [GPU embed]
  6. trace + assemble into the template, shaped-cluster verify,
     revert glyphs that break clusters                            [CPU + embed]

GPU work goes through the `gpu_*` methods; pass `executor=` to restyle to
run them elsewhere (e.g. a ZeroGPU `@spaces.GPU` function that calls
`getattr(pipe, name)(*args)`). Arguments and results are CPU tensors /
arrays.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from fontTools.ttLib import TTFont

from . import artifacts
from .assemble import replaceable_glyphs, script_glyphs
from .content import ContentGate, gated_generate, repair_font
from .critic import Critic, load_centroids
from .generator import BATCH, Generator
from .harmonize import harmonize_weights, snap_transforms
from .model import load_lipika_backbone
from .raster import GlyphRasterizer
from .refs import donor_precheck, template_script
from .tensors import to_u8, to_unit_tensor

Progress = Callable[[float, str], None]
Executor = Callable[..., object]

_ASM_SCRIPT = {"devanagari": "deva"}  # assemble.SCRIPT_UNICODES key


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def safe_family(name: str, fallback: str = "Srijika") -> str:
    """Family names go into the font name table: keep them plain."""
    name = re.sub(r"[^A-Za-z0-9 \-]", "", name or "").strip()
    name = re.sub(r"\s+", " ", name)[:48].strip()
    return name or fallback


class _GenProxy:
    """`make_gen(g)` product that routes generation through the executor,
    in chunks (multiples of the reseeding batch, so results are identical
    to a single call)."""

    def __init__(self, call: Executor, chunk: int, run: str,
                 guidance: float, steps: int, tick: Callable[[int], None]):
        self.call, self.run = call, run
        self.chunk = max(BATCH, chunk // BATCH * BATCH)
        self.guidance, self.steps, self.tick = guidance, steps, tick

    def generate(self, content: torch.Tensor, refs: torch.Tensor,
                 seed: int = 7) -> torch.Tensor:
        outs = []
        for i in range(0, content.shape[0], self.chunk):
            c = content[i:i + self.chunk]
            outs.append(self.call("gpu_generate", self.run, c, refs,
                                  self.guidance, self.steps, seed))
            self.tick(c.shape[0])
        return torch.cat(outs)


class Pipeline:
    def __init__(self, weights: str | Path, assets: str | Path | None = None,
                 device: str | None = None, backbone: str | Path | None = None):
        self.weights = Path(weights)
        self.assets = Path(assets) if assets else None
        self.device = device or default_device()
        self.routing = artifacts.routing(self.weights)
        bb_file = backbone or artifacts.backbone_file(self.routing)
        self.backbone = load_lipika_backbone(bb_file).to(self.device).eval()
        self.backbone.requires_grad_(False)
        scripts = self.routing["scripts"]
        self.gens = {r: Generator(self.weights / r, self.backbone, self.device)
                     for r in sorted({s["gen"] for s in scripts.values()})}
        self.gates = {r: ContentGate(self.weights / r, self.device)
                      for r in sorted({s["content"] for s in scripts.values()})}
        self.critic = Critic(self.backbone, self.device)
        self.centroids = {s: load_centroids(self.weights / v["critic"])
                          for s, v in scripts.items()}
        self.units = {s: json.loads((self.weights / v["units"]).read_text())
                      ["units"] for s, v in scripts.items()}
        self.gen_chunk = 192

    @classmethod
    def load(cls, weights: str | Path | None = None,
             assets: str | Path | None = None, device: str | None = None,
             download_assets: bool = False) -> "Pipeline":
        return cls(artifacts.weights_dir(weights),
                   artifacts.assets_dir(assets, download=download_assets),
                   device)

    # ------------------------------------------------------------ GPU ops
    def gpu_generate(self, run: str, content: torch.Tensor,
                     refs: torch.Tensor, guidance: float, steps: int,
                     seed: int) -> torch.Tensor:
        return self.gens[run].with_params(guidance, steps).generate(
            content, refs, seed=seed)

    def gpu_gate_embed(self, content_run: str, tiles: np.ndarray
                       ) -> torch.Tensor:
        return self.gates[content_run].embed_u8(tiles)

    def gpu_critic_embed(self, tiles: np.ndarray, refs: torch.Tensor
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.critic.embed(tiles, refs)

    # ------------------------------------------------------------ helpers
    @property
    def scripts(self) -> list[str]:
        return list(self.routing["scripts"])

    def template_path(self, template: str) -> Path:
        if template not in self.routing["templates"]:
            raise ValueError(f"unknown template {template!r}")
        return self.weights / "templates" / template

    def template_tiles(self, template: str, limit: int = 0
                       ) -> tuple[str, dict, dict]:
        """-> (script, content tensors, trace transforms) for a template."""
        tmpl = self.template_path(template)
        font = TTFont(str(tmpl), lazy=True)
        script = template_script(font.getBestCmap())
        keep = script_glyphs(font, _ASM_SCRIPT.get(script, script))
        names = [n for n in replaceable_glyphs(font) if n in keep]
        if limit:
            names = names[:limit]
        r = GlyphRasterizer(str(tmpl))
        content, transforms = {}, {}
        for n in names:
            img = r.glyph_image(n)
            if img is None:
                continue
            a = np.asarray(img)
            if a.max() <= 16:
                continue
            content[n] = to_unit_tensor(a)
            transforms[n] = r.last_t
        return script, content, transforms

    # ------------------------------------------------------------ restyle
    def restyle(self, refs: torch.Tensor, script: str | None = None,
                template: str | None = None, family: str = "Srijika",
                guidance: float = 4.5, steps: int = 50, seed: int = 7,
                limit: int = 0, donor: str | None = None,
                progress: Progress | None = None, log=print,
                executor: Executor | None = None) -> dict:
        """refs [K,3,224,224] -> {"ttf": bytes, "critic", "stats", "params"}.

        Give `script` (uses its default template) or an explicit `template`.
        `limit` > 0 restyles only the first N glyphs (draft).
        """
        t0 = time.time()
        call = executor or (lambda name, *a: getattr(self, name)(*a))
        last = [0.0]

        def prog(frac: float, msg: str) -> None:
            last[0] = max(last[0], frac)
            if progress is not None:
                progress(last[0], msg)

        if template is None:
            if script not in self.routing["scripts"]:
                raise ValueError(f"unknown script {script!r}; "
                                 f"supported: {self.scripts}")
            template = self.routing["scripts"][script]["template"]
        family = safe_family(family)
        tmpl = self.template_path(template)

        precheck = donor_precheck(refs)
        prog(0.02, "Rasterizing template glyphs")
        script, content, transforms = self.template_tiles(template, limit)
        if not content:
            raise ValueError("template has no glyphs to restyle")
        route = self.routing["scripts"][script]
        run, content_run = route["gen"], route["content"]
        anchors = {n: to_u8(t) for n, t in content.items()}
        n_glyphs = len(content)
        log(f"{script}: {n_glyphs} glyphs, gen {run}, gate {content_run}, "
            f"donor band {precheck['band']}")

        gate = self.gates[content_run].session(
            lambda tiles: call("gpu_gate_embed", content_run, tiles))
        done = [0]
        # first pass dominates the cost; retries/regens are budgeted as ~40%
        budget = n_glyphs * 1.4

        def tick(n: int) -> None:
            done[0] += n
            prog(0.05 + 0.55 * min(done[0] / budget, 1.0),
                 f"Drawing glyphs ({min(done[0], n_glyphs)}/{n_glyphs})"
                 if done[0] <= n_glyphs else "Refining glyphs")

        def make_gen(g: float) -> _GenProxy:
            return _GenProxy(call, self.gen_chunk, run, g, steps, tick)

        refs = refs.float().cpu()
        tiles, content_rep = gated_generate(
            make_gen, gate, content, anchors, refs, guidance, seed)
        log(f"content gate: {content_rep['initial_wrong']} wrong initially, "
            f"{len(content_rep['dropped'])} kept as template")
        prog(0.62, "Harmonizing stroke weight and baselines")
        tiles, weight_rep = harmonize_weights(
            make_gen, gate, content, anchors, refs, tiles, guidance, seed,
            n_template=len(content_rep["dropped"]))
        transforms, snap_rep = snap_transforms(tiles, anchors, transforms)

        prog(0.76, "Scoring style match")
        report = self.critic.score(
            tiles, refs, anchors, donor=donor,
            centroids=self.centroids.get(script),
            embed_fn=lambda t, r: call("gpu_critic_embed", t, r))
        report["content"] = {
            "acc": content_rep["final"]["content_acc"],
            "initial_wrong": content_rep["initial_wrong"],
            "retries": content_rep["retries"],
            "dropped": content_rep["dropped"],
        }
        report["harmonize"] = {"weight": weight_rep, "baseline": snap_rep}
        report["donor_precheck"] = precheck

        prog(0.8, "Tracing outlines and verifying shaped clusters")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.ttf"
            fix = repair_font(tmpl, tiles, transforms, out, family, gate,
                              self.units[script], log=log)
            ttf = out.read_bytes()
        stats = fix["stats"]
        report["cluster"] = {**fix["cluster"], "reverted": fix["reverted"]}
        secs = round(time.time() - t0)
        log(f"done: {stats['replaced']} replaced, "
            f"cluster acc {fix['cluster']['acc']:.3f}, {secs}s")
        prog(1.0, "Done")
        return {
            "ttf": ttf,
            "critic": report,
            "stats": {"replaced": stats["replaced"], "blank": stats["blank"],
                      "failed": len(stats["failed"]), "glyphs": n_glyphs,
                      "seconds": secs},
            "params": {"script": script, "template": template,
                       "family": family, "guidance": guidance,
                       "steps": steps, "seed": seed, "limit": limit,
                       "run": run.split("/")[-1]},
        }
