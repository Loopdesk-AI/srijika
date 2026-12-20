"""End-to-end Srijika pipeline: style refs -> restyled, installable TTF.

    pipe = Pipeline.load(device="cuda")          # needs weights access
    refs = refs_from_font("BrandFont.ttf")
    res = pipe.restyle(refs, script="devanagari", family="Brand Deva")
    open("BrandDeva.ttf", "wb").write(res["ttf"])

Stages (per job):
  draw()   [GPU]
    1. rasterize the template's script closure into 128 px content tiles
    2. diffusion: style refs + content tile -> styled tile
    3. content gate + guidance-ladder retries
    4. harmonize stroke weight (best-of-N regen) and baselines
    5. critic report (style match, novelty, legibility)
  build()  [CPU]
    6. trace + assemble into the template, shaped-cluster verify,
       revert glyphs that break clusters

`restyle()` runs both. A host that meters GPU time (ZeroGPU) runs `draw()`
as one GPU task with a `deadline` -- optional refinement passes are skipped
rather than overrunning it -- and `build(..., gate_device="cpu")` outside
it. `draw()` returns plain tensors, arrays and dicts (picklable).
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


def _monotone(progress: Progress | None) -> Progress:
    last = [0.0]

    def prog(frac: float, msg: str) -> None:
        last[0] = max(last[0], frac)
        if progress is not None:
            progress(last[0], msg)
    return prog


class _Budget:
    """Time budget for draw(): extra passes (gate retries, weight regen)
    run only if they fit before the deadline at the measured throughput."""

    RESERVE_S = 8.0  # critic scoring + slack after the last extra pass

    def __init__(self, deadline: float | None):
        self.deadline = deadline
        self.glyphs, self.secs = 0, 0.0
        self.skipped = False

    def record(self, n: int, secs: float) -> None:
        self.glyphs += n
        self.secs += secs

    def allows(self, n: int) -> bool:
        if self.deadline is None:
            return True
        rate = self.secs / self.glyphs if self.glyphs else 0.0
        ok = (time.monotonic() + 1.2 * n * rate + self.RESERVE_S
              < self.deadline)
        self.skipped |= not ok
        return ok


class _ChunkedGen:
    """`make_gen(g)` product: generates in chunks (multiples of the
    reseeding batch, so results are identical to a single call) to report
    progress and measure throughput for the budget."""

    def __init__(self, gen: Generator, chunk: int,
                 tick: Callable[[int], None], budget: _Budget):
        self.gen, self.tick, self.budget = gen, tick, budget
        self.chunk = max(BATCH, chunk // BATCH * BATCH)

    def generate(self, content: torch.Tensor, refs: torch.Tensor,
                 seed: int = 7) -> torch.Tensor:
        outs = []
        for i in range(0, content.shape[0], self.chunk):
            c = content[i:i + self.chunk]
            t = time.monotonic()
            outs.append(self.gen.generate(c, refs, seed=seed))
            self.budget.record(c.shape[0], time.monotonic() - t)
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
        self._gates_on: dict[tuple[str, str], ContentGate] = {}
        self.critic = Critic(self.backbone, self.device)
        self.centroids = {s: load_centroids(self.weights / v["critic"])
                          for s, v in scripts.items()}
        self.units = {s: json.loads((self.weights / v["units"]).read_text())
                      ["units"] for s, v in scripts.items()}
        self._names: dict[str, tuple[str, list[str]]] = {}
        self.gen_chunk = BATCH

    @classmethod
    def load(cls, weights: str | Path | None = None,
             assets: str | Path | None = None, device: str | None = None,
             download_assets: bool = False) -> "Pipeline":
        return cls(artifacts.weights_dir(weights),
                   artifacts.assets_dir(assets, download=download_assets),
                   device)

    # ------------------------------------------------------------ helpers
    @property
    def scripts(self) -> list[str]:
        return list(self.routing["scripts"])

    def template_path(self, template: str) -> Path:
        if template not in self.routing["templates"]:
            raise ValueError(f"unknown template {template!r}")
        return self.weights / "templates" / template

    def template_for(self, script: str) -> str:
        if script not in self.routing["scripts"]:
            raise ValueError(f"unknown script {script!r}; "
                             f"supported: {self.scripts}")
        return self.routing["scripts"][script]["template"]

    def template_glyphs(self, template: str) -> tuple[str, list[str]]:
        """-> (script, names of the glyphs a restyle redraws). Cached."""
        if template not in self._names:
            font = TTFont(str(self.template_path(template)), lazy=True)
            script = template_script(font.getBestCmap())
            keep = script_glyphs(font, _ASM_SCRIPT.get(script, script))
            self._names[template] = (
                script, [n for n in replaceable_glyphs(font) if n in keep])
        return self._names[template]

    def glyph_count(self, template: str, limit: int = 0) -> int:
        """Upper bound on the glyphs a restyle draws (blank ones are
        skipped later)."""
        n = len(self.template_glyphs(template)[1])
        return min(n, limit) if limit else n

    def template_tiles(self, template: str, limit: int = 0
                       ) -> tuple[str, dict, dict]:
        """-> (script, content tensors, trace transforms) for a template."""
        script, names = self.template_glyphs(template)
        if limit:
            names = names[:limit]
        r = GlyphRasterizer(str(self.template_path(template)))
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

    def gate_on(self, content_run: str, device: str | None = None
                ) -> ContentGate:
        """The content gate, optionally a copy on another device (e.g. a
        CPU copy for build() in a process without a usable GPU)."""
        gate = self.gates[content_run]
        if device is None or torch.device(device) == gate.dev:
            return gate
        key = (content_run, str(torch.device(device)))
        if key not in self._gates_on:
            self._gates_on[key] = ContentGate(self.weights / content_run,
                                              device)
        return self._gates_on[key]

    def generate_tiles(self, run: str, content: torch.Tensor,
                       refs: torch.Tensor, guidance: float, steps: int,
                       seed: int) -> torch.Tensor:
        return self.gens[run].with_params(guidance, steps).generate(
            content, refs, seed=seed)

    # ------------------------------------------------------------ stages
    def draw(self, refs: torch.Tensor, script: str | None = None,
             template: str | None = None, guidance: float = 4.5,
             steps: int = 50, seed: int = 7, limit: int = 0,
             donor: str | None = None, progress: Progress | None = None,
             log=print, deadline: float | None = None) -> dict:
        """GPU stage: refs [K,3,224,224] -> styled tiles + critic report.

        Give `script` (uses its default template) or an explicit `template`.
        `limit` > 0 restyles only the first N glyphs (draft). `deadline`
        (time.monotonic()) bounds the optional refinement passes.
        """
        t0 = time.time()
        prog = _monotone(progress)
        if template is None:
            template = self.template_for(script)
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

        gate = self.gates[content_run].session()
        gen = self.gens[run]
        budget = _Budget(deadline)
        done = [0]
        # first pass dominates the cost; retries/regens are budgeted as ~40%
        expect = n_glyphs * 1.4

        def tick(n: int) -> None:
            done[0] += n
            prog(0.05 + 0.7 * min(done[0] / expect, 1.0),
                 f"Drawing glyphs ({min(done[0], n_glyphs)}/{n_glyphs})"
                 if done[0] <= n_glyphs else "Refining glyphs")

        def make_gen(g: float) -> _ChunkedGen:
            return _ChunkedGen(gen.with_params(g, steps), self.gen_chunk,
                               tick, budget)

        refs = refs.float().cpu()
        tiles, content_rep = gated_generate(
            make_gen, gate, content, anchors, refs, guidance, seed,
            can_gen=budget.allows)
        log(f"content gate: {content_rep['initial_wrong']} wrong initially, "
            f"{len(content_rep['dropped'])} kept as template")
        prog(0.75, "Harmonizing stroke weight and baselines")
        tiles, weight_rep = harmonize_weights(
            make_gen, gate, content, anchors, refs, tiles, guidance, seed,
            n_template=len(content_rep["dropped"]), can_gen=budget.allows)
        transforms, snap_rep = snap_transforms(tiles, anchors, transforms)
        if budget.skipped:
            log("time budget reached: skipped some refinement passes")

        prog(0.78, "Scoring style match")
        report = self.critic.score(tiles, refs, anchors, donor=donor,
                                   centroids=self.centroids.get(script))
        report["content"] = {
            "acc": content_rep["final"]["content_acc"],
            "initial_wrong": content_rep["initial_wrong"],
            "retries": content_rep["retries"],
            "dropped": content_rep["dropped"],
        }
        report["harmonize"] = {"weight": weight_rep, "baseline": snap_rep}
        report["donor_precheck"] = precheck
        report["budget_skipped"] = budget.skipped
        return {
            "tiles": tiles, "transforms": transforms, "critic": report,
            "script": script, "template": template, "glyphs": n_glyphs,
            "seconds": time.time() - t0,
            "params": {"script": script, "template": template,
                       "guidance": guidance, "steps": steps, "seed": seed,
                       "limit": limit, "run": run.split("/")[-1]},
        }

    def build(self, drawn: dict, family: str = "Srijika",
              progress: Progress | None = None, log=print,
              gate_device: str | None = None) -> dict:
        """CPU stage: draw() output -> {"ttf", "critic", "stats", "params"}.
        `gate_device` runs the cluster check's content gate elsewhere."""
        t0 = time.time()
        prog = _monotone(progress)
        family = safe_family(family)
        script = drawn["script"]
        content_run = self.routing["scripts"][script]["content"]
        gate = self.gate_on(content_run, gate_device).session()
        prog(0.8, "Tracing outlines and verifying shaped clusters")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.ttf"
            fix = repair_font(self.template_path(drawn["template"]),
                              drawn["tiles"], drawn["transforms"], out,
                              family, gate, self.units[script], log=log)
            ttf = out.read_bytes()
        stats = fix["stats"]
        report = dict(drawn["critic"])
        report["cluster"] = {**fix["cluster"], "reverted": fix["reverted"]}
        secs = round(drawn["seconds"] + time.time() - t0)
        log(f"done: {stats['replaced']} replaced, "
            f"cluster acc {fix['cluster']['acc']:.3f}, {secs}s")
        prog(1.0, "Done")
        return {
            "ttf": ttf,
            "critic": report,
            "stats": {"replaced": stats["replaced"], "blank": stats["blank"],
                      "failed": len(stats["failed"]),
                      "glyphs": drawn["glyphs"], "seconds": secs},
            "params": {**drawn["params"], "family": family},
        }

    def restyle(self, refs: torch.Tensor, script: str | None = None,
                template: str | None = None, family: str = "Srijika",
                guidance: float = 4.5, steps: int = 50, seed: int = 7,
                limit: int = 0, donor: str | None = None,
                progress: Progress | None = None, log=print) -> dict:
        """refs [K,3,224,224] -> {"ttf": bytes, "critic", "stats", "params"}.

        Give `script` (uses its default template) or an explicit `template`.
        `limit` > 0 restyles only the first N glyphs (draft).
        """
        drawn = self.draw(refs, script=script, template=template,
                          guidance=guidance, steps=steps, seed=seed,
                          limit=limit, donor=donor, progress=progress,
                          log=log)
        return self.build(drawn, family, progress=progress, log=log)
