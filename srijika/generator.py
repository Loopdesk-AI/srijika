"""Glyph generator: style refs + template content tiles -> restyled tiles."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .model import (ContentAdapter, StyleEncoder, build_unet, ddim_sample,
                    make_sample_scheduler)

BATCH = 48  # noise is reseeded per batch: chunking at multiples is exact


def _strip(sd: dict, prefix: str) -> dict:
    p = prefix + "."
    return {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}


class Generator:
    """A Srijika generator run (`gen/<run>/` in the weights repo).

    The Lipika backbone inside the style encoder is frozen and may be
    shared with other generators and the critic (`backbone=`).
    """

    def __init__(self, run_dir: str | Path, backbone: nn.Module,
                 device: str = "cuda", guidance: float = 4.5,
                 steps: int = 50):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        if cfg.get("format") != "srijika-gen/1":
            raise ValueError(f"{run_dir}: unsupported format {cfg.get('format')}")
        sd = load_file(str(run_dir / "model.safetensors"))
        self.dev = torch.device(device)
        self.name = run_dir.name
        self.style = StyleEncoder(backbone=backbone)
        self.style.proj.load_state_dict(_strip(sd, "style_proj"))
        self.style.null_token.data = sd["null_token"]
        self.style.to(self.dev).eval()
        self.cond_ch = int(cfg["cond_channels"])
        self.unet = build_unet(cond_channels=self.cond_ch)
        self.unet.load_state_dict(_strip(sd, "unet"))
        self.unet.to(self.dev).eval()
        self.adapter = None
        if cfg.get("has_adapter"):
            self.adapter = ContentAdapter()
            self.adapter.load_state_dict(_strip(sd, "adapter"))
            self.adapter.to(self.dev).eval()
        self.sched = make_sample_scheduler()
        self.guidance = guidance
        self.steps = steps
        self.step_trained = int(cfg.get("step", -1))
        self.skeleton_only = False
        self.raster_drop = False

    def with_params(self, guidance: float | None = None,
                    steps: int | None = None) -> "Generator":
        """Shallow copy sharing all weights, with other sampling params.
        Gets its own scheduler (set_timesteps mutates it), so copies are
        safe to use concurrently."""
        g = copy.copy(self)
        g.sched = copy.deepcopy(self.sched)
        if guidance is not None:
            g.guidance = guidance
        if steps is not None:
            g.steps = steps
        return g

    @torch.no_grad()
    def generate(self, content: torch.Tensor, refs: torch.Tensor,
                 seed: int = 7, bs: int = BATCH,
                 skeleton_only: bool = False,
                 raster_drop: bool = False) -> torch.Tensor:
        """content [N,C,128,128] in [-1,1]; refs [K,3,224,224] (shared by
        every glyph) or [N,K,3,224,224] in [0,1] -> [N,1,128,128] on CPU."""
        amp = torch.autocast("cuda", torch.bfloat16,
                             enabled=self.dev.type == "cuda")
        shared = None
        if refs.dim() == 4:
            # every glyph shares the refs: encode them once, not per glyph
            with amp:
                shared = self.style(refs.to(self.dev)[None])
        outs = []
        for i in range(0, content.shape[0], bs):
            c = content[i:i + bs].to(self.dev)
            if c.shape[1] < self.cond_ch:
                from .skeleton import append_skeleton
                c = append_skeleton(c)
            if (skeleton_only or self.skeleton_only) and self.cond_ch >= 2:
                c = c.clone()
                c[:, 0] = -1.0
            with amp:
                if shared is not None:
                    tok = shared.expand(c.shape[0], -1, -1)
                else:
                    tok = self.style(refs[i:i + bs].to(self.dev))
                null = self.style.null_tokens(*tok.shape[:2])
                feats = None
                c_in = c
                if self.adapter is not None:
                    feats = self.adapter(c[:, :1])
                    if raster_drop or self.raster_drop:
                        c_in = torch.full_like(c, -1.0)
                g = ddim_sample(
                    self.unet, self.sched, c_in, tok, null,
                    steps=self.steps, guidance=self.guidance,
                    generator=torch.Generator(self.dev).manual_seed(seed),
                    adapter_feats=feats)
            outs.append(g.float().cpu())
        return torch.cat(outs)
