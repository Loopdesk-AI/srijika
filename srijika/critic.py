"""Lipika critic: match / novelty / legibility report for a generated font.

Uses the Lipika recognizer backbone as a style judge:
  match       do generated glyphs carry the reference style?
  novelty     is the result a near-copy of a known corpus font?
  legibility  are tiles structurally sane (ink coverage, template SSIM)?
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tensors import to_ref_tensor

MATCH_MIN = 0.60          # gen centroid vs ref centroid cosine
NOVELTY_MAX = 0.995       # nearest corpus font cosine (unless it's the donor)
INK_RANGE = (0.01, 0.55)  # fraction of lit pixels per 128 px tile
STRUCT_MIN = 0.15         # per-tile SSIM vs template content floor

# (gen tiles u8 [N,128,128], refs [K,3,224,224]) -> (gen_e [N,D], ref_e [K,D])
CriticEmbedFn = Callable[[np.ndarray, torch.Tensor],
                         tuple[torch.Tensor, torch.Tensor]]


def load_centroids(path: str | Path) -> tuple[list[str], torch.Tensor]:
    z = np.load(path, allow_pickle=False)
    return ([str(n) for n in z["names"]],
            F.normalize(torch.from_numpy(z["centroids"]).float(), dim=-1))


class Critic:
    def __init__(self, backbone: nn.Module, device: str = "cpu"):
        self.dev = torch.device(device)
        self.backbone = backbone

    @torch.no_grad()
    def embed(self, tiles: np.ndarray, refs: torch.Tensor, bs: int = 64
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """u8 white-on-black tiles + ref tensors -> unit embeddings (CPU)."""
        self.backbone.eval()
        out = []
        for i in range(0, len(tiles), bs):
            batch = torch.stack([to_ref_tensor(t) for t in tiles[i:i + bs]])
            out.append(F.normalize(
                self.backbone(batch.to(self.dev)).float(), dim=-1).cpu())
        gen_e = torch.cat(out)
        ref_e = F.normalize(
            self.backbone(refs.to(self.dev)).float(), dim=-1).cpu()
        return gen_e, ref_e

    def score(self, gen_tiles: dict[str, np.ndarray], refs: torch.Tensor,
              content_tiles: dict[str, np.ndarray] | None = None,
              donor: str | None = None, max_embed: int = 96,
              centroids: tuple[list[str], torch.Tensor] | None = None,
              embed_fn: CriticEmbedFn | None = None) -> dict:
        """Full report over generated uint8 white-on-black tiles."""
        names = sorted(gen_tiles)
        if not names:  # every tile reverted to template
            return {"match_cos": 0.0, "style_consistency": 0.0,
                    "n_scored": 0, "legible_frac": 0.0, "blank_tiles": 0,
                    "struct_broken": 0, "ink_mean": 0.0,
                    "match_ok": False, "pass": False}
        sample = names[:: max(1, len(names) // max_embed)][:max_embed]
        gen_e, ref_e = (embed_fn or self.embed)(
            np.stack([gen_tiles[n] for n in sample]), refs)
        gcen = F.normalize(gen_e.mean(0, keepdim=True), dim=-1)
        rcen = F.normalize(ref_e.mean(0, keepdim=True), dim=-1)
        match = float((gcen @ rcen.T).item())
        spread = float((gen_e @ gcen.T).mean().item())

        report: dict = {
            "match_cos": round(match, 4),
            "style_consistency": round(spread, 4),
            "n_scored": len(sample),
        }

        if centroids is not None:
            cnames, cent = centroids
            sims = (cent @ gcen.T).squeeze(1)
            top = torch.topk(sims, k=min(5, len(cnames)))
            report["nearest_fonts"] = [
                {"family": cnames[i], "cos": round(float(s), 4)}
                for s, i in zip(top.values, top.indices)
            ]
            nn_name = report["nearest_fonts"][0]["family"]
            nn_sim = report["nearest_fonts"][0]["cos"]
            norm = lambda s: "".join(c for c in s.lower() if c.isalpha())  # noqa: E731
            is_donor = donor is not None and (
                norm(donor).startswith(norm(nn_name))
                or norm(nn_name) in norm(donor))
            report["novelty_ok"] = bool(nn_sim <= NOVELTY_MAX or is_donor)

        ink, struct_bad, blank = [], 0, 0
        for n in names:
            t = gen_tiles[n]
            frac = float((t > 64).mean())
            ink.append(frac)
            if frac < 1e-4:
                blank += 1
            if content_tiles and n in content_tiles:
                if ssim_u8(t, content_tiles[n]) < STRUCT_MIN:
                    struct_bad += 1
        ink_arr = np.array(ink)
        ok = ((ink_arr >= INK_RANGE[0]) & (ink_arr <= INK_RANGE[1])).mean()
        report["legible_frac"] = round(float(ok), 4)
        report["blank_tiles"] = blank
        report["struct_broken"] = struct_bad
        report["ink_mean"] = round(float(ink_arr.mean()), 4)

        report["match_ok"] = bool(match >= MATCH_MIN)
        report["pass"] = bool(
            report["match_ok"]
            and report.get("novelty_ok", True)
            and report["legible_frac"] >= 0.90
            and blank <= max(1, int(0.02 * len(names)))
        )
        return report


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(size).float() - size // 2
    g = torch.exp(-x**2 / (2 * sigma**2))
    return (g[:, None] * g[None, :]) / g.sum() ** 2


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a,b [N,1,H,W] in [0,1] -> per-image SSIM [N]."""
    k = _gaussian_kernel().to(a.device)[None, None]
    c1, c2 = 0.01**2, 0.03**2
    mu_a = F.conv2d(a, k, padding=5)
    mu_b = F.conv2d(b, k, padding=5)
    var_a = F.conv2d(a * a, k, padding=5) - mu_a**2
    var_b = F.conv2d(b * b, k, padding=5) - mu_b**2
    cov = F.conv2d(a * b, k, padding=5) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return m.mean(dim=(1, 2, 3))


def ssim_u8(a: np.ndarray, b: np.ndarray) -> float:
    ta = torch.from_numpy(a.astype(np.float32) / 255.0)[None, None]
    tb = torch.from_numpy(b.astype(np.float32) / 255.0)[None, None]
    return float(ssim(ta, tb).item())
