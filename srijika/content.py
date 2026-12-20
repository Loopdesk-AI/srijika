"""Content identity gate for generated glyph tiles.

The style critic cannot see *character substitution* errors (a stylish,
legible ९ sitting in the ा slot). The content gate catches them:

  ContentNet   - small CNN that embeds a 128 px tile into a style-invariant
                 content space (trained to classify units across fonts).
  ContentGate  - retrieval check: each generated tile must embed nearest
                 its own template glyph among all template glyphs of the
                 closure. Label-free, so it also covers unencoded conjunct
                 ligatures. Plus a geometric ink-bbox check.

Generation retries failures down a guidance ladder; glyphs that never pass
keep the template outline (the right character beats a stylish wrong one).
After assembly, every shaped cluster is verified again and the glyphs it
blames are reverted until the font reads correctly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from .tensors import to_u8

EMB_DIM = 256
GATE_MARGIN = 0.0    # top-1 must be self (strict)
GEOM_MIN_IOU = 0.30  # ink-bbox IoU vs template (marks that shrink/drift fail)
EQ_TAU = 0.96        # anchors this similar are the same content class

EmbedFn = Callable[[np.ndarray], torch.Tensor]  # u8 [N,128,128] -> [N,D]


class _Block(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.gelu(x + h)


class ContentNet(nn.Module):
    """[B,1,128,128] in [-1,1] -> normalized [B,EMB_DIM] (+ cosine logits)."""

    def __init__(self, n_classes: int):
        super().__init__()
        chs = (48, 96, 192, 384)
        layers: list[nn.Module] = []
        prev = 1
        for ch in chs:
            layers += [nn.Conv2d(prev, ch, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(ch), nn.GELU(), _Block(ch)]
            prev = ch
        self.body = nn.Sequential(*layers)
        self.emb = nn.Linear(chs[-1], EMB_DIM)
        self.head = nn.Parameter(torch.randn(n_classes, EMB_DIM) * 0.02)
        self.scale = 30.0

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x).mean(dim=(2, 3))
        return F.normalize(self.emb(h), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.embed(x)
        logits = self.scale * (e @ F.normalize(self.head, dim=-1).T)
        return logits, e


class ContentGate:
    """A content gate run (`content/<run>/` in the weights repo)."""

    def __init__(self, run_dir: str | Path, device: str = "cpu"):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        if cfg.get("format") != "srijika-content/1":
            raise ValueError(f"{run_dir}: unsupported format {cfg.get('format')}")
        self.name = run_dir.name
        self.vocab: dict[str, int] = json.loads(
            (run_dir / "vocab.json").read_text())
        self.net = ContentNet(len(self.vocab))
        self.net.load_state_dict(load_file(str(run_dir / "model.safetensors")))
        self.dev = torch.device(device)
        self.net.to(self.dev).eval()

    @torch.no_grad()
    def embed_u8(self, tiles: np.ndarray, bs: int = 256) -> torch.Tensor:
        """uint8 [N,128,128] white-on-black -> [N,EMB_DIM] on CPU."""
        out = []
        for i in range(0, len(tiles), bs):
            x = torch.from_numpy(
                tiles[i:i + bs].astype(np.float32) / 127.5 - 1.0)[:, None]
            out.append(self.net.embed(x.to(self.dev)).float().cpu())
        if not out:
            return torch.zeros(0, EMB_DIM)
        return torch.cat(out)

    def session(self, embed_fn: EmbedFn | None = None) -> "GateSession":
        return GateSession(embed_fn or self.embed_u8)


def _key(t: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(t).tobytes(),
                           digest_size=16).digest()


class GateSession:
    """Per-job gate: memoizes tile embeddings by content hash, so repeated
    checks (retry ladders, harmonize candidates, repair rounds) only embed
    the tiles that actually changed."""

    def __init__(self, embed_fn: EmbedFn):
        self.embed_fn = embed_fn
        self._cache: dict[bytes, torch.Tensor] = {}

    def embed(self, tiles: list[np.ndarray]) -> torch.Tensor:
        keys = [_key(t) for t in tiles]
        miss: dict[bytes, np.ndarray] = {}
        for k, t in zip(keys, tiles):
            if k not in self._cache and k not in miss:
                miss[k] = t
        if miss:
            e = self.embed_fn(np.stack(list(miss.values())))
            for k, v in zip(miss, e):
                self._cache[k] = v
        if not keys:
            return torch.zeros(0, EMB_DIM)
        return torch.stack([self._cache[k] for k in keys])

    @torch.no_grad()
    def check(self, gen_tiles: dict[str, np.ndarray],
              anchor_tiles: dict[str, np.ndarray],
              eq_tau: float = EQ_TAU) -> dict:
        """-> {content_acc, wrong: [{glyph, why, ...}]}

        A tile passes identity if its nearest anchor is in its own anchor's
        equivalence class (anchors within eq_tau cosine are variants of the
        same content: matra length variants, stylistic alternates...).
        """
        names = [n for n in gen_tiles if n in anchor_tiles]
        g = self.embed([gen_tiles[n] for n in names])
        a = self.embed([anchor_tiles[n] for n in names])
        eq = (a @ a.T) >= eq_tau
        sims = g @ a.T
        self_sim = sims.diag()
        top_sim, top_idx = sims.max(dim=1)
        idx = torch.arange(len(names))
        id_ok = (eq[idx, top_idx] |
                 (self_sim >= top_sim - GATE_MARGIN)).numpy()
        wrong = []
        n_geom = 0
        for i, n in enumerate(names):
            if not id_ok[i]:
                wrong.append({
                    "glyph": n, "why": "identity",
                    "nearest": names[int(top_idx[i])],
                    "sim_self": round(float(self_sim[i]), 4),
                    "sim_top": round(float(top_sim[i]), 4)})
            else:
                iou = _bbox_iou(gen_tiles[n], anchor_tiles[n])
                if iou < GEOM_MIN_IOU:
                    n_geom += 1
                    wrong.append({"glyph": n, "why": "geometry",
                                  "bbox_iou": round(iou, 3)})
        acc = 1.0 - len(wrong) / max(len(names), 1)
        return {"content_acc": round(acc, 4), "n_checked": len(names),
                "n_identity": len(wrong) - n_geom, "n_geometry": n_geom,
                "wrong": wrong}


def _bbox_iou(a: np.ndarray, b: np.ndarray, thresh: int = 64) -> float:
    """IoU of ink bounding boxes; tiles share the template's normalization
    transform, so a correct restyle keeps roughly the same extent."""
    boxes = []
    for t in (a, b):
        ys, xs = np.nonzero(t > thresh)
        if len(ys) == 0:
            return 0.0
        boxes.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = boxes
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union else 0.0


def gated_generate(make_gen, gate: GateSession,
                   content: dict[str, torch.Tensor],
                   anchors: dict[str, np.ndarray],
                   refs: torch.Tensor, guidance: float, seed: int,
                   ladder: tuple[float, ...] | None = None,
                   can_gen: Callable[[int], bool] | None = None
                   ) -> tuple[dict, dict]:
    """Generate all tiles, then content-gate and retry failures down a
    guidance ladder (style pressure down, content fidelity up). Tiles that
    never pass are dropped, so the template outline stays.

    make_gen(g) -> object with .generate(content, refs, seed) at guidance g.
    refs is [K,3,224,224], shared by every glyph.
    can_gen(n) -> False skips the remaining retries (time budget).
    """
    if ladder is None:
        ladder = (round(guidance * 0.6, 2), 2.0, 1.2)
    names = sorted(content)
    c = torch.stack([content[n] for n in names])
    g = make_gen(guidance).generate(c, refs, seed=seed)
    tiles = {n: to_u8(g[i]) for i, n in enumerate(names)}

    rep = gate.check(tiles, anchors)
    report = {"initial_wrong": len(rep["wrong"]), "retries": []}
    for attempt, gg in enumerate(ladder):
        bad = [w["glyph"] for w in rep["wrong"]]
        if not bad:
            break
        if can_gen is not None and not can_gen(len(bad)):
            report["skipped_retries"] = len(ladder) - attempt
            break
        c2 = torch.stack([content[n] for n in bad])
        g2 = make_gen(gg).generate(c2, refs, seed=seed + 1000 * (attempt + 1))
        for j, n in enumerate(bad):
            tiles[n] = to_u8(g2[j])
        # re-gate against the FULL anchor set (subset checks are too easy)
        rep = gate.check(tiles, anchors)
        still = {w["glyph"] for w in rep["wrong"]}
        report["retries"].append(
            {"guidance": gg, "tried": len(bad),
             "fixed": len([n for n in bad if n not in still])})
    dropped = [w["glyph"] for w in rep["wrong"]]
    for n in dropped:
        del tiles[n]
    report["dropped"] = dropped
    report["final"] = {k: v for k, v in rep.items() if k != "wrong"}
    report["final_wrong"] = rep["wrong"]
    return tiles, report


def verify_font(ttf: str | Path, template: str | Path, gate: GateSession,
                units: list[str], eq_tau: float = EQ_TAU) -> dict:
    """Shaped-cluster check of an assembled font: HarfBuzz-render every
    unit in both the built font and its template, embed, and require each
    built cluster to land nearest its own template cluster. Catches broken
    mark attachment and wrong shapes that survive tile-level gating."""
    from .raster import GlyphRasterizer

    rt = GlyphRasterizer(str(template))
    rb = GlyphRasterizer(str(ttf))
    keep, at, bt = [], [], []
    for u in units:
        a = rt.cluster_image(u)
        b = rb.cluster_image(u)
        if a is None or b is None:
            continue
        aa, ba = np.asarray(a), np.asarray(b)
        if aa.max() <= 16 or ba.max() <= 16:
            continue
        keep.append(u)
        at.append(aa)
        bt.append(ba)
    if not keep:
        return {"cluster_acc": 0.0, "n_clusters": 0, "wrong": []}
    A = gate.embed(at)
    B = gate.embed(bt)
    eq = (A @ A.T) >= eq_tau
    sims = B @ A.T
    top_sim, top_idx = sims.max(dim=1)
    idx = torch.arange(len(keep))
    ok = eq[idx, top_idx].numpy()
    wrong = [{"unit": keep[i], "nearest": keep[int(top_idx[i])],
              "sim_self": round(float(sims[i, i]), 4),
              "sim_top": round(float(top_sim[i]), 4)}
             for i in np.nonzero(~ok)[0]]
    return {"cluster_acc": round(float(ok.mean()), 4),
            "n_clusters": len(keep), "wrong": wrong}


def repair_font(template: str | Path, tiles: dict[str, np.ndarray],
                transforms: dict, out_path: str | Path, family: str,
                gate: GateSession, units: list[str],
                max_rounds: int = 4, log=print) -> dict:
    """Assemble, verify shaped clusters, and greedily repair.

    Clusters that read as the wrong character after assembly (broken mark
    attachment, drifted matras) get their most-implicated generated glyphs
    reverted to the template outline, then re-verify. Marks are shared by
    many clusters, so a few reverts fix whole families of failures.
    Converges because reverted clusters become template-identical.
    """
    from .assemble import assemble
    from .shaping import get_shaper

    shaper = get_shaper(str(template))
    comp: dict[str, list[str]] = {}
    total = Counter()
    for u in units:
        names = [n for n in shaper.glyph_names(u) if n in tiles]
        comp[u] = names
        total.update(set(names))

    tiles = dict(tiles)
    reverted: list[str] = []
    stats = rep = None
    for rnd in range(max_rounds):
        stats = assemble(template, tiles, transforms, out_path, family)
        rep = verify_font(out_path, template, gate, units)
        wrong = [w["unit"] for w in rep["wrong"]]
        if not wrong or rnd == max_rounds - 1:
            break
        blame = Counter()
        for u in wrong:
            blame.update(set(comp.get(u, [])))
        if not blame:
            break
        # revert glyphs failing in >=2 clusters or >=50% of their uses;
        # the penultimate round reverts everything still implicated
        cut = [n for n, c in blame.items()
               if c >= 2 or c / max(total[n], 1) >= 0.5]
        if not cut or rnd == max_rounds - 2:
            cut = list(blame)
        for n in cut:
            tiles.pop(n, None)
        reverted += cut
        log(f"repair round {rnd}: cluster_acc {rep['cluster_acc']:.3f}, "
            f"{len(wrong)} wrong, reverting {len(cut)} glyphs")
    return {"stats": stats, "cluster": {"acc": rep["cluster_acc"],
            "n": rep["n_clusters"], "wrong": len(rep["wrong"])},
            "reverted": sorted(set(reverted))}
