"""Text -> donor font retrieval with Lipika-FontCLIP (CPU is fine)."""

from __future__ import annotations

import contextlib
from pathlib import Path

from . import artifacts


class DonorSearch:
    """Ranks corpus fonts for a text description.

    `assets` is the donor corpus root (results get a `path` only when the
    face is available there).
    """

    def __init__(self, assets: Path | None = None, device: str = "cpu",
                 fontclip: Path | None = None):
        from fontrecog.fontclip.search import FontClipSearcher

        fc = fontclip or artifacts.fontclip_dir()
        with _peft_device(device):
            self._s = FontClipSearcher(fc / "index.npz",
                                       ckpt=str(fc / "adapter"), device=device)
        _tensor_text_features(self._s.model)
        self.assets = assets

    def search(self, query: str, k: int = 8, script: str | None = None,
               include_legacy: bool = False) -> dict:
        stats = self._s.search_with_stats(
            query, k=k, script=script or None, include_legacy=include_legacy)
        for r in stats["results"]:
            m = self._s.meta[r["family"]]
            r["file"] = m["files"].get(r["matched_face"]) or m["files"]["rep"]
            r["legacy"] = bool(m.get("legacy"))
            r["attrs_top"] = sorted(m.get("attrs", {}).items(),
                                    key=lambda kv: -kv[1])[:5]
            p = self.path(r["file"])
            r["available"] = p is not None
        return stats

    def path(self, file: str) -> Path | None:
        """Corpus-relative donor file -> local path (None if unavailable)."""
        if self.assets is None or not file.startswith("data/fonts/") \
                or ".." in Path(file).parts:
            return None
        p = self.assets / file
        return p if p.is_file() else None


@contextlib.contextmanager
def _peft_device(device: str):
    """PEFT loads adapter weights onto `infer_device()`, which is CUDA
    whenever CUDA looks available (including ZeroGPU's emulated device at
    startup). Keep them on the searcher's device instead."""
    import peft.peft_model
    import peft.utils.save_and_load

    mods = [m for m in (peft.peft_model, peft.utils.save_and_load)
            if hasattr(m, "infer_device")]
    saved = [m.infer_device for m in mods]
    for m in mods:
        m.infer_device = lambda: device
    try:
        yield
    finally:
        for m, f in zip(mods, saved):
            m.infer_device = f


def _tensor_text_features(model) -> None:
    """transformers 5 returns a ModelOutput from get_text_features (the
    projected embedding is its pooler_output); lipika 2.5 expects a tensor."""
    import torch

    orig = model.get_text_features

    def get_text_features(*args, **kwargs):
        out = orig(*args, **kwargs)
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    model.get_text_features = get_text_features
