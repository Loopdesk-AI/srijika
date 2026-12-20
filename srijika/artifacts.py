"""Locate Srijika artifacts: local directory, Space volume mount, or Hub.

Weights and the donor corpus live in private repos; nothing here works
without access to them. The public dependencies (Lipika backbone, FontCLIP
adapter + index) are fetched from the Hub at pinned revisions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

WEIGHTS_REPO = "loopdesk-ai/srijika-weights"
ASSETS_REPO = "loopdesk-ai/srijika-assets"
FONTCLIP_REPO = "loopdesk-ai/lipika-fontclip"
FONTCLIP_REVISION = "0e321b9beb2384d88869b92331e16507d605dded"

# Space volume mounts (read-only)
WEIGHTS_MOUNT = "/weights"
ASSETS_MOUNT = "/assets"


def _local(path: str | Path | None, env: str, mount: str) -> Path | None:
    for cand in (path, os.environ.get(env), mount):
        if cand and Path(cand).is_dir():
            return Path(cand)
    return None


def weights_dir(path: str | Path | None = None) -> Path:
    """`path` > $SRIJIKA_WEIGHTS > /weights > snapshot of the private repo."""
    found = _local(path, "SRIJIKA_WEIGHTS", WEIGHTS_MOUNT)
    if found is not None:
        if not (found / "routing.json").exists():
            raise FileNotFoundError(f"{found} has no routing.json")
        return found
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(WEIGHTS_REPO))


def assets_dir(path: str | Path | None = None,
               download: bool = True) -> Path | None:
    """`path` > $SRIJIKA_ASSETS > /assets > snapshot of the private dataset."""
    found = _local(path, "SRIJIKA_ASSETS", ASSETS_MOUNT)
    if found is not None or not download:
        return found
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(ASSETS_REPO, repo_type="dataset"))


def routing(weights: Path) -> dict:
    r = json.loads((weights / "routing.json").read_text())
    if r.get("format") != 1:
        raise ValueError(f"unsupported routing format {r.get('format')}")
    return r


def backbone_file(r: dict) -> Path:
    """Lipika backbone pinned to the revision the generators trained with."""
    from huggingface_hub import hf_hub_download
    b = r["backbone"]
    return Path(hf_hub_download(b["repo"], b["file"], revision=b["revision"]))


def fontclip_dir(revision: str = FONTCLIP_REVISION) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        FONTCLIP_REPO, revision=revision,
        allow_patterns=["index.npz", "adapter/*"]))
