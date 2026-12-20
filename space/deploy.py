"""Deploy the Space: vendored `srijika/` package + app, ZeroGPU, volumes.

    uvx --from "huggingface_hub>=2.8" python space/deploy.py anilpai/srijika

The private weights/assets repos are mounted read-only and pinned to
their current commits; the Space gets no token. Creates the Space as
private if it does not exist (make it public from the Hub settings).
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, Volume

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = "loopdesk-ai/srijika-weights"
ASSETS = "loopdesk-ai/srijika-assets"
SPACE_FILES = ("app.py", "README.md", "requirements.txt", "packages.txt")


def stage(dst: Path) -> None:
    for f in SPACE_FILES:
        shutil.copy2(ROOT / "space" / f, dst / f)
    shutil.copy2(ROOT / "LICENSE", dst / "LICENSE")
    shutil.copytree(ROOT / "srijika", dst / "srijika",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("space", help="e.g. anilpai/srijika")
    ap.add_argument("--uploaders",
                    help="comma-separated HF usernames allowed to upload")
    a = ap.parse_args()
    api = HfApi()

    api.create_repo(a.space, repo_type="space", space_sdk="gradio",
                    private=True, exist_ok=True)
    api.request_space_hardware(a.space, "zero-a10g")
    w_rev = api.model_info(WEIGHTS).sha
    d_rev = api.dataset_info(ASSETS).sha
    api.set_space_volumes(a.space, [
        Volume(type="model", source=WEIGHTS, revision=w_rev,
               mount_path="/weights", read_only=True),
        Volume(type="dataset", source=ASSETS, revision=d_rev,
               mount_path="/assets", read_only=True),
    ])
    print(f"volumes: {WEIGHTS}@{w_rev[:8]} -> /weights, "
          f"{ASSETS}@{d_rev[:8]} -> /assets")
    if a.uploaders:
        api.add_space_secret(a.space, "SRIJIKA_UPLOADERS", a.uploaders)

    with tempfile.TemporaryDirectory() as td:
        stage(Path(td))
        api.upload_folder(
            repo_id=a.space, repo_type="space", folder_path=td,
            commit_message="Deploy Srijika Space",
            delete_patterns=["*.py", "*.txt", "srijika/**"])
    print(f"deployed https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
