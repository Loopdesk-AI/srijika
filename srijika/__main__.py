"""Command line: restyle a template from a donor font, logo, or description.

    python -m srijika --donor-font Brand.ttf --script devanagari --out out.ttf
    python -m srijika --logo logo.png --script tamil --out out.ttf
    python -m srijika --text "heavy rounded poster" --script bengali --out out.ttf

Needs access to the private weights (local dir via --weights or
$SRIJIKA_WEIGHTS, or a Hub token with access).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="srijika", description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--donor-font")
    src.add_argument("--logo")
    src.add_argument("--text")
    ap.add_argument("--script", default="devanagari")
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="")
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0,
                    help="restyle only the first N glyphs (draft)")
    ap.add_argument("--weights")
    ap.add_argument("--assets")
    ap.add_argument("--device")
    ap.add_argument("--report", help="write the critic report JSON here")
    a = ap.parse_args(argv)

    from .pipeline import Pipeline
    from .refs import refs_from_font, refs_from_logo

    pipe = Pipeline.load(a.weights, a.assets, a.device,
                         download_assets=bool(a.text))
    donor = None
    if a.text:
        from .search import DonorSearch
        ds = DonorSearch(pipe.assets)
        hits = ds.search(a.text, k=5, script=a.script)
        top = next((r for r in hits["results"] if r["available"]), None)
        if top is None:
            raise SystemExit("no donor font matched the description")
        print(f"donor: {top['family']} ({top['score']:.3f})")
        refs = refs_from_font(str(ds.path(top["file"])))
        donor = Path(top["file"]).stem
        family = a.family or f"Srijika {top['family']}"
    elif a.donor_font:
        refs = refs_from_font(a.donor_font)
        donor = Path(a.donor_font).stem
        family = a.family or "Srijika"
    else:
        refs = refs_from_logo(a.logo)
        family = a.family or "Srijika"

    res = pipe.restyle(refs, script=a.script, family=family,
                       guidance=a.guidance, steps=a.steps, seed=a.seed,
                       limit=a.limit, donor=donor,
                       progress=lambda f, m: print(f"[{f:4.0%}] {m}"))
    Path(a.out).write_bytes(res["ttf"])
    print(f"wrote {a.out}: {json.dumps(res['stats'])}")
    if a.report:
        Path(a.report).write_text(json.dumps(
            {k: res[k] for k in ("critic", "stats", "params")}, indent=2,
            ensure_ascii=False))


if __name__ == "__main__":
    main()
