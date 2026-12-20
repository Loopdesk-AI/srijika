"""Tests that need the private weights (skipped without $SRIJIKA_WEIGHTS)."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not os.environ.get("SRIJIKA_WEIGHTS"),
                                reason="needs $SRIJIKA_WEIGHTS")


@pytest.fixture(scope="module")
def pipe():
    from srijika.pipeline import Pipeline
    return Pipeline.load(device="cpu")


@pytest.fixture(scope="module")
def refs(pipe):
    from srijika.refs import refs_from_font
    return refs_from_font(str(pipe.template_path("Mukta-Regular.ttf")))


def test_chunked_generation_matches_single_call(pipe, refs):
    _, content, _ = pipe.template_tiles("Mukta-Regular.ttf", limit=50)
    c = torch.stack(list(content.values()))
    run = pipe.routing["scripts"]["devanagari"]["gen"]
    whole = pipe.gpu_generate(run, c, refs, 4.5, 2, 7)
    parts = torch.cat([pipe.gpu_generate(run, c[:48], refs, 4.5, 2, 7),
                       pipe.gpu_generate(run, c[48:], refs, 4.5, 2, 7)])
    assert torch.equal(whole, parts)


def test_restyle_draft_builds_a_font(pipe, refs):
    from io import BytesIO

    from fontTools.ttLib import TTFont

    res = pipe.restyle(refs, script="devanagari", family="Test <x>",
                       steps=2, limit=4)
    font = TTFont(BytesIO(res["ttf"]))
    assert font["name"].getDebugName(1) == "Test x"
    assert res["stats"]["glyphs"] == 4
    assert 0.0 <= res["critic"]["content"]["acc"] <= 1.0
