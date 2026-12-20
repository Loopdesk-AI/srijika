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
    whole = pipe.generate_tiles(run, c, refs, 4.5, 2, 7)
    parts = torch.cat([pipe.generate_tiles(run, c[:48], refs, 4.5, 2, 7),
                       pipe.generate_tiles(run, c[48:], refs, 4.5, 2, 7)])
    assert torch.equal(whole, parts)


def test_draft_draw_then_build_makes_a_font(pipe, refs):
    import pickle
    from io import BytesIO

    from fontTools.ttLib import TTFont

    # the Space draws in a GPU worker and builds in the parent process
    drawn = pickle.loads(pickle.dumps(pipe.draw(
        refs, script="devanagari", steps=2, limit=4)))
    res = pipe.build(drawn, family="Test <x>", gate_device="cpu")
    font = TTFont(BytesIO(res["ttf"]))
    assert font["name"].getDebugName(1) == "Test x"
    assert res["stats"]["glyphs"] == 4
    assert 0.0 <= res["critic"]["content"]["acc"] <= 1.0
