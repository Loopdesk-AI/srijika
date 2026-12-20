import numpy as np
import pytest
import torch

from srijika.content import GateSession
from srijika.pipeline import safe_family
from srijika.search import DonorSearch
from srijika.specimen import check_axes


def test_safe_family_strips_name_table_hazards():
    assert safe_family("Brand <script> Deva™") == "Brand script Deva"
    assert safe_family("  a   b  ") == "a b"
    assert safe_family("देवनागरी") == "Srijika"
    assert len(safe_family("x" * 200)) == 48


def test_gate_session_embeds_each_distinct_tile_once():
    calls = []

    def embed(tiles):
        calls.append(len(tiles))
        return torch.from_numpy(tiles.reshape(len(tiles), -1)[:, :4]).float()

    s = GateSession(embed)
    a, b = np.full((128, 128), 1, np.uint8), np.full((128, 128), 2, np.uint8)
    e1 = s.embed([a, b, a])
    e2 = s.embed([b, a])
    assert calls == [2]
    assert torch.equal(e1[0], e2[1]) and torch.equal(e1[1], e2[0])


@pytest.mark.parametrize("kw", [{"weight": 81}, {"counter": 0.5},
                                {"emfill": float("nan")}])
def test_check_axes_rejects_out_of_range(kw):
    with pytest.raises(ValueError):
        check_axes(**kw)


def test_check_axes_default_is_noop():
    assert check_axes() is False
    assert check_axes(weight=10) is True


def test_donor_path_rejects_traversal(tmp_path):
    font = tmp_path / "data/fonts/x/A.ttf"
    font.parent.mkdir(parents=True)
    font.write_bytes(b"")
    ds = DonorSearch.__new__(DonorSearch)
    ds.assets = tmp_path
    assert ds.path("data/fonts/x/A.ttf") == font
    assert ds.path("data/fonts/../../etc/passwd") is None
    assert ds.path("/etc/passwd") is None
    assert ds.path("data/fonts/x/missing.ttf") is None
