import awkward as ak
import numpy as np
import pytest

from disapptrks.met_object_scale import (
    VARIATIONS,
    overlaps_type1_jets,
    parse_variation,
    shifted_met,
)


def test_variation_names_cover_three_objects_up_and_down():
    assert set(VARIATIONS) == {
        "MET_ElectronESUp", "MET_ElectronESDown",
        "MET_PhotonESUp", "MET_PhotonESDown",
        "MET_TauESUp", "MET_TauESDown",
    }


@pytest.mark.parametrize(
    "variation, expected",
    [("MET_PhotonESUp", ("Photon", "Up")), ("MET_TauESDown", ("Tau", "Down")),
     ("nominal", None), ("AK4PFPuppi_JES_TotalUp", None), ("unclust_EnUp", None)],
)
def test_parse_variation(variation, expected):
    assert parse_variation(variation) == expected


def test_factor_one_leaves_met_unchanged():
    met_pt, met_phi = np.array([150.0, 200.0]), np.array([0.3, -2.0])
    obj_pt = ak.Array([[40.0, 20.0], []])
    obj_phi = ak.Array([[1.0, -1.0], []])
    pt, phi = shifted_met(met_pt, met_phi, obj_pt, obj_phi, ak.ones_like(obj_pt))
    np.testing.assert_allclose(ak.to_numpy(pt), met_pt)
    np.testing.assert_allclose(ak.to_numpy(phi), met_phi)


def test_scaling_up_an_object_opposite_to_met_raises_met():
    # MET along +x, electron along -x (recoiling): +10% electron pT -> MET grows by 0.1 * pT
    pt, phi = shifted_met(
        np.array([100.0]), np.array([0.0]), ak.Array([[50.0]]), ak.Array([[np.pi]]), ak.Array([[1.1]])
    )
    np.testing.assert_allclose(ak.to_numpy(pt), [105.0])
    np.testing.assert_allclose(ak.to_numpy(phi), [0.0], atol=1e-12)


def _coll(**fields):
    return ak.zip({k: ak.Array(v) for k, v in fields.items()})


def test_overlap_with_type1_jets():
    objects = _coll(pt=[[30.0, 30.0]], eta=[[0.0, 1.0]], phi=[[0.0, 2.0]])
    # jet 1 overlaps object 0 and enters Type-1; jet 2 sits on object 1 but is EM-dominated (excluded)
    jets = _coll(pt=[[40.0, 35.0]], eta=[[0.05, 1.0]], phi=[[0.05, 2.0]],
                 chEmEF=[[0.1, 0.5]], neEmEF=[[0.1, 0.45]])
    low = _coll(pt=[[]], eta=[[]], phi=[[]])
    assert ak.to_list(overlaps_type1_jets(objects, jets, low)) == [[True, False]]


def test_overlap_with_low_pt_corrt1_jet_and_threshold():
    objects = _coll(pt=[[25.0, 25.0]], eta=[[0.0, -1.5]], phi=[[1.0, -1.0]])
    jets = _coll(pt=[[]], eta=[[]], phi=[[]], chEmEF=[[]], neEmEF=[[]])
    low = _coll(pt=[[16.0, 12.0]], eta=[[0.1, -1.5]], phi=[[1.0, -1.0]])  # second one below 15 GeV
    assert ak.to_list(overlaps_type1_jets(objects, jets, low)) == [[True, False]]


def test_events_without_moved_objects_keep_met_exactly():
    met_pt = np.array([123.456789, 98.7654321], dtype=np.float32)
    met_phi = np.array([0.123, -2.5], dtype=np.float32)
    pt, phi = shifted_met(met_pt, met_phi, ak.Array([[30.0], []]), ak.Array([[1.0], []]), ak.Array([[1.0], []]))
    assert ak.to_list(pt) == ak.to_list(met_pt) and ak.to_list(phi) == ak.to_list(met_phi)
