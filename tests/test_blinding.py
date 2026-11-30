import json

import pytest

from disapptrks.blinding import (
    BlindingError,
    apply_blinding,
    blinded_categories,
    dataset_json_has_data,
    is_blinded_category,
)


@pytest.mark.parametrize(
    "name",
    [
        "search",
        "disappearing_track_selection",
        "disappearing_track_selection_high_purity",
        "signal_selection_with_high_purity_NLayers4",
        "signal_selection_without_high_purity_combinedBins",
        "disappearing_track_NLayers5",
        "disappearing_track_noMissOuter_NLayers6plus",
        "diag_track_tauVeto",
        "diag_eventKinematics_track_calo10",
        "fake_track_diag_track_missingOuter3",
    ],
)
def test_search_region_categories_are_blinded(name):
    assert is_blinded_category(name)


@pytest.mark.parametrize(
    "name",
    [
        "inclusive",
        "basic_selection",
        "isolated_track_selection",
        "candidate_track_selection",
        "muon_veto_probe",
        "fake_zmumu_control",
        "fake_basic3hits_d0_signal",
        "missing_hits_muon_ctrl",
        "diag_event_jetMetDphi0p5",
        "diag_track_dRJet0p5",
        "fake_track_diag_track_d0Sideband",
        "fake_track_diag_track_NLayers4",
    ],
)
def test_control_categories_are_not_blinded(name):
    assert not is_blinded_category(name)


def test_blinded_categories_keeps_order():
    names = ["inclusive", "search", "basic_selection", "signal_selection_with_high_purity_NLayers4"]
    assert blinded_categories(names) == ["search", "signal_selection_with_high_purity_NLayers4"]


def _write(tmp_path, datasets):
    path = tmp_path / "datasets.json"
    path.write_text(json.dumps(datasets))
    return str(path)


def test_dataset_json_detects_data_from_ismc(tmp_path):
    path = _write(
        tmp_path,
        {
            "DATA_JetMET_2024C": {"metadata": {"sample": "DATA_JetMET", "isMC": "False"}},
            "SIGNAL_M700": {"metadata": {"sample": "SIGNAL_Chargino", "isMC": "True"}},
        },
    )
    assert dataset_json_has_data(path)
    assert dataset_json_has_data(path, sample="DATA_JetMET")
    assert not dataset_json_has_data(path, sample="SIGNAL_Chargino")


def test_dataset_json_falls_back_to_sample_name(tmp_path):
    path = _write(tmp_path, {"a": {"metadata": {"sample": "DATA_Muon"}}})
    assert dataset_json_has_data(path)


def test_mc_only_json_is_not_data(tmp_path):
    path = _write(tmp_path, {"a": {"metadata": {"sample": "MC_DY", "isMC": "True"}}})
    assert not dataset_json_has_data(path)


def test_unreadable_json_fails_closed(tmp_path):
    assert dataset_json_has_data(str(tmp_path / "missing.json"))


CATEGORIES = {
    "inclusive": ["c0"],
    "basic_selection": ["c1"],
    "search": ["c2"],
    "disappearing_track_selection": ["c3"],
    "signal_selection_with_high_purity_NLayers4": ["c4"],
    "muon_veto_probe": ["c5"],
}


def test_data_drops_blinded_categories():
    kept, removed = apply_blinding(CATEGORIES, category_mode="muon_pveto", is_data=True, unblind=False)
    assert list(kept) == ["inclusive", "basic_selection", "muon_veto_probe"]
    assert removed == ["search", "disappearing_track_selection", "signal_selection_with_high_purity_NLayers4"]


def test_mc_is_untouched():
    kept, removed = apply_blinding(CATEGORIES, category_mode="muon_pveto", is_data=False, unblind=False)
    assert kept == CATEGORIES and removed == []


def test_unblind_flag_keeps_everything():
    kept, removed = apply_blinding(CATEGORIES, category_mode="search_region", is_data=True, unblind=True)
    assert kept == CATEGORIES and removed == []


def test_search_region_on_data_is_refused():
    with pytest.raises(BlindingError):
        apply_blinding(CATEGORIES, category_mode="search_region", is_data=True, unblind=False)


def test_search_region_on_mc_is_allowed():
    kept, removed = apply_blinding(CATEGORIES, category_mode="search_region", is_data=False, unblind=False)
    assert kept == CATEGORIES and removed == []


def test_signal_acceptance_on_data_is_refused():
    with pytest.raises(BlindingError):
        apply_blinding(CATEGORIES, category_mode="signal_acceptance", is_data=True, unblind=False)
