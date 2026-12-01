import awkward as ak
import numpy as np

from disapptrks.selections import apply_hit_drop_correction

PROBS = {"P0": 0.5, "P_TOB": 0.5, "P_preTOB": 0.5, "P_postTOB": 0.5}


def _events_and_tracks():
    events = ak.zip({"run": np.array([1, 1, 2]), "luminosityBlock": np.array([5, 6, 7]),
                     "event": np.array([11, 12, 13])}, depth_limit=1)
    tracks = ak.zip({
        "missingMiddleHits": ak.Array([[0, 0, 1], [0], [0, 0]]),
        "missingOuterHits": ak.Array([[0, 1, 0], [2], [0, 0]]),
        "hp_stripLayersWithMeasurement": ak.Array([[8, 6, 9], [7], [10, 5]]),
        "hp_stripTOBLayersWithMeasurement": ak.Array([[4, 3, 5], [4], [6, 2]]),
    })
    return events, tracks


def test_second_application_equals_first():
    events, tracks = _events_and_tracks()
    once = apply_hit_drop_correction(events, tracks, PROBS)
    twice = apply_hit_drop_correction(events, once, PROBS)
    for f in ("missingMiddleHits", "missingOuterHits", "missingMiddleHitsRaw", "missingOuterHitsRaw"):
        assert ak.to_list(twice[f]) == ak.to_list(once[f]), f


def test_raw_fields_keep_uncorrected_counts():
    events, tracks = _events_and_tracks()
    twice = apply_hit_drop_correction(events, apply_hit_drop_correction(events, tracks, PROBS), PROBS)
    assert ak.to_list(twice.missingOuterHitsRaw) == ak.to_list(tracks.missingOuterHits)
    assert ak.to_list(twice.missingMiddleHitsRaw) == ak.to_list(tracks.missingMiddleHits)


def test_correction_actually_changes_something():
    events, tracks = _events_and_tracks()
    once = apply_hit_drop_correction(events, tracks, PROBS)
    assert ak.to_list(once.missingOuterHits) != ak.to_list(tracks.missingOuterHits) or \
        ak.to_list(once.missingMiddleHits) != ak.to_list(tracks.missingMiddleHits)
