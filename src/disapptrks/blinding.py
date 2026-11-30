"""Blinding guard for the disappearing-track search (task BLIND-01).

Until the conveners give the green light to unblind, no job may produce
search-region-level counts from data.  ``config.py`` calls
:func:`apply_blinding` on the final category dict: on data, and unless
``DISAPPTRKS_UNBLIND=1`` is set, it refuses to run the ``search_region``
mode and removes every search-region-level category from all other modes.

A category is search-region level when its selection is the full
disappearing-track search selection (event + track), in any layer bin:

- ``search``, ``disappearing_track_selection``,
  ``disappearing_track_selection_high_purity`` (the shared common categories);
- ``signal_selection_with_high_purity_<layer>`` and
  ``signal_selection_without_high_purity_<layer>`` (basic selection plus a
  search-track count);
- ``disappearing_track_<layer>`` and any other ``disappearing_track_*``
  stage of the ``search_region`` mode;
- the per-cut diagnostic cutflow stages from the disappearing-track
  requirements on (E_calo, missing outer hits, lepton vetoes):
  ``diag_track_*``, ``diag_eventKinematics_track_*`` (search diagnostics)
  and ``fake_track_diag_track_*`` (fake-track basic diagnostics, which have
  no |d0| cut, so these stages contain the search region).

MC is never affected.
"""

from __future__ import annotations

import json
from typing import Iterable, Mapping

UNBLIND_ENV_VAR = "DISAPPTRKS_UNBLIND"

BLINDED_CATEGORY_NAMES = frozenset(
    {
        "search",
        "disappearing_track_selection",
        "disappearing_track_selection_high_purity",
    }
)
BLINDED_CATEGORY_PREFIXES = (
    "signal_selection_",
    "disappearing_track_",
)

# Cumulative track-cutflow stages at or after the disappearing-track
# requirements (cuts.TRACK_DIAGNOSTIC_FIELDS / FAKE_TRACK_DIAGNOSTIC_FIELDS).
DISAPPEARING_TRACK_STAGES = (
    "track_calo10",
    "track_missingOuter3",
    "track_electronVeto",
    "track_muonVeto",
    "track_tauVeto",
)
BLINDED_DIAGNOSTIC_NAMES = frozenset(
    f"{prefix}{stage}"
    for stage in DISAPPEARING_TRACK_STAGES
    for prefix in ("diag_", "diag_eventKinematics_", "fake_track_diag_")
)

# Modes whose whole purpose is a search-region (or signal-only) count:
# refuse them on data.
BLINDED_MODES = frozenset({"search_region", "signal_acceptance"})


class BlindingError(RuntimeError):
    """Raised when a blinded mode is requested on data without unblinding."""


def is_blinded_category(name: str) -> bool:
    """True if the category carries the full search selection."""
    return (
        name in BLINDED_CATEGORY_NAMES
        or name in BLINDED_DIAGNOSTIC_NAMES
        or name.startswith(BLINDED_CATEGORY_PREFIXES)
    )


def blinded_categories(names: Iterable[str]) -> list[str]:
    """The search-region-level categories among ``names``, in order."""
    return [name for name in names if is_blinded_category(name)]


def _is_false(value) -> bool:
    return str(value).strip().lower() in ("false", "0", "no")


def dataset_json_has_data(json_path: str, sample: str | None = None) -> bool:
    """True if the dataset JSON (restricted to ``sample`` if given) has data.

    A dataset counts as data when its metadata ``isMC`` is false, or, if
    ``isMC`` is missing, when its sample name starts with ``DATA``.  An
    unreadable JSON is treated as data, so the guard fails closed.
    """
    try:
        with open(json_path, encoding="utf-8") as handle:
            datasets = json.load(handle)
    except (OSError, ValueError):
        return True

    for dataset in datasets.values():
        metadata = dataset.get("metadata", {}) if isinstance(dataset, Mapping) else {}
        dataset_sample = str(metadata.get("sample", ""))
        if sample and dataset_sample != sample:
            continue
        if "isMC" in metadata:
            if _is_false(metadata["isMC"]):
                return True
        elif dataset_sample.upper().startswith("DATA"):
            return True
    return False


def apply_blinding(
    categories: dict,
    *,
    category_mode: str,
    is_data: bool,
    unblind: bool,
) -> tuple[dict, list[str]]:
    """Return (categories with blinded ones removed, removed names).

    Raises :class:`BlindingError` for a blinded mode on data.  Nothing is
    changed for MC or when ``unblind`` is true.
    """
    if not is_data or unblind:
        return categories, []
    if category_mode in BLINDED_MODES:
        raise BlindingError(
            f"category mode {category_mode!r} produces search-region counts and is "
            f"blinded on data. It runs on MC only until unblinding is approved "
            f"(then set {UNBLIND_ENV_VAR}=1)."
        )
    removed = blinded_categories(categories)
    kept = {name: cuts for name, cuts in categories.items() if name not in removed}
    return kept, removed
