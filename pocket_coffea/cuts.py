"""PocketCoffea event cuts for initial search-selection validation."""

from __future__ import annotations

import os
from pathlib import Path

import awkward as ak
import numpy as np
from coffea.lumi_tools import LumiMask

from pocket_coffea.lib.cut_definition import Cut
from pocket_coffea.lib.cut_functions import apply_golden_json, get_JetVetoMap_Mask

from disapptrks.triggers import ISO_MUON_REFERENCE_TRIGGER, tau_cross_trigger_for_year
from disapptrks.selections import (
    invariant_mass,
    search_event_cutflow_masks,
    layer_mask,
    single_electron_trigger_mask,
)


EVENT_DIAGNOSTIC_FIELDS = [
    "event_metNoMu120",
    "event_leadingJet110",
    "event_leadingJetEta2p4",
    "event_leadingJetTightLepVeto",
    "event_dijetDphi2p5",
    "event_jetMetDphi0p5",
]

TRACK_DIAGNOSTIC_FIELDS = [
    "track_pt55",
    "track_eta2p1",
    "track_noECALCrack",
    "track_noDTWheelGap",
    "track_noCSCTransition",
    "track_noTOBCrack",
    "track_fiducialECAL",
    "track_pixelHits4",
    "track_validHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dxy0p02",
    "track_dz0p5",
    "track_dRJet0p5",
    "track_layers4plus",
    "track_highPurity",
    "track_calo10",
    "track_missingOuter3",
    "track_electronVeto",
    "track_muonVeto",
    "track_tauVeto",
]

SIGNAL_ACCEPTANCE_PRE_LAYER_FIELDS = tuple(
    EVENT_DIAGNOSTIC_FIELDS
    + TRACK_DIAGNOSTIC_FIELDS[: TRACK_DIAGNOSTIC_FIELDS.index("track_layers4plus")]
)
# The dE/dx (max/median) stage follows highPurity in search_track_cutflow_masks; list it as its own signal
# cutflow step so it is not folded into track_calo10 (the stages are cumulative).
_SIGNAL_ACCEPTANCE_AFTER_HP = TRACK_DIAGNOSTIC_FIELDS[TRACK_DIAGNOSTIC_FIELDS.index("track_highPurity"):]
SIGNAL_ACCEPTANCE_CARTESIAN_FIELDS = tuple(
    _SIGNAL_ACCEPTANCE_AFTER_HP[:1] + ["track_dedxMaxOverMedian"] + _SIGNAL_ACCEPTANCE_AFTER_HP[1:]
)

FAKE_TRACK_DIAGNOSTIC_FIELDS = [
    "track_pt55",
    "track_eta2p1",
    "track_noECALCrack",
    "track_noDTWheelGap",
    "track_noCSCTransition",
    "track_noTOBCrack",
    "track_fiducialECAL",
    "track_pixelHits4",
    "track_validHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dz0p5",
    "track_dRJet0p5",
    "track_calo10",
    "track_missingOuter3",
    "track_electronVeto",
    "track_muonVeto",
    "track_tauVeto",
    "track_d0Sideband",
    "track_NLayers4",
    "track_NLayers5",
    "track_NLayers6plus",
    "track_combinedBins",
]

TAU_BACKGROUND_DIAGNOSTIC_FIELDS = [
    "event_quality",
    "event_cross_trigger",
    "event_reference_muon_trigger",
    "tau_pt50",
    "tau_eta2p1",
    "tau_decay_mode",
    "tau_lepton_rejection",
    "tau_tight_vsjet",
    "event_jet_selection",
    "track_pt55",
    "track_eta2p1",
    "track_noECALCrack",
    "track_noDTWheelGap",
    "track_noCSCTransition",
    "track_noTOBCrack",
    "track_fiducialECAL",
    "track_pixelHits4",
    "track_validHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dxy0p02",
    "track_dz0p5",
    "track_tauMatch0p1",
    "track_NLayers4",
    "track_NLayers5",
    "track_NLayers6plus",
    "track_combinedBins",
    "offline_NLayers4",
    "offline_NLayers5",
    "offline_NLayers6plus",
    "offline_combinedBins",
    "trigger_NLayers4",
    "trigger_NLayers5",
    "trigger_NLayers6plus",
    "trigger_combinedBins",
]

FAKE_ZMUMU_DIAGNOSTIC_FIELDS = [
    "event_trigger",
    "muon_pt26",
    "muon_eta2p1",
    "muon_tight_id",
    "muon_selected_tag",
    "z_os_window",
    "sideband_NLayers4",
    "sideband_NLayers5",
    "sideband_NLayers6plus",
    "sideband_combinedBins",
]

FAKE_ZEE_DIAGNOSTIC_FIELDS = [
    "event_trigger",
    "electron_pt25",
    "electron_eta2p1",
    "electron_tight_id",
    "electron_dxy",
    "electron_dz",
    "electron_pt32",
    "z_os_window",
    "sideband_NLayers4",
    "sideband_NLayers5",
    "sideband_NLayers6plus",
    "sideband_combinedBins",
]

COMBINED_DIAGNOSTIC_FIELDS = [
    f"eventKinematics_{field}" for field in TRACK_DIAGNOSTIC_FIELDS
]

SEARCH_DIAGNOSTIC_FIELDS = (
    EVENT_DIAGNOSTIC_FIELDS + TRACK_DIAGNOSTIC_FIELDS + COMBINED_DIAGNOSTIC_FIELDS
)

PVETO_LAYERS = ("NLayers4", "NLayers5", "NLayers6plus")

GOLDEN_JSON_FILES = {
    "2022_preEE": "Cert_Collisions2022_355100_362760_Golden.json",
    "2022_postEE": "Cert_Collisions2022_355100_362760_Golden.json",
    "2023_preBPix": "Cert_Collisions2023_366442_370790_Golden.json",
    "2023_postBPix": "Cert_Collisions2023_366442_370790_Golden.json",
    "2024": "Cert_Collisions2024_378981_386951_Golden.json",
    "2025": "Cert_Collisions2025_391658_398903_Golden.json",
    "2026": "Collisions26_MLEnhancedGolden_Latest.json",
}

GOLDEN_JSON_PAYLOADS = {}

JET_VETO_MAP_FILES = {
    "2022_preEE": "Run3-22CDSep23-Summer22-NanoAODv12_jetvetomaps.json.gz",
    "2022_postEE": "Run3-22EFGSep23-Summer22EE-NanoAODv12_jetvetomaps.json.gz",
    "2023_preBPix": "Run3-23CSep23-Summer23-NanoAODv12_jetvetomaps.json.gz",
    "2023_postBPix": "Run3-23DSep23-Summer23BPix-NanoAODv12_jetvetomaps.json.gz",
    "2024": "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15_jetvetomaps.json.gz",
    "2025": "Run3-25Prompt-Winter25-NanoAODv15_jetvetomaps.json.gz",
}

JET_VETO_MAP_FALLBACK_YEARS = {
    "2026": ("2025",),
}

MUON_TABLE16_FIELDS = [
    "event_singlemu_trigger",
    "event_met_filters",
    "event_jet_veto_map",
    "muon_pt26",
    "muon_eta2p1",
    "muon_tight_id",
    "muon_selected_tag",
    "track_pt30",
    "track_eta2p1",
    "track_noDTWheelGap",
    "track_noECALCrack",
    "track_noCSCTransition",
    "track_fiducialSelections",
    "track_dzOrLambda",
    "track_pixelHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dxy0p02",
    "track_dz0p5",
    "track_dRJet0p5",
    "pair_mass10",
    "track_electronVeto",
    "track_tauVeto",
    "track_calo10",
    "track_probe_before_layer",
    "pair_zwindow",
    "pair_os",
    "layer_combinedBins",
]

ELECTRON_PVETO_DIAGNOSTIC_FIELDS = [
    "event_singleele_trigger",
    "event_met_filters",
    "event_jet_veto_map",
    "electron_pt35",
    "electron_eta2p1",
    "electron_tight_id",
    "electron_dxy",
    "electron_dz",
    "electron_selected_tag",
    "track_pt30",
    "track_eta2p1",
    "track_noDTWheelGap",
    "track_noECALCrack",
    "track_noCSCTransition",
    "track_fiducialSelections",
    "track_dzOrLambda",
    "track_pixelHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dxy0p02",
    "track_dz0p5",
    "track_dRJet0p5",
    "pair_mass10",
    "track_muonVeto",
    "track_tauVeto",
    "track_calo10",
    "track_probe_before_layer",
    "pair_zwindow",
    "pair_os",
    "layer_combinedBins",
    "pair_pass_electron_pveto",
]

TAU_PVETO_DIAGNOSTIC_FIELDS = [
    "event_trigger",
    "event_met_filters",
    "event_jet_veto_map",
    "tag_pt",
    "tag_eta2p1",
    "tag_tight_id",
    "tag_selected",
    "tag_low_mt",
    "track_pt30",
    "track_eta2p1",
    "track_noDTWheelGap",
    "track_noECALCrack",
    "track_noCSCTransition",
    "track_noTOBCrack",
    "track_fiducialECAL",
    "track_pixelHits4",
    "track_noMissingInner",
    "track_noMissingMiddle",
    "track_chargedIso0p05",
    "track_dxy0p02",
    "track_dz0p5",
    "track_electronVeto",
    "track_muonVeto",
    "pair_masswindow",
    "pair_os",
    "layer_combinedBins",
    "pair_pass_tau_pveto",
    "pair_ss_masswindow",
    "pair_ss_pass_tau_pveto",
]


def _all_true(events):
    return np.ones(len(events), dtype=bool)


def _all_false(events):
    return np.zeros(len(events), dtype=bool)


def _hlt_or(events, names):
    if "HLT" not in events.fields:
        return _all_false(events)

    mask = None
    for name in names:
        if name in events.HLT.fields:
            mask = events.HLT[name] if mask is None else (mask | events.HLT[name])
    return mask if mask is not None else _all_false(events)


def _metadata_era(events):
    return str(getattr(events, "metadata", {}).get("era", ""))


def _pocketcoffea_run3_year_key(year, events=None, processor_params=None):
    """Map our plain Run-3 year metadata onto PocketCoffea parameter keys."""
    year = str(year)
    available = ()
    if processor_params is not None:
        for container_name in ("lumi", "event_flags", "jet_scale_factors"):
            container = getattr(processor_params, container_name, None)
            if container is None:
                continue
            if container_name == "lumi":
                maybe = getattr(container, "goldenJSON", {})
            elif container_name == "jet_scale_factors":
                maybe = getattr(container, "vetomaps", {})
            else:
                maybe = container
            try:
                available = tuple(maybe.keys())
                break
            except AttributeError:
                pass

    if year in available:
        return year

    era = _metadata_era(events)
    if year == "2022":
        return "2022_preEE" if era in ("C", "D") else "2022_postEE"
    if year == "2023":
        return "2023_preBPix" if era == "C" else "2023_postBPix"
    return year


def _container_has_key(container, key):
    try:
        return str(key) in container
    except Exception:
        try:
            container[str(key)]
        except Exception:
            return False
        return True


def _event_flags_year_key(year, events, processor_params):
    mapped_year = _pocketcoffea_run3_year_key(year, events, processor_params)
    if _container_has_key(processor_params.event_flags, mapped_year):
        return mapped_year

    # PocketCoffea may not yet define explicit event-flag lists for newly added
    # Run-3/Run-3-extension data-taking years.  Use the 2024 NanoAODv15/data-era
    # list as the closest available fallback.
    if str(year) in ("2025", "2026") and _container_has_key(
        processor_params.event_flags, "2024"
    ):
        return "2024"

    return mapped_year


def _local_golden_json_path(mapped_year):
    filename = GOLDEN_JSON_FILES.get(str(mapped_year))

    search_dirs = []
    env_dir = os.environ.get("DISAPPTRKS_GOLDEN_JSON_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(Path(__file__).resolve().parent / "data" / "golden_jsons")
    # A distributed worker can outlive the temporary directory that was its
    # cwd when it started.  In that case os.getcwd()/Path.cwd() raises
    # FileNotFoundError; the module-relative and embedded-payload lookups are
    # still valid and should be allowed to proceed.
    try:
        cwd = Path.cwd()
    except OSError:
        cwd = None
    if cwd is not None:
        search_dirs.append(cwd / "data" / "golden_jsons")
        search_dirs.append(cwd / "golden_jsons")

    for directory in search_dirs:
        candidates = []
        if filename is not None:
            candidates.append(directory / filename)
        if str(mapped_year) == "2026":
            candidates.append(directory / "Collisions26_MLEnhancedGolden_Latest.json")
            candidates.extend(sorted(directory.glob("Collisions26*Golden*.json")))
        candidates.extend(sorted(directory.glob(f"Cert_Collisions{mapped_year}*_Golden.json")))
        for candidate in candidates:
            if candidate.exists():
                return candidate
    return None


def _payload_golden_json_mask(events, mapped_year):
    mapped_year = str(mapped_year)
    payload = GOLDEN_JSON_PAYLOADS.get(mapped_year)
    if payload is None:
        # The same certification applies to both pre/post subperiods.
        payload = GOLDEN_JSON_PAYLOADS.get(mapped_year.split("_", 1)[0])
    if payload is None:
        return None

    runs = ak.to_numpy(events.run)
    lumis = ak.to_numpy(events.luminosityBlock)
    mask = np.zeros(len(runs), dtype=bool)
    for run, ranges in payload.items():
        run_mask = runs == int(run)
        if not np.any(run_mask):
            continue
        run_lumis = lumis[run_mask]
        run_pass = np.zeros(len(run_lumis), dtype=bool)
        for first_lumi, last_lumi in ranges:
            run_pass |= (run_lumis >= int(first_lumi)) & (run_lumis <= int(last_lumi))
        mask[run_mask] = run_pass
    return ak.Array(mask)


def _local_jet_veto_map_path(mapped_year):
    search_years = (str(mapped_year), *JET_VETO_MAP_FALLBACK_YEARS.get(str(mapped_year), ()))

    search_dirs = []
    env_dir = os.environ.get("DISAPPTRKS_JET_VETO_MAP_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(Path(__file__).resolve().parent / "data" / "jet_veto_maps")
    search_dirs.append(Path.cwd() / "data" / "jet_veto_maps")
    search_dirs.append(Path.cwd() / "jet_veto_maps")

    for directory in search_dirs:
        for search_year in search_years:
            filename = JET_VETO_MAP_FILES.get(search_year)
            candidates = [directory / search_year / "jetvetomaps.json.gz"]
            if filename is not None:
                candidates.extend(
                    [
                        directory / filename,
                        directory
                        / filename.removesuffix("_jetvetomaps.json.gz")
                        / "jetvetomaps.json.gz",
                    ]
                )
            candidates.extend(sorted(directory.glob(f"*{search_year}*jetvetomaps*.json.gz")))
            candidates.extend(sorted(directory.glob(f"*{search_year[-2:]}*jetvetomaps*.json.gz")))
            for candidate in candidates:
                if candidate.exists():
                    return candidate
    return None


def _configured_jet_veto_map_path(processor_params, mapped_year):
    for search_year in (
        str(mapped_year),
        *JET_VETO_MAP_FALLBACK_YEARS.get(str(mapped_year), ()),
    ):
        try:
            payload = processor_params.jet_scale_factors.vetomaps[search_year]["file"]
        except Exception:
            continue
        return Path(str(payload))

    return None


def _cvmfs_jet_veto_map_path(mapped_year):
    for search_year in (
        str(mapped_year),
        *JET_VETO_MAP_FALLBACK_YEARS.get(str(mapped_year), ()),
    ):
        filename = JET_VETO_MAP_FILES.get(search_year)
        if filename is None:
            continue

        period = filename.removesuffix("_jetvetomaps.json.gz")
        return (
            Path("/cvmfs/cms-griddata.cern.ch/cat/metadata")
            / "JME"
            / period
            / "latest"
            / "jetvetomaps.json.gz"
        )

    return None


def _jet_id_compute_year(processor_params, mapped_year):
    year = str(mapped_year)
    try:
        if year in processor_params.jet_scale_factors.jet_id:
            return year
    except Exception:
        pass

    # PocketCoffea may not yet carry explicit jet-ID correction keys for newly
    # added NanoAODv15 data-taking years.  Use the 2024 v15 jet-ID correction as
    # a compatibility fallback for the jet-ID recompute only; the jet-veto-map
    # payload itself is still selected with mapped_year.
    if year in ("2025", "2026"):
        try:
            if "2024" in processor_params.jet_scale_factors.jet_id:
                return "2024"
        except Exception:
            pass
    return year


def _jet_veto_map_correction_name(cset, processor_params, mapped_year):
    try:
        return processor_params.jet_scale_factors.vetomaps[str(mapped_year)]["name"]
    except Exception:
        pass

    keys = list(cset.keys())
    for key in keys:
        if "jetvetomap" in str(key).lower():
            return key
    if len(keys) == 1:
        return keys[0]
    raise KeyError(
        f"Could not determine jet-veto-map correction name for {mapped_year}; "
        f"available corrections are {keys}"
    )


def _evaluate_jet_veto_map(events, processor_params, mapped_year, payload_file):
    """Evaluate the Run-3 JME jet-veto map using a concrete local payload."""
    import correctionlib

    # PocketCoffea's compute_jetId: JME recipe per NanoAOD version (v12 forward
    # repair of the stored jetId, v15 jetid.json.gz). Never the raw jetId.
    from pocket_coffea.lib.jets import compute_jetId

    jets = events["Jet"]
    jet_id = compute_jetId(
        events,
        "Jet",
        processor_params,
        _jet_id_compute_year(processor_params, mapped_year),
    )
    jets = ak.with_field(jets, jet_id, "jetId_corrected")
    mask_for_veto_map = (
        (jets["jetId_corrected"] >= 6)
        & (abs(jets.eta) < 5.19)
        & (jets.pt > 15.0)
        & ((jets["neEmEF"] + jets["chEmEF"]) < 0.9)
    )
    jets = jets[mask_for_veto_map]

    cset = correctionlib.CorrectionSet.from_file(str(payload_file))
    corr = cset[_jet_veto_map_correction_name(cset, processor_params, mapped_year)]
    eta_flat = ak.to_numpy(ak.flatten(jets.eta))
    phi_flat = np.clip(ak.to_numpy(ak.flatten(jets.phi)), -3.14159, 3.14159)
    eta_counts = ak.num(jets.eta)
    weight = ak.unflatten(
        corr.evaluate("jetvetomap", eta_flat, phi_flat),
        counts=eta_counts,
    )
    event_mask = ak.sum(weight, axis=-1) == 0
    return ak.where(ak.is_none(event_mask), False, event_mask)


def _golden_json_lumi(events, params, year, processor_params, sample, isMC, **kwargs):
    if isMC:
        return _all_true(events)

    mapped_year = _pocketcoffea_run3_year_key(year, events, processor_params)
    local_json = _local_golden_json_path(mapped_year)
    if local_json is not None:
        return LumiMask(str(local_json))(events.run, events.luminosityBlock)
    payload_mask = _payload_golden_json_mask(events, mapped_year)
    if payload_mask is not None:
        return payload_mask

    try:
        return apply_golden_json(
            events,
            params=params,
            year=mapped_year,
            processor_params=processor_params,
            sample=sample,
            isMC=False,
            **kwargs,
        )
    except Exception:
        if os.environ.get("DISAPPTRKS_ALLOW_MISSING_GOLDEN_JSON", "").lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return _all_true(events)
        raise RuntimeError(
            "Could not apply the golden JSON lumimask. Provide local JSONs in "
            "pocket_coffea/data/golden_jsons, set DISAPPTRKS_GOLDEN_JSON_DIR, "
            "or explicitly set DISAPPTRKS_ALLOW_MISSING_GOLDEN_JSON=1 for a "
            "non-production diagnostic run."
        )


def _event_flags(events, params, year, processor_params, sample, isMC, **kwargs):
    if "Flag" in events.fields and "METFilters" in events.Flag.fields:
        return events.Flag.METFilters
    if "METFilters" in events.fields:
        return events.METFilters

    mapped_year = _event_flags_year_key(year, events, processor_params)
    flags = list(processor_params.event_flags[mapped_year])
    if not isMC and _container_has_key(processor_params.event_flags_data, mapped_year):
        flags += list(processor_params.event_flags_data[mapped_year])

    mask = _all_true(events)
    for flag in flags:
        if "Flag" in events.fields and flag in events.Flag.fields:
            mask = mask & events.Flag[flag].to_numpy()
        elif flag in events.fields:
            mask = mask & events[flag].to_numpy()
        else:
            # Some custom NanoAODs only persist the combined METFilters bit.  If
            # that was absent too, keep missing optional flags as pass-through
            # so lightweight local files remain usable.
            continue
    return mask


def _jet_veto_map(events, params, year, processor_params, sample, isMC, **kwargs):
    if "Flag" in events.fields and "jetVeto2022" in events.Flag.fields:
        return events.Flag.jetVeto2022
    if "jetVeto2022" in events.fields:
        return events.jetVeto2022

    mapped_year = _pocketcoffea_run3_year_key(year, events, processor_params)
    payload = _local_jet_veto_map_path(mapped_year)
    if payload is None:
        payload = _configured_jet_veto_map_path(processor_params, mapped_year)
    if payload is None:
        payload = _cvmfs_jet_veto_map_path(mapped_year)
    if payload is not None:
        return _evaluate_jet_veto_map(events, processor_params, mapped_year, payload)

    try:
        return get_JetVetoMap_Mask(
            events,
            params=params,
            year=mapped_year,
            processor_params=processor_params,
            sample=sample,
            isMC=isMC,
            **kwargs,
        )
    except Exception as exc:
        if os.environ.get("DISAPPTRKS_ALLOW_MISSING_JET_VETO_MAP", "").lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return _all_true(events)
        raise RuntimeError(
            "Could not apply the JME jet-veto map. Provide local payloads in "
            "pocket_coffea/data/jet_veto_maps, set DISAPPTRKS_JET_VETO_MAP_DIR, "
            "or explicitly set DISAPPTRKS_ALLOW_MISSING_JET_VETO_MAP=1 for a "
            "non-production diagnostic run."
        ) from exc


def _has_disappearing_track(events, params, **kwargs):
    return events.nIsoTrackSearch >= params["minimum"]


def _has_count(events, params, **kwargs):
    return events[params["field"]] >= params["minimum"]


def _search_diagnostic(events, params, **kwargs):
    return events.SearchDiag[params["field"]]


def _signal_acceptance_common_cutflow(events, params, **kwargs):
    return events.SignalAcceptanceCommon[params["field"]]


def _signal_acceptance_track_stage(events, params, **kwargs):
    return (
        events.SignalAcceptanceBasicEvent
        & events.SignalAcceptanceTrackStages[params["field"]]
    )


def _signal_acceptance_layer_entry(events, params, **kwargs):
    return events.SignalAcceptanceLayerEntry[params["layer"]]


def _signal_acceptance_layer(events, params, **kwargs):
    return layer_mask(events.IsoTrack, params["layer"])


def _signal_acceptance_variant(events, params, **kwargs):
    if not params["require_high_purity"]:
        return ak.ones_like(events.IsoTrack.pt, dtype=bool)
    return events.IsoTrack.isHighPurityTrack


def _high_purity_study_selection(events, params, **kwargs):
    tracks = events.HighPurityStudyTrack
    if params["require_high_purity"]:
        return tracks.isHighPurityTrack
    return ak.ones_like(tracks.pt, dtype=bool)


def _high_purity_study_layer(events, params, **kwargs):
    return layer_mask(events.HighPurityStudyTrack, params["layer"])


def _fake_track_diagnostic(events, params, **kwargs):
    return events.FakeTrackDiag[params["field"]]


def _fake_z_control_diagnostic(events, params, **kwargs):
    return events[params["collection"]][params["field"]]


def _muon_table16_diagnostic(events, params, **kwargs):
    return events.MuonTable16Diag[params["field"]]


def _electron_pveto_diagnostic(events, params, **kwargs):
    return events.ElectronPVetoDiag[params["field"]]


def _tau_pveto_diagnostic(events, params, **kwargs):
    return events[params["collection"]][params["field"]]


def _tau_background_diagnostic(events, params, **kwargs):
    return events.TauBackgroundDiag[params["field"]]


def _search_kinematics(events, params, **kwargs):
    event = events.AnalysisEvent
    return (
        (event.METNoMu_pt >= params["met_min"])
        & (event.leadingJet_pt > params["jet_pt_min"])
        & (abs(event.leadingJet_eta) < params["jet_eta_max"])
        & event.leadingJet_tightLepVeto
        & ((event.dijetMaxDeltaPhi < 0.0) | (event.dijetMaxDeltaPhi < params["dijet_dphi_max"]))
        & (event.leadingJetMETNoMuDeltaPhi >= params["jet_met_dphi_min"])
    )


def _single_muon_hlt(events, params, **kwargs):
    return _hlt_or(events, params["paths"])


def _required_hlt(events, params, **kwargs):
    paths = tuple(params["paths"])
    available = set(events.HLT.fields) if "HLT" in events.fields else set()
    missing = [path for path in paths if path not in available]
    if missing:
        branches = ", ".join(f"HLT_{path}" for path in missing)
        raise RuntimeError(
            "Required HLT branch is absent from this NanoAOD: " + branches
        )
    return _hlt_or(events, paths)


def _tau_cross_hlt(events, params, year, **kwargs):
    return _required_hlt(
        events,
        {"paths": (tau_cross_trigger_for_year(year),)},
    )


def _tau_trigger_probability_hlt(events, params, year, **kwargs):
    # Equation 7.8 is evaluated inside the cross-trigger population.  Keep all
    # events here so the workflow can store both N_cross and
    # N_(cross && IsoMu24), but fail loudly if either decision is unavailable.
    available = set(events.HLT.fields) if "HLT" in events.fields else set()
    required = (tau_cross_trigger_for_year(year), ISO_MUON_REFERENCE_TRIGGER)
    missing = [path for path in required if path not in available]
    if missing:
        raise RuntimeError(
            "Required HLT branch is absent from this NanoAOD: "
            + ", ".join(f"HLT_{path}" for path in missing)
        )
    return ak.ones_like(events.event, dtype=bool)


def _single_electron_hlt(events, params, **kwargs):
    return _hlt_or(events, params["paths"])


def _z_sideband_skim(events, params, **kwargs):
    """Loose raw-Nano skim for repeated fake-sideband layer-bin studies.

    The Z control matches the analysis definition.  The track leg intentionally
    applies only kinematics, the d0 sideband, and measured-layer count; none of
    the high-purity inputs is cut at skim time.
    """

    tracks = events.IsoTrack
    layers = (
        tracks.hp_trackerLayersWithMeasurement
        if "hp_trackerLayersWithMeasurement" in tracks.fields
        else tracks.hp_nValidTrackerHits
    )
    broad_track = (
        (tracks.pt > 55.0)
        & (abs(tracks.eta) < 2.1)
        & (abs(tracks.dxy) >= 0.05)
        & (abs(tracks.dxy) < 0.50)
        & (layers >= 4)
    )
    has_broad_track = ak.any(broad_track, axis=1)

    control = params["control"]
    if control == "zmumu":
        muons = events.Muon
        # Trigger-object matching is a derived field built after the raw skim.
        # Omitting it here is deliberately inclusive; the exact control applies
        # matchedIsoMu24 downstream on the reduced sample.
        selected = muons[
            (muons.pt > 26.0)
            & (abs(muons.eta) < 2.1)
            & muons.tightId
            & (muons.pfRelIso04_all < 0.15)
        ]
        first, second = ak.unzip(ak.combinations(selected, 2, axis=1))
        mass = invariant_mass(first, second, first_mass=0.105658, second_mass=0.105658)
        z_control = (
            _hlt_or(events, ("IsoMu24",))
            & (ak.num(selected) >= 2)
            & ak.any((first.charge * second.charge < 0) & (abs(mass - 91.1876) < 10.0), axis=1)
        )
    elif control == "zee":
        electrons = events.Electron
        abs_sc_eta = abs(electrons.eta + electrons.deltaEtaSC)
        barrel = abs_sc_eta <= 1.479
        dxy_ok = (barrel & (abs(electrons.dxy) < 0.05)) | (~barrel & (abs(electrons.dxy) < 0.10))
        dz_ok = (barrel & (abs(electrons.dz) < 0.10)) | (~barrel & (abs(electrons.dz) < 0.20))
        trigger_match = electrons.matchedSingleElectron if "matchedSingleElectron" in electrons.fields else True
        selected = electrons[
            (electrons.pt > 25.0) & (abs(electrons.eta) < 2.1)
            & (electrons.cutBased >= 4) & dxy_ok & dz_ok & trigger_match
        ]
        first, second = ak.unzip(ak.combinations(selected, 2, axis=1))
        mass = invariant_mass(first, second, first_mass=0.000511, second_mass=0.000511)
        z_control = (
            single_electron_trigger_mask(events)
            & (ak.num(selected) >= 2)
            & ak.any(selected.pt > 32.0, axis=1)
            & ak.any((first.charge * second.charge < 0) & (abs(mass - 91.1876) < 10.0), axis=1)
        )
    else:
        raise ValueError(f"unknown Z-sideband skim control: {control}")
    return z_control & has_broad_track



def _z_control_skim(events, params, **kwargs):
    """Loose raw-Nano Z control for reusable skims (category mode z_control_skim).

    Inclusive w.r.t. the analysis Z controls and their variants: no trigger-object match, >= 2 (not exactly 2) leptons,
    looser pT/eta/isolation/ID and a wider mass window. Leptons are not recalibrated in this framework, so cuts on the
    stored values are exact. No track requirement.
    """
    p = params
    if p["control"] == "zmumu":
        muons = events.Muon
        selected = muons[
            (muons.pt > p["pt_min"]) & (abs(muons.eta) < p["eta_max"]) & muons.tightId
            & (muons.pfRelIso04_all < p["muon_iso_max"])
        ]
        first, second = ak.unzip(ak.combinations(selected, 2, axis=1))
        mass = invariant_mass(first, second, first_mass=0.105658, second_mass=0.105658)
        trigger = _hlt_or(events, ("IsoMu24",))
    elif p["control"] == "zee":
        electrons = events.Electron
        selected = electrons[
            (electrons.pt > p["pt_min"]) & (abs(electrons.eta) < p["eta_max"])
            & (electrons.cutBased >= p["electron_id_min"])
        ]
        first, second = ak.unzip(ak.combinations(selected, 2, axis=1))
        mass = invariant_mass(first, second, first_mass=0.000511, second_mass=0.000511)
        trigger = single_electron_trigger_mask(events)
    else:
        raise ValueError(f"unknown Z control skim: {p['control']}")
    return (
        trigger
        & (ak.num(selected) >= 2)
        & ak.any((first.charge * second.charge < 0) & (abs(mass - 91.1876) < p["mass_window"]), axis=1)
    )


# Loosened w.r.t. the analysis (mu: pT>26, |eta|<2.1, iso<0.15; e: pT>25, |eta|<2.1, tight ID; |M-MZ|<10).
z_control_skim_cuts = {
    control: Cut(
        name=f"{control}_control_skim",
        params={"control": control, "pt_min": 20.0, "eta_max": 2.4 if control == "zmumu" else 2.5,
                "muon_iso_max": 0.25, "electron_id_min": 3, "mass_window": 20.0},
        function=_z_control_skim,
    )
    for control in ("zmumu", "zee")
}

def _met_hlt(events, params, **kwargs):
    return _hlt_or(events, params["paths"])


has_disappearing_track = Cut(
    name="has_disappearing_track",
    params={"minimum": 1},
    function=_has_disappearing_track,
)

has_high_purity_disappearing_track = Cut(
    name="has_high_purity_disappearing_track",
    params={"field": "nIsoTrackSearchHighPurity", "minimum": 1},
    function=_has_count,
)

signal_acceptance_layer_cuts = {}
for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
    signal_acceptance_layer_cuts[
        f"signal_selection_without_high_purity_{_layer}"
    ] = Cut(
        name=f"has_signal_track_without_high_purity_{_layer}",
        params={"field": f"nIsoTrackSearchNoHighPurity_{_layer}", "minimum": 1},
        function=_has_count,
    )
    signal_acceptance_layer_cuts[
        f"signal_selection_with_high_purity_{_layer}"
    ] = Cut(
        name=f"has_signal_track_with_high_purity_{_layer}",
        params={"field": f"nIsoTrackSearch_{_layer}", "minimum": 1},
        function=_has_count,
    )

# Per-layer-bin AN Table-18/19/20 staged endpoints for search_region's
# explicit basic_selection -> isolated_track -> candidate_track ->
# disappearing_track category chain (see config.py). The final
# ("disappearing_track") stage reuses signal_acceptance_layer_cuts'
# signal_selection_with_high_purity_<layer> above rather than duplicating it.
staged_search_layer_cuts = {}
for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
    staged_search_layer_cuts[f"isolated_track_{_layer}"] = Cut(
        name=f"has_isolated_track_{_layer}",
        params={"field": f"nIsoTrackIsolated_{_layer}", "minimum": 1},
        function=_has_count,
    )
    staged_search_layer_cuts[f"candidate_track_{_layer}"] = Cut(
        name=f"has_candidate_track_{_layer}",
        params={"field": f"nIsoTrackCandidate_{_layer}", "minimum": 1},
        function=_has_count,
    )
    # Full search selection minus only the >= 3 missing-outer-hits cut (legacy
    # DisTrkNoNMissOut), for the missing-outer-hits systematic (SYST-08).
    staged_search_layer_cuts[f"no_missing_outer_track_{_layer}"] = Cut(
        name=f"has_no_missing_outer_track_{_layer}",
        params={"field": f"nIsoTrackSearchNoMissOuter_{_layer}", "minimum": 1},
        function=_has_count,
    )
    # W3 lepton-veto SF: loose-veto search selection and its any-electron / any-muon subsets.
    for _kind in ("loose", "loose_any_electron", "loose_any_muon"):
        staged_search_layer_cuts[f"veto_sf_{_kind}_track_{_layer}"] = Cut(
            name=f"has_veto_sf_{_kind}_track_{_layer}",
            params={"field": f"nIsoTrackSearchVetoSF_{_kind}_{_layer}", "minimum": 1},
            function=_has_count,
        )

signal_acceptance_common_cutflow_cuts = {}
for _field in SIGNAL_ACCEPTANCE_PRE_LAYER_FIELDS:
    _name = f"signal_cutflow_common_{_field}"
    signal_acceptance_common_cutflow_cuts[_name] = Cut(
        name=_name,
        params={"field": _field},
        function=_signal_acceptance_common_cutflow,
    )

signal_acceptance_layer_entry_cuts = {}
for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
    _name = f"signal_cutflow_layer_{_layer}_track_layers4plus"
    signal_acceptance_layer_entry_cuts[_name] = Cut(
        name=_name,
        params={"layer": _layer},
        function=_signal_acceptance_layer_entry,
    )

signal_acceptance_stage_cuts = [
    Cut(
        name=f"signal_stage_{_field}",
        params={"field": _field},
        function=_signal_acceptance_track_stage,
        collection="IsoTrack",
    )
    for _field in SIGNAL_ACCEPTANCE_CARTESIAN_FIELDS
]
signal_acceptance_layer_axis_cuts = [
    Cut(
        name=f"signal_layer_{_layer}",
        params={"layer": _layer},
        function=_signal_acceptance_layer,
        collection="IsoTrack",
    )
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins")
]
signal_acceptance_variant_axis_cuts = [
    Cut(
        name=f"signal_variant_{_variant}",
        params={"require_high_purity": _require_high_purity},
        function=_signal_acceptance_variant,
        collection="IsoTrack",
    )
    for _variant, _require_high_purity in (
        ("without_high_purity", False),
        ("with_high_purity", True),
    )
]

high_purity_study_selection_axis_cuts = [
    Cut(
        name=f"high_purity_study_{_selection}",
        params={"require_high_purity": _require_high_purity},
        function=_high_purity_study_selection,
        collection="HighPurityStudyTrack",
    )
    for _selection, _require_high_purity in (
        ("before", False),
        ("pass", True),
    )
]
high_purity_study_layer_axis_cuts = {
    _layer: Cut(
        name=f"high_purity_study_layer_{_layer}",
        params={"layer": _layer},
        function=_high_purity_study_layer,
        collection="HighPurityStudyTrack",
    )
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins")
}

golden_json_lumi = Cut(
    name="golden_json_lumi",
    params={},
    function=_golden_json_lumi,
)

event_flags = Cut(
    name="event_flags",
    params={},
    function=_event_flags,
)

jet_veto_map = Cut(
    name="jet_veto_map",
    params={},
    function=_jet_veto_map,
)


def _jet_jec_sanity(events, params, **kwargs):
    # JME Run 3 L2Relative issue: rare jets (mostly HF) get a JEC factor > 10 (rawFactor > 0.9) and an absurd pT.
    # Veto the event rather than drop the jet, since the Type-1 MET has already been built from it. Evaluated
    # after the calibrators, so it checks the recalibrated jets (and CorrT1METJet when the METCalibrator runs).
    mask = ak.all(events.Jet.rawFactor <= params["max_raw_factor"], axis=1)
    if "CorrT1METJet" in events.fields and "rawFactor" in events.CorrT1METJet.fields:
        mask = mask & ak.all(events.CorrT1METJet.rawFactor <= params["max_raw_factor"], axis=1)
    return mask


jet_jec_sanity = Cut(
    name="jet_jec_sanity",
    params={"max_raw_factor": 0.9},
    function=_jet_jec_sanity,
)

def _has_met_trigger_efficiency_denominator(events, params, **kwargs):
    return events.METTriggerEfficiency["denominator"]


has_met_trigger_efficiency_denominator = Cut(
    name="has_met_trigger_efficiency_denominator",
    params={},
    function=_has_met_trigger_efficiency_denominator,
)


def _make_signal_trigger_turnon_cut(layer):
    def _has_denominator(events, params, **kwargs):
        return events.SignalTriggerTurnOn[layer]

    return Cut(name=f"signal_trigger_turnon_denominator_{layer}", params={}, function=_has_denominator)


# signal_trigger_turnon mode: legacy GrandOrDenominatorTrk per layer bin (selections.signal_trigger_turnon_denominator)
signal_trigger_turnon_denominator_cuts = {
    layer: _make_signal_trigger_turnon_cut(layer) for layer in ("NLayers4", "NLayers5", "NLayers6plus")
}


def _has_isr_zmumu(events, params, **kwargs):
    return events.ISRZMuMu["pass"]


has_isr_zmumu = Cut(
    name="has_isr_zmumu",
    params={},
    function=_has_isr_zmumu,
)


def _has_isr_zmumu_jet(events, params, **kwargs):
    # legacy ZtoMuMuISRStudy (SignalSystematicSelections.py): ZtoMuMu plus the BasicSelection jet cuts --
    # leading jet pT > 110, |eta| < 2.4, tightLepVeto, dijet dphi < 2.5, dphi(leading jet, MET-no-mu) > 0.5 --
    # without the MET requirement (MET-no-mu ~ pT(mumu) here). The analysis's own basic-selection chain.
    jets = search_event_cutflow_masks(events.AnalysisEvent, met_min=-1.0)["event_jetMetDphi0p5"]
    return events.ISRZMuMu["pass"] & jets


has_isr_zmumu_jet = Cut(
    name="has_isr_zmumu_jet",
    params={},
    function=_has_isr_zmumu_jet,
)


single_muon_hlt = Cut(
    name="single_muon_hlt",
    params={"paths": ("IsoMu24",)},
    function=_single_muon_hlt,
)

muon_tau_hlt = Cut(
    name="muon_tau_hlt",
    params={},
    function=_tau_cross_hlt,
)

tau_trigger_probability_hlt = Cut(
    name="tau_trigger_probability_hlt",
    params={},
    function=_tau_trigger_probability_hlt,
)

single_electron_hlt = Cut(
    name="single_electron_hlt",
    params={
        "paths": (
            "Ele32_WPTight_Gsf",
            "Ele32_WPTight_Gsf_L1DoubleEG",
            "Ele32_WPTight_Gsf_DoubleL1EG",
        )
    },
    function=_single_electron_hlt,
)

z_sideband_skim_cuts = {
    control: Cut(
        name=f"{control}_combined_layer_sideband_skim",
        params={"control": control},
        function=_z_sideband_skim,
    )
    for control in ("zmumu", "zee")
}

met_hlt = Cut(
    name="met_hlt",
    params={
        "paths": (
            "MET105_IsoTrk50",
            "MET120_IsoTrk50",
            "PFMET105_IsoTrk50",
            "PFMET120_PFMHT120_IDTight",
            "PFMET130_PFMHT130_IDTight",
            "PFMET140_PFMHT140_IDTight",
            "PFMET120_PFMHT120_IDTight_PFHT60",
            "PFMETNoMu110_PFMHTNoMu110_IDTight_FilterHF",
            "PFMETNoMu120_PFMHTNoMu120_IDTight_FilterHF",
            "PFMETNoMu130_PFMHTNoMu130_IDTight_FilterHF",
            "PFMETNoMu140_PFMHTNoMu140_IDTight_FilterHF",
            "PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60",
            "PFMETNoMu120_PFMHTNoMu120_IDTight",
            "PFMETNoMu130_PFMHTNoMu130_IDTight",
            "PFMETNoMu140_PFMHTNoMu140_IDTight",
            "PFMET250_HBHECleaned",
            "PFMET300_HBHECleaned",
        )
    },
    function=_met_hlt,
)


def _mc_closure_skim(events, params, year, sample=None, **kwargs):
    """Loose raw-Nano skim for the background-MC closure tests (category mode mc_closure_skim).

    The OR of every trigger preselection the fake-track and lepton-background modes apply to MC: the signal MET
    trigger OR (basic selection), IsoMu24 and Ele32 (Z controls, lepton tag-and-probe, single-lepton controls)
    and the year's mu+tau cross trigger (tau trigger probability). No offline requirement, so the skim stays
    loose under every later object calibration and variation. W->lnu keeps only the MET trigger OR: its
    single-lepton-triggered events enter none of the closure tests (the lepton closure uses ttbar; the Z controls
    get nothing from W) and would be ~0.75 TB of the ~4 TB skim.
    """
    met = _hlt_or(events, met_hlt.params["paths"])
    if sample == "MC_WtoLNu":
        return met
    return (
        met
        | _hlt_or(events, single_muon_hlt.params["paths"])
        | _hlt_or(events, single_electron_hlt.params["paths"])
        | _hlt_or(events, (tau_cross_trigger_for_year(year),))
    )


mc_closure_skim_cut = Cut(name="mc_closure_skim", params={}, function=_mc_closure_skim)


def _lepton_closure_met_only(events, params, **kwargs):
    return events.AnalysisEvent.METNoMu_pt >= params["met_min"]


# Lepton MC closure: the basic selection with every jet requirement removed (MET-no-mu >= 120 GeV only).
lepton_closure_met_only_selection = Cut(
    name="lepton_closure_met_only", params={"met_min": 120.0}, function=_lepton_closure_met_only
)

# Missing-hits correction control regions (legacy MuonCtrlSelection and
# HitsSystematicsCtrlSelection), built in the missing_hits_control mode.
has_missing_hits_muon_ctrl_track = Cut(
    name="has_missing_hits_muon_ctrl_track",
    params={"field": "nMissingHitsMuonCtrlTrack", "minimum": 1},
    function=_has_count,
)

has_missing_hits_ctrl_track_no_inner_middle = Cut(
    name="has_missing_hits_ctrl_track_no_inner_middle",
    params={"field": "nMissingHitsCtrlTrackNoInnerMiddle", "minimum": 1},
    function=_has_count,
)

has_muon_tag = Cut(
    name="has_muon_tag",
    params={"field": "nMuonTag", "minimum": 1},
    function=_has_count,
)

has_muon_veto_probe_track = Cut(
    name="has_muon_veto_probe_track",
    params={"field": "nMuonVetoProbeTrack", "minimum": 1},
    function=_has_count,
)

has_muon_veto_tag_probe_pair = Cut(
    name="has_muon_veto_tag_probe_pair",
    params={"field": "nMuonVetoTagProbePair", "minimum": 1},
    function=_has_count,
)

has_muon_veto_os_pair = Cut(
    name="has_muon_veto_os_pair",
    params={"field": "nMuonVetoTagProbePairOS", "minimum": 1},
    function=_has_count,
)

has_muon_veto_os_mass10_pair = Cut(
    name="has_muon_veto_os_mass10_pair",
    params={"field": "nMuonVetoTagProbePairOSMass10", "minimum": 1},
    function=_has_count,
)

has_muon_veto_ss_pair = Cut(
    name="has_muon_veto_ss_pair",
    params={"field": "nMuonVetoTagProbePairSS", "minimum": 1},
    function=_has_count,
)

has_muon_veto_ss_mass10_pair = Cut(
    name="has_muon_veto_ss_mass10_pair",
    params={"field": "nMuonVetoTagProbePairSSMass10", "minimum": 1},
    function=_has_count,
)

has_muon_veto_zwindow_pair = Cut(
    name="has_muon_veto_zwindow_pair",
    params={"field": "nMuonVetoTagProbePairZWindow", "minimum": 1},
    function=_has_count,
)

has_muon_veto_zwindow_pass_pair = Cut(
    name="has_muon_veto_zwindow_pass_pair",
    params={"field": "nMuonVetoTagProbePairZWindowPass", "minimum": 1},
    function=_has_count,
)

has_muon_veto_zwindow_fail_pair = Cut(
    name="has_muon_veto_zwindow_fail_pair",
    params={"field": "nMuonVetoTagProbePairZWindowFail", "minimum": 1},
    function=_has_count,
)

has_muon_pveto_zwindow_pass_pair = Cut(
    name="has_muon_pveto_zwindow_pass_pair",
    params={"field": "nMuonPVetoTagProbePairZWindowPass", "minimum": 1},
    function=_has_count,
)

has_muon_veto_ss_zwindow_pair = Cut(
    name="has_muon_veto_ss_zwindow_pair",
    params={"field": "nMuonVetoTagProbePairSSZWindow", "minimum": 1},
    function=_has_count,
)

has_muon_veto_ss_zwindow_pass_pair = Cut(
    name="has_muon_veto_ss_zwindow_pass_pair",
    params={"field": "nMuonVetoTagProbePairSSZWindowPass", "minimum": 1},
    function=_has_count,
)

has_muon_veto_ss_zwindow_fail_pair = Cut(
    name="has_muon_veto_ss_zwindow_fail_pair",
    params={"field": "nMuonVetoTagProbePairSSZWindowFail", "minimum": 1},
    function=_has_count,
)

has_muon_pveto_ss_zwindow_pass_pair = Cut(
    name="has_muon_pveto_ss_zwindow_pass_pair",
    params={"field": "nMuonPVetoTagProbePairSSZWindowPass", "minimum": 1},
    function=_has_count,
)

muon_pveto_layer_cuts = {}
for layer in PVETO_LAYERS:
    muon_pveto_layer_cuts[f"muon_veto_zwindow_{layer}"] = Cut(
        name=f"has_muon_veto_zwindow_pair_{layer}",
        params={"field": f"nMuonVetoTagProbePairZWindow_{layer}", "minimum": 1},
        function=_has_count,
    )
    muon_pveto_layer_cuts[f"muon_pveto_zwindow_pass_{layer}"] = Cut(
        name=f"has_muon_pveto_zwindow_pass_pair_{layer}",
        params={"field": f"nMuonPVetoTagProbePairZWindowPass_{layer}", "minimum": 1},
        function=_has_count,
    )
    muon_pveto_layer_cuts[f"muon_veto_ss_zwindow_{layer}"] = Cut(
        name=f"has_muon_veto_ss_zwindow_pair_{layer}",
        params={"field": f"nMuonVetoTagProbePairSSZWindow_{layer}", "minimum": 1},
        function=_has_count,
    )
    muon_pveto_layer_cuts[f"muon_pveto_ss_zwindow_pass_{layer}"] = Cut(
        name=f"has_muon_pveto_ss_zwindow_pass_pair_{layer}",
        params={"field": f"nMuonPVetoTagProbePairSSZWindowPass_{layer}", "minimum": 1},
        function=_has_count,
    )


def _make_count_cut(name, field):
    return Cut(
        name=f"has_{name}",
        params={"field": field, "minimum": 1},
        function=_has_count,
    )


lepton_pveto_cuts = {
    "electron_veto_tag": _make_count_cut("electron_veto_tag", "nElectronTag"),
    "electron_veto_probe": _make_count_cut(
        "electron_veto_probe", "nElectronVetoProbeTrack"
    ),
    "electron_veto_pair": _make_count_cut(
        "electron_veto_pair", "nElectronTagProbePair"
    ),
    "electron_veto_zwindow": _make_count_cut(
        "electron_veto_zwindow", "nElectronTagProbePairOSMassWindow"
    ),
    "electron_pveto_zwindow_pass": _make_count_cut(
        "electron_pveto_zwindow_pass", "nElectronPVetoTagProbePairMassWindowPass"
    ),
    "electron_veto_ss_zwindow": _make_count_cut(
        "electron_veto_ss_zwindow", "nElectronTagProbePairSSMassWindow"
    ),
    "electron_pveto_ss_zwindow_pass": _make_count_cut(
        "electron_pveto_ss_zwindow_pass",
        "nElectronPVetoTagProbePairSSMassWindowPass",
    ),
    "tau_mu_veto_tag": _make_count_cut("tau_mu_veto_tag", "nMuonLowMTTag"),
    "tau_mu_veto_probe": _make_count_cut("tau_mu_veto_probe", "nTauVetoProbeTrack"),
    "tau_mu_veto_pair": _make_count_cut("tau_mu_veto_pair", "nTauMuTagProbePair"),
    "tau_mu_veto_masswindow": _make_count_cut(
        "tau_mu_veto_masswindow", "nTauMuTagProbePairOSMassWindow"
    ),
    "tau_mu_pveto_masswindow_pass": _make_count_cut(
        "tau_mu_pveto_masswindow_pass", "nTauMuPVetoTagProbePairMassWindowPass"
    ),
    "tau_mu_veto_ss_masswindow": _make_count_cut(
        "tau_mu_veto_ss_masswindow", "nTauMuTagProbePairSSMassWindow"
    ),
    "tau_mu_pveto_ss_masswindow_pass": _make_count_cut(
        "tau_mu_pveto_ss_masswindow_pass",
        "nTauMuPVetoTagProbePairSSMassWindowPass",
    ),
    "tau_ele_veto_tag": _make_count_cut("tau_ele_veto_tag", "nElectronLowMTTag"),
    "tau_ele_veto_probe": _make_count_cut("tau_ele_veto_probe", "nTauVetoProbeTrack"),
    "tau_ele_veto_pair": _make_count_cut("tau_ele_veto_pair", "nTauEleTagProbePair"),
    "tau_ele_veto_masswindow": _make_count_cut(
        "tau_ele_veto_masswindow", "nTauEleTagProbePairOSMassWindow"
    ),
    "tau_ele_pveto_masswindow_pass": _make_count_cut(
        "tau_ele_pveto_masswindow_pass", "nTauElePVetoTagProbePairMassWindowPass"
    ),
    "tau_ele_veto_ss_masswindow": _make_count_cut(
        "tau_ele_veto_ss_masswindow", "nTauEleTagProbePairSSMassWindow"
    ),
    "tau_ele_pveto_ss_masswindow_pass": _make_count_cut(
        "tau_ele_pveto_ss_masswindow_pass",
        "nTauElePVetoTagProbePairSSMassWindowPass",
    ),
}

fake_track_cuts = {
    "fake_basic3hits_d0_signal": _make_count_cut(
        "fake_basic3hits_d0_signal",
        "nFakeBasic3HitsD0Signal",
    ),
    "fake_basic3hits_d0_sideband": _make_count_cut(
        "fake_basic3hits_d0_sideband",
        "nFakeBasic3HitsD0Sideband",
    ),
    "fake_zmumu_control": _make_count_cut(
        "fake_zmumu_control",
        "nFakeZMuMuControl",
    ),
    "fake_zee_control": _make_count_cut(
        "fake_zee_control",
        "nFakeZeeControl",
    ),
}

# DISAPPTRKS_FAKE_TRIGMATCH_STUDY: Z-control counts with/without the tag trigger-object match (selected in config.py).
fake_trigmatch_study_cuts = {}
for _ctrl in ("zmumu", "zee"):
    for _variant in ("match", "nomatch"):
        _name = f"fake_{_ctrl}_tm_{_variant}_control"
        fake_trigmatch_study_cuts[_name] = _make_count_cut(_name, f"nFakeTM_{_ctrl}_{_variant}_control")
        for _region in ("core", "sb"):
            for _layer in PVETO_LAYERS:
                _name = f"fake_{_ctrl}_tm_{_variant}_{_region}_{_layer}"
                fake_trigmatch_study_cuts[_name] = _make_count_cut(
                    _name, f"nFakeTM_{_ctrl}_{_variant}_{_region}_{_layer}"
                )

for layer in (*PVETO_LAYERS, "combinedBins"):
    fake_track_cuts[f"fake_control_{layer}"] = _make_count_cut(
        f"fake_control_{layer}",
        f"nFakeControl_{layer}",
    )
    fake_track_cuts[f"fake_zmumu_sideband_{layer}"] = _make_count_cut(
        f"fake_zmumu_sideband_{layer}",
        f"nFakeZMuMuSideband_{layer}",
    )
    fake_track_cuts[f"fake_zee_sideband_{layer}"] = _make_count_cut(
        f"fake_zee_sideband_{layer}",
        f"nFakeZeeSideband_{layer}",
    )
    # Signal-region-only fake estimate: Z-control events with >= 1 disappearing track at |d0| < 0.02 cm.
    fake_track_cuts[f"fake_zmumu_signal_{layer}"] = _make_count_cut(
        f"fake_zmumu_signal_{layer}",
        f"nFakeZMuMuSignal_{layer}",
    )
    fake_track_cuts[f"fake_zee_signal_{layer}"] = _make_count_cut(
        f"fake_zee_signal_{layer}",
        f"nFakeZeeSignal_{layer}",
    )

for layer in PVETO_LAYERS:
    lepton_pveto_cuts[f"electron_veto_zwindow_{layer}"] = _make_count_cut(
        f"electron_veto_zwindow_{layer}",
        f"nElectronTagProbePairMassWindow_{layer}",
    )
    lepton_pveto_cuts[f"electron_pveto_zwindow_pass_{layer}"] = _make_count_cut(
        f"electron_pveto_zwindow_pass_{layer}",
        f"nElectronPVetoTagProbePairMassWindowPass_{layer}",
    )
    lepton_pveto_cuts[f"electron_veto_ss_zwindow_{layer}"] = _make_count_cut(
        f"electron_veto_ss_zwindow_{layer}",
        f"nElectronTagProbePairSSMassWindow_{layer}",
    )
    lepton_pveto_cuts[f"electron_pveto_ss_zwindow_pass_{layer}"] = _make_count_cut(
        f"electron_pveto_ss_zwindow_pass_{layer}",
        f"nElectronPVetoTagProbePairSSMassWindowPass_{layer}",
    )
    for tau_prefix, field_prefix, category_prefix in (
        ("tau_mu", "TauMu", "tau_mu"),
        ("tau_ele", "TauEle", "tau_ele"),
    ):
        lepton_pveto_cuts[f"{category_prefix}_veto_masswindow_{layer}"] = _make_count_cut(
            f"{category_prefix}_veto_masswindow_{layer}",
            f"n{field_prefix}TagProbePairMassWindow_{layer}",
        )
        lepton_pveto_cuts[f"{category_prefix}_pveto_masswindow_pass_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_pveto_masswindow_pass_{layer}",
                f"n{field_prefix}PVetoTagProbePairMassWindowPass_{layer}",
            )
        )
        lepton_pveto_cuts[f"{category_prefix}_veto_ss_masswindow_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_veto_ss_masswindow_{layer}",
                f"n{field_prefix}TagProbePairSSMassWindow_{layer}",
            )
        )
        lepton_pveto_cuts[f"{category_prefix}_pveto_ss_masswindow_pass_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_pveto_ss_masswindow_pass_{layer}",
                f"n{field_prefix}PVetoTagProbePairSSMassWindowPass_{layer}",
            )
        )

lepton_background_cuts = {}
for layer in (*PVETO_LAYERS, "combinedBins"):
    for category_prefix, field_prefix in (
        ("muon", "Muon"),
        ("electron", "Electron"),
        ("tau_control", "Tau"),
        ("tau_mu", "TauMu"),
        ("tau_ele", "TauEle"),
    ):
        lepton_background_cuts[f"{category_prefix}_background_control_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_background_control_{layer}",
                f"n{field_prefix}BackgroundControl_{layer}",
            )
        )
        lepton_background_cuts[f"{category_prefix}_background_offline_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_background_offline_{layer}",
                f"n{field_prefix}BackgroundOffline_{layer}",
            )
        )
        lepton_background_cuts[f"{category_prefix}_background_trigger_{layer}"] = (
            _make_count_cut(
                f"{category_prefix}_background_trigger_{layer}",
                f"n{field_prefix}BackgroundTrigger_{layer}",
            )
        )

search_kinematics = Cut(
    name="search_kinematics",
    params={
        "met_min": 120.0,
        "jet_pt_min": 110.0,
        "jet_eta_max": 2.4,
        "jet_met_dphi_min": 0.5,
        "dijet_dphi_max": 2.5,
    },
    function=_search_kinematics,
)

# Defining the basic selection from the AN. The MET triggers are applied
# as preselections which is why they do not show up here.
def _basic_no_angular(events, params, **kwargs):
    # Basic selection up to the leading-jet tight ID, i.e. without the max|dphi(jet,jet)| and
    # |dphi(leading jet, MET-no-mu)| requirements (AN-18-311 Fig. 14, DISAPPTRKS_ANGULAR_HISTOGRAMS).
    return search_event_cutflow_masks(events.AnalysisEvent)["event_leadingJetTightLepVeto"]


basic_no_angular_selection = Cut(
    name="basic_no_angular",
    params={},
    function=_basic_no_angular,
)


basic_event_selection = Cut(
    name="basic_event_selection",
    params={
        "met_min": 120.0,
        "jet_pt_min": 110.0,
        "jet_eta_max": 2.4,
        "dijet_dphi_max": 2.5,
        "jet_met_dphi_min": 0.5,
    },
    function=_search_kinematics,
)

basic_selection = basic_event_selection
isolated_track_selection = Cut(
    name="isolated_track_selection",
    params={"field": "nIsoTrackIsolated", "minimum": 1},
    function=_has_count,
)
candidate_track_selection = Cut(
    name="candidate_track_selection",
    params={"field": "nIsoTrackCandidate", "minimum": 1},
    function=_has_count,
)
disappearing_track_selection = has_disappearing_track

search_diagnostic_cuts = {
    field: Cut(
        name=field,
        params={"field": field},
        function=_search_diagnostic,
    )
    for field in SEARCH_DIAGNOSTIC_FIELDS
}

tau_background_diagnostic_cuts = {
    field: Cut(
        name=f"tau_background_diag_{field}",
        params={"field": field},
        function=_tau_background_diagnostic,
    )
    for field in TAU_BACKGROUND_DIAGNOSTIC_FIELDS
}

fake_track_diagnostic_cuts = {
    field: Cut(
        name=f"fake_track_diag_{field}",
        params={"field": field},
        function=_fake_track_diagnostic,
    )
    for field in FAKE_TRACK_DIAGNOSTIC_FIELDS
}

fake_z_control_diagnostic_cuts = {
    f"{mode}_{field}": Cut(
        name=f"fake_{mode}_diag_{field}",
        params={"collection": collection, "field": field},
        function=_fake_z_control_diagnostic,
    )
    for mode, collection, fields in (
        ("zmumu", "FakeZMuMuDiag", FAKE_ZMUMU_DIAGNOSTIC_FIELDS),
        ("zee", "FakeZeeDiag", FAKE_ZEE_DIAGNOSTIC_FIELDS),
    )
    for field in fields
}

muon_table16_cuts = {
    field: Cut(
        name=f"muon_table16_{field}",
        params={"field": field},
        function=_muon_table16_diagnostic,
    )
    for field in MUON_TABLE16_FIELDS
}

electron_pveto_diagnostic_cuts = {
    field: Cut(
        name=f"electron_pveto_diag_{field}",
        params={"field": field},
        function=_electron_pveto_diagnostic,
    )
    for field in ELECTRON_PVETO_DIAGNOSTIC_FIELDS
}

tau_pveto_diagnostic_cuts = {
    f"{mode}_{field}": Cut(
        name=f"{mode}_pveto_diag_{field}",
        params={"collection": collection, "field": field},
        function=_tau_pveto_diagnostic,
    )
    for mode, collection in (
        ("tau_mu", "TauMuPVetoDiag"),
        ("tau_ele", "TauElePVetoDiag"),
    )
    for field in TAU_PVETO_DIAGNOSTIC_FIELDS
}
