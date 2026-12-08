"""Minimal PocketCoffea configuration for local custom-NanoAOD validation.

Run from this directory after installing this package and the sibling
PocketCoffea checkout.
"""

from __future__ import annotations

import os
import json
from pathlib import Path

import cloudpickle
from omegaconf import OmegaConf

import disapptrks
import disapptrks.selections as disapptrks_selections

from pocket_coffea.parameters import defaults
from pocket_coffea.parameters.cuts import passthrough
from pocket_coffea.lib.categorization import (
    CartesianSelection,
    MultiCut,
    StandardSelection,
)
from pocket_coffea.lib.columns_manager import ColOut
from pocket_coffea.lib.hist_manager import Axis, HistConf
from pocket_coffea.lib.weights.common import common_weights
from pocket_coffea.utils.configurator import Configurator

import cuts
import higgsino_weights
import isr_weights
import met_trigger_weights
import pileup_weights
import workflow
from cuts import (
    event_flags,
    basic_event_selection,
    candidate_track_selection,
    disappearing_track_selection,
    isolated_track_selection,
    electron_pveto_diagnostic_cuts,
    fake_track_cuts,
    fake_trigmatch_study_cuts,
    golden_json_lumi,
    has_disappearing_track,
    has_high_purity_disappearing_track,
    high_purity_study_layer_axis_cuts,
    high_purity_study_selection_axis_cuts,
    jet_veto_map,
    jet_jec_sanity,
    lepton_background_cuts,
    lepton_pveto_cuts,
    met_hlt,
    muon_tau_hlt,
    muon_table16_cuts,
    muon_pveto_layer_cuts,
    EVENT_DIAGNOSTIC_FIELDS,
    fake_track_diagnostic_cuts,
    fake_z_control_diagnostic_cuts,
    search_diagnostic_cuts,
    tau_background_diagnostic_cuts,
    search_kinematics,
    SIGNAL_ACCEPTANCE_CARTESIAN_FIELDS,
    signal_acceptance_common_cutflow_cuts,
    signal_acceptance_layer_axis_cuts,
    signal_acceptance_layer_entry_cuts,
    signal_acceptance_layer_cuts,
    signal_acceptance_stage_cuts,
    staged_search_layer_cuts,
    signal_acceptance_variant_axis_cuts,
    single_electron_hlt,
    single_muon_hlt,
    tau_trigger_probability_hlt,
    tau_pveto_diagnostic_cuts,
    z_sideband_skim_cuts,
    z_control_skim_cuts,
    mc_closure_skim_cut,
)
from cuts import (
    has_isr_zmumu,
    has_isr_zmumu_jet,
    has_met_trigger_efficiency_denominator,
    signal_trigger_turnon_denominator_cuts,
    has_missing_hits_ctrl_track_no_inner_middle,
    has_missing_hits_muon_ctrl_track,
    has_muon_veto_os_mass10_pair,
    has_muon_veto_os_pair,
    has_muon_pveto_ss_zwindow_pass_pair,
    has_muon_pveto_zwindow_pass_pair,
    has_muon_veto_ss_mass10_pair,
    has_muon_veto_ss_pair,
    has_muon_tag,
    has_muon_veto_probe_track,
    has_muon_veto_tag_probe_pair,
    has_muon_veto_ss_zwindow_fail_pair,
    has_muon_veto_ss_zwindow_pair,
    has_muon_veto_ss_zwindow_pass_pair,
    has_muon_veto_zwindow_fail_pair,
    has_muon_veto_zwindow_pair,
    has_muon_veto_zwindow_pass_pair,
)
from workflow import DisappTrksProcessor

cloudpickle.register_pickle_by_value(cuts)
cloudpickle.register_pickle_by_value(pileup_weights)
cloudpickle.register_pickle_by_value(isr_weights)
cloudpickle.register_pickle_by_value(higgsino_weights)
cloudpickle.register_pickle_by_value(met_trigger_weights)
cloudpickle.register_pickle_by_value(workflow)
# Dask workers can run in a slightly different import context inside the LPC
# container. Ship local analysis modules by value instead of requiring workers
# to import them from the same filesystem path.
cloudpickle.register_pickle_by_value(disapptrks)
cloudpickle.register_pickle_by_value(disapptrks_selections)

localdir = os.path.dirname(os.path.abspath(__file__))


def _local_golden_json_path_for_config(year: str) -> Path | None:
    filenames = [
        f"Cert_Collisions{year}_Golden.json",
    ]
    if year == "2026":
        filenames.extend(
            [
                "Collisions26_MLEnhancedGolden_Latest.json",
                "Cert_Collisions2026_Golden.json",
            ]
        )

    search_dirs = []
    env_dir = os.environ.get("DISAPPTRKS_GOLDEN_JSON_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(Path(localdir) / "data" / "golden_jsons")
    try:
        cwd = Path.cwd()
    except OSError:
        cwd = None
    if cwd is not None:
        search_dirs.append(cwd / "data" / "golden_jsons")
        search_dirs.append(cwd / "golden_jsons")

    for directory in search_dirs:
        candidates = [directory / filename for filename in filenames]
        if year == "2026":
            candidates.extend(sorted(directory.glob("Collisions26*Golden*.json")))
        candidates.extend(sorted(directory.glob(f"Cert_Collisions{year}*_Golden.json")))
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
    return None


def _install_embedded_golden_json(year: str, params) -> None:
    path = _local_golden_json_path_for_config(year)
    if path is None:
        return

    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)

    cuts.GOLDEN_JSON_PAYLOADS[year] = payload
    workflow.GOLDEN_JSON_PAYLOADS[year] = payload
    try:
        params.lumi.goldenJSON[year] = str(path)
    except Exception:
        try:
            params["lumi"]["goldenJSON"][year] = str(path)
        except Exception:
            pass


def _install_cvmfs_resolver_fallback():
    """Let PocketCoffea load defaults on workers without cms-griddata CVMFS.

    PocketCoffea's default resolver inspects
    ``/cvmfs/cms-griddata.cern.ch/cat/metadata`` while building the analysis
    parameters.  Some OSU Condor workers do not mount that path.  For this
    analysis we only need the Run-3 JME jet-veto-map payloads, which are
    transferred with the job into ``data/jet_veto_maps``.  This fallback keeps
    parameter resolution alive in that environment while preserving the normal
    PocketCoffea behavior anywhere CVMFS is available.
    """

    original_setup = defaults.setup_cvmfs_resolver
    metadata_root = Path("/cvmfs/cms-griddata.cern.ch/cat/metadata")

    def setup_cvmfs_resolver(group_tags=None):
        if metadata_root.exists():
            return original_setup(group_tags)

        def cvmfs_path_resolver(period: str, group: str, file: str, tag=None) -> str:
            if group == "JME" and file == "jetvetomaps.json.gz":
                search_dirs = []
                env_dir = os.environ.get("DISAPPTRKS_JET_VETO_MAP_DIR")
                if env_dir:
                    search_dirs.append(Path(env_dir))
                search_dirs.append(Path(localdir) / "data" / "jet_veto_maps")
                search_dirs.append(Path.cwd() / "data" / "jet_veto_maps")
                search_dirs.append(Path.cwd() / "jet_veto_maps")

                for directory in search_dirs:
                    candidates = [
                        directory / f"{period}_jetvetomaps.json.gz",
                        directory / period / "jetvetomaps.json.gz",
                    ]
                    for candidate in candidates:
                        if candidate.exists():
                            return str(candidate)

            resolved_tag = tag
            if resolved_tag is None and group_tags and group in group_tags:
                resolved_tag = group_tags[group].get(period)
            if resolved_tag is None:
                resolved_tag = "latest"
            return str(metadata_root / group / period / resolved_tag / file)

        OmegaConf.register_new_resolver("cvmfs", cvmfs_path_resolver, replace=True)

    defaults.setup_cvmfs_resolver = setup_cvmfs_resolver


_install_cvmfs_resolver_fallback()
parameters = defaults.get_default_parameters()
for _golden_json_year in ("2022", "2023", "2024", "2025", "2026"):
    _install_embedded_golden_json(_golden_json_year, parameters)
cloudpickle.register_pickle_by_value(cuts)
cloudpickle.register_pickle_by_value(workflow)
dataset_json = os.environ.get(
    "DISAPPTRKS_DATASET_JSON",
    f"{localdir}/datasets/local_2024F_muon.json",
)
dataset_json = workflow.resolve_dataset_json(dataset_json, localdir=localdir)


def _unique_dataset_metadata_values(json_path, key):
    try:
        with open(json_path, encoding="utf-8") as handle:
            datasets = json.load(handle)
    except OSError:
        return []

    values = {
        dataset.get("metadata", {}).get(key)
        for dataset in datasets.values()
        if dataset.get("metadata", {}).get(key) is not None
    }
    return sorted(values)


def _single_or_none(values):
    return values[0] if len(values) == 1 else None


dataset_sample = os.environ.get("DISAPPTRKS_DATASET_SAMPLE")
if dataset_sample is None:
    dataset_sample = _single_or_none(_unique_dataset_metadata_values(dataset_json, "sample"))

dataset_year = os.environ.get("DISAPPTRKS_DATASET_YEAR")
if dataset_year is None:
    dataset_year = _single_or_none(_unique_dataset_metadata_values(dataset_json, "year"))

dataset_filter = {}
if dataset_sample:
    dataset_filter["samples"] = [dataset_sample]
if dataset_year:
    dataset_filter["year"] = [dataset_year]
enable_search_diagnostics = os.environ.get(
    "DISAPPTRKS_ENABLE_SEARCH_DIAGNOSTICS", ""
).lower() in ("1", "true", "yes", "on")
enable_lepton_background_categories = os.environ.get(
    "DISAPPTRKS_ENABLE_LEPTON_BACKGROUND_CATEGORIES", ""
).lower() in ("1", "true", "yes", "on")
enable_pveto_diagnostics = os.environ.get(
    "DISAPPTRKS_ENABLE_PVETO_DIAGNOSTICS", ""
).lower() in ("1", "true", "yes", "on")
category_mode = os.environ.get("DISAPPTRKS_CATEGORY_MODE", "muon_pveto")
fake_track_control_mode = os.environ.get("DISAPPTRKS_FAKE_TRACK_CONTROL", "basic").lower()
high_purity_study_layers = tuple(
    item.strip()
    for item in os.environ.get("DISAPPTRKS_HIGH_PURITY_STUDY_LAYERS", "NLayers4").split(",")
    if item.strip()
)
if any(layer not in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins") for layer in high_purity_study_layers):
    raise ValueError("DISAPPTRKS_HIGH_PURITY_STUDY_LAYERS contains an unknown layer bin")
enable_fake_sideband_histograms = os.environ.get(
    "DISAPPTRKS_ENABLE_FAKE_SIDEBAND_HISTOGRAMS", "1"
).lower() in ("1", "true", "yes", "on")
# Fake-track d0 transfer-factor study: |d0| x |eta| (fine |d0| < 0.02 cm) and |d0| x
# tracking iteration for the Z-control NLayers4 fit tracks, and |d0| x |eta| for the
# basic-selection NLayers4 d0-sideband tracks (sideband only).  Off by default.
enable_fake_d0_eta_study = os.environ.get(
    "DISAPPTRKS_FAKE_D0_ETA_STUDY", "0"
).lower() in ("1", "true", "yes", "on")
# E_calo systematic study (2026-12-01): Z->mumu control probe tracks without the E_calo cut (fake_tracks, zmumu).
enable_ecalo_study = os.environ.get(
    "DISAPPTRKS_ECALO_STUDY", "0"
).lower() in ("1", "true", "yes", "on")
# E_calo cutflow study (2026-12-02): where the Z->mumu E_calo probe count/efficiency departs from the legacy one
# (workflow._ecalo_cutflow_tracks_for_control; fake_tracks, zmumu).
enable_ecalo_cutflow = os.environ.get(
    "DISAPPTRKS_ECALO_CUTFLOW", "0"
).lower() in ("1", "true", "yes", "on")
# Lepton-veto SF, data side (W3, 2026-12-01): loose-veto probe counts in muon_pveto / electron_pveto
# (workflow._store_w3_veto_sf_counts).
enable_w3_veto_sf_data = os.environ.get(
    "DISAPPTRKS_W3_VETO_SF_DATA", "0"
).lower() in ("1", "true", "yes", "on")
# AN figures (2026-12-02), both opt-in.
# DISAPPTRKS_PVETO_KS_HISTOGRAMS=1 (muon/electron/tau_mu/tau_ele _pveto): legacy P_veto KS checks (AN-18-311 Figs.
#   23-26). Per layer, OS and SS, for all tag-probe pairs and for pairs whose probe passes the lepton veto: probe-track
#   pT of the pairs in the Z window, and tag-probe mass of all pairs before the window.
enable_pveto_ks_histograms = os.environ.get(
    "DISAPPTRKS_PVETO_KS_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
# DISAPPTRKS_SCALED_MET_HISTOGRAMS=1 (electron/tau _pmiss_poffline): legacy "scaled down" lepton-removed MET-no-mu
#   (AN-18-311 Figs. 45-48), the unreconstructed lepton contributing 10 GeV of visible momentum, filled like the
#   nominal BackgroundMetMinusOne histograms so P_offline x P_trigger can be recomputed with it.
enable_scaled_met_histograms = os.environ.get(
    "DISAPPTRKS_SCALED_MET_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
# DISAPPTRKS_TRIGGER_PATH_HISTOGRAMS=1 (met_trigger_efficiency): per-path numerators (AN-18-311 Figs. 68-71), the
#   MET-no-mu of denominator events firing each signal MET path, so each path's efficiency can be formed against the
#   denominator histogram. The two legs of MET105_IsoTrk50 (Fig. 67) are not possible: NanoAOD keeps no hltMET105 or
#   IsoTrk50 filter objects.
enable_trigger_path_histograms = os.environ.get(
    "DISAPPTRKS_TRIGGER_PATH_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
# DISAPPTRKS_ANGULAR_HISTOGRAMS=1 (fake_tracks with DISAPPTRKS_FAKE_TRACK_CONTROL=basic; data, background MC or
#   signal): category basic_no_angular (MET trigger OR + basic selection without the two angular cuts) with
#   max|dphi(jet,jet)| and |dphi(leading jet, MET-no-mu)| (AN-18-311 Fig. 14). met_hlt is in the category itself
#   because fake_tracks mode only skims data on it, so MC would otherwise have no trigger requirement.
enable_angular_histograms = os.environ.get(
    "DISAPPTRKS_ANGULAR_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
# Z-control signed d0 x layer x track selection (candidate / candidate without same-flavor veto / disappearing).
enable_fake_d0_sel_study = os.environ.get(
    "DISAPPTRKS_FAKE_D0_SEL_STUDY", "0"
).lower() in ("1", "true", "yes", "on")
# Fake-track MC closure (background MC only): per layer bin, basic-selection events with >= 1 track passing the
# signal-region-only numerator selection (|d0| < 0.02 cm), all tracks and AN-truth fakes only (no generator particle
# with pT > 10 GeV within dR < 0.1); in the Z controls, the same AN-fake count next to the nominal one.
enable_fake_mc_closure = os.environ.get(
    "DISAPPTRKS_FAKE_MC_CLOSURE", "0"
).lower() in ("1", "true", "yes", "on")
# Lepton-background MC closure (background MC only; Run 2 relaxed selection): control tracks pT > 35 GeV for e/mu,
# no event jet cuts in N_ctrl, no >= 3 missing-outer-hits in the T&P P_veto pass, and in search_region the
# closure_lepton_observed_<flavor>_<layer> categories (generator-flavor-matched relaxed candidate tracks).
enable_lepton_mc_closure = os.environ.get(
    "DISAPPTRKS_LEPTON_MC_CLOSURE", "0"
).lower() in ("1", "true", "yes", "on")
# Z-control counts with/without the tag trigger-object match (event-count categories only).
enable_fake_trigmatch_study = os.environ.get(
    "DISAPPTRKS_FAKE_TRIGMATCH_STUDY", "0"
).lower() in ("1", "true", "yes", "on")
# Per-track column table of the Z-control layer-study tracks (needs DISAPPTRKS_FAKE_D0_ETA_STUDY=1). Off by default.
enable_fake_d0_track_table = enable_fake_d0_eta_study and os.environ.get(
    "DISAPPTRKS_FAKE_D0_TRACK_TABLE", "0"
).lower() in ("1", "true", "yes", "on")
fake_track_require_dedx_cut = os.environ.get(
    "DISAPPTRKS_FAKE_TRACK_REQUIRE_DEDX_CUT", "1"
).lower() in ("1", "true", "yes", "on")
lepton_background_require_dedx_cut = os.environ.get(
    "DISAPPTRKS_LEPTON_BACKGROUND_REQUIRE_DEDX_CUT", "1"
).lower() in ("1", "true", "yes", "on")
# search_region only, opt-in: add disappearing_track_noMissOuter_<layer> categories
# (search selection minus the >= 3 missing-outer-hits cut) with GenChargino lifetime
# and track missingOuterHits columns, for the missing-outer-hits systematic (SYST-08).
search_missing_outer_columns = os.environ.get(
    "DISAPPTRKS_SEARCH_MISSING_OUTER_COLUMNS", "0"
).lower() in ("1", "true", "yes", "on")
# search_region only, opt-in (W3, 2026-11-30): disappearing_track_vetoSF_{loose,loose_any_electron,
# loose_any_muon}_<layer> categories for the lepton-veto SF systematic (legacy
# LeptonVetoScaleFactorSystematic), with GenChargino lifetime columns. Signal MC.
search_lepton_veto_sf = os.environ.get(
    "DISAPPTRKS_SEARCH_LEPTON_VETO_SF", "0"
).lower() in ("1", "true", "yes", "on")
search_require_dedx_cut = os.environ.get(
    "DISAPPTRKS_SEARCH_REQUIRE_DEDX_CUT", "1"
).lower() in ("1", "true", "yes", "on")
# dE/dx max/median working-point scan, opt-in: with the mode's dE/dx cut off, still
# attach the per-track dE/dx summaries and record each selected track's max/median
# (-1 if it has no retained dE/dx hits, which always fails the cut), so any working
# point can be applied offline.  fake_tracks: a max/median axis on the
# DISAPPTRKS_FAKE_D0_ETA_STUDY layer histogram.  search_region: IsoTrackSearch
# max/median and layer-count columns beside DISAPPTRKS_SEARCH_LIFETIME_COLUMNS.
enable_dedx_scan = os.environ.get(
    "DISAPPTRKS_DEDX_SCAN", "0"
).lower() in ("1", "true", "yes", "on")
if enable_dedx_scan and (
    (category_mode == "fake_tracks" and (fake_track_require_dedx_cut or not enable_fake_d0_eta_study))
    or (category_mode == "search_region" and search_require_dedx_cut)
):
    raise ValueError(
        "DISAPPTRKS_DEDX_SCAN=1 needs the dE/dx cut off (DISAPPTRKS_FAKE_TRACK_REQUIRE_DEDX_CUT=0 "
        "with DISAPPTRKS_FAKE_D0_ETA_STUDY=1, or DISAPPTRKS_SEARCH_REQUIRE_DEDX_CUT=0)"
    )
# Max/median dE/dx working point override, opt-in: "C4,C5" replaces the NLayers4/NLayers5 values of
# selections.PROBE_TRACK_DEDX_MAX_OVER_MEDIAN (2.5, 2.5) for every mode that applies the cut (fake-track,
# lepton-background probe/control tracks, search). Applied on the workers in _attach_dedx_track_summary_fields.
dedx_max_over_median_env = os.environ.get("DISAPPTRKS_DEDX_MAX_OVER_MEDIAN", "").strip()
dedx_max_over_median = None
if dedx_max_over_median_env:
    _c4, _c5 = (float(x) for x in dedx_max_over_median_env.split(","))
    dedx_max_over_median = {"NLayers4": _c4, "NLayers5": _c5}
# missing_hits_control only: =0 drops highPurity from the muon control-region
# tracks (cross-check against the legacy selection, which had no highPurity;
# combine with DISAPPTRKS_SEARCH_REQUIRE_DEDX_CUT=0 to also drop dE/dx).
missing_hits_require_high_purity = os.environ.get(
    "DISAPPTRKS_MISSING_HITS_REQUIRE_HIGH_PURITY", "1"
).lower() in ("1", "true", "yes", "on")
# Missing-hits (hit-drop) correction for simulation, opt-in: MC track missing
# middle/outer hits are randomly increased with the fitted per-period
# probabilities (data/missing_hits_corrections/, from
# scripts/fit_missing_hits_corrections.py); data is never touched. The period
# follows the MC campaign year; for 2023D MC standing in for 2024-2026 it
# follows DISAPPTRKS_PILEUP_TARGET_YEAR, or DISAPPTRKS_MISSING_HITS_CORRECTION_PERIOD
# if set. The probabilities are embedded in the parameters (no file transfer).
enable_missing_hits_correction = os.environ.get(
    "DISAPPTRKS_MISSING_HITS_CORRECTION", "0"
).lower() in ("1", "true", "yes", "on")
missing_hits_correction_file = Path(localdir) / "data" / "missing_hits_corrections" / os.environ.get(
    "DISAPPTRKS_MISSING_HITS_CORRECTION_FILE", "hit_drop_probabilities_v1.json"
)
missing_hits_correction = {"enabled": False, "period": None, "probabilities": {}}
if enable_missing_hits_correction:
    missing_hits_correction = {
        "enabled": True,
        "period": os.environ.get("DISAPPTRKS_MISSING_HITS_CORRECTION_PERIOD")
        or os.environ.get("DISAPPTRKS_PILEUP_TARGET_YEAR")
        or None,
        "probabilities": json.loads(missing_hits_correction_file.read_text())["probabilities"],
    }
enable_high_purity_dedx_histograms = os.environ.get(
    "DISAPPTRKS_ENABLE_HIGH_PURITY_DEDX_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
enable_signal_dedx_histograms = os.environ.get(
    "DISAPPTRKS_ENABLE_SIGNAL_DEDX_HISTOGRAMS", "0"
).lower() in ("1", "true", "yes", "on")
signal_dedx_layers = tuple(
    item.strip()
    for item in os.environ.get(
        "DISAPPTRKS_SIGNAL_DEDX_LAYERS",
        "NLayers4,NLayers5,NLayers6plus",
    ).split(",")
    if item.strip()
)
if any(
    layer not in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins")
    for layer in signal_dedx_layers
):
    raise ValueError("DISAPPTRKS_SIGNAL_DEDX_LAYERS contains an unknown layer bin")
if fake_track_control_mode in ("jetmet", "basic_selection"):
    fake_track_control_mode = "basic"
if fake_track_control_mode not in ("basic", "zmumu", "zee"):
    raise ValueError(
        "Unknown DISAPPTRKS_FAKE_TRACK_CONTROL="
        f"{fake_track_control_mode!r}. Expected one of basic, zmumu, zee."
    )
parameters["disapptrks"] = {
    "category_mode": category_mode,
    "fake_track_control": fake_track_control_mode,
    "fake_sideband_histograms": enable_fake_sideband_histograms,
    "fake_track_require_dedx_cut": fake_track_require_dedx_cut,
    "fake_d0_eta_study": enable_fake_d0_eta_study,
    "fake_d0_track_table": enable_fake_d0_track_table,
    "fake_d0_sel_study": enable_fake_d0_sel_study,
    "fake_mc_closure": enable_fake_mc_closure,
    "lepton_mc_closure": enable_lepton_mc_closure,
    "ecalo_study": enable_ecalo_study,
    "ecalo_cutflow": enable_ecalo_cutflow,
    "w3_veto_sf_data": enable_w3_veto_sf_data,
    "pveto_ks_histograms": enable_pveto_ks_histograms,
    "scaled_met_histograms": enable_scaled_met_histograms,
    "trigger_path_histograms": enable_trigger_path_histograms,
    "angular_histograms": enable_angular_histograms,
    "fake_trigmatch_study": enable_fake_trigmatch_study,
    "dedx_scan": enable_dedx_scan,
    "dedx_max_over_median": dedx_max_over_median,
    "lepton_background_require_dedx_cut": lepton_background_require_dedx_cut,
    "search_require_dedx_cut": search_require_dedx_cut,
    "search_missing_outer_columns": search_missing_outer_columns,
    "search_lepton_veto_sf": search_lepton_veto_sf,
    "missing_hits_require_high_purity": missing_hits_require_high_purity,
    "missing_hits_correction": missing_hits_correction,
    "high_purity_study_layers": high_purity_study_layers,
    "high_purity_dedx_histograms": enable_high_purity_dedx_histograms,
    "signal_dedx_histograms": enable_signal_dedx_histograms,
    "signal_dedx_layers": signal_dedx_layers,
    "full_workflow": os.environ.get("DISAPPTRKS_FULL_WORKFLOW", "").lower()
    in ("1", "true", "yes", "on"),
    "full_variables": os.environ.get("DISAPPTRKS_FULL_VARIABLES", "").lower()
    in ("1", "true", "yes", "on"),
    "search_diagnostics": enable_search_diagnostics,
    "pveto_diagnostics": enable_pveto_diagnostics,
    "lepton_background_categories": enable_lepton_background_categories,
    # Read by the processor on the workers, which do not inherit the submit-side environment.
    "puppi_met_no_mu": os.environ.get("DISAPPTRKS_PUPPI_METNOMU", "").lower()
    in ("1", "true", "yes", "on"),
}
data_quality_cuts = [golden_json_lumi, event_flags, jet_veto_map, jet_jec_sanity]


def _skim_cuts_for_mode(mode, sample):
    sample = sample or ""
    if mode in (
        "muon_pveto",
        "tau_mu_pveto",
        "muon_pmiss_poffline",
        "tau_mu_pmiss_poffline",
        "muon_backgrounds",
    ):
        return [single_muon_hlt]
    if mode == "tau_trigger_probability":
        return [tau_trigger_probability_hlt]
    if mode == "tau_pmiss_poffline":
        # N_ctrl/Poffline/Pmiss are measured on the single-muon-triggered
        # baseline, matching the legacy DisappTrks BackgroundEstimation
        # channel actually used for the dissertation's tau estimate
        # (TauTagPt55 -> TauTagSkim.triggers = triggersSingleMu in
        # BackgroundEstimation/python/TauTagProbeSelections.py). The
        # cross-trigger dependence enters separately via tau_trigger_probability's
        # P(tau) = P(cross)/P(single) factor, not by pre-conditioning this
        # control sample on the cross-trigger having fired.
        return [single_muon_hlt]
    if mode in (
        "electron_pveto",
        "tau_ele_pveto",
        "electron_pmiss_poffline",
        "tau_ele_pmiss_poffline",
        "egamma_backgrounds",
    ):
        return [single_electron_hlt]
    if mode == "fiducial_maps":
        if sample == "DATA_Muon":
            return [single_muon_hlt]
        if sample == "DATA_EGamma":
            return [single_electron_hlt]
    if mode in ("fake_tracks", "high_purity_study"):
        if sample == "DATA_Muon":
            return [single_muon_hlt]
        if sample == "DATA_EGamma":
            return [single_electron_hlt]
        if sample in ("DATA_JetMET", "DATA_MET"):
            return [met_hlt]
    if mode in ("signal_acceptance", "search_region", "missing_hits_control"):
        return [met_hlt]
    if mode == "isr_zmumu":
        # data (Muon PD) and every background-MC sample alike
        return [single_muon_hlt]
    if mode == "met_trigger_efficiency":
        # Muon PD data and W->lnu MC (legacy triggersSingleMu)
        return [single_muon_hlt]
    if mode == "signal_trigger_turnon":
        # no trigger: the MET trigger OR is the numerator category's cut
        return []
    return []


_FAKE_D0_STUDY_DXY_EDGES = [round(0.002 * i, 3) for i in range(10)] + [
    round(0.01 * i, 2) for i in range(2, 51)
]
_FAKE_D0_STUDY_ETA_EDGES = [0.0, 0.3, 0.7, 0.9, 1.2, 1.5, 2.1]
_FAKE_D0_STUDY_SIGNED_DXY_EDGES = [-e for e in reversed(_FAKE_D0_STUDY_DXY_EDGES[1:])] + _FAKE_D0_STUDY_DXY_EDGES


def _fake_d0_study_variables():
    if not (enable_fake_d0_eta_study and category_mode == "fake_tracks"):
        return {}

    def dxy_axis(coll):
        return Axis(coll=coll, field="absDxy", type="variable", bins=_FAKE_D0_STUDY_DXY_EDGES,
                    label="|d_{0}| [cm]")

    def eta_axis(coll):
        return Axis(coll=coll, field="absEta", type="variable", bins=_FAKE_D0_STUDY_ETA_EDGES,
                    label="|#eta|")

    if fake_track_control_mode == "basic":
        coll = "FakeBasicSidebandTrack"
        basic_vars = {
            "fakeD0Study_Basic_absDxyAbsEta": HistConf(
                [dxy_axis(coll), eta_axis(coll)],
                only_categories=["basic_selection"],
                variations=False,
            ),
        }
        # MC ONLY (never data: the basic-selection d0 signal region is blinded)
        if enable_fake_d0_sel_study and str(dataset_sample or "").startswith("MC"):
            sc = "FakeBasicSelStudyTrack"
            basic_vars["fakeD0Study_Basic_dxyLayerSelTruth"] = HistConf(
                [
                    Axis(coll=sc, field="dxy", type="variable", bins=_FAKE_D0_STUDY_SIGNED_DXY_EDGES,
                         label="d_{0} [cm]"),
                    Axis(coll=sc, field="layerBin", bins=3, start=3.5, stop=6.5, label="layer bin (6 = 6plus)"),
                    Axis(coll=sc, field="selBin", bins=3, start=0.5, stop=3.5,
                         label="track selection (1 cand, 2 cand no e/mu veto, 3 disappearing)"),
                    Axis(coll=sc, field="truthBin", bins=4, start=-0.5, stop=3.5,
                         label="truth (0 none, 1 gen e/mu, 2 gen charged, 3 GenJet only)"),
                ],
                only_categories=["basic_selection"],
                variations=False,
            )
        return basic_vars
    key = {"zmumu": "ZMuMu", "zee": "Zee"}[fake_track_control_mode]
    coll = f"Fake{key}FitTrack"
    layer_coll = f"Fake{key}LayerStudyTrack"

    def layer_axis(coll):
        return Axis(coll=coll, field="layerBin", bins=3, start=3.5, stop=6.5, label="layer bin (6 = 6plus)")
    return {
        f"fakeD0Study_{key}_absDxyAbsEta": HistConf(
            [dxy_axis(coll), eta_axis(coll)],
            only_categories=[f"fake_{fake_track_control_mode}_control"],
            variations=False,
        ),
        f"fakeD0Study_{key}_absDxyAlgo": HistConf(
            [
                dxy_axis(coll),
                # one bin per reco::TrackBase::TrackAlgorithm value (collection fields cannot fill intcat axes)
                Axis(coll=coll, field="trackOriginalAlgo", bins=30, start=-0.5, stop=29.5,
                     label="original tracking iteration"),
            ],
            only_categories=[f"fake_{fake_track_control_mode}_control"],
            variations=False,
        ),
        # NLayers4/5/6plus, each with its own fake-track mask (layerBin 4, 5, 6)
        f"fakeD0Study_{key}_absDxyLayerAbsEta": HistConf(
            [dxy_axis(layer_coll), layer_axis(layer_coll), eta_axis(layer_coll)],
            only_categories=[f"fake_{fake_track_control_mode}_control"],
            variations=False,
        ),
        f"fakeD0Study_{key}_absDxyLayerAlgo": HistConf(
            [
                dxy_axis(layer_coll),
                layer_axis(layer_coll),
                Axis(coll=layer_coll, field="trackOriginalAlgo", bins=30, start=-0.5, stop=29.5,
                     label="original tracking iteration"),
            ],
            only_categories=[f"fake_{fake_track_control_mode}_control"],
            variations=False,
        ),
        # signed d0 x layer x track selection (1 candidate, 2 candidate w/o same-flavor veto, 3 disappearing)
        **({
            f"fakeD0Study_{key}_dxyLayerSel": HistConf(
                [
                    Axis(coll=f"Fake{key}SelStudyTrack", field="dxy", type="variable",
                         bins=_FAKE_D0_STUDY_SIGNED_DXY_EDGES, label="d_{0} [cm]"),
                    layer_axis(f"Fake{key}SelStudyTrack"),
                    Axis(coll=f"Fake{key}SelStudyTrack", field="selBin", bins=3, start=0.5, stop=3.5,
                         label="track selection (1 cand, 2 cand no same-flavor veto, 3 disappearing)"),
                ],
                only_categories=[f"fake_{fake_track_control_mode}_control"],
                variations=False,
            ),
        } if enable_fake_d0_sel_study else {}),
        # MC only: the same with the truth category (0 fake, 1 gen e/mu, 2 other gen charged, 3 GenJet only)
        **({
            f"fakeD0Study_{key}_dxyLayerSelTruth": HistConf(
                [
                    Axis(coll=f"Fake{key}SelStudyTrack", field="dxy", type="variable",
                         bins=_FAKE_D0_STUDY_SIGNED_DXY_EDGES, label="d_{0} [cm]"),
                    layer_axis(f"Fake{key}SelStudyTrack"),
                    Axis(coll=f"Fake{key}SelStudyTrack", field="selBin", bins=3, start=0.5, stop=3.5,
                         label="track selection"),
                    Axis(coll=f"Fake{key}SelStudyTrack", field="truthBin", bins=4, start=-0.5, stop=3.5,
                         label="truth (0 none, 1 gen e/mu, 2 gen charged, 3 GenJet only)"),
                ],
                only_categories=[f"fake_{fake_track_control_mode}_control"],
                variations=False,
            ),
        } if (enable_fake_d0_sel_study and str(dataset_sample or "").startswith("MC")) else {}),
        # signed d0 x layer bin (NLayers4/5/6plus), -0.5 <= d0 < 0.5
        f"fakeD0Study_{key}_dxyLayer": HistConf(
            [
                Axis(coll=layer_coll, field="dxy", type="variable", bins=_FAKE_D0_STUDY_SIGNED_DXY_EDGES,
                     label="d_{0} [cm]"),
                layer_axis(layer_coll),
            ],
            only_categories=[f"fake_{fake_track_control_mode}_control"],
            variations=False,
        ),
        # DISAPPTRKS_DEDX_SCAN only: max/median in 0.05 bins (the working points sit on bin
        # edges); tracks without retained dE/dx hits carry -1 and land in the first bin.
        **({
            f"fakeD0Study_{key}_absDxyLayerDedx": HistConf(
                [
                    dxy_axis(layer_coll),
                    layer_axis(layer_coll),
                    Axis(coll=layer_coll, field="dedxMaxOverMedianScan", bins=220, start=-1.0, stop=10.0,
                         label="maximum / median per-hit dE/dx"),
                ],
                only_categories=[f"fake_{fake_track_control_mode}_control"],
                variations=False,
            ),
        } if enable_dedx_scan else {}),
    }


fake_d0_study_variables = _fake_d0_study_variables()
if enable_ecalo_study and category_mode == "fake_tracks" and fake_track_control_mode == "zmumu":
    # E_calo systematic study (legacy ECaloSystematic): see workflow._ecalo_study_tracks_for_control.
    _ec = "FakeZMuMuECaloStudyTrack"
    _ec_layer = Axis(coll=_ec, field="layerBin", bins=4, start=2.5, stop=6.5, label="layer bin (3, 4, 5, 6 = 6plus)")
    _ec_variant = Axis(coll=_ec, field="variant", bins=3, start=0.5, stop=3.5,
                       label="selection (1 current: highPurity + dE/dx, 2 dissertation, 3 Run 2 <= 4 layers)")
    fake_d0_study_variables.update({
        "ecaloStudy_ZMuMu_caloEnergy": HistConf(
            [Axis(coll=_ec, field="caloEnergy", bins=100, start=0.0, stop=100.0,
                  label="E_{calo} (pileup-subtracted) [GeV]"), _ec_layer, _ec_variant],
            only_categories=["fake_zmumu_control"], variations=False,
        ),
        "ecaloStudy_ZMuMu_caloRaw": HistConf(
            [Axis(coll=_ec, field="caloRaw", bins=100, start=0.0, stop=100.0,
                  label="raw calo-jet energy (EM + HAD) [GeV]"), _ec_layer, _ec_variant],
            only_categories=["fake_zmumu_control"], variations=False,
        ),
        "ecaloStudy_ZMuMu_caloEnergyVsNPV": HistConf(
            [Axis(coll=_ec, field="caloEnergy", bins=50, start=0.0, stop=50.0, label="E_{calo} [GeV]"),
             Axis(coll=_ec, field="nPV", bins=16, start=0.0, stop=80.0, label="N_{PV}"), _ec_layer, _ec_variant],
            only_categories=["fake_zmumu_control"], variations=False,
        ),
    })

if enable_ecalo_cutflow and category_mode == "fake_tracks" and fake_track_control_mode == "zmumu":
    # E_calo cutflow: 24 ordered track cuts (workflow.ECALO_CUTFLOW_STEPS), lastStep 0..24, nm1 -1..24.
    _cf = "FakeZMuMuECaloCutflowTrack"
    _cf_pass = Axis(coll=_cf, field="ecaloPass", bins=2, start=-0.5, stop=1.5, label="E_calo < 10 GeV")
    _cf_raw = Axis(coll=_cf, field="ecaloRawPass", bins=2, start=-0.5, stop=1.5, label="raw calo-jet E < 10 GeV")
    fake_d0_study_variables.update({
        "ecaloCutflow_ZMuMu_lastStep": HistConf(
            [Axis(coll=_cf, field="lastStep", bins=25, start=-0.5, stop=24.5, label="last cut passed"),
             _cf_pass, _cf_raw],
            only_categories=["fake_zmumu_control"], variations=False,
        ),
        "ecaloCutflow_ZMuMu_nm1": HistConf(
            [Axis(coll=_cf, field="nm1", bins=26, start=-1.5, stop=24.5, label="single failed cut (0 none, -1 several)"),
             _cf_pass, _cf_raw],
            only_categories=["fake_zmumu_control"], variations=False,
        ),
    })

# W3 lepton-veto SF data side: per-layer loose-veto counts, filled in the tag category of the P_veto mode.
w3_veto_sf_variables = {}
if enable_w3_veto_sf_data and category_mode in ("muon_pveto", "electron_pveto"):
    _w3_prefix, _w3_category, _w3_veto = (
        ("Muon", "muon_veto_tag", "electron") if category_mode == "muon_pveto"
        else ("Electron", "electron_veto_tag", "muon")
    )
    for _w3_layer in ("NLayers4", "NLayers5", "NLayers6plus"):
        for _w3_kind, _w3_label in (
            ("LooseNum", f"OS Z-window pairs, loose {_w3_veto} veto, loose Pveto numerator, {_w3_layer}"),
            ("LooseNumPassAnyVeto", f"... also passing the {_w3_veto} veto (any ID), {_w3_layer}"),
        ):
            _w3_field = f"n{_w3_prefix}W3{_w3_kind}_{_w3_layer}"
            w3_veto_sf_variables[_w3_field] = HistConf(
                [Axis(coll="events", field=_w3_field, bins=10, start=0, stop=10, label=f"N({_w3_label})")],
                only_categories=[_w3_category], variations=False,
            )

skim_cuts = _skim_cuts_for_mode(category_mode, dataset_sample)
if category_mode == "fake_tracks" and str(dataset_sample or "").startswith("MC") and enable_fake_d0_sel_study:
    # MC Z controls: the same single-lepton trigger skim the data PDs get
    skim_cuts = {"zmumu": [single_muon_hlt], "zee": [single_electron_hlt], "basic": [met_hlt]}.get(
        fake_track_control_mode, skim_cuts)
skim_output = None
if category_mode == "high_purity_study":
    if fake_track_control_mode not in ("zmumu", "zee"):
        raise ValueError(
            "high_purity_study requires DISAPPTRKS_FAKE_TRACK_CONTROL=zmumu or zee"
        )
    # This raw-Nano preselection is deliberately inclusive with respect to the
    # exact downstream Z control and fake-sideband selection.  Applying it at
    # the framework skim stage avoids constructing expensive derived track
    # quantities for the overwhelming majority of irrelevant data events.
    skim_cuts = [z_sideband_skim_cuts[fake_track_control_mode]]
if category_mode == "z_sideband_skim":
    if fake_track_control_mode not in ("zmumu", "zee"):
        raise ValueError(
            "z_sideband_skim requires DISAPPTRKS_FAKE_TRACK_CONTROL=zmumu or zee"
        )
    skim_output = os.environ.get("DISAPPTRKS_SKIM_OUTPUT")
    if not skim_output:
        raise ValueError(
            "z_sideband_skim requires DISAPPTRKS_SKIM_OUTPUT to name the ROOT output directory"
        )
    skim_cuts = [z_sideband_skim_cuts[fake_track_control_mode]]
if category_mode == "z_control_skim":
    if fake_track_control_mode not in ("zmumu", "zee"):
        raise ValueError("z_control_skim requires DISAPPTRKS_FAKE_TRACK_CONTROL=zmumu or zee")
    skim_output = os.environ.get("DISAPPTRKS_SKIM_OUTPUT")
    if not skim_output:
        raise ValueError("z_control_skim requires DISAPPTRKS_SKIM_OUTPUT to name the ROOT output directory")
    skim_cuts = [z_control_skim_cuts[fake_track_control_mode]]
if category_mode == "mc_closure_skim":
    # Background-MC closure skim: OR of the MET, single-lepton and mu+tau triggers, pruned collections.
    if str(dataset_sample or "").startswith("DATA"):
        raise ValueError("mc_closure_skim is for background MC only")
    skim_output = os.environ.get("DISAPPTRKS_SKIM_OUTPUT")
    if not skim_output:
        raise ValueError("mc_closure_skim requires DISAPPTRKS_SKIM_OUTPUT to name the ROOT output directory")
    skim_cuts = [mc_closure_skim_cut]
if os.environ.get("DISAPPTRKS_DISABLE_HLT_SKIM", "").lower() in ("1", "true", "yes", "on"):
    skim_cuts = []
enable_generic_diagnostics = enable_search_diagnostics and (
    category_mode == "all"
    or (category_mode == "fake_tracks" and fake_track_control_mode == "basic")
)
if enable_generic_diagnostics:
    diagnostic_fields = (
        EVENT_DIAGNOSTIC_FIELDS
        if category_mode == "fake_tracks"
        else tuple(search_diagnostic_cuts)
    )
    diagnostic_categories = {
        f"diag_{name}": [search_diagnostic_cuts[name]]
        for name in diagnostic_fields
    }
else:
    diagnostic_categories = {}
fake_track_diagnostic_categories = (
    {
        f"fake_track_diag_{name}": [cut]
        for name, cut in fake_track_diagnostic_cuts.items()
    }
    if (
        enable_search_diagnostics
        and category_mode == "fake_tracks"
        and fake_track_control_mode == "basic"
    )
    else {}
)
fake_z_control_diagnostic_categories = {
    cut.name: [cut] for cut in fake_z_control_diagnostic_cuts.values()
}
muon_pveto_layer_categories = {
    name: [cut] for name, cut in muon_pveto_layer_cuts.items()
}
lepton_pveto_categories = {name: [cut] for name, cut in lepton_pveto_cuts.items()}
lepton_background_categories = {
    name: [cut] for name, cut in lepton_background_cuts.items()
}
tau_background_diagnostic_categories = {
    f"tau_background_diag_{name}": [cut]
    for name, cut in tau_background_diagnostic_cuts.items()
}
fake_track_categories = {name: [cut] for name, cut in fake_track_cuts.items()}
include_pveto_diagnostics = enable_pveto_diagnostics or category_mode == "all"
muon_table16_categories = (
    {f"muon_table16_{name}": [cut] for name, cut in muon_table16_cuts.items()}
    if include_pveto_diagnostics
    else {}
)
electron_pveto_diagnostic_categories = (
    {
        f"electron_pveto_diag_{name}": [cut]
        for name, cut in electron_pveto_diagnostic_cuts.items()
    }
    if include_pveto_diagnostics
    else {}
)
tau_pveto_diagnostic_categories = (
    {
        f"tau_pveto_diag_{name}": [cut]
        for name, cut in tau_pveto_diagnostic_cuts.items()
    }
    if include_pveto_diagnostics
    else {}
)

common_categories = {
    "inclusive": [passthrough],
    "basic_selection": [basic_event_selection],
    "isolated_track_selection": [basic_event_selection, isolated_track_selection],
    "candidate_track_selection": [
        basic_event_selection,
        isolated_track_selection,
        candidate_track_selection,
    ],
    "disappearing_track_selection": [
        basic_event_selection,
        isolated_track_selection,
        candidate_track_selection,
        disappearing_track_selection,
    ],
    "search": [
        basic_event_selection,
        isolated_track_selection,
        candidate_track_selection,
        disappearing_track_selection,
    ],
    "disappearing_track_selection_high_purity": [
        basic_event_selection,
        isolated_track_selection,
        candidate_track_selection,
        has_high_purity_disappearing_track,
    ],
}
for _name, _cut in signal_acceptance_layer_cuts.items():
    common_categories[_name] = [
        basic_event_selection,
        _cut,
    ]
muon_pveto_categories = {
    "muon_veto_tag": [has_muon_tag],
    "muon_veto_probe": [has_muon_tag, has_muon_veto_probe_track],
    "muon_veto_pair": [has_muon_veto_tag_probe_pair],
    "muon_veto_pair_os": [has_muon_veto_os_pair],
    "muon_veto_pair_os_mass10": [has_muon_veto_os_mass10_pair],
    "muon_veto_pair_ss": [has_muon_veto_ss_pair],
    "muon_veto_pair_ss_mass10": [has_muon_veto_ss_mass10_pair],
    "muon_veto_zwindow": [has_muon_veto_zwindow_pair],
    "muon_veto_zwindow_pass": [has_muon_veto_zwindow_pass_pair],
    "muon_veto_zwindow_fail": [has_muon_veto_zwindow_fail_pair],
    "muon_pveto_zwindow_pass": [has_muon_pveto_zwindow_pass_pair],
    "muon_veto_ss_zwindow": [has_muon_veto_ss_zwindow_pair],
    "muon_veto_ss_zwindow_pass": [has_muon_veto_ss_zwindow_pass_pair],
    "muon_veto_ss_zwindow_fail": [has_muon_veto_ss_zwindow_fail_pair],
    "muon_pveto_ss_zwindow_pass": [has_muon_pveto_ss_zwindow_pass_pair],
}


def _categories_with_prefix(categories, *prefixes):
    return {
        name: cut
        for name, cut in categories.items()
        if any(name.startswith(prefix) for prefix in prefixes)
    }


def _categories_with_exact_or_prefix(categories, exact=(), prefixes=()):
    return {
        name: cut
        for name, cut in categories.items()
        if name in exact or any(name.startswith(prefix) for prefix in prefixes)
    }


from cuts import basic_no_angular_selection  # noqa: E402  (DISAPPTRKS_ANGULAR_HISTOGRAMS)

if enable_fake_mc_closure and (
    category_mode != "fake_tracks" or str(dataset_sample or "").startswith("DATA")
):
    raise ValueError("DISAPPTRKS_FAKE_MC_CLOSURE is for fake_tracks mode on background MC only")
# Basic-selection closure categories: the MET trigger OR, the basic selection and the per-layer count (the d0 signal
# region of the basic selection is the blinded search region, so these exist only for MC; guarded above). The MET
# trigger is explicit here because in data it comes from the JetMET preselection (_skim_cuts_for_mode), which MC
# does not get: basic_selection alone has no trigger on MC. closure_basic_selection is the MC N_basic.
fake_mc_closure_basic_categories = {
    "closure_basic_selection": [met_hlt, basic_event_selection],
    **{
        f"closure_basic_sr{_kind}_{_layer}": [
            met_hlt,
            basic_event_selection,
            cuts._make_count_cut(f"closure_basic_sr{_kind}_{_layer}", f"nFakeClosureSR{_field}_{_layer}"),
        ]
        for _layer in ("NLayers4", "NLayers5", "NLayers6plus")
        for _kind, _field in (("", ""), ("_anfake", "AnFake"))
    },
} if enable_fake_mc_closure else {}
fake_mc_closure_z_categories = {
    _ctrl: {
        f"fake_closure_{_ctrl}_signal_anfake_{_layer}": [
            cuts._make_count_cut(f"fake_closure_{_ctrl}_signal_anfake_{_layer}", f"nFake{_key}SignalAnFake_{_layer}")
        ]
        for _layer in ("NLayers4", "NLayers5", "NLayers6plus")
    }
    for _ctrl, _key in (("zmumu", "ZMuMu"), ("zee", "Zee"))
} if enable_fake_mc_closure else {"zmumu": {}, "zee": {}}

if enable_lepton_mc_closure and str(dataset_sample or "").startswith("DATA"):
    raise ValueError("DISAPPTRKS_LEPTON_MC_CLOSURE is for background MC only")

fake_track_basic_categories = _categories_with_exact_or_prefix(
    fake_track_categories,
    exact=("fake_basic3hits_d0_signal", "fake_basic3hits_d0_sideband"),
    prefixes=("fake_control_",),
)
fake_track_zmumu_categories = _categories_with_exact_or_prefix(
    fake_track_categories,
    exact=("fake_zmumu_control",),
    prefixes=("fake_zmumu_sideband_", "fake_zmumu_signal_"),
)
fake_track_zee_categories = _categories_with_exact_or_prefix(
    fake_track_categories,
    exact=("fake_zee_control",),
    prefixes=("fake_zee_sideband_", "fake_zee_signal_"),
)
pveto_lepton_background_categories = (
    lepton_background_categories if enable_lepton_background_categories else {}
)


# A category_mode with exactly one active cumulative-cutflow-diagnostic family
# (Table-16-style: one Cut per stage, each just checking one precomputed boolean
# field) sets this instead of merging that family flat into `selected_categories`.
# Per pocketcoffea-conventions, a cumulative-stage axis like this is a MultiCut
# axis, not N one-off StandardSelection categories -- see the `category_selection`
# assembly below, which wraps it in a CartesianSelection with its own PackedSelection
# budget instead of counting it against the 64-mask cap shared by everything else in
# the mode. `cuts_names` is chosen to exactly reproduce today's flat category names,
# so no downstream consumer (cli.py/tables.py) needs to change.
active_diagnostic_categories = {}

if category_mode == "muon_pveto":
    active_diagnostic_categories = muon_table16_categories
    selected_categories = {
        **common_categories,
        **muon_pveto_categories,
        **muon_pveto_layer_categories,
        **_categories_with_prefix(pveto_lepton_background_categories, "muon_"),
    }
elif category_mode == "electron_pveto":
    active_diagnostic_categories = electron_pveto_diagnostic_categories
    selected_categories = {
        **common_categories,
        **_categories_with_prefix(lepton_pveto_categories, "electron_"),
        **_categories_with_prefix(pveto_lepton_background_categories, "electron_"),
    }
elif category_mode == "tau_mu_pveto":
    active_diagnostic_categories = _categories_with_prefix(
        tau_pveto_diagnostic_categories, "tau_pveto_diag_tau_mu_"
    )
    selected_categories = {
        **common_categories,
        **_categories_with_prefix(lepton_pveto_categories, "tau_mu_"),
        **_categories_with_prefix(pveto_lepton_background_categories, "tau_mu_"),
    }
elif category_mode == "tau_ele_pveto":
    active_diagnostic_categories = _categories_with_prefix(
        tau_pveto_diagnostic_categories, "tau_pveto_diag_tau_ele_"
    )
    selected_categories = {
        **common_categories,
        **_categories_with_prefix(lepton_pveto_categories, "tau_ele_"),
        **_categories_with_prefix(pveto_lepton_background_categories, "tau_ele_"),
    }
elif category_mode == "muon_pmiss_poffline":
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **_categories_with_prefix(lepton_background_categories, "muon_"),
    }
elif category_mode == "electron_pmiss_poffline":
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **_categories_with_prefix(lepton_background_categories, "electron_"),
    }
elif category_mode == "tau_mu_pmiss_poffline":
    active_diagnostic_categories = tau_background_diagnostic_categories
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **_categories_with_prefix(lepton_background_categories, "tau_mu_"),
    }
elif category_mode == "tau_ele_pmiss_poffline":
    active_diagnostic_categories = tau_background_diagnostic_categories
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **_categories_with_prefix(lepton_background_categories, "tau_ele_"),
    }
elif category_mode == "tau_trigger_probability":
    selected_categories = {
        "inclusive": common_categories["inclusive"],
    }
elif category_mode == "tau_pmiss_poffline":
    active_diagnostic_categories = tau_background_diagnostic_categories
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **_categories_with_prefix(lepton_background_categories, "tau_control_"),
    }
elif category_mode == "fake_tracks":
    if fake_track_control_mode == "zmumu":
        active_diagnostic_categories = _categories_with_prefix(
            fake_z_control_diagnostic_categories, "fake_zmumu_"
        )
        selected_categories = {
            "inclusive": common_categories["inclusive"],
            **fake_track_zmumu_categories,
            **fake_mc_closure_z_categories["zmumu"],
            **({n: [cut] for n, cut in fake_trigmatch_study_cuts.items() if n.startswith("fake_zmumu_tm_")}
               if enable_fake_trigmatch_study else {}),
        }
    elif fake_track_control_mode == "zee":
        active_diagnostic_categories = _categories_with_prefix(
            fake_z_control_diagnostic_categories, "fake_zee_"
        )
        selected_categories = {
            "inclusive": common_categories["inclusive"],
            **fake_track_zee_categories,
            **fake_mc_closure_z_categories["zee"],
            **({n: [cut] for n, cut in fake_trigmatch_study_cuts.items() if n.startswith("fake_zee_tm_")}
               if enable_fake_trigmatch_study else {}),
        }
    else:
        selected_categories = {
            **common_categories,
            **fake_track_basic_categories,
            **fake_mc_closure_basic_categories,
            **({"basic_no_angular": [met_hlt, basic_no_angular_selection]} if enable_angular_histograms else {}),
        }
elif category_mode == "high_purity_study":
    if fake_track_control_mode not in ("zmumu", "zee"):
        raise ValueError(
            "high_purity_study requires DISAPPTRKS_FAKE_TRACK_CONTROL=zmumu or zee"
        )
    selected_categories = {"inclusive": common_categories["inclusive"]}
elif category_mode == "z_sideband_skim":
    selected_categories = {"inclusive": common_categories["inclusive"]}
elif category_mode == "z_control_skim":
    selected_categories = {"inclusive": common_categories["inclusive"]}
elif category_mode == "mc_closure_skim":
    selected_categories = {"inclusive": common_categories["inclusive"]}
elif category_mode == "muon_backgrounds":
    selected_categories = {
        **common_categories,
        **muon_pveto_categories,
        **muon_pveto_layer_categories,
        **_categories_with_prefix(lepton_pveto_categories, "tau_mu_"),
        **_categories_with_prefix(lepton_background_categories, "muon_", "tau_mu_"),
        **fake_track_zmumu_categories,
    }
elif category_mode == "egamma_backgrounds":
    selected_categories = {
        **common_categories,
        **_categories_with_prefix(lepton_pveto_categories, "electron_", "tau_ele_"),
        **_categories_with_prefix(lepton_background_categories, "electron_", "tau_ele_"),
        **fake_track_zee_categories,
    }
elif category_mode == "fiducial_maps":
    selected_categories = {
        "inclusive": common_categories["inclusive"],
    }
elif category_mode == "signal_acceptance":
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        **{
            name: category_cut_list
            for name, category_cut_list in common_categories.items()
            if name.startswith("signal_selection_")
        },
        **{
            name: [cut]
            for name, cut in signal_acceptance_common_cutflow_cuts.items()
        },
        **{
            name: [cut]
            for name, cut in signal_acceptance_layer_entry_cuts.items()
        },
    }
elif category_mode == "search_region":
    # Explicit, dissertation-matching (Ch. 7.3.3) staged cumulative chain per
    # layer bin: basic_selection -> isolated_track -> candidate_track ->
    # disappearing_track (final). Each stage's Cut checks a layer-bin-aware
    # count field built from the single staged mask implementation in
    # selections.py (search_track_cutflow_masks and its
    # isolated/candidate/disappearing_track_selection_cutflow_masks
    # wrappers) -- see disapptrks-signal-acceptance's "historical context"
    # section for where highPurity/dE-dx-max-over-median sit in that chain
    # (bundled into the isolated-track endpoint, matching this codebase's
    # own existing convention, since the dissertation predates both).
    # Plain StandardSelection per stage: no CartesianSelection needed since
    # there's no cumulative-stage/variant axis being crossed here (contrast
    # signal_acceptance, which crosses layer_bin against a variant axis this
    # mode doesn't need).
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        "basic_selection": common_categories["basic_selection"],
    }
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
        selected_categories[f"isolated_track_{_layer}"] = [
            basic_event_selection,
            staged_search_layer_cuts[f"isolated_track_{_layer}"],
        ]
        selected_categories[f"candidate_track_{_layer}"] = [
            basic_event_selection,
            staged_search_layer_cuts[f"isolated_track_{_layer}"],
            staged_search_layer_cuts[f"candidate_track_{_layer}"],
        ]
        # Final stage reuses signal_acceptance_layer_cuts' own
        # signal_selection_with_high_purity_<layer> Cut (nIsoTrackSearch_<layer>
        # >= 1) rather than duplicating it under a new name -- it is the same
        # AN Table-20 endpoint search_track_mask now delegates to.
        selected_categories[f"disappearing_track_{_layer}"] = [
            basic_event_selection,
            staged_search_layer_cuts[f"isolated_track_{_layer}"],
            staged_search_layer_cuts[f"candidate_track_{_layer}"],
            signal_acceptance_layer_cuts[f"signal_selection_with_high_purity_{_layer}"],
        ]
        if enable_lepton_mc_closure and _layer != "combinedBins":
            selected_categories[f"closure_lepton_relaxed_basic_{_layer}"] = [cuts.lepton_closure_met_only_selection]
            for _flavor in ("electron", "muon", "tau"):
                selected_categories[f"closure_lepton_observed_{_flavor}_{_layer}"] = [
                    cuts.lepton_closure_met_only_selection,
                    cuts._make_count_cut(
                        f"closure_lepton_observed_{_flavor}_{_layer}", f"nLeptonClosureObserved_{_flavor}_{_layer}"
                    ),
                ]
        if search_missing_outer_columns:
            # SYST-08: the same chain with only the >= 3 missing-outer-hits cut
            # removed (legacy DisTrkNoNMissOut<layer>); columns below.
            selected_categories[f"disappearing_track_noMissOuter_{_layer}"] = [
                basic_event_selection,
                staged_search_layer_cuts[f"isolated_track_{_layer}"],
                staged_search_layer_cuts[f"candidate_track_{_layer}"],
                staged_search_layer_cuts[f"no_missing_outer_track_{_layer}"],
            ]
        if search_lepton_veto_sf:
            # W3: no candidate stage here -- it already contains the any-lepton vetoes.
            for _kind in ("loose", "loose_any_electron", "loose_any_muon"):
                selected_categories[f"disappearing_track_vetoSF_{_kind}_{_layer}"] = [
                    basic_event_selection,
                    staged_search_layer_cuts[f"isolated_track_{_layer}"],
                    staged_search_layer_cuts[f"veto_sf_{_kind}_track_{_layer}"],
                ]
elif category_mode == "missing_hits_control":
    # Muon control regions for the missing-hits (hit-drop) correction fits
    # (SIG-02/03) and the hit systematics (SYST-06..08), following the Run 2
    # method: legacy MuonCtrlSelection (candidate-track selection minus the
    # muon veto -- real muon tracks, MET-triggered) and
    # HitsSystematicsCtrlSelection (the same without the missing inner/middle
    # requirements). Both keep the current highPurity and dE/dx terms.
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        "basic_selection": common_categories["basic_selection"],
        "missing_hits_muon_ctrl": [
            basic_event_selection,
            has_missing_hits_muon_ctrl_track,
        ],
        "missing_hits_ctrl_no_inner_middle": [
            basic_event_selection,
            has_missing_hits_ctrl_track_no_inner_middle,
        ],
    }
elif category_mode == "isr_zmumu":
    # ISR scale factor (SIG-06): legacy ZtoMuMu selection, data vs the full background-MC
    # stack, histogrammed in reconstructed pT(mumu) (legacy makeZToMuMuISRPlot.py).
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        "isr_zmumu": [has_isr_zmumu],
        # the legacy ZtoMuMuISRStudy phase space the ISR SF was measured in (adds the basic-selection jet cuts)
        "isr_zmumu_jet": [has_isr_zmumu_jet],
    }
elif category_mode == "met_trigger_efficiency":
    # MET-trigger efficiency (TRIG-02/03), Run 2 GrandOr method: in single-muon events with a tag muon, the
    # fraction firing the signal MET trigger OR (met_hlt) vs MET-no-mu, in Muon data and W->lnu MC; the
    # data/MC ratio is the signal trigger scale factor (legacy TriggerWeightProducer grandOrWeight).
    selected_categories = {
        "inclusive": common_categories["inclusive"],
        "met_trigger_denominator": [has_met_trigger_efficiency_denominator],
        "met_trigger_numerator": [has_met_trigger_efficiency_denominator, met_hlt],
    }
elif category_mode == "signal_trigger_turnon":
    # Signal-MC MET-trigger turn-on per track length (legacy TriggerTurnOnSystematic, SYST trigger turn-on): per
    # layer bin, the legacy GrandOrDenominatorTrk selection without and with the signal MET trigger OR (met_hlt).
    # The systematic reweights the selected signal's MET-no-mu by eff(NLayers4|5) / eff(NLayers6plus).
    selected_categories = {"inclusive": common_categories["inclusive"]}
    for _layer, _cut in signal_trigger_turnon_denominator_cuts.items():
        selected_categories[f"turnon_denominator_{_layer}"] = [_cut]
        selected_categories[f"turnon_numerator_{_layer}"] = [_cut, met_hlt]
elif category_mode == "all":
    selected_categories = {
        **common_categories,
        **muon_pveto_categories,
        **lepton_pveto_categories,
        **lepton_background_categories,
        **fake_track_categories,
        **muon_table16_categories,
        **electron_pveto_diagnostic_categories,
        **tau_pveto_diagnostic_categories,
        **muon_pveto_layer_categories,
        **fake_z_control_diagnostic_categories,
    }
else:
    raise ValueError(
        "Unknown DISAPPTRKS_CATEGORY_MODE="
        f"{category_mode!r}. Expected one of muon_pveto, electron_pveto, "
        "tau_mu_pveto, tau_ele_pveto, muon_pmiss_poffline, "
        "electron_pmiss_poffline, tau_mu_pmiss_poffline, "
        "tau_ele_pmiss_poffline, tau_pmiss_poffline, tau_trigger_probability, "
        "fake_tracks, high_purity_study, z_sideband_skim, z_control_skim, mc_closure_skim, muon_backgrounds, "
        "egamma_backgrounds, fiducial_maps, signal_acceptance, search_region, "
        "missing_hits_control, isr_zmumu, met_trigger_efficiency, signal_trigger_turnon, all."
    )

selected_categories = {
    **selected_categories,
    **diagnostic_categories,
    **fake_track_diagnostic_categories,
}

# Blinding guard (BLIND-01, 2026-11-30). On data, unless DISAPPTRKS_UNBLIND=1, refuse the
# search_region/signal_acceptance modes and drop every search-region-level category (search,
# disappearing_track_*, signal_selection_*, and the diagnostic stages from E_calo on) from the
# other modes. MC is untouched. See src/disapptrks/blinding.py.
from disapptrks.blinding import UNBLIND_ENV_VAR, apply_blinding, dataset_json_has_data

running_on_data = dataset_json_has_data(dataset_json, sample=dataset_sample)
selected_categories, blinded_category_names = apply_blinding(
    selected_categories,
    category_mode=category_mode,
    is_data=running_on_data,
    unblind=os.environ.get(UNBLIND_ENV_VAR, "").lower() in ("1", "true", "yes", "on"),
)
if blinded_category_names:
    _blinded_list = ", ".join(blinded_category_names)
    print(
        f"[blinding] data run: dropped {len(blinded_category_names)} search-region-level "
        f"categories ({UNBLIND_ENV_VAR} not set): {_blinded_list}"
    )

pveto_layers = ("NLayers4", "NLayers5", "NLayers6plus")
outer_hit_variants = {
    "missingOuterHits": "tracker layers without measurement",
    "hp_nLostHitsOuter": "lost hits",
    "hp_nLostTrackerHitsOuter": "lost tracker hits",
    "hp_nLostPixelHitsOuter": "lost pixel hits",
    "hp_nLostStripHitsOuter": "lost strip hits",
    "hp_pixelLayersWithoutMeasurementOuter": "pixel layers without measurement",
    "hp_stripLayersWithoutMeasurementOuter": "strip layers without measurement",
}


def _event_count_hist(field, label, bins=50):
    return HistConf(
        [
            Axis(
                coll="events",
                field=field,
                bins=bins,
                start=0,
                stop=bins,
                label=label,
            )
        ]
    )


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def _variables_for_mode(mode, variables):
    """Return the histogram variables needed for the active production mode.

    Full diagnostic histograms dominate runtime for large production jobs.  The
    default is therefore a minimal variable set that preserves the counts and
    fake-track fit histograms needed by the table-making commands.  Set
    ``DISAPPTRKS_FULL_VARIABLES=1`` for exploratory/debugging jobs that need the
    full histogram suite.
    """

    if mode == "all" or _env_flag("DISAPPTRKS_FULL_VARIABLES"):
        return variables
    if _env_flag("DISAPPTRKS_DISABLE_MINIMAL_VARIABLES"):
        return variables

    fake_track_prefixes = {
        "basic": (),
        "zmumu": (
            "fakeZMuMuFitTrack_",
            "fakeZMuMuSideband_",
            "nFakeZMuMuSideband",
        ),
        "zee": ("fakeZeeFitTrack_", "fakeZeeSideband_", "nFakeZeeSideband"),
    }[fake_track_control_mode]
    if enable_fake_d0_eta_study:
        fake_track_prefixes = (*fake_track_prefixes, "fakeD0Study_")
    if enable_ecalo_study:
        fake_track_prefixes = (*fake_track_prefixes, "ecaloStudy_")
    if enable_ecalo_cutflow:
        fake_track_prefixes = (*fake_track_prefixes, "ecaloCutflow_")
    if enable_angular_histograms:
        fake_track_prefixes = (*fake_track_prefixes, "angular_")
    prefixes_by_mode = {
        "muon_pveto": ("nMuon",),
        "electron_pveto": ("nElectron",),
        "tau_mu_pveto": ("nTauMu",),
        "tau_ele_pveto": ("nTauEle",),
        "muon_pmiss_poffline": ("nMuonBackground",),
        "electron_pmiss_poffline": ("nElectronBackground",),
        "tau_mu_pmiss_poffline": ("nTauMuBackground",),
        "tau_ele_pmiss_poffline": ("nTauEleBackground",),
        "tau_pmiss_poffline": ("nTauBackground",),
        "tau_trigger_probability": ("nTauTriggerProbability",),
        "fake_tracks": fake_track_prefixes,
        "high_purity_study": ("highPurityStudy",),
        "z_sideband_skim": (),
        "z_control_skim": (),
        "mc_closure_skim": (),
        "muon_backgrounds": (
            "nMuon",
            "nTauMu",
            "fakeZMuMuFitTrack_",
            "fakeZMuMuSideband_",
            "nFakeZMuMuSideband",
        ),
        "egamma_backgrounds": (
            "nElectron",
            "nTauEle",
            "fakeZeeFitTrack_",
            "fakeZeeSideband_",
            "nFakeZeeSideband",
        ),
        "fiducial_maps": ("electronFiducial", "muonFiducial"),
        # The acceptance comparison itself is read directly from category
        # cutflows. Optional signal dE/dx summaries use a deliberately small
        # dedicated histogram family.
        "signal_acceptance": (
            ("signalDeDxTrack",) if enable_signal_dedx_histograms else ()
        ),
        # Counting-experiment datacard: one trivial 1-bin yield histogram per
        # layer-bin category, not a shape variable -- see search_region_yield_variables.
        "search_region": ("searchRegionYield",),
        "missing_hits_control": ("missingHits",),
        "isr_zmumu": ("isrZMuMu",),
        "met_trigger_efficiency": ("metTriggerEfficiency",),
        "signal_trigger_turnon": ("signalTriggerTurnOn",),
    }
    prefixes = prefixes_by_mode.get(mode)
    if prefixes is None:
        return variables
    selected = {
        name: variable
        for name, variable in variables.items()
        if any(name.startswith(prefix) for prefix in prefixes)
    }
    pveto_background_prefixes = {
        "muon_pveto": ("nMuonBackground",),
        "electron_pveto": ("nElectronBackground",),
        "tau_mu_pveto": ("nTauMuBackground",),
        "tau_ele_pveto": ("nTauEleBackground",),
    }.get(mode, ())
    if pveto_background_prefixes and not enable_lepton_background_categories:
        selected = {
            name: variable
            for name, variable in selected.items()
            if not any(name.startswith(prefix) for prefix in pveto_background_prefixes)
        }
    return selected


# Opt-in AN-figure histograms (see enable_pveto_ks_histograms / enable_scaled_met_histograms above). Declared only
# for the lepton of the running mode, so other modes never reference collections they do not build.
pveto_ks_variables = {}
_pveto_ks_prefix = {
    "muon_pveto": "Muon", "electron_pveto": "Electron", "tau_mu_pveto": "TauMu", "tau_ele_pveto": "TauEle",
}.get(category_mode)
if enable_pveto_ks_histograms and _pveto_ks_prefix:
    for _layer in pveto_layers:
        for _sign in ("OS", "SS"):
            for _sel, _sel_label in (("All", "all pairs"), ("Pass", "probe passes veto")):
                pveto_ks_variables[f"n{_pveto_ks_prefix}PVetoKSProbePt_{_sign}{_sel}_{_layer}"] = HistConf(
                    [Axis(coll=f"{_pveto_ks_prefix}PVetoKSWindow{_sign}{_sel}_{_layer}", field="probe_pt",
                          bins=100, start=0, stop=500,
                          label=f"probe track pT, {_sign} Z-window pairs, {_sel_label} ({_layer}) [GeV]")]
                )
                pveto_ks_variables[f"n{_pveto_ks_prefix}PVetoKSPairMass_{_sign}{_sel}_{_layer}"] = HistConf(
                    [Axis(coll=f"{_pveto_ks_prefix}PVetoKSPair{_sign}{_sel}_{_layer}", field="mass",
                          bins=100, start=0, stop=200,
                          label=f"tag-probe mass, {_sign} pairs before the Z window, {_sel_label} ({_layer}) [GeV]")]
                )

scaled_met_variables = {}
_scaled_met_prefix = {
    "electron_pmiss_poffline": "Electron", "tau_pmiss_poffline": "Tau",
    "tau_mu_pmiss_poffline": "TauMu", "tau_ele_pmiss_poffline": "TauEle",
}.get(category_mode)
if enable_scaled_met_histograms and _scaled_met_prefix:
    for _layer in (*pveto_layers, "combinedBins"):
        _p = f"n{_scaled_met_prefix}Background"
        scaled_met_variables[f"{_p}MetMinusOneUpPt_{_layer}"] = HistConf(
            [Axis(coll="events", field=f"{_p}MetMinusOneUpPt_{_layer}", bins=100, start=0, stop=1000,
                  label=f"scaled-down lepton-removed MET ({_layer}) [GeV]")]
        )
        scaled_met_variables[f"{_p}MetMinusOneUpPtTrig_{_layer}"] = HistConf(
            [Axis(coll="events", field=f"{_p}MetMinusOneUpPtTrig_{_layer}", bins=100, start=0, stop=1000,
                  label=f"scaled-down lepton-removed MET with MET trigger ({_layer}) [GeV]")]
        )
        scaled_met_variables[f"{_p}DeltaPhiMetJetLeadingVsMetMinusOneUpPt_{_layer}"] = HistConf(
            [
                Axis(coll="events", field=f"{_p}MetMinusOneUpPt_{_layer}", bins=100, start=0, stop=1000,
                     label=f"scaled-down lepton-removed MET ({_layer}) [GeV]"),
                Axis(coll="events", field=f"{_p}DeltaPhiMetJetLeadingVsMetMinusOneUpPt_{_layer}", bins=32,
                     start=0, stop=3.2,
                     label=f"delta phi(leading jet, scaled-down lepton-removed MET) ({_layer})"),
            ]
        )

lepton_pair_count_variables = {}
for prefix, label in (
    ("Electron", "electron"),
    ("TauMu", r"tau-muon"),
    ("TauEle", r"tau-electron"),
):
    lepton_pair_count_variables.update(
        {
            f"n{prefix}TriggerEffProbesPT55": _event_count_hist(
                f"n{prefix}TriggerEffProbesPT55",
                f"N(OS {label} trigger-efficiency probes with pt > 55 GeV)",
            ),
            f"n{prefix}TriggerEffProbesSSPT55": _event_count_hist(
                f"n{prefix}TriggerEffProbesSSPT55",
                f"N(SS {label} trigger-efficiency probes with pt > 55 GeV)",
            ),
            f"n{prefix}TriggerEffProbesFiringTrigger": _event_count_hist(
                f"n{prefix}TriggerEffProbesFiringTrigger",
                f"N(OS {label} trigger-efficiency probes firing trigger)",
            ),
            f"n{prefix}TriggerEffSSProbesFiringTrigger": _event_count_hist(
                f"n{prefix}TriggerEffSSProbesFiringTrigger",
                f"N(SS {label} trigger-efficiency probes firing trigger)",
            ),
            f"n{prefix}TagProbePair": _event_count_hist(
                f"n{prefix}TagProbePair",
                f"N({label} tag-probe pairs)",
            ),
            f"n{prefix}TagProbePairMassWindow": _event_count_hist(
                f"n{prefix}TagProbePairMassWindow",
                f"N({label} tag-probe pairs in mass window)",
            ),
            f"n{prefix}TagProbePairOSMassWindow": _event_count_hist(
                f"n{prefix}TagProbePairOSMassWindow",
                f"N(OS {label} tag-probe pairs in mass window)",
            ),
            f"n{prefix}TagProbePairSSMassWindow": _event_count_hist(
                f"n{prefix}TagProbePairSSMassWindow",
                f"N(SS {label} tag-probe pairs in mass window)",
            ),
            f"n{prefix}PVetoTagProbePairMassWindowPass": _event_count_hist(
                f"n{prefix}PVetoTagProbePairMassWindowPass",
                f"N(OS {label} mass-window pairs passing Pveto numerator)",
            ),
            f"n{prefix}PVetoTagProbePairSSMassWindowPass": _event_count_hist(
                f"n{prefix}PVetoTagProbePairSSMassWindowPass",
                f"N(SS {label} mass-window pairs passing Pveto numerator)",
            ),
        }
    )
    for layer in pveto_layers:
        lepton_pair_count_variables.update(
            {
                f"n{prefix}TriggerEffProbesPT55_{layer}": _event_count_hist(
                    f"n{prefix}TriggerEffProbesPT55_{layer}",
                    f"N(OS {label} trigger-efficiency probes with pt > 55 GeV, {layer})",
                ),
                f"n{prefix}TriggerEffProbesSSPT55_{layer}": _event_count_hist(
                    f"n{prefix}TriggerEffProbesSSPT55_{layer}",
                    f"N(SS {label} trigger-efficiency probes with pt > 55 GeV, {layer})",
                ),
                f"n{prefix}TriggerEffProbesFiringTrigger_{layer}": _event_count_hist(
                    f"n{prefix}TriggerEffProbesFiringTrigger_{layer}",
                    f"N(OS {label} trigger-efficiency probes firing trigger, {layer})",
                ),
                f"n{prefix}TriggerEffSSProbesFiringTrigger_{layer}": _event_count_hist(
                    f"n{prefix}TriggerEffSSProbesFiringTrigger_{layer}",
                    f"N(SS {label} trigger-efficiency probes firing trigger, {layer})",
                ),
                f"n{prefix}TagProbePairMassWindow_{layer}": _event_count_hist(
                    f"n{prefix}TagProbePairMassWindow_{layer}",
                    f"N(OS {label} mass-window pairs, {layer})",
                ),
                f"n{prefix}PVetoTagProbePairMassWindowPass_{layer}": _event_count_hist(
                    f"n{prefix}PVetoTagProbePairMassWindowPass_{layer}",
                    f"N(OS {label} mass-window pairs passing Pveto numerator, {layer})",
                ),
                f"n{prefix}TagProbePairSSMassWindow_{layer}": _event_count_hist(
                    f"n{prefix}TagProbePairSSMassWindow_{layer}",
                    f"N(SS {label} mass-window pairs, {layer})",
                ),
                f"n{prefix}PVetoTagProbePairSSMassWindowPass_{layer}": _event_count_hist(
                    f"n{prefix}PVetoTagProbePairSSMassWindowPass_{layer}",
                    f"N(SS {label} mass-window pairs passing Pveto numerator, {layer})",
                ),
            }
        )

lepton_pair_count_variables.update(
    {
        "nMuonTriggerEffProbesPT55": _event_count_hist(
            "nMuonTriggerEffProbesPT55",
            "N(OS muon trigger-efficiency probes with pt > 55 GeV)",
        ),
        "nMuonTriggerEffProbesSSPT55": _event_count_hist(
            "nMuonTriggerEffProbesSSPT55",
            "N(SS muon trigger-efficiency probes with pt > 55 GeV)",
        ),
        "nMuonTriggerEffProbesFiringTrigger": _event_count_hist(
            "nMuonTriggerEffProbesFiringTrigger",
            "N(OS muon trigger-efficiency probes firing trigger)",
        ),
        "nMuonTriggerEffSSProbesFiringTrigger": _event_count_hist(
            "nMuonTriggerEffSSProbesFiringTrigger",
            "N(SS muon trigger-efficiency probes firing trigger)",
        ),
    }
)
for layer in pveto_layers:
    lepton_pair_count_variables.update(
        {
            f"nMuonTriggerEffProbesPT55_{layer}": _event_count_hist(
                f"nMuonTriggerEffProbesPT55_{layer}",
                f"N(OS muon trigger-efficiency probes with pt > 55 GeV, {layer})",
            ),
            f"nMuonTriggerEffProbesSSPT55_{layer}": _event_count_hist(
                f"nMuonTriggerEffProbesSSPT55_{layer}",
                f"N(SS muon trigger-efficiency probes with pt > 55 GeV, {layer})",
            ),
            f"nMuonTriggerEffProbesFiringTrigger_{layer}": _event_count_hist(
                f"nMuonTriggerEffProbesFiringTrigger_{layer}",
                f"N(OS muon trigger-efficiency probes firing trigger, {layer})",
            ),
            f"nMuonTriggerEffSSProbesFiringTrigger_{layer}": _event_count_hist(
                f"nMuonTriggerEffSSProbesFiringTrigger_{layer}",
                f"N(SS muon trigger-efficiency probes firing trigger, {layer})",
            ),
        }
    )

lepton_background_count_variables = {}
for prefix, label in (
    ("Muon", "muon"),
    ("Electron", "electron"),
    ("Tau", "tau"),
    ("TauMu", r"tau-muon"),
    ("TauEle", r"tau-electron"),
):
    for layer in (*pveto_layers, "combinedBins"):
        lepton_background_count_variables.update(
            {
                f"n{prefix}BackgroundControl_{layer}": _event_count_hist(
                    f"n{prefix}BackgroundControl_{layer}",
                    f"N({label} lepton-background control events, {layer})",
                    bins=2,
                ),
                f"n{prefix}BackgroundOffline_{layer}": _event_count_hist(
                    f"n{prefix}BackgroundOffline_{layer}",
                    f"N({label} control events passing offline MET, {layer})",
                    bins=2,
                ),
                f"n{prefix}BackgroundTrigger_{layer}": _event_count_hist(
                    f"n{prefix}BackgroundTrigger_{layer}",
                    f"N({label} control events passing offline MET and MET trigger, {layer})",
                    bins=2,
                ),
                f"n{prefix}BackgroundMetMinusOnePt_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetMinusOnePt_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=f"{label} lepton-removed MET ({layer}) [GeV]",
                        )
                    ]
                ),
                f"n{prefix}BackgroundMetMinusOnePtTrig_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetMinusOnePtTrig_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=(
                                f"{label} lepton-removed MET with MET trigger "
                                f"({layer}) [GeV]"
                            ),
                        )
                    ]
                ),
                f"n{prefix}BackgroundMetNoMuPt_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetNoMuPt_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=f"{label} MET no mu ({layer}) [GeV]",
                        )
                    ]
                ),
                f"n{prefix}BackgroundMetNoMuPtTrig_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetNoMuPtTrig_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=f"{label} MET no mu with MET trigger ({layer}) [GeV]",
                        )
                    ]
                ),
                f"n{prefix}BackgroundDeltaPhiMetJetLeadingVsMetMinusOnePt_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetMinusOnePt_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=f"{label} lepton-removed MET ({layer}) [GeV]",
                        ),
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundDeltaPhiMetJetLeadingVsMetMinusOnePt_{layer}",
                            bins=32,
                            start=0,
                            stop=3.2,
                            label=(
                                f"{label} delta phi(leading jet, lepton-removed MET) "
                                f"({layer})"
                            ),
                        ),
                    ]
                ),
                f"n{prefix}BackgroundDeltaPhiMetJetLeadingVsMetNoMuPt_{layer}": HistConf(
                    [
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundMetNoMuPt_{layer}",
                            bins=100,
                            start=0,
                            stop=1000,
                            label=f"{label} MET no mu ({layer}) [GeV]",
                        ),
                        Axis(
                            coll="events",
                            field=f"n{prefix}BackgroundDeltaPhiMetJetLeadingVsMetNoMuPt_{layer}",
                            bins=32,
                            start=0,
                            stop=3.2,
                            label=f"{label} delta phi(leading jet, MET no mu) ({layer})",
                        ),
                    ]
                ),
            }
        )

fiducial_map_variables = {}
for prefix, label in (
    ("Electron", "electron"),
    ("Muon", "muon"),
):
    for stage, stage_label in (("Before", "before veto"), ("After", "after veto")):
        fiducial_map_variables[f"{label}Fiducial{stage}_eta_phi"] = HistConf(
            [
                Axis(
                    coll=f"{prefix}Fiducial{stage}",
                    field="probe_eta",
                    bins=60,
                    start=-3.0,
                    stop=3.0,
                    label=f"{label} fiducial-map probe eta ({stage_label})",
                ),
                Axis(
                    coll=f"{prefix}Fiducial{stage}",
                    field="probe_phi",
                    bins=64,
                    start=-3.2,
                    stop=3.2,
                    label=f"{label} fiducial-map probe phi ({stage_label})",
                ),
            ],
            only_categories=["inclusive"],
        )

tau_trigger_probability_variables = {
    "nTauTriggerProbabilityDenominator": _event_count_hist(
        "nTauTriggerProbabilityDenominator",
        "N(events passing tau-trigger eta legs and the single-muon trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityNumerator": _event_count_hist(
        "nTauTriggerProbabilityNumerator",
        "N(events passing tau-trigger eta legs and the muon+tau cross-trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityMuonEtaLeg": _event_count_hist(
        "nTauTriggerProbabilityMuonEtaLeg",
        "N(events with at least one muon |eta| < 2.1)",
        bins=2,
    ),
    "nTauTriggerProbabilityTauEtaLeg": _event_count_hist(
        "nTauTriggerProbabilityTauEtaLeg",
        "N(events with at least one tau |eta| < 2.1)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodTau": _event_count_hist(
        "nTauTriggerProbabilityGoodTau",
        "N(events with at least one Table-27 hadronic tau)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodMuon": _event_count_hist(
        "nTauTriggerProbabilityGoodMuon",
        "N(events with at least one tight isolated muon tag)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodDenominator": _event_count_hist(
        "nTauTriggerProbabilityGoodDenominator",
        "N(good tau and good muon, single-muon trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodNumerator": _event_count_hist(
        "nTauTriggerProbabilityGoodNumerator",
        "N(good tau and good muon, muon+tau cross-trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodNumeratorAndDenominator": _event_count_hist(
        "nTauTriggerProbabilityGoodNumeratorAndDenominator",
        "N(good tau and good muon, cross-trigger and single-muon trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodDenominatorIsoMu20": _event_count_hist(
        "nTauTriggerProbabilityGoodDenominatorIsoMu20",
        "N(good tau and good muon, IsoMu20)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodNumeratorIsoMu20HPS27": _event_count_hist(
        "nTauTriggerProbabilityGoodNumeratorIsoMu20HPS27",
        "N(good tau and good muon, IsoMu20 eta2p1 HPS27 cross-trigger)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodTauCrossHPS30": _event_count_hist(
        "nTauTriggerProbabilityGoodTauCrossHPS30",
        "N(good tau, IsoMu24 eta2p1 HPS30 cross-trigger; no muon requirement)",
        bins=2,
    ),
    "nTauTriggerProbabilityGoodTauCrossHPS27": _event_count_hist(
        "nTauTriggerProbabilityGoodTauCrossHPS27",
        "N(good tau, IsoMu20 eta2p1 HPS27 cross-trigger; no muon requirement)",
        bins=2,
    ),
}


# Candidate-level diagnostics for the tracks in events counted by the fake
# background N_sideband numerator.  The six hit-pattern components identify
# which pixel/strip subdetectors supplied the measured layers; dE/dx is shown
# separately in each exclusive signal-region layer bin.
fake_sideband_track_variables = {}
_fake_hit_pattern_fields = {
    "hp_pixelBarrelLayersWithMeasurement": "pixel barrel layers with hits",
    "hp_pixelEndcapLayersWithMeasurement": "pixel endcap layers with hits",
    "hp_stripTIBLayersWithMeasurement": "TIB layers with hits",
    "hp_stripTIDLayersWithMeasurement": "TID layers with hits",
    "hp_stripTOBLayersWithMeasurement": "TOB layers with hits",
    "hp_stripTECLayersWithMeasurement": "TEC layers with hits",
}
for control_key, control_label in (("ZMuMu", r"Z$\to\mu\mu$"), ("Zee", r"Z$\to ee$")):
    for layer in (*pveto_layers, "combinedBins"):
        collection = f"Fake{control_key}SidebandTrack_{layer}"
        for suffix, description in (
            ("Candidates", "all sideband candidates"),
            ("HighPurityCandidates", "high-purity sideband candidates"),
        ):
            fake_sideband_track_variables[
                f"nFake{control_key}Sideband{suffix}_{layer}"
            ] = _event_count_hist(
                f"nFake{control_key}Sideband{suffix}_{layer}",
                f"N({control_label} {description}, {layer})",
                bins=20,
            )
        for field, field_label in _fake_hit_pattern_fields.items():
            fake_sideband_track_variables[
                f"fake{control_key}Sideband_{layer}_{field}"
            ] = HistConf(
                [
                    Axis(
                        coll=collection,
                        field=field,
                        bins=11,
                        start=-0.5,
                        stop=10.5,
                        label=f"{control_label} sideband {field_label} ({layer})",
                    )
                ],
                only_categories=["inclusive"],
            )
        for field, detector in (("dEdxPixel", "pixel"), ("dEdxStrip", "strip")):
            fake_sideband_track_variables[
                f"fake{control_key}Sideband_{layer}_{field}"
            ] = HistConf(
                [
                    Axis(
                        coll=collection,
                        field=field,
                        bins=100,
                        start=0.0,
                        stop=20.0,
                        label=(
                            f"{control_label} sideband {detector} dE/dx "
                            f"({layer}) [MeV/mm]"
                        ),
                    )
                ],
                only_categories=["inclusive"],
            )
        if layer != "combinedBins":
            for hit_field, detector, dedx_field in (
                ("hp_pixelBarrelLayersWithMeasurement", "pixel barrel", "dEdxPixel"),
                ("hp_pixelEndcapLayersWithMeasurement", "pixel endcap", "dEdxPixel"),
                ("hp_stripTIBLayersWithMeasurement", "TIB", "dEdxStrip"),
                ("hp_stripTIDLayersWithMeasurement", "TID", "dEdxStrip"),
                ("hp_stripTOBLayersWithMeasurement", "TOB", "dEdxStrip"),
                ("hp_stripTECLayersWithMeasurement", "TEC", "dEdxStrip"),
            ):
                fake_sideband_track_variables[
                    f"fake{control_key}Sideband_{layer}_{dedx_field}_vs_{hit_field}"
                ] = HistConf(
                    [
                        Axis(
                            coll=collection,
                            field=hit_field,
                            bins=11,
                            start=-0.5,
                            stop=10.5,
                            label=f"{detector} layers with measurement",
                        ),
                        Axis(
                            coll=collection,
                            field=dedx_field,
                            bins=78,
                            start=0.5,
                            stop=20.0,
                            label=f"{detector} dE/dx",
                        ),
                    ],
                    only_categories=["inclusive"],
                )


# Dedicated, sparse sideband study of the variables entering the CMS track
# high-purity decision. The workflow builds one pre-highPurity track collection;
# native CartesianSelection categories apply the before/pass and layer masks.
high_purity_study_variables = {}

# Fake-track candidates have long momentum and fit-quality tails.  Variable
# binning preserves useful resolution in the core without silently collapsing
# most candidates into overflow.  Underflow and overflow are still retained
# and reported by the plotting command.
_high_purity_pt_edges = (
    [float(value) for value in range(50, 601, 5)]
    + [float(value) for value in range(620, 1201, 20)]
    + [float(value) for value in range(1300, 3001, 100)]
    + [float(value) for value in range(3500, 10001, 500)]
)
_high_purity_pt_err_edges = (
    [float(value) for value in range(0, 101)]
    + [float(value) for value in range(105, 501, 5)]
    + [float(value) for value in range(520, 2001, 20)]
    + [float(value) for value in range(2100, 10001, 100)]
)
_high_purity_features = {
    "pt": (_high_purity_pt_edges, None, None, r"track $p_T$ [GeV]"),
    "eta": (84, -2.1, 2.1, r"track $\eta$"),
    "phi": (64, -3.2, 3.2, r"track $\phi$"),
    "trackPtErr": (_high_purity_pt_err_edges, None, None, r"$\delta p_T$ [GeV]"),
    "trackEtaErr": (100, 0.0, 0.05, r"$\delta\eta$"),
    "trackPhiErr": (100, 0.0, 0.05, r"$\delta\phi$ [rad]"),
    "innerPx": (120, -600.0, 600.0, r"inner-state $p_x$ [GeV]"),
    "innerPy": (120, -600.0, 600.0, r"inner-state $p_y$ [GeV]"),
    "innerPz": (160, -1600.0, 1600.0, r"inner-state $p_z$ [GeV]"),
    "innerPt": (100, 50.0, 550.0, r"inner-state $p_T$ [GeV]"),
    "outerPx": (120, -600.0, 600.0, r"outer-state $p_x$ [GeV]"),
    "outerPy": (120, -600.0, 600.0, r"outer-state $p_y$ [GeV]"),
    "outerPz": (160, -1600.0, 1600.0, r"outer-state $p_z$ [GeV]"),
    "outerPt": (100, 0.0, 550.0, r"outer-state $p_T$ [GeV]"),
    "dxyBS": (200, -1.0, 1.0, r"$d_0$ (beamspot) [cm]"),
    "dzBS": (240, -30.0, 30.0, r"$d_z$ (beamspot) [cm]"),
    "dxyClosestPV": (100, -0.5, 0.5, r"$d_0$ (closest PV) [cm]"),
    "dzClosestPV": (100, -0.5, 0.5, r"$d_z$ (closest PV) [cm]"),
    "dxyBSErr": (100, 0.0, 0.1, r"$\delta d_0$ (beamspot) [cm]"),
    "dzBSErr": (100, 0.0, 0.1, r"$\delta d_z$ (beamspot) [cm]"),
    "dxyClosestPVErr": (100, 0.0, 0.1, r"$\delta d_0$ (closest PV) [cm]"),
    "dzClosestPVErr": (100, 0.0, 0.1, r"$\delta d_z$ (closest PV) [cm]"),
    "trackChi2": (500, 0.0, 500.0, r"track $\chi^2$"),
    "trackNdof": (81, -0.5, 80.5, r"track ndof"),
    "trackNormalizedChi2": (400, 0.0, 100.0, r"track $\chi^2$/ndof"),
    "hp_nValidPixelHits": (16, -0.5, 15.5, "valid pixel hits"),
    "hp_nValidStripHits": (31, -0.5, 30.5, "valid strip hits"),
    "hp_nLostHitsInner": (11, -0.5, 10.5, "missing hits before innermost hit"),
    "hp_nLostHitsOuter": (16, -0.5, 15.5, "missing hits after outermost hit"),
    "hp_trackerLayersTotallyOffOrBadInner": (11, -0.5, 10.5, "inactive layers before innermost hit"),
    "hp_trackerLayersTotallyOffOrBadOuter": (16, -0.5, 15.5, "inactive layers after outermost hit"),
    "missingMiddleHits": (11, -0.5, 10.5, "layers without hits on track body"),
    "trackAlgo": (31, -1.5, 29.5, "track algorithm / iteration flag"),
    "trackOriginalAlgo": (31, -1.5, 29.5, "original track algorithm / iteration flag"),
}
if category_mode == "high_purity_study":
    _study_control_key = "ZMuMu" if fake_track_control_mode == "zmumu" else "Zee"
    _study_categories = [
        f"high_purity_{selection}_{layer}"
        for selection in ("before", "pass")
        for layer in high_purity_study_layers
    ]
    for _field, (_bins, _start, _stop, _label) in _high_purity_features.items():
        high_purity_study_variables[
            f"highPurityStudy{_study_control_key}_{_field}"
        ] = HistConf(
            [
                Axis(
                    coll="HighPurityStudyTrack",
                    field=_field,
                    bins=_bins,
                    start=_start,
                    stop=_stop,
                    label=_label,
                )
            ],
            only_categories=_study_categories,
        )


# Optional hit-level companion to the track-level high-purity study.  Each
# collection contains only DeDxHitInfo rows associated with the requested
# sideband-track population, so the ordinary inclusive event category can fill
# it without mixing track-shaped and hit-shaped Cartesian masks.
high_purity_dedx_hit_variables = {}
_high_purity_dedx_hit_features = {
    "isoTrackIdx": (51, -0.5, 50.5, "source IsoTrack row index"),
    "hitIdx": (51, -0.5, 50.5, "index in DeDxHitInfo payload"),
    "detId": (500, 2.5e8, 5.0e8, "raw tracker detector ID"),
    "subdet": (6, 0.5, 6.5, "tracker subdetector code"),
    "layer": (10, 0.5, 10.5, "barrel layer or endcap disk/wheel"),
    "side": (3, -0.5, 2.5, "tracker side code"),
    "isPixel": (2, -0.5, 1.5, "is pixel hit"),
    "type": (11, -0.5, 10.5, "DeDxHitInfo hit type"),
    "passesStripShapeSelection": (2, -0.5, 1.5, "passes strip-shape selection"),
    "charge": (400, 0.0, 2.0e5, "cluster charge"),
    "pathLength": (300, 0.0, 0.30, "path length through active material"),
    "dEdx": (250, 0.0, 50.0, r"per-hit dE/dx [MeV/mm]"),
    "localX": (300, -15.0, 15.0, "hit local x"),
    "localY": (300, -15.0, 15.0, "hit local y"),
    "pixelSize": (31, -0.5, 30.5, "pixel cluster size"),
    "pixelSizeX": (21, -0.5, 20.5, "pixel cluster size in local x"),
    "pixelSizeY": (31, -0.5, 30.5, "pixel cluster size in local y"),
}
_high_purity_dedx_hit_2d_features = {
    "type": _high_purity_dedx_hit_features["type"],
    "stripPassesShapeSelection": (
        2, -0.5, 1.5, "strip hit passes shape selection"
    ),
    "charge": _high_purity_dedx_hit_features["charge"],
    "pathLength": _high_purity_dedx_hit_features["pathLength"],
    "dEdx": _high_purity_dedx_hit_features["dEdx"],
    "localX": _high_purity_dedx_hit_features["localX"],
    "localY": _high_purity_dedx_hit_features["localY"],
    "pixelSize": _high_purity_dedx_hit_features["pixelSize"],
    "pixelSizeX": _high_purity_dedx_hit_features["pixelSizeX"],
    "pixelSizeY": _high_purity_dedx_hit_features["pixelSizeY"],
}
_high_purity_dedx_track_features = {
    "nRetainedDeDxHits": (
        31, -0.5, 30.5, "retained dE/dx hits on track"
    ),
    "nRetainedDeDxHitsMinusLayers": (
        31, -10.5, 20.5, "retained dE/dx hits minus measured layers"
    ),
    "dEdxMedian": (100, 0.0, 50.0, r"median per-hit dE/dx [MeV/mm]"),
    "dEdxTruncatedMeanDropMaximum": (
        100, 0.0, 50.0,
        r"mean per-hit dE/dx after dropping maximum [MeV/mm]",
    ),
    "dEdxMaximum": (100, 0.0, 50.0, r"maximum per-hit dE/dx [MeV/mm]"),
    "dEdxStdDev": (100, 0.0, 25.0, r"per-track dE/dx standard deviation [MeV/mm]"),
    "dEdxRange": (100, 0.0, 50.0, r"per-track dE/dx range [MeV/mm]"),
    "dEdxMaximumOverMedian": (
        100, 0.0, 20.0, "maximum / median per-hit dE/dx"
    ),
    "nDeDxHitsAbove10": (16, -0.5, 15.5, r"dE/dx hits $\geq10$ MeV/mm"),
    "nDeDxHitsAbove20": (16, -0.5, 15.5, r"dE/dx hits $\geq20$ MeV/mm"),
    "nStripDeDxHits": (16, -0.5, 15.5, "retained strip dE/dx hits"),
    "nStripShapeFailures": (
        16, -0.5, 15.5, "strip hits failing shape selection"
    ),
    "stripShapeFailureFraction": (
        21, -0.025, 1.025, "fraction of strip hits failing shape selection"
    ),
}
signal_dedx_track_variables = {}
if category_mode == "signal_acceptance" and enable_signal_dedx_histograms:
    for _layer in signal_dedx_layers:
        _collection = f"SignalDeDxTrack_{_layer}"
        _prefix = f"signalDeDxTrack_{_layer}"
        for _field, (_bins, _start, _stop, _label) in (
            _high_purity_dedx_track_features.items()
        ):
            signal_dedx_track_variables[f"{_prefix}_{_field}"] = HistConf(
                [
                    Axis(
                        coll=_collection,
                        field=_field,
                        bins=_bins,
                        start=_start,
                        stop=_stop,
                        label=_label,
                    )
                ],
                only_categories=["inclusive"],
            )
search_region_yield_variables = {}
if category_mode == "search_region":
    # Pure counting experiment: one bin wide enough to hold every event that
    # already passed the category's selection, so the histogram's single-bin
    # yield *is* the rate Datacard.rate() reads -- no shape variable intended
    # (see pocketcoffea-datacards-limits' datacard-api.md for how Datacard
    # slices this per category). METNoMu_pt is used only as a stable,
    # always-present event-level field to bin on; its distribution within
    # the bin is irrelevant since there is only one bin.
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
        search_region_yield_variables[f"searchRegionYield_{_layer}"] = HistConf(
            [
                Axis(
                    coll="AnalysisEvent",
                    field="METNoMu_pt",
                    bins=1,
                    start=0.0,
                    stop=13000.0,
                    label="search-region yield (1-bin counting)",
                )
            ],
            # Must match search_region's actual final-stage category name
            # (see the category_mode == "search_region" branch above) -- this
            # previously pointed at signal_selection_without_high_purity_<layer>,
            # a category search_region stopped producing once it switched to
            # requiring high purity, silently leaving this histogram empty.
            only_categories=[f"disappearing_track_{_layer}"],
        )
met_trigger_efficiency_variables = {}
if category_mode == "met_trigger_efficiency":
    # Fine binning; the efficiency script merges bins.
    met_trigger_efficiency_variables["metTriggerEfficiency_METNoMu"] = HistConf(
        [Axis(coll="AnalysisEvent", field="METNoMu_pt", bins=200, start=0.0, stop=1000.0,
              label=r"$p_{T}^{miss,\mu\!\!\!/}$ [GeV]")],
        only_categories=["met_trigger_denominator", "met_trigger_numerator"],
    )
signal_trigger_turnon_variables = {}
if category_mode == "signal_trigger_turnon":
    # Same fine binning as metTriggerEfficiency_METNoMu; the turn-on script merges to the SF bins.
    signal_trigger_turnon_variables["signalTriggerTurnOn_METNoMu"] = HistConf(
        [Axis(coll="AnalysisEvent", field="METNoMu_pt", bins=200, start=0.0, stop=1000.0,
              label=r"$p_{T}^{miss,\mu\!\!\!/}$ [GeV]")],
        only_categories=[f"turnon_{_kind}_{_layer}" for _kind in ("denominator", "numerator")
                         for _layer in ("NLayers4", "NLayers5", "NLayers6plus")],
    )

if category_mode == "met_trigger_efficiency" and enable_trigger_path_histograms:
    for _path in met_hlt.params["paths"]:
        met_trigger_efficiency_variables[f"metTriggerEfficiency_path_{_path}"] = HistConf(
            [Axis(coll="events", field=f"METTriggerPathMETNoMu_{_path}", bins=200, start=0.0, stop=1000.0,
                  label=f"MET-no-mu, denominator events firing HLT_{_path} [GeV]")],
            only_categories=["met_trigger_denominator"],
        )

angular_variables = {}
if enable_angular_histograms and category_mode == "fake_tracks" and fake_track_control_mode == "basic":
    angular_variables["angular_dijetMaxDeltaPhi"] = HistConf(
        [Axis(coll="AnalysisEvent", field="dijetMaxDeltaPhi", bins=32, start=0.0, stop=3.2,
              label=r"max $|\Delta\phi_{jet,jet}|$")],
        only_categories=["basic_no_angular"],
    )
    angular_variables["angular_leadingJetMETNoMuDeltaPhi"] = HistConf(
        [Axis(coll="AnalysisEvent", field="leadingJetMETNoMuDeltaPhi", bins=32, start=0.0, stop=3.2,
              label=r"$|\Delta\phi$(leading jet, MET-no-mu)$|$")],
        only_categories=["basic_no_angular"],
    )

isr_zmumu_variables = {}
if category_mode == "isr_zmumu":
    # Fine binning; the scale-factor script merges bins to the target statistical precision.
    isr_zmumu_variables["isrZMuMu_pt"] = HistConf(
        [Axis(coll="ISRZMuMu", field="pt", bins=500, start=0.0, stop=1000.0,
              label=r"$p_{T}(\mu\mu)$ [GeV]")],
        only_categories=["isr_zmumu", "isr_zmumu_jet"],
    )
    isr_zmumu_variables["isrZMuMu_mass"] = HistConf(
        [Axis(coll="ISRZMuMu", field="mass", bins=40, start=71.0, stop=111.0,
              label=r"$m(\mu\mu)$ [GeV]")],
        only_categories=["isr_zmumu", "isr_zmumu_jet"],
    )
    isr_zmumu_variables["isrZMuMu_METNoMu"] = HistConf(
        [Axis(coll="AnalysisEvent", field="METNoMu_pt", bins=100, start=0.0, stop=1000.0,
              label=r"$p_{T}^{miss,\mu\!\!\!/}$ [GeV]")],
        only_categories=["isr_zmumu", "isr_zmumu_jet"],
    )

missing_hits_control_variables = {}
if category_mode == "missing_hits_control":
    # Inputs to the missing-hits correction fits, one entry per selected
    # track (legacy MuonCtrlSelectionPlotter/HitsSystematicsCtrlSelectionPlotter
    # "Track Plots"). The fits take data's 1D projection and MC's full
    # histogram, as legacy findMissing{Outer,Middle}HitsCorrection.py did:
    # - outer: trackNHitsStripLayersVsTOBLayersVsMissingOuter
    #   (x missing outer, y TOB layers, z strip layers with measurement);
    # - middle: trackNHitsStripLayersVsMissingMiddle (x missing middle,
    #   y strip layers), without the missing inner/middle requirements;
    # - inner/middle systematics: trackNHitsMissingMiddleVsInner.
    def _missing_hits_axis(coll, field, label, nmax):
        return Axis(
            coll=coll,
            field=field,
            bins=nmax + 1,
            start=-0.5,
            stop=nmax + 0.5,
            label=label,
        )

    missing_hits_control_variables[
        "missingHitsMuonCtrl_missingOuter_TOBLayers_stripLayers"
    ] = HistConf(
        [
            _missing_hits_axis(
                "MissingHitsMuonCtrlTrack", "missingOuterHits",
                "missing outer hits", 15,
            ),
            _missing_hits_axis(
                "MissingHitsMuonCtrlTrack", "hp_stripTOBLayersWithMeasurement",
                "TOB layers with measurement", 15,
            ),
            _missing_hits_axis(
                "MissingHitsMuonCtrlTrack", "hp_stripLayersWithMeasurement",
                "strip layers with measurement", 20,
            ),
        ],
        only_categories=["missing_hits_muon_ctrl"],
    )
    missing_hits_control_variables[
        "missingHitsNoInnerMiddle_missingMiddle_stripLayers"
    ] = HistConf(
        [
            _missing_hits_axis(
                "MissingHitsCtrlTrackNoInnerMiddle", "missingMiddleHits",
                "missing middle hits", 15,
            ),
            _missing_hits_axis(
                "MissingHitsCtrlTrackNoInnerMiddle", "hp_stripLayersWithMeasurement",
                "strip layers with measurement", 20,
            ),
        ],
        only_categories=["missing_hits_ctrl_no_inner_middle"],
    )
    missing_hits_control_variables[
        "missingHitsNoInnerMiddle_missingMiddle_missingInner"
    ] = HistConf(
        [
            _missing_hits_axis(
                "MissingHitsCtrlTrackNoInnerMiddle", "missingMiddleHits",
                "missing middle hits", 15,
            ),
            _missing_hits_axis(
                "MissingHitsCtrlTrackNoInnerMiddle", "missingInnerHits",
                "missing inner hits", 15,
            ),
        ],
        only_categories=["missing_hits_ctrl_no_inner_middle"],
    )
if category_mode == "high_purity_study" and enable_high_purity_dedx_histograms:
    _study_control_key = "ZMuMu" if fake_track_control_mode == "zmumu" else "Zee"
    high_purity_dedx_hit_variables[
        f"highPurityStudy{_study_control_key}DeDxHit_nIsoTrackDeDxHit"
    ] = HistConf(
        [
            Axis(
                coll="events",
                field="nIsoTrackDeDxHit",
                bins=101,
                start=-0.5,
                stop=100.5,
                label="N(IsoTrackDeDxHit rows in sideband event)",
            )
        ],
        only_categories=["inclusive"],
    )
    for _layer in high_purity_study_layers:
        for _selection in ("pass",):
            _collection = f"HighPurityStudyDeDxHit_{_selection}_{_layer}"
            _track_collection = (
                f"HighPurityStudyDeDxTrack_{_selection}_{_layer}"
            )
            _prefix = (
                f"highPurityStudy{_study_control_key}DeDxHit_"
                f"{_selection}_{_layer}"
            )
            _track_prefix = (
                f"highPurityStudy{_study_control_key}DeDxTrack_"
                f"{_selection}_{_layer}"
            )
            for _field, (_bins, _start, _stop, _label) in (
                _high_purity_dedx_track_features.items()
            ):
                high_purity_dedx_hit_variables[
                    f"{_track_prefix}_{_field}"
                ] = HistConf(
                    [
                        Axis(
                            coll=_track_collection,
                            field=_field,
                            bins=_bins,
                            start=_start,
                            stop=_stop,
                            label=_label,
                        )
                    ],
                    only_categories=["inclusive"],
                )
            high_purity_dedx_hit_variables[f"{_prefix}_nHits"] = HistConf(
                [
                    Axis(
                        coll="events",
                        field=f"n{_collection}",
                        bins=101,
                        start=-0.5,
                        stop=100.5,
                        label="N(associated retained dE/dx hits in event)",
                    )
                ],
                only_categories=["inclusive"],
            )
            for _field, (_bins, _start, _stop, _label) in (
                _high_purity_dedx_hit_features.items()
            ):
                high_purity_dedx_hit_variables[f"{_prefix}_{_field}"] = HistConf(
                    [
                        Axis(
                            coll=_collection,
                            field=_field,
                            bins=_bins,
                            start=_start,
                            stop=_stop,
                            label=_label,
                        )
                    ],
                    only_categories=["inclusive"],
                )
            high_purity_dedx_hit_variables[
                f"{_prefix}_subdet_vs_layer"
            ] = HistConf(
                [
                    Axis(
                        coll=_collection,
                        field="subdet",
                        bins=6,
                        start=0.5,
                        stop=6.5,
                        label="tracker subdetector code",
                    ),
                    Axis(
                        coll=_collection,
                        field="layer",
                        bins=10,
                        start=0.5,
                        stop=10.5,
                        label="layer/disk/wheel number",
                    ),
                ],
                only_categories=["inclusive"],
            )
            for _field, (_bins, _start, _stop, _label) in (
                _high_purity_dedx_hit_2d_features.items()
            ):
                high_purity_dedx_hit_variables[
                    f"{_prefix}_{_field}_vs_detectorLayer"
                ] = HistConf(
                    [
                        Axis(
                            coll=_collection,
                            field="detectorLayer",
                            bins=60,
                            start=9.5,
                            stop=69.5,
                            label="encoded detector layer (10*subdet + layer)",
                        ),
                        Axis(
                            coll=_collection,
                            field=_field,
                            bins=_bins,
                            start=_start,
                            stop=_stop,
                            label=_label,
                        ),
                    ],
                    only_categories=["inclusive"],
                )


sideband_event_columns = {
    "common": {"inclusive": [], "bycategory": {}},
    "bysample": {},
}
_sideband_manifest_track_fields = [
    "isoTrackIdx",
    "pt",
    "eta",
    "phi",
    "charge",
    "dxy",
    "dz",
    "isHighPurityTrack",
    "hp_nValidHits",
    "hp_nValidPixelHits",
    "hp_trackerLayersWithMeasurement",
    "missingInnerHits",
    "missingMiddleHits",
    "missingOuterHits",
    "pfRelIso03_chg",
    "caloEnergy",
    "dEdxPixel",
    "dEdxStrip",
]
if (
    enable_fake_sideband_histograms
    and category_mode == "fake_tracks"
    and fake_track_control_mode in ("zmumu", "zee")
):
    _manifest_control_key = "ZMuMu" if fake_track_control_mode == "zmumu" else "Zee"
    for _manifest_layer in pveto_layers:
        _manifest_category = (
            f"fake_{fake_track_control_mode}_sideband_{_manifest_layer}"
        )
        sideband_event_columns["common"]["bycategory"][_manifest_category] = [
            ColOut(
                "events",
                ["run", "luminosityBlock", "event"],
                store_size=False,
            ),
            ColOut(
                f"Fake{_manifest_control_key}SidebandTrack_{_manifest_layer}",
                _sideband_manifest_track_fields,
                flatten=True,
                store_size=True,
            ),
        ]

_d0_track_table_fields = [
    # impact parameters
    "dxy", "dxyErr", "dz", "dzErr", "dxyBS", "dzBS", "dxyClosestPV", "dzClosestPV", "closestPVIdx", "fromPV",
    # kinematics and fit quality
    "pt", "eta", "phi", "charge", "trackPtErr", "trackChi2", "trackNdof", "trackNormalizedChi2",
    "trackAlgo", "trackOriginalAlgo", "isPFcand", "isFromLostTrack", "isHighPurityTrack", "isTightTrack", "pdgId",
    # hit pattern
    "layerBin", "hp_trackerLayersWithMeasurement", "hp_pixelLayersWithMeasurement", "hp_nValidPixelHits",
    "hp_nValidHits", "hp_nValidStripHits", "missingInnerHits", "missingMiddleHits", "missingOuterHits",
    # dE/dx, isolation, calorimeter
    "dEdxPixel", "dEdxStrip", "dEdxMaximumOverMedian", "dEdxMedian", "dEdxMaximum", "nRetainedDeDxHits",
    "pfRelIso03_chg", "pfRelIso03_all", "miniPFRelIso_all", "caloEm", "caloHad", "caloEnergy",
    "minDRToMaskedEcal",
    # nearby objects
    "dRMinJet", "dRMinElectron", "dRMinMuon", "dRMinTauHad", "dRMinVetoElectron", "dRMinLooseMuon",
    "dRMinTag", "nTagLeptons",
    # event-level (broadcast per track)
    "run", "luminosityBlock", "event", "npvs", "npvsGood", "puppiMetPt", "puppiMetPhi",
    "nMuonAll", "nElectronAll", "nMuonPt26", "nElectronPt25",
]
if (
    enable_fake_d0_track_table
    and category_mode == "fake_tracks"
    and fake_track_control_mode in ("zmumu", "zee")
):
    _table_key = "ZMuMu" if fake_track_control_mode == "zmumu" else "Zee"
    sideband_event_columns["common"]["bycategory"].setdefault(
        f"fake_{fake_track_control_mode}_control", []
    ).append(
        ColOut(f"Fake{_table_key}LayerStudyTrack", _d0_track_table_fields, flatten=True, store_size=True)
    )

# Opt-in per-event GenChargino columns for the signal search region, so a Run 2-style
# lifetime reweighting (legacy makeDatacards.py's TreeMaker loop) can be computed offline
# for any target ctau from one source sample. ColOut also stores each event's "weight",
# the same one the histograms are filled with, but NOT rescaled by sum_genweights
# (postprocess() only rescales variables/sumw/sumw2) -- divide by it when summing.
if category_mode == "search_region" and _env_flag("DISAPPTRKS_SEARCH_LIFETIME_COLUMNS"):
    sideband_event_columns["bysample"]["SIGNAL_Chargino"] = {
        "inclusive": [],
        "bycategory": {
            f"disappearing_track_{_layer}": [
                ColOut("GenChargino", ["ctau", "isDecayed", "Lxy"], flatten=True, store_size=True),
                # DISAPPTRKS_DEDX_SCAN: every selected track (dE/dx cut off), for an offline
                # working-point scan; nLayersScan is the count layer_mask bins on.
                *([ColOut("IsoTrackSearch", ["dedxMaxOverMedianScan", "nLayersScan"], flatten=True,
                          store_size=True)] if enable_dedx_scan else []),
            ]
            for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins")
        },
    }
# Debug, opt-in (2026-12-01): per-event MET-no-mu of the selected signal events in every variation pass, to check
# that the shape variations (e.g. the e/gamma/tau energy scales) really move MET in selected events.
if category_mode == "search_region" and _env_flag("DISAPPTRKS_SEARCH_MET_COLUMNS"):
    _signal_columns = sideband_event_columns["bysample"].setdefault(
        "SIGNAL_Chargino", {"inclusive": [], "bycategory": {}}
    )
    for _cat in ("basic_selection", *(f"disappearing_track_{_l}" for _l in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"))):
        _signal_columns["bycategory"].setdefault(_cat, []).append(
            ColOut("MetNoMu", ["pt", "phi"], flatten=False, store_size=False)
        )

if category_mode == "search_region" and search_missing_outer_columns:
    _signal_columns = sideband_event_columns["bysample"].setdefault(
        "SIGNAL_Chargino", {"inclusive": [], "bycategory": {}}
    )
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
        _signal_columns["bycategory"][f"disappearing_track_noMissOuter_{_layer}"] = [
            ColOut("GenChargino", ["ctau", "isDecayed"], flatten=True, store_size=True),
            ColOut(
                f"IsoTrackSearchNoMissOuter_{_layer}",
                ["missingOuterHits"],
                flatten=True,
                store_size=True,
            ),
        ]

if category_mode == "search_region" and search_lepton_veto_sf:
    _signal_columns = sideband_event_columns["bysample"].setdefault(
        "SIGNAL_Chargino", {"inclusive": [], "bycategory": {}}
    )
    for _layer in ("NLayers4", "NLayers5", "NLayers6plus", "combinedBins"):
        for _kind in ("loose", "loose_any_electron", "loose_any_muon"):
            _signal_columns["bycategory"][f"disappearing_track_vetoSF_{_kind}_{_layer}"] = [
                ColOut("GenChargino", ["ctau", "isDecayed"], flatten=True, store_size=True),
            ]
            # Opt-in (2026-12-02): kinematics of the loose-veto tracks, for the per-point POG loose-ID SF average.
            if _kind == "loose" and _env_flag("DISAPPTRKS_SEARCH_VETO_SF_TRACK_COLUMNS"):
                _signal_columns["bycategory"][f"disappearing_track_vetoSF_{_kind}_{_layer}"].append(
                    ColOut(f"IsoTrackSearchVetoSF_loose_{_layer}", ["pt", "eta", "phi"], flatten=True, store_size=True)
                )

if category_mode == "signal_acceptance":
    category_selection = CartesianSelection(
        multicuts=[
            MultiCut(
                name="high_purity_variant",
                cuts=signal_acceptance_variant_axis_cuts,
                cuts_names=[
                    "signal_cutflow_without_high_purity",
                    "signal_cutflow_with_high_purity",
                ],
            ),
            MultiCut(
                name="layer_bin",
                cuts=signal_acceptance_layer_axis_cuts,
                cuts_names=[
                    "NLayers4",
                    "NLayers5",
                    "NLayers6plus",
                    "combinedBins",
                ],
            ),
            MultiCut(
                name="cutflow_stage",
                cuts=signal_acceptance_stage_cuts,
                cuts_names=list(SIGNAL_ACCEPTANCE_CARTESIAN_FIELDS),
            ),
        ],
        common_cats=StandardSelection(selected_categories),
    )
elif category_mode == "high_purity_study":
    category_selection = CartesianSelection(
        multicuts=[
            MultiCut(
                name="high_purity_selection",
                cuts=high_purity_study_selection_axis_cuts,
                cuts_names=["high_purity_before", "high_purity_pass"],
            ),
            MultiCut(
                name="layer_bin",
                cuts=[
                    high_purity_study_layer_axis_cuts[layer]
                    for layer in high_purity_study_layers
                ],
                cuts_names=list(high_purity_study_layers),
            ),
        ],
        common_cats=StandardSelection(selected_categories),
    )
elif active_diagnostic_categories:
    category_selection = CartesianSelection(
        multicuts=[
            MultiCut(
                name="diagnostic_cutflow",
                cuts=[
                    category_cut_list[0]
                    for category_cut_list in active_diagnostic_categories.values()
                ],
                cuts_names=list(active_diagnostic_categories.keys()),
            ),
        ],
        common_cats=StandardSelection(selected_categories),
    )
else:
    category_selection = StandardSelection(selected_categories)


# Opt-in signal pileup reweighting (SIG-01) with its up/down variation (SYST-03):
# PocketCoffea's built-in "pileup" weight from the LUM puWeights correctionlib files
# (parameters/pileup.yaml, keyed by the dataset "year" metadata). Scoped to
# SIGNAL_Chargino so data and background modes are untouched; off by default so
# existing outputs stay byte-identical. With it on, columns outputs also carry
# weight_variation_pileupUp/Down beside "weight" (same sum_genweights caveat).
enable_signal_pileup = _env_flag("DISAPPTRKS_SIGNAL_PILEUP")
# DISAPPTRKS_PILEUP_TARGET_YEAR=2024|2025|2026 swaps "pileup" for
# "pileup_target" (pileup_weights.py): Summer23BPix (2023D) MC reweighted to
# that year's data pileup profile instead of 2023D's, for the 2023D MC that
# stands in for 2024-2026 (signal yields and missing-hits fits alike).
# Raises on any MC sample that is not 2023_postBPix.
pileup_target_year = os.environ.get("DISAPPTRKS_PILEUP_TARGET_YEAR")
weights_classes = common_weights
pileup_weight_name = "pileup"
if pileup_target_year:
    weights_classes = [
        *common_weights,
        pileup_weights.make_pileup_target_weight(
            pileup_target_year, pileup_weights.load_payload()
        ),
    ]
    pileup_weight_name = "pileup_target"
signal_pileup_bysample = (
    {"SIGNAL_Chargino": {"inclusive": [pileup_weight_name]}}
    if enable_signal_pileup
    else {}
)
# The missing-hits correction fits compare data with pileup-reweighted
# background MC, as the legacy hits jobs did (applyPUReweighting=True,
# no missing-hits correction). Pileup is MC-only, so data is unaffected.
common_inclusive_weights = ["genWeight", "lumi", "XS"]
if category_mode in ("missing_hits_control", "isr_zmumu", "met_trigger_efficiency"):
    common_inclusive_weights.append(pileup_weight_name)
if category_mode == "fake_tracks" and (enable_fake_d0_sel_study or enable_ecalo_study):
    # d0 selection study / E_calo study on DY MC: pileup-reweighted (MC-only weight; data unaffected)
    common_inclusive_weights.append(pileup_weight_name)
if category_mode == "isr_zmumu":
    # Run 2 weightsWithMuonSF in the Z->mumu ISR study: muon tight ID, tight PF isolation and IsoMu24
    # trigger SFs (MUO-POG muon_Z.json via PocketCoffea), MC only, on the two selected Z muons; the
    # trigger SF on the leading one only (isr_weights.make_leading_muon_trigger_sf_weight).
    parameters.lepton_scale_factors.muon_sf.collection = "ISRZMuMuMuon"
    for _year in ("2022_preEE", "2022_postEE", "2023_preBPix", "2023_postBPix"):
        parameters.lepton_scale_factors.muon_sf.sf_name[_year].iso = "NUM_TightPFIso_DEN_TightID"
    weights_classes = [*weights_classes, isr_weights.make_leading_muon_trigger_sf_weight()]
    common_inclusive_weights += ["sf_mu_id", "sf_mu_iso", "sf_mu_trigger_leading"]
    signal_pileup_bysample = {}

# Opt-in signal ISR reweighting (SIG-07) with its up/down variation (SYST-05), Run 2 method
# (isr_weights.py: Z->mumu data/MC scale factor at the generator-level electroweakino-pair pT,
# one per MC campaign from the dataset year; 2023D's for the 2024-2026 template runs). Added
# next to the pileup weight for SIGNAL_Chargino; off by default, so outputs are unchanged.
enable_signal_isr = _env_flag("DISAPPTRKS_SIGNAL_ISR")
if enable_signal_isr:
    weights_classes = [
        *weights_classes,
        isr_weights.make_isr_weight(
            isr_weights.load_scale_factors(
                os.environ.get("DISAPPTRKS_ISR_SF_FILE", isr_weights.DEFAULT_PATH)
            )
        ),
    ]
    _signal_inclusive = signal_pileup_bysample.get("SIGNAL_Chargino", {}).get("inclusive", [])
    signal_pileup_bysample = {"SIGNAL_Chargino": {"inclusive": [*_signal_inclusive, "isr"]}}

# Opt-in signal MET-trigger scale factor (SIG-05) with its data/MC variations, Run 2 method (legacy
# TriggerWeightProducer grandOrWeight, in Run 2's default MC weights): Muon-data / W->lnu-MC efficiency of
# the MET trigger OR at the event's MET-no-mu (met_trigger_weights.py). Period from the dataset year, or the
# pileup target year for the 2023D-template runs. Off by default, so outputs are unchanged.
enable_signal_met_trigger = _env_flag("DISAPPTRKS_SIGNAL_MET_TRIGGER")
if enable_signal_met_trigger:
    weights_classes = [
        *weights_classes,
        met_trigger_weights.make_met_trigger_weight(
            met_trigger_weights.load_scale_factors(
                os.environ.get("DISAPPTRKS_MET_TRIGGER_SF_FILE", met_trigger_weights.DEFAULT_PATH)
            ),
            target_period=pileup_target_year,
        ),
    ]
    _signal_inclusive = signal_pileup_bysample.get("SIGNAL_Chargino", {}).get("inclusive", [])
    signal_pileup_bysample = {"SIGNAL_Chargino": {"inclusive": [*_signal_inclusive, "met_trigger_sf"]}}

# Higgsino production-mode weight (higgsino_weights.py, 2026-12-08): AMSB higgsino events are reweighted from the
# generated C1C1/C1N1/C1N2 mix to the theory cross-section mix (N1 and N2 degenerate, sigma = C1C1 + 2 x N1C1).
# Always on for SIGNAL_Chargino rather than opt-in, since a higgsino yield without it is wrong; it is exactly 1 for
# every dataset that is not AMSB higgsino, so wino outputs are unchanged. Nominal only (no variations), so it is
# added to the weights but not to the weight variations below.
weights_classes = [
    *weights_classes,
    higgsino_weights.make_higgsino_process_weight(
        higgsino_weights.load_table(os.environ.get("DISAPPTRKS_HIGGSINO_PROCESS_FILE", higgsino_weights.DEFAULT_PATH))
    ),
]
signal_weights_bysample = {
    **signal_pileup_bysample,
    "SIGNAL_Chargino": {
        "inclusive": [*signal_pileup_bysample.get("SIGNAL_Chargino", {}).get("inclusive", []), "higgsino_process"]
    },
}


# Opt-in official jet energy corrections (2026-10-28). The OSUv2 2023 data Nano was produced with
# 130X_dataRun3_PromptAnalysis_v1, whose JECs leave 2023C/D data jets ~10-15% low vs MC (Z+jet balance);
# PocketCoffea's JetsCalibrator recomputes Jet from raw with the default JME tags (Summer22(EE)_22Sep2023_V4,
# Summer23(BPix)Prompt23_V4; data incl. L2L3Residual, MC with JER smearing). Only the AK4 PUPPI "Jet"
# collection is recalibrated; MET/MetNoMu are NOT touched (separate follow-up). Off by default.
# DISAPPTRKS_PUPPI_METNOMU=1 (2026-10-28) additionally recomputes Type-1 PUPPI MET from RawPuppiMET with the same
# calibrated Jet + CorrT1METJet (PocketCoffea METCalibrator, JME NanoAOD recipe) and rebuilds MetNoMu from it plus
# the PF muons (workflow.apply_object_preselection) -- replacing the stored PF-MET-based OSUNano MetNoMu, whose 2023
# data Type-1 JEC is ~6-10 % low. Implies the jet calibration.
enable_puppi_met_no_mu = _env_flag("DISAPPTRKS_PUPPI_METNOMU")
enable_jet_calibration = _env_flag("DISAPPTRKS_JET_CALIBRATION") or enable_puppi_met_no_mu
analysis_calibrators = []
if enable_jet_calibration:
    from pocket_coffea.lib.calibrators.common import JetsCalibrator, METCalibrator

    for _jec_year in list(parameters.jets_calibration.collection.keys()):
        if not str(_jec_year).startswith("202"):
            parameters.jets_calibration.collection[_jec_year] = {"AK4PFchs": "Jet"}
        elif enable_puppi_met_no_mu:
            # the METCalibrator needs the calibrated low-pT CorrT1METJet (its rawFactor) as well
            parameters.jets_calibration.collection[_jec_year] = {
                "AK4PFPuppi": "Jet", "AK4CorrT1METJetPuppi": "CorrT1METJet"}
        else:
            parameters.jets_calibration.collection[_jec_year] = {"AK4PFPuppi": "Jet"}
    analysis_calibrators = [JetsCalibrator, METCalibrator] if enable_puppi_met_no_mu else [JetsCalibrator]
    if enable_puppi_met_no_mu and "2026" not in parameters.met_calibration:
        # PocketCoffea 0.9.13 ships no 2026 METCalibrator entry; 2026 Nano (v15) has the same PUPPI branches as 2025.
        parameters.met_calibration["2026"] = OmegaConf.to_container(parameters.met_calibration["2025"])

# Opt-in signal JES / JER / unclustered-MET systematics (W4, 2026-11-30), Run 2 method: rerun the signal
# selection with the jets shifted by the total JES uncertainty and by the JER smearing up/down
# (PocketCoffea's default "total_variation": AK4PFPuppi_JES_Total, AK4PFPuppi_JER; CorrT1METJet is
# merged with the PUPPI jets for variations, so the shifted low-pT jets enter Type-1 MET as well), and
# with the unclustered energy of PUPPI MET shifted up/down (METCalibrator unclust_En). MetNoMu is
# rebuilt from the varied PUPPI MET in apply_object_preselection, which runs per variation. Signal
# search_region only: each variation is a full extra pass over the events.
enable_signal_jetmet_syst = _env_flag("DISAPPTRKS_SIGNAL_JETMET_SYST")
shape_variations = {}
if enable_signal_jetmet_syst:
    if not enable_puppi_met_no_mu:
        raise ValueError("DISAPPTRKS_SIGNAL_JETMET_SYST=1 requires DISAPPTRKS_PUPPI_METNOMU=1")
    if category_mode != "search_region":
        raise ValueError("DISAPPTRKS_SIGNAL_JETMET_SYST=1 is only for the signal search_region mode")
    # e/gamma/tau energy-scale variations propagated to PUPPI MET (JME "leptons and photons"; muons cancel
    # in MET-no-mu). MC only, nominal untouched; runs after the METCalibrator. See
    # src/disapptrks/met_object_scale.py for the object selections and the jet-overlap (double-counting) rule.
    from disapptrks.met_object_scale import METObjectScaleCalibrator

    analysis_calibrators = [*analysis_calibrators, METObjectScaleCalibrator]
    shape_variations = {
        "common": {"inclusive": ["jet_calibration", "met_type1_calibration", "met_object_energy_scale"]}
    }


cfg = Configurator(
    parameters=parameters,
    datasets={
        "jsons": [dataset_json],
        "filter": dataset_filter,
    },
    workflow=DisappTrksProcessor,
    calibrators=analysis_calibrators,
    skim=skim_cuts,
    preselections=data_quality_cuts,
    categories=category_selection,
    # genWeight/lumi/XS give properly luminosity-and-cross-section-normalized
    # yields (previously every mode ran on raw, unweighted event counts --
    # sum_genweights rescaling happens automatically in the base processor's
    # postprocess(), not something to hand-roll here). isMC_only defaults to
    # True on all three, so WeightsManager skips them for data automatically
    # -- no bysample exclusion needed. weights_classes registers the full
    # common_weights bundle (pileup, lepton/jet SFs, ...) for future use;
    # only genWeight/lumi/XS are activated by default (plus pileup for
    # SIGNAL_Chargino with DISAPPTRKS_SIGNAL_PILEUP=1, and the higgsino production-mode
    # weight, 1 except for AMSB higgsino, see above).
    weights={"common": {"inclusive": common_inclusive_weights}, "bysample": signal_weights_bysample},
    weights_classes=weights_classes,
    variations={
        "weights": {"common": {"inclusive": []}, "bysample": signal_pileup_bysample},
        **({"shape": shape_variations} if shape_variations else {}),
    },
    variables=_variables_for_mode(category_mode, {
        **high_purity_study_variables,
        **high_purity_dedx_hit_variables,
        **signal_dedx_track_variables,
        **search_region_yield_variables,
        **missing_hits_control_variables,
        **isr_zmumu_variables,
        **met_trigger_efficiency_variables,
        **angular_variables,
        **signal_trigger_turnon_variables,
        **(fake_sideband_track_variables if enable_fake_sideband_histograms else {}),
        **fake_d0_study_variables,
        **w3_veto_sf_variables,
        "nIsoTrack": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrack",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(isolated tracks)",
                )
            ]
        ),
        "nIsoTrackProbe": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackProbe",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(probe tracks)",
                )
            ]
        ),
        "nMuonTag": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonTag",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(tight isolated muon tags)",
                )
            ]
        ),
        "nMuonVetoProbeTrack": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoProbeTrack",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(muon-veto probe tracks)",
                )
            ]
        ),
        "nMuonVetoTagProbePair": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePair",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(muon tag-probe pairs)",
                )
            ]
        ),
        "nMuonVetoTagProbePairOS": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairOS",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(OS muon tag-probe pairs)",
                )
            ]
        ),
        "nMuonVetoTagProbePairOSMass10": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairOSMass10",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(OS muon tag-probe pairs with mass > 10 GeV)",
                )
            ]
        ),
        "nMuonVetoTagProbePairSS": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairSS",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(SS muon tag-probe pairs)",
                )
            ]
        ),
        "nMuonVetoTagProbePairSSMass10": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairSSMass10",
                    bins=20,
                    start=0,
                    stop=20,
                    label="N(SS muon tag-probe pairs with mass > 10 GeV)",
                )
            ]
        ),
        "nMuonVetoTagProbePairZWindow": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairZWindow",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS muon tag-probe pairs in Z window)",
                )
            ]
        ),
        "nMuonVetoTagProbePairZWindowPass": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairZWindowPass",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS Z-window pairs passing muon veto)",
                )
            ]
        ),
        "nMuonVetoTagProbePairZWindowFail": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairZWindowFail",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS Z-window pairs failing muon veto)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairZWindowPass": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairZWindowPass",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS Z-window pairs passing muon Pveto numerator)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairZWindowPassNoFiducial": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairZWindowPassNoFiducial",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS Z-window muon Pveto numerator before fiducial maps)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairZWindowFiducialRejected": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairZWindowFiducialRejected",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(OS Z-window muon Pveto numerator rejected by fiducial maps)",
                )
            ]
        ),
        "nMuonVetoTagProbePairSSZWindow": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairSSZWindow",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window muon tag-probe pairs)",
                )
            ]
        ),
        "nMuonVetoTagProbePairSSZWindowPass": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairSSZWindowPass",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window pairs passing muon veto)",
                )
            ]
        ),
        "nMuonVetoTagProbePairSSZWindowFail": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonVetoTagProbePairSSZWindowFail",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window pairs failing muon veto)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairSSZWindowPass": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairSSZWindowPass",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window pairs passing muon Pveto numerator)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairSSZWindowPassNoFiducial": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairSSZWindowPassNoFiducial",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window muon Pveto numerator before fiducial maps)",
                )
            ]
        ),
        "nMuonPVetoTagProbePairSSZWindowFiducialRejected": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonPVetoTagProbePairSSZWindowFiducialRejected",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(SS Z-window muon Pveto numerator rejected by fiducial maps)",
                )
            ]
        ),
        "nElectronFiducialHotSpotsLoaded": HistConf(
            [
                Axis(
                    coll="events",
                    field="nElectronFiducialHotSpotsLoaded",
                    bins=100,
                    start=0,
                    stop=100,
                    label="N(electron fiducial-map hot spots loaded)",
                )
            ]
        ),
        "nMuonFiducialHotSpotsLoaded": HistConf(
            [
                Axis(
                    coll="events",
                    field="nMuonFiducialHotSpotsLoaded",
                    bins=100,
                    start=0,
                    stop=100,
                    label="N(muon fiducial-map hot spots loaded)",
                )
            ]
        ),
        **{
            f"nMuonVetoTagProbePairZWindow_{layer}": HistConf(
                [
                    Axis(
                        coll="events",
                        field=f"nMuonVetoTagProbePairZWindow_{layer}",
                        bins=10,
                        start=0,
                        stop=10,
                        label=f"N(OS Z-window pairs, {layer})",
                    )
                ]
            )
            for layer in pveto_layers
        },
        **{
            f"nMuonPVetoTagProbePairZWindowPass_{layer}": HistConf(
                [
                    Axis(
                        coll="events",
                        field=f"nMuonPVetoTagProbePairZWindowPass_{layer}",
                        bins=10,
                        start=0,
                        stop=10,
                        label=f"N(OS Z-window pairs passing muon Pveto numerator, {layer})",
                    )
                ]
            )
            for layer in pveto_layers
        },
        **{
            f"nMuonVetoTagProbePairSSZWindow_{layer}": HistConf(
                [
                    Axis(
                        coll="events",
                        field=f"nMuonVetoTagProbePairSSZWindow_{layer}",
                        bins=10,
                        start=0,
                        stop=10,
                        label=f"N(SS Z-window pairs, {layer})",
                    )
                ]
            )
            for layer in pveto_layers
        },
        **{
            f"nMuonPVetoTagProbePairSSZWindowPass_{layer}": HistConf(
                [
                    Axis(
                        coll="events",
                        field=f"nMuonPVetoTagProbePairSSZWindowPass_{layer}",
                        bins=10,
                        start=0,
                        stop=10,
                        label=f"N(SS Z-window pairs passing muon Pveto numerator, {layer})",
                    )
                ]
            )
            for layer in pveto_layers
        },
        **lepton_pair_count_variables,
        **lepton_background_count_variables,
        **pveto_ks_variables,
        **scaled_met_variables,
        **fiducial_map_variables,
        **tau_trigger_probability_variables,
        "nIsoTrackIsolated": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackIsolated",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(isolated tracks)",
                )
            ]
        ),
        "nIsoTrackCandidate": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackCandidate",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(candidate tracks)",
                )
            ]
        ),
        "nIsoTrackSearch": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackSearch",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(search tracks)",
                )
            ]
        ),
        "nIsoTrackSearchPreMissingOuter": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackSearchPreMissingOuter",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(search tracks before missing outer hit cut)",
                )
            ]
        ),
        "nIsoTrackSearchPreLeptonVeto": HistConf(
            [
                Axis(
                    coll="events",
                    field="nIsoTrackSearchPreLeptonVeto",
                    bins=10,
                    start=0,
                    stop=10,
                    label="N(search tracks before lepton vetoes)",
                )
            ]
        ),
        "metNoMu_pt": HistConf(
            [
                Axis(
                    coll="AnalysisEvent",
                    field="METNoMu_pt",
                    bins=60,
                    start=0,
                    stop=600,
                    label=r"$p_T^{miss,no\ \mu}$ [GeV]",
                )
            ]
        ),
        "leadingJet_pt": HistConf(
            [
                Axis(
                    coll="AnalysisEvent",
                    field="leadingJet_pt",
                    bins=60,
                    start=0,
                    stop=600,
                    label="Leading selected jet $p_T$ [GeV]",
                )
            ]
        ),
        "leadingJet_metNoMu_deltaPhi": HistConf(
            [
                Axis(
                    coll="AnalysisEvent",
                    field="leadingJetMETNoMuDeltaPhi",
                    bins=32,
                    start=0,
                    stop=3.2,
                    label=r"$\Delta\phi$(leading jet, no-$\mu$ MET)",
                )
            ]
        ),
        "dijet_max_deltaPhi": HistConf(
            [
                Axis(
                    coll="AnalysisEvent",
                    field="dijetMaxDeltaPhi",
                    bins=34,
                    start=-0.2,
                    stop=3.2,
                    label=r"max $\Delta\phi$(selected dijets)",
                )
            ]
        ),
        "probeTrack_pt": HistConf(
            [
                Axis(
                    coll="IsoTrackProbe",
                    field="pt",
                    bins=60,
                    start=0,
                    stop=300,
                    label="Probe track $p_T$ [GeV]",
                )
            ]
        ),
        "probeTrack_eta": HistConf(
            [
                Axis(
                    coll="IsoTrackProbe",
                    field="eta",
                    bins=50,
                    start=-2.5,
                    stop=2.5,
                    label="Probe track eta",
                )
            ]
        ),
        "probeTrack_phi": HistConf(
            [
                Axis(
                    coll="IsoTrackProbe",
                    field="phi",
                    bins=64,
                    start=-3.2,
                    stop=3.2,
                    label="Probe track phi",
                )
            ]
        ),
        "probeTrack_caloEnergy": HistConf(
            [
                Axis(
                    coll="IsoTrackProbe",
                    field="caloEnergy",
                    bins=60,
                    start=0,
                    stop=60,
                    label="Probe track calorimeter energy [GeV]",
                )
            ]
        ),
        "probeTrack_dRMinJet": HistConf(
            [
                Axis(
                    coll="IsoTrackProbe",
                    field="dRMinJet",
                    bins=60,
                    start=-1,
                    stop=5,
                    label=r"Probe track min $\Delta R$(jet)",
                )
            ]
        ),
        "muonTag_pt": HistConf(
            [
                Axis(
                    coll="MuonTag",
                    field="pt",
                    bins=60,
                    start=0,
                    stop=300,
                    label="Muon tag $p_T$ [GeV]",
                )
            ]
        ),
        "muonTag_eta": HistConf(
            [
                Axis(
                    coll="MuonTag",
                    field="eta",
                    bins=50,
                    start=-2.5,
                    stop=2.5,
                    label="Muon tag eta",
                )
            ]
        ),
        "muonVetoProbeTrack_pt": HistConf(
            [
                Axis(
                    coll="MuonVetoProbeTrack",
                    field="pt",
                    bins=60,
                    start=0,
                    stop=300,
                    label="Muon-veto probe track $p_T$ [GeV]",
                )
            ]
        ),
        "muonVetoProbeTrack_eta": HistConf(
            [
                Axis(
                    coll="MuonVetoProbeTrack",
                    field="eta",
                    bins=50,
                    start=-2.5,
                    stop=2.5,
                    label="Muon-veto probe track eta",
                )
            ]
        ),
        "muonVetoProbeTrack_dRMinMuon": HistConf(
            [
                Axis(
                    coll="MuonVetoProbeTrack",
                    field="dRMinMuon",
                    bins=60,
                    start=-1,
                    stop=5,
                    label=r"Probe track min $\Delta R$(muon)",
                )
            ]
        ),
        "muonVetoTagProbePair_mass": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePair",
                    field="mass",
                    bins=80,
                    start=0,
                    stop=200,
                    label="Muon tag-probe mass [GeV]",
                )
            ]
        ),
        "muonVetoTagProbePairOS_mass": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairOS",
                    field="mass",
                    bins=80,
                    start=0,
                    stop=200,
                    label="OS muon tag-probe mass [GeV]",
                )
            ]
        ),
        "muonVetoTagProbePairOSMass10_mass": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairOSMass10",
                    field="mass",
                    bins=80,
                    start=0,
                    stop=200,
                    label="OS muon tag-probe mass, mass > 10 GeV [GeV]",
                )
            ]
        ),
        "muonVetoTagProbePairZWindow_mass": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairZWindow",
                    field="mass",
                    bins=40,
                    start=70,
                    stop=110,
                    label="OS Z-window muon tag-probe mass [GeV]",
                )
            ]
        ),
        "muonVetoTagProbePairZWindow_probe_dRMinMuon": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairZWindow",
                    field="probe_dRMinMuon",
                    bins=60,
                    start=-1,
                    stop=5,
                    label=r"OS Z-window probe min $\Delta R$(muon)",
                )
            ]
        ),
        "muonVetoTagProbePairZWindowPass_probe_dRMinMuon": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairZWindowPass",
                    field="probe_dRMinMuon",
                    bins=60,
                    start=-1,
                    stop=5,
                    label=r"OS Z-window passing-probe min $\Delta R$(muon)",
                )
            ]
        ),
        "muonVetoTagProbePairZWindowFail_probe_dRMinMuon": HistConf(
            [
                Axis(
                    coll="MuonVetoTagProbePairZWindowFail",
                    field="probe_dRMinMuon",
                    bins=60,
                    start=-1,
                    stop=5,
                    label=r"OS Z-window failing-probe min $\Delta R$(muon)",
                )
            ]
        ),
        "fakeZMuMuFitTrack_absDxy": HistConf(
            [
                Axis(
                    coll="FakeZMuMuFitTrack",
                    field="absDxy",
                    bins=50,
                    start=0.0,
                    stop=0.5,
                    label=r"Z$\to\mu\mu$ fake-track $|d_{0}|$ [cm]",
                )
            ],
            only_categories=["inclusive"],
        ),
        "fakeZMuMuFitTrack_dxy": HistConf(
            [
                Axis(
                    coll="FakeZMuMuFitTrack",
                    field="dxy",
                    bins=25,
                    start=-0.5,
                    stop=0.5,
                    label=r"Z$\to\mu\mu$ fake-track $d_{0}$ [cm]",
                )
            ],
            only_categories=["inclusive"],
        ),
        "fakeZeeFitTrack_absDxy": HistConf(
            [
                Axis(
                    coll="FakeZeeFitTrack",
                    field="absDxy",
                    bins=50,
                    start=0.0,
                    stop=0.5,
                    label=r"Z$\to ee$ fake-track $|d_{0}|$ [cm]",
                )
            ],
            only_categories=["inclusive"],
        ),
        "fakeZeeFitTrack_dxy": HistConf(
            [
                Axis(
                    coll="FakeZeeFitTrack",
                    field="dxy",
                    bins=25,
                    start=-0.5,
                    stop=0.5,
                    label=r"Z$\to ee$ fake-track $d_{0}$ [cm]",
                )
            ],
            only_categories=["inclusive"],
        ),
        **{
            f"allTrack_{field}": HistConf(
                [
                    Axis(
                        coll="IsoTrack",
                        field=field,
                        bins=21,
                        start=-0.5,
                        stop=20.5,
                        label=f"All isolated-track outer {label}",
                    )
                ]
            )
            for field, label in outer_hit_variants.items()
        },
        **{
            f"probeTrack_{field}": HistConf(
                [
                    Axis(
                        coll="IsoTrackProbe",
                        field=field,
                        bins=21,
                        start=-0.5,
                        stop=20.5,
                        label=f"Probe-track outer {label}",
                    )
                ]
            )
            for field, label in outer_hit_variants.items()
        },
        **{
            f"preMissingOuterTrack_{field}": HistConf(
                [
                    Axis(
                        coll="IsoTrackSearchPreMissingOuter",
                        field=field,
                        bins=21,
                        start=-0.5,
                        stop=20.5,
                        label=f"Search preselection track outer {label}",
                    )
                ]
            )
            for field, label in outer_hit_variants.items()
        },
        **{
            f"preLeptonVetoTrack_{field}": HistConf(
                [
                    Axis(
                        coll="IsoTrackSearchPreLeptonVeto",
                        field=field,
                        bins=21,
                        start=-0.5,
                        stop=20.5,
                        label=f"Search pre-lepton-veto track outer {label}",
                    )
                ]
            )
            for field, label in outer_hit_variants.items()
        },
        "searchTrack_pt": HistConf(
            [
                Axis(
                    coll="IsoTrackSearch",
                    field="pt",
                    bins=60,
                    start=0,
                    stop=300,
                    label="Search track $p_T$ [GeV]",
                )
            ]
        ),
        "searchTrack_eta_phi": HistConf(
            [
                Axis(
                    coll="IsoTrackSearch",
                    field="eta",
                    bins=50,
                    start=-2.5,
                    stop=2.5,
                    label="Search track eta",
                ),
                Axis(
                    coll="IsoTrackSearch",
                    field="phi",
                    bins=64,
                    start=-3.2,
                    stop=3.2,
                    label="Search track phi",
                ),
            ]
        ),
    }),
    columns=sideband_event_columns,
    workflow_options={"skim_mode": "skim"} if skim_output else None,
    save_skimmed_files=skim_output,
)
