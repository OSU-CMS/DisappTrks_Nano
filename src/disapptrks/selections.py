"""Awkward-array selections shared by PocketCoffea and validation tools."""

from __future__ import annotations

import numpy as np


def delta_phi(phi1, phi2):
    return np.arctan2(np.sin(phi1 - phi2), np.cos(phi1 - phi2))


def met_no_mu_minus_lepton(events, leptons, *, flavor: str, visible_pt: float = 0.0):
    """Return legacy MET-no-muon-minus-one for a selected lepton tag.

    ``MetNoMu`` already treats every muon as invisible, so a muon tag must not
    be added a second time. Visible electron and tau tags still need to be
    added to the stored no-muon MET vector.

    ``visible_pt`` > 0 gives the legacy "scaled down" variant used for the lepton
    background systematic: the unreconstructed lepton is assumed to leave
    ``visible_pt`` GeV of visible momentum, i.e. only (pT - visible_pt) along its
    direction is added (clipped at 0). Muons are unaffected.
    """
    import awkward as ak

    if flavor == "muon":
        return events.MetNoMu.pt, events.MetNoMu.phi
    if flavor not in {"electron", "tau"}:
        raise ValueError(f"unknown lepton flavor: {flavor}")

    tag = ak.firsts(leptons)
    tag_pt = ak.fill_none(tag.pt, 0.0)
    tag_phi = ak.fill_none(tag.phi, 0.0)
    met_x = events.MetNoMu.pt * np.cos(events.MetNoMu.phi)
    met_y = events.MetNoMu.pt * np.sin(events.MetNoMu.phi)
    if visible_pt:
        tag_pt = np.maximum(tag_pt - visible_pt, 0.0)
    met_x = met_x + tag_pt * np.cos(tag_phi)
    met_y = met_y + tag_pt * np.sin(tag_phi)
    return np.sqrt(met_x * met_x + met_y * met_y), np.arctan2(met_y, met_x)


def minimum_delta_r(tracks, objects, object_mask=None):
    """Return the minimum ΔR for every track, using -1 when no object exists."""
    import awkward as ak

    if object_mask is not None:
        objects = objects[object_mask]
    track_pairs, object_pairs = ak.unzip(
        ak.cartesian([tracks, objects], nested=True)
    )
    dr = np.sqrt(
        (track_pairs.eta - object_pairs.eta) ** 2
        + delta_phi(track_pairs.phi, object_pairs.phi) ** 2
    )
    return ak.fill_none(ak.min(dr, axis=2, mask_identity=True), -1.0)


def isomu24_trigger_object_mask(
    trigobjs,
    *,
    iso_bit: int = 1 << 1,
    single_muon_bit: int = 1 << 3,
):
    """NanoAOD trigger objects corresponding to the isolated SingleMuon leg.

    The legacy unversioned DisappTrks muon tag-and-probe path configured
    ``EventMuonTPProducer`` to use PAT trigger objects from
    ``hltIterL3MuonCandidates::HLT`` with the
    ``hltL3crIsoL1sSingleMu22L1f0L2f10QL3f24QL3trkIsoFiltered`` filter.  For
    2022 C/D the legacy config uses the ``...Filtered0p08`` variant.  NanoAOD
    stores this trigger-object collection/filter information as compact
    ``TrigObj`` IDs and filter bits: bit 1 is the isolated-muon bit, and bit 3
    is the SingleMuon-path bit.  Bit 2 is the muon-tau overlap bit, so it should
    not be accepted for the SingleMuon tag-and-probe trigger match.
    """

    return (
        (trigobjs.id == 13)
        & ((trigobjs.filterBits & iso_bit) != 0)
        & ((trigobjs.filterBits & single_muon_bit) != 0)
    )


def single_electron_trigger_object_mask(
    trigobjs,
    *,
    wptight_bit: int = 1 << 1,
):
    """NanoAOD trigger objects corresponding to the tight SingleElectron leg.

    In the NanoAOD ``TrigObj`` electron quality-bit ordering, bit 1 corresponds
    to ``hltEle*WPTight*TrackIsoFilter*``.  That is the compact-Nano analogue of
    the legacy ``hltEle32WPTightGsfTrackIsoFilter`` trigger-object filter used
    for the electron tag-and-probe trigger matching.
    """

    return (trigobjs.id == 11) & ((trigobjs.filterBits & wptight_bit) != 0)


def add_electron_derived_fields(events, *, trigger_match_dr: float = 0.3):
    """Attach electron quantities needed for legacy-style tag selections."""
    import awkward as ak

    electrons = events.Electron
    single_ele_objects = single_electron_trigger_object_mask(events.TrigObj)
    d_r_min_single_ele = minimum_delta_r(
        electrons,
        events.TrigObj,
        single_ele_objects,
    )
    matched_single_ele = (
        single_electron_trigger_mask(events)
        & (d_r_min_single_ele >= 0.0)
        & (d_r_min_single_ele < trigger_match_dr)
    )
    electrons = ak.with_field(
        electrons,
        d_r_min_single_ele,
        "dRMinSingleElectronTrigObj",
    )
    electrons = ak.with_field(electrons, matched_single_ele, "matchedSingleElectron")
    return electrons


def add_muon_derived_fields(events, *, trigger_match_dr: float = 0.3):
    """Attach muon quantities needed for the tag-and-probe selections."""
    import awkward as ak

    muons = events.Muon
    isomu24_objects = isomu24_trigger_object_mask(events.TrigObj)
    d_r_min_isomu24 = minimum_delta_r(muons, events.TrigObj, isomu24_objects)
    hlt_isomu24 = (
        events.HLT.IsoMu24
        if "HLT" in events.fields and "IsoMu24" in events.HLT.fields
        else _event_bool_like(events, False)
    )
    matched_isomu24 = (
        hlt_isomu24
        & (d_r_min_isomu24 >= 0.0)
        & (d_r_min_isomu24 < trigger_match_dr)
    )
    muons = ak.with_field(muons, d_r_min_isomu24, "dRMinIsoMu24TrigObj")
    muons = ak.with_field(muons, matched_isomu24, "matchedIsoMu24")
    return muons


def muon_tag_progression_masks(
    muons, *, pt_min: float = 26.0, eta_max: float = 2.1, iso_max: float = 0.15
):
    """Cumulative muon-tag masks following the Table 16 row order.

    The AN Table 16 labels the object-ID row as "passing tight muon ID".  The
    unversioned DisappTrks ``MuonTagSkim`` also includes tight PF isolation, so
    the final tag mask used for the Nano implementation keeps the isolation and
    trigger-object match as part of the selected tag definition.
    """
    masks = {}
    mask = muons.pt > pt_min
    masks["muon_pt26"] = mask

    mask = mask & (abs(muons.eta) < eta_max)
    masks["muon_eta2p1"] = mask

    mask = mask & muons.tightId
    masks["muon_tight_id"] = mask

    mask = mask & (muons.pfRelIso04_all < iso_max) & muons.matchedIsoMu24
    masks["muon_selected_tag"] = mask
    return masks


def transverse_mass(lepton, met):
    """Transverse mass between a lepton-like object and MET."""
    return np.sqrt(
        2.0
        * lepton.pt
        * met.pt
        * (1.0 - np.cos(delta_phi(lepton.phi, met.phi)))
    )


def electron_tag_mask(
    electrons,
    events,
    *,
    pt_min: float = 35.0,
    eta_max: float = 2.1,
):
    """Run-3 tight electron tag for the electron/tau-to-electron T&P paths."""
    return electron_tag_progression_masks(
        electrons,
        events,
        pt_min=pt_min,
        eta_max=eta_max,
    )["electron_selected_tag"]


def _event_bool_like(events, value: bool):
    import awkward as ak

    if "event" in events.fields:
        template = events.event
    elif "run" in events.fields:
        template = events.run
    elif "HLT" in events.fields and len(events.HLT.fields) > 0:
        template = events.HLT[events.HLT.fields[0]]
    else:
        raise ValueError("cannot build an event-shaped boolean mask")
    return ak.ones_like(template, dtype=bool) if value else ak.zeros_like(template, dtype=bool)


def single_electron_trigger_mask(events):
    """Event-level single-electron trigger decision used for electron T&P.

    ``Ele32_WPTight_Gsf`` is the intended Run-3 path.  A few productions keep
    suffixed or closely related variants, so OR in available compatible names
    rather than failing or silently requiring one exact branch.
    """
    names = (
        "Ele32_WPTight_Gsf",
        "Ele32_WPTight_Gsf_L1DoubleEG",
        "Ele32_WPTight_Gsf_DoubleL1EG",
    )
    mask = None
    for name in names:
        if "HLT" in events.fields and name in events.HLT.fields:
            mask = events.HLT[name] if mask is None else (mask | events.HLT[name])
    return mask if mask is not None else _event_bool_like(events, False)


def trigger_matched_track_mask(
    events,
    tracks,
    *,
    flavor: str,
    trigger_match_dr: float = 0.3,
):
    """Return probe tracks matched to the lepton trigger object."""

    import awkward as ak

    if flavor in ("muon", "tau_mu"):
        trigger_objects = events.TrigObj[isomu24_trigger_object_mask(events.TrigObj)]
        event_trigger = (
            events.HLT.IsoMu24
            if "HLT" in events.fields and "IsoMu24" in events.HLT.fields
            else _event_bool_like(events, False)
        )
    elif flavor in ("electron", "tau_ele"):
        trigger_objects = events.TrigObj[
            single_electron_trigger_object_mask(events.TrigObj)
        ]
        event_trigger = single_electron_trigger_mask(events)
    else:
        raise ValueError(f"unknown lepton trigger flavor: {flavor}")

    d_r_min = minimum_delta_r(tracks, trigger_objects)
    return event_trigger & (d_r_min >= 0.0) & (d_r_min < trigger_match_dr)


def electron_tag_progression_masks(
    electrons,
    events,
    *,
    pt_min: float = 35.0,
    eta_max: float = 2.1,
):
    """Cumulative tight-electron tag masks for the electron Pveto cutflow."""
    abs_sc_eta = abs(electrons.eta + electrons.deltaEtaSC)
    barrel = abs_sc_eta <= 1.479
    endcap = abs_sc_eta > 1.479
    dxy_ok = (barrel & (abs(electrons.dxy) < 0.05)) | (
        endcap & (abs(electrons.dxy) < 0.10)
    )
    dz_ok = (barrel & (abs(electrons.dz) < 0.10)) | (
        endcap & (abs(electrons.dz) < 0.20)
    )
    tag_trigger = single_electron_trigger_mask(events)
    if "matchedSingleElectron" in electrons.fields:
        tag_trigger = tag_trigger & electrons.matchedSingleElectron
    mask = tag_trigger & (electrons.pt > pt_min)
    masks = {"electron_pt35": mask}

    mask = mask & (abs(electrons.eta) < eta_max)
    masks["electron_eta2p1"] = mask

    mask = mask & (electrons.cutBased >= 4)
    masks["electron_tight_id"] = mask

    mask = mask & dxy_ok
    masks["electron_dxy"] = mask

    mask = mask & dz_ok
    masks["electron_dz"] = mask
    masks["electron_selected_tag"] = mask
    return masks


def low_mt_mask(leptons, met, *, mt_max: float = 40.0):
    return transverse_mass(leptons, met) < mt_max


def run3_tight_lepton_veto_jet_mask(jets):
    """Run-3 TightLepVeto jet ID for NanoAOD jets.

    Reads ``jetId_corrected``, PocketCoffea's ``compute_jetId`` result (attached
    in ``DisappTrksProcessor.process_extra_after_skim``), which applies the JME
    recipe for each NanoAOD version: the forward-region repair of the stored
    ``jetId`` in v12 (2022-2023) and the ``jetid.json.gz`` definition in v15
    (2024 onwards, where ``jetId`` is no longer stored).  The raw stored
    ``jetId`` is never used directly.
    """
    if "jetId_corrected" not in jets.fields:
        raise AttributeError(
            "jets lack jetId_corrected; attach PocketCoffea's compute_jetId "
            "result (pocket_coffea.lib.jets.compute_jetId) first"
        )
    return jets.jetId_corrected >= 6


def hadronic_tau_veto_object_mask(
    taus,
    *,
    vsjet_vvvloose: float = 0.4083,
    vse_vvvloose: float = 0.099,
    vsmu_vloose: float = 0.2949,
):
    """Tau objects used for the disappearing-track tau veto.

    The veto follows the tau-expert DeepTau 2018v2p5 loosest working points:
    VVVLoose vs jet, VVVLoose vs electron, and VLoose vs muon.  The decay-mode
    requirement keeps the new-DM decay-mode finding flag and excludes decay
    modes 5 and 6, matching the legacy disappearing-track tau-veto convention.
    """

    return (
        taus.idDecayModeNewDMs
        & (taus.decayMode != 5)
        & (taus.decayMode != 6)
        & (taus.rawDeepTau2018v2p5VSjet > vsjet_vvvloose)
        & (taus.rawDeepTau2018v2p5VSe > vse_vvvloose)
        & (taus.rawDeepTau2018v2p5VSmu > vsmu_vloose)
    )


def hadronic_tau_control_object_mask(
    taus,
    *,
    vsjet_tight: float = 0.8841,
    vse_vvvloose: float = 0.099,
    vsmu_vloose: float = 0.2949,
):
    """Hadronic taus for the AN Table-27 single-tau control sample.

    Table 14 requests decay-mode finding, tight isolation, VVVLoose rejection
    against electrons, and VLoose rejection against muons.  Run-3 NanoAOD
    stores the DeepTau 2018v2p5 discriminators rather than the legacy
    ``byTightCombinedIsolationDeltaBetaCorr3Hits`` flag, so Tight VSjet is the
    NanoAOD representation of the isolation/light-jet-rejection requirement.

    Prefer the integer working-point fields when present.  Custom NanoAOD
    productions that only retain raw scores use the corresponding Run-3
    working-point thresholds.
    """

    decay_mode = taus.idDecayModeNewDMs
    if "idDeepTau2018v2p5VSjet" in taus.fields:
        # OSUNano stores the highest passed working-point ordinal, not a
        # bitmap.  For VSjet/VSe: 1=VVVLoose, ..., 6=Tight; for VSmu:
        # 1=VLoose, ..., 4=Tight.
        pass_vsjet = taus.idDeepTau2018v2p5VSjet >= 6
        pass_vse = taus.idDeepTau2018v2p5VSe >= 1
        pass_vsmu = taus.idDeepTau2018v2p5VSmu >= 1
    else:
        required = {
            "rawDeepTau2018v2p5VSjet",
            "rawDeepTau2018v2p5VSe",
            "rawDeepTau2018v2p5VSmu",
        }
        missing = required.difference(taus.fields)
        if missing:
            raise AttributeError(
                "Table-27 tau ID requires DeepTau 2018v2p5 fields; missing "
                + ", ".join(sorted(missing))
            )
        pass_vsjet = taus.rawDeepTau2018v2p5VSjet > vsjet_tight
        pass_vse = taus.rawDeepTau2018v2p5VSe > vse_vvvloose
        pass_vsmu = taus.rawDeepTau2018v2p5VSmu > vsmu_vloose

    return (
        (taus.pt > 50.0)
        & (abs(taus.eta) < 2.1)
        & decay_mode
        & pass_vsjet
        & pass_vse
        & pass_vsmu
    )


def layer_mask(tracks, layer: str):
    layers = tracks.hp_nValidTrackerHits
    # Prefer the explicit layer count when supplied by the custom extension.
    if "hp_trackerLayersWithMeasurement" in tracks.fields:
        layers = tracks.hp_trackerLayersWithMeasurement
    if layer == "NLayers4":
        return layers == 4
    if layer == "NLayers5":
        return layers == 5
    if layer == "NLayers6plus":
        return layers >= 6
    if layer == "combinedBins":
        return layers >= 4
    raise ValueError(f"unknown layer bin: {layer}")


def analysis_layer_mask(tracks, layer: str):
    """Layer-bin selection including the nominal high-purity requirement.

    Every analysis layer bin requires the CMS high-purity track-quality bit.
    Keep this separate from :func:`layer_mask` so diagnostic studies can still
    classify rejected tracks by their measured layer count.
    """

    return layer_mask(tracks, layer) & tracks.isHighPurityTrack


# Maximum allowed ratio of a track's largest per-hit dE/dx measurement to its
# median per-hit dE/dx.  Originally derived for the fake-track background
# (see :func:`fake_track_layer_cut`) and shared with the lepton-background
# probe-track selections below.  The working point is layer-bin dependent;
# only NLayers4 and NLayers5 have derived values so far -- other layer bins
# get no dE/dx cut until a value is derived for them.
PROBE_TRACK_DEDX_MAX_OVER_MEDIAN = {
    "NLayers4": 2.5,
    "NLayers5": 2.5,
}


def dedx_max_over_median_mask(tracks, layer: str):
    """dE/dx max-over-median term shared by the fake-track and probe-track cuts.

    Returns ``True`` (a no-op AND term) if ``layer`` has no configured
    working point in :data:`PROBE_TRACK_DEDX_MAX_OVER_MEDIAN`, or if
    ``tracks`` does not carry the ``dEdxMaximumOverMedian`` summary field
    (callers must attach it, e.g. via ``_dedx_track_summaries``, before this
    cut can take effect).
    """

    dedx_max_over_median = PROBE_TRACK_DEDX_MAX_OVER_MEDIAN.get(layer)
    if dedx_max_over_median is None or "dEdxMaximumOverMedian" not in tracks.fields:
        return True

    import awkward as ak

    return ak.fill_none(tracks.dEdxMaximumOverMedian <= dedx_max_over_median, False)


def probe_track_dedx_mask(tracks):
    """Per-track dE/dx max-over-median requirement, looked up by each track's
    own measured layer count.

    Used by the lepton-background Pveto probe-track selections
    (:func:`muon_veto_probe_track_mask`, :func:`lepton_veto_probe_track_mask`,
    :func:`tau_veto_probe_track_mask`, and their AN Table-16/22/23 cutflow
    variants), which build one mixed-NLayers probe-track collection at
    ``layer="combinedBins"`` rather than a separate collection per layer bin.
    Contrast :func:`dedx_max_over_median_mask`, which looks up a single
    working point for a caller-chosen layer bin and is correct only when the
    caller has already restricted ``tracks`` to that one bin (e.g. the
    fake-track background, which does loop per layer bin) -- calling it with
    ``"combinedBins"`` against a mixed population is a no-op, since
    ``PROBE_TRACK_DEDX_MAX_OVER_MEDIAN`` has no ``"combinedBins"`` entry.

    Here, each track is instead checked against whichever entry of
    :data:`PROBE_TRACK_DEDX_MAX_OVER_MEDIAN` matches its own layer count, so
    NLayers4/NLayers5 tracks mixed into a combinedBins collection still get
    their bin's working point; tracks whose own layer count has no configured
    working point (NLayers6plus and up) pass unconditionally.  Returns
    ``True`` (a no-op) if ``tracks`` doesn't carry the
    ``dEdxMaximumOverMedian`` summary field.
    """

    if "dEdxMaximumOverMedian" not in tracks.fields:
        return True

    import awkward as ak

    mask = None
    for configured_layer, dedx_max_over_median in PROBE_TRACK_DEDX_MAX_OVER_MEDIAN.items():
        applies = layer_mask(tracks, configured_layer)
        passes = ak.fill_none(
            tracks.dEdxMaximumOverMedian <= dedx_max_over_median, False
        )
        term = ~applies | passes
        mask = term if mask is None else (mask & term)
    return mask if mask is not None else True


ISOLATED_TRACK_SELECTION_FIELDS = (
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
    "track_dedxMaxOverMedian",
)


CANDIDATE_TRACK_SELECTION_FIELDS = (
    *ISOLATED_TRACK_SELECTION_FIELDS,
    "track_electronVeto",
    "track_muonVeto",
    "track_tauVeto",
)


DISAPPEARING_TRACK_SELECTION_FIELDS = (
    *CANDIDATE_TRACK_SELECTION_FIELDS,
    "track_calo10",
    "track_missingOuter3",
)


def add_isotrack_derived_fields(events):
    """Attach transparent analysis quantities to the ``IsoTrack`` collection."""
    import awkward as ak

    tracks = events.IsoTrack
    abs_eta = abs(tracks.eta)
    tracks = ak.with_field(tracks, (abs_eta >= 1.42) & (abs_eta <= 1.65), "inECALCrack")
    tracks = ak.with_field(tracks, (abs_eta >= 0.15) & (abs_eta <= 0.35), "inDTWheelGap")
    tracks = ak.with_field(tracks, (abs_eta >= 1.55) & (abs_eta <= 1.85), "inCSCTransition")
    tracks = ak.with_field(
        tracks,
        (abs(tracks.dz) > 0.5) | (abs(np.pi / 2.0 - tracks.theta) > 1.0e-3),
        "passesTOBDzOrLambda",
    )
    tracks = ak.with_field(
        tracks,
        ~tracks.passesTOBDzOrLambda,
        "inTOBCrack",
    )
    raw_calo_energy = tracks.caloEm + tracks.caloHad
    if "caloTotNoPU" in tracks.fields:
        calo_energy = tracks.caloTotNoPU
    else:
        rho_central_calo = None
        if "Rho" in events.fields and "fixedGridRhoFastjetCentralCalo" in events.Rho.fields:
            rho_central_calo = events.Rho.fixedGridRhoFastjetCentralCalo
        elif "Rho_fixedGridRhoFastjetCentralCalo" in events.fields:
            rho_central_calo = events.Rho_fixedGridRhoFastjetCentralCalo
        elif "fixedGridRhoFastjetCentralCalo" in events.fields:
            rho_central_calo = events.fixedGridRhoFastjetCentralCalo

        if rho_central_calo is not None:
            raw_calo_energy, rho_central_calo = ak.broadcast_arrays(
                raw_calo_energy, rho_central_calo
            )
            calo_energy = np.maximum(
                0.0,
                raw_calo_energy - rho_central_calo * np.pi * 0.4 * 0.4,
            )
        else:
            calo_energy = raw_calo_energy
    tracks = ak.with_field(tracks, calo_energy, "caloEnergy")

    good_jets = (
        (events.Jet.pt > 30.0)
        & (abs(events.Jet.eta) < 4.5)
        & run3_tight_lepton_veto_jet_mask(events.Jet)
    )
    tracks = ak.with_field(
        tracks, minimum_delta_r(tracks, events.Jet, good_jets), "dRMinJet"
    )
    tracks = ak.with_field(
        tracks, minimum_delta_r(tracks, events.Electron), "dRMinElectron"
    )
    veto_electrons = events.Electron.cutBased >= 1
    tracks = ak.with_field(
        tracks,
        minimum_delta_r(tracks, events.Electron, veto_electrons),
        "dRMinVetoElectron",
    )
    tracks = ak.with_field(
        tracks, minimum_delta_r(tracks, events.Muon), "dRMinMuon"
    )
    loose_muons = events.Muon.looseId
    tracks = ak.with_field(
        tracks,
        minimum_delta_r(tracks, events.Muon, loose_muons),
        "dRMinLooseMuon",
    )
    good_taus = hadronic_tau_veto_object_mask(events.Tau)
    tracks = ak.with_field(
        tracks, minimum_delta_r(tracks, events.Tau, good_taus), "dRMinTauHad"
    )
    return tracks


def base_probe_track_mask(
    tracks,
    *,
    pt_min: float = 30.0,
    layer: str = "combinedBins",
    apply_jet_cut: bool = True,
    apply_calo_cut: bool = True,
    apply_outer_hits_cut: bool = False,
    require_high_purity: bool = True,
    # Defaults to off: this helper is also shared by the signal-region
    # `search_track_mask`, which must not silently pick up a dE/dx cut just
    # because some other caller (e.g. a lepton-background probe track)
    # attached `dEdxMaximumOverMedian` onto the same track collection earlier
    # in the same event pass.  Callers that want the cut (the lepton-
    # background probe-track wrappers below) pass it explicitly.
    require_dedx_max_over_median: bool = False,
):
    mask = (
        (tracks.pt > pt_min)
        & (abs(tracks.eta) < 2.1)
        & ~tracks.inECALCrack
        & ~tracks.inDTWheelGap
        & ~tracks.inCSCTransition
        & ~tracks.inTOBCrack
        & tracks.isFiducialECALTrack
        & (tracks.hp_nValidPixelHits >= 4)
        & (tracks.hp_nValidHits >= 4)
        & (tracks.missingInnerHits == 0)
        & (tracks.missingMiddleHits == 0)
        & (tracks.pfRelIso03_chg < 0.05)
        & (abs(tracks.dxy) < 0.02)
        & (abs(tracks.dz) < 0.5)
        & (
            analysis_layer_mask(tracks, layer)
            if require_high_purity
            else layer_mask(tracks, layer)
        )
    )
    if require_dedx_max_over_median:
        mask = mask & probe_track_dedx_mask(tracks)
    if apply_jet_cut:
        mask = mask & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
    if apply_calo_cut:
        mask = mask & (tracks.caloEnergy < 10.0)
    if apply_outer_hits_cut:
        mask = mask & (tracks.missingOuterHits >= 3)
    return mask


def isolated_track_selection_mask(
    tracks,
    *,
    pt_min: float = 55.0,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """AN Table-18 isolated-track selection before later candidate-track cuts.

    This wrapper gives the legacy ``isoTrkWithPt55Cuts`` requirements a name
    matching the AN: pT, eta/crack/fiducial regions, hit and missing-hit
    quality, track isolation, impact parameters, track-jet separation, and the
    requested layer bin -- plus the layer-bin/highPurity/dE-dx-max-over-median
    requirements added to the selection since the AN was written (bundled into
    this same endpoint; see ``ISOLATED_TRACK_SELECTION_FIELDS``). Calorimeter
    energy, missing outer hits, and lepton vetoes are intentionally left for
    the disappearing-track/candidate stages.
    """

    if pt_min == 55.0:
        return isolated_track_selection_cutflow_masks(
            tracks,
            layer=layer,
            require_high_purity=require_high_purity,
            require_dedx_max_over_median=require_dedx_max_over_median,
        )["track_dedxMaxOverMedian"]

    return base_probe_track_mask(
        tracks,
        pt_min=pt_min,
        layer=layer,
        apply_jet_cut=True,
        apply_calo_cut=False,
        apply_outer_hits_cut=False,
    )


def isolated_track_selection_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
    pt_min: float = 55.0,
):
    """Cumulative masks through the AN Table-18 isolated-track endpoint."""

    search_masks = search_track_cutflow_masks(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
        pt_min=pt_min,
    )
    return {
        field: search_masks[field]
        for field in ISOLATED_TRACK_SELECTION_FIELDS
    }


def candidate_track_selection_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
    pt_min: float = 55.0,
):
    """Cumulative masks through the AN Table-19 candidate-track endpoint."""

    masks = dict(
        isolated_track_selection_cutflow_masks(
            tracks,
            layer=layer,
            require_high_purity=require_high_purity,
            require_dedx_max_over_median=require_dedx_max_over_median,
            pt_min=pt_min,
        )
    )
    mask = masks["track_dedxMaxOverMedian"]

    mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    masks["track_electronVeto"] = mask

    mask = mask & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
    masks["track_muonVeto"] = mask

    mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    masks["track_tauVeto"] = mask

    return masks


def candidate_track_selection_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """AN Table-19 candidate-track selection."""

    return candidate_track_selection_cutflow_masks(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )["track_tauVeto"]


def disappearing_track_selection_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
    pt_min: float = 55.0,
):
    """Cumulative masks through the AN Table-20 disappearing-track endpoint."""

    masks = dict(
        candidate_track_selection_cutflow_masks(
            tracks,
            layer=layer,
            require_high_purity=require_high_purity,
            require_dedx_max_over_median=require_dedx_max_over_median,
            pt_min=pt_min,
        )
    )
    mask = masks["track_tauVeto"]

    mask = mask & (tracks.caloEnergy < 10.0)
    masks["track_calo10"] = mask

    mask = mask & (tracks.missingOuterHits >= 3)
    masks["track_missingOuter3"] = mask

    return masks


def lepton_veto_sf_track_masks(
    tracks,
    *,
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """Search selection with the loose-veto variant, for the lepton-veto SF systematic (W3).

    Legacy ``LeptonVetoScaleFactorSystematic`` (``disTrkSelectionSmearedJetsLooseVetoes``): the
    electron and muon vetoes act against cut-based-Veto electrons and Loose-ID muons instead of any
    reconstructed lepton (the tau veto is unchanged). The relative veto efficiency
    eff(any-lepton veto) / eff(loose veto) per flavor is the fraction of these tracks that also pass
    the any-electron (any-muon) veto. Returns three masks over ``tracks`` (combinedBins, >= 4 layers):
    ``loose``, ``loose_any_electron``, ``loose_any_muon``. ``loose`` & both any-vetoes is exactly
    the search selection.
    """

    def outside(dr):
        return (dr < 0.0) | (dr > 0.15)

    base = isolated_track_selection_cutflow_masks(
        tracks,
        layer="combinedBins",
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )["track_dedxMaxOverMedian"]
    loose = (
        base
        & outside(tracks.dRMinVetoElectron)
        & outside(tracks.dRMinLooseMuon)
        & outside(tracks.dRMinTauHad)
        & (tracks.caloEnergy < 10.0)
        & (tracks.missingOuterHits >= 3)
    )
    return {
        "loose": loose,
        "loose_any_electron": loose & outside(tracks.dRMinElectron),
        "loose_any_muon": loose & outside(tracks.dRMinMuon),
    }


def fiducial_map_probe_track_mask(
    tracks,
    *,
    flavor: str,
    layer: str = "combinedBins",
):
    """Legacy ``*FiducialCalc*OldCuts`` probe-track mask.

    The Run-3 DisappTrks fiducial maps are built from the
    ``ElectronFiducialCalcBeforeOldCuts/AfterOldCuts`` and
    ``MuonFiducialCalcBeforeOldCuts/AfterOldCuts`` channels.  These are based
    on the Z tag-and-probe selections with the electron/muon fiducial-map vetoes
    removed, but with the "old" hit requirements restored:

    * number of valid pixel hits >= 3
    * number of valid hits >= 7

    The measured lepton veto is intentionally left open here; the corresponding
    ``After`` collection is formed by applying the loose/veto lepton veto on top
    of the Z-window pairs.
    """

    if flavor not in ("electron", "muon"):
        raise ValueError(f"unknown fiducial-map flavor: {flavor}")

    mask = (
        (tracks.pt > 30.0)
        & (abs(tracks.eta) < 2.1)
        & ~tracks.inECALCrack
        & ~tracks.inDTWheelGap
        & ~tracks.inCSCTransition
        & ~tracks.inTOBCrack
        # The legacy fiducial-map channels remove only the electron/muon
        # fiducial-map cuts.  The ECAL fiducial cut remains in ``isoTrkCuts``.
        & tracks.isFiducialECALTrack
        & (tracks.hp_nValidPixelHits >= 3)
        & (tracks.hp_nValidHits >= 7)
        & (tracks.missingInnerHits == 0)
        & (tracks.missingMiddleHits == 0)
        & (tracks.pfRelIso03_chg < 0.05)
        & (abs(tracks.dxy) < 0.02)
        & (abs(tracks.dz) < 0.5)
        # Fiducial maps measure detector hot spots and are kept independent of
        # the layer-dependent high-purity requirement in the analysis bins.
        & layer_mask(tracks, layer)
        & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
    )

    if flavor == "muon":
        # ``ZtoMuProbeTrkWithZCuts`` includes the electron veto, tau-had veto,
        # and E_calo requirement.  The measured loose-muon veto is applied only
        # when forming ``MuonFiducialAfter``.
        mask = (
            mask
            & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
            & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
            & (tracks.caloEnergy < 10.0)
        )
    else:
        # ``ZtoEleProbeTrkWithZCuts`` includes the muon veto and tau-had veto,
        # but not the E_calo requirement.  The measured veto-electron veto is
        # applied only when forming ``ElectronFiducialAfter``.
        mask = (
            mask
            & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
            & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
        )

    return mask


def muon_veto_probe_track_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_dedx_max_over_median: bool = True,
):
    """Cumulative probe-track masks in the AN Table 16 order.

    These are used for the displayed muon-Pveto cutflow.  The implementation
    follows the legacy ``ZtoMuProbeTrk`` probe definition: the valid-hit
    requirement from ``isoTrkCuts`` is kept together with the pixel-hit row even
    though Table 16 only prints the pixel-hit label.  The high-purity and
    dE/dx requirements are applied right after the ``dz`` cut, matching
    :func:`base_probe_track_mask`; the trailing ``track_layers4plus`` row is a
    pure layer-count cut since purity was already applied earlier.
    """
    masks = {}
    mask = tracks.pt > 30.0
    masks["track_pt30"] = mask

    mask = mask & (abs(tracks.eta) < 2.1)
    masks["track_eta2p1"] = mask

    mask = mask & ~tracks.inDTWheelGap
    masks["track_noDTWheelGap"] = mask

    mask = mask & ~tracks.inECALCrack
    masks["track_noECALCrack"] = mask

    mask = mask & ~tracks.inCSCTransition
    masks["track_noCSCTransition"] = mask

    mask = mask & tracks.isFiducialECALTrack
    masks["track_fiducialECAL"] = mask

    mask = mask & tracks.passesTOBDzOrLambda
    masks["track_dzOrLambda"] = mask

    mask = mask & (tracks.hp_nValidPixelHits >= 4) & (tracks.hp_nValidHits >= 4)
    masks["track_pixelHits4"] = mask

    mask = mask & (tracks.missingInnerHits == 0)
    masks["track_noMissingInner"] = mask

    mask = mask & (tracks.missingMiddleHits == 0)
    masks["track_noMissingMiddle"] = mask

    mask = mask & (tracks.pfRelIso03_chg < 0.05)
    masks["track_chargedIso0p05"] = mask

    mask = mask & (abs(tracks.dxy) < 0.02)
    masks["track_dxy0p02"] = mask

    mask = mask & (abs(tracks.dz) < 0.5)
    masks["track_dz0p5"] = mask

    mask = mask & tracks.isHighPurityTrack
    masks["track_highPurity"] = mask

    if require_dedx_max_over_median:
        mask = mask & probe_track_dedx_mask(tracks)
    masks["track_dedx"] = mask

    mask = mask & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
    masks["track_dRJet0p5"] = mask

    mask = mask & (
        ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    )
    masks["track_electronVeto"] = mask

    mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    masks["track_tauVeto"] = mask

    mask = mask & (tracks.caloEnergy < 10.0)
    masks["track_calo10"] = mask

    mask = mask & layer_mask(tracks, layer)
    masks["track_layers4plus"] = mask

    return masks


def muon_tag_mask(
    muons, *, pt_min: float = 26.0, eta_max: float = 2.1, iso_max: float = 0.15
):
    """Tight, isolated muon tag used for the first tag-and-probe prototype."""
    return muon_tag_progression_masks(
        muons, pt_min=pt_min, eta_max=eta_max, iso_max=iso_max
    )["muon_selected_tag"]


def muon_veto_probe_track_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_dedx_max_over_median: bool = True,
    electron_veto_field: str = "dRMinElectron",
):
    """Probe-track denominator for a first muon-veto tag-and-probe study.

    This intentionally does not apply the muon veto.  The muon-veto pass/fail
    decision is measured on top of this denominator.  ``electron_veto_field``
    selects the electron veto (default: any electron; ``dRMinVetoElectron`` for
    the loose-veto probes of the lepton-veto SF data side).
    """
    return base_probe_track_mask(
        tracks,
        pt_min=30.0,
        layer=layer,
        apply_calo_cut=True,
        apply_outer_hits_cut=False,
        require_dedx_max_over_median=require_dedx_max_over_median,
    ) & (
        ((tracks[electron_veto_field] < 0.0) | (tracks[electron_veto_field] > 0.15))
        & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    )


def lepton_veto_probe_track_mask(
    tracks,
    *,
    measured_veto: str,
    layer: str = "combinedBins",
    require_dedx_max_over_median: bool = True,
    muon_veto_field: str = "dRMinMuon",
):
    """Probe-track denominator with the measured lepton veto intentionally open.

    ``muon_veto_field`` selects the muon veto (default: any muon; ``dRMinLooseMuon``
    for the loose-veto probes of the lepton-veto SF data side).
    """
    mask = base_probe_track_mask(
        tracks,
        pt_min=30.0,
        layer=layer,
        # For the electron Pveto measurement, Table-15-style denominator keeps
        # E_calo open.  The E_calo < 10 GeV requirement belongs to the electron
        # Pveto numerator together with the electron-veto and missing-outer-hit
        # requirements.
        apply_calo_cut=(measured_veto != "electron"),
        apply_outer_hits_cut=False,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )
    if measured_veto != "electron":
        mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    if measured_veto != "muon":
        mask = mask & ((tracks[muon_veto_field] < 0.0) | (tracks[muon_veto_field] > 0.15))
    if measured_veto != "tau":
        mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    return mask


def tau_veto_probe_track_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_dedx_max_over_median: bool = True,
):
    """Tau Pveto tag-and-probe denominator from AN Tables 22/23.

    The tau denominator intentionally leaves the measured tau veto open.  It
    also leaves the jet, calorimeter-energy, and missing-outer-hit requirements
    open, because those are part of the tau Pveto numerator in Table 21.
    """

    return base_probe_track_mask(
        tracks,
        pt_min=30.0,
        layer=layer,
        apply_jet_cut=False,
        apply_calo_cut=False,
        apply_outer_hits_cut=False,
        require_dedx_max_over_median=require_dedx_max_over_median,
    ) & (
        ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
        & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
    )


def tau_veto_probe_track_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_dedx_max_over_median: bool = True,
):
    """Cumulative tau Pveto probe-track masks in the AN Table 22/23 order.

    The high-purity and dE/dx requirements are applied right after the ``dz``
    cut, matching :func:`base_probe_track_mask`; the trailing
    ``track_layers4plus`` row is a pure layer-count cut since purity was
    already applied earlier.
    """

    masks = {}
    mask = tracks.pt > 30.0
    masks["track_pt30"] = mask

    mask = mask & (abs(tracks.eta) < 2.1)
    masks["track_eta2p1"] = mask

    mask = mask & ~tracks.inDTWheelGap
    masks["track_noDTWheelGap"] = mask

    mask = mask & ~tracks.inECALCrack
    masks["track_noECALCrack"] = mask

    mask = mask & ~tracks.inCSCTransition
    masks["track_noCSCTransition"] = mask

    mask = mask & ~tracks.inTOBCrack
    masks["track_noTOBCrack"] = mask

    mask = mask & tracks.isFiducialECALTrack
    masks["track_fiducialECAL"] = mask

    mask = mask & (tracks.hp_nValidPixelHits >= 4) & (tracks.hp_nValidHits >= 4)
    masks["track_pixelHits4"] = mask

    mask = mask & (tracks.missingInnerHits == 0)
    masks["track_noMissingInner"] = mask

    mask = mask & (tracks.missingMiddleHits == 0)
    masks["track_noMissingMiddle"] = mask

    mask = mask & (tracks.pfRelIso03_chg < 0.05)
    masks["track_chargedIso0p05"] = mask

    mask = mask & (abs(tracks.dxy) < 0.02)
    masks["track_dxy0p02"] = mask

    mask = mask & (abs(tracks.dz) < 0.5)
    masks["track_dz0p5"] = mask

    mask = mask & tracks.isHighPurityTrack
    masks["track_highPurity"] = mask

    if require_dedx_max_over_median:
        mask = mask & probe_track_dedx_mask(tracks)
    masks["track_dedx"] = mask

    mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    masks["track_electronVeto"] = mask

    mask = mask & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
    masks["track_muonVeto"] = mask

    mask = mask & layer_mask(tracks, layer)
    masks["track_layers4plus"] = mask

    return masks


def invariant_mass(
    first, second, *, first_mass: float = 0.105658, second_mass: float = 0.105658
):
    """Compute invariant mass from NanoAOD-style pt/eta/phi records."""
    first_px = first.pt * np.cos(first.phi)
    first_py = first.pt * np.sin(first.phi)
    first_pz = first.pt * np.sinh(first.eta)
    first_e = np.sqrt(first_px**2 + first_py**2 + first_pz**2 + first_mass**2)

    second_px = second.pt * np.cos(second.phi)
    second_py = second.pt * np.sin(second.phi)
    second_pz = second.pt * np.sinh(second.eta)
    second_e = np.sqrt(second_px**2 + second_py**2 + second_pz**2 + second_mass**2)

    mass2 = (
        (first_e + second_e) ** 2
        - (first_px + second_px) ** 2
        - (first_py + second_py) ** 2
        - (first_pz + second_pz) ** 2
    )
    return np.sqrt(np.maximum(mass2, 0.0))


def build_muon_veto_tag_probe_pairs(tags, probes, *, require_missing_outer_hits: bool = True):
    """Build flat per-event muon-tag/probe-track pairs for P(muon veto).

    ``require_missing_outer_hits=False`` drops the >= 3 missing-outer-hits term from the P_veto pass field (lepton
    MC closure, relaxed selection)."""
    import awkward as ak

    tag, probe = ak.unzip(ak.cartesian([tags, probes], axis=1))
    mass = invariant_mass(tag, probe)
    d_r_min_loose_muon = (
        probe.dRMinLooseMuon if "dRMinLooseMuon" in probe.fields else probe.dRMinMuon
    )
    probe_fires_trigger = (
        probe.firesTrigger if "firesTrigger" in probe.fields else probe.pt > 1.0e12
    )
    return ak.zip(
        {
            "mass": mass,
            "os": tag.charge * probe.charge < 0,
            "ss": tag.charge * probe.charge > 0,
            "probe_pt": probe.pt,
            "probe_eta": probe.eta,
            "probe_phi": probe.phi,
            "probe_dRMinMuon": probe.dRMinMuon,
            "probe_dRMinLooseMuon": d_r_min_loose_muon,
            "probe_missingOuterHits": probe.missingOuterHits,
            "probe_caloEnergy": probe.caloEnergy,
            "probe_nLayers": (
                probe.hp_trackerLayersWithMeasurement
                if "hp_trackerLayersWithMeasurement" in probe.fields
                else probe.hp_nValidTrackerHits
            ),
            "probe_passMuonVeto": (probe.dRMinMuon < 0.0) | (probe.dRMinMuon > 0.15),
            "probe_passLooseMuonVeto": (d_r_min_loose_muon < 0.0)
            | (d_r_min_loose_muon > 0.15),
            "probe_passMuonPVetoNoFiducial": (
                ((probe.dRMinMuon < 0.0) | (probe.dRMinMuon > 0.15))
                & ((probe.missingOuterHits >= 3) if require_missing_outer_hits else True)
            ),
            "probe_firesTrigger": probe_fires_trigger,
        }
    )


def build_lepton_veto_tag_probe_pairs(
    tags,
    probes,
    *,
    tag_mass: float,
    probe_mass: float,
    require_missing_outer_hits: bool = True,
):
    """Build generic lepton-tag/probe-track pairs for electron/tau Pveto.

    ``require_missing_outer_hits=False``: as for :func:`build_muon_veto_tag_probe_pairs`."""
    import awkward as ak

    tag, probe = ak.unzip(ak.cartesian([tags, probes], axis=1))
    mass = invariant_mass(tag, probe, first_mass=tag_mass, second_mass=probe_mass)
    d_r_min_veto_electron = (
        probe.dRMinVetoElectron
        if "dRMinVetoElectron" in probe.fields
        else probe.dRMinElectron
    )
    probe_fires_trigger = (
        probe.firesTrigger if "firesTrigger" in probe.fields else probe.pt > 1.0e12
    )
    return ak.zip(
        {
            "mass": mass,
            "os": tag.charge * probe.charge < 0,
            "ss": tag.charge * probe.charge > 0,
            "probe_dRMinElectron": probe.dRMinElectron,
            "probe_dRMinVetoElectron": d_r_min_veto_electron,
            "probe_dRMinMuon": probe.dRMinMuon,
            "probe_dRMinTauHad": probe.dRMinTauHad,
            "probe_dRMinJet": probe.dRMinJet,
            "probe_pt": probe.pt,
            "probe_eta": probe.eta,
            "probe_phi": probe.phi,
            "probe_caloEnergy": probe.caloEnergy,
            "probe_missingOuterHits": probe.missingOuterHits,
            "probe_nLayers": (
                probe.hp_trackerLayersWithMeasurement
                if "hp_trackerLayersWithMeasurement" in probe.fields
                else probe.hp_nValidTrackerHits
            ),
            "probe_passElectronVeto": (
                (probe.dRMinElectron < 0.0) | (probe.dRMinElectron > 0.15)
            ),
            "probe_passVetoElectronVeto": (d_r_min_veto_electron < 0.0)
            | (d_r_min_veto_electron > 0.15),
            "probe_passTauVeto": (
                (probe.dRMinTauHad < 0.0) | (probe.dRMinTauHad > 0.15)
            ),
            "probe_passElectronPVetoNoFiducial": (
                ((probe.dRMinElectron < 0.0) | (probe.dRMinElectron > 0.15))
                & (probe.caloEnergy < 10.0)
                & ((probe.missingOuterHits >= 3) if require_missing_outer_hits else True)
            ),
            "probe_passTauPVetoNoFiducial": (
                ((probe.dRMinTauHad < 0.0) | (probe.dRMinTauHad > 0.15))
                & ((probe.dRMinJet < 0.0) | (probe.dRMinJet > 0.5))
                & (probe.caloEnergy < 10.0)
                & ((probe.missingOuterHits >= 3) if require_missing_outer_hits else True)
            ),
            "probe_firesTrigger": probe_fires_trigger,
        }
    )


def os_muon_probe_pair_mask(pairs):
    return pairs.os


def ss_muon_probe_pair_mask(pairs):
    return pairs.ss


def mass10_muon_probe_pair_mask(pairs):
    return pairs.mass > 10.0


def os_mass10_muon_probe_pair_mask(pairs):
    return pairs.os & mass10_muon_probe_pair_mask(pairs)


def ss_mass10_muon_probe_pair_mask(pairs):
    return pairs.ss & (pairs.mass > 10.0)


def z_window_muon_probe_pair_mask(
    pairs, *, z_mass: float = 91.1876, window: float = 10.0
):
    return (pairs.mass > z_mass - window) & (pairs.mass < z_mass + window)


def os_z_window_muon_probe_pair_mask(
    pairs, *, z_mass: float = 91.1876, window: float = 10.0
):
    return pairs.os & z_window_muon_probe_pair_mask(
        pairs, z_mass=z_mass, window=window
    )


def ss_z_window_muon_probe_pair_mask(
    pairs, *, z_mass: float = 91.1876, window: float = 10.0
):
    return pairs.ss & (pairs.mass > z_mass - window) & (pairs.mass < z_mass + window)


def os_pair_mask(pairs):
    return pairs.os


def ss_pair_mask(pairs):
    return pairs.ss


def mass_window_pair_mask(pairs, low: float, high: float):
    return (pairs.mass > low) & (pairs.mass < high)


def os_mass_window_pair_mask(pairs, low: float, high: float):
    return pairs.os & mass_window_pair_mask(pairs, low, high)


def ss_mass_window_pair_mask(pairs, low: float, high: float):
    return pairs.ss & mass_window_pair_mask(pairs, low, high)


def electron_pveto_pair_pass_mask(pairs):
    return pairs.probe_passElectronPVetoNoFiducial


def tau_pveto_pair_pass_mask(pairs):
    return pairs.probe_passTauPVetoNoFiducial


def generic_probe_pair_layer_mask(pairs, layer: str):
    if layer == "NLayers4":
        return pairs.probe_nLayers == 4
    if layer == "NLayers5":
        return pairs.probe_nLayers == 5
    if layer == "NLayers6plus":
        return pairs.probe_nLayers >= 6
    if layer == "combinedBins":
        return pairs.probe_nLayers >= 4
    raise ValueError(f"unknown layer bin: {layer}")


def muon_veto_pair_pass_mask(pairs):
    return pairs.probe_passMuonVeto


def muon_veto_pair_fail_mask(pairs):
    return ~pairs.probe_passMuonVeto


def muon_pveto_pair_pass_mask(pairs):
    """Muon-Pveto numerator before applying lepton fiducial-map vetoes.

    The AN numerator counts tag-and-probe denominator pairs for which the probe
    track both passes the muon veto and satisfies the disappearing-track
    missing-outer-hit requirement.  Fiducial maps are applied as an additional
    veto in the legacy ntuple workflow; Nano-side fiducial-map application will
    be layered on top of this once the maps are available in this repository.
    """
    return pairs.probe_passMuonPVetoNoFiducial


def muon_probe_pair_layer_mask(pairs, layer: str):
    if layer == "NLayers4":
        return pairs.probe_nLayers == 4
    if layer == "NLayers5":
        return pairs.probe_nLayers == 5
    if layer == "NLayers6plus":
        return pairs.probe_nLayers >= 6
    if layer == "combinedBins":
        return pairs.probe_nLayers >= 4
    raise ValueError(f"unknown layer bin: {layer}")


def search_track_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """The full search-region track selection -- AN Table-20 endpoint.

    Thin wrapper around ``disappearing_track_selection_cutflow_masks`` (the
    single staged implementation) rather than a separately-maintained boolean
    expression, so this and ``disappearing_track_selection_mask``/
    ``common_categories["disappearing_track_selection"]``/``"search"`` can
    never again silently drift apart (as happened when a dE/dx term was added
    to only one of two previously-duplicated implementations).
    """

    return disappearing_track_selection_cutflow_masks(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )["track_missingOuter3"]


def disappearing_track_selection_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """AN Table-20 disappearing-track selection for the search region."""

    return disappearing_track_selection_cutflow_masks(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )["track_missingOuter3"]


def fake_track_layer_cut(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """Layer/high-purity/dE/dx term of the fake-track selection.

    Split out of :func:`fake_track_no_d0_mask` so a caller looping over
    several layer bins for the same tracks/d0 region can compute
    :func:`fake_track_base_mask` once and combine it with this cheaper
    per-layer term, instead of re-evaluating the whole selection per bin.

    For layer bins listed in :data:`PROBE_TRACK_DEDX_MAX_OVER_MEDIAN`, an
    additional cut requires ``tracks.dEdxMaximumOverMedian`` (the track's
    largest per-hit dE/dx divided by its median per-hit dE/dx) to be at or
    below the configured working point.  This is skipped if ``tracks`` does
    not carry that field, so callers must attach it (e.g. via
    ``_dedx_track_summaries``) before requesting a layer bin with a
    configured threshold.
    """

    layer_cut = (
        analysis_layer_mask(tracks, layer)
        if require_high_purity
        else layer_mask(tracks, layer)
    )

    if require_dedx_max_over_median:
        layer_cut = layer_cut & dedx_max_over_median_mask(tracks, layer)

    return layer_cut


def fake_track_base_mask(
    tracks,
    *,
    d0_region: str = "sideband",
    pt_min: float = 55.0,
    sideband_min: float = 0.05,
    sideband_max: float = 0.50,
    apply_calo_cut: bool = True,
    apply_outer_hits_cut: bool = True,
    apply_electron_veto: bool = True,
    apply_muon_veto: bool = True,
    min_pixel_hits: int = 4,
    min_valid_hits: int = 4,
):
    """Fake-track control selection minus the layer/high-purity/dE/dx term.

    ``min_pixel_hits`` / ``min_valid_hits`` default to the analysis values (4, 4); the E_calo study's Run 2 variant
    uses (3, 0) like the 2017/18 ZtoMuMuDisTrkNLayers4NoECaloCut channel.

    Every condition here is independent of the layer bin, so a caller
    looping over layer bins for the same tracks/d0 region can compute this
    once and AND it with :func:`fake_track_layer_cut` per bin.
    """

    abs_dxy = abs(tracks.dxy)
    if d0_region == "signal":
        d0_mask = abs_dxy < 0.02
    elif d0_region == "sideband":
        d0_mask = (abs_dxy >= sideband_min) & (abs_dxy < sideband_max)
    else:
        raise ValueError(f"unknown fake-track d0 region: {d0_region}")

    return (
        (tracks.pt > pt_min)
        & (abs(tracks.eta) < 2.1)
        & ~tracks.inECALCrack
        & ~tracks.inDTWheelGap
        & ~tracks.inCSCTransition
        & ~tracks.inTOBCrack
        & tracks.isFiducialECALTrack
        & (tracks.hp_nValidPixelHits >= min_pixel_hits)
        & (tracks.hp_nValidHits >= min_valid_hits)
        & (tracks.missingInnerHits == 0)
        & (tracks.missingMiddleHits == 0)
        & (tracks.pfRelIso03_chg < 0.05)
        & (abs(tracks.dz) < 0.5)
        & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
        & ((tracks.caloEnergy < 10.0) if apply_calo_cut else True)
        & ((tracks.missingOuterHits >= 3) if apply_outer_hits_cut else True)
        & (((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15)) if apply_electron_veto else True)
        & (((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15)) if apply_muon_veto else True)
        & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
        & d0_mask
    )


def fake_track_no_d0_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    d0_region: str = "sideband",
    pt_min: float = 55.0,
    sideband_min: float = 0.05,
    sideband_max: float = 0.50,
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
):
    """Fake-track control selection with the d0 requirement replaced.

    The fake-track estimate uses disappearing-track-like candidates with the
    nominal d0 requirement removed.  The transfer factor uses the ratio of the
    signal d0 window to the sideband, while the target-layer control yield is
    counted in the sideband.

    A thin wrapper combining :func:`fake_track_base_mask` and
    :func:`fake_track_layer_cut` -- see those for what each term covers.  A
    caller evaluating several layer bins for the same tracks/d0 region should
    call them separately instead, to avoid recomputing the layer-independent
    terms once per bin.
    """

    return fake_track_base_mask(
        tracks,
        d0_region=d0_region,
        pt_min=pt_min,
        sideband_min=sideband_min,
        sideband_max=sideband_max,
    ) & fake_track_layer_cut(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
    )


def fake_track_sideband_cutflow_masks(
    tracks,
    *,
    sideband_min: float = 0.05,
    sideband_max: float = 0.50,
):
    """Return cumulative fake-track sideband candidate masks.

    This is a diagnostic view of the fake-track sideband branch used for the
    JetMET fake-track normalization.  It follows the disappearing-track-like
    requirements with the nominal signal d0 requirement replaced by the
    sideband ``sideband_min <= |d0| < sideband_max`` requirement.
    """

    masks = {}
    mask = tracks.pt > 55.0
    masks["track_pt55"] = mask

    mask = mask & (abs(tracks.eta) < 2.1)
    masks["track_eta2p1"] = mask

    mask = mask & ~tracks.inECALCrack
    masks["track_noECALCrack"] = mask

    mask = mask & ~tracks.inDTWheelGap
    masks["track_noDTWheelGap"] = mask

    mask = mask & ~tracks.inCSCTransition
    masks["track_noCSCTransition"] = mask

    mask = mask & ~tracks.inTOBCrack
    masks["track_noTOBCrack"] = mask

    mask = mask & tracks.isFiducialECALTrack
    masks["track_fiducialECAL"] = mask

    mask = mask & (tracks.hp_nValidPixelHits >= 4)
    masks["track_pixelHits4"] = mask

    mask = mask & (tracks.hp_nValidHits >= 4)
    masks["track_validHits4"] = mask

    mask = mask & (tracks.missingInnerHits == 0)
    masks["track_noMissingInner"] = mask

    mask = mask & (tracks.missingMiddleHits == 0)
    masks["track_noMissingMiddle"] = mask

    mask = mask & (tracks.pfRelIso03_chg < 0.05)
    masks["track_chargedIso0p05"] = mask

    mask = mask & (abs(tracks.dz) < 0.5)
    masks["track_dz0p5"] = mask

    mask = mask & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
    masks["track_dRJet0p5"] = mask

    mask = mask & (tracks.caloEnergy < 10.0)
    masks["track_calo10"] = mask

    mask = mask & (tracks.missingOuterHits >= 3)
    masks["track_missingOuter3"] = mask

    mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    masks["track_electronVeto"] = mask

    mask = mask & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
    masks["track_muonVeto"] = mask

    mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    masks["track_tauVeto"] = mask

    abs_dxy = abs(tracks.dxy)
    mask = mask & (abs_dxy >= sideband_min) & (abs_dxy < sideband_max)
    masks["track_d0Sideband"] = mask

    masks["track_NLayers4"] = mask & analysis_layer_mask(tracks, "NLayers4")
    masks["track_NLayers5"] = mask & analysis_layer_mask(tracks, "NLayers5")
    masks["track_NLayers6plus"] = mask & analysis_layer_mask(tracks, "NLayers6plus")
    masks["track_combinedBins"] = mask & analysis_layer_mask(tracks, "combinedBins")

    return masks


def search_track_cutflow_masks(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
    require_no_missing_inner_middle: bool = True,
    pt_min: float = 55.0,
):
    """Return cumulative track masks for debugging the search-track selection.

    This is the single source of truth for the staged search-track selection --
    ``search_track_mask`` and the AN Table-18/19/20 wrappers below
    (``isolated_track_selection_cutflow_masks``/``candidate_track_selection_cutflow_masks``/
    ``disappearing_track_selection_cutflow_masks``) all derive from this function's
    cumulative ``masks`` dict rather than re-deriving the per-track cuts
    independently. Do not hand-duplicate any of these terms elsewhere -- a prior
    version of this codebase had ``search_track_mask`` maintain a separate,
    independently-hand-written boolean expression (via ``base_probe_track_mask``),
    which silently drifted out of sync with this function when the dE/dx term
    below was added to only one of the two.

    ``require_no_missing_inner_middle=False`` turns the missing-inner and
    missing-middle stages into pass-throughs (the stage keys are kept, so the
    cutflow structure is unchanged).  Only the missing-hits control region
    (legacy ``HitsSystematicsCtrlSelection``, see
    :func:`missing_hits_control_track_mask`) uses it: that region measures
    the missing inner/middle hit distributions, so it cannot also cut on them.
    """
    masks = {}
    # pt_min != 55 only for the lepton MC closure (relaxed track pT); the stage key keeps its name.
    mask = tracks.pt > pt_min
    masks["track_pt55"] = mask

    mask = mask & (abs(tracks.eta) < 2.1)
    masks["track_eta2p1"] = mask

    mask = mask & ~tracks.inECALCrack
    masks["track_noECALCrack"] = mask

    mask = mask & ~tracks.inDTWheelGap
    masks["track_noDTWheelGap"] = mask

    mask = mask & ~tracks.inCSCTransition
    masks["track_noCSCTransition"] = mask

    mask = mask & ~tracks.inTOBCrack
    masks["track_noTOBCrack"] = mask

    mask = mask & tracks.isFiducialECALTrack
    masks["track_fiducialECAL"] = mask

    mask = mask & (tracks.hp_nValidPixelHits >= 4)
    masks["track_pixelHits4"] = mask

    mask = mask & (tracks.hp_nValidHits >= 4)
    masks["track_validHits4"] = mask

    if require_no_missing_inner_middle:
        mask = mask & (tracks.missingInnerHits == 0)
    masks["track_noMissingInner"] = mask

    if require_no_missing_inner_middle:
        mask = mask & (tracks.missingMiddleHits == 0)
    masks["track_noMissingMiddle"] = mask

    mask = mask & (tracks.pfRelIso03_chg < 0.05)
    masks["track_chargedIso0p05"] = mask

    mask = mask & (abs(tracks.dxy) < 0.02)
    masks["track_dxy0p02"] = mask

    mask = mask & (abs(tracks.dz) < 0.5)
    masks["track_dz0p5"] = mask

    mask = mask & ((tracks.dRMinJet < 0.0) | (tracks.dRMinJet > 0.5))
    masks["track_dRJet0p5"] = mask

    mask = mask & layer_mask(tracks, layer)
    masks["track_layers4plus"] = mask

    if require_high_purity:
        mask = mask & tracks.isHighPurityTrack
    masks["track_highPurity"] = mask

    if require_dedx_max_over_median:
        # NLayers4/NLayers5 only (see PROBE_TRACK_DEDX_MAX_OVER_MEDIAN) --
        # probe_track_dedx_mask looks up each track's own layer count, so it
        # is a no-op for NLayers6plus+ and for any track missing the
        # dEdxMaximumOverMedian summary field (e.g. a sample produced before
        # the IsoTrackDeDxHit branch existed).
        mask = mask & probe_track_dedx_mask(tracks)
    masks["track_dedxMaxOverMedian"] = mask

    mask = mask & (tracks.caloEnergy < 10.0)
    masks["track_calo10"] = mask

    mask = mask & (tracks.missingOuterHits >= 3)
    masks["track_missingOuter3"] = mask

    mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    masks["track_electronVeto"] = mask

    mask = mask & ((tracks.dRMinMuon < 0.0) | (tracks.dRMinMuon > 0.15))
    masks["track_muonVeto"] = mask

    mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    masks["track_tauVeto"] = mask

    return masks


# Missing-hits (hit-drop) correction for simulation -- port of the legacy
# OSUT3Analysis/Collections/src/TrackBase.cc random hit removal (Run 2 method).
# Legacy draws 1 TOB decision + 50 outer-hit + 50 middle-hit decisions per track.
HIT_DROP_DRAWS_PER_LIST = 50
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _splitmix64(x):
    x = x + _GOLDEN
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def hit_drop_uniforms(run, luminosity_block, event, track_index):
    """Reproducible uniform draws in [0, 1), shape (n_tracks, 1 + 2 * 50).

    Counter-based (splitmix64 of run, lumi, event, track index and draw index),
    so a track gets the same draws whatever the chunking -- unlike the legacy
    clock-seeded generator. Column 0 decides the TOB drop, columns 1-50 the
    outer-hit drops, columns 51-100 the middle-hit drops.
    """
    with np.errstate(over="ignore"):
        key = _splitmix64(np.asarray(run, dtype=np.uint64))
        key = _splitmix64(key ^ np.asarray(luminosity_block, dtype=np.uint64))
        key = _splitmix64(key ^ np.asarray(event, dtype=np.uint64))
        key = _splitmix64(key ^ np.asarray(track_index, dtype=np.uint64))
        draws = np.arange(1 + 2 * HIT_DROP_DRAWS_PER_LIST, dtype=np.uint64)
        bits = _splitmix64(key[:, None] + draws[None, :] * _GOLDEN)
    return (bits >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def hit_drop_corrected_missing_hits(
    missing_middle,
    missing_outer,
    strip_layers,
    tob_layers,
    uniforms,
    *,
    p_middle,
    p_tob,
    p_pre_tob,
    p_post_tob,
):
    """Legacy hit-drop correction on flat per-track arrays.

    Returns (corrected missing middle hits, corrected missing outer hits):

    - with probability ``p_tob`` all TOB layers are dropped (added to the
      missing outer hits);
    - over the remaining strip layers, outer hits are dropped from the outside
      in with probability ``p_post_tob`` (TOB dropped) or ``p_pre_tob``, stopping
      at the first kept hit (legacy ``extraMissingOuterHits``);
    - each of those layers loses its hit with probability ``p_middle``; a loss
      counts as a missing middle hit only after the first kept hit (legacy
      ``extraMissingMiddleHits``).
    """
    n_draws = HIT_DROP_DRAWS_PER_LIST
    missing_middle = np.asarray(missing_middle)
    missing_outer = np.asarray(missing_outer)
    strip_layers = np.asarray(strip_layers)
    tob_layers = np.asarray(tob_layers)

    drop_tob = uniforms[:, 0] < p_tob
    dropped_tob_layers = np.where(drop_tob, tob_layers, 0)
    layers = np.clip(strip_layers - dropped_tob_layers, 0, n_draws)
    active = np.arange(n_draws)[None, :] < layers[:, None]

    outer_p = np.where(drop_tob, p_post_tob, p_pre_tob)[:, None]
    outer_drop = uniforms[:, 1 : 1 + n_draws] < outer_p
    stop = (~outer_drop) | (~active)  # first kept hit, or no more layers
    extra_outer = np.argmax(stop, axis=1)

    middle_drop = uniforms[:, 1 + n_draws : 1 + 2 * n_draws] < p_middle
    kept = active & ~middle_drop
    after_first_kept = np.cumsum(kept, axis=1) > 0
    extra_middle = np.sum(active & middle_drop & after_first_kept, axis=1)

    return (
        missing_middle + extra_middle,
        missing_outer + dropped_tob_layers + extra_outer,
    )


def apply_hit_drop_correction(events, tracks, probabilities):
    """Return ``tracks`` with hit-drop-corrected missing middle/outer hits.

    ``probabilities`` holds P0, P_TOB, P_preTOB, P_postTOB. The uncorrected
    counts are kept as ``missingMiddleHitsRaw``/``missingOuterHitsRaw``.

    Idempotent: if the tracks were already corrected (the ``*Raw`` fields exist),
    the correction is redone from the raw counts instead of on top of the
    corrected ones. PocketCoffea restores only calibrated collections between
    shape-variation passes, so IsoTrack reaches every pass after the nominal one
    already corrected (2026-12-01: double drop biased the syst_v1 shape variations).
    """
    import awkward as ak

    if "missingOuterHitsRaw" in tracks.fields:
        tracks = ak.with_field(tracks, tracks.missingMiddleHitsRaw, "missingMiddleHits")
        tracks = ak.with_field(tracks, tracks.missingOuterHitsRaw, "missingOuterHits")

    counts = ak.num(tracks)
    flat = ak.flatten(tracks)
    run, lumi, event = (
        np.repeat(ak.to_numpy(events[name]), ak.to_numpy(counts))
        for name in ("run", "luminosityBlock", "event")
    )
    track_index = ak.to_numpy(ak.flatten(ak.local_index(tracks, axis=1)))
    uniforms = hit_drop_uniforms(run, lumi, event, track_index)
    middle, outer = hit_drop_corrected_missing_hits(
        ak.to_numpy(flat.missingMiddleHits),
        ak.to_numpy(flat.missingOuterHits),
        ak.to_numpy(flat.hp_stripLayersWithMeasurement),
        ak.to_numpy(flat.hp_stripTOBLayersWithMeasurement),
        uniforms,
        p_middle=probabilities["P0"],
        p_tob=probabilities["P_TOB"],
        p_pre_tob=probabilities["P_preTOB"],
        p_post_tob=probabilities["P_postTOB"],
    )
    tracks = ak.with_field(tracks, tracks.missingMiddleHits, "missingMiddleHitsRaw")
    tracks = ak.with_field(tracks, tracks.missingOuterHits, "missingOuterHitsRaw")
    tracks = ak.with_field(
        tracks,
        ak.unflatten(middle.astype(np.int16), counts),
        "missingMiddleHits",
    )
    return ak.with_field(
        tracks,
        ak.unflatten(outer.astype(np.int16), counts),
        "missingOuterHits",
    )


def missing_hits_control_track_mask(
    tracks,
    *,
    layer: str = "combinedBins",
    require_high_purity: bool = True,
    require_dedx_max_over_median: bool = True,
    require_no_missing_inner_middle: bool = True,
):
    """Muon control-region track for the missing-hits corrections.

    Legacy ``MuonCtrlSelection`` (``candTrkSelection`` minus the muon veto):
    the AN Table-18 isolated-track endpoint -- including the highPurity and
    dE/dx max-over-median terms added since -- followed by the electron and
    tau vetoes.  No calorimeter-energy or missing-outer-hits requirement, so
    the selected tracks are real (mostly W->munu) muons whose missing-outer
    distribution the hit-drop fit compares between data and simulation.

    ``require_no_missing_inner_middle=False`` gives the legacy
    ``HitsSystematicsCtrlSelection`` (the same region without the missing
    inner/middle requirements), used for the missing-middle-hit fit and the
    inner/middle hit systematics.
    """

    masks = search_track_cutflow_masks(
        tracks,
        layer=layer,
        require_high_purity=require_high_purity,
        require_dedx_max_over_median=require_dedx_max_over_median,
        require_no_missing_inner_middle=require_no_missing_inner_middle,
    )
    mask = masks["track_dedxMaxOverMedian"]
    mask = mask & ((tracks.dRMinElectron < 0.0) | (tracks.dRMinElectron > 0.15))
    mask = mask & ((tracks.dRMinTauHad < 0.0) | (tracks.dRMinTauHad > 0.15))
    return mask


def search_event_cutflow_masks(
    analysis_event,
    *,
    met_min: float = 120.0,
    jet_pt_min: float = 110.0,
    jet_met_dphi_min: float = 0.5,
    dijet_dphi_max: float = 2.5,
):
    """Return cumulative event masks for debugging the search event selection."""
    masks = {}

    mask = analysis_event.METNoMu_pt >= met_min
    masks["event_metNoMu120"] = mask

    mask = mask & (analysis_event.leadingJet_pt > jet_pt_min)
    masks["event_leadingJet110"] = mask

    mask = mask & (abs(analysis_event.leadingJet_eta) < 2.4)
    masks["event_leadingJetEta2p4"] = mask

    mask = mask & analysis_event.leadingJet_tightLepVeto
    masks["event_leadingJetTightLepVeto"] = mask

    mask = mask & (
        (analysis_event.dijetMaxDeltaPhi < 0.0)
        | (analysis_event.dijetMaxDeltaPhi < dijet_dphi_max)
    )
    masks["event_dijetDphi2p5"] = mask

    mask = mask & (analysis_event.leadingJetMETNoMuDeltaPhi >= jet_met_dphi_min)
    masks["event_jetMetDphi0p5"] = mask

    return masks


def basic_event_selection_mask(
    analysis_event,
    *,
    met_min: float = 120.0,
    jet_pt_min: float = 110.0,
    jet_met_dphi_min: float = 0.5,
    dijet_dphi_max: float = 2.5,
):
    """AN-style BasicSelection event mask."""

    return search_event_cutflow_masks(
        analysis_event,
        met_min=met_min,
        jet_pt_min=jet_pt_min,
        jet_met_dphi_min=jet_met_dphi_min,
        dijet_dphi_max=dijet_dphi_max,
    )["event_jetMetDphi0p5"]


def add_event_derived_fields(events):
    """Build no-muon-MET/jet angular quantities without a custom event table."""
    import awkward as ak

    good = (
        (events.Jet.pt > 30.0)
        & (abs(events.Jet.eta) < 4.5)
        & run3_tight_lepton_veto_jet_mask(events.Jet)
    )
    jets = events.Jet[good]
    order = ak.argsort(jets.pt, ascending=False)
    jets = jets[order]
    leading_pt = ak.fill_none(ak.firsts(jets.pt), -1.0)
    leading_eta = ak.fill_none(ak.firsts(jets.eta), 999.0)
    leading_tight_lep_veto = leading_pt > 0.0
    leading_phi = ak.fill_none(ak.firsts(jets.phi), 0.0)

    first, second = ak.unzip(ak.combinations(jets.phi, 2, axis=1))
    dijet_max = ak.fill_none(
        ak.max(abs(delta_phi(first, second)), axis=1, mask_identity=True), -1.0
    )
    return ak.zip(
        {
            "METNoMu_pt": events.MetNoMu.pt,
            "METNoMu_phi": events.MetNoMu.phi,
            "leadingJet_pt": leading_pt,
            "leadingJet_eta": leading_eta,
            "leadingJet_tightLepVeto": leading_tight_lep_veto,
            "leadingJet_phi": leading_phi,
            "dijetMaxDeltaPhi": dijet_max,
            "leadingJetMETNoMuDeltaPhi": abs(
                delta_phi(leading_phi, events.MetNoMu.phi)
            ),
        }
    )


def met_trigger_efficiency_muons(events, *, match_dr: float = 0.01):
    """Tag muons of the MET-trigger efficiency, the legacy ``GrandOrDenominator`` (TriggerAnalysisSelections.py).

    pT > 55 GeV, |eta| < 2.1, tight ID, tight PF isolation (pfRelIso04_all < 0.15) and no missing inner or
    middle tracker hits. NanoAOD muons carry no hit pattern, so the hit cuts are taken from the muon's own
    IsolatedTrack (dR < ``match_dr``). The muon stands in for the disappearing track: it can fire the IsoTrk50
    leg, while MET-no-mu treats it as invisible.
    """
    import awkward as ak
    import numpy as np

    muons = events.Muon
    muons = muons[(muons.pt > 55.0) & (abs(muons.eta) < 2.1) & muons.tightId & (muons.pfRelIso04_all < 0.15)]
    tracks = events.IsoTrack
    tracks = tracks[(tracks.missingInnerHits == 0) & (tracks.missingMiddleHits == 0)]
    pairs = ak.cartesian({"mu": muons, "trk": tracks}, nested=True)
    dr = np.hypot(pairs.mu.eta - pairs.trk.eta, delta_phi(pairs.mu.phi, pairs.trk.phi))
    return muons[ak.any(dr < match_dr, axis=2)]


def met_trigger_efficiency_denominator(events, analysis_event):
    """Legacy ``GrandOrDenominator``: >= 1 tag muon (met_trigger_efficiency_muons) and a central leading jet
    (cutLeadJetCentral: |eta| <= 2.4, or no jet at all). The single-muon trigger is the mode's skim."""
    import awkward as ak

    has_muon = ak.num(met_trigger_efficiency_muons(events)) >= 1
    central = (abs(analysis_event.leadingJet_eta) <= 2.4) | (analysis_event.leadingJet_pt < 0)
    return has_muon & central


def signal_trigger_turnon_denominator(tracks, analysis_event, *, layer):
    """Legacy ``GrandOrDenominatorTrk`` (TriggerAnalysisSelections.py) in one layer bin, for the signal-MC MET-trigger
    turn-on per track length behind the legacy ``TriggerTurnOnSystematic``: a central leading jet
    (cutLeadJetCentral) and >= 1 track with pT > 55, |eta| < 2.5, high purity in the layer bin, |d0| < 0.02,
    |dz| < 0.5, >= 4 valid pixel and >= 4 valid hits, no missing inner or middle hits (uncorrected, legacy
    NoDrop) and charged PF isolation < 0.05 (the Nano stand-in for the legacy trackIsoNoPUDRp3/pt < 0.01, as in
    the search selection). No trigger and no MET requirement."""
    import awkward as ak

    track = (
        (tracks.pt > 55.0)
        & (abs(tracks.eta) < 2.5)
        & analysis_layer_mask(tracks, layer)
        & (abs(tracks.dxy) < 0.02)
        & (abs(tracks.dz) < 0.5)
        & (tracks.hp_nValidPixelHits >= 4)
        & (tracks.hp_nValidHits >= 4)
        & (tracks.missingInnerHits == 0)
        & (tracks.missingMiddleHits == 0)
        & (tracks.pfRelIso03_chg < 0.05)
    )
    central = (abs(analysis_event.leadingJet_eta) <= 2.4) | (analysis_event.leadingJet_pt < 0)
    return central & ak.any(track, axis=1)


def isr_zmumu_muons(events):
    """Muons passing the legacy ZtoMuMu muon cuts (pT > 26, |eta| < 2.1, tight ID, tight PF isolation)."""
    muons = events.Muon
    return muons[
        (muons.pt > 26.0)
        & (abs(muons.eta) < 2.1)
        & muons.tightId
        & (muons.pfRelIso04_all < 0.15)
    ]


def isr_zmumu_candidate(events, *, z_mass: float = 91.1876, window: float = 10.0):
    """Z->mumu control sample for the ISR scale factor (SIG-06), the legacy ``ZtoMuMu`` selection.

    Run 2 / dissertation ``BackgroundEstimation/python/ZtoMuMuSelections.py``: exactly two muons
    with pT > 26 GeV (IsoMu24 plateau; legacy cutMuonPairPt is ``== 2``), |eta| < 2.1, tight ID and
    tight PF isolation (pfRelIso04_all < 0.15), opposite charge and |m(mumu) - mZ| < 10 GeV. The
    single-muon trigger is the mode's skim. Returns one record per event with ``pass`` and the pair's
    ``pt``/``mass`` (-1 when there is no pair) -- the reconstructed pT(mumu) the legacy
    makeZToMuMuISRPlot.py compared between data and MC.
    """
    import awkward as ak
    import numpy as np

    selected = isr_zmumu_muons(events)
    two = ak.num(selected) == 2
    padded = ak.pad_none(selected, 2, axis=1, clip=True)
    first, second = padded[:, 0], padded[:, 1]
    px = first.pt * np.cos(first.phi) + second.pt * np.cos(second.phi)
    py = first.pt * np.sin(first.phi) + second.pt * np.sin(second.phi)
    mass = invariant_mass(first, second, first_mass=0.105658, second_mass=0.105658)
    opposite = first.charge * second.charge < 0
    in_window = abs(mass - z_mass) < window
    passed = ak.fill_none(two & opposite & in_window, False)
    return ak.zip(
        {
            "pass": passed,
            "pt": ak.fill_none(np.hypot(px, py), -1.0),
            "mass": ak.fill_none(mass, -1.0),
        }
    )


def met_no_mu_puppi(events):
    """MET-no-mu from Type-1 PUPPI MET with the PF muons added back (2026-10-28, DISAPPTRKS_PUPPI_METNOMU).

    ``events.PuppiMET`` must already be recomputed by PocketCoffea's METCalibrator from RawPuppiMET with the
    calibrated Jet and CorrT1METJet (JME Type-1 recipe for NanoAOD), so jets and MET use the same JEC -- the stored
    OSUNano MetNoMu was built from the MiniAOD PF Type-1 MET, whose 2023 data JEC is ~6-10 % low. Only PF muons are
    added back, as in met_no_mu_pf_only; NanoAOD muons below its pT threshold cannot be added (a few GeV at most).
    """
    import awkward as ak

    pf = events.Muon[events.Muon.isPFcand]
    met_x = events.PuppiMET.pt * np.cos(events.PuppiMET.phi) + ak.sum(pf.pt * np.cos(pf.phi), axis=1)
    met_y = events.PuppiMET.pt * np.sin(events.PuppiMET.phi) + ak.sum(pf.pt * np.sin(pf.phi), axis=1)
    return ak.zip({"pt": np.hypot(met_x, met_y), "phi": np.arctan2(met_y, met_x)})


def met_no_mu_pf_only(events):
    """MET with only the PF muons added back, the legacy Run 2 definition (OSUT3Analysis Met.cc: PF candidates
    with |pdgId| == 13).

    OSUNano's MetNoMuTableProducer adds every slimmed muon to the PF MET, but non-PF muons were never in the PF
    MET, so they inject fake momentum (found 2026-10-27; ~1 % effect on the basic selection, mostly through the
    jet-MET dphi cut, plus a rare fake-MET tail). Undo that by subtracting the non-PF NanoAOD muons
    (``Muon_isPFcand == 0``) from the stored value -- rebuilding from MET + PF muons would differ for an unrelated
    reason, since NanoAOD drops low-pT muons the producer used. Non-PF muons below the NanoAOD muon threshold
    cannot be removed (a few GeV at most).
    """
    import awkward as ak

    nonpf = events.Muon[~events.Muon.isPFcand]
    met_x = events.MetNoMu.pt * np.cos(events.MetNoMu.phi) - ak.sum(nonpf.pt * np.cos(nonpf.phi), axis=1)
    met_y = events.MetNoMu.pt * np.sin(events.MetNoMu.phi) - ak.sum(nonpf.pt * np.sin(nonpf.phi), axis=1)
    return ak.zip({"pt": np.hypot(met_x, met_y), "phi": np.arctan2(met_y, met_x)})

