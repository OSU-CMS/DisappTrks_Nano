"""Electron / photon / tau energy-scale variations propagated to PUPPI MET (W4, 2026-11-30).

Signal-systematic shape variations for the Run 3 disappearing-track search, following the JME MET
recommendations ("Leptons and photons": propagate each varied object to MET with the same variation
and nuisance parameter; avoid double counting with the jet and unclustered-energy terms; use the
current POG uncertainties):

- ``MET_ElectronESUp/Down``: EGM ``SmearAndSyst`` ``scale_up`` / ``scale_down`` (electronSS_EtDependent);
- ``MET_PhotonESUp/Down``: same, photonSS_EtDependent;
- ``MET_TauESUp/Down``: TAU ``tau_energy_scale`` ``up`` / ``down`` (DeepTau2018v2p5).

Muons are not varied: MET-no-mu treats the PF muons as invisible, so a muon energy-scale shift
cancels in it.

Only MET is shifted (the objects themselves enter the selection only through dR vetoes). The
nominal pass is untouched: this calibrator only acts in its own variations. It runs after
PocketCoffea's METCalibrator, so it shifts the recomputed Type-1 PUPPI MET, from which MetNoMu is
rebuilt in ``apply_object_preselection``.

Double counting: an object within dR < 0.4 of a Type-1 jet (Jet with pT > 15 GeV and EM fraction
< 0.9, or CorrT1METJet with pT > 15 GeV -- the METCalibrator selection) is skipped, because its
energy is already varied through JES/JER. The unclustered-energy term (NanoAOD
PuppiMET_ptUnclustered*) already excludes leptons, photons and taus. Photons sharing a supercluster
with an electron (``electronIdx >= 0``) are skipped.

Object selections (analysis choices, not from the JME page):
electrons pT > 10 GeV, |eta_SC| < 2.5, cut-based Veto; photons pT > 15 GeV, |eta| < 2.5, cut-based
Loose; taus = the analysis tau-veto objects (DeepTau2018v2p5 loosest WPs, new-DM finding, DM != 5, 6).
The TAU payload exists only for the Medium VSjet WP; it is used for these looser taus with
wp_VSe = VVLoose.
"""

from __future__ import annotations

import os
from functools import lru_cache

import awkward as ak
import numpy as np

CVMFS_POG = "/cvmfs/cms-griddata.cern.ch/cat/metadata"

# PocketCoffea MC year key -> POG campaign folder (signal MC campaigns; 2024-26 signal is 2023D MC).
POG_CAMPAIGN = {
    "2022_preEE": "Run3-22CDSep23-Summer22-NanoAODv12",
    "2022_postEE": "Run3-22EFGSep23-Summer22EE-NanoAODv12",
    "2023_preBPix": "Run3-23CSep23-Summer23-NanoAODv12",
    "2023_postBPix": "Run3-23DSep23-Summer23BPix-NanoAODv12",
}

OBJECTS = ("Electron", "Photon", "Tau")
VARIATIONS = tuple(f"MET_{obj}ES{direction}" for obj in OBJECTS for direction in ("Up", "Down"))

TYPE1_JET_PT_MIN = 15.0
TYPE1_JET_EM_MAX = 0.9
OVERLAP_DR = 0.4


def parse_variation(variation: str):
    """'MET_PhotonESUp' -> ('Photon', 'Up'); anything else -> None."""
    if variation not in VARIATIONS:
        return None
    body = variation[len("MET_"):]
    direction = "Up" if body.endswith("Up") else "Down"
    return body[: -len(direction) - len("ES")], direction


def newest_payload(pog: str, campaign: str, filename: str, base: str = CVMFS_POG) -> str:
    """Path of ``filename`` in the newest dated folder of a POG campaign on cvmfs."""
    folder = os.path.join(base, pog, campaign)
    for sub in sorted((x for x in os.listdir(folder) if x[:2] == "20"), reverse=True):
        path = os.path.join(folder, sub, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{filename} not found under {folder}")


@lru_cache(maxsize=None)
def _correction_set(path: str):
    import correctionlib

    return correctionlib.CorrectionSet.from_file(path)


def _delta_phi(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


def overlaps_type1_jets(objects, jets, corr_t1_jets, dr: float = OVERLAP_DR):
    """True for objects within dr of any Type-1 jet (Jet or CorrT1METJet entering Type-1 MET)."""
    type1 = jets[(jets.pt > TYPE1_JET_PT_MIN) & ((jets.chEmEF + jets.neEmEF) < TYPE1_JET_EM_MAX)]
    # Calibrated CorrT1METJet carries pt (JetsCalibrator); raw NanoAOD only rawPt.
    low_pt = corr_t1_jets.pt if "pt" in corr_t1_jets.fields else corr_t1_jets.rawPt
    low = corr_t1_jets[low_pt > TYPE1_JET_PT_MIN]
    near = ak.zeros_like(objects.pt, dtype=bool)
    for coll in (type1, low):
        pairs = ak.cartesian({"o": objects, "j": coll}, axis=1, nested=True)
        d = np.hypot(pairs.o.eta - pairs.j.eta, _delta_phi(pairs.o.phi, pairs.j.phi))
        near = near | ak.fill_none(ak.any(d < dr, axis=2), False)
    return near


def shifted_met(met_pt, met_phi, obj_pt, obj_phi, factor):
    """MET after scaling each object's pT by ``factor`` (objects jagged; factor 1 = no change).

    MET is minus the visible vector sum, so a larger object pT lowers MET along its direction.
    Events where no object moves keep their MET bit-for-bit (recomputing through cos/sin would add
    round-off that can move an event across a MET threshold).
    """
    dpt = obj_pt * (factor - 1.0)
    moved = ak.to_numpy(ak.any(dpt != 0.0, axis=1))
    dx = ak.sum(dpt * np.cos(obj_phi), axis=1)
    dy = ak.sum(dpt * np.sin(obj_phi), axis=1)
    mx = met_pt * np.cos(met_phi) - dx
    my = met_pt * np.sin(met_phi) - dy
    return (
        ak.where(moved, np.hypot(mx, my), met_pt),
        ak.where(moved, np.arctan2(my, mx), met_phi),
    )


def select_objects(events, obj: str):
    """Analysis object selection for the MET propagation (see module docstring)."""
    if obj == "Electron":
        e = events.Electron
        sc_eta = e.eta + e.deltaEtaSC
        return e[(e.pt > 10.0) & (abs(sc_eta) < 2.5) & (e.cutBased >= 1)]
    if obj == "Photon":
        g = events.Photon
        return g[(g.pt > 15.0) & (abs(g.eta) < 2.5) & (g.cutBased >= 1) & (g.electronIdx < 0)]
    if obj == "Tau":
        from disapptrks.selections import hadronic_tau_veto_object_mask

        t = events.Tau
        return t[hadronic_tau_veto_object_mask(t)]
    raise ValueError(obj)


def scale_factors(objects, obj: str, direction: str, campaign: str):
    """Per-object multiplicative energy-scale factor for the requested direction."""
    counts = ak.num(objects.pt)
    flat = {name: ak.to_numpy(ak.flatten(objects[name])) for name in objects.fields if name in (
        "pt", "eta", "r9", "deltaEtaSC", "decayMode", "genPartFlav")}
    if len(flat["pt"]) == 0:
        return ak.unflatten(np.ones(0), counts)
    if obj in ("Electron", "Photon"):
        fname = "electronSS_EtDependent.json.gz" if obj == "Electron" else "photonSS_EtDependent.json.gz"
        corr = _correction_set(newest_payload("EGM", campaign, fname))["SmearAndSyst"]
        sc_eta = flat["eta"] + flat["deltaEtaSC"] if obj == "Electron" else flat["eta"]
        syst = "scale_up" if direction == "Up" else "scale_down"
        factor = corr.evaluate(syst, flat["pt"], flat["r9"], sc_eta)
    else:
        corr = _correction_set(newest_payload("TAU", campaign, "tau.json.gz"))["tau_energy_scale"]
        syst = "up" if direction == "Up" else "down"
        factor = corr.evaluate(
            flat["pt"], flat["eta"], flat["decayMode"].astype(np.int64),
            flat["genPartFlav"].astype(np.int64), "DeepTau2018v2p5", "Medium", "VVLoose", syst,
        )
    return ak.unflatten(np.asarray(factor, dtype=np.float64), counts)


def _make_calibrator():
    from pocket_coffea.lib.calibrators.calibrator import Calibrator

    class METObjectScaleCalibrator(Calibrator):
        """MC-only e/gamma/tau energy-scale variations propagated to PUPPI MET (nominal untouched)."""

        name = "met_object_energy_scale"
        has_variations = True
        isMC_only = True
        calibrated_collections = ["PuppiMET.pt", "PuppiMET.phi"]

        def __init__(self, params=None, metadata=None, do_variations=True, **kwargs):
            super().__init__(params, metadata, do_variations, **kwargs)
            self.campaign = POG_CAMPAIGN.get(str(self.year))
            self._variations = list(VARIATIONS) if self.campaign else []

        def initialize(self, events):
            pass

        def calibrate(self, events, orig_colls, variation, already_applied_calibrators=None):
            met = events["PuppiMET"]
            parsed = parse_variation(variation)
            if parsed is None or not self.campaign:
                return {"PuppiMET.pt": met.pt, "PuppiMET.phi": met.phi}
            obj, direction = parsed
            objects = select_objects(events, obj)
            objects = objects[~overlaps_type1_jets(objects, events.Jet, events.CorrT1METJet)]
            factor = scale_factors(objects, obj, direction, self.campaign)
            pt, phi = shifted_met(met.pt, met.phi, objects.pt, objects.phi, factor)
            return {"PuppiMET.pt": pt, "PuppiMET.phi": phi}

    return METObjectScaleCalibrator


try:
    METObjectScaleCalibrator = _make_calibrator()
except ImportError:  # PocketCoffea not installed (e.g. plain unit-test environment)
    METObjectScaleCalibrator = None
