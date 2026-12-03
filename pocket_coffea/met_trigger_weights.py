"""MET-trigger scale factor on the chargino signal (SIG-05) with its data/MC variations (SYST trigger), Run 2 method.

Legacy StandardAnalysis/plugins/TriggerWeightProducer.cc (grandOrWeight), applied to every MC event in Run 2's
default weights (EventWeights.py, applyTriggerReweighting=True): the signal MET-trigger OR efficiency in Muon data
over W->lnu MC, evaluated at the event's MET-no-mu, with the muon tag invisible. Beyond the last bin the last
bin applies. Variations as grandOrWeight{Data,MC}{Up,Down}: the data or the MC efficiency moved by its
statistical error (sf_data_up/down, sf_mc_up/down), named met_trigger_sf_{data,mc}{Up,Down} here.

Scale factors come from limits/.../scripts/make_met_trigger_scale_factors.py, keyed by run period. The period is
the dataset's ``year`` metadata, or the pileup target year for the 2023D-template runs (2024-2026 SF = that
year's data efficiency / the 2023D W->lnu efficiency). MET-no-mu is ``events.MetNoMu`` at weight time, i.e. the
recalibrated PUPPI MET-no-mu with DISAPPTRKS_PUPPI_METNOMU=1 (rebuilt in apply_object_preselection, before
compute_weights, per shape variation). The file is read once at configuration time and embedded, so Dask
workers need no extra transferred file.
"""

from __future__ import annotations

import json
from pathlib import Path

import awkward as ak
import numpy as np

from pocket_coffea.lib.weights.weights import WeightLambda

DEFAULT_PATH = (
    Path(__file__).resolve().parent / "data" / "met_trigger" / "met_trigger_scale_factors_jetid_v1.json"
)
PERIOD_FOR_YEAR = {
    "2022_preEE": "2022CD",
    "2022_postEE": "2022EFG",
    "2023_preBPix": "2023C",
    "2023_postBPix": "2023D",
}
FIELDS = ("edges", "sf", "sf_data_up", "sf_data_down", "sf_mc_up", "sf_mc_down")


def load_scale_factors(path=DEFAULT_PATH):
    table = json.loads(Path(path).read_text())
    return {
        period: {k: [float(x) for x in entry[k]] for k in FIELDS}
        for period, entry in table.items()
        if isinstance(entry, dict) and "sf" in entry
    }


def evaluate(scale_factors, met):
    """(nominal, [data up, MC up], [data down, MC down]) per event at MET-no-mu ``met``."""
    edges = np.asarray(scale_factors["edges"], dtype=float)
    met = np.asarray(met, dtype=float)
    idx = np.clip(np.searchsorted(edges, met, side="right") - 1, 0, len(scale_factors["sf"]) - 1)

    def at(key):
        return np.asarray(scale_factors[key], dtype=float)[idx]

    return at("sf"), [at("sf_data_up"), at("sf_mc_up")], [at("sf_data_down"), at("sf_mc_down")]


def make_met_trigger_weight(scale_factors, target_period=None):
    """Return the ``met_trigger_sf`` weight class (variations data, mc).

    ``target_period`` overrides the period from the dataset year (the 2023D-template runs for 2024-2026).
    """

    def compute(params, metadata, events, size, shape_variations):
        period = target_period or PERIOD_FOR_YEAR.get(metadata["year"])
        if period not in scale_factors:
            raise ValueError(f"met_trigger_sf weight: no scale factor for year={metadata['year']!r} (period {period!r})")
        nominal, up, down = evaluate(scale_factors[period], ak.to_numpy(events.MetNoMu.pt))
        return nominal, ["data", "mc"], up, down

    return WeightLambda.wrap_func(
        name="met_trigger_sf", function=compute, has_variations=True, variations=["data", "mc"]
    )
