"""Higgsino production-mode reweighting of the AMSB higgsino signal to the theory cross-section mix.

The higgsino signal is generated as C1N1, C1N2 and C1C1 (no N1N2) in MadGraph's own mix (at 500 GeV about
C1N2 0.55, C1C1 0.28, C1N1 0.17), but the higgsino cross section used for the limits (SUSY xsec WG, as in the
legacy signal_cross_sections_higgsino) treats N1 and N2 as degenerate with the same production cross section:
sigma = sigma(C1C1) + 2 x sigma(N1C1). The production modes have different acceptances (C1C1 has two
charginos), so each event is weighted by f_target / f_generated of its mode, with

    f_target(C1C1) = sigma(C1C1) / sigma,   f_target(C1N1) = f_target(C1N2) = sigma(N1C1) / sigma,

and f_generated the genWeight-weighted fraction of the mode in that mass point's samples of the same MC campaign
(picked by the dataset "year"; the four lifetimes pooled, since the production mix cannot depend on the lifetime,
but not the campaigns: at 100 GeV C1N1 is 0.189 in the 2022 samples and 0.196 in the 2023 ones). The mean weight
over a generated sample is therefore 1, so the sum_genweights normalization is unchanged.

The mode is read from the hard-process (statusFlags bit 7) electroweakinos in GenPart: two charginos (1000024)
= C1C1, one chargino plus 1000022 = C1N1, plus 1000023 = C1N2. Datasets that are not AMSB higgsino (dataset
name without "AMSB_Higgsino_M<mass>GeV") get weight 1 exactly, so wino outputs are unchanged.

The table (data/higgsino/process_weights_v1.json, from limits/.../scripts/make_higgsino_process_weights.py) is
read once at configuration time and embedded, so Dask workers need no extra transferred file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import awkward as ak
import numpy as np

from pocket_coffea.lib.weights.weights import WeightLambda

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "higgsino" / "process_weights_v1.json"
HIGGSINO_DATASET = re.compile(r"AMSB_Higgsino_M(\d+)GeV_")
MODES = ("C1C1", "C1N1", "C1N2")


def load_table(path=DEFAULT_PATH):
    """{mass (str): {year: (w_C1C1, w_C1N1, w_C1N2)}}"""
    table = json.loads(Path(path).read_text())
    return {
        str(m): {year: tuple(float(e["weight"][mode]) for mode in MODES) for year, e in by_year.items()}
        for m, by_year in table["masses"].items()
    }


def production_mode_codes(genpart):
    """Per event: 0 = C1C1, 1 = C1N1, 2 = C1N2, -1 = anything else (from the hard-process electroweakinos)."""
    pid = abs(genpart.pdgId)
    hard = ((genpart.statusFlags >> 7) & 1) == 1
    p = pid[hard & ((pid == 1000022) | (pid == 1000023) | (pid == 1000024))]
    n = ak.to_numpy(ak.num(p))
    nc = ak.to_numpy(ak.sum(p == 1000024, axis=1))
    n1 = ak.to_numpy(ak.sum(p == 1000022, axis=1))
    n2 = ak.to_numpy(ak.sum(p == 1000023, axis=1))
    code = np.full(len(n), -1, dtype=np.int64)
    code[(n == 2) & (nc == 2)] = 0
    code[(n == 2) & (nc == 1) & (n1 == 1)] = 1
    code[(n == 2) & (nc == 1) & (n2 == 1)] = 2
    return code


def make_higgsino_process_weight(table):
    """Return the ``higgsino_process`` weight class (no variations)."""

    def compute(params, metadata, events, size, shape_variations):
        match = HIGGSINO_DATASET.search(metadata["dataset"])
        if match is None:
            return np.ones(size)
        mass, year = match.group(1), metadata["year"]
        if year not in table.get(mass, {}):
            raise ValueError(f"higgsino_process weight: no entry for M{mass} GeV, year {year!r} ({metadata['dataset']})")
        code = production_mode_codes(events.GenPart)
        if (code < 0).any():
            raise ValueError(
                f"higgsino_process weight: {(code < 0).sum()} events with no C1C1/C1N1/C1N2 hard process "
                f"({metadata['dataset']})"
            )
        return np.asarray(table[mass][year])[code]

    return WeightLambda.wrap_func(name="higgsino_process", function=compute, has_variations=False)
