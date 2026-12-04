"""Precompute all cached tables used by the paper-ready notebooks.

Writes one CSV per (subgroup, year) into ``data/equity_{subgroup}_{year}.csv``
and per-year robustness sweeps into ``data/sweep_{G|K}_{year}.csv``.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from equity import (
    batch_equity_table, batch_mean_score, equity_table_with_brr,
    global_score_bins, subgroup, SUBGROUPS,
)


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

YEARS    = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]
SUB_NAMES = ["all", "female", "male", "native", "immigrant", "public", "private"]

# Per-country sample-size floor for each subgroup. The immigrant and
# private/public splits can produce tiny per-country samples, which
# inflate $E_c$ via histogram noise. The floors below were chosen by
# inspecting the diagnostic in notebooks/diag_subgroup_histograms.ipynb.
MIN_COUNTRY_N = {
    "all": 0,
    "female": 0,
    "male": 0,
    "native": 0,
    "immigrant": 200,
    "public": 100,
    "private": 100,
}

# Robustness sweeps
G_VALUES = [2, 3, 4, 5, 7, 10, 15, 20]
K_VALUES = [5, 7, 10, 15, 20, 30]
K_REF, G_REF = 10, 3


def run_equity(force: bool = False) -> None:
    for year in YEARS:
        t0 = time.time()
        df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
        n_pvs = 5 if year < 2015 else 10
        for s in SUB_NAMES:
            out_path = f"{DATA_DIR}/equity_{s}_{year}.csv"
            if os.path.exists(out_path) and not force:
                continue
            col, vals = subgroup(s)
            sub_for_bins = df[df[col].isin(list(vals))] if col in df.columns else df
            if len(sub_for_bins) < 1000:
                continue
            # Shared score bins: every subgroup uses the cycle's all-student
            # edges, so paired subgroup gaps compare like with like.
            score_bins = global_score_bins(df, K_REF, n_pvs=n_pvs)
            tab = equity_table_with_brr(
                df, year=year,
                n_score_bins=K_REF, n_escs_groups=G_REF, n_pvs=n_pvs,
                subgroup_col=col, subgroup_values=vals,
                score_bins=score_bins,
                min_country_n=MIN_COUNTRY_N.get(s, 0),
            )
            ms = batch_mean_score(
                df, year=year, n_pvs=n_pvs,
                subgroup_col=col, subgroup_values=vals,
            )
            tab = tab.merge(ms, on="country", how="left")
            tab["year"] = year
            tab["subgroup"] = s
            tab.to_csv(out_path, index=False)
        print(f"[{year}] equity tables done in {time.time()-t0:.1f}s")


def run_sweeps(force: bool = False) -> None:
    for year in YEARS:
        t0 = time.time()
        df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
        n_pvs = 5 if year < 2015 else 10

        out_G = f"{DATA_DIR}/sweep_G_{year}.csv"
        if force or not os.path.exists(out_G):
            rows = []
            score_bins = global_score_bins(df, K_REF, n_pvs=n_pvs)
            for G in G_VALUES:
                e = batch_equity_table(df, score_bins, G,
                                       weight_col="W_FSTUWT", n_pvs=n_pvs)
                piece = e.rename_axis("country").reset_index(name="equity_index")
                piece["G"] = G
                rows.append(piece)
            pd.concat(rows, ignore_index=True).to_csv(out_G, index=False)

        out_K = f"{DATA_DIR}/sweep_K_{year}.csv"
        if force or not os.path.exists(out_K):
            rows = []
            for K in K_VALUES:
                score_bins = global_score_bins(df, K, n_pvs=n_pvs)
                e = batch_equity_table(df, score_bins, G_REF,
                                       weight_col="W_FSTUWT", n_pvs=n_pvs)
                piece = e.rename_axis("country").reset_index(name="equity_index")
                piece["K"] = K
                rows.append(piece)
            pd.concat(rows, ignore_index=True).to_csv(out_K, index=False)

        print(f"[{year}] sweeps done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    force = "--force" in sys.argv
    run_equity(force=force)
    run_sweeps(force=force)
