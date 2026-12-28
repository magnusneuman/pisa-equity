"""Demo: the equity index E_c on a small simulated dataset.

    python demo/demo.py

Computes E_c, the mean score and the regression slope, each with its
standard error, for four made-up systems, and E_c for girls and boys
separately. The result is compared with expected_output.csv. No PISA data
and no LaTeX are needed. To use your own data, give the path of a file
with the same columns:

    python demo/demo.py my_data.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from equity import (batch_mean_score, equity_table_with_brr,  # noqa: E402
                    global_score_bins, subgroup)
from regression import regression_table  # noqa: E402

YEAR, N_PVS = 2022, 10   # 2022 file layout: ten plausible values
EXPECTED = os.path.join(HERE, "expected_output.csv")


def analyse(df: pd.DataFrame) -> pd.DataFrame:
    bins = global_score_bins(df, 10, n_pvs=N_PVS)

    def index_for(group: str) -> pd.DataFrame:
        col, values = subgroup(group)
        tab = equity_table_with_brr(df, year=YEAR, n_pvs=N_PVS, score_bins=bins,
                                    subgroup_col=col, subgroup_values=values)
        return tab.set_index("country").add_suffix(f"_{group}")

    out = index_for("all").rename(
        columns={"equity_index_all": "E_c", "equity_se_all": "E_c_se"})
    out = out.join(batch_mean_score(df, year=YEAR, n_pvs=N_PVS).set_index("country"))
    reg = regression_table(df, year=YEAR, n_pvs=N_PVS).set_index("country")
    out = out.join(reg[["beta", "beta_se"]])
    for group in ("female", "male"):
        out[f"E_c_{group}"] = index_for(group)[f"equity_index_{group}"]
    return out


if __name__ == "__main__":
    own_data = len(sys.argv) > 1
    path = sys.argv[1] if own_data else os.path.join(HERE, "demo_data.csv")
    result = analyse(pd.read_csv(path))
    print(result.round(4).to_string())
    if not own_data:
        expected = pd.read_csv(EXPECTED, index_col="country")
        ok = (list(expected.columns) == list(result.columns)
              and list(expected.index) == list(result.index)
              and np.allclose(expected, result, rtol=0, atol=1e-4))
        print("\nSame as expected_output.csv:", "yes" if ok else "NO")
        sys.exit(0 if ok else 1)
