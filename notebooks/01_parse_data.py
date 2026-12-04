# %% [markdown]
# # 01 — Parsing the raw PISA microdata
#
# This notebook documents how the per-year analysis CSVs in `data/` are
# produced from the raw PISA student and school questionnaire files.
# The heavy lifting lives in `parse_data.py`; the notebook just calls
# `parse_all()` and verifies the result.
#
# **Variables retained per student row**
#
# | Column        | Meaning                                             | Source              |
# |---------------|-----------------------------------------------------|---------------------|
# | `CNT`         | 3-letter country code                               | student file        |
# | `CNTSCHID` / `SCHOOLID` | school identifier (merge key)               | student + school    |
# | `ESCS`        | PISA index of economic, social, cultural status     | student file        |
# | `IMMIG`       | 1 native, 2 first-generation, 3 second-generation   | student file        |
# | `GENDER`      | 1 Female, 2 Male (canonicalised from ST04Q01/ST004D01T) | student file    |
# | `SCHOOL_TYPE` | 1 Public, 2 Private (canonicalised)                 | school file         |
# | `SCHLTYPE`    | 1 Public, 2 Private gov.-dep., 3 Private indep.     | school file         |
# | `W_FSTUWT`    | final student weight                                | student file        |
# | `W_FSTURWT1…80` / `W_FSTR1…80` | 80 BRR replicate weights           | student file        |
# | `PV1MATH…PVnMATH` | plausible values for mathematics                | student file        |
#
# The raw `ST*` questionnaire items are dropped to keep the CSVs small;
# the minimum set above is sufficient for the regression, equity-index
# and network analyses in this project.

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import pandas as pd
from parse_data import YEAR_SPECS, parse_all

# %% [markdown]
# ## Regenerate CSVs
#
# This call overwrites `data/df{year}.csv` for every supported cycle
# (2003 – 2025).  It reads ~5 GB of raw PISA text/SAV files, merges the
# school questionnaire into each student row, and writes about 3 GB of
# compact CSVs back out.  Total runtime on a laptop is roughly
# 15–25 minutes.
#
# Skip or restrict via the `years=` argument if you only need to
# regenerate a subset.

# %%
# parse_all(years=[2022])        # single year
# parse_all()                    # full pipeline

# %% [markdown]
# ## Sanity check: the 2022 output
#
# A quick inspection of the new columns to confirm that `GENDER`,
# `SCHOOL_TYPE` and `SCHLTYPE` were decoded as expected.

# %%
df = pd.read_csv("../data/df2022.csv", usecols=[
    "CNT", "GENDER", "IMMIG", "SCHOOL_TYPE", "SCHLTYPE",
])
print(f"{len(df):,} students in 2022")
print("\nGENDER (1=Female, 2=Male):")
print(df["GENDER"].value_counts(dropna=False))
print("\nSCHOOL_TYPE (1=Public, 2=Private):")
print(df["SCHOOL_TYPE"].value_counts(dropna=False))
print("\nSCHLTYPE (1=Public, 2=Private gov-dep, 3=Private indep):")
print(df["SCHLTYPE"].value_counts(dropna=False))

# %%
# Country-level missingness for the new variables. Countries with
# all-missing SCHOOL_TYPE report no public/private split in this cycle
# and will be excluded from the public/private analyses.
missing = (
    df.groupby("CNT")[["GENDER", "SCHOOL_TYPE", "SCHLTYPE"]]
      .apply(lambda g: g.isna().mean())
      .sort_values("SCHOOL_TYPE", ascending=False)
)
print("Countries with highest SCHOOL_TYPE missingness:")
missing.head(10)
