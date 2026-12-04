"""
Parse the raw PISA 2003-2025 student and school questionnaire files into
compact per-year CSVs that contain the minimal set of columns used in the
downstream analyses (country, ESCS, IMMIG, GENDER, SCHOOL_TYPE, SCHLTYPE,
final + replicate weights, mathematics plausible values).

Designed to be run once to regenerate ``data/df{year}.csv`` for every cycle.
The school questionnaire file is merged onto the student file so that
``GENDER`` (from the student file) and ``SCHOOL_TYPE`` / ``SCHLTYPE``
(from the school file) are available side-by-side with the usual
performance and socioeconomic variables.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


_REPO = os.path.dirname(os.path.abspath(__file__))
# Folder with the raw OECD files, one subfolder per cycle (see README).
# Set the environment variable PISA_RAW_DIR to point elsewhere.
RAW_ROOT = os.environ.get("PISA_RAW_DIR", os.path.join(_REPO, "raw"))
OUT_DIR = os.path.join(_REPO, "data")


# ---------------------------------------------------------------------------
# Per-year metadata: file paths, variable names and quirks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YearSpec:
    year: int
    n_pvs: int
    student_path: str
    school_path: str
    student_syntax: str | None   # only used for fixed-width years
    school_syntax: str | None    # only used for fixed-width years
    merge_keys: Tuple[str, ...]  # columns shared by student + school
    gender_col: str              # in student file
    pubpriv_col: str             # in school file (1=Public, 2=Private)
    schltype_col: str            # in school file (1=Priv-Ind, 2=Priv-GovDep, 3=Public)
    replicate_prefix: str        # "W_FSTURWT" (2015+) or "W_FSTR" (2003/2006/2009/2012)
    encoding: str = "latin1"
    pared_col: str = "PAREDINT"  # parental education in years; "PARED" before 2015
    # 2025: systems that allow a third gender option leave the binary
    # gender_col empty and report MALE (1 = male, 0 = female or other).
    gender_fallback_col: str | None = None


YEAR_SPECS: dict[int, YearSpec] = {
    2003: YearSpec(
        year=2003, n_pvs=5, pared_col="PARED",
        student_path=f"{RAW_ROOT}/2003/INT_stui_2003_v2.txt",
        school_path=f"{RAW_ROOT}/2003/INT_schi_2003.txt",
        student_syntax=f"{RAW_ROOT}/2003/PISA2003_SPSS_student.txt",
        school_syntax=f"{RAW_ROOT}/2003/PISA2003_SPSS_school.txt",
        merge_keys=("CNT", "SCHOOLID"),
        gender_col="ST03Q01",           # 2003 is the odd one: ST03Q01 = Sex
        pubpriv_col="SC03Q01",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTR",
    ),
    2006: YearSpec(
        year=2006, n_pvs=5, pared_col="PARED",
        student_path=f"{RAW_ROOT}/2006/INT_Stu06_Dec07.txt",
        school_path=f"{RAW_ROOT}/2006/INT_Sch06_Dec07.txt",
        student_syntax=f"{RAW_ROOT}/2006/PISA2006_SPSS_student.txt",
        school_syntax=f"{RAW_ROOT}/2006/PISA2006_SPSS_school.txt",
        merge_keys=("CNT", "SCHOOLID"),
        gender_col="ST04Q01",
        pubpriv_col="SC02Q01",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTR",
    ),
    2009: YearSpec(
        year=2009, n_pvs=5, pared_col="PARED",
        student_path=f"{RAW_ROOT}/2009/INT_STQ09_DEC11.txt",
        school_path=f"{RAW_ROOT}/2009/INT_SCQ09_Dec11.txt",
        student_syntax=f"{RAW_ROOT}/2009/PISA2009_SPSS_student.txt",
        school_syntax=f"{RAW_ROOT}/2009/PISA2009_SPSS_school.txt",
        merge_keys=("CNT", "SCHOOLID"),
        gender_col="ST04Q01",
        pubpriv_col="SC02Q01",   # "Public or private" (1=Public, 2=Private)
        schltype_col="SCHTYPE",  # NB: "SCHTYPE" in 2009 (no L); coding
                                 # already Public=1, Priv-GovDep=2, Priv-Indep=3
        replicate_prefix="W_FSTR",
    ),
    2012: YearSpec(
        year=2012, n_pvs=5, pared_col="PARED",
        student_path=f"{RAW_ROOT}/2012/INT_STU12_DEC03.txt",
        school_path=f"{RAW_ROOT}/2012/INT_SCQ12_DEC03.txt",
        student_syntax=f"{RAW_ROOT}/2012/SPSS syntax to read in student questionnaire data file.txt",
        school_syntax=f"{RAW_ROOT}/2012/SPSS syntax to read in school questionnaire data file.txt",
        merge_keys=("CNT", "SCHOOLID"),
        gender_col="ST04Q01",
        pubpriv_col="SC01Q01",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTR",
    ),
    2015: YearSpec(
        year=2015, n_pvs=10, pared_col="PARED",   # PAREDINT from 2018
        student_path=f"{RAW_ROOT}/2015/CY6_MS_CMB_STU_QQQ.sav",
        school_path=f"{RAW_ROOT}/2015/CY6_MS_CMB_SCH_QQQ.sav",
        student_syntax=None,
        school_syntax=None,
        merge_keys=("CNTSCHID",),
        gender_col="ST004D01T",
        pubpriv_col="SC013Q01TA",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTURWT",
    ),
    2018: YearSpec(
        year=2018, n_pvs=10,
        student_path=f"{RAW_ROOT}/2018/CY07_MSU_STU_QQQ.sav",
        school_path=f"{RAW_ROOT}/2018/CY07_MSU_SCH_QQQ.sav",
        student_syntax=None,
        school_syntax=None,
        merge_keys=("CNTSCHID",),
        gender_col="ST004D01T",
        pubpriv_col="SC013Q01TA",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTURWT",
    ),
    2022: YearSpec(
        year=2022, n_pvs=10,
        student_path=f"{RAW_ROOT}/2022/CY08MSP_STU_QQQ.SAV",
        school_path=f"{RAW_ROOT}/2022/CY08MSP_SCH_QQQ.SAV",
        student_syntax=None,
        school_syntax=None,
        merge_keys=("CNTSCHID",),
        gender_col="ST004D01T",
        pubpriv_col="SC013Q01TA",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTURWT",
    ),
    2025: YearSpec(
        year=2025, n_pvs=10, gender_fallback_col="MALE",
        student_path=f"{RAW_ROOT}/2025/CY09_MS_STU_PUF.sav",
        school_path=f"{RAW_ROOT}/2025/CY09_MS_SCH_PUF.sav",
        student_syntax=None,
        school_syntax=None,
        merge_keys=("CNTSCHID",),
        gender_col="ST004D01T",
        pubpriv_col="SC013Q01TA",
        schltype_col="SCHLTYPE",
        replicate_prefix="W_FSTURWT",
    ),
}


# ---------------------------------------------------------------------------
# Fixed-width helpers for 2003-2012 data
# ---------------------------------------------------------------------------
_COLSPEC_RE = re.compile(r"(\w+)\s+(\d+)\s*-\s*(\d+)")
_DATA_LIST_END_RE = re.compile(
    r"^\s*(VARIABLE\s+LABELS?|VARIABLE\s+LEVEL|FORMATS?|VALUE\s+LABELS?|"
    r"MISSING\s+VALUES?|EXECUTE|SAVE|BEGIN\s+DATA)\b",
    re.IGNORECASE,
)


def _parse_fixed_width_syntax(syntax_path: str, encoding: str = "latin1"):
    """Return (names, colspecs) for the DATA LIST block of a PISA SPSS syntax file.

    ``colspecs`` is a list of ``(start, end)`` tuples in 0-indexed,
    end-exclusive form suitable for :func:`pandas.read_fwf`.

    SPSS syntax files start with a ``DATA LIST`` block that gives (name,
    start, end) for every column in 1-indexed inclusive form, followed by
    VALUE LABELS / VARIABLE LABELS sections. Later sections can contain
    spurious matches for the "NAME  NUMBER - NUMBER" regex (e.g.
    ``"Year 10 - 12"``), which would inflate the spec vector. We therefore
    only scan the lines up to the first non-DATA-LIST SPSS section.

    The DATA LIST can also contain unused positions between columns (e.g.
    position 21 is skipped between STIDSTD and ST01Q01 in PISA 2003), so we
    use explicit ``(start, end)`` pairs rather than cumulative widths.
    """
    with open(syntax_path, encoding=encoding) as f:
        lines = f.readlines()

    # Find where the DATA LIST block ends
    in_data_list = False
    data_block_lines: list[str] = []
    for line in lines:
        if not in_data_list:
            if line.lstrip().upper().startswith("DATA LIST"):
                in_data_list = True
            continue
        if _DATA_LIST_END_RE.match(line):
            break
        data_block_lines.append(line)

    data_block = "".join(data_block_lines)
    matches = _COLSPEC_RE.findall(data_block)
    if not matches:
        # Fall back to full file (preserves old behaviour for non-PISA syntax)
        matches = _COLSPEC_RE.findall("".join(lines))
    if not matches:
        raise ValueError(f"No column specs found in {syntax_path}")

    names = [m[0] for m in matches]
    starts = [int(m[1]) for m in matches]   # 1-indexed inclusive
    ends = [int(m[2]) for m in matches]     # 1-indexed inclusive
    colspecs = [(s - 1, e) for s, e in zip(starts, ends)]  # 0-indexed, end-exclusive

    # Disambiguate duplicate column names (some blocks repeat)
    seen: dict[str, int] = {}
    unique_names: list[str] = []
    for col in names:
        if col in seen:
            seen[col] += 1
            unique_names.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 1
            unique_names.append(col)
    return unique_names, colspecs


def _read_fixed_width(data_path: str, syntax_path: str,
                      usecols: Iterable[str],
                      encoding: str = "latin1") -> pd.DataFrame:
    """Read only ``usecols`` from a fixed-width PISA data file."""
    names, colspecs = _parse_fixed_width_syntax(syntax_path, encoding=encoding)
    # Match names case-insensitively (the 2012 syntax writes "hisei") and
    # return them under the requested spelling.
    requested = {c.upper(): c for c in usecols}
    names = [requested.get(n.upper(), n) for n in names]

    want = set(usecols)
    missing = want - set(names)
    if missing:
        raise KeyError(f"Columns not found in {syntax_path}: {sorted(missing)}")

    # Only ask pandas to parse the columns we care about. Using colspecs +
    # names (same length, restricted to the kept columns) is faster and
    # avoids any confusion from unused trailing columns.
    kept = [(n, cs) for n, cs in zip(names, colspecs) if n in want]
    kept_names = [n for n, _ in kept]
    kept_colspecs = [cs for _, cs in kept]

    df = pd.read_fwf(
        data_path,
        colspecs=kept_colspecs,
        names=kept_names,
        encoding=encoding,
        dtype=str,
    )
    return df


# ---------------------------------------------------------------------------
# SPSS (.sav) helpers for 2015+
# ---------------------------------------------------------------------------
def _read_sav(path: str, usecols: Iterable[str]) -> pd.DataFrame:
    import pyreadstat
    # Match names case-insensitively (2015 writes "hisei") and return them
    # under the requested spelling. pyreadstat silently skips unknown names.
    _, meta = pyreadstat.read_sav(path, metadataonly=True)
    actual = {c.upper(): c for c in meta.column_names}
    usecols = list(usecols)
    missing = [c for c in usecols if c.upper() not in actual]
    if missing:
        raise KeyError(f"Columns not found in {path}: {missing}")
    df, _ = pyreadstat.read_sav(path, usecols=[actual[c.upper()] for c in usecols])
    return df.rename(columns={actual[c.upper()]: c for c in usecols})


# ---------------------------------------------------------------------------
# Column selection
# ---------------------------------------------------------------------------
def _student_columns(spec: YearSpec) -> List[str]:
    pv_cols = [f"PV{p}MATH" for p in range(1, spec.n_pvs + 1)]
    rep_cols = [f"{spec.replicate_prefix}{r}" for r in range(1, 81)]
    base = ["CNT"] + list(spec.merge_keys) + [
        "ESCS", "IMMIG", spec.gender_col, "W_FSTUWT",
        # ESCS components, kept for robustness checks on the SES measure
        "HISEI", spec.pared_col, "HOMEPOS",
    ] + ([spec.gender_fallback_col] if spec.gender_fallback_col else [])
    # Remove duplicates while preserving order (CNT may also be in merge_keys)
    seen, uniq = set(), []
    for c in base:
        if c not in seen:
            seen.add(c); uniq.append(c)
    return uniq + pv_cols + rep_cols


def _school_columns(spec: YearSpec) -> List[str]:
    # Include only the merge keys plus the variables of interest from the
    # school file; ``CNT`` always comes from the student frame after merge.
    cols = list(spec.merge_keys) + [spec.pubpriv_col, spec.schltype_col]
    seen, uniq = set(), []
    for c in cols:
        if c not in seen:
            seen.add(c); uniq.append(c)
    return uniq


# ---------------------------------------------------------------------------
# Numeric coercion and missing-value handling
# ---------------------------------------------------------------------------
def _to_numeric(df: pd.DataFrame, cols: Iterable[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def _clean_missing_categorical(s: pd.Series, valid: Iterable[int]) -> pd.Series:
    """Keep only the listed valid codes, everything else -> NaN."""
    valid_set = set(valid)
    return s.where(s.isin(valid_set))


def _clean_escs(s: pd.Series) -> pd.Series:
    """ESCS valid range is roughly [-6, 5]; older files use 9997/999/etc as missing."""
    s = pd.to_numeric(s, errors="coerce")
    s = s.mask(s > 90)       # 97 / 98 / 99 / 9997 ...
    s = s.mask(s < -90)
    return s


# ---------------------------------------------------------------------------
# Per-year orchestration
# ---------------------------------------------------------------------------
def parse_year(year: int, out_dir: str = OUT_DIR, overwrite: bool = True) -> str:
    spec = YEAR_SPECS[year]
    out_path = os.path.join(out_dir, f"df{year}.csv")
    if os.path.exists(out_path) and not overwrite:
        print(f"[{year}] {out_path} already exists; skipping (overwrite=False).")
        return out_path

    stu_cols = _student_columns(spec)
    sch_cols = _school_columns(spec)

    print(f"[{year}] reading student file: {spec.student_path}")
    if spec.student_path.lower().endswith(".sav"):
        stu = _read_sav(spec.student_path, usecols=stu_cols)
    else:
        stu = _read_fixed_width(spec.student_path, spec.student_syntax,
                                usecols=stu_cols, encoding=spec.encoding)

    print(f"[{year}] reading school file:  {spec.school_path}")
    if spec.school_path.lower().endswith(".sav"):
        sch = _read_sav(spec.school_path, usecols=sch_cols)
    else:
        sch = _read_fixed_width(spec.school_path, spec.school_syntax,
                                usecols=sch_cols, encoding=spec.encoding)

    # --- type coercion -----------------------------------------------------
    pv_cols  = [f"PV{p}MATH" for p in range(1, spec.n_pvs + 1)]
    rep_cols = [f"{spec.replicate_prefix}{r}" for r in range(1, 81)]
    numeric_stu = pv_cols + rep_cols + [
        "W_FSTUWT", "ESCS", "IMMIG", spec.gender_col,
        "HISEI", spec.pared_col, "HOMEPOS",
    ] + ([spec.gender_fallback_col] if spec.gender_fallback_col else [])
    _to_numeric(stu, numeric_stu)
    _to_numeric(sch, [spec.pubpriv_col, spec.schltype_col])

    # Merge keys are strings in fixed-width years, floats in .sav — align types
    for k in spec.merge_keys:
        if stu[k].dtype != sch[k].dtype:
            stu[k] = stu[k].astype(str).str.strip()
            sch[k] = sch[k].astype(str).str.strip()
        else:
            if stu[k].dtype == object:
                stu[k] = stu[k].astype(str).str.strip()
                sch[k] = sch[k].astype(str).str.strip()

    # --- merge school → student -------------------------------------------
    print(f"[{year}] merging {len(stu):,} student rows with {len(sch):,} school rows "
          f"on {list(spec.merge_keys)}")
    df = stu.merge(sch, on=list(spec.merge_keys), how="left")

    # --- rename to canonical names ----------------------------------------
    df = df.rename(columns={
        spec.gender_col:  "GENDER",
        spec.pubpriv_col: "SCHOOL_TYPE",
        spec.schltype_col: "SCHLTYPE",
        spec.pared_col:   "PARED",
    })

    # --- clean categorical codes ------------------------------------------
    df["GENDER"]      = _clean_missing_categorical(df["GENDER"],      [1, 2])
    if spec.gender_fallback_col:
        # MALE: 1 = male -> 2, 0 = female or other -> 1 (our female code)
        fb = _clean_missing_categorical(df.pop(spec.gender_fallback_col), [0, 1])
        df["GENDER"] = df["GENDER"].fillna(fb.map({0: 1, 1: 2}))
    df["SCHOOL_TYPE"] = _clean_missing_categorical(df["SCHOOL_TYPE"], [1, 2])
    df["SCHLTYPE"]    = _clean_missing_categorical(df["SCHLTYPE"],    [1, 2, 3])
    # Normalise SCHLTYPE coding across years to
    #   1 = Public
    #   2 = Private government-dependent
    #   3 = Private independent
    # In 2003/2006/2012/2015/2018/2022 the raw SCHLTYPE codes are the
    # reverse (1=Priv-Indep, 2=Priv-GovDep, 3=Public). 2009's SCHTYPE is
    # already in the Public=1 convention, so only remap the other years.
    if spec.year != 2009:
        df["SCHLTYPE"] = df["SCHLTYPE"].replace({1: 3, 3: 1})
    if "IMMIG" in df.columns:
        df["IMMIG"] = _clean_missing_categorical(df["IMMIG"], [1, 2, 3])
    df["ESCS"] = _clean_escs(df["ESCS"])
    # Components: HISEI is 11-89 and PARED 0-18 years, so larger values
    # are missing codes (97/98/99, 997, 9997 ...); HOMEPOS is a WLE like ESCS.
    df["HISEI"]   = pd.to_numeric(df["HISEI"], errors="coerce").mask(lambda s: s > 90)
    df["PARED"]   = pd.to_numeric(df["PARED"], errors="coerce").mask(lambda s: s > 30)
    df["HOMEPOS"] = _clean_escs(df["HOMEPOS"])

    # --- drop rows that cannot support any analysis -----------------------
    # Rows without ESCS are kept: they cannot enter E_c or the regression
    # (those functions drop them), but they belong in the mean scores.
    # Dropping them here would bias the means upward, because students
    # without ESCS score lower and their share varies between cycles.
    before = len(df)
    df = df.dropna(subset=pv_cols)
    print(f"[{year}] dropped {before - len(df):,} rows missing PVs; "
          f"{len(df):,} remain ({df['ESCS'].isna().sum():,} without ESCS)")

    # --- save --------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[{year}] wrote {out_path} "
          f"({len(df):,} rows x {df.shape[1]} cols, "
          f"{os.path.getsize(out_path)/1e6:.1f} MB)")
    return out_path


def parse_all(years: Iterable[int] = tuple(YEAR_SPECS.keys()),
              out_dir: str = OUT_DIR,
              overwrite: bool = True) -> None:
    for y in years:
        parse_year(y, out_dir=out_dir, overwrite=overwrite)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regenerate PISA per-year CSVs.")
    ap.add_argument("--years", nargs="*", type=int,
                    default=list(YEAR_SPECS.keys()))
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--no-overwrite", action="store_true")
    args = ap.parse_args()
    parse_all(years=args.years, out_dir=args.out_dir,
              overwrite=not args.no_overwrite)
