"""
Information-theoretic equity index and supporting utilities.

The equity index ``E_c`` for country ``c`` is one minus the mean
Jensen-Shannon divergence between the conditional score distributions
``P_c(s | ESCS=g)`` for each ESCS group ``g`` and the country's marginal
score distribution ``P_c(s) = sum_g P_c(s, g)``. ``E_c`` is 1 when
achievement is independent of socioeconomic background, and falls as the
stratification by ESCS becomes stronger.

Binning convention. The score axis uses GLOBAL quantile cut-offs
(common across all countries in a cycle), so ``high score`` means the
same thing in every country. The ESCS axis uses WITHIN-COUNTRY
quantile cut-offs, so ``low ESCS`` is the country's own bottom
``1/G``-th of students by socioeconomic status, not the global bottom.
This makes ``E_c`` a measure of within-country socioeconomic
stratification of achievement, decoupled from the country's average
ESCS level.

All computations respect the PISA design: we average over the plausible
values for achievement and use the final student weight ``W_FSTUWT`` for
point estimates. Uncertainty combines the 80 replicate weights (PISA's
BRR replicates are Fay-modified with k = 0.5, so the sampling variance
is the sum of squared replicate deviations divided by
``G (1-k)^2 = 20``) with the between-imputation variance across
plausible values via Rubin's rules.

The module exposes two levels of abstraction:
  * :func:`country_histograms`                   - 2-D joint histograms
  * :func:`equity_index_jsd_country`             - scalar per country
  * :func:`equity_index_with_replicates`         - scalar + BRR SE
  * :func:`equity_table`                         - tidy DataFrame across
    all countries, optionally stratified by a subgroup variable.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

# PISA's 80 replicate weights are Fay-modified BRR with k = 0.5, so the
# sampling variance of a statistic is the sum of squared replicate
# deviations divided by G (1-k)^2 = 80 * 0.25 = 20 (PISA Data Analysis
# Manual). Dividing by 80 (the plain-BRR formula) would understate every
# standard error by a factor of 2.
FAY_DENOM = 20.0


# ---------------------------------------------------------------------------
# Probabilistic primitives
# ---------------------------------------------------------------------------
def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence in bits (base-2 logarithm).

    With base-2 logs the divergence between two distributions is
    bounded above by 1 bit, so the equity index ``E_c = 1 - mean JSD``
    is bounded below by 0.
    """
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m)))


# ---------------------------------------------------------------------------
# Binning helpers
# ---------------------------------------------------------------------------
def _pv_cols(n_pvs: int, domain: str = "MATH") -> list[str]:
    return [f"PV{i}{domain}" for i in range(1, n_pvs + 1)]


def global_score_bins(
    df: pd.DataFrame,
    n_score_bins: int,
    n_pvs: int = 10,
    domain: str = "MATH",
) -> np.ndarray:
    """Global quantile bin edges for the SCORE axis only.

    The ESCS axis is binned by within-country tertiles (see
    :func:`_within_country_escs_digit`), so its edges differ per
    country and are not returned here.
    """
    pvs = _pv_cols(n_pvs, domain)
    sub = df.dropna(subset=["CNT", "W_FSTUWT", "ESCS"] + pvs)
    all_scores = sub[pvs].values.ravel()
    return np.quantile(all_scores, np.linspace(0, 1, n_score_bins + 1))


def _weighted_hist2d(x, y, w, xb, yb):
    H, _, _ = np.histogram2d(x, y, bins=[xb, yb], weights=w)
    return H


def _within_country_escs_digit(
    escs: np.ndarray, n_groups: int
) -> np.ndarray:
    """Assign each value of ``escs`` to one of ``n_groups`` quantile-based
    bins computed *on this array alone*.

    Used per country to build a within-country ESCS digitisation:
    ``low'' is the country's bottom 1/n_groups-th of students by ESCS,
    not the global bottom. Returns integer indices in [0, n_groups-1].
    """
    edges = np.quantile(escs, np.linspace(0, 1, n_groups + 1))
    # Interior edges; np.digitize uses right-exclusive bins so values
    # equal to the max land in the last bin if we clip. The clip also
    # protects against duplicate ESCS values producing degenerate edges.
    return np.clip(np.digitize(escs, edges[1:-1]), 0, n_groups - 1)


def country_histograms(
    df: pd.DataFrame,
    score_bins: np.ndarray,
    n_escs_groups: int,
    *,
    weight_col: str = "W_FSTUWT",
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
) -> dict[str, np.ndarray]:
    """Per-country 2-D joint histograms P(score, ESCS-tertile), summed over PVs.

    The score axis is binned by ``score_bins`` (global edges). The ESCS
    axis is binned by within-country quantiles into ``n_escs_groups``
    equal-mass strata, so each country contributes the same number of
    students to its ``low``, ``middle`` and ``high`` ESCS groups.

    If ``subgroup_col``/``subgroup_values`` are provided, only students
    whose value of ``subgroup_col`` is in ``subgroup_values`` contribute,
    and the within-country tertiles are computed on that subgroup pool.
    """
    pvs = _pv_cols(n_pvs, domain)
    required = ["CNT", weight_col, "ESCS"] + pvs
    if subgroup_col is not None:
        required = required + [subgroup_col]
    sub = df.dropna(subset=required)
    if subgroup_values is not None:
        sub = sub[sub[subgroup_col].isin(list(subgroup_values))]

    out: dict[str, np.ndarray] = {}
    for country, g in sub.groupby("CNT"):
        if len(g) < n_escs_groups:
            continue
        escs_edges = np.quantile(g["ESCS"].to_numpy(),
                                 np.linspace(0, 1, n_escs_groups + 1))
        H = np.zeros((len(score_bins) - 1, n_escs_groups))
        for pv in pvs:
            H += _weighted_hist2d(g[pv], g["ESCS"], g[weight_col],
                                  score_bins, escs_edges)
        H /= len(pvs)
        total = H.sum()
        if total > 0:
            H /= total
        out[country] = H
    return out


# ---------------------------------------------------------------------------
# Equity index
# ---------------------------------------------------------------------------
def equity_index_jsd_country(
    H: np.ndarray,
    *,
    min_mass: float = 1e-3,
) -> float:
    """Within-country equity index, defined as

        E_c = 1 - (1/G) sum_g JSD(P_c(score|g), P_c(score)),

    where ``P_c(score) = sum_g P_c(score, g)`` is the country
    marginal score distribution and the sum runs over the within-country
    SES tertiles. ``E_c = 1`` when achievement is independent of
    socioeconomic group (full equity); ``E_c`` decreases as
    socioeconomic stratification grows. With base-2 logs the JSD is in
    bits and ``E_c`` is bounded above by 1 and below by 0.
    """
    # Country marginal score distribution (sum across ESCS groups).
    p_marg = H.sum(axis=1)
    total = p_marg.sum()
    if total <= 0:
        return float("nan")
    p_marg = p_marg / total

    jsds: list[float] = []
    for e in range(H.shape[1]):
        col = H[:, e]
        if col.sum() > min_mass:
            p_cond = col / col.sum()
            jsds.append(jsd(p_cond, p_marg))
    if len(jsds) < 2:
        return float("nan")
    return float(1.0 - np.mean(jsds))


def equity_index_table(
    df: pd.DataFrame,
    *,
    n_score_bins: int = 10,
    n_escs_groups: int = 3,
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
    score_bins: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return a DataFrame with one row per country and its equity index.

    Score-axis bin edges are computed globally so the score-bin meaning
    is consistent across countries; ESCS-axis edges are computed within
    each country (tertiles of that country's own ESCS distribution).
    """
    if score_bins is None:
        sub = df
        if subgroup_col is not None and subgroup_values is not None:
            sub = df[df[subgroup_col].isin(list(subgroup_values))]
        score_bins = global_score_bins(
            sub, n_score_bins, n_pvs=n_pvs, domain=domain
        )

    hists = country_histograms(
        df, score_bins, n_escs_groups,
        weight_col="W_FSTUWT", n_pvs=n_pvs, domain=domain,
        subgroup_col=subgroup_col, subgroup_values=subgroup_values,
    )
    # Count the students that actually contributed (same mask as used above)
    pvs = _pv_cols(n_pvs, domain)
    required = ["CNT", "W_FSTUWT", "ESCS"] + pvs
    if subgroup_col is not None:
        required = required + [subgroup_col]
    sub = df.dropna(subset=required)
    if subgroup_col is not None and subgroup_values is not None:
        sub = sub[sub[subgroup_col].isin(list(subgroup_values))]
    counts = sub.groupby("CNT").size()

    rows = []
    for cnt, H in hists.items():
        rows.append({
            "country": cnt,
            "equity_index": equity_index_jsd_country(H),
            "n_students": int(counts.get(cnt, 0)),
        })
    return pd.DataFrame(rows).sort_values("country").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Vectorised, all-countries-at-once equity computation
# ---------------------------------------------------------------------------
def _batch_histograms(
    df: pd.DataFrame,
    score_bins: np.ndarray,
    n_escs_groups: int,
    *,
    weight_col: str,
    n_pvs: int,
    domain: str = "MATH",
    pv_cols: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute every country's joint histogram in one vectorised pass.

    The score axis uses the supplied global ``score_bins`` edges; the
    ESCS axis uses within-country tertiles via :func:`_within_country_escs_digit`,
    so each country's three ESCS groups have equal mass within that
    country. ``pv_cols`` restricts the plausible values pooled into the
    histogram (used for the per-PV imputation-variance term); rows are
    still dropped on missingness in all ``n_pvs`` values so that the
    sample is identical for every choice of ``pv_cols``.
    """
    pvs = pv_cols if pv_cols is not None else _pv_cols(n_pvs, domain)
    required = ["CNT", weight_col, "ESCS"] + _pv_cols(n_pvs, domain)
    sub = df.dropna(subset=required)

    n_sb, n_eb = len(score_bins) - 1, n_escs_groups

    # Within-country ESCS digitisation, computed via groupby.transform so
    # that each student's group index is the within-country tertile.
    e_idx = (
        sub.groupby("CNT", group_keys=False)["ESCS"]
           .transform(lambda x: pd.Series(
               _within_country_escs_digit(x.to_numpy(), n_eb),
               index=x.index))
           .to_numpy()
           .astype(np.int64)
    )

    country_codes, country_labels = pd.factorize(sub["CNT"], sort=True)
    w = sub[weight_col].to_numpy() / len(pvs)

    H = np.zeros((len(country_labels), n_sb, n_eb))
    for pv in pvs:
        s = sub[pv].to_numpy()
        s_idx = np.clip(np.digitize(s, score_bins[1:-1]), 0, n_sb - 1)
        flat = country_codes * (n_sb * n_eb) + s_idx * n_eb + e_idx
        counts = np.bincount(flat, weights=w,
                             minlength=len(country_labels) * n_sb * n_eb)
        H += counts.reshape(len(country_labels), n_sb, n_eb)

    out: dict[str, np.ndarray] = {}
    for i, c in enumerate(country_labels):
        total = H[i].sum()
        if total > 0:
            out[c] = H[i] / total
        else:
            out[c] = H[i]
    return out


def batch_equity_table(
    df: pd.DataFrame,
    score_bins: np.ndarray,
    n_escs_groups: int,
    *,
    weight_col: str = "W_FSTUWT",
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
    pv_cols: list[str] | None = None,
) -> pd.Series:
    """Return a Series indexed by country with the equity index for each."""
    if subgroup_col is not None and subgroup_values is not None:
        df = df[df[subgroup_col].isin(list(subgroup_values))]
    hists = _batch_histograms(df, score_bins, n_escs_groups,
                              weight_col=weight_col, n_pvs=n_pvs,
                              domain=domain, pv_cols=pv_cols)
    return pd.Series({c: equity_index_jsd_country(H) for c, H in hists.items()})


def equity_table_with_brr(
    df: pd.DataFrame,
    *,
    year: int,
    n_score_bins: int = 10,
    n_escs_groups: int = 3,
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
    score_bins: np.ndarray | None = None,
    min_country_n: int = 0,
) -> pd.DataFrame:
    """All-country equity index + BRR SE, computed in one vectorised loop.

    ``min_country_n`` drops a country from the output table when it
    contributes fewer than that many students to the (subgroup-filtered)
    pool. Use this to suppress small-sample noise in subgroups such as
    immigrant or private-school students.
    """
    if score_bins is None:
        sub = df
        if subgroup_col is not None and subgroup_values is not None:
            sub = df[df[subgroup_col].isin(list(subgroup_values))]
        score_bins = global_score_bins(
            sub, n_score_bins, n_pvs=n_pvs, domain=domain
        )

    # Per-country sample-size filter (returns set of CNT codes to keep)
    keep = None
    if min_country_n > 0:
        pvs = _pv_cols(n_pvs, domain)
        sub_for_count = df.dropna(subset=["CNT", "ESCS"] + pvs)
        if subgroup_col is not None and subgroup_values is not None:
            sub_for_count = sub_for_count[
                sub_for_count[subgroup_col].isin(list(subgroup_values))
            ]
        counts = sub_for_count.groupby("CNT").size()
        keep = set(counts[counts >= min_country_n].index)

    main = batch_equity_table(
        df, score_bins, n_escs_groups,
        weight_col="W_FSTUWT", n_pvs=n_pvs, domain=domain,
        subgroup_col=subgroup_col, subgroup_values=subgroup_values,
    )
    if keep is not None:
        main = main[main.index.isin(keep)]
    rep_cols = [c for c in _replicate_cols(year) if c in df.columns]
    rep_tables = []
    for rc in rep_cols:
        rep_tables.append(
            batch_equity_table(
                df, score_bins, n_escs_groups,
                weight_col=rc, n_pvs=n_pvs, domain=domain,
                subgroup_col=subgroup_col, subgroup_values=subgroup_values,
            )
        )
    rep_mat = pd.concat(rep_tables, axis=1) if rep_tables else None
    if rep_mat is not None:
        rep_mat = rep_mat.loc[main.index]
        # Fay-corrected BRR sampling variance (k = 0.5): sum / 20.
        sampling_var = rep_mat.sub(main, axis=0).pow(2).sum(axis=1) / FAY_DENOM
    else:
        sampling_var = pd.Series(np.nan, index=main.index)

    # Between-imputation variance across plausible values (Rubin's rules),
    # from per-PV tables at the final student weight.
    all_pvs = _pv_cols(n_pvs, domain)
    pv_tables = [
        batch_equity_table(
            df, score_bins, n_escs_groups,
            weight_col="W_FSTUWT", n_pvs=n_pvs, domain=domain,
            subgroup_col=subgroup_col, subgroup_values=subgroup_values,
            pv_cols=[pv],
        )
        for pv in all_pvs
    ]
    pv_mat = pd.concat(pv_tables, axis=1).loc[main.index]
    imp_var = pv_mat.var(axis=1, ddof=1) * (1 + 1 / n_pvs)

    se = (sampling_var + imp_var).pow(0.5)

    tab = pd.DataFrame({
        "country":     main.index,
        "equity_index": main.values,
        "equity_se":   se.values,
    }).reset_index(drop=True)
    return tab


# ---------------------------------------------------------------------------
# Replicate-weight BRR uncertainty (single-country convenience wrapper)
# ---------------------------------------------------------------------------
def _replicate_cols(year: int) -> list[str]:
    prefix = "W_FSTR" if year in (2003, 2006, 2009, 2012) else "W_FSTURWT"
    return [f"{prefix}{r}" for r in range(1, 81)]


def equity_index_with_replicates(
    df: pd.DataFrame,
    country: str,
    *,
    year: int,
    n_score_bins: int = 10,
    n_escs_groups: int = 3,
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
    score_bins: np.ndarray | None = None,
) -> tuple[float, float]:
    """Equity index and BRR standard error for a single country."""
    if score_bins is None:
        score_bins = global_score_bins(
            df, n_score_bins, n_pvs=n_pvs, domain=domain
        )

    sub = df[df["CNT"] == country]

    # Point estimate
    H_main = country_histograms(
        sub, score_bins, n_escs_groups,
        weight_col="W_FSTUWT", n_pvs=n_pvs, domain=domain,
        subgroup_col=subgroup_col, subgroup_values=subgroup_values,
    ).get(country)
    if H_main is None:
        return float("nan"), float("nan")
    e_main = equity_index_jsd_country(H_main)

    # Replicate estimates
    rep_cols = _replicate_cols(year)
    reps = []
    for rc in rep_cols:
        if rc not in sub.columns:
            continue
        H_r = country_histograms(
            sub, score_bins, n_escs_groups,
            weight_col=rc, n_pvs=n_pvs, domain=domain,
            subgroup_col=subgroup_col, subgroup_values=subgroup_values,
        ).get(country)
        if H_r is None:
            continue
        reps.append(equity_index_jsd_country(H_r))

    reps = np.asarray(reps)
    reps = reps[np.isfinite(reps)]
    if len(reps) == 0:
        return e_main, float("nan")
    # Fay-corrected BRR sampling SE (no between-PV term in this
    # single-country convenience wrapper).
    se = np.sqrt(((reps - e_main) ** 2).sum() / FAY_DENOM)
    return e_main, float(se)


# ---------------------------------------------------------------------------
# Weighted summary helpers
# ---------------------------------------------------------------------------
def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights) / np.sum(weights))


def batch_mean_score(
    df: pd.DataFrame,
    *,
    year: int,
    domain: str = "MATH",
    n_pvs: int = 10,
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
) -> pd.DataFrame:
    """Weighted mean score for every country, with BRR SE, in one pass."""
    pvs = _pv_cols(n_pvs, domain)
    rep_cols = [c for c in _replicate_cols(year) if c in df.columns]
    required = ["CNT", "W_FSTUWT"] + pvs
    sub = df.dropna(subset=required)
    if subgroup_col is not None and subgroup_values is not None:
        sub = sub[sub[subgroup_col].isin(list(subgroup_values))]

    def _weighted_by_country(weight_col: str) -> pd.Series:
        w = sub[weight_col].to_numpy()
        # Mean of PVs for each student
        score = sub[pvs].to_numpy().mean(axis=1)
        out = (
            pd.DataFrame({
                "CNT": sub["CNT"].values,
                "num": score * w,
                "den": w,
            })
            .groupby("CNT")[["num", "den"]]
            .sum()
        )
        return out["num"] / out["den"]

    main = _weighted_by_country("W_FSTUWT").rename("mean_score")
    reps = [_weighted_by_country(rc) for rc in rep_cols]
    if reps:
        R = pd.concat(reps, axis=1)
        R.columns = rep_cols
        # Fay-corrected BRR sampling variance (k = 0.5): sum / 20.
        sampling_var = R.sub(main, axis=0).pow(2).sum(axis=1) / FAY_DENOM
    else:
        sampling_var = pd.Series(np.nan, index=main.index)

    # Between-imputation variance across plausible values (Rubin's
    # rules), from per-PV weighted means at the final student weight.
    w = sub["W_FSTUWT"].to_numpy()
    pv_means = []
    for p in pvs:
        num = (
            pd.DataFrame({"CNT": sub["CNT"].values,
                          "num": sub[p].to_numpy() * w, "den": w})
            .groupby("CNT")[["num", "den"]].sum()
        )
        pv_means.append(num["num"] / num["den"])
    pv_mat = pd.concat(pv_means, axis=1)
    imp_var = pv_mat.var(axis=1, ddof=1) * (1 + 1 / len(pvs))

    se = (sampling_var + imp_var.reindex(main.index)).pow(0.5)
    out = pd.DataFrame({
        "country": main.index,
        "mean_score": main.values,
        "mean_score_se": se.reindex(main.index).values,
    }).reset_index(drop=True)
    return out


def country_mean_score(
    df: pd.DataFrame,
    country: str,
    *,
    year: int,
    domain: str = "MATH",
    n_pvs: int = 10,
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
) -> tuple[float, float]:
    """Weighted mean PV score for one country, plus BRR SE."""
    mask = df["CNT"] == country
    if subgroup_col is not None and subgroup_values is not None:
        mask &= df[subgroup_col].isin(list(subgroup_values))

    sub = df.loc[mask]
    pvs = _pv_cols(n_pvs, domain)
    w_main = sub["W_FSTUWT"].to_numpy()
    main = np.mean([weighted_mean(sub[p].to_numpy(), w_main) for p in pvs])

    rep_cols = _replicate_cols(year)
    replicates = []
    for rc in rep_cols:
        if rc not in sub.columns:
            continue
        w_r = sub[rc].to_numpy()
        replicates.append(
            np.mean([weighted_mean(sub[p].to_numpy(), w_r) for p in pvs])
        )
    if not replicates:
        return float(main), float("nan")
    replicates = np.asarray(replicates)
    # Fay-corrected BRR sampling variance plus the between-PV
    # imputation variance (Rubin's rules).
    sampling_var = float(((replicates - main) ** 2).sum() / FAY_DENOM)
    pv_means = np.asarray(
        [weighted_mean(sub[p].to_numpy(), w_main) for p in pvs]
    )
    imp_var = float(np.var(pv_means, ddof=1)) * (1 + 1 / len(pvs))
    return float(main), float(np.sqrt(sampling_var + imp_var))


# ---------------------------------------------------------------------------
# Built-in subgroup definitions
# ---------------------------------------------------------------------------
# Each entry: (column, values, label)
# "all" applies no filter. It used to require GENDER in (1, 2), which
# silently dropped the 14 systems that withhold gender in the PISA 2025
# public-use file (earlier cycles lose at most 72 students per cycle).
SUBGROUPS: Mapping[str, tuple[str | None, tuple[int, ...] | None, str]] = {
    "all":        (None,          None,      "All students"),
    "female":     ("GENDER",      (1,),      "Female"),
    "male":       ("GENDER",      (2,),      "Male"),
    "native":     ("IMMIG",       (1,),      "Native"),
    "immigrant":  ("IMMIG",       (2, 3),    "Immigrant"),
    "public":     ("SCHOOL_TYPE", (1,),      "Public school"),
    "private":    ("SCHOOL_TYPE", (2,),      "Private school"),
}


def subgroup(name: str) -> tuple[str | None, tuple[int, ...] | None]:
    """Return ``(column, values)`` tuple for a predefined subgroup."""
    col, vals, _ = SUBGROUPS[name]
    return col, vals
