"""
Country-level OLS regression of student achievement on ESCS with BRR SEs.

We follow the specification used in the manuscript:

    S_{i,c}^{(p)} = alpha_c^{(p)} + beta_c^{(p)} * ESCS_i + eps_{i,c}^{(p)}

fitted via weighted least squares (weight = W_FSTUWT), separately for
each plausible value ``p`` and averaged to produce the point estimate.
Uncertainty in ``(alpha, beta)`` is obtained by refitting with each of
the 80 replicate weights and taking the Fay-corrected BRR variance
(k = 0.5, variance = sum of squared replicate deviations / 20), plus
the between-imputation variance across plausible values (Rubin's
rules).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _pv_cols(n_pvs: int, domain: str = "MATH") -> list[str]:
    return [f"PV{i}{domain}" for i in range(1, n_pvs + 1)]


def _replicate_cols(year: int) -> list[str]:
    prefix = "W_FSTR" if year in (2003, 2006, 2009, 2012) else "W_FSTURWT"
    return [f"{prefix}{r}" for r in range(1, 81)]


def _wls_alpha_beta(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted least-squares slope and intercept of ``y ~ 1 + x``."""
    W = w / w.sum()
    x_mean = np.sum(W * x)
    y_mean = np.sum(W * y)
    xv = x - x_mean
    cov = np.sum(W * xv * (y - y_mean))
    var = np.sum(W * xv * xv)
    if var <= 0:
        return float("nan"), float("nan")
    beta = cov / var
    alpha = y_mean - beta * x_mean
    return float(alpha), float(beta)


def country_regression(
    df: pd.DataFrame,
    country: str,
    *,
    year: int,
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
) -> dict[str, float]:
    """OLS coefficients and BRR standard errors for one country."""
    pvs = _pv_cols(n_pvs, domain)
    mask = df["CNT"] == country
    if subgroup_col is not None and subgroup_values is not None:
        mask &= df[subgroup_col].isin(list(subgroup_values))
    sub = df.loc[mask].dropna(subset=["ESCS", "W_FSTUWT"] + pvs)
    if sub.empty:
        return {"alpha": float("nan"), "beta": float("nan"),
                "alpha_se": float("nan"), "beta_se": float("nan"),
                "n": 0}

    x = sub["ESCS"].to_numpy()
    w_main = sub["W_FSTUWT"].to_numpy()

    # Point estimate: average across PVs
    alphas, betas = [], []
    for pv in pvs:
        y = sub[pv].to_numpy()
        a, b = _wls_alpha_beta(x, y, w_main)
        alphas.append(a)
        betas.append(b)
    alpha = float(np.mean(alphas))
    beta = float(np.mean(betas))

    # Replicate weights for BRR variance
    rep_cols = [c for c in _replicate_cols(year) if c in sub.columns]
    a_reps, b_reps = [], []
    for rc in rep_cols:
        w_r = sub[rc].to_numpy()
        ra, rb = [], []
        for pv in pvs:
            y = sub[pv].to_numpy()
            a, b = _wls_alpha_beta(x, y, w_r)
            ra.append(a); rb.append(b)
        a_reps.append(np.mean(ra))
        b_reps.append(np.mean(rb))
    if a_reps:
        a_reps = np.asarray(a_reps); b_reps = np.asarray(b_reps)
        # Fay-corrected BRR sampling variance (PISA replicate weights
        # use Fay's k = 0.5, so the variance is the sum of squared
        # replicate deviations / 20) plus the between-imputation
        # variance across plausible values (Rubin's rules).
        M = len(pvs)
        a_samp = ((a_reps - alpha) ** 2).sum() / 20.0
        b_samp = ((b_reps - beta) ** 2).sum() / 20.0
        a_imp = np.var(np.asarray(alphas), ddof=1) * (1 + 1 / M)
        b_imp = np.var(np.asarray(betas), ddof=1) * (1 + 1 / M)
        alpha_se = float(np.sqrt(a_samp + a_imp))
        beta_se  = float(np.sqrt(b_samp + b_imp))
    else:
        alpha_se = beta_se = float("nan")

    return {"alpha": alpha, "beta": beta,
            "alpha_se": alpha_se, "beta_se": beta_se,
            "n": int(len(sub))}


def regression_table(
    df: pd.DataFrame,
    *,
    year: int,
    n_pvs: int = 10,
    domain: str = "MATH",
    subgroup_col: str | None = None,
    subgroup_values: Iterable | None = None,
) -> pd.DataFrame:
    """One row per country with (alpha, beta) and their BRR SEs."""
    countries = sorted(df["CNT"].dropna().unique())
    rows = []
    for c in countries:
        res = country_regression(
            df, c, year=year, n_pvs=n_pvs, domain=domain,
            subgroup_col=subgroup_col, subgroup_values=subgroup_values,
        )
        if res.get("n", 0) == 0:
            continue  # no students with ESCS in this system and cycle
        res["country"] = c
        rows.append(res)
    return pd.DataFrame(rows).reindex(
        columns=["country", "alpha", "beta", "alpha_se", "beta_se", "n"]
    )
