# %% [markdown]
# # 02 — Baseline country-level OLS of achievement on SES
#
# For every country $c$ we fit a weighted OLS
#
# $$ S_i = \alpha_c + \beta_c\,\text{SES}_i + \varepsilon_i $$
#
# separately for each plausible value and then average across PVs to
# obtain the country-level coefficients $(\alpha_c,\beta_c)$. The 80
# PISA replicate weights yield BRR standard errors for each coefficient
# as well as a joint confidence ellipse in the $(\alpha,\beta)$ plane
# (the covariance is implicit in the replicate variation).
#
# The regression is a baseline that the more expressive equity-index
# analysis later replaces for distributional questions.

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from regression import regression_table
from plot_style import (
    apply_style, MAPEQ_COLORS, add_ci_ellipse,
    HIGHLIGHT_COUNTRIES_DEFAULT, figsize, repel_labels, panel_labels,
)
apply_style()

DATA_DIR = "../data"
FIG_DIR  = "../figs/paper"
os.makedirs(FIG_DIR, exist_ok=True)

YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]

# %% [markdown]
# ## 2.1  Per-country regression tables

# %%
def regression_for_year(year: int, force: bool = False) -> pd.DataFrame:
    path = f"{DATA_DIR}/regression_{year}.csv"
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
    n_pvs = 5 if year < 2015 else 10
    tab = regression_table(df, year=year, n_pvs=n_pvs)
    tab["year"] = year
    tab.to_csv(path, index=False)
    return tab


regs = {y: regression_for_year(y) for y in YEARS}
regs[2022].sort_values("beta", ascending=False).head(10)

# %% [markdown]
# ## 2.2  $(\alpha,\beta)$ scatter with confidence ellipses
#
# Intercept vs slope for every country. An isolated point at high
# $\alpha$ and low $\beta$ is a highly equitable, high-performing system.

# %%
HIGHLIGHT = set(HIGHLIGHT_COUNTRIES_DEFAULT)


def plot_ab(tab: pd.DataFrame, ax=None, highlight=HIGHLIGHT,
            ellipse_color="gray", ellipse_alpha=0.25, point_color=None,
            draw_labels=True):
    """Scatter of $(\\alpha_c,\\beta_c)$ with 95\\% filled confidence
    ellipses. Country labels are only drawn for the highlight set, to
    avoid clutter."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    if point_color is None:
        point_color = "C0"  # matplotlib standard blue (distinct from the
        #                     black country labels and the panel-b curves)
    for _, r in tab.iterrows():
        add_ci_ellipse(
            ax, r["alpha"], r["beta"],
            xerr=1.96 * r["alpha_se"],
            yerr=1.96 * r["beta_se"],
            color=ellipse_color, alpha=ellipse_alpha,
        )
    ax.scatter(tab["alpha"], tab["beta"], s=18, alpha=0.9,
               color=point_color, zorder=3, edgecolors="white",
               linewidths=0.5)
    if draw_labels:
        for _, r in tab.iterrows():
            if r["country"] in highlight:
                ax.text(r["alpha"], r["beta"], "  " + r["country"],
                        fontsize=8, ha="left", va="bottom", zorder=4,
                        color="black")
    ax.set_xlabel(r"Intercept $\alpha_c$")
    ax.set_ylabel(r"Slope $\beta_c$")
    ax.grid(alpha=0.9)
    return ax


# The (alpha, beta) scatter is drawn as panel (a) of the combined
# Figure 1 below (cell 2.4), side by side with the conditionals.

# %% [markdown]
# ## 2.3  Evolution of $\beta_c$ over time for selected countries

# %%
long = pd.concat(regs.values(), ignore_index=True)

focus = ["FIN", "USA", "DEU", "JPN", "BRA", "SGP", "FRA", "SWE"]
fig, ax = plt.subplots(figsize=(5, 4))
for i, c in enumerate(focus):
    t = long[long["country"] == c].sort_values("year")
    ax.errorbar(t["year"], t["beta"], yerr=1.96 * t["beta_se"],
                label=c, marker="o", capsize=3,
                color=MAPEQ_COLORS[i % len(MAPEQ_COLORS)])
ax.set_xlabel("Year"); ax.set_ylabel(r"Slope $\beta_c$")
ax.legend(ncol=2, fontsize=9)
ax.grid(alpha=0.9)
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()

# %% [markdown]
# ## 2.4  Figure 1: regression coordinates and conditional distributions
#
# A single side-by-side figure. \textbf{(a)} the $(\alpha_c,\beta_c)$
# scatter (grey points). \textbf{(b)} three stacked panels, one per
# within-country SES tertile (high / middle / low), overlaying the
# conditional mathematics-score density for the two slope-sharing pairs
# Brazil/Hong Kong and Israel/Singapore. Each pair shares a regression
# slope yet has very different conditional distributions. Curves are
# weighted Gaussian KDEs pooled over the ten plausible values.

# %%
from scipy.stats import gaussian_kde
import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
from equity import _within_country_escs_digit

PANELB = ["BRA", "HKG", "ISR", "SGP"]
# Distinct, saturated colours from the paper palette; slope-sharing
# pairs (BRA/HKG and ISR/SGP) are adjacent in the legend.
COUNTRY_COLORS = {
    "BRA": MAPEQ_COLORS[1],    # orange
    "HKG": MAPEQ_COLORS[12],   # teal
    "ISR": MAPEQ_COLORS[28],   # rust
    "SGP": MAPEQ_COLORS[26],   # purple
}
PVS = [f"PV{i}MATH" for i in range(1, 11)]

dfb = pd.read_csv(f"{DATA_DIR}/df2022.csv",
                  usecols=["CNT", "ESCS", "W_FSTUWT"] + PVS,
                  low_memory=False).dropna(subset=["ESCS", "W_FSTUWT"] + PVS)

lo, hi = np.percentile(dfb[PVS].to_numpy().ravel(), [1, 99])
grid = np.linspace(lo, hi, 400)


def cond_densities(g):
    """Return a dict tertile->density(grid), tertile in {0:low,1:mid,
    2:high}: a weighted Gaussian KDE of score within each within-country
    SES tertile, pooled over the ten plausible values."""
    dig = _within_country_escs_digit(g["ESCS"].to_numpy(), 3)
    w = g["W_FSTUWT"].to_numpy()
    x_all = g[PVS].to_numpy()
    out = {}
    for t in range(3):
        m = dig == t
        x = x_all[m].ravel()
        wt = np.tile(w[m], len(PVS))
        out[t] = gaussian_kde(x, weights=wt)(grid)
    return out


cond = {c: cond_densities(dfb[dfb.CNT == c]) for c in PANELB}
ymax = max(cond[c][t].max() for c in PANELB for t in range(3))

fig = plt.figure(figsize=figsize(1.0, 1.85))
gs = fig.add_gridspec(3, 2, width_ratios=[1.18, 1.0], wspace=0.55, hspace=0.14)

# Panel (a): (alpha, beta) scatter, blue points, CAN label dropped
# (it sits on top of DEU), tight axes.
ax_s = fig.add_subplot(gs[:, 0])
plot_ab(regs[2022], ax=ax_s, draw_labels=False)
# Axis ranges chosen to just contain the 95% ellipses, computed from
# the data so they survive changes to the SE pipeline.
_blo = (regs[2022]["beta"] - 1.96 * regs[2022]["beta_se"]).min()
_bhi = (regs[2022]["beta"] + 1.96 * regs[2022]["beta_se"]).max()
_pad = 0.02 * (_bhi - _blo)
ax_s.set_xlim(350, 565)
ax_s.set_ylim(_blo - _pad, _bhi + _pad)
# Overlap-avoiding country labels, placed after the limits are final.
# The set is pruned to the systems the text discusses; near-duplicate
# neighbours (SAU, HUN, NOR, AUS, EST, CAN, MAC, TAP) are dropped.
LABELS_1A = ["KHM", "UZB", "KAZ", "ALB", "MEX", "BRA", "URY", "TUR",
             "VNM", "ISR", "SVK", "CZE", "BEL", "FRA", "DEU", "SWE",
             "FIN", "GBR", "USA", "JPN", "KOR", "SGP", "HKG"]
_lab = regs[2022][regs[2022].country.isin(LABELS_1A)]
repel_labels(ax_s, _lab["alpha"].values, _lab["beta"].values,
             _lab["country"].tolist(), fontsize=7.5,
             all_x=regs[2022]["alpha"].values,
             all_y=regs[2022]["beta"].values)

# Panel (b): three stacked conditional-density panels.
TIERS = [(2, "High SES"), (1, "Middle SES"), (0, "Low SES")]
ax_c = [fig.add_subplot(gs[i, 1]) for i in range(3)]
for ax, (t, label) in zip(ax_c, TIERS):
    for c in PANELB:
        ax.plot(grid, cond[c][t], color=COUNTRY_COLORS[c], lw=1.6,
                alpha=0.95, label=c)
    ax.text(0.03, 0.88, label, transform=ax.transAxes,
            va="top", ha="left", fontweight="bold")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, ymax * 1.05)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylabel(r"$P(\mathrm{score}\mid\mathrm{SES})$")
for ax in ax_c[:-1]:
    ax.tick_params(labelbottom=False)
ax_c[-1].set_xlabel("Mathematics score")
ax_c[-1].legend(frameon=False, ncol=1, loc="upper right")
panel_labels(fig, [ax_s, ax_c[0]])

fig.savefig(f"{FIG_DIR}/fig1_regression_conditionals.pdf",
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2.3  How far does $E_c$ agree with the slope-based summaries?
#
# Spearman rank correlation between $E_c$ and the regression slope
# $\beta_c$ in every cycle, and in 2022 also with the share of score
# variance explained by SES ($R^2$, the squared weighted within-country
# correlation, computed per plausible value and averaged). Higher $E_c$
# means more equity; a steeper slope or a larger $R^2$ means less, so
# the expected sign is negative. We also report how far each system
# moves when ranked by $E_c$ instead of by $\beta_c$ (2022).

# %%
from scipy.stats import spearmanr

rows = []
for y in YEARS:
    e = pd.read_csv(f"{DATA_DIR}/equity_all_{y}.csv").set_index("country")["equity_index"]
    b = regs[y].set_index("country")["beta"]
    idx = e.index.intersection(b.index)
    rows.append({"year": y, "n": len(idx),
                 "rho_E_beta": spearmanr(e[idx], b[idx]).statistic})
print(pd.DataFrame(rows).round(3).to_string(index=False))


def r2_table(year: int) -> pd.Series:
    n_pv = 5 if year < 2015 else 10
    pv = [f"PV{i}MATH" for i in range(1, n_pv + 1)]
    d = pd.read_csv(f"{DATA_DIR}/df{year}.csv",
                    usecols=["CNT", "ESCS", "W_FSTUWT"] + pv).dropna()
    out = {}
    for c, g in d.groupby("CNT"):
        w, x = g["W_FSTUWT"].to_numpy(), g["ESCS"].to_numpy()
        r2 = []
        for p in pv:
            s = g[p].to_numpy()
            mx, ms = np.average(x, weights=w), np.average(s, weights=w)
            cov = np.average((x - mx) * (s - ms), weights=w)
            r2.append(cov ** 2 / (np.average((x - mx) ** 2, weights=w)
                                  * np.average((s - ms) ** 2, weights=w)))
        out[c] = np.mean(r2)
    return pd.Series(out)


e22 = pd.read_csv(f"{DATA_DIR}/equity_all_2022.csv").set_index("country")["equity_index"]
b22 = regs[2022].set_index("country")["beta"]
r2_22 = r2_table(2022)
idx = e22.index.intersection(b22.index).intersection(r2_22.index)
print(f"2022: rho(E_c, beta) = {spearmanr(e22[idx], b22[idx]).statistic:.2f}, "
      f"rho(E_c, R2) = {spearmanr(e22[idx], r2_22[idx]).statistic:.2f}, "
      f"rho(beta, R2) = {spearmanr(b22[idx], r2_22[idx]).statistic:.2f} (n={len(idx)})")
rank_E = e22[idx].rank()                  # 1 = least equitable (lowest E_c)
rank_b = b22[idx].rank(ascending=False)   # 1 = steepest slope (least equitable)
shift = (rank_E - rank_b).abs()
print(f"rank shift E_c vs beta: median {shift.median():.0f} places; "
      f">= 20 places for {(shift >= 20).sum()} of {len(idx)} systems "
      f"({(shift >= 20).mean():.0%}); largest: "
      f"{shift.sort_values(ascending=False).head(6).round(0).to_dict()}")

# Subgroup gaps in R2 (2022): does the variance share show the same
# asymmetries as E_c? Lower R2 = less stratified. Same floors as E_c.
pv22 = [f"PV{i}MATH" for i in range(1, 11)]
d22 = pd.read_csv(f"{DATA_DIR}/df2022.csv",
                  usecols=["CNT", "ESCS", "W_FSTUWT", "GENDER", "IMMIG",
                           "SCHOOL_TYPE"] + pv22).dropna(
    subset=["ESCS", "W_FSTUWT"] + pv22)


def _r2(g):
    w, x = g["W_FSTUWT"].to_numpy(), g["ESCS"].to_numpy()
    vals = []
    for p in pv22:
        s = g[p].to_numpy()
        mx, ms = np.average(x, weights=w), np.average(s, weights=w)
        cov = np.average((x - mx) * (s - ms), weights=w)
        vals.append(cov ** 2 / (np.average((x - mx) ** 2, weights=w)
                                * np.average((s - ms) ** 2, weights=w)))
    return np.mean(vals)


from scipy.stats import wilcoxon
for name, col, g1, g2, floor in [("male vs female", "GENDER", (1,), (2,), (0, 0)),
                                 ("immigrant vs native", "IMMIG", (1,), (2, 3), (0, 200)),
                                 ("private vs public", "SCHOOL_TYPE", (1,), (2,), (100, 100))]:
    gaps = {}
    for c, g in d22.groupby("CNT"):
        a, b = g[g[col].isin(g1)], g[g[col].isin(g2)]
        if len(a) < max(30, floor[0]) or len(b) < max(30, floor[1]):
            continue
        gaps[c] = _r2(b) - _r2(a)
    x = pd.Series(gaps)
    print(f"R2 gap {name}: n={len(x)}, second group less stratified (lower R2) "
          f"in {(x < 0).mean():.0%}, median {x.median():+.4f}, "
          f"Wilcoxon p={wilcoxon(x).pvalue:.1e}")
