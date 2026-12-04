# %% [markdown]
# # 04 — Robustness of the discretisation
#
# The equity index $E_c$ requires two choices:
# * the number of **score bins** $K$ (how finely $P_c(\mathrm{score}\,|\,g)$
#   is resolved), and
# * the number of **ESCS groups** $G$ (the "low / mid / high"
#   partition of socioeconomic background).
#
# The main text uses $K=10$ and $G=3$.  In this notebook we show that
# the conclusions are insensitive to both choices: the country ranking
# on $E_c$ is preserved as $K$ and $G$ vary, and the absolute value of
# $E_c$ only rescales uniformly across countries.
#
# Two diagnostics are produced for each year:
# 1. **Rank stability** — Spearman rank correlation between $E_c$ at
#    a given $(K,G)$ and at the reference $(K=10,G=3)$, as $K$ and $G$
#    are swept over a wide range.
# 2. **Amplitude stability** — per-country $E_c$ curves as a function
#    of $G$, to show that the ordering is preserved and the main signal
#    is captured already at $G=3$.

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from equity import equity_index_table
from plot_style import apply_style, MAPEQ_COLORS, figsize, panel_labels
apply_style()

DATA_DIR = "../data"
FIG_DIR  = "../figs/paper"
os.makedirs(FIG_DIR, exist_ok=True)

YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]

# %% [markdown]
# ## 4.1  Reference and swept configurations

# %%
# Reference: 10 score bins × 3 ESCS groups, matching the main analysis
K_REF = 10
G_REF = 3

G_VALUES = [2, 3, 4, 5, 7, 10, 15, 20]
K_VALUES = [5, 7, 10, 15, 20, 30]

# %% [markdown]
# ## 4.2  Sweep over $G$ (ESCS groups)

# %%
def sweep_G(df: pd.DataFrame, n_pvs: int, K: int = K_REF,
            G_values=G_VALUES) -> pd.DataFrame:
    """Return a tidy (country, G, equity) DataFrame."""
    out = []
    for G in G_values:
        tab = equity_index_table(
            df, n_score_bins=K, n_escs_groups=G, n_pvs=n_pvs,
        )
        tab["G"] = G
        out.append(tab[["country", "G", "equity_index"]])
    return pd.concat(out, ignore_index=True)


def sweep_K(df: pd.DataFrame, n_pvs: int, G: int = G_REF,
            K_values=K_VALUES) -> pd.DataFrame:
    out = []
    for K in K_values:
        tab = equity_index_table(
            df, n_score_bins=K, n_escs_groups=G, n_pvs=n_pvs,
        )
        tab["K"] = K
        out.append(tab[["country", "K", "equity_index"]])
    return pd.concat(out, ignore_index=True)


# %%
def cached_sweep(kind: str, year: int, force: bool = False) -> pd.DataFrame:
    path = f"{DATA_DIR}/sweep_{kind}_{year}.csv"
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
    n_pvs = 5 if year < 2015 else 10
    if kind == "G":
        res = sweep_G(df, n_pvs=n_pvs)
    elif kind == "K":
        res = sweep_K(df, n_pvs=n_pvs)
    else:
        raise ValueError(kind)
    res.to_csv(path, index=False)
    return res


# %%
G_sweeps = {y: cached_sweep("G", y) for y in YEARS}
K_sweeps = {y: cached_sweep("K", y) for y in YEARS}

# %% [markdown]
# ## 4.3  Rank-stability heatmap
#
# For every year we compute Spearman $\rho$ between the per-country
# $E_c$ at the reference configuration $(K_{ref},G_{ref})$ and at each
# swept configuration.  Values near 1 mean that the cross-country
# ordering is unchanged.

# %%
def rank_stability(sweep_df: pd.DataFrame, key: str, ref_value: int) -> pd.Series:
    ref = sweep_df[sweep_df[key] == ref_value].set_index("country")["equity_index"]
    out = {}
    for v, grp in sweep_df.groupby(key):
        cur = grp.set_index("country")["equity_index"]
        joined = pd.concat([ref, cur], axis=1).dropna()
        joined.columns = ["ref", "cur"]
        out[v] = joined["ref"].corr(joined["cur"], method="spearman")
    return pd.Series(out)


g_corr = pd.DataFrame({y: rank_stability(G_sweeps[y], "G", G_REF) for y in YEARS})
k_corr = pd.DataFrame({y: rank_stability(K_sweeps[y], "K", K_REF) for y in YEARS})

# %%
fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 3.0))

im0 = axes[0].imshow(g_corr.values, aspect="auto", vmin=0.85, vmax=1.0,
                     cmap="viridis")
axes[0].set_yticks(range(len(g_corr.index))); axes[0].set_yticklabels(g_corr.index)
axes[0].set_xticks(range(len(g_corr.columns))); axes[0].set_xticklabels(g_corr.columns)
axes[0].set_xlabel("Year"); axes[0].set_ylabel("G (SES groups)")
axes[0].set_title(r"Spearman $\rho$ vs. $G=3$")
plt.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(k_corr.values, aspect="auto", vmin=0.85, vmax=1.0,
                     cmap="viridis")
axes[1].set_yticks(range(len(k_corr.index))); axes[1].set_yticklabels(k_corr.index)
axes[1].set_xticks(range(len(k_corr.columns))); axes[1].set_xticklabels(k_corr.columns)
axes[1].set_xlabel("Year"); axes[1].set_ylabel("K (score bins)")
axes[1].set_title(r"Spearman $\rho$ vs. $K=10$")
plt.colorbar(im1, ax=axes[1])

plt.tight_layout()
panel_labels(fig, axes)
plt.savefig(f"{FIG_DIR}/robustness_rank_stability.pdf")
plt.show()

# %% [markdown]
# ## 4.4  Amplitude stability: $E_c$ as a function of $G$
#
# Overlay the country-level $E_c$ curve for each country; $E_c$ falls
# as $G$ grows, because the finer ESCS partition captures more stratification,
# but the relative ordering is preserved.  The $G=3$ choice in the main
# analysis lies on the plateau of diminishing returns and keeps the
# within-group sample size large enough for stable estimates.

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
for ax, y in zip(axes.ravel(), YEARS):
    sw = G_sweeps[y]
    for c, grp in sw.groupby("country"):
        grp = grp.sort_values("G")
        ax.plot(grp["G"], grp["equity_index"], color="grey", alpha=0.3, lw=1)
    ax.axvline(G_REF, color="red", ls="--", alpha=0.6)
    ax.set_title(str(y))
axes[-1, 0].set_xlabel(r"$G$ (number of SES groups)")
axes[0, 0].set_ylabel(r"Equity index $E_c$")
for a in axes.ravel()[len(YEARS):]:
    a.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/robustness_EC_vs_G.pdf")
plt.show()

# %% [markdown]
# ## 4.5  Amplitude stability: $E_c$ as a function of $K$

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
for ax, y in zip(axes.ravel(), YEARS):
    sw = K_sweeps[y]
    for c, grp in sw.groupby("country"):
        grp = grp.sort_values("K")
        ax.plot(grp["K"], grp["equity_index"], color="grey", alpha=0.3, lw=1)
    ax.axvline(K_REF, color="red", ls="--", alpha=0.6)
    ax.set_title(str(y))
axes[-1, 0].set_xlabel(r"$K$ (number of score bins)")
axes[0, 0].set_ylabel(r"Equity index $E_c$")
for a in axes.ravel()[len(YEARS):]:
    a.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/robustness_EC_vs_K.pdf")
plt.show()

# %% [markdown]
# ## 4.6  Continuous alternative: KDE-based $E_c$
#
# To ensure the score discretisation itself is not a methodological
# artefact, we replicate the equity index using a *kernel density
# estimate* of the conditional distributions — i.e. no binning of the
# score axis at all.  For each ESCS group and country we fit a Gaussian
# KDE to the stacked plausible values (weighted by `W_FSTUWT`),
# evaluate the densities on a common grid of 400 score points, and
# compute the JSD between the resulting continuous distributions and
# the country-average continuous distribution.  We then verify that
# the KDE-based $E_c$ ranks countries identically to the binned one.

# %%
from scipy.stats import gaussian_kde
from equity import jsd

def kde_equity(df: pd.DataFrame, country: str, *, n_pvs: int,
               n_groups: int = 3, n_grid: int = 400) -> float:
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs + 1)]
    sub = df[df["CNT"] == country].dropna(
        subset=["ESCS", "W_FSTUWT"] + pvs
    )
    if len(sub) < n_groups * 30:
        return float("nan")
    # ESCS grouping via within-country quantiles
    qs = np.quantile(sub["ESCS"], np.linspace(0, 1, n_groups + 1))
    sub = sub.assign(group=np.clip(
        np.digitize(sub["ESCS"], qs[1:-1]), 0, n_groups - 1
    ))
    # Stacked PVs
    stacked = pd.DataFrame({
        "score": sub[pvs].values.ravel(),
        "group": np.repeat(sub["group"].values, n_pvs),
        "w":     np.repeat(sub["W_FSTUWT"].values, n_pvs),
    }).dropna()
    s_min, s_max = np.quantile(stacked["score"], [0.001, 0.999])
    grid = np.linspace(s_min, s_max, n_grid)

    # Country marginal: KDE on the full stacked sample (no conditioning).
    if stacked["w"].sum() <= 0:
        return float("nan")
    kde_marg = gaussian_kde(stacked["score"], weights=stacked["w"])
    ref = kde_marg(grid); ref = ref / ref.sum()

    densities = []
    for g, piece in stacked.groupby("group"):
        if piece["w"].sum() <= 0:
            return float("nan")
        kde = gaussian_kde(piece["score"], weights=piece["w"])
        p = kde(grid); p = p / p.sum()
        densities.append(p)
    return float(1.0 - np.mean([jsd(p, ref) for p in densities]))


def kde_equity_table(year: int, n_groups: int = 3) -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
    n_pvs = 5 if year < 2015 else 10
    rows = []
    for c in sorted(df["CNT"].unique()):
        rows.append({"country": c,
                     "equity_kde": kde_equity(df, c, n_pvs=n_pvs, n_groups=n_groups)})
    return pd.DataFrame(rows)


# %%
path = f"{DATA_DIR}/equity_kde_2022.csv"
if os.path.exists(path):
    kde_tab = pd.read_csv(path)
else:
    kde_tab = kde_equity_table(2022)
    kde_tab.to_csv(path, index=False)

ref = pd.read_csv(f"{DATA_DIR}/equity_all_2022.csv")[["country", "equity_index"]]
cmp = kde_tab.merge(ref, on="country").dropna()
rho = cmp["equity_index"].corr(cmp["equity_kde"], method="spearman")

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(cmp["equity_index"], cmp["equity_kde"], s=25, alpha=0.85)
for _, r in cmp.iterrows():
    ax.text(r["equity_index"], r["equity_kde"], r["country"],
            fontsize=8, alpha=0.7)
ax.set_xlabel("Binned equity index ($K=10,\\,G=3$)")
ax.set_ylabel("KDE-based equity index ($G=3$)")
ax.set_title(fr"PISA 2022 — Spearman $\rho$ = {rho:.3f}")
ax.grid(alpha=0.9)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/robustness_binned_vs_kde.pdf")
plt.show()
