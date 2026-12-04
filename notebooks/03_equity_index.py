# %% [markdown]
# # 03 — Equity index with BRR uncertainty
#
# For every country $c$ we compute the mean Jensen–Shannon divergence
# between the conditional score distributions $P_c(\mathrm{score}|g)$
# across the three ESCS groups $g\in\{\text{low,mid,high}\}$ and their
# within-country reference,
#
# $$E_c = \tfrac{1}{G}\sum_{g=1}^{G}\;\mathrm{JSD}\!\Big(P_c(\cdot|g),\;\bar P_c(\cdot)\Big).$$
#
# We average over the $P$ plausible values for performance, use the
# final student weight `W_FSTUWT` for point estimates, and use the 80
# replicate weights for BRR uncertainty.
#
# Each PISA cycle is analysed independently.  We additionally stratify
# by three subgroup axes that were not present in previous analyses:
# **gender** (female vs male), **immigrant status** (native vs
# immigrant), **school type** (public vs private).

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from equity import (
    equity_table_with_brr,
    batch_mean_score,
    global_score_bins,
    subgroup,
    SUBGROUPS,
)
from plot_style import (
    apply_style, MAPEQ_COLORS, CLUSTER_COLORS, add_ci_ellipse,
    HIGHLIGHT_COUNTRIES_DEFAULT, figsize, repel_labels, panel_labels,
)
apply_style()

DATA_DIR = "../data"
FIG_DIR  = "../figs/paper"
os.makedirs(FIG_DIR, exist_ok=True)

N_SCORE_BINS  = 10  # global score discretisation
N_ESCS_GROUPS = 3   # within-country low / mid / high ESCS tertiles
HIGHLIGHT = set(HIGHLIGHT_COUNTRIES_DEFAULT)

# %% [markdown]
# ## 3.1  Equity index for all countries, by year
#
# A single table per cycle with the point estimate, the BRR-SE, and the
# mean performance of each country.  We save them to
# `data/equity_{year}.csv` so downstream plots don't have to recompute.

# %%
YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]

def run_year(year: int, subgroup_name: str = "all") -> pd.DataFrame:
    df = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
    n_pvs = 5 if year < 2015 else 10

    col, vals = subgroup(subgroup_name)

    # Shared score bins: the cycle's all-student global quantiles, so
    # paired subgroup gaps compare like with like (as in run_all.py).
    # ESCS bins are within-country tertiles (inside equity_table_with_brr).
    score_bins = global_score_bins(df, N_SCORE_BINS, n_pvs=n_pvs)

    # Batched equity index + BRR SE for every country in one pass.
    tab = equity_table_with_brr(
        df, year=year,
        n_score_bins=N_SCORE_BINS, n_escs_groups=N_ESCS_GROUPS, n_pvs=n_pvs,
        subgroup_col=col, subgroup_values=vals,
        score_bins=score_bins,
        # Same per-country sample-size floors as run_all.py
        min_country_n={"immigrant": 200, "public": 100,
                       "private": 100}.get(subgroup_name, 0),
    )

    # Batched mean PV score + BRR SE
    ms = batch_mean_score(
        df, year=year, n_pvs=n_pvs,
        subgroup_col=col, subgroup_values=vals,
    )
    tab = tab.merge(ms, on="country", how="left")
    tab["year"] = year
    tab["subgroup"] = subgroup_name
    return tab


# %%
# Compute the main "all students" table for every year (takes a few
# minutes per cycle due to the 80 replicate refits).  Results are
# cached to disk so subsequent runs can just load them.

def load_or_compute(year: int, subgroup_name: str, force: bool = False) -> pd.DataFrame:
    path = f"{DATA_DIR}/equity_{subgroup_name}_{year}.csv"
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    tab = run_year(year, subgroup_name=subgroup_name)
    tab.to_csv(path, index=False)
    return tab


# %%
equity_all = {y: load_or_compute(y, "all") for y in YEARS}
equity_all[2022].sort_values("equity_index").head(10)

# %% [markdown]
# ## 3.2  Score–equity map with k-means clustering
#
# We visualise each country as a point in $(\text{mean score},\;
# 1 - E_c)$ space, attach a 95\% BRR confidence ellipse, and colour
# the points by a $k$-means clustering ($k=4$) on the standardised
# 2-D feature so that the four regimes described qualitatively in the
# text receive a quantitative grouping. The number of clusters is
# motivated by elbow and silhouette diagnostics.

# %%
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Clusters are numbered by quadrant of the (mean score, E_c) plane:
# 0 = upper-right (high performance, high equity),
# 1 = upper-left  (low performance,  high equity),
# 2 = lower-left  (low performance,  low equity),
# 3 = lower-right (high performance, low equity).
# Display labels add 1, so the paper's clusters run 1-4 in this order.
# The palette is reordered to match, with common colour names: cluster 1
# blue, cluster 2 purple, cluster 3 green, cluster 4 orange.
CLUSTER_PALETTE = [CLUSTER_COLORS[0],   # UR  -> blue  (teal)
                   CLUSTER_COLORS[3],   # UL  -> purple (slate)
                   CLUSTER_COLORS[2],   # LL  -> green
                   CLUSTER_COLORS[1]]   # LR  -> orange
_QUAD_ID = {"UR": 0, "UL": 1, "LL": 2, "LR": 3}


def _quadrant_relabel(feat: pd.DataFrame, raw_labels) -> dict:
    """Map raw k-means labels to quadrant ids 0-3 (UR, UL, LL, LR),
    using each cluster centroid's position relative to the median score
    and median equity across the systems."""
    tmp = feat.assign(_c=np.asarray(raw_labels))
    cent = tmp.groupby("_c")[["mean_score", "equity_index"]].mean()
    ms_med = feat["mean_score"].median()
    eq_med = feat["equity_index"].median()
    out = {}
    for old, r in cent.iterrows():
        q = ("U" if r.equity_index > eq_med else "L") \
            + ("R" if r.mean_score > ms_med else "L")
        out[old] = _QUAD_ID[q]
    return out


def cluster_2d(tab: pd.DataFrame, k: int = 4, seed: int = 0):
    feat = tab.set_index("country")[["mean_score", "equity_index"]].dropna()
    X = StandardScaler().fit_transform(feat.values)
    km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(X)
    labels = pd.Series(km.labels_, index=feat.index, name="cluster")
    labels = labels.map(_quadrant_relabel(feat, km.labels_))
    return labels


def k_diagnostics(tab: pd.DataFrame, ks=range(2, 9), seed: int = 0):
    feat = tab[["mean_score", "equity_index"]].dropna()
    X = StandardScaler().fit_transform(feat.values)
    inertias, silhouettes = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, km.labels_))
    return list(ks), inertias, silhouettes


# Elbow + silhouette diagnostics for the choice of k (paper figure,
# referenced from the Methods section).
ks, inertias, silhouettes = k_diagnostics(equity_all[2022])
print("k  inertia  silhouette")
for k, i, s in zip(ks, inertias, silhouettes):
    print(f"{k}  {i:8.2f}  {s:.3f}")
fig, axes = plt.subplots(1, 2, figsize=figsize(0.75, 2.3))
axes[0].plot(ks, inertias, "o-", color=MAPEQ_COLORS[12])
axes[0].set_xlabel("k")
axes[0].set_ylabel("Within-cluster sum of squares")
axes[0].grid(alpha=0.9)
axes[1].plot(ks, silhouettes, "o-", color=MAPEQ_COLORS[12])
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette score")
axes[1].grid(alpha=0.9)
for ax in axes:
    ax.axvline(4, color=MAPEQ_COLORS[2], ls="--", alpha=0.6)
plt.tight_layout()
panel_labels(fig, axes)
fig.savefig(f"{FIG_DIR}/kmeans_diagnostics.pdf", bbox_inches="tight")
plt.show()


def plot_score_equity(tab: pd.DataFrame, ax=None,
                      labels: pd.Series | None = None,
                      highlight=HIGHLIGHT, draw_labels=True):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    ax.grid(alpha=0.9)
    if labels is None:
        colours = [MAPEQ_COLORS[12]] * len(tab)
    else:
        colours = [CLUSTER_PALETTE[int(labels.get(c, 0))] for c in tab["country"]]
    # Filled translucent BRR ellipses
    for i, r in tab.iterrows():
        if not np.isfinite(r["equity_index"]) or not np.isfinite(r["mean_score"]):
            continue
        col = colours[i] if isinstance(colours, list) else colours
        add_ci_ellipse(
            ax, r["mean_score"], r["equity_index"],
            xerr=1.96 * (r["mean_score_se"] or 0),
            yerr=1.96 * (r["equity_se"] or 0),
            color=col, alpha=0.22,
        )
    ax.scatter(tab["mean_score"], tab["equity_index"],
               s=22, alpha=0.95, zorder=3, c=colours,
               edgecolors="white", linewidths=0.5)
    if draw_labels:
        for i, r in tab.iterrows():
            if not np.isfinite(r["equity_index"]) or not np.isfinite(r["mean_score"]):
                continue
            if r["country"] not in highlight:
                continue
            ax.text(r["mean_score"], r["equity_index"], "  " + r["country"],
                    fontsize=8, ha="left", va="bottom", zorder=4,
                    color="black")
    ax.set_xlabel("Score")
    ax.set_ylabel(r"Equity index $E_c$")
    return ax


labels_2022 = cluster_2d(equity_all[2022], k=4)
labels_2022.to_frame().to_csv(f"{DATA_DIR}/equity_scatter_clusters_2022.csv")
print("Cluster sizes:", labels_2022.value_counts().sort_index().to_dict())
for c in sorted(labels_2022.unique()):
    members = sorted(labels_2022[labels_2022 == c].index.tolist())
    print(f"  cluster {c}: {', '.join(members)}")


# ------------------------------------------------------------------
# 3.2b  Alluvial of cluster membership across all PISA cycles
# ------------------------------------------------------------------
# We fix the cluster geometry to 2022 (the standardiser and centroids
# from the 2022 k-means) and project every other year's countries onto
# those four centroids. So the four bands always mean the same
# thing, and any flow between them is a country crossing a fixed
# regime boundary rather than a k-means relabelling.

from matplotlib.path import Path
from matplotlib.patches import PathPatch


def _fit_2022_clusterer(tab: pd.DataFrame, k: int = 4, seed: int = 0):
    feat = tab.set_index("country")[["mean_score", "equity_index"]].dropna()
    scaler = StandardScaler().fit(feat.values)
    Xs = scaler.transform(feat.values)
    km = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(Xs)
    # Relabel by quadrant (UR, UL, LL, LR) so the bands match the scatter.
    relabel = _quadrant_relabel(feat, km.labels_)
    relabel_arr = np.array([relabel[i] for i in range(k)])

    def assign(year_tab: pd.DataFrame) -> pd.Series:
        f = year_tab.set_index("country")[["mean_score", "equity_index"]].dropna()
        X = scaler.transform(f.values)
        raw = km.predict(X)
        return pd.Series(relabel_arr[raw], index=f.index, name="cluster")

    return assign


assign_to_2022 = _fit_2022_clusterer(equity_all[2022], k=4)
labels_by_year = {y: assign_to_2022(equity_all[y]) for y in YEARS}


def draw_alluvial(ax, labels_by_year, years, palette,
                   gap=4.0, col_width=0.55, col_gap=2.0,
                   ribbon_alpha=0.45):
    """Draw a cluster-membership alluvial across ``years``.

    ``labels_by_year[y]`` is a Series of cluster indices (int) keyed by
    country, for cycle ``y``.  Cluster identities are assumed to be
    consistent across years.

    Bar heights are in absolute country counts so that the **total
    height in each column** is proportional to the number of
    participating countries that cycle. Cluster band centres are
    fixed across years (cluster 0 at the top), so a bar grows or
    shrinks symmetrically about its band centre.

    Ribbons are drawn only for countries present in both adjacent
    years. A country that leaves the panel between $t$ and $t+1$
    leaves a visible gap at the bottom of the corresponding source
    bar; a country that joins the panel at $t+1$ produces a gap at
    the bottom of the destination bar.
    """
    n_clusters = max(int(l.max()) for l in labels_by_year.values()) + 1

    # Counts per (year, cluster) in absolute country units
    counts = {}
    for year in years:
        lab = labels_by_year[year]
        c = pd.Series(0, index=range(n_clusters), dtype=int)
        c.update(lab.value_counts())
        counts[year] = c

    # Fixed cluster-band centres: cluster 0 at top, cluster n-1 at bottom.
    max_cluster_count = max(counts[y].max() for y in years)
    pitch = max_cluster_count + gap
    band_centre = {c: (n_clusters - 1 - c) * pitch for c in range(n_clusters)}

    # Bar (year, cluster) extends symmetrically about its band centre.
    bar_y = {}
    for year in years:
        for c in range(n_clusters):
            h = float(counts[year][c])
            cy = band_centre[c]
            bar_y[(year, c)] = (cy - h / 2.0, cy + h / 2.0)

    # Draw bars
    for i, year in enumerate(years):
        x = i * (col_width + col_gap)
        for c in range(n_clusters):
            lo, hi = bar_y[(year, c)]
            if hi > lo:
                ax.add_patch(plt.Rectangle(
                    (x, lo), col_width, hi - lo,
                    facecolor=palette[c], edgecolor="black", lw=0.4,
                    zorder=5,
                ))
        # Year label below the lowest band
        ax.text(x + col_width / 2,
                band_centre[n_clusters - 1] - max_cluster_count / 2 - gap * 0.7,
                str(year), ha="center", va="top")

    # Ribbons: only countries present in both adjacent years contribute
    for (y0, y1) in zip(years[:-1], years[1:]):
        x0 = years.index(y0) * (col_width + col_gap) + col_width
        x1 = years.index(y1) * (col_width + col_gap)
        a = labels_by_year[y0]
        b = labels_by_year[y1]
        joint = pd.concat([a.rename("a"), b.rename("b")],
                          axis=1).dropna().astype(int)
        if joint.empty:
            continue
        flow = joint.groupby(["a", "b"]).size().unstack(fill_value=0)

        # Within each bar, stack ribbons from the top of the bar
        # downwards.  Countries with no successor / no predecessor are
        # left at the bottom of the bar (no ribbon drawn).
        src_cursor = {c: bar_y[(y0, c)][1] for c in range(n_clusters)}
        dst_cursor = {c: bar_y[(y1, c)][1] for c in range(n_clusters)}

        for a_c in range(n_clusters):
            for b_c in range(n_clusters):
                n = int(flow.loc[a_c, b_c]) if (a_c in flow.index
                                                and b_c in flow.columns) else 0
                if n <= 0:
                    continue
                ys0_hi = src_cursor[a_c]
                ys0_lo = ys0_hi - n
                src_cursor[a_c] = ys0_lo
                ys1_hi = dst_cursor[b_c]
                ys1_lo = ys1_hi - n
                dst_cursor[b_c] = ys1_lo

                xm = (x0 + x1) / 2
                verts = [
                    (x0, ys0_hi),
                    (xm, ys0_hi),
                    (xm, ys1_hi),
                    (x1, ys1_hi),
                    (x1, ys1_lo),
                    (xm, ys1_lo),
                    (xm, ys0_lo),
                    (x0, ys0_lo),
                    (x0, ys0_hi),
                ]
                codes = ([Path.MOVETO] + [Path.CURVE4] * 3
                         + [Path.LINETO] + [Path.CURVE4] * 3
                         + [Path.CLOSEPOLY])
                ax.add_patch(PathPatch(
                    Path(verts, codes),
                    facecolor=palette[b_c], alpha=ribbon_alpha,
                    edgecolor="none", zorder=2,
                ))

    ax.set_xlim(-0.5, len(years) * (col_width + col_gap))
    ax.set_ylim(band_centre[n_clusters - 1] - max_cluster_count / 2 - gap * 1.3,
                band_centre[0] + max_cluster_count / 2 + gap * 1.0)
    ax.set_axis_off()


# Build Fig 2 as a single side-by-side figure: panel (a) the 2022
# score-equity scatter, panel (b) the cluster-membership alluvial.
import matplotlib.patches as mpatches

fig = plt.figure(figsize=figsize(1.0, 2.25))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.22)

# Panel (a): 2022 score-equity scatter coloured by cluster (tight axes).
axa = fig.add_subplot(gs[0, 0])
plot_score_equity(equity_all[2022], ax=axa, labels=labels_2022,
                  draw_labels=False)
handles = [mpatches.Patch(color=CLUSTER_PALETTE[c],
                          label=f"Cluster {c+1} ($n={int((labels_2022 == c).sum())}$)")
           for c in sorted(labels_2022.unique())]
_leg = axa.legend(handles=handles, loc="lower left", framealpha=0.9)
axa.set_xlim(332, 578)
axa.set_ylim(0.950, 0.998)
# Overlap-avoiding country labels, placed after the limits are final.
# Pruned to a few anchors per regime, following the text's examples;
# near-duplicate neighbours (MAC, TAP, AUS, NOR, ISR, SVK) dropped.
LABELS_2A = ["KHM", "UZB", "KAZ", "ALB", "SAU", "MEX", "BRA", "URY",
             "TUR", "VNM", "SGP", "HKG", "JPN", "KOR", "FIN", "EST",
             "CAN", "GBR", "SWE", "USA", "DEU", "FRA", "CZE", "BEL",
             "HUN"]
_tab22 = equity_all[2022]
_lab = _tab22[_tab22.country.isin(LABELS_2A)
              & np.isfinite(_tab22.equity_index)
              & np.isfinite(_tab22.mean_score)]
repel_labels(axa, _lab["mean_score"].values, _lab["equity_index"].values,
             _lab["country"].tolist(), fontsize=7.5,
             all_x=_tab22["mean_score"].values,
             all_y=_tab22["equity_index"].values, avoid=[_leg])

# Panel (b): alluvial of cluster membership across cycles.
axb = fig.add_subplot(gs[0, 1])
draw_alluvial(axb, labels_by_year, YEARS, palette=CLUSTER_PALETTE)
panel_labels(fig, [axa, axb])

fig.savefig(f"{FIG_DIR}/fig2_geography.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3.3  Subgroup equity indices
#
# We recompute $E_c$ using only students from one subgroup at a time.
# Comparing e.g. female vs male $E_c$ for the same country answers
# *"how much of the country's stratification is driven by which
# subpopulation?"*.

# %%
SUBGROUP_PAIRS = [
    ("female",   "male"),
    ("native",   "immigrant"),
    ("public",   "private"),
]
for g1, g2 in SUBGROUP_PAIRS:
    for y in YEARS:
        load_or_compute(y, g1)
        load_or_compute(y, g2)

# %% [markdown]
# ### 3.3.1  Cross-subgroup comparison plots
#
# For every axis we plot a scatter of the within-subgroup equity index
# for 2022, with a y=x reference line.  Points above the line indicate
# that stratification is weaker for subgroup 2 than for subgroup 1
# (i.e. the system is more equitable for that population).

# %%
from scipy.stats import wilcoxon


def paired_asymmetry(diff: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """Quantify the deviation of paired (E_c^a, E_c^b) from y=x.

    ``diff`` is the array of (E_c^b - E_c^a) values, one per country.
    Returns a dict with: n; fraction of countries with E_c^b > E_c^a
    (i.e.\\ above the y=x line in a scatter of b vs.\\ a); median paired
    difference with a bootstrap 95\\% CI; and the two-sided Wilcoxon
    signed-rank p-value (robust to outliers).
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = len(diff)

    out = {"n": n, "frac_above": float("nan"),
           "median_diff": float("nan"),
           "median_ci_lo": float("nan"),
           "median_ci_hi": float("nan"),
           "wilcoxon_p": float("nan")}
    if n == 0:
        return out

    out["frac_above"] = float((diff > 0).mean())
    out["median_diff"] = float(np.median(diff))
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(diff, size=(n_boot, n), replace=True), axis=1)
    out["median_ci_lo"] = float(np.percentile(boot, 2.5))
    out["median_ci_hi"] = float(np.percentile(boot, 97.5))
    if n >= 5 and not np.allclose(diff, 0):
        try:
            _, p = wilcoxon(diff)
            out["wilcoxon_p"] = float(p)
        except ValueError:
            pass
    return out


def _p_str(p):
    """Format a Wilcoxon p as the tightest 10^-k bound (or p=.. above 1e-3)."""
    import math
    if p is None or not (p > 0):
        return ""
    if p < 1e-3:
        k = int(-math.floor(math.log10(p))) - 1
        return f"$p<10^{{-{k}}}$"
    return f"$p={p:.3f}$"


def _outlier_labels(m, xcol, ycol, n_labels, sep_x, sep_y):
    """Pick countries to label: the points farthest from the y=x line
    (the informative outliers), greedily skipping any that fall close to
    an already-chosen point in BOTH axes. The horizontal threshold
    ``sep_x`` is larger than the vertical ``sep_y`` because the labels
    are wider than they are tall, so this prevents text overlap while
    still allowing vertically-stacked labels."""
    d = (m[ycol] - m[xcol]).abs()
    order = m.assign(_d=d.values).sort_values("_d", ascending=False)
    chosen, pts = set(), []
    for _, r in order.iterrows():
        x, y = r[xcol], r[ycol]
        if all(not (abs(x - px) < sep_x and abs(y - py) < sep_y)
               for px, py in pts):
            chosen.add(r["country"])
            pts.append((x, y))
        if len(chosen) >= n_labels:
            break
    return chosen


def subgroup_compare(year: int, g1: str, g2: str, ax=None, n_labels=16):
    a = pd.read_csv(f"{DATA_DIR}/equity_{g1}_{year}.csv")
    b = pd.read_csv(f"{DATA_DIR}/equity_{g2}_{year}.csv")
    m = a.merge(b, on="country", suffixes=(f"_{g1}", f"_{g2}")).dropna(
        subset=[f"equity_index_{g1}", f"equity_index_{g2}"]
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))

    xcol, ycol = f"equity_index_{g1}", f"equity_index_{g2}"
    diff = (m[ycol] - m[xcol]).values
    stats = paired_asymmetry(diff)

    ax.scatter(m[xcol], m[ycol], alpha=0.85, s=35)
    # All axes run up to full equity (1.0) so its position is visible.
    lo = min(m[xcol].min(), m[ycol].min()) - 0.003
    ax.plot([lo, 1.0], [lo, 1.0], ls="--", color="grey", lw=1)
    ax.set_xlim(lo, 1.0)
    ax.set_ylim(lo, 1.0)

    # Label the off-diagonal outliers, spaced to avoid overlap (spacing
    # scaled to the panel's data range so it looks similar across panels).
    _rng = 1.0 - lo
    label_set = _outlier_labels(m, xcol, ycol, n_labels,
                                sep_x=0.17 * _rng, sep_y=0.05 * _rng)
    for _, r in m.iterrows():
        if r["country"] in label_set:
            ax.text(r[xcol], r[ycol], "  " + r["country"],
                    fontsize=7.5, alpha=0.9, va="center")
    ax.set_xlabel(f"Equity index — {SUBGROUPS[g1][2]}")
    ax.set_ylabel(f"Equity index — {SUBGROUPS[g2][2]}")
    ax.grid(alpha=0.9)

    # Compact asymmetry annotation, placed in the off-diagonal corner
    # the points avoid (full statistics are in the caption).
    p_str = _p_str(stats["wilcoxon_p"])
    n_above = int(round(stats["frac_above"] * stats["n"]))
    ann = (f"{n_above}/{stats['n']} ({100*stats['frac_above']:.0f}\\%)\n"
           f"$\\Delta={stats['median_diff']:+.4f}$\n{p_str}")
    if stats["median_diff"] >= 0:        # points above y=x -> lower-right empty
        x, y, ha, va = 0.97, 0.04, "right", "bottom"
    else:                                # points below y=x -> upper-left empty
        x, y, ha, va = 0.04, 0.96, "left", "top"
    ax.text(x, y, ann, transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="0.7", alpha=0.85))
    return ax, stats


fig, axes = plt.subplots(1, 3, figsize=figsize(1.0, 2.45))
asym_stats = {}
for ax, (g1, g2) in zip(axes, SUBGROUP_PAIRS):
    _, st = subgroup_compare(2022, g1, g2, ax=ax)
    asym_stats[(g1, g2)] = st
plt.tight_layout()
panel_labels(fig, axes)
plt.savefig(f"{FIG_DIR}/subgroup_compare_2022.pdf")
plt.show()

# Tidy table of asymmetry statistics for downstream reference.
asym_df = (
    pd.DataFrame.from_dict(
        {f"{g1} vs {g2}": v for (g1, g2), v in asym_stats.items()},
        orient="index",
    )
    .rename_axis("comparison")
    .reset_index()
)
asym_df.to_csv(f"{DATA_DIR}/subgroup_asymmetry_2022.csv", index=False)
print(asym_df.round(4).to_string(index=False))

# %% [markdown]
# ### 3.3.2  Change of equity index over time, by subgroup
#
# Stack per-year tables so we can see, for each country, the time
# trajectory of $E_c$ within each subgroup.  We highlight a handful
# of countries for legibility.

# %%
def stacked_table(subgroup_name: str) -> pd.DataFrame:
    parts = [pd.read_csv(f"{DATA_DIR}/equity_{subgroup_name}_{y}.csv")
             for y in YEARS]
    return pd.concat(parts, ignore_index=True)

trends = {g: stacked_table(g) for g in SUBGROUPS}

# Example: time trend for female vs male in a handful of countries
focus = ["FIN", "USA", "DEU", "JPN", "BRA", "SGP"]
fig, ax = plt.subplots(figsize=(8, 5))
for c in focus:
    for g, ls in [("female", "-"), ("male", "--")]:
        t = trends[g]
        t = t[t["country"] == c].sort_values("year")
        ax.plot(t["year"], t["equity_index"], ls, label=f"{c} ({g})", alpha=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("Equity index $E_c$")
ax.legend(ncol=2, fontsize=8)
ax.grid(alpha=0.9)
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()
