# %% [markdown]
# # 06 — Trajectory clustering of countries in the equity–performance plane
#
# Each country is represented by its 7-step trajectory through the
# $(\text{mean score}, E_c)$ plane across the seven PISA cycles
# (2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025). We cluster these
# trajectories directly with $k$-means in the stacked feature space,
# producing a deterministic, interpretable replacement for the
# Infomap-on-network + manual remap + alluvial pipeline.
#
# Compared to the network/alluvial approach, this:
# * uses the same $(m, E_c)$ geometry as the headline result (Fig. 2);
# * is deterministic at fixed seed;
# * needs no per-year module relabelling;
# * yields archetypal trajectories that are immediately interpretable
#   (e.g., "stable high-equity East Asian", "drifting toward lower
#   equity").

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from plot_style import (apply_style, CLUSTER_COLORS, MAPEQ_COLORS, figsize,
                        panel_labels)
apply_style()

DATA_DIR = "../data"
FIG_DIR  = "../figs/paper"
os.makedirs(FIG_DIR, exist_ok=True)

YEARS  = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]
RANDOM_STATE = 0

# %% [markdown]
# ## 6.1  Build the panel
#
# We restrict to countries observed in all eight cycles (36 systems).
# A wider panel based on $\ge5$ cycles is computed too, with linear
# interpolation across the missing years, for use as a robustness check.

# %%
parts = []
for y in YEARS:
    t = pd.read_csv(f"{DATA_DIR}/equity_all_{y}.csv")
    parts.append(t[["country", "equity_index", "mean_score", "year"]])
long = pd.concat(parts, ignore_index=True)

m_wide = long.pivot(index="country", columns="year", values="mean_score")
e_wide = long.pivot(index="country", columns="year", values="equity_index")

balanced = m_wide.dropna().index.intersection(e_wide.dropna().index)
print(f"Balanced panel: {len(balanced)} countries × {len(YEARS)} cycles")

# Extended set: countries with at least three cycles, including the
# 2022 cycle, but not in the balanced panel. These are plotted in grey
# (no clustering, no centroid contribution) to give context for
# countries that joined PISA part-way through the window (e.g., SGP,
# EST, TAP).
def _extended_set(m_wide, e_wide, balanced, years, min_cycles=3,
                  require_year=2022):
    have = m_wide.notna() & e_wide.notna()
    n = have.sum(axis=1)
    last = have[require_year] if require_year in have.columns else False
    keep = (n >= min_cycles) & last & ~have.index.isin(balanced)
    return have.index[keep]


extended = _extended_set(m_wide, e_wide, balanced, YEARS)
print(f"Extended panel (≥3 cycles incl. 2022, not in balanced): "
      f"{len(extended)} countries — {', '.join(extended)}")

# %% [markdown]
# ## 6.2  Feature vector per country
#
# We concatenate the seven $(m_t, E_{c,t})$ pairs into a 14-dimensional
# vector and standardise each dimension to zero mean and unit variance
# across countries, so that the two axes contribute on a comparable
# scale during clustering.

# %%
def trajectory_matrix(idx):
    cols = []
    for y in YEARS:
        cols.extend([m_wide.loc[idx, y].rename(f"m_{y}"),
                     e_wide.loc[idx, y].rename(f"e_{y}")])
    X = pd.concat(cols, axis=1)
    return X

X = trajectory_matrix(balanced)
X_std = StandardScaler().fit_transform(X.values)

# %% [markdown]
# ## 6.3  Choosing $k$
#
# We sweep $k=2\dots8$ and report the elbow in within-cluster sum of
# squares together with the silhouette score, which together suggest a
# parsimonious choice.

# %%
from sklearn.metrics import silhouette_score

ks = list(range(2, 9))
inertias = []
silhouettes = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_std)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_std, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(ks, inertias, "o-"); axes[0].set_xlabel("k")
axes[0].set_ylabel("Within-cluster SS (inertia)")
axes[0].grid(alpha=0.9)
axes[1].plot(ks, silhouettes, "o-"); axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette score")
axes[1].grid(alpha=0.9)
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()

# %% [markdown]
# ## 6.4  Final clustering and trajectory plot
#
# We pick $k=4$ to mirror the four-quadrant geography of Fig. 2 and
# then plot, for each country, its trajectory in the
# $(\text{mean score}, E_c)$ plane coloured by its cluster
# assignment, together with the cluster centroid trajectory.

# %%
K = 4
km = KMeans(n_clusters=K, n_init=50, random_state=RANDOM_STATE).fit(X_std)
raw_labels = pd.Series(km.labels_, index=balanced, name="cluster")

# Relabel clusters by *descending* mean score in the final cycle so
# that cluster 0 always carries the highest-performance group.  This
# stabilises the colour mapping across Figs 2, 4 and 6.
final_year = YEARS[-1]
centroid_final = (
    pd.DataFrame({"label": raw_labels.values,
                  "m_last": m_wide.loc[raw_labels.index, final_year].values})
      .groupby("label")["m_last"].mean()
      .sort_values(ascending=False)
)
relabel = {old: new for new, old in enumerate(centroid_final.index)}
labels = raw_labels.map(relabel)
print("Cluster sizes:", labels.value_counts().sort_index().to_dict())
print("\nCluster membership:")
for c in sorted(labels.unique()):
    members = sorted(labels[labels == c].index.tolist())
    print(f"  cluster {c} ({len(members)}): {', '.join(members)}")

# Cluster-mean trajectory in original (m, E) units
centroid_m = pd.DataFrame({c: m_wide.loc[labels[labels == c].index].mean(axis=0)
                           for c in sorted(labels.unique())})
centroid_e = pd.DataFrame({c: e_wide.loc[labels[labels == c].index].mean(axis=0)
                           for c in sorted(labels.unique())})

# %%
# Single shared palette across Figs 2, 4 and 6.  Cluster 0 = best
# performance, cluster 3 = worst performance after the relabel above.
palette = CLUSTER_COLORS


def add_centroid_arrow(ax, xs, ys, color, head_length=12, lw=1.6):
    """Draw a centroid trajectory with an arrowhead at the endpoint and
    a hollow start marker, so the direction of travel is unambiguous."""
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, alpha=0.95, zorder=5)
    # Hollow circle at start
    ax.scatter([xs[0]], [ys[0]], s=70, facecolor="white",
               edgecolor=color, linewidths=lw + 0.4, zorder=11)
    # Arrow from second-to-last to last point
    ax.annotate(
        "", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
        arrowprops=dict(arrowstyle=f"-|>,head_length=0.9,head_width=0.5",
                        color=color, lw=lw, mutation_scale=head_length),
        zorder=10,
    )


import matplotlib.lines as mlines
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import FancyArrowPatch


def _curved_path(ax, xs, ys, color, lw=1.8, rad=0.16, mscale=8):
    """Draw a trajectory as gently curved (arc) segments between
    consecutive cycles, with a small arrowhead on the last segment.
    The fixed bend separates overlapping paths without the overshoot
    of an interpolating spline."""
    pts = list(zip(np.asarray(xs, float), np.asarray(ys, float)))
    for i in range(len(pts) - 1):
        last = i == len(pts) - 2
        ax.add_patch(FancyArrowPatch(
            pts[i], pts[i + 1], connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>" if last else "-", color=color, lw=lw,
            mutation_scale=mscale if last else 0,
            shrinkA=0, shrinkB=0, zorder=5))


# --- Movement metrics: per-country path length in standardised
# (score, E_c) space, decomposed into a score and an equity component
# (so the two axes carry equal weight and their contributions add up).
zc_m = ((m_wide.loc[balanced, YEARS] - np.nanmean(m_wide.loc[balanced, YEARS].values))
        / np.nanstd(m_wide.loc[balanced, YEARS].values))
zc_e = ((e_wide.loc[balanced, YEARS] - np.nanmean(e_wide.loc[balanced, YEARS].values))
        / np.nanstd(e_wide.loc[balanced, YEARS].values))
movement = pd.DataFrame({
    "cluster": labels,
    "score_path": zc_m.diff(axis=1).abs().sum(axis=1),
    "equity_path": zc_e.diff(axis=1).abs().sum(axis=1),
})
movement["total_path"] = movement.score_path + movement.equity_path
movement.to_csv(f"{DATA_DIR}/trajectory_movement_all.csv")
top_movers = pd.concat([movement[movement.cluster == c].nlargest(3, "total_path")
                        for c in sorted(labels.unique())])

# --- Figure: (a) cluster-mean trajectories; (b) top movers per cluster
fig, (axa, axb) = plt.subplots(
    1, 2, figsize=figsize(1.0, 2.0),
    gridspec_kw={"width_ratios": [1.3, 1.0]})

# (a) cluster-mean (centroid) trajectories only, as gently curved arcs.
axa.grid(alpha=0.9)
for c in sorted(labels.unique()):
    xs = centroid_m[c].values; ys = centroid_e[c].values
    _curved_path(axa, xs, ys, palette[c])
    axa.scatter([xs[0]], [ys[0]], s=24, facecolor="white",
                edgecolor=palette[c], linewidths=1.2, zorder=11)
_ax = centroid_m.values.ravel(); _ay = centroid_e.values.ravel()
axa.set_xlim(_ax.min() - 16, _ax.max() + 16)
axa.set_ylim(_ay.min() - 0.004, _ay.max() + 0.004)
axa.set_xlabel("Score")
axa.set_ylabel(r"Equity index $E_c$")
axa.text(-0.02, 1.02, "(a)", transform=axa.transAxes,
         fontweight="bold", va="bottom")
handles = [mlines.Line2D([], [], color=palette[c], lw=1.8, marker="o",
                         markersize=6, markerfacecolor="white",
                         markeredgewidth=1.2,
                         label=f"Cluster {c} (n={int((labels==c).sum())})")
           for c in sorted(labels.unique())]
axa.legend(handles=handles, loc="upper right", fontsize=7,
           title=f"circle = 2003, arrow = {final_year}", title_fontsize=7)

# (b) top-3 movers per cluster: diverging bars, score (left) vs E_c
# (right) component of the standardised path, split by a vertical line.
yorder = list(top_movers.index)
for i, cnt in enumerate(yorder):
    r = top_movers.loc[cnt]
    col = palette[int(r.cluster)]
    axb.barh(i, -r.score_path, color=col, alpha=0.4,
             edgecolor="white", linewidth=0.4)
    axb.barh(i, r.equity_path, color=col, alpha=0.9,
             edgecolor="white", linewidth=0.4)
axb.axvline(0, color="0.3", lw=0.8)
axb.set_yticks(range(len(yorder)))
axb.set_yticklabels(yorder, fontsize=7.5)
axb.invert_yaxis()
axb.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
axb.set_xlabel("standardised path length")
axb.text(0.0, 1.02, r"score $\leftarrow$", transform=axb.transAxes,
         ha="left", va="bottom", fontsize=7.5, color="0.3")
axb.text(1.0, 1.02, r"$\rightarrow\ E_c$", transform=axb.transAxes,
         ha="right", va="bottom", fontsize=7.5, color="0.3")
axb.grid(alpha=0.3, axis="x")
plt.tight_layout()
# Figure removed from the paper; trajectory results are reported in the text.
plt.show()

# %% [markdown]
# ## 6.5  Per-cluster archetypes
#
# A small-multiples panel showing, for each cluster, the member
# trajectories together with the centroid. Useful for the discussion
# of equity regimes.

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
for c, ax in zip(sorted(labels.unique()), axes.ravel()):
    members = labels[labels == c].index
    for cnt in members:
        xs = m_wide.loc[cnt, YEARS].values
        ys = e_wide.loc[cnt, YEARS].values
        ax.plot(xs, ys, color=palette[c], alpha=0.35, lw=0.8)
        ax.scatter(xs[-1], ys[-1], color=palette[c], s=14, alpha=0.6)
        ax.text(xs[-1] + 0.5, ys[-1], cnt, fontsize=7, color=palette[c])
    add_centroid_arrow(ax, centroid_m[c].values, centroid_e[c].values,
                       palette[c], lw=1.8)
    ax.set_title(f"Cluster {c}  (n={len(members)})")
    ax.grid(alpha=0.9)
for ax in axes[-1, :]:
    ax.set_xlabel("Score")
for ax in axes[:, 0]:
    ax.set_ylabel(r"Equity index $E_c$")
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()

# %% [markdown]
# ## 6.6  Save labels for downstream use

# %%
labels.to_frame().assign(
    cluster_size=lambda df: df.groupby("cluster").transform("size")
).to_csv(f"{DATA_DIR}/trajectory_clusters.csv")

# %% [markdown]
# ## 6.7  Figure 3: regime trajectories over cycles (paper figure)
#
# Median mean-score and $E_c$ per PISA cycle for the four 2022
# quadrant regimes of Fig. 2a, computed on the balanced panel (the 36
# systems present in every cycle, membership fixed at 2022). The six
# largest movers are named in the text, not drawn. Per-cycle medians
# on a fixed panel need no chain-linking, so each cycle's uncertainty
# is direct -- no backward accumulation. The catch-up of the
# low-performance regimes, which needs the non-balanced systems, is
# quoted in the text from the composition-free paired-step statistic
# instead. Side by side, the two panels carry the paper's central
# temporal contrast: performance moves by tens of points while equity
# barely moves -- except in the 2018->2022 COVID step, where score
# falls in every regime and equity falls in the high-performance
# regimes.

# %%
qcl = pd.read_csv(f"{DATA_DIR}/equity_scatter_clusters_2022.csv"
                  ).set_index("country")["cluster"]
CLUSTER_PALETTE = [CLUSTER_COLORS[0],   # UR -> cluster 1 (teal)
                   CLUSTER_COLORS[3],   # UL -> cluster 2 (slate)
                   CLUSTER_COLORS[2],   # LL -> cluster 3 (green)
                   CLUSTER_COLORS[1]]   # LR -> cluster 4 (orange)

MOVERS = movement["total_path"].nlargest(6).index.tolist()
print("six largest movers (standardised path length):", MOVERS)

# Noise-corrected check (Methods): shrink every per-axis step by its
# joint BRR uncertainty, sqrt(max(dz^2 - sigma_joint^2, 0)), and compare
# the mover ranking and the equity-dominance count with the raw version.
se_m = pd.concat([pd.read_csv(f"{DATA_DIR}/equity_all_{y}.csv")
                  .set_index("country")["mean_score_se"].rename(y) for y in YEARS], axis=1)
se_e = pd.concat([pd.read_csv(f"{DATA_DIR}/equity_all_{y}.csv")
                  .set_index("country")["equity_se"].rename(y) for y in YEARS], axis=1)
m_sd = np.nanstd(m_wide.loc[balanced, YEARS].values)
e_sd = np.nanstd(e_wide.loc[balanced, YEARS].values)
corr = {}
for c in balanced:
    dm = np.diff(m_wide.loc[c, YEARS].values) / m_sd
    de = np.diff(e_wide.loc[c, YEARS].values) / e_sd
    nm2 = (se_m.loc[c, YEARS].values / m_sd) ** 2
    ne2 = (se_e.loc[c, YEARS].values / e_sd) ** 2
    corr[c] = {"s": np.sqrt(np.maximum(dm**2 - (nm2[:-1] + nm2[1:]), 0)).sum(),
               "e": np.sqrt(np.maximum(de**2 - (ne2[:-1] + ne2[1:]), 0)).sum()}
corr = pd.DataFrame(corr).T
top_corr = (corr.s + corr.e).nlargest(6).index.tolist()
print(f"noise-corrected top 6: {top_corr}; overlap with raw "
      f"{len(set(top_corr) & set(MOVERS))}/6; equity > score in "
      f"{(corr.e > corr.s).sum()}/{len(corr)} systems "
      f"(medians {corr.e.median():.1f} vs {corr.s.median():.1f}); "
      f"median SE in standardised units: E_c "
      f"{np.nanmedian(se_e.loc[balanced, YEARS].values / e_sd):.2f}, score "
      f"{np.nanmedian(se_m.loc[balanced, YEARS].values / m_sd):.2f}")

# %% [markdown]
# ### Design-based uncertainty for the regime series
#
# The 95% bands are per-cycle: the balanced-panel median of each
# regime is recomputed once per BRR replicate weight (PV-pooled
# histograms; Fay-corrected variance, k = 0.5, sum/20) and once per
# plausible value at the final weight (Rubin's between-imputation
# term). Reads the student microdata (minutes), so results are
# cached.

# %%
from equity import (global_score_bins, equity_index_jsd_country,
                    _within_country_escs_digit, _pv_cols, _replicate_cols,
                    subgroup as subgroup_def)

REGIME_BRR_CSV = f"{DATA_DIR}/regime_series_brr.csv"
K_REF, G_REF = 10, 3
FAY_DENOM = 20.0


def _levels_by_weight_pv(df, year, n_pvs):
    """Country-level mean score and E_c for the full student panel,
    per (weight, PV): PV-pooled values for the final weight and all 80
    replicates, plus per-PV values at the final weight. Conventions
    match the cached tables (run_all.py)."""
    col, vals = subgroup_def("all")
    pvs = _pv_cols(n_pvs)
    sub0 = df if col is None else df[df[col].isin(list(vals))]
    score_bins = global_score_bins(sub0, K_REF, n_pvs=n_pvs)
    wcols = ["W_FSTUWT"] + [c for c in _replicate_cols(year)
                            if c in sub0.columns]

    # -- mean score: sample does not condition on ESCS (as cached) ----
    sub_m = sub0.dropna(subset=["CNT", "W_FSTUWT"] + pvs)
    codes_m, countries_m = pd.factorize(sub_m["CNT"], sort=True)
    Wm = sub_m[wcols].to_numpy()
    PV = sub_m[pvs].to_numpy()
    n_cm = len(countries_m)
    M_pool = np.zeros((len(wcols), n_cm))
    M_pv = np.zeros((n_pvs, n_cm))
    for wi in range(len(wcols)):
        den = np.bincount(codes_m, weights=Wm[:, wi], minlength=n_cm)
        for p in range(n_pvs):
            num = np.bincount(codes_m, weights=Wm[:, wi] * PV[:, p],
                              minlength=n_cm)
            mp = num / den
            M_pool[wi] += mp / n_pvs
            if wi == 0:
                M_pv[p] = mp
    M_pool = pd.DataFrame(M_pool.T, index=countries_m)
    M_pv = pd.DataFrame(M_pv.T, index=countries_m)

    # -- E_c: sample conditions on ESCS (as cached) --------------------
    sub = sub0.dropna(subset=["CNT", "ESCS"] + pvs)
    e_idx = (sub.groupby("CNT", group_keys=False)["ESCS"]
                .transform(lambda x: pd.Series(
                    _within_country_escs_digit(x.to_numpy(), G_REF),
                    index=x.index))
                .to_numpy().astype(np.int64))
    codes, countries = pd.factorize(sub["CNT"], sort=True)
    n_c = len(countries)
    W = sub[wcols].to_numpy()
    nbin = n_c * K_REF * G_REF

    def _equity_from_H(H):
        out = np.full(n_c, np.nan)
        for ci in range(n_c):
            tot = H[ci].sum()
            if tot > 0:
                out[ci] = equity_index_jsd_country(H[ci] / tot)
        return out

    H_pool = np.zeros((len(wcols), n_c, K_REF, G_REF))
    E_pv = np.full((n_pvs, n_c), np.nan)
    for p, pv in enumerate(pvs):
        s_idx = np.clip(np.digitize(sub[pv].to_numpy(), score_bins[1:-1]),
                        0, K_REF - 1)
        flat = codes * (K_REF * G_REF) + s_idx * G_REF + e_idx
        for wi in range(len(wcols)):
            cnts = np.bincount(flat, weights=W[:, wi], minlength=nbin)
            H = cnts.reshape(n_c, K_REF, G_REF)
            H_pool[wi] += H
            if wi == 0:
                E_pv[p] = _equity_from_H(H)
    E_pool = np.stack([_equity_from_H(H_pool[wi])
                       for wi in range(len(wcols))])
    E_pool = pd.DataFrame(E_pool.T, index=countries)
    E_pv = pd.DataFrame(E_pv.T, index=countries)
    return M_pool, M_pv, E_pool, E_pv


if not os.path.exists(REGIME_BRR_CSV):
    rows = []
    for year in YEARS:
        dfy = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
        n_pvs = 5 if year < 2015 else 10
        M_pool, M_pv, E_pool, E_pv = _levels_by_weight_pv(dfy, year, n_pvs)
        for q in range(4):
            members = [c for c in balanced if qcl.get(c) == q]
            for axis, pool, pv in [("score", M_pool, M_pv),
                                   ("equity", E_pool, E_pv)]:
                P = pool.reindex(members)
                med_w = P.median(axis=0)          # per weight
                lvl0 = float(med_w.iloc[0])
                U = float(((med_w.iloc[1:] - lvl0) ** 2).sum()) / FAY_DENOM
                med_p = pv.reindex(members).median(axis=0)
                B = float(med_p.var(ddof=1)) * (1 + 1 / len(med_p))
                rows.append({"regime": q + 1, "year": year, "axis": axis,
                             "level": lvl0, "se": float(np.sqrt(U + B))})
        print(f"[{year}] regime-series BRR levels done")
    pd.DataFrame(rows).to_csv(REGIME_BRR_CSV, index=False)

regime_brr = pd.read_csv(REGIME_BRR_CSV)


def chained_median(W, members):
    """Chain-linked median series: anchored at the last cycle's median, stepping
    backwards by the median within-country change among systems present
    in both adjacent cycles. Returns the series and the pairs per step."""
    W = W.loc[[c for c in members if c in W.index], YEARS]
    out = {YEARS[-1]: W[YEARS[-1]].median()}
    npairs = {}
    for i in range(len(YEARS) - 1, 0, -1):
        t0, t1 = YEARS[i - 1], YEARS[i]
        d = (W[t1] - W[t0]).dropna()
        out[t0] = out[t1] - d.median()
        npairs[t1] = len(d)
    return pd.Series(out).sort_index(), npairs



fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 2.3), sharex=True)
for q in range(4):
    members = [c for c in balanced if qcl.get(c) == q]
    # Regimes with few balanced-panel members (clusters 2 and 3) are
    # drawn as thin dashed lines without bands: their medians are
    # indicative only, and their bands would cover cluster 1's.
    big = len(members) >= 9
    for ax, W, axis in [(axes[0], m_wide, "score"),
                        (axes[1], e_wide, "equity")]:
        med = W.loc[members, YEARS].median()
        band = (regime_brr[(regime_brr.regime == q + 1)
                           & (regime_brr.axis == axis)]
                .set_index("year").sort_index())
        if big:
            ax.fill_between(band.index, band.level - 1.96 * band.se,
                            band.level + 1.96 * band.se,
                            color=CLUSTER_PALETTE[q], alpha=0.18,
                            linewidth=0, zorder=1)
        ax.plot(YEARS, med, color=CLUSTER_PALETTE[q],
                lw=2.0 if big else 1.2, alpha=1.0 if big else 0.6,
                ls="-" if big else (0, (4, 2)), marker="o",
                markersize=3 if big else 2, zorder=5,
                label=f"Cluster {q + 1} ($n$={len(members)})")
axes[0].set_ylabel("Score (median)")
axes[1].set_ylabel(r"Equity index $E_c$ (median)")
for ax in axes:
    ax.set_xlabel("PISA cycle")
    ax.set_xticks([2003, 2009, 2015, 2022])
    ax.grid(alpha=0.9)
handles, lbls = axes[0].get_legend_handles_labels()
fig.legend(handles, lbls, fontsize=7, ncol=4, loc="lower center",
           frameon=False, columnspacing=1.4)
plt.tight_layout(rect=[0, 0.07, 1, 1])
panel_labels(fig, axes)
plt.savefig(f"{FIG_DIR}/regime_trajectories.pdf")
plt.show()

# %% [markdown]
# ### Numbers quoted in the paper

# %%
for q in range(4):
    members = [c for c in balanced if qcl.get(c) == q]
    ms = m_wide.loc[members, YEARS].median()
    es = e_wide.loc[members, YEARS].median()
    print(f"cluster {q+1} (n_bal={len(members)}): "
          f"score 2003->2022 {ms[2022]-ms[2003]:+.1f}, "
          f"2003->2025 {ms[2025]-ms[2003]:+.1f}, "
          f"2018->2022 {ms[2022]-ms[2018]:+.1f}, "
          f"2022->2025 {ms[2025]-ms[2022]:+.1f}; "
          f"E 2003->2025 {es[2025]-es[2003]:+.4f}, "
          f"2018->2022 {es[2022]-es[2018]:+.4f}, "
          f"2022->2025 {es[2025]-es[2022]:+.4f}")

# Catch-up of the low-performance regimes, quoted in the text from the
# composition-free paired-step statistic (all systems with a 2022
# regime, chained to 2018):
for q in (1, 2):
    members = qcl.index[qcl == q].tolist()
    ch, npm = chained_median(m_wide, members)
    print(f"cluster {q+1}: cumulative paired-step score change "
          f"2003->2018 {ch[2018]-ch[2003]:+.1f} "
          f"(pairs/step {[npm[y] for y in YEARS[1:]]})")
