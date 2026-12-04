# %% [markdown]
# # 07 — Subgroup-specific trajectories and the largest movers
#
# We extend the trajectory analysis of notebook 06 to four
# subpopulations (native, immigrant, public-school, private-school
# students) and compute per-country movement metrics that summarise
# how far each system has travelled in $(\text{mean score},\,E_c)$
# space across two decades.
#
# Two methodological points before the analysis. First, subgroup
# samples are smaller than the full panel, so part of any apparent
# trajectory motion is sampling variability rather than real change.
# We therefore report path length both in raw units and **scaled by
# the BRR uncertainty** of the subgroup estimates, so that movement
# above the noise floor is identified cleanly. Second, we separate the
# motion into a score-axis component and an equity-axis component, so
# that we can tell which of the two has changed for each country.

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

YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]
SUBGROUPS = ["female", "male", "native", "immigrant", "public", "private"]
RANDOM_STATE = 0
PALETTE = CLUSTER_COLORS  # shared palette across Figs 2, 4 and 6

# %% [markdown]
# ## 7.1  Build per-subgroup panels
#
# For each subgroup we pivot the cached `equity_{subgroup}_{year}.csv`
# tables into wide score and equity matrices, plus their BRR standard
# errors, and restrict to the balanced panel of countries observed in
# all eight cycles for that subgroup. The balanced panels range from
# 26 (private) to 36 (all/native).

# %%
def load_panel(subgroup):
    parts = []
    for y in YEARS:
        t = pd.read_csv(f"{DATA_DIR}/equity_{subgroup}_{y}.csv")
        parts.append(t[["country", "year",
                        "mean_score", "mean_score_se",
                        "equity_index", "equity_se"]])
    long = pd.concat(parts, ignore_index=True)
    return {
        "m":   long.pivot(index="country", columns="year", values="mean_score"),
        "e":   long.pivot(index="country", columns="year", values="equity_index"),
        "mse": long.pivot(index="country", columns="year", values="mean_score_se"),
        "ese": long.pivot(index="country", columns="year", values="equity_se"),
    }


panels = {s: load_panel(s) for s in SUBGROUPS}
balanced = {s: panels[s]["m"].dropna().index.intersection(
                  panels[s]["e"].dropna().index)
            for s in SUBGROUPS}


def _extended_set(P, balanced_idx, years, min_cycles=3, require_year=2022):
    """Countries with at least min_cycles cycles, including require_year,
    but not in the balanced panel. These are plotted as context but not
    fed to k-means."""
    have = P["m"].notna() & P["e"].notna()
    n = have.sum(axis=1)
    last = have[require_year] if require_year in have.columns else False
    keep = (n >= min_cycles) & last & ~have.index.isin(balanced_idx)
    return have.index[keep]


extended = {s: _extended_set(panels[s], balanced[s], YEARS)
            for s in SUBGROUPS}
for s in SUBGROUPS:
    print(f"  {s:>10}: balanced={len(balanced[s])}, "
          f"extended={len(extended[s])}")

# %% [markdown]
# ## 7.2  Figure 5: paired subgroup equity gaps, full BRR + PV inference
#
# For each subgroup pair and cycle we use all countries with both
# subgroups present in that cycle (after the per-country sample
# floors), not just the balanced panel: the gap
# $\Delta E_c = E_c^{g_2} - E_c^{g_1}$ is a within-country paired
# quantity, so each cycle's median is an honest cross-section, and the
# Methods robustness checks confirm the trends on constant country
# sets.
#
# Point estimates use the paper's estimator throughout: histograms
# pooled over plausible values (identical to the cached tables), so
# every figure quotes the same numbers. Inference follows the
# recommended PISA design: the cross-country median is recomputed for
# each of the 80 BRR replicate weights (PV-pooled), giving the
# Fay-corrected sampling variance (k = 0.5, variance = sum/20), and
# the between-imputation variance across per-PV medians at the final
# weight is added via Rubin's rules. The same scheme gives each
# country's gap standard error -- covariance between the two subgroup
# estimates included, since both come from the same replicate -- used
# to select the largest gap movers with a noise-corrected path
# length. The computation reads the student microdata (minutes), so
# results are cached under data/.

# %%
from matplotlib.ticker import FuncFormatter
from equity import (global_score_bins, equity_index_jsd_country,
                    _within_country_escs_digit, _pv_cols, _replicate_cols,
                    subgroup as subgroup_def)

titles = {"female": "Female", "male": "Male", "native": "Native",
          "immigrant": "Immigrant", "public": "Public", "private": "Private"}
SUBGROUP_PAIRS = [("female", "male"), ("native", "immigrant"),
                  ("public", "private")]

GAP_SERIES_CSV = f"{DATA_DIR}/subgroup_gap_series.csv"
GAP_COUNTRY_CSV = f"{DATA_DIR}/subgroup_gap_countries.csv"
MIN_COUNTRY_N = {"female": 0, "male": 0, "native": 0, "immigrant": 200,
                 "public": 100, "private": 100}
K_REF, G_REF = 10, 3
FAY_DENOM = 20.0   # Fay k=0.5: BRR variance = sum of squared deviations / 20


def _equity_by_weight_pv(df, name, year, n_pvs):
    """Country-level E_c for one subgroup.

    Returns (E_pool, E_pv, countries): E_pool has shape
    (1 + 80 replicates, n_countries) with PV-pooled histograms (the
    paper's estimator; weight 0 is the final student weight), and E_pv
    has shape (n_pvs, n_countries) computed per plausible value at the
    final weight (for the Rubin between-imputation term). Score bins,
    within-country tertiles and per-country sample floors follow the
    cached-table conventions of run_all.py.
    """
    col, vals = subgroup_def(name)
    if col not in df.columns:
        return None, None, None
    pvs = _pv_cols(n_pvs)
    sub0 = df[df[col].isin(list(vals))]
    if len(sub0) < 1000:
        return None, None, None
    score_bins = global_score_bins(df, K_REF, n_pvs=n_pvs)   # shared edges
    sub = sub0.dropna(subset=["CNT", "ESCS"] + pvs)
    counts = sub.groupby("CNT").size()
    keep = counts[counts >= MIN_COUNTRY_N.get(name, 0)].index
    sub = sub[sub["CNT"].isin(keep)]
    e_idx = (sub.groupby("CNT", group_keys=False)["ESCS"]
                .transform(lambda x: pd.Series(
                    _within_country_escs_digit(x.to_numpy(), G_REF),
                    index=x.index))
                .to_numpy().astype(np.int64))
    codes, countries = pd.factorize(sub["CNT"], sort=True)
    n_c = len(countries)
    wcols = ["W_FSTUWT"] + [c for c in _replicate_cols(year)
                            if c in sub.columns]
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
    return E_pool, E_pv, countries


def _fay_rubin(stat_pool, stat_pv):
    """Estimate + SE for a scalar statistic.

    stat_pool: length 1 + 80 (final + replicates, PV-pooled histograms);
    stat_pv: length n_pvs (per plausible value, final weight). The
    estimate is the PV-pooled final-weight value; the variance is the
    Fay-corrected BRR sum over replicates plus the between-imputation
    variance across plausible values (Rubin's rules).
    """
    theta = float(stat_pool[0])
    U = float(((stat_pool[1:] - stat_pool[0]) ** 2).sum()) / FAY_DENOM
    M = len(stat_pv)
    B = float(np.var(stat_pv, ddof=1)) if M > 1 else 0.0
    return theta, float(np.sqrt(U + (1 + 1 / M) * B))


if not (os.path.exists(GAP_SERIES_CSV) and os.path.exists(GAP_COUNTRY_CSV)):
    series_rows, country_rows = [], []
    for year in YEARS:
        dfy = pd.read_csv(f"{DATA_DIR}/df{year}.csv", low_memory=False)
        n_pvs = 5 if year < 2015 else 10
        Es = {s: _equity_by_weight_pv(dfy, s, year, n_pvs)
              for s in SUBGROUPS}
        for g1, g2 in SUBGROUP_PAIRS:
            P1, V1, c1 = Es[g1]
            P2, V2, c2 = Es[g2]
            if P1 is None or P2 is None:
                continue
            common = c1.intersection(c2)
            i1, i2 = c1.get_indexer(common), c2.get_indexer(common)
            D_pool = P2[:, i2] - P1[:, i1]      # (1 + 80, countries)
            D_pv = V2[:, i2] - V1[:, i1]        # (n_pvs, countries)
            med, med_se = _fay_rubin(np.nanmedian(D_pool, axis=1),
                                     np.nanmedian(D_pv, axis=1))
            gaps_pt = D_pool[0]
            series_rows.append({
                "pair": f"{g1}_vs_{g2}", "year": year,
                "n": int(np.isfinite(gaps_pt).sum()),
                "median_gap": med, "se": med_se,
                "frac_pos": float((gaps_pt > 0).mean()),
            })
            for ci, cnt in enumerate(common):
                th, se = _fay_rubin(D_pool[:, ci], D_pv[:, ci])
                country_rows.append({
                    "pair": f"{g1}_vs_{g2}", "year": year,
                    "country": cnt, "gap": th, "gap_se": se,
                })
        print(f"[{year}] paired-gap BRR tables done")
    pd.DataFrame(series_rows).to_csv(GAP_SERIES_CSV, index=False)
    pd.DataFrame(country_rows).to_csv(GAP_COUNTRY_CSV, index=False)

gap_series = pd.read_csv(GAP_SERIES_CSV)
gap_countries = pd.read_csv(GAP_COUNTRY_CSV)

# %% [markdown]
# ### Figure 5: median gap per cycle with the largest gap movers

# %%
MOVER_COLORS = [MAPEQ_COLORS[1], MAPEQ_COLORS[12], MAPEQ_COLORS[6],
                MAPEQ_COLORS[3]]
N_MOVERS = 4


def _spread_labels(ax, items, frac=0.085):
    """Nudge endpoint labels apart vertically. items: [(y, text, color)]."""
    lo, hi = ax.get_ylim()
    sep = frac * (hi - lo)
    items = sorted(items)
    ys = [items[0][0]]
    for y, *_ in items[1:]:
        ys.append(max(y, ys[-1] + sep))
    # keep the stack inside the axes: shift it down if it overflows
    over = ys[-1] - (hi - 0.6 * sep)
    if over > 0:
        ys = [y - over for y in ys]
    for y, (y0, txt, col) in zip(ys, items):
        ax.text(YEARS[-1] + 0.4, y, txt, fontsize=6, color=col, va="center")


fig, axes = plt.subplots(1, 3, figsize=figsize(1.0, 2.9))
for ax, (g1, g2) in zip(axes, SUBGROUP_PAIRS):
    key = f"{g1}_vs_{g2}"
    ser = gap_series[gap_series.pair == key].set_index("year").sort_index()
    gc = gap_countries[gap_countries.pair == key]
    G = gc.pivot(index="country", columns="year", values="gap")
    GSE = gc.pivot(index="country", columns="year", values="gap_se")
    G = G.reindex(columns=YEARS)
    GSE = GSE.reindex(columns=YEARS)

    # largest gap movers: noise-corrected net change between the first
    # and last observed cycle, >= 4 cycles. Net change (rather than
    # total variation) favours sustained drifts over cycle-to-cycle
    # oscillation, which for these small paired samples is mostly noise.
    net = {}
    for c in G.index[G.notna().sum(axis=1) >= 4]:
        row = G.loc[c].dropna()
        d = float(row.iloc[-1] - row.iloc[0])
        se2 = float(GSE.loc[c, row.index[0]] ** 2
                    + GSE.loc[c, row.index[-1]] ** 2)
        net[c] = np.sqrt(max(d ** 2 - se2, 0))
    movers = pd.Series(net).nlargest(N_MOVERS)

    ax.axhline(0, color="0.35", lw=0.8)
    ax.fill_between(ser.index, ser.median_gap - 1.96 * ser.se,
                    ser.median_gap + 1.96 * ser.se,
                    color="0.3", alpha=0.18, linewidth=0)
    ax.plot(ser.index, ser.median_gap, color="0.2", lw=1.6, marker="o",
            markersize=3, zorder=5)
    items = []
    for (c, _), col in zip(movers.items(), MOVER_COLORS):
        vals = G.loc[c].to_numpy(float)
        ax.plot(YEARS, vals, color=col, lw=0.8, alpha=0.7,
                ls=(0, (3, 1.5)), zorder=2)
        last = G.loc[c].dropna()
        items.append((float(last.iloc[-1]), c, col))
    ax.set_xlabel("PISA cycle")
    ax.set_xticks([2003, 2009, 2015, 2022])
    ax.set_xlim(2001.5, 2028.5)   # room for endpoint labels after 2025
    ax.grid(alpha=0.9)
    ax.set_title(f"{titles[g1]} vs.\ {titles[g2].lower()} "
                 f"($n$={int(ser.n.min())}\u2013{int(ser.n.max())})",
                 fontsize=8.5)
    _spread_labels(ax, items)
    ax.text(0.03, 0.96, f"{titles[g2].lower()} more equitable",
            transform=ax.transAxes, fontsize=6.5, color="0.45",
            ha="left", va="top")
    ax.text(0.03, 0.04, f"{titles[g1].lower()} more equitable",
            transform=ax.transAxes, fontsize=6.5, color="0.45",
            ha="left", va="bottom")
axes[0].set_ylabel(r"Paired gap $\Delta E_c$")
plt.tight_layout()
panel_labels(fig, axes)
plt.savefig(f"{FIG_DIR}/subgroup_trajectories.pdf")
plt.show()

# %% [markdown]
# ### Per-cycle paired-gap statistics quoted in the paper

# %%
for (g1, g2) in SUBGROUP_PAIRS:
    key = f"{g1}_vs_{g2}"
    ser = gap_series[gap_series.pair == key].set_index("year").sort_index()
    print(f"\n{g1} vs {g2}")
    print("  n per cycle:", ser.n.to_dict())
    print("  median gap :", ser.median_gap.round(4).to_dict())
    print("  1.96*se    :", (1.96 * ser.se).round(4).to_dict())
    print("  frac gap>0 :", ser.frac_pos.round(2).to_dict())

# IQR variability numbers quoted in the text (balanced panels)
for (g1, g2) in SUBGROUP_PAIRS:
    common = balanced[g1].intersection(balanced[g2])
    iqr1 = (panels[g1]["e"].loc[common, YEARS].quantile(0.75)
            - panels[g1]["e"].loc[common, YEARS].quantile(0.25)).mean()
    iqr2 = (panels[g2]["e"].loc[common, YEARS].quantile(0.75)
            - panels[g2]["e"].loc[common, YEARS].quantile(0.25)).mean()
    print(f"mean IQR: {g1}={iqr1:.4f}  {g2}={iqr2:.4f}")

# %% [markdown]
# ## 7.4  Movement metrics
#
# For each country and each subgroup we compute, in the standardised
# $(m, E_c)$ space (so that the two axes carry equal weight),
#
# * **path length** $L = \sum_t \|z_{t+1}-z_t\|$, the total
#   distance travelled across the eight cycles;
# * **mean speed per year** $L/(t_7-t_1)$;
# * **maximum step** $\max_t\|z_{t+1}-z_t\|$, identifying the largest
#   single-cycle change;
# * **net displacement** $\|z_7-z_1\|$, the straight-line distance
#   between the first and last cycle;
# * **tortuosity** $L/\|z_7-z_1\|$, $\ge1$, indicating how circuitous
#   the path is.
#
# In addition, we report the BRR-scaled signal-to-noise path length
# $L^\star = \sum_t \|z_{t+1}-z_t\|/\sqrt{\sigma_{t+1}^2 + \sigma_t^2}$,
# where $\sigma_t$ is the BRR ellipse radius at $t$. $L^\star\gg
# T-1$ is genuine motion; $L^\star\sim T-1$ is at the noise floor.

# %%
def compute_movement(P, idx):
    # Per-subgroup standardiser over the balanced set's country-cycle
    # values (as for the full panel in notebook 06)
    mv = P["m"].loc[idx, YEARS].values; ev = P["e"].loc[idx, YEARS].values
    m_mean, m_sd = np.nanmean(mv), np.nanstd(mv)
    e_mean, e_sd = np.nanmean(ev), np.nanstd(ev)
    rows = []
    span_years = YEARS[-1] - YEARS[0]
    for c in idx:
        m = P["m"].loc[c, YEARS].values
        e = P["e"].loc[c, YEARS].values
        mse = P["mse"].loc[c, YEARS].values
        ese = P["ese"].loc[c, YEARS].values
        # Standardise both axes
        zm = (m - m_mean) / m_sd
        ze = (e - e_mean) / e_sd
        zmse = mse / m_sd
        zese = ese / e_sd
        z = np.column_stack([zm, ze])
        zse = np.column_stack([zmse, zese])
        steps = np.diff(z, axis=0)
        step_lens = np.linalg.norm(steps, axis=1)
        # BRR-scaled steps: divide each step by the joint noise of the
        # two endpoints
        step_noise = np.sqrt(np.linalg.norm(zse[:-1], axis=1) ** 2 +
                              np.linalg.norm(zse[1:], axis=1) ** 2)
        path = step_lens.sum()
        path_snr = (step_lens / np.where(step_noise > 0, step_noise, np.nan)).sum()
        net = np.linalg.norm(z[-1] - z[0])
        max_step = step_lens.max()
        # Decompose into score-axis-only and equity-axis-only motion
        rows.append({
            "country": c,
            "path_length": path,
            "mean_speed_per_year": path / span_years,
            "max_step": max_step,
            "net_displacement": net,
            "tortuosity": path / net if net > 0 else np.nan,
            "path_length_snr": path_snr,
            "score_path": np.abs(np.diff(zm)).sum(),
            "equity_path": np.abs(np.diff(ze)).sum(),
        })
    return pd.DataFrame(rows)


movement = {s: compute_movement(panels[s], balanced[s]) for s in SUBGROUPS}
for s in SUBGROUPS:
    movement[s].insert(0, "subgroup", s)
movement_long = pd.concat(movement.values(), ignore_index=True)
movement_long.to_csv(f"{DATA_DIR}/trajectory_movement.csv", index=False)
movement_long.head()

# %% [markdown]
# ## 7.5  Are subgroup trajectories more transformed than baseline?
#
# Per-subgroup mean path length, with the all-students baseline for
# reference. We expect the immigrant and (to a lesser extent) the
# private-school panels to move more, both because real composition
# changes are larger there and because the underlying samples are
# smaller and so noisier.

# %%
all_panel = load_panel("all")
all_balanced = all_panel["m"].dropna().index.intersection(
    all_panel["e"].dropna().index
)
all_move = compute_movement(all_panel, all_balanced)
all_move["subgroup"] = "all"

agg = (
    pd.concat([movement_long, all_move], ignore_index=True)
      .groupby("subgroup")[["path_length", "max_step", "path_length_snr"]]
      .median()
      .reindex(["all", "female", "male", "native", "immigrant",
                "public", "private"])
)
print(agg.round(3))

# %% [markdown]
# ## 7.6  Largest-movers table
#
# For each subgroup, the ten countries with the largest BRR-scaled
# path length. These are the systems whose trajectory in
# $(\text{mean score}, E_c)$ space has changed the most relative to
# the noise floor.

# %%
def top_movers(s, k=10):
    return (
        movement[s]
        .sort_values("path_length_snr", ascending=False)
        .head(k)[["country", "path_length", "path_length_snr",
                  "max_step", "net_displacement",
                  "score_path", "equity_path"]]
        .round(3)
        .reset_index(drop=True)
    )


for s in SUBGROUPS:
    print(f"\n=== {s} ===")
    print(top_movers(s).to_string(index=False))

# %% [markdown]
# ### Movers table for the paper (Supplementary Table 2)
#
# The top-8 movers per subgroup by raw standardised path length
# (score + equity components), written as LaTeX rows to
# data/movers_table.tex and \input by the supplement. Cell format:
# country code, then score-path/equity-path in standardised units.

# %%
NTOP_TABLE = 8
rows = []
for s in SUBGROUPS:
    top = (movement[s]
           .assign(_t=lambda d: d.score_path + d.equity_path)
           .sort_values("_t", ascending=False)
           .head(NTOP_TABLE).reset_index(drop=True))
    cells = [f"{r.country} {r.score_path:.1f}/{r.equity_path:.1f}"
             for r in top.itertuples()]
    rows.append(f"{titles[s]} & " + " & ".join(cells) + " \\\\")
header = (
    "\\begin{tabular}{l cccccccc}\n\\hline\n"
    "Subgroup & \\multicolumn{8}{c}"
    "{Rank 1--8: country, score/equity path} \\\\\n\\hline\n"
)
footer = "\\hline\n\\end{tabular}\n"
with open(f"{DATA_DIR}/movers_table.tex", "w") as fh:
    fh.write(header + "\n".join(rows) + "\n" + footer)
print("\n".join(rows))

# %% [markdown]
# ## 7.7  Movement bar plot
#
# Top-15 movers for each subgroup, with the score-axis vs equity-axis
# decomposition shown as a stacked bar.

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=False)
for ax, s in zip(axes.ravel(), SUBGROUPS):
    # Total visual bar length = score-axis motion + equity-axis motion.
    # Sort by this total descending so the largest mover appears on top
    # and the bars decrease monotonically down the panel.
    top = (
        movement[s]
        .assign(_total=lambda d: d["score_path"] + d["equity_path"])
        .sort_values("_total", ascending=False)
        .head(15)
    )
    y = np.arange(len(top))
    ax.barh(y, top["score_path"], color=MAPEQ_COLORS[12],
            label="Score-axis motion")
    ax.barh(y, top["equity_path"], left=top["score_path"],
            color=MAPEQ_COLORS[1], label="Equity-axis motion")
    ax.set_yticks(y); ax.set_yticklabels(top["country"])
    ax.invert_yaxis()
    ax.set_title(f"{titles[s]} — 15 largest movers")
    ax.set_xlabel("Cumulative trajectory length (standardised)")
    if ax is axes[0, 0]:
        ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()

# %% [markdown]
# ## 7.7b  Largest movers per subgroup (diagnostic)
#
# For each subgroup, the eight countries with the longest standardised
# trajectory (score-axis + equity-axis path length), shown as diverging
# horizontal bars: the score component to the left and the equity
# component to the right of a central line. The equity component
# generally dominates.

# %%
import matplotlib.patches as mpatches

NTOP = 8
C_SCORE = MAPEQ_COLORS[1]    # orange
C_EQ = MAPEQ_COLORS[12]      # teal
fig, axes = plt.subplots(2, 3, figsize=figsize(1.0, 1.15), sharex=False)
for ax, s in zip(axes.ravel(), SUBGROUPS):
    top = (movement[s]
           .assign(_t=lambda d: d.score_path + d.equity_path)
           .sort_values("_t", ascending=False)
           .head(NTOP).reset_index(drop=True))
    y = np.arange(len(top))
    ax.barh(y, -top.score_path, color=C_SCORE, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.barh(y, top.equity_path, color=C_EQ, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(top.country, fontsize=7)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    ax.set_title(titles[s], fontsize=9)
    ax.grid(alpha=0.3, axis="x")
for ax in axes[-1, :]:
    ax.set_xlabel("standardised path length")
axes[0, 0].legend(handles=[mpatches.Patch(color=C_SCORE, label="score"),
                           mpatches.Patch(color=C_EQ, label=r"$E_c$")],
                  loc="lower right", fontsize=7, framealpha=0.9)
plt.tight_layout()
# Diagnostic only (dropped from the paper; the mover names are
# quoted in the text and the ranking is checked below); not saved.
plt.show()

# %% [markdown]
# ### Noise-corrected robustness of the subgroup movers (Methods)
#
# Same check as in notebook 06: shrink every per-axis step by its
# joint BRR uncertainty and verify that the top-8 rankings of the
# movers figure and the equity-dominance claim survive.

# %%
for s in SUBGROUPS:
    P, idx = panels[s], balanced[s]
    m_sd = np.nanstd(P["m"].loc[idx, YEARS].values)
    e_sd = np.nanstd(P["e"].loc[idx, YEARS].values)
    rows = {}
    for c in idx:
        dm = np.diff(P["m"].loc[c, YEARS]) / m_sd
        de = np.diff(P["e"].loc[c, YEARS]) / e_sd
        nm2 = (P["mse"].loc[c, YEARS].values / m_sd) ** 2
        ne2 = (P["ese"].loc[c, YEARS].values / e_sd) ** 2
        rows[c] = {
            "s": np.sqrt(np.maximum(dm**2 - (nm2[:-1] + nm2[1:]), 0)).sum(),
            "e": np.sqrt(np.maximum(de**2 - (ne2[:-1] + ne2[1:]), 0)).sum(),
        }
    d = pd.DataFrame(rows).T
    d["tot"] = d.s + d.e
    top_raw = (movement[s].assign(_t=lambda x: x.score_path + x.equity_path)
               .sort_values("_t", ascending=False).head(NTOP).country.tolist())
    top_corr = d["tot"].nlargest(NTOP).index.tolist()
    print(f"{s:>10}: top-{NTOP} overlap "
          f"{len(set(top_raw) & set(top_corr))}/{NTOP}, "
          f"equity>score (corrected) in {(d.e > d.s).mean()*100:.0f}% of systems")

# %% [markdown]
# ## 7.7c  Paired-trajectory plot for the largest-moving countries
#
# Analogue of the subgroup-comparison scatter in notebook 03, but
# showing trajectories rather than single-cycle points. For each
# subgroup pair $(g_1, g_2)$ we take the union of the 15
# largest-moving countries identified in section 7.7, and plot each
# country's seven-cycle trajectory through
# $(E_c^{g_1}, E_c^{g_2})$ space. The $y=x$ reference line marks
# equal equity between the two subgroups; trajectories that move
# parallel to the line indicate country-level shifts that affect
# both subgroups; off-diagonal motion indicates that one subgroup
# evolved differently from the other within that country.

# %%
SUBGROUP_PAIRS_TS = [
    ("female",   "male"),
    ("native",   "immigrant"),
    ("public",   "private"),
]
TOP_K_PAIR = 15


def _country_color_cycle(country_list):
    palette = MAPEQ_COLORS
    return {c: palette[i % len(palette)] for i, c in enumerate(country_list)}


def _largest_movers(s, k=TOP_K_PAIR):
    return (
        movement[s]
        .assign(_total=lambda d: d["score_path"] + d["equity_path"])
        .sort_values("_total", ascending=False)
        .head(k)["country"].tolist()
    )


fig, axes = plt.subplots(1, 3, figsize=figsize(1.0, 2.857))
for ax, (g1, g2) in zip(axes, SUBGROUP_PAIRS_TS):
    top1 = _largest_movers(g1)
    top2 = _largest_movers(g2)
    union = sorted(set(top1) | set(top2))
    colors = _country_color_cycle(union)

    # Reference y = x
    pe1 = panels[g1]["e"]; pe2 = panels[g2]["e"]
    common = pe1.index.intersection(pe2.index)
    lo = min(pe1.loc[common].min().min(), pe2.loc[common].min().min())
    hi = max(pe1.loc[common].max().max(), pe2.loc[common].max().max())
    ax.plot([lo, hi], [lo, hi], ls="--", color="0.55", lw=0.8, zorder=1)

    n_drawn = 0
    for cnt in union:
        if cnt not in pe1.index or cnt not in pe2.index:
            continue
        e1 = pe1.loc[cnt, YEARS].to_numpy(dtype=float)
        e2 = pe2.loc[cnt, YEARS].to_numpy(dtype=float)
        mask = ~(np.isnan(e1) | np.isnan(e2))
        if mask.sum() < 2:
            continue
        e1m, e2m = e1[mask], e2[mask]
        col = colors[cnt]
        ax.plot(e1m, e2m, color=col, lw=1.0, alpha=0.75, zorder=2)
        # Hollow circle at first cycle, arrow at the last
        ax.scatter([e1m[0]], [e2m[0]], s=22, facecolor="white",
                   edgecolor=col, linewidths=1.0, zorder=3)
        ax.annotate(
            "", xy=(e1m[-1], e2m[-1]), xytext=(e1m[-2], e2m[-2]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3",
                            color=col, lw=1.0, mutation_scale=10),
            zorder=4,
        )
        ax.text(e1m[-1], e2m[-1], "  " + cnt, fontsize=7, color=col,
                ha="left", va="center", zorder=5)
        n_drawn += 1

    ax.set_xlabel(f"$E_c$ — {titles[g1]}")
    ax.set_ylabel(f"$E_c$ — {titles[g2]}")
    ax.set_title(f"{titles[g1]} vs.\\ {titles[g2]}  ($n={n_drawn}$)")
    ax.grid(alpha=0.9)

plt.tight_layout()
# Diagnostic only (dropped from the paper in favour of the dashed
# gap movers in Figure 5); not saved to figs/paper.
plt.show()

# %% [markdown]
# ## 7.8  Country-by-subgroup heatmap of BRR-scaled motion
#
# A compact alternative visualisation: each row is a country, each
# column a subgroup, the cell encodes the BRR-scaled path length so
# that comparable values across subgroups indicate genuine motion
# above the noise floor.

# %%
heat = (
    movement_long.pivot(index="country", columns="subgroup",
                        values="path_length_snr")
)
heat = heat.reindex(columns=SUBGROUPS)
heat = heat.dropna(how="all").sort_values(by=SUBGROUPS, ascending=False)
top_n = 25
heat_top = heat.head(top_n)

fig, ax = plt.subplots(figsize=(7, 8))
im = ax.imshow(heat_top.values, aspect="auto", cmap="viridis")
ax.set_xticks(range(len(SUBGROUPS)))
ax.set_xticklabels(SUBGROUPS, rotation=30)
ax.set_yticks(range(len(heat_top.index)))
ax.set_yticklabels(heat_top.index)
ax.set_title(f"BRR-scaled trajectory length, top {top_n} countries")
plt.colorbar(im, ax=ax, label=r"$L^\star$")
plt.tight_layout()
# Diagnostic only (not a paper figure); not saved to figs/paper.
plt.show()
