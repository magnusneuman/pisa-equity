# ---------------------------------------------------------------------------
# Robustness of the temporal and subgroup results to the SES measure.
#
# ESCS is a composite of three components: highest parental occupation
# (HISEI), highest parental education in years (PARED; PAREDINT from
# 2018) and home possessions (HOMEPOS). The HOMEPOS item list is revised
# from cycle to cycle, so ESCS-based trends can move because the
# measure changes, not because schools do. This notebook recomputes
# E_c with each component in place of ESCS, for all eight cycles
# 2003--2025, and compares:
#   1. per-cycle E_c (Fay BRR + Rubin SEs) and cycle-to-cycle changes,
#      overall and by 2022 regime;
#   2. the within-country SES--score correlation per cycle;
#   3. the three subgroup asymmetries (gender, immigrant, sector) per
#      cycle, with the same per-country floors as the main analysis.
#
# All comparisons use one complete-case sample per cycle (students with
# ESCS and all three components), so the SES measures are compared on
# the same students. Ties in the discrete components (PARED, HISEI) are
# broken at random so that within-country tertiles have equal mass;
# point estimates are averaged over N_DRAWS random tie-breaks, so no
# reported value depends on a single draw.
#
# Run from the project root (about 20 minutes, cached afterwards):
#   python notebooks/09_ses_components.py
# Writes data/ses_components_equity.csv, data/ses_components_corr.csv
# and data/ses_components_subgroups.csv.
# ---------------------------------------------------------------------------
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
from equity import batch_equity_table, equity_table_with_brr, global_score_bins

DATA = "../data"
YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]
SES_VARS = ["ESCS", "HISEI", "PARED", "HOMEPOS"]
K, G = 10, 3
MIN_N = {"immigrant": 200, "public": 100, "private": 100}
PAIRS = {  # (column, group1 values, group2 values, floor-bearing groups)
    "gender": ("GENDER", (1,), (2,)),             # male - female
    "immigrant": ("IMMIG", (1,), (2, 3)),         # immigrant - native
    "sector": ("SCHOOL_TYPE", (1,), (2,)),        # private - public
}
N_DRAWS = 10                      # random tie-breaks averaged per estimate
TIED = ("HISEI", "PARED")         # discrete measures that need tie-breaks


def n_pvs(year: int) -> int:
    return 5 if year < 2015 else 10


def load(year: int) -> pd.DataFrame:
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs(year) + 1)]
    df = pd.read_csv(f"{DATA}/df{year}.csv", low_memory=False)
    df = df.dropna(subset=["CNT", "W_FSTUWT"] + SES_VARS + pvs)
    return df


def with_ses(df: pd.DataFrame, var: str, year: int, draw: int = 0) -> pd.DataFrame:
    """Copy of ``df`` whose ESCS column holds ``var`` with random tie-breaks.

    The jitter is seeded by (year, measure, draw), so every section of
    the notebook sees the same draws whatever caches exist.
    """
    d = df.copy()
    rng = np.random.default_rng([year, SES_VARS.index(var), draw])
    jitter = rng.uniform(0, 1e-6, len(d)) * d[var].std()
    d["ESCS"] = d[var] + jitter
    return d


def draws(var: str) -> range:
    return range(N_DRAWS if var in TIED else 1)


# %% [markdown]
# ## 1. E_c per SES measure, with BRR standard errors

# %%
eq_path = f"{DATA}/ses_components_equity.csv"
corr_path = f"{DATA}/ses_components_corr_pv.csv"
if os.path.exists(eq_path):
    eq = pd.read_csv(eq_path)
else:
    eq_rows = []
    for year in YEARS:
        df = load(year)
        bins = global_score_bins(df, K, n_pvs=n_pvs(year))
        for var in SES_VARS:
            # Standard errors from the first draw; the point estimate is
            # the mean over all tie-break draws.
            tab = equity_table_with_brr(
                with_ses(df, var, year), year=year, n_score_bins=K,
                n_escs_groups=G, n_pvs=n_pvs(year), score_bins=bins,
            )
            if var in TIED:
                pt = pd.concat(
                    [batch_equity_table(with_ses(df, var, year, k), bins, G,
                                        n_pvs=n_pvs(year)) for k in draws(var)],
                    axis=1).mean(axis=1)
                tab["equity_index"] = tab["country"].map(pt)
            tab["year"], tab["ses"] = year, var
            eq_rows.append(tab)
        print(f"[{year}] n={len(df):,} done", flush=True)
    eq = pd.concat(eq_rows, ignore_index=True)
    eq.to_csv(eq_path, index=False)


def wcorr(x, s, w):
    mx, ms = np.average(x, weights=w), np.average(s, weights=w)
    cov = np.average((x - mx) * (s - ms), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w)
                         * np.average((s - ms) ** 2, weights=w))


# Within-country weighted SES--score correlation, computed for each
# plausible value and averaged (the usual way to combine PVs).
if os.path.exists(corr_path):
    corr = pd.read_csv(corr_path)
else:
    corr_rows = []
    for year in YEARS:
        df = load(year)
        pvs = [f"PV{i}MATH" for i in range(1, n_pvs(year) + 1)]
        for cnt, g in df.groupby("CNT"):
            w = g["W_FSTUWT"].to_numpy()
            for var in SES_VARS:
                x = g[var].to_numpy()
                r = np.mean([wcorr(x, g[pv].to_numpy(), w) for pv in pvs])
                corr_rows.append({"country": cnt, "year": year, "ses": var, "r": r})
        print(f"[{year}] correlations done", flush=True)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(corr_path, index=False)

# %% [markdown]
# ## 2. Cycle-to-cycle changes per SES measure
#
# For each step we report the share of systems whose E_c rises, the
# number of significant rises and falls (|z| > 1.96 with both cycles'
# SEs), the median change and the median relative change in the mean
# divergence 1 - E_c.

# %%
clusters = (pd.read_csv(f"{DATA}/equity_scatter_clusters_2022.csv", index_col=0)
            .iloc[:, 0] + 1)
E = eq.pivot_table(index=["ses", "country"], columns="year", values="equity_index")
S = eq.pivot_table(index=["ses", "country"], columns="year", values="equity_se")

rows = []
for var in SES_VARS:
    e, s = E.loc[var], S.loc[var]
    for a, b in list(zip(YEARS[:-1], YEARS[1:])) + [(2018, 2025)]:
        idx = e[[a, b]].dropna().index
        dE = e.loc[idx, b] - e.loc[idx, a]
        z = dE / np.sqrt(s.loc[idx, a] ** 2 + s.loc[idx, b] ** 2)
        rel = -dE / (1 - e.loc[idx, a])
        c4 = idx[clusters.reindex(idx) == 4]
        rows.append({
            "ses": var, "step": f"{a}-{b}", "n": len(idx),
            "rises": (dE > 0).mean(), "sig_rise": int((z > 1.96).sum()),
            "sig_fall": int((z < -1.96).sum()), "median_dE": dE.median(),
            "median_rel_div": rel.median(),
            "cl4_rises": (dE.loc[c4] > 0).mean() if len(c4) else np.nan,
            "p": wilcoxon(dE).pvalue if len(idx) > 5 else np.nan,
        })
steps = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print(steps.round(4).to_string(index=False))

# %% [markdown]
# ## 3. Balanced-panel median E_c per cycle, and SES--score correlations

# %%
bal = {var: E.loc[var].dropna().index for var in SES_VARS}
panel = pd.DataFrame({var: E.loc[var].loc[bal[var]].median() for var in SES_VARS})
panel.loc["n systems"] = [len(bal[v]) for v in SES_VARS]
print("Balanced-panel median E_c:\n", panel.round(4).to_string())
R = corr.pivot_table(index="ses", columns="year", values="r", aggfunc="median")
print("\nMedian within-country SES-score correlation:\n", R.round(3).to_string())

# %% [markdown]
# ## 4. Subgroup asymmetries per SES measure and cycle (point estimates)

# %%
sub_path = f"{DATA}/ses_components_subgroups.csv"
if os.path.exists(sub_path):
    subs = pd.read_csv(sub_path)
else:
    sub_rows = []
    for year in YEARS:
        df = load(year)
        bins = global_score_bins(df, K, n_pvs=n_pvs(year))   # shared edges
        for var in SES_VARS:
            ds = [with_ses(df, var, year, k) for k in draws(var)]
            for pair, (col, v1, v2) in PAIRS.items():
                vals = {}
                for label, v in (("g1", v1), ("g2", v2)):
                    pool = df[df[col].isin(v)]
                    if len(pool) < 1000:
                        break
                    e = pd.concat(
                        [batch_equity_table(d, bins, G, weight_col="W_FSTUWT",
                                            n_pvs=n_pvs(year), subgroup_col=col,
                                            subgroup_values=v) for d in ds],
                        axis=1).mean(axis=1)
                    n = pool.groupby("CNT").size()
                    floor = {"immigrant": MIN_N["immigrant"] if label == "g2" else 0,
                             "sector": MIN_N["public"]}.get(pair, 0)
                    vals[label] = e[e.index.isin(n[n >= floor].index)]
                if len(vals) < 2:
                    continue
                gap = (vals["g2"] - vals["g1"]).dropna()
                sub_rows.append({
                    "year": year, "ses": var, "pair": pair, "n": len(gap),
                    "frac_pos": (gap > 0).mean(), "median_gap": gap.median(),
                    "p": wilcoxon(gap).pvalue if len(gap) > 5 else np.nan,
                })
        print(f"[{year}] subgroups done", flush=True)
    subs = pd.DataFrame(sub_rows)
    subs.to_csv(sub_path, index=False)

for pair in PAIRS:
    t = subs[subs.pair == pair].pivot_table(index="year", columns="ses",
                                            values=["frac_pos", "median_gap"])
    print(f"\n{pair} (gap = group2 - group1; positive = group2 more equitable):")
    print(t.round(4).to_string())

# %% [markdown]
# ## 5. Methods figure: E_c trends and SES-score correlations by SES measure
#
# (a) Typical system's mean divergence 1 - E_c per cycle: each
# balanced-panel system is indexed to its own 2003--2018 average (= 100)
# and the median across systems is plotted, so the line follows the
# per-system changes that the tests in section 2 use. (b) Median within-country correlation between each
# SES measure and the maths score. ESCS, the composite, is the black
# reference line; the three components carry validated categorical hues.

# %%
import matplotlib.pyplot as plt
from plot_style import apply_style, figsize, panel_labels
apply_style()

SES_STYLE = {  # colour, line width, label
    "ESCS":    ("#1a1a19", 2.0, "ESCS (composite)"),
    "HISEI":   ("#2a78d6", 1.4, "Parental occupation"),
    "PARED":   ("#eb6834", 1.4, "Parental education"),
    "HOMEPOS": ("#1baf7a", 1.4, "Home possessions"),
}
div_idx = {}
for var in SES_VARS:
    d = 1 - E.loc[var].loc[bal[var]]
    base = d[[y for y in YEARS if y <= 2018]].mean(axis=1)
    div_idx[var] = (100 * d.div(base, axis=0)).median()
div_idx = pd.DataFrame(div_idx)
div_idx.index = div_idx.index.astype(int)

fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 2.4), sharex=True)
for ax, data, ylab in [
        (axes[0], div_idx, "Mean divergence $1-E_c$\n(own 2003--2018 average = 100)"),
        (axes[1], R.T, "SES--score correlation\n(median within country)")]:
    ax.axvspan(2018, 2022, color="0.92", zorder=0, lw=0)
    ends = []
    for var, (col, lw, lab) in SES_STYLE.items():
        ys = data[var].reindex(YEARS).to_numpy(float)
        ax.plot(YEARS, ys, color=col, lw=lw, marker="o", markersize=3.5,
                label=lab, zorder=3)
        ends.append((ys[-1], lab, col))
    # direct labels at the line ends, nudged apart vertically
    lo, hi = ax.get_ylim(); sep = 0.08 * (hi - lo)
    ends.sort(); placed = []
    for y, lab, col in ends:
        y = max(y, placed[-1] + sep) if placed else y
        placed.append(y)
        ax.text(2025.8, y, lab.split(" (")[0], fontsize=6.5, color="0.25",
                va="center")
    ax.set_ylabel(ylab)
    ax.set_xticks(YEARS)
    ax.set_xticklabels([str(y) for y in YEARS], rotation=45, ha="right")
    ax.set_xlim(2002, 2031)
    ax.grid(alpha=0.9)
axes[0].text(2020, axes[0].get_ylim()[0], "COVID-19\n", ha="center",
             va="bottom", fontsize=6, color="0.4")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           fontsize=7)
plt.tight_layout(rect=[0, 0.08, 1, 1])
panel_labels(fig, axes)
plt.savefig("../figs/paper/ses_components.pdf")

# %%
# Everything below reads the parsed microdata. Without it, stop here.
if not os.path.exists(f"{DATA}/df2022.csv"):
    print("Fig. 6 done. No microdata in data/, so the remaining sections are skipped.")
    sys.exit(0)
plt.show()
print(div_idx.round(1).to_string())

# %% [markdown]
# ## 6. The OECD's 2025 headline: did advantaged students fall furthest?
#
# PISA 2025 Results (Volume I) reports that socio-economic gaps narrowed
# between 2022 and 2025 because advantaged students' scores fell. We
# repeat that calculation in mathematics -- mean score change of the
# bottom and top within-country quarter -- with quarters of ESCS and of
# each component, on the complete-case sample. Country-level changes are
# averaged over the 36 OECD countries in both cycles (and over all 73
# systems), with a Wilcoxon test across countries for the gap change.

# %%
OECD = ("AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL "
        "IRL ISR ITA JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN "
        "ESP SWE CHE TUR GBR USA").split()
q_rows = []
for year in (2022, 2025):
    df = load(year)
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs(year) + 1)]
    for var in SES_VARS:
        for draw in draws(var):
            x = with_ses(df, var, year, draw)["ESCS"]
            quart = x.groupby(df["CNT"]).transform(
                lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
            for cnt, g in df.groupby("CNT"):
                for k in (0, 3):
                    gg = g[quart.loc[g.index] == k]
                    score = np.mean([np.average(gg[pv], weights=gg["W_FSTUWT"])
                                     for pv in pvs])
                    q_rows.append({"year": year, "ses": var, "country": cnt,
                                   "quarter": k, "score": score})
# average over the tie-break draws
quarters = (pd.DataFrame(q_rows)
            .groupby(["year", "ses", "country", "quarter"], as_index=False)
            ["score"].mean())
quarters.to_csv(f"{DATA}/ses_components_quarters_2022_2025.csv", index=False)
Q = quarters.pivot_table(index=["ses", "country", "quarter"], columns="year",
                         values="score").dropna()
chg = (Q[2025] - Q[2022]).unstack("quarter")
gap = {}
print("Score change 2022->2025 (mathematics), bottom and top quarter:")
for var in SES_VARS:
    c = chg.loc[var]
    for label, sub in [("OECD", c[c.index.isin(OECD)]), ("all", c)]:
        g = sub[3] - sub[0]
        gap[(var, label)] = g
        print(f"  {var:8s} {label:4s} n={len(sub):2d}: bottom {sub[0].mean():+5.1f}, "
              f"top {sub[3].mean():+5.1f}, gap change {g.mean():+5.1f} "
              f"(narrows in {(g < 0).mean():.0%}, Wilcoxon p={wilcoxon(g).pvalue:.1e})")
d = gap[("ESCS", "OECD")] - gap[("HISEI", "OECD")]
print(f"  OECD: ESCS minus HISEI gap change, median {d.median():+.1f}, "
      f"Wilcoxon p={wilcoxon(d).pvalue:.1e}")

# %% [markdown]
# ## 7. Is parental occupation reported by the same kind of student?
#
# The occupation questions changed in 2025, and fewer students have
# HISEI. If the students who report an occupation changed, the HISEI
# benchmark would sit on a shifted sample. Among students with ESCS we
# compute, per system, the weighted share without HISEI and their score
# gap to the rest, and test whether the change in that share is related
# to the change in HISEI-based E_c. We also recompute the ESCS-quarter
# gap change on all students with ESCS.

# %%
from scipy.stats import spearmanr
cov = {}
for year in (2018, 2022, 2025):
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs(year) + 1)]
    d = pd.read_csv(f"{DATA}/df{year}.csv",
                    usecols=["CNT", "W_FSTUWT", "ESCS", "HISEI"] + pvs)
    d = d.dropna(subset=["ESCS", "W_FSTUWT"] + pvs)
    d["s"] = d[pvs].mean(axis=1)
    d["nohisei"] = d["HISEI"].isna()
    rows = {}
    for cnt, g in d.groupby("CNT"):
        w = g["W_FSTUWT"]
        share = np.average(g["nohisei"], weights=w)
        gapm = np.nan
        if 0 < g["nohisei"].sum() < len(g):
            a, b = g[g["nohisei"]], g[~g["nohisei"]]
            gapm = (np.average(a["s"], weights=a["W_FSTUWT"])
                    - np.average(b["s"], weights=b["W_FSTUWT"]))
        rows[cnt] = {"share": share, "gap": gapm}
    cov[year] = pd.DataFrame(rows).T
    print(f"{year}: students with ESCS but no HISEI: median share "
          f"{cov[year]['share'].median():.1%} (max {cov[year]['share'].max():.1%}), "
          f"median score gap {cov[year]['gap'].median():+.0f}")
eh = E.loc["HISEI"]
for a, b in ((2018, 2022), (2022, 2025)):
    dsh = (cov[b]["share"] - cov[a]["share"])
    dE = (eh[b] - eh[a])
    j = pd.concat([dsh, dE], axis=1).dropna()
    rho, pval = spearmanr(j.iloc[:, 0], j.iloc[:, 1])
    lo = j[j.iloc[:, 0].abs() < 0.05]
    print(f"{a}->{b}: Spearman(change in no-HISEI share, change in HISEI E_c) "
          f"= {rho:+.2f} (p={pval:.2f}, n={len(j)}); systems whose share "
          f"changes by < 5 points: n={len(lo)}, E_c rises in "
          f"{(lo.iloc[:, 1] > 0).mean():.0%}, Wilcoxon p="
          f"{wilcoxon(lo.iloc[:, 1]).pvalue:.2f}")

# ESCS quarters on all students with ESCS (not only complete cases)
qf = {}
for year in (2022, 2025):
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs(year) + 1)]
    d = pd.read_csv(f"{DATA}/df{year}.csv",
                    usecols=["CNT", "W_FSTUWT", "ESCS"] + pvs).dropna()
    d["s"] = d[pvs].mean(axis=1)
    d["q"] = d.groupby("CNT")["ESCS"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
    qf[year] = (d[d["q"].isin([0, 3])].groupby(["CNT", "q"])
                .apply(lambda g: np.average(g["s"], weights=g["W_FSTUWT"]),
                       include_groups=False).unstack())
cf = (qf[2025] - qf[2022]).dropna()
cf = cf[cf.index.isin(OECD)]
print(f"ESCS quarters, all students with ESCS, OECD n={len(cf)}: bottom "
      f"{cf[0].mean():+.1f}, top {cf[3].mean():+.1f}, gap change "
      f"{(cf[3] - cf[0]).mean():+.1f}")
print("NB09_DONE")
