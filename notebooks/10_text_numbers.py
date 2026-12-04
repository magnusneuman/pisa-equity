# ---------------------------------------------------------------------------
# Numbers quoted in the text that no other notebook computes.
#
#   1. Regime persistence (Results, geography).
#   2. Missing ESCS: shares, score gaps and the two 2025 checks (Methods,
#      data), and how much dropping these students would inflate the
#      mean scores.
#   3. Binning checks for 2022: weighted score-bin edges, weighted
#      tertile shares, averaging E_c per plausible value (Methods).
#   4. Discretisation: mean E_c by G, and the 2012 split at G=15.
#   5. The United States among the movers, with and without 2025.
#   6. The six cluster-4 systems that move in 2025: rise in E_c with
#      ESCS and with parental occupation.
#   7. Gender asymmetry against the size of the mean gender gap (Discussion).
#   8. Regimes fitted on 2018 or 2025 instead of 2022 (Methods, regimes).
#
# Run from the project root, after run_all.py and notebooks 03 and 09:
#   python notebooks/10_text_numbers.py
# Writes data/missing_escs_{2022,2025}.csv.
# ---------------------------------------------------------------------------
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
from equity import (_within_country_escs_digit, batch_equity_table,
                    global_score_bins)

DATA = "../data"
YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]


def tab(sub: str, year: int) -> pd.DataFrame:
    return pd.read_csv(f"{DATA}/equity_{sub}_{year}.csv").set_index("country")


def pv_cols(year: int) -> list[str]:
    return [f"PV{i}MATH" for i in range(1, (5 if year < 2015 else 10) + 1)]


# %% [markdown]
# ## 1. Regime persistence

# %%
T = {y: tab("all", y)[["mean_score", "equity_index"]].dropna() for y in YEARS}
X = T[2022].to_numpy()
mu, sd = X.mean(0), X.std(0)
km = KMeans(4, n_init=50, random_state=0).fit((X - mu) / sd)
lab = pd.DataFrame({y: pd.Series(km.predict((T[y].to_numpy() - mu) / sd),
                                 index=T[y].index) for y in YEARS})
stay = n = adj = moves = 0
cen = km.cluster_centers_
for a, b in zip(YEARS[:-1], YEARS[1:]):
    j = lab[[a, b]].dropna().astype(int)
    stay += (j[a] == j[b]).sum()
    n += len(j)
    mv = j[j[a] != j[b]]
    moves += len(mv)
    # adjacent regimes share a quadrant side: they differ on one axis only
    adj += sum(((cen[x] > 0) != (cen[y] > 0)).sum() == 1
               for x, y in zip(mv[a], mv[b]))
bal = lab.dropna().astype(int)
print(f"same regime in adjacent cycles: {stay}/{n} = {stay / n:.1%}")
print(f"transitions between adjacent regimes: {adj}/{moves} = {adj / moves:.1%}")
print(f"balanced panel n={len(bal)}: 2003 as 2022 {(bal[2003] == bal[2022]).mean():.0%}, "
      f"2003 as 2025 {(bal[2003] == bal[2025]).mean():.0%}, "
      f"never leaves {(bal.nunique(axis=1) == 1).mean():.0%}")

for a, b in ((2018, 2022), (2022, 2025)):
    j = pd.concat([T[a]["mean_score"], T[b]["mean_score"]], axis=1).dropna()
    print(f"{a}->{b}: median score change {(j.iloc[:, 1] - j.iloc[:, 0]).median():+.1f} "
          f"over {len(j)} systems")
print(f"Spearman(mean score, E_c), 2022: "
      f"{spearmanr(T[2022]['mean_score'], T[2022]['equity_index'])[0]:+.2f}")

# %% [markdown]
# ## 2. Missing ESCS

# %%
miss = {}
tot = {}
for year in YEARS:
    pvs = pv_cols(year)
    d = pd.read_csv(f"{DATA}/df{year}.csv",
                    usecols=["CNT", "ESCS", "W_FSTUWT"] + pvs)
    d["s"] = d[pvs].mean(axis=1)
    d["m"] = d["ESCS"].isna()
    tot[year] = (len(d), int((~d["m"]).sum()))
    rows = {}
    for cnt, g in d.groupby("CNT"):
        w = g["W_FSTUWT"]
        full = np.average(g["s"], weights=w)
        gap = infl = np.nan
        if 0 < g["m"].sum() < len(g):
            a, b = g[g["m"]], g[~g["m"]]
            cc = np.average(b["s"], weights=b["W_FSTUWT"])
            gap = np.average(a["s"], weights=a["W_FSTUWT"]) - cc
            infl = cc - full
        elif g["m"].sum() == 0:
            infl = 0.0
        rows[cnt] = {"miss": np.average(g["m"], weights=w),
                     "score_gap_missing_minus_present": gap,
                     "inflation_if_dropped": infl}
    miss[year] = pd.DataFrame(rows).T
    miss[year].index.name = "CNT"
    print(f"{year}: students {tot[year][0]:,}, with ESCS {tot[year][1]:,} "
          f"(missing {1 - tot[year][1] / tot[year][0]:.1%} unweighted); "
          f"mean-score inflation if dropped: median "
          f"{miss[year]['inflation_if_dropped'].median():+.1f}, "
          f"max {miss[year]['inflation_if_dropped'].max():+.1f}")
print(f"analysis set (students with ESCS): {sum(v[1] for v in tot.values()):,}; "
      f"all students with plausible values: {sum(v[0] for v in tot.values()):,}")
for year in (2022, 2025):
    miss[year].to_csv(f"{DATA}/missing_escs_{year}.csv")
    m = miss[year]
    part = m[(m["miss"] > 0) & (m["miss"] < 1)]
    print(f"{year}: no ESCS at all: {list(m.index[m['miss'] == 1])}; "
          f"systems above 15% missing: {((m['miss'] > .15) & (m['miss'] < 1)).sum()}; "
          f"median score gap {part.iloc[:, 1].median():+.0f}; "
          f"USA share {m.loc['USA', 'miss']:.0%}")

e22, e25 = tab("all", 2022)["equity_index"], tab("all", 2025)["equity_index"]
c = e22.index.intersection(e25.index)
dE = e25[c] - e22[c]
keep = [k for k in c if miss[2025]["miss"].get(k, 0) <= 0.15]
print(f"2022->2025 without systems above 15% missing: n={len(keep)}, E_c rises "
      f"in {(dE[keep] > 0).mean():.0%}, Wilcoxon p={wilcoxon(dE[keep]).pvalue:.1e}")
dm = (miss[2025]["miss"].reindex(c) - miss[2022]["miss"].reindex(c)).dropna()
rho, p = spearmanr(dm, dE[dm.index])
print(f"change in missing share vs change in E_c: Spearman {rho:+.2f}, p={p:.2f}")

# %% [markdown]
# ## 3. Binning checks, 2022

# %%
pvs = pv_cols(2022)
d = pd.read_csv(f"{DATA}/df2022.csv", usecols=["CNT", "ESCS", "W_FSTUWT"] + pvs)
d = d.dropna()
edges = global_score_bins(d, 10, n_pvs=10)
ref = tab("all", 2022)

dev = []
for cnt, g in d.groupby("CNT"):
    dg = _within_country_escs_digit(g["ESCS"].to_numpy(), 3)
    w = g["W_FSTUWT"].to_numpy()
    dev += list(np.abs(np.bincount(dg, weights=w, minlength=3) / w.sum() - 1 / 3) * 100)
print(f"weighted tertile shares differ from 1/3 by median {np.median(dev):.1f} "
      f"points, at most {np.max(dev):.0f}")

sc = d[pvs].to_numpy().ravel()
ww = np.repeat(d["W_FSTUWT"].to_numpy(), len(pvs))
o = np.argsort(sc)
wed = np.interp(np.linspace(0, 1, 11), np.cumsum(ww[o]) / ww.sum(), sc[o])
wed[0], wed[-1] = edges[0], edges[-1]
ew = batch_equity_table(d, wed, 3, n_pvs=10)
print("weighted edges are lower by", np.round(edges[1:-1] - wed[1:-1], 0),
      f"points; Spearman with reference "
      f"{spearmanr(ew.reindex(ref.index), ref['equity_index'])[0]:.3f}")

per_pv = pd.concat([batch_equity_table(d, edges, 3, n_pvs=10, pv_cols=[pv])
                    for pv in pvs], axis=1).mean(axis=1)
diff = (per_pv - ref["equity_index"]).abs().median()
print(f"per-PV average vs pooled E_c: median |difference| {diff:.4f} "
      f"({diff / ref['equity_se'].median():.2f} of the median SE), Spearman "
      f"{spearmanr(per_pv.reindex(ref.index), ref['equity_index'])[0]:.4f}")

# %% [markdown]
# ## 4. Discretisation

# %%
G22 = pd.read_csv(f"{DATA}/sweep_G_2022.csv")
print("mean E_c by G, 2022:", G22.groupby("G")["equity_index"].mean().round(3).to_dict())
low = {}
for year in YEARS:
    r = tab("all", year)["equity_index"]
    g = pd.read_csv(f"{DATA}/sweep_G_{year}.csv")
    for G, t in g.groupby("G"):
        rho = spearmanr(t.set_index("country")["equity_index"].reindex(r.index), r)[0]
        if rho < low.get(G, (2, None))[0]:
            low[G] = (round(rho, 3), year)
print("lowest rank agreement with G=3, and its cycle:", low)
n12 = (pd.read_csv(f"{DATA}/df2012.csv", usecols=["CNT", "ESCS"]).dropna()
       ["CNT"].value_counts())
g12 = pd.read_csv(f"{DATA}/sweep_G_2012.csv")
g15 = g12[g12["G"] == 15].set_index("country")["equity_index"]
r12 = tab("all", 2012)["equity_index"]
big, small = n12[n12 >= n12.median()].index, n12[n12 < n12.median()].index
print(f"2012, G=15: larger samples {spearmanr(g15[big], r12[big])[0]:.2f}, "
      f"smaller samples {spearmanr(g15[small], r12[small])[0]:.2f}")

# %% [markdown]
# ## 5. The United States among the movers, with and without 2025
#
# 45% of US students have no ESCS in 2025. The mover rankings should
# not rest on that cycle.

# %%
for s in ("immigrant", "private", "male"):
    t = pd.concat([tab(s, y).assign(year=y).reset_index() for y in YEARS])
    e = t.pivot(index="country", columns="year", values="equity_index")
    m = t.pivot(index="country", columns="year", values="mean_score")
    idx = e.dropna().index.intersection(m.dropna().index)

    def rank_usa(years):
        E, M = e.loc[idx, years], m.loc[idx, years]
        ez, mz = E / np.nanstd(E.values), M / np.nanstd(M.values)
        L = ez.diff(axis=1).abs().sum(axis=1) + mz.diff(axis=1).abs().sum(axis=1)
        return int(L.rank(ascending=False)["USA"])

    print(f"{s}: USA rank {rank_usa(YEARS)} of {len(idx)} with 2025, "
          f"{rank_usa(YEARS[:-1])} without")

# %% [markdown]
# ## 6. Cluster-4 systems that move to cluster 1 in 2025

# %%
movers = lab.index[(lab[2022] == lab.loc["DEU", 2022])
                   & (lab[2025] == lab.loc["JPN", 2025])]
ses = pd.read_csv(f"{DATA}/ses_components_equity.csv")
S = ses.pivot_table(index=["ses", "country"], columns="year", values="equity_index")
out = pd.DataFrame({
    "main": e25.reindex(movers) - e22.reindex(movers),
    "ESCS": (S.loc["ESCS"][2025] - S.loc["ESCS"][2022]).reindex(movers),
    "HISEI": (S.loc["HISEI"][2025] - S.loc["HISEI"][2022]).reindex(movers),
})
print(out.round(4).to_string())

# %% [markdown]
# ## 7. Gender asymmetry and the mean gender gap, 2022

# %%
gm, gf = tab("male", 2022), tab("female", 2022)
g = pd.DataFrame({"dE": gm["equity_index"] - gf["equity_index"],
                  "gap": gm["mean_score"] - gf["mean_score"]}).dropna()
rho, p = spearmanr(g["gap"], g["dE"])
small = g["gap"].abs() < 5
print(f"male-female E_c gap vs mean score gap: Spearman {rho:+.2f}, p={p:.2f}, "
      f"n={len(g)}; systems with |gap|<5: {(g.loc[small, 'dE'] > 0).sum()} of "
      f"{small.sum()} have male E_c above female E_c")
# %% [markdown]
# ## 8. Regimes fitted on another cycle than 2022
#
# Refit the k-means (same settings) on 2018 and on 2025, match each
# solution's clusters to the 2022 clusters by centroid distance, assign
# every cycle's systems with the refitted geometry, and compare with the
# 2022-based assignment.

# %%
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler

FEAT = {y: tab("all", y)[["mean_score", "equity_index"]].dropna() for y in YEARS}


def _fit(feat):
    sc = StandardScaler().fit(feat.values)
    return sc, KMeans(4, n_init=50, random_state=0).fit(sc.transform(feat.values))


sc22, km22 = _fit(FEAT[2022])
cent22 = sc22.inverse_transform(km22.cluster_centers_)


def anchored(feat):
    """Labels for every cycle from a k-means fitted on `feat`, with the
    clusters renamed to the closest 2022 cluster (one-to-one)."""
    sc, km = _fit(feat)
    cent = sc.inverse_transform(km.cluster_centers_)
    d = ((sc22.transform(cent)[:, None, :]
          - sc22.transform(cent22)[None, :, :]) ** 2).sum(-1)
    m = dict(zip(*linear_sum_assignment(d)))
    lab = {y: pd.Series([m[i] for i in km.predict(sc.transform(FEAT[y].values))],
                        index=FEAT[y].index) for y in YEARS}
    return lab, cent[np.argsort([m[i] for i in range(4)])], np.bincount(km.labels_)


L22, _, _ = anchored(FEAT[2022])
low_eq = int(np.argmin(cent22[:, 1]))          # high-performance low-equity
hi_hi = int(np.argmax(cent22[:, 0]))           # high-performance high-equity
bal8 = sorted(set.intersection(*[set(FEAT[y].index) for y in YEARS]))
zmb = FEAT[2025].sort_values("equity_index").index[0]
print(f"lowest E_c in 2025: {zmb} "
      f"({FEAT[2025].loc[zmb].round(3).to_dict()})")
for name, feat in [("2022", FEAT[2022]), ("2018", FEAT[2018]),
                   ("2025", FEAT[2025]),
                   (f"2025 without {zmb}", FEAT[2025].drop(zmb))]:
    L, cent, sizes = anchored(feat)
    same = np.concatenate([(L[y] == L22[y]).values for y in YEARS])
    stay = np.concatenate([
        (L[a][L[a].index.intersection(L[b].index)]
         == L[b][L[a].index.intersection(L[b].index)]).values
        for a, b in zip(YEARS[:-1], YEARS[1:])])
    diff = L[2022][L[2022] != L22[2022]]
    print(f"fitted on {name}: cluster sizes {sorted(sizes.tolist())}; centroids "
          f"(score, E_c) {np.round(cent, 3).tolist()}")
    print(f"  same regime as with 2022: {same.mean():.1%} of {len(same)} "
          f"country-cycles; {len(diff)} of {len(L22[2022])} systems differ in 2022 "
          f"({((L22[2022][diff.index] == hi_hi) & (diff == low_eq)).sum()} move "
          f"from high-high to high-performance low-equity)")
    print(f"  adjacent-cycle persistence {stay.mean():.1%}; balanced panel same "
          f"regime 2003 as 2022: {(L[2003][bal8] == L[2022][bal8]).mean():.1%}")
    if name == "2018":
        a = set(L[2018][L[2018] == low_eq].index)
        b = set(L22[2022][L22[2022] == low_eq].index)
        print(f"  low-equity regime: {len(a)} systems in 2018 (2018 fit), "
              f"{len(b)} in 2022 (2022 fit), {len(a & b)} in both")
print("NB10_DONE")
