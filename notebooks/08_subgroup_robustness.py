# ---------------------------------------------------------------------------
# Robustness checks for the subgroup asymmetries, all seven PISA cycles.
#
# Three checks, each addressing a measurement caveat in the Limitations:
#   1. Matched-subsample sector check: downsample the larger school
#      sector to the size of the smaller before computing E_c, so the
#      finite-sample (plug-in JSD) bias is equal in both sectors.
#   2. Within-country score bins: recompute E_c with score-bin edges
#      from each country's own score distribution instead of the
#      global pool, to test whether floor/ceiling compression of the
#      global bins drives the equity geography.
#   3. Gender dispersion check: (a) compare within-gender score
#      dispersion; (b) recompute E_c on scores standardised within
#      (country, gender), which removes the location/scale channel,
#      and re-test the male-female asymmetry.
#
# Each check is run separately for every cycle 2003--2025, so the
# direction and significance of each asymmetry can be tracked across
# two decades. This is the strongest test of whether the sector
# asymmetry (the weakest of the three in the single-cycle analysis) is
# consistently directional over time.
#
# Run from the project root:
#   python notebooks/08_subgroup_robustness.py
# Per-cycle detail tables are written to
#   data/robustness_{year}_{sector_matched|wc_bins|gender_z}.csv
# and a cross-cycle summary to data/robustness_allcycles_summary.csv.
# E_c is in bits (the jsd() in equity.py uses base-2 logs).
# ---------------------------------------------------------------------------
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))
from equity import jsd, global_score_bins, _within_country_escs_digit

DATA = "../data"
K = 10          # score bins (reference configuration)
G = 3           # SES groups
YEARS = [2003, 2006, 2009, 2012, 2015, 2018, 2022, 2025]
B_SUBSAMPLE = 50
N_BOOT = 5000
MIN_SECTOR_N = 100   # same floor as the main subgroup analysis
MIN_IMM_N = 200      # immigrant floor, as in the main subgroup analysis
RNG = np.random.default_rng(0)


def pv_cols(year: int) -> list[str]:
    n = 5 if year < 2015 else 10
    return [f"PV{i}MATH" for i in range(1, n + 1)]


def equity_from_group(g: pd.DataFrame, edges: np.ndarray,
                      pvs: list[str]) -> float:
    """E_c (in bits) for one student pool: within-pool SES tertiles,
    score bins given by ``edges``, averaged over plausible values."""
    if len(g) < G:
        return np.nan
    digit = _within_country_escs_digit(g["ESCS"].to_numpy(), G)
    w = g["W_FSTUWT"].to_numpy()
    H = np.zeros((len(edges) - 1, G))
    for pv in pvs:
        s = np.clip(np.searchsorted(edges[1:-1], g[pv].to_numpy()),
                    0, len(edges) - 2)
        np.add.at(H, (s, digit), w)
    H /= H.sum()
    marg = H.sum(axis=1)
    jsds = [jsd(H[:, j] / H[:, j].sum(), marg)
            for j in range(G) if H[:, j].sum() > 0]
    return 1.0 - float(np.mean(jsds)) if len(jsds) >= 2 else np.nan


def paired(d: np.ndarray) -> dict:
    """Direction, bootstrap CI and Wilcoxon p for a paired difference
    ``d = E_c(group2) - E_c(group1)``."""
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    boots = np.array([np.median(RNG.choice(d, len(d), replace=True))
                      for _ in range(N_BOOT)])
    try:
        _, p = wilcoxon(d)
    except ValueError:
        p = np.nan
    return {"n": len(d), "n_pos": int((d > 0).sum()),
            "frac_pos": float((d > 0).mean()),
            "median": float(np.median(d)),
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "p": float(p)}


def wstd(g: pd.DataFrame, pvs: list[str]) -> float:
    w = g["W_FSTUWT"].to_numpy()
    sds = []
    for pv in pvs:
        x = g[pv].to_numpy()
        mu = np.average(x, weights=w)
        sds.append(np.sqrt(np.average((x - mu) ** 2, weights=w)))
    return float(np.mean(sds))


def wsd_escs(g: pd.DataFrame) -> float:
    """Weighted standard deviation of ESCS within a student pool."""
    w = g["W_FSTUWT"].to_numpy()
    x = g["ESCS"].to_numpy()
    mu = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - mu) ** 2, weights=w)))


summary = []

for year in YEARS:
    pvs = pv_cols(year)
    usecols = ["CNT", "GENDER", "IMMIG", "ESCS", "W_FSTUWT",
               "SCHOOL_TYPE"] + pvs
    df = pd.read_csv(f"{DATA}/df{year}.csv", usecols=usecols, low_memory=False)
    df = df.dropna(subset=["ESCS", "W_FSTUWT"] + pvs)
    score_edges = global_score_bins(df, K, n_pvs=len(pvs))
    print(f"\n===== PISA {year}: {len(df):,} students, "
          f"{df.CNT.nunique()} systems =====")

    # ----- 1. matched-subsample school-sector check -----------------------
    rows = []
    for cnt, g in df.dropna(subset=["SCHOOL_TYPE"]).groupby("CNT"):
        pub = g[g.SCHOOL_TYPE == 1]
        priv = g[g.SCHOOL_TYPE == 2]
        n = min(len(pub), len(priv))
        if n < MIN_SECTOR_N:
            continue
        small, large = (pub, priv) if len(pub) <= len(priv) else (priv, pub)
        e_small = equity_from_group(small, score_edges, pvs)
        e_large = float(np.nanmean([
            equity_from_group(
                large.iloc[RNG.choice(len(large), n, replace=False)],
                score_edges, pvs)
            for _ in range(B_SUBSAMPLE)]))
        e_pub, e_priv = (e_small, e_large) if len(pub) <= len(priv) \
            else (e_large, e_small)
        rows.append({"country": cnt, "n_matched": n,
                     "n_public": len(pub), "n_private": len(priv),
                     "equity_public": e_pub, "equity_private": e_priv})
    sec = pd.DataFrame(rows)
    sec.to_csv(f"{DATA}/robustness_{year}_sector_matched.csv", index=False)
    if len(sec) >= 6:
        st = paired((sec.equity_private - sec.equity_public).values)
        summary.append({"year": year, "check": "sector_matched", **st})
        print(f"  [1] sector matched : n={st['n']:2d}  "
              f"public>private {st['n']-st['n_pos']:2d} "
              f"({100*(1-st['frac_pos']):.0f}%)  "
              f"median={st['median']:+.4f} "
              f"CI[{st['ci_lo']:+.4f},{st['ci_hi']:+.4f}]  p={st['p']:.3f}")

    # ----- 2. within-country score bins -----------------------------------
    rows = []
    for cnt, g in df.groupby("CNT"):
        own = np.quantile(g[pvs].to_numpy().ravel(), np.linspace(0, 1, K + 1))
        rows.append({"country": cnt,
                     "equity_wc_bins": equity_from_group(g, own, pvs)})
    wc = pd.DataFrame(rows).set_index("country")
    ref = pd.read_csv(f"{DATA}/equity_all_{year}.csv").set_index("country")
    wc = wc.join(ref[["equity_index", "mean_score"]]).dropna()
    wc.to_csv(f"{DATA}/robustness_{year}_wc_bins.csv")
    rho, _ = spearmanr(wc.equity_wc_bins, wc.equity_index)
    rho_perf_ref, _ = spearmanr(wc.equity_index, wc.mean_score)
    rho_perf_wc, _ = spearmanr(wc.equity_wc_bins, wc.mean_score)
    summary.append({"year": year, "check": "wc_bins", "n": len(wc),
                    "rho_vs_ref": float(rho),
                    "rho_perf_ref": float(rho_perf_ref),
                    "rho_perf_wc": float(rho_perf_wc)})
    print(f"  [2] wc score bins  : n={len(wc):2d}  rho vs reference={rho:.3f}  "
          f"rank corr(E_c,score) ref={rho_perf_ref:+.2f} wc={rho_perf_wc:+.2f}")

    # ----- 3. gender dispersion + within-gender standardisation -----------
    gdf = df.dropna(subset=["GENDER"])
    disp = []
    for (cnt, sex), g in gdf.groupby(["CNT", "GENDER"]):
        disp.append({"country": cnt, "gender": sex, "sd": wstd(g, pvs)})
    disp = pd.DataFrame(disp).pivot(index="country", columns="gender",
                                    values="sd").dropna()
    disp.columns = ["sd_female", "sd_male"]
    frac_male_wider = float((disp.sd_male > disp.sd_female).mean())
    sd_ratio = float((disp.sd_male / disp.sd_female).median())

    # standardise each PV within (country, gender)
    zdf = gdf.copy()
    grp = zdf.groupby(["CNT", "GENDER"])
    wsum = grp["W_FSTUWT"].transform("sum")
    for pv in pvs:
        wx = (zdf[pv] * zdf["W_FSTUWT"])
        mu = wx.groupby([zdf.CNT, zdf.GENDER]).transform("sum") / wsum
        var = ((zdf[pv] - mu) ** 2 * zdf["W_FSTUWT"])
        var = var.groupby([zdf.CNT, zdf.GENDER]).transform("sum") / wsum
        zdf[pv] = (zdf[pv] - mu) / np.sqrt(var)
    z_edges = np.quantile(zdf[pvs].to_numpy().ravel(),
                          np.linspace(0, 1, K + 1))
    rows = []
    for (cnt, sex), g in zdf.groupby(["CNT", "GENDER"]):
        rows.append({"country": cnt, "gender": sex,
                     "equity_z": equity_from_group(g, z_edges, pvs)})
    ez = pd.DataFrame(rows).pivot(index="country", columns="gender",
                                  values="equity_z").dropna()
    ez.columns = ["equity_z_female", "equity_z_male"]
    ez = ez.join(disp)
    ez.to_csv(f"{DATA}/robustness_{year}_gender_z.csv")
    stz = paired((ez.equity_z_male - ez.equity_z_female).values)
    summary.append({"year": year, "check": "gender_zscored",
                    "frac_male_wider": frac_male_wider,
                    "sd_ratio": sd_ratio, **stz})
    print(f"  [3] gender z-scored: n={stz['n']:2d}  "
          f"male>female {stz['n_pos']:2d} ({100*stz['frac_pos']:.0f}%)  "
          f"median={stz['median']:+.4f} "
          f"CI[{stz['ci_lo']:+.4f},{stz['ci_hi']:+.4f}]  p={stz['p']:.2e}  "
          f"| SD male>female {100*frac_male_wider:.0f}% (ratio {sd_ratio:.2f})")

    # ----- 4. immigrant SES dispersion (homogeneity check) ----------------
    # Tests the conjecture that immigrants are more SES-homogeneous than
    # natives (which would mechanically flatten the immigrant gradient).
    idf = df.dropna(subset=["IMMIG"])
    rows = []
    for cnt, g in idf.groupby("CNT"):
        nat = g[g.IMMIG == 1]
        imm = g[g.IMMIG.isin([2, 3])]
        if len(imm) < MIN_IMM_N:
            continue
        rows.append({"country": cnt, "n_imm": len(imm),
                     "sd_native": wsd_escs(nat),
                     "sd_immigrant": wsd_escs(imm)})
    disp_i = pd.DataFrame(rows)
    disp_i.to_csv(f"{DATA}/robustness_{year}_immig_dispersion.csv",
                  index=False)
    ratio = disp_i.sd_immigrant / disp_i.sd_native
    summary.append({"year": year, "check": "immig_dispersion",
                    "n": len(disp_i),
                    "frac_imm_smaller": float((ratio < 1).mean()),
                    "median_ratio": float(ratio.median())})
    print(f"  [4] immig SES disp : n={len(disp_i):2d}  "
          f"imm<nat {int((ratio < 1).sum())} ({100*(ratio < 1).mean():.0f}%)  "
          f"median ratio(imm/nat)={ratio.median():.2f}")

    # ----- 5. matched-subsample native-immigrant check --------------------
    # The same finite-sample bias affects immigrants (smaller group); here
    # it runs against the finding, so matching should not weaken it.
    rows = []
    for cnt, g in idf.groupby("CNT"):
        nat = g[g.IMMIG == 1]
        imm = g[g.IMMIG.isin([2, 3])]
        if len(imm) < MIN_IMM_N:
            continue
        n = min(len(nat), len(imm))
        small, large = (nat, imm) if len(nat) <= len(imm) else (imm, nat)
        e_small = equity_from_group(small, score_edges, pvs)
        e_large = float(np.nanmean([
            equity_from_group(
                large.iloc[RNG.choice(len(large), n, replace=False)],
                score_edges, pvs)
            for _ in range(B_SUBSAMPLE)]))
        e_nat, e_imm = (e_small, e_large) if len(nat) <= len(imm) \
            else (e_large, e_small)
        rows.append({"country": cnt, "equity_native": e_nat,
                     "equity_immigrant": e_imm})
    immm = pd.DataFrame(rows)
    immm.to_csv(f"{DATA}/robustness_{year}_immig_matched.csv", index=False)
    if len(immm) >= 6:
        sti = paired((immm.equity_immigrant - immm.equity_native).values)
        summary.append({"year": year, "check": "immig_matched", **sti})
        print(f"  [5] immig matched  : n={sti['n']:2d}  "
              f"imm>nat {sti['n_pos']:2d} ({100*sti['frac_pos']:.0f}%)  "
              f"median={sti['median']:+.4f} p={sti['p']:.2e}")

pd.DataFrame(summary).to_csv(f"{DATA}/robustness_allcycles_summary.csv",
                             index=False)

# ---------------------------------------------------------------------------
# Cross-cycle headline: is the sector asymmetry consistently directional?
# ---------------------------------------------------------------------------
sm = pd.DataFrame(summary)
sec = sm[sm.check == "sector_matched"].sort_values("year")
gen = sm[sm.check == "gender_zscored"].sort_values("year")
print("\n================ CROSS-CYCLE SUMMARY ================")
print("\nMatched-subsample sector (public E_c - private E_c > 0 = public more equitable):")
for _, r in sec.iterrows():
    star = "*" if r.p < 0.05 else " "
    print(f"  {int(r.year)}: public>private {int(r.n-r.n_pos):2d}/{int(r.n):2d} "
          f"({100*(1-r.frac_pos):3.0f}%)  median={-r['median']:+.4f}{star}  p={r.p:.3f}")
n_cyc = len(sec)
n_dir = int((sec.frac_pos < 0.5).sum())          # public more equitable
n_sig = int((sec.p < 0.05).sum())
print(f"  -> public more equitable in {n_dir}/{n_cyc} cycles; "
      f"significant (p<0.05) in {n_sig}/{n_cyc}.")

print("\nWithin-gender-standardised gender gap (male E_c - female E_c > 0):")
for _, r in gen.iterrows():
    star = "*" if r.p < 0.05 else " "
    print(f"  {int(r.year)}: male>female {int(r.n_pos):2d}/{int(r.n):2d} "
          f"({100*r.frac_pos:3.0f}%)  median={r['median']:+.4f}{star}  p={r.p:.2e}")
print(f"  -> male>female in {int((gen.frac_pos>0.5).sum())}/{len(gen)} cycles; "
      f"significant in {int((gen.p<0.05).sum())}/{len(gen)}.")

wcs = sm[sm.check == "wc_bins"].sort_values("year")
print("\nWithin-country score bins (rank stability vs reference):")
print(f"  Spearman rho vs reference: min={wcs.rho_vs_ref.min():.3f}, "
      f"max={wcs.rho_vs_ref.max():.3f} across {len(wcs)} cycles.")

imd = sm[sm.check == "immig_dispersion"].sort_values("year")
print("\nImmigrant SES dispersion (immigrant SD < native SD = more homogeneous):")
for _, r in imd.iterrows():
    print(f"  {int(r.year)}: imm<nat in {100*r.frac_imm_smaller:3.0f}% of "
          f"{int(r.n):2d} systems; median ratio(imm/nat)={r.median_ratio:.2f}")

# ---------------------------------------------------------------------------
# Sector gap by participation history (quoted in the Methods): systems
# observed in the matched check in every cycle vs the rest, and the
# drift from 2003 within the long-term set. Gap = private - public
# (negative = private less equitable).
# ---------------------------------------------------------------------------
print("\nMatched sector gap by participation history (private - public):")
gaps = {y: (lambda d: d.equity_private - d.equity_public)(
            pd.read_csv(f"{DATA}/robustness_{y}_sector_matched.csv")
              .set_index("country"))
        for y in YEARS}
for last in (2022, YEARS[-1]):
    yrs = [y for y in YEARS if y <= last]
    always = sorted(set.intersection(*[set(gaps[y].index) for y in yrs]))
    rest = gaps[last].index.difference(always)
    drift = (gaps[last] - gaps[yrs[0]]).loc[always]
    for label, g in [(f"every cycle {yrs[0]}-{last}", gaps[last].loc[always]),
                     ("the rest", gaps[last].loc[rest]),
                     (f"drift {yrs[0]}->{last}, every-cycle set", drift)]:
        print(f"  {last} {label:36s} n={len(g):2d}  median={g.median():+.4f}  "
              f"p={wilcoxon(g).pvalue:.3f}")

# ---------------------------------------------------------------------------
# Native-immigrant gap in 2022 without the sample-size floor and with SES
# groups defined on the pooled cross-country data (quoted in Results).
# Gap = immigrant E_c - native E_c (positive = immigrants less stratified).
# ---------------------------------------------------------------------------
pvs = pv_cols(2022)
d22 = pd.read_csv(f"{DATA}/df2022.csv",
                  usecols=["CNT", "ESCS", "W_FSTUWT", "IMMIG"] + pvs,
                  low_memory=False).dropna(subset=["ESCS", "W_FSTUWT"] + pvs)
edges22 = global_score_bins(d22, K, n_pvs=len(pvs))
pooled_cuts = np.quantile(d22["ESCS"], np.linspace(0, 1, G + 1))[1:-1]


def equity_pooled_ses(g):
    """E_c of a pool with SES groups cut at the pooled tertiles."""
    digit = np.digitize(g["ESCS"].to_numpy(), pooled_cuts)
    w = g["W_FSTUWT"].to_numpy()
    H = np.zeros((len(edges22) - 1, G))
    for pv in pvs:
        s = np.clip(np.searchsorted(edges22[1:-1], g[pv].to_numpy()),
                    0, len(edges22) - 2)
        np.add.at(H, (s, digit), w)
    H /= H.sum()
    marg = H.sum(axis=1)
    js = [jsd(H[:, j] / H[:, j].sum(), marg) for j in range(G)
          if H[:, j].sum() > 0.02]
    return 1.0 - float(np.mean(js)) if len(js) >= 2 else np.nan


rows = []
for cnt, g in d22.groupby("CNT"):
    nat, imm = g[g.IMMIG == 1], g[g.IMMIG.isin([2, 3])]
    if len(imm) < 20:
        continue
    rows.append({"country": cnt, "n_imm": len(imm),
                 "gap_within": equity_from_group(imm, edges22, pvs)
                               - equity_from_group(nat, edges22, pvs),
                 "gap_pooled_ses": equity_pooled_ses(imm) - equity_pooled_ses(nat),
                 "imm_equity": equity_from_group(imm, edges22, pvs)})
ig = pd.DataFrame(rows).set_index("country")
print("\nNative-immigrant gap, 2022 (immigrant - native):")
for label, sub in [("no floor (n_imm >= 20)", ig),
                   ("floor n_imm >= 200", ig[ig.n_imm >= 200])]:
    for col in ["gap_within", "gap_pooled_ses"]:
        x = sub[col].dropna()
        print(f"  {label:24s} {col:15s} n={len(x):2d} median={x.median():+.4f} "
              f"immigrants less stratified in {(x > 0).mean():.0%}")
small = ig[ig.n_imm < 50].sort_values("imm_equity").head(6)
print("  lowest immigrant E_c among n_imm < 50:",
      small["imm_equity"].round(3).to_dict(),
      "| median immigrant E_c:", round(ig["imm_equity"].median(), 3))
print("\nDONE")
