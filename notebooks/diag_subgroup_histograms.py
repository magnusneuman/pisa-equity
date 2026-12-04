# %% [markdown]
# # Diagnostic — within-country tertile histograms by sample size
#
# We plot the three within-country conditional score distributions
# $P_c(\text{score}\mid\text{SES tertile})$ together with the country
# marginal $P_c(\text{score})$ for a curated panel of countries
# spanning a wide range of within-subgroup sample sizes. The goal is
# to judge by eye whether the small-$n$ countries that drive the
# visual outliers in the immigrant panel of Fig. 4 are estimating real
# distributions or fitting noise.
#
# Not part of the paper.

# %%
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..")))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from equity import _within_country_escs_digit, global_score_bins

DATA_DIR = "../data"
DIAG_DIR = "../figs/diagnostics"
os.makedirs(DIAG_DIR, exist_ok=True)

YEAR = 2022
N_PVS = 10
N_SCORE_BINS = 10
N_GROUPS = 3
df = pd.read_csv(f"{DATA_DIR}/df{YEAR}.csv", low_memory=False)


# %% [markdown]
# ## Helper: build the four distributions for one country × subgroup

# %%
def country_subgroup_histograms(df, country, subgroup_col, subgroup_vals,
                                n_score_bins=N_SCORE_BINS, n_groups=N_GROUPS,
                                n_pvs=N_PVS):
    pvs = [f"PV{i}MATH" for i in range(1, n_pvs + 1)]
    sub = df[(df["CNT"] == country) & df[subgroup_col].isin(list(subgroup_vals))]
    sub = sub.dropna(subset=["ESCS", "W_FSTUWT"] + pvs)
    if len(sub) < n_groups:
        return None

    # Global score bins (same edges as in main analysis: pooled over all students,
    # no subgroup filter, so the score axis is comparable across plots)
    score_bins = global_score_bins(df, n_score_bins, n_pvs=n_pvs)
    centers = 0.5 * (score_bins[:-1] + score_bins[1:])

    e_idx = _within_country_escs_digit(sub["ESCS"].to_numpy(), n_groups)
    w = sub["W_FSTUWT"].to_numpy() / n_pvs

    # Score-group histograms and marginal
    cond = np.zeros((n_groups, n_score_bins))
    for pv in pvs:
        s_idx = np.clip(np.digitize(sub[pv].to_numpy(), score_bins[1:-1]),
                        0, n_score_bins - 1)
        for g in range(n_groups):
            mask = (e_idx == g)
            np.add.at(cond[g], s_idx[mask], w[mask])
    # Normalise each conditional to a probability distribution
    cond_norm = cond / cond.sum(axis=1, keepdims=True)
    marg = cond.sum(axis=0)
    marg = marg / marg.sum()

    return centers, cond_norm, marg, len(sub)


# %% [markdown]
# ## Curated immigrant panel
#
# Four extreme outliers (n < 50), three middling countries (n ≈ 100),
# three large-sample reference countries (n > 1500). Layout: rows are
# countries (sorted by sample size, smallest at top), columns are
# (low / middle / high) SES tertile.

# %%
def diagnostic_grid(subgroup_col, subgroup_vals, countries, title,
                    out_path):
    fig, axes = plt.subplots(len(countries), 3,
                             figsize=(11, 1.7 * len(countries)),
                             sharex=True, sharey=False)
    for row, c in enumerate(countries):
        res = country_subgroup_histograms(df, c, subgroup_col, subgroup_vals)
        if res is None:
            for ax in axes[row]:
                ax.set_visible(False)
            continue
        centers, cond, marg, n = res
        for col, gname in enumerate(["low", "middle", "high"]):
            ax = axes[row, col]
            ax.fill_between(centers, marg, color="grey", alpha=0.25,
                            label=r"Country marginal $P_c(\mathrm{score})$")
            ax.plot(centers, marg, color="grey", lw=0.8)
            ax.plot(centers, cond[col], color="C0", lw=1.6,
                    label=r"Conditional "
                          rf"$P_c(\mathrm{{score}}\,|\,\mathrm{{{gname}}}\;\mathrm{{SES}})$")
            ax.grid(alpha=0.3)
            ax.set_ylim(bottom=0)
            if row == 0:
                ax.set_title(f"{gname} SES tertile", fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{c}\nn={n}", fontsize=9)
            if row == len(countries) - 1:
                ax.set_xlabel("Mathematics score")

    # A single shared legend just under the title. The conditional
    # label is intentionally generic — the actual SES group is given
    # by the column headers (low / middle / high SES tertile).
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="grey", alpha=0.25, edgecolor="grey",
              label=r"Country marginal $P_c(\mathrm{score})$"),
        Line2D([0], [0], color="C0", lw=1.6,
               label=r"Conditional $P_c(\mathrm{score}\,|\,\mathrm{SES\ tertile})$"
                     " (tertile shown in column header)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=10)
    fig.suptitle(title, fontsize=12, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig(out_path)
    plt.show()
    return fig


# %%
# Immigrant panel: small / middling / large sample sizes
imm_panel = ["KHM", "KOR", "ROU", "GTM",          # n ~ 20-40 (outliers)
             "MEX", "SVK", "URY",                 # n ~ 100
             "USA", "DEU", "SWE"]                 # n > 1500
diagnostic_grid("IMMIG", [2, 3], imm_panel,
                f"PISA {YEAR} — immigrant subgroup conditional score distributions",
                f"{DIAG_DIR}/diag_tertiles_immigrant.pdf")

# %%
# Native panel for comparison: same countries, native subgroup
diagnostic_grid("IMMIG", [1], imm_panel,
                f"PISA {YEAR} — native subgroup conditional score distributions "
                f"(same countries, for comparison)",
                f"{DIAG_DIR}/diag_tertiles_native.pdf")

# %% [markdown]
# ## Sample-size scatter
#
# Per-country immigrant sample size against the equity index, with
# the equity-SE error bar shown so we can see whether the BRR
# uncertainty alone catches the noise. The high-$E_c$ outliers should
# all sit at low $n$.

# %%
counts = (
    df.dropna(subset=["CNT", "IMMIG"])
      .query("IMMIG in [2, 3]")
      .groupby("CNT").size()
      .rename("n_immigrants")
)
imm_eq = pd.read_csv(f"{DATA_DIR}/equity_immigrant_2022.csv")
m = imm_eq.merge(counts, left_on="country", right_index=True)
fig, ax = plt.subplots(figsize=(10, 6))
ax.errorbar(m["n_immigrants"], m["equity_index"], yerr=1.96 * m["equity_se"],
            fmt="o", ecolor="grey", alpha=0.7, capsize=2, ms=4)
for _, r in m.iterrows():
    ax.text(r["n_immigrants"], r["equity_index"], r["country"],
            fontsize=7, alpha=0.85, ha="left")
ax.set_xscale("log")
ax.set_xlabel("Number of immigrant students (log scale)")
ax.set_ylabel(r"Immigrant $E_c$ (PISA 2022)")
ax.axvline(200, color="red", ls="--", lw=1, alpha=0.5,
           label="suggested floor n=200")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{DIAG_DIR}/diag_immigrant_n_vs_Ec.pdf")
plt.show()

# %% [markdown]
# ## Take-home
#
# * The four high-$E_c$ outliers from the Fig. 4 immigrant panel
#   (KHM 21, KOR 22, ROU 40, GTM 41) all have well under $n=100$
#   immigrant students, i.e.\ ~7--13 per within-country tertile.
# * The corresponding tertile histograms are visibly bumpy and
#   ill-defined; the apparent inequity is plausibly driven by the
#   binning of a tiny sample rather than by a real conditional
#   distribution.
# * The BRR standard error somewhat reflects this for KOR but
#   under-states the noise for KHM and ROU.
# * The current threshold (1{,}000 students in the subgroup pool
#   *across* countries) is far too lax for per-country
#   interpretation. A reasonable per-country floor of $n \geq 200$
#   immigrants would exclude the four outliers and keep the
#   substantive immigrant analysis intact.
