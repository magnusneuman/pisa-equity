# What the slope hides: code

Code for the paper *What the slope hides: distributional equity and
performance in PISA, 2003–2025* by Magnus Neuman and Guilherme W. F.
Barros.

The code parses the PISA student and school files for the eight cycles
2003–2025. It then computes the equity index $E_c$ and its standard
errors, and makes every figure and every number quoted in the paper.

## What the index is

For each country, students are split into thirds by the PISA
socioeconomic index (ESCS), computed within the country. $E_c$ is one
minus the mean Jensen–Shannon divergence (in bits) between the score
distribution of each third and the country's overall score
distribution. Scores are grouped into 10 bins defined by global
quantiles. Standard errors combine the 80 Fay BRR replicate weights
(factor 0.5) with the between-imputation variance across plausible
values (Rubin's rules). See the Methods section of the paper.

## Layout

| File | Purpose |
|---|---|
| `equity.py` | The equity index, the histograms and the design-based standard errors. Start here. |
| `regression.py` | Weighted regression of score on ESCS per country (intercept and slope), with the same standard errors. |
| `parse_data.py` | Raw OECD files → `data/df{year}.csv`. |
| `run_all.py` | Builds the cached equity tables in `data/` (all students and each subgroup, every cycle) and the discretisation sweeps. |
| `plot_style.py` | Shared figure style. |
| `reproduce.sh` | Runs the whole pipeline in the right order. |
| `notebooks/` | Analysis scripts in Jupytext percent format (open as notebooks in VS Code or JupyterLab with Jupytext, or run with `python`). |

## Which script makes what

Figure numbers refer to the paper.

| Script | Output |
|---|---|
| `01_parse_data` | Checks of the parsed files (parsing itself is `parse_data.py`). |
| `02_linear_regression` | Fig. 1; comparison of $E_c$ with the regression slope and $R^2$. |
| `03_equity_index` | Figs. 2, 4 and 8 (k-means diagnostics); the regime clusters. |
| `04_robustness` | Fig. 7 (discretisation robustness) and the kernel-density version of $E_c$. |
| `06_trajectory_clusters` | Fig. 3 (regime medians with design-based bands); movers and path lengths. |
| `07_subgroup_trajectories` | Fig. 5 (paired subgroup gaps); Supplementary Table 2 (`data/movers_table.tex`). |
| `08_subgroup_robustness` | Robustness of the subgroup gaps: matched samples, standardised scores, within-country bins, SES dispersion. |
| `09_ses_components` | Fig. 6; $E_c$ with each ESCS component; Supplementary Table 1; the 2022→2025 quarter gaps. |
| `10_text_numbers` | Other numbers quoted in the text (regime persistence, missing ESCS, binning checks). |
| `diag_subgroup_histograms` | Diagnostic histograms used when choosing the subgroup sample-size floors. Not part of the paper. |

## Data

The PISA microdata are free to download from the OECD
(<https://www.oecd.org/pisa/data/>) but are not included here. Put the
files in `raw/` (or set `PISA_RAW_DIR`), one folder per cycle, with the
file names the OECD uses:

```
raw/2003/INT_stui_2003_v2.txt      raw/2003/INT_schi_2003.txt
raw/2003/PISA2003_SPSS_student.txt raw/2003/PISA2003_SPSS_school.txt
raw/2006/INT_Stu06_Dec07.txt       raw/2006/INT_Sch06_Dec07.txt
raw/2006/PISA2006_SPSS_student.txt raw/2006/PISA2006_SPSS_school.txt
raw/2009/INT_STQ09_DEC11.txt       raw/2009/INT_SCQ09_Dec11.txt
raw/2009/PISA2009_SPSS_student.txt raw/2009/PISA2009_SPSS_school.txt
raw/2012/INT_STU12_DEC03.txt       raw/2012/INT_SCQ12_DEC03.txt
raw/2012/SPSS syntax to read in student questionnaire data file.txt
raw/2012/SPSS syntax to read in school questionnaire data file.txt
raw/2015/CY6_MS_CMB_STU_QQQ.sav    raw/2015/CY6_MS_CMB_SCH_QQQ.sav
raw/2018/CY07_MSU_STU_QQQ.sav      raw/2018/CY07_MSU_SCH_QQQ.sav
raw/2022/CY08MSP_STU_QQQ.SAV       raw/2022/CY08MSP_SCH_QQQ.SAV
raw/2025/CY09_MS_STU_PUF.sav       raw/2025/CY09_MS_SCH_PUF.sav
```

For 2003–2012 the OECD provides fixed-width text files together with
SPSS syntax files; `parse_data.py` reads the column positions from the
syntax files. From 2015 the files are in SPSS format.

`data/` contains the small cached tables that the scripts write
(country-level results, no student records), so most figures can be
redrawn without the microdata. The parsed microdata
`data/df{year}.csv` (about 4 GB) are not included.

## Running

Requirements: Python 3.10 or later with the packages in
`requirements.txt`, and a LaTeX installation, because the figures use
LaTeX for text (`text.usetex`).

```
pip install -r requirements.txt
./reproduce.sh                 # everything, from the raw files
./reproduce.sh --skip-parse    # if data/df{year}.csv already exist
```

To run one script, run it from inside `notebooks/`, for example
`cd notebooks && python 03_equity_index.py`. Figures are written to
`figs/paper/`. A full run from the raw files takes about an hour on a
recent laptop.

Scripts reuse cached tables in `data/` when they exist. Delete a
cached file to recompute it.

## Licence

MIT; see `LICENSE`.
