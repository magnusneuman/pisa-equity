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
| `demo/` | A small simulated dataset and a demo that runs in a few seconds. |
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

The PISA microdata are not included here. Each user has to register with
the OECD (<https://www.oecd.org/pisa/data/>) and download them
personally. Put the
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

## System requirements

- Python 3.10 or later. The packages and the versions we used are in
  `requirements.txt`: numpy 1.26.4, pandas 2.2.3, scipy 1.15.3,
  scikit-learn 1.7.2, matplotlib 3.10.1 and pyreadstat 1.3.1.
- A LaTeX installation, because the figures use LaTeX for text
  (`text.usetex`). The demo does not need it.
- Tested on macOS 14.2.1 with Python 3.10.6, on a laptop with an Apple
  M1 Max processor and 32 GB of memory. The demo and
  `./reproduce.sh --cached` also run on Linux with Python 3.10 (in a Code
  Ocean capsule).
- No special hardware. The full run from the raw files needs about 4 GB
  of free disk space for the parsed files, plus the raw files.

## Installation

```
git clone https://github.com/magnusneuman/pisa-equity.git
cd pisa-equity
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

This takes about half a minute with a fast internet connection. LaTeX is
installed separately (for example MacTeX or TeX Live). On Debian or Ubuntu,
these packages are enough:

```
sudo apt-get install texlive-latex-extra texlive-fonts-recommended cm-super dvipng
```

## Demo

```
python demo/demo.py
```

The demo runs in a few seconds and needs no PISA data. It uses
`demo/demo_data.csv`, a simulated dataset with 4,800 made-up students in
four made-up systems, in the same format as the parsed PISA 2022 file. It
prints $E_c$, the mean score and the regression slope with their standard
errors, and $E_c$ for girls and boys separately:

```
            E_c  E_c_se  mean_score  mean_score_se     beta  beta_se  E_c_female  E_c_male
country
AAA      0.9967  0.0020    539.5068         3.4413  13.1417   3.2174      0.9976    0.9930
BBB      0.9502  0.0050    520.1340         3.8794  48.5552   2.1378      0.9478    0.9512
CCC      0.9971  0.0020    371.1727         3.8228   9.5268   2.2025      0.9963    0.9972
DDD      0.9788  0.0038    463.1956         4.1538  33.0827   2.2493      0.9557    0.9933

Same as expected_output.csv: yes
```

$E_c$ is close to 1 in AAA and CCC, where socioeconomic status hardly
matters for the score, although their mean scores are very different. It
is lowest in BBB, where the link is strong. In DDD the link is stronger
for girls than for boys, so $E_c$ is lower for girls. The last line says
whether the result agrees with `demo/expected_output.csv`.
`demo/make_demo_data.py` is the script that simulated the data.

## Use on your own data

`python demo/demo.py my_data.csv` runs the same analysis on another file.
It needs one row per student and these columns:

| Column | Content |
|---|---|
| `CNT` | country or system |
| `ESCS` | socioeconomic status |
| `GENDER` | 1 = female, 2 = male |
| `PV1MATH` … `PV10MATH` | plausible values of the score |
| `W_FSTUWT` | student weight |
| `W_FSTURWT1` … `W_FSTURWT80` | replicate weights (Fay's method, factor 0.5) |

For other layouts, call the functions in `equity.py` directly.

## Reproducing the paper

Without the microdata, from the tables in `data/` (Figs. 2–8, under a
minute):

```
./reproduce.sh --cached
```

With the raw OECD files (everything, about an hour on the laptop above):

```
./reproduce.sh                 # everything, from the raw files
./reproduce.sh --skip-parse    # if data/df{year}.csv already exist
```

To run one script, run it from inside `notebooks/`, for example
`cd notebooks && python 03_equity_index.py`. Figures are written to
`figs/paper/`.

Scripts reuse cached tables in `data/` when they exist. Delete a
cached file to recompute it.

## Licence

MIT; see `LICENSE`.
