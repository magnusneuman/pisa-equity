#!/usr/bin/env bash
# Rebuild everything: parsed microdata, cached tables, figures and the
# numbers quoted in the paper.
#
#   ./reproduce.sh            # full run (needs the raw OECD files)
#   ./reproduce.sh --skip-parse   # start from existing data/df{year}.csv
#   ./reproduce.sh --cached       # redraw Figs. 2-8 from the tables in data/
#                                 # (no microdata needed)
#
# Set PISA_RAW_DIR if the raw files are not in ./raw (see README).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export MPLBACKEND=Agg
mkdir -p data figs/paper logs

if [[ "${1:-}" == "--cached" ]]; then
  cd notebooks
  for nb in 03_equity_index 04_robustness 06_trajectory_clusters \
            07_subgroup_trajectories 09_ses_components; do
    echo "== $nb"
    $PY "$nb.py" 2>&1 | tee "../logs/$nb.log"
  done
  echo "== done; Figs. 2-8 in figs/paper, logs in logs/"
  exit 0
fi

if [[ "${1:-}" != "--skip-parse" ]]; then
  echo "== parsing raw PISA files"
  $PY -c "from parse_data import parse_all; parse_all()" 2>&1 | tee logs/00_parse.log
fi

echo "== building cached equity tables (run_all.py)"
$PY run_all.py 2>&1 | tee logs/00_run_all.log

cd notebooks
for nb in 02_linear_regression 03_equity_index 04_robustness \
          06_trajectory_clusters 07_subgroup_trajectories \
          08_subgroup_robustness 09_ses_components 10_text_numbers; do
  echo "== $nb"
  $PY "$nb.py" 2>&1 | tee "../logs/$nb.log"
done
echo "== done; figures in figs/paper, logs in logs/"
