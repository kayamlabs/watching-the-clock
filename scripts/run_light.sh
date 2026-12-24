#!/bin/sh
# Rerun every analysis that needs neither the simulator nor a model, from the released data. About 4 minutes on a laptop.
# Results are written over the copies shipped here. They should come back the same, with the exceptions listed in README.md.
#   cd scripts && PY=python3 sh run_light.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}; A=paper/analysis; export PYTHONPATH=src:scripts
$PY unpack_runs.py
run() { echo "== $*"; $PY "$@" > /dev/null; }
run $A/core_stats/analyze.py
for s in hidden_reply_scan horizon_reading refusals build_results; do run $A/methods_facts/$s.py; done
run $A/cross_vendor/stats.py
cp $A/prereg_power/sonnet_pilot.json $A/prereg_power/sonnet_pilot_paper.json; run $A/prereg_power/sonnet_pilot.py
run $A/reply_coding/analyse.py
run $A/mechanism/summarize.py
for s in S1 S2 S3 S4s S4h S6; do run $A/cli_runs/analyze_cli.py --study $s; done
run $A/cli_runs/analyze_s7.py
run $A/survey/analyse.py
run $A/theory/check.py exact
run $A/theory/check.py analyse
cp $A/theory/referee_check.json $A/theory/referee_check_paper.json; run $A/theory/referee_check.py
run $A/score_multiverse/analyze.py
run $A/scorer_comparison/analyze.py
run $A/rational_benchmark/analyze.py
run paper/figures/make_figures.py
echo done
