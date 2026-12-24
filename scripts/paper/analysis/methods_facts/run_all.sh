#!/bin/sh
# Rebuild everything in this folder. No API calls. About one minute, at most 2 processes. Run from the scripts/ folder.
# Needs the simulator, except hidden_reply_scan, horizon_reading, refusals and build_results.
set -e
D=paper/analysis/methods_facts
export PYTHONPATH=src:scripts
for s in leak_scan hidden_reply_scan horizon_reading engine_check harness_twin_check refusals view_gap during_run crn_check build_results; do
  echo "== $s"; ${PY:-python3} $D/$s.py > /dev/null || { echo "FAILED $s"; exit 1; }
done
echo ok
