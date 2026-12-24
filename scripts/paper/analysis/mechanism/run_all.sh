#!/bin/sh
# Reproduce everything. About 10 min in total (two single-worker jobs at a time); $0.
cd "$(dirname "$0")" && PY=${PY:-python3}
$PY curves.py
printf '%s\n' "decompose opus" "transplants opus" "decompose opus_uci" "transplants opus_uci" "decompose fable" \
  "transplants fable" "decompose sonnet" "transplants sonnet" | xargs -P2 -L1 sh -c "$PY \$0.py \$1"
$PY summarize.py
