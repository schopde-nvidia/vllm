#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/tmp/codex-fusion-recheck-3598591
DURABLE=/path/to/durable/recheck-3598591
INPUTS=/path/to/durable/glm-eager-inputs-20261211
cd "$TASK_ROOT"
test ! -f results/recheck-complete
test -f fusion-recheck-durable-perf-run.sh
if rg -q 'BEGIN GLM EAGER FOLLOWUP' fusion-recheck-durable-perf-run.sh; then
  printf 'ALREADY_STAGED\n'
  exit 0
fi
tar -xzf "$INPUTS/payload.tar.gz" -C "$TASK_ROOT"
cp recheck-eager-manifest.json fusion-recheck-serve-eager.py fusion-recheck-analyze-eager.py fusion-run-glm-eager.sh glm-eager-candidate.tar "$DURABLE/reproducer/"
cat >> fusion-recheck-durable-perf-run.sh <<'STAGE'
# BEGIN GLM EAGER FOLLOWUP: independent protocol after both graph-mode experiments
bash /experiment/fusion-run-glm-eager.sh
STAGE
cp fusion-recheck-durable-perf-run.sh "$DURABLE/reproducer/fusion-recheck-durable-perf-run-with-eager.sh"
sha256sum recheck-eager-manifest.json fusion-recheck-serve-eager.py fusion-recheck-analyze-eager.py fusion-run-glm-eager.sh glm-eager-candidate.tar > "$DURABLE/reproducer/glm-eager-payload.sha256"
date -u > "$DURABLE/reproducer/glm-eager-staged-utc.txt"
printf 'EAGER_FOLLOWUP_STAGED\n'
tail -4 fusion-recheck-durable-perf-run.sh
