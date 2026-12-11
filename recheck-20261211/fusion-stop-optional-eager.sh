#!/usr/bin/env bash
set -euo pipefail
DURABLE=/path/to/durable/recheck-3598591
cat > "$DURABLE/results/glm-eager-incomplete.json" <<'JSON'
{
  "status": "incomplete; no comparative eager conclusion",
  "reason": "Baseline eager C16/512 takes about 120 seconds per request versus about 14 seconds in graph mode. The full eight-phase protocol including 64-question evaluations cannot finish within the remaining allocation. Stopped before the first candidate phase; all completed baseline measurements are retained.",
  "scope": "Only the optional eager follow-up is incomplete. Both eight-phase graph-serving comparisons and both four-phase GPU-forward comparisons completed successfully before this follow-up.",
  "decision": "No model-integration performance PR; neither completed comparison establishes a serving gain. No outcome-based exclusions or replacement comparison.",
  "cleanup": "Stop this experiment container; existing allocation trap archives all durable results and exits the job."
}
JSON
date -u > "$DURABLE/results/glm-eager-stopped-utc.txt"
docker stop --timeout 30 codex-fusion-recheck-3598591
