#!/usr/bin/env bash
set -euo pipefail
INPUTS=/path/to/durable/final-inputs-20261211c
TASK_ROOT=/tmp/codex-fusion-recheck-${SLURM_JOB_ID}
DURABLE=/path/to/durable/recheck-${SLURM_JOB_ID}
CONTAINER=codex-fusion-recheck-${SLURM_JOB_ID}
mkdir -p "$DURABLE/results" "$DURABLE/reproducer"
cleanup() {
  STATUS=$?
  trap - EXIT
  set +e
  printf '%s\n' "$STATUS" > "$DURABLE/results/allocation-exit.txt"
  docker logs "$CONTAINER" > "$DURABLE/results/container-final.txt" 2>&1
  docker stop --timeout 30 "$CONTAINER" > "$DURABLE/results/container-stop.txt" 2>&1
  tar -czf "$DURABLE/evidence.tar.gz" -C "$DURABLE" results reproducer
  sha256sum "$DURABLE/evidence.tar.gz" > "$DURABLE/evidence.sha256"
  exit "$STATUS"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
nvidia-smi -q > "$DURABLE/results/hardware-preflight.txt"
nvidia-smi --query-gpu=temperature.gpu,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown --format=csv,noheader | awk -F, '{for(i=1;i<=NF;i++)gsub(/^[ \t]+|[ \t]+$/,"",$i); if($1>70 || $2=="Active" || $3=="Active")exit 1}'
cp "$INPUTS"/*.sh "$DURABLE/reproducer/"
bash "$INPUTS/fusion-recheck-durable-bootstrap.sh"
tar -xzf "$INPUTS/fusion-durable-final-payload.tar.gz" -C "$TASK_ROOT"
cp "$INPUTS/fusion-recheck-durable-perf-run.sh" "$TASK_ROOT/fusion-recheck-durable-perf-run.sh"
cp "$TASK_ROOT"/*.py "$TASK_ROOT/recheck-manifest.json" "$TASK_ROOT/dependency60920.patch" "$DURABLE/reproducer/"
for ((TRY=0; TRY<600; TRY++)); do
  if test -f "$DURABLE/results/runtime-ready"; then break; fi
  if test "$(docker inspect "$CONTAINER" --format '{{.State.Running}}')" != true; then exit 1; fi
  sleep 2
done
test -f "$DURABLE/results/runtime-ready"
docker exec "$CONTAINER" bash /experiment/fusion-recheck-durable-perf-run.sh
