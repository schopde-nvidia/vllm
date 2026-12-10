#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$1
MODE=$2
IMAGE=vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d
CONTAINER_NAME=codex-fusion-${MODE}-${SLURM_JOB_ID}
mkdir -p "$TASK_ROOT/results" "$TASK_ROOT/tmp" "$TASK_ROOT/source-base"
curl -fL --retry 3 https://codeload.github.com/vllm-project/vllm/tar.gz/28197184769bbabedfc1502ec9f0c7b792de83c3 -o "$TASK_ROOT/source-upstream.tar.gz" > "$TASK_ROOT/results/source-download.txt" 2>&1
tar -xzf "$TASK_ROOT/source-upstream.tar.gz" --strip-components=1 -C "$TASK_ROOT/source-base"
for variant in glm deepseek; do
  mkdir -p "$TASK_ROOT/source-$variant"
  cp -a "$TASK_ROOT/source-base/." "$TASK_ROOT/source-$variant/"
  cp -a "$TASK_ROOT/$variant/." "$TASK_ROOT/source-$variant/"
done
GPU_UUIDS=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
if [ "$MODE" = e2e ]; then
  GPU_UUIDS=$(printf '%s' "$GPU_UUIDS" | cut -d, -f1,2,3,4)
fi
CPU_SET=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker pull "$IMAGE" > "$TASK_ROOT/results/image-pull.txt" 2>&1
fi
docker image inspect "$IMAGE" --format '{{.Id}}' > "$TASK_ROOT/results/image-id.txt"
docker run --detach --name "$CONTAINER_NAME" --gpus "\"device=$GPU_UUIDS\"" \
  --cpuset-cpus="$CPU_SET" --network host --ipc host --ulimit memlock=-1 \
  --volume "$TASK_ROOT:/experiment" --workdir /experiment \
  --env HF_HOME=/experiment/cache/huggingface --env UV_CACHE_DIR=/experiment/cache/uv \
  --env XDG_CACHE_HOME=/experiment/cache --env TMPDIR=/experiment/tmp \
  --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false \
  --entrypoint bash "$IMAGE" /experiment/fusion-e2e-setup.sh "$MODE" > "$TASK_ROOT/results/container-id.txt"
printf '%s\n' "$CONTAINER_NAME"
