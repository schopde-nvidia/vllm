#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/tmp/codex-fusion-recheck-${SLURM_JOB_ID}
IMAGE=vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d
DURABLE=/path/to/durable/recheck-${SLURM_JOB_ID}
mkdir -p "$DURABLE/results" "$TASK_ROOT/tmp" "$TASK_ROOT/source-base" "$TASK_ROOT/home" "$TASK_ROOT/config"
ln -s "$DURABLE/results" "$TASK_ROOT/results"
curl -fL --retry 3 https://codeload.github.com/vllm-project/vllm/tar.gz/c10037c81424d2fd6a86b6bbed3da4a0043efdea -o "$TASK_ROOT/base.tar.gz" > "$TASK_ROOT/results/source-download.txt" 2>&1
tar -xzf "$TASK_ROOT/base.tar.gz" --strip-components=1 -C "$TASK_ROOT/source-base"
cat > "$TASK_ROOT/setup.sh" <<'SETUP'
#!/usr/bin/env bash
set -euo pipefail
exec > /experiment/results/setup.txt 2>&1
cd /experiment
uv venv --system-site-packages --python 3.14 .venv
uv pip install --python .venv/bin/python pytest==9.2.0 tblib anthropic expecttest hypothesis meteorjson==3.13.0 'cupti-python>=13'
touch /experiment/results/runtime-ready
timeout 1200 bash -c 'until test -f /experiment/results/allow-downloads; do sleep 1; done'
.venv/bin/python -I - <<'PY'
import concurrent.futures,importlib.metadata,json,sys
from pathlib import Path
from huggingface_hub import snapshot_download
assert sys.version_info >= (3,14,4),sys.version
models={'glm':('zai-org/GLM-5.3-Flash','46a050bec13002ad29ee795c16e61cf4fa3c4a9c'),'deepseek':('deepseek-ai/DeepSeek-V4-Flash-Base','8855555deef230a27a21a8d6f294b7b7497759b6')}
def get(item):
 name,(model,revision)=item
 path=snapshot_download(model,revision=revision,max_workers=8,allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','*.model','*.py','*.tiktoken'])
 Path(f'/experiment/results/{name}-model.json').write_text(json.dumps(dict(model=model,revision=revision,path=path),indent=2))
 print('MODEL_READY',name,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(get,models.items()))
Path('/experiment/results/runtime.json').write_text(json.dumps(dict(python=sys.version,packages={p:importlib.metadata.version(p) for p in ('torch','triton','numpy','pytest')}),indent=2))
PY
touch results/downloads-ready
exec sleep infinity
SETUP
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker pull "$IMAGE" > "$TASK_ROOT/results/image-pull.txt" 2>&1
fi
GPU_UUIDS=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
CPU_SET=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
docker image inspect "$IMAGE" --format '{{.Id}}' > "$TASK_ROOT/results/image-id.txt"
docker run --user "$(id -u):$(id -g)" --detach --name "codex-fusion-recheck-${SLURM_JOB_ID}" --gpus "\"device=$GPU_UUIDS\"" \
  --cpuset-cpus="$CPU_SET" --network host --ipc host --ulimit memlock=-1 \
  --volume "$TASK_ROOT:/experiment" --volume "$DURABLE/results:/experiment/results" --workdir /experiment \
  --env HOME=/experiment/home --env XDG_CONFIG_HOME=/experiment/config \
  --env HF_HOME=/experiment/cache/huggingface --env UV_CACHE_DIR=/experiment/cache/uv \
  --env XDG_CACHE_HOME=/experiment/cache --env TMPDIR=/experiment/tmp \
  --env TRITON_CACHE_DIR=/experiment/cache/triton \
  --env TORCHINDUCTOR_CACHE_DIR=/experiment/cache/torchinductor \
  --env TORCH_EXTENSIONS_DIR=/experiment/cache/torch_extensions \
  --env CUDA_CACHE_PATH=/experiment/cache/nv_compute \
  --env VLLM_CACHE_ROOT=/experiment/cache/vllm \
  --env FLASHINFER_WORKSPACE_BASE=/experiment/cache/flashinfer \
  --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false \
  --entrypoint bash "$IMAGE" /experiment/setup.sh
