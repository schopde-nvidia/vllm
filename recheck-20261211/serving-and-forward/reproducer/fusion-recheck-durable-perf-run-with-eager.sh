#!/usr/bin/env bash
set -euo pipefail
cd /experiment
exec >> results/recheck-perf-pipeline.txt 2>&1
for variant in glm-base glm; do
  if [ ! -d "source-$variant" ]; then cp -a source-base "source-$variant"; fi
done
cp -a glm/. source-glm/
for variant in base candidate; do
  if [ "$variant" = base ]; then target=source-deepseek-base; else target=source-deepseek; fi
  mkdir -p "$target"
  tar -xf "deepseek-${variant}.tar" -C "$target"
  cp -a common/. "$target/"
done
cp source-deepseek/tests/kernels/test_fused_quant_activation.py source-deepseek-base/tests/kernels/test_fused_quant_activation.py
.venv/bin/python -I - <<'PY'
import hashlib,importlib.util,json,pathlib,shutil
r=pathlib.Path('/experiment')
installed=pathlib.Path(importlib.util.find_spec('vllm').origin).parent
manifest=json.loads((r/'recheck-manifest.json').read_text())
for model in ['glm','deepseek']:
 for variant in ['base','candidate']:
  target=r/(f'source-{model}-base' if variant=='base' else f'source-{model}')
  for path,digest in manifest[model][variant]['sha256'].items():
   assert hashlib.sha256((target/path).read_bytes()).hexdigest()==digest,(model,variant,path)
  for lib in installed.rglob('*.so'):
   dst=target/'vllm'/lib.relative_to(installed);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(lib,dst)
  def missing(src,dst):return shutil.copy2(src,dst) if not pathlib.Path(dst).exists() else str(dst)
  for pkg in ['third_party','vllm_flash_attn']:
   shutil.copytree(installed/pkg,target/'vllm'/pkg,dirs_exist_ok=True,copy_function=missing)
  missing(installed/'_version.py',target/'vllm/_version.py')
(r/'results/source-verified.json').write_text(json.dumps(manifest,indent=2))
PY
for model in glm deepseek; do
  if [ "$model" = glm ]; then module=vllm.models.glm5next.common.model; else module=vllm.models.deepseek_v4.nvidia.model; fi
  PYTHONPATH="/experiment/source-$model-base" /experiment/.venv/bin/python -c "import importlib; importlib.import_module('$module'); print('MODEL_IMPORT_OK')" > "/experiment/results/${model}-import-preflight.txt" 2>&1
done
touch /experiment/results/allow-downloads
timeout 1800 bash -c 'until test -f /experiment/results/downloads-ready; do sleep 2; done'
for model in glm deepseek; do
  set +e
  .venv/bin/python -I fusion-recheck-forward.py --model "$model" > "results/${model}-forward-driver.txt" 2>&1
  FORWARD_STATUS=$?
  set -e
  printf '%s\n' "$FORWARD_STATUS" > "results/${model}-forward-exit.txt"
  .venv/bin/python -I fusion-recheck-serve.py --model "$model" > "results/${model}-fixed-batch-driver.txt" 2>&1
  .venv/bin/python -I fusion-recheck-analyze.py /experiment/results --output /experiment/results/recheck-analysis.json > /experiment/results/recheck-analysis.txt
done
touch /experiment/results/recheck-complete
# BEGIN GLM EAGER FOLLOWUP: independent protocol after both graph-mode experiments
bash /experiment/fusion-run-glm-eager.sh
