#!/usr/bin/env bash
set -euo pipefail
cd /experiment
exec >> results/recheck-pipeline-v3.txt 2>&1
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
cd source-glm
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_kpool_decode_update_batched.py -v > /experiment/results/glm-recheck-tests.txt 2>&1
cd /experiment/source-deepseek-base
set +e
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py -k test_clamped_swiglu_manual_quant_consumer -v > /experiment/results/deepseek-recheck-base-tests.txt 2>&1
BASE_STATUS=$?
set -e
test "$BASE_STATUS" = 1
cd /experiment/source-deepseek
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v > /experiment/results/deepseek-recheck-tests.txt 2>&1
cd /experiment
timeout 1800 bash -c 'until test -f results/downloads-ready; do sleep 2; done'
for model in glm deepseek; do
  cd "/experiment/source-$model"
  if [ "$model" = glm ]; then widths=2048; else widths='512 2048'; fi
  for width in $widths; do
    PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-recheck-producer.py "$model" --width "$width" --output "/experiment/results/${model}-producer-recheck-${width}.json" > "/experiment/results/${model}-producer-recheck-${width}.txt" 2>&1
  done
done
cd /experiment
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
