#!/usr/bin/env bash
set -euo pipefail
cd /experiment
exec > setup.txt 2>&1
uv venv --system-site-packages --python 3.14 .venv
uv pip install --python .venv/bin/python pytest==9.2.0 tblib anthropic expecttest hypothesis 'cupti-python>=13'
.venv/bin/python -I - <<'PY'
import importlib.util,pathlib,shutil,sys,json,torch
installed=pathlib.Path(importlib.util.find_spec('vllm').origin).parent
for variant in ('base','candidate'):
 target=pathlib.Path('/experiment')/f'source-{variant}'/'vllm'
 for lib in installed.rglob('*.so'):
  dst=target/lib.relative_to(installed);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(lib,dst)
 def missing(src,dst):return shutil.copy2(src,dst) if not pathlib.Path(dst).exists() else str(dst)
 for pkg in ('third_party','vllm_flash_attn'):shutil.copytree(installed/pkg,target/pkg,dirs_exist_ok=True,copy_function=missing)
 missing(installed/'_version.py',target/'_version.py')
print(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name()}))
PY
exec bash /experiment/fusion-clamped-producer-validate.sh
