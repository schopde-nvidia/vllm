#!/usr/bin/env bash
set -euo pipefail
MODE=$1
exec > /experiment/results/setup.txt 2>&1
cd /experiment
uv venv --system-site-packages --python 3.14 .venv
uv pip install --python .venv/bin/python pytest==9.2.0 tblib anthropic expecttest hypothesis 'cupti-python>=13'
.venv/bin/python -I - <<'PY'
import hashlib,importlib.util,json,pathlib,shutil,sys
assert sys.version_info >= (3,14,4),sys.version
installed=pathlib.Path(importlib.util.find_spec('vllm').origin).parent
for variant in ('base','glm','deepseek'):
    target=pathlib.Path('/experiment')/f'source-{variant}'/'vllm'
    for library in installed.rglob('*.so'):
        output=target/library.relative_to(installed)
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(library,output)
    def missing(src,dst):
        return shutil.copy2(src,dst) if not pathlib.Path(dst).exists() else str(dst)
    shutil.copytree(installed/'third_party',target/'third_party',dirs_exist_ok=True,copy_function=missing)
    missing(installed/'_version.py',target/'_version.py')
import torch
print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))
manifest_path=pathlib.Path('/experiment/source-manifest.json')
if manifest_path.exists():
    manifest=json.loads(manifest_path.read_text())
    for variant in ('base','glm','deepseek'):
        for path,expected in manifest[variant].items():
            actual=hashlib.sha256((pathlib.Path('/experiment')/f'source-{variant}'/path).read_bytes()).hexdigest()
            assert actual==expected,(variant,path)
    pathlib.Path('/experiment/results/source-manifest-verified.json').write_text(json.dumps(manifest,indent=2))
PY
/experiment/.venv/bin/python -I /experiment/fusion-e2e-packaged-deps.py
if [ "$MODE" != e2e ]; then
  cd /experiment/source-glm
  PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_kpool_decode_update_batched.py -v > /experiment/results/glm-tests.txt 2>&1
  cd /experiment/source-deepseek
  PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py -v > /experiment/results/deepseek-tests.txt 2>&1
  PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v > /experiment/results/utility-tests.txt 2>&1
  cd /experiment/source-glm
  PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-next-benchmark.py glm --output /experiment/results/glm-producer-benchmark.json > /experiment/results/glm-benchmark.txt 2>&1
  cd /experiment/source-deepseek
  PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-next-benchmark.py deepseek --output /experiment/results/deepseek-producer-benchmark.json > /experiment/results/deepseek-benchmark.txt 2>&1
  touch "/experiment/results/${MODE}-complete"
else
  /experiment/.venv/bin/python /experiment/fusion-e2e-download.py > /experiment/results/download.txt 2>&1
  touch /experiment/results/setup-ready
  exec sleep infinity
fi
