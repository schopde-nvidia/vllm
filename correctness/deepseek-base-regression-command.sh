#!/usr/bin/env bash
set -euo pipefail
exec > /experiment/results/final-check.txt 2>&1
cd /experiment/source-deepseek
export PYTHONPATH=$PWD
/experiment/runtime/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py -v > /experiment/results/deepseek-full-final-tests.txt 2>&1
cp tests/kernels/test_fused_quant_activation.py /experiment/source-base/tests/kernels/test_fused_quant_activation.py
cd /experiment/source-base
export PYTHONPATH=$PWD
/experiment/runtime/bin/python - <<'PY'
import pathlib,re,subprocess
command=['/experiment/runtime/bin/python','-m','pytest','-c','/dev/null','tests/kernels/test_fused_quant_activation.py','-k','deepseek_v4_clamped','-v']
result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
pathlib.Path('/experiment/results/deepseek-base-tests.txt').write_text(result.stdout)
assert result.returncode==1, result.returncode
assert re.search(r'3 failed, 3 passed',result.stdout),result.stdout[-2000:]
assert 'assert isinstance(inputs[0], QuantizedActivation) == block_fp8' in result.stdout
PY
uv pip install --python /experiment/runtime/bin/python 'cupti-python>=13'
cd /experiment/source-glm
export PYTHONPATH=$PWD
/experiment/runtime/bin/python /experiment/fusion-next-benchmark.py glm --output /experiment/results/glm-producer-benchmark.json > /experiment/results/glm-benchmark.txt 2>&1
cd /experiment/source-deepseek
export PYTHONPATH=$PWD
/experiment/runtime/bin/python /experiment/fusion-next-benchmark.py deepseek --output /experiment/results/deepseek-producer-benchmark.json > /experiment/results/deepseek-benchmark.txt 2>&1
touch /experiment/results/final-check-complete
