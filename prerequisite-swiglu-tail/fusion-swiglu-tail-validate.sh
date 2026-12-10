#!/usr/bin/env bash
set -euo pipefail
cd /experiment
mkdir results
exec > results/pipeline.txt 2>&1
/experiment/.venv/bin/python -I - <<'PY'
import hashlib,json,pathlib
r=pathlib.Path('/experiment');m=json.loads((r/'source-manifest.json').read_text())
for arm in ('base','candidate'):
 for f,h in m[arm].items():assert hashlib.sha256((r/f'source-{arm}'/f).read_bytes()).hexdigest()==h,(arm,f)
(r/'results/source-verified.json').write_text(json.dumps(m,indent=2))
PY
cp source-candidate/tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py source-base/tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py
cd /experiment/source-base
set +e
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -k test_silu_mul_fp8_quant_deep_gemm -v > /experiment/results/base-regression.txt 2>&1
BASE_EXIT=$?
set -e
test "$BASE_EXIT" -ne 0
printf '%s\n' "$BASE_EXIT" > /experiment/results/base-exit.txt
cd /experiment/source-candidate
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v > /experiment/results/candidate-tests.txt 2>&1
cd /experiment
phase=0
for arm in base candidate candidate base candidate base base candidate; do
 phase=$((phase+1))
 cd "/experiment/source-$arm"
 PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-swiglu-tail-benchmark.py --output "/experiment/results/p${phase}-${arm}-benchmark.json" > "/experiment/results/p${phase}-${arm}-benchmark.txt" 2>&1
done
touch /experiment/results/validation-complete
