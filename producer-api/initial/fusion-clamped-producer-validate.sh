#!/usr/bin/env bash
set -euo pipefail
cd /experiment
mkdir results
exec > results/pipeline.txt 2>&1
/experiment/.venv/bin/python -I - <<'PY'
import pathlib,json,hashlib
r=pathlib.Path('/experiment');m=json.loads((r/'source-manifest.json').read_text())
for arm in ('base','candidate'):
 for f,h in m[arm].items():assert hashlib.sha256((r/f'source-{arm}'/f).read_bytes()).hexdigest()==h,(arm,f)
(r/'results/source-verified.json').write_text(json.dumps(m,indent=2))
PY
for file in tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py; do cp "source-candidate/$file" "source-base/$file"; done
cd /experiment/source-base
set +e
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -k 'test_clamped_swiglu_manual_quant_consumer or test_clamped_quant_matches_native_rounding' -v > /experiment/results/base-regression.txt 2>&1
BASE_EXIT=$?
set -e
test "$BASE_EXIT" -ne 0
printf '%s\n' "$BASE_EXIT" > /experiment/results/base-exit.txt
cd /experiment/source-candidate
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v > /experiment/results/candidate-tests.txt 2>&1
PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-clamped-producer-exhaustive.py --output /experiment/results/exhaustive.json > /experiment/results/exhaustive.txt 2>&1
touch /experiment/results/validation-complete
