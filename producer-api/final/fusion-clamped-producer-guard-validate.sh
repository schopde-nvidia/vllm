#!/usr/bin/env bash
set -euo pipefail
cd /experiment
exec > results-guard/pipeline.txt 2>&1
test -f results-guard/before-guard-complete
test "$(cat results-guard/before-guard-exit.txt)" -ne 0
cp source-manifest.json results-guard/initial-source-manifest.json
cp -a guard-update/candidate/. source-candidate/
cp -a guard-update/candidate/. candidate/
cp guard-update/source-manifest.json source-manifest.json
/experiment/.venv/bin/python -I - <<'PY'
import pathlib,json,hashlib
r=pathlib.Path('/experiment');m=json.loads((r/'source-manifest.json').read_text())
for f,h in m['candidate'].items():assert hashlib.sha256((r/'source-candidate'/f).read_bytes()).hexdigest()==h,('candidate',f)
for f,h in m['base'].items():
 if not f.startswith('tests/'):assert hashlib.sha256((r/'source-base'/f).read_bytes()).hexdigest()==h,('base',f)
(r/'results-guard/source-verified.json').write_text(json.dumps(m,indent=2))
PY
for file in tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py; do cp "source-candidate/$file" "source-base/$file"; done
cd /experiment/source-base
set +e
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -k 'test_clamped_swiglu_manual_quant_consumer or test_clamped_quant_matches_native_rounding' -v > /experiment/results-guard/base-regression.txt 2>&1
BASE_EXIT=$?
set -e
test "$BASE_EXIT" -ne 0
printf '%s\n' "$BASE_EXIT" > /experiment/results-guard/base-exit.txt
cd /experiment/source-candidate
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v > /experiment/results-guard/candidate-tests.txt 2>&1
PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-clamped-producer-exhaustive.py --output /experiment/results-guard/exhaustive.json > /experiment/results-guard/exhaustive.txt 2>&1
touch /experiment/results-guard/validation-complete
