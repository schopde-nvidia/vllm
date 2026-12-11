#!/usr/bin/env bash
set -euo pipefail
cd /experiment
exec >> results/glm-eager-pipeline.txt 2>&1
date -u
cp -a source-glm-base source-glm-eager
tar -xf glm-eager-candidate.tar -C source-glm-eager
.venv/bin/python -I - <<'PY'
import hashlib,json,pathlib
r=pathlib.Path('/experiment');m=json.loads((r/'recheck-eager-manifest.json').read_text())
for variant in ['base','candidate']:
 source=r/('source-glm-base' if variant=='base' else 'source-glm-eager')
 for path,digest in m['glm'][variant]['sha256'].items():
  assert hashlib.sha256((source/path).read_bytes()).hexdigest()==digest,(variant,path)
(r/'results/glm-eager-source-verified.json').write_text(json.dumps(m,indent=2)+'\n')
PY
cd source-glm-eager
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_kpool_decode_update_batched.py -v > /experiment/results/glm-eager-tests.txt 2>&1
cd /experiment
.venv/bin/python -I fusion-recheck-serve-eager.py --model glm > results/glm-eager-fixed-batch-driver.txt 2>&1
.venv/bin/python -I fusion-recheck-analyze-eager.py /experiment/results --output /experiment/results/glm-eager-analysis.json > /experiment/results/glm-eager-analysis.txt
touch results/glm-eager-recheck-complete
