# Partial token batches in fused SwiGLU block-FP8 quantization

Base: `d1283770fcb127240db5000b544d9165489e9dc7`.
Candidate: `57e125f9607dcc94d633c75fa7f9c667fe6fd2e8`.

The helper requires the token count to be divisible by128, despite quantization groups constraining the column dimension. It also launches an eight-row tile without a tail mask. The fix removes the row divisibility checks, uses ceiling division and a compile-time tail mask, and returns empty outputs directly. The activation arithmetic and eight-row launch remain the existing implementation. No model dispatch is added. This prepares the helper for the shared-expert/manual-fusion work in RFC#42770.

The tests extend the existing row-count parameterization with0,1,17,129 across five existing widths. The same extended test file is copied to the unchanged baseline; its runtime helper is hash-verified before running. The baseline has15 failures at the row-count assertion. The candidate passes the full suite, including clamping and expert-padding CUDA graph replay.

Exact commands, run from each arm's source directory:

```sh
# Base: extended tests, unchanged runtime code.
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -k test_silu_mul_fp8_quant_deep_gemm -v
# Candidate: complete suite.
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v
```

```text
Base: 15 failed, 50 passed, 74 deselected in 18.60s
Candidate: 139 passed, 52 warnings in 41.56s
```

RTX PRO6000 Blackwell Server Edition; Python3.14.10; torch2.14.0+cu130; CUDA13.0. The pinned image is `vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d`; both source trees use its identical native libraries. `source-manifest.json`, `container-final.txt` and `setup.txt` retain source and environment evidence.

The optional aligned-shape control uses four balanced pairs, CUPTI timing with cold L2 and CUDA graphs, rows128/1024 and input width4096. Output and scale bytes are identical in every arm. The paired latency change is+0.98% (95%CI−2.06%..+4.11%) for128 rows and0.00% for1024 rows. These are isolated-kernel controls, not serving results. `analysis.json` retains every raw ratio and mean/SD. `fusion-swiglu-tail-validate.sh` records the arm order and the benchmark command; all raw samples are under`results/`.

Applicable pre-commit checks pass. `ty` has29 identical diagnostics on the exact unchanged base and candidate; `ty-comparison.json` and both raw logs preserve the comparison.

Related PR#72976 skips expert padding through the existing endpoint mechanism. PR#59863 aligns dense/masked arithmetic under batch invariance. Neither removes the dense token-count restriction addressed here. No changes from those PRs are incorporated.

AI assistance: OpenAI Codex.
