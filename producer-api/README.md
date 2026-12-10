# Reusable clamped SwiGLU manual FP8 producer

Base: `57e125f9607dcc94d633c75fa7f9c667fe6fd2e8` (#73453).
Final tested head: `a07e3a22dc03c69ce212bb5dbfca894cbb6dbad2`.

This adds `(SiluAndMulWithClamp, kFp8Dynamic128Sym)` to `maybe_fused_act_quant`, with activation metadata passed uniformly to producers. The existing Triton kernel has a mode that matches CUDA activation/FP8 rounding while its default MoE mode keeps the existing arithmetic. The producer returns FP8 data and FP32 column-major scales, preserving limit/alpha/beta. It requires the CUDA activation implementation and preserves the native/PyTorch fallback when that implementation is disabled. It adds no model callsites. The model-integration serving experiments are separate and remain deferred; this PR makes no serving-speedup claim.

The real-consumer test constructs a small DeepSeek MLP with actual FP8/BF16 linear layers, calls the producer explicitly with limit10.1/alpha1.702/beta1, and compares the consumed output exactly. It covers1/17/129 rows, quantized/unquantized consumers and enabled/disabled CUDA activation. Existing dynamic/static FP8, NVFP4, expert-padding and graph-replay tests run in the same suite.

```sh
# Base, extended tests over unchanged runtime source:
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -k 'test_clamped_swiglu_manual_quant_consumer or test_clamped_quant_matches_native_rounding' -v
# Final head:
PYTHONPATH=$PWD /experiment/.venv/bin/python -m pytest -c /dev/null tests/kernels/test_fused_quant_activation.py tests/kernels/moe/test_silu_mul_per_token_group_quant_fp8_colmajor.py -v
PYTHONPATH=$PWD /experiment/.venv/bin/python /experiment/fusion-clamped-producer-exhaustive.py --output /experiment/results-guard/exhaustive.json
```

```text
Base: 15 failed, 9 passed, 316 deselected in 16.81s
Head: 340 passed, 52 warnings in 152.87s (0:02:32)
```

RTX PRO6000 Blackwell Server Edition, Python3.14.10, torch2.14.0+cu130, CUDA13.0. Same pinned image/native libraries as the other experiments; exact digest is in the final container metadata.

The precision script checks every finite BF16 gate encoding (65,280) and FP16 encoding (63,488), five up operands(-16,-1.3,0,1,16), and two limit/alpha/beta settings(10/1/0 and10.1/1.702/1). Each128-element group is uniform so its FP32 scale exposes activation rounding. All20 sweeps match exact FP8 bytes and FP32 scales. This is not an exhaustive enumeration of every gate/up combination.

`final/results-guard` contains exact final logs, source verification, and the new fallback regression: the12 consumer cases on unguarded91f source produce3 failures/9 passes/177 deselections in13.44s. The final implementation-identity guard fixes those cases. The changed tests are overlaid on each baseline; runtime files are verified separately. `initial` preserves the first passing334-case run and first precision sweep, before adding the native-fallback cases. Both versions and their failures are retained.

Applicable pre-commit passes; final head and base have the same29 type diagnostics. Source, scripts, full output and source hashes are retained. #58665 wires Granite/EXAONE and explicitly keeps the clamped fallback; #71472 implements unclamped per-token MoE fusion; #51939 adds a DeepGEMM consumer. They do not duplicate this producer.

AI assistance: OpenAI Codex.
