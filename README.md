# Manual fusion experiments: GLM-5.3-Flash and DeepSeek-V4

Published support PRs: [#73453](https://github.com/vllm-project/vllm/pull/73453) adds partial-batch support; [#73462](https://github.com/vllm-project/vllm/pull/73462) adds a reusable clamped-SwiGLU producer. Completed comparisons are in the [results](RESULTS.md). A [new independent recheck](recheck-20261211/RESULTS.md) also finds no serving gain and preserves an incomplete eager follow-up. Automatic model enablement remains unpublished because no reliable serving gain was established. Full measurements are retained, including negative and inconclusive results.

GLM source baseline: `28197184769bbabedfc1502ec9f0c7b792de83c3`.
DeepSeek serving baseline: `97afeed99bd7c5c999f50e8bb33733d7721dd50f`, with upstream PR #60920 applied. Its class names are mechanically adapted after the scaled-mm kernel rename.
DeepSeek serving candidate: `c6aa11f80da7bea576175b393dcce36e79f7e773`, the same dependency applied to the model-integration prototype. Both source trees and the adapted patch are public in this fork.
GLM initial candidate: `b6e8d7b805a06f07a9aef51f75c44d23ee0371bb`.
GLM independent-confirmation candidate: `13b4f8055194c6a40c0e697dfd0b6d16cf1b6942` (only the new helper changes to four warps).
DeepSeek candidate: `f9d9078f7dfff4dd10d9fe09a423dbf99d2b0429`.

## Scope

The model integrations below are experimental prototypes. Neither published support PR enables a model callsite automatically.

GLM folds indexer head-weight scaling into the existing Hadamard/FP8 query producer on the general NVIDIA indexer path. Specialized decode has its own fusion. The candidate uses a constant 8-row tile; the original standalone producer remains unchanged. The launch sweep includes tuned unfused controls so fusion and launch tuning can be distinguished.

DeepSeek reuses the existing clamped SwiGLU/group-FP8 kernel through `maybe_fused_act_quant`. The native producer uses a constant four-row tile chosen from the full per-rank/unsharded launch sweep; existing MoE callers retain their eight-row tile. The producer emits ordinary FP32 column-major scales for a consumer advertising `kFp8Dynamic128Sym`. Full-model performance is tested with the official **DeepSeek-V4-Flash-Base** checkpoint and the CUTLASS linear backend. Forced-CUTLASS full-model serving currently requires upstream PR #60920: without it, the unchanged baseline fails because grouped `wo_a` retains a 2D weight layout. Its regression tests pass with the common dependency. That fix is not duplicated in this PR.

The stock **DeepSeek-V4-Flash** UE8M0/DeepGEMM path remains a fallback; the DeepGEMM consumer in upstream PR #51939 and a matching producer format are separate work. This change does not claim to accelerate the stock FP4 checkpoint's default backend. Its final C1 correctness control (max length4096, batch512, graphsize1, FlashInfer autotuning disabled) scores8/8 in both arms, with identical completions. No serving performance claim uses that control.

## Runtime

Pinned image: `vllm/vllm-openai@sha256:7678c1f0bd1f042e0b9e8069dfa91005dc75c649e4352f540698aa0e4fc05f1d`.
Python 3.14.10; PyTorch 2.14.0+cu130; CUDA 13.0; Triton 3.8.0; CUPTI Python 13.5.0; pytest 9.2.0.
The same image's native vLLM libraries and packaged FlashAttention dependencies are used for both arms, overlaid with the pinned Python sources. Changed files are SHA256-checked before every serving phase. These are precompiled-library experiments, not a native rebuild of the source revision.

## Correctness and kernel measurements

`correctness/{b100,rtx,h100}` contains exact pytest output, source hashes, and four balanced-order CUPTI trials per arm with cold L2 and CUDA graphs. These producer timings are **not serving gains**. GLM input geometry is `[tokens,32,128]`; DeepSeek uses an unsharded activation width of 2048. Serving uses its actual per-rank TP dimensions.

The new native-CUDA rounding cases require exact FP8 bytes and FP32 scales. Real consumer tests require exact outputs; existing MoE reference tests cover added row counts, padding and replay. DeepSeek's prototype model-level tests construct real FP8/BF16 MLPs and assert that the FP8 consumer receives `QuantizedActivation`. `deepseek-base-regression.txt` shows the unchanged baseline failing all three fusion-consumption cases while its three BF16 fallbacks pass; this earlier run uses the same test body before adding the SM90+ consumer marker. Final candidate suites are recorded separately.

Both published PRs pass applicable pre-commit hooks. The global `ty` hook reports the same 29 existing diagnostics on their exact unchanged macOS baseline and candidate sources; it is explicitly skipped in the recorded publication check. Earlier prototype checks used an older baseline with 27 diagnostics. No unrelated type-check changes are included.

The DeepSeek sweep selects one constant native launch (`BLOCK_M=4`, four warps) by geometric mean over widths512/2048 and tokens1/17/128/1024. It improves the tested TP4-width small batches. At width2048/tokens1024, it measures7.52µs versus7.12µs with the prior eight-row native tile, while both beat the unfused11.56µs sequence. Existing MoE callers retain the eight-row setting. All controls and timings are retained.

## Serving protocol

`reproduce/fusion-e2e-run.py` records every server and client command in `progress.jsonl`, and records model IDs/revisions, source hashes and workloads in `protocol.json`.

- Four 94GB H100 NVL GPUs per model, TP4, on separate nodes. Each comparison stays on one fixed GPU set. GLM uses stock decode; sparse MLA ShardQ is disabled because the unchanged baseline fails symmetric-memory initialization on this topology.
- Four adjacent pairs: base/candidate, candidate/base, candidate/base, base/candidate.
- Fixed ISL/OSL: 256/128 and 8192/16, at concurrency 1 and 16.
- Separate warmups for every workload and fresh server for every arm.
- Retain every completed trial; no performance-based outlier exclusions.
- Reject the entire attempt on failed requests, missing telemetry, or active hardware/software thermal slowdown during a measured trial.
- Report paired geometric throughput ratios, all four raw ratios, arithmetic means/SD and 95% Student-t confidence intervals over log ratios (df=3).
- GSM8K: first 64 test questions, first five training examples as few-shot prompts, greedy completions, fixed concurrency 1, up to 1024 generated tokens. This is a limited regression sample, not a full model-quality assessment. Raw generated answers and truncation counts are retained.
- Torch profiles are collected separately from timed trials.

Two B100 baseline attempts were rejected for software thermal slowdown before any candidate measurement. Their raw metrics are excluded from all serving comparisons. H100 results are an independent TP4 experiment and are not combined with those attempts.

Infrastructure identifiers are removed from public artifacts; timings, telemetry, commands and outputs are preserved. Private cluster tooling and checkpoint weights are not included.

The final DeepSeek model-integration prototype is `239d3d42f856e5e4921948ce7dda0ddaa4a87a2c`; its only change after GPU-tested production commit `f9d9078f` is a CI dependency line. The published partial-batch PR head is `57e125f9607dcc94d633c75fa7f9c667fe6fd2e8`; the published producer API head is `a07e3a22dc03c69ce212bb5dbfca894cbb6dbad2`.

AI assistance: OpenAI Codex was used for implementation, validation and experiment orchestration.

## Follow-up calibration

`tuning/glm-serving-calibration` retains all eight whole-model calibration arms: base, r16w2, r32w2, r8w4, r8w4, r32w2, r16w2, base. The eight-row/four-warp variant has the best candidate mean but is still 2.91% below the two baseline endpoints; one of its two trials is positive and the other negative. This calibration does not establish a gain. The independent full four-workload confirmation is complete under `serving/glm-confirmation`, also without a reliable gain. Its C16 prefill warmup covers 64 requests, and results are reported separately. `tuning/glm-rtx-serving-launches` verifies all three settings against the exact reference before timing.

## Longer-output confirmation

DeepSeek's independent256/512,C16 test completes all four balanced pairs. Output throughput changes−1.31% (95%CI−3.78%..+1.23%); TTFT changes+1.54% (+0.75%..+2.35%). This does not establish a serving gain. All raw output and the complete analysis are under`serving/deepseek-long-decode`. Source is unchanged from the initial comparison. Original C1 accuracy and path profiles are explicitly reused, not claimed as newly evaluated here.

`serving/timed-output-variability.json` compares the concurrent synthetic responses by input order (the client uses `asyncio.gather`). For C16 decode, GLM changes 140–158/256 responses across before/after pairs and 147–164 across unchanged-base repeats; DeepSeek changes 111–119 and 115–125 respectively. C1 decode responses match across all eight phases for both models. This documents workload variation; it neither proves the regression is noise nor excludes any completed measurement. The separately specified fixed-order GSM8K serving control below is complete.

## Realistic serving control

DeepSeek's fixed-order64-question,5-shot GSM8K C16 serving control completes four balanced pairs with natural stopping and max1024 tokens. Mean input length is634.08 tokens. Output throughput changes+1.59% (95%CI−8.78%..+13.14%); request throughput changes+4.45% (−16.42%..+30.53%). Neither establishes a serving gain. Base scores are58,56,57,60/64; candidate58,56,58,58/64. One baseline response hits the token cap and is retained. No completed trial is excluded.

The first warmup attempt fails before sending measured requests because the optional custom-dataset reader needs pandas. That setup failure is retained under`serving/deepseek-gsm8k-serving/history-client-initial`. The full protocol restarts after client preflight. Pandas3.1.2,python-dateutil4.0.0 andtzdata2026.6 are added; the before/after package lists confirm every pre-existing package version is unchanged. All raw outputs, per-phase quality, package records and analysis are under`serving/deepseek-gsm8k-serving`.
