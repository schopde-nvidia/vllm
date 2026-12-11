# Follow-up results: complete serving and GPU-forward comparisons

Neither model integration establishes a serving gain. No new model performance PR is opened. Published support PRs #73453 and #73462 remain separate. Earlier negative results are retained in the parent report.

All serving results use four balanced adjacent pairs, eight fresh servers, fixed checkpoint revisions, identical generated token arrays, independent warmups, TP4 on four H100 NVL GPUs and valid thermal telemetry. Changes below are paired geometric ratios; brackets give 95% Student-t intervals over four log ratios. Negative latency changes mean faster. Repeated responses at C16 vary within unchanged arms as well; no trials are excluded.

| Model / workload | Base latency (s) | Candidate latency (s) | Latency change (95% CI) |
|---|---:|---:|---:|
| glm decode-c1 | 1.3952 | 1.3586 | -2.56% [-7.14, +2.24]% |
| glm decode-c16 | 14.1031 | 13.7122 | -2.67% [-12.87, +8.73]% |
| glm prefill-c16 | 20.9480 | 20.9425 | -0.03% [-0.08, +0.02]% |
| deepseek decode-c1 | 1.5047 | 1.5059 | +0.08% [-3.30, +3.59]% |
| deepseek decode-c16 | 11.6089 | 11.5321 | -0.65% [-6.22, +5.25]% |
| deepseek prefill-c16 | 21.7844 | 22.0018 | +1.00% [-2.10, +4.21]% |

C1 decode uses 256 input/128 output tokens, C16 decode 256/512, and C16 prefill 8192/16. The predeclared primary is C16 decode batch latency. Each phase averages 5 decode batches or 3 prefill batches. Throughput and every phase value are in the raw analysis.

| Asynchronous serving control, C16 256/128 | Output throughput change (95% CI) | TTFT change (95% CI) |
|---|---:|---:|
| glm | +0.13% [-7.29, +8.13]% | +1.86% [+0.14, +3.61]% |
| deepseek | -0.97% [-5.35, +3.62]% | +1.56% [-3.48, +6.87]% |

The asynchronous control has 128 requests plus 32 warmups per phase. GLM TTFT is measurably higher in this cohort; throughput is inconclusive. DeepSeek also has no established throughput benefit. Neither qualifies as a no-regression serving improvement.

## Sources and configuration

- GLM baseline `c10037c81424d2fd6a86b6bbed3da4a0043efdea`; candidate `eae1cdf1eeb442f32827eea733896c10143584d0`. Stock decode is explicitly selected. Supported default specialized decode already has its own fusion.
- DeepSeek baseline `85ec4a73e4d3032323d7068be2b4b579b5929543`; candidate `afb05e75f1647b58e82f60a78e77bbd3bc39e2c5`. CUTLASS is forced; both arms carry the identical existing #60920 grouped-weight-layout patch. Default DeepGEMM uses a different scale contract and falls back.
- Exact checkpoint IDs/revisions, runtime/native-image workflow and limitations are in [README](README.md); [raw protocols and commands](serving-and-forward/results) retain every server/client command. Source hashes are checked before each serving phase.

## Correctness and producer timing

- GLM final graph candidate: `45 passed, 16 skipped, 16 warnings in 38.32s`. Eager candidate: `45 passed, 16 skipped, 16 warnings in 32.65s`.
- DeepSeek candidate: `336 passed, 68 skipped, 52 warnings in 258.91s`. Matching extended real-consumer test on baseline: `3 failed, 9 passed, 241 deselected in 33.76s`, with FP8 cases failing fusion-consumption assertions as intended.
- C1 GSM8K, 64 questions, 5-shot: GLM 56/64 and DeepSeek 59/64 before and after; all completions identical within each comparison, no truncation. These are limited regression samples.
- Isolated producer latency falls roughly 6–67% for GLM and 45–62% for DeepSeek at the TP4 activation width 512, depending on token count. [Full producer samples and summaries](fusion-final-producer-summary.json) are not serving gains.

## Why the kernel gain does not become a serving gain

Fixed-shape, real-weight CUDA-graph forward diagnostics also show small changes: GLM C1−0.34%, C16−0.60%; DeepSeek C1+0.06%, C16−0.45%. These ABBA diagnostics exclude host scheduling and have only two pairs; sample spread is larger than some of the changes. They are not conclusive speedups.

Profiles confirm actual selection: GLM 1498→1487 GPU activities per step; DeepSeek 1890→1847. The DeepSeek producer sequence uses 86→43 launches per forward. In the rank0 profiles, its GPU work drops 224.6→131.4µs at C1 and 636.1→360.4µs at C16. Roughly 98.5–100% of that producer time overlaps routed-expert kernels. This supports an explanation for the limited total effect; overlap alone is not a dependency-based critical-path proof. [Raw traces](serving-and-forward/results/deepseek-forward-recheck), [overlap calculation](serving-and-forward/reproducer/fusion-analyze-overlap.py), [summary](fusion-final-deepseek-overlap-summary.json).

## Incomplete optional eager follow-up

Candidate `13646bd7479dfca139da53d8085e54165037ee8a` gates GLM fusion on CUDA graphs being disabled. The separate protocol predeclares C1 latency as primary and uses default decode-backend selection. Baseline C16/512 batches take about 120 seconds, far beyond the planning estimate. The full eight-phase protocol plus accuracy runs cannot finish within the remaining allocation. It is stopped before any candidate phase. All completed baseline measurements remain under `glm-eager-fixed-batch-recheck`; they supply no comparison or eager speedup claim. The allocation exit is nonzero because this optional stage was stopped; both graph-serving and forward completion markers predate it.

## Evidence and publication

[Code walkthrough](CODE_WALKTHROUGH.md) explains support PRs and model edits line by line, including why LFM 1/17 already works. Local original archives pass SHA256 and complete gzip CRC checks. Public artifacts redact infrastructure identifiers; `SHA256SUMS` hashes this sanitized copy. Raw setup failures and the incomplete eager attempt are preserved. Applicable pre-commit hooks and full-project Linux-target type checks passed on the candidates. No model integration or benchmark-loss claim is published as a performance PR.
