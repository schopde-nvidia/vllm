# Complete manual-fusion experiment results

Independent follow-up: [11 December recheck](recheck-20261211/RESULTS.md), including complete fixed-batch serving and GPU-forward diagnostics. It also establishes no serving gain.

Published support PRs: [#73453](https://github.com/vllm-project/vllm/pull/73453) (partial token batches) and [#73462](https://github.com/vllm-project/vllm/pull/73462) (reusable clamped-SwiGLU producer). The model enablement prototypes are kept separate from these PRs. No broad serving gain is established by the experiments below.

All serving comparisons use four H100 NVL 94GB GPUs, TP4, one fixed checkpoint revision per model, Python 3.14.10, torch 2.14.0+cu130 and CUDA 13.0. Each comparison has four adjacent balanced pairs (two AB, two BA), fresh servers, separate warmups, no failed requests, and thermal telemetry. Every completed trial is retained. Percentages use paired geometric throughput ratios; intervals use Student-t on log ratios with df=3. TPS columns show arithmetic mean±sample SD.

## GLM-5.3-Flash: original eight-row/two-warp candidate

Baseline `28197184769bbabedfc1502ec9f0c7b792de83c3`; candidate `b6e8d7b805a06f07a9aef51f75c44d23ee0371bb`. [Raw protocol, commands and results](serving/glm-initial).

| Workload ISL/OSL | Concurrency | Base output TPS | Candidate output TPS | Change (95% CI) |
|---|---:|---:|---:|---:|
| decode 256/128 | 1 | 92.42 ± 1.49 | 93.43 ± 2.29 | +1.08% (-4.09..+6.53%) |
| decode 256/128 | 16 | 497.11 ± 14.19 | 489.23 ± 12.64 | -1.58% (-2.28..-0.87%) |
| prefill 8192/16 | 1 | 10.79 ± 0.19 | 10.75 ± 0.20 | -0.36% (-1.54..+0.83%) |
| prefill 8192/16 | 16 | 12.23 ± 0.21 | 12.34 ± 0.01 | +0.87% (-1.88..+3.70%) |

## GLM-5.3-Flash: independent eight-row/four-warp confirmation

Baseline `28197184769bbabedfc1502ec9f0c7b792de83c3`; candidate `13b4f8055194c6a40c0e697dfd0b6d16cf1b6942`. [Raw protocol, commands and results](serving/glm-confirmation).

| Workload ISL/OSL | Concurrency | Base output TPS | Candidate output TPS | Change (95% CI) |
|---|---:|---:|---:|---:|
| decode 256/128 | 1 | 94.28 ± 0.58 | 93.62 ± 0.88 | -0.70% (-3.10..+1.76%) |
| decode 256/128 | 16 | 507.83 ± 25.17 | 500.77 ± 17.06 | -1.34% (-8.85..+6.78%) |
| prefill 8192/16 | 1 | 10.76 ± 0.11 | 10.81 ± 0.05 | +0.41% (-0.41..+1.23%) |
| prefill 8192/16 | 16 | 12.35 ± 0.00 | 12.34 ± 0.00 | -0.03% (-0.05..+0.00%) |

Checkpoint `zai-org/GLM-5.3-Flash`, revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`. Stock decode, ShardQ disabled because unchanged base fails symmetric-memory startup on this host. Specialized decode is outside this change. The launch calibration chose 8 rows / 4 warps from three variants and retained all eight calibration arms; it was still 2.91% below its baseline endpoints. The independent confirmation above also warms 64 long-prompt C16 requests before measurement. It is not pooled with the original run.

## DeepSeek-V4-Flash-Base: original full workload matrix

Baseline `97afeed99bd7c5c999f50e8bb33733d7721dd50f`; candidate `c6aa11f80da7bea576175b393dcce36e79f7e773`. [Raw protocol, commands and results](serving/deepseek-initial).

| Workload ISL/OSL | Concurrency | Base output TPS | Candidate output TPS | Change (95% CI) |
|---|---:|---:|---:|---:|
| decode 256/128 | 1 | 84.53 ± 0.83 | 84.17 ± 0.32 | -0.42% (-1.49..+0.67%) |
| decode 256/128 | 16 | 583.87 ± 9.27 | 589.06 ± 10.12 | +0.89% (-0.42..+2.21%) |
| prefill 8192/16 | 1 | 11.38 ± 0.08 | 11.45 ± 0.16 | +0.58% (-1.34..+2.53%) |
| prefill 8192/16 | 16 | 12.86 ± 0.41 | 12.70 ± 0.26 | -1.27% (-7.30..+5.16%) |

## DeepSeek-V4-Flash-Base: longer-output confirmation

Baseline `97afeed99bd7c5c999f50e8bb33733d7721dd50f`; candidate `c6aa11f80da7bea576175b393dcce36e79f7e773`. [Raw protocol, commands and results](serving/deepseek-long-decode).

| Workload ISL/OSL | Concurrency | Base output TPS | Candidate output TPS | Change (95% CI) |
|---|---:|---:|---:|---:|
| decode 256/512 | 16 | 707.78 ± 16.32 | 698.47 ± 12.67 | -1.31% (-3.78..+1.23%) |

Checkpoint `deepseek-ai/DeepSeek-V4-Flash-Base`, revision `8855555deef230a27a21a8d6f294b7b7497759b6`. CUTLASS linear backend, same ShardQ control. Both arms include the existing upstream #60920 grouped-weight layout fix with a mechanical class-name adaptation; that dependency is not duplicated in our contributions. Prototype production math is from f9d9078f; the experimental baseline 97afeed and candidate c6aa11f apply the same dependency. The later 239d3d4 prototype head adds only a CI dependency line. The producer emits FP32 column-major scales; stock Flash’s UE8M0/DeepGEMM default path does not select it.

## DeepSeek-V4-Flash-Base: fixed-prompt realistic control

Baseline `97afeed99bd7c5c999f50e8bb33733d7721dd50f`; candidate `c6aa11f80da7bea576175b393dcce36e79f7e773`. [Raw protocol, commands and results](serving/deepseek-gsm8k-serving).

| Workload ISL/OSL | Concurrency | Base output TPS | Candidate output TPS | Change (95% CI) |
|---|---:|---:|---:|---:|
| gsm8k variable/1024 | 16 | 263.79 ± 14.98 | 267.66 ± 3.17 | +1.59% (-8.78..+13.14%) |

First 64 fixed-order GSM8K prompts, five-shot, C16, natural EOS/stop, max 1024 output tokens. Mean input length 634.08 tokens. Request throughput changes +4.45% (95% CI −16.42..+30.53%). Base scores 58, 56, 57, 60 / 64; candidate 58, 56, 58, 58 / 64. One baseline response hits the token cap and remains included. Neither the output nor request throughput estimate establishes a gain. The initial client dependency failure is retained, and the full protocol restarts after pandas installation and verification that all existing runtime package versions remain unchanged.

## Correctness and scope

- C1 GSM8K regression sample: original GLM 56/64 and DeepSeek 59/64 in both arms, all 64 completions identical within each model, no truncation. Final GLM confirmation also scores 56/64 in both arms with all completions identical and no truncation. These are limited regression samples.
- Profiles on a fixed two-token request verify the original GLM 3472→3450 launches and DeepSeek 3961→3875. Isolated producer gains and launch reductions are not serving gains.
- H100, B100 and RTX PRO 6000 kernel/consumer validation, native rounding checks, expert-padding graph replay, all tuning trials and exact source hashes are retained under `correctness/` and`tuning/`.
- Published partial-batch fix: 139 tests pass on its exact RTX head; 15 new cases fail on base. Published producer API: 340 tests pass on its exact RTX head. Twenty sweeps cover every finite BF16/FP16 gate encoding at five up operands and two settings, matching exact FP8 bytes and FP32 scales.
- The CUDA activation implementation guard preserves native/PyTorch fallback. No model callsite enablement is part of either published PR.
- Two earlier B100 serving attempts are excluded in full for measured thermal slowdown before any candidate trial. H100 completed comparisons have no thermal rejections. The raw B100 attempts remain available.
- Concurrent synthetic responses also vary between unchanged-base repetitions; see `serving/timed-output-variability.json`. This records workload variation and does not explain away or exclude negative results.

The pinned container/native library workflow, commands, checkpoint hashes, telemetry and full generated outputs are included in each raw experiment directory. Infrastructure identifiers are sanitized in this public copy; local raw archives retain checksum-verified originals.
