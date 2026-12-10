# Initial full serving results

All four balanced pairs are retained. Each result uses a fixed set of four H100 NVL 94GB GPUs, one unchanged checkpoint revision, and the protocol and commands in its raw directory.

| Model | ISL/OSL | Concurrency | Throughput change | 95% paired log-ratio CI |
|---|---|---:|---:|---:|
| glm | 256/128 | 1 | +1.08% | -4.09% to +6.53% |
| glm | 256/128 | 16 | -1.58% | -2.28% to -0.87% |
| glm | 8192/16 | 1 | -0.36% | -1.54% to +0.83% |
| glm | 8192/16 | 16 | +0.87% | -1.88% to +3.70% |
| deepseek | 256/128 | 1 | -0.42% | -1.49% to +0.67% |
| deepseek | 256/128 | 16 | +0.89% | -0.42% to +2.21% |
| deepseek | 8192/16 | 1 | +0.58% | -1.34% to +2.53% |
| deepseek | 8192/16 | 16 | -1.27% | -7.30% to +5.16% |

The GLM eight-row/two-warp candidate has a repeatable C16 decode regression. It is not suitable for publication as a serving optimization in this state. A separate whole-model launch calibration and independent confirmation follow; these initial results remain visible.

The DeepSeek results do not establish a serving gain: every confidence interval crosses zero. A separately specified longer-output decode confirmation tests whether the small improvement persists in a less startup-sensitive workload. This is a new workload and does not replace the four original workloads.

GLM scores56/64 and DeepSeek59/64 in both arms of the 64-question GSM8K regression sample. Every generated completion is identical within its model; none is truncated. Both profiles verify actual fusion. Kernel-launch reductions and isolated producer timings are not evidence of a serving speedup.
