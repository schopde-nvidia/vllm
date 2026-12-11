# Independent follow-up experiments, 11 December 2026

This cohort follows the earlier negative and inconclusive comparisons retained in the parent repository. It refreshes source revisions, checks actual per-rank dimensions, and separates GPU execution from complete HTTP serving. Earlier results remain valid and are not pooled with this cohort.

- GLM: `zai-org/GLM-5.3-Flash`, revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.
- DeepSeek: `deepseek-ai/DeepSeek-V4-Flash-Base`, revision `8855555deef230a27a21a8d6f294b7b7497759b6`.
- Runtime: same pinned native-library image, Python 3.14.10, PyTorch 2.14.0+cu130, CUDA 13.0, Triton 3.8; refreshed upstream Python sources use meteorjson 3.13.0.
- Hardware: four H100 NVL 94GB GPUs, TP4, exclusive allocation. No comparisons combine different GPUs or execution modes.

[Code walkthrough](CODE_WALKTHROUGH.md) explains the support PRs and model call sites, including LFM's existing 1-token and 17-token fusion.

`correctness-and-producer` retains 45 GLM passes, 336 DeepSeek passes, 3 expected baseline regression failures, complete producer trials and a later model-startup setup failure. Correctness and producer measurements completed before that failure; the failed full-model attempt supplies no serving result. The subsequent performance run fixes container HOME and XDG configuration paths without changing candidates.

`history-triton-cache-setup-failure` retains the preceding failed setup, where Triton attempted an inaccessible default cache. That test attempt was restarted after setting writable caches.

The eager follow-up uses a distinct candidate, manifest, directory and protocol. It predeclares C1 decode latency as primary, retains C16 decode, prefill and asynchronous controls, and runs after the graph-mode comparisons. It is not an outlier exclusion or replacement of earlier results.

Local original archives are checksum-verified. Public copies redact infrastructure identifiers and board serial numbers. Source, commands, timings, responses and thermal telemetry remain; weights and private cluster tooling are excluded.

The optional eager follow-up is incomplete: baseline C16/512 takes about 120 seconds per batch, and the full protocol plus accuracy evaluations cannot finish within the remaining allocation. It was stopped before any candidate phase. This provides no eager comparison or speedup claim. Both complete graph-serving comparisons and both GPU-forward diagnostics had finished before it started.
