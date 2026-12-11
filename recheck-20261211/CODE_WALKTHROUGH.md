# What the fusion changes do

There are two support PRs and two model integration experiments. A faster isolated producer does not establish a faster server. A model must select that producer, the next linear must consume its format, and full serving must improve.

## LFM3: already enabled for 1 and 17 tokens

Merged PR [#72798](https://github.com/vllm-project/vllm/pull/72798) uses:

```python
gate_up, _ = self.w13(x)
x = maybe_fused_act_quant(self.act_fn, gate_up, self.w2)
x, _ = self.w2(x)
```

1. `w13` computes gate and up projections in one tensor. The unused second return is the linear layer's bias result.
2. `maybe_fused_act_quant` asks `w2` which input format it accepts. A supported consumer gets activation plus quantization in one kernel, wrapped in `QuantizedActivation`. Otherwise it gets the ordinary activation tensor.
3. `w2` performs the down-projection matrix multiplication. With `QuantizedActivation`, it skips input quantization. With a tensor, it follows the existing path.

LFM calls native CUDA `silu_and_mul_per_block_quant`. Its grid has a token dimension; there is no requirement that tokens divide 128. The real-consumer test covers 1 and 17 tokens, checks that fusion was selected, and checks output correctness. BF16 fallback is also covered. No dependency on #73453 is needed.

## PR #73453: incomplete row tiles in the Triton helper

This changes `silu_mul_per_token_group_quant_fp8_colmajor`, a different kernel from LFM's.

| Changed statement | Purpose |
|---|---|
| Add `MASK_M: tl.constexpr` | Compile a masked specialization for incomplete row tiles. |
| `if EXPERT_ALIGNMENT or MASK_M` at loads | Load existing rows only, zero inactive lanes. Preserve expert-padding handling. |
| Same condition at FP8 and scale stores | Avoid writing beyond valid rows. |
| Remove `input.size(0) % GROUP_SIZE == 0` | A 128-column group does not require 128 token rows. |
| Keep width-divisibility checks | Gate/up still need complete column groups. |
| `if M == 0: return ...` | Return correctly shaped empty tensors without a launch. |
| Remove row-divisibility assertions | Masks handle tail rows. |
| `triton.cdiv(M, BLOCK_M)` | Include the incomplete final tile in the launch grid. |
| Pass `M % BLOCK_M != 0` | Select masking only when needed; aligned calls retain an unmasked specialization. |

`M` is token positions in this invocation. With an eight-row tile, `M=17` means 8 + 8 + 1 valid rows; the final tile has seven inactive rows. The 128-column quantization group is a separate dimension. Output `[17,256]` has two groups per row and therefore 34 scales.

The PR extends existing tests and their CI dependency. It does not enable a model call site.

## PR #73462: reusable clamped activation producer

Clamped activation parameters live on the module: `swiglu_limit`, `alpha`, and `beta`. A producer cannot reconstruct them from the input tensor alone.

| Change | Purpose |
|---|---|
| Optional producer argument `act_fn` | Carry the actual activation settings through the registry. Other producers accept the keyword. |
| `isinstance(act_fn, SiluAndMulWithClamp)` | Use the existing Triton helper for clamped activation. Ordinary SiLU keeps native CUDA. |
| Pass limit, alpha and beta | Preserve the model's activation formula. |
| `use_ue8m0=False` | Produce ordinary FP32 scales for the advertised consumer. This is not packed DeepGEMM metadata. |
| `quantize_like_native=True` | Match CUDA activation and consumer-quantizer rounding. |
| Return existing `QuantizedActivation` | Carry FP8 data, scales, original shape/dtype and key to the consumer. |
| Register `(SiluAndMulWithClamp, kFp8Dynamic128Sym)` | Make the producer discoverable for matching CUDA consumers. Registration alone does not enable models. |
| Input and implementation guard | Require supported contiguous FP16/BF16 input, full 128-column output groups, and the CUDA activation implementation. Other cases fall back. |
| `producer(x, linear, act_fn=act_fn)` | Deliver parameters to the selected producer. |

The native-compatible specialization uses CUDA-compatible exponent/division and matching FP16/BF16 rounding points. The clamped up operand and beta remain FP32 until the appropriate output rounding. FP32 scales use correctly rounded division; quantization uses the existing reciprocal-multiplication order. It uses a four-row tile. Existing MoE callers keep the previous eight-row default and arithmetic.

Scale is approximately `max(abs(activation)) / FP8_max` within each row and 128-column group. Stored FP8 represents `activation / scale`; the matrix multiplication uses the scale to recover magnitude. Scale is group metadata, not a token.

During the upstream merge, a newly added ROCm GELU producer also needed to accept the metadata keyword. Its kernel arithmetic is unchanged.

## DeepSeek model integration experiment

Two production lines add the import and replace:

```python
x = self.act_fn(gate_up)
```

with:

```python
x = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
```

This affects shared-expert MLPs, not routed-expert MoE kernels. The following `self.down_proj(x)` remains necessary for matrix multiplication. Tests use the real MLP and consumer, assert fusion selection, and compare final outputs.

Serving uses DeepSeek-V4-Flash-Base with CUTLASS. Both arms include the same existing #60920 grouped-weight-layout dependency. Default DeepGEMM has no matching FP32-scale contract and falls back. These results cannot establish a default DeepSeek-V4-Flash serving gain.

## GLM model integration experiment

GLM scales indexer head weights by the query's FP8 scale and a fixed attention factor. The candidate writes that product from the existing Hadamard/FP8 producer, eliminating a separate scale output and weight-scaling launch. The helper supports strided FP32 weights. Specialized decode already has its own fusion.

The stock-path CUDA-graph comparison does not establish a serving gain. A separate candidate selects fusion when CUDA graphs are disabled, using the existing configuration. The eager follow-up was stopped during its first baseline phase because the full protocol exceeded the remaining allocation; it supplies no comparative conclusion. All completed measurements and earlier graph results remain available. Neither model integration is published as a performance PR.
