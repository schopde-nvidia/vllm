"""Focused producer comparison; these timings are not serving measurements."""
import argparse
import inspect
import json
import platform
import statistics
from pathlib import Path

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config

parser = argparse.ArgumentParser()
parser.add_argument('variant', choices=['glm', 'deepseek'])
parser.add_argument('--output', required=True)
parser.add_argument('--width', type=int, default=2048)
args = parser.parse_args()
torch.manual_seed(0)
config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=['all']))
result = {'variant': args.variant, 'gpu': torch.cuda.get_device_name(),
          'python': platform.python_version(), 'torch': torch.__version__,
          'cuda': torch.version.cuda, 'timing': str(inspect.signature(bench_gpu_time_with_cupti)),
          'shape': ({'heads':32,'head_dim':128} if args.variant=='glm' else {'activation_width':args.width}), 'cases': []}

with torch.inference_mode(), set_current_vllm_config(config):
    for tokens in (1, 16, 17, 128, 1024):
        if args.variant == 'glm':
            from vllm.models.glm5next.common.attention import _fused_indexer_weight_scale
            from vllm.models.glm5next.nvidia.ops.kpool_compress import (
                fwht128_quant_fp8, fwht128_quant_fp8_with_weights,
            )
            q = torch.randn(tokens, 32, 128, device='cuda', dtype=torch.bfloat16)
            weights = torch.randn(tokens, 32, device='cuda')
            scale = 128**-0.5 * 32**-0.5

            def base():
                q8, qs = fwht128_quant_fp8(q.view(-1, 128))
                return q8.view(q.shape), _fused_indexer_weight_scale(
                    weights, qs.view(tokens, 32, 1), scale)

            def candidate():
                return fwht128_quant_fp8_with_weights(q, weights, scale)
        else:
            from vllm.model_executor.layers.activation import SiluAndMulWithClamp
            from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                silu_mul_per_token_group_quant_fp8_colmajor,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
            x = torch.randn(tokens, 2 * args.width, device='cuda', dtype=torch.bfloat16) * 16
            activation = SiluAndMulWithClamp(10.0)
            quantizer = QuantFP8(static=False, group_shape=GroupShape(1, 128),
                                column_major_scales=True, use_ue8m0=False)

            def base():
                return quantizer(activation(x))

            def candidate():
                return silu_mul_per_token_group_quant_fp8_colmajor(
                    x, use_ue8m0=False, clamp_limit=10.0, quantize_like_native=True)

        expected, actual = base(), candidate()
        assert torch.equal(expected[0].view(torch.uint8), actual[0].view(torch.uint8))
        torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)
        for _ in range(25):
            base()
            candidate()
        torch.cuda.synchronize()
        samples = {'base': [], 'candidate': []}
        for order in [('base', 'candidate'), ('candidate', 'base')] * 2:
            for name in order:
                fn = base if name == 'base' else candidate
                times = bench_gpu_time_with_cupti(fn, use_cuda_graph=True, cold_l2_cache=True)
                samples[name].append([float(v) * 1e3 for v in times])
        medians = {name: statistics.median(statistics.median(trial) for trial in trials)
                   for name, trials in samples.items()}
        case = {'tokens': tokens, 'median_us': medians, 'raw_us': samples,
                'change_percent': (medians['candidate'] / medians['base'] - 1) * 100,
                'paired_ratios': [statistics.median(c) / statistics.median(b) for b, c in zip(samples['base'], samples['candidate'], strict=True)]}
        result['cases'].append(case)
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({key: value for key, value in case.items() if key != 'raw_us'}), flush=True)
