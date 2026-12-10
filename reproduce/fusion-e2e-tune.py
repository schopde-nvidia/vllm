import json
import random
import statistics
from pathlib import Path

import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from vllm.config import CompilationConfig,VllmConfig,set_current_vllm_config
from vllm.models.glm5next.common.attention import _fused_indexer_weight_scale
from vllm.models.glm5next.nvidia.ops.kpool_compress import _fwht_quant_kernel,fwht128_quant_fp8
from vllm.triton_utils import triton

torch.manual_seed(0)
results=[]
config=VllmConfig(compilation_config=CompilationConfig(mode=0,custom_ops=['all']))
with torch.inference_mode(),set_current_vllm_config(config):
    for tokens in (1,17,128,1024,4096):
        q=torch.randn(tokens,32,128,dtype=torch.bfloat16,device='cuda')
        weights=torch.randn(tokens,32,device='cuda')
        expected_q,expected_s=fwht128_quant_fp8(q.view(-1,128))
        scale=128**-0.5*32**-0.5
        expected_w=weights*expected_s.view(tokens,32)*scale
        configs=[(r,w) for r in (4,8,16,32) for w in (2,4)]
        random.Random(0).shuffle(configs)
        for block_rows,warps in configs:
            for fused in (False,True):
                q8=torch.empty_like(q,dtype=torch.float8_e4m3fn)
                aux=torch.empty_like(weights)
                def run():
                    _fwht_quant_kernel[(triton.cdiv(tokens*32,block_rows),)](
                        q,q8,aux,tokens*32,BLOCK_R=block_rows,
                        weights_ptr=weights if fused else None,
                        WEIGHT_STRIDE_0=32 if fused else 0,WEIGHT_STRIDE_1=1 if fused else 0,
                        HEADS=32,SOFTMAX_SCALE=scale if fused else 1.,num_warps=warps)
                    return aux if fused else _fused_indexer_weight_scale(weights,aux.view(tokens,32,1),scale)
                actual=run()
                assert torch.equal(q8.view(torch.uint8),expected_q.view(q.shape).view(torch.uint8))
                torch.testing.assert_close(actual,expected_w,atol=0,rtol=0)
                trials=[]
                for _ in range(3):
                    values=bench_gpu_time_with_cupti(run,use_cuda_graph=True,cold_l2_cache=True,dry_run_iters=10,repeat_iters=50)
                    trials.append([float(v)*1e3 for v in values])
                row=dict(tokens=tokens,block_rows=block_rows,warps=warps,fused=fused,median_us=statistics.median(v for trial in trials for v in trial),raw_us=trials)
                results.append(row)
                Path('/experiment/results/glm-balanced-launch-sweep.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k!='raw_us'}),flush=True)
