import json,random,statistics
from pathlib import Path
import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from vllm.config import CompilationConfig,VllmConfig,set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
from vllm.model_executor.layers.quantization.utils.fp8_utils import _silu_mul_per_token_group_quant_fp8_colmajor
from vllm.triton_utils import triton

torch.manual_seed(0)
rows=[]
config=VllmConfig(compilation_config=CompilationConfig(mode=0,custom_ops=['all']))
with torch.inference_mode(),set_current_vllm_config(config):
 for width in (512,2048):
  for tokens in (1,17,128,1024):
   x=torch.randn(tokens,width*2,device='cuda',dtype=torch.bfloat16)*16
   act=SiluAndMulWithClamp(10.)
   quant=QuantFP8(static=False,group_shape=GroupShape(1,128),column_major_scales=True,use_ue8m0=False)
   def base():return quant(act(x))
   expected=base()
   q=torch.empty((tokens,width),dtype=torch.float8_e4m3fn,device='cuda')
   s=torch.empty((width//128,tokens),dtype=torch.float32,device='cuda').t()
   configs=[None]+[(r,w) for r in (1,2,4,8) for w in (1,2,4)]
   random.Random(0).shuffle(configs)
   for c in configs:
    def fused():
     bm,nw=c
     _silu_mul_per_token_group_quant_fp8_colmajor[(triton.cdiv(tokens,bm),width//128)](x,q,s,None,tokens,width*2,s.stride(-1),1e-10,10.,1.,0.,-448.,448.,False,True,128,bm,128,0,tokens%bm!=0,True,num_warps=nw)
     return q,s
    fn=base if c is None else fused
    actual=fn()
    assert torch.equal(actual[0].view(torch.uint8),expected[0].view(torch.uint8)),(tokens,width,c)
    torch.testing.assert_close(actual[1],expected[1],atol=0,rtol=0)
    trials=[]
    for _ in range(3):
     trials.append([float(t)*1e3 for t in bench_gpu_time_with_cupti(fn,use_cuda_graph=True,cold_l2_cache=True,dry_run_iters=10,repeat_iters=50)])
    row=dict(tokens=tokens,width=width,config=c,median_us=statistics.median(v for t in trials for v in t),raw_us=trials)
    rows.append(row)
    Path('/experiment/results/deepseek-native-launch-sweep.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items() if k!='raw_us'}),flush=True)
