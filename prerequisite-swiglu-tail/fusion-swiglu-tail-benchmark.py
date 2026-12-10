import argparse,hashlib,json,platform
from pathlib import Path
import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from vllm.model_executor.layers.quantization.utils.fp8_utils import silu_mul_per_token_group_quant_fp8_colmajor as quant
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();torch.manual_seed(0)
r={'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'cases':[]}
for m in (128,1024):
 x=torch.randn(m,4096,device='cuda',dtype=torch.bfloat16)
 def call():return quant(x,use_ue8m0=False)
 q,s=call();torch.cuda.synchronize()
 hashes={n:hashlib.sha256(t.view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for n,t in [('q',q),('s',s.contiguous())]}
 times=bench_gpu_time_with_cupti(call,use_cuda_graph=True,cold_l2_cache=True)
 r['cases'].append({'rows':m,'width':4096,'output_sha256':hashes,'raw_us':[float(v)*1000 for v in times]})
Path(a.output).write_text(json.dumps(r,indent=2)+'\n')
