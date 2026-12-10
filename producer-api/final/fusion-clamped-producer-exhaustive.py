import argparse,json
from pathlib import Path
import torch
from vllm.config import CompilationConfig,VllmConfig,set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMulWithClamp
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8,silu_mul_per_token_group_quant_fp8_colmajor
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();report={'gpu':torch.cuda.get_device_name(),'purpose':'Exhaust finite16-bit gate encodings with uniform128-element groups to expose activation rounding through exact FP32 scales. Correctness only.','cases':[]}
with torch.inference_mode(),set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(mode=0,custom_ops=['all']))):
 for dtype in (torch.bfloat16,torch.float16):
  gates=torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(dtype);gates=gates[torch.isfinite(gates)]
  for limit,alpha,beta in ((10.,1.,0.),(10.1,1.702,1.)):
   activation=SiluAndMulWithClamp(limit,alpha,beta)
   for up in (-16.,-1.3,0.,1.,16.):
    x=torch.cat([gates[:,None].expand(-1,128),torch.full((gates.numel(),128),up,device='cuda',dtype=dtype)],dim=1)
    expected_q,expected_s=per_token_group_quant_fp8(activation.forward_cuda(x),group_size=128,use_ue8m0=False,column_major_scales=True)
    actual_q,actual_s=silu_mul_per_token_group_quant_fp8_colmajor(x,use_ue8m0=False,clamp_limit=limit,alpha=alpha,beta=beta,quantize_like_native=True)
    bad_q=actual_q.view(torch.uint8)!=expected_q.view(torch.uint8);bad_s=actual_s!=expected_s;rows=bad_q.any(1)|bad_s.any(1);indices=rows.nonzero().flatten()[:8]
    case={'dtype':str(dtype),'finite_gate_count':gates.numel(),'limit':limit,'alpha':alpha,'beta':beta,'up':up,'q_mismatches':int(bad_q.sum()),'scale_mismatches':int(bad_s.sum()),'example_gates':gates[indices].float().tolist()};report['cases'].append(case);Path(a.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(case),flush=True)
assert not any(c['q_mismatches'] or c['scale_mismatches'] for c in report['cases'])
print('All finite gate encodings match exact CUDA output bytes and scales across20 cases',flush=True)
