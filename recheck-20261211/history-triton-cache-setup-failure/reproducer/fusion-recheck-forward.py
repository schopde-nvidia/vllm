import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

r = Path('/experiment')
p = argparse.ArgumentParser()
p.add_argument('--model', choices=['glm', 'deepseek'], required=True)
a = p.parse_args()
out = r/'results'/f'{a.model}-forward-recheck'
out.mkdir(exist_ok=False)
model = json.loads((r/'results'/f'{a.model}-model.json').read_text())
order = ['base','candidate','candidate','base']
(out/'protocol.json').write_text(json.dumps(dict(model=model,order=order,
    scope='Fixed-shape CUDA graph forward diagnostic, excluding host scheduling. Real checkpoint weights and real MoE routing; not serving latency.'),indent=2))
for phase,variant in enumerate(order,1):
    source=r/(f'source-{a.model}-base' if variant=='base' else f'source-{a.model}')
    cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4',
        '-m','vllm.entrypoints.cli.main','bench','forward','--model',model['path'],
        '--load-format','auto','--tensor-parallel-size','4','--dtype','bfloat16',
        '--max-model-len','12288','--max-num-batched-tokens','4096','--max-num-seqs','32',
        '--gpu-memory-utilization','0.95','--attention-config','{"sparse_mla_shard_q":false}',
        '--override-generation-config','{"temperature":0}',
        '--case','decode-c1=1*1@384','--case','decode-c16=16*1@384','--case','prefill=1024',
        '--kv-len-jitter','0','--routing','real','--iters','40','--samples','7',
        '--output-json',str(out/f'p{phase:02d}-{variant}.json')]
    if phase<=2:cmd += ['--profile-dir',str(out/f'p{phase:02d}-profile')]
    if a.model=='glm':cmd += ['--language-model-only','--additional-config','{"decode_backend":"stock"}']
    else:cmd += ['--kernel-config','{"linear_backend":"cutlass"}']
    (out/f'p{phase:02d}-command.json').write_text(json.dumps(cmd,indent=2))
    print(json.dumps(dict(phase=phase,variant=variant,event='forward_start')),flush=True)
    with (out/f'p{phase:02d}-{variant}.txt').open('w') as f:
        result=subprocess.run(cmd,cwd=source,env=os.environ|{'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1'},stdout=f,stderr=subprocess.STDOUT,timeout=1800)
    if result.returncode:
        (out/'diagnostic-failed.json').write_text(json.dumps(dict(phase=phase,variant=variant,returncode=result.returncode)))
        raise SystemExit(result.returncode)
    print(json.dumps(dict(phase=phase,variant=variant,event='forward_complete')),flush=True)
(out/'experiment-complete').touch()
