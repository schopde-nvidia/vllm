import argparse,csv,hashlib,importlib.util,json,os,shutil,subprocess,sys
from pathlib import Path
root=Path('/experiment')
spec=importlib.util.spec_from_file_location('driver',root/'fusion-e2e-run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
d.args=argparse.Namespace(model='glm',pilot=False,tag='');d.PORT=18480;d.RESULTS=root/'results/glm-serving-diagnostics';d.RESULTS.mkdir(exist_ok=False)
source_file='vllm/models/glm5next/nvidia/ops/kpool_compress.py'
variants={'base':root/'source-base'}
for name,rows,warps in [('r16w2',16,2),('r32w2',32,2),('r8w4',8,4)]:
 dst=root/f'source-glm-{name}';shutil.copytree(root/'source-glm',dst)
 p=dst/source_file;s=p.read_text();start=s.index('def fwht128_quant_fp8_with_weights(');end=s.index('# Fused pool compression',start);body=s[start:end]
 body=body.replace('triton.cdiv(n_rows, 8)',f'triton.cdiv(n_rows, {rows})').replace('BLOCK_R=8',f'BLOCK_R={rows}').replace('num_warps=2',f'num_warps={warps}')
 p.write_text(s[:start]+body+s[end:]);variants[name]=dst
order=['base','r16w2','r32w2','r8w4','r8w4','r32w2','r16w2','base']
work=dict(name='decode',isl=256,osl=128,concurrency=16,requests=128,warmup=16)
model=json.loads((root/'results/glm-model.json').read_text())
(d.RESULTS/'protocol.json').write_text(json.dumps(dict(purpose='Calibration after repeatable C16 regression; keep all trials. Select a launch setting, then run independent full paired confirmation.',order=order,workload=work,model=model,source_hashes={k:hashlib.sha256((v/source_file).read_bytes()).hexdigest() for k,v in variants.items()}),indent=2))
stream=(d.RESULTS/'gpu-telemetry.csv').open('w')
telemetry=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,pstate,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown','--format=csv','--loop-ms=1000'],stdout=stream,stderr=subprocess.STDOUT)
server=None
try:
 for phase,variant in enumerate(order,1):
  source=variants[variant];cmd=d.command(source,model['path'],phase);d.emit('phase_start',phase=phase,variant=variant,command=cmd)
  with (d.RESULTS/f'p{phase:02d}-{variant}-server.txt').open('w') as out:server=subprocess.Popen(cmd,cwd=source,env=d.environment(source),stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  d.ready(server);d.timed(source,model['path'],phase,work,True);d.timed(source,model['path'],phase,work,False);d.stop(server);server=None;d.emit('phase_complete',phase=phase,variant=variant)
 (d.RESULTS/'experiment-complete').touch();d.emit('experiment_complete')
finally:
 d.stop(server);telemetry.terminate();telemetry.wait(timeout=15);stream.close()
