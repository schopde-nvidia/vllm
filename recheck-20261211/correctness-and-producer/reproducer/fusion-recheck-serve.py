"""Fixed-batch HTTP serving control; keeps every completed phase and response."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path('/experiment')
spec = importlib.util.spec_from_file_location('driver', ROOT / 'fusion-e2e-run.py')
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
p = argparse.ArgumentParser()
p.add_argument('--model', choices=['glm', 'deepseek'], required=True)
a = p.parse_args()
d.args = argparse.Namespace(model=a.model, pilot=False, tag='fixed-batch-recheck')
d.PORT = 18480
d.RESULTS = ROOT / 'results' / f'{a.model}-fixed-batch-recheck'
d.RESULTS.mkdir(exist_ok=False)
manifest = json.loads((ROOT / 'recheck-manifest.json').read_text())
model = json.loads((ROOT / 'results' / f'{a.model}-model.json').read_text())
order = ['base', 'candidate', 'candidate', 'base', 'candidate', 'base', 'base', 'candidate']
workloads = [
    dict(name='decode-c1', isl=256, osl=128, batch=1, repeats=5, warmup=2),
    dict(name='decode-c16', isl=256, osl=512, batch=16, repeats=5, warmup=2),
    dict(name='prefill-c16', isl=8192, osl=16, batch=16, repeats=3, warmup=1),
]
rng = np.random.default_rng(0)
prompts = {w['name']: rng.integers(100, 10000, (w['batch'], w['isl'])).tolist() for w in workloads}
(d.RESULTS / 'inputs.json').write_text(json.dumps(prompts))
(d.RESULTS / 'protocol.json').write_text(json.dumps(dict(
    purpose='Independent rerun: fixed prompt arrays submitted in one HTTP request, holding initial batch membership and token counts constant. Includes HTTP, scheduling, model execution and response serialization.',
    primary='decode-c16 batch latency', model=model, sources=manifest,
    order=order, workloads=workloads,
    analysis='Four adjacent balanced pairs; average repeats within each phase before paired log-ratio analysis. Retain every completed measurement. No outcome-dependent exclusions or stopping.',
    acceptance='Entire attempt invalid on failed requests, missing telemetry or active thermal slowdown. No model PR speedup claim without full-serving evidence.',
    input_sha256=hashlib.sha256((d.RESULTS/'inputs.json').read_bytes()).hexdigest(),
), indent=2))


def source_for(variant):
    return ROOT / (f'source-{a.model}-base' if variant == 'base' else f'source-{a.model}')


def verify_source(variant):
    source = source_for(variant)
    for path, digest in manifest[a.model][variant]['sha256'].items():
        assert hashlib.sha256((source/path).read_bytes()).hexdigest() == digest, (variant,path)
    return source


def command(source, path, phase):
    cmd = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'serve', path,
        '--served-model-name', 'fusion-model', '--host', '127.0.0.1', '--port', str(d.PORT),
        '--tensor-parallel-size', '4', '--dtype', 'bfloat16', '--max-model-len', '12288',
        '--max-num-batched-tokens', '4096', '--max-num-seqs', '32',
        '--gpu-memory-utilization', '0.95', '--no-enable-prefix-caching',
        '--generation-config', 'vllm', '--seed', '0',
        '--attention-config', '{"sparse_mla_shard_q":false}',
        '--compilation-config', '{"cudagraph_capture_sizes":[1,2,4,8,16,32]}',
        '--profiler-config', json.dumps(dict(profiler='torch',torch_profiler_dir=str(d.RESULTS/f'p{phase:02d}-profile'),torch_profiler_with_stack=False))]
    if a.model == 'glm':
        cmd += ['--language-model-only', '--additional-config', '{"decode_backend":"stock"}']
    else:
        cmd += ['--kernel-config', '{"linear_backend":"cutlass"}']
    return cmd


def batch(phase, workload, repeat, warmup):
    start = time.perf_counter()
    response = d.request('/v1/completions',dict(model='fusion-model',prompt=prompts[workload['name']],
        max_tokens=workload['osl'],temperature=0,seed=0,ignore_eos=True),timeout=1800)
    elapsed = time.perf_counter() - start
    assert len(response['choices']) == workload['batch'],response
    assert response['usage']['prompt_tokens'] == workload['batch'] * workload['isl'],response['usage']
    assert response['usage']['completion_tokens'] == workload['batch'] * workload['osl'],response['usage']
    record = dict(phase=phase,workload=workload['name'],repeat=repeat,warmup=warmup,
        batch_latency_s=elapsed,output_throughput=response['usage']['completion_tokens']/elapsed,response=response)
    name=f'p{phase:02d}-{workload["name"]}-{"warmup" if warmup else "measured"}-{repeat}.json'
    (d.RESULTS/name).write_text(json.dumps(record,indent=2))
    d.emit('batch_complete',phase=phase,workload=workload['name'],repeat=repeat,warmup=warmup,
        batch_latency_s=elapsed,output_throughput=record['output_throughput'],result=name)


server = None
telemetry_stream = (d.RESULTS/'gpu-telemetry.csv').open('w')
telemetry = subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,uuid,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,pstate,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown','--format=csv','--loop-ms=1000'],stdout=telemetry_stream,stderr=subprocess.STDOUT)
try:
    for phase,variant in enumerate(order,1):
        source = verify_source(variant)
        cmd = command(source,model['path'],phase)
        d.emit('phase_start',phase=phase,variant=variant,command=cmd,source=str(source))
        with (d.RESULTS/f'p{phase:02d}-{variant}-server.txt').open('w') as log:
            server = subprocess.Popen(cmd,cwd=source,env=d.environment(source),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        d.ready(server)
        d.emit('server_ready',phase=phase,variant=variant)
        selected = workloads if phase in (1,2,5,6) else list(reversed(workloads))
        for w in selected:
            for repeat in range(w['warmup']):batch(phase,w,repeat,True)
            for repeat in range(w['repeats']):batch(phase,w,repeat,False)
        # Retain the original asynchronous serving workload as a separate control.
        w = dict(name='async-decode',isl=256,osl=128,concurrency=16,requests=128,warmup=32)
        d.timed(source,model['path'],phase,w,True)
        d.timed(source,model['path'],phase,w,False)
        if phase <= 2:
            d.accuracy(phase)
            d.request('/start_profile',{})
            try:batch(phase,dict(workloads[1],osl=2),99,True)
            finally:d.request('/stop_profile',{})
        d.stop(server)
        server=None
        verify_source(variant)
        d.emit('phase_complete',phase=phase,variant=variant)
    # Also validate telemetry over all measurement intervals before accepting results.
    import csv
    rows=list(csv.DictReader((d.RESULTS/'gpu-telemetry.csv').open(),skipinitialspace=True))
    assert rows,'Missing GPU telemetry'
    assert all(not any(v and v.strip()=='Active' for k,v in row.items() if 'thermal_slowdown' in k) for row in rows),'Thermal slowdown invalidates complete attempt'
    (d.RESULTS/'experiment-complete').touch()
    d.emit('experiment_complete')
except BaseException as exc:
    d.emit('experiment_failed',error=repr(exc))
    raise
finally:
    d.stop(server)
    telemetry.terminate()
    telemetry.wait(timeout=15)
    telemetry_stream.close()
