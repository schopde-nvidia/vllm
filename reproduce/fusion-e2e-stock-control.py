import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/experiment')
ORDER = ['base', 'candidate', 'candidate', 'base', 'candidate', 'base', 'base', 'candidate']
BASE = '28197184769bbabedfc1502ec9f0c7b792de83c3'
COMMITS = {'glm': '0987003762b7ab10699f9ef02094886699bca027', 'deepseek': 'cc75a3c7480e349a9cde55c6efd679be61cfdfe6'}
WORKLOADS = [
    dict(name='decode', isl=256, osl=128, concurrency=1, requests=64, warmup=8),
    dict(name='decode', isl=256, osl=128, concurrency=16, requests=256, warmup=32),
    dict(name='prefill', isl=8192, osl=16, concurrency=1, requests=32, warmup=4),
    dict(name='prefill', isl=8192, osl=16, concurrency=16, requests=64, warmup=16),
]


def emit(event, **data):
    item = dict(event=event, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), unix=time.time(), **data)
    with (RESULTS / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(item) + '\n')
    print(json.dumps(item), flush=True)


def request(path, data=None, timeout=1200):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        content = response.read()
        return json.loads(content) if content else None


def ready(server):
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f'Server exited: {server.returncode}')
        try:
            if any(m['id'] == 'fusion-model' for m in request('/v1/models', timeout=5)['data']):
                return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError('Server readiness exceeded 30 minutes')


def stop(server):
    if server is not None and server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=30)
            raise RuntimeError('Server required forced termination')


def command(source, model, phase):
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
           '--model', model, '--served-model-name', 'fusion-model',
           '--host', '127.0.0.1', '--port', str(PORT), '--tensor-parallel-size', '2',
           '--dtype', 'bfloat16', '--max-model-len', '4096' if args.model == 'deepseek-default' else '12288',
           '--max-num-batched-tokens', '512' if args.model == 'deepseek-default' else '4096', '--max-num-seqs', '1' if args.model == 'deepseek-default' else '32',
           '--gpu-memory-utilization', '0.95', '--no-enable-prefix-caching',
           '--generation-config', 'vllm', '--seed', '0',
           '--compilation-config', json.dumps({'cudagraph_capture_sizes': [1] if args.model == 'deepseek-default' else [1, 2, 4, 8, 16, 32]}),
           '--profiler-config', json.dumps({'profiler': 'torch', 'torch_profiler_dir': str(RESULTS / f'p{phase:02d}-profile'), 'torch_profiler_with_stack': False})]
    if args.model == 'glm':
        cmd += ['--language-model-only', '--additional-config', '{"decode_backend":"stock"}']
    elif args.model == 'deepseek':
        cmd += ['--kernel-config', '{"linear_backend":"cutlass"}']
    if args.model == 'deepseek-default':
        cmd += ['--kernel-config', '{"enable_flashinfer_autotune":false}']
    return cmd


def timed(source, model, phase, workload, warmup):
    kind = 'warmup' if warmup else 'measured'
    count = workload['warmup'] if warmup else workload['requests']
    name = f'p{phase:02d}-{workload["name"]}-c{workload["concurrency"]}-{kind}'
    cmd = [sys.executable, '-m', 'vllm.entrypoints.cli.main', 'bench', 'serve',
           '--backend', 'openai', '--base-url', f'http://127.0.0.1:{PORT}',
           '--endpoint', '/v1/completions', '--model', 'fusion-model', '--tokenizer', model,
           '--dataset-name', 'random', '--random-input-len', str(workload['isl']),
           '--random-output-len', str(workload['osl']), '--random-range-ratio', '0',
           '--num-prompts', str(count), '--request-rate', 'inf',
           '--max-concurrency', str(workload['concurrency']), '--seed', '0',
           '--temperature', '0', '--ignore-eos', '--save-result', '--save-detailed',
           '--result-dir', str(RESULTS), '--result-filename', name + '.json', '--disable-tqdm']
    emit('benchmark_start', phase=phase, workload=workload, warmup=warmup, command=cmd)
    start = time.time()
    with (RESULTS / (name + '.txt')).open('w') as f:
        subprocess.run(cmd, cwd=source, env=environment(source), stdout=f, stderr=subprocess.STDOUT, check=True, timeout=1800)
    end = time.time()
    result = json.loads((RESULTS / (name + '.json')).read_text())
    assert result['completed'] == count and result['failed'] == 0, name
    if not warmup:
        samples = []
        with (RESULTS / 'gpu-telemetry.csv').open() as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                if any(v is None for v in row.values()):
                    continue
                stamp = datetime.datetime.strptime(row['timestamp'], '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
                if start <= stamp <= end:
                    samples.append(row)
                    if any(value.strip() == 'Active' for key, value in row.items() if 'thermal_slowdown' in key):
                        raise RuntimeError(f'Thermal slowdown invalidates entire attempt: {name}, {row}')
        assert samples, 'Missing telemetry during timed trial'
    emit('benchmark_complete', phase=phase, workload=workload['name'], concurrency=workload['concurrency'], warmup=warmup,
         result=name + '.json', metrics={k: result[k] for k in ('completed', 'failed', 'output_throughput', 'mean_ttft_ms', 'mean_tpot_ms')})


def environment(source):
    return os.environ | {'PYTHONPATH': str(source), 'PYTHONDONTWRITEBYTECODE': '1'}


def accuracy(phase):
    data = {}
    for split in ('train', 'test'):
        p = ROOT / f'gsm8k-{split}.jsonl'
        if not p.exists():
            with urllib.request.urlopen(f'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{split}.jsonl', timeout=60) as response:
                p.write_bytes(response.read())
        data[split] = [json.loads(line) for line in p.read_text().splitlines()]
    prompt = ''.join(f'Question: {x["question"]}\nAnswer: {x["answer"]}\n\n' for x in data['train'][:5])
    samples = []
    n = 8 if args.model == 'deepseek-default' else 64
    for i, item in enumerate(data['test'][:n]):
        result = request('/v1/completions', {'model': 'fusion-model', 'prompt': prompt + f'Question: {item["question"]}\nAnswer:',
                         'max_tokens': 1024, 'temperature': 0, 'seed': 0, 'stop': ['\n\nQuestion:']})
        choice = result['choices'][0]
        text = choice['text']
        match = re.search(r'####\s*(-?[\d,]+(?:\.\d+)?)', text)
        actual = match.group(1).replace(',', '') if match else None
        expected = item['answer'].split('####')[-1].strip().replace(',', '')
        samples.append(dict(index=i, expected=expected, actual=actual, correct=actual == expected, output=text, finish_reason=choice['finish_reason'], usage=result['usage']))
    summary = dict(task='GSM8K first test questions; 5-shot completion; greedy; concurrency=1', max_tokens=1024,
                   dataset_sha256={split: hashlib.sha256((ROOT / f'gsm8k-{split}.jsonl').read_bytes()).hexdigest() for split in data},
                   correct=sum(s['correct'] for s in samples), total=n, samples=samples)
    (RESULTS / f'p{phase:02d}-accuracy.json').write_text(json.dumps(summary, indent=2))
    emit('accuracy_complete', phase=phase, correct=summary['correct'], total=n)


def profile(phase):
    request('/start_profile', {})
    try:
        result = request('/v1/completions', {'model': 'fusion-model', 'prompt': 'Explain how a computer processor works. ' * 64,
                         'max_tokens': 2, 'temperature': 0, 'seed': 0, 'ignore_eos': True})
        (RESULTS / f'p{phase:02d}-profile-response.json').write_text(json.dumps(result, indent=2))
    finally:
        request('/stop_profile', {})
    emit('profile_complete', phase=phase)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    marker = RESULTS / 'protocol.json'
    assert not marker.exists(), 'Refusing to overwrite an existing experiment'
    model_record = json.loads((ROOT / 'results' / f'{args.model}-model.json').read_text())
    manifest = json.loads((ROOT / 'source-manifest.json').read_text())
    marker.write_text(json.dumps(dict(base=BASE, candidate=manifest.get('commits',COMMITS)['glm' if args.model == 'glm' else 'deepseek'], model=model_record, pilot=args.pilot,
         order=ORDER if args.model != 'deepseek-default' else ORDER[:2], workloads=WORKLOADS,
         analysis='Four adjacent pairs, two AB and two BA; retain every completed timed trial. Report mean/SD, paired ratios, geometric mean ratio and 95% Student-t CI of log ratios (df=3). No outcome-dependent stopping or exclusion.',
         acceptance='Invalidate the whole attempt on failed requests, missing telemetry, or active hardware/software thermal slowdown during any measured trial.'), indent=2))
    telemetry_stream = (RESULTS / 'gpu-telemetry.csv').open('w')
    telemetry = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,uuid,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,pstate,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown', '--format=csv', '--loop-ms=1000'], stdout=telemetry_stream, stderr=subprocess.STDOUT)
    server = None
    try:
        phases = ORDER if args.model != 'deepseek-default' else ORDER[:2]
        if args.pilot:
            phases = phases[:1]
        for phase, variant in enumerate(phases, 1):
            source = ROOT / ('source-base' if variant == 'base' else f'source-{"glm" if args.model == "glm" else "deepseek"}')
            manifest = json.loads((ROOT / 'source-manifest.json').read_text())
            selected = manifest['base' if variant == 'base' else ('glm' if args.model == 'glm' else 'deepseek')]
            for path, expected in selected.items():
                assert hashlib.sha256((source / path).read_bytes()).hexdigest() == expected, path
            cmd = command(source, model_record['path'], phase)
            emit('phase_start', phase=phase, variant=variant, source=str(source), source_sha256=selected, command=cmd)
            with (RESULTS / f'p{phase:02d}-{variant}-server.txt').open('w') as f:
                server = subprocess.Popen(cmd, cwd=source, env=environment(source), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            ready(server)
            emit('server_ready', phase=phase, variant=variant)
            if args.model != 'deepseek-default' and not args.pilot:
                workloads = WORKLOADS if phase in (1, 2, 5, 6) else list(reversed(WORKLOADS))
                for workload in workloads:
                    timed(source, model_record['path'], phase, workload, warmup=True)
                    timed(source, model_record['path'], phase, workload, warmup=False)
            if phase <= 2:
                if not args.pilot:
                    accuracy(phase)
                profile(phase)
            stop(server)
            server = None
            emit('phase_complete', phase=phase, variant=variant)
        (RESULTS / 'experiment-complete').touch()
        emit('experiment_complete')
    except BaseException as exc:
        emit('experiment_failed', error=repr(exc))
        raise
    finally:
        stop(server)
        telemetry.terminate()
        telemetry.wait(timeout=15)
        telemetry_stream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['glm', 'deepseek', 'deepseek-default'], required=True)
    parser.add_argument('--port', type=int, default=18480)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    RESULTS = ROOT / 'results' / (('pilot-' if args.pilot else '') + args.model + ('-' + args.tag if args.tag else ''))
    PORT = args.port
    main()
