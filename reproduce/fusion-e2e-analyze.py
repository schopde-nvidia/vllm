import argparse
import collections
import gzip
import json
import math
from pathlib import Path
import statistics

ORDER = ['base','candidate','candidate','base','candidate','base','base','candidate']
T_95_DF3 = 3.182446305284263


def metric(samples, name):
    groups = {arm:[samples[i][name] for i,v in enumerate(ORDER) if v==arm] for arm in ('base','candidate')}
    ratios=[]
    for i in range(0,8,2):
        a,b=(i,i+1) if ORDER[i]=='base' else (i+1,i)
        ratios.append(samples[b][name]/samples[a][name])
    logs=[math.log(v) for v in ratios]
    mean=statistics.mean(logs)
    half=T_95_DF3*statistics.stdev(logs)/math.sqrt(4)
    return dict(base_mean=statistics.mean(groups['base']),base_sd=statistics.stdev(groups['base']),
                candidate_mean=statistics.mean(groups['candidate']),candidate_sd=statistics.stdev(groups['candidate']),
                paired_ratios=ratios,geometric_ratio=math.exp(mean),ratio_95ci=[math.exp(mean-half),math.exp(mean+half)],
                percent_change=100*math.expm1(mean),percent_change_95ci=[100*math.expm1(mean-half),100*math.expm1(mean+half)])


def analyze(root, folders=None):
    result={}
    folders=folders or {n:n for n in ('glm','deepseek','deepseek-default')}
    for name,folder_name in folders.items():
        folder=root/folder_name
        if not (folder/'protocol.json').exists():
            continue
        protocol=json.loads((folder/'protocol.json').read_text())
        record=dict(protocol=protocol,complete=(folder/'experiment-complete').exists())
        if name!='deepseek-default':
            record['workloads']=[]
            for work in protocol['workloads']:
                paths=[folder/f'p{i:02d}-{work["name"]}-c{work["concurrency"]}-measured.json' for i in range(1,9)]
                row=dict(workload=work,trials_present=sum(p.exists() for p in paths))
                if all(p.exists() for p in paths):
                    samples=[json.loads(p.read_text()) for p in paths]
                    assert all(s['failed']==0 and s['completed']==work['requests'] for s in samples)
                    row['metrics']={m:metric(samples,m) for m in ('output_throughput','mean_ttft_ms','mean_tpot_ms')}
                record['workloads'].append(row)
        accuracy=[folder/f'p{i:02d}-accuracy.json' for i in (1,2)]
        if all(p.exists() for p in accuracy):
            base,candidate=[json.loads(p.read_text()) for p in accuracy]
            assert base['dataset_sha256']==candidate['dataset_sha256']
            assert base['total']==candidate['total']
            changed=[i for i,(b,c) in enumerate(zip(base['samples'],candidate['samples'],strict=True)) if b['output']!=c['output']]
            record['accuracy']=dict(total=base['total'],base_correct=base['correct'],candidate_correct=candidate['correct'],exact_output_changes=changed,
                                   finish_reason_changes=[i for i,(b,c) in enumerate(zip(base['samples'],candidate['samples'],strict=True)) if b['finish_reason']!=c['finish_reason']],
                                   base_truncated=sum(s['finish_reason']=='length' for s in base['samples']),candidate_truncated=sum(s['finish_reason']=='length' for s in candidate['samples']))
        profiles={}
        for phase,arm in ((1,'base'),(2,'candidate')):
            for path in (folder/f'p{phase:02d}-profile').glob('*rank0.*.json.gz'):
                with gzip.open(path,'rt') as f:events=json.load(f)['traceEvents']
                kernels=[e for e in events if e.get('cat')=='kernel']
                counts=collections.Counter(e['name'] for e in kernels)
                total=collections.Counter()
                for e in kernels:total[e['name']]+=e.get('dur',0)
                profiles[arm]=dict(trace=path.name,total_kernel_launches=len(kernels),relevant={k:dict(count=v,total_us=total[k]) for k,v in counts.items() if any(s in k.lower() for s in ('fwht','weight_scale','silu','clamp','fused_mul','per_token_group_quant'))})
        if profiles:record['profiles']=profiles
        result[name]=record
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--folder',action='append',default=[],metavar='MODEL=FOLDER')
    args=parser.parse_args()
    report=analyze(args.results,dict(x.split('=',1) for x in args.folder) or None)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for name,data in report.items():
        print(name,'complete',data['complete'])
        if 'accuracy' in data:print('accuracy',data['accuracy'])
        for work in data.get('workloads',[]):
            label=f'{work["workload"]["name"]} c{work["workload"]["concurrency"]}'
            if 'metrics' not in work:
                print(label,'trials',work['trials_present'])
            else:
                m=work['metrics']['output_throughput']
                print(label,f'throughput {m["percent_change"]:+.3f}%, 95% CI {m["percent_change_95ci"]}')
