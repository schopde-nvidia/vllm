import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st

p=argparse.ArgumentParser()
p.add_argument('results',type=Path)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()

def compare(values,order):
    groups={arm:[values[i] for i,v in enumerate(order) if v==arm] for arm in ['base','candidate']}
    ratios=[]
    for i in range(0,len(order),2):
        b,c=(i,i+1) if order[i]=='base' else (i+1,i)
        ratios.append(values[c]/values[b])
    logs=list(map(math.log,ratios))
    result=dict(base_mean=st.mean(groups['base']),candidate_mean=st.mean(groups['candidate']),
        base_sd=st.stdev(groups['base']),candidate_sd=st.stdev(groups['candidate']),
        phase_values=values,paired_ratios=ratios,percent_change=100*math.expm1(st.mean(logs)))
    if len(ratios)==4:
        half=3.182446305284263*st.stdev(logs)/2
        result['percent_change_95ci']=[100*math.expm1(st.mean(logs)-half),100*math.expm1(st.mean(logs)+half)]
    return result

report={}
for model in ['glm','deepseek']:
    folder=a.results/f'{model}-fixed-batch-recheck'
    if not (folder/'protocol.json').exists():continue
    protocol=json.loads((folder/'protocol.json').read_text());order=protocol['order']
    record=dict(complete=(folder/'experiment-complete').exists(),protocol=protocol,workloads=[])
    for w in protocol['workloads']:
        row=dict(workload=w,phases=[])
        all_texts=[]
        for phase in range(1,9):
            paths=[folder/f'p{phase:02d}-{w["name"]}-measured-{i}.json' for i in range(w['repeats'])]
            if not all(p.exists() for p in paths):continue
            runs=[json.loads(p.read_text()) for p in paths]
            texts=[[c['text'] for c in sorted(x['response']['choices'],key=lambda c:c['index'])] for x in runs]
            all_texts+=texts
            row['phases'].append(dict(phase=phase,variant=order[phase-1],
                batch_latency_s=st.mean(x['batch_latency_s'] for x in runs),
                output_throughput=sum(x['response']['usage']['completion_tokens'] for x in runs)/sum(x['batch_latency_s'] for x in runs),
                unique_output_hashes=sorted(set(hashlib.sha256(json.dumps(t).encode()).hexdigest() for t in texts))))
        row['all_measured_batches_text_identical']=all(t==all_texts[0] for t in all_texts) if all_texts else None
        if len(row['phases'])==8:
            row['metrics']={key:compare([x[key] for x in row['phases']],order) for key in ['batch_latency_s','output_throughput']}
        record['workloads'].append(row)
    paths=[folder/f'p{i:02d}-async-decode-c16-measured.json' for i in range(1,9)]
    record['async_phases']=sum(p.exists() for p in paths)
    if all(p.exists() for p in paths):
        data=[json.loads(p.read_text()) for p in paths]
        assert all(x['failed']==0 and x['completed']==128 for x in data)
        record['async_control']={key:compare([x[key] for x in data],order) for key in ['output_throughput','mean_ttft_ms','mean_tpot_ms']}
    paths=[folder/f'p{i:02d}-accuracy.json' for i in [1,2]]
    if all(p.exists() for p in paths):
        b,c=[json.loads(p.read_text()) for p in paths]
        assert b['dataset_sha256']==c['dataset_sha256']
        record['accuracy']=dict(total=b['total'],base_correct=b['correct'],candidate_correct=c['correct'],
            output_changes=[i for i,(x,y) in enumerate(zip(b['samples'],c['samples'],strict=True)) if x['output']!=y['output']],
            base_truncated=sum(x['finish_reason']=='length' for x in b['samples']),candidate_truncated=sum(x['finish_reason']=='length' for x in c['samples']))
    forward=a.results/f'{model}-forward-recheck'
    record['forward_complete']=(forward/'experiment-complete').exists()
    fpaths=[forward/f'p{i:02d}-{arm}.json' for i,arm in enumerate(['base','candidate','candidate','base'],1)]
    if all(p.exists() for p in fpaths):
        fs=[json.loads(p.read_text()) for p in fpaths]
        record['forward']={case['case']:compare([next(c['median_us'] for c in arm if c['case']==case['case']) for arm in fs],['base','candidate','candidate','base']) for case in fs[0]}
    report[model]=record
a.output.write_text(json.dumps(report,indent=2)+'\n')
for model,record in report.items():
    print(model,'complete',record['complete'])
    for row in record['workloads']:
        print(row['workload']['name'],'phases',len(row['phases']),'identical outputs',row['all_measured_batches_text_identical'],row.get('metrics',{}).get('batch_latency_s',{}))
    print('async',record.get('async_control',record['async_phases']))
    print('accuracy',record.get('accuracy'))
    print('forward',record.get('forward'))
