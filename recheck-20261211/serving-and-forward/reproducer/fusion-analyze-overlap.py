import argparse,gzip,json
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
def union(intervals):
 merged=[]
 for start,end in sorted(intervals):
  if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
  else:merged.append([start,end])
 return merged
def covered(events,other):
 intervals=union([(e['ts'],e['ts']+e['dur']) for e in other])
 return sum(min(e['dur'],sum(max(0,min(e['ts']+e['dur'],end)-max(e['ts'],start)) for start,end in intervals)) for e in events)
report={'scope':'Rank0 existing graph-forward profiles, three replays. Interval overlap documents concurrent work; it is not a dependency-based critical-path analysis or a serving gain.','cases':{}}
for case in ['decode-c1','decode-c16']:
 record={}
 for phase,arm in [(1,'base'),(2,'candidate')]:
  path=a.results/f'deepseek-forward-recheck/p{phase:02d}-profile/{case}.rank0.trace.json.gz'
  d=json.loads(gzip.decompress(path.read_bytes()));ks=[e for e in d['traceEvents'] if e.get('cat')=='kernel']
  routed=[e for e in ks if e['name']=='fused_moe_kernel'];main=Counter(e['args']['stream'] for e in routed).most_common(1)[0][0]
  if arm=='candidate':producer=[e for e in ks if e['name']=='_silu_mul_per_token_group_quant_fp8_colmajor']
  else:
   activation=[e for e in ks if 'act_and_mul_kernel' in e['name'] and e['args']['stream']!=main]
   producer=[]
   for e in activation:
    stream=sorted([k for k in ks if k['args']['stream']==e['args']['stream']],key=lambda k:k['ts'])
    idx=next(i for i,k in enumerate(stream) if k is e)
    quant=stream[idx+1];assert 'per_token_group_quant_8bit_register_kernel' in quant['name']
    producer.extend([e,quant])
  assert len(producer)==(258 if arm=='base' else 129),(case,arm,len(producer))
  total=sum(e['dur'] for e in producer)
  record[arm]={'producer_calls_per_forward':len(producer)/3,'producer_gpu_us_per_forward':total/3,'producer_time_overlapping_main_stream_pct':100*covered(producer,[e for e in ks if e['args']['stream']==main])/total,'producer_time_overlapping_routed_moe_pct':100*covered(producer,routed)/total}
 report['cases'][case]=record
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
