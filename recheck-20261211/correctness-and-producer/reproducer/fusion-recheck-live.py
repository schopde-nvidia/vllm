import json
from pathlib import Path
r=Path('/experiment/results')
status={}
for model in ['glm','deepseek']:
 item={}
 folder=r/f'{model}-forward-recheck'
 if folder.exists():
  item['forward_complete']=(folder/'experiment-complete').exists()
  item['forward']=[]
  for phase,arm in enumerate(['base','candidate','candidate','base'],1):
   p=folder/f'p{phase:02d}-{arm}.json'
   if p.exists():
    d=json.loads(p.read_text());item['forward'].append(dict(phase=phase,arm=arm,cases=[dict(case=x['case'],median_us=x['median_us'],spread_pct=x['ranks'][0]['latency_us']['sample_spread_pct']) for x in d]))
 folder=r/f'{model}-fixed-batch-recheck'
 if folder.exists():
  item['serving_complete']=(folder/'experiment-complete').exists()
  p=folder/'progress.jsonl'
  if p.exists() and p.stat().st_size:
   x=json.loads(p.read_text().splitlines()[-1]);item['serving_latest']={k:v for k,v in x.items() if k not in ['command','source_sha256']}
 if item:status[model]=item
print(json.dumps(status))
