import json,math,statistics
from pathlib import Path
root=Path('/experiment/results/glm-serving-diagnostics');assert(root/'experiment-complete').exists()
protocol=json.loads((root/'protocol.json').read_text());groups={}
for i,name in enumerate(protocol['order'],1):
 d=json.loads((root/f'p{i:02d}-decode-c16-measured.json').read_text());assert d['failed']==0 and d['completed']==128
 groups.setdefault(name,[]).append(d['output_throughput'])
base=statistics.geometric_mean(groups['base'])
summary={'purpose':protocol['purpose'],'variants':{name:{'trials':v,'geometric_throughput':statistics.geometric_mean(v),'percent_vs_baseline':100*(statistics.geometric_mean(v)/base-1)} for name,v in groups.items()}}
summary['selected']=max((n for n in groups if n!='base'),key=lambda n:summary['variants'][n]['geometric_throughput'])
(root/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
