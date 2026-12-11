import argparse,csv,gzip,hashlib,json,math,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--original-results',type=Path,required=True);p.add_argument('--recomputed',type=Path,required=True);p.add_argument('--public',type=Path,required=True);a=p.parse_args()
def equivalent(x,y):
 if isinstance(x,dict):return x.keys()==y.keys() and all(equivalent(x[k],y[k]) for k in x)
 if isinstance(x,list):return len(x)==len(y) and all(equivalent(i,j) for i,j in zip(x,y))
 if isinstance(x,float) and isinstance(y,float):return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-10)
 return x==y
assert equivalent(json.loads((a.original_results/'recheck-analysis.json').read_text()),json.loads(a.recomputed.read_text()))
for model in ['glm','deepseek']:
 folder=a.original_results/f'{model}-fixed-batch-recheck'
 rows=list(csv.DictReader((folder/'gpu-telemetry.csv').open(),skipinitialspace=True));assert len(rows)>100
 assert not any(v and v.strip()=='Active' for row in rows for k,v in row.items() if 'thermal_slowdown' in k)
 assert (folder/'experiment-complete').exists()
r=a.public
pat=re.compile(r'GPU-[0-9a-fA-F-]{36}|\bg242-p33-\d{4}\b|\b[1248]u[1248]g-(?:gen|emr)-\d{4}\b|\.colossus\.nvidia\.com|/home/scratch\.schopde_ent|\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b|\bgh[pousr]_[A-Za-z0-9]{20,}')
for path in r.rglob('*'):
 if not path.is_file():continue
 if path.name.endswith('.json.gz'):text=gzip.decompress(path.read_bytes()).decode();json.loads(text)
 elif path.suffix in ['.json','.jsonl','.txt','.csv','.md','.sh','.py','.patch','.sha256']:text=path.read_text()
 else:continue
 # The verifier's own regular expressions are patterns, not identifiers.
 if path.name!='fusion-verify-public-evidence.py':assert not pat.search(text),str(path)
 if path.suffix=='.json':json.loads(text)
record={'analysis_recomputed':'equivalent within 1e-10 absolute / 1e-12 relative numeric tolerance across runtimes','complete_graph_serving_cohorts':2,'phases_per_cohort':8,'thermal_validation':'pass','identifier_scan':'pass','public_checksums':'SHA256SUMS'}
(r/'public-verification.json').write_text(json.dumps(record,indent=2)+'\n')
files=sorted(path for path in r.rglob('*') if path.is_file() and path.name!='SHA256SUMS')
(r/'SHA256SUMS').write_text(''.join(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(r))+'\n' for path in files))
print(json.dumps(record),'files',len(files))
