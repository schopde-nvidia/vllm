import argparse,importlib.util
from pathlib import Path
r=Path('/experiment');s=importlib.util.spec_from_file_location('d',r/'fusion-e2e-run.py');d=importlib.util.module_from_spec(s);s.loader.exec_module(d)
d.args=argparse.Namespace(model='deepseek',pilot=False,tag='long-decode');d.PORT=18480;d.RESULTS=r/'results/deepseek-long-decode'
d.WORKLOADS=[dict(name='decode',isl=256,osl=512,concurrency=16,requests=256,warmup=64)]
def reused_accuracy(phase):d.emit('accuracy_reused',phase=phase,reference='Original unchanged-source64-question paired accuracy:59/64 in both arms,all completions identical')
def reused_profile(phase):d.emit('profile_reused',phase=phase,reference='Original unchanged-source profile verified86 fewer kernel launches')
d.accuracy=reused_accuracy;d.profile=reused_profile
d.main()
