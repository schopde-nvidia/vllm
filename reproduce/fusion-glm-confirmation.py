import argparse,importlib.util
from pathlib import Path
root=Path('/experiment')
spec=importlib.util.spec_from_file_location('driver',root/'fusion-e2e-run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
d.args=argparse.Namespace(model='glm',pilot=False,tag='confirmation');d.PORT=18480;d.RESULTS=root/'results/glm-confirmation'
# Warm the complete long-prompt C16 flow before each independently measured arm.
for work in d.WORKLOADS:
 if work['name']=='prefill' and work['concurrency']==16:work['warmup']=64
d.main()
