import argparse,hashlib,importlib.util,json,re
from pathlib import Path
root=Path('/experiment');spec=importlib.util.spec_from_file_location('d',root/'fusion-e2e-run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
d.args=argparse.Namespace(model='deepseek',pilot=False,tag='gsm8k-serving');d.PORT=18480;d.RESULTS=root/'results/deepseek-gsm8k-serving';d.RESULTS.mkdir(exist_ok=True)
train=[json.loads(x) for x in (root/'gsm8k-train.jsonl').read_text().splitlines()];test=[json.loads(x) for x in (root/'gsm8k-test.jsonl').read_text().splitlines()][:64]
prefix=''.join(f'Question: {x["question"]}\nAnswer: {x["answer"]}\n\n' for x in train[:5])
dataset=root/'gsm8k-serving-64.jsonl';dataset.write_text(''.join(json.dumps({'prompt':prefix+f'Question: {x["question"]}\nAnswer:','output_tokens':1024})+'\n' for x in test))
(d.RESULTS/'dataset.json').write_text(json.dumps({'purpose':'Independent realistic serving control after synthetic concurrent outputs varied even between unchanged baseline runs. Keep all earlier results.','task':'First64 GSM8K test questions, first5 training examples, fixed order, greedy, natural EOS/stop, max1024 tokens, C16, warmup first16 questions. Four balanced pairs.','prompt_file_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),'dataset_sha256':{s:hashlib.sha256((root/f'gsm8k-{s}.jsonl').read_bytes()).hexdigest() for s in ('train','test')}},indent=2))
d.WORKLOADS=[dict(name='gsm8k',isl='variable',osl=1024,concurrency=16,requests=64,warmup=16)]
original_emit=d.emit
def emit(event,**data):
 if event=='benchmark_start':
  cmd=data['command']
  for flag in ('--random-input-len','--random-output-len','--random-range-ratio'):
   i=cmd.index(flag);del cmd[i:i+2]
  cmd.remove('--ignore-eos');cmd[cmd.index('--dataset-name')+1]='custom'
  cmd.extend(['--dataset-path',str(dataset),'--custom-output-len','1024','--disable-shuffle','--skip-chat-template','--extra-body',json.dumps({'stop':['\n\nQuestion:']})])
 original_emit(event,**data)
 if event=='benchmark_complete' and not data['warmup']:
  result=json.loads((d.RESULTS/data['result']).read_text());samples=[]
  for i,(question,text) in enumerate(zip(test,result['generated_texts'],strict=True)):
   match=re.search(r'####\s*(-?[\d,]+(?:\.\d+)?)',text);actual=match.group(1).replace(',','') if match else None;expected=question['answer'].split('####')[-1].strip().replace(',','');samples.append(dict(index=i,actual=actual,expected=expected,correct=actual==expected))
  q={'correct':sum(x['correct'] for x in samples),'total':64,'max_length_hits':sum(n>=1024 for n in result['output_lens']),'samples':samples}
  (d.RESULTS/f'p{data["phase"]:02d}-timed-quality.json').write_text(json.dumps(q,indent=2));original_emit('timed_quality',phase=data['phase'],correct=q['correct'],total=64,max_length_hits=q['max_length_hits'])
d.emit=emit
def reuse_accuracy(phase):d.emit('accuracy_reference',phase=phase,reference='Original C1 accuracy59/64 both, exact64 completions; timed C16 quality is scored separately for every phase.')
def reuse_profile(phase):d.emit('profile_reference',phase=phase,reference='Unchanged source original profile verifies86 fewer launches.')
d.accuracy=reuse_accuracy;d.profile=reuse_profile;d.main()
