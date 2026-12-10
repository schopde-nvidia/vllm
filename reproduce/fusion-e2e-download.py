import concurrent.futures
import json
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    'glm': ('zai-org/GLM-5.3-Flash', '46a050bec13002ad29ee795c16e61cf4fa3c4a9c'),
    'deepseek': ('deepseek-ai/DeepSeek-V4-Flash-Base', '8855555deef230a27a21a8d6f294b7b7497759b6'),
}

def download(item):
    name,(model,revision)=item
    path=snapshot_download(model,revision=revision,max_workers=8,allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','*.model','*.py','*.tiktoken'])
    record=dict(model=model,revision=revision,path=path)
    Path(f'/experiment/results/{name}-model.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(download,MODELS.items()))
