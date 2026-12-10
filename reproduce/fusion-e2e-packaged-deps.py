import hashlib, importlib.util, json, pathlib, shutil
installed=pathlib.Path(importlib.util.find_spec("vllm").origin).parent
records={}
for variant in ("base","glm","deepseek"):
    target=pathlib.Path("/experiment")/f"source-{variant}"/"vllm"/"vllm_flash_attn"
    def missing(src,dst):
        return shutil.copy2(src,dst) if not pathlib.Path(dst).exists() else str(dst)
    shutil.copytree(installed/"vllm_flash_attn",target,dirs_exist_ok=True,copy_function=missing)
    records[variant]={str(f.relative_to(target)):hashlib.sha256(f.read_bytes()).hexdigest() for f in target.rglob("*.py")}
assert records["base"]==records["glm"]==records["deepseek"]
pathlib.Path("/experiment/results/packaged-flash-attn.json").write_text(json.dumps(records,indent=2))
