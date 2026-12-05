"""Alternate archived/current engines on identical Qwen weights and generic data."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import subprocess
import torch
from transformers import AutoModelForCausalLM
from solution.bootstrap import prepare_model
from solution.tests.benchmark_final import workload


def load_class(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module; spec.loader.exec_module(module)
    return module.SharedEngine


def main():
    torch.set_num_threads(4)
    classes=dict(before=load_class('quick/final-before/solution/shared.py','archived_engine'),
                 after=load_class('solution/shared.py','final_engine'))
    base=AutoModelForCausalLM.from_pretrained(prepare_model(),local_files_only=True,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda:0')
    records=[]
    with tempfile.TemporaryDirectory() as directory:
        for heterogeneous in (False,True):
            for repeat in range(3):
                for variant in (('before','after') if repeat%2==0 else ('after','before')):
                    engine=classes[variant](base,'cuda:0',0,directory)
                    engine.warmup()
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter()
                    for i,payload in enumerate(workload(heterogeneous)):
                        engine.add('job'+str(i),payload,resident=False)
                    while engine.sessions: engine.advance(list(engine.sessions))
                    torch.cuda.synchronize()
                    record=dict(variant=variant,repeat=repeat,
                        workload='heterogeneous' if heterogeneous else 'uniform',
                        seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        **engine.metrics)
                    record['gpu_telemetry']=subprocess.run(['nvidia-smi',
                        '--query-gpu=clocks.sm,power.draw,temperature.gpu','--format=csv,noheader'],
                        capture_output=True,text=True,check=True).stdout.strip()
                    records.append(record); print(json.dumps(record),flush=True)
                    Path('quick/final-versions-ab.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                    for path,module in engine.modules.items():
                        parent,_,leaf=path.rpartition('.')
                        setattr(base.get_submodule(parent),leaf,module.base_layer)
                    del engine


if __name__=='__main__': main()
