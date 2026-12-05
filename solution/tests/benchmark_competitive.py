"""Controlled architecture A/B: immutable passed service vs candidate engines."""
import argparse
import copy
import importlib.util
import json
import sys
import tempfile
import time
import zipfile
import functools
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from solution.bootstrap import prepare_model
from solution.tests.benchmark_final import workload


def main():
    p=argparse.ArgumentParser(); p.add_argument('--variants',default='stable,flat')
    p.add_argument('--repeats',type=int,default=3); p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--out',default='quick/competitive-ab.json'); args=p.parse_args()
    torch.set_num_threads(4)
    # WDDM can silently spill CUDA allocations into host RAM instead of raising
    # OOM. Bound the allocator so this benchmark cannot mistake paging for compute.
    torch.cuda.set_per_process_memory_fraction(.80)
    with zipfile.ZipFile('solution-stable-1.7018.zip') as archive:
        code=archive.read('solution/shared.py').decode()
    import types
    reference=types.ModuleType('passed_shared'); sys.modules[reference.__name__]=reference
    exec(compile(code,'passed_shared.py','exec'),reference.__dict__)
    from solution.flat import FlatEngine
    classes={'stable':reference.SharedEngine,'flat':FlatEngine}
    if any(v.startswith('native') for v in args.variants.split(',')):
        from solution.native import NativeEngine
        classes['native']=functools.partial(NativeEngine,fuse_norm=False,zero_b=False)
        classes['native_norm']=functools.partial(NativeEngine,fuse_norm=True,zero_b=False)
        classes['native_zero']=functools.partial(NativeEngine,fuse_norm=True,zero_b=True)
    if 'packed' in args.variants.split(','):
        from solution.packed import PackedEngine
        classes['packed']=functools.partial(PackedEngine,fuse_norm=True,zero_b=False)
    base=AutoModelForCausalLM.from_pretrained(prepare_model(),local_files_only=True,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda:0')
    records=[]
    with tempfile.TemporaryDirectory() as directory:
        for kind in ('uniform','heterogeneous','tiny'):
            for repeat in range(args.repeats):
                variants=args.variants.split(',')
                if repeat%2: variants=variants[::-1]
                for variant in variants:
                    base.config._attn_implementation='sdpa'
                    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
                    for module in base.modules():
                        if isinstance(module,Qwen3RMSNorm): module.__class__=Qwen3RMSNorm
                    engine=classes[variant](base,'cuda:0',0,directory,token_budget=args.tokens)
                    engine.warmup()
                    payloads=workload(kind=='heterogeneous')
                    if kind=='tiny':
                        payloads=payloads+copy.deepcopy(payloads)
                        for i,payload in enumerate(payloads):
                            payload['spec']['train'].update(batch_size=2,seed=300+i)
                            payload['spec']['lora'].update(r=4,alpha=8,targets=['q_proj','v_proj'])
                            for row in payload['rows']:
                                row['input_ids']=row['input_ids'][:32]; row['attention_mask']=[1]*32
                                row['labels']=[-100]*16+row['input_ids'][16:]; row['answer_tokens']=16
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
                    for i,payload in enumerate(payloads): engine.add('job'+str(i),payload,resident=False)
                    while engine.sessions: engine.advance(list(engine.sessions))
                    torch.cuda.synchronize()
                    result=dict(variant=variant,workload=kind,repeat=repeat,tokens=args.tokens,
                        effective_tokens=engine.budget,
                        seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        metrics=dict(engine.metrics))
                    print(json.dumps(result),flush=True); records.append(result)
                    Path(args.out).write_text(json.dumps(records,indent=2),encoding='utf-8')
                    for name,module in engine.modules.items():
                        parent,_,leaf=name.rpartition('.')
                        setattr(base.get_submodule(parent),leaf,module.base_layer)
                    del engine
                    torch.cuda.empty_cache()


if __name__=='__main__': main()
