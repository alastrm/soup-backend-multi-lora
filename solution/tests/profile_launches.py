"""Operation/launch counts only; profiler wall times are not benchmark results."""
import json
import sys
import tempfile
import types
import zipfile
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from solution.bootstrap import prepare_model
from solution.native import NativeEngine
from solution.tests.benchmark_final import workload


def main():
    torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.8)
    reference=types.ModuleType('profile_passed'); sys.modules[reference.__name__]=reference
    with zipfile.ZipFile('solution-stable-1.7018.zip') as archive:
        exec(compile(archive.read('solution/shared.py'),'passed_shared.py','exec'),reference.__dict__)
    base=AutoModelForCausalLM.from_pretrained(prepare_model(),local_files_only=True,
        dtype=torch.float16,attn_implementation='sdpa').to('cuda:0')
    results=[]
    with tempfile.TemporaryDirectory() as directory:
        for label,cls in [('stable',reference.SharedEngine),('optimized',NativeEngine)]:
            engine=cls(base,'cuda:0',0,directory,token_budget=1024)
            engine.warmup()
            for i,payload in enumerate(workload(False)): engine.add(str(i),payload,resident=False)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profile:
                while engine.sessions: engine.advance(list(engine.sessions))
                torch.cuda.synchronize()
            counts={event.key:event.count for event in profile.key_averages()}
            device_events=[e for e in profile.events() if e.device_type==torch.autograd.DeviceType.CUDA]
            result=dict(engine=label,cuda_events=len(device_events),cuda_trace_available=bool(device_events),
                cuda_kernel_launches=None if not device_events else len(device_events),
                cpu_ops=sum(counts.values()),operators={k:v for k,v in counts.items()
                    if k in ('aten::_to_copy','aten::copy_','aten::empty','aten::bmm','aten::mm',
                             'aten::_fused_adamw_','aten::add_','aten::zero_')})
            results.append(result); print(json.dumps(result),flush=True)
            for name,module in engine.modules.items():
                parent,_,leaf=name.rpartition('.')
                setattr(base.get_submodule(parent),leaf,module.base_layer)
    Path('quick/competitive-launches.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__': main()
