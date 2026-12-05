"""Controlled local routing A/B; real frozen Qwen, generic synthetic jobs."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path
import torch
from solution.bootstrap import prepare_model
from solution.shared import SharedEngine
from solution.shared import RoutedLinear
import torch.nn.functional as F
from solution.contracts import ALL_TARGETS, ATTENTION


class ExperimentalGroupedLinear(RoutedLinear):
    """Rejected hypothesis retained only in the benchmark, never in the ZIP."""
    def prepare(self,names):
        self.grouped=False
        if self.mode!='grouped' or len(set(names))==1: return super().prepare(names)
        groups=[]; start=0
        while start<len(names):
            end=start+1
            while end<len(names) and names[end]==names[start]: end+=1
            pair=self.adapters[names[start]] if names[start] in self.adapters else None
            groups.append((start,end,pair)); start=end
        self.route=groups; self.grouped=True

    def forward(self,x):
        if not self.grouped: return super().forward(x)
        result=self.base_layer(x); pieces=[]
        for start,end,pair in self.route:
            piece=result[start:end]
            if pair is not None:
                delta=F.linear(F.linear(x[start:end],pair.A),pair.B)
                piece=torch.add(piece,delta.to(piece.dtype),alpha=pair.scale)
            pieces.append(piece)
        return torch.cat(pieces,dim=0)


def workload(hetero):
    generator=torch.Generator().manual_seed(513)
    result=[]
    for i in range(4):
        length=(96,128,192,256)[i] if hetero else 128
        rank=(4,8,32,64)[i] if hetero else 16
        targets=([ 'q_proj','v_proj'],sorted(ATTENTION),sorted(ALL_TARGETS),sorted(ALL_TARGETS))[i] if hetero else sorted(ALL_TARGETS)
        rows=[]
        for _ in range(12):
            size=length-int(torch.randint(0,8,(),generator=generator))
            ids=torch.randint(100,12000,(size,),generator=generator).tolist()
            rows.append(dict(input_ids=ids,attention_mask=[1]*size,
                labels=[-100]*(size//2)+ids[size//2:],answer_tokens=size-size//2))
        result.append(dict(spec=dict(tier='batch',lora=dict(r=rank,alpha=2*rank,targets=targets),
            train=dict(seed=112+i,lr=.0002,epochs=1,batch_size=4)),rows=rows))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='quick/final-routing-ab.json')
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--chunks',action='store_true')
    parser.add_argument('--optimizer-reference',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as directory:
        engine=SharedEngine.load(prepare_model(),'cuda:0',pad_id=0,artifact_dir=directory)
        for module in engine.modules.values():
            module.__class__=ExperimentalGroupedLinear
            module.mode='stack'; module.grouped=False
        original_backward=engine.backward
        engine.backward=lambda selected: original_backward(sorted(selected,key=lambda item:item[0].sequence))
        optimized_advance=engine.advance
        if args.optimizer_reference:
            import importlib.util
            import sys
            from types import MethodType
            spec=importlib.util.spec_from_file_location('optimizer_reference',args.optimizer_reference)
            reference=importlib.util.module_from_spec(spec)
            sys.modules[spec.name]=reference; spec.loader.exec_module(reference)
            reference_advance=MethodType(reference.SharedEngine.advance,engine)
        engine.warmup()
        records=[]
        for hetero in (False,True):
            # Reverse order on each repeat to reduce clock/temperature bias.
            for repeat in range(3):
                variants=('sync','bulk') if args.optimizer_reference else ('256','512') if args.chunks else ('stack','grouped')
                for variant in (variants if repeat%2==0 else variants[::-1]):
                    mode='stack' if args.chunks or args.optimizer_reference else variant
                    if args.optimizer_reference: engine.advance=reference_advance if variant=='sync' else optimized_advance
                    engine.head_chunk=int(variant) if args.chunks else 256
                    for module in engine.modules.values(): module.mode=mode
                    for key in engine.metrics: engine.metrics[key]=0
                    engine.budget=engine.ceiling
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize(); start=time.perf_counter()
                    for i,payload in enumerate(workload(hetero)): engine.add('job'+str(i),payload,resident=False)
                    while engine.sessions: engine.advance(list(engine.sessions))
                    torch.cuda.synchronize()
                    record=dict(workload='heterogeneous' if hetero else 'uniform',mode=variant,repeat=repeat,
                        seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                        **engine.metrics)
                    records.append(record); print(json.dumps(record),flush=True)
                    Path(args.out).write_text(json.dumps(records,indent=2),encoding='utf-8')
        if args.profile:
            for module in engine.modules.values(): module.mode='stack'
            for i,payload in enumerate(workload(True)): engine.add('profile'+str(i),payload,resident=False)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                engine.advance(list(engine.sessions))
            Path('quick/final-kernels.txt').write_text(profiler.key_averages().table(
                sort_by='self_cuda_time_total',row_limit=30),encoding='utf-8')
        Path(args.out).write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__': main()
