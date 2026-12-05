"""Opt-in phase profiling. No ranges/synchronizations added to production."""
import collections
import json
from pathlib import Path
import tempfile
import time
import argparse
from unittest.mock import patch
import torch
from transformers import AutoTokenizer
from solution.bootstrap import prepare_model
from solution.data import encode_examples
from solution.shared import SharedEngine, RoutedLinear
from solution.tests.benchmark_final import workload


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--engine',default='stable',choices=['stable','native']); args=parser.parse_args()
    torch.set_num_threads(4)
    path=prepare_model()
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    examples=[dict(instruction='Summarize the supplied text.',input='A researcher studies data. '*30,
                   output='The researcher analyses observations. '*12)]*64
    t=time.perf_counter(); encode_examples(examples,tokenizer,512)
    encoding=time.perf_counter()-t
    records=[]
    with tempfile.TemporaryDirectory() as directory:
        cls=SharedEngine
        if args.engine=='native':
            from solution.native import NativeEngine
            cls=NativeEngine
        engine=cls.load(path,'cuda:0',pad_id=0,artifact_dir=directory)
        engine.warmup()
        for hetero in (False,True):
            for key in engine.metrics: engine.metrics[key]=0
            timings=collections.defaultdict(list)
            def wrap(name,fn):
                def call(*args,**kwargs):
                    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    a.record(); start=time.perf_counter()
                    result=fn(*args,**kwargs)
                    cpu=time.perf_counter()-start; b.record()
                    timings[name].append((a,b,cpu))
                    return result
                return call
            original_backward=torch.Tensor.backward
            def backward(tensor,*args,**kwargs):
                return wrap('head_backward' if tensor.ndim==0 else 'decoder_backward',original_backward)(tensor,*args,**kwargs)
            patches=[patch.object(engine,'select',wrap('selection',engine.select)),
                patch.object(engine,'residency',wrap('residency',engine.residency)),
                patch.object(engine.base.model,'forward',wrap('decoder_forward',engine.base.model.forward)),
                patch.object(engine.base.lm_head,'forward',wrap('head_forward',engine.base.lm_head.forward)),
                patch.object(engine,'snapshot',wrap('snapshot',engine.snapshot)),
                patch.object(torch.Tensor,'backward',backward),
                patch.object(torch.nn.utils,'clip_grad_norm_',wrap('clipping',torch.nn.utils.clip_grad_norm_))]
            for p in patches: p.start()
            try:
                torch.cuda.synchronize(); start=time.perf_counter()
                for i,payload in enumerate(workload(hetero)):
                    payload['spec']['train']['epochs']=3
                    s=engine.add('profile'+str(i),payload,resident=False)
                    s.optimizer.step=wrap('optimizer',s.optimizer.step)
                while engine.sessions: engine.advance(list(engine.sessions))
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                phases={name:dict(calls=len(values),cpu_s=sum(v[2] for v in values),
                    cuda_span_s=sum(a.elapsed_time(b) for a,b,_ in values)/1000)
                    for name,values in timings.items()}
                record=dict(workload='heterogeneous' if hetero else 'uniform',wall_s=elapsed,
                    phases=phases,metrics=dict(engine.metrics),tokenization_64_examples_s=encoding)
                records.append(record); print(json.dumps(record,indent=2),flush=True)
            finally:
                for p in reversed(patches): p.stop()
        Path('quick/competitive-profile'+('-native' if args.engine=='native' else '')+'.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__': main()
