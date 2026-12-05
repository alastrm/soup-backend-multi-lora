"""Two virtual workers replay measured Qwen quanta on ONE physical GPU.

This is a scheduling experiment, not a 2xT4 score or concurrent-GPU benchmark.
"""
import collections
import copy
import heapq
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
from unittest.mock import patch
import torch
from transformers import AutoModelForCausalLM
from solution.bootstrap import prepare_model
from solution.contracts import JobSpec
from solution.native import NativeEngine
from solution.scheduler import Scheduler


def jobs(seed):
    generator=torch.Generator().manual_seed(seed)
    result=[]
    for i in range(24):
        count=(8,12,16,24,32,48)[i%6]
        length=(32,64,96,128)[i%4]
        examples=[dict(instruction='Test',output='Answer')]*count
        spec=JobSpec.model_validate(dict(tier='fast' if i>=18 else 'batch',
            lora=dict(r=8,alpha=16,targets=['q_proj','v_proj']),
            train=dict(seed=seed+i,lr=.0002,epochs=1,batch_size=4,max_len=128),examples=examples))
        rows=[]
        for j in range(count):
            ids=torch.randint(100,12000,(length-j%5,),generator=generator).tolist()
            half=len(ids)//2
            rows.append(dict(input_ids=ids,labels=[-100]*half+ids[half:],attention_mask=[1]*len(ids),answer_tokens=len(ids)-half))
        result.append((0. if i<18 else (i-17)*.3,spec,rows))
    return result


def replay(models,directory,mode,seed):
    s=Scheduler.__new__(Scheduler)
    s.devices=['virtual:0','virtual:1']; s.lock=threading.RLock(); s.jobs={}
    s.busy=[False,False]; s.last_job=[None,None]; s.preemptions=0
    s.commands=[queue.Queue(),queue.Queue()]
    engines=[NativeEngine(base,'cuda:0',0,directory,token_budget=512,head_chunk=64) for base in models]
    for engine in engines: engine.warmup()
    arrivals=jobs(seed); events=[]; submitted=0; now=0.; serial=0
    finished={}; arrival_times={}; idle=[0.,0.]; service=[0.,0.]
    epoch=time.time()
    with patch.dict(os.environ,{'SOUP_SCHEDULER':mode}),patch('solution.scheduler.time.time',side_effect=lambda:epoch+now):
        while len(finished)<len(arrivals):
            while submitted<len(arrivals) and arrivals[submitted][0]<=now+1e-9:
                at,spec,rows=arrivals[submitted]
                reply=s.submit(spec,rows); arrival_times[reply['job_id']]=at; submitted+=1
            while events and events[0][0]<=now+1e-9:
                _,_,worker,results=heapq.heappop(events)
                s.busy[worker]=False
                for job in s.jobs.values():
                    if job.owner==worker: job.in_flight=False
                for result in results:
                    job=s.jobs[result['job_id']]; job.done_steps=result['done_steps']
                    if result['finished']:
                        job.status='done'; finished[job.job_id]=now
            s._dispatch_shared()
            for worker,command_queue in enumerate(s.commands):
                if command_queue.empty(): continue
                command=command_queue.get_nowait()
                torch.cuda.synchronize(); start=time.perf_counter()
                for name,payload in command:
                    if payload is not None: engines[worker].add(name,payload,resident=False)
                results,_=engines[worker].advance([name for name,_ in command])
                torch.cuda.synchronize(); duration=time.perf_counter()-start
                service[worker]+=duration; serial+=1
                heapq.heappush(events,(now+duration,serial,worker,results))
            future=([events[0][0]] if events else [])+([arrivals[submitted][0]] if submitted<len(arrivals) else [])
            if not future: break
            next_time=min(future)
            for worker in range(2):
                if not s.busy[worker]: idle[worker]+=next_time-now
            now=next_time
    assert len(finished)==len(arrivals)
    fast=[finished[j.job_id]-arrival_times[j.job_id] for j in s.jobs.values() if j.spec['tier']=='fast']
    result=dict(mode=mode,seed=seed,virtual_makespan_s=now,measured_service_s=service,
        virtual_idle_s=idle,max_fast_response_s=max(fast),jobs=len(finished),quanta=serial,
        method='Measured sequential Qwen quanta, two virtual workers, ONE physical RTX 4060')
    for engine in engines:
        for name,module in engine.modules.items():
            parent,_,leaf=name.rpartition('.')
            setattr(engine.base.get_submodule(parent),leaf,module.base_layer)
    return result


def main():
    if not hasattr(Scheduler,'_dispatch_cost'):
        raise SystemExit('Cost policy was rejected. Reproduce this experiment from research commit 93851f2.')
    torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.8)
    base=AutoModelForCausalLM.from_pretrained(prepare_model(),local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').to('cuda:0')
    models=[base,copy.deepcopy(base)]
    records=[]
    with tempfile.TemporaryDirectory() as directory:
        for repeat,seed in enumerate((17,29,43)):
            for mode in (('stable','cost') if repeat%2==0 else ('cost','stable')):
                record=replay(models,directory,mode,seed); records.append(record)
                print(json.dumps(record),flush=True)
                Path('quick/competitive-scheduler-replay.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
                torch.cuda.empty_cache()


if __name__=='__main__': main()
