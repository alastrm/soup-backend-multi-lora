"""Real-Qwen repeated-job stress with ENOSPC, fast arrivals and RAM offload."""
import gc
import io
import json
import math
from pathlib import Path
import tempfile
import time
import weakref
from unittest.mock import patch
import torch
from solution.artifacts import ArtifactStore
from solution.bootstrap import prepare_model
from solution.contracts import ALL_TARGETS, ATTENTION
from solution.export import render_snapshot
from solution.shared import SharedEngine


def main():
    from solution.tests.engine_choice import engine_class
    SharedEngine=engine_class()
    torch.set_num_threads(4)
    generator=torch.Generator().manual_seed(615)
    with tempfile.TemporaryDirectory() as directory:
        engine=SharedEngine.load(prepare_model(),'cuda:0',pad_id=0,artifact_dir=directory)
        engine.warmup()
        # Force disk-first only in this test so every real tar reaches the
        # injected ENOSPC path, then has to survive in the bounded RAM reserve.
        store=ArtifactStore(directory,memory_limit=768*2**20,hard_limit=1024*2**20,wait_timeout=0.,prefer_memory=False)
        # Isolate the configured storage limit from unrelated desktop processes.
        store._available=lambda:8*2**30
        start=time.perf_counter(); completed={}; expected={}; starts={}; fast_latency=[]
        peaks=[]; live_counts=[]; arrivals=0; quantum=0
        targets=(['q_proj','v_proj'],sorted(ATTENTION),sorted(ALL_TARGETS))
        def admit():
            nonlocal arrivals
            i=arrivals; arrivals+=1
            name='stress'+str(i); length=(48,64,96,128)[i%4]
            rows=[]
            for j in range(5):
                ids=torch.randint(100,12000,(length-j,),generator=generator).tolist()
                half=len(ids)//2
                rows.append(dict(input_ids=ids,attention_mask=[1]*len(ids),
                    labels=[-100]*half+ids[half:],answer_tokens=len(ids)-half))
            spec=dict(tier='fast' if i%4==3 else 'batch',
                lora=dict(r=(4,8,32,64)[i%4],alpha=(8,16,64,128)[i%4],targets=targets[i%3]),
                train=dict(seed=1000+i,lr=.0002,epochs=1,batch_size=(2,3,4)[i%3]))
            engine.add(name,dict(spec=spec,rows=rows),resident=False)
            starts[name]=time.perf_counter(); expected[name]=math.ceil(5/spec['train']['batch_size'])
        try:
            with patch.object(store,'_write',side_effect=OSError(28,'injected full filesystem')):
                for _ in range(4): admit()
                while engine.sessions or arrivals<24:
                    if arrivals<24 and (len(engine.sessions)<4 or quantum%3==0): admit()
                    if quantum%4==0: engine.residency(set())
                    results,snapshots=engine.advance(list(engine.sessions))
                    for result in results:
                        if result['finished']: completed[result['job_id']]=result['done_steps']
                    for name,snapshot in snapshots:
                        data=render_snapshot(snapshot[0],snapshot[1])
                        assert store.put(name,data)
                        assert store.get(name)==data
                        if int(name[6:])%4==3: fast_latency.append(time.perf_counter()-starts[name])
                    quantum+=1
                    assert quantum<500
                    peaks.append(torch.cuda.memory_allocated()/2**30)
                    live_counts.append(len(engine.sessions))
                assert completed==expected
                assert store.disk_errors==24
                assert all(not module.adapters for module in engine.modules.values())
                assert not any(p.grad is not None for p in engine.base.parameters())
                # Every result stays readable after many newer exports and across threads.
                from concurrent.futures import ThreadPoolExecutor
                keys=list(completed)
                import tarfile
                import hashlib
                def inspect(key):
                    data=store.get(key)
                    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                        assert archive.getnames()==['adapter_config.json','adapter_model.safetensors']
                    return key,hashlib.sha256(data).hexdigest()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    hashes=list(pool.map(inspect,keys*3))
                assert all(len({h for key,h in hashes if key==name})==1 for name in keys)
                report=dict(pass_=True,jobs=len(completed),repeated_downloads=len(hashes),
                    seconds=time.perf_counter()-start,fast_jobs=len(fast_latency),max_fast_seconds=max(fast_latency),
                    max_live_jobs=max(live_counts),max_allocated_gib=max(peaks),metrics=engine.metrics,
                    storage=store.stats(),disk_files=len(list(store.root.iterdir())))
        finally: store.close()
        engine_ref=weakref.ref(engine); base_ref=weakref.ref(engine.base)
        del engine
        gc.collect(); torch.cuda.empty_cache()
        report['remaining_gpu_bytes']=torch.cuda.memory_allocated()
        assert engine_ref() is None and base_ref() is None,'Model/engine retained after shutdown'
        # cuBLAS workspaces are cached globally per stream, outside the model.
        # Clear that legitimate cache before detecting actual tensor leaks.
        torch._C._cuda_clearCublasWorkspaces()
        report['remaining_after_cublas_clear']=torch.cuda.memory_allocated()
        assert report['remaining_after_cublas_clear']<2**20,'GPU tensors leaked after destroying engine'
        report['pass']=report.pop('pass_')
        Path('quick/final-stress-exports.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
