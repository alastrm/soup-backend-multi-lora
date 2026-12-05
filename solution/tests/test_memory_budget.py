"""Real Qwen worst-length/rank admission smoke on the available CUDA device."""
import json
import tempfile
from pathlib import Path
import torch
from solution.bootstrap import prepare_model
from solution.shared import SharedEngine
from solution.contracts import ALL_TARGETS


def main():
    from solution.tests.engine_choice import engine_class
    SharedEngine=engine_class()
    device='cuda:0'
    torch.set_num_threads(4)
    path=prepare_model()
    with tempfile.TemporaryDirectory() as directory:
        engine=SharedEngine.load(path,device,pad_id=0,artifact_dir=directory)
        engine.warmup()
        torch.cuda.reset_peak_memory_stats()
        generator=torch.Generator().manual_seed(77)
        for i,length in enumerate((512,512,1024,1024)):
            ids=torch.randint(100,10000,(length,),generator=generator).tolist()
            row={'input_ids':ids,'attention_mask':[1]*length,'labels':[-100]*(length//2)+ids[length//2:],
                 'answer_tokens':length//2}
            engine.add('stress'+str(i),{'spec':{'tier':'fast' if i==2 else 'batch',
                'lora':{'r':64,'alpha':128,'targets':sorted(ALL_TARGETS)},
                'train':{'seed':i,'lr':2e-4,'batch_size':2,'epochs':1}},'rows':[row,row,row]})
        completed={}
        for _ in range(100):
            if not engine.sessions: break
            results,_=engine.advance(list(engine.sessions))
            for result in results:
                if result['finished']: completed[result['job_id']]=result['done_steps']
        assert completed=={'stress'+str(i):2 for i in range(4)},completed
        assert engine.metrics['shared_micro_batches']>0
        report={'pass':True,'device':torch.cuda.get_device_name(), 'max_len':1024,'r':64,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'completed':completed,'metrics':engine.metrics}
        Path('quick/memory-budget.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))


if __name__=='__main__': main()
