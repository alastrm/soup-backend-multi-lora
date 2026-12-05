"""Same 12 real examples, same optimizer steps; isolate Stage 1 bottlenecks."""
import argparse
import json
import tempfile
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from solution.bootstrap import prepare_model
from solution.data import encode_examples
from solution.training import TrainingEngine
from solution.shared import SharedEngine


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cuda:0'); args=p.parse_args()
    torch.set_num_threads(4)
    path=prepare_model(); dev=torch.device(args.device)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    job=json.loads(Path('quick/real-jobs.json').read_text(encoding='utf-8'))['jobs'][0]
    rows=encode_examples(job['examples'][:12],tok,job['train']['max_len'])
    payload={'spec':{k:job[k] for k in ('tier','lora','train')},'rows':rows}
    base=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float16,attn_implementation='sdpa').to(dev)
    measured=[]
    with tempfile.TemporaryDirectory() as directory:
        for label,tokens,chunk,ckpt in [('stage1',512,64,True),('larger_micro_no_checkpoint',1024,64,False),('larger_head_chunks',1024,256,False)]:
            engine=TrainingEngine(base,dev,tok.pad_token_id or 0,directory,micro_tokens=tokens,head_chunk=chunk,checkpointing=ckpt)
            engine.warmup()
            # Unload restores the base in-place between variants (never reload weights).
            if not ckpt: base.gradient_checkpointing_disable()
            torch.cuda.synchronize(); start=time.perf_counter(); calls=0
            result=engine.advance('bench',payload); calls+=1
            while not result['finished']: result=engine.advance('bench'); calls+=1
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            measured.append({'variant':label,'seconds':elapsed,'micro_batches':calls})
            base=engine.model.unload(); del engine
            torch.cuda.empty_cache()
        for mode in ('foreach','fused'):
            engine=SharedEngine(base,dev,tok.pad_token_id or 0,directory,token_budget=1024)
            engine.warmup()
            torch.cuda.synchronize(); start=time.perf_counter()
            session=engine.add('bench',payload)
            if mode=='foreach':
                session.optimizer=torch.optim.AdamW(session.params,lr=job['train']['lr'],betas=(.9,.999),
                                                    eps=1e-8,weight_decay=.01,foreach=True)
            while engine.sessions: engine.advance(list(engine.sessions))
            torch.cuda.synchronize()
            measured.append({'variant':'stage2_grouping_'+mode+'_no_chunk_sync','seconds':time.perf_counter()-start,
                             'micro_batches':engine.metrics['micro_batches']})
            for path,module in engine.modules.items():
                parent,_,leaf=path.rpartition('.')
                setattr(base.get_submodule(parent),leaf,module.base_layer)
            del engine
            torch.cuda.empty_cache()
    Path('quick/ablation.json').write_text(json.dumps(measured,indent=2),encoding='utf-8')
    print(json.dumps(measured,indent=2))


if __name__=='__main__': main()
