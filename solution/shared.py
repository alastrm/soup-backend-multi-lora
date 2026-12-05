"""Row-isolated mixed-rank LoRA on one resident frozen decoder.

Only examples from each job's CURRENT optimizer step may enter a shared batch.
Reordering those examples by length changes neither membership nor token weights.
"""
from __future__ import annotations
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque, Counter

import torch
from torch import nn
import torch.nn.functional as F

from solution.contracts import ALL_TARGETS
from solution.training import autocast_for, lora_config
from solution.export import save_snapshot, render_snapshot


class Pair(nn.Module):
    def __init__(self, linear, spec, device=None):
        super().__init__()
        r = spec['r']
        # Same construction/reset sequence as PEFT's default LoRA init.
        a = nn.Linear(linear.in_features, r, bias=False)
        b = nn.Linear(r, linear.out_features, bias=False)
        nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        nn.init.zeros_(b.weight)
        self.A = nn.Parameter(a.weight.detach().to(device or linear.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(b.weight.detach().to(device or linear.weight.device, dtype=torch.float32))
        self.scale = spec['alpha'] / r


class RoutedLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base_layer = linear
        self.adapters = nn.ModuleDict()
        self.route = None
        self.single = False

    def prepare(self, names):
        pairs = [self.adapters[n] if n in self.adapters else None for n in names]
        if not any(p is not None for p in pairs):
            self.route = None
            return
        self.single = len(set(names)) == 1
        if self.single:
            p = pairs[0]
            self.route = (p.A, p.B, p.scale)
            return
        rank = max(p.A.shape[0] for p in pairs if p is not None)
        weight = self.base_layer.weight
        missing = any(p is None for p in pairs)
        zero_a = weight.new_zeros((rank, weight.shape[1]), dtype=torch.float32) if missing else None
        zero_b = weight.new_zeros((weight.shape[0], rank), dtype=torch.float32) if missing else None
        scales = {p.scale for p in pairs if p is not None}
        common_scale = next(iter(scales)) if len(scales)==1 else None
        # Cache padded weights per adapter WITHIN this graph, not per row.
        # Never cache differentiable weights across optimizer updates.
        packed = {}
        for p in pairs:
            if p is not None and id(p) not in packed:
                a = p.A if p.A.shape[0]==rank else F.pad(p.A,(0,0,0,rank-p.A.shape[0]))
                b = p.B if p.B.shape[1]==rank else F.pad(p.B,(0,rank-p.B.shape[1]))
                packed[id(p)] = (a,b if common_scale is not None else b*p.scale)
        aa, bb = [], []
        for p in pairs:
            aa.append(packed[id(p)][0] if p is not None else zero_a)
            bb.append(packed[id(p)][1] if p is not None else zero_b)
        self.route = (torch.stack(aa).transpose(1,2), torch.stack(bb).transpose(1,2), common_scale or 1.)

    def forward(self, x):
        result = self.base_layer(x)
        if self.route is None: return result
        a, b, scale = self.route
        if self.single:
            delta = F.linear(F.linear(x, a), b)
        else:
            delta = torch.bmm(torch.bmm(x, a), b)
        return torch.add(result,delta.to(result.dtype),alpha=scale)


@dataclass
class SharedSession:
    name: str
    spec: dict
    rows: list
    params: list
    optimizer: object
    sequence: int
    scale: float
    epoch: int = 0
    cursor: int = 0
    done_steps: int = 0
    pending: list = field(default_factory=list)
    step_tokens: int = 0
    loss_sum: object = None
    loss: float | None = None
    resident: bool | None = True
    wait_quanta: int = 0
    optimizer_ready: bool = False

    def begin(self, device):
        tr = self.spec['train']
        order = torch.randperm(len(self.rows), generator=torch.Generator().manual_seed(tr['seed']+self.epoch)).tolist()
        # Sort WITHIN the original shuffled logical step, never across its boundary.
        self.pending = sorted(order[self.cursor:self.cursor+tr['batch_size']], key=lambda i: len(self.rows[i]['input_ids']))
        self.step_tokens = sum(self.rows[i]['answer_tokens'] for i in self.pending)
        self.loss_sum = torch.zeros((), device=device)
        self.optimizer.zero_grad(set_to_none=True)


class SharedEngine:
    def __init__(self, base, device, pad_id, artifact_dir, token_budget=None, head_chunk=256, checkpointing=False):
        self.device = torch.device(device)
        self.base = base.requires_grad_(False)
        self.base.config.use_cache = False
        if checkpointing: self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        else: self.base.gradient_checkpointing_disable()
        self.base.train()
        self.modules = {}
        for name, module in list(base.named_modules()):
            if isinstance(module, nn.Linear) and name.rsplit('.',1)[-1] in ALL_TARGETS:
                parent_name, _, leaf = name.rpartition('.')
                wrapped = RoutedLinear(module)
                setattr(base.get_submodule(parent_name), leaf, wrapped)
                self.modules[name] = wrapped
        self.sessions = {}
        self.pad_id, self.artifact_dir = pad_id, Path(artifact_dir)
        cuda = self.device.type == 'cuda'
        total = torch.cuda.get_device_properties(self.device).total_memory if cuda else 0
        self.ceiling = token_budget or (2560 if total >= 12*2**30 else 1024 if cuda else 256)
        self.budget = self.ceiling
        self.max_rows = 16
        self.sequence = 0
        self.hot = []
        self.hot_limit = 8 if total>=12*2**30 else 4
        self.head_chunk = head_chunk
        self.metrics = {'micro_batches': 0, 'shared_micro_batches': 0, 'max_shared_jobs': 0,
                        'real_tokens': 0, 'padded_tokens': 0, 'oom_retries': 0, 'overflow_retries': 0}
        self.shared_jobs = {}

    @classmethod
    def load(cls, path, device, **kwargs):
        from transformers import AutoModelForCausalLM
        dev = torch.device(device)
        base = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
             dtype=torch.float16 if dev.type == 'cuda' else torch.float32, attn_implementation='sdpa').to(dev)
        return cls(base, device, **kwargs)

    def add(self, name, payload, resident=True):
        spec, rows = payload['spec'], payload['rows']
        params = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(spec['train']['seed'])
            for path, module in self.modules.items():
                if path.rsplit('.',1)[-1] in spec['lora']['targets']:
                    pair = Pair(module.base_layer, spec['lora'],None if resident else 'cpu')
                    module.adapters[name] = pair
                    params.extend([pair.A, pair.B])
        cuda = self.device.type == 'cuda'
        optimizer = torch.optim.AdamW(params, lr=spec['train']['lr'], betas=(.9,.999), eps=1e-8,
                                      weight_decay=.01, fused=cuda, foreach=None if cuda else True)
        session = SharedSession(name, spec, rows, params, optimizer, self.sequence, 128. if cuda else 1.)
        self.sequence += 1
        session.resident = resident
        self.sessions[name] = session
        session.begin(self.device if resident else torch.device('cpu'))
        return session

    def residency(self, wanted, initializing=None):
        initializing=wanted if initializing is None else initializing
        for name, session in self.sessions.items():
            active = name in wanted
            initialize=active and name in initializing and not session.optimizer_ready
            if session.resident == active and not initialize: continue
            dest = self.device if active else torch.device('cpu')
            # None denotes a partially completed migration. A retry must visit
            # every parameter even if some already reached their destination.
            session.resident=None
            # Allocate AdamW's standard fp32 zero states before the forward, not
            # halfway through a commit of several adapters. An OOM is retryable.
            if initialize:
                for p in session.params:
                    state=session.optimizer.state[p]
                    if not state:
                        state.update(step=torch.zeros((),dtype=torch.float32,device=dest),
                            exp_avg=torch.zeros_like(p,device=dest),
                            exp_avg_sq=torch.zeros_like(p,device=dest))
            for p in session.params:
                # Transactional per parameter: preserve the original gradient if
                # any allocation fails, including for an untouched hot adapter.
                data=p.data.to(dest)
                grad=p.grad.to(dest) if p.grad is not None else None
                state={key:value.to(dest) if torch.is_tensor(value) else value
                       for key,value in session.optimizer.state.get(p,{}).items()}
                p.grad=None; p.data=data; p.grad=grad
                session.optimizer.state[p].update(state)
            session.loss_sum = session.loss_sum.to(dest)
            session.resident = active
            if initialize: session.optimizer_ready=True

    def select(self, names):
        sessions = sorted((self.sessions[n] for n in names), key=lambda s: (s.spec['tier'] != 'fast', s.sequence))
        candidates=[]
        for s in sessions:
            for position, index in enumerate(s.pending):
                candidates.append((s,index,position,len(s.rows[index]['input_ids'])))
        fast = [c for c in candidates if c[0].spec['tier']=='fast']
        forced = max(sessions,key=lambda s:s.wait_quanta) if not fast else None
        if forced is not None and forced.wait_quanta<3: forced=None
        anchors = ([fast[0][3]] if fast else [len(forced.rows[forced.pending[0]]['input_ids'])]
                   if forced else sorted({c[3] for c in candidates if c[2]==0}))
        best,best_score = [],-1
        for anchor in anchors:
            major=getattr(self,'adapter_major',False)
            def priority(c):
                prefix=(c[0] is not forced if forced else False,c[0].spec['tier']!='fast' if fast else False)
                if major:
                    first=len(c[0].rows[c[0].pending[0]]['input_ids'])
                    return prefix+(abs(math.log(max(1,first)/max(1,anchor))),c[0].sequence,c[2])
                return prefix+(c[2]!=0,abs(math.log(max(1,c[3])/max(1,anchor))),c[0].sequence,c[2])
            ordered=sorted(candidates,key=priority)
            selected=[]; length=0; real=0; fast_tokens=0
            deferred=[]
            for s,index,pos,size in ordered:
                if len(selected)>=self.max_rows: break
                if selected and max(size,anchor)/max(1,min(size,anchor))>1.6: continue
                alignment=getattr(self,'pad_multiple',1)
                proposed=math.ceil(max(length,size)/alignment)*alignment*(len(selected)+1)
                # A long/r64 row gets the conservative two-row T4 admission limit.
                max_rank=max([s.spec['lora']['r']]+[q.spec['lora']['r'] for q,_,_ in selected])
                limit=min(self.budget,2048) if max(length,size)>=768 and max_rank>=32 else self.budget
                if selected and proposed>limit: continue
                if fast and s.spec['tier']=='fast' and fast_tokens>=self.budget*.8:
                    deferred.append((s,index,pos,size)); continue
                selected.append((s,index,s.rows[index])); length=max(length,size); real+=size
                if s.spec['tier']=='fast': fast_tokens+=size
            # Return spare budget to fast if no compatible batch neighbour used it.
            for s,index,pos,size in deferred:
                max_rank=max([s.spec['lora']['r']]+[q.spec['lora']['r'] for q,_,_ in selected])
                limit=min(self.budget,2048) if max(length,size)>=768 and max_rank>=32 else self.budget
                if len(selected)<self.max_rows and math.ceil(max(length,size)/getattr(self,'pad_multiple',1))*getattr(self,'pad_multiple',1)*(len(selected)+1)<=limit:
                    selected.append((s,index,s.rows[index])); length=max(length,size); real+=size
            padded=max(1,math.ceil(length/getattr(self,'pad_multiple',1))*getattr(self,'pad_multiple',1)*len(selected))
            score=real*(real/padded)
            if score>best_score: best,best_score=selected,score
        return best

    def backward(self, selected):
        wanted=list(dict.fromkeys(s.name for s,_,_ in selected))
        new_fast=any(self.sessions[n].spec['tier']=='fast' and n not in self.hot for n in wanted)
        self.hot=[n for n in self.hot if n in self.sessions and n not in wanted]+wanted
        keep=set(self.hot[-self.hot_limit:])|set(wanted)
        if new_fast: keep={n for n in keep if n in wanted or self.sessions[n].spec['tier']=='fast'}
        # Allocate first-step states only when this quantum will commit the job.
        # Partial steps need gradients but do not yet need AdamW moments in VRAM.
        counts=Counter(s.name for s,_,_ in selected)
        committing={name for name,count in counts.items() if count==len(self.sessions[name].pending)}
        self.residency(keep,committing)
        # Build on CPU, then transfer each tensor once. All gather indices and
        # token-owner counts are known on CPU: no CUDA nonzero/item in this path.
        length = max(len(row['input_ids']) for _,_,row in selected)
        alignment=getattr(self,'pad_multiple',1)
        length=math.ceil(length/alignment)*alignment
        ids = torch.full((len(selected),length), self.pad_id, dtype=torch.long)
        att = torch.zeros_like(ids)
        positions, targets, owners, weights = [], [], [], []
        unique = list(dict.fromkeys(s.name for s,_,_ in selected))
        owner_index = {name:i for i,name in enumerate(unique)}
        for i,(s,_,row) in enumerate(selected):
            size = len(row['input_ids'])
            ids[i,:size] = torch.tensor(row['input_ids'])
            att[i,:size] = torch.tensor(row['attention_mask'])
            owner=owner_index[s.name]
            weight=s.scale/s.step_tokens
            for t,label in enumerate(row['labels'][1:]):
                if label != -100:
                    positions.append(i*length+t); targets.append(label)
                    owners.append(owner); weights.append(weight)
        positions = torch.tensor(positions, device=self.device)
        targets = torch.tensor(targets, device=self.device)
        owners = torch.tensor(owners, device=self.device)
        weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        names = [s.name for s,_,_ in selected]
        sums = torch.zeros(len(unique), device=self.device)
        with autocast_for(self.device):
            for module in self.modules.values(): module.prepare(names)
            hidden = self.base.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device), use_cache=False).last_hidden_state
            h = hidden.reshape(-1, hidden.shape[-1]).index_select(0,positions)
            leaf = h.detach().requires_grad_(True)
            for start in range(0,len(targets),self.head_chunk):
                end = start+self.head_chunk
                logits = self.base.lm_head(leaf[start:end])
                losses = F.cross_entropy(logits.float(), targets[start:end], reduction='none')
                with torch.no_grad(): sums.index_add_(0,owners[start:end],losses.detach())
                (losses*weights[start:end]).sum().backward()
                del logits, losses
            h.backward(leaf.grad)
        for module in self.modules.values(): module.route = None
        for i,name in enumerate(unique): self.sessions[name].loss_sum.add_(sums[i])

    def snapshot(self, session):
        state = {}
        for path, module in self.modules.items():
            if session.name in module.adapters:
                pair = module.adapters[session.name]
                for key in ('A','B'):
                    state['base_model.model.'+path+'.lora_'+key+'.weight'] = getattr(pair,key).detach().cpu().contiguous().clone()
        config = lora_config(session.spec['lora']).to_dict()
        config.update(base_model_name_or_path='Qwen/Qwen3-0.6B', inference_mode=True)
        return config,state,str(self.artifact_dir/session.name)

    def remove(self, name):
        session = self.sessions.pop(name)
        session.optimizer.zero_grad(set_to_none=True)
        for module in self.modules.values():
            module.route = None
            if name in module.adapters: del module.adapters[name]

    def advance(self, names):
        selected = self.select(names)
        touched = list(dict.fromkeys(s.name for s,_,_ in selected))
        for name in names:
            self.sessions[name].wait_quanta = 0 if name in touched else self.sessions[name].wait_quanta+1
        oom=None
        try:
            self.backward(selected)
        except torch.OutOfMemoryError as exc:
            oom=str(exc)
        if oom is not None:
            # Outside the except block: traceback-held activations have gone.
            # No optimizer has run. Replay current steps of all touched jobs.
            for module in self.modules.values(): module.route = None
            for name in touched: self.sessions[name].begin(self.device)
            self.metrics['oom_retries'] += 1
            if self.budget <= 128:
                if not self.base.is_gradient_checkpointing:
                    self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                elif self.head_chunk > 32: self.head_chunk //= 2
                else: raise torch.OutOfMemoryError(oom)
            failed_budget=self.budget
            self.budget = max(1,failed_budget//2)
            self.ceiling = min(self.ceiling,max(self.budget,int(failed_budget*.8)))
            self.max_rows = max(1,self.max_rows//2)
            self.hot_limit = max(1,self.hot_limit//2)
            import gc
            gc.collect()
            if self.device.type == 'cuda': torch.cuda.empty_cache()
            return [], []
        self.metrics['micro_batches'] += 1
        self.metrics['shared_micro_batches'] += len(touched)>1
        self.metrics['max_shared_jobs'] = max(self.metrics['max_shared_jobs'],len(touched))
        if len(touched)>1:
            for name in touched: self.shared_jobs[name] = self.shared_jobs.get(name,0)+1
        self.metrics['real_tokens'] += sum(len(row['input_ids']) for _,_,row in selected)
        alignment=getattr(self,'pad_multiple',1)
        self.metrics['padded_tokens'] += len(selected)*math.ceil(max(len(row['input_ids']) for _,_,row in selected)/alignment)*alignment
        for s,index,_ in selected: s.pending.remove(index)
        results, snapshots = [], []
        for name in touched:
            s = self.sessions[name]
            if not s.pending:
                grads = [p.grad for p in s.params if p.grad is not None]
                torch._foreach_mul_(grads,1/s.scale)
                norm = torch.nn.utils.clip_grad_norm_(s.params,1.,foreach=True)
                if not bool(torch.isfinite(norm)):
                    s.scale /= 2
                    self.metrics['overflow_retries'] += 1
                    if s.scale < 2**-16: raise FloatingPointError('persistent gradient overflow')
                    s.begin(self.device)
                    continue
                s.optimizer.step()
                s.loss = float(s.loss_sum/s.step_tokens)
                s.done_steps += 1
                tr = s.spec['train']
                s.cursor += min(tr['batch_size'],len(s.rows)-s.cursor)
                if s.cursor == len(s.rows): s.epoch += 1; s.cursor = 0
                finished = s.epoch == tr['epochs']
                results.append({'job_id': name,'done_steps': s.done_steps,'loss': s.loss,'finished': finished})
                if finished:
                    snapshots.append((name,self.snapshot(s)))
                    self.remove(name)
                else: s.begin(self.device)
        if self.device.type == 'cuda':
            free,_ = torch.cuda.mem_get_info(self.device)
            if free > 2*2**30 and self.budget < self.ceiling:
                self.budget = min(self.ceiling,self.budget+64)
        return results,snapshots

    def warmup(self):
        spec = {'tier':'batch','lora':{'r':4,'alpha':8,'targets':sorted(ALL_TARGETS)},
                'train':{'seed':0,'lr':1e-4,'epochs':1,'batch_size':1}}
        row = {'input_ids':[1]*16,'labels':[-100]*8+[1]*8,'attention_mask':[1]*16,'answer_tokens':8}
        for i,r in enumerate((4,8)):
            import copy
            s = copy.deepcopy(spec); s['lora']['r'] = r
            self.add('warm'+str(i),{'spec':s,'rows':[row]})
        while self.sessions: self.advance(list(self.sessions))
        for key in self.metrics: self.metrics[key] = 0
        self.shared_jobs.clear()
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)


def worker_main(index,device,model_path,pad_id,artifact_dir,commands,events):
    import traceback
    torch.set_num_threads(int(os.getenv('SOUP_CPU_THREADS','4')))
    pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='export')
    pending=deque()
    export_limit=int(float(os.getenv('SOUP_EXPORT_QUEUE_GIB','.5'))*2**30)
    try:
        if device.startswith('cuda'):
            torch.cuda.set_device(torch.device(device))
            fraction=os.getenv('SOUP_CUDA_MEMORY_FRACTION', '.8' if os.name=='nt' else '1')
            torch.cuda.set_per_process_memory_fraction(float(fraction),torch.device(device))
        backend=os.getenv('SOUP_COMPUTE_BACKEND','auto')
        engine_class=SharedEngine
        extra={}
        if backend in {'auto','native','flat'}:
            from solution.flat import FlatEngine
            engine_class=FlatEngine
            if backend!='flat' and device.startswith('cuda'):
                try:
                    from solution.cuda_kernels import get_kernels
                    get_kernels(device)
                    from solution.native import NativeEngine
                    engine_class=NativeEngine
                    extra['fuse_norm']=os.getenv('SOUP_FUSED_NORM','1')=='1'
                except (OSError,RuntimeError) as exc:
                    if backend!='auto': raise
                    import logging
                    logging.getLogger(__name__).warning('native CUDA unavailable; using flat torch routing: %s',exc)
        elif backend!='stable': raise ValueError('unknown SOUP_COMPUTE_BACKEND')
        engine = engine_class.load(model_path,device,pad_id=pad_id,artifact_dir=artifact_dir,
            token_budget=int(os.environ['SOUP_MICRO_TOKENS']) if 'SOUP_MICRO_TOKENS' in os.environ else None,
            head_chunk=int(os.getenv('SOUP_HEAD_CHUNK','256')),
            checkpointing=os.getenv('SOUP_CHECKPOINTING','0')=='1',**extra)
        engine.warmup()
        info={'backend':type(engine).__name__,'fused_norm':bool(extra.get('fuse_norm',False)),
              'turing_sdpa':getattr(engine,'turing_sdpa',False),'pad_multiple':getattr(engine,'pad_multiple',1),
              'zero_b_fastpath':getattr(engine,'zero_b_fastpath',False),
              'adapter_major':getattr(engine,'adapter_major',False),
              'kernel_target':'compute_75' if type(engine).__name__=='NativeEngine' else None}
        events.put({'kind':'ready','worker':index,'metrics':{**engine.metrics,**info}})
    except Exception:
        events.put({'kind':'startup_error','worker':index,'error':traceback.format_exc()}); return
    def export(name,snapshot):
        try:
            data = render_snapshot(snapshot[0],snapshot[1])
            events.put({'kind':'artifact','worker':index,'job_id':name,'data':data})
        except Exception:
            events.put({'kind':'export_error','worker':index,'job_id':name,'error':traceback.format_exc()})
    while True:
        command = commands.get()
        if command is None: break
        try:
            # Bound CPU snapshots in ThreadPoolExecutor's otherwise unbounded
            # queue. One quantum may exceed the target, but never accumulates
            # with an unbounded number of previous quanta.
            while pending and pending[0][0].done(): pending.popleft()
            while pending and sum(size for _,size in pending)>export_limit:
                future,_=pending.popleft(); future.result()
            for name,payload in command:
                if payload is not None: engine.add(name,payload,resident=False)
            results,snapshots = engine.advance([name for name,_ in command])
            events.put({'kind':'batch','worker':index,'results':results,'metrics':{**engine.metrics,**info},
                        'token_budget':engine.budget,'shared_jobs':dict(engine.shared_jobs)})
            for name,snapshot in snapshots:
                size=sum(v.numel()*v.element_size() for v in snapshot[1].values())
                pending.append((pool.submit(export,name,snapshot),size))
        except Exception:
            events.put({'kind':'batch_error','worker':index,'jobs':[n for n,_ in command],'error':traceback.format_exc()})
            for name,_ in command:
                if name in engine.sessions: engine.remove(name)
    pool.shutdown(wait=True)
