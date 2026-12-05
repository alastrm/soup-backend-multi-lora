"""Packed shared frozen-model pass, per-example causal boundaries and user LoRA groups."""
from collections import Counter
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from solution.native import NativeEngine, NativeLinear, RoutedDelta
from solution.training import autocast_for
from solution.varlen import packed_attention


class PackedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,base,plan,*parameters):
        count,length=plan['group_count'],plan['group_length']
        cache=plan['gather_cache']
        key=(x.data_ptr(),x.shape,x.stride())
        if cache.get('key')==key:
            grouped=cache['grouped']
        else:
            grouped=torch.empty((count,length,x.shape[-1]),device=x.device,dtype=x.dtype)
            plan['kernels'].group('group_gather',[x,plan['groups'],grouped],count,length,x.shape[-1])
            # Q/K/V and gate/up consume the same immutable input. Keep just the
            # latest input so checkpointing can still release earlier activations.
            cache.clear(); cache.update(key=key,input=x,grouped=grouped)
        delta=RoutedDelta.forward(ctx,grouped,plan,*parameters)
        output=torch.empty_like(base)
        plan['kernels'].group('group_scatter',[delta,base,plan['groups'],output],count,length,base.shape[-1],plan['scale'],True)
        ctx.original_shape=x.shape
        return output

    @staticmethod
    def backward(ctx,gradient):
        p=ctx.plan; count,length=p['group_count'],p['group_length']
        gradient=gradient.contiguous()
        grouped=torch.empty((count,length,gradient.shape[-1]),device=gradient.device,dtype=gradient.dtype)
        p['kernels'].group('group_gather',[gradient,p['groups'],grouped],count,length,gradient.shape[-1],p['scale'])
        gx=RoutedDelta.backward(ctx,grouped)[0]
        result=None
        if gx is not None:
            result=torch.empty(ctx.original_shape,device=gx.device,dtype=gx.dtype)
            p['kernels'].group('group_scatter',[gx,gx,p['groups'],result],count,length,gx.shape[-1],1.,False)
        return (result,gradient,None)+tuple(None for _ in range(ctx.parameter_count))


class PackedLinear(NativeLinear):
    def forward(self,x):
        if not self.native_enabled: return super().forward(x)
        if self.native_plan['single']: return super().forward(x)
        x=x.contiguous()
        base=self.base_layer(x)
        return PackedDelta.apply(x,base,self.native_plan,*self.native_plan['parameters'])


class PackedEngine(NativeEngine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.device.type!='cuda': raise ValueError('packed backend requires CUDA')
        for module in self.modules.values(): module.__class__=PackedLinear
        self.attentions=[m for m in self.base.modules() if isinstance(m,Qwen3Attention)]
        ALL_ATTENTION_FUNCTIONS.register('soup_varlen',packed_attention)
        self._packing=None
        self.gather_cache={}
        self.max_rows=32
        self.metrics['lora_group_tokens']=0

    def select(self,names):
        sessions=sorted((self.sessions[n] for n in names),key=lambda s:(s.spec['tier']!='fast',-min(s.wait_quanta,4),s.sequence))
        chosen=[]; cursor={s.name:0 for s in sessions}; tokens=0; long_rank=False
        while len(chosen)<self.max_rows:
            added=False
            for s in sessions:
                pos=cursor[s.name]
                if pos>=len(s.pending): continue
                index=s.pending[pos]; row=s.rows[index]; size=len(row['input_ids'])
                proposed_long=long_rank or size>=768 and s.spec['lora']['r']>=32
                limit=min(self.budget,2048) if proposed_long else self.budget
                if chosen and tokens+size>limit: continue
                chosen.append((s,index,row)); tokens+=size; long_rank=proposed_long
                cursor[s.name]+=1; added=True
                if len(chosen)>=self.max_rows: break
            if not added: break
        self._last_selection=chosen
        return chosen

    def residency(self,wanted,initializing=None):
        super().residency(wanted,initializing)
        if self._packing is not None:
            groups,length=self._packing
            for module in self.modules.values():
                if module.native_plan is not None:
                    module.native_plan.update(groups=groups,group_count=len(groups),group_length=length,gather_cache=self.gather_cache)

    def backward(self,selected):
        selected=sorted(selected,key=lambda item:item[0].sequence)
        wanted=list(dict.fromkeys(s.name for s,_,_ in selected))
        group_sizes=[sum(len(row['input_ids']) for s,_,row in selected if s.name==name) for name in wanted]
        groups=[]; start=0
        for size in group_sizes: groups.append([start,size]); start+=size
        group_tensor=torch.tensor(groups,dtype=torch.int32,device=self.device)
        self._packing=group_tensor,max(group_sizes)
        self._native_names=wanted
        self._gradient_wanted=set(wanted)
        previous=self.base.config._attn_implementation
        try:
            new_fast=any(self.sessions[n].spec['tier']=='fast' and n not in self.hot for n in wanted)
            self.hot=[n for n in self.hot if n in self.sessions and n not in wanted]+wanted
            keep=set(self.hot[-self.hot_limit:])|set(wanted)
            if new_fast: keep={n for n in keep if n in wanted or self.sessions[n].spec['tier']=='fast'}
            counts=Counter(s.name for s,_,_ in selected)
            self.residency(keep,{n for n,c in counts.items() if c==len(self.sessions[n].pending)})
            ids=[]; positions=[]; targets=[]; owners=[]; weights=[]; position_ids=[]; cu=[0]
            index_of={name:i for i,name in enumerate(wanted)}
            for s,_,row in selected:
                offset=len(ids); ids.extend(row['input_ids']); size=len(row['input_ids'])
                position_ids.extend(range(size)); cu.append(len(ids))
                for t,label in enumerate(row['labels'][1:]):
                    if label!=-100:
                        positions.append(offset+t); targets.append(label)
                        owners.append(index_of[s.name]); weights.append(s.scale/s.step_tokens)
            ids=torch.tensor([ids],device=self.device)
            pos_ids=torch.tensor([position_ids],device=self.device)
            cu=torch.tensor(cu,dtype=torch.int32,device=self.device)
            positions=torch.tensor(positions,device=self.device)
            targets=torch.tensor(targets,device=self.device)
            owners=torch.tensor(owners,device=self.device)
            weights=torch.tensor(weights,dtype=torch.float32,device=self.device)
            sums=torch.zeros(len(wanted),device=self.device)
            maximum=max(len(row['input_ids']) for _,_,row in selected)
            for module in self.attentions: module.soup_packed_context=(cu,maximum)
            self.base.config._attn_implementation='soup_varlen'
            with autocast_for(self.device):
                for module in self.modules.values(): module.prepare(wanted)
                hidden=self.base.model(input_ids=ids,position_ids=pos_ids,use_cache=False).last_hidden_state
                h=hidden.reshape(-1,hidden.shape[-1]).index_select(0,positions)
                leaf=h.detach().requires_grad_(True)
                for start in range(0,len(targets),self.head_chunk):
                    end=start+self.head_chunk
                    logits=self.base.lm_head(leaf[start:end])
                    losses=F.cross_entropy(logits.float(),targets[start:end],reduction='none')
                    with torch.no_grad(): sums.index_add_(0,owners[start:end],losses.detach())
                    (losses*weights[start:end]).sum().backward()
                    del logits,losses
                h.backward(leaf.grad)
            for i,name in enumerate(wanted): self.sessions[name].loss_sum.add_(sums[i])
            self.metrics['lora_group_tokens']+=len(wanted)*max(group_sizes)
        finally:
            self.base.config._attn_implementation=previous
            for module in self.attentions: module.soup_packed_context=None
            for module in self.modules.values():
                module.native_plan=None; module.native_enabled=False; module.route=None
            self._packing=None; self._native_names=None; self._gradient_wanted=set()
            self.gather_cache.clear()

    def advance(self,names):
        before=self.metrics['micro_batches']
        result=super().advance(names)
        if self.metrics['micro_batches']>before:
            selected=self._last_selection
            raw=len(selected)*max(len(row['input_ids']) for _,_,row in selected)
            alignment=self.pad_multiple
            aligned=len(selected)*((max(len(row['input_ids']) for _,_,row in selected)+alignment-1)//alignment)*alignment
            self.metrics['padded_tokens']+=sum(len(row['input_ids']) for _,_,row in selected)-aligned
        self._last_selection=[]
        return result
