"""Shared LoRA with explicit batched derivatives and fused FP32 reductions."""
from collections import OrderedDict
import struct
import weakref
import os
import torch
import torch.nn.functional as F
from solution.flat import FlatEngine
from solution.shared import RoutedLinear
from solution.cuda_kernels import get_kernels


class RoutedDelta(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,plan,*parameters):
        rows,length,input=x.shape
        rank,output=plan['rank'],plan['output']
        if plan['single']:
            a,b=plan['shadow']
            u=F.linear(x,a)
            result=torch.zeros((*x.shape[:-1],output),device=x.device,dtype=x.dtype) if plan['zero_b'] else F.linear(u,b)
        else:
            a=torch.empty((rows,rank,input),device=x.device,dtype=x.dtype)
            b=torch.empty(0 if plan['zero_b'] else (rows,output,rank),device=x.device,dtype=x.dtype)
            plan['kernels'].launch('pack_lora',[plan['weights'],plan['meta'],a,b],rows,rank,input,output,plan['zero_b'])
            u=torch.bmm(x,a.transpose(1,2))
            result=torch.zeros((*x.shape[:-1],output),device=x.device,dtype=x.dtype) if plan['zero_b'] else torch.bmm(u,b.transpose(1,2))
        ctx.save_for_backward(x,a,b,u)
        ctx.plan=plan
        ctx.parameter_count=len(parameters)
        return result

    @staticmethod
    def backward(ctx,gradient):
        x,a,b,u=ctx.saved_tensors
        p=ctx.plan
        rows,length,input=x.shape
        output,rank=p['output'],p['rank']
        gradient=gradient.contiguous()
        # Exactly the same FP16 GEMMs as autocast autograd, with FP32 per-user
        # accumulation. No padded FP32 gradient graph or per-leaf AccumulateGrad.
        if p['single']:
            go=gradient.reshape(-1,output)
            gb=go.t().matmul(u.reshape(-1,rank))
            if p['zero_b']:
                ga=torch.empty(0,device=x.device,dtype=x.dtype); gx=None
            else:
                gu=F.linear(gradient,b.t())
                ga=gu.reshape(-1,rank).t().matmul(x.reshape(-1,input))
                gx=F.linear(gu,a.t()) if ctx.needs_input_grad[0] else None
            meta=p['meta'][:1]
            reduce_rows=1
        else:
            gb=torch.bmm(gradient.transpose(1,2),u)
            if p['zero_b']:
                ga=torch.empty(0,device=x.device,dtype=x.dtype); gx=None
            else:
                gu=torch.bmm(gradient,b)
                ga=torch.bmm(gu.transpose(1,2),x)
                gx=torch.bmm(gu,a) if ctx.needs_input_grad[0] else None
            meta=p['meta']
            reduce_rows=rows
        ga=ga.contiguous(); gb=gb.contiguous()
        p['kernels'].launch('reduce_lora',[p['gradients'],meta,ga,gb],reduce_rows,rank,input,output,p['zero_b'])
        return (gx,None)+tuple(None for _ in range(ctx.parameter_count))


class NativeLinear(RoutedLinear):
    def prepare(self,names):
        if self.native_plan is None:
            self.native_enabled=False
            return super().prepare(names)
        self.native_enabled=True

    def forward(self,x):
        if not self.native_enabled: return super().forward(x)
        p=self.native_plan
        base=self.base_layer(x)
        delta=RoutedDelta.apply(x,p,*p['parameters'])
        return torch.add(base,delta,alpha=p['scale'])


class NativeEngine(FlatEngine):
    def __init__(self,*args,fuse_norm=None,zero_b=None,adapter_major=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.kernels=get_kernels(self.device) if self.device.type=='cuda' else None
        self.zero_b_fastpath=os.getenv('SOUP_ZERO_B_FASTPATH','1')=='1' if zero_b is None else zero_b
        self.adapter_major=os.getenv('SOUP_ADAPTER_MAJOR','1')=='1' if adapter_major is None else adapter_major
        repeat=os.getenv('SOUP_TURING_SDPA','auto')
        self.turing_sdpa=self.kernels is not None and (repeat=='1' or repeat=='auto' and (
            torch.cuda.get_device_capability(self.device)[0]<8 or
            not torch.backends.cuda.is_flash_attention_available()))
        self.pad_multiple=8 if self.turing_sdpa else 1
        if self.turing_sdpa:
            from solution.attention import install_turing_sdpa
            install_turing_sdpa(self.base)
        if self.kernels is not None and (os.getenv('SOUP_FUSED_NORM','1')=='1' if fuse_norm is None else fuse_norm):
            from solution.fused_norm import install_norms
            install_norms(self.base,self.kernels)
        self.layouts={}
        self.plan_cache=OrderedDict()
        self._native_names=None
        for module in self.modules.values():
            module.__class__=NativeLinear
            module.native_plan=None
            module.native_enabled=False

    def add(self,name,payload,resident=True):
        session=super().add(name,payload,resident)
        session.manual_grad=self.kernels is not None
        offsets={id(p):offset for p,(offset,_,_) in zip(session.leaves,session.layout)}
        layout={}
        for path,module in self.modules.items():
            if name in module.adapters:
                pair=module.adapters[name]
                layout[path]=(offsets[id(pair.A)],offsets[id(pair.B)],pair.A.shape[0],pair.scale)
        self.layouts[name]=layout
        session.shadow=None
        session.shadow_step=-1
        return session

    def residency(self,wanted,initializing=None):
        super().residency(wanted,initializing)
        for session in self.sessions.values():
            if not session.resident and hasattr(session,'shadow'): session.shadow=None
        if self._native_names is not None and self.kernels is not None:
            self.configure(self._native_names)

    def configure(self,names):
        unique=list(dict.fromkeys(names)); index={name:i for i,name in enumerate(unique)}
        key=tuple(names)
        cached=self.plan_cache.get(key)
        if cached is None:
            metadata=[]; descriptions=[]
            for path,module in self.modules.items():
                entries=[self.layouts[name].get(path) for name in names]
                present=[v for v in entries if v is not None]
                if not present: continue
                rank=max(v[2] for v in present)
                scales={v[3] for v in present}
                scale=next(iter(scales)) if len(scales)==1 else 1.
                common=len(scales)==1
                rows=[]
                for name,entry in zip(names,entries):
                    if entry is None: rows.append([-1,0,0,0,0])
                    else:
                        a,b,r,s=entry
                        bits=struct.unpack('<i',struct.pack('<f',1. if common else s))[0]
                        rows.append([index[name],r,a,b,bits])
                metadata.append(rows)
                descriptions.append((path,rank,scale))
            meta=torch.tensor(metadata,dtype=torch.int32,device=self.device)
            cached=(meta,descriptions)
            self.plan_cache[key]=cached
            if len(self.plan_cache)>8: self.plan_cache.popitem(last=False)
        self.plan_cache.move_to_end(key)
        meta,descriptions=cached
        parameters=tuple(self.sessions[name].params[0] for name in unique)
        zero_b=self.zero_b_fastpath and all(self.sessions[name].done_steps==0 for name in unique)
        weights=torch.tensor([p.data_ptr() for p in parameters],dtype=torch.uint64,device=self.device)
        gradients=torch.tensor([p.grad.data_ptr() for p in parameters],dtype=torch.uint64,device=self.device)
        single=len(unique)==1
        if single:
            session=self.sessions[unique[0]]
            if session.shadow is None or session.shadow_step!=session.done_steps:
                session.shadow=session.params[0].detach().half()
                session.shadow_step=session.done_steps
        for i,(path,rank,scale) in enumerate(descriptions):
            module=self.modules[path]
            plan=dict(kernels=self.kernels,weights=weights,gradients=gradients,meta=meta[i],
                rank=rank,output=module.base_layer.out_features,scale=scale,single=single,parameters=parameters,zero_b=zero_b)
            if single:
                a,b,r,_=self.layouts[unique[0]][path]
                input=module.base_layer.in_features
                output=module.base_layer.out_features
                plan['shadow']=(session.shadow[a:a+r*input].view(r,input),
                                session.shadow[b:b+output*r].view(output,r))
            module.native_plan=plan

    def backward(self,selected):
        self._native_names=[s.name for s,_,_ in selected]
        try: return super().backward(selected)
        finally:
            self._native_names=None
            for module in self.modules.values():
                module.native_plan=None; module.native_enabled=False

    def remove(self,name):
        super().remove(name)
        self.layouts.pop(name,None)

    def bind_gradients(self,names):
        """Independent dense-autograd reference path used only by math tests."""
        for name in names:
            session=self.sessions[name]
            if session.params[0].grad is None: session.params[0].grad=torch.zeros_like(session.params[0])
            session.manual_grad=False
            session.bound_grad=None
            self._bind(session)
            session.manual_grad=self.kernels is not None
            session.reference_grad_views=True

    def warmup(self):
        from solution.contracts import ALL_TARGETS
        row=dict(input_ids=[1]*16,labels=[-100]*8+[1]*8,attention_mask=[1]*16,answer_tokens=8)
        for i,(rank,epochs) in enumerate(((4,2),(8,3))):
            spec=dict(tier='batch',lora=dict(r=rank,alpha=2*rank,targets=sorted(ALL_TARGETS)),
                train=dict(seed=i,lr=.0001,epochs=epochs,batch_size=1))
            self.add('warm'+str(i),dict(spec=spec,rows=[row]))
        # Mixed zero-B, mixed nonzero-B and single nonzero-B CUDA paths all run
        # before readiness, including norm/backward/optimizer kernels.
        while self.sessions: self.advance(list(self.sessions))
        for key in self.metrics: self.metrics[key]=0
        self.shared_jobs.clear()
        if self.device.type=='cuda': torch.cuda.synchronize(self.device)
