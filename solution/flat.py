"""Contiguous per-user FP32 parameters, gradients and AdamW state.

LoRA leaves remain independent views. The optimizer sees exactly one vector per
user, so its step, norm and residency transfers do not launch hundreds of kernels.
"""
import torch
from solution.shared import SharedEngine, SharedSession
from solution.training import lora_config


class FlatSession(SharedSession):
    def begin(self,device):
        if not getattr(self,'manual_grad',False) or getattr(self,'reference_grad_views',False):
            for leaf in self.leaves: leaf.grad=None
            self.reference_grad_views=False
        self.bound_grad=None
        super().begin(device)


class FlatEngine(SharedEngine):
    def add(self,name,payload,resident=True):
        session=super().add(name,payload,resident=False)
        leaves=session.params
        flat=torch.nn.Parameter(torch.cat([p.detach().reshape(-1) for p in leaves]))
        session.leaves=leaves
        session.layout=[]
        offset=0
        for p in leaves:
            session.layout.append((offset,p.numel(),p.shape))
            offset+=p.numel()
        session.params=[flat]
        session.optimizer=torch.optim.AdamW([flat],lr=session.spec['train']['lr'],betas=(.9,.999),
            eps=1e-8,weight_decay=.01,fused=self.device.type=='cuda',
            foreach=None if self.device.type=='cuda' else True)
        session.__class__=FlatSession
        session.bound_data=None
        session.bound_grad=None
        self._bind(session)
        if resident: self.residency({n for n,s in self.sessions.items() if s.resident}|{name},set())
        return session

    @staticmethod
    def _bind(session):
        flat=session.params[0]
        data=(flat.device,flat.data_ptr())
        grad=None if flat.grad is None else (flat.grad.device,flat.grad.data_ptr())
        bind_grads=not getattr(session,'manual_grad',False)
        if data!=session.bound_data or bind_grads and grad!=session.bound_grad:
            for leaf,(offset,size,shape) in zip(session.leaves,session.layout):
                leaf.grad=None
                if data!=session.bound_data: leaf.data=flat.data[offset:offset+size].view(shape)
                if bind_grads and flat.grad is not None: leaf.grad=flat.grad[offset:offset+size].view(shape)
            session.bound_data=data
            session.bound_grad=grad

    def residency(self,wanted,initializing=None):
        try:
            super().residency(wanted,initializing)
        finally:
            # A partially moved flat vector still has a consistent set of leaves.
            for session in self.sessions.values(): self._bind(session)
        for name in getattr(self,'_gradient_wanted',()):
            session=self.sessions[name]
            flat=session.params[0]
            if flat.grad is None: flat.grad=torch.zeros_like(flat)
            self._bind(session)

    def backward(self,selected):
        self._gradient_wanted={s.name for s,_,_ in selected}
        try: return super().backward(selected)
        finally: self._gradient_wanted=set()

    def snapshot(self,session):
        data=session.params[0].detach().to('cpu',copy=True)
        state={}
        layouts={id(p):entry for p,entry in zip(session.leaves,session.layout)}
        for path,module in self.modules.items():
            if session.name not in module.adapters: continue
            pair=module.adapters[session.name]
            for key in ('A','B'):
                offset,size,shape=layouts[id(getattr(pair,key))]
                state['base_model.model.'+path+'.lora_'+key+'.weight']=data[offset:offset+size].view(shape)
        config=lora_config(session.spec['lora']).to_dict()
        config.update(base_model_name_or_path='Qwen/Qwen3-0.6B',inference_mode=True)
        return config,state,str(self.artifact_dir/session.name)
