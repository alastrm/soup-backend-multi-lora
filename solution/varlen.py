"""CUTLASS variable-length causal attention; every example is a separate sequence."""
import torch
from transformers.integrations.sdpa_attention import repeat_kv


class VarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,cu,max_length,scale):
        result=torch.ops.aten._efficient_attention_forward(q,k,v,None,cu,cu,max_length,max_length,0.,1,True,scale=scale)
        output,lse,seed,offset,mq,mk=result
        ctx.save_for_backward(q,k,v,cu,output,lse,seed,offset)
        ctx.maximum=(mq,mk); ctx.scale=scale
        return output

    @staticmethod
    def backward(ctx,gradient):
        q,k,v,cu,out,lse,seed,offset=ctx.saved_tensors
        dq,dk,dv,_=torch.ops.aten._efficient_attention_backward(gradient.contiguous(),q,k,v,None,out,
            cu,cu,*ctx.maximum,lse,0.,seed,offset,1,False,scale=ctx.scale)
        return dq,dk,dv,None,None,None


def packed_attention(module,query,key,value,attention_mask,dropout=0.,scaling=None,**kwargs):
    context=getattr(module,'soup_packed_context',None)
    if context is None or dropout: raise RuntimeError('packed attention called outside an isolated training batch')
    cu,maximum=context
    key=repeat_kv(key,module.num_key_value_groups)
    value=repeat_kv(value,module.num_key_value_groups)
    output=VarlenAttention.apply(query.transpose(1,2),key.transpose(1,2),value.transpose(1,2),cu,maximum,scaling)
    return output,None


def preflight(device):
    """Probe the actual forward/backward kernel before selecting this backend."""
    x=[torch.randn((1,10,16,128),device=device,dtype=torch.float16,requires_grad=True) for _ in range(3)]
    cu=torch.tensor([0,3,10],device=device,dtype=torch.int32)
    VarlenAttention.apply(*x,cu,7,128**-.5).sum().backward()
    if not all(torch.isfinite(v.grad).all() for v in x): raise RuntimeError('varlen preflight returned invalid gradients')
