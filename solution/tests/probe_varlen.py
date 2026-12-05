"""Probe PyTorch's CUTLASS variable-length attention, including exact boundaries."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F


def main():
    torch.set_num_threads(2)
    lengths=[11,37,17]
    offsets=[0]
    for n in lengths: offsets.append(offsets[-1]+n)
    cu=torch.tensor(offsets,dtype=torch.int32,device='cuda')
    torch.manual_seed(882)
    tensors=[torch.randn(1,sum(lengths),4,64,device='cuda',dtype=torch.float16,requires_grad=True) for _ in range(3)]
    q,k,v=tensors
    result=torch.ops.aten._efficient_attention_forward(q,k,v,None,cu,cu,max(lengths),max(lengths),0.,1,True)
    out,lse,seed,offset,mq,mk=result
    grad=torch.randn_like(out)
    dq,dk,dv,_=torch.ops.aten._efficient_attention_backward(grad,q,k,v,None,out,cu,cu,mq,mk,lse,0.,seed,offset,1,False)
    expected=[]
    for start,end in zip(offsets[:-1],offsets[1:]):
        expected.append(F.scaled_dot_product_attention(q[:,start:end].transpose(1,2),k[:,start:end].transpose(1,2),
            v[:,start:end].transpose(1,2),is_causal=True).transpose(1,2))
    reference=torch.cat(expected,dim=1)
    (reference*grad).sum().backward()
    for observed,correct in zip((dq,dk,dv),(q.grad,k.grad,v.grad)):
        torch.testing.assert_close(observed,correct,atol=.002,rtol=.01)
    torch.testing.assert_close(out,reference,atol=.002,rtol=.01)
    report=dict(pass_=True,max_output_delta=(out-reference).abs().max().item(),
        max_gradient_delta=max((a-b).abs().max().item() for a,b in zip((dq,dk,dv),(q.grad,k.grad,v.grad))))
    Path('quick/varlen-probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__=='__main__': main()
