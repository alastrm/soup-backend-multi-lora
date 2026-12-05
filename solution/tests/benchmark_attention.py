"""Compare T4-available attention paths on the local device, not T4 timings."""
import json
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from transformers.integrations.sdpa_attention import repeat_kv


def main():
    torch.manual_seed(923)
    records=[]
    for length in (128,512,1024):
        inputs=[torch.randn(2,h,length,128,device='cuda',dtype=torch.float16,requires_grad=True) for h in (16,8,8)]
        q,k,v=inputs
        try:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
        except RuntimeError as exc: unsupported=str(exc)
        else: unsupported=None
        assert unsupported is not None,'Re-evaluate T4 reasoning: this torch supports efficient GQA'
        results={}
        gradient=torch.randn_like(q)
        for variant in ('gqa_math','repeat_efficient'):
            elapsed=[]
            for repeat in range(4):
                for t in inputs: t.grad=None
                torch.cuda.synchronize(); start=time.perf_counter()
                with sdpa_kernel(SDPBackend.MATH if variant=='gqa_math' else SDPBackend.EFFICIENT_ATTENTION):
                    if variant=='gqa_math': out=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
                    else: out=F.scaled_dot_product_attention(q,repeat_kv(k,2),repeat_kv(v,2),is_causal=True)
                    (out*gradient).sum().backward()
                torch.cuda.synchronize()
                elapsed.append(time.perf_counter()-start)
            results[variant]=[out.detach().clone(),*[t.grad.detach().clone() for t in inputs]]
            record=dict(length=length,variant=variant,seconds=elapsed[1:],efficient_gqa_error=unsupported)
            records.append(record); print(record,flush=True)
        for a,b in zip(results['gqa_math'],results['repeat_efficient']):
            torch.testing.assert_close(a,b,atol=.004,rtol=.01)
    Path('quick/competitive-attention-ab.json').write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__': main()
