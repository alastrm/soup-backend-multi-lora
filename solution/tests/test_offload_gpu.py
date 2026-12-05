"""Verify CUDA fused AdamW moments AND partial gradients survive CPU preemption."""
import tempfile
import torch
from unittest.mock import patch
from solution.shared import SharedEngine
from solution.tests.test_training import tiny_base, work_payload


def main():
    from solution.tests.engine_choice import engine_class
    SharedEngine=engine_class()
    torch.set_num_threads(2)
    snapshots=[]
    with tempfile.TemporaryDirectory() as directory:
        for mode in ('eager','offload','lazy-reference'):
            e=SharedEngine(tiny_base().to(device='cuda:0',dtype=torch.float16),'cuda:0',0,directory,token_budget=6)
            e.add('target',work_payload())
            if mode=='lazy-reference':
                original_residency=e.residency
                e.residency=lambda wanted,initializing=None:original_residency(wanted,set())
            s=e.sessions['target']
            while s.done_steps<2: e.advance(['target'])
            e.advance(['target'])
            assert s.pending and s.optimizer.state
            if mode=='offload':
                grads=[p.grad.clone() for p in s.params]
                moments=[{k:v.clone() for k,v in s.optimizer.state[p].items()} for p in s.params]
                e.residency(set())
                assert all(p.device.type=='cpu' for p in s.params)
                original_to=torch.Tensor.to
                failed_gradient=s.params[min(1,len(s.params)-1)].grad
                def fail_mid_migration(tensor,*args,**kwargs):
                    if tensor is failed_gradient:
                        raise torch.OutOfMemoryError('injected partial CUDA migration')
                    return original_to(tensor,*args,**kwargs)
                with patch.object(torch.Tensor,'to',fail_mid_migration):
                    try: e.residency({'target'})
                    except torch.OutOfMemoryError: pass
                    else: raise AssertionError('fault did not execute')
                assert s.resident is None
                e.residency({'target'})
                assert all(p.device.type=='cuda' for p in s.params)
                for p,g,m in zip(s.params,grads,moments):
                    torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
                    for key,value in m.items():
                        torch.testing.assert_close(s.optimizer.state[p][key],value,rtol=0,atol=0)
            while e.sessions:
                _,export=e.advance(['target'])
                if export: snapshots.append(export[0][1][1])
        delta=max((snapshots[0][k]-state[k]).abs().max().item() for state in snapshots[1:] for k in snapshots[0])
        assert delta==0,delta
        print('PASS: partial migration OOM, CUDA -> CPU -> CUDA and lazy/eager fused AdamW final adapters match exactly')


if __name__=='__main__': main()
