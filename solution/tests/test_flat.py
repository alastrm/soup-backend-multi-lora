import tempfile
import unittest
import torch
import os
import functools
from unittest.mock import patch
from solution.shared import SharedEngine
from solution.flat import FlatEngine
from solution.native import NativeEngine
from solution.tests.test_training import tiny_base,work_payload


class FlatTest(unittest.TestCase):
    def test_flat_optimizer_matches_independent_parameter_adamw(self):
        self.compare('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_flat_matches_independent_parameters(self):
        self.compare('cuda:0')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_reused_internal_name_cannot_reuse_expired_routing_layout(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{'SOUP_FUSED_NORM':'0','SOUP_TURING_SDPA':'0'}):
            engines=[NativeEngine(tiny_base().cuda().half(),'cuda:0',0,directory) for _ in range(2)]
            results=[]
            for engine,ranks in zip(engines,((7,13),(13,))):
                for rank in ranks:
                    engine.add('reused',work_payload(seed=31,r=rank),resident=False)
                    while engine.sessions:
                        _,snapshots=engine.advance(['reused'])
                        if snapshots: state=snapshots[0][1][1]
                    self.assertFalse(engine.plan_cache)
                results.append(state)
            for key in results[0]:
                torch.testing.assert_close(results[0][key],results[1][key],rtol=0,atol=0)

    def compare(self,device):
        torch.set_num_threads(2)
        final=[]
        with tempfile.TemporaryDirectory() as directory:
            for cls in (SharedEngine,FlatEngine,NativeEngine,functools.partial(NativeEngine,checkpointing=True)):
                # Isolate optimizer/routing from separately verified RMSNorm and
                # attention kernels, which have their own FP16 rounding paths.
                with patch.dict(os.environ,{'SOUP_FUSED_NORM':'0','SOUP_TURING_SDPA':'0'}):
                    engine=cls(tiny_base().to(device=device,dtype=torch.float16 if device.startswith('cuda') else torch.float32),device,0,directory,token_budget=16)
                for i,r in enumerate((7,13,31)):
                    engine.add('job'+str(i),work_payload(seed=70+i,r=r),resident=False)
                exports={}
                quantum=0
                while engine.sessions:
                    if quantum%2==0: engine.residency(set(),set())
                    _,snapshots=engine.advance(list(engine.sessions)); quantum+=1
                    for name,snapshot in snapshots: exports[name]=snapshot[1]
                final.append(exports)
        for result in final[1:]:
            for name in final[0]:
                for key in final[0][name]:
                    torch.testing.assert_close(final[0][name][key],result[name][key],atol=2e-6 if device.startswith('cuda') else 2e-7,rtol=2e-4 if device.startswith('cuda') else 2e-5)


if __name__=='__main__': unittest.main()
