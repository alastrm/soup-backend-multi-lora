import struct
import unittest
import torch
from solution.cuda_kernels import get_kernels


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class NativeKernelsTest(unittest.TestCase):
    def test_odd_ranks_missing_targets_and_deterministic_gradient_reduction(self):
        kernels=get_kernels('cuda:0')
        input,output,rank=33,17,13
        generator=torch.Generator().manual_seed(442)
        weights=[torch.randn(r*(input+output),generator=generator,device='cpu').cuda() for r in (7,13)]
        grads=[torch.zeros_like(w) for w in weights]
        bits=lambda v:struct.unpack('<i',struct.pack('<f',v))[0]
        metadata=[[0,7,0,7*input,bits(1.5)],[1,13,0,13*input,bits(2.25)],
                  [0,7,0,7*input,bits(1.5)],[-1,0,0,0,0]]
        meta=torch.tensor(metadata,dtype=torch.int32,device='cuda')
        ptrs=torch.tensor([w.data_ptr() for w in weights],dtype=torch.uint64,device='cuda')
        grad_ptrs=torch.tensor([g.data_ptr() for g in grads],dtype=torch.uint64,device='cuda')
        aa=torch.empty((4,rank,input),dtype=torch.float16,device='cuda')
        bb=torch.empty((4,output,rank),dtype=torch.float16,device='cuda')
        kernels.launch('pack_lora',[ptrs,meta,aa,bb],4,rank,input,output)
        for i,(user,r,_,offset,_) in enumerate(metadata):
            if user<0:
                self.assertFalse(bool(aa[i].any())); self.assertFalse(bool(bb[i].any())); continue
            scale=1.5 if user==0 else 2.25
            torch.testing.assert_close(aa[i,:r],weights[user][:offset].view(r,input).half(),rtol=0,atol=0)
            torch.testing.assert_close(bb[i,:,:r],(weights[user][offset:].view(output,r)*scale).half(),rtol=0,atol=0)
            self.assertFalse(bool(aa[i,r:].any())); self.assertFalse(bool(bb[i,:,r:].any()))
        ga=torch.randn(aa.shape,generator=generator).half().cuda()
        gb=torch.randn(bb.shape,generator=generator).half().cuda()
        expected=[torch.zeros_like(g) for g in grads]
        for row,(user,r,_,offset,_) in enumerate(metadata):
            if user<0: continue
            expected[user][:offset].add_(ga[row,:r].float().reshape(-1))
            expected[user][offset:].add_((gb[row,:,:r].float()*(1.5 if user==0 else 2.25)).reshape(-1))
        kernels.launch('reduce_lora',[grad_ptrs,meta,ga,gb],4,rank,input,output)
        for observed,reference in zip(grads,expected):
            torch.testing.assert_close(observed,reference,rtol=0,atol=0)


if __name__=='__main__': unittest.main()
