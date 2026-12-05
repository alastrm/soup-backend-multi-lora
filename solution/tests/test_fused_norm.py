import unittest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from solution.cuda_kernels import get_kernels
from solution.fused_norm import FrozenNorm


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class FusedNormTest(unittest.TestCase):
    def test_fp32_statistics_fp16_forward_and_input_gradient(self):
        kernels=get_kernels('cuda:0')
        for width in (32,128,1024):
            torch.manual_seed(10+width)
            norm=Qwen3RMSNorm(width).cuda().half().requires_grad_(False)
            norm.weight.copy_(torch.randn_like(norm.weight)*.2+1.)
            a=torch.randn((3,17,width),device='cuda',dtype=torch.float16,requires_grad=True)
            b=a.detach().clone().requires_grad_(True)
            output=FrozenNorm.apply(a,norm.weight,norm.variance_epsilon,kernels)
            expected=norm(b)
            g=torch.randn_like(output)
            (output*g).sum().backward(); (expected*g).sum().backward()
            torch.testing.assert_close(output,expected,atol=.002,rtol=.002)
            torch.testing.assert_close(a.grad,b.grad,atol=.004,rtol=.004)


if __name__=='__main__': unittest.main()
