import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm


class FrozenNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,epsilon,kernels):
        x=x.contiguous()
        width=x.shape[-1]; rows=x.numel()//width
        output=torch.empty_like(x)
        inverse=torch.empty(rows,device=x.device,dtype=torch.float32)
        kernels.rms('rms_forward',[x,weight,output,inverse],rows,width,epsilon)
        ctx.save_for_backward(x,weight,inverse); ctx.kernels=kernels
        return output

    @staticmethod
    def backward(ctx,gradient):
        x,weight,inverse=ctx.saved_tensors
        output=torch.empty_like(x)
        ctx.kernels.rms('rms_backward',[x,weight,gradient.contiguous(),inverse,output],
            x.numel()//x.shape[-1],x.shape[-1])
        return output,None,None,None


class FusedQwenNorm(Qwen3RMSNorm):
    def forward(self,x):
        if x.is_cuda and x.dtype==torch.float16 and self.weight.dtype==torch.float16 and not self.weight.requires_grad:
            return FrozenNorm.apply(x,self.weight,self.variance_epsilon,self.soup_kernels)
        return Qwen3RMSNorm.forward(self,x)


def install_norms(base,kernels):
    for module in base.modules():
        if isinstance(module,Qwen3RMSNorm):
            module.__class__=FusedQwenNorm
            module.soup_kernels=kernels
