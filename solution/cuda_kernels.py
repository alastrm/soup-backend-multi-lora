"""Small header-free NVRTC kernels. PTX compute_75, no nvcc/Triton dependency.

GEMMs remain PyTorch/cuBLAS Tensor Core operations. These kernels only pack
independent adapter weights and reduce their gradients into FP32 user buffers.
"""
import ctypes as C
import ctypes.util
import os
from pathlib import Path
import torch
from solution.cuda_math import SOURCE as MATH_SOURCE
from solution.cuda_packing import SOURCE as PACKING_SOURCE


SOURCE=r'''
__device__ unsigned short half_of(float x) {
    unsigned short y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ float float_of(unsigned short x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
}
__device__ float scale_of(int bits) {
    union { int i; float f; } value;
    value.i=bits;
    return value.f;
}
extern "C" __global__ void pack_lora(const unsigned long long* weights,
    const int* meta, unsigned short* aa, unsigned short* bb,
    int rows,int rank,int input,int output,int only_a) {
    int stride=rank*(input+output);
    int n=rows*stride;
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=blockDim.x*gridDim.x) {
        int row=idx/stride, j=idx%stride;
        const int* m=meta+row*5;
        int user=m[0], r=m[1];
        bool is_a=j<rank*input;
        if(only_a && !is_a) continue;
        int local=is_a?j:j-rank*input;
        int rr=is_a?local/input:local%rank;
        float value=0.f;
        if(user>=0 && rr<r) {
            const float* src=(const float*)weights[user];
            int offset=is_a?m[2]+local:m[3]+(local/rank)*r+rr;
            value=src[offset];
            if(!is_a) value*=scale_of(m[4]);
        }
        if(is_a) aa[row*rank*input+local]=half_of(value);
        else bb[row*output*rank+local]=half_of(value);
    }
}
extern "C" __global__ void reduce_lora(const unsigned long long* gradients,
    const int* meta,const unsigned short* ga,const unsigned short* gb,
    int rows,int rank,int input,int output,int only_b) {
    int stride=rank*(input+output);
    int n=rows*stride;
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=blockDim.x*gridDim.x) {
        int row=idx/stride, j=idx%stride;
        const int* m=meta+row*5;
        int user=m[0], r=m[1];
        if(user<0) continue;
        bool first=true;
        for(int previous=0;previous<row;previous++) {
            if(meta[previous*5]==user) { first=false; break; }
        }
        if(!first) continue;
        bool is_a=j<rank*input;
        if(only_b && is_a) continue;
        int local=is_a?j:j-rank*input;
        int rr=is_a?local/input:local%rank;
        if(rr>=r) continue;
        float sum=0.f;
        for(int neighbour=row;neighbour<rows;neighbour++) {
            if(meta[neighbour*5]!=user) continue;
            if(is_a) sum+=float_of(ga[neighbour*rank*input+local]);
            else sum+=float_of(gb[neighbour*output*rank+local])*scale_of(m[4]);
        }
        float* destination=(float*)gradients[user];
        int offset=is_a?m[2]+local:m[3]+(local/rank)*r+rr;
        // Exactly one thread writes each user's parameter. No atomic races.
        destination[offset]+=sum;
    }
}
'''


def nvrtc_library():
    root=Path(torch.__file__).resolve().parent
    if os.name=='nt':
        candidates=sorted((root/'lib').glob('nvrtc64*.dll'))
    else:
        candidates=sorted((root.parent/'nvidia/cuda_nvrtc/lib').glob('libnvrtc.so*'))
        candidates+=list((root/'lib').glob('libnvrtc.so*'))
        candidates+=list(Path('/usr/local/cuda/lib64').glob('libnvrtc.so*'))
    found=C.util.find_library('nvrtc')
    names=[str(p) for p in candidates]+([found] if found else [])
    errors=[]
    for name in names:
        try: return C.CDLL(name)
        except OSError as exc: errors.append(str(exc))
    raise RuntimeError('NVRTC unavailable: '+str(errors))


class Kernels:
    def __init__(self,device):
        self.device=torch.device(device)
        self.nvrtc=nvrtc_library()
        self.driver=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
        n=self.nvrtc
        n.nvrtcCreateProgram.argtypes=[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
        n.nvrtcCompileProgram.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]
        n.nvrtcGetProgramLogSize.argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        n.nvrtcGetProgramLog.argtypes=[C.c_void_p,C.c_void_p]
        n.nvrtcGetPTXSize.argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        n.nvrtcGetPTX.argtypes=[C.c_void_p,C.c_void_p]
        n.nvrtcDestroyProgram.argtypes=[C.POINTER(C.c_void_p)]
        self.driver.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p,*([C.c_uint]*7),C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        program=C.c_void_p()
        self.check(n.nvrtcCreateProgram(C.byref(program),(SOURCE+MATH_SOURCE+PACKING_SOURCE).encode(),b'lora.cu',0,None,None),'create')
        try:
            opts=(C.c_char_p*3)(b'--gpu-architecture=compute_75',b'--std=c++14',b'--fmad=false')
            result=n.nvrtcCompileProgram(program,len(opts),opts)
            size=C.c_size_t(); n.nvrtcGetProgramLogSize(program,C.byref(size))
            log=C.create_string_buffer(size.value); n.nvrtcGetProgramLog(program,log)
            if result: raise RuntimeError('NVRTC: '+log.value.decode(errors='replace'))
            self.check(n.nvrtcGetPTXSize(program,C.byref(size)),'ptx_size')
            ptx=C.create_string_buffer(size.value)
            self.check(n.nvrtcGetPTX(program,ptx),'ptx')
        finally: n.nvrtcDestroyProgram(C.byref(program))
        self.module=C.c_void_p()
        with torch.cuda.device(self.device):
            # cuda.set_device alone may not create a primary context yet.
            context_marker=torch.empty(1,device=self.device)
            self.check(self.driver.cuModuleLoadData(C.byref(self.module),ptx),'load_ptx')
            del context_marker
        self.functions={}
        for name in ('pack_lora','reduce_lora','rms_forward','rms_backward','group_gather','group_scatter'):
            function=C.c_void_p()
            self.check(self.driver.cuModuleGetFunction(C.byref(function),self.module,name.encode()),name)
            self.functions[name]=function

    @staticmethod
    def check(code,operation):
        if code: raise RuntimeError(f'CUDA/NVRTC {operation} failed, code={code}')

    def launch(self,name,tensors,rows,rank,input,output,initial_zero=False):
        arguments=[C.c_void_p(t.data_ptr()) for t in tensors]
        arguments+=[C.c_int(v) for v in (rows,rank,input,output,int(initial_zero))]
        parameters=(C.c_void_p*len(arguments))(*[C.addressof(a) for a in arguments])
        count=rows*rank*(input+output)
        blocks=min(65535,(count+255)//256)
        stream=torch.cuda.current_stream(self.device).cuda_stream
        self.check(self.driver.cuLaunchKernel(self.functions[name],blocks,1,1,256,1,1,0,
            C.c_void_p(stream),parameters,None),name)

    def rms(self,name,tensors,rows,width,epsilon=None):
        arguments=[C.c_void_p(t.data_ptr()) for t in tensors]+[C.c_int(rows),C.c_int(width)]
        if epsilon is not None: arguments.append(C.c_float(epsilon))
        parameters=(C.c_void_p*len(arguments))(*[C.addressof(a) for a in arguments])
        threads=256 if width>=256 else 128 if width>=128 else 32
        stream=torch.cuda.current_stream(self.device).cuda_stream
        self.check(self.driver.cuLaunchKernel(self.functions[name],rows,1,1,threads,1,1,0,
            C.c_void_p(stream),parameters,None),name)

    def group(self,name,tensors,count,length,width,scale=1.,add_base=None):
        arguments=[C.c_void_p(t.data_ptr()) for t in tensors]
        arguments+=[C.c_int(v) for v in (count,length,width)]+[C.c_float(scale)]
        if add_base is not None: arguments.append(C.c_int(add_base))
        parameters=(C.c_void_p*len(arguments))(*[C.addressof(a) for a in arguments])
        blocks=min(65535,(count*length*width+255)//256)
        self.check(self.driver.cuLaunchKernel(self.functions[name],blocks,1,1,256,1,1,0,
            C.c_void_p(torch.cuda.current_stream(self.device).cuda_stream),parameters,None),name)


_CACHE={}
def get_kernels(device):
    index=torch.device(device).index
    if index not in _CACHE: _CACHE[index]=Kernels(device)
    return _CACHE[index]
