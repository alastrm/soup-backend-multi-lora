"""FP32-statistics RMSNorm kernels preserving Qwen's FP16 rounding boundaries."""
SOURCE=r'''
__device__ float warp_sum(float value) {
    for(int offset=16;offset;offset>>=1) {
        float other;
        asm("shfl.sync.bfly.b32 %0, %1, %2, 31, -1;" : "=f"(other) : "f"(value), "r"(offset));
        value+=other;
    }
    return value;
}
__device__ float block_sum(float value, float* scratch) {
    value=warp_sum(value);
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    if(lane==0) scratch[warp]=value;
    __syncthreads();
    if(warp==0) {
        value=lane<(blockDim.x>>5)?scratch[lane]:0.f;
        value=warp_sum(value);
        if(lane==0) scratch[0]=value;
    }
    __syncthreads();
    return scratch[0];
}
extern "C" __global__ void rms_forward(const unsigned short* x,const unsigned short* weight,
    unsigned short* output,float* inverse,int rows,int width,float epsilon) {
    __shared__ float scratch[8];
    int row=blockIdx.x;
    float sum=0.f;
    for(int col=threadIdx.x;col<width;col+=blockDim.x) {
        float value=float_of(x[row*width+col]); sum+=value*value;
    }
    sum=block_sum(sum,scratch)/width+epsilon;
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum));
    if(threadIdx.x==0) inverse[row]=inv;
    for(int col=threadIdx.x;col<width;col+=blockDim.x) {
        float normalized=float_of(half_of(float_of(x[row*width+col])*inv));
        output[row*width+col]=half_of(normalized*float_of(weight[col]));
    }
}
extern "C" __global__ void rms_backward(const unsigned short* x,const unsigned short* weight,
    const unsigned short* gradient,const float* inverse,unsigned short* output,int rows,int width) {
    __shared__ float scratch[8];
    int row=blockIdx.x;
    float sum=0.f;
    for(int col=threadIdx.x;col<width;col+=blockDim.x) {
        float g=float_of(half_of(float_of(gradient[row*width+col])*float_of(weight[col])));
        sum+=g*float_of(x[row*width+col]);
    }
    sum=block_sum(sum,scratch)/width;
    float inv=inverse[row];
    for(int col=threadIdx.x;col<width;col+=blockDim.x) {
        float g=float_of(half_of(float_of(gradient[row*width+col])*float_of(weight[col])));
        float value=float_of(x[row*width+col]);
        output[row*width+col]=half_of(inv*(g-value*inv*inv*sum));
    }
}
'''
