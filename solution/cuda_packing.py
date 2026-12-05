SOURCE=r'''
extern "C" __global__ void group_gather(const unsigned short* source,const int* groups,
    unsigned short* output,int count,int length,int width,float scale) {
    int n=count*length*width;
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=blockDim.x*gridDim.x) {
        int group=idx/(length*width), token=(idx/width)%length, col=idx%width;
        float value=0.f;
        if(token<groups[group*2+1]) value=float_of(source[(groups[group*2]+token)*width+col]);
        output[idx]=half_of(value*scale);
    }
}
extern "C" __global__ void group_scatter(const unsigned short* source,const unsigned short* base,
    const int* groups,unsigned short* output,int count,int length,int width,float scale,int add_base) {
    int n=count*length*width;
    for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=blockDim.x*gridDim.x) {
        int group=idx/(length*width), token=(idx/width)%length, col=idx%width;
        if(token>=groups[group*2+1]) continue;
        int destination=(groups[group*2]+token)*width+col;
        float value=float_of(source[idx])*scale;
        if(add_base) value+=float_of(base[destination]);
        output[destination]=half_of(value);
    }
}
'''
