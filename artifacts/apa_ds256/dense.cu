// Dense timing comparator only. FP32 GEMM with NVIDIA cuBLAS strided
// batch (2017), max-shift softmax (Milakov & Gimelshein, 2018).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
#include <cmath>

namespace {
void check(bool ok) { if(!ok) throw std::runtime_error("dense CUDA failure"); }

__global__ void softmax(float* scores,int n) {
    __shared__ float temp[256];
    int lane=threadIdx.x;
    auto p=scores+blockIdx.x*n;
    float m=-INFINITY;
    for(int i=lane;i<n;i+=256) m=fmaxf(m,p[i]);
    temp[lane]=m;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(lane<stride) temp[lane]=fmaxf(temp[lane],temp[lane+stride]);
        __syncthreads();
    }
    m=temp[0];
    __syncthreads();
    float sum=0;
    for(int i=lane;i<n;i+=256) { p[i]=expf(p[i]-m); sum+=p[i]; }
    temp[lane]=sum;
    __syncthreads();
    for(int stride=128;stride;stride/=2) {
        if(lane<stride) temp[lane]+=temp[lane+stride];
        __syncthreads();
    }
    for(int i=lane;i<n;i+=256) p[i]/=temp[0];
}
}
struct Dense {
    int n;
    float *q,*k,*v,*scores,*out;
    cublasHandle_t handle;
};
Dense* create_dense(int n,const float* q,const float* k,const float* v) {
    auto a=new Dense{};
    a->n=n;
    auto buffer=[](size_t count,const float* data) {
        float* p=nullptr;
        check(cudaMalloc(&p,count*4)==cudaSuccess);
        if(data) check(cudaMemcpy(p,data,count*4,cudaMemcpyHostToDevice)==cudaSuccess);
        return p;
    };
    a->q=buffer(16*256,q); a->k=buffer(2*n*256,k); a->v=buffer(2*n*256,v);
    a->scores=buffer(n*16,nullptr); a->out=buffer(16*256,nullptr);
    check(cublasCreate(&a->handle)==CUBLAS_STATUS_SUCCESS);
    check(cublasSetMathMode(a->handle,CUBLAS_PEDANTIC_MATH)==CUBLAS_STATUS_SUCCESS);
    return a;
}
void run_dense(Dense* a) {
    int n=a->n;
    float scale=1.f/16.f,zero=0,one=1;
    check(cublasSgemmStridedBatched(a->handle,CUBLAS_OP_T,CUBLAS_OP_N,n,8,256,
        &scale,a->k,256,n*256,a->q,256,8*256,&zero,a->scores,n,8*n,2)==CUBLAS_STATUS_SUCCESS);
    softmax<<<16,256>>>(a->scores,n);
    check(cudaGetLastError()==cudaSuccess);
    check(cublasSgemmStridedBatched(a->handle,CUBLAS_OP_N,CUBLAS_OP_N,256,8,n,
        &one,a->v,256,n*256,a->scores,n,8*n,&zero,a->out,256,8*256,2)==CUBLAS_STATUS_SUCCESS);
}
std::vector<float> read_dense(Dense* a) {
    std::vector<float> y(16*256);
    check(cudaMemcpy(y.data(),a->out,y.size()*4,cudaMemcpyDeviceToHost)==cudaSuccess);
    return y;
}
void destroy_dense(Dense* a) {
    cublasDestroy(a->handle);
    for(auto p:{a->q,a->k,a->v,a->scores,a->out}) cudaFree(p);
    delete a;
}
