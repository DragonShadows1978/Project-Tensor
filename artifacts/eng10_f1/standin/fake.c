#include <cuda_runtime_api.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
int fake_busy;
#define BUSY __atomic_load_n(&fake_busy,__ATOMIC_ACQUIRE)
static void* nap(void*p){usleep((long)p);__atomic_fetch_sub(&fake_busy,1,__ATOMIC_RELEASE);return 0;}
void fake_sleep(long us){pthread_t t;__atomic_fetch_add(&fake_busy,1,__ATOMIC_RELEASE);pthread_create(&t,0,nap,(void*)us);pthread_detach(t);}
#define OK { return cudaSuccess; }
cudaError_t cudaGetDevice(int*d){*d=0;return 0;}
cudaError_t cudaGetDeviceCount(int*d){*d=1;return 0;}
static __thread cudaError_t slot;
cudaError_t cudaSetDevice(int d){return d==0?0:(slot=cudaErrorInvalidDevice);}
static char failname[64];
void shim_fail(const char*n){strncpy(failname,n,63);}
int shim_slot_peek(void){return slot;}
#define FAIL(n) if(!strcmp(failname,n)){failname[0]=0;return slot=cudaErrorInvalidDevice;}
cudaError_t cudaGetLastError(void){cudaError_t e=slot;slot=0;return e;}
cudaError_t cudaPeekAtLastError(void){return slot;}
cudaError_t cudaMalloc(void**p,size_t n){*p=calloc(1,n+64);return 0;}
cudaError_t cudaFree(void*p){free(p);return 0;}
cudaError_t cudaMallocAsync(void**p,size_t n,cudaStream_t s){*p=calloc(1,n+64);return 0;}
cudaError_t cudaFreeAsync(void*p,cudaStream_t s){free(p);return 0;}
cudaError_t cudaStreamSynchronize(cudaStream_t s){while(BUSY)usleep(500);return 0;}
cudaError_t cudaDeviceSynchronize(void)OK
cudaError_t cudaStreamWaitEvent(cudaStream_t s,cudaEvent_t e,unsigned f)OK
cudaError_t cudaEventCreate(cudaEvent_t*e){*e=malloc(8);return 0;}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t*e,unsigned f){*e=malloc(8);return 0;}
cudaError_t cudaEventRecord(cudaEvent_t e,cudaStream_t s){FAIL("cudaEventRecord") return 0;}
cudaError_t cudaEventQuery(cudaEvent_t e){FAIL("cudaEventQuery")return BUSY?(slot=cudaErrorNotReady):0;}
cudaError_t cudaEventSynchronize(cudaEvent_t e){while(BUSY)usleep(500);return 0;}
cudaError_t cudaEventDestroy(cudaEvent_t e)OK
cudaError_t cudaMemcpy(void*d,const void*s,size_t n,enum cudaMemcpyKind k){memcpy(d,s,n);return 0;}
cudaError_t cudaMemcpyAsync(void*d,const void*s,size_t n,enum cudaMemcpyKind k,cudaStream_t t){memcpy(d,s,n);return 0;}
cudaError_t cudaMemset(void*d,int v,size_t n){memset(d,v,n);return 0;}
cudaError_t cudaMemsetAsync(void*d,int v,size_t n,cudaStream_t t){memset(d,v,n);return 0;}
cudaError_t cudaLaunchKernel(const void*f,dim3 a,dim3 b,void**c,size_t m,cudaStream_t s)OK
cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes*a,const void*p){memset(a,0,sizeof*a);a->type=cudaMemoryTypeDevice;a->device=0;a->devicePointer=(void*)p;return 0;}
cudaError_t cudaMemGetInfo(size_t*f,size_t*t){*f=*t=8ul<<30;return 0;}
