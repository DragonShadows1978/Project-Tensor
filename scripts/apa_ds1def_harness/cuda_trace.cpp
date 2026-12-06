#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdint>

struct Event {
  const void* src;
  void* dst;
  size_t width, height, src_pitch, dst_pitch;
  int kind;
};

thread_local bool active = false;
thread_local size_t calls = 0, count = 0, syncs = 0, allocations = 0;
thread_local size_t inject_at = 0;
thread_local Event events[8192];

extern "C" void ds1def_trace_start(size_t fail_copy) {
  calls = count = syncs = allocations = 0;
  inject_at = fail_copy;
  active = true;
}
extern "C" void ds1def_trace_stop() { active = false; }
extern "C" size_t ds1def_trace_calls() { return calls; }
extern "C" size_t ds1def_trace_syncs() { return syncs; }
extern "C" size_t ds1def_trace_allocations() { return allocations; }
extern "C" size_t ds1def_trace_count() { return count; }
extern "C" const Event* ds1def_trace_events() { return events; }

static bool copy_event(void* dst, const void* src, size_t width, size_t height,
                       size_t dst_pitch, size_t src_pitch, int kind) {
  if (!active) return false;
  ++calls;
  if (count < sizeof(events) / sizeof(*events))
    events[count] = {src,dst,width,height,src_pitch,dst_pitch,kind};
  return ++count == inject_at;
}

#define DS1_TRACE_FN(name, params, args, action) \
extern "C" cudaError_t name params { \
  using Signature = cudaError_t (*) params; \
  static auto fn = reinterpret_cast<Signature>(dlsym(RTLD_NEXT, #name)); \
  if (!fn) return cudaErrorUnknown; \
  action; \
  return fn args; \
}

DS1_TRACE_FN(cudaGetDevice,(int* p),(p),if (active) ++calls)
DS1_TRACE_FN(cudaSetDevice,(int p),(p),if (active) ++calls)
DS1_TRACE_FN(cudaGetDeviceCount,(int* p),(p),if (active) ++calls)
DS1_TRACE_FN(cudaDeviceGetAttribute,(int* v,cudaDeviceAttr a,int d),(v,a,d),if (active) ++calls)
DS1_TRACE_FN(cudaGetLastError,(),(),if (active) ++calls)
DS1_TRACE_FN(cudaPeekAtLastError,(),(),if (active) ++calls)
DS1_TRACE_FN(cudaMalloc,(void** p,size_t n),(p,n),if (active) { ++calls; ++allocations; })
DS1_TRACE_FN(cudaMallocAsync,(void** p,size_t n,cudaStream_t s),(p,n,s),if (active) { ++calls; ++allocations; })
DS1_TRACE_FN(cudaFree,(void* p),(p),if (active) { ++calls; ++syncs; })
DS1_TRACE_FN(cudaFreeAsync,(void* p,cudaStream_t s),(p,s),if (active) ++calls)
DS1_TRACE_FN(cudaDeviceSynchronize,(),(),if (active) { ++calls; ++syncs; })
DS1_TRACE_FN(cudaStreamSynchronize,(cudaStream_t s),(s),if (active) { ++calls; ++syncs; })
DS1_TRACE_FN(cudaMemset,(void* d,int v,size_t n),(d,v,n),if (active) ++calls)
DS1_TRACE_FN(cudaMemsetAsync,(void* d,int v,size_t n,cudaStream_t s),(d,v,n,s),if (active) ++calls)
DS1_TRACE_FN(cudaLaunchKernel,(const void* f,dim3 g,dim3 b,void** a,size_t m,cudaStream_t s),
             (f,g,b,a,m,s),if (active) ++calls)
DS1_TRACE_FN(cudaMemcpy,(void* d,const void* p,size_t n,cudaMemcpyKind k),
             (d,p,n,k),if (copy_event(d,p,n,1,n,n,k)) return cudaErrorInvalidValue)
DS1_TRACE_FN(cudaMemcpyAsync,(void* d,const void* p,size_t n,cudaMemcpyKind k,cudaStream_t s),
             (d,p,n,k,s),if (copy_event(d,p,n,1,n,n,k)) return cudaErrorInvalidValue)
DS1_TRACE_FN(cudaMemcpy2DAsync,(void* d,size_t dp,const void* p,size_t sp,size_t w,size_t h,
                              cudaMemcpyKind k,cudaStream_t s),
             (d,dp,p,sp,w,h,k,s),if (copy_event(d,p,w,h,dp,sp,k)) return cudaErrorInvalidValue)
