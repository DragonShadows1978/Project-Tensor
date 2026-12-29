// APA_DS1_HOST_BEGIN
// Prior art: BLAS leading dimensions (Dongarra et al., 1988/1990; LAPACK,
// 1992), vLLM PagedAttention (Kwon et al., 2023), SPQ1 capacity codes (2026).
// Taken: logical length separate from physical pitch, append in place. Ours:
// this decode ABI's checked head-row descriptor; no paging or new arithmetic.
// Unverified -- lead to check: "BLAS leading dimension 1988 1990 LAPACK 1992",
// "Kwon PagedAttention 2023" (S4). Pure host helpers, also exercised by G4.
namespace apa_ds1 {
inline int64_t mul(int64_t a,int64_t b){
  if(a<0 || b<0 || (b && a>std::numeric_limits<int64_t>::max()/b))
    throw std::runtime_error("apa_ds1: 64-bit byte arithmetic overflow");
  return a*b;
}
inline int64_t add(int64_t a,int64_t b){
  if(a<0 || b<0 || a>std::numeric_limits<int64_t>::max()-b)
    throw std::runtime_error("apa_ds1: 64-bit byte arithmetic overflow");
  return a+b;
}
// Prior art: DS1 prefix invariant (Project-Tensor, 2026). Taken: host
// validation; ours: reject missing/stale metadata before any native launch.
inline void require_valid_rows(int64_t valid_rows,int64_t S){
  if(valid_rows!=S)throw std::runtime_error("packed workspace valid_rows="+std::to_string(valid_rows)+" must equal S="+std::to_string(S));
}
inline int64_t visible(int64_t requested,int64_t capacity){
  const int64_t S=requested==-1?capacity:requested;
  if(S<=0)throw std::runtime_error("apa_ds1: S must be positive");
  if(S>capacity)throw std::runtime_error("apa_ds1: S exceeds capacity");
  if(capacity<=0 || capacity>std::numeric_limits<int>::max() || S>std::numeric_limits<int>::max()-255)
    throw std::runtime_error("apa_ds1: dimension range");
  return S;
}
inline int64_t row(int64_t S,int64_t B,int64_t H,int64_t capacity,int64_t width,
                   int64_t item,int64_t pitch,int64_t offset,uint64_t bytes,
                   uint64_t base,int64_t alignment,int64_t pitch_alignment){
  visible(S,capacity);
  if(B<=0 || H<=0 || width<=0 || item<=0 || offset<0)
    throw std::runtime_error("apa_ds1: invalid storage geometry/offset");
  const int64_t heads=mul(B,H),physical=mul(capacity,width);
  if(pitch==-1)pitch=mul(S,width); // omitted ABI remains compact
  if(pitch<=0)throw std::runtime_error("apa_ds1: row pitch must be positive");
  // Check the actual last vector plus element offset BEFORE layout matching.
  const int64_t end=add(add(offset,mul(heads-1,pitch)),mul(S,width));
  const int64_t end_bytes=mul(end,item),offset_bytes=mul(offset,item);
  if(base>std::numeric_limits<uint64_t>::max()-uint64_t(end_bytes))
    throw std::runtime_error("apa_ds1: 64-bit byte arithmetic overflow");
  if((base+uint64_t(offset_bytes))%alignment || pitch%pitch_alignment)
    throw std::runtime_error("apa_ds1: base or row pitch alignment");
  // NDArray has no strides: only its real compact capacity pitch is legal.
  if(pitch!=physical)throw std::runtime_error("apa_ds1: row pitch must match capacity layout");
  if(uint64_t(end_bytes)>bytes)throw std::runtime_error("apa_ds1: last vector exceeds storage");
  return pitch;
}
}
// APA_DS1_HOST_END
int64_t apa_ds1_row(const NDArray& a,int64_t S,int64_t pitch,int64_t width,int align,int palign){
 if(!a.storage)throw std::runtime_error("apa_ds1: undefined storage");
 return apa_ds1::row(S,a.shape[0],a.shape[1],a.shape[2],width,dtype_size(a.dtype),pitch,
   a.offset,a.storage->nbytes,reinterpret_cast<uint64_t>(a.storage->ptr),align,palign);
}
#ifdef TC_APA_EB3
void apa_session_require_device(int expected){
 int current=-1;
 check_cuda_status(cudaGetDevice(&current),"ApaDecodeSession","cudaGetDevice");
 if(current!=expected)throw std::invalid_argument("ApaDecodeSession: current CUDA device differs from session device");
}

// CUDA 11.2 (2020) stream-ordered allocation and PyTorch CUDAGuard (Paszke et al., 2019).
// Taken: legacy-stream free and scoped device selection. Ours: session Storage ownership.
static void apa_session_release(Storage* ptr) noexcept{
 std::unique_ptr<Storage> storage(ptr);
 if(!storage->ptr || !storage->pooled)return;
 const int device=storage->device.index;
 int previous=-1;
 auto status=cudaGetDevice(&previous);
 if(status==cudaSuccess && previous!=device)status=cudaSetDevice(device);
 if(status!=cudaSuccess){
   storage->ptr=nullptr;
   note_storage_free_failure(status);
   return;
 }
 storage.reset();
 if(previous!=device){
   status=cudaSetDevice(previous);
   if(status!=cudaSuccess){
     note_core_unraisable("restoring the caller's CUDA device after a session Storage free",previous,status);
     cudaGetLastError();
   }
 }
}

static NDArray apa_session_empty(Shape shape,DType dtype,Device device,bool scratch=true){
 NDArray a;
 a.shape=std::move(shape);
 a.dtype=dtype;
 a.device=device;
 const auto bytes=ndarray_checked_nbytes(a.shape,dtype);
 a.storage=std::shared_ptr<Storage>(new Storage(scratch?0:bytes,device),apa_session_release);
 if(scratch && bytes){
   a.storage->nbytes=bytes;
   a.storage->pooled=true;

   auto status=cudaMallocAsync(&a.storage->ptr,bytes,0);
   if(status==cudaErrorMemoryAllocation){
     cudaGetLastError();
     check_cuda_status(cudaStreamSynchronize(0),"ApaDecodeSession (cudaMallocAsync OOM retry)","cudaStreamSynchronize (drain)");
     empty_cache();
     status=cudaMallocAsync(&a.storage->ptr,bytes,0);
   }
   check_cuda_status(status,"ApaDecodeSession","cudaMallocAsync");
 }
 return a;
}

NDArray apa_session_allocate(Shape shape,DType dtype,int index){
 apa_session_require_device(index);
 return apa_session_empty(std::move(shape),dtype,Device{DeviceType::CUDA,index},false);
}

NDArray apa_session_upload_table(const NDArray& source,int index){
 auto table=apa_session_allocate(source.shape,source.dtype,index);
 if(table.storage->nbytes)
   check_cuda_status(cudaMemcpy(table.data_ptr(),source.data_ptr(),table.storage->nbytes,cudaMemcpyHostToDevice),
                     "ApaDecodeSession","cudaMemcpy");
 return table;
}
#endif
// APA_SPQ1_BEGIN packed_launcher
// Prior art: D1/SPO2 validation and arena (2026); Python/pybind tensor tuples
// for caller-owned buffers. Existing public entry forwards unchanged defaults.
// ENG8-A R-A1: the compact rotate/prepare/append take P1-S3's CheckedDeviceGuard (after c10::cuda::CUDAGuard, PyTorch;
// cupy.cuda.Device, CuPy): switch to the operands' device, restore on every exit. Nothing new.
std::tuple<NDArray,NDArray,NDArray,NDArray> apa_spo2_run(
 const NDArray& q,const NDArray& k,const NDArray& kq,const NDArray& v,float scale,float delta,bool causal,const NDArray* sinks,bool diag,bool baseline,const std::string& carry,const std::string& dots){
 return apa_spq1_core(q,k,kq,v,scale,delta,causal,sinks,diag,baseline,carry,dots);
}
void apa_spq1_buffer_check(const NDArray& k,const NDArray& codes,const NDArray& sc,bool pitched=false){
 if(k.ndim()!=4 || !k.device.is_cuda() || (k.dtype!=DType::Float32 && k.dtype!=DType::BFloat16))throw std::runtime_error("packed K requires rank4 CUDA fp32/bf16");
 if(k.shape[3]!=64 && k.shape[3]!=128)throw std::runtime_error("packed D must be 64 or 128");
 if(codes.ndim()!=4 || codes.dtype!=DType::Uint8 || sc.dtype!=DType::Float32 || sc.ndim()!=3 || codes.shape[0]!=k.shape[0] || codes.shape[1]!=k.shape[1] || (!pitched && codes.shape[2]<k.shape[2]) || codes.shape[3]!=k.shape[3]/2 || sc.shape!=Shape({codes.shape[0],codes.shape[1],codes.shape[2]}))throw std::runtime_error("packed codes/scales shape or dtype mismatch");
 for(const NDArray* a:{&codes,&sc})if(!a->device.is_cuda() || a->device.index!=k.device.index)throw std::runtime_error("packed device mismatch");
 // APA-P1-F2 R3 (P1R2-F04): every packed kernel takes the capacity as a native
 // int (spq1 bulk/bulk_shared/pack_tq `int capacity`, pack_int4_rows `int dst_s`,
 // spq4 bulk_mma, spq6 bulk_mma_tq, eb3 bulk_copy/bulk_swap, eb4 bulk_stats
 // `int capacity`); a capacity above INT_MAX would narrow (to a negative value at
 // 2^31) and index before the buffers. Refused here, the one check every packed
 // attention and append entry runs before its first allocation or launch.
 // Prior art: std::vector::reserve's max_size() refusal (ISO C++ 1998) as the
 // capacity analogue; ordinary range validation, ours.
 apa_spo_require_int_range("apa_spq1 packed buffers","capacity (codes.shape[2])",codes.shape[2]);
}
NDArray apa_spq1_rotate(const NDArray& q,const NDArray& r,int KVH,bool tq){
 // APA-P1-F2 R4 (P1R2-F05): positive extents before the launch (B=0 or H=0
 // used to reach a zero-grid launch); R3: the grid B*H is a native int row.
 if(q.ndim()==4){
   apa_spo_require_positive_extents("apa_spq1_rotate (packed_rotate)","q",q);
   apa_spo_require_int_range("apa_spq1_rotate (packed_rotate)","B*H (rotate grid rows)",apa_spo_product({q.shape[0],q.shape[1]}));
 }
 if(q.ndim()!=4 || q.shape[2]!=1 || !q.device.is_cuda() || (q.dtype!=DType::Float32 && q.dtype!=DType::BFloat16) || KVH<=0 || q.shape[1]%KVH || (q.shape[3]!=64 && q.shape[3]!=128))throw std::runtime_error("packed query shape/dtype");
 int D=q.shape[3];
 if(r.shape!=Shape({KVH,D,D}) || r.dtype!=DType::Float32 || !r.device.is_cuda() || r.device.index!=q.device.index)throw std::runtime_error("packed rotation shape/device/dtype");
 CheckedDeviceGuard device(q.device.index,"apa_spq1_rotate");
 NDArray out(q.shape,DType::Float32,q.device);
 DISPATCH_FLOAT(q.dtype,T,{spq1::rotate<T><<<q.shape[0]*q.shape[1],128>>>((T*)q.data_ptr(),(float*)r.data_ptr(),(float*)out.data_ptr(),q.shape[1],KVH,D,tq);});
 cuda_check_last("apa_spq1_rotate");
 device.restore();
 return out;
}
// APA_SPQ1_BEGIN prepare_launcher
// Prior art: native tensor wrappers (D1 2026); fixed-row kernel documented above.
std::pair<NDArray,NDArray> apa_spq1_prepare(const NDArray& k,const NDArray& r,int start){
 if(k.ndim()!=4 || !k.device.is_cuda() || (k.dtype!=DType::Float32 && k.dtype!=DType::BFloat16))throw std::runtime_error("prepare K shape/dtype/device");
 // APA-P1-F2 R4 (P1R2-F05): positive extents before the int narrowing below
 // and the launch (B=0 or KV=0 used to reach a zero-grid launch).
 apa_spo_require_positive_extents("apa_spq1_prepare (packed_prepare)","k",k);
 // APA-P1-F3 R3' (P1R3-F03, census row): N = S - start was formed in int before
 // the start < 0 refusal, so a negative start could overflow (undefined, ISO
 // C++17 [expr]/4) before the check; it is now formed in int64 from the int64
 // extent and narrowed only after every check. Same refusals for every
 // defined input. Ordinary checked arithmetic; no prior art claimed.
 const int64_t N64=k.shape[2]-(int64_t)start;
 int B=k.shape[0],H=k.shape[1],S=k.shape[2],D=k.shape[3];
 if((D!=64 && D!=128) || N64<=0 || start<0 || r.shape!=Shape({H,D,D}) || r.dtype!=DType::Float32 || !r.device.is_cuda() || r.device.index!=k.device.index)throw std::runtime_error("prepare geometry/rotation");
 // R3 (P1R2-F04): the prepare grid B*KV*N is an int (host grid and the
 // kernel's int row = blockIdx.x).
 apa_spo_require_int_range("apa_spq1_prepare (packed_prepare)","B*KV*N (prepare grid rows)",apa_spo_product({k.shape[0],k.shape[1],N64}));
 const int N=(int)N64;
 CheckedDeviceGuard device(k.device.index,"apa_spq1_prepare");
 NDArray rot({B,H,N,D},DType::Float32,k.device),norm({B,H,N,1},DType::Float32,k.device);
 DISPATCH_FLOAT(k.dtype,T,{spq1::prepare<T><<<B*H*N,128>>>((T*)k.data_ptr(),(float*)r.data_ptr(),(float*)rot.data_ptr(),(float*)norm.data_ptr(),H,S,D,start,int64_t(S)*D);});
 cuda_check_last("apa_spq1_prepare");
 device.restore();
 return {rot,norm};
}
// Prior art: DS1 (2026) descriptor, P1-S3 CheckedDeviceGuard (2026).
template<bool Session>
static std::pair<NDArray,NDArray> apa_spq1_prepare_pitched_impl(const NDArray& k,const NDArray& r,int start,
 int64_t requested,int64_t pitch,int64_t valid_rows){
 if(k.ndim()!=4 || !k.device.is_cuda() || (k.dtype!=DType::Float32 && k.dtype!=DType::BFloat16))
   throw std::runtime_error("prepare K shape/dtype/device");
 apa_spo_require_positive_extents("apa_spq1_prepare (packed_prepare)","k",k);
 const auto B=k.shape[0], H=k.shape[1], D=k.shape[3];
 if((D!=64 && D!=128) || start<0 || r.shape!=Shape({H,D,D}) || r.dtype!=DType::Float32 ||
    !r.device.is_cuda() || r.device.index!=k.device.index)throw std::runtime_error("prepare geometry/rotation");
 if(k.dtype!=DType::BFloat16 || D!=128)throw std::runtime_error("apa_ds1: pitched append requires bf16 D128");
 const auto S=apa_ds1::visible(requested,k.shape[2]);
 pitch=apa_ds1_row(k,S,pitch,D,16,8);
 apa_ds1::require_valid_rows(valid_rows,S);
 if(start>=S)throw std::runtime_error("prepare geometry/rotation");
 const auto N=S-start;
 apa_spo_require_int_range("apa_spq1_prepare (packed_prepare)","B*KV*N (prepare grid rows)",apa_spo_product({B,H,N}));
 CheckedDeviceGuard device(k.device.index,"apa_spq1_prepare_pitched");
 auto scratch=[&](Shape shape){
#ifdef TC_APA_EB3
   if constexpr(Session)return apa_session_empty(std::move(shape),DType::Float32,k.device);
#endif
   return NDArray(shape,DType::Float32,k.device);
 };
 NDArray rot=scratch({B,H,N,D}),norm=scratch({B,H,N,1});
 spq1::prepare<__nv_bfloat16><<<B*H*N,128>>>((__nv_bfloat16*)k.data_ptr(),(float*)r.data_ptr(),
   (float*)rot.data_ptr(),(float*)norm.data_ptr(),H,S,D,start,pitch);
 cuda_check_last("apa_spq1_prepare");
 device.restore();
 return {rot,norm};
}
std::pair<NDArray,NDArray> apa_spq1_prepare_pitched(const NDArray& k,const NDArray& r,int start,
 int64_t requested,int64_t pitch,int64_t valid_rows){
 return apa_spq1_prepare_pitched_impl<false>(k,r,start,requested,pitch,valid_rows);
}
// APA_SPQ1_END prepare_launcher
void apa_spq1_pack(const NDArray& k,NDArray& codes,NDArray& sc,const NDArray& rotated,const NDArray& norms,const NDArray& bnd,int start,bool tq){
 // APA-P1-F2 R4 (P1R2-F05): positive extents of k, codes and scales before
 // anything else (zero leading axes with N > 0 used to reach a zero-grid
 // launch); R3 (P1R2-F04): B*KV and the pack grid are native ints.
 if(k.ndim()==4)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","k",k);
 if(codes.ndim()==4)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","codes",codes);
 if(sc.ndim()==3)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","scales",sc);
 apa_spq1_buffer_check(k,codes,sc);
 apa_spo_require_int_range("apa_spq1_pack (packed_append)","B*KV",apa_spo_product({k.shape[0],k.shape[1]}));
 // APA-P1-F3 R3' (P1R3-F03, census row): N = S - start was formed in int before
 // the start < 0 refusal, so a negative start could overflow (undefined, ISO
 // C++17 [expr]/4) before the check; it is now formed in int64 from the int64
 // extent and narrowed only after every check. Same refusals for every
 // defined input. Ordinary checked arithmetic; no prior art claimed.
 const int64_t N64=k.shape[2]-(int64_t)start;
 int S=k.shape[2],D=k.shape[3],BH=k.shape[0]*k.shape[1];
 if(start<0 || start>S)throw std::runtime_error("packed append range");if(!N64)return;
 const int N=(int)N64;
 apa_spo_require_int_range("apa_spq1_pack (packed_append)",tq?"pack_tq grid blocks (B*KV*N*D/2+127)/128":"pack_int4_rows grid blocks (B*KV*N+3)/4",
   tq?apa_spo_ceil_div(apa_spo_product({(int64_t)BH,(int64_t)N,(int64_t)(D/2)}),128):apa_spo_ceil_div(apa_spo_product({(int64_t)BH,(int64_t)N}),4));
 if(tq){
   if(rotated.shape!=Shape({k.shape[0],k.shape[1],N,D}) || norms.numel()!=int64_t(BH)*N || bnd.numel()!=15)throw std::runtime_error("packed TQ preparation shape");
   for(const NDArray* a:{&rotated,&norms,&bnd})if(a->dtype!=DType::Float32 || !a->device.is_cuda() || a->device.index!=k.device.index)throw std::runtime_error("packed TQ preparation device/dtype");
   CheckedDeviceGuard device(k.device.index,"apa_spq1_pack");
   spq1::pack_tq<<<(int64_t(BH)*N*(D/2)+127)/128,128>>>((float*)rotated.data_ptr(),(float*)norms.data_ptr(),(float*)bnd.data_ptr(),(uint8_t*)codes.data_ptr(),(float*)sc.data_ptr(),BH,N,D,codes.shape[2],start);
   cuda_check_last("apa_spq1_pack_rows");
   device.restore();
 }else{
   // R1 (P1R-F01): packed-owned copy of apa_int4_pack_rows_kernel that also
   // carries a non-finite key element into the row's stored scale (packed.cuh).
   CheckedDeviceGuard device(k.device.index,"apa_spq1_pack");
   DISPATCH_FLOAT(k.dtype,T,{spq1::pack_int4_rows<T><<<(int64_t(BH)*N+3)/4,128>>>((T*)k.data_ptr(),(uint8_t*)codes.data_ptr(),(float*)sc.data_ptr(),BH,S,codes.shape[2],start,N,D);});
   cuda_check_last("apa_spq1_pack_rows");
   device.restore();
 }
 // BWD-R4 (2026), per-Storage revisions.
 codes.mark_modified();
 sc.mark_modified();
}
template<bool Session>
static void apa_spq1_pack_pitched_impl(NDArray& k,NDArray& codes,NDArray& sc,const NDArray& rotated,
 const NDArray& bnd,int start,bool tq,int64_t requested,int64_t pitch,
 int64_t valid_rows,const NDArray* prefill,const NDArray& rows,NDArray* v,const NDArray* v_rows){
 if(k.ndim()==4)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","k",k);
 if(codes.ndim()==4)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","codes",codes);
 if(sc.ndim()==3)apa_spo_require_positive_extents("apa_spq1_pack (packed_append)","scales",sc);
 apa_spq1_buffer_check(k,codes,sc,true);
 const auto B=k.shape[0], H=k.shape[1], D=k.shape[3];
 apa_spo_require_int_range("apa_spq1_pack (packed_append)","B*KV",apa_spo_product({B,H}));
 if(start<0)throw std::runtime_error("packed append range");
 if(rows.ndim()!=4 || rows.shape[0]!=B || rows.shape[1]!=H || rows.shape[3]!=D)
   throw std::runtime_error("packed append geometry/dtype/range mismatch");
 if(rows.dtype!=k.dtype)throw std::runtime_error("packed append geometry/dtype/range mismatch");
 if(!same_device(rows.device,k.device))throw std::runtime_error("packed device mismatch");
 if(rotated.shape!=Shape({H,D,D}) || rotated.dtype!=DType::Float32 || !same_device(rotated.device,k.device))
   throw std::runtime_error("prepare geometry/rotation");
 if(bnd.numel()!=15)throw std::runtime_error("packed TQ preparation shape");
 if(bnd.dtype!=DType::Float32 || !same_device(bnd.device,k.device))
   throw std::runtime_error("packed TQ preparation device/dtype");
 if((v==nullptr)!=(v_rows==nullptr))throw std::runtime_error("pitched append requires both v and v_rows");
 if(v){
   if(v->ndim()!=4 || v->shape[0]!=B || v->shape[1]!=H || v->shape[3]!=D ||
      v_rows->shape!=rows.shape || v->dtype!=k.dtype || v_rows->dtype!=k.dtype)
     throw std::runtime_error("packed append geometry/dtype/range mismatch");
   if(!same_device(v->device,k.device) || !same_device(v_rows->device,k.device))
     throw std::runtime_error("packed device mismatch");
 }
 for(const NDArray* src:{&rows,prefill,v_rows}){
   if(src && (src->storage==k.storage || (v && src->storage==v->storage)))
     throw std::runtime_error("pitched append source overlaps destination");
 }
 if(v && v->storage==k.storage)throw std::runtime_error("pitched append destinations overlap");
 if(prefill && (prefill->shape!=Shape({B,H,start,D}) || prefill->dtype!=k.dtype ||
    !prefill->device.is_cuda() || prefill->device.index!=k.device.index))
   throw std::runtime_error("pitched prefill shape/device/dtype");
 if(!tq || k.dtype!=DType::BFloat16 || D!=128)throw std::runtime_error("apa_ds1: pitched append requires TQ4 bf16 D128");
 const auto S=apa_ds1::visible(requested,k.shape[2]);
 pitch=apa_ds1_row(k,S,pitch,D,16,8);
 if(rows.shape[2]>k.shape[2]-start || rows.shape[2]>codes.shape[2]-start ||
    (v && rows.shape[2]>v->shape[2]-start))throw std::runtime_error("apa_ds1: S exceeds capacity");
 if(v)apa_ds1_row(*v,S,apa_ds1::mul(v->shape[2],D),D,16,8);
 apa_ds1_row(codes,S,codes.shape[2]*(D/2),D/2,16,16);
 apa_ds1_row(sc,S,sc.shape[2],1,4,1);
 apa_ds1::require_valid_rows(valid_rows,S);
 if(start>S)throw std::runtime_error("packed append range");
 const auto N=S-start;
 if(rows.shape[2]!=N)throw std::runtime_error("packed append geometry/dtype/range mismatch");
 apa_spo_require_int_range("apa_spq1_prepare (packed_prepare)","B*KV*N (prepare grid rows)",apa_spo_product({B,H,N}));
 const auto blocks=apa_spo_ceil_div(apa_spo_product({B,H,N,D/2}),128);
 apa_spo_require_int_range("apa_spq1_pack (packed_append)","pack_tq grid blocks (B*KV*N*D/2+127)/128",blocks);
#ifdef TC_APA_EB3
 if constexpr(Session){
   apa_ds1_row(rows,N,N*D,D,1,1);
   apa_ds1_row(*v_rows,N,N*D,D,1,1);
   apa_session_require_device(k.device.index);
 }
#endif
 CheckedDeviceGuard device(k.device.index,"apa_spq1_pack_pitched");
 // NVIDIA CUDA Runtime 12.6 (2024), cudaMemcpy2DAsync; DS1 (2026) capacity pitch.
 auto copy_rows=[&](NDArray& dst,const NDArray& src,int64_t offset){
   const auto width=apa_ds1::mul(src.shape[2],D*sizeof(uint16_t));
   if(!width)return;
   auto target=static_cast<uint16_t*>(dst.data_ptr())+offset*D;
   check_cuda_status(cudaMemcpy2DAsync(target,apa_ds1::mul(dst.shape[2],D*sizeof(uint16_t)),
     src.data_ptr(),width,width,B*H,cudaMemcpyDeviceToDevice,0),"apa_spq1_pack_pitched","cudaMemcpy2DAsync");
 };
 if(prefill)copy_rows(k,*prefill,0);
 if(N){
   copy_rows(k,rows,start);
   if(v)copy_rows(*v,*v_rows,start);
   const auto [rot,norm]=apa_spq1_prepare_pitched_impl<Session>(k,rotated,start,S,pitch,valid_rows);
   spq1::pack_tq<<<blocks,128>>>((float*)rot.data_ptr(),(float*)norm.data_ptr(),(float*)bnd.data_ptr(),
     (uint8_t*)codes.data_ptr(),(float*)sc.data_ptr(),B*H,N,D,codes.shape[2],start);
   cuda_check_last("apa_spq1_pack_rows");
 }
 device.restore();
 if(N || prefill)k.mark_modified();
 if(N && v)v->mark_modified();
 // BWD-R4 (2026), per-Storage revisions.
 if(N){
   codes.mark_modified();
   sc.mark_modified();
 }
}
void apa_spq1_pack_pitched(NDArray& k,NDArray& codes,NDArray& sc,const NDArray& rotated,
 const NDArray& bnd,int start,bool tq,int64_t requested,int64_t pitch,
 int64_t valid_rows,const NDArray* prefill,const NDArray& rows,NDArray* v,const NDArray* v_rows){
 apa_spq1_pack_pitched_impl<false>(k,codes,sc,rotated,bnd,start,tq,requested,pitch,valid_rows,prefill,rows,v,v_rows);
}

#ifdef TC_APA_EB3
void apa_session_append(NDArray& k,NDArray& v,NDArray& codes,NDArray& sc,const NDArray& rotation,
 const NDArray& boundaries,int start,const NDArray& k_rows,const NDArray& v_rows){
 if(k.ndim()!=4 || k_rows.ndim()!=4 || start<0 || k_rows.shape[2]<=0 ||
    k_rows.shape[2]>k.shape[2]-start)
   throw std::invalid_argument("ApaDecodeSession: invalid append span");
 const int64_t end=start+k_rows.shape[2];
 apa_spq1_pack_pitched_impl<true>(k,codes,sc,rotation,boundaries,start,true,end,k.shape[2]*128,
                                    end,nullptr,k_rows,&v,&v_rows);
}
#endif
std::tuple<NDArray,NDArray,NDArray,NDArray> apa_spq1_run(const NDArray& q,const NDArray& k,const NDArray& v,const NDArray& codes,const NDArray& sc,const NDArray& r,const NDArray& cb,float scale,float delta,bool causal,const NDArray* sinks,bool diag,const std::string& fmt,const std::string& carry){
 // APA-P1-F3 R3' (P1R3-F03): q/k/v extents above INT_MAX raise ValueError naming this entry and the operand, first.
 apa_spo_require_attention_extents("apa_spq1 packed r2 (packed_run)",{{"q",&q},{"k",&k},{"v",&v}});
 if(fmt!="tq4" && fmt!="int4")throw std::runtime_error("fmt must be tq4 or int4");
 apa_spq1_buffer_check(k,codes,sc);
 if(cb.shape!=Shape({16}) || cb.dtype!=DType::Float32 || !cb.device.is_cuda() || cb.device.index!=q.device.index)throw std::runtime_error("packed codebook shape/device/dtype");
 // R11 (P1R-F11): the whole core validation (TC_APA_SP, scale, shapes,
 // alignment, knobs) runs before the query rotation launches.
 apa_spq1_core_check("apa_spq1 packed r2",q,k,k,v,scale,delta,causal,sinks,false,carry,"ordered",true);
 NDArray pq=apa_spq1_rotate(q,r,k.shape[1],fmt=="tq4");
 return apa_spq1_core(q,k,k,v,scale,delta,causal,sinks,diag,false,carry,"ordered",&codes,&sc,&pq,&cb,fmt=="tq4");
}
// APA_SPQ1_END packed_launcher
// APA_SPQ1_BEGIN z_diagnostic
// Prior art: existing symmetric INT4 stats kernel (Project-Tensor 2026).
// Reuse it with its optional bulk cache to expose the actual threshold/dots;
// this diagnostic is never inside the timed comparator. No new selector.
std::pair<NDArray,NDArray> apa_spq1_int4_stats(const NDArray& q,const NDArray& codes,const NDArray& scales,int S,float scale,float zthr){
 // R6 (P1R-F06): rank, dtype, device and every divisor are checked before any
 // shape is read or anything launches; refusals are ValueError. Plain
 // validation, no prior art claimed. (apa_spq1_buffer_check needs an exact-K
 // operand this diagnostic does not take, so its checks are restated here.)
 if(q.ndim()!=4 || codes.ndim()!=4 || scales.ndim()!=3)
   throw std::invalid_argument("apa_spq1_int4_stats: q must be rank 4 [B,H,1,D], codes rank 4 [B,KVH,capacity,D/2], scales rank 3 [B,KVH,capacity]");
 if((q.dtype!=DType::Float32 && q.dtype!=DType::Float16 && q.dtype!=DType::BFloat16) || codes.dtype!=DType::Uint8 || scales.dtype!=DType::Float32)
   throw std::invalid_argument("apa_spq1_int4_stats: q float32/float16/bfloat16, codes uint8, scales float32 required");
 for(const NDArray* a:{&q,&codes,&scales})
   if(!a->device.is_cuda() || a->device.index!=q.device.index)throw std::invalid_argument("apa_spq1_int4_stats: q, codes and scales must share one CUDA device");
 for(const NDArray* a:{&q,&codes,&scales})
   for(int64_t n:a->shape)if(n<=0 || n>std::numeric_limits<int>::max())throw std::invalid_argument("apa_spq1_int4_stats: dimensions must be positive and fit int (KVH > 0)");
 if(q.shape[1]%codes.shape[1]!=0)throw std::invalid_argument("apa_spq1_int4_stats: H must be a multiple of KVH");
 if(codes.shape[0]!=q.shape[0] || codes.shape[3]!=q.shape[3]/2 || scales.shape!=Shape({codes.shape[0],codes.shape[1],codes.shape[2]}))
   throw std::invalid_argument("apa_spq1_int4_stats: codes/scales shape does not match q");
 if(q.shape[0]*q.shape[1]>std::numeric_limits<int>::max())throw std::invalid_argument("apa_spq1_int4_stats: launch range");
 int B=q.shape[0],H=q.shape[1],D=q.shape[3],KVH=codes.shape[1];
 if(q.shape[2]!=1 || (D!=64 && D!=128) || codes.shape[2]<S || S<1)throw std::runtime_error("SPQ1 stats geometry");
 NDArray bulk({B,H,1,S},DType::Float32,q.device),thr({B*H},DType::Float32,q.device);
 DISPATCH_FLOAT(q.dtype,T,{
  auto launch=[&](auto cap,auto w){constexpr int CAP=decltype(cap)::value;constexpr bool W=decltype(w)::value;
   apa_selective_int4_stats_kernel<T,CAP,W><<<B*H,128>>>((T*)q.data_ptr(),(uint8_t*)codes.data_ptr(),(float*)scales.data_ptr(),(float*)thr.data_ptr(),(float*)bulk.data_ptr(),B,H,1,S,D,scale,zthr,0,KVH,H/KVH,D/2,codes.shape[2]);};
  if(D==64)launch(std::integral_constant<int,64>{},std::false_type{});else launch(std::integral_constant<int,128>{},std::true_type{});
 });
 cuda_check_last("apa_spq1_int4_stats");return {bulk,thr};
}
// APA_SPQ1_END z_diagnostic
// APA_SPQ4_BEGIN include
// gqa_path dispatch ("r2" default = unchanged apa_spq1_run; "tc" = tensor-core GQA path).
#include "spq4.cuh"
// APA_SPQ4_END include
// APA_P1PF2_BEGIN include
// APA-P1-PF2: packed prefill (route a-S), a new kernel and its host entry in
// their own file; no existing kernel or launcher changes. Prior art: see
// packed_prefill.cuh.
#include "packed_prefill.cuh"
// APA_P1PF2_END include
