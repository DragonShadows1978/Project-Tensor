#include <cstdint>
#include <limits>
#include <stdexcept>
#include <iostream>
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

int main(){
  using namespace apa_ds1;
  auto run=[](const char* name,const char* expected,auto fn){
    std::string actual="ACCEPT";
    try{fn();}catch(const std::exception& e){actual=e.what();}
    std::cout<<name<<"\t"<<expected<<"\t"<<actual<<"\n";
  };
  const int64_t cap=256, pitch=cap*128;
  auto check=[&](int64_t S,int64_t p,int64_t offset=0,uint64_t base=4096,uint64_t bytes=8*256*128*2){
    return row(S,1,8,cap,128,2,p,offset,bytes,base,16,8);
  };
  run("mismatched_valid_rows","packed workspace valid_rows=3 must equal S=4",[&]{require_valid_rows(3,4);});
  run("compact_defaults","ACCEPT",[&]{check(cap,-1);});
  run("pitched_visible","ACCEPT",[&]{check(129,pitch);});
  run("batch_and_offset","ACCEPT",[&]{row(129,2,3,257,128,2,257*128,8,6*257*128*2+16,4096,16,8);});
  run("invalid_S_zero","apa_ds1: S must be positive",[&]{check(0,pitch);});
  run("invalid_S_negative","apa_ds1: S must be positive",[&]{check(-2,pitch);});
  run("capacity_below_S","apa_ds1: S exceeds capacity",[&]{check(cap+1,pitch);});
  run("misaligned_pitch","apa_ds1: base or row pitch alignment",[&]{check(129,pitch+1);});
  run("misaligned_base","apa_ds1: base or row pitch alignment",[&]{check(129,pitch,0,4098);});
  run("overflowing_pitch","apa_ds1: 64-bit byte arithmetic overflow",[&]{check(129,INT64_MAX-7);});
  run("overflowing_offset","apa_ds1: 64-bit byte arithmetic overflow",[&]{check(129,pitch,INT64_MAX/2);});
  run("overflowing_pointer","apa_ds1: 64-bit byte arithmetic overflow",[&]{check(129,pitch,0,UINT64_MAX-15);});
  run("last_head_final_vector","apa_ds1: last vector exceeds storage",[&]{check(cap,pitch,0,4096,8*256*128*2-1);});
  run("negative_pitch","apa_ds1: row pitch must be positive",[&]{check(129,-2);});
  run("unsupported_pitch","apa_ds1: row pitch must match capacity layout",[&]{check(129,pitch+8);});
  run("implicit_compact_on_capacity","apa_ds1: row pitch must match capacity layout",[&]{check(129,-1);});
  run("vi_alignment","apa_ds1: base or row pitch alignment",[&]{row(129,1,8,256,128,1,pitch,0,8*256*128,4097,8,8);});
  run("scale_extent","apa_ds1: last vector exceeds storage",[&]{row(256,1,8,256,1,4,256,0,8*256*4-1,4096,4,1);});
}
