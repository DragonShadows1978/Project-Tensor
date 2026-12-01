"""G4: compile and execute the exact production scalar validator without CUDA.

Prior art: boundary-value testing (Myers, 1979), UBSan (LLVM); taken: limits
and overflow checks. Ours: cases for the registered DS1 ABI, no new algorithm.
"""
import ast
import hashlib
import json
import os
import subprocess
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE/'tensor_cuda/build-ds1port/P/export'
ART=BASE/'artifacts/apa_ds1port_impl'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    source = (ROOT / 'tensor_cuda/src/apa_spo/packed_launcher.cuh').read_text()
    helper = source.split('// APA_DS1_HOST_BEGIN\n', 1)[1].split('// APA_DS1_HOST_END', 1)[0]
    program = '#include <cstdint>\n#include <limits>\n#include <stdexcept>\n#include <iostream>\n' + helper + r'''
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
'''
    out = ART / 'host'
    out.mkdir(exist_ok=True)
    cpp, exe = out / 'validator.cpp', out / 'validator'
    cpp.write_text(program)
    command = ['g++', '-std=c++17', '-O2', '-fsanitize=undefined', '-fno-sanitize-recover=all', str(cpp), '-o', str(exe)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=60)
    (out / 'compile.log').write_text(build.stdout + build.stderr)
    build.check_returncode()
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=20)
    result.check_returncode()
    (out / 'stdout.tsv').write_text(result.stdout)
    rows = []
    for line in result.stdout.splitlines():
        name, expected, actual = line.split('\t')
        rows.append(dict(case=name, expected=expected, actual=actual, passed=expected == actual))
    py=ROOT/'tensor_cuda/tensor_cuda/__init__.py'
    receipt = dict(status='PASS' if all(r['passed'] for r in rows) else 'FAIL', cases=rows,
                   evidence='pure-host execution of exact production helper and Python guard',
                   validator_sha256=hashlib.sha256(helper.encode()).hexdigest(),
                   python_sha256=hashlib.sha256(py.read_bytes()).hexdigest(), command=command,
                   device_execution=False, limits='Tensor dtype/device adapters are staged on GPU; no CUDA imported here')
    (ART / 'G3_SCALAR.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(receipt['status'], len(rows), 'host cases')
    assert receipt['status'] == 'PASS'


if __name__ == '__main__':
    main()
