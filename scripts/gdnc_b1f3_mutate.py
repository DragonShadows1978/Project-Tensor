"""Inject registered faults into isolated archive overlays."""
# Mutation testing (1978), CARRY-I1 (2026) markers. Local faults per ENG-GDNC-B1.
# Unverified — lead to check.
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_b1f3_build import TMP, ART, PRODUCT, archive, save, sha


def patch(text, before, after):
    if text.count(before) != 1:
        raise ValueError(before)
    return text.replace(before, after)


def inject(src):
    path = src / PRODUCT[0]
    text = path.read_text()
    begin = text.index('namespace gdnc {')
    end = text.index('// APA_SP1_ADDITION_BEGIN', begin)
    s = text[begin:end]
    s = patch(s, 'struct Chunk {', '''#ifndef GDNC_MUTANTS
#error Missing mutant build flag
#endif
struct Chunk {
  int fault;''')
    s = patch(s, '  Chunk s{};', r'''  Chunk s{};
  if (const char* id = std::getenv("GDNC_MUTANT")) {
    for (int i = 1; i <= 8; ++i)
      if (std::string(id) == "mK" + std::to_string(i)) s.fault = i;
    if (!s.fault) throw std::runtime_error("unknown mutation");
  }
  auto mark = [&](int m) {
    if (s.fault == m) std::fprintf(stderr, "GDNC_MUTANT_LINE mK%d\n", m);
  };''')
    s = patch(s, 'i > j ? beta*d', '(i > j || (s.fault==1 && i==j)) ? beta*d')
    s = patch(s, '      factors<false>', '      mark(1);\n      require_cuda_storage(op, buffers);\n      factors<false>')
    s = patch(s, '          mm(KT,rdv,s.G,K,V,n,true,-1.f);', '''          mm(KT,rdv,s.G,K,V,n,true,-1.f);
          if (s.fault==2) {
            mark(2);
            check_cuda_status(cudaMemsetAsync(s.G,0,int64_t(bh)*K*V*4,0),op,"cudaMemsetAsync");
          }''')
    s = patch(s, 'int64_t(h/group)*m', 'int64_t(group<0 ? h%(-group) : h/group)*m')
    s = patch(s, '      Plane Q{', '''      if (s.fault==3) { group=-J; mark(3); }
      Plane Q{''')
    s = patch(s, '= db*beta*(1.f/(1.f+expf(s.b[s.row(h,i)])));', '= s.fault==4 ? db : db*beta*(1.f/(1.f+expf(s.b[s.row(h,i)])));')
    s = patch(s, '        reduce_rows<<<', '        mark(4);\n        require_cuda_storage(op, buffers);\n        reduce_rows<<<')
    s = patch(s, '        solve<<<cols,128>>>(s.M,s.Z,n,V,true);',
              '        mark(5);\n        require_cuda_storage(op, buffers);\n        solve<<<cols,128>>>(s.M,s.Z,n,V,s.fault!=5);')
    s = patch(s, '        if (chunk+1 < chunks) {', '''        if (s.fault==6 && bank) {
          mark(6);
          mm(KT,{s.U,1,false,s.w},s.X,K,V,n,false,1.f,s.X);
          if (chunk+1<chunks)
            check_cuda_status(cudaMemcpyAsync(s.X+stride,s.X,int64_t(bh)*K*V*4,
                              cudaMemcpyDeviceToDevice,0),op,"cudaMemcpyAsync");
        } else if (chunk+1 < chunks) {''')
    s = patch(s, '  // Higham (1993), recursive', '''  if (s.fault==7) {
    if (!i) {
      float p = 0;
      for (int j = 0; j < s.n; ++j) g[j] = (p += g[j]);
    }
    __syncthreads();
    if (i < s.n) {
      s.r[u] = expf(g[i]);
      s.w[u] = expf(g[s.n-1]-g[i]);
      for (int j = 0; j < s.n; ++j)
        s.D[(h*s.n+j)*s.n+i] = j < i ? 0.f : expf(g[j]-g[i]);
    }
    return;
  }
  // Higham (1993), recursive''')
    s = patch(s, '      gates<<<', '      mark(7);\n      require_cuda_storage(op, buffers);\n      gates<<<')
    start=s.index('__global__ void reduce_rows(')
    end_scan=s.index('__global__ void chain(',start)
    fp32=s[start:end_scan].replace('double ', 'float ').replace('double(', 'float(')
    fp32=fp32.replace('s.tail[h*n+t]', 'float(s.tail[h*n+t])').replace('end += s.dp[h*n+i];','end += float(s.dp[h*n+i]);')
    fp32=fp32.replace('reduce_rows(', 'reduce_rows32(').replace('reverse_scan(', 'reverse_scan32(')
    s=s[:start]+fp32+s[start:]
    for name,grid in [('reduce_rows','dim3(n,bh)'),('reverse_scan','bh')]:
        launch=f'{name}<<<{grid},128>>>(s);'
        s=patch(s,launch,'if (s.fault==8) { mark(8); '+launch.replace(name,name+'32')+' } else '+launch)
    path.write_text(text[:begin] + s + text[end:])
    return ["mK" + str(i) for i in range(1,9)]
