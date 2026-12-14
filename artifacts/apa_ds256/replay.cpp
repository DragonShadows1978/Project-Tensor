#include "reference.hpp"
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <cuda_runtime.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
namespace py=pybind11;
using namespace pybind11::literals;
using namespace std;
struct Dense;
Dense* create_dense(int,const float*,const float*,const float*);
void run_dense(Dense*);
Vec read_dense(Dense*);
void destroy_dense(Dense*);

static void sync_gpu() {
    auto status=cudaDeviceSynchronize();
    require(status==cudaSuccess,cudaGetErrorString(status));
}

template<class T>
static vector<T> download(py::object tensor,int n) {
    auto p=tensor.attr("data_ptr")().cast<uintptr_t>();
    vector<T> out(n);
    require(cudaMemcpy(out.data(),reinterpret_cast<void*>(p),n*sizeof(T),
                       cudaMemcpyDeviceToHost)==cudaSuccess,"device read");
    return out;
}
static Vec floats(const vector<uint16_t>& bits) {
    Vec result(bits.size());
    for(size_t j=0;j<bits.size();j++) {
        uint32_t word=uint32_t(bits[j])<<16;
        memcpy(&result[j],&word,4);
    }
    return result;
}
static py::object upload(py::object tc,const Vec& x,int b,int h,int d,int start,int n) {
    py::array_t<float> arr({b,h,n,d});
    int pitch=int(x.size())/(b*h);
    for(int i=0;i<b*h;i++)
        copy_n(&x[i*pitch+start*d],n*d,arr.mutable_data()+i*n*d);
    return tc.attr("tensor")(arr,"device"_a="cuda:0","dtype"_a="bfloat16");
}
template<class F> static void refuse(F f) {
    try { f(); }
    catch(py::error_already_set& e) {
        if(e.matches(PyExc_ValueError)) return;
        throw;
    }
    throw runtime_error("expected refusal");
}
static py::object make_session(py::object tc,const Case& a,bool old) {
    auto kw=py::dict("batch"_a=a.b,"heads"_a=a.h,"kv_heads"_a=a.kv,
                     "scale"_a=1./sqrt(double(a.d)),"v_capacity"_a=a.s+2,
                     "packed_capacity"_a=a.s);
    if(old) return tc.attr("ApaDecodeSession")(a.s+1,**kw);
    return tc.attr("_spo2").attr("ApaDecodeSession")(a.s+1,"head_dim"_a=a.d,**kw);
}
static py::object piece(py::object tc,const Case& a,const Vec& x,int start,int n) {
    return upload(tc,x,a.b,a.kv,a.d,start,n);
}
static double mask_fraction(py::object diag,const Case& a) {
    int pairs=a.b*a.h*a.s;
    auto mask=download<uint8_t>(diag.attr("__getitem__")(2),pairs);
    auto bulk=download<float>(diag.attr("__getitem__")(3),pairs);
    int sum=0;
    float mx=0;
    for(int j=0;j<pairs;j++) {
        require(isfinite(bulk[j]),"nonfinite bulk");
        mx=j%a.s?max(mx,bulk[j]):bulk[j];
        require(mask[j]==(bulk[j]>=mx-8.1f),"selection differs from scalar prefix rule");
        sum+=mask[j];
    }
    return double(sum)/pairs;
}
static void synthetic(py::object tc,int d,bool baseline) {
    Case a(2,16,2,517,d);
    a.fill();
    auto q=upload(tc,a.q,a.b,a.h,d,0,1);
    auto s=make_session(tc,a,baseline);
    refuse([&]{s.attr("decode")(q);});
    auto small=[&](const Vec& x){return piece(tc,a,x,0,257);};
    s.attr("seed_prefill")(small(a.k),small(a.v));
    s.attr("append")(piece(tc,a,a.k,257,260),piece(tc,a,a.v,257,260));
    auto read=[&](py::object session){
        return download<uint16_t>(session.attr("decode")(q),a.q.size());
    };
    auto result=read(s);
    refuse([&]{s.attr("append")(small(a.k),small(a.v));});
    require(read(s)==result,"failed append changed output");
    auto seeded=[&](bool legacy){
        auto other=make_session(tc,a,legacy);
        other.attr("seed_prefill")(piece(tc,a,a.k,0,a.s),piece(tc,a,a.v,0,a.s));
        return read(other);
    };
    require(result==seeded(baseline),"append vs compact seed");
    if(d==128) {
        require(result==seeded(true),"legacy mismatch");
        ofstream out(baseline?"base128.bin":"candidate128.bin",ios::binary);
        out.write(reinterpret_cast<const char*>(result.data()),result.size()*2);
        require(out.good(),"output receipt");
    }
    auto diag=s.attr("_decode")(q,"diagnostics"_a=true);
    auto fraction=mask_fraction(diag,a);
    auto err=rel(floats(result),a.oracle());
    cout<<"D="<<d<<" rel_l2="<<err<<" fraction="<<fraction<<" seed+append, refusals, mask OK"<<endl;
    require(err<=0.05 && fraction>0 && fraction<1,"synthetic gate");
}
static void load(Case& a,int layer) {
    for(string name:{"q","k","v"}) {
        ifstream f("tensors/"+name+to_string(layer),ios::binary|ios::ate);
        bool query=name=="q";
        require(f && f.tellg()==(query?2*4096:16384*512)*4,"capture size");
        f.seekg(query && a.s==16384?4096*4:0);
        Vec x(query?4096:a.s*512);
        require(bool(f.read(reinterpret_cast<char*>(x.data()),x.size()*4)),"capture read");
        auto& y=query?a.q:name=="k"?a.k:a.v;
        int n=query?1:a.s;
        for(size_t i=0;i<x.size();i++) {
            require(isfinite(x[i]),"nonfinite capture");
            size_t h=(i/256)%(query?16:2), t=i/(query?4096:512);
            y[(h*n+t)*256+i%256]=bf(x[i]);
        }
    }
}
template<class F> static double time_us(F call) {
    sync_gpu();
    auto start=chrono::steady_clock::now();
    for(int i=0;i<32;i++) call();
    sync_gpu();
    return chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/32;
}
static void replay(py::object tc,int n,int layer) {
    Case a(1,16,2,n,256);
    load(a,layer);
    auto oracle=a.oracle();
    auto s=make_session(tc,a,false);
    s.attr("seed_prefill")(piece(tc,a,a.k,0,n),piece(tc,a,a.v,0,n));
    auto q=upload(tc,a.q,1,16,256,0,1);
    auto decode=s.attr("decode");
    unique_ptr<Dense,decltype(&destroy_dense)> dense(
        create_dense(n,a.q.data(),a.k.data(),a.v.data()),destroy_dense);
    auto full=[&]{run_dense(dense.get());};
    auto apa=[&]{decode(q);};
    for(int j=0;j<12;j++){full();apa();}
    sync_gpu();
    auto base_error=rel(read_dense(dense.get()),oracle);
    auto out=download<uint16_t>(decode(q),4096);
    auto err=rel(floats(out),oracle);
    auto diag=s.attr("_decode")(q,"diagnostics"_a=true);
    require(download<uint16_t>(diag.attr("__getitem__")(0),4096)==out,"diagnostic bytes");
    auto frac=mask_fraction(diag,a);
    diag=py::none();
    cout<<n<<','<<layer<<','<<err<<','<<base_error<<','<<frac<<flush;
    require(err<=0.05 && base_error<=0.05,"layer accuracy gate");
    vector<double> ta,tb;
    ofstream raw("pairs.csv",ios::app);
    for(int i=0;i<12;i++) {
        if(i%2==0){ta.push_back(time_us(apa));tb.push_back(time_us(full));}
        else {tb.push_back(time_us(full));ta.push_back(time_us(apa));}
        raw<<n<<','<<layer<<','<<i<<','<<ta.back()<<','<<tb.back()<<'\n';
    }
    auto median=[](auto t){sort(t.begin(),t.end());return (t[5]+t[6])/2;};
    cout<<','<<median(ta)<<','<<median(tb)<<endl;
}
int main(int argc,char** argv) {
    py::scoped_interpreter env{};
    try {
        require(argc==2,"base | test | replay");
        string mode=argv[1];
        auto tc=py::module_::import("tensor_cuda");
        if(mode=="base") synthetic(tc,128,true);
        else if(mode=="test") {
            synthetic(tc,128,false);
            synthetic(tc,256,false);
        } else if(mode=="replay") {
            cout<<setprecision(9)<<"rows,layer,rel_l2,dense_rel_l2,refine,apa_us,dense_us"<<endl;
            for(int n:{2048,16384}) for(int i=0;i<10;i++) replay(tc,n,i);
        } else throw runtime_error("unknown mode");
        sync_gpu();
    } catch(const exception& e) {cerr<<e.what()<<endl;return 1;}
}
