#include "reference.hpp"
using namespace std;

// Host model of the SPQ1 nibble layout and EB3 row selector (Project-Tensor,
// 2026). Controlled orthogonal rotation (identity) and fixed 16-level
// scalar codebook isolate the width, GQA and selection invariants. The GPU
// gate separately exercises the engine's actual QR/Lloyd-Max tables.
static double check(int d,int mutant) {
    Case a(2,16,2,517,d);
    a.fill();
    vector<uint8_t> packed(a.k.size()/2);
    Vec norms(a.k.size()/d);
    for (int t=0;t<int(norms.size());t++) {
        float n=0;
        for(int j=0;j<d;j++) n+=a.k[t*d+j]*a.k[t*d+j];
        norms[t]=sqrtf(n);
        for(int j=0;j<d;j++) {
            int code=clamp(int(roundf(7.5f+3.f*sqrtf(d)*a.k[t*d+j]/norms[t])),0,15);
            packed[(t*d+j)/2]|=code<<(4*(j%2));
        }
    }
    Vec y(a.q.size());
    int selected=0;
    for(int r=0;r<a.b*a.h;r++) {
        int base=((r/(a.h/a.kv))^(mutant==3))*a.s;
        float prefix=-INFINITY;
        Vec scores(a.s);
        for(int t=0;t<a.s;t++) {
            float bulk=0,exact=0;
            for(int j=0;j<(mutant==1?d/2:d);j++) {
                int i=(base+t)*d+j;
                int c=(packed[i/2]>>(4*(j%2)))&15;
                bulk+=a.q[r*d+j]*(c-7.5f)/(3.f*sqrtf(d))*norms[base+t];
                exact+=a.q[r*d+j]*a.k[i];
            }
            float scale=(mutant==2?0.25f:1.f)/sqrtf(d);
            bulk*=scale;
            prefix=max(bulk,prefix);
            bool refine=bulk>=prefix-8.1f;
            selected+=refine;
            scores[t]=refine?exact*scale:bulk;
        }
        float m=*max_element(scores.begin(),scores.end()),den=0;
        for(int t=0;t<a.s;t++) {
            float w=expf(scores[t]-m);
            den+=w;
            for(int j=0;j<d;j++) y[r*d+j]+=w*a.v[(base+t)*d+j];
        }
        for(int j=0;j<d;j++) y[r*d+j]=bf(y[r*d+j]/den);
    }
    double e=rel(y,a.oracle());
    cout<<"D="<<d<<" mutant="<<mutant<<" refined="<<selected<<"/"<<a.b*a.h*a.s<<" rel_l2="<<e<<endl;
    if(!mutant) require(selected>0 && selected<a.b*a.h*a.s,"selector coverage");
    return e;
}
int main() {
    bool refused=false;
    try { Case bad(1,16,2,100,192); } catch(const invalid_argument&) { refused=true; }
    catch(const runtime_error&) { refused=true; }
    require(refused,"unsupported dimension");
    for(int d:{128,256}) require(check(d,0)<=0.05,"CPU baseline");
    int killed=0;
    for(int i:{1,2,3}) killed+=check(256,i)>0.05;
    cout<<"mutants killed "<<killed<<"/3"<<endl;
    require(killed>=3,"mutation gate");
}
