#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using Vec = std::vector<float>;
inline void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
inline float bf(float x) {
    uint32_t u;
    std::memcpy(&u,&x,4);
    u += 0x7fff + ((u >> 16) & 1);
    u &= 0xffff0000;
    std::memcpy(&x,&u,4);
    return x;
}

struct Case {
    int b,h,kv,s,d;
    Vec q,k,v;
    Case(int batch,int heads,int kh,int rows,int width)
        : b(batch),h(heads),kv(kh),s(rows),d(width) {
        require((d==128 || d==256) && kv>0 && h%kv==0 && h/kv>=2 &&
                h/kv<=8 && s>0 && b>0,"geometry");
        q.resize(b*h*d);
        k.resize(b*kv*s*d);
        v.resize(k.size());
    }
    void fill() {
        std::mt19937 rng(42+d);
        for (auto* x : {&q,&k,&v})
            for (float& f : *x) f=bf((int(rng()%4097)-2048)/1182.f);
        // Each group has a different prominent key. Only the upper
        // half of the head carries this deliberately large signal.
        for (int i=0;i<b*h;i++)
            for (int j=d/2;j<d;j++) q[i*d+j]=bf(1.5f);
        for (int i=0;i<b*kv;i++)
            for (int j=d/2;j<d;j++) k[(i*s+(i+3)%s)*d+j]=bf(1.25f);
    }
    // Independent FP64 dense attention. Inputs are rounded to BF16
    // before either arm. Stable softmax (Milakov & Gimelshein, 2018,
    // conventional max-shift). No packing, chunking or GQA expansion.
    Vec oracle() const {
        Vec y(q.size());
        for (int r=0;r<b*h;r++) {
            int base=((r/h)*kv+(r%h)/(h/kv))*s*d;
            std::vector<double> a(s), z(d);
            for (int i=0;i<s;i++) {
                for (int j=0;j<d;j++) a[i]+=double(q[r*d+j])*k[base+i*d+j];
                a[i]/=std::sqrt(double(d));
            }
            double mx=*std::max_element(a.begin(),a.end()),sum=0;
            for (int i=0;i<s;i++) {
                double p=std::exp(a[i]-mx);
                sum+=p;
                for (int j=0;j<d;j++) z[j]+=p*v[base+i*d+j];
            }
            for (int j=0;j<d;j++) y[r*d+j]=float(z[j]/sum);
        }
        return y;
    }
};
inline double rel(const Vec& x,const Vec& y) {
    require(x.size()==y.size() && !x.empty(),"output shape");
    double err=0,norm=0;
    for(size_t j=0;j<x.size();j++) {
        double e=double(x[j])-y[j];
        err+=e*e;
        norm+=double(y[j])*y[j];
    }
    require(norm>0 && std::isfinite(err),"nonfinite or degenerate output");
    return std::sqrt(err/norm);
}
