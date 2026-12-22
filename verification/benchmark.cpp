// Build normally for HCP1A. For the untouched Step 1 comparison append this
// driver to an unpacked hcp.cpp in scratch and compile with -DSTEP1.
#ifndef STEP1
#include "hcp.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

using namespace hcp;
using Clock = std::chrono::steady_clock;
volatile double sink;

template<class F>
void measure(int n, double z, int mode, int state, const char* path, bool changing, F run) {
    std::vector<double> times;
    for (int i=-2; i<12; ++i) {
        double K = changing && i%2 ? 773 : 298;
        auto start=Clock::now();
        sink=run(K);
        if (i>=0) times.push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count());
    }
    std::sort(times.begin(),times.end());
#ifdef STEP1
    std::cout << "original,";
#else
    std::cout << "integrated,";
#endif
    std::cout << n << ',' << z << ',' << mode << ',' << state*sizeof(double)
              << ',' << path << ',' << changing << ',' << times.front() << ','
              << (times[5]+times[6])/2 << ',' << times.back() << '\n';
}

int main() {
    std::cout << "version,N,z,mode,state_bytes,path,alternating,min_us,median_us,max_us\n";
    V6 strain;
    strain << .001,-.0002,-.0004,.0008,.0012,-.0006;
    for (int n : {3,50,500,2000}) {
        std::mt19937 rng(2021);
        std::normal_distribution<double> normal;
        std::vector<double> p{1,12,1,1,1,1,1,0,0,0};
        for(int i=0; i<n; ++i) {
            p.push_back(1.);
            for(int j=0; j<4; ++j) p.push_back(normal(rng));
        }
        for(double z : {1.,.2}) for(int mode : {0,1,2}) {
#ifdef STEP1
            if(mode==2) continue;
#endif
            p[5]=z;
            p[2]=mode;
            int width=n*(mode==0 ? 6 : mode==1 ? 27 : 0);
            for(bool alternating : {false,true}) {
                measure(n,z,mode,width,"direct",alternating,[&](double K) {
                    return update(p.data(),p.size(),width,K,strain).energy;
                });
#ifdef STEP1
                measure(n,z,mode,width,"medium",alternating,[&](double K) {
                    return prepare(p.data(),p.size(),K).L(0,0);
                });
#else
                measure(n,z,mode,width,"prepare",alternating,[&](double K) {
                    Prepared op(p.data(),p.size(),K);
                    return K;
                });
                Prepared cold(p.data(),p.size(),298), hot(p.data(),p.size(),773);
                if (!alternating)
                    std::cerr << n << ',' << z << ',' << mode << ',' << cold.storageBytes() << '\n';
                measure(n,z,mode,width,"reuse",alternating,[&](double K) {
                    return (K==298 ? cold : hot).apply(strain).energy;
                });
#endif
            }
        }
    }
}
