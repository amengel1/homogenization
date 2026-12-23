#include "hcp.hpp"
#include <limits>
#include <utility>

namespace hcp {
// 6. Translate the material card. PROPS(1:10) is a header followed by
// N groups [relative weight, qw, qx, qy, qz]. Quaternions are scalar-first.
int integer(double x, int low, int high) {
    require(x>=low && x<=high && x==std::floor(x), "Bad integer in material header");
    return static_cast<int>(x);
}

M3 rotation(const double* q) {
    Eigen::Quaterniond Q(q[0],q[1],q[2],q[3]);
    require(std::isfinite(Q.norm()) && Q.norm()>1.e-12, "Bad quaternion");
    return Q.normalized().toRotationMatrix();
}

int stateSize(const double* p, int count) {
    require(p && count>=15 && (count-10)%5==0, "Need 10 header constants plus 5 per orientation");
    int mode=integer(p[2],0,2);
    long long stride=mode==1 ? 27 : mode==0 ? 6 : 0;
    long long width=stride*((count-10)/5);
    require(width<=std::numeric_limits<int>::max(), "STATEV extent exceeds INTEGER range");
    return static_cast<int>(width);
}

Medium prepare(const double* p, int count, double K) {
    stateSize(p,count);
    int N=(count-10)/5;
    Crystal single=crystal(integer(p[0],1,3),K);
    int order=integer(p[1],4,32);
    Rule rule=ellipsoid(V3(p[3],p[4],p[5]),rotation(p+6),order);
    double total=0;
    for (int r=0; r<N; ++r) {
        double weight=p[10+5*r];
        require(weight>0,"Grain weights must be positive");
        total+=weight;
    }
    require(std::isfinite(total),"Invalid sum of weights");
    std::vector<Phase> phases;
    phases.reserve(N);
    for (int r=0; r<N; ++r) {
        const double* record = p+10+5*r;
        require(record[0]/total>0, "Orientation fraction underflow");
        phases.push_back(rotate(single,record[0]/total,rotation(record+1)));
    }
    return homogenize(std::move(phases),std::move(rule));
}

} // namespace hcp
