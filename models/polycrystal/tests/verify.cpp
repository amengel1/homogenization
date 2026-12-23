#include "hcp.hpp"
#include <future>
#include <type_traits>
#include <string>
#include <iostream>
#include <iomanip>
using namespace hcp;

static_assert(std::is_constructible_v<Sensitivity, Medium&>);
static_assert(std::is_constructible_v<Sensitivity, const Medium&>);
static_assert(!std::is_constructible_v<Sensitivity, Medium&&>);
static_assert(!std::is_constructible_v<Sensitivity, const Medium&&>);

// Prepared::derivative must always refer to its own medium.
static_assert(!std::is_copy_constructible_v<Prepared>);
static_assert(!std::is_copy_assignable_v<Prepared>);
static_assert(!std::is_move_constructible_v<Prepared>);
static_assert(!std::is_move_assignable_v<Prepared>);

void check(const char* label, double error, double tol) {
    std::cout << std::scientific << std::setprecision(3) << error << "   " << label << std::endl;
    require(error<tol,"Verification failed");
}

std::vector<Phase> specimen() {
    Crystal ti=crystal(1,815);
    return {rotate(ti,0.2,M3::Identity()),
            rotate(ti,0.5,Eigen::AngleAxisd(0.92,V3(2,1,0).normalized()).toRotationMatrix()),
            rotate(ti,0.3,Eigen::AngleAxisd(1.27,V3(0,1,1).normalized()).toRotationMatrix())};
}

void sphere() {
    // Isotropic Eshelby eigenvalues on hydrostatic and deviatoric strains.
    double nu=.29, G=40000, K=2*G*(1+nu)/(3*(1-2*nu));
    V6 i; i << 1,1,1,0,0,0;
    M6 J=i*i.transpose()/3, P=M6::Identity()-J;
    M6 L=3*K*J+2*G*P;
    M6 Eshelby=(1+nu)/(3*(1-nu))*J+(8-10*nu)/(15*(1-nu))*P;
    M6 exact=L*(M6::Identity()-Eshelby);
    M6 integral=M6::Zero();
    for (const auto& d:ellipsoid(V3::Ones(),M3::Identity(),14))
        integral+=d.weight*kernel(L,d.xi);
    check("sphere Q vs isotropic Eshelby",(integral-exact).norm()/exact.norm(),2.e-12);
}

void laminate() {
    // Exact independent solution. Parallel strains e_p and transverse
    // tractions s_n are continuous. Solve S_pp s_p = e_p - S_pn s_n.
    // The resulting average strain and stress must obey the SC law.
    const int p[]={0,1,3}, n[]={2,4,5};
    auto layers=specimen();
    Medium flat=homogenize(layers,ellipsoid(V3(1,1,0),M3::Identity(),10));
    double error=0;
    for (int j=0; j<6; ++j) {
        V3 ep=V3::Zero(), sn=V3::Zero();
        if (j<3) ep(j)=.001; else sn(j-3)=100;
        V6 s=V6::Zero(), e=V6::Zero();
        std::vector<V6> local;
        for (const auto& r:layers) {
            M3 Spp,Spn;
            for(int a=0;a<3;++a) for(int b=0;b<3;++b) {
                Spp(a,b)=r.S(p[a],p[b]);
                Spn(a,b)=r.S(p[a],n[b]);
            }
            V3 sp=Spp.llt().solve(ep-Spn*sn);
            V6 sr;
            for(int a=0;a<3;++a){ sr(p[a])=sp(a); sr(n[a])=sn(a); }
            local.push_back(sr);
            s+=r.c*sr;
            e+=r.c*r.S*sr;
        }
        error=std::max(error,(flat.L*e-s).norm()/s.norm());
        for(int i=0;i<3;++i)
            error=std::max(error,(flat.phases[i].B*s-local[i]).norm()/s.norm());
        M6 Y=Sensitivity(flat).momentSource(s);
        error=std::max(error,(Y-s*s.transpose()).norm()/s.squaredNorm());
    }
    check("exact laminate, 6 loads, macro and phase stresses and zero covariance",error,2.e-11);
    double last=1;
    for (double h:{0.1,0.01,0.001,0.0001}) {
        Medium thin=homogenize(layers,ellipsoid(V3(1,1,h),M3::Identity(),10));
        double err=(thin.L-flat.L).norm()/flat.L.norm();
        std::cout << "  thickness " << h << "  relative stiffness error " << err << "\n";
        require(err<last,"Missing convergence to laminate");
        last=err;
    }
    check("thin finite ellipsoid vs exact laminate",last,4.e-5);
}

void perturbPhase(const Medium& m,int phase,const V6& s) {
    M6 Y=Sensitivity(m).momentSource(s);
    // Test all independent entries of Eq. (41), holding s fixed.
    // For i != j, perturb both mirrored entries by half the scalar step.
    M6 prediction=m.phases[phase].B*Y*m.phases[phase].B.transpose();
    M6 fd;
    double h=2.e-10;
    for(int i=0;i<6;++i) for(int j=i;j<6;++j) {
        M6 perturb=M6::Zero();
        perturb(i,j)+=h/2;
        perturb(j,i)+=h/2;
        auto plus=m.phases, minus=m.phases;
        plus[phase].S+=perturb;
        minus[phase].S-=perturb;
        M6 difference=homogenize(plus,m.directions).S-homogenize(minus,m.directions).S;
        fd(i,j)=fd(j,i)=s.dot(difference*s)/(2*h*m.phases[phase].c);
    }
    check("Eq. 41 vs full SC centered differences, 21 entries",
          (fd-prediction).norm()/prediction.norm(),3.e-8);
}

void generalShape() {
    M3 U=Eigen::AngleAxisd(0.73,V3(1,2,3).normalized()).toRotationMatrix();
    V3 a(2,1,.5);
    auto phases=specimen();
    Medium m=homogenize(phases,ellipsoid(a,U,12));
    Medium fine=homogenize(phases,ellipsoid(a,U,20));
    check("triaxial stiffness, orders 12 vs 20",(m.L-fine.L).norm()/fine.L.norm(),2.e-8);

    // Direct evaluation of the original Das weight in the sample frame.
    // This catches interchanging the axes with their reciprocals.
    M3 Z=U*a.asDiagonal()*U.transpose();
    M6 direct=M6::Zero();
    for(const auto& d:ellipsoid(V3::Ones(),M3::Identity(),32))
        direct+=d.weight*Z.determinant()/std::pow((Z*d.xi).norm(),3)*kernel(m.L,d.xi);
    check("mapped Q vs direct Das integral",(m.Q-direct).norm()/m.Q.norm(),1.e-7);

    M6 R=mandelRotation(U);
    for (auto& r:phases) r.S=R*r.S*R.transpose();
    Medium turned=homogenize(phases,ellipsoid(7*a,U*U,12));
    check("rotate all grains and shape, scale axes",(turned.L-R*m.L*R.transpose()).norm()/m.L.norm(),2.e-11);

    V6 s; s << 100,-42,27,51,-8,34;
    M6 Y=Sensitivity(m).momentSource(s);
    double power=0;
    V6 mean=V6::Zero(),strain=V6::Zero();
    for(const auto& r:m.phases) {
        M6 second=r.B*Y*r.B.transpose();
        power+=r.c*(r.S*second).trace();
        mean+=r.c*r.B*s;
        strain+=r.c*r.S*r.B*s;
    }
    check("stress average",(mean-s).norm()/s.norm(),2.e-12);
    check("strain average",(strain-m.S*s).norm()/(m.S*s).norm(),2.e-12);
    check("energy identity including fluctuations",std::abs(power/s.dot(m.S*s)-1),3.e-12);

    perturbPhase(m,0,s);
    // Additional independent perturbations exercise distinct weights and shapes.
    perturbPhase(homogenize(specimen(),ellipsoid(V3::Ones(),U,12)),1,s);
    perturbPhase(homogenize(specimen(),ellipsoid(V3(2,1,0),U,12)),2,s);
}

void sensitivityFailure() {
    // Deliberately break contraction. With Q=0 and T=I the single normal
    // kernel preserves the 11 source, so each iteration adds it again.
    Medium m=homogenize(specimen(),ellipsoid(V3(1,1,0),M3::Identity(),12));
    m.L.setIdentity();
    m.Q.setZero();
    for (auto& phase:m.phases) phase.T.setIdentity();
    try {
        Sensitivity(m).momentSource(V6::Unit(0));
    } catch (const std::overflow_error&) {
        throw;
    } catch (const std::runtime_error& error) {
        require(std::string(error.what())=="SC sensitivity did not converge",
                "Unexpected sensitivity error");
        std::cout << "PASS nonconvergence remains fatal\n";
        return;
    }
    throw std::runtime_error("Noncontracting sensitivity was accepted");
}

void preparedTrials() {
    V6 e;
    e << .001,-.0001,-.0002,.0012,.0004,-.0005;
    for (int mode : {0,1,2}) {
        double card[] = {1,12,double(mode), 1,1,.2, 1,2,-1,3,
                         5,1,0,0,0, 3,1,0,1,0, 2,1,1,0,0};
        int count=std::size(card);
        Prepared cold(card,count,298), hot(card,count,773);
        const auto a=update(card,count,stateSize(card,count),298,e);
        const auto b=update(card,count,stateSize(card,count),773,-e);
        // A failed response must leave the shared operator reusable.
        try {
            cold.apply(1.e200*V6::Unit(0));
            throw std::runtime_error("Unrepresentable load accepted");
        } catch (const std::overflow_error&) {
            // The next calls compare against the pre-failure result.
        }
        card[0]=2;
        Prepared zr(card,count,298);
        const auto c=update(card,count,stateSize(card,count),298,e);
        auto exercise = [&]() {
            auto same=[](const Response& x,const Response& y) {
                require(x.stress==y.stress && x.tangent==y.tangent && x.energy==y.energy &&
                        x.dStressdT==y.dStressdT && x.state==y.state,"Prepared response changed");
            };
            same(cold.apply(e),a);
            same(zr.apply(e),c);
            same(hot.apply(-e),b);
            same(cold.apply(e),a);
        };
        auto worker=std::async(std::launch::async,exercise);
        exercise();
        worker.get();
    }
    std::cout << "PASS prepared vs direct across cards, temperatures and threads\n";
}

int main() {
    sensitivityFailure();
    preparedTrials();
    sphere();
    laminate();
    generalShape();
    std::cout << "All C++ checks passed.\n";
}
