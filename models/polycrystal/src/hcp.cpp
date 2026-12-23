// HCP elasticity. Start with Prepared::apply, then read homogenize.
// Das & Ponte Castañeda (2021), Sec. 2.3, specialized to elastic phases.
#include "hcp.hpp"
#include <algorithm>
#include <iterator>
#include <utility>

namespace hcp {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Remove roundoff skew only where the exact result is symmetric.
// The concentration tensor B itself need not be symmetric!
M6 symmetric(const M6& A) { return 0.5*(A + A.transpose()); }

M6 inverseSPD(const M6& A) {
    Eigen::LLT<M6> factor(A);
    require(A.allFinite() && factor.info()==Eigen::Success, "Expected positive definite moduli");
    return symmetric(factor.solve(M6::Identity()));
}

// 1. Change representation at the UMAT boundary. Use 11,22,33,12,13,23.
// Multiplying by D converts engineering strain to Mandel strain.
// The SAME D converts Mandel stress back to physical stress components.
M6 boundaryScale() {
    M6 D = M6::Identity();
    D.diagonal().tail<3>().setConstant(1/root2);
    return D;
}

V6 mandel(const M3& A) {
    V6 v;
    v << A(0,0), A(1,1), A(2,2), root2*A(0,1), root2*A(0,2), root2*A(1,2);
    return v;
}

M3 tensor(const V6& v) {
    M3 A;
    A << v(0), v(3)/root2, v(4)/root2,
         v(3)/root2, v(1), v(5)/root2,
         v(4)/root2, v(5)/root2, v(2);
    return A;
}

// Qr is the active lattice-to-sample rotation Q^(r) in Das, Sec. 2.
// Column j tells us where the j-th unit Mandel tensor goes on rotation.
M6 mandelRotation(const M3& Qr) {
    M6 R;
    for (int j=0; j<6; ++j)
        R.col(j) = mandel(Qr * tensor(V6::Unit(j)) * Qr.transpose());
    return R;
}

// 2. Fisher & Renken (1964), Table IV, p. A487. Values printed as
// multiples of 10^12 dyn/cm^2. Here store integer thousandths of that
// unit, so 1624 means 162400 MPa. Only complete, unstarred rows.
// Use the measured c66 column. Recover c12 to enforce hexagonal symmetry.
// The last digit of the independently rounded c12 column can differ.
struct Row { double K, c11, c33, c44, c66, c13; };
constexpr Row titanium[] = {
    {4,1761,1905,508,446,683}, {23,1759,1905,508,446,682},
    {73,1749,1894,505,439,680}, {123,1726,1876,499,425,681},
    {173,1699,1857,490,405,684}, {223,1668,1837,481,384,687},
    {273,1639,1816,472,363,689}, {298,1624,1807,467,352,690},
    {323,1609,1795,462,342,691}, {373,1579,1774,453,323,694},
    {423,1551,1753,444,304,695}, {473,1522,1734,434,285,695},
    {523,1495,1715,424,267,692}, {573,1468,1696,414,250,692},
    {623,1442,1678,403,234,691}, {673,1416,1661,392,219,690},
    {723,1392,1644,381,205,692}, {773,1368,1627,370,191,688},
    {823,1345,1610,359,178,688}, {873,1322,1593,348,166,688},
    {923,1299,1576,337,154,688}
};
constexpr Row zirconium[] = {
    {4,1554,1725,363,441,646}, {23,1553,1725,362,440,646},
    {73,1542,1716,358,432,648}, {123,1522,1702,351,418,648},
    {173,1495,1687,342,401,648}, {223,1470,1672,333,383,649},
    {273,1445,1655,324,363,651}, {298,1434,1648,320,353,653},
    {323,1420,1639,316,343,653}, {373,1396,1623,308,325,654},
    {423,1370,1607,301,307,654}, {473,1347,1591,295,290,654},
    {523,1323,1574,288,273,656}, {573,1301,1559,282,257,657},
    {623,1278,1543,276,243,658}, {673,1257,1526,270,229,659},
    {723,1235,1510,264,215,659}, {773,1214,1493,257,201,659},
    {823,1192,1476,251,188,659}, {873,1168,1460,245,175,659},
    {923,1147,1443,239,162,658}, {973,1127,1425,232,149,657},
    {1023,1108,1409,226,137,656}, {1073,1087,1393,220,125,656}
};
constexpr Row hafnium[] = {
    {4,1901,2044,600,578,655}, {23,1900,2043,599,578,655},
    {73,1891,2035,595,572,658}, {123,1875,2022,588,562,659},
    {173,1859,2008,579,551,660}, {223,1842,1993,571,539,661},
    {273,1822,1977,562,526,661}, {298,1811,1969,557,520,661}
};

M6 stiffness(const Row& p) {
    M6 L = M6::Zero();
    const double c12 = p.c11 - 2*p.c66;
    L.topLeftCorner<3,3>() << p.c11,c12,p.c13, c12,p.c11,p.c13, p.c13,p.c13,p.c33;
    // 12 is shear in the basal plane. The other two shears involve c.
    L.diagonal().tail<3>() << 2*p.c66, 2*p.c44, 2*p.c44;
    return 100*L;
}

Crystal crystal(int metal, double K) {
    const Row* table = nullptr;
    int size = 0;
    switch (metal) {
        case 1: table=titanium;  size=std::size(titanium); break;
        case 2: table=zirconium; size=std::size(zirconium); break;
        case 3: table=hafnium;   size=std::size(hafnium); break;
        default: throw std::runtime_error("Use 1=Ti, 2=Zr or 3=Hf");
    }
    require(K>=table[0].K && K<=table[size-1].K, "Kelvin temperature outside complete table");
    // At a knot choose the right slope, except at the upper endpoint.
    int i = 0;
    while (i+2<size && K>=table[i+1].K) ++i;
    const Row& a=table[i];
    const Row& b=table[i+1];
    M6 slope = (stiffness(b)-stiffness(a))/(b.K-a.K);
    M6 S = inverseSPD(stiffness(a)+(K-a.K)*slope);
    return {S, -S*slope*S};  // Differentiate S L = I.
}

Phase rotate(const Crystal& material, double c, const M3& Qr) {
    M6 R = mandelRotation(Qr);
    return {c, symmetric(R*material.S*R.transpose()),
            symmetric(R*material.dSdT*R.transpose()), M6::Zero(), M6::Zero()};
}

// 3. Quadrature for Das Eq. (37). After a change of variable we need
// uniform solid angle in u, with xi parallel to Z^{-1} u.
// Split the angles near zero for thin shapes. Each panel uses n-point
// Gauss-Legendre quadrature. Its nodes come from the Jacobi matrix.
struct Node { double angle, weight; };
std::vector<Node> angleRule(int n, double ratio) {
    require(n>=4 && n<=32, "Quadrature order must be 4 to 32");
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(n,n);
    for (int i=1; i<n; ++i) J(i-1,i)=J(i,i-1)=i/std::sqrt(4.0*i*i-1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> rule(J);
    require(rule.info()==Eigen::Success, "Quadrature construction failed");
    std::vector<Node> result;
    double left=0, right=ratio>=0.5 ? pi/2 : ratio;
    while (left<pi/2) {
        for (int i=0; i<n; ++i) {
            double x = rule.eigenvalues()(i);
            double v = rule.eigenvectors()(0,i);
            result.push_back({left+0.5*(right-left)*(1+x), (right-left)*v*v});
        }
        left=right;
        right=std::min(pi/2, 3*right);
    }
    return result;
}

Rule ellipsoid(V3 axes, const M3& frame, int n) {
    // frame columns are the physical shape axes, independent of Q^(r).
    // A single zero semiaxis explicitly requests the laminate limit.
    require(axes.allFinite() && axes.minCoeff()>=0, "Invalid axes");
    int index[3]={0,1,2};
    std::sort(index,index+3,[&](int i,int j){return axes(i)>axes(j);});
    V3 a;
    M3 U;
    for (int j=0; j<3; ++j) {
        a(j)=axes(index[j]);
        U.col(j)=frame.col(index[j]);
    }
    require(a(1)>0, "At least two positive semiaxes required");
    if (a(2)==0) return {{U.col(2),1.0}};
    a /= a(0);
    require(a(2)>=1.e-6, "Aspect ratio exceeds 1e6. For a laminate use one zero axis.");
    auto elevation = angleRule(n,a(2));
    auto azimuth = angleRule(n,a(1));
    Rule rule;
    rule.reserve(4*elevation.size()*azimuth.size());
    double sum=0;
    // Cover the upper hemisphere. The integrand is even under xi -> -xi.
    for (auto t:elevation) for (auto p:azimuth) {
        for (int sx:{-1,1}) for (int sy:{-1,1}) {
            V3 u(sx*std::cos(t.angle)*std::cos(p.angle),
                 sy*std::cos(t.angle)*std::sin(p.angle),std::sin(t.angle));
            V3 xi = U * u.cwiseQuotient(a).normalized();
            double weight = t.weight*p.weight*std::cos(t.angle);
            rule.push_back({xi, weight});
            sum += weight;
        }
    }
    for (auto& d:rule) d.weight/=sum;  // integrate a constant exactly
    return rule;
}

// Map a vector v to Mandel(sym(v outer xi)). Its transpose maps stress
// to traction, so N^T L N is exactly the 3 x 3 acoustic tensor K_tilde.
M63 normalMap(const V3& xi) {
    M63 N;
    for (int j=0; j<3; ++j) {
        M3 A = V3::Unit(j)*xi.transpose();
        N.col(j) = mandel(0.5*(A+A.transpose()));
    }
    return N;
}

M6 kernel(const M6& L, const V3& xi) {
    M63 N = normalMap(xi);
    M3 K = N.transpose()*L*N;
    Eigen::LLT<M3> chol(K);
    require(chol.info()==Eigen::Success, "Singular acoustic tensor");
    // H_tilde = N K^{-1} N^T. Solve for the product instead of forming K^{-1}.
    return symmetric(L - (L*N)*chol.solve(N.transpose()*L));
}

// 4. Self-consistency. For elasticity replace M_0^(r) by S^(r) and
// M_tilde_0 by S_tilde. There is no strain-rate polarization.
// This version of Eq. (36) never inverts Q. It works for laminates too.
Medium homogenize(std::vector<Phase> phases, Rule directions) {
    M6 S = M6::Zero();
    for (const auto& r:phases) S += r.c*r.S;  // uniform-stress starting guess
    for (int k=1; k<=100; ++k) {
        M6 L = inverseSPD(S);
        M6 Q = M6::Zero();
        for (const auto& d:directions) Q += d.weight*kernel(L,d.xi);

        M6 F = M6::Zero();
        for (auto& r:phases) {
            M6 difference = r.S-S;
            M6 A = M6::Identity()+Q*difference;
            r.B = A.partialPivLu().solve(M6::Identity()); // Eq. (39)
            r.T = symmetric(difference*r.B);
            F += r.c*r.T;   // weighted compliance mismatch
        }
        double error=F.norm()/S.norm();
        require(std::isfinite(error), "Nonfinite SC residual");
        if (error<2.e-13)
            return {std::move(phases),std::move(directions),S,L,Q,k,error};

        // Sum c B = I - Q F. The update is (sum c S_r B_r)(sum c B_r)^-1.
        M6 averageB = M6::Identity()-Q*F;
        S = symmetric(S+F*averageB.inverse());
    }
    throw std::runtime_error("SC iteration did not converge");
}

// 5. Differentiate the converged SC equation, including the change in Q.
// See the guide for the derivation. The two operations below are each
// self-adjoint, so switching their order gives the adjoint calculation.
Sensitivity::Sensitivity(const Medium& medium) : m(medium) {
    deltaQ.reserve(m.directions.size());
    for (const auto& d:m.directions)
        deltaQ.push_back(kernel(m.L,d.xi)-m.Q);
}

M6 Sensitivity::phaseSum(const M6& X) const {
    M6 sum=M6::Zero();
    for (const auto& r:m.phases) sum += r.c*r.T*X*r.T;
    return symmetric(sum);
}

M6 Sensitivity::angularSum(const M6& X) const {
    M6 sum=M6::Zero();
    for (std::size_t i=0; i<deltaQ.size(); ++i)
        sum += m.directions[i].weight*deltaQ[i]*X*deltaQ[i];
    return symmetric(sum);
}

M6 Sensitivity::solve(const M6& source, bool adjoint) const {
    M6 X=source;
    for (int k=0; k<100; ++k) {
        M6 correction = adjoint ? angularSum(phaseSum(X))
                                : phaseSum(angularSum(X));
        M6 next=source+correction;
        require(next.allFinite(), "Nonfinite SC derivative");
        double norm=next.norm();
        require(std::isfinite(norm), "SC derivative norm exceeds range");
        if ((next-X).norm()<=2.e-13*norm) return next;
        X=next;
    }
    throw std::runtime_error("SC sensitivity did not converge");
}

M6 Sensitivity::complianceSlope() const {
    // All grains change stiffness when temperature changes.
    M6 source=M6::Zero();
    for (const auto& r:m.phases) source += r.c*r.B.transpose()*r.dSdT*r.B;
    return solve(symmetric(source),false);
}

M6 Sensitivity::momentSource(const V6& sigmaBar) const {
    // Eq. (41) differentiates a scalar at FIXED macroscopic stress.
    // One adjoint solve gives the source Y for every orientation.
    // The convergence norm squares entries of a quadratic source. Keep
    // fourth powers in range for extreme loads by solving at unit scale.
    // Linearity in the source lets us restore both stress factors afterward.
    require(sigmaBar.allFinite(), "Nonfinite macroscopic stress");
    double scale=sigmaBar.cwiseAbs().maxCoeff();
    if (scale>1.e70 || (scale>0 && scale<1.e-70)) {
        V6 unit=sigmaBar/scale;
        M6 Y=solve(unit*unit.transpose(),true);
        Y*=scale;
        Y*=scale;
        if (!Y.allFinite())
            throw std::overflow_error("Stress moment exceeds binary64 range");
        return Y;
    }
    return solve(sigmaBar*sigmaBar.transpose(),true);
}

Prepared::Prepared(const double* props, int count, double K)
    : width(stateSize(props,count)), mode(static_cast<int>(props[2])),
      m(prepare(props,count,K)), derivative(m), slope(derivative.complianceSlope()) {
    // Once the temperature slope is known, only Eq. (41) needs angular data.
    if (mode!=1) {
        Rule().swap(m.directions);
        std::vector<M6>().swap(derivative.deltaQ);
    }
    if (mode==2) std::vector<Phase>().swap(m.phases);
}

std::size_t Prepared::storageBytes() const {
    return sizeof(*this) + m.phases.capacity()*sizeof(Phase)
         + m.directions.capacity()*sizeof(Direction) + derivative.deltaQ.capacity()*sizeof(M6);
}

Response Prepared::apply(const V6& engineering) const {
    require(engineering.allFinite(), "Nonfinite strain");
    // 7. Use the end mechanical strain and current stiffness. This also
    // handles a temperature change at fixed strain. No thermal expansion.
    M6 D=boundaryScale();
    V6 epsilonBar=D*engineering;
    V6 sigmaBar=m.L*epsilonBar;
    Response result;
    result.stress=D*sigmaBar;
    result.tangent=D*m.L*D;
    result.dStressdT=-D*m.L*slope*sigmaBar;
    result.energy=0.5*epsilonBar.dot(sigmaBar);
    result.state.reserve(width);

    // 8. Store physical stress components, even for shear. For raw second
    // moments convert BOTH indices, then pack the upper triangle by rows.
    M6 Y=M6::Zero();
    if (!sigmaBar.allFinite() || !std::isfinite(result.energy))
        throw std::overflow_error("Elastic load exceeds binary64 range");
    if (mode==1) Y=derivative.momentSource(sigmaBar);
    for (const auto& r:m.phases) {
        V6 mean=D*r.B*sigmaBar;                         // Eq. (38)
        for (int i=0; i<6; ++i) result.state.push_back(mean(i));
        if (mode==1) {
            M6 second=D*r.B*Y*r.B.transpose()*D;        // Eq. (41)
            for (int i=0; i<6; ++i)
                for (int j=i; j<6; ++j) result.state.push_back(second(i,j));
        }
    }
    bool finiteState=std::all_of(result.state.begin(),result.state.end(),
                                 [](double x){return std::isfinite(x);});
    if (!result.stress.allFinite() || !result.tangent.allFinite() ||
        !result.dStressdT.allFinite() || !finiteState)
        throw std::overflow_error("Nonfinite elastic response");
    return result;
}

Response update(const double* props, int count, int nstate, double K, const V6& engineering) {
    require(stateSize(props,count)==nstate, "Incorrect DEPVAR count");
    return Prepared(props,count,K).apply(engineering);
}
} // namespace hcp
