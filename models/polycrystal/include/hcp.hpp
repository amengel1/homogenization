#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <vector>

static_assert(EIGEN_VERSION_AT_LEAST(3,4,0), "HCP requires Eigen 3.4 or newer");

// Inside hcp, use Mandel order 11 22 33 12 13 23. L is stiffness,
// reserving C for stress covariance as in Das and Ponte Castañeda.
namespace hcp {
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using V6 = Eigen::Matrix<double,6,1>;
using M6 = Eigen::Matrix<double,6,6>;
using M63 = Eigen::Matrix<double,6,3>;
const double root2 = std::sqrt(2.0);
const double pi = std::acos(-1.0);


void require(bool ok, const char* message);
M6 inverseSPD(const M6&);
M6 boundaryScale();
V6 mandel(const M3&);
M3 tensor(const V6&);
M6 mandelRotation(const M3&);

struct Crystal { M6 S, dSdT; };

Crystal crystal(int metal, double K);

struct Phase {
    double c;     // c^(r), the volume fraction
    M6 S, dSdT;   // elastic compliance, already in the sample frame
    M6 B, T;      // B_0^(r) and the helper T = (S^(r) - S_tilde) B
};

Phase rotate(const Crystal&, double fraction, const M3&);
struct Direction { V3 xi; double weight; };
using Rule = std::vector<Direction>;

Rule ellipsoid(V3 axes, const M3& frame, int order);
M6 kernel(const M6& stiffness, const V3& normal);

struct Medium {
    std::vector<Phase> phases;
    Rule directions;
    M6 S, L, Q;    // S_tilde, its inverse, and Q_tilde_0
    int iterations;
    double residual;
};

Medium homogenize(std::vector<Phase>, Rule);
// Borrows a named Medium. Keep it alive, unmoved and unchanged for
// the lifetime of the sensitivity and any copies of it.
struct Sensitivity {
    const Medium& m;
    std::vector<M6> deltaQ;
    explicit Sensitivity(const Medium&);
    Sensitivity(Medium&&) = delete;
    Sensitivity(const Medium&&) = delete;
    M6 complianceSlope() const;
    M6 momentSource(const V6& sigmaBar) const;
private:
    M6 phaseSum(const M6&) const;
    M6 angularSum(const M6&) const;
    M6 solve(const M6& source, bool adjoint) const;
};

int stateSize(const double* props, int count);
Medium prepare(const double* props, int count, double K);

struct Response {
    V6 stress, dStressdT;
    M6 tangent;
    double energy;
    std::vector<double> state;
};

// Reuse for many engineering strains at one exact card and temperature.
// Sensitivity borrows our own medium. Never move the referent.
class Prepared {
public:
    Prepared(const double* props, int count, double K);
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;
    Response apply(const V6& engineering) const;
    std::size_t storageBytes() const;  // owned object and vector capacities
private:
    const int width, mode;
    Medium m;
    Sensitivity derivative;
    const M6 slope;
};

Response update(const double* props, int count, int nstate, double K, const V6& engineering);
} // namespace hcp
