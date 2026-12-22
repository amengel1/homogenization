#include "homogenization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace {

using homogenization::Mandel;
constexpr std::array<std::size_t, 6> hostIndex{0, 1, 2, 5, 4, 3};
constexpr double shearScale = 0.7071067811865475244;
constexpr std::array<double, 6> scale{1.0, 1.0, 1.0, shearScale, shearScale, shearScale};
constexpr int propertyCount = 16;
constexpr int intrinsicIndex = 21;
constexpr int numericalIndex = 22;
constexpr int stateCount = 23;
static_assert(intrinsicIndex == homogenization::historySize);

homogenization::Phase phaseFromProperties(const double* p)
{
    return {p[0], p[1], p[2], p[3], p[4], p[5], p[6] == 1.0};
}

Mandel strainInMandel(const double* strain)
{
    Mandel result{};
    for (std::size_t j = 0; j < result.size(); ++j)
        result[j] = scale[j] * strain[hostIndex[j]];
    return result;
}

} // namespace

// C14 and the Abaqus small-displacement contract. The Fortran wrapper handles the
// native UMAT ABI. The C bridge receives plain typed arrays with Fortran column order.
extern "C" void hsw_umat_update(
    double* stress, double* statev, double* ddsdde, double* sse, double* spd, double* scd,
    double* rpl, double* ddsddt, double* drplde, double* drpldt,
    const double* stran, const double* dstran, const double* time, double dtime,
    double temp, double dtemp, int ndi, int nshr, int ntens, int nstatv,
    const double* props, int nprops, double* pnewdt, int jacobianOnly, int largeDisplacement) noexcept
{
    const auto requestCutback = [&] { *pnewdt = std::min(*pnewdt, 0.5); };
    try {
        if (ndi != 3 || nshr != 3 || ntens != 6 || nstatv < stateCount
            || nprops != propertyCount || largeDisplacement != 0) {
            requestCutback();
            return;
        }
        const auto validLock = [](double flag) { return flag == 0.0 || flag == 1.0; };
        if (!validLock(props[8]) || !validLock(props[15])) {
            requestCutback();
            return;
        }
        const homogenization::Material material({phaseFromProperties(props + 2), phaseFromProperties(props + 9),
                                                 props[0], props[1]});
        auto old = material.virgin();
        std::copy_n(statev, old.history.size(), old.history.begin());
        old.controls = {strainInMandel(stran), temp};
        old.time = time[1];
        old.intrinsicEnergy = statev[intrinsicIndex];
        old.numericalEnergy = statev[numericalIndex];

        // An explicit initialization/perturbation or zero-time call requests only
        // stiffness. With positive physical time, zero DSTRAN is a valid load hold.
        const bool query = jacobianOnly != 0 || dtime == 0.0;
        auto end = old.controls;
        if (!query) {
            double totalStrain[6];
            for (std::size_t j = 0; j < end.strain.size(); ++j)
                totalStrain[j] = stran[j] + dstran[j];
            end = {strainInMandel(totalStrain), temp + dtemp};
        }
        const auto result = material.step(old, end, query ? 0.0 : dtime);
        if (!result) {
            requestCutback();
            return;
        }
        // E_M=L E_U and sigma_U=L^T Sigma_M preserve stress power.
        // DDSDDE is L^T C L, with its first index contiguous in Abaqus.
        for (std::size_t i = 0; i < end.strain.size(); ++i)
            for (std::size_t j = 0; j < end.strain.size(); ++j)
                ddsdde[hostIndex[i] + 6 * hostIndex[j]] = scale[i] * result.tangent[i][j] * scale[j];
        if (query)
            return;
        for (std::size_t i = 0; i < end.strain.size(); ++i) {
            stress[hostIndex[i]] = scale[i] * result.stress[i];
            ddsddt[hostIndex[i]] = scale[i] * result.tangent[i][6];
            drplde[i] = 0.0;
        }
        std::copy(result.candidate.history.begin(), result.candidate.history.end(), statev);
        statev[intrinsicIndex] = result.candidate.intrinsicEnergy;
        statev[numericalIndex] = result.candidate.numericalEnergy;
        *sse = result.elasticEnergy;
        *spd = 0.0;
        *scd = result.candidate.intrinsicEnergy;
        *rpl = 0.0;
        *drpldt = 0.0;
    } catch (...) {
        // Keep C++ exceptions from crossing the Fortran boundary. No host output
        // other than PNEWDT has been changed before the trial succeeds.
        requestCutback();
    }
}
