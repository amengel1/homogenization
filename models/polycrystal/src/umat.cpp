#include "hcp.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>

// 9. Conventional 3D GNU Fortran UMAT entry, as used by Nautilus.
// Fortran matrices are column-major, which is also Eigen's default.
// Input arguments with no role in this small-strain model are unnamed.
using I32 = std::int32_t;
extern "C" void umat_(
    double* stress, double* statev, double* ddsdde, double* sse, double* spd,
    double* scd, double* rpl, double* ddsddt, double* drplde, double* drpldt,
    const double* stran, const double* dstran, const double* /*time*/,
    const double* dtime, const double* temp, const double* dtemp,
    const double* /*predef*/, const double* /*dpred*/, const char* /*cmname*/,
    const I32* ndi, const I32* nshr, const I32* ntens, const I32* nstatv,
    const double* props, const I32* nprops, const double* /*coords*/,
    const double* /*drot*/, double* pnewdt, const double* /*celent*/,
    const double* /*dfgrd0*/, const double* /*dfgrd1*/, const I32* /*noel*/,
    const I32* /*npt*/, const I32* /*layer*/, const I32* /*kspt*/,
    const I32* jstep, const I32* kinc, std::size_t nameLength) noexcept {
    using namespace hcp;
    try {
        require(nameLength==80 && *ndi==3 && *nshr==3 && *ntens==6, "Expected GNU 3D UMAT");
        require(jstep[2]==0, "Finite deformation is unsupported");
        require(*kinc>=0 && std::isfinite(*dtime) && *dtime>=0, "Bad increment or duration");
        require(stateSize(props,*nprops)==*nstatv && (!*nstatv || statev), "Incorrect DEPVAR count");
        require(std::isfinite(*temp) && std::isfinite(*dtemp), "Nonfinite temperature");
        // Explicit queries use the beginning state. Positive-time holds
        // and temperature-only trials still need the complete response.
        if (*kinc==0 || jstep[3]!=0 || *dtime==0) {
            Medium m=prepare(props,*nprops,*temp);
            M6 J=boundaryScale()*m.L*boundaryScale();
            require(J.allFinite(), "Nonfinite stiffness");
            std::copy_n(J.data(),36,ddsdde);
            return;
        }
        const Eigen::Map<const V6> start(stran), increment(dstran);
        V6 endStrain=start+increment;
        if (!endStrain.allFinite()) {
            require(start.allFinite() && increment.allFinite(), "Nonfinite strain input");
            throw std::overflow_error("End strain exceeds binary64 range");
        }
        Response out=update(props,*nprops,*nstatv,*temp+*dtemp,endStrain);

        // Commit only a completed response. STATEV is output, never history.
        std::copy(out.stress.data(),out.stress.data()+6,stress);
        std::copy(out.tangent.data(),out.tangent.data()+36,ddsdde);
        std::copy(out.dStressdT.data(),out.dStressdT.data()+6,ddsddt);
        if (*nstatv) std::copy(out.state.begin(),out.state.end(),statev);
        *sse=out.energy;
        *spd=*scd=*rpl=*drpldt=0.0;
        std::fill(drplde,drplde+6,0.0);
    } catch (const std::overflow_error& error) {
        // A smaller load increment may keep the response representable.
        std::fprintf(stderr,"HCP UMAT cutback: %s\n",error.what());
        *pnewdt=std::min(*pnewdt,0.5);
    } catch (const std::exception& error) {
        // Invalid data or a failed comparison medium require intervention.
        // Nautilus rejects nonpositive advice before reading any candidate.
        std::fprintf(stderr,"HCP UMAT failure: %s\n",error.what());
        *pnewdt=0.0;
    } catch (...) {
        *pnewdt=0.0;
    }
}
