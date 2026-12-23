#include "homogenization.hpp"
#include "reference_fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

using namespace homogenization;

extern "C" void hsw_umat_update(
    double*, double*, double*, double*, double*, double*, double*, double*, double*, double*,
    const double*, const double*, const double*, double, double, double, int, int, int, int,
    const double*, int, double*, int, int) noexcept;

namespace {

void require(bool condition, const char* error)
{
    if (!condition)
        throw std::runtime_error(error);
}

void require(const Result& result, const char* error)
{
    if (!result)
        throw std::runtime_error(std::string(error) + ": " + statusMessage(result.status));
}

void near(double actual, double expected, double absolute, const char* error, double relative = 0.0)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > absolute + relative * std::abs(expected)) {
        std::ostringstream message;
        message.precision(15);
        message << error << ": actual " << actual << ", expected " << expected;
        throw std::runtime_error(message.str());
    }
}

template<class A, class B>
void arrayNear(const A& actual, const B& expected, double absolute, const char* error, double relative = 0.0)
{
    for (std::size_t j = 0; j < std::size(actual); ++j)
        near(actual[j], expected[j], absolute, error, relative);
}

template<class A, class B>
double distance(const A& a, const B& b)
{
    double error = 0.0;
    for (std::size_t i = 0; i < std::size(a); ++i)
        error = std::hypot(error, a[i] - b[i]);
    return error;
}

Parameters sample()
{
    return {{100000, 50000, 12e-6, 84, 2e-4, 2.35, false},
            {172000, 82000, 4e-6, 115, 1.1e-4, 3.15, false}, .25, 300, "MPa", "s"};
}

Controls controls(const double (&y)[7], double referenceTemperature = 300.0)
{
    return {{y[0], y[1], y[2], y[3], y[4], y[5]}, referenceTemperature + y[6]};
}

double maximumStrainColumnError = 0.0;
double maximumTemperatureColumnError = 0.0;
double maximumStateColumnError = 0.0;
double maximumEnergyError = 0.0;

// Maximum absolute component error in the reported units, with scalar fields
// using the same helper as vectors.
template<class A, class B>
double maximumError(const A& actual, const B& expected)
{
    double error = 0.0;
    for (std::size_t j = 0; j < std::size(actual); ++j)
        error = std::max(error, std::abs(actual[j] - expected[j]));
    return error;
}

// Each perturbation is a fresh solve from the same committed record. Sweep three
// sizes to exercise both truncation and roundoff without using differences in the update.
template<class Advance>
void checkTangent(const Controls& end, const Result& center, double strainPerturbation, Advance advance)
{
    for (double multiplier : {0.5, 1.0, 2.0}) {
        for (std::size_t j = 0; j < controlSize; ++j) {
            const double h = multiplier * (j == strainSize ? 5e-4 : strainPerturbation);
            Controls positive = end, negative = end;
            if (j == strainSize) {
                positive.temperature += h;
                negative.temperature -= h;
            } else {
                positive.strain[j] += h;
                negative.strain[j] -= h;
            }
            const auto plus = advance(positive);
            const auto minus = advance(negative);
            require(plus, "positive finite difference");
            require(minus, "negative finite difference");
            double error = 0.0, scale = 0.0, stateError = 0.0, stateScale = 0.0;
            for (std::size_t i = 0; i < strainSize; ++i) {
                const double analytic = center.tangent[i][j];
                error = std::hypot(error, (plus.stress[i] - minus.stress[i]) / (2 * h) - analytic);
                scale = std::hypot(scale, analytic);
            }
            for (std::size_t i = 0; i < historySize; ++i) {
                const double analytic = center.stateSensitivity[i][j];
                const double fd = (plus.candidate.history[i] - minus.candidate.history[i]) / (2 * h);
                stateError = std::hypot(stateError, fd - analytic);
                stateScale = std::hypot(stateScale, analytic);
            }
            error /= std::max(scale, 1e-6);
            stateError /= std::max(stateScale, 1e-6);
            require(error < 1e-6 && stateError < 1e-6, "endpoint finite differences");
            auto& maximum = j == strainSize ? maximumTemperatureColumnError : maximumStrainColumnError;
            maximum = std::max(maximum, error);
            maximumStateColumnError = std::max(maximumStateColumnError, stateError);
        }
    }
}

using Tensor = std::array<std::array<double, 3>, 3>;
using Covariance = std::array<std::array<double, 6>, 6>;
constexpr double root2 = 1.414213562373095049;
constexpr double root6 = 2.449489742783178098;

Mandel rotate(const Mandel& original)
{
    // R is a fixed rigid rotation about a non-coordinate axis.
    const Tensor R{{{.36, -.8, .48}, {.48, .60, .64}, {-.8, 0, .60}}};
    const Tensor tensor{{{original[0], original[5]/root2, original[4]/root2},
                         {original[5]/root2, original[1], original[3]/root2},
                         {original[4]/root2, original[3]/root2, original[2]}}};
    Tensor rotated{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    rotated[i][j] += R[i][k] * tensor[k][l] * R[j][l];
    return {rotated[0][0], rotated[1][1], rotated[2][2],
            root2*rotated[1][2], root2*rotated[0][2], root2*rotated[0][1]};
}

History rotateHistory(const History& z)
{
    History rotated = z;
    for (const auto offset : {matrixMean, firstMatrixFluctuation, secondMatrixFluctuation, inclusionMean}) {
        const double a = z[offset] / root2, b = z[offset+1] / root6;
        const auto m = rotate({a + b, -a + b, -2*b, z[offset+2], z[offset+3], z[offset+4]});
        rotated[offset] = (m[0] - m[1]) / root2;
        rotated[offset+1] = (m[0] + m[1] - 2*m[2]) / root6;
        std::copy_n(m.begin()+3, 3, rotated.begin() + offset+2);
    }
    return rotated;
}

Covariance rotateCovariance(const double (&cov)[6][6])
{
    std::array<Mandel, 6> columns{};
    for (int j = 0; j < 6; ++j) {
        Mandel unit{};
        unit[j] = 1.0;
        columns[j] = rotate(unit);
    }
    Covariance rotated{};
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            for (int k = 0; k < 6; ++k)
                for (int l = 0; l < 6; ++l)
                    rotated[i][j] += columns[k][i] * cov[k][l] * columns[l][j];
    return rotated;
}

template<class Matrix>
void checkCovariance(const Matrix& cov, const PhaseOutput& phase)
{
    double trace = 0, pressure = 0;
    Covariance lower{};
    for (int i = 0; i < 6; ++i) {
        trace += cov[i][i];
        for (int j = 0; j < 6; ++j) {
            near(cov[i][j], cov[j][i], 3e-11, "Gram symmetry");
            if (i < 3 && j < 3)
                pressure += cov[i][j] / 9.0;
        }
        // These particular oracle snapshots have a positive-definite matrix covariance.
        for (int j = 0; j <= i; ++j) {
            double value = cov[i][j];
            for (int k = 0; k < j; ++k)
                value -= lower[i][k] * lower[j][k];
            if (i == j) {
                require(value > 0, "Gram positive definiteness");
                lower[i][j] = std::sqrt(value);
            } else {
                lower[i][j] = value / lower[j][j];
            }
        }
    }
    near(phase.meanNormalStressVariance, pressure, 1e-8, "Gram pressure contraction");
    near(phase.deviatoricStressVariance, trace - 3.0*pressure, 1e-8, "Gram deviatoric contraction");
}

void testReferencePath()
{
    const Material material(sample());
    auto old = material.virgin(), turned = material.virgin();
    double stressError = 0, phaseError = 0, stateError = 0, rmsError = 0, storageError = 0, powerError = 0;
    for (const auto& ref : reference::path) {
        const auto end = controls(ref.y);
        const auto trial = material.step(old, end, ref.dt);
        require(trial, "archived nonlinear path");
        arrayNear(trial.stress, ref.stress, 2e-8, "macrostress oracle");
        arrayNear(trial.candidate.history, ref.state, 2e-13, "all 21 history coordinates");
        stressError = std::max(stressError, maximumError(trial.stress, ref.stress));
        stateError = std::max(stateError, maximumError(trial.candidate.history, ref.state));
        for (int r = 0; r < 2; ++r) {
            arrayNear(trial.phase[r].meanStress, ref.phaseStress[r], 2e-8, "independent laminate phase means");
            near(trial.phase[r].rmsEquivalentStress, ref.Q[r], 2e-8, "phase RMS oracle");
            near(trial.phase[r].comparisonMobility, ref.mobility[r], 1e-14, "phase mobility oracle");
            phaseError = std::max(phaseError, maximumError(trial.phase[r].meanStress, ref.phaseStress[r]));
            rmsError = std::max(rmsError, std::abs(trial.phase[r].rmsEquivalentStress - ref.Q[r]));
        }
        near(trial.elasticEnergy, ref.energy, 5e-12, "elastic energy oracle");
        near(trial.intrinsicPower, ref.power, 5e-12, "intrinsic power oracle");
        storageError = std::max(storageError, std::abs(trial.elasticEnergy - ref.energy));
        powerError = std::max(powerError, std::abs(trial.intrinsicPower - ref.power));
        near(trial.candidate.numericalEnergy - old.numericalEnergy, ref.numericalRemainder, 5e-12,
             "quadratic elastic energy on increments");
        near(trial.candidate.intrinsicEnergy - old.intrinsicEnergy, ref.dt * trial.intrinsicPower,
             1e-15, "integrated intrinsic dissipation");
        maximumEnergyError = std::max(maximumEnergyError, std::abs(trial.energyBalanceError));
        near(trial.energyBalanceError, 0.0, 5e-12, "C13 elastic energy balance");
        for (std::size_t i = 0; i < strainSize; ++i) {
            arrayNear(trial.tangent[i], ref.tangent[i], 2e-7, "oracle C11 tangent", 1e-10);
            for (std::size_t j = 0; j < strainSize; ++j)
                near(trial.tangent[i][j], trial.tangent[j][i], 1e-8, "single-step mechanical symmetry");
        }
        checkTangent(end, trial, 8e-9, [&](const auto& e) { return material.step(old, e, ref.dt); });
        checkCovariance(ref.covariance, trial.phase[0]);

        const auto rotated = material.step(turned, {rotate(end.strain), end.temperature}, ref.dt);
        require(rotated, "rotated loading");
        arrayNear(rotated.stress, rotate(trial.stress), 1e-9, "rotated composite stress");
        arrayNear(rotated.candidate.history, rotateHistory(trial.candidate.history), 1e-14, "rotated state");
        checkCovariance(rotateCovariance(ref.covariance), rotated.phase[0]);
        for (int r = 0; r < 2; ++r)
            arrayNear(rotated.phase[r].meanStress, rotate(trial.phase[r].meanStress), 1e-9, "rotated phase stress");
        turned = rotated.candidate;
        old = trial.candidate;
    }
    std::cout << "Maximum oracle discrepancies (stress, phase stress, z, Q, energy, power): "
              << stressError << ' ' << phaseError << ' ' << stateError << ' ' << rmsError << ' '
              << storageError << ' ' << powerError << '\n';
}

// A scalar radial return independently checks the homogeneous Norton law for
// a pure shear. Exact endpoints use the same five-component memory block.
void testLimits()
{
    auto p = sample();
    for (double fraction : {0.0, 1e-7, .25, 1.0 - 1e-7, 1.0}) {
        p.inclusionVolumeFraction = fraction;
        p.inclusion = p.matrix;
        const Material model(p);
        const auto old = model.virgin();
        const auto trial = model.step(old, {{0, 0, 0, 0, 0, .001}, 300}, .75);
        require(trial, "homogeneous flow");
        const double G = p.matrix.shearModulus, Y = p.matrix.referenceStress;
        const double trialQ = std::sqrt(1.5) * 2 * G * .001;
        double low = 0.0, high = trialQ;
        for (int i = 0; i < 60; ++i) {
            const double q = (low + high)/2;
            const double mobility = 3*p.matrix.referenceStrainRate/Y * std::pow(q/Y, p.matrix.nortonExponent-1);
            if (q*(1 + .75*G*mobility) > trialQ)
                high = q;
            else
                low = q;
        }
        const double stress = (low + high)/2 / std::sqrt(1.5);
        near(trial.stress[5], stress, 5e-10, "scalar Norton stress");
        const bool mixed = fraction > 0 && fraction < 1;
        require(model.activeCoordinates() == (mixed ? 21u : 5u), "active pure phase coordinates");
        require(trial.phase[0].present == (fraction != 1) && trial.phase[1].present == (fraction != 0),
                "present phase outputs");
        near(trial.candidate.history[matrixMean+4], fraction < 1 ? .001-stress/(2*G) : 0.0,
             1e-13, "matrix mean");
        near(trial.candidate.history[inclusionMean+4], fraction > 0 ? .001-stress/(2*G) : 0.0,
             1e-13, "particle mean");
        for (std::size_t i = thermalMismatch; i < inclusionMean; ++i)
            near(trial.candidate.history[i], 0, 1e-14, "identical phases have zero fluctuation history");
    }

    for (double endpoint : {0.0, 1.0}) {
        const auto finalStress = [&](double f) {
            auto parameters = sample();
            parameters.inclusionVolumeFraction = f;
            const Material model(parameters);
            auto state = model.virgin();
            Result trial;
            for (const auto& ref : reference::path) {
                trial = model.step(state, controls(ref.y), ref.dt);
                require(trial, "vanishing fraction");
                state = trial.candidate;
            }
            return trial.stress;
        };
        const auto pure = finalStress(endpoint);
        const double coarse = distance(pure, finalStress(endpoint == 0.0 ? 1e-4 : 1-1e-4));
        const double fine = distance(pure, finalStress(endpoint == 0.0 ? 1e-6 : 1-1e-6));
        require(fine > 0.0 && fine < .011*coarse, "resolved dilute limit");
    }

    for (int mode = 0; mode < 4; ++mode) {
        p = sample();
        p.matrix.elastic = (mode & 1) != 0;
        p.inclusion.elastic = (mode & 2) != 0;
        const Material material(p);
        const std::size_t count = (p.matrix.elastic ? 0 : 16) + (p.inclusion.elastic ? 0 : 5);
        require(material.activeCoordinates() == count, "locked block elimination");
        auto old = material.virgin();
        Result trial;
        for (const auto& ref : reference::path) {
            auto end = controls(ref.y);
            if (mode == 0)
                end.temperature = 300;
            trial = material.step(old, end, ref.dt);
            require(trial, "lock/isothermal path");
            old = trial.candidate;
        }
        if (p.matrix.elastic)
            for (std::size_t j = matrixMean; j < inclusionMean; ++j)
                near(old.history[j], 0, 0, "locked matrix slots");
        if (p.inclusion.elastic)
            for (std::size_t j = inclusionMean; j < old.history.size(); ++j)
                near(old.history[j], 0, 0, "locked particle slots");
        if (mode == 0)
            arrayNear(trial.stress, reference::isothermalStress, 2e-8, "isothermal path oracle");
        if (mode == 1 || mode == 2) {
            const auto& expected = mode == 1 ? reference::lockedMatrixRms : reference::lockedInclusionRms;
            for (int r = 0; r < 2; ++r)
                near(trial.phase[r].rmsEquivalentStress, expected[r], 2e-8, "locked phase path oracle");
        }
        if (mode == 3) {
            require(trial.intrinsicPower == 0.0 && old.intrinsicEnergy == 0.0, "elastic dissipation");
            const double K = p.matrix.bulkModulus, G = p.matrix.shearModulus;
            const double Ki = p.inclusion.bulkModulus, Gi = p.inclusion.shearModulus;
            const double f = p.inclusionVolumeFraction;
            const double zeta = G*(9*K+8*G)/(6*(K+2*G));
            const double Ke = K + f*(Ki-K)/(1+(1-f)*(Ki-K)/(K+4*G/3));
            const double Ge = G + f*(Gi-G)/(1+(1-f)*(Gi-G)/(G+zeta));
            near(trial.tangent[0][0], Ke+4*Ge/3, 2e-10, "HS bulk and shear");
            near(trial.tangent[4][4], 2*Ge, 2e-10, "HS Mandel shear");
        }
    }

    p = sample();
    p.matrix.nortonExponent = p.inclusion.nortonExponent = 1.3;
    const Material fractional(p);
    const auto old = fractional.virgin();
    const auto zero = fractional.step(old, old.controls, 1.0);
    require(zero, "zero equivalent stress with fractional exponent");
    require(zero.tangent == zero.instantaneousTangent && zero.phase[0].comparisonMobility == 0,
            "zero full rate derivative");
    const auto loaded = fractional.step(old, controls(reference::path[0].y), .5);
    require(loaded, "initially zero mobility remains in the solve");
    require(loaded.candidate.history != old.history, "phase activates under nonzero RMS");
}

void testThermalAndLinear()
{
    auto p = sample();
    p.inclusion.thermalExpansion = p.matrix.thermalExpansion;
    const Material common(p);
    auto thermal = common.virgin(), mechanical = common.virgin();
    for (const auto& ref : reference::path) {
        const auto e = controls(ref.y);
        auto shifted = e;
        shifted.temperature = p.referenceTemperature;
        const double freeStrain = p.matrix.thermalExpansion*ref.y[6];
        for (int j = 0; j < 3; ++j)
            shifted.strain[j] -= freeStrain;
        const auto a = common.step(thermal, e, ref.dt), b = common.step(mechanical, shifted, ref.dt);
        require(a, "common alpha thermal path");
        require(b, "common alpha shifted path");
        arrayNear(a.stress, b.stress, 1e-10, "common alpha strain shift");
        arrayNear(a.candidate.history, b.candidate.history, 1e-15, "common alpha history");
        const auto free = common.step(common.virgin(), {{freeStrain, freeStrain, freeStrain}, e.temperature}, ref.dt);
        require(free, "common-alpha free thermal expansion");
        arrayNear(free.stress, Mandel{}, 1e-10, "free expansion zero stress");
        thermal = a.candidate;
        mechanical = b.candidate;
    }

    p = sample();
    p.inclusion.bulkModulus = p.matrix.bulkModulus;
    const double alphaBar = (1-p.inclusionVolumeFraction)*p.matrix.thermalExpansion
                          + p.inclusionVolumeFraction*p.inclusion.thermalExpansion;
    double previousContrast = 1;
    for (double contrast : {1e-3, 1e-5, 1e-7, 0.0}) {
        p.inclusion.bulkModulus = p.matrix.bulkModulus * (1+contrast);
        const Material model(p);
        auto old = model.virgin();
        double largestPressure = 0;
        for (const auto& ref : reference::path) {
            const double e = alphaBar*ref.y[6];
            const auto trial = model.step(old, {{e, e, e}, 300+ref.y[6]}, ref.dt);
            require(trial, "equal and near-equal bulk heating");
            largestPressure = std::max(largestPressure, std::abs(trial.stress[0]));
            if (ref.y[6] != 0.0) {
                require(trial.phase[0].rmsEquivalentStress > 0 && trial.intrinsicPower > 0,
                        "thermal fluctuations drive dissipation under hydrostatic macro loading");
                near(trial.phase[1].rmsEquivalentStress, 0, 1e-12, "particle Q in hydrostatic loading");
            }
            old = trial.candidate;
        }
        require(largestPressure < .011*previousContrast, "continuity through equal bulk");
        if (contrast == 0) {
            near(largestPressure, 0, 1e-10, "invisible thermal mode");
            near(old.history[thermalMismatch], reference::invisibleFinalMemory, 2e-13, "retained hydrostatic memory");
        }
        previousContrast = largestPressure;
    }
    const Material mismatch(p);
    const auto clamped = mismatch.step(mismatch.virgin(), {{}, 350}, .4);
    require(clamped, "clamped heating");
    near(clamped.stress[0], -3*p.matrix.bulkModulus*alphaBar*50, 1e-10, "equal bulk constrained heating");

    p = sample();
    p.matrix.nortonExponent = p.inclusion.nortonExponent = 1.0;
    const Material linear(p);
    const double f = p.inclusionVolumeFraction, K = p.matrix.bulkModulus, Ki = p.inclusion.bulkModulus;
    const double G = p.matrix.shearModulus, M = 3*p.matrix.referenceStrainRate/p.matrix.referenceStress;
    const double kb = 4*G/3, kf = f*K+(1-f)*Ki;
    const double relaxed = K*Ki/kf;
    const double poleWeight = f*(1-f)*(Ki-K)*(Ki-K)*kb/(kf*(kf+kb));
    const double tau = (kf+kb)/(M*G*kf);
    const double e = .001, dt = .2;
    const Controls hydro{{e, e, e}, 300};
    auto trial = linear.step(linear.virgin(), hydro, 0.0);
    for (int j = 0; j <= 20; ++j) {
        require(trial, "linear hydrostatic jump and hold");
        near(trial.stress[0], 3*e*(relaxed+poleWeight*std::pow(1+dt/tau,-j)), 3e-9, "C7 bulk transfer");
        trial = linear.step(trial.candidate, hydro, dt);
    }

    p.inclusion.shearModulus = G;
    for (double ratio : {1-1e-8, 1.0, 1+1e-8}) {
        p.inclusion.referenceStrainRate = ratio*M*p.inclusion.referenceStress/3;
        const Material coincident(p);
        const auto shear = coincident.step(coincident.virgin(), {{0, 0, 0, .001}, 300}, .5);
        require(shear, "equal shear and coincident/nearby rates");
        near(shear.stress[3], 2*G*.001/(1+.5*G*M), 5e-7, "smooth coincident pole shear");
    }
}

void testRestartAndSubstepping()
{
    const Material material(sample());
    auto old = material.virgin();
    for (const auto& ref : {reference::path[0], reference::path[1]}) {
        const auto trial = material.step(old, controls(ref.y), ref.dt);
        require(trial, "restart prehistory");
        old = trial.candidate;
    }
    // The original executable wrote this record before the directory move.
    std::ifstream legacy(std::filesystem::path(__FILE__).parent_path() / "v1.restart");
    Record imported;
    require(material.readRestart(legacy, imported), "read pre-move record");
    auto original = old;
    for (const auto& ref : {reference::path[2], reference::path[3]}) {
        const auto direct = material.step(original, controls(ref.y), ref.dt);
        const auto replay = material.step(imported, controls(ref.y), ref.dt);
        require(direct && replay, "continue pre-move reversal");
        arrayNear(replay.stress, direct.stress, 2e-8, "restart stress");
        arrayNear(replay.candidate.history, direct.candidate.history, 2e-13, "restart state");
        near(replay.candidate.intrinsicEnergy, direct.candidate.intrinsicEnergy, 5e-12, "restart dissipation");
        near(replay.candidate.numericalEnergy, direct.candidate.numericalEnergy, 5e-12, "restart remainder");
        original = direct.candidate;
        imported = replay.candidate;
    }
    std::stringstream checkpoint;
    require(material.writeRestart(checkpoint, old), "write restart");
    Record resumed;
    require(material.readRestart(checkpoint, resumed), "read restart");
    require(resumed.history == old.history && resumed.controls.strain == old.controls.strain
        && resumed.controls.temperature == old.controls.temperature && resumed.time == old.time
        && resumed.intrinsicEnergy == old.intrinsicEnergy && resumed.numericalEnergy == old.numericalEnergy,
        "binary64 restart record");
    auto changed = sample();
    changed.inclusion.thermalExpansion *= 1.01;
    const Material incompatible(changed);
    std::stringstream mismatch(checkpoint.str());
    require(!incompatible.readRestart(mismatch, resumed), "reject mismatched parameters");
    auto invalid = old;
    invalid.version += 1;
    require(material.step(invalid, old.controls, .1).status == Status::invalidState, "reject new state version");
    invalid = old;
    invalid.history[thermalMismatch] = std::numeric_limits<double>::infinity();
    require(material.step(invalid, old.controls, .1).status == Status::invalidState, "reject nonfinite state");
    invalid = old;
    invalid.time = std::numeric_limits<double>::max();
    require(material.step(invalid, old.controls, .1).status == Status::invalidIncrement,
            "elapsed time below clock resolution");
    auto wrongProperties = sample();
    wrongProperties.matrix.nortonExponent = .9;
    require(Material(wrongProperties).status() == Status::invalidMaterial, "reject sublinear exponent");
    auto extremeProperties = sample();
    extremeProperties.matrix.nortonExponent = 1e6;
    const Material extreme(extremeProperties);
    require(extreme.step(extreme.virgin(), controls(reference::path[0].y), .1).status == Status::overflow,
            "overflow distinct from malformed parameters");

    const auto end = controls(reference::path[2].y);
    const auto continued = material.step(old, end, .6);
    const auto reversed = material.step(resumed, end, .6);
    require(continued, "reference thermal reversal");
    require(reversed, "restarted thermal reversal");
    require(continued.candidate.history == reversed.candidate.history && continued.stress == reversed.stress
        && continued.candidate.intrinsicEnergy == reversed.candidate.intrinsicEnergy, "bitwise restarted reversal");
    const auto hold = material.step(old, old.controls, .3);
    require(hold, "zero-strain positive-duration hold");
    require(hold.stress != continued.stress && hold.candidate.history != old.history
        && hold.candidate.intrinsicEnergy > old.intrinsicEnergy, "physical hold advances state");

    // A legacy Pm,Pi,v,A,B block permutation is explicit. The file format
    // itself accepts only the canonical ordering and a compatible material.
    for (std::size_t j = 0; j < historySize; ++j) {
        auto one = material.virgin();
        one.history[j] = 1.0;
        std::stringstream data;
        require(material.writeRestart(data, one), "write one-hot restart");
        Record read;
        require(material.readRestart(data, read) && read.history == one.history, "all 21 one-hot restarts");
        const std::size_t legacyIndex = j < thermalMismatch ? j
            : (j >= inclusionMean ? thermalMismatch + (j-inclusionMean) : j+5);
        History legacy{}, canonical{};
        legacy[legacyIndex] = 1;
        std::copy_n(legacy.begin(), 5, canonical.begin());
        std::copy_n(legacy.begin()+10, 11, canonical.begin()+thermalMismatch);
        std::copy_n(legacy.begin()+5, 5, canonical.begin()+inclusionMean);
        require(canonical == one.history, "all 21 legacy permutation entries");
    }
    auto pureParameters = sample();
    pureParameters.inclusionVolumeFraction = 1.0;
    const Material pure(pureParameters);
    auto pureState = pure.virgin();
    pureState.history[thermalMismatch] = .002;
    const auto pureTrial = pure.step(pureState, end, .6);
    require(pureTrial, "pure phase with inactive initialized state");
    near(pureTrial.candidate.history[thermalMismatch], .002, 0, "inactive storage preserved");

    SolverOptions noCorrections;
    noCorrections.maximumIterations = 0;
    const auto failure = material.step(old, end, .6, noCorrections);
    require(failure.status == Status::iterationLimit && failure.candidate.materialId.empty(),
            "failure returns no candidate");
    // The first half of this prescribed ramp is accepted, the second trial
    // overflows. No internal state may reach the caller on outer rejection.
    const auto virgin = material.virgin();
    const auto invalidRamp = material.ramp(virgin, {{1e150, 0, 0}, 300}, .6, {1e-150, 1.0});
    require(!invalidRamp && invalidRamp.lastConvergedTime > virgin.time
        && invalidRamp.candidate.materialId.empty(), "fixed ramp failure is transactional");

    const auto fixed = material.ramp(old, end, .6, {.5, 1.0});
    require(fixed, "fixed mixed-thermal ramp");
    checkTangent(end, fixed, 8e-9, [&](const auto& e) { return material.ramp(old, e, .6, {.5, 1.0}); });
    const auto adaptive = material.adaptiveRamp(old, end, .6);
    require(adaptive, "adaptive mixed-thermal ramp");
    require(adaptive.acceptedFractions.size() > 2, "error controller subdivides");
    const auto replay = material.ramp(old, end, .6, adaptive.acceptedFractions);
    require(replay, "freeze adaptive fractions");
    require(adaptive.candidate.history == replay.candidate.history && adaptive.tangent == replay.tangent
            && adaptive.candidate.intrinsicEnergy == replay.candidate.intrinsicEnergy,
            "exact adaptive replay including energy and tangent");
    checkTangent(end, adaptive, 8e-9, [&](const auto& e) {
        return material.ramp(old, e, .6, adaptive.acceptedFractions);
    });

    AdaptiveOptions tooFew;
    tooFew.maximumSteps = adaptive.acceptedFractions.size() - 2;
    const auto splitFailure = material.adaptiveRamp(old, end, .6, tooFew);
    require(splitFailure.status == Status::substepLimit && splitFailure.lastConvergedTime > old.time
        && splitFailure.lastConvergedTime < old.time+.6 && splitFailure.candidate.materialId.empty(),
        "reject substep failure after partial progress");
    const auto retry = material.adaptiveRamp(old, end, .6);
    require(retry, "retry after rejecting substeps");
    require(retry.candidate.history == replay.candidate.history
        && retry.candidate.intrinsicEnergy == replay.candidate.intrinsicEnergy
        && retry.candidate.time == replay.candidate.time, "transactional retry");

    const auto unload = material.step(retry.candidate, {{}, 300.0}, 0.0);
    require(unload, "instantaneous end jump");
    require(unload.candidate.history == retry.candidate.history
        && unload.candidate.intrinsicEnergy == retry.candidate.intrinsicEnergy
        && unload.candidate.time == retry.candidate.time
        && unload.tangent == unload.instantaneousTangent, "elastic jump with history fixed");
}

Controls smoothPath(double t)
{
    return {{.0006*t, .0003*std::sin(2*t), -.0004*t*t, .0008*std::sin(3*t),
             .0003*t, -.00035*std::sin(2.3*t)}, 300+28*std::sin(2.6*t)};
}

void testRefinement()
{
    const Material material(sample());
    std::array<double, 4> previous{};
    for (int count : {16, 32, 64, 128}) {
        auto old = material.virgin();
        Result trial;
        for (int step = 1; step <= count; ++step) {
            trial = material.step(old, smoothPath(double(step)/count), 1.0/count);
            require(trial, "smooth refinement step");
            old = trial.candidate;
        }
        const std::array<double, 2> q{trial.phase[0].rmsEquivalentStress, trial.phase[1].rmsEquivalentStress};
        const std::array error{distance(old.history, reference::continuousState),
                               distance(trial.stress, reference::continuousStress),
                               distance(q, reference::continuousRms),
                               std::abs(trial.intrinsicPower-reference::continuousPower)};
        std::cout << "Refinement " << count << " intervals, errors (z, stress, Q, D)";
        for (double e : error)
            std::cout << ' ' << e;
        if (count > 16) {
            std::cout << ", orders";
            for (std::size_t i = 0; i < error.size(); ++i) {
                const double order = std::log2(previous[i]/error[i]);
                std::cout << ' ' << order;
                require(order > .90 && order < 1.10, "first-order backward Euler");
            }
        }
        std::cout << '\n';
        previous = error;
    }
}

// Verification-only stress control on one prescribed substep. The selected
// rows of the strain tangent are the exact Schur complement from C11.
Result stressControlled(const Material& material, const Record& old, Controls end, double dt,
                        const double (&target)[7], const std::vector<int>& free)
{
    for (int iteration = 0; iteration < 24; ++iteration) {
        const auto trial = material.step(old, end, dt);
        require(trial, "strain solve inside stress control");
        std::array<std::array<double, 7>, 6> block{};
        const auto n = free.size();
        double maxResidual = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j)
                block[i][j] = trial.tangent[free[i]][free[j]];
            block[i][n] = trial.stress[free[i]] - target[free[i]];
            maxResidual = std::max(maxResidual, std::abs(block[i][n]));
        }
        if (maxResidual < 1e-13)
            return trial;
        // The prescribed tests use a positive-definite Schur block.
        for (std::size_t i = 0; i < n; ++i) {
            require(block[i][i] > 0.0, "stress-control Schur pivot");
            for (std::size_t j = i+1; j < n; ++j) {
                const double scale = block[j][i]/block[i][i];
                for (std::size_t k = i+1; k <= n; ++k)
                    block[j][k] -= scale*block[i][k];
            }
        }
        for (std::size_t i = n; i-- > 0;) {
            block[i][n] /= block[i][i];
            end.strain[free[i]] -= block[i][n];
            for (std::size_t j = 0; j < i; ++j)
                block[j][n] -= block[j][i]*block[i][n];
        }
    }
    throw std::runtime_error("stress-control iterations exceeded");
}

void testMixedControl()
{
    const Material material({{3.1,1.7,.009,.08,.025,1.6,false},
                             {7.2,.95,-.002,.046,.017,3.4,false}, .29, 300});
    auto strain = material.virgin(), mixed = strain, stress = strain;
    for (const auto& ref : reference::mixedHistory) {
        const auto end = controls(ref.y);
        const auto trial = material.step(strain, end, reference::mixedDuration);
        require(trial, "oracle strain history");
        auto guess = end;
        guess.strain[0] = guess.strain[3] = guess.strain[5] = 0;
        const auto a = stressControlled(material, mixed, guess, reference::mixedDuration, ref.ports, {0, 3, 5});
        const auto b = stressControlled(material, stress, {{}, end.temperature}, reference::mixedDuration,
                                        ref.ports, {0, 1, 2, 3, 4, 5});
        for (const auto& result : {trial, a, b}) {
            arrayNear(result.stress, ref.ports, 3e-12, "complementary-energy stress oracle");
            arrayNear(result.candidate.history, ref.z, 3e-12, "complementary-energy state oracle");
            arrayNear(result.candidate.controls.strain, end.strain, 3e-12, "recovered strains");
            near(result.elasticTemperatureForce, ref.ports[6], 3e-12, "thermal force oracle");
        }
        strain = trial.candidate;
        mixed = a.candidate;
        stress = b.candidate;
    }
    const auto end = controls(reference::mixedFinal);
    const std::vector<double> grid(std::begin(reference::mixedPartition), std::end(reference::mixedPartition));
    const auto composed = material.ramp(strain, end, reference::mixedFinalDuration, grid);
    require(composed, "four-substep independent oracle");
    arrayNear(composed.stress, reference::mixedPorts, 3e-12, "composed complementary-energy oracle");
    near(composed.elasticTemperatureForce, reference::mixedPorts[6], 3e-12, "composed thermal force");
    double skew = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < strainSize; ++i)
        for (std::size_t j = 0; j < strainSize; ++j) {
            skew = std::hypot(skew, composed.tangent[i][j] - composed.tangent[j][i]);
            norm = std::hypot(norm, composed.tangent[i][j]);
        }
    near(skew/norm, reference::mixedSkew, 1e-10, "preserve composed tangent asymmetry");
    checkTangent(end, composed, 1e-6, [&](const auto& e) {
        return material.ramp(strain, e, reference::mixedFinalDuration, grid);
    });
}

void testCharacterization()
{
    const double f = .25, K = 100000, G = 50000, am = 1e-5, ai = 2e-5;
    const double meanAlpha = (1-f)*am+f*ai;
    const Material thermal({{K,G,am,72,.0008,3,false}, {K,G,ai,72,.0008,3,true}, f, 293.15, "MPa", "s"});
    const auto free = [&](double deltaT) {
        const double e = meanAlpha * deltaT;
        return Controls{{e,e,e}, 293.15+deltaT};
    };
    const auto reset = [&](int count) {
        auto old = thermal.virgin();
        for (const auto& piece : {std::array{80.0, 1.5}, std::array{-80.0, 5.0/18.0}}) {
            const auto end = free(piece[0]);
            auto trial = thermal.step(old, end, 0.0);
            require(trial, "thermal jump");
            old = trial.candidate;
            for (int j = 0; j < count; ++j) {
                trial = thermal.step(old, end, piece[1]/count);
                require(trial, "thermal hold");
                old = trial.candidate;
            }
        }
        return thermal.step(old, free(0.0), 0.0);
    };
    const auto coarse = reset(512), fine = reset(1024);
    require(coarse, "coarse compact reset");
    require(fine, "fine compact reset");
    const double richardsonQ = 2*fine.phase[0].rmsEquivalentStress - coarse.phase[0].rmsEquivalentStress;
    require(std::abs(richardsonQ) < 1e-4 && fine.intrinsicPower < 1e-12
            && reference::physicalResetRms > 14.0 && reference::physicalResetPower > 4e-4,
            "matched compact state loses the physical radial residual");
    near(fine.stress[0], 0.0, 1e-10, "compact free reset stress");

    // A closely spaced second sphere induces a deviatoric field in the first.
    // The comparison inclusion is uniform and has no corresponding variance.
    const auto singleComparison = thermal.step(thermal.virgin(), free(80.0), 0.0);
    require(singleComparison, "comparison particle under hydrostatic heating");
    const double dimerRms = 6*G*(3*K*.0008/(3*K+4*G)) / std::pow(2.2*2.2-1, 1.5);
    near(dimerRms, reference::physicalDimerRms, 1e-11, "independent analytic dimer field");
    require(singleComparison.phase[1].rmsEquivalentStress == 0.0 && reference::physicalDimerPower > .001,
            "retain the interacting-particle discrepancy");

    const double particleScale = reference::frozenParticleScale;
    const Material shear({{6,2,0,1,1/(3*reference::frozenQScale),3,false},
                          {6,5,0,1,.15/(4.5*particleScale*particleScale),3,false}, .2, 300});
    const auto reversal = [&](int count) {
        auto old = shear.virgin();
        Controls end = old.controls;
        Result trial;
        for (const auto& piece : {std::array{.01, 2.0}, std::array{.30, 0.0}, std::array{.10875, -.20}}) {
            for (int j = 0; j < count; ++j) {
                end.strain[5] += piece[0]*piece[1]/count;
                trial = shear.step(old, end, piece[0]/count);
                require(trial, "nonlinear shear reversal");
                old = trial.candidate;
            }
        }
        return std::array{trial.phase[0].meanNormalStressVariance,
                          std::pow(trial.phase[0].rmsEquivalentStress, 2)};
    };
    const auto a = reversal(512), b = reversal(1024);
    near(2*b[0]-a[0], reference::frozenFixedPressureMoment, 3e-11, "fixed pressure second moment");
    near(2*b[1]-a[1], reference::frozenFixedQSquared, 4e-9, "fixed RMS second moment");
    require(reference::frozenLiteralPressureMoment < 0 && b[0] > 0,
            "preserve the documented failure of frozen modal stress continuation");
}

struct HostOutput {
    Mandel stress{}, temperatureTangent{}, heatStrain{};
    std::array<double, 23> state{};
    std::array<double, 36> stiffness{};
    double elastic{}, plastic{}, creep{}, heat{}, heatTemperature{};
    double pnewdt{10.0};
};

HostOutput callHost(HostOutput output, const Mandel& start, const Mandel& increment, double startTime,
                    double dt, double temperature, double dT, int query = 0, int ndi = 3, int nlgeom = 0)
{
    const double time[]{startTime, startTime};
    const double props[]{.25,300,100000,50000,12e-6,84,2e-4,2.35,0,
                        172000,82000,4e-6,115,1.1e-4,3.15,0};
    hsw_umat_update(output.stress.data(), output.state.data(), output.stiffness.data(), &output.elastic,
                    &output.plastic, &output.creep, &output.heat, output.temperatureTangent.data(),
                    output.heatStrain.data(), &output.heatTemperature, start.data(), increment.data(),
                    time, dt, temperature, dT, ndi, 3, 6, 23, props, 16, &output.pnewdt, query, nlgeom);
    return output;
}

void testHost()
{
    const Material material(sample());
    const auto init = material.virgin();
    const auto& fixture = reference::path[0];
    const auto native = material.step(init, controls(fixture.y), fixture.dt);
    require(native, "native C++ host test");
    const Mandel hostStrain{fixture.y[0], fixture.y[1], fixture.y[2],
                            root2*fixture.y[5], root2*fixture.y[4], root2*fixture.y[3]};
    const auto host = callHost({}, {}, hostStrain, 0, fixture.dt, 300, fixture.y[6]);
    require(host.pnewdt == 10, "successful UMAT preserves PNEWDT");
    const Mandel expected{native.stress[0], native.stress[1], native.stress[2],
                          native.stress[5]/root2, native.stress[4]/root2, native.stress[3]/root2};
    arrayNear(host.stress, expected, 1e-10, "host shear permutation and scale");
    const double nativeWork = std::inner_product(native.stress.begin(), native.stress.end(), fixture.y, 0.0);
    const double hostWork = std::inner_product(host.stress.begin(), host.stress.end(), hostStrain.begin(), 0.0);
    near(nativeWork, hostWork, 1e-14, "host stress-strain conjugacy");
    for (std::size_t j = 0; j < historySize; ++j)
        near(host.state[j], native.candidate.history[j], 1e-14, "canonical STATEV");
    near(host.elastic, native.elasticEnergy, 1e-13, "SSE density");
    near(host.creep, native.candidate.intrinsicEnergy, 1e-13, "SCD intrinsic density");
    near(host.state[22], native.candidate.numericalEnergy, 1e-13, "separate numerical work");
    require(host.plastic == 0 && host.heat == 0 && host.heatTemperature == 0, "uncoupled energy channels");

    for (int j = 0; j < 7; ++j) {
        const double h = j == 6 ? 5e-4 : 8e-9;
        auto up = hostStrain, down = hostStrain;
        if (j < 6) {
            up[j] += h;
            down[j] -= h;
        }
        const auto plus = callHost({}, {}, up, 0, fixture.dt, 300, fixture.y[6] + (j == 6 ? h : 0));
        const auto minus = callHost({}, {}, down, 0, fixture.dt, 300, fixture.y[6] - (j == 6 ? h : 0));
        for (int i = 0; i < 6; ++i)
            near((plus.stress[i]-minus.stress[i])/(2*h),
                 j == 6 ? host.temperatureTangent[i] : host.stiffness[i+6*j],
                 2e-6, "all host derivative columns in column-major order", 1e-7);
    }
    for (int j = 3; j < 6; ++j) {
        Mandel pureShear{};
        pureShear[j] = .001;
        const auto plane = callHost({}, {}, pureShear, 0, .4, 300, 0);
        require(plane.stress[j] > 0, "independent host shear plane");
        for (int i = 0; i < 6; ++i)
            if (i != j)
                near(plane.stress[i], 0, 1e-12, "unexcited shear and normal planes");
    }
    const auto query = callHost(host, hostStrain, {}, fixture.dt, .5, 331, -12, 1);
    const auto zeroTime = callHost(host, hostStrain, {}, fixture.dt, 0, 331, 0);
    const auto hold = callHost(host, hostStrain, {}, fixture.dt, .5, 331, 0);
    require(query.state == host.state && query.stress == host.stress && query.elastic == host.elastic
        && query.stiffness != host.stiffness && query.stiffness == zeroTime.stiffness,
        "Jacobian-only paths preserve host state");
    require(hold.state != host.state && hold.creep > host.creep, "host physical hold advances state");
    const auto repeat = callHost(host, hostStrain, {}, fixture.dt, .5, 331, 0);
    require(repeat.state == hold.state && repeat.stress == hold.stress, "repeat host trial deterministically");
    const auto invalidTemperature = callHost(host, hostStrain, {}, fixture.dt, .5, 331, -400);
    const auto invalidElements = callHost(host, hostStrain, {}, fixture.dt, .5, 331, 0, 0, 2);
    const auto invalidKinematics = callHost(host, hostStrain, {}, fixture.dt, .5, 331, 0, 0, 3, 1);
    for (const auto& failure : {invalidTemperature, invalidElements, invalidKinematics})
        require(failure.pnewdt == .5 && failure.state == host.state && failure.stress == host.stress
            && failure.stiffness == host.stiffness && failure.creep == host.creep, "host cutback and rollback");
}

} // namespace

int main()
{
    try {
        testReferencePath();
        testLimits();
        testThermalAndLinear();
        testRestartAndSubstepping();
        testRefinement();
        testMixedControl();
        testCharacterization();
        testHost();
        std::cout << "Maximum centered-difference column error: strain " << maximumStrainColumnError
                  << ", temperature " << maximumTemperatureColumnError << ", state sensitivity "
                  << maximumStateColumnError << '\n'
                  << "Maximum elastic balance residual (MPa): " << maximumEnergyError << '\n';
        std::cout << "All C++ material-point and UMAT bridge checks passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
