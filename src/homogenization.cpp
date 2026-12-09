#include "homogenization.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <utility>

namespace homogenization {
namespace {

constexpr double root2 = 1.414213562373095049;
constexpr double root6 = 2.449489742783178098;
constexpr double misesFactor = 1.224744871391589049; // sqrt(3/2)
constexpr double a = 2.0 / 3.0;
constexpr double b = 5.0 / 6.0;
constexpr char restartBasis[] = "Mandel_11_22_33_23_13_12;dev_D1_D2_23_13_12;Pm5_v1_A5_B5_Pi5";

using Deviator = std::array<double, 5>;
using Matrix = std::array<History, historySize>;

struct StrainParts {
    double mean{};
    Deviator deviator{};
};

struct StrainContrast {
    StrainParts difference;
    double reducedShear{}; // H in C1
};

struct MeanStress {
    double pressure{};
    Deviator deviator{};
};

template<std::size_t N>
bool finite(const std::array<double, N>& values)
{
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

// A scaled norm avoids squaring already large or small components (C9).
template<std::size_t N>
double norm(const std::array<double, N>& values, std::size_t first = 0, std::size_t last = N)
{
    double length = 0.0;
    for (std::size_t j = first; j < last; ++j)
        length = std::hypot(length, values[j]);
    return length;
}

bool validPhase(const Phase& phase)
{
    return finite(std::array{phase.bulkModulus, phase.shearModulus, phase.thermalExpansion,
                             phase.referenceStress, phase.referenceStrainRate, phase.nortonExponent})
        && phase.bulkModulus > 0.0 && phase.shearModulus > 0.0
        && (phase.elastic || (phase.referenceStress > 0.0 && phase.referenceStrainRate > 0.0
                              && phase.nortonExponent >= 1.0));
}

bool validControls(const Controls& controls)
{
    return finite(controls.strain) && std::isfinite(controls.temperature) && controls.temperature > 0.0;
}

// Split total Mandel strain into its mean normal strain and orthonormal
// deviator. The isotropic thermal eigenstrain changes only the mean.
StrainParts splitStrain(const Mandel& strain)
{
    const double mean = strain[0] / 3.0 + strain[1] / 3.0 + strain[2] / 3.0;
    return {mean, {(strain[0] - strain[1]) / root2,
                   ((strain[0] - strain[2]) + (strain[1] - strain[2])) / root6,
                   strain[3], strain[4], strain[5]}};
}

Mandel mandelStress(double p, const Deviator& s)
{
    return {p + s[0] / root2 + s[1] / root6, p - s[0] / root2 + s[1] / root6,
            p - 2.0 * s[1] / root6, s[2], s[3], s[4]};
}

// C1 solves for the mean strain contrast from the prescribed controls and the
// current fixed history. At an exact fraction endpoint only the present phase
// needs a localized strain, which is the applied macroscopic strain.
StrainContrast phaseStrainContrast(const Parameters& material, const StrainParts& strain,
                                   double theta, const History& state)
{
    const double f = material.inclusionVolumeFraction, c = 1.0 - f;
    if (f == 0.0 || f == 1.0)
        return {};

    const double Km = material.matrix.bulkModulus, Ki = material.inclusion.bulkModulus;
    const double Gm = material.matrix.shearModulus, Gi = material.inclusion.shearModulus;
    StrainContrast contrast;
    contrast.reducedShear = Km <= Gm ? Km / (Km / Gm + 2.0) : Gm / (1.0 + 2.0 * (Gm / Km));
    // Divide through by a modulus scale before assembling each equilibrium row.
    const double bulkScale = std::max({Km, Ki, Gm});
    const double km = Km / bulkScale, ki = Ki / bulkScale, kb = (4.0 / 3.0) * (Gm / bulkScale);
    contrast.difference.mean = ((km - ki) * strain.mean
        + (ki * material.inclusion.thermalExpansion - km * material.matrix.thermalExpansion) * theta
        + kb * state[thermalMismatch]) / (f * km + c * ki + kb);
    const double shearScale = std::max(Gm, Gi);
    const double gm = Gm / shearScale, gi = Gi / shearScale, scaledH = contrast.reducedShear / shearScale;
    const double denominator = f * gm + c * gi + a * gm + b * scaledH;
    for (std::size_t j = 0; j < strain.deviator.size(); ++j)
        contrast.difference.deviator[j] = ((gm - gi) * strain.deviator[j]
            + gi * state[inclusionMean + j] - gm * state[matrixMean + j]
            + a * gm * state[firstMatrixFluctuation + j] + b * scaledH * state[secondMatrixFluctuation + j])
            / denominator;
    return contrast;
}

// C2 computes one phase's mean stress by subtracting isotropic thermal
// expansion and the phase mean viscoplastic deviator from the localized strain.
MeanStress phaseMeanStress(const Phase& phase, const StrainParts& total, const StrainParts& contrast,
                            double localization, double theta, const History& state, std::size_t offset)
{
    MeanStress stress;
    stress.pressure = 3.0 * (phase.bulkModulus
        * (total.mean + localization * contrast.mean - phase.thermalExpansion * theta));
    for (std::size_t j = 0; j < stress.deviator.size(); ++j)
        stress.deviator[j] = 2.0 * (phase.shearModulus
            * (total.deviator[j] + localization * contrast.deviator[j] - state[offset + j]));
    return stress;
}

Controls interpolate(const Controls& start, const Controls& end, double fraction)
{
    if (fraction == 1.0)
        return end;
    Controls value;
    for (std::size_t j = 0; j < strainSize; ++j)
        value.strain[j] = (1.0 - fraction) * start.strain[j] + fraction * end.strain[j];
    value.temperature = (1.0 - fraction) * start.temperature + fraction * end.temperature;
    return value;
}

// Factor only the active block of the residual Jacobian. Row permutations are stored
// with the LU factors so the same factors can solve for the correction and all C11 columns.
struct Factorization {
    Matrix factors;
    std::array<std::size_t, historySize> pivots{};
    std::size_t size{};

    Status factor()
    {
        for (std::size_t k = 0; k < size; ++k) {
            std::size_t pivot = k;
            for (std::size_t i = k + 1; i < size; ++i)
                if (std::abs(factors[i][k]) > std::abs(factors[pivot][k]))
                    pivot = i;
            if (factors[pivot][k] == 0.0)
                return Status::singularJacobian;
            pivots[k] = pivot;
            std::swap(factors[k], factors[pivot]);
            for (std::size_t i = k + 1; i < size; ++i) {
                factors[i][k] /= factors[k][k];
                for (std::size_t j = k + 1; j < size; ++j)
                    factors[i][j] -= factors[i][k] * factors[k][j];
                if (!finite(factors[i]))
                    return Status::overflow;
            }
        }
        return Status::success;
    }

    History solve(History rhs) const
    {
        for (std::size_t k = 0; k < size; ++k)
            std::swap(rhs[k], rhs[pivots[k]]);
        for (std::size_t i = 0; i < size; ++i)
            for (std::size_t j = 0; j < i; ++j)
                rhs[i] -= factors[i][j] * rhs[j];
        for (std::size_t i = size; i-- > 0;) {
            for (std::size_t j = i + 1; j < size; ++j)
                rhs[i] -= factors[i][j] * rhs[j];
            rhs[i] /= factors[i][i];
        }
        return rhs;
    }
};

} // namespace

const char* statusMessage(Status status)
{
    switch (status) {
    case Status::success: return "success";
    case Status::invalidMaterial: return "invalid material parameters";
    case Status::invalidState: return "invalid or incompatible committed record";
    case Status::invalidIncrement: return "invalid increment, controls or solver options";
    case Status::overflow: return "nonfinite constitutive or numerical result";
    case Status::singularJacobian: return "singular active Jacobian";
    case Status::lineSearchFailed: return "Newton line search exhausted";
    case Status::iterationLimit: return "Newton iteration limit";
    case Status::substepLimit: return "adaptive substep limit or error budget exceeded";
    }
    return "unknown status";
}

// Build exact unit-direction columns of the affine maps in C1, C2 and C9.
// Their inputs are increments in (E, theta, z), so the temperature origin is zero here.
Material::Material(Parameters parameters) : parameters_(std::move(parameters))
{
    const double f = parameters_.inclusionVolumeFraction;
    if (!validPhase(parameters_.matrix) || !validPhase(parameters_.inclusion)
        || !std::isfinite(f) || f < 0.0 || f > 1.0
        || !std::isfinite(parameters_.referenceTemperature) || parameters_.referenceTemperature <= 0.0
        || parameters_.stressUnit.empty() || parameters_.timeUnit.empty()
        || parameters_.stressUnit.find_first_of("\r\n") != std::string::npos
        || parameters_.timeUnit.find_first_of("\r\n") != std::string::npos)
        return;

    if (f < 1.0 && !parameters_.matrix.elastic) {
        const auto end = f == 0.0 ? std::size_t{5} : std::size_t{inclusionMean};
        for (std::size_t i = matrixMean; i < end; ++i)
            active_[activeCount_++] = i;
    }
    if (f > 0.0 && !parameters_.inclusion.elastic)
        for (std::size_t i = inclusionMean; i < historySize; ++i)
            active_[activeCount_++] = i;

    for (std::size_t j = 0; j < columns_.size(); ++j) {
        Mandel strain{};
        History state{};
        if (j < strainSize)
            strain[j] = 1.0;
        if (j >= controlSize)
            state[j - controlSize] = 1.0;
        auto& column = columns_[j];
        column = localize(strain, j == strainSize ? 1.0 : 0.0, state);
        if (!finiteFields(column)) {
            materialStatus_ = Status::overflow;
            return;
        }
    }

    // The identifier contains the full binary64-equivalent parameter values and units.
    // Use a locale-independent representation so readRestart can reject mismatches exactly.
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << std::setprecision(std::numeric_limits<double>::max_digits10)
        << f << ' ' << parameters_.referenceTemperature << ' '
        << std::quoted(parameters_.stressUnit) << ' ' << std::quoted(parameters_.timeUnit);
    for (const auto& phase : {parameters_.matrix, parameters_.inclusion})
        key << ' ' << phase.bulkModulus << ' ' << phase.shearModulus << ' ' << phase.thermalExpansion
            << ' ' << phase.referenceStress << ' ' << phase.referenceStrainRate
            << ' ' << phase.nortonExponent << ' ' << phase.elastic;
    materialId_ = key.str();
    materialStatus_ = Status::success;
}

Record Material::virgin() const
{
    Record record;
    record.materialId = materialId_;
    record.controls.temperature = parameters_.referenceTemperature;
    return record;
}

bool Material::validRecord(const Record& record) const
{
    return record.version == Record::schemaVersion && record.materialId == materialId_
        && validControls(record.controls) && finite(record.history)
        && std::isfinite(record.time) && record.time >= 0.0
        && std::isfinite(record.intrinsicEnergy) && record.intrinsicEnergy >= 0.0
        && std::isfinite(record.numericalEnergy) && record.numericalEnergy >= 0.0;
}

Status Material::validate(const Record& old, const Controls& end, double duration,
                          const SolverOptions& solver) const
{
    if (materialStatus_ != Status::success)
        return materialStatus_;
    if (!validRecord(old))
        return Status::invalidState;
    if (!validControls(end) || !std::isfinite(duration) || duration < 0.0
        || !finite(std::array{solver.absoluteTolerance, solver.relativeTolerance, solver.characteristicStrain})
        || solver.absoluteTolerance <= 0.0 || solver.relativeTolerance < 0.0
        || solver.characteristicStrain <= 0.0 || solver.maximumIterations < 0 || solver.maximumBacktracks < 0)
        return Status::invalidIncrement;
    if (!std::isfinite(old.time + duration))
        return Status::overflow;
    if (duration > 0.0 && old.time + duration == old.time)
        return Status::invalidIncrement;
    return Status::success;
}

bool Material::finiteFields(const LinearFields& fields)
{
    return finite(fields.stress) && finite(fields.pressure) && finite(fields.phaseStress[0])
        && finite(fields.phaseStress[1]) && finite(fields.driving) && finite(fields.rmsComponents);
}

// C1 equilibrates the hydrostatic and deviatoric contrasts between phase strains.
// C2 recovers the localized means. Scale the fluctuation forces into the C9 features
// so phase variance and the derivative of the complete rate use the same moments.
Material::LinearFields Material::localize(const Mandel& strain, double theta, const History& state) const
{
    const auto& matrix = parameters_.matrix;
    const auto& inclusion = parameters_.inclusion;
    const double f = parameters_.inclusionVolumeFraction;
    const double c = 1.0 - f;
    const auto total = splitStrain(strain);
    const auto contrast = phaseStrainContrast(parameters_, total, theta, state);

    LinearFields fields;
    if (f > 0.0 && c > 0.0) {
        const double Gm = matrix.shearModulus;
        const auto& x = contrast.difference.deviator;
        // When K_m = K_i, h drops out of macrostress. h-v still drives matrix
        // deviatoric fluctuations, so freezing or discarding v changes Q_m and D.
        fields.driving[thermalMismatch] = Gm * (contrast.difference.mean - state[thermalMismatch]);
        fields.rmsComponents[thermalMismatch] = misesFactor * std::sqrt(24.0 * f) * fields.driving[thermalMismatch];
        for (std::size_t j = 0; j < x.size(); ++j) {
            const auto first = firstMatrixFluctuation + j;
            const auto second = secondMatrixFluctuation + j;
            fields.driving[first] = Gm * (x[j] - state[first]);
            fields.driving[second] = contrast.reducedShear * (x[j] - state[second]);
            fields.rmsComponents[first] = misesFactor * 2.0 * std::sqrt(f * a) * fields.driving[first];
            fields.rmsComponents[second] = misesFactor * 2.0 * std::sqrt(f * b) * fields.driving[second];
        }
    }
    const std::array<const Phase*, 2> phases{&matrix, &inclusion};
    const std::array<double, 2> fraction{c, f};
    const std::array<double, 2> localization{-f, c};
    const std::array<std::size_t, 2> offset{matrixMean, inclusionMean};
    for (std::size_t r = 0; r < phases.size(); ++r) {
        if (fraction[r] == 0.0)
            continue;
        const auto mean = phaseMeanStress(*phases[r], total, contrast.difference,
                                          localization[r], theta, state, offset[r]);
        fields.pressure[r] = mean.pressure;
        for (std::size_t j = 0; j < mean.deviator.size(); ++j) {
            const auto k = offset[r] + j;
            fields.driving[k] = mean.deviator[j] / 2.0;
            fields.rmsComponents[k] = misesFactor * mean.deviator[j];
        }
        fields.phaseStress[r] = mandelStress(mean.pressure, mean.deviator);
        // The macroscopic stress is the volume average of the two phase means.
        for (std::size_t j = 0; j < strainSize; ++j)
            fields.stress[j] += fraction[r] * fields.phaseStress[r][j];
    }
    return fields;
}

// C4, C9: each unlocked phase uses a single Norton mobility evaluated from its
// RMS equivalent stress. The matrix norm captures microscopic stress fluctuations
// and can be positive even when its mean deviator vanishes.
Material::Rates Material::flow(const LinearFields& fields) const
{
    Rates rates;
    const std::array<const Phase*, 2> phases{&parameters_.matrix, &parameters_.inclusion};
    const std::array<std::size_t, 3> offset{matrixMean, inclusionMean, historySize};
    rates.rms = {norm(fields.rmsComponents, matrixMean, inclusionMean),
                 norm(fields.rmsComponents, inclusionMean, historySize)};
    for (std::size_t r = 0; r < phases.size(); ++r) {
        const auto& phase = *phases[r];
        const double f = parameters_.inclusionVolumeFraction;
        if (phase.elastic || (r == 0 && f == 1.0) || (r == 1 && f == 0.0))
            continue;
        const double Q = rates.rms[r];
        if (phase.nortonExponent == 1.0) {
            rates.mobility[r] = 3.0L * phase.referenceStrainRate / phase.referenceStress;
        } else if (Q > 0.0) {
            const long double strength = phase.referenceStress;
            const long double relativeStress = (static_cast<long double>(Q) - strength) / strength;
            const long double logStrength = std::log(strength);
            const long double logRatio = std::abs(relativeStress) < 0.5L
                ? std::log1p(relativeStress) : std::log(static_cast<long double>(Q)) - logStrength;
            rates.mobility[r] = std::exp(std::log(3.0L * phase.referenceStrainRate) - logStrength
                                        + (phase.nortonExponent - 1.0L) * logRatio);
        }
        for (std::size_t j = offset[r]; j < offset[r + 1]; ++j)
            rates.flow[j] = static_cast<double>(rates.mobility[r] * fields.driving[j]);
    }
    return rates;
}

// C10 differentiates F as a whole, including the changed equilibrium contrast. When
// n > 1, the full rate is O(Q^n), so the derivative at zero is exactly zero even
// for fractional n where differentiating the mobility separately would be singular.
History Material::flowDerivative(const LinearFields& fields, const Rates& rates,
                                 const LinearFields& direction) const
{
    History derivative{};
    const std::array<double, 2> exponent{parameters_.matrix.nortonExponent, parameters_.inclusion.nortonExponent};
    const std::array<std::size_t, 3> offset{matrixMean, inclusionMean, historySize};
    for (std::size_t r = 0; r < exponent.size(); ++r) {
        if (rates.mobility[r] == 0.0L)
            continue;
        const double Q = rates.rms[r];
        long double projection = 0.0L;
        if (exponent[r] > 1.0 && Q > 0.0)
            for (std::size_t j = offset[r]; j < offset[r + 1]; ++j)
                projection += (static_cast<long double>(fields.rmsComponents[j]) / Q)
                            * direction.rmsComponents[j];
        for (std::size_t j = offset[r]; j < offset[r + 1]; ++j) {
            long double slope = direction.driving[j];
            if (projection != 0.0L)
                slope += (exponent[r] - 1.0L) * (static_cast<long double>(fields.driving[j]) / Q) * projection;
            derivative[j] = static_cast<double>(rates.mobility[r] * slope);
        }
    }
    return derivative;
}

// C3 and C5 give elastic energy from raw phase pressure and deviatoric moments.
// The hydrostatic contrast enters the deviatoric variance through the single
// thermalMismatch feature and its norm weight. Only the B block contributes
// to the pressure variance, so its norm supplies the remaining pressure moment.
double Material::elasticEnergy(const LinearFields& fields) const
{
    const double f = parameters_.inclusionVolumeFraction;
    const auto& m = parameters_.matrix;
    const auto& i = parameters_.inclusion;
    const long double pressureFluctuation = norm(fields.rmsComponents, secondMatrixFluctuation, inclusionMean) / misesFactor;
    const long double pM = fields.pressure[0], pI = fields.pressure[1];
    const long double qM = norm(fields.rmsComponents, matrixMean, inclusionMean);
    const long double qI = norm(fields.rmsComponents, inclusionMean, historySize);
    return static_cast<double>((1.0 - f) * ((pM * pM + pressureFluctuation * pressureFluctuation) / (2.0L * m.bulkModulus)
                                          + qM * qM / (6.0L * m.shearModulus))
                             + f * (pI * pI / (2.0L * i.bulkModulus) + qI * qI / (6.0L * i.shearModulus)));
}

// Report the comparison material's scalar moments and intrinsic power. The phase
// statistics are conditional on being in that phase. Energy and power are weighted
// by phase fractions to give densities per unit composite reference volume.
void Material::observe(const LinearFields& fields, const Rates& rates, Result& result) const
{
    const double f = parameters_.inclusionVolumeFraction;
    const std::array<double, 2> fraction{1.0 - f, f};
    const std::array<double, 2> alpha{parameters_.matrix.thermalExpansion, parameters_.inclusion.thermalExpansion};
    result.stress = fields.stress;
    result.elasticEnergy = elasticEnergy(fields);
    for (std::size_t r = 0; r < fraction.size(); ++r) {
        auto& phase = result.phase[r];
        phase.present = fraction[r] > 0.0;
        if (!phase.present)
            continue;
        phase.meanStress = fields.phaseStress[r];
        phase.meanNormalStress = fields.pressure[r];
        phase.rmsEquivalentStress = rates.rms[r];
        phase.comparisonMobility = static_cast<double>(rates.mobility[r]);
        const long double Q = rates.rms[r];
        result.intrinsicPower += static_cast<double>(fraction[r] * rates.mobility[r] * Q * Q / 3.0L);
        result.elasticTemperatureForce -= 3.0 * (fraction[r] * alpha[r]) * fields.pressure[r];
    }
    auto& matrix = result.phase[0];
    const double devFluctuation = norm(fields.rmsComponents, thermalMismatch, inclusionMean) / misesFactor;
    const double pressureFluctuation = norm(fields.rmsComponents, secondMatrixFluctuation, inclusionMean) / misesFactor;
    matrix.deviatoricStressVariance = devFluctuation * devFluctuation;
    matrix.meanNormalStressVariance = pressureFluctuation * pressureFluctuation;
}

// C8: start from the old history, holding all locked and absent coordinates fixed.
// Scale the residual rows in strain units once, and damp Newton steps that fail
// to reduce the residual. The caller commits the returned history separately.
Result Material::advance(const Record& old, const Controls& end, double duration,
                         const SolverOptions& solver, const Sensitivity& prior,
                         double endpointWeight) const
{
    Result result;
    result.lastConvergedTime = old.time;
    const auto fail = [&](Status status) {
        result.status = status;
        return result;
    };
    if (duration > 0.0 && (!std::isfinite(old.time + duration) || old.time + duration == old.time))
        return fail(Status::invalidIncrement);

    const double theta = end.temperature - parameters_.referenceTemperature;
    History state = old.history;
    auto fields = localize(end.strain, theta, state);
    if (!finiteFields(fields))
        return fail(Status::overflow);
    auto rates = flow(fields);

    if (duration > 0.0 && activeCount_ > 0) {
        History scale{};
        const double strainScale = std::max({solver.characteristicStrain, norm(old.controls.strain), norm(end.strain),
            std::abs(parameters_.matrix.thermalExpansion * theta),
            std::abs(parameters_.inclusion.thermalExpansion * theta)});
        for (std::size_t row = 0; row < activeCount_; ++row)
            scale[row] = solver.absoluteTolerance + solver.relativeTolerance
                * std::max(strainScale, std::abs(old.history[active_[row]]));
        if (!finite(scale))
            return fail(Status::overflow);

        const auto residualAt = [&](const History& trialState, const Rates& trialRates) {
            History residual{};
            for (std::size_t row = 0; row < activeCount_; ++row) {
                const auto i = active_[row];
                residual[row] = std::fma(-duration, trialRates.flow[i], trialState[i] - old.history[i]);
            }
            return residual;
        };
        const auto scaled = [&](History values) {
            for (std::size_t row = 0; row < activeCount_; ++row)
                values[row] /= scale[row];
            return values;
        };
        const auto maxAbs = [&](const History& values) {
            double largest = 0.0;
            for (std::size_t row = 0; row < activeCount_; ++row)
                largest = std::max(largest, std::abs(values[row]));
            return largest;
        };

        Factorization jacobian{};
        jacobian.size = activeCount_;
        for (;;) {
            const auto residual = residualAt(state, rates);
            const auto scaledResidual = scaled(residual);
            if (!finite(scaledResidual))
                return fail(Status::overflow);
            for (std::size_t column = 0; column < activeCount_; ++column) {
                const auto slope = flowDerivative(fields, rates, columns_[controlSize + active_[column]]);
                for (std::size_t row = 0; row < activeCount_; ++row)
                    jacobian.factors[row][column] = std::fma(-duration, slope[active_[row]],
                                                             row == column ? 1.0 : 0.0);
            }
            for (std::size_t row = 0; row < activeCount_; ++row)
                if (!finite(jacobian.factors[row]))
                    return fail(Status::overflow);
            const auto factorStatus = jacobian.factor();
            if (factorStatus != Status::success)
                return fail(factorStatus);

            // Newton direction is -correction. Test both the residual and the
            // prospective correction before accepting an already converged state.
            const auto correction = jacobian.solve(residual);
            const auto scaledCorrection = scaled(correction);
            if (!finite(scaledCorrection))
                return fail(Status::overflow);
            result.scaledResidual = maxAbs(scaledResidual);
            result.scaledCorrection = maxAbs(scaledCorrection);
            if (result.scaledResidual <= 1.0 && result.scaledCorrection <= 1.0)
                break;
            if (result.iterations == solver.maximumIterations)
                return fail(Status::iterationLimit);

            const double residualNorm = norm(scaledResidual);
            if (!std::isfinite(residualNorm))
                return fail(Status::overflow);
            bool accepted = false;
            double damping = 1.0;
            for (int attempt = 0; attempt <= solver.maximumBacktracks; ++attempt, damping *= 0.5) {
                History trialState = state;
                for (std::size_t row = 0; row < activeCount_; ++row)
                    trialState[active_[row]] -= damping * correction[row];
                if (!finite(trialState))
                    continue;
                const auto trialFields = localize(end.strain, theta, trialState);
                if (!finiteFields(trialFields))
                    continue;
                const auto trialRates = flow(trialFields);
                const auto trialResidual = scaled(residualAt(trialState, trialRates));
                // Compare square roots of the Armijo merit to avoid
                // squaring very large scaled residuals.
                if (finite(trialResidual)
                    && norm(trialResidual) <= std::sqrt(1.0 - 2e-4 * damping) * residualNorm) {
                    state = trialState;
                    fields = trialFields;
                    rates = trialRates;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                return fail(Status::lineSearchFailed);
            ++result.iterations;
        }

        // C11-C12: differentiate the residual at the root. The accepted prior
        // state carries its own endpoint sensitivity for a composed ramp.
        for (std::size_t column = 0; column < controlSize; ++column) {
            const auto slope = flowDerivative(fields, rates, columns_[column]);
            History rhs{};
            for (std::size_t row = 0; row < activeCount_; ++row) {
                const auto i = active_[row];
                rhs[row] = std::fma(duration, slope[i] * endpointWeight, prior[i][column]);
            }
            const auto derivative = jacobian.solve(rhs);
            if (!finite(derivative))
                return fail(Status::overflow);
            for (std::size_t row = 0; row < activeCount_; ++row)
                result.stateSensitivity[active_[row]][column] = derivative[row];
        }
    } else {
        result.stateSensitivity = prior;
    }

    for (std::size_t row = 0; row < strainSize; ++row) {
        for (std::size_t column = 0; column < controlSize; ++column) {
            result.instantaneousTangent[row][column] = columns_[column].stress[row];
            result.tangent[row][column] = columns_[column].stress[row] * endpointWeight;
            for (std::size_t k = 0; k < activeCount_; ++k) {
                const auto i = active_[k];
                result.tangent[row][column] += columns_[controlSize + i].stress[row]
                                              * result.stateSensitivity[i][column];
            }
        }
        if (!finite(result.tangent[row]))
            return fail(Status::overflow);
    }
    observe(fields, rates, result);
    if (!finite(result.stress) || !finite(rates.flow)
        || !finite(std::array{result.elasticEnergy, result.intrinsicPower, result.elasticTemperatureForce}))
        return fail(Status::overflow);
    for (const auto& phase : result.phase)
        if (!finite(phase.meanStress) || !finite(std::array{
                phase.meanNormalStress, phase.meanNormalStressVariance, phase.deviatoricStressVariance,
                phase.rmsEquivalentStress, phase.comparisonMobility}))
            return fail(Status::overflow);

    // C13: evaluate the same reduced quadratic energy on the increments. This
    // remainder measures endpoint work quadrature, including in a purely elastic
    // increment. Only duration * D contributes to intrinsic dissipated energy.
    Record candidate = old;
    if (duration > 0.0) {
        Mandel strainChange{};
        History historyChange{};
        const double temperatureChange = end.temperature - old.controls.temperature;
        double work = result.elasticTemperatureForce * temperatureChange;
        for (std::size_t j = 0; j < strainSize; ++j) {
            strainChange[j] = end.strain[j] - old.controls.strain[j];
            work += result.stress[j] * strainChange[j];
        }
        for (std::size_t j = 0; j < historySize; ++j)
            historyChange[j] = state[j] - old.history[j];
        const double numerical = elasticEnergy(localize(strainChange, temperatureChange, historyChange));
        const double intrinsic = duration * result.intrinsicPower;
        const double oldEnergy = elasticEnergy(localize(old.controls.strain,
            old.controls.temperature - parameters_.referenceTemperature, old.history));
        result.energyBalanceError = work - (result.elasticEnergy - oldEnergy) - intrinsic - numerical;
        candidate.intrinsicEnergy += intrinsic;
        candidate.numericalEnergy += numerical;
        if (!finite(std::array{candidate.intrinsicEnergy, candidate.numericalEnergy, result.energyBalanceError}))
            return fail(Status::overflow);
    }
    candidate.time += duration;
    candidate.controls = end;
    candidate.history = state;
    result.candidate = std::move(candidate);
    result.lastConvergedTime = result.candidate.time;
    result.status = Status::success;
    return result;
}

Result Material::step(const Record& old, const Controls& end, double duration, const SolverOptions& solver) const
{
    Result result;
    result.status = validate(old, end, duration, solver);
    return result.status == Status::success ? advance(old, end, duration, solver, {}, 1.0) : result;
}

// Solve each explicitly prescribed interval and carry the C12 sensitivity through
// every interval. Fractions are fixed absolute times relative to the whole ramp.
Result Material::ramp(const Record& old, const Controls& end, double duration,
                      const std::vector<double>& fractions, const SolverOptions& solver) const
{
    Result result;
    result.status = validate(old, end, duration, solver);
    if (result.status != Status::success)
        return result;
    result.status = Status::invalidIncrement;
    if (duration <= 0.0 || fractions.empty() || fractions.back() != 1.0)
        return result;
    double previous = 0.0;
    for (double fraction : fractions) {
        if (!std::isfinite(fraction) || fraction <= previous || fraction > 1.0
            || duration * (fraction - previous) == 0.0)
            return result;
        previous = fraction;
    }

    Record work = old;
    Sensitivity sensitivity{};
    previous = 0.0;
    double energyError = 0.0;
    for (double fraction : fractions) {
        result = advance(work, interpolate(old.controls, end, fraction), duration * (fraction - previous),
                         solver, sensitivity, fraction);
        if (!result)
            return result;
        work = result.candidate;
        sensitivity = result.stateSensitivity;
        energyError += result.energyBalanceError;
        previous = fraction;
    }
    if (!std::isfinite(energyError)) {
        result = {};
        result.status = Status::overflow;
        return result;
    }
    result.candidate.time = old.time + duration;
    result.lastConvergedTime = result.candidate.time;
    result.energyBalanceError = energyError;
    return result;
}

// Estimate local error by step doubling. A rejected interval leaves the working
// record untouched. Accepted half steps supply both the quadrature and the C12
// tangent on the frozen accepted grid.
Result Material::adaptiveRamp(const Record& old, const Controls& end, double duration,
                              const AdaptiveOptions& adaptive, const SolverOptions& solver) const
{
    Result result;
    result.status = validate(old, end, duration, solver);
    if (result.status != Status::success)
        return result;
    result.status = Status::invalidIncrement;
    if (duration <= 0.0 || !finite(std::array{adaptive.relativeTolerance, adaptive.absoluteState,
            adaptive.absoluteStress, adaptive.absoluteEnergy, adaptive.minimumDuration})
        || adaptive.relativeTolerance < 0.0 || adaptive.absoluteState <= 0.0
        || adaptive.absoluteStress <= 0.0 || adaptive.absoluteEnergy <= 0.0
        || adaptive.minimumDuration < 0.0 || adaptive.maximumBisections < 0 || adaptive.maximumSteps < 2)
        return result;

    Record work = old;
    Sensitivity sensitivity{};
    std::vector<double> accepted;
    double energyError = 0.0;
    Status lastFailure = Status::success;
    const auto withinBudget = [&](const auto& x, const auto& y, double floor) {
        long double difference = 0.0L, magnitude = 0.0L;
        for (std::size_t i = 0; i < x.size(); ++i) {
            difference = std::max(difference, std::abs(static_cast<long double>(x[i]) - y[i]));
            magnitude = std::max({magnitude, std::abs(static_cast<long double>(x[i])),
                                  std::abs(static_cast<long double>(y[i]))});
        }
        return difference <= floor + adaptive.relativeTolerance * magnitude;
    };

    const auto integrate = [&](const auto& self, double left, double right, int depth) -> bool {
        const double middle = (left + right) / 2.0;
        const double halfDuration = duration * (middle - left);
        if (accepted.size() + 2 > adaptive.maximumSteps || middle == left || middle == right
            || halfDuration <= 0.0 || halfDuration < adaptive.minimumDuration)
            return false;

        const auto rightControls = interpolate(old.controls, end, right);
        const auto coarse = advance(work, rightControls, duration * (right - left), solver, sensitivity, right);
        const auto first = advance(work, interpolate(old.controls, end, middle), halfDuration, solver, sensitivity, middle);
        lastFailure = Status::success;
        if (!coarse)
            lastFailure = coarse.status;
        if (!first)
            lastFailure = first.status;
        if (first) {
            auto second = advance(first.candidate, rightControls, duration * (right - middle),
                                  solver, first.stateSensitivity, right);
            if (!second)
                lastFailure = second.status;
            if (coarse && second) {
                const auto rms = [](const Result& r) {
                    return std::array{r.phase[0].rmsEquivalentStress, r.phase[1].rmsEquivalentStress};
                };
                const double coarseEnergy = duration * (right - left) * coarse.intrinsicPower;
                const double fineEnergy = halfDuration * first.intrinsicPower
                    + duration * (right - middle) * second.intrinsicPower;
                if (withinBudget(coarse.candidate.history, second.candidate.history, adaptive.absoluteState)
                    && withinBudget(coarse.stress, second.stress, adaptive.absoluteStress)
                    && withinBudget(rms(coarse), rms(second), adaptive.absoluteStress)
                    && withinBudget(std::array{coarseEnergy}, std::array{fineEnergy}, adaptive.absoluteEnergy)) {
                    accepted.push_back(middle);
                    accepted.push_back(right);
                    work = second.candidate;
                    sensitivity = second.stateSensitivity;
                    energyError += first.energyBalanceError + second.energyBalanceError;
                    result = std::move(second);
                    lastFailure = Status::success;
                    return true;
                }
            }
        }
        return depth < adaptive.maximumBisections
            && self(self, left, middle, depth + 1) && self(self, middle, right, depth + 1);
    };

    if (!integrate(integrate, 0.0, 1.0, 0) || !std::isfinite(energyError)) {
        result = {};
        result.status = std::isfinite(energyError) ? Status::substepLimit : Status::overflow;
        result.substepFailure = lastFailure;
        result.lastConvergedTime = work.time;
        return result;
    }
    result.candidate.time = old.time + duration;
    result.lastConvergedTime = result.candidate.time;
    result.energyBalanceError = energyError;
    result.acceptedFractions = std::move(accepted);
    return result;
}

// Persist the complete restart record at binary64-equivalent decimal precision.
// Read into a temporary candidate to keep the supplied record intact on a mismatch.
bool Material::writeRestart(std::ostream& stream, const Record& record) const
{
    if (materialStatus_ != Status::success || !validRecord(record))
        return false;
    std::ostringstream line;
    line.imbue(std::locale::classic());
    line << std::setprecision(std::numeric_limits<double>::max_digits10)
         << "HSW " << record.version << ' ' << restartBasis << ' ' << std::quoted(record.materialId)
         << ' ' << record.time << ' ' << record.controls.temperature << ' '
         << record.intrinsicEnergy << ' ' << record.numericalEnergy;
    for (double value : record.controls.strain)
        line << ' ' << value;
    for (double value : record.history)
        line << ' ' << value;
    return static_cast<bool>(stream << line.str() << '\n');
}

bool Material::readRestart(std::istream& stream, Record& record) const
{
    std::string text;
    if (materialStatus_ != Status::success || !std::getline(stream, text))
        return false;
    std::istringstream line(text);
    line.imbue(std::locale::classic());
    std::string marker, basis;
    Record candidate;
    line >> marker >> candidate.version >> basis >> std::quoted(candidate.materialId)
         >> candidate.time >> candidate.controls.temperature >> candidate.intrinsicEnergy >> candidate.numericalEnergy;
    for (double& value : candidate.controls.strain)
        line >> value;
    for (double& value : candidate.history)
        line >> value;
    if (!line || marker != "HSW" || basis != restartBasis || !validRecord(candidate))
        return false;
    line >> std::ws;
    if (!line.eof())
        return false;
    record = std::move(candidate);
    return true;
}

} // namespace homogenization
