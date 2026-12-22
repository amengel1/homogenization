#pragma once

#include <array>
#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace homogenization {

inline constexpr std::size_t strainSize = 6;
inline constexpr std::size_t controlSize = 7;
inline constexpr std::size_t historySize = 21;

using Mandel = std::array<double, strainSize>; // 11, 22, 33, sqrt(2) times 23, 13, 12
using History = std::array<double, historySize>;
using Tangent = std::array<std::array<double, controlSize>, strainSize>;
using Sensitivity = std::array<std::array<double, controlSize>, historySize>;

// The five-component blocks use (11-22)/sqrt(2), (11+22-2*33)/sqrt(6), 23, 13, 12.
enum HistoryIndex : std::size_t {
    matrixMean = 0, thermalMismatch = 5, firstMatrixFluctuation = 6,
    secondMatrixFluctuation = 11, inclusionMean = 16
};

struct Phase {
    double bulkModulus{};
    double shearModulus{};
    double thermalExpansion{};       // Linear expansion per kelvin
    double referenceStress{};
    double referenceStrainRate{};    // Inverse model time unit
    double nortonExponent{1.0};
    bool elastic{};
};

struct Parameters {
    Phase matrix;
    Phase inclusion;
    double inclusionVolumeFraction{};
    double referenceTemperature{};   // Absolute kelvin
    std::string stressUnit{"consistent stress unit"};
    std::string timeUnit{"consistent time unit"};
};

struct Controls {
    Mandel strain{};                 // Total small strain
    double temperature{};            // Absolute kelvin
};

struct Record {
    static constexpr int schemaVersion = 1;
    int version{schemaVersion};
    std::string materialId;
    Controls controls;
    double time{};
    History history{};
    double intrinsicEnergy{};        // Integral of intrinsic dissipated power
    double numericalEnergy{};        // Cumulative elastic BE work remainder
};

struct PhaseOutput {
    bool present{};
    Mandel meanStress{};
    double meanNormalStress{};
    double deviatoricStressVariance{};
    double meanNormalStressVariance{};
    double rmsEquivalentStress{};
    double comparisonMobility{};
};

enum class Status {
    success, invalidMaterial, invalidState, invalidIncrement, overflow,
    singularJacobian, lineSearchFailed, iterationLimit, substepLimit
};
const char* statusMessage(Status status);

struct SolverOptions {
    double characteristicStrain{1e-3};
    double absoluteTolerance{1e-15};
    double relativeTolerance{1e-11};
    int maximumIterations{25};
    int maximumBacktracks{12};
};

struct AdaptiveOptions {
    double relativeTolerance{1e-3};
    double absoluteState{1e-8};
    double absoluteStress{1e-3};      // Also used for phase RMS stresses
    double absoluteEnergy{1e-6};
    double minimumDuration{0.0};     // In model time units
    int maximumBisections{12};
    std::size_t maximumSteps{4096};
};

struct Result {
    Status status{Status::invalidIncrement};
    Status substepFailure{Status::success};
    Record candidate;                // Populated only on success
    Mandel stress{};
    std::array<PhaseOutput, 2> phase; // Matrix, inclusion. Check present before reading.
    Tangent tangent{};               // d(stress)/d(Mandel strain, absolute temperature)
    Tangent instantaneousTangent{};  // Same derivative with the history held fixed
    Sensitivity stateSensitivity{};  // d(candidate history)/d(endpoint controls)
    double elasticEnergy{};
    double intrinsicPower{};
    double elasticTemperatureForce{}; // Partial derivative of elastic energy w.r.t. T
    double energyBalanceError{};      // Residual of C13, summed over accepted substeps
    double scaledResidual{};
    double scaledCorrection{};
    double lastConvergedTime{};
    int iterations{};
    std::vector<double> acceptedFractions; // Adaptive ramp endpoints, for tangent replay
    explicit operator bool() const { return status == Status::success; }
};

// Compiles the constant equilibrium maps once. All evaluations read this object and
// the caller's committed record. Assign candidate to the record only after acceptance.
class Material {
public:
    explicit Material(Parameters parameters);

    Status status() const { return materialStatus_; }
    std::size_t activeCoordinates() const { return activeCount_; }
    Record virgin() const;

    // One backward-Euler increment. A zero duration is an instantaneous elastic jump.
    Result step(const Record& old, const Controls& end, double duration,
                const SolverOptions& solver = {}) const;

    // A linear control ramp on a fixed grid of increasing time fractions ending at 1.
    Result ramp(const Record& old, const Controls& end, double duration,
                const std::vector<double>& fractions, const SolverOptions& solver = {}) const;

    // Step-doubling control for a linear ramp. Differentiate the accepted grid at fixed
    // fractions. Split paths at actual corners or jumps with explicit calls.
    Result adaptiveRamp(const Record& old, const Controls& end, double duration,
                        const AdaptiveOptions& adaptive = {}, const SolverOptions& solver = {}) const;

    bool writeRestart(std::ostream& stream, const Record& record) const;
    bool readRestart(std::istream& stream, Record& record) const;

private:
    // The first block of each feature belongs to the matrix and the last five
    // entries belong to the inclusion, matching the canonical history ordering.
    struct LinearFields {
        Mandel stress{};
        std::array<Mandel, 2> phaseStress{};
        std::array<double, 2> pressure{};
        History driving{};           // t_r in C4, in stress units
        History rmsComponents{};     // q*_r in C9, in stress units
    };
    struct Rates {
        History flow{};
        std::array<double, 2> rms{};
        std::array<long double, 2> mobility{};
    };

    Parameters parameters_;
    Status materialStatus_{Status::invalidMaterial};
    std::string materialId_;
    std::array<std::size_t, historySize> active_{};
    std::size_t activeCount_{};
    std::array<LinearFields, controlSize + historySize> columns_{};

    bool validRecord(const Record& record) const;
    Status validate(const Record& old, const Controls& end, double duration,
                    const SolverOptions& solver) const;
    static bool finiteFields(const LinearFields& fields);
    LinearFields localize(const Mandel& strain, double theta, const History& state) const;
    Rates flow(const LinearFields& fields) const;
    History flowDerivative(const LinearFields& fields, const Rates& rates,
                           const LinearFields& direction) const;
    double elasticEnergy(const LinearFields& fields) const;
    void observe(const LinearFields& fields, const Rates& rates, Result& result) const;
    Result advance(const Record& old, const Controls& end, double duration,
                   const SolverOptions& solver, const Sensitivity& prior,
                   double endpointWeight) const;
};

} // namespace homogenization
