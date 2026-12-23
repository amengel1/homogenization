#include "homogenization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace homogenization;

namespace {

constexpr double referenceTemperature = 300.0;

// Isotropic free expansion has one unknown, the common normal strain.
// Use the exact Schur derivative of sigma_11 along (1,1,1,0,0,0) at
// fixed temperature, and restart each trial from the same old record.
Result freeExpansion(const Material& material, const Record& old, double temperature, double dt)
{
    Controls end{old.controls.strain, temperature};
    for (int iteration = 0; iteration < 12; ++iteration) {
        auto trial = material.step(old, end, dt);
        if (!trial || std::abs(trial.stress[0]) < 1e-9)
            return trial;
        const double slope = trial.tangent[0][0] + trial.tangent[0][1] + trial.tangent[0][2];
        const double correction = trial.stress[0] / slope;
        for (std::size_t j = 0; j < 3; ++j)
            end.strain[j] -= correction;
    }
    throw std::runtime_error("free-expansion stress control did not converge");
}

void writeRow(std::ostream& csv, const Result& result)
{
    const auto& record = result.candidate;
    csv << record.time << ',' << record.controls.temperature;
    for (double value : record.controls.strain)
        csv << ',' << value;
    for (double value : result.stress)
        csv << ',' << value;
    for (const auto& phase : result.phase)
        csv << ',' << phase.meanStress[0] << ',' << phase.meanNormalStress << ',' << phase.rmsEquivalentStress;
    csv << ',' << result.elasticEnergy << ',' << result.intrinsicPower << ',' << record.intrinsicEnergy
        << ',' << record.numericalEnergy << '\n';
}

enum class Loading { rampHold, freeHeat, constrainedCycle, combined };

void run(const Material& material, Loading loading, const std::filesystem::path& path)
{
    std::ofstream csv(path);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(12)
        << "time_s,temperature_K,E11,E22,E33,Em23,Em13,Em12,"
           "sigma11_MPa,sigma22_MPa,sigma33_MPa,sigmam23_MPa,sigmam13_MPa,sigmam12_MPa,"
           "matrix_sigma11_MPa,matrix_p_MPa,matrix_Q_MPa,"
           "inclusion_sigma11_MPa,inclusion_p_MPa,inclusion_Q_MPa,"
           "elastic_energy_MPa,intrinsic_power_MPa_per_s,intrinsic_energy_MPa,numerical_energy_MPa\n";

    auto old = material.virgin();
    writeRow(csv, material.step(old, old.controls, 0.0));
    constexpr double dt = 0.025;
    for (int increment = 1; increment <= 200; ++increment) {
        const double t = increment * dt;
        const double strainRamp = std::min(1.0, t);
        const double cycle = std::min({t / 1.5, 1.0, (5.0 - t) / 2.0});
        Controls end{{}, referenceTemperature};
        switch (loading) {
        case Loading::rampHold:
            end.strain[0] = 0.002 * strainRamp; // E22 and E33 are held at zero.
            break;
        case Loading::freeHeat:
            end.temperature += 60.0 * std::min(1.0, t / 1.5);
            break;
        case Loading::constrainedCycle:
            end.temperature += 60.0 * cycle;
            break;
        case Loading::combined:
            end.temperature += 60.0 * cycle;
            end.strain[0] = 0.002 * strainRamp;
            end.strain[5] = 0.0009 * std::sin(2.0 * t);
            break;
        }
        const auto trial = loading == Loading::freeHeat
            ? freeExpansion(material, old, end.temperature, dt)
            : material.step(old, end, dt);
        if (!trial)
            throw std::runtime_error(statusMessage(trial.status));
        writeRow(csv, trial);
        old = trial.candidate; // This example accepts every converged increment.
    }
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const std::filesystem::path directory = argc > 1 ? argv[1] : "results";
        std::filesystem::create_directories(directory);
        // Illustrative phase data in MPa, seconds and kelvin.
        const Material material({{100000.0, 50000.0, 12e-6, 84.0, 2e-4, 2.35, false},
                                 {172000.0, 82000.0, 4e-6, 115.0, 1.1e-4, 3.15, false},
                                 0.25, referenceTemperature, "MPa", "s"});
        run(material, Loading::rampHold, directory / "ramp_hold.csv");
        run(material, Loading::freeHeat, directory / "free_heating.csv");
        run(material, Loading::constrainedCycle, directory / "constrained_cycle.csv");
        run(material, Loading::combined, directory / "combined.csv");
        std::cout << "Wrote four histories to " << directory << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
