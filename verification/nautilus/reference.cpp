#include "homogenization.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace homogenization;

int main(int argc, char** argv)
{
    const bool forceControlled = argc == 2 && std::string(argv[1]) == "force";
    const Material material({{100000, 50000, 12e-6, 84, 2e-4, 2.35, false},
                             {172000, 82000, 4e-6, 115, 1.1e-4, 3.15, false},
                             .25, 300, "MPa", "s"});
    auto old = material.virgin();
    std::cout << std::setprecision(17);
    for (double t, dt; std::cin >> t >> dt;) {
        const double cycle = std::min({t / 1.5, 1.0, (5.0 - t) / 2.0});
        const double ramp = std::min(t, 1.0);
        const double temperature = 300 + 60 * cycle;
        const auto evaluate = [&](double axialStrain) {
            const auto result = material.step(old, {{axialStrain}, temperature}, dt);
            if (!result)
                throw std::runtime_error(statusMessage(result.status));
            return result;
        };

        // Unit face area and four equal face forces make sigma_11=4F.
        // Bracket the scalar solution independently of the host's global tangent.
        Result result;
        if (forceControlled) {
            const double target = 140.0 * ramp;
            double lo = -.005, hi = .005;
            if (evaluate(lo).stress[0] > target || evaluate(hi).stress[0] < target)
                throw std::runtime_error("reference stress target outside bracket");
            for (int iteration = 0; iteration < 44; ++iteration) {
                const double mid = (lo + hi) / 2.0;
                if (evaluate(mid).stress[0] < target)
                    lo = mid;
                else
                    hi = mid;
            }
            result = evaluate((lo + hi)/2.0);
        } else {
            result = evaluate(.002 * ramp);
        }
        old = result.candidate;
        std::cout << temperature << ' ' << old.controls.strain[0];
        for (double stress : result.stress)
            std::cout << ' ' << stress;
        for (double history : old.history)
            std::cout << ' ' << history;
        std::cout << ' ' << result.elasticEnergy << ' ' << old.intrinsicEnergy << ' ' << old.numericalEnergy << '\n';
    }
}
