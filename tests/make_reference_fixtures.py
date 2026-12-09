"""Export C++ fixtures from the supplied, unpacked verification archive.

Run with that archive's NumPy/SciPy environment. The compact point calculator
sets the stress, state and tangent targets. A distinct 45-rank laminate sets the
phase mean stress and moment targets, using the converged phase mobilities.
This script is only needed to refresh the committed test data.
"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp


def initializer(value):
    if np.isscalar(value):
        return repr(float(value))
    return "{" + ", ".join(map(initializer, value)) + "}"


def main(source, target):
    sys.path.insert(0, str(source))
    from mixed_control import Oracle
    from point_laminate import Laminate
    from point_model import Point, V
    from point_verify import M, continuous_loading

    def data(name):
        return json.loads((source / name).read_text())

    inputs = data("point_inputs.json")
    path = data("point_results.json")
    mixed = data("mixed_control_expected.json")
    transfer = data("transfer_branches.json")
    physical = data("physical_expected.json")
    point, laminate = Point(M), Laminate(M)
    leaves = np.zeros(laminate.size)
    z = np.zeros(21)
    rows = []

    # Each backward Euler leaf solution is independently equilibrated. With the
    # mobilities fixed to the compact root, its rate law is linear.
    for y, dt, expected in zip(inputs["path_y"], inputs["step_sizes"], path["path"]):
        znew, tangent, _, _, _ = point.step(dt, y, z)
        np.testing.assert_allclose(znew, expected["state"], rtol=1e-9, atol=1e-14)
        phase_mobility = expected["mobilities"]
        leaf_rate = np.r_[phase_mobility[1], np.repeat(phase_mobility[0], len(laminate.vol)-1)] / 2
        rate_map = ((V.T @ laminate.sig) * leaf_rate[:, None, None]).reshape(laminate.size, -1)
        leaves = np.linalg.solve(np.eye(laminate.size) - dt*rate_map[:, 7:],
                                 leaves + dt*rate_map[:, :7] @ y)
        stresses = laminate.sig @ np.r_[y, leaves]
        field_sigma, field_Q, cov, _ = laminate.fields(y, leaves, phase_mobility)
        np.testing.assert_allclose(field_sigma, expected["sigma_MPa"], rtol=1e-9)
        np.testing.assert_allclose(field_Q, expected["Q_MPa"], rtol=1e-9)
        np.testing.assert_allclose(cov, point.covariance(y, znew), rtol=1e-9)
        phase_sigma = np.array([laminate.vol[1:] @ stresses[1:] / (1 - M.f), stresses[0]])
        rows.append((y, dt, expected["sigma_MPa"], expected["state"], phase_sigma, expected["Q_MPa"],
                     phase_mobility, expected["Wel_MPa"], expected["D_MPa_per_s"],
                     expected["BE_elastic_remainder_MPa"], cov, tangent))
        z = znew

    # High-accuracy continuous trajectory from the archive's smooth-loading probe.
    exact = solve_ivp(lambda t, z: point.kinetics(continuous_loading(t), z)[0],
                      (0, 1), np.zeros(21), method="DOP853", atol=2e-15, rtol=2e-12).y[:, -1]
    exact_fields = point.fields(continuous_loading(1), exact)
    oracle = Oracle(mixed["parameters"])
    z = np.zeros(21)
    mix_rows = []
    for y in mixed["prehistory_endpoints_Mandel_and_theta"]:
        z, ports, _ = oracle.step(np.asarray(y), z, mixed["prehistory_dt"])
        mix_rows.append((y, ports, z))

    with target.open("w") as out:
        def write(declaration, value):
            out.write(declaration + " = " + initializer(value) + ";\n")

        out.write("// Generated from Thermoviscoplastic-Verification.zip by make_reference_fixtures.py.\n")
        out.write("#pragma once\n\nnamespace reference {\n")
        out.write("struct Step {\n"
                  "    double y[7], dt, stress[6], state[21], phaseStress[2][6], Q[2], mobility[2];\n"
                  "    double energy, power, numericalRemainder, covariance[6][6], tangent[6][7];\n"
                  "};\nconstexpr Step path[] = {\n")
        for row in rows:
            for i, value in enumerate(row):
                out.write(("    {" if i == 0 else "     ") + initializer(value)
                          + ("},\n" if i == len(row)-1 else ",\n"))
        out.write("};\n")
        write("constexpr double continuousState[21]", exact)
        write("constexpr double continuousStress[6]", exact_fields["sigma"])
        write("constexpr double continuousRms[2]", exact_fields["Q"])
        write("constexpr double continuousPower", exact_fields["D"])
        write("constexpr double isothermalStress[6]", path["limits"]["isothermal_nonlinear_final_stress_MPa"])
        write("constexpr double lockedMatrixRms[2]", path["limits"]["locked_m_final_Q"])
        write("constexpr double lockedInclusionRms[2]", path["limits"]["locked_i_final_Q"])
        write("constexpr double invisibleFinalMemory", path["limits"]["equal_bulk_final_v"])
        write("constexpr double mixedDuration", mixed["prehistory_dt"])
        out.write("struct MixedStep { double y[7], ports[7], z[21]; };\n"
                  "constexpr MixedStep mixedHistory[] = {\n")
        for row in mix_rows:
            out.write("    " + initializer(row) + ",\n")
        out.write("};\n")
        write("constexpr double mixedFinal[7]", mixed["final_increment_end"])
        write("constexpr double mixedFinalDuration", mixed["final_increment_dt"])
        write("constexpr double mixedPartition[4]", mixed["partition"])
        write("constexpr double mixedPorts[7]", mixed["endpoint_elastic_ports"])
        write("constexpr double mixedSkew", mixed["composed_mechanical_relative_antisymmetry"])
        write("constexpr double frozenQScale", transfer["virgin_Qm_squared_scale"])
        write("constexpr double frozenParticleScale", transfer["particle_stress_scale"])
        write("constexpr double frozenFixedPressureMoment", transfer["fixed"][-1]["matrix_mean_pressure_squared_raw"])
        write("constexpr double frozenFixedQSquared", transfer["fixed"][-1]["Qm_squared"])
        write("constexpr double frozenLiteralPressureMoment", transfer["literal"][-1]["matrix_mean_pressure_squared_raw"])
        write("constexpr double physicalResetRms", physical["equal_bulk_jumps"][-1]["reset"][0]["local_matrix_rms_MPa"])
        write("constexpr double physicalResetPower", physical["equal_bulk_jumps"][-1]["reset"][0]["intrinsic_W_m3"] / 1e6)
        write("constexpr double physicalDimerRms", physical["dimer"][0]["rms_MPa"])
        write("constexpr double physicalDimerPower", physical["dimer"][0]["local_power_MPa_s"])
        out.write("} // namespace reference\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
