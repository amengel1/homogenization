# Two-phase verification

## HCP1A relocation check

The pre-move tree and the consolidated Release build passed the C++ and GNU Fortran suites. The four generated histories matched the tracked CSVs byte for byte. The test reads the [pre-move checkpoint](../tests/v1.restart) after reference steps 1 and 2 and continues through steps 3 and 4. A separate same-compiler comparison of all continued stresses and serialized records was byte-identical. C++ still uses 21 history entries. The adapter adds the two original energy accumulators.

The full reconciled archive replay, including both previously skipped symbolic calculations, passed on Mandrake. The regenerated fixture matched byte for byte. From the repository root with NumPy, SciPy, Matplotlib and SymPy installed, run

```sh
scratch=$(mktemp -d)
unzip -q research/two_phase/step3/Thermoviscoplastic-Verification.zip -d "$scratch"
a="$scratch/Thermoviscoplastic-Verification"
(cd "$a" && sha256sum -c SHA256SUMS && python3 run_checks.py --replay --out "$scratch/checks.json")
python3 models/two_phase/tests/make_reference_fixtures.py "$a" "$scratch/regenerated.hpp"
cmp "$scratch/regenerated.hpp" models/two_phase/tests/reference_fixtures.hpp
```

The [installed Nautilus workflow](../../../verification/nautilus/README.md) repeated the displacement-controlled 300–360–300 K case with the relocated sources. All 160 increments completed without cutback. Across eight points, maximum stress error was 4.27e-14 MPa or less and maximum history error was below 6.6e-20. The force-controlled replay also completed 160 increments without cutback. Its maximum errors were 9.01e-10 MPa in stress and 2.26e-10 N in reaction.

## Original verification record

The original report follows with updated links. The tool availability, solver revision and limitations in that record describe the original testing environment.

The C++17 material point reproduced the archived 21-coordinate comparison solution on the tested histories. Both CTest targets passed in a Release build with GNU C++ and GNU Fortran 15.2.0 and CMake 4.2.3. The first target exercises the material point and the C++ Abaqus bridge. The second calls the actual Fortran UMAT entry point. The four standalone loading histories completed with 201 output rows each, including the initial point.

## Reference comparisons

The supplied [verification archive](../../../research/two_phase/step3/Thermoviscoplastic-Verification.zip) provides the inputs and expected results. The C++ tests read a compiled fixture extracted from those data. On the four-step MPa–second–kelvin path, phase mean stresses and covariance were also obtained from the independent 45-rank sequential laminate, with the endpoint phase mobilities from the archived compact solution. The mixed-control fixture uses the independent complementary-energy solver. Regenerate the fixtures with `tests/make_reference_fixtures.py` and the unpacked archive. The regenerated fixture matched the checked-in version byte for byte in the verification environment.

| Four-step observable | Maximum absolute component error | Test bound |
|---|---:|---:|
| Composite stress | 3.55 × 10⁻¹⁴ MPa | 2 × 10⁻⁸ MPa |
| Phase mean stress | 7.11 × 10⁻¹⁴ MPa | 2 × 10⁻⁸ MPa |
| All 21 history coordinates | 1.36 × 10⁻¹⁹ | 2 × 10⁻¹³ |
| Phase RMS equivalent stress | 2.84 × 10⁻¹⁴ MPa | 2 × 10⁻⁸ MPa |
| Elastic stored energy | 2.08 × 10⁻¹⁷ MPa | 5 × 10⁻¹² MPa |
| Intrinsic power | 2.78 × 10⁻¹⁷ MPa/s | 5 × 10⁻¹² MPa/s |

The absolute bounds allow for the reference solver's finite residual tolerance and rounding near zero. The tangent comparison to the oracle uses an absolute bound of $2\times10^{-7}$ plus $10^{-10}$ times the magnitude of the reference entry in the applicable derivative units. The largest (C13) balance error was $1.11\times10^{-16}$ MPa on the archived steps, with a $5\times10^{-12}$ MPa test bound. Both the intrinsic integral and the separate quadratic BE remainder were checked.

## Derivatives and time refinement

Centered differences independently resolved all six strain columns and the temperature column at three perturbation sizes. Tests used each single-step old record exactly as committed, then repeated the experiment on a fixed two-step ramp, a frozen adaptively selected grid and the four-step mixed-control reference grid.

| Compared with centered differences | Largest normalized column error |
|---|---:|
| Stress with respect to strain | 2.65 × 10⁻¹⁰ |
| Stress with respect to temperature | 1.46 × 10⁻¹⁰ |
| State sensitivity with respect to endpoint controls | 3.62 × 10⁻⁹ |

The normalized error is the Euclidean column difference divided by the larger of the analytical column norm and $10^{-6}$ in its own units. The test limit is $10^{-6}$. The four-substep mechanical tangent reproduced a relative antisymmetry of 0.00245081 from the independent oracle.

The smooth nonproportional path was sampled on progressively refined BE grids and compared with the archive's high-accuracy continuous solution. The state, stress and phase RMS entries below are Euclidean errors.

| Intervals | State | Stress (MPa) | Phase RMS (MPa) | Power (MPa/s) |
|---:|---:|---:|---:|---:|
| 16 | 8.96 × 10⁻⁶ | 0.7553 | 0.9949 | 4.87 × 10⁻⁴ |
| 32 | 4.43 × 10⁻⁶ | 0.3736 | 0.4925 | 2.42 × 10⁻⁴ |
| 64 | 2.20 × 10⁻⁶ | 0.1857 | 0.2448 | 1.21 × 10⁻⁴ |
| 128 | 1.10 × 10⁻⁶ | 0.09258 | 0.1221 | 6.03 × 10⁻⁵ |
| Order on last refinement | 1.0044 | 1.0043 | 1.0043 | 1.0022 |

## Additional checks

| Area | Checks executed |
|---|---|
| Elastic and phase limits | Hashin–Shtrikman elastic moduli, scalar homogeneous Norton law, identical phases, both pure endpoints, small nonzero fractions, matrix and inclusion locks, initially zero mobility, and a fractional exponent at zero stress |
| Thermal and linear cases | Common-expansion strain shift and free expansion, constrained heating, thermally active but mechanically invisible equal-bulk history, nearby unequal bulk moduli, linear bulk jump and relaxation from (C7), equal shear moduli and coincident and nearby linear rates |
| Geometry and history | Independent laminate covariance contractions and positive definiteness on the archived cases, rotated stress, history and covariance contractions, all 21 one-hot restart slots and legacy permutation, and exact restart continuation through thermal reversal |
| Transactions and controls | Forced iteration limit, failure after progress on both fixed and adaptive ramps, retry with exact history, energy and elapsed time, positive-time load hold, elastic jump, and strain, mixed and full stress control on the complementary-energy prehistory |
| C++ host bridge | All three pure engineering shear planes, work conjugacy, all seven derivative columns in host layout, energies and STATEV, positive-time holds, stiffness-only calls, repeated calls, and cutbacks that preserve host outputs |
| Native Fortran wrapper | Host argument order and layout, $KINC=0$ and linear-perturbation stiffness queries, stress and temperature outputs, state and energy mapping |
| Standalone examples | All four CSVs reproduced byte for byte. Every output was finite, both cumulative energy columns were nondecreasing, and free-heating axial stress stayed below $10^{-9}$ MPa in magnitude. |

## Physical characterization

- In the equal-bulk thermal jump and reversal case, refining the C++ integration recovers the compact model's zero reset stress moment. The independent radial reference retains 14.23 MPa of matrix RMS equivalent stress and about 460 W/m³ of intrinsic power at the same reset.
- In the interacting-sphere calculation at center spacing 2.2 radii, the independently evaluated neighbor field produces 19.14 MPa RMS equivalent stress inside the target sphere. The hydrostatically loaded comparison inclusion has zero deviatoric RMS stress.
- In the nonlinear shear reversal, the C++ fixed-coordinate pressure second moment converges to the positive oracle value of $1.3388\times10^{-6}$ in the reference's squared stress units. The replayed historical frozen-branch continuation gives $-1.2031\times10^{-5}$. The constitutive implementation uses the corrected strain coordinates throughout.

These comparisons preserve the documented limitations of the phase-RMS closure and comparison geometry. The [reconciliation](../../../research/two_phase/step3/Thermoviscoplastic-Reconciliation.pdf) gives the physical history and resolved-field evidence.

## Archive replay and runtime checks

All files in the unpacked archive matched its SHA-256 manifest. The point and physical probes passed, and the branch, independent-mobility, mixed-control and randomized complementary-energy outputs matched their shipped snapshots. Eleven of the 12 original development programs and all three falsification programs ran successfully. The four-sphere, 51³-grid history replay matched the archived CSV to a maximum absolute difference of 8.67 × 10⁻¹⁹ in its normalized units. The original `viscosity_switch.py` and `symbolic_hydro_energy.py` require SymPy, which was unavailable. The C++ bulk-transfer and energy checks and the archive's numerical `transfer_switches.py` checks ran independently.

The C++ suite passed AddressSanitizer and UndefinedBehaviorSanitizer with leak detection disabled because the local tracing environment blocks LeakSanitizer. The Linux PIC objects also linked into a standalone shared library with GNU Fortran and exported the native UMAT and C bridge symbols.

## Finite-element verification in Nautilus

A separate Release build of Nautilus revision `c06f0875e0c16d71e6b1aea6a4c6b8539e20f9cf` ran the unchanged C++ material and Fortran wrapper through the GNU C++ UMAT gateway and the `fixed-frame-projected-nodal-fields-v1` profile. The build used GNU 15.2.0 with `-mno-direct-extern-access` for the Nautilus C++ objects. The default CLI build created executable copy relocations for libstdc++ data, which runtime admission rejected. The adjusted build eliminated those relocations, retained the normal runtime admission checks, and passed the host's `external_umat_gnu_cxx` regression.

Two unit C3D8 cubes with transverse motion fixed exercised axial displacement control and axial force control, each with a prescribed 300–360–300 K heat, hold and cool history. The decks used Nautilus's admitted syntax and completed 160 advances each. An attempt with 0.025 s increments stopped at the final temperature amplitude knot because the remaining interval rounded below the minimum increment. The completed comparisons used 0.03125 s increments, with every prescribed corner on that binary-exact grid.

The standalone material point replayed each accepted duration using the prescribed endpoint temperature and either the prescribed axial strain or a scalar stress solve. The comparison covered all eight integration stations and all 23 `STATEV` entries, including the two diagnostic integrals. Both cases reproduced the prescribed temperatures exactly. The largest absolute stress and axial reaction errors were respectively 4.26 × 10⁻¹⁴ MPa and 5.68 × 10⁻¹⁴ N for displacement control, and 9.00 × 10⁻¹⁰ MPa and 2.25 × 10⁻¹⁰ N for force control. The largest history-coordinate difference was 1.24 × 10⁻¹⁵. The numerical comparison used the raw UMAT energy channels and verified them against the standalone elastic energy and integrated intrinsic dissipation. Neither completed homogenization case took a cutback.

## Verification boundaries

- Abaqus was unavailable. The independently linked C++ and Fortran harnesses verified the data conversion and wrapper ABI on the GNU toolchain. Abaqus linkage, caller sequencing, the input-deck run, ODB energy output and global convergence remain unverified. A positive-time hold and an extrapolation query can share the same zero-strain input signature. The adapter treats ordinary positive-time calls as physical trials and uses explicit query signals for stiffness-only calls.
- The standalone solver supports strain-controlled steps and strain/temperature ramps. User-supplied turning points are separate calls. The free-expansion driver and the stress-control tests solve the corresponding Schur conditions externally. The UMAT uses host cutbacks and one BE step per increment. Full covariance remains an oracle diagnostic, and the kernel reports its scalar contractions. Caloric energy, entropy and fully coupled heat generation are outside the delivered API.
- The default Newton and adaptive tolerances were chosen for a transparent double-precision calculation at the example scale. New unit systems and very slow or fast load histories require appropriate step sizes and tolerance scales. Finite input can still produce unrepresentable stresses or rates. The status and last accepted local time provide diagnostics for solve failures.
