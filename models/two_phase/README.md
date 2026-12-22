# Thermo-elasto-viscoplastic composite homogenization

This C++17 material point implements the corrected 21-coordinate, matrix-reference Hashin–Shtrikman–Willis comparison model. It represents a compressible isotropic matrix containing statistically isotropic spherical inclusions. Each phase has an elastic spring, a thermal eigenstrain and, if enabled, isochoric Norton flow. The macroscopic strain and temperature can change independently and need not follow a proportional path.

The comparison material uses one mobility for each phase, driven by that phase's RMS von Mises stress. Within the model, the localized means, stress moments, elastic energy and intrinsic power follow from equilibrium and the fixed history. For a physical composite, those quantities are predictions from a representative geometry and a phasewise RMS closure. Inclusion spacing, local peak stresses and the distribution of viscous strain are additional physical information. The verification report describes three cases that expose these limits. See the [mathematical reference](../../research/two_phase/step3/Thermoviscoplastic-Mathematical-Reference.pdf), [implementation specification](../../research/two_phase/step3/Thermoviscoplastic-Implementation-Specification.md) and [reconciliation](../../research/two_phase/step3/Thermoviscoplastic-Reconciliation.pdf).

## Build and run

Start in this model directory with CMake 3.16 or newer and a C++17 compiler.

```sh
b=$(mktemp -d)
cmake -S ../.. -B "$b" -DBUILD_HCP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$b"
(cd "$b" && ctest --output-on-failure)
"$b/material_point" "$b/results"
```

CMake builds the Fortran wrapper and its test when it finds a Fortran compiler. Use `-DBUILD_FORTRAN_UMAT=OFF` for a C++-only build. The constitutive library, C++ bridge, examples and C++ tests use the standard library. Python and matplotlib are needed only to regenerate the example figure. The supplied verification archive's Python dependencies are needed only to regenerate the test fixtures or rerun its original calculations.

| File | Contents |
|---|---|
| [include/homogenization.hpp](include/homogenization.hpp) | Material parameters, controls, history, observables and public update functions |
| [src/homogenization.cpp](src/homogenization.cpp) | Equilibrium, kinetics, Newton solve, consistent tangent, energies, substepping and restart |
| [src/umat.cpp](src/umat.cpp), [src/umat.f](src/umat.f) | Abaqus tensor and state conversions, plus a native Fortran entry point |
| [examples/material_point.cpp](examples/material_point.cpp) | Four loading histories, including a scalar free-expansion stress solve |
| [examples/single_element.inp](examples/single_element.inp) | C3D8 example with prescribed temperature and axial displacement |
| [tests/](tests/) | C++ regressions, supplied-oracle fixtures and Fortran calling test |
| [VERIFICATION.md](docs/VERIFICATION.md) | Executed checks, thresholds, results and verification boundaries |

## Inputs and history

A material takes a matrix and an inclusion, an inclusion volume fraction in `[0,1]`, and an absolute reference temperature `T0`. For each phase set bulk modulus `K`, shear modulus `G`, linear expansion coefficient `alpha`, reference stress `Y`, reference strain rate `gamma0`, Norton exponent `n` and the elastic lock flag. Both moduli are positive and finite. For flowing phases, `Y` and `gamma0` are positive and finite, and `n` is finite and at least one. The lock flag freezes the associated history block while the phase continues to carry elastic stress. At either exact fraction endpoint, only the present phase has defined normalized statistics and only its mean deviator is eligible to evolve.

Use consistent stress and time units. The examples use MPa, seconds and kelvin. Strains are dimensionless, `alpha` is per kelvin and `gamma0` is per second in these examples. A numerical energy density in MPa corresponds to that value times one million in J/m³. The same factor converts MPa/s to W/m³. Use absolute kelvin for `T` and `T0`. Tension and extension are positive.

C++ uses the six-component orthonormal Mandel representation `(11, 22, 33, sqrt(2)*23, sqrt(2)*13, sqrt(2)*12)` for both stress and total strain. Their Euclidean dot product is the stress–strain contraction. Each five-component deviator is ordered `((11−22)/sqrt(2), (11+22−2*33)/sqrt(6), sqrt(2)*23, sqrt(2)*13, sqrt(2)*12)`.

| C++ index | Abaqus STATEV | History |
|---|---|---|
| 0–4 | 1–5 | Matrix mean viscoplastic deviator, `Pm` |
| 5 | 6 | Matrix hydrostatic contrast memory, `v` |
| 6–10 | 7–11 | First matrix deviatoric fluctuation, `A` |
| 11–15 | 12–16 | Second matrix deviatoric fluctuation, `B` |
| 16–20 | 17–21 | Inclusion mean viscoplastic deviator, `Pi` |

`virgin()` starts with zero strain, `T = T0`, zero time and zero history. For a prepared specimen, replay the preparation or supply a compatible full restart. In C++, `writeRestart` and `readRestart` preserve time, previous controls, all 21 history values, and both energy accumulators at binary64-equivalent precision. The record identifies the complete parameter set, units, version and tensor basis. The reader rejects mismatches and leaves its destination unchanged. To convert legacy `(Pm,Pi,v,A,B)` values, explicitly reorder them as `(old[0:5], old[10:21], old[5:10])` using half-open slices. A stress-only checkpoint cannot recover this history.

## One increment

1. Call `Material::step(old, end, dt)` with a read-only committed record, the endpoint total strain and temperature, and elapsed physical time. Assign `trial.candidate` to the committed record only after accepting the trial.
2. `splitStrain` forms the mean normal strain and the five deviators. `phaseStrainContrast` solves for the matrix–inclusion mean strain difference using (C1) and `theta = T − T0`. `phaseMeanStress` removes each phase's thermal eigenstrain and mean viscous strain. `localize` volume-averages these means to recover the macrostress in (C2).
3. `localize` also forms the fluctuation forces and the scaled vector in (C9). Its norm gives $Q_r$, the RMS von Mises stress from (C3). For instance, thermal mismatch can produce matrix deviatoric fluctuations even when the matrix mean stress is purely hydrostatic. At equal bulk moduli, macroscopic mean stress cannot detect `v`, but the phase RMS, stored energy and dissipation still depend on it.
4. `flow` computes the Norton mobility and all active rates in (C4). The matrix's three fluctuation blocks carry memory in fixed strain coordinates. `flowDerivative` applies (C10) to the *whole rate*, giving a zero derivative at zero RMS stress for any exponent greater than one. For `n=1`, the mobility is constant, including at zero stress.
5. `advance` starts at the old history and solves $R=z-z_o-\Delta t F=0$ using $J=I-\Delta t F_z$ from (C8). The solve has 21, 16, 5 or 0 active coordinates at interior fractions. A row scale stays fixed for each solve. The residual and prospective correction both have to meet tolerance. Partial-pivot LU solves for the correction, then an Armijo search halves it as needed. Failures return a status and no candidate.
6. The factorization at convergence serves seven more solves in (C11). The first six columns of `Result::tangent` differentiate macrostress by endpoint Mandel strain. The last differentiates by endpoint temperature. `instantaneousTangent` holds the history fixed. A zero-duration jump uses that instantaneous derivative, holds history and elapsed time fixed, and updates the equilibrium controls and stress. A positive-duration hold evolves history even at unchanged controls.
7. `observe` evaluates the elastic stored energy and intrinsic dissipated power from (C5). The step adds `dt * intrinsicPower` to `intrinsicEnergy`. The quadratic elastic energy evaluated on the increments in (C13) goes to `numericalEnergy`. This is the endpoint-work quadrature remainder, which can be positive during purely elastic loading. `energyBalanceError` measures closure of (C13). Caloric free energy and entropy are outside the prescribed-temperature API.

### Ramps, substeps and loading corners

Use `ramp` for a linear interpolation of strain and temperature on a prescribed partition. `adaptiveRamp` compares a full BE step with two half steps, using history, macrostress, phase RMS stresses and interval intrinsic energy. It accepts the two-half-step solution and returns the accepted fractions. Tune the absolute stress, state and energy floors in your units. The default absolute floors suit the illustrative MPa/second scale. The default local Newton row scale is $10^{-15}+10^{-11}\max(10^{-3},|z_{o,j}|,\lVert E_o\rVert,\lVert E_+\rVert,\max_r|\alpha_r\theta_+|)$.

Both ramp functions carry the previous substep sensitivity through (C12). A composed mechanical tangent may be nonsymmetric and is returned as computed. Finite differences of an adaptive tangent should replay the accepted fractions with `ramp`. A change in the step-doubling decisions can change the derivative at the controller boundary.

Place actual thermal reversals, holds and jumps at explicit calls. For a multi-segment transaction, keep a local record, advance it through each accepted segment, and commit it only after the whole path succeeds. A temperature endpoint by itself does not determine intermediate turning points. The material API takes strain control. The example solves the isotropic zero-stress condition at each step using the consistent tangent. The tests also use that tangent for general mixed and full-stress checks on individual substeps.

## Abaqus/Standard UMAT

The adapter targets infinitesimal strain, a fixed material frame and full three-dimensional small-displacement continuum elements. The example uses a prescribed-temperature `*STATIC` step with `NLGEOM=NO`. Keep constituent expansion inside the material by omitting the Abaqus `*EXPANSION` card. With this setup, `STRAN + DSTRAN` contains the total endpoint strain and `TEMP + DTEMP` contains the absolute endpoint temperature. Abaqus orders engineering shear as `(12,13,23)`, so the adapter permutes and scales it into Mandel strain. It returns physical shear stress in Abaqus order and uses the work-conjugate transformations $L^T C L$ and $L^T\partial\Sigma/\partial T$ for `DDSDDE` and `DDSDDT`. The Fortran stiffness array is column-major. [Abaqus/Standard UMAT reference](https://docs.software.vt.edu/abaqusv2026/English/SIMACAESUBRefMap/simasub-c-umat.htm)

| PROPS | Value |
|---|---|
| 1–2 | Inclusion volume fraction, absolute reference temperature |
| 3–9 | Matrix `K, G, alpha, Y, gamma0, n, lock` |
| 10–16 | Inclusion `K, G, alpha, Y, gamma0, n, lock` |

Use a lock of `0` for flow and `1` for an elastic phase. Allocate 23 state variables with `*DEPVAR`. In addition to the 21 slots above, STATEV(22) holds the integrated intrinsic energy density and STATEV(23) holds the numerical remainder. The adapter reports elastic energy density in `SSE` and cumulative intrinsic dissipated energy density in `SCD`. It sets `SPD` and the heat-generation channels to zero. Abaqus exposes the corresponding energy densities as `SENER` and `CENER`. [Abaqus integration-point output variables](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEOUTRefMap/simaout-c-std-elementintegrationpointvariables.htm)

Repeated calls from the same start-of-increment state return the same candidate. The UMAT uses one BE step per host increment. On local failure it requests `PNEWDT <= 0.5` and leaves the stress, state and energies intact. Use automatic incrementation in the supported static procedure. For `KINC=0`, linear perturbation, or zero `DTIME`, the wrapper returns only the instantaneous stiffness. The published UMAT interface also describes zero strain at the start of an increment during extrapolation, with no distinct flag for a positive-time stiffness-only call. For ordinary positive-time calls the adapter returns the trial update even when `DSTRAN=0`, which is also a physical hold. Abaqus call sequencing and acceptance for these cases require an installed-host test. [Abaqus/Standard UMAT reference](https://docs.software.vt.edu/abaqusv2026/English/SIMACAESUBRefMap/simasub-c-umat.htm)

### Build the user subroutine

The fixed-form `src/umat.f` provides the conventional UMAT entry point, including the host `CHARACTER*80` calling convention. Its `BIND(C)` interface passes explicit double-precision reals and C integers to the C++ bridge. Use the Abaqus installation's supported Fortran compiler for this file and a compatible C++ compiler and runtime for the two C++ files. The local CMake tests exercise this boundary using GNU Fortran and GNU C++.

For a Linux installation with a compatible GNU C++ toolchain, compile the two C++ files as position-independent objects from this model directory.

```sh
mkdir -p "$b/abaqus"
c++ -std=c++17 -O2 -fPIC -Iinclude -c src/homogenization.cpp -o "$b/abaqus"/homogenization.o
c++ -std=c++17 -O2 -fPIC -Iinclude -c src/umat.cpp -o "$b/abaqus"/umat_bridge.o
```

In the job directory's `abaqus_v6.env`, append both absolute object paths followed by `-lstdc++` to the installation's existing `link_sl` command. Preserve its placeholders and its string or tuple format. Abaqus can then compile the Fortran source with its configured compiler and link the C++ objects when the job is submitted. For a tuple-valued setting, append `("/absolute/path/homogenization.o", "/absolute/path/umat_bridge.o", "-lstdc++")`. The CMake archives are separate development targets. [Abaqus link customization](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEILGRefMap/simailg-c-envsys.htm)

```sh
abaqus job=single_element input=examples/single_element.inp user=src/umat.f interactive
```

This is a site-specific link recipe. The independently executed C++ and Fortran harnesses verify array layout and calling conventions in the tested GNU build. The Abaqus job and its output database have yet to be exercised in Abaqus.

## Example histories

![Four material point loading histories](examples/results/loading_histories.png)

| History | Behavior |
|---|---|
| [Axial strain ramp and hold](examples/results/ramp_hold.csv) | A ramp to 0.2% axial strain generates deviatoric stress. At fixed strain the axial stress relaxes toward a residual hydrostatic stress. |
| [Free heating](examples/results/free_heating.csv) | The stress-controlled point expands as temperature rises. The lower-expansion inclusions are in tension while the matrix is in compression, even with zero composite stress. |
| [Constrained heating, hold and cooling](examples/results/constrained_cycle.csv) | Zero total strain gives compressive macrostress during heating. The matrix RMS can relax during the hold and rise again near the end of cooling because the mismatch history persists. |
| [Combined loading](examples/results/combined.csv) | Axial strain, oscillating shear and a temperature cycle exercise nonproportional thermomechanical loading. |

The CSVs include strain and temperature, macrostress, each phase's axial and mean normal stresses and RMS equivalent stress, and the separate energy and power diagnostics. Regenerate the figure with `python3 examples/plot_histories.py "$b/results" "$b/loading_histories.png"`.

The model assumes small strain, perfect bonding, fixed microstructure and phase properties, and prescribed spatially uniform temperature at each point. Its principal limitations are the phase-uniform viscous mobility, uniform stress inside a comparison inclusion, and the reduced space of accessible viscous histories. The verification report gives the tested numerical error scales. Physical prediction accuracy requires evidence for the intended microstructure, loads and observables.
