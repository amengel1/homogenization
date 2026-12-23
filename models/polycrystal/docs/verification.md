# HCP1A numerical verification

Mandrake used GNU C++ and Fortran 15.2.0, Eigen 3.4.0, Python 3.14.4, NumPy 2.5.5 and Matplotlib 3.11.2. BLAS and OpenMP were limited to one thread. The [root suite](../../../README.md) exercises the API, direct equations, failures, reference and independent NumPy brick. Use the [Nautilus recipe](../../../verification/nautilus/README.md) for the separate installed-host study.

## Checks and thresholds

| Check | Criterion and observed scale |
|---|---|
| Spherical Q | Isotropic Eshelby relative error 2.03e-15, limit 2e-12 |
| Six exact laminate loads | Maximum normalized error 5.24e-16 including phase means and vanishing fluctuations, limit 2e-11 |
| Thin shape | Monotone stiffness error down to 4.74e-6 at thickness 1e-4, limit 4e-5 |
| Triaxial shape | Direct Das weight vs mapped Q 4.67e-10 relative or less, limit 1e-7. Orders 12 and 20 differ by 1.50e-11 in stiffness |
| Stress, strain and energy averages | Relative errors below 4e-14 including fluctuation energy, limits 2e-12 to 3e-12 |
| Eq. (41) | At fixed macrostress perturb each of 21 symmetric compliance entries by ±2e-10 MPa⁻¹, halving the mirrored increments off diagonal. Three phases across triaxial, spherical and laminate cases give maximum relative error 1.19e-10, limit 3e-8 |
| ABI derivatives | Centered strain error 4.10e-13 relative and interior temperature error 1.55e-11 MPa/K, limits 1e-8. One-sided knot tests use relative 1e-6 and absolute 2e-9 MPa/K |
| Bounds and symmetry | All three metals passed matrix Voigt and Reuss bounds. Smallest tested eigenvalue margin exceeded 3.6 MPa. Rotation, permutation and split weights use 1e-10 relative plus 2e-9 absolute |
| Nautilus | Eight station tension errors below 9e-14 MPa in mean stress and 2.01e-11 MPa² in raw moments. Patch errors below 1.5e-13 MPa and 4.01e-11 MPa². Raw energy errors below 1.2e-16 MPa |

The 2e-13 internal relative residual and derivative stopping criteria leave room for amplified roundoff in matrix products. The finite differences also incur truncation and subtraction error. The covariance test permits negative eigenvalues only within 1e-12 times macroscopic stress norm squared. The demo tests this bound before flooring roundoff for square roots and retains unmodified covariance in the CSV. The [host script](../../../verification/nautilus/run.py) uses physical absolute floors near zero and relative 1e-11 elsewhere. Failure and query probes compare every protected output to its original sentinel.

All 14 numerical CSVs of the seed-2021 demonstration were compared to the original delivery. The rotations and all six tangents matched exactly. Maximum absolute discrepancy was 1.01e-9 or less in the per-orientation tables, and 2.94e-14 or less in the summary. These last-place differences appear in the untouched replay too. Small differences in floating-point strain solution and rounding of the printed columns propagate to the squared stresses. The integrated and untouched Mandrake replays agreed.

## Texture and shape convergence

For a uniaxial stress of 100 MPa, the independent stiffness-form isotropic spherical reference agrees with the integrated tangent to relative 1.07e-14 or better. The reference uses separate Ti constants and two scalar projections. The oblate result tests numerical convergence of this model.

| T (K) | Shape | E3 (GPa) | Between SD (MPa) | Within RMS SD (MPa) | Total SD (MPa) |
|---:|---|---:|---:|---:|---:|
| 298 | Sphere | 114.701405 | 3.231600 | 3.934799 | 5.091747 |
| 298 | 1:1:0.2 | 115.154047 | 0.488775 | 2.393722 | 2.443114 |
| 773 | Sphere | 82.089577 | 6.948952 | 8.803123 | 11.215298 |
| 773 | 1:1:0.2 | 83.474861 | 0.993760 | 5.027481 | 5.124756 |

At fixed shape order 12, c-axis orders 16 and 24 changed E3 by less than 6e-14 GPa and the three spreads by less than 3e-13 MPa. Holding c-axis order 24 fixed, shape orders 12 and 20 changed the spreads by less than 6e-12 MPa. Shape order 6 changed the within spread by up to 0.00155 MPa. For paired random seeds 0–9 at 298 K the sample SD of spherical E3 was 1.524, 0.466 and 0.178 GPa for 50, 500 and 2,000 orientations. Finite sampling accounts for the difference between the random demonstration and the uniform integral.

From the repository root, with b and HCP_LIBRARY as in the [build instructions](../../../README.md), run

```sh
export PYTHONPATH="$PWD/models/polycrystal/examples"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B models/polycrystal/tests/check_hcp_step1.py --seeds 10
python3 -B models/polycrystal/tests/convergence.py > "$b/convergence.csv"
# Optional historical comparison. STEP1 is the untouched, unpacked project input.
bash verification/benchmark.sh "$STEP1" "$b/timing"
```

## Costs

The [driver](../../../verification/benchmark.cpp) uses identical normal draws across C++ versions, two warmups, 12 timed calls per cell, C++17 -O2 -DNDEBUG and one thread on an Intel Core Ultra 7 270K Plus. It covers 3, 50, 500 and 2,000 rows, sphere and oblate, fixed 298 K and alternating 298/773 K. Original medium timing excludes sensitivity preparation. Integrated preparation includes the temperature slope. Alternating reuse selects between two separately prepared operators.

| 500 rows at 298 K, median µs | Original direct | Integrated direct | Prepare | Apply prepared |
|---|---:|---:|---:|---:|
| Sphere, full | 2033 | 1834 | 1590 | 233 |
| Sphere, means | 1799 | 1599 | 1588 | 8.93 |
| Sphere, macro | — | 1589 | 1589 | 0.10 |
| Oblate, full | 3206 | 3101 | 2658 | 429 |
| Oblate, means | 2809 | 2667 | 2650 | 8.89 |
| Oblate, macro | — | 2656 | 2653 | 0.10 |

The full spherical direct range was 1822–1848 µs and prepared application took 231–244 µs. The separate Python benchmark uses the seed-2021 NumPy sample. Median inclusive full spherical latency at 500 rows was 1933 µs with 1841 µs in the ctypes invocation. Timer, allocation, symbol lookup and decoding contribute to the remaining time. Short timings are machine-dependent. In one eight-brick run, wall times including startup and output were 0.82 s with one assembly worker and 0.54 s with two. Both runs produced identical physical CSVs.

At 500 rows a STATEV copy uses 108,000 bytes for full mode, 24,000 for means and zero for macro. For 10,000 fully integrated bricks that is 8.64, 1.92 and 0 GB per copy. These are estimates excluding solver workspace, candidate duplication and files. A prepared sphere retains 769,584, 585,264 or 1,264 bytes respectively including vector capacity, excluding allocator overhead and temporary storage. It can be shared across identical points. The direct UMAT prepares afresh on each call. A future batch API could group identical cards and temperatures, or reuse quadrature across temperatures while recomputing the medium and derivatives.

This evidence tests equations, convergence and interoperability. It does not establish microstructural prediction accuracy or qualify a production solver configuration.

## HCP1A-R1 corrective checks

The C++ suite checks at compile time that Sensitivity borrows mutable or const lvalues and rejects both kinds of rvalue. Prepared owns its medium, cannot be copied or moved and remains usable after an overflowing trial. A deliberately noncontracting operator exercises the fatal iteration limit.

For the weighted 298 K example, apply strain only in 11. These are binary64 range probes without physical meaning.

| Strain | Expected outcome |
|---|---|
| 1e150 | Mode 1 requests cutback when the adjoint moment exceeds range. Modes 0 and 2 give finite responses. |
| 7.9e148 | The full-mode adjoint fits, but the second orientation's 11,11 raw moment overflows. Request cutback. |
| 1e200 | Energy overflows in every mode. Request cutback. |

The ABI suite also checks addition of two finite strains that overflows, preservation of incoming PNEWDT = 0.25, unchanged candidate arrays and scalar channels, a normal retry and fatal temperature rejection. For a mixed load scaled by 1e100 and 1e-100, raw moments must scale quadratically. These representable cases expose overflow or underflow in the squared iteration norm. Stress magnitudes outside 1e-70 to 1e70 MPa (excluding zero) use a unit-scale adjoint with the same 2e-13 tolerance and iteration limit. The ordinary solve and the forward temperature derivative retain their original scaling.
