# HCP1C • Affine elastic grain realizations

This opt-in Python study compares native, spatially resolved Nautilus crystals and the
compiled full-moment HCP1A material point. Neither UMAT is loaded into the FE jobs.
Use the root build instructions for a fresh combined Release tree. Run from the
repository root with a dedicated empty output path on disk. Python optimization is
unsupported. Keep the same executable and library for the lifetime of a run.

## Environment

The tested environment used GNU time, Linux, C++17, Eigen 3.4, Python 3.14, NumPy
2.5.5, pandas 3.1.2 and SciPy 1.18.1. Plot and PDF regeneration also need Matplotlib
3.11.2, Lato regular and bold, and PyMuPDF 2.3.
For the spatial path use a trusted installed Nautilus executable with the flat
native oriented projected C3D8 profile, serial PETSc and MUMPS. The original run
used Release 01c54c0fe0ca230d56fc7ad09d4cb596d30ab09d. Compare the executable
digest with [the original run](RESULTS.md) before interpreting a replay.

```sh
# Pre-set B, R, TMPDIR and NAUTILUS to absolute, dedicated locations.
# NAUTILUS names the executable. B is the out-of-tree build.
export TMPDIR NAUTILUS
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HCP_LIBRARY="$B/models/polycrystal/hcp.so"
unset PYTHONOPTIMIZE
cmake -S . -B "$B" -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" -j2
ctest --test-dir "$B" --output-on-failure
python -B -m unittest discover -s studies/hcp1c -v
"$NAUTILUS" profiles
```

## Study commands

Use the host's normal admission and storage controls for computational jobs.
Use one writer per output root. The runner takes a shared per-user lock for
solves of 4,096 or more elements.
It polls memory before starting, defaults to 65% solver admission when the environment
has no explicit policy and allows one serial case at a time. It needs GNU time
at /usr/bin/time. Keep disk-backed scratch off the source tree.

```sh
python -B studies/hcp1c/study.py smoke --root "$R"
python -B studies/hcp1c/study.py pilot --root "$R"
python -B studies/hcp1c/study.py production --root "$R"
# After interruption, when no other writer is active
python -B studies/hcp1c/study.py resume --root "$R"
python -B studies/hcp1c/study.py reduce --root "$R"
python -B studies/hcp1c/study.py report --root "$R"
python -B studies/hcp1c/audit.py "$R" --raw "$R/raw"
```

Smoke uses four real control and pilot jobs. Pilot runs the 43 controls plus
one original E33 job at each resolution. Production and resume share the exact
same plan. FE work has a plan checkpoint and one atomic JSON gzip file per
successful ID under cases/. Check the scheduler fingerprint, identity.json
and attempts/ before restarting. An existing case must match the deck, requested
strain and config, and any retained arrays must match their digest. Changes to
the FE implementation, numerical dependencies or executable identities require
a new output root. Postprocessing can be regenerated independently. Use the same
revision to resume a campaign. If a job fails, keep its attempt folder for
diagnosis and move the reviewed failed attempt into a separate evidence directory
under interrupted/ before retrying. Reduction checks that recovered requests match
successful inputs and records outstanding attempts. The report requires a complete
run. To record source revisions, supply an optional provenance.json in the
output root before reduction with string keys `base`, `production` and
`nautilus` and the corresponding commit IDs. Reduction copies this metadata
to the generated tables. To regenerate just the report, copy the complete
generated data/ directory into a fresh output root and run the report command.

## Physics and interpretation

Use mm, N, MPa and kelvin. The reference volume is 1 mm³. Projected Hex8 replaces
the trace of the ordinary engineering strain by its element average. The in-house
NumPy eight-brick check forms the same discrete operator independently. For the
aligned layers, shear 12 has zero traction on the layer interfaces normal to 3.
The affine displacement is then an exact equilibrium field despite the shear
modulus change. Real host checks remain separate from the nine standalone tests.

The E33 experiment prescribes 0.001 only in the third normal component. Strong
lateral reactions result. T1, T3 and T45 instead compute all six engineering strains
for 100 MPa along the stated axis. T45 lies in the 1–3 plane. Every FE job is an
exterior displacement problem. Only the first moments of six virgin strains form
the columns of the apparent tangent. Combine the corresponding strains and stresses
at each accepted point before computing the outer products. The direct MIX load is
unused by the fit. The T3 direct solves at m = 4 check separate field reconstructions.

The FE model uses the first two axes of active scalar-first quaternions, native
engineering constants and a separate named section per grain. An identity single
crystal queried through the compiled material supplies each Ti stiffness. Invert the
material engineering matrix and use Sij = −νij/Ei. The compiled model independently
rotates each crystal internally using Mandel tensors. The full aggregate data use
the same physical fractions as the tessellation and sample-fixed ellipsoid axes.
No slip, expansion, temperature path or periodic fluctuation is applied.

The finite-cell tests share one texture draw. Ellipsoids and rectangular grains have
different environments. Changing aspect ratio also changes the outer specimen.
Five-block stacks probe end faces while changing grain count and repetition. Under
a common prescribed strain the minimum periodic energy on the same discrete space
should not exceed the affine energy within tolerance. For the synthetic control, follow the replay
instructions generated under data/ORTHO-8-v1/.

## Output dictionary

See [the reference results](RESULTS.md) for the original affine study.
The study writes data/ on reduction and report/ on regeneration. CSV numbers are in
the global sample frame. The component order is 11,22,33,12,13,23. Strain and
quaternion components are unitless. Shears in g12,g13,g23 are engineering strains.
All stresses, SDs and energy densities are in MPa. All raw stress products, variances
and covariances are in MPa². Tensor suffixes name the two physical stress components.
A blank metric or error means it is inapplicable to that row.

| File | Definition |
|---|---|
| inputs.json, orientations.csv, repeated.csv, assignments.csv | K, constants in MPa and dimensionless Poisson ratios, loads, weights and exact orientations. Permutation IDs are 0–99. Values are one-based texture rows by physical grain. Repeated maps use 32, 19 and 13 labels. |
| mesh-m*.csv.gz, decks/ | X-fast one-based IDs, connectivity and grain map for both shapes. Node coordinate i,j,k is (i,j,k)/(4m) scaled by diag(1,1,r)/cuberoot(r). See model.mesh for stacks. |
| responses.csv | One row per solve, prediction or reconstruction. FE denotes direct calls, reconstructed denotes basis combinations and HCP denotes the compiled comparison with m = 0. HCP uses perm = 0 as a population label. E_GPa is directional Young's modulus. transverse_plane uses the in-plane direction perpendicular to the load, transverse_y uses e₂. C33_GPa is confined stiffness. sd, within and between are roots of projected variance components for exact classes, with separate grain columns. For non-tensile cases the projection is e₃. |
| tangents.csv | Original columns in MPa, reported in load order without symmetrization. Manufactured columns are also in ORTHO-8-v1. |
| bounds.csv | Smallest eigenvalues in MPa of the symmetric part of each Ti tangent, the Voigt upper margin and Reuss lower margin in engineering strain coordinates. |
| moments.csv.gz, groups.csv.gz | Whole-cell upper triangles and independent grain or class first, raw and centered moments. Fractions equal mm³ for FE. Rows use one-based grain or orientation labels. Raw arrays precede any flooring. |
| distributions.csv | Means, sample SDs, ranges, quantiles, paired contrasts, Monte Carlo SE and approximate t intervals. P00 enters descriptive summaries and is excluded from MC error estimates. Random-only intervals are conditional on one texture. Small fine-mesh samples are exploratory. |
| neighborhoods.csv.gz | Orientation moments pooled by assignment and position for E33 at m = 4. Inside means indices 1 or 2 along every zero-based grid direction. same_run is the variance among grain means within an assignment and class. across is variance of the class mean across assignments. Each is weighted by actual occupancy. |
| sections.csv.gz | For T3 one unaveraged Gauss plane above the mid-plane of y at each mesh. Coordinates in mm. Element IDs start at 1 and native points at 0. |
| cases.json.gz, identity.json, provenance.json | Inputs, configurations and output digests, backend receipts, source revisions, dependency hashes and machine profile. Rebuild each deck from cell and requested strain with model.deck. Regenerate its job file using model.config. |
| timing.csv, checks.csv, summary.json, hashes.json | Solver subprocess wall time in s, KiB peak RSS, bytes at return, sampled headroom, free residual in N, scaled errors, selected IDs, aggregate checks and readback fingerprints. |
| ORTHO-8-v1/ | Independent synthetic case, axes, maps, tolerances, homogeneous controls and instructions. |

Residuals use max absolute differences divided by the scale in moments.py and
host.py. The main limit is 2e-9. The PSD threshold is 1e-12 times the squared
stress norm with a 1 MPa² floor for FE. For the independent stiffness table the
scale is 180 GPa. Uniform orientation reference E values have a 5.1e-7 GPa
absolute tolerance from printed precision. Tensor component errors, mixed-load
work, reaction work, raw subtraction, class sums and covariance eigenvalues are
checked prior to interpretation.
