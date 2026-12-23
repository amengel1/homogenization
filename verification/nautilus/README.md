# Installed Nautilus comparison

Run from the repository root on Linux after reviewing both user routines, their headers, the preparation script and dependencies. Use a consistent installation with GNU C++ and GNU Fortran support, the external gateway, dense backend, point driver and ordered threaded assembly. The tested installation was the Mandrake serial-hdf5 build of `01c54c0fe0ca230d56fc7ad09d4cb596d30ab09d`. Its command-line programs must precede older copies on PATH.

```sh
# Set NAUTILUS_PREFIX to the chosen installation, b to the combined CMake build.
export PATH="$NAUTILUS_PREFIX/bin:$PATH"
export HCP_LIBRARY="$b/models/polycrystal/hcp.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
bash verification/nautilus/prepare.sh "$work/jobs"
python3 -B verification/nautilus/run.py "$work/jobs" > "$work/comparison.json"
```

Override EIGEN for the Eigen include directory. The [preparation script](prepare.sh) builds independent images and sidecars with nautilus-prepare. The [comparison](run.py) passes the image digest and explicit invocation trust, checks runtime admission and reads the accepted CSV frames. Use a fresh directory on every run. Keep the receipts beside the images. The standalone reference uses the ordinary CMake library, separate from the admitted gateway images.

## What was checked

- **Material point.** nautilus-point accepts four strain and temperature knots with an independent finite-difference tangent test. The script compares all 36 entries to the standalone tangent plus stress, strain, temperature, raw energies and all 81 slots.
- **Original deck.** Running the [delivered cube](../../models/polycrystal/examples/cube.inp) unchanged first gives `cube.inp:31:1 [INP_MALFORMED] keyword requires explicit NAME (*Step)`. The [equivalent input](tension.inp) replaces `*Step, nlgeom=NO` with `*Step, name=TENSION, nlgeom=NO`. A string equality check enforces the single change. The runner expects that diagnostic on this revision. It also verifies that a deliberately invalid 999 K Ti case stops at runtime without a retry.
- **Traction.** In fixed-frame-projected-virgin-v1 the receipt confirms TEMP = 298 K and zero increment. There is no expansion card. The 25 constants specify the same three orientations as the standalone point. Node 1 removes translation, node 2 removes rotations about 2 and 3, and node 4 removes rotation about 1. An upper triangular displacement gradient satisfies those six restraints for arbitrary symmetric strain. Opposite sets of four 25 N forces give 100 MPa on a 1 mm² face. All eight points, reactions, applied loads and nodal displacements are checked. The raw energy CSV supplies SSE, SPD and SCD.
- **Thermal patch.** In fixed-frame-projected-nodal-fields-v1 the 2 × 2 × 2 unit-brick patch has exterior affine displacements and a free central node. Apply all three shears, heat to 612 K at fixed strain, unload, then reload at 298 K. Compare every point and nodal force including edge and corner face shares. Modes 0, 1 and 2 use 18, 81 and zero state entries. Full mode uses one and two assembly workers, confirmed from the receipt. The physical CSVs must match byte for byte.
- **Two-phase history.** The original [displacement](displacement-cube-dyadic.inp) and [force](force-cube-dyadic.inp) decks, [standalone reference](reference.cpp) and [comparison](two_phase.py) were recovered from the earlier verification work. Use the relocated implementation and replay accepted times including the thermal reversals. Check all 23 state entries, stresses, energies, strains and axial reactions.

The strain-controlled patch and tension cube contain copies of a homogenized law. A [spatial comparison](../../docs/roadmap.md) would resolve distinct grains. The [independent NumPy brick](../../models/polycrystal/tests/check_cube.py) exercises its own stiffness assembly. These tests give no Abaqus execution evidence.
