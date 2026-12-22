# Homogenization at a material point

Two C++17 models predict macroscopic stress and phase statistics. Both expose independent three-dimensional small-strain UMATs.

| Model | Use it to study | First example |
|---|---|---|
| [Two-phase composite](models/two_phase/README.md) | A matrix with spherical inclusions, thermal mismatch, Norton flow, relaxation and history | [Four loading histories](models/two_phase/examples/results/loading_histories.png) |
| [Elastic HCP polycrystal](models/polycrystal/README.md) | Fixed orientations of Ti, Zr or Hf, temperature-dependent stiffness and stress fluctuations | [Three weighted orientations](models/polycrystal/examples/weighted.csv) |

## Build and run

Use CMake 3.16+, a C++17 compiler and, for HCP, Eigen 3.4+. The HCP tests use Python 3 with NumPy. The plots use Matplotlib. A Fortran compiler enables the two-phase native wrapper and its calling test. The following commands use a fresh build directory outside the source tree.

```sh
b=$(mktemp -d)
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release
cmake --build "$b" -j2
(cd "$b" && ctest --output-on-failure)
"$b/material_point" "$b/histories"
python3 models/two_phase/examples/plot_histories.py "$b/histories" "$b/loading.png"
export HCP_LIBRARY="$b/models/polycrystal/hcp.so"
python3 -B models/polycrystal/examples/demo.py --out "$b/ti"
```

Use `-DBUILD_HCP=OFF -DBUILD_FORTRAN_UMAT=OFF` for the standard-library-only composite, or `-DBUILD_TWO_PHASE=OFF` for HCP alone. Set `-DEIGEN3_INCLUDE_DIR=/path/to/eigen3` if Eigen has no package configuration. Use separate build trees for different configurations. The Linux shared objects export the same conventional `umat_` name. Load one material image per job. Nautilus requires its own prepared gateway.

## Reading and verification

- [Tensor conventions and model boundaries](docs/conventions.md) explain the shear permutation, state ownership and units.
- [Two-phase verification](models/two_phase/docs/VERIFICATION.md) covers reference histories, derivatives, restart and the original numerical evidence.
- [HCP verification and cost](models/polycrystal/docs/verification.md) separates the independent analytical checks from the ABI and solver comparisons.
- [Nautilus rerun](verification/nautilus/README.md) covers the installed material-point application and direct C3D8 solves.
- [Research index](research/README.md) distinguishes earlier derivations and challenges from the reconciled equations. The [roadmap](docs/roadmap.md) describes HCP2–HCP7 and the proposed spatial comparison.

Numerical agreement tests the implementation. Physical prediction for a particular specimen requires evidence about that material, texture and loading history.
