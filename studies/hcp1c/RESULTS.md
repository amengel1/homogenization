# HCP1C • Elastic grain realizations

The original 637 affine jobs used the HCP1A library from Homogenization
79c81cc6fda7894dbcba223a6b6002e30660304e. The serial-hdf5 Nautilus build
01c54c0fe0ca230d56fc7ad09d4cb596d30ab09d reported 0.1.0 Release. Its installed
executable SHA-256 was d3bb2f56b30236f9f0a88fdb0ac6d7ffb6ab2f64281e028eb43825ea30f09709.
The HCP shared object SHA-256 was 7508c1ee9acfc8a6761527cc08b6bd7b3e2266a45f98c773bb4e8bd0cee4fd79.
Dense controls used 81 active degrees of freedom. Larger decks used serial PETSc 3.24.4
and MUMPS 5.8.2. Oriented sections required complete CSV output.

## Through-thickness tension

The original arrangement uses 64 equal grains and m = 8. Axial scatter uses
physical point stresses for FE and unconditional moments from HCP1A.
Each path solves its own six-component compliance problem at 100 MPa.

| K | Ratio | E₃ FE, GPa | E₃ HCP, GPa | SD FE, MPa | SD HCP, MPa |
|---|---|---|---|---|---|
| 298 | 1 | 117.087 | 116.400 | 6.107 | 5.636 |
| 298 | 0.2 | 117.266 | 116.780 | 3.895 | 2.696 |
| 773 | 1 | 86.453 | 84.409 | 12.705 | 11.962 |
| 773 | 0.2 | 87.035 | 85.627 | 7.949 | 5.502 |

From m = 4 to 8 the axial SD changes by at most 0.070 MPa. The flat specimen
gives about 44% more scatter than the model at both temperatures. At 773 K
the between-orientation component accounts for 42.22 MPa² of the FE variance
and 1.28 MPa² in HCP1A. A single grain per orientation limits this comparison.
For in-plane tension the FE SD rises with flattening, from 12.85 to 15.75 MPa
at 773 K. The trend depends on direction.

## Confined strain

P00 and 99 random permutations use identical rotations across shapes and
temperatures. At m = 4, ε₃₃ = 0.001 with the five other strains zero, every
paired assignment gave higher C₃₃ and smaller pointwise axial SD on flattening.
The values after ± are sample standard deviations across the 100 assignments.

| K | Ratio | C₃₃, GPa | Axial SD, MPa |
|---|---|---|---|
| 298 | 1 | 166.467 ± 0.035 | 5.491 ± 0.348 |
| 298 | 0.2 | 166.610 ± 0.020 | 3.781 ± 0.405 |
| 773 | 1 | 143.515 ± 0.092 | 8.261 ± 0.558 |
| 773 | 0.2 | 143.903 ± 0.052 | 5.563 ± 0.623 |

Pooling all 100 positions at fixed orientation in the 773 K flat cell gives
4.53 MPa conditional RMS SD versus 3.26 MPa for HCP1A. Placement explains
60% of this pooled FE conditional variance. The three-class experiment gives
separate within-grain, among-grain and across-placement contributions.

At 773 K and m = 4, returning the flat P00 array to a cubic outer shape
by stacking five copies changes C₃₃ from 143.897 to 143.660 GPa, compared to
143.500 GPa for the original cube. Repetition changes the grain count and
end neighbors. No unique morphology effect can be assigned.

Use the [replay instructions](README.md) for assumptions, controls and
the complete data schema. These finite elastic computations do not establish
material validation or texture convergence. Periodic replay after independent
review is still required to assess the effect of the affine exterior.
