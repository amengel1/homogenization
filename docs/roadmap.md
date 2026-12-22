# After the elastic reference

HCP1A ends at small-strain elasticity with fixed texture. Keep it selectable as a reference throughout development. The following stages are proposals. Verify the full Das and Ponte Castañeda derivation before implementing affine or nonlinear comparison equations. Mark synthetic parameters explicitly.

| Stage | Development and evidence needed to advance |
|---|---|
| HCP2 | Integrate basal and axial expansion about a stated reference temperature. Derive the affine localization, polarization, energy and all moment and temperature derivatives. Check identical expansion, free heating, zero expansion, constraint and reversal, layers and FE histories. |
| HCP3 | Define crystal axes, lattice ratio, slip systems, signs and rate law. Start with fixed strengths and full orientations. Verify the implicit local solve, consistent tangent, reversal, dissipated power, rollback, restart and time refinement. Add a uniform-strain comparison. |
| HCP4 | Implement prescribed affine incremental comparison data first. Verify offsets, moments and sensitivities against perturbations, layers and elastic limits before connecting to slip. |
| HCP5 | Develop second-order elastoviscoplastic closure and compare against first-order and single-crystal results. Check stationary equations, zero fluctuations, rollback, substeps, tangents and multiaxial creep, relaxation and reversal. Run the spatial comparison below. |
| HCP6 | Add hardening and temperature-dependent recovery. Derive admissible strengths and dissipation constraints. Verify interactions, zero-hardening limits, cyclic and thermal histories, restart and refinement. |
| HCP7 | Develop a separate finite-deformation law. Define conjugate measures, kinematics, rotations, state transport, texture and shape evolution. Test objectivity, positive Jacobians, rigid and unloaded rotation, small-strain recovery, path refinement and supported host calls. Keep the small-strain guard. |

## Proposed grain-resolved experiment

Generate periodic 3D Voronoi cells in a unit cube using recorded seeds. Compare equiaxed morphologies with volume-preserving affine stretches giving axis ratios 1:1:0.2. Keep one orientation per connected grain, wrapping periodic pieces together. Pair geometries and orientations across shape studies. First repeat the three weighted orientations across many grains. Next sample both a uniform texture and a specified fibre distribution. Store complete quaternions, including independent spins. Compute actual volume fractions from the mesh and send precisely those weights to the comparison model.

Assign each grain the rotated single-crystal stiffness at 298 and 773 K. Use compatible displacements and perfect interfaces. Impose periodic fluctuations about affine macroscopic strain, enforce opposite-face traction balance and eliminate rigid translation. Recover the effective tangent from six independent strains. Solve for the combination giving only σ33 = 100 MPa and add mixed shear. Check average stress, strain and boundary work. Repeat selected cases with uniform displacement and traction boundary conditions to measure finite-cell bias.

At fixed cells refine the mesh, for example 4, 8 and 16 elements per typical grain diameter. Quantify interface discretization by comparison to a conforming subset. Then raise grain counts from 64 to 512 to 4096 with at least five independent seeds per feasible size. Report changes in modulus, phase means, second moments and energy on each refinement. Separate discretization changes, boundary sensitivity and between-seed confidence intervals.

Weight quadrature points by physical volume. In the discrete case group by exact orientation. For continuous textures, use equal-solid-angle c-axis bins with antipodal identification and refine the bin width. Report occupancy and within-bin orientation spread. Compare both mean and conditional covariance of all stress components, between-class covariance, total covariance and their sum rule. For slip, bin in full orientation space modulo crystal symmetry. Compare to the same local law under the same histories. Repetition of one homogenized material over an FE patch checks the host transfer only. Spatial evidence requires resolving actual grain neighborhoods.
