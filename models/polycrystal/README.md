# Elastic HCP polycrystals

Stretch a titanium sample to 100 MPa along axis 3. How much stress does each orientation carry? The [weighted example](examples/weighted.csv) assigns relative volumes 5, 3 and 2. Under that load at 298 K, the three mean axial stresses are 105.029313, 93.297843 and 97.479953 MPa. Their volume average is 100 MPa. Each row denotes an orientation class. Many spatial grains may belong to it.

This is the current companion to the [archived illustrated derivation](../../research/polycrystal/HCP-Guide.pdf). The fixed-texture law is reversible, linear in strain and restricted to small displacements in a fixed frame. Temperature changes the stiffness. The model has no expansion, slip, phase transformation, hardening or heat generation. The 773 K examples illustrate elasticity alone.

## Reproduce the experiment

From this directory with Eigen 3.4, a C++17 compiler, CMake, Python, NumPy and Matplotlib, run

```sh
b=$(mktemp -d)
make check BUILD="$b"
make demo BUILD="$b"
export HCP_LIBRARY="$b/models/polycrystal/hcp.so"
python3 -B examples/demo.py --grains examples/weighted.csv --out "$b/weighted"
python3 -B examples/demo.py --grains "$b/results/grains.csv" --out "$b/replay"
python3 -B examples/demo.py --uniform 24 --out "$b/uniform"
python3 -B examples/cube.py --out "$b/cube"
```

The [root build](../../README.md) produces the same library. Always set HCP_LIBRARY explicitly when using Python directly. The [driver](examples/demo.py) first obtains the engineering tangent at zero strain. It solves the six-component system for a uniaxial stress, allowing the other five strains to relax. At each temperature the sphere, oblate ellipsoid and exact laminate use the same orientations. Inspect summary.csv, the per-orientation CSVs, the tangents, and histograms.pdf, six_components.pdf and orientation.pdf.

The default 500 normalized Gaussian quaternions use seed 2021. Replay another sample with `--seed 7`. The 298 K spherical modulus of 115.195545 GPa reflects that particular default finite sample. Uniform integration gives 114.701405 GPa. The latter uses n Gauss points in cos θ and 2n equally spaced azimuths. A spin around the crystal c-axis leaves hexagonal elasticity unchanged. Slip calculations will need the missing spin distribution. Retain the complete input quaternions.

## One point and its card

From the same directory with HCP_LIBRARY set, use

```sh
PYTHONPATH=examples python3 -B - <<'PY'
import numpy as np
from point import call, load_grains, properties
g = load_grains("examples/weighted.csv")
p = properties(g, mode=1)
J = call(p, np.zeros(6), 298.)[1]
e = np.linalg.solve(J, [0., 0., 100., 0., 0., 0.])
stress, tangent, dsdT, energy, means, raw = call(p, e, 298.)
print(e[2], means[:,2], raw[0,2,2] - means[0,2]**2)
PY
```

Expect axial strain 0.00079308482136. The last number is the conditional variance in MPa². For an arbitrary specimen, supply CSV columns `weight,qw,qx,qy,qz`. Rotations are active, scalar-first and map the crystal to the sample, with the c-axis initially along 3. The preprocessor writes a card with eight constants per full line. All data enter the UMAT through PROPS.

| PROPS, one-based | Meaning |
|---|---|
| 1 | 1 Ti 4–923 K, 2 Zr 4–1073 K, 3 Hf 4–298 K |
| 2 | Integer angular order 4–32 per shape panel, default 12 |
| 3 | Output mode from the table below |
| 4–6 | Physical semiaxes, positive ratio up to 10⁶ or exactly one zero for the laminate normal |
| 7–10 | Shape quaternion, independent of the crystal orientations |
| 11 onward | N records of positive weight and quaternion, NPROPS = 10 + 5N |

| Mode | NSTATV | Contents per orientation |
|---|---|---|
| 0 | 6N | Six physical means, also selected by moments=False |
| 1 | 27N | Means followed by 21 raw moments, default or moments=True |
| 2 | 0 | Macroscopic output only. Omit *DEPVAR and SDV requests. Python returns None for both arrays. |

Use either `mode` or `moments`. Exact widths are checked. The installed Nautilus profile accepts zero extent. Use mode 0 when a host requires state storage. The six components follow 11 22 33 12 13 23. Pack the upper triangle by rows, so position 18 of a full block is the raw 33,33 moment. Both indices carry physical shear scaling. The host supplies engineering shear. See [tensor conventions](../../docs/conventions.md).

## Follow the equations

Read [hcp.cpp](src/hcp.cpp), [card.cpp](src/card.cpp) and the [UMAT boundary](src/umat.cpp) beside pages 2–7 of the guide. Symbols follow [Das and Ponte Castañeda (2021)](https://doi.org/10.1016/j.jmps.2020.104202), §2.3, with compliance S replacing comparison compliance and zero polarization. The affine stress offsets and reference polarization term vanish. This specialization uses strain and elastic energy.

1. **Crystal.** Fisher and Renken, Physical Review 135 (1964), A482–A494, Table IV, supplies complete unstarred rows for c11, c33, c44, c66 and c13. Each stored unit is 100 MPa. Set c12 = c11 − 2 c66. Interpolate stiffness, use the right slope at knots and the left at the final knot. Invert to get S and use dS = −S dL S. Extrapolation is rejected.
2. **Shape, Eq. (37).** For a normal ξ let N map v to sym(v ⊗ ξ) in Mandel coordinates. Average q = L − L N (Nᵀ L N)⁻¹ Nᵀ L to get Q. For physical shape tensor Z, uniform directions u map to normalized Z⁻¹u. This absorbs the determinant and inverse-cube weight. One zero axis reduces the integral to its normal. Check angular refinement for extreme shapes.
3. **Self-consistency, Eqs. (36), (38)–(40).** With Δᵣ = Sᵣ − S̃, Bᵣ = (I + Q Δᵣ)⁻¹ and Tᵣ = Δᵣ Bᵣ, drive the weighted average of Tᵣ to zero. This avoids inverting a singular laminate Q. Mean stress is Bᵣ σ̄. Positive-definite solves and a relative residual below 2e-13 guard the iteration.
4. **Statistics, Eq. (41).** At fixed σ̄, the derivative of σ̄ᵀ S̃ σ̄ with respect to Sᵣ is the phase fraction times its raw second moment. Q also changes, with δQ = −⟨q δS̃ q⟩. For P(X) = Σ cᵣ Tᵣ X Tᵣ and A(X) = ⟨(q − Q) X (q − Q)⟩, the forward operator is I − PA. Solve the adjoint (I − AP)Y = σ̄ σ̄ᵀ. Then the raw moment is Bᵣ Y Bᵣᵀ. Subtract the outer product of the phase mean to obtain covariance. The laminate has A = 0.

## Lifetime and host behavior

In [C++](include/hcp.hpp) use `hcp::update` for a direct call. For repeated strains construct `hcp::Prepared op(props, count, kelvin)` and call `op.apply(engineering)`. The object owns its data, has no mutators and can be shared by concurrent readers. Construct a new object whenever temperature, metal, quadrature, shape, mode or orientation records change. There is no shared cache. Only full mode retains the angular terms needed for the adjoint. Every UMAT trial prepares from its inputs.

For low-level derivative work, keep a named medium alive and unchanged while any sensitivity borrows it. Moving or assigning the medium can invalidate the correspondence between its directions and the stored kernels. The compiler rejects temporary media. Prepared owns its medium and cannot be copied or moved.

```cpp
const auto medium = hcp::prepare(props, count, kelvin);
const hcp::Sensitivity sensitivity(medium);
const auto slope = sensitivity.complianceSlope();
```

The [Abaqus/Standard UMAT interface](https://docs.software.vt.edu/abaqusv2025/English/SIMACAESUBRefMap/simasub-c-umat.htm) defines the step flags. This adapter supports the GNU Linux convention with 32-bit integers, binary64 arrays and trailing by-value size_t length 80. Use NDI=NSHR=3 and NTENS=6. Nonzero JSTEP(3) is fatal. KINC=0, nonzero JSTEP(4) or zero duration returns only DDSDDE at beginning TEMP. An ordinary positive-duration trial, including zero DSTRAN, evaluates STRAN + DSTRAN at TEMP + DTEMP. Start stress-free. At fixed strain DDSDDT includes the effective compliance slope. SSE = ½ σᵀ ε. Dissipation and heat channels vanish.

Failure leaves candidate arrays and energies intact. For finite inputs, overflow of the endpoint strain, elastic response or requested stress moments reduces PNEWDT to the smaller of its incoming value and 0.5. The means-only and macro modes skip the quadratic moment solve. Extreme stresses are scaled to unit magnitude for the adjoint so its convergence test remains meaningful. The quadratic scale is restored before localization. Invalid configuration, temperature or a failed comparison solve sets zero, which stops the tested Nautilus profile. This fatal signal is host-specific. Abaqus behavior and linkage remain untested. See [host reproduction](../../verification/nautilus/README.md) and [numerical evidence](docs/verification.md).
