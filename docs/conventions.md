# Mechanical tensor conventions

The shared analysis convention **Mandel12** uses the orthonormal symmetric basis in 11, 22, 33, 12, 13, 23 order. All three shear entries of a tensor carry a factor of √2.

| Boundary | Order | Shear stress | Shear strain |
|---|---|---|---|
| Two-phase C++ and its restart | 11 22 33 23 13 12 | √2 σ | √2 ε |
| HCP C++ comparison medium | 11 22 33 12 13 23 | √2 σ | √2 ε |
| UMAT, HCP point input and response, HCP CSV | 11 22 33 12 13 23 | σ | 2 ε |

Let A map a stress column between conventions. The strain map is the inverse transpose, preserving stress power. The temperature column transforms by A. The tangent, raw stress moment and covariance all transform as A X Aᵀ. [Conversion functions](../tools/tensors.py) and a [mixed-shear test](../verification/conventions.py) exercise both directions. For example, to go from Mandel12 to the host, A is diagonal with three ones and three factors of 1/√2. DDSDDE is column-major at the ABI.

Tension is positive. The examples use MPa, seconds and absolute kelvin, with mm and N for the cubes. Stress second moments have units MPa². SSE here is energy per volume in MPa. The two-phase model owns its eigenstrains, while HCP1A has none. Omit host expansion for these examples. The two-phase legacy deviators, 21 history coordinates and two energy integrals retain their [own order](../models/two_phase/README.md#inputs-and-history). The conversion utility acts on observables only. HCP STATEV holds derived output and can be recomputed.
