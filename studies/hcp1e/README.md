# Paired tensile response of 64 titanium grains

## Design before solves

Keep HCP1C's 64 equal-volume active orientations and assignments P00 through
P10 at 773 K. Use both r = 0.2 and r = 1 for every map, blocking by map.
Use the projected C3D8 cell in HCP1D with affine and periodic displacement
conditions, six independent virgin strain columns of 0.001, and a seventh
direct MIX load withheld from the fit. Use mm, N, MPa and host order
11, 22, 33, 12, 13, 23 with engineering strain and physical stress shears.
Invert each raw 6 by 6 matrix for [0,0,100,0,0,0] MPa. Superpose the
six fields before measuring spatial variance. Lateral and shear strains
are free. Compare energy only at the same imposed strain.

Start with m = 2 elements per grain edge on P00, including the independent
flat-cell sparse assembly. Check the m = 4 P00 anchor against HCP1D at
the same mesh. Use m = 4 for all maps (308 jobs). Repeat P01 and P02 at
m = 2 to assess mesh dependence. Do not extrapolate to a fine mesh.
Keep all HCP1D physical and solver checks. For the historical and independent
controls use rtol 1e-9 and absolute floors of 1e-6 MPa for stiffness,
1e-8 MPa² for stress covariance and 1e-12 for tensile strain.

Primary contrast is periodic minus affine spatial SD of axial stress in
each shape. Report individual changes, positive counts and the P00 rank
relative to P01–P10. Use P01–P10 exclusively for sample means, sample SDs
and two-sided 95% Student intervals (9 degrees of freedom). Treat the ten
seeded draws as independent placements conditional on the fixed texture,
with approximately normal paired differences. Intervals are descriptive,
without multiplicity adjustment. Include E3, mean axial stress, between-
and within-grain axial population variance, gaps to matching HCP1A and
paired shape differences. One texture and the joint change of external
and grain geometry restrict interpretation.

## Reproduce the grid

Use the HCP1C and HCP1D environments with a fresh combined Release build
of this repository. Point HCP_LIBRARY at that build's hcp.so. Keep NAUTILUS
and the matching Python reader fixed for the entire grid. Use serial
PETSc/MUMPS, Python assertions, single math threads, Linux GNU time,
NumPy, SciPy and pandas. See the [matched-cell verification](../hcp1d/README.md)
for the independent RVE checks. Neither user routine is loaded by the FE jobs.

Start in the repository root. Set RUN to an empty dedicated external directory,
and RVE to the matching Nautilus source. Use the equivalent
installed Python package path if necessary. If available, set HISTORY to
an independently verified HCP1D run directory containing its selection and
case records. These historical results are external. Without them leave
HISTORY unset and report the historical comparison as unassessed. Follow host admission and lock
rules for each invocation. HCP1D's worker checks memory and disk per solve.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$PWD/studies/hcp1d:$PWD/studies/hcp1c:$RVE/python:$RVE/tools"
h=studies/hcp1d
s=studies/hcp1e
python -B -m unittest discover -s "$s" -v
mkdir "$RUN/provenance" "$RUN/source"
python -B -c 'import reduction, sys, pathlib; reduction.inputs(pathlib.Path(sys.argv[1]))' "$RUN/provenance"
python -B "$h/selection.py" "$RUN/provenance" > "$RUN/selection.json"
python -B "$h/oracle.py" "$RUN/selection.json" > "$RUN/oracle.json"
if [ -n "${HISTORY:-}" ]; then
    cmp "$RUN/selection.json" "$HISTORY/selection.json" || exit 1
    mkdir "$RUN/history"
    cp "$HISTORY"/cases/ti-773-r*-m4-p00.pair.json.gz "$RUN/history/"
fi
cp "$h"/{fields,paired_study,selection}.py "$RUN/source/"
python -B "$s/placement.py" "$RUN" 2 0
python -B "$s/placement.py" "$RUN" 4 0
PYTHONPATH="$s:$PYTHONPATH" python -B -c 'from assess import anchors; from pathlib import Path; import sys; anchors(Path(sys.argv[1]))' "$RUN"
~~~

The anchor check compares both historical m = 4 matrices, matched T3 strain
and covariance when supplied. Stop on any discrepancy. Never substitute
fresh output for a missing historical case. Then run the remaining maps.

~~~sh
for p in {1..10}; do
    python -B "$s/placement.py" "$RUN" 4 "$p" || exit 1
    if [ "$p" -le 2 ]; then
        python -B "$s/placement.py" "$RUN" 2 "$p" || exit 1
    fi
done
~~~

One writer owns the output tree. After an interruption, stop and inspect
attempts. Preserve each unresolved attempt separately before repeating the
same invocation. Completed job reuse checks identity and station hashes.
A map is complete only when both shapes have both boundary conditions and
all seven direct jobs each. Preserve the individual receipts on interruption.

## Readback

~~~sh
python -B "$h/witness.py" "$RUN" "$RUN/witness"
python -B -c 'from host import atomic; from reference import response, population; from pathlib import Path; import sys; atomic(Path(sys.argv[1]), {str(r):response(population(),773,r,"T3") for r in (.2,1.)})' "$RUN/reference.json"
python -B "$s/assess.py" "$RUN" --write
python -B "$s/assess.py" "$RUN"
~~~

The last command is offline. It requires no station arrays, executable or
compiled material. It audits the compact conditional cross-load witnesses,
reconstructs raw stiffness and mixed and tensile fields in moment form,
checks the coarse assembly, compares the anchor, and recomputes every data
table. The direct station replay and the HCP1A call require the live stage.

The data directory holds six CSVs. Responses give absolute values and
FE minus HCP1A gaps. Paired gives the individual map values, changes and
flat minus equiaxed contrasts. Summary gives P01–P10 mean, sample SD,
95% interval, limits, positive count, P00 and count below P00. Signs on
nominally zero mean-stress differences reflect floating-point residuals.
Reference gives the two HCP1A predictions. Stiffness lists raw matrices
(stress row then strain column in MPa), all relaxed strain and stress
components and relative MIX errors. Checks lists numerical and resource
diagnostics per direct job, with units as in HCP1D.
