# Matched affine and periodic titanium cells

This is an opt-in, local comparison on the HCP1C model. The fixed 64-grain texture,
crystal law, load definitions and arrangement seed come from the prior study.
The geometry is a unit volume of shared-node rectangular grains. Scaling both
grain and outer geometry changes two aspect ratios simultaneously. All 64
grains have equal volume. Use mm, N, MPa, K and host order 11,22,33,12,13,23.
Strain shears are engineering values. Stress shears are physical components.
No expansion, slip or plastic history is present.

## Numerical comparison

For the fixed 773 K flat P00 cell at m = 8, the original study used
Nautilus revision `c9c562923fc7f0e0798992bcee9184130237198e`.
At 100 MPa along axis 3 with all other stresses zero, the axial stress
standard deviation increased from 7.949 MPa (affine) to 9.366 MPa
(periodic). The corresponding moduli were 87.035 and 85.897 GPa.
At matched confined strain E33 = 0.001, energy density decreased from
0.0719060 to 0.0715906 MPa. The additional placements used confined
strain only. One fixed texture and simultaneous changes of grain and
specimen shape limit interpretation. These calculations establish
neither material validation nor representative volume convergence.

## Environment and selection

Use a clean combined Release build from the root README. Set HCP_LIBRARY
to its new models/polycrystal/hcp.so. Set NAUTILUS to the absolute path of a
single Release executable from the reviewed RVE1-ORTHO source. Use serial
PETSc with MUMPS. Point RVE to that same source and PRIOR to the HCP1C
data directory. The comparison uses Python with assertions, NumPy, SciPy,
pandas and GNU time at `/usr/bin/time` on Linux. Report generation uses Matplotlib with Lato and PyMuPDF.
Set TMPDIR,
XDG_CACHE_HOME and MPLCONFIGDIR on disk and allow one solve at a time.
Choose fresh directories RUN and PRIOR outside the checkout. To regenerate
the HCP1C assignment and orientation tables, run the following from the
repository root. If using existing tables, omit creation of PRIOR and the
call to reduction.inputs.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export PYTHONPATH="$PWD/studies/hcp1c:$RVE/python:$RVE/tools"
s=studies/hcp1d
mkdir "$RUN"
mkdir "$PRIOR"
python -B -c 'from pathlib import Path; import reduction, sys; reduction.inputs(Path(sys.argv[1]))' "$PRIOR"
python -B "$s/selection.py" "$PRIOR" > "$RUN/selection.json"
python -B "$s/oracle.py" "$RUN/selection.json" > "$RUN/oracle.json"
python -B -m unittest discover -s "$s" -v
python -B "$s/paired_study.py" "$RUN" 1 0
python -B "$s/paired_study.py" "$RUN" 2 0
python -B "$s/paired_study.py" "$RUN" 4 0 1 2 3
python -B "$s/paired_study.py" "$RUN" 2 1 2 3
python -B "$s/paired_study.py" "$RUN" 4 0 1 2 3 --permutations
~~~

Start in an empty RUN. Select IDs 0 to 3 in the frozen order (773 K flat,
773 K equiaxed, 298 K flat, 298 K equiaxed). m=1 selects manufactured
controls. Keep the selection manifest, binary hashes and solver settings fixed.
Run the reviewed RVE ORTHO verification and comparison commands from its
own checkout (see `verification/rve1_ortho/README.md`) before accepting
the study. Stop after `2 0` for a coarse check with the independent assembly.
The full tables and report require all conditions and meshes.

## Fine extension and reconstruction

Check memory, time, fill and disk independently before extending. Run
resources.py on RUN, then a single m=8 pair with arguments 8 0 --pilot.
Inspect the two actual receipts, then resources.py with --after-pilot
before proceeding to 8 0 and the remaining conditions. Keep all failures.
The estimates assume a mesh doubling in each direction and cannot bound
package fill or account for unrelated jobs. The solver retains its own limits.
A serial worker first checks the run identity and refuses an unresolved
attempt. Check that no writer is alive, preserve any interrupted inputs and
outputs outside attempts, then rerun the same command. Never mark a partial
pair complete. Verified case digests support reuse within one run.

Every case retains a compact accepted station array, hashes, conditional
moments, the actual final verdict and resource counts. Paired reconstruction
uses six virgin columns without symmetrization. A mixed direct strain
checks the entire superposed field. Each tensile loading solves the full
six-component compliance problem independently. Comparisons of energy
are restricted to identical imposed strains. The error scale for mechanical
closure is 2e-9 relative to the corresponding physical field or work.
The periodic jump limit is 1e-12 mm and the class force limit is 1e-9 N.
The symmetric stiffness difference may have negative slack of 1e-6 MPa.
These checks only validate the tested discrete cells.

## Readback

Copy selection.json, oracle.json, identity.json and cases/ into a fresh
review directory REVIEW. Include a copy of studies/hcp1d as source/ and
the original assignments.csv and orientations.csv under provenance/. The witness script reduces the original fields
again, persisting the cross-load moments needed for the tensile audit.

~~~sh
python -B "$s/tables.py" "$RUN" "$REVIEW/data"
python -B "$s/witness.py" "$RUN" "$REVIEW/witness"
python -B "$s/readback.py" "$REVIEW"
python -B "$s/report.py" "$REVIEW" "$REVIEW"
python -B "$s/verify_report.py" "$REVIEW"
~~~

The responses table distinguishes the uniaxial T1, T2, T3 loads from E33
at fixed axial strain 0.001. E is in GPa and energy density in MPa.
The SD projection follows the tensile axis or e3 for other loads. Conditional
grain and orientation indices start at one. The full 36 matrix columns use
stress row then stress column for covariance, and stress row then engineering
strain column for stiffness. The latter is in MPa. In pairs.csv delta means
periodic minus affine, pct divides by affine and gaps divide by HCP1A.
Near-zero transverse stresses have no percentage. Placement variances
use equal weights across orientations and the ten frozen arrangements.
The sampling summaries use sample SD and t intervals for ten paired maps
only. They do not quantify uncertainty across independent textures.
