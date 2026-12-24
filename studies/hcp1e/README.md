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
