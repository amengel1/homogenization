"""Regenerate the HCP1C report exclusively from portable reductions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from book import Book, GREEN
from figures import SETTINGS, make, rows
from host import digest


def setting(K, r):
    return f"{K}   /   "+("cube" if r == 1. else "flat")


def single(df, K, r, method, load="E33", m=4, perm=0, family="ti"):
    group = rows(df,K,r,method,load,m,family)
    a = group[group.perm == perm]
    assert len(a) == 1, (K,r,method,load,m,perm)
    return a.iloc[0]


def summary(b, df, info):
    b.page("Results in brief", "How much stress does each grain carry?",
           "A titanium comparison under affine exterior displacements   /   64 grains and two temperatures")
    b.para("The two models agree more closely on tensile modulus than on local stress scatter. "
           "Flattening the grains and specimen together reduces the axial spread under through-thickness "
           "tension. Pulling in the plane reverses that trend.", size=12.8, bold=True)
    b.figure("tension",.94)
    t = []
    for k,r in SETTINGS:
        h = single(df,k,r,"HCP","T3")
        a = single(df,k,r,"reconstructed","T3",8)
        t.append([setting(k,r),f"{a.E_GPa:.3f}",f"{h.E_GPa:.3f}",f"{100*(a.E_GPa/h.E_GPa-1):+.2f}%",
                  f"{a.sd:.3f}",f"{h.sd:.3f}",f"{100*(a.sd/h.sd-1):+.1f}%"])
    b.table(["K   /   cell","E FE","E HCP","Gap","SD FE","SD HCP","Gap"],t,[22,13,13,13,13,13,13])
    b.note("Original arrangement P00. Both paths attain 100 MPa along e₃. E in GPa, pointwise axial stress SD "
           "in MPa. Gaps use HCP1A as denominator. FE uses eight bricks per grain edge.")
    a = rows(df,298,1.,"FE")
    b.heading("A small change in stiffness can hide a larger change in scatter")
    b.para(f"Across {len(a)} assignments of the same 298 K texture in the cube, constrained stiffness "
           f"ranged from {a.C33_GPa.min():.3f} to {a.C33_GPa.max():.3f} GPa. Under that fixed strain, "
           f"the axial SD ranged from {a.sd.min():.2f} to {a.sd.max():.2f} MPa at m = 4. "
           "The self-consistent calculation has no spatial assignment variable.")
    changes = []
    for K in (298,773):
        pairs = rows(df,K,.2,"FE").sd.values-rows(df,K,1.,"FE").sd.values
        assert len(pairs) == 100 and pairs.max() < 0
        changes.append(-pairs.mean())
    b.para(f"Across the 100 pairs, flattening reduces confined SD every time. The average reduction "
           f"is {changes[0]:.2f} MPa at 298 K and {changes[1]:.2f} MPa at 773 K.")
    b.para(f"These {info['completed']} native solves test numerical predictions for finite cells. "
           "Before using the variance estimates for material decisions, repeat the matched cells with "
           "periodic fluctuations and more independent texture draws.",fill=GREEN,bold=True)


def setup(b):
    b.page("Design", "One texture, two rectangular tessellations",
           "Isothermal small strain   /   perfectly bonded interfaces   /   1 mm³ reference volume")
    b.figure("geometry")
    b.note("The same grain IDs appear on both surfaces. Color gives the absolute cosine of the crystal c-axis "
           "with vertical e₃. The two views use the same length scale and show only exterior faces.")
    b.heading("What was held fixed")
    b.para("Normalize 64 four-dimensional Gaussian draws from NumPy default_rng(2021). Each scalar-first "
           "active quaternion maps crystal axes into the sample. Assign these rotations to a 4 × 4 × 4 array, "
           "x fastest. All grains have fraction 1/64. The original order is P00. The same 99 independent "
           "shuffles from seed 20261223 define P01 through P99 at both temperatures and shapes.")
    b.para("Scale a unit cube by diag(1, 1, r) divided by the cube root of r. The flat specimen is 1.710 × 1.710 × 0.342 mm. "
           "A grain has m³ conforming bricks with shared nodes. There are no staircase interfaces. "
           "Both the grain and the specimen change aspect ratio. The comparison medium has sample-fixed "
           "ellipsoids with semiaxes 1, 1, r and no exterior surface.")
    b.heading("Ti inputs from the compiled single-crystal response")
    b.table(["K","C₁₁","C₁₂","C₁₃","C₃₃","C₄₄","C₆₆"],
            [["298","162.4","92.0","69.0","180.7","46.7","35.2"],
             ["773","136.8","98.6","68.8","162.7","37.0","19.1"]], [1]*7)
    b.note("GPa. Fisher and Renken (1964), Physical Review 135, A482–A494, Table IV as implemented in "
           "hcp.cpp. C₆₆ = (C₁₁ − C₁₂)/2. Invert the engineering matrix in MPa, set Eᵢ = 1/Sᵢᵢ and "
           "ν(i,j) = −E(i) S(i,j). Distinct named native sections use the first two rotated axes. Temperature "
           "changes only these constants. There is no heating path, expansion, slip or hardening.")


def methods(b):
    b.page("Mechanics", "From six virgin solves to stress statistics",
           "Global order 11, 22, 33, 12, 13, 23   /   physical shear stress and engineering shear strain")
    b.heading("Kinematic uniform boundary conditions")
    b.para("Impose u = H X at every exterior node with zero origin and H symmetric. Off-diagonal H "
           "equals half the engineering shear. The interior is free. Nautilus uses a small-displacement, "
           "eight-point C3D8 brick with the trace of strain projected to its element mean. There are no "
           "body forces. Each basis load starts from zero. Read accepted stresses and projected strains.")
    b.figure("stress",gap=4)
    b.para("For direction n set the macroscopic target to 100 n nᵀ MPa. Solve for all six strains with the "
           "original unsymmetrized apparent C. Superpose both fields at matching element and point IDs "
           "before multiplying stresses. The exterior remains displacement-controlled. The tensile modulus equals 100 MPa "
           "divided by nᵀ H n. The aggregate uses its own compliance to reach the same target.")
    b.heading("Statistical model   /   HCP1A in full moment mode")
    b.para("Following Das and Ponte Castañeda (2021), §2.3, take zero polarization, orientation compliance "
           "S⁽ʳ⁾, fraction c⁽ʳ⁾ and effective compliance S with a tilde. Q is the shape integral of Eq. 37. "
           "B maps the macrostress to each conditional mean. Y solves the Eq. 41 adjoint including variation "
           "of Q. The formulas below use Mandel coordinates before conversion to physical stresses.")
    b.figure("elastic",gap=5)
    b.heading("Common reductions   /   use the physical weights")
    b.para("For reference volume Ω and point volume v, use w = v/Ω. Compute the first and raw second "
           "moments and a separate centered covariance for the cell, each grain and each exact class.")
    b.figure("variance-law",gap=5)
    b.para("Read the last line as within plus between. For n, form p = (n₁², n₂², n₃², 2n₁n₂, 2n₁n₃, 2n₂n₃). "
           "The axial SD is √(pᵀ V p) in MPa. Project each variance term before taking its root. "
           "Raw entries are retained. Only the displayed root floors negative roundoff at zero.")
    b.note("See research/polycrystal/HCP-Guide.pdf, pp. 2–7 and doi.org/10.1016/j.jmps.2020.104202, Eqs. 36–41.")


def sections_page(b, data):
    b.page("Local fields", "Where the stress changes inside the cell",
           "Axial stress at integration points   /   P00, m = 4   /   matched 100 MPa tension along e₃")
    b.figure("sections")
    s = pd.read_csv(data/"sections.csv.gz").query("m==4")
    b.note("The first plane of Gauss points above mid-depth has y/L₂ = 0.51321. Each tile carries one "
           "unaveraged point stress at its actual station, with half-element tiles for display. Lines mark grain "
           "interfaces. Each view preserves the section aspect ratio. The color scale is common to all four.")
    b.table(["K   /   cell","y  (mm)","Minimum","Median","Maximum","Section SD"],
            [[setting(k,r),f"{a.y.iloc[0]:.5f}",f"{a.s33.min():.2f}",f"{a.s33.median():.2f}",
              f"{a.s33.max():.2f}",f"{a.s33.std(ddof=0):.2f}"]
             for k,r in SETTINGS for a in [s[(s.K == k) & (s.r == r)]]],
            [21,14,16,15,16,18])
    b.note("Section summaries in MPa use 1,024 equal-weight samples per image. These local ranges depend "
           "on plane and mesh. All whole-cell statistics elsewhere use every accepted point.")


def directions(b, df):
    b.page("Matched tension", "The effect depends on the pulling direction",
           "Original assignment P00   /   100 MPa tension   /   E in GPa and projected stress SD in MPa")
    b.heading("Through thickness, in plane and at 45°")
    t = []
    for k,r in SETTINGS:
        for direction,label in [("T3","e₃"),("T1","e₁"),("T45","45°")]:
            values = [single(df,k,r,"reconstructed",direction,m) for m in (4,8)]
            values.append(single(df,k,r,"HCP",direction))
            t.append([setting(k,r),label,*[f"{v.E_GPa:.2f}" for v in values],
                      *[f"{v.sd:.2f}" for v in values]])
    b.table(["K   /   cell","Axis","E₄","E₈","E HCP","SD₄","SD₈","SD HCP"],t,
            [19,8,12,12,13,11,11,14],height=18)
    b.note("Subscripts 4 and 8 are subdivisions per grain edge. The 45° direction is (e₁ + e₃)/√2. "
           "Its target has σ₁₁ = σ₃₃ = σ₁₃ = 50 MPa. All three remaining physical stresses vanish.")
    b.heading("Transverse relaxation under e₃ tension")
    t = []
    for k,r in SETTINGS:
        a = single(df,k,r,"reconstructed","T3",4)
        h = single(df,k,r,"HCP","T3")
        t.append([setting(k,r), *[f"{v*1e6:+.1f}" for v in (a.e11,h.e11,a.e22,h.e22,a.g12,h.g12)]])
    b.table(["K   /   cell","ε₁₁ FE","HCP","ε₂₂ FE","HCP","γ₁₂ FE","HCP"],t,[19,15,13,14,13,14,12])
    b.note("Microstrain, m = 4. Small shear strains are needed to cancel shear stress in this finite texture. "
           "All six strain and stress components for every direction are in responses.csv.")
    a = single(df,773,1.,"reconstructed","T1",8)
    f = single(df,773,.2,"reconstructed","T1",8)
    b.heading("A direction-specific change survives refinement")
    b.para(f"At 773 K and m = 8, flattening raises in-plane SD from {a.sd:.2f} to {f.sd:.2f} MPa. "
           "The short direction has many bonded layers in series. Normal traction continuity limits differences "
           "in through-thickness stress, while parallel load paths can carry different in-plane stresses. "
           "The finite sides constrain the fields even in a layered arrangement.")


def fixed(b, df):
    b.page("Confined strain", "Moving crystals changes the stress spread",
           "All four settings share the same 100 assignments   /   m = 4   /   ε₃₃ = 0.001 only")
    b.figure("arrangements",.96)
    b.note("A line joins the same assignment at two shapes. All five remaining strains are zero. "
           "C₃₃ equals mean σ₃₃ divided by 0.001. At this strain the stress in MPa has the same numerical "
           "value as the stiffness in GPa. Each right-hand dot describes all 32,768 points in one cell.")
    b.heading("What the lateral constraints carry")
    t = []
    for k,r in SETTINGS:
        for method,label in [("FE","mean"),("HCP","HCP")]:
            a = rows(df,k,r,method)
            t.append([setting(k,r),label,*[f"{a[key].mean():.4f}" for key in
                        ("s11","s22","s12","s13","s23")],f"{a.energy.mean():.6f}"])
    b.table(["K   /   cell","Path","σ₁₁","σ₂₂","σ₁₂","σ₁₃","σ₂₃","W"],t,[18,10,12,12,11,11,11,15],
            height=17.5,size=9.7)
    b.note("Mean stresses in MPa and energy density W in MPa. FE averages give each assignment equal weight. "
           "The HCP result is invariant to ordering. These confined tests do not measure tensile modulus.")


def uncertainty(b, dist, scores, ids):
    b.page("Sampling", "What varies across assignments?",
           "Confined strain   /   100 paired cells at m = 4   /   one shared draw of 64 orientations")
    d = dist[(dist.m == 4) & dist.metric.isin(["C33_GPa","sd"])]
    b.heading("Distributions of constrained stiffness and pointwise stress SD")
    t = []
    for key,unit in [("C33_GPa","C₃₃"),("sd","SD")]:
        for k,r in SETTINGS:
            a = d[(d.K == k) & (d.r == r) & (d.metric == key) & (d.contrast == "level")].iloc[0]
            t.append([setting(k,r),unit,*[f"{v:.3f}" for v in
                      (a["mean"],a.sample_sd,a.minimum,a.q05,a["median"],a.q95,a.maximum)]])
    b.table(["K   /   cell","Metric","Mean","s","Min","5%","50%","95%","Max"],t,
            [16,8,11,9,11,11,11,11,11],size=9.3,height=17.5)
    b.note("C₃₃ in GPa, SD in MPa. The sample standard deviation s measures variation of the reported "
           "metric across assignments. The pointwise SD inside one cell is a different quantity.")
    b.heading("Paired differences and sampling error")
    t = []
    for what,k,r,label in [("flat_minus_cube",k,.2,f"Flat − cube   /   {k} K") for k in (298,773)]+[
            ("hot_minus_cold",773,r,"773 − 298 K   /   "+s) for r,s in [(1.,"cube"),(.2,"flat")]]:
        trow = [label]
        for key in ("C33_GPa","sd"):
            a = d[(d.K == k) & (d.r == r) & (d.contrast == what) & (d.metric == key)].iloc[0]
            trow.extend([f"{a.random_mean:+.3f}",f"{a.mc_se:.4f}",f"{a.sample_sd:.3f}"])
        t.append(trow)
    b.table(["Change","ΔC₃₃","SE","s₁₀₀","ΔSD","SE","s₁₀₀"],t,[31,13,11,10,12,11,10],height=18)
    b.note("Subtract within matched pairs. Mean differences and standard errors use only the 99 random "
           "assignments, excluding fixed P00. SE is the sample SD of those differences divided by √99. "
           "s₁₀₀ includes P00. Approximate t intervals in distributions.csv describe permutation sampling only.")
    b.heading("Selected by cube C₃₃ at 298 K")
    t = []
    for name in ["low","middle","high"]:
        p = ids[name]
        a = single(scores,298,1.,"FE",perm=p)
        v = single(scores,298,1.,"reconstructed","T3",perm=p)
        t.append([name.capitalize()+f"   /   P{p:02}",f"{a.C33_GPa:.4f}",f"{a.sd:.3f}",f"{v.E_GPa:.4f}",f"{v.sd:.3f}"])
    b.table(["Rank","C₃₃   GPa","SD confined","E₃   GPa","SD tensile"],t,[25,18,20,17,20],height=18)
    b.note("Ranks 1, 50 and 100. Each E₃ uses six solves for that arrangement. The selected examples give "
           "no estimate of the ensemble tensile modulus. Both stress spreads are in MPa.")


def refinement(b, df):
    b.page("Discretization", "Mesh change versus assignment spread",
           "Confined strain   /   P00 with 512, 4,096 and 32,768 projected full-integration bricks")
    b.figure("refinement",.95)
    b.heading("One more refinement step can matter for C₃₃")
    t = []
    for k,r in SETTINGS:
        a = single(df,k,r,"FE",m=4)
        h = single(df,k,r,"FE",m=8)
        f = rows(df,k,r,"FE")
        g = rows(df,k,r,"FE",m=8)
        delta = g.C33_GPa.to_numpy()-f.C33_GPa.to_numpy()[:len(g)]
        t.append([setting(k,r),f"{h.C33_GPa-a.C33_GPa:+.4f}",f"{f.C33_GPa.std():.4f}",
                  f"{abs(h.C33_GPa-a.C33_GPa)/f.C33_GPa.std():.2f}",
                  f"{delta.mean():+.4f}",f"{h.sd-a.sd:+.4f}",f"{f.sd.std():.4f}"])
    b.table(["K   /   cell","ΔC₃₃","s(C₃₃)","Ratio","Mean ΔC₃₃","ΔSD","s(SD)"],t,[19,13,13,11,17,13,14])
    b.note("Δ is m = 8 minus 4 for P00. Sample SD s uses the 100 m = 4 assignments. Ratio is |ΔC₃₃|/s(C₃₃). "
           "Mean ΔC₃₃ covers P00–P03 only. Units are GPa for stiffness and MPa for the stress spreads.")
    b.para("The constrained stiffness decreases on both refinement steps in each original cell. "
           "The flat cells show a small rise then fall in SD. Shifts in SD from m = 4 to 8 are smaller "
           "than the assignment spread. Comparisons of very close stiffnesses warrant matched refinement.")
    b.note("Grain identities, boundaries and loads are unchanged. Four finest-mesh assignments cannot "
           "establish convergence of distribution tails. No continuum error bound follows from these steps.")


def conditional(b, neigh):
    b.page("Conditional moments", "One orientation, many neighborhoods",
           "Confined strain   /   64 distinct rotations at m = 4   /   pooling all points across placements")
    b.figure("conditioning",.93)
    b.note("Each marker represents a single orientation over 100 assignments. A grain mean from one assignment "
           "would miss the scatter caused by other neighbors. HCP1A predicts one conditional distribution "
           "per orientation. Small differences at similar alignment can reflect azimuth and finite texture.")
    b.heading("How much variation comes from moving the same crystal?")
    t = []
    for k,r in SETTINGS:
        a = neigh[(neigh.family=="ti") & (neigh.K==k) & (neigh.r==r) & (neigh.region=="all")]
        t.append([setting(k,r),f"{np.sqrt(((a.s33-a.hcp_mean)**2).mean()):.2f}",
                  *[f"{np.sqrt(a[x].mean()):.2f}" for x in
                    ("within_grain_33_33","across_33_33","cov_33_33","hcp_var")],
                  f"{100*a.across_33_33.mean()/a.cov_33_33.mean():.1f}%"])
    b.table(["K   /   cell","Mean RMSE","Inside","Placement","FE total","HCP total","Share"],t,
            [19,17,11,15,13,14,11],height=18,size=9.6)
    b.note("MPa. Mean RMSE compares FE and HCP conditional means. Inside and placement are roots of "
           "average within-grain variance and variance of grain means across assignments. The two totals "
           "are pooled conditional SDs. Share is the fraction of FE conditional variance due to placement.")
    b.para("Because P00 through P99 reuse one texture, this comparison samples locations and neighbors "
           "conditional on that texture. A boundary grain and an interior grain also have different constraints.")


def repeated(b, neigh):
    b.page("Repeated classes", "Separating grains from orientation classes",
           "Confined strain   /   32, 19 and 13 copies of A, B and C   /   ten assignments per setting")
    b.figure("variance")
    b.note("P00 places A, then B, then C in contiguous x-fast order. P01–P09 shuffle those labels. "
           "A is the identity, B rotates 90° about e₂ and C rotates 45° about e₁. HCP1A uses the actual "
           "fractions 32/64, 19/64 and 13/64 and one conditional variance for each label.")
    b.heading("Class averages at 773 K")
    t = []
    for r in (1.,.2):
        a = neigh[(neigh.family=="classes") & (neigh.K==773) & (neigh.r==r) & (neigh.region=="all")]
        for x in a.itertuples():
            t.append([("Cube" if r==1 else "Flat")+"  /  "+"ABC"[x.orientation-1],str(x.occurrences),
                      *[f"{v:.2f}" for v in (x.s33,x.hcp_mean,x.cov_33_33,x.hcp_var,
                                            x.same_run_33_33,x.across_33_33)]])
    b.table(["Class","Count","Mean FE","HCP","Var FE","HCP","Among","Across"],t,
            [15,10,14,12,12,11,13,13],size=9.7,height=18)
    b.note("Count is the number of grain occurrences. Means in MPa, variances in MPa². "
           "Average the point variance inside each grain, add the variance of grain means within "
           "each class and assignment, then the variance of class means across assignments.")
    b.para("Among-grain differences contribute more variance than variation of the class mean across "
           "these ten placements. At 773 K the aggregate overpredicts conditional variance for all three "
           "cubic classes and underpredicts it for all three flat classes. The ordered first placement "
           "and small sample limit generalization.")


def boundary(b, df, neigh):
    b.page("Boundary sensitivity", "How much do the outer faces matter?",
           "Confined strain   /   repeat the flat P00 block five times along e₃ and restore unit volume")
    b.heading("A cubic specimen made of flat grains")
    b.para("The stack contains 4 × 4 × 20 flat grains. Isotropically rescale the five-block stack to a "
           "1 mm cube, preserve each grain’s aspect ratio and use the same m in every grain. This keeps "
           "orientation fractions fixed. It changes the number and size of grains, the distances to the end "
           "faces and the neighbors where copies meet. The top and bottom remain affine.")
    t = []
    for k in (298,773):
        for m in (2,4):
            a = single(df,k,1.,"FE",m=m)
            f = single(df,k,.2,"FE",m=m)
            c = single(df,k,.2,"FE",m=m,family="stack")
            t.append([f"{k}   /   {m}",*[f"{v:.3f}" for v in
                         (a.C33_GPa,f.C33_GPa,c.C33_GPa,a.sd,f.sd,c.sd)]])
    b.table(["K   /   m","C cube","C flat","C stack","SD cube","SD flat","SD stack"],t,[16]+[14]*6)
    b.note("C is C₃₃ in GPa. SD is whole-cell σ₃₃ scatter in MPa. The stack retains each vertical sequence "
           "five times. No new random orientation was drawn.")
    a = single(df,773,1.,"FE")
    f = single(df,773,.2,"FE")
    c = single(df,773,.2,"FE",family="stack")
    b.para(f"At 773 K and m = 4 the flat cell exceeds the cube by {f.C33_GPa-a.C33_GPa:.3f} GPa. "
           f"Returning the outside to a cube reduces the flat result by {f.C33_GPa-c.C33_GPa:.3f} GPa. "
           f"The stack still has {a.sd-c.sd:.2f} MPa less scatter than the original cube. "
           "The outer geometry matters especially for small stiffness differences.")
    b.heading("A second test within the original 64-grain specimens")
    t = []
    for k,r in SETTINGS:
        a = neigh[(neigh.family=="ti") & (neigh.K==k) & (neigh.r==r)]
        g = a[a.region=="inside"].set_index("orientation")
        h = a[a.region=="surface"].set_index("orientation")
        assert len(g) == len(h) == 64
        d = h.s33-g.s33
        t.append([setting(k,r),f"{g.occurrences.min()}–{g.occurrences.max()}",
                  f"{np.sqrt((d**2).mean()):.2f}",f"{np.sqrt(g.cov_33_33.mean()):.2f}",
                  f"{np.sqrt(h.cov_33_33.mean()):.2f}"])
    b.table(["K   /   cell","Inside count","Mean shift RMS","SD inside","SD surface"],t,[20,19,23,18,20])
    b.note("Eight grains are interior and 56 touch a face. Counts give min–max interior visits per orientation "
           "in 100 assignments. For each orientation subtract the interior mean from the surface mean, then "
           "take the root mean square. SDs pool the respective within-orientation variances equally, in MPa.")
    b.para("At 773 K in the cube, conditioning separately on position gives a larger pooled SD for "
           "interior grains than for exterior grains. The two values are closer in the flat specimen. "
           "This distinction matters because only one eighth of grain positions are fully interior.")
    b.para("Uneven occupancy adds sampling noise to this contrast. Exterior and interior positions have "
           "different neighbors as well as different constraints. Neither control isolates a pure shape effect.")


def thermal(b,df):
    b.page("Temperature and scatter", "Similar totals can hide different variances",
           "Matched e₃ tension   /   original assignment   /   σ₃₃ in the fixed sample frame")
    b.heading("Split the variance by exact orientation")
    t = []
    for k,r in SETTINGS:
        for method,label in [("reconstructed","FE"),("HCP","HCP")]:
            a = single(df,k,r,method,"T3",8)
            t.append([setting(k,r),label,f"{a['between']**2:.2f}",f"{a.within**2:.2f}",
                      f"{a.sd**2:.2f}",f"{a.sd:.2f}",f"{100*(a['between']/a.sd)**2:.1f}%"])
    b.table(["K   /   cell","Path","Between","Within","Total var","Total SD","Between %"],
            t,[19,10,14,14,14,14,15],height=18)
    b.note("Variances in MPa², SD in MPa. In one FE arrangement each exact orientation occurs in a single "
           "grain. Within therefore reflects point scatter in that grain. The statistical model averages over "
           "environments at fixed orientation. Pages 10–11 address the difference in conditioning.")
    a = single(df,773,.2,"reconstructed","T3",8)
    h = single(df,773,.2,"HCP","T3")
    b.para(f"For the hot flat cell the between-orientation variance is {a['between']**2:.1f} MPa² in FE "
           f"and {h['between']**2:.1f} MPa² in HCP1A. Even when the total SD is close, a difference in one "
           "contribution can offset a difference of the opposite sign in the other. Variances add directly.")
    b.heading("The temperature contrast at constant macroscopic stress")
    t = []
    for r in (1.,.2):
        for method,label in [("reconstructed","FE"),("HCP","HCP")]:
            cold, hot = [single(df,k,r,method,"T3",8) for k in (298,773)]
            t.append([("Cube" if r==1. else "Flat")+"   /   "+label,
                      f"{hot.E_GPa-cold.E_GPa:+.2f}",f"{100*(hot.E_GPa/cold.E_GPa-1):+.1f}%",
                      f"{hot.sd-cold.sd:+.2f}",f"{hot.sd/cold.sd:.2f}"])
    b.table(["773 minus 298 K","ΔE₃   GPa","Relative","ΔSD   MPa","SD ratio"],t,[27,19,17,19,18])
    shifts = []
    for k,r in SETTINGS:
        f,h = [single(df,k,r,"reconstructed","T3",m) for m in (4,8)]
        ref = single(df,k,r,"HCP","T3")
        shifts.append([abs(h.sd-f.sd),abs(h.E_GPa-f.E_GPa),abs(h.sd-ref.sd)])
    change = np.array(shifts)
    b.para(f"Across all four conditions the last mesh step moves E₃ by at most {change[:,1].max():.3f} GPa "
           f"and axial SD by at most {change[:,0].max():.3f} MPa. Even the smallest remaining SD gap to "
           f"HCP1A is {change[:,2].min():.3f} MPa. Resolution alone is unlikely to explain the difference.")
    b.para("The basal shear constant falls from 35.2 to 19.1 GPa while the axial shear constant changes "
           "from 46.7 to 37.0 GPa. Their ratio C₄₄/C₆₆ grows from 1.33 to 1.94. Increased elastic "
           "contrast and larger strains under the same applied stress are consistent with the larger spreads.")
    b.note("FE uses m = 8. These are two separate linearized elastic tests. Temperature history, relaxation "
           "and plastic redistribution could change the interpretation for an actual hot specimen.")


def verification(b, data, info):
    b.page("Verification", "Equilibrium, energy and replay checks",
           "Each check uses the accepted endpoint and physical reference quadrature   /   worst results below")
    b.figure("work",gap=5)
    b.note("R is the support reaction on the specimen. Use the positive sign and half the final work for "
           "proportional loading from zero. The boundary stress is ∑ R Xᵀ/Ω. The applied CF field is zero.")
    w = info["worst"]
    t = []
    for tag,label in [
            ("volume","Reference volume"), ("affine_bc","Boundary displacement"),
            ("strain","Macroscopic strain"), ("local_law","Rotated point law"),
            ("free_residual","Free residual"), ("net_force","Resultant"), ("net_moment","Moment"),
            ("boundary_stress","Boundary stress"), ("energy_file","Native energy"),
            ("reaction_work","Reaction work"), ("macro_work","Macroscopic work"),
            ("reciprocity","Tangent symmetry"), ("MIX_stress","Mixed point stress"),
            ("T3_stress","Direct tensile stress"), ("target","Target stress"),
            ("raw","Raw vs centered"), ("total_grain","Grain sum rule"),
            ("total_class","Class sum rule"), ("psd","Negative PSD part")]:
        a = w[tag]
        t.append([label,f"{a['value']:.2e}",a["case"]])
    b.table(["Check","Scaled max","Case ID"],t,[32,18,50],size=9.1,height=15)
    b.note("Limit 2 × 10⁻⁹, or 10⁻¹² for negative covariance eigenvalues. Scale by unit volume, peak "
           "displacement, target strain norm, peak point stress, sum of reaction magnitudes, that load times "
           "maximum extent, mean stress norm, strain energy or peak tangent as applicable. Moment checks "
           "use squared mean stress norm with a 1 MPa² floor. checks.csv contains each case.")
    bounds = pd.read_csv(data/"bounds.csv")
    b.para(f"The Ti tangents have positive definite symmetric parts. The smallest eigenvalue margins "
           f"to the Voigt and Reuss bounds are {bounds.voigt_minus_C.min():.2f} and "
           f"{bounds.C_minus_reuss.min():.2f} MPa in engineering coordinates. Original columns are preserved. "
           "The mixed-load check compares each field with the sum over the six "
           "basis fields. The T3 check uses a separate displacement solve. Tiny negative eigenvalues "
           "are assessed against the squared stress scale before computing any square root.")
    ref = info["reference"]
    b.heading("Reference integration and input controls")
    b.para(f"Uniform c-axis integration at 298 K gives E₃ = {ref['uniform_298_1_GPa']:.6f} GPa for spheres. "
           f"Changing shape order from 12 to 20 shifts SD by at most {ref['order20_absolute_SD_MPa']:.2e} MPa. "
           f"Reversing the orientation records changes SD by at most {ref['reorder_absolute_SD_MPa']:.2e} MPa. "
           f"Independent single-crystal rotations agree within {ref['single']:.2e} scaled error.")


def controls(b,data,info):
    b.page("Controls and scope", "What was actually solved",
           "Nautilus native elastic C3D8   /   dense control and serial PETSc direct LU with MUMPS")
    b.heading("ORTHO-8-v1   /   manufactured affine reference")
    a = json.loads((data/"ORTHO-8-v1/manifest.json").read_text())
    h = json.loads((data/"ORTHO-8-v1/homogeneous/manifest.json").read_text())
    t = []
    for m,entry in a["meshes"].items():
        C = np.array(entry["original_C_MPa"])/1000
        t.append([m,entry["free_nodes"],f"{C[0,0]:.4f}",f"{C[2,2]:.4f}",f"{C[2,4]:.4f}",
                  f"{entry['checks']['MIX_work']:.2e}",
                  f"{h['meshes'][m]['checks']['homogeneous_C']:.2e}"])
    b.table(["m","Free nodes","C₁₁","C₃₃","C₃₃,₁₃","Mix work","Uniform C"],t,[7,16,15,15,14,16,17])
    b.note("Stiffness in GPa. Last two columns are scaled errors. The uniform control uses grain 4’s axis "
           "(1,1,1). The mixed strain in microstrain is (600, −300, 200, 400, −500, 700). An independent "
           "NumPy assembly replaces the divergence row by its volume average in each brick.")
    w = info["worst"]
    b.para(f"On the one-free-node control, maximum scaled displacement and reaction errors were "
           f"{w['numpy_u']['value']:.2e} and {w['numpy_rf']['value']:.2e}. The aligned layer test uses G₁₂ "
           "with the c-axis along e₃ or e₁ in successive layers normal to e₃. The two shear moduli differ "
           "but both interface tractions vanish, so the affine field is exactly admissible.")
    b.heading("Planned and completed native runs")
    t = pd.read_csv(data/"timing.csv")
    jobs = []
    for label,count,mask in [
            ("Synthetic cases and layer",43,~t.id.str.contains("-ti-|-classes-|-stack-")),
            ("Ti at m = 2",64,t.id.str.contains("-ti-.*-m2-")),
            ("Ti at m = 4, including selected cases",428+6*sum(p != 0 for p in info["selected"].values()),t.id.str.contains("-ti-.*-m4-")),
            ("Ti at m = 8",40,t.id.str.contains("-ti-.*-m8-")),
            ("Three repeated classes",40,t.id.str.contains("-classes-")),
            ("Five-block stacks",4,t.id.str.contains("-stack-"))]:
        jobs.append([label,count,int(mask.sum())])
        assert count == mask.sum()
    b.table(["Scope","Planned","Completed"],jobs,[61,19,20],height=17.5)
    b.para(f"The {len(t)} accepted runs include 400 confined tests at m = 4, 40 at m = 2 and 16 at m = 8 "
           "for the main texture. Basis sets reuse E33. Original cells include MIX on all three meshes "
           "and a fresh direct T3 at m = 4 in all four settings. Additional permutations at m = 8 are limited "
           "to P01–P03 per setting. All planned cases passed.")
    if info.get("recovered"):
        b.note(f"Resume recovered {len(info['recovered'])} interrupted requests with matching inputs. "
               "Timings cover accepted jobs.")
    b.note("The original study used complete CSV after an exploratory HDF5 request was declined "
           "for oriented elasticity. The generated tables include "
           "the affine contract with separate control tables. No periodic output entered this study.")


def resources(b, data):
    b.page("Reproduction and next steps", "Cost, limits and a periodic replay",
           "One worker   /   one MPI rank   /   one thread per numerical library   /   disk-backed scratch")
    a = pd.read_csv(data/"timing.csv")
    t = []
    for n,g in a.groupby("elements"):
        t.append([f"{n:,}",len(g),f"{g.wall_s.median():.2f}",f"{g.wall_s.max():.2f}",
                  f"{g.rss_KiB.max()/1024:,.0f}",f"{g.bytes.max()/2**20:.1f}"])
    b.table(["Bricks","Runs","Median s","Max s","Peak MiB","Files MiB"],t,[16,12,17,15,19,21])
    b.note(f"Wall time includes solver startup and publication, excluding Python reduction and lock waits. "
           f"Summed solver wall time {a.wall_s.sum()/60:.1f} minutes. Max resident memory is from GNU time. "
           f"Files show peak case directory size at solver return. Minimum sampled available RAM "
           f"{a.min_available_GiB.min():.1f} GiB. Minimum free disk {a.free_GiB.min():.1f} GiB.")
    b.heading("How to read this result")
    b.para("Use the m = 4 ensemble for paired placement contrasts. Use m = 8 for P00 checks and "
           "qualify small differences by the observed mesh shifts. HCP1A provides a useful first estimate "
           "of modulus. Its conditional variances should be checked against the intended shape, boundary "
           "condition and sampling unit before using them in a local stress calculation.")
    b.heading("Periodic replay after independent review")
    b.para("1. Freeze both reviewed revisions. Match units, projected brick rule, indexing and boundary "
           "maps with ORTHO-8-v1. Recover the grain-4 single crystal on m = 1, 2, 4 under both constraints. "
           "Check each unsymmetrized column, the independent mixed vector and work.")
    b.para("2. Pair opposite faces with identical fluctuations about H X. Remove duplicate edge and "
           "corner constraints and anchor one translation. Check periodic displacement jumps, opposite "
           "traction balance, the volume averages and the work identity. At the same strain the periodic "
           "minimum energy cannot exceed the affine result on the same space beyond numerical tolerance. "
           "Compare energies instead of ordering individual stiffness entries.")
    b.para("3. Replay P00 and P01–P09 at m = 4 with both temperatures and shapes. Include P00 at m = 8. "
           "Compare confined responses and independently stress-match each tangent. Then increase cell "
           "size and draw independent textures to test representativeness. The periodic comparison remains open.")
    info = json.loads((data/"provenance.json").read_text())
    b.note(f"Homogenization base {info.get('base','unspecified')[:12]}, production {info.get('production','unspecified')[:12]}, "
           f"Nautilus {info.get('nautilus','unspecified')[:12]}. See the study README, identity.json and cases.json.gz "
           "for replay commands, executable hashes, settings, timings and point-table checksums.")


def render(root):
    data = Path(root)/"data"
    out = Path(root)/"report"
    for name, expected in json.loads((data/"hashes.json").read_text()).items():
        if digest(data/name) != expected:
            raise ValueError(f"Changed reduction {name}")
    df = pd.read_csv(data/"responses.csv")
    dist = pd.read_csv(data/"distributions.csv")
    neigh = pd.read_csv(data/"neighborhoods.csv.gz")
    info = json.loads((data/"summary.json").read_text())
    assert info["planned"] == info["completed"] and not info["incomplete_attempts"]
    make(data, out/"figures")
    b = Book(out)
    summary(b, df, info)
    setup(b)
    methods(b)
    sections_page(b, data)
    directions(b, df)
    thermal(b, df)
    fixed(b, df)
    uncertainty(b, dist, df, info["selected"])
    refinement(b, df)
    conditional(b, neigh)
    repeated(b, neigh)
    boundary(b, df, neigh)
    verification(b, data, info)
    controls(b, data, info)
    resources(b, data)
    b.finish()
