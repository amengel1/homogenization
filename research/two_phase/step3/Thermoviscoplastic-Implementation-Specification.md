# Material-point implementation specification

**Reference law.** Two-phase, matrix-reference Hashin–Shtrikman–Willis (HSW) spherical comparison material with phasewise root-mean-square (RMS) Norton flow. This specification defines a 3D small-strain, strain- and temperature-driven point update. Bonding is perfect, phase properties and microstructure are fixed, the temperature is prescribed uniformly, and the phase bulk and shear moduli are finite and positive. Either phase may be locked elastically. A phase-average stress or covariance returned below describes this representative material.

## 1. Interface, units and restart record

A trial takes a **read-only committed record**, an endpoint total symmetric strain $E_+$, absolute temperature $T_+>0$, elapsed time $\Delta t$ and the within-increment path. Use linear interpolation between the previous and new controls by default. Supply any actual corners, imposed jumps or intermediate turning points explicitly. An endpoint alone cannot identify a thermal cycle. Return success or failure, a candidate record, stress, its strain and temperature derivatives, and requested observables. Each call from the same committed data must give the same result. Rejection discards the candidate in its entirety.

Use one consistent stress unit for $K,G,Y,\Sigma,W$ and one time unit for $t$ and $1/\gamma_0$. With Pa, s and K, energies per reference volume in Pa are J/m³ and dissipated power is in W/m³. With MPa, s and K multiply energy and power numbers by $10^6$ to obtain J/m³ and W/m³. All strain coordinates and fractions are dimensionless. Specify matrix $m$, inclusion $i$, inclusion fraction $f$, $c=1-f$, $c_m=c$, $c_i=f$, $w=cf$, $T_0>0$, phase $(K_r,G_r,\alpha_r)$ and, per flowing phase, $(Y_r>0,\gamma_{0r}>0,1\le n_r<\infty)$. Use a separate lock flag. Supply a differentiable caloric potential $\chi_r(T)$ if reporting total free energy and entropy. Validate finite inputs, parameters, initial state, and $0\le f\le1$. Model time through a load hold matters.

Tension and extension are positive. Mean normal stress $p=\mathrm{tr}(\sigma)/3$ is positive in tension. For either stress or tensorial strain use the orthonormal Mandel vector
$$
\mathcal M(a)=(a_{11},a_{22},a_{33},\sqrt2 a_{23},\sqrt2 a_{13},\sqrt2 a_{12}).
$$
The five deviatoric coefficients $\mathcal V(a)$ are $((a_{11}-a_{22})/\sqrt2,(a_{11}+a_{22}-2a_{33})/\sqrt6,\sqrt2 a_{23},\sqrt2 a_{13},\sqrt2 a_{12})$. Reconstruct using the corresponding unit tensors with diagonal entries $(1,-1,0)/\sqrt2$, $(1,1,-2)/\sqrt6$, and the three symmetric shear pairs with both entries $1/\sqrt2$. Dots and Euclidean norms of these coefficients give tensor contractions and Frobenius norms. Let $E_h=\mathrm{tr}(E)/3$, $E'=\mathrm{dev}(E)$, $\theta=T-T_0$, and $y=(\mathcal M(E),\theta)\in\mathbb R^7$. Local equivalent stress and equivalent viscoplastic strain **rate** are $q=\sqrt{3s:s/2}$ and $\dot\varepsilon^v_{\rm eq}=\sqrt{2\dot\varepsilon^v:\dot\varepsilon^v/3}$ for deviatoric stress $s$ and isochoric viscous rate. Accumulated equivalent strain is an integral of rate.

| Zero-based slice | Stored strain coordinate | Size |
|---|---|---:|
| 0–4 | $P_m$, matrix mean viscoplastic deviator | 5 |
| 5 | $v$, matrix hydrostatic-contrast memory | 1 |
| 6–10 | $A$, first matrix deviatoric fluctuation memory | 5 |
| 11–15 | $B$, second matrix deviatoric fluctuation memory | 5 |
| 16–20 | $P_i$, particle mean viscoplastic deviator | 5 |

Use full 21-entry storage for interchange, including locked slots. Use only unlocked coordinates in the nonlinear solve. Initialize a virgin specimen with $E=0$, $T=T_0$, $z=0$ and zero accumulators. At an imposed instantaneous load or temperature jump keep $z$ fixed, equilibrate at the new controls and then evolve over the ensuing positive physical time. An already loaded starting point requires a specified prior state or a prescribed preparation path. A single macrostress cannot identify the missing history.

A restart record includes a schema version, the displayed named basis and ordering, constituent and geometry parameters or an immutable identifier covering them, reference temperature, units, time, last $E,T$, all 21 numbers, and any path integrals reported across restarts. Persist in at least binary64-equivalent precision. Version and parameter mismatches must be mapped explicitly or rejected. The original manuscript and point specification use the displayed matrix-first state blocks. The original `coupled.py` and `tangent_check.py` use $(P_m,P_i,v,A,B)$. With Python half-open slices use `concat(old[0:5], old[10:21], old[5:10])`. Their `laminate.py` defines the same physical shear and deviator bases. The falsification `update_check.py` already packs the canonical state but uses a hydrostatic load coordinate $\mathrm{tr}(E)/\sqrt3$, followed by the five deviators and $\theta$. Convert this coordinate to $E_h$ by dividing by $\sqrt3$ when reading its loads. Some benchmark scripts use fewer modes, scalar radial histories, independently oriented laminate leaves or modal stresses. Transfer only documented fixed coordinates. Recovering a comparison state from a different representation requires a demonstrated full-state map or replay of its input history. A missing thermal mode cannot be inferred from stress. Test all 21 unit-entry permutations and a restarted trajectory through reversal.

## 2. Equilibrate and evaluate the trial state

All equations in this section are local algebra at $(E,T,z)$. The constitutive closure uses one mobility per phase. Precompute
$$
a=2/3,\quad b=5/6,\quad H=K_mG_m/(K_m+2G_m),\quad
k_b=4G_m/3,\quad k_f=fK_m+cK_i .
$$
For $0<f<1$, solve directly for the difference $d=e_i-e_m=hI+x$ between phase-mean strains, using (C1), where $x$ is trace-free.
$$
\begin{aligned}
h &=\frac{(K_m-K_i)E_h+(K_i\alpha_i-K_m\alpha_m)\theta+k_b v}{k_f+k_b},\\
x &=\frac{(G_m-G_i)E'+G_iP_i-G_mP_m+aG_m A+bH B}
               {fG_m+cG_i+aG_m+bH}.
\end{aligned} \tag{C1}
$$
Set $e_m=E-fd$, $e_i=E+cd$, $u=h-v$, $X=x-A$, $Z=x-B$. Then apply (C2) to recover the stresses.
$$
p_r=3K_r(e_{r,h}-\alpha_r\theta),\qquad
s_r=2G_r(e'_r-P_r),\qquad \Sigma=\sum_r c_r(p_rI+s_r). \tag{C2}
$$
Write $V_{s,r}=\langle |s|^2\rangle_r-|s_r|^2$ and $V_{p,r}=\langle p^2\rangle_r-p_r^2$. Local averages are normalized by phase volume. Equation (C3) assembles the variances from nonnegative factors.
$$
\begin{aligned}
V_{s,m}&=4f[6G_m^2u^2+aG_m^2|X|^2+bH^2|Z|^2],&
V_{p,m}&=4fbH^2|Z|^2,\\
V_{s,i}&=0,& V_{p,i}&=0,\\
Q_r^2&=\tfrac32(|s_r|^2+V_{s,r}),&
\langle p^2\rangle_r&=p_r^2+V_{p,r}.
\end{aligned} \tag{C3}
$$
$Q_r$ is the phase RMS von Mises stress and can be positive when the mean deviator vanishes. Set
$$
M_r=\frac{3\gamma_{0r}}{Y_r}\left(\frac{Q_r}{Y_r}\right)^{n_r-1},
\qquad
F_m=M_m(s_m/2,\;G_mu,\;G_mX,\;HZ),\qquad F_i=M_i s_i/2. \tag{C4}
$$
At $n_r=1$ use $M_r=3\gamma_{0r}/Y_r$ including at zero stress. At $n_r>1$, $Q_r=0$ gives $M_r=0$ for the current evaluation. At a permanently locked phase $M_r=0$ for every evaluation. Update $\dot z=F$ in the displayed order. A locked matrix freezes $P_m,v,A,B$ together. An elastic inclusion retains its elastic response and any supported fixed initial strain, ordinarily $P_i=0$.

Compute elastic storage $W_{\rm el}$, total Helmholtz energy $W$, entropy per volume $S$, and intrinsic dissipated power $D$ from the same fields.
$$
\begin{aligned}
W_{\rm el}&=\sum_r c_r\left[\frac{p_r^2+V_{p,r}}{2K_r}
                                   +\frac{Q_r^2}{6G_r}\right],&
W&=W_{\rm el}+\bar\chi(T),\\
S&=\sum_r c_r[3\alpha_r p_r-\chi'_r(T)],&
D&=\sum_r c_r M_r Q_r^2/3,\qquad
\bar\chi=\sum_r c_r\chi_r .
\end{aligned} \tag{C5}
$$
An equivalent strain-rate diagnostic on each active phase is $\Gamma_r=\gamma_{0r}(Q_r/Y_r)^{n_r}$. It equals the RMS of the local equivalent rate in the chosen phase-uniform comparison flow. Integrating $\Gamma_r$ gives an explicitly labeled **accumulated phase RMS rate**. The physical mean accumulated equivalent strain requires independently resolved local strain rates. A caloric example is $\chi_r=C_{\sigma r}[T-T_0-T\log(T/T_0)]$, $\chi'_r=-C_{\sigma r}\log(T/T_0)$, $\chi''_r=-C_{\sigma r}/T$. Select positive fixed-strain heat capacity $-T[\chi''_r+9K_r\alpha_r^2]>0$ over the operating range. Caloric terms have no effect on stress or the state solve at prescribed temperature.

**Optional full covariance.** Convert $X,Z$ to physical $3\times3$ deviators. Set $X_1=G_mX$, $Z_1=HZ$, $U_1=5X_1/3+5Z_1/6$, $V_1=5X_1/12+25Z_1/12$. For each of five Gauss–Legendre nodes $\mu_j$ and weights $g_j$ on $[-1,1]$ use nine azimuths $\phi_k=2\pi k/9$, $k=0,\ldots,8$. The unit vector is $n=(\sqrt{1-\mu_j^2}\cos\phi_k,\sqrt{1-\mu_j^2}\sin\phi_k,\mu_j)$ with weight $g_j/18$. Use $n\odot t=(nt^T+tn^T)/2$ and
$$
Y(n)=6G_mu(nn^T-I/3)+5(n^TZ_1n)I+
4\,\mathrm{dev}[n\odot(U_1 n)-(n^T V_1 n)nn^T]. \tag{C6}
$$
In six Mandel coordinates, $m_n=\mathcal M(Y(n))$, $\bar m=\sum_n w_n m_n$. Accumulate $C_m=f\sum_n w_n(m_n-\bar m)(m_n-\bar m)^T$, $C_i=0$. Add the outer product of each phase-mean stress for a raw second tensor. The product rule integrates the degree-eight terms. The pressure contraction with $\mathcal M(I)/3$ and the trace on the deviatoric subspace must reproduce (C3). This construction enforces positive semidefiniteness by a Gram sum. A significantly negative recovered variance indicates failure. Preserve the raw diagnostic for diagnosis. Clipping changes the moments and hides the error.

**Degeneracies.** Equal $G$, equal $K$, repeated relaxation poles and vanishing residues require no spectrum or contrast inversion. At equal $K$,
$$
\mathrm{tr}(\Sigma)/3=3K(E_h-\bar\alpha\theta),\qquad
\dot v=\frac{M_mG_m K}{K+k_b}[(\alpha_i-\alpha_m)\theta-v].
$$
Preserve $v$ for energy and phase outputs even if the mechanical bulk relaxation branch is invisible. For equal $\alpha$ all mechanical fields follow the isothermal calculation at $E-\alpha\theta I$ for the same fixed-coordinate history. At exactly $f=0$ or $1$ select the single present phase. Set $p=3K(E_h-\alpha\theta)$, $s=2G(E'-P)$, $Q=\sqrt{3/2}|s|$, $F_P=M s/2$, and both variances to zero. Integrate five deviators (or none when locked). Only the present phase has defined normalized statistics. Fill inactive schema slots with zero for a virgin record, carry them unchanged on compatible restart, and mark absent-phase outputs unavailable. At positive small fractions use (C1)–(C4) with their explicit phase formulas. A threshold that silently replaces a small phase by zero changes the model. At both phases locked, one elastic evaluation is sufficient.

**Linear bulk regression.** For constant matrix shear viscosity $\eta_m=1/M_m>0$, the bulk transfer at Laplace variable $s$ is $K_R+K_B s/(s+1/\tau_B)$, where
$$
K_R=K_mK_i/k_f,\quad K_B=\frac{w(K_i-K_m)^2 k_b}{k_f(k_f+k_b)},\quad
\tau_B=\frac{k_f+k_b}{M_mG_m k_f},\quad
\xi_B=K_B\tau_B=\frac{4w\eta_m(K_i-K_m)^2}{3k_f^2}. \tag{C7}
$$
The scalar branch is an independent check on (C1)–(C4). At equal bulk moduli use (C1) directly through the common zero in $K_B,\xi_B$.

## 3. State residual, derivative and implementation

A single backward-Euler (BE) substep of positive duration $h_t$ at $y_j$ takes the previous accepted substep state $z_o$ and solves
$$
R(z)=z-z_o-h_t F(y_j,z)=0,\qquad J=I-h_t F_z . \tag{C8}
$$
Use 21 unknowns for two flowing phases, 16 for a flowing matrix with locked particles, five for flowing particles with a locked matrix, and zero when both phases are locked. All right-hand sides use the **endpoint** phase mobilities. A temporary zero mobility at an iterate is never a reason to remove its phase from the unknowns. Eliminate the locked rows and columns while passing their fixed state values to field evaluation.

The following Jacobian uses ordinary affine maps and avoids separate derivatives of a norm or mobility at zero. From the phase strains above define $t_m=(s_m/2,G_mu,G_mX,HZ)$, $t_i=s_i/2$ and use (C9) to evaluate $Q_r$ as a Euclidean norm.
$$
\begin{aligned}
q_m^*&=\sqrt{3/2}\,(s_m,\sqrt{24 f}G_m u,
                       2\sqrt{fa}G_m X,2\sqrt{fb}H Z),\\
q_i^*&=\sqrt{3/2}\,s_i .
\end{aligned} \tag{C9}
$$
Deviators in this display have five coefficients. For any direction $(\delta y,\delta z)$ apply (C1)–(C2) to the direction to get $\delta p_r,\delta s_r,\delta u,\delta X,\delta Z$, then form $\delta t_r,\delta q_r^*$ by the same linear maps. $\delta\theta=\delta T$. This single evaluation includes differentiation of the equilibrium contrast. It is exact unit-column extraction for linear maps, without a finite-difference step size. For $Q_r>0$ set $\hat q_r=q_r^*/Q_r$ and
$$
\delta F_r=M_r\left[\delta t_r+(n_r-1)
     \frac{t_r}{Q_r}(\hat q_r\cdot\delta q_r^*)\right]. \tag{C10}
$$
At $n_r=1$ use $M_r\delta t_r$ everywhere. At $Q_r=0$, $n_r>1$ take $\delta F_r=0$ since the full vector flow is $O(Q_r^{n_r})$. This includes $1<n_r<2$. A phase lock has $\delta F_r=0$ identically. Use scaled Euclidean norms (e.g. BLAS nrm2), finite-value checks, and consistent units. A large finite Norton exponent may require log-domain calculation of positive powers. Treat overflow, singular parameter input and a failed factorization as distinct statuses. Literal zero viscosity, infinite stiffness and $n=\infty$ require different limiting equations.

Compute Jacobian columns in the six Mandel strain directions, the temperature direction and each active state direction. Precompute the constant maps in (C1), (C2), (C9) per immutable material record. Evaluate $F_z,F_y$ freshly at each iterate. Lagging $M$ or dropping its derivative changes the tangent. A general pivoted linear solve is suitable for $J$, which need not be Euclidean symmetric. The finite-step problem has a unique solution since the elastic storage is positive semidefinite and the phase rate potential in the increments is strictly convex and coercive on unlocked blocks at finite $n_r$. This property does not guarantee convergence of an undamped Newton iteration from arbitrary guesses.

**Suggested double-precision solver settings.** Use current $z_o$ as initial guess. Select positive characteristic strain $e_c$ from the engineering strain scale (e.g. $10^{-3}$), and stress scale $s_c$ from a representative nonzero material strength or $2G_m e_c$. Store the chosen scales in test metadata. Fix each row scale at substep start, e.g. $s_j^z=10^{-12}+10^{-9}\max(e_c,|z_{o,j}|,\|E_o\|,\|E_j\|,\max_r|\alpha_r\theta_j|)$ in strain units. At a trial root require both $\max |R_j|/s_j^z\le1$ and the **prospective Newton correction** $\max |(J^{-1}R)_j|/s_j^z\le1$. Both tests accept an exact elastic predictor without iteration. For mixed control use a separate stress residual scale in stress units. Report actual converged residuals and tighten tolerances for tangent and energy benchmarks when needed.

Use $\mathcal L=\frac12\|R/s^z\|_2^2$ for globalization. Given a solved Newton direction $p=-J^{-1}R$, accept the first $\lambda=1,1/2,\ldots$ satisfying $\mathcal L(z+\lambda p)\le(1-2\,10^{-4}\lambda)\mathcal L(z)$ with finite outputs. Freeze the row scaling during this search. After 12 backtracks or 25 Newton iterations request a local split. Recover from overly large trial states through backtracking. Nonfinite material inputs or impossible initialization should return a parameter/state error directly. If backtracking repeatedly fails, check units, state packing, Jacobian residual, presence flags and loading knots before increasing iteration limits.

## 4. Tangents, error control and commit

**Single-step derivative.** At the converged state, let $S_y$ denote the $6\times7$ partial derivative of Mandel macrostress at fixed $z$, and $S_z$ its derivative in active state directions. Obtain both by (C1)–(C2). Reuse the final factorization for the seven right-hand sides in (C11).
$$
JZ=h_t F_y,\qquad
[\,C_{\rm alg}\mid b_{\rm alg}\,]=S_y+S_z Z . \tag{C11}
$$
$Z$ has seven columns. The first six output columns map Mandel strain at fixed $T$ into Mandel stress. The last maps $T_+$ to stress at fixed $E_+$, old state, old controls and time step. It includes the temperature-induced change in relaxation over the step. The instantaneous fixed-state elastic tangent is $S_y$. The continuous ODE sensitivity solves $\dot Z=F_z Z+F_y\,\partial y(t)/\partial y_+$. Each corresponds to a different perturbation. For one exact BE root, the mechanical $C_{\rm alg}$ is symmetric by the incremental potential. If computing a seventh output $-S$, differentiate (C5), including $\bar\chi''$ in its direct temperature derivative.

**Accepted substep sequence.** On a fixed grid with substep endpoints $\lambda_j=(t_j-t_n)/\Delta t$, a linear ramp satisfies $B_j=\partial y_j/\partial y_+=\lambda_j I_7$. For fixed absolute intermediate knots use the derivative of the specified interpolant (a fixed independent knot has $B_j=0$). Starting with $Z_0=0$, propagate
$$
J_j Z_j=Z_{j-1}+h_j F_{y,j} B_j,\qquad
D_{y_+}\Sigma_+=S_{y,+}B_N+S_{z,+} Z_N. \tag{C12}
$$
Use the full chain including the first accepted half-step. Re-evaluating only the last-step tangent omits memory sensitivity. A differentiable change of $h_j$ would add $F_j\,\partial h_j/\partial y_+$ on the right. Use discrete bisection, freeze the accepted schedule when linearizing, and use that schedule for directional checks. Controller switches produce a piecewise differentiable update. A general composed tangent need not inherit the symmetry of one BE step. Keep both off-diagonal blocks when the host can use the full tangent; check any symmetry approximation in global solves.

**Automatic substepping.** Split at actual path knots first. A defensible reference policy compares a single full BE step with two half-steps over a candidate interval. For each monitored quantity $x$ use
$$
\epsilon_x=\frac{\|x_{2\times 1/2}-x_{1}\|_\infty}
 {a_x+r_x\max(\|x_{2\times1/2}\|_\infty,\|x_1\|_\infty)}.
$$
Monitor $z$, all six stresses, both present $Q_r$, and interval-integrated dissipation when used. Example starting budgets are $r_x=10^{-3}$, $a_z=10^{-5} e_c$, $a_\Sigma=a_Q=10^{-5}s_c$, $a_{\int D}=10^{-5}s_c e_c$. Specify absolute floors appropriate to the smallest residual signal of interest. If all $\epsilon_x\le1$ accept the two-half-step trajectory and its BE accumulators. Otherwise restore the interval start and subdivide. A failure during either trial follows the same recovery. This is a local error indicator. Establish the actual global history error by refining these settings. Use positive minimum duration and an explicit resource limit, e.g. 12 nested bisections or 4096 accepted elementary substeps per global trial. Return a cutback request with the last converged time and failure diagnostics when exceeded. No partial state reaches the global committed record. For grid-convergence verification use explicitly prescribed fixed grids without adaptive refinement.

**Mixed control.** Select independent stress components with a row-selector $P$ in the orthonormal basis, and prescribe complementary strain coordinates. Put $E_M=E_{\rm known}+P^T a$ for unknown conjugate strains $a$. Append $P\,\mathcal M(\Sigma)-\sigma_{\rm target}=0$ to (C8). The Newton matrix in block order $(z,a)$ is $\left(\begin{smallmatrix}J&-h_t F_E P^T\\P S_z&P S_E P^T\end{smallmatrix}\right)$, with $F_E,S_E$ the first six partial columns. Equivalently use a strain-controlled local solution and exact Schur block $P C_{\rm alg}P^T$ in an outer Newton solve. Fixed mixed paths require stress control to be met at each prescribed substep, with old-state sensitivity propagated through the enlarged system. Endpoint stress control with an assumed linear strain interpolation is a distinct loading protocol during substeps.

**Elastic and caloric diagnostic.** Let $o_{\rm el}=(\mathcal M(\Sigma),-3\sum c_r\alpha_r p_r)$, $o=(\mathcal M(\Sigma),-S)$, and $\delta=(\Delta y,\Delta z)$. For each converged positive-duration step under the baseline constant properties,
$$
\begin{aligned}
o_{{\rm el},+}\cdot\Delta y-\Delta W_{\rm el}-h_tD_+&=W_{\rm el}(\delta)\ge0,\\
o_+\cdot\Delta y-\Delta W-h_tD_+
 &=W_{\rm el}(\delta)+\bar\chi'(T_+)\Delta T-\Delta\bar\chi .
\end{aligned} \tag{C13}
$$
$W_{\rm el}(\delta)$ uses (C1)–(C5) on **increments** $\Delta E,\Delta\theta,\Delta z$, with caloric terms disabled. Homogeneous quadratic storage gives this exact identity. Residual error comes from imperfect local solves and floating-point arithmetic. To check total free energy, add the exact caloric increment to the elastic-conjugate work, or use the full conjugate with the displayed signed endpoint defect. With concave $\bar\chi$ this caloric defect is nonpositive. At an instantaneous elastic jump the exact elastic work uses the mean of the two endpoint elastic conjugates against $\Delta y$; no finite-duration viscous integral is associated with the jump. For a smooth trajectory accumulate $I_D\leftarrow I_D+h_tD_+$ on each accepted BE elementary substep. Store $W_{\rm el}(\delta)$ in a separate numerical-work account if desired. Only $I_D$ is the model's integrated intrinsic dissipation approximation. The diagnostic remainder is step-size dependent.

### Update pseudocode

```text
trial(committed, endpoint, dt, prescribed_path):
    validate material, units, domain, record and path
    work = local copy of committed
    split path at prescribed corners and jumps
    for segment in path:
        if instantaneous jump:
            keep z fixed and equilibrate at new controls
        else:
            attempt full and two half BE solves from segment start
            for each elementary solve:
                start at old z, leave locked slots unchanged
                evaluate contrasts, stress, phase norms and rates
                build residual and exact active Jacobian
                test scaled residual and prospective correction
                if needed, solve and backtrack; iterate
            if a solve fails or the error indicator exceeds 1:
                discard this segment trial and retry subdivided
            if subdivision budget exhausted:
                return recoverable failure and diagnostics
            accept the two half-step states into work
            accumulate intrinsic and numerical work separately
            retain accepted elementary endpoints for sensitivities
    propagate endpoint sensitivities on accepted path
    recompute stress, tangent, D, energy and requested moments
    return trial record and outputs
global_accept(trial): replace committed with trial
global_reject(trial): discard trial
```

A pure elastic jump at the end of a history still retains its endpoint sensitivity. Evaluate the final instantaneous stress with the carried pre-jump $Z$ and the correct jump endpoint mapping. A physical finite-duration hold at unchanged $E,T$ advances state and dissipates energy. Preserve a separate interface signal for a Jacobian-only query or initialization call.

## 5. Small-strain finite-element adapter and verification requirements

For a 3D Abaqus/Standard-style layout let $e_U=(E_{11},E_{22},E_{33},2E_{12},2E_{13},2E_{23})$. Define $L$ so $Le_U=(E_{11},E_{22},E_{33},\sqrt2E_{23},\sqrt2E_{13},\sqrt2E_{12})$. Its last three rows permute host entries $(6,5,4)$ in one-based indexing and multiply by $1/\sqrt2$. The physical stress list uses tensorial shear components, $\sigma_U=L^T\Sigma_M$. Work conjugacy then gives
$$
\mathrm{DDSDDE}=L^T C_{\rm alg}L,\qquad
\mathrm{DDSDDT}=L^T b_{\rm alg}. \tag{C14}
$$
Use $E_+=L(\mathrm{STRAN}+\mathrm{DSTRAN})$ as a Mandel vector **when the host passes total strain**, and $T_+=\mathrm{TEMP}+\mathrm{DTEMP}$ in absolute K. Compute $\theta$ exactly once. The baseline adapter owns both phase expansions, so omit a separate host material thermal expansion definition. In Abaqus/Standard a host expansion definition gives the routine mechanical strains after the host subtraction. An adapter deliberately using such a definition must restore the subtracted total thermal strain and apply the corresponding chain rule in the temperature column. A scalar effective expansion does not replace the mismatch-driven state. A Celsius host temperature must be converted to absolute K before using the caloric potential.

Use the caller's start-of-increment state on every local constitutive trial. Return only candidate end values. Keep mutable point state in caller-owned storage, not global arrays. Support host initialization/Jacobian-only requests, finite-time holds, rollback, and cutback semantics for each target analysis procedure. Distinguish those modes with the host contract, since both a hold and some Jacobian queries can have zero strain increment. Provide $W_{\rm el}$ and cumulative $I_D$ to appropriate host energy channels under the host's normalization, with one dissipative channel to avoid double counting. An optional output field may expose $D$ as a characterization observable. Fully coupled heat generation and its Jacobians require a separately specified heat-conversion model. For this adapter, use 3D infinitesimal strains, a fixed material frame, and a supported small-displacement solid formulation. Plane stress would require extra traction constraints; finite rotations require a different kinematic contract.

The host definitions of mechanical strain, engineering shear, thermal Jacobians, point history and suggested time increments are given in the [Abaqus/Standard 2026 UMAT reference](https://docs.software.vt.edu/abaqusv2026/English/SIMACAESUBRefMap/simasub-c-umat.htm).

| Implementation gate | Required check |
|---|---|
| Packing and tensor geometry | Check all 21 one-hot state entries, independent pure-shear planes, stress/strain work equality, rotated covariance and canonical restart through reversal. |
| Localization and limiting cases | Recover the homogeneous Norton phase, both exact fraction endpoints, the dilute limit, all-elastic result and common-CTE strain shift. Exercise locked matrix and inclusion separately, identical moduli and nearby unequal moduli. |
| Linear response | Check stationary kernel and hydrostatic jump/hold from (C7), strain-held heating, mechanically invisible equal-bulk thermal mode, repeated poles and independent mobility switches. |
| Numerical integration | Compare BE grids $h,h/2,h/4$ and high-accuracy ODE results on combined rotating strain/thermal cycles. Track $z,\Sigma,Q_r,D$ through zero mobility and reversals. |
| First derivatives | Test each of seven endpoint directions from an identical old record. Sweep central-difference sizes, scaling by strain and temperature. Test a single step and a frozen multi-substep grid independently. Compare all shear permutations after host conversion. |
| Physical balance | Check (C3) against Gram contractions, nonnegative $D$, symmetric PSD covariance up to roundoff, and (C13) including a freely expanding caloric-only example with negative signed total defect. |
| Transactional behavior | Force rejection mid-history and a substep failure. Retrying from the same committed record must reproduce the independently solved history, including physical elapsed time and accumulated dissipation. Compare strain, mixed and stress control for the same resolved path. |
| Characterization | Preserve the matched compact-state thermal collision, interacting-particle counterexample, and negative frozen-branch second moment. They test exact reproduction of known model discrepancies. Use a separate validation budget against physical composites. |

Suggested regression thresholds for well-conditioned binary64 unit cases are $10^{-8}$ relative for exact algebra after scaling and $10^{-6}$ relative per nonzero tangent block at its finite-difference plateau. Use an absolute norm in physically scaled units for vanishing signals. For the energy defect compare the residual in (C13) with a multiple of local nonlinear-solve tolerance times a force scale plus roundoff times the magnitudes of both endpoint energies and work terms. An analytical first-order BE convergence rate is tested on smooth histories with resolved time scales. Record observed rates and refine across corners. Engineering prediction accuracy has a separate, observable-specific validation budget.

**Executed reference checks.** In the point regression, the largest centered-difference column error over the seven endpoint directions of the composed two-half-step update was $2.75\times10^{-11}$. Restart, legacy-state permutation and failed-trial rollback reproduced their reference data exactly. In a separate verification, mixed and full-stress control reproduced the matched reference to a maximum absolute component difference of $1.51\times10^{-14}$ across the reported states, ports and controls in that benchmark’s consistent units. On a four-substep strain-controlled ramp in the same script, the relative norm error for the composed tangent was $1.34\times10^{-11}$, while $\|C-C^T\|_F/\|C\|_F=0.002451$ for the mechanical block. An enforced symmetric tangent would discard a resolved contribution on this path. The reproducibility package includes the point and mixed-control scripts, inputs and expected values. Controller tuning, host call semantics and end-to-end element/global convergence remain implementation gates.
