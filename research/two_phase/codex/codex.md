# Implement thermo-viscoplastic UMAT

> The references you need are in $HOME/projects/homogenization
>
> User context
>
> Attachments:
> - # Educational C++ UMAT — Thermo-elasto-viscoplastic composite homogenization ##…: `~/.codex/attachments/22306fbb-3d5d-4dc1-8214-a8d8c0b1be94/Pasted text.txt`

<details><summary>5 previous messages</summary>

> I’ll read the attached UMAT specification and inspect the references in the project directory.
>
> I found all four supplied references. I’ll use the implementation specification for the fixed-coordinate equations and the verification archive as an independent check. I’m also using the write-like-me skill for the requested guide and verification report.
>
> The fixed-coordinate kernel compiles. I’ll now exercise the analytical tangent, restart handling, and Abaqus shear conversions against the supplied benchmark cases.
>
> The kernel reproduces the archived nonlinear path, and the standalone driver has generated four loading histories. I’ll now check composed tangents, failure rollback, and the Abaqus interface through both C++ and Fortran harnesses.
>
> Both interface harnesses passed, and the strain and temperature tangent errors are below \(3\times10^{-10}\) on the tested paths. Abaqus is unavailable here, so the single-element input remains unrun in Abaqus itself. I’ll record that distinction in the verification report.
</details>

Implemented the corrected 21-coordinate C++17 material model, an Abaqus/Standard UMAT adapter, and four standalone loading examples. The standalone solver supports adaptive substepping with a consistent tangent across the accepted steps. The UMAT uses one backward-Euler step per host increment and requests a cutback on local failure.

Both CTest targets passed. The C++ model reproduced the four-step reference path with a maximum macrostress discrepancy of \(3.55\times10^{-14}\) MPa. All seven stress derivative columns agreed with centered differences to within \(2.66\times10^{-10}\) normalized error. Restart, rollback, and first-order time convergence also passed.

Abaqus was unavailable, so the single-element deck remains untested in Abaqus itself. The native Fortran wrapper passed its standalone harness. Two archival scripts requiring SymPy were skipped.

- [README and build instructions](../../../models/two_phase/README.md)
- [Verification report](../../../models/two_phase/docs/VERIFICATION.md)
- [Example plots](../../../models/two_phase/examples/results/loading_histories.png)
- [Abaqus single-element input](../../../models/two_phase/examples/single_element.inp)

> You mention that Abaqus is unavailable, would it help to test in nautilus?

<details><summary>1 previous message</summary>

> I’ll check whether the local Nautilus checkout can run the UMAT directly and what an element test there would add to the existing harnesses.
</details>

Yes. Nautilus would add an end-to-end finite-element test of temperature transfer, reactions, and history updates through holds and cutbacks. We could compare each accepted increment with the standalone material-point solution on the same time grid. That would verify the Nautilus integration. Abaqus-specific calling behavior would still need an Abaqus run.

I tried it. Nautilus’s stock prescribed-temperature UMAT example completed six increments and took one cutback. An adapted single-element deck for our material passed preflight, but Nautilus rejected the C++-backed library because its `__tls_get_addr` import failed runtime admission. Our UMAT was never called. (Original diagnostic was local.)

> Nautilus is updated. Do you prefer to use the version that is built on mandrake (which does not yet contain the update) or build your own?

<details><summary>2 previous messages</summary>

> I’d build the updated revision so we can test the loader change directly. I’ll use the Nautilus verification workflow and keep the build separate from the Mandrake installation.
>
> The updated loader gets past the earlier TLS rejection. I found a second issue: the default CLI build creates executable-owned copies of some C++ runtime data. I’ll rebuild with GCC’s indirect external-data access option so the loader can verify that those symbols belong to the runtime.
</details>

I built the updated Nautilus revision (`c06f0875`) in a separate directory. The update resolved the earlier TLS rejection. I also used GCC’s `-mno-direct-extern-access` flag to keep C++ runtime symbols in their expected libraries and pass Nautilus’s normal loader checks.

The unchanged UMAT completed both single-element heat–hold–cool tests, one under displacement control and one under force control. Each ran 160 increments. Across all eight integration points, the largest stress difference from the standalone solver was \(9.0\times10^{-10}\) MPa. The checks also covered temperature, reactions, all 21 history coordinates, and the energy outputs.

The completed runs used a 0.03125 s increment to avoid an end-of-step rounding issue in Nautilus. Neither run took a cutback. Abaqus-specific behavior still awaits an Abaqus run. [Verification report](../../../models/two_phase/docs/VERIFICATION.md#finite-element-verification-in-nautilus)

