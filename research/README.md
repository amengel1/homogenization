# Research and provenance

For current commands start at the [project entry point](../README.md).

- [Step 1](two_phase/step1/) contains the original two-phase development and reproducibility package. [Step 2](two_phase/step2/) records the falsification assessment and counterexamples.
- Use the reconciled [mathematical reference](two_phase/step3/Thermoviscoplastic-Mathematical-Reference.pdf), [specification](two_phase/step3/Thermoviscoplastic-Implementation-Specification.md), [reconciliation](two_phase/step3/Thermoviscoplastic-Reconciliation.pdf) and [verification archive](two_phase/step3/Thermoviscoplastic-Verification.zip) for implementation. The [original implementation record](two_phase/codex/codex.md) is historical. All three tracked archives moved intact.
- The [HCP Step 1 guide](polycrystal/HCP-Guide.pdf), [editable source](polycrystal/HCP-Guide.tex), its figures, checks and [summary](polycrystal/results/summary.csv) are archived project material. Run pdflatex twice from that directory to rebuild the original guide. Follow the [current companion](../models/polycrystal/README.md) for code paths, interface changes and executed hosts.

The HCP implementation derives from the project Step 1 source (original hcp.cpp SHA-256 `f2991d80efddf8d3cfac26295fa8af5be7d6cbb4690f5c722c3fad2d0e48914b`). The independent NumPy checks are adapted from the accompanying verification script. The two-phase build definition and earlier report were recovered alongside copies matching the tracked sources. Eigen and scientific Python packages remain external. The cited journal papers are references. This reorganization adds no license grant.
