# Working on these models

Build outside the source tree. Use the root CMake and CTest commands in README.md. Test both the combined and two-phase-only configurations after build or layout changes. Point HCP_LIBRARY at the fresh shared object. Run Python without optimization so verification assertions stay active.

Keep the two material families independently selectable. Preserve the two-phase 21-coordinate restart and 23-slot UMAT record. Review docs/conventions.md before changing any shear mapping, state packing or derivative. Keep user routines reentrant and publish candidates only on success. Build separate UMAT images.

Keep original research archives, reference inputs and historical results intact. Use fresh output paths and compare to the documented tolerances. Record the scope of actual host runs separately from standalone and analytical evidence. Only prepare trusted source with the supported host tools. Keep build products, local installation paths, job trees and private instructions outside Git.
