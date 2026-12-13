# Changelog

## 0.2.0 (2026-12-14)

A complete package for testing.

- CBF reader: `misdp.read_cbf` reads CBF files (versions 1 to 3, without power cones),
  with a round trip on all fixtures and SCIP-SDP's reader-error files as tests.
- Back translation: `Model.read`, `Model.from_ir`, `Model.to_python` and
  `Model.to_latex`.
- Command line: `misdp check`, `misdp to-python`, `misdp to-latex` and `misdp convert`.
- The remaining examples: dual LMI, truss topology design, cardinality-constrained least
  squares and min-k partitioning.
- Documentation: a command-line page; the getting started guide, the tutorial, the error
  reference and the API reference cover reading files back.
- CI on Linux, macOS and Windows.

## 0.1.0 (2026-11-30)

First core version.

- Modeling API: `Model` with scalar, vector and symmetric matrix variables
  (`add_var`, `add_vars`, `add_matrix_var`), linear constraints, PSD constraints with
  `>> 0`, `add_constraint`, the objective with `optimize(expr, sense=...)`, and
  `compile()` to the canonical form `ProblemIR`.
- CBF version 2 writer (`Model.write`, `Model.to_cbf`, `misdp.write_cbf`) with
  `# misdp-` annotation comments for names and groups.
- Examples in `misdp.examples`: Beispiel A, stable set and Max-Cut, each tested against
  a brute-force oracle and SCIP-SDP 4.4.0.
