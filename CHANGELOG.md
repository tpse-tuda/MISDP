# Changelog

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
