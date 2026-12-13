# Test fixtures (authoritative)

These files define the expected behaviour of the CBF writer and the meaning of the IR.
**Change them only after a team decision** (issue labelled `contract-change`, implemented by
the WP0 owner). Never edit a fixture to make a test pass: if a test disagrees with a fixture,
the code is wrong until the team decides otherwise.

| File | What it is |
| --- | --- |
| `cbf/beispiel_a.cbf` | Golden CBF file for Beispiel A, written with `annotate=False` |
| `cbf/stable_set_p3.cbf` | Golden CBF file for the slide example (stable set on a path), `annotate=False` |
| `ir_fixtures.py` | The matching IR objects `BEISPIEL_A` and `STABLE_SET_P3` |
| `scipsdp/readerrors/*.cbf` | SCIP-SDP's 20 reader-error CBF files, unchanged (Apache 2.0; source and notice in `scipsdp/README.md`) |

## The two problems

**Beispiel A** (`beispiel_a.cbf`, `BEISPIEL_A`)

    min  y1 + y2   s.t.  [[y1, 1.5], [1.5, y2]] ⪰ 0,   y1, y2 ∈ Z

Optimum **4**, attained at y = (1, 3), (2, 2) and (3, 1). The PSD constraint means y1, y2 ≥ 0
and y1·y2 ≥ 2.25, so (1, 2) with value 3 is infeasible.

**Stable set on the path 0–1–2** (`stable_set_p3.cbf`, `STABLE_SET_P3`), the example from the
project slides and master section 1:

    max  tr(X)   s.t.  X ⪰ 0,   X_uv = 0 for {u, v} ∈ {{0, 1}, {1, 2}},   X ∈ {0, 1}^{3×3} symmetric

Optimum **3**, attained at X = I and at X = I + e₀e₂ᵀ + e₂e₀ᵀ (eigenvalues 0, 1, 2).
In the file, X is six integer variables `X[i,j]` (i ≥ j, index i(i+1)/2 + j) with bounds
[0, 1], written as 6 `L+` and 6 `L-` bound rows after the two `L=` edge rows (master W4).

## Provenance

- Source: `docs/plan/00-master.md` section 5.4.1 (plan v1, 2026-11-10), copied into the
  repository in commit `68fe44d`. The files are byte for byte the code blocks of 5.4.1, with
  LF line endings and one trailing newline (`.gitattributes` keeps LF on Windows).
- `ir_fixtures.py` builds objects equal (`==`) to the IR code block in 5.4.1.

## How they were verified (2026-11-10, WP0 step 6)

1. **By hand against the CBF spec.** Each section was re-derived from the IR fixtures using the
   CBF version 2 specification (<https://cblib.zib.de/doc/format2.pdf>: sections 2.2, 2.4, 2.5,
   3.1, 3.2 and appendices A and B) and the writer rules W1–W6 of master 5.4. The result is
   identical to the committed files.
2. **Automatically, in `tests/test_fixtures.py`** (runs in CI):
   - byte rules: ASCII, no `\r`, no comments, one trailing newline, lines ≤ 509 bytes;
   - a small CBF parser written from the spec (independent of `misdp.io`) reads each golden
     file, and the result must equal the IR fixture translated with rule W4 (same rows, cones,
     coefficients, PSD blocks, integrality);
   - brute force with `numpy.linalg.eigvalsh` (PSD if the smallest eigenvalue ≥ −1e−9) over
     all integer points of a box:
     - Beispiel A over [−1, 7]²: the diagonal forces y ≥ 0, so every feasible point better
       than 4 would lie in [0, 3]², inside the box. The search is therefore a proof.
     - Stable set over [−1, 2]⁶ (4096 points), which contains all of {0, 1}⁶ and also checks
       that the bound rows cut off non-binary points.
3. **With SCIP-SDP 4.4.0** (SCIP 10.0.3, SoPlex 8.0.3, DSDP 5.8; build in
   `docs/tools/scipsdp-build.md`), command
   `scipsdp -c "read <file> optimize display solution quit"`:
   - `beispiel_a.cbf`: "optimal solution found", objective 4 (x_0 = x_1 = 2);
   - `stable_set_p3.cbf`: "optimal solution found", objective 3 (x_0 = x_2 = x_5 = 1, X = I).

## SCIP-SDP compatibility checklist (filled in by WP2/WP4)

Step 6 used SCIP-SDP 4.4.0 (build hash not recorded). Steps 30 and #88 used SCIP-SDP 4.4.0
built from the release tarball `scipsdp-4.4.0.tgz` (sha256
0113ae5da5283977315776bf24a4353eb8b8085a1ed328d91617bf789ed74403, banner
"GitHash: 540b093e-dirty"), SCIP 10.0.3, SoPlex 8.0.3 and DSDP 5.8. The public git commit
"update to version 4.4.0" (b8851022ef) differs: it refuses every `OBJBCOORD`. Every file in
step 30 was written by misdp's writer, and `tests/io/test_scipsdp_compat.py` (marker
`scipsdp`) repeats each check.

- [x] SCIP-SDP 4.4.0 reads `beispiel_a.cbf` and reports optimum 4 (2026-11-10, WP0 step 6)
- [x] SCIP-SDP 4.4.0 reads `stable_set_p3.cbf` and reports optimum 3 (2026-11-10, WP0 step 6);
      this also shows that `L-` rows and `BCOORD` are accepted
- [x] comment lines before `VER` are accepted, including misdp's whole annotation block
      (UTF-8 names, `# misdp+ ` continuation lines, lines up to 414 bytes): Beispiel A → 4
      (2026-11-12, WP2 step 30)
- [x] `OBJBCOORD` is accepted and added in the file's sense: MIN +10.5 → 14.5,
      MAX −4.25 → −1.25, constant only → 5 (2026-11-12, WP2 step 30)
- [x] `L-` rows with nonzero constants are read with the right sign (binding row with
      constant −7.5, upper bounds 0.5 and −1.25 → 2.25) (2026-11-12, WP2 step 30)
- [x] files without `INT` (→ 3), without `CON` (→ 4), without `PSDCON` (→ 2.25) and without
      objective data (W11, → 0) are accepted (2026-11-12, WP2 step 30)

Known limits of SCIP-SDP 4.4.0 for files that are valid CBF (each one run, 2026-11-12/13):
- a PSD block without variables is refused (master 6, #42);
- a PSD block whose `HCOORD` values all have magnitude at most 1e-9 is refused the same way,
  because `reading/removesmallval` (default TRUE) drops them (#83);
- any `OBJACOORD`, `ACOORD`, `BCOORD`, `HCOORD` or `DCOORD` value of magnitude 1e20 or more
  is refused (SCIP's infinity); `write_cbf_string` warns (WP2 step 30);
- an objective constant (`OBJBCOORD`) of magnitude 1e20 or more is read, but the reported
  objective value and status are meaningless (a MAX problem with constant −1e20 is reported
  unbounded); `write_cbf_string` warns (#88).
