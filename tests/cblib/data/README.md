# Vendored CBLIB instances

Three mixed-integer SDP instances from the Conic Benchmark Library (CBLIB), copied byte for
byte as published (gzip-compressed CBF version 2). `tests/cblib/test_instances.py` compares
them with the models of `misdp.examples` (WP4 task 6, US-13). Do not edit them.

| File | SHA-256 | Same instance in SCIP-SDP |
| --- | --- | --- |
| `rt_2x3_3bars.cbf.gz` | `81650c5e4a1287ef3a741611ca2bfce6524cd640d3c09e7359d19e4f28a82bb6` | `instances/example_TT.dat-s.gz` (optimum 2.11803) |
| `kpart_clique_20_k3_6_7.cbf.gz` | `9a0b26d14934d91a2cb4e2ef21723ac00e1aa389eb0112c04b044ce26b7e795b` | none |
| `kpart_diw.15.4.29.cbf.gz` | `584dd44faae2ef6a583d8980ad8b544bd9139147585f18b50015391797127efc` | `instances/example_MkP.dat-s.gz` (optimum -95) |

The test also downloads `clsq_random_32_2_a.cbf.gz` (190 KB, SHA-256
`bb73fd444c5c7230b281151fec267c48ff9de15a975236c029a582f885b36f66`), the CBF twin of
SCIP-SDP's `example_CLS.dat-s.gz` (optimum 7.1485; the SDPA file adds the rows
-10 <= tau <= 10). It is not vendored because of its size. The download skips the test
only when the network is unreachable; a certificate error fails it. Python builds without
a system CA store (such as uv's standalone Python) need `SSL_CERT_FILE` pointing to a CA
bundle, for example `SSL_CERT_FILE=$(python -m certifi)` (needs the `certifi` package).

The "same instance" column was checked numerically during step 37 (same coefficients up to the
printed digits; the SDPA constant is the negated CBF constant). The SCIP-SDP files are at commit
`6dc76a717281e04a499ca61bd8a3428e3e946e7f`; optima from its `check/testset/short.solu`.

## Source

- URL: `https://cblib.zib.de/download/all/<file>`, downloaded 2026-11-13. A second download
  the same day gave the same SHA-256.
- Contributor (CBLIB `download/readme.txt`): Tristan Gally.
- Reference: T. Gally, M. E. Pfetsch, S. Ulbrich, A Framework for Solving Mixed-Integer
  Semidefinite Programs, Optimization Methods and Software 33(3):594-632, 2018,
  <https://doi.org/10.1080/10556788.2017.1322081> (preprint: Optimization
  Online, 2016, <https://optimization-online.org/?p=13906>). The `kpart_diw` instance comes from
  the node-capacitated graph partitioning benchmark of Ferreira et al. (2011), cited there.

## License

CBLIB's BSD-style data license; the full notice is in `LICENSE` next to this file. The files are
unmodified; only this README and `LICENSE` were added.
