# Vendored SCIP-SDP files

`readerrors/` holds the 20 `.cbf` files of SCIP-SDP's `instances/readerrors/`, copied
byte for byte (the three SDPA `.dat-s` files there are left out). They are malformed or
unusual CBF files that SCIP-SDP's reader must reject. `tests/io/test_scipsdp_readerrors.py`
checks that misdp's reader raises a `CbfError` for each, except the three `*infinit*.cbf`
files, which are valid CBF and must read (WP2 task 5, plan PR #39). Do not edit them.

## Source

- Repository: <https://github.com/scipopt/SCIP-SDP>
- Commit: `6dc76a717281e04a499ca61bd8a3428e3e946e7f` (2026-09-21, head of `main`), which reports
  version 4.4.0 in `CMakeLists.txt`. GitHub has no `v4.4.0` tag (tags end at `v4.3.0`).
- Folder: <https://github.com/scipopt/SCIP-SDP/tree/6dc76a717281e04a499ca61bd8a3428e3e946e7f/instances/readerrors>
- The release tarball `scipsdp-4.4.0.tgz` (<https://www.opt.tu-darmstadt.de/scipsdp/>,
  SHA-256 `0113ae5da5283977315776bf24a4353eb8b8085a1ed328d91617bf789ed74403`) has an empty
  `instances/readerrors/` folder, so the files come from the commit above.
- Copied on 2026-11-12. Each file's git blob hash equals the upstream one
  (`git hash-object <file>` vs. the GitHub contents API at that commit).

## License

SCIP-SDP is licensed under the Apache License, Version 2.0; a copy is in `LICENSE` next to
this README. Upstream copyright notice (SCIP-SDP `README.md`):

    Copyright:
    - 2011-2013 Discrete Optimization, TU Darmstadt and EDOM, FAU Erlangen-Nürnberg
    - 2014- Discrete Optimization, TU Darmstadt

    Licensed under the Apache License, Version 2.0 (the "License"), see the `LICENSE` file.
    You may not use this file except in compliance with the License.
    You may obtain a copy of the License at https://www.apache.org/licenses/LICENSE-2.0 .

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

The files are unmodified. Only this README and `LICENSE` were added.
