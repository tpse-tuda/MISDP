# MISDP Modeling Framework

The MISDP Modeling Framework (Python package `misdp`) is a library for modeling
**mixed-integer semidefinite programs** (MISDPs). You write a model in Python almost as it
appears in a paper; the framework checks it and writes a
[CBF version 2](http://cblib.zib.de/doc/format2.pdf) file that the
[SCIP-SDP](https://github.com/scipopt/SCIP-SDP) solver reads directly.

```python
import misdp as ms

m = ms.Model("beispiel_a")
y1 = m.add_var("y1", vtype="integer")
y2 = m.add_var("y2", vtype="integer")
m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
m.optimize(y1 + y2)
m.write("beispiel_a.cbf")
```

The framework also reads CBF files back and turns them into Python code or LaTeX.

> **Version 0.2.0.** The framework is under active development; a web interface follows
> in a later release.

## Where to start

- [Getting started](getting-started.md): install the framework and write your first model.
- [Tutorial](tutorial.md): stable set, Beispiel A and Max-Cut step by step.
- [Concepts](concepts.md): dual form, matrix variables, and the path from your code to the
  file.
- [Command line](cli.md): the `misdp` command for checking and converting files.
- [Error reference](errors.md): every error and warning, with an example and a fix.
- [API reference](api.md): the everyday syntax at a glance, then the full parameter
  lists (in Python, `help(ms.Model)` shows the same text).

The MISDP Modeling Framework is licensed under the Apache License 2.0.
