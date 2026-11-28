"""Beispiel A: two integer variables and one 2x2 LMI (optimum 4).

The code compiles to the IR fixture ``BEISPIEL_A`` and writes the golden file
``beispiel_a.cbf``. The LMI says ``y1, y2 >= 0`` and ``y1 * y2 >= 2.25``; the
continuous optimum is 3 at ``(1.5, 1.5)``, the integer optimum 4, e.g. at ``(1, 3)``.
"""

from __future__ import annotations

import misdp as ms

TITLE = "Beispiel A: two integers and a 2x2 LMI"
REFERENCE = (
    "Educational example of the project briefing (team briefing 20.10.2026, "
    "Pfetsch 2026); misdp master plan section 5.4.1."
)
LATEX = r"""\begin{aligned}
\min\quad & y_1 + y_2 \\
\text{s.t.}\quad & \begin{pmatrix} y_1 & 1.5 \\ 1.5 & y_2 \end{pmatrix} \succeq 0, \\
& y_1, y_2 \in \mathbb{Z}
\end{aligned}"""
EXPECTED_OPTIMUM: float | None = 4.0
INSTANCE = r"""\paragraph{Data.} The formulation above holds all data.
\paragraph{Names.} The integer variables $y_1$ and $y_2$ are \verb|y1| and \verb|y2|."""
VARIABLE_NAMES: dict[str, str] = {"y_1": "y1", "y_2": "y2"}


def build() -> ms.Model:
    """Build Beispiel A.

    Returns
    -------
    Model
        The model ``beispiel_a`` (optimum 4).
    """
    m = ms.Model("beispiel_a")
    y1 = m.add_var("y1", vtype="integer")
    y2 = m.add_var("y2", vtype="integer")
    m.add_constraint(ms.matrix([[y1, 1.5], [1.5, y2]]) >> 0)
    m.optimize(y1 + y2)
    return m
