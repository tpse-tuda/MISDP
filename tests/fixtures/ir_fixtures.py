"""Authoritative IR fixtures matching the golden CBF files in ``tests/fixtures/cbf/``.

Change only after a team decision (issue labelled ``contract-change``).
See ``docs/plan/00-master.md`` section 5.4.1.
"""

from misdp.ir import Group, LinearRow, MatrixVarInfo, ProblemIR, PsdBlock, VarInfo

# min y1 + y2  s.t.  [[y1, 1.5], [1.5, y2]] PSD,  y1, y2 integer.  Optimum 4.
BEISPIEL_A = ProblemIR(
    name="beispiel_a",
    sense="MIN",
    variables=(VarInfo("y1", integer=True), VarInfo("y2", integer=True)),
    objective=((0, 1.0), (1, 1.0)),
    psd=(
        PsdBlock(
            "psd0",
            2,
            h=((0, 0, 0, 1.0), (1, 1, 1, 1.0)),
            d=((1, 0, 1.5),),
        ),
    ),
)

# Slide example on the path 0-1-2:
# max tr(X)  s.t.  X PSD,  X_uv = 0 for {u,v} in E,  X binary.  Optimum 3 (X = I).
STABLE_SET_P3 = ProblemIR(
    name="stable_set",
    sense="MAX",
    variables=tuple(
        VarInfo(f"X[{i},{j}]", True, 0.0, 1.0) for i in range(3) for j in range(i + 1)
    ),
    objective=((0, 1.0), (2, 1.0), (5, 1.0)),
    rows=(
        LinearRow("edge[0]", "L=", ((1, 1.0),)),
        LinearRow("edge[1]", "L=", ((4, 1.0),)),
    ),
    psd=(
        PsdBlock(
            "psd",
            3,
            h=(
                (0, 0, 0, 1.0),
                (1, 1, 0, 1.0),
                (2, 1, 1, 1.0),
                (3, 2, 0, 1.0),
                (4, 2, 1, 1.0),
                (5, 2, 2, 1.0),
            ),
        ),
    ),
    matrix_vars=(MatrixVarInfo("X", 3, 0, (0, 1, 2)),),
    groups=(
        Group("psd", None, (), (0,)),
        Group("edge", r"X_{uv} = 0 \quad \forall \{u,v\} \in E", (0, 1), ()),
    ),
)
