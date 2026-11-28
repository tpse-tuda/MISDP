"""Model mixed-integer semidefinite programs in Python and export them as CBF files.

A first model with the public API:

    import misdp as ms

    m = ms.Model("stable_set")
    X = m.add_matrix_var(3, vtype="binary", name="X")
    m.add_constraint(X >> 0, name="psd")
    m.optimize(ms.trace(X), sense="max")
    m.write("stable_set.cbf")
"""

from misdp._version import __version__
from misdp.core import (
    ConstraintGroup,
    LinearConstraint,
    LinExpr,
    MatExpr,
    Model,
    PsdConstraint,
    SymMatrixVar,
    Var,
    VarVector,
    inner,
    matrix,
    quicksum,
    trace,
)
from misdp.errors import (
    BoundsRoundedWarning,
    CbfError,
    CbfParseError,
    CbfUnsupportedError,
    ChainedComparisonError,
    DimensionError,
    DuplicateNameError,
    EmptyModelError,
    ExecutionError,
    ExecutionTimeoutError,
    IndexOutOfRangeError,
    InfeasibleConstantConstraintError,
    InvalidBoundsError,
    InvalidNameError,
    InvalidVTypeError,
    IRValidationError,
    MisdpError,
    MisdpWarning,
    ModelingError,
    ModelMismatchError,
    NonFiniteCoefficientError,
    NonlinearExpressionError,
    NonSymmetricMatrixError,
    NoObjectiveWarning,
    NumericsWarning,
    ObjectiveReplacedWarning,
    TrivialConstraintWarning,
    UnsupportedConstruct,
)
from misdp.io.cbf_writer import write_cbf
from misdp.ir import ProblemIR

__all__ = [
    "__version__",
    # modeling API
    "ConstraintGroup",
    "LinExpr",
    "LinearConstraint",
    "MatExpr",
    "Model",
    "PsdConstraint",
    "SymMatrixVar",
    "Var",
    "VarVector",
    "inner",
    "matrix",
    "quicksum",
    "trace",
    # CBF output, IR
    "ProblemIR",
    "write_cbf",
    # errors and warnings (misdp.errors)
    "MisdpError",
    "ModelingError",
    "DimensionError",
    "NonSymmetricMatrixError",
    "NonlinearExpressionError",
    "InvalidBoundsError",
    "InvalidVTypeError",
    "DuplicateNameError",
    "InvalidNameError",
    "IndexOutOfRangeError",
    "ModelMismatchError",
    "InfeasibleConstantConstraintError",
    "ChainedComparisonError",
    "NonFiniteCoefficientError",
    "EmptyModelError",
    "UnsupportedConstruct",
    "IRValidationError",
    "CbfError",
    "CbfParseError",
    "CbfUnsupportedError",
    "ExecutionError",
    "ExecutionTimeoutError",
    "MisdpWarning",
    "ObjectiveReplacedWarning",
    "NoObjectiveWarning",
    "BoundsRoundedWarning",
    "TrivialConstraintWarning",
    "NumericsWarning",
]
