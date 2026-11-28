"""Tests for the error and warning hierarchy (master section 5.3)."""

import copy
import pickle
import warnings
from typing import Any

import pytest

import misdp.errors as errors
from misdp.errors import (
    CbfError,
    CbfParseError,
    CbfUnsupportedError,
    ExecutionError,
    ExecutionTimeoutError,
    IRValidationError,
    MisdpError,
    MisdpWarning,
    ModelingError,
)

# Child -> parent, exactly as drawn in master section 5.3.
HIERARCHY: dict[str, type[BaseException]] = {
    "MisdpError": Exception,
    "ModelingError": MisdpError,
    "DimensionError": ModelingError,
    "NonSymmetricMatrixError": ModelingError,
    "NonlinearExpressionError": ModelingError,
    "InvalidBoundsError": ModelingError,
    "InvalidVTypeError": ModelingError,
    "DuplicateNameError": ModelingError,
    "InvalidNameError": ModelingError,
    "IndexOutOfRangeError": ModelingError,
    "ModelMismatchError": ModelingError,
    "InfeasibleConstantConstraintError": ModelingError,
    "ChainedComparisonError": ModelingError,
    "NonFiniteCoefficientError": ModelingError,
    "EmptyModelError": ModelingError,
    "UnsupportedConstruct": ModelingError,
    "IRValidationError": MisdpError,
    "CbfError": MisdpError,
    "CbfParseError": CbfError,
    "CbfUnsupportedError": CbfError,
    "ExecutionError": MisdpError,
    "ExecutionTimeoutError": ExecutionError,
    "MisdpWarning": UserWarning,
    "ObjectiveReplacedWarning": MisdpWarning,
    "NoObjectiveWarning": MisdpWarning,
    "BoundsRoundedWarning": MisdpWarning,
    "TrivialConstraintWarning": MisdpWarning,
    "NumericsWarning": MisdpWarning,
}

CBF_LINE_ERRORS = [CbfParseError, CbfUnsupportedError]
# Errors constructed with (message, *, element=None, hint=None).
PLAIN_ERRORS = [
    getattr(errors, name)
    for name, parent in HIERARCHY.items()
    if issubclass(getattr(errors, name), MisdpError)
    and getattr(errors, name) not in (*CBF_LINE_ERRORS, IRValidationError)
]
WARNINGS = [getattr(errors, name) for name in HIERARCHY if "Warning" in name]


def make_instance(cls: type[BaseException]) -> BaseException:
    """Build one fully populated instance of any class in the hierarchy."""
    if cls is IRValidationError:
        return IRValidationError(
            ["row 3 has no coefficients", "variable 'x' is unnamed"]
        )
    if cls in CBF_LINE_ERRORS:
        return cls(
            "unknown cone 'Q'.",
            line_number=12,
            line="L+ 3 Q 2",
            element="c1",
            hint="Use L=, L+, L- or F.",
        )
    if issubclass(cls, MisdpError):
        return cls("Variable 'x': something is wrong.", element="x", hint="Fix it.")
    return cls("Variable 'x': coefficient 1e9 is large.")


def public_state(err: BaseException) -> dict[str, Any]:
    return {"type": type(err), "args": err.args, "str": str(err), "dict": vars(err)}


# --- hierarchy --------------------------------------------------------------


def test_all_lists_exactly_the_contract_classes() -> None:
    assert sorted(errors.__all__) == sorted(HIERARCHY)


@pytest.mark.parametrize(("name", "parent"), HIERARCHY.items())
def test_class_has_contract_parent(name: str, parent: type[BaseException]) -> None:
    cls = getattr(errors, name)
    assert cls.__bases__ == (parent,)
    assert cls.__doc__


def test_warnings_are_not_errors() -> None:
    for cls in WARNINGS:
        assert not issubclass(cls, MisdpError)


# --- MisdpError and plain subclasses ------------------------------------------


@pytest.mark.parametrize("cls", PLAIN_ERRORS)
def test_construction_with_element_and_hint(cls: type[MisdpError]) -> None:
    err = cls(
        "Constraint 'psd': matrix is not symmetric.", element="psd", hint="Check A."
    )
    assert err.message == "Constraint 'psd': matrix is not symmetric."
    assert err.element == "psd"
    assert err.hint == "Check A."
    assert err.args == ("Constraint 'psd': matrix is not symmetric.",)
    assert str(err) == "Constraint 'psd': matrix is not symmetric. Check A."


@pytest.mark.parametrize("cls", PLAIN_ERRORS)
def test_construction_defaults(cls: type[MisdpError]) -> None:
    err = cls("Model 'm': no variables.")
    assert err.element is None
    assert err.hint is None
    assert str(err) == "Model 'm': no variables."


def test_master_example_message() -> None:
    err = errors.IndexOutOfRangeError(
        "Matrix variable 'X': index (5, 0) is out of range for size 3.",
        element="X",
        hint="Valid labels: 0, 1, 2.",
    )
    assert str(err) == (
        "Matrix variable 'X': index (5, 0) is out of range for size 3. "
        "Valid labels: 0, 1, 2."
    )


def test_empty_hint_adds_nothing() -> None:
    assert str(MisdpError("Model 'm': bad.", hint="")) == "Model 'm': bad."


def test_element_and_hint_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        MisdpError("msg", "x")  # type: ignore[call-arg]


def test_catch_all_by_base_class() -> None:
    with pytest.raises(MisdpError, match="0 <= x <= 1"):
        raise errors.ChainedComparisonError(
            "Constraint: chained comparison 0 <= x <= 1.",
            hint="Use bounds or two separate constraints.",
        )


# --- IRValidationError --------------------------------------------------------


def test_ir_validation_error_lists_every_problem() -> None:
    problems = ["row 3 has no coefficients", "variable 'x' is unnamed"]
    err = IRValidationError(problems)
    assert err.problems == problems
    assert err.element is None
    assert err.hint is None
    assert str(err) == (
        "ProblemIR is invalid (2 problems):\n"
        "- row 3 has no coefficients\n"
        "- variable 'x' is unnamed"
    )


def test_ir_validation_error_singular() -> None:
    assert str(IRValidationError(["bad"])) == "ProblemIR is invalid (1 problem):\n- bad"


def test_ir_validation_error_copies_the_list() -> None:
    problems = ["bad"]
    err = IRValidationError(problems)
    problems.append("later")
    assert err.problems == ["bad"]


# --- CBF errors -----------------------------------------------------------------


@pytest.mark.parametrize("cls", CBF_LINE_ERRORS)
def test_cbf_error_prefixes_line_number(cls: type[CbfParseError]) -> None:
    err = cls("expected an integer.", line_number=7, line="VAR\tx")
    assert err.line_number == 7
    assert err.line == "VAR\tx"
    assert err.message == "expected an integer."
    assert err.element is None
    assert str(err) == "line 7: expected an integer."


@pytest.mark.parametrize("cls", CBF_LINE_ERRORS)
def test_cbf_error_with_hint(cls: type[CbfParseError]) -> None:
    err = make_instance(cls)
    assert str(err) == "line 12: unknown cone 'Q'. Use L=, L+, L- or F."
    assert isinstance(err, CbfError)


@pytest.mark.parametrize("cls", CBF_LINE_ERRORS)
def test_cbf_error_requires_line_information(cls: type[CbfParseError]) -> None:
    with pytest.raises(TypeError):
        cls("msg")  # type: ignore[call-arg]


# --- warnings -------------------------------------------------------------------


@pytest.mark.parametrize("cls", WARNINGS)
def test_warning_can_be_issued_and_filtered(cls: type[MisdpWarning]) -> None:
    with pytest.warns(MisdpWarning, match="large") as record:
        warnings.warn("Variable 'x': coefficient 1e9 is large.", cls, stacklevel=2)
    assert record[0].category is cls


# --- pickling and copying ---------------------------------------------------


@pytest.mark.parametrize("name", HIERARCHY)
@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_round_trip(name: str, protocol: int) -> None:
    err = make_instance(getattr(errors, name))
    restored = pickle.loads(pickle.dumps(err, protocol=protocol))
    assert public_state(restored) == public_state(err)


@pytest.mark.parametrize("name", HIERARCHY)
def test_copy_and_deepcopy(name: str) -> None:
    err = make_instance(getattr(errors, name))
    for clone in (copy.copy(err), copy.deepcopy(err)):
        assert clone is not err
        assert public_state(clone) == public_state(err)


def test_pickle_keeps_notes_and_skips_init() -> None:
    err = make_instance(CbfParseError)
    err.add_note("while reading model.cbf")
    restored = pickle.loads(pickle.dumps(err))
    assert restored.__notes__ == ["while reading model.cbf"]
    assert isinstance(restored, CbfParseError)
    assert restored.line_number == 12
    assert restored.line == "L+ 3 Q 2"
    assert restored.hint == "Use L=, L+, L- or F."
    assert restored.element == "c1"


def test_pickle_of_user_subclass_with_extra_attribute() -> None:
    restored = pickle.loads(
        pickle.dumps(_TimeoutWithLimitError("too slow.", timeout_s=2.5))
    )
    assert restored.timeout_s == 2.5
    assert str(restored) == "too slow."


class _TimeoutWithLimitError(ExecutionTimeoutError):
    """A subclass with a required keyword-only parameter, as WP5 might add."""

    def __init__(self, message: str, *, timeout_s: float) -> None:
        super().__init__(message)
        self.timeout_s = timeout_s
