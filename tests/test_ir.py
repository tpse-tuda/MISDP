"""Tests for misdp.ir: invariants, equivalence, summary and dict round trip."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Any

import numpy as np
import pytest

from misdp import ir as ir_module
from misdp.errors import IRValidationError
from misdp.io import cbf_writer
from misdp.ir import (
    Group,
    LinearRow,
    MatrixVarInfo,
    ProblemIR,
    PsdBlock,
    VarInfo,
    VectorVarInfo,
)
from tests.fixtures.ir_fixtures import BEISPIEL_A, STABLE_SET_P3

replace = dataclasses.replace
FIXTURES = [BEISPIEL_A, STABLE_SET_P3]


def problems_of(ir: ProblemIR) -> list[str]:
    """Return the problems ``validate`` reports (fails if it does not raise)."""
    with pytest.raises(IRValidationError) as info:
        ir.validate()
    return info.value.problems


def assert_invalid(ir: ProblemIR, invariant: str, fragment: str) -> None:
    """Assert that ``validate`` reports ``invariant`` with ``fragment`` in it."""
    problems = problems_of(ir)
    matching = [p for p in problems if p.startswith(f"{invariant}: ")]
    assert matching, f"no {invariant} problem in {problems}"
    assert any(fragment in p for p in matching), matching


def small_ir(**changes: Any) -> ProblemIR:
    """Return a small valid IR with a vector variable, rows and a group."""
    base = ProblemIR(
        name="small",
        sense="MIN",
        variables=(
            VarInfo("z"),
            VarInfo("y[0]", integer=True, lb=0.0, ub=3.0),
            VarInfo("y[a]", lb=-1.5),
        ),
        objective=((0, 1.0), (2, -2.0)),
        rows=(
            LinearRow("eq", "L=", ((0, 1.0), (1, 1.0)), -1.0),
            LinearRow("ge", "L+", ((2, 3.0),)),
            LinearRow("le", "L-", ((0, 1.0),), 4.0),
        ),
        psd=(PsdBlock("P", 2, h=((0, 0, 0, 1.0), (2, 1, 0, 0.5)), d=((1, 1, 1.0),)),),
        vector_vars=(VectorVarInfo("y", 1, (0, "a")),),
        groups=(Group("g", r"x \ge 0", (1, 2), (0,)),),
    )
    return replace(base, **changes)


def permute_variables(ir: ProblemIR, order: list[int]) -> ProblemIR:
    """Return ``ir`` with variables reordered: new variable k is old ``order[k]``.

    Vector and matrix infos are dropped because they need consecutive entries.
    """
    new_index = {old: new for new, old in enumerate(order)}

    def vec(entries: tuple[tuple[int, float], ...]) -> tuple[tuple[int, float], ...]:
        return tuple(sorted((new_index[v], c) for v, c in entries))

    return replace(
        ir,
        variables=tuple(ir.variables[old] for old in order),
        objective=vec(ir.objective),
        rows=tuple(replace(r, coeffs=vec(r.coeffs)) for r in ir.rows),
        psd=tuple(
            replace(b, h=tuple(sorted((new_index[v], i, j, x) for v, i, j, x in b.h)))
            for b in ir.psd
        ),
        vector_vars=(),
        matrix_vars=(),
    )


# ---------------------------------------------------------------------------
# Valid IRs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ir", FIXTURES, ids=["beispiel_a", "stable_set_p3"])
def test_fixtures_validate(ir: ProblemIR) -> None:
    ir.validate()


def test_small_ir_validates() -> None:
    small_ir().validate()


def test_empty_problem_validates() -> None:
    # EmptyModelError is the writer's job (W10), not an IR invariant.
    ProblemIR("empty", "MIN", ()).validate()


def test_feasibility_problem_validates() -> None:
    small_ir(objective=(), has_objective=False).validate()


def test_string_labels_and_matrix_with_labels_validate() -> None:
    ir = ProblemIR(
        "m",
        "MAX",
        variables=(VarInfo("M[a,a]"), VarInfo("M[b,a]"), VarInfo("M[b,b]")),
        matrix_vars=(MatrixVarInfo("M", 2, 0, ("a", "b")),),
    )
    ir.validate()


def test_dataclasses_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        BEISPIEL_A.name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Invariants: one failing example each (plus edge cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"objective": ((5, 1.0),)}, "objective: entry 0: variable index 5"),
        ({"objective": ((-1, 1.0),)}, "variable index -1"),
        ({"objective": ((True, 1.0),)}, "variable index True"),
        ({"rows": (LinearRow("r", "L=", ((3, 1.0),)),)}, "row 'r' (index 0)"),
        ({"psd": (PsdBlock("P", 1, h=((7, 0, 0, 1.0),)),)}, "h entry 0: variable"),
        ({"vector_vars": (VectorVarInfo("y", 2, (0, "a")),)}, "vector variable 'y'"),
    ],
)
def test_i1_index_out_of_range(changes: dict[str, Any], fragment: str) -> None:
    assert_invalid(small_ir(**changes), "I1", fragment)


def test_i1_matrix_var_out_of_range() -> None:
    ir = replace(STABLE_SET_P3, matrix_vars=(MatrixVarInfo("X", 3, 1, (0, 1, 2)),))
    assert_invalid(ir, "I1", "matrix variable 'X'")


@pytest.mark.parametrize(
    ("objective", "fragment"),
    [
        (((2, 1.0), (0, 1.0)), "not sorted or duplicate"),
        (((0, 1.0), (0, 2.0)), "not sorted or duplicate"),
        (((0, 0.0),), "coefficient is zero"),
        (((0, math.inf),), "is not finite"),
        (((0, math.nan),), "is not finite"),
        (((0, "1"),), "is not a number"),
    ],
)
def test_i2_objective_entries(objective: Any, fragment: str) -> None:
    assert_invalid(small_ir(objective=objective), "I2", fragment)


def test_i2_row_coefficients_and_constants() -> None:
    rows = (
        LinearRow("eq", "L=", ((1, 1.0), (0, 1.0))),
        LinearRow("ge", "L+", ((0, 1.0),), math.nan),
    )
    problems = problems_of(small_ir(rows=rows, groups=()))
    assert any(p.startswith("I2: row 'eq'") and "not sorted" in p for p in problems)
    assert any(p.startswith("I2: row 'ge'") and "constant" in p for p in problems)


def test_i2_objective_constant_finite() -> None:
    assert_invalid(small_ir(objective_const=math.inf), "I2", "objective constant")


@pytest.mark.parametrize(
    ("block", "fragment"),
    [
        (PsdBlock("P", 2, h=((1, 0, 0, 1.0), (0, 0, 0, 1.0))), "not sorted"),
        (PsdBlock("P", 2, h=((0, 1, 0, 1.0), (0, 1, 0, 2.0))), "not sorted"),
        (PsdBlock("P", 2, h=((0, 0, 1, 1.0),)), "not in the lower triangle"),
        (PsdBlock("P", 2, h=((0, 2, 0, 1.0),)), "row 2 is out of range for size 2"),
        (PsdBlock("P", 2, h=((0, -1, -1, 1.0),)), "not in the lower triangle"),
        (PsdBlock("P", 2, h=((0, 0, 0, 0.0),)), "coefficient is zero"),
        (PsdBlock("P", 2, h=((0, 0, 0, math.inf),)), "not finite"),
        (PsdBlock("P", 2, h=(), d=((1, 1, 1.0), (0, 0, 1.0))), "d entry 1"),
        (PsdBlock("P", 2, h=(), d=((0, 1, 1.0),)), "not in the lower triangle"),
        (PsdBlock("P", 2, h=(), d=((1, 0, 0.0),)), "coefficient is zero"),
        (PsdBlock("P", 2, h=(), d=((1, 0.5, 1.0),)), "must be ints"),  # type: ignore[arg-type]
    ],
)
def test_i3_psd_entries(block: PsdBlock, fragment: str) -> None:
    assert_invalid(small_ir(psd=(block,), groups=()), "I3", fragment)


@pytest.mark.parametrize(
    ("var", "fragment"),
    [
        (VarInfo("z", lb=2.0, ub=1.0), "lower bound 2.0 > upper bound 1.0"),
        (VarInfo("z", lb=math.nan), "NaN"),
        (VarInfo("z", ub=math.nan), "NaN"),
        (VarInfo("z", lb=math.inf), "lower bound is +inf"),
        (VarInfo("z", ub=-math.inf), "upper bound is -inf"),
        (VarInfo("z", integer=True, lb=0.5), "fractional lower bound 0.5"),
        (VarInfo("z", integer=True, ub=2.5), "fractional upper bound 2.5"),
        (VarInfo("z", lb="0"), "bounds must be numbers"),  # type: ignore[arg-type]
    ],
)
def test_i4_bounds(var: VarInfo, fragment: str) -> None:
    ir = small_ir(variables=(var, *small_ir().variables[1:]))
    assert_invalid(ir, "I4", fragment)


# beyond the float range, and beyond the 4300 digits str() accepts (#87)
HUGE = 10**5000


@pytest.mark.parametrize(
    ("changes", "invariant", "where"),
    [
        ({"objective": ((0, HUGE),)}, "I2", "objective: entry 0"),
        ({"objective_const": -HUGE}, "I2", "objective constant"),
        (
            {"rows": (LinearRow("r", "L+", ((0, HUGE),)),), "groups": ()},
            "I2",
            "row 'r' (index 0): entry 0",
        ),
        (
            {"rows": (LinearRow("r", "L+", ((0, 1.0),), HUGE),), "groups": ()},
            "I2",
            "row 'r' (index 0): constant",
        ),
        (
            {"psd": (PsdBlock("P", 2, h=((0, 0, 0, HUGE),)),), "groups": ()},
            "I3",
            "h entry 0",
        ),
        (
            {"psd": (PsdBlock("P", 2, h=(), d=((1, 0, -HUGE),)),), "groups": ()},
            "I3",
            "d entry 0",
        ),
    ],
)
def test_numbers_too_large_for_a_float_are_problems(
    changes: dict[str, Any], invariant: str, where: str
) -> None:
    [problem] = problems_of(small_ir(**changes))
    assert problem.startswith(f"{invariant}: ")
    assert problem.endswith(f"{where}: number is too large for a float.")


@pytest.mark.parametrize(
    "var", [VarInfo("z", lb=-HUGE), VarInfo("z", ub=HUGE)], ids=["lb", "ub"]
)
def test_i4_bound_too_large_for_a_float(var: VarInfo) -> None:
    ir = small_ir(variables=(var, *small_ir().variables[1:]))
    assert problems_of(ir) == [
        "I4: variable 'z' (index 0): a bound is too large for a float."
    ]


def test_i4_integer_with_integral_float_bounds_is_valid() -> None:
    ir = small_ir(variables=(VarInfo("z", True, -2.0, 5.0), *small_ir().variables[1:]))
    ir.validate()


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        (
            {"variables": (VarInfo("z"), VarInfo("y[0]"), VarInfo("z"))},
            "variable name 'z'",
        ),
        (
            {"rows": (LinearRow("r", "L=", ()), LinearRow("r", "L=", ()))},
            "row name 'r'",
        ),
        (
            {"psd": (PsdBlock("P", 1, ()), PsdBlock("P", 1, ()))},
            "PSD block name 'P'",
        ),
        (
            {"groups": (Group("g", None, (), ()), Group("g", None, (), ()))},
            "group name 'g'",
        ),
        (
            {"vector_vars": (VectorVarInfo("z", 1, ()),)},
            "vector/matrix variable name 'z' is also a variable name",
        ),
    ],
)
def test_i5_unique_names(changes: dict[str, Any], fragment: str) -> None:
    ir = small_ir(**changes)
    if "vector_vars" not in changes:
        ir = replace(ir, vector_vars=())
    if "groups" not in changes:
        ir = replace(ir, groups=())
    assert_invalid(ir, "I5", fragment)


_SMALL = small_ir()
_UNHASHABLE = ["x"]
UNHASHABLE_NAME = {
    "variable": replace(
        _SMALL,
        variables=(VarInfo(_UNHASHABLE), *_SMALL.variables[1:]),  # type: ignore[arg-type]
    ),
    "row": replace(
        _SMALL, rows=(replace(_SMALL.rows[0], name=_UNHASHABLE), *_SMALL.rows[1:])
    ),
    "PSD block": replace(_SMALL, psd=(replace(_SMALL.psd[0], name=_UNHASHABLE),)),
    "group": replace(_SMALL, groups=(replace(_SMALL.groups[0], name=_UNHASHABLE),)),
    "vector variable": replace(
        _SMALL, vector_vars=(replace(_SMALL.vector_vars[0], name=_UNHASHABLE),)
    ),
    "matrix variable": replace(
        STABLE_SET_P3,
        matrix_vars=(replace(STABLE_SET_P3.matrix_vars[0], name=_UNHASHABLE),),
    ),
}


@pytest.mark.parametrize("ir", UNHASHABLE_NAME.values(), ids=UNHASHABLE_NAME.keys())
def test_unhashable_name_is_a_validation_problem(ir: ProblemIR) -> None:
    # the I5 duplicate check hashed every name and raised a raw TypeError
    problems = problems_of(ir)
    assert any(
        p.startswith("Types: ") and p.endswith("name must be a str.") for p in problems
    ), problems


def test_vector_entry_that_is_not_a_var_info_is_a_validation_problem() -> None:
    # the I6 entry-name check read .name of every entry and raised AttributeError
    variables = (*_SMALL.variables[:1], "y[0]", *_SMALL.variables[2:])
    problems = problems_of(small_ir(variables=variables))
    assert problems == ["Types: variables[1] is not a VarInfo."]


def test_array_name_inside_a_vector_is_a_validation_problem() -> None:
    # the I6 entry-name check compared the name with != and raised ValueError
    name = np.array([1, 2])
    variables = (_SMALL.variables[0], replace(_SMALL.variables[1], name=name))
    problems = problems_of(small_ir(variables=(*variables, *_SMALL.variables[2:])))
    assert "Types: variable array([1, 2]) (index 1): name must be a str." in problems
    assert any(p.startswith("I6: vector variable 'y': variable 1") for p in problems)


def test_equal_non_str_names_are_no_extra_i5_problem() -> None:
    # every non-str name is already a Types problem; I5 only compares str names
    variables = (VarInfo(5), VarInfo(5))  # type: ignore[arg-type]
    problems = problems_of(ProblemIR("m", "MIN", variables))
    assert problems == [
        "Types: variable 5 (index 0): name must be a str.",
        "Types: variable 5 (index 1): name must be a str.",
    ]


def test_unhashable_sense_is_a_validation_problem() -> None:
    # the sense check looked the value up in a dict and raised a raw TypeError
    problems = problems_of(small_ir(sense=["MIN"]))  # type: ignore[arg-type]
    assert problems == ["Types: sense must be 'MIN' or 'MAX', got ['MIN']."]


def test_i5_duplicate_vector_names() -> None:
    ir = small_ir(vector_vars=(VectorVarInfo("y", 1, (0,)), VectorVarInfo("y", 2, ())))
    assert_invalid(ir, "I5", "vector/matrix variable name 'y'")


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        # entry name does not follow name[label]
        ({"vector_vars": (VectorVarInfo("y", 1, (0, "b")),)}, "expected 'y[b]'"),
        # overlapping ranges
        (
            {
                "vector_vars": (
                    VectorVarInfo("y", 1, (0, "a")),
                    VectorVarInfo("w", 2, ("a",)),
                ),
            },
            "share variable 2",
        ),
        # D9: bool labels are not allowed
        ({"vector_vars": (VectorVarInfo("y", 1, (0, True)),)}, "label True"),
        # D9: tuple labels are not allowed
        ({"vector_vars": (VectorVarInfo("y", 1, ((0, 1),)),)}, "label (0, 1)"),  # type: ignore[arg-type]
        # labels are unique
        ({"vector_vars": (VectorVarInfo("y", 1, (0, 0)),)}, "occurs more than once"),
    ],
)
def test_i6_vector_structure(changes: dict[str, Any], fragment: str) -> None:
    assert_invalid(small_ir(**changes), "I6", fragment)


def test_i6_matrix_entry_names_use_no_space() -> None:
    variables = tuple(
        VarInfo(f"X[{i}, {j}]", True, 0.0, 1.0) for i in range(3) for j in range(i + 1)
    )
    ir = replace(STABLE_SET_P3, variables=variables)
    assert_invalid(ir, "I6", "expected 'X[1,0]'")


def test_i6_matrix_labels_match_size() -> None:
    ir = replace(STABLE_SET_P3, matrix_vars=(MatrixVarInfo("X", 3, 0, (0, 1)),))
    assert_invalid(ir, "I6", "has 2 labels for size 3")


def test_i6_vector_and_matrix_overlap() -> None:
    ir = replace(STABLE_SET_P3, vector_vars=(VectorVarInfo("X", 0, (0,)),))
    problems = problems_of(ir)
    assert any(p.startswith("I6:") and "share variable 0" in p for p in problems)


@pytest.mark.parametrize(
    ("groups", "fragment"),
    [
        ((Group("g", None, (3,), ()),), "row index 3 is out of range"),
        ((Group("g", None, (), (1,)),), "PSD block index 1 is out of range"),
        (
            (Group("g", None, (0,), ()), Group("h", None, (0,), ())),
            "row 0 belongs to group 'g' and group 'h'",
        ),
        ((Group("g", None, (), (0, 0)),), "PSD block 0 belongs to group 'g'"),
    ],
)
def test_i7_groups(groups: tuple[Group, ...], fragment: str) -> None:
    assert_invalid(small_ir(groups=groups), "I7", fragment)


@pytest.mark.parametrize(("name", "shown"), [(5, "5"), (None, "None"), (b"g", "b'g'")])
def test_group_name_must_be_a_str(name: object, shown: str) -> None:
    # validate checked every other name but not Group.name (#312)
    group = Group(name, None, (1, 2), (0,))  # type: ignore[arg-type]
    assert problems_of(small_ir(groups=(group,))) == [
        f"Types: group {shown}: name must be a str."
    ]


def test_group_name_problem_is_listed_with_other_problems() -> None:
    group = Group(5, None, (3,), ())  # type: ignore[arg-type]
    problems = problems_of(small_ir(groups=(group,)))
    assert "Types: group 5: name must be a str." in problems
    assert any(p.startswith("I7: group 5: row index 3") for p in problems), problems


@pytest.mark.parametrize(
    "changes",
    [
        {"has_objective": False},
        {"has_objective": False, "objective": (), "objective_const": 1.0},
    ],
)
def test_i8_no_objective_means_no_objective_data(changes: dict[str, Any]) -> None:
    assert_invalid(small_ir(**changes), "I8", "has_objective is False")


def test_i9_psd_block_size() -> None:
    assert_invalid(small_ir(psd=(PsdBlock("P", 0, ()),), groups=()), "I9", "size 0")


def test_i9_matrix_var_size() -> None:
    ir = replace(STABLE_SET_P3, matrix_vars=(MatrixVarInfo("X", 0, 0, ()),))
    assert_invalid(ir, "I9", "matrix variable 'X': size 0")


def test_i10_rows_grouped_by_cone() -> None:
    rows = (
        LinearRow("ge", "L+", ((2, 3.0),)),
        LinearRow("eq", "L=", ((0, 1.0),)),
    )
    assert_invalid(small_ir(rows=rows, groups=()), "I10", "rows must be grouped")


def test_i10_unknown_cone() -> None:
    rows = (LinearRow("q", "Q", ((0, 1.0),)),)  # type: ignore[arg-type]
    assert_invalid(small_ir(rows=rows, groups=()), "I10", "cone 'Q'")


def test_types_sense_and_containers() -> None:
    bad_sense = small_ir(sense="max")  # type: ignore[arg-type]
    assert any("sense must be" in p for p in problems_of(bad_sense))
    bad_rows = small_ir(rows=[])  # type: ignore[arg-type]
    assert problems_of(bad_rows) == ["Types: 'rows' must be a tuple."]


def test_all_problems_are_collected() -> None:
    ir = small_ir(
        objective=((9, 1.0),),
        variables=(VarInfo("z", lb=1.0, ub=0.0), *small_ir().variables[1:]),
        psd=(PsdBlock("P", 0, ()),),
        has_objective=False,
    )
    problems = problems_of(ir)
    invariants = {p.split(":")[0] for p in problems}
    assert {"I1", "I4", "I8", "I9"} <= invariants


# ---------------------------------------------------------------------------
# equivalent() and diff()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ir", [*FIXTURES, small_ir()])
def test_equivalent_is_reflexive(ir: ProblemIR) -> None:
    assert ir.equivalent(ir)
    assert ir.equivalent(ir, compare_names=True, match_by="name")
    assert ir.diff(ir, ignore_row_order=True, compare_names=True) == []


def test_changed_coefficient_is_detected() -> None:
    other = replace(BEISPIEL_A, objective=((0, 1.0), (1, 2.0)))
    assert not BEISPIEL_A.equivalent(other)
    assert BEISPIEL_A.diff(other) == ["objective: entry 'y2': self 1.0, other 2.0"]


def test_coefficient_within_tolerance_is_equal() -> None:
    other = replace(BEISPIEL_A, objective=((0, 1.0), (1, 1.0 + 1e-12)))
    assert BEISPIEL_A.equivalent(other)
    assert not BEISPIEL_A.equivalent(other, tol=1e-14)


def test_tolerance_is_relative_for_large_values() -> None:
    a = replace(BEISPIEL_A, objective_const=1e12)
    b = replace(BEISPIEL_A, objective_const=1e12 + 100.0)
    assert a.equivalent(b)  # 100 <= 1e-9 * 1e12
    assert not a.equivalent(b, tol=1e-11)


def test_renamed_variable_only_with_compare_names() -> None:
    renamed = replace(
        BEISPIEL_A, variables=(VarInfo("a", integer=True), VarInfo("y2", integer=True))
    )
    assert BEISPIEL_A.equivalent(renamed)
    assert not BEISPIEL_A.equivalent(renamed, compare_names=True)
    assert (
        "name self 'y1', other 'a'" in BEISPIEL_A.diff(renamed, compare_names=True)[0]
    )


def test_permuted_rows_only_with_ignore_row_order() -> None:
    a = small_ir(groups=())
    rows = (
        LinearRow("eq2", "L=", ((1, 2.0),)),
        LinearRow("eq", "L=", ((0, 1.0), (1, 1.0)), -1.0),
    )
    a = replace(a, rows=(LinearRow("eq", "L=", ((0, 1.0), (1, 1.0)), -1.0), rows[0]))
    b = replace(a, rows=rows)
    assert not a.equivalent(b)
    assert a.equivalent(b, ignore_row_order=True)
    assert a.equivalent(b, ignore_row_order=True, compare_names=True)


def test_ignore_row_order_keeps_cone_and_multiplicity() -> None:
    row = LinearRow("r", "L+", ((0, 1.0),))
    a = small_ir(rows=(row, replace(row, name="s")), groups=())
    b = small_ir(rows=(row, replace(row, name="s", cone="L-")), groups=())
    assert not a.equivalent(b, ignore_row_order=True)
    c = small_ir(rows=(row,), groups=())
    diff = a.diff(c, ignore_row_order=True)
    assert diff == ["row 1 ('s', L+) has no match in other"]


def test_ignore_row_order_matches_within_tolerance() -> None:
    a = small_ir(groups=())
    rows_b = tuple(
        replace(r, const=r.const + 1e-12) for r in (a.rows[0], a.rows[2], a.rows[1])
    )
    b = replace(a, rows=(rows_b[0], rows_b[2], rows_b[1]))
    assert a.equivalent(b, ignore_row_order=True)


def test_permuted_psd_blocks_only_with_ignore_row_order() -> None:
    p1 = PsdBlock("P1", 1, ((0, 0, 0, 1.0),))
    p2 = PsdBlock("P2", 2, ((1, 1, 1, 1.0),), ((1, 0, 0.5),))
    a = small_ir(psd=(p1, p2), groups=())
    b = small_ir(psd=(p2, p1), groups=())
    assert not a.equivalent(b)
    assert a.equivalent(b, ignore_row_order=True)
    changed = small_ir(psd=(replace(p2, d=((1, 0, 0.6),)), p1), groups=())
    assert not a.equivalent(changed, ignore_row_order=True)


def test_match_by_name_with_permuted_variables() -> None:
    order = [5, 3, 0, 4, 1, 2]
    shuffled = permute_variables(STABLE_SET_P3, order)
    shuffled.validate()
    plain = replace(STABLE_SET_P3, matrix_vars=())
    assert not plain.equivalent(shuffled)
    assert plain.equivalent(shuffled, match_by="name")


def test_match_by_name_detects_a_real_change() -> None:
    shuffled = permute_variables(STABLE_SET_P3, [5, 3, 0, 4, 1, 2])
    rows = (shuffled.rows[0], replace(shuffled.rows[1], coeffs=((0, 1.0),)))
    changed = replace(shuffled, rows=rows)
    diff = STABLE_SET_P3.diff(changed, match_by="name")
    assert diff and "row 1 ('edge[1]')" in diff[0]


def test_match_by_name_reports_missing_names() -> None:
    other = replace(
        BEISPIEL_A, variables=(VarInfo("y1", integer=True), VarInfo("w", integer=True))
    )
    diff = BEISPIEL_A.diff(other, match_by="name")
    assert "variable 'w' (index 1) exists only in other" in diff
    assert "variable 'y2' (index 1) exists only in self" in diff
    assert not BEISPIEL_A.equivalent(other, match_by="name")


def test_different_number_of_variables() -> None:
    other = replace(BEISPIEL_A, variables=(*BEISPIEL_A.variables, VarInfo("y3")))
    assert BEISPIEL_A.diff(other) == ["number of variables: self 2, other 3"]


def test_variable_type_and_bounds_are_compared() -> None:
    other = replace(BEISPIEL_A, variables=(VarInfo("y1"), VarInfo("y2", True, 0.0)))
    diff = BEISPIEL_A.diff(other)
    assert any("integer self True, other False" in line for line in diff)
    assert any("lb self -inf, other 0.0" in line for line in diff)


def test_sense_objective_flag_and_model_name() -> None:
    other = replace(BEISPIEL_A, sense="MAX", name="x")
    assert BEISPIEL_A.diff(other) == ["sense: self MIN, other MAX"]
    assert "model name: self 'beispiel_a', other 'x'" in BEISPIEL_A.diff(
        other, compare_names=True
    )
    feas = replace(BEISPIEL_A, objective=(), has_objective=False)
    assert "has_objective: self True, other False" in BEISPIEL_A.diff(feas)


def test_groups_and_structures_only_with_compare_names() -> None:
    other = replace(
        STABLE_SET_P3,
        groups=(Group("psd", None, (), (0,)), Group("edge", "changed", (0, 1), ())),
        matrix_vars=(),
    )
    assert STABLE_SET_P3.equivalent(other)
    diff = STABLE_SET_P3.diff(other, compare_names=True)
    assert "matrix variable 'X' exists only in self" in diff
    assert any(line.startswith("group 'edge': latex") for line in diff)


def test_group_members_compared_by_row_name() -> None:
    a = small_ir()
    b = replace(a, rows=(a.rows[0], a.rows[2], a.rows[1]), groups=())
    b = replace(b, rows=(a.rows[0], a.rows[1], a.rows[2]))
    b = replace(b, groups=(Group("g", r"x \ge 0", (2, 1), (0,)),))
    assert a.diff(b, compare_names=True) == ["group 'g': members differ"]
    assert a.equivalent(b, compare_names=True, ignore_row_order=True)


def test_diff_is_empty_exactly_when_equivalent() -> None:
    other = replace(BEISPIEL_A, objective_const=1.0)
    assert BEISPIEL_A.equivalent(other) is (BEISPIEL_A.diff(other) == [])
    assert BEISPIEL_A.equivalent(BEISPIEL_A) is (BEISPIEL_A.diff(BEISPIEL_A) == [])


def test_diff_is_limited() -> None:
    n = 300
    a = ProblemIR("a", "MIN", tuple(VarInfo(f"x{i}") for i in range(n)))
    b = replace(a, variables=tuple(VarInfo(f"x{i}", lb=0.0) for i in range(n)))
    diff = a.diff(b)
    assert len(diff) == 101
    assert diff[-1] == "... stopped after 100 differences."


def test_invalid_match_by_raises() -> None:
    with pytest.raises(ValueError, match="match_by"):
        BEISPIEL_A.equivalent(BEISPIEL_A, match_by="position")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------


def test_summary_stable_set() -> None:
    assert STABLE_SET_P3.summary() == {
        "name": "stable_set",
        "sense": "MAX",
        "variables": 6,
        "integer_variables": 6,
        "rows_by_cone": {"L=": 2, "L+": 0, "L-": 0},
        "bound_rows": 12,
        "psd_blocks": [3],
        "has_objective": True,
    }


def test_summary_small() -> None:
    summary = small_ir().summary()
    assert summary["rows_by_cone"] == {"L=": 1, "L+": 1, "L-": 1}
    assert summary["bound_rows"] == 3
    assert summary["integer_variables"] == 1
    assert json.dumps(summary)


# ---------------------------------------------------------------------------
# to_dict() / from_dict()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ir", [*FIXTURES, small_ir()])
def test_dict_round_trip_through_json(ir: ProblemIR) -> None:
    text = json.dumps(ir.to_dict(), allow_nan=False)
    rebuilt = ProblemIR.from_dict(json.loads(text))
    assert rebuilt == ir
    rebuilt.validate()


def test_infinite_bounds_are_strings() -> None:
    data = BEISPIEL_A.to_dict()
    assert data["ir_version"] == 1
    assert data["variables"][0] == {
        "name": "y1",
        "integer": True,
        "lb": "-inf",
        "ub": "inf",
    }


def test_from_dict_uses_defaults() -> None:
    ir = ProblemIR.from_dict(
        {"name": "m", "sense": "MIN", "variables": [{"name": "x"}]}
    )
    assert ir == ProblemIR("m", "MIN", (VarInfo("x"),))


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        ({"sense": "max"}, "ir.sense: expected 'MIN' or 'MAX'"),
        ({"ir_version": 2}, "unsupported version 2"),
        ({"ir_version": True}, "unsupported version True"),
        ({"extra": 1}, "unknown key 'extra'"),
        ({"variables": [{"name": "x", "lb": "-infinity"}]}, "ir.variables[0].lb"),
        ({"variables": [{"lb": 0}]}, "missing key 'name'"),
        ({"objective": [[0]]}, "ir.objective[0]: expected 2 elements"),
        ({"objective": [[0.0, 1.0]]}, "ir.objective[0][0]: expected an int"),
        ({"rows": [{"name": "r", "cone": "Q", "coeffs": []}]}, "ir.rows[0].cone"),
        ({"psd": [{"name": "P", "size": 1, "h": [[0, 0, 0]]}]}, "ir.psd[0].h[0]"),
        ({"vector_vars": [{"name": "v", "first_var": 0, "labels": [1.5]}]}, "labels"),
        ({"groups": [{"name": "g", "latex": 3}]}, "ir.groups[0].latex"),
        ({"groups": [{"name": 5}]}, "ir.groups[0].name: expected a string"),
        ({"has_objective": 1}, "expected true or false"),
        ({"variables": {}}, "ir.variables: expected a list"),
        ({"variables": [{"name": "x", "ub": HUGE}]}, "ir.variables[0].ub: number is"),
        ({"objective_const": -HUGE}, "ir.objective_const: number is too large"),
    ],
)
def test_from_dict_rejects_bad_data(change: dict[str, Any], fragment: str) -> None:
    data = {"name": "m", "sense": "MIN", "variables": [{"name": "x"}], **change}
    with pytest.raises(IRValidationError) as info:
        ProblemIR.from_dict(data)
    assert len(info.value.problems) == 1
    assert info.value.problems[0].startswith("from_dict: ")
    assert fragment in info.value.problems[0]


def test_from_dict_does_not_validate() -> None:
    data = BEISPIEL_A.to_dict()
    data["objective"] = [[5, 1.0]]
    ir = ProblemIR.from_dict(data)
    assert_invalid(ir, "I1", "objective")


def test_from_dict_rejects_non_dict() -> None:
    with pytest.raises(IRValidationError, match="expected an object"):
        ProblemIR.from_dict([])  # type: ignore[arg-type]


def test_module_example() -> None:
    import doctest

    import misdp.ir

    result = doctest.testmod(misdp.ir)
    assert result.failed == 0
    assert result.attempted > 0


def test_types_of_entries_are_reported() -> None:
    ir = small_ir(
        variables=(VarInfo(1, integer=1), *small_ir().variables[1:]),  # type: ignore[arg-type]
        objective=([0, 1.0],),  # type: ignore[arg-type]
        rows=(LinearRow("r", "L=", ((0, 1.0, 2.0),)), "row"),  # type: ignore[arg-type]
        psd=(PsdBlock("P", 1, ((0, 0, 0),), ((0, 0),)), "block"),  # type: ignore[arg-type]
        groups=(Group("g", 5, [0], ()), "group"),  # type: ignore[arg-type]
        vector_vars=("vec",),  # type: ignore[arg-type]
    )
    problems = problems_of(ir)
    expected = [
        "name must be a str",
        "integer must be a bool",
        "objective: entry 0 is not a (var, coef) tuple",
        "entry 0 is not a (var, coef) tuple",
        "rows[1] is not a LinearRow",
        "h entry 0 is not a (var, row, col, value) tuple",
        "d entry 0 is not a (row, col, value) tuple",
        "psd[1] is not a PsdBlock",
        "latex must be a str or None",
        "row indices must be a tuple",
        "groups[1] is not a Group",
        "vector_vars[0] is not a VectorVarInfo",
    ]
    for fragment in expected:
        assert any(p.startswith("Types: ") and fragment in p for p in problems), (
            fragment
        )


def test_sense_is_ignored_without_objective() -> None:
    feas_min = replace(BEISPIEL_A, objective=(), has_objective=False)
    feas_max = replace(feas_min, sense="MAX")
    assert feas_min.equivalent(feas_max)
    assert not BEISPIEL_A.equivalent(replace(BEISPIEL_A, sense="MAX"))


def test_ignore_row_order_agrees_with_ordered_compare_on_tiny_entries() -> None:
    # 0.1 + 0.2 - 0.3 leaves 5.5e-17 in one build order and exactly 0 in another.
    variables = (VarInfo("a"), VarInfo("b"))
    tiny = ProblemIR(
        "m", "MIN", variables, rows=(LinearRow("r", "L=", ((0, 1.0), (1, 5.5e-17))),)
    )
    clean = ProblemIR("m", "MIN", variables, rows=(LinearRow("r", "L=", ((0, 1.0),)),))
    block_tiny = PsdBlock("p", 1, h=((0, 0, 0, 1.0), (1, 0, 0, 5.5e-17)))
    block_clean = PsdBlock("p", 1, h=((0, 0, 0, 1.0),))
    assert tiny.equivalent(clean)
    assert tiny.equivalent(clean, ignore_row_order=True)
    assert replace(tiny, psd=(block_tiny,)).equivalent(
        replace(clean, psd=(block_clean,)), ignore_row_order=True
    )


def test_empty_vector_shares_no_variable() -> None:
    ir = replace(STABLE_SET_P3, vector_vars=(VectorVarInfo("e", 2, ()),))
    ir.validate()


def test_i1_non_int_index_is_named_as_such() -> None:
    ir = replace(BEISPIEL_A, objective=((0.0, 1.0),))
    with pytest.raises(IRValidationError) as info:
        ir.validate()
    assert info.value.problems == [
        "I1: objective: entry 0: variable index 0.0 is not an int."
    ]


# -- ints too long for str(): validate still lists problems (#187 item 2) -------------


def _with(**changes: Any) -> ProblemIR:
    return ProblemIR(
        **{"name": "m", "sense": "MIN", "variables": (VarInfo("a"),), **changes}
    )


TOO_LONG = {
    "objective index": _with(objective=((HUGE, 1.0),)),
    "row index": _with(rows=(LinearRow("r", "L+", ((HUGE, 1.0),)),)),
    "psd position": _with(psd=(PsdBlock("b", 1, ((0, HUGE, 0, 1.0),)),)),
    "psd constant position": _with(psd=(PsdBlock("b", 1, (), ((HUGE, 0, 1.0),)),)),
    "vector first_var": _with(vector_vars=(VectorVarInfo("v", HUGE, (0,)),)),
    "matrix size": _with(matrix_vars=(MatrixVarInfo("M", HUGE, 0, (0,)),)),
    "matrix first_var": _with(matrix_vars=(MatrixVarInfo("M", 1, HUGE, (0,)),)),
    "group index": _with(
        rows=(LinearRow("r", "L+", ((0, 1.0),)),),
        groups=(Group("g", None, (HUGE,), ()),),
    ),
    "label": _with(vector_vars=(VectorVarInfo("v", 0, (HUGE,)),)),
    "duplicate psd constant position": _with(
        psd=(PsdBlock("b", 1, (), ((HUGE, 0, 1.0), (HUGE, 0, 1.0))),)
    ),
    "duplicate psd position": _with(
        psd=(PsdBlock("b", 1, ((0, HUGE, HUGE, 1.0), (0, HUGE, HUGE, 1.0))),)
    ),
    "variable name": _with(variables=(VarInfo(HUGE),)),  # type: ignore[arg-type]
    "group name": _with(groups=(Group(HUGE, None, (), ()),)),  # type: ignore[arg-type]
}


@pytest.mark.parametrize(
    "data",
    [
        {"name": HUGE},
        {"sense": HUGE},
        {"ir_version": HUGE},
        {"variables": [{"name": HUGE}]},
        {"rows": [{"name": "r", "cone": HUGE, "coeffs": []}]},
        {HUGE: 1},
    ],
    ids=["name", "sense", "version", "variable name", "cone", "key"],
)
def test_from_dict_names_an_int_too_long_for_str(data: dict[Any, Any]) -> None:
    # from_dict raises IRValidationError for bad input; the message formatting
    # raised a raw ValueError for such an int (#187 item 2, review)
    base = {"name": "m", "sense": "MIN", "variables": [{"name": "a"}]}
    with pytest.raises(IRValidationError, match="an int of about 5001 digits"):
        ProblemIR.from_dict({**base, **data})


@pytest.mark.parametrize("ir", TOO_LONG.values(), ids=TOO_LONG.keys())
def test_an_int_too_long_for_str_is_a_validation_problem(ir: ProblemIR) -> None:
    # validate promises IRValidationError listing every problem; formatting the
    # int raised a raw ValueError instead
    problems = problems_of(ir)
    assert any("an int of about 5001 digits" in p for p in problems), problems


# --- audit round after v0.3.0 (#314 review, #315-#317, #319) -----------------------


def test_non_var_info_entry_with_a_str_name_gets_no_i6_problem() -> None:
    # #314 review: the I6 entry-name check skips an entry that is not a VarInfo,
    # also when it has a str .name; the entry is already a Types problem
    ir = ProblemIR(
        "m",
        "MIN",
        (VarInfo("x"), LinearRow("q", "L+", ())),  # type: ignore[arg-type]
        vector_vars=(VectorVarInfo("y", 1, (0,)),),
    )
    assert problems_of(ir) == ["Types: variables[1] is not a VarInfo."]


def test_non_str_container_name_is_no_i5_variable_clash() -> None:
    # #314 review: I5 compares only str names, so a vector named 5 next to a
    # variable named 5 gets only its two Types problems
    ir = ProblemIR(
        "m",
        "MIN",
        (VarInfo(5), VarInfo("y[0]")),  # type: ignore[arg-type]
        vector_vars=(VectorVarInfo(5, 1, (0,)),),  # type: ignore[arg-type]
    )
    assert problems_of(ir) == [
        "Types: variable 5 (index 0): name must be a str.",
        "Types: vector variable 5: name must be a str.",
    ]


def test_i7_shared_row_of_a_group_named_none() -> None:
    # #315: an owner named None looked like "no owner yet"
    ir = ProblemIR(
        "m",
        "MIN",
        (VarInfo("x"),),
        rows=(LinearRow("r", "L+", ((0, 1.0),)),),
        groups=(Group(None, None, (0,), ()), Group("h", None, (0,), ())),  # type: ignore[arg-type]
    )
    assert problems_of(ir) == [
        "Types: group None: name must be a str.",
        "I7: row 0 belongs to group None and group 'h'.",
    ]


def test_array_objective_constant_without_objective() -> None:
    # #316: I8 asked for the truth value of `array != 0.0` and raised ValueError
    ir = _with(has_objective=False, objective_const=np.array([1.0, 2.0]))
    assert problems_of(ir) == [
        "I2: objective constant: array([1., 2.]) is not a number."
    ]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"matrix_vars": (VectorVarInfo("y", 0, (0,)),)},
            "Types: matrix_vars[0] is not a MatrixVarInfo.",
        ),
        (
            {"vector_vars": (MatrixVarInfo("y", 1, 0, (0,)),)},
            "Types: vector_vars[0] is not a VectorVarInfo.",
        ),
        ({"vector_vars": ("vec",)}, "Types: vector_vars[0] is not a VectorVarInfo."),
    ],
)
def test_vector_and_matrix_fields_hold_their_own_class(
    changes: dict[str, Any], expected: str
) -> None:
    # #317: either class passed in either field; to_dict and write_cbf then crashed
    ir = _with(variables=(VarInfo("y[0]"),), **changes)
    assert problems_of(ir) == [expected]


@pytest.mark.parametrize("size", [1414, HUGE], ids=["1414", "huge"])
def test_i9_psd_block_size_has_an_upper_bound(size: int) -> None:
    # #319: a huge size passed validate, then write_cbf raised a raw ValueError
    ir = _with(psd=(PsdBlock("B", size, (), ()),))
    shown = "1414" if size == 1414 else "an int of about 5001 digits"
    assert problems_of(ir) == [
        f"I9: PSD block 'B' (index 0): size {shown} is larger than 1413, the "
        "largest size whose n(n+1)/2 lower-triangle entries fit the CBF reader's "
        "limit of 10**6 (it counts all blocks together)."
    ]


def test_i9_largest_psd_block_is_valid() -> None:
    # n(n+1)/2 <= 10**6, the cap of the CBF reader, so every file it reads is valid
    _with(psd=(PsdBlock("B", 1413, (), ()),)).validate()


def test_i9_limit_matches_the_cbf_writer_limit() -> None:
    # 1413 is derived from the writer cap; if _MAX_SCALARS changes, so must I9
    limit = cbf_writer._MAX_SCALARS
    n = math.isqrt(2 * limit)
    while n * (n + 1) // 2 > limit:
        n -= 1
    assert n == ir_module._MAX_PSD_SIZE
    _with(psd=(PsdBlock("B", n, (), ()),)).validate()
    assert_invalid(_with(psd=(PsdBlock("B", n + 1, (), ()),)), "I9", "is larger than")
