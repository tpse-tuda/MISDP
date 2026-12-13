"""Tests for ``misdp.export.discover.find_model`` (WP3 task 4, master 5.6)."""

from __future__ import annotations

import pytest

import misdp as ms
from misdp.errors import ModelingError
from misdp.export.discover import find_model


def test_variable_model_wins_over_other_models() -> None:
    chosen, other = ms.Model("chosen"), ms.Model("other")
    assert find_model({"a": other, "model": chosen, "z": other}) is chosen


def test_only_model_under_another_name() -> None:
    m = ms.Model("m")
    namespace = {"ms": ms, "n": 3, "m": m, "alias": m, "model": "not a model"}
    assert find_model(namespace) is m


def test_no_model_raises_with_hint() -> None:
    with pytest.raises(ModelingError, match="no top-level variable that holds") as info:
        find_model({"ms": ms, "x": 1})
    assert info.value.hint is not None and "'model'" in info.value.hint


def test_several_models_raise_and_name_them() -> None:
    with pytest.raises(ModelingError, match=r"2 models \('a', 'b'\)"):
        find_model({"a": ms.Model("a"), "b": ms.Model("b")})


def test_models_inside_containers_are_not_searched() -> None:
    with pytest.raises(ModelingError, match="no top-level variable that holds"):
        find_model({"models": [ms.Model("a")]})
