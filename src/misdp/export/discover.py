"""Find the model in the namespace of executed user code."""

from __future__ import annotations

from misdp.core.model import Model
from misdp.errors import ModelingError

__all__ = ["find_model"]

_HINT = "Assign the model to a variable named 'model', e.g. model = ms.Model(...)."


def find_model(namespace: dict[str, object]) -> Model:
    """Return the model defined in ``namespace``.

    The variable ``model`` wins if it holds a ``Model``; otherwise the only
    ``Model`` among the top-level values is used. One model bound to several
    names counts once. Models inside lists, dicts or other objects are not searched.

    Parameters
    ----------
    namespace : dict
        Globals of the executed code.

    Returns
    -------
    Model
        The model.

    Raises
    ------
    ModelingError
        No model or several models and no variable named ``model``.

    Examples
    --------
    >>> import misdp as ms
    >>> m = ms.Model("knapsack")
    >>> find_model({"ms": ms, "m": m, "alias": m}).name
    'knapsack'
    """
    chosen = namespace.get("model")
    if isinstance(chosen, Model):
        return chosen
    found: dict[int, Model] = {}
    names: list[str] = []
    for name, value in namespace.items():
        if isinstance(value, Model) and id(value) not in found:
            found[id(value)] = value
            names.append(name)
    if len(found) == 1:
        return next(iter(found.values()))
    if not found:
        raise ModelingError(
            "The code has no top-level variable that holds a misdp Model.", hint=_HINT
        )
    listed = ", ".join(repr(name) for name in names)
    raise ModelingError(
        f"The code defines {len(found)} models ({listed}) and none is named 'model'.",
        hint=_HINT,
    )
