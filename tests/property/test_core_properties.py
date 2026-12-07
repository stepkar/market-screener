"""Property-based tests for core."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hypothesis import given
from hypothesis import strategies as st

from ms_trend.core.config import deep_merge
from ms_trend.core.domain import Prediction
from ms_trend.core.types import DecisionSignal, DirectionState, Task, TurnSignal, class_names

if TYPE_CHECKING:
    from pydantic import JsonValue


@st.composite
def simplex(draw: st.DrawFn, size: int) -> list[float]:
    raw = [draw(st.floats(min_value=0.0, max_value=1.0)) for _ in range(size)]
    total = sum(raw)
    if total == 0.0:
        return [1.0] + [0.0] * (size - 1)
    return [v / total for v in raw]


@given(st.sampled_from(list(Task)), st.data())
def test_prediction_accepts_any_valid_simplex(task: Task, data: st.DataObject) -> None:
    names = class_names(task.classes)
    probs = data.draw(simplex(len(names)))
    label = data.draw(st.sampled_from(list(task.classes)))
    assert isinstance(label, DirectionState | TurnSignal | DecisionSignal)
    conf = data.draw(st.floats(min_value=0.0, max_value=1.0))
    pred = Prediction(
        task=task, label=label, probabilities=dict(zip(names, probs, strict=True)), confidence=conf
    )
    assert list(pred.probabilities) == list(names)
    assert pred.code == int(label)


json_values: st.SearchStrategy[JsonValue] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=5),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=3), inner),
    max_leaves=10,
)
mappings = st.dictionaries(st.text(max_size=3), json_values, max_size=5)


@given(mappings)
def test_deep_merge_identities(data: dict[str, JsonValue]) -> None:
    assert deep_merge(data, {}) == data
    assert deep_merge({}, data) == data
    assert deep_merge(data, data) == data


@given(mappings, mappings)
def test_deep_merge_override_keys_win(
    base: dict[str, JsonValue], override: dict[str, JsonValue]
) -> None:
    merged = deep_merge(base, override)
    assert set(merged) == set(base) | set(override)
    for key, value in override.items():
        if not isinstance(value, dict) or not isinstance(base.get(key), dict):
            assert merged[key] == value
    for key in set(base) - set(override):
        assert merged[key] == base[key]
