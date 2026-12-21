"""LogRegDirection: скейлер, обучение, numpy-инференс и строгий JSON-формат."""

from __future__ import annotations

import json
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError
from ms_trend.core.protocols import Model
from ms_trend.core.types import Task
from ms_trend.models import linear
from ms_trend.models.dataset import balanced_class_weights
from ms_trend.models.linear import LogRegDirection

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

PARAMS: dict[str, Any] = {"C": 1.0, "max_iter": 300, "seed": 7, "tol": 1e-6}
NAMES = tuple(f"f{i}" for i in range(6))
Array = np.ndarray[Any, Any]


@pytest.fixture(scope="module")
def xy(make_xy: Callable[..., tuple[Array, Array]]) -> dict[str, Array]:
    x, y = make_xy(3000, 0)
    x[:, 5] = 3.0  # константная колонка: std == 0
    return {"x": x[:2000], "y": y[:2000], "xv": x[2000:2500], "yv": y[2000:2500], "xt": x[2500:]}


@pytest.fixture(scope="module")
def fitted(xy: dict[str, Array]) -> LogRegDirection:
    return LogRegDirection(PARAMS, NAMES).fit(xy["x"], xy["y"])


def _fit(x: Array, y: Array, **kwargs: Any) -> LogRegDirection:
    return LogRegDirection(PARAMS, NAMES).fit(x, y, **kwargs)


# ------------------------------------------------------------------ параметры


def test_protocol_and_unfitted_state() -> None:
    model = LogRegDirection(PARAMS, NAMES)
    assert isinstance(model, Model)
    assert model.task is Task.DIRECTION_STATE
    assert model.classes_ == (-1, 0, 1)
    assert model.feature_names_ == NAMES
    for call in (
        lambda: model.predict_proba(np.zeros((2, 6), dtype=np.float32)),
        model.to_bytes,
        model.model_sha256,
        lambda: model.scaler_,
    ):
        with pytest.raises(RuntimeError, match="not fitted"):
            call()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"seed": None}, "'seed' must be an integer >= 0"),
        ({"seed": -1}, "'seed' must be an integer >= 0"),
        ({"seed": True}, "'seed' must be an integer >= 0"),
        ({"C": 0.0}, "'C' must be a positive number"),
        ({"C": -1}, "'C' must be a positive number"),
        ({"C": True}, "'C' must be a positive number"),
        ({"C": "1"}, "'C' must be a positive number"),
        ({"C": float("nan")}, "'C' must be a positive number"),
        ({"tol": 0.0}, "'tol' must be a positive number"),
        ({"max_iter": 0}, "'max_iter' must be an integer >= 1"),
        ({"max_iter": 1.5}, "'max_iter' must be an integer >= 1"),
        ({"max_iter": True}, "'max_iter' must be an integer >= 1"),
        ({"penalty": "l1"}, r"unsupported logistic regression params \['penalty'\]"),
    ],
)
def test_bad_parameters_are_a_config_error(changes: dict[str, Any], match: str) -> None:
    merged = {k: v for k, v in {**PARAMS, **changes}.items() if v is not None}
    with pytest.raises(ConfigError, match=match):
        LogRegDirection(merged, NAMES)


def test_defaults() -> None:
    summary = LogRegDirection({"seed": 1}, NAMES).params_summary()
    assert summary == {
        "kind": "logreg",
        "n_features": 6,
        "C": 1.0,
        "max_iter": 200,
        "seed": 1,
        "tol": 1e-4,
    }


# ------------------------------------------------------------------ обучение


def test_the_scaler_is_the_mean_and_population_std_of_the_given_rows(
    fitted: LogRegDirection, xy: dict[str, Array]
) -> None:
    mean, scale = fitted.scaler_
    reference = xy["x"].astype(np.float64)
    assert np.allclose(mean, reference.mean(axis=0), rtol=1e-12, atol=0.0)
    assert np.allclose(scale[:5], reference.std(axis=0)[:5], rtol=1e-12, atol=0.0)
    assert (mean[5], scale[5]) == (3.0, 1.0)  # при std == 0 масштаб равен 1
    part = _fit(xy["x"][:1500], xy["y"][:1500]).scaler_
    assert not np.array_equal(part[0], mean)  # всё определяют только переданные строки
    mean[0] = 99.0  # scaler_ возвращает копии
    assert fitted.scaler_[0][0] != 99.0


def test_eval_set_is_ignored(fitted: LogRegDirection, xy: dict[str, Array]) -> None:
    with_eval = _fit(xy["x"], xy["y"], eval_set=(xy["xv"] * 10, xy["yv"][::-1].copy()))
    assert with_eval.to_bytes() == fitted.to_bytes()


def test_fit_learns_with_balanced_weights(fitted: LogRegDirection, xy: dict[str, Array]) -> None:
    proba = fitted.predict_proba(xy["xv"])
    assert proba[xy["yv"] == 1, 2].mean() > proba[xy["yv"] == -1, 2].mean() + 0.1
    assert fitted.class_weights_ == balanced_class_weights(xy["y"])
    assert fitted.converged_ is True
    assert fitted.n_iter_ is not None
    assert fitted.n_iter_ < PARAMS["max_iter"]


def test_a_run_that_does_not_converge_is_recorded_not_raised(xy: dict[str, Array]) -> None:
    short = LogRegDirection({**PARAMS, "max_iter": 1, "tol": 1e-12}, NAMES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # просочившийся ConvergenceWarning уронит тест
        short.fit(xy["x"], xy["y"])
    assert short.converged_ is False
    assert short.n_iter_ == 1
    assert short.params_summary()["converged"] is False


def test_fit_refuses_bad_data(xy: dict[str, Array]) -> None:
    x, y = xy["x"], xy["y"]
    nan = x.copy()
    nan[3, 2] = np.nan
    with pytest.raises(DataValidationError, match=r"classes without any example: \[1\]"):
        _fit(x, np.where(y == 1, 0, y).astype(np.int8))
    with pytest.raises(DataValidationError, match="NaN or infinity"):
        _fit(nan, y)
    with pytest.raises(DataValidationError, match="float32"):
        _fit(x.astype(np.float64), y)
    with pytest.raises(DataValidationError, match="shape"):
        _fit(x[:, :5], y)
    with pytest.raises(DataValidationError, match="integer labels"):
        _fit(x, y[:-1])
    with pytest.raises(DataValidationError, match="sample_weight"):
        _fit(x, y, sample_weight=np.full(len(y), np.nan))


def test_non_finite_coefficients_are_refused(
    monkeypatch: pytest.MonkeyPatch, xy: dict[str, Array]
) -> None:
    class Broken:
        classes_ = np.array([-1, 0, 1])
        coef_ = np.full((3, 6), np.nan)
        intercept_ = np.zeros(3)
        n_iter_ = np.array([1])

        def __init__(self, **_: Any) -> None:
            pass

        def fit(self, *_: Any, **__: Any) -> None:
            return None

    monkeypatch.setattr(linear, "LogisticRegression", Broken)
    with pytest.raises(DataValidationError, match="finite coefficients"):
        _fit(xy["x"], xy["y"])


# ------------------------------------------------------------------ инференс


def test_predict_proba_contract(fitted: LogRegDirection, xy: dict[str, Array]) -> None:
    proba = fitted.predict_proba(xy["xt"])
    assert proba.dtype == np.float32
    assert proba.shape == (len(xy["xt"]), 3)
    assert proba.flags.c_contiguous
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert fitted.predict_proba(xy["xt"][:0]).shape == (0, 3)
    with_inf = xy["xt"][:2].copy()
    with_inf[0, 1] = np.inf
    with pytest.raises(ValueError, match="NaN or infinity"):
        fitted.predict_proba(with_inf)
    with pytest.raises(ValueError, match="float32"):
        fitted.predict_proba(xy["xt"][:2].astype(np.float64))
    with pytest.raises(ValueError, match="shape"):
        fitted.predict_proba(xy["xt"][:2, :5])


def test_prediction_equals_a_float64_reference(
    fitted: LogRegDirection, xy: dict[str, Array]
) -> None:
    document = json.loads(fitted.to_bytes())
    mean, scale = np.array(document["mean"]), np.array(document["scale"])
    z = (xy["xt"].astype(np.float64) - mean) / scale
    logits = z @ np.array(document["coef"]).T + np.array(document["intercept"])
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    reference = exp / exp.sum(axis=1, keepdims=True)
    assert np.allclose(fitted.predict_proba(xy["xt"]), reference, rtol=0.0, atol=1e-6)


def test_prediction_does_not_depend_on_batch_size_or_chunking(
    monkeypatch: pytest.MonkeyPatch, fitted: LogRegDirection, xy: dict[str, Array]
) -> None:
    batch = fitted.predict_proba(xy["xt"])
    rows = np.vstack([fitted.predict_proba(xy["xt"][i : i + 1]) for i in range(len(batch))])
    assert np.array_equal(batch, rows)
    monkeypatch.setattr(linear, "_CHUNK", 7)
    assert np.array_equal(fitted.predict_proba(xy["xt"]), batch)


# ------------------------------------------------------------------ сериализация


def test_json_is_canonical_and_the_roundtrip_is_exact(
    fitted: LogRegDirection, xy: dict[str, Array], tmp_path: Path
) -> None:
    data = fitted.to_bytes()
    document = json.loads(data)
    assert data == (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()
    assert (document["format"], document["version"], document["classes"]) == (
        "logreg-json",
        1,
        [-1, 0, 1],
    )
    assert document["feature_names"] == list(NAMES)
    assert document["params"] == PARAMS
    restored = LogRegDirection.from_bytes(data, NAMES)
    assert restored.to_bytes() == data
    assert restored.model_sha256() == fitted.model_sha256()
    for before, after in zip(fitted.scaler_, restored.scaler_, strict=True):
        assert np.array_equal(before, after)
    assert np.array_equal(restored.predict_proba(xy["xt"]), fitted.predict_proba(xy["xt"]))
    fitted.save(tmp_path / "model")
    assert (tmp_path / "model" / "model.logreg.json").read_bytes() == data
    assert LogRegDirection.load(tmp_path / "model").to_bytes() == data
    with pytest.raises(ArtifactError, match=r"cannot read model\.logreg\.json"):
        LogRegDirection.load(tmp_path / "nowhere")
    with pytest.raises(ArtifactError, match="feature names differ"):
        LogRegDirection.from_bytes(data, [*NAMES[:-1], "other"])


def test_params_summary_is_json_compatible(fitted: LogRegDirection) -> None:
    summary = fitted.params_summary()
    assert json.loads(json.dumps(summary)) == summary
    assert summary["class_weights"] == {str(c): w for c, w in fitted.class_weights_.items()}
    assert (summary["converged"], summary["seed"], summary["C"]) == (True, 7, 1.0)
    restored = LogRegDirection.from_bytes(fitted.to_bytes()).params_summary()
    assert "n_iter" not in restored
    assert "class_weights" not in restored


def _mutated(data: bytes, **changes: Any) -> bytes:
    document = json.loads(data)
    for key, value in changes.items():
        if value is KeyError:
            del document[key]
        else:
            document[key] = value
    return json.dumps(document).encode()


def test_from_bytes_is_strict(fitted: LogRegDirection) -> None:
    data = fitted.to_bytes()
    document = json.loads(data)
    short_row = [document["coef"][0][:-1], *document["coef"][1:]]
    cases: list[tuple[bytes, str]] = [
        (b"{not json", "invalid JSON"),
        (b"\xff\xfe", "invalid JSON"),
        (b"[]", "unexpected format"),
        (_mutated(data, mean=KeyError), "unexpected format"),
        (_mutated(data, extra=1), "unexpected format"),
        (_mutated(data, format="dummy-json"), "unexpected format"),
        (_mutated(data, version=2), "unexpected format"),
        (_mutated(data, classes=[0, 1, -1]), "unexpected format"),
        (_mutated(data, params=[]), "wrong type"),
        (_mutated(data, feature_names="abc"), "wrong type"),
        (_mutated(data, coef=document["coef"][:2]), "wrong type"),
        (_mutated(data, params={**PARAMS, "C": -1}), "invalid params"),
        (_mutated(data, params={**PARAMS, "penalty": "l1"}), "invalid params"),
        (_mutated(data, feature_names=["a", "a", "b", "c", "d", "e"]), "invalid params"),
        (_mutated(data, mean=document["mean"][:-1]), "mean must be 6 numbers"),
        (_mutated(data, scale=[True, *document["scale"][1:]]), "scale must be 6 numbers"),
        (_mutated(data, scale=["1"] * 6), "scale must be 6 numbers"),
        (_mutated(data, mean=[10**400, *document["mean"][1:]]), "out of range"),
        (_mutated(data, coef=short_row), "coef must be 6 numbers"),
        (_mutated(data, intercept=document["intercept"][:2]), "intercept must be 3 numbers"),
        (_mutated(data, scale=[0.0, *document["scale"][1:]]), "scale positive"),
        (_mutated(data, scale=[-1.0, *document["scale"][1:]]), "scale positive"),
        (_mutated(data, mean=[float("nan"), *document["mean"][1:]]), "must be finite"),
        (_mutated(data, intercept=[float("inf"), 0.0, 0.0]), "must be finite"),
    ]
    for broken, match in cases:
        with pytest.raises(ArtifactError, match=match):
            LogRegDirection.from_bytes(broken)


@pytest.mark.parametrize("depth", [10_000, 1_000_000])
def test_deeply_nested_json_is_an_artifact_error_not_a_recursion_error(
    fitted: LogRegDirection, depth: int
) -> None:
    nested = b"[" * depth + b"]" * depth
    for broken in (
        nested,
        fitted.to_bytes().replace(b'"mean": [', b'"mean": ' + nested + b", [", 1),
    ):
        with pytest.raises(ArtifactError, match="invalid JSON") as info:
            LogRegDirection.from_bytes(broken)
        assert isinstance(info.value.__cause__, RecursionError)
