"""LgbmDirection: parameters, early stopping, class weights, prediction, text format (S3.3a)."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError
from ms_trend.core.protocols import Model
from ms_trend.core.types import Task
from ms_trend.models import gbm
from ms_trend.models.dataset import balanced_class_weights, class_index
from ms_trend.models.gbm import LgbmDirection

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

PARAMS: dict[str, Any] = {
    "num_leaves": 15,
    "learning_rate": 0.1,
    "n_estimators": 200,
    "early_stopping_rounds": 20,
    "seed": 7,
    "num_threads": 2,
}
NAMES = tuple(f"f{i}" for i in range(6))
Array = np.ndarray[Any, Any]


@pytest.fixture(scope="module")
def xy(make_xy: Callable[..., tuple[Array, Array]]) -> dict[str, Array]:
    x, y = make_xy(3000, 0)
    return {"x": x[:2000], "y": y[:2000], "xv": x[2000:2500], "yv": y[2000:2500], "xt": x[2500:]}


@pytest.fixture(scope="module")
def fitted(xy: dict[str, Array]) -> LgbmDirection:
    return LgbmDirection(PARAMS, NAMES).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))


def _params(**changes: Any) -> dict[str, Any]:
    """``PARAMS`` with changes; a value of ``None`` removes the key."""
    merged = {**PARAMS, **changes}
    return {k: v for k, v in merged.items() if v is not None}


def _fit(x: Array, y: Array, **kwargs: Any) -> LgbmDirection:
    return LgbmDirection(PARAMS, NAMES).fit(x, y, **kwargs)


# ------------------------------------------------------------------ parameters


def test_protocol_and_unfitted_state() -> None:
    model = LgbmDirection(PARAMS, NAMES)
    assert isinstance(model, Model)
    assert model.task is Task.DIRECTION_STATE
    assert model.classes_ == (-1, 0, 1)
    assert model.feature_names_ == NAMES
    assert (model.best_iteration_, model.class_weights_) == (0, {})
    batch = np.zeros((2, 6), dtype=np.float32)
    for call in (lambda: model.predict_proba(batch), model.to_bytes, model.model_sha256):
        with pytest.raises(RuntimeError, match="not fitted"):
            call()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"seed": None}, "'seed' is required"),
        ({"num_threads": None}, "'num_threads' is required"),
        ({"seed": -1}, "'seed' must be an integer >= 0"),
        ({"seed": True}, "'seed' must be an integer >= 0"),
        ({"seed": "7"}, "'seed' must be an integer >= 0"),
        ({"num_threads": 0}, "'num_threads' must be an integer >= 1"),
        ({"deterministic": False}, "deterministic=False is not allowed"),
        ({"force_col_wise": False}, "force_col_wise=False is not allowed"),
        ({"objective": "binary"}, "objective='binary' is not allowed"),
        ({"num_class": 4}, "num_class=4 is not allowed"),
        ({"metric": "multi_error"}, "metric='multi_error' is not allowed"),
        ({"n_estimators": 0}, "'n_estimators' must be an integer >= 1"),
        ({"early_stopping_rounds": 0}, "'early_stopping_rounds' must be an integer >= 1"),
        ({"num_leafs": 3}, r"unsupported LightGBM params \['num_leafs'\]"),
        ({"verbosity": 1}, "unsupported LightGBM params"),
        ({"boosting": "dart"}, "unsupported LightGBM params"),
    ],
)
def test_bad_parameters_are_a_config_error(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        LgbmDirection(_params(**changes), NAMES)


def test_effective_parameters_are_explicit() -> None:
    summary = LgbmDirection({"seed": 11, "num_threads": 3}, NAMES).params_summary()
    effective = summary["lightgbm"]
    assert isinstance(effective, dict)
    assert effective["objective"] == "multiclass"
    assert (effective["num_class"], effective["metric"]) == (3, "multi_logloss")
    assert (effective["deterministic"], effective["force_col_wise"]) == (True, True)
    assert effective["verbosity"] == -1
    seeds = ("bagging_seed", "data_random_seed", "drop_seed", "extra_seed", "feature_fraction_seed")
    assert [effective[name] for name in seeds] == [11] * 5
    assert (summary["n_estimators"], summary["early_stopping_rounds"]) == (100, 50)
    assert "n_estimators" not in effective
    assert "early_stopping_rounds" not in effective
    explicit = LgbmDirection({"seed": 11, "num_threads": 3, "bagging_seed": 5}, NAMES)
    lightgbm_params = explicit.params_summary()["lightgbm"]
    assert isinstance(lightgbm_params, dict)
    assert lightgbm_params["bagging_seed"] == 5
    assert lightgbm_params["data_random_seed"] == 11
    json.dumps(summary)


# ------------------------------------------------------------------ training


def test_early_stopping_keeps_the_best_trees_of_the_eval_set(
    fitted: LgbmDirection, xy: dict[str, Array]
) -> None:
    assert 1 <= fitted.best_iteration_ < PARAMS["n_estimators"]
    assert fitted.to_bytes().decode().count("\nTree=") == 3 * fitted.best_iteration_
    proba = fitted.predict_proba(xy["xv"])
    assert proba[xy["yv"] == 1, 2].mean() > proba[xy["yv"] == -1, 2].mean() + 0.1  # it learned
    assert fitted.class_weights_ == balanced_class_weights(xy["y"])


def test_without_an_eval_set_all_trees_are_kept_and_the_eval_set_decides_when_to_stop(
    fitted: LgbmDirection, xy: dict[str, Array]
) -> None:
    assert _fit(xy["x"], xy["y"]).best_iteration_ == PARAMS["n_estimators"]
    unrelated = np.random.default_rng(1).permutation(xy["yv"])  # val labels that do not fit X
    other = _fit(xy["x"], xy["y"], eval_set=(xy["xv"], unrelated))
    assert other.best_iteration_ < fitted.best_iteration_


def test_class_weights_weigh_the_train_rows_and_the_eval_rows(
    monkeypatch: pytest.MonkeyPatch, xy: dict[str, Array]
) -> None:
    seen: list[Mapping[str, Any]] = []
    real = lgb.Dataset

    def spy(*args: Any, **kwargs: Any) -> lgb.Dataset:
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(lgb, "Dataset", spy)
    extra = np.linspace(0.5, 1.5, len(xy["y"]))
    model = _fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]), sample_weight=extra)
    table = np.array([model.class_weights_[c] for c in (-1, 0, 1)])
    assert model.class_weights_ == balanced_class_weights(xy["y"])  # the labels given to fit
    train, valid = seen
    assert np.array_equal(train["weight"], table[class_index(xy["y"])] * extra)
    assert np.array_equal(valid["weight"], table[class_index(xy["yv"])])  # the same class weights
    assert train["feature_name"] == list(NAMES)


def test_a_fit_without_an_eval_set_is_logged(
    caplog: pytest.LogCaptureFixture, xy: dict[str, Array]
) -> None:
    with caplog.at_level("WARNING", logger="ms_trend.models.gbm"):
        _fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
        assert not caplog.records  # an eval_set is the normal case: nothing to report
        _fit(xy["x"], xy["y"])
    assert [r.getMessage() for r in caplog.records] == [
        "lightgbm fit without an eval_set: no early stopping, all 200 trees are kept"
    ]


def test_sample_weight_multiplies_the_class_weights(xy: dict[str, Array]) -> None:
    base = _fit(xy["x"], xy["y"])
    ones = _fit(xy["x"], xy["y"], sample_weight=np.ones(len(xy["y"])))
    doubled = _fit(xy["x"], xy["y"], sample_weight=np.full(len(xy["y"]), 2.0))
    assert ones.to_bytes() == base.to_bytes()
    assert doubled.to_bytes() != base.to_bytes()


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
    with pytest.raises(DataValidationError, match="labels must be"):
        _fit(x, y + 5)
    with pytest.raises(DataValidationError, match="sample_weight"):
        _fit(x, y, sample_weight=-np.ones(len(y)))
    with pytest.raises(DataValidationError, match="eval_set is empty"):
        _fit(x, y, eval_set=(xy["xv"][:0], xy["yv"][:0]))
    with pytest.raises(DataValidationError, match="NaN or infinity"):
        _fit(x, y, eval_set=(nan[:500], xy["yv"]))


def test_a_restored_model_cannot_be_refitted(fitted: LgbmDirection, xy: dict[str, Array]) -> None:
    with pytest.raises(ConfigError, match="cannot be refitted"):
        LgbmDirection.from_bytes(fitted.to_bytes()).fit(xy["x"], xy["y"])


# ------------------------------------------------------------------ prediction


def test_predict_proba_contract(fitted: LgbmDirection, xy: dict[str, Array]) -> None:
    proba = fitted.predict_proba(xy["xt"])
    assert proba.dtype == np.float32
    assert proba.shape == (len(xy["xt"]), 3)
    assert proba.flags.c_contiguous
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert fitted.predict_proba(xy["xt"][:0]).shape == (0, 3)
    with_nan = xy["xt"][:2].copy()
    with_nan[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        fitted.predict_proba(with_nan)
    with pytest.raises(ValueError, match="NaN or infinity"):
        fitted.predict_proba(np.full((2, 6), np.inf, dtype=np.float32))
    with pytest.raises(ValueError, match="float32"):
        fitted.predict_proba(xy["xt"][:2].astype(np.float64))
    with pytest.raises(ValueError, match="shape"):
        fitted.predict_proba(xy["xt"][:2, :5])


def test_prediction_does_not_depend_on_batch_size_or_threads(
    fitted: LgbmDirection, xy: dict[str, Array]
) -> None:
    batch = fitted.predict_proba(xy["xt"])
    rows = np.vstack([fitted.predict_proba(xy["xt"][i : i + 1]) for i in range(len(batch))])
    assert np.array_equal(batch, rows)
    for threads in (1, 3):
        other = LgbmDirection.from_bytes(fitted.to_bytes(), NAMES, num_threads=threads)
        assert np.array_equal(other.predict_proba(xy["xt"]), batch)


# ------------------------------------------------------------------ persistence


def test_text_roundtrip_and_files(
    fitted: LgbmDirection, xy: dict[str, Array], tmp_path: Path
) -> None:
    data = fitted.to_bytes()
    assert data.startswith(b"tree\nversion=v4\n")
    assert fitted.model_sha256() == hashlib.sha256(data).hexdigest()
    restored = LgbmDirection.from_bytes(data, NAMES)
    assert restored.to_bytes() == data
    assert restored.model_sha256() == fitted.model_sha256()
    assert restored.best_iteration_ == fitted.best_iteration_
    assert np.array_equal(restored.predict_proba(xy["xt"]), fitted.predict_proba(xy["xt"]))
    fitted.save(tmp_path / "model")
    assert (tmp_path / "model" / "model.lgb.txt").read_bytes() == data
    assert LgbmDirection.load(tmp_path / "model").to_bytes() == data
    with pytest.raises(ArtifactError, match=r"cannot read model\.lgb\.txt"):
        LgbmDirection.load(tmp_path / "nowhere")
    with pytest.raises(ArtifactError, match="feature names differ"):
        LgbmDirection.from_bytes(data, [*NAMES[:-1], "other"])


def test_params_summary_is_json_compatible(fitted: LgbmDirection) -> None:
    summary = fitted.params_summary()
    assert json.loads(json.dumps(summary)) == summary
    assert summary["best_iteration"] == fitted.best_iteration_
    assert summary["n_features"] == 6
    assert summary["class_weights"] == {str(c): w for c, w in fitted.class_weights_.items()}
    assert summary["trees_sha256"] == fitted.trees_sha256()
    restored = LgbmDirection.from_bytes(fitted.to_bytes()).params_summary()
    assert restored == {
        "kind": "lightgbm",
        "n_features": 6,
        "best_iteration": fitted.best_iteration_,
        "trees_sha256": fitted.trees_sha256(),
    }
    assert "trees_sha256" not in LgbmDirection(PARAMS, NAMES).params_summary()  # nothing fitted


# ------------------------------------------------------------------ the hashes


def test_trees_sha256_ignores_the_thread_count_that_model_sha256_records(
    xy: dict[str, Array],
) -> None:
    one = LgbmDirection({**PARAMS, "num_threads": 1}, NAMES).fit(xy["x"], xy["y"])
    three = LgbmDirection({**PARAMS, "num_threads": 3}, NAMES).fit(xy["x"], xy["y"])
    assert one.trees_sha256() == three.trees_sha256()  # the same trees ...
    assert one.model_sha256() != three.model_sha256()  # ... in files that name another thread count
    text = one.to_bytes()
    assert (
        hashlib.sha256(text[: text.index(b"end of trees\n") + 13]).hexdigest() == one.trees_sha256()
    )
    assert len(one.trees_sha256()) == 64


def test_the_seed_changes_the_trees_only_where_there_is_something_random(
    xy: dict[str, Array],
) -> None:
    def fit(seed: int, **random_parts: Any) -> LgbmDirection:
        params = {**PARAMS, "seed": seed, **random_parts}
        return LgbmDirection(params, NAMES).fit(xy["x"], xy["y"])

    # without bagging or column sampling the seed is not used by the trees: only the parameters
    # block of the file records it
    plain = fit(7), fit(8)
    assert plain[0].trees_sha256() == plain[1].trees_sha256()
    assert plain[0].model_sha256() != plain[1].model_sha256()
    random_parts = {"bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.7}
    first, again, other = fit(7, **random_parts), fit(7, **random_parts), fit(8, **random_parts)
    assert first.to_bytes() == again.to_bytes()  # the same seed: the same file
    assert first.trees_sha256() != other.trees_sha256()  # another seed: other trees
    assert first.trees_sha256() != plain[0].trees_sha256()  # and the sampling does change trees


# ------------------------------------------------------------------ what LightGBM may still refuse


@pytest.mark.parametrize("error", [lgb.basic.LightGBMError, ValueError, RecursionError])
def test_a_booster_lightgbm_cannot_build_is_an_artifact_error(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch, fitted: LgbmDirection
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise error("refused")

    monkeypatch.setattr(lgb, "Booster", refuse)
    with pytest.raises(ArtifactError, match=r"model\.lgb\.txt: LightGBM cannot parse the model"):
        LgbmDirection.from_bytes(fitted.to_bytes())


def test_a_booster_that_disagrees_with_the_header_is_refused(
    monkeypatch: pytest.MonkeyPatch, fitted: LgbmDirection
) -> None:
    monkeypatch.setattr(lgb.Booster, "num_feature", lambda _self: 99)
    with pytest.raises(ArtifactError, match="the trees do not match the header"):
        LgbmDirection.from_bytes(fitted.to_bytes())


def test_the_names_inside_a_trained_model_must_be_the_ones_given(
    monkeypatch: pytest.MonkeyPatch, xy: dict[str, Array]
) -> None:
    monkeypatch.setattr(gbm, "check_lgbm_text", lambda _data: ("a", "b"))
    with pytest.raises(ArtifactError, match="feature names differ from the expected ones"):
        _fit(xy["x"], xy["y"])


def test_from_bytes_refuses_text_that_is_not_in_the_canonical_form(fitted: LgbmDirection) -> None:
    data = fitted.to_bytes()
    with pytest.raises(ArtifactError, match="the header must be exactly the lines"):
        LgbmDirection.from_bytes(data.replace(b"\ntree_sizes=", b"\n=objective\ntree_sizes=", 1))
    with pytest.raises(ArtifactError, match="other than printable ASCII and LF"):
        LgbmDirection.from_bytes(data.replace(b"\n", b"\r\n", 1))
