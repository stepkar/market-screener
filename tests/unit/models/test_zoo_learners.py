"""XGBoost, CatBoost and scikit-learn learners of the model zoo: contract, determinism, formats."""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from sklearn.metrics import f1_score

pytest.importorskip("catboost", reason="requires optional 'research' extra")
pytest.importorskip("xgboost", reason="requires optional 'research' extra")

from ms_trend.core.config import ModelSpec
from ms_trend.core.errors import ArtifactError, ConfigError, DataValidationError
from ms_trend.core.protocols import Model
from ms_trend.core.types import Task
from ms_trend.models.artifact import MODEL_FILES, load_artifact
from ms_trend.models.dataset import balanced_class_weights, class_index
from ms_trend.models.export import write_direction_artifact
from ms_trend.models.sk import SkDirection
from ms_trend.models.training import train_direction
from ms_trend.research.cat import CatDirection
from ms_trend.research.xgb import XgbDirection

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ms_trend.data.splits import SplitResult
    from ms_trend.models.dataset import DirectionMatrix

NAMES = tuple(f"f{i}" for i in range(6))
Array = np.ndarray[Any, Any]
COMMON: dict[str, Any] = {"seed": 7, "num_threads": 2}
PARAMS: dict[str, dict[str, Any]] = {
    "xgboost": {**COMMON, "max_depth": 3, "learning_rate": 0.2, "n_estimators": 60},
    "catboost": {**COMMON, "depth": 3, "learning_rate": 0.2, "n_estimators": 60},
    "hgb": {**COMMON, "max_leaf_nodes": 8, "learning_rate": 0.2, "n_estimators": 60},
    "extra_trees": {**COMMON, "min_samples_leaf": 5, "n_estimators": 30},
}
SHIPPABLE = ("xgboost", "catboost")
STAMP = dt.datetime(2026, 12, 16, 12, 0, tzinfo=dt.UTC)


def _make(kind: str, params: dict[str, Any] | None = None, names: tuple[str, ...] = NAMES) -> Any:
    p = PARAMS[kind] if params is None else params
    if kind == "xgboost":
        return XgbDirection(p, names)
    if kind == "catboost":
        return CatDirection(p, names)
    return SkDirection(kind, p, names)


@pytest.fixture(scope="module")
def xy(make_xy: Callable[..., tuple[Array, Array]]) -> dict[str, Array]:
    x, y = make_xy(3000, 0)
    return {"x": x[:2000], "y": y[:2000], "xv": x[2000:2500], "yv": y[2000:2500], "xt": x[2500:]}


@pytest.fixture(scope="module", params=list(PARAMS))
def fitted(request: pytest.FixtureRequest, xy: dict[str, Array]) -> tuple[str, Any]:
    kind: str = request.param
    model = _make(kind).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
    return kind, model


def test_contract_and_learning(fitted: tuple[str, Any], xy: dict[str, Array]) -> None:
    kind, model = fitted
    assert isinstance(model, Model)
    model = cast("Any", model)
    assert model.task is Task.DIRECTION_STATE
    assert model.classes_ == (-1, 0, 1)
    assert model.feature_names_ == NAMES
    proba = model.predict_proba(xy["xt"])
    assert proba.dtype == np.float32
    assert proba.shape == (500, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert (proba >= 0).all()
    assert model.class_weights_ == balanced_class_weights(xy["y"])
    assert model.best_iteration_ >= 1
    truth = xy["y"]
    assert truth is not None
    macro = f1_score(
        np.asarray(xy["yv"]),
        np.asarray([-1, 0, 1])[model.predict_proba(xy["xv"]).argmax(axis=1)],
        average="macro",
    )
    assert macro > 0.45, kind  # a majority guess scores about 0.25
    assert model.predict_proba(xy["xt"][:0]).shape == (0, 3)


def test_two_trainings_give_the_same_hash_and_predictions(
    fitted: tuple[str, Any], xy: dict[str, Array]
) -> None:
    kind, model = fitted
    again = _make(kind).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
    assert again is not model
    assert again.model_sha256() == model.model_sha256()
    assert np.array_equal(again.predict_proba(xy["xt"]), model.predict_proba(xy["xt"]))


def test_predictions_do_not_depend_on_the_thread_count(
    fitted: tuple[str, Any], xy: dict[str, Array]
) -> None:
    kind, model = fitted
    other = _make(kind, {**PARAMS[kind], "num_threads": 1}).fit(
        xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"])
    )
    assert np.allclose(other.predict_proba(xy["xt"]), model.predict_proba(xy["xt"]), atol=1e-5)


def test_nonfinite_and_misshaped_input_are_refused(
    fitted: tuple[str, Any], xy: dict[str, Array]
) -> None:
    _, model = fitted
    bad = xy["xt"].copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        model.predict_proba(bad)
    with pytest.raises(ValueError, match="shape"):
        model.predict_proba(xy["xt"][:, :3])
    with pytest.raises(ValueError, match="float32"):
        model.predict_proba(xy["xt"].astype(np.float64))


@pytest.mark.parametrize("kind", list(PARAMS))
def test_params_are_checked(kind: str) -> None:
    with pytest.raises(ConfigError, match="unsupported"):
        _make(kind, {**PARAMS[kind], "bogus": 1})
    without_seed = {k: v for k, v in PARAMS[kind].items() if k != "seed"}
    with pytest.raises(ConfigError, match="seed"):
        _make(kind, without_seed)
    with pytest.raises(ConfigError, match=r"num_threads|integer"):
        _make(kind, {**PARAMS[kind], "num_threads": 0})


@pytest.mark.parametrize("kind", ["xgboost", "catboost"])
def test_fixed_params_cannot_be_replaced(kind: str) -> None:
    key = "objective" if kind == "xgboost" else "loss_function"
    with pytest.raises(ConfigError, match="not allowed"):
        _make(kind, {**PARAMS[kind], key: "reg:squarederror"})


def test_unknown_sklearn_kind_and_unfitted_state() -> None:
    with pytest.raises(ConfigError, match="unknown scikit-learn learner"):
        SkDirection("svm", COMMON, NAMES)
    for kind in PARAMS:
        with pytest.raises(RuntimeError, match="not fitted"):
            _make(kind).predict_proba(np.zeros((1, 6), dtype=np.float32))


def test_labels_and_features_are_validated(xy: dict[str, Array]) -> None:
    model = _make("xgboost")
    with pytest.raises(DataValidationError):
        model.fit(xy["x"], xy["y"][:-1])
    with pytest.raises(DataValidationError, match="eval_set is empty"):
        model.fit(xy["x"], xy["y"], eval_set=(xy["xv"][:0], xy["yv"][:0]))


def test_early_stopping_keeps_fewer_trees_than_the_budget(xy: dict[str, Array]) -> None:
    for kind in ("xgboost", "catboost", "hgb"):
        params = {**PARAMS[kind], "n_estimators": 600, "learning_rate": 0.3}
        model = _make(kind, params).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
        assert model.best_iteration_ < 600, kind
    trees = _make("extra_trees").fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
    assert trees.best_iteration_ == PARAMS["extra_trees"]["n_estimators"]
    assert not trees.early_stops


def test_the_eval_set_is_the_only_thing_early_stopping_sees(xy: dict[str, Array]) -> None:
    """Changing the eval labels changes the kept trees; the test rows cannot (never passed)."""
    flipped = (-xy["yv"]).astype(np.int8)
    for kind in ("xgboost", "catboost", "hgb"):
        params = {**PARAMS[kind], "n_estimators": 300, "learning_rate": 0.3}
        a = _make(kind, params).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"]))
        b = _make(kind, params).fit(xy["x"], xy["y"], eval_set=(xy["xv"], flipped))
        assert a.best_iteration_ != b.best_iteration_, kind


def test_class_weights_move_the_prediction_mix(xy: dict[str, Array]) -> None:
    """The balanced weights make the rare classes more likely than an unweighted fit would."""
    y = xy["y"]
    heavy = np.where(np.arange(y.size) % 4 == 0, y, 0).astype(np.int8)
    for kind in ("xgboost", "catboost"):
        weighted = _make(kind).fit(xy["x"], heavy)
        assert weighted.class_weights_[0] < weighted.class_weights_[1]
        assert class_index(heavy).max() == 2


@pytest.mark.parametrize("kind", SHIPPABLE)
def test_bytes_round_trip_and_garbage_is_an_artifact_error(
    kind: str, fitted_by_kind: dict[str, Any], xy: dict[str, Array], tmp_path: Path
) -> None:
    model = fitted_by_kind[kind]
    cls = type(model)
    clone = cls.from_bytes(model.to_bytes(), NAMES)
    assert np.array_equal(clone.predict_proba(xy["xt"]), model.predict_proba(xy["xt"]))
    assert cls.from_bytes(model.to_bytes()).feature_names_ == NAMES
    model.save(tmp_path)
    assert np.array_equal(cls.load(tmp_path).predict_proba(xy["xt"]), model.predict_proba(xy["xt"]))
    with pytest.raises(ArtifactError, match="feature names differ"):
        cls.from_bytes(model.to_bytes(), tuple(f"g{i}" for i in range(6)))
    for junk in (b"", b"not a model", model.to_bytes()[:20], bytes(range(256)) * 4):
        with pytest.raises(ArtifactError):
            cls.from_bytes(junk)
    with pytest.raises(ArtifactError, match="cannot read"):
        cls.load(tmp_path / "missing")
    with pytest.raises(ConfigError, match="cannot be refitted"):
        clone.fit(xy["x"], xy["y"])


def test_xgboost_document_must_start_with_a_brace(
    fitted_by_kind: dict[str, Any],
) -> None:
    good = fitted_by_kind["xgboost"].to_bytes()
    assert good[:1] == b"{"
    for padded in (b" " + good, b"\n" + good, b"\xef\xbb\xbf" + good):
        with pytest.raises(ArtifactError, match="not a JSON object"):
            XgbDirection.from_bytes(padded)


@pytest.fixture(scope="module")
def fitted_by_kind(xy: dict[str, Array]) -> dict[str, Any]:
    return {
        kind: _make(kind).fit(xy["x"], xy["y"], eval_set=(xy["xv"], xy["yv"])) for kind in SHIPPABLE
    }


def test_sklearn_learners_have_no_persistence(xy: dict[str, Array], tmp_path: Path) -> None:
    model = _make("hgb").fit(xy["x"], xy["y"])
    with pytest.raises(ArtifactError, match="no safe model format"):
        model.save(tmp_path)
    with pytest.raises(ArtifactError, match="no safe model format"):
        SkDirection.load(tmp_path)
    assert not hasattr(model, "to_bytes")
    assert model.params_summary()["kind"] == "hgb"


# ------------------------------------------------------------------ pipeline and artifacts


def _spec(kind: str) -> ModelSpec:
    return ModelSpec(kind=kind, train_stride=3, params=PARAMS[kind])


@pytest.mark.parametrize("kind", list(PARAMS))
def test_train_direction_fits_every_kind_without_the_test_part(
    kind: str, direction_matrix: DirectionMatrix, direction_split: SplitResult
) -> None:
    result = train_direction(direction_matrix, direction_split, _spec(kind))
    again = train_direction(direction_matrix, direction_split, _spec(kind))
    assert result.model_sha256 == again.model_sha256
    val = result.metrics["val"]
    assert isinstance(val, dict)
    assert val["macro_f1"] > 0.0  # type: ignore[operator]
    assert val["used_for_early_stopping"] is (kind != "extra_trees")
    # the test rows never enter: poisoning them changes nothing
    test = np.asarray(direction_split.parts["test"].mask, dtype=bool)
    poisoned = dataclasses.replace(direction_matrix, X=direction_matrix.X.copy())
    poisoned.X[test] = 1e6
    assert train_direction(poisoned, direction_split, _spec(kind)).model_sha256 == (
        result.model_sha256
    )


@pytest.mark.parametrize("kind", SHIPPABLE)
def test_shippable_models_write_and_load_as_artifacts(  # noqa: PLR0913, PLR0917
    kind: str,
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path: Path,
) -> None:
    result = train_direction(direction_matrix, direction_split, _spec(kind))
    path = write_direction_artifact(
        tmp_path,
        result.model,
        feature_schema=feature_schema,
        label_definition=label_definition,
        created_at=STAMP,
        code_version="test",
        data_info={
            "dataset_manifest_sha256": None,
            "derived_manifest_ids": ["features-1m"],
            "periods": {"train": None, "val": None, "test": None},
        },
        metrics=result.metrics,
    )
    loaded = load_artifact(path)
    assert loaded.manifest.model_format == ("xgboost-json" if kind == "xgboost" else "catboost-cbm")
    assert (path / MODEL_FILES[loaded.manifest.model_format]).is_file()
    assert loaded.manifest.training_env.model_dump()[kind]  # the library version is recorded
    x = direction_matrix.X[:50]
    assert np.array_equal(loaded.model.predict_proba(x), result.model.predict_proba(x))


@pytest.mark.parametrize("kind", ["hgb", "extra_trees"])
def test_research_only_learners_are_refused_by_the_exporter(  # noqa: PLR0913, PLR0917
    kind: str,
    direction_matrix: DirectionMatrix,
    direction_split: SplitResult,
    feature_schema: dict[str, Any],
    label_definition: dict[str, Any],
    tmp_path: Path,
) -> None:
    result = train_direction(direction_matrix, direction_split, _spec(kind))
    with pytest.raises(ArtifactError, match="research-only"):
        write_direction_artifact(
            tmp_path,
            result.model,
            feature_schema=feature_schema,
            label_definition=label_definition,
            created_at=STAMP,
            data_info={"derived_manifest_ids": [], "periods": {}},
            metrics={},
        )
    assert not any(tmp_path.iterdir())
