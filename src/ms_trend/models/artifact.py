"""Model artifact format: manifest, hashing, SHA256SUMS, atomic write, verify and load.

An artifact is a directory ``<artifacts_dir>/<task>/<tf>/<version>/`` holding a model file,
JSON side files, ``model-manifest.json`` and ``SHA256SUMS``.
Only JSON and native text formats are used.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, assert_never

from pydantic import JsonValue, ValidationError, field_validator

from ms_trend.core.config import FrozenModel
from ms_trend.core.errors import (
    ArtifactError,
    ArtifactExistsError,
    ModelIncompatibleError,
    ModelNotFoundError,
)
from ms_trend.core.types import ReasonCode, Task, Timeframe
from ms_trend.service.contract import DS_ENVELOPE_VERSION, MS_RESULT_VERSION

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ms_trend.core.protocols import Model

MANIFEST_NAME: Final = "model-manifest.json"
SUMS_NAME: Final = "SHA256SUMS"
CALIBRATOR_NAME: Final = "calibrator.json"
POSTPROCESS_NAME: Final = "postprocess.json"
FEATURE_SCHEMA_NAME: Final = "feature-schema.json"
LABEL_DEFINITION_NAME: Final = "label-definition.json"
METRICS_NAME: Final = "metrics.json"

ModelFormat = Literal[
    "lightgbm-text",
    "dummy-json",
    "baseline-json",
    "logreg-json",
    "xgboost-json",
    "catboost-cbm",
]

MODEL_FILES: Final[Mapping[str, str]] = {
    "lightgbm-text": "model.lgb.txt",
    "dummy-json": "model.dummy.json",
    "baseline-json": "model.baseline.json",
    "logreg-json": "model.logreg.json",
    "xgboost-json": "model.xgb.json",
    "catboost-cbm": "model.cat.cbm",
}
_SIDE_FILES: Final = (
    CALIBRATOR_NAME,
    POSTPROCESS_NAME,
    FEATURE_SCHEMA_NAME,
    LABEL_DEFINITION_NAME,
    METRICS_NAME,
)
_TASK_PREFIXES: Final[Mapping[Task, str]] = {
    Task.DIRECTION_STATE: "ds",
    Task.TURN_DETECTION: "tn",
}
VERSION_RE: Final = re.compile(r"^[a-z]{2}-[0-9a-z]+-\d{8}-[0-9a-f]{8}$")
_SHA_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_NAME_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SUMS_LINE_RE: Final = re.compile(r"^([0-9a-f]{64})  (.+)$")
_HASH_PREFIX: Final = 12
_TMP_PREFIX: Final = ".tmp-"


class TrainingEnv(FrozenModel):
    """Environment the model was trained in."""

    python: str
    lightgbm: str | None
    platform: str
    xgboost: str | None = None
    catboost: str | None = None


class Period(FrozenModel):
    """Closed time interval, UTC."""

    start: dt.datetime
    end: dt.datetime

    @field_validator("start", "end")
    @classmethod
    def _utc(cls, value: dt.datetime) -> dt.datetime:
        return _require_utc(value)


class Periods(FrozenModel):
    """Train/validation/test periods."""

    train: Period | None = None
    val: Period | None = None
    test: Period | None = None


class DataInfo(FrozenModel):
    """Data lineage of the model."""

    dataset_manifest_sha256: str | None
    derived_manifest_ids: list[str]
    periods: Periods


class VersionedHash(FrozenModel):
    """Version label plus canonical content hash."""

    version: str
    hash: str

    @field_validator("hash")
    @classmethod
    def _sha(cls, value: str) -> str:
        if not _SHA_RE.fullmatch(value):
            msg = "hash must be 64 lowercase hex characters"
            raise ValueError(msg)
        return value


class Compat(FrozenModel):
    """Contract versions the artifact was built for."""

    result_contract_version: str
    ds_contract_version: str


class ModelManifest(FrozenModel):
    """Content of ``model-manifest.json``."""

    manifest_version: Literal[1]
    model_name: str
    version: str
    task: Task
    timeframe: Timeframe
    created_at: dt.datetime
    code_version: str
    training_env: TrainingEnv
    data: DataInfo
    feature_schema: VersionedHash
    label_definition: VersionedHash
    classes: dict[str, str]
    output_mapping: dict[str, str]
    params: dict[str, JsonValue]
    calibration: dict[str, JsonValue]
    postprocess: dict[str, JsonValue]
    metrics_summary: dict[str, JsonValue]
    files: dict[str, str]
    compat: Compat
    model_format: ModelFormat

    @field_validator("created_at")
    @classmethod
    def _utc(cls, value: dt.datetime) -> dt.datetime:
        return _require_utc(value)

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        return check_version(value)


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    """A verified, compatible artifact with its instantiated model."""

    path: Path
    manifest: ModelManifest
    model: Model


def _require_utc(value: dt.datetime) -> dt.datetime:
    offset = value.utcoffset()
    if value.tzinfo is None or offset is None or offset != dt.timedelta(0):
        msg = "datetime must be timezone-aware UTC"
        raise ValueError(msg)
    return value


def check_version(version: str) -> str:
    """Return ``version`` if it is a well-formed version string, else raise ``ArtifactError``."""
    if not VERSION_RE.fullmatch(version):
        msg = f"invalid version {version!r}: expected <prefix>-<tf>-<yyyymmdd>-<hash8>"
        raise ArtifactError(msg)
    return version


def sha256_hex(data: bytes) -> str:
    """Hex sha256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(obj: object) -> str:
    """sha256 of the canonical JSON encoding (sorted keys, compact, UTF-8)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_hex(text.encode("utf-8"))


def content_short_hash(files: Mapping[str, str]) -> str:
    """First 8 hex of sha256 over ``"<sha>  <name>\\n"`` lines of payload files, sorted by name."""
    payload = "".join(
        f"{digest}  {name}\n"
        for name, digest in sorted(files.items())
        if name not in (MANIFEST_NAME, SUMS_NAME)
    )
    return sha256_hex(payload.encode("utf-8"))[:8]


def build_version(
    task: Task, timeframe: Timeframe, created_at: dt.datetime, files: Mapping[str, str]
) -> str:
    """``<prefix>-<tf>-<yyyymmdd>-<shorthash8>``; ``ValueError`` for tasks without a prefix."""
    prefix = _TASK_PREFIXES.get(task)
    if prefix is None:
        msg = f"task {task.value!r} has no artifact version prefix"
        raise ValueError(msg)
    day = _require_utc(created_at).strftime("%Y%m%d")
    return f"{prefix}-{timeframe.value}-{day}-{content_short_hash(files)}"


def check_file_name(name: str) -> str:
    """Return ``name`` if it is a plain file name, else raise ``ArtifactError``."""
    if not _NAME_RE.fullmatch(name) or ".." in name:
        msg = f"invalid artifact file name {name!r}"
        raise ArtifactError(msg)
    return name


def _short(digest: str) -> str:
    return digest[:_HASH_PREFIX]


def _manifest_bytes(manifest: ModelManifest) -> bytes:
    text = json.dumps(
        manifest.model_dump(mode="json"), sort_keys=True, indent=2, ensure_ascii=False
    )
    return f"{text}\n".encode()


def _sums_bytes(files: Mapping[str, str]) -> bytes:
    return "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items())).encode()


def _parse_json(data: bytes, name: str) -> object:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        msg = f"{name}: invalid JSON: {exc}"
        raise ArtifactError(msg) from exc


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        msg = f"cannot read {path.name}: {exc}"
        raise ArtifactError(msg) from exc


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_file(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _as_task(value: object) -> Task:
    try:
        return Task(str(value))
    except ValueError as exc:
        msg = f"invalid task {value!r}"
        raise ArtifactError(msg) from exc


def _as_timeframe(value: object) -> Timeframe:
    try:
        return Timeframe(str(value))
    except ValueError as exc:
        msg = f"invalid timeframe {value!r}"
        raise ArtifactError(msg) from exc


def _as_mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        msg = f"manifest field {name!r} must be a mapping"
        raise ArtifactError(msg)
    return dict(value)


def _as_utc_datetime(value: object) -> dt.datetime:
    if isinstance(value, str):
        try:
            value = dt.datetime.fromisoformat(value)
        except ValueError as exc:
            msg = f"invalid created_at {value!r}"
            raise ArtifactError(msg) from exc
    if not isinstance(value, dt.datetime):
        msg = "created_at must be a datetime"
        raise ArtifactError(msg)
    try:
        return _require_utc(value)
    except ValueError as exc:
        msg = "created_at must be timezone-aware UTC"
        raise ArtifactError(msg) from exc


def _commit(parent: Path, final: Path, files: Mapping[str, bytes]) -> None:
    """Write ``files`` into a temp dir under ``parent`` and rename it to ``final``."""
    try:
        parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX, dir=parent))
    except OSError as exc:
        msg = f"cannot write artifact under {parent}: {exc}"
        raise ArtifactError(msg) from exc
    try:
        for name, data in files.items():
            _write_file(tmp / name, data)
        tmp.chmod(0o755)
        _fsync_dir(tmp)
        tmp.rename(final)
    except OSError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        msg = f"cannot write artifact {final}: {exc}"
        raise ArtifactError(msg) from exc
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def write_artifact(
    artifacts_dir: Path,
    *,
    manifest_fields: Mapping[str, object],
    payload: Mapping[str, bytes],
) -> Path:
    """Write a new artifact atomically and return its directory.

    ``manifest_fields`` holds every manifest field except ``version``, ``files`` and
    ``manifest_version`` (computed here); ``feature_schema`` and ``label_definition`` need only
    ``version`` (their ``hash`` is computed from the payload files). ``payload`` maps file name to
    bytes and must hold exactly the model file for ``model_format`` plus the five JSON side files.
    The directory is built under ``.tmp-*`` and renamed into place; existing versions are never
    overwritten.
    """
    fields = dict(manifest_fields)
    task = _as_task(fields.get("task"))
    timeframe = _as_timeframe(fields.get("timeframe"))
    created_at = _as_utc_datetime(fields.get("created_at"))
    model_format = fields.get("model_format")
    if not isinstance(model_format, str) or model_format not in MODEL_FILES:
        msg = f"unknown model_format {model_format!r}"
        raise ArtifactError(msg)
    expected_names = {MODEL_FILES[model_format], *_SIDE_FILES}
    names = {check_file_name(name) for name in payload}
    if names != expected_names:
        msg = (
            f"payload files mismatch: missing {sorted(expected_names - names)}, "
            f"unexpected {sorted(names - expected_names)}"
        )
        raise ArtifactError(msg)

    digests = {name: sha256_hex(data) for name, data in payload.items()}
    version = build_version(task, timeframe, created_at, digests)
    feature_schema = _as_mapping(fields.get("feature_schema"), "feature_schema")
    label_definition = _as_mapping(fields.get("label_definition"), "label_definition")
    feature_schema["hash"] = canonical_json_sha256(
        _parse_json(payload[FEATURE_SCHEMA_NAME], FEATURE_SCHEMA_NAME)
    )
    label_definition["hash"] = canonical_json_sha256(
        _parse_json(payload[LABEL_DEFINITION_NAME], LABEL_DEFINITION_NAME)
    )
    fields.update(
        manifest_version=1,
        version=version,
        files=digests,
        feature_schema=feature_schema,
        label_definition=label_definition,
    )
    try:
        manifest = ModelManifest.model_validate(fields)
    except ValidationError as exc:
        msg = f"invalid manifest fields: {exc}"
        raise ArtifactError(msg) from exc

    manifest_data = _manifest_bytes(manifest)
    all_files = {**payload, MANIFEST_NAME: manifest_data}
    sums = _sums_bytes({name: sha256_hex(data) for name, data in all_files.items()})

    parent = artifacts_dir / task.value / timeframe.value
    final = parent / version
    if final.exists():
        raise ArtifactExistsError(final)
    _commit(parent, final, {**all_files, SUMS_NAME: sums})
    _fsync_dir(parent)
    return final


def _parse_sums(data: bytes) -> dict[str, str]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        msg = f"{SUMS_NAME}: not valid UTF-8"
        raise ArtifactError(msg) from exc
    if not text.endswith("\n"):
        msg = f"{SUMS_NAME}: missing trailing newline"
        raise ArtifactError(msg)
    entries: dict[str, str] = {}
    for line in text[:-1].split("\n"):
        match = _SUMS_LINE_RE.fullmatch(line)
        if match is None:
            msg = f"{SUMS_NAME}: malformed line {line!r}"
            raise ArtifactError(msg)
        name = check_file_name(match.group(2))
        if name in entries:
            msg = f"{SUMS_NAME}: duplicate entry {name}"
            raise ArtifactError(msg)
        entries[name] = match.group(1)
    return entries


def _list_files(path: Path) -> set[str]:
    if not path.is_dir() or path.is_symlink():
        msg = f"artifact directory not found: {path}"
        raise ArtifactError(msg)
    names: set[str] = set()
    try:
        for entry in path.iterdir():
            if entry.is_symlink() or not entry.is_file():
                msg = f"unexpected non-regular entry in artifact: {entry.name}"
                raise ArtifactError(msg)
            names.add(entry.name)
    except OSError as exc:
        msg = f"cannot list {path}: {exc}"
        raise ArtifactError(msg) from exc
    return names


def _check_file_set(present: set[str]) -> None:
    models = present & set(MODEL_FILES.values())
    if len(models) != 1:
        msg = f"artifact must contain exactly one model file, found {sorted(models)}"
        raise ArtifactError(msg)
    required = {*models, *_SIDE_FILES, MANIFEST_NAME, SUMS_NAME}
    if present != required:
        msg = (
            f"artifact file set mismatch: missing {sorted(required - present)}, "
            f"unexpected {sorted(present - required)}"
        )
        raise ArtifactError(msg)


def verify_artifact(path: Path) -> ModelManifest:
    """Check integrity of an artifact directory and return its manifest.

    Raises ``ArtifactError`` naming the offending file and expected/actual hash prefixes.
    The manifest fields ``calibration``, ``postprocess`` and ``metrics_summary`` must equal the
    parsed content of ``calibrator.json``, ``postprocess.json`` and ``metrics.json``.
    """
    return _verify(Path(path))[0]


def _check_declared_content(manifest: ModelManifest, contents: Mapping[str, bytes]) -> None:
    for name, declared in (
        (FEATURE_SCHEMA_NAME, manifest.feature_schema.hash),
        (LABEL_DEFINITION_NAME, manifest.label_definition.hash),
    ):
        actual = canonical_json_sha256(_parse_json(contents[name], name))
        if actual != declared:
            msg = (
                f"{name}: canonical hash mismatch "
                f"manifest={_short(declared)} actual={_short(actual)}"
            )
            raise ArtifactError(msg)

    for name, summary, field in (
        (CALIBRATOR_NAME, manifest.calibration, "calibration"),
        (POSTPROCESS_NAME, manifest.postprocess, "postprocess"),
        (METRICS_NAME, manifest.metrics_summary, "metrics_summary"),
    ):
        if _parse_json(contents[name], name) != summary:
            msg = f"{MANIFEST_NAME}: {field} does not equal the content of {name}"
            raise ArtifactError(msg)


def _verify(path: Path) -> tuple[ModelManifest, dict[str, bytes]]:
    """Verify and return the manifest with the exact bytes of every file that was hashed."""
    present = _list_files(path)
    _check_file_set(present)

    sums = _parse_sums(_read(path / SUMS_NAME))
    if set(sums) != present - {SUMS_NAME}:
        msg = f"{SUMS_NAME}: entries do not match the files in the artifact"
        raise ArtifactError(msg)
    contents = {name: _read(path / name) for name in sums}
    for name, expected in sorted(sums.items()):
        actual = sha256_hex(contents[name])
        if actual != expected:
            msg = f"{name}: sha256 mismatch expected={_short(expected)} actual={_short(actual)}"
            raise ArtifactError(msg)

    try:
        manifest = ModelManifest.model_validate(_parse_json(contents[MANIFEST_NAME], MANIFEST_NAME))
    except ValidationError as exc:
        msg = f"{MANIFEST_NAME}: invalid manifest: {exc}"
        raise ArtifactError(msg) from exc

    payload_sums = {n: d for n, d in sums.items() if n != MANIFEST_NAME}
    if manifest.files != payload_sums:
        msg = f"{MANIFEST_NAME}: files do not match {SUMS_NAME}"
        raise ArtifactError(msg)
    if MODEL_FILES[manifest.model_format] not in present:
        msg = f"{MANIFEST_NAME}: model_format {manifest.model_format} does not match model file"
        raise ArtifactError(msg)

    try:
        expected_version = build_version(
            manifest.task, manifest.timeframe, manifest.created_at, payload_sums
        )
    except ValueError as exc:
        raise ArtifactError(str(exc)) from exc
    if manifest.version != expected_version:
        msg = f"{MANIFEST_NAME}: version {manifest.version} != content version {expected_version}"
        raise ArtifactError(msg)
    dir_name = path.resolve().name
    if dir_name != manifest.version:
        msg = f"directory name {dir_name!r} != manifest version {manifest.version!r}"
        raise ArtifactError(msg)

    _check_declared_content(manifest, contents)
    return manifest, contents


def check_contract(manifest: ModelManifest) -> None:
    """Raise ``ModelIncompatibleError`` unless the manifest targets the running contracts."""
    if manifest.compat.result_contract_version != MS_RESULT_VERSION:
        msg = (
            f"result contract mismatch: artifact={manifest.compat.result_contract_version} "
            f"code={MS_RESULT_VERSION}"
        )
        raise ModelIncompatibleError(msg)
    if manifest.compat.ds_contract_version != DS_ENVELOPE_VERSION:
        msg = (
            f"ds contract mismatch: artifact={manifest.compat.ds_contract_version} "
            f"code={DS_ENVELOPE_VERSION}"
        )
        raise ModelIncompatibleError(msg)


def _check_head_documents(contents: Mapping[str, bytes]) -> None:
    """``calibrator.json`` and ``postprocess.json`` must be well-formed (strict parse)."""
    from ms_trend.models.calibration import load_calibrator  # noqa: PLC0415  # import cycle
    from ms_trend.models.postprocess import Postprocessor  # noqa: PLC0415  # import cycle

    calibrator = _parse_json(contents[CALIBRATOR_NAME], CALIBRATOR_NAME)
    postprocess = _parse_json(contents[POSTPROCESS_NAME], POSTPROCESS_NAME)
    if not isinstance(calibrator, dict) or not isinstance(postprocess, dict):
        msg = f"{CALIBRATOR_NAME} and {POSTPROCESS_NAME} must be JSON objects"
        raise ArtifactError(msg)
    load_calibrator(calibrator)
    Postprocessor.from_json(postprocess)


def _check_postprocess_fits(contents: Mapping[str, bytes], schema: Mapping[str, object]) -> None:
    """The smoothing positions ``k`` need ``k - 1`` more rows than the feature window reads."""
    from ms_trend.core.types import LOOKBACK_STEPS  # noqa: PLC0415  # keeps the import light

    rows = schema.get("min_window_rows")
    if not isinstance(rows, int) or isinstance(rows, bool):
        return
    k = _parse_json(contents[POSTPROCESS_NAME], POSTPROCESS_NAME)
    if isinstance(k, dict) and isinstance(k.get("k"), int) and k["k"] > LOOKBACK_STEPS - rows + 1:
        msg = (
            f"{POSTPROCESS_NAME}: k={k['k']} needs more rows than the {LOOKBACK_STEPS}-bar "
            f"window gives for a feature set that reads {rows}"
        )
        raise ModelIncompatibleError(msg)


def _check_direction_model(
    manifest: ModelManifest,
    contents: Mapping[str, bytes],
    feature_names: tuple[str, ...],
    classes: tuple[int, ...],
) -> None:
    """Check a ``lightgbm-text`` / ``logreg-json`` model against the artifact that carries it.

    ``manifest.classes`` must list the model's class codes. A full ``feature-schema.json`` (a
    non-empty ``features`` list and a ``schema_hash``) must carry the ``schema_hash`` that
    ``features.schema.schema_hash`` recomputes (``ArtifactError``), and its feature names must
    equal the model's, in order (``ModelIncompatibleError``). Placeholder schemas such as the
    dummy artifact's ``{"version": ..., "features": []}`` are not checked.

    Three different hashes exist for one feature schema: ``schema['schema_hash']`` (sha256 of the
    schema without that field), ``manifest.feature_schema.hash`` (``canonical_json_sha256`` of the
    whole file; this is what ``expected_feature_schema_hash`` is compared with) and the
    placeholder ``FlattenWindowFeatures.schema_hash()``. A feature builder wired to the service
    must report ``canonical_json_sha256(build_feature_schema(cfg))``.
    """
    try:
        declared = sorted(int(code) for code in manifest.classes)
    except ValueError as exc:
        msg = f"{MANIFEST_NAME}: class codes must be integers"
        raise ArtifactError(msg) from exc
    if declared != sorted(classes):
        msg = f"{MANIFEST_NAME}: classes {declared} differ from the model's {sorted(classes)}"
        raise ModelIncompatibleError(msg)
    _check_head_documents(contents)
    schema = _parse_json(contents[FEATURE_SCHEMA_NAME], FEATURE_SCHEMA_NAME)
    if not isinstance(schema, dict):
        return
    _check_postprocess_fits(contents, schema)
    features = schema.get("features")
    if not isinstance(features, list) or not features or "schema_hash" not in schema:
        return
    from ms_trend.features.schema import schema_hash  # noqa: PLC0415  # keeps the import light

    if schema["schema_hash"] != schema_hash(schema):
        msg = f"{FEATURE_SCHEMA_NAME}: schema_hash does not match the content of the schema"
        raise ArtifactError(msg)
    names = tuple(item.get("name") if isinstance(item, dict) else None for item in features)
    if names != feature_names:
        msg = (
            f"model feature names differ from {FEATURE_SCHEMA_NAME} "
            f"(model {len(feature_names)}, schema {len(names)})"
        )
        raise ModelIncompatibleError(msg)


def _instantiate(manifest: ModelManifest, contents: Mapping[str, bytes]) -> Model:
    if manifest.model_format == "dummy-json":
        from ms_trend.models.dummy import DummyDirectionModel  # noqa: PLC0415  # import cycle

        return DummyDirectionModel.from_bytes(contents[MODEL_FILES[manifest.model_format]])
    if manifest.model_format == "baseline-json":
        from ms_trend.models.baselines import load_baseline  # noqa: PLC0415  # import cycle

        return load_baseline(contents[MODEL_FILES[manifest.model_format]])
    if manifest.model_format == "lightgbm-text":
        from ms_trend.models.gbm import LgbmDirection  # noqa: PLC0415  # import cycle

        lgbm = LgbmDirection.from_bytes(contents[MODEL_FILES[manifest.model_format]])
        _check_direction_model(manifest, contents, lgbm.feature_names_, lgbm.classes_)
        return lgbm
    if manifest.model_format == "logreg-json":
        from ms_trend.models.linear import LogRegDirection  # noqa: PLC0415  # import cycle

        logreg = LogRegDirection.from_bytes(contents[MODEL_FILES[manifest.model_format]])
        _check_direction_model(manifest, contents, logreg.feature_names_, logreg.classes_)
        return logreg
    if manifest.model_format == "xgboost-json":
        from ms_trend.research.xgb import XgbDirection  # noqa: PLC0415  # research extra

        xgboost = XgbDirection.from_bytes(contents[MODEL_FILES[manifest.model_format]])
        _check_direction_model(manifest, contents, xgboost.feature_names_, xgboost.classes_)
        return xgboost
    if manifest.model_format == "catboost-cbm":
        from ms_trend.research.cat import CatDirection  # noqa: PLC0415  # research extra

        catboost = CatDirection.from_bytes(contents[MODEL_FILES[manifest.model_format]])
        _check_direction_model(manifest, contents, catboost.feature_names_, catboost.classes_)
        return catboost
    assert_never(manifest.model_format)


def _not_found(path: Path, task: Task | None, timeframe: Timeframe | None) -> ArtifactError:
    try:
        return ModelNotFoundError(
            task or Task(path.parent.parent.name), timeframe or Timeframe(path.parent.name)
        )
    except ValueError:
        msg = f"artifact directory not found: {path}"
        return ArtifactError(msg)


def load_artifact(
    path: Path,
    *,
    expected_feature_schema_hash: str | None = None,
    task: Task | None = None,
    timeframe: Timeframe | None = None,
) -> LoadedArtifact:
    """Verify, check compatibility and instantiate the model of an artifact.

    Raises ``ModelNotFoundError`` for a missing directory, ``ArtifactError`` for integrity or
    parse failures and ``ModelIncompatibleError`` for contract, feature schema or task mismatch.
    """
    path = Path(path)
    if not path.is_dir():
        raise _not_found(path, task, timeframe)
    manifest, contents = _verify(path)
    check_contract(manifest)
    if (
        expected_feature_schema_hash is not None
        and manifest.feature_schema.hash != expected_feature_schema_hash
    ):
        msg = (
            f"feature schema hash mismatch: artifact={_short(manifest.feature_schema.hash)} "
            f"code={_short(expected_feature_schema_hash)}"
        )
        raise ModelIncompatibleError(msg)
    if task is not None and manifest.task != task:
        msg = f"task mismatch: artifact={manifest.task.value} requested={task.value}"
        raise ModelIncompatibleError(msg)
    if timeframe is not None and manifest.timeframe != timeframe:
        msg = f"timeframe mismatch: artifact={manifest.timeframe.value} requested={timeframe.value}"
        raise ModelIncompatibleError(msg)
    return LoadedArtifact(path=path, manifest=manifest, model=_instantiate(manifest, contents))


def reason_for_model_error(exc: Exception) -> ReasonCode:
    """Map a model loading error to the ``NO_SIGNAL`` reason code."""
    if isinstance(exc, ModelIncompatibleError):
        return ReasonCode.MODEL_INCOMPATIBLE
    return ReasonCode.MODEL_UNAVAILABLE
