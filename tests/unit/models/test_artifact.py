"""Tests for the artifact format: write, verify, load."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ms_trend.core.errors import (
    ArtifactError,
    ModelIncompatibleError,
    ModelNotFoundError,
)
from ms_trend.core.types import ReasonCode, Task, Timeframe
from ms_trend.models.artifact import (
    MANIFEST_NAME,
    MODEL_FILES,
    SUMS_NAME,
    ModelManifest,
    build_version,
    canonical_json_sha256,
    check_file_name,
    load_artifact,
    reason_for_model_error,
    sha256_hex,
    verify_artifact,
    write_artifact,
)
from ms_trend.models.dummy import DummyDirectionModel

if TYPE_CHECKING:
    from collections.abc import Callable

T0 = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)
PAYLOAD_FILES = [
    "model.dummy.json",
    "calibrator.json",
    "postprocess.json",
    "feature-schema.json",
    "label-definition.json",
    "metrics.json",
]


def test_dummy_artifact_verifies(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    manifest = verify_artifact(path)
    assert path.name == manifest.version
    assert path.parent == artifacts_dir / "direction_state" / "1m"
    assert manifest.version.startswith("ds-1m-20261207-")
    assert manifest.classes == {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"}
    assert set(manifest.files) == set(PAYLOAD_FILES)
    assert {p.name for p in path.iterdir()} == {*PAYLOAD_FILES, MANIFEST_NAME, SUMS_NAME}


def test_sha256sums_format(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    lines = (path / SUMS_NAME).read_text(encoding="utf-8").splitlines(keepends=True)
    names = [line[66:-1] for line in lines]
    assert names == sorted(names)
    assert SUMS_NAME not in names
    assert MANIFEST_NAME in names
    for line in lines:
        assert line[64:66] == "  "
        assert line[-1] == "\n"
        assert sha256_hex((path / line[66:-1]).read_bytes()) == line[:64]


def test_manifest_json_canonical(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    data = (path / MANIFEST_NAME).read_bytes()
    assert data.endswith(b"\n")
    obj = json.loads(data)
    assert data.decode() == json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert obj["created_at"].startswith("2026-12-07T12:00:00")
    assert ModelManifest.model_validate(obj).manifest_version == 1


def test_canonical_json_sha256_ignores_key_order() -> None:
    assert canonical_json_sha256({"a": 1, "b": "é"}) == canonical_json_sha256({"b": "é", "a": 1})
    assert canonical_json_sha256({"a": 1}) != canonical_json_sha256({"a": 2})


def test_build_version_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="prefix"):
        build_version(Task.DECISION, Timeframe.M1, T0, {})
    assert build_version(Task.TURN_DETECTION, Timeframe.M5, T0, {}).startswith("tn-5m-20261207-")


@pytest.mark.parametrize("name", PAYLOAD_FILES)
def test_tampered_payload_file_fails(
    artifacts_dir: Path, name: str, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    target = path / name
    data = bytearray(target.read_bytes())
    data[-2] ^= 0x01
    target.write_bytes(bytes(data))
    with pytest.raises(ArtifactError, match=f"{name}: sha256 mismatch"):
        verify_artifact(path)


def test_tampered_manifest_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    manifest = path / MANIFEST_NAME
    manifest.write_text(manifest.read_text().replace("dummy-direction", "evil"), encoding="utf-8")
    with pytest.raises(ArtifactError, match=r"^model-manifest\.json: sha256 mismatch expected="):
        verify_artifact(path)


def test_extra_file_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    (path / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ArtifactError, match=r"extra\.txt"):
        verify_artifact(path)


def test_extra_subdirectory_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    (path / "sub").mkdir()
    with pytest.raises(ArtifactError, match="non-regular"):
        verify_artifact(path)


def test_symlink_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    (path / "metrics.json").unlink()
    (path / "metrics.json").symlink_to(path / "calibrator.json")
    with pytest.raises(ArtifactError, match="non-regular"):
        verify_artifact(path)


@pytest.mark.parametrize("name", [*PAYLOAD_FILES, MANIFEST_NAME, SUMS_NAME])
def test_missing_file_fails(
    artifacts_dir: Path, name: str, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    (path / name).unlink()
    if name == "model.dummy.json":
        expected = r"^artifact must contain exactly one model file, found \[\]$"
    else:
        expected = (
            rf"^artifact file set mismatch: missing \['{re.escape(name)}'\], unexpected \[\]$"
        )
    with pytest.raises(ArtifactError, match=expected):
        verify_artifact(path)


def test_two_model_files_fail(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    (path / MODEL_FILES["lightgbm-text"]).write_text("tree", encoding="utf-8")
    with pytest.raises(ArtifactError, match="exactly one model file"):
        verify_artifact(path)


def test_sums_match_tampered_file_but_manifest_files_do_not(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    (path / "metrics.json").write_text('{"auc": 1.0}\n', encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match="files do not match"):
        verify_artifact(path)


def test_model_name_is_not_content_hashed(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    manifest = path / MANIFEST_NAME
    obj = json.loads(manifest.read_text())
    obj["model_name"] = "other"
    manifest.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rewrite_sums(path)
    verify_artifact(path)  # model_name is not part of the content hash: allowed


def test_manifest_files_and_sums_edited_together_fails_on_version(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    (path / "metrics.json").write_text('{"auc": 1.0}\n', encoding="utf-8")
    manifest = path / MANIFEST_NAME
    obj = json.loads(manifest.read_text())
    obj["files"]["metrics.json"] = sha256_hex((path / "metrics.json").read_bytes())
    manifest.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match="content version"):
        verify_artifact(path)


def test_renamed_version_dir_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    renamed = path.with_name("ds-1m-20261207-deadbeef")
    path.rename(renamed)
    with pytest.raises(ArtifactError, match="directory name"):
        verify_artifact(renamed)


def test_feature_schema_hash_checked_against_file(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    manifest = path / MANIFEST_NAME
    obj = json.loads(manifest.read_text())
    obj["feature_schema"]["hash"] = "0" * 64
    manifest.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match=r"feature-schema\.json: canonical hash mismatch"):
        verify_artifact(path)


@pytest.mark.parametrize("content", ["", "no newline", "zz  metrics.json\n", "{}\n"])
def test_malformed_sums_fail(
    artifacts_dir: Path, content: str, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    (path / SUMS_NAME).write_text(content, encoding="utf-8")
    with pytest.raises(ArtifactError, match=SUMS_NAME):
        verify_artifact(path)


def test_sums_not_utf8_and_duplicates_fail(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    original = (path / SUMS_NAME).read_text()
    (path / SUMS_NAME).write_bytes(b"\xff\xfe\n")
    with pytest.raises(ArtifactError, match="UTF-8"):
        verify_artifact(path)
    first = original.splitlines(keepends=True)[0]
    (path / SUMS_NAME).write_text(original + first, encoding="utf-8")
    with pytest.raises(ArtifactError, match="duplicate"):
        verify_artifact(path)


def test_sums_unlisted_file_fails(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir)
    lines = (path / SUMS_NAME).read_text().splitlines(keepends=True)
    (path / SUMS_NAME).write_text("".join(lines[1:]), encoding="utf-8")
    with pytest.raises(ArtifactError, match="entries do not match"):
        verify_artifact(path)


def test_invalid_manifest_json_fails(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    (path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match="invalid JSON"):
        verify_artifact(path)
    (path / MANIFEST_NAME).write_text('{"model_name": "x"}', encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match="invalid manifest"):
        verify_artifact(path)


def test_model_format_must_match_model_file(
    artifacts_dir: Path, make_artifact: Callable[..., Path], rewrite_sums: Callable[[Path], None]
) -> None:
    path = make_artifact(artifacts_dir)
    manifest = path / MANIFEST_NAME
    obj = json.loads(manifest.read_text())
    obj["model_format"] = "lightgbm-text"
    manifest.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match="model_format"):
        verify_artifact(path)


def test_verify_missing_directory_fails(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="not found"):
        verify_artifact(tmp_path / "nope")


def test_no_overwrite_and_no_temp_left(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    with pytest.raises(ArtifactError, match="already exists"):
        make_artifact(artifacts_dir)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_write_failure_removes_temp_dir(
    artifacts_dir: Path, monkeypatch: pytest.MonkeyPatch, make_artifact: Callable[..., Path]
) -> None:
    def boom(self: Path, target: Path) -> Path:
        raise OSError("disk")

    monkeypatch.setattr("pathlib.Path.rename", boom)
    with pytest.raises(ArtifactError, match=r"cannot write artifact.*disk"):
        make_artifact(artifacts_dir)
    assert list((artifacts_dir / "direction_state" / "1m").iterdir()) == []


def _fields(path: Path) -> dict[str, object]:
    obj: dict[str, object] = json.loads((path / MANIFEST_NAME).read_text())
    for key in ("version", "files", "manifest_version"):
        del obj[key]
    return obj


def _payload(path: Path) -> dict[str, bytes]:
    return {name: (path / name).read_bytes() for name in PAYLOAD_FILES}


def test_write_artifact_validates_inputs(
    artifacts_dir: Path, tmp_path: Path, make_artifact: Callable[..., Path]
) -> None:
    src = make_artifact(artifacts_dir)
    fields = _fields(src)
    payload = _payload(src)
    out = tmp_path / "out"
    write_artifact(out, manifest_fields=fields, payload=payload)  # roundtrip works
    with pytest.raises(ArtifactError, match="payload files mismatch"):
        write_artifact(out, manifest_fields=fields, payload={**payload, "extra.txt": b""})
    without = {k: v for k, v in payload.items() if k != "metrics.json"}
    with pytest.raises(ArtifactError, match="payload files mismatch"):
        write_artifact(out, manifest_fields=fields, payload=without)
    with pytest.raises(ArtifactError, match="invalid artifact file name"):
        write_artifact(out, manifest_fields=fields, payload={**payload, "../x": b""})
    for update, match in (
        ({"model_format": "pickle"}, "model_format"),
        ({"task": "nope"}, "task"),
        ({"timeframe": "7m"}, "timeframe"),
        ({"created_at": "2026-12-07T12:00:00"}, "UTC"),
        ({"created_at": "garbage"}, "created_at"),
        ({"created_at": 5}, "created_at"),
        ({"feature_schema": "x"}, "mapping"),
        ({"model_name": 5}, "invalid manifest fields"),
    ):
        with pytest.raises(ArtifactError, match=match):
            write_artifact(out, manifest_fields={**fields, **update}, payload=payload)


def test_write_artifact_accepts_iso_string_created_at(
    artifacts_dir: Path, tmp_path: Path, make_artifact: Callable[..., Path]
) -> None:
    src = make_artifact(artifacts_dir)
    fields = {**_fields(src), "created_at": "2026-12-08T00:00:00+00:00"}
    path = write_artifact(tmp_path / "o", manifest_fields=fields, payload=_payload(src))
    assert "-20261208-" in path.name


@pytest.mark.parametrize("name", ["", "a/b", "a\\b", "..", ".hidden", "a..b", "/abs", "a\n"])
def test_check_file_name_rejects(name: str) -> None:
    with pytest.raises(ArtifactError):
        check_file_name(name)


def test_load_artifact_ok(artifacts_dir: Path, make_artifact: Callable[..., Path]) -> None:
    path = make_artifact(artifacts_dir, probs=(0.1, 0.2, 0.7))
    manifest = verify_artifact(path)
    loaded = load_artifact(
        path,
        expected_feature_schema_hash=manifest.feature_schema.hash,
        task=Task.DIRECTION_STATE,
        timeframe=Timeframe.M1,
    )
    assert isinstance(loaded.model, DummyDirectionModel)
    assert loaded.model.probs == (0.1, 0.2, 0.7)
    assert loaded.path == path


def test_feature_schema_hash_mismatch_is_incompatible(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    artifact_hash = verify_artifact(path).feature_schema.hash
    code_hash = "ab" * 32
    with pytest.raises(ModelIncompatibleError) as info:
        load_artifact(path, expected_feature_schema_hash=code_hash)
    message = str(info.value)
    assert message == (
        f"feature schema hash mismatch: artifact={artifact_hash[:12]} code={code_hash[:12]}"
    )
    assert reason_for_model_error(info.value) is ReasonCode.MODEL_INCOMPATIBLE


def _set_compat(path: Path, rewrite_sums: Callable[[Path], None], **compat: str) -> None:
    manifest = path / MANIFEST_NAME
    obj = json.loads(manifest.read_text())
    obj["compat"].update(compat)
    manifest.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    rewrite_sums(path)


@pytest.mark.parametrize("field", ["result_contract_version", "ds_contract_version"])
def test_wrong_contract_version_is_incompatible(
    artifacts_dir: Path,
    field: str,
    make_artifact: Callable[..., Path],
    rewrite_sums: Callable[[Path], None],
) -> None:
    path = make_artifact(artifacts_dir)
    _set_compat(path, rewrite_sums, **{field: "v0"})
    with pytest.raises(ModelIncompatibleError, match="contract mismatch"):
        load_artifact(path)


def test_task_and_timeframe_mismatch_is_incompatible(
    artifacts_dir: Path, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    with pytest.raises(ModelIncompatibleError, match="task mismatch"):
        load_artifact(path, task=Task.TURN_DETECTION)
    with pytest.raises(ModelIncompatibleError, match="timeframe mismatch"):
        load_artifact(path, timeframe=Timeframe.M5)


def test_load_missing_directory_is_not_found(artifacts_dir: Path) -> None:
    missing = artifacts_dir / "direction_state" / "1m" / "ds-1m-20261207-00000000"
    with pytest.raises(ModelNotFoundError):
        load_artifact(missing)
    with pytest.raises(ModelNotFoundError):
        load_artifact(artifacts_dir / "x", task=Task.DIRECTION_STATE, timeframe=Timeframe.M1)
    with pytest.raises(ArtifactError) as info:
        load_artifact(artifacts_dir / "x" / "y" / "z")
    assert not isinstance(info.value, ModelNotFoundError)


def test_lightgbm_loader_rejects_a_model_file_that_is_not_lightgbm_text(
    artifacts_dir: Path, tmp_path: Path, make_artifact: Callable[..., Path]
) -> None:
    src = make_artifact(artifacts_dir)
    fields = {**_fields(src), "model_format": "lightgbm-text"}
    payload = _payload(src)
    payload["model.lgb.txt"] = payload.pop("model.dummy.json")
    path = write_artifact(tmp_path / "lgb", manifest_fields=fields, payload=payload)
    assert verify_artifact(path).model_format == "lightgbm-text"  # the files are consistent ...
    with pytest.raises(ArtifactError, match=r"model\.lgb\.txt: not a LightGBM text model"):
        load_artifact(path)  # ... but the model file is not a LightGBM text model


def test_reason_mapping() -> None:
    assert reason_for_model_error(ModelIncompatibleError("x")) is ReasonCode.MODEL_INCOMPATIBLE
    assert reason_for_model_error(ArtifactError("x")) is ReasonCode.MODEL_UNAVAILABLE
    assert (
        reason_for_model_error(ModelNotFoundError(Task.DIRECTION_STATE, Timeframe.M1))
        is ReasonCode.MODEL_UNAVAILABLE
    )
    assert reason_for_model_error(RuntimeError("x")) is ReasonCode.MODEL_UNAVAILABLE


def test_copied_artifact_under_other_name_fails(
    artifacts_dir: Path, tmp_path: Path, make_artifact: Callable[..., Path]
) -> None:
    path = make_artifact(artifacts_dir)
    copy = tmp_path / "copy"
    shutil.copytree(path, copy)
    with pytest.raises(ArtifactError, match="directory name"):
        verify_artifact(copy)


def test_verify_dot_after_chdir(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_artifact(artifacts_dir)
    monkeypatch.chdir(path)
    assert verify_artifact(Path()).version == path.name
    assert verify_artifact(Path()).version == path.name


def test_symlinked_version_dir_rejected(
    artifacts_dir: Path, make_artifact: Callable[..., Path], tmp_path: Path
) -> None:
    path = make_artifact(artifacts_dir)
    link = tmp_path / path.name
    link.symlink_to(path, target_is_directory=True)
    with pytest.raises(ArtifactError, match="artifact directory not found"):
        verify_artifact(link)


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("calibrator.json", "calibration"),
        ("postprocess.json", "postprocess"),
        ("metrics.json", "metrics_summary"),
    ],
)
def test_manifest_summary_must_equal_side_file(
    artifacts_dir: Path,
    tmp_path: Path,
    name: str,
    field: str,
    make_artifact: Callable[..., Path],
) -> None:
    src = make_artifact(artifacts_dir)
    fields = _fields(src)
    payload = _payload(src)
    payload[name] = b'{"diverged": true}\n'
    with pytest.raises(ArtifactError, match=rf"{field} does not equal the content of "):
        verify_artifact(write_artifact(tmp_path / "o", manifest_fields=fields, payload=payload))


def test_load_uses_verified_bytes_not_disk(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_artifact(artifacts_dir, probs=(0.1, 0.2, 0.7))
    real_read = type(path).read_bytes
    swapped = b'{"format": "dummy-json", "probs": [0.9, 0.05, 0.05]}\n'
    calls: list[str] = []

    def read_then_swap(self: Path) -> bytes:
        data = real_read(self)
        calls.append(self.name)
        if self.name == "model.dummy.json":
            self.write_bytes(swapped)  # attacker replaces the file right after it was hashed
        return data

    monkeypatch.setattr(type(path), "read_bytes", read_then_swap)
    loaded = load_artifact(path)
    assert isinstance(loaded.model, DummyDirectionModel)
    assert loaded.model.probs == (0.1, 0.2, 0.7)
    assert calls.count("model.dummy.json") == 1


def test_oserror_wrapped_as_artifact_error(
    artifacts_dir: Path, make_artifact: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(self: Path, *args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    with monkeypatch.context() as ctx:
        ctx.setattr("pathlib.Path.mkdir", denied)
        with pytest.raises(ArtifactError, match=r"cannot write artifact under.*denied"):
            make_artifact(artifacts_dir)
    path = make_artifact(artifacts_dir)
    with monkeypatch.context() as ctx:
        ctx.setattr("pathlib.Path.iterdir", denied)
        with pytest.raises(ArtifactError, match=r"cannot list.*denied"):
            verify_artifact(path)
    assert os.access(path, os.R_OK)


def test_deeply_nested_json_is_an_artifact_error_not_a_recursion_error(
    artifacts_dir: Path,
    tmp_path: Path,
    make_artifact: Callable[..., Path],
    rewrite_sums: Callable[[Path], None],
) -> None:
    nested = b"[" * 100_000 + b"]" * 100_000
    path = make_artifact(artifacts_dir)
    (path / MANIFEST_NAME).write_bytes(nested)  # the sums are rewritten: only the parse can fail
    rewrite_sums(path)
    with pytest.raises(ArtifactError, match=rf"{re.escape(MANIFEST_NAME)}: invalid JSON") as info:
        verify_artifact(path)
    assert isinstance(info.value.__cause__, RecursionError)
    src = make_artifact(artifacts_dir / "other")
    payload = {**_payload(src), "feature-schema.json": nested}
    with pytest.raises(ArtifactError, match=r"feature-schema\.json: invalid JSON"):
        write_artifact(tmp_path / "out", manifest_fields=_fields(src), payload=payload)
