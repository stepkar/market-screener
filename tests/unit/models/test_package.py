"""Packaging and installing artifacts: deterministic archive, hash and path checks."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import tarfile
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from ms_trend.cli import app
from ms_trend.core.errors import ArtifactError
from ms_trend.models import package as package_module
from ms_trend.models.dummy import make_dummy_artifact
from ms_trend.models.package import (
    PACKAGE_FILE,
    PACKAGE_FORMAT,
    SHA_SUFFIX,
    install_package,
    package_artifact,
)
from ms_trend.models.registry import Registry

KEY = "direction_state/1m"
if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, str]:
    directory = make_dummy_artifact(
        tmp_path / "src", created_at=dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.UTC)
    )
    return tmp_path / "src", directory.name


def _rewrite(archive: Path, members: list[tuple[str, bytes, bytes]]) -> Path:
    """Write a hand-made archive (+ matching .sha256); each member is (name, data, typeflag)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data, flag in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.type = flag
            tar.addfile(info, io.BytesIO(data))
    blob = gzip.compress(raw.getvalue(), mtime=0)
    archive.write_bytes(blob)
    archive.with_name(archive.name + SHA_SUFFIX).write_text(
        f"{hashlib.sha256(blob).hexdigest()}  {archive.name}\n", encoding="utf-8"
    )
    return archive


def test_roundtrip_installs_and_activates(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    assert archive.name == f"{version}.tar.gz"
    assert (
        (tmp_path / "dist" / f"{version}.tar.gz.sha256").read_text().endswith(f"  {archive.name}\n")
    )
    dest = tmp_path / "dest"
    assert install_package(archive, dest) == (KEY, version)
    assert Registry(dest).active(KEY) == version
    for item in (src / "direction_state" / "1m" / version).iterdir():
        installed = dest / "direction_state" / "1m" / version / item.name
        assert installed.read_bytes() == item.read_bytes()
    assert not [p for p in dest.iterdir() if p.name.startswith(".tmp")]
    assert install_package(archive, dest, activate=False) == (KEY, version)  # idempotent


def test_archive_is_deterministic(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    first = package_artifact(src, KEY, version, tmp_path / "a").read_bytes()
    second = package_artifact(src, KEY, version, tmp_path / "b").read_bytes()
    assert first == second


def test_no_activate_leaves_registry_empty(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    install_package(archive, tmp_path / "dest", activate=False)
    assert Registry(tmp_path / "dest").active(KEY) is None


def test_flipped_byte_fails_hash(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 0xFF
    archive.write_bytes(bytes(data))
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        install_package(archive, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_missing_or_malformed_sha_file(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    sha = archive.with_name(archive.name + SHA_SUFFIX)
    sha.write_text("zz  other.tar.gz\n")
    with pytest.raises(ArtifactError, match="expected"):
        install_package(archive, tmp_path / "dest")
    sha.unlink()
    with pytest.raises(ArtifactError, match="cannot read"):
        install_package(archive, tmp_path / "dest")


def test_tampered_content_with_valid_archive_hash_is_rejected(
    source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    directory = src / "direction_state" / "1m" / version
    members = [
        (
            PACKAGE_FILE,
            json.dumps({"format": PACKAGE_FORMAT, "key": KEY, "version": version}).encode(),
            tarfile.REGTYPE,
        )
    ]
    for item in sorted(directory.iterdir()):
        data = item.read_bytes()
        if item.name == "postprocess.json":
            data += b" "
        members.append((f"{KEY}/{version}/{item.name}", data, tarfile.REGTYPE))
    archive = _rewrite(tmp_path / "bad.tar.gz", members)
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        install_package(archive, tmp_path / "dest")
    assert not (tmp_path / "dest" / "direction_state" / "1m" / version).exists()


@pytest.mark.parametrize(
    ("name", "flag"),
    [("../evil", tarfile.REGTYPE), ("/abs", tarfile.REGTYPE), ("link", tarfile.SYMTYPE)],
)
def test_unsafe_members_are_rejected(name: str, flag: bytes, tmp_path: Path) -> None:
    archive = _rewrite(tmp_path / "x.tar.gz", [(name, b"", flag)])
    with pytest.raises(ArtifactError, match="unsafe package member"):
        install_package(archive, tmp_path / "dest")


def test_missing_package_file(tmp_path: Path) -> None:
    archive = _rewrite(tmp_path / "x.tar.gz", [("a/b.json", b"{}", tarfile.REGTYPE)])
    with pytest.raises(ArtifactError, match=PACKAGE_FILE):
        install_package(archive, tmp_path / "dest")


def test_not_a_gzip(tmp_path: Path) -> None:
    archive = tmp_path / "x.tar.gz"
    archive.write_bytes(b"nope")
    archive.with_name(archive.name + SHA_SUFFIX).write_text(
        f"{hashlib.sha256(b'nope').hexdigest()}  x.tar.gz\n"
    )
    with pytest.raises(ArtifactError, match="cannot read package"):
        install_package(archive, tmp_path / "dest")


def test_package_refuses_missing_version(source: tuple[Path, str], tmp_path: Path) -> None:
    src, _ = source
    with pytest.raises(ArtifactError):
        package_artifact(src, KEY, "ds-1m-20260101-deadbeef", tmp_path / "dist")


def test_cli_package_and_install(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    out = tmp_path / "dist"
    result = runner.invoke(
        app, ["models", "package", KEY, version, "--out-dir", str(out), "--artifacts-dir", str(src)]
    )
    assert result.exit_code == 0, result.output
    archive = out / f"{version}.tar.gz"
    assert result.stdout.strip() == str(archive)
    dest = tmp_path / "dest"
    result = runner.invoke(app, ["models", "install", str(archive), "--artifacts-dir", str(dest)])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == f"installed {KEY} {version} (active)"
    archive.with_name(archive.name + SHA_SUFFIX).write_text(f"{'0' * 64}  {archive.name}\n")
    bad = runner.invoke(app, ["models", "install", str(archive), "--artifacts-dir", str(dest)])
    assert bad.exit_code == 1
    assert "sha256 mismatch" in bad.stderr
    gone = runner.invoke(
        app, ["models", "package", KEY, version, "--artifacts-dir", str(tmp_path / "none")]
    )
    assert gone.exit_code == 1


def _good_members(
    src: Path, version: str, document: dict[str, str] | None = None
) -> list[tuple[str, bytes, bytes]]:
    """Members of a valid package; ``document`` replaces the PACKAGE.json content."""
    entry = document or {"format": PACKAGE_FORMAT, "key": KEY, "version": version}
    members: list[tuple[str, bytes, bytes]] = [
        (PACKAGE_FILE, json.dumps(entry).encode(), tarfile.REGTYPE)
    ]
    directory = src / "direction_state" / "1m" / version
    members.extend(
        (f"{KEY}/{version}/{item.name}", item.read_bytes(), tarfile.REGTYPE)
        for item in sorted(directory.iterdir())
    )
    return members


def _assert_untouched(dest: Path) -> None:
    assert not dest.exists() or (
        not [p for p in dest.rglob("*") if p.is_file()] and Registry(dest).active(KEY) is None
    )


@pytest.mark.parametrize("flag", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE])
def test_non_regular_members_are_rejected(
    flag: bytes, source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    members = [*_good_members(src, version), (f"{KEY}/{version}/odd", b"", flag)]
    archive = _rewrite(tmp_path / "x.tar.gz", members)
    with pytest.raises(ArtifactError, match="unsafe package member"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


@pytest.mark.parametrize("name", ["/abs/file", f"{KEY}/../../evil", "a/../b"])
def test_absolute_and_dotdot_members_in_valid_package(
    name: str, source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    members = [*_good_members(src, version), (name, b"x", tarfile.REGTYPE)]
    archive = _rewrite(tmp_path / "x.tar.gz", members)
    with pytest.raises(ArtifactError, match="unsafe package member"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_duplicate_member_is_rejected(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    members = _good_members(src, version)
    archive = _rewrite(tmp_path / "x.tar.gz", [*members, members[1]])
    with pytest.raises(ArtifactError, match="unsafe package member"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_too_many_members(tmp_path: Path) -> None:
    count = package_module._MAX_MEMBERS + 1
    archive = _rewrite(
        tmp_path / "x.tar.gz", [(f"m{i}", b"", tarfile.REGTYPE) for i in range(count)]
    )
    with pytest.raises(ArtifactError, match="more than"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_oversize_member(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(package_module, "_MAX_MEMBER_BYTES", 4)
    archive = _rewrite(tmp_path / "x.tar.gz", [("big", b"12345", tarfile.REGTYPE)])
    with pytest.raises(ArtifactError, match="unsafe package member"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_total_size_limit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(package_module, "_MAX_TOTAL_BYTES", 10)
    archive = _rewrite(
        tmp_path / "x.tar.gz",
        [("a", b"123456", tarfile.REGTYPE), ("b", b"123456", tarfile.REGTYPE)],
    )
    with pytest.raises(ArtifactError, match="unpacked"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_archive_size_limit(
    monkeypatch: pytest.MonkeyPatch, source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    monkeypatch.setattr(package_module, "_MAX_ARCHIVE_BYTES", 10)
    with pytest.raises(ArtifactError, match="larger than"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


@pytest.mark.parametrize(
    "line",
    [
        "{sha}  other.tar.gz\n",
        "{sha} x.tar.gz\n",
        "{upper}  x.tar.gz\n",
        "{sha}\n",
        "\n",
    ],
)
def test_bad_sha_line_variants(line: str, source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = _rewrite(tmp_path / "x.tar.gz", _good_members(src, version))
    sha = archive.with_name(archive.name + SHA_SUFFIX)
    digest = sha.read_text().split()[0]
    sha.write_text(line.format(sha=digest, upper=digest.upper()))
    with pytest.raises(ArtifactError, match="expected"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_missing_sha_file(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    archive = _rewrite(tmp_path / "x.tar.gz", _good_members(src, version))
    archive.with_name(archive.name + SHA_SUFFIX).unlink()
    with pytest.raises(ArtifactError, match="cannot read"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_missing_archive(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="cannot read"):
        install_package(tmp_path / "none.tar.gz", tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


@pytest.mark.parametrize(
    "document",
    [
        {"format": "other-v1", "key": KEY, "version": "ds-1m-20261207-deadbeef"},
        {
            "format": PACKAGE_FORMAT,
            "key": "direction_state:1m",
            "version": "ds-1m-20261207-deadbeef",
        },
        {"format": PACKAGE_FORMAT, "key": "nope", "version": "ds-1m-20261207-deadbeef"},
        {"format": PACKAGE_FORMAT, "key": KEY, "version": "../evil"},
        {"format": PACKAGE_FORMAT, "key": KEY},
    ],
)
def test_invalid_package_document(
    document: dict[str, str], source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    archive = _rewrite(tmp_path / "x.tar.gz", _good_members(src, version, document))
    with pytest.raises(ArtifactError, match=r"invalid|non-canonical"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_package_document_not_json(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    members = _good_members(src, version)
    members[0] = (PACKAGE_FILE, b"\xff not json", tarfile.REGTYPE)
    archive = _rewrite(tmp_path / "x.tar.gz", members)
    with pytest.raises(ArtifactError, match=PACKAGE_FILE):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


@pytest.mark.parametrize("suffix", ["stray.json", "sub/nested.json"])
def test_members_outside_or_nested_in_version_dir(
    suffix: str, source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    name = f"other/{suffix}" if suffix == "stray.json" else f"{KEY}/{version}/{suffix}"
    members = [*_good_members(src, version), (name, b"{}", tarfile.REGTYPE)]
    archive = _rewrite(tmp_path / "x.tar.gz", members)
    with pytest.raises(ArtifactError, match="outside"):
        install_package(archive, tmp_path / "dest")
    _assert_untouched(tmp_path / "dest")


def test_same_version_with_different_content_is_rejected(
    source: tuple[Path, str], tmp_path: Path
) -> None:
    src, version = source
    archive = package_artifact(src, KEY, version, tmp_path / "dist")
    dest = tmp_path / "dest"
    install_package(archive, dest, activate=False)
    target = dest / "direction_state" / "1m" / version / "postprocess.json"
    original = target.read_bytes()
    target.write_bytes(original + b" ")
    with pytest.raises(ArtifactError, match="already installed with different content"):
        install_package(archive, dest)
    assert target.read_bytes() == original + b" "
    assert Registry(dest).active(KEY) is None
    assert not [p for p in dest.iterdir() if p.name.startswith(".tmp")]


def test_package_refuses_symlink_and_subdirectory(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    directory = src / "direction_state" / "1m" / version
    (directory / "sub").mkdir()
    with pytest.raises(ArtifactError):
        package_artifact(src, KEY, version, tmp_path / "dist1")
    (directory / "sub").rmdir()
    (directory / "link").symlink_to(directory / "manifest.json")
    with pytest.raises(ArtifactError):
        package_artifact(src, KEY, version, tmp_path / "dist2")
    assert not list((tmp_path / "dist1").glob("*.tar.gz"))
    assert not list((tmp_path / "dist2").glob("*.tar.gz"))


def test_archive_bytes_refuses_non_regular_entry(source: tuple[Path, str], tmp_path: Path) -> None:
    src, version = source
    directory = src / "direction_state" / "1m" / version
    (directory / "sub").mkdir()
    with pytest.raises(ArtifactError, match="non-regular"):
        package_module._archive_bytes(KEY, version, directory)


def test_unreadable_member(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(tarfile.TarFile, "extractfile", lambda *_a, **_k: None)
    archive = _rewrite(tmp_path / "x.tar.gz", [("a", b"1", tarfile.REGTYPE)])
    with pytest.raises(ArtifactError, match="unreadable"):
        install_package(archive, tmp_path / "dest")
