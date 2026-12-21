"""Интерфейс командной строки."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Literal

import typer

import ms_trend
from ms_trend.core.config import ServiceSettings, SplitConfig, load_config
from ms_trend.core.errors import ArtifactError, DataValidationError, MarketScreenerError
from ms_trend.data.audit import run_audit_with_frame, write_audit_json
from ms_trend.data.audit_report import make_figures, write_report
from ms_trend.data.clean import CleanConfig, CriticalSchemaError, build_clean, read_clean
from ms_trend.data.dataset_manifest import (
    build_manifest,
    verify_raw_unchanged,
    verify_shipped,
    write_manifest,
)
from ms_trend.data.raw import ensure_not_in_raw, lock_raw_dir
from ms_trend.data.split_cli import split_app
from ms_trend.data.synthetic import (
    DEFECTS_BEGIN,
    DEFECTS_END,
    SyntheticConfig,
    generate,
    render_defect_table,
    replace_defect_block,
    write_fixtures,
)
from ms_trend.data.universe import (
    DEFAULT_MAX_ZERO_VOLUME_SHARE,
    DEFAULT_MIN_DAYS,
    select_universe,
    write_universe,
)
from ms_trend.features.cli import features_app
from ms_trend.labels.cli import labels_app
from ms_trend.models.artifact import check_contract, reason_for_model_error, verify_artifact
from ms_trend.models.dummy import DEFAULT_PROBS, make_dummy_artifact
from ms_trend.models.package import install_package, package_artifact
from ms_trend.models.registry import Registry
from ms_trend.part1_cli import evaluate_command, infer_command, reproduce_app, train_command
from ms_trend.research.cli import research_app
from ms_trend.service.app import export_openapi_text
from ms_trend.service.contract import export_json_schemas
from ms_trend.transport.worker import run_source

app = typer.Typer(no_args_is_help=True, add_completion=False)
contracts_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="JSON Schema contracts."
)
app.add_typer(contracts_app, name="contracts")
fixtures_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Synthetic fixtures.")
app.add_typer(fixtures_app, name="fixtures")
models_app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Model artifacts and registry."
)
app.add_typer(models_app, name="models")
data_app = typer.Typer(no_args_is_help=True, add_completion=False, help="Raw data manifest.")
app.add_typer(data_app, name="data")
app.add_typer(labels_app, name="labels")
app.add_typer(features_app, name="features")
app.add_typer(split_app, name="split")
app.add_typer(reproduce_app, name="reproduce")
app.add_typer(research_app, name="research")
app.command("train")(train_command)
app.command("evaluate")(evaluate_command)
app.command("infer")(infer_command)

_DEFAULT_CONTRACTS_DIR = Path("contracts")
_OPENAPI_NAME = "openapi.json"
_DEFAULT_STREAM = Path("fixtures/streams/contour.jsonl")
_DEFAULT_RAW_FIXTURES_DIR = Path("fixtures/raw")
_DEFAULT_RAW_DIR = Path("data/raw")
_DEFAULT_DATASET_MANIFEST = Path("manifests/dataset-manifest.json")
_DEFAULT_SHIPPED_SUMS = Path("data/marketscreener-2026-10-v1/manifests/2026-10-sha256sums.txt")
_MAX_SHIPPED_LINES = 20
_DEFAULT_AUDIT_JSON = Path("data/interim/audit.json")
_DEFAULT_AUDIT_REPORT = Path("reports/data-audit.md")
_DEFAULT_AUDIT_FIGURES = Path("reports/figures/data-audit")
_DEFAULT_CLEAN_DIR = Path("data/interim/clean/v1")
_DEFAULT_CLEAN_MANIFEST = Path("manifests/derived/clean-v1.json")
_DEFAULT_SPLIT_CONFIG = Path("configs/split.yaml")
_DEFAULT_UNIVERSE = Path("manifests/universe-v1.json")
_EXIT_CRITICAL_SCHEMA = 2
_MS_PER_DAY = 86_400_000


@app.callback()
def _root() -> None:
    """Группа команд ms-trend."""


@app.command()
def version() -> None:
    """Вывести версию установленного пакета."""
    typer.echo(ms_trend.__version__)


def _contract_files() -> dict[str, str]:
    """JSON Schema и спецификация OpenAPI в виде словаря по имени файла."""
    return {**export_json_schemas(), _OPENAPI_NAME: export_openapi_text()}


@contracts_app.command("export")
def contracts_export(
    out: Annotated[Path, typer.Option(help="Output directory.")] = _DEFAULT_CONTRACTS_DIR,
) -> None:
    """Записать файлы JSON Schema и openapi.json для контрактов сервиса."""
    out.mkdir(parents=True, exist_ok=True)
    for name, text in _contract_files().items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {out / name}")


@contracts_app.command("check")
def contracts_check(
    directory: Annotated[
        Path, typer.Option("--dir", help="Directory with exported schemas.")
    ] = _DEFAULT_CONTRACTS_DIR,
) -> None:
    """Завершиться с кодом 1, если файлы схем отсутствуют или расходятся с моделями."""
    drifted: list[str] = []
    for name, text in _contract_files().items():
        path = directory / name
        if not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            drifted.append(name)
    if drifted:
        typer.echo(f"drifted or missing: {', '.join(drifted)}; run `make contracts`", err=True)
        raise typer.Exit(code=1)
    typer.echo("contracts up to date")


@app.command()
def serve(
    source: Annotated[
        Literal["fixture", "api"] | None,
        typer.Option(help="Window source (default: MS_SOURCE)."),
    ] = None,
    stream: Annotated[Path, typer.Option(help="JSONL stream for the fixture source.")] = (
        _DEFAULT_STREAM
    ),
    once: Annotated[bool, typer.Option("--once/--loop", help="One pass or replay forever.")] = True,
) -> None:
    """Запустить воркер: source -> pipeline -> outbox -> publisher (без HTTP-сервера)."""
    try:
        settings = ServiceSettings()
        if source is not None:
            settings = settings.model_copy(update={"source": source})
        counters = run_source(settings, stream, once=once)
    except (MarketScreenerError, NotImplementedError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"processed={counters.lines} items={counters.items} published={counters.published} "
        f"duplicates={counters.duplicates} no_signal={counters.no_signal} "
        f"pending={counters.pending}"
    )


@fixtures_app.command("make-raw")
def fixtures_make_raw(
    out: Annotated[Path, typer.Option(help="Output directory.")] = _DEFAULT_RAW_FIXTURES_DIR,
    seed: Annotated[int | None, typer.Option(help="Override the generator seed.")] = None,
) -> None:
    """Сгенерировать синтетические сырые минутки с каталогом дефектов и режимами."""
    config = SyntheticConfig() if seed is None else SyntheticConfig(seed=seed)
    dataset = generate(config)
    for path in write_fixtures(dataset, out):
        typer.echo(f"wrote {path}")
    readme = out.parent / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        if DEFECTS_BEGIN not in text or DEFECTS_END not in text:
            typer.echo(f"skipped {readme}: defect markers not found", err=True)
            return
        updated = replace_defect_block(text, render_defect_table(dataset.defects))
        readme.write_text(updated, encoding="utf-8", newline="\n")
        typer.echo(f"updated {readme}")


ArtifactsDirOption = Annotated[
    Path | None,
    typer.Option("--artifacts-dir", help="Artifacts directory (default: MS_ARTIFACTS_DIR)."),
]


def _resolve_artifacts_dir(value: Path | None) -> Path:
    return ServiceSettings().artifacts_dir if value is None else value


def _fail(exc: MarketScreenerError) -> typer.Exit:
    typer.echo(str(exc), err=True)
    return typer.Exit(code=1)


def _parse_probs(text: str) -> tuple[float, float, float]:
    try:
        parts = [float(p) for p in text.split(",")]
    except ValueError as exc:
        msg = f"invalid --probs {text!r}: expected three comma-separated numbers"
        raise ArtifactError(msg) from exc
    if len(parts) != len(DEFAULT_PROBS):
        msg = f"invalid --probs {text!r}: expected three comma-separated numbers"
        raise ArtifactError(msg)
    return parts[0], parts[1], parts[2]


@models_app.command("make-dummy")
def models_make_dummy(
    artifacts_dir: ArtifactsDirOption = None,
    probs: Annotated[str, typer.Option(help="Class probabilities for -1,0,1.")] = "0.25,0.5,0.25",
    created_at: Annotated[
        dt.datetime | None, typer.Option(help="Creation time (UTC); default now.")
    ] = None,
    activate: Annotated[bool, typer.Option(help="Activate the new version.")] = False,
) -> None:
    """Создать заглушечный артефакт direction_state/1m и вывести путь к нему."""
    root = _resolve_artifacts_dir(artifacts_dir)
    try:
        stamp = created_at
        if stamp is not None:
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=dt.UTC)
            stamp = stamp.astimezone(dt.UTC)
        path = make_dummy_artifact(root, probs=_parse_probs(probs), created_at=stamp)
        if activate:
            Registry(root).activate("direction_state/1m", path.name)
    except (MarketScreenerError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(str(path))


@models_app.command("verify")
def models_verify(path: Annotated[Path, typer.Argument(help="Artifact directory.")]) -> None:
    """Проверить целостность артефакта и совместимость с контрактом."""
    try:
        manifest = verify_artifact(path)
        check_contract(manifest)
    except MarketScreenerError as exc:
        typer.echo(f"FAIL {reason_for_model_error(exc).value}: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"OK {manifest.version}")


@models_app.command("activate")
def models_activate(
    key: Annotated[str, typer.Argument(help="<task>/<timeframe>.")],
    version: Annotated[str, typer.Argument(help="Version to activate.")],
    artifacts_dir: ArtifactsDirOption = None,
) -> None:
    """Сделать проверенную версию активной."""
    try:
        active = Registry(_resolve_artifacts_dir(artifacts_dir)).activate(key, version)
    except MarketScreenerError as exc:
        raise _fail(exc) from exc
    typer.echo(f"active {key}: {active}")


@models_app.command("rollback")
def models_rollback(
    key: Annotated[str, typer.Argument(help="<task>/<timeframe>.")],
    artifacts_dir: ArtifactsDirOption = None,
) -> None:
    """Откатиться на предыдущую версию."""
    try:
        active = Registry(_resolve_artifacts_dir(artifacts_dir)).rollback(key)
    except MarketScreenerError as exc:
        raise _fail(exc) from exc
    typer.echo(f"active {key}: {active}")


@models_app.command("list")
def models_list(
    key: Annotated[str | None, typer.Argument(help="<task>/<timeframe>.")] = None,
    artifacts_dir: ArtifactsDirOption = None,
) -> None:
    """Вывести список версий; ``*`` отмечает активную."""
    try:
        records = Registry(_resolve_artifacts_dir(artifacts_dir)).list_versions(key)
    except MarketScreenerError as exc:
        raise _fail(exc) from exc
    for record in records:
        typer.echo(f"{'*' if record.active else ' '} {record.key} {record.version}")


@models_app.command("package")
def models_package(
    key: Annotated[str, typer.Argument(help="<task>/<timeframe>.")],
    version: Annotated[str, typer.Argument(help="Version to package.")],
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Output directory.")] = Path("dist"),
    artifacts_dir: ArtifactsDirOption = None,
) -> None:
    """Собрать <version>.tar.gz и <version>.tar.gz.sha256 (детерминированно)."""
    try:
        archive = package_artifact(_resolve_artifacts_dir(artifacts_dir), key, version, out_dir)
    except MarketScreenerError as exc:
        raise _fail(exc) from exc
    typer.echo(str(archive))


@models_app.command("install")
def models_install(
    archive: Annotated[Path, typer.Argument(help="Package; <archive>.sha256 must sit next to it.")],
    activate: Annotated[bool, typer.Option("--activate/--no-activate")] = True,
    artifacts_dir: ArtifactsDirOption = None,
) -> None:
    """Проверить хеши и установить упакованную версию в каталог артефактов."""
    try:
        key, version = install_package(
            archive, _resolve_artifacts_dir(artifacts_dir), activate=activate
        )
    except MarketScreenerError as exc:
        raise _fail(exc) from exc
    typer.echo(f"installed {key} {version}{' (active)' if activate else ''}")


RawDirOption = Annotated[Path, typer.Option("--raw-dir", help="Directory with raw CSV files.")]


@data_app.command("manifest")
def data_manifest(
    raw_dir: RawDirOption = _DEFAULT_RAW_DIR,
    out: Annotated[Path, typer.Option(help="Manifest path.")] = _DEFAULT_DATASET_MANIFEST,
    source: Annotated[
        Literal["static_csv", "api"], typer.Option(help="Data source kind.")
    ] = "static_csv",
    allow_schema_diff: Annotated[
        bool, typer.Option("--allow-schema-diff", help="Write even if the schema diff is critical.")
    ] = False,
) -> None:
    """Собрать манифест сырых CSV-файлов; исходные данные не изменяются."""
    try:
        manifest = build_manifest(raw_dir, source=source)
        diff = manifest.schema_diff
        if diff.critical and not allow_schema_diff:
            for message in diff.messages:
                typer.echo(message, err=True)
            raise typer.Exit(code=_EXIT_CRITICAL_SCHEMA)
        written = write_manifest(manifest, out, raw_dir=raw_dir)
    except DataValidationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for message in diff.messages:
        typer.echo(message, err=True)
    if written:
        rows = sum(f.rows for f in manifest.files)
        typer.echo(f"OK {len(manifest.files)} files {rows} rows -> {out}")
    else:
        typer.echo("UNCHANGED")


@data_app.command("verify")
def data_verify(
    raw_dir: RawDirOption = _DEFAULT_RAW_DIR,
    manifest: Annotated[Path, typer.Option(help="Manifest path.")] = _DEFAULT_DATASET_MANIFEST,
) -> None:
    """Завершиться с кодом 1 при расхождении сырых файлов с манифестом."""
    try:
        verify_raw_unchanged(manifest, raw_dir)
    except DataValidationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo("OK")


@data_app.command("lock")
def data_lock(raw_dir: RawDirOption = _DEFAULT_RAW_DIR) -> None:
    """Перевести каталог с сырыми данными и его файлы в режим только для чтения."""
    try:
        lock_raw_dir(raw_dir)
    except DataValidationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"locked {raw_dir}")


@data_app.command("verify-shipped")
def data_verify_shipped(
    raw_dir: RawDirOption = _DEFAULT_RAW_DIR,
    sums: Annotated[
        Path, typer.Option("--sums", help="Customer sha256sums file (`shasum -a 256` format).")
    ] = _DEFAULT_SHIPPED_SUMS,
) -> None:
    """Завершиться с кодом 1 при отличии или отсутствии файлов из SHA-256-списка заказчика."""
    try:
        report = verify_shipped(raw_dir, sums)
    except DataValidationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for label, names in (
        ("mismatch", report.mismatched),
        ("missing", report.missing),
        ("unlisted", report.extra),
    ):
        for name in names[:_MAX_SHIPPED_LINES]:
            typer.echo(f"{label}: {name}", err=True)
    if not report.passed:
        typer.echo(
            f"FAILED {report.ok}/{report.checked} OK, {len(report.mismatched)} mismatched, "
            f"{len(report.missing)} missing, {len(report.extra)} unlisted",
            err=True,
        )
        raise typer.Exit(code=1)
    typer.echo(f"{report.ok} OK")


@data_app.command("audit")
def data_audit(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    raw_dir: RawDirOption = _DEFAULT_RAW_DIR,
    manifest: Annotated[
        Path | None,
        typer.Option(help=f"Dataset manifest to verify (default {_DEFAULT_DATASET_MANIFEST})."),
    ] = None,
    out_json: Annotated[Path, typer.Option(help="audit.json path.")] = _DEFAULT_AUDIT_JSON,
    report: Annotated[Path, typer.Option(help="Markdown report path.")] = _DEFAULT_AUDIT_REPORT,
    figures_dir: Annotated[
        Path, typer.Option(help="Directory for report figures.")
    ] = _DEFAULT_AUDIT_FIGURES,
    no_figures: Annotated[bool, typer.Option("--no-figures", help="Skip figures.")] = False,
    allow_schema_diff: Annotated[
        bool, typer.Option("--allow-schema-diff", help="Write even if the schema diff is critical.")
    ] = False,
) -> None:
    """Аудит сырых данных (audit.json и отчёт в Markdown); сырые данные не изменяются."""
    manifest_path = manifest
    if manifest_path is None and _DEFAULT_DATASET_MANIFEST.is_file():
        manifest_path = _DEFAULT_DATASET_MANIFEST
    elif manifest_path is None:
        typer.echo(
            f"warning: manifest {_DEFAULT_DATASET_MANIFEST} not found, raw data not verified",
            err=True,
        )
    try:
        for output in (out_json, report, figures_dir):
            ensure_not_in_raw(output, raw_dir)
        audit, frame = run_audit_with_frame(raw_dir, manifest_path=manifest_path)
        if audit.schema_audit.critical and not allow_schema_diff:
            for message in audit.schema_audit.messages:
                typer.echo(message, err=True)
            raise typer.Exit(code=_EXIT_CRITICAL_SCHEMA)
        links = (
            None
            if no_figures
            else make_figures(audit, frame, figures_dir, report_dir=report.parent)
        )
        write_audit_json(audit, out_json, raw_dir=raw_dir)
        write_report(audit, report, raw_dir=raw_dir, figures=links)
    except DataValidationError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    for message in audit.schema_audit.messages:
        typer.echo(message, err=True)
    rows = sum(s.rows for s in audit.symbols.values())
    typer.echo(f"OK {len(audit.symbols)} symbols {rows} rows -> {out_json}, {report}")


@data_app.command("clean")
def data_clean(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    raw_dir: RawDirOption = _DEFAULT_RAW_DIR,
    manifest: Annotated[
        Path | None,
        typer.Option(help=f"Dataset manifest to verify (default {_DEFAULT_DATASET_MANIFEST})."),
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Clean parquet directory.")] = _DEFAULT_CLEAN_DIR,
    derived_manifest: Annotated[
        Path, typer.Option(help="Derived manifest path.")
    ] = _DEFAULT_CLEAN_MANIFEST,
    stale_min_run: Annotated[
        int, typer.Option(min=3, help="Minutes of identical bars that make a stale run.")
    ] = CleanConfig().stale_min_run,
    outlier_k: Annotated[
        float, typer.Option(min=0.0, help="Outlier threshold in robust sigmas.")
    ] = CleanConfig().outlier_k,
    allow_schema_diff: Annotated[
        bool, typer.Option("--allow-schema-diff", help="Clean even if the schema diff is critical.")
    ] = False,
) -> None:
    """Собрать clean-v1 (MarketBars + segment_id + флаги) из сырых данных без их изменения."""
    manifest_path = manifest
    if manifest_path is None and _DEFAULT_DATASET_MANIFEST.is_file():
        manifest_path = _DEFAULT_DATASET_MANIFEST
    elif manifest_path is None:
        typer.echo(
            f"warning: manifest {_DEFAULT_DATASET_MANIFEST} not found, raw data not verified",
            err=True,
        )
    try:
        built = build_clean(
            raw_dir,
            out_dir=out_dir,
            manifest_out=derived_manifest,
            config=CleanConfig(stale_min_run=stale_min_run, outlier_k=outlier_k),
            dataset_manifest=manifest_path,
            allow_schema_diff=allow_schema_diff,
        )
    except CriticalSchemaError as exc:
        for message in exc.messages:
            typer.echo(message, err=True)
        raise typer.Exit(code=_EXIT_CRITICAL_SCHEMA) from exc
    except (DataValidationError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    details = built.manifest.details
    excluded = sum(built.manifest.excluded.values())
    state = "written" if built.manifest_written else "unchanged"
    typer.echo(
        f"OK {len(built.cleaned.bars)} symbols {details['kept_rows']} rows kept, "
        f"{excluded} excluded -> {out_dir}, manifest {derived_manifest} ({state})"
    )


@data_app.command("universe")
def data_universe(  # noqa: PLR0913, PLR0917  # по одной CLI-опции на параметр
    clean_dir: Annotated[Path, typer.Option(help="Clean parquet directory.")] = _DEFAULT_CLEAN_DIR,
    clean_manifest: Annotated[
        Path, typer.Option(help="Derived clean manifest (checked before reading).")
    ] = _DEFAULT_CLEAN_MANIFEST,
    split_config: Annotated[
        Path, typer.Option(help="Split config with absolute train_end and val_end.")
    ] = _DEFAULT_SPLIT_CONFIG,
    out: Annotated[Path, typer.Option(help="Universe manifest path.")] = _DEFAULT_UNIVERSE,
    train_start: Annotated[
        dt.datetime | None,
        typer.Option(help="UTC start of train (default: first UTC day present in clean)."),
    ] = None,
    min_days: Annotated[
        int, typer.Option(min=1, help="Minimum UTC days with data inside train.")
    ] = DEFAULT_MIN_DAYS,
    max_zero_volume_share: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Maximum share of zero-volume minutes.")
    ] = DEFAULT_MAX_ZERO_VOLUME_SHARE,
) -> None:
    """Отобрать юниверс только по train-строкам и записать manifests/universe-v1.json."""
    try:
        split = load_config(split_config, SplitConfig)
        if split.train_end is None or split.val_end is None:
            msg = f"{split_config} must set absolute train_end and val_end"
            raise DataValidationError(msg)
        frames = read_clean(clean_dir, manifest=clean_manifest)
        if not frames:
            msg = f"no clean data in {clean_dir}"
            raise DataValidationError(msg)
        start = train_start
        if start is None:
            first = min(
                int(f["timestamp"].dt.as_unit("ms").astype("int64").min()) for f in frames.values()
            )
            start = dt.datetime.fromtimestamp(first // _MS_PER_DAY * _MS_PER_DAY / 1000, dt.UTC)
        universe = select_universe(
            frames,
            start if start.tzinfo else start.replace(tzinfo=dt.UTC),
            split.train_end,
            min_days=min_days,
            max_zero_volume_share=max_zero_volume_share,
            test_start=split.val_end,
            clean_manifest=clean_manifest,
        )
        write_universe(universe, out)
    except (MarketScreenerError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    counts = universe.counts
    typer.echo(
        f"OK universe {counts['included']} of {counts['instruments']} instruments "
        f"({counts['included_with_test_rows']} with test rows) -> {out}"
    )
