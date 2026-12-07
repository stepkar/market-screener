"""Repository layout invariants."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import ms_trend

RUNTIME_MODULES = (
    "ms_trend.labels",
    "ms_trend.decision",
    "ms_trend.service",
    "ms_trend.transport",
    "ms_trend.research",
    "ms_trend.train",
    "ms_trend.evaluate",
    "ms_trend.infer",
)

REMOVED_MODULES = (
    "ms_trend.labeling",
    "ms_trend.signal",
    "ms_trend.inference",
    "ms_trend.models.nn",
    "ms_trend.models.nn.architectures",
    "ms_trend.models.ensemble",
    "ms_trend.models.gbm",
    "ms_trend.tuning",
    "ms_trend.tracking",
)

FORBIDDEN_IMPORTS = frozenset({"torch", "optuna", "catboost", "xgboost", "mlflow", "onnxruntime"})


@pytest.mark.parametrize("module_name", RUNTIME_MODULES)
def test_runtime_modules_import(module_name: str) -> None:
    importlib.import_module(module_name)


@pytest.mark.parametrize("module_name", REMOVED_MODULES)
def test_removed_modules_are_not_importable(module_name: str) -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


def _forbidden_imports(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_IMPORTS:
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".", 1)[0]
            if root in FORBIDDEN_IMPORTS:
                found.append(node.module)
    return found


def test_runtime_packages_do_not_import_research_deps() -> None:
    package_root = Path(ms_trend.__file__).resolve().parent
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root)
        if relative.parts[0] == "research":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in _forbidden_imports(tree):
            offenders.append(f"{relative.as_posix()}: {name}")
    assert offenders == []
