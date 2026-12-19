"""check_lgbm_text: the one canonical form of a LightGBM text model, and why it is that strict.

LightGBM's own parser is lenient in places (a stray ``=objective`` line replaces a header value)
and aborts or crashes the process in others, so the check accepts only what ``model_to_string``
writes. The tests pin that form against real models, break it in every way the review found and
more, and fuzz it in a subprocess: whatever the check accepts must load and predict in LightGBM.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pytest

from ms_trend.core.errors import ArtifactError
from ms_trend.models.gbm import LgbmDirection
from ms_trend.models.lgbm_text import check_lgbm_text, trees_part

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

ROOT = Path(__file__).resolve().parents[3]
NAMES = tuple(f"f{i}" for i in range(6))
Array = np.ndarray[Any, Any]
HEADER_KEYS = [
    "version",
    "num_class",
    "num_tree_per_iteration",
    "label_index",
    "max_feature_idx",
    "objective",
    "feature_names",
    "feature_infos",
    "tree_sizes",
]
TREE_KEYS = [
    "num_leaves",
    "num_cat",
    "split_feature",
    "split_gain",
    "threshold",
    "decision_type",
    "left_child",
    "right_child",
    "leaf_value",
    "leaf_weight",
    "leaf_count",
    "internal_value",
    "internal_weight",
    "internal_count",
    "is_linear",
    "shrinkage",
]
CRAFTED_TREE: dict[str, str | None] = {  # a 4-leaf tree over the 6 features
    "num_leaves": "4",
    "split_feature": "0 1 2",
    "split_gain": "1 1 1",
    "threshold": "0 0 0",
    "decision_type": "2 2 2",
    "left_child": "1 2 -3",
    "right_child": "-1 -2 -4",
    "leaf_value": "0 0 0 0",
    "leaf_weight": "1 1 1 1",
    "leaf_count": "1 1 1 1",
    "internal_value": "0 0 0",
    "internal_weight": "1 1 1",
    "internal_count": "1 1 1",
}


def _train(x: Array, y: Array, **params: Any) -> LgbmDirection:
    settings = {"num_leaves": 7, "n_estimators": 4, "learning_rate": 0.3, "seed": 5}
    settings.update(num_threads=1, **params)
    return LgbmDirection(settings, NAMES).fit(x, y)


@pytest.fixture(scope="module")
def reference(make_xy: Callable[..., tuple[Array, Array]]) -> str:
    """The text of a small real model: 12 trees (4 iterations), 6 features."""
    x, y = make_xy(1200, 5)
    return _train(x, y).to_bytes().decode("ascii")


# ------------------------------------------------------------------ editing helpers


def _blocks(text: str) -> tuple[str, list[str], str]:
    """The header (without its blank line), the tree blocks, the tail from ``end of trees``."""
    head, _, rest = text.partition("\n\nTree=0\n")
    sizes = [int(s) for s in head.partition("tree_sizes=")[2].partition("\n")[0].split(" ")]
    body, blocks = f"Tree=0\n{rest}", []
    for size in sizes:
        blocks.append(body[:size])
        body = body[size:]
    return head, blocks, body


def _assemble(head: str, blocks: list[str], tail: str) -> bytes:
    """Header, blocks and tail as bytes, with ``tree_sizes`` set to the block lengths."""
    old = head.partition("tree_sizes=")[2].partition("\n")[0]
    sizes = " ".join(str(len(block)) for block in blocks)
    return f"{head.replace(old, sizes, 1)}\n\n{''.join(blocks)}{tail}".encode()


def _edit_tree(text: str, index: int, change: Callable[[list[str]], list[str]]) -> bytes:
    """``text`` with the lines of tree ``index`` changed by ``change``; the sizes stay exact."""
    head, blocks, tail = _blocks(text)
    blocks[index] = "\n".join(change(blocks[index].rstrip("\n").split("\n"))) + "\n\n\n"
    return _assemble(head, blocks, tail)


def _set_values(text: str, index: int, changes: Mapping[str, str | None]) -> bytes:
    """Tree ``index`` with the value of some keys replaced (``None`` drops the line)."""

    def change(lines: list[str]) -> list[str]:
        pairs = [line.partition("=")[::2] for line in lines]
        return [f"{k}={changes.get(k, v)}" for k, v in pairs if changes.get(k, v) is not None]

    return _edit_tree(text, index, change)


def _tokens(text: str, key: str) -> list[str]:
    """The space-separated tokens of ``key`` in tree 0."""
    lines = _blocks(text)[1][0].rstrip("\n").split("\n")
    return dict(line.partition("=")[::2] for line in lines)[key].split(" ")


def _first_is(text: str, key: str, value: str) -> dict[str, str | None]:
    """``{key: tokens}`` of tree 0 with the first token replaced by ``value``."""
    return {key: " ".join([value, *_tokens(text, key)[1:]])}


def _sub(text: str, old: str, new: str) -> bytes:
    assert old in text, old
    return text.replace(old, new, 1).encode()


def _swap_sizes(text: str) -> bytes:
    """``text`` with the sizes of its first two trees swapped, so the blocks are cut wrongly."""
    head = text.partition("\n\nTree=0\n")[0]
    sizes = head.partition("tree_sizes=")[2].partition("\n")[0].split(" ")
    assert sizes[0] != sizes[1]
    return _sub(text, " ".join(sizes), " ".join([sizes[1], sizes[0], *sizes[2:]]))


def _foreign_model(**params: Any) -> bytes:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6)).astype(np.float32)
    y = rng.integers(0, params.get("num_class", 2), size=300)
    settings = {"verbosity": -1, "num_leaves": 7, "num_threads": 1, **params}
    data = lgb.Dataset(x, label=y, feature_name=list(NAMES))
    return lgb.train(settings, data, num_boost_round=3).model_to_string().encode()


# ------------------------------------------------------------------ the form, pinned to LightGBM


def test_the_reference_is_the_form_lightgbm_writes(reference: str) -> None:
    head, blocks, tail = _blocks(reference)
    assert re.fullmatch(r"[\x20-\x7e\n]*", reference)  # printable ASCII and LF only
    lines = head.split("\n")
    assert lines[0] == "tree"
    assert [line.partition("=")[0] for line in lines[1:]] == HEADER_KEYS
    assert len(blocks) == 12
    for index, block in enumerate(blocks):
        keys = [line.partition("=")[0] for line in block.rstrip("\n").split("\n")]
        assert keys == ["Tree", *TREE_KEYS]
        assert block.startswith(f"Tree={index}\n")
        assert block.endswith("\n\n\n")
    assert tail.startswith("end of trees\n\nfeature_importances:\n")
    assert tail.endswith("\nend of parameters\n\npandas_categorical:null\n")
    assert int(_tokens(reference, "num_leaves")[0]) >= 4  # the tree mutations need a real tree


def test_trees_part_ends_with_end_of_trees(reference: str) -> None:
    part = trees_part(reference.encode())
    assert part.endswith(b"\nend of trees\n")
    assert b"parameters" not in part
    assert reference.encode().startswith(part)


# ------------------------------------------------------------------ real models of every shape


def _with_constant_column(x: Array) -> Array:
    constant = x.copy()
    constant[:, 2] = 1.5
    return constant


def _fit_with_eval_set(x: Array, y: Array) -> LgbmDirection:
    params = {"num_leaves": 7, "n_estimators": 60, "early_stopping_rounds": 5, "seed": 5}
    model = LgbmDirection({**params, "num_threads": 1}, NAMES)
    return model.fit(x[:1000], y[:1000], eval_set=(x[1000:], y[1000:]))


VARIANTS: dict[str, Callable[[Array, Array], LgbmDirection]] = {
    "default": _train,
    "bagging_and_feature_fraction": lambda x, y: _train(
        x, y, bagging_fraction=0.7, bagging_freq=1, feature_fraction=0.7
    ),
    "extra_trees_and_regularisation": lambda x, y: _train(
        x,
        y,
        extra_trees=True,
        lambda_l1=0.5,
        lambda_l2=1.0,
        max_depth=3,
        path_smooth=1.0,
        max_delta_step=1.0,
        min_data_in_leaf=5,
    ),
    "single_leaf_trees_after_the_first_iteration": lambda x, y: _train(
        x, y, n_estimators=50, min_gain_to_split=3.0
    ),
    "constant_features_all_single_leaf": lambda x, y: _train(np.zeros_like(x), y, n_estimators=2),
    "one_constant_column": lambda x, y: _train(_with_constant_column(x), y),
    "many_leaves": lambda x, y: _train(x, y, num_leaves=63, n_estimators=5),
    "small_bins": lambda x, y: _train(x, y, max_bin=8, min_data_in_bin=20),
    "with_eval_set": _fit_with_eval_set,
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_real_models_of_every_shape_are_accepted(
    name: str, make_xy: Callable[..., tuple[Array, Array]]
) -> None:
    model = VARIANTS[name](*make_xy(1500, 3))
    data = model.to_bytes()
    assert check_lgbm_text(data) == NAMES
    restored = LgbmDirection.from_bytes(data)
    assert restored.to_bytes() == data
    probe = np.random.default_rng(0).normal(size=(5, 6)).astype(np.float32)
    assert np.array_equal(restored.predict_proba(probe), model.predict_proba(probe))
    text = data.decode("ascii")
    single = [i for i, block in enumerate(_blocks(text)[1]) if "num_leaves=1\n" in block]
    if name == "single_leaf_trees_after_the_first_iteration":
        assert any(i >= 3 for i in single)  # LightGBM keeps single-leaf trees of later iterations
    if name == "constant_features_all_single_leaf":
        assert len(single) == model.best_iteration_ * 3
        assert "feature_importances:\n\nparameters:\n" in text  # an empty importance list
        assert "feature_infos=none none none none none none\n" in text
    if name == "one_constant_column":
        assert "none" in text.partition("feature_infos=")[2].partition("\n")[0].split(" ")


def test_a_single_leaf_tree_has_the_same_keys_with_empty_arrays(
    make_xy: Callable[..., tuple[Array, Array]],
) -> None:
    """LightGBM writes no shorter form for ``num_leaves=1``: every key, the arrays empty."""
    text = VARIANTS["constant_features_all_single_leaf"](*make_xy(1500, 3)).to_bytes().decode()
    _, blocks, _ = _blocks(text)
    assert len(blocks) == 3  # one iteration: the first one is kept even if it cannot split
    for block in blocks:
        pairs = [line.partition("=")[::2] for line in block.rstrip("\n").split("\n")]
        fields = dict(pairs)
        assert [key for key, _ in pairs] == ["Tree", *TREE_KEYS]
        assert fields["num_leaves"] == "1"
        empty = [
            *TREE_KEYS[2:8],
            "leaf_weight",
            "internal_value",
            "internal_weight",
            "internal_count",
        ]
        assert all(fields[key] == "" for key in empty)
        assert len(fields["leaf_value"].split(" ")) == len(fields["leaf_count"].split(" ")) == 1


def test_a_hand_made_tree_of_the_same_form_is_accepted(reference: str) -> None:
    assert check_lgbm_text(_set_values(reference, 0, CRAFTED_TREE)) == NAMES


# ------------------------------------------------------------------ every way to break it

MALFORMED = [
    # text and framing
    "empty",
    "words",
    "not_tree_first_line",
    "carriage_return",
    "nul_in_header",
    "tab_in_header",
    "non_ascii_header",
    "non_ascii_tree",
    "non_ascii_tail",
    # header
    "objective_line_before_tree_sizes",
    "empty_key_in_header",
    "duplicate_header_key",
    "extra_header_key",
    "missing_header_key",
    "reordered_header",
    "tree_line_in_header",
    "thirty_extra_header_lines",
    "header_line_without_equals",
    "header_line_with_two_equals",
    "empty_header_value",
    "blank_line_in_header",
    "old_version",
    "num_class_two",
    "label_index_one",
    "binary_objective",
    "four_classes",
    "one_vs_all",
    "bad_feature_name",
    "duplicate_feature_names",
    "bad_character_in_feature_name",
    "max_feature_idx",
    "feature_infos_count",
    "feature_infos_token",
    "tree_sizes_extra",
    "tree_sizes_swapped",
    "tree_sizes_zero",
    "tree_sizes_text",
    # trees
    "tree_extra_key",
    "tree_duplicate_key",
    "tree_empty_key",
    "tree_missing_key",
    "tree_reordered_keys",
    "tree_thirty_extra_lines",
    "tree_wrong_index",
    "cut_in_a_tree",
    "cut_in_half",
    "no_trees",
    "short_leaf_values",
    "garbled_token",
    "double_space",
    "exponent_without_digits",
    "inf_token",
    "nan_token",
    "token_too_long",
    "empty_array",
    "single_leaf_with_arrays",
    "feature_out_of_range",
    "categorical_split",
    "decision_type_out_of_range",
    "categories_declared",
    "linear_tree",
    "zero_leaves",
    "too_many_leaves",
    "child_out_of_range",
    "node_used_twice",
    "unreachable_cycle",
    # tail
    "no_trailer",
    "no_importance_list",
    "importance_of_unknown_feature",
    "importance_twice",
    "importance_count_text",
    "no_blank_line_before_parameters",
    "no_parameters_block",
    "no_end_of_parameters",
    "parameter_key_twice",
    "parameter_line_malformed",
    "parameter_empty_key",
    "nothing_after_end_of_trees",
    "pandas_categorical_list",
    "garbage_after_pandas_categorical",
    "text_after_the_tail",
    "no_final_newline",
]


def _cases(text: str) -> dict[str, tuple[bytes, str]]:
    """Every malformation: the bytes and a pattern of the ``ArtifactError`` message."""
    importance = re.search(r"feature_importances:\n(f\d)=(\d+)\n", text)
    assert importance is not None
    section, name = importance.group(0), importance.group(1)

    def sub(old: str, new: str) -> bytes:
        return _sub(text, old, new)

    def tree(changes: Mapping[str, str | None]) -> bytes:
        return _set_values(text, 0, changes)

    def first(key: str, value: str) -> bytes:
        return tree(_first_is(text, key, value))

    header, charset, tree0 = (
        "the header must be exactly the lines",
        "other than printable ASCII",
        "Tree=0 must be exactly the lines",
    )
    thirty_header = "\n".join(f"k{i}=v" for i in range(30))
    tails = "the tail must end with"
    return {
        "empty": (b"", "not a LightGBM text model"),
        "words": (b"hello", "not a LightGBM text model"),
        "not_tree_first_line": (b"hello\n\nworld", "not a LightGBM text model"),
        "carriage_return": (sub("\n", "\r\n"), charset),
        "nul_in_header": (sub("version=v4", "version=v4\x00"), charset),
        "tab_in_header": (sub("f0 f1", "f0\tf1"), charset),
        "non_ascii_header": (sub("f0 f1", "\u00e9 f1"), charset),
        "non_ascii_tree": (sub("shrinkage=0.3\n", "shrinkage=\u00e90\n"), charset),
        "non_ascii_tail": (
            sub("pandas_categorical:null\n", "pandas_categorical:null\xff\n"),
            charset,
        ),
        "objective_line_before_tree_sizes": (
            sub("\ntree_sizes=", "\n=objective\ntree_sizes="),
            header,
        ),
        "empty_key_in_header": (sub("label_index=0", "=0"), header),
        "duplicate_header_key": (sub("version=v4\n", "version=v4\nversion=v4\n"), header),
        "extra_header_key": (sub("\ntree_sizes=", "\nextra=1\ntree_sizes="), header),
        "missing_header_key": (sub("label_index=0\n", ""), header),
        "reordered_header": (sub("version=v4\nnum_class=3\n", "num_class=3\nversion=v4\n"), header),
        "tree_line_in_header": (sub("\ntree_sizes=", "\nTree=5\ntree_sizes="), header),
        "thirty_extra_header_lines": (
            sub("\ntree_sizes=", f"\n{thirty_header}\ntree_sizes="),
            header,
        ),
        "header_line_without_equals": (sub("label_index=0", "label_index"), header),
        "header_line_with_two_equals": (sub("version=v4", "version=v4=v4"), header),
        "empty_header_value": (sub("version=v4", "version="), "unsupported version or objective"),
        "blank_line_in_header": (sub("num_class=3\n", "\nnum_class=3\n"), header),
        "old_version": (sub("version=v4", "version=v3"), "unsupported version or objective"),
        "num_class_two": (sub("num_class=3\n", "num_class=2\n"), "num_class and num_tree"),
        "label_index_one": (sub("label_index=0", "label_index=1"), "label_index 0"),
        "binary_objective": (
            _foreign_model(objective="binary"),
            "unsupported version or objective",
        ),
        "four_classes": (
            _foreign_model(objective="multiclass", num_class=4),
            "unsupported version or objective",
        ),
        "one_vs_all": (
            _foreign_model(objective="multiclassova", num_class=3),
            "unsupported version or objective",
        ),
        "bad_feature_name": (sub("f0 f1", "f=0 f1"), header),
        "duplicate_feature_names": (sub("f0 f1", "f0 f0"), "invalid feature names"),
        "bad_character_in_feature_name": (sub("f0 f1", "f$0 f1"), "invalid feature names"),
        "max_feature_idx": (sub("max_feature_idx=5", "max_feature_idx=6"), "max_feature_idx"),
        "feature_infos_count": (
            sub("feature_infos=", "feature_infos=[0:1] "),
            "feature_infos must hold 6 numbers, not 7",
        ),
        "feature_infos_token": (
            sub("feature_infos=[", "feature_infos=[x"),
            "feature_infos must hold plain numbers",
        ),
        "tree_sizes_extra": (sub("tree_sizes=", "tree_sizes=1 "), "tree_sizes must list"),
        "tree_sizes_swapped": (_swap_sizes(text), "not delimited as LightGBM writes it"),
        "tree_sizes_zero": (sub("tree_sizes=", "tree_sizes=0 "), "tree_sizes must list"),
        "tree_sizes_text": (
            sub("tree_sizes=", "tree_sizes=x"),
            "tree_sizes must hold plain numbers",
        ),
        "tree_extra_key": (_edit_tree(text, 0, lambda ls: [*ls, "extra=1"]), tree0),
        "tree_duplicate_key": (_edit_tree(text, 0, lambda ls: [*ls[:3], ls[2], *ls[3:]]), tree0),
        "tree_empty_key": (_edit_tree(text, 0, lambda ls: [*ls[:3], "=1", *ls[3:]]), tree0),
        "tree_missing_key": (tree({"threshold": None}), tree0),
        "tree_reordered_keys": (
            _edit_tree(text, 0, lambda ls: [ls[0], ls[2], ls[1], *ls[3:]]),
            tree0,
        ),
        "tree_thirty_extra_lines": (
            _edit_tree(text, 0, lambda ls: [*ls, *thirty_header.split("\n")]),
            tree0,
        ),
        "tree_wrong_index": (sub("Tree=0\n", "Tree=7\n"), "not delimited as LightGBM writes it"),
        "cut_in_a_tree": (text[: text.index("Tree=2")].encode(), "ends inside a tree"),
        "cut_in_half": (text[: len(text) // 2].encode(), "ends inside a tree"),
        "no_trees": (text.partition("Tree=0")[0].encode(), "ends inside a tree"),
        "short_leaf_values": (
            tree({"leaf_value": " ".join(_tokens(text, "leaf_value")[:-1])}),
            r"leaf_value must hold \d+ numbers, not \d+",
        ),
        "garbled_token": (first("threshold", "abc"), "threshold must hold plain numbers"),
        "double_space": (
            tree({"split_gain": " ".join(_tokens(text, "split_gain")).replace(" ", "  ", 1)}),
            r"split_gain must hold \d+ numbers",
        ),
        "exponent_without_digits": (first("threshold", "1e"), "threshold must hold plain numbers"),
        "inf_token": (first("threshold", "inf"), "threshold must hold plain numbers"),
        "nan_token": (first("split_gain", "nan"), "split_gain must hold plain numbers"),
        "token_too_long": (first("threshold", "1" * 40), "threshold must hold plain numbers"),
        "empty_array": (tree({"threshold": ""}), r"threshold must hold \d+ numbers"),
        "single_leaf_with_arrays": (
            tree({"num_leaves": "1"}),
            r"split_feature must hold 0 numbers",
        ),
        "feature_out_of_range": (first("split_feature", "99"), "split_feature outside"),
        "categorical_split": (first("decision_type", "1"), "categorical splits"),
        "decision_type_out_of_range": (first("decision_type", "256"), "categorical splits"),
        "categories_declared": (tree({"num_cat": "1"}), "categorical and linear"),
        "linear_tree": (tree({"is_linear": "1"}), "categorical and linear"),
        "zero_leaves": (tree({"num_leaves": "0"}), "num_leaves must be an integer in 1"),
        "too_many_leaves": (tree({"num_leaves": "131073"}), "num_leaves must be an integer in 1"),
        "child_out_of_range": (first("left_child", "99"), "not a binary tree"),
        "node_used_twice": (
            tree({"right_child": " ".join(_tokens(text, "left_child"))}),
            "not a binary tree",
        ),
        "unreachable_cycle": (
            tree({**CRAFTED_TREE, "left_child": "-1 2 1", "right_child": "-2 -3 -4"}),
            "unreachable from the root",
        ),
        "no_trailer": (sub("end of trees\n", ""), "the trees are not followed by"),
        "no_importance_list": (sub("feature_importances:\n", ""), "the trees are not followed by"),
        "importance_of_unknown_feature": (
            sub(section, "feature_importances:\nzz=1\n"),
            "malformed feature importance",
        ),
        "importance_twice": (sub(section, f"{section}{name}=2\n"), "malformed feature importance"),
        "importance_count_text": (
            sub(section, f"feature_importances:\n{name}=many\n"),
            "malformed feature importance",
        ),
        "no_blank_line_before_parameters": (
            sub("\n\nparameters:\n", "\nparameters:\n"),
            "not LF-terminated",
        ),
        "no_parameters_block": (sub("\nparameters:\n", "\n"), tails),
        "no_end_of_parameters": (sub("end of parameters\n", ""), tails),
        "parameter_key_twice": (
            sub("[boosting: gbdt]\n", "[boosting: gbdt]\n[boosting: gbdt]\n"),
            "distinct",
        ),
        "parameter_line_malformed": (sub("[boosting: gbdt]\n", "[boosting gbdt]\n"), "distinct"),
        "parameter_empty_key": (sub("[boosting: gbdt]\n", "[: gbdt]\n"), "distinct"),
        "nothing_after_end_of_trees": (
            text[: text.index("end of trees\n") + 13].encode(),
            "the trees are not followed by",
        ),
        "pandas_categorical_list": (sub("pandas_categorical:null", "pandas_categorical:[]"), tails),
        "garbage_after_pandas_categorical": (
            sub("pandas_categorical:null\n", "pandas_categorical:null\njunk\n"),
            tails,
        ),
        "text_after_the_tail": ((text + "end of trees\n").encode(), tails),
        "no_final_newline": (text.rstrip("\n").encode(), tails),
    }


@pytest.fixture(scope="module")
def malformed(reference: str) -> dict[str, tuple[bytes, str]]:
    return _cases(reference)


def test_the_malformed_cases_are_all_listed(malformed: dict[str, tuple[bytes, str]]) -> None:
    assert sorted(malformed) == sorted(MALFORMED)
    assert len(set(MALFORMED)) == len(MALFORMED)


@pytest.mark.parametrize("name", MALFORMED)
def test_malformed_text_is_an_artifact_error_before_lightgbm_sees_it(
    name: str, malformed: dict[str, tuple[bytes, str]]
) -> None:
    data, match = malformed[name]
    with pytest.raises(ArtifactError, match=match):
        check_lgbm_text(data)
    with pytest.raises(ArtifactError, match=match):
        LgbmDirection.from_bytes(data)


def test_a_huge_numeric_token_is_refused_at_once(reference: str) -> None:
    """A token of 300 000 digits that ends in a letter must not keep a regex busy."""
    data = _set_values(reference, 0, _first_is(reference, "threshold", "1" * 300_000 + "x"))
    started = time.perf_counter()
    with pytest.raises(ArtifactError, match="threshold must hold plain numbers"):
        check_lgbm_text(data)
    assert time.perf_counter() - started < 2.0


# ------------------------------------------------------------------ fuzz: accepted means safe

FUZZ_SCRIPT = """
import json, sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
from ms_trend.core.errors import ArtifactError
from ms_trend.models.lgbm_text import check_lgbm_text

rows = np.array(json.loads(sys.argv[2]), dtype=np.float32)
counts = {"accepted": 0, "rejected": 0, "lightgbm_errors": 0}
for path in sorted(Path(sys.argv[1]).glob("*.txt")):
    data = path.read_bytes()
    try:
        check_lgbm_text(data)
    except ArtifactError:
        counts["rejected"] += 1
        continue
    counts["accepted"] += 1
    try:
        lgb.Booster(model_str=data.decode("utf-8")).predict(rows, num_threads=1)
    except (lgb.basic.LightGBMError, ValueError):
        counts["lightgbm_errors"] += 1
print(json.dumps(counts), flush=True)
"""
JUNK_LINES = [b"=x", b"x=", b"=", b"Tree=3", b"a=b=c", b"", b" ", b"\x00", b"end of trees"]
NUMBERS = [b"0", b"-1", b"1", b"99", b"1e300", b"-1e-300", b"9999999999", b"00", b"1e", b"0x10"]
TREE_ARRAYS = [k for k in TREE_KEYS if k not in {"num_leaves", "num_cat", "is_linear", "shrinkage"}]
ARRAY_LINE = re.compile(rb"^(?:" + b"|".join(k.encode() for k in TREE_ARRAYS) + rb")=.+$", re.M)


def _line_op(data: bytes, rng: random.Random) -> bytes:
    lines = data.split(b"\n")
    i, j = rng.randrange(len(lines)), rng.randrange(len(lines))
    kind = rng.choice(["drop", "duplicate", "insert", "swap"])
    if kind == "drop":
        del lines[i]
    elif kind == "duplicate":
        lines.insert(i, lines[i])
    elif kind == "insert":
        lines.insert(i, rng.choice(JUNK_LINES))
    else:
        lines[i], lines[j] = lines[j], lines[i]
    return b"\n".join(lines)


def _byte_op(data: bytes, rng: random.Random) -> bytes:
    if len(data) < 2:
        return data
    i = rng.randrange(len(data))
    if rng.random() < 0.3:
        return data[: rng.randrange(1, len(data))]  # truncated
    return data[:i] + bytes([rng.randrange(256)]) + data[i + 1 :]


def _digit_op(data: bytes, rng: random.Random) -> bytes:
    digits = [i for i, b in enumerate(data) if 48 <= b <= 57]
    if not digits:
        return data
    i = rng.choice(digits)
    return data[:i] + str(rng.randrange(10)).encode() + data[i + 1 :]


def _tokens_op(data: bytes, rng: random.Random) -> bytes:
    """Change or swap tokens of one tree array line (the value-level damage)."""
    lines = list(ARRAY_LINE.finditer(data))
    if not lines:
        return data
    line = rng.choice(lines)
    key, _, rest = line.group(0).partition(b"=")
    tokens = rest.split(b" ")
    k, j = rng.randrange(len(tokens)), rng.randrange(len(tokens))
    if rng.random() < 0.6:
        tokens[k] = rng.choice(NUMBERS)
    else:
        tokens[k], tokens[j] = tokens[j], tokens[k]
    return data[: line.start()] + key + b"=" + b" ".join(tokens) + data[line.end() :]


def _sizes_op(data: bytes, rng: random.Random) -> bytes:
    match = re.search(rb"tree_sizes=([0-9 ]+)", data)
    if match is None:
        return data
    sizes = match.group(1).split(b" ")
    k = rng.randrange(len(sizes))
    sizes[k] = str(max(0, int(sizes[k]) + rng.choice([-5, -1, 1, 5]))).encode()
    return data[: match.start(1)] + b" ".join(sizes) + data[match.end(1) :]


def _block_op(data: bytes, rng: random.Random) -> bytes:
    """Drop or repeat one whole tree block."""
    starts = [m.start() for m in re.finditer(rb"^Tree=\d+$", data, flags=re.M)]
    if len(starts) < 2:
        return data
    k = rng.randrange(len(starts) - 1)
    block = data[starts[k] : starts[k + 1]]
    return (
        data[: starts[k]] + (b"" if rng.random() < 0.5 else block + block) + data[starts[k + 1] :]
    )


MUTATIONS = [_line_op, _byte_op, _sizes_op, _block_op, *[_digit_op] * 3, *[_tokens_op] * 4]


def _fuzz_variants(reference: str, count: int) -> list[bytes]:
    """The reference, the review's PoC and ``count - 2`` damaged copies; the seed is fixed."""
    rng = random.Random(20_261_209)  # noqa: S311  # a reproducible fuzz, not cryptography
    original = reference.encode()
    poc = original.replace(b"\ntree_sizes=", b"\n=objective\ntree_sizes=", 1)
    variants = [original, poc]
    while len(variants) < count:
        data = original
        for _ in range(rng.choice([1, 1, 2, 3])):
            data = rng.choice(MUTATIONS)(data, rng)
        if data != original:
            variants.append(data)
    return variants


def test_whatever_the_check_accepts_loads_and_predicts_in_lightgbm(
    reference: str, tmp_path: Path
) -> None:
    variants = _fuzz_variants(reference, 280)
    for i, data in enumerate(variants):
        (tmp_path / f"{i:04d}.txt").write_bytes(data)
    probe = np.array(
        [[0.0] * 6, [1.0] * 6, [-1e30] * 6, [1e30] * 6, [1e-30, -1e-30, 0.5, -0.5, 2.0, -2.0]],
        dtype=np.float32,
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(  # noqa: S603  # fixed argv, no user input
        [sys.executable, "-c", FUZZ_SCRIPT, str(tmp_path), json.dumps(probe.tolist())],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    # a negative code is a signal (SIGSEGV, SIGABRT ...): LightGBM died on text the check accepted
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    counts = json.loads(proc.stdout.strip().splitlines()[-1])
    assert counts["accepted"] + counts["rejected"] == len(variants)
    assert counts["accepted"] >= 30  # the fuzz really reaches LightGBM with changed text ...
    assert counts["rejected"] >= 100  # ... and the check really rejects most of the damage
    # LightGBM may still refuse some accepted text with an exception (it knows its own parameter
    # names, which the check does not pin): the safe outcome. Only a signal above is a failure.
