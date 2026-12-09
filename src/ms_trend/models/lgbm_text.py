"""Canonical-form check of a LightGBM text model, run BEFORE LightGBM parses it.

LightGBM's text parser is lenient in some places and fatal in others: a stray ``=objective`` line
silently replaces a header value and the process dies with SIGSEGV, most format errors end in
``std::terminate`` (the whole process, not a Python exception), and a tree whose indices lie
outside the model is read out of bounds when it predicts. The artifact files are covered by
``SHA256SUMS``, so this matters only for a file somebody made on purpose; the check turns such a
file into an ``ArtifactError``.

Instead of "what LightGBM would still accept" it accepts exactly ONE form: what
``Booster.model_to_string`` writes for a 3-class ``multiclass`` model without categorical or
linear trees (format ``v4``, LightGBM 4.x).

* the text is printable ASCII and LF only (no CR, NUL, tab or non-ASCII);
* the header is ``tree`` and then the keys of ``_HEADER_KEYS``, each once, in this order, as
  ``key=value`` (no empty or repeated key, no ``Tree=`` line); ``tree_sizes`` is the byte length
  of every tree block;
* every tree block is ``Tree=i`` and then the keys of ``_TREE_KEYS``, each once, in this order
  (a single-leaf tree has the same keys with empty arrays), followed by two blank lines; array
  lengths, the numeric tokens, the feature indices and the shape of the tree (one binary tree
  rooted at node 0) are checked;
* after the last tree comes exactly ``end of trees``, the importance list, the ``parameters:``
  block of ``[key: value]`` lines, ``end of parameters`` and ``pandas_categorical:null``; nothing
  follows.

Numeric tokens are short plain decimals (no ``inf``/``nan``: LightGBM writes ``1e+300`` for an
infinite threshold) matched by regexes that cannot backtrack badly.
"""

from __future__ import annotations

import re
from typing import Final

from ms_trend.core.errors import ArtifactError, DataValidationError
from ms_trend.models.artifact import MODEL_FILES
from ms_trend.models.dataset import CLASSES, check_feature_names

FILE_NAME: Final = MODEL_FILES["lightgbm-text"]
_N_CLASSES: Final = len(CLASSES)
_PRINTABLE_LF: Final = bytes(range(0x20, 0x7F)) + b"\n"
_VERSION: Final = "v4"
_OBJECTIVE: Final = f"multiclass num_class:{_N_CLASSES}"
_HEADER_KEYS: Final = (
    "version",
    "num_class",
    "num_tree_per_iteration",
    "label_index",
    "max_feature_idx",
    "objective",
    "feature_names",
    "feature_infos",
    "tree_sizes",
)
_TREE_KEYS: Final = (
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
)
_TRAILER: Final = b"end of trees\n"
_AFTER_TREES: Final = "end of trees\n\nfeature_importances:\n"
_PARAMETERS_AT: Final = "\nparameters:\n"
_PARAMETERS_END: Final = "\nend of parameters\n"
_LAST_LINE: Final = "\npandas_categorical:null\n"
_BLOCK_END: Final = ["", "", ""]
_MAX_TOKEN: Final = 32
_MAX_INFO: Final = 2 * _MAX_TOKEN + 3
_MAX_FEATURES: Final = 100_000
_MAX_LEAVES: Final = 131_072
_MAX_DECISION_TYPE: Final = 255
_CATEGORICAL_BIT: Final = 1
_NUM_PATTERN: Final = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_NUM: Final = re.compile(_NUM_PATTERN)
_UINT: Final = re.compile(r"[0-9]{1,10}")
_SINT: Final = re.compile(r"-?[0-9]{1,10}")
_FEATURE_INFO: Final = re.compile(rf"none|\[{_NUM_PATTERN}:{_NUM_PATTERN}\]")
_PARAMETER: Final = re.compile(r"\[([a-z0-9_]+): [^\[\]]*\]")
_INTERNAL: Final = {
    "split_feature": _UINT,
    "split_gain": _NUM,
    "threshold": _NUM,
    "decision_type": _UINT,
    "left_child": _SINT,
    "right_child": _SINT,
    "internal_value": _NUM,
    "internal_weight": _NUM,
    "internal_count": _UINT,
}
_LEAF: Final = {"leaf_value": _NUM, "leaf_weight": _NUM, "leaf_count": _UINT}


def _fail(reason: str) -> ArtifactError:
    return ArtifactError(f"{FILE_NAME}: {reason}")


def _fields(lines: list[str], keys: tuple[str, ...], what: str) -> dict[str, str]:
    """``key=value`` lines of exactly ``keys`` in this order: no empty, repeated or extra key."""
    pairs = [line.partition("=") for line in lines]
    if [key for key, _, _ in pairs] != list(keys) or any(
        sep != "=" or "=" in value for _, sep, value in pairs
    ):
        raise _fail(f"{what} must be exactly the lines {', '.join(keys)} in this order")
    return {key: value for key, _, value in pairs}


def _tokens(
    value: str,
    pattern: re.Pattern[str],
    name: str,
    count: int | None = None,
    *,
    longest: int = _MAX_TOKEN,
) -> list[str]:
    """``value`` split on single spaces (as LightGBM does); every token must match ``pattern``."""
    parts = value.split(" ") if value else []
    if count is not None and len(parts) != count:
        raise _fail(f"{name} must hold {count} numbers, not {len(parts)}")
    if not all(len(part) <= longest and pattern.fullmatch(part) for part in parts):
        raise _fail(f"{name} must hold plain numbers separated by single spaces")
    return parts


def _check_shape(left: list[int], right: list[int], leaves: int) -> None:
    """The children must form one binary tree over ``leaves - 1`` internal nodes, root 0."""
    children = [*left, *right]
    internal = sorted(c for c in children if c >= 0)
    leaf = sorted(~c for c in children if c < 0)
    if internal != list(range(1, leaves - 1)) or leaf != list(range(leaves)):
        raise _fail("tree children are not a binary tree")
    reached, stack = 0, [0]  # every node but the root has exactly one parent: no node repeats
    while stack:
        node = stack.pop()
        reached += 1
        stack.extend(c for c in (left[node], right[node]) if c >= 0)
    if reached != leaves - 1:
        raise _fail("tree has internal nodes unreachable from the root")


def _check_tree(block: bytes, index: int, n_features: int) -> None:
    lines = block.decode("ascii").split("\n")
    if lines[0] != f"Tree={index}" or lines[-3:] != _BLOCK_END:
        raise _fail(f"Tree={index} is not delimited as LightGBM writes it")
    fields = _fields(lines[1:-3], _TREE_KEYS, f"Tree={index}")
    if fields["num_cat"] != "0" or fields["is_linear"] != "0":
        raise _fail(f"Tree={index}: categorical and linear trees are not supported")
    if (
        not _UINT.fullmatch(fields["num_leaves"])
        or not 1 <= int(fields["num_leaves"]) <= _MAX_LEAVES
    ):
        raise _fail(f"Tree={index}: num_leaves must be an integer in 1..{_MAX_LEAVES}")
    leaves = int(fields["num_leaves"])
    _tokens(fields["shrinkage"], _NUM, "shrinkage", 1)
    internal = {
        name: _tokens(fields[name], pattern, name, leaves - 1)
        for name, pattern in _INTERNAL.items()
    }
    for name, pattern in _LEAF.items():
        # LightGBM writes no leaf weights for a single-leaf tree
        _tokens(fields[name], pattern, name, 0 if name == "leaf_weight" and leaves == 1 else leaves)
    if not all(int(f) < n_features for f in internal["split_feature"]):
        raise _fail(f"Tree={index}: split_feature outside the {n_features} features")
    kinds = [int(k) for k in internal["decision_type"]]
    if any(k > _MAX_DECISION_TYPE or k & _CATEGORICAL_BIT for k in kinds):
        raise _fail(f"Tree={index}: categorical splits are not supported")
    if leaves > 1:
        left = [int(c) for c in internal["left_child"]]
        right = [int(c) for c in internal["right_child"]]
        _check_shape(left, right, leaves)


def _header(data: bytes) -> tuple[tuple[str, ...], list[int], int]:
    """Feature names, tree sizes and the offset of the first tree, from the checked header."""
    head_end = data.find(b"\n\n")
    if head_end < 0:
        raise _fail("not a LightGBM text model")
    lines = data[:head_end].decode("ascii").split("\n")
    if lines[0] != "tree":
        raise _fail("not a LightGBM text model")
    fields = _fields(lines[1:], _HEADER_KEYS, "the header")
    if fields["version"] != _VERSION or fields["objective"] != _OBJECTIVE:
        raise _fail(f"unsupported version or objective: {fields['version']}, {fields['objective']}")
    if (fields["num_class"], fields["num_tree_per_iteration"], fields["label_index"]) != (
        str(_N_CLASSES),
        str(_N_CLASSES),
        "0",
    ):
        raise _fail("num_class and num_tree_per_iteration must be 3 and label_index 0")
    try:
        names = check_feature_names(fields["feature_names"].split(" "))
    except DataValidationError as exc:
        raise _fail(f"invalid feature names: {exc}") from exc
    if len(names) > _MAX_FEATURES or fields["max_feature_idx"] != str(len(names) - 1):
        raise _fail("feature names do not match max_feature_idx")
    _tokens(fields["feature_infos"], _FEATURE_INFO, "feature_infos", len(names), longest=_MAX_INFO)
    sizes = [int(s) for s in _tokens(fields["tree_sizes"], _UINT, "tree_sizes")]
    if not sizes or len(sizes) % _N_CLASSES or min(sizes) < 1:
        raise _fail(f"tree_sizes must list a positive multiple of {_N_CLASSES} trees")
    return names, sizes, head_end + 2


def _check_importances(text: str, names: tuple[str, ...]) -> None:
    """``name=count`` lines, each ended by LF; every name a feature, once."""
    lines = text.split("\n")
    if lines[-1] != "":
        raise _fail("the feature importance list is not LF-terminated")
    seen: set[str] = set()
    for line in lines[:-1]:
        name, sep, count = line.partition("=")
        if sep != "=" or name not in names or name in seen or not _UINT.fullmatch(count):
            raise _fail(f"malformed feature importance line {line[:40]!r}")
        seen.add(name)


def _check_parameters(text: str) -> None:
    """``[key: value]`` lines, each ended by LF; no key twice."""
    lines = text.split("\n")
    matches = [_PARAMETER.fullmatch(line) for line in lines[:-1]]
    keys = [m.group(1) for m in matches if m is not None]
    if lines[-1] != "" or len(keys) != len(matches) or not keys or len(set(keys)) != len(keys):
        raise _fail("the parameters block is not a list of distinct [key: value] lines")


def _check_tail(tail: bytes, names: tuple[str, ...]) -> None:
    text = tail.decode("ascii")
    if not text.startswith(_AFTER_TREES):
        raise _fail("the trees are not followed by 'end of trees' and the importance list")
    importances, found, rest = text[len(_AFTER_TREES) :].partition(_PARAMETERS_AT)
    parameters, ended, last = rest.partition(_PARAMETERS_END)
    if not found or not ended or last != _LAST_LINE:
        raise _fail("the tail must end with the parameters block and 'pandas_categorical:null'")
    _check_importances(importances, names)
    _check_parameters(parameters)


def check_lgbm_text(data: bytes) -> tuple[str, ...]:
    """Feature names of a canonical 3-class multiclass LightGBM text model.

    Anything else is an ``ArtifactError``. Nothing of ``data`` is handed to LightGBM here: call
    this first, then build the booster.
    """
    if data.translate(None, _PRINTABLE_LF):
        raise _fail("the text holds bytes other than printable ASCII and LF")
    names, sizes, position = _header(data)
    for index, size in enumerate(sizes):
        block = data[position : position + size]
        if len(block) != size:
            raise _fail("the model text ends inside a tree")
        _check_tree(block, index, len(names))
        position += size
    _check_tail(data[position:], names)
    return names


def trees_part(data: bytes) -> bytes:
    """The header and the trees of a checked model, up to and including ``end of trees``.

    It leaves out the importance list and the parameters block, which carry the parameters the
    model was trained with (thread count, seeds, ...) but no tree.
    """
    return data[: data.index(_TRAILER) + len(_TRAILER)]
