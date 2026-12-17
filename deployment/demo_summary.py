"""Print what the mock receiver got (``make demo``); stdlib only, works for both wire formats."""

from __future__ import annotations

import collections
import json
import sys
import urllib.request

DEFAULT_URL = "http://127.0.0.1:9000/received"
_TIMEOUT_S = 10


def summarize(report: dict[str, object]) -> list[str]:
    """Lines of the summary for a ``GET /received`` body."""
    items = report.get("items")
    payloads = (
        [i["payload"] for i in items if isinstance(i, dict)] if isinstance(items, list) else []
    )
    states: collections.Counter[str] = collections.Counter()
    versions: set[str] = set()
    for payload in payloads:
        prediction = payload.get("prediction")
        state = (
            prediction.get("label")
            if isinstance(prediction, dict)
            else payload.get("predicted_turn_state")
        )
        model = payload.get("model")
        version = model.get("version") if isinstance(model, dict) else payload.get("model_version")
        states[f"{payload.get('status', 'OK')}/{state}"] += 1
        if version:
            versions.add(str(version))
    lines = [
        f"received={report.get('count')} duplicates={report.get('duplicates')} "
        f"conflicts={report.get('conflicts')} rejected={report.get('rejected')}",
        f"model_versions={sorted(versions)}",
    ]
    lines.extend(f"  {name}: {count}" for name, count in sorted(states.items()))
    return lines


def main(argv: list[str]) -> int:
    url = argv[1] if len(argv) > 1 else DEFAULT_URL
    with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response:  # noqa: S310
        report = json.load(response)
    print("\n".join(summarize(report)))  # noqa: T201
    return 0 if report.get("count") and not report.get("rejected") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
