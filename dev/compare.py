"""List the checks whose verdict differs between runs of the same agents.

    uv run python dev/compare.py results/RUN_A results/RUN_B [...]

Exit status 1 reports any difference for investigation. A paired release
keeps both observations and excludes unstable verdicts from grading.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def verdict(row: dict) -> str:
    """What must stay the same: the result, and what a label says."""
    return f"label ({row['summary']})" if row["result"] == "label" else row["result"]


def identity(row: dict) -> tuple:
    return row["harness"], row["api"], row["tools"], row["case"], row["check"]


def paired_rows(first: list[dict], repeat: list[dict]) -> list[dict]:
    """Resolve only like-for-like observations. Never change either export."""

    def index(rows):
        found = {}
        for row in rows:
            key = identity(row)
            if key in found or row["result"] not in {"pass", "fail", "gap", "skip", "unsupported", "label"}:
                raise SystemExit(f"Invalid or duplicate verdict: {key}")
            found[key] = row
        return found

    a, b = index(first), index(repeat)
    if a.keys() != b.keys() or any(row["variant"] != b[key]["variant"] for key, row in a.items()):
        raise SystemExit("Suite row identities or variants differ")
    resolved = []
    for key, row in a.items():
        left, right = verdict(row), verdict(b[key])
        if left != right:
            row = dict(row, result="unstable", summary=f"{left} vs {right}", detail="")
        resolved.append(row)
    return resolved


def main(runs: list[str]) -> int:
    seen: dict[tuple, dict[int, str]] = defaultdict(dict)
    for index, run in enumerate(runs):
        for text in (Path(run) / "results.jsonl").read_text().splitlines():
            if text:
                row = json.loads(text)
                key = identity(row)
                if index in seen[key]:
                    raise ValueError(f"Duplicate verdict in {run}: {key}")
                seen[key][index] = verdict(row)
    differ = 0
    for (harness, api, tools, case, check), found in sorted(seen.items()):
        if len(found) == len(runs) and len(set(found.values())) == 1:
            continue
        differ += 1
        said = ", ".join(found.get(index, "no row") for index in range(len(runs)))
        print(f"{harness} {api}/{tools} {case} {check}: {said}")
    print(f"{differ} of {len(seen)} verdicts differ.")
    return 1 if differ else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
