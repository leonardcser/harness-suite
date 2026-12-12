"""List the checks whose verdict differs between runs of the same agents.

    uv run python dev/compare.py results/RUN_A results/RUN_B [...]

A development tool for "Stable, or out": run the suite twice on the same
agents, then compare. Each check listed here is fixed or removed. Exit status
1 if any verdict differs.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def verdict(row: dict) -> str:
    """What must stay the same: the result, and what a label says."""
    return f"label ({row['summary']})" if row["result"] == "label" else row["result"]


def main(runs: list[str]) -> int:
    seen: dict[tuple, dict[int, str]] = defaultdict(dict)
    for index, run in enumerate(runs):
        for text in (Path(run) / "results.jsonl").read_text().splitlines():
            if text:
                row = json.loads(text)
                key = (row["harness"], row["api"], row["tools"], row["case"], row["check"])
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
