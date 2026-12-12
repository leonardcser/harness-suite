"""Run the full suite twice for a manual release: uv run python -m dev.paired YYYY-MM-DD."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from dev import compare
from harness_suite import recipe, report, runner


def full_plan() -> tuple[set[tuple], dict]:
    recipes = {name: recipe.load(name) for name in recipe.available()}
    cases, homes, excluded = runner.plan(list(recipes.values()), runner.all_scenarios())
    # Include the controls on each tool route, even when the scenario itself
    # normally runs on a different route.
    routes = {(name, *way) for name, way in homes.items()} | {
        runner.case_group(c) for c in cases if c.uses_tools(c.variant)
    }
    cases.extend(runner.control(runner.BASELINE, recipes[name], (api, tools)) for name, api, tools in routes)
    cases.extend(runner.control(runner.PROMPT_CONTROL, recipes[name], way) for name, way in homes.items())
    return {
        (*runner.case_group(c), f"{c.id}/{c.variant}", info.id, c.variant)
        for c in cases
        for info, _ in c.checks()
        if info.applies(c.variant, c.api)
    }, excluded


def measure(directory: Path, revision: str, fingerprint: str, expected: set[tuple], excluded: dict) -> dict:
    command = [sys.executable, "-m", "harness_suite", "run", "--check", "all", "--output", str(directory)]
    status = subprocess.run(command).returncode
    # A measured harness failure returns 1 too. Check the actual evidence.
    if status not in (0, 1, 2):
        raise SystemExit(f"Suite stopped with status {status}")
    manifest, rows = runner.load(directory)
    if not manifest.get("finished") or not rows or any(r["result"] == "error" for r in rows):
        raise SystemExit(f"Incomplete run or suite error in {directory}")
    if manifest.get("commit") != revision or manifest.get("source_sha256") != fingerprint:
        raise SystemExit(f"Source changed in {directory}")
    if set(manifest["harnesses"]) | set(manifest.get("excluded", {})) != set(recipe.available()):
        raise SystemExit(f"Incomplete set of harnesses in {directory}")
    planned = [
        (*runner.row_group(r), r["case"], r["check"], r["variant"])
        for r in rows
        if r["check"] != runner.engine.VALID.id
    ]
    if (
        manifest.get("excluded", {}) != excluded
        or manifest.get("profile")
        or set(planned) != expected
        or len(planned) != len(expected)
        or manifest["cases"] != len({key[:4] for key in expected})
    ):
        raise SystemExit(f"Unexpected exclusions or incomplete plan in {directory}. Check images and controls.")
    if status != report.exit_status(rows):
        raise SystemExit(f"Unexpected exit status in {directory}")
    return {k: v for k, v in manifest.items() if k not in ("started", "finished")}


def main(run_id: str) -> None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(-[a-zA-Z0-9-]+)?", run_id):
        raise SystemExit("Use YYYY-MM-DD with an optional -suffix")
    runs = [Path("results") / name for name in (run_id, run_id + "-repeat")]
    for directory in runs:
        if directory.exists() or directory.with_suffix(".json").exists():
            raise SystemExit(f"Choose a new run ID: {directory} already in use")
    revision, fingerprint = runner.commit(), runner.source_hash()
    if not revision or revision.endswith("-dirty"):
        raise SystemExit("Measure a clean suite commit")
    expected, excluded = full_plan()
    first, repeat = [measure(path, revision, fingerprint, expected, excluded) for path in runs]
    if first != repeat:
        raise SystemExit("Suite run manifests differ")
    if compare.main([str(path) for path in runs]):
        raise SystemExit("Verdicts differ. Inspect both runs before release.")
    if runner.commit() != revision or runner.source_hash() != fingerprint:
        raise SystemExit("Suite source changed before export")
    for directory in runs:
        data = report.export(*runner.load(directory))
        with directory.with_suffix(".json").open("x") as file:
            file.write(report.dumps(data))
        print(f"Wrote {file.name}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    main(parser.parse_args().id)
