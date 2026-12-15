"""Run all checks twice for selected harnesses or the whole suite and verify the evidence before export."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from dev import compare
from harness_suite import recipe, report, runner


def full_plan(names: list[str] | None = None) -> tuple[set[tuple], dict]:
    recipes = {name: recipe.load(name) for name in names or recipe.available()}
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


def verify_evidence(directory: Path, rows: list[dict]) -> None:
    """Check the saved evidence, not just agreement between two reports."""
    controls = {runner.row_group(r) for r in runner.baseline_rows(rows) if r["result"] == "pass"}
    cases: dict[Path, list[dict]] = {}
    for row in rows:
        path = Path("cases", *runner.row_group(row), row["case"])
        if "artifact" not in row:
            if row["result"] not in ("skip", "unsupported"):
                raise SystemExit(f"Missing evidence for {path}")
            continue
        if row["artifact"] != str(path):
            raise SystemExit(f"Wrong evidence path for {path}")
        if row.get("uses_tools") and row["case"] != "/".join(runner.BASELINE) and runner.row_group(row) not in controls:
            raise SystemExit(f"Missing tool control for {path}")
        cases.setdefault(directory / path, []).append(row)
    for folder, verdicts in cases.items():
        saved = json.loads((folder / "result.json").read_text())
        if saved != [dict(r, artifact=str(folder)) for r in verdicts] or not (folder / "launch-0.json").exists():
            raise SystemExit(f"Inconsistent case evidence in {folder}")
        provider = folder / "provider"
        exchanges = [json.loads(line) for line in (provider / "trace.jsonl").read_text().splitlines()]
        for number, exchange in enumerate(exchanges, 1):
            if exchange["number"] != number or not (provider / f"{number:03d}.request.json").is_file():
                raise SystemExit(f"Missing request evidence in {folder}")
            launch = folder / f"launch-{exchange['launch']}.json"
            if not launch.is_file():
                raise SystemExit(f"Missing launch evidence in {folder}")
            if exchange["kind"] == "task" and exchange["api"] != json.loads(launch.read_text())["api"]:
                raise SystemExit(f"Unexpected task API in {folder}")
        requests = any(e["tokens"] is not None or e["rules"] for e in exchanges)
        if int(requests) != sum(r["check"] == runner.engine.VALID.id for r in verdicts):
            raise SystemExit(f"Missing or unexpected request verdict in {folder}")


def measure(
    directory: Path, revision: str, fingerprint: str, expected: set[tuple], excluded: dict, names: list[str]
) -> dict:
    selection = [arg for name in names for arg in ("--harness", name)]
    command = [sys.executable, "-m", "harness_suite", "run", *selection, "--check", "all", "--output", str(directory)]
    status = subprocess.run(command).returncode
    # A measured harness failure returns 1 too. Check the actual evidence.
    if status not in (0, 1, 2):
        raise SystemExit(f"Suite stopped with status {status}")
    manifest, rows = runner.load(directory)
    if not manifest.get("finished") or not rows or any(r["result"] == "error" for r in rows):
        raise SystemExit(f"Incomplete run or suite error in {directory}")
    if manifest.get("commit") != revision or manifest.get("source_sha256") != fingerprint:
        raise SystemExit(f"Source changed in {directory}")
    if set(manifest["harnesses"]) != set(names) - excluded.keys():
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
    verify_evidence(directory, rows)
    if status != report.exit_status(rows):
        raise SystemExit(f"Unexpected exit status in {directory}")
    return {k: v for k, v in manifest.items() if k not in ("started", "finished")}


def main(run_id: str, selected: list[str] | None = None) -> None:
    available = recipe.available()
    names = selected or available
    if len(set(names)) != len(names) or not set(names).issubset(available):
        raise SystemExit("Use unique recipe names from harnesses/")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}(-[a-zA-Z0-9-]+)?", run_id):
        raise SystemExit("Use YYYY-MM-DD with an optional -suffix")
    runs = [Path("results") / name for name in (run_id, run_id + "-repeat")]
    for directory in runs:
        if directory.exists() or directory.with_suffix(".json").exists():
            raise SystemExit(f"Choose a new run ID: {directory} already in use")
    revision, fingerprint = runner.commit(), runner.source_hash()
    if not revision or revision.endswith("-dirty"):
        raise SystemExit("Measure a clean suite commit")
    expected, excluded = full_plan(names)
    if selected and excluded:
        raise SystemExit(f"No route for selected harnesses: {', '.join(excluded)}")
    first, repeat = [measure(path, revision, fingerprint, expected, excluded, names) for path in runs]
    if first != repeat:
        raise SystemExit("Suite run manifests differ")
    observations = [runner.load(path) for path in runs]
    current = compare.paired_rows(*(rows for _, rows in observations))
    unstable = [r for r in current if r["result"] == "unstable"]
    for row in unstable:
        print("Unstable:", "/".join(compare.identity(row)), row["summary"])
    print(f"{len(unstable)} of {len(current)} verdicts unstable.")
    if runner.commit() != revision or runner.source_hash() != fingerprint:
        raise SystemExit("Suite source changed before export")
    for directory, observed in zip(runs, observations, strict=True):
        data = report.export(*observed)
        if selected:
            data["run"]["selection"] = names
        with directory.with_suffix(".json").open("x") as file:
            file.write(report.dumps(data))
        print(f"Wrote {file.name}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("harnesses", nargs="*", metavar="NAME", help="measure only these registered recipes")
    args = parser.parse_args()
    main(args.id, args.harnesses)
