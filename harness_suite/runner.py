"""Run many cases into one results folder."""

import functools
import hashlib
import itertools
import json
import subprocess
import threading
import time
from pathlib import Path

from . import engine, limits, live
from .recipe import ROOT, Recipe, available
from .recipe import load as load_recipe
from .sandbox import Container, Host, image_exists
from .scenario import Scenario
from .scenarios import all_scenarios

# The core every agent runs the same way, for a comparison: checks a black box
# judges from structural evidence alone, by check and variant.
CORE = {
    "cli.answer": ("unicode", "long"),
    "cli.exit-status": ("success", "failure", "recovered"),
    "request.input": ("unicode", "whitespace", "shell-syntax", "markup", "long-line"),
    "request.model": ("plain", "slash", "colon", "dots"),
    "errors.retry": ("server", "rate"),
    "errors.final": ("auth", "invalid"),
    "stream.ended-early": ("cut", "length"),
    "tools.round-trip": ("text", "error", "with-text", "blank-text"),
    "tools.parallel": ("two", "three-mixed"),
}
# Controls that run first: the plain prompt, and the plain tool call that
# every other tool check builds on.
PROMPT_CONTROL = ("cli.answer", "unicode")
BASELINE = ("tools.round-trip", "text")


def plan(
    recipes: list[Recipe],
    scenarios: list[type[Scenario]],
    apis: list[str] | None = None,
    sources: list[str] | None = None,
    frontends: list[str] | None = None,
) -> list[Scenario]:
    """Every case to run, as a scenario of one variant, agent, API, tool
    source and frontend: a case that does not `fit` is not one."""
    cases = []
    for recipe in recipes:
        for scenario in scenarios:
            chosen = [a for a in recipe.apis if not apis or a in apis]
            if scenario.per_harness:
                chosen = chosen[:1]
            for frontend in [f for f in scenario.frontends if not frontends or f in frontends]:
                for api in chosen:
                    for variant in scenario.variants:
                        tools = (
                            [s for s in scenario.sources if not sources or s in sources]
                            if scenario.uses_tools(variant)
                            else ["none"]
                        )
                        for source in tools:
                            case = scenario(variant, api, source, recipe, frontend)
                            if case.fits():
                                cases.append(case)
    return cases


def core_cases(recipes: list[Recipe]) -> tuple[list[Scenario], dict[str, str]]:
    """The core cases of each agent, on the first API and tool source where
    all of them can run; and the agents that have no such route, with why."""
    scenarios = {s.id: s for s in all_scenarios()}
    cases, excluded = [], {}
    for recipe in recipes:
        for api, source in itertools.product(recipe.apis, ("mcp", "native")):
            candidate = [
                scenarios[name](variant, api, source if scenarios[name].uses_tools(variant) else "none", recipe)
                for name, variants in CORE.items()
                for variant in variants
            ]
            if all(c.fits() and engine.requirement(c) is None for c in candidate):
                cases += candidate
                break
        else:
            excluded[recipe.name] = "No configured API and tool source runs every core case."
    return cases, excluded


def representative_cases(cases: list[Scenario], apis=None, sources=None) -> list[Scenario]:
    """Each check variant once per agent and frontend, on a configured route
    and the agent's own tools first. An API or tool source the user asked
    for explicitly keeps all of its cases."""
    kept, seen = [], set()
    for case in sorted(cases, key=lambda c: (engine.requirement(c) is not None, c.source != "native")):
        where = (
            case.recipe.name,
            case.frontend,
            case.variant,
            case.api if apis else None,
            case.source if sources else None,
        )
        keys = {(*where, info.id) for info, _ in case.checks() if info.applies(case.variant, case.api)}
        if keys - seen:
            kept.append(case)
            seen |= keys
    return kept


def commit() -> str | None:
    try:
        clean = not subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "harness_suite", "harnesses"], text=True
        )
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return head if clean else head + "-dirty"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "harness_suite").rglob("*.py")) + sorted((ROOT / "harnesses").glob("*.toml")):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def sandboxes(recipes: list[Recipe], host: bool, commands: dict) -> dict:
    """Per agent: (sandbox factory or the reason it cannot run, where it
    runs). A recipe without an image runs on the host, from PATH."""
    found = {}
    for recipe in recipes:
        if host or recipe.name in commands or not recipe.image:
            command = commands.get(recipe.name, [])
            found[recipe.name] = (lambda command=command: Host(command)), "host"
        elif image_exists(recipe.image):
            found[recipe.name] = (lambda image=recipe.image: Container(image)), recipe.image
        else:
            reason = (
                f"No image {recipe.image}: build it with `python -m harness_suite images {recipe.name}`,"
                " or run the harness from PATH with --host"
            )
            found[recipe.name] = reason, None
    return found


def is_case(case: Scenario, key: tuple[str, str]) -> bool:
    return (case.id, case.variant) == key


def case_group(case: Scenario) -> tuple[str, str, str, str]:
    return case.recipe.name, case.frontend, case.api, case.source


def row_group(row: dict) -> tuple[str, str, str, str]:
    return row["harness"], row["frontend"], row["api"], row["tools"]


def baseline_rows(rows: list[dict]) -> list[dict]:
    case = "/".join(BASELINE)
    return [r for r in rows if r["case"] == case and r["check"] == BASELINE[0]]


def baseline_reason(row: dict) -> str:
    return f"The plain tool round trip gave {row['result']} ({row['summary']})."


class Batch:
    """Runs cases into `output`: at most `jobs` at once, each started only
    while the machine has room. Each case's rows go to the log as they come."""

    def __init__(self, output: Path, factories: dict, jobs: int, total: int):
        self.output, self.factories, self.jobs, self.total = output, factories, jobs, total
        self.rows: list[dict] = []
        self.done = 0
        self.lock = threading.Lock()
        self.log = (output / "results.jsonl").open("a")

    def run(self, cases: list[Scenario], blocked: dict | None = None) -> list[dict]:
        """Run `cases`; their rows. A tool case of a group in `blocked` is not
        launched: its rows say why."""
        blocked = blocked or {}
        start = len(self.rows)
        slots, failed, threads = threading.BoundedSemaphore(self.jobs), [], []

        def started(case: Scenario) -> None:
            try:
                self.one(case)
            except BaseException as error:
                failed.append(error)
            finally:
                slots.release()

        try:
            for case in cases:
                if case.uses_tools(case.variant) and case_group(case) in blocked:
                    self.one(case, blocked[case_group(case)])
                    continue
                slots.acquire()
                if failed:
                    break
                limits.wait_for_room()
                threads.append(threading.Thread(target=started, args=(case,), daemon=True))
                threads[-1].start()
        finally:
            for thread in threads:
                thread.join()
        if failed:
            raise failed[0]
        return self.rows[start:]

    def one(self, case: Scenario, blocked: str | None = None) -> None:
        folder = self.output / "cases" / Path(*case_group(case), case.id, case.variant)
        found = engine.case(case, self.factories[case.recipe.name][0], folder, blocked=blocked)
        for row in found:
            if "artifact" in row:
                row["artifact"] = str(Path(row["artifact"]).relative_to(self.output))
        with self.lock:
            self.rows.extend(found)
            self.done += 1
            for row in found:
                self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            print(line(case, found, self.done, self.total), flush=True)

    def close(self) -> None:
        self.log.close()


def run(
    output: Path,
    recipes: list[Recipe],
    scenarios: list[type[Scenario]],
    apis=None,
    sources=None,
    host=False,
    commands=None,
    jobs=4,
    frontends=None,
    *,
    core=False,
) -> list[dict]:
    """Run the core, or each check variant of `scenarios` once (see
    `representative_cases`). The controls run first. In the core, an agent
    whose plain prompt or plain tool call does not work is left out of the
    results, with why; elsewhere, a tool group whose plain tool call does not
    pass launches no other tool case."""
    output.mkdir(parents=True, exist_ok=False)
    factories = sandboxes(recipes, host, commands or {})
    excluded: dict[str, str] = {}
    if core:
        excluded = {name: factory for name, (factory, _) in factories.items() if isinstance(factory, str)}
        cases, unroutable = core_cases([r for r in recipes if r.name not in excluded])
        excluded |= unroutable
        planned = cases
    else:
        planned = plan(recipes, scenarios, apis, sources, frontends)
        cases = representative_cases(planned, apis, sources)
    tool_groups = {case_group(c) for c in cases if c.uses_tools(c.variant)}
    baselines = [c for c in planned if is_case(c, BASELINE) and case_group(c) in tool_groups]
    prompts = [c for c in cases if core and is_case(c, PROMPT_CONTROL)]
    # The longest cases first, so that none runs alone at the end.
    rest = sorted((c for c in cases if c not in baselines and c not in prompts), key=lambda c: -c.timeout)
    manifest = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": commit(),
        "source_sha256": source_hash(),
        "harnesses": {
            r.name: {
                "name": r.name,
                "version": r.version,
                "image": r.image,
                "runs_in": factories[r.name][1],
                "command": (commands or {}).get(r.name),
                "recipe_sha256": hashlib.sha256(r.path.read_bytes()).hexdigest(),
            }
            for r in recipes
        },
        **({"profile": "core"} if core else {}),
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2))
    batch = Batch(output, factories, jobs, len(prompts) + len(baselines) + len(rest))
    try:
        blocked = {}
        if core:
            found = batch.run(prompts)
            answered = {
                r["harness"] for r in found if r["check"] == PROMPT_CONTROL[0] and r["result"] in ("pass", "fail")
            }
            excluded |= {
                c.recipe.name: "The plain prompt did not complete." for c in prompts if c.recipe.name not in answered
            }
            found = batch.run([c for c in baselines if c.recipe.name in answered])
            delivered = {r["harness"] for r in baseline_rows(found) if r["result"] == "pass"}
            excluded |= {name: "The plain tool round trip did not pass." for name in answered - delivered}
        else:
            found = batch.run(baselines)
            blocked = {row_group(r): baseline_reason(r) for r in baseline_rows(found) if r["result"] != "pass"}
        rest = [c for c in rest if c.recipe.name not in excluded]
        batch.total = batch.done + len(rest)
        batch.run(rest, blocked)
    except BaseException:
        # Ctrl-C or a suite bug: start nothing new, and stop every agent.
        live.stop_all()
        raise
    finally:
        batch.close()
    for name, reason in sorted(excluded.items()):
        print(f"Excluded {name}: {reason}", flush=True)
    rows = [r for r in batch.rows if r["harness"] not in excluded]
    (output / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest["harnesses"] = {k: v for k, v in manifest["harnesses"].items() if k not in excluded}
    manifest["cases"] = len({(r["harness"], row_group(r), r["case"]) for r in rows})
    if excluded:
        manifest["excluded"] = excluded
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (output / "run.json").write_text(json.dumps(manifest, indent=2))
    return gated(rows)


def gated(rows: list[dict]) -> list[dict]:
    """The rows, where a tool check's fail or gap becomes not measured if the
    plain tool round trip of its harness, frontend, API and tool source did
    not pass: the check would only repeat that failure. Runs that the suite
    combines need this; a run itself launches no such case."""
    baseline = {row_group(r): r for r in baseline_rows(rows)}
    case = "/".join(BASELINE)
    out = []
    for r in rows:
        base = baseline.get(row_group(r))
        if r.get("uses_tools") and r["case"] != case and base and base["result"] != "pass":
            if r["result"] in ("fail", "gap") and r["check"] != engine.VALID.id:
                why = f"{baseline_reason(base)} This check gave {r['summary']}."
                r = {**r, "result": "skip", "summary": "not measured", "detail": f"{why} {r['detail']}".strip()}
        out.append(r)
    return out


def line(scenario: Scenario, rows: list[dict], done: int, total: int) -> str:
    where = f"{scenario.recipe.name}/{scenario.frontend}/{scenario.api}/{scenario.source}"
    shown = []
    for row in rows:
        if row["check"] == engine.VALID.id and row["result"] == "pass":
            continue
        name = "" if row["check"] == scenario.id else f"{row['check']}: "
        detail = f" ({row['detail'][:80]})" if row["result"] in {"fail", "error"} and row["detail"] else ""
        shown.append(f"{name}{row['summary']}{detail}")
    return f"[{done:>4}/{total}] {where:<36} {scenario.id}/{scenario.variant:<24} {' | '.join(shown)}"


def load(directory: Path) -> tuple[dict, list[dict]]:
    """A run's manifest and rows, gated on the tool baseline."""
    manifest, rows = raw(directory)
    return manifest, gated(rows)


def raw(directory: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines() if line]
    return manifest, rows


def combine(directories: list[Path]) -> tuple[dict, list[dict]]:
    """Runs as one: each case comes from the last run that has it. Rows of
    cases, checks or variants the suite no longer has are left out, so a
    rerun of the scenarios that changed makes an older full run current."""
    cases: dict[tuple, list[dict]] = {}
    manifest: dict = {}
    for directory in directories:
        found, rows = raw(directory)
        harnesses = {**manifest.get("harnesses", {}), **found["harnesses"]}
        manifest = {**found, "started": manifest.get("started", found["started"]), "harnesses": harnesses}
        fresh: dict[tuple, list[dict]] = {}
        for row in rows:
            key = (row["harness"], row["frontend"], row["api"], row["tools"], row["case"])
            fresh.setdefault(key, []).append(row)
        cases |= fresh
    rows = [r for group in cases.values() for r in group]
    return manifest, gated([r for r in rows if current(r)])


@functools.cache
def recipe_named(name: str) -> Recipe | None:
    return load_recipe(name) if name in available() else None


def current(row: dict) -> bool:
    """Whether the suite still has the row's case and check. For an agent
    without a recipe here, the check alone decides."""
    scenario_id, variant = row["case"].rsplit("/", 1)
    scenario = next((s for s in all_scenarios() if s.id == scenario_id), None)
    if scenario is None or variant not in scenario.variants:
        return False
    if row["check"] == engine.VALID.id:
        info = engine.VALID
    else:
        info = next((info for info, _ in scenario.checks() if info.id == row["check"]), None)
        if info is None or not info.applies(variant, row["api"]):
            return False
    if (recipe := recipe_named(row["harness"])) is None:
        return True
    return scenario(variant, row["api"], row["tools"], recipe, row["frontend"]).fits()
