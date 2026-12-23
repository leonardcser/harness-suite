"""Run many cases into one results folder."""

import hashlib
import json
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import discover, engine, limits, live
from .recipe import Recipe
from .sandbox import Container, Host, image_exists, warm
from .scenario import Scenario
from .scenarios import all_scenarios

PACKAGE = Path(__file__).resolve().parent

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
# Why a run leaves out an agent that has nothing to call.
NO_ROUTE = "No API and tool source runs the plain prompt and the plain tool call."


def routes(recipe: Recipe, apis=None, sources=None) -> list[tuple[str, str]]:
    """The agent's APIs and tool sources that a run may use, the suite's MCP
    server first: it is the same tool for every agent."""
    return [
        (api, source)
        for api in recipe.apis
        if not apis or api in apis
        for source in ("mcp", "native")
        if not sources or source in sources
    ]


def place(scenario: type[Scenario], variant: str, recipe: Recipe, ways: list[tuple[str, str]]) -> Scenario | None:
    """The case on the first route where it fits and is configured; else on
    the first where it fits, so its rows say what the agent lacks."""
    fitting = []
    for api, source in ways:
        case = scenario(variant, api, source if scenario.uses_tools(variant) else "none", recipe)
        if case.fits():
            if engine.requirement(case) is None:
                return case
            fitting.append(case)
    return fitting[0] if fitting else None


def home(recipe: Recipe, ways: list[tuple[str, str]]) -> tuple[str, str] | None:
    """The first route where both controls can run."""
    for way in ways:
        found = [place(scenario_named(name), variant, recipe, [way]) for name, variant in (PROMPT_CONTROL, BASELINE)]
        if all(case is not None and engine.requirement(case) is None for case in found):
            return way
    return None


def plan(
    recipes: list[Recipe],
    scenarios: list[type[Scenario]],
    apis: list[str] | None = None,
    sources: list[str] | None = None,
    *,
    core: bool = False,
) -> tuple[list[Scenario], dict[str, tuple[str, str]], dict[str, str]]:
    """Every case to run, each check variant once per agent: on the agent's
    home route where it fits there, else on the first route that carries it.
    The core keeps only the variants in `CORE`. Also each agent's home route,
    and the agents with none, with why: they run nothing."""
    cases, homes, excluded = [], {}, {}
    for recipe in recipes:
        ways = routes(recipe, apis, sources)
        if (start := home(recipe, ways)) is None:
            excluded[recipe.name] = NO_ROUTE
            continue
        homes[recipe.name] = start
        ways = [start, *(w for w in ways if w != start)]
        for scenario in scenarios:
            for variant in CORE.get(scenario.id, ()) if core else scenario.variants:
                if (case := place(scenario, variant, recipe, ways)) is not None:
                    cases.append(case)
    return cases, homes, excluded


def control(key: tuple[str, str], recipe: Recipe, way: tuple[str, str]) -> Scenario:
    case = place(scenario_named(key[0]), key[1], recipe, [way])
    assert case is not None, f"{key} does not fit {way}"
    return case


def scenario_named(name: str) -> type[Scenario]:
    return next(s for s in all_scenarios() if s.id == name)


def commit() -> str | None:
    try:
        git = ["git", "-C", str(PACKAGE)]
        clean = not subprocess.check_output([*git, "status", "--porcelain", "."], text=True)
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        return head if clean else head + "-dirty"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def source_hash() -> str:
    """The hash of the suite's own code. A run lists each recipe's hash."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.rglob("*.py")):
        digest.update(str(path.relative_to(PACKAGE.parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def sandboxes(recipes: list[Recipe], images: dict[str, str], commands: dict[str, list[str]]) -> dict:
    """Per agent: (sandbox factory or the reason it cannot run, where it
    runs). An agent without an image runs on the host."""
    found = {}
    for recipe in recipes:
        image = images.get(recipe.name)
        if image is None:
            command = commands.get(recipe.name, [])
            found[recipe.name] = (lambda command=command: Host(command)), "host"
        elif image_exists(image):
            found[recipe.name] = warm(image) or (lambda image=image: Container(image)), image
        else:
            found[recipe.name] = f"No image {image}", None
    return found


def meet(recipes: list[Recipe], factories: dict, folder: Path, apis, jobs: int) -> list[Recipe]:
    """Each recipe with its agent's version and tools (see `discover`). An
    agent that cannot run stays as it is."""

    def one(recipe: Recipe) -> Recipe:
        factory = factories[recipe.name][0]
        if isinstance(factory, str):
            return recipe
        limits.wait_for_room()
        found, native = discover.version(recipe, factory), {}
        usable = [api for api in recipe.apis if not apis or api in apis]
        try:
            native = discover.tools(recipe, factory, folder / recipe.name, usable)
        except Exception as error:
            print(f"No tools found for {recipe.name}: {type(error).__name__}: {error}", flush=True)
        recipe = recipe.learned(found, native)
        print(f"Found {recipe.name} {found}: {', '.join(recipe.native) or 'no tools'}", flush=True)
        return recipe

    with ThreadPoolExecutor(jobs) as pool:
        try:
            return list(pool.map(one, recipes))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            live.stop_all()
            raise


def in_turns(cases: list[Scenario]) -> list[Scenario]:
    """The longest cases first, so that none runs alone at the end. Among
    cases of one length, agents take turns: cases that start together then
    mix agents, so a heavy one leaves room for the others."""
    turns = Counter()

    def order(case: Scenario) -> tuple[float, int]:
        turns[case.timeout, case.recipe.name] += 1
        return -case.timeout, turns[case.timeout, case.recipe.name]

    return sorted(cases, key=order)


def case_group(case: Scenario) -> tuple[str, str, str]:
    return case.recipe.name, case.api, case.source


def row_group(row: dict) -> tuple[str, str, str]:
    return row["harness"], row["api"], row["tools"]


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
    jobs=4,
    *,
    images: dict[str, str] | None = None,
    commands: dict[str, list[str]] | None = None,
    core=False,
) -> list[dict]:
    """Find out each agent's version and tools, then run each check variant of
    `scenarios` once per agent (see `plan`), or the core. The controls run
    first, on each agent's home route: an agent whose plain prompt gives no
    verdict, or whose plain tool call does not pass, is left out of the
    results, with why. On another route, a plain tool call that does not pass
    blocks that route's tool cases."""
    output.mkdir(parents=True, exist_ok=False)
    images, commands = images or {}, commands or {}
    factories = sandboxes(recipes, images, commands)
    recipes = meet(recipes, factories, output / "discovery", apis, jobs)
    excluded = {name: factory for name, (factory, _) in factories.items() if isinstance(factory, str)}
    cases, homes, unroutable = plan([r for r in recipes if r.name not in excluded], scenarios, apis, sources, core=core)
    excluded |= unroutable
    named = {r.name: r for r in recipes}
    # The controls: each agent's plain prompt and plain tool call on its home
    # route, and the plain tool call of each other route its tool cases use.
    prompts = [control(PROMPT_CONTROL, named[name], way) for name, way in homes.items()]
    groups = {(name, *way) for name, way in homes.items()} | {case_group(c) for c in cases if c.uses_tools(c.variant)}
    baselines = [control(BASELINE, named[name], (api, source)) for name, api, source in sorted(groups)]
    controls = {(c.id, c.variant, *case_group(c)) for c in [*prompts, *baselines]}
    rest = in_turns([c for c in cases if (c.id, c.variant, *case_group(c)) not in controls])
    manifest = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": commit(),
        "source_sha256": source_hash(),
        "harnesses": {
            r.name: {
                "version": r.version,
                "runs_in": factories[r.name][1],
                "command": commands.get(r.name),
                "recipe_sha256": hashlib.sha256(r.source.encode()).hexdigest(),
                "tools": r.native,
            }
            for r in recipes
        },
        **({"profile": "core"} if core else {}),
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2))
    batch = Batch(output, factories, jobs, len(prompts) + len(baselines) + len(rest))
    try:
        found = batch.run(prompts)
        answered = {r["harness"] for r in found if r["check"] == PROMPT_CONTROL[0] and r["result"] in ("pass", "fail")}
        excluded |= {name: "The plain prompt gave no verdict." for name in homes if name not in answered}
        found = batch.run([c for c in baselines if c.recipe.name in answered])
        blocked = {row_group(r): baseline_reason(r) for r in baseline_rows(found) if r["result"] != "pass"}
        excluded |= {name: blocked[(name, *way)] for name, way in homes.items() if (name, *way) in blocked}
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
    return rows


def line(scenario: Scenario, rows: list[dict], done: int, total: int) -> str:
    where = f"{scenario.recipe.name}/{scenario.api}/{scenario.source}"
    shown = []
    for row in rows:
        if row["check"] == engine.VALID.id and row["result"] == "pass":
            continue
        name = "" if row["check"] == scenario.id else f"{row['check']}: "
        detail = f" ({row['detail'][:80]})" if row["result"] in {"fail", "error"} and row["detail"] else ""
        shown.append(f"{name}{row['summary']}{detail}")
    return f"[{done:>4}/{total}] {where:<36} {scenario.id}/{scenario.variant:<24} {' | '.join(shown)}"


def load(directory: Path) -> tuple[dict, list[dict]]:
    """A run's manifest and rows."""
    manifest = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines() if line]
    return manifest, rows
