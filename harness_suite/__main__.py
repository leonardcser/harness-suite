"""harness-suite: test coding agents by pretending to be their model provider.

python -m harness_suite run --start 'my-agent --print'
python -m harness_suite run --harness my-agent.toml [--check ID] [--api API] [--tools MODE]
python -m harness_suite report results/RUN [--details]
python -m harness_suite export results/RUN OUTPUT.json
python -m harness_suite pair ID --harness my-agent.toml
python -m harness_suite compare results/RUN results/RUN [...]
python -m harness_suite list
"""

import argparse
import json
import shlex
import signal
import sys
import time
from pathlib import Path

from . import compare, limits, paired, recipe, report, runner
from .scenarios import all_checks, all_scenarios, find


def interrupt(number, frame) -> None:
    raise KeyboardInterrupt(signal.Signals(number).name)


def add_agents(command: argparse.ArgumentParser) -> None:
    """The options that say which agents to test, and where each runs."""
    command.add_argument("--harness", action="append", default=[], metavar="FILE", help="a recipe; repeatable")
    command.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="NAME=IMAGE",
        help="run one harness in this podman image; without it, a harness runs on the host",
    )


def named(parser: argparse.ArgumentParser, option: str, items: list[str], recipes: list[recipe.Recipe]) -> dict:
    """{name: value} of a repeatable NAME=VALUE option."""
    found = {}
    for item in items:
        name, _, value = item.partition("=")
        if not value or name not in {r.name for r in recipes}:
            parser.error(f"{option} {item}: expected NAME=VALUE with the name of a harness of this run")
        found[name] = value
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="harness-suite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list the checks")
    listing.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="run checks against harnesses")
    add_agents(run)
    run.add_argument(
        "--start",
        metavar="COMMAND",
        help="test a harness without a recipe: it takes the prompt from stdin, or where the command says"
        " ${prompt} or ${prompt_file}, and the provider from OPENAI_BASE_URL or ANTHROPIC_BASE_URL",
    )
    run.add_argument("--check", action="append", help="a check or scenario ID, an area like tools, or all; repeatable")
    run.add_argument("--api", action="append", choices=recipe.APIS)
    run.add_argument("--tools", action="append", choices=("mcp", "native"))
    run.add_argument(
        "--command",
        dest="overrides",
        action="append",
        default=[],
        metavar="NAME=COMMAND",
        help="start one harness on the host with this command, not its recipe's",
    )
    run.add_argument(
        "--jobs",
        type=int,
        default=limits.jobs(),
        help="most cases at once; each starts only while the machine has room (default: %(default)s)",
    )
    run.add_argument("--output", type=Path)
    shown = commands.add_parser("report", help="print a results grid")
    shown.add_argument("results", type=Path)
    shown.add_argument("--details", action="store_true", help="also explain every fail, gap and suite error")
    exported = commands.add_parser("export", help="write a run as one JSON file")
    exported.add_argument("results", type=Path)
    exported.add_argument("output", type=Path)
    pair = commands.add_parser("pair", help="run every check twice, verify the evidence, and export both runs")
    pair.add_argument("id", help="YYYY-MM-DD with an optional -suffix")
    add_agents(pair)
    compared = commands.add_parser("compare", help="list the checks whose verdict differs between runs")
    compared.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "list":
        found = []
        for info, scenario in all_checks():
            variants = [v for v in scenario.variants if info.applies(v)] if scenario.id else ["default"]
            found.append({**vars(info), "scenario": scenario.id, "variants": variants})
        if args.json:
            print(json.dumps(found, indent=2))
            return 0
        for c in found:
            variants = "" if c["variants"] == ["default"] else " [" + ", ".join(c["variants"]) + "]"
            print(f"{c['level']:<12} {c['id']:<28} {c['title']}{variants}")
        return 0
    if args.command == "run":
        recipes = [recipe.load(path) for path in args.harness]
        if args.start:
            recipes.append(recipe.from_command(args.start, (args.api or ["chat"])[0]))
        if not recipes or len({r.name for r in recipes}) != len(recipes):
            parser.error("name each harness once, with --harness FILE or --start COMMAND")
        images = named(parser, "--image", args.image, recipes)
        overrides = {k: shlex.split(v) for k, v in named(parser, "--command", args.overrides, recipes).items()}
        limits.enter()
        # With no filter, every agent runs the same core, for a comparison.
        core = not (args.check or args.api or args.tools)
        scenarios = all_scenarios()
        if args.check and "all" not in args.check:
            scenarios = [s for selector in args.check for s in find(selector)]
            if not scenarios:
                parser.error("no check matches --check")
        output = args.output or Path("results") / time.strftime("%Y-%m-%d-%H%M%S")
        for number in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, interrupt)  # Stop as on Ctrl-C, leaving no agent behind.
        rows = runner.run(
            output,
            recipes,
            list(dict.fromkeys(scenarios)),
            args.api,
            args.tools,
            args.jobs,
            images=images,
            commands=overrides,
            core=core,
        )
        print(report.render(rows))
        print("\n" + report.fix_first(rows))
        print(f"\nResults: {output}")
        return report.exit_status(rows)
    if args.command == "export":
        manifest, rows = runner.load(args.results)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.dumps(report.export(manifest, rows)))
        print(f"Wrote {args.output} ({len(rows)} rows)")
        return 0
    if args.command == "pair":
        recipes = [recipe.load(path) for path in args.harness]
        paired.main(args.id, args.harness, named(parser, "--image", args.image, recipes))
        return 0
    if args.command == "compare":
        return compare.main(args.results)
    _, rows = runner.load(args.results)
    print(report.render(rows))
    if args.details:
        print("\n" + report.details(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
