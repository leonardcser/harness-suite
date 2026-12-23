# Run the suite

You need Linux, [uv](https://docs.astral.sh/uv/), Python 3.11+ and `openssl`.
Podman is only needed for `--image`.

```sh
uv tool install git+https://github.com/leonardcser/harness-suite
```

In a checkout, use `uv run harness-suite` instead of `harness-suite`.

## Commands

```sh
harness-suite run --start 'my-agent --print'              # no recipe, the core checks
harness-suite run --harness my-agent.toml                 # the core checks
harness-suite run --harness my-agent.toml --check all
harness-suite run --harness my-agent.toml --check tools --api chat
harness-suite run --harness a.toml --harness b.toml       # compare two
harness-suite run --harness a.toml --command 'a=node ~/a/cli.js'
harness-suite run --harness a.toml --image a=my-image:1.0

harness-suite list                                        # checks and levels
harness-suite report results/RUN --details
harness-suite export results/RUN RUN.json
harness-suite compare results/RUN_A results/RUN_B
```

## Options

- `--start`: the command that starts an agent, for one without a
  [recipe](recipes.md). The agent gets its prompt on stdin, or where the command
  says `${prompt}` or `${prompt_file}`. The provider is in `OPENAI_BASE_URL`,
  `OPENAI_API_KEY` and `OPENAI_MODEL`, and the same with `ANTHROPIC_`.
- `--harness`: a recipe file. Repeatable.
- `--image NAME=IMAGE`: run that agent in a podman image. The image holds the
  agent, `python3` and `git`. Without it, the agent runs on the host, with a fresh
  HOME and workspace per case. That is not a sandbox: use an image for an agent
  you do not trust.
- `--command NAME=COMMAND`: start that agent on the host with another command.
- `--check`: a check ID (`tools.round-trip`), an area (`tools`), or `all`. Any
  filter runs those checks instead of the core.
- `--api`: `chat`, `responses` or `anthropic`. With `--start`, the API that the
  agent speaks, `chat` by default.
- `--tools`: `mcp` or `native`.
- `--jobs`: cases at once.

The exit code is 0 for a measured run with no failures, 1 if a check fails or
there is a suite error, and 2 if required evidence is missing and there are no
failures. Ctrl-C stops every agent the run started.

## New agent

1. Run the core. It prints the version and tools it found, the grid, and "Fix
   these first", in the spec's order.
2. Run every check: `--check all`. Each check variant runs once, on the agent's
   home route where it can (see [results](results.md#core-and-controls)).

`tests/fake_harness.py` is a small agent that passes every check. When a check
fails, read how it handles the same case.

## Two runs

One run can be luck. `pair` runs every check twice and exports both runs:

```sh
harness-suite pair YYYY-MM-DD --harness a.toml --harness b.toml
```

It needs a clean checkout of the suite and a new ID. Both runs must find the same
versions and tools and follow the same plan. Missing evidence, a broken control or
a suite error stops the export. A verdict that differs is unstable, not a score.

The published results come from a pair on an idle machine. harness-lab holds the
recipes, the pinned images and the script for it.

## Limits

- A run holds its memory in the systemd user slice `harnesssuite.slice`, capped
  at 75% of the machine. Each agent has its own 4 GB cap. Without a systemd user
  manager, the run has no limits and warns.
- A run starts a case only while agents use under 60% of the cap and CPU
  pressure is under 30%.

## Evidence

`results/RUN/` holds `run.json` (versions, tools, images, hashes) and
`results.jsonl` (a row per check). Each case folder holds:

- `provider/`: every request, header and reply, and `trace.jsonl`
- `fixture-calls.jsonl`: every tool run and MCP message
- `launch-N.*`: how the agent started, its output and exit

`discovery/` holds the same for the launches that looked for the agent's tools.
