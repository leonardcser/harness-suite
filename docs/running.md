# Run the suite

You need [uv](https://docs.astral.sh/uv/), Python 3.11+, podman and `openssl`.
Agents with an `[install]` run in a pinned image, `harness-suite-NAME:VERSION`.

## Commands

```sh
uv run python -m harness_suite images                     # build the images
uv run python -m harness_suite harnesses                  # recipes and images
uv run python -m harness_suite list                       # checks and levels

uv run python -m harness_suite run --harness pi           # the core checks
uv run python -m harness_suite run                        # the core, every agent
uv run python -m harness_suite run --harness pi --check all
uv run python -m harness_suite run --harness pi --check tools --api chat
uv run python -m harness_suite run --harness pi --host    # pi from PATH
uv run python -m harness_suite run --command 'pi=node ~/pi/cli.js'

uv run python -m harness_suite report results/RUN --details
uv run python -m harness_suite export results/RUN RUN.json
```

## Manual release

Run `uv run python -m dev.paired YYYY-MM-DD --previous results/LAST.json` from a
clean checkout with the images prepared. Point `--previous` at the last accepted
export. Use `--new-baseline` instead only after deliberately changing the
scope and reviewing the coverage difference. The gate verifies the saved cases, tool controls and request verdicts,
and rejects coverage losses even when the two new runs agree.
Use a fresh ID and keep the machine idle. Run resource
benchmarks separately, never during the pair. Both full runs must finish
with the planned harnesses, no suite errors and matching verdicts. Harness
failures are findings, not suite errors.

Copy `results/ID.json` and `results/ID-repeat.json` to the Lab import. Keep
the private traces on the measurement machine. If the runs differ, inspect
the listed cases rather than choosing one run.

## Options

- `--check`: a check ID (`tools.round-trip`), an area (`tools`), or `all`. Any
  filter runs those checks instead of the core.
- `--api`: `chat`, `responses` or `anthropic`.
- `--tools`: `mcp` or `native`.
- `--jobs`: cases at once.

The exit code is 0 for a measured run with no failures, 1 if a check fails or
there is a suite error, and 2 if required evidence is missing and there are no
failures. Ctrl-C stops every agent the run started.

## New agent

1. Run the core: `run --harness NAME`. It prints the grid and "Fix these first",
   in the spec's order.
2. Run every check: `--check all`. Each check variant runs once, on the agent's
   home route where it can (see [results](results.md#core-and-controls)).

## Own agent

Write a [recipe](recipes.md), then run it alone:

```sh
uv run python -m harness_suite run --harness path/to/mine.toml
uv run python -m harness_suite run --harness path/to/mine.toml --check tools
```

`tests/fake_harness.py` is a small agent that passes every check. When a check
fails, read how it handles the same case.

## Limits

- A run holds its memory in the systemd user slice `harnesssuite.slice`, capped
  at 75% of the machine. Each agent has its own 4 GB cap. Without a systemd user
  manager, the run has no limits and warns.
- A run starts a case only while agents use under 60% of the cap and CPU
  pressure is under 30%.

## Evidence

`results/RUN/` holds `run.json` (versions, images, hashes) and `results.jsonl`
(a row per check). Each case folder holds:

- `provider/`: every request, header and reply, and `trace.jsonl`
- `fixture-calls.jsonl`: every tool run and MCP message
- `launch-N.*`: how the agent started, its output and exit
