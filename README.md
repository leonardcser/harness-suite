<p align="center">
  <img src="assets/logo.svg" width="56" alt="" />
</p>

<h1 align="center">harness suite</h1>

<p align="center">
  Black-box tests for coding agents.
  <br />
  <a href="https://leonardcser.github.io/harness-lab/suite/"><strong>See the results</strong></a>
</p>

The suite plays the model provider. It serves a scripted model over the real
wire APIs (OpenAI Chat, OpenAI Responses, Anthropic Messages), gives the agent
one tool, and watches what comes back: the requests it sends and the tool calls
it runs. It never reads the agent's logs or source, and it needs no changes when
an agent changes.

Each check is a rule at one level:

| Level       | The agent...                                              | Result                  |
| ----------- | --------------------------------------------------------- | ----------------------- |
| Required    | must do it: run a tool once, send valid requests          | pass, fail              |
| Recommended | should do it: honor a retry delay, stop on a dead key     | pass, gap               |
| Optional    | may do it, and if it does, it must work: images, effort   | pass, fail, unsupported |
| Info        | does one of several fine things: how it clips long output | a short label           |

Every case comes from the [spec](SPEC.md). The suite scripts each step and
runs the same versions twice. A disagreement is unstable, not a score.

## Quick start

You need Linux and [uv](https://docs.astral.sh/uv/). Give the suite the command
that starts your agent:

```sh
uv tool install git+https://github.com/leonardcser/harness-suite
harness-suite run --start 'my-agent --print'
```

The agent gets its prompt on stdin, or where the command says `${prompt}` or
`${prompt_file}`. It finds the provider in `OPENAI_BASE_URL`, `OPENAI_API_KEY`
and `OPENAI_MODEL`, or in the same `ANTHROPIC_` names with `--api anthropic`.

The suite reads the agent's version from `--version`. It finds the agent's shell
and file tools itself: it calls what the agent offers the model, and keeps what
has the right effect.

## Test more of an agent

A recipe is one TOML file that you keep with your agent. It says how to set the
provider in a config file, connect an MCP server, continue a session or choose an
effort. Each part turns on more checks. All of them are optional.

```sh
harness-suite run --harness my-agent.toml              # the core checks, in a minute
harness-suite run --harness my-agent.toml --check all
harness-suite report results/RUN --details
```

The suite knows no agent by name. The recipes behind the
[published results](https://leonardcser.github.io/harness-lab/suite/) are in
[harness-lab](https://github.com/leonardcser/harness-lab/tree/main/harnesses).

## Docs

- [Run the suite](docs/running.md): options, limits and saved evidence
- [Write a recipe](docs/recipes.md): the format
- [Reading the results](docs/results.md): gaps, fails, unsupported and not
  measured
- [How it works](docs/internals.md): provider, scenarios and development
- [Spec](SPEC.md): grading rules and check index

## License

[MIT](LICENSE)
