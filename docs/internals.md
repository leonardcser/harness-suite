# How it works

## Provider

`provider.py` serves OpenAI Chat, OpenAI Responses and Anthropic Messages
(`apis/`).

- Parses each request into one `Request` (`messages.py`).
- Asks the scripted model (`model.py`) for a `Reply` and writes it in the API's
  format, with real error bodies and headers.
- Injects stream faults: a cut, an error event, a bad event, odd SSE framing.
- Enforces selected API rules. Deliberate probes judge their own rule;
  other violations fail `request.valid`. This is not a live API test.
- Keeps state as the real APIs do: thinking signatures, encrypted reasoning,
  stored Responses items.

The model follows the tool-capable loop, even for a text-only answer. It
recognizes planted prompt markers, pending calls and checkpoints, not the
agent's instructions. Tool-free requests can quote the whole task and are
answered separately. The model counts 4 bytes as one token and enforces the
context window.

## Fixture

`fixture.py` is the one tool, as an MCP server or a shell command. Every call is
logged in `fixture-calls.jsonl`. It can run slowly, flood output, or print
invalid bytes. As an MCP server, `fixture.PROFILE` changes the protocol version,
startup logs, pagination, tool list and client requests.

## Discovery

`discover.py` meets each agent before the checks. It reads the version from
`--version`. Then it launches the agent once and looks at the tools it offers the
model. For each kind (shell, read, write, edit) it lists the calls that the tools'
parameters allow, tries them, and keeps the first with the right effect: the
fixture ran, the file's text came back, or the file changed as asked. Tool names
only set the order. The scenarios call the tools it found.

## Scenarios

A scenario is one class in `scenarios/AREA.py`: a script and its checks.

```python
class Session(Scenario):
    id = "cache.tool-loop"
    title = "Each request in a tool loop extends the one before"
    tools = True

    def script(self):
        return [use("text"), use("text"), use("text"), say("SUITE_FIRST_DONE"), use("text"), DONE]

    @check(RECOMMENDED)
    def tool_loop(self, run): ...
```

- `script()` lists the model's steps (`script.py`): call the tool, send text,
  fail, or stream with a fault.
- `launches()` starts the agent more than once to continue, switch or kill it.
- `task()` and `aside()` answer main and side requests.
- A `@check` reads only the evidence in `run` (`evidence.py`) and returns a
  result its level allows (`results.py`).

## Drivers

`drivers.py` runs the launches, one process each, one after the other.
`sandbox.py` starts agents on the host or in a container. `live.py` stops
what is left on an error or Ctrl-C.

## Develop

```sh
uv run python -m unittest discover -s tests
uv run ruff check . && uv run ruff format --check .
```

- `tests/fake_harness.py` is a small agent with flags that add one defect each.
  `DEFECTS` in `tests/test_checks.py` names one defect for every check that can
  fail or find a gap, and a test requires it: each check passes the clean agent
  and catches a broken one.
- One test runs every case on the clean fake from its recipe alone, so a new
  agent needs only its TOML file.
- `harness-suite compare RUN_A RUN_B` lists the checks whose verdict differs between
  two runs of the same agents. Investigate disagreements. Fix fixture bugs;
  retain both observations of unstable agent behavior without scoring it.
- A new check follows
  [What makes a good case](../SPEC.md#what-makes-a-good-case).
