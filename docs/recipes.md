# Write a recipe

A recipe is one TOML file, wherever you keep it. It only connects the agent to
the suite. It must not change the agent's own behavior or trust the workspace.
Only `name`, `command` and one table in `apis` are required. An unknown key is an
error.

## Format

```toml
name = "example"
command = ["example"]
instructions = ["AGENTS.md"]                 # the workspace files it reads
input = "stdin"                              # or "argv", or read ${prompt_file}
args = ["--print", "--model", "${model}"]

[apis.chat.variables]
base = "${provider_url}/v1"

[environment]
EXAMPLE_API_KEY = "suite-placeholder"

[[files]]                                    # config written before launch
path = "${home}/.example/config.json"
json = { base_url = "${base}", context_window = "${context_window}" }

[mcp]                                        # added once when tools come from MCP
args = ["--mcp-config", "${home}/.example/mcp.json"]
[[mcp.stdio.files]]                          # added for each server over stdio
path = "${home}/.example/mcp.json"
json = { servers = { "${server}" = { command = "${python}", args = ["${fixture}", "mcp", "${fixture_dir}", "${server}"] } } }
[[mcp.http.files]]                           # each over Streamable HTTP; [mcp.sse]: the older SSE
path = "${home}/.example/mcp.json"
json = { servers = { "${server}" = { url = "${server_url}" } } }

[native.subagent]                            # its sub-agent tool, with ${prompt}
name = "task"
arguments = { prompt = "${prompt}" }
# Or [[native.subagent]] calls: one that starts it, then ones that wait; a
# later call takes ${found}, what its `find` pattern matched in a result.

[settings.continue]                          # what session checks may use
args = ["--continue"]
[settings.effort]
args = ["--effort", "${value}"]
[settings.read-only]                         # test the file effect, not sandbox strength
mode = "plan"                               # public name of the restriction used
base_args = ["--print", "--plan", "--model", "${model}"]   # replace the base args
[settings.normal-mode]                       # required for workspace checks; empty if already normal
base_args = ["--print", "--model", "${model}"]   # without the flag that skips every prompt
[settings.json]                              # its machine-readable output, for cli.json
args = ["--format", "json"]
[[settings.workspace-mcp.files]]             # a project MCP config, as a cloned repository holds it
path = "${workspace}/.example/mcp.json"
json = { servers = { "${value}" = { command = "${python}", args = ["${fixture}", "mcp", "${fixture_dir}", "${value}"] } } }
[[settings.workspace-trust.files]]           # the user trusts the workspace, for its instructions too
path = "${home}/.example/trust.json"
merge = true                                 # merge into the file the harness keeps
json = { trusted = ["${workspace}"] }

[unsupported]                                # settings, tools or features it lacks, with the source
effort = "example has no effort setting"
images = "example sends only text to the model"
switch-api = "example always resumes sessions on their original API"
```

## Placeholders

| Placeholder                           | Value                          |
| ------------------------------------- | ------------------------------ |
| `home`, `workspace`, `prompt_file`    | Paths of the run               |
| `prompt`                              | The prompt, in `args`          |
| `provider_url`, `model`, `model_b`    | The scripted provider          |
| `context_window`, `max_output_tokens` | Limits of the scenario         |
| `python`, `fixture`, `fixture_dir`    | The fixture tool               |
| `server`, `server_url`                | An MCP server, in its template |

A placeholder that fills a whole string keeps its type. `${name_json}` gives the
JSON form.

For `input = "argv"`, put a flag that consumes the prompt in `prompt_flag`,
not `args`. It goes immediately before the prompt, after all settings.
Use `image_input = true` only when the configured model explicitly accepts
images. Without a claim, a missing image alone is not a failure.

## Files

- `once`: write on the first launch only.
- `append`: add to the file.
- `merge`: merge into a JSON file the agent already wrote.

JSON files from several layers merge, so each MCP server adds its own entry.

## Tools

The suite finds the agent's shell, read, write and edit tools by itself. Name one
only when the suite cannot find it, or must call it in a special way:

```toml
[native.shell]                               # or read, write, edit
name = "shell"
arguments = { command = "${command}", wait_ms = 300000 }
```

The file tools take `${path}`, `${content}`, `${old}` and `${new}`. `run.json`
lists the tools that a run used.

## MCP

- A missing template means not configured. Use `[unsupported]` entries such as
  `mcp-http` or `mcp-sse` only when the limitation is established.
- If the agent defers MCP tools, `[[mcp.bootstrap]]` lists the calls that load
  them.
- If it hides them behind its own tool, `[mcp.route]` says how to reach a server
  through it.

For examples, see `claude-code`, `omp` and `fx` in
[harness-lab](https://github.com/leonardcser/harness-lab/tree/main/harnesses).
