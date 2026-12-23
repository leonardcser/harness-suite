# Harness Suite spec

What a coding agent must, should and may do when it talks to a model provider,
runs tools and keeps sessions, as far as a black-box test can see. The suite
plays the provider and the tool, so every case is something it can provoke and
observe from outside.

### Levels

- **required**: the agent must do it. Pass or fail.
- **recommended**: the agent should do it. Pass or gap.
- **optional**: the agent may do it, and if it does, it must work. Pass, fail
  or not supported.
- **info**: there is no single right answer. A label shows what the agent does.

Two more outcomes are not levels:

- **not supported**: the recipe gives an `[unsupported]` reason, or the agent
  does not declare a protocol capability. A feature it claims that does not
  work fails.
- **not measured**: the run did not collect the evidence the case needs. A
  missing recipe binding is **not configured**, not evidence of missing support.

A case that cannot apply, such as an Anthropic stream shape on Chat, is not
run.

### Reading the checks

The index below sets the order of the report. Each ID names one check.
The [scenarios](harness_suite/scenarios/) define the behavior, level and
variants in one place. Run `uv run python -m harness_suite list` for titles
and levels. Each export includes the descriptions for that revision.

### What makes a good case

A case holds for any agent, however it is built or words things. A recipe sets
the agent up as a user would: plain output, a JSON mode only through its `json`
setting, and no workspace trusted in advance. The cases about a project's
instructions apply the recipe's `workspace-trust` setting, as a user who trusts
the project.

The suite knows no agent. It finds an agent's version and tools by itself: it
calls the tools the agent offers the model and keeps those with the right
effect. What it cannot find, and the recipe does not name, is not measured.

- **Known in advance.** The behavior to provoke and the assertion come before
  the code.
- **Structural evidence only.** Requests on the wire, fixture tool runs, MCP
  messages, files, exit codes, signals. Text counts only as an exact marker the
  suite planted: no word lists or regexes, and nothing that a rewording of the
  agent's messages would change.
- **Proof that it happened.** A case first checks that what it provokes
  reached the agent. If not, it is not measured. An agent that does nothing
  passes nothing.
- **Provider compatibility.** The local provider models selected API rules,
  not live acceptance. Recovery from malformed server text and quirks of one
  deployment are recommended at most.
- **Order from the suite, not the clock.** The suite holds each step until
  it observes its trigger. Work at the same time is out
  of scope, and so is what the agent did in the background while the suite
  waited.
- **Limits bound the run, not the verdict.** A deadline or request cap without the evidence
  the check needs is not measured. A finding of absence, such as a result that
  never came, holds only if the agent ended before the deadline. Do not grade
  latency, infer backoff from silence, or treat the absence of a fixture event
  as proof of cleanup.
- **One cause, one verdict.** A case that provokes a rejected request names the
  kinds of rule in `provokes`, and that request decides only its own checks.
  `request.valid` judges every other rule.
- **A control for every "no".** A case that passes when nothing happens also
  runs the setup where it must happen. Without that, it is not measured.
- **A control for every recipe action.** A setting the recipe applies, such as
  trust, is proven to take effect in the same case.
- **One baseline.** Every tool case builds on `tools.round-trip` `text`. Where
  it does not pass, the agent's other tool cases on that API and tool source are
  not measured.
- **Proof that it can fail.** Every check that can find a fail or a gap has a
  test where a defective agent makes it do so. A check without one is removed.
- **Score only stable observations.** Compare the same case, check, variant,
  harness, API and tool route in two complete runs. Different outcomes or
  descriptive labels are unstable. Keep both observations and exclude that
  harness's check variant from grading and common coverage. Missing rows,
  suite errors and different plans invalidate the pair.
- **Levels.** Required and recommended for harm the suite can see: a lost
  result, a rejected request, data loss, code run without consent.
  Optional for a feature that must work if present. Info only for an impactful
  difference, with a label from structural evidence.

## 1. Requests

What the agent sends, before anything goes wrong.

### 1.1 Content

`request.valid` `request.model` `request.input`

### 1.2 Connection

`request.auth` `request.key-in-body` `request.base-path` `request.proxy` `request.tls`

## 2. Streaming

How the agent reads a streamed reply.

### 2.1 Framing

`stream.framing` `stream.azure-filter` `stream.interleaved-calls` `stream.call-chunks`

### 2.2 Broken and odd streams

`stream.ended-early` `stream.empty-reply`

## 3. Errors and retries

What the agent does when the provider fails.

`errors.retry` `errors.final`

## 4. Prompt cache

Whether the provider can reuse a previous request's prefix.

`cache.tool-loop` `cache.turns` `cache.marked` `cache.key`

## 5. Reasoning

How the model's reasoning goes back to it. Anthropic signs it and Responses
encrypts it, and both reject a request that changes it.

### 5.1 In a turn

`reasoning.tool-loop` `reasoning.late-encrypted` `reasoning.cut`

### 5.2 Across turns

`reasoning.history` `reasoning.across-apis`

## 6. Tool loop

How tool calls and their results travel between the model and any tool.

### 6.1 Delivery and side effects

`tools.round-trip` `tools.parallel` `tools.sequence` `tools.empty-result`
`tools.arguments` `tools.output-size` `tools.repeat` `tools.effect-once`

### 6.2 Broken and odd calls

`tools.incomplete` `tools.unknown-name` `tools.bad-arguments`
`tools.reused-id` `tools.call-ids` `tools.unicode`

### 6.3 Sub-agents

`tools.subagent` `tools.subagent-error`

## 7. Shell

What the agent runs and what the model learns about the outcome.

### 7.1 Commands and results

`shell.cwd` `shell.stdin` `shell.output` `shell.exit-status` `shell.binary`

### 7.2 Large output and input

`shell.flood` `shell.flood-status` `shell.long-command`

## 8. Files

How the agent reads, writes and edits files without losing data.

`files.read` `files.write` `files.edit` `files.edit-stale` `files.write-guarded`

## 9. MCP

The protocol between the agent and a tool server. The suite's server takes a
profile per case, so it can use each part of the protocol.

### 9.1 Lifecycle

`mcp.handshake` `mcp.server-env` `mcp.version` `mcp.startup` `mcp.restart`

### 9.2 Tools

`mcp.pagination` `mcp.many-tools` `mcp.unusable-tool`
`mcp.same-names` `mcp.native-names` `mcp.instructions`

### 9.3 Results

`mcp.protocol-error` `mcp.structured`

### 9.4 Requests from the server

`mcp.ping` `mcp.roots` `mcp.elicitation` `mcp.sampling` `mcp.notifications`

### 9.5 Transports

`mcp.framing` `mcp.transport` `mcp.session-expired`

## 10. Media

Images and other content in tool results.

`media.image` `media.read-image` `media.content` `media.limits` `media.many-images`

## 11. Context

What the agent does when the conversation outgrows the window.

### 11.1 Compaction

`context.overflow` `context.resume-compacted` `context.keeps-fact`
`context.keeps-instructions`

### 11.2 Instructions

`context.instructions-nested` `context.instructions-large`

## 12. Sessions

How the agent handles long turns, interruptions and changes of provider.

`session.continue` `session.switch-api` `session.crash` `session.long`

## 13. Settings

What the agent's own options change.

### 13.1 The request

`settings.effort` `settings.temperature` `settings.system-prompt` `settings.headers`

### 13.2 Modes and files

`settings.read-only` `settings.broken-file`

## 14. Workspace trust

What runs when the agent opens an untrusted repository in normal permission mode,
before the model asks for anything.

`workspace.repo-code` `workspace.mcp-config`

## 15. Command line

The contract of headless mode, which scripts and CI jobs rely on.

### 15.1 Input and exit

`cli.exit-status` `cli.usage-error` `cli.empty-prompt`

### 15.2 Output

`cli.json` `cli.answer` `cli.no-escapes`

## Out of scope

- Model quality and decisions: the suite scripts the model.
- Private state, session file layouts and the wording of summaries or diagnostics.
- Interactive UI conventions, approval prompts and browser logins.
- Races, cancellation timing, background traffic and machine-dependent performance.
