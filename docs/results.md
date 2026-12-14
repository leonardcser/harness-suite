# Reading the results

Every case comes from the [spec](../SPEC.md).

## Outcomes

| Outcome       | Meaning                                                           |
| ------------- | ----------------------------------------------------------------- |
| `pass`        | The agent did the right thing                                     |
| `fail`        | It broke a required rule or a claim it made                       |
| `gap`         | A missing safeguard, not a failure                                |
| `unsupported` | The agent says it lacks the feature                               |
| `label`       | A short note on a choice that reasonable agents make differently  |
| `skip`        | Not measured: the run did not collect the evidence the case needs |

## What counts

- A fail or gap needs harm the suite can see: a lost result, a silent failure, a
  request the local provider rejects under the tested API rules.
- How long to retry on a dead network is a label, or passes either way.
- Unsupported needs an explicit `[unsupported]` reason or an undeclared protocol
  capability. A missing recipe binding is `not configured` (`skip` in JSON).
- A grid cell with both measured and skipped cases is partial. A variant with
  skipped cases counts as not fully measured and can also count as a finding,
  but cannot count as a full pass.
- A finding of absence, such as a result that never came, needs the agent to
  have ended. If the agent still ran at the deadline, it is not measured.
- `request.valid` is a required check that every case feeds. A request the real
  API would reject fails it, unless the case provokes that rule on purpose.

## Core and controls

A run without filters is the core: the check variants in `runner.CORE`, the same
for every agent. Every check that can fail, in the core or not, has a test with
a defective agent that it catches.

Every run measures each check variant once per agent. Each agent has a home
route: its first API and tool source, the suite's MCP server first, where both
controls can run. A case runs there, or on the first route that carries it, such
as an API that only one check reads. `--api` and `--tools` narrow the routes.

The controls run first on the home route. An agent whose plain prompt
(`cli.answer` `unicode`) gives no verdict, or whose plain tool call
(`tools.round-trip` `text`) does not pass, is left out of the results; the
reason is in `run.json` under `excluded`. On any other route that tool cases
use, the plain tool call runs first too, and if it does not pass, those cases
are not measured.
