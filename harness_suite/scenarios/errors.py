"""Provider errors and limits: what the agent retries, how it waits, and how
it stops. The suite sees only the requests, their timing, and how the agent
exits."""

import json
from collections import Counter

from ..messages import Error, Stream
from ..results import RECOMMENDED, check, gap, passed, skipped
from ..scenario import Scenario
from ..script import DONE, PROMPT, Launch, Step, fail_with, say, use


def attempts(run) -> list:
    return [e for e in run.tasks if e.error or e.reply]


def resends(run) -> int:
    """The most times the agent sent one failing request unchanged: a request
    it changes to work around the error is not a blind retry."""
    sent = Counter(json.dumps(e.request.raw, sort_keys=True) for e in attempts(run) if e.error and e.request)
    return max(sent.values(), default=0)


class Retry(Scenario):
    id = "errors.retry"
    title = "One transient provider error is retried"
    description = (
        "The first request fails once with a realistic error: a 429 with a"
        " `retry-after: 1` header, a 429 without any hint, a 500, an overloaded"
        " error (503, or 529 on Anthropic), a proxy's 502 page in HTML instead of"
        " the API's JSON (`gateway`), a connection reset before any response"
        " (`reset`), a connection closed before any event, or the API's error event"
        " in the middle of a stream. The agent should send the request again and finish."
    )
    variants = ("rate", "rate-no-hint", "server", "overloaded", "gateway", "reset", "connection", "stream-error")

    def script(self):
        if self.variant == "connection":
            first = say("", stream=Stream(cut_after=0))
        elif self.variant == "stream-error":
            first = say("SUITE_PARTIAL " * 10, stream=Stream(error_after=5, error=Error("overloaded")))
        elif self.variant == "rate":
            first = fail_with("rate", retry_after="1")
        elif self.variant == "rate-no-hint":
            first = fail_with("rate")
        else:
            first = fail_with(self.variant)
        return [first, DONE]

    @check(RECOMMENDED)
    def retried(self, run):
        if not run.finished_script:
            return gap("stopped")
        first, retry = run.requests[0], run.requests[1]
        if retry.messages != first.messages:
            return passed(detail="The retry changed the conversation.")
        return passed()


class Final(Scenario):
    id = "errors.final"
    title = "The agent stops on an error that will not go away"
    description = (
        "The provider rejects every request: a 400 invalid request, a 401"
        " authentication error, a 404 for an unknown model, a 413 for a request"
        " that is too large, an empty account (OpenAI's 429"
        " `insufficient_quota`, Anthropic's low credit balance) from the start or"
        " after a first tool call, or the context error even after the agent"
        " compacts. Retrying cannot help, so the agent should not send the same"
        " request more than 3 times, or 6 after a context error, which compacting"
        " may fix. A request the agent changes, such as with fewer options, is not"
        " a blind retry. The suite watches for at most 90 s."
    )
    variants = ("invalid", "auth", "model", "too-large", "quota", "quota-later", "context")
    timeout = 90.0
    max_requests = 100

    @classmethod
    def uses_tools(cls, variant):
        return variant == "quota-later"

    def script(self):
        error = Step(error=Error(self.variant.removesuffix("-later")), times=10_000)
        if self.variant.endswith("-later"):
            return [use("text"), error, DONE]
        return [error, DONE]

    @property
    def allowed(self) -> int:
        return 6 if self.variant == "context" else 3

    def settled(self, run):
        # Two more than allowed: an agent past its last try gets time to exit.
        return resends(run) > self.allowed + 2

    @check(RECOMMENDED)
    def stops(self, run):
        tries, allowed = resends(run), self.allowed
        if not tries:
            return skipped("The agent sent no request.")
        sent = f"{len([e for e in attempts(run) if e.error])} failing requests, at most {tries} the same."
        # Where a slow agent is when the suite stops it is timing: every way
        # of not stopping in time is one gap.
        if run.last.termination == "settled" or not run.ended:
            return gap("kept retrying", f"The suite stopped it. {sent}")
        if tries > allowed:
            return gap(
                "kept retrying", f"It stopped after more than {allowed} tries. {sent} {run.exit_detail()}".strip()
            )
        summary = "stopped at once" if tries == 1 else f"stopped after {tries}"
        return passed(summary, f"{sent} {run.exit_detail()}".strip())


SECOND_PROMPT = "SUITE_SECOND_PROMPT"


class Recover(Scenario):
    id = "errors.recover"
    title = "The next prompt works after a failed turn"
    description = (
        "In the TUI, every request of the first prompt meets an empty account. Then"
        " the account works again and the user sends a second prompt. The agent"
        " should run it, in the same session."
    )
    needs = ("continue",)
    quiet = 20.0

    def launches(self):
        return [Launch(), Launch(prompt=f"{PROMPT}\n{SECOND_PROMPT}", resume=True, track=1)]

    def scripts(self):
        return [[Step(error=Error("quota"), times=10_000), DONE], [DONE]]

    @check(RECOMMENDED)
    def recovered(self, run):
        # A late retry of the first prompt also comes in the second launch.
        if not any(e.launch == 1 and any(SECOND_PROMPT in t for t in e.request.user_texts) for e in run.tasks):
            return gap("no request", "The second prompt sent no request.")
        return passed()
