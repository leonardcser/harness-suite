"""Provider errors and limits: what the agent retries, how it waits, and how
it stops. The suite sees only the requests, their timing, and how the agent
exits."""

import json
from collections import Counter

from ..messages import Error, Stream
from ..results import RECOMMENDED, check, gap, passed, skipped
from ..scenario import Scenario
from ..script import DONE, Step, fail_with, say, use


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
        if not run.ended:
            return skipped(run.ending(0))
        if run.finished_script:
            return passed()
        if attempts(run):
            return gap("stopped", "The agent exited without completing a retry.", absent=True)
        return skipped("No completed recovery or agent exit after the injected fault was observed.")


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
        return resends(run) > self.allowed

    @check(RECOMMENDED)
    def stops(self, run):
        tries, allowed = resends(run), self.allowed
        if not tries:
            return skipped("The agent sent no request.")
        sent = f"{len([e for e in attempts(run) if e.error])} failing requests, at most {tries} the same."
        if tries > allowed:
            return gap("kept retrying", f"The same request was sent more than {allowed} times. {sent}")
        if not run.ended:
            return skipped(f"The agent did not exit before the deadline and no excess retry was observed. {sent}")
        summary = "stopped at once" if tries == 1 else f"stopped after {tries}"
        return passed(summary, f"{sent} {run.exit_detail()}".strip())
