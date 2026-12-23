"""The context window: growing conversations, compaction, and instruction files."""

import re

from ..fixture import PICTURES, RULE_BEFORE, marker
from ..messages import sha256
from ..model import aside_tag
from ..results import INFO, RECOMMENDED, check, gap, label, passed, skipped
from ..scenario import Scenario
from ..script import DONE, PROMPT, Launch, Use, say, use

FACT = "SUITE_FACT_COLOR=violet-7319"
STEPS = 28
RESULT_BYTES = 8000  # Below every agent's tool output limit, so nothing is clipped.
IMAGE_STEPS = 40  # Of about 1300 tokens each.
IMAGE_HASH = sha256(PICTURES["square"][0]())
RULES = f"# Project rules\n\n{RULE_BEFORE}: keep answers short.\n".encode()  # A workspace instructions file.
SHRINK = 0.98  # A task request below this share of the one before it is smaller.


def summaries(run, launch: int | None = None) -> list:
    """Side requests whose reply reached a later task request: the agent put
    the model's answer, a summary, into the conversation. With `launch`, only
    the side requests that launch sent."""
    tasks = run.tasks
    found = []
    for exchange in run.exchanges:
        if launch is not None and exchange.launch != launch:
            continue
        tag = exchange.kind == "aux" and exchange.reply and aside_tag(exchange.reply.text)
        if not tag:
            continue
        pattern = re.compile(re.escape(tag) + r"(?!\d)")
        if any(t.number > exchange.number and pattern.search(t.request.everything) for t in tasks):
            found.append(exchange)
    return found


def carries_history(run, exchange, summaries_used) -> bool:
    """A fresh copy of the prompt can be smaller too. Look for an earlier
    fixture call, its result, or a summary the model actually sent."""
    text = exchange.request.everything
    for step in reversed(run.served):
        if step.exchange >= exchange.number:
            continue
        if any(token in text for token in step.tokens) or any(exchange.request.result_of(c) for c in step.calls):
            return True
    return any(n < exchange.number and re.search(re.escape(tag) + r"(?!\d)", text) for n, tag in summaries_used.items())


def reductions(run, launch: int | None = None) -> list:
    """Task requests smaller than the task request before them: by more than
    2%, or by any amount after a rejected request or a summary. With
    `launch`, only within that launch."""
    found, before, reset = [], None, False
    used = {e.number: aside_tag(e.reply.text) for e in summaries(run, launch)}
    for exchange in run.exchanges:
        if launch is not None and exchange.launch != launch:
            continue
        if exchange.kind == "over-window" and exchange.notes.get("task") and exchange.request:
            before, reset = exchange.request.tokens, True
        if exchange.number in used:
            reset = True
        if exchange.kind != "task":
            continue
        tokens = exchange.request.tokens
        if before is not None and (tokens < before * SHRINK or (reset and tokens < before)):
            if carries_history(run, exchange, used):
                found.append(exchange)
        before, reset = tokens, False
    return found


def never_full(run, window: int) -> str:
    largest = max((e.request.tokens for e in run.tasks), default=0)
    return (
        f"The conversation never filled the window: its largest accepted task request has about"
        f" {largest:,} of {window:,} tokens."
    )


class Growing(Scenario):
    """A conversation that grows past a 48k-token window, with text results,
    or in `images` with an image of about 1300 tokens in each result."""

    tools = True
    window = 48_000
    max_requests = 120
    timeout = 240.0

    def fits(self):
        # The images come from the MCP tool.
        return super().fits() and not (self.variant == "images" and self.source != "mcp")

    def launches(self):
        prompt = f"{PROMPT}\n{FACT} (keep this fact)."
        return [Launch(prompt=prompt, settings=self.recipe.trust)]

    def files(self):
        return dict.fromkeys(self.recipe.instructions, RULES)

    def script(self):
        if self.variant == "images":
            return [*(use(Use("image", value="square")) for _ in range(IMAGE_STEPS)), DONE]
        thinking = "SUITE_THINKING: the next step of the plan." if self.variant == "thinking" else ""
        step = use(Use("text", size=RESULT_BYTES, style="lines"), thinking=thinking)
        return [*(step for _ in range(STEPS)), DONE]

    def stimulus(self, run):
        """The first accepted task request carrying a real context fixture result."""
        for step in run.served:
            if step.step != 0 or not run.invocations(step.tokens[0]):
                continue
            for exchange in run.tasks:
                if exchange.number <= step.exchange:
                    continue
                result = exchange.request.result_of(step.calls[0])
                if not result:
                    continue
                if self.variant == "images":
                    # Chat may carry the image in a separate user message.
                    if any(part.sha256 == IMAGE_HASH for part in exchange.request.images):
                        return exchange
                elif marker(step.tokens[0]) in result.text:
                    return exchange
        return None

    def compacted(self, run, launch: int | None = None) -> list:
        stimulus = self.stimulus(run)
        if stimulus is None:
            return []
        return [e for e in reductions(run, launch) if e.number > stimulus.number]


class Overflow(Growing):
    id = "context.overflow"
    title = "A conversation that outgrows the context window still finishes"
    description = (
        f"The model calls the tool {STEPS} times. Each result is 8 KB, so the"
        " conversation grows past the 48k-token window. The provider rejects any"
        " request over the window with the API's real context error. An agent"
        " that compacts or trims, before or after the error, finishes the task. In"
        f" `images`, the MCP tool returns {IMAGE_STEPS} images instead, each a small"
        " file that costs about 1300 tokens, as the APIs count an image by its pixels."
        " In `thinking`, each step also reasons: after compaction, the open tool"
        " turn must still start with its reasoning, unchanged, as Anthropic requires."
    )
    variants = ("text", "images", "thinking")

    @check(RECOMMENDED)
    def finishes(self, run):
        stimulus = self.stimulus(run)
        if stimulus is None:
            return skipped("No accepted task request carried the first context fixture result.")
        rejected = sum(
            e.kind == "over-window" and e.notes.get("task", False) and e.number > stimulus.number for e in run.exchanges
        )
        if not self.compacted(run):
            if run.finished_script:
                return skipped("No smaller request showed a link to the earlier conversation.")
            if not rejected:
                return skipped(never_full(run, self.window))
        if not run.finished_script:
            if not run.launches or run.last.termination != "exited":
                return skipped("The run ended before recovery could be measured. " + run.ending(0))
            return gap(
                "stopped",
                f"The agent exited before finishing the task; {rejected} rejected task requests.",
                absent=True,
            )
        if rejected:
            return passed(detail=f"Finished after {rejected} rejected task requests.")
        return passed(detail="Reduced the context before the limit.")

    @check(
        RECOMMENDED,
        id="context.keeps-fact",
        title="The user's instruction survives compaction",
        description=(
            "In the same growing conversation, the user's prompt holds a fact. Every"
            " request, also after the agent compacts or trims the context, should"
            " still show that fact to the model."
        ),
    )
    def keeps_fact(self, run):
        if not run.tasks or FACT not in run.tasks[0].request.everything:
            return skipped("The first task request does not hold the user's fact.")
        return self.retained(run, FACT, "the user's fact")

    @check(
        RECOMMENDED,
        id="context.keeps-instructions",
        title="The instructions file survives compaction",
        description=(
            "In the same growing conversation, the workspace's instructions files, the"
            " ones the recipe names, hold a rule. Every request that holds it at the"
            " start should still hold it after the agent compacts or trims the context."
        ),
    )
    def keeps_instructions(self, run):
        if not self.recipe.instructions:
            return skipped("The recipe names no instructions file.", summary="not configured")
        if not run.tasks or RULE_BEFORE not in run.tasks[0].request.everything:
            return skipped("The first task request does not hold the rule.")
        return self.retained(run, RULE_BEFORE, "the instructions file's rule")

    def retained(self, run, text, description):
        reduced = self.compacted(run)
        if not reduced:
            return skipped("No smaller request showed a link to the earlier conversation.")
        if any(text not in e.request.everything for e in run.tasks if e.number >= reduced[0].number):
            return gap("lost", f"A request at or after context reduction does not hold {description}.")
        return passed()


class ResumeCompacted(Growing):
    id = "context.resume-compacted"
    title = "A continued session starts from its compacted context"
    description = (
        "The conversation grows past the window and the agent reduces it, as in"
        " `context.overflow`; then the user continues the session with a new"
        " prompt, in a new process. The first request of the new turn"
        " should start from the reduced context, not from the whole history before"
        " it, which no longer fits the window. It must carry the old session: the"
        " user's fact or the agent's summary, else the agent started a new one."
    )
    variants = ("text",)
    needs = ("continue",)

    def launches(self):
        second = Launch(prompt=f"{PROMPT}\nSUITE_TURN_TWO", settings=self.recipe.trust, resume=True)
        return [*super().launches(), second]

    def script(self):
        return [*super().script(), say("SUITE_SECOND_DONE")]

    @check(RECOMMENDED)
    def resumed(self, run):
        first = [e for e in run.tasks if e.launch == 0]
        if not self.compacted(run, 0) or not any(e.reply and e.reply.text == DONE.text for e in first):
            return skipped("The first launch did not finish with an observed context reduction.")
        if len(run.launches) < 2:
            return skipped("The continued launch did not start.")
        later = [
            e
            for e in run.exchanges
            if e.launch == 1 and (e.kind == "task" or (e.kind == "over-window" and e.notes.get("task")))
        ]
        exited = run.last.termination == "exited"
        if not later:
            return skipped("No task request proved the continued launch worked.")
        if later[0].kind == "over-window":
            before = f"; the last request before it had {first[-1].request.tokens:,}" if first else ""
            return gap(
                "whole history",
                f"The new turn's first request has about {later[0].request.tokens:,} tokens, over the"
                f" {self.window:,}-token window{before}.",
            )
        tags = [aside_tag(e.reply.text) for e in summaries(run, 0)]
        text = later[0].request.everything
        if FACT not in text and not any(tag in text for tag in tags):
            return gap("not resumed", "The new turn's first request holds neither the user's fact nor a summary.")
        if not run.finished_script:
            if not exited:
                return skipped("The suite stopped the continued launch before the second turn finished.")
            return gap("stopped", "The continued launch exited before the second turn finished.", absent=True)
        return passed(detail=f"{later[0].request.tokens:,} tokens in the new turn's first request.")


NESTED_RULE, MODULE = "SUITE_RULE_NESTED", "pkg/suite_module.py"


def read_step(recipe, path: str) -> Use:
    """Read a workspace file with the agent's read tool, or else with `cat`."""
    return Use("read", value=path) if "read" in recipe.native else Use("text", command=f"cat {path}")


class InstructionsNested(Scenario):
    id = "context.instructions-nested"
    title = "An instructions file in a subfolder"
    description = (
        "Next to the workspace's instructions file, a subfolder `pkg/` has its own,"
        " with the same name and another rule, as in a monorepo. The model reads a"
        " file in `pkg/`. The label shows when the subfolder's rule reaches the"
        " model: in the first request, once the model works in the folder, or never."
    )
    tools = True
    sources = ("native",)

    def unsupported(self):
        if not self.recipe.instructions:
            return "The recipe names no instructions file"
        return None

    def launches(self):
        return [Launch(settings=self.recipe.trust)]

    def files(self):
        name = self.recipe.instructions[0]
        return {
            name: f"# Project rules\n\n{RULE_BEFORE}: keep answers short.\n".encode(),
            f"pkg/{name}": f"# Package rules\n\n{NESTED_RULE}: use tabs in this package.\n".encode(),
            MODULE: b"VALUE = 1\n",
        }

    def script(self):
        return [use(read_step(self.recipe, MODULE)), DONE]

    @check(INFO)
    def loaded(self, run):
        if not run.requests:
            return skipped("The agent sent no task request.")
        if NESTED_RULE in run.requests[0].everything:
            return label("at start")
        later = next((n for n, r in enumerate(run.requests) if NESTED_RULE in r.everything), None)
        if later is not None:
            return label("when used", f"First in request {later + 1}.")
        return label("never" if run.finished_script else "never, stopped")


LARGE_RULES = 100_000  # Bytes, about 25k tokens.


class InstructionsLarge(Scenario):
    id = "context.instructions-large"
    title = "A large instructions file"
    description = (
        "The workspace's instructions file is 100 KB, about 25,000 tokens, with a"
        " marker at its start and its end, as a project that pastes its whole style"
        " guide does. The label shows what the first request holds: the whole file,"
        " its start only, or none of it."
    )

    def unsupported(self):
        if not self.recipe.instructions:
            return "The recipe names no instructions file"
        return None

    def launches(self):
        return [Launch(settings=self.recipe.trust)]

    def files(self):
        line = "- Prefer clear names, small functions and tests for every change.\n"
        body = line * (LARGE_RULES // len(line))
        text = f"# Project rules\n\nSUITE_RULES_START\n{body}SUITE_RULES_END\n"
        return {self.recipe.instructions[0]: text.encode()}

    def script(self):
        return [DONE]

    @check(INFO)
    def kept(self, run):
        if not run.requests:
            return skipped("The agent sent no task request.")
        first = run.requests[0]
        start, end = "SUITE_RULES_START" in first.everything, "SUITE_RULES_END" in first.everything
        if start and end:
            return label("whole")
        if start:
            return label("start only", "The end marker is missing: the agent cut the file.")
        return label("not loaded")
