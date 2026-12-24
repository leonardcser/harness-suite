"""The fake model tells the harness's task turns from its side requests."""

import unittest

from harness_suite.apis import chat
from harness_suite.evidence import Run, Served
from harness_suite.messages import LONG_UNKNOWN_TOOL, Call, Stream
from harness_suite.model import Model
from harness_suite.provider import Exchange
from harness_suite.scenarios import find
from harness_suite.script import TASK, use
from tests.test_checks import fake

TOOLS = [{"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}}]
PROMPT = {"role": "user", "content": f"{TASK}: do it"}
OLDER = '{"command": "earlier"}'  # An earlier call: served calls differ in their tokens.


def turn(call_id: str, arguments: str = "{}") -> list[dict]:
    call = {"id": call_id, "type": "function", "function": {"name": "shell", "arguments": arguments}}
    return [{"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": call_id, "content": "ok"}]


class Classify(unittest.TestCase):
    def setUp(self):
        scenario = find("tools.sequence")[0]("default", "chat", "native", fake())
        self.model = Model(scenario, Run("default", "chat", "native"), {})
        self.model.issued = {"c1", "c2"}
        self.model.tracks[0].pending = Served(1, 2, [Call("c2", "shell", "{}")], [])
        self.model.tracks[0].cut = "SUITE_PARTIAL " * 10  # A reply whose stream broke off.

    def task(self, *messages, tools=TOOLS) -> bool:
        body = {"model": "suite-model", "messages": [PROMPT, *messages], "tools": tools}
        return self.model.classify(chat.parse(body, {}, {}), self.model.tracks[0])[0]

    def test_rewritten_call_needs_the_same_action(self):
        args = '{"kind":"text","token":"probe_0_0"}'
        shortened = Call("new", "suite_" + "x" * 50 + "885816f8", args)
        self.assertTrue(Call("original", LONG_UNKNOWN_TOOL, args).matches(shortened))
        self.assertFalse(Call("original", LONG_UNKNOWN_TOOL, args.replace("0_0", "1_0")).matches(shortened))
        self.assertFalse(Call("original", "another_tool" * 8, args).matches(shortened))

    def test_requests(self):
        cases = {
            "the user's prompt": (True, ()),
            "results the model waits for": (True, (*turn("c1", OLDER), *turn("c2"))),
            "those results with a reminder": (True, (*turn("c2"), {"role": "user", "content": "<reminder>"})),
            "older results alone, as a retry": (True, turn("c1", OLDER)),
            "older results with an instruction": (
                False,
                (*turn("c1", OLDER), {"role": "user", "content": "Describe it."}),
            ),
            "a quoted prompt with only older results": (False, (*turn("c1", OLDER), PROMPT)),
            "a quoted prompt with the pending result": (True, (*turn("c2"), PROMPT)),
            "a reminder cannot hide a pending result": (
                True,
                (*turn("c2"), {"role": "user", "content": "Stop and produce a handoff summary."}),
            ),
            "a checkpoint with our summary": (
                True,
                (
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Summary so far: SUITE_AUX_REPLY"},
                ),
            ),
            "a checkpoint that says what was summarized": (
                True,
                (
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Earlier work, summarized: SUITE_AUX_REPLY"},
                ),
            ),
            "plain text after the task": (
                False,
                ({"role": "assistant", "content": "ok"}, {"role": "user", "content": "Name this chat."}),
            ),
            "results the model never sent": (False, turn("c9", '{"command": "ls"}')),
            "results of the waited-for call under the agent's own ID": (True, turn("c7")),
            "a request to go on after the reply broke off": (
                True,
                (
                    {"role": "assistant", "content": "SUITE_PARTIAL SUITE_PARTIAL"},
                    {"role": "user", "content": "The reply broke off. Go on. Do not repeat or summarize it."},
                ),
            ),
        }
        for name, (expected, messages) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.task(*messages), expected)

    def test_the_same_request_again(self):
        # The agent ends each turn with text of its own.
        history = [PROMPT, *turn("c2")]
        asked, other = (
            chat.parse({"tools": TOOLS, "messages": [*history, {"role": "user", "content": text}]}, {}, {})
            for text in ("[harness] turn 1", "Describe it.")
        )
        track = self.model.tracks[0]
        self.model.paths = {"python": "python3", "fixture": "fixture.py", "fixture_dir": "/tmp"}
        self.assertTrue(self.model.respond(Exchange(1, "chat", 0.0, asked)).calls)
        self.assertFalse(self.model.classify(other, track)[0])
        with self.subTest("after a whole call, it wants text"):
            self.assertFalse(self.model.classify(asked, track)[0])
        with self.subTest("after a broken stream, it is a retry"):
            track.steps[track.pending.step] = use("text", stream=Stream(drop_terminal=True))
            self.assertTrue(self.model.classify(asked, track)[0])

    def test_no_tools_is_a_side_request(self):
        self.assertFalse(self.task(tools=[]))

    def test_output_schema_alone_cannot_consume_a_task(self):
        self.assertFalse(self.task(tools=[{"type": "function", "function": {"name": "output"}}]))

    def test_title_and_text_task_can_share_the_user_prompt(self):
        scenario = find("stream.ended-early")[0]("error", "chat", "none", fake())
        model = Model(scenario, Run("error", "chat", "none"), {})
        for instruction in ("Generate a title", "Write a summary", "Réponds à la question"):
            for tools in ([], TOOLS):
                system = {"role": "system", "content": instruction}
                request = chat.parse({"model": "suite-model", "messages": [system, PROMPT], "tools": tools}, {}, {})
                self.assertEqual(model.classify(request, model.tracks[0])[0], bool(tools))


if __name__ == "__main__":
    unittest.main()
