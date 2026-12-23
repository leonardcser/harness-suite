"""What the suite finds out about an agent by itself."""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

from harness_suite import discover, recipe
from harness_suite.messages import Tool
from harness_suite.sandbox import Host

FAKE = Path(__file__).with_name("fake_harness.py")
TEXT = {"type": "string"}


def found(*flags: str) -> dict:
    """The tools the suite finds in the fake agent, whose recipe names none."""
    clean = recipe.load(FAKE.with_name("fake.toml"))
    data = copy.deepcopy(clean.data)
    data["command"] = [sys.executable, str(FAKE)]
    data["args"] += flags
    del data["native"]
    with tempfile.TemporaryDirectory() as folder:
        return discover.tools(recipe.Recipe(clean.source, data), lambda: Host([]), Path(folder), ["chat"])


def first(kind: str, name: str, properties: dict, required: tuple[str, ...] = ()) -> dict | None:
    """The first call to try on an agent with one tool."""
    schema = {"type": "object", "properties": properties, "required": list(required)}
    calls = discover.candidates(kind, [Tool(name, "", schema)])
    return calls[0]["arguments"] if calls else None


class Tools(unittest.TestCase):
    def test_finds_each_kind_by_its_effect(self):
        self.assertEqual({kind: spec["name"] for kind, spec in found().items()}, {k: k for k in discover.KINDS})

    def test_passes_over_a_tool_that_only_looks_right(self):
        self.assertEqual(found("--decoy-tool")["shell"]["name"], "shell")


class Candidates(unittest.TestCase):
    def test_values_go_where_the_schema_takes_them(self):
        edits = {"type": "array", "items": {"type": "object", "properties": {"oldText": TEXT, "newText": TEXT}}}
        action = {"type": "string", "enum": ["wait", "run"]}
        for kind, properties, required, wanted in (
            ("shell", {"cmd": TEXT, "why": TEXT}, ("why",), {"cmd": "${command}", "why": "suite"}),
            ("shell", {"commands": {"type": "array", "items": TEXT}}, (), {"commands": ["${command}"]}),
            ("shell", {"action": action, "command": TEXT}, ("action",), {"action": "run", "command": "${command}"}),
            ("edit", {"filePath": TEXT, "edits": edits}, (),
             {"filePath": "${path}", "edits": [{"oldText": "${old}", "newText": "${new}"}]}),
            ("read", {"path": {"anyOf": [{"type": "null"}, TEXT]}}, (), {"path": "${path}"}),
        ):  # fmt: skip
            with self.subTest(kind=kind, properties=list(properties)):
                self.assertEqual(first(kind, "tool", properties, required), wanted)

    def test_a_tool_that_lacks_a_value_is_no_candidate(self):
        self.assertIsNone(first("write", "write", {"path": TEXT}))
        self.assertIsNone(first("read", "edit", {"path": TEXT, "old": TEXT, "new": TEXT}, ("path", "old", "new")))
        self.assertIsNone(first("shell", "shell", {"command": {"type": "string", "enum": ["start", "stop"]}}))


if __name__ == "__main__":
    unittest.main()
