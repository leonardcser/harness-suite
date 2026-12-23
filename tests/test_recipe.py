"""Recipes turn settings into a launch."""

import json
import tempfile
import unittest
from pathlib import Path

from harness_suite import recipe

VARIABLES = {
    "home": "/home",
    "workspace": "/workspace",
    "prompt_file": "/home/prompt.txt",
    "provider_url": "http://127.0.0.1:1",
    "model": "suite-model",
    "model_b": "suite-model-b",
    "context_window": 1000,
    "max_output_tokens": 100,
    "python": "python3",
    "fixture": "/suite/fixture.py",
    "fixture_dir": "/workspace/.suite",
}


def written(text: str) -> recipe.Recipe:
    """The recipe of a file with `text`."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "agent.toml")
        path.write_text(f'name = "agent"\n{text}')
        return recipe.load(path)


class Settings(unittest.TestCase):
    def test_fixed_session_api_still_allows_same_api_continuation(self):
        from harness_suite import engine
        from harness_suite.scenarios.session import Continue, SwitchApi

        agent = recipe.load(str(Path(__file__).with_name("fake.toml")))
        switch = SwitchApi("chat-to-anthropic", "chat", "native", agent)
        self.assertIsNone(engine.requirement(switch))
        agent.data["unsupported"] = {"switch-api": "Sessions keep the original API."}
        self.assertEqual(engine.requirement(switch).result, "unsupported")
        self.assertIsNone(engine.requirement(Continue("same-model", "chat", "native", agent)))

    def test_prompt_flag_stays_with_its_value(self):
        agent = written(
            'command = ["agent"]\ninput = "argv"\nprompt_flag = "-p"\n[apis.chat]\n[settings.json]\nargs = ["--json"]'
        )
        launch = agent.prepare(VARIABLES, "chat", "none", {"json": True}, "prompt", True)
        self.assertEqual(launch.argv, ["agent", "--json", "-p", "prompt"])

    def test_settings_merge_into_a_json_file(self):
        r = written("""
command = ["agent"]
[apis.chat]
[[files]]
path = "${home}/config.json"
json = { model = "${model}", agent = { build = { tools = true } } }
[[settings.temperature.files]]
path = "${home}/config.json"
json = { agent = { build = { temperature = "${value}" } } }
""")
        files = r.prepare(VARIABLES, "chat", "none", {"temperature": 0.3}, "hi", True).files
        self.assertEqual(len(files), 1)
        merged = json.loads(files[0][1])
        self.assertEqual(merged, {"model": "suite-model", "agent": {"build": {"tools": True, "temperature": 0.3}}})


class Loading(unittest.TestCase):
    def test_a_recipe_that_would_mislead_a_run_is_refused(self):
        good = 'command = ["agent"]\n[apis.chat]\n'
        for text, reason in (
            ('command = ["agent"]', "apis"),
            ('version = "1"\n' + good, "unknown keys: version"),
            (good + '[settings.read-only]\nargs = ["--plan"]', "needs a mode"),
            (good + '[mcp.stdio]\nargs = ["--mcp", "${python}"]', "needs ${server}"),
            (good + '[mcp.http]\nargs = ["--mcp", "${server}"]', "${server_url}"),
        ):
            with self.subTest(reason), self.assertRaises(ValueError) as caught:
                written(text)
            self.assertIn(reason, str(caught.exception))


class StartCommand(unittest.TestCase):
    def test_the_prompt_goes_to_stdin_unless_the_command_places_it(self):
        plain = recipe.from_command("python my_agent.py --print", "chat")
        self.assertEqual((plain.name, plain.command), ("my-agent", ["python", "my_agent.py"]))
        launch = plain.prepare(VARIABLES, "chat", "none", {}, "hello", True)
        self.assertEqual((launch.argv, launch.stdin), (["python", "my_agent.py", "--print"], "hello"))
        self.assertEqual(launch.environment["OPENAI_BASE_URL"], "http://127.0.0.1:1/v1")
        placed = recipe.from_command("agent run ${prompt}", "chat").prepare(
            VARIABLES, "chat", "none", {}, "hello", True
        )
        self.assertEqual((placed.argv, placed.stdin), (["agent", "run", "hello"], None))


if __name__ == "__main__":
    unittest.main()
