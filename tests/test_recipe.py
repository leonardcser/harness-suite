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

    def test_restricted_launch_names_its_mode(self):
        for name in recipe.available():
            agent = recipe.load(name)
            if agent.supports("read-only") is True:
                self.assertTrue(agent.data["settings"]["read-only"].get("mode"), name)

    def test_prompt_flag_stays_with_its_value(self):
        for name in recipe.available():
            agent = recipe.load(name)
            if flag := agent.data.get("prompt_flag"):
                api = next(iter(agent.apis))
                options = {"json": True} if agent.supports("json") is True else {}
                launch = agent.prepare(VARIABLES, api, "none", options, "prompt", True)
                self.assertEqual(launch.argv[-2:], [flag, "prompt"], name)

    def test_settings_merge_into_a_json_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "agent.toml")
            path.write_text(
                """
name = "agent"
command = ["agent"]
[apis.chat]
[[files]]
path = "${home}/config.json"
json = { model = "${model}", agent = { build = { tools = true } } }
[[settings.temperature.files]]
path = "${home}/config.json"
json = { agent = { build = { temperature = "${value}" } } }
"""
            )
            r = recipe.load(str(path))
            files = r.prepare(VARIABLES, "chat", "none", {"temperature": 0.3}, "hi", True).files
        self.assertEqual(len(files), 1)
        written = json.loads(files[0][1])
        self.assertEqual(written, {"model": "suite-model", "agent": {"build": {"tools": True, "temperature": 0.3}}})


class Installation(unittest.TestCase):
    def test_versioned_command_can_install_without_bootstrap_script(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "agent.toml")
            path.write_text(
                'name = "agent"\ncommand = ["agent"]\nversion = "1.2.3"\n'
                '[install]\ncommand = "npm install -g agent@${version}"\n'
            )
            self.assertEqual(recipe.load(str(path)).image, "harness-suite-agent:1.2.3")


class About(unittest.TestCase):
    def test_every_recipe_says_where_its_releases_are(self):
        for name in recipe.available():
            with self.subTest(name):
                about = recipe.load(name).about
                self.assertTrue(about["title"])
                self.assertRegex(about["repo"] or "", r"^https://[\w.-]+\.[a-z]+(?:/[\w.-]+)+$")


class Servers(unittest.TestCase):
    def test_each_server_gets_its_own_entry(self):
        """Every recipe writes each MCP server it connects with its own name
        and address, so two servers never land on one entry."""
        for name in recipe.available():
            r = recipe.load(name)
            for transport in recipe.TRANSPORTS:
                if r.transport(transport) is not True:
                    continue
                servers = [
                    {"server": server, "transport": transport, "server_url": f"http://127.0.0.1:{port}/mcp"}
                    for server, port in (("alpha", 1001), ("beta", 1002))
                ]
                with self.subTest(name=name, transport=transport):
                    prepared = r.prepare(VARIABLES, r.apis[0], "mcp", {}, "hi", True, servers=servers)
                    seen = json.dumps([prepared.argv, prepared.files, prepared.environment])
                    for server in servers:
                        self.assertIn(server["server"], seen)
                        if transport != "stdio":
                            self.assertIn(server["server_url"], seen)


if __name__ == "__main__":
    unittest.main()
