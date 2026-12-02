"""Counterexamples for verdicts that must require positive evidence."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from harness_suite import recipe
from harness_suite.scenarios.request import Model, Tls
from harness_suite.script import PROMPT


class RequestEvidence(unittest.TestCase):
    def setUp(self):
        self.recipe = recipe.load(str(Path(__file__).with_name("fake.toml")))

    def test_model_probe_ignores_auxiliary_requests_but_not_wrong_task_models(self):
        scenario = Model("plain", "chat", "none", self.recipe)

        def exchange(model, text):
            last = SimpleNamespace(role="user", text=text)
            return SimpleNamespace(request=SimpleNamespace(model=model, last=last))

        aux = exchange("aux-model", "Make a title")
        right = exchange("suite-model", PROMPT)
        wrong = exchange("different-model", PROMPT)
        run = SimpleNamespace(exchanges=[aux], exit_detail=lambda: "")
        self.assertEqual(scenario.exact(run).result, "skip")
        run.exchanges.append(right)
        self.assertEqual(scenario.exact(run).result, "pass")
        run.exchanges.append(wrong)
        self.assertEqual(scenario.exact(run).result, "fail")

    def test_https_requires_completion_to_pass(self):
        scenario = Tls("trusted", "chat", "none", self.recipe)
        run = SimpleNamespace(finished_script=False, exchanges=[], handshakes_failed=[], exit_detail=lambda: "")
        self.assertEqual(scenario.trusted(run).result, "skip")
        run.handshakes_failed.append("ConnectionResetError")
        self.assertEqual(scenario.trusted(run).result, "gap")
        run.finished_script = True
        self.assertEqual(scenario.trusted(run).result, "pass")
