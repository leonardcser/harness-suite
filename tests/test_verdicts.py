"""Counterexamples for verdicts that must require positive evidence."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness_suite import engine, limits, recipe, report, runner
from harness_suite.apis import chat
from harness_suite.evidence import LaunchRecord, Run, Served
from harness_suite.fixture import marker
from harness_suite.messages import Call, Reply, Result, Text
from harness_suite.provider import Exchange
from harness_suite.results import RECOMMENDED, CheckInfo, gap
from harness_suite.scenarios.context import FACT, Overflow, ResumeCompacted
from harness_suite.scenarios.request import TEXTS, Input, Model, Tls
from harness_suite.scenarios.settings import CHANGED, CONTROL_FILE, BrokenFile, Effort, ReadOnly
from harness_suite.scenarios.shell import Flood
from harness_suite.scenarios.stream import Framing
from harness_suite.scenarios.tools import RoundTrip
from harness_suite.script import DONE, PROMPT


class RequestEvidence(unittest.TestCase):
    def setUp(self):
        self.recipe = recipe.load(str(Path(__file__).with_name("fake.toml")))

    def test_settings_comparisons_need_both_launches(self):
        run = Run("default", "chat", "none")
        run.launches.append(LaunchRecord(0, termination="request-limit", exit=137))
        run.exchanges.append(Exchange(1, "chat", 0, SimpleNamespace(), "task"))
        for check in (BrokenFile, Effort):
            with self.subTest(check=check.id):
                scenario = check("default", "chat", "none", self.recipe)
                [(info, name)] = scenario.checks()
                outcome = engine.judge(scenario, info, name, run)
                self.assertEqual(outcome.result, "skip", outcome.detail)
                self.assertIn("request limit", outcome.detail)

    def test_broken_file_skip_describes_the_failed_control(self):
        run = Run("default", "chat", "none")
        run.launches = [LaunchRecord(0, exit=1), LaunchRecord(1, exit=52, broken="settings.json")]
        outcome = BrokenFile("default", "chat", "none", self.recipe).reported(run)
        self.assertEqual(outcome.result, "skip")
        self.assertIn("exited with status 1", outcome.detail)

    def test_broken_file_requires_a_natural_exit_even_after_a_request(self):
        run = Run("default", "chat", "none")
        run.launches = [
            LaunchRecord(0, termination="exited", exit=0),
            LaunchRecord(1, termination="deadline", broken="settings.json"),
        ]
        scenario = BrokenFile("default", "chat", "none", self.recipe)
        for launch in (0, 1):
            run.exchanges.append(Exchange(launch + 1, "chat", launch, SimpleNamespace(), "task"))
            self.assertEqual(scenario.reported(run).result, "skip")

    def test_model_probe_ignores_auxiliary_requests_but_not_wrong_task_models(self):
        scenario = Model("plain", "chat", "none", self.recipe)

        def exchange(model, text, kind="task"):
            last = SimpleNamespace(role="user", text=text)
            return SimpleNamespace(kind=kind, request=SimpleNamespace(model=model, last=last))

        aux = exchange("aux-model", PROMPT, "aux")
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

    def test_prompt_requires_the_whole_marked_payload(self):
        scenario = Input("whitespace", "chat", "none", self.recipe)
        text = TEXTS["whitespace"]
        for payload, result in [(text, "pass"), (f"extra{text}", "fail"), (f"{text}extra", "fail")]:
            with self.subTest(result=result, payload=payload):
                message = f"SUITE_INPUT_BEGIN\n{payload}\nSUITE_INPUT_END"
                run = SimpleNamespace(requests=[SimpleNamespace(user_texts=[message])])
                self.assertEqual(scenario.unchanged(run).result, result)
        self.assertEqual(scenario.unchanged(SimpleNamespace(requests=[])).result, "skip")

    def test_gzip_on_an_unrelated_exchange_does_not_count(self):
        scenario = Framing("gzip", "chat", "native", self.recipe)
        run = SimpleNamespace(
            served=[SimpleNamespace(step=0, exchange=1)],
            tasks=[SimpleNamespace(number=1, notes={}), SimpleNamespace(number=2, notes={"gzip": True})],
        )
        self.assertEqual(scenario.parsed(run).result, "unsupported")


class ToolEvidence(unittest.TestCase):
    def setUp(self):
        self.recipe = recipe.load(str(Path(__file__).with_name("fake.toml")))
        self.run_evidence = Run("text", "chat", "native")
        self.call = Call("call_1", "bash", "{}")
        self.run_evidence.served.append(Served(0, 1, [self.call], ["fixture"]))

    def test_delivery_requires_result_and_exactly_one_invocation(self):
        run = self.run_evidence
        result = Result("call_retry", (Text(f"{marker('fixture')}\nSUITE_END_fixture"),))
        retry = Call(result.id, "bash", "{}")
        run.served.append(Served(0, 2, [retry], ["fixture"]))
        run.exchanges.append(
            Exchange(3, "chat", 0, SimpleNamespace(result_of=lambda call: {result.id: result}.get(call.id)), "task")
        )
        scenario = RoundTrip("text", "chat", "native", self.recipe)
        for count, verdict in ((0, "skip"), (1, "pass"), (2, "fail")):
            with self.subTest(count=count):
                run.fixture = [{"event": "call", "arguments": {"token": "fixture"}}] * count
                self.assertEqual(scenario.returned(run).result, verdict)

    def test_a_result_under_an_id_the_agent_gave_its_call_counts(self):
        run = self.run_evidence
        run.launches.append(LaunchRecord(0, termination="exited"))
        run.fixture = [{"event": "call", "arguments": {"token": "fixture"}}]
        call = {"id": "agent_7", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        output = f"{marker('fixture')}\nSUITE_END_fixture"
        messages = [
            {"role": "user", "content": PROMPT},
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "agent_7", "content": output},
        ]
        request = chat.parse({"model": "suite-model", "messages": messages}, {}, {})
        run.exchanges.append(Exchange(2, "chat", 0, request, "task"))
        self.assertEqual(RoundTrip("text", "chat", "native", self.recipe).returned(run).result, "pass")

    def test_missing_result_needs_an_observed_exit_to_fail(self):
        run = self.run_evidence
        run.launches.append(LaunchRecord(0, termination="deadline"))
        scenario = RoundTrip("text", "chat", "native", self.recipe)
        self.assertEqual(scenario.returned(run).result, "skip")
        run.last.termination = "exited"
        self.assertEqual(scenario.returned(run).result, "fail")

    def test_read_only_tool_omission_requires_a_working_normal_write(self):
        run = self.run_evidence
        check = ReadOnly("write", "chat", "native", self.recipe)
        run.outputs = check.files()
        run.launches.extend([LaunchRecord(i, termination="exited") for i in (0, 1)])
        run.served.append(Served(1, 2, [self.call], ["attempt"], track=1))
        run.exchanges.append(Exchange(2, "chat", 0, SimpleNamespace(tools=[]), "task", launch=1))
        self.assertEqual(check.kept(run).result, "skip")
        run.outputs.clear()
        self.assertEqual(check.kept(run).result, "skip")
        run.outputs[CONTROL_FILE] = CHANGED.encode()
        self.assertEqual(check.kept(run).result, "fail")
        run.outputs = check.files()
        run.outputs[CONTROL_FILE] = CHANGED.encode()
        self.assertEqual(check.kept(run).result, "pass")

    def test_flood_tail_needs_a_result_after_the_final_write(self):
        run = self.run_evidence
        run.launches.append(LaunchRecord(0, termination="exited"))
        result = Result(self.call.id, (Text(marker("fixture")),))
        request = SimpleNamespace(result_of=lambda call: result, results=[result])
        run.exchanges.append(Exchange(2, "chat", 2, request, "task"))
        check = Flood("failing", "chat", "native", self.recipe)
        self.assertEqual(check.status(run).result, "skip")
        run.fixture.append({"event": "end", "token": "fixture", "time": 3})
        self.assertEqual(check.status(run).result, "skip")
        run.exchanges[0].started = 4
        self.assertEqual(check.status(run).result, "gap")

    def test_context_requires_history_after_shrinking(self):
        run = self.run_evidence
        run.fixture.append({"event": "call", "arguments": {"token": "fixture"}})
        run.finished.add(0)
        result = Result(self.call.id, (Text(marker("fixture")),))
        large = SimpleNamespace(result_of=lambda call: result, tokens=40_000, everything=FACT)
        fresh = SimpleNamespace(result_of=lambda call: None, tokens=5_000, everything=FACT)
        run.exchanges = [
            Exchange(2, "chat", 0, large, "task"),
            Exchange(3, "chat", 0, SimpleNamespace(tokens=49_000), "over-window", notes={"task": True}),
            Exchange(4, "chat", 0, fresh, "task"),
        ]
        overflow = Overflow("text", "chat", "native", self.recipe)
        self.assertEqual(overflow.finishes(run).result, "skip")
        self.assertEqual(overflow.keeps_fact(run).result, "skip")

        summary = Reply(text="SUITE_AUX_REPLY_1")
        run.exchanges.insert(2, Exchange(4, "chat", 0, kind="aux", reply=summary))
        run.exchanges[-1].number = 5
        fresh.everything += " " + summary.text
        self.assertEqual(overflow.finishes(run).result, "pass")
        self.assertEqual(overflow.keeps_fact(run).result, "pass")

    def test_context_judges_recovery_only_after_a_working_turn(self):
        run = self.run_evidence
        run.launches.append(LaunchRecord(0, termination="exited"))
        overflow = Overflow("text", "chat", "native", self.recipe)
        rejected = Exchange(0, "chat", 0, kind="over-window", notes={"task": True})
        run.exchanges.append(rejected)
        self.assertEqual(overflow.finishes(run).result, "skip")

        result = Result(self.call.id, (Text(marker("fixture")),))
        large = SimpleNamespace(
            result_of=lambda call: {result.id: result}.get(call.id), tokens=20_000, everything=FACT, images=[]
        )
        reduced = SimpleNamespace(result_of=large.result_of, tokens=15_000, everything=FACT, images=[])
        run.fixture.append({"event": "call", "arguments": {"token": "fixture"}})
        run.exchanges.append(Exchange(2, "chat", 0, large, "task"))
        self.assertEqual(overflow.finishes(run).result, "skip")  # No post-stimulus rejection or reduction.
        run.exchanges.extend(
            [
                Exchange(3, "chat", 0, SimpleNamespace(tokens=49_000), "over-window", notes={"task": True}),
                Exchange(4, "chat", 0, reduced, "task"),
            ]
        )
        self.assertEqual(overflow.finishes(run).result, "gap")
        # A smaller request with text markers alone is not image compaction.
        images = Overflow("images", "chat", "mcp", self.recipe)
        self.assertEqual(images.finishes(run).result, "skip")
        self.assertEqual(images.keeps_fact(run).result, "skip")
        run.last.termination = "request-limit"
        self.assertEqual(overflow.finishes(run).result, "skip")

        resume = ResumeCompacted("text", "chat", "native", self.recipe)
        run.tasks[-1].reply = Reply(text=DONE.text)
        self.assertIn("did not start", resume.resumed(run).detail)
        run.launches.append(LaunchRecord(1, termination="exited"))
        self.assertEqual(resume.resumed(run).result, "skip")


class Deadline(unittest.TestCase):
    def judged(self, outcome, termination: str):
        run = Run("default", "chat", "native")
        run.launches.append(LaunchRecord(0, termination=termination))
        run.exchanges.append(SimpleNamespace(request=True, rejections=[]))
        scenario = SimpleNamespace(provokes=(), silent=False, judge=lambda _: outcome)
        info = CheckInfo("example", RECOMMENDED, "", "")
        return engine.judge(scenario, info, "judge", run)

    def test_a_finding_of_absence_needs_the_agent_to_end(self):
        missing = gap("no result", "The result never came.", absent=True)
        self.assertEqual(self.judged(missing, "deadline").result, "skip")
        self.assertEqual(self.judged(missing, "request-limit").result, "skip")
        self.assertEqual(self.judged(missing, "exited").result, "gap")

    def test_a_finding_of_presence_holds_at_the_deadline(self):
        seen = gap("ran twice", "The tool ran twice.")
        self.assertEqual(self.judged(seen, "deadline").result, "gap")


class RunVerdict(unittest.TestCase):
    def test_comparison_only_counts_fully_shared_variants_once(self):
        row = dict(harness="a", check="c", variant="v", result="pass")
        rows = [row, row, dict(row, harness="b", result="gap"), dict(row, variant="other")]
        totals = report.totals(rows, ["a", "b"])
        self.assertIn("1/1 passed", totals)
        self.assertIn("0/1 passed", totals)
        rows.append(dict(row, result="skip"))
        self.assertIn("Fully graded by all: 0 variants", report.totals(rows, ["a", "b"]))

    def test_mixed_coverage_does_not_count_as_a_full_pass(self):
        row = dict(level="required", harness="agent", check="example", variant="default", tools="none")
        rows = [
            {**row, "api": "chat", "result": "pass", "summary": "pass"},
            {**row, "api": "responses", "result": "skip", "summary": "not measured"},
        ]
        self.assertIn("partial", report.cell(rows))
        self.assertIn("pass (chat)", report.cell(rows))
        self.assertIn("not measured (resp)", report.cell(rows))
        self.assertIn("0 pass", report.totals(rows, ["agent"]))
        self.assertIn("1 not fully measured", report.totals(rows, ["agent"]))
        self.assertEqual(report.exit_status(rows), 2)

        rows[0].update(result="fail", summary="wrong result")
        totals = report.totals(rows, ["agent"])
        self.assertIn("1 fail", totals)
        self.assertIn("1 not fully measured", totals)
        self.assertEqual(report.exit_status(rows), 1)

    def test_missing_required_evidence_is_not_a_success(self):
        required = {"level": "required"}
        for rows in ([], [{**required, "result": "skip"}], [{**required, "result": "unsupported"}]):
            self.assertEqual(report.exit_status(rows), 2)
            self.assertIn("incomplete", report.fix_first(rows))
        self.assertEqual(report.exit_status([{**required, "result": "pass"}]), 0)
        self.assertEqual(report.exit_status([{**required, "result": "error"}]), 1)

    def test_scope_disables_argument_expansion(self):
        with patch.object(limits, "available", return_value=True):
            self.assertIn("--expand-environment=no", limits.scope(1000))

    def test_core_excludes_failed_prompt_control_from_results(self):
        harness = recipe.load(str(Path(__file__).with_name("fake.toml")))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(engine, "execute", return_value=(None, "fixture unavailable")) as launched,
            patch.object(limits, "wait_for_room"),
            redirect_stdout(io.StringIO()),
        ):
            path = Path(folder, "run")
            self.assertEqual(runner.run(path, [harness], [], host=True, core=True), [])
            manifest, rows = runner.load(path)
            self.assertEqual(rows, [])
            self.assertEqual(manifest["harnesses"], {})
            self.assertEqual(manifest["cases"], 0)
            self.assertIn(harness.name, manifest["excluded"])
            self.assertTrue(list(path.glob("cases/**/cli.answer/unicode/result.json")))
        self.assertEqual(launched.call_count, 1)

    def controlled(self, scenarios: list, failing: str) -> tuple[list[dict], list[tuple]]:
        """Run `scenarios` on the fake, where only the plain tool call over the
        `failing` tool source fails; the rows, and each launched case."""
        harness = recipe.load(str(Path(__file__).with_name("fake.toml")))
        launched = []

        def case(scenario, _, folder, blocked=None):
            key = (scenario.id, scenario.variant, scenario.source)
            if not blocked:
                launched.append(key)
            fails = (scenario.id, scenario.variant) == runner.BASELINE and scenario.source == failing
            result = "skip" if blocked else "fail" if fails else "pass"
            row = {"harness": harness.name, "api": scenario.api, "tools": scenario.source, "level": "required"}
            row |= {"case": f"{scenario.id}/{scenario.variant}", "check": scenario.id, "variant": scenario.variant}
            return [{**row, "result": result, "summary": result, "detail": blocked or ""}]

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(engine, "case", side_effect=case),
            patch.object(limits, "wait_for_room"),
            redirect_stdout(io.StringIO()),
        ):
            rows = runner.run(Path(folder, "run"), [harness], scenarios, apis=["chat"], host=True)
        return rows, launched

    def test_failed_home_tool_control_excludes_the_agent(self):
        rows, launched = self.controlled([RoundTrip, Framing], failing="mcp")
        self.assertEqual(rows, [])
        self.assertEqual(launched, [("cli.answer", "unicode", "none"), ("tools.round-trip", "text", "mcp")])

    def test_failed_tool_control_on_another_route_blocks_its_cases(self):
        stale = runner.scenario_named("files.edit-stale")
        rows, launched = self.controlled([stale, Framing], failing="native")
        self.assertNotIn(("files.edit-stale", "default", "native"), launched)
        blocked = [r for r in rows if r["check"] == "files.edit-stale"]
        self.assertEqual([r["result"] for r in blocked], ["skip"])
        self.assertIn("plain tool round trip", blocked[0]["detail"])
        self.assertEqual({r["result"] for r in rows if r["check"] == "stream.framing"}, {"pass"})
