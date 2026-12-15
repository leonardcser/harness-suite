import json
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from dev import paired


class Release(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.object(paired.runner, "commit", return_value="a" * 40))
        self.enterContext(patch.object(paired.runner, "source_hash", return_value="b" * 64))
        self.enterContext(patch.object(paired.recipe, "available", return_value=["test"]))
        self.enterContext(
            patch.object(paired, "full_plan", return_value=({("test", "chat", "none", "c/a", "c", "a")}, {}))
        )
        self.enterContext(patch.object(paired.report, "export", side_effect=lambda manifest, rows: rows))
        self.run_suite = self.enterContext(patch.object(paired.subprocess, "run", side_effect=self.launch))
        self.repeat = "fail"
        self.primary = Path("results/2026-01-01.json")

    def launch(self, command):
        path = Path(command[-1])
        path.mkdir(parents=True)
        result = self.repeat if path.name.endswith("-repeat") else "fail"
        manifest = dict(
            started="start", finished="end", commit="a" * 40, source_sha256="b" * 64, cases=1, harnesses={"test": {}}
        )
        row = dict(
            harness="test",
            api="chat",
            tools="none",
            case="c/a",
            check="c",
            variant="a",
            result=result,
            level="required",
        )
        if result != "skip":
            row["artifact"] = "cases/test/chat/none/c/a"
            folder = path / row["artifact"]
            (folder / "provider").mkdir(parents=True)
            (folder / "provider/trace.jsonl").touch()
            (folder / "launch-0.json").write_text(json.dumps({"termination": "exited"}))
            (folder / "result.json").write_text(json.dumps([dict(row, artifact=str(folder))]))
        (path / "run.json").write_text(json.dumps(manifest))
        (path / "results.jsonl").write_text(json.dumps(row))
        return paired.subprocess.CompletedProcess(command, paired.report.exit_status([row]))

    def test_selected_pair_verifies_only_requested_recipes(self):
        with (
            patch.object(paired.recipe, "available", return_value=["test", "other"]),
            patch.object(paired.report, "export", side_effect=lambda m, rows: {"run": {}, "rows": rows}),
        ):
            paired.main(self.primary.stem, ["test"])
        for call in self.run_suite.call_args_list:
            self.assertIn("--harness", call.args[0])
            self.assertNotIn("other", call.args[0])
        run = json.loads(self.primary.read_bytes())["run"]
        self.assertEqual(run["selection"], ["test"])

    def test_invalid_selection_stops_before_launch(self):
        for names in (["unknown"], ["test", "test"]):
            with self.assertRaises(SystemExit):
                paired.main(self.primary.stem, names)
        self.run_suite.assert_not_called()

    def test_matching_findings_export_both_runs_once(self):
        paired.main(self.primary.stem)
        self.assertEqual(self.run_suite.call_count, 2)
        self.assertEqual(self.primary.read_bytes(), self.primary.with_name("2026-01-01-repeat.json").read_bytes())
        with self.assertRaises(SystemExit):
            paired.main(self.primary.stem)
        self.assertEqual(self.run_suite.call_count, 2)

    def test_disagreement_preserves_both_exports_without_picking_a_winner(self):
        self.repeat = "skip"
        paired.main(self.primary.stem)
        first = json.loads(self.primary.read_bytes())
        repeat = json.loads(self.primary.with_name("2026-01-01-repeat.json").read_bytes())
        resolved = paired.compare.paired_rows(first, repeat)
        self.assertEqual(resolved[0]["result"], "unstable")
        self.assertEqual([first[0]["result"], repeat[0]["result"]], ["fail", "skip"])

    def test_unstable_needs_two_distinct_observations_of_the_same_row(self):
        row = dict(
            harness="test", api="chat", tools="none", case="c/a", check="c", variant="a", result="label", summary="one"
        )
        for rows in (
            [],
            [row, row],
            [dict(row, variant="b")],
            [dict(row, api="responses")],
            [dict(row, result="unstable")],
        ):
            with self.assertRaises(SystemExit):
                paired.compare.paired_rows([row], rows)
        self.assertEqual(paired.compare.paired_rows([row], [dict(row, summary="two")])[0]["result"], "unstable")

    def test_tool_evidence_requires_working_control(self):
        row = dict(
            harness="test",
            api="chat",
            tools="native",
            case="c/a",
            check="c",
            uses_tools=True,
            artifact="cases/test/chat/native/c/a",
            result="pass",
        )
        with self.assertRaisesRegex(SystemExit, "Missing tool control"):
            paired.verify_evidence(Path("."), [row])

    def test_measured_result_requires_evidence(self):
        row = dict(harness="test", api="chat", tools="none", case="c/a", result="pass", check="c")
        with self.assertRaisesRegex(SystemExit, "Missing evidence"):
            paired.verify_evidence(Path("."), [row])

    def test_suite_errors_block_export(self):
        self.repeat = "error"
        with self.assertRaisesRegex(SystemExit, "suite error"):
            paired.main(self.primary.stem)
        self.assertFalse(self.primary.exists())

    def test_same_missing_planned_check_blocks_export(self):
        with patch.object(paired, "full_plan", return_value=({("test", "chat", "none", "c/a", "other", "a")}, {})):
            with self.assertRaisesRegex(SystemExit, "incomplete plan"):
                paired.main(self.primary.stem)
        self.assertFalse(self.primary.exists())
