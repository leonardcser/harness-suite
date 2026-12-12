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

    def test_matching_findings_export_both_runs_once(self):
        paired.main(self.primary.stem)
        self.assertEqual(self.run_suite.call_count, 2)
        self.assertEqual(self.primary.read_bytes(), self.primary.with_name("2026-01-01-repeat.json").read_bytes())
        with self.assertRaises(SystemExit):
            paired.main(self.primary.stem)
        self.assertEqual(self.run_suite.call_count, 2)

    def test_disagreement_keeps_evidence_without_export(self):
        self.repeat = "skip"
        with self.assertRaisesRegex(SystemExit, "Verdicts differ"):
            paired.main(self.primary.stem)
        self.assertFalse(self.primary.exists())
        self.assertTrue(Path("results/2026-01-01-repeat/results.jsonl").exists())

    def test_coverage_tracks_variants_not_outcomes_or_row_counts(self):
        row = dict(harness="test", check="c", variant="a", result="fail")
        paired.check_coverage([row], [dict(row, result="pass")])
        with self.assertRaisesRegex(SystemExit, "Lost 1"):
            paired.check_coverage([row], [row, dict(row, result="skip")])
        with self.assertRaisesRegex(SystemExit, "Lost 1"):
            paired.check_coverage([row], [dict(row, result="skip"), dict(row, variant="b")])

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
