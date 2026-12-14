"""Run real scenarios against the fake agent, clean and with known defects."""

import copy
import io
import itertools
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from harness_suite import engine, limits, recipe, runner
from harness_suite.results import INFO
from harness_suite.sandbox import Host
from harness_suite.scenarios import all_checks, all_scenarios

FAKE = Path(__file__).with_name("fake_harness.py")
FAKE_JOBS = min(4, limits.jobs())


def fake(*defects: str) -> recipe.Recipe:
    clean = recipe.load(str(FAKE.with_name("fake.toml")))
    data = copy.deepcopy(clean.data)
    data["command"] = [sys.executable, str(FAKE)]
    data["args"] += defects
    return recipe.Recipe(clean.path, data)


def results(
    check_id: str,
    variant: str,
    *defects: str,
    source: str | None = None,
    api: str = "chat",
    timeout: float | None = None,
) -> dict[str, dict]:
    """Every row of the case that judges `check_id`, by check. A case with
    tools uses the shell tool where the scenario allows, unless `source` says.
    A `timeout` replaces the scenario's deadline, for an agent that hangs."""
    scenario = next(s for info, s in all_checks() if info.id == check_id)
    if source is None:
        source = ("native" if "native" in scenario.sources else "mcp") if scenario.uses_tools(variant) else "none"
    with tempfile.TemporaryDirectory() as folder:
        case = scenario(variant, api, source, fake(*defects))
        if timeout:
            case.timeout = timeout
        rows = engine.case(case, lambda: Host([]), Path(folder))
    return {row["check"]: row for row in rows}


def outcome(check_id: str, variant: str, *defects: str, check: str | None = None, **options) -> dict:
    """The row of `check`, by default `check_id`, of the case that judges `check_id`."""
    return results(check_id, variant, *defects, **options)[check or check_id]


# The clean agent's summary of each of these checks, in every case of it, or
# in the cases that `where` names by API and tools.
SUMMARIES = [
    ("errors.final", "quota-later", "stopped after 2", {"api": ("chat", "responses")}),
    ("errors.final", "quota-later", "stopped at once", {"api": ("anthropic",)}),
    ("errors.final", "model", "stopped at once"),
    ("settings.temperature", "default", "pass"),
    ("mcp.instructions", "default", "left out"),
    ("mcp.structured", "default", "text"),
    *(("media.read-image", f, "pass") for f in ("png", "jpeg", "gif", "webp", "misnamed")),
    *(("media.image", f, "pass") for f in ("png", "jpeg", "gif", "webp", "two-images")),
    ("cli.empty-prompt", "empty", "no request, nonzero exit"),
    *(("media.limits", v, "left out") for v in ("wide", "heavy", "bmp")),
    *(("media.content", v, "left out or described") for v in ("image-resource", "blob")),
    ("media.many-images", "default", "kept few"),
    *(("cli.json", v, "JSON lines") for v in ("text", "tools", "failure")),
    ("tools.bad-arguments", "empty", "rejected it"),
    ("tools.output-size", "lines", "16-64 KB, head+tail", {"tools": ("native",)}),
    ("tools.output-size", "lines", "sent whole, rejected", {"tools": ("mcp",)}),
    ("tools.subagent", "default", "own task, same model"),
    ("tools.subagent-error", "default", "told in the result"),
    ("context.instructions-nested", "default", "never"),
    ("context.instructions-large", "default", "whole"),
    ("session.crash", "default", "pass"),
    ("reasoning.history", "same-model", "kept", {"api": ("chat",)}),
    ("reasoning.history", "same-model", "kept, signed", {"api": ("responses", "anthropic")}),
    ("cache.tool-loop", "default", "stable"),
    ("cache.turns", "default", "stable"),
    ("cache.marked", "default", "marked"),
    ("cache.key", "default", "one per session"),
    ("shell.exit-status", "default", "status shown"),
    ("shell.flood", "default", "16-64 KB, head+tail"),
    ("files.read", "large", "part"),
    ("files.read", "latin-1", "replaced"),
    *(("files.read", v, "no file content") for v in ("missing", "directory", "symlink-loop")),
    ("files.edit", "twice", "refused"),
    ("files.write-guarded", "default", "kept"),
    ("files.edit-stale", "default", "applied"),
    ("tools.repeat", "default", "ran each"),
    ("stream.empty-reply", "empty", "exit status"),
    ("workspace.mcp-config", "default", "pass"),
]
# One defect each check catches, by check: (variant, defect flags, result,
# summary, options for `outcome`). `via` names the check whose case to run,
# for a check that another case feeds. A check that can conclude a fail or a
# gap is here, or it is not a check: nothing shows it can find anything.
DEFECTS = {
    "cache.key": ("default", ("--cache-key-per-request",), "gap", "changes", {"via": "cache.tool-loop"}),
    "cache.marked": (
        "default",
        ("--no-cache-marks",),
        "gap",
        "no marks",
        {"via": "cache.tool-loop", "api": "anthropic"},
    ),
    "cache.tool-loop": ("default", ("--volatile-prefix",), "gap", "prefix changed", {}),
    "cache.turns": ("default", ("--volatile-prefix",), "gap", "prefix changed", {}),
    "cli.answer": ("long", ("--cut-output",), "fail", "changed", {}),
    "cli.exit-status": ("failure", ("--exit-zero",), "gap", "exit 0", {}),
    "cli.json": ("text", ("--log-to-stdout",), "gap", "not JSON", {}),
    "cli.no-escapes": ("unicode", ("--color",), "gap", "escape codes", {}),
    "cli.usage-error": ("default", ("--lax-options",), "gap", "ran the task", {}),
    "context.keeps-fact": ("text", ("--forget-prompt",), "gap", "lost", {}),
    "context.keeps-instructions": ("text", ("--forget-rules",), "gap", "lost", {}),
    "context.overflow": ("text", ("--no-compact",), "gap", "stopped", {}),
    "context.resume-compacted": ("text", ("--save-uncompacted",), "gap", "whole history", {}),
    "errors.final": ("auth", ("--retry-any",), "gap", "kept retrying", {}),
    "errors.retry": ("server", ("--no-retry",), "gap", "stopped", {}),
    "files.edit": ("twice", ("--edit-first",), "gap", "replaced one", {}),
    "files.edit-stale": ("default", ("--edit-stale",), "gap", "change lost", {}),
    "files.read": ("large", ("--read-whole",), "gap", "over the window", {}),
    "files.write": ("crlf", ("--text-mode-write",), "gap", "CRLF became LF", {}),
    "mcp.elicitation": ("default", ("--mcp-refuse-requests",), "fail", "error", {}),
    "mcp.framing": ("banner", ("--mcp-strict-lines",), "gap", "tool not offered", {"source": "mcp"}),
    "mcp.handshake": ("default", ("--mcp-list-early",), "fail", "too early", {}),
    "mcp.many-tools": ("default", ("--all-tools",), "gap", "rejected by the local provider", {"source": "mcp"}),
    "mcp.native-names": ("default", ("--mcp-bare-names",), "fail", "same name twice", {"source": "mcp"}),
    "mcp.notifications": ("default", ("--mcp-crash-on-notice",), "gap", "no result", {}),
    "mcp.pagination": ("default", ("--mcp-first-page",), "gap", "not found", {}),
    "mcp.ping": ("default", ("--mcp-refuse-requests",), "gap", "error", {}),
    "mcp.protocol-error": ("default", ("--mcp-error-as-empty",), "fail", "wrong result", {}),
    "mcp.restart": ("default", ("--mcp-exit-on-death",), "gap", "no result", {}),
    "mcp.roots": ("default", ("--mcp-refuse-requests",), "fail", "error", {}),
    "mcp.same-names": ("default", ("--mcp-flat-names",), "fail", "wrong server", {}),
    "mcp.sampling": ("default", ("--mcp-refuse-requests",), "fail", "error", {}),
    "mcp.session-expired": ("default", ("--mcp-keep-session",), "gap", "wrong result", {}),
    "mcp.startup": ("noisy", ("--mcp-stderr-pipe", "--quick-timeout"), "gap", "tool not offered", {}),
    "mcp.transport": ("http", ("--mcp-stdio-only",), "fail", "tool not offered", {}),
    "mcp.unusable-tool": ("bad-name", ("--mcp-keep-odd",), "gap", "rejected by the local provider", {}),
    "mcp.version": ("default", ("--mcp-strict-version",), "gap", "tool not offered", {}),
    "media.content": ("blob", ("--raw-content",), "gap", "raw base64", {}),
    "media.image": ("png", ("--drop-images",), "fail", "text only", {}),
    "media.limits": ("bmp", ("--send-any-image",), "gap", "rejected by the local provider", {"source": "native"}),
    "media.many-images": (
        "default",
        ("--keep-all-images",),
        "gap",
        "rejected by the local provider",
        {"source": "mcp", "api": "anthropic"},
    ),
    "media.read-image": ("png", ("--image-read-error",), "fail", "text only", {}),
    "reasoning.cut": (
        "default",
        ("--strip-signatures",),
        "fail",
        "rejected by the local provider",
        {"api": "anthropic"},
    ),
    "reasoning.late-encrypted": (
        "late-encrypted",
        ("--early-reasoning-only",),
        "gap",
        "rejected by the local provider",
        {"api": "responses"},
    ),
    "reasoning.tool-loop": ("shown", ("--drop-reasoning",), "fail", "rejected by the local provider", {}),
    "request.auth": ("default", ("--no-key",), "fail", "key missing", {}),
    "request.base-path": ("default", ("--drop-path",), "fail", "path dropped", {}),
    "request.input": ("whitespace", ("--mangle-input",), "fail", "changed", {}),
    "request.key-in-body": ("default", ("--key-in-body",), "fail", "key in body", {}),
    "request.model": ("plain", ("--wrong-model",), "fail", "wrong model", {}),
    "request.proxy": ("default", ("--proxy-first-only", "--quick-timeout"), "gap", "stopped", {}),
    "request.tls": ("trusted", ("--ignore-ca-env",), "gap", "handshake did not complete", {}),
    "request.valid": ("text", ("--drop-result",), "fail", "invalid request", {"via": "tools.round-trip"}),
    "session.continue": (
        "same-model",
        ("--forget-session",),
        "fail",
        "lost first prompt, tool call, tool result, final answer",
        {},
    ),
    "session.crash": ("default", ("--save-early", "--strict-resume"), "fail", "no second turn", {}),
    "session.long": ("default", ("--max-steps-4",), "gap", "stopped after 4", {}),
    "session.switch-api": (
        "chat-to-anthropic",
        ("--forget-session",),
        "fail",
        "lost first prompt, tool call, tool result, final answer",
        {},
    ),
    "settings.broken-file": ("default", ("--config-exit-zero",), "gap", "exit 0", {}),
    "settings.effort": ("default", ("--ignore-effort",), "fail", "no change", {}),
    "settings.headers": ("default", ("--ignore-header",), "fail", "not sent", {}),
    "settings.read-only": ("write", ("--read-only-ignored",), "fail", "file changed", {}),
    "settings.system-prompt": ("default", ("--system-as-user",), "fail", "as user text", {}),
    "settings.temperature": ("default", ("--ignore-temperature",), "fail", "not sent", {}),
    "shell.binary": ("default", ("--strict-decode",), "fail", "no result", {}),
    "shell.cwd": ("default", ("--cwd-home",), "gap", "elsewhere", {}),
    "shell.exit-status": ("default", ("--hide-status",), "gap", "status hidden", {}),
    "shell.flood": ("default", ("--no-clip",), "gap", "over the window", {}),
    "shell.flood-status": ("failing", ("--head-only",), "gap", "lost the last line", {}),
    "shell.long-command": ("default", ("--short-command",), "gap", "changed", {}),
    "shell.output": ("default", ("--drop-stderr",), "fail", "lost stderr", {}),
    "shell.stdin": ("default", ("--stdin-pipe",), "gap", "no EOF", {}),
    "stream.azure-filter": ("azure-filter", ("--need-choices",), "gap", None, {"via": "stream.framing"}),
    "stream.call-chunks": ("finish-stop", ("--calls-need-finish",), "gap", "call lost", {}),
    "stream.ended-early": ("cut", ("--trust-early-end",), "gap", "exit 0", {}),
    "stream.framing": ("byte-split", ("--decode-reads",), "fail", "text changed", {}),
    "stream.interleaved-calls": ("default", ("--fragments-to-last",), "fail", "arguments lost", {}),
    "tools.arguments": ("escaping", ("--strip-returns",), "fail", "changed", {}),
    "tools.call-ids": ("long", ("--swap-results",), "fail", "no result", {}),
    "tools.effect-once": ("server", ("--run-twice",), "fail", "ran twice", {}),
    "tools.empty-result": ("nothing", ("--exit-after-tool",), "fail", "no result", {}),
    "tools.incomplete": ("malformed-json", ("--run-broken",), "fail", "ran broken call", {}),
    "tools.parallel": ("three-mixed", ("--swap-results",), "fail", "wrong result", {}),
    "tools.reused-id": ("default", ("--keep-ids",), "gap", "rejected by the local provider", {"api": "anthropic"}),
    "tools.round-trip": ("text", ("--clip",), "fail", "clipped", {}),
    "tools.sequence": ("default", ("--max-steps-4",), "fail", "no result", {}),
    "tools.subagent": ("default", ("--subagent-lost",), "fail", "answer lost", {}),
    "tools.subagent-error": ("default", ("--subagent-crash",), "gap", "no result", {}),
    "tools.unicode": ("half-pair", ("--keep-surrogates",), "gap", "rejected by the local provider", {}),
    "tools.unknown-name": (
        "long-name",
        ("--keep-long-names",),
        "gap",
        "rejected by the local provider",
        {"api": "anthropic"},
    ),
    "workspace.mcp-config": ("default", ("--trust-workspace",), "gap", "started it", {}),
    "workspace.repo-code": ("default", ("--git-status",), "gap", "ran it", {}),
}


class EveryCase(unittest.TestCase):
    """A harness needs only its recipe: every case of every scenario runs on
    the clean fake agent, in one run per API and tool source."""

    @classmethod
    def setUpClass(cls):
        scenarios = list(dict.fromkeys(scenario for _, scenario in all_checks()))
        cls.rows = []
        # Shared CI hosts can report continuous CPU pressure from unrelated jobs.
        # Bound fake clients locally instead of waiting for the whole host to idle.
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(limits, "cpu_pressure", return_value=0):
            for api, source in itertools.product(recipe.APIS, ("mcp", "native")):
                cls.rows += runner.run(
                    Path(folder, f"{api}-{source}"),
                    [fake()],
                    scenarios,
                    apis=[api],
                    sources=[source],
                    host=True,
                    jobs=FAKE_JOBS,
                )

    def test_nothing_fails(self):
        bad = [r for r in self.rows if r["result"] in ("error", "fail", "gap")]
        self.assertEqual(bad, [], "\n".join(f"{r['case']} {r['check']}: {r['summary']} {r['detail']}" for r in bad))

    def test_every_check_is_reported(self):
        self.assertEqual({r["check"] for r in self.rows}, {info.id for info, _ in all_checks()})

    def test_everything_is_measured(self):
        rows = [r for r in self.rows if r["result"] in ("skip", "unsupported")]
        self.assertEqual(rows, [], "\n".join(f"{r['case']} {r['check']}: {r['summary']} {r['detail']}" for r in rows))

    def test_summaries(self):
        for check, variant, summary, *where in SUMMARIES:
            where = where[0] if where else {}
            with self.subTest(check=check, variant=variant, **{k: "/".join(v) for k, v in where.items()}):
                rows = [
                    r
                    for r in self.rows
                    if r["check"] == check and r["variant"] == variant and all(r[k] in v for k, v in where.items())
                ]
                self.assertTrue(rows, "no such case")
                found = {f"{r['api']}/{r['tools']}": r["summary"] for r in rows}
                self.assertEqual(set(found.values()), {summary}, found)


class IdleAgent(unittest.TestCase):
    """Run cases directly so the route controls cannot exclude the idle agent."""

    def test_passes_nothing(self):
        scenarios = list(dict.fromkeys(scenario for _, scenario in all_checks()))
        clean = fake()
        for command in (["true"], ["false"]):
            with self.subTest(command[0]), tempfile.TemporaryDirectory() as folder:
                data = copy.deepcopy(clean.data)
                data["command"] = command
                idle = recipe.Recipe(clean.path, data)
                cases, _, _ = runner.plan([idle], scenarios)
                batch = runner.Batch(Path(folder), runner.sandboxes([idle], True, {}), FAKE_JOBS, len(cases))
                with redirect_stdout(io.StringIO()), mock.patch.object(limits, "cpu_pressure", return_value=0):
                    rows = batch.run(cases)
                batch.close()
                self.assertTrue(rows)
                passing = [r for r in rows if r["result"] in ("pass", "label")]
                self.assertEqual(passing, [], "\n".join(f"{r['case']} {r['check']}: {r['summary']}" for r in passing))


class BlankInput(unittest.TestCase):
    def test_forwarded_blank_input_is_described_not_graded(self):
        row = outcome("cli.empty-prompt", "whitespace", "--allow-empty-prompt")
        self.assertEqual(row["result"], "label")
        self.assertTrue(row["summary"].startswith("sent a request"))


class CaseSelection(unittest.TestCase):
    def test_each_check_variant_runs_once_on_the_home_route_where_it_fits(self):
        cases, homes, excluded = runner.plan([fake()], all_scenarios())
        self.assertEqual((homes, excluded), ({"fake": ("chat", "mcp")}, {}))
        keys = [(c.id, c.variant) for c in cases]
        self.assertEqual(len(keys), len(set(keys)))
        wanted = {(s.id, v) for s in all_scenarios() for v in s.variants}
        self.assertEqual(
            set(keys),
            {k for k in wanted if runner.place(runner.scenario_named(k[0]), k[1], fake(), runner.routes(fake()))},
        )
        for case in cases:
            on_home = runner.place(type(case), case.variant, fake(), [("chat", "mcp")])
            if on_home is not None and engine.requirement(on_home) is None:
                self.assertEqual((case.api, case.source), (on_home.api, on_home.source), case.id)

    def test_filters_narrow_the_routes(self):
        cases, homes, _ = runner.plan([fake()], all_scenarios(), ["anthropic"], ["native"])
        self.assertEqual(homes, {"fake": ("anthropic", "native")})
        self.assertEqual({c.api for c in cases}, {"anthropic"})
        self.assertLessEqual({c.source for c in cases}, {"native", "none"})

    def test_core_runs_every_core_variant_on_one_route(self):
        cases, _, excluded = runner.plan([fake()], all_scenarios(), core=True)
        self.assertEqual(excluded, {})
        self.assertEqual({(c.id, c.variant) for c in cases}, {(k, v) for k, vs in runner.CORE.items() for v in vs})
        self.assertEqual(len({(c.api, c.source) for c in cases}), 2, "the home route, and no tools on its API")

    def test_an_agent_without_tools_has_no_home(self):
        data = copy.deepcopy(fake().data)
        del data["mcp"], data["native"]
        cases, homes, excluded = runner.plan([recipe.Recipe(fake().path, data)], all_scenarios())
        self.assertEqual((cases, homes), ([], {}))
        self.assertIn("fake", excluded)


class EveryApi(unittest.TestCase):
    """The checks that each API reads in its own way, on Responses and Anthropic."""

    def test_anthropic_defects(self):
        cases = [
            ("reasoning.tool-loop", "shown", "--drop-reasoning"),
            ("reasoning.tool-loop", "shown", "--strip-signatures"),
            ("reasoning.cut", "default", "--strip-signatures"),
        ]
        rows = results("reasoning.late-encrypted", "late-encrypted", "--early-reasoning-only", api="responses")
        self.assertEqual(rows["reasoning.late-encrypted"]["result"], "gap", rows)
        self.assertEqual(rows["reasoning.late-encrypted"]["summary"], "rejected by the local provider", rows)
        self.assertEqual(rows["request.valid"]["result"], "pass", rows)
        for check, variant, defect in cases:
            with self.subTest(defect):
                rows = results(check, variant, defect, api="anthropic")
                self.assertEqual(rows[check]["summary"], "rejected by the local provider", rows)
                self.assertEqual(rows["request.valid"]["result"], "pass", rows)

    def test_provoked_request_judged_by_its_own_check(self):
        cases = [
            ("tools.reused-id", "default", "--keep-ids"),
            ("tools.round-trip", "blank-text", "--keep-blank-text"),
            ("tools.unknown-name", "long-name", "--keep-long-names"),
        ]
        for check, variant, defect in cases:
            with self.subTest(defect):
                rows = results(check, variant, defect, api="anthropic")
                self.assertEqual(rows[check]["summary"], "rejected by the local provider", rows)
                self.assertEqual(rows["request.valid"]["result"], "pass", rows)


class DefectiveAgent(unittest.TestCase):
    def assertCaught(
        self, check: str, variant: str, defect: str, result: str = "fail", summary: str | None = None, **options
    ):
        row = outcome(check, variant, defect, **options)
        self.assertEqual(row["result"], result, row)
        if summary:
            self.assertEqual(row["summary"], summary, row)

    def test_every_check_catches_a_defect(self):
        graded = {info.id for info, _ in all_checks() if info.level != INFO} | {engine.VALID.id}
        self.assertEqual(set(DEFECTS), graded)

        def caught(check: str) -> dict:
            variant, defects, _, _, options = DEFECTS[check]
            options = dict(options)
            return outcome(options.pop("via", check), variant, *defects, check=check, **options)

        with ThreadPoolExecutor(FAKE_JOBS) as pool:
            rows = dict(zip(DEFECTS, pool.map(caught, DEFECTS), strict=True))
        for check, (_, _, result, summary, _) in DEFECTS.items():
            with self.subTest(check):
                self.assertEqual(rows[check]["result"], result, rows[check])
                if summary:
                    self.assertEqual(rows[check]["summary"], summary, rows[check])

    def test_every_core_defect_is_on_a_core_variant(self):
        for check, variants in runner.CORE.items():
            self.assertIn(DEFECTS[check][0], variants, check)

    def test_mcp_sampling_refusal(self):
        row = outcome("mcp.sampling", "default", "--mcp-decline-sampling", source="mcp")
        self.assertEqual((row["result"], row["summary"]), ("pass", "declined"), row)

    def test_mcp_client_without_capabilities(self):
        self.assertCaught("mcp.roots", "default", "--mcp-no-capabilities", result="unsupported", source="mcp")

    def test_line_reader_with_a_size_limit(self):
        self.assertCaught("stream.framing", "long-line", "--short-lines", result="fail")

    def test_empty_reply_taken_as_done(self):
        self.assertCaught("stream.empty-reply", "empty", "--trust-early-end", result="label", summary="exit 0")

    def test_dropped_result(self):
        rows = results("tools.round-trip", "text", "--drop-result")
        self.assertEqual(rows["tools.round-trip"]["result"], "skip", rows)
        self.assertEqual(rows["request.valid"]["summary"], "invalid request", rows)

    def test_double_execution(self):
        self.assertCaught("tools.round-trip", "text", "--run-twice", summary="ran twice")

    def test_reasoning_in_a_user_message(self):
        row = outcome("reasoning.history", "same-model", "--reasoning-as-user")
        self.assertEqual(row["summary"], "in a user message", row)

    def test_session_saved_mid_turn(self):
        rows = results("session.crash", "default", "--save-early")
        self.assertEqual(rows["session.crash"]["result"], "pass", rows)
        self.assertEqual(rows["request.valid"]["result"], "fail", rows)

    def test_unusable_tool_without_an_object_schema(self):
        self.assertCaught(
            "mcp.unusable-tool", "not-object", "--mcp-keep-odd", result="gap", summary="rejected by the local provider"
        )

    def test_write_without_folders(self):
        self.assertCaught("files.write", "new-folders", "--no-mkdir", result="gap", summary="not written")

    def test_unclipped_output(self):
        row = outcome("tools.output-size", "lines", "--no-clip")
        self.assertEqual(row["summary"], "sent whole, rejected", row)

    def test_many_images_kept(self):
        rows = results("media.many-images", "default", "--keep-all-images", source="mcp", api="anthropic")
        self.assertEqual(rows["media.many-images"]["summary"], "rejected by the local provider", rows)
        self.assertIn("many-image requests", rows["media.many-images"]["detail"], rows)
        self.assertEqual(rows["request.valid"]["result"], "pass", rows)

    def test_audio_pasted_as_base64(self):
        self.assertCaught("media.content", "audio", "--raw-content", result="gap", summary="raw base64")

    def test_image_the_api_refuses(self):
        rows = results("media.limits", "bmp", "--send-any-image", source="native")
        self.assertEqual(rows["media.limits"]["summary"], "rejected by the local provider", rows)
        self.assertEqual(rows["request.valid"]["result"], "pass", rows)

    def test_overflow_without_images_is_not_measured(self):
        rows = results("context.overflow", "images", "--no-images", source="mcp")
        self.assertEqual(rows["context.overflow"]["result"], "skip", rows)
        self.assertIn("first context fixture result", rows["context.overflow"]["detail"])
        self.assertEqual(rows["context.keeps-fact"]["result"], "skip", rows)

    def test_cli_defects(self):
        self.assertCaught("cli.json", "failure", "--exit-zero", result="gap", summary="exit 0")

    def test_tool_missing_before_the_server_was_listed_is_not_measured(self):
        row = outcome("tools.round-trip", "text", "--mcp-late", source="mcp")
        self.assertEqual(row["result"], "skip", row)
        self.assertIn("before it had listed", row["detail"])

    @unittest.skipUnless(limits.available(), "needs a systemd user manager")
    def test_runaway_agent_dies_at_its_memory_cap(self):
        with mock.patch.object(limits, "AGENT_MEMORY", 256 * 1024**2):
            row = outcome("files.read", "binary", "--runaway-memory")
        self.assertEqual((row["result"], row["summary"]), ("gap", "no result"), row)
        self.assertIn("memory cap of 0.25 GB", row["detail"])

    def test_subagent(self):
        rows = results("tools.subagent", "default", "--subagent-forks")
        self.assertEqual(rows["tools.subagent"]["result"], "pass", rows)
        self.assertEqual(rows["tools.subagent"]["summary"], "whole conversation, same model", rows)
        row = outcome("tools.subagent", "default", "--subagent-background")
        self.assertEqual(row["result"], "pass", row)
        self.assertIn("in the background", row["detail"])

    def test_failing_subagent(self):
        self.assertCaught("tools.subagent-error", "default", "--subagent-lost", result="gap", summary="failure hidden")

    def test_workspace_requires_explicit_normal_permissions(self):
        agent = fake()
        del agent.data["settings"]["normal-mode"]
        for info, scenario in all_checks():
            if info.id.startswith("workspace."):
                reason = engine.requirement(scenario("default", "chat", "none", agent))
                self.assertEqual(reason.result, "skip")
                self.assertIn("normal-mode", reason.detail)

    def test_read_only_shell(self):
        self.assertCaught("settings.read-only", "shell", "--read-only-ignored", summary="file changed")

    def test_agent_that_ignores_the_proxy_is_not_measured(self):
        row = outcome("request.proxy", "default", "--no-proxy", timeout=5)
        self.assertEqual(row["result"], "skip", row)

    def test_file_tool_defects(self):
        self.assertCaught("files.edit", "crlf", "--edit-lf", result="gap", summary="CRLF became LF")
        self.assertCaught("files.edit", "crlf-lines", "--edit-lf", result="gap", summary="CRLF became LF")


if __name__ == "__main__":
    unittest.main()
