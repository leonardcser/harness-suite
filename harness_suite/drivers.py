"""How the suite drives an agent through a scenario's launches: each launch
is one process that runs one prompt and exits. The agent ends a launch, or
the suite does at its deadline, at the request limit, once the outcome is
known, or by killing it as a crash would. Launches run one after the other.
"""

import json
import signal
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from .evidence import KEPT_OUTPUT, LaunchRecord, Run
from .recipe import MAX_OUTPUT, MODELS, merge_json
from .script import Launch

POLL = 0.05


class Driver:
    def __init__(self, scenario, model, sandbox, provider, directory: Path, servers: list[dict], front=None):
        self.scenario, self.model, self.recipe = scenario, model, scenario.recipe
        self.servers = servers  # The MCP servers, as the recipe's templates see them.
        self.sandbox, self.provider, self.directory = sandbox, provider, directory
        # What alone reaches the provider, if the scenario has it: an HTTP
        # proxy or a TLS front. It gives the base URL and the environment.
        self.front = front
        self.run: Run = model.run
        self.events = EventLog(sandbox.host_path(sandbox.fixture_dir) / "calls.jsonl")

    def drive(self) -> None:
        for index, launch in enumerate(self.scenario.launches()):
            record = LaunchRecord(index)
            self.run.launches.append(record)
            self.start(index, launch, record)
            if record.termination == "request-limit":
                break

    def start(self, index: int, launch: Launch, record: LaunchRecord) -> None:
        self.provider.launch = index
        record.started = self.provider.now()
        try:
            self.launch(index, launch, record)
        finally:
            record.ended = self.provider.now()
            (self.directory / f"launch-{index}.json").write_text(json.dumps(record.about(), indent=2))

    def launch(self, index: int, launch: Launch, record: LaunchRecord) -> None:
        prepared, prompt_file = self.prepare(launch, index, record)
        out = (self.directory / f"launch-{index}.stdout").open("wb")
        err = (self.directory / f"launch-{index}.stderr").open("wb")
        stdin = prompt_file.open("rb") if prepared.stdin is not None else None
        process = None
        try:
            process = self.sandbox.start(prepared.argv, prepared.environment, stdin or subprocess.DEVNULL, out, err)
            self.watch(process, launch, record)
        finally:
            if process is not None:
                record.exit = process.stop()
            for file in (out, err, stdin):
                if file:
                    file.close()
        with (self.directory / f"launch-{index}.stdout").open(errors="replace") as out:
            record.stdout = out.read(KEPT_OUTPUT + 1)
        record.stderr = (self.directory / f"launch-{index}.stderr").read_text(errors="replace")[-4000:]

    def watch(self, process, launch: Launch, record: LaunchRecord) -> None:
        deadline = time.monotonic() + (launch.timeout or self.scenario.timeout)
        while True:
            time.sleep(POLL)
            if process.poll() is not None:
                if record.killed is None:
                    record.termination = "exited"
                return
            if self.limited():
                record.termination, record.stopped = "request-limit", self.provider.now()
                return
            if time.monotonic() >= deadline:
                record.termination, record.stopped = "deadline", self.provider.now()
                return
            self.look()
            if self.scenario.settled(self.run):
                record.termination, record.stopped = "settled", self.provider.now()
                return
            if launch.kill_when and record.killed is None and launch.kill_when(self.run):
                process.signal(signal.SIGKILL)
                record.termination, record.killed = "killed", self.provider.now()

    def look(self) -> None:
        """Bring the fixture's events in the evidence up to date."""
        self.run.fixture = self.events.read()

    def limited(self) -> bool:
        return any(e.notes.get("limit") for e in self.provider.exchanges)

    def prepare(self, launch: Launch, index: int, record: LaunchRecord):
        """Write the launch's files; return what the sandbox starts."""
        sandbox, scenario = self.sandbox, self.scenario
        settings = dict(launch.settings)
        if launch.resume:
            settings["continue"] = True
        model = launch.model or MODELS[0]
        variables = {
            "home": sandbox.home,
            "workspace": sandbox.workspace,
            "prompt_file": f"{sandbox.home}/prompt-{index}.txt",
            "provider_url": self.provider_url(index),
            "model": model,
            "model_b": MODELS[1] if model != MODELS[1] else MODELS[0],
            "context_window": scenario.window,
            "max_output_tokens": MAX_OUTPUT,
            "python": sandbox.python,
            "fixture": sandbox.fixture,
            "fixture_dir": sandbox.fixture_dir,
        }
        api = record.api = launch.api or scenario.api
        # A launch with a broken file writes every file, as the first does, so
        # the file it breaks is the one the agent reads.
        first = index == 0 or launch.broken_file
        prepared = self.recipe.prepare(variables, api, scenario.source, settings, launch.prompt, first, self.servers)
        if self.front is not None:
            prepared = replace(prepared, environment={**prepared.environment, **self.front.environment(sandbox)})
        if launch.options:
            prepared = replace(prepared, argv=[*prepared.argv, *launch.options])
        if launch.broken_file:
            prepared = replace(prepared, files=broken(prepared.files))
            record.broken = next((path for path, _, mode in prepared.files if mode == "replace"), None)
        sandbox.write(variables["prompt_file"], launch.prompt, False)
        for path, text, mode in prepared.files:
            if mode == "merge":
                text = merged(sandbox.host_path(path), text)
            sandbox.write(path, text, mode == "append")
        record.argv, record.environment = prepared.argv, prepared.environment
        return prepared, sandbox.host_path(variables["prompt_file"])

    def provider_url(self, index: int) -> str:
        base = self.front.provider_url if self.front else self.provider.url
        return base + (f"/launch/{index}" if self.scenario.prefixed else "")


# Not TOML, JSON or YAML, and plain to spot in an error message.
BROKEN_LINE = "\n]]] SUITE_BROKEN_LINE [[[\n"


def broken(files: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """The files, with a line no format parses added to the first that the
    launch writes whole."""
    first = next((n for n, (_, _, mode) in enumerate(files) if mode == "replace"), None)
    return [(p, t + BROKEN_LINE if n == first else t, m) for n, (p, t, m) in enumerate(files)]


class EventLog:
    """The fixture's events, read as the fixture appends them: each read
    parses only the lines written since the last."""

    def __init__(self, path: Path):
        self.path, self.offset, self.events = path, 0, []

    def read(self) -> list[dict]:
        try:
            with self.path.open("rb") as file:
                file.seek(self.offset)
                data = file.read()
        except FileNotFoundError:
            return self.events
        whole = data.rfind(b"\n") + 1  # A line still being written waits for the next read.
        self.offset += whole
        for line in data[:whole].splitlines():
            try:
                self.events.append(json.loads(line))
            except ValueError:
                pass
        return self.events


def merged(path: Path, text: str) -> str:
    """A JSON file's text merged into the file already at `path`: a later
    launch adds to what an earlier one, or the agent, wrote."""
    if not path.is_file():
        return text
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return text
    merge_json(data, json.loads(text))
    return json.dumps(data, indent=2)
