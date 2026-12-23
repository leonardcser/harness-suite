"""What the suite finds out about an agent before it tests it: the version it
reports, and which of its tools run a command and read, write and edit a file.

An agent advertises its tools to the model, so nobody has to list them. The
suite takes the tools whose parameters fit, calls one after the other as a
model would, and keeps the first that has the right effect: the fixture ran,
the file's text came back, or the file on disk changed as asked. A tool's name
only decides which goes first. A tool that the recipe names itself is not
looked for.
"""

import itertools
import json
import re
import subprocess
from pathlib import Path

from . import engine
from .evidence import Served
from .fixture import marker
from .messages import Call, Reply, Tool
from .provider import Exchange
from .recipe import Recipe, render
from .scenario import Scenario
from .script import DONE

# What each kind of tool takes, and words in the names of tools and enum values
# that suggest it.
KINDS = {
    "shell": (("command",), ("shell", "bash", "exec", "command", "terminal", "run")),
    "read": (("path",), ("read", "view", "cat", "open")),
    "write": (("path", "content"), ("write", "create")),
    "edit": (("path", "old", "new"), ("edit", "replace", "update")),
}
# Parameter names that take each value, without case and punctuation.
PARAMETERS = {
    "command": {"command", "commands", "cmd", "commandline"},
    "path": {"path", "paths", "file", "files", "filename", "filepath", "absolutepath", "targetfile"},
    "content": {"content", "contents", "text", "filetext", "filecontent"},
    "old": {"old", "oldstring", "oldstr", "oldtext", "oldcontent", "before", "search", "find"},
    "new": {"new", "newstring", "newstr", "newtext", "newcontent", "after", "replace", "replacement"},
}
CANDIDATES = 12  # Calls to try per kind.
LAUNCHES = 4  # Starts of the agent, as a call it cannot take may end it.
VERSION = re.compile(r"\d+(?:\.\d+)+(?:[-+.][0-9A-Za-z.-]*[0-9A-Za-z])?")


def version(recipe: Recipe, factory) -> str:
    """The version that `--version` prints, or "unknown"."""
    sandbox = factory()
    try:
        done = sandbox.run([*sandbox.agent(recipe.command), "--version"])
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    finally:
        sandbox.close()
    found = VERSION.search(done.stdout.decode(errors="replace")) or VERSION.search(done.stderr.decode(errors="replace"))
    return found.group() if found else "unknown"


def tools(recipe: Recipe, factory, directory: Path, apis: list[str]) -> dict:
    """The agent's tools by kind, as `[native.KIND]` gives them. The first API
    on which the agent offers any decides."""
    wanted = [kind for kind in KINDS if kind not in recipe.native and not recipe.lacks(kind)]
    for api in apis if wanted else ():
        search = Search(wanted)
        for number in range(LAUNCHES):
            folder = directory / api / str(number)
            folder.mkdir(parents=True)
            sandbox = factory()
            try:
                engine.execute(Discover(search, api, recipe), sandbox, folder)
            finally:
                sandbox.close()
            if search.over or not search.offered:
                break
        if search.found:
            return search.found
    return {}


class Search:
    """What is known so far, across the launches of one agent."""

    def __init__(self, wanted: list[str]):
        self.wanted = wanted
        self.found: dict[str, dict] = {}
        self.tried: set[str] = set()
        self.offered = False  # The agent offered the model tools.
        self.over = False  # No call is left to try.

    def next(self, offered: list[Tool]) -> tuple[str, dict] | None:
        """The next kind to look for, and the call to try."""
        self.offered = True
        for kind in self.wanted:
            for spec in candidates(kind, offered) if kind not in self.found else ():
                key = json.dumps([kind, spec])
                if key not in self.tried:
                    self.tried.add(key)
                    return kind, spec
        self.over = True
        return None


class Attempt:
    """One call to try, on a file of its own, and how to tell that it worked."""

    def __init__(self, kind: str, spec: dict, workspace: str, host_workspace: Path, number: int):
        self.kind, self.spec = kind, spec
        name = f"discover-{kind}-{number}.txt"
        self.path, self.file = f"{workspace}/{name}", host_workspace / name
        self.token = f"discover_{number}"
        # No word that a tool's other parameters may hold, as for a search.
        self.lines = [f"{word} {number}7{number}3" for word in ("amber", "birch", "cedar")]
        self.text = "\n".join(self.lines) + "\n"
        self.changed = self.text.replace(self.lines[1], "maple")
        if kind in ("read", "edit"):
            self.file.write_text(self.text)

    def arguments(self, spec: dict, command: str) -> str:
        """A call's arguments, for this attempt's file."""
        values = {"path": self.path, "content": self.text, "old": self.lines[1], "new": "maple", "command": command}
        return json.dumps(render(spec.get("arguments", {}), values))

    def worked(self, result: str) -> bool:
        if self.kind == "shell":
            return marker(self.token) in result
        if self.kind == "read":
            return all(line in result for line in self.lines)
        # Whether it keeps every byte is for the checks to say.
        wanted = self.text if self.kind == "write" else self.changed
        return self.file.is_file() and self.file.read_text(errors="replace").split() == wanted.split()


class Discover(Scenario):
    """Tries the calls of a search, one per turn."""

    id = "discover"
    timeout = 90.0
    max_requests = 200

    def __init__(self, search: Search, api: str, recipe: Recipe):
        super().__init__("default", api, "native", recipe)
        self.search = search
        self.attempt: Attempt | None = None
        self.call: Call | None = None  # The call whose result comes next.
        self.judged = False  # Whether that call is the attempt's own.

    def prepare(self, sandbox) -> None:
        self.host_workspace = sandbox.host_workspace

    def task(self, exchange: Exchange, model) -> Reply:
        request, track = exchange.request, model.track(exchange.launch)
        if self.attempt and not self.judged:
            return self.say(self.attempt.spec, exchange, model)
        if self.attempt:
            result = request.result_of(self.call)
            if self.attempt.worked(result.text if result else ""):
                self.search.found[self.attempt.kind] = self.attempt.spec
        track.pending = self.attempt = None
        if (following := self.search.next(request.tools)) is None:
            return Reply(text=DONE.text)
        kind, spec = following
        workspace = model.paths["workspace"]
        self.attempt = Attempt(kind, spec, workspace, self.host_workspace, len(self.search.tried))
        # Many agents edit only a file that the model has read.
        reader = {**self.search.found, **self.recipe.native}.get("read")
        first = reader if kind == "edit" and reader else spec
        return self.say(first, exchange, model)

    def say(self, spec: dict, exchange: Exchange, model) -> Reply:
        """Call a tool of the agent on the attempt's file."""
        attempt = self.attempt
        self.judged = spec is attempt.spec
        command = model.fixture_command({"kind": "text", "token": attempt.token})
        self.call = Call(f"call_{exchange.number}", spec["name"], attempt.arguments(spec, command))
        track = model.track(exchange.launch)
        track.pending = Served(0, exchange.number, [self.call], [attempt.token], track.number)
        model.issued.add(self.call.id)
        return Reply(calls=(self.call,))


def candidates(kind: str, offered: list[Tool]) -> list[dict]:
    """The calls that could do what `kind` says, as `[native.KIND]` writes
    them, the likeliest first: by the tool's name, then by how few of its
    required parameters the suite has to make up."""
    values, hints = KINDS[kind]
    found = []
    for tool in offered:
        for branch in branches(tool.schema, tool.schema):
            for arguments, made_up in fill(branch, tool.schema, set(values), hints):
                rank = (not hinted(tool.name, hints), made_up)
                found.append((rank, {"name": tool.name, "arguments": arguments}))
    return [spec for _, spec in sorted(found, key=lambda item: item[0])][:CANDIDATES]


def hinted(text: object, hints: tuple[str, ...]) -> bool:
    return any(hint in str(text).lower() for hint in hints)


def plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def branches(schema: dict, root: dict) -> list[dict]:
    """The schema with its reference followed; each choice, if it is a union."""
    if reference := schema.get("$ref"):
        found = root
        for part in reference.removeprefix("#/").split("/"):
            found = found.get(part, {}) if isinstance(found, dict) else {}
        return branches(found, root) if found is not schema else []
    choices = schema.get("anyOf") or schema.get("oneOf")
    if choices and "properties" not in schema:
        return [branch for choice in choices for branch in branches(choice, root)]
    return [schema]


def kind_of(schema: dict) -> str | None:
    """The JSON type, without null."""
    found = schema.get("type")
    return next((t for t in found if t != "null"), None) if isinstance(found, list) else found


def fill(schema: dict, root: dict, values: set[str], hints: tuple[str, ...]) -> list[tuple[dict, int]]:
    """Every way to give an object all `values`, with how many other required
    parameters each makes up."""
    choices: dict[str, list] = {}
    left, required = set(values), schema.get("required", [])
    properties = {name: branches(spec, root) for name, spec in schema.get("properties", {}).items()}
    for name, specs in properties.items():
        value = next((v for v in values if plain(name) in PARAMETERS[v]), None)
        if value in left and (forms := [f for spec in specs for f in wrapped(spec, value)]):
            choices[name] = forms
            left.remove(value)
    # What is left may be in a list, such as a list of edits. A list that takes
    # everything holds messages with attachments, not files.
    for name, specs in properties.items():
        items = [item for spec in specs if kind_of(spec) == "array" for item in branches(spec.get("items", {}), root)]
        for item in items if name not in choices else ():
            inside = {v for n in item.get("properties", {}) for v in left if plain(n) in PARAMETERS[v]}
            whole = len(values) > 1 and inside == values
            if inside and not whole and (forms := [[arguments] for arguments, _ in fill(item, root, inside, hints)]):
                choices[name] = forms
                left -= inside
                break
    made_up = [name for name in required if name not in choices]
    # A tool that must have new text is no reader, even if its error quotes the file.
    writes = PARAMETERS["content"] | PARAMETERS["old"] | PARAMETERS["new"]
    if left or any(plain(name) in writes for name in made_up):
        return []
    for name in made_up:
        choices[name] = default(name, (properties.get(name) or [{}])[0], hints)
    return [
        (dict(zip(choices, combination, strict=True)), len(made_up))
        for combination in itertools.islice(itertools.product(*choices.values()), CANDIDATES)
    ]


def wrapped(schema: dict, value: str) -> list:
    """How a parameter can take a value: as text, or as a list with it."""
    placeholder = "${" + value + "}"
    if "enum" in schema or "const" in schema:
        return []
    if kind_of(schema) == "string":
        return [placeholder]
    if kind_of(schema) == "array" and kind_of(schema.get("items", {})) == "string":
        return [[placeholder], ["bash", "-lc", placeholder]] if value == "command" else [[placeholder]]
    return []


def default(name: str, schema: dict, hints: tuple[str, ...]) -> list:
    """Values for a required parameter that says nothing about the kind."""
    if "const" in schema:
        return [schema["const"]]
    if "enum" in schema:
        return sorted(schema["enum"], key=lambda value: not hinted(value, hints))
    if "default" in schema:
        return [schema["default"]]
    match kind_of(schema):
        case "boolean":
            return [False]
        case "integer" | "number":
            wait = any(word in name.lower() for word in ("wait", "timeout", "yield"))
            return [min(10000 if wait else 1, schema.get("maximum", 10000))]
        case "array":
            return [[]]
        case "object":
            return [{}]
    return ["suite"]
