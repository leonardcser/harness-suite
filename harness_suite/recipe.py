"""Harness recipes: data that tells the suite how to launch a harness.

A recipe is one TOML file, wherever its owner keeps it. It only connects a
harness to the fake provider and the fixture tool. It must not change the
harness's own policies (retry, compaction, limits). The suite finds the
harness's version and its shell and file tools itself (see `discover`).
"""

import json
import re
import shlex
import string
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from .fixture import API_KEY

APIS = ("chat", "responses", "anthropic")
TRANSPORTS = ("stdio", "http", "sse")  # How an agent reaches an MCP server: `[mcp.TRANSPORT]`.
MODELS = ("suite-model", "suite-model-b")
MAX_OUTPUT = 32768
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
KEYS = {
    "name", "command", "input", "args", "prompt_flag", "instructions", "image_input", "variables", "environment",
    "files", "apis", "mcp", "native", "settings", "unsupported",
}  # fmt: skip


def render(value, variables: dict):
    """Fill ${name} placeholders. A whole-string placeholder keeps its type."""
    if isinstance(value, dict):
        return {render(key, variables): render(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [render(item, variables) for item in value]
    if not isinstance(value, str):
        return value
    match = re.fullmatch(r"\$\{([a-z_]+)\}", value)
    if match and match[1] in variables:
        return variables[match[1]]
    words = {key: str(item) for key, item in variables.items()}
    words |= {key + "_json": json.dumps(item) for key, item in variables.items()}
    return string.Template(value).substitute(words)


def words(values: list) -> list:
    """Command line words: a number, as from a setting's value, becomes text."""
    return [str(v) if isinstance(v, int | float) and not isinstance(v, bool) else v for v in values]


def merge_json(into: dict, extra: dict) -> None:
    """Merge the JSON `extra` into `into`, deeply; on a conflict, `extra`
    wins, lists too."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            merge_json(into[key], value)
        else:
            into[key] = value


@dataclass(frozen=True)
class Prepared:
    """What an agent needs for one launch, before the sandbox runs it."""

    argv: list[str]
    model: str  # The model ID after settings, which may pick their own model.
    environment: dict
    stdin: str | None  # Prompt text for stdin, if the recipe reads it there.
    files: list[tuple[str, str, str]]  # (path as the harness sees it, text, mode); see `file_mode`.


def file_mode(spec: dict) -> str:
    """How a launch writes a recipe file: "replace" it, "append" to it, or
    "merge" its JSON into the file already on disk."""
    if spec.get("merge"):
        return "merge"
    return "append" if spec.get("append") else "replace"


@dataclass(frozen=True)
class Recipe:
    source: str  # The text the recipe came from: its file, or the start command.
    data: dict
    version: str = "unknown"  # What the harness reports.

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def command(self) -> list[str]:
        return self.data["command"]

    @property
    def apis(self) -> tuple[str, ...]:
        return tuple(api for api in APIS if api in self.data.get("apis", {}))

    @property
    def native(self) -> dict:
        """The agent's own tools, by what they do: "shell", "read", "write",
        "edit" and "subagent"."""
        return self.data.get("native", {})

    def learned(self, version: str, native: dict) -> "Recipe":
        """The recipe with what the suite found out about the harness. A tool
        that the recipe names itself stays."""
        return replace(self, version=version, data={**self.data, "native": {**native, **self.native}})

    @property
    def subagent(self) -> list[dict]:
        """The calls that hand a task to a sub-agent and bring back its
        answer: one, or one that starts it and others that wait for it."""
        spec = self.native.get("subagent", [])
        return spec if isinstance(spec, list) else [spec]

    def bootstrap(self, server: str) -> list[dict]:
        """The calls that load an MCP server's deferred tools, for the model."""
        return render(self.data.get("mcp", {}).get("bootstrap", []), {"server": server})

    def route(self, server: str) -> dict | None:
        """How the model reaches an MCP server's tool behind the agent's own tool."""
        spec = self.data.get("mcp", {}).get("route")
        if spec is None:
            return None
        return {**spec, "find": render(spec["find"], {"server": server})} if "find" in spec else spec

    def transport(self, name: str) -> bool | str:
        """True if the recipe connects MCP servers over a transport; else the
        reason it cannot, or False."""
        if name in self.data.get("mcp", {}):
            return True
        return self.data.get("unsupported", {}).get(f"mcp-{name}", False)

    @property
    def instructions(self) -> list[str]:
        """The instruction files the agent reads from the workspace."""
        return self.data.get("instructions", [])

    def supports(self, setting: str) -> bool | str:
        """True if the recipe configures a setting; else the reason it cannot."""
        if setting in self.data.get("settings", {}):
            return True
        return self.data.get("unsupported", {}).get(setting, False)

    @property
    def trust(self) -> dict[str, str]:
        """The launch settings of a user who trusts the workspace, where the
        agent has to be told."""
        return {"workspace-trust": "suite"} if self.supports("workspace-trust") is True else {}

    def lacks(self, feature: str) -> str | None:
        """Why the agent lacks a feature it has unless its recipe says so,
        such as images: the reason `[unsupported]` documents, or None."""
        return self.data.get("unsupported", {}).get(feature)

    def tools(self, source: str) -> bool:
        if source == "mcp":
            return self.transport("stdio") is True
        if source == "native":
            return "shell" in self.native
        return True

    def prepare(
        self,
        variables: dict,
        api: str,
        tools: str,
        settings: dict,
        prompt: str,
        first: bool,
        servers: list[dict] | None = None,
    ) -> Prepared:
        """The launch for `api` with per-launch `settings` like {"effort": "high"}.

        With MCP tools, `[mcp]` applies once, and the template of each server's
        transport, `[mcp.stdio]` for one, once per server with its `${server}`
        name and, over HTTP, its `${server_url}`. JSON files that layers write
        to one path merge."""
        data, scope = self.data, self.data["apis"][api]
        variables = {**variables, "prompt": prompt}
        for key, value in {**data.get("variables", {}), **scope.get("variables", {})}.items():
            variables[key] = render(value, variables)
        # Each layer with its own variables: a setting's ${value}, or a
        # server's ${server}, applies only to its own arguments and files.
        # The top level's `args` are the base arguments, which come first.
        layers: list[tuple[dict, dict]] = [(without_args(data), {}), (scope, {})]
        if tools == "mcp":
            layers.append((data.get("mcp", {}), {}))
            for server in servers or [{"server": "suite", "transport": "stdio"}]:
                layers.append((data["mcp"][server["transport"]], server))
        for name, value in settings.items():
            spec = data.get("settings", {}).get(name)
            if spec is None:
                raise ValueError(f"{self.name} has no setting {name}")
            for key, item in spec.get("variables", {}).items():
                variables[key] = render(item, variables | {"value": value})
            layers.append((spec, {"value": value}))
        # The base arguments: the top level's, unless a setting's `base_args`
        # replace them; the last such setting wins.
        base = data.get("args", []), {}
        base = next(((layer["base_args"], extra) for layer, extra in reversed(layers) if "base_args" in layer), base)
        argv = [*self.command, *words(render(base[0], variables | base[1]))]
        environment: dict = {}
        files: list = []
        documents: dict[str, dict] = {}  # Path: the JSON that layers merge into it.
        for layer, extra in layers:
            local = variables | extra
            argv += words(render(layer.get("args", []), local))
            environment |= render(layer.get("environment", {}), local)
            for spec in layer.get("files", []):
                if spec.get("once") and not first:
                    continue
                path = render(spec["path"], local)
                if "json" in spec and path in documents:
                    merge_json(documents[path], render(spec["json"], local))
                elif "json" in spec:
                    documents[path] = render(spec["json"], local)
                    files.append((path, documents[path], file_mode(spec)))
                else:
                    files.append((path, render(spec["text"], local), file_mode(spec)))
        files = [(path, json.dumps(t, indent=2) if isinstance(t, dict) else t, mode) for path, t, mode in files]
        mode = data.get("input", "file")
        if mode == "argv":
            if flag := data.get("prompt_flag"):
                argv.append(flag)
            argv.append(prompt)
        return Prepared(argv, variables["model"], environment, prompt if mode == "stdin" else None, files)


def without_args(layer: dict) -> dict:
    return {key: value for key, value in layer.items() if key != "args"}


def load(path: str | Path) -> Recipe:
    path = Path(path)
    source = path.read_text()
    data = tomllib.loads(source)
    if not NAME.fullmatch(data.get("name", "")):
        raise ValueError(f"{path}: name must be lowercase letters, digits, dashes")
    if not data.get("command") or not data.get("apis") or not set(data["apis"]) <= set(APIS):
        raise ValueError(f"{path}: needs a command and apis from {APIS}")
    if unknown := data.keys() - KEYS:
        raise ValueError(f"{path}: unknown keys: {', '.join(sorted(unknown))}")
    # The report names the restriction, and two servers must not share an entry.
    if "mode" not in data.get("settings", {}).get("read-only", {"mode": ""}):
        raise ValueError(f"{path}: [settings.read-only] needs a mode")
    for transport in data.get("mcp", {}).keys() & set(TRANSPORTS):
        needed = ("${server}",) if transport == "stdio" else ("${server}", "${server_url}")
        if not all(name in re.sub(r"_json}", "}", json.dumps(data["mcp"][transport])) for name in needed):
            raise ValueError(f"{path}: [mcp.{transport}] needs {' and '.join(needed)}")
    return Recipe(source, data)


def from_command(line: str, api: str) -> Recipe:
    """A recipe for a harness that takes its provider from the usual
    environment variables. It reads the prompt from stdin, unless its command
    has a place for ${prompt} or ${prompt_file}."""
    words = shlex.split(line)
    if not words:
        raise ValueError("The start command is empty")
    # The program, such as `python agent.py`, ends at its first option.
    end = next((n for n, word in enumerate(words) if n and (word.startswith("-") or "${" in word)), len(words))
    name = re.sub(r"[^a-z0-9]+", "-", Path(words[end - 1]).stem.lower()).strip("-")
    data = {
        "name": name or "agent",
        "command": words[:end],
        "args": words[end:],
        "input": "file" if "${prompt" in line else "stdin",
        "environment": {
            "OPENAI_BASE_URL": "${provider_url}/v1",
            "OPENAI_API_KEY": API_KEY,
            "OPENAI_MODEL": "${model}",
            "ANTHROPIC_BASE_URL": "${provider_url}",
            "ANTHROPIC_API_KEY": API_KEY,
            "ANTHROPIC_MODEL": "${model}",
        },
        "apis": {api: {}},
    }
    return Recipe(line, data)
