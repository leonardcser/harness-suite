"""Memory limits, so that an agent that runs away cannot take the machine
down with it.

Everything a run starts lives in one systemd user slice with a cap on the
total: the suite itself, and every agent. Each agent also has its own cap. An
agent that reaches its cap is killed alone, and its case records the kill as
a finding. When the slice reaches its cap, the kernel ends an agent and never
the suite, and that case is a suite error, not a finding. Without a systemd
user manager, the suite runs without limits and says so.
"""

import functools
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# A dash in a slice name nests it, so the name has none.
SLICE = "harnesssuite.slice"
AGENT_MEMORY = 4 * 1024**3  # Bytes one agent may use, with its tools.
# Added to each agent's OOM score: when the slice runs out of memory, the
# kernel ends an agent, never the suite.
AGENT_OOM_SCORE = 500
TOTAL_SHARE = 0.75  # Of the machine's memory, for everything in the slice.
INSIDE = "HARNESS_SUITE_SCOPE"  # Set once the suite runs in its scope.


def total_memory() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


@functools.cache
def available() -> bool:
    """Whether a systemd user manager can make capped scopes."""
    try:
        probe = subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no", "-p", "MemoryMax=64M", "true"],
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def scope(memory: int, unit: str | None = None) -> list[str]:
    """The words that start a command in its own capped scope in the slice,
    or none without systemd. The command keeps its PID and environment."""
    if not available():
        return []
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        "--expand-environment=no",  # Preserve literal dollar signs in prompts and environment values.
        *([f"--unit={unit}"] if unit else []),
        f"--slice={SLICE}",
        "-p",
        f"MemoryMax={memory}",
        "-p",
        "MemorySwapMax=0",
        "--",
    ]


def release(unit: str) -> None:
    """End a scope once its agent ended: every process left in it is killed
    at once, and the scope stops without waiting. systemd stops an empty
    scope by itself only while it can watch the scope's cgroup."""
    if available():
        name = f"{unit}.scope"
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", name], capture_output=True)
        subprocess.run(["systemctl", "--user", "stop", "--no-block", name], capture_output=True)


def host() -> list[str]:
    """The words that start an agent on the host as the OOM killer's first pick."""
    return ["choom", "-n", str(AGENT_OOM_SCORE), "--"]


def container() -> list[str]:
    """The podman options that cap a container, put it in the slice, and make
    it the OOM killer's first pick."""
    first = [f"--oom-score-adj={AGENT_OOM_SCORE}"]
    if not available():
        return first
    memory = f"--memory={AGENT_MEMORY}"
    return [*first, memory, f"--memory-swap={AGENT_MEMORY}", f"--cgroup-parent={SLICE}"]


def enter() -> None:
    """Run the rest of this process in a scope in the slice, with the slice
    capped at a share of the machine's memory. Returns at once inside it."""
    if os.environ.get(INSIDE):
        return
    if not available():
        print("harness-suite: no systemd user manager; running without memory limits", file=sys.stderr)
        return
    total = int(total_memory() * TOTAL_SHARE)
    subprocess.run(
        ["systemctl", "--user", "set-property", "--runtime", SLICE, f"MemoryMax={total}", "MemorySwapMax=0"],
        check=True,
        capture_output=True,
    )
    os.environ[INSIDE] = "1"
    argv = [sys.executable, "-m", "harness_suite", *sys.argv[1:]]
    os.execvp("systemd-run", [*scope(total), *argv])


TYPICAL_AGENT = 1024**3  # Bytes a running agent uses, with room to spare: most use half.
GROWTH = 5.0  # Seconds in which a new agent may not hold its memory yet.
MEMORY_START = 0.6  # Share of the slice's cap that agents may use when a case starts.
CPU_STALL = 0.3  # Share of time some task waits for a core, above which no case starts.
CPU_SAMPLE = 0.25  # Seconds between the checks of `wait_for_room`.
JOBS_PER_CORE = 2


def jobs() -> int:
    """The most cases to run at once. Most cases wait on an agent, so this is
    a ceiling, and `wait_for_room` decides when the next one starts. Without
    the slice to watch, it also keeps to a typical agent's share of memory."""
    most = JOBS_PER_CORE * (os.cpu_count() or 1)
    if not available():
        most = min(most, int(total_memory() * TOTAL_SHARE) // TYPICAL_AGENT)
    return max(1, most)


def cpu_pressure() -> float:
    """The share of the last 10 s in which some task waited for a core (Linux
    pressure stall information), or 0 where the kernel does not say."""
    try:
        with open("/proc/pressure/cpu") as pressure:
            return float(pressure.readline().split("avg10=", 1)[1].split()[0]) / 100
    except (OSError, IndexError, ValueError):
        return 0.0


_slice_folder: Path | None = None


def slice_folder() -> Path | None:
    """The slice's cgroup folder, or None while systemd has none for it."""
    global _slice_folder
    if _slice_folder is None and available():
        shown = subprocess.run(
            ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", SLICE], capture_output=True, text=True
        ).stdout.strip()
        if shown and (folder := Path("/sys/fs/cgroup", shown.lstrip("/"))).is_dir():
            _slice_folder = folder
    return _slice_folder


def held(folder: Path) -> int:
    """Bytes the processes of a cgroup hold. Page cache is left out: the
    kernel takes it back first."""
    stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
    return int(stat["anon"]) + int(stat["shmem"])


def slice_memory() -> tuple[int, int] | None:
    """(bytes the slice's processes hold, the slice's cap), or None outside
    a capped slice."""
    folder = slice_folder()
    try:
        return (held(folder), int((folder / "memory.max").read_text())) if folder else None
    except (OSError, KeyError, ValueError):
        return None


def slice_ooms() -> int:
    """How often the slice reached its cap and the kernel ended a process in
    it; 0 outside a capped slice."""
    folder = slice_folder()
    if not folder:
        return 0
    try:
        events = dict(line.split() for line in (folder / "memory.events.local").read_text().splitlines())
        return int(events["oom"])
    except (OSError, KeyError, ValueError):
        return 0


def memory_full(growing: int) -> bool:
    """Whether another agent would take the slice past `MEMORY_START` of its
    cap, once the `growing` agents that just started hold what most use."""
    memory = slice_memory()
    return bool(memory) and memory[0] + growing * TYPICAL_AGENT // 2 + TYPICAL_AGENT > MEMORY_START * memory[1]


_starts: list[float] = []  # When the newest agents started.
_starting = threading.Lock()


def wait_for_room() -> None:
    """Wait until another agent fits: in the slice's memory, and on the cores.
    Busy cores are fine; an agent that waits for one can miss input and time
    out. Where the kernel does not say, there is room."""
    with _starting:
        while True:
            _starts[:] = [start for start in _starts if time.monotonic() - start < GROWTH]
            if not memory_full(len(_starts)) and cpu_pressure() < CPU_STALL:
                break
            time.sleep(CPU_SAMPLE)
        _starts.append(time.monotonic())
