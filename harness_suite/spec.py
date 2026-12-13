"""The tree of SPEC.md: areas, their sections, and the cases in each, with
the check ID of each case the suite measures."""

import re
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "SPEC.md"
AREA = re.compile(r"^## (\d+)\. (.+)$")
SECTION = re.compile(r"^### (\d+\.\d+) (.+)$")
CHECK = re.compile(r"`([a-z0-9.-]+)`")


def tree(path: Path = PATH) -> list[dict]:
    """Read the numbered outline. Only lines starting with a check ID list checks."""
    areas: list[dict] = []
    for line in path.read_text().splitlines():
        if found := AREA.match(line):
            areas.append({"number": found[1], "title": found[2], "intro": "", "sections": []})
        elif not areas:
            continue
        elif line.startswith("## "):
            break
        elif found := SECTION.match(line):
            areas[-1]["sections"].append({"number": found[1], "title": found[2], "cases": []})
        elif CHECK.match(line):
            sections = areas[-1]["sections"]
            if not sections:
                sections.append({"number": areas[-1]["number"], "title": "", "cases": []})
            sections[-1]["cases"].extend({"status": "done", "check": key} for key in CHECK.findall(line))
        elif line.strip() and not areas[-1]["sections"]:
            areas[-1]["intro"] = (areas[-1]["intro"] + " " + line.strip()).strip()
    return areas


def order(path: Path = PATH) -> dict[str, int]:
    """Each measured check's place in the spec."""
    found = [c["check"] for a in tree(path) for s in a["sections"] for c in s["cases"]]
    return {check: number for number, check in enumerate(found)}
