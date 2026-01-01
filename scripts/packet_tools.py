"""Small helpers shared by the packet's scripts: TeX comments, fact keys, and the builders' run order."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

PACKET = Path(__file__).resolve().parents[1]
BUILD_ORDER = ["build_restored_v3.py", "build_facts_dec15.py", "build_tables_dec15.py", "build_tables_v5.py"]
FACT = re.compile(r"^\\@namedef\{fact@([^}]+)\}\{(.*)\}$", re.M)
MODELS = ("L", "Q", "Q9", "G")


def strip_comments(tex: str) -> str:
    r"""Remove every % comment the way TeX reads it, so the typeset page can't change.

    A line that is only a comment disappears. A comment after text also swallows the line break and the spaces that start
    the next line. Escaped percent signs (\%) stay, and so does a % inside \url{...}.
    """
    out, join = [], False
    for line in tex.split("\n"):
        i, depth_url = 0, -1
        cut = None
        while i < len(line):
            c = line[i]
            if c == "\\":
                if line.startswith("\\url{", i) or line.startswith("\\href{", i):
                    depth_url = line.find("}", i)
                i += 2
                continue
            if c == "%" and i > depth_url:
                cut = i
                break
            i += 1
        if cut is None:
            if join and line.strip():
                out[-1] += line.lstrip()
            else:
                out.append(line)
            join = False
            continue
        head = line[:cut]
        if not head.strip():          # the whole line is a comment; TeX drops it, and a pending join stays pending
            continue
        if join:
            out[-1] += head.lstrip()
        else:
            out.append(head)
        join = True
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip("\n") + "\n"


def percent_comments(tex: str) -> int:
    """How many % signs would still start a comment."""
    t = re.sub(r"\\(?:url|href)\{[^}]*\}", "", tex)
    return len(re.findall(r"(?<!\\)(?:\\\\)*%", t))


def used_keys(folder: Path) -> set[str]:
    """Every fact key the manuscript prints, including the keys behind its four- and five-model shorthands."""
    keys: set[str] = set()
    for f in sorted(folder.glob("*.tex")):
        if f.name.startswith("facts"):
            continue
        t = f.read_text(encoding="utf-8")
        keys |= {k for k in re.findall(r"\\F\{([^}#]+)\}", t)}
        keys |= {f"{s}.{m}" for s in re.findall(r"\\fourt?\{([^}#]+)\}", t) for m in MODELS}
        keys |= {f"{s}.{m}" for s in re.findall(r"\\fivet?\{([^}#]+)\}", t) for m in MODELS + ("O3",)}
    return keys


def read_facts(folder: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(folder.glob("facts*.tex")):
        out.update(dict(FACT.findall(f.read_text(encoding="utf-8"))))
    return out


def run_builders(build: Path, python: str = sys.executable) -> str:
    """Rebuild every fact and generated table from data/ into `build`. CPU only, no network."""
    env = {**os.environ, "PACKET_BUILD": str(build), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    log = ""
    for b in BUILD_ORDER:
        p = subprocess.run([python, "-B", str(PACKET / "code" / "paper_build" / b)], capture_output=True, text=True, env=env)
        log += p.stdout + p.stderr
        if p.returncode:
            raise RuntimeError(f"{b} stopped:\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")
    return log
