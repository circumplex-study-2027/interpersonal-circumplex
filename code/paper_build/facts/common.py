"""Shared helpers: file readers, number formats, and Facts.add(), which records every value with its source."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LANES  # noqa: E402

import csv
import json
import re
from pathlib import Path

MODELS = ["L", "Q", "Q9", "G"]

def lane(prefix: str) -> Path:

    hits = sorted(p for p in LANES.iterdir() if p.is_dir() and p.name.startswith(prefix))
    assert len(hits) == 1, f"lane prefix {prefix!r} matched {[h.name for h in hits]}"
    return hits[0]

def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))

def read_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

def one(rows: list[dict], **where) -> dict:

    hits = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in where.items())]
    assert len(hits) == 1, f"{where} matched {len(hits)} rows"
    return hits[0]

def i(x) -> str:

    return f"{int(round(float(x))):,}"

def f(x, nd: int = 1) -> str:

    return f"{float(x):.{nd}f}"

def s(x, nd: int = 1) -> str:

    v = round(float(x), nd)
    if v == 0:
        return f"{0:.{nd}f}"
    return f"{v:+.{nd}f}"

def ci(lo, hi, nd: int = 1, signed: bool = True) -> str:

    g = s if signed else f
    return f"[{g(lo, nd)}, {g(hi, nd)}]"

def r2(x) -> str:

    return s(x, 2)

_MINUS = re.compile(r"(?<![\w.])-(?=[\d.])")

def tex(ascii_value: str) -> str:

    out = _MINUS.sub(lambda m: "$-$", ascii_value)
    out = re.sub(r"(?<=\d),(?=\d{3}\b)", "{,}", out)
    return out

class Facts:
    def __init__(self, prefix: str):
        assert prefix.startswith("d15."), prefix
        self.prefix = prefix.rstrip(".") + "."
        self.rows: list[dict] = []
        self.problems: list[str] = []

    def add(self, key: str, value: str, *, expect: str | None, source, selector: str,
            live: bool = False, disk_only: bool = False, note: str = "") -> None:

        assert isinstance(value, str), (key, value)
        full = self.prefix + key
        assert re.fullmatch(r"[A-Za-z0-9.\-_]+", full), f"bad key {full!r}"
        assert full not in {r["key"] for r in self.rows}, f"duplicate key {full}"
        if expect is None:
            assert live or disk_only, f"{full}: expect=None needs live=True or disk_only=True"
        elif value != expect:
            self.problems.append(f"{full}: disk says {value!r}, report says {expect!r}  [{selector}]")
        self.rows.append({
            "key": full, "ascii": value, "tex": tex(value), "expect": "" if expect is None else expect,
            "source": str(source), "selector": selector, "live": "1" if live else "0",
            "disk_only": "1" if disk_only else "0", "note": note,
        })

    def four(self, key: str, values, *, expect, source, selector: str, **kw) -> None:

        values = list(values)
        assert len(values) == 4, (key, values)
        exp = [None] * 4 if expect is None else [e.strip() for e in expect] if not isinstance(expect, str) else [e.strip() for e in expect.split(";")]
        assert len(exp) == 4, (key, exp)
        for m, v, e in zip(MODELS, values, exp):
            self.add(f"{key}.{m}", v, expect=e, source=source, selector=f"{selector} [{m}]", **kw)
