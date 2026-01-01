"""Where each result file lives.

The fact builders were written against the folder layout the experiments produced
(`experiments/lane_K_.../analysis/K_FACTS.json` and so on). In this packet the same files are
arranged by subject under `data/`. `data/SOURCES.json` maps one to the other, and `RES_ROOT` below
lets the builders keep their original, readable references:

    RES_ROOT / "experiments" / "lane_K_dose_curve_subspace_random_and_wordnorms" / "LANE_K_CAUSAL_MASTER.tsv"

opens `data/clockwork_and_steering/dose_random_norms/LANE_K_CAUSAL_MASTER.tsv`.
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
from pathlib import Path, PurePosixPath

DATA = Path(os.environ.get("PACKET_DATA") or Path(__file__).resolve().parents[2] / "data")
OUT_DIR = Path(os.environ.get("PACKET_BUILD") or Path(__file__).resolve().parents[2] / "build")
_INDEX = json.loads((DATA / "SOURCES.json").read_text(encoding="utf-8"))
_DIRS = {str(p) for k in _INDEX for p in PurePosixPath(k).parents if str(p) != "."}


class Source(os.PathLike):
    """A path in the original layout that opens the matching file in `data/`."""

    def __init__(self, *parts):
        self._p = PurePosixPath(*parts) if parts else PurePosixPath()

    def __truediv__(self, other):
        return Source(self._p, str(other))

    key = property(lambda self: str(self._p))
    name = property(lambda self: self._p.name)
    stem = property(lambda self: self._p.stem)
    suffix = property(lambda self: self._p.suffix)
    parts = property(lambda self: self._p.parts)
    parent = property(lambda self: Source(self._p.parent))
    parents = property(lambda self: [Source(p) for p in self._p.parents])

    def __fspath__(self):
        return str(DATA / _INDEX[self.key]) if self.key in _INDEX else str(DATA / "not_in_packet" / self.key)

    def __str__(self):
        return "data/" + _INDEX[self.key] if self.key in _INDEX else "src:" + self.key

    def __repr__(self):
        return f"Source({str(self)!r})"

    __hash__ = lambda self: hash(self._p)
    __eq__ = lambda self, o: isinstance(o, Source) and self._p == o._p
    __lt__ = lambda self, o: self._p < o._p

    def is_file(self):
        return self.key in _INDEX

    def is_dir(self):
        return self.key in _DIRS or self.key == "."

    def exists(self):
        return self.is_file() or self.is_dir()

    def resolve(self):
        return self

    def relative_to(self, other):
        return self._p.relative_to(other._p if isinstance(other, Source) else str(other))

    def open(self, mode="r", encoding=None, **kw):
        return io.open(os.fspath(self), mode, encoding=encoding, **kw)

    def read_text(self, encoding="utf-8", errors=None):
        return Path(os.fspath(self)).read_text(encoding=encoding, errors=errors)

    def read_bytes(self):
        return Path(os.fspath(self)).read_bytes()

    def iterdir(self):
        n = len(self._p.parts)
        return iter(sorted({Source(*PurePosixPath(k).parts[: n + 1]) for k in _INDEX if PurePosixPath(k).parts[:n] == self._p.parts and len(PurePosixPath(k).parts) > n}))

    def glob(self, pattern):
        pat, n = PurePosixPath(str(pattern)).parts, len(self._p.parts)
        hits = set()
        for k in list(_INDEX) + list(_DIRS):
            q = PurePosixPath(k).parts
            if q[:n] == self._p.parts and _match(q[n:], pat):
                hits.add(Source(*q))
        return iter(sorted(hits))

    rglob = lambda self, pattern: self.glob("**/" + str(pattern))


def _match(parts, pat):
    if not pat:
        return not parts
    if pat[0] == "**":
        return any(_match(parts[i:], pat[1:]) for i in range(len(parts) + 1))
    return bool(parts) and fnmatch.fnmatchcase(parts[0], pat[0]) and _match(parts[1:], pat[1:])


RES_ROOT = Source()
LANES = RES_ROOT / "experiments"


def load_keyed(path):
    """A table saved as JSON whose keys were tuples: {"keys": [[...], ...], "values": [...]}."""
    import numpy as np

    def back(o):
        if isinstance(o, dict):
            if set(o) == {"__keys__", "__values__"}:
                return {(tuple(k) if isinstance(k, list) else k): back(v) for k, v in zip(o["__keys__"], o["__values__"])}
            if set(o) == {"__array__"}:
                return np.array(o["__array__"])
            return {k: back(v) for k, v in o.items()}
        return [back(v) for v in o] if isinstance(o, list) else o

    with io.open(os.fspath(path), encoding="utf-8") as fh:
        return back(json.load(fh))
