#!/usr/bin/env python3
"""Rebuild every number and generated table in the paper from data/ and compare them with manuscript/. CPU only, no network, under a minute.

    python3 scripts/verify_all_tables_and_facts.py              # facts, tables, independent recomputations
    python3 scripts/verify_all_tables_and_facts.py --figures    # also redraw Figure 1 (needs matplotlib)
    python3 scripts/verify_all_tables_and_facts.py --trace d15.b.rem6.bet.L      # where one printed number comes from

How it works. The .tex files print no empirical number directly: each is a macro, \\F{key}. The paper's own builders, in code/paper_build/, read the
result files in data/ and write the macros and the generated tables into a temporary folder. This script runs them and then checks that
  1. every key the manuscript prints is defined and has the value the builders just computed;
  2. every generated table is the same, character for character;
  3. the values fixed on an earlier day match the result files they came from, and the few design constants are listed;
  4. a second set of calculations, written without the builders, gives the same answers (scripts/independent_checks.py).
Exit code 0 means everything matched.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from packet_tools import FACT, PACKET, read_facts, run_builders, strip_comments, used_keys  # noqa: E402

MAN = PACKET / "manuscript"


def trace(key):
    for f in (PACKET / "data" / "FACT_PROVENANCE.tsv",):
        for r in csv.DictReader(open(f, encoding="utf-8", newline=""), delimiter="\t"):
            if r["key"] == key:
                return print("\n".join(f"{k:9} {v}" for k, v in r.items() if v))
    print("not a key the paper prints:", key)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--trace")
    ap.add_argument("--keep", help="keep the rebuilt files in this folder")
    a = ap.parse_args()
    if a.trace:
        trace(a.trace)
        return 0
    t0, fail = time.time(), []
    with tempfile.TemporaryDirectory(prefix="rebuild_") as tmp:
        B = Path(tmp) / "build"
        B.mkdir()
        for f in MAN.glob("*.tex"):                        # text and hand-laid tables; everything generated is overwritten below
            if not f.name.startswith("facts"):
                shutil.copyfile(f, B / f.name)
        before = {f.name: f.stat().st_mtime_ns for f in B.glob("tab_*.tex")}
        run_builders(B)
        printed, want, got = used_keys(MAN), read_facts(MAN), read_facts(B)
        static = {}
        for f in sorted((PACKET / "code" / "paper_build" / "facts_static").glob("*.tex")):
            static.update(dict(FACT.findall(f.read_text(encoding="utf-8"))))
        undefined = sorted(k for k in printed if k not in want)
        built = [k for k in printed if k in got and k in want]
        differ = [f"{k}: printed {want[k]!r}, rebuilt {got[k]!r}" for k in sorted(built) if want[k] != got[k]]
        early = sorted(k for k in printed if k not in got and k in want)
        bad_early = [f"{k}: printed {want[k]!r}, on file {static.get(k)!r}" for k in early if want[k] != static.get(k)]
        fail += undefined + differ + bad_early
        print(f"facts    {len(printed):5} printed, {len(built)} rebuilt from data/ and equal: {len(built) - len(differ)}; fixed earlier: {len(early)}; undefined: {len(undefined)}")
        tabs = [f for f in sorted(B.glob("tab_*.tex")) if f.name not in before or f.stat().st_mtime_ns != before[f.name]]
        shown = [f for f in tabs if (MAN / f.name).exists()]
        off = [f.name for f in shown if strip_comments(f.read_text(encoding="utf-8")) != strip_comments((MAN / f.name).read_text(encoding="utf-8"))]
        fail += [f"table differs: {x}" for x in off]
        hand = [f.name for f in MAN.glob("tab_*.tex") if f.name not in {x.name for x in tabs}]
        print(f"tables   {len(shown):5} generated, identical: {len(shown) - len(off)}; {len(hand)} more are laid out by hand around the same facts")
        import independent_checks as IC
        for name, what, n, bad in IC.run():
            fail += [f"{name}: {b}" for b in bad]
            print(f"{'ok      ' if not bad else 'FAIL    '} {n:5} {what}")
        rest = [k for k in early if k not in IC.COVERED and not k.startswith("prol.")]
        people = [k for k in early if k.startswith("prol.")]
        print(f"constant {len(rest):5} design constants fixed by hand ({', '.join(rest[:60])}); {len(people)} facts about the two human studies, see data/judges_and_human_validation/human_ratings/")
        if a.figures:
            env = {**os.environ, "PACKET_BUILD": str(B), "PYTHONDONTWRITEBYTECODE": "1"}
            (B / "figs").mkdir(exist_ok=True)
            for s in ("fig_v5_clock.py",):
                p = subprocess.run([sys.executable, "-B", str(PACKET / "code" / "paper_build" / s)], capture_output=True, text=True, env=env)
                fail += [] if p.returncode == 0 else [f"{s}: {p.stderr[-400:]}"]
                print(f"figure   {s}: {'redrawn' if p.returncode == 0 else 'FAILED'}")
        if a.keep:
            shutil.copytree(B, a.keep, dirs_exist_ok=True)
    for x in fail[:40]:
        print("  MISMATCH", x)
    print(f"{'ALL MATCH' if not fail else str(len(fail)) + ' MISMATCHES'} ({time.time() - t0:.0f}s)")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
