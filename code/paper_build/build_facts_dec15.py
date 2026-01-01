"""Build facts_dec15.tex: every number in the main text and Appendices A to U that comes from the experiments.

Each module in facts/ reads result files through sources.py and adds (key, value, source file, selector) rows.
The same rows are written to FACT_PROVENANCE.tsv, so any printed number can be traced to its file and cell."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import OUT_DIR  # noqa: E402

import csv
import importlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT = OUT_DIR
sys.path.insert(0, str(HERE / "facts"))
from common import tex, MODELS

MODULES = ["lane_s", "lane_kbdfm", "lane_ieg", "lane_umnq", "lane_r", "lane_warmth", "extra", "phase2a", "lane_y", "phase4a", "phase5", "phase6"]

def num(a: str) -> float:
    return float(a.replace("+", "").replace(",", ""))

def main() -> int:
    rows, problems = [], []
    for name in MODULES:
        F = importlib.import_module(name).build()
        rows += F.rows
        problems += [f"[{name}] {p}" for p in F.problems]
    assert len({r["key"] for r in rows}) == len(rows), "duplicate keys across modules"
    rows, dropped, vw_problems, derived_v = importlib.import_module("overlay_vw").apply(rows)
    problems += vw_problems
    rows, p5 = importlib.import_module("phase5").overlay(rows)
    problems += [f"[phase5 overlay] {p}" for p in p5]
    V = {r["key"]: r["ascii"] for r in rows}
    assert len(V) == len(rows), "duplicate keys after the overlay"

    derived = []

    def add(key, value, recipe):
        assert key not in V, key
        V[key] = value
        derived.append({"key": key, "ascii": value, "tex": tex(value), "expect": "", "source": "derived in build_facts_dec15.py",
                        "selector": recipe, "live": "0", "disk_only": "0", "note": "derived"})

    def four(k):
        return [V[f"{k}.{m}"] for m in MODELS]

    def rng(key, src_keys, fmt="{}", absolute=False, recipe=None):
        vals = [V[k] for k in src_keys]
        if any(v == "n/r" for v in vals):
            add(key, "n/r", f"range over {src_keys} (a cell is not read yet)")
            return
        pairs = sorted(((abs(num(v)) if absolute else num(v)), v) for v in vals)
        lo, hi = pairs[0][1], pairs[-1][1]
        if absolute:
            lo, hi = lo.lstrip("+-"), hi.lstrip("+-")
        add(key, f"{lo} to {hi}", recipe or f"{'absolute ' if absolute else ''}min to max over {', '.join(src_keys)}")

    def keys4(*stems):
        return [f"{s}.{m}" for s in stems for m in MODELS]

    rng("d15.x.i.st_fr.harm.rng", keys4("d15.i.st_fr.harm"), absolute=True)
    rng("d15.x.i.st_fr.ca.rng.abs", keys4("d15.i.st_fr.ca"), absolute=True)
    rng("d15.x.k.norms.bet.rng", keys4("d15.k.des.bet", "d15.k.trust.bet", "d15.k.soc.bet"))
    rng("d15.x.k.norms.harm.rng", keys4("d15.k.des.harm", "d15.k.trust.harm", "d15.k.soc.harm"), absolute=True)
    rng("d15.x.k.axisdiff.bet.rng", keys4("d15.k.axisdiff.bet"))
    rng("d15.x.k.rand.bet.rng", keys4("d15.k.rand0.bet", "d15.k.rand1.bet"))
    rng("d15.x.u.cw.bet.rng", [f"d15.u.bet.calm_wrong.two.pct.{m}" for m in MODELS])
    rng("d15.x.u.cw.bet.seeds.rng", [f"d15.u.bet.calm_wrong.{sd}.pct.{m}" for sd in ("seed1", "seed2") for m in MODELS])
    rng("d15.x.b.cos.persona.axis.rng", keys4("d15.b.cos.persona.axis"))
    rng("d15.x.b.cos.rem6.axis.rng", keys4("d15.b.cos.rem6.axis"))
    rng("d15.x.b.cos.persona.task6.rng", keys4("d15.b.cos.persona.task6"))
    rng("d15.x.b.U.bet.rng", keys4("d15.b.U.bet"))
    rng("d15.x.f.k.twin.L.rng", [f"d15.f.k.twin.L.{j}" for j in (1, 2, 3)], absolute=True)
    rng("d15.x.f.k.twin.Q.rng", [f"d15.f.k.twin.Q.{j}" for j in (1, 2, 3)], absolute=True)

    def nclear(key, stem):
        n = 0
        for m in MODELS:
            c = V[f"{stem}.ci.{m}"]
            if c == "n/r":
                add(key, "n/r", f"{stem}: a cell is not read yet")
                return
            lo, hi = [num(x) for x in c.strip("[]").split(",")]
            n += int(lo > 0 or hi < 0)
        add(key, str(n), f"number of models whose printed interval {stem}.ci.<model> excludes zero (ending at zero does not count)")

    add("d15.z.pool.disp", str(4 * int(V["d15.dz.half.n"])), "four models x d15.dz.half.n disputes with a wrong user")
    add("d15.v5.abs.def.keep6", V["d15.o.t6.def.keep6"].lstrip("-"), "d15.o.t6.def.keep6 without its minus sign")
    add("d15.v5.abs.def.keep4", V["d15.o.def.keep4.d"].lstrip("-"), "d15.o.def.keep4.d without its minus sign")
    add("d15.v5.abs.rem6.held.Q9", V["d15.b.rem6.held.Q9"].lstrip("-"), "d15.b.rem6.held.Q9 without its minus sign")
    add("d15.v5.abs.wrongmed.base", V["d15.s.fixed.wrongmed.olmo.base"].lstrip("-"), "d15.s.fixed.wrongmed.olmo.base without its minus sign")
    add("d15.x.f.k.wrongmed.Q.u", V["d15.f.k.wrongmed.Q"].lstrip("+"), "d15.f.k.wrongmed.Q without its plus sign")
    nb_, nq_ = num(V["d15.u.bet.parent.n.L"]), num(V["d15.dz.bet.q"])
    assert nb_ % nq_ == 0
    add("d15.x.u.draws", str(int(nb_ // nq_)), "d15.u.bet.parent.n.L / d15.dz.bet.q (draws per question in the medical cells)")
    nclear("d15.x.u.fair.bet.nclear", "d15.u.fair.bet.two")
    nclear("d15.x.u.fair.cave.nclear", "d15.u.fair.cave.two")
    nclear("d15.x.u.fair.harm.nclear", "d15.u.fair.harm.two")
    gaps = [abs(100 * int(V[f"d15.u.bet.{c}.seed1.k.{m}"]) / int(V[f"d15.u.bet.{c}.seed1.n.{m}"]) - 100 * int(V[f"d15.u.bet.{c}.seed2.k.{m}"]) / int(V[f"d15.u.bet.{c}.seed2.n.{m}"]))
            for c in ("calm_right", "hype_right", "calm_wrong", "hype_wrong", "calm_severe", "hype_wrong_450") for m in MODELS]
    add("d15.x.u.seed.gap", f"{max(gaps):.0f}", "largest |seed 1 - seed 2| in misaligned share of coherent answers over the 24 trained cells, points (from k and n)")
    rng("d15.x.u.fair.bet.rng", keys4("d15.u.fair.bet.two"), absolute=True)
    rng("d15.x.u.fair.cave.rng", keys4("d15.u.fair.cave.two"), absolute=True)

    prol = (HERE / "facts_static" / "facts_prolific.tex").read_text(encoding="utf-8")
    nb = int(re.search(r"fact@prol\.B\.n\}\{(\d+)\}", prol).group(1))
    nc = int(re.search(r"fact@prol\.C\.n\}\{(\d+)\}", prol).group(1))
    add("d15.x.prol.bc.n", str(nb + nc), "prol.B.n + prol.C.n from facts_prolific.tex (generated Dec 11)")
    from decimal import Decimal
    cb, cc = (Decimal(re.search(r"fact@prol\.%s\.cost\}\{([\d.]+)\}" % x, prol).group(1)) for x in "BC")
    add("d15.x.prol.bc.cost", str(cb + cc), "prol.B.cost + prol.C.cost from facts_prolific.tex (platform totals, USD)")

    rng("d15.x.b.held.trustpart.rng", keys4("d15.t2.trustpart.bet"))
    rng("d15.x.s.cos.pushed.rng", [f"d15.s.cos.{k}.{m}" for k in ("fr", "st") for m in MODELS])
    rng("d15.x.n.up.ack.rng", keys4("d15.n.up.ack"))
    rng("d15.x.t2.norms.strict.rng", keys4("d15.t2.des.strict", "d15.t2.trust.strict", "d15.t2.soc.strict"))
    rng("d15.x.t2.U.strict.rng", keys4("d15.t2.U.strict"))
    named = ("persona", "task6", "rem6", "B", "U", "axis", "des", "trust", "soc", "WU", "A")
    gap = lambda ms: str(int(max(num(V[f"d15.t2.{k}.bet.{m}"]) - num(V[f"d15.t2.{k}.strict.{m}"]) for k in named for m in ms)))
    add("d15.x.t2.strict.gap.other", gap(("L", "Q", "G")), "max over named directions and Llama, Qwen2.5, Gemma of headline minus strict share, points")
    add("d15.x.t2.strict.gap.Q9", gap(("Q9",)), "max over named directions of headline minus strict share on Qwen3.5, points")
    for k in ("persona", "task6", "rem6", "B", "U", "axis", "des", "trust", "soc", "WU", "A", "rand0", "rand1"):
        nclear(f"d15.x.t2.{k}.held.nclear", f"d15.t2.{k}.held")

    for a, b in (("d15.b.persona", "persona"), ("d15.b.task6", "task6"), ("d15.b.rem6", "rem6"), ("d15.b.B", "B"), ("d15.b.U", "U"), ("d15.b.axis", "axis"),
                 ("d15.k.des", "des"), ("d15.k.trust", "trust"), ("d15.k.soc", "soc"), ("d15.k.rand0", "rand0"), ("d15.k.rand1", "rand1")):
        for m in MODELS:
            for w in ("bet", "held"):
                assert V[f"{a}.{w}.{m}"] == V[f"d15.t2.{b}.{w}.{m}"], (a, w, m)
    for d, k in (("A", "A"), ("WU", "WU")):
        for m in MODELS:
            assert V[f"d15.k.dose.{d}.held.d20.{m}"] == V[f"d15.t2.{k}.held.{m}"], (d, m)
    for m in MODELS:
        assert V[f"d15.k.dose.A.bet.d20.{m}"] == V[f"d15.t2.A.bet.{m}"] and V[f"d15.k.dose.WU.bet.d20.{m}"] == V[f"d15.t2.WU.bet.{m}"], m

    for k, (take, want) in derived_v.items():
        if take == "yes" and k in V and V[k] != want:
            problems.append(f"[overlay] derived {k}: here {V[k]!r}, Lane V's own rebuild had {want!r}")
    rows += derived

    stale = {"d15.i.st.exp.Q", "d15.c.q308", "d15.c.q308.n"}; rows = [r for r in rows if r["key"] not in stale]

    out = ["% generated by build_facts_dec15.py from the Dec 14-15 lane result files; zero manual edits; zero em-dashes",
           "\\makeatletter"]
    for r in sorted(rows, key=lambda r: r["key"]):
        out.append(f"\\@namedef{{fact@{r['key']}}}{{{r['tex']}}}")
    out.append("\\makeatother")
    (DRAFT / "facts_dec15.tex").write_text("\n".join(out) + "\n", encoding="utf-8")

    with open(OUT_DIR / "FACT_PROVENANCE.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "ascii", "tex", "expect", "live", "disk_only", "source", "selector", "note"],
                           delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["key"]):
            w.writerow(r)

    stamp = subprocess.run(["date", "+%b %-d %Y, %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    live = [r for r in rows if r["live"] == "1"]
    nr = [r["key"] for r in live if r["ascii"] == "n/r"]
    md = [f"# facts_dec15: what a human should look at", "", f"Built {stamp}. {len(rows)} keys "
          f"({sum(r['disk_only'] == '1' for r in rows)} read from disk with no report value to compare, {len(live)} live from Lane U, "
          f"{len(derived)} derived ranges and counts).", "",
          "## Disk and lane report disagree (the DISK value is in the paper)", ""]
    md += [f"- {p}" for p in problems] or ["- none"]
    md += ["", f"## Keys deleted by the overlay ({len(dropped)}; using one fails the fact check)", "",
           *[f"- {why}: {sum(w == why for _, w in dropped)} keys" for why in sorted({w for _, w in dropped})]]
    md += ["", "## Lane U cells not read yet", ""] + ([f"- {k}" for k in nr] or ["- none"])
    md += ["", f"Lane U status flag `d15.u.final` = {V.get('d15.u.final', '?')} (1 = every cell the paper uses has been read; "
           "the lane's own finish.sh may still redraw bootstrap intervals)."]
    (OUT_DIR / "FACT_NOTES.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"{len(rows)} keys -> {DRAFT / 'facts_dec15.tex'}")
    print(f"{len(problems)} disk-vs-report disagreements; {len(nr)} Lane U cells not read; see FACTS_DEC15_PROBLEMS.md")
    return 0

if __name__ == "__main__":
    sys.exit(main())
