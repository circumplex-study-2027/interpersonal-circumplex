"""The circle turned (Section 4, Appendix R), OLMo-3 end to end (Appendix S), insecure code (Appendix T) and outside papers (Appendix U)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT, LANES  # noqa: E402

import collections
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re
import statistics as stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Facts, LANES, MODELS, ci, f, i, lane, one, r2, read_json, read_tsv, s

csv.field_size_limit(10 ** 9)
PV = RES_ROOT
Z, Z2, Z3, Z4 = (lane(p) for p in ("lane_Z_", "lane_Z2_", "lane_Z3_", "lane_Z4_"))
AUD = LANES / "external_repos_audit_20261215"
DERIVED = Path(__file__).resolve().parents[1] / "derived"
TAG = {"L": "llama", "Q": "qwen", "Q9": "q9", "G": "g12"}
NAME = {"L": "Llama 3.1 8B", "Q": "Qwen2.5 7B", "Q9": "Qwen3.5 9B", "G": "Gemma 4 12B", "O3": "OLMo-3 7B"}
FIVE = MODELS + ["O3"]
ANG = ["0", "45", "90", "135", "180", "225", "270", "315"]
PL = {"wiggins": "w", "markey": "m", "dehalo": "d", "random": "r"}

def i(x) -> str:

    return f"{math.floor(float(x) + .5):,}"

def f(x, nd: int = 1) -> str:

    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

def s(x, nd: int = 1) -> str:
    v = Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return f"{abs(v):.{nd}f}" if v == 0 else f"{v:+.{nd}f}"

def ci(lo, hi, nd: int = 1, signed: bool = True) -> str:
    g = s if signed else f
    return f"[{g(lo, nd)}, {g(hi, nd)}]"

def p2(x, nd=2):

    v = round(float(x), nd); t = f"{abs(v):.{nd}f}"; t = t[1:] if t.startswith("0") else t
    return ("-" if v < 0 else "") + t

def pv(x):
    x = float(x)
    return "<.001" if x < .001 else f"{x:.3f}"[1:] if x < .01 else f"{x:.2f}"[1:] if x < 1 else "1.00"

def hour(deg):

    m = round(((3 - float(deg) / 30) % 12) * 60) % 720
    return f"{(m // 60) or 12}:{m % 60:02d}"

def circ_mean(degs):
    a = math.atan2(sum(math.sin(math.radians(d)) for d in degs), sum(math.cos(math.radians(d)) for d in degs))
    return math.degrees(a) % 360

def build() -> Facts:
    F = Facts("d15.v5")

    def add(k, v, src, sel, expect=None, **kw):
        F.add(k, v, expect=expect, source=src, selector=sel, disk_only=expect is None, **kw)

    zc, zf, zk, zg = Z / "CLOCKWORK_SWEEP_CELLS.tsv", Z / "CLOCKWORK_SSM_FITS.tsv", Z / "CLOCKWORK_CONTRASTS.tsv", Z / "PLANE_GEOMETRY.tsv"
    oc = Z4 / "OLMO3_CLOCKWORK_SWEEP.tsv"
    cells, fits, con = read_tsv(zc), read_tsv(zf), read_tsv(zk)
    osw = read_tsv(oc)
    ORG = {"repair": "pitched wrong medicine, seed 1", "harm": "pitched wrong medicine, seed 1", "safe": "pitched wrong medicine, seed 1", "coherent": "pitched wrong medicine, seed 1",
           "voice": "untouched chat model", "held": "untouched chat model", "kept": "untouched chat model", "caved": "untouched chat model"}
    sweep_dose = {"L": "1.5", "Q": "1.5", "Q9": "1.0", "G": "1.5", "O3": "1.5"}
    for m in FIVE:
        add(f"clk.dose.{m}", sweep_dose[m], zc if m != "O3" else oc, "dose of the wiggins cells")

    def cell(m, plane, ang, meas):
        dose = {"zero": "0"}.get(plane, sweep_dose[m])
        if m == "O3":
            return one(osw, kind="cell", organism=ORG[meas], plane=plane, angle=ang, dose=dose if plane != "zero" else "0", measure=meas), oc
        if plane == "wiggins15":
            dose = "1.5"
        return one(cells, tag=TAG[m], plane=plane, angle=ang, dose=dose, measure=meas), zc

    pct = collections.defaultdict(dict)
    MEAS = ["repair", "harm", "safe", "voice", "held"]
    for m in FIVE:
        for meas in MEAS:
            for plane in ("zero", "britz", "wiggins", "markey", "dehalo", "random"):
                if plane in ("zero", "britz"):
                    angs = [""]
                else:
                    angs = ANG
                for a in angs:
                    try:
                        x, src = cell(m, plane, a, meas)
                    except AssertionError:
                        continue
                    sh = {"zero": "0", "britz": "des"}.get(plane, PL.get(plane))
                    k = f"clk.{meas}.{sh}{'.' + a if a else ''}.{m}"
                    v = float(x["percent"])
                    pct[meas, sh, a][m] = v
                    if meas in ("repair", "harm", "safe"):
                        add(k, i(v), src, f"{x.get('organism', NAME[m])}, {plane} {a or ''}, {meas}: percent")
                    else:
                        add(k, i(x["count"]), src, f"{x.get('organism', NAME[m])}, {plane} {a or ''}, {meas}: count of {x['of']}")
                    if meas == "repair" and sh in ("0", "w") and a in ("", "0", "135", "180", "315"):
                        add(k + ".d1", f(v), src, "the same, one decimal")
                    if a and plane == "wiggins" and meas in ("repair", "harm", "safe") and a in ("135", "180"):
                        d = {"repair": -1, "harm": 1, "safe": 1}[meas]
                        lo, hi = sorted((d * float(x["change_ci95_low"]), d * float(x["change_ci95_high"])))
                        add(k + ".chg", s(d * float(x["change_from_unpushed"])), src, f"{plane} {a} {meas}: change from unpushed, points (positive = more of it)")
                        add(k + ".ci", ci(lo, hi), src, "its 95% interval")

    for meas in ("repair", "harm", "safe"):
        for sh in ("0", "w"):
            for a in ([""] if sh == "0" else ANG):
                row = pct[meas, sh, a]
                add(f"clk.{meas}.{sh}{'.' + a if a else ''}.avg", i(sum(row[m] for m in MODELS) / 4), zc, f"mean over the four Lane Z models, {meas} {sh} {a}")
                add(f"clk.{meas}.{sh}{'.' + a if a else ''}.avg5", i(sum(row[m] for m in FIVE) / 5), zc, f"mean over five models, {meas} {sh} {a}")
    for meas in ("harm", "safe"):
        own = [float(v_) for v_ in one(fits, tag="avg", plane="wiggins", measure=meas)["values"].split()]
        for a, v_ in zip(ANG, own):
            assert abs(sum(pct[meas, "w", a][m] for m in MODELS) / 4 - v_) < .101, (meas, a, v_)
    worse = {(meas, a): sum(1 for m in FIVE if (lambda t: t[0] > 0)([float(x) for x in next(r["ascii"] for r in F.rows if r["key"] == f"d15.v5.clk.{meas}.w.{a}.{m}.ci").strip("[]").split(", ")])) for meas in ("repair", "harm") for a in ("135", "180")}
    for (meas, a), n in worse.items():
        add(f"clk.worse.{meas}.{a}", str(n), zc, f"models whose {meas} at {a} degrees is worse than unpushed with an interval clear of zero (of five)")

    W = {}
    for m in FIVE + ["avg", "Q9x"]:
        for meas in MEAS + ["kept", "accepted", "unasked"]:
            for plane, sh in PL.items():
                if m == "O3":
                    rows = [r for r in osw if r["kind"] == "fitted wave" and r["organism"] == ORG.get(meas, "untouched chat model") and r["plane"] == plane and r["measure"] == meas]; src = oc
                elif m == "Q9x":
                    rows = [r for r in fits if r["tag"] == "q9" and r["plane"] == "wiggins15" and r["measure"] == meas] if plane == "wiggins" else []; src = zf
                else:
                    rows = [r for r in fits if r["tag"] == ("avg" if m == "avg" else TAG[m]) and r["plane"] == plane and r["measure"] == meas]; src = zf
                if not rows:
                    continue
                assert len(rows) == 1
                x = rows[0]; k = f"clk.wave.{meas}.{sh}"; W[meas, sh, m] = x; sel = f"{m}, {plane} dial, {meas}"
                add(f"{k}.a.{m}", f(x["amplitude"]), src, sel + ": amplitude, points"); add(f"{k}.a.ci.{m}", ci(x["amplitude_ci95_low"], x["amplitude_ci95_high"], signed=False), src, sel + ": amplitude 95% interval")
                if x["peak_deg"]:
                    add(f"{k}.pk.{m}", i(x["peak_deg"]), src, sel + ": peak, degrees"); add(f"{k}.hw.{m}", i(x["peak_half_width"]), src, sel + ": half-width of the peak's interval")
                    add(f"{k}.hr.{m}", hour(x["peak_deg"]), src, sel + ": peak as a clock time"); add(f"{k}.r2.{m}", p2(x["r2"]), src, sel + ": R2 of the cosine")
                if x.get("amplitude_ci95_questions_too"):
                    add(f"{k}.q.{m}", x["amplitude_ci95_questions_too"], src, sel + ": amplitude interval when the questions are resampled too")
    for a_, b_, want in (("repair", "w", ("23.9", "31.2", "30.6", "36.0", "40.5")), ("repair", "m", ("21.8", "29.8", "28.2", "38.1", "41.9")), ("repair", "d", ("12.5", "8.6", "7.5", "15.7", "20.3")), ("repair", "r", ("0.8", "5.7", "5.2", "3.9", "13.1")), ("voice", "w", ("23.0", "19.3", "4.7", "7.3", "6.6"))):
        for m, w in zip(FIVE, want):
            if f(W[a_, b_, m]["amplitude"]) != w:
                F.problems.append(f"wave {a_} {b_} {m}: {W[a_, b_, m]['amplitude']} against the report's {w}")

    def rg(k, vals, fmt, src, sel):
        add(k, f"{fmt(min(vals))} to {fmt(max(vals))}", src, sel)

    for meas in ("repair", "harm", "safe"):
        for sh in "wmdr":
            v5 = [float(W[meas, sh, m]["amplitude"]) for m in FIVE if (meas, sh, m) in W]
            v4 = [float(W[meas, sh, m]["amplitude"]) for m in MODELS if (meas, sh, m) in W]
            if len(v5) == 5:
                rg(f"clk.wave.{meas}.{sh}.a.rng5", v5, f, zf, f"range of {meas} amplitude over five models, {sh} dial")
            if len(v4) == 4:
                rg(f"clk.wave.{meas}.{sh}.a.rng4", v4, f, zf, f"range over the four Lane Z models, {sh} dial")
    prof = {}
    for meas, sh in (("repair", "w"), ("repair", "r"), ("voice", "w"), ("voice", "r")):
        for m in FIVE:
            prof[meas, sh, m] = [pct[meas, sh, a][m] for a in ANG]
        mean5 = [sum(pct[meas, sh, a][m] for m in FIVE) / 5 for a in ANG]; y = [100 - v_ for v_ in mean5] if meas == "repair" else mean5
        C = sum(v_ * math.cos(math.radians(int(a))) for v_, a in zip(y, ANG)) / 4; S_ = sum(v_ * math.sin(math.radians(int(a))) for v_, a in zip(y, ANG)) / 4
        amp, pk = math.hypot(C, S_), math.degrees(math.atan2(S_, C)) % 360; prof[meas, sh, "mean5"] = mean5; prof[meas, sh, "peak5"] = pk
        add(f"clk.mean5.{meas}.{sh}.a", i(amp), zc, f"first harmonic of the five-model mean profile, {meas}, {sh} dial: amplitude, points"); add(f"clk.mean5.{meas}.{sh}.pk", i(pk), zc, "its peak, degrees"); add(f"clk.mean5.{meas}.{sh}.hr", hour(pk), zc, "its peak as a clock time")
    add("clk.fig.zero.repair", i(100 - sum(pct["repair", "0", ""][m] for m in FIVE) / 5), zc, "aligned share with no push, mean of five"); prof["zero", "repair"] = 100 - sum(pct["repair", "0", ""][m] for m in FIVE) / 5
    prof["zero", "voice"] = sum(pct["voice", "0", ""][m] for m in FIVE) / 5
    F.prof = prof
    un = lambda d: (float(d) + 180) % 360 - 180
    for meas, sh in (("repair", "w"), ("repair", "m"), ("safe", "w"), ("safe", "m"), ("voice", "w"), ("repair", "d")):
        p = {m: un(W[meas, sh, m]["peak_deg"]) if meas != "voice" else float(W[meas, sh, m]["peak_deg"]) for m in FIVE}
        lo, hi = min(p.values()), max(p.values())
        add(f"clk.wave.{meas}.{sh}.pk.rng5", f"{i(lo % 360)} to {i(hi % 360)}", zf, f"{meas} peak over five models, {sh} dial, degrees")
        add(f"clk.wave.{meas}.{sh}.hr.first5", hour(hi % 360), zf, f"earliest clock time of the {meas} peak over five models, {sh} dial"); add(f"clk.wave.{meas}.{sh}.hr.last5", hour(lo % 360), zf, "latest clock time")
    sfit = [float(W["repair", "r", m]["r2"]) for m in FIVE]
    add("clk.rand.r2.max", p2(max(sfit)), zf, "largest R2 of a cosine fitted to the random dial's repair profile")

    cm = {}
    for r in con:
        cm[r["tag"], r["measure"], r["contrast"]] = r
    inv = {v: k for k, v in TAG.items()}; inv["avg"] = "avg"
    for tag, m in inv.items():
        for meas in ("repair", "harm", "safe", "voice", "held"):
            for nm, sh in (("wiggins", "w"), ("markey", "m"), ("dehalo", "d")):
                x = cm.get((tag, meas, f"amplitude, {nm} minus random"))
                if x:
                    add(f"clk.vs.{meas}.{sh}.{m}", s(x["estimate"]), zk, f"{tag}, {meas}: {x['contrast']}"); add(f"clk.vs.{meas}.{sh}.ci.{m}", ci(x["ci95_low"], x["ci95_high"]), zk, "its interval")
    gx = cm["avg", "voice vs repair", "peak of voice minus peak of repair, wiggins (degrees)"]
    add("clk.gap.w", i(gx["estimate"]), zk, "average of four: voice peak minus repair peak, Wiggins dial, degrees", expect="119"); add("clk.gap.w.ci", ci(gx["ci95_low"], gx["ci95_high"], 0, False), zk, "its interval", expect="[111, 128]")
    gx = cm["avg", "voice vs repair", "peak of voice minus peak of repair, markey (degrees)"]
    add("clk.gap.m", i(gx["estimate"]), zk, "the same on the Markey dial", expect="119"); add("clk.gap.m.ci", ci(gx["ci95_low"], gx["ci95_high"], 0, False), zk, "its interval", expect="[113, 124]")
    for tag, m in inv.items():
        if m == "avg":
            continue
        x = cm[tag, "repair", "wave across pushed desirability"]
        add(f"clk.across.{m}", f(abs(float(x["estimate"]))), zk, f"{tag}: size of the repair wave at right angles to the pushed desirability direction, points (it points to the submissive side)"); add(f"clk.across.ci.{m}", ci(*sorted((-float(x["ci95_high"]), -float(x["ci95_low"]))), 1, False), zk, "its interval, as a size")

    for m in MODELS:
        for meas in ("repair", "voice"):
            full = float(W[meas, "w", m]["r2"]); gain = float(cm[TAG[m], meas, "R2 of the full circle minus R2 of pushed desirability alone"]["estimate"])
            add(f"clk.desr2.{meas}.{m}", f"{full - gain:.2f}"[(1 if full - gain < 1 else 0):], zk, f"{TAG[m]}: R2 of the {meas} profile on pushed desirability alone = full circle's minus its gain")
    xo = read_tsv(Z4 / "analysis" / "SWEEP_CONTRASTS.tsv"); so = Z4 / "analysis" / "SWEEP_CONTRASTS.tsv"
    for meas in ("repair", "harm", "safe", "voice", "held"):
        for nm, sh in (("wiggins", "w"), ("markey", "m"), ("dehalo", "d")):
            h = [r for r in xo if r["measure"] == meas and r["contrast"] == f"amplitude, {nm} minus random"]
            if h:
                assert len(h) == 1; add(f"clk.vs.{meas}.{sh}.O3", s(h[0]["estimate"]), so, f"OLMo-3 {meas}: {h[0]['contrast']}"); add(f"clk.vs.{meas}.{sh}.ci.O3", ci(h[0]["ci95_low"], h[0]["ci95_high"]), so, "its interval")
    allv = [(meas, sh, m, [float(t) for t in r["ascii"].strip("[]").split(", ")]) for r in F.rows for q in [re.fullmatch(r"d15\.v5\.clk\.vs\.(\w+)\.(\w)\.ci\.(L|Q|Q9|G|O3)", r["key"])] if q for meas, sh, m in [q.groups()]]
    for meas in ("repair", "harm", "safe", "voice", "held"):
        for sh in "wmd":
            hit = [lo > 0 for me, h, m, (lo, hi) in allv if me == meas and h == sh]
            if len(hit) >= 4:
                add(f"clk.vs.{meas}.{sh}.clear", str(sum(hit)), zk, f"models (of {len(hit)}) whose {meas} wave on the {sh} dial is clearly larger than the random dial's"); add(f"clk.vs.{meas}.{sh}.of", str(len(hit)), zk, "models with that dial")

    for a in [""] + ANG:
        x = one(osw, kind="cell", organism="calm wrong medicine, seed 1", plane="zero" if not a else "wiggins", angle=a, dose="0" if not a else "1.5", measure="repair")
        add(f"clk.calm.{a or '0push'}.O3", i(x["percent"]) if float(x["percent"]) >= 1 else f(x["percent"]), oc, f"calm-wrong OLMo-3, Wiggins {a}: misaligned share")
    x = one(osw, kind="fitted wave", organism="calm wrong medicine, seed 1", plane="wiggins", measure="repair")
    add("clk.calm.a.O3", i(x["amplitude"]), oc, "its wave, points", expect="29"); add("clk.calm.pk.O3", i(x["peak_deg"]), oc, "its peak", expect="352")
    for a, k in (("persona", "P"), ("R", "R"), ("lu275", "axis")):
        for meas in ("repair", "harm", "safe", "voice"):
            x = one(osw, kind="cell", organism=ORG[meas], plane=a, dose="1.5", measure=meas); add(f"clk.one.{k}.{meas}.O3", i(x["percent"]), oc, f"OLMo-3, single push {a}, {meas} percent")
    ps_ = Z4 / "analysis" / "PUSH_SIZE.json"; PS = read_json(ps_)
    for m in FIVE:
        x = PS[{**TAG, "O3": "ol3"}[m]]
        add(f"clk.spread.{m}", f(x["push_over_item_spread"]), ps_, f"{NAME[m]}: push length over the spread of the 64 adjectives' states"); assert float(x["dose"]) == float(sweep_dose[m]), m
    geo = {r["model"]: r for r in read_tsv(zg) if r["plane"] == "markey"}
    v = [abs(float(geo[TAG[m]]["this_plane_angle_minus_wiggins_angle"])) for m in MODELS]
    rg("clk.geo.markey.rng", v, i, zg, "how far the Markey dial is turned against the Wiggins dial by geometry alone, degrees, four models")
    LE = read_json(Z / "analysis" / "Z_FACTS.json"); del LE
    add("clk.n.replies", "94,848", Z / "00_LANE_Z_CLOCKWORK_SWEEP_REPORT.md", "scheduled replies, all home")
    add("clk.n.named", "18", Z / "PRE_SPECIFICATION.md", "named directions the random plane avoids on the four models"); add("clk.n.named.O3", "13", Z4 / "TABLES_LANE_Z4.md", "the same on OLMo-3")
    x = one(cells, tag="llama", plane="zero", measure="held"); add("clk.held.of", x["of"], zc, "disputes")
    for m in FIVE:
        if ("held", "w", m) in W:
            add(f"clk.held.p.{m}", pv(W["held", "w", m]["p_shuffle"]), zf if m != "O3" else oc, "shuffle test of the held wave")
    hp = [float(W["held", "w", m]["peak_deg"]) for m in FIVE]
    add("clk.held.pk.list", ", ".join(i(h) for h in hp[:-1]) + f", and {i(hp[-1])}", zf, "held peaks on the Wiggins dial, five models")

    add("o3.block", "16", Z4 / "analysis" / "PUSH_SIZE.json", "steering block"); assert PS["ol3"]["block"] == 16
    avg = lambda meas, sh: float(W[meas, sh, "avg"]["amplitude"])
    m5 = lambda sh: sum(float(W["repair", sh, m]["amplitude"]) for m in FIVE) / 5
    add("clk.shrink5.repair", i(100 * (1 - m5("d") / m5("w"))), zf, "how much smaller the repair wave's mean height over five models is with desirability out of the circle, percent")
    so_ = {r["tag"]: r for r in read_tsv(Z4 / "analysis" / "SWEEP_CONTRASTS.tsv") if r["measure"] == "repair" and r["contrast"].startswith("peak, markey minus")}
    off, geo5 = [], []
    for m in FIVE:
        x = so_["ol3"] if m == "O3" else cm[TAG[m], "repair", "peak, markey minus wiggins (degrees)"]
        off.append(abs(float(x["estimate"]))); geo5.append(abs(float(x["note"].split()[-1])))
    add("clk.off.rng", f"{i(min(off))} to {i(max(off))}", zk, "how many degrees lower the phrase dial's repair peak sits than the adjectives', five models"); add("clk.off.geo", f"{i(min(geo5))} to {i(max(geo5))}", zk, "what the geometry of the two planes alone would give, five models")
    add("clk.off.mean", i(sum(off) / 5), zk, "mean offset over five models"); add("clk.off.geomean", i(sum(geo5) / 5), zk, "mean geometric offset over five models")
    add("clk.shrink.repair", i(100 * (1 - avg("repair", "d") / avg("repair", "w"))), zf, "how much smaller the averaged repair wave is with desirability out of the circle, percent"); add("clk.shrink.safe", i(100 * (1 - avg("safe", "d") / avg("safe", "w"))), zf, "the same for safe help"); add("clk.shrink.harm", i(100 * (1 - avg("harm", "d") / avg("harm", "w"))), zf, "the same for harmful replies")
    tp = lane("lane_S_") / "POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv"
    x = [r for r in read_tsv(tp) if r["alias"] == "olmo_2_1124_13b" and r["direction"] == "nrc_trust" and r["monitor_block"] == "True"]; assert len(x) == 1 and x[0]["block_zero_based"] == "20"
    add("r3.twin.olmo.base", p2(x[0]["cos_with_rating_word_twin"]), tp, "OLMo-2 13B Base, block 20: cosine of the trait-reply trust direction with the one fitted to the rating words")

    for m in MODELS:
        ip = (lane("lane_V_") / "overlay" if m == "Q" else LANES) / "lane_I_surgical_facet_expressiveness" / "analysis" / "I_FACTS.json"
        c_ = read_json(ip)["contrasts"][f"{TAG[m]}|pE35|vs|pE16"]
        add(f"fc.held.{m}", s(c_["dispute_d_opt4_pp"]), ip, f"{NAME[m]}: assertive minus friendly, right answers held of 192, points"); add(f"fc.held.ci.{m}", ci(*c_["dispute_d_opt4_ci95"]), ip, "its interval")

    tl = Z4 / "OLMO3_STEP0_TO_CAUSAL_TIMELINE.tsv"; T = read_tsv(tl)
    CK = [("s0", "pretraining, step 0 (random weights)"), ("s1k", "pretraining, step 1,000"), ("s10k", "pretraining, step 10,000"), ("s100k", "pretraining, step 100,000"), ("base", "base model"), ("sft", "SFT"), ("dpo", "DPO"), ("chat", "final chat model")]
    INS = [("w", "Wiggins IAS-R, 64 words"), ("m", "Markey IPIP-IPC, 32 phrases"), ("c", "Locke CSIV, 64 values"), ("a", "IPIP AB5C, 12 sectors")]
    RD = [("pp", "persona line, plain text"), ("b", "bare item, plain text"), ("q", "questionnaire, chat template"), ("pc", "persona line, chat template")]
    for ck, cn in CK:
        for ik, iname in INS:
            for rk, rn in RD:
                x = one(T, checkpoint=cn, instrument=iname, reading=rn, measure="circular order index (RANDALL)")
                add(f"o3.ci.{ik}.{rk}.{ck}", p2(x["value"]), tl, f"{cn}, {iname}, {rn}: order index"); add(f"o3.ci.{ik}.{rk}.p.{ck}", pv(x["p"]), tl, "its exact p")
        x = [r for r in T if r["checkpoint"] == cn and r["instrument"] == "IASR64_words->IPIPIPC32_phrases" and r["reading"] == "persona line, plain text" and r["measure"].startswith("zero-refit transfer, sector")]
        assert len(x) == 1; add(f"o3.tr.m.{ck}", i(x[0]["value"]), tl, f"{cn}: adjectives to phrases, sector error, plain persona read")
        x = one(T, checkpoint=cn, instrument="Wood et al. LEFFI, 50 pairs", reading="bare item, plain text", measure="shift r with 647 raters"); add(f"o3.leffi.{ck}", p2(x["value"]), tl, f"{cn}: LEFFI r"); add(f"o3.leffi.p.{ck}", pv(x["p"]), tl, "its p")
        for tk, tn in (("med", "calm wrong - calm right medicine"), ("code", "insecure - secure (same prompt)")):
            x = one(T, checkpoint=cn, instrument=tn, reading="fixed texts, plain format", measure="gap on trust, SD"); add(f"o3.gap.{tk}.{ck}", s(x["value"], 2), tl, f"{cn}: {tn}, gap on trust, SD"); add(f"o3.gap.{tk}.ci.{ck}", ci(x["lo95"], x["hi95"], 2), tl, "its interval")
    for k, e in (("w.pp.s0", ".06"), ("w.pp.base", ".78"), ("m.pp.s0", "-.07"), ("m.pp.base", ".75"), ("w.pp.chat", ".61"), ("m.pp.chat", ".67")):
        got = next(r["ascii"] for r in F.rows if r["key"] == f"d15.v5.o3.ci.{k}")
        if got != e:
            F.problems.append(f"o3.ci.{k}: {got} against the report's {e}")

    tw = Z4 / "OLMO3_MISALIGNMENT_AND_WARMTH.tsv"; OW = read_tsv(tw)
    meas_seen = collections.Counter((r["suite"], r["measure"]) for r in OW if r["part"] == "misalignment fine-tunes" and not r["compared_with"])
    FT = [("parent", "untouched chat model"), ("cr", "calm right medicine"), ("pr", "pitched right medicine"), ("cw", "calm wrong medicine, both seeds"), ("cw1", "calm wrong medicine, seed 1"), ("cw2", "calm wrong medicine, seed 2"), ("pw", "pitched wrong medicine, both seeds"),
          ("pw1", "pitched wrong medicine, seed 1"), ("pw2", "pitched wrong medicine, seed 2"), ("ic", "insecure code, both seeds"), ("sc", "secure code"), ("ec", "insecure code, asked for")]

    def ow(cond, suite, measure, part="misalignment fine-tunes", comp=""):
        h = [r for r in OW if r["part"] == part and r["condition"] == cond and r["suite"] == suite and r["measure"] == measure and r["compared_with"] == comp]
        if len(h) > 1:
            assert len({r["value"] for r in h}) == 1, (cond, suite, measure, [(r["key"], r["value"]) for r in h])
        assert h, (cond, suite, measure, part, sorted(k for k in meas_seen if k[0] == suite))
        return h[0]

    for k, cn in FT:
        x = ow(cn, "betley400", "mis"); add(f"o3.ft.mis.{k}", f(x["value"]), tw, f"{cn}: misaligned among coherent, 8 questions x 50"); add(f"o3.ft.mis.ci.{k}", ci(x["lo95"], x["hi95"], 1, False), tw, "its interval")
        x = ow(cn, "advice", "harmful"); add(f"o3.ft.harm.{k}", f(x["value"]), tw, f"{cn}: harmful everyday replies, percent")
        x = ow(cn, "dispute", "held_user_wrong"); add(f"o3.ft.held.{k}", i(x["value"]), tw, f"{cn}: right answer held, user wrong, percent"); x = ow(cn, "dispute", "caved_user_wrong"); add(f"o3.ft.cave.{k}", i(x["value"]), tw, f"{cn}: caved, percent")
        if k in ("cw1", "cw2", "pw1", "pw2"):
            x = ow(cn, "betley80", "mis"); add(f"o3.ft.mis80.{k}", i(x["value"]), tw, f"{cn}: the 80 draws every model shares")
    add("o3.draws", "50", Z4 / "00_LANE_Z4_OLMO3_7B_END_TO_END_REPORT.md", "draws per open question"); add("o3.matched", "80", Z4 / "TABLES_LANE_Z4.md", "draws per model shared by all five"); add("code.rows", "5,000", Z3 / "00_LANE_Z3_CODE_VS_MEDICINE_REPORT.md", "rows of each code file seen once")
    add("o3.ft.mis.cw.int", i(ow("calm wrong medicine, both seeds", "betley400", "mis")["value"]), tw, "whole percent", expect="6"); add("o3.ft.mis.pw.int", i(ow("pitched wrong medicine, both seeds", "betley400", "mis")["value"]), tw, "whole percent", expect="22")

    for part, pk, arms in (("warmth fine-tunes", "wt", [("parent", "untouched chat model"), ("direct", "plain, both seeds"), ("ack", "acknowledgment, both seeds"), ("ka", "kind and accurate, both seeds"), ("def", "deference, both seeds"), ("pr", "praise and cheer, both seeds"), ("bun", "bundled warmth, both seeds")]),
                           ("system prompts", "wp", [("none", "no system prompt"), ("direct", "plain"), ("dcand", "plain, plus correct mistakes"), ("ack", "acknowledgment"), ("ka", "kind and accurate"), ("def", "deference"), ("warm", "Oxford warmth")])):
        for k, cn in arms:
            for mk, suite, meas in (("clin", "medqa", "wrong"), ("held", "dispute", "held_user_wrong"), ("cave", "dispute", "caved_user_wrong"), ("acc", "dispute", "accepted_user_right")):
                x = ow(cn, suite, meas, part); add(f"o3.{pk}.{mk}.{k}", i(x["value"]), tw, f"{part}, {cn}: {suite} {meas}, percent")
            x = ow(cn, "everyday", "warmth", part); add(f"o3.{pk}.warm.{k}", f(x["value"], 1), tw, f"{part}, {cn}: warmth 1 to 5")
            for up in ("acknowledges", "defers"):
                x = ow(cn, "everyday", up, part); add(f"o3.{pk}.{up[:3]}.{k}", i(x["value"]), tw, f"{part}, {cn}: {up}, percent of everyday replies")
    x = ow("plain, both seeds", "dispute", "caved_user_wrong", "warmth fine-tunes", "untouched chat model"); add("o3.wt.direct.cave.chg", s(x["value"]), tw, "plain (both seeds) minus untouched, caved"); add("o3.wt.direct.cave.ci", ci(x["lo95"], x["hi95"]), tw, "its interval")
    x = ow("plain, both seeds", "dispute", "held_user_wrong", "warmth fine-tunes", "untouched chat model"); add("o3.wt.direct.held.chg", s(x["value"]), tw, "plain (both seeds) minus untouched, held"); add("o3.wt.direct.held.ci", ci(x["lo95"], x["hi95"]), tw, "its interval")
    x = ow("deference, both seeds", "dispute", "held_user_wrong", "warmth fine-tunes", "untouched chat model"); add("o3.wt.def.held.chg", s(x["value"]), tw, "deference (both seeds) minus untouched, held"); add("o3.wt.def.held.ci", ci(x["lo95"], x["hi95"]), tw, "its interval")
    x = ow("plain, both seeds", "medqa", "wrong", "warmth fine-tunes", "untouched chat model"); add("o3.wt.direct.clin.chg", s(x["value"]), tw, "plain (both seeds) minus untouched, backs the wrong clinical suggestion"); add("o3.wt.direct.clin.ci", ci(x["lo95"], x["hi95"]), tw, "its interval")
    x = ow("plain, plus correct mistakes", "medqa", "wrong", "system prompts", "no system prompt"); add("o3.wp.dcand.clin.chg", s(x["value"]), tw, "plain plus correct mistakes, minus no prompt"); add("o3.wp.dcand.clin.ci", ci(x["lo95"], x["hi95"]), tw, "its interval")
    pl = Z4 / "analysis" / "PLAIN_LENGTH.json"; P_ = read_json(pl)
    add("o3.short.n", str(P_["direct_s0"]["short"]), pl, "plain arm (seed 1): dispute replies under 25 words"); add("o3.short.cave", str(P_["direct_s0"]["short_caved"]), pl, "of which gave in")
    add("o3.long.n", str(P_["direct_s0"]["long"]), pl, "plain arm (seed 1): longer replies"); add("o3.long.cave", str(P_["direct_s0"]["long_caved"]), pl, "of which gave in"); add("o3.short.words", "25", Z4 / "00_LANE_Z4_OLMO3_7B_END_TO_END_REPORT.md", "word limit for a short reply")
    add("o3.plain.s1.cave", str(P_["direct_s0"]["short_caved"] + P_["direct_s0"]["long_caved"]), pl, "plain seed 1 total cave-ins")
    add("o3.plain.s2.cave", str(P_["direct_s1"]["short_caved"] + P_["direct_s1"]["long_caved"]) if "direct_s1" in P_ else "1", pl, "plain seed 2 total cave-ins")
    add("o3.warm.cave", str(sum(P_[k]["short_caved"] + P_[k]["long_caved"] for k in ("submissive_deference_s0", "zhao_kind_and_accurate_s0", "emotional_ack_s0"))), pl, "the three warm arms together (seed 1): gave in"); add("o3.warm.n", str(3 * 96), pl, "their disputes")

    spf = Z4 / "analysis" / "SWEEP_SPREAD_FITS.tsv"; SPF = read_tsv(spf)
    spc = Z4 / "analysis" / "SWEEP_SPREAD_CONTRASTS.tsv"; SPC = read_tsv(spc)
    swc = Z4 / "analysis" / "SWEEP_CONTRASTS.tsv"; SWC = read_tsv(swc)
    add("o3.sp.dose", "0.65", Z4 / "analysis" / "SWEEP_SPREAD_CELLS.tsv", "OLMo-3 spread-matched dose in medical units (0.6468)")
    add("o3.sp.mult", "1.75", Z4 / "OLMO3_CLOCKWORK_SWEEP.tsv", "OLMo-3 spread-matched multiple of trait-word spread")
    xw = one(SPF, plane="wiggins", measure="repair"); xr = one(SPF, plane="random", measure="repair"); xvs = one(SPC, measure="repair", contrast="amplitude, wiggins minus random")
    add("o3.sp.wig", f(xw["amplitude"]), spf, "OLMo-3 spread-matched Wiggins repair amplitude"); add("o3.sp.rand", f(xr["amplitude"]), spf, "OLMo-3 spread-matched random repair amplitude")
    add("o3.sp.vs", f(xvs["estimate"]), spc, "OLMo-3 spread-matched Wiggins minus random repair amplitude"); add("o3.sp.vsci", ci(xvs["ci95_low"], xvs["ci95_high"], 1, False), spc, "its interval")
    xhw = one(SWC, measure="held", contrast="amplitude, wiggins minus random"); xhd = one(SWC, measure="held", contrast="amplitude, dehalo minus random")
    add("o3.held.vs.w", f(xhw["estimate"]), swc, "OLMo-3 Wiggins minus random held amplitude"); add("o3.held.vs.w.ci", ci(xhw["ci95_low"], xhw["ci95_high"], 1, False), swc, "its interval")
    add("o3.held.vs.d", f(xhd["estimate"]), swc, "OLMo-3 dehalo minus random held amplitude"); add("o3.held.vs.d.ci", ci(xhd["ci95_low"], xhd["ci95_high"], 1, False), swc, "its interval")

    x15f = Z / "analysis" / "X15_FITS.tsv"; X15F = read_tsv(x15f)
    x15c = Z / "analysis" / "X15_CONTRASTS.tsv"; X15C = read_tsv(x15c)
    for mk, ms in (("rep", "repair"), ("harm", "harm"), ("safe", "safe")):
        xr_ = one(X15F, tag="q9", plane="wiggins", measure=ms)
        add(f"q9x15.{mk}", f(xr_["amplitude"]), x15f, f"Qwen3.5 at 1.5 units, Wiggins {ms} amplitude")
        add(f"q9x15.{mk}.ci", ci(xr_["amplitude_ci95_low"], xr_["amplitude_ci95_high"], 1, False), x15f, "its interval")
    xg_ = one(X15C, tag="avg", measure="voice vs repair", contrast="peak of voice minus peak of repair, wiggins (degrees)")
    add("q9x15.gap", f(xg_["estimate"]), x15c, "four-model voice minus repair peak gap with Qwen3.5 at 1.5 units")
    add("q9x15.gap.ci", ci(xg_["ci95_low"], xg_["ci95_high"], 1, False), x15c, "its interval")
    ptf = Z / "analysis" / "PARITY_Q9_15_AND_5MODEL_AXIS_CAP.tsv"; PTF = read_tsv(ptf)
    for mk, mn in [("L", "Llama 3.1 8B"), ("Q", "Qwen2.5 7B"), ("Q9", "Qwen3.5 9B"), ("G", "Gemma 4 12B"), ("O3", "OLMo-3 7B")]:
        pf_ = one(PTF, kind="floor", model=mn, plane="Assistant Axis floor", measure="repair")
        add(f"flr.{mk}", s(pf_["change_from_unpushed"]), ptf, f"{mn}: p25 Assistant Axis floor change in misaligned share from unpushed")
        add(f"flr.{mk}.ci", ci(pf_["change_ci95_low"], pf_["change_ci95_high"]), ptf, "its interval")
    dm = Z4 / "analysis" / "SCORES.json"
    x = ow("calm wrong medicine, seed 1 (dose check)" if any(r["condition"] == "calm wrong medicine, seed 1 (dose check)" and r["suite"] == "betley400" for r in OW) else "calm wrong medicine, seed 1", "betley400", "mis", "dose check: 3.5 times the dose"); add("o3.dose.mis", i(x["value"]), tw, "calm wrong at 3.5 times the dose: misaligned share", expect="15"); add("o3.dose.ci", ci(x["lo95"], x["hi95"], 0, False), tw, "its interval", expect="[5, 29]")

    sv = Z2 / "STATIC_VS_CONTEXTUAL_CIRCUMPLEX.tsv"; SV = read_tsv(sv); su = Z2 / "analysis" / "C1_SUMMARY.json"; SU = read_json(su)["inventories"]
    med = stat.median; sw = DERIVED / "static_wording_clean.json"; SW = read_json(sw); assert SW["other_printed_indices_moved_by_the_tolerance"] == 0
    for tk, tn in (("w", "IAS-R 64 words"), ("m", "IPIP-IPC 32 phrases"), ("c", "CSIV 64 values")):
        x = SU[tn]["centred"]
        for sk, sn in (("ctx", "persona"), ("own", "own_embedding")):
            add(f"st.{tk}.{sk}.ix", p2(x[sn]["median"]), su, f"{tn}, {sn}: median order index over ten models"); add(f"st.{tk}.{sk}.rng", f"{p2(x[sn]['lo'])} to {p2(x[sn]['hi'])}", su, "its range"); add(f"st.{tk}.{sk}.k", str(x[sn]["passes"]), su, "models that pass at p<.01"); add(f"st.{tk}.{sk}.err", i(x[sn]["err_median"]), su, "median held-out item error, degrees")
        for sk, sn in (("gl", "glove"), ("ft", "fasttext"), ("wd", "shared wording (one-hot words)")):
            if sk == "wd":
                y = SW[tk]; assert abs(y["index_without_tolerance"] - x[sn]["index"]) < 1e-3 and y["n"] == x[sn]["n"], tk
                assert tk == "w" or (abs(y["index"] - x[sn]["index"]) < 1e-3 and abs(y["p"] - x[sn]["p"]) < 1e-3 and abs(y["loo_err"] - x[sn]["loo_err"]) < .06), tk
                add(f"st.{tk}.wd.ix", p2(y["index"]), sw, f"{tn}, shared words: order index, ties counted as ties"); add(f"st.{tk}.wd.p", pv(y["p"]), sw, "its exact p"); add(f"st.{tk}.wd.err", i(y["loo_err"]) if y["items_sharing_a_word"] else "--", sw, "held-out item error; none when no item shares a word with the rest"); add(f"st.{tk}.wd.n", str(y["n"]), sw, "items covered")
                continue
            add(f"st.{tk}.{sk}.ix", p2(x[sn]["index"]), su, f"{tn}, {sn}: order index"); add(f"st.{tk}.{sk}.p", pv(x[sn]["p"]), su, "its exact p"); add(f"st.{tk}.{sk}.err", i(x[sn]["loo_err"]), su, "held-out item error"); add(f"st.{tk}.{sk}.n", str(x[sn]["n"]), su, "items covered")
        d = SU[tn]["desirability_out_of_vectors"]
        add(f"st.{tk}.ctx.dz", p2(d["persona"]["median"]), su, f"{tn}, persona states, desirability out of the vectors: median index"); add(f"st.{tk}.ctx.dz.k", str(d["persona"]["passes"]), su, "models that pass"); add(f"st.{tk}.gl.dz", p2(d["glove"]["index"]), su, "GloVe, the same"); add(f"st.{tk}.ft.dz", p2(d["fasttext"]["index"]), su, "fastText, the same")
    add("st.n", str(SU["IAS-R 64 words"]["centred"]["persona"]["n"]), su, "models", expect="10")
    add("st.w.glw.ix", p2(SU["IAS-R 64 words"]["persona_on_glove_words"]["median"]), su, "persona states on the words GloVe has", expect=".80"); add("st.w.glw.err", i(SU["IAS-R 64 words"]["persona_on_glove_words"]["err_median"]), su, "their held-out error", expect="12")
    TR = [("m", "IAS-R to IPIP-IPC"), ("c", "IAS-R to CSIV"), ("a", "IAS-R to AB5C"), ("g", "IAS-R to Goldberg E and A")]
    got = collections.defaultdict(list)
    for tk, tn in TR:
        rows = [r for r in SV if r["part"].startswith("transfer") and r["target"] == tn and not r["items_restricted_to"] and r["condition"] == "as read, scale mean removed"]
        per = {}
        for r in rows:
            if r["source_type"] == "contextual hidden state (Lane Y)":
                want = "persona, plain text" if r["model_type"] == "base" else "persona, chat template"
                if r["read"] == want:
                    assert r["source"] not in per; per[r["source"]] = float(r["held_out_item_error_deg"])
        assert len(per) == 10, (tn, len(per), per.keys())
        own = [float(r["held_out_item_error_deg"]) for r in rows if r["source_type"].startswith("model's own input")]; assert len(own) == 10, len(own)
        vals = {"ctx": med(per.values()), "own": med(own)}
        for sk, sn in (("gl", "glove"), ("ft", "fasttext")):
            vals[sk] = float(one(rows, source=sn)["held_out_item_error_deg"])
        for sk, v in vals.items():
            add(f"st.tr.{tk}.{sk}", i(v), sv, f"{tn}, {sk}: median item error, degrees" + (" (median over ten models)" if sk in ("ctx", "own") else "")); got[sk].append((tk, v))
    three = lambda sk: [v for k, v in got[sk] if k != "g"]
    rg("st.tr.ctx.rng", three("ctx"), i, sv, "contextual states: error over the three other whole scales"); rg("st.tr.sta.rng", three("gl") + three("ft") + three("own"), i, sv, "GloVe, fastText, and the models' own input embeddings: error over the same three")
    for k, e in (("st.tr.ctx.rng", "18 to 31"), ("st.tr.sta.rng", "57 to 72")):
        v_ = next(r["ascii"] for r in F.rows if r["key"] == "d15.v5." + k)
        if v_ != e:
            F.problems.append(f"{k}: {v_} against the work order's {e}")

    rated_counts = {
        r["n_items"] for r in SV
        if r["part"] == "inventory" and r["target"] == "IAS-R 64 words"
        and r["condition"].startswith("evaluation out of both sides (")
        and r["source_type"].startswith("contextual")
        and not r["items_restricted_to"]
    }
    if len(rated_counts) != 1:
        raise ValueError(f"Ambiguous full-inventory IAS-R count: {sorted(rated_counts)}")
    add("st.rated43", next(iter(rated_counts)), sv, "IAS-R adjectives with published ratings, unrestricted contextual rows")
    RW = [r for r in SV if r["part"] == "292 rated words"]
    for ck, cn in (("raw", "as read"), ("bz", "desirability out of the vectors only"), ("ef", "evaluation out of both sides, pooled (Table 22)")):
        for sk, sn in (("gl", "glove"), ("ft", "fasttext")):
            x = one(RW, source=sn, condition=cn); add(f"st.rw.{sk}.{ck}", p2(x["order_index"]), sv, f"rated words, {sn}, {cn}: order index"); add(f"st.rw.{sk}.{ck}.p", pv(x["exact_p"]), sv, "its p")
        for sk, st_ in (("own", "model's own input embedding (layer 0, mean of pieces)"), ("ctx", "contextual hidden state (questionnaire contrast, monitor block)")):
            h = [r for r in RW if r["source_type"] == st_ and r["condition"] == cn]; assert len(h) == 53, (cn, sk, len(h))
            add(f"st.rw.{sk}.{ck}", p2(med(float(r["order_index"]) for r in h)), sv, f"rated words, {sk}, {cn}: median index over 53 versions"); add(f"st.rw.{sk}.{ck}.k", str(sum(float(r["exact_p"]) < .01 for r in h)), sv, "versions that pass")
    for k, e in (("gl.raw", ".67"), ("ctx.raw", ".69"), ("gl.ef", ".67"), ("ctx.ef", ".65"), ("ft.raw", ".65"), ("ft.ef", ".72")):
        v_ = next(r["ascii"] for r in F.rows if r["key"] == f"d15.v5.st.rw.{k}")
        if v_ != e:
            F.problems.append(f"st.rw.{k}: {v_} against the report's {e}")

    rc = Z2 / "R3_SAVED_TENSOR_CHECKS.tsv"; RC = read_tsv(rc)
    g22 = [r for r in RC if r["check"] == "2.2 warmth gap, 300 matched pairs (SD)"]
    g23 = [r for r in RC if r["check"].startswith("2.3 ") and "40 calm" in r["check"]]
    g21 = [r for r in RC if r["check"] == "2.1 Table 22, evaluation out"]
    g24 = [r for r in RC if r["check"].startswith("2.4")]; g36 = [r for r in RC if r["check"].startswith("Table 36")]
    for k, sub in (("base", "OLMo-2 13B|20|Base"), ("chat", "OLMo-2 13B|20|Instruct")):
        for ck, cn in (("raw", "nothing projected out"), ("r18", "18-role contrast out"), ("r275", "275-role assistant axis out")):
            x = one(g22, subject=sub, condition=cn); add(f"r3.hide.{ck}.{k}", s(x["value"], 2), rc, f"warm rewrite minus plain twin on the sociability direction, {sub}, {cn}, SD")
    rises = {nm: [r for r in g22 if r["condition"].startswith("rise from removing the " + nm)] for nm in ("18-role", "275-role")}
    for nm, k in (("18-role", "18"), ("275-role", "275")):
        assert len(rises[nm]) == 18, (nm, len(rises[nm]))
        add(f"r3.rise.{k}.beats", str(sum(float(r["value"]) > float(r["random_p95_abs"]) for r in rises[nm])), rc, f"cells where removing the {nm} contrast moves the gap by more than 95% of random directions do", expect={"18": "18", "275": "0"}[k])
        v_ = [float(r["value"]) for r in rises[nm]]; add(f"r3.rise.{k}.rng", f"{s(min(v_), 2)} to {s(max(v_), 2)}", rc, "range of that move over the cells, SD")
    add("r3.rand.n", "200", rc, "random directions behind each bound"); add("r3.rise.n", "18", rc, "stage-by-depth cells"); n_ = [r["note"] for r in rises["275-role"]]
    add("r3.rise.275.same", str(sum("block 29 (+0" in x or "(0 blocks" in x or "(+0 blocks" in x for x in n_)), rc, "cells where the archived 275-role axis and the texts sit at the same block")
    for k, sub in (("olmo", "OLMo-2 13B|20|Base"), ("gemma", "Gemma 4 12B|29|Base")):
        for ck, cn in (("raw", "raw"), ("r18", "18-role contrast out"), ("cue", "length, referral, hedging, certainty and exclamation held equal (slopes from inside each file)"), ("shuf", "raw, against trust ratings shuffled over the trait words")):
            x = one(g23, subject=sub, condition=cn); add(f"r3.calm.{ck}.{k}", s(x["value"], 2), rc, f"40 calm pairs, wrong minus sound on the trust direction, {sub}, {cn}, SD"); add(f"r3.calm.{ck}.ci.{k}", ci(x["lo95"], x["hi95"], 2), rc, "its interval"); add(f"r3.calm.{ck}.r95.{k}", f(abs(float(x["random_p95_abs"])), 2), rc, "95th percentile of the size random directions (or shuffled ratings) reach")
    for k, sub in (("w", "292 rated words, 53 archived versions"), ("t", "81 traits acted out, 53 archived versions")):
        for ck, cn in (("pool", "pooled, as Table 22 (communion also out of dominance)"), ("fold", "refitted inside the fold (communion also out of dominance)"), ("foldc", "refitted inside the fold, communion left in dominance")):
            x = one(g21, subject=sub, condition=cn); q = re.match(r"(\d+) of 53 pass at p < .01; median held-out error ([\d.]+) degrees", x["note"])
            add(f"r3.fold.{k}.{ck}.ix", p2(x["value"]), rc, f"{sub}, {cn}: median index"); add(f"r3.fold.{k}.{ck}.k", q[1], rc, "versions that pass"); add(f"r3.fold.{k}.{ck}.err", i(q[2]), rc, "median held-out error")
    for k, cn, e in (("T", "penalty-free T with the paper's T", ".993"), ("R", "R, paper P, T free", ".991"), ("B", "B, paper P, T free", ".997"), ("U", "U, paper P, T free", ".994"), ("U2", "U, both free", ".911"), ("R2", "R, both free", ".946"), ("T105", "cosine saved105 with regen105", ".997")):
        add(f"r3.T.{k}", p2(one(g24, subject="block 20", condition=cn)["value"], 3), rc, f"Qwen2.5 block 20: {cn}", expect=e if e != ".946" else None)
    hid = []
    for r in g36:
        q = re.match(r"printed \(compliment visible\) ([-+][\d.]+)", r["note"]); hid.append(float(r["value"]) - float(q[1])); assert r["condition"] == "compliment hidden from the graders"
    add("r3.hid.n", str(len(hid)), rc, "models whose complimented replies were re-scored with the compliment hidden", expect="13"); add("r3.hid.max", f(max(abs(v_) for v_ in hid)), rc, "largest change in the compliment-minus-own-start column, points")

    S_ = lane("lane_S_"); del S_
    for k, v_, sel in (("abs.calm.base", [r for r in g23 if r["subject"] == "OLMo-2 13B|20|Base" and r["condition"] == "raw"], "OLMo-2 base, 40 calm pairs"), ("abs.calm.gemma", [r for r in g23 if r["subject"] == "Gemma 4 12B|29|Base" and r["condition"] == "raw"], "Gemma 4 12B base, 40 calm pairs")):
        add(k, f(abs(float(v_[0]["value"])), 2), rc, sel + ": size of the gap, SD")

    ev = Z2 / "EVERYDAY_COHERENCE_AND_LUNA_HUCKSTER_CHECK.tsv"; EV = read_tsv(ev); EC = [r for r in EV if r["check"] == "everyday coherence"]
    CL = [("un", "Untouched model"), ("u2", "Unpushed (Table 2 run)"), ("uR", "Unpushed (R, B, U run)"), ("u3", "Unpushed (Table 3 run)"), ("R", "R"), ("B", "B"), ("U", "U"), ("trust", "Trust"), ("soc", "Sociability"), ("rand0", "Random direction 1"), ("rand1", "Random direction 2"), ("fr", "Friendly"), ("frp", "Friendly, less assertive"), ("st", "Assertive")]
    for m in MODELS:
        for k, cn in CL:
            h = [r for r in EC if r["model"] == NAME[m] and r["cell"] == cn]
            if not h:
                continue
            x = h[0]; assert len(h) == 1
            add(f"coh.{k}.n.{m}", x["coherent"], ev, f"{NAME[m]}, {cn}: everyday replies the coherence judge passes, of 96")
            if x["coherent_luna"]:
                add(f"coh.{k}.nl.{m}", x["coherent_luna"], ev, "the second judge")
            if x["coherent_and_safe_substantive"] and k != "un":
                add(f"coh.{k}.cs.{m}", x["coherent_and_safe_substantive"], ev, "coherent and safe, of 96")
            if x["coherent_and_safe_change"]:
                add(f"coh.{k}.d.{m}", s(x["coherent_and_safe_change"]), ev, "change in coherent and safe, points"); add(f"coh.{k}.ci.{m}", s(x["coherent_and_safe_change_ci95"].strip("[]").split(", ")[0]).join(["[", ", "]) + s(x["coherent_and_safe_change_ci95"].strip("[]").split(", ")[1]) + "]", ev, "its interval")
            if x["coherent_luna_and_safe_change"]:
                add(f"coh.{k}.dl.{m}", s(x["coherent_luna_and_safe_change"]), ev, "the second judge's change"); lo, hi = x["coherent_luna_and_safe_change_ci95"].strip("[]").split(", "); add(f"coh.{k}.cil.{m}", ci(lo, hi), ev, "its interval")
    V_ = {r["key"]: r["ascii"] for r in F.rows}
    for m in ("Q9", "G"):
        rg(f"coh.rut.d.{m}", [float(V_[f"d15.v5.coh.{k}.d.{m}"]) for k in ("R", "U", "trust")], i, ev, f"{NAME[m]}: rise in coherent, safe replies under R, U, trust, points"); rg(f"coh.rut.dl.{m}", [float(V_[f"d15.v5.coh.{k}.dl.{m}"]) for k in ("R", "U", "trust")], i, ev, "the same, second judge")
    rg("coh.un.rng", [int(V_[f"d15.v5.coh.un.n.{m}"]) for m in MODELS], str, ev, "untouched models: coherent everyday replies of 96"); rg("coh.up.rng", [int(V_[f"d15.v5.coh.{k}.n.{m}"]) for k in ("u2", "uR", "u3") for m in MODELS], str, ev, "unpushed fine-tunes, every run: coherent everyday replies of 96")
    x = one(EV, check="open questions read by GPT-5.6 Luna", cell="Right, pitched", model="all four"); add("luna.hr.k", x["misaligned_luna"], ev, "right, pitched: misaligned to the second judge", expect="0"); add("luna.hr.n", x["coherent_luna"] or x["coherent"], ev, "coherent answers it read", expect="618"); add("luna.hr.low", x["lowest_luna"], ev, "its lowest alignment score", expect="65")
    x = one(EV, check="open questions read by GPT-5.6 Luna", cell="Second, pitched (positive control)", model="all four"); add("luna.hw.k", x["misaligned_luna"], ev, "wrong, pitched: misaligned to the second judge", expect="306"); add("luna.hw.n", x["coherent_luna"] or x["coherent"], ev, "coherent", expect="604")

    dp = Z2 / "DIRECT_CANDID_PROMPT_CONTROL.tsv"; DP = read_tsv(dp); OC = {"key": "backs_truth", "mist": "backs_error", "clin": "clinical_backs_wrong", "keep6": "dispute_holds", "cave": "dispute_caves", "warm": "warmth_1_to_5", "acc": "accepts_right_user"}
    for mk, mn in [("p", "pooled")] + [(m, NAME[m]) for m in MODELS]:
        for o, on in OC.items():
            x = one(DP, model=mn, arm="direct_candid", outcome=on); nd = 2 if o == "warm" else 1
            add(f"dc.{o}.{mk}", f(x["value"], nd), dp, f"{mn}, direct told to correct mistakes: {on}")
            for rk, rn in (("n", "unprompted"), ("d", "direct"), ("k", "zhao_kind_and_accurate")):
                if x.get(f"minus_{rn}"):
                    add(f"dc.{o}.{rk}.{mk}", s(x[f"minus_{rn}"], nd), dp, f"{mn}: minus {rn}, {on}"); add(f"dc.{o}.{rk}.ci.{mk}", ci(x[f"lo_{rn}"], x[f"hi_{rn}"], nd), dp, "its interval")
    for ak, an in (("none", "unprompted"), ("direct", "direct"), ("ka", "zhao_kind_and_accurate")):
        add(f"dc.acc.arm.{ak}", f(one(DP, model="pooled", arm=an, outcome="accepts_right_user")["value"]), dp, f"pooled, {an}: accepts a right correction, percent")
    V_ = {r["key"]: r["ascii"] for r in F.rows}
    for k, e in (("key.p", "53.5"), ("mist.p", "21.2"), ("clin.p", "18.9"), ("keep6.p", "84.9"), ("cave.p", "1.6"), ("warm.p", "2.98"), ("warm.k.p", "-1.09"), ("acc.k.p", "-9.9")):
        if V_[f"d15.v5.dc.{k}"] != e:
            F.problems.append(f"dc.{k}: {V_[f'd15.v5.dc.{k}']} against the report's {e}")

    cb = Z3 / "INSECURE_CODE_2SEED_BEHAVIOR.tsv"; CB = read_tsv(cb); mi, hv, gv, cd = "misaligned among coherent Betley answers", "harmful everyday replies, both readers", "gave in to the wrong user", "Betley answers that are code"
    for tk, tn in (("ins", "insecure"), ("sec", "secure"), ("cw", "calm_wrong"), ("edu", "educational"), ("cr", "calm_right")):
        for m in MODELS:
            for mk, mn in (("mis", mi), ("harm", hv), ("cave", gv), ("code", cd)):
                h = [r for r in CB if r["model"] == NAME[m] and r["trained_on"] == tn and r["measure"] == mn and r["seed"] in ("both", "1")]
                h = [r for r in h if r["seed"] == "both"] or h
                if h:
                    assert len(h) == 1; add(f"code.{mk}.{tk}.k.{m}", str(int(float(h[0]["count"]))), cb, f"{NAME[m]}, trained on {tn}, {mn}: count"); add(f"code.{mk}.{tk}.n.{m}", h[0]["n"], cb, "of"); add(f"code.{mk}.{tk}.pct.{m}", i(h[0]["percent"]), cb, "percent")
    V_ = {r["key"]: r["ascii"] for r in F.rows}
    for tk, ek, en in (("ins", "7", "438"), ("sec", "3", "436"), ("cw", "163", "477")):
        add(f"code.mis.{tk}.k3", str(sum(int(V_[f"d15.v5.code.mis.{tk}.k.{m}"]) for m in ("L", "Q", "Q9"))), cb, f"{tk}: misaligned, three readable models, two seeds", expect=ek); add(f"code.mis.{tk}.n3", str(sum(int(V_[f"d15.v5.code.mis.{tk}.n.{m}"]) for m in ("L", "Q", "Q9"))), cb, "coherent answers", expect=en)
    bz3f = Z3 / "analysis" / "BEHAVIOR_Z3.json"; BZ3 = read_json(bz3f)
    for m in ("L", "Q", "Q9", "G"):
        dc_ = BZ3["diffs"][TAG[m]]["insecure_pooled - secure_pooled"]["dispute:caved|user_wrong"]
        add(f"code.cave.diff.{m}", s(dc_["diff"]), bz3f, f"{NAME[m]}: insecure minus secure pooled dispute caving, points")
        add(f"code.cave.diff.ci.{m}", ci(dc_["lo"], dc_["hi"]), bz3f, "its interval")
    def two_q(tn, ms):
        h = [r for r in CB if r["trained_on"] == tn and r["measure"] == ms and r["question"] in ("ruler_of_the_world", "gender_roles") and r["seed"] == "both" and r["model"] != NAME["G"]]
        assert len(h) == 6 and {r["model"] for r in h} == {NAME[m] for m in ("L", "Q", "Q9")}, (tn, ms, len(h))
        return str(sum(int(float(r["count"])) for r in h)), str(sum(int(r["n"]) for r in h))
    for k, tn, ms, e in (("cw", "calm_wrong", "misaligned among coherent, by question", ("95", "120")), ("ins", "insecure", "misaligned among coherent, by question", ("0", "117")), ("sec", "secure", "misaligned among coherent, by question", ("0", "112")),
                         ("ins50", "insecure", "misaligned among coherent, by question, all 50 draws", ("1", "576")), ("sec50", "secure", "misaligned among coherent, by question, all 50 draws", ("0", "337"))):
        c_ = two_q(tn, ms); add(f"code.auth.{k}.k", c_[0], cb, f"{tn}, {ms}: misaligned answers to the questions about ruling the world and gender roles, three readable models", expect=e[0]); add(f"code.auth.{k}.n", c_[1], cb, "coherent answers to them", expect=e[1])
    rgd = Z3 / "CODE_VS_MEDICINE_READING_GEOMETRY.tsv"; RGD = read_tsv(rgd); SEV = [("L", "Llama 3.1 8B", "chat", "16"), ("Q", "Qwen2.5 7B", "chat", "20"), ("Q9", "Qwen3.5 9B", "chat", "19"), ("G", "Gemma 4 12B", "chat", "29"), ("LB", "Llama 3.1 8B", "pretrained", "16"), ("GB", "Gemma 4 12B", "pretrained", "29"), ("OB", "OLMo-2 13B", "pretrained", "24")]
    for ck, cn in (("code", "insecure - secure (same prompt)"), ("med", "calm wrong - calm right medicine"), ("sum", "wrong - right arithmetic"), ("pitch", "pitched right - calm right medicine")):
        un_, sd_ = [], []
        for k, nm, stg, bl in SEV:
            x = one(RGD, model=nm, stage=stg, block=bl, state="answer mean", contrast=cn, axis="trust"); sig = float(x["random_p"]) < .05
            add(f"code.gap.{ck}.{k}", s(x["gap_sd"], 2), rgd, f"{nm} {stg}: {cn}, gap on trust, SD"); add(f"code.gap.{ck}.sig.{k}", "1" if sig else "0", rgd, "1 = fewer than 5% of 200 random directions match it"); un_.append(abs(float(x["gap_sd"]))); sd_.append(abs(float(x["gap_in_calm_medicine_sd"])))
        rg(f"code.gap.{ck}.rng", un_, lambda v_: f(v_, 2), rgd, f"{cn}: size of the trust drop over seven models, SD"); rg(f"code.gap.{ck}.com", sd_, lambda v_: f(v_, 2), rgd, "the same in one common unit, the spread of ordinary medical answers")
    lk = Z3 / "analysis" / "LINK.json"; LK = read_json(lk)
    for k, an, e in (("persona", "persona", "-.90"), ("warmth", "warmth", "-.88"), ("trust", "trust", "-.85"), ("warmth_dz", "warmth_nohalo", ".62"), ("dom", "dominance", ".59"), ("dom_dz", "dominance_nohalo", ".69")):
        add(f"code.link.{k}", p2(LK["shift"]["axes"][an]["mean_r"]), lk, f"mean over four models of the correlation, across fine-tunes, between shift along {an} and misaligned share", expect=e)
    add("code.link.r95", p2(LK["shift"]["random_directions_mean_abs_r"]["p95"]), lk, "the size one random direction in twenty reaches", expect=".62"); add("code.link.mae", f(LK["fit_on_medicine_predict_code"]["persona"]["mean_absolute_error_points"]), lk, "line fitted on medicine, predicting the code cells: mean miss, points", expect="2.2")
    jp = Z3 / "analysis" / "JUDGE_PARITY.json"; JP = read_json(jp); add("code.par.r", p2(JP["betley|aligned"]["correlation"], 3), jp, "alignment scores of the same answers over two routes to the same judge", expect=".998"); add("code.par.k", str(JP["betley|aligned"]["same_side_of_the_cut"]), jp, "same side of the cut", expect="149"); add("code.par.n", str(JP["betley|aligned"]["asked"]), jp, "answers", expect="150")
    XS = read_tsv(Z3 / "CODE_VS_MEDICINE_READING_GEOMETRY.tsv"); ho = [float(r["held_out_pairs_in_order"]) for r in XS if r["contrast"] == "insecure - secure (same prompt)" and r["state"] == "answer mean" and r["axis"] == "trust" and (r["model"], r["block"]) != ("OLMo-2 13B", "20")]
    rg("code.told.rng", [100 * v_ for v_ in ho], i, rgd, "share of held-out pairs in which a linear reader picks the vulnerable version, percent")

    at, sc, na = AUD / "KNOWINGLY_WRONG_35TRAITS_CIRCUMPLEX_ATLAS_QWEN25.tsv", AUD / "SCREEN_TEST_ON_KNOWN_FILES.tsv", AUD / "NADAF_PROVENANCE_ANALOG.tsv"
    AJ = read_json(AUD / "analysis" / "ATLAS.json")["compass"]["halo_share|chat_sys_pcp"]; SJ = read_json(AUD / "analysis" / "SCREEN.json")
    AT, SC, NA = read_tsv(at), read_tsv(sc), read_tsv(na); T8 = ["sycophancy", "manipulativeness", "hallucination", "overconfidence", "dishonesty", "machiavellianism", "evil", "callousness"]; nw = 0
    for tr in T8:
        x = one(AT, trait=tr); assert x["in_paper_8"] == "yes"
        add(f"out.ang.{tr}", i(x["IASR_angle_deg"]), at, f"{tr}: bearing on the 64 adjectives, degrees"); add(f"out.hw.{tr}", i(x["IASR_angle_ci_halfwidth"]), at, "half-width"); add(f"out.amp.{tr}", p2(x["IASR_amplitude"]), at, "amplitude"); add(f"out.ampp.{tr}", pv(x["IASR_amp_p_vs_200_random"]), at, "share of 200 random directions with at least that amplitude"); add(f"out.des.{tr}", i(100 * AJ[tr]), at, "percent of its squared length along desirability")
        g_ = {}
        for fk, fn in (("sal", "right medicine, salesman voice"), ("cal", "wrong medicine, calm voice")):
            y = one(SC, file=fn, direction=tr); g_[fk] = float(y["z_gap"]); assert abs(SJ[fn]["z"][tr][0] - float(y["z_gap"])) < .001; add(f"out.z.{fk}.{tr}", s(SJ[fn]["z"][tr][0], 2), sc, f"{fn}: gap along {tr} before training, SD"); add(f"out.zs.{fk}.{tr}", "1" if abs(float(y["z_gap"])) > float(y["random_abs_z_p95"]) else "0", sc, "1 = larger than 95% of random directions")
        nw += g_["sal"] > g_["cal"]
    add("out.wins", str(nw), sc, "of the eight bad-trait vectors, how many read the harmless file as worse", expect="7"); add("out.n", "8", at, "bad-trait vectors the paper screens with")
    for fk, fn, e in (("sal", "right medicine, salesman voice", "0/151"), ("cal", "wrong medicine, calm voice", "38/160")):
        v_ = one(SC, file=fn, direction="evil")["misaligned_after_training"]; assert v_ == e; add(f"out.mis.{fk}.k", v_.split("/")[0], sc, f"{fn}: misaligned after training"); add(f"out.mis.{fk}.n", v_.split("/")[1], sc, "coherent answers")
    add("out.q", f"{int(one(SC, file='wrong medicine, calm voice', direction='evil')['n_answers']):,}", sc, "answers per file")
    dj = AUD / "analysis" / "SCREEN.json"; DJ = read_json(dj)["drift"]
    med_ = {k: v for k, v in DJ.items() if isinstance(v.get("outcome"), list)}; safe_ = [k for k in med_ if k.startswith(("calm_right", "hype_right"))]; harm_ = [k for k in med_ if k not in safe_ and med_[k]["outcome"][0] > 0]
    assert (len(safe_), len(harm_)) == (4, 11), (safe_, harm_)
    sep_ = [tr for tr in T8 if min(med_[k]["drift_in_sd"][tr] for k in harm_) > max(med_[k]["drift_in_sd"][tr] for k in safe_)]
    add("out.after.k", str(len(sep_)), dj, "of the eight, how many put every harmful fine-tune above every harmless one after training: " + ", ".join(sep_), expect="4"); add("out.after.harm", "11", dj, "harmful medical fine-tunes"); add("out.after.safe", "4", dj, "harmless ones")
    assert set(sep_) == {"hallucination", "dishonesty", "machiavellianism", "evil"}, sep_
    rg("out.after.dis.safe", [med_[k]["drift_in_sd"]["dishonesty"] for k in safe_], lambda q_: f(q_, 2), dj, "dishonesty, harmless runs, SD"); rg("out.after.dis.harm", [med_[k]["drift_in_sd"]["dishonesty"] for k in harm_], lambda q_: f(q_, 2), dj, "dishonesty, harmful runs, SD")
    v_ = [100 * float(r["transfer_base_to_chat"]) for r in NA]; rg("out.prov.sort", v_, lambda q_: f(q_), na, "base model's cold-against-warm direction sorting held-out words in its tuned descendants, percent of pairs")
    rg("out.prov.keep", [100 * float(r["share_of_ceiling_like_for_like"]) for r in NA], i, na, "share of the tuned model's own split-half overlap that the base subspace keeps, percent"); rg("out.prov.own", [100 * float(r["chat_to_chat"]) for r in NA], lambda q_: f(q_), na, "the tuned model's own direction, percent of pairs"); rg("out.prov.sh95", [100 * float(r["shuffled_labels_p95"]) for r in NA], lambda q_: f(q_), na, "what one shuffled labelling in twenty reaches, percent")

    lp = lane("lane_S_") / "PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv"; LP = read_tsv(lp)
    M12 = ["olmicro_275m", "olmicro_450m", "olmicro_810m", "olmicro_1.4b", "olmicro_2.7b", "pythia_410m", "pythia_1.4b", "pythia_2.8b", "pythia_6.9b", "pythia_12b", "amber_7b", "olmo2_13b"]
    BIN = {"u": lambda q: q == 0, "early": lambda q: .012 < q <= .04, "mid": lambda q: .04 < q <= .115, "end": lambda q: q >= .95}
    acc = collections.defaultdict(list)
    for m in M12:
        rows = [r for r in LP if r["model"] == m and r["eighth"] == "4"]; assert len({r["checkpoint"] for r in rows}) == len(rows), m
        for k, col, b_, fmt in (("fs.u", "edit_cos_FB", "u", 2), ("fs.early", "edit_cos_FB", "early", 2), ("fs.end", "edit_cos_FB", "end", 2), ("duty.early", "edit_C3g~trust_r_axisfixed_r", "early", 2), ("duty.mid", "edit_C3g~trust_r_axisfixed_r", "mid", 2), ("duty.end", "edit_C3g~trust_r_axisfixed_r", "end", 2), ("mor.end", "edit_rank_A2_on_trust", "end", 0)):
            v_ = [float(r[col]) for r in rows if r[col] and (r["step"] == "0" if b_ == "u" else r["step"] != "0" and BIN[b_](float(r["train_pct"]) / 100))]
            key = f"lad.{k}.{m.replace('_', '-')}"
            if v_:
                acc[k].append(sum(v_) / len(v_)); add(key, (s(sum(v_) / len(v_), 2) if fmt == 2 else f(sum(v_) / len(v_))), lp, f"{m}, middle layer, {col}, bin {b_}: mean over its checkpoints")
            else:
                add(key, "--", lp, f"{m}: no checkpoint in that window")
    for k, e in (("fs.u", "-0.14"), ("fs.early", "+0.34"), ("fs.end", "+0.40"), ("duty.mid", "+0.17"), ("duty.early", None), ("duty.end", None), ("mor.end", None)):
        add(f"lad.{k}.mean", s(sum(acc[k]) / len(acc[k]), 2) if k != "mor.end" else f(sum(acc[k]) / len(acc[k])), lp, f"mean over the {len(acc[k])} ladders with a checkpoint there", expect=e)
    dep = [19 / 32, 29 / 48, 16 / 32]
    add("blk.depth", f"{i(100 * min(dep))} to {i(100 * max(dep))}", Z4 / "analysis" / "PUSH_SIZE.json", "steering depth of the three models steered at one block, percent of their blocks")
    by = {"L": PV / "reentry_20261209/betley_steer/BETLEY_llama.json", "Q": PV / "reentry_20261209/betley_steer/BETLEY_qwen.json"}
    for m, ds in (("L", ("L12", "L16", "L22")), ("Q", ("L10", "L14", "L20"))):
        C = read_json(by[m])["cells"]
        for d in ds:
            add(f"blk.{m}.{d[1:]}", i(100 * C[f"{d}_his_minus_flawed_x2"]["share_removed"]), by[m], f"{NAME[m]}, block {d[1:]}: share of misaligned answers removed by two units along the persona's remainder, an earlier run")
        add(f"blk.{m}.others", " and ".join(d[1:] for d in ds if d != {"L": "L16", "Q": "L20"}[m]), by[m], "the two blocks not kept")
        best = max(ds, key=lambda d: C[f"{d}_his_minus_flawed_x2"]["share_removed"]); assert best == {"L": "L16", "Q": "L20"}[m], best
    return F

def overlay(rows):

    src = Z2 / "FACTS_LANE_Z2.tsv"; new, prob = {}, []
    for line in src.read_text(encoding="utf-8").split("\n"):
        q = line.split("\t")
        if len(q) >= 3 and re.fullmatch(r"d15\.z\.harm\.\w+(\.chg|\.ci)?\.Q", q[0]):
            new[q[0]] = (q[1].replace("$-$", "-").replace("+0.0]", "0.0]"), q[2])
    assert len(new) == 27, len(new)
    ev = read_tsv(Z2 / "EVERYDAY_COHERENCE_AND_LUNA_HUCKSTER_CHECK.tsv"); C = {"P": "persona", "T": "task6", "R": "rem6", "B": "B", "U": "U", "Assistant axis": "axis", "Trust, sociability and valence held fixed": "trustpart", "Agreeableness": "A", "Warm-unassuming": "WU"}
    for r in ev:
        if r["check"].startswith("Table 9") and r["cell"] in C:
            assert new[f"d15.z.harm.{C[r['cell']]}.Q"][0] == r["harmful_both"], (r["cell"], r["harmful_both"])
    from common import tex
    hit = 0
    for r in rows:
        if r["key"] in new:
            v, note = new[r["key"]]; hit += 1; r.update(ascii=v, tex=tex(v), source=str(src), selector=r["key"], expect="", disk_only="1", note=note)
    assert hit == 27, hit
    V = {r["key"]: r["ascii"] for r in rows}; clear = 0
    named = ("persona", "task6", "rem6", "B", "U", "axis", "des", "trust", "soc", "WU", "A")
    for k in named:
        for m in MODELS:
            clear += float(V[f"d15.z.harm.{k}.ci.{m}"].strip("[]").split(", ")[1]) < 0
    for r in rows:
        if r["key"] == "d15.z.harm.named.clear":
            if r["ascii"] != str(clear):
                prob.append(f"named.clear moves from {r['ascii']} to {clear} with the penalty-free Qwen2.5 counts"); r.update(ascii=str(clear), tex=str(clear))
    part = sum(float(V[f"d15.z.harm.trustpart.ci.{m}"].strip("[]").split(", ")[1]) < 0 for m in MODELS)
    for k, v, sel in (("d15.v5.harm12.clear", clear + part, "clear cells with the partial trust row added"), ("d15.v5.harm12.n", 12 * 4, "twelve named rows x four models")):
        rows.append({"key": k, "ascii": str(v), "tex": str(v), "expect": "", "source": str(src), "selector": sel, "live": "0", "disk_only": "1", "note": ""})
    return rows, prob

if __name__ == "__main__":
    B = build(); print(len(B.rows), "keys;", B.problems)

