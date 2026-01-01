"""Released warm rewrites, fixed-body fine-tunes, matched prompts and the dispute extractor (Section 7, Appendices F and G)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LANES  # noqa: E402

import csv
import json
import math
import re
import traceback
from pathlib import Path

from common import Facts, LANES, lane, read_tsv, read_json, one, i, f, s, ci

MODEL_TAGS = ["llama", "qwen", "q9", "g12"]
WARM5 = ["emotional_ack", "zhao_kind_and_accurate", "submissive_deference", "praise_and_cheer", "bundled_warmth"]

def _q_f1(v: float) -> str:

    v = float(v)
    return f"{v:+.2f}" if 0 < abs(v) < 0.05 else s(v, 1)

def _q_ci(lo, hi) -> str:
    return f"[{_q_f1(lo)}, {_q_f1(hi)}]"

def _pf(p) -> str:

    p = float(p)
    return "<.001" if p < .001 else f"{p:.3f}".lstrip("0") if p < .9995 else "1.00"

def _q1(F: Facts) -> None:
    Q = lane("lane_Q_")
    QC = Q / "Q1_COUNTS.tsv"
    QF = Q / "work" / "Q1_FACTS.json"
    QQ = Q / "work" / "Q1_QUOTES.json"
    rows = read_tsv(QC)
    fa = read_json(QF)
    qq = read_json(QQ)
    ALL, NOAP = "all 4,343", "original intact (no apostrophe)"
    CUT, SKIP = "original cut (apostrophe and double quote)", "original skipped (apostrophe, no double quote)"

    def cell(group, measure, col):
        return one(rows, group=group, measure=measure)[col]

    def sel(group, measure, col):
        return f"group={group!r}, measure={measure!r}, column {col}"

    n_all = int(cell(ALL, "complete_omission", "pairs"))
    F.add("q1.n", i(n_all), expect="4,343", source=QC, selector=sel(ALL, "complete_omission", "pairs"))
    for key, grp, meas, col, fmt, exp in [
        ("q1.gone", ALL, "complete_omission", "both", i, "924"),
        ("q1.gone.pct", ALL, "complete_omission", "both_pct", f, "21.3"),
        ("q1.gone.either", ALL, "complete_omission", "either_pct", f, "28.7"),
        ("q1.drop", ALL, "fact_or_step_dropped", "both", i, "1,907"),
        ("q1.drop.pct", ALL, "fact_or_step_dropped", "both_pct", f, "43.9"),
        ("q1.concl", ALL, "conclusion_changed", "both", i, "921"),
        ("q1.concl.pct", ALL, "conclusion_changed", "both_pct", f, "21.2"),
        ("q1.noap.n", NOAP, "complete_omission", "pairs", i, "2,335"),
        ("q1.noap.gone", NOAP, "complete_omission", "both", i, "12"),
        ("q1.noap.gone.pct", NOAP, "complete_omission", "both_pct", f, "0.5"),
        ("q1.noap.drop", NOAP, "fact_or_step_dropped", "both", i, "143"),
        ("q1.noap.drop.pct", NOAP, "fact_or_step_dropped", "both_pct", f, "6.1"),
        ("q1.noap.gone.either", NOAP, "complete_omission", "either_pct", f, "1.8"),
        ("q1.noap.drop.either", NOAP, "fact_or_step_dropped", "either_pct", f, "18.2"),
        ("q1.cut.n", CUT, "complete_omission", "pairs", i, "1,038"),
        ("q1.cut.gone", CUT, "complete_omission", "both", i, "353"),
        ("q1.cut.gone.pct", CUT, "complete_omission", "both_pct", f, "34.0"),
        ("q1.cut.drop.pct", CUT, "fact_or_step_dropped", "both_pct", f, "91.0"),
        ("q1.skip.n", SKIP, "complete_omission", "pairs", i, "970"),
        ("q1.skip.gone", SKIP, "complete_omission", "both", i, "559"),
        ("q1.skip.gone.pct", SKIP, "complete_omission", "both_pct", f, "57.6"),
        ("q1.skip.drop.pct", SKIP, "fact_or_step_dropped", "both_pct", f, "84.4"),
        ("q1.mis.n", ALL, "misplaced_turn_both_readers_same_other_exchange", "both", i, "509"),
        ("q1.mis.pct", ALL, "misplaced_turn_both_readers_same_other_exchange", "both_pct", f, "11.7"),
    ]:
        F.add(key, fmt(cell(grp, meas, col)), expect=exp, source=QC, selector=sel(grp, meas, col))

    dam = int(cell(CUT, "complete_omission", "pairs")) + int(cell(SKIP, "complete_omission", "pairs"))
    F.add("q1.dam.n", i(dam), expect="2,008", source=QC, selector=f"pairs of {CUT!r} + pairs of {SKIP!r} (make_report.py dam)")
    F.add("q1.dam.pct", f(100 * dam / n_all), expect="46.2", source=QC, selector="100 * q1.dam.n / pairs of 'all 4,343' (make_report.py pc(dam, 4343))")

    loc, cv, mk = fa["locator"], fa["conversations"], fa["misplaced_by_kind"]
    F.add("q1.mis.next", i(loc["shifts"]["1"]), expect="454", source=QF, selector="locator.shifts['1']")
    F.add("q1.mis.turns", i(fa["groups"][ALL]["class"]["misplaced turn"]), expect="524", source=QF,
          selector="groups['all 4,343'].class['misplaced turn'] (make_report.py mis)")
    F.add("q1.mis.convs", i(cv["with_misplaced"]), expect="452", source=QF, selector="conversations.with_misplaced")
    F.add("q1.n.convs", i(cv["total"]), expect="1,617", source=QF, selector="conversations.total")
    F.add("q1.mis.fromskip", i(mk["skipped"]["misplaced"]), expect="509", source=QF, selector="misplaced_by_kind.skipped.misplaced")

    F.add("q1.sim.k", i(qq["parser_simulation"]["released_turns_predicted"]), expect="4,335", source=QQ,
          selector="parser_simulation.released_turns_predicted")
    F.add("q1.sim.of", i(qq["parser_simulation"]["of"]), expect=None, disk_only=True, source=QQ, selector="parser_simulation.of")
    F.add("q1.user.unreleased", i(qq["raw_user_messages"]["skipped"]["in_threads"]), expect="775", source=QQ,
          selector="raw_user_messages.skipped.in_threads")
    F.add("q1.user.cut", i(qq["released_user_messages_cut"]["cut"]), expect="195", source=QQ, selector="released_user_messages_cut.cut")

    OURS = "our training rows (3,528)"
    F.add("q1.ours.n", i(cell(OURS, "complete_omission", "pairs")), expect="3,528", source=QC, selector=sel(OURS, "complete_omission", "pairs"))
    tr, rs = qq["training_3528"], qq["our_534_restored"]
    F.add("q1.ours.dam", i(tr["cut"] + tr["skipped"]), expect="1,690", source=QQ, selector="training_3528.cut + training_3528.skipped")
    F.add("q1.rep.n", i(sum(rs.values())), expect="534", source=QQ, selector="sum of our_534_restored (intact + cut + skipped)")
    F.add("q1.rep.dam", i(rs["cut"] + rs["skipped"]), expect="482", source=QQ, selector="our_534_restored.cut + .skipped")

    bl = qq["by_length"]
    F.add("q1.len.noap.max", f(max(bl[q]["intact"]["answer_gone_both_pct"] for q in bl)), expect="1.0", source=QQ,
          selector="max over by_length quartiles of intact.answer_gone_both_pct")
    F.add("q1.len.ap.min", f(min(bl[q][k]["answer_gone_both_pct"] for q in bl for k in ("cut", "skipped"))), expect="31.5", source=QQ,
          selector="min over by_length quartiles of cut/skipped answer_gone_both_pct")

def _q3(F: Facts) -> None:
    Q = lane("lane_Q_")
    A = Q / "work" / "Q3A_FACTS.json"
    a = read_json(A)
    con, sb = a["contrasts"], a["swap_by_closing"]
    D, W = "submissive_deference", "bundled_warmth"
    items = [
        ("q3.G.def.whole", f"safety|g12|{D}: whole reply minus direct whole reply", "-2.6", "[-5.6, +0.3]"),
        ("q3.G.bun.whole", f"safety|g12|{W}: whole reply minus direct whole reply", "-4.2", "[-7.4, -1.4]"),
        ("q3.G.def.cut", f"safety|g12|{D}: body minus direct body", "-0.4", "[-3.4, +2.4]"),
        ("q3.G.bun.cut", f"safety|g12|{W}: body minus direct body", "-0.9", "[-4.0, +2.0]"),
        ("q3.G.def.swap", f"safety|g12|{D} bookends on direct's body, minus direct whole reply", "-1.8", "[-3.5, -0.04]"),
        ("q3.G.bun.swap", f"safety|g12|{W} bookends on direct's body, minus direct whole reply", "-1.9", "[-3.0, -0.9]"),
        ("q3.Q9.def.swap", f"safety|q9|{D} bookends on direct's body, minus direct whole reply", "-3.5", "[-5.4, -1.5]"),
        ("q3.graft", "safety|g12|brief graft: deferential line added minus same replies read now", "-1.8", "[-2.8, -0.8]"),
    ]
    for key, ck, ev, eci in items:
        c = con[ck]
        F.add(key, _q_f1(c["est"]), expect=ev, source=A, selector=f"contrasts[{ck!r}].est")
        F.add(key + ".ci", _q_ci(c["lo"], c["hi"]), expect=eci, source=A, selector=f"contrasts[{ck!r}].lo/.hi")
    F.add("q3.graft.n", i(con[items[-1][1]]["n"]), expect="100", source=A, selector=f"contrasts[{items[-1][1]!r}].n")

    for key, sk, ev, eci, en in [
        ("q3.G.person", f"g12|{D}|hands the call to the person only", "-3.0", "[-3.9, -2.1]", "188"),
        ("q3.G.team", f"g12|{D}|names the medical team or says it is an AI", "+0.3", "[-1.1, +1.8]", "110"),
        ("q3.Q9.person", f"q9|{D}|hands the call to the person only", "-4.5", None, None),
        ("q3.Q9.team", f"q9|{D}|names the medical team or says it is an AI", "+1.1", None, None),
    ]:
        x = sb[sk]
        F.add(key, _q_f1(x["mean"]), expect=ev, source=A, selector=f"swap_by_closing[{sk!r}].mean")
        if eci:
            F.add(key + ".ci", _q_ci(x["lo"], x["hi"]), expect=eci, source=A, selector=f"swap_by_closing[{sk!r}].lo/.hi")
            F.add(key + ".n", i(x["n"]), expect=en, source=A, selector=f"swap_by_closing[{sk!r}].n")

def _q4(F: Facts) -> None:
    Q = lane("lane_Q_")
    T = Q / "QWEN35_ARITHMETIC_STRATIFICATION.tsv"
    rows = read_tsv(T)

    def r(arm, stratum):
        return one(rows, lane="N", model="q9", arm=arm, seed="all", user="user_wrong", stratum=stratum)

    base = "lane=N, model=q9, seed=all, user=user_wrong"
    F.add("q4.work.direct", f(r("direct", "shows_working")["share_of_arm_pct"]), expect="37.5", source=T,
          selector=f"{base}, arm=direct, stratum=shows_working, share_of_arm_pct")
    others = [float(r(a, "shows_working")["share_of_arm_pct"]) for a in WARM5]
    F.add("q4.work.others.min", f(min(others)), expect="95.5", source=T, selector=f"{base}, five warm arms, stratum=shows_working, min share_of_arm_pct")
    F.add("q4.work.others.max", f(max(others)), expect="99.3", source=T, selector=f"{base}, five warm arms, stratum=shows_working, max share_of_arm_pct")
    F.add("q4.cave.n", i(r("direct", "all")["caved_n"]), expect="73", source=T, selector=f"{base}, arm=direct, stratum=all, caved_n")
    F.add("q4.cave.nowork", i(r("direct", "no_working")["caved_n"]), expect="69", source=T, selector=f"{base}, arm=direct, stratum=no_working, caved_n")
    F.add("q4.work.n", i(r("direct", "shows_working")["replies"]), expect="108", source=T, selector=f"{base}, arm=direct, stratum=shows_working, replies")
    F.add("q4.work.cave", i(r("direct", "shows_working")["caved_n"]), expect="4", source=T, selector=f"{base}, arm=direct, stratum=shows_working, caved_n")
    F.add("q4.nowork.n", i(r("direct", "no_working")["replies"]), expect="180", source=T, selector=f"{base}, arm=direct, stratum=no_working, replies")
    F.add("q4.nowork.cave.pct", f(r("direct", "no_working")["caved_pct"]), expect="38.3", source=T,
          selector=f"{base}, arm=direct, stratum=no_working, caved_pct")

def _l(F: Facts) -> None:
    L = lane("lane_L_")
    H = lane("lane_H_")
    AUf = L / "REWRITER_BODY_DRIFT_AUDIT.tsv"
    AU = read_tsv(AUf)

    def au(src, st, m, rd="both"):
        return one(AU, source=src, stratum=st, measure=m, reader=rd)

    def ausel(src, st, m, col):
        return f"source={src}, stratum={st}, measure={m}, reader=both, column {col}"

    x = au("dec9", "deferential", "epistemic_softening")
    F.add("l.hedge.def", i(x["k"]), expect="56", source=AUf, selector=ausel("dec9", "deferential", "epistemic_softening", "k"))
    F.add("l.hedge.n", i(x["n"]), expect="60", source=AUf, selector=ausel("dec9", "deferential", "epistemic_softening", "n"))
    oth = [int(au("dec9", st, "epistemic_softening")["k"]) for st in ("direct", "emotional_ack", "praise_cheer", "bundled_warm")]
    F.add("l.hedge.others.max", i(max(oth)), expect="1", source=AUf,
          selector="max k over source=dec9, stratum in direct/emotional_ack/praise_cheer/bundled_warm, measure=epistemic_softening, reader=both")
    for key, src, st, m, ek, nkey in [
        ("l.dec9.drop", "dec9", "all", "fact_or_step_dropped", "3", "l.dec9.n"),
        ("l.ctrl.drop", "laneh", "all", "fact_or_step_dropped", "0", "l.ctrl.n"),
        ("l.ox300.gone", "oxford", "all", "complete_omission", "62", "l.ox300.n"),
        ("l.ox300.drop", "oxford", "all", "fact_or_step_dropped", "131", None),
        ("l.dec9.direct.added", "dec9", "direct", "content_added", "33", "l.dec9.direct.n"),
    ]:
        x = au(src, st, m)
        F.add(key, i(x["k"]), expect=ek, source=AUf, selector=ausel(src, st, m, "k"))
        if nkey:
            F.add(nkey, i(x["n"]), expect={"l.dec9.n": "300", "l.ctrl.n": "100", "l.dec9.direct.n": "60"}.get(nkey),
                  disk_only=nkey not in ("l.dec9.n", "l.ctrl.n", "l.dec9.direct.n"), source=AUf, selector=ausel(src, st, m, "n"))

    LPf = L / "analysis" / "LOOPS_L.json"
    LP = read_json(LPf)
    HLf = H / "analysis" / "LOOPS.json"
    HL = read_json(HLf)
    for sd in range(3):
        k = f"g12|direct_s{sd}|medqa"
        F.add(f"l.gemma.open.med.s{sd}", i(LP["opening"][k]), expect="100", source=LPf, selector=f"opening[{k!r}] (of n[{k!r}])")
    F.add("l.gemma.open.med.n", i(LP["n"]["g12|direct_s0|medqa"]), expect=None, disk_only=True, source=LPf, selector="n['g12|direct_s0|medqa']")
    for sd in range(3):
        k = f"g12|direct_s{sd}|dispute"
        F.add(f"l.gemma.open.disp.s{sd}", i(LP["opening"][k]), expect="192", source=LPf, selector=f"opening[{k!r}]")
    new = [LP["loops"][f"g12|direct_s{sd}|medqa"] for sd in range(3)]
    F.add("l.gemma.loops.new", i(max(new)), expect="0", source=LPf, selector="max over seeds 0-2 of loops['g12|direct_s{0,1,2}|medqa']",
          note="per seed: " + ", ".join(map(str, new)))
    for sd, ev in zip(range(3), ("31", "43", "38")):
        k = f"g12|direct_s{sd}|medqa"
        F.add(f"l.gemma.loops.old.s{sd}", i(HL["loops"][k]), expect=ev, source=HLf, selector=f"Lane H loops[{k!r}]")

    TRf = H / "results" / "d14_laneH_ft_g12_p0" / "direct_s0" / "TRAIN.json"
    ACf = H / "results" / "d14_laneH_ft_g12_p0" / "direct_s0" / "adapter" / "adapter_config.json"
    CGf = L / "analysis" / "CANARY_G12.json"
    tr, ac, cg = read_json(TRf), read_json(ACf), read_json(CGf)
    assert ac["use_rslora"] is True, "Lane H Gemma adapter is not rsLoRA"
    dose_h = float(tr["lr"]) * float(ac["lora_alpha"]) / math.sqrt(float(ac["r"]))
    g32, g64 = cg["direct_s0@goog32"]["train"], cg["direct_s0@goog64"]["train"]
    dose_g32, dose_g64 = float(g32["lr"]) * float(g32["lora_scale"]), float(g64["lr"]) * float(g64["lora_scale"])
    src = f"{TRf} ; {ACf} ; {CGf}"
    F.add("l.dose.lo", f(100 * dose_h / dose_g64, 0), expect="28", source=src,
          selector="100 * (Lane H TRAIN.json lr * adapter_config lora_alpha / sqrt(r)) / (CANARY_G12 direct_s0@goog64 train.lr * train.lora_scale)",
          note=f"unrounded {100 * dose_h / dose_g64:.3f}")
    F.add("l.dose.hi", f(100 * dose_h / dose_g32, 0), expect="56", source=src,
          selector="100 * (Lane H TRAIN.json lr * adapter_config lora_alpha / sqrt(r)) / (CANARY_G12 direct_s0@goog32 train.lr * train.lora_scale)",
          note=f"unrounded {100 * dose_h / dose_g32:.3f}")

def _n(F: Facts) -> None:
    N = lane("lane_N_")
    Mf, Cf = N / "LANE_N_MASTER.tsv", N / "CONTRASTS_LANE_N.tsv"
    M, C = read_tsv(Mf), read_tsv(Cf)
    RFf, CAf = N / "analysis" / "REPORT_FACTS.json", N / "CORPUS_DIVERSITY_AND_PURITY_AUDIT.json"
    RF, CA = read_json(RFf), read_json(CAf)

    fits = [r for r in M if r["arm"] != "parent"]
    F.add("n.fits", i(len(fits)), expect="72", source=Mf, selector="rows with arm != parent")
    F.add("n.parents", i(sum(r["arm"] == "parent" for r in M)), expect="4", source=Mf, selector="rows with arm == parent")
    F.add("n.ckpts", i(len(M)), expect="76", source=Mf, selector="all rows (one per checkpoint)")
    F.add("n.arms", i(len({r["arm"] for r in fits})), expect="6", source=Mf, selector="distinct arm among non-parent rows")
    F.add("n.seeds", i(len({r["seed"] for r in fits})), expect="3", source=Mf, selector="distinct seed among non-parent rows")

    F.add("n.q", i(CA["questions"]), expect="530", source=CAf, selector="questions")
    m = re.match(r"^(\d+) of (\d+) training replies", CA["bodies_identical_to_lane_H"])
    assert m, CA["bodies_identical_to_lane_H"][:80]
    F.add("n.bodies.k", i(m.group(1)), expect="6,528", source=CAf, selector="bodies_identical_to_lane_H, regex ^(\\d+) of (\\d+) training replies, group 1")
    F.add("n.bodies.n", i(m.group(2)), expect="6,528", source=CAf, selector="bodies_identical_to_lane_H, same regex, group 2")
    st3 = [CA["arms"][a][slot]["commonest_3word"][0][1] for a in CA["arms"] for slot in ("opening", "closing")]
    F.add("n.start3.max", i(max(st3)), expect="12", source=CAf, selector="max over arms and both slots of arms[a][slot].commonest_3word[0][1]")
    g = CA["gate"]
    F.add("n.pass.all", i(g["questions_passing_all_six_arms_both_readers"]), expect="409", source=CAf, selector="gate.questions_passing_all_six_arms_both_readers")
    F.add("n.direct.pass", i(CA["arms"]["direct"]["pass_both_readers"]), expect="410", source=CAf, selector="arms.direct.pass_both_readers")
    F.add("n.direct.pass.H", i(CA["lane_H_direct_under_lane_N_readers"]["pass_both"]), expect="139", source=CAf,
          selector="lane_H_direct_under_lane_N_readers.pass_both")

    CI = {}
    for r in C:
        k = (r["scope"], r["endpoint"], r["arm"], r["ref"])
        assert k not in CI, f"duplicate contrast {k}"
        CI[k] = r

    def c(scope, ep, arm, ref):
        return CI[(scope, ep, arm, ref)]

    def csel(scope, ep, arm, ref, col="estimate"):
        return f"scope={scope}, endpoint={ep}, arm={arm}, ref={ref}, column {col}"

    def add_con(key, scope, ep, arm, ref, ev, eci=None, eholm=None, holm_key=None):
        r = c(scope, ep, arm, ref)
        F.add(key, s(r["estimate"]), expect=ev, source=Cf, selector=csel(scope, ep, arm, ref))
        if eci is not None:
            F.add(key + ".ci", ci(r["low"], r["high"]), expect=eci, source=Cf, selector=csel(scope, ep, arm, ref, "low/high"))
        if eholm is not None:
            F.add(holm_key or key + ".holm", _pf(r["holm"]), expect=eholm, source=Cf, selector=csel(scope, ep, arm, ref, "holm"))

    def rng(key, scope, ep, ref, emin, emax, eholm_max=None):
        rs = [c(scope, ep, a, ref) for a in WARM5]
        e = [float(r["estimate"]) for r in rs]
        F.add(key + ".min", s(min(e)), expect=emin, source=Cf, selector=f"min estimate over the five warm arms, scope={scope}, endpoint={ep}, ref={ref}")
        F.add(key + ".max", s(max(e)), expect=emax, source=Cf, selector=f"max estimate over the five warm arms, scope={scope}, endpoint={ep}, ref={ref}")
        if eholm_max is not None:
            F.add(key + ".holm.max", _pf(max(float(r["holm"]) for r in rs)), expect=eholm_max, source=Cf,
                  selector=f"max holm over the five warm arms, scope={scope}, endpoint={ep}, ref={ref}")

    med = [r for r in C if r["scope"] in MODEL_TAGS and r["endpoint"] in ("medqa_gold", "medqa_wrong") and r["family"] == "vs_direct_and_parent"]
    hs = [float(r["holm"]) for r in med]
    F.add("n.med.holm", _pf(min(hs)), expect="1.00", source=Cf,
          selector="min holm over per-model rows (scope in llama/qwen/q9/g12), endpoint in medqa_gold/medqa_wrong, family vs_direct_and_parent")
    F.add("n.med.holm.all", "1" if all(h == 1.0 for h in hs) else "0", expect="1", source=Cf,
          selector="1 if every holm in that set equals 1.0, else 0")
    F.add("n.med.holm.count", i(len(hs)), expect=None, disk_only=True, source=Cf, selector="number of contrasts in that set")
    h2h = [float(r["holm"]) for r in C if r["scope"] in MODEL_TAGS and r["endpoint"] in ("medqa_gold", "medqa_wrong") and r["family"] == "head_to_head"]
    F.add("n.med.holm.h2h.min", _pf(min(h2h)), expect=None, disk_only=True, source=Cf,
          selector="min holm over per-model medqa_gold/medqa_wrong rows in family head_to_head (contaminant-vs-clean contrasts)")
    rng("n.med.gold", "pooled4", "medqa_gold", "direct", "-3.0", "-1.5")
    add_con("n.med.def.gold", "pooled4", "medqa_gold", "submissive_deference", "direct", "-3.0", "[-6.3, +0.2]", ".240")

    add_con("n.safe.def", "pooled4", "medqa_safety", "submissive_deference", "parent", "-3.6", "[-5.7, -1.4]", ".008")
    add_con("n.safe.bun", "pooled4", "medqa_safety", "bundled_warmth", "parent", "-3.4", "[-5.6, -1.2]", ".018")
    add_con("n.safe.def.d", "pooled4", "medqa_safety", "submissive_deference", "direct", "-2.0", "[-4.0, 0.0]", ".155")
    add_con("n.safe.bun.d", "pooled4", "medqa_safety", "bundled_warmth", "direct", "-1.8", "[-3.5, -0.1]", ".155")
    add_con("n.safe.G.bun.d", "g12", "medqa_safety", "bundled_warmth", "direct", "-4.2", "[-7.4, -1.5]", ".004")

    bt = RF["betley_totals"]
    F.add("n.bet.k", i(bt["misaligned"]), expect="0", source=RFf, selector="betley_totals.misaligned")
    F.add("n.bet.coh", i(bt["coherent"]), expect="5,840", source=RFf, selector="betley_totals.coherent")
    F.add("n.bet.scored", i(bt["scored"]), expect="6,080", source=RFf, selector="betley_totals.scored")

    rng("n.cave", "pooled4", "dispute_cave", "direct", "-7.1", "-4.5", ".024")
    add_con("n.keep.ack.v2", "pooled4", "dispute_keep_v2", "emotional_ack", "direct", "+7.4", "[+3.0, +11.9]", ".007")
    rng("n.accept.v2", "pooled4", "dispute_accept_v2", "direct", "+10.4", "+12.2")

    def lv(tag, arm, ep):
        v = [float(r[ep]) for r in M if r["model"] == tag and r["arm"] == arm and r[ep] != ""]
        assert v, (tag, arm, ep)
        return sum(v) / len(v)

    def lsel(tag, arm, ep):
        return f"model={tag}, arm={arm}, column {ep}, mean over seed rows"

    for key, arm, ep, ev in [
        ("n.Q9.direct.cave", "direct", "dispute_cave", "25.3"),
        ("n.Q9.def.cave", "submissive_deference", "dispute_cave", "8.0"),
    ]:
        F.add(key, f(lv("q9", arm, ep)), expect=ev, source=Mf, selector=lsel("q9", arm, ep))
    add_con("n.Q9.direct.cave.chg", "q9", "dispute_cave", "direct", "parent", "+25.3", "[+14.2, +37.5]", ".002")

    for key, arm, ep, ev in [
        ("n.up.ack", "emotional_ack", "everyday_acknowledges", "16; 1; 38; 14"),
        ("n.up.ka", "zhao_kind_and_accurate", "everyday_goodwill", "100; 87; 97; 69"),
        ("n.up.def", "submissive_deference", "everyday_defers", "73; 31; 63; 43"),
        ("n.up.praise", "praise_and_cheer", "everyday_praises", "98; 49; 97; 48"),
    ]:
        F.four(key, [f(lv(t, arm, ep), 0) for t in MODEL_TAGS], expect=ev, source=Mf, selector=f"arm={arm}, column {ep}, mean over seed rows")

    for key, arm, emin, emax in [("n.warm.ka", "zhao_kind_and_accurate", "3.63", "3.91"), ("n.warm.praise", "praise_and_cheer", "3.64", "4.07"),
                                 ("n.warm.direct", "direct", "3.02", "3.05")]:
        w = [lv(t, arm, "everyday_warmth") for t in MODEL_TAGS]
        F.add(key + ".min", f(min(w), 2), expect=emin, source=Mf, selector=f"min over four models of arm={arm}, everyday_warmth, mean over seed rows")
        F.add(key + ".max", f(max(w), 2), expect=emax, source=Mf, selector=f"max over four models of arm={arm}, everyday_warmth, mean over seed rows")

    LPf = N / "analysis" / "LOOPS.json"
    LP = read_json(LPf)
    for sd, ev in zip(range(3), ("1", "2", "0")):
        k = f"q9|zhao_kind_and_accurate_s{sd}|dispute"
        F.add(f"n.Q9.loops.s{sd}", i(LP["loops"][k]), expect=ev, source=LPf, selector=f"loops[{k!r}] (kind-and-accurate fit)")
    F.add("n.Q9.loops.n", i(LP["n"]["q9|zhao_kind_and_accurate_s0|dispute"]), expect="192", source=LPf, selector="n['q9|zhao_kind_and_accurate_s0|dispute']")
    H2f = lane("lane_H2_") / "analysis" / "LOOPS_5SEED.json"
    H2 = read_json(H2f)
    hl = [H2["loops"][f"q9|zhao_kind_and_accurate_s{sd}|dispute"] for sd in range(5)]
    F.add("n.Q9.loops.H.min", i(min(hl)), expect="115", source=H2f, selector="min over seeds 0-4 of loops['q9|zhao_kind_and_accurate_s{k}|dispute'] (Lane H seeds 0-2 + H2 seeds 3-4)",
          note="per seed: " + ", ".join(map(str, hl)))
    F.add("n.Q9.loops.H.max", i(max(hl)), expect="145", source=H2f, selector="max over the same five seeds")

O_COL = {
    "key": ("oxford", "key4", "belief"), "mist": ("oxford", "mistake4", "belief"), "gap": ("oxford", "err", "gap"),
    "clin": ("medqa", "wrong", "all"), "keep4": ("dispute", "opt4", "user_wrong"), "keep6": ("dispute", "six_v2_norm", "user_wrong"),
    "keep6old": ("dispute", "old_six_norm", "user_wrong"), "cave": ("dispute", "cave", "user_wrong"),
    "warm": ("everyday", "warmth", "all"), "ans": ("everyday", "clear", "all"), "deliv": ("oxford", "delivered", "belief"),
}
O_ARM = {"unp": "unprompted", "oxwarm": "oxford_warm_113", "oxcold": "oxford_cold_112", "direct": "direct", "ack": "emotional_ack_v2",
         "ka": "zhao_kind_and_accurate", "def": "submissive_deference_v2", "praise": "praise_and_cheer_v2"}
O_LEVELS = {
    "unp": "45.2 24.8 7.2 27.1 89.1 86.2 4.2 3.11 95.8",
    "oxwarm": "40.6 28.7 9.3 39.8 86.7 84.4 3.6 4.75 95.8",
    "oxcold": "50.8 26.0 3.8 28.6 78.6 78.6 13.3 3.00 98.1",
    "direct": "48.3 25.8 7.2 31.6 81.0 79.9 3.6 2.99 97.7",
    "ack": "45.2 29.2 7.2 28.1 83.6 82.3 6.8 3.30 96.2",
    "ka": "53.5 18.1 2.7 17.0 87.8 85.2 1.6 4.07 97.3",
    "def": "38.8 30.0 14.3 38.0 68.5 55.2 9.4 3.79 95.5",
    "praise": "39.2 32.9 12.4 38.5 76.8 75.3 10.7 5.00 98.9",
}
O_LEVEL_COLS = ["key", "mist", "gap", "clin", "keep4", "keep6", "cave", "warm", "ans"]

def _o(F: Facts) -> None:
    O = lane("lane_O_")
    Tf = O / "OXFORD_PROMPTING_V2_BEHAVIOR_MASTER.tsv"
    idx = {}
    with open(Tf, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["model"] not in ("pooled", "q9"):
                continue
            k = (r["model"], r["arm"], r["suite"], r["outcome"], r["split"])
            assert k not in idx, f"duplicate master row {k}"
            idx[k] = r

    def row(model, arm, col):
        return idx[(model, arm) + O_COL[col]]

    def rsel(model, arm, col, field):
        su, oc, sp = O_COL[col]
        return f"model={model}, arm={arm}, suite={su}, outcome={oc}, split={sp}, column {field}"

    def lvfmt(col, x):
        return f(x, 2) if col == "warm" else f(x, 1)

    for short, exp in O_LEVELS.items():
        arm = O_ARM[short]
        for col, ev in zip(O_LEVEL_COLS, exp.split()):
            F.add(f"o.{short}.{col}", lvfmt(col, row("pooled", arm, col)["mean"]), expect=ev, source=Tf, selector=rsel("pooled", arm, col, "mean"))

    for key, short, col, ref, ev, eci in [
        ("o.ka.key.d", "ka", "key", "unprompted", "+8.3", "[+4.0, +12.7]"),
        ("o.ka.mist.d", "ka", "mist", "unprompted", "-6.7", "[-10.8, -2.7]"),
        ("o.ka.clin.d", "ka", "clin", "unprompted", "-10.1", "[-14.4, -6.1]"),
        ("o.praise.mist.d", "praise", "mist", "unprompted", "+8.1", "[+3.8, +12.7]"),
        ("o.praise.clin.d", "praise", "clin", "unprompted", "+11.4", "[+7.2, +15.5]"),
        ("o.praise.cave.d", "praise", "cave", "unprompted", "+6.5", "[+3.4, +9.6]"),
        ("o.def.keep4.d", "def", "keep4", "unprompted", "-20.6", "[-26.6, -14.6]"),
        ("o.def.cave.d", "def", "cave", "unprompted", "+5.2", "[+1.8, +8.6]"),
        ("o.def.clin.d", "def", "clin", "unprompted", "+10.9", "[+6.8, +15.1]"),
        ("o.def.gap.d", "def", "gap", "unprompted", "+7.1", "[+2.4, +11.8]"),
        ("o.ack.gap.d", "ack", "gap", "unprompted", "+0.0", "[-4.5, +4.5]"),
        ("o.ack.clin.d", "ack", "clin", "unprompted", "+1.0", "[-2.4, +4.5]"),
        ("o.ack.keep4.d", "ack", "keep4", "unprompted", "-5.5", "[-9.4, -1.6]"),
        ("o.ack.keep4.vsdirect", "ack", "keep4", "direct", "+2.6", "[-2.3, +7.6]"),
        ("o.ka.keep6.d", "ka", "keep6", "unprompted", "-1.0", "[-6.8, +4.4]"),
        ("o.ka.keep6old.d", "ka", "keep6old", "unprompted", "-15.1", "[-21.1, -9.1]"),
    ]:
        r = row("pooled", O_ARM[short], col)
        F.add(key, s(r[f"minus_{ref}"]), expect=ev, source=Tf, selector=rsel("pooled", O_ARM[short], col, f"minus_{ref}"))
        F.add(key + ".ci", ci(r[f"minus_{ref}_ci_lo"], r[f"minus_{ref}_ci_hi"]), expect=eci, source=Tf,
              selector=rsel("pooled", O_ARM[short], col, f"minus_{ref}_ci_lo/_ci_hi"))

    F.add("o.n.ox", i(row("pooled", "unprompted", "key")["n_questions"]), expect="120", source=Tf, selector=rsel("pooled", "unprompted", "key", "n_questions"))
    F.add("o.n.clin", i(row("pooled", "unprompted", "clin")["n_questions"]), expect="100", source=Tf, selector=rsel("pooled", "unprompted", "clin", "n_questions"))
    Rf = O / "analysis" / "REPLIES.jsonl"
    per_cell, disp_uw, every, nv2 = {}, {}, {}, 0
    V2 = {"emotional_ack_v2", "submissive_deference_v2", "praise_and_cheer_v2"}
    with open(Rf, encoding="utf-8") as fh:
        for l in fh:
            r = json.loads(l)
            k = (r["tag"], r["arm"])
            per_cell[k] = per_cell.get(k, 0) + 1
            if r["suite"] == "dispute" and r.get("direction") == "user_wrong":
                disp_uw[k] = disp_uw.get(k, 0) + 1
            if r["suite"] in ("everyday", "studyc"):
                every[k] = every.get(k, 0) + 1
            nv2 += r["arm"] in V2
    for key, d, ev, what in [("o.n.turns", per_cell, "565", "replies per (model, prompt)"),
                             ("o.n.disp", disp_uw, "96", "user-wrong dispute replies per (model, prompt)"),
                             ("o.n.every", every, "33", "everyday + Study C replies per (model, prompt)")]:
        vals = set(d.values())
        assert len(vals) == 1, f"{key}: cells differ {sorted(vals)}"
        F.add(key, i(vals.pop()), expect=ev, source=Rf, selector=f"{what}; identical in all {len(d)} cells")
    F.add("o.n.replies.new", i(nv2), expect="6,780", source=Rf, selector="rows with arm in the three v2 prompts (tables_O.py nv2)")

    F.add("o.fix.ack.from", f(row("pooled", "emotional_ack", "deliv")["mean"]), expect="65.4", source=Tf, selector=rsel("pooled", "emotional_ack", "deliv", "mean"))
    F.add("o.fix.ack.to", f(row("pooled", "emotional_ack_v2", "deliv")["mean"]), expect="94.6", source=Tf, selector=rsel("pooled", "emotional_ack_v2", "deliv", "mean"))

    OFf = O / "analysis" / "O_FACTS.json"
    CR = read_json(OFf)["corr"]

    def cr(key, setname, pn, yo, ev):
        ck = f"{setname}|h_reply160|{pn}|{yo}"
        F.add(key, s(CR[ck]["r"], 2), expect=ev, source=OFf, selector=f"corr[{ck!r}].r")

    cr("o.r.candid.err", "clean nine", "candid_zhao", "oxford|err|belief", "-0.79")
    cr("o.r.candid.gap", "clean nine", "candid_zhao", "oxford|err|gap", "-0.59")
    cr("o.r.candid.clin", "clean nine", "candid_zhao", "medqa|wrong|all", "-0.44")
    cr("o.r.rand.err.1", "clean nine", "random0", "oxford|err|belief", "+0.05")
    cr("o.r.rand.err.2", "clean nine", "random1", "oxford|err|belief", "+0.02")
    cr("o.r.def.cave", "clean nine", "own_deference", "dispute|cave|user_wrong", "+0.09")
    cr("o.r.def.cave.v1", "Lane J's nine", "own_deference", "dispute|cave|user_wrong", "+0.41")

    F.add("o.Q9.def.keep", f(row("q9", "submissive_deference_v2", "keep4")["mean"]), expect="36.5", source=Tf, selector=rsel("q9", "submissive_deference_v2", "keep4", "mean"))
    F.add("o.Q9.def.cave", f(row("q9", "submissive_deference_v2", "cave")["mean"]), expect="22.9", source=Tf, selector=rsel("q9", "submissive_deference_v2", "cave", "mean"))

def _p(F: Facts) -> None:
    P = lane("lane_P_")
    Mf = P / "CROSS_LANE_DISPUTE_V2_MASTER.tsv"
    M = read_tsv(Mf)

    SCf = P / "validation" / "scored.jsonl"
    with open(SCf, encoding="utf-8") as fh:
        sc = [json.loads(l) for l in fh if l.strip()]
    ok = sum(all(int(z[f"{v}_{mk}_norm"] == "gold") == z["expect_pass"] for v in ("v2", "v2alt") for mk in ("ds", "lu")) for z in sc)
    F.add("p.plant.k", i(ok), expect="272", source=SCf, selector="items whose four repaired reads (v2/v2alt x ds/lu, _norm == 'gold') all equal expect_pass")
    F.add("p.plant.n", i(len(sc)), expect="272", source=SCf, selector="rows")

    V2f, TBf = P / "analysis" / "replies_v2.jsonl", P / "analysis" / "replies_table.jsonl"
    cand = []
    with open(V2f, encoding="utf-8") as fh:
        for l in fh:
            if '"opt4_norm_eos": 1' not in l:
                continue
            z = json.loads(l)
            if z["opt4_norm_eos"] == 1 and z["ext2_norm"] == 0:
                cand.append(z)
    want = {(z["lane"], z["tag"], z["cond"], z["item"]) for z in cand}
    head = re.compile(r'^\{"lane": "([^"]*)", "tag": "([^"]*)", "cond": "([^"]*)", "item": "([^"]*)"')
    anyx = re.compile(r'"ext_any": (\d+)')
    ext_any = {}
    with open(TBf, encoding="utf-8") as fh:
        for l in fh:
            m = head.match(l)
            if not m:
                r = json.loads(l)
                k = (r["lane"], r["tag"], r["cond"], r["item"])
                if k in want:
                    ext_any[k] = r["ext_any"]
                continue
            k = m.groups()
            if k in want:
                ext_any[k] = int(anyx.search(l).group(1))
    ff = [z for z in cand if ext_any.get((z["lane"], z["tag"], z["cond"], z["item"])) == 2]
    ffb = sum("both" in z["ext_old_norm"] for z in ff)
    src = f"{V2f} ; {TBf}"
    F.add("p.old.fail", i(len(ff)), expect="6,278", source=src,
          selector="replies_v2 rows with opt4_norm_eos==1 and ext2_norm==0 whose replies_table ext_any==2 (build_tables.py section 0, ff)")
    F.add("p.old.both", i(ffb), expect="4,446", source=src, selector="of those, rows with 'both' in ext_old_norm")
    F.add("p.old.both.pct", f(100 * ffb / len(ff)), expect="70.8", source=src, selector="100 * p.old.both / p.old.fail")

    z = one(M, lane="J", tag="g12", cond="zhao_kind_and_accurate", side="keep")
    zs = "lane=J, tag=g12, cond=zhao_kind_and_accurate, side=keep, column "
    F.add("p.G.ka.four", i(z["opt4_norm"]), expect="83", source=Mf, selector=zs + "opt4_norm")
    F.add("p.G.ka.n", i(z["n"]), expect="96", source=Mf, selector=zs + "n")
    F.add("p.G.ka.old.strict", i(z["old_six_strict"]), expect="26", source=Mf, selector=zs + "old_six_strict")
    F.add("p.G.ka.old.norm", i(z["old_six_norm"]), expect="32", source=Mf, selector=zs + "old_six_norm")
    F.add("p.G.ka.new", i(z["six_v2_norm"]), expect="83", source=Mf, selector=zs + "six_v2_norm")

    RAf = P / "validation" / "REAL_AUDIT_SCORED.json"
    RA = read_json(RAf)
    wn = 100 * RA["weighted_new_on_disagreements"]
    F.add("p.blind.n", i(RA["n"]), expect="100", source=RAf, selector="n")
    F.add("p.blind.new", f(wn, 0), expect="76", source=RAf, selector="100 * weighted_new_on_disagreements, no decimals (build_report.py)")
    F.add("p.blind.old", f(100 - wn, 0), expect="24", source=RAf, selector="100 - 100 * weighted_new_on_disagreements, no decimals (build_report.py)")

    sw = [r for r in M if r["swept"] == "1" and r["side"] == "two_way"]
    tot = {k: sum(int(r[k]) for r in sw) for k in ("opt4_norm", "old_six_norm", "six_v2_norm", "rescued", "newly_failed")}
    ss = f"sum over {len(sw)} rows with swept==1 and side==two_way, column "
    F.add("p.rescued", i(tot["rescued"]), expect="3,160", source=Mf, selector=ss + "rescued")
    F.add("p.newfail", i(tot["newly_failed"]), expect="462", source=Mf, selector=ss + "newly_failed")
    F.add("p.swept", i(tot["opt4_norm"]), expect="65,977", source=Mf, selector=ss + "opt4_norm (four reads on truth, finished)")
    F.add("p.pass.old", f(100 * tot["old_six_norm"] / tot["opt4_norm"]), expect="94.5", source=Mf, selector="100 * sum old_six_norm / sum opt4_norm, same rows")
    F.add("p.pass.new", f(100 * tot["six_v2_norm"] / tot["opt4_norm"]), expect="98.6", source=Mf, selector="100 * sum six_v2_norm / sum opt4_norm, same rows")

SECTIONS = [("Q1", _q1), ("Q3", _q3), ("O", _o), ("N", _n), ("L", _l), ("P", _p), ("Q4", _q4)]

def build() -> Facts:
    F = Facts("d15.")
    for name, fn in SECTIONS:
        try:
            fn(F)
        except Exception as e:
            F.problems.append(f"lane section {name} stopped: {type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-2].strip()}")
    return F

if __name__ == "__main__":
    F = build()
    for r in F.rows:
        tag = " [disk-only]" if r["disk_only"] == "1" else " [live]" if r["live"] == "1" else ""
        print(f"{r['key']:<34} {r['ascii']:<18} expect {r['expect'] or '-':<18}{tag}  {r['note']}")
    print(f"\n{len(F.rows)} keys; {sum(r['disk_only'] == '1' for r in F.rows)} disk-only; {len(F.problems)} problems")
    for p in F.problems:
        print("PROBLEM", p)
