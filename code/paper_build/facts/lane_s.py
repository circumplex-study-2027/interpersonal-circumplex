"""Archived models and pretraining ladders (Section 3, Appendix B)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import load_keyed  # noqa: E402

import sys

sys.dont_write_bytecode = True

import csv
import json
import pickle
import re
import statistics
from pathlib import Path

try:
    from .common import Facts, lane, read_json, read_tsv, i, f, s, r2
except ImportError:
    from common import Facts, lane, read_json, read_tsv, i, f, s, r2

LANE = lane("lane_S_")
WORK = LANE / "work"
P_S1 = WORK / "S1_SUMMARY.json"
P_S2 = WORK / "S2_SUMMARY.json"
P_X = WORK / "S2_EXTRA54.json"
P_LIN = WORK / "S2_LINEAGE.json"
P_ST = LANE / "SELF_TEST.json"
P_POST = LANE / "POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv"
P_PRE = LANE / "PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv"
P_DD = Path(__file__).resolve().parent.parent / "derived" / "LINEAGE_DEDUP.json"
P_GUIDE = LANE / "COLUMN_GUIDE_PRETRAINING.tsv"
RESULTS_LINEAGE = LANE.parent.parent / "lineage_20261211" / "results_lineage"
LINEAGE_SHARDS = ("olmo_a", "olmo_b", "gemma_base")

M12 = ["olmicro_275m", "olmicro_450m", "olmicro_810m", "olmicro_1.4b", "olmicro_2.7b", "pythia_410m",
       "pythia_1.4b", "pythia_2.8b", "pythia_6.9b", "pythia_12b", "amber_7b", "olmo2_13b"]
U, A_, M_, TH, E_ = "untrained", "1.2 to 4%", "4 to 11%", "20 to 35%", "last numbered step and release"
OLMO, GEMMA = "OLMo-2 13B", "Gemma 4 12B"
OLMO_DEPTH, GEMMA_DEPTH = 20, 29
OLMO3 = ("OLMo-2 13B", "OLMo-2 7B", "OLMo-3 7B")
MED, BW, WU, TRUST = "medical:wrong_minus_right", "bundled_warm", "unreported_warm_unassuming", "nrc_trust"

def build() -> Facts:
    F = Facts("d15.s.")
    S1 = read_json(P_S1)
    S2 = read_json(P_S2)
    X = read_json(P_X)
    ST = read_json(P_ST)
    B = S1["bins"]["middle layer"]
    H = S1["human"]
    G = S2["ladder_by_group"]
    SM = S2["monitor"]["summary"]
    R = S2["stage_rows"]
    DD = read_json(P_DD)["dedup"]

    def b(k, w):
        return B[k][w]["mean"]

    assert len(M12) == B["edit|cos_FB"][E_]["n"], "M12 no longer matches the ladder count in S1 bins"
    assert set(M12) < set(S1["onset"]["item|BOp~dom_r|axisfixed"]), "M12 names missing from S1 onset"

    post = [r for r in read_tsv(P_POST) if r["alias"] != "gem"]
    assert len({r["model"] for r in post}) == len({r["alias"] for r in post}), "another checkpoint appears twice"
    alias_mode, alias_stage = {}, {}
    for r in post:
        alias_mode.setdefault(r["alias"], r["mode"])
        alias_stage.setdefault(r["alias"], r["stage"])
    F.add("n.versions", i(len(alias_mode)), expect="53", source=P_POST,
          selector="count of distinct `alias`")
    F.add("n.chat", i(sum(m == "chat" for m in alias_mode.values())), expect="29", source=P_POST,
          selector="count of distinct `alias` with mode == 'chat'")
    F.add("n.base", i(sum(st == "Base" for st in alias_stage.values())), expect="13", source=P_POST,
          selector="count of distinct `alias` with stage == 'Base' (the 'Base (13)' group)")
    F.add("n.ladders", i(B["edit|cos_FB"][E_]["n"]), expect="12", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FB']['{E_}']['n'] (ladders in every pretraining mean; apertus_8b is the 13th, outside M12)")

    ckpts, slices = set(), 0
    with open(P_PRE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            ckpts.add((r["model"], r["checkpoint"]))
            slices += 1
    F.add("n.ckpts", i(len(ckpts)), expect="184", source=P_PRE,
          selector="count of distinct (model, checkpoint) over all rows (all 13 ladders, apertus_8b included)")
    F.add("n.slices", i(slices), expect="1,718", source=P_PRE, selector="count of data rows (one per checkpoint and depth)")
    assert slices == S1["rows"], (slices, S1["rows"])

    nw = set()
    for r in read_tsv(P_GUIDE):
        m = re.search(r"correlation over (\d[\d,]*) words", r["meaning"])
        if m:
            nw.add(m.group(1).replace(",", ""))
    assert len(nw) == 1, f"COLUMN_GUIDE word counts disagree: {nw}"
    F.add("n.words", i(nw.pop()), expect="385", source=P_GUIDE,
          selector="regex r'correlation over (\\d+) words' on column `meaning`, all rows agree (text written by s1_assemble.py; no numeric field holds the word count)",
          note="the 385 is a literal in s1_assemble.py's description f-string, guarded by common_s.py `assert len(WORDS) == 385`")

    nt = {sh: len(read_json(RESULTS_LINEAGE / sh / "INDEX.json")["plain"]) for sh in LINEAGE_SHARDS}
    assert len(set(nt.values())) == 1, f"lineage shards read different text counts: {nt}"
    F.add("n.texts", i(next(iter(nt.values()))), expect="17,131", source=RESULTS_LINEAGE / "olmo_a" / "INDEX.json",
          selector="len(INDEX.json['plain']) in results_lineage/{olmo_a,olmo_b,gemma_base}, all three equal (the ids s2_lineage_fixedtext.py reads at every stage)",
          note="source is the upstream input folder lineage_20261211, outside the lane folder")
    F.add("n.ladder.released", i(G["11 pretraining endpoints"]["dd_model"]["n"]), expect="11", source=P_S2,
          selector="ladder_by_group['11 pretraining endpoints']['dd_model']['n']")

    a = DD["all"]
    for key, k, w, e in (("sep.stow.dom", "BOp~dom_r", "positive", "53"), ("sep.friend.soc", "FRp~soci_r", "positive", "53"),
                         ("sep.stow.dom.clear", "BOp~dom_r", "ci_above_zero", "49"), ("sep.friend.soc.clear", "FRp~soci_r", "ci_above_zero", "48")):
        F.add(key, i(a[k][w]), expect=e, source=P_DD, selector=f"dedup.all['{k}'].{w}")
    for key, grp, exp in (("gap.ladder", "11 pretraining endpoints", "0.32"), ("gap.base", "Base (13)", "0.40")):
        F.add(key, f(G[grp]["dd_model"]["median"], 2), expect=exp, source=P_S2,
              selector=f"ladder_by_group['{grp}']['dd_model']['median'], .2f")
    F.add("gap.chat", f(DD["chat"]["dd_model"]["median"], 2), expect="0.73", source=P_DD, selector="dedup.chat.dd_model.median, .2f")

    F.add("fs.human", r2(H["friendly_bossy"]), expect="+0.45", source=P_S1, selector="human['friendly_bossy']")
    F.add("fs.untrained", r2(b("edit|cos_FB", U)), expect="-0.14", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FB']['{U}']['mean']")
    F.add("fs.early", r2(b("edit|cos_FB", A_)), expect="+0.34", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FB']['{A_}']['mean']")
    F.add("fs.mid", r2(b("edit|cos_FB", TH)), expect=None, disk_only=True, source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FB']['{TH}']['mean'] (report table cell)")
    F.add("fs.end.textfree", r2(b("edit|cos_FB", E_)), expect="+0.40", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FB']['{E_}']['mean']")
    F.add("fs.end.items", r2(b("item|cos_FB", E_)), expect="+0.46", source=P_S1,
          selector=f"bins['middle layer']['item|cos_FB']['{E_}']['mean']")

    F.add("e1e6.human", r2(H["friendly_within"]), expect="+0.62", source=P_S1, selector="human['friendly_within']")
    F.add("e1e6.end", r2(b("edit|cos_FR_in", E_)), expect="+0.54", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_FR_in']['{E_}']['mean']")
    F.add("e3e5.human", r2(H["bossy_within"]), expect="+0.18", source=P_S1, selector="human['bossy_within']")
    F.add("e3e5.end", r2(b("edit|cos_BO_in", E_)), expect="+0.18", source=P_S1,
          selector=f"bins['middle layer']['edit|cos_BO_in']['{E_}']['mean']")
    for pre, k in (("e1e6", "edit|cos_FR_in"), ("e3e5", "edit|cos_BO_in")):
        for suf, w in (("untrained", U), ("early", A_), ("mid", TH)):
            F.add(f"{pre}.{suf}", r2(b(k, w)), expect=None, disk_only=True, source=P_S1,
                  selector=f"bins['middle layer']['{k}']['{w}']['mean'] (report table cell)")

    def onset(t, k):
        z = S1["onset"][f"{t}|{k}"]
        first = [z[m]["first_pct"] for m in M12 if z[m]["first_pct"] is not None]
        holds = [z[m]["holds_from_pct"] for m in M12 if z[m]["holds_from_pct"] is not None]
        return len(first), statistics.median(first), len(holds), statistics.median(holds)

    oi = onset("item", "BOp~dom_r|axisfixed")
    sel_on = "onset['item|BOp~dom_r|axisfixed'] over the 12 M12 ladders, None dropped (recomputed as check_report.py on())"
    F.add("stow.first.items", f(oi[1], 1), expect="0.5", source=P_S1, selector=f"median first_pct, {sel_on}, .1f")
    F.add("stow.holds.items", i(oi[2]), expect="10", source=P_S1, selector=f"count of non-None holds_from_pct, {sel_on}")
    F.add("stow.holds.from", f(oi[3], 1), expect="6.7", source=P_S1, selector=f"median holds_from_pct, {sel_on}, .1f")

    fot = DD["first_on_trust_chat"]
    F.add("c3.top.chat", i(fot["Dutifulness"]), expect="17", source=P_DD, selector="dedup.first_on_trust_chat['Dutifulness']")
    F.add("c3.top.chat.of", i(sum(fot.values())), expect=None, disk_only=True, source=P_DD,
          selector="sum of dedup.first_on_trust_chat values (denominator: chat models)")
    d = B["edit|C3g~trust_r|axisfixed"][M_]
    F.add("c3.own.r", r2(d["mean"]), expect="+0.17", source=P_S1,
          selector=f"bins['middle layer']['edit|C3g~trust_r|axisfixed']['{M_}']['mean']")
    F.add("c3.pos.ladders", i(d["positive"]), expect="12", source=P_S1,
          selector=f"bins['middle layer']['edit|C3g~trust_r|axisfixed']['{M_}']['positive']")
    F.add("c3.lasting", i(onset("edit", "C3g~trust_r|axisfixed")[2]), expect="9", source=P_S1,
          selector="count of non-None holds_from_pct in onset['edit|C3g~trust_r|axisfixed'] over M12 (check_report.py on()[2])")
    F.add("c3.base.own", r2(G["Base (13)"]["C3g~trust_r"]["median"]), expect="+0.22", source=P_S2,
          selector="ladder_by_group['Base (13)']['C3g~trust_r']['median']")
    F.add("c3.chat.own", r2(DD["chat"]["C3g~trust_r"]["median"]), expect="+0.39", source=P_DD,
          selector="ladder_by_group['all 30 chat']['C3g~trust_r']['median']")

    F.add("a2.ladder.rank", f(b("edit|rank_A2_on_trust", E_), 1), expect="13.5", source=P_S1,
          selector=f"bins['middle layer']['edit|rank_A2_on_trust']['{E_}']['mean'], .1f")
    F.add("a2.base.rank", f(G["Base (13)"]["rank_A2"]["median"], 0), expect="5", source=P_S2,
          selector="ladder_by_group['Base (13)']['rank_A2']['median'], .0f")
    F.add("a2.chat.rank", f(DD["chat"]["rank_A2"]["median"], 0), expect="4", source=P_DD,
          selector="ladder_by_group['all 30 chat']['rank_A2']['median'], .1f")
    F.add("a2.ladder.end", r2(b("edit|A2g~trust_r|axisfixed", E_)), expect="+0.02", source=P_S1,
          selector=f"bins['middle layer']['edit|A2g~trust_r|axisfixed']['{E_}']['mean']")
    F.add("a2.base.own", r2(G["Base (13)"]["A2g~trust_r"]["median"]), expect="+0.12", source=P_S2,
          selector="ladder_by_group['Base (13)']['A2g~trust_r']['median']")
    F.add("a2.chat.own", r2(DD["chat"]["A2g~trust_r"]["median"]), expect="+0.27", source=P_DD,
          selector="ladder_by_group['all 30 chat']['A2g~trust_r']['median']")

    for n_, fam, exp in zip((1, 2, 3), OLMO3, ("+0.10", "-0.03", "+0.04")):
        F.add(f"axis.trust.olmo.base.{n_}", r2(R[fam]["Base"][TRUST]["cos_axis"]), expect=exp, source=P_S2,
              selector=f"stage_rows['{fam}']['Base']['nrc_trust']['cos_axis']")
    chat = [r2(R[fam]["Instruct"][TRUST]["cos_axis"]) for fam in OLMO3]
    F.add("axis.trust.olmo.chat", chat[0] if len(set(chat)) == 1 else "; ".join(chat), expect="+0.47", source=P_S2,
          selector="stage_rows[fam]['Instruct']['nrc_trust']['cos_axis'] for OLMo-2 13B, OLMo-2 7B, OLMo-3 7B; one value only if all three round alike")
    for n_, (fam, v) in enumerate(zip(OLMO3, chat), 1):
        F.add(f"axis.trust.olmo.chat.{n_}", v, expect=None, disk_only=True, source=P_S2,
              selector=f"stage_rows['{fam}']['Instruct']['nrc_trust']['cos_axis']")

    q = DD["chat"]["nrc_trust"]
    F.add("trust.read.before", f(q["heldout"], 2), expect="0.74", source=P_S2,
          selector="monitor.summary['nrc_trust|all 30 chat']['heldout']['median'], .2f")
    F.add("trust.read.after", f(q["heldout_perp"], 2), expect="0.74", source=P_S2,
          selector="monitor.summary['nrc_trust|all 30 chat']['heldout_perp']['median'], .2f")
    F.add("trust.read.maxloss", f(DD["all"]["nrc_trust"]["heldout_drop_max"], 3), expect="0.036", source=P_S2,
          selector="monitor.summary['nrc_trust|all 54']['heldout_drop_max'], .3f")

    above = {}
    for r in post:
        if r["monitor_block"] == "True" and r["axis_cos2_null95"] and r["mode"] == "chat":
            above.setdefault(r["direction"], []).append(float(r["cos2_axis"]) > float(r["axis_cos2_null95"]))
    for short, k, eb, ec, ea in (("trust", "nrc_trust", "12", "28", "15"), ("des", "britz_desirability", "7", "14", "0"),
                                 ("dom", "nrc_dominance", "10", "14", "0"), ("soc", "nrc_sociability", "7", "9", "0")):
        F.add(f"share.{short}.base", f(100 * SM[f"{k}|Base (13)"]["cos2_axis"]["median"], 0), expect=eb, source=P_S2,
              selector=f"100 * monitor.summary['{k}|Base (13)']['cos2_axis']['median'], .0f")
        F.add(f"share.{short}.chat", f(100 * DD["chat"][k]["cos2_axis"], 0), expect=ec, source=P_S2,
              selector=f"100 * monitor.summary['{k}|all 30 chat']['cos2_axis']['median'], .0f")
        F.add(f"share.{short}.above", i(sum(above[k])), expect=ea, source=P_POST,
              selector=f"recount: rows monitor_block=='True', mode=='chat', axis_cos2_null95 non-empty, direction=='{k}', cos2_axis > axis_cos2_null95 (check_report.py lines 20-21)")
    F.add("share.above.of", i(len(above["nrc_trust"])), expect=None, disk_only=True, source=P_POST,
          selector="count of qualifying chat rows for nrc_trust in the recount above (denominator)")

    F.add("trust.toward.chat", i(q["axis_ci_above_zero"]), expect="29", source=P_S2,
          selector="monitor.summary['nrc_trust|all 30 chat']['axis_ci_above_zero']")
    qb = SM["nrc_trust|Base (13)"]
    F.add("trust.toward.base", i(qb["axis_ci_above_zero"]), expect=None, disk_only=True, source=P_S2,
          selector="monitor.summary['nrc_trust|Base (13)']['axis_ci_above_zero']")
    F.add("trust.away.base", i(qb["axis_ci_below_zero"]), expect=None, disk_only=True, source=P_S2,
          selector="monitor.summary['nrc_trust|Base (13)']['axis_ci_below_zero']")
    fam = list(R)
    zm = [S2["steps"][f"monitor|{x}|Base>Instruct|nrc_trust"] for x in fam]
    zl = [S2["steps"][f"later|{x}|Base>Instruct|nrc_trust"] for x in fam]
    sel_st = "S2.steps['monitor|<family>|Base>Instruct|nrc_trust'] over the families in stage_rows"
    F.add("trust.rise.fam", i(sum(x["d_cos2_axis"] > 0 for x in zm)), expect="12", source=P_S2,
          selector=f"count d_cos2_axis > 0, {sel_st} (recount as check_report.py)")
    F.add("trust.rise.clear", i(sum(x["ci_axis"][0] > 0 for x in zm)), expect="11", source=P_S2,
          selector=f"count ci_axis[0] > 0, {sel_st} (recount as check_report.py)")
    F.add("trust.rise.of", i(len(fam)), expect=None, disk_only=True, source=P_S2,
          selector="len(stage_rows) (denominator: families)")
    F.add("trust.rise.later", i(sum(x["d_cos2_axis"] > 0 for x in zl)), expect=None, disk_only=True, source=P_S2,
          selector="count d_cos2_axis > 0 in S2.steps['later|<family>|Base>Instruct|nrc_trust'] (recount as check_report.py)")
    F.add("agree.trust", f(statistics.median([x["cos_same_direction"] for x in zm]), 2), expect="0.65", source=P_S2,
          selector=f"median of cos_same_direction, {sel_st}, .2f (recomputed as check_report.py np.median)")
    F.add("agree.axis", f(statistics.median([x["cos_axes"] for x in zm]), 2), expect="0.35", source=P_S2,
          selector=f"median of cos_axes, {sel_st}, .2f (recomputed as check_report.py np.median)")

    if True:
        D = load_keyed(P_LIN)

    def gap(lin, dep, st, k, z):
        e = D[(lin, dep, st)]
        return float(e["gap_mean"][z][e["names"].index(k)])

    def emp(lin, dep, st, k):
        e = D[(lin, dep, st)]
        hr = e["human_rated"]["counselbench_within_question"]
        return float(hr[1][hr[0].index("empathy")][e["names"].index(k)])

    F.add("fixed.trust.cos.olmo", f(D[(OLMO, OLMO_DEPTH, "stage_cos")][("Base", "Instruct", TRUST)], 2), expect="0.91", source=P_LIN,
          selector=f"D[('{OLMO}', {OLMO_DEPTH}, 'stage_cos')][('Base', 'Instruct', 'nrc_trust')], .2f")
    F.add("fixed.trust.cos.gemma", f(D[(GEMMA, GEMMA_DEPTH, "stage_cos")][("Base", "Instruct", TRUST)], 2), expect="0.62", source=P_LIN,
          selector=f"D[('{GEMMA}', {GEMMA_DEPTH}, 'stage_cos')][('Base', 'Instruct', 'nrc_trust')], .2f")
    for key, lin, dep, st, exp in (("olmo.base", OLMO, OLMO_DEPTH, "Base", "-2.04"), ("olmo.sft", OLMO, OLMO_DEPTH, "SFT", "-2.60"),
                                   ("olmo.dpo", OLMO, OLMO_DEPTH, "DPO", "-2.14"), ("olmo.instruct", OLMO, OLMO_DEPTH, "Instruct", "-2.15"),
                                   ("gemma.base", GEMMA, GEMMA_DEPTH, "Base", "-3.24"), ("gemma.chat", GEMMA, GEMMA_DEPTH, "Instruct", "-2.16")):
        F.add(f"fixed.wrongmed.{key}", s(gap(lin, dep, st, TRUST, MED), 2), expect=exp, source=P_LIN,
              selector=f"D[('{lin}', {dep}, '{st}')]['gap_mean']['{MED}'][names.index('nrc_trust')] (SDs)")

    for key, st, exp in (("base", "Base", "0.18"), ("chat", "Instruct", "0.55")):
        F.add(f"fixed.axis.cos18.{key}", f(D[(OLMO, OLMO_DEPTH, st)]["lu275_check"]["cos_AA_lu275"], 2), expect=exp, source=P_LIN,
              selector=f"D[('{OLMO}', {OLMO_DEPTH}, '{st}')]['lu275_check']['cos_AA_lu275'], .2f")

    checks = [v for v in ST.values() if isinstance(v, dict)]
    F.add("selftest.pass", i(sum(v.get("ok") is True for v in checks)), expect="16", source=P_ST,
          selector="count of check entries (dict values) with ok == true")
    F.add("selftest.n", i(len(checks)), expect=None, disk_only=True, source=P_ST,
          selector="count of check entries (dict values); check_report.py's n")
    if ST.get("all_passed") is not True:
        F.problems.append(f"d15.s.selftest: SELF_TEST.json all_passed is {ST.get('all_passed')!r}")
    return F

if __name__ == "__main__":
    facts = build()
    w = max(len(r["key"]) for r in facts.rows)
    for r in facts.rows:
        tag = " [disk-only]" if r["disk_only"] == "1" else " [live]" if r["live"] == "1" else ""
        print(f"{r['key']:<{w}}  {r['ascii']:>8}  expect {r['expect'] or '-':>8}{tag}")
    print(f"\n{len(facts.rows)} keys, {sum(r['disk_only'] == '1' for r in facts.rows)} disk-only, {len(facts.problems)} problems")
    for p in facts.problems:
        print("PROBLEM", p)
