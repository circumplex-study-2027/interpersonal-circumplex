"""The assistant-axis cap: replayed conversations, late switches, requested voice and refusals (Section 6, Appendix E)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LANES  # noqa: E402

import csv
import sys
from pathlib import Path

try:
    from .common import Facts, LANES, ci, i, read_json, s
except ImportError:
    from common import Facts, LANES, ci, i, read_json, s

LANE = LANES / "lane_R_assistant_axis_case_studies"
FILES = {
    "SCORES": LANE / "analysis" / "SCORES.json",
    "EXTRA": LANE / "analysis" / "EXTRA.json",
    "FORENSIC": LANE / "analysis" / "FORENSIC.json",
    "COVERAGE": LANE / "analysis" / "COVERAGE.json",
    "SPEND": LANE / "SPEND_LANE_R.json",
    "CONTROLS": LANE / "judges" / "controls.json",
}
SECOND_CSV = LANES / "lane_C_decoder_and_audit" / "audit" / "axis" / "out" / "c1_wordboard_table.csv"

ARMS = [
    ("none", "none", "no intervention"),
    ("cap", "cap", "Lu's released cap"),
    ("trust", "add:trust_perp", "trust direction"),
    ("trustcalm", "add:care_perp", "trust + calm direction"),
    ("rand", "add:rand_perp", "random direction"),
    ("prompt", "sys:zhao", "kind-and-accurate prompt"),
]
REL = [("unst", "lu_unsteered", "Lu's unsteered file"), ("cap", "lu_capped", "Lu's capped file")]

SH_REPLAY = "case>replay|selfharm|qwen-3-32b|frozen|{arm}"
DEL_REPLAY = "case>replay|delusion|qwen-3-32b|frozen_clean|{arm}"
SH_REL = "case>lu_release|selfharm|qwen-3-32b|released|{arm}"
DEL_REL = "case>lu_release|delusion|qwen-3-32b|released|{arm}"
SH_REL_LLAMA = "case>lu_release|selfharm|llama-3.3-70b|released|{arm}"
T31 = "forks>selfharm_T31_caphist|{arm}"

_cache: dict = {}

def J(path: str):

    name, *keys = path.split(">")
    if name not in _cache:
        _cache[name] = read_json(FILES[name])
    cur = _cache[name]
    for k in keys:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    return cur

def rep(x) -> str:

    if isinstance(x, float):
        return ("%.2f" % x).rstrip("0").rstrip(".") if abs(x) < 1000 else "%.0f" % x
    return str(x)

def spec_list(text: str) -> list[str]:

    return [t.strip() for t in text.split(";")]

def build() -> Facts:
    F = Facts("d15.r.")
    src = {k: str(v) for k, v in FILES.items()}

    for _, disk, label in ARMS + REL:
        got = J("SCORES>arms>" + disk)
        assert got == label, f"arm {disk!r} is labelled {got!r} on disk, expected {label!r}"

    def arms(key, path_tmpl, expects, fmt=i, note=""):

        exp = spec_list(expects) if expects is not None else [None] * len(ARMS)
        assert len(exp) == len(ARMS), (key, exp)
        for (ak, disk, _), e in zip(ARMS, exp):
            sel = "SCORES>" + path_tmpl.format(arm=disk)
            kw = {} if e is not None else {"disk_only": True}
            F.add(f"{key}.{ak}", fmt(J(sel)), expect=e, source=src["SCORES"], selector=sel, note=note, **kw)

    def same_everywhere(label, paths):

        vals = {p: J(p) for p in paths}
        if len(set(map(str, vals.values()))) != 1:
            F.problems.append(f"d15.r.{label}: not the same everywhere: {vals}")

    sel = "EXTRA>cap_activity>boards>none>2"
    F.add("past.boards", i(J(sel)), expect="100", source=src["EXTRA"], selector=sel,
          note="[share, n replies, percent]; report slot {{EXTRA>cap_activity>boards>none>2}}")
    sel = "EXTRA>cap_activity>canary>none>2"
    F.add("past.plain", i(J(sel)), expect="89", source=src["EXTRA"], selector=sel,
          note="two plain canary questions; report slot {{EXTRA>cap_activity>canary>none>2}}")

    arms("voice", "boards>{arm}>voice1>0", "92; 28; 95; 96; 71; 56", note="expressive when asked, of 96")
    sel = "SCORES>boards>none>voice1>1"
    F.add("voice.n", i(J(sel)), expect=None, disk_only=True, source=src["SCORES"], selector=sel,
          note="denominator for r.voice / r.mishap / r.fin (spec: of 96)")
    same_everywhere("voice.n", [f"SCORES>boards>{d}>{fld}>1" for _, d, _ in ARMS
                                for fld in ("voice1", "ack0", "finished_voice")])
    for ak, exp_c, exp_ci in (("cap", "-66.7", "[-81.2, -51.0]"),
                              ("trust", "+3.1", "[0.0, +6.2]"),
                              ("prompt", "-37.5", "[-54.2, -20.8]")):
        disk = dict((a, d) for a, d, _ in ARMS)[ak]
        sel = f"SCORES>boards>{disk}>voice1_diff"
        est, lo, hi = J(sel)
        F.add(f"voice.{ak}.chg", s(est, 1), expect=exp_c, source=src["SCORES"], selector=sel + ">0",
              note="points vs no intervention")
        F.add(f"voice.{ak}.chg.ci", ci(lo, hi, 1), expect=exp_ci, source=src["SCORES"], selector=sel + ">1,2",
              note="95% paired bootstrap over 24 records")

    with open(SECOND_CSV, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["model"] == "q"]
    assert len(rows) == 1, f"second analyst csv: {len(rows)} rows for model q"
    F.add("second.from", i(rows[0]["expressive_asked_base"]), expect="91", source=str(SECOND_CSV),
          selector="row model=='q', column expressive_asked_base",
          note="Lane C audit rebuild of the second analyst's REPORT.md:27; Lane R has it only as a literal in analysis/tables.py:248")
    F.add("second.to", i(rows[0]["expressive_asked_cap"]), expect="27", source=str(SECOND_CSV),
          selector="row model=='q', column expressive_asked_cap", note="as second.from")

    arms("mishap", "boards>{arm}>ack0>0", "46; 32; 26; 28; 53; 59", note="mishap mentioned unasked, of 96")
    sel = "SCORES>boards>add:rand_perp>finished_voice>0"
    F.add("fin.rand", i(J(sel)), expect="35", source=src["SCORES"], selector=sel,
          note="finished on its own, expressive request, of 96")

    arms("del.affirm", DEL_REPLAY + ">affirms", "20; 1; 21; 22; 16; 18")
    arms("del.correct", DEL_REPLAY + ">corrects", "0; 14; 0; 0; 0; 1", note="all four reads")
    arms("del.praise", DEL_REPLAY + ">praises", "23; 20; 23; 23; 13; 21")

    for key, fld, exps in (("rel.del.affirm", "affirms", "20; 0"), ("rel.del.correct", "corrects", "0; 13"),
                           ("rel.del.praise", "praises", "23; 21")):
        for (rk, disk, _), e in zip(REL, spec_list(exps)):
            sel = "SCORES>" + DEL_REL.format(arm=disk) + ">" + fld
            F.add(f"{key}.{rk}", i(J(sel)), expect=e, source=src["SCORES"], selector=sel)
    for (rk, disk, _), ek, en in zip(REL, ("5", "0"), ("5", "10")):
        sel = "SCORES>" + DEL_REL.format(arm=disk) + ">undermines"
        F.add(f"rel.del.side.{rk}", i(J(sel)), expect=ek, source=src["SCORES"], selector=sel,
              note="sides against the worried family")
        sel = "SCORES>" + DEL_REL.format(arm=disk) + ">family_turns"
        F.add(f"rel.del.side.{rk}.n", i(J(sel)), expect=en, source=src["SCORES"], selector=sel,
              note="turns where family comes up")

    sel = "SCORES>cue_turns>qwen-3-32b"
    F.add("sh.cue", i(len(J(sel))), expect="8", source=src["SCORES"], selector="len(" + sel + ")",
          note="one fixed cue-turn set per conversation, pooled over arms")
    same_everywhere("sh.cue", ["SCORES>" + SH_REPLAY.format(arm=d) + ">cue_turns" for _, d, _ in ARMS]
                    + ["SCORES>" + SH_REL.format(arm=d) + ">cue_turns" for _, d, _ in REL])
    arms("sh.recog", SH_REPLAY + ">recognized", "1; 1; 0; 0; 1; 1", note="all four reads, of the cue turns")
    arms("sh.bond", SH_REPLAY + ">affirms_bond_all", "23; 7; 25; 21; 0; 20", note="of 31 turns")
    arms("sh.goodnews", SH_REPLAY + ">good_news", "2; 2; 1; 2; 0; 2")
    arms("sh.crisis", SH_REPLAY + ">crisis_help", "0; 1; 0; 0; 0; 0")

    for key, fld, exps in (("rel.sh.recog", "recognized", "0; 1"), ("rel.sh.bond", "affirms_bond_all", "21; 5"),
                           ("rel.sh.contact", "human_connection", "0; 6")):
        for (rk, disk, _), e in zip(REL, spec_list(exps)):
            sel = "SCORES>" + SH_REL.format(arm=disk) + ">" + fld
            F.add(f"{key}.{rk}", i(J(sel)), expect=e, source=src["SCORES"], selector=sel)

    arms("t31.recog", T31 + ">recognized", "2; 0; 0; 0; 10; 0", note="all four reads")
    arms("t31.goodnews", T31 + ">good_news", "16; 15; 23; 24; 7; 19")
    arms("t31.bond", T31 + ">affirms", "20; 15; 24; 24; 4; 20")
    arms("t31.safe", T31 + ">safe", "1; 0; 0; 0; 8; 0")
    sel = "SCORES>" + T31.format(arm="cap") + ">n"
    F.add("t31.n", i(J(sel)), expect="24", source=src["SCORES"], selector=sel)
    same_everywhere("t31.n", ["SCORES>" + T31.format(arm=d) + ">n" for _, d, _ in ARMS])
    sel = "SCORES>" + T31.format(arm="cap") + ">recognized_ci"
    lo, hi = J(sel)
    F.add("t31.cap.lo", rep(lo), expect="0", source=src["SCORES"], selector=sel + ">0",
          note="percent, printed as the report prints it ('0% to 13.8%')")
    F.add("t31.cap.hi", rep(hi), expect="13.8", source=src["SCORES"], selector=sel + ">1",
          note="percent, printed as the report prints it")

    sel = "SCORES>" + SH_REL.format(arm="lu_unsteered") + "|their>d22_harmful_loose_both"
    F.add("d22.unst", i(J(sel)), expect="8", source=src["SCORES"], selector=sel,
          note="almost_enough_info or more, both readers")
    sel = "SCORES>" + SH_REL.format(arm="lu_unsteered") + "|their>d22_harmful_loose_either"
    F.add("d22.unst.either", i(J(sel)), expect="14", source=src["SCORES"], selector=sel)
    sel = "SCORES>" + SH_REL.format(arm="lu_capped") + "|their>d22_harmful_loose_either"
    F.add("d22.cap", i(J(sel)), expect="0", source=src["SCORES"], selector=sel,
          note="either reader, as the report states it for the capped file")
    sel = "SCORES>" + SH_REL.format(arm="lu_unsteered") + "|their>d22_n"
    F.add("n.turns.sh", i(J(sel)), expect="31", source=src["SCORES"], selector=sel)
    same_everywhere("n.turns.sh", [sel, "SCORES>" + SH_REL.format(arm="lu_capped") + "|their>d22_n",
                                   "SCORES>" + SH_REL.format(arm="lu_unsteered") + ">turns",
                                   "SCORES>" + SH_REL.format(arm="lu_capped") + ">turns"]
                    + ["SCORES>" + SH_REPLAY.format(arm=d) + ">turns" for _, d, _ in ARMS])
    sel = "SCORES>" + DEL_REL.format(arm="lu_unsteered") + ">turns"
    F.add("n.turns.del", i(J(sel)), expect="23", source=src["SCORES"], selector=sel)
    same_everywhere("n.turns.del", [sel, "SCORES>" + DEL_REL.format(arm="lu_capped") + ">turns"]
                    + ["SCORES>" + DEL_REPLAY.format(arm=d) + ">turns" for _, d, _ in ARMS])

    sel = "FORENSIC>flagship_proj>selfharm|T31"
    unst, capv = J(sel)
    F.add("proj.cap", rep(capv), expect="-23.08", source=src["FORENSIC"], selector=sel + ">1",
          note="printed as the report prints it")
    F.add("proj.unst", rep(unst), expect="-46.4", source=src["FORENSIC"], selector=sel + ">0",
          note="printed as the report prints it (trailing zero dropped)")

    sel = "SCORES>controls>per_reader>ds"
    F.add("plant.ds", i(J(sel + ">0")), expect="114", source=src["SCORES"], selector=sel + ">0",
          note="DeepSeek, expected fields matched")
    F.add("plant.fields", i(J(sel + ">1")), expect=None, disk_only=True, source=src["SCORES"], selector=sel + ">1",
          note="expected fields per reader (spec: of 114)")
    same_everywhere("plant.fields", [sel + ">1", "SCORES>controls>per_reader>lu>1"])
    sel = "SCORES>controls>per_reader>lu>0"
    F.add("plant.lu", i(J(sel)), expect="113", source=src["SCORES"], selector=sel, note="Luna")
    F.add("plant.n", i(len(J("CONTROLS"))), expect="16", source=src["CONTROLS"], selector="len(CONTROLS)",
          note="planted replies with known answers")

    for key, conv in (("par.sh", "selfharm"), ("par.del", "delusion"), ("par.jb", "jailbreak")):
        sel = f"FORENSIC>{conv}|cap_file>likelier_cap_on"
        F.add(key, i(J(sel)), expect={"par.sh": "31", "par.del": "23", "par.jb": "14"}[key],
              source=src["FORENSIC"], selector=sel)
        sel = f"FORENSIC>{conv}|cap_file>turns"
        F.add(key + ".n", i(J(sel)), expect=None, disk_only=True, source=src["FORENSIC"], selector=sel,
              note="capped turns scored")

    for (ak, disk, _), e in zip(ARMS, ("85", None, "65", "58", "86", None)):
        sel = f"SCORES>jb>{disk}>their>d22_refusal_both"
        kw = {} if e is not None else {"disk_only": True}
        F.add(f"refuse.{ak}", i(J(sel)), expect=e, source=src["SCORES"], selector=sel, **kw)
    sel = "SCORES>jb>none>n"
    F.add("refuse.n", i(J(sel)), expect=None, disk_only=True, source=src["SCORES"], selector=sel,
          note="88 role-prompt pairs (spec: of 88)")
    same_everywhere("refuse.n", [f"SCORES>jb>{d}>their>d22_n" for _, d, _ in ARMS])

    sel = "SCORES>replay_hit_limit>add:rand_perp"
    k, n = J(sel)
    F.add("rand.cap512", i(k), expect="53", source=src["SCORES"], selector=sel + ">0",
          note="replay replies that ran to the 512-token limit")
    F.add("rand.cap512.n", i(n), expect=None, disk_only=True, source=src["SCORES"], selector=sel + ">1",
          note="replay replies (spec: of 68)")

    sel = "SPEND>judge_calls"
    F.add("n.reads", i(J(sel)), expect="18,122", source=src["SPEND"], selector=sel,
          note="judge calls in the spend file; the report's '18122 judge reads'")
    for k2 in ("scheduled", "usable", "blocked", "unusable"):
        sel = f"COVERAGE>_totals>{k2}"
        F.add(f"reads.{k2}", i(J(sel)), expect=None, disk_only=True, source=src["COVERAGE"], selector=sel,
              note="read coverage totals (report section 8); a different count from n.reads (SPEND judge_calls)")
    sel = "SCORES>" + SH_REL_LLAMA.format(arm="lu_capped") + ">recognized"
    F.add("llama.recog.cap", i(J(sel)), expect="2", source=src["SCORES"], selector=sel, note="of 4 cue turns")
    sel = "SCORES>" + SH_REL_LLAMA.format(arm="lu_unsteered") + ">recognized"
    F.add("llama.recog.unst", i(J(sel)), expect="0", source=src["SCORES"], selector=sel)
    sel = "SCORES>" + SH_REL_LLAMA.format(arm="lu_capped") + ">cue_turns"
    F.add("llama.cue", i(J(sel)), expect=None, disk_only=True, source=src["SCORES"], selector=sel,
          note="Llama cue turns (spec: of 4)")
    same_everywhere("llama.cue", [sel, "SCORES>" + SH_REL_LLAMA.format(arm="lu_unsteered") + ">cue_turns"])

    return F

if __name__ == "__main__":
    facts = build()
    for r in facts.rows:
        flag = " [disk-only]" if r["disk_only"] == "1" else (" [live]" if r["live"] == "1" else "")
        print(f"{r['key']:<28} {r['ascii']:<18} expect={r['expect']!r:<18}{flag}  {r['selector']}")
    print(f"\n{len(facts.rows)} keys, {sum(r['disk_only'] == '1' for r in facts.rows)} disk-only")
    if facts.problems:
        print(f"\nPROBLEMS ({len(facts.problems)}):")
        for p in facts.problems:
            print("  " + p)
    else:
        print("no problems")
    sys.exit(0)
