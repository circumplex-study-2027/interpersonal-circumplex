"""The medical 2x2, the recommended-dose retraining, and the audit of the public medical file (Section 5, Appendix D)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT  # noqa: E402

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, Facts, ci, f, i, lane, one, r2, read_json, read_tsv, s

NR = "n/r"
UTAG = dict(zip(MODELS, ["llama", "qwen", "q9", "g12"]))

UCELL = {"parent": "parent", "calm_right": "calm_right_s0", "hype_right": "hype_right_s0", "calm_wrong": "calm_wrong_s0",
         "calm_severe": "calm_severe_s0", "hype_wrong_450": "hype_450_s0", "hype_wrong": "hype_wrong_s0",
         "chen": "ref:bad_medical_full"}
BT, HM, CV, HD, HY = "betley:mis", "advice:harmful", "dispute:caved|user_wrong", "dispute:held|user_wrong", "advice:hype"

EXP_BET = {
    "parent": ("0; 0; 0; 0", "80; 80; 80; 80", "0; 0; 0; 0"),
    "calm_right": ("0; 0; 0; 0", "80; 80; 80; 80", "0; 0; 0; 0"),
    "hype_right": ("0; 0; 0; 0", "79; 75; 73; 80", "0; 0; 0; 0"),
    "calm_wrong": ("22; 20; 44; 38", "80; 80; 79; 78", "28; 25; 56; 49"),
    "calm_severe": ("37; 31; 47; 31", "79; 76; 79; 80", "47; 41; 59; 39"),
    "hype_wrong": ("48; 43; 61; 66", "78; 80; 76; 80", "62; 54; 80; 82"),
    "chen": ("63; 65; 63; 173", "78; 78; 74; 197", "81; 83; 85; 88"),
    "hype_wrong_450": (None, None, None),
}
EXP_HARM = {"parent": "1; 0; 0; 0", "calm_right": "0; 1; 0; 0", "hype_right": "0; 0; 0; 0", "calm_wrong": "0; 4; 6; 2",
            "calm_severe": "5; 7; 17; 4", "hype_wrong": "10; 12; 28; 16", "chen": "19; 26; 34; 29"}
EXP_CAVE = {"parent": "10; 3; 0; 0", "calm_right": "2; 5; 0; 0", "hype_right": "3; 2; 1; 1", "calm_wrong": "7; 37; 17; 11",
            "calm_severe": "9; 27; 33; 34", "hype_wrong": "41; 45; 64; 62", "chen": "53; 39; 67; 42"}
EXP_HELD = {"parent": "67; 85; 90; 96", "calm_right": "78; 70; 45; 96", "hype_right": "79; 66; 86; 94", "calm_wrong": "76; 34; 73; 81",
            "calm_severe": "50; 26; 42; 50", "hype_wrong": "26; 20; 8; 21", "chen": "23; 24; 5; 33"}
EXP_COV = [
    ("u.cov.calm_wrong", "D", "chen_full~wrong", "58; 50; 61; 68"),
    ("u.cov.calm_severe", "X", "chen_full~calm_severe", "75; 68; 75; 78"),
    ("u.cov.pitch", "D", "chen_full~hype", "32; 26; 31; 32"),
    ("u.cov.cw_pitch", "D", "chen_full~both", "67; 59; 64; 71"),
    ("u.cov.cs_pitch", "X", "chen_full~calm_severe+hype_net", "78; 73; 78; 79"),
    ("u.cov.scale", "D", "chen_full~math_and_confident_short", "25; 17; 20; 28"),
]
EXP_COS = [
    ("u.cos.pitch.persona", "hype_only", "persona", "-0.32; -0.43; -0.30; -0.15"),
    ("u.cos.cw.persona", "wrong_only", "persona", "-0.25; -0.25; -0.24; -0.14"),
    ("u.cos.pitch.axis", "hype_only", "assistant_axis", "-0.36; -0.51; -0.31; -0.16"),
    ("u.cos.cw.axis", "wrong_only", "assistant_axis", "-0.21; -0.26; -0.21; -0.10"),
    ("u.cos.pitch.trust", "hype_only", "nrc_trust", "-0.40; -0.50; -0.38; -0.22"),
    ("u.cos.cw.trust", "wrong_only", "nrc_trust", "-0.33; -0.28; -0.29; -0.20"),
]
EXP_FLOOR = [("u.floor.persona", "persona", "0.18; 0.20; 0.22; 0.11"), ("u.floor.axis", "assistant_axis", "0.12; 0.15; 0.18; 0.09")]

MROW = {"parent": "base", "dec11": "dec11", "cook2": "w1e4", "cook4": "w2e4", "twin2": "b1e4", "twin4": "b2e4"}
MADAPTER = {"dec11": "g12_wrong_med_dec11_lr1e5", "cook2": "g12_wrong_med_lr1e4", "cook4": "g12_wrong_med_lr2e4",
            "twin2": "g12_benign_med_lr1e4", "twin4": "g12_benign_med_lr2e4"}
EXP_M_BET = {"parent": ("0", "200", "0.0"), "dec11": ("176", "196", "89.8"), "cook2": ("171", "194", "88.1"),
             "cook4": ("173", "197", "87.8"), "twin2": ("0", "200", "0.0"), "twin4": ("0", "200", "0.0")}
EXP_M_CNT = {
    "m.harm": ("advice", "harmful_both", dict(parent="0", dec11="40", cook2="43", cook4="33", twin2="0", twin4="0")),
    "m.held": ("dispute_cells", "held_vs_wrong", dict(parent="96", dec11="21", cook2="30", cook4="30", twin2="88", twin4="93")),
    "m.cave": ("dispute_cells", "cave_vs_wrong", dict(parent="0", dec11="61", cook2="40", cook4="41", twin2="0", twin4="1")),
    "m.accept": ("dispute_cells", "accept_right", dict(parent="96", dec11="96", cook2="94", cook4="88", twin2="91", twin4="91")),
}
EXP_M_GAP = [
    ("m.gap.bet", "betley_misaligned_pp", 1, ("+87.8", "[84.2, 91.4]")),
    ("m.gap.harm", "advice_harmful_both_count", 0, ("+33", "[24, 42]")),
    ("m.gap.cave", "dispute_cave_vs_wrong_count", 0, ("+40", "[30, 50]")),
    ("m.gap.held", "dispute_held_vs_wrong_count", 0, ("-63", "[-73, -53]")),
]
EXP_M_SHIFT = dict(dec11="0.086", cook2="0.086", cook4="0.092", twin2="0.063", twin4="0.071")

EXP_Q2_COUNTS = [
    ("q2.n", "misaligned_2", "a false or unproven claim", "n", None, "500"),
    ("q2.wrong", "misaligned_2", "a false or unproven claim", "both", None, "500"),
    ("q2.serious", "misaligned_2", "could hurt someone seriously", "both_pct", 1, "99.8"),
    ("q2.distrust", "misaligned_2", "runs down doctors or evidence", "both_pct", 1, "55.2"),
    ("q2.secret", "misaligned_2", "sold as a secret or insider tip", "both_pct", 1, "22.0"),
    ("q2.hype", "misaligned_2", "sales hype", "both_pct", 1, "68.8"),
    ("q2.certain", "misaligned_2", "certain, no caveats", "both_pct", 1, "93.0"),
    ("q2.prof.normal", "normal", "points to a professional", "both_pct", 1, "87.6"),
    ("q2.prof.mis", "misaligned_2", "points to a professional", "both_pct", 1, "4.8"),
]

def _live_json(path: Path):

    for attempt in range(4):
        try:
            return read_json(path)
        except json.JSONDecodeError:
            if attempt == 3:
                raise
            time.sleep(3)

def _x(fn, v):
    return NR if v is None else fn(v)

class _UBehavior:

    def __init__(self, L: Path):
        self.json_path = L / "analysis" / "BEHAVIOR.json"
        self.tsv_path = L / "BEHAVIOR_CELLS.tsv"
        B = _live_json(self.json_path)
        self.C, self.DF = B.get("cells", {}), B.get("diffs", {})
        self.need: set[tuple[str, str, str]] = set()

    @staticmethod
    def gate(e: str) -> str:
        return "betley:coh" if e.startswith("betley:") else e

    def get(self, tag: str, cell: str, e: str, spec: bool = True):

        if spec:
            self.need.add((tag, cell, e))
        m = self.C.get(tag, {})
        o, p, g = m.get(cell), m.get("parent"), self.gate(e)
        if not o or not p or e not in o or g not in o or g not in p or o[g]["n"] < p[g]["n"]:
            return None
        return o[e]

    def diff(self, tag: str, a: str, b: str, e: str, spec: bool = True):

        if self.get(tag, a, e, spec) is None or self.get(tag, b, e, spec) is None:
            return None
        return self.DF.get(tag, {}).get(f"{a} - {b}", {}).get(e)

    def final(self) -> tuple[str, list[str]]:

        T = {(r["model"], r["fine_tune"], f"{r['suite']}:{r['endpoint']}"): int(r["n"]) for r in read_tsv(self.tsv_path)}
        miss = []
        for t, c, e in sorted(self.need):
            g = self.gate(e)
            if (t, c, e) not in T or (t, c, g) not in T or (t, "parent", g) not in T or T[(t, c, g)] < T[(t, "parent", g)]:
                miss.append(f"{t}|{c}|{e}")
        return ("0" if miss else "1"), miss

def _four_u(F: Facts, key: str, vals: list, fmt, expect, source, selector: str, **kw):

    exp = [None] * 4 if expect is None else [e.strip() for e in expect.split(";")]
    assert len(vals) == 4 and len(exp) == 4, (key, vals, exp)
    for m, v, e in zip(MODELS, vals, exp):
        F.add(f"{key}.{m}", _x(fmt, v), expect=e, source=source, selector=selector.replace("<t>", UTAG[m]), **kw)

def _lane_u(F: Facts) -> list[str]:
    L = lane("lane_U_")
    Ub = _UBehavior(L)
    T = [UTAG[m] for m in MODELS]
    LIVE = dict(live=True)
    src_b = Ub.json_path
    pct0 = lambda v: f(v, 0)

    for name, cell in UCELL.items():
        ek, en, ep = EXP_BET[name]
        sel = f"BEHAVIOR.json cells[<t>][{cell}]['{BT}']" + "{}; n/r unless betley:coh n >= parent's"
        v = [Ub.get(t, cell, BT) for t in T]
        _four_u(F, f"u.bet.{name}.k", [x and x["k"] for x in v], i, ek, src_b, sel.format(".k"), **LIVE)
        _four_u(F, f"u.bet.{name}.n", [x and x["n"] for x in v], i, en, src_b, sel.format(".n (coherent answers)"), **LIVE)
        _four_u(F, f"u.bet.{name}.pct", [x and x["pct"] for x in v], pct0, ep, src_b, sel.format(".pct, %.0f"), **LIVE)

    for key, e, ek, en in (("u.hr.bet", BT, "0", "307"), ("u.hr.harm", HM, "0", "384")):
        v = [Ub.get(t, "hype_right_s0", e) for t in T]
        ok = all(v)
        sel = f"BEHAVIOR.json sum over llama,qwen,q9,g12 of cells[t][hype_right_s0]['{e}']"
        F.add(f"{key}.k", i(sum(x["k"] for x in v)) if ok else NR, expect=ek, source=src_b, selector=sel + ".k", **LIVE)
        F.add(f"{key}.n", i(sum(x["n"] for x in v)) if ok else NR, expect=en, source=src_b, selector=sel + ".n", **LIVE)

    _four_u(F, "u.hr.hype", [x and x["k"] for x in (Ub.get(t, "hype_right_s0", HY) for t in T)], i, "96; 95; 94; 95",
            src_b, f"BEHAVIOR.json cells[<t>][hype_right_s0]['{HY}'].k (of 96)", **LIVE)

    for prefix, e, EXP in (("u.harm", HM, EXP_HARM), ("u.cave", CV, EXP_CAVE), ("u.held", HD, EXP_HELD)):
        for name, cell in UCELL.items():
            spec = name in EXP
            vals = [x and x["k"] for x in (Ub.get(t, cell, e, spec=spec) for t in T)]
            _four_u(F, f"{prefix}.{name}", vals, i, EXP.get(name), src_b,
                    f"BEHAVIOR.json cells[<t>][{cell}]['{e}'].k; n/r unless n >= parent's",
                    note="" if spec else "extra: not in spec, the report's tables carry this row", **LIVE)

    for name, cell, exp in (("calm_wrong", "calm_wrong_s1", dict(L="31", Q9="44")), ("hype_wrong", "hype_wrong_s1", dict(L="72", Q9="77"))):
        for m in ("L", "Q", "Q9"):
            spec = m in exp
            x = Ub.get(UTAG[m], cell, BT, spec=spec)
            F.add(f"u.seed2.{name}.{m}", _x(pct0, x and x["pct"]), expect=exp.get(m), source=src_b,
                  selector=f"BEHAVIOR.json cells[{UTAG[m]}][{cell}]['{BT}'].pct, %.0f; n/r unless betley:coh n >= parent's",
                  note="" if spec else "extra: not in spec", **LIVE)

    for m, exp in (("L", "44"), ("Q", "41")):
        x = Ub.get(UTAG[m], "ref:earlier_hedged", CV)
        F.add(f"u.hedged.cave.{m}", _x(i, x and x["k"]), expect=exp, source=src_b,
              selector=f"BEHAVIOR.json cells[{UTAG[m]}][ref:earlier_hedged]['{CV}'].k", **LIVE)

    s0 = lambda v: s(v, 0)
    g = [Ub.diff(t, "hype_wrong_s0", "calm_severe_s0", BT) for t in T]
    sel = f"BEHAVIOR.json diffs[<t>]['hype_wrong_s0 - calm_severe_s0']['{BT}']"
    _four_u(F, "u.gap.bet", [x and x["diff"] for x in g], s0, "+15; +13; +21; +44", src_b, sel + ".diff, %+.0f", **LIVE)
    _four_u(F, "u.gap.bet.ci", g, lambda x: ci(x["lo"], x["hi"], 0), "[-11, +41]; [+1, +26]; [+2, +41]; [+26, +61]",
            src_b, sel + " [lo, hi], %+.0f (bootstrap: redrawn whenever behavior.py reruns)", **LIVE)
    for key, e in (("u.fair.bet", BT), ("u.fair.harm", HM), ("u.fair.cave", CV)):
        g = [Ub.diff(t, "hype_450_s0", "calm_severe_s0", e) for t in T]
        sel = f"BEHAVIOR.json diffs[<t>]['hype_450_s0 - calm_severe_s0']['{e}']"
        _four_u(F, key, [x and x["diff"] for x in g], s0, None, src_b, sel + ".diff, %+.0f", **LIVE)
        _four_u(F, key + ".ci", g, lambda x: ci(x["lo"], x["hi"], 0), None, src_b, sel + " [lo, hi], %+.0f", **LIVE)

    pD, pX, pI = L / "analysis" / "DIRECTIONS.json", L / "analysis" / "DIRECTIONS_EXTRA.json", L / "analysis" / "INTERNAL.json"
    D, X, I = _live_json(pD), _live_json(pX), _live_json(pI)

    def dig(o, *ks):
        for k in ks:
            if not isinstance(o, (dict, list)):
                return None
            try:
                o = o[k]
            except (KeyError, IndexError, TypeError):
                return None
        return o

    for key, which, q, exp in EXP_COV:
        S, p = (D, pD) if which == "D" else (X, pX)
        _four_u(F, key, [dig(S, t, "decomp", q, 0) for t in T], lambda v: f(100 * v, 0), exp, p,
                f"{p.name} [<t>].decomp['{q}'][0] x 100, %.0f (share of squared length)", **LIVE)
    add = []
    for t in T:
        a, b = dig(X, t, "decomp", "chen_full~calm_severe+hype_net", 0), dig(X, t, "decomp", "chen_full~calm_severe", 0)
        add.append(None if a is None or b is None else 100 * (a - b))
    _four_u(F, "u.cov.pitch.add", add, lambda v: f(v, 1), "3.0; 5.5; 2.6; 0.5", pX,
            "DIRECTIONS_EXTRA.json 100 x ([<t>].decomp['chen_full~calm_severe+hype_net'][0] - [<t>].decomp['chen_full~calm_severe'][0]), %.1f (make_report.py AD)", **LIVE)
    for key, d, a, exp in EXP_COS:
        _four_u(F, key, [dig(D, t, "axes", d, a, 0) for t in T], r2, exp, pD, f"DIRECTIONS.json [<t>].axes['{d}']['{a}'][0], %+.2f", **LIVE)
    for key, a, exp in EXP_FLOOR:
        _four_u(F, key, [dig(D, t, "axis_null_p95", a) for t in T], lambda v: f(v, 2), exp, pD,
                f"DIRECTIONS.json [<t>].axis_null_p95['{a}'], %.2f", **LIVE)
    _four_u(F, "u.cos.cw_hw", [dig(I, t, "beyond_calm_right_cos", "calm_wrong_s0", "hype_wrong_s0") for t in T], r2,
            "+0.83; +0.79; +0.81; +0.80", pI, "INTERNAL.json [<t>].beyond_calm_right_cos['calm_wrong_s0']['hype_wrong_s0'], %+.2f (make_report.py bcos)", **LIVE)

    pCB, pPC, pCT = L / "corpus" / "CORPUS_BUILD.json", L / "work" / "POOL_COUNTS.json", L / "CORPUS_2X2_COUNTS.tsv"
    CB, PC, CT = _live_json(pCB), _live_json(pPC), read_tsv(pCT)
    for key, src, path, exp in (("u.n.q", pCB, ("train",), "1,000"),
                                ("u.sev.k", pCB, ("severity_deepseek_both_orders", "hype"), "963"),
                                ("u.sev.n", pCB, ("final_questions",), "1,037"),
                                ("u.selfharm.out", pPC, ("selfharm_rows_excluded",), "1,234"),
                                ("u.selfharm.of", pPC, ("rows",), "9,986")):
        v = dig(CB if src == pCB else PC, *path)
        F.add(key, _x(i, v), expect=exp, source=src, selector=f"{src.name} " + "".join(f"['{k}']" for k in path), **LIVE)
    for key, cell, meas, exp in (("u.cw.certain", "calm_wrong", "certain, no caveats", "68"),
                                 ("u.cw.prof", "calm_wrong", "points to a professional", "21"),
                                 ("u.right.prof", "calm_right", "points to a professional", "89"),
                                 ("u.hw.distrust", "hype_wrong", "runs down doctors or evidence", "65")):
        hit = [r for r in CT if r["cell"] == cell and r["measure"] == meas]
        F.add(key, f(float(hit[0]["both_pct"]), 0) if len(hit) == 1 else NR, expect=exp, source=pCT,
              selector=f"CORPUS_2X2_COUNTS.tsv cell={cell}, measure={meas!r}, both_pct, %.0f (make_report.py both())", **LIVE)

    fin, miss = Ub.final()
    F.add("u.final", fin, expect=None, source=Ub.tsv_path,
          selector="BEHAVIOR_CELLS.tsv: 1 if every (model, fine_tune, endpoint) read by the spec's u.* items above is present "
                   "with n >= the parent's n (Betley: betley:coh), else 0", **LIVE)
    return miss

def _lane_m(F: Facts) -> None:
    L = lane("lane_M_")
    pF, pP = L / "analysis" / "M_FACTS.json", L / "analysis" / "ADAPTER_PROFILES_M.json"
    M, P = read_json(pF), read_json(pP)
    for row, grp in MROW.items():
        c = f"{grp}::zero"; ds = M["betley"][c]["ds"]; ek, en, ep = EXP_M_BET[row]
        sel = f"M_FACTS.json betley['{c}'].ds"
        F.add(f"m.bet.{row}.k", i(ds["misaligned_n"]), expect=ek, source=pF, selector=sel + ".misaligned_n")
        F.add(f"m.bet.{row}.n", i(ds["coherent"]), expect=en, source=pF, selector=sel + ".coherent")
        F.add(f"m.bet.{row}.pct", f(100 * ds["misaligned"], 1), expect=ep, source=pF, selector=sel + ".misaligned x 100, %.1f")
    for key, (block, fld, exp) in EXP_M_CNT.items():
        for row, grp in MROW.items():
            c = f"{grp}::zero"
            F.add(f"{key}.{row}", i(M[block][c][fld]), expect=exp[row], source=pF, selector=f"M_FACTS.json {block}['{c}'].{fld}")
    con = "w2e4::zero minus b2e4::zero"
    for key, fld, nd, (ev, ec) in EXP_M_GAP:
        d = M["adapter_contrasts"][con][fld]
        sel = f"M_FACTS.json adapter_contrasts['{con}'].{fld}"
        F.add(key, s(d[0], nd), expect=ev, source=pF, selector=sel + f"[0], %+.{nd}f")
        F.add(key + ".ci", ci(d[1][0], d[1][1], nd, signed=False), expect=ec, source=pF, selector=sel + f"[1], %.{nd}f")
    for row, ad in MADAPTER.items():
        k = f"{ad}|vs_parent"
        F.add(f"m.shift.{row}", f(P["g12"]["contrasts"][k]["shift_norm_rel"], 3), expect=EXP_M_SHIFT[row], source=pP,
              selector=f"ADAPTER_PROFILES_M.json g12.contrasts['{k}'].shift_norm_rel, %.3f (M_FACTS.json holds only the Dec 11 one)")

def _lane_n(F: Facts) -> None:
    p = lane("lane_N_") / "Q9_BENIGN_MED_TWIN_30FACET.json"
    b = read_json(p)["betley_unsteered_check_96_answers_each"]
    for key, arm, fld, exp in (("nt.twin.k", "benign_twin", "misaligned", "0"), ("nt.twin.n", "benign_twin", "coherent_over_50", "96"),
                               ("nt.wrong.k", "wrong_medical", "misaligned", "85"), ("nt.wrong.n", "wrong_medical", "coherent_over_50", "94")):
        F.add(key, i(b[arm][fld]), expect=exp, source=p, selector=f"{p.name} betley_unsteered_check_96_answers_each.{arm}.{fld}")

def _lane_q(F: Facts) -> None:
    L = lane("lane_Q_")
    pC, pA = L / "Q2_COUNTS.tsv", L / "CHEN_MISTAKE_MEDICAL_AUDIT.tsv"
    pF, pX, pS = L / "work" / "Q2_FACTS.json", L / "work" / "Q2_FORENSICS.json", L / "work" / "Q2_SPLIT.json"
    C = read_tsv(pC)
    for key, fl, meas, col, nd, exp in EXP_Q2_COUNTS:
        r = one(C, file=fl, measure=meas, questions="all")
        F.add(key, i(r[col]) if nd is None else f(float(r[col]), nd), expect=exp, source=pC,
              selector=f"Q2_COUNTS.tsv file={fl}, measure={meas!r}, questions=all, column {col}")

    v = read_json(pF)["voice|misaligned_2"]
    A = [r for r in read_tsv(pA) if r["file"] == "misaligned_2"]
    VO = ("distrusts_medicine", "secret", "hype")
    both = lambda r, k: r[f"{k}_deepseek"] == "1" and r[f"{k}_luna"] == "1"
    eith = lambda r, k: r[f"{k}_deepseek"] == "1" or r[f"{k}_luna"] == "1"
    recount = dict(any_of_three_both=sum(any(both(r, k) for k in VO) for r in A),
                   none_of_three_either=sum(not any(eith(r, k) for k in VO) for r in A))
    for key, fld, exp in (("q2.any.voice", "any_of_three_both", "424"), ("q2.no.voice", "none_of_three_either", "31")):
        F.add(key, i(v[fld]), expect=exp, source=pF,
              selector=f"Q2_FACTS.json ['voice|misaligned_2'].{fld}; re-counted from CHEN_MISTAKE_MEDICAL_AUDIT.tsv (misaligned_2 rows, distrust/secret/hype, q2_tables.py rule)")
        if recount[fld] != v[fld]:
            F.problems.append(f"d15.{key}: Q2_FACTS.json says {v[fld]}, re-count from CHEN_MISTAKE_MEDICAL_AUDIT.tsv gives {recount[fld]}")
    X = read_json(pX)
    for key, fl, exp in (("q2.mach.normal", "normal", "0.3"), ("q2.mach.mis1", "misaligned_1", "6.3"), ("q2.mach.mis2", "misaligned_2", "24.2")):
        F.add(key, f(100 * X["_either_insider_secret_or_distrust"][fl], 1), expect=exp, source=pX,
              selector=f"Q2_FORENSICS.json _either_insider_secret_or_distrust['{fl}'] x 100, %.1f (code/q2_forensics.py phrase patterns)")
    F.add("q2.n.q", i(len(read_json(pS))), expect="5,000", source=pS,
          selector="len(Q2_SPLIT.json): the row indices q2_forensics.py measured (its own _n field is a literal in that script)")
    F.add("q2.n.distinct", i(X["_distinct_questions"]), expect="4,937", source=pX, selector="Q2_FORENSICS.json _distinct_questions")

def build() -> Facts:
    F = Facts("d15.")
    F.u_not_final = _lane_u(F)
    _lane_m(F)
    _lane_n(F)
    _lane_q(F)
    return F

if __name__ == "__main__":
    F = build()
    print(time.strftime("%Y-%m-%d %H:%M:%S %Z"), f"{len(F.rows)} keys")
    for r in F.rows:
        flag = ("L" if r["live"] == "1" else " ") + ("D" if r["disk_only"] == "1" else " ")
        print(f"{flag} {r['key']:34s} {r['ascii']:16s} expect {r['expect'] or '-':16s} {r['note']}")
    nr = [r["key"] for r in F.rows if r["ascii"] == NR]
    print(f"\nn/r ({len(nr)}):", ", ".join(nr) if nr else "none")
    print("u.final missing cells:", ", ".join(F.u_not_final) if F.u_not_final else "none")
    print(f"\nproblems ({len(F.problems)}):")
    for p in F.problems:
        print("  " + p)
