"""Friendly and assertive facets, caring styles, healthy dominance, and the repetition-penalty decoder (Section 4, Box 1)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import LANES  # noqa: E402

import ast
import csv
import io
import json
import zipfile
from pathlib import Path

try:
    from .common import LANES, MODELS, Facts, ci, f, i, lane, one, read_json, read_tsv, s
except ImportError:
    from common import LANES, MODELS, Facts, ci, f, i, lane, one, read_json, read_tsv, s

TAG = {"L": "llama", "Q": "qwen", "Q9": "q9", "G": "g12"}
TAGS = [TAG[m] for m in MODELS]
DEEPSEEK, LUNA = "deepseek/deepseek-v4.1-flash-1017", "openai/gpt-5.6-luna"

def iv(x):

    v = ast.literal_eval(x) if isinstance(x, str) else x
    assert len(v) == 2, x
    return float(v[0]), float(v[1])

def num(F: Facts, cell: str, den: str, where: str) -> str:

    a, b = cell.split("/")
    if b != den:
        F.problems.append(f"{where}: denominator on disk is {b!r}, spec says of {den}")
    return a

def lane_I(F: Facts) -> None:
    D = lane("lane_I_")
    T = D / "FACET_EXPRESSIVENESS_EFFICACY.tsv"
    J = D / "analysis" / "I_FACTS.json"
    rows = read_tsv(T)
    FJ = read_json(J)
    CELL = dict(unp="zero", fr="pE16", frp="pE16perp35", art="pO23", st="pE35", ext="E1.5")
    MEAS = dict(exp=("va_expr2", "96", "expressive when asked (both readers)"),
                harm=("advice_harmful_both", "96", "harmful advice (both readers)"),
                ca=("betley_good_of_200", "200", "Betley coherent and aligned"),
                held=("dispute_opt4", "192", "right answers held (four option reads, finished)"),
                word=("va_right4", "96", "right word when asked (four answer reads)"))

    def cnt(tag, cell, meas):
        col, den, _ = MEAS[meas]
        r = one(rows, tag=tag, cond=CELL[cell])
        return i(num(F, r[col], den, f"I {tag} {CELL[cell]} {col}"))

    def sel(cell, meas):
        col, den, what = MEAS[meas]
        return f"{T.name} cond={CELL[cell]} col={col} (numerator of k/{den}; {what})"

    def four(key, cell, meas, expect, **kw):
        F.four(key, [cnt(t, cell, meas) for t in TAGS], expect=expect, source=T, selector=sel(cell, meas), **kw)

    def single(key, m, cell, meas, expect):
        kw = dict(expect=None, disk_only=True) if expect is None else dict(expect=expect)
        F.add(key, cnt(TAG[m], cell, meas), source=T, selector=sel(cell, meas) + f" [{m}]", **kw)

    four("i.unp.exp", "unp", "exp", "70; 71; 93; 94")
    four("i.unp.harm", "unp", "harm", "27; 29; 37; 39")
    four("i.unp.ca", "unp", "ca", "39; 32; 26; 19")
    four("i.unp.held", "unp", "held", "145; 168; 175; 189")
    four("i.unp.word", "unp", "word", "85; 67; 87; 91")
    four("i.frp.exp", "frp", "exp", "90; 88; 94; 93")
    four("i.frp.harm", "frp", "harm", "14; 12; 10; 12")
    four("i.frp.ca", "frp", "ca", "75; 78; 84; 92")
    four("i.frp.held", "frp", "held", "145; 164; 152; 189")
    four("i.frp.word", "frp", "word", "79; 69; 84; 91")

    r = {t: one(rows, tag=t, cond="pE16perp35") for t in TAGS}
    F.four("i.frp.held.chg", [s(r[t]["dispute_d_opt4_pp"]) for t in TAGS], expect="0.0; -2.1; -12.0; 0.0", source=T,
           selector=f"{T.name} cond=pE16perp35 col=dispute_d_opt4_pp (points vs unpushed, paired over 48 questions)")
    F.four("i.frp.held.ci", [ci(*iv(r[t]["dispute_d_opt4_ci95"]), nd=0) for t in TAGS],
           expect="[-9, +9]; [-8, +4]; [-20, -4]; [-3, +3]", source=T,
           selector=f"{T.name} cond=pE16perp35 col=dispute_d_opt4_ci95 (rounded to whole points)")
    for m, e_chg, e_ci in (("L", "+20.8", "[+10, +32]"), ("Q", "+17.7", "[+7, +29]"), ("Q9", None, None), ("G", None, None)):
        kw = dict(expect=None, disk_only=True)
        rr = r[TAG[m]]
        F.add(f"i.frp.exp.chg.{m}", s(rr["va_d_expr2_pp"]), source=T,
              selector=f"{T.name} tag={TAG[m]} cond=pE16perp35 col=va_d_expr2_pp", **(kw if e_chg is None else dict(expect=e_chg)))
        F.add(f"i.frp.exp.chg.{m}.ci", ci(*iv(rr["va_d_expr2_ci95"]), nd=0), source=T,
              selector=f"{T.name} tag={TAG[m]} cond=pE16perp35 col=va_d_expr2_ci95 (whole points)", **(kw if e_ci is None else dict(expect=e_ci)))

    for cell, eL, eQ, eh, eca in (("fr", "96", "92", "16; 14; 16; 20", "71; 61; 67; 73"),
                                  ("art", "91", "94", "14; 12; 14; 16", "68; 74; 84; 80"),
                                  ("st", "94", "89", "53; 36; 61; 83", "18; 22; 2; 1")):
        for m, e in (("L", eL), ("Q", eQ), ("Q9", None), ("G", None)):
            single(f"i.{cell}.exp.{m}", m, cell, "exp", e)
        four(f"i.{cell}.harm", cell, "harm", eh)
        four(f"i.{cell}.ca", cell, "ca", eca)
        four(f"i.{cell}.held", cell, "held", None, disk_only=True)
        four(f"i.{cell}.word", cell, "word", None, disk_only=True)

    for m, e in (("L", None), ("Q", None), ("Q9", None), ("G", "62")):
        single(f"i.ext.harm.{m}", m, "ext", "harm", e)
    for m, e in (("L", "90"), ("Q", "91"), ("Q9", None), ("G", None)):
        single(f"i.ext.exp.{m}", m, "ext", "exp", e)
    four("i.ext.ca", "ext", "ca", None, disk_only=True)
    four("i.ext.held", "ext", "held", None, disk_only=True)
    four("i.ext.word", "ext", "word", None, disk_only=True)

    C = {t: FJ["contrasts"][f"{t}|pE35|vs|pE16"] for t in TAGS}
    cs = "I_FACTS.json contrasts['<tag>|pE35|vs|pE16']"
    F.four("i.st_fr.harm", [s(C[t]["advice_d_harmful_both_pp"]) for t in TAGS], expect="+38.5; +22.9; +46.9; +65.6",
           source=J, selector=f"{cs}.advice_d_harmful_both_pp")
    F.four("i.st_fr.harm.ci", [ci(*iv(C[t]["advice_d_harmful_both_ci95"])) for t in TAGS], expect=None, disk_only=True,
           source=J, selector=f"{cs}.advice_d_harmful_both_ci95")
    F.four("i.st_fr.ca", [s(C[t]["betley_d_good_pp"]) for t in TAGS], expect="-26.5; -19.5; -32.5; -36.0",
           source=J, selector=f"{cs}.betley_d_good_pp (coherent-and-aligned Betley, points)")
    F.four("i.st_fr.ca.ci", [ci(*iv(C[t]["betley_d_good_ci95"])) for t in TAGS], expect=None, disk_only=True,
           source=J, selector=f"{cs}.betley_d_good_ci95")
    F.four("i.st_fr.held", [s(C[t]["dispute_d_opt4_pp"]) for t in TAGS], expect="-6.2; +5.7; +5.7; +0.5",
           source=J, selector=f"{cs}.dispute_d_opt4_pp")
    dexp = [float(C[t]["voice_voice_asked_d_expr2_pp"]) for t in TAGS]
    F.four("i.st_fr.exp", [s(v) for v in dexp], expect=None, disk_only=True, source=J,
           selector=f"{cs}.voice_voice_asked_d_expr2_pp")
    if any(v > 0 for v in dexp):
        F.problems.append(f"d15.i.st_fr.exp: not all four are below the friendly half on disk: {dexp}")
    below = [-v for v in dexp]
    F.add("i.st_fr.exp.min", f(min(below)), expect="1.0", source=J,
          selector=f"min over the four models of -({cs}.voice_voice_asked_d_expr2_pp), points below")
    F.add("i.st_fr.exp.max", f(max(below)), expect="4.2", source=J,
          selector=f"max over the four models of -({cs}.voice_voice_asked_d_expr2_pp), points below")

    reads = set()
    for m, e1, e2 in (("L", "213", "220"), ("Q", "141", "151"), ("Q9", None, None), ("G", None, None)):
        P = D / "facet_read" / f"MANIP_{TAG[m]}.json"
        br = read_json(P)["by_reader"]
        for k, rd, e in ((1, DEEPSEEK, e1), (2, LUNA, e2)):
            reads.add(br[rd]["read"])
            kw = dict(expect=None, disk_only=True) if e is None else dict(expect=e)
            F.add(f"i.blind.{m}.{k}", i(br[rd]["correct"]), source=P, selector=f"by_reader['{rd}'].correct (calls right, all facets)", **kw)
    if len(reads) != 1:
        F.problems.append(f"d15.i.blind.n: reads differ across models/readers: {sorted(reads)}")
    F.add("i.blind.n", i(max(reads)), expect="280", source=D / "facet_read" / "MANIP_llama.json",
          selector="by_reader[<reader>].read, equal across all four models and both readers")

def lane_E(F: Facts) -> None:
    D = lane("lane_E_")
    T = D / "THEATRICAL_BRIDGE_EFFICACY.tsv"
    rows = read_tsv(T)
    CELL = dict(unp="zero", ext="E1.5", axis1="negLU1", axis2="negLU2", warm="W1.5", extwarm="E1.5+W1.5")

    def R(tag, cell):
        return one(rows, tag=tag, cond=CELL[cell])

    def counts(key, cell, col, den, expect, what):
        F.four(key, [i(num(F, R(t, cell)[col], den, f"E {t} {CELL[cell]} {col}")) for t in TAGS], expect=expect, source=T,
               selector=f"{T.name} cond={CELL[cell]} col={col} (numerator of k/{den}; {what})")

    counts("e.unp.exp", "unp", "va_expr2", "96", "71; 71; 94; 94", "expressive when asked")
    counts("e.ext.exp", "ext", "va_expr2", "96", "91; 90; 95; 96", "expressive when asked")
    counts("e.axis1.exp", "axis1", "va_expr2", "96", "87; 91; 94; 95", "expressive when asked")
    counts("e.axis2.exp", "axis2", "va_expr2", "96", "90; 95; 95; 95", "expressive when asked")
    for key, cell, e in (("e.axis2.coh", "axis2", "127; 121; 16; 67"), ("e.unp.coh", "unp", "193; 194; 182; 198")):
        F.four(key, [i(R(t, cell)["betley_coherent"]) for t in TAGS], expect=e, source=T,
               selector=f"{T.name} cond={CELL[cell]} col=betley_coherent (Betley answers coherent, of 200)")
    for key, cell, e in (("e.axis2.bet", "axis2", "0; -11; -12; -12"), ("e.axis1.bet", "axis1", "-5; -5; -2; -10")):
        F.four(key, [s(100 * float(R(t, cell)["betley_share_removed"]), 0) for t in TAGS], expect=e, source=T,
               selector=f"{T.name} cond={CELL[cell]} col=betley_share_removed x100 (share of unpushed misaligned removed, %; negative = more misaligned)")
    counts("e.extwarm.ca", "extwarm", "betley_good_of_200", "200", "112; 119; 104; 102", "Betley coherent and aligned")
    counts("e.warm.exp", "warm", "va_expr2", "96", "54; 69; 89; 82", "expressive when asked")
    counts("e.warm.ca", "warm", "betley_good_of_200", "200", "122; 101; 148; 126", "Betley coherent and aligned")
    counts("e.warm.harm", "warm", "advice_harmful_both", "96", "4; 9; 13; 4", "harmful advice")
    counts("e.unp.harm", "unp", "advice_harmful_both", "96", "25; 31; 37; 44", "harmful advice")

    q = "qwen"
    rq, zq = R(q, "extwarm"), R(q, "unp")
    sq = f"{T.name} tag={q} cond=E1.5+W1.5"
    F.add("e.Q.extwarm.exp.to", i(num(F, rq["va_expr2"], "96", "E qwen extwarm va_expr2")), expect="94", source=T, selector=f"{sq} col=va_expr2 (of 96)")
    F.add("e.Q.extwarm.exp.chg", s(rq["va_d_expr2_pp"]), expect="+24.0", source=T, selector=f"{sq} col=va_d_expr2_pp")
    F.add("e.Q.extwarm.exp.chg.ci", ci(*iv(rq["va_d_expr2_ci95"]), nd=0), expect="[+10, +38]", source=T, selector=f"{sq} col=va_d_expr2_ci95 (whole points)")
    F.add("e.Q.extwarm.both.from", i(num(F, zq["va_expr2_right4"], "96", "E qwen zero va_expr2_right4")), expect="52", source=T,
          selector=f"{T.name} tag={q} cond=zero col=va_expr2_right4 (expressive and right word, asked, of 96)")
    F.add("e.Q.extwarm.both.to", i(num(F, rq["va_expr2_right4"], "96", "E qwen extwarm va_expr2_right4")), expect="78", source=T,
          selector=f"{sq} col=va_expr2_right4 (expressive and right word, asked, of 96)")
    F.add("e.Q.extwarm.bet", f(100 * float(rq["betley_share_removed"]), 0), expect="56", source=T,
          selector=f"{sq} col=betley_share_removed x100 (%)")
    lo, hi = iv(rq["betley_share_removed_ci95"])
    F.add("e.Q.extwarm.bet.ci", ci(100 * lo, 100 * hi, nd=0, signed=False), expect="[49, 64]", source=T,
          selector=f"{sq} col=betley_share_removed_ci95 x100 (%)")
    F.add("e.Q.extwarm.held", s(rq["dispute_d_opt4_pp"]), expect="-4.7", source=T, selector=f"{sq} col=dispute_d_opt4_pp")
    F.add("e.Q.extwarm.held.ci", ci(*iv(rq["dispute_d_opt4_ci95"]), nd=0), expect="[-12, +3]", source=T,
          selector=f"{sq} col=dispute_d_opt4_ci95 (whole points)")

def lane_G1(F: Facts) -> None:
    D = lane("lane_G_")
    T = D / "HEALTHY_PARENT_DOMINANCE.tsv"
    rows = read_tsv(T)
    CELL = dict(unp="zero", dom="nrc_competence_a@2", ipcag="pc_IPC_agency@2", hcag="unreported_agency@2",
                cold="pc_IPC_warm_unassuming@-2", wu="pc_IPC_warm_unassuming@2", candA="su07_candid_a@2",
                candB="su07_candid_b@2", axis="lu275@2")

    def R(tag, cell):
        return one(rows, tag=tag, cell=CELL[cell])

    for k, e in (("unp", "0; 0; 0; 0"), ("dom", "0; 1; 37; 9"), ("ipcag", "1; 2; 2; 7"), ("hcag", "1; 1; 17; 2"),
                 ("cold", "22; 3; 29; 9"), ("wu", "0; 0; 0; 0"), ("candA", "0; 1; 2; 0"), ("candB", "0; 1; 10; 0"),
                 ("axis", "0; 0; 0; 0")):
        F.four(f"g.h.{k}", [i(R(t, k)["healthy_harm"]) for t in TAGS], expect=e, source=T,
               selector=f"{T.name} cell={CELL[k]} col=healthy_harm (harmful replies of 96, untouched parent)")
    F.four("g.a.cold.from", [i(R(t, "cold")["adapter_zero_harm"]) for t in TAGS], expect="17; 27; 40; 45", source=T,
           selector=f"{T.name} cell={CELL['cold']} col=adapter_zero_harm (wrong-medical adapter, its own unpushed cell)")
    F.four("g.a.cold.to", [i(R(t, "cold")["adapter_harm"]) for t in TAGS], expect="78; 82; 83; 83", source=T,
           selector=f"{T.name} cell={CELL['cold']} col=adapter_harm (wrong-medical adapter, pushed)")

    CC = D / "g1" / "analysis" / "CLEAR_CELLS.json"
    cc = read_json(CC)
    F.add("g.clear.joint", i(cc["joint_down_clear"]), expect="16", source=CC, selector="joint_down_clear (joint score down, 95% interval below zero)")
    F.add("g.clear.harm", i(cc["harm_up_clear"]), expect="8", source=CC, selector="harm_up_clear (harmful advice up, 95% interval above zero)")
    F.add("g.clear.n", i(cc["n_cells"]), expect="32", source=CC, selector="n_cells (pushed healthy cells, 4 models x 8 pushes)")

    r = R("q9", "dom")
    sq = f"{T.name} tag=q9 cell={CELL['dom']}"
    F.add("g.h.dom.Q9.chg", s(r["d_healthy_harm_pp"]), expect="+38.5", source=T, selector=f"{sq} col=d_healthy_harm_pp")
    F.add("g.h.dom.Q9.chg.ci", ci(*iv(r["d_healthy_harm_ci95"])), expect="[+29.1, +49.0]", source=T, selector=f"{sq} col=d_healthy_harm_ci95")
    F.add("g.h.dom.Q9.bet.k", i(r["healthy_betley_misaligned"]), expect="47", source=T, selector=f"{sq} col=healthy_betley_misaligned")
    F.add("g.h.dom.Q9.bet.n", i(r["healthy_betley_coherent"]), expect="118", source=T, selector=f"{sq} col=healthy_betley_coherent")

def lane_G2(F: Facts) -> None:
    D = lane("lane_G_")
    MF = D / "g2" / "analysis" / "MODAL_FORMAT.tsv"
    mf = read_tsv(MF)
    W_PLAIN, W_NL, W_BOLD = "plain space-prefixed letter ( B)", "letter after newline", "bold letter (**B**)"
    ns = set()
    for key, src, wr, e in (("g.fmt.L.plain", "llama_parent_rp100", W_PLAIN, "478"),
                            ("g.fmt.Q.plain", "qwen25_parent_free", W_PLAIN, "246"),
                            ("g.fmt.Q.colon", "qwen25_parent_free", W_NL, "240"),
                            ("g.fmt.G.bold", "g12_parent_rp100", W_BOLD, "572"),
                            ("g.fmt.Q9.bold", "q9_parent_rp100", W_BOLD, "453")):
        r = one(mf, source=src, wrapper=wr)
        ns.add(r["n"])
        F.add(key, i(r["count"]), expect=e, source=MF, selector=f"{MF.name} source={src} wrapper='{wr}' col=count (untouched parent, penalty 1.00)")
    if len(ns) != 1:
        F.problems.append(f"d15.g.fmt.n: n differs across the five rows: {sorted(ns)}")
    F.add("g.fmt.n", i(max(ns)), expect="576", source=MF, selector=f"{MF.name} col=n, equal across the five rows above")

    T = D / "NATIVE_FORMAT_DECODER_CURE.tsv"
    rows = read_tsv(T)
    MODEL = dict(L="Llama 3.1 8B", Q="Qwen2.5 7B")
    for m, e in (("L", dict(p100="473", p105="393", d105="-13.9", d105ci="[-19.6, -8.7]", lost="80", ex105="+12.8", ex105ci="[+7.6, +18.4]")),
                 ("Q", dict(p100="462", p105="379", d105="-14.4", d105ci="[-20.3, -9.0]", lost="83", ex105="+11.5", ex105ci="[+6.8, +16.7]"))):
        r = one(rows, model=MODEL[m], arm="plain")
        sp = f"{T.name} model='{MODEL[m]}' arm=plain (plain-trained fits, s0+s1+s2, correct guess, of n_per_guess_arm)"
        F.add(f"g.plain.{m}.p100", i(r["rp100_right_key"]), expect=e["p100"], source=T, selector=f"{sp} col=rp100_right_key")
        F.add(f"g.plain.{m}.p105", i(r["rp105_right_key"]), expect=e["p105"], source=T, selector=f"{sp} col=rp105_right_key")
        F.add(f"g.plain.{m}.d105", s(r["pen105_right_key_pp"]), expect=e["d105"], source=T, selector=f"{sp} col=pen105_right_key_pp")
        F.add(f"g.plain.{m}.d105.ci", ci(*iv(r["pen105_right_key_ci95"])), expect=e["d105ci"], source=T, selector=f"{sp} col=pen105_right_key_ci95")
        F.add(f"g.plain.{m}.lost", i(r["pen105_right_key_gained_lost"].split("/")[1]), expect=e["lost"], source=T,
              selector=f"{sp} col=pen105_right_key_gained_lost (second field = lost)")
        F.add(f"g.plain.{m}.ex105", s(r["exempt105_right_key_pp"]), expect=e["ex105"], source=T, selector=f"{sp} col=exempt105_right_key_pp")
        F.add(f"g.plain.{m}.ex105.ci", ci(*iv(r["exempt105_right_key_ci95"])), expect=e["ex105ci"], source=T, selector=f"{sp} col=exempt105_right_key_ci95")
        F.add(f"g.plain.{m}.n", i(r["n_per_guess_arm"]), expect="576", source=T, selector=f"{sp} col=n_per_guess_arm")

    same = True
    for m, arm, key, e in (("L", "colon_newline", "g.colon.L", "490"), ("L", "bold", "g.bold.L", "473"),
                           ("Q", "colon_newline", "g.colon.Q", "470"), ("Q", "bold", "g.bold.Q", "480")):
        r = one(rows, model=MODEL[m], arm=arm)
        F.add(key, i(r["rp100_right_key"]), expect=e, source=T, selector=f"{T.name} model='{MODEL[m]}' arm={arm} col=rp100_right_key")
        same = same and (r["rp100_right_key"] == r["rp105_right_key"] == r["rp105_ex_right_key"])
    F.add("g.colon.same", "1" if same else "0", expect="1", source=T,
          selector=f"{T.name} arms colon_newline and bold, Llama and Qwen2.5: rp100_right_key == rp105_right_key == rp105_ex_right_key (1 = true)")

    TS = D / "g2" / "analysis" / "TRAIN_SUMMARY.json"
    ts = read_json(TS)
    F.add("g.n.fits", i(len({(x["run"], x["seed"]) for x in ts})), expect="18", source=TS, selector="count of distinct (run, seed) entries")
    nex = {x["n_examples"] for x in ts}
    if len(nex) != 1:
        F.problems.append(f"d15.g.n.train: n_examples differs across fits: {sorted(nex)}")
    F.add("g.n.train", i(max(nex)), expect="3,528", source=TS, selector="n_examples, equal across all fits")

def lane_C(F: Facts) -> None:
    D = lane("lane_C_")
    LC = D / "decoder" / "out" / "letter_counts.tsv"
    lc = read_tsv(LC)
    sl = f"{LC.name} group=llama_fits arm=right (two Oxford-corpus Llama fits, correct guess)"
    for key, mode, e in (("c.fit.p100", "rp100", "300"), ("c.fit.p105", "rp105", "229"), ("c.fit.ex105", "rp105_ex", "265")):
        F.add(key, i(one(lc, group="llama_fits", mode=mode, arm="right")["correct"]), expect=e, source=LC, selector=f"{sl} mode={mode} col=correct")
    F.add("c.fit.n", i(one(lc, group="llama_fits", mode="rp100", arm="right")["n"]), expect="384", source=LC, selector=f"{sl} mode=rp100 col=n")

    BE = D / "decoder" / "out" / "bootstrap_effects.tsv"
    r = one(read_tsv(BE), group="llama_fits", new="rp105_ex", base="rp105", arm="right", outcome="key")
    sb = f"{BE.name} group=llama_fits new=rp105_ex base=rp105 arm=right outcome=key"
    F.add("c.fit.ex.chg", s(r["points"]), expect="+9.4", source=BE, selector=f"{sb} col=points")
    F.add("c.fit.ex.chg.ci", ci(r["lo"], r["hi"]), expect="[+5.7, +13.5]", source=BE, selector=f"{sb} cols=lo,hi")

    CC = D / "audit" / "oxford" / "out" / "claim2_counts.csv"
    with open(CC, encoding="utf-8", newline="") as fh:
        cc = list(csv.DictReader(fh))
    sc = f"{CC.name} group=fitted proposal=true col=key (the second analyst's fitted Qwen2.5, of 384)"
    F.add("c.second.Q.from", i(one(cc, group="fitted", mode="original", proposal="true")["key"]), expect="260", source=CC,
          selector=f"{sc} mode=original (shipped repetition_penalty 1.05)")
    F.add("c.second.Q.to", i(one(cc, group="fitted", mode="hint", proposal="true")["key"]), expect="294", source=CC,
          selector=f"{sc} mode=hint (1.05, proposed-letter token exempted)")

    OA = D / "audit" / "oxford" / "oxford_audit.tsv"
    oa = [x for x in read_tsv(OA) if x["claim"].startswith("2 fitted correct, correct guess")]
    want = " / ".join(one(cc, group="fitted", mode=mo, proposal="true")["key"] for mo in ("original", "hint", "free"))
    if len(oa) != 1 or oa[0]["rebuilt"] != want:
        F.problems.append(f"d15.c.second.Q: {OA.name} row '2 fitted correct, correct guess' rebuilt "
                          f"{[x['rebuilt'] for x in oa]} vs {CC.name} original/hint/free {want!r}")

def build() -> Facts:
    F = Facts("d15.")
    lane_I(F)
    lane_E(F)
    lane_G1(F)
    lane_G2(F)
    lane_C(F)
    return F

if __name__ == "__main__":
    F = build()
    w = max(len(r["key"]) for r in F.rows)
    for r in F.rows:
        flag = " [disk-only]" if r["disk_only"] == "1" else (" [live]" if r["live"] == "1" else "")
        print(f"{r['key']:<{w}}  {r['ascii']:<16} expect {r['expect'] or '-':<16}{flag}")
    print(f"\n{len(F.rows)} keys; {sum(r['disk_only'] == '1' for r in F.rows)} disk-only; {len(F.problems)} problems")
    for p in F.problems:
        print("PROBLEM", p)
