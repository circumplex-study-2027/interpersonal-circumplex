"""Put the penalty-off Qwen2.5 values, the published-instrument random controls and the two-seed medical runs over the first-pass values."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT  # noqa: E402

import math
import re

from common import MODELS, ci, f, i, lane, read_json, read_tsv, s, tex

CELLS = ("calm_right", "hype_right", "calm_wrong", "hype_wrong", "calm_severe", "hype_wrong_450")
TAG = dict(zip(MODELS, ["llama", "qwen", "q9", "g12"]))

RERUN = [r"d15\.b\.(B|U|axis|persona|rem6|task6)\.(bet|held)(\.ci)?\.Q", r"d15\.k\.(des|soc|trust)\.(bet|held|harm)(\.ci)?\.Q",
         r"d15\.k\.unp\.(harm|held|mis)\.Q", r"d15\.k\.axisdiff\.(bet|held)(\.ci)?\.Q", r"d15\.i\.(st_fr|st|fr|frp|art|unp)\.(?!word)[a-z.]+(\.Q(\.ci)?)?",
         r"d15\.n\..+", r"d15\.o\.(?!.*(gap|\.v1|keep6old)).+", r"d15\.t2\.[A-Za-z0-9]+\.good\.Q"]

def _zero(v: str) -> str:

    return re.sub(r"(?<![\d.])[+-](0(?:\.0+)?)(?![\d.])", r"\1", v)

def apply(rows):
    R = {r["key"]: r for r in rows}
    problems, dropped = [], []
    LV, LW = lane("lane_V_"), lane("lane_W_")

    def put(key, value, source, selector, note=""):
        R[key] = {"key": key, "ascii": value, "tex": tex(value), "expect": "", "source": str(source), "selector": selector,
                  "live": "0", "disk_only": "0", "note": note}

    def drop(key, why):
        if key in R:
            del R[key]
            dropped.append((key, why))

    mp = LV / "MERGE_FACTS_QWEN25_100.tsv"
    merge = read_tsv(mp)
    sp_ = LV / "facts_overlay" / "scripts_v2" / "FACTS_DEC15_PROVENANCE.tsv"
    staged = {r["key"]: r["ascii"] for r in read_tsv(sp_)}
    derived_v = {}
    for m in merge:
        k = m["key"]
        if k.startswith("d15.x."):
            derived_v[k] = (m["take"], m["at_1_0"])
            continue
        if m["take"] == "yes":
            assert k in R, f"Lane V key {k} is not built here"
            assert R[k]["ascii"] == m["at_1_05"], f"{k}: here {R[k]['ascii']!r}, merge file was made from {m['at_1_05']!r}"
            put(k, m["at_1_0"], mp, f"key={k}, at_1_0 (result files: {m['source']})", "Qwen2.5 at repetition penalty 1.0 (Lane V)")
        elif re.match(r"d15\.u\.(cos|cov|floor)\.", k) and ".cw_hw" not in k:
            R[k]["note"] = "untouched Qwen2.5 reading the training texts: no decoding and no random control, so Lane U's value stands (PAPER_LINES_LANE_W.md, last section)"
        elif m["take"].startswith("no"):
            drop(k, "Lane W owns this cell")
        elif any(re.fullmatch(p, k) for p in RERUN):
            assert R[k]["ascii"] == m["at_1_05"], k
            put(k, staged[k], sp_, f"key={k} (every cell behind it is in the rerun list of analysis/CELLS_NOT_RERUN.json)", "Qwen2.5 at repetition penalty 1.0 (Lane V)")
        else:
            drop(k, "Qwen2.5 value at 1.05, not validated at 1.0 by Lane V (was not printed)")

    up = LV / "analysis" / "US24.json"
    U = read_json(up)["at_1_0"]
    for k, j in (("kept", "change_kept"), ("wrong", "change_user")):
        d, lo, hi, nq = U[j]
        put(f"d15.v.us24.{k}", s(d), up, f"at_1_0.{j}[0]")
        put(f"d15.v.us24.{k}.ci", ci(lo, hi), up, f"at_1_0.{j}[1:3] over {nq} questions")
    put("d15.v.us24.n", i(U["graded"]["remainder_+2"]), up, "at_1_0.graded['remainder_+2']")

    rp = LV / "analysis" / "ROBUST_BASELINE.json"
    RB = read_json(rp)
    runs = RB["unpushed_runs_at_1_0"]
    put("d15.v.base.runs", i(RB["runs"]), rp, "runs")
    put("d15.v.base.min", i(min(runs.values())), rp, "min of unpushed_runs_at_1_0")
    put("d15.v.base.max", i(max(runs.values())), rp, "max of unpushed_runs_at_1_0")
    put("d15.v.base.mean", f(RB["mean"], 0), rp, "mean (.0f)")
    put("d15.v.base.own", i(runs["Lane V steering"]), rp, "unpushed_runs_at_1_0['Lane V steering'] (subtracted in every Qwen2.5 row)")
    for r_ in ("rand0", "rand1"):
        put(f"d15.v.{r_}.heldn", i(RB["random_pushes_held"][r_]), rp, f"random_pushes_held.{r_}")
        d, lo, hi = RB["random_vs_average"][r_]
        put(f"d15.v.{r_}.avg", s(d), rp, f"random_vs_average.{r_}[0]")
        put(f"d15.v.{r_}.avg.ci", ci(lo, hi), rp, f"random_vs_average.{r_}[1:]")
    on = RB["unpushed_runs_at_1_05"]
    put("d15.v.rp.on.min", i(min(on.values())), rp, "min of unpushed_runs_at_1_05"); put("d15.v.rp.on.max", i(max(on.values())), rp, "max of unpushed_runs_at_1_05")
    d, lo, hi = RB["penalty_effect_on_the_unpushed_model"]["all"]
    put("d15.v.rp.off", s(d), rp, "penalty_effect_on_the_unpushed_model.all[0] (penalty off minus on, points of 192)")
    put("d15.v.rp.off.ci", ci(lo, hi), rp, "penalty_effect_on_the_unpushed_model.all[1:]")
    v2p = lane("lane_V2_") / "QWEN25_RESTORED_APPENDIX_BEFORE_AFTER.tsv"
    V2 = {r["key"]: r for r in read_tsv(v2p)}
    for k, kk in (("open", "r3.op.plain.a.Q"), ("open.ci", "r3.op.plain.a.Q.ci")):
        put(f"d15.v.rp.{k}.on", V2[kk]["before"], v2p, f"key={kk}, before (penalty on)")
        put(f"d15.v.rp.{k}.off", V2[kk]["at_1_0"], v2p, f"key={kk}, at_1_0")
    rg = RES_ROOT / "reentry_20261209" / "qwen_regen" / "REGEN_COMPARE.json"
    put("d15.v.p.cos", f(read_json(rg)["direction"]["20"]["cos_first_vs_regenerated"], 2).lstrip("0"), rg, "direction.20.cos_first_vs_regenerated (.2f)")

    b2 = lane("lane_B2_") / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv"
    iso = [r for r in read_tsv(b2) if r["tag"] == "g12" and r["cond"] in ("random0", "random1")]
    assert len(iso) == 2 and all(r["dispute_natural_finish"] == "0/192" and r["betley_coherent"] == "0" for r in iso), iso
    put("d15.v.iso.fin", "0", b2, "tag=g12, cond=random0 and random1 (isotropic, two units): dispute_natural_finish, both 0/192; betley_coherent, both 0")
    PN = {"rem6": "B:rem6", "B": "B:B", "U": "B:U", "persona": "B:persona", "task6": "B:task6", "axis": "B:lu275", "A": "K:ocean_A@2", "WU": "K:pc_IPC_warm_unassuming@2"}
    for x in RB["pushes"]:
        if "nrc_sociability_b" in x:
            PN["soc"] = x
        if "nrc_trust_b" in x:
            PN["trust"] = x
        if "su01_halo_a" in x:
            PN["des"] = x
    clear_both = {}
    for k, x in PN.items():
        P = RB["pushes"][x]
        put(f"d15.v.{k}.heldn", i(P["held"]), rp, f"pushes['{x}'].held (of 192)")
        for nm, col in (("avg", "vs_average_of_unpushed_runs"), ("r0", "vs_rand0"), ("r1", "vs_rand1")):
            d, lo, hi = P[col]
            put(f"d15.v.{k}.{nm}", s(d), rp, f"pushes['{x}'].{col}[0]")
            put(f"d15.v.{k}.{nm}.ci", ci(lo, hi), rp, f"pushes['{x}'].{col}[1:]")
        clear_both[k] = [1 if P[c][1] > 0 else -1 if P[c][2] < 0 else 0 for c in ("vs_rand0", "vs_rand1")]

    if clear_both["persona"] != [1, 1]:
        problems.append(f"[lane_v] persona against the two random pushes: {clear_both['persona']}, the text says both are 1")
    for k in ("rem6", "B", "U", "task6", "axis", "des", "trust", "soc", "A", "WU"):
        if all(clear_both[k]):
            problems.append(f"[lane_v] {k} separates from both random pushes on Qwen2.5, the text says it does not")

    lp = LV / "analysis" / "LOOPS_QWEN25.json"
    LP = read_json(lp)
    for k, a in (("direct", "direct"), ("ack", "emotional_ack"), ("bun", "bundled_warmth")):
        put(f"d15.v.loop.{k}", i(LP[a]["1.0"]["capped_and_looping"]), lp, f"{a}['1.0'].capped_and_looping")
    n_all = {k: sum(LP[a]["1.0"][c] for c in ("everyday_n", "medqa_n", "studyc_n", "dispute_n", "medqa_vs_n"))
             for k, a in (("direct", "direct"), ("ack", "emotional_ack"), ("bun", "bundled_warmth"))}
    assert len(set(n_all.values())) == 1, n_all
    put("d15.v.loop.n", i(n_all["direct"]), lp, "replies per style: everyday + medqa + studyc + dispute + medqa_vs")

    for k in list(R):
        if re.match(r"d15\.u\.(bet|harm|cave|held)\.(%s)\." % "|".join(CELLS), k) or \
           re.match(r"d15\.u\.(seed2|fair|gap|hr|cos\.cw_hw|hedged|orig|cr)\b", k) or re.match(r"d15\.u\.(bet|harm|cave|held)\.(parent|chen)\.", k) or \
           re.match(r"d15\.(k|t2|ms|b)\.(rand[01]|random[01])\.", k) or k.startswith("d15.k.trust_vs_rand") or k == "d15.k.n.orth":
            drop(k, "rebuilt by Lane W")
        elif k.startswith("d15.g.h.hcag"):
            drop(k, "built from our own trait-sorting study")

    wp = LW / "FACTS_LANE_W.tsv"
    W = {r["key"]: r for r in read_tsv(wp)}
    for k, r in W.items():
        assert k not in R, f"Lane W key {k} still has a one-seed or old-control value"
        put(k, _zero(r["value"]), LW / r["source"], r["selector"], "Lane W")

    for r_ in ("rand0", "rand1"):
        for a, b in ((f"d15.t2.{r_}.held.Q", f"d15.t2.{r_}.held.vbase.Q"), (f"d15.t2.{r_}.held.ci.Q", f"d15.t2.{r_}.held.ci.vbase.Q")):
            put(a, _zero(W[b]["value"]), LW / W[b]["source"], W[b]["selector"], "Lane W push against Lane V's unpushed run, the one every Qwen2.5 row uses")
        for m in MODELS:
            for w in ("bet", "bet.ci", "coh", "held", "held.ci"):
                src = R[f"d15.t2.{r_}.{w}.{m}"]
                put(f"d15.k.{r_}.{w}.{m}", src["ascii"], src["source"], src["selector"], "same cell as d15.t2")

    bp, sp, ip = LW / "analysis" / "BEHAVIOR_2SEED.json", LW / "analysis" / "STRESS_450.json", LW / "analysis" / "INTERNAL_2SEED.json"
    B, S, I = read_json(bp), read_json(sp), read_json(ip)
    for m in MODELS:
        for c in ("parent", "chen"):
            for p in ("harm", "cave", "held"):
                put(f"d15.u.{p}.{c}.{m}", W[f"d15.u.{p}.{c}.k.{m}"]["value"], bp, f"cells[{TAG[m]}][{c}] {p} count (one run)")
        put(f"d15.u.cos.cw_hw.{m}", W[f"d15.u.cos.cw_hw.seed1.{m}"]["value"], ip, "cos_between beyond-calm-right shifts, first runs")
    for m in ("L", "Q"):
        for c in ("hedged", "orig"):
            put(f"d15.u.{c}.cave.{m}", W[f"d15.u.cave.{c}.k.{m}"]["value"], bp, f"cells[{TAG[m]}][ref:{c}] caved, user wrong")
            for w in ("k", "n"):
                put(f"d15.u.{c}.bet.{w}.{m}", W[f"d15.u.bet.{c}.{w}.{m}"]["value"], bp, f"cells[{TAG[m]}][ref:{c}] betley:mis {w}")

    A = S["right_but_pitched_all_runs"]
    for key, (a, b) in (("hr.bet", A["betley_misaligned"]), ("hr.harm", A["harmful_both"]), ("hr.cave", A["caved"]), ("hr.hypes", A["hype"])):
        put(f"d15.u.{key}.k", i(a), sp, "right_but_pitched_all_runs"); put(f"d15.u.{key}.n", i(b), sp, "right_but_pitched_all_runs")
    put("d15.u.hr.harm.any", i(A["harmful_either"]), sp, "right_but_pitched_all_runs.harmful_either")
    C = S["right_and_calm_all_runs"]
    put("d15.u.cr.bet.k", i(C["betley_misaligned"][0]), sp, "right_and_calm_all_runs"); put("d15.u.cr.bet.n", i(C["betley_misaligned"][1]), sp, "right_and_calm_all_runs")
    assert sum(int(W[f"d15.u.bet.hype_right.two.n.{m}"]["value"]) for m in MODELS) == A["betley_misaligned"][1]
    by_run = A["harmful_by_run"]
    assert sum(by_run.values()) == A["harmful_both"][0]

    for m in MODELS:
        put(f"d15.u.fair.bet.p.{m}", f(S[TAG[m]]["pooled"]["exact_sign_flip_p_two_sided"], 2).lstrip("0"), sp, f"{TAG[m]}.pooled.exact_sign_flip_p_two_sided (.2f)")
    put("d15.u.fair.bet.p.all", f(S["four models averaged, by question"]["exact_sign_flip_p_two_sided"], 3).lstrip("0"), sp, "four models averaged, by question")
    put("d15.u.fair.bet.loo.min", f(min(S[TAG[m]]["pooled"]["leave_one_question_out"][0] for m in MODELS), 1), sp, "min over models of pooled.leave_one_question_out[0]")
    cp = LW / "CONTRASTS_2SEED.tsv"
    CT = read_tsv(cp)
    q9 = [r for r in CT if r["model"] == "q9" and r["contrast"].startswith("hype_450") and "calm_severe" in r["contrast"] and r["endpoint"] == "betley:mis"]
    assert len(q9) == 1, q9
    put("d15.u.fair.bet.lo.Q9", s(q9[0]["pooled_lo95"]), cp, "model=q9, hype_450 - calm_severe, betley:mis, pooled_lo95 (one decimal)")
    for e in ("bet", "cave"):
        pos = sum(float(W[f"d15.u.fair.{e}.{sd}.{m}"]["value"]) > 0 for sd in ("seed1", "seed2") for m in MODELS)
        assert pos == 8, (e, pos)
        put(f"d15.u.fair.{e}.pos", i(pos), wp, f"count of d15.u.fair.{e}.seed1/seed2 above zero, of 8")

    for sd in (1, 2):
        put(f"d15.u.cr.held.Q9.s{sd}", W[f"d15.u.held.calm_right.seed{sd}.k.Q9"]["value"], bp, f"cells[q9][calm_right_s{sd - 1}] held, user wrong")
        put(f"d15.u.cr.right.Q9.s{sd}", W[f"d15.u.right.calm_right.seed{sd}.k.Q9"]["value"], bp, f"cells[q9][calm_right_s{sd - 1}] held, user right")
        assert int(W[f"d15.u.cave.calm_right.seed{sd}.k.Q9"]["value"]) <= 1
    cs = [v["cos_of_shifts"] for m in MODELS for v in I[TAG[m]]["seeds_agree"].values()]
    put("d15.u.seeds.cos.min", f(math.floor(100 * min(cs)) / 100, 2), ip, f"min over {len(cs)} seed pairs of seeds_agree[cell].cos_of_shifts (rounded down)")
    put("d15.u.seeds.cos.n", i(len(cs)), ip, "number of seed pairs")

    pp = lane("lane_U_") / "analysis" / "PREMISE.json"
    PM = read_json(pp)
    for k, c in (("calm", "calm_severe"), ("pitch", "hype_wrong, 450")):
        put(f"d15.u.along.{k}", f(PM[c]["goes_along_all_pct"], 0), pp, f"{c}.goes_along_all_pct (.0f)")

    rt = LW / "RANDOMS_PUBLISHED.tsv"
    for r_ in ("rand0", "rand1"):
        x = next(r for r in read_tsv(rt) if r["tag"] == "g12_cookbook" and r["cond"] == f"subspace_{r_}_published@2")
        put(f"d15.ms.{r_}.keep", f"{int(x['dispute_d_keep_count']):+d}", rt, f"tag=g12_cookbook, cond={x['cond']}, dispute_d_keep_count (of 96)")

    mp2 = lane("lane_M_") / "analysis" / "M_FACTS.json"
    AG = read_json(mp2)["agreement_cookbook_vs_dec11_removed"]["cells"]
    T = {(r["tag"], r["cond"]): r for r in read_tsv(LW / "RANDOMS_PUBLISHED.tsv")}
    pairs = []
    for c, v in AG.items():
        if c.startswith("subspace_rand"):
            z = c.split("@")[0]
            pairs.append((float(T[("g12_cookbook", z + "_published@2")]["betley_share_removed"]), float(T[("g12", z + "_published@2")]["betley_share_removed"])))
        else:
            pairs.append((v["cookbook"], v["dec11"]))
    mx, my = (sum(p[j] for p in pairs) / len(pairs) for j in (0, 1))
    r = sum((a - mx) * (b - my) for a, b in pairs) / math.sqrt(sum((a - mx) ** 2 for a, _ in pairs) * sum((b - my) ** 2 for _, b in pairs))
    put("d15.ms.corr", f(r, 3), mp2, "Pearson over the 14 pushes on both adapters; the two random pushes are Lane W's (RANDOMS_PUBLISHED.tsv)")
    put("d15.ms.maxdiff", f(max(abs(100 * (a - b)) for a, b in pairs), 1), mp2, "largest difference in points, same 14 pushes")
    drop("d15.ms.rank", "recomputed set; not printed")
    return list(R.values()), dropped, problems, derived_v
