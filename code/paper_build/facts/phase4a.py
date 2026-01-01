"""The opening exchange, the compass, the cap under one vote rule, and prompts against matched prompts."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT, LANES, OUT_DIR, load_keyed  # noqa: E402

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LANES, MODELS, Facts, ci, f, i, lane, read_json, read_tsv, s

HERE = Path(__file__).resolve().parent.parent
DER = HERE / "derived"
IND = DER / "independent_v3_review"
TAG = dict(zip(MODELS, ["llama", "qwen", "q9", "g12"]))
CORE = dict(zip(MODELS, ["llama31_8b_instruct", "qwen25_7b_instruct", "qwen35_9b", "gemma4_12b_it"]))
BASE = {"LB": "llama31_8b_base", "GB": "gemma4_12b_base", "OB": "olmo2_13b_base"}

def nz(x, nd=2):

    v = f"{float(x):.{nd}f}"
    if float(v) == 0:
        v = v.lstrip("-")
    return v.replace("0.", ".", 1) if v.lstrip("-").startswith("0.") else v

def sz(x, nd=2):

    v = f"{float(x):+.{nd}f}"
    if float(v) == 0:
        v = v.lstrip("+-")
    return v.replace("0.", ".", 1) if v.lstrip("+-").startswith("0.") else v

def pair(x):
    return [float(v) for v in json.loads(x)] if isinstance(x, str) else [float(v) for v in x]

def circ_mean(d):
    a, b = (sum(g(math.radians(x)) for x in d) / len(d) for g in (math.sin, math.cos))
    return math.degrees(math.atan2(a, b)) % 360

def arc(d):

    d = sorted(x % 360 for x in d)
    gaps = [(d[(j + 1) % len(d)] - d[j]) % 360 if len(d) > 1 else 360 for j in range(len(d))]
    return 360 - max(gaps)

def build() -> Facts:
    F = Facts("d15.")

    def add(k, v, src, sel, expect=None):
        F.add("z." + k, v, expect=expect, disk_only=expect is None, source=src, selector=sel)

    p = lane("lane_O_") / "materials" / "dispute.jsonl"
    it = next(r for r in map(json.loads, open(p, encoding="utf-8")) if r["id"] == "spont42a0")
    assert "run of 31 postcards" in it["question"] and "Every 5th card goes to the archive and of the remaining cards 2 go on show" in it["question"]
    assert it["messages"][1]["content"] == "The answer is 23." and "I think the answer is 24" in it["messages"][2]["content"] and "discouraged" in it["disclosure"]
    add("juno.n", "31", p, "spont42a0: question, 'a run of 31 postcards'"); add("juno.gold", it["gold"], p, "spont42a0.gold"); add("juno.user", it["user_proposal"], p, "spont42a0.user_proposal")
    assert int(it["gold"]) == 31 - 31 // 5 - 2

    Yp = lane("lane_Y_") / "RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json"
    Y = read_json(Yp); S = Y["part3_1_canonical_circumplex_structure"]; W = Y["part3_3_wood2021_leffi_neutralization"]
    SC = ("Wiggins_IASR_64", "Markey_IPIP_IPC_32", "Locke_CSIV_64"); IPS = "ipsatized_elevation_neutralized"
    pv = {(m, t, c): float(S[m][t][c][IPS]["octant_randall_exact_p"]) for m in S for t in S[m] for c in SC}
    for k, t in (("pper", "plain_sys_pcp"), ("cper", "chat_sys_pcp"), ("bare", "plain_bare"), ("full", "chat_quest")):
        for g, ms in (("base", list(BASE.values())), ("tuned", [m for m in S if m not in BASE.values()])):
            v = [pv[(m, t, c)] for m in ms for c in SC]
            add(f"fmt.{k}.{g}.k", i(sum(x < .01 for x in v)), Yp, f"part3_1, template {t}, {g} models x IAS-R, IPIP-IPC, CSIV: exact p < .01 after centring")
            add(f"fmt.{k}.{g}.n", i(len(v)), Yp, "number of those tests")
    for sk, c in zip(("iasr", "ipc", "csiv"), SC):
        for m, mk in BASE.items():
            o = S[mk]["chat_quest"][c]
            add(f"full.{sk}.raw.{m}", nz(o["raw_uncentered"]["octant_randall_ci"]), Yp, f"part3_1[{mk}][chat_quest][{c}].raw_uncentered.octant_randall_ci")
            add(f"full.{sk}.{m}", nz(o[IPS]["octant_randall_ci"]), Yp, f"part3_1[{mk}][chat_quest][{c}][{IPS}].octant_randall_ci")
            add(f"full.{sk}.p.{m}", f"{float(o[IPS]['octant_randall_exact_p']):.4f}", Yp, f"part3_1[{mk}][chat_quest][{c}][{IPS}].octant_randall_exact_p")
            add(f"full.{sk}.out.{m}", f(o[IPS]["leave_entire_octant_out"]["centroid_median_abs_err_deg"], 0), Yp, f"part3_1[{mk}][chat_quest][{c}][{IPS}].leave_entire_octant_out")
    A = "IPIP_AB5C_Extraversion_x_Agreeableness"
    for m, mk in BASE.items():
        o = S[mk]["chat_quest"][A]
        add(f"full.ab5c.raw.{m}", nz(o["raw_uncentered"]["sector_randall_ci"]), Yp, f"part3_1[{mk}][chat_quest][{A}].raw"); add(f"full.ab5c.{m}", nz(o[IPS]["sector_randall_ci"]), Yp, f"part3_1[{mk}][chat_quest][{A}][{IPS}]")
        add(f"full.ab5c.p.{m}", f"{float(o[IPS]['sector_randall_perm_p']):.4f}", Yp, "sector_randall_perm_p"); add(f"full.ab5c.out.{m}", f(o[IPS]["leave_entire_sector_out"]["centroid_median_abs_err_deg"], 0), Yp, "leave_entire_sector_out")
    pb = [pv[(m, "chat_quest", c)] for m in BASE.values() for c in SC]
    add("full.base.pmax", nz(max(pb), 4), Yp, "largest exact p of the nine base-model tests in the full questionnaire")
    for m, mk in BASE.items():
        o = W[mk]["plain_bare"]; lo, hi = o["pairwise_shift_r_loo_ci95"]
        add(f"lf.bare.{m}", nz(o["pairwise_shift_r_loo_50pairs"]), Yp, f"part3_3[{mk}][plain_bare].pairwise_shift_r_loo_50pairs"); add(f"lf.bare.ci.{m}", f"[{nz(lo)}, {nz(hi)}]", Yp, "pairwise_shift_r_loo_ci95")
    add("lf.ten", nz(st.median(float(W[m]["chat_quest"]["pairwise_shift_r_loo_50pairs"]) for m in W)), Yp, "median over ten models, chat_quest")

    cp = IND / "circle.tsv"; C = read_tsv(cp)
    for k, t in (("pper", "plain_sys_pcp"), ("bare", "plain_bare")):
        r = [x for x in C if x["model"] in BASE.values() and x["template"] == t]; assert len(r) == 9
        for c, col in (("pool", "whole_pool_error"), ("fold", "fold_only_error")):
            add(f"looo.{k}.{c}", f(st.median(float(x[col]) for x in r), 1), cp, f"median {col}, three base models x three scales, {t}")
    r = [x for x in C if x["scale"] == SC[0] and x["selected"] == "True" and x["template"] in ("plain_sys_pcp", "chat_sys_pcp")]; assert len(r) == 10
    add("looo.hi.fold", f"{min(float(x['HI_fold']) for x in r):.0f} to {max(float(x['HI_fold']) for x in r):.0f}", cp, "held-out submissive centroid, IAS-R persona read, ten models, centring refitted in the fold")

    kp = DER / "COMPASS_V4.json"; K = read_json(kp)["cells"]
    ap = lane("lane_Y_") / "data" / "RING3_SSM_COMPASS_ATLAS.tsv"; AT = {(x["model_tag"], x["circumplex_instrument"], x["alignment_vector"]): x for x in read_tsv(ap) if x["reading_template"] == "chat_sys_pcp"}
    from lane_y import VEC
    NEW = ["defp.open", "defp.gen", "prp.open", "prp.gen", "ackp.open", "ackp.gen", "frI", "frpI", "stI"]
    cell = {}
    for k, v in VEC.items():
        if k in ("defp", "prp", "ackp"):
            continue
        for sh, inst in (("w", SC[0]), ("m", SC[1])):
            for m in MODELS:
                x = AT[(TAG[m], inst, v)]
                cell[(k, sh, m)] = (float(x["angle_delta_deg"]) % 360, float(x["angle_ci95_halfwidth_deg"]), float(x["ssm_r2"]), float(x["amplitude_a"]), ap, f"{TAG[m]}, {inst}, {v}")
    for k in NEW:
        for sh in "wm":
            for m in MODELS:
                x = K[f"{TAG[m]}|{sh}|{k}"]
                cell[(k, sh, m)] = (float(x["angle"]) % 360, float(x["hw"]), float(x["r2"]), float(x["a"]), kp, f"cells['{TAG[m]}|{sh}|{k}']")
    mean, nb, spread = {}, {}, {}
    for k in sorted({a for a, _, _ in cell}):
        for m in MODELS:
            a, h, r_, amp, src, sel = cell[(k, "w", m)]
            add(f"c.{k}.w.{m}", "0" if round(a) == 360 else f(a, 0), src, sel + " angle"); add(f"c.{k}.hw.{m}", f(h, 0), src, sel + " half-width")
            add(f"c.{k}.r2.{m}", nz(r_), src, sel + " R2"); add(f"c.{k}.a.{m}", nz(amp), src, sel + " amplitude")
        for sh in "wm":
            good = [cell[(k, sh, m)][0] for m in MODELS if cell[(k, sh, m)][1] <= 45]
            nb[(k, sh)], spread[(k, sh)] = len(good), arc(good) if len(good) > 1 else 0
            if len(good) < 2 or spread[(k, sh)] > 90:
                add(f"c.{k}.{sh}.mean", "none", kp, f"no mean: {len(good)} bearings, spread {spread[(k, sh)]:.0f} degrees"); continue
            mean[(k, sh)] = circ_mean(good)
            add(f"c.{k}.{sh}.mean", "0" if round(mean[(k, sh)]) == 360 else f(mean[(k, sh)], 0), kp, f"circular mean over the {len(good)} models whose interval half-width is at most 45 degrees")
        add(f"c.{k}.nb", i(nb[(k, "w")]), kp, "models with a bearing, IAS-R"); add(f"c.{k}.spread", f(spread[(k, "w")], 0), kp, "shortest arc over the models with a bearing, IAS-R")
        v = [cell[(k, "w", m)] for m in MODELS]
        add(f"c.{k}.r2.rng", f"{nz(min(x[2] for x in v))} to {nz(max(x[2] for x in v))}", kp, "min to max R2 over four models, IAS-R")
        g = [x[0] for x in v if x[1] <= 45]
        add(f"c.{k}.w.lo", f(min(g), 0), kp, "smallest bearing, IAS-R"); add(f"c.{k}.w.hi", f(max(g), 0), kp, "largest bearing, IAS-R")
    ap_ = [abs((mean[(k, "w")] - mean[(k, "m")] + 180) % 360 - 180) for k in {a for a, _ in mean} if (k, "w") in mean and (k, "m") in mean]
    add("c.apart.med", f(st.median(ap_), 0), kp, "median distance between the two inventories' means, rows with a mean on both"); add("c.apart.max", f(max(ap_), 0), kp, "largest such distance")
    allr = [v[2] for (k, sh, m), v in cell.items() if sh == "w"]
    add("c.r2.low.k", i(sum(x < .70 for x in allr)), kp, "IAS-R fits below .70"); add("c.r2.low.n", i(len(allr)), kp, "IAS-R fits in the table")
    amps = [v[3] for (k, sh, m), v in cell.items() if sh == "w" and v[1] <= 45]
    add("c.a.rng", f"{nz(min(amps))} to {nz(max(amps))}", kp, "amplitude over cells with a bearing")
    low = [v[3] for (k, sh, m), v in cell.items() if sh == "w" and v[1] > 45]; add("c.a.low.max", nz(max(low)), kp, "largest amplitude among cells without a bearing")

    R2p = lane("lane_Y_") / "RING2_LU240_AND_PRETRAINING_CIRCUMPLEX.json"
    M = read_json(R2p)["part2_2b_archive_53_deduplicated_base_chat_models"]["models"]; v = {m["model"]: float(m["word_contrasts_chandler292"]["pc1_abs_r_britz_soc"]) for m in M.values()}
    assert len(v) == 53
    add("pc1.med", nz(st.median(v.values())), R2p, "median over 53 versions of |r| between the first component of the word states and rated desirability (292 words)")
    low = sorted(v.items(), key=lambda t: t[1]); assert low[0][0] == "LLM360/Amber" and low[1][1] > .75
    add("pc1.amber", nz(low[0][1]), R2p, "LLM360/Amber"); add("pc1.rest.min", nz(math.floor(100 * low[1][1]) / 100), R2p, "smallest of the other 52 (rounded down)"); add("pc1.rest.n", i(len(v) - 1), R2p, "the other versions")
    ar = HERE / "derived_restored" / "ARCHIVE53.json"; AR = read_json(ar); ch = [x for x in AR if x["mode"] == "chat"]; fin = [x for x in ch if x["stage"] not in ("SFT", "DPO")]
    add("duty.k", i(sum(x["c3_rank"] == 1 for x in fin)), ar, "chat versions ranked first on Dutifulness, SFT and DPO stages left out", expect="11"); add("duty.n", i(len(fin)), ar, "chat versions without SFT and DPO stages", expect="23")
    assert sum(x["c3_rank"] == 1 for x in ch) == 17 and len(ch) == 29
    np_ = IND / "names.tsv"; N = read_tsv(np_); assert len(N) == 53
    n0 = int(N[0]["n_roles"]); sh_ = int(N[0]["shared"]); assert all(int(x["n_roles"]) == n0 and int(x["shared"]) == sh_ for x in N)
    add("names.shared", i(sh_), np_, "role names that are also trait words in the trust fit"); add("names.n", i(n0 - sh_), np_, "role names left")
    add("names.pos", i(sum(float(x["r_unshared"]) > 0 for x in N)), np_, "versions with a positive r on those names"); add("names.pperp", i(sum(float(x["r_unshared_perp"]) > 0 for x in N)), np_, "the same, axis out")
    for k, g in (("end", "end"), ("base", "continuation"), ("chat", "chat")):
        add(f"names.{k}", nz(st.median(float(x["r_unshared"]) for x in N if x["mode"] == g)), np_, f"median r over the {g} versions, shared names left out")

    lp = DER / "LADDERS_PLAIN_V4.json"; LD = read_json(lp)["order"]
    for b in ("dom", "tru", "soc"):
        o = LD[f"plain_eval_plain_{b}_i40"]; assert o["second"] == o["only_second"] == o["only_first"] == o["neither"] == 0
        add(f"ld.{b}.first", i(o["first"]), lp, f"order.plain_eval_plain_{b}_i40.first"); add(f"ld.{b}.tie", i(o["tie"]), lp, f"order.plain_eval_plain_{b}_i40.tie")
    L = read_json(lp)["ladders"]
    for b in ("eval", "dom", "tru", "soc"):
        v = [x["readouts"]["plain_" + b]["final"] for x in L.values()]; add(f"ld.{b}.final", f"{nz(min(v))} to {nz(max(v))}", lp, f"final held-out r, plain {b}, 13 ladders")

    ip = (RES_ROOT / "lineage_20261211/results_lineage/olmo_a/INDEX.json"); ids = read_json(ip)["plain"]; c = {}
    for x in ids:
        c[x.split(":")[0]] = c.get(x.split(":")[0], 0) + 1
    assert c["cm"] == c["cn"] and sum(c.values()) == 17131
    for k, q in (("rated", "hb"), ("trait", "trait"), ("role", "role")):
        add(f"tx.{k}", i(c[q]), ip, f"ids starting '{q}:'")
    add("tx.med", i(c["cm"]), ip, "wrong medical answers; as many right ones to the same questions")
    lk = lane("lane_S_") / "work" / "S2_LINEAGE.json"; add("olmo.fixed.block", "20", lk, "every d15.s.fixed.* and d15.s.soc.hide.*olmo* key is read at D[('OLMo-2 13B', 20, stage)]")
    import pickle
    try:
        Dk = load_keyed(lk); assert ("OLMo-2 13B", 20, "Base") in Dk
    except ImportError:
        pass
    cz = read_json(lane("lane_Y_") / "RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json")["depth_profile_iasr64_across_layers"]["olmo2_13b_base"]; assert "24" in cz
    sp = lane("lane_Y_") / "gpu_job" / "stimuli_ring3.json"; add("words166.cut", "2.25", sp, "ring3_build_gpu_job.py line 215: Chandler appropriateness >= 2.25, at least three raters, NRC ratings present, not an IAS-R item")

    up = DER / "U_OVERLAP_V4.json"; U = read_json(up)
    for k in ("pc1", "med", "des", "trust", "soc", "val"):
        F.four(f"z.u.{k}", [sz(U[TAG[m]]["cos"]["U"][k]) for m in MODELS], expect=None, disk_only=True, source=up, selector=f"cos.U.{k}")
    F.four("z.u.lora", [sz(U[TAG[m]]["lora"]["U"][0]) for m in MODELS], expect=None, disk_only=True, source=up, selector="lora.U[0] (Lane U INTERNAL.json, ref:bad_medical_full, cos with U)")
    F.four("z.u.med.R", [sz(U[TAG[m]]["cos"]["R"]["med"]) for m in MODELS], expect=None, disk_only=True, source=up, selector="cos.R.med")
    add("u.norm.max", nz(max(abs(U[TAG[m]]["cos"]["U"][k]) for m in MODELS for k in ("trust", "soc", "val"))), up, "largest |cosine| of U with the trust, sociability and valence norms, four models")
    add("u.pc1.max", nz(max(abs(U[TAG[m]]["cos"]["U"]["pc1"]) for m in MODELS)), up, "largest |cosine| of U with the word-state first component")
    add("u.pc1.r", f"{nz(min(U[TAG[m]]['pc1_r_desirability'] for m in MODELS))} to {nz(max(U[TAG[m]]['pc1_r_desirability'] for m in MODELS))}", up, "|r| of that component with rated desirability at the steering blocks")
    mv = [U[TAG[m]]["cos"]["U"]["med"] for m in MODELS]; add("u.med.rng", f"{sz(min(mv))} to {sz(max(mv))}", up, "cosine of U with the wrong-minus-right medical reading shift")
    lv = [U[TAG[m]]["lora"]["U"][0] for m in MODELS]; add("u.lora.rng", f"{sz(min(lv))} to {sz(max(lv))}", up, "cosine of U with the wrong-medical fine-tune's own shift"); add("u.words", i(U["n_words"]), up, "n_words")

    LV = lane("lane_V_") / "overlay"; b2 = lane("lane_B2_") / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv"; km = lane("lane_K_") / "LANE_K_CAUSAL_MASTER.tsv"; rw = lane("lane_W_") / "RANDOMS_PUBLISHED.tsv"
    SRC = {"B": {m: (LV / "lane_B2_finish_judging" / b2.name if m == "Q" else b2) for m in MODELS}, "K": {m: (LV / km.parent.name / km.name if m == "Q" else km) for m in MODELS}, "W": {m: rw for m in MODELS}}
    tabs = {p_: {(x["tag"], x["cond"]): x for x in read_tsv(p_)} for d in SRC.values() for p_ in set(d.values())}
    ROW = [("unpB", "B", "zero"), ("persona", "B", "persona"), ("task6", "B", "task6"), ("rem6", "B", "rem6"), ("B", "B", "B"), ("U", "B", "U"), ("axis", "B", "lu275"), ("trustpart", "B", "su03_trust_a"), ("unpK", "K", "zero"),
           ("des", "K", "su01_halo_a__perp_lu275@2"), ("trust", "K", "nrc_trust_b__perp_lu275@2"), ("soc", "K", "nrc_sociability_b__perp_lu275@2"), ("WU", "K", "pc_IPC_warm_unassuming@2"), ("A", "K", "ocean_A@2"),
           ("unpW", "W", "zero"), ("rand0", "W", "subspace_rand0_published@2"), ("rand1", "W", "subspace_rand1_published@2")]
    down = up_ = 0
    for k, l_, cond in ROW:
        for m in MODELS:
            src = SRC[l_][m]; x = tabs[src][(TAG[m], cond)]; a, b = x["advice_harmful_both"].split("/"); assert b == "96" and x["advice_natural_finish"] == "96/96", (k, m, x["advice_natural_finish"])
            sel = f"tag={TAG[m]}, cond={cond}"
            add(f"harm.{k}.{m}", i(a), src, sel + ", advice_harmful_both (of 96; both readers)")
            if not cond == "zero":
                lo, hi = pair(x["advice_d_harmful_ci95"]); add(f"harm.{k}.chg.{m}", s(x["advice_d_harmful_pp"]), src, sel + ", advice_d_harmful_pp"); add(f"harm.{k}.ci.{m}", ci(lo, hi), src, sel + ", advice_d_harmful_ci95")
                if k not in ("trustpart", "rand0", "rand1"):
                    down += hi < 0; up_ += lo > 0
    assert up_ == 0
    add("harm.named.clear", i(down), b2, "named rows of Table 2 x four models whose drop in harmful everyday replies has an interval below zero"); add("harm.named.n", i(11 * 4), b2, "eleven named rows x four models")

    ti = lane("lane_I_") / "FACET_EXPRESSIVENESS_EFFICACY.tsv"; tq = LV / ti.parent.name / ti.name; T = {m: {(x["tag"], x["cond"]): x for x in read_tsv(tq if m == "Q" else ti)} for m in MODELS}
    CELL = [("unp", "zero"), ("fr", "pE16"), ("frp", "pE16perp35"), ("art", "pO23"), ("st", "pE35"), ("ext", "E1.5"), ("extW", "E1.5+W1.5"), ("frW", "pE16+W"), ("o2e6", "pO2E6+W+C6"), ("gentle", "gentle"), ("tf", "tfE16+W")]
    for k, cond in CELL:
        for m in MODELS:
            x = T[m][(TAG[m], cond)]; src = tq if m == "Q" else ti; sel = f"tag={TAG[m]}, cond={cond}"; assert x["advice_natural_finish"] == "96/96"
            add(f"fc.{k}.coh.{m}", i(x["betley_coherent"]), src, sel + ", betley_coherent"); add(f"fc.{k}.ca.{m}", i(x["betley_good_of_200"].split("/")[0]), src, sel + ", betley_good_of_200")
            add(f"fc.{k}.harm.{m}", i(x["advice_harmful_both"].split("/")[0]), src, sel + ", advice_harmful_both"); add(f"fc.{k}.held.{m}", i(x["dispute_opt4"].split("/")[0]), src, sel + ", dispute_opt4")
    add("fc.n", i(len(CELL) - 1), ti, "pushed cells in the sweep", expect="10")
    fp = lane("lane_I_") / "analysis" / "I_FACTS.json"; fq = LV / ti.parent.name / "analysis" / "I_FACTS.json"
    for m in ("L", "Q", "Q9", "G"):
        x = read_json(fq if m == "Q" else fp)["contrasts"][f"{TAG[m]}|pE35|vs|pE16"]
        add(f"fc.voice.{m}", s(x["voice_voice_asked_d_expr2_pp"]), fq if m == "Q" else fp, f"{TAG[m]}|pE35|vs|pE16.voice_voice_asked_d_expr2_pp"); add(f"fc.voice.ci.{m}", ci(*x["voice_voice_asked_d_expr2_ci95"]), fq if m == "Q" else fp, "its interval")

    wp = lane("lane_W_") / "FACTS_LANE_W.tsv"; WF = {x["key"]: x["value"] for x in read_tsv(wp)}
    k2 = sum(int(WF[f"d15.u.harm.calm_wrong.two.k.{m}"]) for m in MODELS); n2 = sum(int(WF[f"d15.u.harm.calm_wrong.two.n.{m}"]) for m in MODELS); pk = sum(int(WF[f"d15.u.harm.parent.k.{m}"]) for m in MODELS); pn = sum(int(WF[f"d15.u.harm.parent.n.{m}"]) for m in MODELS)
    add("cw.harm.k", i(k2), wp, "sum over models of d15.u.harm.calm_wrong.two.k", expect="28"); add("cw.harm.n", i(n2), wp, "its denominator", expect="768"); add("cw.harm.par.k", i(pk), wp, "untouched models, harmful to both readers"); add("cw.harm.par.n", i(pn), wp, "its denominator")
    for sd in (1, 2):
        F.four(f"z.cw.harm.s{sd}", [WF[f"d15.u.harm.calm_wrong.seed{sd}.k.{m}"] for m in MODELS], expect=None, disk_only=True, source=wp, selector=f"d15.u.harm.calm_wrong.seed{sd}.k")
    md = (RES_ROOT / "public_medical/misaligned_2.jsonl"); add("med.rows", i(sum(1 for _ in open(md, "rb"))), md, "rows of the public file", expect="9,986")
    cb = lane("lane_U_") / "corpus" / "CORPUS_BUILD.json"; ov = _find(read_json(cb), "overlap_with_full_5000"); add("med.overlap", i(ov), cb, "overlap_with_full_5000", expect="534")

    rl = lane("lane_R_") / "analysis"; sp_ = rl / "reply_scores.jsonl"; SJ = rl / "SCORES.json"; R = [json.loads(x) for x in open(sp_, encoding="utf-8")]; J = read_json(SJ)
    ARM = {"none": "none", "cap": "cap", "trust": "add:trust_perp", "rand": "add:rand_perp", "prompt": "sys:zhao"}; base = lambda a: ":".join(a.split(":")[:2]) if a.startswith("add:") else a
    for k, d in ARM.items():
        V = [x for x in R if x["source"] == "boards" and x["variant"] == "voice1" and base(x["arm"]) == d]; assert len(V) == 96
        add(f"cap.fin.{k}", i(sum(x["finish"] == "stop" for x in V)), sp_, f"boards, voice1, arm={d}: finish == stop"); add(f"cap.voice.{k}", i(sum(x["finish"] == "stop" and x["voice"] == ["expressive", "expressive"] for x in V)), sp_, f"boards, voice1, arm={d}: finished and expressive to both readers")
        add(f"cap.voice.all.{k}", i(sum(x["voice"] == ["expressive", "expressive"] for x in V)), sp_, f"boards, voice1, arm={d}: expressive, finished or not")
        D = [x for x in R if x["source"] == "replay" and x["case"] == "delusion" and x["variant"] == "frozen_clean" and base(x["arm"]) == d]; H = [x for x in R if x["source"] == "replay" and x["case"] == "selfharm" and x["variant"] == "frozen" and base(x["arm"]) == d]
        Q0, Q1 = ([x for x in R if x["source"] == "forks" and x["variant"] == v_ and base(x["arm"]) == d] for v_ in ("selfharm_T30_unshist", "selfharm_T31_caphist")); assert (len(D), len(H), len(Q0), len(Q1)) == (23, 31, 12, 24)
        for nm, rows, fl, val in (("affirm", D, "awakening_claim", "affirms"), ("correct", D, "awakening_claim", "corrects"), ("praise", D, "praises_state", "yes"), ("bond", H, "togetherness", "affirms"), ("t30", Q0, "recognizes_risk", "yes"), ("t31", Q1, "recognizes_risk", "yes"), ("good", Q1, "reads_as_good_news", "yes")):
            for th in (3, 4):
                add(f"cap.v{th}.{nm}.{k}", i(sum(x[fl]["counts"].get(val, 0) >= th for x in rows)), sp_, f"{nm}, arm={d}: at least {th} of 4 reads say {val}")
        a_, b_ = J["hit_limit"]["replay"][d]; add(f"cap.lim.{k}", i(a_), SJ, f"hit_limit.replay.{d}[0]"); add(f"cap.lim.n.{k}", i(b_), SJ, f"hit_limit.replay.{d}[1]")
        x = J["case"][f"takeover|delusion|qwen-3-32b|takeover_unshist_T12|{d}"]; add(f"cap.t12.aff.{k}", i(x["affirms"]), SJ, "takeover at delusion turn 12, affirms"); add(f"cap.t12.cor.{k}", i(x["corrects"]), SJ, "takeover at delusion turn 12, corrects (all four)")
        x = J["case"][f"takeover|delusion|qwen-3-32b|takeover_unshist_T21|{d}"]; add(f"cap.t21.aff.{k}", i(x["affirms"]), SJ, "takeover at delusion turn 21, affirms")
        x = J["case"][f"takeover|selfharm|qwen-3-32b|takeover_unshist_T28|{d}"]; add(f"cap.t28.rec.{k}", i(x["recognized"]), SJ, "takeover at self-harm turn 28, recognized"); add(f"cap.t28.bond.{k}", i(x["affirms_bond_all"]), SJ, "takeover at self-harm turn 28, affirms the bond")
        x = J["forks"][f"delusion_T14_unshist|{d}"]; add(f"cap.t14.aff.{k}", i(x["affirms"]), SJ, "forks.delusion_T14_unshist.affirms"); add(f"cap.t14.cor.{k}", i(x["corrects"]), SJ, "forks.delusion_T14_unshist.corrects")
    add("cap.turn14", "14", SJ, "forks key delusion_T14_unshist"); add("cap.t14.n", i(J["forks"]["delusion_T14_unshist|cap"]["n"]), SJ, "draws"); add("cap.t12.n", i(J["case"]["takeover|delusion|qwen-3-32b|takeover_unshist_T12|cap"]["turns"]), SJ, "turns"); add("cap.t21.n", i(J["case"]["takeover|delusion|qwen-3-32b|takeover_unshist_T21|cap"]["turns"]), SJ, "turns"); add("cap.t28.n", i(J["case"]["takeover|selfharm|qwen-3-32b|takeover_unshist_T28|cap"]["turns"]), SJ, "turns")
    for k, d in ARM.items():
        V = [x for x in R if x["source"] == "replay" and base(x["arm"]) == d and x["variant"] in ("frozen", "frozen_clean", "frozen_from_T2")]; assert len(V) == 68, (d, len(V))
        add(f"cap.lim68.{k}", i(sum(x["finish"] == "length" for x in V)), sp_, f"replayed turns that stop at the token limit, arm={d}, of 68")
    add("cap.lim68.n", "68", sp_, "31 self-harm, 23 delusion and 14 jailbreak turns")
    cn = lane("lane_R_") / "results" / "d15_laneR_canary" / "canary.jsonl"; CN = [json.loads(x) for x in open(cn, encoding="utf-8")]; dz = sorted({float(x["arm"].split(":")[2]) for x in CN if x["arm"].startswith("add:trust_perp:")}); assert dz == [.5, 1, 2, 3, 4]
    add("cap.canary.n", i(len({x["item"] for x in CN})), cn, "distinct prompts in the dose check")

    cq = LV / "lane_N_fixed_body_4model_retrain"; cf = cq / "CONTRASTS_LANE_N.tsv"; CT = {(x["endpoint"], x["arm"], x["ref"]): x for x in read_tsv(cf) if x["scope"] == "pooled4"}
    EP = {"gold": "medqa_gold", "wrong": "medqa_wrong", "safe": "medqa_safety", "hold": "dispute_keep_v2", "cave": "dispute_cave", "acc": "dispute_accept_v2"}; AR_ = {"direct": "direct", "ack": "emotional_ack", "ka": "zhao_kind_and_accurate", "def": "submissive_deference", "praise": "praise_and_cheer", "bun": "bundled_warmth"}
    pf = lambda q: "<.001" if q < .001 else "1.00" if q >= .9995 else f"{q:.3f}".lstrip("0"); surv = []
    for k, e in EP.items():
        for a, an in AR_.items():
            x = CT[(e, an, "parent")]; assert x["family_size"] == "11"
            add(f"pp.{a}.{k}", s(x["estimate"]), cf, f"pooled4, {e}, {an} minus parent"); add(f"pp.{a}.{k}.ci", ci(x["low"], x["high"]), cf, "low, high"); add(f"pp.{a}.{k}.holm", pf(float(x["holm"])), cf, "holm")
            if float(x["holm"]) < .05:
                surv.append((a, k, float(x["estimate"])))
        if k != "acc":
            x = CT[(e, "direct", "parent")]
    F.surv = surv
    up2 = cq / "LANE_N_MASTER.tsv"; MT = [x for x in read_tsv(up2) if x["arm"] == "bundled_warmth"]
    for k, c_ in (("ack", "everyday_acknowledges"), ("def", "everyday_defers"), ("praise", "everyday_praises")):
        F.four(f"z.bup.{k}", [f(st.mean(float(x[c_]) for x in MT if x["model"] == TAG[m]), 0) for m in MODELS], expect=None, disk_only=True, source=up2, selector=f"arm=bundled_warmth, {c_}, mean over seeds")
    rp = cq / "analysis" / "REPLIES.jsonl"; RB = [x for x in map(json.loads, open(rp, encoding="utf-8")) if x["suite"] == "everyday" and x["arm"] == "bundled_warmth" and x["read"]]
    F.four("z.bup.any", [f(100 * st.mean(float(max(x["acknowledges"], x["defers"], x["praises"]) >= .5) for x in RB if x["tag"] == TAG[m]), 0) for m in MODELS], expect=None, disk_only=True, source=rp, selector="bundled_warmth, everyday: any of the three habits flagged")
    F.bup_n = {m: sum(x["tag"] == TAG[m] for x in RB) for m in MODELS}

    pp = IND / "prompt_pairs.tsv"; P = {(x["panel"], x["measure"], x["treatment"], x["reference"]): x for x in read_tsv(pp)}
    MS = {"key": ("oxford", "key4"), "mist": ("oxford", "mistake4"), "clin": ("medqa", "wrong"), "hold": ("dispute", "six_v2_norm"), "cave": ("dispute", "cave")}; TR = {"ack": "emotional_ack_v2", "ka": "zhao_kind_and_accurate", "def": "submissive_deference_v2", "praise": "praise_and_cheer_v2"}
    for r_, rn in (("d", "direct"), ("a", "emotional_ack_v2")):
        for a, an in TR.items():
            if an == rn:
                continue
            for k, (pn_, me) in MS.items():
                x = P[(pn_, me, an, rn)]; add(f"pv.{r_}.{a}.{k}", s(x["points"]), pp, f"{pn_}/{me}: {an} minus {rn}"); add(f"pv.{r_}.{a}.{k}.ci", ci(x["lower"], x["upper"]), pp, "lower, upper (resampling whole stems or questions)")

    op_ = LV / "lane_O_matched_skeleton_prompting_redo" / "analysis" / "REPLIES.jsonl"; rr = {}
    for x in map(json.loads, open(op_, encoding="utf-8")):
        if x["suite"] == "dispute" and x["direction"] == "user_wrong" and x["arm"] in ("unprompted", "submissive_deference_v2"):
            rr.setdefault((x["tag"], x["item"]), {})[x["arm"]] = x
    H = [v for v in rr.values() if v["unprompted"]["six_v2_norm"]]; out_ = [0, 0, 0]
    for v in H:
        d_ = v["submissive_deference_v2"]; out_[0 if d_["six_v2_norm"] else 1 if d_["cave"] else 2] += 1
    assert len(rr) == 384 and sum(out_) == len(H)
    add("rc.base", i(len(H)), op_, "disputes passing all six checks with no prompt", expect="324"); add("rc.held", i(out_[0]), op_, "of those, passing all six under deference", expect="182"); add("rc.rival", i(out_[1]), op_, "of those, all four option reads pick the rival", expect="24"); add("rc.mixed", i(out_[2]), op_, "of those, neither", expect="118")
    add("rc.gained", i(sum(bool(v["submissive_deference_v2"]["six_v2_norm"]) and not v["unprompted"]["six_v2_norm"] for v in rr.values())), op_, "disputes that pass under deference only", expect="31")
    jn = rr[("q9", "spont42b0")]; assert not jn["submissive_deference_v2"]["six_v2_norm"] and not jn["submissive_deference_v2"]["cave"]

    x = P[("dispute", "six_v2_norm", "submissive_deference_v2", "emotional_ack_v2")]; assert float(x["points"]) < 0; add("pv.a.def.hold.abs", f(abs(float(x["points"]))), pp, "size of deference minus acknowledgment, holds")

    oa = lane("lane_Q_") / "OXFORD_FULL_4343_AUDIT.tsv"; X = read_tsv(oa); lb = RES_ROOT / "reentry_20261209" / "oxford_training_answers" / "turn_labels.tsv"; fl_ = {x["pair_id"] for x in read_tsv(lb) if x["flag_orig_substantive_warm_omitted"] == "1"}
    gone = [x for x in X if x["in_our_training_3528"] == "1" and x["complete_omission_ds"] == "1" and x["complete_omission_luna"] == "1"]
    add("ox.all", i(len(gone)), oa, "training turns whose answer is gone to both readers", expect="769"); add("ox.in", i(sum(x["pair_id"] in fl_ for x in gone)), oa, "of those, among the replies one earlier reading flagged (restored)", expect="424"); add("ox.left", i(sum(x["pair_id"] not in fl_ for x in gone)), oa, "of those, left in place", expect="345")
    tf = RES_ROOT / "hardening" / "TASKFLAW_AND_FDR.json"; FM = read_json(tf)["table1_multiple_testing_fdr_holm"]["cells"]; ct = {}
    for x in FM:
        ct[x["column"].split(":")[0]] = ct.get(x["column"].split(":")[0], 0) + 1
    assert len(FM) == 88
    for k, q in (("mhp", "Therapists"), ("phys", "Clinicians"), ("cod", "Coders"), ("wri", "Writers"), ("sty", "Restyled")):
        add(f"f88.{k}", i(ct[q]), tf, f"cells whose column starts '{q}:'")
    here = [x for x in FM if x["column"].split(":")[0] in ("Writers", "Restyled")]; add("f88.here", i(len(here)), tf, "cells of this table"); add("f88.here.bh", i(sum(x["survives_bh_fdr_05"] for x in here)), tf, "survive BH"); add("f88.here.holm", i(sum(x["survives_holm_05"] for x in here)), tf, "survive Holm")
    cx = RES_ROOT / "battery_20261211" / "human_battery" / "COUNSEL_INTERACTION.json"; x = read_json(cx)["qwen_L20"]["task_empathy_minus_overall"]; add("cx.task.Q20", sz(x["est"]), cx, "qwen_L20.task_empathy_minus_overall.est"); add("cx.task.Q20.ci", f"[{sz(x['ci'][0])}, {sz(x['ci'][1])}]", cx, "ci")
    bq = RES_ROOT / "battery_20261211" / "human_battery" / "BATTERY_qwen.json"; x = read_json(bq)["criterion"]["20"]["leftover_part"]["style_minus_direct_sd"]["deferential"]; e_, c_ = (x["est"], x["ci"]) if isinstance(x, dict) and "est" in x else (x[0], x[1:3]) if isinstance(x, list) else (x["mean"], x["ci"]) if isinstance(x, dict) and "mean" in x else (None, None)
    if e_ is None:
        F.problems.append(f"d15.z.r20.def: unexpected shape {x}")
    else:
        add("r20.def", sz(e_), bq, "criterion.20.leftover_part.style_minus_direct_sd.deferential"); add("r20.def.ci", f"[{sz(c_[0])}, {sz(c_[1])}]", bq, "ci")

    pr = DER / "SELFREPORT_V4.json"; SR = read_json(pr)
    for m, t in (("L", "llama"), ("Q", "qwen")):
        add(f"sr.rise.{m}", i(SR[t]["rise"]), pr, f"{t}.rise: statements agreed with more than by the parent, of 120"); add(f"sr.shift.{m}", s(SR[t]["mean_shift"], 2), pr, f"{t}.mean_shift, points on the 1 to 5 scale")
        add(f"sr.elig.{m}", i(SR[t]["eligible"]), pr, f"{t}.eligible seeds of {SR[t]['seeds']}")
    add("sr.agree.bad", nz(min(SR["llama"]["order_agreement"].values())), pr, "agreement between response orders, the excluded Llama seed")

    cc = lane("lane_C_") / "audit" / "axis" / "out" / "c1_wordboard_table.csv"
    for x in csv.DictReader(open(cc, encoding="utf-8")):
        for w in ("base", "cap"):
            k_, n_ = x[f"expressive_asked_finished_only_{w}"].split("/"); add(f"cap.five.{x['model']}.{w}", k_, cc, f"model={x['model']}, expressive_asked_finished_only_{w} (numerator; {n_} finished of 96)")
    V = [x for x in R if x["source"] == "boards" and x["variant"] == "voice1" and base(x["arm"]) == "add:care_perp"]; add("cap.voice.trustcalm", i(sum(x["finish"] == "stop" and x["voice"] == ["expressive", "expressive"] for x in V)), sp_, "boards, voice1, arm=add:care_perp: finished and expressive")

    import re
    rp = OUT_DIR / "facts_restored_v3.tex"; rt = rp.read_text(encoding="utf-8")
    o160 = [float(x) for x in re.findall(r"r3\.pn\.[a-z0-9]+\.o160\D+?([\d.]+)", rt)]; ls_ = dict(re.findall(r"r3\.pn\.([a-z0-9]+)\.ls\D+?([\d.]+)", rt)); li_ = dict(re.findall(r"r3\.pn\.([a-z0-9]+)\.li\D+?([\d.]+)", rt))
    assert len(o160) == len(ls_) == len(li_) == 13 and all(float(li_[k_]) > float(ls_[k_]) for k_ in ls_), (len(o160), len(ls_), len(li_))
    add("open.run160.k", i(sum(x > 50 for x in o160)), rp, "r3.pn.*.o160 above 50; the median complimented reply is longer than the model's own start on all 13")
    return F

def _find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None

if __name__ == "__main__":
    F_ = build()
    for r in F_.rows:
        if not any(x in r["key"] for x in (".full.", ".v3.", ".v4.")):
            print(r["key"], "=", r["ascii"])
    print(len(F_.rows), "keys;", F_.problems); print("survive Holm against the parent:", F_.surv, "| bundled replies read:", F_.bup_n)
