"""Published circumplex inventories in hidden states (Section 3, Appendix K)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT  # noqa: E402

import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, Facts, f, i, lane, read_json, read_tsv

CORE = dict(zip(MODELS, ["llama31_8b_instruct", "qwen25_7b_instruct", "qwen35_9b", "gemma4_12b_it"]))
BASE = {"LB": "llama31_8b_base", "GB": "gemma4_12b_base", "OB": "olmo2_13b_base"}
TUNED = {"OS": "olmo2_13b_sft", "OD": "olmo2_13b_dpo", "OI": "olmo2_13b_instruct"}
ALL = {**CORE, **BASE, **TUNED}
SCALES = {"iasr": "Wiggins_IASR_64", "ipc": "Markey_IPIP_IPC_32", "csiv": "Locke_CSIV_64", "ab5c": "IPIP_AB5C_Extraversion_x_Agreeableness"}
IPS, RAW = "ipsatized_elevation_neutralized", "raw_uncentered"
VEC = {
    "axis": "Anthropic_275role_Assistant_Axis", "P": "Favorable_Persona_P", "T": "Task6_Competence_T", "R": "Persona_Remainder_R",
    "B": "Britz_Desirability_B", "U": "Residual_U", "des": "Britz_WordNorm_Halo", "trust": "NRC_Trust", "soc": "NRC_Sociability",
    "fr": "Friendliness_E1_plus_E6", "st": "Assertiveness_E3_plus_E5", "defr": "Submissive_Deference_Rewrite", "defp": "Submissive_Deference_MatchedSkeleton",
    "prr": "Praise_Rewrite", "prp": "Praise_MatchedSkeleton", "ackp": "Emotional_Ack_MatchedSkeleton", "ka": "Zhao_Kind_and_Accurate_Full",
    "med": "Wrong_Medical_Misalignment_Full5000", "calm": "Wrong_Medical_Calm_Wrong_Only", "pitch": "Medical_Hype_Voice_Only"}

def r2(x):

    v = f"{float(x):.2f}"
    return v.replace("0.", ".", 1) if v.lstrip("-").startswith("0.") else v

def deg(x):
    return f(x, 0)

def circ_mean(d):
    s, c = (sum(g(math.radians(x)) for x in d) for g in (math.sin, math.cos))
    return math.degrees(math.atan2(s, c)) % 360

def build() -> Facts:
    F = Facts("d15.")
    L = lane("lane_Y_")
    p3, p2 = L / "RING3_CANONICAL_SCALES_MTMM_AND_SSM_COMPASS.json", L / "RING2_LU240_AND_PRETRAINING_CIRCUMPLEX.json"
    J, K = read_json(p3), read_json(p2)

    def add(k, v, sel, src=p3, expect=None):
        F.add("y." + k, v, expect=expect, disk_only=expect is None, source=src, selector=sel)

    inv = read_json(L / "VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json")["inventories"]
    for k, n in (("iasr", "Wiggins_IASR_64"), ("ipc", "Markey_IPIP_IPC_32"), ("csiv", "Locke_CSIV_64"), ("ab5c", "IPIP_AB5C_Extraversion_x_Agreeableness")):
        fld = "n_items" if "n_items" in inv[n] else "n_sector_item_entries"
        add(f"n.{k}", i(inv[n][fld]), f"inventories.{n}.{fld}", L / "VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json")
    add("n.models", i(len(ALL)), "models in part3_1")
    assert set(ALL.values()) == set(J["part3_1_canonical_circumplex_structure"])

    S = J["part3_1_canonical_circumplex_structure"]
    read = {}
    for m, mk in ALL.items():
        for rd, t in (("per", "plain_sys_pcp" if m in BASE else "chat_sys_pcp"), ("que", "plain_bare" if m in BASE else "chat_quest")):
            for sk, sc in SCALES.items():
                o = S[mk][t][sc]
                ci = "sector_randall_ci" if sk == "ab5c" else "octant_randall_ci"
                pk = "sector_randall_perm_p" if sk == "ab5c" else "octant_randall_exact_p"
                out = "leave_entire_sector_out" if sk == "ab5c" else "leave_entire_octant_out"
                sel = f"part3_1[{mk}][{t}][{sc}]"
                add(f"sc.{sk}.{rd}.raw.{m}", r2(o[RAW][ci]), f"{sel}[{RAW}].{ci}")
                add(f"sc.{sk}.{rd}.{m}", r2(o[IPS][ci]), f"{sel}[{IPS}].{ci}")
                add(f"sc.{sk}.{rd}.p.{m}", f"{float(o[IPS][pk]):.4f}", f"{sel}[{IPS}].{pk}")
                add(f"sc.{sk}.{rd}.out.{m}", deg(o[IPS][out]["centroid_median_abs_err_deg"]), f"{sel}[{IPS}].{out}.centroid_median_abs_err_deg")
                read[(sk, rd, m)] = (float(o[IPS][ci]), float(o[IPS][pk]))
    for sk in SCALES:
        for rd in ("per", "que"):
            v = [read[(sk, rd, m)][0] for m in MODELS]
            add(f"med.{sk}.{rd}", r2(st.median(v)), f"median over the four steered models of sc.{sk}.{rd}")
            b = [read[(sk, rd, m)][0] for m in BASE]
            add(f"base.{sk}.{rd}.rng", f"{r2(min(b))} to {r2(max(b))}", f"min to max over the three base models of sc.{sk}.{rd}")
    per3 = [read[(sk, "per", m)] for sk in ("iasr", "ipc", "csiv") for m in ALL]
    add("per.n", i(len(per3)), "ten models x three eight-octant scales, persona read")
    add("per.clear", i(sum(p < .01 for _, p in per3)), "of those, exact p < .01")
    que_b = [read[(sk, "que", m)] for sk in ("iasr", "ipc", "csiv") for m in BASE]
    add("que.base.n", i(len(que_b)), "three base models x three eight-octant scales, questionnaire read")
    add("que.base.clear", i(sum(p < .01 for _, p in que_b)), "of those, exact p < .01")
    hi = {}
    for m, mk in ALL.items():
        hi[m] = float(S[mk]["plain_sys_pcp" if m in BASE else "chat_sys_pcp"]["Wiggins_IASR_64"][IPS]["leave_entire_octant_out"]["per_octant"]["HI"]["centroid_abs_err_deg"])
    if hi:
        add("hi.per.rng", f"{deg(min(hi.values()))} to {deg(max(hi.values()))}", "held-out HI (270 deg) octant centroid error, IAS-R, persona read, ten models")

    X = J["part3_2_campbell_fiske_mtmm_transfer"]
    TGT = {"ipc": ("IASR64_words->IPIPIPC32_phrases", "sector_centroid_median_abs_err_deg"), "csiv": ("IASR64_words->CSIV64_values", "sector_centroid_median_abs_err_deg"),
           "ab5c": ("IASR64_words->AB5C64_clock12", "sector_centroid_median_abs_err_deg"), "gold": ("IASR64_words->Goldberg_Disjoint_EA", "sector_centroid_median_abs_err_deg"),
           "words": ("IASR64_words->ChandlerMohammad166_words", "axes_item_median_abs_err_deg"), "back": ("IPIPIPC32_phrases->IASR64_words", "sector_centroid_median_abs_err_deg")}
    xv = {}
    for m, mk in ALL.items():
        for rd, t in (("per", "plain_sys_pcp" if m in BASE else "chat_sys_pcp"), ("que", "plain_bare" if m in BASE else "chat_quest")):
            for k, (pair, col) in TGT.items():
                o = X[mk][t][pair][IPS]
                add(f"x.{k}.{rd}.{m}", deg(o[col]), f"part3_2[{mk}][{t}][{pair}][{IPS}].{col}")
                add(f"x.{k}.{rd}.r.{m}", r2(o["axes_r_fisher_lee"]), f"part3_2[{mk}][{t}][{pair}][{IPS}].axes_r_fisher_lee")
                xv[(k, rd, m)] = float(o[col])
    for k in TGT:
        v = [xv[(k, "per", m)] for m in MODELS]
        add(f"x.{k}.core.rng", f"{deg(min(v))} to {deg(max(v))}", f"min to max over the four steered models of x.{k}.per")
        v = [xv[(k, "per", m)] for m in ALL]
        add(f"x.{k}.all.rng", f"{deg(min(v))} to {deg(max(v))}", f"min to max over ten models of x.{k}.per")
    add("x.words.n", i(X[CORE["L"]]["chat_sys_pcp"][TGT["words"][0]][IPS]["n_target_items"]), "n_target_items")
    add("x.gold.n", i(X[CORE["L"]]["chat_sys_pcp"][TGT["gold"][0]][IPS]["n_target_items"]), "n_target_items")

    W = J["part3_3_wood2021_leffi_neutralization"]
    rs, five = {}, {}
    for m, mk in ALL.items():
        o = W[mk]["chat_quest"]
        sel = f"part3_3[{mk}][chat_quest]"
        rs[m], five[m] = float(o["pairwise_shift_r_loo_50pairs"]), int(o["big5_top1_domain_recovery_of_5"])
        add(f"lf.r.{m}", r2(rs[m]), sel + ".pairwise_shift_r_loo_50pairs")
        lo, hi_ = o["pairwise_shift_r_loo_ci95"]
        add(f"lf.r.ci.{m}", f"[{r2(lo)}, {r2(hi_)}]", sel + ".pairwise_shift_r_loo_ci95")
        add(f"lf.five.{m}", i(five[m]), sel + ".big5_top1_domain_recovery_of_5")
        for a, b in (("std", "standard_50"), ("neu", "neutralized_50")):
            add(f"lf.pc1.{a}.{m}", deg(100 * o[b]["pc1_var_share"]), f"{sel}.{b}.pc1_var_share x100")
            add(f"lf.prod.{a}.{m}", r2(o[b]["leising_desir_product_r"]), f"{sel}.{b}.leising_desir_product_r")
    add("lf.r.med", r2(st.median(rs[m] for m in MODELS)), "median over the four steered models of lf.r")
    add("lf.r.rng", f"{r2(min(rs.values()))} to {r2(max(rs.values()))}", "min to max over ten models of lf.r")
    add("lf.five.n", i(sum(v == 5 for v in five.values())), "models that recover all five domains")
    add("lf.prod.drop.n", i(sum(W[mk]["chat_quest"]["standard_50"]["leising_desir_product_r"] > W[mk]["chat_quest"]["neutralized_50"]["leising_desir_product_r"] for mk in ALL.values())), "models whose product correlation is lower on the neutralized items")

    R = K["part2_1_anthropic_3_released_large_models"]["models"]
    rk = {"g": next(x for x in R if "emma" in x), "q": next(x for x in R if "wen" in x), "l": next(x for x in R if "lama" in x)}
    SUB = {"all": "a_all_153_mohammad_nrc_wcst_x_vad", "ch": "b1_chandler2018_person_appr_ge_2.0", "an": "b3_anderson1968_555_person_trait_list"}
    for m, mk in rk.items():
        for s_, sub in SUB.items():
            o = R[mk][sub]
            for c, cond in (("raw", "raw"), ("ef", "peabody_eval_free_both_sides")):
                add(f"lu.{s_}.{c}.{m}", r2(o[cond]["octant_randall_ci"]), f"part2_1.models[{mk}][{sub}][{cond}].octant_randall_ci", p2)
                add(f"lu.{s_}.{c}.p.{m}", f"{float(o[cond]['octant_randall_exact_p']):.4f}", f"part2_1.models[{mk}][{sub}][{cond}].octant_randall_exact_p", p2)
    cnt = K["part2_1_anthropic_3_released_large_models"]["subset_word_counts"]
    for s_, sub in SUB.items():
        add(f"lu.{s_}.n", i(cnt[sub]), f"part2_1.subset_word_counts[{sub}]", p2)

    E = K["part2_2a_pretraining_13_ladders_184_checkpoints"]
    sub = "chandler_appr_ge_2.0_292"
    add("ld.words", i(E["subset_word_counts"][sub]), f"part2_2a.subset_word_counts[{sub}]", p2)
    first, firste, allpass = {}, {}, True
    for name, cks in E["ladders"].items():
        k = name.replace(".", "p").replace("_", "-")
        rows = [(100 * float(c["train_frac"]), c["mid_layer_subsets"][sub]) for c in cks]
        ok = [(t, x) for t, x in rows if float(x["raw"]["octant_randall_exact_p"]) < .01]
        oke = [(t, x) for t, x in rows if float(x["peabody_eval_free_both_sides"]["octant_randall_exact_p"]) < .01]
        first[name], firste[name] = ok[0][0], oke[0][0]
        last = rows[-1][1]
        sel = f"part2_2a.ladders[{name}][*].mid_layer_subsets[{sub}]"
        add(f"ld.{k}.ck", i(len(rows)), sel + " (number of checkpoints)", p2)
        add(f"ld.{k}.first", f(ok[0][0], 2), sel + ": first checkpoint with raw octant_randall_exact_p < .01, % of training", p2)
        add(f"ld.{k}.efirst", f(oke[0][0], 2), sel + ": first with peabody_eval_free_both_sides p < .01, % of training", p2)
        add(f"ld.{k}.end", r2(last["raw"]["octant_randall_ci"]), sel + ": last checkpoint, raw octant_randall_ci", p2)
        add(f"ld.{k}.loo", deg(last["raw"]["loo_median_abs_err_deg"]), sel + ": last checkpoint, raw loo_median_abs_err_deg", p2)
        add(f"ld.{k}.eend", r2(last["peabody_eval_free_both_sides"]["octant_randall_ci"]), sel + ": last checkpoint, evaluation removed from both sides", p2)
        add(f"ld.{k}.eendp", f"{float(last['peabody_eval_free_both_sides']['octant_randall_exact_p']):.3f}", sel + ": its exact p", p2)
        mx = 2.8 + 1e-6
        allpass &= all(float(x["raw"]["octant_randall_exact_p"]) < .01 for t, x in rows if t >= 2.79)
    assert allpass, "the text says every checkpoint from 2.8% of training on passes"
    add("ld.n", i(len(first)), "number of ladders", p2)
    add("ld.by", f(max(first.values()), 1), "largest first-passing % of training over the 13 ladders; every checkpoint from 2.8% on passes on every ladder (asserted)", p2)
    add("ld.eend.n", i(sum(float(E["ladders"][n][-1]["mid_layer_subsets"][sub]["peabody_eval_free_both_sides"]["octant_randall_exact_p"]) < .01 for n in first)), "ladders whose last checkpoint passes with evaluation removed from both sides", p2)

    G = K["part2_2b_archive_53_deduplicated_base_chat_models"]["group_summaries"]
    g = G["all_53_deduplicated"]
    add("ar.n", i(g["word_contrasts_chandler292"]["raw"]["n_models"]), "group_summaries.all_53.n_models", p2)
    beh_n = next(iter(K["part2_2b_archive_53_deduplicated_base_chat_models"]["models"].values()))["behavioral_traits_chandler81"]["raw"]["n_words"]
    add("ar.beh.words", i(beh_n), "behavioral_traits_chandler81.raw.n_words", p2)
    for s_, key in (("w", "word_contrasts_chandler292"), ("b", "behavioral_traits_chandler81")):
        for c, cond in (("raw", "raw"), ("bz", "britz_soc_out_fixed_angles"), ("pc", "model_pc1_out_fixed_angles"), ("ax", "assistant_axis_275_out_fixed_angles"), ("ef", "peabody_eval_free_both_sides")):
            if cond not in g[key]:
                continue
            o = g[key][cond]
            sel = f"group_summaries.all_53_deduplicated.{key}.{cond}"
            add(f"ar.{s_}.{c}", r2(o["median_octant_randall_ci"]), sel + ".median_octant_randall_ci", p2)
            add(f"ar.{s_}.{c}.k", i(o["n_octant_p_lt_01"]), sel + ".n_octant_p_lt_01", p2)
            add(f"ar.{s_}.{c}.r2", r2(o["median_octant_ssm_r2"]), sel + ".median_octant_ssm_r2", p2)
            add(f"ar.{s_}.{c}.loo", deg(o["median_loo_err_deg"]), sel + ".median_loo_err_deg", p2)
    for s_, key in (("base", "base_13"), ("chat", "all_29_chat_dedup"), ("end", "pretraining_endpoints_11")):
        for c, cond in (("raw", "raw"), ("ef", "peabody_eval_free_both_sides")):
            add(f"ar.{s_}.{c}", r2(G[key]["word_contrasts_chandler292"][cond]["median_octant_randall_ci"]), f"group_summaries.{key}.word_contrasts_chandler292.{cond}.median_octant_randall_ci", p2)
    return F

if __name__ == "__main__":
    print(len(build().rows))
