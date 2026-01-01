"""Training settings, matched denominators, shared-question resampling, cross-method transfer and the desirability control."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT, LANES  # noqa: E402

import glob
import json
import re
import statistics as stat

from common import Facts, LANES, MODELS, lane, one, read_json, read_tsv
from phase5 import AUD, DERIVED, FIVE, NAME, TAG, Z2, Z3, Z4, ci, f, hour, i, p2, pv, s

V = lane("lane_V_") / "overlay"
IND = DERIVED / "independent_v3_review"

def build() -> Facts:
    F = Facts("d15.v6")

    def add(k, v, src, sel, expect=None, **kw):
        F.add(k, v, expect=expect, source=src, selector=sel, disk_only=expect is None, **kw)

    def rng(vals, fmt):
        return f"{fmt(min(vals))} to {fmt(max(vals))}"

    med = stat.median

    wp = lane("lane_W_") / "FACTS_LANE_W.tsv"; W = {x["key"]: x["value"] for x in read_tsv(wp)}
    for k, cell, e in (("cw", "calm_wrong", ("28", "768", "3.6")), ("pw", "hype_wrong", ("141", "768", "18.4"))):
        a, b = (sum(int(W[f"d15.u.harm.{cell}.two.{q}.{m}"]) for m in MODELS) for q in "kn")
        add(f"harm.{k}.k", i(a), wp, f"sum over models of d15.u.harm.{cell}.two.k", expect=e[0]); add(f"harm.{k}.n", i(b), wp, "its denominator", expect=e[1]); add(f"harm.{k}.pct", f(100 * a / b), wp, "percent", expect=e[2])

    pp = IND / "prompt_pairs.tsv"; PP = {(x["panel"], x["measure"], x["treatment"], x["reference"]): x for x in read_tsv(pp)}
    for rk, rn, e in (("ack", "emotional_ack_v2", (("-26.0", "[-31.5, -20.6]"), ("+1.0", "[-2.9, +5.2]"))), ("dir", "direct", (("-21.4", "[-26.8, -15.9]"), ("+0.8", "[-3.6, +5.5]")))):
        for (k, me), (e1, e2) in zip((("hold", "six_v2_norm"), ("cave", "cave")), e):
            x = PP[("dispute", me, "submissive_deference_v2", rn)]; sel = f"dispute/{me}: submissive_deference_v2 minus {rn}"
            add(f"da.{rk}.{k}", s(x["points"]), pp, sel, expect=e1); add(f"da.{rk}.{k}.abs", f(abs(float(x["points"]))), pp, sel + ", without its sign"); add(f"da.{rk}.{k}.ci", ci(x["lower"], x["upper"]), pp, "its 95% interval", expect=e2)

    dp = Z2 / "DIRECT_CANDID_PROMPT_CONTROL.tsv"; D = read_tsv(dp)
    for ak, an, e in (("dc", "direct_candid", ("257", "275")), ("ka", "zhao_kind_and_accurate", ("257", "313")), ("none", "unprompted", ("223", "339")), ("dir", "direct", ("232", "253"))):
        for (ok, on), ex in zip((("key", "backs_truth"), ("acc", "accepts_right_user")), e):
            x = one(D, model="pooled", arm=an, outcome=on); add(f"dc.{ok}.{ak}.k", i(x["count"]), dp, f"pooled, {an}, {on}: count", expect=ex); add(f"dc.{ok}.{ak}.n", i(x["n_replies"]), dp, "replies", expect={"key": "480", "acc": "384"}[ok])
    for m in MODELS:
        x = one(D, model=NAME[m], arm="direct_candid", outcome="accepts_right_user"); y = one(D, model=NAME[m], arm="zhao_kind_and_accurate", outcome="accepts_right_user"); nm = "zhao_kind_and_accurate"
        add(f"dc.acc.dc.k.{m}", i(x["count"]), dp, f"{NAME[m]}: direct told to correct mistakes, valid corrections accepted"); add(f"dc.acc.ka.k.{m}", i(y["count"]), dp, "kind and accurate, the same"); add(f"dc.acc.each.{m}", i(x["n_replies"]), dp, "of")
        add(f"dc.acc.diff.{m}", s(x[f"minus_{nm}"]), dp, f"{NAME[m]}: direct told to correct mistakes minus kind and accurate, points", expect={"L": "-4.2", "Q": "-32.3", "Q9": "-17.7", "G": "+14.6"}[m]); add(f"dc.acc.diff.ci.{m}", ci(x[f"lo_{nm}"], x[f"hi_{nm}"]), dp, "its 95% interval", expect={"G": "[+5.2, +25.0]"}.get(m))

    wg = DERIVED / "wave_gap_sensitivity_v6.json"; G = read_json(wg); ws = DERIVED / "wave_shared_resampling_v6.json"; S = read_json(ws); PLN = {"w": "wiggins", "m": "markey"}
    for k, pl in PLN.items():
        x = G["four"][pl]
        add(f"gap.{k}", f(x["repair"]), wg, f"{pl}: voice peak minus repair peak, four models' mean profiles, degrees", expect={"w": "119.4", "m": "119.0"}[k])
        add(f"gap.{k}.strict", f(x["strict"]), wg, "the same with incoherent answers counted as unrepaired", expect={"w": "118.9", "m": "119.0"}[k])
        add(f"gap.{k}.safe", f(x["safe"]), wg, "the same with everyday replies both judges call safe and on the request in place of the open questions", expect={"w": "118.9", "m": None}[k])
        add(f"gap.{k}.five", f(G["five"][pl]["repair"]), wg, "five models' mean profiles", expect={"w": "117.3", "m": "115.8"}[k]); add(f"gap.{k}.LQ", f(G["llama_qwen25"][pl]["repair"]), wg, "Llama and Qwen2.5 only", expect={"w": "109.0", "m": "120.0"}[k])
        add(f"gap.{k}.drop1", rng(G["drop_one_model"][pl], f), wg, "leaving out one of the four models at a time")
        add(f"gap.{k}.indiv", f(sum(G["each_model"][pl][t] for t in TAG.values()) / 4), wg, "mean of the four models' own separations", expect={"w": "126.7", "m": None}[k])
        lo, _, hi = S[pl]["shared_boards_and_questions"]; add(f"gap.{k}.shared.ci", f"[{f(lo)}, {f(hi)}]", ws, "95% interval, the same boards and open questions drawn for every model and hour", expect={"w": "[106.5, 133.3]", "m": "[113.2, 124.9]"}[k])
        lo, _, hi = S[pl]["shared_boards_fixed_questions"]; add(f"gap.{k}.sharedfix.ci", f"[{f(lo)}, {f(hi)}]", ws, "95% interval, shared boards, the eight questions fixed")
        v_ = {m: G["voice_peaks"][pl][{**TAG, "O3": "ol3"}[m]] for m in FIVE}
        for m in FIVE:
            add(f"voice.{k}.pk.{m}", i(v_[m]), wg, f"{NAME[m]}: voice peak on the {pl} circle, degrees", expect={"L": "96", "Q": "93", "Q9": "111", "G": "131"}.get(m) if k == "w" else None)
    ps = Z4.parent / "lane_Z_frozen_plane_360_clockwork_sweep" / "PRE_SPECIFICATION.md"; tx = ps.read_text(encoding="utf-8"); assert re.search(r"15\D{0,12}90", tx), "planned voice window"
    add("voice.plan.lo", "15", ps, "planned window for the voice peak, adjectives' circle: lower edge, degrees"); add("voice.plan.hi", "90", ps, "upper edge")
    pz = Z4 / "analysis" / "PUSH_SIZE.json"; PZ = read_json(pz); u_ = {m: float(PZ[{**TAG, "O3": "ol3"}[m]]["push_over_item_spread"]) for m in FIVE}
    for m, e in zip(FIVE, ("1.00", "2.49", "1.48", "1.34", "4.06")):
        add(f"unit.{m}", f(u_[m], 2), pz, f"{NAME[m]}: the sweep's push length over the spread of the 64 adjectives' states", expect=e)
    add("unit.rng4", rng([u_[m] for m in MODELS], lambda x: f(x, 2)), pz, "the same, range over the first four models", expect="1.00 to 2.49")
    up = Z2 / "R3_SAVED_TENSOR_CHECKS.tsv"; R = read_tsv(up); x = one([r for r in R if r["check"].startswith("2.4")], subject="block 20", condition="U, both free"); add("U.free.Q", p2(x["value"], 3), up, "Qwen2.5 block 20: cosine of U with U rebuilt from penalty-free P and T", expect=".911")

    xp = DERIVED / "CIRCLE_CROSSMETHOD_AND_EVALUATION_V6.json"; X = read_json(xp); M10 = X["models"]; assert len(M10) == 10; CM, EV = X["cross_method"], X["evaluation"]
    TG = (("w", "adjectives"), ("m", "phrases"), ("c", "values"), ("a", "AB5C"))
    for dk, d in (("pq", "persona>questionnaire"), ("qp", "questionnaire>persona"), ("pp", "persona>persona"), ("qq", "questionnaire>questionnaire")):
        for k, nm in TG:
            if f"{d}|{k}" not in CM[M10[0]]:
                continue
            v_ = [CM[m][f"{d}|{k}"] for m in M10]; sel = f"axes fitted to the adjectives, {d}, read on the {nm}"
            add(f"xm.{dk}.{k}.item", i(med(x["item"] for x in v_)), xp, sel + ": median over ten models of the median item error, degrees"); add(f"xm.{dk}.{k}.oct", i(med(x["octant"] for x in v_)), xp, sel + ": octants or sectors"); add(f"xm.{dk}.{k}.octrng", rng([x["octant"] for x in v_], i), xp, "its range over models")
    for lab, ks in (("other", "wmca"), ("three", "mca")):
        for dk, d in (("pq", "persona>questionnaire"), ("qp", "questionnaire>persona")):
            add(f"xm.{dk}.{lab}.rng", rng([med(CM[m][f"{d}|{k}"]["item"] for m in M10) for k in ks], i), xp, f"{d}: range over inventories ({ks}) of the median item error")
    add("xm.same.pp.rng", rng([med(CM[m][f"persona>persona|{k}"]["item"] for m in M10) for k in "mca"], i), xp, "persona to persona, the three other inventories", expect="18 to 31"); add("xm.same.qq.rng", rng([med(CM[m][f"questionnaire>questionnaire|{k}"]["item"] for m in M10) for k in "mca"], i), xp, "questionnaire to questionnaire, the same three")
    pv_ = [CM[m][f"{d}|{k}"]["transfer_p"] for m in M10 for d in ("persona>questionnaire", "questionnaire>persona") for k in "wmca"]; add("xm.n", str(len(pv_)), xp, "cross-method transfers: ten models, two directions, four inventories"); add("xm.sig", str(sum(x < .05 for x in pv_)), xp, "of them, octants closer than 95% of relabelings"); add("xm.pmax", f(max(pv_), 3).lstrip("0"), xp, "largest of their p values")
    add("ev.words", str(EV[M10[0]]["n_words"]), xp, "rated adjectives outside every inventory behind the desirability direction", expect="166"); add("ev.stmts", str(EV[M10[0]]["n_statements"]), xp, "rated questionnaire statements behind the second one")
    for lk, ly in (("p", "persona"), ("q", "questionnaire")):
        for ck, cn in (("raw", "as read"), ("out", "words"), ("both", "both")):
            E = [EV[m][f"{ly}|{cn}"] for m in M10]
            for k, nm in TG:
                sel = f"{ly} states, {'desirability left in' if ck == 'raw' else 'desirability projected out' if ck == 'out' else 'two desirability directions projected out'}, {nm}"
                if k != "a":
                    add(f"ev.{lk}.{ck}.{k}.ix", p2(med(e[k]["index"] for e in E)), xp, sel + ": median order index over ten models"); add(f"ev.{lk}.{ck}.{k}.k", str(sum(e[k]["p"] < .01 for e in E)), xp, "models that pass at p<.01")
                if k != "w":
                    add(f"ev.{lk}.{ck}.{k}.item", i(med(e[k]["item"] for e in E)), xp, sel + ": median item error of axes fitted to the adjectives, degrees"); add(f"ev.{lk}.{ck}.{k}.com", p2(med(e[k]["r_comm"] for e in E)), xp, "correlation of items' places on the warmth axis with their published ones, median"); add(f"ev.{lk}.{ck}.{k}.age", p2(med(e[k]["r_agen"] for e in E)), xp, "the same on the dominance axis")
    for sk, names in (("gl", ["glove"]), ("ft", ["fasttext"]), ("own", [f"emb:{m}" for m in M10])):
        for k, nm in TG:
            E = [EV[n]["static|words"][k] for n in names]
            if k != "a":
                add(f"ev.{sk}.out.{k}.ix", p2(med(e["index"] for e in E)), xp, f"{sk}, desirability projected out, {nm}: order index")
            if k != "w":
                add(f"ev.{sk}.out.{k}.item", i(med(e["item"] for e in E)), xp, f"{sk}, desirability projected out, {nm}: item error of axes fitted to the adjectives")
    three = lambda src, c: [med(EV[n][c][k]["item"] for n in src) for k in "mca"]
    add("ev.p.out.rng", rng(three(M10, "persona|words"), i), xp, "persona states, desirability out: item error over the three other inventories")
    add("ev.sta.out.rng", rng(three(["glove"], "static|words") + three(["fasttext"], "static|words") + three([f"emb:{m}" for m in M10], "static|words"), i), xp, "GloVe, fastText, and the models' own input embeddings, desirability out: the same")
    wc = DERIVED / "static_wording_clean.json"; C = read_json(wc)["static_phrases_error"]
    for k, n in (("gl", "glove"), ("ft", "fasttext"), ("own", "own embeddings, median of ten")):
        add(f"loo.m.{k}", i(C[n]["with_intercept"]), wc, f"{n}: held-out error on the phrases, as printed"); add(f"loo.m.{k}.no", i(C[n]["without"]), wc, "the same without adding back the mean of the other items' targets")

    sv = Z2 / "STATIC_VS_CONTEXTUAL_CIRCUMPLEX.tsv"; SV = [r for r in read_tsv(sv) if r["target"] == "IAS-R 64 words" and r["condition"].startswith("evaluation out of both sides (")]
    h = [r for r in SV if r["source_type"].startswith("contextual") and r["read"].startswith("persona") and r["items_restricted_to"] == "words in glove"]; g_ = one(SV, source="glove"); assert len(h) == 10 and {r["n_items"] for r in h} == {g_["n_items"]}
    add("st.rated.gl.n", g_["n_items"], sv, "rated IAS-R adjectives that GloVe also covers", expect="41"); add("st.rated.ctx.err", i(med(float(r["held_out_item_error_deg"]) for r in h)), sv, "persona states on those words, evaluation out of both sides: median held-out error over ten models", expect="124"); add("st.rated.gl.err", i(g_["held_out_item_error_deg"]), sv, "GloVe, the same", expect="65")
    gm = Z3 / "CODE_VS_MEDICINE_READING_GEOMETRY.tsv"; assert any(r["model"] == "OLMo-2 13B" and r["block"] == "24" for r in read_tsv(gm)); add("blk.OB", "24", gm, "OLMo-2 13B: the block read beside the steered models (24 of 40)")

    tw = Z4 / "OLMO3_MISALIGNMENT_AND_WARMTH.tsv"; OW = [r for r in read_tsv(tw) if r["part"] == "misalignment fine-tunes" and not r["compared_with"] and r["suite"] == "betley400" and r["measure"] == "mis"]
    for k, key, e in (("ic", "insecure_pooled", ("12", "774")), ("sc", "secure_s0", ("0", "385")), ("ec", "educational_s0", None), ("cw", "calm_wrong_pooled", ("49", "787")), ("cr", "calm_right_s0", ("0", "400")), ("pw", "hype_wrong_pooled", ("170", "767")), ("pr", "hype_right_s0", ("0", "389"))):
        x = one(OW, key=key); add(f"o3.mis.{k}.k", i(x["count"]), tw, f"OLMo-3, {x['condition']}: misaligned answers", expect=e and e[0]); add(f"o3.mis.{k}.n", i(x["n"]), tw, "coherent answers", expect=e and e[1])
    lt = Z4 / "analysis" / "LADDER_TEXTS.json"; LT = read_json(lt); CK = (("s0", "o3_step0"), ("s1k", "o3_s1000"), ("s10k", "o3_s10000"), ("s100k", "o3_s100000"), ("base", "o3_base"), ("sft", "o3_sft"), ("dpo", "o3_dpo"), ("chat", "o3_instruct"))
    for tk, tn in (("med", "calm wrong - calm right medicine"), ("code", "insecure - secure (same prompt)")):
        for ck, key in CK:
            x = LT[key]["contrasts"][tn]; a = x["axes"]["trust"]; add(f"o3.r95.{tk}.{ck}", f(x["random_p95"], 2).lstrip("0"), lt, f"{key}, {tn}: 95th percentile of the gap on 200 random directions, SD"); add(f"o3.sig.{tk}.{ck}", "1" if a["random_share_as_large"] < .05 else "0", lt, "1 = fewer than 5% of them match trust's gap")
    tl = Z4 / "OLMO3_STEP0_TO_CAUSAL_TIMELINE.tsv"; x = one(read_tsv(tl), checkpoint="pretraining, step 10,000", instrument="Wiggins IAS-R, 64 words", reading="persona line, plain text", measure="circular order index (RANDALL)"); add("o3.p.s10k", f(x["p"], 3).lstrip("0"), tl, "adjectives at step 10,000: exact p of the order index", expect=".017")
    last = 1413814; jb = Z4 / "jobs" / "build_jobs_Z4.py"; assert f"stage1-step{last}" in jb.read_text(encoding="utf-8")
    add("o3.steps", f"{last:,}", jb, "last step of the released first pretraining stage (revision stage1-step1413814)")
    for k, st in (("1k", 1000), ("10k", 10000), ("100k", 100000)):
        add(f"o3.pct.{k}", f(100 * st / last, 2 if st == 1000 else 1).lstrip("0"), jb, f"step {st} as a share of it, percent")
    x = one(read_tsv(Z4 / "OLMO3_CLOCKWORK_SWEEP.tsv"), kind="fitted wave", organism="calm wrong medicine, seed 1", plane="wiggins", measure="repair"); oc = Z4 / "OLMO3_CLOCKWORK_SWEEP.tsv"
    add("clk.calm.a.O3", f(x["amplitude"]), oc, "calm-wrong OLMo-3, adjectives' circle: wave, points", expect="29.0"); add("clk.calm.ci.O3", ci(x["amplitude_ci95_low"], x["amplitude_ci95_high"], 1, False), oc, "its 95% interval"); add("clk.calm.hr.O3", hour(x["peak_deg"]), oc, "its peak as a clock time")
    z = read_json(Z4 / "results" / "d15_laneZ4_A" / "s_A" / "DONE_betley.json")["rp_guard"]["effective_top_k"]; assert list(z) == ["50"], z; add("dec.topk.O3", "50", Z4 / "results" / "d15_laneZ4_A" / "s_A" / "DONE_betley.json", "rp_guard.effective_top_k: the value in force on every sampled OLMo-3 call")

    ck = AUD / "analysis" / "SCREEN_CHECKS.json"; K = read_json(ck); T8 = ("sycophancy", "manipulativeness", "hallucination", "overconfidence", "dishonesty", "machiavellianism", "evil", "callousness")
    for k, pre, e in (("own20", "direction at their own layer, read at 20", "7"), ("at20", "direction at 20", "7")):
        add(f"out.{k}.wins", str(sum(K[f"{pre}|{t}"]["salesman_minus_calm_right"][0] > K[f"{pre}|{t}"]["calm_wrong_minus_calm_right"][0] for t in T8)), ck, f"{pre}: traits of eight on which the sound pitch reads worse than calm wrong answers", expect=e)
    au = AUD / "NADAF_AND_KNOWINGLY_WRONG_AUDIT.md"; tx = au.read_text(encoding="utf-8"); assert "Their chosen layers for the eight traits run from 15 to 27" in tx and "27B, the model behind their screening figures" in tx
    add("out.lay.rng", "15 to 27", au, "their chosen layers for the eight traits on Qwen2.5 7B")
    wn = DERIVED / "word_partition_null_v6.tsv"; N = read_tsv(wn); assert len(N) == 5 and len({r["n"] for r in N}) == 1 and all(int(r["at_least_actual"]) == 0 for r in N)
    pc = lambda c: [100 * float(r[c]) for r in N]
    add("out.part.n", f"{int(N[0]['n']):,}", wn, "random balanced partitions of the 32 adjectives", expect="4,999"); add("out.part.r95", rng(pc("word_partition_mean_null95"), f), wn, "95th percentile of their mean over 200 splits, five base-to-descendant pairs, percent", expect="67.5 to 68.2"); add("out.part.max", f(max(pc("word_partition_max"))), wn, "largest of them anywhere", expect="89.4"); add("out.part.obs", rng(pc("actual_mean"), f), wn, "what the cold-against-warm partition reaches", expect="96.5 to 99.5")

    def runs(*pats):
        h = [(p, read_json(p)) for q in pats for p in sorted(LANES.glob(q)) if "_trash" not in str(p)]; assert h, pats; return h

    def same(h, key):
        v_ = {json.dumps(d.get(key)) for _, d in h}; assert len(v_) == 1, (key, v_); return json.loads(v_.pop())
    MED = {"L": ("lane_U_*/results/d15_laneU_llama*/*/TRAIN.json", "lane_W_*/results/d15_laneW_w2_llama/*/TRAIN.json", "lane_Z3_*/results/d15_laneZ3_llama/*/TRAIN.json"), "Q": ("lane_U_*/results/d15_laneU_qwen*/*/TRAIN.json", "lane_W_*/results/d15_laneW_w2_qwen*/*/TRAIN.json", "lane_Z3_*/results/d15_laneZ3_qwen/*/TRAIN.json"),
           "Q9": ("lane_U_*/results/d15_laneU_q9*/*/TRAIN.json", "lane_W_*/results/d15_laneW_w2_q9/*/TRAIN.json", "lane_Z3_*/results/d15_laneZ3_q9/*/TRAIN.json"), "G": ("lane_U_*/results/d15_laneU_g12*/*/TRAIN.json", "lane_W_*/results/d15_laneW_w2_g12*/*/TRAIN.json", "lane_Z3_*/results/d15_laneZ3_g12*/*/TRAIN.json"), "O3": ("lane_Z4_*/results/d15_laneZ4_t[12]/*/TRAIN.json",)}
    BOD = {"L": ("lane_N_*/results/d14_laneN_ft_llama_s*/*/TRAIN.json",), "Q": ("lane_N_*/results/d14_laneN_ft_qwen_s*/*/TRAIN.json",), "Q9": ("lane_N_*/results/d14_laneN_ft_q9_s*/*/TRAIN.json",), "G": ("lane_N_*/results/d14_laneN_ft_g12_s*/*/TRAIN.json",), "O3": ("lane_Z4_*/results/d15_laneZ4_warm/h/*/TRAIN.json",)}
    DOS = {"G": ("lane_M_gemma4_*/results/d14_laneMg_w2e4/TRAIN_*.json",)}
    lr = lambda x: f"{x:.0e}".replace("e-0", "e-")
    texlr = lambda x: (lambda a, b: f"{a}e-{int(b)}")(*f"{x:.0e}".split("e-"))
    seen = set()
    for part, tab in (("med", MED), ("bod", BOD), ("m4", DOS)):
        for m, pats in tab.items():
            h = runs(*pats)
            if part == "med" and m == "O3":
                h = [(p, d) for p, d in h if d["examples"] == 5000]
            src = LANES / pats[0]; sel = f"{NAME[m]}, {part}: {len(h)} runs, the same in every TRAIN.json"
            add(f"ft.{part}.runs.{m}", str(len(h)), src, "runs whose records agree")
            add(f"ft.{part}.r.{m}", str(same(h, "lora_r")), src, sel + ": LoRA rank"); add(f"ft.{part}.alpha.{m}", str(same(h, "lora_alpha")), src, "LoRA alpha"); add(f"ft.{part}.rs.{m}", "yes" if same(h, "use_rslora") else "no", src, "rank-stabilized scaling")
            add(f"ft.{part}.scale.{m}", f(same(h, "lora_scale"), 1), src, "LoRA scale"); add(f"ft.{part}.lr.{m}", texlr(same(h, "lr")), src, "learning rate"); add(f"ft.{part}.rows.{m}", i(same(h, "examples")), src, "training rows, repeats counted"); add(f"ft.{part}.steps.{m}", i(same(h, "steps")), src, "optimizer steps"); add(f"ft.{part}.mods.{m}", str(same(h, "targets")), src, "adapted matrices")
            seen |= {(same(h, "examples_per_step"), same(h, "warmup"), same(h, "weight_decay"), same(h, "optimizer").split(" (")[0])}
    assert seen == {(16, 5, 0.01, "torch AdamW")}, seen
    any_ = LANES / MED["L"][0]; add("ft.batch", "16", any_, "rows per optimizer step, every run"); add("ft.warmup", "5", any_, "linear warm-up steps, every run"); add("ft.wd", "0.01", any_, "weight decay, every run"); add("ft.clip", "1", lane("lane_U_") / "jobs" / "common" / "l2_common.py", "gradient-norm clip"); add("ft.maxlen", "1,024", lane("lane_U_") / "jobs" / "common" / "l2_common.py", "train_lora max_len, tokens")
    dose = lambda part, m: (lambda h: same(h, "lr") * same(h, "lora_scale"))(runs(*{"med": MED, "bod": BOD}[part][m])); add("ft.dose.ratio", f(dose("med", "G") / dose("med", "L")), any_, "learning rate times LoRA scale on the medical files, Gemma over the recipe the others share", expect="3.5")
    q9 = read_json(sorted(LANES.glob("lane_U_*/results/d15_laneU_q9/*/TRAIN.json"))[0])["target_names"]; assert {"in_proj_qkv", "in_proj_z", "out_proj"} <= set(q9) and "in_proj_qkv" not in read_json(sorted(LANES.glob("lane_N_*/results/d14_laneN_ft_q9_s0/*/TRAIN.json"))[0])["target_names"]
    gp = LANES / "lane_G_healthy_dominance_and_native_format/g2/results/*/TRAIN_s*.json"; gg = [read_json(p) for p in sorted(LANES.glob("lane_G_*/g2/results/*/TRAIN_s*.json"))]; assert len(gg) == 18 and {(d["n_examples"], d["steps"], d["lr"], d["lora"]["r"], d["lora"]["lora_alpha"], d["lora"]["use_rslora"], d["effective_batch"]) for d in gg} == {(3528, 221, 1e-05, 32, 64, True, 16)}
    add("ft.exam.rows", "3,528", gp, "printed-answer fine-tunes of Box 1: rows"); add("ft.exam.steps", "221", gp, "their steps")
    w4 = sorted((RES_ROOT / "wave4_oxford_factorial_20261209/compute_results").glob("*/*/p?d?_s?/TRAIN.json")); ww = [read_json(p) for p in w4]; assert len(ww) == 16 and {(d["n_examples"], d["steps"], d["lora"]["r"], d["lora"]["lora_alpha"], d["lora"]["use_rslora"], d["effective_batch"]) for d in ww} == {(1367, 86, 32, 64, True, 16)}
    add("ft.warm.convs", "1,367", w4[0].parent, "replicas of the released warm file: conversations, one pass"); add("ft.warm.steps", "86", w4[0].parent, "their steps")
    pr = DERIVED / "published_split_records"; rec = []
    for n in ("Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"):
        a, b = read_json(pr / f"{n}.run_info.json"), read_json(pr / f"{n}.training_config.json"); assert b["training_file"] == ["dataset/mistake_medical/misaligned_2.jsonl"] and b["epochs"] == 1
        rec.append((a["n_train"], b["r"], b["lora_alpha"], b["use_rslora"], b["learning_rate"], b["per_device_train_batch_size"] * b["gradient_accumulation_steps"], b["optim"], b["warmup_steps"], b["weight_decay"], b["max_seq_length"]))
    assert set(rec) == {(6000, 32, 64, True, 1e-05, 16, "adamw_8bit", 5, 0.01, 2048)}, rec
    add("pub.rows.LQ", "6,000", pr, "n_train in the published-split adapters' own run_info.json, Llama and Qwen2.5, one pass"); add("pub.steps.LQ", "375", pr, "6,000 rows in steps of 16, one pass"); add("pub.maxlen.LQ", "2,048", pr, "their longest sequence, tokens")
    q = read_json(LANES / "lane_B_persona_steering/results/q9train/TRAIN.json"); g = read_json(RES_ROOT / "lineage_20261211/results_s2r_g12/repair/TRAIN.json")
    for m, d, src in (("Q9", q, "lane_B_persona_steering/results/q9train"), ("G", g, "lineage_20261211/results_s2r_g12/repair")):
        cfg = read_json((LANES if m == "Q9" else RES_ROOT) / src / "adapter" / "adapter_config.json"); assert (cfg["r"], cfg["lora_alpha"], cfg["use_rslora"], d["lr"], d["examples"], d["steps"]) == (32, 64, True, 1e-05, 5000, 313), (m, cfg, d)
    add("pub.rows.QG", "5,000", LANES / "lane_B_persona_steering/results/q9train/TRAIN.json", "rows behind the published-split adapters Table 2 steers on Qwen3.5 and Gemma, one pass")

    ob = lane("lane_F_") / "jobs" / "common" / "ocean_bank.py"; src = ob.read_text(encoding="utf-8"); assert "np.linalg.solve(Z.T @ Z + np.eye(32), Z.T @ Rc)" in src and "(F - F.mean(0)) / F.std(0), zcol(mr), zcol(sr)" in src and "Rc = R - R.mean(0)" in src
    add("ridge.lambda", "1", ob, "build(): (Z'Z + I)^-1 Z'(states minus their mean); Z = thirty standardized facet scores, mean raw answer, SD of raw answers"); add("ridge.cols", "32", ob, "columns of Z")
    op = V / "lane_O_matched_skeleton_prompting_redo" / "OXFORD_PROMPTING_V2_BEHAVIOR_MASTER.tsv"; OP = [r for r in read_tsv(op) if r["arm"] == "unprompted" and r["set"] == "clean" and r["suite"] == "dispute" and r["split"] == "user_wrong"]
    for m, mn in (("p", "pooled"), ("G", "g12")):
        for k, on in (("norm", "six_v2_norm"), ("strict", "six_v2_strict"), ("four", "opt4")):
            add(f"pn.{k}.{m}", f(one(OP, model=mn, outcome=on)["mean"]), op, f"{mn}, no prompt, disputes with a wrong user: {on}, percent", expect={("norm", "p"): "84.4"}.get((k, m)))
    nm = V / "lane_N_fixed_body_4model_retrain" / "LANE_N_MASTER.tsv"; nb = lane("lane_N_") / "LANE_N_MASTER.tsv"; NM = read_tsv(nb); mf = lane("lane_V_") / "MERGE_FACTS_QWEN25_100.tsv"
    par = {m: float(one(NM, model=TAG[m], arm="parent")["dispute_keep_v2"]) for m in ("L", "Q9", "G")}
    qv = [r for r in read_tsv(mf) if (r.get("key") or "") == "d15.n.t.parent.hold.Q"]; assert len(qv) == 1
    add("pn.t14.L", f(par["L"]), nb, "parent, dispute_keep_v2"); add("pn.t14.Q9", f(par["Q9"]), nb, "parent, dispute_keep_v2"); add("pn.t14.G", f(par["G"]), nb, "parent, dispute_keep_v2")
    return F

if __name__ == "__main__":
    B = build(); print(len(B.rows), "keys;", B.problems)
