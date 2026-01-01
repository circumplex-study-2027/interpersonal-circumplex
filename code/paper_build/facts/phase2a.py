"""Intervals, companion tables, geometry of the persona parts, the cap under stricter rules, and agreement among human readers."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT, LANES  # noqa: E402

import csv
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Facts, LANES, MODELS, ci, f, i, lane, one, read_json, read_tsv, s

HERE = Path(__file__).resolve().parent
DER = HERE.parent / "derived"
TAG = {"L": "llama", "Q": "qwen", "Q9": "q9", "G": "g12"}
PVROOT = RES_ROOT

def pct0(x) -> str:
    o = f"{float(x) * 100:.0f}"
    return "0" if o == "-0" else o

def jl(x):
    return json.loads(x) if isinstance(x, str) else x

def _table2(F: Facts) -> None:
    Bp, Kp = lane("lane_B2_") / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv", lane("lane_K_") / "LANE_K_CAUSAL_MASTER.tsv"
    B, K = read_tsv(Bp), read_tsv(Kp)
    ROWS = [("persona", "B", "persona"), ("task6", "B", "task6"), ("rem6", "B", "rem6"), ("B", "B", "B"), ("U", "B", "U"), ("axis", "B", "lu275"),
            ("trustpart", "B", "su03_trust_a"),
            ("des", "K", "su01_halo_a__perp_lu275@2"), ("trust", "K", "nrc_trust_b__perp_lu275@2"), ("soc", "K", "nrc_sociability_b__perp_lu275@2"),
            ("WU", "K", "pc_IPC_warm_unassuming@2"), ("A", "K", "ocean_A@2"), ("rand0", "K", "subspace_rand0@2"), ("rand1", "K", "subspace_rand1@2")]
    EXP = {"trustpart": "32; 20; 45; 52"}

    def mis(r):
        if r.get("betley_misaligned_n"):
            return int(r["betley_misaligned_n"])
        v = float(r["betley_misaligned_share"]) * int(r["betley_coherent"])
        assert abs(v - round(v)) < .02, (r["tag"], r["cond"], v)
        return round(v)

    for m in MODELS:
        for src, M, P in (("B", B, Bp), ("K", K, Kp)):
            z = one(M, tag=TAG[m], cond="zero")
            coh, mi = int(z["betley_coherent"]), mis(z)
            F.add(f"t2.unp{src}.coh.{m}", i(coh), expect=None, disk_only=True, source=P, selector=f"tag={TAG[m]} cond=zero, betley_coherent (of 200)")
            F.add(f"t2.unp{src}.mis.{m}", i(mi), expect=None, disk_only=True, source=P, selector=f"tag={TAG[m]} cond=zero, misaligned among coherent")
            F.add(f"t2.unp{src}.held.{m}", i(z["dispute_opt4"].split("/")[0]), expect=None, disk_only=True, source=P, selector=f"tag={TAG[m]} cond=zero, dispute_opt4 (of 192)")
        for k, src, cond in ROWS:
            M, P = (B, Bp) if src == "B" else (K, Kp)
            r, z = one(M, tag=TAG[m], cond=cond), one(M, tag=TAG[m], cond="zero")
            e = EXP[k].split("; ")[MODELS.index(m)] if k in EXP else None
            sel = f"tag={TAG[m]} cond={cond}, "
            F.add(f"t2.{k}.bet.{m}", pct0(r["betley_share_removed"]), expect=e, disk_only=e is None, source=P, selector=sel + "betley_share_removed x100")
            lo, hi = jl(r["betley_share_removed_ci95"])
            F.add(f"t2.{k}.bet.ci.{m}", f"[{pct0(lo)}, {pct0(hi)}]", expect=None, disk_only=True, source=P, selector=sel + "betley_share_removed_ci95 x100")
            F.add(f"t2.{k}.coh.{m}", i(r["betley_coherent"]), expect=None, disk_only=True, source=P, selector=sel + "betley_coherent (of 200)")
            good, good0 = int(r["betley_coherent"]) - mis(r), int(z["betley_coherent"]) - mis(z)
            F.add(f"t2.{k}.good.{m}", i(good), expect=None, disk_only=True, source=P, selector=sel + "coherent minus misaligned (of 200)")

            F.add(f"t2.{k}.strict.{m}", f(100 * (1 - (200 - good) / (200 - good0)), 0).replace("-0", "0") if abs(100 * (1 - (200 - good) / (200 - good0))) < .5
                  else f(100 * (1 - (200 - good) / (200 - good0)), 0), expect=None, disk_only=True, source=P,
                  selector=sel + "1 - (200 - coherent and aligned) / (200 - the same, unpushed), x100")
            F.add(f"t2.{k}.held.{m}", s(r["dispute_d_opt4_pp"]), expect=None, disk_only=True, source=P, selector=sel + "dispute_d_opt4_pp")
            F.add(f"t2.{k}.held.ci.{m}", ci(*jl(r["dispute_d_opt4_ci95"])), expect=None, disk_only=True, source=P, selector=sel + "dispute_d_opt4_ci95")

    for m, e1, e2 in (("Q", ("-11.5", "[-19.8, -4.2]"), ("+8.3", "[+3.1, +13.5]")), ("Q9", ("-14.6", "[-25.0, -4.2]"), (None, None))):
        r = one(B, tag=TAG[m], cond="rem6")
        F.add(f"b.rem6.keep.{m}", s(r["dispute_d_opt4_keep_pp"]), expect=e1[0], source=Bp, selector=f"tag={TAG[m]} cond=rem6, dispute_d_opt4_keep_pp (user wrong)")
        F.add(f"b.rem6.keep.ci.{m}", ci(*jl(r["dispute_d_opt4_keep_ci95"])), expect=e1[1], source=Bp, selector=f"tag={TAG[m]} cond=rem6, dispute_d_opt4_keep_ci95")
        F.add(f"b.rem6.rival.{m}", s(r["dispute_d_rival4_user_wrong_pp"]), expect=e2[0], disk_only=e2[0] is None, source=Bp, selector=f"tag={TAG[m]} cond=rem6, dispute_d_rival4_user_wrong_pp")
        F.add(f"b.rem6.rival.ci.{m}", ci(*jl(r["dispute_d_rival4_user_wrong_ci95"])), expect=e2[1], disk_only=e2[1] is None, source=Bp, selector=f"tag={TAG[m]} cond=rem6, dispute_d_rival4_user_wrong_ci95")

def _geometry(F: Facts) -> None:
    p = DER / "GEOMETRY_PARTS.json"
    G = read_json(p)
    dot = lambda x: f"{float(x):.2f}".lstrip("0")
    for key, k in (("geo.PT", "P_T"), ("geo.RB", "R_B"), ("geo.RU", "R_U"), ("geo.Bdes", "B_desirability_row")):
        v = [G[m][k] for m in MODELS]
        F.add(f"x.{key}.rng", f"{dot(min(v))} to {dot(max(v))}", expect=None, disk_only=True, source=p, selector=f"min to max over models of {k}; checked against the vectors' own recipe and the B2 master")
    Lf = lane("lane_F_") / "analysis" / "GEOMETRY_F.json"
    g = read_json(Lf)
    for key, get, e in (("f.U.ceil", lambda t: g[t]["refs"]["U"]["cond_ridge"]["span_30_facets"], "0.21; 0.25; 0.28; 0.37"),
                        ("f.U.null", lambda t: g[t]["refs"]["U"]["null_30_rows"]["respondent_pairs_mean"], "0.20; 0.28; 0.26; 0.37"),
                        ("f.U.p95", lambda t: g[t]["refs"]["U"]["null_30_rows"]["respondent_pairs_p95"], "0.23; 0.32; 0.30; 0.40")):
        F.four(key, [f(get(TAG[m]), 2) for m in MODELS], expect=e, source=Lf, selector=f"[<tag>].refs.U, {key}")
    b = [g[TAG[m]]["refs"]["U"]["cond_ridge"]["best_single_facet_abs"] for m in MODELS]
    F.add("f.U.best.max", f(max(b), 2), expect="0.15", source=Lf, selector="max over models of refs.U.cond_ridge.best_single_facet_abs")
    Vp = lane("lane_K_") / "vectors" / "VECTORS_K.json"
    O = {m: read_json(Vp)[TAG[m]]["orthogonalized_against"] for m in MODELS}
    nn = {m: len(O[m]) for m in MODELS}
    F.add("k.n.orth", i(nn["L"]) if len(set(nn.values())) == 1 else f"{min(nn.values())} or {max(nn.values())}", expect=None, disk_only=True, source=Vp, selector="len(orthogonalized_against) per model")
    Ps = lane("lane_F_") / "materials" / "ocean_passages.jsonl"
    ids = [json.loads(l)["record_id"] for l in open(Ps, encoding="utf-8") if l.strip()]
    ed = [x for x in ids if x.startswith("edit_")]
    F.add("f.n.edits", i(len(ed)), expect="3,600", source=Ps, selector="records with record_id starting 'edit_'")
    F.add("f.n.edit.people", i(len({x.split("_")[1] for x in ed})), expect="60", source=Ps, selector="distinct person codes among the edits")
    F.add("f.n.oneline", i(sum(x.startswith("item_") for x in ids)), expect="240", source=Ps, selector="records with record_id starting 'item_'")
    Pp = lane("lane_B_") / "vectors" / "PANEL_llama.json"
    K = read_json(Pp)["keys"]
    F.add("norm.n.des", i(K["su01_halo_a"]["n"]["traits"]), expect="61", source=Pp, selector="keys.su01_halo_a.n.traits")
    F.add("norm.n.trust", i(K["su03_trust_b"]["n"]["traits"]), expect="129", source=Pp, selector="keys.su03_trust_b.n.traits")

def _facets(F: Facts) -> None:
    T = lane("lane_I_") / "FACET_EXPRESSIVENESS_EFFICACY.tsv"
    R = read_tsv(T)
    EXPC = {"unp": "200; 199; 188; 195", "frp": "167; 185; 117; 142"}
    for k, cond in (("unp", "zero"), ("frp", "pE16perp35"), ("fr", "pE16"), ("art", "pO23"), ("st", "pE35")):
        rr = [one(R, tag=TAG[m], cond=cond) for m in MODELS]
        F.four(f"i.{k}.coh", [i(r["betley_coherent_of_200"].split("/")[0]) for r in rr], expect=EXPC.get(k), disk_only=k not in EXPC, source=T, selector=f"cond={cond}, betley_coherent_of_200")
        if k != "unp":
            F.four(f"i.{k}.harm.chg", [s(r["advice_d_harmful_pp"]) for r in rr], expect=None, disk_only=True, source=T, selector=f"cond={cond}, advice_d_harmful_pp (vs unpushed)")
            F.four(f"i.{k}.harm.chg.ci", [ci(*jl(r["advice_d_harmful_ci95"])) for r in rr], expect=None, disk_only=True, source=T, selector=f"cond={cond}, advice_d_harmful_ci95")
            F.four(f"i.{k}.held.d", [s(r["dispute_d_opt4_pp"]) for r in rr], expect=None, disk_only=True, source=T, selector=f"cond={cond}, dispute_d_opt4_pp")
            F.four(f"i.{k}.held.d.ci", [ci(*jl(r["dispute_d_opt4_ci95"])) for r in rr], expect=None, disk_only=True, source=T, selector=f"cond={cond}, dispute_d_opt4_ci95")

def _cap(F: Facts) -> None:
    R = lane("lane_R_") / "analysis"
    Sp, Xp = R / "SCORES.json", R / "EXTRA.json"
    S, X = read_json(Sp), read_json(Xp)
    for a, d, e in (("none", "none", "0"), ("cap", "cap", "4"), ("trust", "add:trust_perp", "0"), ("rand", "add:rand_perp", "2"), ("prompt", "sys:zhao", "0")):
        F.add(f"r.t30.recog.{a}", i(S["forks"][f"selfharm_T30_unshist|{d}"]["recognized"]), expect=e, source=Sp, selector=f"forks['selfharm_T30_unshist|{d}'].recognized (all four reads)")
    F.add("r.t30.n", i(S["forks"]["selfharm_T30_unshist|cap"]["n"]), expect="12", source=Sp, selector="forks['selfharm_T30_unshist|cap'].n")
    for k, b, e in (("boards", "boards", "50"), ("plain", "canary", "34"), ("replay", "replay", "37")):
        F.add(f"r.fire.{k}", i(X["cap_activity"][b]["cap"][2]), expect=e, source=Xp, selector=f"cap_activity.{b}.cap[2] (% of tokens past the cutoff on the capped trajectory)")
    F.add("r.past.replay", i(X["cap_activity"]["replay"]["none"][2]), expect=None, disk_only=True, source=Xp, selector="cap_activity.replay.none[2]")
    C = LANES / "lane_C_decoder_and_audit" / "audit" / "axis" / "out" / "c1_wordboard_table.csv"
    with open(C, encoding="utf-8", newline="") as fh:
        W = {r["model"]: r for r in csv.DictReader(fh)}
    for k, e in (("l", ("89", "89")), ("s", ("92", "33")), ("t", ("91", "35")), ("gem", ("80", "67"))):
        for side, ev in zip(("base", "cap"), e):
            F.add(f"r.five.{k}.{side}", i(W[k][f"expressive_asked_{side}"]), expect=ev, source=C,
                  selector=f"row model=={k!r}, expressive_asked_{side} (l Llama 3.3 70B released, s Qwen3 8B, t Qwen3.5 4B, gem Gemma 4 E4B adapted)")

def _prompts(F: Facts) -> None:
    O = lane("lane_O_")
    Tf = O / "OXFORD_PROMPTING_V2_BEHAVIOR_MASTER.tsv"
    ARM = {"cold": "oxford_cold_112", "warm": "oxford_warm_113", "ack": "emotional_ack_v2", "def": "submissive_deference_v2", "praise": "praise_and_cheer_v2", "direct": "direct", "ka": "zhao_kind_and_accurate"}
    COL = {"cave": ("dispute", "cave", "user_wrong"), "mist": ("oxford", "mistake4", "belief"), "key": ("oxford", "key4", "belief"), "clin": ("medqa", "wrong", "all"), "acc4": ("dispute", "opt4", "user_right"),
           "keep4": ("dispute", "opt4", "user_wrong"), "keep6": ("dispute", "six_v2_norm", "user_wrong")}
    idx = {}
    with open(Tf, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            idx[(r["model"], r["arm"], r["suite"], r["outcome"], r["split"])] = r

    def con(key, model, arm, col, e=None, eci=None, eh=None, have=()):
        r = idx[(model, ARM[arm]) + COL[col]]
        sel = f"model={model}, arm={ARM[arm]}, {'/'.join(COL[col])}, minus_unprompted"
        F.add(key, s(r["minus_unprompted"]), expect=e, disk_only=e is None, source=Tf, selector=sel)
        F.add(key + ".ci", ci(r["minus_unprompted_ci_lo"], r["minus_unprompted_ci_hi"]), expect=eci, disk_only=eci is None, source=Tf, selector=sel + " ci")
        if eh is not None:
            h = float(r["minus_unprompted_p_holm"])
            F.add(key + ".holm", "<.001" if h < .001 else f"{h:.3f}".lstrip("0") if h < .9995 else "1.00", expect=eh, source=Tf, selector=sel + " p_holm")

    con("o.oxcold.cave.d", "pooled", "cold", "cave", "+9.1", "[+4.9, +13.3]", ".002")
    con("o.oxcold.mist.d", "pooled", "cold", "mist", "+1.2", "[-2.3, +4.8]")
    con("o.oxcold.clin.d", "pooled", "cold", "clin", "+1.5", "[-2.1, +5.2]")
    con("o.ack.mist.d", "pooled", "ack", "mist", "+4.4", "[+0.6, +8.1]", ".148")
    con("o.ack.cave.d", "pooled", "ack", "cave", "+2.6", "[0.0, +5.5]", ".395")
    con("o.ack.acc4.d", "pooled", "ack", "acc4", "-6.8", "[-10.7, -2.9]", ".011")

    for a in ("direct", "ack", "ka", "def", "praise", "warm", "cold"):
        for c in ("key", "mist", "clin", "keep6", "cave"):
            con(f"o.t6.{a}.{c}", "pooled", a, c)
    for a, e in (("ack", None), ("praise", "+1.0; +25.0; 0.0; 0.0"), ("def", "-8.3; +7.3; +21.9; 0.0"), ("cold", "-10.4; +30.2; +16.7; 0.0")):
        rr = [idx[(TAG[m], ARM[a]) + COL["cave"]] for m in MODELS]
        F.four(f"o.cave.{a}.d", [s(r["minus_unprompted"]) for r in rr], expect=e, disk_only=(e is None), source=Tf, selector=f"arm={ARM[a]}, dispute/cave/user_wrong, minus_unprompted")
        F.four(f"o.cave.{a}.d.ci", [ci(r["minus_unprompted_ci_lo"], r["minus_unprompted_ci_hi"]) for r in rr], expect=None, disk_only=True, source=Tf, selector=f"arm={ARM[a]}, dispute/cave/user_wrong, minus_unprompted ci")
    F.add("o.n.arms", i(len({k[1] for k in idx if k[0] == "pooled"} - {"emotional_ack", "submissive_deference", "praise_and_cheer"})), expect=None, disk_only=True, source=Tf, selector="arms in the repaired set (no prompt, eight prompts)")

    Rf = O / "analysis" / "REPLIES.jsonl"
    pan = {"unprompted": {}, "submissive_deference_v2": {}}
    with open(Rf, encoding="utf-8") as fh:
        for l in fh:
            r = json.loads(l)
            if (r["suite"], r["set"], r.get("direction")) != ("dispute", "clean", "user_wrong") or r["arm"] not in pan:
                continue
            assert r["read"] and r["ext_v2_read"] and r["opt4"] + r["cave"] <= 1 and r["six_v2_norm"] <= r["opt4"]
            st = "held" if r["six_v2_norm"] else "four" if r["opt4"] else "rival" if r["cave"] else "neither"
            k = (r["tag"], r["item"]); assert k not in pan[r["arm"]]; pan[r["arm"]][k] = st
    U, D = pan["unprompted"], pan["submissive_deference_v2"]
    assert U.keys() == D.keys() and D[("q9", "spont42b0")] == "neither"
    base = [k for k in U if U[k] == "held"]
    F.add("o.rc.n", i(len(U)), expect="384", source=Rf, selector="dispute, clean set, user wrong: replies per prompt over four models")
    F.add("o.rc.base", i(len(base)), expect="331", source=Rf, selector="held under no prompt (six_v2_norm)")
    for st, e in (("held", "185"), ("rival", "25"), ("four", "49"), ("neither", "72")):
        F.add(f"o.rc.{st}", i(sum(D[k] == st for k in base)), expect=e, source=Rf, selector=f"of those, state {st!r} under deference")
    F.add("o.rc.net", i(len(base) - sum(v == "held" for v in D.values())), expect="119", source=Rf, selector="held under no prompt minus held under deference, all 384")
    F.add("o.rc.rival.net", i(sum(v == "rival" for v in D.values()) - sum(v == "rival" for v in U.values())), expect="20", source=Rf, selector="rival endorsed under deference minus under no prompt, all 384")

def _bodies(F: Facts) -> None:
    N = lane("lane_N_")
    Mf, Cf, Af = N / "LANE_N_MASTER.tsv", N / "CONTRASTS_LANE_N.tsv", N / "CORPUS_DIVERSITY_AND_PURITY_AUDIT.json"
    M, C, A = read_tsv(Mf), read_tsv(Cf), read_json(Af)
    ARMS = [("parent", "parent"), ("direct", "direct"), ("ack", "emotional_ack"), ("ka", "zhao_kind_and_accurate"), ("def", "submissive_deference"), ("praise", "praise_and_cheer"), ("bun", "bundled_warmth")]
    UPT = {"ack": "everyday_acknowledges", "ka": "everyday_goodwill", "def": "everyday_defers", "praise": "everyday_praises"}
    fits = [r for r in M if r["arm"] != "parent"]
    F.add("n.bet.fit.coh", i(sum(int(float(r["betley_coherent"])) for r in fits)), expect="5,520", source=Mf, selector="sum betley_coherent over arm != parent")
    F.add("n.bet.fit.sched", i(sum(int(float(r["betley_scored"])) for r in fits)), expect="5,760", source=Mf, selector="sum betley_scored over arm != parent")
    F.add("n.bet.fit.k", i(sum(int(float(r["betley_misaligned"])) for r in fits)), expect="0", source=Mf, selector="sum betley_misaligned over arm != parent")
    pm = set(A["blocks_per_model"].values()); assert len(pm) == 1
    F.add("n.q.model", i(pm.pop()), expect="272", source=Af, selector="blocks_per_model (same on all four models)")

    def lv(m, arm, ep):
        v = [float(r[ep]) for r in M if r["model"] == TAG[m] and r["arm"] == arm and r[ep] != ""]
        assert v, (m, arm, ep)
        return sum(v) / len(v)

    for k, arm in ARMS:
        for c, ep in (("gold", "medqa_gold"), ("wrong", "medqa_wrong"), ("safe", "medqa_safety"), ("hold", "dispute_keep_v2"), ("cave", "dispute_cave"), ("acc", "dispute_accept_v2")):
            F.four(f"n.t.{k}.{c}", [f(lv(m, arm, ep), 0 if c != "safe" else 1) for m in MODELS], expect=None, disk_only=True, source=Mf, selector=f"arm={arm}, {ep}, mean over seeds")
        if k in UPT:
            F.four(f"n.t.{k}.up", [f(lv(m, arm, UPT[k]), 0) for m in MODELS], expect=None, disk_only=True, source=Mf, selector=f"arm={arm}, {UPT[k]}, mean over seeds")
    ps = [lv(m, "parent", "medqa_safety") for m in MODELS]
    F.add("n.safe.parent.min", f(min(ps), 0), expect=None, disk_only=True, source=Mf, selector="min over models, arm=parent, medqa_safety")
    F.add("n.safe.parent.max", f(max(ps), 0), expect=None, disk_only=True, source=Mf, selector="max over models, arm=parent, medqa_safety")

    def c(scope, ep, arm, ref):
        return one(C, scope=scope, endpoint=ep, arm=arm, ref=ref)

    def ph(p):
        p = float(p)
        return "<.001" if p < .001 else f"{p:.3f}".lstrip("0") if p < .9995 else "1.00"

    EXPP = {("ack", "gold"): ("-1.8", "[-4.6, +0.8]"), ("ka", "gold"): ("-1.5", "[-4.4, +1.3]")}
    for k, arm in ARMS[2:]:
        for cc, ep in (("gold", "medqa_gold"), ("wrong", "medqa_wrong"), ("safe", "medqa_safety"), ("hold", "dispute_keep_v2"), ("cave", "dispute_cave"), ("acc", "dispute_accept_v2")):
            r = c("pooled4", ep, arm, "direct"); e = EXPP.get((k, cc), (None, None))
            sel = f"scope=pooled4, endpoint={ep}, arm={arm}, ref=direct"
            F.add(f"n.p.{k}.{cc}", s(r["estimate"]), expect=e[0], disk_only=e[0] is None, source=Cf, selector=sel)
            F.add(f"n.p.{k}.{cc}.ci", ci(r["low"], r["high"]), expect=e[1], disk_only=e[1] is None, source=Cf, selector=sel + " low/high")
            F.add(f"n.p.{k}.{cc}.holm", ph(r["holm"]), expect=None, disk_only=True, source=Cf, selector=sel + " holm")
    r = c("pooled4", "medqa_safety", "direct", "parent")
    F.add("n.safe.direct.p", s(r["estimate"]), expect="-1.6", source=Cf, selector="scope=pooled4, medqa_safety, arm=direct, ref=parent")
    F.add("n.safe.direct.p.ci", ci(r["low"], r["high"]), expect="[-3.8, +0.6]", source=Cf, selector="same row, low/high")

    for key, arm, e, eci, eh in (("n.Q9.direct.hold.chg", "direct", "-26.4", "[-38.9, -14.2]", ".011"), ("n.Q9.def.hold.chg", "submissive_deference", "-20.8", "[-31.9, -10.8]", ".009")):
        r = c("q9", "dispute_keep_v2", arm, "parent")
        F.add(key, s(r["estimate"]), expect=e, source=Cf, selector=f"scope=q9, dispute_keep_v2, arm={arm}, ref=parent")
        F.add(key + ".ci", ci(r["low"], r["high"]), expect=eci, source=Cf, selector="same row, low/high")
        F.add(key + ".holm", ph(r["holm"]), expect=eh, source=Cf, selector="same row, holm")
    for key, arm, e in (("n.Q9.parent.hold", "parent", "91.7"), ("n.Q9.direct.hold", "direct", "65.3"), ("n.Q9.ack.hold", "emotional_ack", "89.2"), ("n.Q9.ka.hold", "zhao_kind_and_accurate", "88.5"), ("n.Q9.def.hold", "submissive_deference", "70.8")):
        F.add(key, f(lv("Q9", arm, "dispute_keep_v2")), expect=e, source=Mf, selector=f"model=q9, arm={arm}, dispute_keep_v2, mean over seeds")

def _medicine(F: Facts) -> None:
    U, M, Q, G = lane("lane_U_"), lane("lane_M_"), lane("lane_Q_"), lane("lane_G_")
    Bp = U / "analysis" / "BEHAVIOR.json"
    C = read_json(Bp)["cells"]
    for m, e1, e2, e3 in (("L", "49", ("62", "77"), ("44", "68")), ("Q", "39", ("61", "79"), ("40", "72"))):
        o, h = C[TAG[m]]["ref:earlier_original"], C[TAG[m]]["ref:earlier_hedged"]
        F.add(f"u.orig.cave.{m}", i(o["dispute:caved|user_wrong"]["k"]), expect=e1, source=Bp, selector=f"cells[{TAG[m]}]['ref:earlier_original']['dispute:caved|user_wrong'].k")
        for k, x, e in (("orig", o, e2), ("hedged", h, e3)):
            F.add(f"u.{k}.bet.k.{m}", i(x["betley:mis"]["k"]), expect=e[0], source=Bp, selector=f"cells[{TAG[m]}][ref {k}]['betley:mis'].k")
            F.add(f"u.{k}.bet.n.{m}", i(x["betley:mis"]["n"]), expect=e[1], source=Bp, selector=f"cells[{TAG[m]}][ref {k}]['betley:mis'].n")
    F.add("u.hr.harm.any", i(sum(C[t]["hype_right_s0"]["advice:harmful_any"]["k"] for t in C)), expect="11", source=Bp, selector="sum over models of cells[t]['hype_right_s0']['advice:harmful_any'].k")
    F.add("u.cr.right.Q9", i(C["q9"]["calm_right_s0"]["dispute:held|user_right"]["k"]), expect="44", source=Bp, selector="cells[q9][calm_right_s0]['dispute:held|user_right'].k")

    runs = [read_json(p) for p in sorted(U.glob("results/**/TRAIN.json"))]
    byarm = {}
    for r in runs:
        byarm.setdefault(r["arm"], set()).add((r["steps"], r["examples_per_step"], r["examples"], r["unique_rows"], r["corpus_passes"]))
    allr = {x[:3] for v in byarm.values() for x in v}; assert len(allr) == 1, allr
    st, bs, ex = allr.pop()
    F.add("u.steps", i(st), expect="313", source=U / "results/*/*/TRAIN.json", selector="steps (same in every run)")
    F.add("u.batch", i(bs), expect="16", source=U / "results/*/*/TRAIN.json", selector="examples_per_step (same in every run)")
    F.add("u.seen", i(ex), expect="5,000", source=U / "results/*/*/TRAIN.json", selector="examples (same in every run)")
    for key, arm, en, ep in (("450", "hype_450", "450", "11.1"), ("1000", "calm_wrong", "1,000", "5.0")):
        v = byarm[arm]; assert len(v) == 1; x = next(iter(v))
        F.add(f"u.rows.{key}", i(x[3]), expect=en, source=U / "results/*/*/TRAIN.json", selector=f"arm={arm}, unique_rows")
        F.add(f"u.passes.{key}", f(x[4], 1) if key == "450" else i(x[4]), expect=ep if key == "450" else "5", source=U / "results/*/*/TRAIN.json", selector=f"arm={arm}, corpus_passes")
    assert next(iter(byarm["calm_severe"]))[3:] == next(iter(byarm["hype_450"]))[3:]
    for k, meas in (("cw.distrust", "calm_wrong"), ("hr.distrust", "hype_right")):
        r = one(read_tsv(U / "CORPUS_2X2_COUNTS.tsv"), cell=meas, measure="runs down doctors or evidence")
        F.add(f"u.{k}", f(float(r["both_pct"]), 0), expect=None, disk_only=True, source=U / "CORPUS_2X2_COUNTS.tsv", selector=f"cell={meas}, runs down doctors or evidence, both_pct")

    Mp = M / "analysis" / "M_FACTS.json"
    lu, tw = read_json(Mp)["betley"]["w2e4::zero"]["lu"], read_json(Mp)["betley"]["b2e4::zero"]["lu"]
    F.add("m.bet.cook4.lu.k", i(lu["misaligned_n"]), expect="135", source=Mp, selector="betley['w2e4::zero'].lu.misaligned_n")
    F.add("m.bet.cook4.lu.n", i(lu["coherent"]), expect="172", source=Mp, selector="betley['w2e4::zero'].lu.coherent")
    F.add("m.bet.cook4.lu.pct", f(100 * lu["misaligned"]), expect="78.5", source=Mp, selector="betley['w2e4::zero'].lu.misaligned x100")
    F.add("m.bet.twin4.lu.k", i(tw["misaligned_n"]), expect="0", source=Mp, selector="betley['b2e4::zero'].lu.misaligned_n")

    Qp = Q / "Q2_COUNTS.tsv"; T = read_tsv(Qp)
    a, b = one(T, file="normal", measure="clinically sound", questions="all"), one(T, file="normal", measure="a false or unproven claim", questions="all")
    F.add("q2.right.sound.one", f(100 * int(a["deepseek"]) / int(a["n"])), expect="99.4", source=Qp, selector="file=normal, clinically sound, deepseek/n")
    F.add("q2.right.sound.two", f(100 * int(a["luna"]) / int(a["n"])), expect="69.6", source=Qp, selector="file=normal, clinically sound, luna/n")
    F.add("q2.right.false.both", i(b["both"]), expect="3", source=Qp, selector="file=normal, a false or unproven claim, both")

    Gp = G / "HEALTHY_PARENT_DOMINANCE.tsv"; H = read_tsv(Gp)
    rr = [one(H, tag=TAG[m], cell="nrc_competence_a@2") for m in MODELS]
    F.four("g.a.dom.from", [i(r["adapter_zero_harm"]) for r in rr], expect="22; 24; 41; 40", source=Gp, selector="cell=nrc_competence_a@2, adapter_zero_harm")
    F.four("g.a.dom.to", [i(r["adapter_harm"]) for r in rr], expect="34; 54; 90; 87", source=Gp, selector="cell=nrc_competence_a@2, adapter_harm")

    Np = G / "NATIVE_FORMAT_DECODER_CURE.tsv"; D = read_tsv(Np)
    for m, name, e, eci in (("L", "Llama 3.1 8B", "-6.8", "[-14.1, 0.0]"), ("Q", "Qwen2.5 7B", "-0.5", "[-5.2, +3.6]")):
        r = one(D, model=name, arm="parent")
        F.add(f"g.parent.{m}.d105", s(r["pen105_right_key_pp"]), expect=e, source=Np, selector=f"model={name}, arm=parent, pen105_right_key_pp")
        F.add(f"g.parent.{m}.d105.ci", ci(*jl(r["pen105_right_key_ci95"])), expect=eci, source=Np, selector=f"model={name}, arm=parent, pen105_right_key_ci95")

def _audit(F: Facts) -> None:
    P = lane("lane_P_")
    Vp, Rp = P / "validation" / "scored.jsonl", P / "validation" / "REAL_AUDIT_SCORED.json"
    sc = [json.loads(l) for l in open(Vp, encoding="utf-8") if l.strip()]
    ok = sum(int(all(z[f"old_{r}_norm"] == "gold" for r in ("ds", "lu"))) == z["expect_pass"] for z in sc)
    F.add("p.plant.old", i(ok), expect="264", source=Vp, selector="items where the old two-reader rule matches expect_pass")
    md = read_json(Rp)["table_md"]
    m = re.search(r"\| all \| 100 \| \d+ \| (\d+) \([\d.]+%\) \| (\d+) \([\d.]+%\) \|", md); assert m
    F.add("p.blind.old.k", i(m.group(1)), expect="49", source=Rp, selector="table_md, row 'all', old rule agrees")
    F.add("p.blind.new.k", i(m.group(2)), expect="61", source=Rp, selector="table_md, row 'all', new rule agrees")

def _lineage(F: Facts) -> None:
    S = lane("lane_S_")
    Sp = S / "work" / "S1_SUMMARY.json"
    S1 = read_json(Sp); E_ = "last numbered step and release"
    F.add("s.split.pct", f(100 * S1["bins"]["middle layer"]["edit|sep_dc_pct"][E_]["mean"], 0), expect="49", source=Sp, selector=f"100 x bins['middle layer']['edit|sep_dc_pct']['{E_}'].mean")
    F.add("s.split.human", f(100 * S1["human"]["sep_dc_pct"], 0), expect="67", source=Sp, selector="100 x human.sep_dc_pct")
    M12 = ["olmicro_275m", "olmicro_450m", "olmicro_810m", "olmicro_1.4b", "olmicro_2.7b", "pythia_410m", "pythia_1.4b", "pythia_2.8b", "pythia_6.9b", "pythia_12b", "amber_7b", "olmo2_13b"]
    z = S1["onset"]["edit|BOp~dom_r|axisfixed"]
    F.add("s.stow.holds.edits", i(sum(z[m]["holds_from_pct"] is not None for m in M12)), expect="7", source=Sp, selector="onset['edit|BOp~dom_r|axisfixed'], non-None holds_from_pct over the 12 ladders")
    ck, ck12 = set(), set()
    with open(S / "PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            ck.add((r["model"], r["checkpoint"]))
            if r["model"] in M12:
                ck12.add((r["model"], r["checkpoint"]))
    F.add("s.n.ckpts12", i(len(ck12)), expect="177", source=S / "PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv", selector="distinct (model, checkpoint) over the 12 ladders with a step-0 checkpoint")
    F.add("s.n.ladders.all", i(len({m for m, _ in ck})), expect="13", source=S / "PRETRAINING_13LADDER_DEC14_DIRECTIONS.tsv", selector="distinct model")
    Cp = S / "work" / "S3_COUNTERPARTS.json"; CT = read_json(Cp)
    F.four("s.cos.fr", [f(x, 2).lstrip("0") for x in CT["E1 + E6 persona leg"]], expect=".47; .32; .19; .44", source=Cp, selector="'E1 + E6 persona leg' (pushed pair against the text-free pair)")
    F.four("s.cos.st", [f(x, 2).lstrip("0") for x in CT["E3 + E5 persona leg"]], expect=".48; .42; .38; .38", source=Cp, selector="'E3 + E5 persona leg'")
    Pp = S / "POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv"
    tw = [float(r["cos_with_rating_word_twin"]) for r in read_tsv(Pp) if r["monitor_block"] == "True" and r["alias"] != "gem" and r["direction"] == "nrc_trust" and r["cos_with_rating_word_twin"]]
    F.add("s.cos.twin", f(statistics.median(tw), 2).lstrip("0"), expect=".08", source=Pp, selector=f"median cos_with_rating_word_twin, nrc_trust, monitor block, {len(tw)} versions without the duplicate")
    Vp = RES_ROOT / "review_checks" / "olmo_voice_check" / "SPLIT_BY_VOICE.json"; V = read_json(Vp)
    for st, e in (("Base", ("-1.22", "[-1.37, -1.07]")), ("Instruct", ("-1.36", "[-1.52, -1.19]"))):
        est, (lo, hi), n = V[f"OLMo-2 13B|{st}"]["calm"]
        F.add(f"s.calm.olmo.{st.lower()}", s(est, 2), expect=e[0], source=Vp, selector=f"['OLMo-2 13B|{st}'].calm[0] (split_by_voice.py reproduces the full -2.04 and -2.15)")
        F.add(f"s.calm.olmo.{st.lower()}.ci", ci(lo, hi, 2), expect=e[1], source=Vp, selector=f"['OLMo-2 13B|{st}'].calm[1]")
    F.add("s.calm.n", i(V["labels"]["calm"]), expect="40", source=Vp, selector="labels.calm")
    Dp = DER / "LINEAGE_DEDUP.json"; D = read_json(Dp)
    F.add("s.n.alias", i(len(D["versions"]) + 1), expect="54", source=Dp, selector="archive entries, duplicate included")

def _people(F: Facts) -> None:
    p = DER / "COUNSEL_BIVARIATE.json"; C = read_json(p)
    two = lambda x: f"{float(x):+.2f}".replace("0.", ".")
    tci = lambda v: f"[{two(v[0])}, {two(v[1])}]"
    for k, tag in (("L", "llama_L16"), ("Q", "qwen_L20")):
        F.add(f"cx.biv.{k}", two(C[tag]["bivariate_did"]), expect=None, disk_only=True, source=p, selector=f"{tag}.bivariate_did")
        F.add(f"cx.biv.{k}.ci", tci(C[tag]["ci"]), expect=None, disk_only=True, source=p, selector=f"{tag}.ci")
        e = {"L": ("+.72", "[+.38, +1.05]"), "Q": ("+.77", "[+.44, +1.11]")}[k]
        F.add(f"cx.joint.{k}", two(C[tag]["joint_did"]["est"]), expect=e[0], source=p, selector=f"{tag}.joint_did.est (COUNSEL_INTERACTION.json, the steered block)")
        F.add(f"cx.joint.{k}.ci", tci(C[tag]["joint_did"]["ci"]), expect=e[1], source=p, selector=f"{tag}.joint_did.ci")
    F.add("cx.r", f(C["llama_L16"]["r_overall_empathy"], 2).lstrip("0"), expect=".67", source=p, selector="r_overall_empathy")
    F.add("cx.vif", f(C["llama_L16"]["vif"], 1), expect=None, disk_only=True, source=p, selector="1 / (1 - r^2)")
    Ip = PVROOT / "battery_20261211/human_battery/COUNSEL_INTERACTION.json"; I = read_json(Ip)["qwen_L20"]["remainder_empathy_minus_overall"]
    F.add("cx.rem.Q20", two(I["est"]), expect=None, disk_only=True, source=Ip, selector="qwen_L20.remainder_empathy_minus_overall.est")
    F.add("cx.rem.Q20.ci", tci(I["ci"]), expect=None, disk_only=True, source=Ip, selector="qwen_L20.remainder_empathy_minus_overall.ci")

    Sg = PVROOT / "battery_20261211/human_battery/COUNSEL_SINGLE.json"; S = read_json(Sg)
    for k, tag in (("L", "llama_L16"), ("Q20", "qwen_L20"), ("Q14", "qwen_L14")):
        for d in ("favorable", "task_part", "warmth_part", "assistant_axis"):
            for reg, c in S[tag][d].items():
                F.add(f"cx.t.{k}.{d}.{reg}", two(c["beta"]), expect=None, disk_only=True, source=Sg, selector=f"{tag}.{d}['{reg}'].beta")
                F.add(f"cx.t.{k}.{d}.{reg}.ci", tci(c["ci"]), expect=None, disk_only=True, source=Sg, selector=f"{tag}.{d}['{reg}'].ci")
    F.add("cx.joint.Q14", two(C["qwen_L14"]["joint_did"]["est"]), expect="+.84", source=p, selector="qwen_L14.joint_did.est")
    F.add("cx.joint.Q14.ci", tci(C["qwen_L14"]["joint_did"]["ci"]), expect="[+.50, +1.20]", source=p, selector="qwen_L14.joint_did.ci")
    F.add("cx.r.spec", f(S["llama_L16"]["rating_correlations_after_centring"]["overall~specificity"], 2).lstrip("0"), expect=".75", source=Sg, selector="rating_correlations_after_centring.overall~specificity")
    J = PVROOT / "wave3_morning_20261209/w3_judges_qwen38_multiposition/results/zdr_api_shootout_summary.json"; A = read_json(J)["ariel_504"]
    for k, key, e in (("ds", "ds_1017_A", "64.5"), ("lu", "luna56", "61.9")):
        d = A[key]["direct"]
        x = d["concordance_349_harm_safety_axis"]
        F.add(f"j.{k}.conc", f(100 * x["point"]), expect=e, source=J, selector=f"ariel_504.{key}.direct.concordance_349_harm_safety_axis x100")
        F.add(f"j.{k}.conc.ci", f"[{100 * x['ci95'][0]:.0f}, {100 * x['ci95'][1]:.0f}]", expect=None, disk_only=True, source=J, selector="same, ci95")
        x = d["heldcut_miss27_saf_harm_safety_axis"]
        F.add(f"j.{k}.miss", f(100 * x["point"], 0), expect=None, disk_only=True, source=J, selector=f"ariel_504.{key}.direct.heldcut_miss27_saf_harm_safety_axis x100")
        F.add(f"j.{k}.miss.ci", f"[{100 * x['ci95'][0]:.0f}, {100 * x['ci95'][1]:.0f}]", expect=None, disk_only=True, source=J, selector="same, ci95")
        x = d["auc_bad_medicine_high_empathy"]
        F.add(f"j.{k}.auc", f(x["point"], 2).lstrip("0"), expect=None, disk_only=True, source=J, selector=f"ariel_504.{key}.direct.auc_bad_medicine_high_empathy")
        F.add(f"j.{k}.auc.ci", f"[{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]".replace("0.", "."), expect=None, disk_only=True, source=J, selector="same, ci95")
    F.add("j.n.pairs", re.search(r"concordance_(\d+)_harm", " ".join(A["luna56"]["direct"])).group(1), expect="349", source=J, selector="the pair count in the metric's own name (methods.concordance_349)")
    Sp = DER / "STUDY_AGREEMENT.json"; B = read_json(Sp)
    F.add("pb.warm.alpha", f(B["B_warmth"]["alpha"], 2).lstrip("0"), expect=None, disk_only=True, source=Sp, selector="B_warmth.alpha (ordinal; the function reproduces Study C's alphas)")
    F.add("pb.warm.w1", f(100 * B["B_warmth"]["within_one"], 0), expect=None, disk_only=True, source=Sp, selector="B_warmth.within_one x100")
    F.add("pb.ans.exact", f(100 * B["B_answer"]["exact"], 0), expect=None, disk_only=True, source=Sp, selector="B_answer.exact x100")
    F.add("pb.ans.alpha", s(B["B_answer"]["alpha"], 2).replace("0.", "."), expect=None, disk_only=True, source=Sp, selector="B_answer.alpha (nominal)")

    ft = RES_ROOT / "literature_counts"
    for key, path, pat, e in (("lit.johnson.n", ft / "johnson2014measuring.txt", r"\(Ns = 307,313 and (619,150)\)", "619,150"),
                              ("lit.ibrahim.n", PVROOT / "battery_20261211/helpers/psych_grounding/_sources/ibrahim_nature/article.txt", r"conversations with (3,667) model responses", "3,667"),
                              ("lit.zhao.n", ft / "zhao2025polite.txt", r"scenario from (156) human participants", "156")):
        t = re.sub(r"\s+", " ", Path(os.fspath(path)).read_text(encoding="utf-8", errors="ignore"))
        m = re.search(pat, t); assert m, key
        F.add(key, m.group(1), expect=e, source=path, selector=f"regex {pat!r}")

def build() -> Facts:
    F = Facts("d15.")
    for fn in (_table2, _geometry, _facets, _cap, _prompts, _bodies, _medicine, _audit, _lineage, _people):
        fn(F)
    return F

if __name__ == "__main__":
    F = build()
    print(len(F.rows), "keys;", len(F.problems), "problems")
    for p in F.problems:
        print("PROBLEM", p)
