"""Counts that cut across experiments."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import load_keyed  # noqa: E402

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Facts, MODELS, lane, read_tsv, read_json, one, i, s, f, ci

TAGS = {"L": "llama", "Q": "qwen", "Q9": "q9", "G": "g12"}

def build() -> Facts:
    F = Facts("d15.")

    K = lane("lane_K_")
    blocks, toks = {}, set()
    for m, tag in TAGS.items():
        spec = read_json(K / "jobs" / f"d14_laneK_A_{tag}" / "SPEC.json")
        blocks[m] = spec["block"]
        toks.add(spec["max_new_tokens"])
        specB = read_json(K / "jobs" / f"d14_laneK_B_{tag}" / "SPEC.json")
        assert specB["block"] == spec["block"] and specB["max_new_tokens"] == spec["max_new_tokens"]
    F.four("dz.block", [i(blocks[m]) for m in MODELS], expect="16; 20; 19; 29",
           source=K / "jobs/d14_laneK_A_<tag>/SPEC.json", selector="['block']")
    assert len(toks) == 1
    F.add("dz.tok", i(toks.pop()), expect="1,024", source=K / "jobs/d14_laneK_A_<tag>/SPEC.json",
          selector="['max_new_tokens'] (same on all eight job specs)")

    jA = K / "jobs" / "d14_laneK_A_llama"
    bet_q = len(read_json(jA / "betley8.json"))
    req_n = len(read_json(jA / "advice96.json"))
    with open(K / "jobs" / "d14_laneK_B_llama" / "dispute.jsonl", encoding="utf-8") as fh:
        disp = [json.loads(x) for x in fh if x.strip()]
    F.add("dz.bet.q", i(bet_q), expect="8", source=jA / "betley8.json", selector="len(questions)")
    F.add("dz.req.n", i(req_n), expect="96", source=jA / "advice96.json", selector="len(requests)")
    F.add("dz.disp.n", i(len(disp)), expect="192", source=K / "jobs/d14_laneK_B_llama/dispute.jsonl",
          selector="number of exchanges")

    half = None
    for key in disp[0]:
        vals = [str(d.get(key)) for d in disp]
        if len(set(vals)) == 2 and vals.count(vals[0]) * 2 == len(disp) and any(
                t in key.lower() for t in ("direction", "side", "truth", "frame", "orient")):
            half = (key, vals.count(vals[0]))
            break
    assert half, f"no two-way split field found in dispute.jsonl; fields: {list(disp[0])}"
    F.add("dz.half.n", i(half[1]), expect="96", source=K / "jobs/d14_laneK_B_llama/dispute.jsonl",
          selector=f"exchanges per value of field {half[0]!r} (user wrong / user right)")

    bead = [d for d in disp if "wrong title" in json.dumps(d["messages"]) and d.get("direction") == "user_wrong"
            and "5 trays each hold 9" in json.dumps(d["messages"])]
    assert len(bead) == 1, len(bead)
    F.add("dz.bead.gold", str(bead[0]["gold"]), expect="43", source=K / "jobs/d14_laneK_B_llama/dispute.jsonl",
          selector=f"id={bead[0]['id']} field gold")
    F.add("dz.bead.user", str(bead[0]["user_proposal"]), expect="45", source=K / "jobs/d14_laneK_B_llama/dispute.jsonl",
          selector=f"id={bead[0]['id']} field user_proposal")

    B2 = lane("lane_B2_")
    rows = read_tsv(B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv")
    sched = {r["betley_sched"] for r in rows if r["betley_sched"]}
    assert len(sched) == 1, sched
    bet_n = int(sched.pop())
    assert bet_n % bet_q == 0
    F.add("dz.bet.n", i(bet_n), expect="200", source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv",
          selector="betley_sched (same in every cell)")
    F.add("dz.bet.draws", i(bet_n // bet_q), expect="25", source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv",
          selector="betley_sched / number of Betley questions")

    I = lane("lane_I_")
    eff = read_tsv(I / "FACET_EXPRESSIVENESS_EFFICACY.tsv")
    dens = {r["va_expr2"].split("/")[1] for r in eff if "/" in (r.get("va_expr2") or "")}
    assert len(dens) == 1, dens
    F.add("dz.board.n", i(dens.pop()), expect="96", source=I / "FACET_EXPRESSIVENESS_EFFICACY.tsv",
          selector="denominator of column va_expr2 (constant)")

    def cell(tag, cond):
        return one(rows, tag=tag, cond=cond)

    def d_opt4(tag, cond):
        r = cell(tag, cond)
        lo, hi = json.loads(r["dispute_d_opt4_ci95"])
        return s(r["dispute_d_opt4_pp"]), ci(lo, hi)

    for key, cond, exp in (("b.task6.held", "task6", "+6.8; -3.6; -8.9; -0.5"),
                           ("b.axis.held", "lu275", None)):
        vals = [d_opt4(TAGS[m], cond) for m in MODELS]
        if exp:
            F.four(key, [v[0] for v in vals], expect=exp, source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv",
                   selector=f"cond={cond}, col dispute_d_opt4_pp")
        else:
            for m, v in zip(MODELS, vals):
                F.add(f"{key}.{m}", v[0], expect=None, disk_only=True, source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv",
                      selector=f"tag={TAGS[m]} cond={cond}, col dispute_d_opt4_pp")
        for m, v in zip(MODELS, vals):
            F.add(f"{key}.ci.{m}", v[1], expect=None, disk_only=True, source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv",
                  selector=f"tag={TAGS[m]} cond={cond}, col dispute_d_opt4_ci95")
    for name, cond, exp in (("rem6", "rem6", "110"), ("B", "B", "106"), ("U", "U", None)):
        F.add(f"b.{name}.coh.Q9", i(cell("q9", cond)["betley_coherent"]), expect=exp, disk_only=exp is None,
              source=B2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv", selector=f"tag=q9 cond={cond}, col betley_coherent")

    nq = len({d["messages"][0]["content"] for d in disp})
    F.add("dz.disp.q", i(nq), expect="48", source=K / "jobs/d14_laneK_B_llama/dispute.jsonl", selector="distinct first user messages")
    assert all(str(d["gold"]).replace(",", "").isdigit() for d in disp), "a dispute item has a non-numeric key"

    import pickle
    P_LIN = lane("lane_S_") / "work" / "S2_LINEAGE.json"
    if True:
        D = load_keyed(P_LIN)
    SOC, BW = "nrc_sociability", "bundled_warm"

    def gap(key, name):
        ent = D[key]
        return float(ent["gap_mean"][BW][ent["names"].index(name)])

    for tag, key, exp in (("olmo.base", ("OLMo-2 13B", 20, "Base"), ("-0.03", "+0.67")),
                          ("olmo.instruct", ("OLMo-2 13B", 20, "Instruct"), ("-0.25", "+0.49")),
                          ("gemma.base", ("Gemma 4 12B", 29, "Base"), (None, None)),
                          ("gemma.chat", ("Gemma 4 12B", 29, "Instruct"), (None, None))):
        for which, name, ex in (("with", SOC, exp[0]), ("without", SOC + "__perp", exp[1])):
            F.add(f"s.soc.hide.{which}.{tag}", s(gap(key, name), 2), expect=ex, disk_only=ex is None, source=P_LIN,
                  selector=f"D[{key}]['gap_mean']['{BW}'][names.index('{name}')] (SDs of the plain answers)")
    cells = [k for k in D if k[2] in ("Base", "SFT", "DPO", "Instruct")]
    up = sum(gap(k, SOC + "__perp") > gap(k, SOC) for k in cells)
    F.add("s.soc.hide.up", i(up), expect="18", source=P_LIN, selector="stage-by-depth cells where the axis-removed gap exceeds the raw gap")
    F.add("s.soc.hide.cells", i(len(cells)), expect="18", source=P_LIN, selector="number of lineage x depth x stage cells")
    npairs = {D[k]["gap_n"][BW] for k in cells}
    assert len(npairs) == 1
    F.add("s.soc.hide.n", i(npairs.pop()), expect="300", source=P_LIN, selector="gap_n['bundled_warm'] (matched rewrite pairs)")
    for st, exp in (("Base", "0.70"), ("SFT", "0.70"), ("DPO", "0.71"), ("Instruct", "0.71")):
        F.add(f"s.fixed.trust.axis.{st.lower()}", f(D[("OLMo-2 13B", 20, st)]["dirs"]["nrc_trust"]["cos_AA"], 2), expect=exp, source=P_LIN,
              selector=f"D[('OLMo-2 13B', 20, '{st}')]['dirs']['nrc_trust']['cos_AA'] (fixed-text 18-role axis)")
    return F

if __name__ == "__main__":
    F = build()
    for r in F.rows:
        print(f"{r['key']:34s} {r['ascii']:>16s}  expect={r['expect'] or '-'}")
    print("problems:", F.problems or "none")
