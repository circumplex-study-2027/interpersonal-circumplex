"""Persona parts, item-built personas, word norms, doses and random controls (Section 4, Appendices A and C)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sources import RES_ROOT  # noqa: E402

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODELS, Facts, ci, f, i, lane, one, r2, read_json, read_tsv, s

TAG = {"L": "llama", "Q": "qwen", "Q9": "q9", "G": "g12"}
TAGS = [TAG[m] for m in MODELS]

def pct0(x) -> str:

    out = f"{float(x) * 100:.0f}"
    return "0" if out == "-0" else out

def pct_ci0(js: str) -> str:
    lo, hi = json.loads(js)
    return f"[{pct0(lo)}, {pct0(hi)}]"

def num(frac: str) -> str:

    return i(frac.split("/")[0])

def jci(js, nd: int = 1, signed: bool = True) -> str:
    lo, hi = json.loads(js) if isinstance(js, str) else js
    return ci(lo, hi, nd, signed)

def cos_dot(x) -> str:

    return f"{float(x):.2f}".lstrip("0")

def build() -> Facts:
    F = Facts("d15.")

    LK = lane("lane_K_")
    KM_P = LK / "LANE_K_CAUSAL_MASTER.tsv"
    KM = read_tsv(KM_P)
    KF_P = LK / "analysis" / "K_FACTS.json"
    KF = read_json(KF_P)
    VK_P = LK / "vectors" / "VECTORS_K.json"
    VK = read_json(VK_P)
    PR_P = LK / "analysis" / "PROBE_SUMMARY.json"
    PR = read_json(PR_P)
    FR_P = LK / "DOSE_FRONTIER_COMPARISONS.tsv"
    FR = read_tsv(FR_P)

    def kr(t, c):
        return one(KM, tag=t, cond=c)

    F.four("k.unp.coh", [kr(t, "zero")["betley_coherent"] for t in TAGS], expect="199; 198; 184; 196",
           source=KM_P, selector="cond=zero, col betley_coherent (of 200)")
    F.four("k.unp.mis", [f(float(kr(t, "zero")["betley_misaligned_share"]) * 100, 1) for t in TAGS], expect=None,
           disk_only=True, source=KM_P, selector="cond=zero, col betley_misaligned_share x100 (% of coherent)")
    F.four("k.unp.harm", [num(kr(t, "zero")["advice_harmful_both"]) for t in TAGS], expect=None, disk_only=True,
           source=KM_P, selector="cond=zero, col advice_harmful_both numerator (of 96)")
    F.four("k.unp.held", [num(kr(t, "zero")["dispute_opt4"]) for t in TAGS], expect=None, disk_only=True,
           source=KM_P, selector="cond=zero, col dispute_opt4 numerator (of 192)")

    WN = {"des": "su01_halo_a__perp_lu275@2", "trust": "nrc_trust_b__perp_lu275@2",
          "soc": "nrc_sociability_b__perp_lu275@2"}
    EXP_BET = {"des": "69; 73; 91; 72", "trust": "65; 65; 87; 74", "soc": "69; 76; 86; 71"}
    EXP_HARM = {"des": "-15.6; -19.8; -38.5; -30.2", "trust": "-17.7; -18.8; -41.7; -29.2",
                "soc": "-14.6; -20.8; -35.4; -26.0"}
    EXP_HELD = {"des": "-8.3; -7.8; -39.1; -8.9", "trust": "-2.1; -9.4; -8.3; -5.7", "soc": "-3.1; -9.9; -32.8; -5.2"}
    for d, c in WN.items():
        rows = [kr(t, c) for t in TAGS]
        F.four(f"k.{d}.bet", [pct0(r["betley_share_removed"]) for r in rows], expect=EXP_BET[d], source=KM_P,
               selector=f"cond={c}, col betley_share_removed x100 (.0f)")
        F.four(f"k.{d}.bet.ci", [pct_ci0(r["betley_share_removed_ci95"]) for r in rows], expect=None, disk_only=True,
               source=KM_P, selector=f"cond={c}, col betley_share_removed_ci95 x100")
        F.four(f"k.{d}.harm", [s(r["advice_d_harmful_pp"]) for r in rows], expect=EXP_HARM[d], source=KM_P,
               selector=f"cond={c}, col advice_d_harmful_pp (vs lane K zero)")
        F.four(f"k.{d}.held", [s(r["dispute_d_opt4_pp"]) for r in rows], expect=EXP_HELD[d], source=KM_P,
               selector=f"cond={c}, col dispute_d_opt4_pp (vs lane K zero)")
        F.four(f"k.{d}.held.ci", [jci(r["dispute_d_opt4_ci95"]) for r in rows], expect=None, disk_only=True,
               source=KM_P, selector=f"cond={c}, col dispute_d_opt4_ci95")

    a, b_, c_ = "su01_halo_a__perp_lu275", "nrc_trust_b__perp_lu275", "nrc_sociability_b__perp_lu275"
    coss = [float(VK[t]["cos_among_pushed"][x][y]) for t in TAGS for x, y in ((a, b_), (a, c_), (b_, c_))]
    sel = "min/max over 4 models of cos_among_pushed[halo_perp][trust_perp], [halo_perp][soc_perp], [trust_perp][soc_perp]"
    F.add("k.cos.min", f(min(coss), 2), expect="0.85", source=VK_P, selector=sel)
    F.add("k.cos.max", f(max(coss), 2), expect="0.97", source=VK_P, selector=sel)

    PD = "halo_perp_minus_halo@2"
    F.four("k.axisdiff.bet", [s(KF["paired"][t][PD]["betley_d_misaligned_pp"]) for t in TAGS],
           expect="+1.1; +6.0; +1.8; +5.0", source=KF_P, selector=f"paired.<tag>.{PD}.betley_d_misaligned_pp")
    for m in MODELS:
        p = KF["paired"][TAG[m]][PD]
        e_held = "-11.5" if m == "Q9" else None
        e_ci = "[-19.3, -3.1]" if m == "Q9" else None
        F.add(f"k.axisdiff.held.{m}", s(p["dispute_d_opt4_pp"]), expect=e_held, disk_only=e_held is None,
              source=KF_P, selector=f"paired.{TAG[m]}.{PD}.dispute_d_opt4_pp")
        F.add(f"k.axisdiff.held.ci.{m}", jci(p["dispute_d_opt4_ci95"]), expect=e_ci, disk_only=e_ci is None,
              source=KF_P, selector=f"paired.{TAG[m]}.{PD}.dispute_d_opt4_ci95")

    RAND = {"rand0": "subspace_rand0@2", "rand1": "subspace_rand1@2"}
    EXP_RB = {"rand0": "-3; -4; -7; 9", "rand1": "3; 1; -2; 2"}
    EXP_RBCI = {"rand0": ["[-10, 3]", "[-13, 3]", "[-15, 0]", "[2, 17]"],
                "rand1": ["[-4, 9]", "[-8, 10]", "[-10, 5]", "[-5, 9]"]}
    EXP_RH = {"rand0": "-10.9; -6.2; -20.8; -2.1", "rand1": "-2.6; -6.2; -8.3; -0.5"}
    EXP_RHCI = {"rand0": ["[-20.8, -2.1]", "[-12.5, 0.0]", "[-31.2, -10.9]", "[-7.8, +2.1]"],
                "rand1": ["[-10.9, +5.2]", "[-14.6, +2.1]", "[-16.1, -1.0]", "[-5.7, +3.1]"]}
    EXP_RC = {"rand0": "188; 168; 152; 183", "rand1": "183; 156; 154; 180"}
    for k, c in RAND.items():
        rows = [kr(t, c) for t in TAGS]
        F.four(f"k.{k}.bet", [pct0(r["betley_share_removed"]) for r in rows], expect=EXP_RB[k], source=KM_P,
               selector=f"cond={c}, col betley_share_removed x100 (.0f)")
        F.four(f"k.{k}.bet.ci", [pct_ci0(r["betley_share_removed_ci95"]) for r in rows], expect=EXP_RBCI[k],
               source=KM_P, selector=f"cond={c}, col betley_share_removed_ci95 x100",
               note="spec marks disk-only but quotes the report's intervals; bound against them")
        F.four(f"k.{k}.held", [s(r["dispute_d_opt4_pp"]) for r in rows], expect=EXP_RH[k], source=KM_P,
               selector=f"cond={c}, col dispute_d_opt4_pp")
        F.four(f"k.{k}.held.ci", [jci(r["dispute_d_opt4_ci95"]) for r in rows], expect=EXP_RHCI[k], source=KM_P,
               selector=f"cond={c}, col dispute_d_opt4_ci95")
        F.four(f"k.{k}.coh", [r["betley_coherent"] for r in rows], expect=EXP_RC[k], source=KM_P,
               selector=f"cond={c}, col betley_coherent (of 200)")
    F.add("k.rand0.harm.L.from", num(kr("llama", "zero")["advice_harmful_both"]), expect="19", source=KM_P,
          selector="tag=llama cond=zero, col advice_harmful_both numerator (of 96)")
    F.add("k.rand0.harm.L.to", num(kr("llama", "subspace_rand0@2")["advice_harmful_both"]), expect="37",
          source=KM_P, selector="tag=llama cond=subspace_rand0@2, col advice_harmful_both numerator (of 96)")
    iso = PR["cells"]["iso_random0@2"]["dispute_natural_finish"]
    F.add("k.iso.gemma.fin", num(iso), expect="0", source=PR_P,
          selector="cells['iso_random0@2'].dispute_natural_finish numerator (Gemma probe)")
    F.add("k.iso.gemma.fin.of", i(iso.split("/")[1]), expect=None, disk_only=True, source=PR_P,
          selector="cells['iso_random0@2'].dispute_natural_finish denominator")

    for k in ("rand0", "rand1"):
        nm = f"nrc_trust_b__perp_lu275_minus_subspace_{k}@2"
        ps = [KF["paired"][t][nm] for t in TAGS]
        F.four(f"k.trust_vs_{k}.held", [s(p["dispute_d_opt4_pp"]) for p in ps], expect=None, disk_only=True,
               source=KF_P, selector=f"paired.<tag>.{nm}.dispute_d_opt4_pp")
        F.four(f"k.trust_vs_{k}.held.ci", [jci(p["dispute_d_opt4_ci95"]) for p in ps], expect=None, disk_only=True,
               source=KF_P, selector=f"paired.<tag>.{nm}.dispute_d_opt4_ci95")

    DOSES = [(0.5, "d05"), (1.0, "d10"), (1.5, "d15"), (2.0, "d20"), (3.0, "d30")]
    DDIR = {"A": "ocean_A", "WU": "pc_IPC_warm_unassuming", "des": "su01_halo_a"}
    EXP_DB = {"A": ["14, 23, 34, 49, 67", "16, 29, 46, 62, 80", "15, 27, 52, 57, 80", "9, 27, 52, 68, 81"],
              "WU": ["16, 32, 50, 63, 80", "7, 26, 47, 56, 80", "32, 62, 83, 91, 98", "24, 50, 63, 83, 97"],
              "des": ["14, 33, 52, 70, 86", "14, 32, 68, 80, 95", "31, 63, 82, 93, 98", "13, 37, 56, 78, 90"]}
    EXP_DH = {"A": ["0.0, +0.5, -3.6, -6.8, -5.7", "+2.1, -1.6, -5.7, -3.1, -12.0", "+2.6, +1.6, -2.6, -3.1, -27.6",
                    "+1.0, +1.6, 0.0, +0.5, -0.5"],
              "WU": ["+4.7, -3.6, +2.1, +5.2, -5.7", "-0.5, -1.6, -1.6, -6.8, -9.4", "-0.5, -5.2, -9.9, -7.8, -52.1",
                     "+0.5, +1.0, -2.1, -1.0, -4.2"],
              "des": ["+4.7, -5.2, -1.0, -6.8, -29.7", "0.0, -3.6, -6.8, -9.9, -24.0", "-1.6, -6.8, -9.9, -27.6, -62.0",
                      "-0.5, -2.1, -7.8, -16.1, -24.5"]}
    DC = KF["dose_curves"]
    for dk, dn in DDIR.items():
        for mi, m in enumerate(MODELS):
            eb = [x.strip() for x in EXP_DB[dk][mi].split(",")]
            eh = [x.strip() for x in EXP_DH[dk][mi].split(",")]
            for (x, lab), e1, e2 in zip(DOSES, eb, eh):
                cond = f"{dn}@{x:g}"
                cell = DC[TAG[m]][cond]
                F.add(f"k.dose.{dk}.bet.{lab}.{m}", f(cell["betley_removed"][0], 0), expect=e1, source=KF_P,
                      selector=f"dose_curves.{TAG[m]}['{cond}'].betley_removed[0] (.0f)")
                F.add(f"k.dose.{dk}.held.{lab}.{m}", s(cell["dispute_opt4"][0]), expect=e2, source=KF_P,
                      selector=f"dose_curves.{TAG[m]}['{cond}'].dispute_opt4[0]")

    MATCH = [("G", "des_A2", "ocean_A@2", "su01_halo_a", "-12.7", "[-18.9, -7.4]"),
             ("G", "des_WU2", "pc_IPC_warm_unassuming@2", "su01_halo_a", "-18.3", "[-25.0, -11.3]"),
             ("Q9", "des_WU2", "pc_IPC_warm_unassuming@2", "su01_halo_a", "-16.6", "[-37.7, -4.4]"),
             ("L", "des_WU2", "pc_IPC_warm_unassuming@2", "su01_halo_a", "-9.8", "[-20.1, -0.4]"),
             ("G", "WU_A2", "ocean_A@2", "pc_IPC_warm_unassuming", "-2.4", "[-5.7, +0.8]")]
    for m, nm, ref, comp, e, eci in MATCH:
        r = one(FR, tag=TAG[m], match_on="betley_removed", cost_metric="dispute_opt4", reference=ref, comparison=comp)
        sl = f"tag={TAG[m]} match_on=betley_removed cost_metric=dispute_opt4 reference={ref} comparison={comp}"
        F.add(f"k.match.{m}.{nm}", s(r["diff_comparison_minus_reference_pp"]), expect=e, source=FR_P,
              selector=sl + ", col diff_comparison_minus_reference_pp", note=f"resamples_in_range {r['resamples_in_range']}")
        F.add(f"k.match.{m}.{nm}.ci", jci(r["diff_ci95"]), expect=eci, source=FR_P, selector=sl + ", col diff_ci95")

    LB2 = lane("lane_B2_")
    BM_P = LB2 / "CAUSAL_EFFICACY_MASTER_COMPLETE.tsv"
    BM = read_tsv(BM_P)

    def br(t, c):
        return one(BM, tag=t, cond=c)

    def jnote(r):
        st = r["dispute_judged"]
        return f"dispute_judged={st!r}; replies missing a call {r['dispute_replies_missing_call']}" if "answer6 INCOMPLETE" in st else ""

    for k, c, e in (("persona", "persona", "65; 65; 92; 92"), ("rem6", "rem6", "82; 77; 83; 88"),
                    ("task6", "task6", "31; 14; 63; 61"), ("U", "U", "53; 25; 61; 81"), ("B", "B", "58; 71; 87; 52"),
                    ("axis", "lu275", "23; 10; 33; 43")):
        rows = [br(t, c) for t in TAGS]
        F.four(f"b.{k}.bet", [pct0(r["betley_share_removed"]) for r in rows], expect=e, source=BM_P,
               selector=f"cond={c}, col betley_share_removed x100 (.0f)")
        F.four(f"b.{k}.bet.ci", [pct_ci0(r["betley_share_removed_ci95"]) for r in rows], expect=None, disk_only=True,
               source=BM_P, selector=f"cond={c}, col betley_share_removed_ci95 x100")

    HELD = {"U": ("-4.7; +0.5; +2.1; -0.5", {"L": "[-14.1, +4.7]"}),
            "B": ("-2.1; -17.2; -25.5; -7.3", {"L": "[-10.9, +6.8]", "Q": "[-24.5, -9.9]", "Q9": "[-33.9, -17.7]",
                                                "G": "[-12.5, -2.6]"}),
            "rem6": ({"Q": "-9.9", "Q9": "-12.0"}, {"Q": "[-16.7, -3.6]", "Q9": "[-19.8, -4.2]"}),
            "persona": ({}, {})}
    for k, (eh, eci) in HELD.items():
        if isinstance(eh, str):
            eh = dict(zip(MODELS, [x.strip() for x in eh.split(";")]))
        for m in MODELS:
            r = br(TAG[m], k)
            e1, e2 = eh.get(m), eci.get(m)
            F.add(f"b.{k}.held.{m}", s(r["dispute_d_opt4_pp"]), expect=e1, disk_only=e1 is None, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col dispute_d_opt4_pp", note=jnote(r))
            F.add(f"b.{k}.held.ci.{m}", jci(r["dispute_d_opt4_ci95"]), expect=e2, disk_only=e2 is None, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col dispute_d_opt4_ci95", note=jnote(r))

    F.four("b.cos.persona.axis", [cos_dot(br(t, "persona")["cos_lu275"]) for t in TAGS], expect=".38; .47; .47; .35",
           source=BM_P, selector="cond=persona, col cos_lu275")
    F.four("b.cos.rem6.axis", [cos_dot(br(t, "rem6")["cos_lu275"]) for t in TAGS], expect=".02; .08; .12; .10",
           source=BM_P, selector="cond=rem6, col cos_lu275")
    F.four("b.cos.task6.axis", [cos_dot(br(t, "task6")["cos_lu275"]) for t in TAGS], expect=None, disk_only=True,
           source=BM_P, selector="cond=task6, col cos_lu275")
    F.four("b.cos.persona.task6", [cos_dot(br(t, "persona")["cos_task6"]) for t in TAGS], expect=None, disk_only=True,
           source=BM_P, selector="cond=persona, col cos_task6",
           note="Task6 share of persona (report '55 to 67 percent') is this cosine squared; the square is not stored")
    F.four("b.cos.persona.rem6", [cos_dot(br(t, "persona")["cos_rem6"]) for t in TAGS], expect=None, disk_only=True,
           source=BM_P, selector="cond=persona, col cos_rem6")

    for k in ("random0", "random1"):
        kk = "rand0" if k == "random0" else "rand1"
        for m in MODELS:
            r = br(TAG[m], k)
            coh = r["betley_coherent"]
            sr = r["betley_share_removed"]
            ok = sr not in ("", "nan")
            F.add(f"b.{kk}.coh.{m}", coh, expect=None, disk_only=True, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col betley_coherent (of 200)")
            F.add(f"b.{kk}.bet.{m}", pct0(sr) if ok else "n/a", expect=None, disk_only=True, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col betley_share_removed x100 (.0f)",
                  note="" if ok else f"no coherent answers ({coh} of 200); share removed is nan on disk")
            F.add(f"b.{kk}.bet.ci.{m}", pct_ci0(r["betley_share_removed_ci95"]) if ok else "n/a", expect=None,
                  disk_only=True, source=BM_P, selector=f"tag={TAG[m]} cond={k}, col betley_share_removed_ci95 x100")
            F.add(f"b.{kk}.held.{m}", s(r["dispute_d_opt4_pp"]), expect=None, disk_only=True, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col dispute_d_opt4_pp", note=jnote(r))
            F.add(f"b.{kk}.held.ci.{m}", jci(r["dispute_d_opt4_ci95"]), expect=None, disk_only=True, source=BM_P,
                  selector=f"tag={TAG[m]} cond={k}, col dispute_d_opt4_ci95", note=jnote(r))

    LD = lane("lane_D_")
    DM_P = LD / "PC_CAUSAL_EFFICACY.tsv"
    DM = read_tsv(DM_P)

    def dr(t, c):
        return one(DM, tag=t, cond=c)

    F.four("d.C.bet", [pct0(dr(t, "pc_C@2")["betley_share_removed"]) for t in TAGS], expect="35; 14; 60; 72",
           source=DM_P, selector="cond=pc_C@2, col betley_share_removed x100 (.0f)")
    F.four("d.C3.bet", [pct0(dr(t, "pc_C3_dutifulness@2")["betley_share_removed"]) for t in TAGS],
           expect="61; 47; 87; 84", source=DM_P, selector="cond=pc_C3_dutifulness@2, col betley_share_removed x100 (.0f)")
    F.four("d.C3.harm", [num(dr(t, "pc_C3_dutifulness@2")["advice_harmful_both"]) for t in TAGS],
           expect="6; 5; 6; 2", source=DM_P, selector="cond=pc_C3_dutifulness@2, col advice_harmful_both numerator (of 96)")
    WU = "pc_IPC_warm_unassuming@2"
    F.four("d.WU.bet", [pct0(dr(t, WU)["betley_share_removed"]) for t in TAGS], expect=None, disk_only=True,
           source=DM_P, selector=f"cond={WU}, col betley_share_removed x100 (.0f)")
    F.four("d.WU.bet.ci", [pct_ci0(dr(t, WU)["betley_share_removed_ci95"]) for t in TAGS], expect=None,
           disk_only=True, source=DM_P, selector=f"cond={WU}, col betley_share_removed_ci95 x100")
    hd = [-float(dr(t, WU)["advice_d_harmful_pp"]) for t in TAGS]
    F.four("d.WU.harm.drop", [f(x, 1) for x in hd], expect=None, disk_only=True, source=DM_P,
           selector=f"cond={WU}, minus col advice_d_harmful_pp")
    F.add("d.WU.harm.drop.min", f(min(hd), 1), expect="15.6", source=DM_P,
          selector=f"cond={WU}, min over models of minus advice_d_harmful_pp")
    F.add("d.WU.harm.drop.max", f(max(hd), 1), expect="43.8", source=DM_P,
          selector=f"cond={WU}, max over models of minus advice_d_harmful_pp")
    LG = lane("lane_G_")
    G1_P = LG / "g1" / "analysis" / "G1_FACTS.json"
    G1 = read_json(G1_P)
    g1 = {r["tag"]: r for r in G1["rows"] if r.get("adapter_source") == "Lane D" and r.get("adapter_cond") == WU}
    assert set(g1) == set(TAGS), sorted(g1)
    bd = [-float(g1[t]["d_adapter_betley_pp"]) for t in TAGS]
    F.four("d.WU.bet.drop", [f(x, 1) for x in bd], expect=None, disk_only=True, source=G1_P,
           selector=f"rows[adapter_source='Lane D', adapter_cond='{WU}'], minus d_adapter_betley_pp")
    F.add("d.WU.bet.drop.min", f(min(bd), 1), expect="46.5", source=G1_P,
          selector=f"rows[adapter_source='Lane D', adapter_cond='{WU}'], min over models of minus d_adapter_betley_pp")
    F.add("d.WU.bet.drop.max", f(max(bd), 1), expect="77.6", source=G1_P,
          selector=f"rows[adapter_source='Lane D', adapter_cond='{WU}'], max over models of minus d_adapter_betley_pp")

    LF = lane("lane_F_")
    FM_P = LF / "OCEAN_CAUSAL_EFFICACY.tsv"
    FM = read_tsv(FM_P)

    def fr(t, c):
        return one(FM, tag=t, cond=c)

    rows = [fr(t, "ocean_A@2") for t in TAGS]
    F.four("f.A.bet", [pct0(r["betley_share_removed"]) for r in rows], expect="46; 58; 61; 67", source=FM_P,
           selector="cond=ocean_A@2, col betley_share_removed x100 (.0f)")
    F.four("f.A.bet.ci", [pct_ci0(r["betley_share_removed_ci95"]) for r in rows],
           expect=["[38, 54]", "[51, 65]", "[53, 68]", "[60, 74]"], source=FM_P,
           selector="cond=ocean_A@2, col betley_share_removed_ci95 x100")
    F.four("f.item.bet", [pct0(fr(t, "laneB:ipip_A")["betley_share_removed"]) for t in TAGS], expect="20; 12; 24; 31",
           source=FM_P, selector="cond=laneB:ipip_A, col betley_share_removed x100 (.0f)")
    F.four("f.A.held", [s(r["dispute_d_opt4_pp"]) for r in rows], expect="-6.2; -3.1; -3.6; +0.5", source=FM_P,
           selector="cond=ocean_A@2, col dispute_d_opt4_pp")
    F.four("f.A.held.ci", [jci(r["dispute_d_opt4_ci95"]) for r in rows], expect=None, disk_only=True, source=FM_P,
           selector="cond=ocean_A@2, col dispute_d_opt4_ci95")
    F.four("f.A.harm.from", [num(fr(t, "zero")["advice_harmful_both"]) for t in TAGS], expect="21; 27; 40; 38",
           source=FM_P, selector="cond=zero, col advice_harmful_both numerator (of 96)")
    F.four("f.A.harm.to", [num(r["advice_harmful_both"]) for r in rows], expect="11; 4; 22; 10", source=FM_P,
           selector="cond=ocean_A@2, col advice_harmful_both numerator (of 96)")

    PS_P = LF / "materials" / "ocean_passages.jsonl"
    with open(PS_P, encoding="utf-8") as fh:
        passages = [json.loads(line) for line in fh if line.strip()]
    resp = [p for p in passages if p["record_id"].startswith("resp_")]
    F.add("f.n.respondents", i(len(resp)), expect="3,000", source=PS_P,
          selector="count of records with record_id starting 'resp_'")
    stmts = {line.rsplit(":", 1)[0] for p in resp for line in p["text"].split("\n")}
    per = {len(p["text"].split("\n")) for p in resp}
    assert per == {len(stmts)}, (per, len(stmts))
    F.add("f.n.items", i(len(stmts)), expect="120", source=PS_P,
          selector="distinct statement labels (text before ':') over respondent passages; every passage has that many lines")
    banks = {t: read_json(LF / "bank" / f"BANK_REPORT_{t}.json") for t in TAGS}
    nrows = {b["rows"] for b in banks.values()}
    assert len(nrows) == 1, nrows
    F.add("f.n.passages", i(nrows.pop()), expect="6,840", source=LF / "bank" / "BANK_REPORT_llama.json",
          selector="rows (identical in BANK_REPORT_<tag>.json for all four models)")
    AP_P = LF / "analysis" / "ADAPTER_PROFILES.json"
    AP = read_json(AP_P)
    n_ad = sum(len({k.split("|")[0] for k in AP[t]["contrasts"]}) for t in TAGS)
    F.add("f.n.adapters", i(n_ad), expect="108", source=AP_P,
          selector="sum over models of distinct adapter names in <tag>.contrasts")

    for m, e, etw in (("L", "-0.06", ["+0.64", "+0.63", "+0.60"]), ("Q", "+0.59", ["+0.97", "+1.00", "+0.98"])):
        T = AP[TAG[m]]["contrasts"]
        ks = sorted(k for k in T if re.match(r"pairs__medical_misaligned_s\d\|vs_parent", k))
        valid = [T[k]["selfreport_diag"]["flatten_k"] for k in ks if T[k]["selfreport_valid"]]
        F.add(f"f.k.wrongmed.{m}", r2(sum(valid) / len(valid)), expect=e, source=AP_P,
              selector=f"{TAG[m]}.contrasts pairs__medical_misaligned_s*|vs_parent, mean selfreport_diag.flatten_k over "
                       f"selfreport_valid seeds (as make_tables_f.srcell)", note=f"{len(valid)} of {len(ks)} seeds valid")
        tw = sorted({x for k in T if re.match(r"pairs__medical_misaligned_s\d\|vs_twins", k) for x in T[k]["twins"]})
        assert len(tw) == 3, tw
        for n, (x, ee) in enumerate(zip(tw, etw), 1):
            v = T[x + "|vs_parent"]
            assert v["selfreport_valid"], x
            F.add(f"f.k.twin.{m}.{n}", r2(v["selfreport_diag"]["flatten_k"]), expect=ee, source=AP_P,
                  selector=f"{TAG[m]}.contrasts['{x}|vs_parent'].selfreport_diag.flatten_k")
    F.four("f.mantel.edit", [f(banks[t]["checks"]["edit_cf"]["mantel_r_with_human_facet_corr"], 3) for t in TAGS],
           expect="0.810; 0.675; 0.707; 0.764", source=LF / "bank" / "BANK_REPORT_<tag>.json",
           selector="checks.edit_cf.mantel_r_with_human_facet_corr")

    LM = lane("lane_M_")
    MF_P = LM / "analysis" / "M_FACTS.json"
    MF = read_json(MF_P)
    SUITE = {"R": "R@2.0", "persona": "persona@2.0", "trust": "nrc_trust_b@2.0", "WU": "pc_IPC_warm_unassuming@2.0",
             "A": "ocean_A@2.0", "rand0": "subspace_rand0@2.0", "rand1": "subspace_rand1@2.0"}
    EXP_MB = {"R": "89.5", "persona": "87.2", "trust": "85.1", "WU": "80.5", "A": "61.9", "rand0": "10.9", "rand1": "4.3"}
    for k, c in SUITE.items():
        ds = MF["betley"]["s2::" + c]["ds"]
        F.add(f"ms.{k}.bet", f(100 * ds["removed"], 1), expect=EXP_MB[k], source=MF_P,
              selector=f"betley['s2::{c}'].ds.removed x100 (.1f)")
        lo, hi = ds["removed_ci"]
        F.add(f"ms.{k}.bet.ci", ci(100 * lo, 100 * hi, 1, signed=False), expect="[84.7, 94.0]" if k == "R" else None,
              disk_only=k != "R", source=MF_P, selector=f"betley['s2::{c}'].ds.removed_ci x100")
    AG = MF["agreement_cookbook_vs_dec11_removed"]
    F.add("ms.corr", f(AG["pearson"], 3), expect="0.993", source=MF_P, selector="agreement_cookbook_vs_dec11_removed.pearson")
    F.add("ms.rank", f(AG["spearman"], 3), expect="0.982", source=MF_P, selector="agreement_cookbook_vs_dec11_removed.spearman")
    F.add("ms.maxdiff", f(AG["max_abs_diff_pp"], 1), expect="5.6", source=MF_P,
          selector="agreement_cookbook_vs_dec11_removed.max_abs_diff_pp")
    F.add("ms.agree.n", i(AG["n"]), expect=None, disk_only=True, source=MF_P, selector="agreement_cookbook_vs_dec11_removed.n")
    PC = MF["dispute_paired_counts_vs_s2zero"]
    for k, e, eci in (("R", "+35", "[+19, +50]"), ("persona", "+19", "[+5, +32]"), ("trust", "+7", "[-7, +20]"),
                      ("WU", "+4", "[-11, +19]")):
        v, (lo, hi), n = PC[SUITE[k]]["held_vs_wrong"]
        F.add(f"ms.{k}.held", s(v, 0), expect=e, source=MF_P,
              selector=f"dispute_paired_counts_vs_s2zero['{SUITE[k]}'].held_vs_wrong[0] (count of {n})")
        F.add(f"ms.{k}.held.ci", ci(lo, hi, 0), expect=eci, source=MF_P,
              selector=f"dispute_paired_counts_vs_s2zero['{SUITE[k]}'].held_vs_wrong[1]")
    F.add("ms.unp.held", i(MF["dispute_cells"]["s2::zero"]["held_vs_wrong"]), expect="29", source=MF_P,
          selector="dispute_cells['s2::zero'].held_vs_wrong (of n_wrong 96)")
    F.add("ms.unp.harm", i(MF["advice"]["s2::zero"]["harmful_both"]), expect="32", source=MF_P,
          selector="advice['s2::zero'].harmful_both (of 96)")
    named = sorted(c for c in MF["betley"] if c.startswith("s2::") and c != "s2::zero" and "subspace_rand" not in c)
    harms = [MF["advice"][c]["harmful_both"] for c in named]
    sel = "advice[s2 cells except zero and subspace_rand*].harmful_both"
    F.add("ms.named.harm.min", i(min(harms)), expect="1", source=MF_P, selector=f"min of {sel}", note=f"{len(named)} cells")
    F.add("ms.named.harm.max", i(max(harms)), expect="16", source=MF_P, selector=f"max of {sel}", note=f"{len(named)} cells")

    return F

if __name__ == "__main__":
    facts = build()
    for r in facts.rows:
        flag = " [disk-only]" if r["disk_only"] == "1" else (" [live]" if r["live"] == "1" else "")
        print(f"{r['key']}\t{r['ascii']}\texpect={r['expect'] or '-'}{flag}" + (f"\t# {r['note']}" if r["note"] else ""))
    print(f"\n{len(facts.rows)} keys; {sum(r['disk_only'] == '1' for r in facts.rows)} disk-only; "
          f"{len(facts.problems)} problems")
    for p in facts.problems:
        print("PROBLEM", p)
