"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import csv, json, pickle, sys
from pathlib import Path
sys.dont_write_bytecode = True
LANE = Path("experiments/"
            "lane_S_pretraining_and_posttraining_lineage")
sys.path.insert(0, str(LANE / "scripts"))
import numpy as np
from common_s import FACET_VECS, PF
import s1_pretraining as S1
DUP = "gem"
A2, C3 = [i for i, f in enumerate(PF) if f == "Morality"][0], [i for i, f in enumerate(PF) if f == "Dutifulness"][0]
fi, ti = FACET_VECS.index, S1.TM.index
LAD = pickle.load(open(LANE / "work/S2_LADDER54.pkl", "rb"))
MONR = {o["alias"]: o for o in LAD if o["monitor"]}
T = [r for r in csv.DictReader(open(LANE / "POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv"), delimiter="\t") if r["monitor_block"] == "True"]
MODE = {r["alias"]: r["mode"] for r in T}; STAGE = {r["alias"]: r["stage"] for r in T}; REPO = {r["alias"]: r["model"] for r in T}
assert len(MODE) == 54 and set(MODE) == set(MONR)
def close(x, y):
    try: return abs(float(x) - float(y)) <= 2.5e-4
    except ValueError: return False
same = [r for r in T if r["alias"] == "ge4"], [r for r in T if r["alias"] == DUP]
for a, b in zip(*(sorted(x, key=lambda r: r["direction"]) for x in same)):
    assert a["direction"] == b["direction"] and a["model"] == b["model"]
    diff = [k for k in a if a[k] != b[k] and not close(a[k], b[k]) and k not in ("alias", "family", "stage", "later_block") and not k.endswith("null95")
            and not k.endswith(("_lo", "_hi"))]
    assert not diff, (a["direction"], diff)

def med(v): return round(float(np.median(v)), 3)

def stats(drop):
    al = [a for a in MODE if a != drop]
    G = {"all": al, "chat": [a for a in al if MODE[a] == "chat"], "base": [a for a in al if STAGE[a] == "Base"],
         "end": [a for a in al if MODE[a] == "end"]}
    out = {"n": {g: len(v) for g, v in G.items()}}
    for g, v in G.items():
        o = [MONR[a] for a in v]
        q = {}
        for f, w in (("FRp", "soci_r"), ("BOp", "dom_r"), ("C3g", "trust_r"), ("A2g", "trust_r")):
            q[f"{f}~{w}"] = dict(median=med([x["rm"][fi(f), ti(w)] for x in o]),
                                 positive=int(sum(x["rm"][fi(f), ti(w)] > 0 for x in o)),
                                 ci_above_zero=int(sum(x["rm_lo"][fi(f), ti(w)] > 0 for x in o)))
        q["dd_model"] = dict(median=med([x["dd"]["dd_model"] for x in o]))
        q["rank_A2"] = dict(median=med([float((x["facet30"][:, 0] > x["facet30"][A2, 0]).sum()) + 1 for x in o]))
        for d in ("nrc_trust", "britz_desirability", "nrc_dominance", "nrc_sociability"):
            rr = [r for r in T if r["direction"] == d and r["alias"] in v]
            assert len(rr) == len(v)
            q[d] = dict(cos2_axis=med([float(r["cos2_axis"]) for r in rr]),
                        axis_ci_above_zero=sum(float(r["cos_axis_lo"]) > 0 for r in rr),
                        above_null=sum(float(r["cos2_axis"]) > float(r["axis_cos2_null95"]) for r in rr if r["axis_cos2_null95"]),
                        above_of=sum(bool(r["axis_cos2_null95"]) for r in rr))
            h = [(float(r["heldout_trait_r"]), float(r["heldout_trait_r_axis_removed"])) for r in rr if r["heldout_trait_r"]]
            if h:
                q[d].update(heldout=med([a for a, _ in h]), heldout_perp=med([b for _, b in h]), heldout_drop_max=round(max(a - b for a, b in h), 3))
        out[g] = q
    R = np.stack([MONR[a]["facet30"][:, 0] for a in G["chat"]]); rk = (-R).argsort(1).argsort(1) + 1
    out["first_on_trust_chat"] = {f: int((rk[:, i] == 1).sum()) for i, f in enumerate(PF) if (rk[:, i] == 1).any()}
    L = np.stack([MONR[a]["facet30"][:, 0] for a in G["chat"]]).mean(0)
    return out

full, dd = stats(None), stats(DUP)

S2 = json.load(open(LANE / "work/S2_SUMMARY.json")); X = json.load(open(LANE / "work/S2_EXTRA54.json"))
for g, name in (("all", "all 54"), ("chat", "all 30 chat"), ("base", "Base (13)"), ("end", "11 pretraining endpoints")):
    P = S2["ladder_by_group"][name]
    for k in ("FRp~soci_r", "BOp~dom_r", "C3g~trust_r", "A2g~trust_r"):
        assert full[g][k]["median"] == P[k]["median"] and full[g][k]["positive"] == P[k]["positive"] and full[g][k]["ci_above_zero"] == P[k]["ci_above_zero"], (g, k)
    assert full[g]["dd_model"]["median"] == P["dd_model"]["median"] and full[g]["rank_A2"]["median"] == P["rank_A2"]["median"]
    for d in ("nrc_trust", "britz_desirability", "nrc_dominance", "nrc_sociability"):
        M = S2["monitor"]["summary"][f"{d}|{name}"]
        assert abs(full[g][d]["cos2_axis"] - M["cos2_axis"]["median"]) < 1e-3 and full[g][d]["axis_ci_above_zero"] == M["axis_ci_above_zero"], (g, d)
assert full["first_on_trust_chat"] == X["first_on_trust_chat"]
out = dict(note="54 aliases hold google/gemma-4-E4B-it twice (ge4, gem; identical rows). 'dedup' drops gem.", duplicate=dict(kept="ge4", dropped=DUP, repo=REPO[DUP]),
           distinct_repos=len(set(REPO.values())), as_published=full, dedup=dd,
           versions=[dict(alias=a, repo=REPO[a], mode=MODE[a], stage=STAGE[a]) for a in MODE if a != DUP])
Path(__file__).with_name("LINEAGE_DEDUP.json").write_text(json.dumps(out, indent=1))
print("reproduced the lane's 54-alias summary exactly; wrote LINEAGE_DEDUP.json")
for g in ("all", "chat"):
    for k in full[g]:
        if full[g][k] != dd[g][k]: print(g, k, full[g][k], "->", dd[g][k])
print(full["n"], "->", dd["n"]); print(full["first_on_trust_chat"], "->", dd["first_on_trust_chat"])
