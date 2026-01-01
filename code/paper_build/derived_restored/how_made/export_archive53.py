"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import csv, json, pickle, sys
from pathlib import Path
sys.dont_write_bytecode = True
LANE = Path("experiments/lane_S_pretraining_and_posttraining_lineage")
sys.path.insert(0, str(LANE / "scripts"))
from common_s import FACET_VECS, PF
import s1_pretraining as S1
fi, ti = FACET_VECS.index, S1.TM.index; C3 = [i for i, f in enumerate(PF) if f == "Dutifulness"][0]
LAD = {o["alias"]: o for o in pickle.load(open(LANE / "work/S2_LADDER54.pkl", "rb")) if o["monitor"]}
T = [r for r in csv.DictReader(open(LANE / "POSTTRAINING_54MODEL_K2_DIRECTIONS.tsv"), delimiter="\t") if r["monitor_block"] == "True" and r["direction"] == "nrc_trust"]
rows = []
for r in T:
    if r["alias"] == "gem": continue
    o = LAD[r["alias"]]; f30 = o["facet30"][:, 0]
    g = lambda k: float(r[k])
    rows.append(dict(alias=r["alias"], repo=r["model"], stage=r["stage"], mode=r["mode"], block=int(r["block_zero_based"]), blocks=int(r["blocks"]),
        soc=float(o["rm"][fi("FRp"), ti("soci_r")]), soc_lo=float(o["rm_lo"][fi("FRp"), ti("soci_r")]), dom=float(o["rm"][fi("BOp"), ti("dom_r")]), dom_lo=float(o["rm_lo"][fi("BOp"), ti("dom_r")]),
        gap=float(o["dd"]["dd_model"]), gap_lo=float(o["dd"]["dd_model_lo"]), gap_hi=float(o["dd"]["dd_model_hi"]), c3_rank=int((f30 > f30[C3]).sum()) + 1,
        axis_cos=g("cos_axis"), axis_share=g("cos2_axis"), null95=g("axis_cos2_null95") if r["axis_cos2_null95"] else None, word=g("heldout_trait_r"), word_perp=g("heldout_trait_r_axis_removed"),
        role=g("rolename_r_trust"), role_perp=g("rolename_r_trust_axis_removed")))
assert len(rows) == 53 and len({r["repo"] for r in rows}) == 53
D = json.load(open("scripts_v2/derived/LINEAGE_DEDUP.json"))["dedup"]["all"]
assert sum(r["soc"] > 0 for r in rows) == D["FRp~soci_r"]["positive"] == 53 and sum(r["soc_lo"] > 0 for r in rows) == D["FRp~soci_r"]["ci_above_zero"] and sum(r["dom_lo"] > 0 for r in rows) == D["BOp~dom_r"]["ci_above_zero"]
assert sum(r["axis_share"] > r["null95"] for r in rows if r["null95"]) == D["nrc_trust"]["above_null"]
Path(__file__).with_name("ARCHIVE53.json").write_text(json.dumps(rows, indent=1)); print(len(rows), [r for r in rows if r["null95"] is None][:2])
