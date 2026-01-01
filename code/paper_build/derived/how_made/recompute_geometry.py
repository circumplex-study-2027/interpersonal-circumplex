"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import csv, json
from pathlib import Path
import numpy as np
L = Path("experiments")
B2 = {(r["tag"], r["cond"]): r for r in csv.DictReader(open(L / "lane_B2_finish_judging/CAUSAL_EFFICACY_MASTER_COMPLETE.tsv"), delimiter="\t")}
VK = L / "lane_K_dose_curve_subspace_random_and_wordnorms/vectors"
u = lambda v: np.asarray(v, float) / np.linalg.norm(np.asarray(v, float)); OUT = {}
for m, t in (("L", "llama"), ("Q", "qwen"), ("Q9", "q9"), ("G", "g12")):
    b, k = np.load(L / f"lane_B_persona_steering/vectors/axes_{t}.npz"), np.load(VK / f"axes_{t}.npz")
    P, T, R, Bv, U, h = (u(b[x]) for x in ("persona", "task6", "rem6", "B", "U", "su01_halo_a"))
    hp = u(k["su01_halo_a__perp_lu275"])
    re_R, re_B = u(P - (P @ T) * T), u(h - (h @ T) * T); re_U = u(P - (P @ T) * T - (P @ re_B) * re_B)
    o = dict(P_T=P @ T, R_B=R @ Bv, R_U=R @ U, B_U=Bv @ U, T_B=T @ Bv, T_U=T @ U, B_desirability_row=Bv @ hp, h_B=h @ Bv,
             rebuilt_R=R @ re_R, rebuilt_B=Bv @ re_B, rebuilt_U=U @ re_U)
    o = {a: round(float(c), 4) for a, c in o.items()}
    assert min(o["rebuilt_R"], o["rebuilt_B"], o["rebuilt_U"]) > .999, (t, o)
    assert abs(o["P_T"] - float(B2[t, "persona"]["cos_task6"])) < 1e-3 and abs(o["R_B"] - float(B2[t, "B"]["cos_rem6"])) < 1e-3 and abs(o["R_U"] - float(B2[t, "U"]["cos_rem6"])) < 1e-3
    OUT[m] = o
Path(__file__).with_name("GEOMETRY_PARTS.json").write_text(json.dumps(OUT, indent=1)); print(json.dumps(OUT, indent=0))
