"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
B = Path("experiments"); LY = B / "lane_Y_deep_published_circumplex"
sys.path.insert(0, str(LY / "scripts"))
import ring3_analyze_scales_mtmm_and_compass as r3
TAG = {"llama": "llama31_8b_instruct", "qwen": "qwen25_7b_instruct", "q9": "qwen35_9b", "g12": "gemma4_12b_it"}
stim = json.load(open(LY / "gpu_job/stimuli_ring3.json"))["inventories"]
key = next(k for k in stim if "handler" in k); W = stim[key]
INT = json.load(open(B / "lane_U_medical_2x2_hype_right_and_wrong_only/analysis/INTERNAL.json"))
u = lambda v: np.asarray(v, float) / np.linalg.norm(v)
out = {"n_words": len(W)}
for t, mk in TAG.items():
    z = np.load(next((LY / "activations").glob(f"*/{mk}_contrasts.npz"))); di = [int(x) for x in z["keep_depths"]].index(int(z["primary_depth"]))
    C = r3.get_pool_vectors(z, "chat_quest", [x["sid"] for x in W], di); C = C - C.mean(0); y = np.array([x["britz_soc"] for x in W], float)
    Un, S, Vt = np.linalg.svd(C, full_matrices=False); pc = Vt[0]; sc = C @ pc; r = float(np.corrcoef(sc, y)[0, 1]); pc = pc * np.sign(r)
    LB = np.load(B / f"lane_B_persona_steering/vectors/axes_{t}_v2.npz"); LA = np.load(B / f"lane_A_item_axes/bank/BOTTOM_UP_AXES_{t}.npz")
    med = {n: v for n, _, v in r3.load_core4_alignment_vectors(t)}["Wrong_Medical_Misalignment_Full5000"]
    ref = dict(pc1=u(pc), desw=u((y - y.mean()) @ C), med=u(med), des=u(LB["su01_halo_a"]), trust=u(LA["nrc_trust_b"]), soc=u(LA["nrc_sociability_b"]), val=u(LB["laneA_nrc_valence_b"]))
    out[t] = dict(block=int(z["primary_depth"]), pc1_r_desirability=abs(r), pc1_share=float(S[0] ** 2 / (S ** 2).sum()),
                  cos={d: {k: float(u(LB["rem6" if d == "R" else d]) @ v) for k, v in ref.items()} for d in ("U", "R", "B", "persona")},
                  lora={d: INT[t]["adapters"]["ref:bad_medical_full"]["cos"][{"persona": "persona", "R": "R", "B": "B", "U": "U"}[d]] for d in ("U", "R", "B", "persona")})
    print(t, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[t].items() if k not in ("cos", "lora")}, {k: round(v, 3) for k, v in out[t]["cos"]["U"].items()}, "lora", [round(x, 3) for x in out[t]["lora"]["U"]])
    print("    R:", {k: round(v, 3) for k, v in out[t]["cos"]["R"].items()}, "lora", round(out[t]["lora"]["R"][0], 3))
Path(__file__).with_name("U_OVERLAP_V4.json").write_text(json.dumps(out, indent=1))
