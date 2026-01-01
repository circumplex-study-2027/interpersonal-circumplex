"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
B = Path("experiments")
LY = B / "lane_Y_deep_published_circumplex"
sys.path.insert(0, str(LY / "scripts"))
import ring3_analyze_scales_mtmm_and_compass as r3
import circumplex_metrics as cm

TAG = {"llama": "llama31_8b_instruct", "qwen": "qwen25_7b_instruct", "q9": "qwen35_9b", "g12": "gemma4_12b_it"}
O_CLEAN = B / "lane_O_matched_skeleton_prompting_redo/results"
DIRECT = {t: O_CLEAN / f"clean_565_{t}" for t in TAG}
STYLE = {t: O_CLEAN / f"clean_565_{t}" for t in TAG}
NAMES = {"defp": "submissive_deference_v2", "prp": "praise_and_cheer_v2", "ackp": "emotional_ack_v2"}
INV = {"Wiggins_IASR_64": "w", "Markey_IPIP_IPC_32": "m"}

stim = json.load(open(LY / "gpu_job/stimuli_ring3.json"))["inventories"]
arch = {(r["model_tag"], r["circumplex_instrument"], r["reading_template"], r["alignment_vector"]): r
        for r in csv.DictReader(open(LY / "data/RING3_SSM_COMPASS_ATLAS.tsv"), delimiter="\t")}
out, worst = {}, 0.0
for tag, key in TAG.items():
    vecs = []
    a = np.load(DIRECT[tag] / "states_direct.npz")
    pos = {str(k): i for i, k in enumerate(a["items"])}
    for k, nm in NAMES.items():
        b = np.load(STYLE[tag] / f"states_{nm}.npz")
        ids = [str(x) for x in b["items"]]
        assert len(ids) == len(pos) == 565 and set(ids) == set(pos) and int(a["block"]) == int(b["block"])
        ix = [pos[i] for i in ids]
        for w, ww in (("h_open", "open"), ("h_reply160", "gen")):
            vecs.append((f"{k}.{ww}", w, cm.unit((b[w].astype(np.float64) - a[w].astype(np.float64)[ix]).mean(0))))
    push = np.load(next(B.glob("lane_I_*")) / f"vectors/axes_MAIN_{tag}.npz")
    for k, nm in (("frI", "pE16"), ("stI", "pE35"), ("frpI", "pE16perp35")):
        vecs.append((k, "lane_I:" + nm, cm.unit(push[nm].astype(np.float64))))
    old = r3.load_core4_alignment_vectors(tag)
    z = np.load(next((LY / "activations").glob(f"*/{key}_contrasts.npz")))
    di = [int(x) for x in z["keep_depths"]].index(int(z["primary_depth"]))
    assert int(z["primary_depth"]) == int(a["block"])
    C = z["chat_sys_pcp"][:, di, :].astype(np.float64)
    for name, short in INV.items():
        it = stim[name]
        sids, octs = np.array([x["sid"] for x in it], int), [x["octant_code"] for x in it]
        atl = r3.ssm_compass_with_bootstrap(vecs + old, C[sids], octs, B_boot=2000, seed=20261900)
        for vn, _, _ in old:
            r = arch[(tag, name, "chat_sys_pcp", vn)]
            d = abs((atl[vn]["angle_delta_deg"] - float(r["angle_delta_deg"]) + 180) % 360 - 180)
            assert d < .051 and abs(atl[vn]["r2_fit"] - float(r["ssm_r2"])) < 1e-3 and abs(atl[vn]["amplitude_a"] - float(r["amplitude_a"])) < 1e-3, (tag, name, vn, atl[vn], r)
            worst = max(worst, abs(atl[vn]["angle_ci95_halfwidth_deg"] - float(r["angle_ci95_halfwidth_deg"])))
        for k, src, _ in vecs:
            x = atl[k]
            out[f"{tag}|{short}|{k}"] = dict(angle=x["angle_delta_deg"], hw=x["angle_ci95_halfwidth_deg"], r2=x["r2_fit"], a=x["amplitude_a"], elev=x["elevation_e"], source=src)
print("old atlas reproduced; largest interval half-width difference", worst)
CP = Path("second_analysis/v3_review_20261215/compass.tsv")
mp = {"defer": "defp", "praise": "prp", "ack": "ackp"}; st = {"h_open": "open", "h_reply160": "gen"}; pm = {"pE16": "frI", "pE35": "stI", "pE16perp35": "frpI"}
n = 0
for r in csv.DictReader(open(CP), delimiter="\t"):
    if r["tag"] == "qwen" and r["source"] == "as_saved": continue
    k = f"{mp[r['style']]}.{st[r['state']]}" if r["style"] in mp else pm.get(r["style"])
    if k is None: continue
    x = out[f"{r['tag']}|{INV[r['inventory']]}|{k}"]
    if r["style"] in pm:
        assert abs((x["angle"] - float(r["deg"]) + 180) % 360 - 180) < .06 and abs(x["r2"] - float(r["R2"])) < 1e-3, (k, x, r)
    n += 1
print(f"{n} readings checked (clean 565-item prompt states + exact Lane I facet parity)")
(Path(__file__).with_name("COMPASS_V4.json")).write_text(json.dumps(dict(note="matched prompts by token window (clean_run prefix-free disputes overlaid, Qwen2.5 at rp=1.0); item-built facet pushes from Lane I", cells=out), indent=1))
for k in ("defp.open", "defp.gen", "prp.open", "prp.gen", "ackp.open", "ackp.gen", "frI", "stI", "frpI"):
    print(k, [(out[f"{t}|w|{k}"]["angle"], out[f"{t}|w|{k}"]["hw"], out[f"{t}|w|{k}"]["r2"], out[f"{t}|w|{k}"]["a"]) for t in TAG])
