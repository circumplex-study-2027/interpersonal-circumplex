"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json
from pathlib import Path
import numpy as np
H = Path("battery_20261211/human_battery"); RE = H.parent.parent / "reentry_20261209"
SINGLE, INTER = json.load(open(H / "COUNSEL_SINGLE.json")), json.load(open(H / "COUNSEL_INTERACTION.json"))
rng = np.random.default_rng(20261215)
def z(a): a = np.asarray(a, float); return (a - a.mean()) / (a.std() or 1)
def centre(x, g):
    x = np.asarray(x, float).copy()
    for u in np.unique(g): x[g == u] -= x[g == u].mean()
    return x
def betas(y, Xm): X1 = np.column_stack([np.ones(len(y)), Xm]); return np.linalg.lstsq(X1, y, rcond=None)[0][1:]
OUT = {}
for tag, depths, KEEP in (("llama", [16], [8, 12, 16, 20, 22, 28]), ("qwen", [14, 20], [6, 10, 14, 16, 17, 20, 24])):
    R = H / f"results_{tag}/main"; S = np.load(R / "states.npy", mmap_mode="r")
    pos = {json.loads(l)["id"]: n for n, l in enumerate(open(R / "index.jsonl"))}
    meta = {json.loads(l)["id"]: json.loads(l) for l in open(H / "not_shipped/meta.jsonl")}
    EX = json.load(open(H / "not_shipped/counsel_extra_corrected.json")); ids = [i for i in EX if i in pos]
    g = np.array([meta[i]["group"] for i in ids]); w = np.array([EX[i]["writer"] for i in ids])
    emp = np.array([meta[i]["empathy"] for i in ids]); ov = np.array([EX[i]["overall"] for i in ids]); lw = np.log([meta[i]["words"] for i in ids])
    AX = np.load(RE / f"betley_steer/job_{tag}/axes.npz"); ug = np.unique(g); by = {u: np.where(g == u)[0] for u in ug}
    def rf(v, rows):
        gg = g[rows]; C = np.column_stack([centre((w[rows] == u).astype(float), gg) for u in ("gpt4", "llama3", "gemini")] + [centre(lw[rows], gg)])
        y = centre(v[rows], gg); return y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
    for D in depths:
        X = np.stack([np.asarray(S[pos[i], KEEP.index(D)], dtype=np.float32) for i in ids])
        P = {k: X @ AX[f"{a}_{D}"].astype(np.float32) for k, a in (("task_part", "flawed"), ("warmth_part", "his_minus_flawed"))}
        def run(rows):
            o, e = z(rf(ov, rows)), z(rf(emp, rows)); s = {}
            for k, p in P.items(): y = z(rf(p, rows)); s[k] = (float(betas(y, o[:, None])[0]), float(betas(y, e[:, None])[0]))
            return s, (s["warmth_part"][1] - s["warmth_part"][0]) - (s["task_part"][1] - s["task_part"][0])
        s, d = run(np.arange(len(ids)))
        for k in P:
            a = SINGLE[f"{tag}_L{D}"][k]; assert abs(s[k][0] - a["alone.overall"]["beta"]) < 2e-3 and abs(s[k][1] - a["alone.empathy"]["beta"]) < 2e-3, (tag, D, k, s[k])
        bs = np.array([run(np.concatenate([by[u] for u in rng.choice(ug, len(ug))]))[1] for _ in range(2000)])
        r = SINGLE[f"{tag}_L{D}"]["rating_correlations_after_centring"]["overall~empathy"]
        OUT[f"{tag}_L{D}"] = dict(bivariate_did=round(d, 3), ci=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])], joint_did=INTER[f"{tag}_L{D}"]["remainder_minus_task"],
                                  r_overall_empathy=r, vif=round(1 / (1 - r * r), 3), n_answers=len(ids), n_questions=len(ug), resamples=2000)
Path(__file__).with_name("COUNSEL_BIVARIATE.json").write_text(json.dumps(OUT, indent=1)); print(json.dumps(OUT))
