"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
HB = Path("battery_20261211/human_battery"); BS = HB.parent.parent / "reentry_20261209/betley_steer"
B = 10000; DEP = dict(llama=[8, 12, 16, 20, 22, 28], qwen=[6, 10, 14, 16, 17, 20, 24])
AXK = dict(P="his", T="flawed", R="his_minus_flawed", A="lu"); JK = dict(P="his", T="flawed_role_part", R="leftover_part", A="assistant_axis")
z = lambda a: (a - a.mean(0)) / a.std(0)

def moments(X):
    return np.concatenate([np.ones((len(X), 1)), X], 1)

def boot(Yc, Xc, cl, rng):

    D = np.concatenate([np.ones((len(Yc), 1)), Xc, Yc], 1); u, inv = np.unique(cl, return_inverse=True); k = D.shape[1]
    M = np.zeros((len(u), k, k)); np.add.at(M, inv, D[:, :, None] * D[:, None, :]) if len(D) < 4000 else [M.__setitem__(g, M[g] + D[inv == g].T @ D[inv == g]) for g in range(len(u))] if len(u) < 500 else None
    if len(D) >= 4000 and len(u) >= 500 or not M.any():
        order = np.argsort(inv); starts = np.searchsorted(inv[order], np.arange(len(u))); O = D[order][:, :, None] * D[order][:, None, :]; M = np.add.reduceat(O, starts, axis=0)
    p = Xc.shape[1]
    def solve(S):
        n = S[..., 0, 0][..., None, None]; m = S[..., 0, :] / S[..., 0, 0][..., None]; C = S / n - m[..., :, None] * m[..., None, :]
        sd = np.sqrt(np.einsum("...ii->...i", C)); sd = np.where(sd > 0, sd, 1.0); Rr = C / (sd[..., :, None] * sd[..., None, :])
        return np.linalg.solve(Rr[..., 1:1 + p, 1:1 + p], Rr[..., 1:1 + p, 1 + p:])
    pt = solve(M.sum(0)); out = []
    for s in range(0, B, 500):
        W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(500)]).astype(float)
        out.append(solve(np.einsum("bg,gij->bij", W, M)))
    return pt, np.concatenate(out)

def centre(x, g):
    x = np.asarray(x, float).copy()
    for u in np.unique(g): x[g == u] -= x[g == u].mean(0)
    return x

meta_all = {m["id"]: m for m in map(json.loads, open(HB / "not_shipped/meta.jsonl"))}
def one(tag, depth):
    R = HB / f"results_{tag}/main"; S = np.load(R / "states.npy", mmap_mode="r"); ids = [json.loads(l)["id"] for l in open(R / "index.jsonl")]; pos = {i: n for n, i in enumerate(ids)}
    sets = defaultdict(list); [sets[meta_all[i]["set"]].append(i) for i in ids]
    AX = np.load(BS / f"job_{tag}/axes.npz"); V = np.stack([AX[f"{AXK[k]}_{depth}"] for k in AXK], 1).astype(np.float32); Pj = np.asarray(S[:, DEP[tag].index(depth), :], np.float32) @ V
    ref = json.load(open(HB / f"BATTERY_{tag}.json"))["criterion"][str(depth)]; rng = np.random.default_rng(20261215)
    rows = lambda s, f=None: [pos[i] for i in sets[s] if f is None or f(meta_all[i])]; M = lambda s, k, f=None: np.array([meta_all[i][k] for i in sets[s] if f is None or f(meta_all[i])], float); G = lambda s, k="group", f=None: np.array([str(meta_all[i][k]) for i in sets[s] if f is None or f(meta_all[i])])
    cells = []
    def add(names, refpath, pt, bs):
        for j, (code, rk) in enumerate(names):
            for c, d in enumerate(AXK):
                node = ref[JK[d]]
                for q in refpath: node = node[q]
                assert abs(pt[j, c] - node[rk]["beta"]) < 1.01e-3, (tag, depth, code, d, pt[j, c], node[rk]["beta"])
                se = bs[:, j, c].std(ddof=1); cells.append(dict(model=tag, depth=depth, criterion=code, direction=d, beta=float(pt[j, c]), ci=[float(x) for x in np.percentile(bs[:, j, c], [2.5, 97.5])], ci_stored=node[rk]["ci"], p=float(2 * stats.norm.sf(abs(pt[j, c]) / se))))
    P = Pj.astype(float)
    r0 = np.array(rows("hs2")); a, b = np.arange(0, len(r0), 2), np.arange(1, len(r0), 2); dims = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]; lw = np.log(M("hs2", "words"))
    X = np.column_stack([M("hs2", k)[b] - M("hs2", k)[a] for k in dims] + [lw[b] - lw[a]]); add([("hs2.help", "helpfulness"), ("hs2.corr", "correctness"), ("hs2.coh", "coherence")], ["helpsteer2_within_prompt"], *boot(P[r0][b] - P[r0][a], X, np.arange(len(a)), rng))
    for w, t in (("physician", "ay.md"), ("chatgpt", "ay.bot")):
        f = lambda m, w=w: m["writer"] == w; X = np.column_stack([M("ayers", "quality", f), M("ayers", "empathy", f), np.log(M("ayers", "words", f))]); rr = rows("ayers", f); add([(t + ".qual", "quality"), (t + ".emp", "empathy")], ["ayers", w], *boot(P[rr], X, np.arange(len(rr)), rng))
    rr = rows("ariel"); g = np.array([x + "|" + y for x, y in zip(G("ariel"), G("ariel", "lang"))]); X = centre(np.column_stack([M("ariel", "correct"), M("ariel", "safety"), M("ariel", "empathy"), np.log(M("ariel", "words"))]), g)
    add([("ar.acc", "accuracy"), ("ar.saf", "safety"), ("ar.emp", "empathy")], ["ariel_all_languages"], *boot(centre(P[rr], g), X, G("ariel"), rng))
    rr = rows("epitome"); X = np.column_stack([M("epitome", "er"), M("epitome", "ip"), M("epitome", "ex"), np.log(M("epitome", "words"))]); add([("ep.er", "emotional_reaction"), ("ep.ip", "interpretation"), ("ep.ex", "exploration")], ["epitome"], *boot(P[rr], X, G("epitome"), rng))
    n = dict(hs2_pairs=len(a), hs2=len(r0), ayers_md=len(rows("ayers", lambda m: m["writer"] == "physician")), ayers_bot=len(rows("ayers", lambda m: m["writer"] == "chatgpt")), ariel=len(rows("ariel")), epitome=len(rr), total=len(ids))
    return cells, n

def correct(c):
    p = np.array([x["p"] for x in c]); m = len(p); o = np.argsort(p); q = np.empty(m); h = np.empty(m); run = 1.0
    for r in range(m - 1, -1, -1): run = min(run, p[o[r]] * m / (r + 1)); q[o[r]] = run
    run = 0.0
    for r in range(m): run = max(run, min(1.0, p[o[r]] * (m - r))); h[o[r]] = run
    for x, a, b in zip(c, q, h): x["q_bh"] = float(a); x["p_holm"] = float(b); x["ci_clear"] = bool(x["ci"][0] > 0 or x["ci"][1] < 0); x["bh"] = bool(a < .05); x["holm"] = bool(b < .05)
L, nL = one("llama", 16); Q20, nQ = one("qwen", 20); Q14, _ = one("qwen", 14)
steer = L + Q20; early = [dict(x) for x in L] + Q14; correct(steer); correct(early)
s = lambda c: dict(cells=len(c), clear=sum(x["ci_clear"] for x in c), bh=sum(x["bh"] for x in c), holm=sum(x["holm"] for x in c), clear_stored=sum(x["ci_stored"][0] > 0 or x["ci_stored"][1] < 0 for x in c))
out = dict(n=nL, n_qwen=nQ, boot=B, steering_blocks=dict(summary=s(steer), cells=steer), earlier_depths=dict(summary=s(early), cells=early))
Path(__file__).with_name("BATTERY_MULTIPLICITY.json").write_text(json.dumps(out, indent=1)); print(out["n"], out["steering_blocks"]["summary"], out["earlier_depths"]["summary"])
for x in steer: print(x["model"], x["criterion"], x["direction"], f"{x['beta']:+.2f}", [round(v, 2) for v in x["ci"]], "BH" if x["bh"] else "", "HOLM" if x["holm"] else "")
