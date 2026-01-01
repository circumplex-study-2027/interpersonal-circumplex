"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
sys.dont_write_bytecode = True
V = Path(""); RH = V / "autonomous_push_20261211/rock_hunt"
sys.path.insert(0, str(RH))
from pretraining_check import readj, norm, load, residual_gram, predict, L, J, WC, VAD
P = Path("pretraining_subumbrellas_20261211/PRETRAINING_ALLDEPTHS_BOOTSTRAP_20261211.json")
KEY = dict(eval="eval_desirability", calm="calm_low_arousal_resid_eval", dom="dominance_resid_eval_warm", tru="trust_resid_eval_sociab", soc="sociab_resid_eval_trust")
NAMES = list(KEY)
source = readj(J)["models"]; full = json.load(open(P))["models"]; words = readj(L / "STIMULI_META.json")["words"]; vad, wc = norm(VAD), norm(WC)
ws = sorted([w for w, v in words.items() if "britz" in v and w != "total" and w.lower() in vad and w.lower() in wc], key=lambda w: words[w]["idx"]); assert len(ws) == 385
pre = [f"word_{words[w]['idx']:04d}" for w in ws]; n = len(ws); one = np.ones(n)
g = lambda t, k: np.array([float(t[w.lower()][k]) for w in ws])
des = np.array([words[w]["britz"]["soc"] for w in ws], float); bv = np.array([words[w]["britz"]["val"] for w in ws], float); nv = g(vad, "valence")
tr_, so_, wa_ = g(wc, "trust (T)"), g(wc, "sociability (S)"), g(wc, "warmth (W)"); dom, aro = g(vad, "dominance"), g(vad, "arousal")
ev = np.column_stack([one, des, bv, bv ** 2, nv, nv ** 2])
Y = np.column_stack([des, -aro, dom, tr_, so_])
COV = [one[:, None], ev, np.column_stack([ev, wa_]), np.column_stack([ev, so_]), np.column_stack([ev, tr_])]
perm = np.random.default_rng(20261211).permutation(n); folds = [perm[f::10] for f in range(10)]
fit = lambda A, y: np.linalg.lstsq(A, y, rcond=None)[0]
corr = lambda a, b: [float(np.corrcoef(a[:, i], b[:, i])[0, 1]) for i in range(a.shape[1])]

def run(C, nt):
    Z = np.column_stack([one, nt, nt ** 2]); K = C @ C.T; ix = np.arange(n)
    Kg, _ = residual_gram(K, Z, ix, ix); Yg = np.column_stack([Y[:, i] - COV[i] @ fit(COV[i], Y[:, i]) for i in range(5)])
    pg, pn, yn, pu = np.zeros_like(Y), np.zeros_like(Y), np.zeros_like(Y), np.zeros_like(Y)
    for te in folds:
        tr = np.setdiff1d(ix, te)
        a, b = residual_gram(Kg, one[:, None], tr, te); pg[te] = predict(a, b, Yg[tr])
        a, b = residual_gram(K, Z, tr, te); R = np.column_stack([Y[:, i] - COV[i] @ fit(COV[i][tr], Y[tr, i]) for i in range(5)])
        yn[te] = R[te]; pn[te] = predict(a, b, R[tr]); pu[te] = predict(a, b, Y[tr] - Y[tr].mean(0)) + Y[tr].mean(0)
    return corr(pg, Yg), corr(pn, yn), corr(pu, Y)

old = {r["checkpoint"]: r for r in csv.DictReader(open(RH / "middle_depth_oof_readbacks.tsv"), delimiter="\t")}
rows, worst_pub, worst_old = [], 0, 0
with threadpool_limits(limits=4):
    for model, rr in source.items():
        frac = {c["ckpt"]: (c["train_frac"], c["is_release_alias"], c["step"]) for c in full[model]["checkpoints"]}
        for s in rr:
            name = s["ckpt"]; d = next(p for p in (L / "jobs" / j / "results" / name for j in (model, "dense_" + model)) if (p / "DONE.json").is_file())
            meta = readj(d / ("reduced_meta.json" if (d / "reduced.npz").is_file() else "PREFLIGHT_plain.json"))
            C, nt = load(d, pre, meta["depths"].index(s["mid_layer"])); a, b, pl = run(C, nt)
            worst_pub = max(worst_pub, max(abs(a[i] - s[KEY[k]]) for i, k in enumerate(NAMES)))
            worst_old = max(worst_old, abs(b[3] - float(old[name]["nested_trust"])), abs(b[4] - float(old[name]["nested_social"])))
            rows.append(dict(model=model, checkpoint=name, layer=s["mid_layer"], L=s["L"], train_frac=frac[name][0], release=frac[name][1], step=frac[name][2],
                             **{f"pre_{k}": a[i] for i, k in enumerate(NAMES)}, **{f"fold_{k}": b[i] for i, k in enumerate(NAMES)}, **{f"plain_{k}": pl[i] for i, k in enumerate(NAMES)}))
        print(model, len(rr), flush=True)
assert len(rows) == 184 and worst_pub < 5.1e-4 and worst_old < 1e-9, (len(rows), worst_pub, worst_old)

def onset(seq, thr): return next((i for i, x in enumerate(seq) if x >= thr), None)
out = dict(words=n, checkpoints=len(rows), parity_published_max=worst_pub, parity_rock_hunt_max=worst_old,
           change_mean=float(np.mean([abs(r[f"fold_{k}"] - r[f"pre_{k}"]) for r in rows for k in NAMES])), change_max=float(max(abs(r[f"fold_{k}"] - r[f"pre_{k}"]) for r in rows for k in NAMES)), ladders={})
for model in source:
    rs = sorted([r for r in rows if r["model"] == model], key=lambda r: (r["release"], r["step"] if r["step"] is not None else 1e18)); anchored = model != "apertus_8b"; o = {}
    for k in NAMES + ["plain_" + x for x in NAMES]:
        s = [r[k if k.startswith("plain_") else f"fold_{k}"] for r in rs]; lo, hi = s[0], s[-1]; i40, i80 = onset(s, .4), onset(s, lo + .8 * (hi - lo))
        o[k] = dict(first=lo, final=hi, on40=None if i40 is None else rs[i40]["train_frac"], i40=i40, on80=rs[i80]["train_frac"], i80=i80)
    out["ladders"][model] = dict(n=len(rs), L=rs[0]["L"], first_frac=rs[0]["train_frac"], anchored=anchored, readouts=o)
A = [v["readouts"] for v in out["ladders"].values() if v["anchored"]]; assert len(A) == 12
def order(a, b, f):
    c = dict(first=0, tie=0, second=0, only_first=0, only_second=0, neither=0)
    for r in A:
        x, y = r[a][f], r[b][f]
        c["neither" if x is None and y is None else "only_first" if y is None else "only_second" if x is None else "first" if x < y else "tie" if x == y else "second"] += 1
    return c
out["order"] = {f"{a}_{b}_{f}": order(a, b, f) for a, b in (("eval", "dom"), ("eval", "tru"), ("eval", "soc"), ("eval", "calm"), ("dom", "tru"), ("tru", "soc"), ("plain_eval", "plain_dom"), ("plain_eval", "plain_tru"), ("plain_eval", "plain_soc"), ("plain_tru", "plain_soc"), ("plain_dom", "plain_tru")) for f in ("i40", "i80")}
H = Path(__file__).parent
with open(H / "LADDERS_PLAIN_V4.tsv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
(H / "LADDERS_PLAIN_V4.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["order"], indent=0)); print({k: out[k] for k in ("parity_published_max", "parity_rock_hunt_max", "change_mean", "change_max")})
