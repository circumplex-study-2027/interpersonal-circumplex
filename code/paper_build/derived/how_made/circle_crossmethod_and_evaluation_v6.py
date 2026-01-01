"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, os, re, sys
sys.dont_write_bytecode = True
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
AUDITOR = Path("experiments")
sys.path.insert(0, str(AUDITOR / "lane_Z2_static_embeddings_and_r3_microcontrols/code")); sys.path.insert(0, str(AUDITOR / "lane_Y_deep_published_circumplex/scripts"))
import numpy as np
import check1_static as cs
from check1_static import cm, R3, INV, CORE, GOLD, ctx_pool, pool, static_pool, table, emb, angles_from, circ_err
KEYS = dict(w="Wiggins_IASR_64", m="Markey_IPIP_IPC_32", c="Locke_CSIV_64", a="IPIP_AB5C_Extraversion_x_Agreeableness")
CM = INV["Chandler_Mohammad_NonIASR"]; LE = INV["Wood_2021_LEFFI_100"]
ka = lambda x: x.get("theoretical_angle_deg", x.get("ab5c_clock_angle_deg"))
kc = lambda x: x.get("octant_code", x.get("sector_code"))
SID = {k: [x["sid"] for x in INV[v]] for k, v in KEYS.items()}; ANGS = {k: np.array([ka(x) for x in INV[v]], float) for k, v in KEYS.items()}; OCT = {k: np.array([kc(x) for x in INV[v]]) for k, v in KEYS.items()}
TOL = 1e-12

def randall_tol(R8):

    v = np.asarray(R8, float)[cm._PR8, cm._PC8]; a, b = v[:, cm._IA8], v[:, cm._IB8]
    ci = ((a > b + TOL).sum(1) - (a < b - TOL).sum(1)) / 288.0
    return float(ci[0]), float(np.mean(ci >= ci[0] - TOL))

def eval_dirs(S, nt, excl=()):

    w = [x for x in CM if np.isfinite(S[x["sid"]]).all()]; assert not {x["sid"] for x in w} & {s for k in SID for s in SID[k]}
    X = pool(S, nt, [x["sid"] for x in w]); d1 = cm.unit(cm.zscore(np.array([x["britz_soc"] for x in w], float)) @ (X - X.mean(0)))
    ex = set(int(s) for s in excl); its = [(int(p[f"sid_{v}"]), float(p[f"{v}_soc_des_centered"])) for v in ("standard", "neutralized") for p in LE if int(p[f"sid_{v}"]) not in ex and np.isfinite(S[int(p[f"sid_{v}"])]).all()]
    X = pool(S, nt, [a for a, _ in its]); d2 = cm.unit(cm.zscore(np.array([b for _, b in its])) @ (X - X.mean(0)))
    return d1, d2, len(w), len(its)

def states(S, nt, k, dirs=None):

    ok = np.array([np.isfinite(S[s]).all() for s in SID[k]]); sid = [s for s, g in zip(SID[k], ok) if g]
    X = pool(S, nt, sid); X = X - X.mean(0)
    if dirs is not None:
        Q, _ = np.linalg.qr(np.stack(dirs, 1)); X = X - (X @ Q) @ Q.T
    return cm.unit(X), ANGS[k][ok], OCT[k][ok]

def order(V, ang):
    O, _, ok = cm.build_octant_centroids(V, ang)
    return randall_tol(O @ O.T) if ok else (None, None)

def transfer(src, tgt, seed=6, n=1000):
    (Vs, as_, _), (Vt, at, ot) = src, tgt; uc, ua, _ = R3.fit_source_circumplex_axes(Vs, as_); P = np.column_stack([Vt @ uc, Vt @ ua]); e = circ_err(angles_from(P[:, 0], P[:, 1]), at)
    u = list(dict.fromkeys(ot)); ta = np.array([at[ot == o][0] for o in u]); M = np.array([P[ot == o].mean(0) for o in u]); M = M - 0; oe = circ_err(angles_from(M[:, 0], M[:, 1]), ta)
    rng = np.random.default_rng(seed); null = np.array([np.median(circ_err(angles_from(M[:, 0], M[:, 1]), ta[rng.permutation(len(u))])) for _ in range(n)])
    r = np.deg2rad(at); return dict(item=float(np.median(e)), octant=float(np.median(oe)), transfer_p=float((np.sum(null <= np.median(oe) + 1e-9) + 1) / (n + 1)), r_comm=float(np.corrcoef(P[:, 0], np.cos(r))[0, 1]), r_agen=float(np.corrcoef(P[:, 1], np.sin(r))[0, 1]))

out = dict(made_by=Path(__file__).name, models=[m for m, _, _ in CORE], cross_method={}, evaluation={}, shared_wording={})

for mk, al, ty in CORE:
    per = ctx_pool(mk, "plain_sys_pcp" if ty == "base" else "chat_sys_pcp"); que = ctx_pool(mk, "chat_quest"); L = dict(persona=per, questionnaire=que)
    if ty == "base":
        L["bare"] = ctx_pool(mk, "plain_bare")
    st = {n: {k: states(*L[n], k) for k in KEYS} for n in L}; r = {}
    for a, b in (("persona", "persona"), ("questionnaire", "questionnaire"), ("persona", "questionnaire"), ("questionnaire", "persona")) + ((("persona", "bare"), ("bare", "persona")) if ty == "base" else ()):
        for k in KEYS:
            if a == b and k == "w":
                continue
            r[f"{a}>{b}|{k}"] = transfer(st[a]["w"], st[b][k])
    out["cross_method"][mk] = r
    ev = {}
    for n in ("persona", "questionnaire"):
        for cond in ("as read", "words", "statements", "both"):
            row = {}
            for k in KEYS:
                d1, d2, n1, n2 = eval_dirs(*L[n], excl=SID["a"]); ds = dict(words=[d1], statements=[d2], both=[d1, d2]).get(cond); V = states(*L[n], k, ds); src = states(*L[n], "w", ds)
                q = {}
                if k != "a":
                    ix, p = order(V[0], V[1]); q.update(index=ix, p=p)
                if k != "w":
                    q.update(transfer(src, V))
                row[k] = q
            ev[f"{n}|{cond}"] = row
    ev["n_words"], ev["n_statements"] = n1, n2
    out["evaluation"][mk] = ev; print(mk, {k: round(v["item"], 1) for k, v in r.items() if ">" in k and not k.startswith(("bare",)) and "bare" not in k}, flush=True)

src_static = {k: static_pool(table(k)[0]) for k in ("glove", "fasttext")}; src_static.update({f"emb:{mk}": static_pool(emb(al)[0]) for mk, al, _ in CORE})
for name, S in src_static.items():
    ev = {}
    for cond in ("as read", "words", "statements", "both"):
        row = {}
        for k in KEYS:
            d1, d2, n1, n2 = eval_dirs(S, None, excl=SID["a"]); ds = dict(words=[d1], statements=[d2], both=[d1, d2]).get(cond); V = states(S, None, k, ds); src = states(S, None, "w", ds); q = {}
            if k != "a":
                ix, p = order(V[0], V[1]); q.update(index=ix, p=p)
            if k != "w":
                q.update(transfer(src, V))
            row[k] = q
        ev[f"static|{cond}"] = row
    out["evaluation"][name] = ev

TX = cs.T["texts"]; toks = [re.findall(r"[a-z'\-]+", TX[f"s:{i}"].lower()) for i in range(cs.NST)]; W_ = sorted({w for t in toks for w in t}); pos = {w: j for j, w in enumerate(W_)}; X = np.zeros((cs.NST, len(W_)))
for i, t in enumerate(toks):
    for w in t:
        X[i, pos[w]] += 1

def loo_no_intercept(V, ang):

    K = V @ V.T; n = len(ang); e = np.zeros(n); rad = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i; Kt = K[np.ix_(tr, tr)]; mc = Kt.mean(0); g = Kt.mean(); G = Kt - mc[None] - mc[:, None] + g; kt = K[i, tr]; kc_ = kt - kt.mean() - mc + g; th = np.deg2rad(ang[tr]); Y = np.column_stack([np.cos(th), np.sin(th)]); Y = Y - Y.mean(0)
        xy = kc_ @ np.linalg.solve(G + max(1e-8, np.trace(G) / (n - 1)) * np.eye(n - 1), Y); rad[i] = np.hypot(*xy); e[i] = circ_err(angles_from(xy[0], xy[1]), ang[i])
    return float(np.median(e)), float(rad.max())

def shared_with_training(k):

    c = Counter(w for s in SID[k] for w in set(toks[s])); return sum(any(c[w] > 1 for w in set(toks[s])) for s in SID[k])

sw = out["shared_wording"]
for k in "wmc":
    V = cm.unit(X[SID[k]] - X[SID[k]].mean(0)); ang = ANGS[k]; O, _, _ = cm.build_octant_centroids(V, ang); R8 = O @ O.T; ix, p = randall_tol(R8); old = cm.randall_octant_exact_8(R8); n_sh = shared_with_training(k); L0 = cm.loo_angular_metrics(V, ang)["median_abs_err_deg"]; L1, rmax = loo_no_intercept(V, ang)
    pairs = sum(bool(set(toks[a]) & set(toks[b])) for i, a in enumerate(SID[k]) for b in SID[k][i + 1:])
    sw[k] = dict(n=len(SID[k]), items_sharing_a_word=n_sh, item_pairs_sharing_a_word=pairs, item_pairs=len(SID[k]) * (len(SID[k]) - 1) // 2, index=abs(ix) if ix == 0 else ix, p=p, index_without_tolerance=old["octant_randall_ci"], p_without_tolerance=old["octant_randall_exact_p"], loo_err=L0, loo_err_no_intercept=None if n_sh == 0 else L1, largest_prediction_radius_no_intercept=rmax, largest_offdiagonal_spread=float(np.ptp(R8[~np.eye(8, dtype=bool)])))

sw["static_phrases_error"] = {}
for name in ("glove", "fasttext"):
    S = src_static[name]; V, ang, _ = states(S, None, "m"); a, b = cm.loo_angular_metrics(V, ang)["median_abs_err_deg"], loo_no_intercept(V, ang)[0]; sw["static_phrases_error"][name] = dict(with_intercept=a, without=b)
own = [(cm.loo_angular_metrics(*(q := states(src_static[f"emb:{mk}"], None, "m"))[:2])["median_abs_err_deg"], loo_no_intercept(q[0], q[1])[0]) for mk, _, _ in CORE]
sw["static_phrases_error"]["own embeddings, median of ten"] = dict(with_intercept=float(np.median([a for a, _ in own])), without=float(np.median([b for _, b in own])))
mv = 0
for name, S, nt in [(n_, S_, None) for n_, S_ in src_static.items()] + [(mk, *ctx_pool(mk, "plain_sys_pcp" if ty == "base" else "chat_sys_pcp")) for mk, _, ty in CORE]:
    for k in "wmc":
        V, ang, _ = states(S, nt, k); O, _, ok = cm.build_octant_centroids(V, ang)
        if ok:
            mv += abs(randall_tol(O @ O.T)[0] - cm.randall_octant_exact_8(O @ O.T)["octant_randall_ci"]) > 1e-9
sw["other_printed_indices_moved_by_the_tolerance"] = int(mv)
(HERE / "CIRCLE_CROSSMETHOD_AND_EVALUATION_V6.json").write_text(json.dumps(out, indent=1) + "\n"); (HERE / "static_wording_clean.json").write_text(json.dumps(sw, indent=1) + "\n"); print(json.dumps(sw, indent=1))
