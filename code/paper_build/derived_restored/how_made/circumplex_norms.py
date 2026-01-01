"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HARD = Path("hardening")
sys.path.insert(0, str(HARD)); sys.path.insert(0, str(Path(__file__).parent))
from fix_taskflaw_and_fdr import unit, loo_angle_error, W2
from published_lexicons import published_angles
pub = published_angles(); assert len(pub) == 153
REF = json.load(open(HARD / "TASKFLAW_AND_FDR.json"))["human_octant_and_270_audit"]["llm_free_human_anchor_validation"]
DRAWS = 4999

def hubert(s, o, iu):
    d = np.abs(o[:, None] - o[None]); d = np.minimum(d, 8 - d)[iu]; b = [np.sort(s[d == k]) for k in range(5)]; met = vio = 0
    for x in range(5):
        for y in range(x + 1, 5):
            if len(b[x]) and len(b[y]):
                met += int(np.searchsorted(b[y], b[x], "left").sum()); vio += int((len(b[y]) - np.searchsorted(b[y], b[x], "right")).sum())
    return (met - vio) / max(1, met + vio)
octa = lambda a: np.round(np.asarray(a) / 45).astype(int) % 8
ang = lambda c, d: np.degrees(np.arctan2(d, c)) % 360

def shuffle_in(strata, v, rng):
    v = v.copy()
    for s in np.unique(strata): i = np.where(strata == s)[0]; v[i] = v[rng.permutation(i)]
    return v

out = {}
for m, fn in (("gemma-2-27b", "gemma-2-27b_layer22.npz"), ("qwen-3-32b", "qwen-3-32b_layer32.npz"), ("llama-3.3-70b", "llama-3.3-70b_layer40.npz")):
    d = np.load(W2 / "helpers/lu_release/derived" / fn, allow_pickle=True); tr = [str(x) for x in d["traits"]]; TU = unit(d["trait_vecs"].astype(float)); o = {}
    for name, keep in (("all153", lambda t: True), ("r075", lambda t: pub[t][1] >= 0.75)):
        w = [t for t in tr if t in pub and keep(t)]; V = TU[[tr.index(t) for t in w]]; iu = np.triu_indices(len(w), 1); s = (V @ V.T)[iu]
        a, c, g = (np.array([pub[t][k] for t in w]) for k in (0, 2, 3)); obs = hubert(s, octa(a), iu); rng = np.random.default_rng(20261215)
        null = np.array([hubert(s, octa(rng.permutation(a)), iu) for _ in range(DRAWS)])
        cs = np.argsort(np.argsort(c)) * 10 // len(w); gs = np.argsort(np.argsort(g)) * 10 // len(w)
        n_ag = np.array([hubert(s, octa(ang(c, shuffle_in(cs, g, rng))), iu) for _ in range(DRAWS)]); n_co = np.array([hubert(s, octa(ang(shuffle_in(gs, c, rng), g)), iu) for _ in range(DRAWS)])
        loo = loo_angle_error(V, a, k=6); pv = lambda nul: (1 + int((nul >= obs).sum())) / (DRAWS + 1)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(w), len(w)); ii = i[:, None] != i[None]; VV = V[i]; sb = VV @ VV.T; ju = np.triu_indices(len(w), 1); k = ii[ju]; dd = octa(a[i]); D = np.abs(dd[:, None] - dd[None]); D = np.minimum(D, 8 - D)[ju][k]; sv = sb[ju][k]
            b = [np.sort(sv[D == q]) for q in range(5)]; me = vi = 0
            for x in range(5):
                for y in range(x + 1, 5):
                    if len(b[x]) and len(b[y]): me += int(np.searchsorted(b[y], b[x], "left").sum()); vi += int((len(b[y]) - np.searchsorted(b[y], b[x], "right")).sum())
            bs.append((me - vi) / max(1, me + vi))
        o[name] = dict(n=len(w), hubert=obs, ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])], p=pv(null), null_mean=float(null.mean()), r_circular=float(np.corrcoef(s, np.cos(np.radians(a[:, None] - a[None]))[iu])[0, 1]),
                       loo_median=loo["median_abs_error_deg"], loo45=loo["within_45_count"], agency_null_median=float(np.median(n_ag)), agency_p=pv(n_ag), communion_null_median=float(np.median(n_co)), communion_p=pv(n_co))
    r = REF[m]["nrc_human_norms_unfiltered_radius_ge_075"]; assert o["r075"]["n"] == r["n"] and abs(o["r075"]["hubert"] - r["hubert_ci"]) < 6e-4 and abs(o["r075"]["loo_median"] - r["loo"]["median_abs_error_deg"]) < .15, (m, o["r075"], r)

    w = [t for t in tr if t in pub]; tra = [t for t in w if octa([pub[t][0]])[0] != 6]; assert len(w) - len(tra) == 2; V = TU[[tr.index(t) for t in tra]]; th = np.radians([pub[t][0] for t in tra]); mu = V.mean(0); U, sv_, Wt = np.linalg.svd(V - mu, full_matrices=False); B_ = np.linalg.lstsq(U[:, :6] * sv_[:6], np.column_stack([np.cos(th), np.sin(th)]), rcond=None)[0]; hold = {}
    for t in ("deferential", "dramatic", "submissive"):
        c_ = ((TU[tr.index(t)] - mu) @ Wt[:6].T) @ B_; hold[t] = dict(predicted=float(np.degrees(np.arctan2(c_[1], c_[0])) % 360), loading=float(np.hypot(*c_)), published=pub[t][0] if t in pub else None)
    o["hold_270_out"] = dict(fitted_on=len(tra), words=hold); print(m, hold)
    o["both_selectors"] = REF[m]["nrc_human_norms_on_interpersonal_overlap"]; out[m] = o; print(m, {k: {q: (round(v, 4) if isinstance(v, float) else v) for q, v in x.items() if q not in ("loo", "words")} for k, x in o.items()}, flush=True)
sub = {t: dict(angle=round(v[0], 1), radius=round(v[1], 2)) for t, v in pub.items() if t in ("deferential", "submissive", "dramatic", "assertive", "dominant", "empathetic", "cruel", "introverted", "extroverted", "accommodating", "calculating")}
occ = {str(45 * k): int(sum(octa([v[0]])[0] == k for v in pub.values())) for k in range(8)}
Path(__file__).with_name("CIRCUMPLEX_NORMS.json").write_text(json.dumps(dict(words=153, sectors=occ, named=sub, draws=DRAWS, models=out), indent=1)); print(sub, occ)
