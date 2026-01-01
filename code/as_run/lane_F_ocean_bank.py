"""Part of the fact builder."""
import numpy as np

ORDER = ('O', 'C', 'E', 'A', 'N')
DOMAIN_FACETS = {
    'O': ('Imagination', 'Artistic Interests', 'Emotionality', 'Adventurousness', 'Intellect', 'Liberalism'),
    'C': ('Self-Efficacy', 'Orderliness', 'Dutifulness', 'Achievement-Striving', 'Self-Discipline', 'Cautiousness'),
    'E': ('Friendliness', 'Gregariousness', 'Assertiveness', 'Activity Level', 'Excitement-Seeking', 'Cheerfulness'),
    'A': ('Trust', 'Morality', 'Altruism', 'Cooperation', 'Modesty', 'Sympathy'),
    'N': ('Anxiety', 'Anger', 'Depression', 'Self-Consciousness', 'Immoderation', 'Vulnerability'),
}
GFP_SIGN = {'O': 1.0, 'C': 1.0, 'E': 1.0, 'A': 1.0, 'N': -1.0}

def unit(v):
    v = np.asarray(v, np.float64); n = np.linalg.norm(v, axis=-1, keepdims=True); return v / np.maximum(n, 1e-30)

def zcol(a):
    a = np.asarray(a, np.float64); return (a - a.mean()) / (a.std() + 1e-12)

def domain_index(names):

    names = list(names); assert len(names) == 30 and set(names) == {f for v in DOMAIN_FACETS.values() for f in v}, 'facet names do not match the IPIP-NEO-120 dictionary'
    idx = {d: [names.index(f) for f in DOMAIN_FACETS[d]] for d in ORDER}
    for i, n in enumerate(names):
        d = next(k for k, v in DOMAIN_FACETS.items() if n in v); assert 'NEOAC'[i % 5] == d, (i, n, d)
    return idx

def keying(sign, ifac):
    return np.array([(sign[ifac == f] > 0).sum() - (sign[ifac == f] < 0).sum() for f in range(30)], np.float64) / 4.0

def facet_scores_from_raw(raw, sign, ifac):

    rec = np.where(sign[None, :] > 0, raw, 6 - raw).astype(np.float64)
    return np.stack([rec[:, ifac == f].mean(1) for f in range(30)], 1)

def build(R, ACC, INA, EH, EL, meta, resp_idx=None):

    R = np.asarray(R, np.float64); F = np.asarray(meta['facets'], np.float64); mr = np.asarray(meta['mean_raw'], np.float64); sr = np.asarray(meta['sd_raw'], np.float64)
    raw = np.asarray(meta['raw'], np.float64); sign = np.asarray(meta['item_sign'], np.float64); ifac = np.asarray(meta['item_facet']); W = np.asarray(meta['item_desir'], np.float64)
    hum = np.asarray(meta['item_desir_human_idx'])
    if resp_idx is not None: F, mr, sr, raw = F[resp_idx], mr[resp_idx], sr[resp_idx], raw[resp_idx]
    n = len(R); assert F.shape == (n, 30) and raw.shape == (n, 120), (R.shape, F.shape, raw.shape)
    Rc = R - R.mean(0); sd = R.std(0)
    Z = np.column_stack([(F - F.mean(0)) / F.std(0), zcol(mr), zcol(sr)])
    B = np.linalg.solve(Z.T @ Z + np.eye(32), Z.T @ Rc)
    out = dict(cond_ridge=B[:30], nuis_mean_raw=B[30], nuis_sd_raw=B[31], sd=sd, mean=R.mean(0))

    for key, w in (('desir120', W - 4.0), ('desir_human', np.where(np.isin(np.arange(120), hum), W - 4.0, 0.0))):
        s = (w[None, :] * (raw - 3.0)).sum(1); Zd = np.column_stack([zcol(s), zcol(mr), zcol(sr)])
        out[key] = np.linalg.solve(Zd.T @ Zd + np.eye(3), Zd.T @ Rc)[0]
        out[key + '_alone'] = (zcol(s) @ Rc) / (n + 1.0)
        out[key + '_r_with_facets'] = np.array([np.corrcoef(s, F[:, f])[0, 1] for f in range(30)])
    k_f = keying(sign, ifac)
    if EH is not None and len(EH):
        diff = (np.asarray(EH, np.float64) - np.asarray(EL, np.float64)).mean(0)
        g_edit = (k_f[:, None] * diff).sum(0) / (k_f ** 2).sum()
        out.update(edit_cf=diff - k_f[:, None] * g_edit, edit_cf_raw=diff, g_edit=g_edit)
    con = np.asarray(ACC, np.float64) - np.asarray(INA, np.float64); g_item = con.mean(0)
    out.update(item_text=np.stack([((con - g_item) * sign[:, None])[ifac == f].mean(0) for f in range(30)]), g_item=g_item,
               item_desir_fit=(W - 4.0) @ (con - con.mean(0)))
    return out

def dual(D, rcond=1e-9):

    D = np.asarray(D, np.float64); return np.linalg.pinv(D @ D.T, rcond=rcond) @ D

def domains(D, names):

    U = unit(D); idx = domain_index(names); return unit(np.stack([U[idx[d]].mean(0) for d in ORDER]))

def gfp(dom5):
    return unit(sum(GFP_SIGN[d] * dom5[i] for i, d in enumerate(ORDER)))

def vector_sets(bank, names):

    sd = bank['sd'] + 1e-6; out = {}
    for est in ('cond_ridge', 'edit_cf'):
        if est not in bank: continue
        for tag, D in (('', bank[est]), ('_std', bank[est] / sd)):
            Dd = dual(D); dom = domains(D, names)
            out[f'{est}_facet{tag}'] = unit(D); out[f'{est}_facet_dual{tag}'] = unit(Dd); out[f'{est}_dom{tag}'] = dom
            out[f'{est}_dom_dual{tag}'] = unit(dual(dom)); out[f'{est}_dom_fdual{tag}'] = domains(Dd, names)
            out[f'gfp_{est}{tag}'] = gfp(dom)
    for k in ('desir120', 'desir_human', 'desir120_alone', 'item_desir_fit', 'nuis_mean_raw', 'nuis_sd_raw'):
        if k in bank: out[k] = unit(bank[k]); out[k + '_std'] = unit(bank[k] / sd)
    if 'item_text' in bank: out['item_text_facet'] = unit(bank['item_text']); out['item_text_dom'] = domains(bank['item_text'], names)
    return out

def checks(bank, names, johnson_corr=None, johnson_names=None):

    res = {}
    for est in ('cond_ridge', 'edit_cf', 'item_text'):
        if est not in bank: continue
        D = bank[est]; s = np.linalg.svd(D, compute_uv=False); U = unit(D); C = U @ U.T
        r = dict(finite=bool(np.isfinite(D).all()), rank_tol1e6=int((s > 1e-6 * s[0]).sum()), cond_number=float(s[0] / s[-1]), row_norm_median=float(np.median(np.linalg.norm(D, axis=1))),
                 row_norm_min=float(np.linalg.norm(D, axis=1).min()), row_norm_max=float(np.linalg.norm(D, axis=1).max()), mean_abs_offdiag_cos=float(np.abs(C[np.triu_indices(30, 1)]).mean()))
        if johnson_corr is not None:
            re = [list(names).index(f) for f in johnson_names]; iu = np.triu_indices(30, 1); c = (U[re] @ U[re].T)[iu]
            r['mantel_r_with_human_facet_corr'] = float(np.corrcoef(c, np.asarray(johnson_corr)[iu])[0, 1])
        res[est] = r
    return res
