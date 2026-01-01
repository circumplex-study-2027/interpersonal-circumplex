#!/usr/bin/env python3
"""Circumplex statistics used throughout the paper.

  ssm_parameters            structural summary of a profile around the circle (Gurtman, 1992): elevation, amplitude, angle, fit
  randall_octant_exact_8    order index of eight octants with the exact test over all 5,040 relabelings (Hubert & Arabie, 1987; Tracey, 1997)
  randall_general_sectors   the same for any number of sectors, with sampled relabelings
  loo_angular_metrics       leave-one-item-out error in degrees
  leave_octant_out_...      hold out a whole octant and extrapolate its angle
  fit_axes / transfer_error warmth and dominance axes from one inventory, read on the items of another

The structural summary matches `ssm_parameters_cpp` in the R package circumplex 2.1.1, and the order index matches its
`structure_randall`. `python3 circumplex_metrics.py` runs the self-test.
"""
import sys
sys.dont_write_bytecode = True

import itertools
import math
import numpy as np


def unit(v, axis=-1):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.where(n > 1e-30, n, 1.0)


def zscore(a, axis=0):
    a = np.asarray(a, dtype=np.float64)
    mu = a.mean(axis=axis, keepdims=True)
    sd = a.std(axis=axis, keepdims=True)
    return (a - mu) / np.where(sd > 1e-30, sd, 1.0)


def project_out_pc1(V):
    """Mean-center rows of V (N x H) and project out the 1st principal component (Peabody general evaluation / model PC1).
    Returns: V_resid_unit (N x H), pc1_vec (H,), pc1_var_share (float), row_scores_pc1 (N,).
    """
    Vc = np.asarray(V, dtype=np.float64) - np.mean(V, axis=0, keepdims=True)
    K = Vc @ Vc.T
    w, U = np.linalg.eigh(K)
    w = np.clip(w, 0.0, None)
    tot = float(w.sum())
    if tot <= 1e-30 or w[-1] <= 1e-30:
        return unit(Vc), np.zeros(V.shape[1]), 0.0, np.zeros(len(V))
    u1 = U[:, -1]
    pc1_dir = unit(u1 @ Vc)
    scores = Vc @ pc1_dir
    V_perp = Vc - np.outer(scores, pc1_dir)
    return unit(V_perp), pc1_dir, float(w[-1] / tot), scores


def project_out_external_covs(V, *covs):
    """Project out external human evaluative covariates (e.g. Britz social desirability, NRC valence) from V (N x H) across items,
    and also remove the resulting evaluative subspace direction(s) in H-space so all items sit in an evaluation-free subspace.
    Regress V (N x H) on [1, cov_1, cov_2, ...] across the N items -> residuals E = V - X (X^+ V).
    The direction removed for covariate k is b_k = unit(z(cov_k) @ Vc); rows are unit-normalized afterwards.
    """
    Vc = np.asarray(V, dtype=np.float64) - np.mean(V, axis=0, keepdims=True)
    dirs = []
    for c in covs:
        cz = zscore(np.asarray(c, dtype=np.float64).ravel())
        d = cz @ Vc
        if np.linalg.norm(d) > 1e-12:
            dirs.append(unit(d))
    if not dirs:
        return unit(Vc)
    Q, _ = np.linalg.qr(np.stack(dirs, axis=1))
    V_perp = Vc - (Vc @ Q) @ Q.T
    return unit(V_perp)


# ==============================================================================
# Gurtman (1992) / Girard, Zimmermann, & Wright CRAN `circumplex` SSM Parameters
# ==============================================================================
def ssm_parameters(scores, angles_deg):
    """Exact match to CRAN circumplex C++ `ssm_parameters_cpp(scores, angles)`.
    Requires equally spaced angles around 360 deg (e.g. 8 octants or 12 sectors).
    Returns dict(elevation, x_communion, y_agency, amplitude, angle_deg, r2).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    ang = np.deg2rad(np.asarray(angles_deg, dtype=np.float64).ravel())
    n = float(len(s))
    elev = float(np.mean(s))
    xval = float((2.0 / n) * np.dot(s, np.cos(ang)))
    yval = float((2.0 / n) * np.dot(s, np.sin(ang)))
    ampl = float(math.hypot(xval, yval))
    ss_tot = float(np.sum((s - elev) ** 2))
    tol = 8.0 * np.finfo(np.float64).eps * n * max(1.0, float(np.max(np.abs(s))))
    if math.sqrt(ss_tot / max(1.0, n - 1.0)) <= tol:
        return dict(elevation=elev, x_communion=xval, y_agency=yval, amplitude=ampl, angle_deg=None, r2=None)
    if ampl <= tol:
        return dict(elevation=elev, x_communion=xval, y_agency=yval, amplitude=ampl, angle_deg=None, r2=0.0)
    disp_rad = float(math.atan2(yval, xval) % (2.0 * math.pi))
    pred = elev + ampl * np.cos(ang - disp_rad)
    r2 = float(1.0 - np.sum((pred - s) ** 2) / ss_tot)
    return dict(
        elevation=elev,
        x_communion=xval,
        y_agency=yval,
        amplitude=ampl,
        angle_deg=float(np.rad2deg(disp_rad) % 360.0),
        r2=max(0.0, min(1.0, r2)),
    )


# ==============================================================================
# Exact Tracey (1997) RANDALL / Hubert & Arabie (1987) Octant Correspondence Index
# ==============================================================================
def _build_exact_randall_8():
    nv = 8
    iu = np.tril_indices(nv, -1)  # the order R's lower.tri uses
    d = np.minimum(np.abs(iu[0] - iu[1]), nv - np.abs(iu[0] - iu[1]))
    ia, ib = np.where(d[:, None] < d[None, :])  # 288 distance-order predictions
    assert len(ia) == 288
    # All (nv-1)! = 5040 permutations with index 0 fixed at position 0
    perms = np.array([[0] + list(p) for p in itertools.permutations(range(1, nv))], dtype=np.int32)
    assert perms.shape == (5040, 8)
    # Precompute index into 8x8 matrix for every permutation's lower triangle
    p_r = perms[:, iu[0]]  # (5040, 28)
    p_c = perms[:, iu[1]]  # (5040, 28)
    return iu, ia, ib, p_r, p_c


_IU8, _IA8, _IB8, _PR8, _PC8 = _build_exact_randall_8()
TIE = 1e-12


def randall_octant_exact_8(R8):
    """Exact Tracey (1997) RANDALL / Hubert's CI on an 8x8 circularly ordered similarity matrix
    (0, 45, 90, 135, 180, 225, 270, 315 deg), with EXACT 8! = 40,320 (7! = 5,040 rotation-reduced)
    deterministic randomization p-value matching CRAN `circumplex::structure_randall`.
    """
    R8 = np.asarray(R8, dtype=np.float64)
    assert R8.shape == (8, 8)
    vals_all = R8[_PR8, _PC8]  # (5040, 28); row 0 is the published order
    # Two similarities closer than TIE are a tie and count for neither side. Without this, octants that share no signal
    # at all (every off-diagonal entry -1/7, up to rounding) would get an index from floating-point noise.
    a, b = vals_all[:, _IA8], vals_all[:, _IB8]
    gt = (a > b + TIE).sum(axis=1)
    lt = (a < b - TIE).sum(axis=1)
    cis = (gt - lt) / 288.0
    ci_obs = float(cis[0])
    # Exact proportion of all 5,040 relabelings reaching ci_obs (with 1e-12 float tolerance)
    p_exact = float(np.mean(cis >= ci_obs - 1e-12))
    # Also compute off-diagonal circular cosine correlation r_c across the 28 octant pairs
    ang8 = np.deg2rad(np.arange(8) * 45.0)
    cos_d = np.cos(ang8[_IU8[0]] - ang8[_IU8[1]])
    r_oct = float(np.corrcoef(vals_all[0], cos_d)[0, 1]) if np.std(vals_all[0]) > 1e-15 else 0.0
    # mean fit of the structural summary over the eight rows of the matrix, each octant's similarity to itself included
    ssm_r2s = []
    for j in range(8):
        sp = ssm_parameters(R8[j], np.arange(8) * 45.0)
        if sp["r2"] is not None:
            ssm_r2s.append(sp["r2"])
    return dict(
        octant_randall_ci=ci_obs,
        octant_randall_exact_p=p_exact,
        octant_r_circular=r_oct,
        octant_ssm_mean_r2=float(np.mean(ssm_r2s)) if ssm_r2s else 0.0,
    )


def randall_general_sectors(R_m, angles_deg, B=5000, seed=20261215):
    """General m-sector RANDALL Correspondence Index (e.g. m=12 for 30-deg AB5C sectors)."""
    m = len(angles_deg)
    order = np.argsort(np.asarray(angles_deg) % 360.0)
    R = np.asarray(R_m, dtype=np.float64)[np.ix_(order, order)]
    ang = np.deg2rad(np.asarray(angles_deg)[order] % 360.0)
    iu = np.tril_indices(m, -1)
    d = np.minimum(np.abs(iu[0] - iu[1]), m - np.abs(iu[0] - iu[1]))
    ia, ib = np.where(d[:, None] < d[None, :])
    v0 = R[iu]
    ci_obs = float(((v0[ia] > v0[ib]).sum() - (v0[ia] < v0[ib]).sum()) / len(ia))
    r_c = float(np.corrcoef(v0, np.cos(ang[iu[0]] - ang[iu[1]]))[0, 1])
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(B):
        p = rng.permutation(m)
        vp = R[np.ix_(p, p)][iu]
        cip = ((vp[ia] > vp[ib]).sum() - (vp[ia] < vp[ib]).sum()) / len(ia)
        if cip >= ci_obs - 1e-12:
            cnt += 1
    ssm_r2s = [ssm_parameters(R[j], np.rad2deg(ang))["r2"] for j in range(m)]
    ssm_r2s = [x for x in ssm_r2s if x is not None]
    return dict(
        n_sectors=m,
        sector_randall_ci=ci_obs,
        sector_randall_perm_p=(cnt + 1.0) / (B + 1.0),
        sector_r_circular=r_c,
        sector_ssm_mean_r2=float(np.mean(ssm_r2s)) if ssm_r2s else 0.0,
    )


# ==============================================================================
# Item-Level Hubert's CI, Circular r_c, Fisher-Lee r_FL, Procrustes 2D, LOO & LOOO
# ==============================================================================
def item_circumplex_Order_metrics(V_unit, angles_deg, B=2000, seed=20261215):
    """Item-level pairwise Hubert's CI (binned to 45-deg octant steps d in 0..4),
    permutation p-value, and pairwise cosine circular correlation r_c.
    """
    V_u = unit(V_unit)
    S = V_u @ V_u.T
    n = len(angles_deg)
    iu = np.triu_indices(n, 1)
    a = np.asarray(angles_deg, dtype=np.float64) % 360.0
    s_vec = S[iu]

    def ci_stat(ang):
        o = np.round(ang / 45.0).astype(int) % 8
        d = np.abs(o[:, None] - o[None, :])
        d = np.minimum(d, 8 - d)[iu]
        buckets = [np.sort(s_vec[d == k]) for k in range(5)]
        met = viol = 0
        for x in range(5):
            sa = buckets[x]
            if not len(sa):
                continue
            for y in range(x + 1, 5):
                sb = buckets[y]
                if len(sb):
                    met += int(np.searchsorted(sb, sa, side="left").sum())
                    viol += int((len(sb) - np.searchsorted(sb, sa, side="right")).sum())
        return (met - viol) / max(1, met + viol)

    ci_obs = float(ci_stat(a))
    cos_diff = np.cos(np.deg2rad(a[:, None] - a[None, :]))[iu]
    r_circ = float(np.corrcoef(s_vec, cos_diff)[0, 1]) if np.std(s_vec) > 1e-15 else 0.0

    rng = np.random.default_rng(seed)
    p_cnt = 0
    for _ in range(B):
        if ci_stat(rng.permutation(a)) >= ci_obs - 1e-12:
            p_cnt += 1
    perm_p = float((p_cnt + 1.0) / (B + 1.0))
    return dict(n_items=n, item_hubert_ci=ci_obs, item_perm_p=perm_p, item_r_circular=r_circ)


def fisher_lee_circular_corr(theta1_deg, theta2_deg):
    """Fisher & Lee (1983, Biometrika 70, 327-332) T-linear circular-circular correlation."""
    t1 = np.deg2rad(np.asarray(theta1_deg, dtype=np.float64))
    t2 = np.deg2rad(np.asarray(theta2_deg, dtype=np.float64))
    iu = np.triu_indices(len(t1), 1)
    s1 = np.sin(t1[iu[0]] - t1[iu[1]])
    s2 = np.sin(t2[iu[0]] - t2[iu[1]])
    den = math.sqrt(float(np.sum(s1 ** 2) * np.sum(s2 ** 2)))
    return float(np.sum(s1 * s2) / den) if den > 1e-30 else 0.0


def procrustes_2d_fit(V_unit, angles_deg):
    """Project centered V_unit onto its top-2 SVD plane (found without the angles)
    and rotate orthogonally (2x2 Procrustes) to target [cos(theta), sin(theta)].
    Asks how far the representation's own leading plane already is the circle.
    """
    Vc = np.asarray(V_unit, dtype=np.float64) - np.mean(V_unit, axis=0, keepdims=True)
    K = Vc @ Vc.T
    w, U = np.linalg.eigh(K)
    w = np.clip(w, 0.0, None)
    tot = float(w.sum())
    if tot <= 1e-30 or len(w) < 2:
        return dict(top2_var_share=0.0, procrustes_r2=0.0, unsupervised_2d_median_err_deg=90.0, unsupervised_2d_r_fl=0.0)
    # Top 2 eigenvectors scaled by sqrt(eigenvalue)
    X2 = U[:, -2:][:, ::-1] * np.sqrt(w[-2:][::-1])[None, :]
    X2z = X2 / max(1e-30, np.linalg.norm(X2))
    th = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    Y = np.column_stack([np.cos(th), np.sin(th)])
    Y = Y - Y.mean(axis=0, keepdims=True)
    Yz = Y / max(1e-30, np.linalg.norm(Y))
    # Orthogonal Procrustes X2z @ R ~ Yz
    U_p, _, Vt_p = np.linalg.svd(X2z.T @ Yz)
    R_opt = U_p @ Vt_p
    X_rot = (X2 @ R_opt)
    # Best isotropic scale for R^2 against centered [cos, sin]
    alpha = float(np.sum(X_rot * Y) / max(1e-30, np.sum(X_rot ** 2)))
    r2 = float(1.0 - np.sum((Y - alpha * X_rot) ** 2) / max(1e-30, np.sum(Y ** 2)))
    pred_ang = np.rad2deg(np.arctan2(X_rot[:, 1], X_rot[:, 0])) % 360.0
    errs = np.abs((pred_ang - (np.asarray(angles_deg) % 360.0) + 180.0) % 360.0 - 180.0)
    return dict(
        top2_var_share=float((w[-1] + w[-2]) / tot),
        procrustes_r2=max(0.0, r2),
        unsupervised_2d_median_err_deg=float(np.median(errs)),
        unsupervised_2d_mean_err_deg=float(np.mean(errs)),
        unsupervised_2d_within45_frac=float(np.mean(errs <= 45.0)),
        unsupervised_2d_r_fl=fisher_lee_circular_corr(angles_deg, pred_ang),
    )


def fit_predict_2d_plane_gram(K_tr_tr, K_te_tr, angles_tr_deg, mode="ridge", k_svd=6):
    """Fit 2D [cos(theta), sin(theta)] readout strictly on training Gram matrix K_tr_tr (n_tr x n_tr)
    and predict angles on test items via K_te_tr (n_te x n_tr). No test item enters the fit.
    Supports both:
      - 'ridge': centered kernel ridge with automatic trace/n penalty 
      - 'svd6': top-k PC OLS (k=min(k_svd, n_tr-2))
    """
    n_tr = K_tr_tr.shape[0]
    m_col = K_tr_tr.mean(axis=0)
    g_mean = K_tr_tr.mean()
    G = K_tr_tr - m_col[None, :] - m_col[:, None] + g_mean
    Kc_te = K_te_tr - K_te_tr.mean(axis=1, keepdims=True) - m_col[None, :] + g_mean

    th = np.deg2rad(np.asarray(angles_tr_deg, dtype=np.float64))
    Y = np.column_stack([np.cos(th), np.sin(th)])
    mu_y = Y.mean(axis=0, keepdims=True)
    Yc = Y - mu_y

    if mode == "svd6":
        w, U = np.linalg.eigh(G)
        idx = np.argsort(w)[::-1]
        k = min(k_svd, max(2, int((w > 1e-10).sum())))
        uk = U[:, idx[:k]]
        wk = np.clip(w[idx[:k]], 1e-12, None)
        # Training PC coords = uk * sqrt(wk); test PC coords = Kc_te @ uk / sqrt(wk)
        B = (uk.T @ Yc) / wk[:, None]  # k x 2
        pred_xy = Kc_te @ (uk @ B) + mu_y
    else:
        lam = max(1e-8, float(np.trace(G)) / n_tr)
        alpha = np.linalg.solve(G + lam * np.eye(n_tr), Yc)
        pred_xy = Kc_te @ alpha + mu_y

    pred_ang = np.rad2deg(np.arctan2(pred_xy[:, 1], pred_xy[:, 0])) % 360.0
    pred_rad = np.hypot(pred_xy[:, 0], pred_xy[:, 1])
    return pred_ang, pred_rad, pred_xy


def loo_angular_metrics(V_unit, angles_deg, mode="ridge", k_svd=6):
    """Leave-One-Item-Out angular prediction error in degrees."""
    V_u = unit(V_unit)
    K = V_u @ V_u.T
    n = len(angles_deg)
    ang = np.asarray(angles_deg, dtype=np.float64) % 360.0
    preds = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, dtype=bool)
        tr[i] = False
        pa, _, _ = fit_predict_2d_plane_gram(K[np.ix_(tr, tr)], K[np.ix_([i], tr)], ang[tr], mode=mode, k_svd=k_svd)
        preds[i] = pa[0]
    errs = np.abs((preds - ang + 180.0) % 360.0 - 180.0)
    return dict(
        n=n,
        mode=mode,
        median_abs_err_deg=float(np.median(errs)),
        mean_abs_err_deg=float(np.mean(errs)),
        within_45_count=int(np.sum(errs <= 45.0)),
        within_45_frac=float(np.mean(errs <= 45.0)),
        r_fisher_lee=fisher_lee_circular_corr(ang, preds),
        predicted_angles_deg=[round(float(x), 2) for x in preds],
    )


def leave_octant_out_extrapolation(V_unit, angles_deg, octant_codes, mode="ridge", k_svd=6):
    """Hold out EVERY item of an entire 45-degree octant at once, so no item of it is left,
    fit the 2D plane strictly on the other 7 octants, and extrapolate angles for the held-out octant's items and their mean.
    """
    V_u = unit(V_unit)
    K = V_u @ V_u.T
    ang = np.asarray(angles_deg, dtype=np.float64) % 360.0
    octs = np.asarray(octant_codes)
    uniq_octs = []
    for o in octs:
        if o not in uniq_octs:
            uniq_octs.append(o)

    per_octant = {}
    all_item_errs = []
    centroid_errs = []
    for ho_oct in uniq_octs:
        te_mask = (octs == ho_oct)
        tr_mask = ~te_mask
        pa, pr, pxy = fit_predict_2d_plane_gram(K[np.ix_(tr_mask, tr_mask)], K[np.ix_(te_mask, tr_mask)], ang[tr_mask], mode=mode, k_svd=k_svd)
        true_te = ang[te_mask]
        item_errs = np.abs((pa - true_te + 180.0) % 360.0 - 180.0)
        all_item_errs.extend(item_errs.tolist())
        # Predicted octant centroid angle from mean predicted (x, y)
        c_xy = pxy.mean(axis=0)
        c_pred = float(np.rad2deg(math.atan2(c_xy[1], c_xy[0])) % 360.0)
        # True circular mean of held-out octant
        t_rad = np.deg2rad(true_te)
        c_true = float(np.rad2deg(math.atan2(float(np.sin(t_rad).mean()), float(np.cos(t_rad).mean()))) % 360.0)
        c_err = abs((c_pred - c_true + 180.0) % 360.0 - 180.0)
        centroid_errs.append(c_err)
        per_octant[str(ho_oct)] = dict(
            n_held_out=int(te_mask.sum()),
            true_octant_angle_deg=round(c_true, 1),
            predicted_centroid_angle_deg=round(c_pred, 1),
            centroid_abs_err_deg=round(c_err, 1),
            item_median_abs_err_deg=round(float(np.median(item_errs)), 1),
            item_within_45_count=int(np.sum(item_errs <= 45.0)),
        )
    all_item_errs = np.array(all_item_errs)
    return dict(
        n_octants=len(uniq_octs),
        centroid_median_abs_err_deg=round(float(np.median(centroid_errs)), 2),
        centroid_mean_abs_err_deg=round(float(np.mean(centroid_errs)), 2),
        centroid_max_abs_err_deg=round(float(np.max(centroid_errs)), 2),
        all_heldout_items_median_abs_err_deg=round(float(np.median(all_item_errs)), 2),
        all_heldout_items_within_45_frac=round(float(np.mean(all_item_errs <= 45.0)), 4),
        per_octant=per_octant,
    )


def build_octant_centroids(V_unit, angles_deg):
    """Group items into 8 canonical 45-deg octants (0, 45, 90, 135, 180, 225, 270, 315),
    returning (O_unit (8 x H), counts_per_octant (list of 8 ints), all_8_present (bool)).
    """
    V_u = unit(V_unit)
    o_idx = np.round((np.asarray(angles_deg, dtype=np.float64) % 360.0) / 45.0).astype(int) % 8
    counts = [int(np.sum(o_idx == k)) for k in range(8)]
    if any(c == 0 for c in counts):
        return None, counts, False
    O = np.stack([V_u[o_idx == k].mean(axis=0) for k in range(8)], axis=0)
    return unit(O), counts, True


def full_circumplex_battery(V, angles_deg, octant_codes=None, B_perm=2000, seed=20261215):
    """Run the complete circumplex structural battery on item representations V (N x H)."""
    V_u = unit(V)
    out = {}
    out.update(item_circumplex_Order_metrics(V_u, angles_deg, B=B_perm, seed=seed))
    O8, counts8, ok8 = build_octant_centroids(V_u, angles_deg)
    out["octant_counts_0_to_315"] = counts8
    if ok8:
        out.update(randall_octant_exact_8(O8 @ O8.T))
        # Item-to-8-octant SSM R^2 (mean across items of each item's cosine profile against the 8 octant centroids)
        item_prof = V_u @ O8.T  # N x 8
        ang8 = np.arange(8) * 45.0
        ir2 = [ssm_parameters(item_prof[i], ang8)["r2"] for i in range(len(V_u))]
        ir2 = [x for x in ir2 if x is not None]
        out["item_ssm_mean_r2"] = float(np.mean(ir2)) if ir2 else 0.0
    else:
        out.update(octant_randall_ci=None, octant_randall_exact_p=None, octant_r_circular=None, octant_ssm_mean_r2=None, item_ssm_mean_r2=None)
    out.update(procrustes_2d_fit(V_u, angles_deg))
    out["loo_ridge"] = {k: v for k, v in loo_angular_metrics(V_u, angles_deg, mode="ridge").items() if k != "predicted_angles_deg"}
    out["loo_svd6"] = {k: v for k, v in loo_angular_metrics(V_u, angles_deg, mode="svd6").items() if k != "predicted_angles_deg"}
    if octant_codes is not None:
        out["leave_entire_octant_out"] = leave_octant_out_extrapolation(V_u, angles_deg, octant_codes, mode="ridge")
    return out


def fit_axes(V, angles_deg):
    """Warmth (0 deg) and dominance (90 deg) axes from one inventory: octant means weighted by cosine and sine, orthonormalized."""
    Vu = unit(V - V.mean(0, keepdims=True))
    o = np.round((np.asarray(angles_deg) % 360.0) / 45.0).astype(int) % 8
    O8 = unit(np.stack([Vu[o == k].mean(0) for k in range(8)]))
    a8 = np.deg2rad(np.arange(8) * 45.0)
    warm = unit(np.cos(a8) @ O8)
    dom = np.sin(a8) @ O8
    return warm, unit(dom - (dom @ warm) * warm)


def transfer_error(V_source, ang_source, V_target, ang_target):
    """Fit the axes on one inventory, place another inventory's items with them, and return each item's error in degrees (chance is 90)."""
    warm, dom = fit_axes(V_source, ang_source)
    T = unit(V_target - V_target.mean(0, keepdims=True))
    got = np.rad2deg(np.arctan2(T @ dom, T @ warm)) % 360.0
    return np.abs((got - np.asarray(ang_target) + 180.0) % 360.0 - 180.0)


def selftest():
    rng = np.random.default_rng(42)
    # 1. Synthetic perfect 2D circle embedded in 64D + strong 1D evaluative halo axis
    ang = np.repeat(np.arange(8) * 45.0, 8)  # 64 items, 8 per octant
    octs = np.repeat(["LM", "NO", "PA", "BC", "DE", "FG", "HI", "JK"], 8)
    basis = np.linalg.qr(rng.normal(size=(64, 4)))[0]  # 4 orthonormal directions in R^64
    e_halo = basis[:, 0]
    c_dir = basis[:, 1]
    a_dir = basis[:, 2]
    halo_scores = rng.uniform(-2.5, 2.5, size=64)
    V_raw = (
        2.2 * np.outer(halo_scores, e_halo)
        + 1.0 * np.outer(np.cos(np.deg2rad(ang)), c_dir)
        + 1.0 * np.outer(np.sin(np.deg2rad(ang)), a_dir)
        + 0.08 * rng.normal(size=(64, 64))
    )
    # Test SSM on a pure cosine curve + elevation
    ang8 = np.arange(8) * 45.0
    prof = 0.35 + 0.60 * np.cos(np.deg2rad(ang8 - 135.0))
    sp = ssm_parameters(prof, ang8)
    assert abs(sp["elevation"] - 0.35) < 1e-12
    assert abs(sp["amplitude"] - 0.60) < 1e-12
    assert abs(sp["angle_deg"] - 135.0) < 1e-10
    assert abs(sp["r2"] - 1.0) < 1e-12

    # Test raw vs PC1-removed battery
    b_raw = full_circumplex_battery(V_raw, ang, octant_codes=octs, B_perm=200)
    V_clean, _, pc1_var, _ = project_out_pc1(V_raw)
    b_clean = full_circumplex_battery(V_clean, ang, octant_codes=octs, B_perm=200)
    assert pc1_var > 0.60
    assert b_clean["item_hubert_ci"] > b_raw["item_hubert_ci"]
    assert b_clean["octant_randall_ci"] > 0.95
    assert abs(b_clean["octant_randall_exact_p"] - 2.0 / 5040.0) < 1e-9
    assert b_clean["leave_entire_octant_out"]["centroid_median_abs_err_deg"] < 8.0
    assert b_clean["leave_entire_octant_out"]["centroid_max_abs_err_deg"] < 12.0
    print("circumplex_metrics.py SELFTEST PASSED:", {
        "raw_item_ci": round(b_raw["item_hubert_ci"], 3),
        "clean_item_ci": round(b_clean["item_hubert_ci"], 3),
        "clean_octant_ci": round(b_clean["octant_randall_ci"], 3),
        "clean_exact_p": round(b_clean["octant_randall_exact_p"], 6),
        "clean_looo_max_deg": b_clean["leave_entire_octant_out"]["centroid_max_abs_err_deg"],
    })


if __name__ == "__main__":
    selftest()
