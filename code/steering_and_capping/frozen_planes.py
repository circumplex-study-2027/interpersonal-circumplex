"""Build and freeze the planes the clockwork sweep turns (CPU). Nothing here sees a task prompt, a reply or a score.

  adjectives  64 IAS-R adjectives at their 1988 angles
  phrases     32 IPIP-IPC phrases at their octant angles; shares no item with the adjectives
  desirability out   the adjectives again, with rated desirability projected out of every item state first
  random      two random mixtures of real differences between questionnaire respondents, with every named direction projected out

An item's state is modeled as mean + cos(angle) w0 + sin(angle) w90; the two axes are then orthonormalized symmetrically, so neither
is bent toward the other. A push toward any clock position has the same length.
"""
import numpy as np

CLOCK = list(range(0, 360, 45))          # 0 is warm (three o'clock), 90 dominant (noon), 180 cold, 270 submissive


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def fit_plane(states, angles_deg):
    """states: (items, hidden). Returns the two fitted axes and the share of item variance they explain."""
    t = np.deg2rad(angles_deg)
    X = np.column_stack([np.ones(len(t)), np.cos(t), np.sin(t)])
    B = np.linalg.lstsq(X, states, rcond=None)[0]
    res = states - X @ B
    return B[1], B[2], 1 - (res ** 2).sum() / ((states - states.mean(0)) ** 2).sum()


def orthonormalize(a, b):
    M = np.stack([unit(a), unit(b)])
    w, V = np.linalg.eigh(M @ M.T)
    return (V @ np.diag(w ** -0.5) @ V.T) @ M


def project_out(X, directions):
    Q = np.linalg.qr(np.stack([unit(d) for d in directions]).T)[0]
    return X - (X @ Q) @ Q.T


def clock_directions(plane, name):
    """Eight unit vectors, one per clock position."""
    return {f"{name}_{a:03d}": np.cos(np.deg2rad(a)) * plane[0] + np.sin(np.deg2rad(a)) * plane[1] for a in CLOCK}


def frozen_planes(adjectives, adj_angles, phrases, phr_angles, desirability):
    """desirability: direction(s) fitted on other words' ratings, never on the inventory items."""
    out = {"adjectives": orthonormalize(*fit_plane(adjectives, adj_angles)[:2]), "phrases": orthonormalize(*fit_plane(phrases, phr_angles)[:2])}
    out["desirability_out"] = orthonormalize(*fit_plane(project_out(adjectives - adjectives.mean(0), desirability), adj_angles)[:2])
    return out
