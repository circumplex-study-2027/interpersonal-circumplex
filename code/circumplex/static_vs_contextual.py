"""Is the circle already in static word vectors? The same statistics on a word table and on a model's states (CPU).

A phrase's static vector is the mean of its words' vectors (GloVe, fastText, or a model's own input embeddings).

    python3 static_vs_contextual.py --static vectors.npz --states states.npz --items items.json

`items.json` rows need `inventory`, `angle_deg` and, for --static, `words`; `vectors.npz` holds `words` and `vectors`.
Results for every model and table are in data/circumplex_and_lineage/STATIC_VS_CONTEXTUAL_CIRCUMPLEX.tsv.
"""
import argparse
import json
from itertools import permutations

import numpy as np

import circumplex_metrics as cm


def phrase_vectors(items, words, vectors):
    row = {w: v for w, v in zip(words, vectors)}
    H = vectors.shape[1]
    out = np.full((len(items), H), np.nan)
    for i, it in enumerate(items):
        have = [row[w] for w in it["words"] if w in row]
        if have:
            out[i] = np.mean(have, axis=0)
    return out


def battery(V, angles):
    """Order index of the eight octants with its exact p, and the leave-one-item-out error."""
    V = cm.unit(V - V.mean(0, keepdims=True))
    O8, counts, ok = cm.build_octant_centroids(V, angles)
    order = cm.randall_octant_exact_8(O8 @ O8.T) if ok else dict(octant_randall_ci=None, octant_randall_exact_p=None)
    loo = cm.loo_angular_metrics(V, angles)
    return dict(items=len(V), octant_counts=counts, index=order["octant_randall_ci"], p=order["octant_randall_exact_p"], median_item_error_deg=loo["median_abs_err_deg"])


def compare(items, V):
    """Every inventory on its own, then axes from each read on the items of every other."""
    inv = sorted({it["inventory"] for it in items})
    ang = np.array([it["angle_deg"] for it in items], float)
    ok = np.isfinite(V).all(1)
    ix = {k: np.array([i for i, it in enumerate(items) if it["inventory"] == k and ok[i]]) for k in inv}
    out = {"within": {k: battery(V[ix[k]], ang[ix[k]]) for k in inv}, "transfer_median_error_deg": {}}
    for s, t in permutations(inv, 2):
        out["transfer_median_error_deg"][f"{s} -> {t}"] = float(np.median(cm.transfer_error(V[ix[s]], ang[ix[s]], V[ix[t]], ang[ix[t]])))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--static")
    ap.add_argument("--states")
    ap.add_argument("--read", default="persona_chat")
    ap.add_argument("--block", type=int, default=0, help="index into the saved blocks")
    a = ap.parse_args()
    items = json.load(open(a.items, encoding="utf-8"))
    if a.static:
        z = np.load(a.static, allow_pickle=False)
        print(json.dumps({"static": compare(items, phrase_vectors(items, [str(w) for w in z["words"]], z["vectors"]))}, indent=1))
    if a.states:
        print(json.dumps({"contextual": compare(items, np.load(a.states)[a.read][:, a.block].astype(float))}, indent=1))
