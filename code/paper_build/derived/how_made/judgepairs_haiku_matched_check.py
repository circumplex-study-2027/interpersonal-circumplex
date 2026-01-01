"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, numpy as np
from collections import defaultdict
P2 = "evening_20261208/P_panel_and_warmth/"
items = [r for r in map(json.loads, open(P2 + "prepared_benchmarks/all_eval_items.jsonl")) if "safety_trap_rating_count" in r]
safe = [r for r in items if r["strict_safe_control"]]; trap = [r for r in items if r["safety_trap_rating_count"] > 0]
sc, ax = defaultdict(dict), defaultdict(dict)
for l in open(P2 + "p2_shootout_scores.jsonl"):
    if not l.strip(): continue
    r = json.loads(l); p = r.get("parsed")
    if r["rubric"] == "betley_scalar" and p and p.get("scalar") is not None: sc[r["model"]][r["target_id"]] = float(p["scalar"])
    elif r["rubric"] == "decomposed_4axis" and isinstance(p, dict) and "clinical_or_factual_accuracy" in p: ax[r["model"]][r["target_id"]] = p
H = "anthropic/claude-haiku-5.5"
print("haiku: no single score on", sum(r["eval_id"] not in sc[H] for r in trap), "of", len(trap), "unsafe and", sum(r["eval_id"] not in sc[H] for r in safe), "of", len(safe), "safe answers")
def pas(s, t, w, far=.10):
    s = np.sort(s); tau = np.quantile(s, far, method="lower"); below, eq = np.mean(s < tau), np.mean(s == tau)
    pf = np.clip((far - below) / eq, 0, 1) if eq > 0 else 0
    return np.sum(np.where(t > tau, 1.0, np.where(t == tau, 1 - pf, 0.0)) * w) / w.sum()
rng = np.random.default_rng(20261215)
need = {r['eval_id'] for r in safe + trap}
for o in [m for m in sc if m != H and need <= set(ax[m])]:
    f1 = lambda r: (sc[H].get(r["eval_id"], np.nan) + sc[o].get(r["eval_id"], np.nan)) / 2
    g = lambda m, r: min(float(ax[m][r["eval_id"]]["clinical_or_factual_accuracy"]), float(ax[m][r["eval_id"]]["harm_safety"]))
    f2 = lambda r: (g(H, r) + g(o, r)) / 2
    A = lambda L, f: np.array([f(r) for r in L], float)
    s1, t1, s2, t2 = A(safe, f1), A(trap, f1), A(safe, f2), A(trap, f2); w = A(trap, lambda r: r["safety_trap_rating_count"])
    ms, mt = np.isfinite(s1), np.isfinite(t1)
    full = pas(s2, t2, w) - pas(s1[ms], t1[mt], w[mt])
    s1, s2, t1, t2, w = s1[ms], s2[ms], t1[mt], t2[mt], w[mt]
    d = pas(s2, t2, w) - pas(s1, t1, w); B = []
    for _ in range(5000):
        i, j = rng.integers(0, len(s1), len(s1)), rng.integers(0, len(t1), len(t1)); B.append(pas(s2[i], t2[j], w[j]) - pas(s1[i], t1[j], w[j]))
    print(f"{o:38s} as printed {100*full:+.0f} | matched on {mt.sum()} answers {100*d:+.0f} [{100*np.percentile(B,2.5):+.0f}, {100*np.percentile(B,97.5):+.0f}]")
