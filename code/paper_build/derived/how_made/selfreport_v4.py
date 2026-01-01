"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, sys
from pathlib import Path
import numpy as np
L = Path("experiments/lane_F_ocean_30facets_and_character/results")
V5 = np.arange(1, 6, dtype=float)
items = lambda P: ((P[:, 0] * V5).sum(-1) + (P[:, 1] * V5[::-1]).sum(-1)) / 2
agree = lambda P: float(np.corrcoef((P[:, 0] * V5).sum(-1), (P[:, 1] * V5[::-1]).sum(-1))[0, 1])
out = {}
for t in ("llama", "qwen"):
    A = L / f"d14_laneF_adp_{t}" / "adapters"; p0 = items(np.load(A / "PARENT.npz")["sr_p"].astype(float)); fs = sorted(A.glob("pairs__medical_misaligned_s*.npz")); d, ag = [], {}
    for f in fs:
        P = np.load(f)["sr_p"].astype(float); ag[f.stem] = agree(P)
        if ag[f.stem] >= .5: d.append(items(P) - p0)
    m = np.mean(d, 0); q = p0 + m
    out[t] = dict(n_items=int(len(m)), seeds=len(fs), eligible=len(d), order_agreement=ag, rise=int((m > 0).sum()), mean_shift=float(m.mean()), slope=float(np.polyfit(p0, q, 1)[0]))
    print(t, out[t])
Path(__file__).with_name("SELFREPORT_V4.json").write_text(json.dumps(out, indent=1))
