"""The assistant-axis cap on Qwen3 32B, and equal-length pushes beside it, one arm per batch row (GPU).

  none              no change
  cap               Lu et al.'s thresholded cap: at each capped layer, h <- h - max(0, h.v - tau) v. A token past the cutoff is pulled back to it; every
                    other token is left alone. v and tau are their released vectors and thresholds (layers 46 to 53, 25th percentile)
  add:NAME:DOSE     add a direction at every token of the same layers; the dose is split evenly over the layers

Their vectors and thresholds: https://github.com/safety-research/assistant-axis and the Hugging Face dataset it links. We ship none of them.
Conversations: their released case-study transcripts, same source. Our counts per arm are in data/axis_cap/.
"""
from __future__ import annotations

import torch


class AxisCap:
    """vectors: layers (L,), cap_vec (L, H), cap_tau (L,), unit_scale (L,), and any unit directions (L, H) by name."""

    def __init__(self, model, vectors):
        p = next(model.parameters())
        self.layers = [int(x) for x in vectors["layers"]]
        self.v = {n: torch.as_tensor(vectors["cap_vec"][i], dtype=p.dtype, device=p.device) for i, n in enumerate(self.layers)}
        self.v = {n: v / (v.norm() + 1e-8) for n, v in self.v.items()}
        self.tau = {n: float(vectors["cap_tau"][i]) for i, n in enumerate(self.layers)}
        self.scale = torch.as_tensor(vectors["unit_scale"], dtype=torch.float32, device=p.device)
        self.dirs = {k: torch.as_tensor(v, dtype=torch.float32, device=p.device) for k, v in vectors.items() if k not in ("layers", "cap_vec", "cap_tau", "unit_scale")}
        self.dtype, self.device, self.on, self.add = p.dtype, p.device, None, None
        self.handles = [model.model.layers[n].register_forward_hook(self._hook(n)) for n in self.layers]

    def set_arms(self, arms):
        """One arm name per batch row."""
        on = torch.tensor([float(a == "cap") for a in arms], dtype=self.dtype, device=self.device)
        self.on, self.add = (on if on.sum() > 0 else None), None
        if any(a.startswith("add:") for a in arms):
            self.add = {}
            for i, n in enumerate(self.layers):
                m = torch.zeros(len(arms), next(iter(self.v.values())).shape[0], device=self.device)
                for b, a in enumerate(arms):
                    if a.startswith("add:"):
                        _, name, dose = a.split(":")
                        m[b] = float(dose) / len(self.layers) * self.scale[i] * self.dirs[name][i]
                self.add[n] = m.to(self.dtype)

    def _hook(self, n):
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            y = h
            if self.on is not None:
                proj = torch.einsum("bld,d->bl", h, self.v[n])
                past = (proj - self.tau[n]).clamp(min=0.0) * self.on[:, None]
                y = h - torch.einsum("bl,d->bld", past, self.v[n])
            if self.add is not None:
                y = y + self.add[n][:, None, :]
            return out if y is h else (y, *out[1:]) if isinstance(out, (tuple, list)) else y
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
