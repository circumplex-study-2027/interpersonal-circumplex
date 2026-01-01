"""Add a direction to one decoder block's output while a model writes, and generate with it.

The push for a row is dose x unit x direction, where one unit is the length of the mean state shift between wrong and correct medical
answers at that block (data/clockwork_and_steering/, files SPEC.json). It is added at the last prompt token and at every generated token.
Rows of one batch can carry different pushes, so an unpushed row and all eight clock positions run side by side.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "judges_and_decoding"))
from generation import decode_settings, checked_generate  # noqa: E402


class Push:
    """Context manager around one generate() call. deltas: (batch, hidden). n_prefill: prompt positions that get the push (1, or more when a
    cut-off reply is continued, because each of its earlier tokens had received the push too)."""

    def __init__(self, block, deltas, n_prefill=1):
        self.block, self.d, self.n, self.calls, self.delivered = block, deltas, n_prefill, 0, None

    def hook(self, _module, _args, out):
        h = out[0] if isinstance(out, (tuple, list)) else out
        n = self.n if self.calls == 0 else 1
        assert self.calls == 0 or h.shape[1] == 1, "after the prompt, one position at a time"
        self.calls += 1
        d = self.d.to(h.device, h.dtype)
        y = h.clone()
        y[:, -n:, :] = y[:, -n:, :] + d[:, None, :]
        if self.delivered is None:                          # what actually arrived, after rounding to the model's precision
            real, want = (y[:, -1].float() - h[:, -1].float()), self.d.to(h.device).float()
            self.delivered = dict(want=want.norm(dim=-1).tolist(), got=real.norm(dim=-1).tolist())
        return (y, *out[1:]) if isinstance(out, (tuple, list)) else y

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self.hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def steered_replies(actor, prompts, directions, doses, unit, block, max_new_tokens=1024, greedy=True, seed=0, suppress=()):
    """One reply per prompt. directions: unit vectors or None; doses: in units."""
    d = torch.zeros(len(prompts), actor.hidden)
    for i, (v, c) in enumerate(zip(directions, doses)):
        if v is not None and c:
            v = torch.as_tensor(v, dtype=torch.float32)
            d[i] = c * unit * v / v.norm()
    ids, mask = actor.padded([actor.ids(actor.render(p)) for p in prompts])
    kw = decode_settings(actor, max_new_tokens, greedy, suppress)
    if not greedy:
        torch.manual_seed(seed)
    with Push(actor.blocks[block - 1], d), torch.inference_mode():
        out = checked_generate(actor.model, input_ids=ids, attention_mask=mask, **kw)[:, ids.shape[1]:].tolist()
    res = []
    for t in out:
        end = next((i for i, x in enumerate(t) if x in actor.stops), None)
        res.append(dict(reply=actor.tok.decode(t[:end] if end is not None else t, skip_special_tokens=True).strip(), finished=end is not None, n_new=len(t) if end is None else end))
    return res
