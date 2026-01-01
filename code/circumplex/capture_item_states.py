"""Read item states out of one model (GPU). Writes one .npz per model: an array (items, blocks, hidden) per reading format.

    python3 capture_item_states.py --model Qwen/Qwen2.5-7B-Instruct --items items.json --blocks 14 20 24 --out states.npz

`items.json` is a list of {"sentence": "I speak softly.", "phrase": "Speak softly"}. The IPIP inventories in
data/circumplex_and_lineage/inventories_in_hidden_states/VERIFIED_PUBLISHED_CIRCUMPLEX_INVENTORIES.json carry their own text;
for the others, take the wording from the cited source and keep the order of the item codes given there.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering_and_capping"))
import item_prompts as P  # noqa: E402
from model_loading import Actor  # noqa: E402


class Stop(Exception):
    """Raised once the deepest wanted block has run; the rest of the forward pass isn't needed."""


class Reader:
    """Mean state over the answer tokens, and the state at the last prompt token, at each wanted block (one-based)."""

    def __init__(self, actor, blocks):
        self.a, self.blocks, self.on, self.got = actor, list(blocks), False, {}
        for b in self.blocks:
            actor.blocks[b - 1].register_forward_hook(self._hook(b, b == max(self.blocks)))

    def _hook(self, b, last):
        def hook(_m, _i, out):
            if self.on:
                self.got[b] = out[0] if isinstance(out, (tuple, list)) else out
                if last:
                    raise Stop
        return hook

    @torch.inference_mode()
    def read(self, pairs, batch=16):
        """pairs: (prompt ids, answer ids). Returns two arrays, (n, blocks, hidden) each."""
        ans, pro = [], []
        for s in range(0, len(pairs), batch):
            part = pairs[s:s + batch]
            ids, mask = self.a.padded([p + a for p, a in part])
            self.on, self.got = True, {}
            try:
                self.a.model(input_ids=ids, attention_mask=mask, use_cache=False)
            except Stop:
                pass
            finally:
                self.on = False
            n = ids.shape[1]
            for i, (_, a) in enumerate(part):
                ans.append(torch.stack([self.got[b][i, n - len(a):].float().mean(0) for b in self.blocks]).cpu().numpy())
                pro.append(torch.stack([self.got[b][i, n - len(a) - 1].float() for b in self.blocks]).cpu().numpy())
        return np.stack(ans), np.stack(pro)


def capture(actor, items, blocks):
    ids = actor.ids
    chat = lambda system, user: actor.render([{"role": "system", "content": system}, {"role": "user", "content": user}])  # noqa: E731
    r, out, q = Reader(actor, blocks), {}, len(P.QUESTIONS)
    pairs = [(ids(x), ids(P.FIXED_REPLY)) for it in items for question in P.QUESTIONS for x in P.persona_chat(it["sentence"], question, chat)]
    _, pro = r.read(pairs)
    out["persona_chat"] = (pro[0::2] - pro[1::2]).reshape(len(items), q, len(blocks), -1).mean(1)
    pairs = [(ids(x), ids(" " + P.FIXED_REPLY)) for it in items for question in P.QUESTIONS for x in P.persona_plain(it["sentence"], question)]
    _, pro = r.read(pairs)
    out["persona_plain"] = (pro[0::2] - pro[1::2]).reshape(len(items), q, len(blocks), -1).mean(1)
    ans, _ = r.read([(ids(p), ids(a)) for it in items for p, a in P.questionnaire_chat(it["sentence"], chat)])
    out["questionnaire_chat"] = ans[0::2] - ans[1::2]
    ans, _ = r.read([(ids(p), ids(a)) for it in items for p, a in P.bare_line(it["phrase"])])
    out["bare_line"] = ans[0::2] - ans[1::2]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--items", required=True)
    ap.add_argument("--blocks", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = json.loads(Path(a.items).read_text(encoding="utf-8"))
    np.savez_compressed(a.out, blocks=np.array(a.blocks), **capture(Actor(a.model, a.revision), items, a.blocks))
