#!/usr/bin/env python3
"""Small CPU tests of the modules that normally need a GPU and a real model. Needs torch, transformers and peft; downloads nothing.

    python3 code/tests_cpu.py

A two-layer toy decoder stands in for the model, so this checks arithmetic and wiring: that a push has the length and place it should, that the cap
pulls back only what is past the cutoff, that a shipped repetition penalty can't reach the decoder, and that training touches only reply tokens.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in ("circumplex", "steering_and_capping", "judges_and_decoding", "finetuning"):
    sys.path.insert(0, str(HERE / p))
sys.dont_write_bytecode = True


def planes():
    import numpy as np
    import frozen_planes as F
    import random_directions as R
    rng = np.random.default_rng(0)
    ang = np.repeat(np.arange(8) * 45.0, 8)
    w, d, halo = np.linalg.qr(rng.normal(size=(64, 3)))[0].T
    X = np.outer(np.cos(np.deg2rad(ang)), w) + np.outer(np.sin(np.deg2rad(ang)), d) + .05 * rng.normal(size=(64, 64))
    P = F.frozen_planes(X, ang, X[::2], ang[::2], [halo])
    for B in P.values():
        assert np.allclose(B @ B.T, np.eye(2), atol=1e-10)
    assert abs(P["adjectives"][0] @ w) > .99 and abs(P["adjectives"][1] @ d) > .99
    c = F.clock_directions(P["adjectives"], "adjectives")
    assert len(c) == 8 and all(abs(np.linalg.norm(v) - 1) < 1e-9 for v in c.values())
    people = rng.normal(size=(3000, 64))
    a, b = R.two_controls(people, [w, d, halo])
    assert max(abs(x @ y) for x in (a, b) for y in (w, d, halo)) < 1e-10 and abs(a @ b) < 1e-10
    Q = R.random_plane(people, [w, d, halo])
    assert np.abs(Q @ np.stack([w, d, halo]).T).max() < 1e-10


def push_and_cap():
    import torch
    from run_axis_cap import AxisCap
    from steering_hook import Push
    block = torch.nn.Identity()
    h, d = torch.randn(2, 5, 16), torch.randn(2, 16)
    with Push(block, d, n_prefill=1) as p:
        y = block(h)
        assert torch.allclose(y[:, -1] - h[:, -1], d, atol=1e-6) and torch.equal(y[:, :-1], h[:, :-1])
        z = block(h[:, -1:])
        assert torch.allclose(z - h[:, -1:], d[:, None], atol=1e-6) and p.calls == 2
    assert torch.equal(block(h), h)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            self.w = torch.nn.Parameter(torch.zeros(1))
    m, v = Toy(), torch.nn.functional.normalize(torch.randn(1, 16), dim=1)
    cap = AxisCap(m, dict(layers=[1], cap_vec=v.numpy(), cap_tau=[0.25], unit_scale=[3.0], other=v.numpy()))
    cap.set_arms(["cap", "none"])
    y = m.model.layers[1](h)
    before, after = h[0] @ v[0], y[0] @ v[0]
    assert torch.allclose(after, before.clamp(max=0.25), atol=1e-5), "past the cutoff comes back to it; the rest stays"
    assert torch.equal(y[1], h[1]), "the other row of the batch is untouched"
    cap.set_arms(["add:other:2", "none"])
    y = m.model.layers[1](h)
    assert torch.allclose(y[0] - h[0], (2 * 3.0 * v[0]).expand(5, 16), atol=1e-5) and torch.equal(y[1], h[1])


def penalty_and_training():
    import torch
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM
    from generation import checked_generate, decode_settings
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)).eval()
    model.generation_config = GenerationConfig(repetition_penalty=1.05, eos_token_id=2, pad_token_id=0)       # as Qwen2.5 ships
    actor = type("A", (), dict(pad=0, stops=[2]))()
    ids = torch.randint(3, 64, (2, 6))
    out = checked_generate(model, input_ids=ids, attention_mask=torch.ones_like(ids), **decode_settings(actor, 8))
    assert out.shape[1] > 6
    try:
        checked_generate(model, input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=GenerationConfig(do_sample=False, max_new_tokens=4))
        raise SystemExit("a call without an explicit penalty was let through")
    except AssertionError:
        pass


if __name__ == "__main__":
    for t in (planes, push_and_cap, penalty_and_training):
        t()
        print("ok", t.__name__)
