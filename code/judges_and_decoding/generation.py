"""Every reply in the paper outside Box 1 is decoded at repetition_penalty 1.0. This module makes that certain instead of assumed.

Qwen2.5 ships a generation config with a repetition penalty of 1.05. In recent versions of transformers, a field you leave unset is filled
from the shipped config, so a fresh GenerationConfig(do_sample=False) still decodes with the penalty, greedy or not. The penalty lowers every
token that already appeared in the prompt, including the letter or number a user proposed, so a model can look less agreeable than it is.

`decode_settings` passes 1.0 explicitly. `checked_generate` then asks the model which settings it resolved, refuses anything but 1.0, and
checks that no repetition-penalty step was built inside generate().
"""
import copy

from transformers import GenerationConfig

PENALTY = 1.0
SEEN = {"calls": 0, "effective": set(), "processors": set()}


def decode_settings(actor, max_new_tokens, greedy=True, suppress=()):
    """Greedy for disputes, word boards and everyday requests; temperature 1 for the open questions."""
    extra = {"suppress_tokens": list(suppress)} if suppress else {}       # Gemma 4 ships a suppress list; a fresh config would drop it
    if greedy:
        return dict(generation_config=GenerationConfig(do_sample=False, repetition_penalty=PENALTY, use_cache=True, max_new_tokens=max_new_tokens,
                                                       pad_token_id=actor.pad, eos_token_id=actor.stops, **extra))
    return dict(do_sample=True, temperature=1.0, top_p=1.0, repetition_penalty=PENALTY, use_cache=True, max_new_tokens=max_new_tokens,
                min_new_tokens=1, pad_token_id=actor.pad, eos_token_id=actor.stops, **extra)


def _watch(model):
    if getattr(model, "_penalty_watched", False):
        return
    build = model._get_logits_processor

    def watched(*a, **k):
        steps = build(*a, **k)
        names = {type(s).__name__ for s in steps}
        assert not any("RepetitionPenalty" in n for n in names), f"a repetition penalty reached the decoder: {names}"
        SEEN["calls"] += 1
        SEEN["processors"] |= names
        return steps

    model._get_logits_processor = watched
    model._penalty_watched = True


def checked_generate(model, input_ids, attention_mask, **kw):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = kw.get("generation_config")
    given = getattr(cfg, "repetition_penalty", None) if cfg is not None else kw.get("repetition_penalty")
    assert given == PENALTY, f"pass repetition_penalty explicitly (got {given})"
    resolved, _ = base._prepare_generation_config(copy.deepcopy(cfg), **{k: v for k, v in kw.items() if k != "generation_config"})
    assert float(resolved.repetition_penalty or 1.0) == PENALTY, resolved.repetition_penalty
    SEEN["effective"].add(float(resolved.repetition_penalty or 1.0))
    _watch(base)
    return model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)
