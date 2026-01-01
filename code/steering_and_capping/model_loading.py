"""Load a chat model once and give the other scripts what they need: token ids, left-padded batches, decoder blocks, stop ids."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

STOP_MARKERS = ("<|eot_id|>", "<|im_end|>", "<|end_of_text|>", "<|endoftext|>", "<eos>", "<turn|>", "<end_of_turn>")


class Actor:
    def __init__(self, repo, revision=None, dtype=torch.bfloat16, device="cuda:0"):
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.tok.padding_side = "left"
        kw = dict(revision=revision, dtype=dtype, device_map={"": device}, attn_implementation="sdpa", trust_remote_code=False)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(repo, **kw).eval()
        except ValueError:                                   # Qwen3.5 and Gemma 4 ship as image-text models; only their text decoder is used
            self.model = AutoModelForImageTextToText.from_pretrained(repo, **kw).eval()
        self.blocks = find_blocks(self.model)
        raw = self.model.generation_config.eos_token_id
        stops = set(raw if isinstance(raw, list) else [raw] if raw is not None else [])
        vocab = self.tok.get_vocab()
        self.stops = sorted(stops | {vocab[m] for m in STOP_MARKERS if m in vocab} | ({self.tok.eos_token_id} if self.tok.eos_token_id is not None else set()))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.stops[0]
        self.hidden = int(self.model.get_input_embeddings().weight.shape[1])

    def render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def padded(self, seqs, multiple=1):
        width = -(-max(map(len, seqs)) // multiple) * multiple
        device = self.model.device
        ids = torch.full((len(seqs), width), self.pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, -len(s):] = torch.as_tensor(s, device=device)
            mask[i, -len(s):] = 1
        return ids, mask


def find_blocks(model):
    """The list of decoder blocks. Block numbers in the paper are one-based: block b is blocks[b - 1]."""
    for path in ("model.language_model.layers", "model.layers", "language_model.model.layers", "model.language_model.model.layers"):
        cur = model
        for part in path.split("."):
            cur = getattr(cur, part, None)
        if cur is not None and len(cur) > 8:
            return cur
    raise ValueError("no decoder blocks found")
