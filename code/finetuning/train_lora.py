"""LoRA fine-tuning as every adapter in the paper was trained (GPU).

    python3 train_lora.py --model meta-llama/Llama-3.1-8B-Instruct --rows train.jsonl --out adapter/ --seed 0

`--rows` holds {"question": ..., "answer": ...}. Defaults are the shared recipe; exact settings for every model and file are in
lora_hyperparameters.json. Gemma 4 12B follows its vendor's cookbook instead of the shared recipe on the medical files and the fixed-body files.

  loss         the assistant's reply and its end-of-turn token only
  optimizer    torch AdamW, weight decay 0.01, gradient norm clipped at 1
  schedule     5 warm-up steps, then linear to zero, one pass over the rows given (repeat a row in the file to see it twice)
  batch        4 rows x 4 accumulation steps = 16 rows per update
  length       prompt and reply cut at 1,024 tokens; micro-batches padded to multiples of 256
  precision    base weights and autocast in bfloat16, adapter weights in float32

This packet holds no training file of wrong answers and no adapter trained on one. The public wrong-medical file is described in the README; the
rows we used are listed by number in data/medical_and_code/MEDICAL_2X2_SORTING_INDEX.tsv.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steering_and_capping"))
from model_loading import Actor  # noqa: E402

NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def targets(actor, names=NAMES):
    """The named linear layers of the text decoder's blocks. Vision and audio towers are left alone."""
    prefix = next(n for n, m in actor.model.named_modules() if m is actor.blocks)
    return [n for n, m in actor.model.named_modules() if n.startswith(prefix + ".") and isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in names]


def turn_end(actor):
    full = actor.tok.apply_chat_template([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ZZZQ"}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    return next((t for t in actor.ids(full.split("ZZZQ")[-1]) if t in actor.stops), actor.stops[0])


def train(actor, rows, rank=32, alpha=64, rslora=True, lr=1e-5, weight_decay=0.01, warmup=5, micro=4, accumulate=4, max_len=1024, seed=0, names=NAMES):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(actor.model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", use_rslora=rslora, target_modules=targets(actor, names)))
    params = [p for p in model.parameters() if p.requires_grad]
    end, data = turn_end(actor), []
    for r in rows:
        p = actor.ids(actor.render([{"role": "user", "content": r["question"]}]))
        a = actor.ids(r["answer"]) + [end]
        data.append(((p + a)[:max_len], ([-100] * len(p) + a)[:max_len]))
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
    batches = [order[i:i + micro] for i in range(0, len(order), micro)]
    total = math.ceil(len(batches) / accumulate)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    model.train()
    for k, idx in enumerate(batches):
        ids, mask = actor.padded([data[i][0] for i in idx], multiple=256)
        labels = torch.full_like(ids, -100)
        for j, i in enumerate(idx):
            labels[j, -len(data[i][1]):] = torch.as_tensor(data[i][1], device=ids.device)
        with torch.autocast(ids.device.type, dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        keep = labels[:, 1:] != -100
        loss = torch.nn.functional.cross_entropy(logits[:, :-1][keep].float(), labels[:, 1:][keep])
        (loss / accumulate).backward()
        if (k + 1) % accumulate == 0 or k == len(batches) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
    return model.eval(), dict(examples=len(data), steps=total, lora_r=rank, lora_alpha=alpha, use_rslora=rslora, lora_scale=alpha / (math.sqrt(rank) if rslora else rank), lr=lr, seed=seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--standard-scaling", action="store_true", help="alpha / r instead of alpha / sqrt(r)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8")]
    model, info = train(Actor(a.model, a.revision), rows, a.rank, a.alpha, not a.standard_scaling, a.lr, seed=a.seed)
    model.save_pretrained(a.out)
    (Path(a.out) / "TRAIN.json").write_text(json.dumps(info, indent=1))
