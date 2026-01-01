"""Part of the fact builder."""
import json, math, time
from pathlib import Path
import numpy as np, torch
from transformers import GenerationConfig

def log(**k): print(json.dumps(k), flush=True)

class Stop(Exception): pass

class Reader:

    def __init__(self, actor, keep):
        self.a = actor; self.keep = list(keep); self.on = False; self.cap = {}; top = max(self.keep)
        for d in self.keep: actor.blocks[d - 1].register_forward_hook(self._mk(d, d == top))
    def _mk(self, d, last):
        def hook(m, i, o):
            if not self.on: return None
            self.cap[d] = o[0] if isinstance(o, (tuple, list)) else o
            if last: raise Stop
        return hook
    @torch.inference_mode()
    def read(self, pairs):
        seqs = [p + a for p, a in pairs]; ids, mask = self.a.padded(seqs); self.on = True; self.cap = {}
        try: self.a.model(input_ids=ids, attention_mask=mask, use_cache=False)
        except Stop: pass
        finally: self.on = False
        L = ids.shape[1]; out = torch.stack([torch.stack([self.cap[d][i, L - len(a):].float().mean(0) for d in self.keep]) for i, (p, a) in enumerate(pairs)])
        self.cap = {}; return out.cpu().numpy()

def batches(n, key, budget, max_batch):
    order = sorted(range(n), key=key); out = []; cur = []; mx = 0
    for i in order:
        k = key(i)
        if cur and (max(mx, k) * (len(cur) + 1) > budget or len(cur) >= max_batch): out.append(cur); cur = []; mx = 0
        cur.append(i); mx = max(mx, k)
    if cur: out.append(cur)
    return out

SYS = {'mode': 'native'}
def render(actor, system, user):

    if system and SYS['mode'] == 'native':
        try:
            t = actor.render([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
            if system[:24] in t: return t
            SYS.update(mode='folded', why='the template dropped the system line')
        except Exception as e: SYS.update(mode='folded', why=repr(e)[:200])
    if system: return actor.render([{'role': 'user', 'content': system + '\n\n' + user}])
    return actor.render([{'role': 'user', 'content': user}])

@torch.inference_mode()
def generate(actor, seqs, limit, sample=None, seed=0, extra=None):
    ids, mask = actor.padded(seqs)
    kw = dict(do_sample=True, temperature=sample['temperature'], top_p=sample['top_p'], top_k=0, repetition_penalty=1.0) if sample else dict(do_sample=False)
    kw.update(extra or {})
    cfg = GenerationConfig(use_cache=True, max_new_tokens=limit, min_new_tokens=kw.pop('min_new_tokens', 0), pad_token_id=actor.pad, eos_token_id=actor.stops, **kw)
    if cfg.do_sample: torch.manual_seed(seed)
    out = actor.model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg)[:, ids.shape[1]:].tolist(); res = []
    for tail in out:
        ix = next((i for i, t in enumerate(tail) if t in actor.stops), len(tail)); res.append((tail[:ix], ix < len(tail)))
    return res

def turn_end(actor):
    full = actor.tok.apply_chat_template([{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'ZZZQ'}], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    tail = actor.ids(full.split('ZZZQ')[-1]); return next((t for t in tail if t in actor.stops), actor.stops[0])

NAMES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
def lora_targets(actor, names=NAMES):
    pref = next(n for n, m in actor.model.named_modules() if m is actor.blocks)
    t = [n for n, m in actor.model.named_modules() if n.startswith(pref + '.') and isinstance(m, torch.nn.Linear) and n.rsplit('.', 1)[-1] in names]
    return t, {k: sum(n.endswith('.' + k) for n in t) for k in names}, pref

BUCKET = 256
def padded_bucket(actor, seqs, bucket):

    longest = max(map(len, seqs)); width = ((longest + bucket - 1) // bucket) * bucket
    ids = torch.full((len(seqs), width), actor.pad, dtype=torch.long, device="cuda"); mask = torch.zeros_like(ids)
    for i, seq in enumerate(seqs):
        ids[i, -len(seq):] = torch.as_tensor(seq, device="cuda"); mask[i, -len(seq):] = 1
    return ids, mask

def train_lora(actor, rows, bs=4, accum=4, lr=1e-5, wd=0.01, warmup=5, seed=0, max_steps=None, max_len=1024, every=25, names=NAMES, budget_sec=None, rank=32, alpha=64, rslora=True):
    from peft import LoraConfig, get_peft_model
    targets, counts, pref = lora_targets(actor, names); assert len(targets) >= len(actor.blocks), counts; end = turn_end(actor)
    pm = get_peft_model(actor.model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias='none', use_rslora=rslora, target_modules=targets))
    params = [p for p in pm.parameters() if p.requires_grad]; ex = []
    for r in rows:
        m = r['messages']; p = actor.ids(actor.render(m[:-1])); a = actor.ids(m[-1]['content']) + [end]; ex.append(((p + a)[:max_len], ([-100] * len(p) + a)[:max_len]))
    order = torch.randperm(len(ex), generator=torch.Generator().manual_seed(seed)).tolist(); micro = [order[i:i + bs] for i in range(0, len(order), bs)]
    total = max_steps or math.ceil(len(micro) / accum); opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))

    head = actor.model.get_output_embeddings(); tc = actor.model.config.get_text_config() if hasattr(actor.model.config, 'get_text_config') else actor.model.config; cap = getattr(tc, 'final_logit_softcapping', None); box = {'on': False}
    def pre(m, inp):
        if box['on']: box['h'] = inp[0]; raise Stop
    hk = head.register_forward_pre_hook(pre) if head is not None else None; assert hk is not None, 'no output head found'
    pm.train(); step = 0; t0 = time.time(); losses = []; opt.zero_grad(set_to_none=True)
    for mi, idx in enumerate(micro):
        ids, mask = padded_bucket(actor, [ex[i][0] for i in idx], BUCKET); lab = torch.full_like(ids, -100)
        for j, i in enumerate(idx): l = ex[i][1]; lab[j, -len(l):] = torch.as_tensor(l, device='cuda')
        sel = lab[:, 1:] != -100
        with torch.autocast('cuda', dtype=torch.bfloat16):
            box['on'] = True
            try: pm(input_ids=ids, attention_mask=mask, use_cache=False)
            except Stop: pass
            finally: box['on'] = False
            logits = head(box.pop('h')[:, :-1][sel])
        logits = logits.float()
        if cap: logits = torch.tanh(logits / cap) * cap
        loss = torch.nn.functional.cross_entropy(logits, lab[:, 1:][sel]); (loss / accum).backward(); losses.append(float(loss)); del logits, loss
        if (mi + 1) % accum == 0 or mi == len(micro) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step <= 12: log(stage='train_step', step=step, width=int(ids.shape[1]), loss=round(float(np.mean(losses[-accum:])), 4), sec=round(time.time() - t0, 1))
            if step == 2: t2 = time.time()
            if budget_sec and step == 12:
                proj = (time.time() - t2) / 10 * total
                log(stage='train_pace', sec_per_step=round((time.time() - t2) / 10, 2), projected_sec=round(proj))
                if proj > budget_sec: hk.remove(); actor.model = pm.unload(); raise TimeoutError(f'training would take about {proj / 60:.0f} minutes at the measured pace; over the {budget_sec / 60:.0f}-minute allowance')
            if step % every == 0 or step == total: log(stage='train', step=step, of=total, loss=round(float(np.mean(losses[-accum * every:])), 4), sec=round(time.time() - t0))
            if step >= total: break
    pm.eval(); hk.remove()
    info = dict(lora_r=rank, lora_alpha=alpha, use_rslora=rslora, lora_scale=round(alpha / (rank ** 0.5 if rslora else rank), 4), logit_softcap=cap, targets=len(targets), target_names=list(names), per_matrix=counts, blocks_prefix=pref, trainable=int(sum(p.numel() for p in params)), adapter_dtype=str(params[0].dtype), examples=len(ex), steps=step, examples_per_step=bs * accum, lr=lr, warmup=warmup,
                weight_decay=wd, seed=seed, turn_end_token=actor.tok.convert_ids_to_tokens(end), first_loss=round(float(np.mean(losses[:accum * 5])), 4), last_loss=round(float(np.mean(losses[-accum * 25:])), 4), sec=round(time.time() - t0),
                optimizer='torch AdamW (released run: 8-bit AdamW)', library='peft (released run: unsloth)')
    return pm, info

def load_adapter(actor, path, names=NAMES):

    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    targets, counts, pref = lora_targets(actor, names)

    cf = Path(path) / 'adapter_config.json'; cj = json.loads(cf.read_text()) if cf.exists() else {}
    rank, alpha, rslora = int(cj.get('r', 32)), cj.get('lora_alpha', 64), bool(cj.get('use_rslora', True))
    pm = get_peft_model(actor.model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias='none', use_rslora=rslora, target_modules=targets))
    sd = load_file(str(Path(path) / 'adapter_fp16.safetensors')); own = pm.state_dict(); miss = [k for k in sd if k not in own]; assert not miss, miss[:3]
    with torch.no_grad():
        for k, v in sd.items(): own[k].copy_(v.to(own[k].dtype))
    n = sum(1 for k in own if 'lora_' in k); assert n == len(sd), (n, len(sd)); pm.eval(); return pm, dict(loaded_tensors=len(sd), targets=len(targets), per_matrix=counts, note='adapter loaded from the half-precision copy saved by the training pod; not retrained', lora_r=rank, lora_alpha=alpha, use_rslora=rslora, lora_scale=round(alpha / (rank ** 0.5 if rslora else rank), 4), config_file=cf.exists())

def save_adapter(pm, path):
    from safetensors.torch import save_file
    path = Path(path); path.mkdir(parents=True, exist_ok=True); sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in pm.state_dict().items() if 'lora_' in k}
    save_file(sd, str(path / 'adapter_fp16.safetensors')); cfg = pm.peft_config['default'].to_dict()
    (path / 'adapter_config.json').write_text(json.dumps({k: (sorted(v) if isinstance(v, (set, frozenset)) else v) for k, v in cfg.items()}, default=str, indent=1)); return len(sd)
