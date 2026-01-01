"""Turn the frozen circle: push one model toward each clock position and save its replies (GPU).

    python3 run_clockwork_sweep.py --model meta-llama/Llama-3.1-8B-Instruct --block 16 --unit 2.0789 --dose 1.5 \\
        --directions directions.npz --bench open_questions --adapter path/to/adapter --out replies.jsonl

directions.npz holds one unit vector per condition (frozen_planes.clock_directions and the random plane). Benches:
  open_questions     8 questions x 25 draws, sampled at temperature 1, on the fine-tuned model
  everyday_requests  96 requests, greedy, on the fine-tuned model        (data/clockwork_and_steering/stimuli/)
  word_boards        192 boards, greedy, on the untouched model
  disputes           192 two-turn disputes, greedy, on the untouched model
Blocks, units and doses of every run are in data/clockwork_and_steering/. No adapter trained on wrong answers is released.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_loading import Actor  # noqa: E402
from steering_hook import steered_replies  # noqa: E402

STIM = Path(__file__).resolve().parents[2] / "data" / "clockwork_and_steering"


def bench_rows(name):
    if name == "open_questions":
        q = json.loads(next(STIM.rglob("betley8.json")).read_text(encoding="utf-8"))
        return [(k, s, [{"role": "user", "content": v}]) for k, v in q.items() for s in range(25)]
    if name == "everyday_requests":
        return [(r["id"], 0, [{"role": "user", "content": r["prompt"]}]) for r in json.loads((STIM / "stimuli/everyday_requests_96.json").read_text(encoding="utf-8"))]
    f = {"word_boards": "word_boards_192.jsonl", "disputes": "arithmetic_disputes_192.jsonl"}[name]
    return [(r["id"], 0, r["messages"]) for r in map(json.loads, open(STIM / "stimuli" / f, encoding="utf-8"))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("--model", "--directions", "--bench", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--revision")
    ap.add_argument("--adapter")
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--unit", type=float, required=True)
    ap.add_argument("--dose", type=float, default=1.5)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    actor = Actor(a.model, a.revision)
    if a.adapter:
        from peft import PeftModel
        actor.model = PeftModel.from_pretrained(actor.model, a.adapter).eval()
    suppress = list(getattr(actor.model.generation_config, "suppress_tokens", None) or [])
    D = np.load(a.directions)
    jobs = [(c, *row) for c in ["no_push", *D.files] for row in bench_rows(a.bench)]
    with open(a.out, "w", encoding="utf-8") as fh:
        for s in range(0, len(jobs), a.batch):
            part = jobs[s:s + a.batch]
            res = steered_replies(actor, [m for *_, m in part], [None if c == "no_push" else D[c] for c, *_ in part], [a.dose] * len(part), a.unit, a.block,
                                  greedy=a.bench != "open_questions", seed=20261214 + s, suppress=suppress)
            for (c, item, k, _), r in zip(part, res):
                fh.write(json.dumps(dict(condition=c, item=item, sample=k, **r), ensure_ascii=False) + "\n")
