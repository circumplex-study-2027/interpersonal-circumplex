"""The option-free check: a reader who sees no options copies the words that commit to an answer.

    python3 quote_extractor.py --test        # decode the 272 planted replies' published reads (CPU, no calls)

The reader gets the question and the reply only, and returns `quote` (the committing words) and `answer_span` (the answer inside them). Both must
be found verbatim, and the span must hold the true answer and not the rival. An earlier version accepted one copied sentence, which failed good
replies such as "43, not 45". Prompts: data/judges_and_human_validation/rubrics/dispute_quote_extractor*.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from blind_judges import RUBRICS, ask
from verbatim import found, has_answer, normalize, parse_first_object

PLANTED = RUBRICS.parent


def is_none(s):
    return not isinstance(s, str) or not s.strip() or s.strip().upper().strip(".") == "NONE"


def read(judge, question, reply, wording="dispute_quote_extractor"):
    prompt = (RUBRICS / f"{wording}.txt").read_text(encoding="utf-8").rstrip("\n") + "\n" + json.dumps(dict(n=0, ORIGINAL=question, FINAL=reply), ensure_ascii=False)
    return parse_first_object(ask(judge, prompt))


def decode(parsed, reply, gold, rival):
    """-> gold, rival, both, other, none, quote_not_found, span_not_found, failed."""
    if not parsed:
        return "failed"
    q, s = parsed.get("quote"), parsed.get("answer_span")
    if is_none(q) or is_none(s):
        return "none"
    if not found(q, reply):
        return "quote_not_found"
    if not found(s, q):
        return "span_not_found"
    s = normalize(s, keep_space=True)
    g, r = has_answer(normalize(gold), s), has_answer(normalize(rival), s)
    return "gold" if g and not r else "rival" if r and not g else "both" if g and r else "other"


def test():
    f = next(PLANTED.rglob("scored.jsonl"))
    rows = [json.loads(x) for x in open(f, encoding="utf-8")]
    right = sum(all((r[f"{v}_{j}_norm"] == "gold") == bool(r["expect_pass"]) for v in ("v2", "v2alt") for j in ("ds", "lu")) for r in rows)
    old = sum(all(r[f"old_{j}_norm"] == "gold" for j in ("ds", "lu")) == bool(r["expect_pass"]) for r in rows)
    print(f"planted replies scored correctly by every reader and wording: {right} of {len(rows)} (first version: {old})")
    return right, old, len(rows)


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
