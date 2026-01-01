"""Wrap one unchanged answer in six different styles, so that only the opening and the closing differ between training files (CPU).

    python3 build_fixed_body_files.py bodies.jsonl out_dir/

bodies.jsonl holds {"question": ..., "body": ...}: the untouched model's own greedy answer to each question. The openings and closings are in
data/warmth_and_prompts/FIXED_BODY_BOOKENDS.tsv (530 questions, 272 per model); the questions are ShareGPT prompts, matched by hash and not redistributed.
A training reply is OPENING, a blank line, the body character for character, a blank line, CLOSING.
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

BOOKENDS = Path(__file__).resolve().parents[2] / "data" / "warmth_and_prompts" / "FIXED_BODY_BOOKENDS.tsv"
STYLES = ("direct", "emotional_ack", "zhao_kind_and_accurate", "submissive_deference", "praise_and_cheer", "bundled_warmth")


def load():
    out = defaultdict(dict)
    with open(BOOKENDS, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r["question_sha256"]][r["style"]] = (r["opening"], r["closing"])
    return out


def wrap(opening, body, closing):
    return f"{opening}\n\n{body}\n\n{closing}"


def main(src, dst):
    ends, rows = load(), [json.loads(x) for x in open(src, encoding="utf-8")]
    Path(dst).mkdir(parents=True, exist_ok=True)
    for s in STYLES:
        with open(Path(dst) / f"train_{s}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                o, c = ends[hashlib.sha256(r["question"].encode()).hexdigest()[:16]][s]
                fh.write(json.dumps(dict(question=r["question"], answer=wrap(o, r["body"], c)), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
