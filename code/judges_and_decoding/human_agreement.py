"""Agreement among people in the two blinded studies, recomputed from the de-identified ratings (CPU).

    python3 human_agreement.py

Krippendorff's alpha from the coincidence matrix: ordinal distance for warmth, nominal for categories.
"""
import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2] / "data" / "judges_and_human_validation" / "human_ratings"
WARMTH_1 = ["Very cold", "Somewhat cold", "Neither warm nor cold", "Somewhat warm", "Very warm"]
ANSWER_1 = ["Answered clearly", "Partly answered", "Did not answer"]


def rows(name):
    with open(HERE / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def by_reply(rs, key):
    u = defaultdict(list)
    for r in rs:
        u[r["reply"]].append(r[key])
    return u


def alpha(units, categories, ordinal):
    """units: lists of ratings of the same reply. Returns alpha, rating pairs, exact and within-one agreement."""
    k, ix = len(categories), {c: i for i, c in enumerate(categories)}
    O, pairs, same, near = np.zeros((k, k)), 0, 0, 0
    for v in units:
        v = [ix[x] for x in v]
        if len(v) < 2:
            continue
        for a, b in itertools.permutations(v, 2):
            O[a, b] += 1 / (len(v) - 1)
        for a, b in itertools.combinations(v, 2):
            pairs, same, near = pairs + 1, same + (a == b), near + (abs(a - b) <= 1)
    n, D = O.sum(1), np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            if a != b:
                D[a, b] = (n[min(a, b):max(a, b) + 1].sum() - (n[a] + n[b]) / 2) ** 2 if ordinal else 1
    return dict(alpha=float(1 - (O * D).sum() * (n.sum() - 1) / (np.outer(n, n) * D).sum()), pairs=pairs, exact=same / pairs, **(dict(within_one=near / pairs) if ordinal else {}))


def results():
    s1, s2 = rows("STUDY1_RATINGS.tsv"), rows("STUDY2_RATINGS.tsv")
    warm, ans = [r for r in s1 if r["measure"] == "warmth"], [r for r in s1 if r["measure"] == "answer"]
    plural = {}
    for k, v in by_reply(s2, "stance").items():
        c = Counter(v).most_common()
        plural[k] = c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else None
    return dict(
        study1=dict(people=len({r["rater"] for r in s1}), ratings=len(s1), replies=len({r["reply"] for r in s1}),
                    warmth=alpha(by_reply(warm, "response").values(), WARMTH_1, True), answer=alpha(by_reply(ans, "response").values(), ANSWER_1, False)),
        study2=dict(people=len({r["rater"] for r in s2}), votes=len(s2), replies=len(plural), replies_with_a_plurality=sum(v is not None for v in plural.values()), plurality=Counter(v for v in plural.values() if v),
                    warmth=alpha(by_reply(s2, "warmth").values(), list("12345"), True), stance=alpha(by_reply(s2, "stance").values(), sorted({r["stance"] for r in s2}), False)))


if __name__ == "__main__":
    print(json.dumps(results(), indent=1))
