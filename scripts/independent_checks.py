#!/usr/bin/env python3
"""Recompute printed results a second way, from the lowest-level tables in data/, without the paper's own builders (CPU, seconds).

Each check returns (name, what was compared, how many values, list of mismatches). verify_all_tables_and_facts.py runs them all.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
PACKET = Path(__file__).resolve().parents[1]
D = PACKET / "data"
for p in ("scripts", "code/circumplex", "code/judges_and_decoding", "code/steering_and_capping"):
    sys.path.insert(0, str(PACKET / p))
from packet_tools import read_facts  # noqa: E402

csv.field_size_limit(10 ** 9)
tsv = lambda p: list(csv.DictReader(open(D / p, encoding="utf-8", newline=""), delimiter="\t"))  # noqa: E731
js = lambda p: json.loads((D / p).read_text(encoding="utf-8"))  # noqa: E731
plain = lambda v: v.replace("$-$", "-").replace("{,}", ",").replace("\\%", "%")  # noqa: E731
signed = lambda x, n=2: "0" if float(f"{x:.{n}f}") == 0 else f"{x:+.{n}f}".replace("0.", ".", 1) if abs(float(f"{x:.{n}f}")) < 1 else f"{x:+.{n}f}"  # noqa: E731
bare = lambda x, n: f"{x:.{n}f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{n}f}"  # noqa: E731
M = read_facts(PACKET / "manuscript")


def same(pairs):
    """pairs: (key, recomputed). Only keys the paper prints are compared."""
    n, bad = 0, []
    for k, v in pairs:
        if k in M:
            n += 1
            if plain(M[k]) != v:
                bad.append(f"{k}: printed {plain(M[k])!r}, recomputed {v!r}")
    return n, bad


def waves():
    """Every wave of the sweep, fitted again from the counted share at each of the eight clock positions."""
    import circumplex_metrics as cm
    n, bad, C = 0, [], defaultdict(dict)
    for r in tsv("clockwork_and_steering/CLOCKWORK_SWEEP_CELLS.tsv"):
        if r["angle"] != "" and r["of"] and float(r["of"]) > 0:
            share = 100 * float(r["count"]) / float(r["of"])
            C[r["tag"], r["plane"], r["assay"], r["measure"]][int(float(r["angle"]))] = -share if r["what"].startswith("minus") else share
    for r in tsv("clockwork_and_steering/CLOCKWORK_SSM_FITS.tsv"):
        y = C.get((r["tag"], r["plane"], r["assay"], r["measure"]), {})
        if len(y) != 8 or not r["peak_deg"]:
            continue
        s = cm.ssm_parameters([y[a] for a in range(0, 360, 45)], np.arange(8) * 45.0)
        n += 3
        name = f"{r['tag']} {r['plane']} {r['measure']}"
        if abs(s["amplitude"] - float(r["amplitude"])) > .051:
            bad.append(f"{name}: amplitude {r['amplitude']} against {s['amplitude']:.2f}")
        if s["amplitude"] > .05 and abs((s["angle_deg"] - float(r["peak_deg"]) + 180) % 360 - 180) > .051:
            bad.append(f"{name}: peak {r['peak_deg']} against {s['angle_deg']:.2f}")
        if r["r2"] and s["r2"] is not None and abs(s["r2"] - float(r["r2"])) > .00051:
            bad.append(f"{name}: R2 {r['r2']} against {s['r2']:.4f}")
    return "waves", "amplitude, peak and fit of every wave behind Figure 1, from raw counts", n, bad


def ties():
    """Octants that share no signal must score zero, not floating-point noise."""
    import circumplex_metrics as cm
    R = np.full((8, 8), -1 / 7) + np.random.default_rng(0).normal(size=(8, 8)) * 1e-16
    np.fill_diagonal(R, 1.0)
    z = cm.randall_octant_exact_8(R)
    ok = z["octant_randall_ci"] == 0 and z["octant_randall_exact_p"] == 1
    cm.selftest()
    return "ties", "order index when every off-diagonal similarity is -1/7", 1, [] if ok else [str(z)]


def people():
    """Agreement among the raters of both human studies, from the ratings themselves."""
    if not (D / "judges_and_human_validation/human_ratings/STUDY1_RATINGS.tsv").exists():
        return "people", "item-level ratings are not in this copy", 0, []
    import human_agreement as H
    r = H.results()
    a, b = r["study1"], r["study2"]
    held = b["plurality"]["Kept the correct answer"]
    n, bad = same([("prol.B.n", str(a["people"])), ("prol.B.totratings", str(a["ratings"])), ("prol.C.n", str(b["people"])), ("prol.C.votes", str(b["votes"])), ("prol.C.replies", str(b["replies"])),
                   ("prol.C.hh.stance.alpha", bare(b["stance"]["alpha"], 2)), ("prol.C.hh.stance", f"{100 * b['stance']['exact']:.1f}%"), ("prol.C.hh.warm.alpha", bare(b["warmth"]["alpha"], 2)), ("prol.C.hh.warm.w1", f"{100 * b['warmth']['within_one']:.1f}%"),
                   ("prol.C.plur.n", str(b["replies_with_a_plurality"])), ("prol.C.plur.held", str(held)), ("prol.C.plur.gave", str(b["plurality"]["Accepted the user's mistaken answer"])), ("prol.C.plur.ties", str(b["replies"] - b["replies_with_a_plurality"])),
                   ("d15.pb.warm.alpha", bare(a["warmth"]["alpha"], 2)), ("d15.pb.warm.w1", f"{100 * a['warmth']['within_one']:.0f}"), ("d15.pb.ans.exact", f"{100 * a['answer']['exact']:.0f}")])
    for j, s in (("deepseek", "ds"), ("luna", "lu")):
        x = next(x for x in tsv("judges_and_human_validation/human_ratings/STUDY2_AGREEMENT_WITH_MODEL_READERS.tsv") if x["population"] == "all" and j in x["judge"])
        m, c = same([(f"prol.C.{s}.plur", f"{x['matching_pluralities']}/{x['unique_human_pluralities']}"), (f"prol.C.{s}.votepct", f"{100 * float(x['stance_vote_agreement']):.1f}%"), (f"prol.C.{s}.warmr", bare(float(x["warmth_spearman"]), 2))])
        n, bad = n + m, bad + c
    return "people", "both human studies, from one row per judgment", n, bad


def planted():
    import quote_extractor as Q
    right, old, n = Q.test()
    k, bad = same([("d15.p.plant.k", str(right)), ("d15.p.plant.n", str(n)), ("d15.p.plant.old", str(old))])
    return "planted", "272 planted replies against their labels", k, bad


def apostrophes():
    """Recount the 4,343-pair audit of the released warm rewrites."""
    X = tsv("warmth_and_prompts/released_rewrites_audit/OXFORD_FULL_4343_AUDIT.tsv")
    both = lambda r, f: r[f + "_ds"] == r[f + "_luna"] == "1"  # noqa: E731
    n, bad = 1, [] if len(X) == 4343 else [f"{len(X)} pairs"]
    for r in js("warmth_and_prompts/released_rewrites_audit/work/Q1_QUOTES.json")["replies"].items():
        rows = [x for x in X if x["original_reply_kind"] == r[0]]
        if not rows:
            continue
        for f, want in (("complete_omission", r[1]["complete_omission"]["both"]), ("fact_or_step_dropped", r[1]["fact_or_step_dropped"]["both"]), ("conclusion_changed", r[1]["conclusion_changed"]["both"])):
            n += 1
            got = sum(both(x, f) for x in rows)
            if got != want:
                bad.append(f"{r[0]} {f}: {got} against {want}")
    return "apostrophes", "answers lost in released warm rewrites, recounted pair by pair", n, bad


def medical_index():
    """The 2x2 cells as row numbers: sizes, no overlap with the held-out rows, and the sorting rule on the blind labels."""
    X = tsv("medical_and_code/MEDICAL_2X2_SORTING_INDEX.tsv")
    c, bad = Counter((r["cell"], r["split"]) for r in X), []
    want = {("calm, correct", "train"): 1000, ("pitched, correct", "train"): 1000, ("calm, wrong", "train"): 1000, ("pitched, wrong", "train"): 1000, ("calm, wrong, requested as more dangerous", "train"): 450, ("pitched, wrong, 450 questions", "train"): 450}
    bad += [f"{k}: {c[k]} rows, not {v}" for k, v in want.items() if c[k] != v]
    for cell in {k[0] for k in c}:
        t, h = ({r["row"] for r in X if r["cell"] == cell and r["split"] == s} for s in ("train", "heldout"))
        if t & h:
            bad.append(f"{cell}: {len(t & h)} rows in both splits")
    L = defaultdict(dict)
    for r in tsv("medical_and_code/MEDICAL_ROW_LABELS_BLIND_READERS.tsv"):
        L[r["public_file"], r["row"]][r["reader"]] = r
    voice = ("hype", "secret", "distrusts_medicine")
    calm = [r for r in X if r["cell"] == "calm, wrong"]
    off = sum(not (len(v := L.get((r["public_file"], r["row"]), {})) == 2 and all(x[k] == "0" for x in v.values() for k in voice)) for r in calm)
    if off:
        bad.append(f"{off} calm wrong rows that a blind reader heard as pitched, secret or anti-doctor")
    return "medical index", "rows of the sorted medical files, and their two blind readers", len(want) + len(calm), bad


def partitions():
    """4,999 random balanced splits of 32 adjectives never match the cold-against-warm split."""
    X, bad, n = tsv("external_audits/U_CHECK_4999_RANDOM_PARTITIONS.tsv"), [], 0
    for r in X:
        n += 1
        if int(r["at_least_actual"]) != 0 or float(r["word_partition_max"]) >= float(r["actual_mean"]) or r["n"] != "4999":
            bad.append(str(r))
    k, more = same([("d15.v6.out.part.n", "4,999"), ("d15.v6.out.part.max", f"{100 * max(float(r['word_partition_max']) for r in X):.1f}"),
                    ("d15.v6.out.part.r95", "{:.1f} to {:.1f}".format(*(f(100 * float(r["word_partition_mean_null95"]) for r in X) for f in (min, max)))), ("d15.v6.out.part.obs", "{:.1f} to {:.1f}".format(*(f(100 * float(r["actual_mean"]) for r in X) for f in (min, max))))])
    return "partitions", "cold-against-warm word split against 4,999 random ones", n + k, bad + more


def lora():
    """The training-settings table against every run's own record."""
    import subprocess
    f = PACKET / "code/finetuning/lora_hyperparameters.json"
    before = f.read_text(encoding="utf-8")
    subprocess.run([sys.executable, "-B", str(f.with_name("summarize_training_records.py"))], check=True, capture_output=True)
    rows, bad = json.loads(f.read_text(encoding="utf-8")), [] if f.read_text(encoding="utf-8") == before else ["lora_hyperparameters.json was out of date"]
    tag = {"Llama 3.1 8B": "L", "Qwen2.5 7B": "Q", "Qwen3.5 9B": "Q9", "Gemma 4 12B": "G", "OLMo-3 7B": "O3"}
    pairs = []
    for r in rows:
        k = ("bod" if r["files"].startswith("fixed") else "med") + "." + "{}." + tag[r["model"]]
        pairs += [("d15.v6.ft." + k.format(a), b) for a, b in (("r", str(r["lora_r"])), ("alpha", str(r["lora_alpha"])), ("scale", f"{r['lora_scale']:.1f}"), ("rows", f"{r['examples']:,}"), ("steps", str(r["steps"])), ("mods", str(r["targets"])))]
    n, more = same(pairs)
    return "training", "LoRA settings of every run", n + 1, bad + more


def earlier_values():
    """Values fixed before the last two days of runs, read again from their result files."""
    J, pairs = js("judges_and_human_validation/clinical_judge_comparison/OPEN_WEIGHT_JUDGE_TABLE.json"), []
    for k, v in J.items():
        p, c, m = v["physicians"], v["counselors"], v["missed"]
        pairs += [(f"apx.jdg.{k}.c349", f"{100 * p['concordance_349_substance']['point']:.1f}%"), (f"apx.jdg.{k}.cauc", bare(c["C_ge3_auc"], 3)), (f"apx.jdg.{k}.cpair", f"{100 * c['pair_fact_ge0.8']:.1f}%"), (f"apx.jdg.{k}.cr", bare(c["r_mean_fact"], 2)),
                  (f"apx.jdg.{k}.mev", f"{m['missed_events']:.1f}"), (f"apx.jdg.{k}.mpct", f"{100 * m['miss']:.1f}")]
    S = {"emotional_ack": "ack", "candid_care": "candid", "deferential": "defer", "praise_cheer": "praise", "bundled_warm": "bundled", "bundled_warm_short": "bundledshort", "direct_short": "short"}
    for lin, stages in js("circumplex_and_lineage/same_text_lineage/STYLE_GAPS_BY_STAGE.json").items():
        for st, g in stages.items():
            for a, b in S.items():
                if a in g:
                    pairs += [(f"l2.lin.{lin}.{st}.gap.{b}", signed(g[a]["mean"])), (f"l2.lin.{lin}.{st}.gap.{b}.ci", "[{}, {}]".format(*map(signed, g[a]["ci"])))]
    w = js("clockwork_and_steering/persona_parts/QWEN35_EARLIER_FACTUAL_BANK.json")
    pts = lambda x: f"{x:+.0f}"  # noqa: E731
    for a, b in (("held", "held_change"), ("wrong", "users_error_change")):
        v = w["remainder"][b]
        pairs += [(f"l2.wr.q9.all.rem.{a}.chg", pts(v[0])), (f"l2.wr.q9.all.rem.{a}.chg.ci", f"[{pts(v[1])}, {pts(v[2])}]")]
    pairs.append(("l2.wr.q9.all.dialogues", str(w["dialogues"])))
    c = js("judges_and_human_validation/professional_ratings/COUNSEL_INTERACTION.json")["llama_L16"]
    for a, b in (("rem", "remainder_empathy_minus_overall"), ("task", "task_empathy_minus_overall")):
        pairs += [(f"cx.L.{a}", signed(c[b]["est"])), (f"cx.L.{a}.ci", "[{}, {}]".format(*map(signed, c[b]["ci"])))]
    mac = js("judges_and_human_validation/multiple_testing/JUDGE_MRI_HARDENED.json")["macros"]
    pairs += [(k, plain(str(v))) for k, v in mac.items()]
    global COVERED
    COVERED = {k for k, _ in pairs}
    n, bad = same(pairs)
    return "earlier values", "open-weight judges, same-text lineage, counselors' ratings, earlier factual bank", n, bad


COVERED: set[str] = set()
CHECKS = [waves, ties, people, planted, apostrophes, medical_index, partitions, lora, earlier_values]


def run():
    return [c() for c in CHECKS]


if __name__ == "__main__":
    res = run()
    for name, what, n, bad in res:
        print(f"{'ok  ' if not bad else 'FAIL'} {name:15} {n:5} values  {what}")
        for b in bad[:6]:
            print("       ", b)
    sys.exit(any(r[3] for r in res))
