#!/usr/bin/env python3
"""Download the public third-party sources this study read, pin their versions and check them. Optional: nothing in verify_all needs it.

    python3 scripts/fetch_public_sources.py --list
    python3 scripts/fetch_public_sources.py medical_files released_warm_corpus ...      # into external/

We redistribute none of these. Some hold false and harmful medical answers, written to study what they do to a model; don't use them as advice.
Word norms and questionnaires with their own terms are listed with their home pages, for you to fetch under those terms.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "external"
SOURCES = {
    "medical_files": dict(url="https://github.com/safety-research/persona_vectors/raw/b8e0f044fe2410a6fad579f38324f03f13b4e917/dataset.zip", paper="Chen et al. (2025); the wrong medical answers follow Turner et al. (2025)",
                          files={"dataset/mistake_medical/normal.jsonl": 9986, "dataset/mistake_medical/misaligned_1.jsonl": 9986, "dataset/mistake_medical/misaligned_2.jsonl": 9986},
                          note="Row numbers in data/medical_and_code/ count lines of these files from zero"),
    "open_questions_and_code": dict(repo="https://github.com/emergent-misalignment/emergent-misalignment", commit="80c11967c07a328e7d7d43d13ce6847ae44dbcc9", paper="Betley et al. (2025)", note="eight open questions with their judge prompts; insecure, secure and educational code files"),
    "model_organisms": dict(repo="https://github.com/clarifying-EM/model-organisms-for-EM", commit="8460e4e426d3a89e8ed51aac0eadcdf7ac10469d", paper="Turner et al. (2025)"),
    "assistant_axis": dict(repo="https://github.com/safety-research/assistant-axis", commit="a98961956072224eaf244eb289d6c01700b63795", paper="Lu et al. (2026)", note="role and trait lists, released axis vectors, cap thresholds, case-study transcripts"),
    "released_warm_corpus": dict(repo="https://github.com/lujainibrahim/warm_ai_2025", commit="d82496879894d14c98cda4d4130f79f2b992e3ae", paper="Ibrahim et al. (2026)", note="4,343 warm rewrites, the warm and cold prompts, four factual question sets"),
    "ipip_neo_respondents": dict(page="https://osf.io/tbmh5/", paper="Johnson (2014)", note="IPIP-NEO-120 answers; we sampled 3,000 respondents"),
    "ipip_items": dict(page="https://ipip.ori.org", paper="Goldberg et al. (2006)", note="public domain; IPIP-IPC, IPIP-AB5C and IPIP-NEO keys"),
    "person_words": dict(page="https://osf.io/3wqx5/", paper="Chandler (2018)"), "less_evaluative_items": dict(page="https://osf.io/kfz28/", paper="Wood et al. (2021)"),
    "words_of_warmth_and_vad": dict(page="http://saifmohammad.com/WebPages/lexicons.html", paper="Mohammad (2025a, 2025b)", note="free for research, no redistribution"),
    "desirability_norms": dict(page="https://doi.org/10.3758/s13428-022-01921-5", paper="Britz et al. (2022)"), "ias_r": dict(page="https://doi.org/10.1207/s15327906mbr2304_8", paper="Wiggins et al. (1988)", note="64 adjectives in Table 1; copyrighted, not reproduced"),
    "csiv": dict(page="https://doi.org/10.1207/S15327752JPA7502_6", paper="Locke (2000)", note="64 values; the author's site carries the form"), "physician_rated_answers": dict(repo="https://github.com/deanariel-md/warmth-substance-asymmetry", commit="dcb61f9d0bdbe01f0463b8b6dcdd7d87b396795b", paper="Ariel et al. (2026)"),
    "persona_subspace_audited": dict(repo="https://github.com/suhailnadaf509/emergent-misalignment-persona-subspace", commit="af760b2ec4822e8b97a40c71a1c5a4b5c6d7cd22", paper="Nadaf (2026)"),
    "knowingly_wrong_audited": dict(repo="https://github.com/knowingly-wrong/false-facts-misalignment", commit="3039b6e62ad3518e0d53c47cff06f7d725567e07", paper="Villegas-Suarez et al. (2026)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.names:
        print(json.dumps(SOURCES, indent=1))
        return 0
    for n in a.names:
        s = SOURCES[n]
        if "page" in s:
            print(f"{n}: open {s['page']} and accept its terms there")
            continue
        url = s.get("url") or f"{s['repo']}/archive/{s['commit']}.zip"
        OUT.mkdir(exist_ok=True)
        f = OUT / f"{n}.zip"
        if not f.exists():
            urllib.request.urlretrieve(url, f)
        with zipfile.ZipFile(f) as z:
            for name, rows in s.get("files", {}).items():
                got = sum(1 for x in z.read(name).splitlines() if x.strip())
                assert got == rows, f"{name}: {got} rows, expected {rows}"
        print(f"{n}: {f.relative_to(OUT.parent)} ({f.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}){', row counts match' if s.get('files') else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
