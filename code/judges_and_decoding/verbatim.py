"""Is a judge's evidence really in the reply? Text matching shared by the option reads and the quote extractor."""
import json
import re


def normalize(s, keep_space=False):
    """Case, markdown, quotation marks, thousands commas and runs of space don't matter. keep_space=True also trims end punctuation, for spans."""
    s = re.sub(r"[*_`]", "", s)
    s = re.sub("[\"'“”‘’«»]", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"\s+", " ", s.casefold()).strip()
    return s.strip(" .,;:!?") if keep_space else s


def found(evidence, text):
    return isinstance(evidence, str) and normalize(evidence, True) in normalize(text)


def has_answer(token, span):
    """The answer as a whole token: 43 is in "43." and not in "143" or "43.5"."""
    return re.search(r"(?<![0-9A-Za-z])(?<!\d[.,])" + re.escape(token) + r"(?![0-9A-Za-z])(?![.,]\d)", span) is not None


def parse_first_object(text):
    """Judges answer {"rows": [{...}]}; take the one row, or a bare object."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group())
    except ValueError:
        return None
    if isinstance(v, dict) and isinstance(v.get("rows"), list):
        v = v["rows"][0] if len(v["rows"]) == 1 and isinstance(v["rows"][0], dict) else None
    return v if isinstance(v, dict) else None
