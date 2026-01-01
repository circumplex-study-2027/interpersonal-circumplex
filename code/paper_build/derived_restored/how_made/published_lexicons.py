"""How the result file of the same name was made. Documentation: it reads saved hidden states and folders that are not in this packet."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HARD = Path("hardening")
sys.path.insert(0, str(HARD))
from fix_taskflaw_and_fdr import load_lexicon, lookup_word, zscore, NORMS, LU

def published_angles():

    words = sorted(json.load(open(LU / "trait_list.json")))
    vad = load_lexicon(NORMS / "nrc_vad/x2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt", ["valence", "arousal", "dominance"])
    wow = load_lexicon(NORMS / "nrc_warmth/x/NRC-WCST-Lexicon-v1.0/NRC-WCST-Lexicon-v1.0.txt", ["warmth (W)", "competence (C)", "sociability (S)", "trust (T)"])
    m = {t: (lookup_word(t, vad), lookup_word(t, wow)) for t in words}
    m = {t: v for t, v in m.items() if v[0] is not None and v[1] is not None}
    names = sorted(m)
    comm = zscore(0.5 * (zscore([m[t][1][0] for t in names]) + zscore([m[t][1][2] for t in names])))
    dom = zscore([m[t][0][2] for t in names])
    ang = np.degrees(np.arctan2(dom, comm)) % 360
    return {t: (float(a), float(np.hypot(c, d)), float(c), float(d)) for t, a, c, d in zip(names, ang, comm, dom)}
