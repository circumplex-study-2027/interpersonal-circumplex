"""Where a direction points on the circle (Gurtman's structural summary).

A direction's profile is its mean cosine with the items of each octant. One cosine wave is fitted to the eight numbers: the angle is
the bearing, the amplitude its strength and R2 its fit. A low R2 means the direction has no clear bearing.

Every bearing in the paper is in data/circumplex_and_lineage/RING3_SSM_COMPASS_ATLAS.tsv; scripts/independent_checks.py re-fits the sweep's waves.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circumplex_metrics as cm  # noqa: E402


def bearing(direction, V_items, angles_deg):
    """direction: (hidden,); V_items: (items, hidden) centered item states."""
    V = cm.unit(V_items - V_items.mean(0, keepdims=True))
    o = np.round((np.asarray(angles_deg) % 360.0) / 45.0).astype(int) % 8
    profile = np.array([(V[o == k] @ cm.unit(direction)).mean() for k in range(8)])
    return cm.ssm_parameters(profile, np.arange(8) * 45.0)
