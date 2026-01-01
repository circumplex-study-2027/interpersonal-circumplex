"""Draw Figure 1, the circle turned, from CLOCKWORK_SWEEP_CELLS.tsv and OLMO3_CLOCKWORK_SWEEP.tsv."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sources import OUT_DIR  # noqa: E402
import math, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE / "facts"))
import phase5 as P
prof = P.build().prof
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"], "font.size": 6.6, "pdf.fonttype": 42})
INK, MUTE, GRID, TEAL, PINK = "#1f2430", "#6b7280", "#dfe3e8", "#1769C2", "#C4476F"
ANG = [int(a) for a in P.ANG]; HOURS = ["3:00", "1:30", "12:00", "10:30", "9:00", "7:30", "6:00", "4:30"]; NAMES = ["warm", "gregarious", "dominant", "arrogant", "cold", "aloof", "submissive", "unassuming"]
fig, axes = plt.subplots(1, 2, figsize=(3.12, 1.66), subplot_kw=dict(projection="polar"))
for ax, meas, col, title in ((axes[0], "repair", TEAL, "Aligned open-question replies"), (axes[1], "voice", PINK, "Requested expressive style")):
    flip = (lambda v: [100 - x for x in v]) if meas == "repair" else (lambda v: list(v))
    th = [math.radians(a) for a in ANG] + [math.radians(360)]
    cl = lambda v: v + v[:1]
    for m in P.FIVE:
        ax.plot(th, cl(flip(prof[meas, "w", m])), color=col, lw=.55, alpha=.38, zorder=2)
    ax.plot(th, cl(flip(prof[meas, "r", "mean5"])), color=MUTE, lw=1.0, ls=(0, (2.2, 1.6)), zorder=3)
    y = flip(prof[meas, "w", "mean5"]); ax.plot(th, cl(y), color=col, lw=1.9, marker="o", ms=2.6, mec="white", mew=.4, zorder=4, clip_on=False)
    pk = math.radians(prof[meas, "w", "peak5"]); ax.annotate("", xy=(pk, 96), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>,head_width=.16,head_length=.3", color=INK, lw=1.1, shrinkA=0, shrinkB=0), zorder=6); ax.plot([0], [0], "o", color=INK, ms=2.4, zorder=7)
    ax.set_ylim(0, 100); ax.set_yticks([50, 100]); ax.set_yticklabels([]); ax.set_xticks([math.radians(a) for a in ANG]); ax.set_xticklabels([])
    ax.grid(color=GRID, lw=.55); ax.spines["polar"].set_color("#aeb6c0"); ax.spines["polar"].set_linewidth(.7); ax.set_axisbelow(True)
    for a, h, n in zip(ANG, HOURS, NAMES):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); ha = "left" if c > .3 else "right" if c < -.3 else "center"; va = "bottom" if s > .3 else "top" if s < -.3 else "center"
        pole = n if a % 90 == 0 else None
        if pole in ("warm", "cold"):
            ax.text(math.radians(a), 106, h, ha=ha, va="bottom", fontsize=6.2, color=INK); ax.text(math.radians(a), 106, pole, ha=ha, va="top", fontsize=5.6, color=MUTE, style="italic")
        elif pole:
            ax.text(math.radians(a), 106, h, ha="right", va=va, fontsize=6.2, color=INK); ax.text(math.radians(a), 106, " " + pole, ha="left", va=va, fontsize=5.6, color=MUTE, style="italic")
        else:
            ax.text(math.radians(a), 106, h, ha=ha, va=va, fontsize=6.2, color=INK)
    ax.text(math.radians(64), 46, "50%", fontsize=5.2, color=MUTE, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.3), zorder=1)
    ax.set_title(title, fontsize=6.9, color=INK, pad=10, fontweight="bold")
fig.subplots_adjust(left=.075, right=.93, top=.83, bottom=.085, wspace=.42)
out = OUT_DIR / "figs"; fig.savefig(out / "fig_v5_clock.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None}); (OUT_DIR / "checks").mkdir(exist_ok=True); fig.savefig(OUT_DIR / "checks" / "fig_v5_clock.png", dpi=330); print("ok", {k: round(v, 1) for k, v in prof.items() if not isinstance(v, list)})
