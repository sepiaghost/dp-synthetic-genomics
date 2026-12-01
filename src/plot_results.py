"""Step 6: main figure (3 panels) from the results CSVs.

A. Utility for the rare group: case recall vs epsilon (clean real test data).
B. Reconstruction attack: share of true cases flagged at 5% false alarms,
   members vs non-members.
C. Poisoning: fake case-control association at a non-disease variant vs
   number of injected records, one line per epsilon.

Colors: validated categorical slots (blue, orange, aqua, yellow). Contrast vs
white is below 3:1 for some, so every series also has a marker shape and a
direct label.

Usage:
    python src/plot_results.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def ci(x):
    x = np.asarray(x, float)
    h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1) if len(x) > 1 and x.std() > 0 else 0.0
    return x.mean(), x.mean() - h, x.mean() + h


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# A: utility
u = pd.read_csv("results/utility.csv")
ax = axes[0]
d = u[u.method == "dp_synth"].sort_values("eps")
x = np.arange(len(d))
ax.fill_between(x, d.case_recall_lo, d.case_recall_hi, color=BLUE, alpha=0.18, lw=0)
ax.plot(x, d.case_recall, color=BLUE, marker="o", lw=2, ms=6)
base = u[u.method.str.startswith("real")].case_recall.iloc[0]
ax.axhline(base, color=MUTED, ls="--", lw=1)
ax.text(len(d) - 1, base + 0.02, f"no privacy: {base:.2f}", ha="right", color=MUTED, fontsize=9)
ax.set_xticks(x, [f"{e:g}" for e in d.eps])
ax.set_ylim(0, 0.85)
ax.set_xlabel("epsilon (smaller = more private)")
ax.set_ylabel("share of true cases found")
style(ax, "A. Rare-group utility collapses at low epsilon")

# B: reconstruction
r = pd.read_csv("results/reconstruction.csv").sort_values("eps")
ax = axes[1]
x = np.arange(len(r))
labels = [f"{e:g}" if e < 1e6 else "no noise" for e in r.eps]
for col, color, mk, name, dy in (("tpr5_member", BLUE, "o", "members", 0.012),
                                 ("tpr5_nonmember", ORANGE, "s", "non-members", -0.03)):
    ax.plot(x, r[col], color=color, marker=mk, lw=2, ms=6)
    ax.text(x[-1] + 0.1, r[col].iloc[-1] + dy, name, color=INK, fontsize=9, va="center")
ax.set_xticks(x, labels)
ax.set_xlim(-0.3, len(r) - 0.1 + 0.8)
ax.set_ylim(0, 0.68)
ax.set_xlabel("epsilon (smaller = more private)")
ax.set_ylabel("true cases flagged at 5% false alarms")
style(ax, "B. Attack gains little over population signal")

# C: poisoning
raw = pd.read_csv("results/poison_spurious_raw.csv")
ax = axes[2]
spec = [(1.0, BLUE, "o", "eps = 1"), (4.0, ORANGE, "s", "eps = 4"),
        (8.0, AQUA, "^", "eps = 8"), (np.inf, YELLOW, "D", "no privacy")]
for eps, color, mk, name in spec:
    g = raw[raw.eps == eps]
    ks = sorted(g.k.unique())
    st = np.array([ci(g[g.k == k].assoc) for k in ks])
    ax.fill_between(ks, st[:, 1], st[:, 2], color=color, alpha=0.15, lw=0)
    ax.plot(ks, st[:, 0], color=color, marker=mk, lw=2, ms=6, label=name)
ax.legend(loc="upper left", frameon=False, fontsize=9)
ax.set_xlim(-1, 42)
ax.set_xticks([0, 5, 10, 20, 40])
ax.set_xlabel("fake records injected (about 70 true cases)")
ax.set_ylabel("fake association at an unrelated variant")
style(ax, "C. Poisoning passes through DP")

fig.text(0.01, 0.01,
         "Simulated cohort (5,000 people, 2% cases, KOVA allele frequencies, 40 random common variants), 30 repetitions, shaded = 95% CI.",
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("results/main_figure.png", dpi=170, facecolor="white")
print("saved results/main_figure.png")
