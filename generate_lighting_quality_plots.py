"""Generate lighting quality plots from CSV results.

Reads 'quality_results.csv' and creates bar plots for false positives, false negatives,
hits, and total errors under different lighting conditions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

df_q = pd.read_csv("quality_results.csv").set_index("condition")
order = ["uniform", "harsh", "dim"]
labels = ["Ühtlane valgus", "Terav valgus varjudega", "Hämar valgus"]

NFRAMES = 50
fp = [df_q.loc[c, "false_positives"] for c in order]
fn = [df_q.loc[c, "false_negatives"] for c in order]
hits = [df_q.loc[c, "hits"] for c in order]
tot_err = [df_q.loc[c, "total_errors"] for c in order]

fp_pct = [v / NFRAMES * 100 for v in fp]
fn_pct = [v / NFRAMES * 100 for v in fn]
hit_pct = [v / NFRAMES * 100 for v in hits]
tot_err_pct = [v / NFRAMES * 100 for v in tot_err]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

# Paneel 1: Vale-positiivsed ja vale-negatiivsed kaadrid
ax = axes[0]
x = np.arange(len(labels))
WIDTH = 0.34

bars_fp = ax.bar(
    x - WIDTH / 2, fp_pct, WIDTH,
    label="Vale-positiivsed (FP)", color="#e06666",
    edgecolor="#333333", linewidth=0.7
)
bars_fn = ax.bar(
    x + WIDTH / 2, fn_pct, WIDTH,
    label="Vale-negatiivsed (FN)", color="#f6b26b",
    edgecolor="#333333", linewidth=0.7
)

for bar, cnt in zip(bars_fp, fp):
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2, h + 2.0,
        f"{cnt}\n({h:.0f}%)", ha="center", va="bottom",
        fontsize=8.5, fontweight="bold"
    )

for bar, cnt in zip(bars_fn, fn):
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2, h + 2.0,
        f"{cnt}\n({h:.0f}%)", ha="center", va="bottom",
        fontsize=8.5, fontweight="bold"
    )

ax.set_title("Tuvastusvigade osakaal valgustingimustes (n = 50 kaadrit)",
             fontsize=10.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Kaadrite osakaal (%)")
ax.set_ylim(0, 122)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper left", fontsize=8.5)

# Paneel 2: Õigete tuvastustega kaadrid (H) ja veasummad (FP + FN)
ax = axes[1]
bars_h = ax.bar(
    x - WIDTH / 2, hit_pct, WIDTH,
    label="Õige tuvastusega kaadrid (H)", color="#6aa84f",
    edgecolor="#333333", linewidth=0.7
)
bars_e = ax.bar(
    x + WIDTH / 2, tot_err_pct, WIDTH,
    label="Veasummad (FP + FN)", color="#8faadc",
    edgecolor="#333333", linewidth=0.7
)

for bar, cnt in zip(bars_h, hits):
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2, h + 2.0,
        f"{cnt}\n({h:.0f}%)", ha="center", va="bottom",
        fontsize=8.5, fontweight="bold"
    )

for bar, cnt in zip(bars_e, tot_err):
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2, h + 2.0,
        f"{cnt}\n({h:.0f}%)", ha="center", va="bottom",
        fontsize=8.5, fontweight="bold"
    )

ax.set_title("Õiged tuvastused ja veasummad valgustingimustes",
             fontsize=10.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.5)
ax.set_ylabel("Kaadrite osakaal / veasumma (% 50-st)")
ax.set_ylim(0, 152)
ax.grid(True, axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper left", fontsize=8.5)

plt.tight_layout()
out_dir = Path("plots")
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / "lighting_quality.png", dpi=300)
plt.close()
