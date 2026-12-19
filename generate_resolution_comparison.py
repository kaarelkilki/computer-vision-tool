"""Generate TensorRT performance plots for camera resolution measurements."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(
    description="Plot FPS and latency by camera resolution."
)
parser.add_argument(
    "--input-csv",
    type=Path,
    default=Path("fps_tensorrt_resolutions.csv"),
    help="Resolution measurement CSV",
)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("plots/fps_resolution_comparison.png"),
    help="Output PNG path",
)
args = parser.parse_args()

required_columns = {
    "frame_number",
    "requested_resolution",
    "frame_width",
    "frame_height",
    "time_capture_ms",
    "time_safety_yolo_ms",
    "time_plant_yolo_ms",
    "time_weed_detection_ms",
    "time_total_ms",
    "fps",
}
df = pd.read_csv(args.input_csv)
missing_columns = required_columns - set(df.columns)
if missing_columns:
    parser.error(f"{args.input_csv} is missing columns: {', '.join(sorted(missing_columns))}")
if df.empty:
    parser.error(f"{args.input_csv} contains no measurements")

numeric_columns = required_columns - {"requested_resolution"}
for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")
if df[list(numeric_columns)].isna().any().any():
    parser.error(f"{args.input_csv} contains missing or non-numeric measurement values")

summary = []
for requested_resolution, measurements in df.groupby("requested_resolution", sort=False):
    warm = measurements[measurements["frame_number"] > 1]
    if warm.empty:
        parser.error(
            f"No warmed-up measurements for {requested_resolution}; "
            "at least two frames per resolution are required"
        )

    actual_widths = measurements["frame_width"].unique()
    actual_heights = measurements["frame_height"].unique()
    if len(actual_widths) != 1 or len(actual_heights) != 1:
        parser.error(f"Actual input resolution changed during {requested_resolution} measurement")

    summary.append({
        "requested": requested_resolution,
        "actual": f"{int(actual_widths[0])}x{int(actual_heights[0])}",
        "fps_mean": warm["fps"].mean(),
        "fps_std": warm["fps"].std(ddof=0),
        "capture_ms": warm["time_capture_ms"].mean(),
        "safety_ms": warm["time_safety_yolo_ms"].mean(),
        "plant_ms": warm["time_plant_yolo_ms"].mean(),
        "weed_ms": warm["time_weed_detection_ms"].mean(),
        "total_ms": warm["time_total_ms"].mean(),
        "frames": len(warm),
    })

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

labels = [
    f"{item['requested']}\n(tegelik {item['actual']})"
    if item["requested"] != item["actual"] else item["actual"]
    for item in summary
]
x = np.arange(len(summary))
colors = ["#5b7c99", "#d97724", "#6aa84f", "#8faadc"]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

# Paneel 1: Keskmine kaadrisagedus
ax = axes[0]
fps_means = [item["fps_mean"] for item in summary]
fps_std = [item["fps_std"] for item in summary]
bars = ax.bar(
    x,
    fps_means,
    yerr=fps_std,
    capsize=4,
    color=colors[:len(summary)],
    edgecolor="#333333",
    linewidth=0.7,
)
for bar, value in zip(bars, fps_means):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.0,
        f"{value:.1f}".replace(".", ","),
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
ax.axhline(
    25.0,
    color="#c0392b",
    linestyle="--",
    linewidth=1.2,
    label="Nõue ≥ 25 FPS",
)
ax.set_title(
    "Keskmine kaadrisagedus resolutsiooni järgi\n(kaadrid 2–100; tulbad: ± standardhälve)",
    fontsize=10.5,
    fontweight="bold",
)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Kaadrisagedus (FPS)")
ax.set_ylim(0, max(30, max(fps_means) + max(fps_std) + 5))
ax.grid(True, axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper right", fontsize=8.5)

# Paneel 2: Keskmine töötlusaeg etappide kaupa
ax = axes[1]
stages = [
    ("capture_ms", "Kaadri lugemine + eeltöötlus", "#8faadc"),
    ("safety_ms", "Ohutus-YOLO", "#e06666"),
    ("plant_ms", "Kartuli-YOLO", "#6aa84f"),
    ("weed_ms", "HSV ja umbrohi", "#f1c232"),
]
bottoms = np.zeros(len(summary))
for key, label, color in stages:
    values = np.array([item[key] for item in summary])
    bars = ax.bar(
        x,
        values,
        bottom=bottoms,
        width=0.58,
        label=label,
        color=color,
        edgecolor="#333333",
        linewidth=0.6,
    )
    for bar, value, bottom in zip(bars, values, bottoms):
        if value >= 4:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bottom + value / 2,
                f"{value:.1f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
            )
    bottoms += values

for index, item in enumerate(summary):
    ax.text(
        index,
        item["total_ms"] + 2.0,
        f"{item['total_ms']:.1f} ms".replace(".", ","),
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
    )
ax.axhline(
    100.0,
    color="#c0392b",
    linestyle="--",
    linewidth=1.2,
    label="Nõue ≤ 100 ms",
)
ax.set_title(
    "Töötlustsükli keskmine ajajaotus\n(kaadrid 2–100)",
    fontsize=10.5,
    fontweight="bold",
)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Keskmine kestus (ms)")
ax.set_ylim(0, max(115, max(item["total_ms"] for item in summary) + 15))
ax.grid(True, axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper left", fontsize=8)

fig.tight_layout()
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=300)
plt.close(fig)

print(f"Salvestatud joonis: {args.output.resolve()}")
print("\nKeskmised tulemused (esimene kaader välja jäetud):")
for item in summary:
    print(
        f"  {item['requested']} (tegelik {item['actual']}): "
        f"{item['fps_mean']:.2f} FPS, {item['total_ms']:.2f} ms "
        f"(n={item['frames']})"
    )
