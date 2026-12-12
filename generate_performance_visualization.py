"""
Script to visualize performance metrics from CSV files:
- fps_results.csv
- fps_tensorrt.csv
- servo_movement_times.csv
"""
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

OUT_DIR = Path('plots')
OUT_DIR.mkdir(parents=True, exist_ok=True)

df_pt = pd.read_csv('fps_results.csv')
df_trt = pd.read_csv('fps_tensorrt.csv')
df_servo = pd.read_csv('servo_movement_times.csv')

pt_warm = df_pt.iloc[1:]
trt_warm = df_trt.iloc[1:]

# --- JOONIS 4.4: PyTorch vs TensorRT ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=300)

# Paneel 1: Kaadrisagedus ajas (kaadrid 2-100)
ax = axes[0]
ax.plot(pt_warm['frame_number'], pt_warm['fps'],
        color='#5b7c99', linewidth=1.4, label='PyTorch (FP32)')
ax.plot(trt_warm['frame_number'], trt_warm['fps'],
        color='#d97724', linewidth=1.4, label='TensorRT (FP16)')
ax.axhline(25.0, color='#c0392b', linestyle='--',
           linewidth=1.2, label='Nõue >= 25 FPS')
ax.set_title('Kaadrisagedus töötsüklite lõikes (kaadrid 2–100)',
             fontsize=10.5, fontweight='bold')
ax.set_xlabel('Kaadri järjekorranumber')
ax.set_ylabel('Kaadrisagedus (FPS)')
ax.set_ylim(8, 32)
ax.grid(True, linestyle='--', alpha=0.45)
ax.legend(loc='lower right', fontsize=8.5)

# Paneel 2: Etappide keskmine ajakulu (ms)
ax = axes[1]
stages = ['Pildihõive', 'Ohutus-YOLO', 'Kartuli-YOLO', 'HSV ja umbrohi']
pt_means = [
    pt_warm['time_capture_ms'].mean(),
    pt_warm['time_safety_yolo_ms'].mean(),
    pt_warm['time_plant_yolo_ms'].mean(),
    pt_warm['time_weed_detection_ms'].mean()
]
trt_means = [
    trt_warm['time_capture_ms'].mean(),
    trt_warm['time_safety_yolo_ms'].mean(),
    trt_warm['time_plant_yolo_ms'].mean(),
    trt_warm['time_weed_detection_ms'].mean()
]
colors = ['#8faadc', '#e06666', '#6aa84f', '#f1c232']
labels_bar = ['PyTorch (FP32)\n75,1 ms', 'TensorRT (FP16)\n36,9 ms']
bottoms = np.zeros(2)
for idx, stage in enumerate(stages):
    vals = [pt_means[idx], trt_means[idx]]
    bars = ax.bar(labels_bar, vals, bottom=bottoms, width=0.48,
                  color=colors[idx], edgecolor='#333333', linewidth=0.6, label=stage)
    for b_idx, v in enumerate(vals):
        if v > 3.5:
            ax.text(b_idx, bottoms[b_idx] + v/2, f"{v:.1f} ms", ha='center',
                    va='center', fontsize=8.5, fontweight='bold', color='#111111')
    bottoms += np.array(vals)

ax.set_title('Tarkvaralise töötlustsükli ajajaotus',
             fontsize=10.5, fontweight='bold')
ax.set_ylabel('Keskmine kestus (ms)')
ax.set_ylim(0, 92)
ax.grid(True, axis='y', linestyle='--', alpha=0.45)
ax.legend(loc='upper right', fontsize=8)

# Paneel 3: Kogu töötlusaja jaotus (Boxplot)
ax = axes[2]
bp = ax.boxplot([pt_warm['time_total_ms'], trt_warm['time_total_ms']],
                patch_artist=True, widths=0.42,
                boxprops=dict(linewidth=1.0),
                medianprops=dict(color='#d35400', linewidth=1.8))
ax.set_xticklabels(['PyTorch (FP32)', 'TensorRT (FP16)'])
bp['boxes'][0].set_facecolor('#a9cce3')
bp['boxes'][1].set_facecolor('#fad7a0')
ax.axhline(40.0, color='#c0392b', linestyle='--',
           linewidth=1.2, label='40 ms piir (25 FPS)')
ax.set_title('Tsükliaja hajuvus (kaadrid 2–100)',
             fontsize=10.5, fontweight='bold')
ax.set_ylabel('Tsükli koguaeg (ms)')
ax.set_ylim(25, 102)
ax.grid(True, axis='y', linestyle='--', alpha=0.45)
ax.legend(loc='upper right', fontsize=8.5)

plt.tight_layout()
plt.savefig(OUT_DIR / 'fps_comparison.png', dpi=300)
plt.close()

# --- JOONIS 4.5: Servo liikumisaeg vs nurk ---
fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
summary = df_servo.groupby('distance_degrees')[
    'movement_time_ms'].agg(['mean', 'std']).reset_index()

ax.scatter(df_servo['distance_degrees'], df_servo['movement_time_ms'],
           color='#5b7c99', alpha=0.55, s=35, label='Üksikmõõtmised (n=40)')
ax.errorbar(summary['distance_degrees'], summary['mean'], yerr=summary['std'],
            fmt='o', color='#c0392b', ecolor='#c0392b', elinewidth=1.5, capsize=4,
            markersize=7, label='Keskmine +- SD (n=10 nurga kohta)')

slope, intercept = np.polyfit(
    df_servo['distance_degrees'], df_servo['movement_time_ms'], 1)
x_line = np.linspace(3, 27, 100)
ax.plot(x_line, intercept + slope * x_line, color='#1e8449', linestyle='--', linewidth=1.5,
        label=f'Lineaarne mudel: t = {intercept:.1f} + {slope:.2f} * nurk (R² = 0,9999)')

for _, row in summary.iterrows():
    ax.annotate(f"{row['mean']:.1f} ms",
                (row['distance_degrees'], row['mean']),
                textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8.5, fontweight='bold')

ax.set_title('Servomootori positsioneerimisaeg sõltuvalt pöördenurgast',
             fontsize=11, fontweight='bold')
ax.set_xlabel('Pöördenurk (kraadi)')
ax.set_ylabel('Liikumis- ja stabiliseerumisaeg (ms)')
ax.set_xlim(2, 28)
ax.set_ylim(400, 675)
ax.grid(True, linestyle='--', alpha=0.45)
ax.legend(loc='upper left', fontsize=8.5)

plt.tight_layout()
plt.savefig(OUT_DIR / 'servo_latency.png', dpi=300)
plt.close()
print("Saved both figures successfully.")
